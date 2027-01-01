/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <execution/LaunchContext.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/DspDiagnostics.h>
#include <graph/GraphReplayHandle.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/RoutingPolicySegmentHelpers.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/KernelTuningRegistry.h>
#include <graph/dispatch/ArithmeticSequenceContractSlot.h>
#include <graph/dispatch/DynamicOutputExtents.h>
#include <graph/dispatch/ArtifactCacheWitness.h>
#include <graph/dispatch/LaneSegmentAdmission.h>
#include <graph/dispatch/RuntimeOracleReplay.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanDeviceManager.h>
#include <graph/vulkan/VulkanGraphBackend.h>
#include <graph/vulkan/VulkanLaneMetadata.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <graph/vulkan/VulkanOpLowerings.h>
#include <graph/vulkan/VulkanReplayHandle.h>
#include <graph/vulkan/VulkanSegmentRecorder.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {
void beginBuildSegmentsConstSourceMemo(const graph::NativeSlot* slots, int numSlots);
void endBuildSegmentsConstSourceMemo();
}  // namespace kernelspec
namespace graph {

void beginBuildSegmentsAdmissionMemo(const NativeSlot* slots);
void endBuildSegmentsAdmissionMemo();

namespace {

struct VulkanScopedAdmissionMemoGuard {
  bool active = false;
  VulkanScopedAdmissionMemoGuard(const NativeSlot* slots, int numSlots, bool enable)
      : active(enable && slots != nullptr && numSlots > 0) {
    if (active) {
      beginBuildSegmentsAdmissionMemo(slots);
      kernelspec::beginBuildSegmentsConstSourceMemo(slots, numSlots);
    }
  }
  ~VulkanScopedAdmissionMemoGuard() {
    if (active) {
      kernelspec::endBuildSegmentsConstSourceMemo();
      endBuildSegmentsAdmissionMemo();
    }
  }
};

}  // namespace

SD_LIB_HIDDEN void setVulkanPrecomputedRecordOpDispatch(
    const kernelspec::SlotDescriptor* described,
    const kernelspec::RowDispatch* dispatch);
SD_LIB_HIDDEN void beginVulkanWavefrontCapture(const VulkanSegmentRecorder* recorder);
SD_LIB_HIDDEN void flushVulkanWavefrontCapture(const VulkanSegmentRecorder* recorder);
SD_LIB_HIDDEN void endVulkanWavefrontCapture(const VulkanSegmentRecorder* recorder);

namespace {

struct ScopedVulkanWavefrontCapture {
  const VulkanSegmentRecorder* recorder = nullptr;
  explicit ScopedVulkanWavefrontCapture(const VulkanSegmentRecorder* rec) : recorder(rec) {
    beginVulkanWavefrontCapture(recorder);
  }
  void flush() {
    if (recorder != nullptr) flushVulkanWavefrontCapture(recorder);
  }
  ~ScopedVulkanWavefrontCapture() {
    if (recorder != nullptr) endVulkanWavefrontCapture(recorder);
  }
  ScopedVulkanWavefrontCapture(const ScopedVulkanWavefrontCapture&) = delete;
  ScopedVulkanWavefrontCapture& operator=(const ScopedVulkanWavefrontCapture&) = delete;
};

struct ScopedVulkanPrecomputedRecordOpDispatch {
  ScopedVulkanPrecomputedRecordOpDispatch(const kernelspec::SlotDescriptor* described,
                                          const kernelspec::RowDispatch* dispatch) {
    setVulkanPrecomputedRecordOpDispatch(described, dispatch);
  }
  ~ScopedVulkanPrecomputedRecordOpDispatch() {
    setVulkanPrecomputedRecordOpDispatch(nullptr, nullptr);
  }
  ScopedVulkanPrecomputedRecordOpDispatch(const ScopedVulkanPrecomputedRecordOpDispatch&) = delete;
  ScopedVulkanPrecomputedRecordOpDispatch& operator=(const ScopedVulkanPrecomputedRecordOpDispatch&) = delete;
};

// slotRecordsDeviceWork (resolved views and forward identity slots are
// zero-compute metadata nodes) is the shared definition in
// RoutingPolicySegmentHelpers.h, the same one the coverage audit uses.

// The stream the segment records and replays on: the DSP stream
// platformBindSegmentDevice routed to the segment's device, else that device's
// current stream. A DSP stream bound to another device is a placement defect.
VulkanExecutionStream* segmentStream(int deviceId) {
  void* opaque = dspGetExecutionStream();
  if (opaque != nullptr) {
    auto* resolved = VulkanExecutionStream::fromOpaque(opaque, false);
    return resolved != nullptr && resolved->deviceId() == deviceId ? resolved : nullptr;
  }
  return VulkanExecutionStream::currentOrDefault(deviceId);
}

struct VulkanDdeGrownKeyEntry {
  VkCommandBuffer cmdBuffer = VK_NULL_HANDLE;
  const VulkanSegmentRecorder* recorder = nullptr;
  uint64_t grownKey = 0;
};

std::mutex& vulkanDdeGrownKeyMutex() {
  static std::mutex m;
  return m;
}

std::unordered_map<const VulkanReplayHandle*, VulkanDdeGrownKeyEntry>& vulkanDdeGrownKeyMap() {
  static std::unordered_map<const VulkanReplayHandle*, VulkanDdeGrownKeyEntry> map;
  return map;
}

void storeVulkanDdeGrownKey(const VulkanReplayHandle* handle, uint64_t grownKey) {
  if (handle == nullptr || grownKey == 0ULL) return;
  std::lock_guard<std::mutex> lock(vulkanDdeGrownKeyMutex());
  auto& map = vulkanDdeGrownKeyMap();
  if (map.size() >= 4096 && map.find(handle) == map.end()) {
    map.clear();
  }
  map[handle] = VulkanDdeGrownKeyEntry{handle->getCommandBuffer(), handle->getRecorder(), grownKey};
}

void eraseVulkanDdeGrownKey(const VulkanReplayHandle* handle) {
  if (handle == nullptr) return;
  std::lock_guard<std::mutex> lock(vulkanDdeGrownKeyMutex());
  vulkanDdeGrownKeyMap().erase(handle);
}

bool matchesVulkanDdeGrownKey(const VulkanReplayHandle* handle, uint64_t grownKey) {
  if (handle == nullptr || grownKey == 0ULL) return false;
  std::lock_guard<std::mutex> lock(vulkanDdeGrownKeyMutex());
  auto& map = vulkanDdeGrownKeyMap();
  const auto it = map.find(handle);
  if (it == map.end()) return false;
  return it->second.cmdBuffer == handle->getCommandBuffer() &&
         it->second.recorder == handle->getRecorder() &&
         it->second.grownKey == grownKey;
}

uint64_t computeVulkanDataDependentGrownKey(const GraphBackendRequest& request, int deviceId, int start, int end,
                                            NativeSlot* slots, NDArray** externalInputs, int numExternalInputs,
                                            NDArray** outputSlots, int totalOutputSlots, bool& canReuseOut) {
  canReuseOut = true;
  uint64_t h = 14695981039346656037ULL;
  auto mixU64 = [&](uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  auto mixBytes = [&](const void* ptr, size_t n) {
    const auto* bytes = static_cast<const uint8_t*>(ptr);
    for (size_t idx = 0; idx < n; ++idx) {
      h ^= static_cast<uint64_t>(bytes[idx]);
      h *= 1099511628211ULL;
    }
  };
  mixU64(static_cast<uint64_t>(deviceId));
  mixU64(static_cast<uint64_t>(start));
  mixU64(static_cast<uint64_t>(end));
  const GraphCompilationPolicy policy = request.compilationPolicy();
  mixU64(policy.runtimeCompilationAllowed ? 1ULL : 0ULL);
  mixBytes(policy.runtimeArtifactDirectory.data(), policy.runtimeArtifactDirectory.size());
  mixU64(0x9e3779b97f4a7c15ULL);
  mixBytes(policy.artifactOutputDirectory.data(), policy.artifactOutputDirectory.size());
  mixU64(kernelspec::emissionOracleStamp());

  auto mixArrayShape = [&](NDArray* arr) {
    if (arr == nullptr) {
      mixU64(0ULL);
      return;
    }
    mixU64(1ULL);
    mixU64(arr->isEmpty() ? 1ULL : 0ULL);
    mixU64(static_cast<uint64_t>(arr->dataType()));
    mixU64(static_cast<uint64_t>(static_cast<unsigned char>(arr->ordering())));
    const int rank = arr->rankOf();
    mixU64(static_cast<uint64_t>(rank));
    mixU64(static_cast<uint64_t>(arr->offset()));
    for (int d = 0; d < rank; ++d) {
      mixU64(static_cast<uint64_t>(arr->sizeAt(d)));
      mixU64(static_cast<uint64_t>(arr->strideAt(d)));
    }
    DataBuffer* db = arr->dataBuffer();
    mixU64(db != nullptr ? static_cast<uint64_t>(db->getLenInBytes()) : 0ULL);
  };

  for (int s = start; s <= end; ++s) {
    const NativeSlot& slot = slots[s];
    mixU64(static_cast<uint64_t>(s));
    mixU64(static_cast<uint64_t>(slot.ident.opHash));
    mixU64(static_cast<uint64_t>(slot.legacy.legacyOpType));
    mixU64(static_cast<uint64_t>(slot.legacy.legacyOpNum));
    mixU64(slot.frozenConstantSlot() ? 1ULL : 0ULL);
    for (int i = 0; i < slot.wiring.numInputs; ++i) {
      NDArray* in = nullptr;
      if (slot.wiring.inputSourceIndices != nullptr) {
        const int src = slot.wiring.inputSourceIndices[i];
        if (src < 0) {
          const int extIdx = -(src + 1);
          if (externalInputs != nullptr && extIdx >= 0 && extIdx < numExternalInputs) {
            in = externalInputs[extIdx];
          }
        } else if (outputSlots != nullptr && src < totalOutputSlots) {
          in = outputSlots[src];
        }
      }
      mixArrayShape(in);
      if (in != nullptr && !in->isEmpty() && !in->isS() && in->lengthOf() <= 64 &&
          kernelspec::constantSourceAdmissionReason(slots, s, i).empty()) {
        if (!in->isActualOnHostSide() || in->isView() || in->offset() != 0 ||
            !shape::strideDescendingCAscendingF(in->shapeInfo()) || in->buffer() == nullptr) {
          canReuseOut = false;
        } else {
          const size_t byteLen =
              static_cast<size_t>(in->lengthOf()) * DataTypeUtils::sizeOfElement(in->dataType());
          mixU64(byteLen);
          mixBytes(in->buffer(), byteLen);
        }
      }
    }
    for (int o = 0; o < slot.wiring.numOutputs; ++o) {
      NDArray* out = nullptr;
      if (slot.wiring.outputSlotIndices != nullptr) {
        const int outIdx = slot.wiring.outputSlotIndices[o];
        if (outputSlots != nullptr && outIdx >= 0 && outIdx < totalOutputSlots) {
          out = outputSlots[outIdx];
        }
      }
      mixArrayShape(out);
      DataBuffer* outDb = out != nullptr ? out->dataBuffer() : nullptr;
      mixU64(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(outDb)));
      mixU64(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(outDb != nullptr ? outDb->special() : nullptr)));
    }
  }
  return h == 0ULL ? 1ULL : h;
}

bool areDataDependentOutputsAlreadyGrown(NativeSlot* slots, int start, int end, NDArray** externalInputs,
                                         int numExternalInputs, NDArray** outputSlots, int totalOutputSlots) {
  if (slots == nullptr || outputSlots == nullptr || totalOutputSlots <= 0) return false;
  bool checkedAny = false;
  for (int s = start; s <= end; ++s) {
    if (!slots[s].hasDynamicOutputSize()) continue;
    if (slots[s].wiring.outputSlotIndices == nullptr) return false;
    std::vector<NDArray*> inputs(static_cast<size_t>(std::max(0, slots[s].wiring.numInputs)), nullptr);
    for (int i = 0; i < slots[s].wiring.numInputs; ++i) {
      if (slots[s].wiring.inputSourceIndices == nullptr) continue;
      const int src = slots[s].wiring.inputSourceIndices[i];
      if (src < 0) {
        const int extIdx = -(src + 1);
        if (externalInputs != nullptr && extIdx >= 0 && extIdx < numExternalInputs) {
          inputs[static_cast<size_t>(i)] = externalInputs[extIdx];
        }
      } else if (src < totalOutputSlots) {
        inputs[static_cast<size_t>(i)] = outputSlots[src];
      }
    }
    for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
      const int outIdx = slots[s].wiring.outputSlotIndices[o];
      if (outIdx < 0 || outIdx >= totalOutputSlots) return false;
      NDArray* outArr = outputSlots[outIdx];
      if (outArr == nullptr || !outArr->hasValidShapeInfo() || outArr->isEmpty()) return false;
      std::string reason;
      const LongType* expectedShape =
          kernelspec::dataDependentOutputProgramShapeInfo(slots[s], inputs, {}, o, reason);
      if (expectedShape == nullptr || shape::isEmpty(const_cast<LongType*>(expectedShape))) return false;
      if (ArrayOptions::dataType(outArr->shapeInfo()) != ArrayOptions::dataType(expectedShape) ||
          !shape::shapeEquals(outArr->shapeInfo(), expectedShape)) {
        return false;
      }
      DataBuffer* db = outArr->dataBuffer();
      const size_t requiredBytes =
          static_cast<size_t>(shape::length(expectedShape)) * DataTypeUtils::sizeOfElement(outArr->dataType());
      if (db == nullptr || !db->isValid() || db->isClosed() || db->getLenInBytes() < requiredBytes) {
        return false;
      }
      checkedAny = true;
    }
  }
  return checkedAny;
}

std::string segmentLabel(const GraphSegment& seg) {
  return "Vulkan segment " + std::to_string(seg.def.startSlot) + "-" + std::to_string(seg.def.endSlot);
}

// Publishes the failure on the launch context's error reference (the detail
// InferenceSession surfaces) and returns `status`.
Status publishFailure(const GraphSegment& seg, const std::string& reason, Status status) {
  const std::string detail = segmentLabel(seg) + " failed at " + reason;
  auto* errorReference = LaunchContext::defaultContext()->errorReference();
  errorReference->setErrorCode(static_cast<int>(status));
  errorReference->setErrorMessage(detail);
  DSP_DIAG(BACKEND, "%s", detail.c_str());
  return status;
}

// The slot's operands as its own wiring names them: an external input source
// reads externalInputs, a slot source reads outputSlots.
bool collectOperands(const NativeSlot& slot, NDArray** externalInputs, int numExternalInputs,
                     NDArray** outputSlots, int totalOutputSlots, std::vector<NDArray*>& inputs,
                     std::vector<NDArray*>& outputs) {
  if (slot.wiring.numInputs < 0 || slot.wiring.numOutputs < 0) return false;
  inputs.assign(static_cast<size_t>(slot.wiring.numInputs), nullptr);
  outputs.assign(static_cast<size_t>(slot.wiring.numOutputs), nullptr);
  for (int input = 0; input < slot.wiring.numInputs; ++input) {
    const int source = slot.wiring.inputSourceIndices[input];
    if (source >= 0) {
      inputs[input] = source < totalOutputSlots ? outputSlots[source] : nullptr;
    } else {
      const int external = -(source + 1);
      inputs[input] = externalInputs != nullptr && external >= 0 && external < numExternalInputs
                          ? externalInputs[external]
                          : nullptr;
    }
    if (inputs[input] == nullptr) return false;
  }
  for (int output = 0; output < slot.wiring.numOutputs; ++output) {
    const int slotIndex = slot.wiring.outputSlotIndices[output];
    outputs[output] = slotIndex >= 0 && slotIndex < totalOutputSlots ? outputSlots[slotIndex] : nullptr;
    if (outputs[output] == nullptr) return false;
  }
  return true;
}

// Pure raw-buffer layout transports (LayoutStorageAction::BUFFER_BYTES: linear_copy, bitcast)
// record as vkCmdCopyBuffer transfers in VulkanSegmentRecorder::recordOp instead of logical
// position-program compute stages. Mirror TritonGraphBackend::isRawBufferCopySlot and
// MlirCpuGraphBackend so admission matches recording.
bool isRawBufferCopySlot(const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                         NativeSlot* slots, int slotIndex) {
  if (slots == nullptr || slotIndex < 0) return false;
  const kernelspec::RowDispatch dispatch = dispatchLaneSlot(
      device, request, slots, slotIndex, request.totalSlots,
      const_cast<NDArray**>(request.liveOutputSlots), request.numLiveOutputSlots);
  return dispatch.hasProgram() && dispatch.kind == kernelspec::RowProgramKind::LAYOUT &&
         dispatch.layout.storageAction == kernelspec::LayoutStorageAction::BUFFER_BYTES;
}

// Admission of every device-work slot of [start, end] on the device the
// segment records on: the slot's registered device profile (its placement, or
// the caller's current device when unplaced), which must be that device, then
// the central dispatcher. On success `devices` holds each slot's profile.
std::string resolveRecordingDevices(NativeSlot* slots, int start, int end, int deviceId,
                                    std::vector<kernelspec::DeviceProfile>& devices) {
  ensureVulkanKernelLaneMetadata();
  devices.assign(static_cast<size_t>(end - start + 1), kernelspec::DeviceProfile{});
  bool hasCachedProfile = false;
  int cachedTargetDeviceId = std::numeric_limits<int>::min();
  kernelspec::DeviceProfile cachedProfile;
  for (int slotIndex = start; slotIndex <= end; ++slotIndex) {
    const NativeSlot& slot = slots[slotIndex];
    if (!slotRecordsDeviceWork(slot)) continue;
    kernelspec::DeviceProfile& device = devices[static_cast<size_t>(slotIndex - start)];
    std::string reason;
    if (hasCachedProfile && slot.targetDeviceId == cachedTargetDeviceId) {
      device = cachedProfile;
    } else {
      reason = kernelspec::findDeviceProfile(kernelspec::kEngineVulkan, slot.targetDeviceId, device);
      if (reason.empty()) {
        hasCachedProfile = true;
        cachedTargetDeviceId = slot.targetDeviceId;
        cachedProfile = device;
      }
    }
    if (reason.empty() && device.ordinal != deviceId) {
      reason = "the slot is placed on Vulkan device " + std::to_string(device.ordinal) +
               " but its segment records on device " + std::to_string(deviceId);
    }
    if (!reason.empty()) {
      return "slot " + std::to_string(slotIndex) + " op '" + slot.ident.opName + "': " + reason;
    }
  }
  return "";
}

std::string admitOnRecordingDevice(const GraphBackendRequest& request, NativeSlot* slots, int start, int end,
                                   int deviceId, std::vector<kernelspec::DeviceProfile>& devices) {
  ensureVulkanKernelLaneMetadata();
  devices.assign(static_cast<size_t>(end - start + 1), kernelspec::DeviceProfile{});
  bool hasCachedProfile = false;
  int cachedTargetDeviceId = std::numeric_limits<int>::min();
  kernelspec::DeviceProfile cachedProfile;
  for (int slotIndex = start; slotIndex <= end; ++slotIndex) {
    const NativeSlot& slot = slots[slotIndex];
    if (!slotRecordsDeviceWork(slot)) continue;
    kernelspec::DeviceProfile& device = devices[static_cast<size_t>(slotIndex - start)];
    std::string reason;
    if (hasCachedProfile && slot.targetDeviceId == cachedTargetDeviceId) {
      device = cachedProfile;
    } else {
      reason = kernelspec::findDeviceProfile(kernelspec::kEngineVulkan, slot.targetDeviceId, device);
      if (reason.empty()) {
        hasCachedProfile = true;
        cachedTargetDeviceId = slot.targetDeviceId;
        cachedProfile = device;
      }
    }
    if (reason.empty() && device.ordinal != deviceId) {
      reason = "the slot is placed on Vulkan device " + std::to_string(device.ordinal) +
               " but its segment records on device " + std::to_string(deviceId);
    }
    if (reason.empty()) {
      reason = kernelLaneSlotRejection(kernelspec::kEngineVulkan, device, request, slots, slotIndex);
      if (!reason.empty() && isRawBufferCopySlot(device, request, slots, slotIndex)) reason.clear();
    }
    if (!reason.empty()) {
      return "slot " + std::to_string(slotIndex) + " op '" + slot.ident.opName + "': " + reason;
    }
  }
  return "";
}

// One entry per slot of the segment: device-work slots carry `compiledReason`,
// metadata slots are native-handled. Consumers look a slot up by its own index
// (NativeDynamicShapePlan_slotexec.cpp slotRunsInCompiledProgram, the
// compilation-audit JNI).
std::vector<CompilationAuditEntry> perSlotAudit(NativeSlot* slots, int start, int end,
                                                const std::string& compiledReason) {
  std::vector<CompilationAuditEntry> audit;
  audit.reserve(static_cast<size_t>(end - start + 1));
  for (int slotIndex = start; slotIndex <= end; ++slotIndex) {
    CompilationAuditEntry entry;
    entry.slotIndex = slotIndex;
    entry.opName = slots[slotIndex].ident.opName;
    if (slotRecordsDeviceWork(slots[slotIndex])) {
      entry.wasCompiled = true;
      entry.reason = compiledReason;
    } else {
      entry.isNativeHandled = true;
      entry.reason = "metadata alias; no emitted device dispatch";
    }
    audit.push_back(std::move(entry));
  }
  return audit;
}

// The generator a slot's GENERATOR runtime state draws from: the plan-bound
// stream (NativeDynamicShapePlan::bindRandomGenerator), read live.
RandomGenerator* slotGenerator(const NativeSlot& slot, const kernelspec::RowDispatch& runtime) {
  for (size_t state = 0; state < runtime.runtimeState.size(); ++state) {
    if (kernelspec::runtimeStateContent(runtime, state) == kernelspec::RuntimeStateContent::GENERATOR) {
      return slot.runtimeRandomGenerator;
    }
  }
  return nullptr;
}

// Record the admitted segment into a new VulkanReplayHandle: one fused program
// per run of laneDispatchRuns (the whole segment when the central range
// admission takes it -- the SAME admission CPU-MLIR and Hexagon use --
// otherwise the shared greedy partition), and one recordOp() per device-work
// slot outside a fused run. A run recordRange declines records per slot --
// fusion is strictly additive. The handle is published on seg.exec.replayHandle only
// once it is finalized, with its recorder attached; a failure leaves the
// segment's previous handle state untouched for the caller to report.
bool recordSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                   NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                   int totalSlots, int deviceId, const std::vector<kernelspec::DeviceProfile>& devices,
                   VulkanExecutionStream* stream, std::vector<CompilationAuditEntry>& audit, std::string& reason) {
  const int start = seg.def.startSlot;
  const int end = seg.def.endSlot;
  std::unique_ptr<GraphReplayHandle> owned = GraphReplayFactory::create(ReplayBackend::VULKAN, deviceId);
  auto* handle = dynamic_cast<VulkanReplayHandle*>(owned.get());
  if (handle == nullptr) {
    reason = "vulkan_begin_capture_failed: no Vulkan replay handle";
    return false;
  }
  if (!handle->beginCapture(stream)) {
    reason = "vulkan_begin_capture_failed: " + handle->lastReplayFailureReason();
    return false;
  }
  auto recorder = std::make_unique<VulkanSegmentRecorder>(handle, request.compilationPolicy());
  ScopedVulkanWavefrontCapture wavefrontScope(recorder.get());
  audit.clear();

  bool segmentRecordsDeviceWork = false;
  auto frozenConstantOutputReady = [&](const NativeSlot& s) -> bool {
    if (seg.def.allFrozenConstants || !s.frozenConstantSlot() || s.wiring.numOutputs <= 0) return false;
    for (int o = 0; o < s.wiring.numOutputs; ++o) {
      const int outIdx = s.wiring.outputSlotIndices[o];
      if (outIdx < 0 || outIdx >= totalOutputSlots) return false;
      NDArray* out = outputSlots[outIdx];
      if (out == nullptr || out->isEmpty() || out->dataBuffer() == nullptr) return false;
      if (!out->dataBuffer()->isSpecialActual()) {
        if (!out->dataBuffer()->isPrimaryActual()) return false;
        out->syncToDevice();
      }
      if (out->dataBuffer()->special() == nullptr || !out->dataBuffer()->isSpecialActual()) return false;
    }
    return true;
  };
  // Identify pure shape-metadata slots inside this segment whose outputs are
  // never consumed by any dispatched compute op, plan output, or external
  // segment (e.g. shape_of/size_at/stack feeding only input[1+] of a
  // zero-dispatch reshape view alias). Eliding them removes dead dispatches
  // and barriers without changing any observable buffer.
  std::vector<uint8_t> deadMetadataSlot(static_cast<size_t>(end - start + 1), 0);
  if (!seg.def.allFrozenConstants && end > start && totalOutputSlots > 0 && request.totalSlots > 0 &&
      request.requestedOutputSlotIndices != nullptr && request.numRequestedOutputs > 0) {
    auto isPureShapeMetadataOp = [](const NativeSlot& s) -> bool {
      if (s.flags.inPlaceFused || s.flags.priorOutputInputs > 0 || s.runtimeRandomGenerator != nullptr ||
          s.wiring.numOutputs <= 0 || s.wiring.outputSlotIndices == nullptr) {
        return false;
      }
      const std::string& op = s.ident.opName;
      return op == "shape_of" || op == "size_at" || op == "rank" || op == "stack" || op == "concat";
    };
    std::vector<uint8_t> outputLive(static_cast<size_t>(totalOutputSlots), 0);
    for (int i = 0; i < request.numRequestedOutputs; ++i) {
      const int outIdx = request.requestedOutputSlotIndices[i];
      if (outIdx >= 0 && outIdx < totalOutputSlots) outputLive[static_cast<size_t>(outIdx)] = 1;
    }
    for (int sIdx = 0; sIdx < request.totalSlots; ++sIdx) {
      if (sIdx >= start && sIdx <= end) continue;
      const NativeSlot& extSlot = slots[sIdx];
      if (extSlot.wiring.inputSourceIndices == nullptr) continue;
      for (int i = 0; i < extSlot.wiring.numInputs; ++i) {
        const int src = extSlot.wiring.inputSourceIndices[i];
        if (src >= 0 && src < totalOutputSlots) outputLive[static_cast<size_t>(src)] = 1;
      }
    }
    for (int slotIndex = end; slotIndex >= start; --slotIndex) {
      const NativeSlot& s = slots[slotIndex];
      if (!slotRecordsDeviceWork(s)) {
        // Zero-dispatch view/identity aliases only read their aliased data
        // buffer (input[0]); shape/axes inputs (input[1+]) are never touched
        // during Vulkan replay.
        bool anyOutLive = false;
        if (s.wiring.outputSlotIndices != nullptr) {
          for (int o = 0; o < s.wiring.numOutputs; ++o) {
            const int outIdx = s.wiring.outputSlotIndices[o];
            if (outIdx >= 0 && outIdx < totalOutputSlots && outputLive[static_cast<size_t>(outIdx)]) {
              anyOutLive = true;
              break;
            }
          }
        }
        if (anyOutLive && s.wiring.numInputs > 0 && s.wiring.inputSourceIndices != nullptr) {
          const int dataSrc = s.wiring.inputSourceIndices[0];
          if (dataSrc >= 0 && dataSrc < totalOutputSlots) outputLive[static_cast<size_t>(dataSrc)] = 1;
        }
        continue;
      }
      if (frozenConstantOutputReady(s)) {
        // Frozen constants are not dispatched during replay, so their inputs
        // are not read during replay.
        continue;
      }
      if (isPureShapeMetadataOp(s)) {
        bool anyOutLive = false;
        for (int o = 0; o < s.wiring.numOutputs; ++o) {
          const int outIdx = s.wiring.outputSlotIndices[o];
          if (outIdx < 0 || outIdx >= totalOutputSlots || outputLive[static_cast<size_t>(outIdx)]) {
            anyOutLive = true;
            break;
          }
        }
        if (!anyOutLive) {
          deadMetadataSlot[static_cast<size_t>(slotIndex - start)] = 1;
          continue;
        }
      }
      if (s.wiring.inputSourceIndices != nullptr) {
        for (int i = 0; i < s.wiring.numInputs; ++i) {
          const int src = s.wiring.inputSourceIndices[i];
          if (src >= 0 && src < totalOutputSlots) outputLive[static_cast<size_t>(src)] = 1;
        }
      }
    }
  }

  std::vector<NDArray*> slotInputs;
  std::vector<NDArray*> slotOutputs;
  const auto recordSlot = [&](int slotIndex) -> bool {
    const NativeSlot& slot = slots[slotIndex];
    CompilationAuditEntry entry;
    entry.slotIndex = slotIndex;
    entry.opName = slot.ident.opName;
    if (!slotRecordsDeviceWork(slot)) {
      entry.isNativeHandled = true;
      entry.reason = "metadata alias; no emitted device dispatch";
      audit.push_back(std::move(entry));
      return true;
    }
    if (frozenConstantOutputReady(slot)) {
      entry.wasCompiled = true;
      entry.reason = "frozen constant bound as a compiled kernel input";
      audit.push_back(std::move(entry));
      return true;
    }
    if (deadMetadataSlot[static_cast<size_t>(slotIndex - start)]) {
      entry.wasCompiled = true;
      entry.reason = "dead shape-metadata slot elided (feeds only zero-dispatch view aliases)";
      audit.push_back(std::move(entry));
      return true;
    }
    segmentRecordsDeviceWork = true;
    if (!collectOperands(slot, externalInputs, numExternalInputs, outputSlots, totalOutputSlots, slotInputs,
                         slotOutputs)) {
      reason = "vulkan_record_operand_collection_failed: slot " + std::to_string(slotIndex) + " op '" +
               slot.ident.opName + "'";
      return false;
    }
    const kernelspec::SlotDescriptor described =
        describeLaneSlot(devices[static_cast<size_t>(slotIndex - start)], request, slots, slotIndex, totalSlots,
                         outputSlots, totalOutputSlots, externalInputs, numExternalInputs);
    const auto runtime = kernelspec::dispatchSlot(described);
    // ADR-0194 phase-4 witness (ArtifactCacheWitness.h): the pipeline-cache lookups recordOp makes are this slot's.
    const kernelspec::ArtifactLookupScope witnessScope(slotIndex, slotIndex, runtime);
    RandomGenerator* randomState = slotGenerator(slot, runtime);
    const ScopedVulkanPrecomputedRecordOpDispatch precomputedDispatchGuard(&described, &runtime);
    if (!recorder->recordOp(described, slot, slotInputs.data(), static_cast<int>(slotInputs.size()),
                            slotOutputs.data(), static_cast<int>(slotOutputs.size()), randomState, nullptr,
                            slotIndex)) {
      reason = "vulkan_record_op_failed: slot " + std::to_string(slotIndex) + ": " +
               recorder->lastRecordFailureReason();
      return false;
    }
    entry.wasCompiled = true;
    entry.reason = "recorded Vulkan emitted program artifact=" + recorder->lastRecordedProgramArtifact();
    audit.push_back(std::move(entry));
    return true;
  };

  // The fused runs: the whole segment when the central range admission takes
  // it, otherwise the shared greedy partition (laneDispatchRuns, the same
  // partition Triton's planner runs), so one refused edge splits the segment
  // there instead of recording every slot alone. Each candidate is also
  // checked against this recording's live arrays: Vulkan binds one buffer per
  // DataBuffer, and a range's stages bind every range argument, so a stored
  // output may not share a buffer span with another range operand
  // (rangeStorageHazard; each DataBuffer is its own address space). A device
  // without buffer device addresses binds every operand as a descriptor, so
  // a range whose widest stage needs more storage-buffer bindings than one
  // dispatch carries is refused there, splitting the range before the
  // pipeline layout would fail.
  std::vector<LaneDispatchRun> runs;
  kernelspec::DeviceProfile rangeDevice;
  if (end > start && kernelspec::findDeviceProfile(kernelspec::kEngineVulkan, deviceId, rangeDevice).empty()) {
    kernelspec::RegisteredLaneTables tables;
    const bool haveTables = kernelspec::findLaneTables(kernelspec::kEngineVulkan, tables) && tables.traits != nullptr;
    const VulkanDeviceCaps* caps = handle->getDeviceCaps();
    // Register-constrained 16-wide GPUs without native FP16/INT64/HW-FP32-denorms (Broadcom V3D 4.2,
    // 64 physical registers, where Mesa V3DV nir_inline_functions inlines SoftFloat32/transcendentals
    // into the entry point) hang for minutes in VIR register allocation on long fused ranges
    // (e.g. 16-op spline quadratic with div/sqrt or 7-op erf chains). Modern 16-wide mobile GPUs
    // with native FP16, INT64, and HW FP32 denorms (e.g. ARM Mali-G715) emit compact hardware ops
    // with zero SoftFloat32 inlining and benefit heavily from full epilogue fusion
    // (ggml_qmatmul+swish_mul/sigmoid/add+softplus+multiply, swish+multiply, sigmoid+multiply).
    const bool softFloatNarrowSubgroupGpu =
        caps != nullptr && caps->subgroupSize > 0 && caps->subgroupSize <= 16 &&
        (!caps->fp16 || !caps->int64 || (caps->denormPreserveMask & 0x2u) == 0);
    const LaneRangeCheck check = [&](const LaneSegmentAdmission& candidate,
                                     const kernelspec::DispatchRangePlan& plan) -> std::string {
      int maxFusedOpsLimit = softFloatNarrowSubgroupGpu ? 4 : 0;
      int maxFusedWeightLimit = softFloatNarrowSubgroupGpu ? 6 : 0;
      if (kernelspec::hasActiveKernelTunings() && !candidate.members.empty()) {
        kernelspec::KernelTuningQuery tq;
        tq.backend = "vulkan";
        tq.deviceName = !rangeDevice.acceleratorName.empty() ? rangeDevice.acceleratorName : rangeDevice.deviceId;
        tq.opName = candidate.members.front().slot.opName;
        const kernelspec::ResolvedKernelTuning tr = kernelspec::resolveKernelTuning(tq);
        if (tr.matched) {
          if (tr.config.maxFusedOps > 0) maxFusedOpsLimit = tr.config.maxFusedOps;
          if (tr.config.maxFusedExprWeight > 0) maxFusedWeightLimit = tr.config.maxFusedExprWeight;
        }
      }
      if ((maxFusedOpsLimit > 0 || maxFusedWeightLimit > 0) && candidate.members.size() >= 2) {
        if (maxFusedOpsLimit > 0 && static_cast<int>(candidate.members.size()) > maxFusedOpsLimit) {
          return "fused range length capped at " + std::to_string(maxFusedOpsLimit) + " ops";
        }
        if (maxFusedWeightLimit > 0) {
          int weightedExprCost = 0;
          for (const kernelspec::RowDispatch& member : candidate.members) {
            if (member.kind != kernelspec::RowProgramKind::MAP) {
              weightedExprCost += 3;
              continue;
            }
            const kernelspec::KernelSpec* spec =
                member.programSpec != nullptr ? member.programSpec : member.row;
            if (spec == nullptr || spec->body.nodes().empty()) {
              weightedExprCost += 1;
              continue;
            }
            for (const kernelspec::ExprNode& node : spec->body.nodes()) {
              switch (node.op) {
                case kernelspec::ExprOp::INPUT:
                case kernelspec::ExprOp::SCALAR_PARAM:
                case kernelspec::ExprOp::CONST_F:
                  break;
                case kernelspec::ExprOp::DIV:
                case kernelspec::ExprOp::SQRT:
                case kernelspec::ExprOp::POW:
                case kernelspec::ExprOp::EXP:
                case kernelspec::ExprOp::EXPM1:
                case kernelspec::ExprOp::LOG:
                case kernelspec::ExprOp::LOG1P:
                case kernelspec::ExprOp::SIN:
                case kernelspec::ExprOp::COS:
                case kernelspec::ExprOp::TAN:
                case kernelspec::ExprOp::SINH:
                case kernelspec::ExprOp::COSH:
                case kernelspec::ExprOp::TANH:
                case kernelspec::ExprOp::ASIN:
                case kernelspec::ExprOp::ACOS:
                case kernelspec::ExprOp::ATAN:
                case kernelspec::ExprOp::ATAN2:
                case kernelspec::ExprOp::ASINH:
                case kernelspec::ExprOp::ACOSH:
                case kernelspec::ExprOp::ATANH:
                case kernelspec::ExprOp::ERF:
                case kernelspec::ExprOp::ERFC:
                case kernelspec::ExprOp::FMOD:
                  weightedExprCost += 4;
                  break;
                default:
                  weightedExprCost += 1;
                  break;
              }
            }
          }
          if (weightedExprCost > maxFusedWeightLimit) {
            return "fused range ExprOp weight capped at " + std::to_string(maxFusedWeightLimit);
          }
        }
      }
      if (haveTables && candidate.members.size() >= 2) {
        const kernelspec::LaneTableTraits& traits = tables.traits(tables.accessor);
        for (size_t mIdx = 0; mIdx < candidate.members.size(); ++mIdx) {
          const kernelspec::RowDispatch& member = candidate.members[mIdx];
          if (member.kind == kernelspec::RowProgramKind::MATMUL && member.slot.opName == "matmul") {
            const kernelspec::KernelStages mStages = kernelspec::dispatchStages(member, traits);
            VulkanCoalescedMatmulPlan coalescedPlan;
            if (mIdx == 0 && planVulkanCoalescedMatmulRange(candidate.members, plan, mStages, rangeDevice, coalescedPlan)) {
              // Dedicated coalesced matmul + cast epilogue handles this fused pair directly.
              continue;
            }
            if (planVulkanCoalescedMatmul(member, mStages, 0, rangeDevice, coalescedPlan)) {
              return "matmul uses dedicated coalesced shared-memory lowering";
            }
          }
        }
      }
      const std::string hazard =
          rangeStorageHazard(plan, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                             StorageOriginOf([](DataBuffer* buffer, StorageOrigin& origin) {
                               if (buffer == nullptr) return false;
                               origin.space = buffer;
                               origin.base = 0;
                               return true;
                             }),
                             &candidate.members);
      if (!hazard.empty()) return "Vulkan range storage hazard: " + hazard;
      if (caps == nullptr || caps->bufferDeviceAddress) return "";
      const uint32_t limit = vulkanMaxStorageBuffersPerDispatch(*caps);
      if (limit == 0) return "";
      if (!haveTables) return "no Vulkan lane tables are registered";
      const kernelspec::KernelStages stages =
          kernelspec::dispatchRangeStages(candidate.members, plan, tables.traits(tables.accessor));
      if (!stages.ok()) return stages.rejection;
      size_t widestScratch = 0;
      for (const kernelspec::KernelStage& stage : stages.stages)
        widestScratch = std::max(widestScratch, stage.scratch.size());
      // Every range argument, the stage's scratch and the operand
      // element-offset table (VulkanSegmentRecorder::recordRange).
      const size_t bindings = plan.kernel.inputs.size() + plan.kernel.outputs.size() + widestScratch + 1;
      if (bindings > limit)
        return "the range binds " + std::to_string(bindings) + " storage buffers in one dispatch but the device " +
               "carries " + std::to_string(limit) + " and has no buffer device addresses";
      return "";
    };
    runs = laneDispatchRuns(kernelspec::kEngineVulkan, rangeDevice, request, slots, start, end, totalSlots, check);
  }

  int nextSlot = start;
  for (const LaneDispatchRun& run : runs) {
    if (!run.fused()) continue;
    bool runHasElidedSlot = false;
    for (int rangeSlot = run.first; rangeSlot <= run.last; ++rangeSlot) {
      if (frozenConstantOutputReady(slots[rangeSlot]) ||
          deadMetadataSlot[static_cast<size_t>(rangeSlot - start)]) {
        runHasElidedSlot = true;
        break;
      }
    }
    if (runHasElidedSlot) continue;
    for (; nextSlot < run.first; ++nextSlot)
      if (!recordSlot(nextSlot)) return false;
    // The pipeline-cache lookups recordRange makes are this run's program.
    const kernelspec::ArtifactLookupScope witnessScope(run.first, run.last, &run.admission.members);
    if (recorder->recordRange(run.admission, slots, run.first, run.last, totalSlots, externalInputs,
                              numExternalInputs, outputSlots, totalOutputSlots, nullptr)) {
      segmentRecordsDeviceWork = true;
      // An admitted run is one program over all of [run.first, run.last], so
      // every slot of it runs inside the recorded program.
      const std::string rangeReason = "recorded in Vulkan fused range [" + std::to_string(run.first) + "," +
                                      std::to_string(run.last) + "] program artifact=" +
                                      recorder->lastRecordedProgramArtifact();
      for (int rangeSlot = run.first; rangeSlot <= run.last; ++rangeSlot) {
        CompilationAuditEntry entry;
        entry.slotIndex = rangeSlot;
        entry.opName = slots[rangeSlot].ident.opName;
        entry.wasCompiled = true;
        entry.reason = rangeReason;
        audit.push_back(std::move(entry));
      }
      nextSlot = run.last + 1;
    } else if (!recorder->lastRecordAdmissionRejected()) {
      reason = "vulkan_record_range_failed: [" + std::to_string(run.first) + "," + std::to_string(run.last) +
               "]: " + recorder->lastRecordFailureReason();
      return false;
    }
    // else: recordRange declined once the combined argument boundary was
    // built (a device- or layout-shaped admission answer); the run's slots
    // record one by one below.
  }
  for (; nextSlot <= end; ++nextSlot)
    if (!recordSlot(nextSlot)) return false;

  // Flush the dependency-aware wavefront scheduler into the command buffer
  // before checking dispatch counts and ending capture.
  wavefrontScope.flush();

  // A segment whose device-work slots all had empty outputs records no dispatch
  // on purpose (recordOp's empty-tensor no-op, CUDA's early return for
  // zero-length launches); only an unexplained empty recording fails.
  if (segmentRecordsDeviceWork && handle->getNumDispatches() <= 0 && recorder->deliberateNoOpCount() <= 0) {
    reason = "vulkan_capture_finalize_failed: segment recorded zero dispatches";
    return false;
  }
  if (!handle->endCapture(stream) || !handle->finalize()) {
    reason = "vulkan_capture_finalize_failed: " + handle->lastReplayFailureReason();
    return false;
  }
  handle->setRecorder(std::move(recorder));
  handle->snapshotExternalAddresses(externalInputs, numExternalInputs);
  if (auto* oldHandle = dynamic_cast<VulkanReplayHandle*>(seg.exec.replayHandle.get())) {
    eraseVulkanDdeGrownKey(oldHandle);
  }
  seg.exec.replayHandle = std::move(owned);
  return true;
}

// Bind THIS call's values to the segment's recording and submit it: live
// runtime-state words (iArgs, plan generator), every binding re-resolved to the
// live externalInputs / outputSlots, the host-newer uploads and rebinds, then
// the replay. A recording whose bindings can no longer be rebound in place (a
// frozen input's size changed, or the runtime-state descriptor selects another
// artifact) is re-recorded against the live arrays first: Vulkan bakes buffer
// handles, so such a recording cannot serve this call.
Status replaySegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                     NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                     int deviceId, VulkanExecutionStream* stream, bool& reRecorded) {
  reRecorded = false;
  auto rerecord = [&](const char* why) -> Status {
    std::vector<kernelspec::DeviceProfile> devices;
    // The segment was already admitted; skip the redundant full
    // kernelLaneSlotRejection pass and validate device profiles only.
    // recordSegment -> recordOp still runs full dispatchSlot/dispatchStages
    // admission on every slot and rejects cleanly if any dynamic extent fails.
    const std::string rejection =
        resolveRecordingDevices(slots, seg.def.startSlot, seg.def.endSlot, deviceId, devices);
    if (!rejection.empty()) {
      return publishFailure(seg, std::string(why) + ": vulkan_segment_contains_unrecordable_op: " + rejection,
                            Status::KERNEL_FAILURE);
    }
    std::vector<CompilationAuditEntry> audit;
    std::string reason;
    if (!recordSegment(request, seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                       request.totalSlots, deviceId, devices, stream, audit, reason)) {
      return publishFailure(seg, std::string(why) + ": " + reason, Status::KERNEL_FAILURE);
    }
    DSP_DIAG(BACKEND, "%s re-recorded (%s)", segmentLabel(seg).c_str(), why);
    reRecorded = true;
    return Status::OK;
  };

  // Every defect below is on a segment this lane already admitted and sealed:
  // KERNEL_FAILURE, never BAD_GRAPH. BAD_GRAPH means a pre-execution rejection
  // to the generic path, which would hand the sealed segment to another owner
  // (EMULATED_REPLAY under AUTO) instead of failing.
  auto* handle = dynamic_cast<VulkanReplayHandle*>(seg.exec.replayHandle.get());
  if (handle == nullptr || handle->getRecorder() == nullptr || !handle->isReady()) {
    return publishFailure(seg, "vulkan_replay_handle_invalid: the segment has no ready recording",
                          Status::KERNEL_FAILURE);
  }
  if (handle->getDeviceId() != deviceId) {
    return publishFailure(seg,
                          "vulkan_replay_handle_invalid: recorded on device " +
                              std::to_string(handle->getDeviceId()) + ", executing on device " +
                              std::to_string(deviceId),
                          Status::KERNEL_FAILURE);
  }
  if (!handle->replayDoesCompute() && handle->getRecorder()->deliberateNoOpCount() <= 0) {
    bool segmentRecordsDeviceWork = false;
    for (int slotIndex = seg.def.startSlot; slotIndex <= seg.def.endSlot && !segmentRecordsDeviceWork; ++slotIndex) {
      segmentRecordsDeviceWork =
          slotRecordsDeviceWork(slots[slotIndex]) &&
          (seg.def.allFrozenConstants || !slots[slotIndex].frozenConstantSlot());
    }
    if (segmentRecordsDeviceWork) {
      return publishFailure(seg, "vulkan_replay_handle_invalid: the recording dispatches no compute for device work",
                            Status::KERNEL_FAILURE);
    }
  }

  using HiClock = std::chrono::steady_clock;
  const bool diagSegTiming = dspDiagEnabled(DSP_DIAG_TIMING) && seg.exec.executionCount >= 1 && seg.exec.executionCount <= 6;
  const auto tSeg0 = diagSegTiming ? HiClock::now() : HiClock::time_point{};

  // Live values are a separate channel from pointers. A central source-class
  // or immutable policy change selects another canonical artifact/descriptor
  // ABI; only this segment's recording is replaced.
  const int start = seg.def.startSlot;
  const int end = seg.def.endSlot;
  bool runtimeBound = handle->getRecorder()->reuseUnchangedRuntimeState(
      slots, seg.exec.runtimeValueGeneration);
  if (!runtimeBound) {
    runtimeBound = handle->getRecorder()->refreshRuntimeStateBindings(
        [&](int slotIndex, bool needsGenerator, VulkanSegmentRecorder::RuntimeStateValues& values) {
          if (slotIndex < start || slotIndex > end) return false;
          const auto& slotArgs = slots[slotIndex].args;
          if (slotArgs.numIArgs < 0 || (slotArgs.numIArgs > 0 && slotArgs.iArgs == nullptr)) {
            THROW_EXCEPTION("current native slot has invalid runtime IArgs");
          }
          if (slotArgs.numTArgs < 0 || (slotArgs.numTArgs > 0 && slotArgs.tArgs == nullptr)) {
            THROW_EXCEPTION("current native slot has invalid runtime tArgs");
          }
          values.iArgsView = slotArgs.iArgs;
          values.numIArgsView = slotArgs.numIArgs;
          values.tArgsView = slotArgs.tArgs;
          values.numTArgsView = slotArgs.numTArgs;
          if (needsGenerator) {
            if (slots[slotIndex].runtimeRandomGenerator == nullptr) return false;
            values.generator = slots[slotIndex].runtimeRandomGenerator;
          }
          return true;
        });
    if (runtimeBound) {
      handle->getRecorder()->noteRuntimeStateSource(slots, seg.exec.runtimeValueGeneration);
    }
  }
  if (!runtimeBound) {
    if (!handle->getRecorder()->needsRecaptureAfterFailedPrepare()) {
      return publishFailure(seg,
                            "vulkan_runtime_values_stale: " +
                                handle->getRecorder()->lastPrepareReplayInputsFailureReason(),
                            Status::KERNEL_FAILURE);
    }
    const Status rerecorded = rerecord("vulkan_runtime_compilation_descriptor_changed");
    if (rerecorded != Status::OK) return rerecorded;
    handle = dynamic_cast<VulkanReplayHandle*>(seg.exec.replayHandle.get());
  }
  const auto tAfterRt = diagSegTiming ? HiClock::now() : HiClock::time_point{};

  // Re-resolve every binding that originated as a direct external input to
  // THIS call's externalInputs, and every intra-segment producer binding to the
  // live outputSlots, before validating staleness: a recorded binding's
  // DataBuffer is a raw pointer captured at record time, which a plan-cache
  // checkout replayed under another owner, or a view over a caller array closed
  // between calls, would otherwise leave dangling. CUDA graph replay resolves
  // the same arrays fresh on every call.
  handle->getRecorder()->refreshExternalInputBindings(externalInputs, numExternalInputs, outputSlots,
                                                      totalOutputSlots);
  const auto tAfterExt = diagSegTiming ? HiClock::now() : HiClock::time_point{};
  if (!handle->getRecorder()->prepareReplayInputs(stream)) {
    if (!handle->getRecorder()->needsRecaptureAfterFailedPrepare()) {
      // The captured binding's destination is gone with no successor, or the
      // caller's replacement is not a valid Vulkan allocation.
      return publishFailure(seg,
                            "vulkan_replay_inputs_stale: " +
                                handle->getRecorder()->lastPrepareReplayInputsFailureReason(),
                            Status::KERNEL_FAILURE);
    }
    // A frozen input's shape/size changed since the recording: a rebind into
    // the recorded buffer cannot fix that, the command buffer is sized for the
    // old shape. `handle` is replaced by the re-recording.
    const Status rerecorded = rerecord("vulkan_replay_input_size_changed");
    if (rerecorded != Status::OK) return rerecorded;
    handle = dynamic_cast<VulkanReplayHandle*>(seg.exec.replayHandle.get());
    handle->getRecorder()->refreshExternalInputBindings(externalInputs, numExternalInputs, outputSlots,
                                                        totalOutputSlots);
    if (!handle->getRecorder()->prepareReplayInputs(stream)) {
      return publishFailure(seg,
                            "vulkan_replay_inputs_stale after re-recording: " +
                                handle->getRecorder()->lastPrepareReplayInputsFailureReason(),
                            Status::KERNEL_FAILURE);
    }
  }
  const auto tAfterPrep = diagSegTiming ? HiClock::now() : HiClock::time_point{};
  if (!handle->replay(stream)) {
    // The inputs looked valid but the queue submission failed (or the device
    // was lost): VulkanReplayHandle::lastReplayFailureReason() names the call.
    return publishFailure(seg, "vulkan_replay_submission_failed: " + handle->lastReplayFailureReason(),
                          Status::KERNEL_FAILURE);
  }
  const auto tAfterSub = diagSegTiming ? HiClock::now() : HiClock::time_point{};
  handle->getRecorder()->markReplayOutputs();
  if (diagSegTiming) {
    const auto tAfterMark = HiClock::now();
    auto usOf = [](HiClock::time_point a, HiClock::time_point b) -> double {
      return std::chrono::duration<double, std::micro>(b - a).count();
    };
    DSP_DIAG(TIMING,
             "VULKAN_SEG_REPLAY_BREAKDOWN seg[%d-%d] rt_us=%.1f ext_us=%.1f prep_us=%.1f sub_us=%.1f mark_us=%.1f total_us=%.1f",
             seg.def.startSlot, seg.def.endSlot, usOf(tSeg0, tAfterRt), usOf(tAfterRt, tAfterExt),
             usOf(tAfterExt, tAfterPrep), usOf(tAfterPrep, tAfterSub), usOf(tAfterSub, tAfterMark),
             usOf(tSeg0, tAfterMark));
  }
  // Every binding was re-resolved to this call's live arrays above, so the
  // replayed arguments are current by construction (the plan's pointer-
  // stability verdict reads the arg generation; TritonGraphBackend marks it
  // the same way after binding its live arrays).
  seg.exec.markArgsCurrent();
  // ADR-0145: no device-status-word read back here. The plan validated every
  // runtime operand guard of this call from the host before dispatching it.
  return Status::OK;
}

// G1 / ADR-0144: Vulkan's DynamicExtentCountReader. The ONE host-blocking wait
// on the data-dependent path (ADR-0144 extends Triton's scoped exception to
// Vulkan): VulkanReplayHandle::replay() only queues, so waitForReplayIdle()
// makes the compaction dispatch's count write visible before the checked
// synchronous device-to-host copy every other Vulkan readback uses.
class VulkanCompactionCountReader : public kernelspec::DynamicExtentCountReader {
 public:
  explicit VulkanCompactionCountReader(VulkanReplayHandle* handle) : handle_(handle) {}

  bool readBackCount(int slotIndex, const kernelspec::CoordinateCompactionContract& /*contract*/,
                     void* /*stream*/, LongType& outCount, std::string& reason) override {
    if (handle_ == nullptr) {
      reason = "no Vulkan replay handle for data-dependent slot " + std::to_string(slotIndex);
      return false;
    }
    VulkanSegmentRecorder* recorder = handle_->getRecorder();
    if (recorder == nullptr) {
      reason = "no Vulkan segment recorder for data-dependent slot " + std::to_string(slotIndex);
      return false;
    }
    int scratchIndex = -1;
    size_t byteOffset = 0;
    if (!recorder->compactionTotalScratchForSlot(slotIndex, scratchIndex, byteOffset)) {
      reason = "no recorded compaction-total scratch for data-dependent slot " + std::to_string(slotIndex);
      return false;
    }
    void* deviceToken = nullptr;
    size_t scratchBytes = 0;
    if (!recorder->scratchBindingAt(static_cast<size_t>(scratchIndex), deviceToken, scratchBytes) ||
        deviceToken == nullptr) {
      reason = "the recorded compaction-total scratch buffer for slot " + std::to_string(slotIndex) +
               " is no longer bound";
      return false;
    }
    if (byteOffset + sizeof(LongType) > scratchBytes) {
      reason = "recorded count offset exceeds the cached scratch buffer for slot " + std::to_string(slotIndex);
      return false;
    }
    const VkResult waitResult = handle_->waitForReplayIdle();
    if (waitResult != VK_SUCCESS) {
      reason = "waitForReplayIdle failed (VkResult=" + std::to_string(static_cast<int>(waitResult)) +
               ") before reading the data-dependent count for slot " + std::to_string(slotIndex);
      return false;
    }
    void* srcDevice = static_cast<uint8_t*>(deviceToken) + byteOffset;
    if (!VulkanMemoryPool::getInstance().copyDeviceToHost(&outCount, srcDevice, sizeof(LongType))) {
      reason = "device-to-host count readback failed for data-dependent slot " + std::to_string(slotIndex);
      return false;
    }
    return true;
  }

 private:
  VulkanReplayHandle* handle_;
};

}  // namespace

VulkanGraphBackend::VulkanGraphBackend() { ensureVulkanKernelLaneMetadata(); }

VulkanGraphBackend& VulkanGraphBackend::getInstance() {
  static VulkanGraphBackend instance;
  return instance;
}

bool VulkanGraphBackend::isAvailable() const {
  // getContext lazily creates the device's canonical context, which registers
  // its kernelspec::DeviceProfile -- the device every admission is asked on.
  VulkanDeviceContext* context = VulkanDeviceContext::getContext(VulkanDeviceManager::currentDeviceId());
  return context != nullptr && !context->isLost();
}

bool VulkanGraphBackend::isResolvable(const GraphBackendRequest& request) const {
  // GEM_TRITON: isTritonAvailable() reports Triton on Vulkan because this
  // compiler-enabled MLIR/SPIR-V lane services the request; GEM_PORTABLE_REPLAY
  // and GEM_CUDA_GRAPHS (the platform's graph capture/replay, ADR-0061): the
  // Vulkan artifact's recorder is this lane's recording. Without it a
  // capturable CUDA_GRAPHS segment had no candidate and no platform recorder,
  // so the strict mode rejected it as an unlowered fallback. The recording's
  // shape pre-pass comes from planningPolicy(), not the mode contract.
  return request.executionMode == GraphExecutionMode::GEM_VULKAN ||
         request.executionMode == GraphExecutionMode::GEM_AUTO ||
         request.executionMode == GraphExecutionMode::GEM_CUDA_GRAPHS ||
         request.executionMode == GraphExecutionMode::GEM_TRITON ||
         request.executionMode == GraphExecutionMode::GEM_PORTABLE_REPLAY;
}

int VulkanGraphBackend::resolutionPriority(const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_VULKAN ? 1000 : 700;
}

const char* VulkanGraphBackend::kernelLaneEngine() const { return kernelspec::kEngineVulkan; }

GraphBackendPlanningPolicy VulkanGraphBackend::planningPolicy(const GraphBackendRequest& request) const {
  auto policy = GraphBackend::planningPolicy(request);
  // compileSegment leaves a ready VulkanReplayHandle on seg.exec.replayHandle;
  // the plan seals the segment on it and executeSegment replays it.
  policy.artifactKind = GraphBackendArtifactKind::BACKEND_REPLAY_HANDLE;
  // The recording bakes each slot's shapes and buffer bindings.
  policy.requiresShapePrePass = true;
  policy.requiresSuccessfulShapePrePass = true;
  // Admission is per slot, so the plan splits where no slot of a range is
  // admitted instead of offering the lane a range it would fail to record.
  policy.requiresCapabilityPartitioning = true;
  // Every admitted slot becomes its own device kernel; no helper body runs.
  policy.lowersEverySlotOnDevice = true;
  // Compaction ops (where_np, unique, ...) grow, record, replay and shrink in
  // executeSegment (vulkanLaneTableTraits() states the same fact for central
  // admission: dataDependentExtents).
  policy.supportsDataDependentExtents = true;
  // recordSegment fuses only laneDispatchRuns ranges its check finds free of a
  // rangeStorageHazard on the live buffers, and records every other slot as its
  // own dispatch behind the capture barriers.
  policy.partitionsRangesByLiveStorage = true;
  return policy;
}

// ── Admission ────────────────────────────────────────────────────────────────

std::string VulkanGraphBackend::slotRejection(const GraphBackendRequest& request, NativeSlot* slots,
                                              int slotIndex) {
  if (slots == nullptr || slotIndex < 0) return "no slot " + std::to_string(slotIndex);
  if (!slotRecordsDeviceWork(slots[slotIndex])) return "";
  ensureVulkanKernelLaneMetadata();
  std::string rejection = laneSlotRejection(request, slots, slotIndex);
  if (!rejection.empty()) {
    kernelspec::DeviceProfile device;
    if (slotDeviceProfile(request, slots, slotIndex, device).empty() &&
        isRawBufferCopySlot(device, request, slots, slotIndex)) {
      return "";
    }
  }
  return rejection;
}

bool VulkanGraphBackend::canResolveSlot(const GraphBackendRequest& request, NativeSlot* slots, int slotIndex) {
  return slotRejection(request, slots, slotIndex).empty();
}

std::string VulkanGraphBackend::segmentRejection(const GraphBackendRequest& request, NativeSlot* slots, int start,
                                                 int end) {
  if (slots == nullptr || start < 0 || end < start) {
    return "invalid range " + std::to_string(start) + "-" + std::to_string(end);
  }
  const int memoTotalSlots = request.totalSlots > 0 ? request.totalSlots : (end + 1);
  VulkanScopedAdmissionMemoGuard memoGuard(slots, memoTotalSlots, end > start);
  int recordingOrdinal = -1;
  bool hasCachedOrdinal = false;
  int cachedTargetDeviceId = std::numeric_limits<int>::min();
  int cachedOrdinal = -1;
  for (int slotIndex = start; slotIndex <= end; ++slotIndex) {
    if (!slotRecordsDeviceWork(slots[slotIndex])) continue;
    const std::string reason = slotRejection(request, slots, slotIndex);
    if (!reason.empty()) {
      return "slot " + std::to_string(slotIndex) + " op '" + slots[slotIndex].ident.opName + "': " + reason;
    }
    int slotOrdinal = -1;
    if (hasCachedOrdinal && slots[slotIndex].targetDeviceId == cachedTargetDeviceId) {
      slotOrdinal = cachedOrdinal;
    } else {
      kernelspec::DeviceProfile device;
      const std::string undescribed = slotDeviceProfile(request, slots, slotIndex, device);
      if (!undescribed.empty()) return undescribed;
      slotOrdinal = device.ordinal;
      hasCachedOrdinal = true;
      cachedTargetDeviceId = slots[slotIndex].targetDeviceId;
      cachedOrdinal = slotOrdinal;
    }
    if (recordingOrdinal < 0) {
      recordingOrdinal = slotOrdinal;
    } else if (slotOrdinal != recordingOrdinal) {
      return "slot " + std::to_string(slotIndex) + " is placed on Vulkan device " + std::to_string(slotOrdinal) +
             " but the range records on device " + std::to_string(recordingOrdinal);
    }
  }
  return "";
}

bool VulkanGraphBackend::canResolveSegment(const GraphBackendRequest& request, NativeSlot* slots, int start,
                                           int end) {
  return segmentRejection(request, slots, start, end).empty();
}

bool VulkanGraphBackend::canFuseSegment(NativeSlot* slots, int start, int end) {
  // totalSlots 0: the consumers past the range are unknown.
  GraphBackendRequest request{};
  return segmentRejection(request, slots, start, end).empty();
}

// ── Compilation ──────────────────────────────────────────────────────────────

bool VulkanGraphBackend::compileSegment(GraphSegment& seg, NativeSlot* slots, NDArray** externalInputs,
                                        int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                                        LongType shapeKey, int totalSlots, int* requestedOutputSlotIndices,
                                        int numRequestedOutputs) {
  GraphBackendRequest request{};
  request.totalSlots = totalSlots;
  request.requestedOutputSlotIndices = requestedOutputSlotIndices;
  request.numRequestedOutputs = numRequestedOutputs;
  return compileSegment(request, seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                        shapeKey, totalSlots, requestedOutputSlotIndices, numRequestedOutputs);
}

bool VulkanGraphBackend::compileSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                                        NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                                        int totalOutputSlots, LongType shapeKey, int totalSlots,
                                        int* /*requestedOutputSlotIndices*/, int /*numRequestedOutputs*/) {
  const int start = seg.def.startSlot;
  const int end = seg.def.endSlot;
  const int recordSlots = totalSlots > 0 ? totalSlots : request.totalSlots;
  const int memoTotalSlots = recordSlots > 0 ? recordSlots : (end + 1);
  VulkanScopedAdmissionMemoGuard memoGuard(slots, memoTotalSlots, end > start);
  std::vector<CompilationAuditEntry> audit;
  // The segment's own copy is the authoritative one: this backend is one
  // process-wide instance, so between this call and the resolver's read of
  // getLastCompilationAudit() another plan's compileSegment can overwrite
  // lastCompilationAudit_ (GraphBackendResolver reads the shared copy only when
  // the segment's is empty). Writing it on every path also keeps an earlier
  // compile's audit from surviving on a re-lowered segment.
  auto publishAudit = [this, &audit, &seg]() {
    seg.compilationAudit = audit;
    std::lock_guard<std::mutex> lock(auditMutex_);
    lastCompilationAudit_ = audit;
  };
  auto declineAll = [&](const std::string& reason) {
    audit.clear();
    for (int slotIndex = start; slotIndex <= end; ++slotIndex) {
      CompilationAuditEntry entry;
      entry.slotIndex = slotIndex;
      entry.opName = slots[slotIndex].ident.opName;
      entry.reason = reason;
      audit.push_back(std::move(entry));
    }
    publishAudit();
    // A decline is not a failure: the audit is its only channel (the cascade
    // reports it if no lane admits the range). Writing the launch context's
    // error reference here would leave a stale error behind whenever another
    // lane then runs the range successfully.
    DSP_DIAG(BACKEND, "%s declined: %s", segmentLabel(seg).c_str(), reason.c_str());
    return false;
  };

  const int deviceId = VulkanDeviceManager::currentDeviceId();
  VulkanDeviceContext* deviceContext = VulkanDeviceContext::getContext(deviceId);
  VulkanExecutionStream* stream = segmentStream(deviceId);
  if (stream == nullptr || deviceContext == nullptr || deviceContext->isLost()) {
    return declineAll("vulkan_execution_context_unavailable on device " + std::to_string(deviceId));
  }
  VulkanExecutionStreamGuard streamGuard(stream);

  // Compiling and admitting are one decision: the per-slot central admission
  // on the device this segment records on.
  std::vector<kernelspec::DeviceProfile> devices;
  const std::string rejection = admitOnRecordingDevice(request, slots, start, end, deviceId, devices);
  if (!rejection.empty()) return declineAll("vulkan_segment_contains_unrecordable_op: " + rejection);

  if (seg.def.rangeHasDataDependentExtent) {
    if (areDataDependentOutputsAlreadyGrown(slots, start, end, externalInputs, numExternalInputs, outputSlots,
                                            totalOutputSlots)) {
      std::string reason;
      if (!recordSegment(request, seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                         recordSlots, deviceId, devices, stream, audit, reason)) {
        return declineAll(reason);
      }
      bool postCanReuse = true;
      const uint64_t postKey = computeVulkanDataDependentGrownKey(
          request, deviceId, start, end, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
          postCanReuse);
      auto* recordedHandle = dynamic_cast<VulkanReplayHandle*>(seg.exec.replayHandle.get());
      if (postCanReuse && recordedHandle != nullptr) {
        storeVulkanDdeGrownKey(recordedHandle, postKey);
      }
      seg.exec.cachedShapeKey = shapeKey;
      seg.def.shapeKeyState.markCompiled(shapeKey);
      publishAudit();
      DSP_DIAG(COMPILE,
               "VulkanGraphBackend: DDE seg[%d-%d] pre-recorded at grown bounds on device %d (shapeKey=%lld)",
               start, end, deviceId, static_cast<long long>(shapeKey));
      return true;
    }
    // A data-dependent output has its real extent only after an execution:
    // executeSegment grows every such output to its bound, records against the
    // grown arrays, replays and shrinks. Compilation is the admission alone.
    // Preserve an existing ready replay handle on this device so executeSegment
    // can reuse it once growDataDependentOutputs restores the upper-bound shape
    // and buffer (matching computeVulkanDataDependentGrownKey), avoiding a full
    // multi-stage re-recording on every invocation after the previous call's shrink.
    auto* oldHandle = dynamic_cast<VulkanReplayHandle*>(seg.exec.replayHandle.get());
    if (oldHandle != nullptr && oldHandle->isReady() && oldHandle->getDeviceId() == deviceId &&
        oldHandle->getRecorder() != nullptr) {
      seg.exec.cachedShapeKey = shapeKey;
      seg.def.shapeKeyState.markCompiled(shapeKey);
      audit = perSlotAudit(slots, start, end,
                           "admitted; preserving recorded Vulkan DDE replay handle for grown-key reuse");
      publishAudit();
      return true;
    }
    if (oldHandle != nullptr) {
      eraseVulkanDdeGrownKey(oldHandle);
    }
    seg.exec.replayHandle.reset();
    seg.exec.cachedShapeKey = 0;
    audit = perSlotAudit(slots, start, end,
                         "admitted; recorded at execution once data-dependent outputs grow to their bounds");
    publishAudit();
    return true;
  }

  // Reuse an already-recorded handle for this segment when its shape key and
  // device still match and the live runtime-state values (including any
  // ADR-0194 R1 unified range SHAPE_TABLE) bind without requiring recapture.
  if (seg.exec.cachedShapeKey == shapeKey && seg.exec.replayHandle != nullptr) {
    auto* existing = dynamic_cast<VulkanReplayHandle*>(seg.exec.replayHandle.get());
    if (existing != nullptr && existing->isReady() && existing->getDeviceId() == deviceId &&
        existing->getRecorder() != nullptr) {
      const bool runtimeOk = existing->getRecorder()->refreshRuntimeStateBindings(
          [&](int slotIndex, bool needsGenerator, VulkanSegmentRecorder::RuntimeStateValues& values) {
            if (slotIndex < start || slotIndex > end) return false;
            values.iArgs = slots[slotIndex].args.runtimeIArgs();
            values.tArgs = slots[slotIndex].args.runtimeTArgs();
            if (needsGenerator) {
              if (slots[slotIndex].runtimeRandomGenerator == nullptr) return false;
              values.generator = slots[slotIndex].runtimeRandomGenerator;
            }
            return true;
          });
      if (runtimeOk) {
        // GraphBackendResolver clears seg.compilationAudit before compileSegment(); always publish a fresh audit
        // covering [start, end] so the resolver never falls back to another segment's stale lastCompilationAudit_.
        audit = perSlotAudit(slots, start, end, "reused recorded Vulkan replay handle");
        publishAudit();
        return true;
      }
    }
  }

  std::string reason;
  if (!recordSegment(request, seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                     recordSlots, deviceId, devices, stream, audit, reason)) {
    return declineAll(reason);
  }
  seg.exec.cachedShapeKey = shapeKey;
  seg.def.shapeKeyState.markCompiled(shapeKey);
  publishAudit();
  DSP_DIAG(COMPILE, "VulkanGraphBackend: seg[%d-%d] recorded on device %d (shapeKey=%lld)", start, end, deviceId,
           static_cast<long long>(shapeKey));
  return true;
}

std::vector<CompilationAuditEntry> VulkanGraphBackend::getLastCompilationAudit() const {
  std::lock_guard<std::mutex> lock(auditMutex_);
  return lastCompilationAudit_;
}

// ── Execution ────────────────────────────────────────────────────────────────

Status VulkanGraphBackend::executeSegment(GraphSegment& seg, NativeSlot* slots, NDArray** externalInputs,
                                          int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                                          void* stream) {
  GraphBackendRequest request{};
  return executeSegment(request, seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                        stream, nullptr);
}

Status VulkanGraphBackend::executeSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                                          NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                                          int totalOutputSlots, void* stream) {
  return executeSegment(request, seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                        stream, nullptr);
}

Status VulkanGraphBackend::executeSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                                          NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                                          int totalOutputSlots, void* /*stream*/,
                                          DynamicOutputResizer* dynamicOutputResizer) {
  const int deviceId = VulkanDeviceManager::currentDeviceId();
  VulkanDeviceContext* deviceContext = VulkanDeviceContext::getContext(deviceId);
  VulkanExecutionStream* executionStream = segmentStream(deviceId);
  if (executionStream == nullptr || deviceContext == nullptr || deviceContext->isLost()) {
    // Executing means compileSegment admitted and sealed this segment: a lost
    // context now is an execution failure, not a pre-execution rejection.
    return publishFailure(seg, "vulkan_execution_context_unavailable on device " + std::to_string(deviceId),
                          Status::KERNEL_FAILURE);
  }
  VulkanExecutionStreamGuard streamGuard(executionStream);
  const int start = seg.def.startSlot;
  const int end = seg.def.endSlot;

  if (!seg.def.rangeHasDataDependentExtent) {
    bool reRecorded = false;
    return replaySegment(request, seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                         deviceId, executionStream, reRecorded);
  }

  // G1 / ADR-0144: GROW every data-dependent output to its upper bound, record
  // against the grown arrays, replay, then SHRINK each back to its true extent
  // (kernelspec::growDataDependentOutputs / shrinkDataDependentOutputs, shared
  // with Triton/OpenVINO/NVRTC/PTX).
  if (dynamicOutputResizer == nullptr) {
    return publishFailure(seg, "vulkan_data_dependent_segment_without_resizer", Status::KERNEL_FAILURE);
  }
  std::string growFailReason;
  if (kernelspec::growDataDependentOutputs(kernelspec::kEngineVulkan, deviceId, slots, start, end, externalInputs,
                                           numExternalInputs, outputSlots, totalOutputSlots, dynamicOutputResizer,
                                           growFailReason) != Status::OK) {
    return publishFailure(seg, "vulkan_grow_data_dependent_outputs_failed: " + growFailReason,
                          Status::KERNEL_FAILURE);
  }
  // Reuse the segment's recorded VulkanReplayHandle across executions when
  // growDataDependentOutputs restores identical post-grow shapes, small
  // host-constant control values, and output DataBuffer/special() identities
  // (resizeDynamicOutputSlotForBackend reuses the grown buffer zero-copy).
  // Any change to upper-bound shape, output buffer reallocation (e.g. after a
  // zero-count empty shrink), control tensor bytes, or compilation policy
  // misses this fingerprint and records fresh against the live grown arrays.
  bool preCanReuse = true;
  const uint64_t preKey = computeVulkanDataDependentGrownKey(
      request, deviceId, start, end, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
      preCanReuse);
  auto* existingHandle = dynamic_cast<VulkanReplayHandle*>(seg.exec.replayHandle.get());
  const bool reuseExisting = preCanReuse && existingHandle != nullptr && existingHandle->isReady() &&
                             existingHandle->getDeviceId() == deviceId &&
                             existingHandle->getRecorder() != nullptr &&
                             matchesVulkanDdeGrownKey(existingHandle, preKey);
  if (!reuseExisting) {
    std::vector<kernelspec::DeviceProfile> devices;
    // The segment was already admitted in compileSegment; validate device
    // profiles only (recordSegment -> recordOp runs full dispatchSlot /
    // dispatchStages admission on every slot against the grown shapes).
    const std::string rejection = resolveRecordingDevices(slots, start, end, deviceId, devices);
    if (!rejection.empty()) {
      return publishFailure(seg, "vulkan_segment_contains_unrecordable_op: " + rejection, Status::KERNEL_FAILURE);
    }
    std::vector<CompilationAuditEntry> audit;
    std::string reason;
    if (!recordSegment(request, seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                       request.totalSlots, deviceId, devices, executionStream, audit, reason)) {
      return publishFailure(seg, reason, Status::KERNEL_FAILURE);
    }
    bool postCanReuse = true;
    const uint64_t postKey = computeVulkanDataDependentGrownKey(
        request, deviceId, start, end, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
        postCanReuse);
    auto* recordedHandle = dynamic_cast<VulkanReplayHandle*>(seg.exec.replayHandle.get());
    if (postCanReuse && recordedHandle != nullptr) {
      storeVulkanDdeGrownKey(recordedHandle, postKey);
    }
  }
  bool reRecorded = false;
  const Status replayed = replaySegment(request, seg, slots, externalInputs, numExternalInputs, outputSlots,
                                        totalOutputSlots, deviceId, executionStream, reRecorded);
  if (replayed != Status::OK) return replayed;
  if (reRecorded) {
    bool postCanReuse = true;
    const uint64_t postKey = computeVulkanDataDependentGrownKey(
        request, deviceId, start, end, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
        postCanReuse);
    auto* recordedHandle = dynamic_cast<VulkanReplayHandle*>(seg.exec.replayHandle.get());
    if (postCanReuse && recordedHandle != nullptr) {
      storeVulkanDdeGrownKey(recordedHandle, postKey);
    }
  }

  VulkanCompactionCountReader countReader(dynamic_cast<VulkanReplayHandle*>(seg.exec.replayHandle.get()));
  std::string shrinkFailReason;
  if (kernelspec::shrinkDataDependentOutputs(kernelspec::kEngineVulkan, deviceId, slots, start, end, externalInputs,
                                             numExternalInputs, outputSlots, totalOutputSlots, dynamicOutputResizer,
                                             countReader, executionStream,
                                             // Proven, not hoped: Vulkan has no outer graph capture,
                                             // and this call recorded and enqueued the replay itself;
                                             // VulkanCompactionCountReader waits for that replay to go
                                             // idle before it reads the count.
                                             /*provenNonCaptured=*/true,
                                             shrinkFailReason) != Status::OK) {
    return publishFailure(seg, "vulkan_shrink_data_dependent_outputs_failed: " + shrinkFailReason,
                          Status::KERNEL_FAILURE);
  }
  return Status::OK;
}

}  // namespace graph
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
