/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <execution/LaunchContext.h>
#include <execution/KernelStatusRecord.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/DspHashUtils.h>
#include <graph/DspPhaseUtils.h>
#include <graph/DspSegmentHelpers.h>
#include <graph/DspSegmentLifecycle.h>
#include <graph/GraphReplayHandle.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/ModeContract.h>
#include <graph/NativeDynamicShapePlan.h>
#include <system/common.h>
#include <system/config/DispatchEpoch.h>
#include <graph/PlanExecutionContext.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/GraphBackend.h>
#include <graph/GraphBackendCommon.h>
#include <graph/GraphBackendResolver.h>
#include <graph/WrittenInputOverlap.h>
#include <graph/kernelspec/ArithmeticSequenceContract.h>
#include <graph/dispatch/ArithmeticSequenceContractSlot.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/LegacyIdentityKeys.h>
#include <graph/dispatch/DynamicOutputExtents.h>
#include <graph/dispatch/LaneSegmentAdmission.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/profiling/OpTimingTracker.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanDeviceManager.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <graph/vulkan/VulkanLaneMetadata.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <graph/vulkan/VulkanReplayHandle.h>

#include <graph/vulkan/VulkanPipelineCache.h>
#include <graph/vulkan/VulkanSegmentRecorder.h>
#include <helpers/MmulHelper.h>
#include <legacy/NativeOpExecutioner.h>
#include <memory/MemoryCounter.h>
#include <system/Environment.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <new>
#include <set>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace sd {
namespace kernelspec {
void beginBuildSegmentsConstSourceMemo(const graph::NativeSlot* slots, int numSlots);
void endBuildSegmentsConstSourceMemo();
}  // namespace kernelspec
namespace graph {

void beginBuildSegmentsAdmissionMemo(const NativeSlot* slots);
void endBuildSegmentsAdmissionMemo();

void vulkanPinGraphBakedAddress(void* ptr, int deviceId);
void vulkanUnpinGraphBakedAddress(void* ptr);

namespace {

Status vulkanPlanFailure(const std::string& detail, Status status = Status::KERNEL_FAILURE) {
  auto* errorReference = LaunchContext::defaultContext()->errorReference();
  const char* existing = errorReference->errorMessage();
  const std::string message =
      existing != nullptr && existing[0] != '\0'
          ? std::string(existing) + " [" + detail + "]"
          : detail;
  errorReference->setErrorCode(static_cast<int>(status));
  errorReference->setErrorMessage(message);
  return status;
}

struct ExecutionBinding {
  PlanExecutionContext* context = nullptr;
  void* previousDspStream = nullptr;
  int previousDevice = -1;
  // Device whose deferred-submission window this execution opened (null when
  // none was opened): every replay, staged upload and sampler stage of the
  // execution joins one vkQueueSubmit, flushed by the first host consumer or
  // by platformEndExecution -- CUDA's one-stream-per-step enqueue model.
  VulkanDeviceContext* deferredContext = nullptr;
};

struct SegmentDeviceBinding {
  bool active = false;
  int previousDevice = -1;
  void* previousDspStream = nullptr;
  // Bound device whose deferred-submission window this binding opened (null
  // when none was opened). The execution's window (ExecutionBinding) covers
  // only the plan's own device; this one gives a segment placed on another
  // device the same one-vkQueueSubmit batching for its replay and uploads.
  VulkanDeviceContext* deferredContext = nullptr;
};

VulkanExecutionStream* resolveExecutionStream(void* stream, int deviceId = -1) {
  if (stream != nullptr) {
    auto* resolved = VulkanExecutionStream::fromOpaque(stream, false);
    if (resolved == nullptr || (deviceId >= 0 && resolved->deviceId() != deviceId)) {
      return nullptr;
    }
    // The caller's stream belongs to the caller's device. While a segment is
    // bound to another device, its work runs on that device's DSP stream.
    const int current = VulkanDeviceManager::currentDeviceId();
    if (deviceId < 0 && current >= 0 && resolved->deviceId() != current) {
      auto* bound = VulkanExecutionStream::fromOpaque(dspGetExecutionStream(), false);
      return bound != nullptr && bound->deviceId() == current
                 ? bound
                 : VulkanExecutionStream::currentOrDefault(current);
    }
    return resolved;
  }
  return VulkanExecutionStream::currentOrDefault(deviceId);
}

int targetDeviceFor(const GraphSegment& segment, const NativeSlot* slots,
                    int numSlots, int fallbackDevice = -1) {
  if (segment.def.startSlot >= 0 && segment.def.startSlot < numSlots) {
    const int target = slots[segment.def.startSlot].targetDeviceId;
    if (target >= 0) return target;
  }
  // Unplaced segment: match CUDA's platformBindSegmentDevice (see
  // NativeDynamicShapePlan_cuda.cu:1335-1345), which only switches device for
  // an EXPLICIT per-slot placement (targetDeviceId >= 0) and otherwise always
  // runs wherever the caller already is -- it never consults a cached
  // replay-handle device. Falling back to
  // segment.exec.replayHandle->getDeviceId() here would permanently pin
  // an unplaced segment to whatever device happened to be current at its
  // FIRST compile. Once that diverged from the caller's actual current
  // device on any later call (e.g. a transient device switch elsewhere
  // during warmup/compile that had nothing to do with this segment's
  // placement), platformTryFrozenFastPath's spansDevices check would see a
  // permanent mismatch and take the expensive migrate/stage/cross-device-
  // copy path for every subsequent replay of this segment, for the rest of
  // the plan's life -- even though nothing ever asked for multi-device
  // placement. Always following the caller's current device for an unplaced
  // segment avoids that false divergence and matches CUDA's contract.
  return fallbackDevice >= 0 ? fallbackDevice : VulkanDeviceManager::currentDeviceId();
}

// External inputs the slots placed on device read (an unplaced slot may run
// anywhere). Mirrors CUDA's requiredOnDevice staging filter: preparing or
// staging an input on a device that never reads it would move the caller's
// allocation there, and Vulkan cannot move one between physical devices. A
// plan without placement keeps every input eligible.
std::vector<bool> externalsReadOnDevice(const NativeSlot* slots, int numSlots,
                                        int numExt, int device) {
  bool placed = false;
  for (int s = 0; s < numSlots && !placed; ++s) placed = slots[s].targetDeviceId >= 0;
  std::vector<bool> read(static_cast<size_t>(std::max(0, numExt)), !placed);
  if (!placed) return read;
  for (int s = 0; s < numSlots; ++s) {
    if (slots[s].targetDeviceId >= 0 && slots[s].targetDeviceId != device) continue;
    const auto& wiring = slots[s].wiring;
    for (int j = 0; j < wiring.numInputs; ++j) {
      const int external = -(wiring.inputSourceIndices[j] + 1);
      if (external >= 0 && external < numExt) read[static_cast<size_t>(external)] = true;
    }
  }
  return read;
}

// One staging table per device, laid out as CUDA's: device 0 stages into
// placeholderStagingBuffers_, every other device into deviceStagingBuffers_.
// A writable variable's cross-device replica occupies the same entry, so the
// replica a segment binds is the staging buffer its replay recorded.
NDArray** stagingTableFor(int device, int numExt, NDArray**& primaryTable,
                          std::unordered_map<int, std::vector<NDArray*>>& perDevice) {
  if (device == 0) {
    if (primaryTable == nullptr) primaryTable = new NDArray*[numExt]();
    return primaryTable;
  }
  auto& table = perDevice[device];
  if (table.size() < static_cast<size_t>(numExt)) table.resize(numExt, nullptr);
  return table.data();
}

void resetSegmentReplay(GraphSegment& segment) {
  segment.exec.replayHandle.reset();
  SegmentLifecycle::resetForResourceRelease(segment.exec);
  segment.exec.compositeReplaySchedule.mergedReplayHandles.clear();
  segment.exec.compositeReplaySchedule.compositeReplayHandles.clear();
  segment.exec.compositeReplaySchedule.units.clear();
  segment.exec.markArgsStale();
  segment.exec.gapOpsCapturedInGraph = false;
  segment.resetGraphBackend();
}

}  // namespace

void* NativeDynamicShapePlan::platformGetExecutionStream() const {
  if (ownedVulkanStream_ != nullptr && ownedVulkanStream_->isActive()) {
    return ownedVulkanStream_;
  }

  auto& manager = VulkanDeviceManager::getInstance();
  if (!manager.initialize()) return nullptr;
  ownedVulkanStream_ =
      VulkanExecutionStream::create(VulkanDeviceManager::currentDeviceId());
  return ownedVulkanStream_;
}

extern uint64_t consumeArmedSteadyStateExternalSurfaceToken(const NativeDynamicShapePlan* plan,
                                                            NDArray* const* externalInputs,
                                                            int numExternalInputs);

namespace {
struct FrozenDeviceScanCache {
  int callerDevice = -1;
  int numExternalInputs = -1;
  int numSlots = -1;
  bool spansDevices = false;
  uint64_t clearEpoch = 0;
  uint64_t verifiedSurfaceToken = 0;
  std::vector<uint8_t> readHere;
  std::shared_ptr<const std::vector<bool>> readHereBoolMask;
  std::vector<void*> extSpecials;
  std::vector<size_t> bands;
  std::vector<uint64_t> bandEpochs;
};
std::mutex& frozenDeviceScanMutex() {
  static std::mutex mtx;
  return mtx;
}
std::unordered_map<const NativeDynamicShapePlan*, FrozenDeviceScanCache>& frozenDeviceScanMap() {
  static std::unordered_map<const NativeDynamicShapePlan*, FrozenDeviceScanCache> map;
  return map;
}
struct PlanReadHereCache {
  int numSlots = -1;
  int numExt = -1;
  std::vector<std::pair<int, std::shared_ptr<const std::vector<bool>>>> byDevice;
};
std::unordered_map<const NativeDynamicShapePlan*, PlanReadHereCache>& planReadHereMap() {
  static std::unordered_map<const NativeDynamicShapePlan*, PlanReadHereCache> map;
  return map;
}
std::atomic<uint64_t> g_stagingMirrorResetEpoch{1};
struct StagingHostMirrorEntry {
  int index = -1;
  int deviceId = -1;
  NDArray* stagingArr = nullptr;
  DataBuffer* stagingDb = nullptr;
  void* stagingSpecial = nullptr;
  LongType writeTick = -1;
  size_t bytes = 0;
};
std::unordered_map<const NativeDynamicShapePlan*, std::vector<StagingHostMirrorEntry>>&
stagingHostMirrorMap() {
  static std::unordered_map<const NativeDynamicShapePlan*, std::vector<StagingHostMirrorEntry>> map;
  return map;
}
struct FrozenDirectReplayCache {
  struct StagedExtCheck {
    int index = -1;
    DataBuffer* db = nullptr;
    LongType offset = 0;
    const ConstantShapeBuffer* shapeBuf = nullptr;
    const LongType* shapeInfo = nullptr;
  };
  struct ExtCheckEntry {
    DataBuffer* db = nullptr;
    LongType offset = 0;
    const ConstantShapeBuffer* shapeBuf = nullptr;
    const LongType* shapeInfo = nullptr;
    uint8_t isStaged = 0;
  };
  int numSlots = -1;
  int numExt = -1;
  int totalOutputSlots = -1;
  NDArray** outputSlotsPtr = nullptr;
  size_t numSegments = 0;
  bool valid = false;
  uint64_t verifiedSurfaceToken = 0;
  std::vector<ExtCheckEntry> extChecks;
  std::vector<StagedExtCheck> stagedExtChecks;
  std::vector<int> extFedViewOutputSlots;
  std::vector<NDArray*> extFedViewOutputPtrs;
  std::vector<uint8_t> segmentDirectEligible;
  std::vector<uint8_t> segmentHasPureShapeExports;
  std::vector<uint64_t> segmentRuntimeValueGen;
  uint64_t dispatchFingerprint = 0;
  GraphExecutionMode executionMode = GraphExecutionMode::GEM_AUTO;
  std::shared_ptr<const std::vector<GraphBackendRequest>> segmentRequests;
};
std::unordered_map<const NativeDynamicShapePlan*, FrozenDirectReplayCache>& frozenDirectReplayMap() {
  static std::unordered_map<const NativeDynamicShapePlan*, FrozenDirectReplayCache> map;
  return map;
}
struct FrozenSegmentNeededCache {
  static constexpr size_t kMaxMaskEntries = 8;
  const NativeSlot* slotsPtr = nullptr;
  int numSlots = -1;
  int totalOutputSlots = -1;
  size_t numSegments = 0;
  std::vector<std::pair<std::vector<bool>, std::vector<uint8_t>>> maskEntries;

  const std::vector<uint8_t>* findMask(const std::vector<bool>& mask) const {
    for (const auto& kv : maskEntries) {
      if (kv.first == mask) return &kv.second;
    }
    return nullptr;
  }

  void upsertMask(const std::vector<bool>& mask, const std::vector<uint8_t>& needed) {
    for (auto& kv : maskEntries) {
      if (kv.first == mask) {
        kv.second = needed;
        return;
      }
    }
    if (maskEntries.size() >= kMaxMaskEntries) {
      maskEntries.erase(maskEntries.begin());
    }
    maskEntries.emplace_back(mask, needed);
  }
};
std::unordered_map<const NativeDynamicShapePlan*, FrozenSegmentNeededCache>& frozenSegmentNeededMap() {
  static std::unordered_map<const NativeDynamicShapePlan*, FrozenSegmentNeededCache> map;
  return map;
}
bool stagingStorageMatches(NDArray* staging, NDArray* source) {
  if (staging == nullptr || source == nullptr) return false;
  DataBuffer* stgDb = staging->dataBuffer();
  DataBuffer* srcDb = source->dataBuffer();
  if (stgDb == nullptr || srcDb == nullptr || !stgDb->isValid() || !srcDb->isValid() ||
      stgDb->getLenInBytes() != srcDb->getLenInBytes() ||
      staging->offset() != source->offset()) {
    return false;
  }
  const ConstantShapeBuffer* stgBuf = staging->shapeInfoConstBuffer();
  if (stgBuf != nullptr && stgBuf == source->shapeInfoConstBuffer()) {
    return true;
  }
  return staging->dataType() == source->dataType() &&
      staging->ordering() == source->ordering() &&
      shape::shapeEquals(staging->shapeInfo(), source->shapeInfo()) &&
      shape::strideEquals(staging->shapeInfo(), source->shapeInfo());
}
struct LocalMirrorList {
  enum : size_t { kInlineCap = 16 };
  StagingHostMirrorEntry inlineItems[kInlineCap];
  size_t inlineCount = 0;
  std::vector<StagingHostMirrorEntry> overflow;

  bool empty() const noexcept { return inlineCount == 0 && overflow.empty(); }

  void loadFrom(const std::vector<StagingHostMirrorEntry>& src) {
    inlineCount = 0;
    overflow.clear();
    const size_t n = src.size();
    const size_t takeInline = std::min<size_t>(n, kInlineCap);
    for (size_t i = 0; i < takeInline; ++i) inlineItems[i] = src[i];
    inlineCount = takeInline;
    if (n > kInlineCap) {
      overflow.assign(src.begin() + static_cast<std::ptrdiff_t>(kInlineCap), src.end());
    }
  }

  const StagingHostMirrorEntry* find(int idx) const noexcept {
    for (size_t i = 0; i < inlineCount; ++i) {
      if (inlineItems[i].index == idx) return &inlineItems[i];
    }
    for (const auto& e : overflow) {
      if (e.index == idx) return &e;
    }
    return nullptr;
  }

  void upsert(const StagingHostMirrorEntry& entry) {
    for (size_t i = 0; i < inlineCount; ++i) {
      if (inlineItems[i].index == entry.index) {
        inlineItems[i] = entry;
        return;
      }
    }
    for (auto& e : overflow) {
      if (e.index == entry.index) {
        e = entry;
        return;
      }
    }
    if (inlineCount < kInlineCap) {
      inlineItems[inlineCount++] = entry;
    } else {
      overflow.push_back(entry);
    }
  }

  bool erase(int idx) noexcept {
    for (size_t i = 0; i < inlineCount; ++i) {
      if (inlineItems[i].index == idx) {
        inlineItems[i] = inlineItems[--inlineCount];
        return true;
      }
    }
    for (size_t i = 0; i < overflow.size(); ++i) {
      if (overflow[i].index == idx) {
        overflow[i] = overflow.back();
        overflow.pop_back();
        return true;
      }
    }
    return false;
  }

  void clear() noexcept {
    inlineCount = 0;
    overflow.clear();
  }
};

struct VerifiedStagingAddrEntry {
  int index = -1;
  void* address = nullptr;
};

struct VerifiedStagingAddrList {
  enum : size_t { kInlineCap = 16 };
  VerifiedStagingAddrEntry inlineItems[kInlineCap];
  size_t inlineCount = 0;
  std::vector<VerifiedStagingAddrEntry> overflow;

  const VerifiedStagingAddrEntry* find(int idx) const noexcept {
    for (size_t i = 0; i < inlineCount; ++i) {
      if (inlineItems[i].index == idx) return &inlineItems[i];
    }
    for (const auto& e : overflow) {
      if (e.index == idx) return &e;
    }
    return nullptr;
  }

  void insertUnique(int idx, void* addr) {
    if (inlineCount < kInlineCap) {
      inlineItems[inlineCount++] = {idx, addr};
    } else {
      overflow.push_back({idx, addr});
    }
  }

  void clear() noexcept {
    inlineCount = 0;
    overflow.clear();
  }
};

struct VulkanExecStagingVarStamp {
  int index = -1;
  NDArray* rawArr = nullptr;
  DataBuffer* rawDb = nullptr;
  void* rawSpecial = nullptr;
  uint64_t rawContentGen = 0;
  LongType rawWriteTick = 0;
  bool rawPrimaryActual = false;
  bool rawSpecialActual = false;
  NDArray* stagingArr = nullptr;
  DataBuffer* stagingDb = nullptr;
  void* stagingSpecial = nullptr;
  LongType stagingWriteTick = 0;
};

struct VulkanExecStagingStamp {
  const NativeDynamicShapePlan* plan = nullptr;
  int executeCount = -1;
  int deviceId = -1;
  const VulkanExecutionStream* stream = nullptr;
  const NDArray* const* rawExternals = nullptr;
  int numExt = 0;
  std::vector<VulkanExecStagingVarStamp> vars;
};

struct StageableDmEntry {
  const NDArray* arr = nullptr;
  const DataBuffer* db = nullptr;
  void* special = nullptr;
  LongType offset = 0;
  const ConstantShapeBuffer* shapeBuf = nullptr;
  uint8_t state = 0;  // 0 = unset, 1 = false, 2 = true
};

// Lock-free TLS snapshot of the verified single-device direct-replay surface so
// steady-state platformTryFrozenFastPath() skips frozenDeviceScanMutex(), two
// unordered_map::find() lookups, shared_ptr refcount atomics, and per-token
// vector copies whenever g_frozenDirectScanEpoch and verifiedSurfaceToken match.
struct FrozenFastHitTls {
  const NativeDynamicShapePlan* plan = nullptr;
  const NativeSlot* slots = nullptr;
  int numSlots = 0;
  int numExt = 0;
  int totalOutputSlots = 0;
  NDArray** outputSlotsPtr = nullptr;
  size_t numSegments = 0;
  int callerDevice = -1;
  uint64_t verifiedSurfaceToken = 0;
  uint64_t clearEpoch = 0;
  uint64_t frozenEpoch = 0;
  std::vector<uint64_t> bands;
  std::vector<uint64_t> bandEpochs;
  std::shared_ptr<const std::vector<bool>> readHereBoolMask;
  std::shared_ptr<const std::vector<GraphBackendRequest>> segmentRequests;
  uint64_t dispatchFingerprint = 0;
  GraphExecutionMode executionMode = GraphExecutionMode::GEM_AUTO;
  std::vector<uint8_t> segmentDirectEligible;
  std::vector<uint8_t> segmentHasPureShapeExports;
  std::vector<uint64_t> segmentRuntimeValueGen;
  std::vector<FrozenDirectReplayCache::StagedExtCheck> stagedExtChecks;
  std::vector<int> extFedViewOutputSlots;
  std::vector<NDArray*> extFedViewOutputPtrs;
  bool hasSegmentNeeded = false;
  std::vector<bool> deliverMask;
  std::vector<uint8_t> segmentNeeded;
};

// Single consolidated TLS block for pre-replay staging & frozen fast-path on Android emutls
// (replaces separate thread_local globals with 1 __emutls_get_address lookup per token).
struct VulkanPreReplayTls {
  const std::vector<bool>* precomputedReadHere = nullptr;
  VulkanExecutionStream* preResolvedStream = nullptr;
  int preResolvedDevice = -1;
  const NativeDynamicShapePlan* plan = nullptr;
  const NativeSlot* slots = nullptr;
  int numSlots = 0;
  int numExt = 0;
  int device = -1;
  size_t varCount = 0;
  bool frozen = false;
  uint64_t resetEpoch = 0;
  std::shared_ptr<const std::vector<bool>> ownedReadHere;
  std::vector<int> readHereVarIndices;
  std::vector<int> stageableIndices;
  uint64_t dmEpoch = 0;
  size_t dmAddrCount = 0;
  bool dmKvConfigured = false;
  size_t dmKvCount = 0;
  std::vector<StageableDmEntry> dmEntries;
  LocalMirrorList mirrors;
  VerifiedStagingAddrList verifiedStaging;
  size_t verifiedPrevMapSize = 0;
  VulkanExecStagingStamp execStamp;
  uint64_t preReplaySurfaceToken = 0;
  const NativeDynamicShapePlan* effectiveExtPlan = nullptr;
  const NativeSlot* effectiveExtSlots = nullptr;
  NDArray** effectiveExtPtr = nullptr;
  NDArray** effectiveExtRawPtr = nullptr;
  int effectiveExtNum = 0;
  int effectiveExtDevice = -1;
  uint64_t effectiveExtToken = 0;
  uint64_t effectiveExtResetEpoch = 0;
  FrozenFastHitTls frozenFast;
  std::vector<ExecutionBinding> executionBindings;
  SegmentDeviceBinding segmentDeviceBinding;
};

std::atomic<uint64_t> g_frozenDirectScanEpoch{1};

VulkanPreReplayTls& tlVulkanPreReplay() {
  static thread_local VulkanPreReplayTls state;
  return state;
}

std::atomic<bool> g_anyExecStagingStampSet{false};

struct ScopedPrecomputedReadHere {
  VulkanPreReplayTls& tls;
  const std::vector<bool>* prev = nullptr;
  uint64_t prevSurfaceToken = 0;
  explicit ScopedPrecomputedReadHere(const std::vector<bool>* mask, uint64_t surfaceToken = 0)
      : tls(tlVulkanPreReplay()), prev(tls.precomputedReadHere),
        prevSurfaceToken(tls.preReplaySurfaceToken) {
    tls.precomputedReadHere = mask;
    tls.preReplaySurfaceToken = surfaceToken;
  }
  ~ScopedPrecomputedReadHere() {
    tls.precomputedReadHere = prev;
    tls.preReplaySurfaceToken = prevSurfaceToken;
  }
};

struct ScopedPreResolvedExecContext {
  VulkanPreReplayTls& tls;
  VulkanExecutionStream* prevStream;
  int prevDevice;
  ScopedPreResolvedExecContext(VulkanPreReplayTls& t, VulkanExecutionStream* s, int d)
      : tls(t), prevStream(t.preResolvedStream), prevDevice(t.preResolvedDevice) {
    tls.preResolvedStream = s;
    tls.preResolvedDevice = d;
  }
  ~ScopedPreResolvedExecContext() {
    tls.preResolvedStream = prevStream;
    tls.preResolvedDevice = prevDevice;
  }
};
std::shared_ptr<const std::vector<bool>> cachedExternalsReadOnDevice(
    const NativeDynamicShapePlan* plan, const NativeSlot* slots, int numSlots,
    int numExt, int device) {
  {
    std::lock_guard<std::mutex> lk(frozenDeviceScanMutex());
    auto it = planReadHereMap().find(plan);
    if (it != planReadHereMap().end() && it->second.numSlots == numSlots &&
        it->second.numExt == numExt) {
      for (const auto& kv : it->second.byDevice) {
        if (kv.first == device) return kv.second;
      }
    }
  }
  auto computed = std::make_shared<const std::vector<bool>>(
      externalsReadOnDevice(slots, numSlots, numExt, device));
  {
    std::lock_guard<std::mutex> lk(frozenDeviceScanMutex());
    auto& entry = planReadHereMap()[plan];
    if (entry.numSlots != numSlots || entry.numExt != numExt) {
      entry.numSlots = numSlots;
      entry.numExt = numExt;
      entry.byDevice.clear();
    }
    entry.byDevice.emplace_back(device, computed);
  }
  return computed;
}
void invalidateFrozenDirectReplay(const NativeDynamicShapePlan* plan) {
  std::lock_guard<std::mutex> lk(frozenDeviceScanMutex());
  frozenDirectReplayMap().erase(plan);
  frozenSegmentNeededMap().erase(plan);
  g_frozenDirectScanEpoch.fetch_add(1, std::memory_order_acq_rel);
}
void invalidateFrozenDeviceScan(const NativeDynamicShapePlan* plan) {
  std::lock_guard<std::mutex> lk(frozenDeviceScanMutex());
  frozenDeviceScanMap().erase(plan);
  planReadHereMap().erase(plan);
  frozenDirectReplayMap().erase(plan);
  frozenSegmentNeededMap().erase(plan);
  stagingHostMirrorMap().erase(plan);
  g_stagingMirrorResetEpoch.fetch_add(1, std::memory_order_acq_rel);
  g_frozenDirectScanEpoch.fetch_add(1, std::memory_order_acq_rel);
}
}  // namespace

Status NativeDynamicShapePlan::platformTryFrozenFastPath(
    NDArray** externalInputs, int numExternalInputs,
    NDArray** requestedOutputs, int numRequestedOutputs, void* stream,
    const std::vector<bool>* deliverOutputs) {
  const uint64_t verifiedSurfaceToken =
      consumeArmedSteadyStateExternalSurfaceToken(this, externalInputs, numExternalInputs);
  const auto& contract = ModeContract::forMode(graphExecutionMode_);
  if (contract.isSlotBySlot || !contract.allowsFrozenFastPath ||
      !planLifecycle_.isInFrozenOrReplayState() || !allSegmentsReplayReady() ||
      hasDynamicSegmentBoundaries_) {
    return Status::MAYBE;
  }

  // Match CUDA's frozen fast-path contract: mutable external inputs are copied
  // into the stable, capture-owned staging buffers before any replay submission.
  // Vulkan command buffers bake descriptor addresses just as CUDA graphs bake
  // kernel arguments, so replaying without this refresh reuses capture-time data.
  const bool diagBreakdown =
      DSP_DIAG_ENABLED(TIMING) &&
      ((executeCount_ >= 2 && executeCount_ <= 6) || executeCount_ == 25 || executeCount_ == 118);
  using HiClock = std::chrono::steady_clock;
  const auto t0 = diagBreakdown ? HiClock::now() : HiClock::time_point{};
  auto usBetween = [](HiClock::time_point a, HiClock::time_point b) -> double {
    return std::chrono::duration<double, std::micro>(b - a).count();
  };

  if (auto* execCtx = static_cast<PlanExecutionContext*>(activeExecCtx_);
      execCtx != nullptr) {
    execCtx->execTarget = ExecTarget::GRAPH_REPLAY;
  }
  // A plan split across devices stages per segment, on the segment's device
  // (below). The caller's table stays the source for every device:
  // effectiveExternals_ is rewritten by each device's staging pass.
  const int callerDevice = VulkanDeviceManager::currentDeviceId();
  struct FrozenDeferredGuard {
    VulkanDeviceContext* ctx = nullptr;
    bool active = false;
    explicit FrozenDeferredGuard(int deviceId) {
      VulkanDeviceContext* candidate = VulkanDeviceContext::getContext(deviceId);
      if (candidate != nullptr && candidate->beginDeferredSubmission()) {
        ctx = candidate;
        active = true;
      }
    }
    VkResult flush() {
      if (!active || ctx == nullptr) return VK_SUCCESS;
      active = false;
      return ctx->endDeferredSubmission();
    }
    ~FrozenDeferredGuard() {
      if (active && ctx != nullptr) {
        active = false;
        (void)ctx->endDeferredSubmission();
      }
    }
  } frozenDeferredGuard(callerDevice);
  bool spansDevices = false;
  for (const auto& segment : segments_) {
    if (!segment.def.allFrozenConstants &&
        targetDeviceFor(segment, slots_, numSlots_, callerDevice) != callerDevice) {
      spansDevices = true;
      break;
    }
  }
  constexpr size_t kInlineDirectSegs = 16;
  bool directSurfaceMatches = false;
  uint8_t inlineDirectEligible[kInlineDirectSegs];
  uint8_t inlineDirectPureShape[kInlineDirectSegs];
  uint64_t inlineDirectRuntimeGen[kInlineDirectSegs];
  std::vector<uint8_t> heapDirectEligible;
  std::vector<uint8_t> heapDirectPureShape;
  std::vector<uint64_t> heapDirectRuntimeGen;
  size_t directSegCount = 0;
  const uint8_t* directEligiblePtr = nullptr;
  const uint8_t* directPureShapePtr = nullptr;
  const uint64_t* directRuntimeGenPtr = nullptr;
  std::shared_ptr<const std::vector<GraphBackendRequest>> directRequests;
  uint64_t directReqDispatchFp = 0;
  GraphExecutionMode directReqExecMode = GraphExecutionMode::GEM_AUTO;

  bool hasSegmentNeeded = false;
  uint8_t inlineSegmentNeeded[kInlineDirectSegs];
  std::vector<uint8_t> heapSegmentNeeded;
  size_t segmentNeededCount = 0;
  const uint8_t* segmentNeededPtr = nullptr;

  bool anyUndelivered = false;
  if (deliverOutputs != nullptr && totalOutputSlots_ > 0 && slots_ != nullptr &&
      !segments_.empty() && requestedOutputSlotIndices_ != nullptr &&
      deliverOutputs->size() == static_cast<size_t>(numRequestedOutputs)) {
    for (int i = 0; i < numRequestedOutputs; ++i) {
      if (!(*deliverOutputs)[static_cast<size_t>(i)]) {
        anyUndelivered = true;
        break;
      }
    }
  }

  // Pre-stage fused check state: when FrozenDeviceScanCache hits and the plan is
  // replaying on a single device, verify every non-staged caller input against
  // FrozenDirectReplayCache in the SAME pass & mutex lock, then after stageInputs()
  // verify only the ~5 staged placeholders + extFedViewOutputSlots.
  bool preStageDirectOk = false;
  constexpr size_t kInlineStagedChecks = 8;
  FrozenDirectReplayCache::StagedExtCheck inlineStagedChecks[kInlineStagedChecks];
  std::vector<FrozenDirectReplayCache::StagedExtCheck> heapStagedChecks;
  size_t stagedCheckCount = 0;
  const FrozenDirectReplayCache::StagedExtCheck* stagedChecksPtr = nullptr;
  int inlineViewSlots[kInlineDirectSegs];
  NDArray* inlineViewPtrs[kInlineDirectSegs];
  std::vector<int> heapViewSlots;
  std::vector<NDArray*> heapViewPtrs;
  size_t viewCheckCount = 0;
  const int* viewSlotsPtr = nullptr;
  NDArray* const* viewPtrsPtr = nullptr;

  // A caller input resident on another device (e.g. retained KV state owned by
  // device 1 while every segment runs on device 0) needs the same per-segment
  // replica and write-back path: staging it on the caller device would move
  // the caller's allocation, which a frozen (plan-pinned) buffer must never do.
  std::shared_ptr<const std::vector<bool>> cachedReadHereBoolMask;
  const std::vector<bool>* cachedReadHereMaskPtr = nullptr;
  const std::vector<GraphBackendRequest>* directRequestsPtr = nullptr;
  if (!spansDevices && externalInputs != nullptr) {
    auto& pool = VulkanMemoryPool::getInstance();
    bool cacheHit = false;
    VulkanPreReplayTls& fastTls = tlVulkanPreReplay();
    const uint64_t curFrozenEpoch = g_frozenDirectScanEpoch.load(std::memory_order_acquire);
    if (verifiedSurfaceToken != 0 && planLifecycle_.isReplaying()) {
      const auto& ff = fastTls.frozenFast;
      if (ff.plan == this && ff.slots == slots_ && ff.numSlots == numSlots_ &&
          ff.numExt == numExternalInputs && ff.totalOutputSlots == totalOutputSlots_ &&
          ff.outputSlotsPtr == outputSlots_ && ff.numSegments == segments_.size() &&
          ff.callerDevice == callerDevice && ff.verifiedSurfaceToken == verifiedSurfaceToken &&
          ff.frozenEpoch == curFrozenEpoch && ff.clearEpoch == pool.registryClearEpoch() &&
          (!anyUndelivered || (ff.hasSegmentNeeded && ff.deliverMask == *deliverOutputs))) {
        bool bandsOk = true;
        for (size_t bi = 0; bi < ff.bands.size(); ++bi) {
          if (pool.generationBandEpoch(ff.bands[bi]) != ff.bandEpochs[bi]) {
            bandsOk = false;
            break;
          }
        }
        if (bandsOk) {
          spansDevices = false;
          cachedReadHereMaskPtr = ff.readHereBoolMask.get();
          cacheHit = true;
          preStageDirectOk = true;
          directRequestsPtr = ff.segmentRequests.get();
          directReqDispatchFp = ff.dispatchFingerprint;
          directReqExecMode = ff.executionMode;
          directSegCount = ff.segmentDirectEligible.size();
          directEligiblePtr = ff.segmentDirectEligible.data();
          directPureShapePtr = ff.segmentHasPureShapeExports.data();
          directRuntimeGenPtr = ff.segmentRuntimeValueGen.data();
          stagedCheckCount = ff.stagedExtChecks.size();
          stagedChecksPtr = ff.stagedExtChecks.data();
          viewCheckCount = ff.extFedViewOutputSlots.size();
          viewSlotsPtr = ff.extFedViewOutputSlots.data();
          viewPtrsPtr = ff.extFedViewOutputPtrs.data();
          if (anyUndelivered) {
            hasSegmentNeeded = true;
            segmentNeededCount = ff.segmentNeeded.size();
            segmentNeededPtr = ff.segmentNeeded.data();
          }
        }
      }
    }
    if (!cacheHit) {
      std::lock_guard<std::mutex> lk(frozenDeviceScanMutex());
      auto& cacheMap = frozenDeviceScanMap();
      auto it = cacheMap.find(this);
      if (it != cacheMap.end()) {
        FrozenDeviceScanCache& c = it->second;
        if (c.callerDevice == callerDevice && c.numExternalInputs == numExternalInputs &&
            c.numSlots == numSlots_ && c.clearEpoch == pool.registryClearEpoch()) {
          bool bandsOk = true;
          for (size_t bi = 0; bi < c.bands.size(); ++bi) {
            if (pool.generationBandEpoch(c.bands[bi]) != c.bandEpochs[bi]) {
              bandsOk = false;
              break;
            }
          }
          if (bandsOk) {
            FrozenDirectReplayCache* dcPtr = nullptr;
            if (!c.spansDevices && planLifecycle_.isReplaying()) {
              auto dit = frozenDirectReplayMap().find(this);
              if (dit != frozenDirectReplayMap().end()) {
                FrozenDirectReplayCache& cand = dit->second;
                if (cand.valid && cand.numSlots == numSlots_ &&
                    cand.numExt == numExternalInputs &&
                    cand.totalOutputSlots == totalOutputSlots_ &&
                    cand.outputSlotsPtr == outputSlots_ &&
                    cand.numSegments == segments_.size() &&
                    cand.extChecks.size() == static_cast<size_t>(numExternalInputs)) {
                  dcPtr = &cand;
                }
              }
            }
            bool specialsOk = true;
            bool nonStagedDirectOk = (dcPtr != nullptr);
            const bool scanTokenMatches =
                verifiedSurfaceToken != 0 && c.verifiedSurfaceToken == verifiedSurfaceToken;
            const bool directTokenMatches =
                dcPtr != nullptr && verifiedSurfaceToken != 0 &&
                dcPtr->verifiedSurfaceToken == verifiedSurfaceToken;
            if (!(scanTokenMatches && (dcPtr == nullptr || directTokenMatches))) {
              const uint8_t* readHereData = c.readHere.data();
              void* const* extSpecialsData = c.extSpecials.data();
              if (nonStagedDirectOk) {
                const auto* extChecksData = dcPtr->extChecks.data();
                for (int i = 0; i < numExternalInputs; ++i) {
#if defined(__GNUC__) || defined(__clang__)
                  if (i + 16 < numExternalInputs && externalInputs[i + 16] != nullptr) {
                    __builtin_prefetch(externalInputs[i + 16], 0, 0);
                  }
#endif
                  const bool checkScan = !scanTokenMatches && readHereData[i] != 0;
                  const auto& ec = extChecksData[i];
                  const bool checkDirect = !directTokenMatches && nonStagedDirectOk && ec.isStaged == 0;
                  if (!checkScan && !checkDirect) continue;
                  NDArray* input = externalInputs[i];
                  DataBuffer* db = input != nullptr ? input->dataBuffer() : nullptr;
                  if (checkScan) {
                    void* expectedSpecial = extSpecialsData[i];
                    void* resident = (db != nullptr && (expectedSpecial != nullptr || !input->isEmpty()))
                                         ? db->special()
                                         : nullptr;
                    if (resident != expectedSpecial) {
                      specialsOk = false;
                      break;
                    }
                  }
                  if (checkDirect) {
                    if (db != ec.db) {
                      nonStagedDirectOk = false;
                    } else if (input != nullptr) {
                      if (input->offset() != ec.offset) {
                        nonStagedDirectOk = false;
                      } else if (ec.shapeBuf == nullptr || input->shapeInfoConstBuffer() != ec.shapeBuf) {
                        if (input->shapeInfo() != ec.shapeInfo) {
                          nonStagedDirectOk = false;
                        }
                      }
                    } else if (ec.shapeInfo != nullptr) {
                      nonStagedDirectOk = false;
                    }
                  }
                }
              } else if (!scanTokenMatches) {
                for (int i = 0; i < numExternalInputs; ++i) {
#if defined(__GNUC__) || defined(__clang__)
                  if (i + 16 < numExternalInputs && externalInputs[i + 16] != nullptr) {
                    __builtin_prefetch(externalInputs[i + 16], 0, 0);
                  }
#endif
                  if (readHereData[i] == 0) continue;
                  NDArray* input = externalInputs[i];
                  DataBuffer* db = input != nullptr ? input->dataBuffer() : nullptr;
                  void* expectedSpecial = extSpecialsData[i];
                  void* resident = (db != nullptr && (expectedSpecial != nullptr || !input->isEmpty()))
                                       ? db->special()
                                       : nullptr;
                  if (resident != expectedSpecial) {
                    specialsOk = false;
                    break;
                  }
                }
              }
            }
            if (specialsOk) {
              if (verifiedSurfaceToken != 0) {
                c.verifiedSurfaceToken = verifiedSurfaceToken;
                if (nonStagedDirectOk && dcPtr != nullptr) {
                  dcPtr->verifiedSurfaceToken = verifiedSurfaceToken;
                }
              }
              spansDevices = c.spansDevices;
              cachedReadHereBoolMask = c.readHereBoolMask;
              cachedReadHereMaskPtr = cachedReadHereBoolMask.get();
              cacheHit = true;
              if (!spansDevices && nonStagedDirectOk && dcPtr != nullptr) {
                preStageDirectOk = true;
                directRequests = dcPtr->segmentRequests;
                directRequestsPtr = directRequests.get();
                directReqDispatchFp = dcPtr->dispatchFingerprint;
                directReqExecMode = dcPtr->executionMode;
                directSegCount = dcPtr->segmentDirectEligible.size();
                if (directSegCount <= kInlineDirectSegs) {
                  if (directSegCount > 0) {
                    std::memcpy(inlineDirectEligible, dcPtr->segmentDirectEligible.data(),
                                directSegCount);
                    std::memcpy(inlineDirectPureShape, dcPtr->segmentHasPureShapeExports.data(),
                                directSegCount);
                    std::memcpy(inlineDirectRuntimeGen, dcPtr->segmentRuntimeValueGen.data(),
                                directSegCount * sizeof(uint64_t));
                  }
                  directEligiblePtr = inlineDirectEligible;
                  directPureShapePtr = inlineDirectPureShape;
                  directRuntimeGenPtr = inlineDirectRuntimeGen;
                } else {
                  heapDirectEligible = dcPtr->segmentDirectEligible;
                  heapDirectPureShape = dcPtr->segmentHasPureShapeExports;
                  heapDirectRuntimeGen = dcPtr->segmentRuntimeValueGen;
                  directEligiblePtr = heapDirectEligible.data();
                  directPureShapePtr = heapDirectPureShape.data();
                  directRuntimeGenPtr = heapDirectRuntimeGen.data();
                }
                stagedCheckCount = dcPtr->stagedExtChecks.size();
                if (stagedCheckCount <= kInlineStagedChecks) {
                  for (size_t si = 0; si < stagedCheckCount; ++si) {
                    inlineStagedChecks[si] = dcPtr->stagedExtChecks[si];
                  }
                  stagedChecksPtr = inlineStagedChecks;
                } else {
                  heapStagedChecks = dcPtr->stagedExtChecks;
                  stagedChecksPtr = heapStagedChecks.data();
                }
                viewCheckCount = dcPtr->extFedViewOutputSlots.size();
                if (viewCheckCount <= kInlineDirectSegs) {
                  if (viewCheckCount > 0) {
                    std::memcpy(inlineViewSlots, dcPtr->extFedViewOutputSlots.data(),
                                viewCheckCount * sizeof(int));
                    std::memcpy(inlineViewPtrs, dcPtr->extFedViewOutputPtrs.data(),
                                viewCheckCount * sizeof(NDArray*));
                  }
                  viewSlotsPtr = inlineViewSlots;
                  viewPtrsPtr = inlineViewPtrs;
                } else {
                  heapViewSlots = dcPtr->extFedViewOutputSlots;
                  heapViewPtrs = dcPtr->extFedViewOutputPtrs;
                  viewSlotsPtr = heapViewSlots.data();
                  viewPtrsPtr = heapViewPtrs.data();
                }
                if (verifiedSurfaceToken != 0) {
                  auto& ff = fastTls.frozenFast;
                  const bool sameTopology =
                      ff.plan == this && ff.slots == slots_ && ff.numSlots == numSlots_ &&
                      ff.totalOutputSlots == totalOutputSlots_ && ff.numSegments == segments_.size();
                  ff.plan = this;
                  ff.slots = slots_;
                  ff.numSlots = numSlots_;
                  ff.numExt = numExternalInputs;
                  ff.totalOutputSlots = totalOutputSlots_;
                  ff.outputSlotsPtr = outputSlots_;
                  ff.numSegments = segments_.size();
                  ff.callerDevice = callerDevice;
                  ff.verifiedSurfaceToken = verifiedSurfaceToken;
                  ff.clearEpoch = c.clearEpoch;
                  ff.frozenEpoch = g_frozenDirectScanEpoch.load(std::memory_order_acquire);
                  ff.bands = c.bands;
                  ff.bandEpochs = c.bandEpochs;
                  ff.readHereBoolMask = c.readHereBoolMask;
                  ff.segmentRequests = dcPtr->segmentRequests;
                  ff.dispatchFingerprint = dcPtr->dispatchFingerprint;
                  ff.executionMode = dcPtr->executionMode;
                  ff.segmentDirectEligible = dcPtr->segmentDirectEligible;
                  ff.segmentHasPureShapeExports = dcPtr->segmentHasPureShapeExports;
                  ff.segmentRuntimeValueGen = dcPtr->segmentRuntimeValueGen;
                  ff.stagedExtChecks = dcPtr->stagedExtChecks;
                  ff.extFedViewOutputSlots = dcPtr->extFedViewOutputSlots;
                  ff.extFedViewOutputPtrs = dcPtr->extFedViewOutputPtrs;
                  if (!sameTopology) {
                    ff.hasSegmentNeeded = false;
                    ff.deliverMask.clear();
                    ff.segmentNeeded.clear();
                  }
                }
              }
            }
          }
        }
      }
      if (anyUndelivered) {
        auto sit = frozenSegmentNeededMap().find(this);
        if (sit != frozenSegmentNeededMap().end()) {
          const FrozenSegmentNeededCache& sc = sit->second;
          if (sc.slotsPtr == slots_ && sc.numSlots == numSlots_ &&
              sc.totalOutputSlots == totalOutputSlots_ &&
              sc.numSegments == segments_.size()) {
            if (const auto* matched = sc.findMask(*deliverOutputs); matched != nullptr) {
              hasSegmentNeeded = true;
              segmentNeededCount = matched->size();
              if (segmentNeededCount <= kInlineDirectSegs) {
                if (segmentNeededCount > 0) {
                  std::memcpy(inlineSegmentNeeded, matched->data(), segmentNeededCount);
                }
                segmentNeededPtr = inlineSegmentNeeded;
              } else {
                heapSegmentNeeded = *matched;
                segmentNeededPtr = heapSegmentNeeded.data();
              }
              auto& ff = fastTls.frozenFast;
              if (ff.plan == this && ff.slots == slots_ && ff.numSegments == segments_.size()) {
                ff.hasSegmentNeeded = true;
                ff.deliverMask = *deliverOutputs;
                ff.segmentNeeded = *matched;
              }
            }
          }
        }
      }
    }
    if (!cacheHit) {
      const uint64_t startClearEpoch = pool.registryClearEpoch();
      uint64_t startBandEpochs[VulkanMemoryPool::kGenerationBandCount];
      for (size_t b = 0; b < VulkanMemoryPool::kGenerationBandCount; ++b) {
        startBandEpochs[b] = pool.generationBandEpoch(b);
      }
      bool bandPresent[VulkanMemoryPool::kGenerationBandCount] = {};
      auto readHereMask = std::make_shared<const std::vector<bool>>(
          externalsReadOnDevice(slots_, numSlots_, numExternalInputs, callerDevice));
      const auto& readHere = *readHereMask;
      FrozenDeviceScanCache entry;
      entry.callerDevice = callerDevice;
      entry.numExternalInputs = numExternalInputs;
      entry.numSlots = numSlots_;
      entry.clearEpoch = startClearEpoch;
      entry.verifiedSurfaceToken = verifiedSurfaceToken;
      entry.readHere.resize(static_cast<size_t>(numExternalInputs), 0);
      entry.readHereBoolMask = readHereMask;
      entry.extSpecials.resize(static_cast<size_t>(numExternalInputs), nullptr);
      cachedReadHereBoolMask = readHereMask;
      cachedReadHereMaskPtr = cachedReadHereBoolMask.get();
      for (int i = 0; i < numExternalInputs; ++i) {
        if (!readHere[static_cast<size_t>(i)]) continue;
        entry.readHere[static_cast<size_t>(i)] = 1;
        NDArray* input = externalInputs[i];
        if (input == nullptr || input->isEmpty() || input->dataBuffer() == nullptr) {
          continue;
        }
        void* resident = input->dataBuffer()->special();
        entry.extSpecials[static_cast<size_t>(i)] = resident;
        VulkanAllocRecord record;
        VkDeviceSize interior = 0;
        if (resident != nullptr && pool.resolveRecord(resident, record, interior)) {
          bandPresent[VulkanMemoryPool::generationBand(record.generation)] = true;
          if (record.deviceId != callerDevice) {
            spansDevices = true;
          }
        }
      }
      entry.spansDevices = spansDevices;
      for (size_t b = 0; b < VulkanMemoryPool::kGenerationBandCount; ++b) {
        if (bandPresent[b]) {
          entry.bands.push_back(b);
          entry.bandEpochs.push_back(startBandEpochs[b]);
        }
      }
      std::lock_guard<std::mutex> lk(frozenDeviceScanMutex());
      frozenDeviceScanMap()[this] = std::move(entry);
      g_frozenDirectScanEpoch.fetch_add(1, std::memory_order_acq_rel);
    }
  }
  NDArray** callerInputs = externalInputs;
  auto stageInputs = [&](NDArray** inputs, const char* tag,
                         NDArray**& staged) -> Status {
    DspStagingSyncResult syncResult =
        performPreReplaySync(inputs, numExternalInputs, stream, tag);
    // A plan with no external inputs (eye, zeros, ...) has nothing to stage:
    // NOT_REQUIRED hands back the caller's (null) input array.
    if (!syncResult.ok() ||
        (numExternalInputs > 0 && syncResult.effectiveExternals == nullptr)) {
      return vulkanPlanFailure(
          "Vulkan frozen fast-path input staging failed: syncStatus=" +
          std::to_string(static_cast<int>(syncResult.status)));
    }
    staged = syncResult.effectiveExternals;
    return Status::OK;
  };

  const auto tAfterScan = diagBreakdown ? HiClock::now() : HiClock::time_point{};
  auto tAfterStage = tAfterScan;
  auto tAfterView = tAfterScan;
  if (!spansDevices) {
    ScopedPrecomputedReadHere precomputedReadHere(cachedReadHereMaskPtr, verifiedSurfaceToken);
    const Status staging =
        stageInputs(externalInputs, "vulkan_frozen_fast_path", externalInputs);
    if (staging != Status::OK) return staging;
    tAfterStage = diagBreakdown ? HiClock::now() : HiClock::time_point{};

    // Refresh zero-copy view wrappers for non-GRAPH_BACKEND segments here;
    // GRAPH_BACKEND segments unconditionally refresh their view wrappers inside
    // executeSegmentWithSpecificBackend() right before dispatch, so skipping
    // them here avoids scanning 1500+ slots twice per replay token.
    for (auto& segment : segments_) {
      if (segment.def.selectedBackend == SelectedBackend::GRAPH_BACKEND) continue;
      refreshStaleViewWrappersInSegment(
          segment, externalInputs, numExternalInputs);
    }
    tAfterView = diagBreakdown ? HiClock::now() : HiClock::time_point{};

    // NOTE: an earlier version of this method bailed to Status::MAYBE (the
    // generic execute() path) whenever a preflight scan of segments_ found a
    // binding that would need a full recapture on replay -- intended to
    // match CUDA graph replay's "decide before touching anything" contract
    // and avoid duplicating an earlier segment's side effects if a later
    // segment's recapture need forced a fall-through mid-loop. In practice,
    // across three iterations (bail on any drift; bail only on a genuine
    // not-copy-recoverable drift; bail only from the second qualifying
    // segment onward) it never fixed a single failure in the DSP Vulkan
    // suite and introduced a regression every time (testViewOpInstallSameBuffer
    // and testSlotNonNullInvariantAcrossFreeze/testSlotPhaseVisibility variants
    // across vkdsp-18/-19/-20), because merely calling into the recorder's
    // binding-refresh logic ahead of the real per-segment dispatch perturbed
    // state the real dispatch's own prepareReplayInputs()/
    // tryRebindDriftedInput() depends on, even when the preflight itself
    // chose not to bail. The real bug this was trying to work around --
    // "the caller's replacement buffer is not a valid Vulkan allocation" --
    // is a genuine gap in tryRebindDriftedInput (VulkanSegmentRecorder.cpp):
    // a freshly constructed caller input that bypasses the staging path
    // (performPreReplaySync skips staging for inputs that fail
    // strideDescendingCAscendingF, e.g. a stride-0 unit dimension) may never
    // have been synced to a real Vulkan device allocation before replay
    // reaches it. That is fixed directly in tryRebindDriftedInput by forcing
    // allocateSpecial()/syncToSpecial() on the caller's replacement buffer
    // before concluding it has no valid successor -- mirroring CUDA's
    // tickHostWrite/syncToSpecial guarantee -- so every per-segment dispatch
    // (fast path or generic) gets a correctly synced buffer to rebind onto,
    // with no preflight-ordering trick required.
  }

  // Match ordinary dispatch and CUDA's frozen fast path: a segment runs bound
  // to its device, with its inputs migrated there and staged in that device's
  // table, and every exit restores the caller's device.
  auto executeOnSegmentDevice = [&](GraphSegment& segment, bool slotBySlot,
                                    bool& usedGraph) -> Status {
    if (!platformBindSegmentDevice(segment)) {
      return vulkanPlanFailure(
          "Vulkan frozen segment " + std::to_string(segment.def.startSlot) +
          "-" + std::to_string(segment.def.endSlot) +
          " could not bind its target device");
    }
    struct RestoreSegmentDevice {
      NativeDynamicShapePlan* plan;
      ~RestoreSegmentDevice() { plan->platformRestoreSegmentDevice(); }
    } restoreSegmentDevice{this};
    const Status migration =
        platformMigrateSegmentInputs(segment, callerInputs, numExternalInputs);
    if (migration != Status::OK) return migration;
    Status status = Status::OK;
    try {
      NDArray** staged = nullptr;
      status = stageInputs(callerInputs, "vulkan_frozen_segment_device", staged);
      if (status == Status::OK) {
        refreshStaleViewWrappersInSegment(segment, staged, numExternalInputs);
        status = slotBySlot
                     ? executeSegmentSlotBySlot(segment, staged, numExternalInputs, stream)
                     : platformExecuteSegmentWithBackends(
                           segment, staged, numExternalInputs, stream, usedGraph);
      }
    } catch (...) {
      platformCleanupMigratedInputs();
      throw;
    }
    platformCleanupMigratedInputs();
    return status;
  };

  const uint64_t currentDispatchFingerprint =
      (!spansDevices && planLifecycle_.isReplaying())
          ? sd::config::DispatchEpoch::getInstance().fingerprint()
          : 0;

  const bool checkDirectCache = !spansDevices && planLifecycle_.isReplaying() && externalInputs != nullptr;
  if (checkDirectCache && preStageDirectOk) {
    bool ok = true;
    // Verify the ~5 staged placeholders (indices where effective != caller at cache build).
    for (size_t si = 0; si < stagedCheckCount; ++si) {
      const auto& sc = stagedChecksPtr[si];
      if (sc.index < 0 || sc.index >= numExternalInputs) {
        ok = false;
        break;
      }
      NDArray* arr = externalInputs[sc.index];
      DataBuffer* db = arr != nullptr ? arr->dataBuffer() : nullptr;
      if (db != sc.db) {
        ok = false;
        break;
      }
      if (arr != nullptr) {
        if (arr->offset() != sc.offset) {
          ok = false;
          break;
        }
        if (sc.shapeBuf == nullptr || arr->shapeInfoConstBuffer() != sc.shapeBuf) {
          if (arr->shapeInfo() != sc.shapeInfo) {
            ok = false;
            break;
          }
        }
      } else if (sc.shapeInfo != nullptr) {
        ok = false;
        break;
      }
    }
    // Verify no variable external input outside stagedChecksPtr transitioned to/from staging.
    if (ok && externalInputs != callerInputs) {
      for (int idx : cachedVariableExtIndices_) {
        if (idx < 0 || idx >= numExternalInputs) continue;
        if (externalInputs[idx] == callerInputs[idx]) continue;
        bool inStaged = false;
        for (size_t si = 0; si < stagedCheckCount; ++si) {
          if (stagedChecksPtr[si].index == idx) {
            inStaged = true;
            break;
          }
        }
        if (!inStaged) {
          ok = false;
          break;
        }
      }
    }
    if (ok && outputSlots_ != nullptr) {
      for (size_t vi = 0; vi < viewCheckCount; ++vi) {
        const int outSi = viewSlotsPtr[vi];
        if (outSi < 0 || outSi >= totalOutputSlots_ ||
            outputSlots_[outSi] != viewPtrsPtr[vi]) {
          ok = false;
          break;
        }
      }
    }
    directSurfaceMatches = ok;
  } else if (checkDirectCache || (anyUndelivered && !hasSegmentNeeded)) {
    std::lock_guard<std::mutex> lk(frozenDeviceScanMutex());
    if (checkDirectCache) {
      auto it = frozenDirectReplayMap().find(this);
      if (it != frozenDirectReplayMap().end()) {
        const FrozenDirectReplayCache& dc = it->second;
        if (dc.valid && dc.numSlots == numSlots_ && dc.numExt == numExternalInputs &&
            dc.totalOutputSlots == totalOutputSlots_ && dc.outputSlotsPtr == outputSlots_ &&
            dc.numSegments == segments_.size() &&
            dc.extChecks.size() == static_cast<size_t>(numExternalInputs)) {
          bool ok = true;
          const auto* extChecksData = dc.extChecks.data();
          for (int i = 0; i < numExternalInputs; ++i) {
            const auto& ec = extChecksData[i];
            NDArray* arr = externalInputs[i];
            DataBuffer* db = arr != nullptr ? arr->dataBuffer() : nullptr;
            if (db != ec.db) {
              ok = false;
              break;
            }
            if (arr != nullptr) {
              if (arr->offset() != ec.offset) {
                ok = false;
                break;
              }
              if (ec.shapeBuf == nullptr || arr->shapeInfoConstBuffer() != ec.shapeBuf) {
                if (arr->shapeInfo() != ec.shapeInfo) {
                  ok = false;
                  break;
                }
              }
            } else if (ec.shapeInfo != nullptr) {
              ok = false;
              break;
            }
          }
          if (ok && outputSlots_ != nullptr) {
            for (size_t vi = 0; vi < dc.extFedViewOutputSlots.size(); ++vi) {
              const int outSi = dc.extFedViewOutputSlots[vi];
              if (outSi < 0 || outSi >= totalOutputSlots_ ||
                  outputSlots_[outSi] != dc.extFedViewOutputPtrs[vi]) {
                ok = false;
                break;
              }
            }
          }
          if (ok) {
            directSurfaceMatches = true;
            directSegCount = dc.segmentDirectEligible.size();
            if (directSegCount <= kInlineDirectSegs) {
              if (directSegCount > 0) {
                std::memcpy(inlineDirectEligible, dc.segmentDirectEligible.data(), directSegCount);
                std::memcpy(inlineDirectPureShape, dc.segmentHasPureShapeExports.data(), directSegCount);
                std::memcpy(inlineDirectRuntimeGen, dc.segmentRuntimeValueGen.data(),
                            directSegCount * sizeof(uint64_t));
              }
              directEligiblePtr = inlineDirectEligible;
              directPureShapePtr = inlineDirectPureShape;
              directRuntimeGenPtr = inlineDirectRuntimeGen;
            } else {
              heapDirectEligible = dc.segmentDirectEligible;
              heapDirectPureShape = dc.segmentHasPureShapeExports;
              heapDirectRuntimeGen = dc.segmentRuntimeValueGen;
              directEligiblePtr = heapDirectEligible.data();
              directPureShapePtr = heapDirectPureShape.data();
              directRuntimeGenPtr = heapDirectRuntimeGen.data();
            }
          }
        }
      }
    }
    if (anyUndelivered && !hasSegmentNeeded) {
      auto it = frozenSegmentNeededMap().find(this);
      if (it != frozenSegmentNeededMap().end()) {
        const FrozenSegmentNeededCache& sc = it->second;
        if (sc.slotsPtr == slots_ && sc.numSlots == numSlots_ &&
            sc.totalOutputSlots == totalOutputSlots_ &&
            sc.numSegments == segments_.size()) {
          if (const auto* matched = sc.findMask(*deliverOutputs); matched != nullptr) {
            hasSegmentNeeded = true;
            segmentNeededCount = matched->size();
            if (segmentNeededCount <= kInlineDirectSegs) {
              if (segmentNeededCount > 0) {
                std::memcpy(inlineSegmentNeeded, matched->data(), segmentNeededCount);
              }
              segmentNeededPtr = inlineSegmentNeeded;
            } else {
              heapSegmentNeeded = *matched;
              segmentNeededPtr = heapSegmentNeeded.data();
            }
          }
        }
      }
    }
  }

  // When the caller explicitly masks out outputs (for example, prefill steps that
  // do not consume lm_logits_last), skip pure tail segments that feed no delivered
  // output and perform no in-place/stateful mutation (mirrors CPU frozen fast path).
  if (anyUndelivered && !hasSegmentNeeded) {
      std::vector<uint8_t> segmentNeeded;
      auto slotHasSideEffect = [](const NativeSlot& slot) -> bool {
        if (slot.isInPlaceFused() ||
            slot.cf.controlFlowType != CF_NONE ||
            slot.hasOpTrait(sd::ops::OP_TRAIT_STATEFUL |
                            sd::ops::OP_TRAIT_SCATTER_ND |
                            sd::ops::OP_TRAIT_SCATTER_ND_UPDATE |
                            sd::ops::OP_TRAIT_NATIVE_HOST_LOOP) ||
            slot.wiring.numOutputs <= 0 ||
            slot.wiring.outputSlotIndices == nullptr) {
          return true;
        }
        const std::string& name = slot.ident.opName;
        if (name.empty()) return true;
        return name.find("scatter") != std::string::npos ||
               name.find("assign") != std::string::npos ||
               name.find("update") != std::string::npos ||
               name.find("kv_") != std::string::npos ||
               name.find("cache") != std::string::npos ||
               name.find("state") != std::string::npos ||
               name.find("random") != std::string::npos ||
               name.find("rng") != std::string::npos ||
               name.find("print") != std::string::npos ||
               name.find("assert") != std::string::npos ||
               name.find("inplace") != std::string::npos;
      };
      std::vector<uint8_t> neededSlot(static_cast<size_t>(totalOutputSlots_), 0);
      for (int i = 0; i < numRequestedOutputs; ++i) {
        if ((*deliverOutputs)[static_cast<size_t>(i)]) {
          const int slotIdx = requestedOutputSlotIndices_[i];
          if (slotIdx >= 0 && slotIdx < totalOutputSlots_) {
            neededSlot[static_cast<size_t>(slotIdx)] = 1;
          }
        }
      }
      segmentNeeded.assign(segments_.size(), 0);
      for (size_t segIdx = segments_.size(); segIdx-- > 0;) {
        const auto& seg = segments_[segIdx];
        if (seg.def.allFrozenConstants) continue;
        bool needed = false;
        const int sBegin = std::max(0, seg.def.startSlot);
        const int sEnd = std::min(numSlots_ - 1, seg.def.endSlot);
        for (int s = sBegin; s <= sEnd && !needed; ++s) {
          const NativeSlot& slot = slots_[s];
          if (slotHasSideEffect(slot)) {
            needed = true;
            break;
          }
          for (int o = 0; o < slot.wiring.numOutputs; ++o) {
            const int outIdx = slot.wiring.outputSlotIndices[o];
            if (outIdx >= 0 && outIdx < totalOutputSlots_ &&
                neededSlot[static_cast<size_t>(outIdx)] != 0) {
              needed = true;
              break;
            }
          }
        }
        if (needed) {
          segmentNeeded[segIdx] = 1;
          for (int s = sBegin; s <= sEnd; ++s) {
            const NativeSlot& slot = slots_[s];
            if (slot.wiring.inputSourceTypes == nullptr ||
                slot.wiring.inputSourceIndices == nullptr) {
              continue;
            }
            for (int j = 0; j < slot.wiring.numInputs; ++j) {
              if (slot.wiring.inputSourceTypes[j] == SOURCE_OP_OUTPUT) {
                const int src = slot.wiring.inputSourceIndices[j];
                if (src >= 0 && src < totalOutputSlots_) {
                  neededSlot[static_cast<size_t>(src)] = 1;
                }
              }
            }
          }
        }
      }
      {
        {
          std::lock_guard<std::mutex> lk(frozenDeviceScanMutex());
          FrozenSegmentNeededCache& cache = frozenSegmentNeededMap()[this];
          if (cache.slotsPtr != slots_ || cache.numSlots != numSlots_ ||
              cache.totalOutputSlots != totalOutputSlots_ ||
              cache.numSegments != segments_.size()) {
            cache.slotsPtr = slots_;
            cache.numSlots = numSlots_;
            cache.totalOutputSlots = totalOutputSlots_;
            cache.numSegments = segments_.size();
            cache.maskEntries.clear();
          }
          cache.upsertMask(*deliverOutputs, segmentNeeded);
        }
        auto& ff = tlVulkanPreReplay().frozenFast;
        if (ff.plan == this && ff.slots == slots_ && ff.numSegments == segments_.size()) {
          ff.hasSegmentNeeded = true;
          ff.deliverMask = *deliverOutputs;
          ff.segmentNeeded = segmentNeeded;
        }
      }
      hasSegmentNeeded = true;
      segmentNeededCount = segmentNeeded.size();
      if (segmentNeededCount <= kInlineDirectSegs) {
        if (segmentNeededCount > 0) {
          std::memcpy(inlineSegmentNeeded, segmentNeeded.data(), segmentNeededCount);
        }
        segmentNeededPtr = inlineSegmentNeeded;
      } else {
        heapSegmentNeeded = std::move(segmentNeeded);
        segmentNeededPtr = heapSegmentNeeded.data();
      }
  }

  auto* runAccounting = static_cast<PlanExecutionContext*>(activeExecCtx_);
  bool anyDirectReplay = false;
  bool anyLateSealedNotDirect = false;
  bool allSegmentsUsedGraph = true;
  for (size_t segIdx = 0; segIdx < segments_.size(); ++segIdx) {
    auto& segment = segments_[segIdx];
    if (segment.def.allFrozenConstants) {
      segment.exec.executionCount++;
      continue;
    }
    if (hasSegmentNeeded && segIdx < segmentNeededCount && segmentNeededPtr[segIdx] == 0) {
      continue;
    }
    const SegmentRunProbe runProbe(segment, totalGraphReplays_);
    // A non-capturable segment (a rule-native slot region, control flow, a
    // data-dependent extent) has no recording to replay. It runs its slots in
    // order on the staged inputs, as CUDA's frozen fast path does
    // (NativeDynamicShapePlan_cuda.cu, "Segments with terminal outcomes or
    // non-capturable"). SyncOverride: the frozen steady state has
    // needsSync()=false, and without it executeSlot skips registerSpecialUse,
    // so the next step would read stale device data.
    if (segment.def.selectedBackend == SelectedBackend::EMULATED_REPLAY) {
      allSegmentsUsedGraph = false;
      SyncOverride frozenEmulatedSync(*this, "vulkan_frozen_fast_path_emulated");
      const Status emuStatus =
          executeSegmentEmulatedReplay(segment, externalInputs,
                                       numExternalInputs, stream);
      runProbe.count(runAccounting, segment, totalGraphReplays_, emuStatus);
      if (emuStatus != Status::OK) {
        return vulkanPlanFailure(
            "Vulkan frozen emulated-replay segment " +
            std::to_string(segment.def.startSlot) + "-" +
            std::to_string(segment.def.endSlot) + " returned " +
            sd::statusName(emuStatus) + " (" +
            std::to_string(static_cast<int>(emuStatus)) + ")",
            emuStatus);
      }
      continue;
    }
    if (!segment.def.isCapturable &&
        segment.def.selectedBackend == SelectedBackend::SLOT_BY_SLOT) {
      allSegmentsUsedGraph = false;
      SyncOverride frozenSbsSync(*this, "vulkan_frozen_fast_path_sbs");
      bool unusedGraph = false;
      const Status sbsStatus =
          spansDevices ? executeOnSegmentDevice(segment, true, unusedGraph)
                       : executeSegmentSlotBySlot(segment, externalInputs,
                                                  numExternalInputs, stream);
      runProbe.count(runAccounting, segment, totalGraphReplays_, sbsStatus);
      if (sbsStatus != Status::OK) {
        return vulkanPlanFailure(
            "Vulkan frozen slot-by-slot segment " +
            std::to_string(segment.def.startSlot) + "-" +
            std::to_string(segment.def.endSlot) + " returned " +
            sd::statusName(sbsStatus) + " (" +
            std::to_string(static_cast<int>(sbsStatus)) + ")",
            sbsStatus);
      }
      segment.exec.executionCount++;
      continue;
    }
    if (segment.def.selectedBackend != SelectedBackend::GRAPH_BACKEND) {
      SegmentLifecycle::markFailed(segment.exec,
                                   "vulkan_frozen_non_vulkan_segment",
                                   segment.def.startSlot, segment.def.endSlot);
      const Status failure = vulkanPlanFailure(
          "Vulkan frozen fast path encountered non-Vulkan segment " +
          std::to_string(segment.def.startSlot) + "-" +
          std::to_string(segment.def.endSlot) + ", backend=" +
          std::to_string(static_cast<int>(segment.def.selectedBackend)));
      runProbe.count(runAccounting, segment, totalGraphReplays_, failure);
      return failure;
    }
    bool usedGraph = false;
    Status status = Status::OK;
    const bool tryDirectReplay =
        !spansDevices && directSurfaceMatches &&
        segIdx < directSegCount && directEligiblePtr[segIdx] == 1 &&
        segment.exec.segPhase.isSealed() &&
        segment.resolvedGraphBackend != nullptr &&
        segment.resolvedGraphBackendPolicy.artifactKind ==
            GraphBackendArtifactKind::BACKEND_REPLAY_HANDLE &&
        !segment.def.rangeHasDataDependentExtent &&
        !segment.def.hasDynamicBoundaryInputs &&
        segment.exec.executionCount > 0 &&
        segment.exec.replayHandle != nullptr &&
        segment.exec.replayHandle->isReady() &&
        currentDispatchFingerprint != 0 &&
        segment.resolvedDispatchFingerprint == currentDispatchFingerprint &&
        segment.resolvedExecutionMode == graphExecutionMode_ &&
        segment.exec.runtimeValueGeneration == directRuntimeGenPtr[segIdx] &&
        segment.resolvedGraphBackend->isAvailable();
    if (tryDirectReplay) {
      const Status guardStatus = checkExternalInputRuntimeGuardsForReplay(
          segment, externalInputs, numExternalInputs);
      if (guardStatus != Status::OK) {
        status = guardStatus;
      } else {
        const GraphBackendRequest* cachedReq = nullptr;
        if (directRequestsPtr != nullptr && segIdx < directRequestsPtr->size() &&
            directReqDispatchFp == currentDispatchFingerprint &&
            directReqExecMode == graphExecutionMode_) {
          const GraphBackendRequest& candReq = (*directRequestsPtr)[segIdx];
          const size_t numRec = lastExternalInputShapeInfoPtrs_.size();
          const LongType* const* curShapeInfos = numRec > 0 ? lastExternalInputShapeInfoPtrs_.data() : nullptr;
          const bool curValuesRec = lastExternalInputValuePtrs_.size() == numRec &&
                                    lastExternalInputValueCounts_.size() == numRec && numRec > 0;
          const double* const* curValues = curValuesRec ? lastExternalInputValuePtrs_.data() : nullptr;
          const LongType* curValueCounts = curValuesRec ? lastExternalInputValueCounts_.data() : nullptr;
          const LongType* curOffsets =
              (numRec > 0 && lastExternalInputOffsets_.size() == numRec) ? lastExternalInputOffsets_.data() : nullptr;
          NDArray** curLiveOutputs = (outputSlots_ != nullptr && totalOutputSlots_ > 0) ? outputSlots_ : nullptr;
          const int curNumLiveOutputs = (outputSlots_ != nullptr && totalOutputSlots_ > 0) ? totalOutputSlots_ : 0;
          if (candReq.totalSlots == numSlots_ &&
              candReq.runtimeCompilationAllowed == runtimeCompilationAllowed_ &&
              candReq.externalInputShapeInfos == curShapeInfos &&
              candReq.numExternalInputShapeInfos == static_cast<int>(numRec) &&
              candReq.externalInputOffsets == curOffsets &&
              candReq.externalInputValues == curValues &&
              candReq.externalInputValueCounts == curValueCounts &&
              candReq.liveOutputSlots == curLiveOutputs &&
              candReq.numLiveOutputSlots == curNumLiveOutputs) {
            cachedReq = &candReq;
          }
        }
        std::optional<GraphBackendRequest> fallbackReq;
        const GraphBackendRequest* reqPtr = cachedReq;
        if (reqPtr == nullptr) {
          fallbackReq.emplace(makeSegmentGraphBackendRequest(segment));
          if (outputSlots_ != nullptr && totalOutputSlots_ > 0) {
            fallbackReq->liveOutputSlots = outputSlots_;
            fallbackReq->numLiveOutputSlots = totalOutputSlots_;
          }
          reqPtr = &*fallbackReq;
        }
        const GraphBackendRequest& req = *reqPtr;
        const bool hasPureShapeExports =
            (directPureShapePtr == nullptr || segIdx >= directSegCount ||
             directPureShapePtr[segIdx] != 0);
        const uint64_t pureShapePreReplayConeHash = hasPureShapeExports
            ? vulkanPreReplayPureShapeConeHash(segment, externalInputs, numExternalInputs)
            : ~uint64_t{0};
        status = segment.resolvedGraphBackend->executeSegment(
            req, segment, slots_, externalInputs, numExternalInputs,
            outputSlots_, totalOutputSlots_, stream);
        if (status == Status::OK) {
          if (hasPureShapeExports) {
            vulkanPostReplayPureShapeConeUpdate(segment, pureShapePreReplayConeHash);
          }
          recordBackendExecution(segment);
          segment.exec.executionCount++;
          totalGraphReplays_++;
          segment.exec.lastReplayExecCount = executeCount_;
          usedGraph = true;
          anyDirectReplay = true;
          auto* handle = (segment.resolvedGraphBackend != nullptr &&
                          segment.resolvedGraphBackend->name() != nullptr &&
                          std::strcmp(segment.resolvedGraphBackend->name(), "Vulkan") == 0)
                             ? static_cast<VulkanReplayHandle*>(segment.exec.replayHandle.get())
                             : dynamic_cast<VulkanReplayHandle*>(segment.exec.replayHandle.get());
          if (handle != nullptr && handle->getRecorder() != nullptr) {
            for (const uint64_t reboundBytes :
                 handle->getRecorder()->lastPrepareReboundCopyBytes()) {
              noteReboundCopy(reboundBytes);
            }
          }
        } else if (status == Status::BAD_GRAPH) {
          invalidateFrozenDirectReplay(this);
          directSurfaceMatches = false;
          status = platformExecuteSegmentWithBackends(
              segment, externalInputs, numExternalInputs, stream, usedGraph);
        }
      }
    } else {
      status = spansDevices
                   ? executeOnSegmentDevice(segment, false, usedGraph)
                   : platformExecuteSegmentWithBackends(
                         segment, externalInputs, numExternalInputs, stream,
                         usedGraph);
      // If a tail segment (e.g. lm_head skipped during prefill by deliverOutputs)
      // was unsealed when frozenDirectReplayMap() was first populated and is now
      // sealed & ready after running here, trigger a one-time cache refresh so all
      // subsequent decode steps execute it on the direct replay fast path too.
      if (!spansDevices && directSurfaceMatches && status == Status::OK && usedGraph &&
          segment.exec.segPhase.isSealed() && segment.exec.replayHandle != nullptr &&
          segment.exec.replayHandle->isReady() &&
          (segIdx >= directSegCount || directEligiblePtr[segIdx] == 0)) {
        anyLateSealedNotDirect = true;
      }
    }
    if (!usedGraph || segment.resolvedGraphBackend == nullptr) allSegmentsUsedGraph = false;
    runProbe.count(runAccounting, segment, totalGraphReplays_, status);
    if (status == Status::OK && !usedGraph) {
      // platformExecuteSegmentWithBackends legitimately took the
      // warmup/recapture fallthrough this call (e.g. prepareReplayInputs()
      // detected a drifted/destroyed captured VkBuffer via
      // tryRebindDriftedInput and set needsRecaptureAfterFailedPrepare(),
      // which invalidates this segment's captures and falls through to
      // segDispatchWarmup -- see platformExecuteSegmentWithBackends above).
      // That is a correct, designed recovery path, not a failure: the
      // segment's captured command buffer referenced a VkBuffer handle that
      // no longer matches the caller's live allocation (Vulkan bakes
      // handles, not addresses, so a destroyed/reallocated buffer cannot be
      // replayed against, unlike CUDA's address-stable graphs), and it was
      // correctly invalidated instead of being replayed unsafely. Mirror
      // CUDA's composite-replay fallback for the analogous
      // needsArgRefresh()-detected-mid-loop case (NativeDynamicShapePlan_cuda.cu,
      // "Return MAYBE to fall back to the normal execute() path"): report
      // MAYBE so the caller retries this whole invocation through the
      // general phaseReplay()/execute() path, which re-derives outputs
      // slot-by-slot (idempotent against any segments already replayed
      // earlier in this same loop) and will re-capture this segment safely
      // against the caller's current live buffer. Do NOT treat this as a
      // hard plan failure -- that would discard a correctly computed
      // warmup result purely because the frozen graph wasn't used this call.
      DSP_DIAG(EXECUTE,
               "FROZEN_FAST_PATH: seg[%d-%d] returned OK without using the "
               "replay graph (legitimate recapture/warmup fallthrough) -- "
               "falling back to phaseReplay for this call",
               segment.def.startSlot, segment.def.endSlot);
      return Status::MAYBE;
    }
    if (status != Status::OK) {
      return vulkanPlanFailure(
          "Vulkan frozen segment " + std::to_string(segment.def.startSlot) +
          "-" + std::to_string(segment.def.endSlot) + " returned " +
          sd::statusName(status) + " (" +
          std::to_string(static_cast<int>(status)) +
          "), usedGraph=" + std::to_string(usedGraph ? 1 : 0),
          status);
    }
  }

  if (!spansDevices && planLifecycle_.isReplaying() && allSegmentsUsedGraph &&
      (!directSurfaceMatches || anyLateSealedNotDirect) &&
      externalInputs != nullptr && outputSlots_ != nullptr) {
    FrozenDirectReplayCache dc;
    dc.numSlots = numSlots_;
    dc.numExt = numExternalInputs;
    dc.totalOutputSlots = totalOutputSlots_;
    dc.outputSlotsPtr = outputSlots_;
    dc.numSegments = segments_.size();
    dc.verifiedSurfaceToken = verifiedSurfaceToken;
    dc.extChecks.resize(static_cast<size_t>(numExternalInputs));
    dc.stagedExtChecks.clear();
    for (int i = 0; i < numExternalInputs; ++i) {
      NDArray* arr = externalInputs[i];
      DataBuffer* db = arr != nullptr ? arr->dataBuffer() : nullptr;
      const LongType off = arr != nullptr ? arr->offset() : 0;
      const ConstantShapeBuffer* sbuf = arr != nullptr ? arr->shapeInfoConstBuffer() : nullptr;
      const LongType* si = arr != nullptr ? arr->shapeInfo() : nullptr;
      const uint8_t staged =
          (callerInputs != nullptr && externalInputs != callerInputs && externalInputs[i] != callerInputs[i]) ? 1u : 0u;
      dc.extChecks[static_cast<size_t>(i)] = {db, off, sbuf, si, staged};
      if (staged != 0) {
        dc.stagedExtChecks.push_back({i, db, off, sbuf, si});
      }
    }
    dc.segmentDirectEligible.assign(segments_.size(), 0);
    dc.segmentHasPureShapeExports.assign(segments_.size(), 1);
    dc.dispatchFingerprint = currentDispatchFingerprint;
    dc.executionMode = graphExecutionMode_;
    auto reqVec = std::make_shared<std::vector<GraphBackendRequest>>(segments_.size());
    dc.segmentRuntimeValueGen.assign(segments_.size(), 0);
    const bool multiSeg = segments_.size() > 1;
    std::vector<uint32_t> segOutputStamp;
    if (multiSeg && totalOutputSlots_ > 0) {
      segOutputStamp.assign(static_cast<size_t>(totalOutputSlots_), 0);
    }
    uint32_t curSegStamp = 0;
    for (size_t si = 0; si < segments_.size(); ++si) {
      const GraphSegment& seg = segments_[si];
      dc.segmentRuntimeValueGen[si] = seg.exec.runtimeValueGeneration;
      if (seg.def.allFrozenConstants ||
          seg.def.selectedBackend != SelectedBackend::GRAPH_BACKEND ||
          seg.def.rangeHasDataDependentExtent ||
          seg.def.hasDynamicBoundaryInputs ||
          !seg.exec.segPhase.isSealed() ||
          seg.resolvedGraphBackend == nullptr ||
          seg.resolvedGraphBackendPolicy.artifactKind !=
              GraphBackendArtifactKind::BACKEND_REPLAY_HANDLE ||
          seg.exec.replayHandle == nullptr || !seg.exec.replayHandle->isReady()) {
        continue;
      }
      if (multiSeg && !segOutputStamp.empty()) {
        ++curSegStamp;
        for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; ++s) {
          for (int o = 0; o < slots_[s].wiring.numOutputs; ++o) {
            const int outIdx = slots_[s].wiring.outputSlotIndices[o];
            if (outIdx >= 0 && outIdx < totalOutputSlots_) {
              segOutputStamp[static_cast<size_t>(outIdx)] = curSegStamp;
            }
          }
        }
      }
      bool eligible = true;
      for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; ++s) {
        const NativeSlot& slot = slots_[s];
        if (kernelspec::hostShapesDataDependentExtent(slot)) {
          eligible = false;
          break;
        }
        const bool isValueDep = slot.flags.outputShapeDependsOnInputValues;
        const bool isHostReadback = slot.hasOpTrait(sd::ops::OP_TRAIT_HOST_READBACK);
        for (int ii = 0; ii < slot.wiring.numInputs; ++ii) {
          const int srcIdx = slot.wiring.inputSourceIndices[ii];
          if (srcIdx < 0) {
            if (dsp::isExternalShapeControlInput(slot, ii)) {
              eligible = false;
              break;
            }
          } else if (multiSeg && (isValueDep || isHostReadback) &&
                     (srcIdx >= totalOutputSlots_ || segOutputStamp.empty() ||
                      segOutputStamp[static_cast<size_t>(srcIdx)] != curSegStamp)) {
            eligible = false;
            break;
          }
        }
        if (!eligible) break;
        if ((slot.isViewCapableOp() || slot.isIdentityOp()) && slot.wiring.numInputs >= 1 &&
            slot.wiring.inputSourceIndices[0] < 0) {
          for (int oi = 0; oi < slot.wiring.numOutputs; ++oi) {
            const int outSi = slot.wiring.outputSlotIndices[oi];
            if (outSi >= 0 && outSi < totalOutputSlots_) {
              dc.extFedViewOutputSlots.push_back(outSi);
              dc.extFedViewOutputPtrs.push_back(outputSlots_[outSi]);
            }
          }
        }
      }
      // 0 = unsealed when cache was built, 1 = inspected sealed & direct-eligible,
      // 2 = inspected sealed & permanently ineligible (avoids rebuilding dc every step).
      dc.segmentDirectEligible[si] = eligible ? 1 : 2;
      if (eligible) {
        const uint64_t probeCone =
            vulkanPreReplayPureShapeConeHash(seg, externalInputs, numExternalInputs);
        dc.segmentHasPureShapeExports[si] = (probeCone == ~uint64_t{0}) ? 0 : 1;
        GraphBackendRequest segReq = makeSegmentGraphBackendRequest(seg);
        if (outputSlots_ != nullptr && totalOutputSlots_ > 0) {
          segReq.liveOutputSlots = outputSlots_;
          segReq.numLiveOutputSlots = totalOutputSlots_;
        }
        (*reqVec)[si] = std::move(segReq);
      }
    }
    dc.segmentRequests = std::move(reqVec);
    dc.valid = true;
    std::lock_guard<std::mutex> lk(frozenDeviceScanMutex());
    frozenDirectReplayMap()[this] = std::move(dc);
    g_frozenDirectScanEpoch.fetch_add(1, std::memory_order_acq_rel);
  }

  const auto tAfterSegs = diagBreakdown ? HiClock::now() : HiClock::time_point{};
  // All segments replayed. Deliver through the shared multi-device boundary:
  // views are detached into plan-owned delivery storage on the primary device,
  // so internal producer buffers baked into recorded segments stay stable.
  // Match CUDA's requested-output boundary contract. A replayed view still
  // aliases an internal/external buffer; materialize it before returning so the
  // next replay cannot mutate a previously returned Java result. Outputs the
  // caller does not read are neither materialized nor published.
  auto delivered = [deliverOutputs](int i) {
    return deliverOutputs == nullptr || (*deliverOutputs)[i];
  };
  const auto& segBinding = tlVulkanPreReplay().segmentDeviceBinding;
  const int deliveryDevice =
      segBinding.active ? segBinding.previousDevice : callerDevice;
  for (int i = 0; i < numRequestedOutputs; ++i) {
    if (!delivered(i)) continue;
    const int slot = requestedOutputSlotIndices_[i];
    if (slot >= 0 && slot < totalOutputSlots_ &&
        hasControlFlow_ && slotIsDead_ != nullptr &&
        slot < slotIsDeadSize_ && slotIsDead_[slot]) {
      requestedOutputs[i] = nullptr;
      continue;
    }
    if (slot < 0 || slot >= totalOutputSlots_ || outputSlots_[slot] == nullptr) {
      DSP_DIAG(EXECUTE,
               "FROZEN_FAST_PATH: required output unpublished index=%d slot=%d",
               i, slot);
      return Status::BAD_OUTPUT;
    }
    NDArray* outArr = outputSlots_[slot];
    DataBuffer* outBuf = outArr->dataBuffer();
    if (deliveryDevice >= 0 && outBuf != nullptr && outBuf->isValid() &&
        outBuf->deviceId() == deliveryDevice && !outArr->isView()) {
      requestedOutputs[i] = outArr;
    } else {
      requestedOutputs[i] = platformGetOutputForDevice0(outArr, slot, i);
    }
    if (requestedOutputs[i] == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
          "DSP frozen output migration returned null");
      return Status::BAD_OUTPUT;
    }
  }
  const VkResult deferredFlush = frozenDeferredGuard.flush();
  if (deferredFlush != VK_SUCCESS) {
    return vulkanPlanFailure(
        "Vulkan frozen fast-path step submission failed (VkResult=" +
        std::to_string(static_cast<int>(deferredFlush)) + ")");
  }
  if (diagBreakdown) {
    const auto tEnd = HiClock::now();
    DSP_DIAG(TIMING,
             "VULKAN_FROZEN_BREAKDOWN exec=%d direct=%d scan_us=%.1f stage_us=%.1f view_us=%.1f seg_us=%.1f out_us=%.1f total_us=%.1f",
             executeCount_, anyDirectReplay ? 1 : 0, usBetween(t0, tAfterScan), usBetween(tAfterScan, tAfterStage),
             usBetween(tAfterStage, tAfterView), usBetween(tAfterView, tAfterSegs),
             usBetween(tAfterSegs, tEnd), usBetween(t0, tEnd));
  }
  incrementExecuteCount("native_replay");
  return Status::OK;
}

void NativeDynamicShapePlan::platformPreExecuteSetup(
    NDArray** /*externalInputs*/, int /*numExternalInputs*/, void* stream) {
  auto* resolved = resolveExecutionStream(stream);
  if (resolved == nullptr) {
    THROW_EXCEPTION("Vulkan DSP execution stream is unavailable");
  }
}

bool NativeDynamicShapePlan::platformShouldKeepSegmentCache(
    const GraphSegment& segment) const {
  return segment.def.selectedBackend == SelectedBackend::GRAPH_BACKEND &&
         ((segment.exec.replayHandle && segment.exec.replayHandle->isReady()) ||
          (segment.def.isCapturable && !segment.exec.compilationFailed));
}

bool dspShouldDeferDynamicBoundaryPrecompile(
    GraphExecutionMode mode, bool hasDynamicSegmentBoundaries,
    const GraphBackendRequest& request, const std::vector<std::string>& backendPriority,
    const GraphSegment& seg, int planExecuteCount);
void dspMarkSegmentDriftDeferred(const NativeDynamicShapePlan* plan, const GraphSegment& seg,
                                 NativeSlot* slots, int numSlots, int totalOutputSlots,
                                 const int* reqSlots, int numReq, LongType shapeKey);
bool dspHasStabilizedDriftShapeKey(const GraphSegment& seg, LongType segShapeKey,
                                   GraphExecutionMode mode, uint64_t dispatchFp);

void NativeDynamicShapePlan::platformPrecompileSegments(
    NDArray** externalInputs, int numExternalInputs) {
  DSP_REQUIRE_PLAN_PHASE_AT_MOST(PlanPhase::SHAPES_FROZEN,
                                 "platformPrecompileSegments");
  if (planLifecycle_.compilationDone || executeCount_ < 1 ||
      ModeContract::forMode(graphExecutionMode_).isSlotBySlot) {
    return;
  }

  const auto& chain = getGraphBackendCandidates();
  if (chain.empty()) {
    DSP_DIAG(COMPILE, "platformPrecompileSegments: no Vulkan graph backend resolved, skipping");
    return;
  }

  struct PrecompileAdmissionMemoGuard {
    PrecompileAdmissionMemoGuard(const NativeSlot* s, int n) {
      beginBuildSegmentsAdmissionMemo(s);
      kernelspec::beginBuildSegmentsConstSourceMemo(s, n);
    }
    ~PrecompileAdmissionMemoGuard() {
      kernelspec::endBuildSegmentsConstSourceMemo();
      endBuildSegmentsAdmissionMemo();
    }
  } precompileMemoGuard(slots_, numSlots_);

  auto hasDeadOrUnpopulatedInternalInput = [&](const GraphSegment& candidate) -> bool {
    if (!hasControlFlow_) return false;
    for (int s = candidate.def.startSlot; s <= candidate.def.endSlot; ++s) {
      const NativeSlot& slot = slots_[s];
      if (slot.wiring.inputSourceIndices == nullptr) continue;
      for (int i = 0; i < slot.wiring.numInputs; ++i) {
        const int src = slot.wiring.inputSourceIndices[i];
        if (src < 0) continue;
        if ((slotIsDead_ != nullptr && src < slotIsDeadSize_ && slotIsDead_[src]) ||
            outputSlots_ == nullptr || src >= totalOutputSlots_ || outputSlots_[src] == nullptr) {
          return true;
        }
      }
    }
    return false;
  };
  const uint64_t currentDispatchFp = sd::config::DispatchEpoch::getInstance().fingerprint();
  for (auto& seg : segments_) {
    const GraphBackendRequest deferPreCheckRequest = makeSegmentGraphBackendRequest(seg);
    const bool deferDynamicPrecompile = dspShouldDeferDynamicBoundaryPrecompile(
        graphExecutionMode_, hasDynamicSegmentBoundaries_,
        deferPreCheckRequest, backendPriority_, seg, executeCount_);
    if (seg.def.selectedBackend != SelectedBackend::GRAPH_BACKEND ||
        seg.resolvedGraphBackend != nullptr ||
        !seg.def.isCapturable || seg.exec.compilationFailed ||
        (seg.def.allFrozenConstants && !seg.exec.compiledByBackend.empty()) ||
        (seg.exec.executionCount == 0 && !deferDynamicPrecompile) ||
        hasDeadOrUnpopulatedInternalInput(seg)) {
      continue;
    }

    if (graphExecutionMode_ == GraphExecutionMode::GEM_PORTABLE_REPLAY &&
        ModeContract::forMode(graphExecutionMode_).allowsFallback) {
      const GraphBackendRequest portableRequest = makeSegmentGraphBackendRequest(seg);
      if (!portableRequest.explicitSegmentOverride) {
        bool hasDeviceWorkSlot = false;
        for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
          const NativeSlot& slot = slots_[s];
          const bool resolvedIdentityAlias = slot.isIdentityOp() && !slot.hasOpTrait(sd::ops::OP_TRAIT_BACKWARD);
          if (!slot.slotPhase.isViewProducer && !resolvedIdentityAlias) {
            hasDeviceWorkSlot = true;
            break;
          }
        }
        if (!hasDeviceWorkSlot) {
          seg.def.selectedBackend = SelectedBackend::EMULATED_REPLAY;
          seg.setResolvedGraphBackend(nullptr, portableRequest);
          SegmentLifecycle::prepareFunctionalReplayHandoff(seg.exec, seg.def.startSlot, seg.def.endSlot);
          DSP_DIAG(COMPILE,
                   "platformPrecompileSegments: seg[%d-%d] has zero device-work slots under GEM_PORTABLE_REPLAY; "
                   "handing off to FunctionalReplay (EMULATED_REPLAY)",
                   seg.def.startSlot, seg.def.endSlot);
          continue;
        }
      }
    }

    if (!platformBindSegmentDevice(seg)) {
      DSP_DIAG(COMPILE,
               "platformPrecompileSegments: seg[%d-%d] could not bind target Vulkan device, skipping",
               seg.def.startSlot, seg.def.endSlot);
      continue;
    }
    struct SegmentDeviceGuard {
      NativeDynamicShapePlan* plan;
      ~SegmentDeviceGuard() { plan->platformRestoreSegmentDevice(); }
    } deviceGuard{this};

    const DspStagingSyncResult stagingResult =
        performPreReplaySync(externalInputs, numExternalInputs, nullptr, "platformPrecompileSegments");
    NDArray** effectiveInputs =
        (stagingResult.ok() && stagingResult.effectiveExternals != nullptr)
            ? stagingResult.effectiveExternals
            : externalInputs;

    // Refresh any view wrappers inside this segment before recording: if an
    // earlier data-dependent segment in this precompile pass pre-grew its
    // output buffer to its upper-bound capacity, a downstream view op (e.g.
    // permute/reshape over a Where output) must point at that grown DataBuffer
    // before its own command buffer is recorded.
    {
      const int firstOutSlot = dsp::firstSegmentOutputSlot(
          slots_, numSlots_, seg.def.startSlot, seg.def.endSlot, totalOutputSlots_);
      if (outputSlots_ != nullptr && firstOutSlot >= 0 && outputSlots_[firstOutSlot] != nullptr) {
        refreshStaleViewWrappersInSegment(seg, effectiveInputs, numExternalInputs);
      }
    }

    // Stage cross-device producer outputs and remote externals onto this segment's
    // bound device before recording/lowering, matching executeSegmentWithGraphBackend
    // so baked replica addresses are resident on the target device and restored after.
    const Status migrationStatus =
        platformMigrateSegmentInputs(seg, effectiveInputs, numExternalInputs);
    struct MigratedInputGuard {
      NativeDynamicShapePlan* plan;
      ~MigratedInputGuard() { plan->platformCleanupMigratedInputs(); }
    } migratedGuard{this};
    if (migrationStatus != Status::OK) {
      DSP_DIAG(COMPILE,
               "platformPrecompileSegments: seg[%d-%d] cross-device input migration failed, skipping",
               seg.def.startSlot, seg.def.endSlot);
      continue;
    }

    const LongType segShapeKey =
        computeSegmentShapeKey(seg, effectiveInputs, numExternalInputs);
    seg.def.shapeKeyState.recordComputed(segShapeKey);

    if (deferDynamicPrecompile) {
      if (dspHasStabilizedDriftShapeKey(seg, segShapeKey, graphExecutionMode_, currentDispatchFp)) {
        DSP_DIAG(COMPILE,
                 "DYNAMIC_DRIFT_PRECOMPILE_STABILIZED_HIT: seg[%d-%d] shapeKey=%lld — loading cached Vulkan pipeline on init",
                 seg.def.startSlot, seg.def.endSlot, static_cast<long long>(segShapeKey));
      } else {
        dspMarkSegmentDriftDeferred(this, seg, slots_, numSlots_, totalOutputSlots_,
                                    requestedOutputSlotIndices_, numRequestedOutputs_, segShapeKey);
        DSP_DIAG(COMPILE,
                 "DYNAMIC_DRIFT_PRECOMPILE_DEFERRED: seg[%d-%d] shapeKey=%lld — deferring Vulkan precompile until shape repeats",
                 seg.def.startSlot, seg.def.endSlot, static_cast<long long>(segShapeKey));
        continue;
      }
    }

    // Pre-grow data-dependent output buffers (e.g. Where/NonZero compaction)
    // to their upper-bound capacity BEFORE recording this segment and its
    // downstream consumers, while preserving the live warmup shape and data via
    // an RAII restore guard. Without this, exec=1's first grow reallocates the
    // output DataBuffer from the shrunk warmup size to the upper bound, forcing
    // both this segment to record on exec=1 and every downstream consumer to
    // re-record on exec=1 due to DataBuffer::getLenInBytes() growth.
    struct SavedDdeOutput {
      int outSlotIdx = -1;
      std::vector<LongType> savedShapeInfo;
      NDArray* oldArr = nullptr;
      size_t savedBytes = 0;
      bool wasDeviceActual = false;
      bool wasHostActual = false;
    };
    struct DdePregrowGuard {
      NativeDynamicShapePlan* plan = nullptr;
      std::vector<SavedDdeOutput> saved;
      bool active = false;
      ~DdePregrowGuard() {
        if (!active || plan == nullptr) return;
        for (const auto& entry : saved) {
          if (entry.outSlotIdx >= 0 && !entry.savedShapeInfo.empty()) {
            plan->resizeDynamicOutputSlotForBackend(entry.outSlotIdx, entry.savedShapeInfo.data());
          }
        }
      }
    } ddePregrowGuard{this, {}, false};

    if (seg.def.rangeHasDataDependentExtent && outputSlots_ != nullptr && totalOutputSlots_ > 0) {
      bool canPregrow = true;
      for (int s = seg.def.startSlot; s <= seg.def.endSlot && canPregrow; ++s) {
        if (!slots_[s].hasDynamicOutputSize()) continue;
        if (slots_[s].wiring.outputSlotIndices == nullptr) {
          canPregrow = false;
          break;
        }
        for (int o = 0; o < slots_[s].wiring.numOutputs; ++o) {
          const int outSlotIdx = slots_[s].wiring.outputSlotIndices[o];
          if (outSlotIdx < 0 || outSlotIdx >= totalOutputSlots_) {
            canPregrow = false;
            break;
          }
          NDArray* arr = outputSlots_[outSlotIdx];
          if (arr == nullptr || !arr->hasValidShapeInfo() || arr->isEmpty() || arr->dataBuffer() == nullptr ||
              !arr->dataBuffer()->isValid() || arr->dataBuffer()->isClosed()) {
            canPregrow = false;
            break;
          }
          const int siLen = shape::shapeInfoLength(arr->rankOf());
          SavedDdeOutput entry;
          entry.outSlotIdx = outSlotIdx;
          entry.savedShapeInfo.assign(arr->shapeInfo(), arr->shapeInfo() + siLen);
          entry.oldArr = arr;
          entry.savedBytes = static_cast<size_t>(arr->lengthOf()) * DataTypeUtils::sizeOfElement(arr->dataType());
          entry.wasDeviceActual = arr->isActualOnDeviceSide() && arr->dataBuffer()->special() != nullptr;
          entry.wasHostActual = arr->isActualOnHostSide() && arr->dataBuffer()->primary() != nullptr;
          ddePregrowGuard.saved.push_back(std::move(entry));
        }
      }
      if (canPregrow && !ddePregrowGuard.saved.empty()) {
        class PrecompileResizer final : public DynamicOutputResizer {
         public:
          explicit PrecompileResizer(NativeDynamicShapePlan* p) : plan_(p) {}
          NDArray* resizeDynamicOutputSlot(int slotIdx, const LongType* newShapeInfo) override {
            return plan_->resizeDynamicOutputSlotForBackend(slotIdx, newShapeInfo);
          }
         private:
          NativeDynamicShapePlan* plan_;
        } resizer(this);
        const int devId = VulkanDeviceManager::currentDeviceId();
        std::string growReason;
        if (kernelspec::growDataDependentOutputs(kernelspec::kEngineVulkan, devId, slots_, seg.def.startSlot,
                                                 seg.def.endSlot, effectiveInputs, numExternalInputs, outputSlots_,
                                                 totalOutputSlots_, &resizer, growReason) == Status::OK) {
          ddePregrowGuard.active = true;
          VulkanExecutionStream* copyStream = VulkanExecutionStream::currentOrDefault(devId);
          for (const auto& entry : ddePregrowGuard.saved) {
            NDArray* newArr = outputSlots_[entry.outSlotIdx];
            if (newArr == nullptr || newArr == entry.oldArr || entry.savedBytes == 0) continue;
            DataBuffer* oldDb = entry.oldArr != nullptr ? entry.oldArr->dataBuffer() : nullptr;
            DataBuffer* newDb = newArr->dataBuffer();
            if (oldDb == nullptr || newDb == nullptr || newDb->getLenInBytes() < entry.savedBytes) continue;
            if (entry.wasHostActual && oldDb->primary() != nullptr && newDb->primary() != nullptr) {
              std::memcpy(newDb->primary(), oldDb->primary(), entry.savedBytes);
              newDb->writePrimary();
              if (entry.wasDeviceActual) {
                newDb->allocateSpecial();
                newDb->syncToSpecial(/*forceSync=*/true);
              }
            } else if (entry.wasDeviceActual && oldDb->special() != nullptr && copyStream != nullptr) {
              newDb->allocateSpecial();
              if (newDb->special() != nullptr &&
                  VulkanMemoryPool::getInstance().copyDeviceToDeviceAsync(
                      newDb->special(), oldDb->special(), entry.savedBytes, copyStream)) {
                newDb->writeSpecial();
              }
            }
          }
        }
      }
    }

    const GraphBackendRequest segmentRequest = makeSegmentGraphBackendRequest(seg);
    const auto lowering = GraphBackendResolver::lowerSegment(
        segmentRequest, segmentGraphBackendCandidates(seg), seg.resolvedGraphBackend, seg, slots_,
        seg.def.startSlot, seg.def.endSlot, effectiveInputs, numExternalInputs,
        outputSlots_, totalOutputSlots_, segShapeKey, numSlots_,
        requestedOutputSlotIndices_, numRequestedOutputs_);
    if (lowering.succeeded()) {
      seg.setResolvedGraphBackend(lowering.backend, segmentRequest);
      if (!lowering.attempts.empty()) {
        seg.compilationAudit = lowering.attempts.back().audit;
        lastCompilationAudit_ = seg.compilationAudit;
      }
      if (!seg.exec.segPhase.isSealed()) {
        sd::graph::requireSegmentWrittenInputsDisjoint(
            slots_, seg.def.startSlot, seg.def.endSlot, effectiveInputs,
            numExternalInputs, outputSlots_, totalOutputSlots_, "precompile seal");
      }
      seg.exec.cachedShapeKey = segShapeKey;
      seg.def.shapeKeyState.markCompiled(segShapeKey);
      if (seg.resolvedGraphBackendPolicy.artifactKind ==
              GraphBackendArtifactKind::BACKEND_REPLAY_HANDLE &&
          seg.exec.replayHandle && seg.exec.replayHandle->isReady() &&
          !seg.exec.segPhase.isSealed()) {
        SegmentLifecycle::markBackendReplayHandleSealed(
            seg.exec, lowering.backend->name(), segShapeKey,
            seg.def.startSlot, seg.def.endSlot);
      }
      if (seg.exec.segPhase.isSealed()) {
        seg.resolvedDispatchFingerprint =
            sd::config::DispatchEpoch::getInstance().fingerprint();
        seg.resolvedExecutionMode = graphExecutionMode_;
      }
      DSP_DIAG(COMPILE,
               "platformPrecompileSegments: seg[%d-%d] compiled by %s",
               seg.def.startSlot, seg.def.endSlot, lowering.backend->name());
    } else if (!lowering.attempts.empty()) {
      seg.compilationAudit = lowering.attempts.back().audit;
      lastCompilationAudit_ = seg.compilationAudit;
    }
  }
}

namespace {
// Bind `target` as this thread's device and DSP stream; undone by
// platformRestoreSegmentDevice().
bool bindPlanDevice(int target) {
  auto& manager = VulkanDeviceManager::getInstance();
  if (!manager.initialize()) return false;

  const int previous = VulkanDeviceManager::currentDeviceId();
  if (target < 0 || target >= manager.deviceCount()) return false;
  if (target == previous) return true;
  auto& segBinding = tlVulkanPreReplay().segmentDeviceBinding;
  if (segBinding.active) return false;

  segBinding.active = true;
  segBinding.previousDevice = previous;
  segBinding.previousDspStream = dspGetExecutionStream();
  if (!manager.setCurrentDevice(target)) {
    segBinding = {};
    return false;
  }

  auto* targetStream = VulkanExecutionStream::currentOrDefault(target);
  if (targetStream == nullptr) {
    manager.setCurrentDevice(previous);
    segBinding = {};
    return false;
  }
  dspSetExecutionStream(targetStream);
  // Without a window on this device every submission of the bound segment
  // takes its own fence and vkQueueSubmit. platformRestoreSegmentDevice closes
  // the window, so the batch is on the queue before any other device reads
  // this segment's outputs.
  VulkanDeviceContext* deferredContext = VulkanDeviceContext::getContext(target);
  if (deferredContext != nullptr && deferredContext->beginDeferredSubmission()) {
    segBinding.deferredContext = deferredContext;
  }
  return true;
}
}  // namespace

// Kernel status boundary: every Vulkan device's record (execution/vulkan/LaunchContext.cpp), the current device's
// on the boundary stream first. A segment may run on any device bindPlanDevice selects; a device whose record no
// dispatch ever bound has none, so the walk over the others reads the registry and queues nothing for them.
bool NativeDynamicShapePlan::platformConsumeKernelStatus(void* stream, std::string& detail) const {
  KernelStatusReport report;
  const int current = VulkanDeviceManager::currentDeviceId();
  if (consumeVulkanKernelStatus(current, stream, report)) {
    detail = describeKernelStatus(report);
    return true;
  }
  const int devices = VulkanDeviceManager::getInstance().deviceCount();
  for (int device = 0; device < devices; ++device) {
    if (device == current || !consumeVulkanKernelStatus(device, nullptr, report)) continue;
    DSP_DIAG(EXECUTE, "kernel status: plan=%p consumed a refusal from Vulkan device %d at a boundary on device %d",
             static_cast<const void*>(this), device, current);
    detail = describeKernelStatus(report);
    return true;
  }
  return false;
}

void NativeDynamicShapePlan::platformPublishKernelStatus(void* stream) {
  const int current = VulkanDeviceManager::currentDeviceId();
  publishVulkanKernelStatus(current, stream);
  const int devices = VulkanDeviceManager::getInstance().deviceCount();
  for (int device = 0; device < devices; ++device)
    if (device != current) publishVulkanKernelStatus(device, nullptr);
}

bool NativeDynamicShapePlan::platformBindSegmentDevice(
    const GraphSegment& segment) {
  return bindPlanDevice(targetDeviceFor(segment, slots_, numSlots_));
}

void NativeDynamicShapePlan::platformRestoreSegmentDevice() {
  auto& segBinding = tlVulkanPreReplay().segmentDeviceBinding;
  if (!segBinding.active) return;
  auto saved = segBinding;
  segBinding = {};
  // Close the bound device's window while this thread is still on that device:
  // the segment's batch reaches its queue here, and a rejected submit is
  // recorded on the error reference carried to the caller below. The batch's
  // submission value is also recorded failed, so its readers fail closed.
  if (saved.deferredContext != nullptr) {
    const VkResult flushed = saved.deferredContext->endDeferredSubmission();
    if (flushed != VK_SUCCESS) {
      auto* flushErrors = LaunchContext::defaultContext()->errorReference();
      if (flushErrors->errorCode() == 0) {
        flushErrors->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
        flushErrors->setErrorMessage(
            "Vulkan segment step submission failed on device " +
            std::to_string(saved.deferredContext->deviceId()) + " (VkResult=" +
            std::to_string(static_cast<int>(flushed)) + ")");
      }
    }
  }
  // A thread's error reference is per device. Carry an error the segment
  // recorded on its device back to the caller's, or the plan reports the
  // failure without its detail.
  auto* segmentErrors = LaunchContext::defaultContext()->errorReference();
  const int errorCode = segmentErrors->errorCode();
  std::string errorMessage;
  if (errorCode != 0) {
    const char* message = segmentErrors->errorMessage();
    errorMessage = message != nullptr ? message : "";
    segmentErrors->setErrorCode(0);
    segmentErrors->setErrorMessage("");
  }
  VulkanDeviceManager::getInstance().setCurrentDevice(saved.previousDevice);
  dspSetExecutionStream(saved.previousDspStream);
  if (errorCode != 0) {
    auto* callerErrors = LaunchContext::defaultContext()->errorReference();
    callerErrors->setErrorCode(errorCode);
    callerErrors->setErrorMessage(errorMessage);
  }
}

// ── Multi-device primitives ──────────────────────────────────────────────────
// Migration, cleanup and output delivery live in
// graph/impl/NativeDynamicShapePlan_multidevice.cpp, shared with CUDA. Vulkan
// orders every cross-device read through DataBuffer write events, so producer
// completion and retirement need no host barrier here.

namespace {
// Stream on `device` for ordering work against a write recorded there: the
// given stream when it already lives on that device, else the device's own.
VulkanExecutionStream* streamOnDevice(void* stream, int device) {
  auto* resolved = stream != nullptr ? VulkanExecutionStream::fromOpaque(stream, false) : nullptr;
  if (resolved != nullptr && resolved->deviceId() == device) return resolved;
  return VulkanExecutionStream::currentOrDefault(device);
}

int writeDeviceOf(const DataBuffer* buffer) {
  VulkanAllocRecord record;
  void* special = buffer != nullptr ? const_cast<DataBuffer*>(buffer)->special() : nullptr;
  if (special != nullptr && VulkanMemoryPool::getInstance().queryRecord(special, record))
    return record.deviceId;
  return buffer != nullptr ? buffer->deviceId() : -1;
}

}  // namespace

NativeDynamicShapePlan::DspResidency NativeDynamicShapePlan::platformResidency(const void* pointer) {
  DspResidency residency;
  VulkanAllocRecord record;
  if (pointer == nullptr ||
      !VulkanMemoryPool::getInstance().queryRecord(const_cast<void*>(pointer), record)) {
    return residency;
  }
  residency.kind = record.hostAllocation ? DspResidency::Kind::HOST : DspResidency::Kind::DEVICE;
  residency.device = record.deviceId;
  return residency;
}

NativeDynamicShapePlan::DspProducerStreams NativeDynamicShapePlan::platformPrimaryProducers() const {
  DspProducerStreams producers;
  const auto& segBinding = tlVulkanPreReplay().segmentDeviceBinding;
  if (segBinding.active) {
    producers.device = segBinding.previousDevice;
    producers.execution = segBinding.previousDspStream;
  } else {
    producers.device = dspGetCurrentDevice();
    producers.execution = dspGetExecutionStream();
  }
  return producers;
}

std::string NativeDynamicShapePlan::platformOrderSourceProducers(
    int /*sourceDevice*/, const DspProducerStreams& /*primary*/) {
  // Producers record their DataBuffer write events; every cross-device copy
  // waits on them on the source device, so no extra ordering is needed.
  return {};
}

void NativeDynamicShapePlan::platformPublishProducerWrites(
    DataBuffer* /*buffer*/, int /*sourceDevice*/, const DspProducerStreams& /*primary*/) {
  // The producer's write event is already recorded; DataBuffer::memcpy waits on it.
}

void NativeDynamicShapePlan::platformOrderTargetReaders(const DataBuffer* buffer) {
  buffer->waitForSpecialWriteEvent(streamOnDevice(dspGetExecutionStream(), writeDeviceOf(buffer)));
}

void NativeDynamicShapePlan::platformOrderStreamAfterWrite(const DataBuffer* written,
                                                           const DataBuffer* /*read*/, void* stream) {
  const int writeDevice = writeDeviceOf(written);
  auto* resolved = stream != nullptr ? VulkanExecutionStream::fromOpaque(stream, false) : nullptr;
  if (resolved != nullptr && resolved->deviceId() == writeDevice) {
    written->waitForSpecialWriteEvent(resolved);
    return;
  }
  // Cross-device transport itself enqueues the source-side WAR dependency.
  // Staged reads execute on the source's own queue; peer reads publish a GPU
  // semaphore wait there. Do not duplicate that dependency at every plan copy.
}

void* NativeDynamicShapePlan::platformTransferStream() {
  // Vulkan contexts resolve their stream per bound device.
  return nullptr;
}

NDArray* NativeDynamicShapePlan::platformMaterializeDense(NDArray* array, char order) {
  // NDArray::dup() copies through the SOURCE array's LaunchContext, which for a
  // view slot is the device the view op was placed on, not the device holding
  // the storage. Gather through the current (storage) device's context.
  if (array->isEmpty() || array->isS()) return array->dup(order);
  LaunchContext* context = LaunchContext::defaultContext();
  std::vector<LongType> shape(array->shapeOf(), array->shapeOf() + array->rankOf());
  auto* copy = new NDArray(order, shape, array->dataType(), context);
  try {
    NDArray::prepareSpecialUse({copy}, {array});
    NativeOpExecutioner::execTransformAny(
        context, transform::Assign, LegacyTensorArg::fromArray(array),
        LegacyTensorArg::fromArray(copy), nullptr, false);
    NDArray::registerSpecialUse({copy}, {array});
  } catch (...) {
    delete copy;
    throw;
  }
  return copy;
}

std::string NativeDynamicShapePlan::platformCopyAcrossDevices(const DspCrossDeviceCopy& copy) {
  try {
    auto* destination = copy.destination->dataBuffer();
    auto* source = copy.source->dataBuffer();
    // Direct when the destination device reads the source in place, else
    // through bounded host staging; records the destination write event.
    destination->copyBufferFrom(*source, copy.bytes, 0, 0);
    // The transport orders both producer readiness and source reuse on the
    // queues, including peers and non-peers; no host completion barrier here.
    platformOrderTargetReaders(destination);
  } catch (const std::exception& error) {
    return error.what();
  }
  return {};
}

std::string NativeDynamicShapePlan::platformRetireAfterStream(const DataBuffer* /*buffer*/,
                                                              void* /*stream*/) {
  // DataBuffer::deleteSpecial retires its allocation stream-ordered on the
  // device's canonical queue, which also carries the segment's reads.
  return {};
}

namespace {
void refreshPreReplayTlsCache(
    VulkanPreReplayTls& tls,
    const NativeDynamicShapePlan* plan,
    const NativeSlot* slots,
    int numSlots,
    int numExt,
    int device,
    const std::vector<int>& cachedVarIndices,
    bool planFrozen,
    uint64_t curResetEpoch,
    const std::vector<bool>* precomputedReadHere,
    const std::function<bool(int)>& isWrittenInPlace) {
  if (tls.plan == plan && tls.slots == slots && tls.numSlots == numSlots &&
      tls.numExt == numExt && tls.device == device &&
      tls.varCount == cachedVarIndices.size() &&
      tls.frozen == planFrozen && tls.resetEpoch == curResetEpoch &&
      ((precomputedReadHere != nullptr && static_cast<int>(precomputedReadHere->size()) >= numExt) ||
       tls.ownedReadHere != nullptr)) {
    return;
  }
  tls.plan = plan;
  tls.slots = slots;
  tls.numSlots = numSlots;
  tls.numExt = numExt;
  tls.device = device;
  tls.varCount = cachedVarIndices.size();
  tls.frozen = planFrozen;
  tls.resetEpoch = curResetEpoch;
  tls.mirrors.clear();
  tls.verifiedStaging.clear();
  tls.verifiedPrevMapSize = 0;
  tls.dmEpoch = 0;
  tls.dmEntries.clear();
  if (precomputedReadHere != nullptr && static_cast<int>(precomputedReadHere->size()) >= numExt) {
    tls.ownedReadHere.reset();
  } else {
    tls.ownedReadHere = cachedExternalsReadOnDevice(plan, slots, numSlots, numExt, device);
  }
  const std::vector<bool>& readHere =
      (precomputedReadHere != nullptr && static_cast<int>(precomputedReadHere->size()) >= numExt)
          ? *precomputedReadHere
          : *tls.ownedReadHere;
  tls.readHereVarIndices.clear();
  tls.readHereVarIndices.reserve(cachedVarIndices.size());
  tls.stageableIndices.clear();
  tls.stageableIndices.reserve(cachedVarIndices.size());
  for (int index : cachedVarIndices) {
    if (index < 0 || index >= numExt) continue;
    if (!readHere[static_cast<size_t>(index)]) continue;
    tls.readHereVarIndices.push_back(index);
    if (planFrozen && isWrittenInPlace(index)) continue;
    tls.stageableIndices.push_back(index);
  }
}
}  // namespace

DspStagingSyncResult NativeDynamicShapePlan::ensureAndSyncStagingBuffers(
    NDArray** externalArrays, int numExt, void* stream) {
  if (externalArrays == nullptr || numExt <= 0 ||
      externalInputIsVariable_.empty()) {
    return {externalArrays, DspStagingSyncStatus::NOT_REQUIRED, 0, false};
  }

  auto fail = [&](DspStagingSyncStatus status) -> DspStagingSyncResult {
    stagingMaintainedThisExec_ = false;
    tlVulkanPreReplay().effectiveExtPlan = nullptr;
    return {nullptr, status, 0, false};
  };
  VulkanPreReplayTls& tlsStaging = tlVulkanPreReplay();
  auto* executionStream =
      (tlsStaging.preResolvedStream != nullptr &&
       static_cast<void*>(tlsStaging.preResolvedStream) == stream)
          ? tlsStaging.preResolvedStream
          : resolveExecutionStream(stream);
  if (executionStream == nullptr) return fail(DspStagingSyncStatus::SYNCHRONIZATION_FAILED);

  const int device = (tlsStaging.preResolvedDevice >= 0)
                         ? tlsStaging.preResolvedDevice
                         : VulkanDeviceManager::currentDeviceId();
  NDArray** stagingTable = nullptr;
  try {
    stagingTable = stagingTableFor(device, std::max(numExt, numExternalInputs_),
                                   placeholderStagingBuffers_, deviceStagingBuffers_);
    if (effectiveExternals_ == nullptr) effectiveExternals_ = new NDArray*[numExt]();
  } catch (const std::bad_alloc&) {
    safeSetErrorContext(1, "Vulkan input staging: failed to allocate staging array tables");
    return fail(DspStagingSyncStatus::ALLOCATION_FAILED);
  }
  if (activeStagingDevice_ != device) {
    // Address checks are per device; CUDA clears them on the same transition.
    prevStagingAddresses_.clear();
    {
      std::lock_guard<std::mutex> lk(frozenDeviceScanMutex());
      stagingHostMirrorMap().erase(this);
    }
    g_stagingMirrorResetEpoch.fetch_add(1, std::memory_order_acq_rel);
    tlsStaging.effectiveExtPlan = nullptr;
    activeStagingDevice_ = device;
  }
  activeStagingBuffers_ = stagingTable;
  const uint64_t curResetEpoch = g_stagingMirrorResetEpoch.load(std::memory_order_acquire);
  const bool planFrozen = planLifecycle_.isInFrozenOrReplayState();
  const bool skipEffectiveMemcpy =
      (externalArrays == effectiveExternals_) ||
      (tlsStaging.preReplaySurfaceToken != 0 && planLifecycle_.isReplaying() &&
       tlsStaging.effectiveExtPlan == this && tlsStaging.effectiveExtSlots == slots_ &&
       tlsStaging.effectiveExtPtr == effectiveExternals_ &&
       tlsStaging.effectiveExtRawPtr == externalArrays &&
       tlsStaging.effectiveExtNum == numExt && tlsStaging.effectiveExtDevice == device &&
       tlsStaging.effectiveExtToken == tlsStaging.preReplaySurfaceToken &&
       tlsStaging.effectiveExtResetEpoch == curResetEpoch);
  if (!skipEffectiveMemcpy) {
    std::memcpy(effectiveExternals_, externalArrays,
                sizeof(NDArray*) * static_cast<size_t>(numExt));
    if (tlsStaging.preReplaySurfaceToken != 0 && planLifecycle_.isReplaying()) {
      tlsStaging.effectiveExtPlan = this;
      tlsStaging.effectiveExtSlots = slots_;
      tlsStaging.effectiveExtPtr = effectiveExternals_;
      tlsStaging.effectiveExtRawPtr = externalArrays;
      tlsStaging.effectiveExtNum = numExt;
      tlsStaging.effectiveExtDevice = device;
      tlsStaging.effectiveExtToken = tlsStaging.preReplaySurfaceToken;
      tlsStaging.effectiveExtResetEpoch = curResetEpoch;
    } else {
      tlsStaging.effectiveExtPlan = nullptr;
    }
  }

  // The staging copy refreshes only the device side, and syncToPrimary skips
  // D2H while replay is active, so a host reader of the replica (an op that
  // reads an input value on the host between replayed segments) would see a
  // stale host copy. When the caller's host copy is current, the replica's host
  // side is made current from it: the same storage bytes, then readPrimary(),
  // which keeps the equally-current device copy valid. Independent of dtype,
  // size and layout -- same as CUDA's refreshHostVisibleControl.
  auto refreshHostVisibleControl = [](NDArray* staging, NDArray* source) {
    if (staging == nullptr || source == nullptr || source->isEmpty()) return;
    auto* srcData = source->dataBuffer();
    auto* dstData = staging->dataBuffer();
    if (srcData == nullptr || dstData == nullptr || !srcData->isPrimaryActual()) return;
    void* srcPrimary = srcData->primary();
    if (srcPrimary == nullptr) return;
    dstData->allocatePrimary();
    void* dstPrimary = dstData->primary();
    if (dstPrimary == nullptr) return;
    const size_t bytes = static_cast<size_t>(srcData->getLenInBytes());
    std::memcpy(dstPrimary, srcPrimary, bytes);
    dstData->readPrimary();
    DSP_DIAG(STREAM_SYNC,
             "STAGING_CONTROL_HOST[%lld]: refreshed %zu host bytes dtype=%d",
             (long long)source->lengthOf(), bytes, static_cast<int>(source->dataType()));
  };

  if (cachedVariableExtIndices_.empty()) {
    for (int i = 0; i < numExt &&
                    i < static_cast<int>(externalInputIsVariable_.size()); ++i) {
      if (externalInputIsVariable_[i]) cachedVariableExtIndices_.push_back(i);
    }
  }

  refreshPreReplayTlsCache(
      tlsStaging, this, slots_, numSlots_, numExt, device,
      cachedVariableExtIndices_, planFrozen, curResetEpoch,
      tlsStaging.precomputedReadHere,
      [this](int idx) { return isExternalInputWrittenInPlace(idx); });
  LocalMirrorList& localMirrors = tlsStaging.mirrors;
  bool hasLocalMirrors = !localMirrors.empty();
  bool localMirrorsDirty = false;
  (void)localMirrorsDirty;

  extern uint64_t dspDeviceManagedExternalEpoch() noexcept;
  const uint64_t curDmEpoch = dspDeviceManagedExternalEpoch();
  const size_t curDmAddrCount = deviceManagedExternalInputAddrs_.size();
  const size_t curDmKvCount = kvScatterConfigured_ ? kvScatterEntries_.size() : 0;
  const bool dmFastCacheEligible = (curDmKvCount == 0);
  if (tlsStaging.dmEpoch != curDmEpoch || tlsStaging.dmAddrCount != curDmAddrCount ||
      tlsStaging.dmKvConfigured != kvScatterConfigured_ || tlsStaging.dmKvCount != curDmKvCount ||
      tlsStaging.dmEntries.size() != tlsStaging.stageableIndices.size()) {
    tlsStaging.dmEpoch = curDmEpoch;
    tlsStaging.dmAddrCount = curDmAddrCount;
    tlsStaging.dmKvConfigured = kvScatterConfigured_;
    tlsStaging.dmKvCount = curDmKvCount;
    tlsStaging.dmEntries.assign(tlsStaging.stageableIndices.size(), StageableDmEntry{});
  }

  const size_t numStageable = tlsStaging.stageableIndices.size();
  for (size_t si = 0; si < numStageable; ++si) {
    const int index = tlsStaging.stageableIndices[si];
    NDArray* source = externalArrays[index];
    // Written-in-place state (KV/GDN caches) is never staged; keep effectiveExternals_
    // aligned with externalArrays[index] even when steady-state full-table memcpy is skipped.
    if (!planFrozen && isExternalInputWrittenInPlace(index)) {
      effectiveExternals_[index] = source;
      continue;
    }
    if (source == nullptr) {
      effectiveExternals_[index] = nullptr;
      continue;
    }
    // Device-managed state (KV/conv caches written in place) is never staged;
    // check inline TLS cache before cross-TU isDeviceManagedExternalInput() call
    // (~42 KV/GDN caches hit in O(1) with 0 cross-TU calls and 0 TLS lookups/token).
    DataBuffer* const srcDbForDm = source->dataBuffer();
    void* const srcSpForDm = srcDbForDm != nullptr ? srcDbForDm->special() : nullptr;
    const ConstantShapeBuffer* const srcSbufForDm = source->shapeInfoConstBuffer();
    const LongType srcOffForDm = source->offset();
    bool isDeviceManaged = false;
    if (dmFastCacheEligible && srcSpForDm != nullptr && srcSbufForDm != nullptr) {
      auto& dm = tlsStaging.dmEntries[si];
      if (dm.state != 0 && dm.arr == source && dm.db == srcDbForDm &&
          dm.special == srcSpForDm && dm.offset == srcOffForDm &&
          dm.shapeBuf == srcSbufForDm) {
        isDeviceManaged = (dm.state == 2);
      } else {
        isDeviceManaged = isDeviceManagedExternalInput(index, source);
        dm = {source, srcDbForDm, srcSpForDm, srcOffForDm, srcSbufForDm,
              static_cast<uint8_t>(isDeviceManaged ? 2 : 1)};
      }
    } else {
      isDeviceManaged = isDeviceManagedExternalInput(index, source);
    }
    if (isDeviceManaged) {
      effectiveExternals_[index] = source;
      continue;
    }
    if (srcDbForDm == nullptr) {
      effectiveExternals_[index] = source;
      continue;
    }

    NDArray*& staging = stagingTable[index];
    // A migrated writable variable's replica already is this entry
    // (migrateWritableExternalVariable) and was refreshed by migration.
    if (source == staging) {
      effectiveExternals_[index] = staging;
      continue;
    }
    // Every existing staging replica was allocated from a non-empty source; when
    // source shares the same canonical ConstantShapeBuffer pointer, it is guaranteed
    // non-empty without calling source->isEmpty() -> shapeInfo() -> primary().
    const ConstantShapeBuffer* stgShapeBuf =
        staging != nullptr ? staging->shapeInfoConstBuffer() : nullptr;
    if ((stgShapeBuf == nullptr || stgShapeBuf != srcSbufForDm) &&
        source->isEmpty()) {
      effectiveExternals_[index] = source;
      continue;
    }
    if (staging == nullptr) {
      // The full-storage replica (stagingStorageMatches): the source's whole
      // DataBuffer with its descriptor and offset, so a view -- offset or
      // strided, e.g. a KV-cache slice -- keeps its exact addressing over the
      // replica and is staged by the same storage copy as a dense input.
      try {
        auto* storage = new DataBuffer(srcDbForDm->getLenInBytes(), source->dataType(),
                                       nullptr, false);
        try {
          // Built with the source's real descriptor and offset (the constructor checks that
          // span, not a dense stand-in's); the replica owns the storage.
          staging = new NDArray(storage, source->shapeInfo(), LaunchContext::defaultContext(),
                                srcOffForDm, /*ownsBuffer=*/true);
          stgShapeBuf = staging->shapeInfoConstBuffer();
        } catch (...) {
          if (staging != nullptr) delete staging;
          else delete storage;
          staging = nullptr;
          throw;
        }
      } catch (const std::bad_alloc&) {
        safeSetErrorContext(1, "Vulkan input staging: failed to allocate staging buffer");
        return fail(DspStagingSyncStatus::ALLOCATION_FAILED);
      }
    }
    DataBuffer* stgDb = staging->dataBuffer();
    const bool fastStorageMatches =
        stgDb != nullptr && stgShapeBuf != nullptr && stgShapeBuf == srcSbufForDm &&
        stgDb->isValid() && srcDbForDm->isValid() &&
        stgDb->getLenInBytes() == srcDbForDm->getLenInBytes() &&
        staging->offset() == srcOffForDm;
    if (!fastStorageMatches && !stagingStorageMatches(staging, source)) {
      // The replica keeps the storage contract compiled and recorded arguments
      // bind; a source over different storage (an advancing offset, a dense dup
      // of a row view) is staged into it by logical elements, ordered on this
      // plan's stream -- CUDA's same restage.
      if (hasLocalMirrors && localMirrors.erase(index)) {
        localMirrorsDirty = true;
      }
      const bool directWrite = index < static_cast<int>(deviceWritePending_.size()) &&
                               deviceWritePending_[index];
      const char* reason = nullptr;
      if (directWrite) {
        reason = "staging_storage_contract_changed_jni_write";
      } else {
        VulkanExecutionStreamGuard restageGuard(executionStream);
        reason = restageExternalLogically(index, staging, source, device);
      }
      if (reason != nullptr) {
        safeSetErrorContext(1, (std::string("Vulkan input staging: the input's storage contract changed "
                                            "(byte length, dtype, offset, order, shape or strides): ") +
                                reason).c_str());
        return fail(DspStagingSyncStatus::TRANSFER_FAILED);
      }
      effectiveExternals_[index] = staging;
      continue;
    }

    const bool directWrite =
        index < static_cast<int>(deviceWritePending_.size()) &&
        deviceWritePending_[index];
    bool deltaHandled = false;
    bool didDirectHostUpload = false;
    if (directWrite) {
      deviceWritePending_[index] = false;
      if (hasLocalMirrors && localMirrors.erase(index)) {
        localMirrorsDirty = true;
      }
    } else {
      // Vulkan special pointers are allocation identities: copy the whole
      // backing storage, buffer start to buffer start. When the source is
      // host-current on this device and not yet device-actual, upload directly
      // from host primary into the staging device buffer in one H2D transfer
      // instead of H2D to source->special() followed by D2D to staging.
      auto* srcDb = srcDbForDm;
      const size_t bytes = static_cast<size_t>(srcDb->getLenInBytes());
      if (bytes > 0) {
        const bool directHostToStaging =
            srcDb->deviceId() == device && srcDb->isPrimaryActual() &&
            srcDb->primary() != nullptr &&
            stgDb != nullptr && stgDb->special() != nullptr &&
            (!srcDb->isSpecialActual() || (bytes <= 65536 && (bytes & 3) == 0));
        if (directHostToStaging && bytes <= 65536 && (bytes & 3) == 0 &&
            stgDb->isPrimaryActual() && stgDb->primary() != nullptr &&
            stgDb->isSpecialActual()) {
          bool mirrorValid = false;
          if (hasLocalMirrors) {
            const StagingHostMirrorEntry* foundMirror = localMirrors.find(index);
            if (foundMirror != nullptr) {
              const StagingHostMirrorEntry& m = *foundMirror;
              mirrorValid = (m.deviceId == device && m.stagingArr == staging &&
                             m.stagingDb == stgDb && m.stagingSpecial == stgDb->special() &&
                             m.writeTick == stgDb->lastWriteTick() && m.bytes == bytes);
            }
          }
          if (mirrorValid) {
            const auto* srcW = static_cast<const uint32_t*>(srcDb->primary());
            auto* dstW = static_cast<uint32_t*>(stgDb->primary());
            if (std::memcmp(srcW, dstW, bytes) == 0) {
              // Exact byte match with both staging host mirror and staging device buffer
              // (uses ARM64 NEON / x86 AVX2 SIMD libc memcmp fast path).
              deltaHandled = true;
            } else {
              const size_t nWords = bytes >> 2;
              size_t firstDiff = 0;
              while (firstDiff < nWords && srcW[firstDiff] == dstW[firstDiff]) {
                ++firstDiff;
              }
              size_t lastDiff = firstDiff;
              for (size_t wi = nWords; wi-- > firstDiff + 1;) {
                if (srcW[wi] != dstW[wi]) {
                  lastDiff = wi;
                  break;
                }
              }
              const VkDeviceSize byteOff = static_cast<VkDeviceSize>(firstDiff) << 2;
              const size_t diffBytes = (lastDiff - firstDiff + 1) << 2;
              if (!executionStream->enqueueCopy(stgDb->special(), srcDb->primary(),
                                                diffBytes, 1, byteOff, byteOff)) {
                return fail(DspStagingSyncStatus::TRANSFER_FAILED);
              }
              std::memcpy(static_cast<uint8_t*>(stgDb->primary()) + byteOff,
                          static_cast<const uint8_t*>(srcDb->primary()) + byteOff,
                          diffBytes);
              stgDb->writeSpecial();
              stgDb->readPrimary();
              localMirrors.upsert(
                  {index, device, staging, stgDb, stgDb->special(), stgDb->lastWriteTick(), bytes});
              hasLocalMirrors = true;
              localMirrorsDirty = true;
              deltaHandled = true;
            }
          }
        }
        if (!deltaHandled) {
          didDirectHostUpload = directHostToStaging;
          const bool copied = directHostToStaging
              ? executionStream->enqueueCopy(stgDb->special(),
                                             srcDb->primary(), bytes, 1)
              : executionStream->enqueueCopy(stgDb->special(),
                                             srcDb->special(), bytes, 3);
          if (!copied) {
            return fail(DspStagingSyncStatus::TRANSFER_FAILED);
          }
        }
      }
    }
    if (!deltaHandled) {
      auto* stgDb = staging->dataBuffer();
      stgDb->writeSpecial();
      if (!directWrite) refreshHostVisibleControl(staging, source);
      if (didDirectHostUpload && !directWrite && stgDb != nullptr &&
          stgDb->isPrimaryActual() && stgDb->primary() != nullptr &&
          stgDb->isSpecialActual() && stgDb->special() != nullptr) {
        const size_t bytes = static_cast<size_t>(source->dataBuffer()->getLenInBytes());
        if (bytes > 0 && bytes <= 65536 && (bytes & 3) == 0) {
          localMirrors.upsert(
              {index, device, staging, stgDb, stgDb->special(), stgDb->lastWriteTick(), bytes});
          hasLocalMirrors = true;
          localMirrorsDirty = true;
        }
      } else {
        if (hasLocalMirrors && localMirrors.erase(index)) {
          localMirrorsDirty = true;
        }
      }
    }
    effectiveExternals_[index] = staging;
  }

  stagingMaintainedThisExec_ = true;
  return {effectiveExternals_, DspStagingSyncStatus::SUCCESS, 0, true};
}

DspStagingSyncResult NativeDynamicShapePlan::performPreReplaySync(
    NDArray** externalArrays, int numExt, void* stream, const char* diagTag) {
  if (numExt <= 0) return {externalArrays, DspStagingSyncStatus::NOT_REQUIRED, 0, false};
  if (externalArrays == nullptr) {
    return {nullptr, DspStagingSyncStatus::SYNCHRONIZATION_FAILED, 0, false};
  }

  auto* executionStream = resolveExecutionStream(stream);
  if (executionStream == nullptr) {
    return {nullptr, DspStagingSyncStatus::SYNCHRONIZATION_FAILED, 0, false};
  }
  VulkanExecutionStreamGuard guard(executionStream);

  const int currentDevice = VulkanDeviceManager::currentDeviceId();
  VulkanPreReplayTls& tls = tlVulkanPreReplay();

  // Intra-execute() fast path: dispatchSegment() calls performPreReplaySync()
  // before every segment (e.g. ~284 times per Piper sentence). Once Segment 0
  // of this execute() has staged the variable inputs for `currentDevice` and
  // `executionStream` (stagingMaintainedThisExec_ is reset to false at the top
  // of every execute()), reuse `effectiveExternals_` in O(numVarInputs) without
  // re-scanning all external weights or enqueueing 850+ redundant
  // VkCommandBuffer copy + global transfer barrier submissions per sentence
  // whenever the caller's external table and every variable input's
  // content/staging lineage are unchanged. Applies in both SHAPES_FROZEN (plans
  // with dynamic segment boundaries like Piper) and REPLAYING.
  if (g_anyExecStagingStampSet.load(std::memory_order_relaxed) &&
      stagingMaintainedThisExec_ &&
      effectiveExternals_ != nullptr &&
      activeStagingBuffers_ != nullptr &&
      activeStagingDevice_ == currentDevice &&
      !cachedVariableExtIndices_.empty()) {
    const auto& stamp = tls.execStamp;
    const bool extTableMatch =
        (externalArrays == stamp.rawExternals) || (externalArrays == effectiveExternals_);
    if (stamp.plan == this && stamp.executeCount == executeCount_ &&
        stamp.deviceId == currentDevice && stamp.stream == executionStream &&
        stamp.numExt == numExt &&
        extTableMatch && stamp.vars.size() == cachedVariableExtIndices_.size()) {
      bool allUnchanged = true;
      for (const auto& v : stamp.vars) {
        const int idx = v.index;
        if (idx < 0 || idx >= numExt ||
            (idx < static_cast<int>(deviceWritePending_.size()) && deviceWritePending_[idx])) {
          allUnchanged = false;
          break;
        }
        if (externalArrays != effectiveExternals_) {
          NDArray* raw = externalArrays[idx];
          if (raw != v.rawArr) {
            allUnchanged = false;
            break;
          }
          if (raw != nullptr) {
            DataBuffer* db = raw->dataBuffer();
            if (db != v.rawDb ||
                (db != nullptr &&
                 (db->isClosed() || db->special() != v.rawSpecial ||
                  db->contentGeneration() != v.rawContentGen ||
                  db->lastWriteTick() != v.rawWriteTick ||
                  db->isPrimaryActual() != v.rawPrimaryActual ||
                  db->isSpecialActual() != v.rawSpecialActual))) {
              allUnchanged = false;
              break;
            }
          }
        }
        if (v.stagingArr != nullptr) {
          NDArray* curStg = activeStagingBuffers_[idx];
          if (curStg != v.stagingArr) {
            allUnchanged = false;
            break;
          }
          DataBuffer* stgDb = curStg->dataBuffer();
          if (stgDb == nullptr || stgDb != v.stagingDb || stgDb->isClosed() ||
              stgDb->special() != v.stagingSpecial ||
              stgDb->lastWriteTick() != v.stagingWriteTick) {
            allUnchanged = false;
            break;
          }
        }
      }
      if (allUnchanged) {
        return {effectiveExternals_, DspStagingSyncStatus::SUCCESS, 0, true};
      }
    }
  }

  // Prepare only what this device reads AND already owns: calling
  // NDArray::prepareSpecialUse on an input resident on another physical device
  // invokes syncToDevice() -> _buffer->migrate(), which throws a LIFECYCLE
  // VIOLATION on frozen cross-device buffers (or moves caller ownership).
  // Host-dirty remote buffers are synced H2D on their own owning device without
  // migration; cross-device staging copies them into this device's replicas below.
  const uint64_t curResetEpoch = g_stagingMirrorResetEpoch.load(std::memory_order_acquire);
  const bool planFrozen = planLifecycle_.isInFrozenOrReplayState();
  refreshPreReplayTlsCache(
      tls, this, slots_, numSlots_, numExt, currentDevice,
      cachedVariableExtIndices_, planFrozen, curResetEpoch,
      tls.precomputedReadHere,
      [this](int idx) { return isExternalInputWrittenInPlace(idx); });
  const std::vector<bool>& readHere =
      (tls.precomputedReadHere != nullptr && static_cast<int>(tls.precomputedReadHere->size()) >= numExt)
          ? *tls.precomputedReadHere
          : *tls.ownedReadHere;
  NDArray** existingStagingTable = nullptr;
  size_t existingStagingCap = 0;
  if (currentDevice == 0) {
    if (placeholderStagingBuffers_ != nullptr) {
      existingStagingTable = placeholderStagingBuffers_;
      existingStagingCap = static_cast<size_t>(std::max(numExt, numExternalInputs_));
    }
  } else {
    auto it = deviceStagingBuffers_.find(currentDevice);
    if (it != deviceStagingBuffers_.end()) {
      existingStagingTable = it->second.data();
      existingStagingCap = it->second.size();
    }
  }
  std::vector<NDArray*> reads;
  const bool useVarFilter =
      (getPlanPhase() == PlanPhase::REPLAYING && !cachedVariableExtIndices_.empty());
  auto visitExternal = [&](int i, bool knownReadHere) {
    if (i < 0 || i >= numExt || (!knownReadHere && !readHere[static_cast<size_t>(i)]) ||
        externalArrays[i] == nullptr) {
      return;
    }
    auto* db = externalArrays[i]->dataBuffer();
    if (db != nullptr && db->deviceId() == currentDevice &&
        db->isSpecialActual() && db->special() != nullptr) {
      // On Vulkan, DataBuffer::readSpecial() only advances _readSpecial = ++_counter.
      // When isSpecialActual() is already true, _writeSpecial > _writePrimary or
      // _readSpecial > _writePrimary already holds, so advancing _readSpecial is a no-op.
      return;
    }
    if (externalArrays[i]->isEmpty()) {
      return;
    }
    if (db != nullptr && db->deviceId() != currentDevice) {
      if (db->isPrimaryActual() && !db->isSpecialActual()) {
        db->syncToSpecial(false);
      }
      return;
    }
    // If this variable input is host-dirty on this device and already has a
    // matching staging replica, ensureAndSyncStagingBuffers will upload directly
    // from source->primary() to staging->special() in one H2D copy.
    if (db != nullptr && db->isPrimaryActual() && !db->isSpecialActual() &&
        db->primary() != nullptr &&
        i < static_cast<int>(externalInputIsVariable_.size()) &&
        externalInputIsVariable_[static_cast<size_t>(i)] &&
        !isExternalInputWrittenInPlace(i) &&
        !isDeviceManagedExternalInput(i, externalArrays[i]) &&
        !(i < static_cast<int>(deviceWritePending_.size()) && deviceWritePending_[i]) &&
        existingStagingTable != nullptr && static_cast<size_t>(i) < existingStagingCap) {
      NDArray* stg = existingStagingTable[i];
      if (stg != nullptr && stg != externalArrays[i] &&
          stagingStorageMatches(stg, externalArrays[i]) &&
          stg->dataBuffer()->special() != nullptr) {
        return;
      }
    }
    reads.push_back(externalArrays[i]);
  };
  if (useVarFilter) {
    for (int i : tls.readHereVarIndices) visitExternal(i, true);
  } else {
    for (int i = 0; i < numExt; ++i) visitExternal(i, false);
  }
  if (!reads.empty()) {
    NDArray::prepareSpecialUse({}, reads);
    NDArray::registerSpecialUse({}, reads);
  }

  DspStagingSyncResult stagingResult;
  {
    ScopedPreResolvedExecContext preResolved(tls, executionStream, currentDevice);
    stagingResult = ensureAndSyncStagingBuffers(externalArrays, numExt, executionStream);
  }
  if (!stagingResult.ok() || (numExt > 0 && stagingResult.effectiveExternals == nullptr)) {
    DSP_DIAG(EXECUTE, "%s: Vulkan pre-replay staging failed", diagTag);
    return stagingResult;
  }
  NDArray** effective = stagingResult.effectiveExternals;
  (void)effective;
  // O(stageableIndices) zero-hash staging address verification backed by
  // prevStagingAddresses_ on first insert or map-size change.
  {
    NDArray** stagingTable = activeStagingBuffers_ != nullptr
        ? activeStagingBuffers_ : placeholderStagingBuffers_;
    if (stagingTable != nullptr) {
      if (tls.verifiedPrevMapSize != prevStagingAddresses_.size()) {
        tls.verifiedStaging.clear();
        tls.verifiedPrevMapSize = prevStagingAddresses_.size();
      }
      const auto& indicesToCheck = planFrozen ? tls.stageableIndices : cachedVariableExtIndices_;
      for (int index : indicesToCheck) {
        if (index < 0 || index >= numExt || stagingTable[index] == nullptr) continue;
        void* address = stagingTable[index]->dataBuffer() != nullptr
                            ? stagingTable[index]->dataBuffer()->special()
                            : nullptr;
        const VerifiedStagingAddrEntry* cached = tls.verifiedStaging.find(index);
        if (cached != nullptr) {
          if (cached->address != address) {
            DSP_DIAG(VERIFY,
                     "%s: Vulkan staging address changed for external input %d",
                     diagTag, index);
            THROW_EXCEPTION("Vulkan replay staging address changed after capture");
          }
          continue;
        }
        auto [it, inserted] = prevStagingAddresses_.emplace(index, address);
        if (!inserted && it->second != address) {
          DSP_DIAG(VERIFY,
                   "%s: Vulkan staging address changed for external input %d",
                   diagTag, index);
          THROW_EXCEPTION("Vulkan replay staging address changed after capture");
        }
        tls.verifiedStaging.insertUnique(index, address);
        tls.verifiedPrevMapSize = prevStagingAddresses_.size();
      }
    }
  }
  // platformTryFrozenFastPath calls performPreReplaySync() once per executeCount_;
  // skip building the ~50-var intra-execute staging stamp (~300 @plt calls/token)
  // when invoked from the single-shot frozen fast path.
  const bool skipIntraExecStamp =
      diagTag != nullptr && diagTag[0] == 'v' && std::strcmp(diagTag, "vulkan_frozen_fast_path") == 0;
  if (skipIntraExecStamp) {
    if (g_anyExecStagingStampSet.load(std::memory_order_relaxed)) {
      tls.execStamp.plan = nullptr;
    }
  } else if (stagingMaintainedThisExec_ &&
      effectiveExternals_ != nullptr &&
      activeStagingBuffers_ != nullptr &&
      activeStagingDevice_ == currentDevice &&
      !cachedVariableExtIndices_.empty()) {
    g_anyExecStagingStampSet.store(true, std::memory_order_relaxed);
    auto& stamp = tls.execStamp;
    stamp.plan = this;
    stamp.executeCount = executeCount_;
    stamp.deviceId = currentDevice;
    stamp.stream = executionStream;
    stamp.rawExternals = externalArrays;
    stamp.numExt = numExt;
    stamp.vars.clear();
    stamp.vars.reserve(cachedVariableExtIndices_.size());
    for (int idx : cachedVariableExtIndices_) {
      VulkanExecStagingVarStamp v;
      v.index = idx;
      if (idx >= 0 && idx < numExt) {
        v.rawArr = externalArrays[idx];
        if (v.rawArr != nullptr) {
          v.rawDb = v.rawArr->dataBuffer();
          if (v.rawDb != nullptr && !v.rawDb->isClosed()) {
            v.rawSpecial = v.rawDb->special();
            v.rawContentGen = v.rawDb->contentGeneration();
            v.rawWriteTick = v.rawDb->lastWriteTick();
            v.rawPrimaryActual = v.rawDb->isPrimaryActual();
            v.rawSpecialActual = v.rawDb->isSpecialActual();
          }
        }
        NDArray* stg = activeStagingBuffers_[idx];
        if (stg != nullptr && effectiveExternals_[idx] == stg) {
          v.stagingArr = stg;
          v.stagingDb = stg->dataBuffer();
          if (v.stagingDb != nullptr && !v.stagingDb->isClosed()) {
            v.stagingSpecial = v.stagingDb->special();
            v.stagingWriteTick = v.stagingDb->lastWriteTick();
          }
        }
      }
      stamp.vars.push_back(v);
    }
  }
  return stagingResult;
}

void NativeDynamicShapePlan::verifyStagingNotStale(
    NDArray** /*externalArrays*/, NDArray** /*effectiveArrays*/, int numExt,
    void* /*stream*/, const char* diagTag) {
  NDArray** stagingTable = activeStagingBuffers_ != nullptr
      ? activeStagingBuffers_ : placeholderStagingBuffers_;
  if (stagingTable == nullptr) return;
  for (int index : cachedVariableExtIndices_) {
    if (index < 0 || index >= numExt || stagingTable[index] == nullptr) {
      continue;
    }
    void* address = stagingTable[index]->dataBuffer() != nullptr
                        ? stagingTable[index]->dataBuffer()->special()
                        : nullptr;
    auto [it, inserted] = prevStagingAddresses_.emplace(index, address);
    if (!inserted && it->second != address) {
      DSP_DIAG(VERIFY,
               "%s: Vulkan staging address changed for external input %d",
               diagTag, index);
      THROW_EXCEPTION("Vulkan replay staging address changed after capture");
    }
  }
}

bool NativeDynamicShapePlan::platformShouldUseGraph(
    const GraphSegment& segment) {
  return segment.def.isCapturable &&
         segment.def.selectedBackend == SelectedBackend::GRAPH_BACKEND;
}

// The Vulkan lowering lane is the catalog's VulkanGraphBackend: a capturable
// segment resolves to GRAPH_BACKEND and runs through the shared graph-backend
// lifecycle (warmup -> compile/record -> seal on the backend replay handle ->
// replay), exactly as every other registered lane does.
Status NativeDynamicShapePlan::platformExecuteSegmentWithBackends(
    GraphSegment& segment, NDArray** externalInputs, int numExternalInputs,
    void* stream, bool& usedGraph) {
  usedGraph = false;
  if (segment.def.selectedBackend != SelectedBackend::GRAPH_BACKEND) {
    SegmentLifecycle::markFailed(segment.exec, "vulkan_backend_mismatch",
                                 segment.def.startSlot, segment.def.endSlot);
    return vulkanPlanFailure(
        "Vulkan segment " + std::to_string(segment.def.startSlot) + "-" +
        std::to_string(segment.def.endSlot) +
        " reached graph dispatch with backend=" +
        std::to_string(static_cast<int>(segment.def.selectedBackend)) +
        " [phase=" + segment.exec.displayPhaseName() + "]");
  }
  if (segment.exec.compilationFailed || segment.exec.noFusibleOps) {
    return vulkanPlanFailure(
        "Vulkan graph backend dispatch rejected segment " +
        std::to_string(segment.def.startSlot) + "-" +
        std::to_string(segment.def.endSlot) + ": compilationFailed=" +
        std::to_string(segment.exec.compilationFailed ? 1 : 0) +
        ", noFusibleOps=" + std::to_string(segment.exec.noFusibleOps ? 1 : 0) +
        ", phase=" + segment.exec.displayPhaseName());
  }
  const int replaysBefore = totalGraphReplays_;
  const DspExecutionResult result = executeSegmentWithGraphBackend(
      segment, externalInputs, numExternalInputs, stream);
  if (!result.ok()) {
    DSP_DIAG(BACKEND,
             "NativeDSP::execute: Vulkan GRAPH_BACKEND failed seg[%d-%d]; "
             "post-start failover is forbidden",
             segment.def.startSlot, segment.def.endSlot);
    return result.status;
  }
  usedGraph = segment.resolvedGraphBackend != nullptr || result.invocationSatisfiedByWarmup;
  if (totalGraphReplays_ != replaysBefore) {
    // The segment's recording was submitted this call: count its
    // rebind-by-copy refreshes with the CUDA REBOUND copies
    // (getPlanCaptureStats reboundCopies).
    segment.exec.lastReplayExecCount = executeCount_;
    auto* handle = dynamic_cast<VulkanReplayHandle*>(segment.exec.replayHandle.get());
    if (handle != nullptr && handle->getRecorder() != nullptr) {
      for (const uint64_t reboundBytes : handle->getRecorder()->lastPrepareReboundCopyBytes()) {
        noteReboundCopy(reboundBytes);
      }
    }
  }
  return Status::OK;
}

Status NativeDynamicShapePlan::platformCheckPostSegment(
    GraphSegment& /*segment*/) {
  return dspPeekLastCudaError() == 0 ? Status::OK : Status::KERNEL_FAILURE;
}

Status NativeDynamicShapePlan::postGraphReplayFixup(
    GraphSegment& segment, NDArray** /*externalArrays*/, int /*numExt*/,
    void* /*stream*/, const char* /*diagTag*/) {
  auto* handle =
      dynamic_cast<VulkanReplayHandle*>(segment.exec.replayHandle.get());
  if (handle == nullptr || handle->getRecorder() == nullptr) {
    return vulkanPlanFailure(
        "Vulkan replay fixup has no replay handle or segment recorder for segment " +
        std::to_string(segment.def.startSlot) + "-" +
        std::to_string(segment.def.endSlot));
  }
  handle->getRecorder()->markReplayOutputs();
  return Status::OK;
}

Status NativeDynamicShapePlan::replayMonolithicGraph(
    GraphSegment& segment, NDArray** externalArrays, int numExt, void* stream,
    const char* /*diagTag*/) {
  bool usedGraph = false;
  const Status status = platformExecuteSegmentWithBackends(
      segment, externalArrays, numExt, stream, usedGraph);
  if (status != Status::OK) return status;
  return usedGraph ? Status::OK : Status::KERNEL_FAILURE;
}

// Plan and segment teardown is handle-scoped and never waits on the host, the
// CUDA contract (which retires only its own argument submissions): a replay
// handle destroyed with its last replay still in flight hands its command
// buffer, workspace, host buffers, recorder and pipeline pins to stream-ordered
// release on the stream that replay was submitted to
// (VulkanReplayHandle::retireInFlight), and the slot arrays the plan frees
// afterwards retire stream-ordered through DataBuffer. Work queued later on the
// same device follows in queue order. Nothing here synchronizes a device, so
// unrelated work on it (other plans, plan churn) keeps running; only a host
// read of a result waits, and only for that result. Each entry point holds a
// VulkanTeardownWaitScope, so any host wait that does happen underneath is
// counted as `teardownHostWaits=` in the plan stats (kept at 0 by contract).
void NativeDynamicShapePlan::platformCleanupSegmentForRebuild(
    GraphSegment& segment) {
  invalidateFrozenDeviceScan(this);
  VulkanTeardownWaitScope teardownScope;
  resetSegmentReplay(segment);
  // Release pool-level pins for plan-owned intermediates in this invalidated
  // segment while retaining externally-owned pins until plan teardown (same
  // contract as CUDA platformCleanupSegmentForRebuild).
  if (!graphPinnedAddrs_.empty()) {
    std::vector<GraphPinnedAddr> remaining;
    remaining.reserve(graphPinnedAddrs_.size());
    for (const auto& pa : graphPinnedAddrs_) {
      if (pa.segStartSlot == segment.def.startSlot && !pa.externalOwned) {
        vulkanUnpinGraphBakedAddress(pa.ptr);
      } else {
        remaining.push_back(pa);
      }
    }
    graphPinnedAddrs_ = std::move(remaining);
  }
}

void NativeDynamicShapePlan::platformFreePlanResources() {
  invalidateFrozenDeviceScan(this);
  VulkanTeardownWaitScope teardownScope;
  for (auto& segment : segments_) resetSegmentReplay(segment);
  platformFlushGraphBakedPins(nullptr);
  if (steadyStateExecCtx_ != nullptr) {
    delete static_cast<PlanExecutionContext*>(steadyStateExecCtx_);
    steadyStateExecCtx_ = nullptr;
  }
  if (ownedVulkanStream_ != nullptr) {
    auto* stream = ownedVulkanStream_;
    ownedVulkanStream_ = nullptr;
    // Non-blocking hand-back (cudaStreamDestroy semantics): the stream stays
    // alive until the work queued on it -- including the retirements above --
    // completes, then a later plan on this device reuses it.
    if (!VulkanExecutionStream::retire(stream)) {
      THROW_EXCEPTION("Vulkan plan-owned stream could not be retired during teardown");
    }
  }
}

void NativeDynamicShapePlan::platformFreeCaptureWorkspace() {
  // Vulkan replay resources are owned by each VulkanReplayHandle. Stream-ordered
  // staging allocations are reclaimed by their submission-completion callbacks.
}

int NativeDynamicShapePlan::platformCountCapturedGraphSegments() const {
  int count = 0;
  for (const auto& segment : segments_) {
    if ((segment.exec.replayHandle &&
         segment.exec.replayHandle->isReady()) ||
        hasCompositeHandles(segment)) {
      ++count;
    }
  }
  return count;
}

void NativeDynamicShapePlan::platformMaybeSplitIfEnabled() {
  // Common segmentation already uses the Vulkan emitter traits and memory
  // budget. Vulkan intentionally keeps fusible ranges whole.
}

void* NativeDynamicShapePlan::platformBeginExecution(
    void* stream, bool frozen, int execCount) {
  // Same contract as CUDA: the plan-owned stream keeps its creation device, so
  // a reentry from another device binds that owner for the whole execution and
  // platformEndExecution restores the caller device.
  void* requestedStream = platformGetExecutionStream();
  if (requestedStream == nullptr) requestedStream = stream;
  auto* executionStream =
      requestedStream != nullptr
          ? VulkanExecutionStream::fromOpaque(requestedStream, false)
          : nullptr;
  if (executionStream == nullptr) {
    THROW_EXCEPTION("Vulkan DSP execution has no valid execution stream");
  }
  const int callerDevice = VulkanDeviceManager::currentDeviceId();
  const int device = executionStream->deviceId();
  if (device != callerDevice &&
      !VulkanDeviceManager::getInstance().setCurrentDevice(device)) {
    THROW_EXCEPTION(("Vulkan DSP execution could not bind plan device " +
                      std::to_string(device) + " from caller device " +
                      std::to_string(callerDevice)).c_str());
  }

  PlanExecutionContext* context = nullptr;
  if (frozen && execCount > 2 && steadyStateExecCtx_ != nullptr) {
    context = static_cast<PlanExecutionContext*>(steadyStateExecCtx_);
    context->resetSyncPhase();
    context->flowEventCount = 0;
    context->streamSyncCount = 0;
    context->eventSyncCount = 0;
  } else {
    context = new PlanExecutionContext();
    if (frozen && execCount > 1 && steadyStateExecCtx_ == nullptr) {
      steadyStateExecCtx_ = context;
    }
  }

  context->execCount = execCount;
  context->frozen = frozen;
  context->deviceId = device;
  context->dspStream = executionStream;
  context->lcDefaultStream = VulkanExecutionStream::defaultExecution(device);
  const bool warmup = anySegmentNeedsWarmup();
  context->needsFullSync = !frozen || execCount <= 1 || warmup;
  context->isFrozenSteadyState = frozen && execCount > 1 && !warmup;

  VulkanDeviceContext* deferredContext = VulkanDeviceContext::getContext(device);
  if (deferredContext != nullptr && !deferredContext->beginDeferredSubmission()) {
    deferredContext = nullptr;
  }
  tlVulkanPreReplay().executionBindings.push_back(
      {context, dspGetExecutionStream(), callerDevice, deferredContext});
  dspSetExecutionStream(executionStream);
  return context;
}

void NativeDynamicShapePlan::platformEndExecution(
    void* executionState, void* /*stream*/, bool /*frozen*/,
    int /*execCount*/) {
  auto* context = static_cast<PlanExecutionContext*>(executionState);
  if (context == nullptr) return;

  auto* executionStream =
      static_cast<VulkanExecutionStream*>(context->dspStream);
  // Flush any open eager batch BEFORE recording the step's thread completion
  // event so the completion token is strictly >= every eager op's submission.
  if (executionStream != nullptr) {
    extern void vulkanEagerFlushBatchesForDevice(int deviceId);
    vulkanEagerFlushBatchesForDevice(executionStream->deviceId());
  }
  dspPublishThreadCompletionEvent(executionStream);
  const int completionError = dspPeekLastCudaError();
  const std::string completionErrorText =
      completionError == 0 ? std::string() :
      std::string(dspCudaErrorString(completionError));

  VkResult deferredFlush = VK_SUCCESS;
  auto& execBindings = tlVulkanPreReplay().executionBindings;
  for (auto it = execBindings.rbegin();
       it != execBindings.rend(); ++it) {
    if (it->context != context) continue;
    const void* previous = it->previousDspStream;
    const int previousDevice = it->previousDevice;
    VulkanDeviceContext* deferredContext = it->deferredContext;
    execBindings.erase(std::next(it).base());
    // Closing the outermost window hands the execution's batch (including
    // the completion event published above) to the queue as one submit; no
    // host wait -- consumers wait where they read results.
    if (deferredContext != nullptr) {
      deferredFlush = deferredContext->endDeferredSubmission();
    }
    dspSetExecutionStream(const_cast<void*>(previous));
    if (previousDevice >= 0 &&
        previousDevice != VulkanDeviceManager::currentDeviceId()) {
      VulkanDeviceManager::getInstance().setCurrentDevice(previousDevice);
    }
    break;
  }

  if (executionState != steadyStateExecCtx_) delete context;

  if (completionError != 0) {
    THROW_EXCEPTION(("Vulkan execution completion event could not be published: " +
                      completionErrorText).c_str());
  }
  if (deferredFlush != VK_SUCCESS) {
    THROW_EXCEPTION(("Vulkan execution step submission failed (VkResult=" +
                      std::to_string(static_cast<int>(deferredFlush)) + ")").c_str());
  }
}

void NativeDynamicShapePlan::platformDumpExternalInputDiagnostics(
    NDArray** /*ext*/, int /*numExt*/, int /*execCount*/) {}

void NativeDynamicShapePlan::platformDumpExtInputGpuValues(
    NDArray* /*array*/, int /*extIdx*/, int /*execCount*/, void* /*stream*/) {}

void NativeDynamicShapePlan::platformClearCastCache() {}

void NativeDynamicShapePlan::platformSetDeterministicCublas(bool /*enable*/) {
  // The inherited hook is vendor-specific. Vulkan pipeline determinism is
  // controlled by SPIR-V generation and pipeline creation, not a BLAS handle.
}

void NativeDynamicShapePlan::platformSetupSteadyStateCuda(
    void* execCtxVoid, void* stream) {
  auto* context = static_cast<PlanExecutionContext*>(execCtxVoid);
  auto* executionStream = resolveExecutionStream(stream);
  if (context != nullptr && executionStream != nullptr) {
    context->dspStream = executionStream;
    dspSetExecutionStream(executionStream);
  }
}

void NativeDynamicShapePlan::platformTeardownSteadyStateCuda(
    void* /*execCtxVoid*/, void* /*stream*/, void* prevDspStream) {
  dspSetExecutionStream(prevDspStream);
}

void NativeDynamicShapePlan::platformResetGapCaches() {}

void NativeDynamicShapePlan::platformResetBatchD2D() {}

void NativeDynamicShapePlan::platformPostSegmentPoolManagement(
    bool /*frozen*/, int /*execCount*/) {
  const int device = VulkanDeviceManager::currentDeviceId();
  auto* context = VulkanDeviceContext::getContext(device);
  const uint64_t completed =
      context != nullptr && context->hasTimelineSemaphore()
          ? context->queryTimeline()
          : 0;
  VulkanMemoryPool::getInstance().sweep(device, completed);
}

void NativeDynamicShapePlan::platformDumpLogitsArgmax(
    int /*execCount*/, void* /*stream*/) {}

// Same gating CPU/CUDA use at NativeDynamicShapePlan_cuda_stubs.cpp's /
// NativeDynamicShapePlan_cuda.cu's platformDetectAndPrepareBatchedGemm:
// detect once per plan, never during slot-by-slot, and only when
// batchedGemmGroups_ hasn't already been populated. executeCount_ >= 1
// rather than == 1: detection must run on the FIRST execute after the plan
// leaves slot-by-slot, whichever execute count that lands on -- some dtypes
// need more than one warmup iteration to exit slot-by-slot, and
// executeCount_ only increases, so a strict ==1 check can permanently miss
// the one-shot detection window for those dtypes.
// detectBatchedGemmGroups() itself re-checks
// Environment::getInstance().dspBatchedGemm() -- the same nd4j.dsp.*
// property every other backend honors, not a new Vulkan-only flag. There is
// no vendor BLAS side channel on Vulkan, but there IS a slot-by-slot
// substitute: platformExecuteSlot (below), the same per-op dispatch entry
// point Vulkan's own SLOT_BY_SLOT backend already uses. Unlike CUDA, this
// never calls prepareBatchedGemmDevice() -- there is no device pointer
// array to stage (see prepareBatchedGemmDevice below).
void NativeDynamicShapePlan::platformDetectAndPrepareBatchedGemm(
    NDArray** ext, int numExt, void* stream) {
  if (!planLifecycle_.isSlotBySlot() && executeCount_ >= 1 &&
      batchedGemmGroups_.empty() && slotToBatchedGemmGroup_.empty() &&
      Environment::getInstance().dspBatchedGemm()) {
    detectBatchedGemmGroups(ext, numExt);
  }
  (void)stream;
}

// resolveInputShapeInfo/detectBatchedGemmGroups/reconcileSlotDispatchAfterMerge
// are defined once, platform-independently, in
// NativeDynamicShapePlan_batchgemm_common.cpp (compiled into this Vulkan
// build too -- see MainBuildFlow.cmake's SD_VULKAN branch, which no longer
// excludes this TU). No Vulkan-specific override is needed or present here.

// No per-group device pointer arrays to allocate on Vulkan:
// executeBatchedGemmGroup below resolves and executes each member directly
// through its own persistent Context (contextPool_) via platformExecuteSlot,
// so there is nothing to stage ahead of time.
void NativeDynamicShapePlan::prepareBatchedGemmDevice(void* /*stream*/) {}

// Vulkan batched-GEMM execution: run every member's own slot-by-slot
// dispatch (platformExecuteSlot, the same entry point used when
// graphExecutionMode_ selects SelectedBackend::SLOT_BY_SLOT) in a tight
// loop, exactly like CPU's executeBatchedGemmGroup
// (NativeDynamicShapePlan_cuda_stubs.cpp) reuses slot.ident.op->execute().
// platformExecuteSlot -- not slot.ident.op->execute() directly -- because
// it additionally loans this plan's GraphCompilationPolicy to the Context
// for the duration of the call (see platformExecuteSlot below): skipping
// that loan would let DeclarableOp::execute() lower an on-demand MLIR
// kernel outside this plan's artifact policy, which platformExecuteSlot's
// own comment says a precompiled-only plan must not do. Matmul still runs
// as part of a single fused Vulkan segment in the common case; this path
// only engages for the group members detectBatchedGemmGroups actually
// found, which already proved their inputs are available and their
// signatures match -- no further validation is needed here.
Status NativeDynamicShapePlan::executeBatchedGemmGroup(
    int groupIdx, NDArray** externalArrays, int numExt,
    void* /*stream*/) {
  if (groupIdx < 0 || groupIdx >= static_cast<int>(batchedGemmGroups_.size())) {
    return vulkanPlanFailure(
        "executeBatchedGemmGroup: group index " + std::to_string(groupIdx) +
        " out of range");
  }
  auto& group = batchedGemmGroups_[groupIdx];
  for (int memberSlot : group.slotIndices) {
    if (memberSlot < 0 || memberSlot >= numSlots_ || contextPool_ == nullptr ||
        contextPool_[memberSlot] == nullptr) {
      return vulkanPlanFailure(
          "executeBatchedGemmGroup: missing context for member slot " +
          std::to_string(memberSlot));
    }
    NativeSlot& memberSlotRef = slots_[memberSlot];
    if (memberSlotRef.ident.op == nullptr) {
      return vulkanPlanFailure(
          "executeBatchedGemmGroup: member slot " +
          std::to_string(memberSlot) + " has no bound op");
    }
    // Rebind every input from current externalArrays / outputSlots_ so members
    // reading dynamic placeholder inputs (e.g. per-layer runtime LoRA tensors)
    // never dereference stale or freed NDArrays cached from warmup.
    Context* memberCtx = contextPool_[memberSlot];
    for (int i = 0; i < memberSlotRef.wiring.numInputs; i++) {
      int srcIdx = memberSlotRef.wiring.inputSourceIndices[i];
      NDArray* freshIn = planSourceArray(srcIdx, externalArrays, numExt, outputSlots_, totalOutputSlots_);
      if (freshIn == nullptr) {
        return vulkanPlanFailure(
            "executeBatchedGemmGroup: null input " + std::to_string(i) +
            " for member slot " + std::to_string(memberSlot));
      }
      memberCtx->setInputArray(i, freshIn);
    }
    Status memberStatus =
        platformExecuteSlot(memberSlotRef, *memberCtx);
    if (memberStatus != Status::OK) {
      return memberStatus;
    }
  }
  return Status::OK;
}

// Nothing was allocated by prepareBatchedGemmDevice/executeBatchedGemmGroup
// above, so there is no device resource to free on Vulkan. The group table is
// backend-neutral state; releaseGpuIntermediates owns its lifetime.
void NativeDynamicShapePlan::freeBatchedGemmResources() {}

void NativeDynamicShapePlan::platformPreReplayPoolStats(
    size_t& used, size_t& reserved) {
  uint64_t used64 = 0;
  uint64_t reserved64 = 0;
  VulkanMemoryPool::getInstance().getMemoryPoolStats(
      VulkanDeviceManager::currentDeviceId(), used64, reserved64);
  used = static_cast<size_t>(used64);
  reserved = static_cast<size_t>(reserved64);
}

void NativeDynamicShapePlan::platformPostReplayPoolManagement(
    size_t /*poolUsedPre*/, bool frozen, int execCount) {
  platformPostSegmentPoolManagement(frozen, execCount);
}

void NativeDynamicShapePlan::platformTraceSlotValues(
    const GraphSegment& /*segment*/, void* /*stream*/, int /*execCount*/) {}

SelectedBackend NativeDynamicShapePlan::platformResolveBackend(
    bool /*isGraphCapture*/) const {
  if (graphExecutionMode_ == GraphExecutionMode::GEM_SLOT_BY_SLOT) {
    return SelectedBackend::SLOT_BY_SLOT;
  }
  // GEM_VULKAN/GEM_AUTO/GEM_CUDA_GRAPHS resolve through the catalog's
  // VulkanGraphBackend (resolveBackendForSegment returns GRAPH_BACKEND whenever
  // a catalog backend resolves the mode); reaching here means it is
  // unavailable, and the graph lane reports the missing backend instead of
  // running unlowered.
  if (graphExecutionMode_ == GraphExecutionMode::GEM_VULKAN ||
      graphExecutionMode_ == GraphExecutionMode::GEM_AUTO ||
      graphExecutionMode_ == GraphExecutionMode::GEM_CUDA_GRAPHS) {
    return SelectedBackend::GRAPH_BACKEND;
  }
  return SelectedBackend::SLOT_BY_SLOT;
}

// GEM_TRITON on Vulkan is serviced by the catalog's VulkanGraphBackend (it
// resolves GEM_TRITON: isTritonAvailable() reports Triton on Vulkan because this
// compiler-enabled MLIR/SPIR-V lane services the request). A range it does not
// admit stays on the graph lane, which reports the missing lowering.
SelectedBackend NativeDynamicShapePlan::platformCompilerReplayBackend(
    GraphExecutionMode /*mode*/) const {
  return SelectedBackend::GRAPH_BACKEND;
}

SelectedBackend
NativeDynamicShapePlan::platformResolvePortableReplayBackend() const {
  // The Vulkan build's portable replay implementation is the catalog's
  // VulkanGraphBackend recording (it resolves GEM_PORTABLE_REPLAY). Device
  // capability validation and artifact compatibility are enforced when each
  // segment records its Vulkan pipelines.
  return SelectedBackend::GRAPH_BACKEND;
}

bool NativeDynamicShapePlan::platformShouldBreakSegmentAtTraitBoundary(
    int /*currIdx*/, int /*prevIdx*/) const {
  return false;
}

size_t NativeDynamicShapePlan::platformEstimateCaptureBudget() const {
  const uint64_t free = VulkanMemoryPool::getInstance().getFreeMemory(
      VulkanDeviceManager::currentDeviceId());
  return free == 0 ? std::numeric_limits<size_t>::max()
                   : static_cast<size_t>(free);
}

size_t NativeDynamicShapePlan::platformEstimateSegmentCaptureBytes(
    int startSlot, int endSlot) const {
  size_t total = 0;
  for (int slotIndex = startSlot;
       slotIndex <= endSlot && slotIndex < numSlots_; ++slotIndex) {
    const NativeSlot& slot = slots_[slotIndex];
    for (int output = 0; output < slot.wiring.numOutputs; ++output) {
      const int outputIndex = slot.wiring.outputSlotIndices[output];
      if (outputIndex < 0 || outputIndex >= totalOutputSlots_ ||
          outputSlots_[outputIndex] == nullptr) {
        continue;
      }
      const size_t bytes =
          static_cast<size_t>(outputSlots_[outputIndex]->lengthOf()) *
          static_cast<size_t>(outputSlots_[outputIndex]->sizeOfT());
      total += (bytes + 255u) & ~size_t(255u);
    }
  }
  return total + total / 2;
}

void NativeDynamicShapePlan::platformReleaseSegmentGpuResources() {
  // Handle-scoped, non-blocking (see platformCleanupSegmentForRebuild).
  VulkanTeardownWaitScope teardownScope;
  for (auto& segment : segments_) {
    // The plan release boundary hands the plan back for reuse: a FAILED segment starts clean, with the release as the stated reason
    // (resetSegmentReplay's resetForResourceRelease preserves FAILED).
    SegmentLifecycle::clearFailedForRetry(segment.exec, "release_segment_gpu_resources", segment.def.startSlot,
                                          segment.def.endSlot);
    resetSegmentReplay(segment);
    segment.def.shapeKeyState.reset();
  }
}

void NativeDynamicShapePlan::platformMigrateWeightsAndClearCaches() {
  // DataBuffer owns Vulkan device migration. Replay handles are invalidated by
  // the normal shape/address lifecycle before this hook is reached.
}

Status NativeDynamicShapePlan::platformExecuteSlot(const NativeSlot& slot,
                                                   Context& context) {
  // A random slot needs the generator armed by bindRandomGenerator for this execution.
  requireBoundRandomGeneratorForSlot(slot);
  // Slot-by-slot execution lowers kernels under this plan's artifact policy,
  // exactly like segment recording: a precompiled-only plan must not lower
  // MLIR on demand through the eager path.
  const GraphCompilationPolicy compilationPolicy =
      makeGraphBackendRequest().compilationPolicy();
  // The eager executor caches the pipeline it lowers under the slot's carrier
  // text, so it must classify each input as this plan does: shared by every
  // execution (constantSourceAdmissionReason, the check describeSlot keys a
  // recorded segment's values by) or runtime data. Otherwise it binds every
  // input SOURCE_CONSTANT and a variable's values key the pipeline, so an
  // equivalent plan with different weights recompiles every kernel.
  const int slotIndex = static_cast<int>(&slot - slots_);
  if (slots_ == nullptr || slotIndex < 0 || slotIndex >= numSlots_)
    THROW_EXCEPTION("Vulkan platformExecuteSlot: the slot is not one of this plan's slots");
  std::vector<int8_t> inputSources(static_cast<size_t>(slot.wiring.numInputs));
  for (int i = 0; i < slot.wiring.numInputs; ++i)
    inputSources[static_cast<size_t>(i)] = kernelspec::constantSourceAdmissionReason(slots_, slotIndex, i).empty()
                                               ? static_cast<int8_t>(SOURCE_CONSTANT)
                                               : static_cast<int8_t>(SOURCE_PLACEHOLDER);
  // Mirror NativeDynamicShapePlan_segments.cpp:1746-1769 for slot-by-slot warmup:
  // a host-readback op (e.g. evaluate_reduction_shape reading shape_of's device
  // output) needs its small constant-source inputs host-current before describeEager
  // reads their values.
  if (slot.hasOpTrait(sd::ops::OP_TRAIT_HOST_READBACK)) {
    std::vector<NDArray*> pendingControls;
    const int contextWidth = static_cast<int>(context.width());
    auto& fastIn = context.fastpath_in();
    for (int i = 0; i < slot.wiring.numInputs && i < contextWidth; ++i) {
      if (inputSources[static_cast<size_t>(i)] != static_cast<int8_t>(SOURCE_CONSTANT)) continue;
      NDArray* inArr = fastIn[static_cast<size_t>(i)];
      if (inArr == nullptr || inArr->lengthOf() > (LongType{1} << 16)) continue;
      auto* buf = inArr->dataBuffer();
      if (buf != nullptr && !buf->isClosed() && buf->isSpecialActual() && !buf->isPrimaryActual()) {
        pendingControls.push_back(inArr);
      }
    }
    if (!pendingControls.empty()) {
      if (auto* syncStream = resolveExecutionStream(nullptr, slot.targetDeviceId)) {
        noteHostWait();
        if (!dspSynchronizeStream(syncStream)) {
          return vulkanPlanFailure("Vulkan platformExecuteSlot failed to synchronize stream before host-readback input sync");
        }
      }
      NDArray::preparePrimaryUse({}, pendingControls);
    }
  }
  struct InputSourceLoan {
    Context& context;
    const int8_t* previous;
    int previousCount;
    ~InputSourceLoan() { context.setInputSourceTypes(previous, previousCount); }
  } sourceLoan{context, context.inputSourceTypes(), context.numInputSourceTypes()};
  context.setInputSourceTypes(inputSources.empty() ? nullptr : inputSources.data(),
                              static_cast<int>(inputSources.size()));
  if (slot.legacy.legacyOpType == LEGACY_NOT_SET) {
    // DeclarableOp::execute reads the borrowed policy from the context; it is
    // released on every exit so the context never outlives the local.
    struct PolicyLoan {
      Context& context;
      const GraphCompilationPolicy* previous;
      ~PolicyLoan() { context.setCompilationPolicy(previous); }
    } loan{context, context.compilationPolicy()};
    context.setCompilationPolicy(&compilationPolicy);
    // List ops (ADR-0152) need the VariableSpace-backed harness executeListSlot
    // builds; see its definition in NativeDynamicShapePlan.cpp for why. They are
    // modern DeclarableOps (LEGACY_NOT_SET), so they always take this branch and
    // never reach VulkanEagerExecutor below.
    if (slot.isListOp()) return executeListSlot(const_cast<NativeSlot&>(slot), context);
    return slot.ident.op->execute(&context);
  }

  auto* stream = resolveExecutionStream(nullptr, slot.targetDeviceId);
  if (stream == nullptr) return Status::VALIDATION;

  auto& timingTracker = graph::OpTimingTracker::getInstance();
  const bool doTiming = timingTracker.isEnabled();
  std::chrono::high_resolution_clock::time_point timingStart;
  graph::OpTimingRecord timingRecord;
  if (doTiming) {
    const std::string* namePtr =
        sd::kernelspec::nativeCoverageLegacyLabelFor(slot.legacy.legacyOpType, slot.legacy.legacyOpNum);
    sd::LongType recHash = slot.ident.opHash;
    if (namePtr != nullptr) {
      recHash = static_cast<sd::LongType>(
          sd::graph::legacyOpIdentityHash(slot.legacy.legacyOpType, slot.legacy.legacyOpNum));
    } else if (!slot.ident.opName.empty()) {
      namePtr = &slot.ident.opName;
    }
    timingRecord.hash = recHash;
    if (namePtr != nullptr) {
      const size_t copyLen = std::min(namePtr->length(), graph::OP_NAME_MAX_LEN - 1);
      std::memcpy(timingRecord.name, namePtr->c_str(), copyLen);
      timingRecord.name[copyLen] = '\0';
    }
    timingRecord.threadId = std::this_thread::get_id();
    timingRecord.timestampNanos = timingTracker.getTraceTimestamp();
    timingStart = std::chrono::high_resolution_clock::now();
  }
  struct LegacyTimingScope {
    graph::OpTimingTracker& tracker;
    graph::OpTimingRecord& record;
    const std::chrono::high_resolution_clock::time_point& start;
    bool open;
    ~LegacyTimingScope() {
      if (!open) return;
      record.phaseNanos[static_cast<int>(graph::OpPhase::TOTAL)] =
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::high_resolution_clock::now() - start)
              .count();
      tracker.record(record);
    }
  } timingScope{timingTracker, timingRecord, timingStart, doTiming};

  return VulkanEagerExecutor::execute(
      slot.legacy.legacyOpType, slot.legacy.legacyOpNum, context, *stream,
      &context.randomGenerator(), compilationPolicy);
}

void NativeDynamicShapePlan::platformPrezeroSegmentOutputs(
    const GraphSegment& segment, void* stream) {
  auto* executionStream = resolveExecutionStream(stream);
  if (executionStream == nullptr) {
    THROW_EXCEPTION("Vulkan prezero stream is unavailable");
  }

  for (int slotIndex = segment.def.startSlot;
       slotIndex <= segment.def.endSlot && slotIndex < numSlots_; ++slotIndex) {
    NativeSlot& slot = slots_[slotIndex];
    if (!slot.needsPrezero()) continue;
    // A slot runs on its target device's stream (platformExecuteSlot), where its
    // outputs live: they are zeroed there, in order with the slot.
    VulkanExecutionStream* slotStream = executionStream;
    if (slot.targetDeviceId >= 0 &&
        slot.targetDeviceId != executionStream->deviceId()) {
      slotStream = resolveExecutionStream(nullptr, slot.targetDeviceId);
      if (slotStream == nullptr) {
        THROW_EXCEPTION("Vulkan prezero stream is unavailable");
      }
    }
    bool zeroed = false;
    for (int output = 0; output < slot.wiring.numOutputs; ++output) {
      const int outputIndex = slot.wiring.outputSlotIndices[output];
      if (outputIndex < 0 || outputIndex >= totalOutputSlots_) continue;
      NDArray* array = outputSlots_[outputIndex];
      if (array == nullptr || array->isEmpty() || array->isView() ||
          array->dataBuffer() == nullptr) {
        continue;
      }
      auto* buffer = array->dataBuffer();
      if (buffer->special() == nullptr) buffer->syncToSpecial(false);
      const size_t bytes = static_cast<size_t>(buffer->getLenInBytes());
      if (bytes > 0 &&
          !slotStream->enqueueFill(buffer->special(), 0, bytes)) {
        THROW_EXCEPTION(
            ("Vulkan segment prezero failed: slot " + std::to_string(slotIndex) +
             " (" + slot.ident.opName + ") output " + std::to_string(output) +
             ", " + std::to_string(bytes) + " bytes on the device " +
             std::to_string(slotStream->deviceId()) + " stream").c_str());
      }
      buffer->writeSpecial();
      zeroed = true;
    }
    if (zeroed) slot.bumpGeneration();
  }
}

void NativeDynamicShapePlan::platformReconcileOutputActuality(
    const char* stage, int stepIdx, const NativeSlot& slot, NDArray* output) {
  if (output == nullptr) return;
  auto* db = output->dataBuffer();
  if (db == nullptr || db->isClosed()) return;

  const bool primaryActual = db->isPrimaryActual();
  const bool specialActual = db->isSpecialActual();
  const bool needsDeviceVisibleControl =
      slot.isDataDependent() || slot.flags.outputShapeDependsOnInputValues ||
      ((output->dataType() == INT32 || output->dataType() == INT64 ||
        output->dataType() == BOOL) &&
       output->lengthOf() > 0 && output->lengthOf() <= 32);

  if (primaryActual && !specialActual && needsDeviceVisibleControl) {
    std::vector<NDArray*> reads{output};
    NDArray::prepareSpecialUse({}, reads);
    NDArray::registerSpecialUse({}, reads);
    DSP_DIAG(SHAPE,
             "CONTROL_OUTPUT_SYNC: stage=%s slot=%d (%s) "
             "prepared host-current output for device after native execution",
             stage, stepIdx, slot.ident.opName.c_str());
  }
}

bool NativeDynamicShapePlan::platformValidateSlotInputBuffer(
    int /*stepIdx*/, const NativeSlot& /*slot*/, int /*inputIdx*/,
    NDArray* input) {
  if (input == nullptr || input->isEmpty()) return true;
  auto* buffer = input->dataBuffer();
  if (buffer == nullptr || buffer->special() == nullptr) return false;
  return VulkanMemoryPool::getInstance().getDeviceId(buffer->special()) ==
         VulkanDeviceManager::currentDeviceId();
}

bool NativeDynamicShapePlan::platformValidateReusableSlotBuffer(
    NDArray* cached) {
  if (cached == nullptr || cached->isEmpty()) return true;
  auto* buffer = cached->dataBuffer();
  return buffer != nullptr && buffer->special() != nullptr &&
         VulkanMemoryPool::getInstance().getDeviceId(buffer->special()) ==
             VulkanDeviceManager::currentDeviceId();
}

void NativeDynamicShapePlan::platformLogSlotOutput(
    int /*stepIdx*/, const char* /*opName*/, const char* /*tag*/,
    const int* /*outputSlotIndices*/, int /*numOutputs*/) {}

int NativeDynamicShapePlan::copyStagingToBuffer(
    int extIdx, sd::DataBuffer* destination) {
  if (extIdx < 0 || extIdx >= numExternalInputs_) {
    return -1;
  }
  const int currentDev = VulkanDeviceManager::currentDeviceId();
  NDArray** stagingTable = nullptr;
  if (currentDev == 0) {
    stagingTable = placeholderStagingBuffers_;
  } else {
    auto it = deviceStagingBuffers_.find(currentDev);
    if (it != deviceStagingBuffers_.end() &&
        static_cast<int>(it->second.size()) > extIdx) {
      stagingTable = it->second.data();
    }
  }
  if (stagingTable == nullptr) {
    return -1;
  }
  NDArray* staging = stagingTable[extIdx];
  if (staging == nullptr || staging->dataBuffer() == nullptr ||
      staging->dataBuffer()->isClosed()) {
    return -2;
  }
  if (destination == nullptr || destination->special() == nullptr) return -3;

  auto* stream = VulkanExecutionStream::currentOrDefault(currentDev);
  const size_t bytes = static_cast<size_t>(
      std::min(staging->dataBuffer()->getLenInBytes(),
               destination->getLenInBytes()));
  if (stream == nullptr ||
      !stream->enqueueCopy(destination->special(),
                           staging->dataBuffer()->special(), bytes, 3)) {
    return -3;
  }
  destination->writeSpecial();
  return 0;
}

void NativeDynamicShapePlan::platformPinGraphBakedAddress(
    void* ptr, int deviceId) {
  if (ptr == nullptr ||
      VulkanMemoryPool::getInstance().getDeviceId(ptr) != deviceId) {
    THROW_EXCEPTION(
        "Vulkan graph attempted to pin an invalid device allocation");
  }
  vulkanPinGraphBakedAddress(ptr, deviceId);
}

void NativeDynamicShapePlan::platformFlushGraphBakedPins(void* /*stream*/) {
  if (graphPinnedAddrs_.empty()) return;
  for (const auto& pa : graphPinnedAddrs_) {
    vulkanUnpinGraphBakedAddress(pa.ptr);
  }
  graphPinnedAddrs_.clear();
}

void NativeDynamicShapePlan::drainFingerprintRingPublic() {}

const char* NativeDynamicShapePlan::getFingerprintJson() {
  return "null";
}

}  // namespace graph
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
