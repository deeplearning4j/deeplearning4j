/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

/**
 * NativeDynamicShapePlan - multi-device segment execution, shared by every
 * multi-device backend (CUDA, Vulkan).
 *
 * Cross-device input migration, migration cleanup (writable-state writeback,
 * capture-rehome commit/rollback) and requested-output delivery are one
 * algorithm. It runs on the DspDeviceDispatch device/stream API, the NativeOps
 * device/pool/peer queries, MemoryCounter and DataBuffer's cross-device copy;
 * each backend supplies only the device primitives declared next to
 * platformResidency() in NativeDynamicShapePlan.h.
 */

#include <config.h>

#if defined(SD_CUDA) || (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN)

#include <graph/NativeDynamicShapePlan.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/GraphBackendCommon.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspStreamGuard.h>
#include <graph/DspThreadState.h>
#include <graph/PlanExecutionContext.h>
#include <graph/SlotBufferOwnership.h>
#include <legacy/NativeOpExecutioner.h>
#include <legacy/NativeOps.h>
#include <memory/MemoryCounter.h>
#include <system/Environment.h>
#include <system/common.h>
#if defined(SD_CUDA)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

namespace {
std::atomic<uint64_t> g_dspPlacementEpoch{1};
}  // namespace

uint64_t dspGetPlacementEpoch() {
  return g_dspPlacementEpoch.load(std::memory_order_acquire);
}

void dspBumpPlacementEpoch() {
  g_dspPlacementEpoch.fetch_add(1, std::memory_order_release);
}

namespace {

Status planFailure(const char* format, ...) {
  char message[512];
  va_list args;
  va_start(args, format);
  std::vsnprintf(message, sizeof(message), format, args);
  va_end(args);
  auto* errorReference = LaunchContext::defaultContext()->errorReference();
  errorReference->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
  errorReference->setErrorMessage(message);
  return Status::KERNEL_FAILURE;
}

std::string lastDispatchError() {
  const int code = dspClearLastCudaError();
  const char* text = dspCudaErrorString(code);
  return std::string(text != nullptr ? text : "unknown") + " (" + std::to_string(code) + ")";
}

// Binds `device` on this thread through the backend's device dispatch.
bool selectDevice(int device) {
  if (device < 0) return false;
  dspSetCurrentDevice(device);
  return dspGetCurrentDevice() == device;
}

void restoreDevice(int device) {
  if (device >= 0) selectDevice(device);
}

}  // namespace

// ===============================================================================
// Writable state homing: one owner device per state buffer
// ===============================================================================
//
// Writable state (KV/conv/GDN caches) written in place by slots that execute
// on one device is moved to THAT device before any capture bakes, or freeze
// pins, its address. The consumer then reads and writes the caller's buffer in
// place, so no per-step replica copy-in / write-back is needed. The writer's
// device is the one its segment last launched on under its current
// assignment, else the assignment itself (setup, before the first launch);
// an unassigned writer runs on the caller's current device.
//
// DataBuffer::migrate keeps the DataBuffer object (Java references stay
// valid), orders the copy after the old storage's writers/readers on the GPU
// and retires the old allocation behind them - no host wait. It is skipped
// for a buffer frozen by a plan (its address is baked: the state replica
// keeps serving it) and fails for a workspace-attached buffer; both keep the
// caller's placement. Externals that share one DataBuffer move only when all
// of their writers agree on the device.
void NativeDynamicShapePlan::homeWritableStateOnConsumerDevices(NDArray** externalInputs,
                                                                int numExternalInputs) {
  if (externalInputs == nullptr || numExternalInputs <= 0 || slots_ == nullptr || numSlots_ <= 0) return;
  int limit = numExternalInputs;
  if (limit > static_cast<int>(externalInputIsVariable_.size())) limit = static_cast<int>(externalInputIsVariable_.size());
  if (limit > static_cast<int>(externalInputIsPlaceholder_.size())) limit = static_cast<int>(externalInputIsPlaceholder_.size());
  if (limit > static_cast<int>(externalInPlaceWriterSlots_.size())) limit = static_cast<int>(externalInPlaceWriterSlots_.size());
  if (limit <= 0) return;

  const int callerDevice = dspGetCurrentDevice();
  // Consumer device of one external's in-place writers: -1 none, -2 several.
  auto consumerDeviceOf = [&](int extIdx) -> int {
    int consumer = -1;
    for (int writer : externalInPlaceWriterSlots_[extIdx]) {
      if (writer < 0 || writer >= numSlots_) continue;
      int device = slotLaunchDevice(writer);
      if (device < 0) device = slots_[writer].targetDeviceId;
      if (device < 0) device = callerDevice;
      if (device < 0) return -2;
      if (consumer == -1) {
        consumer = device;
      } else if (consumer != device) {
        return -2;
      }
    }
    return consumer;
  };
  auto homingCandidate = [&](int extIdx) -> DataBuffer* {
    if (!externalInputIsVariable_[extIdx] || externalInputIsPlaceholder_[extIdx]) return nullptr;
    if (externalInPlaceWriterSlots_[extIdx].empty()) return nullptr;
    NDArray* arr = externalInputs[extIdx];
    if (arr == nullptr || arr->isEmpty()) return nullptr;
    DataBuffer* db = arr->dataBuffer();
    return db != nullptr && !db->isClosed() ? db : nullptr;
  };
  // No allocation: this runs on every execute() call, and a candidate that
  // cannot move (frozen, or writers on several devices) is re-seen each call.
  // Externals sharing one DataBuffer are checked pairwise; only KV-style
  // state (variable, non-placeholder, written in place) is a candidate, so the
  // set is small.
  bool switched = false;
  for (int extIdx = 0; extIdx < limit; extIdx++) {
    DataBuffer* db = homingCandidate(extIdx);
    if (db == nullptr) continue;
    const int consumer = consumerDeviceOf(extIdx);
    if (consumer == -1) continue;
    const int home = db->deviceId();
    if (consumer == home) continue;
    if (consumer == -2) {
      DSP_DIAG(MULTI_DEVICE, "STATE_HOME[%d]: in-place writers span devices - kept on device %d (replica path)",
               extIdx, home);
      continue;
    }
    bool sharedConflict = false;
    for (int other = 0; other < limit && !sharedConflict; other++) {
      if (other == extIdx || homingCandidate(other) != db) continue;
      const int otherConsumer = consumerDeviceOf(other);
      sharedConflict = otherConsumer != -1 && otherConsumer != consumer;
    }
    if (sharedConflict) {
      DSP_DIAG(MULTI_DEVICE, "STATE_HOME[%d]: storage shared with an external written on another device - "
               "kept on device %d (replica path)", extIdx, home);
      continue;
    }
    if (db->isFrozenPlanRegistered()) {
      DSP_DIAG(MULTI_DEVICE, "STATE_HOME[%d]: frozen by a plan on device %d - kept (replica path to device %d)",
               extIdx, home, consumer);
      continue;
    }
    if (!selectDevice(consumer)) {
      DSP_DIAG(MULTI_DEVICE, "STATE_HOME[%d]: cannot bind consumer device %d: %s", extIdx, consumer,
               lastDispatchError().c_str());
      continue;
    }
    switched = true;
    try {
      // Migrates to the current (consumer) device.
      db->migrate();
    } catch (const std::exception& error) {
      DSP_DIAG(MULTI_DEVICE, "STATE_HOME[%d]: migrate %d -> %d refused: %s - kept (replica path)",
               extIdx, home, consumer, error.what());
      continue;
    }
    DSP_DIAG(MULTI_DEVICE, "STATE_HOME[%d] '%s': %lld bytes device %d -> %d (%s)", extIdx,
             extIdx < static_cast<int>(externalInputNames_.size()) ? externalInputNames_[extIdx].c_str() : "?",
             static_cast<long long>(db->getLenInBytes()), home, db->deviceId(),
             db->deviceId() == consumer ? "homed" : "not moved");
  }
  if (switched) restoreDevice(callerDevice);
}

// ===============================================================================
// Cross-device segment input migration
// ===============================================================================

Status NativeDynamicShapePlan::platformMigrateSegmentInputs(
    const GraphSegment& seg, NDArray** externalInputs, int numExternalInputs) {
  using Residency = DspResidency;
  using ResidencyKind = DspResidency::Kind;
  // Get target device for this segment
  int targetDevice = -1;
  if (seg.def.startSlot >= 0 && seg.def.startSlot < numSlots_) {
    targetDevice = slots_[seg.def.startSlot].targetDeviceId;
  }  // Automatic placement inherits the device already bound for this segment.
  // It does not imply that caller-owned mutable inputs reside on that device.
  if (targetDevice < 0) {
    targetDevice = dspGetCurrentDevice();
    if (targetDevice < 0)
      return planFailure("DSP automatic segment device query failed: %s", lastDispatchError().c_str());
  }
  // Read before any source-device switch below.
  const DspProducerStreams primaryProducers = platformPrimaryProducers();
  // The bound segment's streams consume every staged input. Read them before
  // the per-input transfer guards below swap the thread's streams; a capacity
  // shift rebinds the segment and refreshes them.
  void* consumerStream = dspGetExecutionStream();
  void* consumerGapStream = dspGetGapStream();

  migratedInputs_.clear();

  const uint64_t segmentKey = (static_cast<uint64_t>(static_cast<uint32_t>(seg.def.startSlot)) << 32) |
                              static_cast<uint32_t>(seg.def.endSlot);
  // Steady-state single-device fast path: once a full pass proved all segment sources
  // resident on targetDevice with zero migrations for this exact frozen slot/input hash,
  // only variable external inputs can change between steps. Verify them in O(|varExt|)
  // and fall through to the full loop on any change.
  struct SteadyLocalSegmentRecord {
    const NativeDynamicShapePlan* plan = nullptr;
    const NativeSlot* slotsPtr = nullptr;
    uint64_t segKey = 0;
    int targetDevice = -1;
    LongType slotHash = 0;
    LongType inputKey = 0;
    int numExt = 0;
  };
  struct SteadyLocalKey {
    const NativeDynamicShapePlan* plan;
    uint64_t segKey;
    bool operator==(const SteadyLocalKey& o) const {
      return plan == o.plan && segKey == o.segKey;
    }
  };
  struct SteadyLocalKeyHash {
    size_t operator()(const SteadyLocalKey& k) const {
      size_t h = reinterpret_cast<uintptr_t>(k.plan);
      h ^= static_cast<size_t>(k.segKey) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
      return h;
    }
  };
  static thread_local std::unordered_map<SteadyLocalKey, SteadyLocalSegmentRecord, SteadyLocalKeyHash>
      tl_steadyLocalSegments;
  const SteadyLocalKey steadyLookupKey{this, segmentKey};
  if (!seg.exec.captureRehomePending && planLifecycle_.pointersStable() &&
      migrationBuffers_.empty() && seg.exec.capturedSlotAddrHash != 0 &&
      seg.exec.capturedInputAddrKey != 0 && !externalInputIsVariable_.empty() &&
      static_cast<int>(residentExternalSources_.size()) == std::max(0, numExternalInputs)) {
    bool matchedSteady = false;
    auto steadyIt = tl_steadyLocalSegments.find(steadyLookupKey);
    if (steadyIt != tl_steadyLocalSegments.end()) {
      const auto& rec = steadyIt->second;
      if (rec.slotsPtr == slots_ && rec.targetDevice == targetDevice &&
          rec.slotHash == seg.exec.capturedSlotAddrHash &&
          rec.inputKey == seg.exec.capturedInputAddrKey && rec.numExt == numExternalInputs) {
        matchedSteady = true;
      }
    }
    if (matchedSteady) {
      bool allVarLocal = true;
      auto checkVarExt = [&](int ei) {
        if (ei < 0 || ei >= numExternalInputs || externalInputs == nullptr) return;
        NDArray* arr = externalInputs[ei];
        if (arr == nullptr || arr->isEmpty()) return;
        auto* db = arr->dataBuffer();
        if (db == nullptr) return;
        if (!externalInputIsPlaceholder_[ei] && db->deviceId() != targetDevice) {
          allVarLocal = false;
          return;
        }
        const ResidentSource& r = residentExternalSources_[ei];
        if (!(r.array == arr && r.buffer == db && r.devicePointer == db->special() &&
              r.bufferDevice == db->deviceId() && r.targetDevice == targetDevice)) {
          allVarLocal = false;
        }
      };
      if (variableIndicesCached_) {
        for (int ei : variableExternalInputIndices_) {
          checkVarExt(ei);
          if (!allVarLocal) break;
        }
      } else {
        for (int ei = 0; ei < numExternalInputs && ei < static_cast<int>(externalInputIsVariable_.size()); ++ei) {
          if (!externalInputIsVariable_[ei]) continue;
          checkVarExt(ei);
          if (!allVarLocal) break;
        }
      }
      if (allVarLocal) return Status::OK;
    }
  } else if (!seg.exec.captureRehomePending && planLifecycle_.pointersStable() &&
             migrationBuffers_.empty() && seg.exec.capturedSlotAddrHash == 0 &&
             !externalInputIsVariable_.empty() &&
             static_cast<int>(residentExternalSources_.size()) == std::max(0, numExternalInputs) &&
             static_cast<int>(residentSources_.size()) == std::max(0, totalOutputSlots_)) {
    // Non-captured (SBS) steady-state single-device fast path (e.g. 63 Vision strided_slice
    // segments): verify each of the segment's cached input sources directly against
    // residentSources_/residentExternalSources_ on targetDevice, avoiding 4 hash-table
    // allocations + full producer indexing when every input is already local.
    auto srcIt = segmentInputSources_.find(segmentKey);
    if (srcIt != segmentInputSources_.end() && !srcIt->second.empty()) {
      bool allLocal = true;
      for (int sourceIdx : srcIt->second) {
        const bool isExt = sourceIdx < 0;
        const int idx = isExt ? -(sourceIdx + 1) : sourceIdx;
        NDArray* arr = planSourceArray(sourceIdx, externalInputs, numExternalInputs,
                                       outputSlots_, totalOutputSlots_);
        if (arr == nullptr || arr->isEmpty()) continue;
        auto* db = arr->dataBuffer();
        if (db == nullptr) continue;
        if (isExt && !externalInputIsPlaceholder_[idx] && db->deviceId() != targetDevice) {
          allLocal = false;
          break;
        }
        const ResidentSource& r = isExt ? residentExternalSources_[idx] : residentSources_[idx];
        if (!(r.array == arr && r.buffer == db && r.devicePointer == db->special() &&
              r.bufferDevice == db->deviceId() && r.targetDevice == targetDevice)) {
          allLocal = false;
          break;
        }
      }
      if (allLocal) return Status::OK;
    }
  }

  // A capture-time rehome must give every output produced by this segment a
  // device-local publication before replay capture begins. Normal segment
  // sharding only stages inputs; their producers already allocated outputs on
  // the target device during warmup. A rehomed, not-yet-captured segment is the
  // one exception: its warmup outputs still belong to the source device.
  std::unordered_set<int> rehomedSegmentOutputSlots;
  std::unordered_map<int, int> rehomedViewParentSlots;
  std::unordered_map<int, NDArray*> rehomedViewOriginals;
  std::unordered_map<int, int> rehomedInPlaceParentSlots;
  if (seg.exec.captureRehomePending) {
    for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; s++) {
      const NativeSlot& slot = slots_[s];
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        const int outputSlot = slot.wiring.outputSlotIndices[o];
        if (outputSlot >= 0 && outputSlot < totalOutputSlots_)
          rehomedSegmentOutputSlots.insert(outputSlot);
      }
    }

    // Revalidate the narrow owner/view contract selected during admission. The
    // view wrapper is provisional source-device state; preserve it for rollback,
    // but never stage it as an independent dense segment output.
    for (const int outputSlot : rehomedSegmentOutputSlots) {
      NDArray* output = outputSlots_[outputSlot];
      if (output == nullptr || !output->isView()) continue;
      if (slotOwnership_ == nullptr ||
          slotOwnership_[outputSlot].ownership != BufferOwnership::VIEW_OF_SLOT) {
        return planFailure(
            "DSP capture rehome view output has no tracked slot owner: outputSlot=%d",
            outputSlot);
      }
      const int parentSlot = slotOwnership_[outputSlot].parentSlotIdx;
      NDArray* parent = parentSlot >= 0 && parentSlot < totalOutputSlots_
          ? outputSlots_[parentSlot] : nullptr;
      if (parentSlot < 0 || rehomedSegmentOutputSlots.count(parentSlot) == 0 ||
          parent == nullptr || parent->isView() || parent->offset() != 0 ||
          output->offset() != 0 || parent->dataBuffer() == nullptr ||
          parent->dataBuffer() != output->dataBuffer() ||
          !shape::strideDescendingCAscendingF(parent->shapeInfo()) ||
          slotOwnership_[parentSlot].ownership != BufferOwnership::SLOT_OWNED) {
        return planFailure(
            "DSP capture rehome only supports a direct view of an owned output "
            "in the same segment: outputSlot=%d parentSlot=%d",
            outputSlot, parentSlot);
      }
      rehomedViewParentSlots.emplace(outputSlot, parentSlot);
      rehomedViewOriginals.emplace(outputSlot, output);
    }

    // In-place outputs are not view wrappers: they publish the exact same
    // NDArray owner as their source slot. Revalidate that narrow contract here
    // and stage only the source owner; the child publication is rebound after
    // all owner copies have completed.
    for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; s++) {
      const NativeSlot& slot = slots_[s];
      if (!slot.isInPlaceFused()) continue;
      if (slot.wiring.numOutputs < 1 || slotOwnership_ == nullptr) {
        return planFailure(
            "DSP capture rehome lost in-place output metadata: step=%d", s);
      }
      const int outputSlot = slot.wiring.outputSlotIndices[0];
      const int parentSlot = slot.inPlaceSourceSlot();
      NDArray* output = outputSlot >= 0 && outputSlot < totalOutputSlots_
          ? outputSlots_[outputSlot] : nullptr;
      NDArray* parent = parentSlot >= 0 && parentSlot < totalOutputSlots_
          ? outputSlots_[parentSlot] : nullptr;
      int parentProducer = -1;
      if (parentSlot >= 0) {
        for (int producerStep = seg.def.startSlot;
             producerStep <= seg.def.endSlot && producerStep < numSlots_;
             producerStep++) {
          const NativeSlot& producer = slots_[producerStep];
          for (int output = 0; output < producer.wiring.numOutputs; output++) {
            if (producer.wiring.outputSlotIndices[output] == parentSlot) {
              parentProducer = producerStep;
              break;
            }
          }
          if (parentProducer >= 0) break;
        }
      }
      if (parentSlot < 0 || outputSlot < 0 || output == nullptr || parent == nullptr ||
          output != parent || parent->isView() || parent->dataBuffer() == nullptr ||
          slotOwnership_[outputSlot].ownership != BufferOwnership::VIEW_OF_SLOT ||
          slotOwnership_[outputSlot].parentSlotIdx != parentSlot ||
          slotOwnership_[parentSlot].ownership != BufferOwnership::SLOT_OWNED ||
          rehomedSegmentOutputSlots.count(parentSlot) == 0 ||
          parentProducer < seg.def.startSlot || parentProducer > seg.def.endSlot) {
        return planFailure(
            "DSP capture rehome only supports an exact in-place alias of an owned "
            "output in the same segment: step=%d outputSlot=%d parentSlot=%d",
            s, outputSlot, parentSlot);
      }
      rehomedInPlaceParentSlots.emplace(outputSlot, parentSlot);
    }
  }

  // Every unique input publication consumed by the segment, in slot order, from
  // its wiring. A plan's wiring is fixed once compiled, so the list is built once
  // per segment range rather than on every call; the batched GEMM group table is
  // the one other input, and rebuilding that table drops these lists. Internal
  // publications use their non-negative output-slot index; external inputs keep
  // their normal negative encoding -(externalIndex + 1). Absent publications are
  // skipped in the loop.
  auto cachedSources = segmentInputSources_.find(segmentKey);
  if (cachedSources == segmentInputSources_.end()) {
    std::unordered_set<int> unique;
    std::vector<int> ordered;
    auto addSlotInputs = [&](const NativeSlot& slot) {
      for (int i = 0; i < slot.wiring.numInputs; i++) {
        const int srcIdx = slot.wiring.inputSourceIndices[i];
        if (srcIdx < totalOutputSlots_ && unique.insert(srcIdx).second) ordered.push_back(srcIdx);
      }
    };
    for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; s++) {
      addSlotInputs(slots_[s]);
      // A batched GEMM group computes every member at its trigger slot. Members in
      // later segments are therefore read here, through this segment's
      // publications, before their own segment is entered and stages them.
      const int groupIdx = s < static_cast<int>(slotToBatchedGemmGroup_.size())
          ? slotToBatchedGemmGroup_[s] : -1;
      if (groupIdx < 0 || groupIdx >= static_cast<int>(batchedGemmGroups_.size()) ||
          batchedGemmGroups_[groupIdx].triggerSlot != s) {
        continue;
      }
      for (const int memberSlot : batchedGemmGroups_[groupIdx].slotIndices) {
        if (memberSlot < 0 || memberSlot >= numSlots_) continue;
        if (memberSlot >= seg.def.startSlot && memberSlot <= seg.def.endSlot) continue;
        addSlotInputs(slots_[memberSlot]);
      }
    }
    cachedSources = segmentInputSources_.emplace(segmentKey, std::move(ordered)).first;
  }

  // A rehomed segment also stages all of its own warmed outputs into the
  // target-device staging table. Capture will overwrite them in graph order, but
  // it must not bake source-device addresses into the target graph. View and
  // in-place children are skipped below and rebuilt over their staged owner.
  std::vector<int> rehomeInputSources;
  if (seg.exec.captureRehomePending) {
    rehomeInputSources = cachedSources->second;
    std::unordered_set<int> listed(rehomeInputSources.begin(), rehomeInputSources.end());
    for (const int outputSlot : rehomedSegmentOutputSlots) {
      if (outputSlots_[outputSlot] != nullptr && listed.insert(outputSlot).second)
        rehomeInputSources.push_back(outputSlot);
    }
  }
  const std::vector<int>& inputSources =
      seg.exec.captureRehomePending ? rehomeInputSources : cachedSources->second;

  if (residentSources_.size() != static_cast<size_t>(std::max(0, totalOutputSlots_)))
    residentSources_.assign(static_cast<size_t>(std::max(0, totalOutputSlots_)), ResidentSource{});
  if (residentExternalSources_.size() != static_cast<size_t>(std::max(0, numExternalInputs)))
    residentExternalSources_.assign(static_cast<size_t>(std::max(0, numExternalInputs)), ResidentSource{});
  auto residentEntry = [&](bool external, int index) -> ResidentSource& {
    return external ? residentExternalSources_[index] : residentSources_[index];
  };

  // Producer of each output slot: the first step publishing it, and the first
  // placement hint among its publishers. Indexed once per call (and again after a
  // capacity shift rewrites placement); a per-input walk over every slot made this
  // boundary quadratic in plan size on each frozen replay.
  std::vector<int> outputProducerStep;
  std::vector<int> outputProducerDevice;
  auto indexOutputProducers = [&]() {
    outputProducerStep.assign(totalOutputSlots_, -1);
    outputProducerDevice.assign(totalOutputSlots_, -1);
    for (int s = 0; s < numSlots_; s++) {
      const NativeSlot& srcSlot = slots_[s];
      for (int o = 0; o < srcSlot.wiring.numOutputs; o++) {
        const int outputSlot = srcSlot.wiring.outputSlotIndices[o];
        if (outputSlot < 0 || outputSlot >= totalOutputSlots_) continue;
        if (outputProducerStep[outputSlot] < 0) outputProducerStep[outputSlot] = s;
        if (outputProducerDevice[outputSlot] < 0)
          outputProducerDevice[outputSlot] = srcSlot.targetDeviceId;
      }
    }
  };

  int migrated = 0;
  std::unordered_set<int> attemptedDevices;
  for (size_t inputIndex = 0; inputIndex < inputSources.size(); ++inputIndex) {
    const int sourceIdx = inputSources[inputIndex];
    if (seg.exec.captureRehomePending &&
        (rehomedViewParentSlots.count(sourceIdx) > 0 ||
         rehomedInPlaceParentSlots.count(sourceIdx) > 0)) {
      continue;  // Rebuilt over the staged owner after all owner copies complete.
    }
    const bool externalSource = sourceIdx < 0;
    const int slotIdx = externalSource ? -1 : sourceIdx;
    const int externalInputIdx = externalSource ? -(sourceIdx + 1) : -1;
    NDArray* arr = planSourceArray(sourceIdx, externalInputs, numExternalInputs, outputSlots_, totalOutputSlots_);
    if (arr == nullptr || arr->isEmpty()) continue;

    // Check if this array's device data is on a different device
    auto* db = arr->dataBuffer();
    if (db == nullptr) continue;

    // During a capture-time rehome, device-managed external state/weights keep
    // their caller-owned address. Do not route them through the generic copy
    // path (which is not valid for every packed/FLOAT8 storage contract). They
    // may remain remote only when peer access or unified memory makes that
    // exact pointer addressable from the target device.
    if (seg.exec.captureRehomePending && externalSource &&
        isDeviceManagedExternalInput(externalInputIdx, arr)) {
      const Residency residency = platformResidency(db->special());
      if (residency.kind == ResidencyKind::MANAGED) continue;
      if (residency.kind == ResidencyKind::DEVICE && residency.device == targetDevice) continue;
      const int sourceDevice = residency.kind == ResidencyKind::DEVICE ? residency.device : -1;
      const bool peer = sourceDevice >= 0 && isPeerAccessSupported(sourceDevice, targetDevice);
      if (peer) continue;
      return planFailure(
          "DSP capture rehome cannot access device-managed external input: "
          "external=%d sourceDevice=%d targetDevice=%d residency=%d peer=%d",
          externalInputIdx, sourceDevice, targetDevice,
          static_cast<int>(residency.kind), static_cast<int>(peer));
    }

    // Writable externals whose storage lives on another device need a stable,
    // bidirectional replica, not a disposable input copy: the replica keeps the
    // caller's storage size, layout and offset, so cleanup writes it back over the
    // same bytes, and the copy is event-ordered instead of host-staged. Reuse the
    // existing per-device staging owners (including their release/accounting
    // lifecycle), but keep these state inputs out of ordinary input-only staging.
    // Every writable external is device-managed: on its own device the live buffer
    // is the source of truth and is consumed in place, so only a consumer on
    // another device replicates it.
    if (externalSource && externalInputIsVariable_[externalInputIdx] &&
        !externalInputIsPlaceholder_[externalInputIdx] &&
        db->deviceId() != targetDevice) {
      NDArray** stateBuffers = nullptr;
      if (targetDevice == 0) {
        stateBuffers = placeholderStagingBuffers_;
      } else {
        auto it = deviceStagingBuffers_.find(targetDevice);
        if (it != deviceStagingBuffers_.end()) stateBuffers = it->second.data();
      }
      NDArray* state = stateBuffers != nullptr ? stateBuffers[externalInputIdx] : nullptr;
      const int savedDevice = dspGetCurrentDevice();
      try {
        // Publish the producer's writes, including any earlier transfer into the
        // caller buffer, before the cross-device copy reads them.
        const int sourceDevice = db->deviceId();
        if (sourceDevice < 0 || activeExecutionContext() == nullptr)
          throw std::runtime_error("writable external has no producer device/context");
        if (!selectDevice(sourceDevice))
          throw std::runtime_error("cannot bind producer device: " + lastDispatchError());
        platformPublishProducerWrites(db, sourceDevice, primaryProducers);
        if (!selectDevice(targetDevice))
          throw std::runtime_error("cannot bind target device: " + lastDispatchError());
        if (stateBuffers == nullptr) {
          if (targetDevice == 0) {
            placeholderStagingBuffers_ = new NDArray*[numExternalInputs_]();
            stateBuffers = placeholderStagingBuffers_;
          } else {
            auto& buffers = deviceStagingBuffers_[targetDevice];
            buffers.resize(numExternalInputs_, nullptr);
            stateBuffers = buffers.data();
          }
        }
        if (state == nullptr) {
          // Preserve the backing layout and offset, not just the logical shape:
          // offset views and quantized caches can have storage outside lengthOf().
          auto* storage = new DataBuffer(db->getLenInBytes(), arr->dataType(), nullptr, false);
          try {
            // Built with the input's real descriptor and offset, so the constructor's span check
            // (ShapeUtils::viewSpanRejection) sees the layout the staging serves: a dense stand-in at
            // arr->offset() can overrun storage the real strides fit (a negative stride, padding).
            // The staging array owns the storage.
            state = new NDArray(storage, arr->shapeInfo(), LaunchContext::defaultContext(), arr->offset(),
                                /*ownsBuffer=*/true);
          } catch (...) {
            if (state != nullptr) delete state;
            else delete storage;
            throw;
          }
          stateBuffers[externalInputIdx] = state;
        }
        // The storage contract is the layout (rank, shape, strides, dtype, order,
        // emptiness), not the legacy element-wise-stride word: an op's output fed
        // back here differs from a fresh array only there and shares the plan.
        const LongType* stateShape = state->shapeInfo();
        const LongType* inputShape = arr->shapeInfo();
        const bool sameLayout = shape::haveSameShapeAndStrides(stateShape, inputShape) &&
                                ArrayOptions::dataType(stateShape) == ArrayOptions::dataType(inputShape) &&
                                shape::order(stateShape) == shape::order(inputShape) &&
                                shape::isEmptyConst(stateShape) == shape::isEmptyConst(inputShape);
        if (state->dataBuffer()->getLenInBytes() != db->getLenInBytes() ||
            state->offset() != arr->offset() || !sameLayout) {
          throw std::runtime_error("writable external changed storage contract within a plan lease");
        }
        // The replica already holds the caller's bytes when neither side was
        // written since they were last made equal (the previous write-back):
        // the copy would move identical bytes, so a steady decode copies KV
        // state in once and afterwards only writes it back. Content versions,
        // not addresses, prove it (DataBuffer::contentGeneration/lastWriteTick).
        const uint64_t replicaKey = (static_cast<uint64_t>(static_cast<uint32_t>(targetDevice)) << 32) |
                                    static_cast<uint32_t>(externalInputIdx);
        DataBuffer* replicaDb = state->dataBuffer();
        auto inSync = stateReplicaInSync_.find(replicaKey);
        const bool replicaCurrent = inSync != stateReplicaInSync_.end() &&
            inSync->second.caller == db &&
            inSync->second.callerGeneration == db->contentGeneration() &&
            inSync->second.callerWriteTick == db->lastWriteTick() &&
            inSync->second.replica == replicaDb &&
            inSync->second.replicaGeneration == replicaDb->contentGeneration() &&
            inSync->second.replicaWriteTick == replicaDb->lastWriteTick();
        if (!replicaCurrent) {
          if (inSync != stateReplicaInSync_.end()) stateReplicaInSync_.erase(inSync);
          // DataBuffer::memcpy handles peer/non-peer transfers and publishes a
          // destination write event; no source migration or host round trip here.
          {
            // This is a cross-stream transfer boundary, not an op on the DSP
            // stream. Allow DataBuffer to publish its normal completion event.
            DspStreamGuard transferScope(nullptr);
            DataBuffer::memcpy(replicaDb, db, 0, 0, db->getNumElements());
          }
          noteStateCopy(static_cast<uint64_t>(db->getLenInBytes()));
        } else {
          DSP_DIAG(MULTI_DEVICE,
                   "STATE_REPLICA[%d]: copy-in skipped - caller and device %d replica unchanged "
                   "since write-back (%lld bytes)",
                   externalInputIdx, targetDevice, static_cast<long long>(db->getLenInBytes()));
        }
        platformOrderTargetReaders(state->dataBuffer());
        MigratedInput mi;
        mi.outputSlotIdx = -1;
        mi.original = arr;
        mi.migrated = state;
        mi.targetDevice = targetDevice;
        mi.externalInputTable = externalInputs;
        mi.externalInputIdx = externalInputIdx;
        // Only a segment holding one of the external's in-place writer slots
        // produces bytes the caller lacks; a reader's replica is not returned.
        mi.segmentWritesState = false;
        if (externalInputIdx < static_cast<int>(externalInPlaceWriterSlots_.size())) {
          for (int writer : externalInPlaceWriterSlots_[externalInputIdx]) {
            if (writer >= seg.def.startSlot && writer <= seg.def.endSlot) {
              mi.segmentWritesState = true;
              break;
            }
          }
        }
        migratedInputs_.push_back(mi);
        externalInputs[externalInputIdx] = state;
        // Pre-replay sync can reuse its already-synchronized table on this
        // device. Managed state bypasses ordinary staging, so publish the
        // same replica there rather than letting dedup restore caller storage.
        if (effectiveExternals_ != nullptr) effectiveExternals_[externalInputIdx] = state;
      } catch (const std::exception& error) {
        restoreDevice(savedDevice);
        const char* extName = externalInputIdx < static_cast<int>(externalInputNames_.size())
                                  ? externalInputNames_[externalInputIdx].c_str() : "?";
        return planFailure("DSP writable external migration failed: ext=%d '%s' "
                           "isVariable=%d isPlaceholder=%d targetDevice=%d: %s",
                           externalInputIdx, extName,
                           externalInputIdx < static_cast<int>(externalInputIsVariable_.size())
                               ? static_cast<int>(externalInputIsVariable_[externalInputIdx]) : -1,
                           externalInputIdx < static_cast<int>(externalInputIsPlaceholder_.size())
                               ? static_cast<int>(externalInputIsPlaceholder_[externalInputIdx]) : -1,
                           targetDevice, error.what());
      }
      restoreDevice(savedDevice);
      continue;
    }

    // A source recorded resident on the target device at this allocation needs no
    // residency query. A rehome must stage even the host-resident sources a record
    // admits, so it skips the record.
    if (!seg.exec.captureRehomePending) {
      const ResidentSource& resident = residentEntry(externalSource, externalSource ? externalInputIdx : slotIdx);
      if (resident.array == arr && resident.buffer == db && resident.devicePointer == db->special() &&
          resident.bufferDevice == db->deviceId() && resident.targetDevice == targetDevice) {
        continue;  // Proven same-device resident at this allocation.
      }
    }

    // The array may be on a different device. Find which device produced this
    // output by checking the source slot's targetDeviceId; residency below
    // corrects a stale plan hint.
    int sourceDevice = externalSource ? db->deviceId() : -1;
    int producerStep = -1;
    if (!externalSource) {
      if (outputProducerStep.empty()) indexOutputProducers();
      producerStep = outputProducerStep[slotIdx];
      sourceDevice = outputProducerDevice[slotIdx];
    }

    if (sourceDevice < 0) {
      // External or auto - use the current active device, not hardcoded 0
      sourceDevice = std::max(0, dspGetCurrentDevice());
    }

    // A frozen constant output never changes while its producer's generation,
    // DataBuffer and device address are unchanged (in-place fusion over it is
    // disabled), so the copy made from exactly that source is still current.
    // Publish it without another cross-device transfer.
    const bool frozenSource = !externalSource && !seg.exec.captureRehomePending &&
        producerStep >= 0 && slots_[producerStep].frozenConstantSlot() &&
        !arr->isView() && arr->offset() == 0;
    if (frozenSource) {
      const uint64_t frozenKey = (static_cast<uint64_t>(targetDevice) << 32) |
                                 static_cast<uint32_t>(sourceIdx);
      auto record = frozenMigrationSources_.find(frozenKey);
      auto cached = migrationBuffers_.find(frozenKey);
      NDArray* copy = cached != migrationBuffers_.end() ? cached->second : nullptr;
      const size_t sourceBytes = static_cast<size_t>(arr->lengthOf()) * arr->sizeOfT();
      if (record != frozenMigrationSources_.end() && copy != nullptr &&
          record->second.copy == copy && record->second.source == db &&
          record->second.sourceSpecial != nullptr &&
          record->second.sourceSpecial == db->special() &&
          record->second.producerGeneration == slots_[producerStep].generation() &&
          copy->dataBuffer() != nullptr && copy->dataBuffer()->isValid() &&
          !copy->dataBuffer()->isClosed() && copy->dataBuffer()->deviceId() == targetDevice &&
          copy->dataType() == arr->dataType() && copy->ordering() == arr->ordering() &&
          copy->offset() == 0 && copy->dataBuffer()->getLenInBytes() >= sourceBytes &&
          shape::strideDescendingCAscendingF(copy->shapeInfo()) &&
          shape::equalsSoft(copy->shapeInfo(), arr->shapeInfo())) {
        DSP_DIAG(MULTI_DEVICE,
                 "migrateSlotInputsToTargetDevice: reused frozen slot=%d producer=%d "
                 "dev%d->dev%d bytes=%zu",
                 slotIdx, producerStep, sourceDevice, targetDevice, sourceBytes);
        MigratedInput mi;
        mi.outputSlotIdx = slotIdx;
        mi.original = arr;
        mi.migrated = copy;
        mi.retained = true;
        mi.targetDevice = targetDevice;
        migratedInputs_.push_back(mi);
        outputSlots_[slotIdx] = copy;
        migrated++;
        continue;
      }
    }

    // Automatic shape preparation publishes metadata-only wrappers. Internal
    // producer/consumer edges on this segment's own device need no migration and
    // acquire their real payload when the producer executes below. Do not reject
    // those wrappers merely because migration inspected them before execution.
    void* originalDev = (arr->dataBuffer() != nullptr) ? arr->dataBuffer()->special() : nullptr;
    const bool rehomedSegmentOutput = seg.exec.captureRehomePending && !externalSource &&
        rehomedSegmentOutputSlots.count(slotIdx) > 0;
    if (!externalSource && !rehomedSegmentOutput && originalDev == nullptr &&
        sourceDevice == targetDevice) {
      DSP_DIAG(MULTI_DEVICE,
               "migrateSlotInputsToTargetDevice: defer same-device metadata-only "
               "slot=%d device=%d",
               slotIdx, targetDevice);
      continue;
    }

    // Slot placement is a plan hint, not authoritative pointer metadata. Validate the
    // original allocation before materializing a view so a stale slot device cannot make
    // the materialization allocate the temporary on the wrong device.
    const Residency originalResidency = platformResidency(originalDev);
    // Device memory is located by its pointer. Host-resident memory - pinned host or
    // CPU-preferred managed memory from pool failover, or a buffer whose special side
    // was never allocated - is located by its DataBuffer device tag: consumers compare
    // that tag, not the pointer kind, before migrating the caller's buffer. On its own
    // tag it is therefore read in place, exactly as outside DSP (a copy there would
    // also detach writable state from the caller). Any other device gets a retained
    // copy through the common path below.
    const bool sourceOnDevice =
        originalDev != nullptr && originalResidency.kind == ResidencyKind::DEVICE;
    const int residentDevice = sourceOnDevice ? originalResidency.device : db->deviceId();
    if (!sourceOnDevice) {
      DSP_DIAG(MEMORY,
               "migrateSlotInputsToTargetDevice: host-resident source slot=%d external=%d "
               "metadataDevice=%d bufferDevice=%d targetDevice=%d ptr=%p residency=%d "
               "bytes=%lld",
               slotIdx, externalInputIdx, sourceDevice, residentDevice, targetDevice,
               originalDev, static_cast<int>(originalResidency.kind),
               static_cast<long long>(arr->lengthOf() * arr->sizeOfT()));
    }
    if (residentDevice >= 0 && residentDevice != sourceDevice) {
      DSP_DIAG(MULTI_DEVICE,
               "migrateSlotInputsToTargetDevice: correcting stale source device slot=%d "
               "metadata=%d actual=%d hostResident=%d",
               slotIdx, sourceDevice, residentDevice, static_cast<int>(!sourceOnDevice));
      sourceDevice = residentDevice;
    }
    // A rehomed output still needs a device-local stage when it is host-resident.
    if (sourceDevice == targetDevice && (sourceOnDevice || !rehomedSegmentOutput)) {
      residentEntry(externalSource, externalSource ? externalInputIdx : slotIdx) =
          ResidentSource{arr, db, originalDev, db->deviceId(), targetDevice};
      continue;  // Same device, no migration needed
    }
    // Only a migration binds the source device; residency lookups above do not
    // depend on the bound device, so same-device inputs never switch devices.
    const int savedDevice = dspGetCurrentDevice();
    selectDevice(sourceDevice);
    // Without a special allocation the host copy holds the only bytes. A buffer with
    // neither has nothing to migrate; copying its fresh allocation would hand the
    // consumer uninitialized memory.
    if (originalDev == nullptr && !rehomedSegmentOutput &&
        (db->primary() == nullptr || !db->isPrimaryActual())) {
      DSP_DIAG(MEMORY,
               "migrateSlotInputsToTargetDevice: source has no current bytes slot=%d "
               "external=%d sourceDevice=%d targetDevice=%d",
               slotIdx, externalInputIdx, sourceDevice, targetDevice);
      restoreDevice(savedDevice);
      return planFailure(
          "DSP cross-device migration source has no current bytes: slot=%d external=%d "
          "sourceDevice=%d targetDevice=%d",
          slotIdx, externalInputIdx, sourceDevice, targetDevice);
    }

    // Order the source device's transfer stream after only this plan's producers
    // (not unrelated captures on that device). Device-side ordering: no host wait.
    const std::string producerError =
        platformOrderSourceProducers(sourceDevice, primaryProducers);
    if (!producerError.empty()) {
      restoreDevice(savedDevice);
      return planFailure("DSP migration producer ordering failed: slot=%d device=%d: %s",
                         slotIdx, sourceDevice, producerError.c_str());
    }
    // This boundary switches devices: a named target stream must not follow it
    // onto the source device. Transfer tokens resolve on each bound device.
    // A capacity shift ends the guard early (see below), hence the optional.
    std::optional<DspThreadState> migrationStreams;
    migrationStreams.emplace(platformTransferStream(), platformTransferStream(),
                             tl_graphExecutionActive, tl_dspReplayActive);
    NDArray* srcArr = arr;
    NDArray* srcMat = nullptr;
    // The copy below moves lengthOf() elements from the buffer base. A VIEW shares its
    // PARENT's DataBuffer, and an offset or non-dense stride layout neither starts at nor
    // fills that base, so a raw copy would silently corrupt the consumer on the target
    // device. Materialize such an input into a dense array (on the validated source
    // device, in its logical order) and migrate THAT. The temp is freed at segment
    // cleanup via a slot-less migratedInputs_ entry.
    const bool denseSource = !arr->isView() && arr->offset() == 0 &&
                             shape::strideDescendingCAscendingF(arr->shapeInfo());
    if (!denseSource) {
      try {
        srcMat = platformMaterializeDense(arr, arr->ordering());
      } catch (...) {
        srcMat = nullptr;
      }
      if (srcMat == nullptr) {
        DSP_DIAG(MEMORY,
                 "migrateSlotInputsToTargetDevice: view materialization failed slot=%d "
                 "sourceDevice=%d targetDevice=%d",
                 slotIdx, sourceDevice, targetDevice);
        restoreDevice(savedDevice);
        return planFailure(
            "DSP cross-device migration could not materialize view slot=%d "
            "from device %d to device %d",
            slotIdx, sourceDevice, targetDevice);
      }
      srcArr = srcMat;
    }
    std::vector<NDArray*> reads{srcArr};
    try {
      NDArray::prepareSpecialUse({}, reads);
    } catch (const std::exception& e) {
      // Allocation admission can reject a source whose bytes still live only on the
      // host. Report it through the status path so callers restore publications.
      DSP_DIAG(MEMORY,
               "migrateSlotInputsToTargetDevice: source preparation failed slot=%d external=%d "
               "sourceDevice=%d targetDevice=%d cause=%s",
               slotIdx, externalInputIdx, sourceDevice, targetDevice, e.what());
      if (srcMat != nullptr) delete srcMat;
      restoreDevice(savedDevice);
      return planFailure(
          "DSP cross-device migration source preparation failed: slot=%d external=%d "
          "sourceDevice=%d targetDevice=%d cause=%s",
          slotIdx, externalInputIdx, sourceDevice, targetDevice, e.what());
    }
    // Source-local coherence/materialization ran on the source transfer stream;
    // platformCopyAcrossDevices orders the copy after it with an event, so the
    // bytes are exposed to the target without a host wait.
    void* srcDev = (srcArr->dataBuffer() != nullptr) ? srcArr->dataBuffer()->special() : nullptr;

    // Validate the materialized pointer as well; this also protects against a context that
    // changes device while a view is being duplicated.
    if (srcDev == nullptr) {
      DSP_DIAG(MEMORY,
               "migrateSlotInputsToTargetDevice: source has no readable storage slot=%d "
               "external=%d sourceDevice=%d targetDevice=%d",
               slotIdx, externalInputIdx, sourceDevice, targetDevice);
      if (srcMat != nullptr) delete srcMat;
      restoreDevice(savedDevice);
      return planFailure(
          "DSP cross-device migration source has no readable storage: slot=%d external=%d "
          "sourceDevice=%d targetDevice=%d",
          slotIdx, externalInputIdx, sourceDevice, targetDevice);
    }
    // After coherence the special pointer holds the current bytes on either side of
    // the bus. Unregistered memory reports UNKNOWN; it is host memory too.
    const Residency srcResidency = platformResidency(srcDev);
    const bool copySourceOnDevice = srcResidency.kind == ResidencyKind::DEVICE;
    if (copySourceOnDevice && srcResidency.device != sourceDevice) {
      DSP_DIAG(MULTI_DEVICE,
               "migrateSlotInputsToTargetDevice: correcting stale materialized device "
               "slot=%d metadata=%d actual=%d",
               slotIdx, sourceDevice, srcResidency.device);
      sourceDevice = srcResidency.device;
      selectDevice(sourceDevice);
    }
    auto srcLength = srcArr->lengthOf();
    auto elementBytes = DataTypeUtils::sizeOf(srcArr->dataType());
    if (srcLength < 0 || elementBytes == 0 ||
        static_cast<unsigned long long>(srcLength) >
            static_cast<unsigned long long>(SIZE_MAX / elementBytes)) {
      DSP_DIAG(MEMORY,
               "migrateSlotInputsToTargetDevice: invalid transfer length slot=%d length=%lld "
               "elementBytes=%zu",
               slotIdx, static_cast<long long>(srcLength), elementBytes);
      if (srcMat != nullptr) delete srcMat;
      restoreDevice(savedDevice);
      return planFailure(
          "DSP cross-device migration computed an invalid transfer size: "
          "slot=%d length=%lld elementBytes=%zu",
          slotIdx, static_cast<long long>(srcLength), elementBytes);
    }
    const size_t srcLen = static_cast<size_t>(srcLength) * elementBytes;

    DSP_DIAG(MULTI_DEVICE,
             "migrateSlotInputsToTargetDevice: slot=%d dev%d->dev%d isView=%d rank=%d len=%lld",
             slotIdx, sourceDevice, targetDevice, (int)arr->isView(), arr->rankOf(),
             (long long)arr->lengthOf());

    selectDevice(targetDevice);
    const uint64_t migrationKey = (static_cast<uint64_t>(targetDevice) << 32) |
                                  static_cast<uint32_t>(sourceIdx);
    auto cachedCopy = migrationBuffers_.find(migrationKey);
    NDArray* previousCopy = cachedCopy != migrationBuffers_.end() ? cachedCopy->second : nullptr;
    const bool reusableCopy = previousCopy != nullptr && previousCopy->dataBuffer() != nullptr &&
        previousCopy->dataBuffer()->isValid() && !previousCopy->dataBuffer()->isClosed() &&
        previousCopy->dataBuffer()->deviceId() == targetDevice &&
        previousCopy->dataType() == srcArr->dataType() &&
        previousCopy->ordering() == srcArr->ordering() && previousCopy->offset() == 0 &&
        previousCopy->dataBuffer()->getLenInBytes() >= srcLen &&
        shape::strideDescendingCAscendingF(previousCopy->shapeInfo()) &&
        // The copy constructor normalizes dense strides (copyStrides=false).
        // Singleton-axis source strides need not equal that canonical layout.
        shape::equalsSoft(previousCopy->shapeInfo(), srcArr->shapeInfo());

    // A capture rehome needs a device-local stage, so a cached copy that failed over
    // to host memory cannot serve it. Elsewhere that copy stays in use like any other
    // failover allocation rather than being reallocated on every invocation.
    bool previousHostResident = false;
    if (reusableCopy && seg.exec.captureRehomePending) {
      previousHostResident =
          platformResidency(previousCopy->dataBuffer()->special()).kind != ResidencyKind::DEVICE;
    }
    const bool reuseCopy = reusableCopy && !previousHostResident;

    // Admission describes a NEW destination allocation: do not let an allocation
    // attempt turn into a later invalid-argument copy. Account for both
    // driver-visible free memory and reusable pool memory, then reject the
    // migration with a diagnosable status. A retained copy already owns its bytes,
    // so an invocation that reuses it asks neither the driver nor the pool.
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    size_t poolUsed = 0;
    size_t poolReusable = 0;
    int64_t deviceBudget = -1;
    bool counterAdmitted = true;
    bool deviceAdmitted = true;
    if (!reuseCopy) {
      const LongType deviceTotal = getDeviceTotalMemory(targetDevice);
      const bool memInfoKnown = deviceTotal > 0;
      const LongType deviceFree = memInfoKnown ? getDeviceFreeMemory(targetDevice) : 0;
      freeBytes = deviceFree > 0 ? static_cast<size_t>(deviceFree) : 0;
      totalBytes = memInfoKnown ? static_cast<size_t>(deviceTotal) : 0;
      size_t poolReserved = 0;
      try {
        LongType used = 0;
        LongType reserved = 0;
        getMemoryPoolStats(targetDevice, &used, &reserved);
        poolUsed = used > 0 ? static_cast<size_t>(used) : 0;
        poolReserved = reserved > 0 ? static_cast<size_t>(reserved) : 0;
      } catch (...) {
        safeSetErrorContext(1, "DSP input migration: failed to query target memory pool statistics");
        poolUsed = 0;
        poolReserved = 0;
      }
      poolReusable = poolReserved > poolUsed ? poolReserved - poolUsed : 0;
      size_t availableBytes = freeBytes;
      if (poolReusable <= SIZE_MAX - availableBytes) availableBytes += poolReusable;
      // Match DataBuffer::allocateSpecial live-byte admission. Driver capacity can exceed the
      // operator's device limit (e.g. a 2 GiB weight with only 765 MiB of cap remaining).
      auto& counter = memory::MemoryCounter::getInstance();
      counterAdmitted = counter.validateDevice(targetDevice, static_cast<LongType>(srcLen));
      // Mirror the device pool's per-process budget: past it, the pool serves a new
      // allocation from host-resident failover memory instead of this device.
#if !defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
      deviceBudget = Environment::getInstance().maxDeviceMemory();
#endif
      const bool budgetAdmitted = deviceBudget <= 0 || tl_graphExecutionActive ||
          !isMemoryPoolEnabled() ||
          (poolUsed <= static_cast<size_t>(deviceBudget) &&
           srcLen <= static_cast<size_t>(deviceBudget) - poolUsed);
      deviceAdmitted = counterAdmitted && budgetAdmitted &&
          (!memInfoKnown || availableBytes >= srcLen);
    }
    if (!deviceAdmitted) {
      DSP_DIAG(MEMORY,
               "migrateSlotInputsToTargetDevice: destination capacity rejected slot=%d "
               "sourceDevice=%d targetDevice=%d bytes=%zu free=%zu poolReusable=%zu total=%zu "
               "counterAdmitted=%d poolUsed=%zu budget=%lld",
               slotIdx, sourceDevice, targetDevice, srcLen, freeBytes, poolReusable, totalBytes,
               static_cast<int>(counterAdmitted), poolUsed, static_cast<long long>(deviceBudget));
      // Ordinary capacity shifts are only safe before the segment has executed:
      // warmed outputs and captured addresses require the capture-rehome protocol.
      const bool shiftAvailable = !seg.exec.captureRehomePending && executeCount_ == 0 &&
          !planLifecycle_.isInFrozenOrReplayState() && sourceDevice != targetDevice &&
          attemptedDevices.count(sourceDevice) == 0;
      if (!shiftAvailable && counterAdmitted && !seg.exec.captureRehomePending) {
        // Only the pool budget or driver free memory rejected the copy, and the segment
        // can no longer move. The allocation below then fails over to host-resident
        // memory tagged for this device, which its consumers read in place.
        DSP_DIAG(MEMORY,
                 "migrateSlotInputsToTargetDevice: capacity fallback slot=%d sourceDevice=%d "
                 "targetDevice=%d bytes=%zu - host-resident destination",
                 slotIdx, sourceDevice, targetDevice, srcLen);
      } else {
        if (srcMat != nullptr) delete srcMat;
        restoreDevice(savedDevice);
        if (seg.exec.captureRehomePending) {
          return planFailure(
              "DSP capture rehome input staging exceeded target-device capacity: "
              "slot=%d sourceDevice=%d targetDevice=%d bytes=%zu free=%zu "
              "poolReusable=%zu total=%zu",
              slotIdx, sourceDevice, targetDevice, srcLen, freeBytes,
              poolReusable, totalBytes);
        }
        if (!shiftAvailable) {
          return planFailure(
              "DSP migration capacity shift unavailable: slot=%d sourceDevice=%d "
              "targetDevice=%d bytes=%zu counterAdmitted=%d executionCount=%d",
              slotIdx, sourceDevice, targetDevice, srcLen, (int)counterAdmitted, executeCount_);
        }
        attemptedDevices.insert(sourceDevice);
        // End the migration stream guard before the segment binding is left and
        // rebound. Its destructor would otherwise run at `continue` and reinstall
        // the old device's segment stream over the rebind, so the segment would
        // launch on the new device with the old device's stream.
        migrationStreams.reset();
        // Restore all publications staged on the old device before changing TLS.
        // Inputs visited earlier must be checked again for the new target, including
        // inputs skipped because they were already local to the old target.
        platformCleanupMigratedInputs();
        // POLICY (device-shift react): the segment's device cannot hold this
        // input copy. The compute must move to where the data already lives.
        // Rebind the whole segment to the source device for this invocation and
        // every later one - the caller gets a transparent capacity-shift note.
        GraphSegment& mutableSeg = const_cast<GraphSegment&>(seg);
        for (int s = mutableSeg.def.startSlot;
             s <= mutableSeg.def.endSlot && s < numSlots_; s++) {
          slots_[s].targetDeviceId = sourceDevice;
        }
        dspBumpPlacementEpoch();
        outputProducerStep.clear();  // placement changed; re-index producer devices
        // Rebind THIS segment's stream/workspace TLS to the new device too, so
        // the immediate re-run below and all later invocations land correctly.
        platformRestoreSegmentDevice();
        if (!platformBindSegmentDevice(mutableSeg)) {
          return planFailure("DSP capacity shift could not bind segment [%d-%d] to device %d",
                             mutableSeg.def.startSlot, mutableSeg.def.endSlot, sourceDevice);
        }
        // The rebound segment launches on the new device's streams; its staged
        // inputs must publish to those consumers.
        consumerStream = dspGetExecutionStream();
        consumerGapStream = dspGetGapStream();
        DSP_DIAG(EXECUTE,
                 "CAPACITY_SHIFT_SEGMENT: seg[%d-%d] rebound from device %d to device %d "
                 "(destination full for %zu-byte input; input residency wins over plan hint)",
                 mutableSeg.def.startSlot, mutableSeg.def.endSlot,
                 targetDevice, sourceDevice, srcLen);
        targetDevice = sourceDevice;
        migrated = 0;
        inputIndex = static_cast<size_t>(-1);  // loop increment restarts at the first input
        continue;
      }
    }

    // The transfer fully overwrites a dense destination. Do not enqueue a
    // constructor memset on the context stream: the copy below need not use
    // that stream, so a late zero-fill could overwrite the fresh data.
    NDArray* copy = reuseCopy ? previousCopy : nullptr;
    try {
      if (copy == nullptr)
        copy = new NDArray(srcArr->shapeInfo(), srcArr->dataType(), /*copyStrides=*/true,
                           LaunchContext::defaultContext(), /*nullify=*/false);
    } catch (const std::exception& e) {
      const std::string cause = e.what();
      DSP_DIAG(MEMORY,
               "migrateSlotInputsToTargetDevice: destination allocation threw slot=%d "
               "targetDevice=%d bytes=%zu cause=%s",
               slotIdx, targetDevice, srcLen, cause.c_str());
      if (srcMat != nullptr) delete srcMat;
      restoreDevice(savedDevice);
      return planFailure(
          "DSP cross-device migration destination allocation threw: "
          "slot=%d device=%d bytes=%zu cause=%s",
          slotIdx, targetDevice, srcLen, cause.c_str());
    } catch (...) {
      DSP_DIAG(MEMORY,
               "migrateSlotInputsToTargetDevice: destination allocation threw slot=%d "
               "targetDevice=%d bytes=%zu free=%zu poolReusable=%zu",
               slotIdx, targetDevice, srcLen, freeBytes, poolReusable);
      if (srcMat != nullptr) delete srcMat;
      restoreDevice(savedDevice);
      return planFailure(
          "DSP cross-device migration destination allocation threw: "
          "slot=%d device=%d bytes=%zu free=%zu poolReusable=%zu",
          slotIdx, targetDevice, srcLen, freeBytes, poolReusable);
    }
    if (copy == nullptr) {
      if (srcMat != nullptr) delete srcMat;
      restoreDevice(savedDevice);
      return planFailure(
          "DSP cross-device migration destination allocation returned null: "
          "slot=%d device=%d bytes=%zu",
          slotIdx, targetDevice, srcLen);
    }

    std::vector<NDArray*> writes{copy};
    NDArray::prepareSpecialUse(writes, {});
    void* dstDev = copy->dataBuffer() != nullptr ? copy->dataBuffer()->special() : nullptr;
    const Residency dstResidency = platformResidency(dstDev);
    // Pool failover may serve a new copy from pinned host or CPU-preferred managed
    // memory. Consumers read it in place while its buffer is tagged for this device;
    // a capture rehome still requires a device-local stage.
    const bool dstOnTarget = dstResidency.kind == ResidencyKind::DEVICE &&
                             dstResidency.device == targetDevice;
    const bool dstHostResident =
        (dstResidency.kind == ResidencyKind::HOST || dstResidency.kind == ResidencyKind::MANAGED) &&
        copy->dataBuffer()->deviceId() == targetDevice && !seg.exec.captureRehomePending;
    if (dstDev == nullptr || (!dstOnTarget && !dstHostResident)) {
      DSP_DIAG(MEMORY,
               "migrateSlotInputsToTargetDevice: destination pointer validation failed slot=%d "
               "targetDevice=%d ptr=%p actualDevice=%d residency=%d bytes=%zu",
               slotIdx, targetDevice, dstDev, dstResidency.device,
               static_cast<int>(dstResidency.kind), srcLen);
      if (!reuseCopy) delete copy;
      if (srcMat != nullptr) delete srcMat;
      restoreDevice(savedDevice);
      return planFailure(
          "DSP cross-device migration rejected destination pointer: slot=%d "
          "ptr=%p targetDevice=%d actualDevice=%d residency=%d bytes=%zu",
          slotIdx, dstDev, targetDevice, dstResidency.device,
          static_cast<int>(dstResidency.kind), srcLen);
    }
    if (srcLen > 0) {
      DspCrossDeviceCopy transfer;
      transfer.destination = copy;
      transfer.source = srcArr;
      transfer.destinationDevice = targetDevice;
      transfer.sourceDevice = sourceDevice;
      transfer.destinationOnDevice = dstOnTarget;
      transfer.sourceOnDevice = copySourceOnDevice;
      transfer.bytes = srcLen;
      transfer.sourceMaterialized = srcMat != nullptr;
      transfer.boundedStaging = true;
      transfer.consumerStream = consumerStream;
      transfer.consumerGapStream = consumerGapStream;
      transfer.primary = primaryProducers;
      const std::string copyError = platformCopyAcrossDevices(transfer);
      if (!copyError.empty()) {
        DSP_DIAG(MULTI_DEVICE,
                 "migrateSlotInputsToTargetDevice: transfer failed srcDev=%d dstDev=%d "
                 "bytes=%zu err=%s",
                 sourceDevice, targetDevice, srcLen, copyError.c_str());
        if (!reuseCopy) delete copy;
        if (srcMat != nullptr) delete srcMat;
        restoreDevice(savedDevice);
        return planFailure(
            "DSP cross-device migration transfer failed: sourceDevice=%d "
            "targetDevice=%d bytes=%zu: %s",
            sourceDevice, targetDevice, srcLen, copyError.c_str());
      }
    }
    NDArray::registerSpecialUse(writes, reads);
    if (!reuseCopy) {
      migrationBuffers_[migrationKey] = copy;
      if (previousCopy != nullptr) {
        planOwnedArrays_.erase(previousCopy);
        deferredSlotDeletes_.push_back(previousCopy);
      }
    }
    if (frozenSource && srcMat == nullptr) {
      frozenMigrationSources_[migrationKey] =
          FrozenMigrationSource{copy, db, srcDev, slots_[producerStep].generation()};
    } else {
      frozenMigrationSources_.erase(migrationKey);
    }

    // Restore the caller's device. Leaving the thread on the secondary device
    // makes the next plan/request allocate on the wrong device and amplifies pool
    // retention across timed-out generations.
    restoreDevice(savedDevice);

    // Record migration and replace the exact publication table consumed by the
    // slot executor. mi.original is restored after the segment; the
    // materialized-view temp (if any) is a slot-less entry, just freed.
    MigratedInput mi;
    mi.outputSlotIdx = slotIdx;
    mi.original = arr;
    mi.migrated = copy;
    mi.retained = true;
    mi.targetDevice = targetDevice;
    mi.segmentOutput = rehomedSegmentOutputSlots.count(slotIdx) > 0;
    mi.externalInputTable = externalSource ? externalInputs : nullptr;
    mi.externalInputIdx = externalInputIdx;
    mi.newlyAllocated = !reuseCopy;
    migratedInputs_.push_back(mi);
    if (srcMat != nullptr) {
      MigratedInput tmp;
      tmp.outputSlotIdx = -1;
      tmp.original = nullptr;
      tmp.migrated = srcMat;
      migratedInputs_.push_back(tmp);
    }

    if (externalSource) {
      externalInputs[externalInputIdx] = copy;
      // Immutable weights also pass through staging without a D2D copy.
      // Keep cached dispatch publications aligned with the retained replica.
      if (effectiveExternals_ != nullptr && !externalInputIsPlaceholder_[externalInputIdx])
        effectiveExternals_[externalInputIdx] = copy;
    } else {
      outputSlots_[slotIdx] = copy;
    }
    migrated++;
  }

  if (seg.exec.captureRehomePending) {
    // Publish exact-wrapper in-place aliases only after their owner has been
    // staged. This is a slot publication, not a second allocation or migration
    // owner; rollback restores the original wrapper and the owner's migration
    // record remains solely responsible for retiring the staged buffer.
    for (const auto& [outputSlot, parentSlot] : rehomedInPlaceParentSlots) {
      NDArray* original = outputSlots_[outputSlot];
      NDArray* parent = outputSlots_[parentSlot];
      DataBuffer* parentBuffer = parent != nullptr ? parent->dataBuffer() : nullptr;
      if (original == nullptr || parent == nullptr || parent->isView() ||
          parentBuffer == nullptr || parentBuffer->deviceId() != targetDevice) {
        return planFailure(
            "DSP capture rehome lost exact in-place owner before publication: "
            "outputSlot=%d parentSlot=%d targetDevice=%d",
            outputSlot, parentSlot, targetDevice);
      }
      MigratedInput alias;
      alias.outputSlotIdx = outputSlot;
      alias.original = original;
      alias.migrated = parent;
      alias.targetDevice = targetDevice;
      alias.retained = true;
      alias.segmentOutput = true;
      alias.segmentInPlaceAlias = true;
      alias.aliasParentOutputSlotIdx = parentSlot;
      migratedInputs_.push_back(alias);
      outputSlots_[outputSlot] = parent;
      DSP_DIAG(MULTI_DEVICE,
               "CAPTURE_DEVICE_REHOME_INPLACE_ALIAS: outputSlot=%d ownerSlot=%d "
               "targetDevice=%d sharedWrapper=%p sharedBuffer=%p",
               outputSlot, parentSlot, targetDevice, (void*)parent,
               (void*)parentBuffer);
    }

    // Ownership records describe the source publications until rehome. Reset
    // this segment's relationships, then classify the staged owners before
    // rebuilding any child view wrappers against them.
    for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; s++) {
      const NativeSlot& slot = slots_[s];
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        const int outputSlot = slot.wiring.outputSlotIndices[o];
        if (outputSlot >= 0 && outputSlot < totalOutputSlots_ && slotOwnership_ != nullptr)
          resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, outputSlot);
      }
    }
    for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; s++) {
      const NativeSlot& slot = slots_[s];
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        const int outputSlot = slot.wiring.outputSlotIndices[o];
        if (outputSlot < 0 || outputSlot >= totalOutputSlots_ ||
            rehomedViewParentSlots.count(outputSlot) > 0 ||
            outputSlots_[outputSlot] == nullptr || slotOwnership_ == nullptr)
          continue;
        classifyAndUpdateOwnership(
            slotOwnership_[outputSlot], outputSlots_[outputSlot], outputSlot,
            nullptr, 0, outputSlots_, totalOutputSlots_, slotOwnership_);
      }
    }

    // Rebuild supported views only after their owners have been staged. This
    // preserves the zero-copy alias rather than migrating the view as a dense
    // array. Keep the original source wrapper in the transaction for rollback.
    std::vector<int> viewSlots;
    viewSlots.reserve(rehomedViewParentSlots.size());
    for (const auto& entry : rehomedViewParentSlots) viewSlots.push_back(entry.first);
    std::sort(viewSlots.begin(), viewSlots.end());
    for (const int viewSlot : viewSlots) {
      const int parentSlot = rehomedViewParentSlots.at(viewSlot);
      NDArray* originalView = rehomedViewOriginals.at(viewSlot);
      NDArray* parent = outputSlots_[parentSlot];
      DataBuffer* parentBuffer = parent != nullptr ? parent->dataBuffer() : nullptr;
      if (parentBuffer == nullptr || parent->isView() ||
          parentBuffer->deviceId() != targetDevice) {
        return planFailure(
            "DSP capture rehome lost its target owner before view rebuild: "
            "outputSlot=%d parentSlot=%d targetDevice=%d",
            viewSlot, parentSlot, targetDevice);
      }

      NDArray* targetView = nullptr;
      try {
        targetView = new NDArray(parentBuffer,
                                 const_cast<LongType*>(originalView->shapeInfo()),
                                 LaunchContext::defaultContext(), originalView->offset());
      } catch (const std::exception& error) {
        return planFailure(
            "DSP capture rehome could not rebuild output view %d over owner %d: %s",
            viewSlot, parentSlot, error.what());
      }
      if (targetView == nullptr || !targetView->isView() ||
          targetView->dataBuffer() != parentBuffer ||
          targetView->dataType() != originalView->dataType() ||
          targetView->offset() != originalView->offset() ||
          targetView->ordering() != originalView->ordering() ||
          !shape::equalsStrict(targetView->shapeInfo(), originalView->shapeInfo()) ||
          !shape::strideEquals(targetView->shapeInfo(), originalView->shapeInfo())) {
        if (targetView != nullptr) deferredSlotDeletes_.push_back(targetView);
        return planFailure(
            "DSP capture rehome could not preserve output-view layout: "
            "outputSlot=%d parentSlot=%d",
            viewSlot, parentSlot);
      }

      MigratedInput alias;
      alias.outputSlotIdx = viewSlot;
      alias.original = originalView;
      alias.migrated = targetView;
      alias.targetDevice = targetDevice;
      alias.retained = true;
      alias.segmentOutput = true;
      alias.segmentViewAlias = true;
      alias.aliasParentOutputSlotIdx = parentSlot;
      migratedInputs_.push_back(alias);
      writeOutputSlot(viewSlot, targetView, "view-op-install");
      // writeOutputSlot queues the source view for deferred deletion. It remains
      // the rollback publication until graph capture commits, so protect it from
      // the end-of-execution drain and keep its plan ownership intact.
      deferredSlotDeletes_.erase(
          std::remove(deferredSlotDeletes_.begin(), deferredSlotDeletes_.end(), originalView),
          deferredSlotDeletes_.end());
      planOwnedArrays_.insert(originalView);
      if (slotOwnership_ != nullptr) {
        classifyAndUpdateOwnership(
            slotOwnership_[viewSlot], targetView, viewSlot,
            nullptr, 0, outputSlots_, totalOutputSlots_, slotOwnership_);
      }
      DSP_DIAG(MULTI_DEVICE,
               "CAPTURE_DEVICE_REHOME_VIEW: outputSlot=%d ownerSlot=%d targetDevice=%d "
               "sourceWrapper=%p targetWrapper=%p sharedBuffer=%p",
               viewSlot, parentSlot, targetDevice, (void*)originalView,
               (void*)targetView, (void*)parentBuffer);
    }

    // This check runs before replay capture begins. Every materialized output
    // and rebuilt view publication must now resolve to the target device; no
    // source-device address may reach the target graph.
    for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; s++) {
      const NativeSlot& slot = slots_[s];
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        const int outputSlot = slot.wiring.outputSlotIndices[o];
        if (outputSlot < 0 || outputSlot >= totalOutputSlots_) continue;
        NDArray* output = outputSlots_[outputSlot];
        if (output == nullptr || output->isEmpty()) continue;
        if (rehomedInPlaceParentSlots.count(outputSlot) > 0) {
          const int parentSlot = rehomedInPlaceParentSlots.at(outputSlot);
          NDArray* parent = outputSlots_[parentSlot];
          auto alias = std::find_if(migratedInputs_.begin(), migratedInputs_.end(),
              [outputSlot, parentSlot](const MigratedInput& entry) {
                return entry.segmentInPlaceAlias && entry.outputSlotIdx == outputSlot &&
                    entry.aliasParentOutputSlotIdx == parentSlot;
              });
          if (alias == migratedInputs_.end() || !slot.isInPlaceFused() ||
              slot.inPlaceSourceSlot() != parentSlot || output != parent ||
              alias->migrated != parent || parent == nullptr || parent->isView() ||
              parent->dataBuffer() == nullptr ||
              parent->dataBuffer()->deviceId() != targetDevice) {
            return planFailure(
                "DSP capture rehome lost exact in-place alias before capture: "
                "outputSlot=%d parentSlot=%d targetDevice=%d",
                outputSlot, parentSlot, targetDevice);
          }
          continue;
        }
        if (rehomedViewParentSlots.count(outputSlot) > 0) {
          auto alias = std::find_if(migratedInputs_.begin(), migratedInputs_.end(),
              [outputSlot](const MigratedInput& entry) {
                return entry.segmentViewAlias && entry.outputSlotIdx == outputSlot;
              });
          NDArray* parent = outputSlots_[rehomedViewParentSlots.at(outputSlot)];
          if (alias == migratedInputs_.end() || !output->isView() || parent == nullptr ||
              parent->dataBuffer() == nullptr || output->dataBuffer() != parent->dataBuffer() ||
              parent->dataBuffer()->deviceId() != targetDevice) {
            return planFailure(
                "DSP capture rehome view lost its target alias before capture: "
                "outputSlot=%d parentSlot=%d targetDevice=%d",
                outputSlot, rehomedViewParentSlots.at(outputSlot), targetDevice);
          }
          continue;
        }
        DataBuffer* outputBuffer = output->dataBuffer();
        void* pointer = outputBuffer != nullptr ? outputBuffer->special() : nullptr;
        const Residency residency = platformResidency(pointer);
        if (outputBuffer == nullptr || residency.kind != ResidencyKind::DEVICE ||
            residency.device != targetDevice ||
            outputBuffer->deviceId() != targetDevice) {
          return planFailure(
              "DSP capture rehome rejected non-local segment output before capture: "
              "slot=%d outputSlot=%d targetDevice=%d actualDevice=%d residency=%d",
              s, outputSlot, targetDevice, residency.device,
              static_cast<int>(residency.kind));
        }
      }
    }
  }

  if (migrated > 0) {
    DSP_DIAG(EXECUTE, "NativeDSP::execute: migrated %d input arrays from device(s) to device %d "
             "for seg[%d-%d]",
             migrated, targetDevice, seg.def.startSlot, seg.def.endSlot);
  } else if (!seg.exec.captureRehomePending && planLifecycle_.pointersStable() &&
             migrationBuffers_.empty() && seg.exec.capturedSlotAddrHash != 0 &&
             seg.exec.capturedInputAddrKey != 0) {
    if (tl_steadyLocalSegments.size() >= 512) tl_steadyLocalSegments.clear();
    tl_steadyLocalSegments[steadyLookupKey] = {
        this, slots_, segmentKey, targetDevice, seg.exec.capturedSlotAddrHash,
        seg.exec.capturedInputAddrKey, numExternalInputs};
  }
  return Status::OK;
}

// ===============================================================================
// Migration cleanup: writeback, publication restore, capture-rehome commit/rollback
// ===============================================================================

void NativeDynamicShapePlan::platformCleanupMigratedInputs() {
  if (migratedInputs_.empty()) {
    for (auto& segment : segments_) {
      if (!segment.exec.captureRehomePending) continue;
      if (!segment.exec.captureRehomeCommitted) {
        const int sourceDevice = segment.exec.captureRehomeSourceDevice;
        if (sourceDevice >= 0) {
          for (int s = segment.def.startSlot;
               s <= segment.def.endSlot && s < numSlots_; s++) {
            slots_[s].targetDeviceId = sourceDevice;
          }
          dspBumpPlacementEpoch();
        }
        segment.exec.captureRehomeSourceDevice = -1;
        segment.exec.captureRehomeTargetDevice = -1;
      }
      segment.exec.captureRehomePending = false;
    }
    return;
  }

  // A rehome is still provisional until capture, launch, and post-capture
  // fixup have all committed. Writable state replicas from that transaction must
  // not be copied back to caller storage on rollback.
  std::unordered_set<int> uncommittedRehomeTargets;
  for (const auto& segment : segments_) {
    if (segment.exec.captureRehomePending && !segment.exec.captureRehomeCommitted &&
        segment.exec.captureRehomeTargetDevice >= 0) {
      uncommittedRehomeTargets.insert(segment.exec.captureRehomeTargetDevice);
    }
  }

  // Segment binding routes replay and gap kernels onto this stream. Retained
  // state uses event dependencies below, with no host barrier. Disposable and
  // reusable input copies are retired stream-ordered: their buffers record a
  // completion event on the segment stream, so the deferred owner drain frees
  // them (and the next step's migration overwrites a retained copy) only after
  // the segment's reads, without a host wait.
  void* segmentStream = dspGetExecutionStream();
  if (segmentStream == nullptr || dspStreamIsCapturing(segmentStream))
    THROW_EXCEPTION("migration cleanup requires an uncaptured segment stream");
  std::string syncError;
  for (const auto& mi : migratedInputs_) {
    if (mi.segmentViewAlias || mi.segmentInPlaceAlias || mi.migrated == nullptr) continue;
    const bool stateReplica = mi.externalInputIdx >= 0 &&
        externalInputIsVariable_[mi.externalInputIdx] &&
        !externalInputIsPlaceholder_[mi.externalInputIdx];
    const bool discardUncommittedRehomeState = stateReplica &&
        uncommittedRehomeTargets.count(mi.targetDevice) > 0;
    if (stateReplica && !discardUncommittedRehomeState) continue;
    const std::string retireError =
        platformRetireAfterStream(mi.migrated->dataBuffer(), segmentStream);
    if (!retireError.empty() && syncError.empty()) syncError = retireError;
  }

  std::exception_ptr writebackFailure;
  // Restore child publications before their backing owner entries. On rollback,
  // restoring source views and exact-wrapper publications first lets the owner
  // stage below become unshared and retire; committed views remain deferred.
  for (auto& mi : migratedInputs_) {
    if ((!mi.segmentViewAlias && !mi.segmentInPlaceAlias) ||
        outputSlots_ == nullptr || mi.outputSlotIdx < 0 ||
        mi.outputSlotIdx >= totalOutputSlots_) continue;
    NDArray* current = outputSlots_[mi.outputSlotIdx];
    if (mi.segmentInPlaceAlias) {
      // Child and owner are the same NDArray wrapper. The owner migration entry
      // alone controls allocation lifetime; this entry only restores the child
      // publication on rollback.
      if (!mi.persistOutput) {
        outputSlots_[mi.outputSlotIdx] = mi.original;
        if (current != nullptr && current != mi.original && current != mi.migrated) {
          planOwnedArrays_.erase(current);
          deferredSlotDeletes_.push_back(current);
        }
      }
      continue;
    }
    if (mi.persistOutput) {
      if (mi.original != nullptr && mi.original != current) {
        planOwnedArrays_.erase(mi.original);
        deferredSlotDeletes_.push_back(mi.original);
      }
      continue;
    }

    outputSlots_[mi.outputSlotIdx] = mi.original;
    if (mi.original != nullptr) {
      deferredSlotDeletes_.erase(
          std::remove(deferredSlotDeletes_.begin(), deferredSlotDeletes_.end(), mi.original),
          deferredSlotDeletes_.end());
      planOwnedArrays_.insert(mi.original);
    }
    auto retireCandidateWrapper = [&](NDArray* candidate) {
      if (candidate == nullptr || candidate == mi.original) return;
      planOwnedArrays_.erase(candidate);
      deferredSlotDeletes_.push_back(candidate);
    };
    retireCandidateWrapper(current);
    if (mi.migrated != current) retireCandidateWrapper(mi.migrated);
  }

  // Restore original arrays in the publication table. A consumer view can still
  // share a migrated owner's DataBuffer after this segment completes. Retire that
  // owner through the plan-level deferred queue so it stays alive until the view
  // is replaced; deleting it here leaves a dangling output-slot wrapper.
  for (auto& mi : migratedInputs_) {
    if (mi.segmentViewAlias || mi.segmentInPlaceAlias) continue;
    const bool stateReplica = mi.externalInputIdx >= 0 &&
        externalInputIsVariable_[mi.externalInputIdx] &&
        !externalInputIsPlaceholder_[mi.externalInputIdx];
    const bool discardUncommittedRehomeState = stateReplica &&
        uncommittedRehomeTargets.count(mi.targetDevice) > 0;
    const uint64_t replicaKey = stateReplica
        ? (static_cast<uint64_t>(static_cast<uint32_t>(mi.targetDevice)) << 32) |
              static_cast<uint32_t>(mi.externalInputIdx)
        : 0;
    if (stateReplica && !discardUncommittedRehomeState && syncError.empty()) {
      // Cleared until the write-back below proves both sides equal again.
      stateReplicaInSync_.erase(replicaKey);
      try {
        // Only writable state is returned; weights and ordinary feeds remain
        // input-only. The retained source survives this asynchronous copy, and
        // its destination event orders subsequent readers on any device.
        DspStreamGuard transferScope(nullptr);
        DataBuffer* callerDb = mi.original->dataBuffer();
        DataBuffer* replicaDb = mi.migrated->dataBuffer();
        // The segment's use of the replica (reads, and writes when it holds
        // a writer) is published on its stream: the next copy-in / write-back
        // touching the replica waits for it (WAR/RAW, GPU-ordered).
        replicaDb->recordSpecialWriteEvent(segmentStream);
        if (mi.segmentWritesState) {
          DataBuffer::memcpy(callerDb, replicaDb, 0, 0, callerDb->getNumElements());
          // Prevent the next replay from overwriting the retained replica while
          // the destination copy still reads it. Caller reads wait on the same
          // destination event through DataBuffer's normal coherence path.
          platformOrderStreamAfterWrite(callerDb, replicaDb, segmentStream);
          noteStateWriteback(static_cast<uint64_t>(callerDb->getLenInBytes()));
        } else {
          // Read-only consumer: the replica still equals the caller's bytes
          // it was copied from; there is nothing to return.
          DSP_DIAG(MULTI_DEVICE,
                   "STATE_REPLICA[%d]: write-back skipped - the consuming segment on device %d only reads it",
                   mi.externalInputIdx, mi.targetDevice);
        }
        // Both sides now hold the same bytes (stream-ordered); versions taken
        // after the copy's own write tick on the caller.
        StateReplicaVersion version;
        version.caller = callerDb;
        version.callerGeneration = callerDb->contentGeneration();
        version.callerWriteTick = callerDb->lastWriteTick();
        version.replica = replicaDb;
        version.replicaGeneration = replicaDb->contentGeneration();
        version.replicaWriteTick = replicaDb->lastWriteTick();
        stateReplicaInSync_[replicaKey] = version;
      } catch (...) {
        stateReplicaInSync_.erase(replicaKey);
        if (!writebackFailure) writebackFailure = std::current_exception();
      }
    } else if (stateReplica) {
      // The replica's writes were discarded (rollback) or not returned
      // (failed sync): it no longer matches the caller.
      stateReplicaInSync_.erase(replicaKey);
    }
    if (outputSlots_ != nullptr && mi.outputSlotIdx >= 0 && mi.outputSlotIdx < totalOutputSlots_) {
      if (mi.persistOutput) {
        // Keep the wrapper published by the captured segment when it aliases
        // the validated staged DataBuffer; never restore its source warmup wrapper.
        NDArray* current = outputSlots_[mi.outputSlotIdx];
        if (current == nullptr || current == mi.original) {
          outputSlots_[mi.outputSlotIdx] = mi.migrated;
          current = mi.migrated;
        }
        if (mi.segmentOutput && mi.migrated != nullptr) {
          const uint64_t key = (static_cast<uint64_t>(mi.targetDevice) << 32) |
                               static_cast<uint32_t>(mi.outputSlotIdx);
          auto cached = migrationBuffers_.find(key);
          if (current == mi.migrated) {
            // The exact staged wrapper is now the output publication, so
            // transfer it from the migration cache to normal slot ownership.
            if (cached != migrationBuffers_.end() && cached->second == mi.migrated) {
              migrationBuffers_.erase(cached);
              frozenMigrationSources_.erase(key);
            }
            planOwnedArrays_.insert(mi.migrated);
          } else if (cached == migrationBuffers_.end() ||
                     cached->second != mi.migrated) {
            // A distinct capture wrapper shares this DataBuffer. Keep the
            // staged wrapper as its plan-owned backing owner.
            planOwnedArrays_.insert(mi.migrated);
          }
        }
        if (mi.original != nullptr && mi.original != current &&
            planOwnedArrays_.count(mi.original) > 0 &&
            !isSlotArrayShared(mi.original, mi.outputSlotIdx)) {
          planOwnedArrays_.erase(mi.original);
          deferredSlotDeletes_.push_back(mi.original);
          DSP_DIAG(MEMORY,
                   "platformCleanupMigratedInputs: retired rehomed source output "
                   "slot=%d owner=%p targetDevice=%d",
                   mi.outputSlotIdx, (void*)mi.original, mi.targetDevice);
        }
      } else {
        NDArray* current = outputSlots_[mi.outputSlotIdx];
        outputSlots_[mi.outputSlotIdx] = mi.original;
        // Capture may have regenerated a wrapper during target execution. Restore
        // the source publication and retire any distinct candidate wrapper after
        // graph teardown; deferred cleanup destroys views before owner buffers.
        if (mi.segmentOutput && current != nullptr && current != mi.original &&
            current != mi.migrated) {
          planOwnedArrays_.erase(current);
          deferredSlotDeletes_.push_back(current);
        }
      }
    }
    if (mi.externalInputTable != nullptr && mi.externalInputIdx >= 0) {
      mi.externalInputTable[mi.externalInputIdx] = mi.original;
      if (effectiveExternals_ != nullptr &&
          effectiveExternals_[mi.externalInputIdx] == mi.migrated) {
        effectiveExternals_[mi.externalInputIdx] = mi.original;
      }
    }
    if (mi.segmentOutput && !mi.persistOutput && mi.newlyAllocated &&
        mi.migrated != nullptr && !isSlotArrayShared(mi.migrated, mi.outputSlotIdx)) {
      // A failed rehome has no graph that can use this newly-created target
      // output wrapper. Reused migration-cache entries are left alone; newly
      // allocated stages are removed from the cache and retired after the full
      // segment/plan traversal, never deleted inline.
      const uint64_t key = (static_cast<uint64_t>(mi.targetDevice) << 32) |
                           static_cast<uint32_t>(mi.outputSlotIdx);
      auto cached = migrationBuffers_.find(key);
      if (cached != migrationBuffers_.end() && cached->second == mi.migrated) {
        migrationBuffers_.erase(cached);
        frozenMigrationSources_.erase(key);
      }
      planOwnedArrays_.erase(mi.migrated);
      deferredSlotDeletes_.push_back(mi.migrated);
      DSP_DIAG(MEMORY,
               "platformCleanupMigratedInputs: retired failed rehome output stage "
               "slot=%d owner=%p targetDevice=%d",
               mi.outputSlotIdx, (void*)mi.migrated, mi.targetDevice);
      mi.migrated = nullptr;
    }
    if (mi.migrated != nullptr && !stateReplica && !mi.retained) {
      // Slot replacement may already have queued this same wrapper. Deleting
      // it inline leaves a stale entry in deferredSlotDeletes_, which can then
      // mistake reused allocator storage for an NDArray. Transfer retirement
      // to the single deduplicating drain for both aliased and unaliased copies.
      // The drain checks final slot aliases after all publications are restored
      // and destroys dependent views before their owning buffers.
      planOwnedArrays_.erase(mi.migrated);
      deferredSlotDeletes_.push_back(mi.migrated);
      DSP_DIAG(MULTI_DEVICE,
               "platformCleanupMigratedInputs: queued migration retirement owner=%p",
               (void*)mi.migrated);
      mi.migrated = nullptr;
    }
  }
  // On rollback, rebuild the complete segment ownership relation only after all
  // source publications are restored. This handles owner/view groups without
  // leaving either the parent viewRefCount or child parentSlot tied to staging.
  if (slotOwnership_ != nullptr) {
    for (const auto& segment : segments_) {
      if (!segment.exec.captureRehomePending || segment.exec.captureRehomeCommitted) continue;
      for (int s = segment.def.startSlot; s <= segment.def.endSlot && s < numSlots_; s++) {
        const NativeSlot& slot = slots_[s];
        for (int o = 0; o < slot.wiring.numOutputs; o++) {
          const int outputSlot = slot.wiring.outputSlotIndices[o];
          if (outputSlot >= 0 && outputSlot < totalOutputSlots_)
            resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, outputSlot);
        }
      }
      for (int s = segment.def.startSlot; s <= segment.def.endSlot && s < numSlots_; s++) {
        const NativeSlot& slot = slots_[s];
        for (int o = 0; o < slot.wiring.numOutputs; o++) {
          const int outputSlot = slot.wiring.outputSlotIndices[o];
          if (outputSlot < 0 || outputSlot >= totalOutputSlots_ ||
              outputSlots_[outputSlot] == nullptr) continue;
          classifyAndUpdateOwnership(
              slotOwnership_[outputSlot], outputSlots_[outputSlot], outputSlot,
              nullptr, 0, outputSlots_, totalOutputSlots_, slotOwnership_);
        }
      }
    }
  }
  migratedInputs_.clear();
  for (auto& segment : segments_) {
    if (!segment.exec.captureRehomePending) continue;
    if (!segment.exec.captureRehomeCommitted) {
      const int sourceDevice = segment.exec.captureRehomeSourceDevice;
      if (sourceDevice >= 0) {
        for (int s = segment.def.startSlot;
             s <= segment.def.endSlot && s < numSlots_; s++) {
          slots_[s].targetDeviceId = sourceDevice;
        }
        dspBumpPlacementEpoch();
      }
      segment.exec.captureRehomeSourceDevice = -1;
      segment.exec.captureRehomeTargetDevice = -1;
    }
    segment.exec.captureRehomePending = false;
  }
  if (writebackFailure) std::rethrow_exception(writebackFailure);
  if (!syncError.empty()) {
    const std::string message = "migration segment completion failed: " + syncError;
    THROW_EXCEPTION(message.c_str());
  }
}

// ===============================================================================
// Requested-output delivery to the plan's primary device (multi-device shard)
// ===============================================================================

NDArray* NativeDynamicShapePlan::platformGetOutputForDevice0(NDArray* arr, int slotIdx, int outputIdx) {
  using Residency = DspResidency;
  using ResidencyKind = DspResidency::Kind;
  // Fast path: no array, or array is empty - nothing to migrate.
  if (arr == nullptr || arr->isEmpty()) return arr;

  auto fail = [&](const char* operation, const std::string& detail) {
    char message[512];
    std::snprintf(message, sizeof(message),
                  "DSP output delivery failed: output=%d slot=%d %s: %s",
                  outputIdx, slotIdx, operation, detail.c_str());
    THROW_EXCEPTION(message);
  };

  // Placement is a plan, not allocation provenance: boundary materialization
  // and views can reside elsewhere. Never migrate a captured source merely to
  // make it agree with its producing slot's assigned device.
  auto* sourceBuffer = arr->dataBuffer();
  if (sourceBuffer == nullptr || !sourceBuffer->isValid()) {
    THROW_EXCEPTION("DSP output delivery failed: source buffer is invalid");
  }
  const int sourceDevice = sourceBuffer->deviceId();
  // Read before any device switch below. Requested outputs are delivered on the
  // plan's primary device: the device its caller executes on.
  const DspProducerStreams primaryProducers = platformPrimaryProducers();

  // Only independent primary-device outputs can be delivered directly. Views
  // must be detached even on one device: replacing their internal slot after
  // capture invalidates the producer address baked into replay kernels.
  // Check before querying/switching CUDA device: steady-state single-GPU plans
  // deliver dozens of outputs per step with zero device switches.
  const bool isView = arr->isView();
  if (primaryProducers.device >= 0 && sourceDevice == primaryProducers.device && !isView) {
    return arr;
  }

  const int callerDevice = dspGetCurrentDevice();
  if (callerDevice < 0) fail("get caller device", lastDispatchError());
  const int deliveryDevice = primaryProducers.device >= 0 ? primaryProducers.device : callerDevice;
  if (sourceDevice == deliveryDevice && !isView) {
    return arr;
  }

#if defined(SD_CUDA)
  // Same-device, same-stream view delivery fast path:
  // When the requested view lives on deliveryDevice == callerDevice and its
  // producer graph just executed on primaryProducers.execution (single stream,
  // no separate gap stream), detach into the reused delivery buffer directly on
  // primaryProducers.execution instead of bouncing through platformTransferStream
  // (cudaStreamPerThread) with cross-stream producer/reader events and
  // cudaPointerGetAttributes queries. Dense contiguous views (at offset 0 OR
  // offset > 0) copy via one async D2D cudaMemcpyAsync; strided views run
  // execTransformAny(Assign) directly on primaryProducers.execution.
  if (sourceDevice == deliveryDevice && callerDevice == deliveryDevice &&
      !arr->isS() && outputIdx >= 0 && outputIdx < numRequestedOutputs_ &&
      primaryProducers.device == deliveryDevice &&
      primaryProducers.execution != nullptr &&
      (primaryProducers.gap == nullptr || primaryProducers.gap == primaryProducers.execution) &&
      sourceBuffer->isSpecialActual() && sourceBuffer->special() != nullptr) {
    auto isDenseFast = [](NDArray* a) -> bool {
      if (a == nullptr || a->dataBuffer() == nullptr) return false;
      const LongType* si = a->shapeInfo();
      if (si == nullptr || shape::isEmptyConst(si)) return false;
      if (!shape::strideDescendingCAscendingF(const_cast<LongType*>(si))) return false;
      const int rank = shape::rank(si);
      if (rank > 0) {
        const LongType* sh = shape::shapeOf(si);
        const LongType* st = shape::stride(si);
        const char ord = shape::order(si);
        LongType expected = 1;
        if (ord == 'f') {
          for (int d = 0; d < rank; ++d) {
            if (sh[d] > 1) {
              if (st[d] != expected) return false;
              expected *= sh[d];
            }
          }
        } else {
          for (int d = rank - 1; d >= 0; --d) {
            if (sh[d] > 1) {
              if (st[d] != expected) return false;
              expected *= sh[d];
            }
          }
        }
      }
      const size_t elemSz = DataTypeUtils::sizeOf(a->dataType());
      const size_t logicalB = static_cast<size_t>(a->lengthOf()) * elemSz;
      const LongType elemOff = a->offset();
      if (elemOff < 0) return false;
      const size_t byteOff = static_cast<size_t>(elemOff) * elemSz;
      return byteOff <= a->dataBuffer()->getLenInBytes() &&
             logicalB <= a->dataBuffer()->getLenInBytes() - byteOff;
    };
    const bool denseView = isDenseFast(arr);
    const size_t elemSize = DataTypeUtils::sizeOf(arr->dataType());
    const size_t srcLen = static_cast<size_t>(arr->lengthOf()) * elemSize;
    if (outputDeliveryBuffers_.empty()) {
      outputDeliveryBuffers_.resize(numRequestedOutputs_, nullptr);
    }
    NDArray*& copy = outputDeliveryBuffers_[outputIdx];
    const bool reusable = copy != nullptr && copy->hasValidShapeInfo() &&
        copy->dataType() == arr->dataType() &&
        copy->offset() == 0 &&
        copy->dataBuffer() != nullptr && copy->dataBuffer()->isValid() &&
        copy->dataBuffer()->deviceId() == deliveryDevice &&
        copy->dataBuffer()->getLenInBytes() >= srcLen &&
        (denseView
             ? (copy->ordering() == arr->ordering() &&
                shape::haveSameShapeAndStrides(copy->shapeInfo(), arr->shapeInfo()))
             : (copy->ordering() == 'c' &&
                shape::shapeEquals(copy->shapeInfo(), arr->shapeInfo()) &&
                isDenseFast(copy)));
    if (!reusable) {
      delete copy;
      copy = nullptr;
      if (denseView) {
        copy = new NDArray(arr->shapeInfo(), arr->dataType(),
                           /*copyStrides=*/true, LaunchContext::defaultContext(),
                           /*nullify=*/false);
      } else {
        std::vector<LongType> sh(arr->shapeOf(), arr->shapeOf() + arr->rankOf());
        copy = new NDArray('c', sh, arr->dataType(), LaunchContext::defaultContext());
      }
    }
    DataBuffer* copyDb = copy->dataBuffer();
    void* dstDev = (copyDb != nullptr && copyDb->special() != nullptr) ? copyDb->special() : copy->specialBuffer();
    if (dstDev != nullptr) {
      auto execStream = reinterpret_cast<cudaStream_t>(primaryProducers.execution);
      if (denseView) {
        const char* srcPtr = static_cast<const char*>(sourceBuffer->special()) +
                             static_cast<size_t>(arr->offset()) * elemSize;
        const cudaError_t copyErr =
            cudaMemcpyAsync(dstDev, srcPtr, srcLen, cudaMemcpyDeviceToDevice, execStream);
        if (copyErr != cudaSuccess) {
          fail("same-stream view output copy", cudaGetErrorString(copyErr));
        }
        copyDb->writeSpecial();
      } else {
        DspThreadState sameStream(primaryProducers.execution, primaryProducers.execution,
                                  tl_graphExecutionActive, tl_dspReplayActive);
        NativeOpExecutioner::execTransformAny(
            LaunchContext::defaultContext(), transform::Assign,
            LegacyTensorArg::fromArray(arr), LegacyTensorArg::fromArray(copy), nullptr, false);
        copyDb->writeSpecial();
      }
      void* lcStream = dspGetLcDefaultStream();
      if (lcStream != nullptr && lcStream != primaryProducers.execution) {
        DspStreamGuard publishScope(nullptr);
        copyDb->recordSpecialWriteEvent(primaryProducers.execution);
        platformOrderTargetReaders(copyDb);
      }
      DSP_DIAG(MEMORY, "OUTPUT_DELIVERY: plan=%p output=%d array=%p bytes=%zu reused=%d sameStream=1 dense=%d",
               this, outputIdx, copy, srcLen, (int)reusable, (int)denseView);
      return copy;
    }
  }
#endif

  NDArray* materializedView = nullptr;
  int boundDevice = callerDevice;
  // Restore the temporary and caller device on allocation/copy throws too.
  // Delivery buffers themselves remain owned by the plan on every path.
  struct DeliveryScope {
    int device;
    int& bound;
    NDArray*& temporary;
    ~DeliveryScope() {
      delete temporary;
      if (bound != device) {
        if (!selectDevice(device)) {
          std::fprintf(stderr, "DSP output delivery device restore failed: %s\n",
                       lastDispatchError().c_str());
        } else {
          bound = device;
        }
      }
    }
  } deliveryScope{callerDevice, boundDevice, materializedView};
  auto ensureBoundDevice = [&](int targetDevice, const char* op) {
    if (boundDevice != targetDevice) {
      if (!selectDevice(targetDevice)) fail(op, lastDispatchError());
      boundDevice = targetDevice;
    }
  };
  auto restoreCallerDevice = [&]() {
    ensureBoundDevice(callerDevice, "restore caller device");
  };

  // Delivery can change devices. Do not carry the caller's device-specific
  // DSP/gap stream across those switches. The producer ordering boundary
  // below orders its writes before the delivery stream gathers a requested view.
  // The transfer stream token resolves on each bound device; restore on exit.
  DspThreadState deliveryStreams(platformTransferStream(), platformTransferStream(),
                                 tl_graphExecutionActive, tl_dspReplayActive);

  // 1. Switch to sourceDevice and order its transfer stream after the producers'
  // writes (device-side events, no host wait). Never drain the whole device
  // here: another plan may be capturing on it.
  ensureBoundDevice(sourceDevice, "bind producer device");
  const std::string producerError = platformOrderSourceProducers(sourceDevice, primaryProducers);
  if (!producerError.empty()) fail("order producer streams", producerError);
  {
    std::vector<NDArray*> reads{arr};
    NDArray::prepareSpecialUse({}, reads);
  }
  // Delivery-local coherence work runs on the transfer stream installed above;
  // platformCopyAcrossDevices orders the cross-device copy after it.

  // A view's logical elements may be contiguous (e.g. reshape/squeeze/slice) or
  // strided. Dense contiguous zero-offset views need no temporary materialization
  // at all; same-device offset/strided views materialize directly into the reused
  // delivery buffer (zero temporary GPU allocation, zero double copy, zero memory
  // pool generation churn). Cross-device strided/offset views still materialize
  // on their producer device before crossing the device boundary.
  auto isDenseContiguousLayout = [](NDArray* a) -> bool {
    if (a == nullptr || a->dataBuffer() == nullptr) return false;
    const LongType* si = a->shapeInfo();
    if (si == nullptr || shape::isEmptyConst(si)) return false;
    if (!shape::strideDescendingCAscendingF(const_cast<LongType*>(si))) return false;
    const int rank = shape::rank(si);
    if (rank > 0) {
      const LongType* shape = shape::shapeOf(si);
      const LongType* strides = shape::stride(si);
      const char order = shape::order(si);
      LongType expected = 1;
      if (order == 'f') {
        for (int d = 0; d < rank; ++d) {
          if (shape[d] > 1) {
            if (strides[d] != expected) return false;
            expected *= shape[d];
          }
        }
      } else {
        for (int d = rank - 1; d >= 0; --d) {
          if (shape[d] > 1) {
            if (strides[d] != expected) return false;
            expected *= shape[d];
          }
        }
      }
    }
    const size_t elemSize = DataTypeUtils::sizeOf(a->dataType());
    const size_t logicalBytes = static_cast<size_t>(a->lengthOf()) * elemSize;
    const LongType elemOffset = a->offset();
    if (elemOffset < 0) return false;
    const size_t byteOffset = static_cast<size_t>(elemOffset) * elemSize;
    return byteOffset <= a->dataBuffer()->getLenInBytes() &&
           logicalBytes <= a->dataBuffer()->getLenInBytes() - byteOffset;
  };

  const bool denseContiguous = !arr->isS() && isDenseContiguousLayout(arr);
  const bool denseAtZeroOffset = denseContiguous && arr->offset() == 0;

  if (sourceDevice == deliveryDevice && !arr->isS() && !denseAtZeroOffset) {
    if (outputIdx < 0 || outputIdx >= numRequestedOutputs_) {
      THROW_EXCEPTION("DSP output delivery failed: requested output index out of range");
    }
    if (outputDeliveryBuffers_.empty()) {
      outputDeliveryBuffers_.resize(numRequestedOutputs_, nullptr);
    }
    NDArray*& copy = outputDeliveryBuffers_[outputIdx];
    const size_t srcLen = static_cast<size_t>(arr->lengthOf()) *
                          DataTypeUtils::sizeOf(arr->dataType());
    const bool directOffsetD2D =
#if defined(SD_VULKAN)
        denseContiguous && arr->offset() > 0 &&
        arr->dataBuffer()->getDataType() == arr->dataType();
#else
        false;
#endif
    const bool reusable = copy != nullptr && copy->hasValidShapeInfo() &&
        copy->dataType() == arr->dataType() &&
        copy->offset() == 0 &&
        copy->dataBuffer() != nullptr && copy->dataBuffer()->isValid() &&
        copy->dataBuffer()->deviceId() == deliveryDevice &&
        copy->dataBuffer()->getLenInBytes() >= srcLen &&
        (directOffsetD2D
             ? (copy->ordering() == arr->ordering() &&
                shape::haveSameShapeAndStrides(copy->shapeInfo(), arr->shapeInfo()))
             : (copy->ordering() == 'c' &&
                shape::shapeEquals(copy->shapeInfo(), arr->shapeInfo()) &&
                isDenseContiguousLayout(copy)));
    if (!reusable) {
      delete copy;
      copy = nullptr;
      if (directOffsetD2D) {
        copy = new NDArray(arr->shapeInfo(), arr->dataType(),
                           /*copyStrides=*/true, LaunchContext::defaultContext(),
                           /*nullify=*/false);
      } else {
        std::vector<LongType> shape(arr->shapeOf(), arr->shapeOf() + arr->rankOf());
        copy = new NDArray('c', shape, arr->dataType(), LaunchContext::defaultContext());
      }
    }
    DSP_DIAG(MEMORY, "OUTPUT_DELIVERY: plan=%p output=%d array=%p bytes=%zu reused=%d",
             this, outputIdx, copy, srcLen, (int)reusable);
    if (directOffsetD2D) {
#if defined(SD_VULKAN)
      std::vector<NDArray*> writes{copy};
      NDArray::prepareSpecialUse(writes, {});
      copy->dataBuffer()->copyBufferFrom(*arr->dataBuffer(), srcLen, 0, arr->offset());
      platformOrderTargetReaders(copy->dataBuffer());
      std::vector<NDArray*> reads{arr};
      NDArray::registerSpecialUse(writes, reads);
#endif
    } else {
      std::vector<NDArray*> writes{copy};
      std::vector<NDArray*> reads{arr};
      NDArray::prepareSpecialUse(writes, reads);
      NativeOpExecutioner::execTransformAny(
          LaunchContext::defaultContext(), transform::Assign,
          LegacyTensorArg::fromArray(arr), LegacyTensorArg::fromArray(copy), nullptr, false);
      NDArray::registerSpecialUse(writes, reads);
      platformOrderTargetReaders(copy->dataBuffer());
    }
    restoreCallerDevice();
    return copy;
  }

  NDArray* sourceForCopy = arr;
  if (!denseAtZeroOffset) {
    materializedView = platformMaterializeDense(arr, 'c');
    if (materializedView == nullptr) {
      THROW_EXCEPTION("DSP output delivery failed: could not materialize source layout");
    }
    materializedView->syncToDevice();
    std::vector<NDArray*> reads{materializedView};
    NDArray::prepareSpecialUse({}, reads);
    // The materialization enqueues a gather on the source transfer stream. The
    // cross-device copy is event-ordered after it, and the copy records the
    // temporary's write event so its release at scope exit is stream-ordered
    // behind the transfer that reads it.
    sourceForCopy = materializedView;
  }

  // For materialized views the source is canonical C-order. Non-view outputs
  // retain their exact shape/stride layout as before.
  auto* db = sourceForCopy->dataBuffer();
  void* srcDev = (db != nullptr) ? db->special() : nullptr;
  const Residency sourceResidency = platformResidency(srcDev);
  DSP_DIAG(MULTI_DEVICE,
           "platformGetOutputForDevice0: output[%d] slotIdx=%d isView=%d layout-preserving copy "
           "dev%d->dev%d",
           outputIdx, slotIdx, (int)arr->isView(), sourceDevice, deliveryDevice);

  // 2. Reuse one delivery allocation per requested output in this native plan.
  // Context output pointers are borrowed: Java copies them into separate arrays
  // and never deletes these NDArrays. A fresh allocation per call leaked here.
  ensureBoundDevice(deliveryDevice, "bind delivery device");
  if (outputIdx < 0 || outputIdx >= numRequestedOutputs_) {
    THROW_EXCEPTION("DSP output delivery failed: requested output index out of range");
  }
  if (outputDeliveryBuffers_.empty()) {
    outputDeliveryBuffers_.resize(numRequestedOutputs_, nullptr);
  }
  NDArray*& copy = outputDeliveryBuffers_[outputIdx];
  const size_t srcLen = static_cast<size_t>(sourceForCopy->lengthOf()) *
                        DataTypeUtils::sizeOf(sourceForCopy->dataType());
  const bool reusable = copy != nullptr && copy->hasValidShapeInfo() &&
      copy->dataType() == sourceForCopy->dataType() &&
      copy->ordering() == sourceForCopy->ordering() &&
      shape::haveSameShapeAndStrides(copy->shapeInfo(), sourceForCopy->shapeInfo()) &&
      copy->dataBuffer() != nullptr && copy->dataBuffer()->isValid() &&
      copy->dataBuffer()->deviceId() == deliveryDevice &&
      copy->dataBuffer()->getLenInBytes() >= srcLen;
  if (!reusable) {
    // Retirement is stream-ordered behind the previous delivery's write event.
    // These are detached delivery copies, never captured producer buffers or aliases.
    delete copy;
    copy = nullptr;
    // Use the explicit-dtype overload: the convenience overload currently
    // drops nullify. Delivery is another full overwrite, not a zeroed tensor.
    copy = new NDArray(sourceForCopy->shapeInfo(), sourceForCopy->dataType(),
                       /*copyStrides=*/true, LaunchContext::defaultContext(),
                       /*nullify=*/false);
  }
  DSP_DIAG(MEMORY, "OUTPUT_DELIVERY: plan=%p output=%d array=%p bytes=%zu reused=%d",
           this, outputIdx, copy, srcLen, (int)reusable);
  {
    std::vector<NDArray*> writes{copy};
    NDArray::prepareSpecialUse(writes, {});
  }
  auto* copyDb = copy->dataBuffer();
  void* dstDev = (copyDb != nullptr) ? copyDb->special() : nullptr;

  // The empty case returned above, so srcLen > 0 here.
  if (srcDev == nullptr || dstDev == nullptr) {
    THROW_EXCEPTION("DSP output delivery failed: nonempty output has no device storage");
    return copy;
  }

  // 3. The source output remains plan-owned and may be recycled as soon as
  // this execute() returns. The copy is stream-ordered: the source device's
  // producer streams wait on the copy's completion event (WAR), so the next
  // replay cannot overwrite the producer allocation while the transfer still
  // reads it, and the primary streams wait on the delivery write event (RAW).
  DspCrossDeviceCopy transfer;
  transfer.destination = copy;
  transfer.source = sourceForCopy;
  transfer.destinationDevice = deliveryDevice;
  transfer.sourceDevice =
      sourceResidency.kind == ResidencyKind::DEVICE ? sourceResidency.device : sourceDevice;
  transfer.destinationOnDevice = platformResidency(dstDev).kind == ResidencyKind::DEVICE;
  transfer.sourceOnDevice = sourceResidency.kind == ResidencyKind::DEVICE;
  transfer.bytes = srcLen;
  transfer.sourceMaterialized = materializedView != nullptr;
  transfer.boundedStaging = false;
  transfer.consumerStream = primaryProducers.execution;
  transfer.consumerGapStream = primaryProducers.gap;
  transfer.primary = primaryProducers;
  const std::string copyError = platformCopyAcrossDevices(transfer);
  if (!copyError.empty()) fail("copy output to delivery device", copyError);
  std::vector<NDArray*> writes{copy};
  std::vector<NDArray*> reads{sourceForCopy};
  NDArray::registerSpecialUse(writes, reads);
  restoreCallerDevice();
  DSP_DIAG(MULTI_DEVICE,
           "platformGetOutputForDevice0: output[%d] slotIdx=%d migrated dev%d->dev%d "
           "bytes=%zu completed", outputIdx, slotIdx, sourceDevice, deliveryDevice, srcLen);
  // Borrowed until the next execution, intermediate release or plan destruction.
  // outputSlots_[slotIdx] is intentionally NOT changed: the plan keeps its
  // internal producer/view stable on its own device for later replay.
  return copy;
}

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA || SD_VULKAN
