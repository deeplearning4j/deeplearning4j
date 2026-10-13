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
#include <execution/LaunchContext.h>
#include <graph/DspHashUtils.h>
#include <graph/DspPhaseUtils.h>
#include <graph/DspSegmentHelpers.h>
#include <graph/DspSegmentLifecycle.h>
#include <graph/GraphReplayHandle.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/ModeContract.h>
#include <graph/NativeDynamicShapePlan.h>
#include <system/common.h>
#include <graph/PlanExecutionContext.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanDeviceManager.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <graph/vulkan/VulkanReplayHandle.h>

#include <graph/vulkan/VulkanPipelineCache.h>
#include <graph/vulkan/VulkanSegmentRecorder.h>
#include <legacy/NativeOpExecutioner.h>
#include <memory/MemoryCounter.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <set>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

namespace {

Status vulkanPlanFailure(const std::string& detail) {
  auto* errorReference = LaunchContext::defaultContext()->errorReference();
  const char* existing = errorReference->errorMessage();
  const std::string message =
      existing != nullptr && existing[0] != '\0'
          ? std::string(existing) + " [" + detail + "]"
          : detail;
  errorReference->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
  errorReference->setErrorMessage(message);
  return Status::KERNEL_FAILURE;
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
};

thread_local std::vector<ExecutionBinding> executionBindings;
thread_local SegmentDeviceBinding segmentDeviceBinding;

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
                    int numSlots) {
  if (segment.def.startSlot >= 0 && segment.def.startSlot < numSlots) {
    const int target = slots[segment.def.startSlot].targetDeviceId;
    if (target >= 0) return target;
  }
  // Unplaced segment: match CUDA's platformBindSegmentDevice (see
  // NativeDynamicShapePlan_cuda.cu:1335-1345), which only switches device for
  // an EXPLICIT per-slot placement (targetDeviceId >= 0) and otherwise always
  // runs wherever the caller already is -- it never consults a cached
  // replay-handle device. Vulkan used to fall back to
  // segment.exec.replayHandle->getDeviceId() here, which permanently pinned
  // an unplaced segment to whatever device happened to be current at its
  // FIRST compile. Once that diverged from the caller's actual current
  // device on any later call (e.g. a transient device switch elsewhere
  // during warmup/compile that had nothing to do with this segment's
  // placement), platformTryFrozenFastPath's spansDevices check saw a
  // permanent mismatch and took the expensive migrate/stage/cross-device-
  // copy path for every subsequent replay of this segment, for the rest of
  // the plan's life -- even though nothing ever asked for multi-device
  // placement. Always following the caller's current device for an unplaced
  // segment removes that false divergence and matches CUDA's contract.
  return VulkanDeviceManager::currentDeviceId();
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

Status NativeDynamicShapePlan::platformTryFrozenFastPath(
    NDArray** externalInputs, int numExternalInputs,
    NDArray** requestedOutputs, int numRequestedOutputs, void* stream) {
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
  if (auto* execCtx = static_cast<PlanExecutionContext*>(activeExecCtx_);
      execCtx != nullptr) {
    execCtx->execTarget = ExecTarget::GRAPH_REPLAY;
  }
  // A plan split across devices stages per segment, on the segment's device
  // (below). The caller's table stays the source for every device:
  // effectiveExternals_ is rewritten by each device's staging pass.
  const int callerDevice = VulkanDeviceManager::currentDeviceId();
  bool spansDevices = false;
  for (const auto& segment : segments_) {
    if (!segment.def.allFrozenConstants &&
        targetDeviceFor(segment, slots_, numSlots_) != callerDevice) {
      spansDevices = true;
      break;
    }
  }
  // A caller input resident on another device (e.g. retained KV state owned by
  // device 1 while every segment runs on device 0) needs the same per-segment
  // replica and write-back path: staging it on the caller device would move
  // the caller's allocation, which a frozen (plan-pinned) buffer must never do.
  if (!spansDevices && externalInputs != nullptr) {
    auto& pool = VulkanMemoryPool::getInstance();
    const auto readHere =
        externalsReadOnDevice(slots_, numSlots_, numExternalInputs, callerDevice);
    for (int i = 0; i < numExternalInputs && !spansDevices; ++i) {
      NDArray* input = externalInputs[i];
      if (!readHere[static_cast<size_t>(i)] || input == nullptr ||
          input->isEmpty() || input->dataBuffer() == nullptr) {
        continue;
      }
      void* resident = input->dataBuffer()->special();
      VulkanAllocRecord record;
      if (resident != nullptr && pool.queryRecord(resident, record) &&
          record.deviceId != callerDevice) {
        spansDevices = true;
      }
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

  if (!spansDevices) {
    const Status staging =
        stageInputs(externalInputs, "vulkan_frozen_fast_path", externalInputs);
    if (staging != Status::OK) return staging;

    // CUDA refreshes zero-copy view wrappers again in the frozen fast path,
    // because requested-output materialization replaces the slot wrapper after
    // each call. Re-mint the aliases over the stable staging buffers before the
    // Vulkan command buffer is replayed for the next input set.
    for (auto& segment : segments_) {
      refreshStaleViewWrappersInSegment(
          segment, externalInputs, numExternalInputs);
    }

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
  auto executeOnSegmentDevice = [&](GraphSegment& segment,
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
        status = platformExecuteSegmentWithBackends(
            segment, staged, numExternalInputs, stream, usedGraph);
      }
    } catch (...) {
      platformCleanupMigratedInputs();
      throw;
    }
    platformCleanupMigratedInputs();
    return status;
  };

  for (auto& segment : segments_) {
    if (segment.def.allFrozenConstants) {
      segment.exec.executionCount++;
      continue;
    }
    if (segment.def.selectedBackend != SelectedBackend::VULKAN_REPLAY) {
      SegmentLifecycle::markFailed(segment.exec,
                                   "vulkan_frozen_non_vulkan_segment",
                                   segment.def.startSlot, segment.def.endSlot);
      return vulkanPlanFailure(
          "Vulkan frozen fast path encountered non-Vulkan segment " +
          std::to_string(segment.def.startSlot) + "-" +
          std::to_string(segment.def.endSlot) + ", backend=" +
          std::to_string(static_cast<int>(segment.def.selectedBackend)));
    }
    bool usedGraph = false;
    const Status status =
        spansDevices ? executeOnSegmentDevice(segment, usedGraph)
                     : platformExecuteSegmentWithBackends(
                           segment, externalInputs, numExternalInputs, stream,
                           usedGraph);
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
          "), usedGraph=" + std::to_string(usedGraph ? 1 : 0));
    }
  }

  // All segments replayed. Deliver through the shared multi-device boundary:
  // views are detached into plan-owned delivery storage on the primary device,
  // so internal producer buffers baked into recorded segments stay stable.
  for (int i = 0; i < numRequestedOutputs; ++i) {
    const int slot = requestedOutputSlotIndices_[i];
    if (slot < 0 || slot >= totalOutputSlots_ || outputSlots_[slot] == nullptr) {
      DSP_DIAG(EXECUTE,
               "FROZEN_FAST_PATH: required output unpublished index=%d slot=%d",
               i, slot);
      return Status::BAD_OUTPUT;
    }
    requestedOutputs[i] = platformGetOutputForDevice0(outputSlots_[slot], slot, i);
    if (requestedOutputs[i] == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
          "DSP frozen output migration returned null");
      return Status::BAD_OUTPUT;
    }
  }
  incrementExecuteCount("native_replay");
  return Status::OK;
}

void NativeDynamicShapePlan::platformPreExecuteSetup(
    NDArray** /*externalInputs*/, int /*numExternalInputs*/, void* stream) {
  auto* resolved = resolveExecutionStream(stream);
  if (resolved == nullptr) {
    throw std::runtime_error("Vulkan DSP execution stream is unavailable");
  }
}

bool NativeDynamicShapePlan::platformShouldKeepSegmentCache(
    const GraphSegment& segment) const {
  return segment.def.selectedBackend == SelectedBackend::VULKAN_REPLAY &&
         ((segment.exec.replayHandle && segment.exec.replayHandle->isReady()) ||
          (segment.def.isCapturable && !segment.exec.compilationFailed));
}

void NativeDynamicShapePlan::platformPrecompileSegments(
    NDArray** /*externalInputs*/, int /*numExternalInputs*/) {
  DSP_REQUIRE_PLAN_PHASE_AT_MOST(PlanPhase::SHAPES_FROZEN,
                                 "platformPrecompileSegments");
  // Vulkan pipelines are compiled by VulkanSegmentRecorder while recording the
  // exact segment command buffer. There is no separate CPU or CUDA compiler path.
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
  if (segmentDeviceBinding.active) return false;

  segmentDeviceBinding.active = true;
  segmentDeviceBinding.previousDevice = previous;
  segmentDeviceBinding.previousDspStream = dspGetExecutionStream();
  if (!manager.setCurrentDevice(target)) {
    segmentDeviceBinding = {};
    return false;
  }

  auto* targetStream = VulkanExecutionStream::currentOrDefault(target);
  if (targetStream == nullptr) {
    manager.setCurrentDevice(previous);
    segmentDeviceBinding = {};
    return false;
  }
  dspSetExecutionStream(targetStream);
  return true;
}
}  // namespace

bool NativeDynamicShapePlan::platformBindSegmentDevice(
    const GraphSegment& segment) {
  return bindPlanDevice(targetDeviceFor(segment, slots_, numSlots_));
}

void NativeDynamicShapePlan::platformRestoreSegmentDevice() {
  if (!segmentDeviceBinding.active) return;
  auto saved = segmentDeviceBinding;
  segmentDeviceBinding = {};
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

// True when `reader`'s copy engine read `source` in place (DataBuffer::copyBufferFrom's
// direct path): those reads are asynchronous. The through-host path completes every
// source read before it returns.
bool readInPlace(const DataBuffer* source, int reader) {
  VulkanAllocRecord record;
  void* special = source != nullptr ? const_cast<DataBuffer*>(source)->special() : nullptr;
  if (special == nullptr || !VulkanMemoryPool::getInstance().queryRecord(special, record))
    return false;
  return record.deviceId == reader || VulkanExecutionStream::canReadDirectly(record, reader);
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
  if (segmentDeviceBinding.active) {
    producers.device = segmentDeviceBinding.previousDevice;
    producers.execution = segmentDeviceBinding.previousDspStream;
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
                                                           const DataBuffer* read, void* stream) {
  const int writeDevice = writeDeviceOf(written);
  auto* resolved = stream != nullptr ? VulkanExecutionStream::fromOpaque(stream, false) : nullptr;
  if (resolved != nullptr && resolved->deviceId() == writeDevice) {
    written->waitForSpecialWriteEvent(resolved);
    return;
  }
  // Vulkan events do not cross devices. Only an in-place read can still be
  // reading `read` when `stream` rewrites it.
  if (!readInPlace(read, writeDevice)) return;
  auto* copyStream = VulkanExecutionStream::currentOrDefault(writeDevice);
  if (copyStream == nullptr || !copyStream->synchronize())
    throw std::runtime_error("Vulkan writeback completion failed on device " +
                             std::to_string(writeDevice));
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
        context, transform::Assign, array->buffer(), array->shapeInfo(),
        array->specialBuffer(), array->specialShapeInfo(), copy->buffer(),
        copy->shapeInfo(), copy->specialBuffer(), copy->specialShapeInfo(),
        nullptr, false);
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
    // Same device: the copy and every later writer of the source (the next
    // replay, a stream-ordered free) share the device's canonical queue, and
    // the copy's transfer barriers / the replay's leading barrier order the
    // WAR -- CUDA's same-stream cudaMemcpyAsync, no host wait. Only another
    // device's copy engine reading the source in place is unordered against
    // this device's later writes, so only that read is completed here.
    if (writeDeviceOf(source) != copy.destinationDevice &&
        readInPlace(source, copy.destinationDevice)) {
      auto* copyStream = VulkanExecutionStream::currentOrDefault(copy.destinationDevice);
      if (copyStream == nullptr || !copyStream->synchronize())
        return "transfer completion failed on device " + std::to_string(copy.destinationDevice);
    }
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

DspStagingSyncResult NativeDynamicShapePlan::ensureAndSyncStagingBuffers(
    NDArray** externalArrays, int numExt, void* stream) {
  if (externalArrays == nullptr || numExt <= 0 ||
      externalInputIsVariable_.empty()) {
    return {externalArrays, DspStagingSyncStatus::NOT_REQUIRED, 0, false};
  }

  auto fail = [&](DspStagingSyncStatus status) -> DspStagingSyncResult {
    stagingMaintainedThisExec_ = false;
    return {nullptr, status, 0, false};
  };
  auto* executionStream = resolveExecutionStream(stream);
  if (executionStream == nullptr) return fail(DspStagingSyncStatus::SYNCHRONIZATION_FAILED);

  const int device = VulkanDeviceManager::currentDeviceId();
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
    activeStagingDevice_ = device;
  }
  activeStagingBuffers_ = stagingTable;
  std::memcpy(effectiveExternals_, externalArrays,
              sizeof(NDArray*) * static_cast<size_t>(numExt));
  const auto readHere = externalsReadOnDevice(slots_, numSlots_, numExt, device);

  // Host-side shape/control ops run between replayed segments and read small
  // integral placeholders on the host. The staging copy refreshes only the
  // device side and syncToPrimary skips D2H while replay is active, so without
  // this a dynamic slice would keep the capture-time scalar. Mirrors CUDA's
  // refreshHostVisibleControl: copy only when the caller's host value is
  // authoritative; readPrimary() keeps the equally-current device copy valid.
  auto refreshHostVisibleControl = [](NDArray* staging, NDArray* ext) {
    if (staging == nullptr || ext == nullptr || ext->isEmpty()) return;
    const auto dataType = ext->dataType();
    if ((dataType != DataType::INT32 && dataType != DataType::INT64 &&
         dataType != DataType::BOOL) ||
        ext->lengthOf() <= 0 || ext->lengthOf() > 32) {
      return;
    }
    auto* srcData = ext->dataBuffer();
    auto* dstData = staging->dataBuffer();
    if (srcData == nullptr || dstData == nullptr || !srcData->isPrimaryActual()) return;
    // A strided view's host bytes are not packed like the dense staging copy.
    if (!shape::strideDescendingCAscendingF(ext->shapeInfo())) return;
    const void* srcPrimary = ext->buffer();
    if (srcPrimary == nullptr) return;
    dstData->allocatePrimary();
    void* dstPrimary = dstData->primary();
    if (dstPrimary == nullptr) return;
    const size_t bytes = static_cast<size_t>(ext->lengthOf()) * ext->sizeOfT();
    std::memcpy(dstPrimary, srcPrimary, bytes);
    dstData->readPrimary();
    DSP_DIAG(STREAM_SYNC,
             "STAGING_CONTROL_HOST[%lld]: refreshed %zu host bytes dtype=%d",
             (long long)ext->lengthOf(), bytes, static_cast<int>(dataType));
  };

  if (cachedVariableExtIndices_.empty()) {
    for (int i = 0; i < numExt &&
                    i < static_cast<int>(externalInputIsVariable_.size()); ++i) {
      if (externalInputIsVariable_[i]) cachedVariableExtIndices_.push_back(i);
    }
  }

  for (int index : cachedVariableExtIndices_) {
    if (index < 0 || index >= numExt) continue;
    // No slot on this device reads the input; its consumer device stages it
    // when that device's segment is bound.
    if (!readHere[static_cast<size_t>(index)]) continue;
    NDArray* source = externalArrays[index];
    if (source == nullptr || source->isEmpty() ||
        source->dataBuffer() == nullptr) {
      continue;
    }

    // Device-managed state (a KV cache the attention kernel writes in place) is
    // never staged, matching CUDA's staging passthrough: a staging copy would
    // receive the kernel's write while the caller's buffer kept the old bytes,
    // and the next execute would re-stage those old bytes over the update.
    if (isDeviceManagedExternalInput(index, source)) {
      effectiveExternals_[index] = source;
      continue;
    }

    // A strided view (e.g. a KV-cache slice) cannot be staged with a raw byte
    // copy: that would pull in bytes outside the view and skip its stride gaps.
    // Like CUDA, it is gathered into the dense plan-owned staging buffer with a
    // stride-aware assign on the execution stream, so replays bind a stable
    // address that always holds the view's current values.
    const bool contiguousSource = shape::strideDescendingCAscendingF(source->shapeInfo());

    NDArray*& staging = stagingTable[index];
    // A migrated writable variable's replica already is this entry
    // (migrateWritableExternalVariable) and was refreshed by migration.
    if (source == staging) {
      effectiveExternals_[index] = staging;
      continue;
    }
    if (staging == nullptr) {
      try {
        staging = new NDArray(source->ordering(), *source->getShapeAsVector(),
                              source->dataType(), LaunchContext::defaultContext());
      } catch (const std::bad_alloc&) {
        safeSetErrorContext(1, "Vulkan input staging: failed to allocate staging buffer");
        return fail(DspStagingSyncStatus::ALLOCATION_FAILED);
      }
      staging->dataBuffer()->syncToSpecial(false);
    }
    if (staging->lengthOf() != source->lengthOf() ||
        staging->dataType() != source->dataType()) {
      return fail(DspStagingSyncStatus::ALLOCATION_FAILED);
    }

    const bool directWrite =
        index < static_cast<int>(deviceWritePending_.size()) &&
        deviceWritePending_[index];
    if (directWrite) {
      deviceWritePending_[index] = false;
    } else if (contiguousSource) {
      const size_t bytes = static_cast<size_t>(source->lengthOf()) *
                           static_cast<size_t>(source->sizeOfT());
      // Vulkan special pointers are allocation identities; a packed view's
      // interior (x[2:4] of a row-major matrix) is carried as a byte offset.
      const VkDeviceSize sourceOffset = static_cast<VkDeviceSize>(source->offset()) *
                                        static_cast<VkDeviceSize>(source->sizeOfT());
      if (bytes > 0 &&
          !executionStream->enqueueCopy(staging->specialBuffer(),
                                        source->specialBuffer(), bytes, 3,
                                        0, sourceOffset)) {
        return fail(DspStagingSyncStatus::TRANSFER_FAILED);
      }
    } else {
      try {
        VulkanExecutionStreamGuard viewGuard(executionStream);
        staging->assign(source);
      } catch (const std::exception& error) {
        safeSetErrorContext(1, (std::string("Vulkan input staging: strided view gather failed: ") +
                                error.what()).c_str());
        return fail(DspStagingSyncStatus::TRANSFER_FAILED);
      }
    }
    staging->dataBuffer()->writeSpecial();
    refreshHostVisibleControl(staging, source);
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

  // Prepare only what this device reads: preparing another device's input here
  // would migrate the caller's allocation to this device.
  const auto readHere = externalsReadOnDevice(
      slots_, numSlots_, numExt, VulkanDeviceManager::currentDeviceId());
  std::vector<NDArray*> reads;
  reads.reserve(static_cast<size_t>(std::max(0, numExt)));
  for (int i = 0; i < numExt; ++i) {
    if (readHere[static_cast<size_t>(i)] && externalArrays[i] != nullptr &&
        !externalArrays[i]->isEmpty()) {
      reads.push_back(externalArrays[i]);
    }
  }
  if (!reads.empty()) {
    NDArray::prepareSpecialUse({}, reads);
    NDArray::registerSpecialUse({}, reads);
  }

  DspStagingSyncResult stagingResult =
      ensureAndSyncStagingBuffers(externalArrays, numExt, executionStream);
  if (!stagingResult.ok() || stagingResult.effectiveExternals == nullptr) {
    DSP_DIAG(EXECUTE, "%s: Vulkan pre-replay staging failed", diagTag);
    return stagingResult;
  }
  NDArray** effective = stagingResult.effectiveExternals;
  verifyStagingNotStale(externalArrays, effective, numExt, executionStream,
                        diagTag);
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
    void* address = stagingTable[index]->specialBuffer();
    auto previous = prevStagingAddresses_.find(index);
    if (previous != prevStagingAddresses_.end() &&
        previous->second != address) {
      DSP_DIAG(VERIFY,
               "%s: Vulkan staging address changed for external input %d",
               diagTag, index);
      throw std::runtime_error(
          "Vulkan replay staging address changed after capture");
    }
    prevStagingAddresses_[index] = address;
  }
}

bool NativeDynamicShapePlan::platformShouldUseGraph(
    const GraphSegment& segment) {
  return segment.def.isCapturable &&
         segment.def.selectedBackend == SelectedBackend::VULKAN_REPLAY;
}

Status NativeDynamicShapePlan::platformExecuteSegmentWithBackends(
    GraphSegment& segment, NDArray** externalInputs, int numExternalInputs,
    void* stream, bool& usedGraph) {
  usedGraph = false;
  auto fail = [&](const std::string& reason) {
    SegmentLifecycle::markFailed(segment.exec, reason.c_str(),
                                 segment.def.startSlot, segment.def.endSlot);
    return vulkanPlanFailure(
        std::string("Vulkan segment ") +
        std::to_string(segment.def.startSlot) + "-" +
        std::to_string(segment.def.endSlot) + " failed at " + reason +
        " [phase=" + segment.exec.displayPhaseName() + "]");
  };

  if (segment.def.selectedBackend != SelectedBackend::VULKAN_REPLAY) {
    return fail("vulkan_backend_mismatch");
  }

  const GraphBackendRequest backendRequest = makeGraphBackendRequest();
  const int deviceId = VulkanDeviceManager::currentDeviceId();
  // platformBindSegmentDevice routes the DSP stream to the segment's target
  // device. Keep warmup, capture, and replay on that same bound stream.
  auto* executionStream =
      resolveExecutionStream(dspGetExecutionStream(), deviceId);
  auto* deviceContext = VulkanDeviceContext::getContext(deviceId);
  if (executionStream == nullptr || deviceContext == nullptr ||
      deviceContext->isLost()) {
    return fail("vulkan_execution_context_unavailable");
  }
  VulkanExecutionStreamGuard streamGuard(executionStream);

  // Operand arrays are sized from the slot's own wiring: the operand count a
  // recorded kernel may bind is the device's storage-buffer descriptor limit,
  // which the recorder's admission and vulkanRecordedInputChunks apply.
  auto collectOperands = [&](const NativeSlot& slot,
                             std::vector<NDArray*>& inputs,
                             std::vector<NDArray*>& outputs) {
    if (slot.wiring.numInputs < 0 || slot.wiring.numOutputs < 0) {
      return false;
    }
    const int numInputs = slot.wiring.numInputs;
    const int numOutputs = slot.wiring.numOutputs;
    inputs.assign(static_cast<size_t>(numInputs), nullptr);
    outputs.assign(static_cast<size_t>(numOutputs), nullptr);
    for (int input = 0; input < numInputs; ++input) {
      const int source = slot.wiring.inputSourceIndices[input];
      if (source >= 0) {
        inputs[input] = getSlotOutputArray(source);
      } else {
        const int external = -(source + 1);
        inputs[input] =
            externalInputs != nullptr && external >= 0 &&
                    external < numExternalInputs
                ? externalInputs[external]
                : nullptr;
      }
      if (inputs[input] == nullptr) return false;
    }
    for (int output = 0; output < numOutputs; ++output) {
      const int slotIndex = slot.wiring.outputSlotIndices[output];
      outputs[output] =
          slotIndex >= 0 ? getSlotOutputArray(slotIndex) : nullptr;
      if (outputs[output] == nullptr) return false;
    }
    return true;
  };

  // Match CUDA graph capture: resolved views and forward identity slots
  // are zero-compute metadata nodes. VIEW_PRODUCING only expresses capability;
  // warmup may resolve a concrete invocation to an owned output (for example, a
  // non-unit-stride slice). BACKWARD identity descriptors also carry real copy
  // semantics: their op-local trait selects the trailing gradient payload.
  auto slotRecordsDeviceWork = [](const NativeSlot& slot) {
    const bool resolvedIdentityAlias =
        slot.isIdentityOp() &&
        !slot.hasOpTrait(sd::ops::OP_TRAIT_BACKWARD);
    return !slot.slotPhase.isViewProducer && !resolvedIdentityAlias;
  };
  bool segmentRecordsDeviceWork = false;
  for (int slotIndex = segment.def.startSlot;
       slotIndex <= segment.def.endSlot; ++slotIndex) {
    if (slotRecordsDeviceWork(slots_[slotIndex])) {
      segmentRecordsDeviceWork = true;
      break;
    }
  }

  // ── Refresh external-input-aliased identity outputs before replay ──────
  // Mirrors the GRAPH_BACKEND fix in
  // NativeDynamicShapePlan_segments.cpp::executeSegmentWithSpecificBackend():
  // identity/passthrough slots are excluded from slotRecordsDeviceWork above,
  // so they get no recorded Vulkan dispatch -- their "output" is purely the
  // outputSlots_[idx] pointer alias set once during the slot-by-slot warmup
  // pass. Once this segment has a replayHandle, every subsequent call skips
  // the warmup/slot-interpreter path entirely and goes straight to
  // prepareReplayInputs()/replay() below, exactly like a compiled
  // GraphBackend skips straight to backend->executeSegment(). For a
  // placeholder/external identity input that is a fresh, ephemeral wrapper
  // on every call, leaving outputSlots_[idx] pointing at the one-time warmup
  // wrapper goes stale as soon as that wrapper is freed/reused, which
  // VulkanSegmentRecorder::prepareReplayInputs's bindingStillValid()
  // correctly -- but unhelpfully -- surfaces as
  // "vulkan_replay_inputs_stale: ... DataBuffer::special() no longer
  // matches the captured device token" instead of silently reading freed
  // memory. Re-publish the alias from THIS call's externalInputs/
  // outputSlots_ unconditionally before every replay, via the same
  // writeOutputSlot("identity-alias", ...) path the slot interpreter uses.
  // Scoped to single-input identity slots only; every other slot's output is
  // untouched.
  for (int refreshSlotIdx = segment.def.startSlot;
       refreshSlotIdx <= segment.def.endSlot; refreshSlotIdx++) {
    NativeSlot& refreshSlot = slots_[refreshSlotIdx];
    if (!refreshSlot.isIdentityOp() || refreshSlot.wiring.numInputs != 1 ||
        refreshSlot.wiring.numOutputs < 1) {
      continue;
    }
    const int refreshSrcIdx = refreshSlot.wiring.inputSourceIndices[0];
    NDArray* refreshInput = nullptr;
    if (refreshSrcIdx >= 0) {
      if (refreshSrcIdx < totalOutputSlots_) refreshInput = outputSlots_[refreshSrcIdx];
    } else {
      const int refreshExtIdx = -(refreshSrcIdx + 1);
      if (externalInputs != nullptr && refreshExtIdx >= 0 &&
          refreshExtIdx < numExternalInputs) {
        refreshInput = externalInputs[refreshExtIdx];
      }
    }
    if (refreshInput == nullptr) continue;
    for (int oi = 0; oi < refreshSlot.wiring.numOutputs; oi++) {
      const int refreshOutSi = refreshSlot.wiring.outputSlotIndices[oi];
      if (refreshOutSi < 0 || refreshOutSi >= totalOutputSlots_) continue;
      if (outputSlots_[refreshOutSi] == refreshInput) continue;  // already current
      writeOutputSlot(refreshOutSi, refreshInput, "identity-alias");
    }
  }

  const LongType segmentShapeKey =
      computeSegmentShapeKey(segment, externalInputs, numExternalInputs);
  segment.def.shapeKeyState.recordComputed(segmentShapeKey);
  if (segment.exec.replayHandle != nullptr &&
      segment.exec.cachedShapeKey != segmentShapeKey) {
    SegmentLifecycle::invalidateSegmentCaptures(
        this, segment, "vulkan_boundary_shape_change");
    platformResetGapCaches();
    platformResetBatchD2D();
  }

  if (segment.exec.replayHandle) {
    auto* handle =
        dynamic_cast<VulkanReplayHandle*>(segment.exec.replayHandle.get());
    if (handle == nullptr || !handle->isReady() ||
        handle->getDeviceId() != deviceId ||
        handle->getRecorder() == nullptr ||
        (segmentRecordsDeviceWork && !handle->replayDoesCompute() &&
         handle->getRecorder()->deliberateNoOpCount() <= 0)) {
      return fail("vulkan_replay_handle_invalid");
    }
    // Re-resolve every binding that originated as a direct external input to
    // THIS call's live externalInputs[], and every binding that originated
    // as an intra-segment producer slot (e.g. a view-producer's reshape/
    // permute/slice output) to the live outputSlots_[], before validating
    // staleness. A recorded segment's OperandBinding::dataBuffer is
    // otherwise a raw pointer captured once, at recordOp() time; if this
    // segment is a plan-cache checkout being replayed under a different
    // owner than the one that captured it (the prior owner may have since
    // closed and freed that DataBuffer), or if an intra-segment view slot's
    // output shares storage with a caller-supplied array that was closed
    // between calls, reading through the stale pointer below is undefined
    // behavior rather than a detectable staleness. This mirrors CUDA graph
    // replay, which always resolves externalInputs[i] (and slot outputs)
    // fresh on every call.
    handle->getRecorder()->refreshExternalInputBindings(
        externalInputs, numExternalInputs, outputSlots_, totalOutputSlots_);
    if (!handle->getRecorder()->prepareReplayInputs(executionStream)) {
      if (handle->getRecorder()->needsRecaptureAfterFailedPrepare()) {
        // A frozen input's shape/size genuinely changed since capture (see
        // VulkanSegmentRecorder::prepareReplayInputs's tryRebindDriftedInput):
        // a byte-for-byte rebind into the recorded buffer cannot fix this
        // because the command buffer/pipeline is sized for the old shape.
        // Invalidate this segment's captures -- exactly like the
        // vulkan_boundary_shape_change case above -- so execution falls
        // through to the warmup/compile path below and re-records against
        // the new shape instead of failing outright. `handle` is no longer
        // valid after this call and must not be dereferenced again.
        SegmentLifecycle::invalidateSegmentCaptures(
            this, segment, "vulkan_replay_input_size_changed");
        platformResetGapCaches();
        platformResetBatchD2D();
      } else {
        // Host-side staleness rejection that could not be resolved by a live
        // rebind: either the captured binding's destination is truly gone
        // with no successor, or the caller's replacement is not a valid
        // Vulkan allocation. See
        // VulkanSegmentRecorder::lastPrepareReplayInputsFailureReason() for
        // the exact sub-check and operand role that tripped.
        return fail("vulkan_replay_inputs_stale: " +
                    handle->getRecorder()->lastPrepareReplayInputsFailureReason());
      }
    } else {
      // Rebind-by-copy refreshes were enqueued by prepareReplayInputs(); count
      // them with the CUDA REBOUND copies (getPlanCaptureStats reboundCopies).
      for (const uint64_t reboundBytes :
           handle->getRecorder()->lastPrepareReboundCopyBytes()) {
        noteReboundCopy(reboundBytes);
      }
      if (!handle->replay(executionStream)) {
        // Driver-level submission failure: the inputs looked valid, but the
        // actual vkQueueSubmit/vkWaitForFences call failed (or the device was
        // lost). See VulkanReplayHandle::lastReplayFailureReason() for the
        // exact Vulkan call and VkResult.
        return fail("vulkan_replay_submission_failed: " +
                    handle->lastReplayFailureReason());
      }
      handle->getRecorder()->markReplayOutputs();
      segment.exec.lastReplayExecCount = executeCount_;
      totalGraphReplays_++;
      dspSegIncrementExecCount(segment, "vulkan-command-buffer-replay");
      usedGraph = true;
      // Device status words (scatter checkIndices=true) are re-read after
      // every replay -- CUDA's host readback of helpers::checkIndices -- and
      // raise the op's own error. Segments without such an op skip the read.
      // The error is the op's argument error for THIS call's data, not a
      // capture fault: the sealed capture stays valid for the next call, so
      // the segment is not marked failed (no fail()).
      if (handle->getRecorder()->hasReplayStatusChecks() &&
          !handle->getRecorder()->checkReplayStatus(executionStream)) {
        return vulkanPlanFailure(handle->getRecorder()->lastReplayStatusFailure());
      }
      return Status::OK;
    }
  }

  // Match the shared GPU lifecycle: the first execution is the normal
  // slot-by-slot warmup that materializes output arrays and value-dependent
  // shape metadata. Vulkan recordability and pipeline construction operate on
  // those resolved arrays on the following NEEDS_COMPILE execution.
  if (segment.exec.segPhase.needsWarmup()) {
    return segDispatchWarmup(segment, externalInputs, numExternalInputs,
                             executionStream);
  }

  std::vector<NDArray*> slotInputs;
  std::vector<NDArray*> slotOutputs;
  for (int slotIndex = segment.def.startSlot;
       slotIndex <= segment.def.endSlot; ++slotIndex) {
    NativeSlot& slot = slots_[slotIndex];
    if (!slotRecordsDeviceWork(slot)) continue;
    if (!collectOperands(slot, slotInputs, slotOutputs)) {
      return fail("vulkan_segment_operand_collection_failed: slot " +
                  std::to_string(slotIndex) + " op '" + slot.ident.opName +
                  "'");
    }
    // Same input chunking as eager execution: one chunk unless the slot's
    // bindings exceed the device's storage-buffer descriptor limit.
    for (const VulkanRecordedInputChunk& chunk :
         vulkanRecordedInputChunks(slot, deviceContext->caps())) {
      VulkanSlotInputWindow window(slot, chunk);
      std::string rejectReason;
      if (!VulkanSegmentRecorder::opIsRecordable(
              slot, slotInputs.data() + chunk.offset, chunk.count,
              slotOutputs.data(), static_cast<int>(slotOutputs.size()),
              deviceContext->caps(), &rejectReason)) {
        return fail("vulkan_segment_contains_unrecordable_op: slot " +
                    std::to_string(slotIndex) + ": " + rejectReason);
      }
    }
  }

  if (!segment.exec.segPhase.needsCompile() &&
      !segment.exec.segPhase.needsCapture()) {
    return fail("vulkan_invalid_compile_or_capture_phase");
  }

  segment.exec.replayHandle =
      GraphReplayFactory::create(ReplayBackend::VULKAN, deviceId);
  auto* handle =
      dynamic_cast<VulkanReplayHandle*>(segment.exec.replayHandle.get());
  if (handle == nullptr) {
    return fail("vulkan_begin_capture_failed: no Vulkan replay handle");
  }
  if (!handle->beginCapture(executionStream)) {
    return fail("vulkan_begin_capture_failed: " +
                handle->lastReplayFailureReason());
  }

  auto recorder = std::make_unique<VulkanSegmentRecorder>(
      handle, backendRequest.compilationPolicy());
  for (int slotIndex = segment.def.startSlot;
       slotIndex <= segment.def.endSlot; ++slotIndex) {
    NativeSlot& slot = slots_[slotIndex];
    if (!slotRecordsDeviceWork(slot)) continue;
    RandomGenerator* randomState =
        contextPool_ != nullptr && contextPool_[slotIndex] != nullptr
            ? &contextPool_[slotIndex]->randomGenerator()
            : nullptr;
    if (!collectOperands(slot, slotInputs, slotOutputs)) {
      return fail("vulkan_record_operand_collection_failed: slot " +
                  std::to_string(slotIndex) + " op '" + slot.ident.opName +
                  "'");
    }
    for (const VulkanRecordedInputChunk& chunk :
         vulkanRecordedInputChunks(slot, deviceContext->caps())) {
      VulkanSlotInputWindow window(slot, chunk);
      if (!recorder->recordOp(slot, slotInputs.data() + chunk.offset,
                              chunk.count, slotOutputs.data(),
                              static_cast<int>(slotOutputs.size()),
                              randomState)) {
        return fail("vulkan_record_op_failed: slot " +
                    std::to_string(slotIndex) + ": " +
                    recorder->lastRecordFailureReason());
      }
    }
  }

  // VulkanSegmentRecorder resolves bundle-owned SPIR-V pipelines (or, in a
  // development build, compiles them) while recording the command buffer. Once
  // every slot has been resolved and recorded, advance through the same
  // NEEDS_COMPILE -> CAPTURE_PENDING transition used by CUDA.
  if (segment.exec.segPhase.needsCompile()) {
    SegmentLifecycle::markCompiled(segment.exec, "vulkan-native",
                                   segmentShapeKey);
    segment.def.shapeKeyState.markCompiled(segmentShapeKey);
  }
  if (!segment.exec.segPhase.needsCapture()) {
    return fail("vulkan_invalid_capture_phase");
  }

  // A segment whose device-work slots all had empty outputs records no
  // dispatch on purpose (recordOp's empty-tensor no-op, CUDA's early return
  // for zero-length launches); only an unexplained empty recording fails.
  if (segmentRecordsDeviceWork && handle->getNumDispatches() <= 0 &&
      recorder->deliberateNoOpCount() <= 0) {
    return fail("vulkan_capture_finalize_or_submit_failed: segment recorded "
                "zero dispatches");
  }
  if (!handle->endCapture(executionStream) || !handle->finalize()) {
    return fail("vulkan_capture_finalize_or_submit_failed: " +
                handle->lastReplayFailureReason());
  }
  if (!recorder->prepareReplayInputs(executionStream)) {
    return fail("vulkan_capture_finalize_or_submit_failed: "
                "prepareReplayInputs: " +
                recorder->lastPrepareReplayInputsFailureReason());
  }
  for (const uint64_t reboundBytes : recorder->lastPrepareReboundCopyBytes()) {
    noteReboundCopy(reboundBytes);
  }
  if (!handle->replay(executionStream)) {
    return fail("vulkan_capture_finalize_or_submit_failed: replay: " +
                handle->lastReplayFailureReason());
  }
  recorder->markReplayOutputs();
  // The capture's first replay is a real execution: its device status words
  // (scatter checkIndices=true) are checked like every later replay.
  const bool statusFailed = recorder->hasReplayStatusChecks() &&
                            !recorder->checkReplayStatus(executionStream);
  const std::string statusFailure =
      statusFailed ? recorder->lastReplayStatusFailure() : std::string();
  handle->setRecorder(std::move(recorder));
  handle->snapshotExternalAddresses(externalInputs, numExternalInputs);

  const LongType inputAddressKey = computeSegmentInputAddrKeyPortable(
      segment, externalInputs, numExternalInputs);
  const LongType slotAddressHash = static_cast<LongType>(
      dsp::computeSegmentSlotAddrHash(
          slots_, numSlots_, outputSlots_, segment.def.startSlot,
          segment.def.endSlot, totalOutputSlots_, [](NDArray* array) -> void* {
            return array != nullptr && array->dataBuffer() != nullptr
                       ? array->dataBuffer()->special()
                       : nullptr;
          }));
  SegmentLifecycle::markCaptured(segment.exec, inputAddressKey, 0,
                                 slotAddressHash, "vulkan-native");
  segment.exec.cachedShapeKey = segmentShapeKey;
  segment.exec.lastReplayExecCount = executeCount_;
  totalGraphReplays_++;
  dspSegIncrementExecCount(segment,
                           "vulkan-command-buffer-capture-replay");
  usedGraph = true;
  // The capture stays sealed: the status error belongs to this call's data
  // (see the replay path), so it is raised without failing the segment.
  if (statusFailed) {
    return vulkanPlanFailure(statusFailure);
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
  return status == Status::OK && usedGraph ? Status::OK
                                           : Status::KERNEL_FAILURE;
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
  VulkanTeardownWaitScope teardownScope;
  resetSegmentReplay(segment);
}

void NativeDynamicShapePlan::platformFreePlanResources() {
  VulkanTeardownWaitScope teardownScope;
  for (auto& segment : segments_) resetSegmentReplay(segment);
  graphPinnedAddrs_.clear();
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
      throw std::runtime_error(
          "Vulkan plan-owned stream could not be retired during teardown");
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
    throw std::runtime_error(
        "Vulkan DSP execution has no valid execution stream");
  }
  const int callerDevice = VulkanDeviceManager::currentDeviceId();
  const int device = executionStream->deviceId();
  if (device != callerDevice &&
      !VulkanDeviceManager::getInstance().setCurrentDevice(device)) {
    throw std::runtime_error(
        "Vulkan DSP execution could not bind plan device " +
        std::to_string(device) + " from caller device " +
        std::to_string(callerDevice));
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
  executionBindings.push_back(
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
  dspPublishThreadCompletionEvent(executionStream);
  const int completionError = dspPeekLastCudaError();
  const std::string completionErrorText =
      completionError == 0 ? std::string() :
      std::string(dspCudaErrorString(completionError));

  VkResult deferredFlush = VK_SUCCESS;
  for (auto it = executionBindings.rbegin();
       it != executionBindings.rend(); ++it) {
    if (it->context != context) continue;
    const void* previous = it->previousDspStream;
    const int previousDevice = it->previousDevice;
    VulkanDeviceContext* deferredContext = it->deferredContext;
    executionBindings.erase(std::next(it).base());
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
    throw std::runtime_error(
        "Vulkan execution completion event could not be published: " +
        completionErrorText);
  }
  if (deferredFlush != VK_SUCCESS) {
    throw std::runtime_error(
        "Vulkan execution step submission failed (VkResult=" +
        std::to_string(static_cast<int>(deferredFlush)) + ")");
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

void NativeDynamicShapePlan::platformDetectAndPrepareBatchedGemm(
    NDArray** /*ext*/, int /*numExt*/, void* /*stream*/) {
  // Matmul remains part of the fused Vulkan segment; there is no vendor BLAS
  // side channel or slot-by-slot substitute.
}

const LongType* NativeDynamicShapePlan::resolveInputShapeInfo(
    int /*srcIdx*/, NDArray** /*externalArrays*/, int /*numExt*/) const {
  return nullptr;
}

void NativeDynamicShapePlan::detectBatchedGemmGroups(
    NDArray** /*externalArrays*/, int /*numExt*/) {}

void NativeDynamicShapePlan::reconcileSlotDispatchAfterMerge(
    const ReplaySchedule& /*schedule*/) {}

void NativeDynamicShapePlan::prepareBatchedGemmDevice(void* /*stream*/) {}

Status NativeDynamicShapePlan::executeBatchedGemmGroup(
    int /*groupIdx*/, NDArray** /*externalArrays*/, int /*numExt*/,
    void* /*stream*/) {
  return vulkanPlanFailure(
      "Vulkan DSP does not implement the CUDA batched-GEMM execution path");
}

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
  if (graphExecutionMode_ == GraphExecutionMode::GEM_VULKAN ||
      graphExecutionMode_ == GraphExecutionMode::GEM_AUTO) {
    return SelectedBackend::VULKAN_REPLAY;
  }
  return SelectedBackend::SLOT_BY_SLOT;
}

SelectedBackend
NativeDynamicShapePlan::platformResolvePortableReplayBackend() const {
  // The Vulkan build is itself the portable replay implementation. Device
  // capability validation and artifact compatibility are enforced when each
  // segment creates its Vulkan pipeline.
  return SelectedBackend::VULKAN_REPLAY;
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
  if (slot.legacy.legacyOpType == LEGACY_NOT_SET) {
    // DeclarableOp::execute reads the borrowed policy from the context; it is
    // released on every exit so the context never outlives the local.
    struct PolicyLoan {
      Context& context;
      const GraphCompilationPolicy* previous;
      ~PolicyLoan() { context.setCompilationPolicy(previous); }
    } loan{context, context.compilationPolicy()};
    context.setCompilationPolicy(&compilationPolicy);
    return slot.ident.op->execute(&context);
  }

  const auto family =
      vulkanLegacyFamilyFromTypeCode(slot.legacy.legacyOpType);
  auto* stream = resolveExecutionStream(nullptr, slot.targetDeviceId);
  if (!family.has_value() || stream == nullptr) return Status::VALIDATION;

  return VulkanEagerExecutor::execute(
      *family, slot.legacy.legacyOpNum, context, *stream,
      &context.randomGenerator(), compilationPolicy);
}

void NativeDynamicShapePlan::platformPrezeroSegmentOutputs(
    const GraphSegment& segment, void* stream) {
  auto* executionStream = resolveExecutionStream(stream);
  if (executionStream == nullptr) {
    throw std::runtime_error("Vulkan prezero stream is unavailable");
  }

  for (int slotIndex = segment.def.startSlot;
       slotIndex <= segment.def.endSlot && slotIndex < numSlots_; ++slotIndex) {
    NativeSlot& slot = slots_[slotIndex];
    if (!slot.needsPrezero()) continue;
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
          !executionStream->enqueueFill(buffer->special(), 0, bytes)) {
        throw std::runtime_error("Vulkan segment prezero failed");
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

void NativeDynamicShapePlan::platformSetLtEpilogue(
    const NativeSlot& /*slot*/, NDArray* /*biasArray*/) {}

void NativeDynamicShapePlan::platformClearLtEpilogue() {}

void NativeDynamicShapePlan::platformLogSlotOutput(
    int /*stepIdx*/, const char* /*opName*/, const char* /*tag*/,
    const int* /*outputSlotIndices*/, int /*numOutputs*/) {}

int NativeDynamicShapePlan::copyStagingToBuffer(
    int extIdx, sd::DataBuffer* destination) {
  if (placeholderStagingBuffers_ == nullptr || extIdx < 0 ||
      extIdx >= numExternalInputs_) {
    return -1;
  }
  NDArray* staging = placeholderStagingBuffers_[extIdx];
  if (staging == nullptr || staging->dataBuffer() == nullptr ||
      staging->dataBuffer()->isClosed()) {
    return -2;
  }
  if (destination == nullptr || destination->special() == nullptr) return -3;

  auto* stream = VulkanExecutionStream::currentOrDefault(
      VulkanDeviceManager::currentDeviceId());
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
    throw std::runtime_error(
        "Vulkan graph attempted to pin an invalid device allocation");
  }
}

void NativeDynamicShapePlan::platformFlushGraphBakedPins(void* /*stream*/) {
  // platformPinGraphBakedAddress takes no pool-level pin on Vulkan (it only
  // validates the allocation), so there is nothing to release in stream order
  // and nothing to wait for: the recorded addresses' allocations are retired
  // stream-ordered by their own DataBuffer frees. A host wait here sat on the
  // plan-free path (releaseGpuIntermediates) for no host read.
  graphPinnedAddrs_.clear();
}

void NativeDynamicShapePlan::drainFingerprintRingPublic() {}

const char* NativeDynamicShapePlan::getFingerprintJson() {
  return "null";
}

}  // namespace graph
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
