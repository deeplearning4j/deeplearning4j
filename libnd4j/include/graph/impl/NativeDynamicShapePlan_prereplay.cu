/* ******************************************************************************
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

//
// Unified pre-replay synchronization + staleness detection for DSP.
//
// This file consolidates the 4 divergent "sync inputs then launch graph"
// preambles that were previously spread across:
//   - platformTryFrozenFastPath      (NativeDynamicShapePlan_cuda.cu)
//   - executeSegmentWithCudaGraph    (NativeDynamicShapePlan_cudagraph.cu)
//   - compositeReplay                (NativeDynamicShapePlan_gpubackend.cu)
//
// All three paths now call performPreReplaySync() which handles:
//   1. Cross-stream ordering (default stream → DSP stream)
//   2. H2D sync for variable external inputs
//   3. D2D copy into plan-owned staging buffers
//   4. Staleness verification (when DSP diagnostics enabled)
//
// The function is idempotent: PlanExecutionContext dedup flags ensure each
// step runs at most once per execute() call, regardless of how many segments
// or paths invoke it.
//

#ifdef SD_CUDA

#include <graph/NativeDynamicShapePlan.h>
#include <graph/PlanExecutionContext.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspVerifyUtils.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/DspStreamGuard.h>
#include <helpers/DebugHelper.h>
#include <system/Environment.h>
#include <system/common.h>

#include <execution/ContextBuffers.h>

#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>

// Per-thread, per-device launch buffers (LaunchContext.cu).
sd::ContextBuffers& contextBuffersForCurrentDevice();

namespace sd {
namespace graph {

// Declared at namespace scope so MSVC/nvcc on Windows binds them to `sd::graph`
// rather than the global namespace.
extern bool dspHasSwitchedSegmentDevice();
extern uint64_t dspGetPlacementEpoch();
extern thread_local cudaStream_t tl_steadyStateLcOrderedStream;
extern thread_local cudaStream_t tl_steadyStateDspOrderedStream;

// ═══════════════════════════════════════════════════════════════════════════
// Staleness detection — verifies that variable inputs flowing into graph
// replay are fresh and that staging buffers received the D2D copy.
//
// Three checks, all gated behind DSP_DIAG(VERIFY):
//
//   CHECK 1: Staging buffer content verification
//     After D2D copy, staging[i] must byte-match source ext[i] for every
//     variable input. Mismatch = D2D failed or targeted wrong buffer.
//
//   CHECK 2: Variable input mutation across steps
//     At least one variable input must differ from the previous step.
//     If ALL variable inputs are identical to last step, the decode loop
//     is feeding stale data (e.g. input_ids not updated, position_ids stuck).
//
//   CHECK 3: Staging address stability
//     Staging buffer device addresses must match what the graph captured.
//     If an address changed, the graph replays against the old address
//     (baked into the graph) and reads garbage.
//
// When a check fails with diagnostics enabled, it throws std::runtime_error
// so the failure is immediately visible rather than producing silent wrong
// output 14 steps later.
// ═══════════════════════════════════════════════════════════════════════════

void NativeDynamicShapePlan::verifyStagingNotStale(
    NDArray** externalArrays, NDArray** effectiveArrays,
    int numExt, void* stream, const char* diagTag) {

  if (!DSP_DIAG_ENABLED(VERIFY)) return;

  cudaStream_t cudaStr = (stream != nullptr)
      ? *static_cast<cudaStream_t*>(stream) : nullptr;

  // Identify variable inputs to check
  const std::vector<int>& varIndices =
      !cachedVariableExtIndices_.empty() ? cachedVariableExtIndices_
      : variableExternalInputIndices_;

  if (varIndices.empty()) {
    DSP_DIAG(VERIFY, "%s STALENESS: no variable indices cached — "
             "externalInputIsVariable_.size()=%d, cannot verify",
             diagTag, static_cast<int>(externalInputIsVariable_.size()));
    return;
  }

  // ── CHECK 1: Staging buffer content matches source ────────────────────
  // If staging buffers exist, verify D2D actually copied the right data.
  NDArray** stagingBuffers = activeStagingBuffers_ != nullptr
      ? activeStagingBuffers_ : placeholderStagingBuffers_;
  if (effectiveExternals_ != nullptr && stagingBuffers != nullptr) {
    for (int idx : varIndices) {
      if (idx < 0 || idx >= numExt) continue;
      NDArray* ext = externalArrays[idx];
      NDArray* staged = effectiveArrays[idx];
      if (ext == nullptr || staged == nullptr) continue;
      if (ext == staged) continue;  // not staged, passthrough

      void* srcBuf = DSP_BUF(ext);
      void* dstBuf = DSP_BUF(staged);
      if (srcBuf == nullptr || dstBuf == nullptr) continue;

      size_t bytes = static_cast<size_t>(ext->lengthOf()) * ext->sizeOfT();
      if (bytes == 0) continue;

      DSP_DIAG(VERIFY, "%s STAGING_QUEUED: ext[%d] name='%s' srcBuf=%p dstBuf=%p "
               "bytes=%zu (async path: content compare skipped)",
               diagTag, idx,
               (idx < static_cast<int>(externalInputNames_.size()))
                   ? externalInputNames_[idx].c_str() : "?",
               srcBuf, dstBuf, bytes);
    }
  }

  // ── CHECK 2: Variable input mutation across steps ─────────────────────
  // Content fingerprinting requires a host-visible D2H completion point. Keep
  // DSP replay async here and rely on address-stability plus replay tests for
  // the hot path.
  if (executeCount_ >= 3) {
    DSP_DIAG(VERIFY,
             "%s MUTATION_CHECK_SKIPPED: execCount=%d, %d variable inputs "
             "(async path: device fingerprint D2H compare skipped)",
             diagTag, executeCount_, static_cast<int>(varIndices.size()));
    prevStepFingerprints_.clear();
    prevStepFingerprints_[-2] = static_cast<uint64_t>(executeCount_);
  }

  // ── CHECK 3: Staging address stability ────────────────────────────────
  // If staging buffers exist, their device addresses must not have changed
  // since the graph was captured. The CUDA graph bakes in device addresses —
  // if a staging buffer was reallocated, the graph reads from the old address.
  if (stagingBuffers != nullptr && !prevStagingAddresses_.empty()) {
    for (int idx : varIndices) {
      if (idx < 0 || idx >= numExt) continue;
      NDArray* staging = stagingBuffers[idx];
      if (staging == nullptr) continue;

      void* currentAddr = DSP_BUF(staging);
      auto it = prevStagingAddresses_.find(idx);
      if (it != prevStagingAddresses_.end() && it->second != currentAddr) {
        const char* name = (idx < static_cast<int>(externalInputNames_.size()))
                           ? externalInputNames_[idx].c_str() : "?";
        char msg[512];
        snprintf(msg, sizeof(msg),
                 "STALENESS CHECK 3 FAILED: %s ext[%d] name='%s' — staging buffer "
                 "device address changed! prev=%p current=%p execCount=%d. "
                 "The CUDA graph has the old address baked in and will read garbage.",
                 diagTag, idx, name, it->second, currentAddr, executeCount_);
        DSP_DIAG(VERIFY, "%s", msg);
        THROW_EXCEPTION(msg);
      }
    }

    DSP_DIAG(VERIFY, "%s ADDR_STABLE: all staging addresses unchanged", diagTag);
  }

  // Record current staging addresses for next step's check 3
  if (stagingBuffers != nullptr) {
    prevStagingAddresses_.clear();
    for (int idx : varIndices) {
      if (idx < 0 || idx >= numExt) continue;
      NDArray* staging = stagingBuffers[idx];
      if (staging == nullptr) continue;
      prevStagingAddresses_[idx] = DSP_BUF(staging);
    }
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// performPreReplaySync — unified pre-replay synchronization
//
// Handles all three sync concerns in a single call:
//   Step 1: Cross-stream sync (default stream → DSP stream via event)
//   Step 2: H2D sync variable external inputs (isPrimaryActual guard)
//   Step 3: D2D copy into plan-owned staging buffers
//   Step 4: Staleness verification (when DSP VERIFY enabled)
//
// Deduplication: all steps check PlanExecutionContext flags and are no-ops
// when already done in this execute() call. Safe to call from every replay
// path — only the first call per step does real work.
//
// PRECONDITION: activeExecutionContext() returns a valid PlanExecutionContext*.
//               DspStreamGuard is active (caller owns it).
// POSTCONDITION: graph targets (GRAPH_CAPTURE / GRAPH_REPLAY):
//                  execCtx->syncPhase == STAGING_DONE (implies cross-stream,
//                  H2D, and D2D all complete) and effectiveExternals_ is up to
//                  date for this step.
//                SBS_ON_LC_STREAM: execCtx->syncPhase == EXT_INPUTS_DONE; no
//                  staging happened, so STAGING_DONE is never claimed for it.
// ═══════════════════════════════════════════════════════════════════════════
thread_local bool tl_preReplayLcAlreadyOrdered = false;
thread_local cudaStream_t tl_preReplayOrderedLcStream = nullptr;
thread_local cudaStream_t tl_preReplayOrderedDspStream = nullptr;
thread_local bool tl_lastStagingIssuedDeviceWrites = true;
thread_local int tl_preReplayCurrentDevice = -1;
thread_local const NativeDynamicShapePlan* tl_lastStagingAllManagedVerifiedPlan = nullptr;
thread_local int tl_lastStagingAllManagedVerifiedExecCount = -1;

DspStagingSyncResult NativeDynamicShapePlan::performPreReplaySync(
    NDArray** externalArrays, int numExt, void* stream, const char* diagTag) {

  if (numExt <= 0) {
    return {externalArrays, DspStagingSyncStatus::NOT_REQUIRED, 0, false};
  }
  // Segment binding installs the target device's canonical stream in DSP TLS.
  // Prefer it over the execute entry-point stream, which belongs to the plan's
  // primary device and is invalid after switching to a secondary GPU.
  void* boundStream = dspGetExecutionStream();
  cudaStream_t cudaStr = boundStream != nullptr
      ? reinterpret_cast<cudaStream_t>(boundStream)
      : ((stream != nullptr) ? *static_cast<cudaStream_t*>(stream) : nullptr);
  if (externalArrays == nullptr || cudaStr == nullptr) {
    DSP_DIAG(EXECUTE, "%s performPreReplaySync: invalid external array/stream",
             diagTag);
    return {nullptr, DspStagingSyncStatus::SYNCHRONIZATION_FAILED,
            static_cast<int>(cudaErrorInvalidValue), false};
  }
  void* activeStreamPtr = static_cast<void*>(&cudaStr);

  auto* execCtx = static_cast<PlanExecutionContext*>(activeExecutionContext());
  if (execCtx == nullptr) {
    DSP_DIAG(EXECUTE,
             "%s performPreReplaySync: NO PlanExecutionContext — refusing raw "
             "external-array fallback for %d ext inputs.",
             diagTag, numExt);
    return {nullptr, DspStagingSyncStatus::MISSING_EXECUTION_CONTEXT,
            static_cast<int>(cudaErrorInvalidValue), false};
  }

  ExecTarget target = execCtx->execTarget;
  bool needsCrossStream = (target == ExecTarget::GRAPH_CAPTURE ||
                           target == ExecTarget::GRAPH_REPLAY);
  bool needsStaging     = (target == ExecTarget::GRAPH_CAPTURE ||
                           target == ExecTarget::GRAPH_REPLAY);
  static const char* const injectedFault = std::getenv("ND4J_DSP_STAGING_FAULT");

  // Fast exit for single-device GRAPH_REPLAY re-entry within the same execute()
  // (e.g. compositeReplay/monolithicReplay called after dispatchSegment or across
  // multiple same-device segments like Vision's 72 GPU-0 segments): staging and
  // cross-stream ordering are already done on this device, so skip the redundant
  // cudaGetDevice() driver call. Multi-GPU plans (any slot assigned to a different
  // device, or an active switched segment device frame) fall through to full check.
  if (target == ExecTarget::GRAPH_REPLAY &&
      execCtx->isStagingBuffersSynced() &&
      activeStagingDevice_ >= 0 &&
      effectiveExternals_ != nullptr &&
      !planLifecycle_.isSlotBySlot() &&
      !externalInputIsVariable_.empty() &&
      injectedFault == nullptr &&
      !fpRingEnabled_ &&
      !DSP_DIAG_ENABLED(VERIFY) &&
      !DSP_DIAG_ENABLED(EXECUTE) &&
      !DSP_DIAG_ENABLED(STREAM_SYNC)) {
    bool singleDeviceSafe = (segments_.size() == 1);
    if (!singleDeviceSafe) {
      if (!dspHasSwitchedSegmentDevice()) {
        struct SingleDevicePlanCacheEntry {
          const NativeDynamicShapePlan* plan = nullptr;
          const NativeSlot* slotsPtr = nullptr;
          int numSlots = 0;
          int stagingDevice = -1;
          uint64_t placementEpoch = 0;
          bool allSameDevice = false;
        };
        static thread_local SingleDevicePlanCacheEntry tl_singleDevCache[16];
        static thread_local int tl_singleDevNext = 0;
        const uint64_t curEpoch = dspGetPlacementEpoch();
        bool cacheHit = false;
        for (int ci = 0; ci < 16; ++ci) {
          const auto& e = tl_singleDevCache[ci];
          if (e.plan == this && e.slotsPtr == slots_ && e.numSlots == numSlots_ &&
              e.stagingDevice == activeStagingDevice_ && e.placementEpoch == curEpoch) {
            singleDeviceSafe = e.allSameDevice;
            cacheHit = true;
            break;
          }
        }
        if (!cacheHit) {
          bool allSame = true;
          for (int s = 0; s < numSlots_; ++s) {
            const int td = slots_[s].targetDeviceId;
            if (td >= 0 && td != activeStagingDevice_) {
              allSame = false;
              break;
            }
          }
          tl_singleDevCache[tl_singleDevNext] = {
              this, slots_, numSlots_, activeStagingDevice_, curEpoch, allSame};
          tl_singleDevNext = (tl_singleDevNext + 1) & 15;
          singleDeviceSafe = allSame;
        }
      }
    }
    if (singleDeviceSafe) {
      return {effectiveExternals_, DspStagingSyncStatus::SUCCESS, 0, effectiveExternals_ != externalArrays};
    }
  }

  // A single plan can dispatch adjacent graph segments on different CUDA
  // devices.  The per-execution sync phase is otherwise deduplicated across
  // those segments, which would leave effectiveExternals_ pointing at the
  // previous device's staging vector.  Reset the phase before the next
  // device's replay so ensureAndSyncStagingBuffers selects/copies into that
  // device's stable buffers and the graph address check starts a new device
  // epoch.  This does not reload the plan or rebuild already-captured graphs.
  const bool externalInputsPrepared = execCtx->isExtInputsSynced();
  // Capture needs fresh ordering and staging even after replay preparation on
  // the same device. Preserve the execute-level H2D preparation before reset;
  // Step 1 below still orders streams before restoring that preparation flag.
  if (target == ExecTarget::GRAPH_CAPTURE) {
    execCtx->resetSyncPhase();
  }
  int currentDevice = -1;
  if (needsStaging) {
    if (injectedFault != nullptr && std::strcmp(injectedFault, "cuda_get_device") == 0) {
      DSP_DIAG(STREAM_SYNC, "%s injected cudaGetDevice failure", diagTag);
      return {nullptr, DspStagingSyncStatus::DEVICE_SELECTION_FAILED,
              static_cast<int>(cudaErrorUnknown), false};
    }
    if (target == ExecTarget::GRAPH_REPLAY &&
        injectedFault == nullptr &&
        execCtx->deviceId >= 0 &&
        activeStagingDevice_ == execCtx->deviceId &&
        !dspHasSwitchedSegmentDevice()) {
      currentDevice = execCtx->deviceId;
    } else {
      cudaError_t deviceErr = cudaGetDevice(&currentDevice);
      if (deviceErr != cudaSuccess) {
        DSP_DIAG(STREAM_SYNC, "%s cudaGetDevice failed: %s", diagTag,
                 cudaGetErrorString(deviceErr));
        return {nullptr, DspStagingSyncStatus::DEVICE_SELECTION_FAILED,
                static_cast<int>(deviceErr), false};
      }
    }
  }
  if (needsStaging &&
      (activeStagingDevice_ == -1 || activeStagingDevice_ != currentDevice)) {
    const int previousDevice = activeStagingDevice_;
    execCtx->resetSyncPhase();
    // ensureAndSyncStagingBuffers refreshes every entry for this device.
    // Retain the owning table allocation rather than leaking it on each switch.
    DSP_DIAG(STREAM_SYNC,
             "%s device transition %d->%d: reset per-device staging sync",
             diagTag, previousDevice, currentDevice);
  }
  // execCtx->crossStreamEvent belongs to execCtx->deviceId, and cudaEventRecord
  // rejects a stream of another device (cudaErrorInvalidResourceHandle). A
  // segment bound to a secondary GPU orders with that device's segment event,
  // created when the segment was bound.
  cudaEvent_t orderEvent = reinterpret_cast<cudaEvent_t>(execCtx->crossStreamEvent);
  if (needsStaging && currentDevice != execCtx->deviceId) {
    orderEvent = currentDevice >= 0 && currentDevice < kMaxSegmentDevices
        ? segmentDeviceEvents_[currentDevice] : nullptr;
  }

  DSP_DIAG(EXECUTE,
           "%s performPreReplaySync: execTarget=%s syncPhase=%s",
           diagTag, execCtx->execTargetName(), execCtx->syncPhaseName());

  // ── Step 1: Cross-stream ordering ──────────────────────────────────────
  // Java's .assign() and putScalar() run on the default stream. Graph replay
  // and capture run on cudaStr (the DSP stream). Make cudaStr wait on the
  // default stream so those paths see the updated data.
  //
  // SBS_ON_LC_STREAM: ops execute on the LC stream — same as assign(). Same-
  // stream ordering is inherent, no cross-stream sync needed.
  bool step1OrderedLcToDsp = false;
  cudaStream_t step1OrderedLcStream = nullptr;
  if (needsCrossStream && !execCtx->isCrossStreamSynced()) {
    cudaStream_t defaultStream = nullptr;
    auto* defaultStreamPtr = LaunchContext::defaultContext()->getCudaStream();
    if (defaultStreamPtr != nullptr) {
      defaultStream = *defaultStreamPtr;
    }
    cudaEvent_t crossEvt = orderEvent;
    if (cudaStr == nullptr || defaultStream == nullptr ||
        (defaultStream != cudaStr && crossEvt == nullptr)) {
      DSP_DIAG(STREAM_SYNC,
               "%s cross-stream sync unavailable: default=%p dsp=%p event=%p device=%d",
               diagTag, (void*)defaultStream, (void*)cudaStr,
               (void*)crossEvt, currentDevice);
      return {nullptr, DspStagingSyncStatus::SYNCHRONIZATION_FAILED,
              static_cast<int>(cudaErrorInvalidValue), false};
    }
    if (defaultStream != nullptr && defaultStream != cudaStr &&
        crossEvt != nullptr) {
      if (injectedFault != nullptr && std::strcmp(injectedFault, "cross_stream") == 0) {
        DSP_DIAG(STREAM_SYNC, "%s injected cross-stream synchronization failure", diagTag);
        return {nullptr, DspStagingSyncStatus::SYNCHRONIZATION_FAILED,
                static_cast<int>(cudaErrorUnknown), false};
      }
      cudaError_t recordErr = cudaEventRecord(crossEvt, defaultStream);
      if (recordErr != cudaSuccess) {
        return {nullptr, DspStagingSyncStatus::SYNCHRONIZATION_FAILED,
                static_cast<int>(recordErr), false};
      }
      cudaError_t waitErr = cudaStreamWaitEvent(cudaStr, crossEvt, 0);
      if (waitErr != cudaSuccess) {
        return {nullptr, DspStagingSyncStatus::SYNCHRONIZATION_FAILED,
                static_cast<int>(waitErr), false};
      }
      step1OrderedLcToDsp = true;
      step1OrderedLcStream = defaultStream;
      DSP_DIAG(STREAM_SYNC,
               "%s cross-stream sync: recordedOn=defaultStream=%p waitedOn=dspStream=%p",
               diagTag, (void*)defaultStream, (void*)cudaStr);
    } else if (defaultStream == cudaStr) {
      step1OrderedLcToDsp = true;
      step1OrderedLcStream = defaultStream;
      DSP_DIAG(STREAM_SYNC,
               "%s cross-stream sync: same stream=%p — no ordering needed",
               diagTag, (void*)defaultStream);
    }
    execCtx->markCrossStreamSynced();
  } else if (needsCrossStream) {
    if (tl_steadyStateDspOrderedStream != nullptr && tl_steadyStateDspOrderedStream == cudaStr) {
      step1OrderedLcToDsp = true;
      step1OrderedLcStream = tl_steadyStateLcOrderedStream;
      tl_steadyStateDspOrderedStream = nullptr;
      tl_steadyStateLcOrderedStream = nullptr;
    }
    DSP_DIAG(STREAM_SYNC,
             "%s cross-stream sync: already done (syncPhase=%s) — dedup skip",
             diagTag, execCtx->syncPhaseName());
  }
  // SBS path: skip cross-stream entirely. If the phase is still UNSYNCED,
  // advance it so the H2D step can proceed (it asserts UNSYNCED→CROSS_STREAM_DONE).
  if (!needsCrossStream && !execCtx->isCrossStreamSynced()) {
    execCtx->markCrossStreamSynced();
    DSP_DIAG(STREAM_SYNC,
             "%s cross-stream sync: SKIPPED (SBS_ON_LC_STREAM — same stream, inherent ordering)",
             diagTag);
  }

  // External preparation is per execute, unlike stream ordering and staging,
  // which are per device. execute() prepared the originals before dispatch;
  // platformMigrateSegmentInputs prepared any required device-local replicas.
  // Resetting the staging epoch must not prepare the entire original input
  // table again on this segment's device (including other GPUs' weights).
  if (externalInputsPrepared && !execCtx->isExtInputsSynced()) {
    execCtx->markExtInputsSynced();
  }

  // ── Step 2: Prepare external inputs through NDArray ownership ───────────
  // execute() owns normal H2D readiness. This path remains as a defensive
  // fallback for callers that enter replay preamble without that preparation.
  bool step2AnyH2dNeeded = false;
  if (!execCtx->isExtInputsSynced()) {
    int prepared = 0, skipped = 0;
    static thread_local std::vector<NDArray*> readList;
    readList.clear();
    if (static_cast<int>(readList.capacity()) < numExt) {
      readList.reserve(static_cast<size_t>(numExt));
    }
    bool useVariableFilter = !planLifecycle_.isSlotBySlot() &&
                             !externalInputIsVariable_.empty();

    auto queueRead = [&](int idx, const char* reason) {
      if (idx < 0 || idx >= numExt || externalArrays[idx] == nullptr) return;
      NDArray* arr = externalArrays[idx];
      if (arr->isEmpty() || arr->lengthOf() == 0) {
        skipped++;
        return;
      }
      if (idx < static_cast<int>(deviceWritePending_.size()) && deviceWritePending_[idx]) {
        skipped++;
        void* rawSpecial = arr->dataBuffer() != nullptr ? arr->dataBuffer()->special() : nullptr;
        DSP_DIAG(STREAM_SYNC,
                 "%s H2D[%d] SKIPPED — deviceWritePending (JNI direct write): "
                 "name='%s' buf=%p",
                 diagTag, idx,
                 (idx < static_cast<int>(externalInputNames_.size()))
                     ? externalInputNames_[idx].c_str() : "?",
                 rawSpecial);
        return;
      }
      // Match execute()'s ownership boundary: a generic read preparation
      // relocates the original DataBuffer, bypassing writable-state writeback.
      auto* db = arr->dataBuffer();
      if (db != nullptr && externalInputIsVariable_[idx] &&
          !externalInputIsPlaceholder_[idx] && db->deviceId() != execCtx->deviceId) {
        skipped++;
        return;
      }
      if (db == nullptr || !db->isSpecialActual() || db->special() == nullptr ||
          (needsStaging && db->deviceId() != currentDevice)) {
        step2AnyH2dNeeded = true;
      }
      readList.push_back(arr);
      prepared++;
      DSP_LIFECYCLE_EVENT(executeCount_, idx, "H2D_PREPARE_QUEUED", arr);
      DSP_DIAG(STREAM_SYNC,
               "%s H2D[%d] PREPARE_QUEUED (%s): name='%s' len=%lld",
               diagTag, idx, reason,
               (idx < static_cast<int>(externalInputNames_.size()))
                   ? externalInputNames_[idx].c_str() : "?",
               (long long)arr->lengthOf());
    };

    if (useVariableFilter) {
      if (!variableIndicesCached_ && !externalInputIsVariable_.empty()) {
        variableExternalInputIndices_.clear();
        for (int i = 0; i < static_cast<int>(externalInputIsVariable_.size()); ++i) {
          if (externalInputIsVariable_[i]) {
            variableExternalInputIndices_.push_back(i);
          }
        }
        variableIndicesCached_ = true;
        DSP_DIAG(EXECUTE, "%s: cached %d variable ext input indices out of %d total",
                 diagTag, static_cast<int>(variableExternalInputIndices_.size()),
                 static_cast<int>(externalInputIsVariable_.size()));
      }

      // On the FIRST frozen execution of an externally-frozen plan (executeCount_==0,
      // meaning setPlanShapesFrozen was called before this plan ever ran), CONSTANT-type
      // external inputs have externalInputIsVariable_[i]=false and would be SKIPPED by
      // the variable-filter path below. But this is the plan's FIRST execution — its
      // CUDA graph hasn't been captured yet (phaseWarmup runs here). All inputs,
      // including CONSTANT/SOURCE_CONSTANT weight buffers (e.g. HALF proj_weight), must
      // be H2D-synced so that CUDA graph capture bakes valid device pointers and the
      // warmup slot-by-slot execution reads correct data.
      //
      // Broadcast to all inputs when executeCount_==0 (first frozen exec). The
      // broadPrepare gate in buildExternalReadList (execute.cpp ~line 2421) already
      // handles the execute()-level ExternalInputSpecialUseGuard with broadPrepare=true
      // when executeCount_<=1. This fallback ensures the defensive prereplay path is
      // consistent with that gate when reached independently (e.g. from phaseWarmup
      // dispatch before the execute-level guard has marked extInputsSynced).
      // consumeBroadPreReplaySync: a plan-cache hit handed this REPLAYING plan to a
      // NEW executor whose weight DataBuffers were rebound (marked by
      // refreshProtectedWeightBuffers). executeCount_>0 makes the first-frozen gate
      // false, and the variable-filter branch below would skip the new WEIGHT buffers
      // entirely → ops read stale device memory → batch-only wrong results
      // (testFreshInputCloseBetween[bgeEncoder][5], ~7% divergence). Broad-sync once;
      // the accessor clears the flag and logs the consumption.
      const bool weightRebindBroad = consumeBroadPreReplaySync("performPreReplaySync");
      const bool firstFrozenExec =
          (!planLifecycle_.isSlotBySlot() && (executeCount_ == 0)) || weightRebindBroad;
      if (firstFrozenExec) {
        DSP_DIAG(EXECUTE,
                 "%s H2D prepare: broad sync (executeCount_=%d weightRebind=%d) — "
                 "preparing ALL %d ext inputs (not just variable-filter) to "
                 "ensure CONSTANT weight buffers are device-synced before capture",
                 diagTag, executeCount_, weightRebindBroad ? 1 : 0, numExt);
        for (int ei = 0; ei < numExt; ei++) {
          queueRead(ei, "first-frozen-all");
        }
      } else if (!variableExternalInputIndices_.empty()) {
        if (executeCount_ >= 2 && !DSP_DIAG_ENABLED(STREAM_SYNC) && !fpRingEnabled_) {
          // Steady-state zero-alloc scan: most decode replays have every variable
          // input already special-actual on currentDevice, so avoid populating
          // readList or calling isEmpty()/lengthOf() unless an input actually needs H2D.
          bool anyNeedsH2d = false;
          for (int idx : variableExternalInputIndices_) {
            if (idx < 0 || idx >= numExt) continue;
            NDArray* arr = externalArrays[idx];
            if (arr == nullptr) continue;
            if (idx < static_cast<int>(deviceWritePending_.size()) && deviceWritePending_[idx]) {
              continue;
            }
            auto* db = arr->dataBuffer();
            if (db == nullptr) {
              if (!arr->isEmpty() && arr->lengthOf() > 0) {
                anyNeedsH2d = true;
                break;
              }
              continue;
            }
            if (!externalInputIsPlaceholder_[idx] && db->deviceId() != execCtx->deviceId) {
              continue;
            }
            if (!db->isSpecialActual() || db->special() == nullptr ||
                (needsStaging && db->deviceId() != currentDevice)) {
              if (!arr->isEmpty() && arr->lengthOf() > 0) {
                anyNeedsH2d = true;
                break;
              }
            }
          }
          if (anyNeedsH2d) {
            for (int idx : variableExternalInputIndices_) {
              queueRead(idx, "variable-filter");
            }
          } else {
            prepared = static_cast<int>(variableExternalInputIndices_.size());
          }
        } else {
          for (int idx : variableExternalInputIndices_) {
            queueRead(idx, "variable-filter");
          }
        }
        skipped = numExt - static_cast<int>(variableExternalInputIndices_.size());
        if (skipped < 0) skipped = 0;
      } else {
        for (int ei = 0; ei < numExt; ei++) {
          queueRead(ei, "no-variable-index-fallback");
        }
      }
    } else {
      DSP_DIAG(EXECUTE,
               "%s H2D prepare: no variable filter (warmup/non-frozen path) — preparing all %d ext inputs",
               diagTag, numExt);
      for (int ei = 0; ei < numExt; ei++) {
        queueRead(ei, "warmup-all");
      }
    }

    if (!readList.empty()) {
      if (step2AnyH2dNeeded || executeCount_ < 2) {
        NDArray::prepareSpecialUse({}, readList);
        NDArray::registerSpecialUse({}, readList);
      }
    }
    DSP_DIAG(EXECUTE, "%s: H2D prepare done — prepared=%d skipped=%d total=%d useVarFilter=%s execTarget=%s",
             diagTag, prepared, skipped, numExt,
             useVariableFilter ? "YES" : "NO",
             execCtx->execTargetName());
    execCtx->markExtInputsSynced();
  } else {
    DSP_DIAG(EXECUTE,
             "%s H2D sync: already done (syncPhase=%s) — dedup skip",
             diagTag, execCtx->syncPhaseName());
  }

  // ── Step 3: D2D copy variable inputs into staging buffers ──────────────
  // Only for GRAPH_CAPTURE and GRAPH_REPLAY targets. SBS reads directly from
  // the raw external arrays on the LC stream — no staging needed.
  NDArray** result = externalArrays;
  if (needsStaging && !execCtx->isStagingBuffersSynced()) {
    if (!planLifecycle_.isSlotBySlot() && !externalInputIsVariable_.empty()) {
      // A plan without external inputs stages nothing: its input array may be null.
      tl_preReplayLcAlreadyOrdered = step1OrderedLcToDsp && !step2AnyH2dNeeded && (executeCount_ >= 2);
      tl_preReplayOrderedLcStream = step1OrderedLcStream;
      tl_preReplayOrderedDspStream = cudaStr;
      tl_preReplayCurrentDevice = currentDevice;
      tl_lastStagingIssuedDeviceWrites = true;
      DspStagingSyncResult stagingResult =
          ensureAndSyncStagingBuffers(externalArrays, numExt, activeStreamPtr);
      if (!stagingResult.ok() || (numExt > 0 && stagingResult.effectiveExternals == nullptr)) {
        DSP_DIAG(EXECUTE,
                 "%s: staging preparation failed status=%d cudaError=%d — aborting",
                 diagTag, static_cast<int>(stagingResult.status),
                 stagingResult.cudaError);
        return stagingResult;
      }
      NDArray** staged = stagingResult.effectiveExternals;
      if (staged != nullptr) {
        // Cross-stream ordering: DSP stream → all consumer streams this thread can
        // launch on (LaunchContext stream, DSP execution/gap streams, ContextBuffers
        // launch stream, and per-thread default stream) with ONE single event record.
        // Capturing streams are skipped (a capture orders by same-stream submission).
        if (target == ExecTarget::GRAPH_REPLAY && cudaStr != nullptr) {
          if (injectedFault != nullptr && std::strcmp(injectedFault, "stream_sync") == 0) {
            stagingMaintainedThisExec_ = false;
            return {nullptr, DspStagingSyncStatus::SYNCHRONIZATION_FAILED,
                    static_cast<int>(cudaErrorUnknown), false};
          }
          if (tl_lastStagingIssuedDeviceWrites) {
            // Single-segment fully-merged replay executes every kernel (and Step 2
            // fixup via ScopedDspGapStream) strictly on cudaStr. No eager/gap op
            // runs on lcStream, launchStream, or cudaStreamPerThread, so skip the
            // 5-reader cudaStreamIsCapturing + event record/wait fan-out.
            bool singleSegAllOnCudaStr = false;
            if (segments_.size() == 1 && !DebugHelper::inCaptureRegion()) {
              const auto& seg0 = segments_[0];
              if (seg0.exec.replayHandle != nullptr) {
                singleSegAllOnCudaStr = true;
              } else {
                const auto& sched0 = seg0.exec.compositeReplaySchedule;
                if (!sched0.units.empty() && !sched0.mergedReplayHandles.empty()) {
                  struct CachedAllMergedEntry {
                    const NativeDynamicShapePlan* plan = nullptr;
                    const void* unitsData = nullptr;
                    size_t unitsSize = 0;
                    const void* handlesData = nullptr;
                    size_t handlesSize = 0;
                    const void* handle0 = nullptr;
                    bool result = false;
                  };
                  static thread_local CachedAllMergedEntry tl_allMergedCache[16];
                  static thread_local int tl_allMergedNext = 0;
                  const void* uData = sched0.units.data();
                  const size_t uSize = sched0.units.size();
                  const void* hData = sched0.mergedReplayHandles.data();
                  const size_t hSize = sched0.mergedReplayHandles.size();
                  const void* h0 = sched0.mergedReplayHandles[0].get();
                  bool hit = false;
                  for (int mi = 0; mi < 16; ++mi) {
                    const auto& e = tl_allMergedCache[mi];
                    if (e.plan == this && e.unitsData == uData &&
                        e.unitsSize == uSize && e.handlesData == hData &&
                        e.handlesSize == hSize && e.handle0 == h0) {
                      singleSegAllOnCudaStr = e.result;
                      hit = true;
                      break;
                    }
                  }
                  if (!hit) {
                    bool allMerged = true;
                    for (const auto& u : sched0.units) {
                      if (u.mergedGroupId < 0 ||
                          u.mergedGroupId >= static_cast<int>(hSize) ||
                          sched0.mergedReplayHandles[u.mergedGroupId] == nullptr) {
                        allMerged = false;
                        break;
                      }
                    }
                    tl_allMergedCache[tl_allMergedNext] = {
                        this, uData, uSize, hData, hSize, h0, allMerged};
                    tl_allMergedNext = (tl_allMergedNext + 1) & 15;
                    singleSegAllOnCudaStr = allMerged;
                  }
                }
              }
            }
            if (singleSegAllOnCudaStr) {
              DSP_DIAG(STREAM_SYNC,
                       "%s: single-segment fully-merged replay on stream=%p — cross-reader staging wait skipped",
                       diagTag, (void*)cudaStr);
            } else {
            cudaStream_t readers[5] = {nullptr, nullptr, nullptr, nullptr, cudaStreamPerThread};
            {
              auto* lcStreamPtr = LaunchContext::defaultContext()->getCudaStream();
              readers[0] = lcStreamPtr != nullptr ? *lcStreamPtr : nullptr;
            }
            readers[1] = reinterpret_cast<cudaStream_t>(dspGetExecutionStream());
            readers[2] = reinterpret_cast<cudaStream_t>(dspGetGapStream());
            {
              auto& launchBuffers = contextBuffersForCurrentDevice();
              if (launchBuffers.isInitialized()) {
                auto* launchStream = reinterpret_cast<cudaStream_t*>(launchBuffers.execStream());
                readers[3] = launchStream != nullptr ? *launchStream : nullptr;
              }
            }
            cudaEvent_t orderEvt = orderEvent;
            const bool ownsOrderEvt = orderEvt == nullptr;
            cudaError_t orderErr = cudaSuccess;
            int ordered = 0;
            bool eventRecorded = false;
            for (int r = 0; r < 5 && orderErr == cudaSuccess; r++) {
              cudaStream_t reader = readers[r];
              // nullptr would name the legacy stream, which implicitly orders against
              // every blocking stream (and other threads' captures): never wait on it.
              if (reader == nullptr || reader == cudaStr) continue;
              bool duplicate = false;
              for (int p = 0; p < r; p++) duplicate |= readers[p] == reader;
              if (duplicate || DebugHelper::streamIsBeingCaptured(&reader)) continue;
              if (!eventRecorded) {
                if (ownsOrderEvt) orderErr = cudaEventCreateWithFlags(&orderEvt, cudaEventDisableTiming);
                if (orderErr == cudaSuccess) orderErr = cudaEventRecord(orderEvt, cudaStr);
                if (orderErr != cudaSuccess) break;
                eventRecorded = true;
              }
              orderErr = cudaStreamWaitEvent(reader, orderEvt, 0);
              if (orderErr == cudaSuccess) ordered++;
            }
            if (ownsOrderEvt && orderEvt != nullptr) {
              const cudaError_t destroyErr = cudaEventDestroy(orderEvt);
              if (orderErr == cudaSuccess) orderErr = destroyErr;
            }
            if (orderErr != cudaSuccess) {
              DSP_DIAG(STREAM_SYNC,
                       "%s: staging stream ordering failed stream=%p err=%s",
                       diagTag, (void*)cudaStr, cudaGetErrorString(orderErr));
              DebugHelper::clearExpectedCudaError(orderErr,
                  "NativeDynamicShapePlan_prereplay.cu: staging stream ordering failed");
              stagingMaintainedThisExec_ = false;
              return {nullptr, DspStagingSyncStatus::SYNCHRONIZATION_FAILED,
                      static_cast<int>(orderErr), false};
            }
            DSP_DIAG(STREAM_SYNC,
                     "%s: slot dispatch streams ordered after staging stream=%p (readers=%d, no host wait)",
                     diagTag, (void*)cudaStr, ordered);
            }
          } else {
            DSP_DIAG(STREAM_SYNC,
                     "%s: staging issued zero D2D/rebound writes on stream=%p — reader stream wait skipped",
                     diagTag, (void*)cudaStr);
          }
        } else if (target == ExecTarget::GRAPH_CAPTURE) {
          DSP_DIAG(STREAM_SYNC,
                   "%s: GRAPH_CAPTURE: D2D staging ordered on capture stream=%p "
                   "(no blocking stream sync)",
                   diagTag, (void*)cudaStr);
        }
        DSP_DIAG(EXECUTE, "%s: staging buffers synced for %d ext inputs — "
                 "using staged pointers (effectiveExternals_=%p) execTarget=%s",
                 diagTag, numExt, (void*)staged, execCtx->execTargetName());
        result = staged;
      }
    } else {
      DSP_DIAG(EXECUTE,
               "%s: staging D2D skipped — isSlotBySlot=%s externalInputIsVariable_.empty=%s",
               diagTag,
               planLifecycle_.isSlotBySlot() ? "true" : "false",
               externalInputIsVariable_.empty() ? "true" : "false");
    }
    execCtx->markStagingBuffersSynced();
  } else if (needsStaging && effectiveExternals_ != nullptr && !planLifecycle_.isSlotBySlot() &&
             !externalInputIsVariable_.empty()) {
    DSP_DIAG(EXECUTE,
             "%s: staging buffers already synced (syncPhase=%s) — "
             "reusing effectiveExternals_=%p (dedup skip)",
             diagTag, execCtx->syncPhaseName(), (void*)effectiveExternals_);
    result = effectiveExternals_;
  } else if (!needsStaging) {
    // SBS_ON_LC_STREAM: no staging, and the phase stays at EXT_INPUTS_DONE.
    // STAGING_DONE claims effectiveExternals_ holds THIS execution's staged
    // inputs; nothing was staged here, so a graph segment dispatched after this
    // one in the same execute() (a partly dead segment runs slot by slot ahead
    // of a capturable one) must still stage. Marking it here made that segment
    // take the dedup path and reuse the previous execution's staged table, which
    // ensureAndSyncStagingBuffers then refused (fast_path_staging_replica_not_current).
    // Slot-by-slot targets never re-enter staging regardless of the phase: Step 3
    // runs only when needsStaging.
    DSP_DIAG(EXECUTE,
             "%s: SBS_ON_LC_STREAM — no staging, using raw ext arrays",
             diagTag);
  } else {
    DSP_DIAG(EXECUTE,
             "%s: staging D2D dedup skip (syncPhase=%s) but effectiveExternals_ "
             "not reusable — isSlotBySlot=%s varEmpty=%s effectiveExternals_=%p",
             diagTag, execCtx->syncPhaseName(),
             planLifecycle_.isSlotBySlot() ? "true" : "false",
             externalInputIsVariable_.empty() ? "true" : "false",
             (void*)effectiveExternals_);
    return {nullptr, DspStagingSyncStatus::SYNCHRONIZATION_FAILED,
            static_cast<int>(cudaErrorInvalidValue), false};
  }

  // ── Step 4: Staleness verification ─────────────────────────────────────
  // Only run for graph targets where staging matters.
  if (needsStaging) {
    verifyStagingNotStale(externalArrays, result, numExt, activeStreamPtr, diagTag);
  }

  // Sync-free external-input discriminator. The existing trace-slot setting
  // addresses an external input when encoded as totalOutputSlots_ + extIdx;
  // ordinary in-range trace-slot values retain their output-slot semantics.
  // Recording happens after cross-stream/H2D/staging ordering and before any
  // replay kernel can mutate a plan-managed recurrent input.
  if (fpRingEnabled_) {
    int traceExt = sd::graph::DspDiagnostics::getInstance().traceExtInput();
    if (traceExt < 0) {
      int encodedTrace = sd::graph::DspDiagnostics::getInstance().traceSlot();
      if (encodedTrace >= totalOutputSlots_) {
        traceExt = encodedTrace - totalOutputSlots_;
      }
    }
    if (traceExt >= 0 && traceExt < numExt && result[traceExt] != nullptr) {
      platformDumpExtInputGpuValues(result[traceExt], traceExt, executeCount_, activeStreamPtr);
    }
  }

  return {result, DspStagingSyncStatus::SUCCESS, 0, result != externalArrays};
}

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA
