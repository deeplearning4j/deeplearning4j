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
 * NativeDynamicShapePlan — CPU Platform Dispatch Stubs
 *
 * Provides CPU-only fallback implementations for the platform dispatch
 * methods declared in NativeDynamicShapePlan.h. On GPU builds, the real
 * implementations in the platform-specific .cu file are linked instead.
 *
 * For GPU-only features with no CPU hardware analog (GPU error checking via
 * cudaGetLastError, CUDA-graph capture buffers, cross-device migration,
 * CudaMemoryPool bookkeeping), these are no-ops that return safe defaults.
 * For features with real CPU fallbacks (KV scatter, segment execution, the
 * frozen fast path below — which is a real ~100-line dispatch into the
 * compiled OneDNN/OpenVINO backend, not a no-op — and batched-GEMM execution,
 * which reuses each group member's own op dispatch instead of a fused
 * batched kernel), real CPU implementations are provided.
 */

#include <graph/NativeDynamicShapePlan.h>
#include <graph/ModeContract.h>
#include <graph/PlanExecutionContext.h>
#include <graph/GraphBackend.h>
#include <graph/GraphBackendResolver.h>
#include <cstring>
#include <graph/GraphReplayHandle.h>
#include <graph/cpu/FunctionalReplayHandle.h>
#include <graph/DspPhaseUtils.h>
#include <graph/DspSegmentLifecycle.h>
#include <graph/DspSegmentHelpers.h>
#include <graph/WrittenInputOverlap.h>
#include <graph/DspHashUtils.h>
#include <graph/RoutingPolicySegmentHelpers.h>
#include <execution/KernelStatusRecord.h>
#include <execution/LaunchContext.h>
#include <helpers/MmulHelper.h>
#include <config.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <ops/declarable/OpRegistrator.h>

#if HAVE_ONEDNN
#include <graph/cpu/OneDnnGraphBackend.h>
#endif
#if HAVE_OPENVINO
#include <graph/cpu/OpenVinoGraphBackend.h>
#endif

namespace sd {
namespace graph {

namespace {

Status cpuPlanFailure(const std::string& detail) {
  const std::string message =
      detail + " [DSP status=KERNEL_FAILURE (50)]";
  auto* errorReference = LaunchContext::defaultContext()->errorReference();
  errorReference->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
  errorReference->setErrorMessage(message);
  return Status::KERNEL_FAILURE;
}

}  // namespace

using SegmentLifecycleState = GraphSegmentExec::SegmentLifecycleState;

// ── Frozen fast path: skip segment loop overhead on CPU ─────────────────────
//
// When shapes are frozen and all segments have resolved CPU backends,
// skip the full phaseReplay() segment iteration + lifecycle checks and
// go directly to backend execution. This eliminates per-step overhead
// from segment dispatch, phase guards, and diagnostic logging.
//
// On GPU this fast path launches a CUDA graph. On CPU it re-executes
// the compiled backend (OneDNN graph, OpenVINO model, MLIR JIT, etc.)
// directly — the compilation artifact is reused, only the compute runs.

Status NativeDynamicShapePlan::platformTryFrozenFastPath(
    NDArray** externalInputs, int numExternalInputs,
    NDArray** requestedOutputs, int numRequestedOutputs, void* stream,
    const std::vector<bool>* deliverOutputs) {

  // Soft preconditions — return MAYBE so the caller falls through to normal execution.
  if (ModeContract::forMode(graphExecutionMode_).isSlotBySlot || planLifecycle_.isSlotBySlot()) {
    return Status::MAYBE;
  }
  if (executeCount_ < 2) {
    return Status::MAYBE;
  }
  // CPU/mobile steady state accepts direct compiled artifacts and real replay
  // handles, but never terminal or implicit slot-by-slot segments.
  if (!planLifecycle_.isInFrozenOrReplayState() ||
      !allFrozenDispatchUnitsReady()) {
    return Status::MAYBE;
  }
  if (hasDynamicSegmentBoundaries_) {
    return Status::MAYBE;
  }
  if (!ModeContract::forMode(graphExecutionMode_).allowsFrozenFastPath) {
    return Status::MAYBE;
  }

  DSP_DIAG(EXECUTE, "CPU_FROZEN_FAST_PATH: segments=%d executeCount=%d",
           (int)segments_.size(), executeCount_);

  // Execute all segments using their resolved backends (OneDNN/OpenVINO)
  // when available. Functional replay segments must keep using their recorded
  // program here; routing them through the generic slot loop would make the
  // frozen fast path silently bypass the recorder.
  // Graph backends fuse multiple ops into optimized subgraphs, dramatically
  // reducing per-op dispatch overhead (1761 individual calls → ~dozens of fused calls).
  auto* runAccounting = static_cast<PlanExecutionContext*>(activeExecCtx_);
  for (auto& seg : segments_) {
    // All-frozen-constant segments: outputs already populated from warmup.
    if (seg.def.allFrozenConstants) {
      seg.exec.executionCount++;
      continue;
    }
    const SegmentRunProbe runProbe(seg, totalGraphReplays_);
    Status status;
    if (seg.def.selectedBackend == SelectedBackend::EMULATED_REPLAY) {
      status = executeSegmentEmulatedReplay(
          seg, externalInputs, numExternalInputs, stream);
    } else if (seg.resolvedGraphBackend != nullptr) {
      // Fast path: backend already compiled — execute via executeSegmentWithSpecificBackend
      // which installs the NativeSlotExecutor for native-deferred ops (rope, attention).
      // Calling backend->executeSegment() directly would skip NativeSlotExecutor setup
      // and cause native-deferred ops to fail with KERNEL_FAILURE.
      // A pre-execution rejection returns MAYBE below for re-resolution, so the reason the backend may have
      // published (OneDnnGraphBackend's rejectBoundary) is restored away: the normal path decides this execution.
      sd::ErrorReference* attemptErrors = LaunchContext::defaultContext()->errorReference();
      const char* messageBeforeAttempt = attemptErrors->errorMessage();
      const std::string attemptMessage =
          messageBeforeAttempt == nullptr ? std::string() : std::string(messageBeforeAttempt);
      DspExecutionResult backendResult = executeSegmentWithSpecificBackend(
          seg, seg.resolvedGraphBackend, externalInputs, numExternalInputs,
          stream);
      status = backendResult.status;
      if (backendResult.preExecutionRejection()) {
        attemptErrors->setErrorMessage(attemptMessage);
        DSP_DIAG(EXECUTE,
                 "CPU_FROZEN: backend rejected seg[%d-%d] before execution; "
                 "returning MAYBE for ordered backend re-resolution",
                 seg.def.startSlot, seg.def.endSlot);
        return Status::MAYBE;
      }
      if (status != Status::OK) {
        DSP_DIAG(EXECUTE,
                 "CPU_FROZEN: resolved graph backend failed seg[%d-%d]; "
                 "post-start failover is forbidden",
                 seg.def.startSlot, seg.def.endSlot);
      }
    } else {
      DSP_DIAG(EXECUTE,
               "CPU_FROZEN: seg[%d-%d] has no explicit steady-state artifact",
               seg.def.startSlot, seg.def.endSlot);
      status = cpuPlanFailure(
          "CPU frozen DSP path found no explicit compiled/replay artifact for "
          "segment [" + std::to_string(seg.def.startSlot) + "-" +
          std::to_string(seg.def.endSlot) + "]");
    }
    runProbe.count(runAccounting, seg, totalGraphReplays_, status);
    if (status != Status::OK) {
      return status;
    }
  }

  // Populate requestedOutputs from outputSlots_ — mirrors the CUDA fast path
  // (NativeDynamicShapePlan_cuda.cu lines 361-368). Without this, the caller
  // receives all-nullptr outputs and Java sees all-zero arrays. Outputs outside
  // the caller's delivery mask stay in their slots and are returned as nullptr,
  // the same contract as the CUDA and Vulkan fast paths.
  for (int i = 0; i < numRequestedOutputs; i++) {
    int slotIdx = requestedOutputSlotIndices_[i];
    if (deliverOutputs != nullptr && !(*deliverOutputs)[i]) {
      requestedOutputs[i] = nullptr;
    } else if (slotIdx >= 0 && slotIdx < totalOutputSlots_) {
      requestedOutputs[i] = outputSlots_[slotIdx];
    } else {
      requestedOutputs[i] = nullptr;
    }
  }

  executeCount_++;
  return Status::OK;
}

// ── Pre-execute setup: no GPU-specific work on CPU ──────────────────────────

void NativeDynamicShapePlan::platformPreExecuteSetup(
    NDArray** externalInputs, int numExternalInputs, void* stream) {
  // No GPU-specific work on CPU. Arrays persist (one array per slot).
}

// ── Segment cache retention: check capturability on CPU ─────────────────────

bool NativeDynamicShapePlan::platformShouldKeepSegmentCache(const GraphSegment& seg) const {
  if (seg.exec.replayHandle && seg.exec.replayHandle->isReady()) return true;
  if (seg.def.isCapturable && !seg.exec.compilationFailed) return true;
  return false;
}

// ── Eager precompilation: compile all resolved graph-backend segments ────────
//
// On GPU, this triggers parallel Triton/NVRTC compilation. On CPU, we eagerly
// resolve and compile graph backends (oneDNN, OpenVINO, NNAPI, ACL, etc.) for
// all segments during phaseCompile() instead of lazily on second execution.
// This moves compilation latency out of the hot path.

void NativeDynamicShapePlan::platformPrecompileSegments(
    NDArray** externalInputs, int numExternalInputs) {
  DSP_REQUIRE_PLAN_PHASE_AT_MOST(PlanPhase::SHAPES_FROZEN, "platformPrecompileSegments");

  const auto& chain = getGraphBackendCandidates();
  const GraphBackendRequest request = makeGraphBackendRequest();
  if (chain.empty()) {
    DSP_DIAG(COMPILE, "platformPrecompileSegments: no graph backends resolved, skipping");
    return;
  }

  const auto planningPolicy =
      GraphBackendResolver::aggregatePlanningPolicy(request, chain);
  if (planningPolicy.requiresPrecommitFunctionalWarmup) {
    // Calibration backends cannot all be compiled from one earlier functional
    // snapshot: compiled upstream quantization changes the values observed by
    // downstream boundaries. Dispatch one complete frozen pass in graph order.
    // Each graph segment compiles immediately before its first device execution,
    // while explicit-replay/native ranges materialize the intervening values.
    // phaseCompile applies the atomic plan seal only after this pass succeeds.
    DSP_DIAG(COMPILE,
             "PROGRESSIVE_CALIBRATION_PASS_BEGIN segments=%d",
             static_cast<int>(segments_.size()));
    int dispatched = 0;
    for (auto& seg : segments_) {
      bool usedGraph = false;
      const Status status = dispatchSegment(
          seg, externalInputs, numExternalInputs, nullptr, usedGraph);
      if (status != Status::OK) {
        DSP_THROW(
            COMPILE,
            "PROGRESSIVE_CALIBRATION_PASS_FAILED seg[%d-%d] status=%s (%d)",
            seg.def.startSlot, seg.def.endSlot, dsp::dspStatusName(status),
            static_cast<int>(status));
      }
      ++dispatched;
    }
    DSP_DIAG(COMPILE,
             "PROGRESSIVE_CALIBRATION_PASS_DONE dispatched=%d",
             dispatched);
    return;
  }

  int compiled = 0, skipped = 0, replayFallback = 0, failed = 0;
  const bool allowsReplayFallback =
      ModeContract::forMode(graphExecutionMode_).allowsFallback;
  for (auto& seg : segments_) {
    // CPU precompilation is only valid for segments explicitly resolved to
    // GRAPH_BACKEND.
    if (seg.def.selectedBackend != SelectedBackend::GRAPH_BACKEND) {
      skipped++;
      continue;
    }
    // Skip segments that already have a resolved backend
    if (seg.resolvedGraphBackend != nullptr) {
      skipped++;
      continue;
    }
    // Skip non-capturable or already-failed segments
    if (!seg.def.isCapturable || seg.exec.compilationFailed) {
      skipped++;
      continue;
    }
    // Skip segments that haven't been warmed up (no shape info yet)
    if (seg.exec.executionCount == 0) {
      skipped++;
      continue;
    }

    const LongType segShapeKey =
        computeSegmentShapeKey(seg, externalInputs, numExternalInputs);
    seg.def.shapeKeyState.recordComputed(segShapeKey);

    const GraphBackendRequest segmentRequest = makeSegmentGraphBackendRequest(seg);
    const auto lowering = GraphBackendResolver::lowerSegment(
        segmentRequest, segmentGraphBackendCandidates(seg), seg.resolvedGraphBackend, seg, slots_,
        seg.def.startSlot, seg.def.endSlot, externalInputs, numExternalInputs,
        outputSlots_, totalOutputSlots_, segShapeKey, numSlots_,
        requestedOutputSlotIndices_, numRequestedOutputs_);
    if (lowering.succeeded()) {
      seg.setResolvedGraphBackend(lowering.backend, segmentRequest);
      // ADR-0141: a sealed segment never binds a written input that partially overlaps one of its outputs.
      if (!seg.exec.segPhase.isSealed())
        sd::graph::requireSegmentWrittenInputsDisjoint(slots_, seg.def.startSlot, seg.def.endSlot, externalInputs,
                                                       numExternalInputs, outputSlots_, totalOutputSlots_,
                                                       "precompile seal");
      seg.exec.cachedShapeKey = segShapeKey;
      seg.def.shapeKeyState.markCompiled(segShapeKey);
      if (seg.resolvedGraphBackendPolicy.artifactKind ==
              GraphBackendArtifactKind::DIRECT_COMPILED &&
          seg.compiledGraphBackendArtifactOwner == lowering.backend &&
          seg.compiledGraphBackendArtifactShapeKey == segShapeKey &&
          seg.compiledGraphBackendArtifact && !seg.exec.segPhase.isSealed()) {
        SegmentLifecycle::markDirectGraphBackendCompiled(
            seg.exec, lowering.backend->name(), segShapeKey,
            seg.def.startSlot, seg.def.endSlot);
      } else if (seg.resolvedGraphBackendPolicy.artifactKind ==
                     GraphBackendArtifactKind::BACKEND_REPLAY_HANDLE &&
                 seg.exec.replayHandle && seg.exec.replayHandle->isReady() &&
                 !seg.exec.segPhase.isSealed()) {
        SegmentLifecycle::markBackendReplayHandleSealed(
            seg.exec, lowering.backend->name(), segShapeKey,
            seg.def.startSlot, seg.def.endSlot);
      }
      compiled++;
      DSP_DIAG(COMPILE,
               "platformPrecompileSegments: seg[%d-%d] compiled by %s",
               seg.def.startSlot, seg.def.endSlot, lowering.backend->name());
    } else if (lowering.prerequisiteBlocked()) {
      failed++;
      const std::string message =
          std::string("graph backend compilation prerequisite missing for ") +
          lowering.prerequisiteBlockedBackend->name() + " seg[" +
          std::to_string(seg.def.startSlot) + "-" +
          std::to_string(seg.def.endSlot) + "]: " +
          lowering.prerequisiteFailureReason;
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
          message.c_str());
      DSP_THROW(COMPILE, "%s", message.c_str());
    } else if (segmentRequest.explicitSegmentOverride) {
      // An override pins the backend; the explicit-replay tier below belongs to
      // the resolver's own choice and never absorbs a pinned backend's rejection.
      SegmentLifecycle::markFailed(seg.exec, "override_backend_rejected_lowering",
                                   seg.def.startSlot, seg.def.endSlot);
      std::string reasons;
      if (!lowering.attempts.empty()) {
        for (const auto& entry : lowering.attempts.back().audit) {
          if (entry.wasCompiled || entry.isNativeHandled) continue;
          if (!reasons.empty()) reasons += "; ";
          reasons += "slot " + std::to_string(entry.slotIndex) + " " + entry.opName + ": " + entry.reason;
        }
      }
      // The pin is the caller's segment override or an ADR-0167 routing-policy rule; name which. A
      // plain string throw, not DSP_THROW: its 512-byte buffer would truncate the per-slot reasons.
      const std::string pinLabel =
          !seg.def.backendOverride.empty()
              ? "backend override '" + seg.def.backendOverride + "'"
              : "nd4j.dsp.opBackendPriority rule '" +
                    sd::graph::graphLaneRoutingSegmentPinRule(
                        slots_[seg.def.startSlot],
                        sd::graph::representativeOutputDtype(slots_[seg.def.startSlot], outputSlots_,
                                                             totalOutputSlots_)) +
                    "'";
      const std::string pinDetail =
          "platformPrecompileSegments: seg[" + std::to_string(seg.def.startSlot) + "-" +
          std::to_string(seg.def.endSlot) + "] " + pinLabel + " rejected the concrete lowering: " +
          (reasons.empty() ? std::string("no per-slot reason recorded") : reasons);
      recordPlanFailureIfMissing(Status::KERNEL_FAILURE, pinDetail);
      DSP_DIAG(COMPILE, "%s", pinDetail.c_str());
      THROW_EXCEPTION(pinDetail.c_str());
    } else if (allowsReplayFallback) {
      // Keep eager precompile behavior identical to the runtime backend cascade.
      // ARM hybrid is an ordered NNAPI -> ACL -> explicit-replay policy: a
      // concrete device capability rejection (for example, EdgeTPU rejecting an
      // otherwise valid NNAPI model) is not a compiler defect and must transfer
      // ownership to the functional recorder before the compilation seal. Strict
      // compiler modes leave allowsFallback=false and continue to fail closed.
      seg.resetGraphBackend();
      seg.def.selectedBackend = SelectedBackend::EMULATED_REPLAY;
      SegmentLifecycle::prepareFunctionalReplayHandoff(
          seg.exec, seg.def.startSlot, seg.def.endSlot);
      replayFallback++;
      DSP_DIAG(COMPILE,
               "platformPrecompileSegments: seg[%d-%d] no backend lowered; "
               "ownership -> explicit replay before compilation seal",
               seg.def.startSlot, seg.def.endSlot);
    } else {
      failed++;
      DSP_DIAG(COMPILE,
               "platformPrecompileSegments: seg[%d-%d] no backend accepted",
               seg.def.startSlot, seg.def.endSlot);
    }
  }

  DSP_DIAG(COMPILE,
           "platformPrecompileSegments: compiled=%d skipped=%d explicitReplay=%d "
           "failed=%d total=%d",
           compiled, skipped, replayFallback, failed, (int)segments_.size());
}

// ── Segment device binding: thread-local device bracketing ──────────────────

bool NativeDynamicShapePlan::platformBindSegmentDevice(const GraphSegment& segment) {
  return true;
}

void NativeDynamicShapePlan::platformRestoreSegmentDevice() {
}

// ── Kernel status boundary: the current context's record ────────────────────
// CPU reads host-resident operands and throws at the call (execution/cpu/LaunchContext.cpp: the record functions
// are no-ops). Builds sharing these stubs with device records of their own extend these hooks with them.

bool NativeDynamicShapePlan::platformConsumeKernelStatus(void* stream, std::string& detail) const {
  KernelStatusReport report;
  if (!consumeKernelStatus(LaunchContext::defaultContext(), stream, report)) return false;
  detail = describeKernelStatus(report);
  return true;
}

void NativeDynamicShapePlan::platformPublishKernelStatus(void* stream) {
  publishKernelStatus(LaunchContext::defaultContext(), stream);
}

// ── Cross-device migration: no-op on CPU ────────────────────────────────────

Status NativeDynamicShapePlan::platformMigrateSegmentInputs(
    const GraphSegment& seg, NDArray** externalInputs, int numExternalInputs) {
  // No cross-device migration needed on CPU
  return Status::OK;
}

void NativeDynamicShapePlan::platformCleanupMigratedInputs() {
  // No-op on CPU
}

// No device migration on CPU, but requested views still need detached delivery.
NDArray* NativeDynamicShapePlan::platformGetOutputForDevice0(NDArray* arr, int /*slotIdx*/, int outputIdx) {
  if (arr == nullptr || arr->isEmpty() || !arr->isView()) return arr;
  if (outputIdx < 0 || outputIdx >= numRequestedOutputs_) {
    THROW_EXCEPTION("DSP output delivery failed: requested output index out of range");
  }
  if (outputDeliveryBuffers_.empty()) {
    outputDeliveryBuffers_.resize(numRequestedOutputs_, nullptr);
  }
  NDArray*& copy = outputDeliveryBuffers_[outputIdx];
  const bool reusable = copy != nullptr && copy->hasValidShapeInfo() &&
      copy->dataType() == arr->dataType() && copy->ordering() == arr->ordering() &&
      copy->isSameShape(arr) && copy->dataBuffer() != nullptr &&
      copy->dataBuffer()->isValid();
  if (!reusable) {
    // Java completes readback under its execution lock before another execute
    // or release. These copies are borrowed, never transferred to the caller.
    delete copy;
    copy = nullptr;
    copy = new NDArray(arr->shapeInfo(), arr->dataType(), /*copyStrides=*/false,
                       LaunchContext::defaultContext(), /*nullify=*/false);
  }
  // assign maps logical coordinates through the source strides and offset;
  // delivery is packed in the same order, not a flat copy of the view's base.
  copy->assign(arr);
  return copy;
}

// ── performPreReplaySync: passthrough on CPU ──────────────────────────────────
// On CPU there are no CUDA streams, no cross-stream ordering, no D2D staging.
// Return externalArrays unchanged.

DspStagingSyncResult NativeDynamicShapePlan::performPreReplaySync(
    NDArray** externalArrays, int numExt, void* stream, const char* diagTag) {
  (void)numExt; (void)stream; (void)diagTag;
  return {externalArrays, DspStagingSyncStatus::NOT_REQUIRED, 0, false};
}

void NativeDynamicShapePlan::verifyStagingNotStale(
    NDArray** externalArrays, NDArray** effectiveArrays,
    int numExt, void* stream, const char* diagTag) {
  // No-op on CPU
  (void)externalArrays; (void)effectiveArrays; (void)numExt; (void)stream; (void)diagTag;
}

// ── Graph eligibility: check the resolved backend cascade ───────────────────

bool NativeDynamicShapePlan::platformShouldUseGraph(const GraphSegment& segment) {
  if (!segment.def.isCapturable) return false;
  return segment.def.selectedBackend == SelectedBackend::GRAPH_BACKEND;
}

// ── Segment execution: Cascading CPU dispatch ───────────────────────────────

Status NativeDynamicShapePlan::platformExecuteSegmentWithBackends(
    GraphSegment& segment, NDArray** externalInputs, int numExternalInputs,
    void* stream, bool& usedGraph) {
  usedGraph = false;

  DSP_DIAG(EXECUTE, "NativeDSP::execute: seg[%d-%d] selectedBackend=%d isCapturable=%d executionCount=%d",
           segment.def.startSlot, segment.def.endSlot,
           static_cast<int>(segment.def.selectedBackend), static_cast<int>(segment.def.isCapturable),
           segment.exec.executionCount);

  switch (segment.def.selectedBackend) {
    case SelectedBackend::GRAPH_BACKEND: {
      // Use the resolved graph-backend cascade: warmup → compile → execute.
      // executeSegmentWithGraphBackend() handles the complete lifecycle:
      //   - First call: runs slot-by-slot warmup to establish output shapes
      //   - Second call: tries each backend (OneDNN, OpenVINO, ...) in priority order
      //   - Subsequent calls: reuses the resolved backend directly
      // This is the ONLY correct way to dispatch GRAPH_BACKEND — never bypass it
      // with direct resolvedGraphBackend calls (the backend may not be compiled yet).
      if (!segment.exec.compilationFailed && !segment.exec.noFusibleOps) {
        DspExecutionResult result = executeSegmentWithGraphBackend(
            segment, externalInputs, numExternalInputs, stream);
        if (result.ok()) {
          usedGraph = (segment.resolvedGraphBackend != nullptr);
          return Status::OK;
        }
        DSP_DIAG(BACKEND,
                 "NativeDSP::execute: GRAPH_BACKEND failed seg[%d-%d]; "
                 "post-start failover is forbidden",
                 segment.def.startSlot, segment.def.endSlot);
        return result.status;
      }
      return cpuPlanFailure(
          "CPU graph backend dispatch rejected segment [" +
          std::to_string(segment.def.startSlot) + "-" +
          std::to_string(segment.def.endSlot) + "]: compilationFailed=" +
          std::to_string(segment.exec.compilationFailed ? 1 : 0) +
          ", noFusibleOps=" +
          std::to_string(segment.exec.noFusibleOps ? 1 : 0) +
          ", phase=" + segment.exec.displayPhaseName());
    }

    case SelectedBackend::EMULATED_REPLAY:
      segment.exec.compiledByBackend = "explicit-replay";
      return executeSegmentEmulatedReplay(
          segment, externalInputs, numExternalInputs, stream);

    case SelectedBackend::DEVICE_REPLAY:
    case SelectedBackend::SLOT_BY_SLOT:
    default:
      segment.exec.compiledByBackend = "slot-by-slot";
      return executeSegmentSlotBySlot(
          segment, externalInputs, numExternalInputs, stream);
  }
}

// ── Post-segment check: no GPU errors on CPU ───────────────────────────────

Status NativeDynamicShapePlan::platformCheckPostSegment(GraphSegment& segment) {
  return Status::OK;
}

// ── Post-graph-replay fixup: no-op on CPU (no CUDA graphs) ──────────────────

Status NativeDynamicShapePlan::postGraphReplayFixup(
    GraphSegment& seg, NDArray** externalArrays, int numExt,
    void* stream, const char* diagTag) {
  return Status::OK;
}

// ── Monolithic graph replay: no-op on CPU (no CUDA graphs) ──────────────────

Status NativeDynamicShapePlan::replayMonolithicGraph(
    GraphSegment& seg, NDArray** externalArrays, int numExt,
    void* stream, const char* diagTag) {
  return Status::OK;
}

// ── Segment cleanup for rebuild: reset replayHandle on CPU ──────────────────

void NativeDynamicShapePlan::platformCleanupSegmentForRebuild(GraphSegment& seg) {
  seg.exec.replayHandle.reset();
  SegmentLifecycle::resetForResourceRelease(seg.exec);
  // Also reset composite replay handles
  seg.exec.compositeReplaySchedule.mergedReplayHandles.clear();
  seg.exec.compositeReplaySchedule.compositeReplayHandles.clear();
  seg.exec.compositeReplaySchedule.units.clear();
  seg.exec.markArgsStale();
  seg.exec.gapOpsCapturedInGraph = false;
  seg.resetGraphBackend();
}

// ── Plan resource cleanup: reset replayHandles on CPU ───────────────────────

void NativeDynamicShapePlan::platformFreePlanResources() {
  for (auto& seg : segments_) {
    seg.exec.replayHandle.reset();
    SegmentLifecycle::resetForResourceRelease(seg.exec);
    // Also reset composite replay handles
    seg.exec.compositeReplaySchedule.mergedReplayHandles.clear();
    seg.exec.compositeReplaySchedule.compositeReplayHandles.clear();
    seg.exec.compositeReplaySchedule.units.clear();
    seg.exec.markArgsStale();
    seg.exec.gapOpsCapturedInGraph = false;
    seg.resetGraphBackend();
  }
  // Free cached steady-state execution context (CPU analog of GPU's context reuse)
  if (steadyStateExecCtx_ != nullptr) {
    delete static_cast<PlanExecutionContext*>(steadyStateExecCtx_);
    steadyStateExecCtx_ = nullptr;
  }
}

void NativeDynamicShapePlan::platformFreeCaptureWorkspace() {
  // No capture workspace on CPU — nothing to free.
}

// ── Statistics: count segments with ready replayHandles ─────────────────────

int NativeDynamicShapePlan::platformCountCapturedGraphSegments() const {
  int count = 0;
  for (const auto& seg : segments_) {
    if ((seg.exec.replayHandle && seg.exec.replayHandle->isReady()) ||
        hasCompositeHandles(seg)) {
      count++;
    }
  }
  return count;
}

// ── Adaptive splitting: no-op on CPU (no GPU graphs to benefit from) ────────

void NativeDynamicShapePlan::platformMaybeSplitIfEnabled() {
  // No-op: adaptive splitting only benefits GPU graph capture
}

// ── Additional platform dispatch stubs (extracted from NativeDynamicShapePlan.cpp) ──

void* NativeDynamicShapePlan::platformBeginExecution(void* stream, bool frozen, int execCount) {
  // Reuse cached context in steady state to avoid heap alloc/free per step.
  // Same optimization as GPU's steadyStateExecCtx_ in executeSteadyState().
  PlanExecutionContext* ctx;
  if (frozen && execCount > 2 && steadyStateExecCtx_ != nullptr) {
    ctx = static_cast<PlanExecutionContext*>(steadyStateExecCtx_);
    // Reset per-step sync state machine
    ctx->resetSyncPhase();
    ctx->flowEventCount = 0;
    ctx->streamSyncCount = 0;
    ctx->eventSyncCount = 0;
  } else {
    ctx = new PlanExecutionContext();
    if (frozen && execCount > 1 && steadyStateExecCtx_ == nullptr) {
      steadyStateExecCtx_ = static_cast<void*>(ctx);
    }
  }
  ctx->execCount = execCount;
  ctx->frozen = frozen;
  // Sync decisions use anySegmentNeedsWarmup() — the SINGLE source of truth.
  bool segWarmup = anySegmentNeedsWarmup();
  ctx->needsFullSync = !frozen || execCount <= 1 || segWarmup;
  ctx->isFrozenSteadyState = frozen && execCount > 1 && !segWarmup;
  return static_cast<void*>(ctx);
}

void NativeDynamicShapePlan::platformEndExecution(void* executionState, void* stream, bool frozen, int execCount) {
  // Don't delete if it's the reused steady-state context
  if (executionState != steadyStateExecCtx_) {
    delete static_cast<PlanExecutionContext*>(executionState);
  }
}

void NativeDynamicShapePlan::platformDumpExternalInputDiagnostics(NDArray** ext, int numExt, int execCount) {
  // GPU diagnostic only
}

void NativeDynamicShapePlan::platformDumpExtInputGpuValues(NDArray* arr, int extIdx, int execCount, void* stream) {
  // GPU diagnostic only
}

void NativeDynamicShapePlan::platformClearCastCache() {
  // MmulHelper cast cache is CUDA-only
}

void NativeDynamicShapePlan::platformSetDeterministicCublas(bool enable) {
  // cuBLAS is CUDA-only — no-op on CPU
}

void NativeDynamicShapePlan::platformSetupSteadyStateCuda(void* execCtxVoid, void* stream) {
  // CUDA cross-stream setup — no-op on CPU
}

void NativeDynamicShapePlan::platformTeardownSteadyStateCuda(void* execCtxVoid, void* stream, void* prevDspStream) {
  // CUDA cross-stream teardown — no-op on CPU
}

void NativeDynamicShapePlan::platformResetGapCaches() {
  // Gap caches are CUDA-only — no-op on CPU
}

void NativeDynamicShapePlan::platformResetBatchD2D() {
  // Batch D2D transfer cache is CUDA-only — no-op on CPU
}

void NativeDynamicShapePlan::platformPostSegmentPoolManagement(bool frozen, int execCount) {
  // CPU: no GPU memory pool.
}

void NativeDynamicShapePlan::platformDumpLogitsArgmax(int execCount, void* stream) {
  // GPU diagnostic only
}

// Same gating CUDA uses at NativeDynamicShapePlan_cuda.cu's
// platformDetectAndPrepareBatchedGemm: detect once per plan, never during
// slot-by-slot, and only when batchedGemmGroups_ hasn't already been
// populated. executeCount_ >= 1 rather than == 1: detection must run on the
// FIRST execute after the plan leaves slot-by-slot, whichever execute count
// that lands on -- some dtypes need more than one warmup iteration to exit
// slot-by-slot, and executeCount_ only increases, so a strict ==1 check can
// permanently miss the one-shot detection window for those dtypes.
// detectBatchedGemmGroups() itself re-checks
// Environment::getInstance().dspBatchedGemm() -- the same nd4j.dsp.* property
// CUDA honors, not a new CPU-only flag. There is no device buffer to prepare
// on CPU (see prepareBatchedGemmDevice below), so unlike CUDA this never calls
// prepareBatchedGemmDevice(); it stays a no-op for symmetry with the CUDA
// dispatch signature and in case a future CPU compiled-backend path wants it.
void NativeDynamicShapePlan::platformDetectAndPrepareBatchedGemm(NDArray** ext, int numExt, void* stream) {
  if (!planLifecycle_.isSlotBySlot() && executeCount_ >= 1 && batchedGemmGroups_.empty() &&
      Environment::getInstance().dspBatchedGemm()) {
    detectBatchedGemmGroups(ext, numExt);
  }
  (void)stream;
}

// resolveInputShapeInfo/detectBatchedGemmGroups/reconcileSlotDispatchAfterMerge
// are defined once, platform-independently, in
// NativeDynamicShapePlan_batchgemm_common.cpp (compiled into this same CPU
// build) -- no CPU-specific override needed.

// No per-group device pointer arrays to allocate on CPU: executeBatchedGemmGroup
// below resolves and executes each member directly through its own persistent
// Context (contextPool_), so there is nothing to stage ahead of time.
void NativeDynamicShapePlan::prepareBatchedGemmDevice(void* /*stream*/) {}

// CPU batched-GEMM execution: run every member's own compiled op dispatch in a
// tight loop instead of CUDA's single cublasGemmBatchedEx call.
//
// Why not a fused oneDNN batched kernel (libnd4j/include/ops/declarable/platform/
// mkldnn/batched_gemm.cpp) or a direct MmulHelper::mmulMxM call: raw-bit parity
// with the per-slot (non-batched) reference is mandatory here, and the per-slot
// reference is NOT one fixed kernel across the dtypes this grouping admits
// (FLOAT32/HALF/BFLOAT16/DOUBLE). PLATFORM_CHECK(matmul, ENGINE_ONEDNN)
// (platform/mkldnn/matmul.cpp) routes FLOAT32 and ISA-gated BFLOAT16/HALF
// through dnnl::matmul, while DOUBLE (dnnl has no f64 matmul) and HALF/BFLOAT16
// on older CPUs fall through to the generic CUSTOM_OP_IMPL(matmul,...) ->
// MmulHelper::mmulMxM path -- a per-process, per-dtype, runtime-ISA-dependent
// choice already made once by DeclarableOp::execute()'s platform-helper
// resolution. Reusing slot.ident.op->execute() per member is the only way to
// guarantee this call lands on the exact same path, bit-for-bit, that the
// un-grouped per-slot loop would have taken for that member on this machine.
// This mirrors batched_gemm.cpp's own documented strategy ("Uses DNNL's native
// matmul for each batch element"): the optimization is collapsing B DSP
// slot-dispatch iterations (step-loop bookkeeping, diagnostics, dead-slot
// checks, SlotSyncGuard) into one tight loop over just the op calls, not
// fusing the B GEMMs into a single lower-level kernel invocation.
//
// Detection (NativeDynamicShapePlan_batchgemm_common.cpp) already proved every
// member's inputs are available at the trigger's position and that every
// member shares (M,N,K,transA,transB,aType,bType,cType,alpha,beta) and a
// contiguous row-major 2D/3D-with-batch-1 layout, so no further validation is
// needed here -- only resolution of each member's own pre-bound Context.
Status NativeDynamicShapePlan::executeBatchedGemmGroup(
    int groupIdx, NDArray** /*externalArrays*/, int /*numExt*/, void* /*stream*/) {
  if (groupIdx < 0 || groupIdx >= static_cast<int>(batchedGemmGroups_.size())) {
    return Status::KERNEL_FAILURE;
  }
  auto& group = batchedGemmGroups_[groupIdx];
  for (int memberSlot : group.slotIndices) {
    if (memberSlot < 0 || memberSlot >= numSlots_ || contextPool_ == nullptr ||
        contextPool_[memberSlot] == nullptr) {
      return Status::KERNEL_FAILURE;
    }
    NativeSlot& memberSlotRef = slots_[memberSlot];
    if (memberSlotRef.ident.op == nullptr) {
      return Status::KERNEL_FAILURE;
    }
    // Matches platformExecuteSlot's contract: a random slot needs the
    // generator armed before execution. matmul never is one, but keeping this
    // call keeps the per-member dispatch identical to the ordinary per-slot path.
    requireBoundRandomGeneratorForSlot(memberSlotRef);
    Status memberStatus = memberSlotRef.ident.op->execute(contextPool_[memberSlot]);
    if (memberStatus != Status::OK) {
      return memberStatus;
    }
  }
  return Status::OK;
}

// Nothing was allocated by prepareBatchedGemmDevice/executeBatchedGemmGroup
// above, so there is no device resource to free on CPU. The group table is
// backend-neutral state; releaseGpuIntermediates owns its lifetime.
void NativeDynamicShapePlan::freeBatchedGemmResources() {}

void NativeDynamicShapePlan::platformPreReplayPoolStats(size_t& poolUsedOut, size_t& poolReservedOut) {
  poolUsedOut = 0;
  poolReservedOut = 0;
}

void NativeDynamicShapePlan::platformPostReplayPoolManagement(size_t poolUsedPre, bool frozen, int execCount) {
  // CPU: no GPU memory pool.
}

void NativeDynamicShapePlan::platformTraceSlotValues(const GraphSegment& seg, void* stream, int execCount) {
  // GPU diagnostic only
}

SelectedBackend NativeDynamicShapePlan::platformResolveBackend(
    bool isGraphCapture) const {
  (void)isGraphCapture;
  auto* mutablePlan = const_cast<NativeDynamicShapePlan*>(this);
  return mutablePlan->getGraphBackendCandidates().empty()
             ? SelectedBackend::EMULATED_REPLAY
             : SelectedBackend::GRAPH_BACKEND;
}

// CPU registers a real GraphBackend catalog candidate for GEM_TRITON too:
// DspDeviceDispatch.h's host-only dspGetTritonBackend() returns
// TritonCpuGraphBackend::getInstance() (never nullptr) whenever HAVE_TRITON &&
// HAVE_TRITON_CPU, and MLX/OpenVINO/OneDNN/ACL/NNAPI/MLIR-CPU register the same
// way for their own requiresCompilation modes. Unlike Vulkan, CPU has no
// out-of-catalog compiled replay path to fall back to, so zero admitted
// candidates here means the requested compiler genuinely declined this
// segment -- preserve placeSegmentBackend's strict semantics unchanged.
SelectedBackend NativeDynamicShapePlan::platformCompilerReplayBackend(
    GraphExecutionMode /*mode*/) const {
  return SelectedBackend::GRAPH_BACKEND;
}

SelectedBackend NativeDynamicShapePlan::platformResolvePortableReplayBackend() const {
  // PORTABLE_REPLAY is the backend-neutral recorder contract. CPU has no
  // platform graph handle, so selecting a compiler candidate here would make
  // the result depend on optional OneDNN/OpenVINO availability and can leave
  // an unfused range with no executable owner. Use the functional recorder
  // deterministically; compiler-backed modes resolve their own candidates.
  return SelectedBackend::EMULATED_REPLAY;
}

size_t NativeDynamicShapePlan::platformEstimateCaptureBudget() const {
  // CPU has no GPU memory constraint.
  return SIZE_MAX;
}

bool NativeDynamicShapePlan::platformShouldBreakSegmentAtTraitBoundary(int /*currIdx*/, int /*prevIdx*/) const {
  // No trait-based segmentation on CPU. OpenVINO and OneDNN backends handle
  // mixed segments via the NativeSlotExecutor callback — unmappable ops within
  // a segment are executed natively while the backend handles the mappable ones.
  // Breaking at every trait boundary produced ~187 tiny segments for Qwen 0.8B
  // instead of ~20 larger ones, causing massive per-segment overhead (mutex,
  // OV model dispatch, f16↔f32 copy per boundary). Same as GPU: return false.
  return false;
}

void NativeDynamicShapePlan::platformReleaseSegmentGpuResources() {
  // CPU/Android direct graph artifacts are plan-owned resources too. Releasing
  // a session or passivating a cached plan must drop NNAPI/ACL/oneDNN/OpenVINO
  // compilations and their constants before the plan is returned to the cache.
  for (auto& seg : segments_) {
    seg.exec.reset();
    seg.resetGraphBackend();
  }
}

void NativeDynamicShapePlan::platformMigrateWeightsAndClearCaches() {
  // No GPU memory pool migration on CPU
}

// ── Slot execution platform dispatch stubs ────────────────────────────────────

Status NativeDynamicShapePlan::platformExecuteSlot(const NativeSlot& slot,
                                                   Context& context) {
  // A random slot needs the generator armed by bindRandomGenerator for this execution.
  requireBoundRandomGeneratorForSlot(slot);
  // List ops (ADR-0152) need the VariableSpace-backed harness executeListSlot
  // builds; see its definition in NativeDynamicShapePlan.cpp for why.
  if (slot.isListOp()) return executeListSlot(const_cast<NativeSlot&>(slot), context);
  return slot.ident.op->execute(&context);
}

static bool isZeroOffsetDenseContiguousCpu(NDArray* arr) {
  if (arr == nullptr || arr->isEmpty() || arr->isView() || arr->isS() || arr->offset() != 0) return false;
  const int rank = arr->rankOf();
  if (rank == 0) return true;
  const char order = arr->ordering();
  if (order != 'c' && order != 'f') return false;
  LongType expectedStride = 1;
  if (order == 'c') {
    for (int d = rank - 1; d >= 0; --d) {
      const LongType extent = arr->sizeAt(d);
      if (extent > 1 && arr->strideAt(d) != expectedStride) return false;
      expectedStride *= extent;
    }
  } else {
    for (int d = 0; d < rank; ++d) {
      const LongType extent = arr->sizeAt(d);
      if (extent > 1 && arr->strideAt(d) != expectedStride) return false;
      expectedStride *= extent;
    }
  }
  return expectedStride == arr->lengthOf();
}

void NativeDynamicShapePlan::platformPrezeroSegmentOutputs(const GraphSegment& seg, void* stream) {
  (void)stream;
  // CPU path: direct memset for offset-0 dense contiguous numeric/bool buffers
  // (including color-aliased pool buffers whose capacity exceeds arr->lengthOf(),
  // where NDArray::nullify() would otherwise fall back to assign(0) -> execScalar
  // with a 32-thread parallel_for barrier per output!).
  for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
    if (s < 0 || s >= numSlots_) continue;
    NativeSlot& slot = slots_[s];

    if (!slot.needsPrezero()) continue;

    bool didZero = false;
    for (int o = 0; o < slot.wiring.numOutputs; o++) {
      int outIdx = slot.wiring.outputSlotIndices[o];
      if (outIdx < 0 || outIdx >= totalOutputSlots_) continue;
      if (slot.slotPhase.isViewProducer) continue;
      NDArray* arr = outputSlots_[outIdx];
      if (arr == nullptr) continue;
      if (arr->isView()) continue;
      auto* db = arr->dataBuffer();
      if (db == nullptr) continue;
      const size_t bufBytes = db->getLenInBytes();
      if (bufBytes == 0) continue;
      const size_t arrBytes = static_cast<size_t>(arr->lengthOf()) * arr->sizeOfT();
      if (isZeroOffsetDenseContiguousCpu(arr) && arrBytes > 0 && arrBytes <= bufBytes &&
          db->primary() != nullptr) {
        std::memset(db->primary(), 0, arrBytes);
        arr->tickWriteHost();
      } else {
        arr->nullify();
      }
      didZero = true;
    }
    if (didZero) slot.bumpGeneration();
  }
}

void NativeDynamicShapePlan::platformReconcileOutputActuality(
    const char* stage, int stepIdx, const NativeSlot& slot, NDArray* output) {
  // No device actuality tracking on CPU — no-op
  (void)stage;
  (void)stepIdx;
  (void)slot;
  (void)output;
}

bool NativeDynamicShapePlan::platformValidateSlotInputBuffer(
    int stepIdx, const NativeSlot& slot, int inputIdx, NDArray* input) {
  if (input == nullptr || input->isEmpty()) return true;
  auto* db = input->dataBuffer();
  if (db == nullptr) return true;
  // On CPU, validate the primary (host) buffer
  if (db->primary() == nullptr) {
    return false;
  }
  return true;
}

bool NativeDynamicShapePlan::platformValidateReusableSlotBuffer(NDArray* cached) {
  if (cached == nullptr) return true;
  auto* db = cached->dataBuffer();
  if (db == nullptr) return true;
  if (!db->isValid() || db->isClosed()) return false;
  if (db->primary() == nullptr && !cached->isEmpty()) {
    // Automatic shape inference creates owned metadata-only outputs. They are
    // not stale: aliases may already reference this exact wrapper at freeze.
    // Materialize its payload here instead of discarding/replacing the wrapper.
    // Borrowed inputs and views must never acquire fabricated backing storage.
    if (planOwnedArrays_.count(cached) == 0 || cached->isView() ||
        cached->offset() != 0) {
      return false;
    }
    db->allocatePrimary();
    return db->primary() != nullptr;
  }
  return true;
}

void NativeDynamicShapePlan::platformLogSlotOutput(
    int stepIdx, const char* opName, const char* tag,
    const int* outputSlotIndices, int numOutputs) {
  // Triton verify logging not available on CPU — no-op
  (void)stepIdx;
  (void)opName;
  (void)tag;
  (void)outputSlotIndices;
  (void)numOutputs;
}

int NativeDynamicShapePlan::copyStagingToBuffer(int extIdx, sd::DataBuffer* dstDataBuffer) {
  if (placeholderStagingBuffers_ == nullptr || extIdx < 0 || extIdx >= numExternalInputs_)
    return -1;
  NDArray* staging = placeholderStagingBuffers_[extIdx];
  if (staging == nullptr) return -1;

  auto* srcDb = staging->dataBuffer();
  if (srcDb == nullptr || srcDb->isClosed()) return -2;
  if (dstDataBuffer == nullptr) return -3;

  // CPU: DataBuffer::memcpy does synchronous H2H copy.
  sd::DataBuffer::memcpy(dstDataBuffer, srcDb, 0, 0, staging->lengthOf());
  return 0;
}

// ── Graph-baked address pinning — CPU stubs (CudaMemoryPool is CUDA-only) ─────
// On GPU, writeOutputSlot pins a sealed segment's plan-owned buffer addresses so
// CudaMemoryPool::free() cannot re-hand them while a live CUDA graph still
// references them (real implementations in NativeDynamicShapePlan_cuda.cu). CPU
// has no CudaMemoryPool and no CUDA graph capture, so these are no-ops.

void NativeDynamicShapePlan::platformPinGraphBakedAddress(void* /*ptr*/, int /*deviceId*/) {
  // No-op on CPU — CudaMemoryPool is CUDA-only.
}

void NativeDynamicShapePlan::platformFlushGraphBakedPins(void* /*stream*/) {
  // No-op on CPU — CudaMemoryPool is CUDA-only. Clear graphPinnedAddrs_ defensively
  // (writeOutputSlot only pins for sealed CUDA-graph segments, so it is normally
  // empty here) to avoid stale entries across plan lifetimes.
  graphPinnedAddrs_.clear();
}

// ── Fingerprint ring: CPU stubs (no-op) ─────────────────────────────────────

void NativeDynamicShapePlan::drainFingerprintRingPublic() {
  // CPU build: no device ring; nothing to drain.
}

const char* NativeDynamicShapePlan::getFingerprintJson() {
  return "null";  // CPU build: fingerprints are CUDA-only
}

}  // namespace graph
}  // namespace sd
