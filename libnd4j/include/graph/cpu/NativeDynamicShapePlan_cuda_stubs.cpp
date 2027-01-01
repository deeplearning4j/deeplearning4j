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
#include <graph/GraphBackendCommon.h>
#include <graph/GraphBackendResolver.h>
#include <cstring>
#include <graph/GraphReplayHandle.h>
#include <graph/cpu/FunctionalReplayHandle.h>
#include <graph/DspPhaseUtils.h>
#include <graph/DspSegmentLifecycle.h>
#include <system/config/DispatchEpoch.h>
#include <graph/DspSegmentHelpers.h>
#include <graph/WrittenInputOverlap.h>
#include <graph/DspHashUtils.h>
#include <graph/RoutingPolicySegmentHelpers.h>
#include <execution/KernelStatusRecord.h>
#include <chrono>
#include <execution/LaunchContext.h>
#include <helpers/MmulHelper.h>
#include <config.h>

#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <ops/declarable/OpRegistrator.h>
#include <graph/profiling/OpTimingTracker.h>
#include <graph/dispatch/OpCoverageLedger.h>
#include <graph/kernelspec/MatmulEpilogueBinding.h>
#include <helpers/KernelSelectionEnvironment.h>
#include <helpers/ReshapeOrder.h>
#include <system/config/RoutingPolicy.h>
#include <ops/declarable/helpers/activation_mul.h>
#include <ops/declarable/helpers/assign.h>
#include <ops/declarable/helpers/broadcastableFused.h>
#include <ops/declarable/helpers/fused_llm_ops.h>
#include <ops/declarable/helpers/rms_norm.h>

#if HAVE_ONEDNN
#include <graph/cpu/OneDnnGraphBackend.h>
#endif
#if HAVE_OPENVINO
#include <graph/cpu/OpenVinoGraphBackend.h>
#endif

#include <execution/Threads.h>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd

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
  // When the caller explicitly masks out outputs (for example, prefill steps that
  // do not consume lm_logits_last), skip pure tail segments that feed no delivered
  // output and perform no in-place/stateful mutation.
  std::vector<uint8_t> segmentNeeded;
  if (deliverOutputs != nullptr && totalOutputSlots_ > 0 && slots_ != nullptr &&
      !segments_.empty() && requestedOutputSlotIndices_ != nullptr &&
      deliverOutputs->size() == static_cast<size_t>(numRequestedOutputs)) {
    bool anyUndelivered = false;
    for (int i = 0; i < numRequestedOutputs; ++i) {
      if (!(*deliverOutputs)[static_cast<size_t>(i)]) {
        anyUndelivered = true;
        break;
      }
    }
    if (anyUndelivered) {
      auto slotHasSideEffect = [](const NativeSlot& slot) -> bool {
        if (slot.isInPlaceFused() ||
            slot.cf.controlFlowType != CF_NONE ||
            slot.usesExternalWorkspace() ||
            slot.hasOpTrait(sd::ops::OP_TRAIT_STATEFUL |
                            sd::ops::OP_TRAIT_SCATTER_ND |
                            sd::ops::OP_TRAIT_SCATTER_ND_UPDATE |
                            sd::ops::OP_TRAIT_NATIVE_HOST_LOOP |
                            sd::ops::OP_TRAIT_DATA_DEPENDENT) ||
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
    }
  }

  auto* runAccounting = static_cast<PlanExecutionContext*>(activeExecCtx_);
  for (size_t segIdx = 0; segIdx < segments_.size(); ++segIdx) {
    auto& seg = segments_[segIdx];
    // All-frozen-constant segments: outputs already populated from warmup.
    if (seg.def.allFrozenConstants) {
      seg.exec.executionCount++;
      continue;
    }
    if (!segmentNeeded.empty() && segmentNeeded[segIdx] == 0) {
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
    } else if (slotIdx >= 0 && slotIdx < totalOutputSlots_ &&
               hasControlFlow_ && slotIsDead_ != nullptr &&
               slotIdx < slotIsDeadSize_ && slotIsDead_[slotIdx]) {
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

}  // namespace graph
namespace kernelspec {
void beginBuildSegmentsConstSourceMemo(const graph::NativeSlot* slots, int numSlots);
void endBuildSegmentsConstSourceMemo();
}  // namespace kernelspec
namespace graph {
void beginBuildSegmentsAdmissionMemo(const NativeSlot* slots);
void endBuildSegmentsAdmissionMemo();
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

  int compiled = 0, skipped = 0, frozenConstSkipped = 0, replayFallback = 0, failed = 0;
  const bool profilePrecompile = DSP_DIAG_ENABLED(TIMING);
  const auto precompileT0 = profilePrecompile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  double maxSegMs = 0.0;
  double shapeKeyMsTotal = 0.0;
  double lowerMsTotal = 0.0;
  int maxSegStart = -1, maxSegEnd = -1;
  std::string maxSegBackend;
  struct PrecompileMemoGuard {
    bool active = false;
    explicit PrecompileMemoGuard(const NativeSlot* slots, int numSlots, bool enable) : active(enable) {
      if (active) {
        beginBuildSegmentsAdmissionMemo(slots);
        kernelspec::beginBuildSegmentsConstSourceMemo(slots, numSlots);
      }
    }
    ~PrecompileMemoGuard() {
      if (active) {
        kernelspec::endBuildSegmentsConstSourceMemo();
        endBuildSegmentsAdmissionMemo();
      }
    }
  } memoGuard(slots_, numSlots_, segments_.size() > 1);
  const bool allowsReplayFallback =
      ModeContract::forMode(graphExecutionMode_).allowsFallback;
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
  auto hasDeadOrUnpopulatedCrossSegmentInput = [&](const GraphSegment& candidate) -> bool {
    if (!hasControlFlow_) return false;
    std::unordered_set<int> internalOutSlots;
    for (int s = candidate.def.startSlot; s <= candidate.def.endSlot; ++s) {
      const NativeSlot& slot = slots_[s];
      if (slot.wiring.outputSlotIndices == nullptr) continue;
      for (int o = 0; o < slot.wiring.numOutputs; ++o) {
        const int outSi = slot.wiring.outputSlotIndices[o];
        if (outSi >= 0) internalOutSlots.insert(outSi);
      }
    }
    for (int s = candidate.def.startSlot; s <= candidate.def.endSlot; ++s) {
      const NativeSlot& slot = slots_[s];
      if (slot.wiring.inputSourceIndices == nullptr) continue;
      for (int i = 0; i < slot.wiring.numInputs; ++i) {
        const int src = slot.wiring.inputSourceIndices[i];
        if (src < 0) continue;
        if (slotIsDead_ != nullptr && src < slotIsDeadSize_ && slotIsDead_[src]) {
          return true;
        }
        if (internalOutSlots.find(src) == internalOutSlots.end() &&
            (outputSlots_ == nullptr || src >= totalOutputSlots_ || outputSlots_[src] == nullptr)) {
          // A live slot reclaimed during exec=0 into CpuSbsReusePool has outputSlots_[src]==nullptr
          // while its producer's shapeCache.cachedOutputShapes holds its live shapeInfo.
          bool hasCachedProducerShape = false;
          for (int ps = 0; ps < candidate.def.startSlot; ++ps) {
            const NativeSlot& pSlot = slots_[ps];
            if (pSlot.wiring.outputSlotIndices == nullptr) continue;
            for (int po = 0; po < pSlot.wiring.numOutputs; ++po) {
              if (pSlot.wiring.outputSlotIndices[po] == src) {
                if (static_cast<size_t>(po) < pSlot.shapeCache.cachedOutputShapes.size() &&
                    pSlot.shapeCache.cachedOutputShapes[static_cast<size_t>(po)] != nullptr) {
                  hasCachedProducerShape = true;
                }
                break;
              }
            }
            if (hasCachedProducerShape) break;
          }
          if (!hasCachedProducerShape) return true;
        }
      }
    }
    return false;
  };
  auto hasAllLiveSegmentSlots = [&](const GraphSegment& candidate) -> bool {
    if (outputSlots_ == nullptr) return false;
    for (int s = candidate.def.startSlot; s <= candidate.def.endSlot; ++s) {
      const NativeSlot& slot = slots_[s];
      if (slot.wiring.inputSourceIndices != nullptr) {
        for (int i = 0; i < slot.wiring.numInputs; ++i) {
          const int src = slot.wiring.inputSourceIndices[i];
          if (src >= 0 && (src >= totalOutputSlots_ || outputSlots_[src] == nullptr)) {
            return false;
          }
        }
      }
      if (slot.wiring.outputSlotIndices != nullptr) {
        for (int o = 0; o < slot.wiring.numOutputs; ++o) {
          const int outSi = slot.wiring.outputSlotIndices[o];
          if (outSi >= 0 && (outSi >= totalOutputSlots_ || outputSlots_[outSi] == nullptr)) {
            return false;
          }
        }
      }
    }
    return true;
  };
  const uint64_t currentDispatchFp = config::DispatchEpoch::getInstance().fingerprint();
  for (auto& seg : segments_) {
    // CPU precompilation is only valid for segments explicitly resolved to
    // GRAPH_BACKEND.
    if (seg.def.selectedBackend != SelectedBackend::GRAPH_BACKEND) {
      skipped++;
      continue;
    }
    // All-frozen-constant segments never execute after warmup (platformExecuteFrozen
    // skips them at line 133 and compileAndSealSegments skips them too); unless an
    // explicit backend override pins the segment, skip dead precompilation.
    if (seg.def.allFrozenConstants && seg.def.backendOverride.empty()) {
      skipped++;
      frozenConstSkipped++;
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
    // Check dynamic-boundary drift deferral BEFORE hasDeadOrUnpopulatedInternalInput and
    // executionCount==0: exec=0 dynamic segments reclaim intra-segment and cross-segment data
    // slots into CpuSbsReusePool (while keeping shapeCache.cachedOutputShapes populated),
    // and resegmentForFreeze() can rebuild segments with executionCount==0 while executeCount_>=1.
    // If a prior run already stabilized and cached this exact (seg, segShapeKey) on disk AND
    // its live slots were retained through exec=0, load the cached artifact on init instead of
    // deferring to Line 2.
    GraphBackendRequest segmentRequest = makeSegmentGraphBackendRequest(seg);
    bool hasPrecomputedSegShapeKey = false;
    LongType precomputedSegShapeKey = 0;
    if (dspShouldDeferDynamicBoundaryPrecompile(
            graphExecutionMode_, hasDynamicSegmentBoundaries_,
            segmentRequest, backendPriority_, seg, executeCount_) &&
        !hasDeadOrUnpopulatedCrossSegmentInput(seg)) {
      const auto segT0 = profilePrecompile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      const LongType segShapeKey =
          computeSegmentShapeKey(seg, externalInputs, numExternalInputs);
      seg.def.shapeKeyState.recordComputed(segShapeKey);
      const auto segT1 = profilePrecompile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      if (profilePrecompile) {
        shapeKeyMsTotal += std::chrono::duration<double, std::milli>(segT1 - segT0).count();
      }
      if (hasAllLiveSegmentSlots(seg) &&
          dspHasStabilizedDriftShapeKey(seg, segShapeKey, graphExecutionMode_, currentDispatchFp)) {
        hasPrecomputedSegShapeKey = true;
        precomputedSegShapeKey = segShapeKey;
        DSP_DIAG(COMPILE,
                 "DYNAMIC_DRIFT_PRECOMPILE_STABILIZED_HIT: seg[%d-%d] shapeKey=%lld — loading cached artifact on init",
                 seg.def.startSlot, seg.def.endSlot, static_cast<long long>(segShapeKey));
      } else {
        dspMarkSegmentDriftDeferred(this, seg, slots_, numSlots_, totalOutputSlots_,
                                    requestedOutputSlotIndices_, numRequestedOutputs_, segShapeKey);
        DSP_DIAG(COMPILE,
                 "DYNAMIC_DRIFT_PRECOMPILE_DEFERRED: seg[%d-%d] shapeKey=%lld — deferring JIT compile until shape repeats",
                 seg.def.startSlot, seg.def.endSlot, static_cast<long long>(segShapeKey));
        skipped++;
        continue;
      }
    }
    // Skip segments that haven't been warmed up (no shape info yet)
    if (seg.exec.executionCount == 0 && !hasPrecomputedSegShapeKey) {
      skipped++;
      continue;
    }
    // Skip segments whose control-flow branch was dead/unpopulated during warmup;
    // matches compileAndSealSegments and Vulkan platformPrecompileSegments.
    if (hasDeadOrUnpopulatedInternalInput(seg)) {
      DSP_DIAG(COMPILE,
               "platformPrecompileSegments: seg[%d-%d] has dead/unpopulated control-flow inputs; deferring until live dispatch",
               seg.def.startSlot, seg.def.endSlot);
      skipped++;
      continue;
    }

    const auto segT0 = profilePrecompile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const LongType segShapeKey = hasPrecomputedSegShapeKey
        ? precomputedSegShapeKey
        : computeSegmentShapeKey(seg, externalInputs, numExternalInputs);
    if (!hasPrecomputedSegShapeKey) {
      seg.def.shapeKeyState.recordComputed(segShapeKey);
    }
    const auto segT1 = profilePrecompile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (outputSlots_ != nullptr && totalOutputSlots_ > 0) {
      for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
        const NativeSlot& slot = slots_[s];
        if (slot.flags.outputShapeDependsOnInputValues || slot.hasOpTrait(sd::ops::OP_TRAIT_HOST_READBACK) ||
            slot.hasDynamicOutputSize()) {
          segmentRequest.liveOutputSlots = outputSlots_;
          segmentRequest.numLiveOutputSlots = totalOutputSlots_;
          break;
        }
      }
    }
    const auto lowering = GraphBackendResolver::lowerSegment(
        segmentRequest, segmentGraphBackendCandidates(seg), seg.resolvedGraphBackend, seg, slots_,
        seg.def.startSlot, seg.def.endSlot, externalInputs, numExternalInputs,
        outputSlots_, totalOutputSlots_, segShapeKey, numSlots_,
        requestedOutputSlotIndices_, numRequestedOutputs_);
    if (profilePrecompile) {
      const auto segT2 = std::chrono::steady_clock::now();
      shapeKeyMsTotal += std::chrono::duration<double, std::milli>(segT1 - segT0).count();
      lowerMsTotal += std::chrono::duration<double, std::milli>(segT2 - segT1).count();
      const double segMs =
          std::chrono::duration<double, std::milli>(segT2 - segT0).count();
      if (segMs > maxSegMs) {
        maxSegMs = segMs;
        maxSegStart = seg.def.startSlot;
        maxSegEnd = seg.def.endSlot;
        maxSegBackend = (lowering.backend != nullptr) ? lowering.backend->name() : "none";
      }
    }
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
      if (seg.exec.segPhase.isSealed()) {
        seg.resolvedDispatchFingerprint =
            sd::config::DispatchEpoch::getInstance().fingerprint();
        seg.resolvedExecutionMode = graphExecutionMode_;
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
      if (reasons.empty()) {
        reasons = GraphBackendResolver::segmentRejection(
            segmentRequest, segmentGraphBackendCandidates(seg), slots_,
            seg.def.startSlot, seg.def.endSlot);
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

  if (profilePrecompile) {
    const double totalMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - precompileT0).count();
    DSP_DIAG(TIMING,
             "platform_precompile_profile total_ms=%.2f shapeKey_ms=%.2f lower_ms=%.2f compiled=%d skipped=%d frozenConstSkipped=%d "
             "total=%d max_seg=[%d-%d](%s %.2fms)",
             totalMs, shapeKeyMsTotal, lowerMsTotal, compiled, skipped, frozenConstSkipped, static_cast<int>(segments_.size()),
             maxSegStart, maxSegEnd, maxSegBackend.c_str(), maxSegMs);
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

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
void beginCpuPlanExecutionReusePool();
void endCpuPlanExecutionReusePool();
void clearCpuPlanExecutionReusePool();
#endif

void NativeDynamicShapePlan::platformFreePlanResources() {
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
  clearCpuPlanExecutionReusePool();
#endif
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
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
  beginCpuPlanExecutionReusePool();
#endif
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
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
  endCpuPlanExecutionReusePool();
#endif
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
  if (!planLifecycle_.isSlotBySlot() && executeCount_ >= 1 &&
      batchedGemmGroups_.empty() && slotToBatchedGemmGroup_.empty() &&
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
    int groupIdx, NDArray** externalArrays, int numExt, void* /*stream*/) {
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
    // Rebind every input from current externalArrays / outputSlots_ so members
    // reading dynamic placeholder inputs (e.g. per-layer runtime LoRA tensors)
    // never dereference stale or freed NDArrays cached from warmup.
    Context* memberCtx = contextPool_[memberSlot];
    for (int i = 0; i < memberSlotRef.wiring.numInputs; i++) {
      int srcIdx = memberSlotRef.wiring.inputSourceIndices[i];
      NDArray* freshIn = planSourceArray(srcIdx, externalArrays, numExt, outputSlots_, totalOutputSlots_);
      if (freshIn == nullptr) {
        return Status::KERNEL_FAILURE;
      }
      memberCtx->setInputArray(i, freshIn);
    }
    // Matches platformExecuteSlot's contract: a random slot needs the
    // generator armed before execution. matmul never is one, but keeping this
    // call keeps the per-member dispatch identical to the ordinary per-slot path.
    requireBoundRandomGeneratorForSlot(memberSlotRef);
    Status memberStatus = memberSlotRef.ident.op->execute(memberCtx);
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

  // Self-verifying direct CPU fast paths for SLOT_BY_SLOT / prefill / warmup execution
  // (mirroring executeSlotGapFast in NativeDynamicShapePlan_segments.cpp): skips per-slot
  // DeclarableOp::execute + KernelDispatchHelper::dispatchWithAutoTune + uncached
  // OneDnnCastPrimitive::capability() reorder probing on hot float ops when unforced/unrouted.
  if (context.isFastPath() && context.engine() == samediff::ENGINE_ANY &&
      !sd::coverage::ledgerEnabled() && !graph::OpTimingTracker::getInstance().isEnabled() &&
      !sd::ops::platforms::KernelSelectionEnvironment::hasForcedEngine() &&
      !sd::ops::platforms::KernelSelectionEnvironment::isEngineDisabled(DEFAULT_ENGINE) &&
      !sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::EAGER_HELPER) &&
      !sd::kernelspec::anyEpilogueOffered() && !slot.ident.opName.empty()) {
    const auto& fIn = context.fastpath_in();
    const auto& fOut = context.fastpath_out();
    NDArray* outArr = (fOut.size() == 1) ? fOut[0] : nullptr;
    if (outArr != nullptr && !outArr->isEmpty()) {
      auto isNativeFloatDt = [](DataType dt) -> bool {
        return dt == DataType::FLOAT32 || dt == DataType::HALF || dt == DataType::BFLOAT16 ||
               dt == DataType::DOUBLE;
      };
      const char c0 = slot.ident.opName[0];
#if NOT_EXCLUDED(OP_cast)
      if (c0 == 'c' && fIn.size() == 1 && slot.ident.opName == "cast") {
        NDArray* in0 = fIn[0];
        if (in0 != nullptr && !in0->isEmpty() && isNativeFloatDt(in0->dataType()) &&
            isNativeFloatDt(outArr->dataType()) && outArr->isSameShape(in0)) {
          const auto* iArgs = context.getIArguments();
          const auto* dArgs = context.getDArguments();
          const size_t nI = iArgs != nullptr ? iArgs->size() : 0;
          const size_t nD = dArgs != nullptr ? dArgs->size() : 0;
          bool targetOk = (nI <= 1 && nD <= 1 && (nI > 0 || nD > 0));
          if (targetOk && nI == 1) {
            const LongType code = (*iArgs)[0];
            targetOk = (code >= 0 && code <= 255 && DataTypeUtils::fromInt(static_cast<int>(code)) == outArr->dataType());
          }
          if (targetOk && nD == 1) {
            targetOk = ((*dArgs)[0] == outArr->dataType());
          }
          if (targetOk) {
            if (in0->dataType() == outArr->dataType()) {
              if (in0->buffer() != outArr->buffer()) {
                outArr->assign(in0);
              }
              outArr->tickWriteHost();
              return Status::OK;
            } else if (in0->buffer() != outArr->buffer()) {
              sd::ops::helpers::assign(context.launchContext(), outArr, in0);
              outArr->tickWriteHost();
              return Status::OK;
            }
          }
        }
      }
#endif
#if NOT_EXCLUDED(OP_matmul)
      if (c0 == 'm' && fIn.size() == 2 && slot.ident.opName == "matmul") {
        const auto* iArgs = context.getIArguments();
        const auto* tArgs = context.getTArguments();
        const auto* dArgs = context.getDArguments();
        const size_t nI = iArgs != nullptr ? iArgs->size() : 0;
        const size_t nT = tArgs != nullptr ? tArgs->size() : 0;
        const size_t nD = dArgs != nullptr ? dArgs->size() : 0;
        const LongType matmulArith = (nI > 3) ? (*iArgs)[3] : 0;
        const bool defaultI = (nI == 0) ||
                              ((nI <= 0 || (*iArgs)[0] == 0) &&
                               (nI <= 2 || (*iArgs)[2] == 0) &&
                               (matmulArith == 0 || matmulArith == 1));
        const bool defaultT = (nT == 0) ||
                              ((nT <= 0 || (*tArgs)[0] == 1.0) &&
                               (nT <= 1 || (*tArgs)[1] == 0.0));
        if (nD <= 1 && defaultI && defaultT) {
          NDArray* x = fIn[0];
          NDArray* y = fIn[1];
          if (x != nullptr && y != nullptr && !x->isEmpty() && !y->isEmpty() &&
              (x->dataType() == DataType::FLOAT32 || x->dataType() == DataType::HALF) &&
              y->dataType() == x->dataType() &&
              (outArr->dataType() == x->dataType() ||
               (x->dataType() == DataType::HALF && outArr->dataType() == DataType::FLOAT32)) &&
              x->getDataBuffer() != outArr->getDataBuffer() &&
              y->getDataBuffer() != outArr->getDataBuffer()) {
            const bool serialDArgOk =
                (matmulArith == 0)
                    ? (nD == 0)
                    : (nD == 0 ? (outArr->dataType() == x->dataType()) : (outArr->dataType() == (*dArgs)[0]));
            const bool transY = (nI > 1 && (*iArgs)[1] != 0);
            const int xRank = x->rankOf();
            const int yRank = y->rankOf();
            const int zRank = outArr->rankOf();
            bool dimsOk = false;
            if (serialDArgOk && xRank == 3 && (yRank == 2 || (yRank == 3 && y->sizeAt(0) == 1)) && zRank == 3 &&
                x->sizeAt(0) == 1 && outArr->sizeAt(0) == 1 && x->sizeAt(1) >= 1 &&
                outArr->sizeAt(1) == x->sizeAt(1)) {
              const int yRowAxis = (yRank == 3) ? 1 : 0;
              const int yColAxis = (yRank == 3) ? 2 : 1;
              const LongType K = x->sizeAt(2);
              const LongType yK = transY ? y->sizeAt(yColAxis) : y->sizeAt(yRowAxis);
              const LongType N = transY ? y->sizeAt(yRowAxis) : y->sizeAt(yColAxis);
              dimsOk = (K > 0 && N > 0 && K == yK && outArr->sizeAt(2) == N);
            } else if (serialDArgOk && xRank == 2 && yRank == 2 && zRank == 2 &&
                       x->sizeAt(0) >= 1 && outArr->sizeAt(0) == x->sizeAt(0)) {
              const LongType K = x->sizeAt(1);
              const LongType yK = transY ? y->sizeAt(1) : y->sizeAt(0);
              const LongType N = transY ? y->sizeAt(0) : y->sizeAt(1);
              dimsOk = (K > 0 && N > 0 && K == yK && outArr->sizeAt(1) == N);
            }
            if (dimsOk) {
              if (matmulArith == 1) {
                MmulHelper::matmulSerial(context.launchContext(), x, y, outArr, false, transY, 1.0, 0.0);
              } else {
                MmulHelper::matmul(x, y, outArr, false, transY, 1.0, 0.0);
              }
              outArr->tickWriteHost();
              return Status::OK;
            }
          }
        }
      }
#endif
#if NOT_EXCLUDED(OP_swish_mul)
      if (c0 == 's' && fIn.size() == 2 && slot.ident.opName == "swish_mul") {
        NDArray* x = fIn[0];
        NDArray* y = fIn[1];
        if (x != nullptr && y != nullptr && !x->isEmpty() && !y->isEmpty() &&
            isNativeFloatDt(x->dataType()) && y->dataType() == x->dataType() &&
            outArr->dataType() == x->dataType() && x->isSameShape(outArr) && y->isSameShape(x)) {
          sd::ops::helpers::siluAndMul(context.launchContext(), x, y, outArr);
          outArr->tickWriteHost();
          return Status::OK;
        }
      }
#endif
#if NOT_EXCLUDED(OP_add)
      if (c0 == 'a' && fIn.size() == 2 && slot.ident.opName == "add") {
        NDArray* x = fIn[0];
        NDArray* y = fIn[1];
        if (x != nullptr && y != nullptr && !x->isEmpty() && !y->isEmpty() &&
            isNativeFloatDt(x->dataType()) && y->dataType() == x->dataType() &&
            outArr->dataType() == x->dataType() && x->isSameShape(outArr) && y->isSameShape(x) &&
            shape::isDenseRowMajor(x->shapeInfo()) && shape::isDenseRowMajor(y->shapeInfo()) &&
            shape::isDenseRowMajor(outArr->shapeInfo())) {
          sd::ops::helpers::fusedAddContiguous(*x, *y, *outArr);
          outArr->tickWriteHost();
          return Status::OK;
        }
      }
#endif
#if NOT_EXCLUDED(OP_multiply)
      if (c0 == 'm' && fIn.size() == 2 && slot.ident.opName == "multiply") {
        NDArray* x = fIn[0];
        NDArray* y = fIn[1];
        if (x != nullptr && y != nullptr && !x->isEmpty() && !y->isEmpty() &&
            isNativeFloatDt(x->dataType()) && y->dataType() == x->dataType() &&
            outArr->dataType() == x->dataType() && x->isSameShape(outArr) && y->isSameShape(x) &&
            shape::isDenseRowMajor(x->shapeInfo()) && shape::isDenseRowMajor(y->shapeInfo()) &&
            shape::isDenseRowMajor(outArr->shapeInfo())) {
          sd::ops::helpers::fusedMultiplyContiguous(*x, *y, *outArr);
          outArr->tickWriteHost();
          return Status::OK;
        }
      }
#endif
#if NOT_EXCLUDED(OP_divide)
      if (c0 == 'd' && fIn.size() == 2 && slot.ident.opName == "divide") {
        NDArray* x = fIn[0];
        NDArray* y = fIn[1];
        if (x != nullptr && y != nullptr && !x->isEmpty() && !y->isEmpty() &&
            isNativeFloatDt(x->dataType()) && y->dataType() == x->dataType() &&
            outArr->dataType() == x->dataType() && x->isSameShape(outArr) &&
            shape::isDenseRowMajor(outArr->shapeInfo())) {
          if (y->isSameShape(x) && shape::isDenseRowMajor(x->shapeInfo()) && shape::isDenseRowMajor(y->shapeInfo())) {
            sd::ops::helpers::fusedDivideContiguous(*x, *y, *outArr);
            outArr->tickWriteHost();
            return Status::OK;
          } else if (x->rankOf() == y->rankOf() && x->rankOf() >= 2 && y->sizeAt(-1) == 1 &&
                     (x->strideAt(-1) == 1 || x->sizeAt(-1) == 1)) {
            bool leadingMatch = true;
            for (int d = 0; d < x->rankOf() - 1; ++d) {
              if (x->sizeAt(d) != y->sizeAt(d)) {
                leadingMatch = false;
                break;
              }
            }
            if (leadingMatch) {
              sd::ops::helpers::fusedDivideRowBroadcast(*x, *y, *outArr);
              outArr->tickWriteHost();
              return Status::OK;
            }
          }
        }
      }
#endif
#if NOT_EXCLUDED(OP_sigmoid)
      if (c0 == 's' && fIn.size() == 1 && slot.ident.opName == "sigmoid") {
        NDArray* x = fIn[0];
        if (x != nullptr && !x->isEmpty() && isNativeFloatDt(x->dataType()) &&
            outArr->dataType() == x->dataType() && x->isSameShape(outArr)) {
          x->applyTransform(transform::Sigmoid, outArr);
          outArr->tickWriteHost();
          return Status::OK;
        }
      }
#endif
#if NOT_EXCLUDED(OP_reshape)
      if (c0 == 'r' && (fIn.size() == 1 || fIn.size() == 2) && slot.ident.opName == "reshape") {
        NDArray* x = fIn[0];
        if (x != nullptr && !x->isEmpty() && !outArr->isEmpty() &&
            !x->isS() && !outArr->isS() && x->dataType() == outArr->dataType() &&
            x->lengthOf() > 0 && x->lengthOf() == outArr->lengthOf() &&
            shape::isDenseRowMajor(x->shapeInfo()) && shape::isDenseRowMajor(outArr->shapeInfo())) {
          const auto* iArgs = context.getIArguments();
          const LongType numIArgs = iArgs != nullptr ? static_cast<LongType>(iArgs->size()) : 0;
          const int width = static_cast<int>(fIn.size());
          const LongType shapeLen = (width == 2 && fIn[1] != nullptr) ? fIn[1]->lengthOf() : 0;
          if (width == 1 || (fIn[1] != nullptr &&
                             !sd::ops::helpers::reshapeOrderReadsShapeValues(width, numIArgs, shapeLen,
                                                                             outArr->rankOf()))) {
            const char order = sd::ops::helpers::reshapeTraversalOrder(
                width, iArgs != nullptr ? iArgs->data() : nullptr, numIArgs, nullptr, 0);
            if (order == 'c') {
              if (x->dataBuffer() == outArr->dataBuffer() && x->offset() == outArr->offset()) {
                return Status::OK;
              }
              void* srcPtr = x->buffer();
              void* dstPtr = outArr->buffer();
              if (srcPtr != nullptr && dstPtr != nullptr) {
                const size_t bytes = static_cast<size_t>(x->lengthOf()) * x->sizeOfT();
                if (x->dataBuffer() == outArr->dataBuffer()) {
                  std::memmove(dstPtr, srcPtr, bytes);
                } else {
                  std::memcpy(dstPtr, srcPtr, bytes);
                }
                outArr->tickWriteHost();
                return Status::OK;
              }
            }
          }
        }
      }
#endif
#if NOT_EXCLUDED(OP_rms_norm)
      if (c0 == 'r' && (fIn.size() == 1 || fIn.size() == 2) && slot.ident.opName == "rms_norm") {
        NDArray* in0 = fIn[0];
        NDArray* gamma = (fIn.size() == 2) ? fIn[1] : nullptr;
        const auto* tArgs = context.getTArguments();
        const double eps = (tArgs != nullptr && !tArgs->empty()) ? (*tArgs)[0] : 1e-5f;
        if (in0 != nullptr && !in0->isEmpty() && in0->rankOf() >= 1 &&
            isNativeFloatDt(in0->dataType()) && outArr->dataType() == in0->dataType() &&
            outArr->isSameShape(in0) && eps >= 0.0 && std::isfinite(eps) &&
            (fIn.size() == 1 ||
             (gamma != nullptr && !gamma->isEmpty() && isNativeFloatDt(gamma->dataType()) &&
              gamma->rankOf() == 1 && gamma->sizeAt(0) == in0->sizeAt(-1)))) {
          sd::ops::helpers::rmsNorm(context.launchContext(), in0, gamma, outArr, eps);
          outArr->tickWriteHost();
          return Status::OK;
        }
      }
#endif
#if NOT_EXCLUDED(OP_fused_rope)
      if (c0 == 'f' && (fIn.size() == 2 || fIn.size() == 3) && slot.ident.opName == "fused_rope") {
        NDArray* in0 = fIn[0];
        if (in0 != nullptr && !in0->isEmpty() && (in0->rankOf() == 3 || in0->rankOf() == 4) &&
            isNativeFloatDt(in0->dataType()) && outArr->dataType() == in0->dataType() &&
            outArr->isSameShape(in0)) {
          const auto* iArgs = context.getIArguments();
          const auto* tArgs = context.getTArguments();
          const int ropeType = (iArgs != nullptr && iArgs->size() > 0) ? static_cast<int>((*iArgs)[0]) : 0;
          const int rotaryDims = (iArgs != nullptr && iArgs->size() > 2) ? static_cast<int>((*iArgs)[2]) : 0;
          if (fIn.size() == 2) {
            NDArray* posArr = fIn[1];
            if (posArr != nullptr && !posArr->isEmpty() && (posArr->rankOf() == 0 || posArr->isScalar()) &&
                (posArr->dataType() == DataType::INT64 || posArr->dataType() == DataType::INT32)) {
              const double freqBase = (tArgs != nullptr && tArgs->size() > 0) ? (*tArgs)[0] : 10000.0;
              const double freqScale = (tArgs != nullptr && tArgs->size() > 1) ? (*tArgs)[1] : 1.0;
              sd::ops::helpers::fusedRoPE(in0, outArr, posArr, freqBase, freqScale, ropeType,
                                          context.launchContext(), rotaryDims);
              outArr->tickWriteHost();
              return Status::OK;
            }
          } else if (fIn.size() == 3) {
            NDArray* cosArr = fIn[1];
            NDArray* sinArr = fIn[2];
            if (cosArr != nullptr && sinArr != nullptr && !cosArr->isEmpty() && !sinArr->isEmpty() &&
                isNativeFloatDt(cosArr->dataType()) && isNativeFloatDt(sinArr->dataType()) &&
                cosArr->rankOf() >= 2 && cosArr->rankOf() <= 4 && sinArr->isSameShape(cosArr) &&
                cosArr->sizeAt(cosArr->rankOf() == 2 ? 0 : 1) >= in0->sizeAt(1) &&
                cosArr->sizeAt(cosArr->rankOf() - 1) >= in0->sizeAt(in0->rankOf() - 1) / 2 &&
                (cosArr->rankOf() == 2 || cosArr->sizeAt(0) >= in0->sizeAt(0))) {
              sd::ops::helpers::fusedRoPECached(in0, cosArr, sinArr, outArr, ropeType, context.launchContext());
              outArr->tickWriteHost();
              return Status::OK;
            }
          }
        }
      }
#endif
    }
  }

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

namespace {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
bool cpuPrezeroHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

__attribute__((target("avx2"))) void cpuZeroRangeNtAvx2_(uint8_t* dst, size_t len) {
  size_t i = 0;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
  const size_t head = (32u - (addr & 31u)) & 31u;
  if (head > 0 && head <= len) {
    std::memset(dst, 0, head);
    i = head;
  }
  const __m256i z = _mm256_setzero_si256();
  for (; i + 128u <= len; i += 128u) {
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), z);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32u), z);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64u), z);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96u), z);
  }
  for (; i + 32u <= len; i += 32u) {
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), z);
  }
  if (i < len) {
    std::memset(dst + i, 0, len - i);
  }
  _mm_sfence();
}
#endif

void cpuZeroBytesFast_(void* ptr, size_t bytes) {
  if (bytes == 0 || ptr == nullptr) return;
  if (bytes < 131072u) {
    std::memset(ptr, 0, bytes);
    return;
  }
  const int maxT = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physCap = std::min(16, maxT);
  const int workers = static_cast<int>(
      std::max<size_t>(1u, std::min<size_t>(static_cast<size_t>(physCap), bytes / 65536u)));
  if (workers <= 1) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (bytes >= 524288u && cpuPrezeroHasAvx2_()) {
      cpuZeroRangeNtAvx2_(static_cast<uint8_t*>(ptr), bytes);
      return;
    }
#endif
    std::memset(ptr, 0, bytes);
    return;
  }

  const bool useNt =
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
      (bytes >= 524288u && cpuPrezeroHasAvx2_());
#else
      false;
#endif
  struct ZeroCtx {
    uint8_t* base;
    size_t bytes;
    int workers;
    bool useNt;
  };
  ZeroCtx zctx{static_cast<uint8_t*>(ptr), bytes, workers, useNt};
  auto taskFn = [](int tid, void* raw) {
    const auto* c = static_cast<const ZeroCtx*>(raw);
    const size_t blocks = (c->bytes + 63u) >> 6;
    const size_t b0 = (static_cast<size_t>(tid) * blocks) / static_cast<size_t>(c->workers);
    const size_t b1 = (static_cast<size_t>(tid + 1) * blocks) / static_cast<size_t>(c->workers);
    const size_t s = b0 << 6;
    const size_t e = std::min<size_t>(c->bytes, b1 << 6);
    if (s >= e) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (c->useNt) {
      cpuZeroRangeNtAvx2_(c->base + s, e - s);
      return;
    }
#endif
    std::memset(c->base + s, 0, e - s);
  };
  const bool ranSpin = (workers <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                           ? sd::detail::tryRunCpuDecodeSpinTasks(workers, taskFn, &zctx)
                           : (workers <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                              sd::detail::tryRunCpuWideSpinTasks(workers, taskFn, &zctx));
  if (ranSpin) {
    return;
  }
  auto fallbackFn = PRAGMA_THREADS_FOR {
    for (LongType tid = start; tid < stop; ++tid) {
      taskFn(static_cast<int>(tid), &zctx);
    }
  };
  samediff::Threads::parallel_tad(fallbackFn, 0, workers);
}
}  // namespace

void cpuZeroSingleOutputArray(NDArray* arr) {
  if (arr == nullptr || arr->isView()) return;
  auto* db = arr->dataBuffer();
  if (db == nullptr) return;
  const size_t bufBytes = db->getLenInBytes();
  if (bufBytes == 0) return;
  const size_t arrBytes = static_cast<size_t>(arr->lengthOf()) * arr->sizeOfT();
  if (isZeroOffsetDenseContiguousCpu(arr) && arrBytes > 0 && arrBytes <= bufBytes &&
      db->primary() != nullptr) {
    cpuZeroBytesFast_(db->primary(), arrBytes);
    arr->tickWriteHost();
  } else {
    arr->nullify();
  }
}

void NativeDynamicShapePlan::platformPrezeroSegmentOutputs(const GraphSegment& seg, void* stream) {
  (void)stream;
  // CPU path: direct zeroing for offset-0 dense contiguous numeric/bool buffers
  // (including color-aliased pool buffers whose capacity exceeds arr->lengthOf(),
  // where NDArray::nullify() would otherwise fall back to assign(0) -> execScalar
  // with a 32-thread parallel_for barrier per output!). Large buffers (>= 128 KiB)
  // zero in parallel on the spin pool (with AVX2 non-temporal stores >= 512 KiB).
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
      // causal_conv1d_with_prefix always writes 100% of output[0] and stateOut[1] for all effectiveLen;
      // only prefixOut[2] leaves slots >= min(actualLen, L) untouched and requires pre-zeroing.
      if (slot.ident.opName == "causal_conv1d_with_prefix" && (o == 0 || o == 1)) {
        arr->tickWriteHost();
        didZero = true;
        continue;
      }
      const size_t bufBytes = db->getLenInBytes();
      if (bufBytes == 0) continue;
      const size_t arrBytes = static_cast<size_t>(arr->lengthOf()) * arr->sizeOfT();
      if (isZeroOffsetDenseContiguousCpu(arr) && arrBytes > 0 && arrBytes <= bufBytes &&
          db->primary() != nullptr) {
        cpuZeroBytesFast_(db->primary(), arrBytes);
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
