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

// Batched GEMM group detection — platform-independent half of the batched-GEMM
// optimization.
//
// This TU is compiled for every non-Vulkan backend (CPU, CUDA, TPU; see the
// Vulkan-foreign-source exclusion for this file in cmake/MainBuildFlow.cmake —
// Vulkan keeps its own no-op definitions of these three methods in
// graph/vulkan/NativeDynamicShapePlan.cpp). It groups matmul slots with
// identical dimensions, transpose flags, A/B/C dtypes, and alpha/beta (exact
// bit pattern) using dependency analysis to ensure only truly independent
// matmuls are batched together. It does NOT know how any backend actually
// executes a group — that half (prepareBatchedGemmDevice/executeBatchedGemmGroup/
// freeBatchedGemmResources) stays platform-specific:
//   - CUDA: NativeDynamicShapePlan_batchgemm.cu (cublasGemmBatchedEx)
//   - CPU:  graph/cpu/NativeDynamicShapePlan_cuda_stubs.cpp (reuses each
//           member's own compiled op dispatch — see the comment on
//           NativeDynamicShapePlan::executeBatchedGemmGroup there for why).
//
// Execution strategy (enforced by the shared dispatch loop in
// NativeDynamicShapePlan_segments.cpp): the FIRST member in each group is the
// trigger. When the trigger slot is reached, the entire batch executes and
// outputs for ALL members are populated. Non-first members are then skipped
// when reached, since their outputs are already computed. This correctly
// handles non-consecutive matmuls with intervening ops (reshapes, relus, etc.)
// that consume earlier members' outputs.

#include <graph/NativeDynamicShapePlan.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/OpDetection.h>
#include <graph/kernelspec/MatmulGemmFlags.h>
#include <graph/dispatch/MatmulGemmFlagsSlot.h>
#include <helpers/shape.h>
#include <array/ArrayOptions.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace sd {
namespace graph {

using namespace op_detection;  // extractMatmulDims, hasTransitiveDependency, allInputsAvailableBefore

namespace {

// The raw IEEE-754 bit pattern of a double, used to key alpha/beta grouping
// exactly: a grouped batched call shares one alpha/beta across every member,
// so two slots join a group only when their bit patterns are identical --
// not merely IEEE ==, which treats -0.0 == +0.0 (grouping two members whose
// beta epilogue constants differ in sign would silently pick one sign for
// both) and NaN != NaN (which would never group two NaN-beta slots that
// should, in fact, group correctly since the grouped call computes the same
// poison NaN for both either way).
static uint64_t doubleBits(double value) {
  uint64_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

static bool sameDoubleBits(double a, double b) { return doubleBits(a) == doubleBits(b); }

struct BatchedMatmulSig {
  int M, N, K, transA, transB;
  DataType aType, bType, cType;
  double alpha, beta;

  bool operator==(const BatchedMatmulSig& o) const {
    return M == o.M && N == o.N && K == o.K &&
           transA == o.transA && transB == o.transB &&
           aType == o.aType && bType == o.bType && cType == o.cType &&
           sameDoubleBits(alpha, o.alpha) && sameDoubleBits(beta, o.beta);
  }
};

struct BatchedMatmulSigHash {
  size_t operator()(const BatchedMatmulSig& s) const {
    size_t h = std::hash<int>()(s.M);
    h ^= std::hash<int>()(s.N) << 1;
    h ^= std::hash<int>()(s.K) << 2;
    h ^= std::hash<int>()(s.transA) << 3;
    h ^= std::hash<int>()(s.transB) << 4;
    h ^= std::hash<int>()(static_cast<int>(s.aType)) << 5;
    h ^= std::hash<int>()(static_cast<int>(s.bType)) << 6;
    h ^= std::hash<int>()(static_cast<int>(s.cType)) << 7;
    h ^= std::hash<uint64_t>()(doubleBits(s.alpha)) << 8;
    h ^= std::hash<uint64_t>()(doubleBits(s.beta)) << 9;
    return h;
  }
};

// Platform-neutral replacement for the old cudaTypeFor()-based gate: the set of
// element types any backend's batched-GEMM execution path supports today
// (cuBLAS[Lt] batched calls on CUDA; per-member dispatch through each op's own
// compiled/platform-helper path on CPU). Kept identical across backends so
// detection produces the same groups everywhere ("match the CUDA grouping
// semantics exactly") — a backend that cannot execute a dtype combination is
// expected to reject it in its own executeBatchedGemmGroup, not here.
static bool isBatchableGemmElementType(DataType dt) {
  switch (dt) {
    case FLOAT32:
    case HALF:
    case BFLOAT16:
    case DOUBLE:
      return true;
    default:
      return false;
  }
}

static bool supportedBatchedGemmTypes(DataType aType, DataType bType, DataType cType) {
  if (!isBatchableGemmElementType(aType) || !isBatchableGemmElementType(bType) ||
      !isBatchableGemmElementType(cType)) {
    return false;
  }

  const bool anyDouble = aType == DOUBLE || bType == DOUBLE || cType == DOUBLE;
  const bool allDouble = aType == DOUBLE && bType == DOUBLE && cType == DOUBLE;
  if (anyDouble && !allDouble) return false;

  // cublasGemmBatchedEx with CUBLAS_COMPUTE_32F supports mixed HALF/FLOAT32 A/B
  // in CUDA 12+. Allow mixed types within {HALF, FLOAT32, BFLOAT16} — the CUDA
  // execution path uses cublasGemmBatchedEx with per-operand cudaDataType and
  // FP32 accumulation. Only reject mixed types outside the supported set.
  if (aType != bType) {
    const bool aMixed = (aType == HALF || aType == FLOAT32 || aType == BFLOAT16);
    const bool bMixed = (bType == HALF || bType == FLOAT32 || bType == BFLOAT16);
    if (!aMixed || !bMixed) return false;
  }

  if (!allDouble && cType != FLOAT32 && cType != HALF && cType != BFLOAT16) return false;
  return true;
}

static bool singleMatrixRowMajor(NDArray* arr, int rows, int cols) {
  if (arr == nullptr || arr->rankOf() < 2 || arr->rankOf() > 3) return false;
  if (arr->rankOf() == 3 && arr->sizeAt(0) != 1) return false;
  if (arr->sizeAt(-2) != rows || arr->sizeAt(-1) != cols) return false;
  return arr->strideAt(-1) == 1 && (rows == 1 || arr->strideAt(-2) == cols);
}

}  // namespace

// Resolve shape info for a matmul input given its source index.
// Priority: live NDArray (outputSlots_ / external) -> the producing step's cached output shape.
// srcIdx is a flat output-slot index, not a step index: multi-output producers shift the
// two apart, so the producer and its output position are resolved from the output wiring.
const LongType* NativeDynamicShapePlan::resolveInputShapeInfo(
    int srcIdx, NDArray** externalArrays, int numExt) const {
  if (srcIdx >= 0) {
    if (srcIdx < totalOutputSlots_ && outputSlots_[srcIdx] != nullptr) {
      return outputSlots_[srcIdx]->shapeInfo();
    }
    const int producerStep = dsp::findProducingStepForOutputSlot(slots_, numSlots_, srcIdx);
    if (producerStep < 0) return nullptr;
    const NativeSlot& srcSlot = slots_[producerStep];
    if (!srcSlot.shapeCacheValid()) return nullptr;
    for (int o = 0; o < srcSlot.wiring.numOutputs; o++) {
      if (srcSlot.wiring.outputSlotIndices[o] != srcIdx) continue;
      if (o < static_cast<int>(srcSlot.shapeCache.cachedOutputShapes.size())) {
        return srcSlot.shapeCache.cachedOutputShapes[o];
      }
      return nullptr;
    }
  } else {
    int extIdx = -(srcIdx + 1);
    if (extIdx < numExt && externalArrays[extIdx] != nullptr) {
      return externalArrays[extIdx]->shapeInfo();
    }
  }
  return nullptr;
}

// ── Main detection ───────────────────────────────────────────────────────────

void NativeDynamicShapePlan::detectBatchedGemmGroups(NDArray** externalArrays, int numExt) {
  batchedGemmGroups_.clear();
  slotToBatchedGemmGroup_.assign(numSlots_, -1);
  // A trigger's segment stages the inputs of its group's members in other
  // segments, so the per-segment input lists follow the group table.
  segmentInputSources_.clear();

  if (!Environment::getInstance().dspBatchedGemm()) return;

  // Build reverse map: output slot index -> producing step index
  std::vector<int> outputSlotToStep(totalOutputSlots_, -1);
  for (int i = 0; i < numSlots_; i++) {
    for (int o = 0; o < slots_[i].wiring.numOutputs; o++) {
      int outIdx = slots_[i].wiring.outputSlotIndices[o];
      if (outIdx >= 0 && outIdx < totalOutputSlots_) {
        outputSlotToStep[outIdx] = i;
      }
    }
  }

  int totalMatmuls = 0, resolvedMatmuls = 0, dimFailMatmuls = 0;
  int fromArray = 0, fromCache = 0;
  int depRejected = 0, inputRejected = 0;
  int typeRejected = 0, layoutRejected = 0, outerProductRejected = 0;

  // One bucket per signature across the whole plan. Each lowering chain is its own
  // segment, so independent matmuls of one signature usually sit in different
  // segments; the dependency checks below are plan-wide and already order them.
  std::unordered_map<BatchedMatmulSig, std::vector<int>, BatchedMatmulSigHash> sigBuckets;
  std::vector<int> segmentOfSlot(numSlots_, -1);

  for (size_t segIdx = 0; segIdx < segments_.size(); ++segIdx) {
    auto& seg = segments_[segIdx];

    auto resolveArray = [&](int srcIdx) -> NDArray* {
      if (srcIdx >= 0 && srcIdx < totalOutputSlots_) {
        return outputSlots_[srcIdx];
      }
      if (srcIdx < 0) {
        int extIdx = -(srcIdx + 1);
        if (extIdx >= 0 && extIdx < numExt) return externalArrays[extIdx];
      }
      return nullptr;
    };

    for (int i = seg.def.startSlot; i <= seg.def.endSlot; i++) {
      NativeSlot& slot = slots_[i];
      // Eligibility and every GEMM flag come from the row's matmul contract
      // (kernelspec::matmulGemmFlags) -- never the OP_TRAIT_MATMUL marker plus
      // an arity check, never raw iArgs/tArgs. OP_TRAIT_MATMUL is a pure
      // semantics marker ("this op is a contraction") carried by every
      // MATMUL-category op, and the GEMM expansion is shared by rows whose
      // arguments are not cuBLAS's transA/transB/transZ + alpha/beta ABI:
      // tensormmul's iArgs are its contraction axes, batched_gemm's its
      // transposes and dimensions, and the fixed GEMMs' (vlm_vision_projection,
      // column_parallel_linear, row_parallel_linear) are tp size, tp rank and
      // gather-or-reduce. Read as transpose flags they group a slot under the
      // wrong operand layout. matmulGemmFlags declines every row with its own
      // argument convention and gives a fixed GEMM its real flags
      // (untransposed, alpha 1, beta 0), so a fixed-GEMM slot whose operands
      // share a shape and dtype groups like the plain matmul it computes.
      kernelspec::MatmulGemmFlags flags;
      if (!kernelspec::matmulGemmFlags(slot, flags) || slot.wiring.numInputs != 2 ||
          slot.cf.controlFlowType != CF_NONE || slot.frozenConstantSlot() ||
          slot.flags.parallelMatmul.isHead || slot.flags.parallelMatmul.isMember) continue;
      // Grouped cuBLAS changes the K recurrence and cannot implement SERIAL_FMA.
      if (flags.serialFma) continue;
      // The group call stores op(A) @ op(B) into C; a transposed output has no group field.
      if (flags.transposeZ) continue;
      // A beta != 0 slot (dsp::matmulReadsOutputBuffer) no longer excludes here:
      // the grouped cublasXgemmBatched call below passes the group's own shared
      // alpha/beta instead of hardcoding 1.0/0.0, and every such slot's output is
      // pre-zeroed per-member on every execute (the same mechanism that makes
      // matmulReadsOutputBuffer true in the first place), so cuBLAS's own beta*C
      // against that freshly-zeroed C reproduces native's beta*0.0 exactly for
      // every member of the group, with no per-slot epilogue needed. The pre-zero
      // and this grouping decode beta through the same matmulGemmFlags, so a slot
      // is pre-zeroed exactly when its group's beta is nonzero.

      totalMatmuls++;

      int srcA = slot.wiring.inputSourceIndices[0];
      int srcB = slot.wiring.inputSourceIndices[1];
      const LongType* shapeA = resolveInputShapeInfo(srcA, externalArrays, numExt);
      const LongType* shapeB = resolveInputShapeInfo(srcB, externalArrays, numExt);

      if (shapeA != nullptr) {
        bool wasFromArray = false;
        if (srcA >= 0 && srcA < totalOutputSlots_) {
          NDArray* arr = outputSlots_[srcA];
          if (arr == nullptr) arr = outputSlots_[srcA];
          wasFromArray = (arr != nullptr);
        } else if (srcA < 0) {
          wasFromArray = true;
        }
        if (wasFromArray) fromArray++; else fromCache++;
      }

      int M, N, K, transA, transB;
      DataType shapeDtype;
      if (!extractMatmulDims(flags, shapeA, shapeB, M, N, K, transA, transB, shapeDtype)) {
        dimFailMatmuls++;
        if (dimFailMatmuls <= 10) {
          int rA = shapeA ? (int)shape::rank(shapeA) : -1;
          int rB = shapeB ? (int)shape::rank(shapeB) : -1;
          DSP_DIAG(EXECUTE, "  matmul slot %d: dim extract failed (shapeA=%p rankA=%d shapeB=%p rankB=%d srcA=%d srcB=%d)",
                    i, shapeA, rA, shapeB, rB, srcA, srcB);
        }
        continue;
      }
      (void)shapeDtype;

      resolvedMatmuls++;

      NDArray* arrA = resolveArray(srcA);
      NDArray* arrB = resolveArray(srcB);
      NDArray* arrC = nullptr;
      if (slot.wiring.numOutputs >= 1) {
        int outSlotIdx = slot.wiring.outputSlotIndices[0];
        if (outSlotIdx >= 0 && outSlotIdx < totalOutputSlots_) arrC = outputSlots_[outSlotIdx];
      }
      if (arrA == nullptr || arrB == nullptr || arrC == nullptr) {
        layoutRejected++;
        continue;
      }

      const DataType aType = arrA->dataType();
      const DataType bType = arrB->dataType();
      const DataType cType = arrC->dataType();
      if (!supportedBatchedGemmTypes(aType, bType, cType)) {
        typeRejected++;
        continue;
      }

      const bool rowMajorA = singleMatrixRowMajor(arrA, transA ? K : M, transA ? M : K);
      const bool rowMajorB = singleMatrixRowMajor(arrB, transB ? N : K, transB ? K : N);
      const bool rowMajorC = singleMatrixRowMajor(arrC, M, N);
      if (!rowMajorA || !rowMajorB || !rowMajorC) {
        layoutRejected++;
        continue;
      }

      const double alpha = flags.alpha;
      const double beta = flags.beta;
      // ADR-0131: a K == 1, beta == 0 matmul is an outer product whose native contract seeds the
      // sum with +0 (mmulMxM's needsZeroSeededOuterProduct routes it to the zero-seeded in-house
      // kernel), so a (+0) * (-0) product stores +0. Batched vendor GEMMs store the raw scaled
      // product (-0) instead; MmulHelper's own batched path declines this case for the same reason.
      // A grouped member must store exactly the bits its slot stores, so it stays ungrouped.
      // alpha == 0 is excluded as there: vendor GEMMs skip the A/B read and return beta * C.
      if (K == 1 && beta == 0.0 && alpha != 0.0) {
        outerProductRejected++;
        continue;
      }
      // Large compute-bound HALF/BFLOAT16 prefill GEMMs already saturate all SMs individually
      // via MmulHelper's cublasGemmEx / cublasLt heuristics (e.g. Blackwell nvjet TMA kernels).
      // Routing them through cublasGemmBatchedEx loses single-GEMM heuristics and can fall back
      // to slow legacy WMMA kernels (measured 5.7x slower on GB10 SM121 for [2048,6656]x[19968,6656]^T).
      // Keep batched-GEMM grouping for small-M decode/speculative-decode and small-matrix graphs.
      const bool isLowPrec = (aType == BFLOAT16 || bType == BFLOAT16 || cType == BFLOAT16 ||
                              aType == HALF || bType == HALF || cType == HALF);
      const int64_t macs = static_cast<int64_t>(M) * static_cast<int64_t>(N) * static_cast<int64_t>(K);
      if (isLowPrec && M >= 64 && macs >= (1LL << 24)) {
        continue;
      }
      BatchedMatmulSig sig{M, N, K, transA, transB, aType, bType, cType, alpha, beta};
      sigBuckets[sig].push_back(i);
      segmentOfSlot[i] = static_cast<int>(segIdx);
    }
  }

  {
    // For each bucket, split into independent sub-groups using dependency analysis.
    // Two matmuls can be in the same group iff:
    //   1. Neither transitively depends on the other's output
    //   2. All inputs of every member are available at the first member's position
    //      (produced by steps before the first member, or external)
    for (auto& [sig, slotVec] : sigBuckets) {
      if (slotVec.size() < 2) continue;

      std::sort(slotVec.begin(), slotVec.end());

      // Build independent sub-groups greedily
      std::vector<std::vector<int>> subGroups;

      for (int slot : slotVec) {
        bool addedToExisting = false;

        for (auto& sg : subGroups) {
          int firstSlot = sg.front();

          // Multi-GPU: a batched-GEMM group must live entirely on one device. assignDevices()
          // can place same-shape matmuls on different GPUs; batching them would issue a single
          // cuBLAS batched call whose per-matrix A/B/C device pointers straddle devices (illegal
          // access) and whose grouped members skip independent per-device output allocation.
          // Only group slots that share targetDeviceId.
          if (slots_[slot].targetDeviceId != slots_[firstSlot].targetDeviceId) {
            continue;
          }

          // Check 1: all inputs of 'slot' must be available at firstSlot's position
          if (!allInputsAvailableBefore(slots_[slot], firstSlot, totalOutputSlots_, outputSlotToStep)) {
            inputRejected++;
            continue;
          }

          // Check 2: no transitive dependency from 'slot' to any existing member
          std::unordered_set<int> existingMembers(sg.begin(), sg.end());
          int minExisting = sg.front();

          if (hasTransitiveDependency(slots_, numSlots_, totalOutputSlots_,
                                       outputSlotToStep, slot, existingMembers, minExisting)) {
            depRejected++;
            continue;
          }

          sg.push_back(slot);
          addedToExisting = true;
          break;
        }

        if (!addedToExisting) {
          subGroups.push_back({slot});
        }
      }

      // Create BatchedGemmGroup for each sub-group with >= 2 members
      for (auto& sg : subGroups) {
        if (sg.size() < 2) continue;

        // Cap at 32 per batch
        for (size_t start = 0; start < sg.size(); start += 32) {
          size_t end = std::min(start + 32, sg.size());
          if (end - start < 2) continue;

          int groupIdx = static_cast<int>(batchedGemmGroups_.size());
          BatchedGemmGroup group;
          group.slotIndices.assign(sg.begin() + start, sg.begin() + end);
          group.triggerSlot = group.slotIndices.front();  // FIRST member is trigger
          group.M = sig.M;
          group.N = sig.N;
          group.K = sig.K;
          group.transA = sig.transA;
          group.transB = sig.transB;
          group.aType = sig.aType;
          group.bType = sig.bType;
          group.cType = sig.cType;
          group.alpha = sig.alpha;
          group.beta = sig.beta;
          group.d_A_ptrs = nullptr;
          group.d_B_ptrs = nullptr;
          group.d_C_ptrs = nullptr;
          group.h_A_ptrs = nullptr;
          group.h_B_ptrs = nullptr;
          group.h_C_ptrs = nullptr;
          group.maxBatchSize = static_cast<int>(end - start);
          // Every segment that holds a member owns the group: an address
          // change in any of them makes the group's pointer arrays stale.
          for (size_t s = start; s < end; s++) {
            const int owner = segmentOfSlot[sg[s]];
            if (std::find(group.ownerSegmentIndices.begin(), group.ownerSegmentIndices.end(),
                          owner) == group.ownerSegmentIndices.end()) {
              group.ownerSegmentIndices.push_back(owner);
            }
          }
          batchedGemmGroups_.push_back(std::move(group));

          for (size_t s = start; s < end; s++) {
            slotToBatchedGemmGroup_[sg[s]] = groupIdx;
          }

          DSP_DIAG(EXECUTE, "batched GEMM group %d: %d matmuls, slots [%d..%d] M=%d N=%d K=%d transA=%d transB=%d aType=%d bType=%d cType=%d trigger=%d",
                    groupIdx, (int)(end - start), (int)sg[start], (int)sg[end - 1],
                    sig.M, sig.N, sig.K, sig.transA, sig.transB,
                    (int)sig.aType, (int)sig.bType, (int)sig.cType,
                    (int)sg[start]);
        }
      }
    }
  }

  DSP_DIAG(EXECUTE, "detectBatchedGemmGroups: found %d groups from %d segments "
            "(totalMatmuls=%d resolved=%d dimFail=%d depRejected=%d inputRejected=%d "
            "typeRejected=%d layoutRejected=%d outerProductRejected=%d fromArray=%d fromCache=%d)",
            (int)batchedGemmGroups_.size(), (int)segments_.size(),
            totalMatmuls, resolvedMatmuls, dimFailMatmuls, depRejected, inputRejected,
            typeRejected, layoutRejected, outerProductRejected, fromArray, fromCache);

  // Gap caches record, per slot, whether a group serves it and whether its segment
  // zeroes it on entry; both follow the group table.
  if (!batchedGemmGroups_.empty()) platformResetGapCaches();
}

// ── Dispatch rules for groups that span segments ─────────────────────────────

bool NativeDynamicShapePlan::batchedGemmGroupDispatchable(
    int groupIdx, const GraphSegment& seg, bool streamIsCapturing) const {
  const auto& group = batchedGemmGroups_[groupIdx];
  bool withinSegment = true;
  for (int memberSlot : group.slotIndices) {
    if (memberSlot < seg.def.startSlot || memberSlot > seg.def.endSlot) {
      withinSegment = false;
      break;
    }
  }
  if (withinSegment) return true;
  // One batched call reaches only arrays on its own device. Groups form on one
  // device, but placement can move a segment afterwards.
  const int triggerDevice = slots_[group.triggerSlot].targetDeviceId;
  for (int memberSlot : group.slotIndices) {
    if (slots_[memberSlot].targetDeviceId != triggerDevice) return false;
  }
  // The call writes outputs other segments own, before those segments are entered.
  // Recorded into this segment's graph it would replay with their addresses in its
  // device pointer arrays, and before pointers settle a later segment can still
  // rebind an output the call already wrote.
  return !streamIsCapturing && planLifecycle_.pointersStable();
}

void NativeDynamicShapePlan::noteBatchedGemmGroupDispatched(
    int groupIdx, int slotIdx, const GraphSegment& seg) {
  auto& group = batchedGemmGroups_[groupIdx];
  group.dispatchedInvocation = invocationGeneration_;
  if (DSP_DIAG_ENABLED(EXECUTE)) {
    int outside = 0;
    for (int memberSlot : group.slotIndices) {
      if (memberSlot < seg.def.startSlot || memberSlot > seg.def.endSlot) outside++;
    }
    DSP_DIAG(EXECUTE, "batched GEMM group %d dispatched at slot %d: %d members, %d outside seg[%d-%d]",
             groupIdx, slotIdx, static_cast<int>(group.slotIndices.size()), outside,
             seg.def.startSlot, seg.def.endSlot);
  }
}

bool NativeDynamicShapePlan::batchedGemmMemberCovered(int slotIdx) const {
  if (slotIdx < 0 || slotIdx >= static_cast<int>(slotToBatchedGemmGroup_.size())) return false;
  const int groupIdx = slotToBatchedGemmGroup_[slotIdx];
  if (groupIdx < 0 || groupIdx >= static_cast<int>(batchedGemmGroups_.size())) return false;
  const auto& group = batchedGemmGroups_[groupIdx];
  return group.triggerSlot != slotIdx && invocationGeneration_ != 0 &&
         group.dispatchedInvocation == invocationGeneration_;
}

// ── Post-merge slot dispatch reconciliation ──────────────────────────────────
// Slot-level dispatch tables (batchedGemmGroups_, slotToBatchedGemmGroup_) are
// built before island merging and can reference slots across multiple replay
// units. After merging, slots in merged groups are replayed by a CUDA graph.
// If a batched GEMM group's trigger slot lands in a merged unit, it never fires
// during replay — orphaning non-trigger members in unmerged gaps (their matmul
// output stays as zeros from prezero → degenerate output).
//
// Only CUDA's graph backend (NativeDynamicShapePlan_gpubackend.cu) merges
// replay units today, so this is only ever called with a non-trivial
// ReplaySchedule on CUDA; on CPU/TPU it is live but currently unreachable
// (no caller merges units into a ReplaySchedule), and returns immediately
// below once batchedGemmGroups_ is empty or no unit reports mergedGroupId >= 0.
//
// One pass over units to collect merged slots, one pass over groups to fix up.

void NativeDynamicShapePlan::reconcileSlotDispatchAfterMerge(const ReplaySchedule& sched) {
  if (batchedGemmGroups_.empty()) return;

  // Pass 1: collect merged slot indices into a dense boolean vector (O(1) lookup)
  int mapSize = static_cast<int>(slotToBatchedGemmGroup_.size());
  std::vector<bool> isMerged(mapSize, false);
  bool anyMerged = false;
  for (auto& u : sched.units) {
    if (u.mergedGroupId < 0) continue;
    for (int s = u.startSlot; s <= u.endSlot && s < mapSize; s++) {
      isMerged[s] = true;
      slotToBatchedGemmGroup_[s] = -1;  // clear mapping immediately
    }
    anyMerged = true;
  }
  if (!anyMerged) return;

  // Pass 2: fix up each group — remove merged members, collect orphans for re-grouping
  int disabledGroups = 0, removedSlots = 0;

  // Collect orphaned gap-side matmuls with their signature for cross-segment re-grouping.
  // segIdxs carries forward the disabled group's own ownerSegmentIndices (see
  // BatchedGemmGroup in NativeDynamicShapePlan.h) so a slot's true owning
  // segment(s) survive into any new group it gets re-bucketed into below.
  struct OrphanInfo { int slotIdx; BatchedMatmulSig sig; std::vector<int> segIdxs; };
  std::vector<OrphanInfo> orphans;

  for (int gi = 0; gi < static_cast<int>(batchedGemmGroups_.size()); gi++) {
    auto& group = batchedGemmGroups_[gi];

    auto it = std::remove_if(group.slotIndices.begin(), group.slotIndices.end(),
                             [&](int s) { return s < mapSize && isMerged[s]; });
    int removed = static_cast<int>(std::distance(it, group.slotIndices.end()));
    if (removed == 0) continue;

    group.slotIndices.erase(it, group.slotIndices.end());
    removedSlots += removed;

    if (static_cast<int>(group.slotIndices.size()) < 2) {
      // Collect orphans with their signature before clearing — they may re-group
      // with orphans from other segments that share the same (M,N,K,trans,types).
      BatchedMatmulSig sig{group.M, group.N, group.K, group.transA, group.transB,
                           group.aType, group.bType, group.cType, group.alpha, group.beta};
      for (int s : group.slotIndices) {
        orphans.push_back({s, sig, group.ownerSegmentIndices});
        slotToBatchedGemmGroup_[s] = -1;
      }
      group.slotIndices.clear();
      group.triggerSlot = -1;
      disabledGroups++;
    } else {
      // Reassign trigger + update mapping (group index unchanged, no erasure)
      group.triggerSlot = group.slotIndices.front();
      for (int s : group.slotIndices) {
        slotToBatchedGemmGroup_[s] = gi;
      }
    }
  }

  DSP_DIAG(EXECUTE, "reconcileSlotDispatchAfterMerge: %d matmul slots removed, %d groups disabled, %d orphans",
           removedSlots, disabledGroups, (int)orphans.size());

  // Pass 3: Re-group orphaned matmuls across segments by signature.
  // After island merging, each segment may have had its bgemm group reduced to 1 member.
  // Orphans from different segments with the same (M,N,K,transA,transB,types) can form
  // new cross-segment batched groups — e.g. 24 transformer layers each contributing
  // one gap-side matmul with identical dimensions.
  if (orphans.size() >= 2) {
    // Build reverse map for dependency analysis
    std::vector<int> outputSlotToStep(totalOutputSlots_, -1);
    for (int i = 0; i < numSlots_; i++) {
      for (int o = 0; o < slots_[i].wiring.numOutputs; o++) {
        int outIdx = slots_[i].wiring.outputSlotIndices[o];
        if (outIdx >= 0 && outIdx < totalOutputSlots_) {
          outputSlotToStep[outIdx] = i;
        }
      }
    }

    // Bucket orphans by signature; also remember each slot's own owning
    // segment(s) so the cross-segment groups built below can union them.
    std::unordered_map<BatchedMatmulSig, std::vector<int>, BatchedMatmulSigHash> orphanBuckets;
    std::unordered_map<int, std::vector<int>> orphanSegsBySlot;
    for (auto& o : orphans) {
      orphanBuckets[o.sig].push_back(o.slotIdx);
      orphanSegsBySlot[o.slotIdx] = o.segIdxs;
    }

    int regroupedSlots = 0, newGroups = 0;
    for (auto& [sig, slotsInBucket] : orphanBuckets) {
      if (slotsInBucket.size() < 2) continue;

      std::sort(slotsInBucket.begin(), slotsInBucket.end());

      // Build independent sub-groups with dependency analysis (same as detectBatchedGemmGroups)
      std::vector<std::vector<int>> subGroups;

      for (int slot : slotsInBucket) {
        bool addedToExisting = false;

        for (auto& sg : subGroups) {
          int firstSlot = sg.front();

          // Same rule as detectBatchedGemmGroups: one batched call reads and writes
          // through per-matrix device pointers, so a group lives on one device.
          // Orphans come from different segments, which assignDevices() can place apart.
          if (slots_[slot].targetDeviceId != slots_[firstSlot].targetDeviceId) {
            continue;
          }

          if (!allInputsAvailableBefore(slots_[slot], firstSlot, totalOutputSlots_, outputSlotToStep)) {
            continue;
          }

          std::unordered_set<int> existingMembers(sg.begin(), sg.end());
          int minExisting = sg.front();

          if (hasTransitiveDependency(slots_, numSlots_, totalOutputSlots_,
                                       outputSlotToStep, slot, existingMembers, minExisting)) {
            continue;
          }

          sg.push_back(slot);
          addedToExisting = true;
          break;
        }

        if (!addedToExisting) {
          subGroups.push_back({slot});
        }
      }

      // Create groups for sub-groups with >= 2 members (cap at 32 per batch)
      for (auto& sg : subGroups) {
        if (sg.size() < 2) continue;

        for (size_t start = 0; start < sg.size(); start += 32) {
          size_t end = std::min(start + 32, sg.size());
          if (end - start < 2) continue;

          int groupIdx = static_cast<int>(batchedGemmGroups_.size());
          BatchedGemmGroup group;
          group.slotIndices.assign(sg.begin() + start, sg.begin() + end);
          group.triggerSlot = group.slotIndices.front();
          group.M = sig.M; group.N = sig.N; group.K = sig.K;
          group.transA = sig.transA; group.transB = sig.transB;
          group.aType = sig.aType; group.bType = sig.bType; group.cType = sig.cType;
          group.alpha = sig.alpha; group.beta = sig.beta;
          group.d_A_ptrs = nullptr; group.d_B_ptrs = nullptr; group.d_C_ptrs = nullptr;
          group.h_A_ptrs = nullptr; group.h_B_ptrs = nullptr; group.h_C_ptrs = nullptr;
          group.maxBatchSize = static_cast<int>(end - start);
          // Union every member's original owning segment(s) -- this is the
          // cross-segment case BatchedGemmGroup::ownerSegmentIndices exists
          // for: members here can come from different pre-merge segments
          // that happened to share one (M,N,K,trans,types) signature.
          {
            std::unordered_set<int> owners;
            for (size_t s = start; s < end; s++) {
              auto it = orphanSegsBySlot.find(sg[s]);
              if (it != orphanSegsBySlot.end()) owners.insert(it->second.begin(), it->second.end());
            }
            group.ownerSegmentIndices.assign(owners.begin(), owners.end());
          }
          batchedGemmGroups_.push_back(std::move(group));

          for (size_t s = start; s < end; s++) {
            slotToBatchedGemmGroup_[sg[s]] = groupIdx;
          }
          regroupedSlots += static_cast<int>(end - start);
          newGroups++;
        }
      }
    }

    if (regroupedSlots > 0) {
      DSP_DIAG(EXECUTE, "reconcileSlotDispatchAfterMerge: re-grouped %d orphans into %d cross-segment groups",
               regroupedSlots, newGroups);
    }
  }

  // The group table changed; see detectBatchedGemmGroups.
  segmentInputSources_.clear();
  platformResetGapCaches();
}

}  // namespace graph
}  // namespace sd
