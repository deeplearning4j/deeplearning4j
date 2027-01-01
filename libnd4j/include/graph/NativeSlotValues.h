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

// The plain-value parts of a NativeSlot: its execution flags and its fused
// elementwise chain. They hold no array, op, context or pointer, so a
// description of a slot (kernelspec::SlotDescriptor) carries them by value
// without the plan header. NativeDynamicShapePlan.h includes this header; the
// structs are the same ones NativeSlot holds.

#ifndef LIBND4J_NATIVE_SLOT_VALUES_H
#define LIBND4J_NATIVE_SLOT_VALUES_H

#include <graph/kernelspec/EpiloguePlanRecord.h>
#include <system/common.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <iterator>

namespace sd {
namespace graph {

static constexpr int MAX_FUSED_CHAIN = 8;      // Max ops in a fused elementwise chain
static constexpr int MAX_PARALLEL_MATMUL = 8;  // Max horizontal matmuls in one combined GEMM group

/**
 * Horizontal parallel MatMul fusion metadata (TVM PRs #21313, #21407, #21408).
 *
 * Groups 2..MAX_PARALLEL_MATMUL cycle-safe dense 2-input matmuls sharing the
 * same left operand into one horizontal GEMM `X @ concat(W_0..W_{k-1})`.
 * When `trailingConcatSlot >= 0`, that downstream concat reuses the merged
 * output directly without a copy; when `elideBranchOutputs` is also true, no
 * per-branch split copies are emitted.
 */
struct ParallelMatmulInfo {
  bool isHead = false;
  bool isMember = false;          // Non-head matmul member OR absorbed trailing concat slot
  bool isAbsorbedConcat = false;  // True only on the absorbed trailing concat slot
  int headSlot = -1;
  int numMembers = 0;             // Number of matmuls in column order (2..MAX_PARALLEL_MATMUL)
  int memberSlots[MAX_PARALLEL_MATMUL] = {-1, -1, -1, -1, -1, -1, -1, -1};
  int trailingConcatSlot = -1;
  bool elideBranchOutputs = false;

  void clear() {
    isHead = false;
    isMember = false;
    isAbsorbedConcat = false;
    headSlot = -1;
    numMembers = 0;
    trailingConcatSlot = -1;
    elideBranchOutputs = false;
    for (int i = 0; i < MAX_PARALLEL_MATMUL; ++i) memberSlots[i] = -1;
  }
};

/**
 * Execution flags and fusion metadata.
 *
 * Fields here are either:
 *   - Compile-time resolved values that cannot be derived from OpTraits alone
 *     (outputShapeDependsOnInputValues can be cleared per-instance).
 *   - Runtime state set during warmup/fusion passes.
 *
 * Trait-derivable properties (isDataDependent, isIdentityOp, isViewCapableOp,
 * isFullyWriting, needsZeroedOutput) live as query methods on NativeSlot,
 * backed by the opTraits_ bitmask.
 */
struct SlotFlags {
  // Compile-time resolved: starts from VALUE_DEPENDENT_SHAPE || DATA_DEPENDENT,
  // then refined per-instance (e.g. concat without axis-in-last-arr cleared).
  bool outputShapeDependsOnInputValues = false;
  bool needsIntLongSync = false;
  bool isCustomOp = true;
  bool inPlaceFused = false;
  int inPlaceFusedInputIdx = -1;
  // Producer epilogue chain (FusionPass MATMUL_BIAS_ACTIVATION /
  // CONVOLUTION_BIAS_ACTIVATION, kernelspec/MatmulEpilogueBinding.h), set on
  // the producer and on every in-place member:
  int ltEpilogueType = 0;            // kernelspec::EpilogueFamily ordinal of the chain (0 none; 1 BIAS, 2 BIAS_RELU, ...)
  int ltEpilogueBiasSourceIdx = -1;
  // The residual operand's raw inputSourceIndices value (INT_MIN: none).
  int ltEpilogueResidualSourceIdx = INT_MIN;
  // A member slot's 1-based position in the chain (kernelspec::epilogueMemberOrdinal); 0 on the producer.
  int ltEpilogueMember = 0;
  // The chain's full central epilogue (activation parameters, clamp bounds, residual stage, numerics, pick rule)
  // and the producer kind it is offered as.
  kernelspec::EpiloguePlanRecord ltEpilogue;
  // Structural iArg count
  int structuralIArgCount = -1;       // -1 = all iArgs are structural
  // The slot's last `priorOutputInputs` wired inputs present its outputs'
  // CURRENT contents, in output order, as ordinary operands: an eager
  // executor binding a caller-supplied output to an op that reads it
  // (kernelspec::matmulReadsPriorOutput). 0 for every plan slot, whose
  // framework-allocated outputs are pre-zeroed (ADR-0131).
  int priorOutputInputs = 0;

  /**
   * True if this slot's output shape changes between decode steps (e.g. attention
   * mask growth, KV cache views with growing sequence dimension, position IDs).
   *
   * Set during phaseWarmup when a shape-reassign fires (step3-warmup-reassign or
   * fused-chain-warmup-reassign paths), or propagated transitively from any input
   * slot that is already dynamic.
   *
   * Effect on execution:
   *   - Slot is excluded from the frozen fast path (executeSlot early-return).
   *   - Slot's output DataBuffer is NOT frozen (addFrozenRef skipped in phaseWarmup).
   *   - Slot always runs via the normal (non-frozen) execution path every step.
   *
   * This flag is monotonic: normally classified during warmup, but a view may
   * be promoted later when replay first observes that its internal producer has
   * a dynamic extent. It is never cleared.
   */
  // Horizontal parallel MatMul group metadata (FusionPass Pass 5d).
  ParallelMatmulInfo parallelMatmul;

  bool isDynamicShape = false;
};

/**
 * How a fused chain member's secondary operand relates to the chain value. The
 * member's eager op decides it: a legacy scalar op reads element 0 only, a
 * legacy pairwise op needs identical shapes, and a broadcastable declarable
 * keeps the chain value's shape only while the secondary broadcasts into it.
 * Replay re-checks the policy against the live arrays and de-fuses on mismatch.
 *
 * FUSED_SECONDARY_CONSTANT is different in kind, not degree: the member has no
 * wired secondary array at all. Its "secondary" is a plain C++ double captured
 * once from the op's own scalar/tArg at fuse time (e.g. relu6's threshold),
 * carried in fusedChainSecondaryConstant[i] instead of resolved via
 * fusedChainSecondaryInputSources[i]. isBinaryFusedOp() still reports such a
 * code as secondary-consuming (fusedChainStep's `s` parameter is populated
 * either way); only operand *resolution* differs. There is nothing to
 * re-validate against a live array on replay, so fusedOperandPolicyViolation()
 * is never consulted for this policy.
 */
enum FusedChainSecondaryPolicy : int8_t {
  FUSED_SECONDARY_NONE = 0,
  FUSED_SECONDARY_SCALAR = 1,
  FUSED_SECONDARY_SAME_SHAPE = 2,
  FUSED_SECONDARY_BROADCAST = 3,
  FUSED_SECONDARY_CONSTANT = 4,
};

/** Fused elementwise chain metadata. */
struct FusedChain {
  bool isFusedChainHead = false;
  int fusedChainLength = 0;
  int fusedChainOpCodes[MAX_FUSED_CHAIN] = {};
  int fusedChainSlots[MAX_FUSED_CHAIN] = {};
  int fusedChainSecondaryInputSources[MAX_FUSED_CHAIN] = {};
  int8_t fusedChainSecondaryPolicy[MAX_FUSED_CHAIN] = {};
  // Per-member constant secondary, valid only where
  // fusedChainSecondaryPolicy[i] == FUSED_SECONDARY_CONSTANT (e.g. relu6's
  // threshold). Unused slots stay 0.0 and are never read.
  double fusedChainSecondaryConstant[MAX_FUSED_CHAIN] = {};
  // clipbyvalue bounds. A chain carries at most one pair; FusionPass refuses
  // members whose bounds differ from an earlier clip in the same chain.
  bool fusedChainHasClip = false;
  double fusedChainClipMin = 0.0;
  double fusedChainClipMax = 0.0;
  bool isFusedChainTail = false;

  /** Drops this slot's head metadata. Member slots own isFusedChainTail. */
  void clearHead() {
    isFusedChainHead = false;
    fusedChainLength = 0;
    std::fill(std::begin(fusedChainOpCodes), std::end(fusedChainOpCodes), 0);
    std::fill(std::begin(fusedChainSlots), std::end(fusedChainSlots), 0);
    std::fill(std::begin(fusedChainSecondaryInputSources),
              std::end(fusedChainSecondaryInputSources), INT32_MIN);
    std::fill(std::begin(fusedChainSecondaryPolicy),
              std::end(fusedChainSecondaryPolicy), FUSED_SECONDARY_NONE);
    std::fill(std::begin(fusedChainSecondaryConstant),
              std::end(fusedChainSecondaryConstant), 0.0);
    fusedChainHasClip = false;
    fusedChainClipMin = 0.0;
    fusedChainClipMax = 0.0;
  }
};

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_NATIVE_SLOT_VALUES_H
