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

#ifndef LIBND4J_OPS_HELPERS_LOSSREDUCEFOLD_H
#define LIBND4J_OPS_HELPERS_LOSSREDUCEFOLD_H

#include <array/NDArray.h>
#include <system/common.h>

// Every LOSS_REDUCTION row (KernelSpecOpTable.cpp's mean_sqerr_loss,
// absolute_difference_loss, hinge_loss, huber_loss, log_loss, and their
// _grad counterparts; log_poisson_loss, mean_pairwssqerr_loss,
// sigm_cross_entropy_loss, softmax_cross_entropy_loss and
// cosine_distance_loss have no row and run native only) declares
// .reduceBlock(reduceKernelBlock()), and
// KernelTemplates.h's nativeLossOrder resolves it at
// kernelspec::ReduceLaunch::GRID -- the same resolveReduceBlock(
// reduceKernelBlock(), count, GRID) call execution/cuda/LaunchDims.cu's
// getReduceDims itself makes for a plain reduceNumber, so the declared
// association and native CUDA's real launch are the same single source of
// truth, not two independent descriptions of the same intent (ADR-0141/
// ADR-0146). A compiled lane's own streamed fold
// (admitStreamedLossReduction/emitStreamedLossReductionPasses,
// KernelTemplates.h) folds program.passes through the SAME shared
// gridPass/fold templates and fixed ascending cross-block merge a plain
// REDUCE row's GRID fold already uses; until LOSS_REDUCTION's own stage
// planner (LossStageHooks.h familyStages) gains the same GRID publish/merge
// KernelStage split reduceStagesOf already has for REDUCE,
// admitStreamedLossReduction declines order.blocks > 1 outright rather than
// let a lane with a gridPrograms hook (Triton/NVRTC-PTX, Vulkan) silently
// fold only the one block its single dispatched instance actually ran.
//
// Every one of the ten weighted loss ops in generic/loss/*.cpp (with or
// without a row) folds, in its forward and backward passes,
// its weighted-error sum, weights sum, and nonzero-weight count through
// lossReduceSum/lossReduceCountNonZero below instead of calling
// NDArray::reduceNumber(reduce::Sum/CountNonZero, ...) directly -- one
// declared entry point for every LOSS_REDUCTION row's native whole-array
// scalar fold(s), kept even though both implementations are now a plain
// passthrough to NDArray::reduceNumber (CPU always was; CUDA's own
// hand-wired BLOCK-only launch, which used to diverge from getReduceDims'
// GRID here, has been removed in favor of that single canonical path). A
// future change to either side's association only has one call site to
// update, and generic/loss/*.cpp never needs to know which NDArray::
// reduceNumber overload (SameOps vs LongOps) a given op requires.
namespace sd {
namespace ops {
namespace helpers {

// Whole-array scalar SUM, in the row's declared LOSS_REDUCTION association.
// `input` and `output` follow NDArray::reduceNumber(reduce::Sum, output)'s
// own contract exactly (output must be scalar, same dtype as input).
SD_LIB_HIDDEN void lossReduceSum(NDArray* input, NDArray* output);

// Whole-array scalar count of nonzero elements, same association contract as
// lossReduceSum above (used by the MEAN_BY_NONZERO_WEIGHT_COUNT reduction
// mode's weights count). reduce::CountNonZero is a LongOps reduction, so
// `output` must be scalar and INT64 (as NDArray::reduceNumber(reduce::
// CountNonZero, output) itself requires).
SD_LIB_HIDDEN void lossReduceCountNonZero(NDArray* input, NDArray* output);

// A weights array holding one element is one weight shared by every loss,
// whatever its rank ([], [1], [1, 1], ...): the ops work on it as a rank-0
// scalar (ADR-0173). Returns `weights` itself when it is already rank 0 or
// holds any other number of elements; otherwise a new rank-0 array of the
// same type and value, which the caller owns.
SD_LIB_HIDDEN NDArray* lossScalarWeights(NDArray* weights, LaunchContext* context);

// The two mean reductions (reductionMode 2: by the weight sum S; 3: by the count C of non-zero
// weights), computed on the device (helpers/impl/LossMeanReduction.cpp, ADR-0173): no host read of
// a device scalar, which a CUDA graph capture would freeze. A zero denominator gives 0.
// `weightsBroad` is `weights` tiled to the losses, or `weights` itself when it is rank 0 or already
// has the losses' shape; a one-element `weights` stands for one copy per loss.

// S or C over numLosses losses, into the rank-0 floating `denominator`.
SD_LIB_HIDDEN void lossMeanDenominator(int reductionMode, NDArray* weights, NDArray* weightsBroad,
                                       LongType numLosses, NDArray* denominator);

// output = sum(weightedLosses) / S or / C.
SD_LIB_HIDDEN void lossWeightedMean(int reductionMode, NDArray* weightedLosses, NDArray* weights,
                                    NDArray* weightsBroad, NDArray* output);

// Gradient of the mean of sum(losses * weightsBroad): every array in `derivatives` (the per-element
// derivatives of the unweighted losses; any shape weightsBroad broadcasts to) is multiplied by
// weightsBroad / S or / C, and dLdw (the weights' shape) receives (losses * S - sum(losses *
// weightsBroad)) / S^2 for mode 2 (0 for a rank-0 weight) or losses / C for mode 3, summed over the
// axes the weights were broadcast along.
SD_LIB_HIDDEN void lossMeanGradient(int reductionMode, NDArray* losses, NDArray* weights, NDArray* weightsBroad,
                                    const std::vector<NDArray*>& derivatives, NDArray* dLdw);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPS_HELPERS_LOSSREDUCEFOLD_H
