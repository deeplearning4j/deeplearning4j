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

#ifndef LIBND4J_KERNELSPEC_NORMREGION_H
#define LIBND4J_KERNELSPEC_NORMREGION_H

#include <graph/kernelspec/NormContract.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <graph/kernelspec/RowDispatch.h>

#include <cstdint>
#include <string>
#include <vector>

// NORM/1 (ADR-0155 "Derived registration for delegation backends", ADR-0158
// "NORM region for delegation backends"): the central normalization region a
// vendor softmax/layer_norm/rms_norm/batchnorm primitive (oneDNN's eltwise
// softmax + layer_normalization, cuDNN's softmax/batchnorm, MIOpen's softmax,
// ACL's NESoftmaxLayer, Accelerate's vDSP softmax) delegates to. This is the
// NORM/1 sibling of ELEMENTWISE_BINARY/1 (ElementwiseBinaryRegion.h) and
// REDUCE/1 (RowDispatch.h's own dispatchProgramMetadata REDUCE case): where
// those regions project a MAP or REDUCE RowDispatch, this one projects a
// RowProgramKind::NORM RowDispatch (d.norm / d.normProgram, already resolved
// by dispatchSlot/dispatchEager) plus the row's declared ReduceBlockSpec
// (d.row->reduceBlock) -- NO parallel descriptor, NO re-derivation of axes,
// parameters or epsilon: every fact projectNormRegion states already lives on
// NormContract/NormProgram/ReduceBlockSpec, read once.
//
// Admission never throws: every structural question NormStageTemplates.h's
// normParameterAxes (and NormContract's own describeNormContractCore) would
// otherwise THROW_EXCEPTION on is re-checked here first and declined with a
// reason instead (normParameterHasCentralCoordinateMap below).
namespace sd {
namespace kernelspec {

// ── NORM/1's own policy literals (dispatchProgramMetadata's central region
// vocabulary, RowDispatch.h's own kWindowPoolAssociationPolicy /
// kReduceSequentialFoldPolicy doc comment explains why a named constant, not
// an inline literal: a policy revision ("/2") re-keys every mapping in this
// one place). ─────────────────────────────────────────────────────────────

// association: the row-block fold every normalization kernel (native CPU's
// RowBlockFold.h, native CUDA's device_primitives.cuh blockReduce*) performs
// -- one pass, the block/lane/group association ReduceBlock.h's
// resolveReduceBlock resolves for the row's own ReduceBlockSpec, storage-
// rounded once at the end exactly as REDUCE/1's kReduceSequentialFoldPolicy
// states for a plain reduction.
inline constexpr const char* kNormRowBlockFoldPolicy = "native_row_block_fold_storage_round_each_step/1";

// softmax_policy: softmax's own numerical policy (RowSoftmaxTemplates.h's
// rowSoftmax* family, SoftmaxNumerics.h's boundedRow) -- the max over every
// element but NaN, each weight OnlineSoftmaxTemplates.h's softmaxWeightRule
// (0 for -inf and for a shift below sd_exp's -88 domain edge, 1 at the max,
// sd_exp of the shift otherwise; a NaN element makes its row NaN), and a 1e-6
// sum floor. A vendor softmax entry computes a conventional softmax, which
// agrees with this policy on every row whose elements are finite and whose
// shifts from the row max stay inside sd_exp's domain; on any other row the
// difference is the vendor's accuracy, a parity-test tolerance, never a decline.
inline constexpr const char* kRowSoftmaxBoundedPolicy =
    "nonnan_max_masked_and_underflow_zero_nan_row_sd_exp_sum_floor_1e-6/2";
// log_softmax's own policy: every element folds into the max (a row of all
// -inf takes 0, logSoftmaxMax), the weights and sum are softmax's, then
// lp = (x - m) - log(sum floored at 1e-6), 0 - log(sum) at the max --
// RowSoftmaxTemplates.h's logSoftmax* family.
inline constexpr const char* kLogSoftmaxBoundedPolicy =
    "every_element_max_masked_and_underflow_zero_subtract_log_sum_floor_1e-6/2";
// exp_function: the one transcendental softmax_policy's weights feed. Every
// shift it is applied to lies in [-88, 0], inside sd_exp's clamp, so the clamp
// never acts there.
inline constexpr const char* kNormExpClampedPolicy = "sd_exp_clamped_pm88/1";

// epsilon_placement: where native adds epsilon. LAYER_NORM*/RMS_NORM*/
// SKIP_RMS_NORM add it inside the sqrt, to the row's own computed mean square
// (LayerNormTemplates.h's layerNormInvStd / layerNormStoredStdev). BATCHNORM*
// adds it to the SUPPLIED variance operand instead (no row reduction computes
// one at inference) -- mkldnn/batchnorm.cpp's own `*variance + epsilon`.
inline constexpr const char* kNormEpsilonInsideSqrtPolicy = "added_to_mean_square_inside_sqrt/1";
inline constexpr const char* kNormEpsilonAddedToSuppliedVariancePolicy = "added_to_supplied_variance/1";
// L2_NORMALIZE's own epsilon placement (ADR-0159 Section 5 G17,
// NormRegionKind::L2_NORMALIZE doc above): epsilon adds inside the sqrt to
// the plain sum of squares -- l2_normalize.cpp's own
// `x / sqrt(sum(x^2) + epsilon)` -- never to a MEAN square the way
// kNormEpsilonInsideSqrtPolicy's LAYER_NORM*/RMS_NORM*/SKIP_RMS_NORM form
// does (no divide-by-count step at all).
inline constexpr const char* kNormEpsilonInsideSqrtNoMeanPolicy = "added_to_sum_of_squares_inside_sqrt/1";
// LOCAL_RESPONSE's own windowed-sum-of-squares policy (ADR-0159 Section 5
// G17, NormRegionKind::LOCAL_RESPONSE doc above): lrn.cpp/lrn_bp.cpp's own
// y = x * (bias + alpha * S)^-beta, S the centred window
// [i - depthBefore, i + depthAfter] sum of squares along the last axis,
// storage-rounded once at the end exactly as REDUCE/1's own
// kReduceSequentialFoldPolicy states for a plain reduction.
inline constexpr const char* kLrnWindowedSumOfSquaresPolicy =
    "centred_window_sum_of_squares_bias_alpha_pow_neg_beta_storage_round/1";
// variance_form: a variance-bearing kind's variance is the two-pass centered
// sum (LayerNormTemplates.h's own doc: "two-pass: the deviations are squared
// after the mean is known, since the one-pass E[x^2] - E[x]^2 cancels every
// significant bit when |mean| dominates the spread") -- constraint only: no
// vendor primitive this file maps computes variance any other way, so no
// projection ever needs to decode this back.
inline constexpr const char* kNormVarianceTwoPassCenteredPolicy = "two_pass_centered/1";
// LAYER_NORM_BP's variance instead: SummaryStatsData's online Welford (n, mean,
// M2) folded in DOUBLE and stored to the storage type (generic/nn/layer_norm.cpp's
// varianceAlongDimension; NormContract.cpp's layerNormBpProgram MOMENTS pass).
inline constexpr const char* kNormVarianceOnlineMomentsPolicy = "online_moments_f64/1";
// value_form: LAYER_NORM_STORED/LAYER_NORM_BP round the quotient, stdev and
// variance each to storage at every step (LayerNormTemplates.h's
// layerNormStoredStdev/layerNormStoredQuotient); LAYER_NORM_FUSED/
// FUSED_LAYER_NORM_BP keep the whole 1/sqrt(v/n+eps) chain in the accumulator
// type and round only the final output (layerNormInvStd).
inline constexpr const char* kNormValueFormStoredPolicy = "stored_round_each_step/1";
inline constexpr const char* kNormValueFormFusedPolicy = "fused_one_rounding/1";
// std_inverse_order: 1/sqrt(v/n+eps) -- the sqrt rounds once, the reciprocal
// of that rounded root is never a separate vendor-fused rsqrt approximation
// unless the mapping itself says so (normRowMapping's approxRsqrt).
inline constexpr const char* kNormStdInverseReciprocalThenSqrtPolicy = "reciprocal_then_sqrt/1";
// statistics: BATCHNORM/BATCHNORM_BP's own inference-time convention -- mean
// and variance are SUPPLIED operands, never computed by a row reduction
// (NormArgConvention::SUPPLIED_MOMENTS).
inline constexpr const char* kNormSuppliedMomentsInferencePolicy = "supplied_moments_inference/1";

// norm_kind (ADR-0158): append-only. Derived ONLY from row->normExpansion
// (the seven closed expansions, 1:1 -- NormExpansion::LAYER_NORM is the
// STORED form, FUSED_LAYER_NORM the FUSED form, KernelSpec.h's own enum), or
// for an authored row (row->normAuthored.build != nullptr) by comparing that
// function pointer against NormContract.h's four named public builders
// (softmaxBpProgram:301, rmsNormBpProgram:307, logSoftmaxBpProgram:318,
// batchnormBpProgram:330) plus normAuthored.suppliedMoments/
// storesParamGradients for forward batchnorm, whose own NormProgram builder
// is an inline lambda (KernelSpecOpTable.cpp's "batchnorm" row) and so has no
// address to compare: the ONLY authored row with suppliedMoments == true and
// storesParamGradients == false is forward batchnorm, every _BP authored row
// sets one or the other.
// LOCAL_RESPONSE / L2_NORMALIZE (ADR-0159 Section 5 G17/G18): appended after
// the 13 expansion/authored kinds above. L2_NORMALIZE is fully wired
// (NormExpansion::L2_NORMALIZE, classifyNormRegionKind, projectNormRegion,
// normRegionMapping, KernelSpecPilots.cpp's "l2_normalize" row).
//
// LOCAL_RESPONSE (lrn's cross-channel windowed response, renamed from the
// placeholder `LRN` member to match the central-core mandate's exact
// wording) is CLOSED (ADR-0159 central-core lead): a sliding
// window over the channel axis, NOT a row-wide fold.
//   - NormContract.h's NormArguments::LRN_WINDOW convention is already fully
//     decoded (lrnDepthBefore/lrnDepthAfter/lrnBias/lrnAlpha/lrnBeta) for the
//     eager path, and reused unchanged for the central decode
//     (NormContract.cpp's NormExpansion::LRN case; no second struct -- the
//     already-unconditional NormContract::args field IS the "sibling
//     struct" ADR-0159 asked for). The window is [i - lrnDepthBefore,
//     i + lrnDepthAfter] along the LAST axis, clamped at the channel-axis
//     edges, y = x * (lrnBias + lrnAlpha * S)^-lrnBeta where S is the
//     WINDOWED (not row-wide) sum of squares (lrn.cpp / lrn_bp.cpp's own
//     bias/alpha/beta).
//   - This is structurally NOT a plain NormProgram::ReducePass: ReducePass +
//     NormStageTemplates.h's normFoldCoordinates model a full-axis collapse
//     (every element of the normalized axes folds into one scalar per row),
//     so `normProgramOf` states the window as its own primitive for this
//     expansion: a WINDOWED program (NormProgram::windowed, lrnProgram() in
//     NormContract.cpp), every position folding its own clipped window in
//     ascending order, which the streamed lanes run as window stages
//     (normStagesOf, NormStageTemplates.h's emitNormWindowStage). The vendor
//     region projection below does not read that program: `projectNormRegion`
//     branches to the
//     dedicated `projectLocalResponseRegion` (NormRegion.cpp) BEFORE its
//     kind-independent tail (hasVariancePass / isBatchnormFamily bucketing,
//     and resolveReduceBlock(d.row->reduceBlock, contract.count)'s
//     unconditional use of the FULL axis extent) -- that tail never runs
//     for this kind. `projectLocalResponseRegion` projects its own geometry
//     directly from `contract.args` (lrn_window = {depthBefore, depthAfter},
//     lrn_params = {bias, alpha, beta} in native's own un-multiplied
//     convention, plus a centrally pre-computed `lrn_alpha_times_window` =
//     alpha * (depthBefore + depthAfter + 1) for cuDNN's/MIOpen's own
//     alpha-divided-by-N convention -- normalized once here so neither
//     vendor primitive re-derives or risks the conversion direction).
//
// LOCAL_RESPONSE_BP (lrn_bp: x, gradO -> gradI; ADR-0159) is
// LOCAL_RESPONSE's backward: NormExpansion::LRN_BP, the same LRN_WINDOW
// decode, gradO as the contract's one elementwise parameter. It takes the
// same early projectLocalResponseRegion branch and emits the same attribute
// set, with gradO bound as the second input (lrnBackwardRegionMapping).
enum class NormRegionKind : uint8_t {
  SOFTMAX = 0,
  LOG_SOFTMAX,
  LAYER_NORM_STORED,
  LAYER_NORM_FUSED,
  RMS_NORM,
  SKIP_RMS_NORM,
  BATCHNORM,
  SOFTMAX_BP,
  LOG_SOFTMAX_BP,
  LAYER_NORM_BP,
  FUSED_LAYER_NORM_BP,
  RMS_NORM_BP,
  BATCHNORM_BP,
  LOCAL_RESPONSE,
  L2_NORMALIZE,
  LOCAL_RESPONSE_BP,
  // adjust_contrast / adjust_contrast_v2 (NormExpansion::ADJUST_CONTRAST(_V2)):
  // a mean-fold row like LAYER_NORM/RMS_NORM, but with no variance pass at
  // all (hasVariancePass excludes both alongside the softmax family) and no
  // vendor NORM/1 entry anywhere (every vendor capability() probe declines
  // it, so it always runs through the generic NormProgram ExprGraph epilogue).
  ADJUST_CONTRAST,
  ADJUST_CONTRAST_V2,
};

// "" and *kind filled when `row` resolves to exactly one of the above (never
// guessed); otherwise a reason and *kind left unchanged. Never throws (never
// calls normParameterAxes or any other THROW_EXCEPTION decoder).
std::string classifyNormRegionKind(const KernelSpec& row, NormRegionKind* kind);

// True when parameter `k` of `contract` has a central coordinate map
// (NormStageTemplates.h's normParameterAxes would not throw for it): a rank-1
// parameter along one axis (param.axis >= 0, shape.size() <= 1), or an
// elementwise parameter shaped like the input (shape.size() ==
// inputShape.size(), or empty + param.elementwise()). Declining a row whose
// parameter fails this is what keeps NORM/1's projection from ever reaching
// normParameterAxes's own throw.
bool normParameterHasCentralCoordinateMap(const NormContract& contract, size_t k);

// Projects `d` (a RowProgramKind::NORM dispatch, d.norm / d.normProgram
// already resolved by dispatchSlot/dispatchEager) into `result` as NORM/1:
// semantic, member-local inputs (data operand, then every parameter d.norm
// actually reads -- log_softmax_bp's dead second parameter, NormContract.h
// 309-318, is never one of them) and outputs (output 0, then every output
// NormProgram::paramOutputs resolves, including a constant-zero one), and
// every region-specific attribute: norm_kind, accumulator, epsilon_placement,
// variance_form, prologue, hidden_output, statistics, constant_outputs,
// axes, row, params, param_storage, epsilon, value_form, association,
// row_block, softmax_policy, exp_function, std_inverse_order. The shared
// compute_type/storage_type/input_*/
// output_* attributes every dispatchProgramMetadata case gets are appended by
// dispatchProgramMetadata's own common tail AFTER this call returns (the
// same contract ElementwiseBinaryRegion.h documents for its own projection);
// this function never duplicates them.
//
// Returns true and leaves `result` complete on success. Returns false and
// sets `result.reason` on every decline: no program (d.normProgram.error
// non-empty), a contract error (d.norm.reason non-empty), an empty input
// (zero elements), a norm_kind this row does not resolve to
// (classifyNormRegionKind), a parameter with no central coordinate map
// (normParameterHasCentralCoordinateMap), a SOFTMAX/LOG_SOFTMAX/SOFTMAX_BP/
// LOG_SOFTMAX_BP row whose axes.size() != 1, a row whose paramOutputTypes
// disagree in count with NormProgram::paramOutputs, or a malformed
// ReduceBlockSpec (ReduceBlock.h's reduceBlockDefect, checked before
// resolveReduceBlock so this never throws either).
bool projectNormRegion(const RowDispatch& d, DispatchProgramMetadata& result);

// One vendor NORM/1 entry: `kind` with `params` parameters and `outputs`
// results. resolveProgramRegionMapping binds every central operand/result
// exactly once and requires every region attribute to be consumed, so the
// entry binds all of them in central order (data, then parameters; output 0,
// skip_rms_norm's hidden output, then parameter outputs) and consumes exactly
// the attribute set projectNormRegion + dispatchProgramMetadata's common tail
// emit for that shape. A vendor taking several parameter counts (batchnorm
// with and without gamma/beta) declares one entry per count.
//
// Pinned: norm_kind, compute/storage type, the data operand's and output 0's
// storage, softmax_policy (forward softmax kinds), value_form (layer norm
// kinds). Every other attribute passes through for the executor; parameter
// storage is the executor's own operand rule (B4, ADR-0159).
//
// approximateTranscendental is set for the exp-bearing kinds (SOFTMAX,
// LOG_SOFTMAX, LOG_SOFTMAX_BP -- every vendor exp is a few ulp from native's
// libm) and when the vendor declares `approximate` (a fused hardware rsqrt).
// A BATCHNORM_BP entry is for a vendor primitive that returns the complete input gradient: the
// region never states a second term for native code to add after the vendor call.
ProgramApiMapping normRegionMapping(const char* api, const char* entry, int revision, NormRegionKind kind,
                                    DataType storage, DataType accumulator, int params, int outputs,
                                    bool approximate = false);

// One vendor LOCAL_RESPONSE (LRN) NORM/1 entry: single input, single output,
// no parameters. projectLocalResponseRegion branches BEFORE projectNormRegion's
// kind-independent tail (no full-channel resolveReduceBlock, no variance pass,
// no softmax/layer-norm policy attributes), so it emits exactly {norm_kind,
// accumulator, axes, lrn_window, lrn_params, lrn_alpha_times_window} -- a
// strictly smaller, LRN-specific attribute set than normRegionMapping's
// general shape. This mirrors normRegionMapping's structure but passes
// through only that set; reusing normRegionMapping directly would list
// attributes (row, prologue, hidden_output, params, param_storage, epsilon,
// association, row_block, variance_form, ...) LOCAL_RESPONSE never projects.
//
// Pinned: norm_kind=LOCAL_RESPONSE, compute/storage type, input 0's and
// output 0's storage. `accumulator` is the window-sum accumulator type (the
// standard input-type promotion rule; LRN has no separate reduce-block
// accumulator the way variance-bearing kinds do).
ProgramApiMapping lrnRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                   DataType accumulator);

// The LOCAL_RESPONSE_BP (lrn_bp) entry: lrnRegionMapping's shape with
// norm_kind=LOCAL_RESPONSE_BP pinned and two operands bound in central order
// (x, then gradO) to one result (gradI). gradO's storage is pinned to
// `storage` like x's; the vendor recomputes the forward response itself.
ProgramApiMapping lrnBackwardRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                           DataType accumulator);

// A resolved NORM/1 call's attributes, decoded once for every
// translating/delegating lane, mirroring decodeElementwiseBinaryRegion /
// decodeWindowRegion. `reason` is non-empty when the call is not a complete
// region (a lane throws it as a defect: resolution already matched the
// mapping).
struct NormRegion {
  std::string reason;
  NormRegionKind kind = NormRegionKind::SOFTMAX;
  DataType accumulator = DataType::UNKNOWN;
  // The REDUCED (normalized) axes for every kind. For the batchnorm family
  // (SUPPLIED_MOMENTS) that is native's excludedAxes -- the complement of the
  // feature axes the op's iArgs name (NormContract.cpp) -- NOT the channel axis.
  std::vector<LongType> axes;
  // Batchnorm family only (empty otherwise): the KEPT feature axes the supplied
  // moments run along, ascending -- {1} for NCHW, {rank-1} for NHWC, every
  // non-batch axis for a per-activation layout. decodeNormRegion derives it
  // once from `axes` and the data operand's rank; every vendor batchnorm
  // (oneDNN, cuDNN, MIOpen, ACL) reads its channel axis from here, never from
  // `axes`.
  std::vector<LongType> featureAxes;
  LongType rows = 0, length = 0;
  double epsilon = 0.0;
  bool hasPrologue = false;
  int hiddenOutput = -1;
  // Member-local output ordinals DelegationCompletion.h's constant-fill
  // completion zeroes without the vendor call having written them
  // (batchnorm_bp's dLdMean/dLdVariance).
  std::vector<int> constantOutputs;
  bool suppliedMomentsStatistics = false;
  ReduceBlock block;
  // LOCAL_RESPONSE (LRN) only: projectLocalResponseRegion's own geometry,
  // decoded in place of the general row/variance/policy fields above (which
  // LOCAL_RESPONSE never projects, having branched before projectNormRegion's
  // kind-independent tail). depthBefore/depthAfter mirror
  // NormArguments::lrnDepthBefore/lrnDepthAfter; bias/alpha/beta are native's
  // own f_i = bias + alpha * S_i coefficients; alphaTimesWindow is
  // alpha * (depthBefore + depthAfter + 1) -- the already-central
  // cuDNN/MIOpen divide-by-window-width normalization (ADR-0159).
  LongType lrnDepthBefore = 0, lrnDepthAfter = 0;
  double lrnBias = 0.0, lrnAlpha = 0.0, lrnBeta = 0.0, lrnAlphaTimesWindow = 0.0;
  bool ok() const { return reason.empty(); }
};
NormRegion decodeNormRegion(const ResolvedProgramCall& call);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_NORMREGION_H
