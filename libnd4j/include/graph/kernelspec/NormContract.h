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

#ifndef LIBND4J_KERNELSPEC_NORMCONTRACT_H
#define LIBND4J_KERNELSPEC_NORMCONTRACT_H

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/NormArgConvention.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <string>
#include <vector>

// A normalization is the REDUCE token plus an epilogue (ADR-0141 §3), decoded
// once for every lane:
//  - NormContract: what a normalization slot normalizes (its data operand, the
//    normalized axes, the parameter operands and epsilon), decoded from the
//    op's inputs and args the way the native op reads them;
//  - NormProgram: the value it computes, as an optional elementwise prologue
//    that forms the normalized element, REDUCE passes over the normalized axes
//    (ReducePass, kept as size-1 axes) and then an elementwise epilogue over
//    every input element; a backward row adds parameter gradients, each a
//    term over the same inputs REDUCEd over its parameter's broadcast axes.
// A graph lane emits each pass to its reduction primitive and the prologue,
// maps, finalizes and epilogue through its KernelExpr statements. A non-empty
// reason or error puts the slot outside the token, and it runs natively.

namespace sd {
namespace kernelspec {

// NormParam::axis of an operand with the input's shape (skip_rms_norm's skip).
constexpr int kNormElementwiseParam = -1;
// NormParam::axis of an operand that broadcasts to every element regardless
// of the input's rank or shape (adjust_contrast / adjust_contrast_v2's
// factor, when wired as an input rather than read from a T argument): a true
// scalar, unlike kNormElementwiseParam's full-input-shape operand or a
// named-axis rank-1 vector.
constexpr int kNormScalarParam = -2;
// NormParam::axis of an operand read once per ROW of the normalization, at the row's logical
// C-order linear index in the operand's own shape (NormParam::shape): distillation_kl_loss's
// labels, whose native read is `labels->e<LongType>(row)`.
constexpr int kNormRowParam = -3;
// NormParam::axis of an operand read at the input element's own logical C-order linear index in the
// operand's own shape (NormParam::shape): an operand of the input's LENGTH but another shape
// (distillation_kl_loss's teacher logits, which native reads as `e<Y>(row * classes + class)`).
constexpr int kNormFlatParam = -4;

// NormArgConvention now lives in NormArgConvention.h (KernelSpec::
// normArgConvention names it on a row without KernelSpec.h pulling in this
// contract header); included transitively via KernelSpec.h above and
// directly here for clarity.

// The decoded arguments of a normalization-family op, in the op's own
// semantics: the one place any lane or vendor helper (oneDNN, cuDNN, MIOpen,
// ACL, Accelerate) reads axes, flags, epsilon and window parameters from,
// instead of re-reading iArgs/tArgs/bArgs. A non-empty reason means the
// arguments do not form a call the op accepts.
struct NormArguments {
  std::string reason;
  NormArgConvention convention = NormArgConvention::NONE;
  // SOFTMAX_AXIS: the one axis; LAYER_NORM_AXES / STANDARDIZE_AXES: the
  // normalized axes; SUPPLIED_MOMENTS: the feature axes; L2_NORMALIZE: the
  // last axis. Ascending, distinct, each in [0, rank).
  std::vector<int> axes;
  // LAYER_NORM_AXES: bArg 0 and the axis gain and bias lie along.
  bool channelsFirst = true;
  int channelAxis = -1;
  // SUPPLIED_MOMENTS: whether gamma (applyScale) and beta (applyOffset) are
  // wired after mean and variance (inputs 3 and 3 + applyScale), and for
  // batchnorm_bp whether their gradients are outputs 3 and 3 + applyScale.
  bool applyScale = false, applyOffset = false;
  // The epsilon where the convention has one (SUPPLIED_MOMENTS,
  // LAYER_NORM_AXES, L2_NORMALIZE).
  bool hasEpsilon = false;
  double epsilon = 0.0;
  // LRN_WINDOW: the window [i - lrnDepthBefore, i + lrnDepthAfter] along the
  // last axis and y = x * (lrnBias + lrnAlpha * S)^-lrnBeta.
  LongType lrnDepthBefore = 0, lrnDepthAfter = 0;
  double lrnBias = 0.0, lrnAlpha = 0.0, lrnBeta = 0.0;
  bool supported() const { return reason.empty(); }
  // A vendor LRN primitive's one centred window, 2 * depth + 1.
  bool lrnSymmetric() const { return lrnDepthBefore == lrnDepthAfter; }
};

// The one decode of `convention` over an input of rank `rank`: `opName` only
// names the op in reasons; `axisOperand` holds the values of STANDARDIZE_AXES'
// axes operand when it is wired (null otherwise).
NormArguments describeNormArguments(NormArgConvention convention, const std::string& opName, int rank,
                                    const LongType* iArgs, int numIArgs, const double* tArgs, int numTArgs,
                                    const bool* bArgs, int numBArgs,
                                    const std::vector<LongType>* axisOperand = nullptr);

// A parameter operand: a rank-1 vector (gain, bias, gamma) along one input
// axis, or an operand of the input's shape (axis kNormElementwiseParam).
struct NormParam {
  // Dispatch-local source of the parameter operand: input i is source i, output k is source numInputs + k.
  int src = 0;
  int axis = 0;
  DataType type = DataType::UNKNOWN;
  // The operand converts to the output's type before the program reads it:
  // its op declares it a VALUE input (OpDescriptor::setValueInputs), and
  // DeclarableOp::execute converts every such input stored in another type
  // before a helper or the op's body runs (ADR-0131). `type` stays the stored
  // type, the one every READ loads; KernelExprMapInput::viaOutput states the
  // same thing for a MAP row's input.
  bool viaOutput = false;
  // Resolved broadcast extents for supplied-statistics parameters; empty
  // for the existing single-axis/elementwise convention.
  std::vector<LongType> shape;
  bool elementwise() const { return axis == kNormElementwiseParam; }
};

struct NormContract {
  std::string reason;
  const KernelSpec* row = nullptr;
  // Dispatch-local source of the data operand (its input index) and of the op's output 0 (numInputs).
  int dataSrc = 0, outSlot = 0;
  // The output source holding the prologue's value rounded to the input type
  // (skip_rms_norm's pre-norm hidden row), -1 when the op stores none.
  int hiddenSlot = -1;
  // The output sources, types and shapes of the parameter gradients
  // (NormProgram::paramOutputs, in its order): outputs 1, 2, ... of the op,
  // each of its parameter's shape in any floating type.
  std::vector<int> paramOutSlots;
  std::vector<DataType> paramOutputTypes;
  std::vector<std::vector<LongType>> paramOutputShapes;
  std::vector<LongType> inputShape;
  // Output 0's shape when it is not the input's: a row-statistics loss's scalar
  // (NormProgram::rowFolds); empty for every other row, whose output is the input's shape.
  std::vector<LongType> outputShape;
  // Normalized axes, ascending and distinct.
  std::vector<int> axes;
  // Elements reduced into each normalized slice.
  LongType count = 0;
  // The epilogue's parameter operands, in the op's input order.
  std::vector<NormParam> params;
  // inputType is the data operand's stored type. The output has the input's
  // shape, and its type unless the op converts the data operand first
  // (inputViaOutput, NormParam::viaOutput's rule for the data operand): the
  // program then reads it in the output's type.
  DataType inputType = DataType::UNKNOWN, outputType = DataType::UNKNOWN;
  bool inputViaOutput = false;
  // The type the program reads the data operand and parameter k in.
  DataType dataType() const { return inputViaOutput ? outputType : inputType; }
  DataType paramType(size_t k) const { return params[k].viaOutput ? outputType : params[k].type; }
  // True when the op converts an operand to the output's type before the
  // program reads it.
  bool convertsOperand() const {
    if (inputViaOutput) return true;
    for (const NormParam& p : params)
      if (p.viaOutput) return true;
    return false;
  }
  // The type the program computes in, the native CUDA kernel's accumulator:
  // FLOAT32 for a HALF / BFLOAT16 / FLOAT32 input and DOUBLE for DOUBLE, and
  // DOUBLE for rms_norm and skip_rms_norm whenever gamma is DOUBLE
  // (promote_type3<T, G, T>).
  // Every parameter converts to it. Native CPU (helpers/cpu/rms_norm.cpp,
  // helpers/cpu/layer_norm.cpp) accumulates in this same type, by the same
  // promote_type3 / simdOps::AggregateType<T> rule, folding a row through
  // the identical ReduceBlock.h association every compiled lane and the
  // native CUDA kernel resolve -- not a wider type of its own.
  DataType accumulatorType = DataType::UNKNOWN;
  // Values of the programs' scalar params: epsilon, where the op reads one.
  std::vector<double> scalars;
  // The op's decoded arguments (describeNormArguments) for the rows whose
  // decode is a NormArgConvention: softmax / log_softmax (SOFTMAX_AXIS),
  // layer_norm / layer_norm_bp (LAYER_NORM_AXES), batchnorm
  // (SUPPLIED_MOMENTS). Convention NONE for every other row.
  NormArguments args;
  bool supported() const { return reason.empty(); }
  // The window geometry of a windowed normalization (NormArgConvention::LRN_WINDOW:
  // lrn, lrn_bp; the program predicate is NormProgram::windowed): every position i
  // of the one normalized axis folds its OWN window of that axis, [i - windowBefore(),
  // i + windowAfter()] clipped to [0, count), in ascending order from the first
  // position the clipped window holds, instead of one fold per slice.
  // `count` stays the axis' extent.
  LongType windowBefore() const { return args.lrnDepthBefore; }
  LongType windowAfter() const { return args.lrnDepthAfter; }
  // The taps of one unclipped window: the positions one output position's fold
  // visits, the ones outside [0, count) taking the fold's identity.
  LongType windowTaps() const { return args.lrnDepthBefore + args.lrnDepthAfter + 1; }
  // The rounds a position's fold loops: a clipped window holds at most `count`
  // positions, so a window wider than the axis visits `count` taps, not its own.
  LongType windowRounds() const {
    const LongType taps = windowTaps();
    return taps < count ? taps : (count > 0 ? count : 1);
  }
};

// The prologue, passes and epilogue of a normalization row.
//   prologue: the element the passes and epilogue read, INPUT(0) = the data
//             operand's element, INPUT(1 + k) = parameter k; empty when the
//             element is the data operand's
//   passes:   ReducePass conventions (ReduceContract.h) over the normalized
//             axes and S = streams streams: INPUT(0) = element, INPUT(s) =
//             parameter s - 1 for 0 < s < S, INPUT(S + q) = r_q
//   epilogue: INPUT(0) = element, INPUT(1 + q) = r_q for every pass q,
//             INPUT(1 + P + k) = parameter k, P the number of passes
//   paramOutputs: a parameter gradient, its term read with the epilogue's
//             inputs at every element and summed over the input axes its
//             parameter broadcasts along (every slice), stored in the
//             parameter's shape
struct NormParamOutput {
  int like = 0;  // the parameter whose shape the gradient takes
  ExprGraph term;
  // The gradient is the term itself at every element, stored as the program computes it
  // (distillation_kl_loss_grad's teacher gradient: native stores `p(offset + c, value)`, no fold), not the
  // one-term SUM `start + term` every other gradient that sums one position takes (oneTermSumGraph: layer_norm's
  // `0 + (0 + term)`, which turns a -0 term into +0). Only a gradient that sums one position can be direct
  // (normParamWrittenByRowStage), so it is always written by the row stage.
  bool direct = false;
  // The term reads only the row's passes and per-row parameters, never the element, so it is the
  // same at every position its parameter broadcasts along: the passes already folded those
  // positions (batchnorm_bp's dLdG = vSum * stdInv and dLdB = gSum, native batchnorm.cpp sums once
  // per channel). The parameter stage reads it once (normParamOutputSumCount == 1) instead of
  // summing it normParamSumCount times.
  bool perSlice = false;
};

struct NormProgram {
  std::string error;
  ExprGraph prologue;
  std::vector<ReducePass> passes;
  ExprGraph epilogue;
  std::vector<NormParamOutput> paramOutputs;
  // The streams every pass folds: the element, then the first streams - 1
  // parameters at the same position (rms_norm_bp folds x * x and x * gradOut
  // over one row). 1 for every forward expansion.
  int streams = 1;
  // A WINDOWED program (lrn, lrn_bp; NormContract::windowed): each pass folds,
  // at every position i of the one normalized axis, a window of that axis
  // around i instead of the whole slice, and the epilogue reads the pass values
  // of its own position (INPUT(1 + q) as everywhere). The ONE central primitive
  // a sliding window needs: the lanes that stream a fold (CHUNK / LOOP / BELOW /
  // SELECT) fold the clipped window in ascending order, the taps the axis does
  // not hold taking the SUM identity, so a windowed pass is bit-exact the native
  // serial window sum (helpers/cpu/lrn.cpp, helpers/cuda/lrn.cu).
  //   - every pass but `stagedPass` folds the element's map over the OWN window
  //     [i - before, i + after] (the one-stream convention above);
  //   - `stagedPass` (-1: none) folds the STAGED TERM over the MIRRORED window
  //     [i - after, i + before]: an earlier stage computed stagedTerm at every
  //     position and kept it, rounded to the accumulator type, for this pass to
  //     read. Its map reads INPUT(0) = that term. stagedTerm's inputs are the
  //     element (INPUT(0)), the passes before stagedPass (INPUT(1 + q)) and the
  //     parameters (INPUT(1 + stagedPass + k)).
  bool windowed = false;
  ExprGraph stagedTerm;
  int stagedPass = -1;
  // A ROW-STATISTICS LOSS program (distillation_kl_loss; NormContract::distillationLoss(); its gradient,
  // distillationGradient(), is the ordinary epilogue form with a positionInput below): the passes
  // are one row's statistics and the program writes no element, so it has no epilogue. A row
  // keeps `rowStats()` statistics in the stage scratch -- its passes in order, then the gathered
  // term when there is one -- and the result of the program is the ROWS FOLD: statistic
  // `rowFolds[k]` of every row summed across the rows in nativeNormRowsOrder, then
  // `rowsEpilogue` over INPUT(k) = the k-th sum and the contract's scalar parameters, stored as
  // the one output element.
  std::vector<int> rowFolds;
  ExprGraph rowsEpilogue;
  // A GATHERED ROW TERM: after the row's passes the stage reads parameter `gatherParam` (an
  // operand read once per row, kNormRowParam) as a value in the accumulator type and
  // `gatherIndex` (INPUT(0) = that value) names the one position of the normalized axis to read the
  // data operand at (a value in the accumulator type holding an integral position, in range);
  // `gatherTerm` (INPUT(0) = the parameter's value, INPUT(1) = the data operand's element at that
  // position, INPUT(2 + q) = pass q) is the row's term, the statistic after the last pass.
  int gatherParam = -1;
  ExprGraph gatherIndex;
  ExprGraph gatherTerm;
  // A POSITION INPUT: the epilogue and every parameter gradient's term read ONE more input after the
  // parameters (INPUT(1 + passes + numParams)): the element's coordinate along the one normalized axis, as
  // a value in the accumulator type (an exact integer, which the contract holds within the accumulator's
  // mantissa). The gradient of a row-statistics normalization names its hard-label target by it
  // (distillation_kl_loss_grad: class == label). The stage reads it from the position it is writing, through the
  // lane's scalar index/value bridge (LaneIndexBridge), so a lane without one declines the program.
  bool positionInput = false;
  bool ok() const { return error.empty(); }
  bool hasPrologue() const { return !prologue.empty(); }
  bool hasStagedTerm() const { return stagedPass >= 0; }
  bool hasRowFolds() const { return !rowFolds.empty(); }
  bool hasGather() const { return gatherParam >= 0; }
  // The statistics a row keeps: every pass, then the gathered term.
  size_t rowStats() const { return passes.size() + (hasGather() ? 1u : 0u); }
};

// An output after output 0, as resolved: skip_rms_norm's hidden residual, or
// a parameter gradient.
struct NormExtraOutput {
  DataType type = DataType::UNKNOWN;
  std::vector<LongType> shape;
};

// Parameter k as it aligns with the input: a rank-1 parameter is its extent
// at its axis and 1 on every other, an elementwise one the input's shape.
std::vector<LongType> normParamAligned(const NormContract& contract, int k);

// normParamAligned(contract, k) when parameter k's stored shape, right-aligned
// against the input as a numpy broadcast reads it, lands elsewhere (a rank-1
// parameter on a non-trailing axis: batchnorm's channel, NCHW layer_norm);
// empty when the stored shape already broadcasts onto its axis. A lane that
// presents parameter operands whole RESHAPEs them to this before broadcasting.
std::vector<LongType> normParamRealignment(const NormContract& contract, int k);

// The input axes parameter k broadcasts along, which its gradient sums over.
std::vector<int> normParamSumAxes(const NormContract& contract, int k);

// The elements one parameter-gradient element sums: the input's, divided by
// the parameter's.
LongType normParamSumCount(const NormContract& contract, int k);
// The positions the parameter stage folds for one gradient: normParamSumCount of the parameter it
// takes the shape of, or 1 for a NormParamOutput::perSlice term (read once per parameter element).
LongType normParamOutputSumCount(const NormContract& contract, const NormParamOutput& output);

// The fewest and most parameter operands an expansion's op takes (layer_norm:
// a gain and an optional bias; rms_norm: an optional gamma; skip_rms_norm: the
// skip, gamma and an optional bias; softmax: none).
int normExpansionMinParams(NormExpansion e);
int normExpansionMaxParams(NormExpansion e);

// The contract of the normalization op `slot` describes, identified by its
// op-table row. Sources are dispatch-local: input i is source i, output k is
// source slot.inputs.size() + k.
NormContract describeNormContract(const SlotDescriptor& slot);

// The slot-free core of describeNormContract: axis/parameter/epsilon decoding
// and the accumulator type and count, given the data operand's resolved type
// and shape, each parameter operand's already-resolved type and shape
// (UNKNOWN type / empty shape for one that did not resolve -- param() rejects
// it on demand, per case), the op's own iArgs/tArgs/bArgs and the output's
// (and optional hidden output's) resolved type/shape. describeNormContract
// reads those values from the slot's descriptor and calls this for everything
// after; a lane that already holds the identical resolved values (a Vulkan MLIR
// pass reading its own stamped attributes, the way planKernelExprMap's callers
// do) builds the identical contract through this function alone. NormParam::src
// is left at its default (0) in every pushed param -- source bookkeeping
// meaningless without a slot; a caller with operand sources overlays it
// afterward, the way describeNormContract does.
NormContract describeNormContractCore(const KernelSpec* row, DataType inputType,
                                      const std::vector<LongType>& inputShape, int numParams,
                                      const DataType* paramTypes, const std::vector<LongType>* paramShapes,
                                      const LongType* iArgs, int numIArgs, const double* tArgs, int numTArgs,
                                      const bool* bArgs, int numBArgs, DataType outputType,
                                      const std::vector<LongType>& outputShape, bool hasHidden,
                                      DataType hiddenType, const std::vector<LongType>& hiddenShape);

// The same with every output after output 0 resolved, in the op's order: the
// hidden output of skip_rms_norm, or a _BP expansion's parameter gradients.
NormContract describeNormContractCore(const KernelSpec* row, DataType inputType,
                                      const std::vector<LongType>& inputShape, int numParams,
                                      const DataType* paramTypes, const std::vector<LongType>* paramShapes,
                                      const LongType* iArgs, int numIArgs, const double* tArgs, int numTArgs,
                                      const bool* bArgs, int numBArgs, DataType outputType,
                                      const std::vector<LongType>& outputShape,
                                      const std::vector<NormExtraOutput>& extraOutputs);

// The program of a normalization row with numParams parameter operands wired.
// An error when the row has no expansion or the count is not one its op takes.
NormProgram normProgramOf(const KernelSpec& row, int numParams);

// softmax_bp's row-authored NormProgram (KernelSpec::normAuthored.build):
// native (softmax.cpp's CONFIGURABLE_OP_IMPL(softmax_bp))
// folds gradI := s (softmaxedOut); temp := s * gradO; r0 := sum_axis(temp,
// keepdims); diff := gradO - r0; result := s * diff, each rounded to storage
// dtype. dataInput is 0 (`input`, unread, shape-only); the two parameters are
// gradO then s, so raw gradO stays loadable through the epilogue, which
// replays native's two separately rounded steps (storageRound(gradO -
// storageRound(r0)), then * s) instead of an algebraically-equal but not
// bit-exact reassociation -- raw-bit equality is NORMALIZATION's parity
// policy. See NormContract.cpp's softmaxBpProgram for the full rationale.
NormProgram softmaxBpProgram(int numParams);

// rms_norm_bp's gamma-free row-authored NormProgram
// (helpers/impl/rms_norm_backward.cpp): r = 1 / sqrt(mean(x^2) + eps) and
// dx = gradOut * r - x * (sum(gradOut * x) * r^3 / n), in FLOAT32 (DOUBLE for
// DOUBLE). Its passes fold two streams, x and gradOut (parameter 0).
NormProgram rmsNormBpProgram(int numParams);

// log_softmax_bp's row-authored NormProgram (generic/nn/logSoftmax.cpp's
// CONFIGURABLE_OP_IMPL(log_softmax_bp)): unlike softmax_bp, this op's data
// operand (dataInput 0) IS read -- it recomputes s = softmax(x) itself via
// helpers::softmax, ignoring the wired-but-dead third operand ("softmaxOut")
// the op immediately overwrites -- then stores gradI := gradO -
// storageRound(s * sum_axis(gradO)). numParams is 2 (gradO, the dead
// softmaxOut) to match the op's own 3-input wiring; only parameter 0 (gradO)
// is ever read. streams is 3 (x, gradO, and room for the dead parameter 1)
// so the SUM-of-gradO pass can address gradO positionally alongside x.
NormProgram logSoftmaxBpProgram(int numParams);

// batchnorm_bp's row-authored NormProgram (generic/nn/batchnorm.cpp's
// CUSTOM_OP_IMPL(batchnorm_bp), a single op body shared verbatim by CPU and
// CUDA through plain NDArray broadcast/reduce calls -- no helpers::* kernel,
// so there is no backend disagreement to report here). numParams is mean,
// variance, optional gamma, optional beta, then gradOut always last
// (NormAuthoredSpec::suppliedMomentsExtraParams = 1); n = numParams - 1 is
// exactly forward batchnorm's own gain/offset-dependent parameter count
// {2,3,4}. dLdMean and dLdVariance are always the constant 0 (native zeros
// them at the end -- they are scratch storage during the computation, never
// real gradients); dLdGamma/dLdBeta are present exactly when gain/offset are.
NormProgram batchnormBpProgram(int numParams);

// lrn's and lrn_bp's WINDOWED programs (NormProgram::windowed), the two the
// LRN / LRN_BP expansions resolve to (generic/nn/lrn.cpp, helpers/cpu/lrn.cpp,
// helpers/cuda/lrn.cu). Both read the scalars {bias, alpha, beta} the contract
// decodes (NormContract::scalars); lrn_bp takes gradO as its one parameter.
NormProgram lrnProgram();
NormProgram lrnBpProgram();

// distillation_kl_loss's ROW-STATISTICS program (NormExpansion::DISTILLATION_KL), over the
// scalars {temperature, alpha * temperature^2, 1 - alpha, rows} the contract decodes
// (NormContract::scalars). `numParams` is 1 (the teacher logits) or 2 (the teacher and the
// labels: the hard-label term). Its passes are DistillationKlTemplates.h's per-row statistics in
// DistillationRowStat order (the first five, then the three hard-label ones when the labels
// are wired); NormProgram::rowFolds names the KL (and CE) statistic summed across rows.
NormProgram distillationProgram(int numParams);

// distillation_kl_loss_grad's program (NormExpansion::DISTILLATION_KL_BP), over the scalars {temperature,
// alpha * temperature, 1 - alpha, 1 / rows, classes} the contract decodes (NormContract::scalars). The same
// `numParams` and the same passes as distillationProgram, then at every element: the epilogue is the student's
// gradient (DistillationKlTemplates.h's distillationStudentGradientOf) and the one parameter gradient, over the
// teacher, is the teacher's (distillationTeacherGradientOf), stored directly (NormParamOutput::direct). With the
// labels wired the epilogue's hard-label term reads the label (the second parameter, kNormRowParam) and the
// element's class (NormProgram::positionInput).
NormProgram distillationBackwardProgram(int numParams);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_NORMCONTRACT_H
