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

#include <graph/kernelspec/NormRegion.h>
#include <graph/kernelspec/BatchnormAffineTerms.h>

#include <graph/kernelspec/KernelExpr.h>

#include <array/DataTypeUtils.h>

#include <algorithm>
#include <map>

namespace sd {
namespace kernelspec {

// Attribute values below are built with RowDispatch.h's shared
// programInts / programText / programReals -- the same ones
// ElementwiseBinaryRegion.cpp uses, instead of a per-file local copy.

namespace {

// A plain pass-through projection: the resolved call's attribute `name`
// copies the central region's own attribute of the same name, unchanged.
// Mirrors ElementwiseBinaryRegion.cpp's identical loop.
void passThrough(std::vector<ProgramAttributeMap>& attributes, const char* name) {
  attributes.push_back({name, name, ProgramAttribute{}});
}

// True when `graph`'s root is the bare constant 0.0 -- batchnorm_bp's
// dLdMean/dLdVariance paramOutputs (NormContract.h:320-330's own doc: "always
// the constant 0 -- native zeros them at the end"). Mirrors
// RowDispatch.cpp's reduceGraphIsBareInput (same shape, a different leaf
// opcode): the one structural check that tells a real parameter-gradient
// term apart from scratch storage, without reading an op name.
bool isConstantZeroGraph(const ExprGraph& graph) {
  const auto& nodes = graph.nodes();
  if (graph.rootIndex() < 0 || static_cast<size_t>(graph.rootIndex()) >= nodes.size()) return false;
  const ExprNode& root = nodes[static_cast<size_t>(graph.rootIndex())];
  return root.op == ExprOp::CONST_F && root.f == 0.0;
}

bool isSoftmaxFamily(NormRegionKind kind) {
  return kind == NormRegionKind::SOFTMAX || kind == NormRegionKind::LOG_SOFTMAX ||
         kind == NormRegionKind::SOFTMAX_BP || kind == NormRegionKind::LOG_SOFTMAX_BP;
}
bool isLogForm(NormRegionKind kind) {
  return kind == NormRegionKind::LOG_SOFTMAX || kind == NormRegionKind::LOG_SOFTMAX_BP;
}
bool isBatchnormFamily(NormRegionKind kind) {
  return kind == NormRegionKind::BATCHNORM || kind == NormRegionKind::BATCHNORM_BP;
}
bool isAdjustContrastFamily(NormRegionKind kind) {
  return kind == NormRegionKind::ADJUST_CONTRAST || kind == NormRegionKind::ADJUST_CONTRAST_V2;
}
// Every non-softmax kind folds a variance / mean-square pass, except
// adjust_contrast(_v2): its one reduce pass is a plain mean (the epilogue is
// (x - mean) * factor + mean, never a divide-by-std), so it takes neither
// branch of projectNormRegion's hasVariancePass tail (variance_form /
// std_inverse_order / epsilon_placement never apply to it).
bool hasVariancePass(NormRegionKind kind) { return !isSoftmaxFamily(kind) && !isAdjustContrastFamily(kind); }
// Forward batchnorm reads its supplied mean/variance per element and folds no
// row (helpers/cpu/batchnorm.cpp, cuda/batchnorm.cu are purely elementwise), so
// its row states no reduceBlock and the region carries no row-block fold
// (`association` / `row_block`). Every other tail kind folds its full row.
bool foldsNormalizedRow(NormRegionKind kind) { return kind != NormRegionKind::BATCHNORM; }

// LOCAL_RESPONSE (lrn, ADR-0159 Section 5 G17, lead-confirmed): a sliding
// window over the channel axis, NOT a row-wide fold.
// projectNormRegion's own kind-independent tail (hasVariancePass bucketing,
// resolveReduceBlock(d.row->reduceBlock, contract.count)) assumes every
// NORM/1 row folds its FULL normalized-axis extent into one scalar per row
// -- correct for every other kind, but wrong here: an LRN output sums over
// [i - depthBefore, i + depthAfter] (clamped at the channel-axis edges), not
// over the whole channel axis, so `contract.count` (the full axis extent)
// has no role in this kind's geometry at all. This function is called
// BEFORE that tail, in place of it, for LOCAL_RESPONSE only -- it never
// touches `reduceBlockDefect`/`resolveReduceBlock`/`row_block`/`association`,
// none of which describe a sliding window.
//
// alpha normalization (lead-confirmed): native's own formula
// (lrn.cpp/helpers/cpu/lrn.cpp) is f_i = bias + alpha * S_i, S_i the RAW
// windowed sum of squares -- alpha multiplies the sum directly, no
// division by the window width anywhere. cuDNN's cudnnSetLRNDescriptor (and
// MIOpen's miopenSetLRNDescriptor, the same historical API shape) instead
// compute f_i = lrnK + (lrnAlpha / lrnN) * S_i -- dividing the GIVEN alpha
// by the window width N = depthBefore + depthAfter + 1 internally. Passing
// native's alpha straight through would silently scale cuDNN's/MIOpen's
// result by N vs native. Normalized ONCE here, centrally, as a derived
// `lrn_alpha_times_window` real attribute (= alpha * N) so neither vendor
// primitive re-derives the conversion or risks getting the direction of the
// multiply backwards; native's own un-multiplied alpha is ALSO projected
// (`lrn_params`) for any vendor (or a future generic lane) whose own API
// does not divide by N.
//
// LOCAL_RESPONSE_BP (lrn_bp) projects the same attribute set with gradO --
// the contract's one elementwise parameter -- as the second input.
bool projectLocalResponseRegion(const RowDispatch& d, const NormContract& contract, NormRegionKind kind,
                                DispatchProgramMetadata& result) {
  const bool backward = kind == NormRegionKind::LOCAL_RESPONSE_BP;
  if (backward && contract.params.size() != 1) {
    result.reason = "LOCAL_RESPONSE_BP binds exactly one gradient parameter";
    return false;
  }
  if (contract.axes.size() != 1) {
    result.reason = "LOCAL_RESPONSE normalizes exactly one (channel) axis";
    return false;
  }
  if (!contract.args.supported()) {
    result.reason = contract.args.reason.empty() ? "LOCAL_RESPONSE has no decoded window" : contract.args.reason;
    return false;
  }
  const LongType depthBefore = contract.args.lrnDepthBefore;
  const LongType depthAfter = contract.args.lrnDepthAfter;
  const LongType window = depthBefore + depthAfter + 1;
  if (window <= 0) {
    result.reason = "LOCAL_RESPONSE's window must be positive";
    return false;
  }
  result.semantic = "NORM/1";
  result.inputs = {dispatchInputOf(d, contract.dataSrc)};
  if (backward) result.inputs.push_back(dispatchInputOf(d, contract.params[0].src));
  result.outputs = {dispatchOutputOf(d, contract.outSlot)};
  result.attributes.push_back(programInts("norm_kind", {static_cast<LongType>(kind)}));
  result.attributes.push_back(programInts("accumulator", {static_cast<LongType>(contract.accumulatorType)}));
  result.attributes.push_back(programInts("axes", std::vector<LongType>(contract.axes.begin(), contract.axes.end())));
  result.attributes.push_back(programInts("lrn_window", {depthBefore, depthAfter}));
  result.attributes.push_back(
      programReals("lrn_params", {contract.args.lrnBias, contract.args.lrnAlpha, contract.args.lrnBeta}));
  result.attributes.push_back(
      programReals("lrn_alpha_times_window", {contract.args.lrnAlpha * static_cast<double>(window)}));
  return true;
}

}  // namespace

std::string classifyNormRegionKind(const KernelSpec& row, NormRegionKind* kind) {
  if (kind == nullptr) return "classifyNormRegionKind needs a non-null output";
  if (row.normAuthored.build != nullptr) {
    if (row.normAuthored.build == &softmaxBpProgram) { *kind = NormRegionKind::SOFTMAX_BP; return ""; }
    if (row.normAuthored.build == &logSoftmaxBpProgram) { *kind = NormRegionKind::LOG_SOFTMAX_BP; return ""; }
    if (row.normAuthored.build == &rmsNormBpProgram) { *kind = NormRegionKind::RMS_NORM_BP; return ""; }
    if (row.normAuthored.build == &batchnormBpProgram) { *kind = NormRegionKind::BATCHNORM_BP; return ""; }
    // Forward batchnorm's own NormProgram builder is an inline lambda
    // (KernelSpecOpTable.cpp's "batchnorm" row): no address to compare. It is
    // the only authored row with suppliedMoments == true and
    // storesParamGradients == false (batchnorm_bp, the only other
    // suppliedMoments row, always sets storesParamGradients == true).
    if (row.normAuthored.suppliedMoments && !row.normAuthored.storesParamGradients) {
      *kind = NormRegionKind::BATCHNORM;
      return "";
    }
    return "NORM/1 does not recognise this row's authored NormProgram builder";
  }
  switch (row.normExpansion) {
    case NormExpansion::SOFTMAX: *kind = NormRegionKind::SOFTMAX; return "";
    case NormExpansion::LOG_SOFTMAX: *kind = NormRegionKind::LOG_SOFTMAX; return "";
    case NormExpansion::LAYER_NORM: *kind = NormRegionKind::LAYER_NORM_STORED; return "";
    case NormExpansion::FUSED_LAYER_NORM: *kind = NormRegionKind::LAYER_NORM_FUSED; return "";
    case NormExpansion::RMS_NORM: *kind = NormRegionKind::RMS_NORM; return "";
    case NormExpansion::SKIP_RMS_NORM: *kind = NormRegionKind::SKIP_RMS_NORM; return "";
    case NormExpansion::LAYER_NORM_BP: *kind = NormRegionKind::LAYER_NORM_BP; return "";
    case NormExpansion::FUSED_LAYER_NORM_BP: *kind = NormRegionKind::FUSED_LAYER_NORM_BP; return "";
    case NormExpansion::L2_NORMALIZE: *kind = NormRegionKind::L2_NORMALIZE; return "";
    // CLOSED (ADR-0159 central-core lead): projectNormRegion
    // branches to projectLocalResponseRegion BEFORE its kind-independent
    // tail for this kind, so the full-axis-extent resolveReduceBlock call
    // never runs for a sliding window. See that function's own doc.
    case NormExpansion::LRN: *kind = NormRegionKind::LOCAL_RESPONSE; return "";
    case NormExpansion::LRN_BP: *kind = NormRegionKind::LOCAL_RESPONSE_BP; return "";
    case NormExpansion::ADJUST_CONTRAST: *kind = NormRegionKind::ADJUST_CONTRAST; return "";
    case NormExpansion::ADJUST_CONTRAST_V2: *kind = NormRegionKind::ADJUST_CONTRAST_V2; return "";
    // A vendor normalization primitive (oneDNN/cuDNN/ACL/MIOpen layer, batch, softmax, LRN) writes one
    // normalized element per input element from one data operand's statistics. distillation_kl_loss's
    // result is the scalar a fold of per-row statistics across ROWS yields, and its gradient writes two
    // outputs from the statistics of TWO logit operands (the student's and the teacher's) and, with
    // the labels, the element's class; its hard-label term gathers one data-chosen class per row, and
    // its association is a declared block tree: no vendor primitive states any of them, so the call is the
    // central lanes' (admitNormRowStatistics), never a delegated NORM/1 region.
    case NormExpansion::DISTILLATION_KL:
      return "NORM/1 has no row-statistics region: a vendor normalization writes one element per input element, "
             "not the scalar a fold of per-row statistics across rows yields";
    case NormExpansion::DISTILLATION_KL_BP:
      return "NORM/1 has no row-statistics region: a vendor normalization normalizes one data operand's rows, "
             "not the student's and the teacher's together with a class-indexed hard-label term";
    case NormExpansion::NONE:
    default:
      return "NORM/1 needs a row with a closed normExpansion or an authored NormProgram";
  }
}

bool normParameterHasCentralCoordinateMap(const NormContract& contract, size_t k) {
  if (k >= contract.params.size()) return false;
  const NormParam& param = contract.params[k];
  if (param.axis == kNormScalarParam) return true;
  if (param.shape.size() == contract.inputShape.size()) return true;
  if (param.shape.empty() && param.elementwise()) return true;
  if (param.axis >= 0 && param.shape.size() <= 1) return true;
  return false;
}

bool projectNormRegion(const RowDispatch& d, DispatchProgramMetadata& result) {
  const NormContract& contract = d.norm;
  const NormProgram& program = d.normProgram;
  if (!program.ok()) {
    result.reason = program.error.empty() ? "the NORM program has an error" : program.error;
    return false;
  }
  if (!contract.supported()) {
    result.reason = contract.reason.empty() ? "the NORM contract has no central NORM/1 projection" : contract.reason;
    return false;
  }
  if (d.row == nullptr) {
    result.reason = "NORM/1 needs the dispatch's own row";
    return false;
  }
  // An operand its op converts to the output's type before reading it
  // (NormParam::viaOutput) is not the stored operand an API call is handed,
  // and NORM/1 states no conversion of its own: the same answer
  // ElementwiseBinaryRegion.cpp gives a MAP input under the OUTPUT compute
  // rule. The row's shared program still runs on the lane.
  if (contract.convertsOperand() || contract.inputType != contract.outputType) {
    result.reason = "a NORM operand its op converts or stages to another output type has no central NORM/1 projection";
    return false;
  }
  LongType totalElements = 1;
  for (LongType extent : contract.inputShape) totalElements *= extent;
  if (totalElements == 0) {
    result.reason = "an empty-input NORM row has no central NORM/1 projection";
    return false;
  }
  if (contract.count <= 0) {
    result.reason = "a zero-length normalized row has no central NORM/1 projection";
    return false;
  }

  NormRegionKind kind = NormRegionKind::SOFTMAX;
  const std::string kindReason = classifyNormRegionKind(*d.row, &kind);
  if (!kindReason.empty()) {
    result.reason = kindReason;
    return false;
  }

  // LOCAL_RESPONSE branches BEFORE the kind-independent tail below (see
  // projectLocalResponseRegion's own doc): it is a sliding window, not a
  // row-wide fold, so resolveReduceBlock's unconditional use of the full
  // reduced-axis extent (contract.count) does not apply to it.
  if (kind == NormRegionKind::LOCAL_RESPONSE || kind == NormRegionKind::LOCAL_RESPONSE_BP)
    return projectLocalResponseRegion(d, contract, kind, result);

  // Every parameter must have a central coordinate map (NormStageTemplates.h's
  // normParameterAxes would otherwise THROW_EXCEPTION for it) -- checked here,
  // non-throwing, before anything downstream could ever reach that function.
  for (size_t k = 0; k < contract.params.size(); ++k) {
    if (!normParameterHasCentralCoordinateMap(contract, k)) {
      result.reason = "a NORM/1 parameter is neither rank-1 on one axis nor elementwise";
      return false;
    }
  }

  if (isSoftmaxFamily(kind) && contract.axes.size() != 1) {
    result.reason = "softmax / log_softmax NORM/1 rows normalize exactly one axis";
    return false;
  }

  if (contract.paramOutputTypes.size() != program.paramOutputs.size() ||
      contract.paramOutSlots.size() != program.paramOutputs.size()) {
    result.reason = "NORM/1's resolved parameter-output types disagree with its program";
    return false;
  }
  for (DataType type : contract.paramOutputTypes) {
    if (type == DataType::UNKNOWN) {
      result.reason = "NORM/1's resolved parameter-output types disagree with its program";
      return false;
    }
  }

  const bool foldsRow = foldsNormalizedRow(kind);
  ReduceBlock block;
  if (foldsRow) {
    const std::string blockDefect = reduceBlockDefect(d.row->reduceBlock);
    if (!blockDefect.empty()) {
      result.reason = "NORM/1's row block is malformed: " + blockDefect;
      return false;
    }
    block = resolveReduceBlock(d.row->reduceBlock, contract.count);
  }

  // Inputs: the data operand, then every parameter the program actually
  // reads. log_softmax_bp's second parameter (the wired-but-dead
  // "softmaxOut" operand, NormContract.h:309-318) is NEVER one of them --
  // native overwrites it immediately without reading it, so no vendor
  // mapping may ever be handed it either.
  result.inputs = {dispatchInputOf(d, contract.dataSrc)};
  const size_t paramLimit = kind == NormRegionKind::LOG_SOFTMAX_BP ? std::min<size_t>(1, contract.params.size())
                                                                   : contract.params.size();
  for (size_t k = 0; k < paramLimit; ++k) result.inputs.push_back(dispatchInputOf(d, contract.params[k].src));

  // Outputs: output 0, then skip_rms_norm's hidden pre-norm residual (if
  // any), then every parameter-gradient output the program resolves --
  // including a constant-zero one (batchnorm_bp's dLdMean/dLdVariance),
  // which this region still DECLARES as an output even though no vendor
  // mapping computes it (the "constant_outputs" completion of
  // DelegationCompletion.h zero-fills it after the vendor call).
  result.outputs = {dispatchOutputOf(d, contract.outSlot)};
  if (contract.hiddenSlot >= 0) result.outputs.push_back(dispatchOutputOf(d, contract.hiddenSlot));
  std::vector<int> constantOutputs;
  for (size_t k = 0; k < program.paramOutputs.size(); ++k) {
    result.outputs.push_back(dispatchOutputOf(d, contract.paramOutSlots[k]));
    // Member-local ordinal: a mapping binds results in this central order, so
    // the completion indexes its API-ordered outputs with it.
    if (isConstantZeroGraph(program.paramOutputs[k].term))
      constantOutputs.push_back(static_cast<int>(result.outputs.size()) - 1);
  }

  result.semantic = "NORM/1";
  result.attributes.push_back(programInts("norm_kind", {static_cast<LongType>(kind)}));
  result.attributes.push_back(programInts("accumulator", {static_cast<LongType>(contract.accumulatorType)}));
  result.attributes.push_back(programInts("axes", std::vector<LongType>(contract.axes.begin(), contract.axes.end())));
  result.attributes.push_back(programInts("row", {totalElements / contract.count, contract.count}));
  result.attributes.push_back(programInts("prologue", {program.hasPrologue() ? 1 : 0}));
  result.attributes.push_back(programInts("hidden_output", {contract.hiddenSlot}));
  if (!constantOutputs.empty())
    result.attributes.push_back(programInts("constant_outputs", std::vector<LongType>(constantOutputs.begin(),
                                                                                constantOutputs.end())));
  {
    std::vector<LongType> paramAxes, paramStorage;
    for (const auto& param : contract.params) {
      paramAxes.push_back(param.axis);
      paramStorage.push_back(static_cast<LongType>(param.type));
    }
    result.attributes.push_back(programInts("params", paramAxes));
    result.attributes.push_back(programInts("param_storage", paramStorage));
    for (size_t k = 0; k < contract.params.size(); ++k)
      result.attributes.push_back(programInts("param_shape_" + std::to_string(k), contract.params[k].shape));
  }
  result.attributes.push_back(programReals("epsilon", {contract.scalars.empty() ? 0.0 : contract.scalars[0]}));
  if (foldsRow) {
    result.attributes.push_back(programText("association", kNormRowBlockFoldPolicy));
    result.attributes.push_back(programInts("row_block", {block.threads, block.lanes, block.group, block.blocks}));
  }

  if (hasVariancePass(kind)) {
    result.attributes.push_back(programText("variance_form", kind == NormRegionKind::LAYER_NORM_BP
                                                                 ? kNormVarianceOnlineMomentsPolicy
                                                                 : kNormVarianceTwoPassCenteredPolicy));
    result.attributes.push_back(programText("std_inverse_order", kNormStdInverseReciprocalThenSqrtPolicy));
    // l2_normalize divides by sqrt(sum(x^2) + eps), never sqrt(mean(x^2) + eps)
    // -- there is no count-divide anywhere in its program (NormContract.cpp's
    // l2NormalizeProgram), so it gets its own no-mean epsilon policy instead of
    // every other variance-bearing kind's mean-square policy.
    result.attributes.push_back(programText(
        "epsilon_placement", isBatchnormFamily(kind) ? kNormEpsilonAddedToSuppliedVariancePolicy
                             : kind == NormRegionKind::L2_NORMALIZE ? kNormEpsilonInsideSqrtNoMeanPolicy
                                                                    : kNormEpsilonInsideSqrtPolicy));
  }
  if (kind == NormRegionKind::LAYER_NORM_STORED || kind == NormRegionKind::LAYER_NORM_BP)
    result.attributes.push_back(programText("value_form", kNormValueFormStoredPolicy));
  else if (kind == NormRegionKind::LAYER_NORM_FUSED || kind == NormRegionKind::FUSED_LAYER_NORM_BP)
    result.attributes.push_back(programText("value_form", kNormValueFormFusedPolicy));
  if (isBatchnormFamily(kind)) result.attributes.push_back(programText("statistics", kNormSuppliedMomentsInferencePolicy));
  // affine_terms {applyScale, applyOffset}: which of gamma / beta the call carries (NormContract.cpp's
  // SUPPLIED_MOMENTS decode stores the two flags as scalars 1 and 2). Without it a three-parameter call (exactly
  // one of gamma / beta) is ambiguous: its third parameter is gamma or beta depending on a flag no vendor saw.
  // Read back by decodeBatchnormAffineTerms (BatchnormAffineTerms.h).
  if (isBatchnormFamily(kind) && contract.scalars.size() >= 3)
    result.attributes.push_back(programInts(kBatchnormAffineTermsAttribute, {contract.scalars[1] != 0.0 ? 1 : 0,
                                                                             contract.scalars[2] != 0.0 ? 1 : 0}));
  // The bounded-exp numerical policy only applies to the FORWARD softmax kinds: softmax_bp /
  // log_softmax_bp operate on already-settled values (the softmaxed output, or a freshly
  // recomputed one), not on raw logits that might be non-finite.
  if (kind == NormRegionKind::SOFTMAX || kind == NormRegionKind::LOG_SOFTMAX) {
    result.attributes.push_back(programText("softmax_policy", isLogForm(kind) ? kLogSoftmaxBoundedPolicy
                                                                        : kRowSoftmaxBoundedPolicy));
    result.attributes.push_back(programText("exp_function", kNormExpClampedPolicy));
  }
  return true;
}

ProgramApiMapping normRegionMapping(const char* api, const char* entry, int revision, NormRegionKind kind,
                                    DataType storage, DataType accumulator, int params, int outputs,
                                    bool approximate) {
  ProgramApiMapping mapping;
  mapping.semantic = "NORM/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  // projectNormRegion's operand order: the data operand, then every parameter
  // the program reads -- log_softmax_bp's dead second parameter never.
  const int inputs = kind == NormRegionKind::LOG_SOFTMAX_BP ? std::min(params, 1) + 1 : params + 1;
  for (int i = 0; i < inputs; ++i) mapping.operands.push_back(i);
  for (int k = 0; k < outputs; ++k) mapping.results.push_back(k);
  mapping.computeTypes = {accumulator};
  mapping.storageTypes = {storage};
  const bool forwardSoftmax = kind == NormRegionKind::SOFTMAX || kind == NormRegionKind::LOG_SOFTMAX;
  // Every vendor exp is a few ulp from native's libm (ADR-0155 Section 9 item 5);
  // log_softmax_bp recomputes softmax(x) itself.
  mapping.approximateTranscendental = approximate || forwardSoftmax || kind == NormRegionKind::LOG_SOFTMAX_BP;

  const LongType stored = static_cast<LongType>(storage);
  mapping.constraints = {programInts("norm_kind", {static_cast<LongType>(kind)}),
                         programInts("compute_type", {static_cast<LongType>(accumulator)}),
                         programInts("storage_type", {stored}),
                         programInts("input_storage_0", {stored, static_cast<LongType>(QuantFormat::NONE)}),
                         programInts("output_storage_0", {stored})};
  const char* policy = isLogForm(kind) ? kLogSoftmaxBoundedPolicy : kRowSoftmaxBoundedPolicy;
  if (forwardSoftmax) mapping.constraints.push_back(programText("softmax_policy", policy));
  if (kind == NormRegionKind::LAYER_NORM_STORED || kind == NormRegionKind::LAYER_NORM_BP)
    mapping.constraints.push_back(programText("value_form", kNormValueFormStoredPolicy));
  else if (kind == NormRegionKind::LAYER_NORM_FUSED || kind == NormRegionKind::FUSED_LAYER_NORM_BP)
    mapping.constraints.push_back(programText("value_form", kNormValueFormFusedPolicy));

  // Exactly the attributes projectNormRegion + the common tail emit for this
  // shape, so the resolver's "every attribute consumed" rule holds and no
  // projection names an absent source.
  for (const char* name : {"norm_kind", "accumulator", "axes", "row", "prologue", "hidden_output", "params",
                           "param_storage", "epsilon"})
    passThrough(mapping.attributes, name);
  if (foldsNormalizedRow(kind))
    for (const char* name : {"association", "row_block"}) passThrough(mapping.attributes, name);
  for (int k = 0; k < params; ++k) {
    const std::string name = "param_shape_" + std::to_string(k);
    mapping.attributes.push_back({name, name, ProgramAttribute{}});
  }
  if (hasVariancePass(kind))
    for (const char* name : {"variance_form", "std_inverse_order", "epsilon_placement"})
      passThrough(mapping.attributes, name);
  if (kind == NormRegionKind::LAYER_NORM_STORED || kind == NormRegionKind::LAYER_NORM_BP ||
      kind == NormRegionKind::LAYER_NORM_FUSED || kind == NormRegionKind::FUSED_LAYER_NORM_BP)
    passThrough(mapping.attributes, "value_form");
  if (isBatchnormFamily(kind))
    for (const char* name : {"statistics", kBatchnormAffineTermsAttribute}) passThrough(mapping.attributes, name);
  if (kind == NormRegionKind::BATCHNORM_BP) passThrough(mapping.attributes, "constant_outputs");
  // The softmax policy attributes are carried into the resolved call (report facts).
  if (forwardSoftmax)
    for (const char* name : {"softmax_policy", "exp_function"}) passThrough(mapping.attributes, name);
  for (const char* prefix : {"input_shape_", "input_strides_", "input_order_", "input_storage_"})
    for (int i = 0; i < inputs; ++i) {
      const std::string name = prefix + std::to_string(i);
      mapping.attributes.push_back({name, name, ProgramAttribute{}});
    }
  for (const char* prefix : {"output_shape_", "output_strides_", "output_order_", "output_storage_"})
    for (int k = 0; k < outputs; ++k) {
      const std::string name = prefix + std::to_string(k);
      mapping.attributes.push_back({name, name, ProgramAttribute{}});
    }
  return mapping;
}

namespace {
// LOCAL_RESPONSE (x) and LOCAL_RESPONSE_BP (x, gradO) share one shape: the
// operands differ, the attribute set projectLocalResponseRegion emits does not.
ProgramApiMapping localResponseRegionMapping(const char* api, const char* entry, int revision, NormRegionKind kind,
                                             DataType storage, DataType accumulator) {
  const int inputs = kind == NormRegionKind::LOCAL_RESPONSE_BP ? 2 : 1;
  ProgramApiMapping mapping;
  mapping.semantic = "NORM/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  for (int i = 0; i < inputs; ++i) mapping.operands.push_back(i);
  mapping.results = {0};
  mapping.computeTypes = {accumulator};
  mapping.storageTypes = {storage};
  // cuDNN/MIOpen's pow for the (bias + alpha/N * S)^-beta normalizer is a
  // few ulp from native's libm, the same tolerance class as forward
  // softmax's exp (ADR-0155 Section 9 item 5).
  mapping.approximateTranscendental = true;

  const LongType stored = static_cast<LongType>(storage);
  mapping.constraints = {programInts("norm_kind", {static_cast<LongType>(kind)}),
                         programInts("compute_type", {static_cast<LongType>(accumulator)}),
                         programInts("storage_type", {stored})};
  for (int i = 0; i < inputs; ++i)
    mapping.constraints.push_back(
        programInts("input_storage_" + std::to_string(i), {stored, static_cast<LongType>(QuantFormat::NONE)}));
  mapping.constraints.push_back(programInts("output_storage_0", {stored}));

  // Exactly the attributes projectLocalResponseRegion emits, so the
  // resolver's "every attribute consumed" rule holds and no projection names
  // an absent source.
  for (const char* name : {"norm_kind", "accumulator", "axes", "lrn_window", "lrn_params", "lrn_alpha_times_window"})
    passThrough(mapping.attributes, name);
  for (const char* prefix : {"input_shape_", "input_strides_", "input_order_", "input_storage_"})
    for (int i = 0; i < inputs; ++i) {
      const std::string name = prefix + std::to_string(i);
      mapping.attributes.push_back({name, name, ProgramAttribute{}});
    }
  for (const char* prefix : {"output_shape_", "output_strides_", "output_order_", "output_storage_"}) {
    const std::string name = std::string(prefix) + "0";
    mapping.attributes.push_back({name, name, ProgramAttribute{}});
  }
  return mapping;
}
}  // namespace

ProgramApiMapping lrnRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                   DataType accumulator) {
  return localResponseRegionMapping(api, entry, revision, NormRegionKind::LOCAL_RESPONSE, storage, accumulator);
}

ProgramApiMapping lrnBackwardRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                           DataType accumulator) {
  return localResponseRegionMapping(api, entry, revision, NormRegionKind::LOCAL_RESPONSE_BP, storage, accumulator);
}

NormRegion decodeNormRegion(const ResolvedProgramCall& call) {
  NormRegion region;
  std::map<std::string, const ProgramAttribute*> attributes;
  for (const auto& attribute : call.attributes) {
    if (!attributes.emplace(attribute.name, &attribute).second) {
      region.reason = "the NORM region has a duplicate attribute " + attribute.name;
      return region;
    }
  }
  // Matched constraints read the same as projections (callAttribute's order).
  for (const auto& constraint : call.constraints) attributes.emplace(constraint.name, &constraint);
  using Kind = ProgramAttribute::Kind;
  const auto find = [&](const char* name, Kind kind) -> const ProgramAttribute* {
    const auto found = attributes.find(name);
    if (found == attributes.end() || found->second->kind != kind) return nullptr;
    return found->second;
  };
  const auto integers = [&](const char* name) -> std::vector<LongType> {
    const ProgramAttribute* attribute = find(name, Kind::INTEGERS);
    return attribute != nullptr ? attribute->integers : std::vector<LongType>{};
  };

  const std::vector<LongType> normKind = integers("norm_kind");
  if (normKind.size() != 1) {
    region.reason = "the NORM region has no single-valued norm_kind";
    return region;
  }
  region.kind = static_cast<NormRegionKind>(normKind[0]);
  const std::vector<LongType> accumulator = integers("accumulator");
  if (!accumulator.empty()) region.accumulator = static_cast<DataType>(accumulator[0]);
  region.axes = integers("axes");
  // LOCAL_RESPONSE branches before projectNormRegion's kind-independent tail
  // (NormRegion.h), so it never projects "row" or any variance/policy
  // attribute below -- decode its own smaller geometry set and return early
  // rather than falling into the general row/variance/policy checks, which
  // would otherwise fail every LOCAL_RESPONSE call on a missing "row" pair.
  // LOCAL_RESPONSE_BP projects the identical set.
  if (region.kind == NormRegionKind::LOCAL_RESPONSE || region.kind == NormRegionKind::LOCAL_RESPONSE_BP) {
    const std::vector<LongType> window = integers("lrn_window");
    if (window.size() != 2) {
      region.reason = "the LOCAL_RESPONSE region has no {depthBefore, depthAfter} window pair";
      return region;
    }
    region.lrnDepthBefore = window[0];
    region.lrnDepthAfter = window[1];
    const ProgramAttribute* params = find("lrn_params", Kind::REALS);
    if (params == nullptr || params->reals.size() != 3) {
      region.reason = "the LOCAL_RESPONSE region has no {bias, alpha, beta} lrn_params";
      return region;
    }
    region.lrnBias = params->reals[0];
    region.lrnAlpha = params->reals[1];
    region.lrnBeta = params->reals[2];
    const ProgramAttribute* alphaWindow = find("lrn_alpha_times_window", Kind::REALS);
    if (alphaWindow == nullptr || alphaWindow->reals.size() != 1) {
      region.reason = "the LOCAL_RESPONSE region has no lrn_alpha_times_window";
      return region;
    }
    region.lrnAlphaTimesWindow = alphaWindow->reals[0];
    return region;
  }
  const std::vector<LongType> row = integers("row");
  if (row.size() != 2) {
    region.reason = "the NORM region has no {rows, length} row pair";
    return region;
  }
  region.rows = row[0];
  region.length = row[1];
  const ProgramAttribute* epsilon = find("epsilon", Kind::REALS);
  region.epsilon = epsilon != nullptr && !epsilon->reals.empty() ? epsilon->reals[0] : 0.0;
  const std::vector<LongType> prologue = integers("prologue");
  region.hasPrologue = !prologue.empty() && prologue[0] != 0;
  const std::vector<LongType> hiddenOutput = integers("hidden_output");
  region.hiddenOutput = hiddenOutput.empty() ? -1 : static_cast<int>(hiddenOutput[0]);
  const std::vector<LongType> constantOutputs = integers("constant_outputs");
  region.constantOutputs.assign(constantOutputs.begin(), constantOutputs.end());
  const ProgramAttribute* statistics = find("statistics", Kind::TEXT);
  region.suppliedMomentsStatistics = statistics != nullptr && statistics->text == kNormSuppliedMomentsInferencePolicy;
  // SUPPLIED_MOMENTS' `axes` is the reduced complement of the op's feature axes
  // (NormContract.cpp); the vendor batchnorm descriptors need the feature
  // (channel) axes themselves. Derived here, once, for every vendor.
  if (isBatchnormFamily(region.kind)) {
    const std::vector<LongType> inputShape = integers("input_shape_0");
    if (inputShape.empty()) {
      region.reason = "the batchnorm NORM region has no input_shape_0 to derive its feature axes from";
      return region;
    }
    const LongType rank = static_cast<LongType>(inputShape.size());
    for (LongType a = 0; a < rank; ++a)
      if (std::find(region.axes.begin(), region.axes.end(), a) == region.axes.end()) region.featureAxes.push_back(a);
    if (region.featureAxes.empty()) {
      region.reason = "the batchnorm NORM region reduces every axis, leaving no feature axis";
      return region;
    }
  }
  const std::vector<LongType> rowBlock = integers("row_block");
  if (rowBlock.size() == 4) {
    region.block.threads = static_cast<int>(rowBlock[0]);
    region.block.lanes = static_cast<int>(rowBlock[1]);
    region.block.group = static_cast<int>(rowBlock[2]);
    region.block.blocks = static_cast<int>(rowBlock[3]);
  }
  return region;
}

BatchnormAffineTerms decodeBatchnormAffineTerms(const ResolvedProgramCall& call, size_t operands) {
  BatchnormAffineTerms terms;
  const ProgramAttribute* attribute = nullptr;
  for (const auto& candidate : call.attributes)
    if (candidate.name == kBatchnormAffineTermsAttribute) attribute = &candidate;
  if (attribute == nullptr || attribute->kind != ProgramAttribute::Kind::INTEGERS ||
      attribute->integers.size() != 2) {
    terms.reason = "the batchnorm call carries no affine_terms {applyScale, applyOffset}";
    return terms;
  }
  terms.gain = attribute->integers[0] != 0;
  terms.offset = attribute->integers[1] != 0;
  if (operands != 3 + static_cast<size_t>(terms.gain) + static_cast<size_t>(terms.offset))
    terms.reason = "the batchnorm call's operand count disagrees with its affine_terms {applyScale, applyOffset}";
  return terms;
}

}  // namespace kernelspec
}  // namespace sd
