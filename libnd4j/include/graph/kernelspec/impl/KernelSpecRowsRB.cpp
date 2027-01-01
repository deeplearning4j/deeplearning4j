/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch RB: reduce _bp ops. See KernelSpecBatchRows.h.
//
// Each row is a rank-free RowGraph composite (ADR-0184 decision 3) of existing rows, node for node native's own
// steps, the way reduce_prod_bp / reduce_max_bp are (RowGraph.cpp kReduceProdBpGraph, kReduceMaxBpGraph). With R the
// normalized iArg dims (none is every axis) and K the other axes:
//   reduce_norm2_bp     (reduce_norm2.cpp:108-158)    gradI = (x / norm2_R(x)) * gradO
//   reduce_variance_bp  (reduceVariance.cpp:120-189)  gradI = ((x - mean_R(x)) * T(2.0f / N')) * gradO
//   reduce_stdev_bp     (reduceStDev.cpp:126-205)     gradI = divide_no_nan(x - mean_R(x), stdev_R(x) * T(N')) * gradO
//   reduce_norm_max_bp  (reduce_norm_max.cpp:110-188) gradI = gradO * Sign(x) at each tensor's IndexAbsoluteMax, +0
//                                                     elsewhere
// N' is N = prod shape[R] (native's input.length / gradO.length for every call the rules admit), minus one when
// biasCorrected. gradO enters in native's keepDims shape: reshapeas(gradO, the keepDims statistic), C order, which is
// native's gradO->reshape(gradO->ordering(), keepDimsShape) for every gradO the rule admits.
//
// What each graph states, and what it declines to native (the shared rule below): the iArg dims (an axes input, input
// 2, declines); x, gradO and gradI of ONE floating type (a mixed call goes through the central admission stage of
// ADR-0203, which the graph does not restate); a non-empty input of rank >= 1; no repeated dim; a gradO holding one
// element per kept position, in the keepDims shape when keepDims is set, otherwise C order (or factored like the kept
// extents). Variance and stdev form N' as an exact FLOAT32 count (reduce_sum of ones), so they decline N > 2^24.
// Admission is the descriptors' (ADR-0203 section 8): ANY input, ALL_FLOATS output.

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/OperandExtent.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <system/op_boilerplate.h>

#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// The largest count FLOAT32 holds exactly.
constexpr LongType kExactFloatCount = 16777216;

// The keepDims and biasCorrected flags of one call.
struct ReduceBpFlags {
  bool keepDims = false;
  bool biasCorrected = false;
};

// Native's flags: B_ARG(0) / B_ARG(1) when the call passes any bArg, else (bool)T_ARG(0) / (bool)T_ARG(1), else the
// op's default keepDims and no bias correction.
ReduceBpFlags reduceBpFlags(const OperandExtentCall& call, bool keepDimsDefault) {
  ReduceBpFlags flags;
  flags.keepDims = keepDimsDefault;
  if (call.hasBArg(0)) {
    flags.keepDims = call.bArg(0, keepDimsDefault);
    flags.biasCorrected = call.bArg(1, false);
  } else if (call.hasTArg(0)) {
    flags.keepDims = call.tArg(0, 0.0) != 0.0;
    flags.biasCorrected = call.tArg(1, 0.0) != 0.0;
  }
  return flags;
}

// The dims, dtype and gradO rule every graph below shares. `reducedCount` is prod shape[R].
std::string reduceBpCallRejection(const OperandExtentCall& call, bool keepDimsDefault, LongType& reducedCount) {
  if (call.inputShapes.size() != 2) return "the composite states the iArg dims, not an axes input";
  const std::vector<LongType>& shape = call.inputShapes[0];
  const int rank = static_cast<int>(shape.size());
  if (rank == 0) return "a rank-0 input, whose reduction the composite does not state";
  if (OperandExtentCall::shapeLength(shape) == 0) return "an empty input, whose statistic holds no element";
  const DataType storage = call.inputType(0);
  if (!DataTypeUtils::isR(storage) || call.inputType(1) != storage || call.outputType(0) != storage)
    return "the composite states one floating type for x, gradO and gradI";
  // An FP8 call runs native's FP8 legalization (WIDEN_COMPUTE, ADR-0203 section 6: compute in FLOAT32, round once),
  // which these graphs do not restate.
  if (storage == DataType::FLOAT8 || storage == DataType::FLOAT8_E5M2)
    return "an FP8 call, which native's FP8 legalization computes in FLOAT32";
  if (call.numIArgs > rank) return "more dims than the input's rank, which native REQUIREs against";
  std::vector<bool> reduced(static_cast<size_t>(rank), call.numIArgs == 0);
  for (int a = 0; a < call.numIArgs; ++a) {
    const LongType dim = call.iArgs[a];
    if (dim < -rank || dim >= rank) return "a dim outside [-rank, rank), which native REQUIREs against";
    const size_t axis = static_cast<size_t>(dim < 0 ? dim + rank : dim);
    if (reduced[axis]) return "a repeated dim, which the composite does not state";
    reduced[axis] = true;
  }
  LongType kept = 1;
  reducedCount = 1;
  std::vector<LongType> keepDimsShape(shape);
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    if (reduced[axis]) {
      keepDimsShape[axis] = 1;
      reducedCount *= shape[axis];
    } else {
      kept *= shape[axis];
    }
  }
  const std::vector<LongType>& gradO = call.inputShapes[1];
  const LongType gradOLength = OperandExtentCall::shapeLength(gradO);
  if (gradOLength != kept) return "a gradO that does not hold one element per kept position";
  // One value against one kept position: native's broadcast of it is the reshape of it.
  if (kept == 1) return std::string();
  if (reduceBpFlags(call, keepDimsDefault).keepDims)
    return gradO == keepDimsShape ? std::string()
                                  : std::string("a keepDims gradO outside the keepDims shape, which native broadcasts as it is");
  // keepDims false: native reshapes gradO in its own ordering to the keepDims shape. A reshape that only inserts or
  // drops unit extents keeps every element's logical position in either order, which reshapeas's C-order read is.
  std::vector<LongType> gradONonUnit;
  std::vector<LongType> keptNonUnit;
  for (LongType extent : gradO)
    if (extent != 1) gradONonUnit.push_back(extent);
  for (LongType extent : keepDimsShape)
    if (extent != 1) keptNonUnit.push_back(extent);
  if (gradONonUnit == keptNonUnit || gradONonUnit.size() <= 1 || call.inputOrder(1) == 'c') return std::string();
  return call.inputOrder(1) == 'f' ? "an F-order gradO factored unlike the kept extents, which native reshapes in F order"
                                   : "a gradO whose order the call does not carry";
}

// reduce_norm2_bp and reduce_norm_max_bp (keepDims default false): no bias correction to select.
std::string reduceBpExtent(const OperandExtentCall& call) {
  LongType reducedCount = 0;
  return reduceBpCallRejection(call, false, reducedCount);
}

std::string reduceBpAxesInputExtent(const OperandExtentCall& call) {
  if (call.inputShapes.size() != 3) return "the axes-input composite requires 3 inputs (x, gradO, axes)";
  const std::vector<LongType>& shape = call.inputShapes[0];
  const int rank = static_cast<int>(shape.size());
  if (rank == 0) return "a rank-0 input, whose reduction the composite does not state";
  if (OperandExtentCall::shapeLength(shape) == 0) return "an empty input, whose statistic holds no element";
  const DataType storage = call.inputType(0);
  if (!DataTypeUtils::isR(storage) || call.inputType(1) != storage || call.outputType(0) != storage)
    return "the composite states one floating type for x, gradO and gradI";
  if (storage == DataType::FLOAT8 || storage == DataType::FLOAT8_E5M2)
    return "an FP8 call, which native's FP8 legalization computes in FLOAT32";
  if (!DataTypeUtils::isZ(call.inputType(2))) return "axes input must be integral";
  if (call.inputLength(2) > rank) return "more dims than the input's rank, which native REQUIREs against";
  return std::string();
}

// reduce_variance_bp (keepDims default true) and reduce_stdev_bp (false): the graph of one biasCorrected value.
template <bool kKeepDimsDefault, bool kBiasCorrected>
std::string reduceBpCountedExtent(const OperandExtentCall& call) {
  LongType reducedCount = 0;
  const std::string rejection = reduceBpCallRejection(call, kKeepDimsDefault, reducedCount);
  if (!rejection.empty()) return rejection;
  if (reducedCount > kExactFloatCount) return "a reduced extent past 2^24, which the FLOAT32 count does not hold exactly";
  if (reduceBpFlags(call, kKeepDimsDefault).biasCorrected != kBiasCorrected)
    return kBiasCorrected ? "an uncorrected call, which the uncorrected graph states"
                          : "a bias-corrected call, which the bias-corrected graph states";
  return std::string();
}

template <bool kKeepDimsDefault, bool kBiasCorrected>
std::string reduceBpAxesInputCountedExtent(const OperandExtentCall& call) {
  const std::string rejection = reduceBpAxesInputExtent(call);
  if (!rejection.empty()) return rejection;
  const LongType gradOLen = std::max<LongType>(1, OperandExtentCall::shapeLength(call.inputShapes[1]));
  const LongType reducedCount = OperandExtentCall::shapeLength(call.inputShapes[0]) / gradOLen;
  if (reducedCount > kExactFloatCount) return "a reduced extent past 2^24, which the FLOAT32 count does not hold exactly";
  if (reduceBpFlags(call, kKeepDimsDefault).biasCorrected != kBiasCorrected)
    return kBiasCorrected ? "an uncorrected call, which the uncorrected graph states"
                          : "a bias-corrected call, which the bias-corrected graph states";
  return std::string();
}

// Appends a CALL node writing its own scratch value and returns that value.
RowValue appendNode(RowGraph& graph, const char* row, std::vector<RowValue> operands, std::vector<ArgBinding> iArgs = {},
                    std::vector<ArgBinding> tArgs = {}, std::vector<ArgBinding> bArgs = {}) {
  const RowValue result = RowValue::node(static_cast<int>(graph.nodes.size()));
  graph.nodes.push_back({row, std::move(operands), result, std::move(iArgs), std::move(tArgs), std::move(bArgs)});
  return result;
}

void appendOutput(RowGraph& graph, const char* row, std::vector<RowValue> operands) {
  graph.nodes.push_back({row, std::move(operands), RowValue::output(0), {}, {}, {}});
}

RowGraph reduceBpGraph(const char* label, bool axesInput = false) {
  RowGraph graph;
  graph.opLabel = label;
  graph.realInputs = axesInput ? 3 : 2;
  graph.realOutputs = 1;
  graph.rank = -1;
  if (axesInput) {
    graph.anyRankInputs = {1, 2};
    graph.sampleInputShapes = {{2, 3, 4}, {3}, {2}};
    LiteralIntInputSpec axes;
    axes.operandIndex = 2;
    axes.values = {0, 2};
    axes.dtype = DataType::INT32;
    axes.shape = {2};
    graph.sampleLiteralIntInputs = {std::move(axes)};
  } else {
    graph.anyRankInputs = {1};
  }
  return graph;
}

AxisSetSource reduceBpDims(bool axesInput = false) {
  return axesInput ? AxisSetSource::valuesOfInput(2, AxisSetSource::WhenEmpty::ALL_AXES)
                   : AxisSetSource::iArgsFrom(0, AxisSetSource::WhenEmpty::ALL_AXES);
}

ArgBinding reduceBpAxes(bool axesInput = false) { return ArgBinding::axisSet(reduceBpDims(axesInput), AxisSetForm::AXES, 0); }

// Every dim of `node`'s result shape, one iArg per dim, for a `reshape` onto that node's keepDims shape.
ArgBinding dimsOfNode(RowValue node) {
  ArgBinding b;
  b.kind = ArgBinding::Kind::SHAPE;
  b.shapeValueNode = node.index;
  b.allDims = true;
  return b;
}

// N' as an exact FLOAT32 count in the keepDims shape: reduce_sum of FLOAT32 ones over R, less one when corrected.
// Returns {N', FLOAT32 ones in the keepDims shape}.
std::pair<RowValue, RowValue> appendReducedCount(RowGraph& graph, bool biasCorrected, bool axesInput = false) {
  const RowValue ones = appendNode(graph, "ones_as", {RowValue::input(0)});
  const RowValue onesF =
      appendNode(graph, "cast", {ones}, {ArgBinding::literal(static_cast<LongType>(DataType::FLOAT32))});
  const RowValue count =
      appendNode(graph, "reduce_sum", {onesF}, {reduceBpAxes(axesInput)}, {}, {ArgBinding::literalBoolArg(true)});
  const RowValue unit = appendNode(graph, "ones_as", {count});
  const RowValue counted = biasCorrected ? appendNode(graph, "subtract", {count, unit}) : count;
  return {counted, unit};
}

// reduce_norm2_bp: gradI.assign(x); gradI /= norm2(x, R, keepDims); gradI *= gradO.
RowGraph buildReduceNorm2BpGraph(bool axesInput = false) {
  RowGraph graph = reduceBpGraph("reduce_norm2_bp", axesInput);
  const RowValue norm = appendNode(graph, "reduce_norm2", {RowValue::input(0)}, {reduceBpAxes(axesInput)}, {},
                                   {ArgBinding::literalBoolArg(true)});
  const RowValue quotient = appendNode(graph, "divide", {RowValue::input(0), norm});
  const RowValue gradO = appendNode(graph, "reshape", {RowValue::input(1)}, {dimsOfNode(norm)});
  appendOutput(graph, "multiply", {quotient, gradO});
  graph.operandExtent = axesInput ? &reduceBpAxesInputExtent : &reduceBpExtent;
  return graph;
}

// reduce_variance_bp: (x - mean(x, R, keepDims)) * T(2.0f / N'), then * gradO. 2.0f / N' is native's float division
// (a float over an integer N'), so it is formed in FLOAT32 from the exact count and converted to T as native's scalar
// operand is.
RowGraph buildReduceVarianceBpGraph(bool biasCorrected, bool axesInput = false) {
  RowGraph graph = reduceBpGraph("reduce_variance_bp", axesInput);
  if (axesInput) graph.sampleInputShapes = {{2, 3, 4}, {1, 3, 1}, {2}};
  const RowValue mean = appendNode(graph, "reduce_mean", {RowValue::input(0)}, {reduceBpAxes(axesInput)}, {},
                                   {ArgBinding::literalBoolArg(true)});
  const RowValue centered = appendNode(graph, "subtract", {RowValue::input(0), mean});
  const std::pair<RowValue, RowValue> count = appendReducedCount(graph, biasCorrected, axesInput);
  const RowValue two = appendNode(graph, "mul_scalar", {count.second}, {}, {ArgBinding::literal(2.0)});
  const RowValue scale = appendNode(graph, "divide", {two, count.first});
  const RowValue scaleT = appendNode(graph, "cast", {scale}, {ArgBinding::typeOfOutput(0)});
  const RowValue scaled = appendNode(graph, "multiply", {centered, scaleT});
  const RowValue gradO = appendNode(graph, "reshape", {RowValue::input(1)}, {dimsOfNode(mean)});
  appendOutput(graph, "multiply", {scaled, gradO});
  graph.operandExtent = axesInput
                            ? (biasCorrected ? &reduceBpAxesInputCountedExtent<true, true>
                                             : &reduceBpAxesInputCountedExtent<true, false>)
                            : (biasCorrected ? &reduceBpCountedExtent<true, true>
                                             : &reduceBpCountedExtent<true, false>);
  return graph;
}

// reduce_stdev_bp: divide_no_nan(x - mean(x, R, keepDims), stdev(x, R, keepDims, biasCorrected) * T(N')), then * gradO.
// native's `variance * NminusOne` converts the integer N' to T; the exact FLOAT32 count converted to T is that value.
RowGraph buildReduceStdevBpGraph(bool biasCorrected, bool axesInput = false) {
  RowGraph graph = reduceBpGraph("reduce_stdev_bp", axesInput);
  const ArgBinding keepDims = ArgBinding::literalBoolArg(true);
  const RowValue mean =
      appendNode(graph, "reduce_mean", {RowValue::input(0)}, {reduceBpAxes(axesInput)}, {}, {keepDims});
  const RowValue centered = appendNode(graph, "subtract", {RowValue::input(0), mean});
  const RowValue deviation = appendNode(graph, "reduce_stdev", {RowValue::input(0)}, {reduceBpAxes(axesInput)}, {},
                                        {keepDims, ArgBinding::literalBoolArg(biasCorrected)});
  const std::pair<RowValue, RowValue> count = appendReducedCount(graph, biasCorrected, axesInput);
  const RowValue countT = appendNode(graph, "cast", {count.first}, {ArgBinding::typeOfOutput(0)});
  const RowValue denominator = appendNode(graph, "multiply", {deviation, countT});
  const RowValue quotient = appendNode(graph, "divide_no_nan", {centered, denominator});
  const RowValue gradO = appendNode(graph, "reshape", {RowValue::input(1)}, {dimsOfNode(mean)});
  appendOutput(graph, "multiply", {quotient, gradO});
  graph.operandExtent = axesInput
                            ? (biasCorrected ? &reduceBpAxesInputCountedExtent<false, true>
                                             : &reduceBpAxesInputCountedExtent<false, false>)
                            : (biasCorrected ? &reduceBpCountedExtent<false, true>
                                             : &reduceBpCountedExtent<false, false>);
  return graph;
}

// reduce_norm_max_bp: the reduce_max_bp index graph (RowGraph.cpp buildReduceIndexBpGraph) over IndexAbsoluteMax
// ("argamax": the first NaN, else the first largest magnitude), with native's Sign(x) factor at the winner. Native
// forms G (gradO scattered to the winner, +0 elsewhere) and S (Sign(x) at the winner, +0 elsewhere) and stores G * S:
// g * Sign(x) at the winner and +0 * +0 = +0 elsewhere, which is Where(winner, gRows * Sign(rows), +0) -- a Where, not
// a multiply by the one-hot, so a negative or NaN g never leaves -0 or NaN off the winner.
//   node 0:  moved   = transpose(x, [K..., R...])
//   node 1:  rows    = reshape(moved, [-1, P])
//   node 2:  winner  = argamax(rows, axis -1, keepDims false)
//   node 3:  hot     = onehot(winner, axis -1, depth P)
//   node 4:  picked  = cast(hot, BOOL)
//   node 5:  gRows   = reshape(gradO, [-1, 1])      (gradO's logical C order: scatterSimple's element t -> tensor t)
//   node 6:  signs   = sign(rows)
//   node 7:  signed  = gRows * signs
//   node 8:  zero    = zeros_as(signed)
//   node 9:  scatter = Where(picked, signed, zero)
//   node 10: back    = reshape(scatter, [shape[K]..., shape[R]...])
//   real output 0    = transpose(back, the inverse permutation)
RowGraph buildReduceNormMaxBpGraph(bool axesInput = false) {
  const AxisSetSource dims = reduceBpDims(axesInput);
  const ArgBinding minusOne = ArgBinding::literal(static_cast<LongType>(-1));
  const ArgBinding depth = ArgBinding::axisSet(dims, AxisSetForm::EXTENT_PRODUCT, 0);
  RowGraph graph = reduceBpGraph("reduce_norm_max_bp", axesInput);
  const RowValue moved = appendNode(graph, "transpose", {RowValue::input(0)},
                                    {ArgBinding::axisSet(dims, AxisSetForm::PERMUTE_TO_END, 0)});
  const RowValue rows = appendNode(graph, "reshape", {moved}, {minusOne, depth});
  const RowValue winner = appendNode(graph, "argamax", {rows}, {minusOne}, {}, {ArgBinding::literalBoolArg(false)});
  const RowValue hot = appendNode(graph, "onehot", {winner}, {minusOne, depth});
  const RowValue picked =
      appendNode(graph, "cast", {hot}, {ArgBinding::literal(static_cast<LongType>(DataType::BOOL))});
  const RowValue gradRows =
      appendNode(graph, "reshape", {RowValue::input(1)}, {minusOne, ArgBinding::literal(static_cast<LongType>(1))});
  // transform::Sign maps NaN to 0; restore NaN (rows != rows) so a selected NaN yields NaN (reduce_norm_max.cpp:143).
  const RowValue rawSigns = appendNode(graph, "sign", {rows});
  const RowValue nanMask = appendNode(graph, "not_equals", {rows, rows});
  const RowValue signs = appendNode(graph, "Where", {nanMask, rows, rawSigns});
  const RowValue signedGrad = appendNode(graph, "multiply", {gradRows, signs});
  const RowValue zero = appendNode(graph, "zeros_as", {signedGrad});
  const RowValue scatter = appendNode(graph, "Where", {picked, signedGrad, zero});
  const RowValue back =
      appendNode(graph, "reshape", {scatter}, {ArgBinding::axisSet(dims, AxisSetForm::PERMUTED_DIMS, 0)});
  graph.nodes.push_back({"transpose",
                         {back},
                         RowValue::output(0),
                         {ArgBinding::axisSet(dims, AxisSetForm::INVERSE_PERMUTE_TO_END, 0)},
                         {},
                         {}});
  graph.operandExtent = axesInput ? &reduceBpAxesInputExtent : &reduceBpExtent;
  return graph;
}

// A bias-corrected alternative, sampled at its own flag: (keepDims, biasCorrected) through the tArg form native reads
// when no bArg is passed.
RowGraph biasCorrectedAlternative(RowGraph graph, std::vector<std::vector<int64_t>> sampleShapes, double keepDims) {
  graph.sampleInputShapes = std::move(sampleShapes);
  graph.sampleTArgs = {keepDims, 1.0};
  return graph;
}

// A REDUCTION gradient row over a composite: two inputs (x, gradO), the iArg dims {0, 2} of a rank-3 sample, the
// category trait every reduce _bp descriptor states (OP_TRAIT_REDUCTION). Signature-less: .dtypes() is the sweep set,
// not admission (ADR-0203 section 8).
KernelSpecBuilder reduceBpRow(const char* name, std::vector<std::vector<int64_t>> sampleShapes) {
  KernelSpecBuilder builder(name);
  builder.category(KernelCategory::REDUCTION)
      .traits(kernelCategoryTrait(KernelCategory::REDUCTION))
      .dtypes(KDT_COMMON_TYPES)
      .inputs(2)
      .iArgDefault("dim0", 0, 0)
      .iArgDefault("dim1", 1, 2)
      .sampleInputShapes(std::move(sampleShapes));
  return builder;
}

}  // namespace

bool registerRBRows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;

  // The samples reduce dims {0, 2} of a [2, 3, 4] input. reduce_norm2_bp, reduce_stdev_bp and reduce_norm_max_bp
  // default keepDims to false, so their gradO is the squeezed [3]; reduce_variance_bp defaults it to true, so its
  // gradO is the keepDims [1, 3, 1] (a squeezed [3] would broadcast against the trailing 4, which native refuses).
  // Each guard is the one its op's translation unit uses.
#if NOT_EXCLUDED(OP_reduce_norm2_bp)
  {
    static const RowGraph graph = buildReduceNorm2BpGraph(false);
    static const RowGraph axesGraph = buildReduceNorm2BpGraph(true);
    require(reduceBpRow("reduce_norm2_bp", {{2, 3, 4}, {3}})
                .notes("gradI = (x / norm2_R(x)) * gradO (reduce_norm2.cpp:108-158), a composite of reduce_norm2, "
                       "divide, reshapeas and multiply; one floating type for x, gradO and gradI")
                .composite(&graph)
                .compositeAlternatives({&axesGraph})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_reduce_variance)
  {
    static const RowGraph graph = buildReduceVarianceBpGraph(false, false);
    static const RowGraph corrected =
        biasCorrectedAlternative(buildReduceVarianceBpGraph(true, false), {{2, 3, 4}, {1, 3, 1}}, 1.0);
    static const RowGraph axesGraph = buildReduceVarianceBpGraph(false, true);
    static const RowGraph axesCorrected =
        biasCorrectedAlternative(buildReduceVarianceBpGraph(true, true), {{2, 3, 4}, {1, 3, 1}, {2}}, 1.0);
    require(reduceBpRow("reduce_variance_bp", {{2, 3, 4}, {1, 3, 1}})
                .notes("gradI = ((x - mean_R(x)) * T(2.0f / N')) * gradO, N' = N, or N - 1 when biasCorrected "
                       "(reduceVariance.cpp:120-189); the count is exact in FLOAT32 (N <= 2^24)")
                .composite(&graph)
                .compositeAlternatives({&corrected, &axesGraph, &axesCorrected})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_reduce_stdev)
  {
    static const RowGraph graph = buildReduceStdevBpGraph(false, false);
    static const RowGraph corrected =
        biasCorrectedAlternative(buildReduceStdevBpGraph(true, false), {{2, 3, 4}, {3}}, 0.0);
    static const RowGraph axesGraph = buildReduceStdevBpGraph(false, true);
    static const RowGraph axesCorrected =
        biasCorrectedAlternative(buildReduceStdevBpGraph(true, true), {{2, 3, 4}, {3}, {2}}, 0.0);
    require(reduceBpRow("reduce_stdev_bp", {{2, 3, 4}, {3}})
                .notes("gradI = divide_no_nan(x - mean_R(x), stdev_R(x) * T(N')) * gradO, N' = N, or N - 1 when "
                       "biasCorrected (reduceStDev.cpp:126-205); the count is exact in FLOAT32 (N <= 2^24)")
                .composite(&graph)
                .compositeAlternatives({&corrected, &axesGraph, &axesCorrected})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_reduce_norm_max)
  {
    static const RowGraph graph = buildReduceNormMaxBpGraph(false);
    static const RowGraph axesGraph = buildReduceNormMaxBpGraph(true);
    require(reduceBpRow("reduce_norm_max_bp", {{2, 3, 4}, {3}})
                .notes("gradI = gradO * Sign(x) at each tensor's IndexAbsoluteMax (first NaN, else first largest "
                       "magnitude), +0 elsewhere (reduce_norm_max.cpp:110-188)")
                .composite(&graph)
                .compositeAlternatives({&axesGraph})
                .registerSpec(&rowErr));
  }
#endif
  return ok;
}

}  // namespace kernelspec
}  // namespace sd
