/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch N1: normalization (batchnorm, layernorm, groupnorm, lrn, ...)
// -- NormExpansion passes plus epilogue; backward via the NormContract bp
// passes. See KernelSpecBatchRows.h.
//
// Rows registered here: RowGraph composites (ADR-0184 decision 3) of existing rows, node for node native's own steps,
// each graph's operandExtent rule stating the calls it is exact for (one non-FP8 floating type; native's REQUIREd
// extents) and every other call declining, so native runs it. Admission is the descriptors' (ADR-0203 section 8).
//   group_norm (generic/nn/llm_norm_moe_ops.cpp:43-115). x [N, C, *spatial] of rank 2..4; iArg 0 numGroups G
//     (default 32, C % G == 0); tArg 0 eps (default 1e-5). Native regroups to [N, G, C/G, *spatial] (:60-76) and stores
//     every intermediate in the input type: mean = reduce::Mean over axes >= 2, centered = x - mean, var =
//     reduce::Mean(centered * centered), var + eps, sqrt, centered / that, a reshape back (:78-98). The graph is those
//     nodes: reshape (C / G an exactQuotient ARITH binding), reduce_mean, subtract, multiply, reduce_mean, add_scalar,
//     sqrt, divide, reshape -- the regroup reshape makes the normalized slice an axis set, so no NormExpansion,
//     NormArgConvention or NormRegionKind is involved. NORMALIZATION: the descriptor states OP_TRAIT_NORMALIZATION
//     (:111). One graph per rank (a fixed-range SHAPE binding per extent).
//   standardize (generic/transforms/standardize.cpp:37-97). (x - mean) / stdev' over the iArg axes, stdev the
//     uncorrected standard deviation with a zero (|s| <= 1e-6) replaced by 1 (CompareAndSetTransform {0, 1, 1e-6, 0}).
//     The axes-input form declines. NORMALIZATION (:96).
//   sufficient_statistics (generic/linalg/sufficient_statistics.cpp:31-92). Over the axes input 1 holds (read by
//     value): count = the reduced element count in x's type (a reduce_sum of ones over the axes, then a reduce_max to
//     the scalar: the exact integer rounded once into x's type, as NDArrayFactory::create rounds it), sum =
//     reduce_sum, squares = reduce_sqnorm. The fourth (shift) output a tArg adds declines. REDUCTION (:72).
//   standardize_bp (generic/transforms/standardize.cpp:99-201), the two-input form (x, dL/dz) with the iArg axes.
//     Native's own steps (:129-182): divisor = the uncorrected stdev with a zero replaced by 1 (as standardize), out =
//     dL/dz / divisor, out += reduce_mean_bp(x, -sum(out)), out += reduce_stdev_bp(x, sum((mean - x) * dL/dz /
//     divisor^2)), then ReplaceNans 0. reduce_mean_bp and reduce_stdev_bp are row nodes (each its own registered row),
//     called with the keepDims gradient native passes them. x, dL/dz and dL/dx of one floating type; the axes-input form
//     declines. NORMALIZATION: the descriptor states NORMALIZATION | FULLY_WRITING | BACKWARD, as layer_norm_bp's and
//     batchnorm_bp's do.
//   clip_by_global_norm (generic/transforms/clip_by_global_norm.cpp:33-68; clipByGlobalNorm in helpers/cpu/clip.cpp
//     and helpers/cuda/clip.cu), one array: z = x in its output's type, gn = sqrt(double(norm2(z)) ^ 2) in DOUBLE, output
//     1 = gn in its own type, and output 0 = z * T(clip / gn) unless gn <= clip (a Where on less_equal keeps z there, so
//     a NaN gn scales, as native's `if (gn <= clip) return` does not return). FUSED_LLM with FULLY_WRITING, as the
//     clipbynorm row (KernelSpecOpTable.cpp). Several arrays (a joint norm) decline.
//   fused_batch_norm (generic/nn/fusedBatchNorm.cpp:33-210), one graph per (dataFormat, isTraining). Every input is cast
//     to the outputs' type (setValueInputs, ADR-0131); x (C order) with the channels last -- a permute for NCHW -- is
//     viewed as [restSize, C]. Training (3 inputs): mean = reduce_sum * T(1 / restSize), variance = reduce_sum(pow(x -
//     mean, 2)) * T(1 / restSize), batchVar = variance * T(restSize / max(restSize - 1, 1)), each factor formed in DOUBLE
//     from an exact DOUBLE count as native's double arithmetic (:107-141). Inference (5 inputs) reads mean and variance
//     and writes 0 to outputs 1 and 2. Both: ((x - mean) * (RSqrt(variance + T(eps)) * scale)) + offset with eps =
//     max(tArg 0, 1.001e-5), else 0.001 (:100-156), then the reshape (and the NCHW permute) back. NORMALIZATION (:36).
//     FP8 outputs (WIDEN_COMPUTE) decline. The blockers this note used to list (argument ABI, statistics outputs, mode,
//     the RSqrt association) were those of a NormProgram, which a RowGraph composite is not.
//
// lrn, lrn_bp -- status only; both rows exist (KernelSpecPilots.cpp, the `lrn` and
// `lrn_bp` KernelSpecBuilder blocks) and nothing is registered or edited here:
//   Each now has a WINDOWED normalization program (NormProgram::windowed;
//   lrnProgram() and lrnBpProgram(), NormContract.cpp), so the earlier ruling
//   that normProgramOf returns the empty program for LRN and LRN_BP is retired:
//   a plain ReducePass folds the whole normalized axis and cannot state a sliding
//   window, so the program states the window as the primitive instead -- every
//   position folds its own clipped window in ascending order (the window is
//   NormContract::windowBefore() / windowAfter(), from NormArgConvention::
//   LRN_WINDOW), and lrn_bp adds a staged term folded over the mirrored window.
//   The streamed lanes run it as two window stages (normStagesOf,
//   admitNormWindowStage, NormStageTemplates.h); a whole-space lane declines it
//   with the exact missing primitive (admitNorm). projectLocalResponseRegion
//   still projects the vendor LOCAL_RESPONSE region from NormContract::args and
//   never reads the program.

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

// A storage the composites state: floating, and not FP8 (whose calls run native's FP8 legalization).
bool n1CompositeFloat(DataType type) {
  return DataTypeUtils::isR(type) && type != DataType::FLOAT8 && type != DataType::FLOAT8_E5M2;
}

RowValue n1AppendNode(RowGraph& graph, const char* row, std::vector<RowValue> operands,
                      std::vector<ArgBinding> iArgs = {}, std::vector<ArgBinding> tArgs = {},
                      std::vector<ArgBinding> bArgs = {}) {
  const RowValue result = RowValue::node(static_cast<int>(graph.nodes.size()));
  graph.nodes.push_back({row, std::move(operands), result, std::move(iArgs), std::move(tArgs), std::move(bArgs)});
  return result;
}

void n1AppendResult(RowGraph& graph, const char* row, std::vector<RowValue> operands, RowValue result,
                    std::vector<ArgBinding> iArgs = {}, std::vector<ArgBinding> tArgs = {},
                    std::vector<ArgBinding> bArgs = {}) {
  graph.nodes.push_back({row, std::move(operands), result, std::move(iArgs), std::move(tArgs), std::move(bArgs)});
}

ArgBinding n1KeepDims(bool keep) { return ArgBinding::literalBoolArg(keep); }

// ---- group_norm --------------------------------------------------------------------------------------------------

constexpr LongType kGroupNormDefaultGroups = 32;
constexpr double kGroupNormDefaultEps = 1e-5;

// x and the output of one floating type, at the graph's rank; native's group count rule (G > 0, C % G == 0) and its
// early return on an empty input (no write).
template <int kRank>
std::string groupNormExtent(const OperandExtentCall& call) {
  if (call.inputShapes.size() != 1) return "group_norm wires x alone";
  const std::vector<LongType>& x = call.inputShapes[0];
  if (static_cast<int>(x.size()) != kRank) return "another rank, which another graph states";
  const DataType storage = call.inputType(0);
  if (!n1CompositeFloat(storage) || call.outputType(0) != storage)
    return "the composite states one floating (non-FP8) type for x and the output";
  if (OperandExtentCall::shapeLength(x) == 0) return "an empty x, where native writes nothing";
  const LongType groups = call.iArg(0, kGroupNormDefaultGroups);
  if (groups <= 0 || x[1] % groups != 0) return "a group count that does not divide the channels, which native REQUIREs";
  return std::string();
}

//   node 0: grouped  = reshape(x, [N, G, C / G, *spatial])
//   node 1: mean     = reduce_mean(grouped, axes >= 2, keepDims)
//   node 2: centered = grouped - mean
//   node 3: squared  = centered * centered
//   node 4: variance = reduce_mean(squared, axes >= 2, keepDims)
//   node 5: shifted  = variance + eps
//   node 6: deviation = sqrt(shifted)
//   node 7: normalized = centered / deviation
//   out 0:  reshape(normalized, x's shape)
RowGraph buildGroupNormGraph(int rank, OperandExtentCheck extent) {
  RowGraph graph;
  graph.opLabel = "group_norm";
  graph.realInputs = 1;
  graph.realOutputs = 1;
  graph.rank = rank;
  const ArgBinding groups = ArgBinding::parentIArg(0, kGroupNormDefaultGroups);
  std::vector<ArgBinding> groupedDims = {ArgBinding::shapeOfInput(0, 0, 1), groups,
                                         ArgBinding::exactQuotient(ArgBinding::shapeOfInput(0, 1, 2), groups)};
  for (int d = 2; d < rank; ++d) groupedDims.push_back(ArgBinding::shapeOfInput(0, d, d + 1));
  std::vector<ArgBinding> axes;
  for (int d = 2; d <= rank; ++d) axes.push_back(ArgBinding::literal(static_cast<LongType>(d)));
  const RowValue grouped = n1AppendNode(graph, "reshape", {RowValue::input(0)}, std::move(groupedDims));
  const RowValue mean = n1AppendNode(graph, "reduce_mean", {grouped}, axes, {}, {n1KeepDims(true)});
  const RowValue centered = n1AppendNode(graph, "subtract", {grouped, mean});
  const RowValue squared = n1AppendNode(graph, "multiply", {centered, centered});
  const RowValue variance = n1AppendNode(graph, "reduce_mean", {squared}, axes, {}, {n1KeepDims(true)});
  const RowValue shifted =
      n1AppendNode(graph, "add_scalar", {variance}, {}, {ArgBinding::parentTArg(0, kGroupNormDefaultEps)});
  const RowValue deviation = n1AppendNode(graph, "sqrt", {shifted});
  const RowValue normalized = n1AppendNode(graph, "divide", {centered, deviation});
  n1AppendResult(graph, "reshape", {normalized}, RowValue::output(0), {ArgBinding::dimsOfOutput(0)});
  graph.operandExtent = extent;
  return graph;
}

RowGraph n1WithSample(RowGraph graph, std::vector<std::vector<int64_t>> shapes,
                      std::vector<std::pair<int, LongType>> iArgs) {
  graph.sampleInputShapes = std::move(shapes);
  graph.sampleIArgs = std::move(iArgs);
  return graph;
}

// ---- standardize -------------------------------------------------------------------------------------------------

// x and the output of one floating type; the axes as iArgs (the axes-input form declines); a non-empty x (native
// returns on an empty one before any write).
std::string standardizeExtent(const OperandExtentCall& call) {
  if (call.inputShapes.size() != 1) return "the axes as an input, which the composite (axes as iArgs) does not state";
  const std::vector<LongType>& x = call.inputShapes[0];
  const DataType storage = call.inputType(0);
  if (!n1CompositeFloat(storage) || call.outputType(0) != storage)
    return "the composite states one floating (non-FP8) type for x and the output";
  if (x.empty()) return "a rank-0 x, which has no axis to standardize over";
  if (OperandExtentCall::shapeLength(x) == 0) return "an empty x, where native writes nothing";
  if (call.numIArgs == 0) return "no axis, which native REQUIREs";
  return std::string();
}

//   node 0: mean      = reduce_mean(x, axes, keepDims)
//   node 1: deviation = reduce_stdev(x, axes, keepDims, uncorrected)
//   node 2: divisor   = CompareAndSetTransform(deviation; compare 0, set 1, eps 1e-6, mode 0 |v - 0| <= eps)
//   node 3: centered  = x - mean
//   out 0:  centered / divisor
RowGraph buildStandardizeGraph() {
  RowGraph graph;
  graph.opLabel = "standardize";
  graph.realInputs = 1;
  graph.realOutputs = 1;
  graph.rank = -1;
  const ArgBinding axes =
      ArgBinding::axisSet(AxisSetSource::iArgsFrom(0, AxisSetSource::WhenEmpty::DECLINE), AxisSetForm::AXES, 0);
  const RowValue mean = n1AppendNode(graph, "reduce_mean", {RowValue::input(0)}, {axes}, {}, {n1KeepDims(true)});
  const RowValue deviation = n1AppendNode(graph, "reduce_stdev", {RowValue::input(0)}, {axes}, {},
                                          {n1KeepDims(true), ArgBinding::literalBoolArg(false)});
  const RowValue divisor =
      n1AppendNode(graph, "transform_same/CompareAndSetTransform", {deviation}, {},
                   {ArgBinding::literal(0.0), ArgBinding::literal(1.0), ArgBinding::literal(1e-6), ArgBinding::literal(0.0)});
  const RowValue centered = n1AppendNode(graph, "subtract", {RowValue::input(0), mean});
  n1AppendResult(graph, "divide", {centered, divisor}, RowValue::output(0));
  graph.operandExtent = &standardizeExtent;
  return graph;
}

// ---- sufficient_statistics ---------------------------------------------------------------------------------------

// x and the three outputs of one floating type, the axes input read by value; the shift output a tArg adds declines.
std::string sufficientStatisticsExtent(const OperandExtentCall& call) {
  if (call.inputShapes.size() != 2) return "sufficient_statistics wires x and the axes";
  const std::vector<LongType>& x = call.inputShapes[0];
  if (call.hasTArg(0)) return "a shift (tArg 0) and its fourth output, which the composite does not state";
  const DataType storage = call.inputType(0);
  if (!n1CompositeFloat(storage) || call.outputType(0) != storage || call.outputType(1) != storage ||
      call.outputType(2) != storage)
    return "the composite states one floating (non-FP8) type for x and the three outputs";
  if (x.empty()) return "a rank-0 x, which has no axis to reduce";
  if (OperandExtentCall::shapeLength(x) == 0) return "an empty x, whose count native divides by an empty sum";
  return std::string();
}

//   node 0: ones   = ones_as(x)
//   node 1: counts = reduce_sum(ones, axes)       (the reduced count at every kept position, rounded once into x's type)
//   out 0:  count  = reduce_max(counts)           (that one value as the scalar)
//   out 1:  sum    = reduce_sum(x, axes)
//   out 2:  squares = reduce_sqnorm(x, axes)
RowGraph buildSufficientStatisticsGraph() {
  RowGraph graph;
  graph.opLabel = "sufficient_statistics";
  graph.realInputs = 2;
  graph.realOutputs = 3;
  graph.rank = -1;
  graph.anyRankInputs = {1};
  const ArgBinding axes =
      ArgBinding::axisSet(AxisSetSource::valuesOfInput(1, AxisSetSource::WhenEmpty::DECLINE), AxisSetForm::AXES, 0);
  const RowValue ones = n1AppendNode(graph, "ones_as", {RowValue::input(0)});
  const RowValue counts = n1AppendNode(graph, "reduce_sum", {ones}, {axes}, {}, {n1KeepDims(false)});
  n1AppendResult(graph, "reduce_max", {counts}, RowValue::output(0), {}, {}, {n1KeepDims(false)});
  n1AppendResult(graph, "reduce_sum", {RowValue::input(0)}, RowValue::output(1), {axes}, {}, {n1KeepDims(false)});
  n1AppendResult(graph, "reduce_sqnorm", {RowValue::input(0)}, RowValue::output(2), {axes}, {}, {n1KeepDims(false)});
  graph.operandExtent = &sufficientStatisticsExtent;
  return graph;
}

ArgBinding n1Type(DataType type) { return ArgBinding::literal(static_cast<LongType>(type)); }

// The largest count FLOAT32 holds exactly (reduce_stdev_bp's count node, KernelSpecRowsRB.cpp).
constexpr LongType kN1ExactFloatCount = 16777216;

// ---- standardize_bp ----------------------------------------------------------------------------------------------

// x, dL/dz and dL/dx of one floating type and one shape; the axes as iArgs (the axes-input form declines), in range and
// distinct; a non-empty x (native returns on an empty one before any write); a reduced extent reduce_stdev_bp's FLOAT32
// count holds exactly.
std::string standardizeBpExtent(const OperandExtentCall& call) {
  if (call.inputShapes.size() != 2) return "the axes as an input, which the composite (axes as iArgs) does not state";
  const std::vector<LongType>& x = call.inputShapes[0];
  const DataType storage = call.inputType(0);
  if (!n1CompositeFloat(storage) || call.inputType(1) != storage || call.outputType(0) != storage)
    return "the composite states one floating (non-FP8) type for x, dL/dz and dL/dx";
  if (call.inputShapes[1] != x) return "a gradient shaped unlike x, which native broadcasts as it is";
  if (x.empty()) return "a rank-0 x, which has no axis to standardize over";
  if (OperandExtentCall::shapeLength(x) == 0) return "an empty x, where native writes nothing";
  if (call.numIArgs == 0) return "no axis, which native REQUIREs";
  const int rank = static_cast<int>(x.size());
  std::vector<bool> reduced(x.size(), false);
  LongType reducedCount = 1;
  for (int a = 0; a < call.numIArgs; ++a) {
    const LongType dim = call.iArgs[a];
    if (dim < -rank || dim >= rank) return "an axis outside [-rank, rank), which native REQUIREs against";
    const size_t axis = static_cast<size_t>(dim < 0 ? dim + rank : dim);
    if (reduced[axis]) return "a repeated axis, which the composite does not state";
    reduced[axis] = true;
    reducedCount *= x[axis];
  }
  if (reducedCount > kN1ExactFloatCount) return "a reduced extent past 2^24, which reduce_stdev_bp's count declines";
  return std::string();
}

//   node 0:  mean      = reduce_mean(x, axes, keepDims)
//   node 1:  deviation = reduce_stdev(x, axes, keepDims, uncorrected)
//   node 2:  divisor   = CompareAndSetTransform(deviation; 0 -> 1 where |v| <= 1e-6)
//   node 3:  scaled    = dL/dz / divisor
//   node 4-5: meanGrad = -reduce_sum(scaled, axes, keepDims)
//   node 6:  viaMean   = reduce_mean_bp(x, meanGrad, axes, keepDims)
//   node 7:  withMean  = scaled + viaMean
//   node 8-12: ratioSum = reduce_sum((mean - x) * dL/dz / (divisor * divisor), axes, keepDims)
//   node 13-20: viaDeviation = divide_no_nan(x - mean, deviation * T(N)) * ratioSum
//               (inlined reduce_stdev_bp: a row-call part cannot nest another RowGraph composite)
//   node 21: total     = withMean + viaDeviation
//   out 0:   ReplaceNans(total, 0)
RowGraph buildStandardizeBpGraph() {
  RowGraph graph;
  graph.opLabel = "standardize_bp";
  graph.realInputs = 2;
  graph.realOutputs = 1;
  graph.rank = -1;
  const ArgBinding axes =
      ArgBinding::axisSet(AxisSetSource::iArgsFrom(0, AxisSetSource::WhenEmpty::DECLINE), AxisSetForm::AXES, 0);
  const ArgBinding keep = n1KeepDims(true);
  const ArgBinding uncorrected = ArgBinding::literalBoolArg(false);
  const RowValue x = RowValue::input(0);
  const RowValue gradient = RowValue::input(1);
  const RowValue mean = n1AppendNode(graph, "reduce_mean", {x}, {axes}, {}, {keep});
  const RowValue deviation = n1AppendNode(graph, "reduce_stdev", {x}, {axes}, {}, {keep, uncorrected});
  const RowValue divisor =
      n1AppendNode(graph, "transform_same/CompareAndSetTransform", {deviation}, {},
                   {ArgBinding::literal(0.0), ArgBinding::literal(1.0), ArgBinding::literal(1e-6), ArgBinding::literal(0.0)});
  const RowValue scaled = n1AppendNode(graph, "divide", {gradient, divisor});
  const RowValue scaledSum = n1AppendNode(graph, "reduce_sum", {scaled}, {axes}, {}, {keep});
  const RowValue meanGrad = n1AppendNode(graph, "neg", {scaledSum});
  const RowValue viaMean = n1AppendNode(graph, "reduce_mean_bp", {x, meanGrad}, {axes}, {}, {keep});
  const RowValue withMean = n1AppendNode(graph, "add", {scaled, viaMean});
  const RowValue offset = n1AppendNode(graph, "subtract", {mean, x});
  const RowValue weighted = n1AppendNode(graph, "multiply", {offset, gradient});
  const RowValue squared = n1AppendNode(graph, "multiply", {divisor, divisor});
  const RowValue ratio = n1AppendNode(graph, "divide", {weighted, squared});
  const RowValue ratioSum = n1AppendNode(graph, "reduce_sum", {ratio}, {axes}, {}, {keep});
  const RowValue centered = n1AppendNode(graph, "subtract", {x, mean});
  const RowValue ones = n1AppendNode(graph, "ones_as", {x});
  const RowValue onesF =
      n1AppendNode(graph, "cast", {ones}, {ArgBinding::literal(static_cast<LongType>(DataType::FLOAT32))});
  const RowValue count = n1AppendNode(graph, "reduce_sum", {onesF}, {axes}, {}, {keep});
  const RowValue countT = n1AppendNode(graph, "cast", {count}, {ArgBinding::typeOfOutput(0)});
  const RowValue denominator = n1AppendNode(graph, "multiply", {deviation, countT});
  const RowValue quotient = n1AppendNode(graph, "divide_no_nan", {centered, denominator});
  const RowValue viaDeviation = n1AppendNode(graph, "multiply", {quotient, ratioSum});
  const RowValue total = n1AppendNode(graph, "add", {withMean, viaDeviation});
  n1AppendResult(graph, "scalar/ReplaceNans", {total}, RowValue::output(0), {}, {ArgBinding::literal(0.0)});
  graph.operandExtent = &standardizeBpExtent;
  return graph;
}

// ---- clip_by_global_norm -----------------------------------------------------------------------------------------

// One array (the joint norm of several declines), a clip norm, an input native converts into its output's type (not a
// string, not FP8), floating non-FP8 outputs (an FP8 one runs native's FP8 legalization) and a non-empty input.
std::string clipByGlobalNormExtent(const OperandExtentCall& call) {
  if (call.inputShapes.size() != 1) return "several arrays, whose joint norm the one-array composite does not state";
  if (!call.hasTArg(0)) return "no clip norm (tArg 0), which native requires";
  const DataType input = call.inputType(0);
  if (input == DataType::UNKNOWN || DataTypeUtils::isS(input) || input == DataType::FLOAT8 ||
      input == DataType::FLOAT8_E5M2)
    return "a string or FP8 input, which the composite's cast does not state";
  if (!n1CompositeFloat(call.outputType(0)) || !n1CompositeFloat(call.outputType(1)))
    return "an FP8 output, which native's FP8 legalization computes in FLOAT32";
  if (OperandExtentCall::shapeLength(call.inputShapes[0]) == 0) return "an empty input, whose norm the composite does not state";
  return std::string();
}

//   node 0:  z     = cast(x, output 0's type)                (native's output->assign(input))
//   node 1:  norm  = reduce_norm2(z)                          (reduceNumber(Norm2), in z's type)
//   node 2-4: gn   = sqrt(double(norm) * double(norm))        (sumOfSquares and sd_sqrt<double, double>)
//   out 1:   cast(gn, output 1's type)                        (outputs[n]->p(0, globalNorm))
//   node 5-6: clip = set_scalar(zeros_as(gn), tArg 0)         (DOUBLE)
//   node 7-9: scaled = z * T(clip / gn)                       (applyScalar(Multiply, factor): factor in T)
//   node 10: kept  = gn <= clip
//   out 0:   Where(kept, z, scaled)
RowGraph buildClipByGlobalNormGraph() {
  RowGraph graph;
  graph.opLabel = "clip_by_global_norm";
  graph.realInputs = 1;
  graph.realOutputs = 2;
  graph.rank = -1;
  const ArgBinding storage = ArgBinding::typeOfOutput(0);
  const RowValue z = n1AppendNode(graph, "cast", {RowValue::input(0)}, {storage});
  const RowValue norm = n1AppendNode(graph, "reduce_norm2", {z}, {}, {}, {n1KeepDims(false)});
  const RowValue normD = n1AppendNode(graph, "cast", {norm}, {n1Type(DataType::DOUBLE)});
  const RowValue sumOfSquares = n1AppendNode(graph, "multiply", {normD, normD});
  const RowValue globalNorm = n1AppendNode(graph, "sqrt", {sumOfSquares});
  n1AppendResult(graph, "cast", {globalNorm}, RowValue::output(1), {ArgBinding::typeOfOutput(1)});
  const RowValue zero = n1AppendNode(graph, "zeros_as", {globalNorm});
  const RowValue clip = n1AppendNode(graph, "set_scalar", {zero}, {}, {ArgBinding::parentTArg(0, 0.0)});
  const RowValue factorD = n1AppendNode(graph, "divide", {clip, globalNorm});
  const RowValue factor = n1AppendNode(graph, "cast", {factorD}, {storage});
  const RowValue scaled = n1AppendNode(graph, "multiply", {z, factor});
  const RowValue kept = n1AppendNode(graph, "less_equal", {globalNorm, clip});
  n1AppendResult(graph, "Where", {kept, z, scaled}, RowValue::output(0));
  graph.operandExtent = &clipByGlobalNormExtent;
  return graph;
}

// ---- fused_batch_norm --------------------------------------------------------------------------------------------

// native's INT_ARG(0) / INT_ARG(1) read as bools.
bool n1IArgSet(const OperandExtentCall& call, int index) { return call.iArg(index, 0) != 0; }

// The graph's (dataFormat, isTraining) and its operand count (3 in training, 5 in inference); both iArgs given; inputs
// native converts into the outputs' type (not strings, not FP8); the three outputs of one floating non-FP8 type; a
// non-empty C-order rank-4 x (native's [restSize, C] view and the reshape back are C-order reads there); every [C]
// operand of native's REQUIREd extent; restSize within native's int.
template <bool kNchw, bool kTraining>
std::string fusedBatchNormExtent(const OperandExtentCall& call) {
  const size_t wired = kTraining ? 3 : 5;
  if (call.numIArgs < 2) return "dataFormat and isTraining not both given, which native reads as iArgs 0 and 1";
  if (n1IArgSet(call, 0) != kNchw) return "another data format, which another graph states";
  if (n1IArgSet(call, 1) != kTraining) return "another mode, which another graph states";
  if (call.inputShapes.size() != wired)
    return kTraining ? "a training call wiring more than x, scale and offset"
                     : "an inference call without the mean and variance inputs";
  for (size_t i = 0; i < wired; ++i) {
    const DataType type = call.inputType(static_cast<int>(i));
    if (type == DataType::UNKNOWN || DataTypeUtils::isS(type) || type == DataType::FLOAT8 ||
        type == DataType::FLOAT8_E5M2)
      return "a string or FP8 input, which the composite's cast does not state";
  }
  const DataType storage = call.outputType(0);
  if (!n1CompositeFloat(storage) || !n1CompositeFloat(call.outputType(1)) || !n1CompositeFloat(call.outputType(2)))
    return "the composite states floating (non-FP8) types for the three outputs";
  const std::vector<LongType>& x = call.inputShapes[0];
  if (x.size() != 4) return "an x of rank other than 4, which native REQUIREs against";
  if (OperandExtentCall::shapeLength(x) == 0) return "an empty x, whose statistics hold no element";
  if (call.inputOrder(0) != 'c') return "an x outside C order, whose [restSize, C] copy native takes in x's own order";
  const LongType channels = kNchw ? x[1] : x[3];
  for (size_t i = 1; i < wired; ++i)
    if (call.inputShapes[i] != std::vector<LongType>{channels})
      return "a scale, offset, mean or variance other than [C], which native REQUIREs against";
  if (OperandExtentCall::shapeLength(x) / channels > 2147483647LL) return "a restSize past native's int";
  return std::string();
}

//   nodes:  x, scale, offset (and mean, variance) cast to the outputs' type
//           rows = reshape(x (NCHW: permute {0, 2, 3, 1}), [restSize, C])
//   train:  count = reduce_sum(DOUBLE ones, axis 0); inverse = T(1 / count)
//           mean = reduce_sum(rows, axis 0) * inverse                     -> out 1 (identity)
//           variance = reduce_sum(pow(rows - mean, 2), axis 0) * inverse
//           out 2 = variance * T(count / (count > 1 ? count - 1 : 1))
//   infer:  out 1 = zeros_as(mean), out 2 = zeros_as(variance)
//   both:   eps = T(max(tArg 0 default 0.001, 1.001e-5)) in DOUBLE
//           y = ((rows - mean) * (RSqrt(variance + eps) * scale)) + offset
//           out 0 = reshape(y, x's shape) (NCHW: reshape to [N, H, W, C], permute {0, 3, 1, 2})
template <bool kNchw, bool kTraining>
RowGraph buildFusedBatchNormGraph() {
  RowGraph graph;
  graph.opLabel = "fused_batch_norm";
  graph.realInputs = kTraining ? 3 : 5;
  graph.realOutputs = 3;
  graph.rank = 4;
  if (kTraining)
    graph.inputRanks = {4, 1, 1};
  else
    graph.inputRanks = {4, 1, 1, 1, 1};
  const ArgBinding storage = ArgBinding::typeOfOutput(0);
  const ArgBinding asDouble = n1Type(DataType::DOUBLE);
  const ArgBinding axis0 = ArgBinding::literal(static_cast<LongType>(0));
  const ArgBinding channels = ArgBinding::shapeOfInput(0, kNchw ? 1 : 3, kNchw ? 2 : 4);
  const ArgBinding restSize = ArgBinding::exactQuotient(ArgBinding::shapeOfInput(0, 0, 4), channels);
  const RowValue x = n1AppendNode(graph, "cast", {RowValue::input(0)}, {storage});
  const RowValue scale = n1AppendNode(graph, "cast", {RowValue::input(1)}, {storage});
  const RowValue offset = n1AppendNode(graph, "cast", {RowValue::input(2)}, {storage});
  RowValue channelsLast = x;
  if (kNchw)
    channelsLast = n1AppendNode(graph, "permute", {x},
                                {ArgBinding::literal(static_cast<LongType>(0)), ArgBinding::literal(static_cast<LongType>(2)),
                                 ArgBinding::literal(static_cast<LongType>(3)), ArgBinding::literal(static_cast<LongType>(1))});
  const RowValue rows = n1AppendNode(graph, "reshape", {channelsLast}, {restSize, channels});
  RowValue mean = rows;
  RowValue variance = rows;
  if (kTraining) {
    const RowValue ones = n1AppendNode(graph, "ones_as", {rows});
    const RowValue onesD = n1AppendNode(graph, "cast", {ones}, {asDouble});
    const RowValue count = n1AppendNode(graph, "reduce_sum", {onesD}, {axis0}, {}, {n1KeepDims(false)});
    const RowValue unit = n1AppendNode(graph, "ones_as", {count});
    const RowValue inverseD = n1AppendNode(graph, "divide", {unit, count});
    const RowValue inverse = n1AppendNode(graph, "cast", {inverseD}, {storage});
    const RowValue sum = n1AppendNode(graph, "reduce_sum", {rows}, {axis0}, {}, {n1KeepDims(false)});
    mean = n1AppendNode(graph, "multiply", {sum, inverse});
    n1AppendResult(graph, "cast", {mean}, RowValue::output(1), {ArgBinding::typeOfOutput(1)});
    const RowValue centeredForVariance = n1AppendNode(graph, "subtract", {rows, mean});
    const RowValue squared = n1AppendNode(graph, "pow", {centeredForVariance}, {}, {ArgBinding::literal(2.0)});
    const RowValue squaredSum = n1AppendNode(graph, "reduce_sum", {squared}, {axis0}, {}, {n1KeepDims(false)});
    variance = n1AppendNode(graph, "multiply", {squaredSum, inverse});
    const RowValue above = n1AppendNode(graph, "greater", {count, unit});
    const RowValue less = n1AppendNode(graph, "subtract", {count, unit});
    const RowValue divisor = n1AppendNode(graph, "Where", {above, less, unit});
    const RowValue adjustD = n1AppendNode(graph, "divide", {count, divisor});
    const RowValue adjust = n1AppendNode(graph, "cast", {adjustD}, {storage});
    const RowValue varUnbiased = n1AppendNode(graph, "multiply", {variance, adjust});
    n1AppendResult(graph, "cast", {varUnbiased}, RowValue::output(2), {ArgBinding::typeOfOutput(2)});
  } else {
    mean = n1AppendNode(graph, "cast", {RowValue::input(3)}, {storage});
    variance = n1AppendNode(graph, "cast", {RowValue::input(4)}, {storage});
    const RowValue zeroMean = n1AppendNode(graph, "zeros_as", {mean});
    const RowValue zeroVar = n1AppendNode(graph, "zeros_as", {variance});
    n1AppendResult(graph, "cast", {zeroMean}, RowValue::output(1), {ArgBinding::typeOfOutput(1)});
    n1AppendResult(graph, "cast", {zeroVar}, RowValue::output(2), {ArgBinding::typeOfOutput(2)});
  }
  const RowValue centered = n1AppendNode(graph, "subtract", {rows, mean});
  const RowValue zeroT = n1AppendNode(graph, "zeros_as", {scale});
  const RowValue zeroD = n1AppendNode(graph, "cast", {zeroT}, {asDouble});
  const RowValue given = n1AppendNode(graph, "set_scalar", {zeroD}, {}, {ArgBinding::parentTArg(0, 0.001)});
  const RowValue floor = n1AppendNode(graph, "set_scalar", {zeroD}, {}, {ArgBinding::literal(1.001e-5)});
  const RowValue exceeds = n1AppendNode(graph, "greater", {given, floor});
  const RowValue epsD = n1AppendNode(graph, "Where", {exceeds, given, floor});
  const RowValue eps = n1AppendNode(graph, "cast", {epsD}, {storage});
  const RowValue shifted = n1AppendNode(graph, "add", {variance, eps});
  const RowValue inverseRoot = n1AppendNode(graph, "transform_float/RSqrt", {shifted});
  const RowValue factor = n1AppendNode(graph, "multiply", {inverseRoot, scale});
  const RowValue normalized = n1AppendNode(graph, "multiply", {centered, factor});
  const RowValue y = n1AppendNode(graph, "add", {normalized, offset});
  if (kNchw) {
    const RowValue back = n1AppendNode(graph, "reshape", {y},
                                       {ArgBinding::shapeOfInput(0, 0, 1), ArgBinding::shapeOfInput(0, 2, 3),
                                        ArgBinding::shapeOfInput(0, 3, 4), ArgBinding::shapeOfInput(0, 1, 2)});
    n1AppendResult(graph, "permute", {back}, RowValue::output(0),
                   {ArgBinding::literal(static_cast<LongType>(0)), ArgBinding::literal(static_cast<LongType>(3)),
                    ArgBinding::literal(static_cast<LongType>(1)), ArgBinding::literal(static_cast<LongType>(2))});
  } else {
    n1AppendResult(graph, "reshape", {y}, RowValue::output(0), {ArgBinding::dimsOfOutput(0)});
  }
  graph.operandExtent = &fusedBatchNormExtent<kNchw, kTraining>;
  return graph;
}

}  // namespace

bool registerN1Rows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;

#if NOT_EXCLUDED(OP_group_norm)
  {
    // x [2, 4, 3, 3] in 2 groups, eps 1e-5; rank 2 x [4, 6] in 3 groups and rank 3 x [2, 4, 5] in 2.
    static const RowGraph rank4 = buildGroupNormGraph(4, &groupNormExtent<4>);
    static const RowGraph rank2 = n1WithSample(buildGroupNormGraph(2, &groupNormExtent<2>), {{4, 6}}, {{0, 3}});
    static const RowGraph rank3 = n1WithSample(buildGroupNormGraph(3, &groupNormExtent<3>), {{2, 4, 5}}, {{0, 2}});
    require(KernelSpecBuilder("group_norm")
                .category(KernelCategory::NORMALIZATION)
                .traits(kernelCategoryTrait(KernelCategory::NORMALIZATION))
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(1)
                .sampleInputShapes({{2, 4, 3, 3}})
                .iArgDefault("numGroups", 0, 2)
                .sampleTArgs({1e-5})
                .notes("group_norm: (x - mean) / sqrt(var + eps) per (sample, group) of C / G channels and every "
                       "spatial position, each step stored in x's type")
                .composite(&rank4)
                .compositeAlternatives({&rank2, &rank3})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_standardize)
  {
    // x [3, 4] standardized over axis 1.
    static const RowGraph graph = buildStandardizeGraph();
    require(KernelSpecBuilder("standardize")
                .category(KernelCategory::NORMALIZATION)
                .traits(kernelCategoryTrait(KernelCategory::NORMALIZATION))
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(1)
                .sampleInputShapes({{3, 4}})
                .iArgDefault("axis0", 0, 1)
                .notes("standardize: (x - mean) / stdev over the iArg axes, the uncorrected stdev with a zero replaced "
                       "by 1")
                .composite(&graph)
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_sufficient_statistics)
  {
    // x [3, 4] over the INT64 axes {1}: count 4, sum [3], squares [3].
    static const RowGraph graph = buildSufficientStatisticsGraph();
    require(KernelSpecBuilder("sufficient_statistics")
                .category(KernelCategory::REDUCTION)
                .traits(kernelCategoryTrait(KernelCategory::REDUCTION))
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(2)
                .sampleInputShapes({{3, 4}, {1}})
                .literalIntInput(1, {1}, DataType::INT64, {1})
                .notes("sufficient_statistics: the reduced element count, the sum and the sum of squares over the axes "
                       "input 1 holds")
                .composite(&graph)
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_standardize)
  {
    // standardize_bp (transforms/standardize.cpp, under its TU's OP_standardize guard): x [3, 4] and dL/dz [3, 4] over
    // axis 1.
    static const RowGraph graph = buildStandardizeBpGraph();
    require(KernelSpecBuilder("standardize_bp")
                .category(KernelCategory::NORMALIZATION)
                .traits(kernelCategoryTrait(KernelCategory::NORMALIZATION))
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(2)
                .sampleInputShapes({{3, 4}, {3, 4}})
                .iArgDefault("axis0", 0, 1)
                .notes("standardize_bp: dL/dz / stdev' plus the reduce_mean_bp and reduce_stdev_bp terms over the iArg "
                       "axes, NaNs replaced by 0")
                .composite(&graph)
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_clip_by_global_norm)
  {
    // One [4, 8] array clipped to 0.5: its norm exceeds the clip, so it is scaled.
    static const RowGraph graph = buildClipByGlobalNormGraph();
    require(KernelSpecBuilder("clip_by_global_norm")
                .category(KernelCategory::FUSED_LLM)
                .traits(ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_COMMON_TYPES)
                .inputs(1)
                .sampleInputShapes({{4, 8}})
                .sampleTArgs({0.5})
                .notes("clip_by_global_norm (one array): z * clip / gn where gn = the DOUBLE norm exceeds the clip, gn as "
                       "the second output")
                .composite(&graph)
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_fused_batch_norm)
  {
    // Training NHWC x [2, 3, 3, 4] with scale and offset [4], iArgs {0, 1}, eps 1e-3; NCHW training x [2, 4, 3, 3]; the
    // two inference forms add mean and variance [4].
    static const RowGraph nhwcTraining = buildFusedBatchNormGraph<false, true>();
    static const RowGraph nchwTraining =
        n1WithSample(buildFusedBatchNormGraph<true, true>(), {{2, 4, 3, 3}, {4}, {4}}, {{0, 1}, {1, 1}});
    static const RowGraph nhwcInference = n1WithSample(buildFusedBatchNormGraph<false, false>(),
                                                       {{2, 3, 3, 4}, {4}, {4}, {4}, {4}}, {{0, 0}, {1, 0}});
    static const RowGraph nchwInference = n1WithSample(buildFusedBatchNormGraph<true, false>(),
                                                       {{2, 4, 3, 3}, {4}, {4}, {4}, {4}}, {{0, 1}, {1, 0}});
    require(KernelSpecBuilder("fused_batch_norm")
                .category(KernelCategory::NORMALIZATION)
                .traits(kernelCategoryTrait(KernelCategory::NORMALIZATION))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(3)
                .sampleInputShapes({{2, 3, 3, 4}, {4}, {4}})
                .iArgDefault("dataFormat", 0, 0)
                .iArgDefault("isTraining", 1, 1)
                .sampleTArgs({1e-3})
                .notes("fused_batch_norm: ((x - mean) * (RSqrt(var + eps) * scale)) + offset per channel, with the batch "
                       "mean and Bessel-corrected variance in training and zeros in inference")
                .composite(&nhwcTraining)
                .compositeAlternatives({&nchwTraining, &nhwcInference, &nchwInference})
                .registerSpec(&rowErr));
  }
#endif
  return ok;
}

}  // namespace kernelspec
}  // namespace sd
