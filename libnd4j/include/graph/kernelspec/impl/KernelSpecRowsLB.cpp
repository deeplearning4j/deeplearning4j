/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch LB: layout _bp ops -- the inverse movement of the forward layout. See KernelSpecBatchRows.h.
//
// Each row is a RowGraph composite (ADR-0184 decision 3) of existing rows, node for node native's own steps, a
// DATA_MOVEMENT row as the layout _bp rows of KernelSpecOpTable.cpp (slice_bp, strided_slice_bp, reverse_bp) are; every
// descriptor below states OP_TRAIT_DATA_MOVEMENT. Admission is the descriptors' (ADR-0203 section 8): each graph's
// operandExtent rule states the calls it is exact for -- one non-FP8 floating type for every operand it reads and
// writes (an FP8 or mixed-type call runs native's legalization or converting store) and native's REQUIREd extents --
// and every other call declines, so native runs it.
//   tile_bp, tile_to_shape_bp  dL/dx = the sum of dL/dz over the tiles (helpers/cpu/tile.cpp:63-93; tile_to_shape.cpp:
//                              84-91): dL/dz reshaped to [r_0, x_0, r_1, x_1, ...] with r_d = dz_d / x_d, reduced by
//                              reduce_sum over the r axes -- per element, native's AggregateType<T> sum over the
//                              repeats, the last repeat innermost, which is that reduce's own C-order walk.
//   concat_bp (two inputs)     dL/dx_i = the slice of dL/dz along the axis at x_i's offset (concat.cpp:522-548).
//   pad_input_bp               dL/dunpadded = the rows clamp(indices[t], 0, B * S - 1) of dL/dpadded viewed as
//                              [B * S, H] (unpad_input.cpp:463-481): a reshape, then legacy_pull_rows' TAD gather
//                              along dimension 1, whose ids are clamped into [0, TADs - 1] by the same rule.
//   dynamic_partition_bp       slice e of dL/ddata = slice position_e of partition indices[e]'s gradient, 0 for an
//                              index outside [0, P) (helpers/cpu/dynamic.cpp:41-56, :212-275): per partition p, the
//                              member mask equals(indices, p), its inclusive cumsum less one the position, a gather of
//                              the gradient's rows there and a Where into the running result. It moves values, so it
//                              states any non-string, non-FP8 type; integer indices. One graph per P <= 4.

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
bool lbCompositeFloat(DataType type) {
  return DataTypeUtils::isR(type) && type != DataType::FLOAT8 && type != DataType::FLOAT8_E5M2;
}

ArgBinding lbExtent(int input, int axis) { return ArgBinding::shapeOfInput(input, axis, axis + 1); }

ArgBinding lbLiteral(LongType value) { return ArgBinding::literal(value); }

ArgBinding lbDimsOfNode(RowValue node) {
  ArgBinding b;
  b.kind = ArgBinding::Kind::SHAPE;
  b.shapeValueNode = node.index;
  b.allDims = true;
  return b;
}

RowValue lbAppendNode(RowGraph& graph, const char* row, std::vector<RowValue> operands,
                      std::vector<ArgBinding> iArgs = {}, std::vector<ArgBinding> tArgs = {},
                      std::vector<ArgBinding> bArgs = {}) {
  const RowValue result = RowValue::node(static_cast<int>(graph.nodes.size()));
  graph.nodes.push_back({row, std::move(operands), result, std::move(iArgs), std::move(tArgs), std::move(bArgs)});
  return result;
}

void lbAppendResult(RowGraph& graph, const char* row, std::vector<RowValue> operands, RowValue result,
                    std::vector<ArgBinding> iArgs = {}, std::vector<ArgBinding> bArgs = {}) {
  graph.nodes.push_back({row, std::move(operands), result, std::move(iArgs), {}, std::move(bArgs)});
}

RowGraph lbWithSample(RowGraph graph, std::vector<std::vector<int64_t>> shapes,
                      std::vector<std::pair<int, LongType>> iArgs = {}) {
  graph.sampleInputShapes = std::move(shapes);
  graph.sampleIArgs = std::move(iArgs);
  return graph;
}

// ---- tile_bp / tile_to_shape_bp ----------------------------------------------------------------------------------

// x (read for its shape) and the gradient, one floating type with dL/dx; equal ranks; every gradient extent x's times
// a whole repeat count -- tile_bp's iArg reps (native REQUIREs gradO_d == x_d * reps_d, tile.cpp:158-160), or
// tile_to_shape's broadcast (each x extent 1 or the gradient's, NDArray::tileToShape).
std::string tileGradientRejection(const OperandExtentCall& call, int rank, bool repsFromIArgs) {
  if (call.inputShapes.size() != 2)
    return repsFromIArgs ? "the reps as an input, which the composite (reps as iArgs) does not state"
                         : "tile_to_shape_bp wires x and the gradient";
  const std::vector<LongType>& x = call.inputShapes[0];
  const std::vector<LongType>& gradient = call.inputShapes[1];
  if (static_cast<int>(x.size()) != rank || static_cast<int>(gradient.size()) != rank)
    return "another rank, which another graph states";
  const DataType storage = call.inputType(1);
  if (!lbCompositeFloat(storage) || call.inputType(0) != storage || call.outputType(0) != storage)
    return "the composite states one floating (non-FP8) type for x, the gradient and dL/dx";
  if (OperandExtentCall::shapeLength(x) == 0) return "an empty x, whose gradient holds no element";
  if (repsFromIArgs && call.numIArgs != rank) return "reps not given as one iArg per axis, which native REQUIREs";
  for (int d = 0; d < rank; ++d) {
    const size_t axis = static_cast<size_t>(d);
    if (repsFromIArgs) {
      if (gradient[axis] != x[axis] * call.iArgs[d])
        return "a gradient extent that is not x's times its rep, which native REQUIREs against";
    } else if (x[axis] != 1 && x[axis] != gradient[axis]) {
      return "an x extent that is neither 1 nor the gradient's, which tile_to_shape does not tile";
    }
  }
  return std::string();
}

template <int kRank>
std::string tileBpExtent(const OperandExtentCall& call) {
  return tileGradientRejection(call, kRank, true);
}

template <int kRank>
std::string tileToShapeBpExtent(const OperandExtentCall& call) {
  return tileGradientRejection(call, kRank, false);
}

// node 0: tiles = reshape(gradient, [r_0, x_0, ..., r_{n-1}, x_{n-1}]), r_d = gradient_d / x_d
// node 1: dL/dx = reduce_sum(tiles, {0, 2, ..., 2n - 2}, keepDims false)
RowGraph buildTileGradientGraph(const char* label, int rank, OperandExtentCheck extent) {
  RowGraph graph;
  graph.opLabel = label;
  graph.realInputs = 2;
  graph.realOutputs = 1;
  graph.rank = rank;
  std::vector<ArgBinding> split;
  std::vector<ArgBinding> repeatAxes;
  for (int d = 0; d < rank; ++d) {
    split.push_back(ArgBinding::exactQuotient(lbExtent(1, d), lbExtent(0, d)));
    split.push_back(lbExtent(0, d));
    repeatAxes.push_back(lbLiteral(2 * d));
  }
  const RowValue tiles = lbAppendNode(graph, "reshape", {RowValue::input(1)}, std::move(split));
  lbAppendResult(graph, "reduce_sum", {tiles}, RowValue::output(0), std::move(repeatAxes),
                 {ArgBinding::literalBoolArg(false)});
  graph.operandExtent = extent;
  return graph;
}

// ---- concat_bp ---------------------------------------------------------------------------------------------------

// kNumInputs forward inputs (2 or 3) and dL/dz (plus optional last axis tensor when kAxisTensor == true),
// one floating type for all of them and all gradients; native's axis normalization (negative axis + rank);
// the forward shapes concatenating to dL/dz's. When kAxisTensor == true, every non-empty concat uniquely
// determines the concat axis as the single axis where sum(x_e[d]) == gradient[d] (since all other axes
// satisfy x_e[d] == gradient[d] and x_e[d] > 0).
template <int kRank, int kAxis, int kNumInputs = 2, bool kAxisTensor = false>
std::string concatBpExtent(const OperandExtentCall& call) {
  const size_t expectedInputs = static_cast<size_t>(kNumInputs + 1 + (kAxisTensor ? 1 : 0));
  if (call.inputShapes.size() != expectedInputs) return "concat_bp arity mismatch for this variant";
  if (call.bArg(0, false) != kAxisTensor) return "concat_bp axis-source variant mismatch";
  if (!call.outputTypes || call.outputTypes->size() != static_cast<size_t>(kNumInputs))
    return "concat_bp output count mismatch for this variant";
  const std::vector<LongType>& gradient = call.inputShapes[static_cast<size_t>(kNumInputs)];
  if (static_cast<int>(gradient.size()) != kRank) return "another rank, which another graph states";
  for (int e = 0; e < kNumInputs; ++e)
    if (static_cast<int>(call.inputShapes[static_cast<size_t>(e)].size()) != kRank)
      return "another rank, which another graph states";
  if (!kAxisTensor) {
    if (call.numIArgs < 1) return "no axis iArg, which native REQUIREs";
    LongType axis = call.iArgs[0];
    if (axis < 0) axis += kRank;
    if (axis != kAxis) return "another axis, which another graph states";
  } else {
    if (OperandExtentCall::shapeLength(call.inputShapes[static_cast<size_t>(kNumInputs + 1)]) != 1)
      return "concat_bp axis tensor must hold one element";
  }
  const DataType storage = call.inputType(static_cast<size_t>(kNumInputs));
  if (!lbCompositeFloat(storage))
    return "the composite states one floating (non-FP8) type for the inputs, dL/dz and gradients";
  for (int e = 0; e < kNumInputs; ++e) {
    if (call.inputType(static_cast<size_t>(e)) != storage || call.outputType(static_cast<size_t>(e)) != storage)
      return "the composite states one floating (non-FP8) type for the inputs, dL/dz and gradients";
  }
  for (int d = 0; d < kRank; ++d) {
    const size_t at = static_cast<size_t>(d);
    if (d == kAxis) {
      LongType sum = 0;
      for (int e = 0; e < kNumInputs; ++e) {
        const LongType ext = call.inputShapes[static_cast<size_t>(e)][at];
        if (ext < 0) return "a negative-width input";
        sum += ext;
      }
      if (sum != gradient[at]) return "inputs that do not concatenate to dL/dz along the axis";
    } else {
      for (int e = 0; e < kNumInputs; ++e) {
        if (call.inputShapes[static_cast<size_t>(e)][at] != gradient[at])
          return "inputs whose other extents differ from dL/dz's";
      }
    }
  }
  return std::string();
}

// out e = slice(dL/dz, begin sum_{j<e} x_j[axis] on axis (0 elsewhere), size x_e's shape).
// slice's iArgs are the begin of every axis, then the size of every axis (slice.cpp).
RowGraph buildConcatBpGraph(int rank, int axis, OperandExtentCheck extent, int numInputs = 2, bool axisTensor = false) {
  RowGraph graph;
  graph.opLabel = "concat_bp";
  graph.realInputs = numInputs + 1 + (axisTensor ? 1 : 0);
  graph.realOutputs = numInputs;
  graph.rank = axisTensor ? -1 : rank;
  if (axisTensor) graph.anyRankInputs = {numInputs + 1};
  for (int e = 0; e < numInputs; ++e) {
    std::vector<ArgBinding> iArgs;
    for (int d = 0; d < rank; ++d) {
      if (d != axis || e == 0) {
        iArgs.push_back(lbLiteral(0));
      } else if (e == 1) {
        iArgs.push_back(lbExtent(0, axis));
      } else {
        std::vector<std::pair<LongType, ArgBinding>> terms;
        terms.reserve(static_cast<size_t>(e));
        for (int j = 0; j < e; ++j) terms.push_back({1, lbExtent(j, axis)});
        iArgs.push_back(ArgBinding::affine(std::move(terms)));
      }
    }
    for (int d = 0; d < rank; ++d) iArgs.push_back(lbExtent(e, d));
    lbAppendResult(graph, "slice", {RowValue::input(numInputs)}, RowValue::output(e), std::move(iArgs));
  }
  graph.operandExtent = extent;
  return graph;
}

template <bool kAxisTensor = false>
std::string concatBpSingleInputExtent(const OperandExtentCall& call) {
  const size_t expectedInputs = kAxisTensor ? 3u : 2u;
  if (call.inputShapes.size() != expectedInputs) return "concat_bp arity mismatch for this variant";
  if (call.bArg(0, false) != kAxisTensor) return "concat_bp axis-source variant mismatch";
  if (!call.outputTypes || call.outputTypes->size() != 1u)
    return "concat_bp output count mismatch for this variant";
  const std::vector<LongType>& x0 = call.inputShapes[0];
  const std::vector<LongType>& gradient = call.inputShapes[1];
  if (gradient.empty() || x0 != gradient) return "single-input concat_bp requires matching non-scalar x0 and dL/dz shapes";
  const LongType rank = static_cast<LongType>(gradient.size());
  if (!kAxisTensor) {
    if (call.numIArgs < 1) return "no axis iArg, which native REQUIREs";
    LongType axis = call.iArgs[0];
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) return "axis out of range for gradient rank";
  } else {
    if (OperandExtentCall::shapeLength(call.inputShapes[2]) != 1)
      return "concat_bp axis tensor must hold one element";
  }
  const DataType storage = call.inputType(1);
  if (!lbCompositeFloat(storage) || call.inputType(0) != storage || call.outputType(0) != storage)
    return "the composite states one floating (non-FP8) type for the input, dL/dz and gradient";
  return std::string();
}

RowGraph buildConcatBpSingleInputGraph(OperandExtentCheck extent, bool axisTensor = false) {
  RowGraph graph;
  graph.opLabel = "concat_bp";
  graph.realInputs = axisTensor ? 3 : 2;
  graph.realOutputs = 1;
  graph.rank = -1;
  if (axisTensor) graph.anyRankInputs = {2};
  lbAppendResult(graph, "identity", {RowValue::input(1)}, RowValue::output(0));
  graph.operandExtent = extent;
  return graph;
}

// ---- pad_input_bp ------------------------------------------------------------------------------------------------

// dL/dpadded [B, S, H] of a floating type dL/dunpadded keeps; INT64 indices [T]. T == 0 or H == 0 returns before any
// write and B * S == 0 under T > 0 is REQUIREd against (unpad_input.cpp:433-436): the composite states neither.
std::string padInputBpExtent(const OperandExtentCall& call) {
  if (call.inputShapes.size() != 2) return "pad_input_bp wires dL/dpadded and the indices";
  const std::vector<LongType>& padded = call.inputShapes[0];
  const std::vector<LongType>& indices = call.inputShapes[1];
  if (padded.size() != 3 || indices.size() != 1) return "dL/dpadded of rank 3 and indices of rank 1, which native REQUIREs";
  const DataType storage = call.inputType(0);
  if (!lbCompositeFloat(storage) || call.outputType(0) != storage)
    return "the composite states one floating (non-FP8) type for dL/dpadded and dL/dunpadded";
  if (call.inputType(1) != DataType::INT64) return "indices not INT64, which native REQUIREs";
  if (indices[0] == 0 || padded[2] == 0) return "no token or an empty row, where native writes nothing";
  if (padded[0] * padded[1] == 0) return "an empty dL/dpadded, which native REQUIREs against";
  return std::string();
}

// node 0: rows = reshape(dL/dpadded, [B * S, H])
// out 0:  dL/dunpadded = legacy_pull_rows(rows, indices; count T, dimension 1)
RowGraph buildPadInputBpGraph() {
  RowGraph graph;
  graph.opLabel = "pad_input_bp";
  graph.realInputs = 2;
  graph.realOutputs = 1;
  graph.rank = 3;
  graph.inputRanks = {3, 1};
  const RowValue rows = lbAppendNode(graph, "reshape", {RowValue::input(0)},
                                     {ArgBinding::shapeOfInput(0, 0, 2), ArgBinding::shapeOfInput(0, 2, 3)});
  lbAppendResult(graph, "legacy_pull_rows", {rows, RowValue::input(1)}, RowValue::output(0),
                 {ArgBinding::shapeOfInput(1, 0, 1), lbLiteral(1)});
  graph.operandExtent = &padInputBpExtent;
  return graph;
}

// ---- dynamic_partition_bp ----------------------------------------------------------------------------------------

// The data, the indices and the graph's P gradients, and dL/ddata, at native's REQUIREd extents: the data, every
// gradient and dL/ddata of one type that is neither a string nor FP8 (moved as they are); integer indices (native reads
// each as e<LongType>, which a floating or boolean index would compare unlike); the indices' extents the data's leading
// ones; every gradient of rank sliceRank + 1 with a slice's extents. An empty partition declines: its gather has no row.
template <int kPartitions>
std::string dynamicPartitionBpExtent(const OperandExtentCall& call) {
  if (call.inputShapes.size() != static_cast<size_t>(kPartitions + 2))
    return "another partition count, which another graph states";
  if (call.numIArgs < 1 || call.iArgs[0] != kPartitions)
    return "a partition count unlike the gradients wired, which native REQUIREs";
  const std::vector<LongType>& data = call.inputShapes[0];
  const std::vector<LongType>& indices = call.inputShapes[1];
  const DataType storage = call.inputType(0);
  if (storage == DataType::UNKNOWN || DataTypeUtils::isS(storage) || storage == DataType::FLOAT8 ||
      storage == DataType::FLOAT8_E5M2 || call.outputType(0) != storage)
    return "the composite states one non-string, non-FP8 type for the data, the gradients and dL/ddata";
  if (!DataTypeUtils::isZ(call.inputType(1))) return "non-integer indices, which native reads as e<LongType>";
  if (OperandExtentCall::shapeLength(data) == 0) return "an empty data, whose gradient holds no element";
  if (indices.size() > data.size()) return "indices of a higher rank than the data, which native REQUIREs against";
  for (size_t d = 0; d < indices.size(); ++d)
    if (indices[d] != data[d]) return "indices unlike the data's leading extents, which native REQUIREs against";
  const size_t sliceRank = data.size() - indices.size();
  for (int p = 0; p < kPartitions; ++p) {
    const std::vector<LongType>& gradient = call.inputShapes[static_cast<size_t>(p + 2)];
    if (call.inputType(p + 2) != storage) return "a gradient of another type than the data, which native REQUIREs";
    if (OperandExtentCall::shapeLength(gradient) == 0) return "an empty partition, whose gather has no row to read";
    if (gradient.size() != sliceRank + 1) return "a gradient whose rank is not a slice's plus one, which native REQUIREs";
    for (size_t d = 0; d < sliceRank; ++d)
      if (gradient[d + 1] != data[indices.size() + d])
        return "a gradient unlike a slice of the data, which native REQUIREs against";
  }
  return std::string();
}

//   flat      = reshape(cast(indices, INT64), [-1])           (native's e<LongType> read, in logical order)
//   per p:    member   = equals(flat, set_scalar(zeros_as(flat), p))
//             position = cumsum(cast(member, INT64)) - 1     (the earlier members of p, for a member)
//             at       = Where(member, position, 0)
//             picked   = reshape(gather(dL/dpart_p, at, axis 0), [N_indices, -1])
//             result   = Where(reshape(member, [-1, 1]), picked, result)   (result starts as zeros: dropped slices)
//   out 0:    reshape(result, the data's shape)
template <int kPartitions>
RowGraph buildDynamicPartitionBpGraph() {
  RowGraph graph;
  graph.opLabel = "dynamic_partition_bp";
  graph.realInputs = kPartitions + 2;
  graph.realOutputs = 1;
  graph.rank = -1;
  for (int input = 1; input < kPartitions + 2; ++input) graph.anyRankInputs.push_back(input);
  const ArgBinding minusOne = lbLiteral(-1);
  const ArgBinding asInt64 = lbLiteral(static_cast<LongType>(DataType::INT64));
  const RowValue indices64 = lbAppendNode(graph, "cast", {RowValue::input(1)}, {asInt64});
  const RowValue flat = lbAppendNode(graph, "reshape", {indices64}, {minusOne});
  const RowValue zeros = lbAppendNode(graph, "zeros_as", {flat});
  const RowValue ones = lbAppendNode(graph, "ones_as", {flat});
  RowValue result = zeros;
  for (int p = 0; p < kPartitions; ++p) {
    const RowValue partition =
        lbAppendNode(graph, "set_scalar", {zeros}, {}, {ArgBinding::literal(static_cast<double>(p))});
    const RowValue member = lbAppendNode(graph, "equals", {flat, partition});
    const RowValue memberCount = lbAppendNode(graph, "cast", {member}, {asInt64});
    const RowValue running = lbAppendNode(graph, "cumsum", {memberCount}, {lbLiteral(0), lbLiteral(0)});
    const RowValue position = lbAppendNode(graph, "subtract", {running, ones});
    const RowValue at = lbAppendNode(graph, "Where", {member, position, zeros});
    const RowValue pickedRaw = lbAppendNode(graph, "gather", {RowValue::input(p + 2), at}, {lbLiteral(0)});
    const RowValue picked = lbAppendNode(graph, "reshape", {pickedRaw}, {lbDimsOfNode(zeros), minusOne});
    const RowValue column = lbAppendNode(graph, "reshape", {member}, {minusOne, lbLiteral(1)});
    if (p == 0) result = lbAppendNode(graph, "zeros_as", {picked});
    result = lbAppendNode(graph, "Where", {column, picked, result});
  }
  lbAppendResult(graph, "reshape", {result}, RowValue::output(0), {ArgBinding::dimsOfOutput(0)});
  graph.operandExtent = &dynamicPartitionBpExtent<kPartitions>;
  return graph;
}

KernelSpecBuilder layoutGradientRow(const char* name, int inputs) {
  KernelSpecBuilder builder(name);
  builder.category(KernelCategory::DATA_MOVEMENT)
      .traits(kernelCategoryTrait(KernelCategory::DATA_MOVEMENT))
      .dtypes(KDT_FLOAT_TYPES)
      .inputs(inputs);
  return builder;
}

}  // namespace

bool registerLBRows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;

#if NOT_EXCLUDED(OP_tile)
  {
    // tile_bp (transforms/tile.cpp:128-173) at ranks 1-4: x [3] with dL/dz [6] (reps {2}); each further rank its own
    // graph and sample, every axis tiled at least once somewhere.
    static const RowGraph rank1 = buildTileGradientGraph("tile_bp", 1, &tileBpExtent<1>);
    static const RowGraph rank2 =
        lbWithSample(buildTileGradientGraph("tile_bp", 2, &tileBpExtent<2>), {{2, 3}, {4, 9}}, {{0, 2}, {1, 3}});
    static const RowGraph rank3 = lbWithSample(buildTileGradientGraph("tile_bp", 3, &tileBpExtent<3>),
                                               {{2, 1, 3}, {2, 4, 6}}, {{0, 1}, {1, 4}, {2, 2}});
    static const RowGraph rank4 = lbWithSample(buildTileGradientGraph("tile_bp", 4, &tileBpExtent<4>),
                                               {{1, 2, 2, 1}, {2, 2, 4, 3}}, {{0, 2}, {1, 1}, {2, 2}, {3, 3}});
    require(layoutGradientRow("tile_bp", 2)
                .sampleInputShapes({{3}, {6}})
                .iArgDefault("reps0", 0, 2)
                .notes("tile_bp (reps as iArgs): dL/dx = the sum of dL/dz over the tiles, a reshape of dL/dz into "
                       "(repeat, extent) axis pairs and a reduce_sum over the repeat axes")
                .composite(&rank1)
                .compositeAlternatives({&rank2, &rank3, &rank4})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_tile_to_shape)
  {
    // tile_to_shape_bp (shape/tile_to_shape.cpp:78-96): x [1] with epsNext [5]; each further rank its own graph, unit
    // x extents tiled and equal ones kept. CUSTOM_OP_IMPL(tile_to_shape_bp, 2, 1, true, 0, -1) requires >= 1 iArg.
    static const RowGraph rank1 = buildTileGradientGraph("tile_to_shape_bp", 1, &tileToShapeBpExtent<1>);
    static const RowGraph rank2 =
        lbWithSample(buildTileGradientGraph("tile_to_shape_bp", 2, &tileToShapeBpExtent<2>), {{1, 4}, {3, 4}},
                     {{0, 3}, {1, 4}});
    static const RowGraph rank3 =
        lbWithSample(buildTileGradientGraph("tile_to_shape_bp", 3, &tileToShapeBpExtent<3>), {{2, 1, 3}, {2, 4, 3}},
                     {{0, 2}, {1, 4}, {2, 3}});
    static const RowGraph rank4 = lbWithSample(
        buildTileGradientGraph("tile_to_shape_bp", 4, &tileToShapeBpExtent<4>), {{1, 2, 1, 3}, {2, 2, 3, 3}},
        {{0, 2}, {1, 2}, {2, 3}, {3, 3}});
    require(layoutGradientRow("tile_to_shape_bp", 2)
                .sampleInputShapes({{1}, {5}})
                .iArgDefault("shape0", 0, 5)
                .notes("tile_to_shape_bp: dL/dx = the sum of epsNext over x's unit axes, a reshape of epsNext into "
                       "(repeat, extent) axis pairs and a reduce_sum over the repeat axes")
                .composite(&rank1)
                .compositeAlternatives({&rank2, &rank3, &rank4})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_concat)
  {
    // concat_bp (transforms/concat.cpp:499-551): 2-input (ranks 1..4), 3-input (ranks 1..4), and 2-input dynamic
    // axis-tensor (bArg(0) == true, ranks 1..4) variants, one graph per (arity, axis-source, rank, axis).
    auto withAxisTensor = [](RowGraph graph, std::vector<std::vector<int64_t>> shapes, int axisOperand,
                             LongType axis) -> RowGraph {
      graph.sampleInputShapes = std::move(shapes);
      LiteralIntInputSpec lit;
      lit.operandIndex = axisOperand;
      lit.values = {axis};
      lit.dtype = DataType::INT32;
      lit.shape = {1};
      graph.sampleLiteralIntInputs = {std::move(lit)};
      // Native reads the axis from the tensor when B_ARG(0) is set, and then takes no axis iArg (concat.cpp).
      graph.sampleBArgs = {true};
      graph.sampleWithoutIArgs = true;
      return graph;
    };
    static const RowGraph i1 =
        lbWithSample(buildConcatBpSingleInputGraph(&concatBpSingleInputExtent<false>, false), {{2, 3}, {2, 3}}, {{0, 0}});
    static const RowGraph ati1 =
        withAxisTensor(buildConcatBpSingleInputGraph(&concatBpSingleInputExtent<true>, true), {{2, 3}, {2, 3}, {1}}, 2, 0);
    static const RowGraph r1a0 = buildConcatBpGraph(1, 0, &concatBpExtent<1, 0>);
    static const RowGraph r2a0 =
        lbWithSample(buildConcatBpGraph(2, 0, &concatBpExtent<2, 0>), {{1, 3}, {2, 3}, {3, 3}}, {{0, 0}});
    static const RowGraph r2a1 =
        lbWithSample(buildConcatBpGraph(2, 1, &concatBpExtent<2, 1>), {{2, 1}, {2, 3}, {2, 4}}, {{0, 1}});
    static const RowGraph r3a0 = lbWithSample(buildConcatBpGraph(3, 0, &concatBpExtent<3, 0>),
                                              {{1, 2, 3}, {2, 2, 3}, {3, 2, 3}}, {{0, 0}});
    static const RowGraph r3a1 = lbWithSample(buildConcatBpGraph(3, 1, &concatBpExtent<3, 1>),
                                              {{2, 1, 3}, {2, 2, 3}, {2, 3, 3}}, {{0, 1}});
    static const RowGraph r3a2 = lbWithSample(buildConcatBpGraph(3, 2, &concatBpExtent<3, 2>),
                                              {{2, 3, 2}, {2, 3, 1}, {2, 3, 3}}, {{0, 2}});
    static const RowGraph r4a0 = lbWithSample(buildConcatBpGraph(4, 0, &concatBpExtent<4, 0>),
                                              {{1, 2, 2, 3}, {2, 2, 2, 3}, {3, 2, 2, 3}}, {{0, 0}});
    static const RowGraph r4a1 = lbWithSample(buildConcatBpGraph(4, 1, &concatBpExtent<4, 1>),
                                              {{2, 1, 2, 3}, {2, 2, 2, 3}, {2, 3, 2, 3}}, {{0, 1}});
    static const RowGraph r4a2 = lbWithSample(buildConcatBpGraph(4, 2, &concatBpExtent<4, 2>),
                                              {{2, 2, 1, 3}, {2, 2, 2, 3}, {2, 2, 3, 3}}, {{0, 2}});
    static const RowGraph r4a3 = lbWithSample(buildConcatBpGraph(4, 3, &concatBpExtent<4, 3>),
                                              {{2, 2, 3, 1}, {2, 2, 3, 2}, {2, 2, 3, 3}}, {{0, 3}});
    static const RowGraph i3r1a0 =
        lbWithSample(buildConcatBpGraph(1, 0, &concatBpExtent<1, 0, 3>, 3), {{1}, {2}, {3}, {6}}, {{0, 0}});
    static const RowGraph i3r2a0 = lbWithSample(buildConcatBpGraph(2, 0, &concatBpExtent<2, 0, 3>, 3),
                                                {{1, 3}, {2, 3}, {1, 3}, {4, 3}}, {{0, 0}});
    static const RowGraph i3r2a1 = lbWithSample(buildConcatBpGraph(2, 1, &concatBpExtent<2, 1, 3>, 3),
                                                {{2, 1}, {2, 2}, {2, 1}, {2, 4}}, {{0, 1}});
    static const RowGraph i3r3a0 = lbWithSample(buildConcatBpGraph(3, 0, &concatBpExtent<3, 0, 3>, 3),
                                                {{1, 2, 3}, {2, 2, 3}, {1, 2, 3}, {4, 2, 3}}, {{0, 0}});
    static const RowGraph i3r3a1 = lbWithSample(buildConcatBpGraph(3, 1, &concatBpExtent<3, 1, 3>, 3),
                                                {{2, 1, 3}, {2, 2, 3}, {2, 1, 3}, {2, 4, 3}}, {{0, 1}});
    static const RowGraph i3r3a2 = lbWithSample(buildConcatBpGraph(3, 2, &concatBpExtent<3, 2, 3>, 3),
                                                {{2, 3, 1}, {2, 3, 2}, {2, 3, 1}, {2, 3, 4}}, {{0, 2}});
    static const RowGraph i3r4a0 = lbWithSample(buildConcatBpGraph(4, 0, &concatBpExtent<4, 0, 3>, 3),
                                                {{1, 2, 2, 3}, {2, 2, 2, 3}, {1, 2, 2, 3}, {4, 2, 2, 3}}, {{0, 0}});
    static const RowGraph i3r4a1 = lbWithSample(buildConcatBpGraph(4, 1, &concatBpExtent<4, 1, 3>, 3),
                                                {{2, 1, 2, 3}, {2, 2, 2, 3}, {2, 1, 2, 3}, {2, 4, 2, 3}}, {{0, 1}});
    static const RowGraph i3r4a2 = lbWithSample(buildConcatBpGraph(4, 2, &concatBpExtent<4, 2, 3>, 3),
                                                {{2, 2, 1, 3}, {2, 2, 2, 3}, {2, 2, 1, 3}, {2, 2, 4, 3}}, {{0, 2}});
    static const RowGraph i3r4a3 = lbWithSample(buildConcatBpGraph(4, 3, &concatBpExtent<4, 3, 3>, 3),
                                                {{2, 2, 3, 1}, {2, 2, 3, 2}, {2, 2, 3, 1}, {2, 2, 3, 4}}, {{0, 3}});
    static const RowGraph atr1a0 =
        withAxisTensor(buildConcatBpGraph(1, 0, &concatBpExtent<1, 0, 2, true>, 2, true), {{2}, {3}, {5}, {1}}, 3, 0);
    static const RowGraph atr2a0 = withAxisTensor(buildConcatBpGraph(2, 0, &concatBpExtent<2, 0, 2, true>, 2, true),
                                                  {{1, 3}, {2, 3}, {3, 3}, {1}}, 3, 0);
    static const RowGraph atr2a1 = withAxisTensor(buildConcatBpGraph(2, 1, &concatBpExtent<2, 1, 2, true>, 2, true),
                                                  {{2, 1}, {2, 3}, {2, 4}, {1}}, 3, 1);
    static const RowGraph atr3a0 = withAxisTensor(buildConcatBpGraph(3, 0, &concatBpExtent<3, 0, 2, true>, 2, true),
                                                  {{1, 2, 3}, {2, 2, 3}, {3, 2, 3}, {1}}, 3, 0);
    static const RowGraph atr3a1 = withAxisTensor(buildConcatBpGraph(3, 1, &concatBpExtent<3, 1, 2, true>, 2, true),
                                                  {{2, 1, 3}, {2, 2, 3}, {2, 3, 3}, {1}}, 3, 1);
    static const RowGraph atr3a2 = withAxisTensor(buildConcatBpGraph(3, 2, &concatBpExtent<3, 2, 2, true>, 2, true),
                                                  {{2, 3, 2}, {2, 3, 1}, {2, 3, 3}, {1}}, 3, 2);
    static const RowGraph atr4a0 = withAxisTensor(buildConcatBpGraph(4, 0, &concatBpExtent<4, 0, 2, true>, 2, true),
                                                  {{1, 2, 2, 3}, {2, 2, 2, 3}, {3, 2, 2, 3}, {1}}, 3, 0);
    static const RowGraph atr4a1 = withAxisTensor(buildConcatBpGraph(4, 1, &concatBpExtent<4, 1, 2, true>, 2, true),
                                                  {{2, 1, 2, 3}, {2, 2, 2, 3}, {2, 3, 2, 3}, {1}}, 3, 1);
    static const RowGraph atr4a2 = withAxisTensor(buildConcatBpGraph(4, 2, &concatBpExtent<4, 2, 2, true>, 2, true),
                                                  {{2, 2, 1, 3}, {2, 2, 2, 3}, {2, 2, 3, 3}, {1}}, 3, 2);
    static const RowGraph atr4a3 = withAxisTensor(buildConcatBpGraph(4, 3, &concatBpExtent<4, 3, 2, true>, 2, true),
                                                  {{2, 2, 3, 1}, {2, 2, 3, 2}, {2, 2, 3, 3}, {1}}, 3, 3);
    require(layoutGradientRow("concat_bp", 3)
                .sampleInputShapes({{2}, {3}, {5}})
                .iArgDefault("axis", 0, 0)
                .notes("concat_bp (1, 2 or 3 inputs, axis as iArg 0 or trailing axis tensor with bArg(0)=true): each "
                       "gradient is the slice of dL/dz at its input's offset along the axis")
                .composite(&r1a0)
                .compositeAlternatives({&i1, &ati1, &r2a0, &r2a1, &r3a0, &r3a1, &r3a2, &r4a0, &r4a1, &r4a2, &r4a3,
                                        &i3r1a0, &i3r2a0, &i3r2a1, &i3r3a0, &i3r3a1, &i3r3a2, &i3r4a0, &i3r4a1, &i3r4a2,
                                        &i3r4a3, &atr1a0, &atr2a0, &atr2a1, &atr3a0, &atr3a1, &atr3a2, &atr4a0, &atr4a1,
                                        &atr4a2, &atr4a3})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_pad_input)
  {
    // pad_input_bp (nn/unpad_input.cpp:407-512, under its TU's OP_pad_input guard): dL/dpadded [2, 3, 4] and the INT64
    // indices {0, 2, 3, 5} -> [4, 4].
    static const RowGraph graph = buildPadInputBpGraph();
    require(layoutGradientRow("pad_input_bp", 2)
                .sampleInputShapes({{2, 3, 4}, {4}})
                .literalIntInput(1, {0, 2, 3, 5}, DataType::INT64, {4})
                .notes("pad_input_bp: row t of dL/dunpadded is row clamp(indices[t], 0, B * S - 1) of dL/dpadded viewed "
                       "as [B * S, H]")
                .composite(&graph)
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_dynamic_partition)
  {
    // dynamic_partition_bp (transforms/dynamic_parititon.cpp:122-186, under its TU's OP_dynamic_partition guard): the
    // INT64 indices {1, 0, 2, 1, 3, 0, 9, 2} put 2, 2, 2 and 1 slices into partitions 0..3 and drop the 9. P = 2: data
    // [8, 3] with gradients [2, 3] and [2, 3]; P = 1 (slices of rank 0), 3 (rank 2) and 4 their own graphs.
    static const RowGraph two = buildDynamicPartitionBpGraph<2>();
    static const RowGraph one = lbWithSample(buildDynamicPartitionBpGraph<1>(), {{8}, {8}, {2}}, {{0, 1}});
    static const RowGraph three = lbWithSample(buildDynamicPartitionBpGraph<3>(),
                                               {{8, 2, 2}, {8}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2}}, {{0, 3}});
    static const RowGraph four = lbWithSample(buildDynamicPartitionBpGraph<4>(),
                                              {{8, 3}, {8}, {2, 3}, {2, 3}, {2, 3}, {1, 3}}, {{0, 4}});
    require(KernelSpecBuilder("dynamic_partition_bp")
                .category(KernelCategory::DATA_MOVEMENT)
                .traits(kernelCategoryTrait(KernelCategory::DATA_MOVEMENT))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(4)
                .sampleInputShapes({{8, 3}, {8}, {2, 3}, {2, 3}})
                .iArgDefault("numPartitions", 0, 2)
                .literalIntInput(1, {1, 0, 2, 1, 3, 0, 9, 2}, DataType::INT64, {8})
                .notes("dynamic_partition_bp: slice e of dL/ddata is slice position_e of partition indices[e]'s "
                       "gradient, 0 where the index names no partition")
                .composite(&two)
                .compositeAlternatives({&one, &three, &four})
                .registerSpec(&rowErr));
  }
#endif
  return ok;
}

}  // namespace kernelspec
}  // namespace sd
