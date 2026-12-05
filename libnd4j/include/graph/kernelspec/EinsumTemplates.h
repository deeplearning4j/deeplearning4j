/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_EINSUM_TEMPLATES_H
#define LIBND4J_KERNELSPEC_EINSUM_TEMPLATES_H
#include <array/DataTypeUtils.h>
#include <graph/kernelspec/EinsumContract.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/ReduceContract.h>
#include <execution/ThreadsHelper.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

// einsum's build, written once from the resolved equation (EinsumContract),
// as label plans every lane addresses through the same coordinates.
//
// helpers/impl/einsum.cpp runs three shapes of program, and so does this:
//   SINGLE_REDUCE_PERMUTE  one operand: take the intra-operand diagonal, sum
//       the labels absent from the output, permute. One invocation per output
//       element folds its contracted labels serially, row-major over the
//       contracted labels in first-occurrence order (the reduced view's own
//       element order), in the accumulator type (AggregateType of the
//       output: HALF / BFLOAT16 sum in FLOAT32, as NDArray::reduceAlongDimension
//       does), then rounds once. A whole-operand sum (every label contracted)
//       is native's whole-array scalar reduction instead: on the host,
//       `chunks` contiguous partials (ThreadsHelper::threadRange), each folded
//       serially, merged left to right -- the partition nativeCpuReduceOrder
//       resolves for a REDUCE (CarriedStageHooks.cpp's einsumFoldChunks).
//   TWO_OPERAND_CONTRACTION  native permutes both operands into [batch, free,
//       contract] / [batch, contract, free], reshapes, and runs one
//       MmulHelper::mmul. Here one invocation per output element streams the
//       flattened contracted labels (native's contractLabels order, the last
//       label fastest, exactly the 'c'-order reshape mmul sees) as one K axis
//       through the central streamed contraction (KernelTemplates.h's
//       emitStreamedContract), so the per-output K order is the dispatcher's
//       ContractOrder.
//   N_OPERAND_CHAIN  native's left-to-right pairwise einsumTwoInputs stages:
//       stage i contracts stage i-1's intermediate (operand 0 for i == 0)
//       against operand i + 1 into chainIntermediateSubs[i], held in the
//       output type; the last stage writes the output. One kernel stage per
//       native stage, the intermediate in plan scratch.
// No operand, intermediate or output is ever permuted or materialized: an
// operand's coordinates are its own subscript's labels looked up in the
// bound label values (a repeated label is the diagonal read; a broadcast
// ellipsis axis, EinsumContract::broadcastAxis, reads coordinate 0).
//
// The index Region these helpers address through provides
//   typename R::Index;  Value index(LongType);  Value add / mul / div / rem(Value, Value)
// (CarriedStageHooks.h's CarriedRegion; ScanTemplates.h documents the full
// Region the fold uses).
namespace sd { namespace kernelspec {

// One operand of a stage: a kernel input, or an earlier stage's intermediate
// in scratch.
struct EinsumOperandView {
  int input = -1;
  int scratch = -1;
  std::string sub;
  std::vector<LongType> shape;
  std::vector<bool> broadcast;  // per axis of `sub`
  DataType type = DataType::UNKNOWN;
};

// One native stage: its operands (1 for a reduction, 2 for a contraction),
// its result (a kernel output, or a scratch intermediate) and the labels it
// folds.
struct EinsumStagePlan {
  std::vector<EinsumOperandView> operands;
  std::string outSub;
  std::vector<LongType> outShape;
  int output = -1;
  int scratch = -1;
  DataType outType = DataType::UNKNOWN;
  std::vector<char> contracted;
  std::vector<LongType> contractedExtent;
  LongType contraction = 1;

  LongType outElements() const {
    LongType count = 1;
    for (LongType extent : outShape) {
      if (extent < 0 || (extent != 0 && count > std::numeric_limits<LongType>::max() / extent)) return -1;
      count *= extent;
    }
    return count;
  }
};

struct EinsumPlan {
  std::string reason;
  std::vector<EinsumStagePlan> stages;
  std::vector<LongType> scratchElements;  // one per chain intermediate
  bool ok() const { return reason.empty(); }
};

// The type an einsum folds in for an output stored as `output`.
inline DataType einsumAccumulatorType(DataType output) {
  return floatAccumulatorOf(output, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
}

// acc + value: the reduction's running sum.
inline ExprGraph einsumSumGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) + g.input(1); });
}

// The stages `ec` runs over operands of `inputShapes` / `inputTypes` into an
// output of `outputShape` / `outputType`, or why none reproduces native.
inline EinsumPlan einsumPlanOf(const EinsumContract& ec, const std::vector<std::vector<LongType>>& inputShapes,
                               const std::vector<DataType>& inputTypes, const std::vector<LongType>& outputShape,
                               DataType outputType) {
  EinsumPlan plan;
  const auto decline = [&](std::string why) {
    plan.reason = std::move(why);
    plan.stages.clear();
    return plan;
  };
  if (!ec.supported()) return decline(ec.reason);
  if (ec.kind == EinsumKind::UNKNOWN) return decline("einsum equation has no native branch");
  const auto& subs = ec.equation.inputSubs;
  if (subs.size() != inputShapes.size() || subs.size() != inputTypes.size())
    return decline("einsum operand count differs from the equation's");
  if (ec.equation.outputSub.size() != outputShape.size()) return decline("einsum output rank differs from its subscript");

  std::map<char, LongType> extent;
  for (size_t i = 0; i < subs.size(); ++i) {
    if (subs[i].size() != inputShapes[i].size()) return decline("einsum operand rank differs from its subscript");
    for (size_t d = 0; d < subs[i].size(); ++d) {
      const bool broadcast = i < ec.broadcastAxis.size() && d < ec.broadcastAxis[i].size() && ec.broadcastAxis[i][d];
      if (!broadcast) extent[subs[i][d]] = std::max(extent[subs[i][d]], inputShapes[i][d]);
    }
  }
  for (const auto& entry : ec.ellipsisLabelExtent) extent[entry.first] = entry.second;
  for (size_t d = 0; d < outputShape.size(); ++d) extent[ec.equation.outputSub[d]] = outputShape[d];

  const auto inputView = [&](size_t i) {
    EinsumOperandView view;
    view.input = static_cast<int>(i);
    view.sub = subs[i];
    view.shape = inputShapes[i];
    view.broadcast.assign(subs[i].size(), false);
    if (i < ec.broadcastAxis.size())
      for (size_t d = 0; d < view.broadcast.size() && d < ec.broadcastAxis[i].size(); ++d)
        view.broadcast[d] = ec.broadcastAxis[i][d];
    view.type = inputTypes[i];
    return view;
  };
  const auto shapeOf = [&](const std::string& sub) {
    std::vector<LongType> shape;
    for (char label : sub) shape.push_back(extent[label]);
    return shape;
  };
  const auto finish = [&](EinsumStagePlan& stage) -> std::string {
    if (stage.outElements() < 0) return "einsum output geometry exceeds INT64";
    std::set<char> kept(stage.outSub.begin(), stage.outSub.end());
    std::set<char> seen;
    for (const auto& operand : stage.operands)
      for (char label : operand.sub)
        if (!kept.count(label) && seen.insert(label).second) {
          stage.contracted.push_back(label);
          stage.contractedExtent.push_back(extent[label]);
          const LongType size = extent[label];
          if (size < 0 || (size != 0 && stage.contraction > std::numeric_limits<LongType>::max() / size))
            return "einsum contraction geometry exceeds INT64";
          stage.contraction *= size;
        }
    if (stage.operands.size() == 2) {
      for (char label : stage.contracted) {
        const bool inA = stage.operands[0].sub.find(label) != std::string::npos;
        const bool inB = stage.operands[1].sub.find(label) != std::string::npos;
        if (!inA || !inB)
          return std::string("einsum label '") + label +
                 "' is summed inside one operand only; native reduces it before the contraction";
      }
    }
    if (stage.contraction == 0 && !stage.contracted.empty()) return "einsum contracts an empty label";
    return "";
  };

  if (ec.kind == EinsumKind::SINGLE_REDUCE_PERMUTE || ec.kind == EinsumKind::TWO_OPERAND_CONTRACTION) {
    EinsumStagePlan stage;
    stage.operands.push_back(inputView(0));
    if (ec.kind == EinsumKind::TWO_OPERAND_CONTRACTION) stage.operands.push_back(inputView(1));
    stage.outSub = ec.equation.outputSub;
    stage.outShape = outputShape;
    stage.output = 0;
    stage.outType = outputType;
    const std::string why = finish(stage);
    if (!why.empty()) return decline(why);
    // A whole-operand sum's association is the lane's fold order, not the
    // plan's: CarriedStageHooks.cpp's einsumFoldChunks resolves it.
    plan.stages.push_back(stage);
    return plan;
  }

  // N_OPERAND_CHAIN: native's pairwise stages, intermediates in the output type.
  if (ec.chainStages.empty() || ec.chainIntermediateSubs.size() + 1 != ec.chainStages.size() ||
      ec.chainStages.size() + 1 != subs.size())
    return decline("einsum chain stages do not cover the operands");
  for (DataType type : inputTypes)
    if (type != outputType) return decline("einsum chain intermediates hold one common operand/output type");
  for (size_t i = 0; i < ec.chainStages.size(); ++i) {
    const bool last = i + 1 == ec.chainStages.size();
    EinsumStagePlan stage;
    if (i == 0) {
      stage.operands.push_back(inputView(0));
    } else {
      EinsumOperandView intermediate;
      intermediate.scratch = static_cast<int>(i - 1);
      intermediate.sub = ec.chainIntermediateSubs[i - 1];
      intermediate.shape = shapeOf(intermediate.sub);
      intermediate.broadcast.assign(intermediate.sub.size(), false);
      intermediate.type = outputType;
      stage.operands.push_back(intermediate);
    }
    stage.operands.push_back(inputView(i + 1));
    stage.outSub = last ? ec.equation.outputSub : ec.chainIntermediateSubs[i];
    stage.outShape = last ? outputShape : shapeOf(stage.outSub);
    stage.output = last ? 0 : -1;
    stage.scratch = last ? -1 : static_cast<int>(i);
    stage.outType = outputType;
    const std::string why = finish(stage);
    if (!why.empty()) return decline("einsum chain stage " + std::to_string(i) + ": " + why);
    if (!last) plan.scratchElements.push_back(std::max<LongType>(1, stage.outElements()));
    plan.stages.push_back(stage);
  }
  return plan;
}

// The output labels of `position` (row-major over the stage's output).
template <typename R>
std::map<char, typename R::Index> einsumOutputLabels(R& g, const EinsumStagePlan& s,
                                                     typename R::Index position) {
  std::map<char, typename R::Index> labels;
  for (size_t d = s.outSub.size(); d-- > 0;) {
    const auto extent = g.index(std::max<LongType>(1, s.outShape[d]));
    labels[s.outSub[d]] = g.rem(position, extent);
    position = g.div(position, extent);
  }
  return labels;
}

// Binds the contracted labels of flat contraction position `k` (row-major,
// the last contracted label fastest) into `labels`.
template <typename R>
void einsumBindContracted(R& g, const EinsumStagePlan& s, typename R::Index k,
                          std::map<char, typename R::Index>& labels) {
  for (size_t d = s.contracted.size(); d-- > 0;) {
    const auto extent = g.index(std::max<LongType>(1, s.contractedExtent[d]));
    labels[s.contracted[d]] = g.rem(k, extent);
    k = g.div(k, extent);
  }
}

// An operand's logical coordinates from the bound labels.
template <typename R>
std::vector<typename R::Index> einsumCoordinates(R& g, const EinsumOperandView& view,
                                                 const std::map<char, typename R::Index>& labels) {
  std::vector<typename R::Index> coords;
  for (size_t d = 0; d < view.sub.size(); ++d)
    coords.push_back(view.broadcast[d] ? g.index(0) : labels.at(view.sub[d]));
  return coords;
}

// A scratch intermediate's flat element of the bound labels (row-major over
// its own subscript).
template <typename R>
typename R::Index einsumFlatElement(R& g, const std::string& sub, const std::vector<LongType>& shape,
                                    const std::map<char, typename R::Index>& labels) {
  typename R::Index flat = g.index(0);
  for (size_t d = 0; d < sub.size(); ++d)
    flat = g.add(g.mul(flat, g.index(std::max<LongType>(1, shape[d]))), labels.at(sub[d]));
  return flat;
}

// A SINGLE_REDUCE_PERMUTE stage's value for output `position`, in the
// accumulator type: the diagonal element itself when nothing is contracted,
// else the sum. `chunks` <= 1 folds the contracted positions serially from 0;
// `chunks` > 1 (a host whole-operand sum, einsumFoldChunks) folds each
// contiguous ThreadsHelper::threadRange part serially from 0 and merges the
// partials left to right, native's whole-array execScalar association.
// `read(labels)` loads the operand (widened).
template <typename R, typename Read>
typename R::Value emitEinsumReduceProgram(R& g, const EinsumStagePlan& s, const ExprGraph& sum,
                                          const typename R::Index& position, LongType chunks, Read&& read) {
  using Value = typename R::Value;
  using Index = typename R::Index;
  const auto labels = einsumOutputLabels(g, s, position);
  if (s.contracted.empty()) return read(labels);
  const LongType parts = std::max<LongType>(1, chunks);
  std::vector<Value> merged;
  for (LongType t = 0; t < parts; ++t) {
    int64_t from = 0, to = s.contraction;
    if (parts > 1)
      samediff::ThreadsHelper::threadRange(0, s.contraction, 1, static_cast<uint64_t>(t), static_cast<uint64_t>(parts),
                                           from, to);
    const LongType begin = static_cast<LongType>(from);
    const Value partial =
        g.loop(static_cast<LongType>(to - from), std::vector<Value>{g.constant(0.0)},
               [&](const Index& k, const std::vector<Value>& carried) -> std::vector<Value> {
                 auto bound = labels;
                 einsumBindContracted(g, s, begin == 0 ? k : g.add(k, g.index(begin)), bound);
                 return std::vector<Value>{g.apply(sum, std::vector<Value>{carried[0], read(bound)})};
               })[0];
    if (merged.empty()) merged.push_back(partial);
    else merged[0] = g.apply(sum, std::vector<Value>{merged[0], partial});
  }
  return merged[0];
}

} }  // namespace sd::kernelspec
#endif
