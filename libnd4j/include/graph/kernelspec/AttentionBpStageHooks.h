/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_ATTENTION_BP_STAGE_HOOKS_H
#define LIBND4J_KERNELSPEC_ATTENTION_BP_STAGE_HOOKS_H
#include <graph/kernelspec/AttentionBpTemplates.h>
#include <graph/kernelspec/MatmulContract.h>

namespace sd {
namespace kernelspec {
// Native reference profile and all workspace geometry are resolved once in
// the central implementation. Backends only schedule this exact step list.
AttentionBpStages dispatchAttentionBpStages(const RowDispatch& d, const LaneTableTraits& traits);
void familyLaneTypes(FamilyTag<RowProgramKind::ATTENTION_BP>, const RowDispatch& d,
                     const KernelStage& stage, LaneTypes& types);
namespace attention_bp_stage {
inline ReducePass passOf(const AttentionBpStep& step) {
  const ReduceMonoid monoid = step.math.identity == -std::numeric_limits<double>::infinity() ?
      ReduceMonoid::MAX : ReduceMonoid::SUM;
  return reducePass(monoid, step.math.identity, step.math.body, step.math.finish);
}
inline LongType countOf(const AttentionBpStep& step) {
  LongType count = 1;
  for (int axis : step.layout.foldAxes) count *= step.layout.space.at(static_cast<size_t>(axis));
  return count;
}
inline MatmulProgram contractProgram(const AttentionBpStep& step) {
  MatmulProgram program = matmulGemmProgram(1.0, 0.0, step.math.computeType);
  program.epilogue = step.math.body;
  return program;
}
// A step's one CONTRACT tuple: its two workspace operands' storage, accumulated
// in the step's compute type. The EMIT/EXPAND rule and the order both read it.
inline ContractSignature contractSignature(const AttentionBpStep& step) {
  ContractSignature signature;
  signature.left = step.reads.at(0).storage; signature.right = step.reads.at(1).storage;
  signature.compute = signature.accumulator = signature.result = step.math.computeType;
  return signature;
}
inline ContractOrder contractOrder(const AttentionBpStep& step, const LaneTableTraits& traits, bool expand) {
  const std::vector<ContractSignature> signatures{contractSignature(step)};
  ContractOrder order = contractOrderFor(countOf(step), expand, traits, signatures);
  order.signatures = signatures;
  return order;
}
// EMIT vs EXPAND for a step: the ONE contraction rule (contractExpandsFor)
// over its two workspace operands' storage and its tuple, contracted per
// output position.
template <typename Lane>
bool contractExpands(const KernelLane<Lane>& tables, const RowDispatch& d, const AttentionBpStep& step) {
  SlotOperand left;
  SlotOperand right;
  left.type = step.reads.at(0).storage;
  right.type = step.reads.at(1).storage;
  return contractExpandsFor(tables, row_dispatch::admissionDevice(d), MatmulProgramKind::TILED_DOT, {&left, &right},
                            step.math.computeType, ContractGeometry::POSITION_VECTORS, {contractSignature(step)});
}
inline int localScratch(const KernelStage& stage, int global) {
  const auto found = std::find(stage.scratch.begin(), stage.scratch.end(), global);
  if (found == stage.scratch.end()) THROW_EXCEPTION("attention backward stage references an unbound workspace");
  return static_cast<int>(found - stage.scratch.begin());
}
}

namespace attention_bp_stage {
// Shared by ATTENTION_BP's own program (every gradient) and the forward
// ATTENTION family's own projected recompute (dispatchAttentionFwdStages,
// AttentionStageHooks.cpp): one step's admission does not know or care
// which of the two dispatched `program` -- only the AttentionBpStep list
// differs, never how a step is admitted.
template <typename Lane>
RouteVerdict admitStagedProgram(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                               const AttentionBpStages& program, size_t s) {
  if constexpr (LaneWholeSpace<Lane>::value || !LaneIndexBridge<Lane>::available) {
    return "attention backward's staged workspace needs per-position READ/STORE scheduling";
  } else {
    if (!program.ok()) return program.schedule.rejection;
    const auto& step = program.steps.at(s);
    RouteVerdict why = kernel_templates::requireTokens(tables.tensors, {TensorOp::WIDEN, TensorOp::NARROW});
    if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, step.math.body,
        step.math.primitive == TensorOp::CONTRACT ? 1 : static_cast<int>(step.reads.size()) + !step.predicate.empty());
    for (size_t i = 0; why.empty() && i < step.math.operandMaps.size(); ++i) {
      if (step.math.operandMaps[i].empty()) continue;
      auto domain = dispatchLaneTypes(d, program.schedule.stages[s]);
      if (i < step.math.operandMapBeforeCast.size() && step.math.operandMapBeforeCast[i]) {
        const auto& read = step.reads.at(i);
        const DataType source = read.caller ? d.slot.inputs.at(static_cast<size_t>(read.stream)).type : read.storage;
        domain.compute = floatAccumulatorOf(source, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
        domain.storage = source;
      }
      if (!row_dispatch::admissionDevice(d).computesIn(domain.compute))
        why = "attention backward operand arithmetic exceeds the admitted device compute types";
      if (why.empty()) why = bindLaneTypes(lane, domain);
      if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, step.math.operandMaps[i], 1);
      const auto restored = bindLaneTypes(lane, dispatchLaneTypes(d, program.schedule.stages[s]));
      if (why.empty()) why = restored;
    }
    if (!why.empty()) return why;
    if (!step.predicate.empty()) {
      LaneTypes index = dispatchLaneTypes(d, program.schedule.stages[s]);
      index.row = nullptr; index.compute = index.storage = DataType::INT64;
      why = bindLaneTypes(lane, index);
      if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, step.predicate, 2, true);
      const auto restored = bindLaneTypes(lane, dispatchLaneTypes(d, program.schedule.stages[s]));
      if (why.empty()) why = restored;
    }
    if (!why.empty()) return why;
    if (step.math.primitive == TensorOp::CONTRACT) {
      const bool expand = attention_bp_stage::contractExpands(tables, d, step);
      return admitStreamedContract(lane, tables, attention_bp_stage::contractProgram(step), 0,
          {attention_bp_stage::countOf(step)}, 0, attention_bp_stage::contractOrder(step, tables.traits, expand));
    }
    if (step.math.primitive == TensorOp::REDUCE) {
      const auto pass = attention_bp_stage::passOf(step);
      why = kernel_templates::admitPasses(lane, tables, {pass}, static_cast<int>(step.reads.size()));
      if (why.empty()) why = kernel_templates::requireTokens(tables.tensors,
          {TensorOp::CHUNK, TensorOp::LOOP, TensorOp::FILL, TensorOp::BROADCAST, TensorOp::RESHAPE,
           TensorOp::HALVES, TensorOp::SELECT, TensorOp::BELOW});
      if (why.empty() && (!kernel_templates::powerOfTwo(step.order.group) || step.order.lanes <= 0 ||
                         step.order.lanes % std::min(step.order.lanes, step.order.group) != 0 ||
                         step.order.lanes > step.order.group * step.order.group))
        why = "attention backward native fold block has invalid two-level group geometry";
    }
    return why;
  }
}
}  // namespace attention_bp_stage

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::ATTENTION_BP>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages&, size_t s) {
  return attention_bp_stage::admitStagedProgram(lane, tables, d, dispatchAttentionBpStages(d, tables.traits), s);
}

namespace attention_bp_stage {
// Shared by ATTENTION_BP's own program and the forward ATTENTION family's
// own projected recompute (dispatchAttentionFwdStages, AttentionStageHooks.
// cpp): one step's emission does not know or care which of the two
// dispatched `program` -- only the AttentionBpStep list differs.
template <typename Lane>
void emitStagedProgram(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                       const AttentionBpStages& program, size_t s, DispatchIO<Lane>& io,
                       const std::function<void()>& epilogue) {
  if constexpr (LaneWholeSpace<Lane>::value || !LaneIndexBridge<Lane>::available) {
    THROW_EXCEPTION("attention backward reached an unadmitted whole-space workspace schedule");
  } else {
    using Value = typename Lane::Value;
    using Index = typename Lane::Index;
    const auto& stage = program.schedule.stages.at(s);
    const auto& step = program.steps.at(s);
    const auto types = dispatchLaneTypes(d, stage);
    const kernel_templates::Emitter<Lane> e{lane, tables, [&]() {
      const auto why = bindLaneTypes(lane, types); if (!why.empty()) THROW_EXCEPTION(why.c_str());
    }};
    struct IndexLane {
      using Value = Index;
      DispatchIO<Lane>& io;
      Index constant(LongType v) const { return io.constant(v); }
      Index add(Index a, Index b) const { return io.add(a, b); }
      Index multiply(Index a, Index b) const { return io.multiply(a, b); }
      Index divide(Index a, Index b) const { return io.divide(a, b); }
    } indices{io};
    const auto readAt = [&](size_t r, const std::vector<Index>& coordinates) {
      const auto& read = step.reads.at(r);
      const Index at = attentionBpIndexOf(indices, read.index, coordinates);
      Value raw;
      DataType source = read.storage;
      if (read.caller) {
        source = d.slot.inputs.at(static_cast<size_t>(read.stream)).type;
        raw = io.read(read.stream, row_dispatch::coordinatesOf(d.slot.inputs[read.stream].shape, at, 'c', io));
      } else raw = lane.loadScratch(io.scratchBase + attention_bp_stage::localScratch(stage, read.stream), at);
      const bool mapped = r < step.math.operandMaps.size() && !step.math.operandMaps[r].empty();
      const bool before = mapped && r < step.math.operandMapBeforeCast.size() && step.math.operandMapBeforeCast[r];
      if (before) {
        LaneTypes own = types;
        own.compute = floatAccumulatorOf(source, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
        own.storage = source;
        const auto why = bindLaneTypes(lane, own); if (!why.empty()) THROW_EXCEPTION(why.c_str());
        const kernel_templates::Emitter<Lane> primitive{lane, tables};
        raw = primitive.narrow(primitive.map(step.math.operandMaps[r], {primitive.widen(raw, source)}, {}), source);
      }
      Value value = e.widen(raw, source);
      if (source != read.storage) value = e.widen(e.narrow(value, read.storage, types.compute), read.storage);
      if (mapped && !before) value = e.map(step.math.operandMaps[r], {value}, {});
      return value;
    };
    const auto coordsAt = [&](Index at) {
      if (step.layout.foldAxes.empty()) return row_dispatch::coordinatesOf(step.layout.space, io.row(), 'c', io);
      return row_dispatch::foldCoordinates(step.layout.space, step.layout.foldAxes, io.row(), at, io);
    };
    Value value;
    if (step.math.primitive == TensorOp::CONTRACT) {
      const LongType count = attention_bp_stage::countOf(step);
      for (size_t r = 0; r < step.reads.size(); ++r)
        lane.bindStream(static_cast<int>(r), [&, r](Index at, char) {
          // CONTRACT's streams retain original workspace storage; do not
          // replace it with the expression accumulator type.
          const auto coords = coordsAt(row_dispatch::clampBelow(at, count, io));
          const auto& read = step.reads[r];
          const Index offset = attentionBpIndexOf(indices, read.index, coords);
          return lane.loadScratch(io.scratchBase + attention_bp_stage::localScratch(stage, read.stream), offset);
        });
      const auto order =
          attention_bp_stage::contractOrder(step, tables.traits, attention_bp_stage::contractExpands(tables, d, step));
      const std::vector<LongType> tile{order.tile};
      value = emitStreamedContract(lane, tables, attention_bp_stage::contractProgram(step), 0, {count}, 0,
          {step.reads[0].storage, step.reads[1].storage}, step.storage, tile, {tile}, tile, {}, order);
      value = e.widen(value, step.storage);
    } else if (step.math.primitive == TensorOp::REDUCE) {
      const LongType count = attention_bp_stage::countOf(step);
      for (size_t r = 0; r < step.reads.size(); ++r)
        lane.bindStream(static_cast<int>(r), [&, r](Index at, char) {
          return readAt(r, coordsAt(row_dispatch::clampBelow(at, count, io)));
        });
      const kernel_templates::StreamElements<Lane> source = [&](const kernel_templates::Affine<Value>& at,
                                                                 const std::vector<LongType>& shape) {
        std::vector<Value> values;
        for (size_t r = 0; r < step.reads.size(); ++r) values.push_back(e.chunk(at, shape, static_cast<int>(r)));
        return values;
      };
      const auto geometry = kernel_templates::streamedGeometry(std::vector<LongType>{1}, count, step.order);
      if (kernel_templates::powerOfTwo(step.order.lanes))
        value = e.reshape(kernel_templates::runStreamedPasses(e, {attention_bp_stage::passOf(step)}, geometry,
            step.order, types.compute, static_cast<int>(step.reads.size()), &source).front(), {});
      else
        value = e.reshape(kernel_templates::paddedWarpStreamedPass(e, attention_bp_stage::passOf(step), geometry,
            step.order, types.compute, static_cast<int>(step.reads.size()), source), {});
    } else {
      const auto coords = coordsAt(io.constant(0));
      std::vector<Value> operands;
      for (size_t r = 0; r < step.reads.size(); ++r) operands.push_back(readAt(r, coords));
      // The predicate's boolean follows the reads; the body's truthy() reads it raw.
      ExprRawInputs raw(step.reads.size(), DataType::UNKNOWN);
      if (!step.predicate.empty()) {
        LaneTypes index = types; index.row = nullptr; index.compute = index.storage = DataType::INT64;
        const auto why = bindLaneTypes(lane, index); if (!why.empty()) THROW_EXCEPTION(why.c_str());
        const kernel_templates::Emitter<Lane> predicate{lane, tables};
        operands.push_back(predicate.map(step.predicate,
            {LaneIndexBridge<Lane>::value(lane, coords.at(2)), LaneIndexBridge<Lane>::value(lane, coords.at(3))}, {}));
        raw.push_back(DataType::BOOL);
      }
      value = e.map(step.math.body, operands, {}, step.predicate.empty() ? nullptr : &raw);
    }
    std::vector<LongType> outputSpace;
    for (size_t axis = 0; axis < step.layout.space.size(); ++axis)
      if (std::find(step.layout.foldAxes.begin(), step.layout.foldAxes.end(), static_cast<int>(axis)) ==
          step.layout.foldAxes.end()) outputSpace.push_back(step.layout.space[axis]);
    const auto coordinates = row_dispatch::coordinatesOf(outputSpace, io.row(), 'c', io);
    const Index destination = attentionBpIndexOf(indices, step.layout.output, coordinates);
    row_dispatch::storeMemberRegion(stage, io, [&]() {
      const Value stored = e.narrow(value, step.storage, types.compute);
      if (program.destinations[s] >= 0)
        lane.storeScratch(io.scratchBase + attention_bp_stage::localScratch(stage, program.destinations[s]), destination, stored);
      else io.write(step.output, row_dispatch::coordinatesOf(d.slot.outputs[step.output].shape, destination, 'c', io), stored);
    }, epilogue);
  }
}
}  // namespace attention_bp_stage

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::ATTENTION_BP>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages&, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  attention_bp_stage::emitStagedProgram(lane, tables, d, dispatchAttentionBpStages(d, tables.traits), s, io, epilogue);
}
}  // namespace kernelspec
}  // namespace sd
#endif
