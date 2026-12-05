/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_LOSS_STAGE_HOOKS_H
#define LIBND4J_KERNELSPEC_LOSS_STAGE_HOOKS_H

#include <graph/kernelspec/KernelExprMath.h>

// LossReductionProgram owns all equations/finalization. These hooks bind its
// streams and native association, publish pass scalars once, then schedule
// each output in its own logical index space. No lane owns a loss recipe.
namespace sd {
namespace kernelspec {
namespace loss_stage {
// The whole-row order a LOSS_REDUCTION fold runs in: the one dispatchFoldOrder resolves
// (RowDispatchStages.cpp), native CPU's contiguous threadRange chunks merged linearly for a HOST_CHUNKS
// lane (nativeCpuLossOrder: the fold generic/loss's reduceNumber runs on the host), the device's
// block/grid association otherwise (nativeLossOrder).
inline ReduceOrder orderOf(const RowDispatch& d, const LaneTableTraits& traits) {
  ReduceOrder order{1, 1, 1};
  const RouteVerdict why = traits.foldOrder == LaneFoldOrder::HOST_CHUNKS ? RouteVerdict(nativeCpuLossOrder(d.loss, order))
                                                                           : RouteVerdict(nativeLossOrder(d.loss, order));
  if (!why.empty()) THROW_EXCEPTION(why.c_str());
  return order;
}
// The order ONE dLdw BROADCAST-weights segment folds in -- deliberately NOT
// orderOf's whole-row order above (nativeLossBroadcastSegmentOrder's own doc,
// KernelTemplates.h: a segment's native fold is always a one-block
// along-dimension/TAD reduce keyed on the segment's own length, never the
// row's whole-tensor GRID association). Every admitLossBroadcastSegmentFold/
// emitLossBroadcastSegmentFold call below uses this, never orderOf's result.
inline ReduceOrder segmentOrderOf(const RowDispatch& d, const LaneTableTraits& traits) {
  ReduceOrder order{1, 1, 1};
  if (traits.foldOrder != LaneFoldOrder::HOST_CHUNKS) {
    const RouteVerdict why = nativeLossBroadcastSegmentOrder(d.loss, order);
    if (!why.empty()) THROW_EXCEPTION(why.c_str());
  }
  return order;
}
inline std::vector<int> axesOf(const RowDispatch& d) {
  std::vector<int> axes;
  for (size_t i = 0; i < d.loss.dataShape.size(); ++i) axes.push_back(static_cast<int>(i));
  return axes;
}
inline DataType bodyOutputType(const RowDispatch& d, size_t output) {
  return d.loss.bodyOutputType(output, d.slot.outputs.at(output).type);
}

inline bool needsIntermediateType(DataType actual, DataType staged, DataType compute) {
  return staged != actual && staged != compute;
}

// The types output `output` is computed under: the binding of that output's own stage
// (familyStages' KernelStage part 1 + output, read through familyLaneTypes), whose storage is the
// output's type. A streamed lane runs each output in that stage. A whole-space lane emits every
// output inside its one stage, so it binds these around each output's element graph and epilogue:
// every T-valued step of the loss equations (storageRound) rounds to the output's storage on
// both, as native's T arithmetic does.
inline LaneTypes outputTypes(const RowDispatch& d, const KernelStage& stage, size_t output) {
  KernelStage own = stage;
  own.part = 1 + static_cast<int>(output);
  return dispatchLaneTypes(d, own);
}
}

inline KernelStages familyStages(FamilyTag<RowProgramKind::LOSS_REDUCTION>, const RowDispatch& d,
                                  const LaneTableTraits& traits) {
  KernelStages stages;
  if (!d.loss.supported() || !d.lossProgram.ok()) {
    stages.rejection = d.loss.supported() ? d.lossProgram.error : d.loss.reason;
    return stages;
  }
  if (traits.wholeSpace) {
    stages.stages.push_back(KernelStage{-1, -1, 1, 0, {}});
    return stages;
  }
  const ReduceOrder order = loss_stage::orderOf(d, traits);
  const auto count = d.lossProgram.passes.size();
  // The pass-fold's own stage(s): kernel_templates::appendFoldStages
  // (KernelTemplates.h) is the SAME split reduceStagesOf gives a plain
  // REDUCE row's GRID fold. order.blocks == 1 (the common case) keeps
  // today's single KernelStage{0, -1, 1, lanes, {}}; order.blocks > 1
  // splits it into one per-pass publish KernelStage{0, p, blocks, lanes,
  // scratch} (scratch[p] sized for that pass's `blocks` block partials)
  // plus one merge KernelStage{0, passes.size(), 1, lanes, scratch} -- the
  // same fixed ascending cross-block order gridPass's own sequential/hook
  // path already folds in (ADR-0146). appendFoldStages owns only those
  // per-pass PARTIAL buffers: unlike a plain REDUCE row, whose merge stage
  // IS its output, this family's merge result feeds every output stage
  // below (which read P FINISHED pass scalars, not partials), so a further
  // `finished` buffer -- exactly today's one scratch buffer, sized `count`
  // -- is pushed after appendFoldStages and attached to the merge stage
  // (stages.stages.back(), the only one of appendFoldStages' created
  // stages that is not itself a publish stage) alongside its own per-pass
  // partial-buffer references. Every output stage below references ONLY
  // `finished`, never a partial buffer.
  int finished = -1;
  if (count != 0) {
    kernel_templates::appendFoldStages(stages, 0, 1, order, d.lossProgram.passes, d.loss.accumulatorType);
    finished = static_cast<int>(stages.scratch.size());
    stages.scratch.push_back(KernelScratch{static_cast<LongType>(count), d.loss.accumulatorType});
    stages.stages.back().scratch.push_back(finished);
  }
  // A sumsToWeightsShape output's own KernelStage.lanes is its SEGMENT
  // order's width, never the pass-fold's whole-row `order.lanes` above --
  // the same distinction segmentOrderOf's own doc draws. Computed once, only
  // when at least one output actually needs it.
  int segmentLanes = 0;
  for (size_t i = 0; i < d.lossProgram.outputs.size(); ++i) {
    const auto& output = d.lossProgram.outputs[i];
    if (output.sumsToWeightsShape && segmentLanes == 0)
      segmentLanes = static_cast<int>(loss_stage::segmentOrderOf(d, traits).lanes);
    stages.stages.push_back(KernelStage{1 + static_cast<int>(i), -1, d.slot.outputs[i].elements(),
        output.sumsToWeightsShape ? segmentLanes : 0,
        finished >= 0 ? std::vector<int>{finished} : std::vector<int>{}});
  }
  stages.staged = stages.stages.size() > 1;
  return stages;
}
inline void familyLaneTypes(FamilyTag<RowProgramKind::LOSS_REDUCTION>, const RowDispatch& d,
                             const KernelStage& stage, LaneTypes& types) {
  types.compute = d.loss.accumulatorType;
  // The pass stage (part 0) folds E and EWeighted, which native holds as arrays of the loss type
  // (LossReductionContract::outputType); only the fold's accumulator is wider.
  types.storage = stage.part > 0 ? loss_stage::bodyOutputType(d, static_cast<size_t>(stage.part - 1)) : d.loss.outputType;
  types.scalars = d.loss.scalars;
}

namespace loss_stage {
// E and its derivatives describe loss intermediates, not the final output buffer.
inline ExprGraph outputElementGraph(const RowDispatch& d, const LossElementProgram& element,
                                    size_t output, LossElementKind kind) {
  auto graph = lossElementGraphFor(element, kind, d.loss.isGrad);
  if (!d.loss.fp8BodyOutputs.empty() && bodyOutputType(d, output) != d.loss.outputType)
    return bindStorageRounds(graph, d.loss.outputType, d.loss.accumulatorType);
  return graph;
}

template <typename Lane>
typename Lane::Value inputValue(const kernel_templates::Emitter<Lane>& e, const LossReductionContract& c,
                                typename Lane::Value value, int source, DataType storage) {
  const DataType body = c.bodyInputType(source, storage);
  return needsIntermediateType(storage, body, c.accumulatorType)
             ? e.widen(e.narrow(value, body, storage), body)
             : e.widen(value, storage);
}

template <typename Lane>
typename Lane::Value outputValue(const kernel_templates::Emitter<Lane>& e, const RowDispatch& d,
                                 typename Lane::Value value, size_t output) {
  const DataType stored = d.slot.outputs.at(output).type;
  const DataType body = bodyOutputType(d, output);
  const auto compute = d.loss.accumulatorType;
  return needsIntermediateType(stored, body, compute) ? e.narrow(e.narrow(value, body, compute), stored, body)
                                                      : e.narrow(value, stored, compute);
}

// The stage's own admission: the admitter admitFamilyStage (below) runs after the program-primitive table's tokens.
template <typename Lane>
RouteVerdict admitStage(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStages& stages,
                        size_t s) {
  const auto& stage = stages.stages.at(s);
  RouteVerdict why = kernel_templates::requireTokens(tables.tensors,
      {TensorOp::WIDEN, TensorOp::NARROW, TensorOp::FILL, TensorOp::BROADCAST, TensorOp::RESHAPE});
  if (!why.empty()) return why;
  // Every storage conversion emitFamilyStage runs on every lane, as the lane's conversion pairs
  // (TensorLaneTable::conversionRejection, the rule MapTemplates.h's admitKernelExprMap applies):
  // including any materialized conversion between the accumulator and actual storage.
  const LossReductionContract& c = d.loss;
  const auto admitInput = [&](int source, DataType storage) {
    const DataType body = c.bodyInputType(source, storage);
    if (needsIntermediateType(storage, body, c.accumulatorType)) {
      auto reason = tables.tensors.conversionRejection(TensorOp::NARROW, storage, body);
      if (!reason.empty()) return reason;
      storage = body;
    }
    return tables.tensors.conversionRejection(TensorOp::WIDEN, storage, c.accumulatorType);
  };
  why = admitInput(c.predictionsSrc, c.inputType);
  if (why.empty()) why = admitInput(c.labelsSrc, c.labelsType);
  if (why.empty()) why = admitInput(c.weightsSrc, c.weightsType);
  for (size_t k = 0; why.empty() && k < d.lossProgram.outputs.size() && k < d.slot.outputs.size(); ++k) {
    const auto stored = d.slot.outputs[k].type;
    const auto body = bodyOutputType(d, k);
    auto from = c.accumulatorType;
    if (needsIntermediateType(stored, body, from)) {
      why = tables.tensors.conversionRejection(TensorOp::NARROW, from, body);
      from = body;
    }
    if (why.empty()) why = tables.tensors.conversionRejection(TensorOp::NARROW, from, stored);
  }
  if (!why.empty()) return why;
  if (!d.lossProgram.passes.empty()) {
    why = kernel_templates::admitPasses(lane, tables, d.lossProgram.passes, 2);
    if (!why.empty()) return why;
  }
  const auto element = d.loss.row->lossReductionAuthored.build();
  for (size_t k = 0; k < d.lossProgram.outputs.size(); ++k) {
    const auto& output = d.lossProgram.outputs[k];
    // A whole-space lane admits each output's graphs under the types its emission binds them
    // with (loss_stage::outputTypes); a streamed lane's stage already carries its own.
    const bool bindOutput = LaneWholeSpace<Lane>::value || !c.fp8BodyOutputs.empty();
    if (bindOutput) why = bindLaneTypes(lane, loss_stage::outputTypes(d, stage, k));
    // admitGraph (KernelTemplates.h) itself runs the ordered-pick fusion-
    // hazard check (FusionHazards.h via orderedPickRejection) on a non-null
    // exprs.pickContract(), the same check MapTemplates.h's admitKernelExprMap
    // always ran -- this used to be a LOSS_REDUCTION-local special case here
    // (hinge_loss's reluEquation, KernelSpecBuiltinRegistration.h, folds to
    // SelectCompareIdiom::MAX_SWAPPED and hits the hazard a fused Maximum's
    // post-op accumulator creates), now covered centrally for every family
    // that admits a body through admitGraph, not just this one.
    if (why.empty())
      why = kernel_templates::admitGraph(lane, tables.exprs,
                                         outputElementGraph(d, element, k, output.elementKind), 2);
    if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, output.epilogue,
                                                        2 + static_cast<int>(d.lossProgram.passes.size()));
    if (bindOutput) {
      const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
      if (why.empty()) why = restore;
    }
    if (!why.empty()) return why;
  }
  if constexpr (LaneWholeSpace<Lane>::value) {
    kernel_templates::PassGeometry geometry;
    // The same centrally dispatched order a streamed LOSS_REDUCTION stage already reads
    // (loss_stage::orderOf, used below at the non-whole-space branch) -- threaded here too so
    // admission and emitFamilyStage's whole-space emission (below) make the same reduceExpands
    // decision instead of one of them silently reading no order at all.
    const ReduceOrder order = loss_stage::orderOf(d, tables.traits);
    if (!d.lossProgram.passes.empty())
      why = kernel_templates::admitGeometry(lane, tables, d.lossProgram.passes, d.loss.dataShape,
                                            loss_stage::axesOf(d), d.loss.count, &order, geometry);
    for (const auto& output : d.lossProgram.outputs)
      if (why.empty() && output.sumsToWeightsShape)
        why = kernel_templates::admitPasses(lane, tables, {kernel_templates::termSumPass()}, 1);
    return why;
  } else {
    if (stage.part == 0)
      return admitStreamedLossReduction(lane, tables, d.loss, loss_stage::orderOf(d, tables.traits));
    if (d.lossProgram.outputs.at(static_cast<size_t>(stage.part - 1)).sumsToWeightsShape) {
      // The segment's own order (segmentOrderOf), never the whole-row order
      // orderOf gives the pass-fold above -- nativeLossBroadcastSegmentOrder's
      // own doc (KernelTemplates.h) explains why the two differ.
      const RouteVerdict foldIllegal =
          admitLossBroadcastSegmentFold(lane, tables, d.loss, loss_stage::segmentOrderOf(d, tables.traits));
      if (!foldIllegal.empty())
        return d.loss.row->name + ": dLdw's BROADCAST-weights axis-sum down to the weights shape: " + foldIllegal;
    }
    return "";
  }
}
}  // namespace loss_stage

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::LOSS_REDUCTION>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  // ADR-0151 §7 STAGE 1: the tokens are the program-primitive table's (ProgramPrimitives.cpp LOSS_REDUCTION entries,
  // row_dispatch::admitTabledFoldingStage), under the call's own facts: on a whole-space lane REDUCE_EXPANDED when the
  // passes fold in an order the lane expands (admitGeometry's reduceExpands over loss_stage::orderOf), on a
  // per-position lane FOLD_ORDER_CHUNKED_FOR_CALL (admitStreamedLossReduction's chunk guard). The stage's own checks
  // (conversions, graphs, orders, geometry) follow as the admitter.
  ProgramLaneFacts callFacts = 0;
  if constexpr (LaneWholeSpace<Lane>::value) {
    if (!d.lossProgram.passes.empty()) {
      const ReduceOrder order = loss_stage::orderOf(d, tables.traits);
      callFacts = row_dispatch::reduceExpandedCallFacts(kernel_templates::reduceExpands(tables, &order));
    }
  } else {
    callFacts = row_dispatch::foldOrderCallFacts(d, tables.traits);
  }
  return row_dispatch::admitTabledFoldingStage(tables, d, callFacts, [&]() -> RouteVerdict {
    return loss_stage::admitStage(lane, tables, d, stages, s);
  });
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::LOSS_REDUCTION>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  using Index = typename Lane::Index;
  const auto& c = d.loss;
  const auto& program = d.lossProgram;
  const auto& stage = stages.stages.at(s);
  const kernel_templates::Emitter<Lane> e{lane, tables};
  const int predictions = dispatchInputOf(d, c.predictionsSrc);
  const int labels = dispatchInputOf(d, c.labelsSrc);
  const int weights = dispatchInputOf(d, c.weightsSrc);
  const auto element = c.row->lossReductionAuthored.build();
  if constexpr (LaneWholeSpace<Lane>::value) {
    const Value prediction = loss_stage::inputValue(e, c, io.read(predictions, {}), c.predictionsSrc, c.inputType);
    const Value label = loss_stage::inputValue(e, c, io.read(labels, {}), c.labelsSrc, c.labelsType);
    const Value weightRead = loss_stage::inputValue(e, c, io.read(weights, {}), c.weightsSrc, c.weightsType);
    const Value weight = e.broadcast(weightRead, c.dataShape);
    const Value term = e.map(program.prologue, {prediction, label}, c.dataShape);
    kernel_templates::PassGeometry geometry;
    // Same order as admitFamilyStage's whole-space branch above, re-derived here from `d`/
    // `tables.traits` the same way (loss_stage::orderOf) so the admitted geometry and this
    // emission's runPasses never diverge on which association they fold.
    const ReduceOrder order = loss_stage::orderOf(d, tables.traits);
    if (!program.passes.empty()) {
      const RouteVerdict why = kernel_templates::admitGeometry(tables.tensors, program.passes, c.dataShape,
                                                             loss_stage::axesOf(d), c.count, &order, geometry);
      if (!why.empty()) THROW_EXCEPTION(why.c_str());
    }
    const auto passes = program.passes.empty() ? std::vector<Value>{} :
        kernel_templates::runPasses(e, program.passes, geometry, &order, std::vector<Value>{term, weight});
    for (size_t output = 0; output < program.outputs.size(); ++output) {
      const auto& out = program.outputs[output];
      const bool scalar = lossOutputIsWholeTensorOnly(c, out);
      const auto shape = scalar ? std::vector<LongType>{1} : c.dataShape;
      // This output's own types (loss_stage::outputTypes), the binding admitFamilyStage admitted
      // its graphs under.
      const RouteVerdict bound = bindLaneTypes(lane, loss_stage::outputTypes(d, stage, output));
      if (!bound.empty()) THROW_EXCEPTION(bound.c_str());
      std::vector<Value> inputs{scalar ? e.fill(shape, 0.0) :
          e.map(loss_stage::outputElementGraph(d, element, output, out.elementKind), {prediction, label}, shape)};
      for (const auto& pass : passes) inputs.push_back(e.broadcast(e.reshape(pass, std::vector<LongType>(shape.size(), 1)), shape));
      inputs.push_back(scalar ? (c.weightsKind == LossWeightsShape::SCALAR ?
          e.reshape(weightRead, shape) : e.fill(shape, 0.0)) : weight);
      Value value = e.map(out.epilogue, inputs, shape);
      if (out.sumsToWeightsShape) value = finalizeLossReductionOutput(lane, tables, c, out, value);
      io.write(static_cast<int>(output), {},
               loss_stage::outputValue(e, d, e.reshape(value, d.slot.outputs[output].shape), output));
      const RouteVerdict restored = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
      if (!restored.empty()) THROW_EXCEPTION(restored.c_str());
    }
    if (epilogue) epilogue();
  } else {
    const auto weightsAt = [&](const std::vector<Index>& coords) {
      std::vector<Index> at;
      const size_t rank = d.slot.inputs.at(static_cast<size_t>(weights)).shape.size();
      for (size_t i = 0; i < rank; ++i)
        at.push_back(c.weightsShape[i] == 1 ? io.constant(0) : coords[coords.size() - rank + i]);
      return loss_stage::inputValue(e, c, io.read(weights, at), c.weightsSrc, c.weightsType);
    };
    const auto inputsAt = [&](Index flat) {
      const auto coords = row_dispatch::coordinatesOf(c.dataShape, flat, 'c', io);
      return std::vector<Value>{loss_stage::inputValue(e, c, io.read(predictions, coords), c.predictionsSrc, c.inputType),
                                loss_stage::inputValue(e, c, io.read(labels, coords), c.labelsSrc, c.labelsType),
                                weightsAt(coords)};
    };
    const ReduceOrder order = loss_stage::orderOf(d, tables.traits);
    if (stage.part == 0) {
      // This branch folds program.passes inline (its own stream binding +
      // accumulatorType, not emitStreamedLossReductionPasses' inputType/
      // default source -- a deliberate difference, not something to collapse
      // into that shared helper). It must still never run unadmitted: the row
      // dispatcher calls admitFamilyStage before emitFamilyStage, so this is
      // normally a fast re-check, but a defensive re-verification here keeps
      // this emission path self-certifying exactly like emitContract /
      // emitStreamedContract (KernelTemplates.h) and
      // emitLossBroadcastSegmentFold (below) already are -- it can never be
      // called correctly from anywhere admitStreamedLossReduction would
      // reject.
      const RouteVerdict lossIllegal = admitStreamedLossReduction(lane, tables, c, order);
      if (!lossIllegal.empty()) {
        const std::string message =
            "an unadmitted streamed loss reduction reached its template: " + lossIllegal.text();
        THROW_EXCEPTION(message.c_str());
      }
      DispatchIO<Lane>* pio = &io;
      // Both streams use the same safe C-order data position. Padding is
      // masked by the shared fold; no loader reads outside the operands.
      for (int stream = 0; stream < 2; ++stream)
        lane.bindStream(stream, [&, pio, stream](Index at, char) {
          const auto in = inputsAt(row_dispatch::clampBelow(at, c.count, *pio));
          return stream == 0 ? e.map(program.prologue, {in[0], in[1]}, {}) : in[2];
        });
      // These streams already hold COMPUTE values (E is an expression, not
      // raw prediction storage). Preserve that type for mixed/low precision.
      const kernel_templates::StreamElements<Lane> source = [&](const kernel_templates::Affine<Value>& at,
                                                                 const std::vector<LongType>& shape) {
        return std::vector<Value>{e.chunk(at, shape, 0), e.chunk(at, shape, 1)};
      };
      const auto geometry = kernel_templates::streamedGeometry(std::vector<LongType>{1}, c.count, order);
      const auto passes = kernel_templates::runStreamedPasses(e, program.passes, geometry, order,
                                                               c.accumulatorType, 2, &source);
      // appendFoldStages (LossStageHooks.h's familyStages, above) splits
      // this part into one per-pass publish KernelStage (order.blocks > 1)
      // plus a merge KernelStage, the SAME split reduceStagesOf gives a
      // plain REDUCE row. runStreamedPasses above already ran gridPass's
      // complete, bit-exact GRID fold (sequential e.loop, or a lane's own
      // gridPrograms hook) in this ONE call regardless of which KernelStage
      // dispatched it here -- exactly the call RowDispatchTemplates.h's own
      // REDUCE case makes once per KernelStage before its own
      // `if (stage.publishes()) return;` -- so a publish stage's `passes`
      // here is a legitimate, correctly-computed, discarded duplicate of
      // the merge stage's own `passes`, never a partial result; only the
      // merge stage (stage.publishes() == false) stores them onward, into
      // the `finished` scratch buffer familyStages attached to its own
      // scratch list (never one of the per-pass partial buffers a publish
      // stage's scratch list names instead).
      if (stage.publishes()) return;
      // A lane numbers scratch by place in stage.scratch: `finished` is last.
      const int finished = io.scratchBase + static_cast<int>(stage.scratch.size()) - 1;
      io.leader([&]() {
        for (size_t q = 0; q < passes.size(); ++q)
          lane.storeScratch(finished, io.constant(q), e.narrow(e.reshape(passes[q], {}), c.accumulatorType));
      });
      return;
    }
    const size_t output = static_cast<size_t>(stage.part - 1);
    const auto& out = program.outputs[output];
    std::vector<Value> passes;
    if (!program.passes.empty()) {
      // An output stage binds only `finished`, at place 0.
      const int finished = io.scratchBase;
      for (size_t q = 0; q < program.passes.size(); ++q)
        passes.push_back(e.widen(lane.loadScratch(finished, io.constant(q)), c.accumulatorType));
    }
    const ExprGraph outputElement = loss_stage::outputElementGraph(d, element, output, out.elementKind);
    const auto valueAt = [&](Index at) {
      auto in = inputsAt(at);
      std::vector<Value> inputs{e.map(outputElement, {in[0], in[1]}, {})};
      inputs.insert(inputs.end(), passes.begin(), passes.end());
      inputs.push_back(in[2]);
      return e.map(out.epilogue, inputs, {});
    };
    Value result;
    if (out.sumsToWeightsShape) {
      const int stream = static_cast<int>(d.slot.inputs.size() + d.runtimeState.size());
      const auto axes = lossBroadcastAxesOf(c);
      const auto extent = lossBroadcastSegmentExtent(c.dataShape, axes);
      const FlatOffsetArith<Index> arithmetic{
          [&](int64_t v) { return io.constant(v); }, [&](Index a, Index b) { return io.add(a, b); },
          [&](Index a, Index b) { return io.multiply(a, b); }, [&](Index a, Index b) { return io.divide(a, b); },
          [&](Index a, Index b) { return io.remainder(a, b); }};
      lane.bindStream(stream, [&](Index at, char) {
        return valueAt(lossBroadcastFlatOffset(arithmetic, c.dataShape, axes, io.row(),
                                                row_dispatch::clampBelow(at, extent, io)));
      });
      const kernel_templates::StreamElements<Lane> source = [&](const kernel_templates::Affine<Value>& at,
                                                                const std::vector<LongType>& shape) {
        return std::vector<Value>{e.chunk(at, shape, stream)};
      };
      // The segment's own order (segmentOrderOf), never `order` above (the
      // pass-fold's whole-row order) -- nativeLossBroadcastSegmentOrder's own
      // doc (KernelTemplates.h) explains why the two differ.
      result = e.reshape(emitLossBroadcastSegmentFold(lane, tables, c, {1},
                                                      loss_stage::segmentOrderOf(d, tables.traits), source), {});
    } else {
      result = valueAt(lossOutputIsWholeTensorOnly(c, out) ? io.constant(0) : io.row());
    }
    row_dispatch::storeMemberRegion(stage, io, [&]() {
      io.write(static_cast<int>(output), row_dispatch::coordinatesOf(d.slot.outputs[output].shape, io.row(), 'c', io),
               loss_stage::outputValue(e, d, result, output));
    }, epilogue);
  }
}

}  // namespace kernelspec
}  // namespace sd
#endif
