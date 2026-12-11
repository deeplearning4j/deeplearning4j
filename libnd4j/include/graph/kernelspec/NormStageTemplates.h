/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_NORM_STAGE_TEMPLATES_H
#define LIBND4J_NORM_STAGE_TEMPLATES_H
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/LayoutIndexTemplates.h>
#include <graph/kernelspec/RowDispatch.h>

namespace sd { namespace kernelspec {

// The address space of a row fold: kept dimensions in C order, followed by
// the summed dimensions in C order. This also describes parameter-gradient
// folds; a backend never reconstructs normalization coordinates.
template <typename Index, typename Primitives>
std::vector<Index> normFoldCoordinates(const NormContract& c, const std::vector<int>& axes,
                                       Index row, Index position, Primitives& p) {
  std::vector<Index> coords(c.inputShape.size());
  for (int d = static_cast<int>(coords.size()) - 1; d >= 0; --d) {
    const auto extent = p.constant(std::max<LongType>(1, c.inputShape[d]));
    auto& linear = std::find(axes.begin(), axes.end(), d) == axes.end() ? row : position;
    coords[d] = p.remainder(linear, extent);
    linear = p.divide(linear, extent);
  }
  return coords;
}

// The same projection is used by the carrier ABI and the actual READ. -1
// denotes a broadcast coordinate (zero), never a backend-invented axis map.
inline std::vector<int> normParameterAxes(const NormContract& c, size_t parameter) {
  const auto& param = c.params.at(parameter);
  if (param.axis == kNormScalarParam) return std::vector<int>(param.shape.size(), -1);
  if (param.shape.size() == c.inputShape.size() || (param.shape.empty() && param.elementwise())) {
    std::vector<int> axes(c.inputShape.size());
    for (size_t d = 0; d < axes.size(); ++d)
      axes[d] = !param.shape.empty() && param.shape[d] == 1 ? -1 : static_cast<int>(d);
    return axes;
  }
  if (param.axis >= 0 && param.shape.size() <= 1)
    return {param.shape.size() == 1 && param.shape[0] == 1 ? -1 : param.axis};
  THROW_EXCEPTION("normalization parameter has no central coordinate map");
}

template <typename Index, typename Primitives>
std::vector<Index> normParameterCoordinates(const NormContract& c, size_t parameter,
                                            const std::vector<Index>& coords, Primitives& p) {
  const auto& param = c.params.at(parameter);
  if (param.axis == kNormRowParam || param.axis == kNormFlatParam) {
    // The operand's own coordinates of one logical C-order linear index: the row's (the kept
    // dimensions' flattening) for a per-row operand, the element's own for an operand of the
    // input's length in another shape.
    Index linear = p.constant(0);
    for (size_t d = 0; d < coords.size(); ++d) {
      if (param.axis == kNormRowParam && std::find(c.axes.begin(), c.axes.end(), static_cast<int>(d)) != c.axes.end())
        continue;
      linear = p.add(p.multiply(linear, p.constant(c.inputShape[d])), coords[d]);
    }
    return layoutDecomposeLinear(param.shape, linear, false, p);
  }
  std::vector<Index> result;
  for (int axis : normParameterAxes(c, parameter)) result.push_back(axis < 0 ? p.constant(0) : coords.at(axis));
  return result;
}

template <typename Lane>
typename Lane::Value normStageExpression(Lane& lane, const KernelLane<Lane>& tables,
                                          const ExprGraph& graph, std::vector<typename Lane::Value> inputs) {
  lane.bind(graph, std::move(inputs));
  const auto result = emitExpr(lane, tables.exprs, graph);
  if (!result.success) THROW_EXCEPTION(result.error.c_str());
  return result.value;
}

// IO supplies index arithmetic, raw READ/STORE, a lane-position loop, a row
// leader region, and CHUNK binding. No IO method is a normalization operation.
template <typename Lane, typename IO, typename Index>
std::vector<typename Lane::Value> normStageInputs(Lane& lane, const KernelLane<Lane>& tables,
                                                 const NormContract& c, const NormProgram& program,
                                                 const std::vector<Index>& coords, IO& io) {
  const kernel_templates::Emitter<Lane> e{lane, tables};
  // Each operand as the program computes on it (normOperandValue): widened
  // from its stored type, through the output's type first when the op
  // converts it (NormParam::viaOutput).
  std::vector<typename Lane::Value> inputs{
      normOperandValue(e, c, io.read(0, coords), c.inputType, c.inputViaOutput)};
  for (size_t p = 0; p < c.params.size(); ++p)
    inputs.push_back(normOperandValue(e, c, io.read(1 + p, normParameterCoordinates(c, p, coords, io)),
                                      c.params[p].type, c.params[p].viaOutput));
  if (program.hasPrologue()) inputs[0] = normStageExpression(lane, tables, program.prologue, inputs);
  return inputs;
}

template <typename Value>
std::vector<Value> normStageEpilogueInputs(const std::vector<Value>& inputs, const std::vector<Value>& passes) {
  std::vector<Value> result{inputs.front()};
  result.insert(result.end(), passes.begin(), passes.end());
  result.insert(result.end(), inputs.begin() + 1, inputs.end());
  return result;
}

// The position `at` along the normalized axis as a value in the accumulator type
// (NormProgram::positionInput): the lane's exact scalar index/value bridge, widened from its INT64 value. Exact
// up to the accumulator's mantissa, which the contract bounds the class count by (describeDistillationContractCore);
// admitNormRowStatistics asks the bridge and the WIDEN pair of every lane that runs a program with one.
// WIDEN's type is the operand's storage (KernelLaneTables.h: "operands[0] in storage `type` -> the compute
// type"), and the bridge's value is the INT64 position, so the WIDEN names INT64 -- the pair admission asks
// (conversionRejection(WIDEN, INT64, accumulator)). Naming the accumulator instead told a lane the position
// already held it: PTX passes a DOUBLE operand through, so at F64 the position's integer bits read as a
// double (0 stayed 0.0, every other class a subnormal) and the gradient's class == label never held.
template <typename Lane, typename Index>
typename Lane::Value normPositionValue(Lane& lane, const KernelLane<Lane>& tables, const NormContract& c,
                                       const Index& at) {
  if constexpr (!LaneIndexBridge<Lane>::available) {
    THROW_EXCEPTION("a position input reached a lane with no scalar index/value bridge (admitNormRowStatistics)");
  } else {
    const kernel_templates::Emitter<Lane> e{lane, tables};
    return e.widen(LaneIndexBridge<Lane>::value(lane, at), DataType::INT64);
  }
}

// `lanes` is the stage's cooperating invocations per row (KernelStage::lanes),
// not the fold order's width: a HOST_CHUNKS stage folds a {lanes, group}
// tree on its one invocation, so its passes stay the scalars the fold left.
// `accumulation`: the region a pass accumulating apart from the row's type runs in
// (kernel_templates::AccumulatorRegion).
template <typename Lane, typename IO>
void emitNormRowStage(Lane& lane, const KernelLane<Lane>& tables, const NormContract& c,
                       const ReduceOrder& order, int lanes, IO& io, bool statistics,
                       const kernel_templates::AccumulatorRegion* accumulation = nullptr) {
  const auto program = normProgramOf(*c.row, static_cast<int>(c.params.size()));
  const kernel_templates::Emitter<Lane> e{lane, tables};
  using Index = decltype(io.row());
  // CHUNK is padded by the fold geometry. Read an in-range element even for
  // a masked final chunk, just as the generic fold's READ contract requires.
  for (int s = 0; s < program.streams; ++s) {
    io.bindStream(s, [&, s](Index at) {
      at = io.select(io.less(at, io.constant(c.count)), at, io.constant(std::max<LongType>(0, c.count - 1)));
      const auto coords = normFoldCoordinates(c, c.axes, io.row(), at, io);
      if (s == 0 && !program.hasPrologue())
        return normOperandValue(e, c, io.read(0, coords), c.inputType, c.inputViaOutput);
      if (s > 0) {
        const size_t p = static_cast<size_t>(s - 1);
        return normOperandValue(e, c, io.read(1 + p, normParameterCoordinates(c, p, coords, io)),
                                c.params.at(p).type, c.params.at(p).viaOutput);
      }
      return normStageInputs(lane, tables, c, program, coords, io).at(0);
    });
  }
  auto passes = emitStreamedNormPasses(lane, tables, c, {1}, order, accumulation);
  // Every invocation publishes before entering a divergent position loop.
  if (lanes > 1)
    for (auto& pass : passes) pass = e.broadcast(pass, {static_cast<LongType>(lanes)});
  if (statistics) io.leader([&]() {
    const auto statisticAt = [&](size_t q) {
      return io.add(io.multiply(io.row(), io.constant(program.rowStats())), io.constant(q));
    };
    for (size_t q = 0; q < passes.size(); ++q) io.writeScratch({statisticAt(q)}, passes[q]);
    if (!program.hasGather()) return;
    // The gathered row term (NormProgram::gatherParam): the parameter's value at this row, the
    // data operand's element at the class that value names, and the term over both and the row's
    // passes. The read position is data (a value in the accumulator type), so it crosses to an
    // index through the one exact integral narrowing and the lane's index bridge, which
    // admitNormRowStatistics requires of the lane.
    if constexpr (LaneIndexBridge<Lane>::available) {
      using Value = typename Lane::Value;
      const size_t gather = static_cast<size_t>(program.gatherParam);
      auto coords = normFoldCoordinates(c, c.axes, io.row(), io.constant(0), io);
      const Value parameter =
          normOperandValue(e, c, io.read(1 + program.gatherParam, normParameterCoordinates(c, gather, coords, io)),
                           c.params[gather].type, c.params[gather].viaOutput);
      const Value position = normStageExpression(lane, tables, program.gatherIndex, {parameter});
      coords[static_cast<size_t>(c.axes.back())] =
          LaneIndexBridge<Lane>::index(lane, e.narrow(position, DataType::INT64, c.accumulatorType));
      const Value element = normOperandValue(e, c, io.read(0, coords), c.inputType, c.inputViaOutput);
      std::vector<Value> inputs{parameter, element};
      inputs.insert(inputs.end(), passes.begin(), passes.end());
      io.writeScratch({statisticAt(passes.size())},
                      normStageExpression(lane, tables, program.gatherTerm, std::move(inputs)));
    } else {
      THROW_EXCEPTION("a gathered row term reached a lane with no index bridge (admitNormRowStatistics)");
    }
  });
  // A row-statistics program stores no element: the rows fold (emitNormRowsFoldStage) is its result.
  if (program.hasRowFolds()) return;
  // Gradients summing one term per element (normParamWrittenByRowStage): this
  // position is the only one each such element sums.
  std::vector<size_t> rowWritten;
  for (size_t k = 0; k < program.paramOutputs.size() && k < c.paramOutputTypes.size(); ++k)
    if (normParamWrittenByRowStage(c, program, k)) rowWritten.push_back(k);
  io.positions([&](Index at) {
    const auto coords = normFoldCoordinates(c, c.axes, io.row(), at, io);
    const auto inputs = normStageInputs(lane, tables, c, program, coords, io);
    auto epilogueInputs = normStageEpilogueInputs(inputs, passes);
    // A program with a position input reads the element's class last (NormProgram::positionInput).
    if (program.positionInput) epilogueInputs.push_back(normPositionValue(lane, tables, c, at));
    const auto value = normStageExpression(lane, tables, program.epilogue, epilogueInputs);
    io.write(0, coords, e.narrow(value, c.outputType, c.accumulatorType));
    if (c.hiddenSlot >= 0) io.write(1, coords, e.narrow(inputs.front(), c.dataType(), c.accumulatorType));
    if (rowWritten.empty()) return;
    // The element's linear index over the input in C order: the gradient stage's
    // row (emitNormParameterStage), its kept dimensions being every dimension here.
    Index flat = io.constant(0);
    for (size_t d = 0; d < coords.size(); ++d)
      flat = io.add(io.multiply(flat, io.constant(c.inputShape[d])), coords[d]);
    for (const size_t k : rowWritten) {
      const auto term = normStageExpression(lane, tables, program.paramOutputs[k].term, epilogueInputs);
      // The one-term sum every such gradient stores, unless the program stores the term itself
      // (NormParamOutput::direct: distillation_kl_loss_grad's teacher gradient).
      const auto stored = program.paramOutputs[k].direct
                              ? term
                              : normStageExpression(lane, tables, kernel_templates::oneTermSumGraph(), {term});
      io.write(1 + static_cast<int>(k), layoutDecomposeLinear(c.paramOutputShapes.at(k), flat, false, io),
               e.narrow(stored, c.paramOutputTypes.at(k), c.accumulatorType));
    }
  });
}

template <typename Lane, typename IO>
void emitNormParameterStage(Lane& lane, const KernelLane<Lane>& tables, const NormContract& c,
                             int gradient, const ReduceOrder& order, IO& io,
                             const kernel_templates::AccumulatorRegion* accumulation = nullptr) {
  const auto program = normProgramOf(*c.row, static_cast<int>(c.params.size()));
  const auto& output = program.paramOutputs.at(gradient);
  const auto axes = normParamSumAxes(c, output.like);
  // A perSlice term is read once, at the first summed position (NormParamOutput::perSlice).
  const auto count = normParamOutputSumCount(c, output);
  const kernel_templates::Emitter<Lane> e{lane, tables};
  using Index = decltype(io.row());
  io.bindStream(0, [&](Index at) {
    at = io.select(io.less(at, io.constant(count)), at, io.constant(std::max<LongType>(0, count - 1)));
    const auto coords = normFoldCoordinates(c, axes, io.row(), at, io);
    const auto inputs = normStageInputs(lane, tables, c, program, coords, io);
    Index row = io.constant(0);
    for (int d = 0; d < static_cast<int>(c.inputShape.size()); ++d)
      if (std::find(c.axes.begin(), c.axes.end(), d) == c.axes.end())
        row = io.add(io.multiply(row, io.constant(c.inputShape[d])), coords[d]);
    const auto base = io.multiply(row, io.constant(program.passes.size()));
    std::vector<typename Lane::Value> passes;
    for (size_t q = 0; q < program.passes.size(); ++q)
      passes.push_back(e.widen(io.readScratch({io.add(base, io.constant(q))}), c.accumulatorType));
    return normStageExpression(lane, tables, output.term, normStageEpilogueInputs(inputs, passes));
  });
  const auto sum = emitStreamedNormParamOutput(lane, tables, c, gradient, {1}, order, accumulation);
  io.leader([&]() {
    const auto coords = layoutDecomposeLinear(c.paramOutputShapes.at(gradient), io.row(), false, io);
    io.write(1 + gradient, coords, e.narrow(sum, c.paramOutputTypes.at(gradient), c.accumulatorType));
  });
}

// ── windowed normalization (NormProgram::windowed: lrn, lrn_bp) ─────────────
// Every position of the normalized axis folds its OWN window of that axis, the
// serial chain one thread runs natively (nativeNormOrder, helpers/cpu/lrn.cpp):
// a LOOP of the window's rounds that takes one element a round, from the first
// position the clipped window holds. The rounds past the positions the window
// holds take the SUM identity -- the element is SELECTed to 0 under BELOW, and
// adding +0 to the accumulator changes no bit of it -- so the chain is exactly
// native's `for (s = begin; s < end; ++s) window += ...`.
// Two stages (normStagesOf), each row one invocation sweeping its positions:
//   stage 0  folds every own window and the staged term, and keeps them per
//            position in the stage's one scratch (normWindowEntries);
//   stage 1  reads them back, folds the staged pass over its MIRRORED window
//            when the program has one, and writes the output.
// No output is written before every position's window of the input has been
// read, so the output may be the input view.

// One position's clipped window: the first position it holds and how many it
// holds, in Index arithmetic. The own window of position `at` is
// [at - before, at + after], the mirrored one [at - after, at + before], both
// clipped to [0, count).
template <typename Index>
struct NormWindowSpan {
  Index first;
  Index taps;
};

template <typename IO, typename Index>
NormWindowSpan<Index> normWindowSpan(const NormContract& c, bool mirrored, const Index& at, IO& io) {
  const LongType before = mirrored ? c.windowAfter() : c.windowBefore();
  const LongType after = mirrored ? c.windowBefore() : c.windowAfter();
  const Index first =
      io.select(io.less(at, io.constant(before)), io.constant(0), io.subtract(at, io.constant(before)));
  const Index reach = io.add(at, io.constant(after + 1));
  const Index end = io.select(io.less(reach, io.constant(c.count)), reach, io.constant(c.count));
  return NormWindowSpan<Index>{first, io.subtract(end, first)};
}

// The stage scratch's address of entry `entry` of position `at` of this row
// (normWindowEntries per position, the passes in order, then the staged term).
template <typename IO, typename Index>
Index normWindowScratchAt(const NormContract& c, LongType entries, LongType entry, const Index& at, IO& io) {
  const Index position = io.add(io.multiply(io.row(), io.constant(c.count)), at);
  return io.add(io.multiply(position, io.constant(entries)), io.constant(entry));
}

// The stream-0 position a fold's tap reaches: `first` + `tap`, held in the row
// (a tap past the positions the window holds is masked by the fold, but its
// read stays in range).
template <typename IO, typename Index>
Index normWindowTapAt(const NormContract& c, const NormWindowSpan<Index>& window, const Index& tap, IO& io) {
  const Index reach = io.add(window.first, tap);
  return io.select(io.less(reach, io.constant(c.count)), reach, io.constant(std::max<LongType>(0, c.count - 1)));
}

// `pass` folded over one position's window: stream 0, bound by the caller to
// read the element at each tap position, in the serial order {1, 1, 1}. The
// chunk of round k is tap `first + k`; its element is masked to 0 past the
// positions the window holds (k >= window.taps) by BELOW over the affine bound
// `taps - (offset + sum scales * rounds)`.
template <typename Lane, typename Index>
typename Lane::Value emitNormWindowFold(Lane& lane, const KernelLane<Lane>& tables, const NormContract& c,
                                        const ReducePass& pass, const NormWindowSpan<Index>& window,
                                        const kernel_templates::AccumulatorRegion* accumulation) {
  using Value = typename Lane::Value;
  if constexpr (!LaneIndexBridge<Lane>::available) {
    THROW_EXCEPTION("a windowed normalization reached a lane with no scalar index/value bridge");
  } else {
    const std::vector<ReducePass> passes{pass};
    const kernel_templates::Emitter<Lane> e =
        kernel_templates::accumulationEmitter(lane, tables, passes, accumulation);
    const ReduceOrder serial{1, 1, 1, 0};
    const kernel_templates::PassGeometry geometry =
        kernel_templates::streamedGeometry(dispatchLead(), c.windowRounds(), serial);
    const Value taps = LaneIndexBridge<Lane>::value(lane, window.taps);
    const kernel_templates::StreamElements<Lane> source = [&](const kernel_templates::Affine<Value>& start,
                                                              const std::vector<LongType>& shape) {
      kernel_templates::Affine<Value> held = kernel_templates::Affine<Value>::at(-start.offset).plus(taps, 1);
      for (size_t k = 0; k < start.rounds.size(); ++k) held = held.plus(start.rounds[k], -start.scales[k]);
      const Value element = e.widen(e.chunk(start, shape, 0), c.accumulatorType);
      return std::vector<Value>{e.select(e.below(shape, held), element, e.fill(shape, 0.0))};
    };
    return kernel_templates::runStreamedPasses(e, passes, geometry, serial, c.accumulatorType, 1, &source).at(0);
  }
}

// Stage `stage` of a windowed normalization (normStagesOf).
template <typename Lane, typename IO>
void emitNormWindowStage(Lane& lane, const KernelLane<Lane>& tables, const NormContract& c, int stage, IO& io,
                         const kernel_templates::AccumulatorRegion* accumulation = nullptr,
                         int scratchSlot = -1) {
  using Value = typename Lane::Value;
  using Index = decltype(io.row());
  const auto program = normProgramOf(*c.row, static_cast<int>(c.params.size()));
  if (!program.windowed || (stage != 0 && stage != 1))
    THROW_EXCEPTION("a windowed normalization stage reached a program that does not window its passes");
  const kernel_templates::Emitter<Lane> e{lane, tables};
  const LongType entries = normWindowEntries(program);
  // The passes before the staged pass fold the element over the own window; the
  // staged pass (when there is one) folds the staged term over the mirrored one.
  const size_t own = program.hasStagedTerm() ? static_cast<size_t>(program.stagedPass) : program.passes.size();
  const auto readWindowScratch = [&](const Index& offset) -> Value {
    return scratchSlot >= 0 ? io.lane.loadScratch(scratchSlot, offset) : io.readScratch({offset});
  };
  const auto writeWindowScratch = [&](const Index& offset, const Value& value) {
    if (scratchSlot >= 0)
      io.lane.storeScratch(scratchSlot, offset, value);
    else
      io.writeScratch({offset}, value);
  };
  if (stage == 0) {
    io.positions([&](Index at) {
      const NormWindowSpan<Index> window = normWindowSpan(c, false, at, io);
      io.bindStream(0, [&](Index tap) {
        const auto coords = normFoldCoordinates(c, c.axes, io.row(), normWindowTapAt(c, window, tap, io), io);
        return normOperandValue(e, c, io.read(0, coords), c.inputType, c.inputViaOutput);
      });
      std::vector<Value> values;
      for (size_t q = 0; q < own; ++q)
        values.push_back(emitNormWindowFold(lane, tables, c, program.passes[q], window, accumulation));
      if (program.hasStagedTerm()) {
        const auto coords = normFoldCoordinates(c, c.axes, io.row(), at, io);
        const auto inputs = normStageInputs(lane, tables, c, program, coords, io);
        const Value term =
            normStageExpression(lane, tables, program.stagedTerm, normStageEpilogueInputs(inputs, values));
        values.push_back(term);
      }
      for (size_t k = 0; k < values.size(); ++k)
        writeWindowScratch(normWindowScratchAt(c, entries, static_cast<LongType>(k), at, io), values[k]);
    });
    return;
  }
  io.positions([&](Index at) {
    const auto coords = normFoldCoordinates(c, c.axes, io.row(), at, io);
    const auto inputs = normStageInputs(lane, tables, c, program, coords, io);
    std::vector<Value> values;
    for (size_t q = 0; q < own; ++q)
      values.push_back(e.widen(
          readWindowScratch(normWindowScratchAt(c, entries, static_cast<LongType>(q), at, io)), c.accumulatorType));
    if (program.hasStagedTerm()) {
      const NormWindowSpan<Index> window = normWindowSpan(c, true, at, io);
      io.bindStream(0, [&](Index tap) {
        return e.widen(readWindowScratch(normWindowScratchAt(c, entries, static_cast<LongType>(own),
                                                             normWindowTapAt(c, window, tap, io), io)),
                       c.accumulatorType);
      });
      values.push_back(emitNormWindowFold(lane, tables, c, program.passes[static_cast<size_t>(program.stagedPass)],
                                          window, accumulation));
    }
    const Value result =
        normStageExpression(lane, tables, program.epilogue, normStageEpilogueInputs(inputs, values));
    io.write(0, coords, e.narrow(result, c.outputType, c.accumulatorType));
  });
}

// ── row-statistics normalization (NormProgram::rowFolds: distillation_kl_loss) ──
// Two stages over the one scratch (normStagesOf). Stage 0 is emitNormRowStage with `statistics`:
// each row's passes -- and its gathered term -- kept as rowStats() accumulator values at
// scratch[row * rowStats() + statistic]. Stage 1, this one, is ONE row: statistic
// `rowFolds[k]` of every row is the stream of one SUM fold over the rows in `order`
// (nativeNormRowsOrder: kdLossKernel's block, helpers/cpu/distillation_kl_loss.cpp's rowBlockFold),
// the sums are the INPUTs of the rows epilogue, and its one value is stored as the output.
template <typename Lane, typename IO>
void emitNormRowsFoldStage(Lane& lane, const KernelLane<Lane>& tables, const NormContract& c,
                           const ReduceOrder& order, IO& io,
                           const kernel_templates::AccumulatorRegion* accumulation = nullptr) {
  (void)accumulation;
  const auto program = normProgramOf(*c.row, static_cast<int>(c.params.size()));
  const kernel_templates::Emitter<Lane> e{lane, tables};
  using Index = decltype(io.row());
  const LongType rows = normRowCount(c);
  const LongType statistics = static_cast<LongType>(program.rowStats());
  std::vector<typename Lane::Value> sums;
  for (const int statistic : program.rowFolds) {
    io.bindStream(0, [&, statistic](Index at) {
      at = io.select(io.less(at, io.constant(rows)), at, io.constant(std::max<LongType>(0, rows - 1)));
      return e.widen(io.readScratch({io.add(io.multiply(at, io.constant(statistics)), io.constant(statistic))}),
                     c.accumulatorType);
    });
    sums.push_back(kernel_templates::runStreamedPasses(e, {kernel_templates::termSumPass()},
                                                       kernel_templates::streamedGeometry({1}, rows, order), order,
                                                       c.accumulatorType, /*numStreams=*/1)
                       .front());
  }
  io.leader([&]() {
    const auto loss = normStageExpression(lane, tables, program.rowsEpilogue, sums);
    io.write(0, std::vector<Index>(c.outputShape.size(), io.constant(0)), e.narrow(loss, c.outputType, c.accumulatorType));
  });
}

// Empty when `lane` emits the stages of a row-statistics normalization: the streamed fold's
// tokens (admitStreamedNormPasses'), the program's graphs (statistics, gathered term, rows
// epilogue -- or, for the gradient, the student's epilogue and the teacher's gradient), the loss's
// rows fold's one-term SUM, and -- for the hard-label term -- the labels' widening into the
// accumulator and the exact scalar index/value bridge the class position crosses by: to an address
// (the loss's gathered row term: the accumulator's narrowing to the INT64 class position) or to a
// value (the gradient's position input: the INT64 position's widening into the accumulator).
template <typename Lane>
RouteVerdict admitNormRowStatistics(Lane& lane, const KernelLane<Lane>& tables, const NormContract& contract,
                                    const kernel_templates::AccumulatorRegion* accumulation = nullptr) {
  if (!contract.supported()) return contract.reason;
  // The program's own row-statistics predicates, never the row's op identity (ADR-0184
  // decision 3): the loss keeps per-row statistics and folds them across the rows
  // (NormProgram::rowFolds), the gradient reads them back at every element (positionInput).
  const int numParams = static_cast<int>(contract.params.size());
  const NormProgram program = normProgramOf(*contract.row, numParams);
  if (!program.hasRowFolds() && !program.positionInput)
    return contract.row->name + " states no row statistics";
  if (tables.tensors.mode(TensorOp::REDUCE) != TensorTokenMode::EXPAND)
    return std::string(tables.tensors.laneName()) + " folds row statistics only through an expanded REDUCE";
  // The loss folds each row's statistics and then its rows (two declared trees); its gradient folds each row's
  // statistics only (one tree) and reads them back at every element.
  const bool loss = program.hasRowFolds();
  ReduceOrder order, rowsOrder;
  RouteVerdict illegal = nativeNormOrder(contract, order);
  if (illegal.empty() && loss) illegal = nativeNormRowsOrder(contract, rowsOrder);
  if (!illegal.empty()) return illegal;
  std::vector<const ReduceOrder*> folds{&order};
  if (loss) folds.push_back(&rowsOrder);
  for (const ReduceOrder* fold : folds) {
    if (!kernel_templates::powerOfTwo(fold->lanes) || !kernel_templates::powerOfTwo(fold->group) || fold->blocks < 1)
      return std::string(tables.tensors.laneName()) +
             " folds row statistics, and the declared order is no power-of-two one-block tree";
    if (fold->chunks > 1 && !kernel_templates::LaneChunkedFold<Lane>::value)
      return std::string(tables.tensors.laneName()) + " folds row statistics whose order merges " +
             std::to_string(fold->chunks) + " chunks, and this lane has no chunk fold";
  }
  illegal = admitNormProgram(lane, tables, program, numParams, nullptr, accumulation);
  if (!illegal.empty()) return contract.row->name + ": " + illegal;
  illegal = admitNormOperandConversions(tables, contract);
  if (!illegal.empty()) return illegal;
  if (loss) {
    illegal = kernel_templates::admitPasses(lane, tables, {kernel_templates::termSumPass()}, /*numStreams=*/1);
    if (!illegal.empty()) return contract.row->name + " rows fold: " + illegal;
  }
  if (program.hasGather()) {
    if constexpr (!LaneIndexBridge<Lane>::available) {
      return contract.row->name + ": " + std::string(tables.tensors.laneName()) +
             " has no exact scalar index/value bridge (LaneIndexBridge), which the hard-label class position crosses "
             "to an address by";
    } else {
      const DataType labels = contract.params.at(static_cast<size_t>(program.gatherParam)).type;
      illegal = tables.tensors.conversionRejection(TensorOp::WIDEN, labels, contract.accumulatorType);
      if (illegal.empty())
        illegal = tables.tensors.conversionRejection(TensorOp::NARROW, contract.accumulatorType, DataType::INT64);
      if (!illegal.empty()) return contract.row->name + " labels: " + illegal;
    }
  }
  // The gradient's hard-label term reads the label (a per-row operand, widened into the accumulator like every
  // operand) and names its target by the element's class, which the lane's exact scalar index/value bridge hands
  // the program as an INT64 value that widens into the accumulator (normPositionValue).
  if (program.positionInput) {
    if constexpr (!LaneIndexBridge<Lane>::available) {
      return contract.row->name + ": " + std::string(tables.tensors.laneName()) +
             " has no exact scalar index/value bridge (LaneIndexBridge), which the element's class position crosses "
             "to a value by";
    } else {
      // The labels are the contract's second parameter (describeDistillationContractCore).
      const DataType labels = contract.params.at(1).type;
      illegal = tables.tensors.conversionRejection(TensorOp::WIDEN, labels, contract.accumulatorType);
      if (illegal.empty())
        illegal = tables.tensors.conversionRejection(TensorOp::WIDEN, DataType::INT64, contract.accumulatorType);
      if (!illegal.empty()) return contract.row->name + " labels and class position: " + illegal;
    }
  }
  return kernel_templates::requireTokens(
      tables.tensors, {TensorOp::CHUNK, TensorOp::LOOP, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::FILL,
                       TensorOp::BROADCAST, TensorOp::RESHAPE, TensorOp::HALVES, TensorOp::SELECT, TensorOp::BELOW});
}

// Empty when `lane` emits the stages of a windowed normalization: the streamed
// fold's tokens (admitStreamedNormPasses'), the program's graphs, and the exact
// scalar index/value bridge the tap count crosses to BELOW's affine bound by.
template <typename Lane>
RouteVerdict admitNormWindowStage(Lane& lane, const KernelLane<Lane>& tables, const NormContract& contract,
                                  const kernel_templates::AccumulatorRegion* accumulation = nullptr) {
  if (!contract.supported()) return contract.reason;
  const int numParams = static_cast<int>(contract.params.size());
  const NormProgram program = normProgramOf(*contract.row, numParams);
  if (!program.windowed) return contract.row->name + " states no window";
  if constexpr (!LaneIndexBridge<Lane>::available) {
    return contract.row->name + ": " + std::string(tables.tensors.laneName()) +
           " has no exact scalar index/value bridge (LaneIndexBridge), which a windowed normalization crosses its "
           "tap count to BELOW's bound by";
  } else {
    if (tables.tensors.mode(TensorOp::REDUCE) != TensorTokenMode::EXPAND)
      return std::string(tables.tensors.laneName()) + " folds a window only through an expanded REDUCE";
    RouteVerdict illegal = admitNormProgram(lane, tables, program, numParams, nullptr, accumulation);
    if (!illegal.empty()) return contract.row->name + ": " + illegal;
    illegal = admitNormOperandConversions(tables, contract);
    if (!illegal.empty()) return illegal;
    return kernel_templates::requireTokens(
        tables.tensors, {TensorOp::CHUNK, TensorOp::LOOP, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::FILL,
                         TensorOp::BROADCAST, TensorOp::RESHAPE, TensorOp::HALVES, TensorOp::SELECT,
                         TensorOp::BELOW});
  }
}

// Complete stage invocation: the backend only schedules its rows/lanes and
// binds the indicated scratch. The stage's role, fold length and fold order
// are never inferred independently in a lowering.
struct NormStageInvocation {
  KernelStages program;
  ReduceOrder order;
  LongType rows = 0, count = 0;
  int gradient = -1;
  // A windowed normalization's stage (0: the own windows, 1: the staged pass and
  // the output; normStagesOf), -1 for every other program.
  int window = -1;
  // A row-statistics normalization's stage 1 (the rows fold; stage 0 is the ordinary row stage).
  bool rowsFold = false;
  // The stage's cooperating invocations per row (KernelStage::lanes).
  int lanes = 0;
  std::string rejection;
  bool ok() const { return rejection.empty(); }
};

inline NormStageInvocation normStageInvocation(const NormContract& contract, int stage) {
  NormStageInvocation invocation;
  invocation.program = normStagesOf(contract);
  invocation.rejection = invocation.program.rejection;
  if (!invocation.ok()) return invocation;
  if (invocation.program.staged != (stage >= 0) || stage < -1 ||
      stage >= static_cast<int>(invocation.program.stages.size())) {
    invocation.rejection = "normalization stage does not belong to its KernelStages program";
    return invocation;
  }
  const auto& part = invocation.program.stages.at(stage < 0 ? 0 : stage);
  invocation.rows = part.rows;
  invocation.lanes = part.lanes;
  // The program's own predicates (ADR-0184 decision 3): a windowed program's
  // stages (normStagesOf) are its own windows' and its output's, never a
  // parameter gradient's, whatever their part number.
  const NormProgram program = normProgramOf(*contract.row, static_cast<int>(contract.params.size()));
  if (program.windowed) {
    invocation.window = part.part;
    invocation.count = contract.count;
    invocation.rejection = nativeNormOrder(contract, invocation.order);
    return invocation;
  }
  // A row-statistics loss's stage 1 folds the rows' kept statistics (never a parameter
  // gradient, whatever its part number); stage 0 is the ordinary row stage over the classes. Its gradient is
  // the ordinary one row stage, its teacher gradient written there (normParamWrittenByRowStage).
  if (program.hasRowFolds()) {
    invocation.rowsFold = part.part > 0;
    invocation.count = invocation.rowsFold ? normRowCount(contract) : contract.count;
    invocation.rejection = invocation.rowsFold ? nativeNormRowsOrder(contract, invocation.order)
                                               : nativeNormOrder(contract, invocation.order);
    return invocation;
  }
  invocation.gradient = part.part > 0 ? part.part - 1 : -1;
  if (invocation.gradient < 0) {
    invocation.count = contract.count;
    invocation.rejection = nativeNormOrder(contract, invocation.order);
  } else {
    const auto program = normProgramOf(*contract.row, static_cast<int>(contract.params.size()));
    invocation.count = normParamOutputSumCount(contract, program.paramOutputs.at(invocation.gradient));
    invocation.rejection =
        nativeNormParamOrder(contract, invocation.gradient, LaneFoldOrder::DEVICE_BLOCK, invocation.order);
  }
  return invocation;
}

template <typename Lane, typename IO>
void emitNormStage(Lane& lane, const KernelLane<Lane>& tables, const NormContract& contract,
                   const NormStageInvocation& invocation, IO& io,
                   const kernel_templates::AccumulatorRegion* accumulation = nullptr,
                   int windowScratchSlot = -1) {
  if (!invocation.ok()) THROW_EXCEPTION(invocation.rejection.c_str());
  if (invocation.rowsFold)
    emitNormRowsFoldStage(lane, tables, contract, invocation.order, io, accumulation);
  else if (invocation.window >= 0)
    emitNormWindowStage(lane, tables, contract, invocation.window, io, accumulation, windowScratchSlot);
  else if (invocation.gradient < 0)
    emitNormRowStage(lane, tables, contract, invocation.order, invocation.lanes, io, invocation.program.staged,
                     accumulation);
  else
    emitNormParameterStage(lane, tables, contract, invocation.gradient, invocation.order, io, accumulation);
}

// Scalar-register form of the same row program. The target's fold is only
// a device reduce tree over the supplied step/merge/finalize callbacks; all
// pass sequencing, streams, addressing and conversion stay in this template.
template <typename IO, typename Index>
auto normScalarInputs(const NormContract& c, const NormProgram& program,
                      const std::vector<Index>& coords, IO& io) {
  // An operand its op converts first (NormParam::viaOutput) takes the value
  // the output's type holds before it converts into the accumulator.
  const auto operand = [&](Index stored, bool viaOutput) {
    return io.convert(c.accumulatorType, viaOutput ? io.convert(c.outputType, stored) : stored);
  };
  std::vector<Index> inputs{operand(io.read(0, coords), c.inputViaOutput)};
  for (size_t p = 0; p < c.params.size(); ++p)
    inputs.push_back(operand(io.read(1 + p, normParameterCoordinates(c, p, coords, io)), c.params[p].viaOutput));
  if (program.hasPrologue())
    inputs[0] = io.expression(program.prologue, c.accumulatorType, inputs, c.scalars, c.dataType())[0];
  return inputs;
}

template <typename IO>
void emitScalarNormRow(const NormContract& c, const NormProgram& program, IO& io) {
  using Value = decltype(io.row());
  ReduceOrder order;
  const auto why = nativeNormOrder(c, order);
  if (!why.empty()) THROW_EXCEPTION(why.c_str());
  std::vector<Value> passes;
  for (const auto& pass : program.passes) {
    passes.push_back(io.fold(c.accumulatorType, pass.start, c.count, order,
      [&](Value acc, Value at) {
        const auto coords = normFoldCoordinates(c, c.axes, io.row(), at, io);
        const auto inputs = normScalarInputs(c, program, coords, io);
        std::vector<Value> step{acc};
        step.insert(step.end(), inputs.begin(), inputs.begin() + program.streams);
        step.insert(step.end(), passes.begin(), passes.end());
        return io.expression(reduceStepOf(pass), c.accumulatorType, step, c.scalars, c.dataType())[0];
      },
      [&](Value a, Value b) {
        return io.expression(reduceMergeOf(pass.monoid), c.accumulatorType, {a, b}, c.scalars, c.dataType())[0];
      },
      [&](Value acc) {
        std::vector<Value> final{acc, io.convert(c.accumulatorType, io.constant(c.count))};
        final.insert(final.end(), passes.begin(), passes.end());
        return io.expression(pass.finalize, c.accumulatorType, final, c.scalars, c.dataType())[0];
      }));
  }
  io.positions([&](Value at) {
    const auto coords = normFoldCoordinates(c, c.axes, io.row(), at, io);
    const auto inputs = normScalarInputs(c, program, coords, io);
    const auto result = io.expression(program.epilogue, c.accumulatorType,
                                      normStageEpilogueInputs(inputs, passes), c.scalars, c.dataType())[0];
    io.write(0, coords, io.convert(c.outputType, result));
    if (c.hiddenSlot >= 0) io.write(1, coords, io.convert(c.dataType(), inputs[0]));
  });
}

} }
#endif
