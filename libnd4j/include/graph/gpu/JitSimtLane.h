/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_JIT_SIMT_LANE_H
#define LIBND4J_JIT_SIMT_LANE_H

#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/SimtTokens.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/StageLaunchSchedule.h>
#include <map>
#include <optional>
#include <type_traits>

namespace sd {
namespace graph {

// The native arithmetic both JIT text lanes (NVRTC, PTX) reproduce for a
// product-fed sum a*b+c: the CUDA artifact's own kernels are compiled by nvcc
// with --fmad=false (CudaConfiguration.cmake), so the product and the sum round
// separately, exactly as the CPU artifact's -ffp-contract=off host code does.
// The lanes emit add.rn/mul.rn (PTX) and __fadd_rn/__fmul_rn (NVRTC), which no
// compiler fuses, and fuse only an explicit ExprOp::FMA. Declared once here;
// JitSimtLane::tables() registers it and NvrtcKernelExprLane.h's nvFmaPolicy /
// PtxKernelExprLane.h's ptxFmaPolicy read it, so the registered trait and the
// admission walk cannot diverge.
inline constexpr kernelspec::NativeFmaPolicy kJitSimtNativeFmaPolicy = kernelspec::NativeFmaPolicy::SEPARATE;

// The CUDA block realization of the shared tensor vocabulary. Text supplies
// only registers, shared memory and control-flow spelling (CUDA C or PTX).
// RowDispatch owns stages/addressing; SimtTokens owns the exchange tree.
// No row, category, op name or semantic program is selected here.
template <typename Text>
struct JitSimtLane : kernelspec::SimtLane<Text> {
  using Base = kernelspec::SimtLane<Text>;
  using Scalar = typename Text::Scalar;
  using Value = typename Base::Value;
  using Index = std::string;
  using Reg = std::string;
  using Idx = Index;
  using Args = kernelspec::TensorTokenArgs<Value>;
  using RawArgs = kernelspec::TensorTokenArgs<Reg>;
  using Base::simtInner;

  JitSimtLane() : Base(Text{}) {}
  // KernelTemplates.h's LaneFoldsChunksInProgram: the Text realization (Ptx
  // and Nvrtc both -- see e.g. PtxKernelExprLane.h's beginKernel doc) runs
  // one row per block of stage.lanes threads, block-striding the grid over
  // rows. order.lanes == 1 (nativeNormParamOrder's chunked case) therefore
  // already gets every bit of contiguousChunkedPass's cross-output
  // parallelism from the block grid over rows -- folding the chunks
  // sequentially inside that one block is a plain in-program loop, not a
  // grid-serializing change.
  static constexpr bool kFoldsChunksInProgram = true;
  int64_t lanes = 1;
  int gridStage = -1;
  int gridPass = 0;
  int gridBuffers = 0;
  int gridPartialsOffset = 0;
  std::map<int, std::function<Value(Index, char)>> streams;
  // Open PER_LANE WHEN regions: no row barrier, leader region or positions
  // sweep may be emitted for the subset of threads whose predicate holds.
  kernelspec::PredicateRegions predicateRegions;
  // ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram) bound by
  // KernelTemplates.h, shared across BOTH Text realizations through this one CRTP base
  // (NvrtcKernelExprLane.h's nvReduceOrdinal / PtxKernelExprLane.h's ptxReduceOrdinal
  // register the per-element handler; this struct carries the state foldStep/emittedPass
  // bind it to). Needs both field sets for the same reason every other lane in this family
  // does: foldStep binds reduceFoldPosition for a plain REDUCE row, but
  // emitConvolutionGemmSchedule's GEMM-scheduled CONVOLUTION/MATMUL rows reduce their
  // accumulation through emitStreamedContract, which reaches emittedPass's
  // reduceFoldShape/Axes/Bound instead -- so this lane (like the reference lanes and
  // Acl/Nnapi/OpenVino/Mlx) must declare all four for either runPasses path to type-check.
  std::vector<LongType> reduceFoldShape;
  std::vector<int> reduceFoldAxes;
  bool reduceFoldBound = false;
  std::optional<Value> reduceFoldPosition;

  std::string bindTypes(const kernelspec::LaneTypes& types) { return simtInner().bindTypes(types); }
  // LaneStageLoopRegion (RowDispatch.h): a KernelStages::loops range emits no code here. emitDispatch emits
  // each of its stage kernels once, and these brackets record which kernels the range covers and how many
  // rounds it runs (the module's `loops`, over its `kernels`). The compile path expands them into the launch
  // list (jitStageLaunchList, kernelspec::stageLaunchOrder), so the module text never grows with the trips.
  std::string beginStageLoop(const kernelspec::KernelStageLoop& loop) {
    auto* module = simtInner().module;
    if (module == nullptr) THROW_EXCEPTION("JitSimtLane: beginStageLoop on a lane bound to no module");
    if (module->open) THROW_EXCEPTION("JitSimtLane: beginStageLoop inside an open stage kernel");
    if (loop.trips < 0) return "a stage loop with a negative trip count";
    module->openLoops.push_back(module->loops.size());
    module->loops.push_back(kernelspec::KernelStageLoop{module->kernels.size(), 0, loop.trips});
    return "";
  }
  void endStageLoop() {
    auto* module = simtInner().module;
    if (module == nullptr) THROW_EXCEPTION("JitSimtLane: endStageLoop on a lane bound to no module");
    if (module->open) THROW_EXCEPTION("JitSimtLane: endStageLoop inside an open stage kernel");
    if (module->openLoops.empty()) THROW_EXCEPTION("JitSimtLane: endStageLoop with no open stage loop");
    kernelspec::KernelStageLoop& loop = module->loops[module->openLoops.back()];
    module->openLoops.pop_back();
    loop.count = module->kernels.size() - loop.first;
  }
  // TensorLaneTable::coversMonoid / LaneAccumulator (KernelTemplates.h,
  // ADR-0154) reads accumulatorType() off the registered Lane itself
  // (JitSimtLane<Text>, not Text/Scalar directly), so this needs the same
  // explicit forward bindTypes above uses -- Text's own accumulatorType()
  // (NvrtcExprLane / PtxExprLane) is not otherwise reachable through
  // simtInner()'s result without it.
  DataType accumulatorType() const { return simtInner().accumulatorType(); }
  // The lane concept the expression emitter's post-emission cross-check reads
  // (KernelExprEmitter.h's LaneHeldValueTypes): the type the Text realization
  // (NvrtcExprLane / PtxExprLane exprValueType) holds `value`'s register as.
  DataType exprValueType(const Value& value) const { return simtInner().exprValueType(value.reg); }
  std::string beginKernel(const kernelspec::DispatchKernel& kernel, const kernelspec::KernelStage& stage,
                          const std::vector<kernelspec::KernelScratch>& scratch) {
    lanes = std::max<int64_t>(1, stage.lanes);
    gridPartialsOffset = stage.gridPartials > 0 ? stage.gridPartialsOffset : 0;
    gridBuffers = stage.gridPartials > 0 ? stage.gridPartials : static_cast<int>(stage.scratch.size());
    gridStage = stage.publishes()
                    ? stage.gridPass
                    : (stage.gridPartials > 0 && stage.gridPass == stage.gridPartials
                           ? stage.gridPartials
                           : (stage.gridPartials == 0 && gridBuffers > 0 ? gridBuffers : -1));
    gridPass = 0;
    streams.clear();
    predicateRegions.reset();
    const std::string why = simtInner().beginKernel(kernel, stage, scratch);
    if (why.empty()) simtInner().resetExchange();
    return why;
  }
  void endKernel() { simtInner().endKernel(); }
  void bindSlot(const kernelspec::DispatchKernel& kernel) { simtInner().bindSlot(kernel); }
  Value loadTensor(int input, const std::vector<Index>& coords) {
    return Value{simtInner().loadTensor(input, coords), 1, 1, 1, false};
  }
  Value loadOutputTensor(int output, const std::vector<Index>& coords) {
    return Value{simtInner().loadOutputTensor(output, coords), 1, 1, 1, false};
  }
  void storeTensor(int output, const std::vector<Index>& coords, const Value& value) {
    simtInner().storeTensor(output, coords, value.reg);
  }
  void storeTensorSlice(int output, const std::vector<Index>& coords, int axis, const Value& ordinal,
                        const Value& value) {
    simtInner().storeTensorSlice(output, coords, axis, indexFromValue(ordinal), value.reg);
  }
  void storeInputTensor(int input, const std::vector<Index>& coords, const Value& value) {
    simtInner().storeInputTensor(input, coords, value.reg);
  }
  // (l) LaneKernelStatus (KernelLaneTables.h): the Text realization claims the
  // kernel status record (execution/KernelStatusRecord.h) for a refusing thread.
  void recordKernelStatus(const Value& refuse, int32_t code, const Value& position, const Value& limit) {
    simtInner().recordKernelStatus(refuse.reg, code, position.reg, limit.reg);
  }
  void bindStream(int stream, std::function<Value(Index, char)> loader) { streams[stream] = std::move(loader); }
  Reg streamAt(int stream, Index at, char order) {
    auto found = streams.find(stream);
    if (found == streams.end()) THROW_EXCEPTION("JIT SIMT: stream has no dispatcher binding");
    return found->second(at, order).reg;
  }
  Reg loadChunk(Index at, int stream = 0) { return streamAt(stream, at, 'c'); }
  Index row() { return simtInner().row(); }
  Index constant(LongType v) { return simtInner().constant(v); }
  Index add(Index a, Index b) { return simtInner().add(a, b); }
  Index subtract(Index a, Index b) { return simtInner().subtract(a, b); }
  Index multiply(Index a, Index b) { return simtInner().multiply(a, b); }
  Index divide(Index a, Index b) { return simtInner().divide(a, b); }
  Index remainder(Index a, Index b) { return simtInner().remainder(a, b); }
  Index less(Index a, Index b) { return simtInner().less(a, b); }
  Index select(Index c, Index a, Index b) { return simtInner().select(c, a, b); }
  // With one lane per row each thread sweeps / leads only its own row, which
  // a per-thread predicate may guard; a block-wide sweep or leader may not.
  void positions(LongType extent, const std::function<void(Index)>& body) {
    if (lanes > 1) predicateRegions.requireRowUniform(Text::engine(), "a positions sweep across the row's threads");
    simtInner().positions(extent, body);
  }
  void leader(const std::function<void()>& body) {
    if (lanes > 1) predicateRegions.requireRowUniform(Text::engine(), "a leader-only region");
    simtInner().leader(body);
  }
  Value loadScratch(int slot, Index at) { return Value{simtInner().loadScratch(slot, at), 1, 1, 1, false}; }
  void storeScratch(int slot, Index at, const Value& value) { simtInner().storeScratch(slot, at, value.reg); }
  // ADR-0141 storage views across scratch (HasScratchRetype; DispatchIO::retypeScratchEdge): the Text realization
  // reinterprets the register bit for bit at `to` (NvrtcExprLane / PtxExprLane::retypeScratch); the lane occupancy
  // the value carries is unchanged.
  Value retypeScratch(const Value& value, DataType to) {
    Value result = value;
    result.reg = simtInner().retypeScratch(value.reg, to);
    return result;
  }

  // Ordered grid passes publish one AccT tuple per block; the final stage
  // reads only already-completed passes. Launch/scratch ordering is the
  // dispatcher's, and all fold/merge arithmetic remains in KernelTemplates.
  bool gridProgramsAvailable() const { return gridStage >= 0; }
  Value gridPrograms(LongType blocks, int width,
      const std::function<std::vector<Value>(const Value&)>& foldBlock,
      const kernelspec::kernel_templates::GridFinish<Value>& finish,
      const std::vector<Value>& identity) {
    const int pass = gridPass++;
    if (pass >= gridBuffers) THROW_EXCEPTION("JIT SIMT: GRID pass has no partial buffer");
    if (pass == gridStage) {
      const auto folded = foldBlock(Value{positionRegister(row()), 1, 1, 1, true});
      leader([&] {
        for (int s = 0; s < width; ++s)
          storeScratch(gridPartialsOffset + pass, add(multiply(row(), constant(width)), constant(s)),
                       folded.at(static_cast<size_t>(s)));
      });
    }
    return finish([&](LongType base) -> std::vector<Value> {
      if (pass >= gridStage) return identity;
      const Index position = add(laneId(), constant(base));
      const Reg valid = below(position, blocks);
      const auto loaded = simtInner().conditional(valid, regs(identity), [&](const std::vector<Reg>&) {
        std::vector<Reg> values;
        for (int s = 0; s < width; ++s)
          values.push_back(loadScratch(gridPartialsOffset + pass, add(multiply(position, constant(width)), constant(s))).reg);
        return values;
      });
      std::vector<Value> values;
      for (const auto& v : loaded) values.push_back(kernelspec::simtReshape(v, {lanes}, lanes));
      return values;
    });
  }

  Index laneId() { return simtInner().laneIndex(); }
  int64_t orderLanes() const { return lanes; }
  Index constantIdx(int64_t v) { return constant(v); }
  Index addIdx(Index a, Index b) { return add(a, b); }
  Index mulIdx(Index a, int64_t b) { return multiply(a, constant(b)); }
  Index modIdx(Index a, int64_t b) { return remainder(a, constant(b)); }
  Index divIdx(Index a, int64_t b) { return divide(a, constant(b)); }
  Reg below(Index a, int64_t b) { return simtInner().indexPredicate(a, constant(b)); }
  Reg belowDynamic(Index a, Index b) { return simtInner().indexPredicate(a, b); }
  Reg idxToReg(Index a) { return simtInner().positionRegister(a); }
  Reg positionRegister(Index a) { return simtInner().positionRegister(a); }
  // Exact representation bridge for centrally carried scalar positions
  // (kernelspec::LaneIndexBridge): a signed 64-bit position register either
  // way. No arithmetic, narrowing policy, buffer access or op classification.
  // `value.width` is SimtValue's fold-tree bookkeeping (SimtTokens.h:226:
  // "one scalar per invocation in reg") -- the number of invocations still
  // participating in a reduce/broadcast tier, never a count of elements
  // packed into this invocation's own register. Every Value this lane ever
  // builds, at any width, already holds exactly one scalar per physical
  // thread in `reg` (loadTensor/loadScratch/tensor() above all construct one
  // register per call); bridging it to an Index is always a same-invocation,
  // no-op reinterpretation, so the only real preconditions are that the
  // register exists and is integral.
  Value valueFromIndex(const Index& index) { return Value{positionRegister(index), 1, 1, 1, false}; }
  Index indexFromValue(const Value& value) {
    // ADR-0154: elementTypeInfo(dt).isInteger() is the one integer predicate
    // (nvInteger/ptxInteger already read it); valueType() only ever holds the
    // storage dtype of a loaded tensor/scratch/READ value (Text::valueTypes'
    // own contract), one of the 15 lane-supported ElementKinds, so it agrees
    // with the former isZ() (!isR && !isB && !isS) exactly there -- isZ only
    // diverges for a non-array sentinel dtype (UNKNOWN/INHERIT/ANY/...) this
    // map never stores.
    if (value.reg.empty() || !sd::kernelspec::elementTypeInfo(simtInner().valueType(value.reg)).isInteger())
      THROW_EXCEPTION("JIT SIMT index bridge requires an integral value");
    return simtInner().indexValue(value.reg);
  }
  Reg precedesReg(Reg a, Reg b) {
    return simtInner().indexPredicate(simtInner().indexValue(a), simtInner().indexValue(b));
  }
  Reg selectReg(Reg c, Reg a, Reg b) { return simtInner().selectRegister(c, a, b); }
  Reg widenReg(Reg v, DataType from) {
    RawArgs args{}; args.op = kernelspec::TensorOp::WIDEN; args.operands = {v}; args.type = from;
    return simtInner().scalarToken(args).at(0);
  }
  Reg narrowReg(Reg v, DataType to, DataType from) {
    RawArgs args{}; args.op = kernelspec::TensorOp::NARROW; args.operands = {v}; args.type = to; args.from = from;
    return simtInner().scalarToken(args).at(0);
  }
  Reg fillConst(const kernelspec::ExprLiteral& literal) {
    RawArgs args{}; args.op = kernelspec::TensorOp::FILL; args.constant = literal.value; args.literal = literal;
    return simtInner().scalarToken(args).at(0);
  }
  void barrier() {
    predicateRegions.requireRowUniform(Text::engine(), "a block barrier");
    simtInner().exchangeBarrier();
  }
  Reg scratchFor(int64_t, const Reg& hint) { return simtInner().exchangeScratch(lanes, hint); }
  void scratchStoreGuarded(Reg scratch, Index at, Reg value, Reg guard) {
    simtInner().exchangeStore(scratch, at, value, guard);
  }
  Reg scratchLoadSelect(Reg scratch, Index at, Reg guard, Reg otherwise) {
    return simtInner().exchangeLoad(scratch, at, guard, otherwise);
  }
  Index sliceIdx() { return row(); }
  Index mapPosition() { return simtInner().mapPosition(); }
  Reg readAt(int stream, Index at, const std::vector<LongType>& shape,
             const std::vector<LongType>& scales, char order) {
    const auto position = kernelspec::kernelExprPosition(shape, scales);
    Index flat = position.atIndex ? at : constant(0);
    if (!position.atIndex)
      for (const auto& term : position.terms)
        flat = add(flat, multiply(remainder(divide(at, constant(term.divisor)), constant(term.extent)),
                                  constant(term.scale)));
    return streamAt(stream, flat, order);
  }

  static std::vector<Index> rounds(JitSimtLane& lane, const Args& args) {
    std::vector<Index> result;
    for (const Value& value : args.operands) result.push_back(lane.simtInner().indexValue(value.reg));
    return result;
  }
  static Value like(const Reg& reg, const Value& v) {
    return Value{reg, v.width, v.phaseWidth, v.unit, v.uniform};
  }
  static std::vector<Reg> regs(const std::vector<Value>& values) {
    std::vector<Reg> raw;
    for (const auto& v : values) raw.push_back(v.reg);
    return raw;
  }
  static std::vector<Value> shaped(const std::vector<Reg>& raw, const std::vector<Value>& values) {
    if (raw.size() != values.size()) THROW_EXCEPTION("JIT SIMT: carried arity changed");
    std::vector<Value> result;
    for (size_t i = 0; i < raw.size(); ++i) result.push_back(like(raw[i], values[i]));
    return result;
  }

  // The DataType the Text realization (NVRTC/PTX) tracks for `value`'s own
  // register (Text::valueType, keyed by register name) -- TensorLaneTable's
  // declareValueType registration, the LOOP/WHEN carry-type rule's one
  // lane-generic read of a carried slot's declared or produced type.
  static DataType valueTypeOf(const JitSimtLane& lane, const Value& value) {
    return lane.simtInner().valueType(value.reg);
  }

  static std::vector<Value> tensor(JitSimtLane& lane, const Args& args) {
    using kernelspec::TensorOp;
    const int64_t width = args.shape.empty() ? 1 : args.shape.back();
    switch (args.op) {
      case TensorOp::WIDEN: return {kernelspec::simtWiden(lane, args.operands.at(0), args.type)};
      case TensorOp::NARROW: return {kernelspec::simtNarrow(lane, args.operands.at(0), args.type, args.from)};
      case TensorOp::FILL: return {kernelspec::simtFill(lane, args.literal, args.shape, lane.lanes)};
      case TensorOp::RESHAPE:
        return {kernelspec::simtReshape(args.operands.at(0).reg, args.shape, lane.lanes, args.operands.at(0).uniform)};
      case TensorOp::BROADCAST:
        // A positions stage packs independent rows into one block. It has
        // one lane per row, not a block-wide collective to publish through.
        //
        // This is Emitter<Lane>::map()/mapAll()'s one universal exit (KernelTemplates.h
        // broadcasts emitExpr's raw result unconditionally), so `args.operands.at(0).reg`
        // here is frequently a composed arithmetic result (NVRTC: unmaterialized nested
        // CUDA C text; PTX: a real register some node statements never stamped into
        // ra->storageTypes) that no earlier step recorded a type for. recordValueType()
        // (NvrtcSimtText/PtxSimtText) records the type now, while this call is still
        // bound to the region that produced it, so a later TypedRegionEmitter<Lane>::loop
        // region-restore rebind never changes the type the ADR-0141 carry-type rule's
        // valueType() reads for it.
        if (lane.lanes == 1)
          return {kernelspec::simtReshape(lane.simtInner().recordValueType(args.operands.at(0).reg), args.shape,
                                          lane.lanes, args.operands.at(0).uniform)};
        // A block-wide stage records the type the same way: a fold merge's raw text (an INT64
        // position MIN/MAX from the position region) otherwise reaches the block exchange
        // (exchangeScratch / exchangeLoad, typed by valueType) unrecorded, and the exchange slot
        // took the row's int32 -- FirstIndex's INT64_MAX sentinel crossed it as -1.
        {
          Value typed = args.operands.at(0);
          typed.reg = lane.simtInner().recordValueType(typed.reg);
          return {kernelspec::simtBroadcast(lane, typed, args.shape, lane.lanes)};
        }
      case TensorOp::HALVES: {
        const Value upper = kernelspec::exchangeHalf(lane, args.operands.at(0));
        Value lower = upper; lower.reg = args.operands.at(0).reg;
        return {lower, upper};
      }
      case TensorOp::BELOW:
        return {kernelspec::simtReshape(kernelspec::simtBelow(lane, rounds(lane, args), args.scales,
                                                            args.bound, width), args.shape, lane.lanes)};
      case TensorOp::SELECT:
        return {kernelspec::simtSelect(lane, args.operands.at(0), args.operands.at(1), args.operands.at(2))};
      case TensorOp::POSITIONS:
        return {kernelspec::simtReshape(kernelspec::simtPositions(lane, rounds(lane, args), args.scales,
                                                                args.bound, width), args.shape, lane.lanes, width == 1)};
      case TensorOp::CHUNK: {
        const auto r = rounds(lane, args);
        const Reg v = args.read.present()
            ? kernelspec::simtReadChunk(lane, r, args.scales, args.bound, width, args.stream, args.read)
            : kernelspec::simtChunk(lane, r, args.scales, args.bound, width, args.stream);
        return {kernelspec::simtReshape(v, args.shape, lane.lanes, width == 1)};
      }
      case TensorOp::PRECEDES: return {kernelspec::simtPrecedes(lane, args.operands.at(0), args.operands.at(1))};
      case TensorOp::READ:
        return {kernelspec::simtReshape(lane.readAt(args.stream, lane.mapPosition(), args.shape, args.scales,
                                                   args.order), args.shape, lane.lanes)};
      case TensorOp::TAKE:
        return {kernelspec::simtReshape(lane.streamAt(args.stream, lane.simtInner().indexValue(args.operands.at(0).reg), args.order),
                                        args.shape, lane.lanes, args.operands.at(0).uniform)};
      case TensorOp::OFFSET: {
        RawArgs raw{};
        raw.op = args.op; raw.shape = args.shape; raw.scales = args.scales; raw.bound = args.bound;
        return {kernelspec::simtReshape(lane.simtInner().scalarToken(raw).at(0), args.shape, lane.lanes)};
      }
      case TensorOp::LOOP: {
        auto initial = args.operands;
        // A loop-carried register is not a replicated constant, even when its
        // first iteration was seeded by FILL. Later rounds may load data.
        for (auto& value : initial) value.uniform = false;
        auto outputShapes = initial;
        const auto round = [&](const std::vector<Reg>& carried, const Reg& at) {
          const auto next = args.body(shaped(carried, initial), Value{at, 1, 1, 1, true});
          outputShapes = next;
          return regs(next);
        };
        // ADR-0194: a run-time trip count is the INT64 register of its value.
        // It must be one value every thread of the block holds (width 1,
        // uniform: a runtime shape-table word, or arithmetic over such words):
        // the body may exchange through the block (HALVES' __syncthreads /
        // bar.sync), which a divergent trip count would put in divergent
        // control flow.
        if (!args.rounds.empty() && (args.rounds.front().width != 1 || !args.rounds.front().uniform))
          THROW_EXCEPTION("JIT SIMT: a run-time LOOP trip count must be one uniform value");
        const auto raw = args.rounds.empty()
            ? lane.simtInner().repeat(args.bound, regs(initial), round)
            : lane.simtInner().repeat(lane.simtInner().indexValue(args.rounds.front().reg), regs(initial), round);
        return shaped(raw, outputShapes);
      }
      case TensorOp::WHEN: {
        // The shared WHEN lowering over this lane's per-thread branch (CUDA C
        // `if`, PTX `@!p bra`): ROW_UNIFORM publishes a non-uniform condition
        // first; PER_LANE branches every thread on its own predicate.
        kernelspec::WhenPrimitives<Value> when;
        when.rowUniform = [&](const Value& c) { return kernelspec::simtRowUniformCondition(lane, c, lane.lanes); };
        when.perLane = [&](const Value& c) { return kernelspec::simtPerLaneCondition(lane, c, lane.lanes); };
        when.branch = [&](const Value& condition, const std::vector<Value>& initial,
                          const typename Args::Body& body, kernelspec::PredicateScope) {
          auto outputShapes = initial;
          const auto raw = lane.simtInner().conditional(condition.reg, regs(initial),
              [&](const std::vector<Reg>& carried) {
                auto next = body(shaped(carried, initial), condition);
                if (next.size() != initial.size()) THROW_EXCEPTION("JIT SIMT: branch carried arity changed");
                // A per-thread condition selects per thread: the result is
                // uniform only where the condition and both sides are.
                for (size_t i = 0; i < next.size(); ++i)
                  next[i].uniform = next[i].uniform && initial[i].uniform && condition.uniform;
                outputShapes = next;
                return regs(next);
              });
          return shaped(raw, outputShapes);
        };
        return kernelspec::lowerWhen(args, lane.predicateRegions, when);
      }
      default: THROW_EXCEPTION("JIT SIMT: unexpanded tensor primitive"); return {};
    }
  }

  // Preserve the scalar lane's loop primitive, including its closure fields.
  // Only register packing is adapted here; the shared ExprGraph still owns
  // the body, continue condition and all arithmetic.
  static Value expression(JitSimtLane& lane, const kernelspec::ExprStatementArgs<Value>& args) {
    // REDUCE_POSITION is the position foldStep bound on THIS lane (reduceFoldPosition above),
    // already shaped for the SIMT walk -- answered here, as SpirvSimtLane's vulkanReduceOrdinal
    // does, because the lifted inner Text statement reads the Text lane's own field, which
    // foldStep never binds.
    if (args.node.op == kernelspec::ExprOp::REDUCE_POSITION) {
      if (!lane.reduceFoldPosition.has_value())
        THROW_EXCEPTION("JIT SIMT: REDUCE_POSITION reached outside a REDUCE pass's own step");
      return *lane.reduceFoldPosition;
    }
    if (args.node.op != kernelspec::ExprOp::BOUNDED_LOOP)
      return kernelspec::detail::simtLiftedStatement<JitSimtLane, Scalar, Text::exprs>(lane, args);
    if (!args.loopInitial || !args.loopOutputs || !args.loopStep)
      THROW_EXCEPTION("JIT SIMT: incomplete bounded-loop closure");
    auto initial = *args.loopInitial;
    auto rawInitial = regs(initial);
    std::vector<Reg> rawOutputs;
    std::vector<Value> outputShapes = initial;
    kernelspec::ExprStatementArgs<Reg> raw{args.node, nullptr, nullptr, nullptr, args.booleanResult, nullptr};
    // The typed plan's facts (the held type, the held type of every node) reach the inner loop statement
    // as they reach every other node's.
    raw.adoptWalkFacts(args);
    raw.loopCap = args.loopCap;
    raw.loopInitial = &rawInitial;
    raw.loopOutputs = &rawOutputs;
    raw.loopStep = [&](const std::vector<Reg>& carried) {
      const auto next = args.loopStep(shaped(carried, initial));
      if (next.size() != initial.size() + 1) THROW_EXCEPTION("JIT SIMT: bounded-loop body arity changed");
      outputShapes.assign(next.begin(), next.end() - 1);
      return regs(next);
    };
    Text::exprs().emitNode(lane.simtInner(), raw);
    *args.loopOutputs = shaped(rawOutputs, outputShapes);
    return {};
  }

  static const kernelspec::ExprLaneTable<JitSimtLane>& exprTable() {
    static const auto table = [] {
      kernelspec::ExprLaneTable<JitSimtLane> t;
      t.nodePolicy(&kernelspec::detail::simtLiftedNodeStatement<JitSimtLane, Scalar, Text::exprs>,
                   &kernelspec::detail::simtLiftedNodeAdmission<JitSimtLane, Scalar, Text::exprs>, true);
      kernelspec::liftExprLaneEntries(t, Text::exprs(), [](kernelspec::ExprOp) { return &expression; },
          &kernelspec::detail::simtLiftedAdmission<JitSimtLane, Scalar, Text::exprs>,
          [](kernelspec::ExprOp) -> const char* { return nullptr; },
          "a native-supplied expression has no device statement");
      t.seal(Text::engine());
      return t;
    }();
    return table;
  }
  static const kernelspec::TensorLaneTable<JitSimtLane>& tensorTable() {
    static const auto table = [] {
      kernelspec::TensorLaneTable<JitSimtLane> t;
      using kernelspec::TensorOp;
      t.emit(TensorOp::WIDEN, &tensor).emit(TensorOp::NARROW, &tensor)
          .emit(TensorOp::FILL, &tensor).emit(TensorOp::BROADCAST, &tensor)
          .emit(TensorOp::RESHAPE, &tensor).emit(TensorOp::HALVES, &tensor)
          .emit(TensorOp::BELOW, &tensor).emit(TensorOp::SELECT, &tensor)
          .emit(TensorOp::READ, &tensor).expand(TensorOp::REDUCE)
          .emit(TensorOp::CHUNK, &tensor).emit(TensorOp::POSITIONS, &tensor)
          .emit(TensorOp::LOOP, &tensor).emit(TensorOp::PRECEDES, &tensor)
          .emit(TensorOp::OFFSET, &tensor).emit(TensorOp::TAKE, &tensor)
          .emit(TensorOp::WHEN, &tensor)
          // CONTRACT expands through the shared contraction template
          // (KernelTemplates.h's admitStreamedContract/emitStreamedContract):
          // a SIMT tile is `width` invocations holding one element each, so a
          // K-tile product is never a per-thread statement here. The template
          // folds it from this lane's own CHUNK/LOOP/MAP plus the expanded
          // REDUCE above (the same HALVES exchange tree every SIMT reduction
          // uses), in the dispatcher's ContractOrder -- SERIAL_FMA's
          // ascending, per-step fma recurrence when it expands -- exactly as
          // Vulkan's SIMT lane does for every contraction its own CONTRACT
          // statement does not cover. No lane-local dot is written.
          .expand(TensorOp::CONTRACT);
      t.declareValueType(&valueTypeOf);
      // LOOP's run-time trip count (ADR-0194): a C `for` / PTX `setp` against
      // the count's INT64 register (each inner lane's repeat(register)).
      t.runtimeLoopRounds();
      // READ / OFFSET / BELOW are this lane's own per-thread position
      // statements, never expanded from whole-tensor primitives (shared
      // builder, KernelTemplates.h, ADR-0154).
      kernelspec::rejectWholeTensorPositionalOps(t, "strided load", "index arithmetic");
      t.require(kernelspec::TensorOp::POSITIONS, kernelspec::DeviceCapability::INT64);
      // WHEN's per-thread branch honors a per-lane predicate (lowerWhen).
      t.predicates({kernelspec::PredicateScope::PER_LANE});
      // coversMonoid(MOMENTS, ...) is admission documentation, not an
      // admission gate: REDUCE is .expand(TensorOp::REDUCE) above, and
      // TensorLaneTable::monoidTypeRejection (KernelTemplates.h) answers ""
      // unconditionally unless mode(REDUCE) == EMIT, so this declaration
      // changes no admitted reduce's meaning for either Text realization --
      // VARIANCE/STANDARD_DEVIATION's MOMENTS pass (ReduceContract.h) already
      // admits on both lanes purely through admitPasses's EXPAND branch.
      // FIRST_MATCH/LAST_MATCH need no entry of their own: reduceProgramOf
      // gives their pass plain MIN/MAX (ReduceContract.cpp's
      // matchPositionProgram), never the ReduceMonoid::FIRST_MATCH/LAST_MATCH
      // literal, so a coversMonoid keyed on those two ordinals would itself
      // be unreachable dead declaration.
      t.coversMonoid(kernelspec::ReduceMonoid::MOMENTS, {DataType::FLOAT32, DataType::DOUBLE});
      t.seal(Text::engine());
      return t;
    }();
    return table;
  }
  static const kernelspec::KernelLane<JitSimtLane>& tables() {
    // ADR-0144/G1: .sizingDataDependentExtents() -- extends Triton's scoped
    // cudaEventSynchronize readback
    // exception to both JIT text lanes this CRTP base serves (NVRTC, PTX);
    // one flip here, not a per-lane copy, since both share this one
    // tables(). Central admission (RowDispatchTemplates.h's admitDispatch)
    // reads this to admit a hasDynamicOutputSize() range onto either lane;
    // each lane's own planningPolicy().supportsDataDependentExtents
    // (NvrtcGraphBackend.h/PtxGraphBackend.h) must agree, and does.
    //
    // The evaluator is CUDA_LIBDEVICE (TranscendentalEvaluator), declared once
    // for both JIT text lanes: the plain transcendentals lower through
    // exprMathFunction's CUDA-C math functions (NvrtcKernelLane's nvLibmCall:
    // expf/exp, logf/log, powf/pow, ...), which NVRTC compiles to the libdevice
    // implementations native CUDA's own expf/logf/powf calls compile to -- the
    // same device code -- and the PTX lane splices the identical libdevice PTX
    // from PtxLibmModule (PtxKernelExprLane.h's "identical libdevice expansion
    // NvrtcKernelExprLane" note). The approximate FAST_EXP_APPROX primitive is
    // its own ExprOp with its own declared bound (TranscendentalUlpBounds.h's
    // CUDA_FAST_INTRINSIC entry); the evaluator field states what the lane's
    // transcendental LEAVES evaluate with, which for both lanes is the
    // libdevice implementation. Both lanes compile with
    // jitAppendIeeeCompileOptions (--ftz=false, --prec-div=true,
    // --prec-sqrt=true, --fmad=false), the exact flag set native's own CUDA
    // build uses.
    static const kernelspec::KernelLane<JitSimtLane> t{exprTable(), tensorTable(),
        kernelspec::LaneTableTraits{false, kernelspec::LaneFoldOrder::DEVICE_BLOCK}
            .declared(kernelspec::LaneKind::LOWERING)
            .withFmaPolicy(kJitSimtNativeFmaPolicy)
            .withTranscendentalEvaluator(kernelspec::TranscendentalEvaluator::CUDA_LIBDEVICE)
            .sizingDataDependentExtents()
            // ADR-0194 section 5: both text lanes bound a stage's rows by stageRowCount (NVRTC's loop header,
            // PTX's setp), with the table read hoisted ahead of the loop.
            .readingStageRowsFromShapeTable()
            // ADR-0194 R1: JitGraphBackendCommon stages and refreshes the unified range SHAPE_TABLE
            // (kRangeShapeTable, GpuRangeShapeTableBinding), and both text lanes read memberArguments per member.
            .bindingRangeShapeTable()
            // A KernelStages::loops range: each stage kernel emitted once (beginStageLoop above), launched once per
            // round from the compiled launch list (jitStageLaunchList), every round over the same arguments.
            .runningStageLoops()
            // ADR-0202 CWU-4.2 / ADR-0201 D2: admission is compositional and the emission probe is retired
            // (LaneTableTraits::emissionProbeRetired). JitSimtLane implements no probeEmission: every structural
            // check it ran (an open stage kernel or loop, the launch list, the stage count, a stage's lanes against
            // the device limit) is the compile paths' own (NvrtcGraphBackend.cu / PtxGraphBackend.cu,
            // jitStageLaunchList), and an emission defect is a production THROW (productionEmissionVerdict). Both
            // text lanes (NVRTC, PTX) register these tables.
            .retiringEmissionProbe()};
    return t;
  }

  // How many stage kernels emission must build for `members` (one member: a dispatch; several: a chained range):
  // one per declared stage, whatever a KernelStages::loops range's trips, because beginStageLoop brackets a loop
  // instead of repeating its kernels. Both compile paths compare the module against it, so a
  // lane that expanded a loop into its module (one kernel per round) fails closed. The check and its planning are
  // 90a44ca3's (0ad48e7f80's emitStagedModule). Empty, or why the planner refuses the stage set.
  static std::string plannedStageCount(const kernelspec::KernelLane<JitSimtLane>& tables,
                                       const std::vector<kernelspec::RowDispatch>& members,
                                       const std::vector<LongType>& segmentOutputs, size_t& count) {
    count = 0;
    if (members.empty()) return "the range names no members";
    kernelspec::KernelStages stages;
    if (members.size() == 1) {
      stages = kernelspec::dispatchStages(members.front(), tables);
    } else {
      const kernelspec::DispatchRangePlan plan = kernelspec::planDispatchRange(members, segmentOutputs);
      if (!plan.ok()) return plan.rejection;
      stages = kernelspec::dispatchRangeStages(members, plan, tables.traits);
    }
    if (!stages.ok()) return stages.rejection;
    count = stages.stages.size();
    return "";
  }
};

}  // namespace graph
}  // namespace sd
#endif
