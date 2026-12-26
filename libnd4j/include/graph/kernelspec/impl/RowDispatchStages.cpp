/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/Fp8LegalizedCall.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/IndexWidth.h>

#include <algorithm>
#include <limits>

namespace sd {
namespace kernelspec {
namespace {

KernelStages failedStages(const std::string& why) {
  KernelStages result;
  result.rejection = why;
  return result;
}

LongType outputElements(const RowDispatch& d) {
  return d.slot.outputs.empty() ? 0 : d.slot.outputs.front().elements();
}

// True when every pass of `program` picks a position by the first-extreme rule (ARGMAX / ARGMIN and their magnitude
// forms: indexPickIsFirstExtreme). ADR-0182's pick -- the first NaN, then the strictly greater (smaller) value, then
// the lowest index (ops.h IndexAbsoluteMax::update / merge and their siblings, the same on CPU and CUDA) -- is a total
// order, so native's threadRange chunks, lane tree or block grid all keep the element the whole slice's first-extreme
// pick keeps: such a program has no fold order a lane must reproduce.
bool reduceProgramPicksOrderFree(const ReduceProgram& program) {
  if (!program.ok() || program.passes.empty()) return false;
  for (const ReducePass& pass : program.passes)
    if (!indexPickIsFirstExtreme(pass.monoid)) return false;
  return true;
}

// A column-only convolution program (im2col / col2im, isColumnConvolution):
// its lane types and device computes are the column program's. Every other
// convolution types as its row does, so a lane that maps the row whole (oneDNN
// Graph's window) is admitted on d.compute; a compiled lane emits it through
// dispatchConvolutionSchedule, whose typed regions rebind their own types and
// whose device computes are the schedule's (dispatchDeviceRejection).

// Broadcast-gradient SUM uses the same CPU scalar-sum partition as the
// native reduction, but its MAP row is not itself a ReduceProgram row.
ReduceOrder hostMapOrder(const KernelExprMapPlan& map, size_t output) {
  ReduceOrder order{1, 1, 1, 0};
  const KernelExprMapOutput& target = map.outputs.at(output);
  if (target.sumAxes.size() == map.space.size()) {
    const int chunks = samediff::ThreadsHelper::numberOfThreads(
        nativeCpuReduceThreadCap(), static_cast<uint64_t>(kernelExprMapFoldCount(map, output)));
    if (chunks > 1) order.chunks = chunks;
  }
  return order;
}

// The [outer, inner] = [batch * M, N] space a plain matmul's output positions
// form (KernelStage::tiledSpace, ADR 0162): position b*M*N + m*N + n is
// outer * N + inner. Declared only for a contraction a tile of it computes as
// one [B0, K] x [K, B1] product (RowDispatchTemplates.h's streamed MATMUL TILE
// branch): no left prologue, pass, parameter, staged part or staged output.
// A tile's rows may span batches, which only a right operand shared by every
// batch allows; when a right operand is read per batch the space is the
// blocked [batch, M, N] instead (StageGeometry::tiledSpace), whose tiles never
// straddle two batches, so each tile reads its own batch's right operand.
// Empty otherwise: the stage presents positions.
std::vector<LongType> matmulTiledSpace(const RowDispatch& d) {
  const MatmulAddressing& a = d.matmulAddressing;
  const MatmulProgram& program = d.matmulProgram;
  // SERIAL_FMA expands CONTRACT into a strictly ascending scalar K-loop per
  // output position and never lowers to a 2-D matrix-tile primitive (tt.dot).
  // Keeping its stage in flat POSITIONS form avoids padding M=1 decode rows up
  // to minTileAxis (e.g. [16, 64] with 15/16 dead masked rows on Triton).
  if (d.matmul.kind == MatmulProgramKind::SERIAL_FMA) return {};
  if (!a.supported() || !d.matmulParts.empty() || !program.passes.empty() || program.hasLeftPrologue() ||
      !a.paramInputs.empty() || a.outputScratch >= 0 || a.leftInput < 0 || a.rightInputs.empty())
    return {};
  if (a.batch < 1 || a.m < 1 || a.n < 1 || a.batch * a.m * a.n != outputElements(d)) return {};
  if (a.batch > 1)
    for (const auto& right : a.rights)
      for (const MatmulDim& dim : right)
        if (dim.component == MatmulDim::BATCH && dim.extent > 1) return {a.batch, a.m, a.n};
  return {a.batch * a.m, a.n};
}

bool isShapeTableReduceStage(const RowDispatch& d, const LaneTableTraits& traits) {
  if (traits.foldOrder != LaneFoldOrder::DEVICE_BLOCK || !traits.stageRowsFromShapeTable ||
      d.kind != RowProgramKind::REDUCE || d.reduceOutputs.size() != 1 || d.slot.outputs.size() != 1 ||
      !d.reduceOutputs[0].supported() || d.reduceOutputs[0].identity) {
    return false;
  }
  for (size_t state = 0; state < d.runtimeState.size(); ++state) {
    if (runtimeStateContent(d, state) == RuntimeStateContent::SHAPE_TABLE) return true;
  }
  return false;
}

bool isShapeTableNormStage(const RowDispatch& d, const LaneTableTraits& traits) {
  if (traits.foldOrder != LaneFoldOrder::DEVICE_BLOCK || !traits.stageRowsFromShapeTable ||
      d.kind != RowProgramKind::NORM || !d.norm.supported() || !d.norm.paramOutSlots.empty() ||
      d.normProgram.windowed || d.normProgram.hasRowFolds()) {
    return false;
  }
  for (size_t state = 0; state < d.runtimeState.size(); ++state) {
    if (runtimeStateContent(d, state) == RuntimeStateContent::SHAPE_TABLE) return true;
  }
  return false;
}

}  // namespace

std::string dispatchFoldOrder(const RowDispatch& d, const LaneTableTraits& traits, const KernelStage& stage,
                              ReduceOrder& order) {
  if (!d.hasProgram()) return d.nativeReason.empty() ? "the dispatch has no program" : d.nativeReason;
  const bool host = traits.foldOrder == LaneFoldOrder::HOST_CHUNKS;
  order = ReduceOrder{1, 1, 1, 0};
  switch (d.kind) {
    case RowProgramKind::REDUCE: {
      const size_t output = static_cast<size_t>(stage.part < 0 ? 0 : stage.part);
      if (output >= d.reduceOutputs.size()) return "reduction stage names no output";
      const ReduceContract& contract = d.reduceOutputs[output];
      if (isShapeTableReduceStage(d, traits)) return "";
      // A lane that folds a whole presented slice (LaneTableTraits::foldsOrderFreeIndexWhole) takes a program of
      // first-extreme index passes in the trivial order set above: its emitted REDUCE's whole-slice pick is native's
      // result in every order (reduceProgramPicksOrderFree). This is the one place the order is decided, so admission,
      // emission, FOLD_ORDER_CHUNKED_FOR_CALL, the per-call REDUCE_EXPANDED fact and the census planner all read it.
      if (traits.foldsOrderFreeIndexWhole && contract.supported() && reduceProgramPicksOrderFree(reduceProgramOf(contract)))
        return "";
      return host ? nativeCpuReduceOrder(contract, order) : nativeReduceOrder(contract, order);
    }
    case RowProgramKind::MAP: {
      if (stage.part < 0 || static_cast<size_t>(stage.part) >= d.map.outputs.size()) return "MAP stage is not a fold";
      const size_t output = static_cast<size_t>(stage.part);
      if (!kernelExprMapFolds(d.map.outputs[output])) return "MAP stage is not a fold";
      if (host) { order = hostMapOrder(d.map, output); return ""; }
      return nativeKernelExprMapFoldOrder(d.map, output, order);
    }
    case RowProgramKind::NORM:
      // A parameter-gradient stage folds in nativeNormParamOrder (KernelLaneTables.h):
      // a row kernel's chunked association, the same on both natives, or a
      // composite row's generic reduce engine, whose host and device orders differ.
      //
      // A windowed normalization's two stages (normStagesOf) both fold each
      // position's window serially (nativeNormOrder): stage 1 is the output's,
      // never a parameter gradient's.
      //
      // A row-statistics loss's stage 1 folds the kept per-row statistics
      // ACROSS ROWS in the one declared tree both natives resolve
      // (nativeNormRowsOrder), host and device alike; its stage 0's rows fold each
      // row's classes through distillationRowBlock (nativeNormOrder /
      // nativeCpuNormOrder resolve the same one). Its gradient has the one stage.
      if (isShapeTableNormStage(d, traits)) return "";
      if (d.normProgram.hasRowFolds() && stage.part > 0) return nativeNormRowsOrder(d.norm, order);
      if (stage.part > 0 && !d.normProgram.windowed) return nativeNormParamOrder(d.norm, stage.part - 1, traits.foldOrder, order);
      return host ? nativeCpuNormOrder(d.norm, order) : nativeNormOrder(d.norm, order);
    case RowProgramKind::LOSS_REDUCTION:
      return host ? nativeCpuLossOrder(d.loss, order) : nativeLossOrder(d.loss, order);
    case RowProgramKind::ROW_GRAPH:
    case RowProgramKind::MATMUL:
      if (!d.matmulParts.empty()) {
        if (stage.part < 0 || static_cast<size_t>(stage.part) >= d.matmulParts.size())
          return "a backward-pair stage names no part";
        return dispatchFoldOrder(d.matmulParts[static_cast<size_t>(stage.part)], traits, stage, order);
      }
      // A contraction's row pass (the rms-norm prologue of rms_norm_linear and
      // fused_rms_norm_swiglu, the only programs with passes) folds through the
      // row block tree on BOTH natives: helpers/cpu/rms_norm.cpp's rmsNorm_
      // resolves resolveReduceBlock(rmsNormRowBlock(), rowLen) via RowBlockFold.h's
      // rowBlockFold exactly as helpers/cuda/rms_norm.cu launches it, and
      // helpers/impl/fused_rms_norm_swiglu.cpp runs rmsNormLinear per projection.
      // There is no host-vs-device split to gate on `host`.
      if (d.matmulProgram.passes.empty()) return "";
      if (d.row == nullptr) return "contraction has no row";
      return kernel_templates::nativeOrderOf(*d.row, d.matmulAddressing.k, ReduceLaunch::BLOCK, "K slice", order);
    default:
      return "the dispatch has no fold";
  }
}

bool dispatchFoldOrderChunked(const RowDispatch& d, const LaneTableTraits& traits) {
  if (d.kind == RowProgramKind::LOSS_REDUCTION) {
    // admitStreamedLossReduction's guard (KernelTemplates.h), asked on the pass-fold stage: a loss with passes whose
    // whole-row order (this function's LOSS_REDUCTION case, the order loss_stage::orderOf resolves) folds more than
    // one threadRange chunk. d.lossProgram is lossReductionProgramOf(d.loss) (RowDispatchSelect.cpp); an unsupported
    // contract or a failed program declines before the guard.
    if (!d.loss.supported() || !d.lossProgram.ok() || d.lossProgram.passes.empty()) return false;
    ReduceOrder order;
    return dispatchFoldOrder(d, traits, KernelStage{}, order).empty() && order.chunks > 1;
  }
  if (d.kind != RowProgramKind::MAP && d.kind != RowProgramKind::REDUCE && d.kind != RowProgramKind::NORM) return false;
  const KernelStages planned = dispatchStages(d, traits);
  if (!planned.ok()) return false;
  for (const KernelStage& stage : planned.stages) {
    ReduceOrder order;
    if (!dispatchFoldOrder(d, traits, stage, order).empty() || order.chunks <= 1) continue;
    // MAP: the fold is one SUM pass (admitKernelExprMapFold). NORM: both stage guards test the stage order itself
    // (admitStreamedNormPasses, admitStreamedNormParamOutput).
    if (d.kind != RowProgramKind::REDUCE) return true;
    // REDUCE: admitStreamedReduce's guard, per pass. An identity output admits before any guard, and an unsupported
    // contract declines before it.
    const ReduceContract& contract = d.reduceOutputs.at(static_cast<size_t>(stage.part < 0 ? 0 : stage.part));
    if (contract.identity || !contract.supported()) continue;
    for (const ReducePass& pass : reduceProgramOf(contract).passes)
      if (kernel_templates::passFoldOrder(pass, order).chunks > 1 && !reduceMonoidIsIndex(pass.monoid)) return true;
  }
  return false;
}

std::vector<int> matmulExecutionOrder(const RowDispatch& d) {
  if (!d.matmulSequence.empty()) return d.matmulSequence;
  std::vector<int> order;
  order.reserve(d.matmulParts.size() + d.matmulCombines.size());
  for (size_t p = 0; p < d.matmulParts.size(); ++p) order.push_back(static_cast<int>(p));
  for (size_t c = 0; c < d.matmulCombines.size(); ++c) order.push_back(static_cast<int>(d.matmulParts.size() + c));
  return order;
}

namespace {
// Empty when every KernelStages::loops range is a non-empty range of the stages and any two ranges are
// disjoint or one holds the other (distinct ranges: two loops over the same stages would be one loop).
std::string stageLoopNestingRejection(const KernelStages& stages) {
  const std::vector<KernelStageLoop>& loops = stages.loops;
  for (size_t a = 0; a < loops.size(); ++a) {
    if (loops[a].count == 0 || loops[a].first + loops[a].count > stages.stages.size())
      return "stage loop " + std::to_string(a) + " is not a non-empty range of the program's " +
             std::to_string(stages.stages.size()) + " stages";
    if (loops[a].trips < 0) return "stage loop " + std::to_string(a) + " has a negative trip count";
    for (size_t b = 0; b < a; ++b) {
      const size_t aEnd = loops[a].first + loops[a].count;
      const size_t bEnd = loops[b].first + loops[b].count;
      const bool disjoint = aEnd <= loops[b].first || bEnd <= loops[a].first;
      const bool aHoldsB = loops[a].first <= loops[b].first && bEnd <= aEnd;
      const bool bHoldsA = loops[b].first <= loops[a].first && aEnd <= bEnd;
      if (loops[a].first == loops[b].first && loops[a].count == loops[b].count)
        return "stage loops " + std::to_string(b) + " and " + std::to_string(a) + " repeat the same range";
      if (!disjoint && !aHoldsB && !bHoldsA)
        return "stage loops " + std::to_string(b) + " and " + std::to_string(a) + " overlap without nesting";
    }
  }
  return "";
}

// The loop that opens at stage `s` inside [begin, end) (other than `enclosing`, the loop whose round this range
// is), or -1: the outermost loop starting at a stage is the longest one there. The one pick appendStageRange
// and appendStageRegions share, so a launch list and an in-module region nest the same loops.
int outermostLoopAt(const std::vector<KernelStageLoop>& loops, size_t s, size_t begin, size_t end, int enclosing) {
  int pick = -1;
  for (size_t l = 0; l < loops.size(); ++l) {
    if (static_cast<int>(l) == enclosing || loops[l].first != s || loops[l].first + loops[l].count > end) continue;
    if (enclosing >= 0 && loops[l].first == begin && loops[l].first + loops[l].count == end) continue;
    if (pick < 0 || loops[l].count > loops[static_cast<size_t>(pick)].count) pick = static_cast<int>(l);
  }
  return pick;
}

// Appends [begin, end) to `order`, each loop that starts inside it (other than `enclosing`, the loop whose
// round this is) repeated in place (outermostLoopAt).
void appendStageRange(const std::vector<KernelStageLoop>& loops, size_t begin, size_t end, int enclosing,
                      std::vector<size_t>& order) {
  size_t s = begin;
  while (s < end) {
    const int pick = outermostLoopAt(loops, s, begin, end, enclosing);
    if (pick < 0) {
      order.push_back(s++);
      continue;
    }
    const KernelStageLoop& loop = loops[static_cast<size_t>(pick)];
    for (LongType trip = 0; trip < loop.trips; ++trip)
      appendStageRange(loops, loop.first, loop.first + loop.count, pick, order);
    s = loop.first + loop.count;
  }
}

// Appends [begin, end) to `events` in declared order: each stage once, each loop that opens inside it
// (outermostLoopAt, the same pick appendStageRange repeats) bracketed by its LOOP_BEGIN / LOOP_END around its
// own range.
void appendStageRegions(const std::vector<KernelStageLoop>& loops, size_t begin, size_t end, int enclosing,
                        std::vector<StageLoopEvent>& events) {
  size_t s = begin;
  while (s < end) {
    const int pick = outermostLoopAt(loops, s, begin, end, enclosing);
    if (pick < 0) {
      events.push_back(StageLoopEvent{StageLoopEvent::Kind::STAGE, s++});
      continue;
    }
    const KernelStageLoop& loop = loops[static_cast<size_t>(pick)];
    events.push_back(StageLoopEvent{StageLoopEvent::Kind::LOOP_BEGIN, static_cast<size_t>(pick)});
    appendStageRegions(loops, loop.first, loop.first + loop.count, pick, events);
    events.push_back(StageLoopEvent{StageLoopEvent::Kind::LOOP_END, static_cast<size_t>(pick)});
    s = loop.first + loop.count;
  }
}
}  // namespace

std::string stageLaunchOrder(const KernelStages& stages, std::vector<size_t>& order) {
  order.clear();
  const std::string nesting = stageLoopNestingRejection(stages);
  if (!nesting.empty()) return nesting;
  appendStageRange(stages.loops, 0, stages.stages.size(), -1, order);
  return "";
}

std::string stageLoopRegions(const KernelStages& stages, std::vector<StageLoopEvent>& events) {
  events.clear();
  const std::string nesting = stageLoopNestingRejection(stages);
  if (!nesting.empty()) return nesting;
  appendStageRegions(stages.loops, 0, stages.stages.size(), -1, events);
  return "";
}

// Flattens one composed part's own program (`own`, numbered as if `part` were a top-level row) into the
// composing row's `result`: the ONE flattening that sconv2d/sconv2d_bp's separable parts and a composed
// MATMUL/RowGraph row's matmulParts share.
// - `touched` lists the composing pool's ordinals the part reads or writes. Each is checked against
//   `declaredPool`, the composing row's own declared intermediates, never a slot that an earlier part's
//   local scratch appended.
// - The part's local scratch is re-based onto new ordinals appended after every slot already in
//   `result.scratch`, so the combined pool never holds two intermediates under one ordinal.
// - Each flattened stage binds [touched..., reindexed-local...]. RowDispatchTemplates.h's
//   rebaseFlattenedPartScratch re-derives that order from the flattened stage's own `.scratch`.
// - stage.composedStage names which of the part's own stages this one is, so admitStage/emitMemberStage
//   pick that inner stage rather than always the first. The flattened stage's `.part` is `partIndex`.
// - The part's own stage loops are its program, so they are re-based onto the stages they now occupy.
//
// A part flattens to more than one stage, or with scratch of its own, only if it is a plain
// (non-separable) CONVOLUTION part, because only that part meets both conditions:
// - Its staged GEMM addresses its scratch by ordinal through DispatchIO::scratchSlot
//   (ConvolutionGemmTemplates.h, io.writeScratchOperand / scratchSlot(stage.scratch.at(0))).
// - Its lane types are independent of the stage (dispatchLaneTypes binds the part's whole program, part -1).
// Other families break one of them:
// - Some number their scratch by place in the stage's list (appendFoldStages' leading GRID partials,
//   LossStageHooks.h's trailing `finished`), which a prepended `touched` would shift.
// - Some bind per-stage lane types (a REDUCE part's stage k is reduceOutputs[k]), which the composing
//   stage cannot name.
// - A separable part's own pool is addressed by its own operand ordinals, never by the composing pool's.
// Each of those needs its own placement contract before it can flatten.
// A LINALG part has one: its one stage is one invocation per matrix of the batch (CarriedStageHooks.cpp's
// familyStages), its lane types are the contract's work and storage types whatever the stage, and its carried region
// resolves the stage's scratch through the emitting stage's bindings (CarriedStageHooks.h's carriedRegion), so the
// `touched` ordinals before it shift nothing. It is the part a converted row call of a LINALG op is
// (describeConvertedRowCall: matrix_determinant, log_matrix_determinant and logdet of a non-floating matrix, behind
// the cast node of their VALUE input).
static std::string appendPartStages(const RowDispatch& part, const KernelStages& own, const std::vector<int>& touched,
                                    size_t declaredPool, int partIndex, KernelStages& result) {
  for (int ordinal : touched)
    if (ordinal < 0 || static_cast<size_t>(ordinal) >= declaredPool) return "names an undeclared scratch ordinal";
  const bool flattens =
      (part.kind == RowProgramKind::CONVOLUTION && !isSeparableConvolutionWithPointwise(part)) ||
      part.kind == RowProgramKind::WINDOW || part.kind == RowProgramKind::ORDER ||
      part.kind == RowProgramKind::MAP || part.kind == RowProgramKind::REDUCE ||
      part.kind == RowProgramKind::LOSS_REDUCTION || part.kind == RowProgramKind::SCAN ||
      part.kind == RowProgramKind::LINALG || part.kind == RowProgramKind::ATTENTION ||
      part.kind == RowProgramKind::KV_SCATTER_DYNAMIC ||
      part.kind == RowProgramKind::COMPACTION ||
      (part.kind == RowProgramKind::NORM && part.normProgram.windowed);
  if ((own.stages.size() != 1 || !own.scratch.empty()) && !flattens)
    return "is a " + std::to_string(own.stages.size()) + "-stage program with " + std::to_string(own.scratch.size()) +
           " scratch slot(s) of its own; only plain CONVOLUTION, WINDOW, ORDER, MAP, REDUCE, LOSS_REDUCTION, SCAN, "
           "LINALG, ATTENTION, KV_SCATTER_DYNAMIC, COMPACTION, and windowed NORM parts' stages flatten into a composing row (appendPartStages)";
  std::vector<int> reindex(own.scratch.size());
  for (size_t i = 0; i < own.scratch.size(); ++i) {
    reindex[i] = static_cast<int>(result.scratch.size());
    result.scratch.push_back(own.scratch[i]);
  }
  const size_t base = result.stages.size();
  for (size_t i = 0; i < own.stages.size(); ++i) {
    KernelStage stage = own.stages[i];
    std::vector<int> combined = touched;
    for (int ordinal : stage.scratch) {
      if (ordinal < 0 || static_cast<size_t>(ordinal) >= reindex.size())
        return "names an undeclared scratch ordinal of its own";
      combined.push_back(reindex[static_cast<size_t>(ordinal)]);
    }
    stage.scratch = std::move(combined);
    if (stage.gridPartials > 0) stage.gridPartialsOffset += static_cast<int>(touched.size());
    // The part's own index space. An empty `space` selects the stage's declared output through
    // stageOutputShape(kernel, stage), and `kernel` is now the COMPOSING row's: with `.part` rewritten to
    // partIndex just below, it would name the composite's outputs[partIndex] (else outputs[0]), not this part's
    // result. trace's matrix_diag_part part ([..., K]) unravelled its positions and read OUTPUT_EXTENT against
    // trace's own output: rank 0 at a rank-2 input (the OUTPUT_EXTENT axis rejection), K read as the batch extent
    // at rank 3 (a gather past the input). So the space is stated here by stageOutputShape's own rule over the
    // PART's kernel (dispatchKernelOf: its outputs are its slot outputs): the output the inner stage names, else
    // output 0. It is STATED (KernelStage::spaceStated), so a part's rank-0 result is rank 0 and not the empty
    // space's "declared output" default: matmul_bp_bp's eps-scalar vector branch writes its sums and their scaling
    // as rank-0 scratch beside two [K] real outputs (KernelLaneCoverage.cpp's ROWCALL_PART_SPACE witness).
    if (!stage.spaceIsStated() && !part.slot.outputs.empty()) {
      if (part.kind == RowProgramKind::ORDER || (part.kind == RowProgramKind::WINDOW && stage.part == 1) ||
          (part.kind == RowProgramKind::NORM && part.normProgram.windowed) ||
          part.kind == RowProgramKind::LOSS_REDUCTION || part.kind == RowProgramKind::SCAN ||
          part.kind == RowProgramKind::LINALG || part.kind == RowProgramKind::ATTENTION ||
          part.kind == RowProgramKind::COMPACTION || stage.gridPass == 0) {
        stage.space = {stage.rows};
        stage.spaceStated = true;
      } else {
        const bool named = stage.part >= 0 && static_cast<size_t>(stage.part) < part.slot.outputs.size();
        stage.space = part.slot.outputs[named ? static_cast<size_t>(stage.part) : 0].shape;
        stage.spaceStated = true;
      }
    }
    stage.part = partIndex;
    // Its own field, never gridPass: KernelStage::publishes() and the lanes' grid scheduling
    // (e.g. SpirvSimtLane::beginKernel) read gridPass for every stage kind.
    stage.composedStage = static_cast<int>(i);
    result.stages.push_back(std::move(stage));
  }
  for (const KernelStageLoop& loop : own.loops)
    result.loops.push_back(KernelStageLoop{base + loop.first, loop.count, loop.trips});
  return "";
}

// The stages the dispatch's program runs as, before dispatchStages checks what they name.
static KernelStages programStages(const RowDispatch& d, const LaneTableTraits& traits) {
  if (!d.hasProgram()) return failedStages(d.nativeReason.empty() ? "the dispatch has no program" : d.nativeReason);
  if (isColumnConvolution(d)) return convolutionColumnStagesOf(dispatchColumnProgram(d));
  if (isSeparableConvolutionWithPointwise(d)) {
    // sconv2d/sconv2d_bp's own depthwise-then-pointwise chain: a plan-owned
    // scratch intermediate between two independent MAC-loop parts
    // (dispatchSeparableConvolutionParts), the SAME kind-agnostic staged-part
    // machinery a composed MATMUL row's own matmulParts already uses
    // (ADR-0156 4a). A whole-tensor lane carries the depthwise part's
    // intermediate as a value, never through emitter-host scratch: the central
    // whole-space value table (RowDispatchTemplates.h WholeSpaceScratchTable;
    // DispatchIO::write's outputScratch redirect stores the part's whole
    // result flat, readScratchOperand reshapes it to the pointwise part's
    // declared operand shape), the same composition the staged-matmul gate
    // below admits on a whole-space lane that registers RESHAPE.
    if (traits.wholeSpace && !traits.wholeSpaceReshapeLegal)
      return failedStages(row_dispatch::memberName(d) +
          ": a separable convolution's whole-space scratch intermediate needs a RESHAPE primitive this lane does not "
          "register (TensorLaneTable::legality(TensorOp::RESHAPE)); the central whole-space value table "
          "(RowDispatchTemplates.h) reshapes the depthwise part's held value to the pointwise part's declared shape");
    const SeparableConvolutionParts separable = dispatchSeparableConvolutionParts(d);
    if (!separable.ok()) return failedStages(separable.rejection);
    if (separable.scratchElements.size() != separable.scratchTypes.size())
      return failedStages(row_dispatch::memberName(d) +
          ": a separable convolution's scratch elements and types disagree in count");
    const auto scratchElementsFit = [](LongType elements, DataType type) {
      if (elements < 0 || type == DataType::UNKNOWN || type == DataType::INHERIT) return false;
      const auto bytes = DataTypeUtils::sizeOfElement(type);
      return bytes > 0 && static_cast<uint64_t>(elements) <=
                               static_cast<uint64_t>(std::numeric_limits<LongType>::max()) / bytes;
    };
    KernelStages result;
    result.staged = true;
    for (size_t ord = 0; ord < separable.scratchElements.size(); ++ord) {
      if (!scratchElementsFit(separable.scratchElements[ord], separable.scratchTypes[ord]))
        return failedStages(row_dispatch::memberName(d) +
            ": a separable convolution scratch slot is empty or exceeds an INT64-addressed allocation");
      result.scratch.push_back(KernelScratch{separable.scratchElements[ord], separable.scratchTypes[ord]});
    }
    const size_t realInputs = d.slot.inputs.size();
    for (size_t p = 0; p < separable.parts.size(); ++p) {
      const RowDispatch& part = separable.parts[p];
      // Every part is its own plain forward or gradient-view MAC loop
      // (dispatchConvolutionSchedule/isMacOnlyConvolution): it resolves to one
      // stage of its own (every gradient-view part, and every forward part
      // whose own layout needs no GEMM staging), or, when a groups==1 forward
      // part's own layout needs ConvolutionGemmTemplates.h's two-part staged
      // GEMM (case (c), RowDispatchStages.cpp's own dispatchStages CONVOLUTION
      // branch), its own two stages and one scratch slot -- flattened into
      // THIS row's own stage list and scratch pool below instead of nested
      // inside a single stage, re-derived here fresh (ADR-0141 admission ==
      // build), never cached.
      const KernelStages own = dispatchStages(part, traits);
      if (!own.ok())
        return failedStages("separable convolution part " + std::to_string(p) + ": " + own.rejection);
      std::vector<int> touched;
      for (int role : part.partInputRoles)
        if (matmulOperandIsScratch(role, realInputs)) touched.push_back(matmulScratchOrdinal(role, realInputs));
      if (part.partOutputScratch >= 0) touched.push_back(part.partOutputScratch);
      // The shared flattening (appendPartStages above). Its `touched` ordinals are checked against the
      // separable pool's own declared intermediates, not the growing combined pool, so an earlier part's
      // re-based staged-GEMM scratch can never pass for a cross-part intermediate.
      const std::string why =
          appendPartStages(part, own, touched, separable.scratchElements.size(), static_cast<int>(p), result);
      if (!why.empty()) return failedStages("separable convolution part " + std::to_string(p) + " " + why);
    }
    if (!result.loops.empty() && !traits.stageLoops)
      return failedStages(row_dispatch::memberName(d) +
                          ": a flattened stage loop requires LaneTableTraits::stageLoops");
    const std::string nesting = stageLoopNestingRejection(result);
    if (!nesting.empty()) return failedStages(row_dispatch::memberName(d) + ": " + nesting);
    return result;
  }
  if (isMacOnlyConvolution(d)) {
    // One positions stage per written output, its part the output it writes (the
    // contractionStagesOf convention): each is its own MAC-loop schedule over its own
    // positions (convolutionGradientScheduleOf / deconvolutionScheduleOf).
    const std::vector<int> outputs = dispatchConvolutionOutputs(d);
    if (outputs.empty()) return failedStages("the convolution gradient binds no gradient output");
    bool hasShapeTable = false;
    for (size_t st = 0; st < d.runtimeState.size(); ++st) {
      if (runtimeStateContent(d, st) == RuntimeStateContent::SHAPE_TABLE) {
        hasShapeTable = true;
        break;
      }
    }
    KernelStages result;
    result.staged = outputs.size() > 1;
    for (int output : outputs) {
      const ConvolutionSchedule schedule = dispatchConvolutionSchedule(d, output);
      if (!schedule.ok()) return failedStages(schedule.rejection);
      KernelStage stage{output, -1, schedule.positions, 0, {}};
      if (outputs.size() == 1 && output == 0 && hasShapeTable && traits.stageRowsFromShapeTable &&
          !d.slot.outputs.empty()) {
        const int spaceArgument = static_cast<int>(d.slot.inputs.size() + d.runtimeState.size());
        for (size_t axis = 0; axis < d.slot.outputs[0].shape.size(); ++axis) {
          stage.rowExtents.push_back(KernelStageExtent{spaceArgument, static_cast<int>(axis)});
        }
      }
      result.stages.push_back(std::move(stage));
    }
    return result;
  }
  if (d.kind == RowProgramKind::CONVOLUTION) {
    const ConvolutionSchedule schedule = dispatchConvolutionSchedule(d);
    if (!schedule.ok()) return failedStages(schedule.rejection);
    const std::vector<LongType>& outShape = d.slot.outputs.at(0).shape;
    bool hasShapeTable = false;
    for (size_t st = 0; st < d.runtimeState.size(); ++st) {
      if (runtimeStateContent(d, st) == RuntimeStateContent::SHAPE_TABLE) {
        hasShapeTable = true;
        break;
      }
    }
    // Case (c) (ConvolutionGemmTemplates.h's own header doc, ADR-0159 gap 3): the
    // GEMM's own two-part staged program -- never for groups != 1 (the MAC loop is that
    // geometry's schedule regardless) -- admitted exactly when its m*n scratch fits a
    // LongType-addressed allocation. Local byte-overflow guard (CarriedStageHooks.cpp's
    // scratchFits mirrors this exact check for its own scratch consumers; kept local here
    // rather than reached across translation units, same as the staged-matmul check above).
    // A staged program's plan-owned scratch is a streamed-lane concept (the staged-matmul
    // decline above, RowDispatchStages.cpp's own DENSE_RECURRENCE precedent): a whole-tensor
    // lane never reaches TensorOp::POSITIONS/LaneIndexBridge admission anyway
    // (admitConvolutionGemm), so it keeps the plain one-part MAC-loop stage below unconditionally.
    // A dynamic-spatial CONVOLUTION carrying SHAPE_TABLE runs as one scratch-free stage whose
    // row count comes from output 0's runtime extents (ADR-0194).
    if (!hasShapeTable && !traits.wholeSpace && schedule.groups == 1 && convolutionGemmNeedsStaging(schedule, outShape)) {
      const ConvolutionGemmTiling tiling = convolutionGemmTilingOf(schedule, outShape);
      const auto scratchElementsFit = [](LongType elements, DataType type) {
        if (elements < 0 || type == DataType::UNKNOWN || type == DataType::INHERIT) return false;
        const auto bytes = DataTypeUtils::sizeOfElement(type);
        return bytes > 0 && static_cast<uint64_t>(elements) <=
                                 static_cast<uint64_t>(std::numeric_limits<LongType>::max()) / bytes;
      };
      const bool scratchElementsOverflow = tiling.m < 0 || tiling.n < 0 ||
          (tiling.m != 0 && tiling.n > std::numeric_limits<LongType>::max() / tiling.m);
      const LongType scratchElements = scratchElementsOverflow ? -1 : tiling.m * tiling.n;
      if (!scratchElementsOverflow && scratchElementsFit(scratchElements, schedule.accumulator)) {
        KernelStages result;
        result.staged = true;
        result.scratch.push_back(KernelScratch{scratchElements, schedule.accumulator});
        // Part 0: the CONTRACT only (emitConvolutionGemmContract), storing its raw [M,N]/[N,M]
        // result into scratch instead of ever reshaping it into `outShape` (never valid for
        // case (c) -- the whole reason this orientation has no direct, one-part presentation).
        // A groups==1 GEMM's positions form its [M,N] product (ADR 0162): a lane whose programs
        // present tiles presents one of that space per program, the SAME tiledSpace convention
        // the direct (case (a)/(b)) one-part stage below already uses.
        // Built by convolutionGemmContractStageOf, the stage part 1 also reads its verdict from.
        result.stages.push_back(convolutionGemmContractStageOf(schedule, outShape));
        // Part 1: a plain per-real-position stage (schedule.positions, no tiledSpace -- never
        // TILE/WHOLE) that reads part 0's scratch back and runs emitConvolutionGemmEpilogue.
        result.stages.push_back(KernelStage{1, -1, schedule.positions, 0, {0}});
        return result;
      }
      // The GEMM's own scratch would overflow a LongType-addressed allocation: decline the GEMM
      // entirely here (an admission choice, not a runtime fallback, ADR-0141 "admission ==
      // build") -- the plain one-part MAC-loop stage below is this row's schedule instead,
      // exactly like groups != 1 or an invalid channel axis already is.
    }
    KernelStages result;
    result.stages.push_back(KernelStage{0, -1, schedule.positions, 0, {}});
    if (hasShapeTable && traits.stageRowsFromShapeTable) {
      const int spaceArgument = static_cast<int>(d.slot.inputs.size() + d.runtimeState.size());
      for (size_t axis = 0; axis < outShape.size(); ++axis) {
        result.stages.back().rowExtents.push_back(KernelStageExtent{spaceArgument, static_cast<int>(axis)});
      }
    } else {
      // A groups==1 GEMM's positions form its [M,N] product (ADR 0162): a lane whose programs
      // present tiles presents one of that space per program.
      result.stages.back().tiledSpace = convolutionGemmTiledSpace(schedule, outShape);
    }
    return result;
  }
  if (hasPositionProgram(d.kind)) {
    bool hasShapeTable = false;
    for (size_t state = 0; state < d.runtimeState.size(); ++state) {
      if (runtimeStateContent(d, state) == RuntimeStateContent::SHAPE_TABLE) {
        hasShapeTable = true;
        break;
      }
    }
    KernelStages result;
    result.staged = d.slot.outputs.size() > 1;
    for (size_t output = 0; output < d.slot.outputs.size(); ++output) {
      const auto program = positionProgramOf(d, output);
      if (!program.supported()) return failedStages(program.reason);
      KernelStage stage{static_cast<int>(output), -1, d.slot.outputs[output].elements(), 0, {}};
      if (hasShapeTable && traits.stageRowsFromShapeTable && d.slot.outputs[output].elements() > 0) {
        const int spaceArgument = static_cast<int>(d.slot.inputs.size() + d.runtimeState.size() + output);
        for (size_t axis = 0; axis < d.slot.outputs[output].shape.size(); ++axis) {
          stage.rowExtents.push_back(KernelStageExtent{spaceArgument, static_cast<int>(axis)});
        }
      }
      result.stages.push_back(std::move(stage));
    }
    return result;
  }
  // A hook-dispatched family plans its own stages, for whole-tensor and
  // invocation lanes alike (FamilyStageDispatch.h).
  if (isFamilyKind(d.kind)) {
    KernelStages family = visitFamilyKind(
        d.kind, [&](auto tag) { return familyStages(tag, d, traits); },
        [&]() { return failedStages(row_dispatch::missingCentralProgramReason(d.kind)); });
    // A family that repeats a stage range meets the gates a RowGraph LOOP meets on the staged matmul path
    // below: a lane whose executor runs no stage loops would run the body once, a runtime-state binding would
    // advance once per round, and the ranges must nest as stageLaunchOrder / stageLoopRegions read them.
    if (family.ok() && !family.loops.empty()) {
      if (!traits.stageLoops)
        return failedStages(row_dispatch::memberName(d) +
                            ": the program repeats a stage range, which this lane's executor does not run "
                            "(LaneTableTraits::stageLoops)");
      if (dispatchDrawsRuntimeState(d))
        return failedStages(row_dispatch::memberName(d) +
                            ": a program that repeats a stage range carries no runtime state");
      const std::string nesting = stageLoopNestingRejection(family);
      if (!nesting.empty()) return failedStages(row_dispatch::memberName(d) + ": " + nesting);
    }
    return family;
  }
  // A backward pair's independent CONTRACT results are separate stages of the
  // same program, stage p its part p's one forward-GEMM stage, on whole-tensor
  // and invocation lanes alike. A staged program's own plan-owned scratch
  // (matmulCombines / a part's scratch-bound operand, RowDispatch.h's
  // matmulOperandIsScratch) is a streamed-lane concept only -- exactly like
  // DENSE_RECURRENCE's own runtime-loop scratch ring just above, which this
  // mirrors: a whole-tensor lane carries an intermediate as a value in its
  // own functional composition, never through emitter-host scratch, so it
  // declines here instead of reaching a lane that cannot bind KernelScratch.
  if (stagesAsMatmul(d.kind) && !d.matmulParts.empty()) {
    const size_t realInputs = d.slot.inputs.size();
    // ADR-0156 v3: an extended operand index past every genuine scratch
    // ordinal (matmulOperandIsScratch's own range) names a sibling node's
    // real output directly instead (matmulOperandIsRealOutput) and touches
    // no scratch at all -- every `touchesScratch` site below must check
    // that FIRST, since matmulOperandIsScratch alone would misclassify it.
    const size_t scratchCount = d.matmulScratchTypes.size();
    const auto partTouchesScratch = [realInputs, scratchCount](const RowDispatch& part) {
      // ADR-0156 4a: any part kind reads an extended operand index from
      // scratch and may write its output 0 to partOutputScratch.
      if (part.partOutputScratch >= 0) return true;
      // ADR-0184 D2: a multi-result part's later results may write scratch too.
      for (const RowDispatch::PartResultSink& sink : part.partMoreResultSinks)
        if (sink.scratch >= 0) return true;
      const auto touchesScratch = [realInputs, scratchCount](int role) {
        return !matmulOperandIsRealOutput(role, realInputs, scratchCount) && matmulOperandIsScratch(role, realInputs);
      };
      for (int role : part.partInputRoles)
        if (touchesScratch(role)) return true;
      if (part.partInputRoles.empty())
        for (size_t at = realInputs; at < part.slot.inputs.size(); ++at)
          if (touchesScratch(static_cast<int>(at)) && part.slot.inputs[at].type != DataType::UNKNOWN) return true;
      const MatmulAddressing& a = part.matmulAddressing;
      if (touchesScratch(a.leftInput) || a.outputScratch >= 0 ||
          (a.outputSliceAxis >= 0 && a.outputSliceOrdinal >= 0))
        return true;
      for (int input : a.rightInputs) if (touchesScratch(input)) return true;
      for (int input : a.paramInputs) if (touchesScratch(input)) return true;
      // A REDUCE-kind member part (dora_matmul_bp's rowsum, lokr_matmul_bp's
      // dLdBa/dLdC) is just as scratch-bound through ReduceContract's own
      // dataSrcs/outputScratch encoding (ReduceContract.h doc) -- the SAME
      // predicate, read here instead of re-derived.
      for (const ReduceContract& r : part.reduceOutputs) {
        if (r.outputScratch >= 0) return true;
        for (int src : r.dataSrcs) if (touchesScratch(src)) return true;
      }
      return false;
    };
    // The real-output-reading counterpart of partTouchesScratch above: a
    // later staged part's operand that names an earlier node's real output
    // directly (matmulOperandIsRealOutput, RangeSource::outputBound) reads
    // through DispatchIO::readRealOutputOperand -> lane.loadOutputTensor at
    // emission (RowDispatch.h), which only exists on a lane HasOutputRead
    // recognizes. Scratch and real-output are mutually exclusive past
    // realInputs (matmulOperandIsScratch's own broad `>= realInputs` range
    // covers both; matmulOperandIsRealOutput narrows to this one), so this
    // walks the exact same input-role sites partTouchesScratch does, minus
    // the output-direction-only scratch sinks (partOutputScratch,
    // a.outputScratch, r.outputScratch) that have no real-output analogue.
    const auto partTouchesRealOutput = [realInputs, scratchCount](const RowDispatch& part) {
      const auto touchesRealOutput = [realInputs, scratchCount](int role) {
        return matmulOperandIsRealOutput(role, realInputs, scratchCount);
      };
      for (int role : part.partInputRoles)
        if (touchesRealOutput(role)) return true;
      if (part.partInputRoles.empty())
        for (size_t at = realInputs; at < part.slot.inputs.size(); ++at)
          if (touchesRealOutput(static_cast<int>(at)) && part.slot.inputs[at].type != DataType::UNKNOWN) return true;
      const MatmulAddressing& a = part.matmulAddressing;
      if (touchesRealOutput(a.leftInput)) return true;
      for (int input : a.rightInputs) if (touchesRealOutput(input)) return true;
      for (int input : a.paramInputs) if (touchesRealOutput(input)) return true;
      for (const ReduceContract& r : part.reduceOutputs)
        for (int src : r.dataSrcs) if (touchesRealOutput(src)) return true;
      return false;
    };
    const bool staged = !d.matmulCombines.empty() ||
        std::any_of(d.matmulParts.begin(), d.matmulParts.end(), partTouchesScratch);
    if (staged && traits.wholeSpace && !traits.wholeSpaceReshapeLegal)
      return failedStages(row_dispatch::memberName(d) +
          ": a staged program's whole-space scratch combine needs a RESHAPE primitive this lane does not "
          "register (TensorLaneTable::legality(TensorOp::RESHAPE)); the central whole-space value table "
          "(RowDispatch.h) reshapes every scratch read back to its producer's declared shape before any "
          "downstream part/combine reads it");
    // ADR-0156 v3 / RowDispatch.h's HasOutputRead: admission, not dispatch,
    // must own this decline -- a lane without per-element output read-back
    // must never reach DispatchIO::readRealOutputOperand's own
    // THROW_EXCEPTION. That throw is unreachable only when every path
    // that could hand it a RangeSource::outputBound() source has already
    // declined here, exactly like the wholeSpace decline immediately above.
    if (!traits.outputReadBack && std::any_of(d.matmulParts.begin(), d.matmulParts.end(), partTouchesRealOutput))
      return failedStages(row_dispatch::memberName(d) +
          ": a staged program reads a sibling node's real output directly, which needs per-element output "
          "read-back (DispatchIO::readRealOutputOperand / Lane::loadOutputTensor); this lane has none");
    // Local byte-overflow guard (CarriedStageHooks.cpp's scratchFits mirrors
    // this exact check for its own scratch consumers; kept local here rather
    // than reached across translation units).
    const auto scratchElementsFit = [](LongType elements, DataType type) {
      if (elements < 0 || type == DataType::UNKNOWN || type == DataType::INHERIT) return false;
      const auto bytes = DataTypeUtils::sizeOfElement(type);
      return bytes > 0 && static_cast<uint64_t>(elements) <=
                               static_cast<uint64_t>(std::numeric_limits<LongType>::max()) / bytes;
    };
    // U7 rowgraph-loop: a repeated step range runs only on a lane whose executor repeats it (stageLoops);
    // any other lane would run the body once, so it declines here, before a stage is built.
    if (!d.matmulLoops.empty() && !traits.stageLoops)
      return failedStages(row_dispatch::memberName(d) +
          ": the program repeats a stage range (a RowGraph LOOP body), which this lane's executor does not run "
          "(LaneTableTraits::stageLoops)");
    // A runtime-state binding advances its generator once per execution, at the one stage that last reads it;
    // a repeated range would read or advance it again every round if a drawing part sits inside the loop.
    // A SHAPE_TABLE is read, never advanced (dispatchDrawsRuntimeState), and a drawing part outside every loop
    // executes once per call.
    if (!d.matmulLoops.empty() && dispatchDrawsRuntimeState(d)) {
      const std::vector<int> execOrder = matmulExecutionOrder(d);
      for (const RowDispatch::StageLoop& loop : d.matmulLoops) {
        for (int sIdx = loop.first; sIdx < loop.first + loop.count; ++sIdx) {
          if (sIdx >= 0 && static_cast<size_t>(sIdx) < execOrder.size()) {
            const int entry = execOrder[static_cast<size_t>(sIdx)];
            if (entry >= 0 && static_cast<size_t>(entry) < d.matmulParts.size() &&
                dispatchDrawsRuntimeState(d.matmulParts[static_cast<size_t>(entry)])) {
              return failedStages(row_dispatch::memberName(d) +
                                  ": a repeated stage range carries no generator runtime state");
            }
          }
        }
      }
    }
    KernelStages result;
    result.staged = true;
    if (d.matmulScratchTypes.size() != d.matmulScratchElements.size())
      return failedStages(row_dispatch::memberName(d) + ": a staged matmul scratch slot has no declared dtype");
    for (size_t i = 0; i < d.matmulScratchElements.size(); ++i) {
      const LongType elements = d.matmulScratchElements[i];
      const DataType type = d.matmulScratchTypes[i];
      if (elements < 0) return failedStages(row_dispatch::memberName(d) + ": a staged matmul scratch slot has a negative element count");
      if (!scratchElementsFit(elements, type))
        return failedStages(row_dispatch::memberName(d) + ": staged matmul scratch byte size exceeds INT64");
      result.scratch.push_back(KernelScratch{elements, type});
    }
    // ADR-0141 storage views across scratch (RangeSource::scratchRetype): a part that reads or writes an ordinal
    // through a view at another type runs only on a lane that reinterprets the value bit for bit (retypeScratch).
    const std::string scratchRetype = stagedScratchRetypeRejection(d, traits.retypesScratchStorage);
    if (!scratchRetype.empty()) return failedStages(row_dispatch::memberName(d) + ": " + scratchRetype);
    const auto scratchOrdinalsOf = [&](const RowDispatch& part) {
      std::vector<int> touched;
      const MatmulAddressing& a = part.matmulAddressing;
      const auto note = [&](int index) {
        if (matmulOperandIsRealOutput(index, realInputs, scratchCount)) return;
        if (matmulOperandIsScratch(index, realInputs)) touched.push_back(matmulScratchOrdinal(index, realInputs));
      };
      note(a.leftInput);
      if (a.outputScratch >= 0) touched.push_back(a.outputScratch);
      if (a.outputSliceAxis >= 0 && a.outputSliceOrdinal >= 0) touched.push_back(a.outputSliceOrdinal);
      for (int input : a.rightInputs) note(input);
      for (int input : a.paramInputs) note(input);
      // Mirrors partTouchesScratch above: a REDUCE-kind member part's own
      // scratch ordinals (ReduceContract::dataSrcs/outputScratch) are tracked
      // the same way a GEMM part's are, through the same `note`.
      for (const ReduceContract& r : part.reduceOutputs) {
        if (r.outputScratch >= 0) touched.push_back(r.outputScratch);
        for (int src : r.dataSrcs) note(src);
      }
      // ADR-0156 4a: any part kind's extended operands and partOutputScratch
      // (a GEMM part's roles are among its extended operands too; each
      // ordinal is bound once).
      if (part.partInputRoles.empty()) {
        for (size_t at = realInputs; at < part.slot.inputs.size(); ++at)
          if (part.slot.inputs[at].type != DataType::UNKNOWN) note(static_cast<int>(at));
      } else {
        for (int role : part.partInputRoles) note(role);
      }
      if (part.partOutputScratch >= 0) touched.push_back(part.partOutputScratch);
      // ADR-0184 D2: each later result's scratch sink is bound by the same stage.
      for (const RowDispatch::PartResultSink& sink : part.partMoreResultSinks)
        if (sink.scratch >= 0) touched.push_back(sink.scratch);
      std::vector<int> unique;
      for (int ordinal : touched)
        if (std::find(unique.begin(), unique.end(), ordinal) == unique.end()) unique.push_back(ordinal);
      return unique;
    };
    const auto emitPartStage = [&](size_t p) -> std::string {
      const KernelStages own = dispatchStages(d.matmulParts[p], traits);
      if (!own.ok()) return "staged part " + std::to_string(p) + ": " + own.rejection;
      // The shared flattening (appendPartStages): a single-stage part is one stage binding exactly its
      // touched pool ordinals; a plain CONVOLUTION part whose own layout needs ConvolutionGemmTemplates.h's
      // two-part staged GEMM (a RowGraph conv2d ROW_CALL node, pointwise_conv2d) is its CONTRACT and its
      // epilogue, and its GEMM scratch is re-based after the RowGraph pool (d.matmulScratchElements).
      const std::string why = appendPartStages(d.matmulParts[p], own, scratchOrdinalsOf(d.matmulParts[p]),
                                               d.matmulScratchElements.size(), static_cast<int>(p), result);
      return why.empty() ? why : "staged part " + std::to_string(p) + " " + why;
    };
    const auto emitCombineStage = [&](size_t c) -> std::string {
      const MatmulScratchCombine& combine = d.matmulCombines[c];
      if (combine.elements < 0)
        return "staged matmul combine " + std::to_string(c) + " has a negative element count";
      // leftIsRealInput (RowDispatch.h's MatmulScratchCombine doc): `left` is
      // a real `slot.inputs` ordinal, never a scratch one.
      if (combine.leftIsRealInput && (combine.left < 0 || static_cast<size_t>(combine.left) >= d.slot.inputs.size()))
        return "staged matmul combine " + std::to_string(c) + " names an undeclared real input for leftIsRealInput";
      std::vector<int> touched;
      if (!combine.leftIsRealInput) touched.push_back(combine.left);
      if (matmulCombineWritesScratch(combine.output)) touched.push_back(matmulCombineScratchOrdinal(combine.output));
      for (int ordinal : touched)
        if (ordinal < 0 || static_cast<size_t>(ordinal) >= result.scratch.size())
          return "staged matmul combine " + std::to_string(c) + " names an undeclared scratch ordinal";
      result.stages.push_back(
          KernelStage{static_cast<int>(d.matmulParts.size() + c), -1, combine.elements, 0, touched});
      return "";
    };
    // Walks matmulExecutionOrder(d) -- d.matmulSequence when non-empty (an
    // explicit order; loha_matmul's lohaOutput part reads the combine that
    // produced lohaDelta, which the default "all parts, then all combines"
    // order cannot express), otherwise that same default order. One decode:
    // KernelSpecConsistency.cpp's crossCheckRowGraphs reads the SAME
    // function, so neither ever disagrees about a sequenced program's real
    // run order.
    std::vector<bool> partSeen(d.matmulParts.size(), false), combineSeen(d.matmulCombines.size(), false);
    // stepStage[s] is the first stage sequence step s emitted; its last entry is the end of the stage list.
    std::vector<size_t> stepStage;
    for (int entry : matmulExecutionOrder(d)) {
      stepStage.push_back(result.stages.size());
      if (entry < 0) return failedStages(row_dispatch::memberName(d) + ": a staged matmul sequence entry is negative");
      const size_t index = static_cast<size_t>(entry);
      if (index < d.matmulParts.size()) {
        if (partSeen[index]) return failedStages(row_dispatch::memberName(d) + ": staged matmul sequence repeats part " + std::to_string(index));
        partSeen[index] = true;
        const std::string why = emitPartStage(index);
        if (!why.empty()) return failedStages(why);
      } else if (index - d.matmulParts.size() < d.matmulCombines.size()) {
        const size_t c = index - d.matmulParts.size();
        if (combineSeen[c]) return failedStages(row_dispatch::memberName(d) + ": staged matmul sequence repeats combine " + std::to_string(c));
        combineSeen[c] = true;
        const std::string why = emitCombineStage(c);
        if (!why.empty()) return failedStages(why);
      } else {
        return failedStages(row_dispatch::memberName(d) + ": staged matmul sequence entry " + std::to_string(entry) + " names neither a part nor a combine");
      }
    }
    if (std::any_of(partSeen.begin(), partSeen.end(), [](bool seen) { return !seen; }) ||
        std::any_of(combineSeen.begin(), combineSeen.end(), [](bool seen) { return !seen; }))
      return failedStages(row_dispatch::memberName(d) + ": staged matmul sequence omits a declared part or combine");
    stepStage.push_back(result.stages.size());
    // A sequence step emits one combine stage, or its part's flattened stages (appendPartStages: two for a
    // staged CONVOLUTION part), so a loop's step range maps onto the stage range its steps emitted.
    const size_t steps = stepStage.size() - 1;
    for (const RowDispatch::StageLoop& loop : d.matmulLoops) {
      if (loop.first < 0 || loop.count <= 0 || loop.trips < 0)
        return failedStages(row_dispatch::memberName(d) + ": a staged matmul loop names an empty or negative range");
      const size_t first = static_cast<size_t>(loop.first);
      const size_t last = first + static_cast<size_t>(loop.count);
      if (last > steps)
        return failedStages(row_dispatch::memberName(d) + ": a staged matmul loop names a step past its sequence");
      result.loops.push_back(KernelStageLoop{stepStage[first], stepStage[last] - stepStage[first], loop.trips});
    }
    if (!result.loops.empty() && !traits.stageLoops)
      return failedStages(row_dispatch::memberName(d) +
                          ": a flattened stage loop requires LaneTableTraits::stageLoops");
    const std::string nesting = stageLoopNestingRejection(result);
    if (!nesting.empty()) return failedStages(row_dispatch::memberName(d) + ": " + nesting);
    return result;
  }
  if (traits.wholeSpace) {
    // Admission still checks the real family handler. A whole-tensor stage
    // alone is scheduling metadata, never evidence that a family emitted.
    KernelStages result;
    if (d.kind == RowProgramKind::REDUCE) {
      result.staged = d.reduceOutputs.size() > 1;
      for (size_t k = 0; k < d.reduceOutputs.size(); ++k)
        result.stages.push_back(KernelStage{static_cast<int>(k), -1,
            kernel_templates::elementsOf(d.reduceOutputs[k].outputShape), 0, {}});
    } else {
      result.stages.push_back(KernelStage{-1, -1, outputElements(d), 0, {}});
    }
    return result;
  }
  if (traits.foldOrder == LaneFoldOrder::DEVICE_BLOCK) {
    if (d.kind == RowProgramKind::MAP) {
      KernelStages stages = kernelExprMapStagesOf(d.map);
      bool hasShapeTable = false;
      for (size_t state = 0; state < d.runtimeState.size(); ++state) {
        if (runtimeStateContent(d, state) == RuntimeStateContent::SHAPE_TABLE) {
          hasShapeTable = true;
          break;
        }
      }
      const bool gatherRowExtents =
          !d.mapReadsShapeTableExtents && d.map.indexRead.present && hasShapeTable &&
          traits.stageRowsFromShapeTable && !d.slot.outputs.empty() && !d.slot.outputs[0].shape.empty();
      if ((d.mapReadsShapeTableExtents || gatherRowExtents) && stages.ok()) {
        const int spaceArgument = static_cast<int>(d.slot.inputs.size() + d.runtimeState.size() +
                                                   (d.kernelStatusCode != 0 ? 1u : 0u));
        for (KernelStage& stage : stages.stages) {
          if (stage.part < 0) {
            for (size_t axis = 0; axis < d.map.space.size(); ++axis) {
              stage.rowExtents.push_back(KernelStageExtent{spaceArgument, static_cast<int>(axis)});
            }
          }
        }
      }
      return stages;
    }
    if (d.kind == RowProgramKind::REDUCE) {
      if (isShapeTableReduceStage(d, traits)) {
        KernelStages stages;
        const LongType rows = kernel_templates::elementsOf(d.reduceOutputs[0].outputShape);
        KernelStage stage{0, -1, rows, 1, {}};
        const int spaceArgument = static_cast<int>(d.slot.inputs.size() + d.runtimeState.size());
        for (size_t axis = 0; axis < d.slot.outputs[0].shape.size(); ++axis) {
          stage.rowExtents.push_back(KernelStageExtent{spaceArgument, static_cast<int>(axis)});
        }
        stages.stages.push_back(std::move(stage));
        return stages;
      }
      return reduceStagesOf(d.reduceOutputs);
    }
    if (d.kind == RowProgramKind::NORM) {
      if (isShapeTableNormStage(d, traits)) {
        KernelStages stages;
        const LongType rows = normRowCount(d.norm);
        stages.stages.push_back(KernelStage{-1, -1, rows, 1, {}});
        return stages;
      }
      return normStagesOf(d.norm);
    }
  }
  KernelStages result;
  switch (d.kind) {
    case RowProgramKind::MAP: {
      bool positions = d.map.outputs.empty();
      for (size_t k = 0; k < d.map.outputs.size(); ++k) {
        if (!kernelExprMapFolds(d.map.outputs[k])) { positions = true; continue; }
        result.staged = true;
        kernel_templates::appendFoldStages(result, static_cast<int>(k),
            kernel_templates::elementsOf(d.map.outputs[k].shape), hostMapOrder(d.map, k),
            {kernel_templates::termSumPass()}, d.compute);
      }
      if (positions) {
        KernelStage stage{-1, -1, kernel_templates::elementsOf(d.map.space), 0, {}};
        // ADR-0194 section 5 and the section 7 amendment (ruling 80608be6): a MAP that reads its extents from its
        // SHAPE_TABLE counts its positions from output 0's record (kernel argument slot inputs + runtime operands),
        // which spans the index space. A lane that does not read stage rows from the table declines it in
        // stageRowExtentsRejection.
        if (d.mapReadsShapeTableExtents) {
          const int spaceArgument = static_cast<int>(d.slot.inputs.size() + d.runtimeState.size());
          for (size_t axis = 0; axis < d.map.space.size(); ++axis)
            stage.rowExtents.push_back(KernelStageExtent{spaceArgument, static_cast<int>(axis)});
        }
        result.stages.push_back(std::move(stage));
      }
      return result;
    }
    case RowProgramKind::REDUCE:
      result.staged = d.reduceOutputs.size() > 1;
      for (size_t k = 0; k < d.reduceOutputs.size(); ++k) {
        const ReduceContract& contract = d.reduceOutputs[k];
        if (!contract.supported()) return failedStages(contract.reason);
        ReduceOrder order;
        if (!contract.identity) {
          const std::string why = nativeCpuReduceOrder(contract, order);
          if (!why.empty()) return failedStages(why);
        }
        result.stages.push_back(KernelStage{static_cast<int>(k), -1,
            kernel_templates::elementsOf(contract.outputShape), contract.identity ? 0 : 1, {}});
      }
      return result;
    case RowProgramKind::NORM: {
      const NormContract& c = d.norm;
      if (!c.supported()) return failedStages(c.reason);
      // A windowed normalization's two stages are the host's as they are a
      // device's: each position's window folds serially on both natives.
      if (d.normProgram.windowed) return normStagesOf(c);
      // A row-statistics loss's two stages (normStagesOf) run each row's, and then the
      // rows', declared tree on the host's one invocation per row (the host chunk lanes fold a
      // {lanes, group} tree in-program). Its gradient is the ordinary one row kernel below.
      if (d.normProgram.hasRowFolds()) {
        KernelStages plan = normStagesOf(c);
        for (KernelStage& stage : plan.stages) stage.lanes = 1;
        return plan;
      }
      const LongType rows = normRowCount(c);
      if (d.normProgram.paramOutputs.size() != c.paramOutputShapes.size())
        return failedStages("normalization parameter-gradient outputs differ from the row program");
      // normStagesOf's rule: a gradient summing one term is written by the row stage.
      std::vector<size_t> summed;
      for (size_t k = 0; k < c.paramOutputShapes.size(); ++k)
        if (!normParamWrittenByRowStage(c, d.normProgram, k)) summed.push_back(k);
      if (summed.empty()) {
        result.stages.push_back(KernelStage{-1, -1, rows, 1, {}});
        return result;
      }
      result.staged = true;
      result.scratch.push_back(KernelScratch{
          std::max<LongType>(1, rows * static_cast<LongType>(d.normProgram.passes.size())), c.accumulatorType});
      result.stages.push_back(KernelStage{0, -1, rows, 1, {0}});
      for (const size_t k : summed)
        result.stages.push_back(KernelStage{1 + static_cast<int>(k), -1,
            kernel_templates::elementsOf(c.paramOutputShapes[k]), 1, {0}});
      return result;
    }
    case RowProgramKind::MATMUL: {
      const LongType rows = outputElements(d);
      auto stages = contractionStagesOf({rows});
      bool hasShapeTable = false;
      for (size_t state = 0; state < d.runtimeState.size(); ++state) {
        if (runtimeStateContent(d, state) == RuntimeStateContent::SHAPE_TABLE) {
          hasShapeTable = true;
          break;
        }
      }
      if (hasShapeTable && traits.stageRowsFromShapeTable && !traits.wholeSpace &&
          d.slot.outputs.size() == 1 && rows > 0 && !stages.stages.empty()) {
        const int spaceArgument = static_cast<int>(d.slot.inputs.size() + d.runtimeState.size());
        for (size_t axis = 0; axis < d.slot.outputs[0].shape.size(); ++axis) {
          stages.stages.front().rowExtents.push_back(KernelStageExtent{spaceArgument, static_cast<int>(axis)});
        }
        return stages;
      }
      if (!d.matmulProgram.passes.empty() && !traits.wholeSpace) {
        ReduceOrder order;
        const auto why = dispatchFoldOrder(d, traits, stages.stages.front(), order);
        if (!why.empty()) return failedStages(why);
        // Side reductions and the contraction share this output's ordered
        // native BLOCK group, so this is a fold stage (lanes >= 1), never a
        // positions stage (lanes = 0). A DEVICE_BLOCK lane folds each row
        // across order.lanes cooperating invocations. A HOST_CHUNKS lane runs
        // each fold on ONE invocation (dispatchStageWidthRejection) and
        // replays the same native group inside it from dispatchFoldOrder's
        // ReduceOrder (the reference lane's fold, CPU-MLIR's
        // runStreamedPasses/contiguousChunkedPass), so its stage carries one
        // lane regardless of the group width.
        const int foldLanes = static_cast<int>(std::max<LongType>(1, order.lanes));
        stages.stages.front().lanes = traits.foldOrder == LaneFoldOrder::HOST_CHUNKS ? 1 : foldLanes;
      } else if (!traits.wholeSpace && traits.foldOrder == LaneFoldOrder::DEVICE_BLOCK &&
                 traits.cooperativeContractLanes > 1 && d.matmul.kind == MatmulProgramKind::TILED_DOT &&
                 d.matmulProgram.associationTree == 0 && d.matmulAddressing.supported() &&
                 d.compute == DataType::FLOAT32 && rows > 0 &&
                 rows <= LaneTableTraits::kCooperativeContractMaxRows &&
                 d.matmulAddressing.k >= static_cast<LongType>(traits.cooperativeContractLanes) * 4) {
        // Low-row GEMV / narrow projection on a non-tiling DEVICE_BLOCK lane
        // (e.g. Vulkan decode projections): spread K across a subgroup of
        // cooperating invocations instead of launching a handful of workgroups.
        stages.stages.front().lanes = traits.cooperativeContractLanes;
      }
      // A plain contraction's positions form its [batch * M, N] product: a lane whose programs present
      // tiles (LaneTileOffsets) computes each tile as one matrix-tile product (ADR 0162).
      if (!traits.wholeSpace && !stages.stages.empty() && stages.stages.front().lanes == 0)
        stages.stages.front().tiledSpace = matmulTiledSpace(d);
      return stages;
    }
    case RowProgramKind::CAST: {
      // Every pair in one positions stage over the largest pair: a smaller
      // pair clamps its row into its own elements (RowDispatchTemplates.h's
      // CAST emission), so all destinations share one dispatch.
      LongType rows = 0;
      for (const SlotOperand& output : d.slot.outputs) rows = std::max(rows, output.elements());
      KernelStage stage{-1, -1, rows, 0, {}};
      if (d.slot.outputs.size() == 1 && rows > 0 && traits.stageRowsFromShapeTable) {
        bool hasShapeTable = false;
        for (size_t state = 0; state < d.runtimeState.size(); ++state) {
          if (runtimeStateContent(d, state) == RuntimeStateContent::SHAPE_TABLE) {
            hasShapeTable = true;
            break;
          }
        }
        if (hasShapeTable) {
          const int spaceArgument = static_cast<int>(d.slot.inputs.size() + d.runtimeState.size());
          for (size_t axis = 0; axis < d.slot.outputs[0].shape.size(); ++axis) {
            stage.rowExtents.push_back(KernelStageExtent{spaceArgument, static_cast<int>(axis)});
          }
        }
      }
      result.stages.push_back(std::move(stage));
      return result;
    }
    case RowProgramKind::FILL:
    case RowProgramKind::SCALAR_FILL: {
      const LongType rows = outputElements(d);
      KernelStage stage{-1, -1, rows, 0, {}};
      if (d.slot.outputs.size() == 1 && rows > 0 && traits.stageRowsFromShapeTable) {
        bool hasShapeTable = false;
        for (size_t state = 0; state < d.runtimeState.size(); ++state) {
          if (runtimeStateContent(d, state) == RuntimeStateContent::SHAPE_TABLE) {
            hasShapeTable = true;
            break;
          }
        }
        if (hasShapeTable) {
          const int spaceArgument = static_cast<int>(d.slot.inputs.size() + d.runtimeState.size());
          for (size_t axis = 0; axis < d.slot.outputs[0].shape.size(); ++axis) {
            stage.rowExtents.push_back(KernelStageExtent{spaceArgument, static_cast<int>(axis)});
          }
        }
      }
      result.stages.push_back(std::move(stage));
      return result;
    }
    default:
      return failedStages(row_dispatch::missingCentralProgramReason(d.kind));
  }
}

namespace {
// ADR-0194 section 5 "Stage row counts": a stage that counts its rows from SHAPE_TABLE extents runs only on a lane
// that reads them (LaneTableTraits::stageRowsFromShapeTable), names only records the dispatch's table holds (a slot
// input or output, never a runtime-state input), and counts exactly its live rows: the host keeps sizing the launch
// from stage.rows, and the kernel bounds its rows by the table's product.
std::string stageRowExtentsRejection(const RowDispatch& d, const KernelStages& stages, const LaneTableTraits& traits) {
  bool holdsTable = false;
  bool narrowTable = false;
  for (size_t state = 0; state < d.runtimeState.size(); ++state)
    if (runtimeStateContent(d, state) == RuntimeStateContent::SHAPE_TABLE) {
      holdsTable = true;
      narrowTable = d.runtimeState[state].type == runtimeShapeTableType(IndexWidthClass::NARROW);
    }
  const size_t slotInputs = d.slot.inputs.size();
  const size_t kernelInputs = slotInputs + d.runtimeState.size() + (d.kernelStatusCode != 0 ? 1u : 0u);
  for (size_t s = 0; s < stages.stages.size(); ++s) {
    const KernelStage& stage = stages.stages[s];
    if (stage.rowExtents.empty()) continue;
    const std::string which = row_dispatch::memberName(d) + ": stage " + std::to_string(s);
    if (!traits.stageRowsFromShapeTable)
      return which + " counts its rows from SHAPE_TABLE extents, which this lane does not read "
                     "(LaneTableTraits::stageRowsFromShapeTable, ADR-0194)";
    if (!holdsTable) return which + " counts its rows from SHAPE_TABLE extents, but the dispatch carries no SHAPE_TABLE";
    LongType product = 1;
    for (const KernelStageExtent& extent : stage.rowExtents) {
      const SlotOperand* operand = nullptr;
      if (extent.argument >= 0 && static_cast<size_t>(extent.argument) < slotInputs)
        operand = &d.slot.inputs[static_cast<size_t>(extent.argument)];
      else if (extent.argument >= 0 && static_cast<size_t>(extent.argument) >= kernelInputs &&
               static_cast<size_t>(extent.argument) - kernelInputs < d.slot.outputs.size())
        operand = &d.slot.outputs[static_cast<size_t>(extent.argument) - kernelInputs];
      if (operand == nullptr)
        return which + " counts its rows from kernel argument " + std::to_string(extent.argument) +
               ", which the SHAPE_TABLE holds no record of";
      if (extent.axis < 0 || static_cast<size_t>(extent.axis) >= operand->shape.size())
        return which + " counts its rows from axis " + std::to_string(extent.axis) + " of kernel argument " +
               std::to_string(extent.argument) + ", which has rank " + std::to_string(operand->shape.size());
      const LongType extentValue = operand->shape[static_cast<size_t>(extent.axis)];
      if (extentValue < 0 || (extentValue > 0 && product > std::numeric_limits<LongType>::max() / extentValue))
        return which + " counts its rows from extents whose product overflows INT64";
      product *= extentValue;
    }
    // ADR-0194 section 4: the table's width class must cover the stage's row product, a count the program forms from
    // its extents. A family that fills rowExtents passes that product to appendRuntimeShapeTable as a derived count
    // when it describes the dispatch (a MAP that reads its extents passes elementsOf(map.space), describeRuntimeState).
    // A NARROW table whose stage product leaves the narrow range was therefore classified without it. That is an
    // internal invariant violation, never a decline of a legal call.
    if (narrowTable && indexValueNeeds64Bit(product))
      THROW_EXCEPTION((which + " counts " + std::to_string(product) +
                       " rows, which the NARROW runtime shape table's width class does not cover (ADR-0194 §4)")
                          .c_str());
    if (product != stage.rows)
      return which + " counts " + std::to_string(product) + " rows from its SHAPE_TABLE extents but runs " +
             std::to_string(stage.rows);
  }
  return "";
}
}  // namespace

KernelStages dispatchStages(const RowDispatch& d, const LaneTableTraits& traits) {
  KernelStages stages = programStages(d, traits);
  if (!stages.rejection.empty()) return stages;
  const std::string rowExtents = stageRowExtentsRejection(d, stages, traits);
  if (!rowExtents.empty()) return failedStages(rowExtents);
  return stages;
}

LaneTypes dispatchLaneTypes(const RowDispatch& d, const KernelStage& stage) {
  // A backward pair's or an operand list's stage binds its part's types: the
  // matmul row, the part's accumulator and storage, and the part's alpha. A
  // part -1 stage is an operand list's whole mapped CONTRACT_LIST/1 call
  // (mappedProgramStages), which binds the list's own types below. A staged
  // program's combine stage (part = matmulParts.size() + its ordinal, the
  // numbering dispatchStages emits and matmulCombineOf reads) folds scratch
  // held in the program's own compute type, so it also binds the program's
  // own types below.
  if (stagesAsMatmul(d.kind) && !d.matmulParts.empty() &&
      !(stage.part < 0 && d.matmul.arguments.operandLists)) {
    const size_t parts = d.matmulParts.size();
    const bool combine = stage.part >= 0 && static_cast<size_t>(stage.part) >= parts &&
                         static_cast<size_t>(stage.part) - parts < d.matmulCombines.size();
    if (!combine) {
      if (stage.part < 0 || static_cast<size_t>(stage.part) >= parts)
        THROW_EXCEPTION("dispatchLaneTypes: a backward-pair stage names no part");
      // stage.part numbers the part within THIS program; inside the part it
      // means nothing (a REDUCE part would read reduceOutputs.at(stage.part)).
      // A staged part runs as its flattened stage(s) (appendPartStages): one
      // stage, or a plain CONVOLUTION part's CONTRACT and epilogue, whose lane
      // types are the part's whole program's either way: part -1.
      const RowDispatch& part = d.matmulParts[static_cast<size_t>(stage.part)];
      KernelStage partStage = stage;
      partStage.part = -1;
      if (stage.composedStage >= 0) {
        if (part.kind == RowProgramKind::WINDOW) {
          const KernelStages own = part.window.stages();
          if (own.ok() && static_cast<size_t>(stage.composedStage) < own.stages.size())
            partStage.part = own.stages[static_cast<size_t>(stage.composedStage)].part;
        } else if (part.kind == RowProgramKind::ORDER) {
          const KernelStages own = familyStages(FamilyTag<RowProgramKind::ORDER>{}, part, LaneTableTraits{});
          if (own.ok() && static_cast<size_t>(stage.composedStage) < own.stages.size())
            partStage.part = own.stages[static_cast<size_t>(stage.composedStage)].part;
        } else if (part.kind == RowProgramKind::LOSS_REDUCTION) {
          const KernelStages own = familyStages(FamilyTag<RowProgramKind::LOSS_REDUCTION>{}, part, LaneTableTraits{});
          if (own.ok() && static_cast<size_t>(stage.composedStage) < own.stages.size())
            partStage.part = own.stages[static_cast<size_t>(stage.composedStage)].part;
        } else if (part.kind == RowProgramKind::MAP) {
          const KernelStages own = kernelExprMapStagesOf(part.map);
          if (own.ok() && static_cast<size_t>(stage.composedStage) < own.stages.size())
            partStage.part = own.stages[static_cast<size_t>(stage.composedStage)].part;
        } else if (part.kind == RowProgramKind::REDUCE) {
          const KernelStages own = reduceStagesOf(part.reduceOutputs);
          if (own.ok() && static_cast<size_t>(stage.composedStage) < own.stages.size())
            partStage.part = own.stages[static_cast<size_t>(stage.composedStage)].part;
        } else if (part.kind == RowProgramKind::SCAN) {
          const KernelStages own = familyStages(FamilyTag<RowProgramKind::SCAN>{}, part, LaneTableTraits{});
          if (own.ok() && static_cast<size_t>(stage.composedStage) < own.stages.size())
            partStage.part = own.stages[static_cast<size_t>(stage.composedStage)].part;
        } else if (part.kind == RowProgramKind::KV_SCATTER_DYNAMIC) {
          const KernelStages own = familyStages(FamilyTag<RowProgramKind::KV_SCATTER_DYNAMIC>{}, part, LaneTableTraits{});
          if (own.ok() && static_cast<size_t>(stage.composedStage) < own.stages.size())
            partStage.part = own.stages[static_cast<size_t>(stage.composedStage)].part;
        } else if (part.kind == RowProgramKind::COMPACTION) {
          const KernelStages own = familyStages(FamilyTag<RowProgramKind::COMPACTION>{}, part, LaneTableTraits{});
          if (own.ok() && static_cast<size_t>(stage.composedStage) < own.stages.size())
            partStage.part = own.stages[static_cast<size_t>(stage.composedStage)].part;
        } else if (part.kind == RowProgramKind::ATTENTION) {
          if (attentionForwardRunsStagedProgram(part.attention)) {
            const KernelStages own = dispatchAttentionFwdStages(part, LaneTableTraits{}).schedule;
            if (own.ok() && static_cast<size_t>(stage.composedStage) < own.stages.size())
              partStage.part = own.stages[static_cast<size_t>(stage.composedStage)].part;
          }
        }
      }
      return dispatchLaneTypes(part, partStage);
    }
  }
  LaneTypes types;
  types.row = d.programSpec != nullptr ? d.programSpec : d.row;
  types.compute = d.compute;
  types.storage = d.storage;
  types.storageOnly = d.storageOnly();
  types.scalars = d.scalars;
  types.integralScalars = d.integralScalars;
  types.device = d.slot.device;
  for (const auto& input : d.slot.inputs) types.inputQuantFormats.push_back(input.quantFormat);
  for (const auto& state : d.runtimeState) types.inputQuantFormats.push_back(state.quantFormat);
  // A CAST dispatch binds pair 0's types (describeCast); a converting pair 0 names its source.
  if (d.kind == RowProgramKind::CAST && !d.castPairs.empty() && d.castPairs[0].program.step == CastStep::NARROW)
    types.conversionSource = d.castPairs[0].program.from;
  if (hasPositionProgram(d.kind)) {
    const auto p = positionProgramOf(d, static_cast<size_t>(stage.part < 0 ? 0 : stage.part));
    types.row = nullptr;
    types.storage = d.slot.outputs.at(static_cast<size_t>(stage.part < 0 ? 0 : stage.part)).type;
    // A body-less position program (LAYOUT's permute/reshape/concat/pad, EYE,
    // SHAPE_METADATA) has no row-level value compute of its own: every real
    // index/value step (admitPosition/emitPosition, RowDispatchTemplates.h)
    // freshly rebinds its own (compute, storage) pair -- via positionTypes,
    // using positionIndexType's lane-aware overload -- before doing any real
    // work, and nothing downstream of THIS binding ever reads it again; it is
    // purely the lane's resting state once that admission/emission already
    // finished. Binding that rest state to the index arithmetic type (as
    // before) forced a lane whose KernelExpr/window body can only ever hold
    // its own declared value compute types (oneDNN Graph: FLOAT32, or
    // BFLOAT16/HALF at ISA parity) to decline the whole row merely to rest,
    // even though its real, lane-aware admission had already succeeded.
    // A body-ful position program (LINSPACE/ARITHMETIC_SEQUENCE/DTYPE_LIMIT)
    // does compute its value in p.compute, so that case is unchanged. The
    // body-less rest state does no arithmetic, so it binds storage-only: the
    // central narrow-compute rule (bindLaneTypes) governs arithmetic, never a
    // HALF/BFLOAT16 movement's rest.
    types.compute = p.body.empty() ? types.storage : p.compute;
    types.storageOnly = p.body.empty();
    types.scalars.clear();
  } else if (isColumnConvolution(d)) {
    const auto p = dispatchColumnProgram(d);
    types.row = nullptr;
    types.compute = p.accumulator;
    types.storage = p.storage;
    types.scalars.clear();
  } else if (d.kind == RowProgramKind::REDUCE) {
    const ReduceContract& c = d.reduceOutputs.at(static_cast<size_t>(stage.part < 0 ? 0 : stage.part));
    // The contract's ambient compute, the type describeReduce binds the dispatch to -- not its
    // accumulatorType: a predicate fold over a non-BOOL input carries BOOL, and a stage bound to
    // that carrier widens each element to its truth before the predicate reads it (IsNegative(x)
    // becomes (x != 0) < 0, IsPositive(-1) becomes true).
    const DataType reduceCompute = reduceAmbientCompute(c);
    // Match describeReduceFamily: under native FP8 WIDEN_COMPUTE legalization
    // (DeclarableOp.cpp Fp8LegalizationGuard), intermediate STORAGE_ROUND nodes
    // execute in FLOAT32 storage while the final NARROW still writes c.outputType.
    const bool fp8Widen = isFp8StorageType(c.outputType) && slotFp8CallMode(d.slot) == kFp8ModeWidenCompute;
    types.compute = reduceCompute;
    types.storage = fp8Widen ? reduceCompute : c.outputType;
    types.scalars = c.scalars;
  } else if (d.kind == RowProgramKind::NORM && stage.part > 0 && !d.normProgram.windowed &&
             !d.normProgram.hasRowFolds() && !d.normProgram.positionInput) {
    // A windowed normalization's stage 1 (RowDispatchStages' normStagesOf) is its
    // output's stage, not a parameter gradient's: it keeps the dispatch's storage. A
    // row-statistics normalization's stage 1 stores its scalar, the output.
    types.storage = d.norm.paramOutputTypes.at(static_cast<size_t>(stage.part - 1));
  } else if (d.kind == RowProgramKind::MAP && stage.part >= 0) {
    types.storage = d.map.outputs.at(static_cast<size_t>(stage.part)).storage;
  } else if (isFamilyKind(d.kind)) {
    visitFamilyKind(d.kind, [&](auto tag) { familyLaneTypes(tag, d, stage, types); }, []() {});
  }
  return types;
}

LaneTypes castPairTypes(const RowDispatch& d, size_t pair) {
  if (d.kind != RowProgramKind::CAST || pair >= d.castPairs.size() || pair >= d.slot.outputs.size())
    THROW_EXCEPTION("castPairTypes: the dispatch has no such CAST pair");
  KernelStage whole;
  LaneTypes types = dispatchLaneTypes(d, whole);
  types.storage = d.slot.outputs[pair].type;
  types.compute = castBoundCompute(types.storage);
  // A pair forwarding its input at the input's own storage moves elements
  // unchanged (RowDispatch::storageOnly): the central device check asks only
  // whether the lane holds the storage, never whether it computes in it. The
  // bound compute is unchanged, so a lane's own type binding sees what it did.
  types.storageOnly = d.castPairs[pair].program.step == CastStep::IDENTITY;
  // The pair's own conversion source (LaneTypes::conversionSource), not pair 0's.
  types.conversionSource =
      d.castPairs[pair].program.step == CastStep::NARROW ? d.castPairs[pair].program.from : DataType::UNKNOWN;
  return types;
}

DispatchKernel dispatchKernelOf(const RowDispatch& d) {
  DispatchKernel kernel;
  kernel.name = row_dispatch::memberName(d);
  kernel.inputs = d.slot.inputs;
  kernel.inputs.insert(kernel.inputs.end(), d.runtimeState.begin(), d.runtimeState.end());
  for (size_t state = 0; state < d.runtimeState.size(); ++state)
    kernel.runtimeStateSources.push_back(DispatchKernel::RuntimeStateSource{0, static_cast<int>(state)});
  // The kernel status record, after the runtime state (DispatchKernel::statusRecordInput).
  if (d.kernelStatusCode != 0) {
    kernel.statusRecordInput = static_cast<int>(kernel.inputs.size());
    kernel.inputs.push_back(d.kernelStatus);
  }
  kernel.outputs = d.slot.outputs;
  // ADR-0194: where the SHAPE_TABLE is, and the records it holds.
  for (size_t state = 0; state < d.runtimeState.size(); ++state) {
    if (runtimeStateContent(d, state) != RuntimeStateContent::SHAPE_TABLE) continue;
    kernel.shapeTableInput = static_cast<int>(d.slot.inputs.size() + state);
    kernel.shapeTableLayout = RuntimeShapeTableLayout::of(d.slot, shapeTableArgumentCount(d));
    // One member owns every argument word (DispatchKernel::memberArguments).
    kernel.memberArguments = {
        DispatchKernel::MemberArgumentWords{0, d.shapeTableIArgs.size(), shapeTableArgumentCount(d)}};
  }
  return kernel;
}

namespace {

// The DeviceCapability ordinal whose absence is why `device` holds no `type` as storage, -1 when no
// capability names it. A DOUBLE, a 64-bit integer or a HALF that a device's storage list withholds is
// one whose arithmetic the device also lacks (the lists are derived from the same facts), and the
// verdict carries that capability: FP64, INT64 or FP16.
int storageCapabilityMissing(const DeviceProfile& device, DataType type) {
  const auto missing = [&](DeviceCapability capability) {
    return device.has(capability) ? -1 : static_cast<int>(capability);
  };
  switch (type) {
    case DataType::DOUBLE: return missing(DeviceCapability::FP64);
    case DataType::INT64:
    case DataType::UINT64: return missing(DeviceCapability::INT64);
    case DataType::HALF: return missing(DeviceCapability::FP16);
    default: return -1;
  }
}

// Whether `d` reads its real input `input` AS quantized storage, so the device must read the format: any unstaged
// dispatch (its own contraction; every other unstaged kind is refused a quantized input before it plans,
// quantizedInputAdmitted), or a staged program's plain-GEMM part that reads it (stagedPartReadsInput) -- the consumers
// quantizedInputAdmitted asks, so the two gates never disagree. A staged program's other parts read the container: a
// block-decode row-call part (the ggml rows' ggml_dequantize) decodes the bytes in its own program, which needs the
// device to hold the container type only (storageHeldRejection).
bool readsAsQuantizedStorage(const RowDispatch& d, size_t input) {
  if (!stagesAsMatmul(d.kind) || d.matmulParts.empty()) return true;
  for (const RowDispatch& part : d.matmulParts)
    if (part.kind == RowProgramKind::MATMUL && part.matmulParts.empty() && row_dispatch::stagedPartReadsInput(part, input))
      return true;
  return false;
}

// Why `device` cannot hold an operand's storage or read its quantized format:
// the half of the device check every route shares, whoever computes the member.
// `mapped`: the member is handed whole to one resolved vendor call, which reads every
// operand as it is stored, so every quantized operand's format is asked. The translated
// route asks it of a real input only where a consumer reads it as quantized storage
// (readsAsQuantizedStorage).
bool stagedPartExplicitlyReadsInput(const RowDispatch& part, size_t input) {
  if (!part.matmulParts.empty() || !part.matmulCombines.empty()) {
    for (const RowDispatch& nested : part.matmulParts)
      if (stagedPartExplicitlyReadsInput(nested, input)) return true;
    for (const MatmulScratchCombine& combine : part.matmulCombines)
      if (combine.leftIsRealInput && combine.left == static_cast<int>(input)) return true;
    return false;
  }
  if (!part.partInputRoles.empty() || part.kind == RowProgramKind::MATMUL || !part.reduceOutputs.empty())
    return row_dispatch::stagedPartReadsInput(part, input);
  return true;
}

bool dispatchInputIsUnreadMetadataDonor(const RowDispatch& d, size_t input) {
  if (input >= d.slot.inputs.size()) return false;
  switch (d.kind) {
    case RowProgramKind::SHAPE_METADATA:
    case RowProgramKind::FILL:
    case RowProgramKind::BROADCAST_SHAPE:
    case RowProgramKind::REDUCTION_SHAPE:
    case RowProgramKind::DTYPE_LIMIT:
    case RowProgramKind::EYE:
      return true;
    case RowProgramKind::SCALAR_FILL:
      return static_cast<int>(input) != d.scalarFill.tensorValueInput;
    case RowProgramKind::LAYOUT: {
      if (!d.layout.supported()) return false;
      const int src = static_cast<int>(input);
      return std::find(d.layout.dataSrcs.begin(), d.layout.dataSrcs.end(), src) == d.layout.dataSrcs.end();
    }
    default:
      return false;
  }
}

bool stagedOuterSkipsUnreadControlInput(const RowDispatch& d, size_t input) {
  if (dispatchInputIsUnreadMetadataDonor(d, input)) return true;
  if (!stagesAsMatmul(d.kind) || (d.matmulParts.empty() && d.matmulCombines.empty())) return false;
  if (input >= d.slot.inputs.size() || !d.slot.inputs[input].valuesKnown) return false;
  for (const RowDispatch& part : d.matmulParts)
    if (stagedPartExplicitlyReadsInput(part, input)) return false;
  for (const MatmulScratchCombine& combine : d.matmulCombines)
    if (combine.leftIsRealInput && combine.left == static_cast<int>(input)) return false;
  return true;
}

RouteVerdict operandDeviceRejection(const RowDispatch& d, const DeviceProfile& device, bool mapped,
                                    bool stagedPart = false) {
  const auto operands = [&](const std::vector<SlotOperand>& values, bool realInputs) -> RouteVerdict {
    for (size_t i = 0; i < values.size(); ++i) {
      const SlotOperand& value = values[i];
      // rebaseStagedGemmPart / rebaseStagedReducePart (RowDispatchSelect.cpp) copy parent slot.inputs or sparsely
      // resize a staged part's slot.inputs, leaving unreferenced padding or parent control slots (e.g. norm's INT64
      // axes input) that the part explicitly does not read. Skip any input a staged part explicitly does not read;
      // every operand the part actually reads (and every real parent input on the outer call unless skipped below)
      // is still held to storageHeldRejection.
      if (realInputs && stagedPart && !stagedPartExplicitlyReadsInput(d, i))
        continue;
      // Description-time-only constant control inputs of a staged RowGraph (e.g. norm's INT64 axes input) are consumed
      // on the host when building the lowered parts and are never read by any device stage.
      if (realInputs && !mapped && !stagedPart && stagedOuterSkipsUnreadControlInput(d, i)) continue;
      const RouteVerdict held = storageHeldRejection(device, value.type);
      if (!held.empty()) return held;
      if (realInputs && !mapped &&
          ((stagedPart && !row_dispatch::stagedPartReadsInput(d, i)) || !readsAsQuantizedStorage(d, i)))
        continue;
      if (!device.readsQuantFormat(value.quantFormat))
        return "device " + device.deviceId + " does not read storage " + quantFormatName(value.quantFormat);
    }
    return RouteVerdict();
  };
  RouteVerdict why = operands(d.slot.inputs, true);
  if (why.empty()) why = operands(d.slot.outputs, false);
  if (why.empty()) why = operands(d.runtimeState, false);
  return why;
}

}  // namespace

std::string storageNotHeldText(const DeviceProfile& device, DataType type) {
  return "device " + device.deviceId + " does not hold storage " + DataTypeUtils::asString(type);
}

RouteVerdict storageHeldRejection(const DeviceProfile& device, DataType type) {
  if (type != DataType::UNKNOWN && device.holdsStorage(type)) return RouteVerdict();
  RouteVerdict verdict = RouteVerdict::decline(RouteCause::DEVICE_LIMIT, storageNotHeldText(device, type));
  const int capability = storageCapabilityMissing(device, type);
  if (capability >= 0) verdict.withCapability(capability);
  return verdict;
}

RouteVerdict unheldOperandSupply(const RowDispatch& d, const DeviceProfile& device, const char* laneName) {
  auto check = [&](const std::vector<SlotOperand>& values, bool realInputs) -> RouteVerdict {
    for (size_t i = 0; i < values.size(); ++i) {
      if (realInputs && dispatchInputIsUnreadMetadataDonor(d, i)) continue;
      const SlotOperand& value = values[i];
      if (value.type == DataType::UNKNOWN || device.holdsStorage(value.type)) continue;
      return RouteVerdict::supply(RouteCause::SUPPLY_PRECISION,
                                  std::string(laneName) + " supplies storage " + DataTypeUtils::asString(value.type) +
                                      " from the native kernel: " + storageNotHeldText(device, value.type) +
                                      ", and host memory holds it");
    }
    return RouteVerdict();
  };
  RouteVerdict why = check(d.slot.inputs, true);
  if (why.empty()) why = check(d.slot.outputs, false);
  if (why.empty()) why = check(d.runtimeState, false);
  return why;
}

RouteVerdict mappedCallDeviceRejection(const RowDispatch& d, const DeviceProfile& device) {
  const RouteVerdict why = operandDeviceRejection(d, device, /*mapped=*/true);
  if (!why.empty()) return why;
  const LaneTypes types = dispatchLaneTypes(d, mappedProgramStages(d).stages.front());
  if (types.storageOnly) return "";
  if (types.compute == DataType::UNKNOWN || !device.computesIn(types.compute))
    return "device " + device.deviceId + " does not compute in " + DataTypeUtils::asString(types.compute);
  return "";
}

namespace {

RouteVerdict dispatchDeviceRejectionImpl(const RowDispatch& d, const DeviceProfile& device, bool stagedPart) {
  const RouteVerdict why = operandDeviceRejection(d, device, /*mapped=*/false, stagedPart);
  if (!why.empty()) return why;
  if (d.storageOnly()) return "";
  std::vector<DataType> computes;
  if (hasPositionProgram(d.kind)) {
    for (size_t output = 0; output < d.slot.outputs.size(); ++output) {
      const auto p = positionProgramOf(d, output);
      if (!p.supported()) return p.reason;
      computes.push_back(row_dispatch::positionIndexType(p, d));
      if (!p.body.empty()) computes.push_back(p.compute);
    }
  } else if (isSeparableConvolutionWithPointwise(d)) {
    // Recurse into each part's own device rejection (its own plain forward or
    // gradient-view schedule, unchanged) rather than flattening to a single
    // `d.compute`, which a CONVOLUTION-kind row never carries a meaningful
    // value for in the first place (dispatchDeviceRejection's own
    // isMacOnlyConvolution/plain-CONVOLUTION branches already read each
    // part's own schedule.accumulator/epilogue instead of d.compute, for the
    // same reason).
    const SeparableConvolutionParts separable = dispatchSeparableConvolutionParts(d);
    if (!separable.ok()) return separable.rejection;
    for (const RowDispatch& part : separable.parts) {
      const RouteVerdict partWhy = dispatchDeviceRejectionImpl(part, device, /*stagedPart=*/true);
      if (!partWhy.empty()) return partWhy;
    }
    return "";
  } else if (isColumnConvolution(d)) {
    const auto p = dispatchColumnProgram(d);
    if (!p.ok()) return p.rejection;
    computes = {DataType::INT64, p.accumulator};
  } else if (isMacOnlyConvolution(d)) {
    computes.push_back(DataType::INT64);
    for (int output : dispatchConvolutionOutputs(d)) {
      const ConvolutionSchedule schedule = dispatchConvolutionSchedule(d, output);
      if (!schedule.ok()) return schedule.rejection;
      computes.push_back(schedule.accumulator);
      computes.push_back(schedule.epilogue);
    }
  } else if (d.kind == RowProgramKind::CONVOLUTION && dispatchConvolutionSchedule(d).ok()) {
    const ConvolutionSchedule schedule = dispatchConvolutionSchedule(d);
    computes = {DataType::INT64, schedule.accumulator, schedule.epilogue};
  } else if (d.kind == RowProgramKind::SCAN) {
    computes.push_back(dispatchScanGeometry(d).accumulator);
  } else if (stagesAsMatmul(d.kind) && !d.matmulParts.empty()) {
    // Mixed floating inputs are legal per part (matmul.cpp) and a ROW_GRAPH's
    // parts carry their own program kinds (CAST, FILL, nested ROW_GRAPH,
    // storage-only copies), so check each part through its own rule.
    for (const RowDispatch& part : d.matmulParts) {
      const RouteVerdict partWhy = dispatchDeviceRejectionImpl(part, device, /*stagedPart=*/true);
      if (!partWhy.empty()) return partWhy;
    }
    return "";
  } else if (d.kind == RowProgramKind::CAST) {
    // Every pair holds its output in its own type (castPairTypes).
    for (size_t pair = 0; pair < d.castPairs.size(); ++pair) computes.push_back(castPairTypes(d, pair).compute);
  } else computes.push_back(d.compute);
  for (DataType compute : computes)
    if (compute == DataType::UNKNOWN || !device.computesIn(compute))
      return "device " + device.deviceId + " does not compute in " + DataTypeUtils::asString(compute);
  return "";
}

}  // namespace

RouteVerdict dispatchDeviceRejection(const RowDispatch& d, const DeviceProfile& device) {
  return dispatchDeviceRejectionImpl(d, device, /*stagedPart=*/false);
}

std::string dispatchWorkingSetRejection(const std::vector<SlotOperand>& outputs, const DeviceProfile& device) {
  if (device.fusedWorkingSetBytes <= 0) return "";
  uint64_t bytes = 0;
  const uint64_t limit = static_cast<uint64_t>(device.fusedWorkingSetBytes);
  for (const SlotOperand& output : outputs) {
    uint64_t elements = 1;
    for (LongType dim : output.shape) {
      if (dim < 0) return "working-set shape has a negative extent";
      if (dim != 0 && elements > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(dim))
        return "working-set element count overflows";
      elements *= static_cast<uint64_t>(dim);
    }
    const uint64_t width = DataTypeUtils::sizeOfElement(output.type);
    if (width == 0 || (elements != 0 && width > (std::numeric_limits<uint64_t>::max() - bytes) / elements))
      return "working-set byte count overflows or has an unknown storage width";
    bytes += elements * width;
  }
  if (bytes > limit)
    return "the estimated working set of " + std::to_string(bytes / 1024) + "KB exceeds the " +
           std::to_string(limit / 1024) + "KB " + device.deviceId + " capacity";
  return "";
}

std::string dispatchStageWidthRejection(const KernelStages& stages, const LaneTableTraits& traits) {
  for (const KernelStage& stage : stages.stages) {
    if (stage.rows < 0 || stage.lanes < 0) return "the stage has negative work";
    if (traits.foldOrder == LaneFoldOrder::HOST_CHUNKS && stage.lanes > 1)
      return "a HOST_CHUNKS lane runs each fold on one invocation";
    for (int scratch : stage.scratch)
      if (scratch < 0 || static_cast<size_t>(scratch) >= stages.scratch.size()) return "the stage names no scratch";
  }
  return "";
}

std::string dispatchProfitabilityRejection(const std::vector<RowDispatch>& members, const LaneTableTraits& traits,
                                           bool capabilityOnly, bool laneComputesMember) {
  if (members.empty()) return "the range has no member";
  if (!laneComputesMember && !capabilityOnly)
    return "the lane computes no member of the range: every member is a native region";
  if (traits.foldOrder == LaneFoldOrder::HOST_CHUNKS && !traits.loneRangesProfitable && members.size() < 2 &&
      !capabilityOnly && members.front().kind != RowProgramKind::RANDOM_GENERATION)
    return "ADR-0142: a host lane needs at least two members unless explicitly selected";
  return "";
}

ContractOrder contractOrderFor(LongType k, bool expand, const LaneTableTraits& traits,
                               const std::vector<ContractSignature>& requested) {
  ContractOrder order;
  order.expand = expand;
  if (expand) return order;
  const LongType bound = std::min<LongType>(k, LaneTableTraits::kMaxContractTile);
  while (order.tile <= bound / 2) order.tile *= 2;
  if (order.tile > 1 && traits.contractTile > 0 && traits.contractTile < order.tile) order.tile = traits.contractTile;
  if (order.tile < traits.minContractTile) order.tile = traits.minContractTile;
  if (traits.minContractTileBytes > 0) {
    LongType narrowest = 0;
    for (const ContractSignature& signature : requested)
      for (DataType operand : {signature.left, signature.right}) {
        const LongType bytes = static_cast<LongType>(DataTypeUtils::sizeOf(operand));
        if (bytes > 0 && (narrowest == 0 || bytes < narrowest)) narrowest = bytes;
      }
    while (narrowest > 0 && order.tile * narrowest < traits.minContractTileBytes) order.tile *= 2;
  }
  return order;
}

namespace {
std::vector<ContractSignature> dispatchContractSignatures(const RowDispatch& d) {
  std::vector<ContractSignature> signatures;
  if (d.kind == RowProgramKind::MATMUL)
    for (size_t right = 0; right < d.matmulAddressing.rightInputs.size(); ++right)
      signatures.push_back(dispatchContractSignature(d, right));
  return signatures;
}
}  // namespace

ContractOrder dispatchContractOrder(const RowDispatch& d, bool expand) {
  std::vector<ContractSignature> signatures = dispatchContractSignatures(d);
  ContractOrder order = contractOrderFor(d.matmulAddressing.k, expand, LaneTableTraits{}, signatures);
  order.signatures = std::move(signatures);
  return order;
}

ContractOrder dispatchContractOrder(const RowDispatch& d, bool expand, const LaneTableTraits& traits) {
  // The streamed tile never has to revisit dispatchContractOrder's rule: the
  // lane's declared tile is a cap (and a shape its primitive folds exactly),
  // and the central default below it is the same power-of-two <= min(K, 32)
  // rule, so the two agree wherever the lane says nothing. SERIAL_FMA keeps
  // tile 1 either way. contractOrderFor applies this same capping; passing
  // `traits` straight through (instead of dispatchContractOrder(d, expand)'s
  // default-constructed one) avoids resolving the tile twice.
  std::vector<ContractSignature> signatures = dispatchContractSignatures(d);
  ContractOrder order = contractOrderFor(d.matmulAddressing.k, expand, traits, signatures);
  order.signatures = std::move(signatures);
  return order;
}

int dispatchInputOf(const RowDispatch& d, int planSource) {
  return planSource >= 0 && static_cast<size_t>(planSource) < d.slot.inputs.size() ? planSource : -1;
}

int dispatchOutputOf(const RowDispatch& d, int planOutputSlot) {
  const int output = planOutputSlot - static_cast<int>(d.slot.inputs.size());
  return output >= 0 && static_cast<size_t>(output) < d.slot.outputs.size() ? output : -1;
}

}  // namespace kernelspec
}  // namespace sd
