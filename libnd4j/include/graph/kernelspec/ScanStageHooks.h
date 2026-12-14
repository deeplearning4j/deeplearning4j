/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_SCAN_STAGE_HOOKS_H
#define LIBND4J_KERNELSPEC_SCAN_STAGE_HOOKS_H
#include <graph/kernelspec/CarriedStageHooks.h>
#include <graph/kernelspec/ScanBlock.h>
#include <graph/kernelspec/ScanTemplates.h>

namespace sd { namespace kernelspec {
namespace scan_stage {
// AFFINE_FOLD: scan_stage::planOf's CUMPROD_BP and CUMPROD_BP_SCAN plans
// (below) -- the scanProgramOfAffine() (ScanContract.h/.cpp) recurrence
// S[last]=g'[last], S[k]=g'[k]+x[next]*S[next], folded in one serial pass
// (see planOf's own doc on why this phase never joins the tiled
// SEGMENTS/TOTALS/STORE association). The CUMPROD_BP plan multiplies its own
// b-component output by the P (the exclusive prefix product of x, a
// separate, ordinary SERIAL/MUL step) it schedules immediately before it;
// the CUMPROD_BP_SCAN plan stores the b-component alone (the raw S term),
// with no P stage and no multiply.
enum Phase { SERIAL, SEGMENTS, TOTALS, STORE, MULTIPLY, DIVIDE, AXIS_ZERO, AFFINE_FOLD };
inline ExprGraph belowGraph() {
  ExprGraph graph;
  graph.setRoot(graph.input(0) < graph.input(1));
  return graph;
}
// The CUMPROD_BP plan's final multiply of S by P (INPUT(0) * INPUT(1), P the
// exclusive prefix product carried in plan.scratch[0]). The two admitting
// sites (tensorized::admit, admitFamilyStage(SCAN)) and the two emitting
// sites (tensorized::emit, emitFamilyStage(SCAN)) all call this. The node
// order is the original inline expression's, kept verbatim: both input()
// calls are arguments of one binary() call, so their relative order is the
// compiler's argument evaluation order, exactly as before.
inline ExprGraph scaleByPrefixGraph() {
  ExprGraph scaleByPrefix;
  scaleByPrefix.setRoot(scaleByPrefix.binary(ExprOp::MUL, scaleByPrefix.input(0), scaleByPrefix.input(1)));
  return scaleByPrefix;
}
// An ADD/MUL combine that only some positions take: INPUT(2) nonzero where it does, INPUT(0) op INPUT(1)
// there (scanProgramOfMonoid's combine, the same expression), INPUT(3) unchanged elsewhere. The tiled
// Kogge-Stone association's every guarded combine (a Kogge-Stone round's `tid >= shift`, a segment's first
// item, the first tile's carry, the first segment's incoming carry) keeps the value as native does rather
// than combining it with the identity, which would turn a -0 into +0.
inline ExprGraph combineWhereGraph(ScanMonoid monoid) {
  ExprGraph graph;
  const Expr combined = graph.binary(monoid == ScanMonoid::MUL ? ExprOp::MUL : ExprOp::ADD, graph.input(0), graph.input(1));
  graph.setRoot(graph.ternary(ExprOp::SELECT, graph.binary(ExprOp::CMP_GT, graph.input(2), graph.c(0.0)),
                              combined, graph.input(3)));
  return graph;
}
struct Step {
  Phase phase;
  ScanMonoid monoid;
  int source, destination;  // -1 caller data; 0/1/2 storage intermediates; -1 destination is caller output
  bool exclusive, reverse;
  LongType shift = 0;
  int totalsIn = 4, totalsOut = 5;
};
struct Plan {
  KernelStages schedule;
  std::vector<Step> steps;
  DispatchScanGeometry geometry;
  ScanBlock block;
  LongType tiles = 0;
  std::vector<int> scratch = std::vector<int>(6, -1);
};
// Global scratch is the program's explicit inter-stage collective storage.
// Each TOTALS stage is one native Kogge-Stone barrier round, never a serial
// replacement of the device association. Tile carry is still accumulated in
// native increasing-tile order. This is a correctness schedule, not a claim
// about native prefix-scan shared-memory performance.
inline Plan planOf(const RowDispatch& d, const LaneTableTraits& traits) {
  Plan plan;
  plan.geometry = dispatchScanGeometry(d);
  const auto& g = plan.geometry;
  const auto& c = d.scan;
  const LongType limit = std::numeric_limits<LongType>::max() /
      std::max<size_t>(DataTypeUtils::sizeOfElement(g.accumulator),
                       std::max<size_t>(DataTypeUtils::sizeOfElement(c.heldType), DataTypeUtils::sizeOfElement(c.outputType)));
  if (g.count < 0 || g.rows < 0 || (g.count && g.rows > limit / g.count)) {
    plan.schedule.rejection = "scan geometry exceeds INT64";
    return plan;
  }
  const LongType elements = g.rows * g.count;
  // CUMPROD_BP carries P across its two steps through scratch[0];
  // CUMPROD_BP_SCAN runs the AFFINE_FOLD alone, so its (A, B) state lives
  // entirely in its own loop carry and it needs no cross-stage storage at
  // all -- not even the tile scratch below, which only the tiled
  // SEGMENTS/TOTALS/STORE stages of a monoid fold (or of CUMPROD_BP's P
  // scan) ever read.
  const bool derivative = c.expansion == ScanExpansion::CUMPROD_BP;
  const bool affineOnly = c.expansion == ScanExpansion::CUMPROD_BP_SCAN;
  const bool host = traits.foldOrder == LaneFoldOrder::HOST_CHUNKS;
  // A wholeSpace lane never has a device thread/block to tile the
  // Kogge-Stone association across either (RowDispatchTemplates.h's
  // foldCoordinates/LaneIndexBridge model, which the tiled SEGMENTS/TOTALS/
  // STORE phases below are built on, has no wholeSpace realization at all).
  // Folded in with `host` wherever it governs the single-stage-vs-tiled
  // choice: harmless for every other wholeSpace lane (ACL/NNAPI/OpenVino/
  // OneDnnGraph), which reject this family unconditionally regardless of
  // stage shape (admitFamilyStage's wholeSpace branch below), and required
  // for a tensorized wholeSpace lane (HasTensorizedCarriedRegion), whose own
  // admission/emission (scan_stage::tensorized, below) runs the single
  // SERIAL/AFFINE_FOLD stage as whole-tensor ops instead of a per-position
  // fold.
  const bool singleStage = host || traits.wholeSpace;
  if (derivative) {
    // Only P (the exclusive prefix product of x) is carried across stages;
    // scan_stage::AFFINE_FOLD computes and consumes its own (A, B) state
    // entirely in its loop's own carry, never through scratch.
    plan.scratch[0] = static_cast<int>(plan.schedule.scratch.size());
    plan.schedule.scratch.push_back(KernelScratch{elements, c.heldType});
  }
  if (!singleStage && !affineOnly && g.count > 0) {
    plan.block = resolveScanBlock(ScanAssociation::KOGGE_STONE_TILED, g.rows, g.count, DataTypeUtils::sizeOfElement(g.accumulator));
    plan.tiles = g.count / plan.block.tileSize + (g.count % plan.block.tileSize != 0);
    const LongType threads = plan.block.threads;
    if (g.rows > limit / plan.tiles / threads || g.rows > limit / plan.tiles / plan.block.tileSize) {
      plan.schedule.rejection = "scan padded tile geometry exceeds INT64";
      return plan;
    }
    // Map semantic roles without allocating unused derivative workspaces.
    plan.scratch[3] = static_cast<int>(plan.schedule.scratch.size());
    plan.schedule.scratch.push_back(KernelScratch{g.rows * plan.tiles * plan.block.tileSize, g.accumulator});
    plan.scratch[4] = static_cast<int>(plan.schedule.scratch.size());
    plan.schedule.scratch.push_back(KernelScratch{g.rows * plan.tiles * threads, g.accumulator});
    plan.scratch[5] = static_cast<int>(plan.schedule.scratch.size());
    plan.schedule.scratch.push_back(KernelScratch{g.rows * plan.tiles * threads, g.accumulator});
  }
  const auto add = [&](Step step, LongType rows) {
    const int part = static_cast<int>(plan.steps.size());
    std::vector<int> used;
    if (step.source >= 0) used.push_back(step.source);
    if (step.destination >= 0) used.push_back(step.destination);
    if (step.phase == SEGMENTS) { used.push_back(3); used.push_back(4); }
    if (step.phase == TOTALS) { used.push_back(step.totalsIn); used.push_back(step.totalsOut); }
    if (step.phase == STORE) { used.push_back(3); used.push_back(step.totalsIn); }
    if (step.phase == DIVIDE) { used.push_back(2); }
    // AFFINE_FOLD reads P (the preceding SERIAL/MUL step's own destination)
    // only in the CUMPROD_BP plan; the CUMPROD_BP_SCAN plan leaves
    // scratch[0] unallocated (-1) and stores its b-component directly.
    if (step.phase == AFFINE_FOLD && plan.scratch[0] >= 0) { used.push_back(0); }
    for (int& role : used) role = plan.scratch.at(static_cast<size_t>(role));
    std::sort(used.begin(), used.end()); used.erase(std::unique(used.begin(), used.end()), used.end());
    plan.steps.push_back(step);
    plan.schedule.stages.push_back(KernelStage{part, -1, rows, 0, used});
  };
  const auto scan = [&](ScanMonoid monoid, int source, int destination, bool exclusive, bool reverse) {
    Step step{singleStage ? SERIAL : SEGMENTS, monoid, source, destination, exclusive, reverse};
    if (singleStage || g.count == 0) { step.phase = SERIAL; add(step, g.rows); return; }
    add(step, g.rows * plan.tiles * plan.block.threads);
    int current = 4, next = 5;
    for (LongType shift = 1; shift < plan.block.threads; shift *= 2) {
      step.phase = TOTALS; step.shift = shift; step.totalsIn = current; step.totalsOut = next;
      add(step, g.rows * plan.tiles * plan.block.threads);
      std::swap(current, next);
    }
    step.phase = STORE; step.shift = 0; step.totalsIn = current;
    add(step, elements);
  };
  if (affineOnly) {
    // The raw S term of CUMPROD_BP's own P*S factoring, WITHOUT the multiply
    // by P: one serial pass per line on every lane family (the same reasoning
    // as the derivative branch below -- composing two already-folded tiles of
    // an AFFINE recurrence needs the same (A, B) state this one pass already
    // carries start-to-finish, so there is no tile boundary to cross), same
    // inverted accumulation direction and exclusive store semantics, storing
    // S itself. No P stage, no scratch. See ScanContract.h's
    // ScanExpansion::CUMPROD_BP_SCAN doc.
    add(Step{AFFINE_FOLD, ScanMonoid::AFFINE, -1, -1, c.exclusive, !c.reverse}, g.rows);
  } else if (derivative) {
    // dL/dx = P * S -- P the exclusive prefix product of x, same direction
    // as the row's own `reverse` (the `scan()` lambda still decides
    // host-vs-tiled for this ordinary monoid fold exactly like any other
    // SCAN row); S the scan_stage::AFFINE_FOLD recurrence immediately
    // below, which reads P out of scratch[0] and multiplies it into its
    // own b-component before the final store. See ScanContract.h's
    // ScanExpansion::CUMPROD_BP doc for the full derivation.
    scan(ScanMonoid::MUL, -1, 0, /*exclusive=*/true, c.reverse);
    // Always one serial pass per line, on every lane family -- native's
    // own CUDA cumprodBpScanKernel is one thread per line too, never the
    // tiled KOGGE_STONE_TILED association the plain MUL scan above (or
    // any ADD/MUL row) can use: composing two already-folded tiles of an
    // AFFINE recurrence needs the SAME (A, B) state this one pass already
    // carries start-to-finish, so there is no tile boundary to cross.
    // `reverse` here is this step's own accumulation direction, already
    // inverted from the row's `c.reverse` (S depends on the state at the
    // NEXT scan-order position, so it must fold scan-order last-to-first,
    // the opposite of the prefix-product scan above); `exclusive` keeps
    // its ordinary, direction-independent pre/post-combine store meaning.
    add(Step{AFFINE_FOLD, ScanMonoid::AFFINE, -1, -1, c.exclusive, !c.reverse}, g.rows);
  } else scan(d.row->scanArgs.monoid, -1, -1, c.exclusive, c.reverse);
  if (c.hasAxisGradientOutput)
    add(Step{AXIS_ZERO, ScanMonoid::ADD, -1, -1, false, false}, d.slot.outputs.at(
        static_cast<size_t>(dispatchOutputOf(d, c.axisGradientOutSlot))).elements());
  plan.schedule.staged = plan.schedule.stages.size() > 1;
  return plan;
}
inline int local(const KernelStage& stage, int scratch) {
  const auto i = std::find(stage.scratch.begin(), stage.scratch.end(), scratch);
  if (i == stage.scratch.end()) THROW_EXCEPTION("scan phase uses scratch not declared by its central schedule");
  return static_cast<int>(i - stage.scratch.begin());
}
template <typename Lane>
inline int localSlot(const DispatchIO<Lane>& io, const KernelStage& planStage, const KernelStage& boundStage,
                     int scratch) {
  const int k = local(planStage, scratch);
  const int ordinal = boundStage.scratch.at(static_cast<size_t>(k));
  return io.stageScratch.empty() ? (io.scratchBase + k) : io.scratchSlot(ordinal);
}

// A scan operand as native holds it: read in its own dtype, then cast to the held dtype
// (cumprod.cpp's input->cast(gradOut->dataType())) when the two differ.
template <typename Lane>
typename Lane::Value heldOperand(const kernel_templates::Emitter<Lane>& e, const ScanContract& c,
                                 const typename Lane::Value& raw, DataType type) {
  const typename Lane::Value value = e.widen(raw, type);
  return type == c.heldType ? value : e.widen(e.narrow(value, c.heldType), c.heldType);
}
// A held value at the output: first the held dtype's own value, then the output's (the op's
// final assign) when the two differ.
template <typename Lane>
typename Lane::Value toOutput(const kernel_templates::Emitter<Lane>& e, const ScanContract& c,
                              const typename Lane::Value& value) {
  if (c.heldType == c.outputType) return e.narrow(value, c.outputType);
  return e.narrow(e.widen(e.narrow(value, c.heldType), c.heldType), c.outputType);
}

// A tensorized whole-space lane (HasTensorizedCarriedRegion<Lane>, the same
// marker CarriedStageHooks.h's carriesDenseRecurrenceRegion checks) has no
// per-invocation position at all, so it cannot run the streamed SERIAL/
// SEGMENTS/TOTALS/STORE fold above (built on LaneIndexBridge's scalar index).
// Instead it runs the row's single SERIAL or AFFINE_FOLD stage (planOf's
// `singleStage` choice above already collapses the tiled schedule to one
// stage for any wholeSpace lane) as a Hillis-Steele (log-depth, whole-tensor)
// pairwise fold along the one scanned axis: round k combines every position
// with the position `2^k` behind it (ahead of it, after the lane reverses
// the operand -- same `step.reverse` meaning the streamed fold uses), the
// missing behind-the-start operand supplied as the monoid's identity via
// padAxis's low edge. ADD/MUL (SERIAL) and AFFINE (AFFINE_FOLD, CUMPROD_BP's
// 4-wide (A, B) state) are both proven associative (ScanContract.h), so the
// SAME fold serves both -- never a per-monoid recipe -- reusing exactly
// scanProgramOfMonoid/scanProgramOfAffine's combine graphs, the one
// definition every lane (streamed or tensorized) runs. Exclusive is the
// inclusive result's own positions shifted by one (identity at the start),
// which holds for any monoid, invertible or not, so it never divides out a
// combine. A merged multi-axis/wholeArray line (DispatchScanGeometry::axes
// with more than one dimension) is declined: the fold below needs one
// contiguous tensor axis.
namespace tensorized {

// A lane whose own device folds a prefix scan in one strict serial pass
// declares sequentialScanAxis(value, shape, type, axis, monoid, reverse,
// exclusive) for ADD/MUL, plus scansSequentially(): whether the device this
// process runs on is the one whose primitive is that serial loop. The scan
// callback may emit statements (a lane that writes text or builds a graph
// through its own state), so it is asked of a mutable lane; the question
// scansSequentially() is const.
template <typename Lane, typename = void>
struct HasSequentialScanAxis : std::false_type {};
template <typename Lane>
struct HasSequentialScanAxis<
    Lane, std::void_t<decltype(std::declval<Lane&>().sequentialScanAxis(
                          std::declval<const typename Lane::Value&>(), std::declval<const std::vector<LongType>&>(),
                          DataType::FLOAT32, size_t{0}, ScanMonoid::ADD, false, false)),
                      decltype(std::declval<const Lane&>().scansSequentially())>> : std::true_type {};

// The serial AFFINE counterpart (CUMPROD_BP, CUMPROD_BP_SCAN): sequentialAffineScanAxis(a, b, shape, type, axis) folds
// S[0] = b[0], S[k] = a[k] * S[k-1] + b[k] along `axis` in one strict serial pass over operands the hook has already
// lagged (and flipped for a reverse row), the multiply rounded before the add (scanProgramOfAffine's combineB), and
// returns S. A lane without it declines a floating AFFINE line it owes serially (owesSerialFold).
template <typename Lane, typename = void>
struct HasSequentialAffineScanAxis : std::false_type {};
template <typename Lane>
struct HasSequentialAffineScanAxis<
    Lane, std::void_t<decltype(std::declval<Lane&>().sequentialAffineScanAxis(
                          std::declval<const typename Lane::Value&>(), std::declval<const typename Lane::Value&>(),
                          std::declval<const std::vector<LongType>&>(), DataType::FLOAT32, size_t{0})),
                      decltype(std::declval<const Lane&>().scansSequentially())>> : std::true_type {};

// The Hillis-Steele fold regroups the line. That is exact for an integer or
// bool accumulator, but a floating line rounds as native's own artifact
// associates it (ScanBlock.h), and the lane's fold order names that artifact:
//   - HOST_CHUNKS: native is one serial AggregateType pass seeded at the monoid's identity (helpers/cpu/prefix.cpp).
//     Even a 1- or 2-element floating line differs from an unseeded Hillis-Steele round on -0.0 (identity + (-0.0) =
//     +0.0, whereas Hillis-Steele leaves a 1-element -0.0 untouched and leaves (-0.0) + (-0.0) = -0.0 at position 1),
//     so every non-empty floating line runs the lane's serial primitive (owesSerialFold).
//   - DEVICE_BLOCK: native is helpers/cuda/prefix.cu's tiled Kogge-Stone scan at the geometry deriveScanBlock
//     derives -- the association the streamed plan's SEGMENTS / TOTALS / STORE stages fold. A whole-space lane has
//     no thread or block to tile across, so planOf plans it one stage, and that stage folds the same association
//     over whole tensors (foldsTiled, tiledKoggeStoneScan below). Serial or Hillis-Steele rounding there differs
//     from native from the third element on (and a -0 operand from the first).
// The AFFINE recurrence is one serial pass per line on both natives (cumprodBpScan; the CUDA kernel runs one
// thread per line, planOf's derivative branch), so a floating AFFINE line of more than two elements is owed
// serially on every fold order (owesSerialAffineFold).
inline bool owesSerialFold(const Plan& plan, const LaneTableTraits& traits) {
  return traits.foldOrder == LaneFoldOrder::HOST_CHUNKS && DataTypeUtils::isR(plan.geometry.accumulator) &&
         plan.geometry.count > 0;
}
inline bool foldsTiled(const Plan& plan, const LaneTableTraits& traits) {
  return traits.foldOrder == LaneFoldOrder::DEVICE_BLOCK && DataTypeUtils::isR(plan.geometry.accumulator) &&
         plan.geometry.count > 0;
}
inline bool owesSerialAffineFold(const Plan& plan) {
  return DataTypeUtils::isR(plan.geometry.accumulator) && plan.geometry.count > 2;
}
// A whole-array scan over a contiguous C-order multi-axis tensor flattens to one 1D line {count} along axis 0,
// runs the exact same single-axis fold, and reshapes back to inputShape.
inline bool flattenWholeArray(const RowDispatch& d, const Plan& plan) {
  if (!d.scan.wholeArray || plan.geometry.axes.size() <= 1) return false;
  const int dataInput = dispatchInputOf(d, d.scan.dataSrc);
  if (dataInput < 0 || static_cast<size_t>(dataInput) >= d.slot.inputs.size()) return false;
  if (d.slot.inputs[static_cast<size_t>(dataInput)].order != 'c') return false;
  if (d.scan.gradSrc >= 0 && !d.scan.gradIsScalarBroadcast) {
    const int gradInput = dispatchInputOf(d, d.scan.gradSrc);
    if (gradInput < 0 || static_cast<size_t>(gradInput) >= d.slot.inputs.size()) return false;
    if (d.slot.inputs[static_cast<size_t>(gradInput)].order != 'c') return false;
  }
  return true;
}
inline bool supportedAxes(const RowDispatch& d, const Plan& plan) {
  return plan.geometry.axes.size() == 1 || flattenWholeArray(d, plan);
}
template <typename Lane>
bool runsSerialFold(const Lane& lane) {
  if constexpr (HasSequentialScanAxis<Lane>::value) return lane.scansSequentially();
  else return false;
}
template <typename Lane>
bool runsSerialAffineFold(const Lane& lane) {
  if constexpr (HasSequentialAffineScanAxis<Lane>::value) return lane.scansSequentially();
  else return false;
}

template <typename Lane>
RouteVerdict admit(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, size_t s) {
  const auto plan = planOf(d, tables.traits);
  if (!plan.schedule.ok()) return plan.schedule.rejection;
  if (!supportedAxes(d, plan))
    return "the tensorized scan folds exactly one contiguous axis, never a merged multi-axis line";
  const Step step = plan.steps.at(s);
  // emit() writes an AXIS_ZERO step as narrow(fill(0)) only, so admission asks exactly those two tokens
  // (as scan_stage::native::admit does); WIDEN is asked only by the phases that widen.
  if (step.phase == AXIS_ZERO)
    return kernel_templates::requireTokens(tables.tensors, {TensorOp::FILL, TensorOp::NARROW});
  RouteVerdict why = kernel_templates::requireTokens(tables.tensors, {TensorOp::FILL, TensorOp::WIDEN, TensorOp::NARROW});
  if (why.empty() && flattenWholeArray(d, plan))
    why = kernel_templates::requireTokens(tables.tensors, {TensorOp::RESHAPE});
  if (why.empty() && step.phase == AFFINE_FOLD && owesSerialAffineFold(plan) && !runsSerialAffineFold(lane))
    return "the lane owes native's serial floating AFFINE fold and has no serial AFFINE scan primitive";
  if (why.empty() && step.phase == SERIAL && owesSerialFold(plan, tables.traits) && !runsSerialFold(lane))
    return "the lane owes native's serial floating scan and its device has no serial scan primitive";
  // The tiled Kogge-Stone association (tiledKoggeStoneScan): the line RESHAPEd into its tiles, threads and items,
  // the carries BROADCAST back over them, every guarded combine through combineWhereGraph.
  if (why.empty() && step.phase == SERIAL && foldsTiled(plan, tables.traits)) {
    why = kernel_templates::requireTokens(tables.tensors, {TensorOp::RESHAPE, TensorOp::BROADCAST});
    if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, combineWhereGraph(step.monoid), 4);
  }
  if (step.phase == AFFINE_FOLD) {
    const auto p = scanProgramOfAffine();
    if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, p.combine, 4);
    if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, p.combineBWhere, 5);
    // The CUMPROD_BP_SCAN plan has no P scratch and never emits the final
    // prefix multiply, so it does not admit a graph it would never run.
    if (why.empty() && plan.scratch[0] >= 0) {
      const ExprGraph scaleByPrefix = scaleByPrefixGraph();
      why = kernel_templates::admitGraph(lane, tables.exprs, scaleByPrefix, 2);
    }
  } else if (step.phase == SERIAL) {
    if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, scanProgramOfMonoid(step.monoid).combine, 2);
  }
  return why;
}

// Every round's missing behind-the-start operand, and AFFINE's own b-channel
// start: scanMonoidIdentity/scanMonoidIdentityB, each a scalar fill (shape-
// explicit, independent of the lane's current ambient MAP space).
template <typename Lane>
typename Lane::Value identityOf(const kernel_templates::Emitter<Lane>& e, ScanMonoid m) {
  return e.fill({}, scanMonoidIdentity(m));
}

// A lane whose emitted statements are typed by one ambient MAP shape
// (StableHLO's `space`) is told the scanned tensor's shape for the fold; a
// lane whose values carry their own shapes (MLX's lazy arrays) has none.
template <typename Lane, typename = void>
struct HasAmbientSpace : std::false_type {};
template <typename Lane>
struct HasAmbientSpace<Lane, std::void_t<decltype(std::declval<Lane&>().space = std::vector<LongType>{})>>
    : std::true_type {};
template <typename Lane>
std::vector<LongType> ambientSpaceOf(const Lane& lane) {
  if constexpr (HasAmbientSpace<Lane>::value) return lane.space;
  else return {};
}
template <typename Lane>
void setAmbientSpace(Lane& lane, const std::vector<LongType>& shape) {
  if constexpr (HasAmbientSpace<Lane>::value) lane.space = shape;
}

// helpers/cuda/prefix.cu's tiled Kogge-Stone association (ScanBlock.h, the streamed plan's SEGMENTS / TOTALS /
// STORE stages in emitFamilyStage(SCAN) below), as whole-tensor values, for the inclusive forward scan of `x`
// along `axis` (the caller reverses and shifts for a reverse or exclusive row, as for every association). `block`
// is resolveScanBlock's geometry for the line, the one native's launcher folds in: T threads of I items each, a
// tile of S = T * I, N tiles. The line is padded to N * S with the identity (native's SEGMENTS reads the identity
// past the count) and laid out as [N, T, I] in its place. Every combine is native's, in native's order:
//   SEGMENTS  each thread's items folded one at a time from the identity: v_0 = id op x_0, v_k = v_{k-1} op x_k --
//             I - 1 rounds, round j combining every item with the one before it (the item a round has not yet
//             reached is overwritten by a later round), the first item kept.
//   TOTALS    the threads' last items, a Kogge-Stone round per shift s = 1, 2, .. < T: t = tid >= s ? t[tid - s] op t
//             : t.
//   STORE     carry_0 = id, carry_t = carry_{t-1} op total_{t-1} (the tiles' last totals, in increasing tile
//             order -- N - 1 rounds as SEGMENTS); a segment's incoming value is carry for the first segment and
//             carry op t[seg - 1] after it; the element is incoming op v.
// Every guarded combine keeps the value where it does not apply (combineWhereGraph): combining with the identity
// instead turns a -0 into +0. The positions past the count are cropped.
template <typename Lane>
typename Lane::Value tiledKoggeStoneScan(Lane& lane, const KernelLane<Lane>& tables, const LaneTypes& types,
                                         const typename Lane::Value& x, const std::vector<LongType>& shape,
                                         DataType held, size_t axis, ScanMonoid monoid, const ScanBlock& block,
                                         bool exclusive) {
  using Value = typename Lane::Value;
  const LongType count = shape.at(axis);
  const LongType threads = static_cast<LongType>(block.threads), items = block.itemsPerThread;
  const LongType tileSize = block.tileSize;
  if (count <= 0) return x;
  if (threads <= 0 || items <= 0 || tileSize != threads * items)
    THROW_EXCEPTION("tensorized scan: the tiled Kogge-Stone block geometry is invalid");
  const LongType tiles = count / tileSize + (count % tileSize != 0);
  const LongType padded = tiles * tileSize;
  // A shape-pinned emitter: a lane typed by one ambient MAP shape (StableHLO) is told the shape each value has.
  const auto at = [&lane, &tables, &types](const std::vector<LongType>& space) {
    return kernel_templates::Emitter<Lane>{lane, tables, [&lane, &types, space]() {
      setAmbientSpace(lane, space);
      const auto why = bindLaneTypes(lane, types);
      if (!why.empty()) THROW_EXCEPTION(why.c_str());
    }};
  };
  const auto with = [&](std::vector<LongType> base, size_t at0, std::initializer_list<LongType> replacement) {
    base.erase(base.begin() + static_cast<std::ptrdiff_t>(at0));
    base.insert(base.begin() + static_cast<std::ptrdiff_t>(at0), replacement.begin(), replacement.end());
    return base;
  };
  const size_t tileAxis = axis, threadAxis = axis + 1, itemAxis = axis + 2;
  const std::vector<LongType> line = with(shape, axis, {padded});
  const std::vector<LongType> laid = with(shape, axis, {tiles, threads, items});
  const std::vector<LongType> totals = with(shape, axis, {tiles, threads, 1});
  const std::vector<LongType> carries = with(shape, axis, {tiles, 1, 1});
  const Value id = at({}).fill({}, scanMonoidIdentity(monoid));
  const Value absent = at({}).fill({}, 0.0);
  const ExprGraph combine = scanProgramOfMonoid(monoid).combine;
  const ExprGraph where = combineWhereGraph(monoid);
  // `value` one position on along `along` (the identity where nothing precedes), and 1 where something does.
  const auto behind = [&](const Value& value, const std::vector<LongType>& s, size_t along, LongType shift) {
    return lane.padAxis(value, s, held, along, shift, -shift, id);
  };
  const auto present = [&](const std::vector<LongType>& s, size_t along, LongType shift) {
    return lane.padAxis(at(s).fill(s, 1.0), s, held, along, shift, -shift, absent);
  };

  const Value data =
      at(laid).reshape(padded == count ? x : lane.padAxis(x, shape, held, axis, 0, padded - count, id), laid);
  // SEGMENTS.
  Value local = at(laid).map(combine, {at(laid).fill(laid, scanMonoidIdentity(monoid)), data}, laid);
  if (items > 1) {
    const Value hasItem = present(laid, itemAxis, 1);
    for (LongType round = 1; round < items; ++round)
      local = at(laid).map(where, {behind(local, laid, itemAxis, 1), data, hasItem, local}, laid);
  }
  // TOTALS: each thread's last item, then the Kogge-Stone rounds.
  Value total = items > 1 ? lane.padAxis(local, laid, held, itemAxis, -(items - 1), 0, id) : local;
  for (LongType shift = 1; shift < threads; shift *= 2)
    total = at(totals).map(where, {behind(total, totals, threadAxis, shift), total, present(totals, threadAxis, shift), total},
                           totals);
  // STORE: the tiles' carries, each segment's incoming value, the element.
  const Value tileTotal = threads > 1 ? lane.padAxis(total, totals, held, threadAxis, -(threads - 1), 0, id) : total;
  Value carry = at(carries).fill(carries, scanMonoidIdentity(monoid));
  if (tiles > 1) {
    const Value previous = behind(tileTotal, carries, tileAxis, 1);
    const Value hasTile = present(carries, tileAxis, 1);
    for (LongType round = 1; round < tiles; ++round)
      carry = at(carries).map(where, {behind(carry, carries, tileAxis, 1), previous, hasTile, carry}, carries);
  }
  const Value carried = at(totals).broadcast(carry, totals);
  const Value incoming =
      at(totals).map(where, {carried, behind(total, totals, threadAxis, 1), present(totals, threadAxis, 1), carried},
                     totals);
  // Match helpers/cuda/prefix.cu:171-178 and streamed STORE directly: for an
  // exclusive scan, keep each thread's segment boundary so item k == 0 writes
  // `incoming` (carry op totals[segment - 1]) directly and item k > 0 combines
  // `incoming op local[k - 1]`, instead of shifting the inclusive result across
  // segment boundaries with a different floating-point parenthesization.
  const Value base = at(laid).broadcast(incoming, laid);
  const Value scanned = [&]() -> Value {
    if (!exclusive) return at(laid).map(combine, {base, local}, laid);
    if (items == 1) return base;
    return at(laid).map(where, {base, behind(local, laid, itemAxis, 1), present(laid, itemAxis, 1), base}, laid);
  }();
  const Value flat = at(line).reshape(scanned, line);
  return padded == count ? flat : lane.padAxis(flat, line, held, axis, 0, -(padded - count), id);
}

template <typename Lane>
void emit(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStages& stages, size_t s,
         DispatchIO<Lane>& io, const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  const auto plan = planOf(d, tables.traits);
  const Step step = plan.steps.at(s);
  const auto& c = d.scan;
  const bool flattenWhole = flattenWholeArray(d, plan);
  const std::vector<LongType> scanShape = flattenWhole ? std::vector<LongType>{plan.geometry.count} : c.inputShape;
  const auto axis = flattenWhole ? size_t{0} : static_cast<size_t>(plan.geometry.axes.at(0));
  const LongType count = scanShape.at(axis);
  const KernelStage& stage = stages.stages.at(s);
  const LaneTypes types = dispatchLaneTypes(d, stage);
  // The fold's values are held in the binding's compute type.
  const DataType held = types.compute;
  const auto savedSpace = ambientSpaceOf(lane);
  const kernel_templates::Emitter<Lane> e{lane, tables, [&]() {
    setAmbientSpace(lane, c.inputShape);
    const auto why = bindLaneTypes(lane, types);
    if (!why.empty()) THROW_EXCEPTION(why.c_str());
  }};
  const auto at = [&](const std::vector<LongType>& space) {
    return kernel_templates::Emitter<Lane>{lane, tables, [&]() { setAmbientSpace(lane, space); }};
  };
  row_dispatch::storeMemberRegion(stage, io, [&]() {
    if (step.phase == AXIS_ZERO) {
      const int output = dispatchOutputOf(d, c.axisGradientOutSlot);
      const auto& shape = d.slot.outputs[static_cast<size_t>(output)].shape;
      io.write(output, {}, e.narrow(e.fill(shape, 0), d.slot.outputs[static_cast<size_t>(output)].type));
    } else if (step.phase == SERIAL) {
      Value x = heldOperand(e, c, io.read(dispatchInputOf(d, c.dataSrc), {}), c.inputType);
      if (flattenWhole) x = at(scanShape).reshape(x, scanShape);
      setAmbientSpace(lane, scanShape);
      if (owesSerialFold(plan, tables.traits)) {
        if constexpr (HasSequentialScanAxis<Lane>::value) {
          x = lane.sequentialScanAxis(x, scanShape, held, axis, step.monoid, step.reverse, step.exclusive);
        } else {
          THROW_EXCEPTION("tensorized scan reached a serial floating fold its admission declines");
        }
      } else {
        if (step.reverse) x = lane.reverseAxis(x, scanShape, held, axis);
        const Value id = identityOf(e, step.monoid);
        if (foldsTiled(plan, tables.traits)) {
          const ScanBlock block = resolveScanBlock(ScanAssociation::KOGGE_STONE_TILED, plan.geometry.rows, count,
                                                   DataTypeUtils::sizeOfElement(plan.geometry.accumulator));
          x = tiledKoggeStoneScan(lane, tables, types, x, scanShape, held, axis, step.monoid, block, step.exclusive);
        } else {
          const ExprGraph combine = scanProgramOfMonoid(step.monoid).combine;
          if (count == 1 && !step.exclusive) {
            x = at(scanShape).map(combine, {at(scanShape).fill(scanShape, scanMonoidIdentity(step.monoid)), x}, scanShape);
          } else {
            for (LongType shift = 1; shift < count; shift <<= 1) {
              const Value behind = lane.padAxis(x, scanShape, held, axis, shift, -shift, id);
              x = at(scanShape).map(combine, {behind, x}, scanShape);
            }
          }
          if (step.exclusive) x = lane.padAxis(x, scanShape, held, axis, 1, -1, id);
        }
        if (step.reverse) x = lane.reverseAxis(x, scanShape, held, axis);
      }
      if (flattenWhole) x = at(c.inputShape).reshape(x, c.inputShape);
      setAmbientSpace(lane, c.inputShape);
      if (step.destination >= 0) {
        const int slot = localSlot(io, plan.schedule.stages.at(s), stage, plan.scratch.at(static_cast<size_t>(step.destination)));
        lane.storeScratch(slot, io.constant(0), e.narrow(x, c.heldType));
      } else {
        io.write(dispatchOutputOf(d, c.outSlot), {}, toOutput(e, c, x));
      }
    } else if (step.phase == AFFINE_FOLD) {
      const auto affine = scanProgramOfAffine();
      const int grad = dispatchInputOf(d, c.gradSrc);
      Value a = heldOperand(e, c, io.read(dispatchInputOf(d, c.dataSrc), {}), c.inputType);
      const Value gradValue = e.widen(io.read(grad, {}), d.slot.inputs[static_cast<size_t>(grad)].type);
      Value b = c.gradIsScalarBroadcast ? at(scanShape).broadcast(gradValue, scanShape) : gradValue;
      if (flattenWhole) {
        a = at(scanShape).reshape(a, scanShape);
        if (!c.gradIsScalarBroadcast) b = at(scanShape).reshape(b, scanShape);
      }
      setAmbientSpace(lane, scanShape);
      if (step.reverse) {
        a = lane.reverseAxis(a, scanShape, held, axis);
        b = lane.reverseAxis(b, scanShape, held, axis);
      }
      const Value idA = identityOf(e, ScanMonoid::AFFINE);
      const Value idB = e.fill({}, scanMonoidIdentityB(ScanMonoid::AFFINE));
      // cumprodBpScan (helpers/cpu/prefix.cpp) folds S[k] = g'[k] + x[k-1]*S[k-1] in this order:
      // position k's multiplier is the previous position's x, and g'[k] is g[k], or g[k-1] when
      // exclusive (0 at the start). The streamed fold below carries the same lagged pair.
      a = lane.padAxis(a, scanShape, held, axis, 1, -1, idA);
      if (step.exclusive) b = lane.padAxis(b, scanShape, held, axis, 1, -1, idB);
      if (owesSerialAffineFold(plan)) {
        // A floating line longer than two elements folds S[0] = b[0], S[k] = a[k] * S[k-1] + b[k] one position at a
        // time, as cumprodBpScan does: the lane's serial AFFINE primitive over the lagged operands above, which the
        // Hillis-Steele rounds below would regroup.
        if constexpr (HasSequentialAffineScanAxis<Lane>::value) {
          b = lane.sequentialAffineScanAxis(a, b, scanShape, held, axis);
        } else {
          THROW_EXCEPTION("tensorized scan reached a serial floating AFFINE fold its admission declines");
        }
      } else {
        // 1 at every position; shifted like the operands it marks where a predecessor exists.
        const Value present = at(scanShape).fill(scanShape, 1.0);
        const Value absent = e.fill({}, 0.0);
        for (LongType shift = 1; shift < count; shift <<= 1) {
          const Value behindA = lane.padAxis(a, scanShape, held, axis, shift, -shift, idA);
          const Value behindB = lane.padAxis(b, scanShape, held, axis, shift, -shift, idB);
          const Value hasBehind = lane.padAxis(present, scanShape, held, axis, shift, -shift, absent);
          const Value newA = at(scanShape).map(affine.combine, {behindA, behindB, a, b}, scanShape);
          const Value newB = at(scanShape).map(affine.combineBWhere, {behindA, behindB, a, b, hasBehind}, scanShape);
          a = newA;
          b = newB;
        }
      }
      if (step.reverse) b = lane.reverseAxis(b, scanShape, held, axis);
      if (flattenWhole) b = at(c.inputShape).reshape(b, c.inputShape);
      setAmbientSpace(lane, c.inputShape);
      Value result = b;
      if (plan.scratch[0] >= 0) {
        const int slot = localSlot(io, plan.schedule.stages.at(s), stage, plan.scratch.at(0));
        const Value prefix = e.widen(lane.loadScratch(slot, io.constant(0)), c.heldType);
        const ExprGraph scaleByPrefix = scaleByPrefixGraph();
        // S rounds to its held dtype before the multiply, exactly as native's sArr does.
        result = e.map(scaleByPrefix, {e.widen(e.narrow(result, c.heldType), c.heldType), prefix}, c.inputShape);
      }
      io.write(dispatchOutputOf(d, c.outSlot), {}, toOutput(e, c, result));
    }
  }, epilogue);
  setAmbientSpace(lane, savedSpace);
  const auto why = bindLaneTypes(lane, types);
  if (!why.empty()) THROW_EXCEPTION(why.c_str());
}

}  // namespace tensorized

// A lane whose vendor exposes ONE native whole-tensor scan primitive (e.g.
// OpenVINO's ov::op::v0::CumSum: an (axis, exclusive, reverse) op with no
// per-round composition at all) declares admitNativeScan(ScanMonoid, bool
// exclusive, bool reverse) -> std::string ("" means admitted) and
// emitNativeScan(Value, size_t axis, ScanMonoid, bool exclusive, bool
// reverse) -> Value. This is a distinct capability from
// HasTensorizedCarriedRegion just above: that trait's lane still composes
// the monoid's combine graph through its own KernelExpr machinery one
// Hillis-Steele round at a time (scan_stage::tensorized::emit's SERIAL
// branch); a HasNativeScanRegion lane hands the whole fold to one vendor
// op instead. Generic opt-in, open to any lane that declares both methods
// -- mirrors HasTensorizedCarriedRegion's own nested-type/method detection,
// never a backend-only catalog row. The trait itself (HasNativeScanRegion) is
// defined in ProgramAdmission.h, which FamilyStageHooks.h includes ahead of
// every family hook, because the program-primitive lane facts read it.
namespace native {

// Only SERIAL (a plain monoid fold -- cumsum/cumprod/cumsum_bp) ever reaches
// a native whole-tensor op here: AFFINE_FOLD carries per-element (A, B)
// derivative state across the fold (CUMPROD_BP/CUMPROD_BP_SCAN) that one
// CumSum-shaped call cannot express, and stays declined for this lane the
// same way it would for any other wholeSpace, non-tensorized lane.
// AXIS_ZERO (a wired-axis backward scan's always-zero axis-gradient output)
// carries no such state -- it is a plain constant fill, not scan math -- so
// it is admitted/emitted below exactly like scan_stage::tensorized does.
template <typename Lane>
RouteVerdict admit(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, size_t s) {
  const auto plan = planOf(d, tables.traits);
  if (!plan.schedule.ok()) return plan.schedule.rejection;
  if (plan.geometry.axes.size() != 1)
    return "a native whole-tensor scan folds exactly one contiguous axis, never a merged multi-axis line";
  const Step step = plan.steps.at(s);
  // AXIS_ZERO writes a zero-filled constant to the axis-gradient output (the
  // axis is a discrete argument; its gradient is always zero) -- the same
  // e.fill({},0)+io.write every lane already performs
  // (scan_stage::tensorized::emit's own AXIS_ZERO branch); it carries no
  // monoid/exclusive/reverse state and is not native-scan-specific.
  // emit() below applies FILL and NARROW on an AXIS_ZERO step (the zero-filled axis-gradient write) and
  // WIDEN and NARROW around the lane's one emitNativeScan call on a SERIAL step; each branch requires
  // the tokens its own emission applies, and the declined phase emits nothing.
  if (step.phase == AXIS_ZERO)
    return kernel_templates::requireTokens(tables.tensors, {TensorOp::FILL, TensorOp::NARROW});
  if (step.phase != SERIAL)
    return "a native whole-tensor scan has no per-element (A, B) state to carry, only a plain monoid fold";
  const RouteVerdict tokens = kernel_templates::requireTokens(tables.tensors, {TensorOp::WIDEN, TensorOp::NARROW});
  if (!tokens.empty()) return tokens;
  return lane.admitNativeScan(step.monoid, step.exclusive, step.reverse);
}

// Mirrors tensorized::emit's own io.read/io.write/widen/narrow idiom above,
// minus the Hillis-Steele loop and the AFFINE_FOLD branch admit already
// excludes: the lane's one emitNativeScan call replaces the whole per-round
// `for (shift ...)` fold. The AXIS_ZERO branch below is copied verbatim from
// scan_stage::tensorized::emit's own AXIS_ZERO branch -- it is admit's one
// exception, not scan math routed through emitNativeScan.
template <typename Lane>
void emit(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStages& stages, size_t s,
          DispatchIO<Lane>& io, const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  const auto plan = planOf(d, tables.traits);
  const Step step = plan.steps.at(s);
  const auto& c = d.scan;
  const auto axis = static_cast<size_t>(plan.geometry.axes.at(0));
  const KernelStage& stage = stages.stages.at(s);
  const LaneTypes types = dispatchLaneTypes(d, stage);
  const kernel_templates::Emitter<Lane> e{lane, tables, [&]() {
    const auto why = bindLaneTypes(lane, types);
    if (!why.empty()) THROW_EXCEPTION(why.c_str());
  }};
  row_dispatch::storeMemberRegion(stage, io, [&]() {
    if (step.phase == AXIS_ZERO) {
      const int output = dispatchOutputOf(d, c.axisGradientOutSlot);
      const auto& shape = d.slot.outputs[static_cast<size_t>(output)].shape;
      io.write(output, {}, e.narrow(e.fill(shape, 0), d.slot.outputs[static_cast<size_t>(output)].type));
      return;
    }
    const Value x = e.widen(io.read(dispatchInputOf(d, c.dataSrc), {}), c.inputType);
    const Value scanned = lane.emitNativeScan(x, axis, step.monoid, step.exclusive, step.reverse);
    io.write(dispatchOutputOf(d, c.outSlot), {}, e.narrow(scanned, c.outputType));
  }, epilogue);
  const auto why = bindLaneTypes(lane, types);
  if (!why.empty()) THROW_EXCEPTION(why.c_str());
}

}  // namespace native
}
inline KernelStages familyStages(FamilyTag<RowProgramKind::SCAN>, const RowDispatch& d, const LaneTableTraits& traits) {
  return scan_stage::planOf(d, traits).schedule;
}
inline void familyLaneTypes(FamilyTag<RowProgramKind::SCAN>, const RowDispatch& d, const KernelStage&, LaneTypes& types) {
  types.row = nullptr;
  types.compute = dispatchScanGeometry(d).accumulator;
  types.storage = d.scan.heldType;
  types.scalars.clear();
}
template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::SCAN>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages&, size_t s) {
  if constexpr (scan_stage::native::HasNativeScanRegion<Lane>::value) {
    return scan_stage::native::admit(lane, tables, d, s);
  } else if constexpr (carried::HasTensorizedCarriedRegion<Lane>::value) {
    return scan_stage::tensorized::admit(lane, tables, d, s);
  } else if constexpr (LaneWholeSpace<Lane>::value || !LaneIndexBridge<Lane>::available) {
    return "scan collective phases require position IO and an exact scalar index/value bridge";
  } else {
    const auto plan = scan_stage::planOf(d, tables.traits);
    if (!plan.schedule.ok()) return plan.schedule.rejection;
    const auto step = plan.steps.at(s);
    // emitFamilyStage(SCAN) writes an AXIS_ZERO step as narrow(fill(0)) at its own coordinates and returns:
    // no combine, no belowGraph, no LOOP / WHEN / WIDEN / RESHAPE. Admission asks exactly what it emits.
    if (step.phase == scan_stage::AXIS_ZERO)
      return kernel_templates::requireTokens(tables.tensors, {TensorOp::FILL, TensorOp::NARROW});
    RouteVerdict why = kernel_templates::requireTokens(tables.tensors,
        {TensorOp::LOOP, TensorOp::WHEN, TensorOp::FILL, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::RESHAPE});
    if (why.empty() && (step.phase == scan_stage::SEGMENTS || step.phase == scan_stage::TOTALS ||
                        step.phase == scan_stage::STORE)) {
      why = tables.tensors.predicateRejection(PredicateScope::PER_LANE);
    }
    if (step.phase == scan_stage::AFFINE_FOLD) {
      // scanProgramOfAffine()'s combine/combineB each read the full 4-wide
      // (accA, accB, a, b) state (ScanContract.h's ScanProgram doc), never
      // the generic 2-input scanProgramOfMonoid(step.monoid) path below --
      // step.monoid is ScanMonoid::AFFINE here purely for self-documentation
      // (planOf's own Step), not a monoid admitGraph can probe generically.
      const auto p = scanProgramOfAffine();
      if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, p.combine, 4);
      if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, p.combineBWhere, 5);
      // The CUMPROD_BP_SCAN plan has no P scratch and never emits the
      // prefix multiply, so it does not admit a graph it would never run.
      if (why.empty() && plan.scratch[0] >= 0) {
        const ExprGraph scaleByPrefix = scan_stage::scaleByPrefixGraph();
        why = kernel_templates::admitGraph(lane, tables.exprs, scaleByPrefix, 2);
      }
    } else {
      const auto p = scanProgramOfMonoid(step.monoid);
      if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, p.combine, 2);
      ExprGraph derivative;
      if (step.phase == scan_stage::MULTIPLY) derivative.setRoot(derivative.binary(ExprOp::MUL, derivative.input(0), derivative.input(1)));
      if (step.phase == scan_stage::DIVIDE)
        derivative.setRoot(derivative.binary(ExprOp::DIV, derivative.input(1), derivative.input(0)));
      if (why.empty() && !derivative.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, derivative, 2);
    }
    LaneTypes index = dispatchLaneTypes(d, plan.schedule.stages[s]);
    index.compute = index.storage = DataType::INT64;
    if (why.empty()) why = bindLaneTypes(lane, index);
    if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, scan_stage::belowGraph(), 2, true);
    const auto restored = bindLaneTypes(lane, dispatchLaneTypes(d, plan.schedule.stages[s]));
    return why.empty() ? restored : why;
  }
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::SCAN>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  if constexpr (scan_stage::native::HasNativeScanRegion<Lane>::value) {
    scan_stage::native::emit(lane, tables, d, stages, s, io, epilogue);
  } else if constexpr (carried::HasTensorizedCarriedRegion<Lane>::value) {
    scan_stage::tensorized::emit(lane, tables, d, stages, s, io, epilogue);
  } else if constexpr (LaneWholeSpace<Lane>::value || !LaneIndexBridge<Lane>::available) {
    THROW_EXCEPTION("unadmitted scan phase lacks positional/index representation");
  } else {
    using Value = typename Lane::Value; using Index = typename Lane::Index;
    const auto plan = scan_stage::planOf(d, tables.traits);
    const auto& stage = stages.stages.at(s); const auto step = plan.steps.at(s);
    const auto& g = plan.geometry; const auto& c = d.scan;
    const auto types = dispatchLaneTypes(d, stage);
    const kernel_templates::Emitter<Lane> e{lane, tables, [&]() {
      const auto why = bindLaneTypes(lane, types); if (!why.empty()) THROW_EXCEPTION(why.c_str());
    }};
    const auto at = [&](LongType v) { return io.constant(v); };
    const auto plus = [&](Index a, Index b) { return io.add(a, b); };
    const auto mul = [&](Index a, Index b) { return io.multiply(a, b); };
    const auto div = [&](Index a, LongType b) { return io.divide(a, at(b)); };
    const auto rem = [&](Index a, LongType b) { return io.remainder(a, at(b)); };
    const KernelStage& planStage = plan.schedule.stages.at(s);
    const auto scratchLoad = [&](int slot, Index offset, DataType type) {
      return e.widen(
          lane.loadScratch(scan_stage::localSlot(io, planStage, stage, plan.scratch.at(slot)), offset), type);
    };
    const auto scratchStore = [&](int slot, Index offset, Value value, DataType type) {
      lane.storeScratch(scan_stage::localSlot(io, planStage, stage, plan.scratch.at(slot)), offset,
                        e.narrow(value, type));
    };
    const auto predicate = [&](Index a, Index b) {
      LaneTypes index = types; index.compute = index.storage = DataType::INT64;
      const auto why = bindLaneTypes(lane, index); if (!why.empty()) THROW_EXCEPTION(why.c_str());
      return kernel_templates::Emitter<Lane>{lane, tables}.map(scan_stage::belowGraph(),
          {LaneIndexBridge<Lane>::value(lane, a), LaneIndexBridge<Lane>::value(lane, b)}, {});
    };
    const auto when = [&](Value mask, Value otherwise, const std::function<Value()>& then) {
      return e.when(mask, {otherwise}, [&](const std::vector<Value>&, const Value&) { return std::vector<Value>{then()}; },
                    PredicateScope::PER_LANE).front();
    };
    const auto identity = [&]() { return e.fill({}, scanMonoidIdentity(step.monoid)); };
    const auto combine = [&](Value a, Value b) {
      Value result = e.map(scanProgramOfMonoid(step.monoid).combine, {a, b}, {});
      if (c.heldType == DataType::BOOL) result = e.widen(e.narrow(result, DataType::BOOL), DataType::BOOL);
      return result;
    };
    const auto physical = [&](Index q) { return step.reverse ? io.subtract(at(g.count - 1), q) : q; };
    const auto load = [&](Index row, Index q) {
      if (step.source >= 0) return scratchLoad(step.source, plus(mul(row, at(g.count)), q), c.heldType);
      return scan_stage::heldOperand(e, c, io.read(dispatchInputOf(d, c.dataSrc),
          row_dispatch::foldCoordinates(c.inputShape, g.axes, row, q, io)), c.inputType);
    };
    const auto store = [&](Index row, Index q, Value value) {
      if (step.destination >= 0) scratchStore(step.destination, plus(mul(row, at(g.count)), q), value, c.heldType);
      else io.write(dispatchOutputOf(d, c.outSlot), row_dispatch::foldCoordinates(c.outputShape, g.axes, row, q, io),
                    scan_stage::toOutput(e, c, value));
    };
    if (step.phase == scan_stage::AXIS_ZERO) {
      const int output = dispatchOutputOf(d, c.axisGradientOutSlot);
      row_dispatch::storeMemberRegion(stage, io, [&]() {
        io.write(output, row_dispatch::coordinatesOf(d.slot.outputs[output].shape, io.row(), 'c', io), e.narrow(e.fill({}, 0), d.slot.outputs[output].type));
      }, epilogue);
      return;
    }
    row_dispatch::storeMemberRegion(stage, io, [&]() {
    if (step.phase == scan_stage::SERIAL) {
      // A serial scan combines every element in bounds, one at a time, via
      // e.loop alone; it never calls `when` (the SEGMENTS/TOTALS phases'
      // own tile-boundary guard, below). requireTokens above demands WHEN
      // because admission is per-row, not per-phase -- some step of this
      // row's plan may resolve to SEGMENTS/TOTALS -- but this branch is
      // always-taken for a serial scan, so tagging WHEN on it would not be
      // proof a conditional ever ran; deliberately left unwitnessed.
      // Whether a lane ever reaches SEGMENTS/TOTALS instead (and so
      // genuinely calls `when`, already witnessed unconditionally by
      // apply()) is decided only by planOf's `singleStage = host ||
      // traits.wholeSpace`, never by shape: cpu_mlir's foldOrder is fixed
      // HOST_CHUNKS (CpuKernelExprMetadata.h), so WHEN is permanently
      // unreachable for it on this family, on any backend artifact. Triton's
      // foldOrder is nativeArtifactFoldOrder() -- DEVICE_BLOCK under
      // SD_CUDA, HOST_CHUNKS otherwise (KernelTemplates.h) -- so this exact
      // existing cumsum case already reaches SEGMENTS and genuinely
      // witnesses WHEN when the same test runs against the CUDA artifact;
      // it is unreachable for triton only on the CPU-artifact run that
      // produced this UNEXERCISED record.
      e.loop(g.count, {identity()}, [&](const std::vector<Value>& state, const Value& ordinal) {
        const Index q = physical(LaneIndexBridge<Lane>::index(lane, ordinal));
        const Value input = load(io.row(), q); // load-before-store for in-place/exclusive
        const Value next = combine(state[0], input);
        store(io.row(), q, step.exclusive ? state[0] : next);
        return std::vector<Value>{next};
      });
    } else if (step.phase == scan_stage::AFFINE_FOLD) {
      // CUMPROD_BP stores P * S -- P already sits in scratch[0] (the
      // preceding plain MUL/SERIAL-or-tiled step, addressed by the SAME flat
      // row*count+q offset every scratch read in this function uses);
      // CUMPROD_BP_SCAN stores S alone. S is scanProgramOfAffine()'s own
      // recurrence, folded here exactly like SERIAL above folds an ADD/MUL
      // monoid, just with a 3-wide (prevA, prevG, prevS) carry instead of
      // one (see the loop below for why one round's own x/g must lag into
      // the NEXT round rather than combine immediately). map/mapB
      // (ScanContract.h: plain identity reads) are skipped, not called
      // through e.map, because load/loadGrad already return the one value
      // each names -- admitting a no-op identity graph only to immediately
      // discard its result would check a capability this step never actually
      // exercises.
      const auto affine = scanProgramOfAffine();
      const int grad = dispatchInputOf(d, c.gradSrc);
      const auto loadGrad = [&](Index q) {
        const auto coordinates = row_dispatch::foldCoordinates(c.inputShape, g.axes, io.row(), q, io);
        std::vector<Index> gradCoords = c.gradIsScalarBroadcast
            ? std::vector<Index>(d.slot.inputs[grad].shape.size(), at(0)) : coordinates;
        return e.widen(io.read(grad, gradCoords), d.slot.inputs[grad].type);
      };
      // scaleByPrefix is the CUMPROD_BP plan's own final multiply by P (the
      // preceding plain MUL/SERIAL-or-tiled step's output, addressed by the
      // SAME flat row*count+q offset every scratch read in this function
      // uses); the CUMPROD_BP_SCAN plan allocates no P scratch and stores
      // S itself instead -- see ScanContract.h's ScanExpansion docs.
      const ExprGraph scaleByPrefix = scan_stage::scaleByPrefixGraph();
      // cumprodBpScan (helpers/cpu/prefix.cpp) runs S[last]=g'[last],
      // S[k]=g'[k]+x[next]*S[next], where `next` is the position this same
      // reverse walk visited ONE ROUND AGO: the multiplier is last round's
      // own x (and, when exclusive, g' is also read from last round's
      // position -- prefix.cpp's `nextE`), never this round's freshly
      // loaded x/g. Carry (prevA=x[next], prevG=g'[next], prevS=S[next]) so
      // every round combines against the PREVIOUS round's data. The old
      // 2-wide (A, B) carry fed this round's own freshly loaded `a` into
      // combineB instead of the carried one, computing S[k]=g'[k]+x[k]*S[next]
      // (wrong operand); seeded with accB=identity=0, the first round of that
      // formula reduces to a bare S[k]=g'[k] pass-through, matching the
      // reported MISMATCH (lane bit-identical to the upstream gradient).
      // The fourth carry is 0 in the first round and 1 after it: the first position has no
      // predecessor, and combineBWhere then yields g' itself (cumprodBpScan's `sHere = gPrime`).
      e.loop(g.count,
             {e.fill({}, affine.start), e.fill({}, affine.startB), e.fill({}, affine.startB), e.fill({}, 0.0)},
             [&](const std::vector<Value>& state, const Value& ordinal) {
        const Index q = physical(LaneIndexBridge<Lane>::index(lane, ordinal));
        const Value freshA = load(io.row(), q);  // load-before-store for in-place/exclusive
        const Value freshG = loadGrad(q);
        const Value prevA = state[0], prevG = state[1], prevS = state[2], hasPrev = state[3];
        const Value gPrime = step.exclusive ? prevG : freshG;
        const Value s = e.map(affine.combineBWhere, {prevA, prevS, prevA, gPrime, hasPrev}, {});
        if (plan.scratch[0] >= 0) {
          const Value prefix = scratchLoad(0, plus(mul(io.row(), at(g.count)), q), c.heldType);
          // Native cumprod_bp materializes S as an array of its held dtype (cumprodBpScan's
          // z[...] = static_cast<T>(sHere); only the carried sNext stays AccT) and
          // multiplies P*S in that dtype, so S rounds to it BEFORE the multiply. Without
          // this a HALF/BFLOAT16 row rounds the float product once where native rounds S,
          // then the product.
          const Value storedS = e.widen(e.narrow(s, c.heldType), c.heldType);
          store(io.row(), q, e.map(scaleByPrefix, {storedS, prefix}, {}));
        } else {
          store(io.row(), q, s);
        }
        return std::vector<Value>{freshA, freshG, s, e.fill({}, 1.0)};
      });
    } else if (step.phase == scan_stage::MULTIPLY || step.phase == scan_stage::DIVIDE) {
      const Index row = div(io.row(), g.count), q = rem(io.row(), g.count);
      Value value;
      ExprGraph math;
      if (step.phase == scan_stage::MULTIPLY) {
        const auto coordinates = row_dispatch::foldCoordinates(c.inputShape, g.axes, row, q, io);
        const int grad = dispatchInputOf(d, c.gradSrc);
        std::vector<Index> gradCoords = c.gradIsScalarBroadcast ? std::vector<Index>(d.slot.inputs[grad].shape.size(), at(0)) : coordinates;
        math.setRoot(math.binary(ExprOp::MUL, math.input(0), math.input(1)));
        const Value upstream = e.widen(io.read(grad, gradCoords), d.slot.inputs[grad].type);
        value = e.map(math, c.gradIsScalarBroadcast ? std::vector<Value>{load(row, q), upstream} :
                                                    std::vector<Value>{upstream, load(row, q)}, {});
      } else {
        math.setRoot(math.binary(ExprOp::DIV, math.input(1), math.input(0)));
        value = e.map(math, {load(row, q), scratchLoad(2, io.row(), c.outputType)}, {});
      }
      store(row, q, value);
    } else if (step.phase == scan_stage::SEGMENTS) {
      const LongType threads = plan.block.threads, items = plan.block.itemsPerThread;
      const Index tid = rem(io.row(), threads), tile = div(io.row(), threads);
      const Index row = div(tile, plan.tiles), tileInRow = rem(tile, plan.tiles);
      const Index start = plus(mul(tileInRow, at(plan.block.tileSize)), mul(tid, at(items)));
      const auto state = e.loop(items, {identity()}, [&](const std::vector<Value>& carried, const Value& ordinal) {
        const Index k = LaneIndexBridge<Lane>::index(lane, ordinal), q = plus(start, k);
        const auto input = when(predicate(q, at(g.count)), identity(), [&]() { return load(row, physical(q)); });
        const auto value = combine(carried[0], input);
        scratchStore(3, plus(mul(tile, at(plan.block.tileSize)), plus(mul(tid, at(items)), k)), value, g.accumulator);
        return std::vector<Value>{value};
      });
      scratchStore(4, io.row(), state.front(), g.accumulator);
    } else if (step.phase == scan_stage::TOTALS) {
      const Index tid = rem(io.row(), plan.block.threads);
      const Value own = scratchLoad(step.totalsIn, io.row(), g.accumulator);
      const Value result = when(predicate(at(step.shift - 1), tid), own, [&]() {
        return combine(scratchLoad(step.totalsIn, io.subtract(io.row(), at(step.shift)), g.accumulator), own);
      });
      scratchStore(step.totalsOut, io.row(), result, g.accumulator);
    } else {
      const LongType tileSize = plan.block.tileSize, threads = plan.block.threads, items = plan.block.itemsPerThread;
      const Index row = div(io.row(), g.count), q = rem(io.row(), g.count);
      // Match native helpers/cuda/prefix.cu:171-178 directly: keep `q` unshifted so
      // exclusive scans associate `(carry + totals[segment - 1]) + prefix[inTile - 1]`
      // (and `base` directly when `k == 0`, e.g. `items == 1`), rather than shifting
      // `q` to `q - 1` which crosses a segment boundary with a different parenthesization.
      const Index tile = div(q, tileSize), inTile = rem(q, tileSize), segment = div(inTile, items),
                  k = rem(inTile, items);
      const Index tileBase = mul(plus(mul(row, at(plan.tiles)), tile), at(threads));
      const auto carry = e.loop(plan.tiles, {identity()}, [&](const std::vector<Value>& state, const Value& ordinal) {
        const Index t = LaneIndexBridge<Lane>::index(lane, ordinal);
        return std::vector<Value>{when(predicate(t, tile), state[0], [&]() {
          return combine(state[0], scratchLoad(step.totalsIn,
              plus(mul(plus(mul(row, at(plan.tiles)), t), at(threads)), at(threads - 1)), g.accumulator));
        })};
      }).front();
      const Value base = when(predicate(at(0), segment), carry, [&]() {
        return combine(carry, scratchLoad(step.totalsIn, plus(tileBase, io.subtract(segment, at(1))), g.accumulator));
      });
      const Index tileElemBase = mul(plus(mul(row, at(plan.tiles)), tile), at(tileSize));
      Value value;
      if (!step.exclusive) {
        const Value prefix = scratchLoad(3, plus(tileElemBase, inTile), g.accumulator);
        value = combine(base, prefix);
      } else if (items == 1) {
        value = base;
      } else {
        value = when(predicate(at(0), k), base, [&]() {
          return combine(base, scratchLoad(3, plus(tileElemBase, io.subtract(inTile, at(1))), g.accumulator));
        });
      }
      store(row, physical(q), value);
    }
    }, epilogue);
  }
}
} }
#endif
