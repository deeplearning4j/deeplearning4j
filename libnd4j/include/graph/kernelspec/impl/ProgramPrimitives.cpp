/* SPDX-License-Identifier: Apache-2.0 */

// The program-primitive table (ProgramPrimitives.h): per (RowProgramKind, presentation), the TensorOp
// tokens a program needs from a backend lane, as DATA, plus the pure function that says which named
// conditions hold for a built dispatch. STAGE 0: nothing here is consulted by an admission template.
//
// Every token below TRANSCRIBES an admission check and cites file:line for it; none is declared
// because a probe happened to observe it. Paths are relative to libnd4j/include/graph/kernelspec/:
//   RDT = RowDispatchTemplates.h, KT = KernelTemplates.h, IWH = IndexedWriteStageHooks.h,
//   IWH.cpp = impl/IndexedWriteStageHooks.cpp, RDS = impl/RowDispatchStages.cpp,
//   SSH = ScanStageHooks.h, CSH = CarriedStageHooks.h, CSH.cpp = impl/CarriedStageHooks.cpp,
//   SCH = ShapeConstantStageHooks.h, SCH.cpp = impl/ShapeConstantStageHooks.cpp,
//   KCH = KvCacheStageHooks.h, KPT = KvCachePositionTemplates.h, PKH = PagedKvAppendStageHooks.h,
//   VMH = VisionEmbeddingMergeStageHooks.h, TSH = TadSlotMoveStageHooks.h, ICH = IndependentCopyStageHooks.h,
//   USH = UpdaterStageHooks.h, OUC = OptimizerUpdaterContract.h, STH = SpatialTransformStageHooks.h,
//   STH.cpp = impl/SpatialTransformStageHooks.cpp, DRT = DenseRecurrenceTemplates.h, SCT = ScanTemplates.h,
//   TCR = TensorizedCarriedRegion.h.
// Facts every entry relies on (read, not assumed):
//   - requireTokens(ops) = per-op legality(op) plus "must be EMIT" for every op that is not REDUCE,
//     CONTRACT or a structurally expandable READ / OFFSET / BELOW (KT:3044-3057); legality(op) of a
//     REJECTed op declines, which is why a token the admission code names is "required".
//   - conversionRejection / coversType read coverage lists, never a token's mode (KT:1350-1353,
//     1403-1420), so a (from, to) conversion check adds no token.
//   - admission on the TRANSLATED route only: a row whose API mapping resolves is admitted with no
//     token check at all (RDT:1809-1812). The table says nothing about the mapped route.
//   - probeRowEmission (RDT:1872) runs a lane's real emission after the checks below; a token only
//     that dry run reaches is not in this table (UNKNOWN: whether any declared kind has one).

#include <graph/kernelspec/ProgramPrimitives.h>

#include <execution/Threads.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/LossReductionContract.h>
#include <graph/kernelspec/MapTemplates.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <graph/kernelspec/NormContract.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <graph/kernelspec/ScanBlock.h>
#include <graph/reference/ReferenceKernelLane.h>

#include <algorithm>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

constexpr int kFirstProgramKind = static_cast<int>(RowProgramKind::MAP);
constexpr int kProgramKindCount = kRowProgramKindCount - kFirstProgramKind;

// Both presentations undeclared, one reason (no spaces: it is printed as the last field of a line).
#define PP_UNDECLARED(KIND, REASON)                                       \
  {KIND, W, false, REASON, {}, {}, {}, false, {}, ""}, {                  \
    KIND, P, false, REASON, {}, {}, {}, false, {}, ""                     \
  }

// The six position kinds share one admission function (admitPosition) for BOTH presentations: the
// hasPositionProgram branch of admitStage (RDT:1614) precedes every whole / position distinction and
// dispatchStages builds one stage per output before its whole-space branch (RDS:273-283).
//   OFFSET, BROADCAST, NARROW   requireTokens, RDT:836-837 (unconditional once p.supported())
//   TAKE     RDT:838-839   !p.reads.empty() || !p.controls.empty() || !p.bodyControls.empty() || p.fill.kind == OPERAND
//   SELECT   RDT:840-842   p.movement && some read owns >= 0
//   FILL     RDT:843-844   p.fill.kind != NONE
//   WIDEN    RDT:891-893   !p.movement && !p.body.empty()
// (OFFSET's own admitOffset, RDT:903-909, requires only OFFSET again; its expansion is the lane's.)
#define PP_POSITION_KIND(KIND)                                                                                 \
  {KIND,                                                                                                       \
   W,                                                                                                          \
   true,                                                                                                       \
   "",                                                                                                         \
   {T::OFFSET, T::BROADCAST, T::NARROW},                                                                       \
   {},                                                                                                         \
   {},                                                                                                         \
   false,                                                                                                      \
   {{{C::POSITION_READS_CONTROLS_OR_FILL_OPERAND}, {T::TAKE}, {}, {}},                                         \
    {{C::POSITION_SELECTS_OWNED_READ}, {T::SELECT}, {}, {}},                                                   \
    {{C::POSITION_FILLS}, {T::FILL}, {}, {}},                                                                  \
    {{C::POSITION_BODY_WITHOUT_MOVEMENT}, {T::WIDEN}, {}, {}}},                                                \
   "RDT:832-919 admitPosition (836-844, 891-893); RDT:1614; RDS:273-283"},                                      \
  {                                                                                                            \
    KIND, P, true, "", {T::OFFSET, T::BROADCAST, T::NARROW}, {}, {}, false,                                    \
        {{{C::POSITION_READS_CONTROLS_OR_FILL_OPERAND}, {T::TAKE}, {}, {}},                                    \
         {{C::POSITION_SELECTS_OWNED_READ}, {T::SELECT}, {}, {}},                                              \
         {{C::POSITION_FILLS}, {T::FILL}, {}, {}},                                                             \
         {{C::POSITION_BODY_WITHOUT_MOVEMENT}, {T::WIDEN}, {}, {}}},                                           \
        "RDT:832-919 admitPosition (836-844, 891-893); RDT:1614; RDS:273-283"                                  \
  }

std::vector<ProgramPrimitiveEntry> buildProgramPrimitiveTable() {
  using T = TensorOp;
  using C = ProgramCondition;
  using K = RowProgramKind;
  constexpr ProgramLanePresentation W = ProgramLanePresentation::WHOLE;
  constexpr ProgramLanePresentation P = ProgramLanePresentation::POSITION;

  // One block per kind, in RowProgramKind ordinal order (MAP .. PAGED_KV_APPEND), WHOLE then POSITION.
  std::vector<ProgramPrimitiveEntry> table = {
      // ── MAP ─────────────────────────────────────────────────────────────────────────────────────
      // MAP admits through four forms of MapTemplates.h, all reached from admitStage's MAP case
      // (RDT:1618-1643). A plan the invocation or the plan itself rejects declines before any token
      // (MapTemplates.h:442-443, 510-511, 543-544): programConditionsOf then holds no condition and the
      // entry has no base tokens, so an unadmitted plan asks nothing.
      //
      // INDEX READ (plan.indexRead.present: one non-summed output, KernelExprEmitter.cpp:1914-1917):
      // admitIndexRead (MapTemplates.h:169-190) on BOTH presentations -- the whole branch returns it at
      // :444, the positions branch at :512 -- and it never reaches admitBody:
      //   allZero                                  FILL, NARROW             :171
      //   otherwise                                OFFSET, TAKE, BROADCAST  :172-173
      //     idStream >= 0                          WIDEN                    :174-175
      //     tableStreams.size() > 1 || !clamp      SELECT                   :176-177
      //     !clamp                                 FILL, NARROW             :178-179
      //   (admitOffset, :182-186, asks OFFSET again; an expanded OFFSET's primitives are the lane's.)
      // BODY MAP: admitBody (MapTemplates.h:235-315): requireTokens {reads, WIDEN, BROADCAST} :245; FILL
      // when some input is a bound tArg :246 (fills, :239-240); NARROW when some input is read via the
      // output or some output is not boolean :247 (narrows, :241-244). `only` is -1 on the whole stage and
      // on the positions stage, so narrows ranges over EVERY output; a fold stage passes its own output and
      // asks NARROW in its fixed ten-token list anyway, so the one condition serves both. The conversion
      // pairs :277-292, prefixRejection :255-266 and checkExprLane (no TensorOp, KernelExprEmitter.h:1951)
      // are coverage / expression checks, not tokens.
      // WHOLE (admitKernelExprMap with wholeSpace = true, RDT:1619-1637; one stage, RDS:506): reads = READ.
      //   a summed output     RESHAPE  :455 (a summed output with no axis only reshapes, :456)
      //   a fold output (summed with sumAxes)   admitPresentedFold(SUM) :465-468:
      //     KT:3797 legality(REDUCE, SUM, accumulator) first: REDUCE. A lane that does not expand REDUCE
      //     returns at KT:3805 (foldCarrierRejection is coverage): no further token. An expanding lane runs
      //     admitPasses({SUM pass}) KT:3822 (REDUCE again; a SUM asks no more) and admitGeometry KT:3823:
      //     FILL, BROADCAST KT:3703; PAD when the extent is not what the fold pads to KT:3721-3724;
      //     RESHAPE, HALVES, SELECT, BELOW KT:3730. count == extent, so the padded-axis rule KT:3735 never
      //     fires for a presented fold.
      // POSITION (RDT:1638-1642): stage list RDS:510-527 and MapTemplates.h:146-164 (the same list on both
      // fold-order families): a POSITIONS stage when outputs is empty or some output is not a fold, then
      // one fold stage per fold output (a GRID fold's publish and merge stages ask the same).
      //   positions stage  admitKernelExprMapPositions :509-514 -> admitBody(READ): READ, WIDEN, BROADCAST
      //   fold stage       admitKernelExprMapFold :541-560: the lane must EXPAND REDUCE (:548-549, a
      //     prerequisite of the lane's token mode: requiresLane {REDUCE_EXPANDED} on the MAP_FOLDS_OUTPUT block);
      //     admitBody(CHUNK, k) :553: CHUNK, WIDEN, BROADCAST (+FILL, NARROW); admitPasses ({SUM}) :555: REDUCE;
      //     the fixed ten-token list :557-559. REDUCE is not conditioned on the lane here: REDUCE_EXPANDED is a
      //     precondition of this stage, never a variant.
      {K::MAP,
       W,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::MAP_INDEX_READ_ALL_ZERO}, {T::FILL, T::NARROW}, {}, {}},
        {{C::MAP_INDEX_READ_ADDRESSED}, {T::OFFSET, T::TAKE, T::BROADCAST}, {}, {}},
        {{C::MAP_INDEX_READ_ID_STREAM}, {T::WIDEN}, {}, {}},
        {{C::MAP_INDEX_READ_SELECTS}, {T::SELECT}, {}, {}},
        {{C::MAP_INDEX_READ_UNCLAMPED}, {T::FILL, T::NARROW}, {}, {}},
        {{C::MAP_BODY_PROGRAM}, {T::READ, T::WIDEN, T::BROADCAST}, {}, {}},
        {{C::MAP_BOUND_INPUT}, {T::FILL}, {}, {}},
        {{C::MAP_NARROWS_STORAGE}, {T::NARROW}, {}, {}},
        {{C::MAP_SUMS_OUTPUT}, {T::RESHAPE}, {}, {}},
        {{C::MAP_FOLDS_OUTPUT}, {T::REDUCE}, {}, {}},
        {{C::MAP_FOLDS_OUTPUT, C::REDUCE_EXPANDED}, {T::FILL, T::BROADCAST, T::RESHAPE, T::HALVES, T::SELECT, T::BELOW}, {}, {}},
        {{C::PRESENTED_FOLD_EXTENT_NOT_POWER_OF_TWO, C::REDUCE_EXPANDED}, {T::PAD}, {}, {}}},
       "RDT:1618-1637; RDS:506; MapTemplates.h:169-190 admitIndexRead (171-179), 235-247 admitBody (245-247), "
       "440-473 admitKernelExprMap (444, 455, 465-468); KT:3792-3825 admitPresentedFold (3797, 3805, 3822-3823); "
       "KT:3675-3738 admitGeometry (3703, 3721-3724, 3730); KT:3510 admitPasses (3513)"},
      //     chunk guard   admitKernelExprMapFold declines an order of more than one chunk (hostMapOrder, host fold
      //     order only, for an output that sums every axis) on a lane without LANE_CHUNKED_FOLD, after the
      //     expanded-REDUCE check: MAP_FOLD_CAN_CHUNK (the machine-independent bound) and
      //     FOLD_ORDER_CHUNKED_FOR_CALL (the call's own order, dispatchFoldOrderChunked). The whole presentation
      //     (admitKernelExprMap) has no guard.
      {K::MAP,
       P,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::MAP_INDEX_READ_ALL_ZERO}, {T::FILL, T::NARROW}, {}, {}},
        {{C::MAP_INDEX_READ_ADDRESSED}, {T::OFFSET, T::TAKE, T::BROADCAST}, {}, {}},
        {{C::MAP_INDEX_READ_ID_STREAM}, {T::WIDEN}, {}, {}},
        {{C::MAP_INDEX_READ_SELECTS}, {T::SELECT}, {}, {}},
        {{C::MAP_INDEX_READ_UNCLAMPED}, {T::FILL, T::NARROW}, {}, {}},
        {{C::MAP_POSITIONS_STAGE}, {T::READ, T::WIDEN, T::BROADCAST}, {}, {}},
        {{C::MAP_BOUND_INPUT}, {T::FILL}, {}, {}},
        {{C::MAP_NARROWS_STORAGE}, {T::NARROW}, {}, {}},
        {{C::MAP_FOLDS_OUTPUT},
         {T::REDUCE, T::CHUNK, T::LOOP, T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::RESHAPE, T::HALVES,
          T::SELECT, T::BELOW},
         {},
         {},
         false,
         {},
         {C::REDUCE_EXPANDED}},
        {{C::MAP_FOLD_CAN_CHUNK, C::LANE_FOLD_ORDER_HOST_CHUNKS, C::REDUCE_EXPANDED, C::FOLD_ORDER_CHUNKED_FOR_CALL},
         {},
         {},
         {},
         false,
         {},
         {C::LANE_CHUNKED_FOLD}}},
       "RowDispatchTemplates.h admitDispatch (the MAP case, the non-whole branch); RowDispatchStages.cpp stage plan "
       "for MAP; MapTemplates.h admitIndexRead, admitBody, admitKernelExprMapPositions, admitKernelExprMapFold "
       "(the expanded-REDUCE test, the order test, the chunk guard, admitBody(CHUNK), admitPasses({SUM}), the "
       "ten-token list); KT admitPasses; RowDispatchStages.cpp hostMapOrder, dispatchFoldOrder (MAP); "
       "KT LaneChunkedFold"},

      // ── CAST ────────────────────────────────────────────────────────────────────────────────────
      // RDT:1644-1659. Per cast pair: NARROW legality iff the pair's step is NARROW (1651-1652, the
      // (from, to) check at 1652-1653 is coverage, not a token); RESHAPE legality iff the lane is
      // whole-space (1657). One positions stage over the largest pair (RDS:580-588), one stage whole.
      {K::CAST,
       W,
       true,
       "",
       {T::RESHAPE},
       {},
       {},
       false,
       {{{C::CAST_NARROWS}, {T::NARROW}, {}, {}}},
       "RDT:1644-1659 (NARROW 1651-1652; RESHAPE 1657 whole only); RDS:580-588"},
      {K::CAST,
       P,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::CAST_NARROWS}, {T::NARROW}, {}, {}}},
       "RDT:1644-1659 (NARROW 1651-1652; no RESHAPE on a position lane); RDS:580-588"},

      // ── REDUCE ──────────────────────────────────────────────────────────────────────────────────
      // A wired-empty-axes identity output admits with NO token check (RDT:1682, KT:5575), so the
      // fold's tokens sit under REDUCE_FOLDS (some output folds), never in the base.
      //
      // WHOLE (admitReduce, RDT:1690; one stage per output, RDS:500-504):
      //   REDUCE            admitPasses legality(REDUCE) KT:3513
      //   FILL, BROADCAST   admitGeometry KT:3703
      //   WIDEN, NARROW, RESHAPE   KT:5621 (unconditional after the geometry)
      //   expanded REDUCE:  RESHAPE (above), HALVES, SELECT, BELOW   KT:3730
      //   expanded + index-monoid pass: POSITIONS, PRECEDES, SELECT  KT:3554 (`expanded` = KT:3524)
      //   expanded + position-carrier pass: POSITIONS                KT:3589-3592 (see below)
      //   extent > count (padded): SELECT, BELOW                     KT:3735 (emitted); KT:3730 (expanded)
      //   expanded + extent not what the fold pads to: PAD           KT:3721-3724
      // Two different kinds of position pass, told apart by the pass, never by the row's expansion:
      //   - an INDEX-MONOID pass has a pass monoid for which reduceMonoidIsIndex is true (ARGMAX /
      //     ARGMIN, built by indexProgram, impl/ReduceContract.cpp:475-482). admitPasses takes its index
      //     branch first (KT:3545-3569). REDUCE_INDEX_MONOID.
      //   - a POSITION-CARRIER pass is a non-index pass with `needsReducePosition`: FIRST_MATCH /
      //     LAST_MATCH expansions (matchPositionProgram builds a plain MIN / MAX pass,
      //     impl/ReduceContract.cpp:508-535, flag at :532) and every LEGACY_REDUCE_LONG count
      //     (reduceProgramOf, impl/ReduceContract.cpp:927-942, flag at :940). admitPasses takes its
      //     `needsReducePosition` branch (KT:3570-3594), only reached when the index branch was not.
      //     REDUCE_POSITION_CARRIER. Its graphs go through admitGraph / admitPositionGraphs
      //     (KT:3552-3560, 3456-3467), which admit expression graphs only and ask no TensorOp token;
      //     the one TensorOp token the branch asks is POSITIONS, requireTokens under `expanded`
      //     (KT:3566-3569), because the fold it admits emits `e.positions(...)` (foldStep, KT:4554).
      //     That requireTokens is in the KernelTemplates.h source this table was read against; a build
      //     that lacks it does not make the probe observe POSITIONS for these rows, and the verdict is
      //     then EXTRA (reported, not failed).
      // BELOW's own admission (admitBelow, KT:3723-3731) asks BELOW again; its EXPAND structural
      // closure is the lane's. Accumulate-apart passes ask WIDEN, NARROW (KT:3532): already in the base.
      {K::REDUCE,
       W,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::REDUCE_FOLDS}, {T::REDUCE, T::FILL, T::BROADCAST, T::WIDEN, T::NARROW, T::RESHAPE}, {}, {}},
        {{C::REDUCE_FOLDS, C::REDUCE_EXPANDED}, {T::HALVES, T::SELECT, T::BELOW}, {}, {}},
        {{C::REDUCE_INDEX_MONOID, C::REDUCE_EXPANDED}, {T::POSITIONS, T::PRECEDES, T::SELECT}, {}, {}},
        {{C::REDUCE_POSITION_CARRIER, C::REDUCE_EXPANDED}, {T::POSITIONS}, {}, {}},
        {{C::REDUCE_EXTENT_PADDED}, {T::SELECT, T::BELOW}, {}, {}},
        {{C::REDUCE_EXTENT_NOT_POWER_OF_TWO, C::REDUCE_EXPANDED}, {T::PAD}, {}, {}}},
       "RDT:1680-1691; KT:3510-3671 admitPasses (3513, 3532, 3554, 3570-3594; POSITIONS for a carrier pass "
       "3589-3592, emitted at 4554); KT:3675-3738 admitGeometry (3703, 3721-3735); KT:5569-5624 admitReduce "
       "(5621); RDS:500-504"},
      // POSITION (admitStreamedReduce, RDT:1693; one stage per output, RDS:529-542). The lane must
      // EXPAND REDUCE (KT:5702-5703: a prerequisite of the lane's token mode, not a token: requiresLane
      // {REDUCE_EXPANDED} on the folding block, because an identity-only dispatch returns at RDT:1682 on every
      // lane). The power-of-two order and the block count KT:5704-5708 test are guaranteed by the producers of
      // the order (dispatchFoldOrder), so they are no lane fact. Then admitPasses (`expanded` is
      // always true here: admitReduceProgram, KT:5714-5715, passes order == nullptr, so reduceExpands
      // reduces to mode(REDUCE) == EXPAND, KT:3398-3403, which KT:5702 already required) and the fixed
      // ten-token list KT:5722-5724. Index-monoid and position-carrier passes are as in the WHOLE
      // entry. A position-carrier pass's graphs go through admitPositionGraphs (KT:3456-3467), which
      // admits expression graphs only and asks no TensorOp token; the one token its branch asks is
      // POSITIONS (KT:3566-3569, emitted at KT:4554). No admitGeometry, so no PAD and no padded-extent
      // rule.
      // The lane must also fold chunks (LANE_CHUNKED_FOLD) when a pass that is not an index pass folds an order of
      // more than one threadRange chunk: admitStreamedReduce asks it after the expanded-REDUCE check, so the block
      // names REDUCE_EXPANDED. Only the host fold order carries chunks (nativeCpuReduceOrder; nativeReduceOrder
      // never sets them), on a machine-independent bound REDUCE_CAN_CHUNK, and on the call's own order
      // (FOLD_ORDER_CHUNKED_FOR_CALL, dispatchFoldOrderChunked: the guard's exact predicate). The whole
      // presentation (admitReduce) has no chunk guard.
      {K::REDUCE,
       P,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::REDUCE_FOLDS},
         {T::REDUCE, T::CHUNK, T::LOOP, T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::RESHAPE, T::HALVES,
          T::SELECT, T::BELOW},
         {},
         {},
         false,
         {},
         {C::REDUCE_EXPANDED}},
        {{C::REDUCE_INDEX_MONOID}, {T::POSITIONS, T::PRECEDES}, {}, {}},
        {{C::REDUCE_POSITION_CARRIER}, {T::POSITIONS}, {}, {}},
        {{C::REDUCE_CAN_CHUNK, C::LANE_FOLD_ORDER_HOST_CHUNKS, C::REDUCE_EXPANDED, C::FOLD_ORDER_CHUNKED_FOR_CALL},
         {},
         {},
         {},
         false,
         {},
         {C::LANE_CHUNKED_FOLD}}},
       "RowDispatchTemplates.h admitDispatch (the REDUCE case); KT admitPasses (the legality, index and "
       "position-carrier branches: POSITIONS for a carrier pass, as emitted by the lane); KT admitStreamedReduce "
       "(the expanded-REDUCE test, the order test, the chunk guard, admitReduceProgram with no order, the "
       "ten-token list); RowDispatchStages.cpp stage plan for REDUCE; KT nativeCpuReduceOrder, passFoldOrder, "
       "LaneChunkedFold; RowDispatchStages.cpp dispatchFoldOrder (REDUCE)"},

      // ── NORM ────────────────────────────────────────────────────────────────────────────────────
      // NORM. The whole presentation is admitNorm (KT:5935-5997, RDT:1699-1709: one stage, RDS:506), the
      // position presentation admitStreamedNormPasses / admitStreamedNormParamOutput (KT:6098-6137,
      // 6179-6222, RDT:1710-1714; the main stage always exists, stage list RDS:543-558 and KT:2931-2968).
      // An unsupported contract or a program that is not ok declines before any token (KT:5939, 5905):
      // programConditionsOf then holds no condition. No NORM pass is an index or a position-carrier pass
      // (NormContract.cpp builds SUM and MAX passes and, for layer_norm_bp, one MOMENTS pass, :221;
      // needsReducePosition is set only in ReduceContract.cpp:532, 940; an index pass is declined,
      // KT:5906-5907), and a MOMENTS pass adds expression graphs only (admitPasses' coupled-pass branch asks
      // admitGraph, no TensorOp), so admitPasses asks REDUCE and, for a pass accumulating apart, WIDEN, NARROW
      // and nothing else.
      // WHOLE, in admission order:
      //   admitNormProgram -> admitPasses(passes, order)     REDUCE        KT:5916 -> KT:3513
      //   admitGeometry(passes, inputShape, axes, count)     FILL, BROADCAST KT:3703
      //     expanded: PAD when the extent is not what the fold pads to  KT:3721-3724
      //               RESHAPE, HALVES, SELECT, BELOW                      KT:3730
      //     not expanded, extent > count: SELECT, BELOW                   KT:3735
      //   WIDEN, NARROW                                                   KT:5951
      //   a parameter that needs realigning: RESHAPE                      KT:5958-5966
      //   parameter gradients stored: RESHAPE                             KT:5978
      //   each gradient with sumAxes: admitPresentedFold(SUM) KT:5992: REDUCE (already in the base) and,
      //     on an expanding lane, FILL, BROADCAST, RESHAPE, HALVES, SELECT, BELOW (all already above) and
      //     PAD when that fold's extent is not what it pads to (KT:3721-3724 through KT:3823).
      // The main-pass extent is the REDUCE entry's own check (admitGeometry), so it reuses
      // REDUCE_EXTENT_PADDED / REDUCE_EXTENT_NOT_POWER_OF_TWO; a parameter gradient's presented fold is
      // PRESENTED_FOLD_EXTENT_NOT_POWER_OF_TWO.
      // A WINDOWED normalization (NORM_WINDOWED: lrn, lrn_bp) is declined by every whole-space lane, before any token
      // (admitNorm, first statement after supported()): it folds each position's own clipped window, and a lane that
      // presents the operand whole reaches that window only through a clipped, zero-filled shift of a presented value
      // along the normalized axis (ExprOp::INPUT_SHIFTED wraps modulo the extent). U26 unit 2: a lane whose whole-space
      // NORM lowerings are implemented (LANE_WHOLE_SPACE_NORM_READY) lifts the decline and must then emit
      // TensorOp::WINDOW and TensorOp::TREE_FOLD (KT admitNorm's requireTokens).
      // A ROW-STATISTICS normalization (NORM_ROW_STATISTICS: distillation_kl_loss) is declined by every whole-space lane
      // the same way, right after the windowed decline (admitNorm): it folds each row's statistics through a declared
      // {lanes, group} class tree, reads one data-chosen class per row, and folds the rows' kept statistics through a
      // second declared tree, and a lane that presents the operands whole has neither a token that folds a presented
      // value through a declared tree nor one that gathers a presented value at a per-row data-dependent position.
      // The same lane fact lifts it, and the lifted lane must emit TensorOp::TREE_FOLD, TensorOp::GATHER_ROW and
      // TensorOp::CLASS_POSITION.
      {K::NORM,
       W,
       true,
       "",
       {T::REDUCE, T::FILL, T::BROADCAST, T::WIDEN, T::NARROW},
       {},
       {},
       false,
       {{{C::REDUCE_EXPANDED}, {T::RESHAPE, T::HALVES, T::SELECT, T::BELOW}, {}, {}},
        {{C::REDUCE_EXTENT_PADDED}, {T::SELECT, T::BELOW}, {}, {}},
        {{C::REDUCE_EXTENT_NOT_POWER_OF_TWO, C::REDUCE_EXPANDED}, {T::PAD}, {}, {}},
        {{C::NORM_PARAM_REALIGNED}, {T::RESHAPE}, {}, {}},
        {{C::NORM_PARAM_GRADIENTS}, {T::RESHAPE}, {}, {}},
        {{C::PRESENTED_FOLD_EXTENT_NOT_POWER_OF_TWO, C::REDUCE_EXPANDED}, {T::PAD}, {}, {}},
        {{C::NORM_WINDOWED},
         {T::WINDOW, T::TREE_FOLD},
         {},
         {},
         true,
         {C::LANE_WHOLE_SPACE_NORM_READY},
         {}},
        {{C::NORM_ROW_STATISTICS},
         {T::TREE_FOLD, T::GATHER_ROW, T::CLASS_POSITION},
         {},
         {},
         true,
         {C::LANE_WHOLE_SPACE_NORM_READY},
         {}}},
       "RDT:1695-1709; RDS:506; KT:5900-5930 admitNormProgram (5916), 5935-5997 admitNorm (5948, 5951, 5958-5966, "
       "5974-5992); KT:3510 admitPasses (3513); KT:3675-3738 admitGeometry (3703, 3721-3735); KT:3792-3825 "
       "admitPresentedFold; KT admitNorm (the windowed and the row-statistics declines)"},
      // POSITION: the lane must EXPAND REDUCE (KT:6102-6103 main stage, 6183-6184 each gradient stage: a
      // prerequisite of the lane's token mode; the main stage always exists, so it is the entry's requiresLane)
      // and takes the passes with order == nullptr (KT:6127, 6209), so `expanded` in admitPasses is always true.
      // Every stage asks REDUCE (KT:3513 through admitNormProgram, or admitPasses({SUM}) KT:6214) and the same
      // fixed ten-token list (KT:6134-6136 main stage, 6219-6221 each gradient stage), so there is no variant.
      // The lane must also fold chunks (LANE_CHUNKED_FOLD) where the stage's order carries more than one: both
      // stages decline such an order on a lane with neither a parallelChunks hook nor kFoldsChunksInProgram
      // (admitStreamedNormPasses, admitStreamedNormParamOutput: `order.chunks > 1 && !LaneHasParallelChunks &&
      // !LaneFoldsChunksInProgram`). Which orders carry chunks (dispatchFoldOrder's NORM case,
      // RowDispatchStages.cpp):
      //   main stage        only in the host fold order (nativeCpuNormOrder), for a row with no native row
      //                     kernel that normalizes every axis, when the host resolves more than one thread for
      //                     the count. The thread count is the host's, so the block is keyed on the
      //                     machine-independent bound NORM_MAIN_CAN_CHUNK (some host chunks it) and on
      //                     LANE_FOLD_ORDER_HOST_CHUNKS: it declines a lane without the capability also on a
      //                     one-thread host, where one chunk would have been admitted. The device order
      //                     (nativeNormOrder -> nativeOrderOf) never carries chunks.
      //   gradient stages   on either fold order, for a row with a native row kernel (nativeNormParamOrder:
      //                     layerNormParamChunks of the summed positions, no host read; a composite row folds
      //                     the generic reduce engine's unchunked order): NORM_PARAM_CAN_CHUNK, exact.
      // Both blocks also name FOLD_ORDER_CHUNKED_FOR_CALL (dispatchFoldOrderChunked: some stage of the call
      // folds a chunked order), so a block declines exactly the calls admission declines; the bounds stay for
      // the coverage reader, which takes the per-call fact as CONDITIONAL.
      // A WINDOWED normalization (NORM_WINDOWED: lrn, lrn_bp) runs the two window stages normStagesOf plans, and
      // admitNormWindowStage admits each: the EXPAND test and admitNormProgram with no order and the same ten-token list
      // as the row fold (so no token variant), over a fold in the serial order {1, 1, 1, 0} (nativeNormOrder), which
      // carries no chunk (the two chunk blocks above are never stated for it: conditionsOfNorm), after the one lane
      // fact the stage adds: the exact scalar index/value bridge the clipped tap count crosses to BELOW's bound by
      // (LaneIndexBridge; a lane without it declines every windowed dispatch, before any other question).
      // A ROW-STATISTICS normalization (NORM_ROW_STATISTICS: distillation_kl_loss and its gradient) runs the stages
      // normStagesOf plans -- the loss's two: each row's statistics, then the fold of those statistics across the rows;
      // the gradient's one: each row's statistics read back at every element -- and admitNormRowStatistics admits
      // them: the EXPAND test, the declared block trees (nativeNormOrder, and for the loss nativeNormRowsOrder: one
      // block, no chunk, so the two chunk blocks above are never stated for it: conditionsOfNorm), admitNormProgram
      // with no order (the statistics' passes, the gathered row term and rows epilogue, or the student's epilogue and
      // the teacher's gradient), the loss's rows fold's one-term SUM, and the same ten-token list as the row fold (so
      // no token variant). Only the hard-label class position (NORM_ROW_STATISTICS_GATHERS: the labels are wired) adds
      // a lane fact, after those: the exact scalar index/value bridge it crosses by (LaneIndexBridge) -- to an
      // address (the loss's gathered term) or to a value (the gradient's position input).
      {K::NORM,
       P,
       true,
       "",
       {T::REDUCE, T::CHUNK, T::LOOP, T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::RESHAPE, T::HALVES, T::SELECT,
        T::BELOW},
       {},
       {},
       false,
       {{{C::NORM_MAIN_CAN_CHUNK, C::LANE_FOLD_ORDER_HOST_CHUNKS, C::FOLD_ORDER_CHUNKED_FOR_CALL},
         {},
         {},
         {},
         false,
         {},
         {C::LANE_CHUNKED_FOLD}},
        {{C::NORM_PARAM_CAN_CHUNK, C::FOLD_ORDER_CHUNKED_FOR_CALL}, {}, {}, {}, false, {}, {C::LANE_CHUNKED_FOLD}},
        {{C::NORM_WINDOWED}, {}, {}, {}, false, {}, {C::LANE_INDEX_BRIDGE}},
        {{C::NORM_ROW_STATISTICS_GATHERS}, {}, {}, {}, false, {}, {C::LANE_INDEX_BRIDGE}}},
       "RDT:1710-1714; RDS:510-558; KT:2931-2968 normStagesOf; KT:5900-5930 admitNormProgram; KT "
       "admitStreamedNormPasses (the EXPAND test, the chunk guard, admitNormProgram with no order, the ten-token "
       "list); KT admitStreamedNormParamOutput (the same four); KT nativeCpuNormOrder, nativeNormParamOrder; "
       "RowDispatchStages.cpp dispatchFoldOrder (NORM); KT LaneHasParallelChunks, LaneFoldsChunksInProgram; "
       "NormStageTemplates.h admitNormWindowStage (the bridge, the EXPAND test, admitNormProgram, the ten-token list); "
       "NormStageTemplates.h admitNormRowStatistics (the EXPAND test, the two orders, admitNormProgram, the rows fold's "
       "SUM, the gather's bridge and conversions, the ten-token list)",
       false,
       {},
       {C::REDUCE_EXPANDED}},
      // ── LOSS_REDUCTION ──────────────────────────────────────────────────────────────────────────
      // LOSS_REDUCTION is a hook-dispatched family (RDT:1764-1766 visitFamilyKind -> admitFamilyStage,
      // LossStageHooks.h:118-187; stage list familyStages :54-107). A loss or loss program that is not
      // supported declines before any token (:57-60): programConditionsOf then holds no condition.
      // Every stage on both presentations first asks requireTokens {WIDEN, NARROW, FILL, BROADCAST, RESHAPE}
      // (:121-122); the conversion pairs :129-133 are coverage; admitGraph over each output (:152-156) asks
      // no TensorOp.
      //   passes non-empty   admitPasses(passes, 2) :134-137 -> legality(REDUCE) KT:3513 (the passes are
      //                      SUM passes only, LossReductionContract.cpp:546-754: no index / carrier pass,
      //                      no accumulator apart, so nothing else)
      // WHOLE (one stage, :61-64): after the outputs, :163-176:
      //   passes non-empty   admitGeometry(passes, dataShape, every axis, count, order) :170-172:
      //                      FILL, BROADCAST (in the base); expanded: PAD when the extent is not what the
      //                      fold pads to, RESHAPE (base), HALVES, SELECT, BELOW; not expanded and extent >
      //                      count: SELECT, BELOW (KT:3703, 3721-3735)
      //   an output summed to the weights shape   admitPasses({SUM}, 1) :173-175: REDUCE (even with no pass)
      // POSITION (stages: the pass fold stage 0 only when there are passes, then one stage per output):
      //   stage 0   admitStreamedLossReduction :178-179 (KT:6481-6529): the lane must EXPAND REDUCE (:6484,
      //             requiresLane {REDUCE_EXPANDED} on the LOSS_PASSES block); the fixed ten-token list :6526-6528
      //   an output summed to the weights shape   admitLossBroadcastSegmentFold :180-184 (KT:6418-6430):
      //             EXPAND REDUCE (:6421, the same prerequisite on its block), the same ten-token list :6427-6429
      //   A loss dispatch with neither reaches neither site (:86-91, :185) and needs no lane fact.
      //   every other output stage returns "" :185 after the preamble above.
      //   chunk guard on stage 0: admitStreamedLossReduction declines an order of more than one chunk
      //             (nativeCpuLossOrder, host fold order only) on a lane without LANE_CHUNKED_FOLD, after the
      //             expanded-REDUCE check: LOSS_CAN_CHUNK (the machine-independent bound a coverage reader keeps)
      //             with FOLD_ORDER_CHUNKED_FOR_CALL (the call's own order, dispatchFoldOrderChunked). The whole
      //             presentation has no guard.
      {K::LOSS_REDUCTION,
       W,
       true,
       "",
       {T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::RESHAPE},
       {},
       {},
       false,
       {{{C::LOSS_PASSES}, {T::REDUCE}, {}, {}},
        {{C::LOSS_SUMS_TO_WEIGHTS_SHAPE}, {T::REDUCE}, {}, {}},
        {{C::LOSS_PASSES, C::REDUCE_EXPANDED}, {T::HALVES, T::SELECT, T::BELOW}, {}, {}},
        {{C::LOSS_PASSES, C::REDUCE_EXTENT_PADDED}, {T::SELECT, T::BELOW}, {}, {}},
        {{C::LOSS_PASSES, C::REDUCE_EXPANDED, C::REDUCE_EXTENT_NOT_POWER_OF_TWO}, {T::PAD}, {}, {}}},
       "RDT:1764-1766; LossStageHooks.h:54-64, 118-187 (121-122, 134-137, 163-176); KT:3510 admitPasses (3513); "
       "KT:3675-3738 admitGeometry (3703, 3721-3735)"},
      {K::LOSS_REDUCTION,
       P,
       true,
       "",
       {T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::RESHAPE},
       {},
       {},
       false,
       {{{C::LOSS_PASSES},
         {T::REDUCE, T::CHUNK, T::LOOP, T::HALVES, T::SELECT, T::BELOW},
         {},
         {},
         false,
         {},
         {C::REDUCE_EXPANDED}},
        {{C::LOSS_CAN_CHUNK, C::LANE_FOLD_ORDER_HOST_CHUNKS, C::REDUCE_EXPANDED, C::FOLD_ORDER_CHUNKED_FOR_CALL}, {}, {},
         {}, false, {}, {C::LANE_CHUNKED_FOLD}},
        {{C::LOSS_SUMS_TO_WEIGHTS_SHAPE},
         {T::REDUCE, T::CHUNK, T::LOOP, T::HALVES, T::SELECT, T::BELOW},
         {},
         {},
         false,
         {},
         {C::REDUCE_EXPANDED}}},
       "LossStageHooks.h familyStages, admitFamilyStage (the token preamble, admitPasses, the non-whole-space "
       "branch); KT admitLossBroadcastSegmentFold (the expanded-REDUCE test, the ten-token list); KT "
       "admitStreamedLossReduction (the expanded-REDUCE test, the chunk guard, the ten-token list); KT "
       "nativeCpuLossOrder; RowDispatchStages.cpp dispatchFoldOrder (LOSS_REDUCTION); KT LaneChunkedFold"},
      // ── MATMUL ──────────────────────────────────────────────────────────────────────────────────
      // Translated route only, as for every entry: no API mapping resolves for any contraction region,
      // static presentation or staged part (mappedCall RDT:1573 and 1794, resolveStaticPresentation
      // RDT:583-595, contractRegions RDT:1728); a lane whose mapping resolves is admitted with no token
      // check (RDT:1809-1812). Both presentations share admitStage's MATMUL case (RDT:1716-1761).
      //
      // An unstaged dispatch whose addressing the contraction does not support (`!a.supported()`; its unstaged
      // source is RowDispatchSelect.cpp:1488) is declined on EVERY lane before any token (RDT:1717-1718). That
      // is a DECLINE known from the dispatch, not an empty token set: it holds DISPATCH_DECLINED (the general ROW
      // condition: the dispatch's own contract, plan or program carries a reason) and programTokens answers
      // *declared == false for it, only because the table has no decline outcome yet. The join must read it as
      // NOT covered on any lane, never as unknown-maybe-covered (the same precedent as a (kind, presentation) a
      // lane declines outright: ORDER / EINSUM / TRIANGULAR_SOLVE / LINALG on WHOLE). No `when` names it: it gates the
      // answer and adds no token (the table self-check enforces that).
      //
      // The base is EMPTY. A STAGED dispatch (d.matmulParts non-empty: matmul_bp, loha_matmul_bp, the RowGraph
      // central programs) runs exactly its parts and combines: dispatchStages' staged branch returns the part
      // and combine stages and nothing else (RDS:299-495; matmulExecutionOrder RDS:97-104, and a sequence that
      // omits or repeats one declines, RDS:472-493), admitStage answers a part stage by the part's own admission
      // (RDT:1552-1585) and a combine stage by its own checks (RDT:1586-1612), and admitStage's own MATMUL case
      // is never reached for the parent. The tokens below are therefore all keyed on MATMUL_OWN_CONTRACTION, the
      // positive complement of MATMUL_STAGED (a `when` is a conjunction with no negation, so "the dispatch runs
      // its own contraction stage" has no other spelling). A staged dispatch's answer is the UNION of its parts'
      // (programTokens recurses over d.matmulParts, in order, with each part's own conditions and per-call lane
      // conditions; one part that answers undeclared -- its own (kind, presentation) is undeclared, or it holds
      // DISPATCH_DECLINED -- makes the whole answer undeclared, and a part that throws propagates, never
      // relabelled undeclared) plus the
      // combine blocks below, which hold for both presentations (the part / combine preamble precedes admitStage's
      // whole / position split).
      //   combine: admitGraph over matmulCombineGraph asks no TensorOp (RDT:1587-1588); WIDEN legality when its
      //   left storage != d.compute (RDT:1595-1601), NARROW legality when the type it writes != d.compute
      //   (RDT:1603-1610), both from exactly the fields compared there. The (from, to) conversion checks
      //   (:1600, :1609) are coverage, not tokens.
      //   staged + scratch on a whole-space lane: RESHAPE (RDS:361-368, traits.wholeSpaceReshapeLegal, which
      //   KT:2678 sets from legality(RESHAPE)). MATMUL_STAGED_SCRATCH over-approximates the `staged` local there
      //   (combines non-empty, or some part touches scratch) by a declared scratch slot.
      //
      // The CONTRACT domain half. Whether the lane's CONTRACT serves the call is a DOMAIN fact, like covers():
      // for MATMUL it is exactly "not CONTRACT_EXPANDED_FOR_CALL", because contractExpandsFor already checks the
      // requested signature tuples (contractRejection), coversType, the device's matrix-unit types and
      // SERIAL_FMA (RDT:2911-2929, dispatchExpandsContract RDT:2933-2955). SUPPLY_WHOLE_CONTRACT (RDT:1472-1490,
      // 1737-1738: the dispatcher's expansion decision hands the call to native) is an OUTCOME of that decision,
      // not a token, and an EMIT lane's tuple rejection (RDT:1739-1742, KT:6723-6729) is the same domain half: the
      // WHOLE entry below states the tokens of a call the lane's CONTRACT serves.
      //
      // WHOLE, own contraction stage, in admission order (RDT:1723-1746):
      //   admitWholeMatmulPresentation RDT:568-622:
      //     RESHAPE                                    :571 (unconditional)
      //     some view or the output view !direct       :574-591 -> OFFSET, TAKE, BROADCAST, NARROW :598
      //       (translated route: `indirect = any !views[i].direct`, `outputDirect = outputView.direct`; the call's own
      //       answer, after the lane's static presentation mappings, is MATMUL_WHOLE_VIEW_ADDRESSED_FOR_CALL =
      //       row_dispatch::wholeMatmulViewAddressing(...).addressed(), which implies the static bound)
      //       The INT64 / computesIn index checks :600-603 are device conditions, not tokens; admitOffset :609,
      //       :618 asks OFFSET again and admitGraph over the view's index graph :612 asks no TensorOp.
      //   admitContract KT:6719-6744 (non-mapped, RDT:1744-1746):
      //     CONTRACT   admitContractProgram -> requireTokens KT:6709 (through KT:6731-6732), unless every contraction
      //                region is API-mapped (admitContractProgramGraphs): {CONTRACT_STATEMENT_USED_FOR_CALL} =
      //                !row_dispatch::wholeContractRegions(...).allMapped
      //   A call whose contraction the dispatcher expands (wholeContractExpansionReason, SUPPLY_WHOLE_CONTRACT) is
      //   handed to the lane's native GEMM before any token (SUPPLY first): the tokens below are those of a call the
      //   lane's CONTRACT serves.
      //     WIDEN, NARROW   KT:6734 (unconditional)
      //     passes non-empty (dispatchFoldOrder RDT:1721 is a decline, not a token):
      //       REDUCE   admitContractProgramGraphs -> admitPasses KT:6692 -> legality(REDUCE) KT:3513 (the passes
      //                are SUM / MAX passes only: ContractTemplates.cpp:52, 169 via the norm program; no index or
      //                carrier pass, and a pass accumulating apart asks WIDEN, NARROW, in the base)
      //       FILL, BROADCAST  admitGeometry KT:6742 -> KT:3703 over (canonical.left, kAxis, count == extent)
      //       expanded REDUCE: RESHAPE (base), HALVES, SELECT, BELOW KT:3730; PAD when the K extent is not what
      //                an expanded fold pads to KT:3721-3724. extent == count, so the padded-axis rule KT:3735
      //                (REDUCE_EXTENT_PADDED) never fires for a contraction's pass.
      // POSITION, own contraction stage (RDT:1747-1760; admitStreamedContract KT:7037-7107):
      //   CONTRACT   {CONTRACT_STATEMENT_USED_FOR_CALL}: admitStreamedContract asks legality(CONTRACT) (its mode
      //              and the admission device's requirements) through admitContractProgram -> requireTokens off
      //              the expanded-EMIT branch only; on that branch it runs admitContractProgramGraphs and asks no
      //              CONTRACT. The up-front mode check (a REJECTed CONTRACT declines before every branch) is in
      //              the per-call fact: a lane whose CONTRACT is not EMIT always uses its statement, and asking
      //              legality(CONTRACT) of a REJECT declines. So a lane whose EMIT CONTRACT the device cannot
      //              run still admits a call it expands, as admission does.
      //   CHUNK, LOOP, WIDEN, NARROW, FILL, BROADCAST, RESHAPE, SELECT, BELOW   KT:7074-7076 (unconditional)
      //   expand = mode == EXPAND || contractOrder.expand (KT:7046), contractOrder.expand = dispatchExpandsContract
      //     over POSITION_VECTORS (RDT:1748-1749, dispatchContractOrder returns its input unchanged,
      //     RDS:836-855, 874-886) and mode == EXPAND implies it (emitsContract needs mode == EMIT, KT:1517-1519,
      //     so contractExpandsFor returns true, RDT:2914): that is CONTRACT_EXPANDED_FOR_CALL.
      //     {CONTRACT_EXPANDED_FOR_CALL} REDUCE, HALVES   KT:7078-7079. The contraction's own tile product, step
      //     and accumulate graphs (KT:7081-7095) are expression graphs and ask no TensorOp. REDUCE's EXPAND
      //     MODE adds no token inside the contraction: the expanded branch asks the fixed {REDUCE, HALVES}
      //     whatever the mode of REDUCE, and admitPasses with order == nullptr (KT:6692) only changes which
      //     expression graphs a SUM / MAX pass admits (step and merge instead of map, KT:3618-3636), so there
      //     is no {CONTRACT_EXPANDED_FOR_CALL, REDUCE_EXPANDED} block. A call the lane does NOT expand asks
      //     the tuple rejection (RDT:1750-1758, KT:7063-7070: the domain half) and no REDUCE, HALVES.
      //   passes non-empty: REDUCE (admitPasses, KT:6692 through KT:7071-7072) and HALVES (KT:7106). The
      //     lane must also EXPAND REDUCE (KT:7099-7100): requiresLane {REDUCE_EXPANDED} on the block, a
      //     prerequisite of the lane's token mode, not a token. The order the passes stream in is the
      //     dispatch's own native order (dispatchFoldOrder, RDS:76-91: nativeOrderOf over the row and K, no lane
      //     trait read), so a non-power-of-two lanes / group (KT:7101-7102) or an order spread over no block
      //     (KT:7103-7105) declines that dispatch on every position lane: MATMUL_PASS_ORDER_NOT_STREAMABLE,
      //     declinesByPresentation on POSITION. A whole lane folds the passes through admitContract and asks
      //     neither (KT:6742).
      //   There is no CONTRACT_EMITTED_FOR_CALL: no token is required only when the call is NOT expanded.
      // Both presentations, staged: a part that reads a sibling node's real output needs a lane that reads back
      // an output it wrote (RDS:375-378, LaneTableTraits::outputReadBack = HasOutputRead<Lane>, KT:2677):
      // MATMUL_STAGED_READS_REAL_OUTPUT, requiresLane {LANE_OUTPUT_READ}. The staged preamble precedes
      // admitStage's whole / position split, so it holds for both.
      {K::MATMUL,
       W,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::MATMUL_OWN_CONTRACTION}, {T::RESHAPE, T::WIDEN, T::NARROW}, {}, {}},
        {{C::MATMUL_OWN_CONTRACTION, C::CONTRACT_STATEMENT_USED_FOR_CALL}, {T::CONTRACT}, {}, {}},
        {{C::MATMUL_WHOLE_VIEW_INDIRECT, C::MATMUL_WHOLE_VIEW_ADDRESSED_FOR_CALL},
         {T::OFFSET, T::TAKE, T::BROADCAST, T::NARROW},
         {},
         {}},
        {{C::MATMUL_PASSES}, {T::REDUCE, T::FILL, T::BROADCAST}, {}, {}},
        {{C::MATMUL_PASSES, C::REDUCE_EXPANDED}, {T::HALVES, T::SELECT, T::BELOW}, {}, {}},
        {{C::MATMUL_PASSES, C::REDUCE_EXPANDED, C::REDUCE_EXTENT_NOT_POWER_OF_TWO}, {T::PAD}, {}, {}},
        {{C::MATMUL_STAGED_SCRATCH}, {T::RESHAPE}, {}, {}},
        {{C::MATMUL_COMBINE_WIDENS}, {T::WIDEN}, {}, {}},
        {{C::MATMUL_COMBINE_NARROWS}, {T::NARROW}, {}, {}},
        {{C::MATMUL_STAGED_READS_REAL_OUTPUT}, {}, {}, {}, false, {}, {C::LANE_OUTPUT_READ}}},
       "RDT:1716-1746 admitStage MATMUL (1717, 1720-1721, 1744-1746); RDT:568-622 admitWholeMatmulPresentation (571, "
       "574-591, 598); RDT:1472-1490, 1735-1743 wholeContractExpansionReason; RDT:2911-2955 contractExpandsFor; "
       "KT:6678-6744 admitContractProgramGraphs (6692), admitContractProgram (6709), admitContract (6723-6734, 6742); "
       "KT:3510 admitPasses (3513); KT:3675-3755 admitGeometry (3703, 3721-3730); RDT:1552-1612 staged part and "
       "combine (1595-1610); RDS:97-104, 299-495 (361-368, 375-378); RDS:76-91 dispatchFoldOrder; "
       "ContractTemplates.cpp:52, 169"},
      {K::MATMUL,
       P,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::MATMUL_OWN_CONTRACTION},
         {T::CHUNK, T::LOOP, T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::RESHAPE, T::SELECT, T::BELOW},
         {},
         {}},
        {{C::MATMUL_OWN_CONTRACTION, C::CONTRACT_STATEMENT_USED_FOR_CALL}, {T::CONTRACT}, {}, {}},
        {{C::MATMUL_OWN_CONTRACTION, C::CONTRACT_EXPANDED_FOR_CALL}, {T::REDUCE, T::HALVES}, {}, {}},
        {{C::MATMUL_PASSES}, {T::REDUCE, T::HALVES}, {}, {}, false, {}, {C::REDUCE_EXPANDED}},
        {{C::MATMUL_PASSES, C::MATMUL_PASS_ORDER_NOT_STREAMABLE}, {}, {}, {}, true, {}, {}},
        {{C::MATMUL_COMBINE_WIDENS}, {T::WIDEN}, {}, {}},
        {{C::MATMUL_COMBINE_NARROWS}, {T::NARROW}, {}, {}},
        {{C::MATMUL_STAGED_READS_REAL_OUTPUT}, {}, {}, {}, false, {}, {C::LANE_OUTPUT_READ}}},
       "RDT:1716-1761 admitStage MATMUL (1717, 1720-1721, 1748-1760); RDT:1552-1612 staged part and combine "
       "(1595-1610); KT:7037-7107 admitStreamedContract (7043-7046, 7071-7079, 7099-7106); KT:6678-6712 "
       "admitContractProgramGraphs (6692), admitContractProgram (6709); RDS:97-104, 299-495 (375-378); "
       "RDS:48-91 dispatchFoldOrder (76-91); RDS:836-855, 874-886 dispatchContractOrder; RDT:2911-2955; "
       "KT:1517-1519"},

      // ── ORDER ───────────────────────────────────────────────────────────────────────────────────
      // WHOLE: a whole-space lane declines every ORDER dispatch (IWH:296-297 admitFamilyStage, wholeSpaceReason
      // IWH:284-287; the stage plan too, IWH.cpp:237 before the program is read). The only input is LaneWholeSpace:
      // no lane condition lifts it, so no token set exists.
      {K::ORDER,
       W,
       false,
       "no-token-set:the-presentation-declines-every-dispatch:IWH-296-297-and-IWH.cpp-237",
       {},
       {},
       {},
       false,
       {},
       "IWH:284-287 wholeSpaceReason, 293-309 admitFamilyStage (296-297); IWH.cpp:236-250 familyStages (237)",
       true,
       {},
       {}},
      // POSITION: admission reads this entry (IWH admitFamilyStage ORDER, programAdmissionOn). An always-false
      // in_top_k membership stage (the only stage of an in_top_k program, IWH.cpp familyStages ORDER) runs
      // {OFFSET, FILL, NARROW} (emitTopKMembership); every other stage is admitted against the eight-token list. A
      // live MEMBERSHIP (emitTopKMembership) runs all eight; the network stages (SEED, STEP, COPY, SELECT_*, GATHER:
      // emitOrderSeed, emitOrderStep, emitOrderCopy, emitOrderSelectionSeed, emitOrderGather) run all but BROADCAST
      // and LOOP, which every lane admitting ORDER maps. The stage's admitUse requires each token separately (IWH
      // admitUse); admitPosition asks OFFSET.
      {K::ORDER,
       P,
       true,
       "",
       {T::OFFSET, T::FILL, T::NARROW},
       {},
       {},
       false,
       {{{C::ORDER_STAGE_READS_OPERANDS}, {T::TAKE, T::SELECT, T::WIDEN, T::BROADCAST, T::LOOP}, {}, {}}},
       "OrderTemplates.h emitOrderSeed, emitOrderStep, emitOrderCopy, emitOrderSelectionSeed, emitOrderGather, "
       "emitTopKMembership; IWH.cpp familyStages ORDER; IWH admitUse, "
       "admitPosition, admitFamilyStage ORDER"},

      // ── ATTENTION ───────────────────────────────────────────────────────────────────────────────
      // AH = AttentionStageHooks.h, AC = impl/AttentionStageHooks.cpp, ABH = AttentionBpStageHooks.h. Translated route
      // only, as for every entry (a lane whose API mapping resolves the call is admitted with no token check,
      // RDT:1809-1812). admitSlot plans the stages (dispatchStages -> familyStages, RDT:1833, AC:635-684) and admits
      // each through admitFamilyStage (AH:1150-1306), the one place ATTENTION tokens are asked.
      //
      // WHOLE composes the row centrally from the lane's primitives and never maps a vendor fused attention
      // (AttentionWholeTemplates.h attention_whole::admit / emit, reached from admitFamilyStage; AC familyStages plans
      // the one stage after attention_whole::planOf). A row the composition does not address declines by presentation
      // (ATTENTION_WHOLE_DECLINED: an operand layout / rank / dtype / bias or aux output planOf names); nothing lifts
      // it. A projected row (Wq / Wk / Wv / Wo contractions around the composition), a bias wider than the key extent
      // and an active in-place KV cache are composed rows, not declines. Then, in admit's order:
      //   in-place cache an active KV cache (ATTENTION_CACHE_WRITE) writes each updated cache once through the lane's
      //                  in-place-written-input write: a lane without it (LANE_INPUT_WRITE) declines the row first
      //   tokens         WIDEN, NARROW, FILL, BROADCAST, RESHAPE, PERMUTE, CONTRACT (requireTokens), the storage
      //                  conversion pairs (coverage), and the dense (compute, compute, compute) tile product: a lane
      //                  whose CONTRACT does not take that tuple (CONTRACT_EXPANDED_FOR_CALL) declines, as a whole-tensor
      //                  lane has no per-element K recurrence to expand it into
      //   graphs         the host row program's scalar steps (scaled dot, weight, inverse mass, numerator, output scale,
      //                  product, and the bias / masked-score graphs of a biased / bounded row) are expression checks
      //   the two folds  admitGeometry + admitPasses over attentionDeviceMassPasses (MAX, SUM) along the key axis in the
      //                  trivial sequential order: REDUCE (KT:3513); on a lane that expands the ordered fold HALVES,
      //                  SELECT, BELOW and, for a key extent that is not what the fold pads to, PAD
      //   coordinates    a causal / sliding-window row (ATTENTION_WHOLE_BOUNDED) builds its key exclusion from OFFSET
      //                  coordinate grids in the INT64 region; a split past / current buffer (ATTENTION_WHOLE_PAST_GATHER)
      //                  joins the two with OFFSET grids and TAKE gathers; a bias with more columns than the key extent
      //                  (ATTENTION_WHOLE_BIAS_PREFIX) takes its leading columns the same way; an active in-place cache
      //                  (ATTENTION_CACHE_WRITE) gathers the current window into every cache row with OFFSET grids and a
      //                  TAKE, and reads the cache position as a broadcast grid
      //
      // The aux outputs (present K / V, logits, scores) are written by the same composition from values it already
      // holds: they ask NARROW only, a subset of the tokens above.
      //
      // POSITION requires the index bridge for every dispatch (AH:1156-1158: a lane that keeps index and data values
      // apart declines before any token). Then admitFamilyStage routes by the dispatch and, for the fused row walk,
      // by the lane's fold order:
      //   projected (ATTENTION_PROJECTED, AH:1159-1168): every stage is one step of dispatchAttentionFwdStages
      //     (AC:638, AC:825-903) admitted by attention_bp_stage::admitStagedProgram (ABH:70-123), the machinery
      //     ATTENTION_BP's program shares. Each step asks WIDEN, NARROW (ABH:77). A CONTRACT step asks
      //     admitStreamedContract (ABH:106-110): the CONTRACT mode check KT:7043-7045 (a REJECTed CONTRACT declines
      //     before every branch), CHUNK, LOOP, WIDEN, NARROW, FILL, BROADCAST, RESHAPE, SELECT, BELOW KT:7074-7076,
      //     and REDUCE, HALVES KT:7078-7079 when the lane expands CONTRACT for the call (CONTRACT_EXPANDED_FOR_CALL;
      //     the step's program has no passes, matmulGemmProgram ABH:25-29, so KT:7096 returns before KT:7099-7106). A
      //     REDUCE step asks admitPasses (REDUCE, KT:3513, over one MAX or SUM pass, ABH:15-19) and CHUNK, LOOP,
      //     FILL, BROADCAST, RESHAPE, HALVES, SELECT, BELOW (ABH:114-116). The step graphs, operand maps and
      //     predicate (ABH:78-104) are expression checks.
      //   fused row walk, HOST_CHUNKS lane (AH:1185-1213): LOOP, FILL, WIDEN, NARROW, BROADCAST (AH:1186-1187); the
      //     row graphs (AH:1189-1212) are expression checks. The host row kernel declines a multi-row query
      //     (AC:199-202) and an unpacked rank-3 query (AC:205-208): those dispatches require the device-block fold.
      //   fused row walk, DEVICE_BLOCK lane (AH:1214-1305): REDUCE must be EXPAND (AH:1227-1228, a prerequisite of
      //     the token mode); admitPasses over the ONLINE_SOFTMAX pass or the MAX and SUM mass passes (AH:1247-1254)
      //     asks REDUCE (KT:3513), then CHUNK, LOOP, WIDEN, NARROW, FILL, BROADCAST, RESHAPE, HALVES, SELECT, BELOW,
      //     POSITIONS (AH:1262-1265). A split past / current KV buffer runs the same walk on either fold order (the
      //     host row kernel's segment list, the device fold's per-position pick): it states no token of its own, and
      //     the two graphs the device fold maps for it (attentionKeyFromPastGraph, attentionCacheWriteSelectGraph)
      //     are expression checks.
      //   aux stages of the fused walk (AC:77-104), admitted on every lane whatever the primary's fold order: the
      //     present K/V copies ask WIDEN, NARROW (AH:753, :1180-1184), the scores/logits stage LOOP, FILL, WIDEN,
      //     NARROW, BROADCAST (AH:769-770, :1169-1173), each a subset of the primary stage's tokens on both fold
      //     orders; the cache-write stages of an active in-place cache ask WIDEN, NARROW (AH:881) and require a lane
      //     that writes an input in place (AH:877-880).
      // Not stated here, named conditions of the reader: the native build (a CUDA build or a device build without
      // the native kernel declines the host row program, AC:146-179), the device fold width a build and device
      // resolve (attentionDeviceFoldOrderFor AC:476-490, checked at AH:1229-1235 and AC:280-284). A registered
      // platform helper is routing policy and never declines the row (ADR-0201 Decision 4.4).
      {K::ATTENTION,
       W,
       true,
       "",
       {T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::RESHAPE, T::PERMUTE, T::CONTRACT, T::REDUCE},
       {},
       {},
       false,
       {{{C::ATTENTION_WHOLE_DECLINED}, {}, {}, {}, true, {}, {}},
        {{C::CONTRACT_EXPANDED_FOR_CALL}, {}, {}, {}, true, {}, {}},
        {{C::REDUCE_EXPANDED}, {T::HALVES, T::SELECT, T::BELOW}, {}, {}},
        {{C::REDUCE_EXPANDED, C::REDUCE_EXTENT_NOT_POWER_OF_TWO}, {T::PAD}, {}, {}},
        {{C::ATTENTION_WHOLE_BOUNDED}, {T::OFFSET}, {}, {}},
        {{C::ATTENTION_WHOLE_PAST_GATHER}, {T::OFFSET, T::TAKE}, {}, {}},
        {{C::ATTENTION_WHOLE_BIAS_PREFIX}, {T::OFFSET, T::TAKE}, {}, {}},
        {{C::ATTENTION_CACHE_WRITE}, {T::OFFSET, T::TAKE}, {}, {}, false, {}, {C::LANE_INPUT_WRITE}}},
       "AH admitFamilyStage ATTENTION whole-space branch; AttentionWholeTemplates.h attention_whole::admit "
       "(requireTokens, conversionRejection, contractExpands / contractRejection, admitGeometry, admitPasses, "
       "admitOffset), writeCache, takeBiasPrefix, project; AC planOf, familyStages (whole-space stage plan); "
       "KT:3509-3544 admitPasses (3513); KT:3675-3738 admitGeometry"},
      {K::ATTENTION,
       P,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::ATTENTION_FUSED_ROW, C::LANE_FOLD_ORDER_HOST_CHUNKS}, {T::LOOP, T::FILL, T::WIDEN, T::NARROW, T::BROADCAST}, {}, {}},
        {{C::ATTENTION_FUSED_ROW, C::LANE_FOLD_ORDER_DEVICE_BLOCK},
         {T::REDUCE, T::CHUNK, T::LOOP, T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::RESHAPE, T::HALVES, T::SELECT,
          T::BELOW, T::POSITIONS},
         {},
         {},
         false,
         {},
         {C::REDUCE_EXPANDED}},
        {{C::ATTENTION_MULTI_ROW_QUERY}, {}, {}, {}, false, {}, {C::LANE_FOLD_ORDER_DEVICE_BLOCK}},
        {{C::ATTENTION_UNPACKED_RANK3_QUERY}, {}, {}, {}, false, {}, {C::LANE_FOLD_ORDER_DEVICE_BLOCK}},
        {{C::ATTENTION_CACHE_WRITE}, {}, {}, {}, false, {}, {C::LANE_INPUT_WRITE}},
        {{C::ATTENTION_PROJECTED}, {T::WIDEN, T::NARROW}, {}, {}},
        {{C::ATTENTION_PROJECTED_CONTRACT_STEP},
         {T::CONTRACT, T::CHUNK, T::LOOP, T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::RESHAPE, T::SELECT, T::BELOW},
         {},
         {}},
        {{C::ATTENTION_PROJECTED_CONTRACT_STEP, C::CONTRACT_EXPANDED_FOR_CALL}, {T::REDUCE, T::HALVES}, {}, {}},
        {{C::ATTENTION_PROJECTED_REDUCE_STEP},
         {T::REDUCE, T::CHUNK, T::LOOP, T::FILL, T::BROADCAST, T::RESHAPE, T::HALVES, T::SELECT, T::BELOW},
         {},
         {}}},
       "AH:1150-1306 admitFamilyStage (1156-1168, 1169-1188, 1214-1265); AH:753, 769-770, 877-881 aux stages; "
       "AC:77-104, 199-215, 239-274, 635-684 familyStages; ABH:70-123 admitStagedProgram (77, 106-116); "
       "KT:7037-7107 admitStreamedContract (7043-7045, 7074-7079, 7096); KT:3509-3544 admitPasses (3513)",
       false,
       {},
       {C::LANE_INDEX_BRIDGE}},

      // ── RECURRENT_SCAN ─────────────────────────────────────────────────────────────────────────
      // WHOLE: the kind runs as a tensorized carried region: one tensor element per state column (b, h, col) over the
      // iteration domain {batch, heads/group, group, c}, the carried rows as functional loop-carried tensors
      // (CSH carriesRecurrentScanRegion, tensorizedRecurrentScanRegion; ScanTemplates.h emitRecurrentScanProgram with
      // Region::tensorized). A whole-space lane lifts the decline by declaring the TensorizedCarriedRegionProvider
      // (HasTensorizedCarriedRegion): liftedByLane LANE_TENSORIZED_CARRIED_REGION. A whole-space lane without that
      // provider (acl, nnapi, onednn_graph) keeps the decline: the exact reason is CSH laneReason, no token is asked.
      // The recurrence is the central program, so the operation order and the accumulation type are the native ones
      // (PAIRWISE_BINARY_COUNTER fold, AccT state); the tensorized region adds only index plumbing:
      //   LOOP        the t loop (the lane's sliced loop: realize between stages on a bounded-trace lane)
      //   WIDEN       the AccT state / carried-row widening
      //   NARROW      the output / prefix / state-out narrowing
      //   FILL        the zero-initialised y / prefix / stateOut outputs, the iteration-domain constants
      //   BROADCAST   the scalar operands (actualLen, the broadcast index) over the iteration domain
      //   TAKE        the Q/K/V/gate gathers at the (b, h, t, row) coordinates
      //   IOTA        the invocation coordinates (the batch / head / member / column axes)
      //   SELECT      operands.actualLen >= 0 (the per-batch live decision) and operands.prefix >= 0 (the checkpoint
      //               decision: a streamed lane WHENs, a whole-space region SELECTs between the written and the
      //               kept element)
      // The in-place commit form (RECURRENT_SCAN_COMMIT) writes the whole stateIn once, stateIn <- select(flag, F, L)
      // (W: SELECT; the flag's broadcast and the TAKE / IOTA of its element are already listed), through the lane's
      // in-place written-input write (requiresLane LANE_INPUT_WRITE). With stateIn and stateOut the same view a flag-0
      // call keeps native's F only when stateOut lands last, so the presentation declines the form unless the lane's
      // executor lands written inputs before outputs (liftedByLane LANE_WRITTEN_INPUTS_FIRST;
      // CSH carried::recurrentScanCommitReason, asked before any token or graph).
      {K::RECURRENT_SCAN,
       W,
       true,
       "",
       {T::LOOP, T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::TAKE, T::IOTA},
       {},
       {},
       false,
       {{{C::RECURRENT_SCAN_ACTUAL_LEN}, {T::SELECT}, {}, {}},
        {{C::RECURRENT_SCAN_PREFIX}, {T::SELECT}, {}, {}},
        {{C::RECURRENT_SCAN_COMMIT}, {T::SELECT}, {}, {}, true, {C::LANE_WRITTEN_INPUTS_FIRST}, {C::LANE_INPUT_WRITE}}},
       "CSH carriesRecurrentScanRegion, laneReason; CSH admitFamilyStage/emitFamilyStage RECURRENT_SCAN (whole-space "
       "branch: tensorizedRecurrentScanRegion); SCT emitRecurrentScanProgram (Region::tensorized); TCR "
       "TensorizedCarriedRegion (the lane provider's tensorizedIndex*/Loop/Realize primitives)",
       true,
       {C::LANE_TENSORIZED_CARRIED_REGION},
       {}},
      // POSITION: one stage, the kind's own carried region (CSH.cpp:323-339). A streamed lane that lacks the exact
      // scalar index/value bridge declines every dispatch (carriesRegion, CSH:133-136; the decline CSH:496-497):
      // requiresLane LANE_INDEX_BRIDGE. Admission reads this entry (admitFamilyStage RECURRENT_SCAN,
      // programAdmissionOn) and requires its answer through requireCarriedTokens:
      //   LOOP, WIDEN, NARROW, FILL, BROADCAST  unconditional
      //   SELECT  operands.actualLen >= 0 (hasActualLen and the input in range, CSH.cpp:132)
      //   WHEN    operands.prefix >= 0   (hasPrefix and the output in range, CSH.cpp:142)
      //   WHEN    operands.commitFlag >= 0 (the in-place commit's flag-gated stateIn store); the lane must write an
      //           input in place (LANE_INPUT_WRITE), else it declines before any token or graph
      //           (CSH carried::recurrentScanCommitReason)
      // The gate / predicate graphs (recurrentScanGraphUses, :510-514) are expression graphs and ask no TensorOp.
      // A contract / program / operand reason, an invocation geometry beyond INT64 or no output declines on every
      // lane before any token: DISPATCH_DECLINED.
      {K::RECURRENT_SCAN,
       P,
       true,
       "",
       {T::LOOP, T::WIDEN, T::NARROW, T::FILL, T::BROADCAST},
       {},
       {},
       false,
       {{{C::RECURRENT_SCAN_ACTUAL_LEN}, {T::SELECT}, {}, {}},
        {{C::RECURRENT_SCAN_PREFIX}, {T::WHEN}, {}, {}},
        {{C::RECURRENT_SCAN_COMMIT}, {T::WHEN}, {}, {}, false, {}, {C::LANE_INPUT_WRITE}}},
       "CSH:492-518 admitFamilyStage RECURRENT_SCAN (496-497, 499-500, 504-507, 510-514); CSH.cpp:121-155 "
       "recurrentScanOperands (132, 142), recurrentScanReason; CSH.cpp:323-339 familyStages (336-337); "
       "CSH.cpp:62-68 singleInvocationStage; RDS:893-900 dispatchInputOf, dispatchOutputOf",
       false,
       {},
       {C::LANE_INDEX_BRIDGE}},

      // ── SCAN ───────────────────────────────────────────────────────────────────────────────────
      // WHOLE: admitFamilyStage picks a route by the lane's C++ type (SSH:507-512): a lane that declares
      // admitNativeScan + emitNativeScan takes the native route (HasNativeScanRegion SSH:417-424, scan_stage::native
      // SSH:434-456, which asks the lane's admitNativeScan for the call: LANE_NATIVE_SCAN_REGION); a lane with a
      // TensorizedCarriedRegionProvider takes the tensorized route (HasTensorizedCarriedRegion ProgramAdmission.h:46-48:
      // LANE_TENSORIZED_CARRIED_REGION); every other whole-space lane declines every dispatch ("scan collective
      // phases require position IO and an exact scalar index/value bridge", SSH:511-512). Both routes end in lane
      // callbacks (admitNativeScan; scansSequentially, sequentialScanAxis and sequentialAffineScanAxis, which decide a
      // floating line of more than two elements a whole-space lane owes as one serial pass: owesSerialFold) and in
      // declines of one route only (axes.size() != 1 on both, AFFINE_FOLD on the native route, SSH:438-439, 451-452).
      // The token set a lane that lifts the decline asks is the same fixed list on every step but one, and is stated
      // here; the lane's own answers to those callbacks and a merged multi-axis line are separate statements of the
      // lane and the dispatch (as a registered API mapping is), read from the lane, so this entry is the TENSOR half of
      // the answer, never the whole of it:
      //   native route     SERIAL step    WIDEN, NARROW (scan_stage::native::admit, then the lane's admitNativeScan)
      //   tensorized route SERIAL / AFFINE_FOLD step  FILL, WIDEN, NARROW (scan_stage::tensorized::admit; the combine
      //                    graphs are expression graphs and ask no TensorOp; padAxis, reverseAxis and the serial scan
      //                    callbacks are lane statements and ask none)
      //   AXIS_ZERO step   FILL, NARROW on both routes (the zero-filled axis-gradient write, planned only beside a scan
      //                    step of the same dispatch)
      // The row states the per-dispatch union, the three tokens: FILL is asked by the tensorized route on every
      // dispatch and by the native route only through an AXIS_ZERO step (a wired-axis cumsum_bp / cumprod_bp), the
      // direction in which a union may over-declare (reported by the conformance check, never failed) and never
      // under-declares. A contract with a reason, or a scan geometry beyond INT64 (planOf SSH:47-56), declines on every
      // lane before any token: DISPATCH_DECLINED.
      {K::SCAN,
       W,
       true,
       "",
       {T::FILL, T::WIDEN, T::NARROW, T::RESHAPE},
       {},
       {},
       false,
       // A floating monoid fold on a device-block fold order: the tensorized route folds native's tiled Kogge-Stone
       // association (foldsTiled, tiledKoggeStoneScan), RESHAPE into [tiles, threads, items] and BROADCAST of the
       // carries. A native-route lane does not ask them: the over-declaration direction.
       {{{C::SCAN_FLOATING_MONOID_FOLD, C::LANE_FOLD_ORDER_DEVICE_BLOCK}, {T::RESHAPE, T::BROADCAST}, {}, {}}},
       "SSH:268-326 scan_stage::tensorized owesSerialFold, foldsTiled, tiledKoggeStoneScan, admit (284-326); SSH:466-497 scan_stage::native (admit "
       "477-497); SSH:547-552 admitFamilyStage SCAN route choice; SSH:58-184 planOf (63-69, 79-92); "
       "ProgramAdmission.h:46-48 HasTensorizedCarriedRegion",
       true,
       {C::LANE_NATIVE_SCAN_REGION, C::LANE_TENSORIZED_CARRIED_REGION},
       {}},
      // POSITION: the streamed branch (SSH:513-550), reached by a lane that declares neither optional trait (a
      // lane with one takes that route on either presentation, SSH:507-510, which this entry does not
      // transcribe: undeclaredForLane) and has an exact scalar index/value bridge: a streamed lane without the
      // bridge declines every dispatch
      // (SSH:511-512, LaneIndexBridge RowDispatch.h:2359-2361): requiresLane LANE_INDEX_BRIDGE. The token set varies
      // with the phase in exactly one place: an AXIS_ZERO step (the zero-fill of a wired-axis cumsum_bp / cumprod_bp
      // gradient output) asks the tokens FILL and NARROW only, because admitFamilyStage returns for it before the
      // six-token check (emitFamilyStage writes narrow(fill(0)) and returns). Every other stage of planOf
      // (SERIAL, SEGMENTS, TOTALS, STORE, AFFINE_FOLD) asks, unconditionally:
      //   LOOP, WHEN, FILL, WIDEN, NARROW, RESHAPE
      // The row below states the per-dispatch union, which is the six tokens: every AXIS_ZERO dispatch also holds at
      // least one other scan stage (the cumulative scan the gradient is of), and FILL and NARROW are in the AXIS_ZERO
      // step's own set. planOf always plans at least one step (SSH:121-123, 134-165). The combine / derivative graphs and
      // belowGraph (SSH:519-547) are expression graphs and ask no TensorOp. A contract with a reason, or a scan
      // geometry beyond INT64 (planOf SSH:47-56), declines on every lane before any token: DISPATCH_DECLINED.
      // A lane that folds in the device block order tiles the scan (planOf SSH:79, 87-94: not HOST_CHUNKS, not
      // whole-space), and planOf rejects a tiled geometry whose padded tiles exceed INT64 ("scan padded tile
      // geometry exceeds INT64"): SCAN_PADDED_TILES_EXCEED_INT64 requires LANE_FOLD_ORDER_HOST_CHUNKS, the fold
      // order that plans a single stage and never tiles.
      {K::SCAN,
       P,
       true,
       "",
       {T::LOOP, T::WHEN, T::FILL, T::WIDEN, T::NARROW, T::RESHAPE},
       {},
       {},
       false,
       {{{C::SCAN_PADDED_TILES_EXCEED_INT64}, {}, {}, {}, false, {}, {C::LANE_FOLD_ORDER_HOST_CHUNKS}}},
       "SSH:504-551 admitFamilyStage SCAN streamed branch (507-518); SSH:45-171 planOf (47-56, 66, 79, 87-94, "
       "121-165); SSH:495-497 familyStages; RowDispatch.cpp:2717 dispatchScanGeometry; ScanBlock.cpp:71-105",
       false,
       {},
       {C::LANE_INDEX_BRIDGE},
       {C::LANE_NATIVE_SCAN_REGION, C::LANE_TENSORIZED_CARRIED_REGION}},

      // ── position kinds (shared admitPosition) ──────────────────────────────────────────────────
      PP_POSITION_KIND(K::ARITHMETIC_SEQUENCE),

      // ROTATION / POSITION_BIAS: one stage, one fixed token list, identical on both presentations. Not a
      // position program (hasPositionProgram, impl/RowDispatch.cpp:2542-2552): a hook family, planned by
      // familyStages (SCH.cpp:34-42, 46-52: one stage over the one output, whole and per-position lanes alike) and
      // admitted by admitFamilyStage (SCH:927-931, 939-943). The requireTokens is the first token ask and is
      // unconditional once the dispatch's own declines pass (DISPATCH_DECLINED: no output, an unsupported contract,
      // a row without its central graphs). The branches on cached / sectioned / position input choose which graphs
      // and coverages are admitted (admitGraph asks no TensorOp, KT:3023-3041; coversType is a coverage list,
      // KT:1350-1353); OFFSET again through admitFlatOffset -> admitOffset (KT:3128-3146) is the one token it asks.
      // No LaneWholeSpace and no LaneIndexBridge branch in admission.
      //   ROTATION       SCH:618-620  OFFSET, TAKE, NARROW, BROADCAST, SELECT   (admitRotation, SCH:612-705)
      //   POSITION_BIAS  SCH:848-850  OFFSET, TAKE, NARROW, BROADCAST, SELECT   (admitPositionBias, SCH:842-882)
      {K::ROTATION,
       W,
       true,
       "",
       {T::OFFSET, T::TAKE, T::NARROW, T::BROADCAST, T::SELECT},
       {},
       {},
       false,
       {},
       "SCH:612-705 admitRotation (615-617 declines, 618-620 requireTokens); SCH:927-931; SCH.cpp:34-42, 46-48; "
       "RDT:1764-1766; RDS:286-289; KT:3128-3146 admitOffset"},
      {K::ROTATION,
       P,
       true,
       "",
       {T::OFFSET, T::TAKE, T::NARROW, T::BROADCAST, T::SELECT},
       {},
       {},
       false,
       {},
       "SCH:612-705 admitRotation (615-617 declines, 618-620 requireTokens); SCH:927-931; SCH.cpp:34-42, 46-48; "
       "RDT:1764-1766; RDS:286-289; KT:3128-3146 admitOffset"},
      {K::POSITION_BIAS,
       W,
       true,
       "",
       {T::OFFSET, T::TAKE, T::NARROW, T::BROADCAST, T::SELECT},
       {},
       {},
       false,
       {},
       "SCH:842-882 admitPositionBias (846-847 declines, 848-850 requireTokens); SCH:939-943; SCH.cpp:34-42, 49-52; "
       "RDT:1764-1766; RDS:286-289; KT:3128-3146 admitOffset"},
      {K::POSITION_BIAS,
       P,
       true,
       "",
       {T::OFFSET, T::TAKE, T::NARROW, T::BROADCAST, T::SELECT},
       {},
       {},
       false,
       {},
       "SCH:842-882 admitPositionBias (846-847 declines, 848-850 requireTokens); SCH:939-943; SCH.cpp:34-42, 49-52; "
       "RDT:1764-1766; RDS:286-289; KT:3128-3146 admitOffset"},

      PP_POSITION_KIND(K::LAYOUT),

      // ONE_HOT: admitOneHot (SCH:200-232), one stage (SCH.cpp:34-42, 53-55), identical on both presentations.
      // DISPATCH_DECLINED before any token (conditionsOfOneHot): no output; !oneHot.ok() (SCH:203); an empty suffix
      // dimension (SCH:204-207). Then requireTokens SCH:208-210, unconditional:
      //   OFFSET, TAKE, NARROW, BROADCAST
      // The device INT64 / computesIn checks (SCH:211-219), coversType(TAKE, indices) (SCH:222), the type binds and the
      // two admitGraph calls (SCH:225-229) decline or admit without asking a further token.
      {K::ONE_HOT,
       W,
       true,
       "",
       {T::OFFSET, T::TAKE, T::NARROW, T::BROADCAST, T::FILL, T::SELECT},
       {},
       {},
       false,
       {},
       "SCH:200-232 admitOneHot (203-207 declines, 208-210 requireTokens); SCH:951-955; SCH.cpp:34-42, 53-55; "
       "RDT:1764-1766; RDS:286-289; KT:3128-3146 admitOffset"},
      {K::ONE_HOT,
       P,
       true,
       "",
       {T::OFFSET, T::TAKE, T::NARROW, T::BROADCAST, T::FILL, T::SELECT},
       {},
       {},
       false,
       {},
       "SCH:200-232 admitOneHot (203-207 declines, 208-210 requireTokens); SCH:951-955; SCH.cpp:34-42, 53-55; "
       "RDT:1764-1766; RDS:286-289; KT:3128-3146 admitOffset"},

      PP_POSITION_KIND(K::EYE),

      // SEQUENCE_MASK: admitSequenceMask (SCH:298-331), one stage (SCH.cpp:34-42, 56-58), identical on both
      // presentations. DISPATCH_DECLINED before any token (conditionsOfSequenceMask): no output; !sequenceMask.ok()
      // (SCH:302); width <= 0 (SCH:303). Then requireTokens SCH:304-306, unconditional:
      //   OFFSET, TAKE, NARROW, BROADCAST
      // The comparison type (SCH:312-315) only feeds device checks (SCH:316-318), coversType(TAKE, lengths) (SCH:321)
      // and type binds / admitGraph (SCH:324-328): no further token.
      {K::SEQUENCE_MASK,
       W,
       true,
       "",
       {T::OFFSET, T::TAKE, T::NARROW, T::BROADCAST},
       {},
       {},
       false,
       {},
       "SCH:298-331 admitSequenceMask (302-303 declines, 304-306 requireTokens); SCH:963-967; SCH.cpp:34-42, 56-58; "
       "RDT:1764-1766; RDS:286-289; KT:3128-3146 admitOffset"},
      {K::SEQUENCE_MASK,
       P,
       true,
       "",
       {T::OFFSET, T::TAKE, T::NARROW, T::BROADCAST},
       {},
       {},
       false,
       {},
       "SCH:298-331 admitSequenceMask (302-303 declines, 304-306 requireTokens); SCH:963-967; SCH.cpp:34-42, 56-58; "
       "RDT:1764-1766; RDS:286-289; KT:3128-3146 admitOffset"},

      PP_POSITION_KIND(K::LINSPACE),
      PP_POSITION_KIND(K::SHAPE_METADATA),

      // BROADCAST_SHAPE / REDUCTION_SHAPE: the output is a host-resolved constant table keyed by the output's one
      // coordinate (SCH:369-375, 447-455), so the lane reads no tensor and the list has no TAKE. One stage each
      // (SCH.cpp:34-42, 60-67), identical on both presentations. DISPATCH_DECLINED before any token
      // (conditionsOfBroadcastShape / conditionsOfReductionShape): no output; the contract is not ok() (SCH:392 /
      // SCH:461). Then requireTokens, unconditional:
      //   BROADCAST_SHAPE  SCH:393-395  OFFSET, NARROW, BROADCAST   (admitBroadcastShape, SCH:388-420)
      //   REDUCTION_SHAPE  SCH:462-464  OFFSET, NARROW, BROADCAST   (admitReductionShape, SCH:457-481)
      // The device INT64 / computesIn checks (SCH:400-402, 469-471), the type bind and admitGraph (SCH:415-417,
      // 476-478) ask no further token.
      {K::BROADCAST_SHAPE,
       W,
       true,
       "",
       {T::OFFSET, T::NARROW, T::BROADCAST},
       {},
       {},
       false,
       {},
       "SCH:388-420 admitBroadcastShape (392 decline, 393-395 requireTokens); SCH:975-979; SCH.cpp:34-42, 60-63; "
       "RDT:1764-1766; RDS:286-289; KT:3128-3146 admitOffset"},
      {K::BROADCAST_SHAPE,
       P,
       true,
       "",
       {T::OFFSET, T::NARROW, T::BROADCAST},
       {},
       {},
       false,
       {},
       "SCH:388-420 admitBroadcastShape (392 decline, 393-395 requireTokens); SCH:975-979; SCH.cpp:34-42, 60-63; "
       "RDT:1764-1766; RDS:286-289; KT:3128-3146 admitOffset"},
      {K::REDUCTION_SHAPE,
       W,
       true,
       "",
       {T::OFFSET, T::NARROW, T::BROADCAST},
       {},
       {},
       false,
       {},
       "SCH:457-481 admitReductionShape (461 decline, 462-464 requireTokens); SCH:987-991; SCH.cpp:34-42, 64-67; "
       "RDT:1764-1766; RDS:286-289; KT:3128-3146 admitOffset"},
      {K::REDUCTION_SHAPE,
       P,
       true,
       "",
       {T::OFFSET, T::NARROW, T::BROADCAST},
       {},
       {},
       false,
       {},
       "SCH:457-481 admitReductionShape (461 decline, 462-464 requireTokens); SCH:987-991; SCH.cpp:34-42, 64-67; "
       "RDT:1764-1766; RDS:286-289; KT:3128-3146 admitOffset"},

      PP_POSITION_KIND(K::DTYPE_LIMIT),

      // ── FILL / SCALAR_FILL ─────────────────────────────────────────────────────────────────────
      // RDT:1660-1679, identical for both kinds (`scalarInput` is a SCALAR_FILL-only fact, 1662):
      //   value from a tensor operand: NARROW (1667), + BROADCAST on a whole-space lane (1668)
      //   value from a constant/argument: FILL (1667), + NARROW when compute != storage (1669)
      // The (from, to) NARROW checks at 1672-1677 are coverage, not tokens. One stage (RDS:589-592).
      {K::FILL,
       W,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::FILL_VALUE_FROM_CONSTANT}, {T::FILL}, {}, {}},
        {{C::FILL_VALUE_FROM_TENSOR}, {T::NARROW, T::BROADCAST}, {}, {}},
        {{C::FILL_COMPUTE_DIFFERS_FROM_STORAGE}, {T::NARROW}, {}, {}}},
       "RDT:1660-1679 (FILL/NARROW 1667, BROADCAST 1668 whole only, NARROW 1669); RDS:589-592"},
      {K::FILL,
       P,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::FILL_VALUE_FROM_CONSTANT}, {T::FILL}, {}, {}},
        {{C::FILL_VALUE_FROM_TENSOR}, {T::NARROW}, {}, {}},
        {{C::FILL_COMPUTE_DIFFERS_FROM_STORAGE}, {T::NARROW}, {}, {}}},
       "RDT:1660-1679 (FILL/NARROW 1667, no BROADCAST on a position lane, NARROW 1669); RDS:589-592"},
      {K::SCALAR_FILL,
       W,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::FILL_VALUE_FROM_CONSTANT}, {T::FILL}, {}, {}},
        {{C::FILL_VALUE_FROM_TENSOR}, {T::NARROW, T::BROADCAST}, {}, {}},
        {{C::FILL_COMPUTE_DIFFERS_FROM_STORAGE}, {T::NARROW}, {}, {}}},
       "RDT:1660-1679 (FILL/NARROW 1667, BROADCAST 1668 whole only, NARROW 1669); RDS:589-592"},
      {K::SCALAR_FILL,
       P,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::FILL_VALUE_FROM_CONSTANT}, {T::FILL}, {}, {}},
        {{C::FILL_VALUE_FROM_TENSOR}, {T::NARROW}, {}, {}},
        {{C::FILL_COMPUTE_DIFFERS_FROM_STORAGE}, {T::NARROW}, {}, {}}},
       "RDT:1660-1679 (FILL/NARROW 1667, no BROADCAST on a position lane, NARROW 1669); RDS:589-592"},

      // ── TOKEN_FILTER / TOKEN_SAMPLER ───────────────────────────────────────────────────────────
      // WHOLE: a whole-space lane runs the program as whole values (TokenTensorPrograms.h, ADR-0184): the native CPU
      // helper's composition over the whole [rows, vocab] value, where a per-row program composes the same math from a
      // block of W invocations. It needs the lane's tensorized carried region (the provider's iota and crop,
      // HasTensorizedCarriedRegion: LANE_TENSORIZED_CARRIED_REGION; admitTokenStage's first branch, TokenStageHooks.h
      // :125-130). A whole-space lane without that provider (acl, nnapi, onednn_graph) keeps the decline
      // (TokenStageHooks.h:131-137): no token is asked. One stage on every whole-space lane (token_stage::stagesOf),
      // which writes the whole output, a filter's leading sequence positions included. The token set is one fixed
      // list, the same for every token program (GREEDY, SAMPLE, PENALTIES with min-p, TYPICAL_P, XTC):
      //   WIDEN, NARROW     the logits', the mask words', the history ids' and the counts' reads; the stored element
      //                     and the token
      //   FILL, BROADCAST   the sentinel, the identities, a [rows, 1] scalar over its [rows, vocab] line
      //   RESHAPE           the last sequence position's [rows, vocab], a [rows, 1] token to the output's shape
      //   SELECT            every mask, the first-column pick, the filters' stored element and merged output
      // Never TAKE (a mask word and a history id are read whole) and never REDUCE / LOOP / WHEN / CHUNK (the sums are
      // the lane's serial prefix scan, the order statistics its sorts: lane statements of token_tensor::HasTokenRegion
      // that ask no TensorOp, and the lane's own answers to them are read from the lane, as a registered API mapping
      // is). So this entry is the TENSOR half of the answer, never the whole of it. A token no dispatch of a kind
      // reaches (a pure-copy PENALTIES filter asks no SELECT) is an over-declaration the conformance check reports and
      // never fails.
      // POSITION: admission reads this entry (admitTokenStage, programAdmissionOn) and admitTokenProgram requires
      // each token of the answer. Stage 0 of a filter is a raw copy that asks nothing; the compute stage (always
      // present, token_stage::stagesOf) runs the fourteen tokens every token program emits, plus TAKE when
      // hasMask || history (conditionsOfToken; token_stage::stopSearch is the literal false). The filter's
      // per-lane predicate scope is table data, not a token, and stays inline in admitTokenStage.
      // A lane that is not whole-space and has no exact scalar index/value bridge declines every dispatch
      // (TokenStageHooks.h:138-142; requiresLane LANE_INDEX_BRIDGE on POSITION).
      {K::TOKEN_FILTER,
       W,
       true,
       "",
       {T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::RESHAPE, T::SELECT},
       {},
       {},
       false,
       {},
       "TokenStageHooks.h:87-113 stagesOf (89-94: the whole-space stage), 121-185 admitTokenStage (125-130, 131-137), "
       "197-201 emitTokenStage; TokenTensorPrograms.h admitTokenTensorStage, tensorChecks, Program (the filters); "
       "TokenPrograms.h graph library; ProgramAdmission.h:46-48 HasTensorizedCarriedRegion",
       true,
       {C::LANE_TENSORIZED_CARRIED_REGION},
       {}},
      {K::TOKEN_FILTER,
       P,
       true,
       "",
       {T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::RESHAPE, T::HALVES, T::BELOW, T::SELECT, T::REDUCE,
        T::CHUNK, T::POSITIONS, T::LOOP, T::PRECEDES, T::WHEN},
       {},
       {},
       false,
       {{{C::TOKEN_READS_MASK_OR_HISTORY}, {T::TAKE}, {}, {}}},
       "TokenPrograms.h admitTokenProgram, emitTokenSampleProgram; TokenStageHooks.h admitTokenStage, stagesOf",
       false,
       {},
       {C::LANE_INDEX_BRIDGE}},
      {K::TOKEN_SAMPLER,
       W,
       true,
       "",
       {T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::RESHAPE, T::SELECT},
       {},
       {},
       false,
       {},
       "TokenStageHooks.h:87-113 stagesOf (89-94: the whole-space stage), 121-185 admitTokenStage (125-130, 131-137), "
       "197-201 emitTokenStage; TokenTensorPrograms.h admitTokenTensorStage, tensorChecks, Program (the sampler); "
       "TokenPrograms.h graph library; ProgramAdmission.h:46-48 HasTensorizedCarriedRegion",
       true,
       {C::LANE_TENSORIZED_CARRIED_REGION},
       {}},
      {K::TOKEN_SAMPLER,
       P,
       true,
       "",
       {T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::RESHAPE, T::HALVES, T::BELOW, T::SELECT, T::REDUCE,
        T::CHUNK, T::POSITIONS, T::LOOP, T::PRECEDES, T::WHEN},
       {},
       {},
       false,
       {{{C::TOKEN_READS_MASK_OR_HISTORY}, {T::TAKE}, {}, {}},
        {{C::TOKEN_STORED_ROWS}, {T::TAKE}, {}, {}}},
       "TokenPrograms.h admitTokenProgram, emitTokenSampleProgram; TokenStageHooks.h admitTokenStage, stagesOf",
       false,
       {},
       {C::LANE_INDEX_BRIDGE}},

      // ── ATTENTION_BP ────────────────────────────────────────────────────────────────────────────
      // Translated route only, as for every entry. admitSlot plans the stages with dispatchStages (RDT:1833-1838),
      // whose family hook is dispatchAttentionBpStages (AttentionStageHooks.cpp:767-809, familyStages :905-907), then
      // admits each stage s through admitFamilyStage (RDT:1764-1766, AttentionBpStageHooks.h:127-131) =
      // attention_bp_stage::admitStagedProgram (AttentionBpStageHooks.h:69-125) over step s of the program.
      // Its first test (AttentionBpStageHooks.h:72-73) declines, before any token, a whole-space lane (WHOLE declines
      // by presentation; nothing lifts it) and a lane with no index bridge (POSITION requires LANE_INDEX_BRIDGE).
      // POSITION, per step of the program (the lane-independent attentionBpStagesOf list, AttentionBpTemplates.h:
      // 922-1050, whose primitive is attentionBpMathOf's step.math.primitive, :161-317; the traits only resize a
      // stage's lanes, attentionBpFixupReduceLanes AttentionStageHooks.cpp:754-765):
      //   every step     WIDEN, NARROW                       :77 (requireTokens, ahead of the step's graphs). The
      //                  body / operand-map / predicate admitGraph calls (:78-104) check expression ops, no TensorOp.
      //   CONTRACT step  :106-110 admitStreamedContract (KT:7037-7107) over the step's tuple and contractOrder:
      //     CONTRACT     KT:7043-7045 (a REJECTed CONTRACT declines before every branch)
      //     CHUNK, LOOP, WIDEN, NARROW, FILL, BROADCAST, RESHAPE, SELECT, BELOW   KT:7074-7076 (unconditional)
      //     REDUCE, HALVES   KT:7078-7079 when the lane expands CONTRACT for the call (CONTRACT_EXPANDED_FOR_CALL:
      //                  attention_bp_stage::contractExpands over the program's CONTRACT steps, :47-55, 107). The
      //                  step's GEMM program has no passes (matmulGemmProgram, :25-29), so KT:7096 returns before
      //                  KT:7098-7106; a call the lane does not expand asks the tuple rejection (KT:7063-7070), a
      //                  coverage check and not a token.
      //   REDUCE step    :111-121: REDUCE (admitPasses KT:3510-3513 over one SUM / MAX pass, passOf :15-19) and
      //                  CHUNK, LOOP, FILL, BROADCAST, RESHAPE, HALVES, SELECT, BELOW (:114-116).
      // Declines known from the dispatch (DISPATCH_DECLINED, conditionsOfAttentionBp): the planner's rejection (:75),
      // an empty stage list (RDT:1836-1837), a REDUCE step whose fold order has no valid two-level geometry (:117-120).
      {K::ATTENTION_BP, W, false, "whole-space-lane-declines-attention-backward-workspace:AttentionBpStageHooks.h-72-73",
       {}, {}, {}, false, {}, "", true, {}, {}},
      {K::ATTENTION_BP,
       P,
       true,
       "",
       {T::WIDEN, T::NARROW},
       {},
       {},
       false,
       {{{C::ATTENTION_BP_CONTRACT_STEP}, {T::CONTRACT, T::CHUNK, T::LOOP, T::FILL, T::BROADCAST, T::RESHAPE, T::SELECT, T::BELOW}, {}, {}},
        {{C::ATTENTION_BP_CONTRACT_STEP, C::CONTRACT_EXPANDED_FOR_CALL}, {T::REDUCE, T::HALVES}, {}, {}},
        {{C::ATTENTION_BP_REDUCE_STEP},
         {T::REDUCE, T::CHUNK, T::LOOP, T::FILL, T::BROADCAST, T::RESHAPE, T::HALVES, T::SELECT, T::BELOW},
         {},
         {}}},
       "AttentionBpStageHooks.h:69-125 admitStagedProgram (72-73, 75, 77, 106-121); AttentionBpStageHooks.h:25-55, "
       "127-131; KT:7037-7107 admitStreamedContract (7043-7046, 7074-7079, 7096); KT:3510-3513 admitPasses; "
       "RDT:1764-1766, 1833-1845; AttentionStageHooks.cpp:767-809, 905-907; AttentionBpTemplates.h:161-317, 922-1050",
       false,
       {},
       {C::LANE_INDEX_BRIDGE}},
      // ── CONVOLUTION ─────────────────────────────────────────────────────────────────────────────
      // Translated route only, as for every entry. admitStage reaches a CONVOLUTION dispatch's own branch after the
      // staged-part and position-program branches, which a CONVOLUTION row never takes (matmulPartOf answers only a
      // MATMUL dispatch, RDT:460-470; hasPositionProgram is false for the kind, impl/RowDispatch.cpp:2542-2552), and
      // there are three cases (RDT:1614-1616):
      //   im2col / col2im (isColumnConvolution)        admitColumns                  RDT:1062-1084
      //   every other convolution (forward, gradient, transposed, pooling)
      //                                                admitScheduledConvolution     RDT:1162-1232
      //   a separable convolution chained with its pointwise stage (CONVOLUTION_SEPARABLE_CHAIN) runs its parts and
      //   nothing else (RDT:1529-1548, RDS:109-203); each part is a plain forward or gradient-view convolution
      //   (dispatchSeparableConvolutionParts, impl/RowDispatch.cpp:3009) admitted by the second case.
      // Tokens, in admission order:
      //   admitColumns               OFFSET, TAKE, BROADCAST, FILL, NARROW, SELECT           RDT:1066-1067
      //                              col2im (`p.reverse`) also LOOP, WIDEN                    RDT:1068-1069
      //                              admitOffset asks OFFSET again                            RDT:1074
      //   admitScheduledConvolution  OFFSET, TAKE, BROADCAST, FILL, NARROW, WIDEN, SELECT, LOOP   RDT:1166-1168
      //                              admitOffset asks OFFSET again                            RDT:1173
      // Both cases ask the six tokens of the base; LOOP and WIDEN are asked by every case but im2col
      // (CONVOLUTION_ACCUMULATES). The rest of both admissions is expression-graph admission (admitGraph walks the
      // lane's ExprOp table and asks no TensorOp, KT:3023-3041), lane-type binding and the device's compute limits:
      // none is a token, and neither admission reads a lane capability. A staged convolution (RDS:233-260: on a
      // position lane a groups == 1 forward convolution whose GEMM needs staging runs a CONTRACT stage into plan
      // scratch and an epilogue stage) admits each stage through admitScheduledConvolution with the same tokens.
      // The groups == 1 GEMM variant is chosen by running admission (admitConvolutionGemm, RDT:1210-1230), but its
      // answer is a diagnostic only: the MAC loop is admitted whether the GEMM admits or not (RDT:1203-1209) and
      // admission returns "" after the diagnostic (RDT:1232). A token or a lane capability only the GEMM asks
      // (CONTRACT, CHUNK, POSITIONS, LaneIndexBridge) therefore never declines a row; the variant is a choice of the
      // emitted schedule (emitScheduledConvolution replays the same predicate, RDT:1262-1274), not an admission
      // requirement.
      // A dispatch whose stage plan is declined from the dispatch alone is DISPATCH_DECLINED (conditionsOfConvolution).
      // A carried-input (temporal) convolution -- causal_conv1d, causal_conv1d_with_prefix (ConvolutionSchedule.h's
      // ConvolutionCarry) -- is a mac-only dispatch: one positions stage per written output (RDS:237-251), each
      // admitted by admitScheduledConvolution's carried branch (admitCarriedConvolution, RDT:2204-2234) with the
      // tokens of the base plus WIDEN and, for the data output's fold, LOOP (CONVOLUTION_ACCUMULATES, which every
      // causal dispatch holds through its data output): OFFSET, TAKE, BROADCAST, FILL, NARROW, WIDEN, SELECT (RDT:2215-2217),
      // LOOP for the fold (RDT:2218-2219). Its per-prefix snapshot output (CONVOLUTION_PREFIX_SNAPSHOT) asks WHEN on a
      // lane that stores per position, the masked per-lane store that leaves the slots beyond actualLen as the caller
      // supplied them (RDT:2220-2225). A whole-space lane stores each output whole, so it asks nothing more: the
      // snapshot is SELECT(covered, element, 0) over the pre-zeroed zero native's not-FULLY_WRITING output leaves in
      // those slots (emitCarriedConvolution, the recurrent scan's checkpoint form), and SELECT and FILL are the base.
      // WHOLE: a separable chain's plan-owned intermediate is held in the whole-space value table, which reshapes it
      // back to the pointwise part's declared shape: RESHAPE (RDS programStages' separable branch,
      // traits.wholeSpaceReshapeLegal), the token MATMUL_STAGED_SCRATCH states for the same table.
      {K::CONVOLUTION,
       W,
       true,
       "",
       {T::OFFSET, T::TAKE, T::BROADCAST, T::FILL, T::NARROW, T::SELECT},
       {},
       {},
       false,
       {{{C::CONVOLUTION_ACCUMULATES}, {T::LOOP, T::WIDEN}, {}, {}},
        {{C::CONVOLUTION_SEPARABLE_CHAIN}, {T::RESHAPE}, {}, {}}},
       "RDT:1614-1616 admitStage CONVOLUTION; RDT:1062-1084 admitColumns (1066-1069, 1074); RDT:1162-1232 "
       "admitScheduledConvolution (1166-1168, 1173, 1203-1232); RDT:1529-1548 separable parts; "
       "RDT:2204-2234 admitCarriedConvolution (2215-2227); RDT:1884-1922 convolutionCarriedUses; "
       "ConvolutionSchedule.h emitCarriedConvolution (the whole-store snapshot select); "
       "RDS:139-305 dispatchStages (141, 151-154, 237-251, 252-305)"},
      {K::CONVOLUTION,
       P,
       true,
       "",
       {T::OFFSET, T::TAKE, T::BROADCAST, T::FILL, T::NARROW, T::SELECT},
       {},
       {},
       false,
       {{{C::CONVOLUTION_ACCUMULATES}, {T::LOOP, T::WIDEN}, {}, {}},
        {{C::CONVOLUTION_PREFIX_SNAPSHOT}, {T::WHEN}, {}, {}}},
       "RDT:1614-1616 admitStage CONVOLUTION; RDT:1062-1084 admitColumns (1066-1069, 1074); RDT:1162-1232 "
       "admitScheduledConvolution (1166-1168, 1173, 1179-1186, 1203-1232); RDT:1529-1548 separable parts; "
       "RDT:2204-2234 admitCarriedConvolution (2215-2227); RDT:1884-1922 convolutionCarriedUses; "
       "RDS:139-305 dispatchStages (141, 155-236, 237-251, 252-305)"},
      // ── WINDOW ──────────────────────────────────────────────────────────────────────────────────
      // WINDOW is a hook-dispatched family (RDT:1764-1766 visitFamilyKind -> admitFamilyStage, AH:1711-1721; stage
      // list familyStages AC:919-926 over WindowInvocation.h:17-20). AH = AttentionStageHooks.h, AC =
      // impl/AttentionStageHooks.cpp, PT = PoolingTemplates.h, ZT = ResizeTemplates.h.
      // Admission is one dry-run walk of each stage, window_family::Walk<Lane, false> (AH:1354-1404). Every
      // primitive the walk uses asks its token through Walk::token -> requireTokens (AH:1546-1550, KT:3044-3057),
      // and the emitting walk runs the identical program through Emitter::fill / widen / narrow / broadcast / map /
      // take / loop / offset (KT:3915-3956, 4158-4212, 4263-4274), so emission asks no TensorOp the admitting walk
      // does not. The walk's expression graphs go through admitGraph (KT:3023-3041), which asks no TensorOp; a
      // stream or type the lane does not cover is coverage (AH:1511-1513, bindLaneTypes), never a token. Neither
      // the walk nor familyStages reads a lane capability or a token mode.
      // WHOLE declines every dispatch by presentation (AC:920-922: a whole-tensor lane reaches pooling and resize
      // only through its API mappings, the mapped route this table does not state; AH:1713-1716 again). Nothing
      // lifts it. A registered platform helper is routing policy and never declines the dispatch (ADR-0201
      // Decision 4.4).
      {K::WINDOW, W, false, "whole-space-lane-declines-window-program:AttentionStageHooks.cpp-920-922", {}, {}, {}, false,
       {}, "", true, {}, {}},
      // POSITION: every stage, pooling or resize, asks these six through the walk (AH:1374-1404):
      //   OFFSET     Walk::position, the first call of run() (AH:1377, 1677-1688): token(OFFSET) :1679 and
      //              admitOffset :1683 (KT:3128-3131: requireTokens {OFFSET}); an expanded OFFSET's own
      //              primitives are the lane's
      //   FILL       Walk::integer (AH:1408-1412) -> fill (AH:1589-1593) token(FILL) :1590; run() builds
      //              integer(stage_.rows) at AH:1378
      //   BROADCAST  Walk::map (AH:1609-1611) token(BROADCAST) :1610, reached by run()'s `lt` (WindowProgram.h:46
      //              -> Walk::compare AH:1644-1654 -> map :1651) at AH:1378
      //   NARROW     run() stores through narrow (AH:1391-1393) -> token(NARROW) AH:1605
      //   WIDEN      Walk::take (AH:1504-1522) widens the loaded stream value at :1521 -> token(WIDEN) AH:1600
      //   TAKE       Walk::take token(TAKE) AH:1510
      // WIDEN and TAKE hold for every stage because every stage reads a stream with lane.take: each pooling stage
      // (scan PT:184, part 4's second pass PT:283-285, part 2's gather PT:323-326; poolingStagesOf PT:116-151 yields
      // only parts 0, 1, 2, 3, 4) and each resize stage (ZT:216 bicubic, ZT:308 area, ZT:335 same-shape copy,
      // ZT:357-366 nearest / bilinear; resizeStagesOf ZT:94-103 yields one such stage).
      // LOOP is the one token that varies with the program (AH:1476-1479, Walk::loop token(LOOP)): every pooling
      // stage runs one -- scan (PT:154-197, loop :173) is the body of parts 0, 1, 3 and 4, part 4 runs a second
      // loop (PT:272), part 2's gather runs its own (PT:307) -- and no resize stage calls lane.loop (ZT:203-371).
      // Keyed on WINDOW_POOLING.
      {K::WINDOW,
       P,
       true,
       "",
       {T::OFFSET, T::FILL, T::BROADCAST, T::NARROW, T::WIDEN, T::TAKE},
       {},
       {},
       false,
       {{{C::WINDOW_POOLING}, {T::LOOP}, {}, {}}},
       "RDT:1764-1766; AH:1354-1404 Walk (1377, 1378, 1393), 1476-1479 loop, 1504-1522 take (1510, 1521), "
       "1546-1550 token, 1589-1620 (1590, 1600, 1605, 1610), 1677-1688 position (1679, 1683), 1711-1721; "
       "AC:919-926; PT:116-151, 154-197 (173), 221-352 (272, 283, 307, 323); ZT:94-103, 203-371 (216, 308, "
       "335, 357-366); KT:3044-3057 requireTokens, 3128-3146 admitOffset"},
      // ── EINSUM ─────────────────────────────────────────────────────────────────────────────────
      // WHOLE: carriesRegion is false whenever the lane is whole-space (CSH:132-136) and admitFamilyStage returns
      // the lane reason before reading the plan (CSH:666-667). The tensorized-region trait is read only by
      // DENSE_RECURRENCE and RECURRENT_SCAN (CSH carriesRecurrenceRegion), so nothing lifts it.
      {K::EINSUM,
       W,
       false,
       "no-token-set:the-presentation-declines-every-dispatch:CarriedStageHooks.h-666-667-carriesRegion-132-136",
       {},
       {},
       {},
       false,
       {},
       "CSH:132-136 carriesRegion; CSH:662-694 admitFamilyStage EINSUM (666-667)",
       true,
       {},
       {}},
      // POSITION: admission runs once per stage of the einsum plan (RDT:1840-1845; CSH.cpp:396-408). A streamed
      // lane without the exact scalar index/value bridge declines every dispatch (carriesRegion, CSH:133-136; the
      // decline CSH:666-667): requiresLane LANE_INDEX_BRIDGE. The lane's foldOrder can also decline a whole-operand
      // sum (einsumFoldChunks, CSH.cpp:296-317, reached for every stage at CSH.cpp:382-386): a lane decline this
      // entry does not state.
      //   every stage         WIDEN, NARROW, BROADCAST                                          CSH:675-676
      //   one-operand stage   LOOP, FILL when it folds contracted labels                        CSH:680-681
      //                       (the sum graph, einsumSumGraph, is an expression graph)           CSH:682
      //   contraction stage   admitStreamedContract over a plain GEMM program                   CSH:686-689
      //     (the same call the MATMUL POSITION own-contraction branch makes; matmulGemmProgram has no passes,
      //     MatmulContract.cpp:518-542, so the passes branch KT:7096-7106 is not reached):
      //       CONTRACT legality (KT:7043-7045); CHUNK, LOOP, WIDEN, NARROW, FILL, BROADCAST, RESHAPE, SELECT,
      //       BELOW (KT:7074-7076); REDUCE, HALVES when the call is expanded (KT:7078-7079). `expand` is
      //       `!tables.tensors.emitsContract(POSITION_VECTORS)` for a dispatch that is not a MATMUL
      //       (RDT:2933-2936, KT:1517-1519, einsumContractOrder CSH:118-128, contractOrderFor RDS:841-860):
      //       CONTRACT_EXPANDED_FOR_CALL, supplied by the caller's provider.
      // A plan that is not ok, a scratch intermediate or an output geometry beyond INT64, or a stage naming an
      // undeclared intermediate declines on every lane before any token: DISPATCH_DECLINED. A whole-operand sum
      // (EINSUM_WHOLE_OPERAND_SUM) is planned only for a lane whose fold order is HOST_CHUNKS: the stage plan is
      // rejected for the device block order ("a whole-operand einsum sum folds in native's device reduce tree,
      // not one serial fold", CSH.cpp:314-315, through familyStages CSH.cpp:384-385).
      {K::EINSUM,
       P,
       true,
       "",
       {T::WIDEN, T::NARROW, T::BROADCAST},
       {},
       {},
       false,
       {{{C::EINSUM_REDUCTION_STAGE_FOLDS}, {T::LOOP, T::FILL}, {}, {}},
        {{C::EINSUM_CONTRACTION_STAGE},
         {T::CONTRACT, T::CHUNK, T::LOOP, T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::RESHAPE, T::SELECT, T::BELOW},
         {},
         {}},
        {{C::EINSUM_CONTRACTION_STAGE, C::CONTRACT_EXPANDED_FOR_CALL}, {T::REDUCE, T::HALVES}, {}, {}},
        {{C::EINSUM_WHOLE_OPERAND_SUM}, {}, {}, {}, false, {}, {C::LANE_FOLD_ORDER_HOST_CHUNKS}}},
       "CSH:662-694 admitFamilyStage EINSUM (666-667, 669-670, 675-676, 677-682, 683-690); CSH.cpp:286-317 "
       "einsumPlan, einsumFoldChunks (298, 314-315); CSH.cpp:379-410 familyStages (380-386, 391-405); CSH:118-128 "
       "einsumContractOrder; EinsumTemplates.h:111-230 einsumPlanOf; KT:7037-7107 admitStreamedContract "
       "(7043-7046, 7063-7080); KT:6705-6712 admitContractProgram; RDT:2933-2936 dispatchExpandsContract; "
       "KT:1517-1519 emitsContract; MatmulContract.cpp:518-542 matmulGemmProgram; RDS:841-860, 879-891",
       false,
       {},
       {C::LANE_INDEX_BRIDGE}},

      // ── TRIANGULAR_SOLVE ───────────────────────────────────────────────────────────────────────
      // WHOLE: carriesRegion is false whenever the lane is whole-space (CSH:132-136); admitFamilyStage returns the
      // lane reason first (CSH:544-545). Nothing lifts it.
      {K::TRIANGULAR_SOLVE,
       W,
       false,
       "no-token-set:the-presentation-declines-every-dispatch:CarriedStageHooks.h-544-545-carriesRegion-132-136",
       {},
       {},
       {},
       false,
       {},
       "CSH:132-136 carriesRegion; CSH:540-560 admitFamilyStage TRIANGULAR_SOLVE (544-545)",
       true,
       {},
       {}},
      // POSITION: one stage (CSH.cpp:341-354). A streamed lane without the exact scalar index/value bridge declines
      // every dispatch (CSH:133-136, 544-545): requiresLane LANE_INDEX_BRIDGE. Admission reads this entry
      // (admitFamilyStage TRIANGULAR_SOLVE, programAdmissionOn) and requires it through requireCarriedTokens,
      // unconditionally:
      //   LOOP, WIDEN, NARROW, BROADCAST
      // The substitution-step and diagonal-divide graphs (CSH:553-556) are expression graphs and ask no
      // TensorOp. A solve with a reason, a scratch geometry beyond INT64 or no output declines on every lane
      // before any token: DISPATCH_DECLINED.
      {K::TRIANGULAR_SOLVE,
       P,
       true,
       "",
       {T::LOOP, T::WIDEN, T::NARROW, T::BROADCAST},
       {},
       {},
       false,
       {},
       "CSH:540-560 admitFamilyStage TRIANGULAR_SOLVE (544-545, 547-548, 550-551, 553-556); CSH.cpp:159-178 "
       "triangularSolveGeometryOf, triangularSolveReason; CSH.cpp:341-354 familyStages (350-352); "
       "CSH.cpp:62-68 singleInvocationStage",
       false,
       {},
       {C::LANE_INDEX_BRIDGE}},

      // ── DENSE_RECURRENCE ───────────────────────────────────────────────────────────────────────
      // WHOLE: the kind is gated by carriesDenseRecurrenceRegion (CSH): a whole-space lane passes only when its class
      // declares a nested TensorizedCarriedRegionProvider (HasTensorizedCarriedRegion: LANE_TENSORIZED_CARRIED_REGION);
      // every other whole-space lane declines every dispatch (the CSH laneReason: acl, nnapi, onednn_graph). On a lane
      // that has it every program of the kind runs on the tensorized region (DenseRecurrenceTemplates.h
      // emitDenseRecurrenceTensorizedProgram: the SRU schedule, and the LSTM_LAYER / GRU / ELMAN_RNN cell schedule),
      // the independent (batch, hidden unit) cells at once as the elements of a [batch, hidden] iteration domain, the
      // recurrent state and every output the program scatters into as functional loop-carried tensors. The region asks
      // the provider's primitives and these tokens, which admission requires through requireCarriedTokens and emission
      // calls:
      //   LOOP        the time loop and the x-side / h-side contractions (the lane's sliced loop: realize between
      //               stages on a bounded-trace lane)
      //   WIDEN       the operand / carried-state widening to the compute type
      //   NARROW      the output narrowing before the unique-coordinate scatters
      //   FILL        the zero accumulators, the loop-carried output tensors, the gate-domain constants
      //   BROADCAST   the scalar seqLen / broadcast index over the iteration domain, the index arithmetic
      //   TAKE        the operand gathers at the (batch, hidden unit) coordinates, the state column read
      //   IOTA        the batch / hidden unit coordinates
      //   SELECT      only for a per-batch seqLen / maxTimeStep operand (DENSE_RECURRENCE_SEQ_LEN_MASK): the live
      //               freeze of the carried state, the zero of a dead step's output, the backward walk's time index
      //               and the empty-sequence zero of hLast / cLast
      // The SRU schedule asks the same without SELECT (it has no seqLen operand).
      {K::DENSE_RECURRENCE,
       W,
       true,
       "",
       {T::LOOP, T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::TAKE, T::IOTA},
       {},
       {},
       false,
       {{{C::DENSE_RECURRENCE_SEQ_LEN_MASK}, {T::SELECT}, {}, {}}},
       "CSH HasTensorizedCarriedRegion, carriesDenseRecurrenceRegion, laneReason; CSH admitFamilyStage / "
       "emitFamilyStage DENSE_RECURRENCE (whole-space branch: tensorizedDenseRecurrenceRegion); DRT "
       "emitDenseRecurrenceTensorizedProgram, emitDenseRecurrenceTensorizedSruProgram, "
       "emitDenseRecurrenceTensorizedCellProgram (SELECT: hasSeqLenMask); TCR TensorizedCarriedRegion",
       true,
       {C::LANE_TENSORIZED_CARRIED_REGION},
       {}},
      // POSITION: one stage (CSH.cpp:356-377). A streamed lane without the exact scalar index/value bridge
      // declines every dispatch (carriesDenseRecurrenceRegion is carriesRegion off a whole-space lane, CSH:146-147;
      // the decline CSH:584-585): requiresLane LANE_INDEX_BRIDGE. A position lane's admission reads this entry
      // (admitFamilyStage DENSE_RECURRENCE, programAdmissionOn) and requires it through requireCarriedTokens; the
      // whole-space branch reads the WHOLE entry above (TAKE / IOTA added, SELECT for a seqLen operand):
      //   LOOP, WIDEN, NARROW, FILL, BROADCAST   unconditional
      // The mac / add / mul / round / live / advance graphs (denseRecurrenceGraphUses, CSH:603-618) are
      // expression graphs and ask no TensorOp. A program with a reason (denseRecurrenceReason) or no output
      // declines on every lane before any token: DISPATCH_DECLINED. The runtime-loop state ring is built only off
      // a whole-space lane (CSH.cpp:368), so a ring beyond INT64 declines on this presentation only: the
      // DENSE_RECURRENCE_SCRATCH_EXCEEDS_INT64 block, which nothing lifts.
      {K::DENSE_RECURRENCE,
       P,
       true,
       "",
       {T::LOOP, T::WIDEN, T::NARROW, T::FILL, T::BROADCAST},
       {},
       {},
       false,
       {{{C::DENSE_RECURRENCE_SCRATCH_EXCEEDS_INT64}, {}, {}, {}, true, {}, {}}},
       "CSH:580-622 admitFamilyStage DENSE_RECURRENCE (584-585, 591-592, 594-600, 603-618); CSH.cpp:182-282 "
       "denseRecurrenceGeometryOf, denseRecurrenceReason; CSH.cpp:356-377 familyStages (358-359, 368-375); "
       "CSH.cpp:62-68 singleInvocationStage",
       false,
       {},
       {C::LANE_INDEX_BRIDGE}},

      // ── COMPACTION ─────────────────────────────────────────────────────────────────────────────
      // WHOLE. familyStages of COMPACTION (IWH.cpp:270-289) plans, on a whole-space lane, only the selection form and
      // the coordinate gather; every other form is rejectedStages(kWholeSpaceStages) before any stage is admitted and
      // so before any token (emission mirrors it):
      //   MEMBERSHIP, COUNT, REPLACE, the key GATHER (unique, unique_with_counts, listdiff)   declined
      //   the coordinate gather (WHERE_COORDINATES, WHERE_NP one-input)                         no TensorOp
      //   the selection form                                                                    tokens below
      // COORDINATE GATHER: admitFamilyStage asks only lane.wholeSpaceCoordinatesReason(program.c); no requireTokens
      // call is on this path. The stage exists only on a lane that sizes data-dependent extents (familyStages), and a
      // lane without the hook declines it (wholeSpaceReason): both are lane prerequisites.
      // SELECTION: admitFamilyStage chooses by wholeOperandSelection, a per-call fact of the lane's RESHAPE / BROADCAST
      // tokens (and the dim-0 mask length):
      //   whole-operand branch (admitWholeOperandSelection)  WIDEN, SELECT, + RESHAPE if c.rowSelection, + BROADCAST if
      //                                                      the held condition, x or y shape differs
      //   per-position branch                                OFFSET, FILL, TAKE, WIDEN, SELECT (compactionStageTokens
      //                                                      SELECT, and OFFSET again in admitPosition)
      // WIDEN and SELECT are in both branches, so they are stated for the form alone: a selection dispatch whose lane
      // states neither per-call fact still answers {WIDEN, SELECT}; a real lane states exactly one of them.
      // The dataDependentExtents decline (admitDispatch) is the kind-agnostic slot rule SLOT_DYNAMIC_OUTPUT_SIZE
      // (programSlotRules), not a block here. A program that is unsupported declines before any token on every lane
      // (DISPATCH_DECLINED).
      {K::COMPACTION,
       W,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::COMPACTION_PER_POSITION_ONLY}, {}, {}, {}, true, {}, {}},
        {{C::COMPACTION_COORDINATE_GATHER},
         {},
         {},
         {},
         false,
         {},
         {C::LANE_DATA_DEPENDENT_EXTENTS, C::LANE_WHOLE_SPACE_COORDINATES_FOR_CALL}},
        {{C::COMPACTION_SELECTS}, {T::WIDEN, T::SELECT}, {}, {}},
        {{C::COMPACTION_SELECTS, C::COMPACTION_SELECT_BY_OPERANDS_FOR_CALL, C::COMPACTION_SELECT_ROW_MASK},
         {T::RESHAPE},
         {},
         {}},
        {{C::COMPACTION_SELECTS, C::COMPACTION_SELECT_BY_OPERANDS_FOR_CALL, C::COMPACTION_SELECT_OPERANDS_DIFFER},
         {T::BROADCAST},
         {},
         {}},
        {{C::COMPACTION_SELECTS, C::COMPACTION_SELECT_BY_POSITION_FOR_CALL}, {T::OFFSET, T::FILL, T::TAKE}, {}, {}}},
       "IndexedWriteStageHooks.cpp familyStages (COMPACTION), compactionStageTokens, kWholeSpaceStages; "
       "IndexedWriteStageHooks.h HasWholeSpaceCoordinates, wholeSpaceCoordinateStage, wholeOperandSelectionTokens, "
       "wholeOperandSelection, admitWholeOperandSelection, admitFamilyStage (COMPACTION), admitUse, admitPosition; "
       "CompactionTemplates.h compactionProgramOf"},
      // POSITION: admission reads this entry (IWH admitFamilyStage COMPACTION, programAdmissionOn): every stage asks
      // the dispatch's union through admitUse, which admits exactly what each stage's compactionStageTokens list did,
      // since the slot needs every stage and no position lane supplies a token. compactionStagesOf
      // (CompactionTemplates.h:458-498) plans the stages per form, and admitPosition asks OFFSET. Every stage's list starts {OFFSET, FILL}. The stage list always holds the stages named
      // for the form, so each branch below is a property of the program:
      //   MEMBERSHIP, always false    NARROW                                           IWH.cpp:210
      //   MEMBERSHIP, live            TAKE, SELECT, WIDEN, NARROW, BROADCAST, LOOP     IWH.cpp:211
      //   SELECT form                 TAKE, WIDEN, SELECT                              IWH.cpp:214
      //   a scan form (FLAGS, SCAN_SEED, SCAN_STEP are always in it)
      //                               TAKE, WIDEN, SELECT, NARROW                      IWH.cpp:216, 221
      //   the gather form             LOOP (GATHER)                                    IWH.cpp:227
      //   unique / unique_counts / listdiff  LOOP, BROADCAST (FLAGS)                   IWH.cpp:217-218
      // (COUNT, REPLACE, INVERSE and unique_counts' GATHER add only tokens already in these sets.) A program
      // that is unsupported declines before any token: DISPATCH_DECLINED (IWH.cpp:272, IWH:535). The lane trait
      // dataDependentExtents declines a dispatch that carries OP_TRAIT_DYNAMIC_OUTPUT_SIZE (admitDispatch, before the
      // kind is consulted): the kind-agnostic slot rule SLOT_DYNAMIC_OUTPUT_SIZE (programSlotRules), not a block here.
      {K::COMPACTION,
       P,
       true,
       "",
       {T::OFFSET, T::FILL},
       {},
       {},
       false,
       {{{C::COMPACTION_MEMBERSHIP_ALWAYS_FALSE}, {T::NARROW}, {}, {}},
        {{C::COMPACTION_MEMBERSHIP_LIVE}, {T::TAKE, T::SELECT, T::WIDEN, T::NARROW, T::BROADCAST, T::LOOP}, {}, {}},
        {{C::COMPACTION_SELECTS}, {T::TAKE, T::WIDEN, T::SELECT}, {}, {}},
        {{C::COMPACTION_SCANS}, {T::TAKE, T::WIDEN, T::SELECT, T::NARROW}, {}, {}},
        {{C::COMPACTION_GATHERS}, {T::LOOP}, {}, {}},
        {{C::COMPACTION_COMPARES_KEYS}, {T::LOOP, T::BROADCAST}, {}, {}},
        {{C::COMPACTION_NMS},
         {T::LOOP, T::WHEN, T::WIDEN, T::NARROW, T::BROADCAST},
         {},
         {},
         false,
         {},
         {C::LANE_INDEX_BRIDGE}}},
       "IWH.cpp:203-232 compactionStageTokens, 270-289 familyStages; CompactionTemplates.h:310-318, 376-395, 458-498; "
       "IWH:155-203 admitUse, 263-275 admitPosition, 531-553"},

      // ── SCATTER_UPDATE ─────────────────────────────────────────────────────────────────────────
      // Admission reads this entry (IWH admitFamilyStage SCATTER_UPDATE, programAdmissionOn): the tokens
      // emitScatterUpdateOwnerComputes runs, required token by token by admitUse; admitPosition asks OFFSET. No
      // whole-space gate (its stage plan, IWH.cpp familyStages SCATTER_UPDATE, is one stage on every lane), so both
      // presentations.
      {K::SCATTER_UPDATE,
       W,
       true,
       "",
       {T::OFFSET, T::TAKE},
       {},
       {},
       false,
       {{{C::SCATTER_UPDATE_FOLDS}, {T::SELECT}, {}, {}},
        {{C::SCATTER_UPDATE_CONVERTS}, {T::WIDEN, T::NARROW}, {}, {}},
        {{C::SCATTER_UPDATE_LOOPED}, {T::LOOP, T::BROADCAST}, {}, {}}},
       "ScatterUpdateTemplates.h emitScatterUpdateOwnerComputes; IWH.cpp familyStages SCATTER_UPDATE; IWH admitUse, "
       "admitPosition, admitFamilyStage SCATTER_UPDATE"},
      {K::SCATTER_UPDATE,
       P,
       true,
       "",
       {T::OFFSET, T::TAKE},
       {},
       {},
       false,
       {{{C::SCATTER_UPDATE_FOLDS}, {T::SELECT}, {}, {}},
        {{C::SCATTER_UPDATE_CONVERTS}, {T::WIDEN, T::NARROW}, {}, {}},
        {{C::SCATTER_UPDATE_LOOPED}, {T::LOOP, T::BROADCAST}, {}, {}}},
       "ScatterUpdateTemplates.h emitScatterUpdateOwnerComputes; IWH.cpp familyStages SCATTER_UPDATE; IWH admitUse, "
       "admitPosition, admitFamilyStage SCATTER_UPDATE"},

      // ── OPTIMIZER_UPDATER ──────────────────────────────────────────────────────────────────────
      // One positions stage on every lane (USH:13-16, KT:2835-2844). admitFamilyStage walks the update program once
      // (USH:36-89, 251-257); every token below is a token(op) call (USH:201-206) of a Walk callback the program
      // (OUC:429-463) reaches. S = storage is HALF / BFLOAT16 (isNarrowFloat); compute is FLOAT32 for every storage
      // but DOUBLE (OUC:52-54).
      //   S: cast storage -> compute on every role read (WIDEN), hold = cast(cast(x, compute, storage), storage,
      //      compute) in every arithmetic helper (OUC:340: NARROW, WIDEN), the role write (NARROW)   USH:103-129
      //   FLOAT32 with a double step (ada_max; the tensor bias correction): cast compute -> DOUBLE (WIDEN) and
      //      back (NARROW)                                                  OUC:79-84, 375-389; USH:103-129
      //   a tensor hyperparameter's cast to storage: WIDEN when it widens (a narrow float, or a narrower type),
      //      NARROW when it narrows                                         OUC:343-344; USH:73, 103-129
      //   FILL: literal() (USH:94) for every plan-constant update (a coefficient is read, USH:74-78), and for a
      //      tensor update except sgd (constant, oneMinus, the guard's zero: OUC:103-111)
      //   SELECT: ada_max / ams_grad maximum (OUC:250, 291, 304); a tensor update's epsilon guard and NaN/Inf
      //      fallback (OUC:104-110; USH:141, 152)
      //   BROADCAST: a WHOLE lane broadcasts each tensor hyperparameter it reads (USH:70); a POSITION lane asks none.
      // A dispatch whose describer declined, or whose kind has no program, is DISPATCH_DECLINED. The state-role
      // reads and writes, and every arithmetic op, go through admitGraph (expression column).
      {K::OPTIMIZER_UPDATER,
       W,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::UPDATER_STORAGE_NARROW}, {T::WIDEN, T::NARROW}, {}, {}},
        {{C::UPDATER_DOUBLE_STEPS}, {T::WIDEN, T::NARROW}, {}, {}},
        {{C::UPDATER_HYPER_WIDENS}, {T::WIDEN}, {}, {}},
        {{C::UPDATER_HYPER_NARROWS}, {T::NARROW}, {}, {}},
        {{C::UPDATER_FILLS}, {T::FILL}, {}, {}},
        {{C::UPDATER_SELECTS}, {T::SELECT}, {}, {}},
        {{C::UPDATER_TENSOR_HYPERPARAMETERS}, {T::BROADCAST}, {}, {}}},
       "USH:13-16, 36-89, 91-155, 201-206, 251-257; OUC:52-54, 79-84, 98-162, 240-323, 330-389, 429-463; "
       "RowDispatchSelect.cpp:2490-2527; KT:2835-2844"},
      // POSITION: the same tokens without the BROADCAST block. A lane without the exact scalar index/value bridge
      // declines every dispatch (USH:40-42): requiresLane LANE_INDEX_BRIDGE; a whole-space lane never reads it.
      {K::OPTIMIZER_UPDATER,
       P,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::UPDATER_STORAGE_NARROW}, {T::WIDEN, T::NARROW}, {}, {}},
        {{C::UPDATER_DOUBLE_STEPS}, {T::WIDEN, T::NARROW}, {}, {}},
        {{C::UPDATER_HYPER_WIDENS}, {T::WIDEN}, {}, {}},
        {{C::UPDATER_HYPER_NARROWS}, {T::NARROW}, {}, {}},
        {{C::UPDATER_FILLS}, {T::FILL}, {}, {}},
        {{C::UPDATER_SELECTS}, {T::SELECT}, {}, {}}},
       "USH:13-16, 36-89, 91-155, 201-206, 251-257; OUC:52-54, 79-84, 98-162, 240-323, 330-389, 429-463; "
       "RowDispatchSelect.cpp:2490-2527; KT:2835-2844",
       false,
       {},
       {C::LANE_INDEX_BRIDGE}},

      // ── RANDOM_GENERATION ──────────────────────────────────────────────────────────────────────
      // admitFamilyStage (RandomStageHooks.h) plans the dispatch (randomFamilyPlanOf, impl/RandomStageHooks.cpp: a
      // function of the row, the slot and the runtime-state binding, no lane) and, for a plan that is ok and
      // non-empty, walks the program with Walk<Lane, false>; token(op) is the one requireTokens call. Every
      // conversion (Walk::convert, Walk::draw, Walk::as) asks NARROW and WIDEN, which every walked plan already asks,
      // so the token set needs no dtype, index-width or conversion-pair condition:
      //   WALKS          FILL, NARROW, OFFSET, WIDEN: OFFSET from Walk::position (every program's POSITION), FILL from a
      //                  constant / argument / Walk::fixedPosition in every program, WIDEN + NARROW from the draw, the load
      //                  and the store
      //   DRAWS          Walk::loadState: TAKE, BROADCAST (FILL, WIDEN already asked); plan.draws
      //   READS_OPERAND  Walk::load: TAKE
      //   SELECTS        Walk::predicateOf, the SELECT op, Walk::repeat's per-carry select: SELECT
      //   LOOPS          Walk::repeat -> Walk::loop: LOOP
      //   PERMUTES       Walk::permutationProgram (random_shuffle of two or more rows; the program's own loads of the
      //                  input are READS_OPERAND's TAKE). The permutation program draws and swaps at calculated slots
      //                  of an index permutation, and its presentations differ:
      //                    streamed  the stages of randomPermutationStages over a computed-address INT64 scratch
      //                              (Walk::permutationStage, LaneComputedScratch.h): FILL, TAKE, WIDEN, NARROW, the
      //                              level loops' LOOP, the masked selects' SELECT, and WHEN for a swap (a per-lane
      //                              predicate). The scratch address is a Value converted to an Index, which a lane
      //                              without the exact index/value bridge cannot do: requiresLane LANE_INDEX_BRIDGE.
      //                    whole     one stage that carries the permutation as a loop-carried tensor
      //                              (Walk::tensorizedPermutation, TensorizedPermutationRegion.h): the same tokens but
      //                              WHEN (a swap is two gathers and two unique scatters of the carried region). Its loops
      //                              are cut into the slices randomPermutationSlices plans for the trace extent the lane's
      //                              provider declares (TensorizedTraceRounds: unbounded for a device loop, finite for an
      //                              unrolled one), so the extent decides where a slice ends and never whether the program
      //                              is admitted, whatever the number of rows. A whole-space lane holds no scratch address
      //                              space, so it declines every permutation unless it declares a
      //                              TensorizedCarriedRegionProvider (HasTensorizedCarriedRegion):
      //                              LANE_TENSORIZED_CARRIED_REGION lifts the decline.
      // Every other set is the same on both presentations: no input-write, output-read, fold-order or chunk fact is
      // read by RandomStageHooks.h. An empty output admits with no token (no condition holds, so the answer is
      // DECLARED and empty); a plan with a reason declines on every lane before any token (DISPATCH_DECLINED). The
      // scalar ops of the draw and of the schedule's expressions are not transcribed (expressionColumnsDeclared
      // false).
      {K::RANDOM_GENERATION,
       W,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::RANDOM_WALKS}, {T::FILL, T::NARROW, T::OFFSET, T::WIDEN}, {}, {}},
        {{C::RANDOM_DRAWS}, {T::TAKE, T::BROADCAST}, {}, {}},
        {{C::RANDOM_READS_OPERAND}, {T::TAKE}, {}, {}},
        {{C::RANDOM_SELECTS}, {T::SELECT}, {}, {}},
        {{C::RANDOM_LOOPS}, {T::LOOP}, {}, {}},
        // A block states a decline or tokens, never both (validated below): the permutation's presentation
        // decline, lifted by a lane with a tensorized carried region, is one block, and the tokens that lane
        // then needs are a second block keyed on the same lane condition (`allOf` may name LANE conditions).
        {{C::RANDOM_PERMUTES}, {}, {}, {}, true, {C::LANE_TENSORIZED_CARRIED_REGION}, {}},
        {{C::RANDOM_PERMUTES, C::LANE_TENSORIZED_CARRIED_REGION},
         {T::FILL, T::TAKE, T::SELECT, T::LOOP, T::NARROW, T::WIDEN},
         {},
         {}}},
       "RandomStageHooks.h admitFamilyStage, Walk (token, convert, position, load, loadState, draw, predicateOf, "
       "primitive, repeat, loop, permutationProgram, tensorizedPermutation); impl/RandomStageHooks.cpp "
       "randomFamilyPlanOf, familyStages, randomPermutationSlices; RandomGenerationContract.h "
       "emitRandomGenerationSchedule; TensorizedPermutationRegion.h; TensorizedCarriedRegion.h TensorizedTraceRounds; "
       "CarriedStageHooks.h HasTensorizedCarriedRegion; KernelTemplates.h requireTokens"},
      // POSITION: the same blocks; only the permutation's differ (a streamed lane runs its stages over a scratch).
      {K::RANDOM_GENERATION,
       P,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::RANDOM_WALKS}, {T::FILL, T::NARROW, T::OFFSET, T::WIDEN}, {}, {}},
        {{C::RANDOM_DRAWS}, {T::TAKE, T::BROADCAST}, {}, {}},
        {{C::RANDOM_READS_OPERAND}, {T::TAKE}, {}, {}},
        {{C::RANDOM_SELECTS}, {T::SELECT}, {}, {}},
        {{C::RANDOM_LOOPS}, {T::LOOP}, {}, {}},
        {{C::RANDOM_PERMUTES}, {T::FILL, T::TAKE, T::SELECT, T::LOOP, T::WHEN, T::NARROW, T::WIDEN}, {}, {}, false, {},
         {C::LANE_INDEX_BRIDGE}}},
       "RandomStageHooks.h admitFamilyStage, Walk (token, convert, position, load, loadState, draw, predicateOf, "
       "primitive, repeat, loop, permutationProgram, permutationStage, whenPerLane); impl/RandomStageHooks.cpp "
       "randomFamilyPlanOf, familyStages, randomPermutationStages; LaneComputedScratch.h; "
       "RandomGenerationContract.h emitRandomGenerationSchedule; KernelTemplates.h requireTokens"},

      // ── SCATTER_INDEX ──────────────────────────────────────────────────────────────────────────
      // Admission reads this entry (IWH admitFamilyStage SCATTER_INDEX, programAdmissionOn): the tokens
      // emitScatterIndexOwnerComputes runs, required token by token by admitUse; admitPosition asks OFFSET. The
      // (indexStorage -> index) / (updatesStorage -> storage) NARROW checks in the same hook are coverage, as
      // are a segment program's (updatesStorage -> compute) WIDEN, (index -> compute) NARROW and
      // (compute -> storage) NARROW.
      // One program on every lane, one value stage (IWH.cpp familyStages SCATTER_INDEX); a row-shaped GRADIENT
      // adds an ids-copy stage, whose TAKE and NARROW the same list covers. The conditions are
      // conditionsOfScatterIndex's, over the program the hook builds:
      //   OFFSET                      always
      //   TAKE                        data >= 0                 FILL, NARROW    data < 0
      //   TAKE, NARROW, BROADCAST, SELECT, LOOP   rows != 0
      //   WIDEN                       rows != 0 && (opCode != 6 || accumulates() || segmented() || rowShaped())
      //   FILL                        rows != 0 && accumulates()
      // A segment program (emitSegmentOwnerComputes) builds a fresh output (data < 0): its accumulator and
      // row-count seeds are the FILLs of that condition, and its empty-value result for a program with no
      // rows is FILL then NARROW.
      {K::SCATTER_INDEX,
       W,
       true,
       "",
       {T::OFFSET},
       {},
       {},
       false,
       {{{C::SCATTER_INDEX_BASE_OPERAND}, {T::TAKE}, {}, {}},
        {{C::SCATTER_INDEX_FRESH_OUTPUT}, {T::FILL, T::NARROW}, {}, {}},
        {{C::SCATTER_INDEX_HAS_ROWS}, {T::TAKE, T::NARROW, T::BROADCAST, T::SELECT, T::LOOP}, {}, {}},
        {{C::SCATTER_INDEX_FOLDS_VALUES}, {T::WIDEN}, {}, {}},
        {{C::SCATTER_INDEX_ACCUMULATES}, {T::FILL}, {}, {}},
        // RUNTIME_ROW_LOOPS (ADR-0194): requireRuntimeLoop, on either presentation.
        {{C::RUNTIME_ROW_LOOPS}, {}, {}, {}, false, {}, {C::LANE_RUNTIME_LOOP_ROUNDS}}},
       "ScatterIndexTemplates.h emitScatterIndexOwnerComputes; IWH.cpp familyStages SCATTER_INDEX; IWH admitUse, "
       "admitPosition, admitFamilyStage SCATTER_INDEX"},
      // READS_SHAPE_TABLE (ADR-0194): the per-position presentation decomposes operand positions through run-time
      // extents (readShapeTableExtents), across the exact scalar index bridge; the table's words the program reads
      // are TAKE / NARROW / FILL / BROADCAST of the blocks above.
      {K::SCATTER_INDEX,
       P,
       true,
       "",
       {T::OFFSET},
       {},
       {},
       false,
       {{{C::SCATTER_INDEX_BASE_OPERAND}, {T::TAKE}, {}, {}},
        {{C::SCATTER_INDEX_FRESH_OUTPUT}, {T::FILL, T::NARROW}, {}, {}},
        {{C::SCATTER_INDEX_HAS_ROWS}, {T::TAKE, T::NARROW, T::BROADCAST, T::SELECT, T::LOOP}, {}, {}},
        {{C::SCATTER_INDEX_FOLDS_VALUES}, {T::WIDEN}, {}, {}},
        {{C::SCATTER_INDEX_ACCUMULATES}, {T::FILL}, {}, {}},
        {{C::READS_SHAPE_TABLE}, {}, {}, {}, false, {}, {C::LANE_INDEX_BRIDGE}},
        {{C::RUNTIME_ROW_LOOPS}, {}, {}, {}, false, {}, {C::LANE_RUNTIME_LOOP_ROUNDS}}},
       "ScatterIndexTemplates.h emitScatterIndexOwnerComputes; IWH.cpp familyStages SCATTER_INDEX; IWH admitUse, "
       "admitPosition, admitFamilyStage SCATTER_INDEX"},

      // ── LINALG ─────────────────────────────────────────────────────────────────────────────────
      // The dense factorizations (lu, cholesky, qr, solve, matrix_determinant, log_matrix_determinant) are a carried
      // family: one invocation per matrix of the batch, its working matrix, permutation and column staging a slice of
      // one plan scratch slot, read and written at addresses the program computes (the pivot row a search chose:
      // ADR-0184's store at a computed index, here CarriedRegion::scratchStore through LaneComputedScratch and the exact
      // Value-to-Index bridge; LinalgTemplates.h).
      // WHOLE: carriesRegion is false whenever the lane is whole-space (CSH:137-141); admitFamilyStage returns the lane
      // reason first (CSH:745-748). A whole-tensor lane holds no per-invocation scratch addressed at a computed index.
      // Nothing lifts it.
      {K::LINALG,
       W,
       false,
       "no-token-set:the-presentation-declines-every-dispatch:CarriedStageHooks.h-745-748-carriesRegion-137-141",
       {},
       {},
       {},
       false,
       {},
       "CSH:137-141 carriesRegion; CSH:738-767 admitFamilyStage LINALG (745-748)",
       true,
       {},
       {}},
      // POSITION: one stage (CSH.cpp:418-428). A streamed lane without the exact scalar index/value bridge declines
      // every dispatch (CSH:137-141, 745-748): requiresLane LANE_INDEX_BRIDGE. Admission reads this entry
      // (admitFamilyStage LINALG, programAdmissionOn) and requires it through requireCarriedTokens, unconditionally:
      //   LOOP        the pivot search, the row swap, the elimination, the substitution and the sum loops
      //   WIDEN       the operand and scratch reads to the compute type
      //   NARROW      the operand and scratch stores, and a pivot row's number to its INT64 position (indexOfValue)
      //   BROADCAST   every graph's value (kernel_templates::Emitter::map broadcasts its result)
      //   FILL        the program's constants
      // The graphs linalgGraphUses lists (the arithmetic of each T operation, the pivot comparisons, the gate flags) are
      // expression graphs and ask no TensorOp. A dispatch carried::linalgReason declines -- the contract's own reason,
      // svd (no central program states its native arithmetic), matrix_inverse and lstsq wherever a native kernel
      // exists (their products are native's GEMM), a missing operand or output, an order beyond the work type's exact
      // integers, a scratch geometry beyond INT64 -- declines on every lane before any token: DISPATCH_DECLINED.
      {K::LINALG,
       P,
       true,
       "",
       {T::LOOP, T::WHEN, T::WIDEN, T::NARROW, T::BROADCAST, T::FILL},
       {},
       {},
       false,
       {},
       "CSH:738-767 admitFamilyStage LINALG (745-748, 750-753, 755-763); CSH.cpp:183-241 linalgGeometryOf, linalgReason; "
       "CSH.cpp:418-428 familyStages (421-426); CSH.cpp:62-68 singleInvocationStage; CSH:282-284 indexOfValue; "
       "LinalgTemplates.h linalgGraphUses, emitLinalgProgram",
       false,
       {},
       {C::LANE_INDEX_BRIDGE}},

      // ── CTC ────────────────────────────────────────────────────────────────────────────────────
      // ctc_loss / ctc_loss_grad: the forward-backward lattice is ONE central carried-region composition
      // (CtcLatticeTemplates.h; the hooks are CtcStageHooks.h; ADR-0184 decision 3 retired the delegation-only kind). A
      // lane's registered vendor mapping of the call (CTC/1) is taken in admitSlot before any stage is planned and is
      // not stated here. Both presentations run the one set of graphs (ctcLatticeGraphUses), which are expression graphs
      // and ask no TensorOp: the streamed lane one invocation per batch element, the whole-space lane every sample's
      // lattice row at once.
      // WHOLE: carriesRecurrenceRegion is the tensorized carried region (HasTensorizedCarriedRegion:
      // LANE_TENSORIZED_CARRIED_REGION); a whole-space lane without it (acl, nnapi, onednn_graph) declines every
      // dispatch (CtcStageHooks.h admitFamilyStage, ctc_stage::laneReason). On a lane that has it the program runs on the
      // tensorized region (CtcLatticeTemplates.h emitCtcTensorized) over the domain [batch, 2 * labels + 1], the alpha /
      // beta states and the alpha / alpha + beta histories functional loop-carried tensors. The region asks the
      // provider's primitives and these tokens, which admission requires through requireCarriedTokens and emission
      // calls:
      //   LOOP        the forward frame loop, the backward frame loop (ctc_loss_grad) and the per-class fold rounds
      //   WIDEN       the operand and carried-state widening to the compute type (a HALF / BFLOAT16 sample computes in
      //               FLOAT, rounding where native's own type rounds)
      //   NARROW      the output narrowing before the one whole store
      //   FILL        the -infinity / zero carried tensors, the folded table's start and the gate-domain constants
      //   BROADCAST   every graph's value, the loop ordinal presented over a domain and the index arithmetic
      //   TAKE        the label / logits operand gathers at the data-dependent (sample, frame, class) coordinates
      //   IOTA        the sample, state, frame and class coordinates of the iteration domains
      //   SELECT      the window / skip / empty-sample masks and the state frozen past a sample's last frame
      {K::CTC,
       W,
       true,
       "",
       {T::LOOP, T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::TAKE, T::IOTA, T::SELECT},
       {},
       {},
       false,
       {},
       "CtcStageHooks.h admitFamilyStage / emitFamilyStage CTC (whole-space branch: TensorizedRegion), "
       "ctc_stage::laneReason; CtcStageHooks.cpp ctc_stage::reasonOf, familyStages; CtcLatticeTemplates.h "
       "emitCtcTensorized, ctcLatticeGraphUses; CSH TensorizedRegion",
       true,
       {C::LANE_TENSORIZED_CARRIED_REGION},
       {}},
      // POSITION: one stage, one invocation per batch element (CtcStageHooks.cpp familyStages). A streamed lane without
      // the exact scalar index/value bridge declines every dispatch (carriesRecurrenceRegion): requiresLane
      // LANE_INDEX_BRIDGE. Admission reads this entry (admitFamilyStage CTC, programAdmissionOn) and requires it through
      // requireCarriedTokens, unconditionally:
      //   LOOP        the frame loops and the state loops (alpha, beta, the per-class gradient fold)
      //   WIDEN       the operand and scratch reads to the compute type
      //   NARROW      the output and scratch stores
      //   FILL        the program's constants (-infinity, zero, the gate-domain counters)
      //   BROADCAST   every graph's value (kernel_templates::Emitter::map broadcasts its result)
      //   SELECT      the window / skip / empty-sample masks and the neighbour reads of a state without a predecessor
      // The lattice step, skip step, log-sum-exp, accumulate, gradient and every gate graph (ctcLatticeGraphUses) are
      // expression graphs and ask no TensorOp. A dispatch ctc_stage::reasonOf declines -- the contract's own reason, an op
      // without a lattice (beam search, greedy decoding), operands native's own checks would reject, labels with no
      // columns, a geometry or scratch beyond INT64 -- declines on every lane before any token: DISPATCH_DECLINED.
      {K::CTC,
       P,
       true,
       "",
       {T::LOOP, T::WIDEN, T::NARROW, T::FILL, T::BROADCAST, T::SELECT},
       {},
       {},
       false,
       {},
       "CtcStageHooks.h admitFamilyStage / emitFamilyStage CTC (streamed branch: CarriedRegion); CtcStageHooks.cpp "
       "ctc_stage::reasonOf, familyStages; CtcLatticeTemplates.h emitCtcStreamed, ctcLatticeGraphUses; CSH CarriedRegion",
       false,
       {},
       {C::LANE_INDEX_BRIDGE}},

      // ── SPATIAL_TRANSFORM ──────────────────────────────────────────────────────────────────────
      // affine_grid / grid_sample have family hooks (FamilyStageHooks.h:51), and no kind is delegation-only any more
      // (CTC moved onto the carried-region primitives, ADR-0184 decision 3). One unstaged stage on every lane
      // (STH.cpp:29-38), so both presentations are the same.
      // admitSpatialTransform reads this entry (programAdmissionOn) and requires each token of the answer: NARROW,
      // when the lane compute type differs from the storage type (spatialTransformTypes, with familyLaneTypes'
      // AFFINE_GRID override STH.cpp:42-47; conditionsOfSpatialTransform states the same rule), at the store
      // emitSpatialTransform narrows. The ExprGraph (OUTPUT_COORD, INPUT_GATHER, arithmetic) is admitted through admitGraph
      // (STH:405), which reads the expression table and no TensorOp (KT:3023-3041): expression columns stay
      // undeclared. conversionRejection (STH:383) is a coverage list. An unsupported contract declines before
      // any token: DISPATCH_DECLINED (STH:374).
      {K::SPATIAL_TRANSFORM,
       W,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::SPATIAL_TRANSFORM_COMPUTE_DIFFERS_FROM_STORAGE}, {T::NARROW}, {}, {}}},
       "STH:362-368, 370-408 admitSpatialTransform (380-383); STH.cpp:29-47; RDT:1764-1766; RDS:286-289"},
      {K::SPATIAL_TRANSFORM,
       P,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::SPATIAL_TRANSFORM_COMPUTE_DIFFERS_FROM_STORAGE}, {T::NARROW}, {}, {}}},
       "STH:362-368, 370-408 admitSpatialTransform (380-383); STH.cpp:29-47; RDT:1764-1766; RDS:286-289"},

      // ── KV_CACHE_UPDATE / KV_SCATTER / KV_SCATTER_DYNAMIC ──────────────────────────────────────
      // No case of admitStage (RDT:1617-1762) names these kinds: the default arm reaches admitFamilyStage
      // (RDT:1764-1766), KCH:532-586, whose Walk (:143-528) is one code path for BOTH presentations (the only
      // LaneWholeSpace test is requireIndexBridge, :366-372, which a whole lane passes). admitGraph (KT:3022-3041)
      // asks no TensorOp, so runGraph adds none; the only requireTokens in the walk is NARROW, at three sites:
      //   writeOutput        :510-511   isZ(d.storage) || d.storage == BOOL            (kv_cache_update, kv_scatter pair 0)
      //   writeInputTarget   :449-450   an integer/BOOL written input != compute     (kv_scatter batched, kv_scatter_dynamic)
      //   status stage       :281       unconditional, every kv_scatter_dynamic dispatch of mode != 1
      // conversionRejection (:451) is coverage. The kv_cache_update and kv_scatter describers keep floating
      // storage (RowDispatchSelect.cpp:2538-2587), so KV_OUTPUT_STORAGE_INTEGRAL, and KV_INPUT_WRITE_NARROWS on
      // kv_scatter, never hold for a dispatch they produce; KV_INPUT_WRITE_NARROWS holds for a kv_scatter_dynamic
      // scatter group with an integer or BOOL cache dtype. Lane prerequisites, all stated as LANE conditions:
      //   LANE_INDEX_BRIDGE  a streamed lane without it declines kv_cache_update (:159), kv_scatter (:192),
      //                      a kv_scatter_dynamic group (:230) and its status stage (:279); a whole-space lane never reads it
      //                      (:367). The advance stage (mode 1, :257-266) never reads it.
      //   LANE_INPUT_WRITE   kv_scatter writes its static operand in place only when batched (:196-197, 217);
      //                      kv_scatter_dynamic declines every stage of both presentations without it (:571-573).
      {K::KV_CACHE_UPDATE,
       W,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::KV_OUTPUT_STORAGE_INTEGRAL}, {T::NARROW}, {}, {}}},
       "KCH:158-187 runCacheUpdate (writeOutput 507-527, NARROW 511), 532-538; KPT:166-178"},
      {K::KV_CACHE_UPDATE,
       P,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::KV_OUTPUT_STORAGE_INTEGRAL}, {T::NARROW}, {}, {}}},
       "KCH:158-187 runCacheUpdate (159, writeOutput 507-527, NARROW 511), 366-372 requireIndexBridge, 532-538; "
       "KPT:166-178",
       false,
       {},
       {C::LANE_INDEX_BRIDGE}},
      {K::KV_SCATTER,
       W,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::KV_OUTPUT_STORAGE_INTEGRAL}, {T::NARROW}, {}, {}},
        {{C::KV_INPUT_WRITE_NARROWS}, {T::NARROW}, {}, {}},
        {{C::KV_SCATTER_BATCHED}, {}, {}, {}, false, {}, {C::LANE_INPUT_WRITE}}},
       "KCH:191-220 runScatter (197, writeInputTarget 444-468, NARROW 450; writeOutput 507-527, NARROW 511), 426-432 "
       "requireInputWrite, 547-553, 69-78"},
      {K::KV_SCATTER,
       P,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::KV_OUTPUT_STORAGE_INTEGRAL}, {T::NARROW}, {}, {}},
        {{C::KV_INPUT_WRITE_NARROWS}, {T::NARROW}, {}, {}},
        {{C::KV_SCATTER_BATCHED}, {}, {}, {}, false, {}, {C::LANE_INPUT_WRITE}}},
       "KCH:191-220 runScatter (192, 197, writeInputTarget 444-468, NARROW 450; writeOutput 507-527, NARROW 511), "
       "366-372 requireIndexBridge, 426-432 requireInputWrite, 547-553, 69-78",
       false,
       {},
       {C::LANE_INDEX_BRIDGE}},
      {K::KV_SCATTER_DYNAMIC,
       W,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::KV_SCATTER_DYNAMIC_STATUS}, {T::NARROW}, {}, {}}, {{C::KV_INPUT_WRITE_NARROWS}, {T::NARROW}, {}, {}}},
       "KCH:278-281 runKvScatterDynamicStatus (NARROW 281), 229-266 (writeInputTarget NARROW 450), 568-586 "
       "(571-573), 85-105",
       false,
       {},
       {C::LANE_INPUT_WRITE}},
      {K::KV_SCATTER_DYNAMIC,
       P,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::KV_SCATTER_DYNAMIC_STATUS}, {T::NARROW}, {}, {}, false, {}, {C::LANE_INDEX_BRIDGE}},
        {{C::KV_INPUT_WRITE_NARROWS}, {T::NARROW}, {}, {}}},
       "KCH:278-281 runKvScatterDynamicStatus (279, NARROW 281), 229-266 (230, writeInputTarget NARROW 450), "
       "366-372 requireIndexBridge, 568-586 (571-573), 85-105",
       false,
       {},
       {C::LANE_INPUT_WRITE}},

      // ── VISION_EMBEDDING_MERGE ─────────────────────────────────────────────────────────────────
      // admitFamilyStage (VMH:270-277) -> Walk::run (:88-174), one code path on both presentations. An empty
      // vision sequence (inputs[1].shape[1] == 0, :91, 99-103) returns before any token. Otherwise:
      //   legality(NARROW)        :140-142   inputs[1].type != d.storage (legality, not requireTokens)
      //   requireTokens({SELECT}) :170
      // conversionRejection (:145-147) is coverage; every graph is expression-column only (KT:3022-3041). A
      // streamed lane without the exact scalar index/value bridge declines first (:89, 190-196).
      {K::VISION_EMBEDDING_MERGE,
       W,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::VISION_MERGE_HAS_VISION_TOKENS}, {T::SELECT}, {}, {}},
        {{C::VISION_MERGE_HAS_VISION_TOKENS, C::VISION_MERGE_NARROWS_VISION}, {T::NARROW}, {}, {}}},
       "VMH:88-174 run (99-103, 140-142, 170), 270-277"},
      {K::VISION_EMBEDDING_MERGE,
       P,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::VISION_MERGE_HAS_VISION_TOKENS}, {T::SELECT}, {}, {}},
        {{C::VISION_MERGE_HAS_VISION_TOKENS, C::VISION_MERGE_NARROWS_VISION}, {T::NARROW}, {}, {}}},
       "VMH:88-174 run (89, 99-103, 140-142, 170), 190-196 requireIndexBridge, 270-277",
       false,
       {},
       {C::LANE_INDEX_BRIDGE}},

      // ── TAD_SLOT_MOVE ──────────────────────────────────────────────────────────────────────────
      // WHOLE: admitFamilyStage declines every dispatch of a whole-space lane (TSH:174; the stage plan too, :144).
      // Nothing lifts it.
      // POSITION: admitFamilyStage :171-190. tokens {OFFSET, TAKE} :182, SELECT for stages with part % 4 >= 2
      // :183-186 (every pair has them), each required by admitUse (IWH:158-160); admitPosition (IWH:263-275, :188)
      // asks OFFSET again. The TAKE type coverage, device checks, bindLaneTypes and the address graphs (use.graph)
      // are coverage / expression. Neither hook reads LaneIndexBridge or LaneInputWrite (IWH has no such test).
      {K::TAD_SLOT_MOVE,
       W,
       false,
       "no-token-set:the-presentation-declines-every-dispatch:TadSlotMoveStageHooks.h-144-174",
       {},
       {},
       {},
       false,
       {},
       "TSH:139-160 familyStages (144), 171-190 admitFamilyStage (174)",
       true,
       {},
       {}},
      {K::TAD_SLOT_MOVE,
       P,
       true,
       "",
       {T::OFFSET, T::TAKE, T::SELECT},
       {},
       {},
       false,
       {},
       "TSH:171-190 admitFamilyStage (182-186); IWH:155-203 admitUse, 263-275 admitPosition; TSH:139-160"},

      // ── INDEPENDENT_COPY ───────────────────────────────────────────────────────────────────────
      // WHOLE: admitFamilyStage declines every dispatch of a whole-space lane (ICH:95; the stage plan :75).
      // Nothing lifts it.
      // POSITION: tokens {OFFSET, TAKE} :103 through admitUse (IWH:158-160), admitPosition (IWH:263-275) asks OFFSET.
      // No describer builds an INDEPENDENT_COPY dispatch in this tree (RowDispatchSelect.cpp has no
      // `d.kind = RowProgramKind::INDEPENDENT_COPY`), so no catalog row reaches this entry.
      {K::INDEPENDENT_COPY,
       W,
       false,
       "no-token-set:the-presentation-declines-every-dispatch:IndependentCopyStageHooks.h-75-95",
       {},
       {},
       {},
       false,
       {},
       "ICH:70-80 familyStages (75), 92-108 admitFamilyStage (95)",
       true,
       {},
       {}},
      {K::INDEPENDENT_COPY,
       P,
       true,
       "",
       {T::OFFSET, T::TAKE},
       {},
       {},
       false,
       {},
       "ICH:92-108 admitFamilyStage (103); IWH:155-203 admitUse, 263-275 admitPosition; ICH:70-80"},

      // ── PAGED_KV_APPEND ────────────────────────────────────────────────────────────────────────
      // WHOLE: admitFamilyStage declines every dispatch of a whole-space lane (PKH:60-63, after the contract check
      // :58). Nothing lifts it.
      // POSITION: :53-89. A streamed lane without the exact scalar index/value bridge (:64-67) or without an
      // in-place input write (:68-71) declines every dispatch. The stages are carry (only if poolElements > 0), key
      // scatter, value scatter (:21-42); the carry's source and target are both the key pool type, the key stage's
      // are (newKeysType, keyPoolType), the value stage's (newValuesType, valuePoolType) (:77-78).
      // requireTokens({NARROW}) :80 when source != target (:79), so a dispatch asks it when newKeysType !=
      // keyPoolType || newValuesType != valuePoolType. bindLaneTypes (:83-88) is type coverage.
      {K::PAGED_KV_APPEND,
       W,
       false,
       "no-token-set:the-presentation-declines-every-dispatch:PagedKvAppendStageHooks.h-60-63",
       {},
       {},
       {},
       false,
       {},
       "PKH:53-89 admitFamilyStage (58, 60-63)",
       true,
       {},
       {}},
      {K::PAGED_KV_APPEND,
       P,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::PAGED_KV_APPEND_NARROWS}, {T::NARROW}, {}, {}}},
       "PKH:53-89 admitFamilyStage (64-71, 77-80), 21-42",
       false,
       {},
       {C::LANE_INDEX_BRIDGE, C::LANE_INPUT_WRITE}},

      // ── ROW_GRAPH ──────────────────────────────────────────────────────────────────────────────
      // A RowGraph composite (ADR-0156, RowDispatchSelect.cpp describeRowGraphNodes) is always staged: it runs exactly
      // its parts and combines (dispatchStages' staged plan), never a contraction stage of its own, so it has no base
      // and no MATMUL_OWN_CONTRACTION block. conditionsOfMatmul's staged branch states its conditions (MATMUL_STAGED,
      // so programTokens answers the union of its parts' own entries). The blocks are MATMUL's staged blocks verbatim.
      // WHOLE: plan-owned scratch on a whole-space lane needs RESHAPE (wholeSpaceReshapeLegal); a combine widens or
      // narrows through WIDEN / NARROW; a part reading a sibling node's real output needs LANE_OUTPUT_READ; a
      // program that repeats a stage range (a RowGraph LOOP node's body, RowDispatch::matmulLoops) plans only on a
      // lane whose executor runs stage loops (RowDispatchStages.cpp dispatchStages, LaneTableTraits::stageLoops):
      // LANE_STAGE_LOOPS.
      // POSITION: the same without the RESHAPE block.
      {K::ROW_GRAPH,
       W,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::MATMUL_STAGED_SCRATCH}, {T::RESHAPE}, {}, {}},
        {{C::MATMUL_COMBINE_WIDENS}, {T::WIDEN}, {}, {}},
        {{C::MATMUL_COMBINE_NARROWS}, {T::NARROW}, {}, {}},
        {{C::MATMUL_STAGED_READS_REAL_OUTPUT}, {}, {}, {}, false, {}, {C::LANE_OUTPUT_READ}},
        {{C::MATMUL_STAGED_LOOPS}, {}, {}, {}, false, {}, {C::LANE_STAGE_LOOPS}},
        {{C::MATMUL_STAGED_RETYPES_SCRATCH}, {}, {}, {}, false, {}, {C::LANE_SCRATCH_RETYPE}}},
       "RowDispatchTemplates.h admitStage staged part (matmulPartOf) and combine (matmulCombineOf); "
       "RowDispatchStages.cpp dispatchStages staged plan (scratch RESHAPE, outputReadBack, stageLoops, "
       "retypesScratchStorage); "
       "RowDispatchSelect.cpp describeRowGraphNodes"},
      {K::ROW_GRAPH,
       P,
       true,
       "",
       {},
       {},
       {},
       false,
       {{{C::MATMUL_COMBINE_WIDENS}, {T::WIDEN}, {}, {}},
        {{C::MATMUL_COMBINE_NARROWS}, {T::NARROW}, {}, {}},
        {{C::MATMUL_STAGED_READS_REAL_OUTPUT}, {}, {}, {}, false, {}, {C::LANE_OUTPUT_READ}},
        {{C::MATMUL_STAGED_LOOPS}, {}, {}, {}, false, {}, {C::LANE_STAGE_LOOPS}},
        {{C::MATMUL_STAGED_RETYPES_SCRATCH}, {}, {}, {}, false, {}, {C::LANE_SCRATCH_RETYPE}}},
       "RowDispatchTemplates.h admitStage staged part (matmulPartOf) and combine (matmulCombineOf); "
       "RowDispatchStages.cpp dispatchStages staged plan (outputReadBack, stageLoops, retypesScratchStorage); "
       "RowDispatchSelect.cpp describeRowGraphNodes"},
  };

  // The table is indexed by ordinal; a mis-ordered or missing block would silently answer for another
  // kind, so it is validated once, loudly.
  if (static_cast<int>(table.size()) != kProgramKindCount * kProgramLanePresentationCount)
    THROW_EXCEPTION("the program-primitive table does not hold one entry per (kind, presentation)");
  for (size_t i = 0; i < table.size(); ++i) {
    const int expectedKind = kFirstProgramKind + static_cast<int>(i) / kProgramLanePresentationCount;
    const int expectedPresentation = static_cast<int>(i) % kProgramLanePresentationCount;
    if (static_cast<int>(table[i].kind) != expectedKind ||
        static_cast<int>(table[i].presentation) != expectedPresentation)
      THROW_EXCEPTION("the program-primitive table is not ordered by (kind, presentation)");
    if (!table[i].declared && (table[i].undeclaredReason == nullptr || table[i].undeclaredReason[0] == '\0'))
      THROW_EXCEPTION("an undeclared program-primitive entry names no reason");
    if (table[i].declared && (table[i].source == nullptr || table[i].source[0] == '\0'))
      THROW_EXCEPTION("a declared program-primitive entry cites no source");
    // A block with no condition would hold for every dispatch: that is the base's meaning, and it would
    // silently put its tokens on a staged MATMUL dispatch too.
    for (const ProgramWhen& when : table[i].when)
      if (when.allOf.empty()) THROW_EXCEPTION("a program-primitive `when` block names no condition");
    // A block states declines under the entry's own rules, and an undeclared entry's block states nothing else.
    for (const ProgramWhen& when : table[i].when) {
      for (ProgramCondition condition : when.liftedByLane)
        if (programConditionSource(condition) != ProgramConditionSource::LANE)
          THROW_EXCEPTION("a program-primitive `when` block's liftedByLane names a condition that is not a LANE condition");
      for (ProgramCondition condition : when.requiresLane)
        if (programConditionSource(condition) != ProgramConditionSource::LANE)
          THROW_EXCEPTION("a program-primitive `when` block's requiresLane names a condition that is not a LANE condition");
      if (!when.liftedByLane.empty() && !when.declinesByPresentation)
        THROW_EXCEPTION("a program-primitive `when` block names liftedByLane without declinesByPresentation");
      const bool statesDecline = when.declinesByPresentation || !when.requiresLane.empty();
      const bool statesTokens = !when.tensors.empty() || !when.exprOps.empty() || !when.monoids.empty();
      if (!table[i].declared && (statesTokens || !statesDecline))
        THROW_EXCEPTION("a `when` block of an undeclared program-primitive entry must state a decline and no token");
      // A presentation decline that nothing lifts answers every lane with the decline, so tokens on it would be
      // unreachable. One with a lift list answers a lane that holds a lift condition with the block's tokens
      // (answerOf adds a matching block's tokens once nothing declines): that is how a lifted decline states what
      // the lifted lane must emit (the whole-space NORM windowed / row-statistics blocks, KT admitNorm).
      if (when.declinesByPresentation && when.liftedByLane.empty() && statesTokens)
        THROW_EXCEPTION("a program-primitive `when` block that declines by presentation, with nothing lifting it, also "
                        "states tokens");
    }
    // DISPATCH_DECLINED gates the answer (programTokens answers *declared == false, whatever the kind) and adds
    // no token: a `when` naming it would state tokens for a dispatch no lane runs.
    for (const ProgramWhen& when : table[i].when)
      if (std::find(when.allOf.begin(), when.allOf.end(), ProgramCondition::DISPATCH_DECLINED) != when.allOf.end())
        THROW_EXCEPTION("a program-primitive `when` block names DISPATCH_DECLINED, which gates the answer and adds "
                        "no token");
    // The lane prerequisites name LANE conditions only (a dispatch fact that declines is DISPATCH_DECLINED), and
    // a lift list belongs to a presentation decline.
    for (ProgramCondition condition : table[i].liftedByLane)
      if (programConditionSource(condition) != ProgramConditionSource::LANE)
        THROW_EXCEPTION("a program-primitive entry's liftedByLane names a condition that is not a LANE condition");
    for (ProgramCondition condition : table[i].requiresLane)
      if (programConditionSource(condition) != ProgramConditionSource::LANE)
        THROW_EXCEPTION("a program-primitive entry's requiresLane names a condition that is not a LANE condition");
    if (!table[i].liftedByLane.empty() && !table[i].declinesByPresentation)
      THROW_EXCEPTION("a program-primitive entry names liftedByLane without declinesByPresentation");
    // "No statement for a lane that holds X" says something only of an entry that states the other lanes.
    for (ProgramCondition condition : table[i].undeclaredForLane)
      if (programConditionSource(condition) != ProgramConditionSource::LANE)
        THROW_EXCEPTION("a program-primitive entry's undeclaredForLane names a condition that is not a LANE condition");
    if (!table[i].undeclaredForLane.empty() && !table[i].declared)
      THROW_EXCEPTION("an undeclared program-primitive entry names undeclaredForLane");
    // A staged dispatch runs no contraction stage of its own (RDS:299-495), so a MATMUL base would apply to it.
    if (table[i].kind == K::MATMUL && !table[i].tensors.empty())
      THROW_EXCEPTION("the MATMUL program-primitive base must be empty: every own-stage token is keyed on MATMUL_OWN_CONTRACTION");
    // A RowGraph runs only its parts and combines, so any base would be a token no stage of it asks.
    if (table[i].kind == K::ROW_GRAPH && !table[i].tensors.empty())
      THROW_EXCEPTION("the ROW_GRAPH program-primitive base must be empty: a RowGraph runs only its parts and combines");
  }
  return table;
}

#undef PP_POSITION_KIND
#undef PP_UNDECLARED

// ── conditions ───────────────────────────────────────────────────────────────────────────────────

// Every condition the dispatch decides, by kind. Each ROW / DTYPE / SHAPE condition is computed from
// the same fields the admission check it gates reads (cited in the table above).
//
// An unadmitted dispatch is DISPATCH_DECLINED, not an empty token set. When the dispatch's own contract, plan
// or program is unsupported (a position program, a ReduceContract, an indexed-write or loss program, a MAP
// plan, a NormContract) or its fill value has no exact FILL constant, admission declines it before any token,
// so the helper below inserts DISPATCH_DECLINED and stops; programTokens then answers it undeclared and empty,
// never the base tokens. Each such decline is stated for the translated route, the route this table
// transcribes: the mapped route is a whole-space lane's registered API mapping (RowDispatchTemplates.h
// admitSlot) and the probe tables declare none (KernelPrimitiveConformance.cpp, the observed-subset notes).
// A decline that depends on the lane (a token a lane does not cover) is not a condition.
void conditionsOfCast(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // RDT:1651: some pair's step is NARROW.
  for (const RowDispatch::CastPair& pair : d.castPairs)
    if (pair.program.step == CastStep::NARROW) out.insert(ProgramCondition::CAST_NARROWS);
}

void conditionsOfFill(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // RDT:1662, 1667-1669.
  const bool fromTensor = d.kind == RowProgramKind::SCALAR_FILL && d.scalarFill.tensorValueInput >= 0;
  if (fromTensor) {
    out.insert(ProgramCondition::FILL_VALUE_FROM_TENSOR);
    return;
  }
  out.insert(ProgramCondition::FILL_VALUE_FROM_CONSTANT);
  if (d.compute != d.storage) out.insert(ProgramCondition::FILL_COMPUTE_DIFFERS_FROM_STORAGE);
}

void conditionsOfPosition(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // One stage per output (RDS:273-283); admitPosition reads positionProgramOf(d, output) (RDT:834).
  for (size_t output = 0; output < d.slot.outputs.size(); ++output) {
    const PositionProgram p = positionProgramOf(d, output);
    // An output whose program is unsupported declines the dispatch on every lane: its stage plan fails
    // (RDS:276-278) and admitPosition returns p.reason (RDT:834-835).
    if (!p.supported()) {
      out.insert(ProgramCondition::DISPATCH_DECLINED);
      continue;
    }
    // RDT:838 (a body control is TAKEn exactly like an index control)
    if (!p.reads.empty() || !p.controls.empty() || !p.bodyControls.empty() ||
        p.fill.kind == LayoutFill::Kind::OPERAND)
      out.insert(ProgramCondition::POSITION_READS_CONTROLS_OR_FILL_OPERAND);
    // RDT:840-841
    if (p.movement &&
        std::any_of(p.reads.begin(), p.reads.end(), [](const PositionRead& read) { return read.owns >= 0; }))
      out.insert(ProgramCondition::POSITION_SELECTS_OWNED_READ);
    // RDT:843
    if (p.fill.kind != LayoutFill::Kind::NONE) out.insert(ProgramCondition::POSITION_FILLS);
    // RDT:887, 891
    if (!p.movement && !p.body.empty()) out.insert(ProgramCondition::POSITION_BODY_WITHOUT_MOVEMENT);
  }
}

void conditionsOfReduce(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // One stage per output (RDS:500-504, 529-542), in the order admission asks (RDT:1680-1694). A non-folding
  // identity output asks nothing and is skipped first (RDT:1682). Any other output declines the dispatch on
  // every lane when its contract is unsupported (KT:5597 admitReduce, KT:5692 admitStreamedReduce, and the
  // stage plans RDS:533 and KT:2898), when its coequal streams differ in shape (RDT:1683-1686), or when its
  // program is not ok or has no pass (KT:5576-5577 admitReduceProgram, KT:2111-2112 and KT:2911-2913).
  for (const ReduceContract& contract : d.reduceOutputs) {
    if (contract.identity) continue;
    if (!contract.supported()) {
      out.insert(ProgramCondition::DISPATCH_DECLINED);
      return;
    }
    if (contract.inputShapes.size() > 1 &&
        std::any_of(contract.inputShapes.begin(), contract.inputShapes.end(),
                    [&contract](const std::vector<LongType>& shape) { return shape != contract.inputShapes.front(); })) {
      out.insert(ProgramCondition::DISPATCH_DECLINED);
      return;
    }
    const ReduceProgram program = reduceProgramOf(contract);
    if (!program.ok() || program.passes.empty()) {
      out.insert(ProgramCondition::DISPATCH_DECLINED);
      return;
    }
    out.insert(ProgramCondition::REDUCE_FOLDS);
    // The branch order of admitPasses, per pass: the index branch is keyed on the pass's own monoid
    // (KT:3522) and is taken first; only a pass that is not an index pass reaches the
    // needsReducePosition branch (KT:3547). The two conditions are therefore exclusive per pass.
    bool hasMomentsPass = false;
    bool hasValuePass = false;
    for (const ReducePass& pass : program.passes) {
      if (reduceMonoidIsIndex(pass.monoid))
        out.insert(ProgramCondition::REDUCE_INDEX_MONOID);
      else if (pass.needsReducePosition)
        out.insert(ProgramCondition::REDUCE_POSITION_CARRIER);
      hasMomentsPass = hasMomentsPass || pass.monoid == ReduceMonoid::MOMENTS;
      hasValuePass = hasValuePass || !reduceMonoidIsIndex(pass.monoid);
    }
    // The order a host folds the output in (nativeCpuReduceOrder, KernelTemplates.h): a program with no MOMENTS pass
    // over a data operand whose every axis is reduced folds `numberOfThreads(min(64, env_maxThreads()), count)`
    // contiguous chunks. The thread count is the host's, so the condition is the machine-independent bound: some
    // host with 2 to 64 threads resolves more than one chunk. admitStreamedReduce declines such an order on a lane
    // that folds no chunks when a pass that is not an index pass reaches the chunk fold (passFoldOrder keeps the
    // chunks of every pass but a MOMENTS one, and a program with a MOMENTS pass has no chunks at all).
    if (!hasMomentsPass && hasValuePass && !contract.inputShapes.empty() &&
        contract.axes.size() == contract.inputShapes.front().size() && contract.count > 0 &&
        samediff::ThreadsHelper::numberOfThreads(64, static_cast<uint64_t>(contract.count)) > 1)
      out.insert(ProgramCondition::REDUCE_CAN_CHUNK);
    // KT:3662-3674 (extent over the contract's axes of the presented shape, RDT:1690 passes
    // contract.inputShapes.at(0) and contract.axes) and KT:3698-3699 (the width an expanded fold pads to).
    if (contract.inputShapes.empty()) continue;
    const std::vector<LongType>& shape = contract.inputShapes.front();
    LongType extent = 1;
    bool axesValid = true;
    for (int axis : contract.axes) {
      if (axis < 0 || static_cast<size_t>(axis) >= shape.size()) {
        axesValid = false;
        break;
      }
      extent *= shape[static_cast<size_t>(axis)];
    }
    if (!axesValid) continue;
    if (extent > contract.count) out.insert(ProgramCondition::REDUCE_EXTENT_PADDED);
    if (kernel_templates::expandedPresentedExtent(extent) != extent)
      out.insert(ProgramCondition::REDUCE_EXTENT_NOT_POWER_OF_TWO);
  }
}

void conditionsOfScatterIndex(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // ScatterIndexTemplates.h:234-246 over the program the hook itself builds (IWH:391).
  const ScatterIndexProgram p = dispatchScatterIndexProgram(d);
  // An unsupported program declines on every lane: admitFamilyStage returns program.reason (IWH.h:392) and the
  // stage plan is rejected (IWH.cpp:264).
  if (!p.supported()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  if (p.data >= 0) out.insert(ProgramCondition::SCATTER_INDEX_BASE_OPERAND);
  else out.insert(ProgramCondition::SCATTER_INDEX_FRESH_OUTPUT);
  // ADR-0194: a program that reads its extents (IWH admitFamilyStage SCATTER_INDEX's bridge check).
  if (p.runtimeExtents) out.insert(ProgramCondition::READS_SHAPE_TABLE);
  // ADR-0194: its row LOOPs run the row count read at run time (IWH admitFamilyStage SCATTER_INDEX's
  // requireRuntimeLoop, the same predicate).
  if (p.runtimeExtents && p.rowShaped() && p.rowValuesRead() && p.rowLoops())
    out.insert(ProgramCondition::RUNTIME_ROW_LOOPS);
  if (p.rows == 0) return;
  out.insert(ProgramCondition::SCATTER_INDEX_HAS_ROWS);
  // A segment program widens every data row into its accumulator; a row-shaped
  // one (emitSegmentRowOwnerComputes) every operand it reads.
  if (p.opCode != 6 || p.accumulates() || p.segmented() || p.rowShaped())
    out.insert(ProgramCondition::SCATTER_INDEX_FOLDS_VALUES);
  if (p.accumulates()) out.insert(ProgramCondition::SCATTER_INDEX_ACCUMULATES);
}

void conditionsOfScatterUpdate(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // IWH.cpp:193-201 over the program the hook itself builds (IWH:350).
  const ScatterUpdateProgram p = dispatchScatterUpdateProgram(d);
  // An unsupported program declines on every lane: admitFamilyStage returns program.reason (IWH.h:351) and the
  // stage plan is rejected (IWH.cpp:254).
  if (!p.supported()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  if (p.folds()) out.insert(ProgramCondition::SCATTER_UPDATE_FOLDS);
  if ((p.folds() && p.opCode != 6) || (p.looped && p.shapeTableType != p.index))
    out.insert(ProgramCondition::SCATTER_UPDATE_CONVERTS);
  if (p.looped) out.insert(ProgramCondition::SCATTER_UPDATE_LOOPED);
}

void conditionsOfOrder(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // IWH.cpp:186-190 and the stage plan IWH.cpp:241-249: only an in_top_k program with an always-false
  // membership has no stage that reads operands.
  const OrderProgram p = dispatchOrderProgram(d);
  // An unsupported program declines on every lane: a per-position lane returns program.reason (IWH.h:300) and
  // its stage plan is rejected (IWH.cpp:239); a whole-space lane declines every ORDER dispatch (IWH.h:296-297,
  // IWH.cpp:237).
  if (!p.supported()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  if (!(p.kind == OrderKind::IN_TOP_K && p.membership.alwaysFalse))
    out.insert(ProgramCondition::ORDER_STAGE_READS_OPERANDS);
}

void conditionsOfToken(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // TokenStageHooks.h:94-97: hasMask || history (stopSearch is the literal false).
  const bool sample = d.kind == RowProgramKind::TOKEN_SAMPLER;
  const bool hasMask = sample ? d.tokenSampler.hasMask : d.tokenFilter.hasMask;
  const bool history = !sample && d.tokenFilter.hasHistory;
  if (hasMask || history) out.insert(ProgramCondition::TOKEN_READS_MASK_OR_HISTORY);
  // ADR-0188 decision 3: the stored-rows readers' gathered reads are TAKEs.
  if (sample && d.tokenSampler.storedRows) out.insert(ProgramCondition::TOKEN_STORED_ROWS);
}

// The extent of `axes` over `shape`; false when an axis lies outside the rank (the case an admitGeometry
// rejection answers before any token, KT:3685-3692).
bool presentedExtentOf(const std::vector<LongType>& shape, const std::vector<int>& axes, LongType& extent) {
  extent = 1;
  for (int axis : axes) {
    if (axis < 0 || static_cast<size_t>(axis) >= shape.size()) return false;
    extent *= shape[static_cast<size_t>(axis)];
  }
  return true;
}

void conditionsOfMap(const RowDispatch& d, std::set<ProgramCondition>& out) {
  const KernelExprMapPlan& plan = d.map;
  // A plan the invocation or the plan itself rejects declines on every lane before any token
  // (MapTemplates.h:442-443, 510-511, 543-544; plan.admitted() is the same predicate, KernelExprEmitter.h:2605).
  if (!plan.admitted()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  if (plan.indexRead.present) {
    // admitIndexRead, MapTemplates.h:171-179 (reached from :444 and :512; no admitBody).
    const KernelExprIndexRead& read = plan.indexRead;
    if (read.allZero) {
      out.insert(ProgramCondition::MAP_INDEX_READ_ALL_ZERO);
      return;
    }
    out.insert(ProgramCondition::MAP_INDEX_READ_ADDRESSED);
    if (read.idStream >= 0) out.insert(ProgramCondition::MAP_INDEX_READ_ID_STREAM);
    if (read.tableStreams.size() > 1 || !read.clamp) out.insert(ProgramCondition::MAP_INDEX_READ_SELECTS);
    if (!read.clamp) out.insert(ProgramCondition::MAP_INDEX_READ_UNCLAMPED);
    return;
  }
  out.insert(ProgramCondition::MAP_BODY_PROGRAM);
  // The fills and conversions admitted by map_templates::admitBody.
  bool narrows = false;
  for (size_t i = 0; i < plan.inputs.size(); ++i) {
    const auto& input = plan.inputs[i];
    // A gathered input of no element is FILLed as well (kernelExprMapGathersNothing, MapTemplates.h).
    if (kernelExprMapFills(input) || map_templates::kernelExprMapGathersNothing(input))
      out.insert(ProgramCondition::MAP_BOUND_INPUT);
    narrows = narrows || map_templates::mapInputNeedsIntermediateConversion(plan, i, d.compute);
  }
  // The stage list (MapTemplates.h:146-164, RDS:510-527): a positions stage when no output or some output
  // is not a fold. admitKernelExprMap, :450-471: RESHAPE per summed output, the presented fold per fold.
  bool positions = plan.outputs.empty();
  for (size_t k = 0; k < plan.outputs.size(); ++k) {
    const KernelExprMapOutput& output = plan.outputs[k];
    narrows = narrows || !output.boolean;
    if (output.summed) out.insert(ProgramCondition::MAP_SUMS_OUTPUT);
    if (!kernelExprMapFolds(output)) {
      positions = true;
      continue;
    }
    out.insert(ProgramCondition::MAP_FOLDS_OUTPUT);
    // The order a host folds this output in (hostMapOrder, RowDispatchStages.cpp): an output that sums every axis of
    // the space folds `numberOfThreads(min(64, env_maxThreads()), kernelExprMapFoldCount)` contiguous chunks. The
    // thread count is the host's, so the condition is the machine-independent bound, as NORM_MAIN_CAN_CHUNK.
    if (output.sumAxes.size() == plan.space.size() &&
        samediff::ThreadsHelper::numberOfThreads(64, static_cast<uint64_t>(kernelExprMapFoldCount(plan, k))) > 1)
      out.insert(ProgramCondition::MAP_FOLD_CAN_CHUNK);
    // admitPresentedFold over plan.space and the output's sumAxes (MapTemplates.h:467), KT:3820-3823.
    LongType extent = 1;
    if (presentedExtentOf(plan.space, output.sumAxes, extent) && kernel_templates::expandedPresentedExtent(extent) != extent)
      out.insert(ProgramCondition::PRESENTED_FOLD_EXTENT_NOT_POWER_OF_TWO);
  }
  if (narrows) out.insert(ProgramCondition::MAP_NARROWS_STORAGE);
  if (positions) out.insert(ProgramCondition::MAP_POSITIONS_STAGE);
}

void conditionsOfNorm(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // admitNorm: KT:5939 (supported), 5942-5944 (the program, rebuilt from the row exactly as admission does).
  // An unsupported contract declines on every lane (KT:5939 admitNorm, :6101 admitStreamedNormPasses, :6182
  // admitStreamedNormParamOutput, RDS:545 stage plan), and so does a program that is not ok (KT:5905
  // admitNormProgram, reached from KT:5943, :6127 and :6209).
  const NormContract& contract = d.norm;
  if (!contract.supported()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // A supported contract with no row states no verdict: admission dereferences the row (KT:5940, :6126, :6208),
  // so nothing is claimed for it here.
  if (contract.row == nullptr) return;
  const int numParams = static_cast<int>(contract.params.size());
  const NormProgram program = normProgramOf(*contract.row, numParams);
  if (!program.ok()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // A windowed normalization (lrn, lrn_bp): a whole-space lane that is not LANE_WHOLE_SPACE_NORM_READY declines it
  // before any question, and a streamed lane admits its two window stages (admitNormWindowStage) over the serial order.
  // A READY whole-space lane runs the rest of admitNorm after its WINDOW / TREE_FOLD tokens (KT admitNorm:
  // admitNormProgram, admitGeometry, the realignment and parameter-gradient checks), so the whole-space conditions
  // below are stated for it like any normalization's. Its order carries no chunk (nativeNormOrder), so neither chunk
  // bound is stated.
  const bool windowed = program.windowed;
  if (windowed) out.insert(ProgramCondition::NORM_WINDOWED);
  // A row-statistics normalization (distillation_kl_loss and its gradient): a whole-space lane that is not READY
  // declines it before any question, and a streamed lane admits its stages (admitNormRowStatistics): the loss's two
  // over the two declared block trees, the gradient's one row stage over the first. A READY whole-space lane runs the
  // rest of admitNorm after its TREE_FOLD / GATHER_ROW / CLASS_POSITION tokens, as a windowed one does. Its orders are
  // one block with no chunk (nativeNormOrder, nativeNormRowsOrder), so neither chunk bound is stated. The condition it
  // adds: the lane's index/value bridge, crossed when the labels are wired -- by the loss's gathered row term
  // (program.hasGather()) or by the gradient's position input (program.positionInput).
  const bool rowStatistics = !windowed && (program.hasRowFolds() || program.positionInput);
  if (rowStatistics) {
    out.insert(ProgramCondition::NORM_ROW_STATISTICS);
    if (program.hasGather() || program.positionInput) out.insert(ProgramCondition::NORM_ROW_STATISTICS_GATHERS);
  }
  // KT:5958-5966: the first parameter that is RESHAPEd to its aligned shape.
  for (int k = 0; k < numParams; ++k)
    if (!normParamRealignment(contract, k).empty()) {
      out.insert(ProgramCondition::NORM_PARAM_REALIGNED);
      break;
    }
  // KT:5974.
  if (!program.paramOutputs.empty()) out.insert(ProgramCondition::NORM_PARAM_GRADIENTS);
  // The main pass geometry: RowDispatchTemplates.h:1707 passes contract.inputShape and contract.axes,
  // KT:5948 contract.count (admitGeometry, KT:3685-3697).
  LongType extent = 1;
  if (presentedExtentOf(contract.inputShape, contract.axes, extent)) {
    if (extent > contract.count) out.insert(ProgramCondition::REDUCE_EXTENT_PADDED);
    if (kernel_templates::expandedPresentedExtent(extent) != extent)
      out.insert(ProgramCondition::REDUCE_EXTENT_NOT_POWER_OF_TWO);
  }
  // Each parameter gradient's presented fold over the input shape and normParamSumAxes (KT:5980-5992).
  for (const NormParamOutput& output : program.paramOutputs) {
    if (output.like < 0 || output.like >= numParams) continue;
    const std::vector<int> sumAxes = normParamSumAxes(contract, output.like);
    if (sumAxes.empty()) continue;
    LongType sumExtent = 1;
    if (presentedExtentOf(contract.inputShape, sumAxes, sumExtent) &&
        kernel_templates::expandedPresentedExtent(sumExtent) != sumExtent)
      out.insert(ProgramCondition::PRESENTED_FOLD_EXTENT_NOT_POWER_OF_TWO);
  }
  // A windowed or row-statistics normalization's orders carry no chunk (above): neither chunk bound holds for it.
  if (windowed || rowStatistics) return;
  // The main pass's host order (nativeCpuNormOrder, KernelTemplates.h): a row with no native row kernel that
  // normalizes every axis folds `numberOfThreads(min(64, env_maxThreads()), count)` contiguous chunks. The
  // thread count is the host's, so the condition is the machine-independent bound: some host with 2 to 64
  // threads resolves more than one chunk. A row with a native row kernel takes nativeOrderOf (no chunks).
  if (!normRowHasNativeRowKernel(*contract.row) && contract.axes.size() == contract.inputShape.size() &&
      contract.count > 0 && samediff::ThreadsHelper::numberOfThreads(64, static_cast<uint64_t>(contract.count)) > 1)
    out.insert(ProgramCondition::NORM_MAIN_CAN_CHUNK);
  // Each parameter gradient's order (nativeNormParamOrder, KernelLaneTables.h): a row with a native row kernel
  // folds layerNormParamChunks of the positions the gradient element sums, with no host read; a composite row
  // never chunks (normParamOrderCanChunk). A gradient whose `like` names no parameter is skipped, as in the
  // presented-fold walk above (normParamSumCount indexes the parameter).
  for (const NormParamOutput& output : program.paramOutputs) {
    if (output.like < 0 || output.like >= numParams) continue;
    if (normParamOrderCanChunk(*contract.row, normParamOutputSumCount(contract, output))) {
      out.insert(ProgramCondition::NORM_PARAM_CAN_CHUNK);
      break;
    }
  }
}

void conditionsOfLoss(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // LossStageHooks.h:57-60 (familyStages, ahead of its whole-space branch): an unsupported loss or loss program
  // has no stage, so admission declines it on every lane.
  if (!d.loss.supported() || !d.lossProgram.ok()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // :134, :170.
  if (!d.lossProgram.passes.empty()) {
    out.insert(ProgramCondition::LOSS_PASSES);
    // The order a host folds the passes in (nativeCpuLossOrder, KernelTemplates.h): `numberOfThreads(min(64,
    // env_maxThreads()), count)` contiguous chunks of the whole-tensor count. The thread count is the host's, so the
    // condition is the machine-independent bound, as NORM_MAIN_CAN_CHUNK. admitStreamedLossReduction declines a
    // chunked order on a lane that folds no chunks when the program has passes.
    if (d.loss.count > 0 &&
        samediff::ThreadsHelper::numberOfThreads(64, static_cast<uint64_t>(d.loss.count)) > 1)
      out.insert(ProgramCondition::LOSS_CAN_CHUNK);
    // :170-172: admitGeometry over d.loss.dataShape, every axis (loss_stage::axesOf), d.loss.count.
    LongType extent = 1;
    for (LongType dim : d.loss.dataShape) extent *= dim;
    if (extent > d.loss.count) out.insert(ProgramCondition::REDUCE_EXTENT_PADDED);
    if (kernel_templates::expandedPresentedExtent(extent) != extent)
      out.insert(ProgramCondition::REDUCE_EXTENT_NOT_POWER_OF_TWO);
  }
  // :174, :180.
  for (const auto& output : d.lossProgram.outputs)
    if (output.sumsToWeightsShape) {
      out.insert(ProgramCondition::LOSS_SUMS_TO_WEIGHTS_SHAPE);
      break;
    }
}

void conditionsOfMatmul(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // A staged dispatch runs exactly its parts and combines (RDS:299-495): it never runs a contraction stage
  // of its own, so none of the own-stage conditions below is decided for it. Fields read: d.matmulParts,
  // d.matmulCombines, d.matmulScratchTypes, and, per combine, the fields RDT:1595-1610 compares.
  if (!d.matmulParts.empty()) {
    // RDS:299-495 is the staged plan admitSlot asks (RDT:1833-1835). It reads four lane facts: wholeSpace and
    // wholeSpaceReshapeLegal (RDS:363, the RESHAPE token MATMUL_STAGED_SCRATCH states), outputReadBack (RDS:375)
    // and, through each part's own plan (RDS:434, 496-576), wholeSpace and foldOrder. Asked under every
    // presentation and fold order with every capability granted, a plan that declines in all of them declines for
    // the dispatch's own reasons (a scratch slot with no dtype or past INT64, a sequence that repeats or omits a
    // part or combine, a combine naming an undeclared slot, a part no lane plans): no lane runs it. A plan that
    // declines in only some of them declines through a part's own plan, which that part's own entry answers when
    // the part is answered. The same plan with only outputReadBack cleared declines exactly when a part reads a
    // sibling node's real output (RDS:375-378, which precedes every part's plan and reads no other fact): the lane
    // prerequisite LANE_OUTPUT_READ. No admission logic is copied here; the plan function decides all of it.
    // Fields read: whatever dispatchStages reads of the dispatch and its parts.
    bool plansSomewhere = false;
    bool needsOutputRead = false;
    bool needsScratchRetype = false;
    for (const bool wholeSpace : {false, true})
      for (const LaneFoldOrder foldOrder : {LaneFoldOrder::HOST_CHUNKS, LaneFoldOrder::DEVICE_BLOCK}) {
        LaneTableTraits granted;
        granted.wholeSpace = wholeSpace;
        granted.wholeSpaceReshapeLegal = true;
        granted.outputReadBack = true;
        // A scratch edge through a storage view at another type (stagedScratchRetypeRejection) plans only on a lane
        // that reinterprets it (LaneTableTraits::retypesScratchStorage): granted, and stated below as
        // MATMUL_STAGED_RETYPES_SCRATCH, whose entry block requires LANE_SCRATCH_RETYPE.
        granted.retypesScratchStorage = true;
        granted.foldOrder = foldOrder;
        // A repeated stage range (d.matmulLoops) plans only on a lane that runs stage loops (RDS staged plan,
        // LaneTableTraits::stageLoops): granted like every other capability, and stated below as
        // MATMUL_STAGED_LOOPS, whose entry block requires LANE_STAGE_LOOPS.
        granted.stageLoops = true;
        if (!dispatchStages(d, granted).ok()) continue;
        plansSomewhere = true;
        LaneTableTraits withoutRead = granted;
        withoutRead.outputReadBack = false;
        if (!dispatchStages(d, withoutRead).ok()) needsOutputRead = true;
        LaneTableTraits withoutRetype = granted;
        withoutRetype.retypesScratchStorage = false;
        if (!dispatchStages(d, withoutRetype).ok()) needsScratchRetype = true;
      }
    if (!plansSomewhere) {
      out.insert(ProgramCondition::DISPATCH_DECLINED);
      return;
    }
    if (needsOutputRead) out.insert(ProgramCondition::MATMUL_STAGED_READS_REAL_OUTPUT);
    if (needsScratchRetype) out.insert(ProgramCondition::MATMUL_STAGED_RETYPES_SCRATCH);
    if (!d.matmulLoops.empty()) out.insert(ProgramCondition::MATMUL_STAGED_LOOPS);
    out.insert(ProgramCondition::MATMUL_STAGED);
    // RDS:361-362: the local `staged` is "combines non-empty or some part touches scratch"; a declared scratch
    // slot stands for the second disjunct (the part walk is a lambda local to dispatchStages).
    if (!d.matmulCombines.empty() || !d.matmulScratchTypes.empty())
      out.insert(ProgramCondition::MATMUL_STAGED_SCRATCH);
    // RDT:1586-1612, over the same list, with the same operand and type selection.
    for (const MatmulScratchCombine& combine : d.matmulCombines) {
      const DataType leftStorage = combine.leftIsRealInput
          ? d.slot.inputs.at(static_cast<size_t>(combine.left)).type
          : d.matmulScratchTypes.at(static_cast<size_t>(combine.left));
      if (leftStorage != d.compute) out.insert(ProgramCondition::MATMUL_COMBINE_WIDENS);
      const DataType outputType = matmulCombineWritesScratch(combine.output)
          ? d.matmulScratchTypes.at(static_cast<size_t>(matmulCombineScratchOrdinal(combine.output)))
          : d.slot.outputs.at(static_cast<size_t>(combine.output)).type;
      if (outputType != d.compute) out.insert(ProgramCondition::MATMUL_COMBINE_NARROWS);
    }
    return;
  }
  // RDT:1717-1718: an addressing the contraction does not support declines on EVERY lane before any token
  // (the unstaged source is RowDispatchSelect.cpp:1488, a batched presentation it cannot address). That is
  // MATMUL's case of DISPATCH_DECLINED, a DECLINE known from the dispatch and not a token set: programTokens
  // answers *declared == false because the table has no decline outcome yet, and no `when` names it.
  // Fields read: d.matmulParts (empty, above) and d.matmulAddressing.reason (through supported()).
  const MatmulAddressing& a = d.matmulAddressing;
  if (!a.supported()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  out.insert(ProgramCondition::MATMUL_OWN_CONTRACTION);
  // RDT:574-591 on the translated route: any whole-presented operand view, or the output view, that is not
  // a direct reshape. The same two functions admitWholeMatmulPresentation calls, over the same arguments.
  const MatmulCanonical canonical = matmulCanonical(a);
  bool indirect = false;
  for (const MatmulWholePresentation& view : row_dispatch::wholeMatmulInputs(d)) indirect = indirect || !view.direct;
  indirect = indirect || !matmulWholePresentation(a.output, canonical.output, canonical.outputComponents).direct;
  if (indirect) out.insert(ProgramCondition::MATMUL_WHOLE_VIEW_INDIRECT);
  // RDT:1720: the program folds passes. A whole lane's admitGeometry (KT:6742) runs over the canonical left
  // operand and its K axis with count == extent (RDT:1744-1746, KT:6743), so only the width an expanded fold
  // pads to can differ (KT:3721-3724); the padded-axis rule (REDUCE_EXTENT_PADDED) never fires.
  if (!d.matmulProgram.passes.empty()) {
    // RDT:1720-1722: the passes' fold order is the dispatch's own native order on both presentations
    // (dispatchFoldOrder's MATMUL case reads no lane trait, RDS:76-91), so a dispatch it declines (no row, or a
    // native order nativeOrderOf cannot state) declines on every lane before any token. An order a position lane
    // cannot stream (KT:7101-7105) declines on that presentation only. Fields read: d.row, d.matmulAddressing.k,
    // d.matmulProgram.passes (through dispatchFoldOrder).
    ReduceOrder order;
    if (!dispatchFoldOrder(d, LaneTableTraits{}, KernelStage{}, order).empty()) {
      out.insert(ProgramCondition::DISPATCH_DECLINED);
      return;
    }
    if (!kernel_templates::powerOfTwo(order.lanes) || !kernel_templates::powerOfTwo(order.group) || order.blocks < 1)
      out.insert(ProgramCondition::MATMUL_PASS_ORDER_NOT_STREAMABLE);
    out.insert(ProgramCondition::MATMUL_PASSES);
    LongType extent = 1;
    if (presentedExtentOf(canonical.left, std::vector<int>{canonical.kAxis}, extent) &&
        kernel_templates::expandedPresentedExtent(extent) != extent)
      out.insert(ProgramCondition::REDUCE_EXTENT_NOT_POWER_OF_TWO);
  }
}

// ── scan and carried kinds ───────────────────────────────────────────────────────────────────────

// The overflow guards of the carried stage plans: the same arithmetic as checkedProduct / scratchFits of
// CarriedStageHooks.cpp:79-93, which sit in that file's anonymous namespace and cannot be called from here.
bool carriedProductFits(const std::vector<LongType>& extents, LongType& result) {
  result = 1;
  for (LongType extent : extents) {
    if (extent < 0 || (extent != 0 && result > std::numeric_limits<LongType>::max() / extent)) return false;
    result *= extent;
  }
  return true;
}

bool carriedScratchFits(LongType elements, DataType type) {
  if (elements < 0 || type == DataType::UNKNOWN || type == DataType::INHERIT) return false;
  const auto bytes = DataTypeUtils::sizeOfElement(type);
  return bytes > 0 &&
         static_cast<uint64_t>(elements) <= static_cast<uint64_t>(std::numeric_limits<LongType>::max()) / bytes;
}

void conditionsOfScan(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // RDT:1771 (no program) and the contract's own reason (RowDispatchSelect.cpp:2970-2974, ScanContract.h:212):
  // declined on every lane before any stage.
  if (!d.hasProgram() || !d.scan.supported()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // scan_stage::planOf's first statements (SSH:47-56), reached on every route (SSH:250, 437, 515): a geometry whose
  // rows * count * widest element exceeds INT64 is rejected with "scan geometry exceeds INT64". A supported
  // contract has typed elements; a zero width (every type UNKNOWN) divides by zero in planOf, which states no
  // decline for it, so it is a defect here and never a row fact.
  const DispatchScanGeometry geometry = dispatchScanGeometry(d);
  const size_t width = std::max<size_t>(
      DataTypeUtils::sizeOfElement(geometry.accumulator),
      std::max<size_t>(DataTypeUtils::sizeOfElement(d.scan.heldType), DataTypeUtils::sizeOfElement(d.scan.outputType)));
  if (width == 0) THROW_EXCEPTION("conditionsOfScan: a supported scan contract has no typed element (zero width)");
  const LongType limit = std::numeric_limits<LongType>::max() / static_cast<LongType>(width);
  if (geometry.count < 0 || geometry.rows < 0 || (geometry.count != 0 && geometry.rows > limit / geometry.count)) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // planOf SSH:87-94: a plan that is not single-stage (the lane's fold order decides, SSH:66, 79) tiles every
  // scan but the affine-only one over the block resolveScanBlock resolves, and rejects padded tiles beyond INT64.
  if (d.scan.expansion != ScanExpansion::CUMPROD_BP_SCAN && geometry.count > 0) {
    const ScanBlock block = resolveScanBlock(ScanAssociation::KOGGE_STONE_TILED, geometry.rows, geometry.count,
                                             DataTypeUtils::sizeOfElement(geometry.accumulator));
    const LongType tiles = geometry.count / block.tileSize + (geometry.count % block.tileSize != 0);
    const LongType threads = block.threads;
    if (geometry.rows > limit / tiles / threads || geometry.rows > limit / tiles / block.tileSize)
      out.insert(ProgramCondition::SCAN_PADDED_TILES_EXCEED_INT64);
    // scan_stage::tensorized::foldsTiled: the SERIAL step of a floating monoid line (CUMPROD_BP_SCAN has none).
    if (DataTypeUtils::isR(geometry.accumulator)) out.insert(ProgramCondition::SCAN_FLOATING_MONOID_FOLD);
  }
}

void conditionsOfRecurrentScan(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // RDT:1771; carried::recurrentScanReason (CSH.cpp:148-155, CSH:499-500, familyStages CSH.cpp:324-325).
  if (!d.hasProgram() || !carried::recurrentScanReason(d).empty()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // familyStages (CSH.cpp:335-337) and singleInvocationStage (CSH.cpp:62-68).
  LongType rows = 0;
  if (!carriedProductFits({d.recurrentScan.batch, d.recurrentScan.heads, d.recurrentScan.c}, rows) ||
      d.slot.outputs.empty()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // CSH:504-506 over recurrentScanOperands (CSH.cpp:132, 142).
  const RecurrentScanOperands operands = carried::recurrentScanOperands(d);
  if (operands.actualLen >= 0) out.insert(ProgramCondition::RECURRENT_SCAN_ACTUAL_LEN);
  if (operands.prefix >= 0) out.insert(ProgramCondition::RECURRENT_SCAN_PREFIX);
  if (operands.commitFlag >= 0) out.insert(ProgramCondition::RECURRENT_SCAN_COMMIT);
}

void conditionsOfTriangularSolve(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // RDT:1771; carried::triangularSolveReason (CSH.cpp:165-178, CSH:547-548, familyStages CSH.cpp:342-343). The
  // reason also guarantees two inputs and an output, so outputs[0] is safe below.
  if (!d.hasProgram() || !carried::triangularSolveReason(d).empty()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // familyStages scratch geometry (CSH.cpp:346-353).
  const TriangularSolveGeometry geometry = carried::triangularSolveGeometryOf(d);
  std::vector<LongType> extents = geometry.batchShape;
  extents.push_back(geometry.columns);
  LongType rows = 0, elements = 0;
  if (!carriedProductFits(extents, rows) || !carriedProductFits({rows, geometry.n}, elements) ||
      !carriedScratchFits(elements, d.slot.outputs[0].type))
    out.insert(ProgramCondition::DISPATCH_DECLINED);
}

void conditionsOfLinalg(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // RDT:1771; carried::linalgReason (CSH.cpp, CSH admitFamilyStage LINALG, familyStages): the contract's own reason,
  // svd (whose native arithmetic no central program states), matrix_inverse and lstsq wherever a native kernel exists,
  // a missing operand or output, an order beyond the work type's exact integers and a scratch geometry beyond INT64 all
  // decline on every lane before any token.
  // The reason also guarantees the operands and outputs familyStages reads.
  if (!d.hasProgram() || !carried::linalgReason(d).empty()) out.insert(ProgramCondition::DISPATCH_DECLINED);
}

void conditionsOfCtc(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // RDT:1771; ctc_stage::reasonOf (CtcStageHooks.cpp; admitFamilyStage CTC and familyStages both read it): the
  // contract's own reason, an op without a lattice program (beam search, greedy decoding), operands native's own checks
  // would reject, labels with no columns (native's empty-input rule) and a lattice geometry or scratch beyond INT64
  // decline on every lane before any token. The reason also guarantees the four operands and one output the geometry
  // and the stage read.
  if (!d.hasProgram() || !ctc_stage::reasonOf(d).empty()) out.insert(ProgramCondition::DISPATCH_DECLINED);
}

void conditionsOfDenseRecurrence(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // RDT:1771; carried::denseRecurrenceReason (CSH.cpp:234-282, CSH:591-592, familyStages CSH.cpp:358-359): the
  // contract's own reason and the shape reason decline on every lane.
  if (!d.hasProgram() || !carried::denseRecurrenceReason(d).empty()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // singleInvocationStage (CSH.cpp:62-68, 376).
  if (d.slot.outputs.empty()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // DRT emitDenseRecurrenceTensorizedCellProgram (hasSeqLenMask = geometry.seqLenMask >= 0): a per-batch seqLen /
  // maxTimeStep operand on a cell schedule (LSTM_LAYER, GRU, ELMAN_RNN) makes the whole-space region SELECT: the live
  // freeze of the carried state, the dead step's zero output, the backward walk's time index and the empty-sequence
  // zero of hLast / cLast. The SRU schedule reads no such operand. The WHOLE entry states the SELECT as a block.
  const DenseRecurrenceGeometry geometry = carried::denseRecurrenceGeometryOf(d);
  if (d.denseRecurrence.program.kind != DenseRecurrenceOpKind::SRU && geometry.seqLenMask >= 0)
    out.insert(ProgramCondition::DENSE_RECURRENCE_SEQ_LEN_MASK);
  // familyStages (CSH.cpp:368-375): the runtime-loop scratch ring, built off a whole-space lane only; the
  // POSITION entry states it as a block.
  if (geometry.runtimeLoop(d.denseRecurrence.program)) {
    const auto& request = d.denseRecurrence.program.scratchRequest;
    LongType elements = 0;
    if (request.slotCount <= 0 || !carriedProductFits({request.slotCount, geometry.batch, geometry.hidden}, elements) ||
        !carriedScratchFits(elements, request.dtype))
      out.insert(ProgramCondition::DENSE_RECURRENCE_SCRATCH_EXCEEDS_INT64);
  }
}

void conditionsOfEinsum(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // RDT:1771; the plan's own reason (CSH:669-670, familyStages CSH.cpp:380-381).
  const EinsumPlan plan = carried::einsumPlan(d);
  if (!d.hasProgram() || !plan.ok()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // familyStages (CSH.cpp:391-394): every chain intermediate is held in the output's type. The source reads
  // outputs.front() with no emptiness check and states no decline for an empty list, so a plan with an
  // intermediate and no output is a defect here and never a row fact.
  if (!plan.scratchElements.empty() && d.slot.outputs.empty())
    THROW_EXCEPTION("conditionsOfEinsum: an einsum plan with a chain intermediate has no output to type it");
  for (LongType elements : plan.scratchElements)
    if (!carriedScratchFits(elements, d.slot.outputs.front().type)) {
      out.insert(ProgramCondition::DISPATCH_DECLINED);
      return;
    }
  // familyStages (CSH.cpp:396-405): a stage whose output geometry exceeds INT64, or that names an intermediate
  // the plan does not declare, rejects the stage plan on every lane.
  for (const EinsumStagePlan& part : plan.stages) {
    if (part.outElements() < 0) {
      out.insert(ProgramCondition::DISPATCH_DECLINED);
      return;
    }
    std::vector<int> ordinals;
    for (const EinsumOperandView& operand : part.operands)
      if (operand.input < 0) ordinals.push_back(operand.scratch);
    if (part.output < 0) ordinals.push_back(part.scratch);
    for (int ordinal : ordinals)
      if (ordinal < 0 || static_cast<size_t>(ordinal) >= plan.scratchElements.size()) {
        out.insert(ProgramCondition::DISPATCH_DECLINED);
        return;
      }
  }
  // Per stage (CSH:677-683): one operand is a reduction stage, which loops and fills when it folds contracted
  // labels (CSH:680); any other operand count is the contraction branch (CSH:683). A reduction stage that sums a
  // whole operand of more than one element down to one is planned only in the host fold order: einsumFoldChunks
  // rejects it for every other order (CSH.cpp:298, 314-315).
  for (const EinsumStagePlan& part : plan.stages) {
    if (part.operands.size() == 1) {
      if (part.contracted.empty()) continue;
      out.insert(ProgramCondition::EINSUM_REDUCTION_STAGE_FOLDS);
      if (part.contraction > 1 && part.outElements() == 1) out.insert(ProgramCondition::EINSUM_WHOLE_OPERAND_SUM);
    } else {
      out.insert(ProgramCondition::EINSUM_CONTRACTION_STAGE);
    }
  }
}

// ── shape-constant kinds ─────────────────────────────────────────────────────────────────────────

// The six shape-constant kinds (ShapeConstantStageHooks.h) have one stage over their one output
// (SCH.cpp:34-42 singleElementwiseStage, 46-67): a dispatch with no output has its stage plan rejected before any
// token (SCH.cpp:36-39; RDT:1834-1835). Each kind then declines from its own contract before the requireTokens
// call and has no branch that asks a token conditionally, so DISPATCH_DECLINED is the only condition any of them
// holds. A decline that depends on the device profile or the lane's coverage is not a condition.
void conditionsOfRotation(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // SCH.cpp:36-39; SCH:615 (the contract is not supported); SCH:616-617 (no central element or angle program).
  if (d.slot.outputs.empty() || !d.rotation.supported() || d.row == nullptr || d.row->rotationElement.empty() ||
      d.row->rotationAngle.empty())
    out.insert(ProgramCondition::DISPATCH_DECLINED);
}

void conditionsOfPositionBias(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // SCH.cpp:36-39; SCH:846 (the contract is not supported); SCH:847 (the row has no central program).
  if (d.slot.outputs.empty() || !d.positionBias.supported() || d.row == nullptr || d.row->positionBias.empty())
    out.insert(ProgramCondition::DISPATCH_DECLINED);
}

void conditionsOfOneHot(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // SCH.cpp:36-39; SCH:203 (the contract is not ok).
  if (d.slot.outputs.empty() || !d.oneHot.ok()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // SCH:204-207: the product of the output extents after the one-hot axis. The axis is normalized into
  // [0, outputRank) once the contract is ok (ConstantGenerationContract.h:73).
  // shape_constant_hooks::oneHotSuffixSizeOf is the one computation admitOneHot, emitOneHot and this function share.
  if (shape_constant_hooks::oneHotSuffixSizeOf(d.oneHot.axis, d.slot.outputs.front().shape) <= 0)
    out.insert(ProgramCondition::DISPATCH_DECLINED);
}

void conditionsOfSequenceMask(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // SCH.cpp:36-39; SCH:302 (the contract is not ok); SCH:303 (an empty width).
  if (d.slot.outputs.empty() || !d.sequenceMask.ok() || d.sequenceMask.width <= 0)
    out.insert(ProgramCondition::DISPATCH_DECLINED);
}

void conditionsOfBroadcastShape(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // SCH.cpp:36-39; SCH:392 (the contract is not ok).
  if (d.slot.outputs.empty() || !d.broadcastShape.ok()) out.insert(ProgramCondition::DISPATCH_DECLINED);
}

void conditionsOfReductionShape(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // SCH.cpp:36-39; SCH:461 (the contract is not ok).
  if (d.slot.outputs.empty() || !d.reductionShape.ok()) out.insert(ProgramCondition::DISPATCH_DECLINED);
}

// ── KV-cache, vision-merge and slot-move kinds ───────────────────────────────────────────────────

// KvCacheStageHooks.h kv_cache_stage::freshIArgOf (Walk::freshIArg): IArg `index` of the dispatch's own slot, 0 when
// absent (the fallback the native ops apply).
LongType kvFreshIArg(const RowDispatch& d, size_t index) { return kv_cache_stage::freshIArgOf(d, index); }

// KvCacheStageHooks.h:449 (writeInputTarget): the written operand is stored as an integer or BOOL type that is
// not the stage's compute type.
bool kvInputWriteNarrows(DataType target, DataType compute) {
  return (DataTypeUtils::isZ(target) || target == DataType::BOOL) && target != compute;
}

void conditionsOfKvCacheUpdate(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // RDT:1771-1773, the first decline of admitSlot: a describer that declined the slot set nativeReason.
  // KvCachePositionTemplates.h:166-178: one stage per copy; no copy is "runs as no stage" (RDT:1836-1837) and a
  // negative element count is the plan's own rejection (:171-174).
  if (!d.hasProgram() || d.kvCacheUpdate.copies.empty()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // KvCacheStageHooks.h:162-167 runCacheUpdate: every copy's stage refuses an invalid start position, decided
  // from d.slot.iArgs and the copy's own extents.
  const LongType startPosition = kvFreshIArg(d, 0);
  for (const KvCacheUpdateCopy& copy : d.kvCacheUpdate.copies)
    if (copy.outputElements < 0 || startPosition < 0 || startPosition + copy.newSteps > copy.cacheSteps) {
      out.insert(ProgramCondition::DISPATCH_DECLINED);
      return;
    }
  // KvCacheStageHooks.h:510-511 writeOutput, on the dispatch's own storage.
  if (DataTypeUtils::isZ(d.storage) || d.storage == DataType::BOOL)
    out.insert(ProgramCondition::KV_OUTPUT_STORAGE_INTEGRAL);
}

void conditionsOfKvScatter(const RowDispatch& d, std::set<ProgramCondition>& out) {
  if (!d.hasProgram()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // KvCacheStageHooks.h:69-78: one stage per (static, present) pair; fewer than two inputs is no stage
  // (RDT:1836-1837).
  const size_t pairs = d.slot.inputs.size() / 2;
  if (pairs == 0) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // KvCacheStageHooks.h:196, 199-204 runScatter: batched is inputs.size() > 2; every pair's cachePos must lie in
  // its static buffer's sequence extent (inputs[2 * pair].shape[2]).
  const bool batched = d.slot.inputs.size() > 2;
  if (batched) out.insert(ProgramCondition::KV_SCATTER_BATCHED);
  const LongType cachePos = kvFreshIArg(d, 0);
  // KvCacheStageHooks.h:109-125: the stage's compute type (lane-independent, the two-argument positionIndexType
  // of RDT:703-705).
  const DataType compute = kvPositionType(d);
  bool inputWriteNarrows = false;
  for (size_t pair = 0; pair < pairs; ++pair) {
    const SlotOperand& staticOperand = d.slot.inputs[2 * pair];
    if (cachePos < 0 || cachePos >= staticOperand.shape.at(2)) {
      out.insert(ProgramCondition::DISPATCH_DECLINED);
      return;
    }
    // KvCacheStageHooks.h:217: writeInputTarget only when batched.
    if (batched && kvInputWriteNarrows(staticOperand.type, compute)) inputWriteNarrows = true;
  }
  // KvCacheStageHooks.h:218, 510-511: pair 0 always writes output 0 through writeOutput.
  if (DataTypeUtils::isZ(d.storage) || d.storage == DataType::BOOL)
    out.insert(ProgramCondition::KV_OUTPUT_STORAGE_INTEGRAL);
  if (inputWriteNarrows) out.insert(ProgramCondition::KV_INPUT_WRITE_NARROWS);
}

void conditionsOfKvScatterDynamic(const RowDispatch& d, std::set<ProgramCondition>& out) {
  if (!d.hasProgram()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // KvCacheStageHooks.h kv_cache_stage::scatterDynamicModeOf: mode is IArg 0 and defaults to 0 (the scatter mode); mode 1
  // is the advance.
  const LongType mode = kv_cache_stage::scatterDynamicModeOf(d);
  if (mode == 1) {
    // KvCacheStageHooks.h:90-91, 257-266: one stage, writeInputTarget on the shared position input (ordinal 2) in
    // the dispatch's INT64 compute (familyLaneTypes, :126-139).
    if (kvInputWriteNarrows(d.slot.inputs.at(2).type, DataType::INT64))
      out.insert(ProgramCondition::KV_INPUT_WRITE_NARROWS);
    return;
  }
  // KvCacheStageHooks.h:93-102: one scatter stage per group plus (for mode 0) the payload and code status stages;
  // the status walk asks NARROW unconditionally (:281). Mode 2 (BSHD window) emits only the group scatter stages.
  if (mode == 0) out.insert(ProgramCondition::KV_SCATTER_DYNAMIC_STATUS);
  // KvCacheStageHooks.h:229-250: each group writes its own cache operand (ordinal 3 * group) in INT64 compute.
  for (int group = 0; group < d.kvScatterDynamic.groups; ++group)
    if (kvInputWriteNarrows(d.slot.inputs.at(static_cast<size_t>(3 * group)).type, DataType::INT64))
      out.insert(ProgramCondition::KV_INPUT_WRITE_NARROWS);
}

void conditionsOfPagedKvAppend(const RowDispatch& d, std::set<ProgramCondition>& out) {
  const PagedKvAppendProgram& program = d.pagedKvAppend;
  // RDT:1771-1773; PagedKvAppendStageHooks.h:24-27 (stage plan rejection) and :58 (admitFamilyStage).
  if (!d.hasProgram() || !program.ok()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // PagedKvAppendStageHooks.h:77-80: the carry's source and target are both keyPoolType; the key scatter narrows
  // newKeysType into keyPoolType and the value scatter newValuesType into valuePoolType. Both scatter stages
  // always exist (:37-40).
  if (program.newKeysType != program.keyPoolType || program.newValuesType != program.valuePoolType)
    out.insert(ProgramCondition::PAGED_KV_APPEND_NARROWS);
}

void conditionsOfVisionEmbeddingMerge(const RowDispatch& d, std::set<ProgramCondition>& out) {
  if (!d.hasProgram()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // VisionEmbeddingMergeStageHooks.h:91, 99-103: an empty vision sequence returns before any token.
  if (d.slot.inputs.at(1).shape.at(1) != 0) out.insert(ProgramCondition::VISION_MERGE_HAS_VISION_TOKENS);
  // VisionEmbeddingMergeStageHooks.h:140: the vision storage differs from the output storage (d.storage).
  if (d.slot.inputs.at(1).type != d.storage) out.insert(ProgramCondition::VISION_MERGE_NARROWS_VISION);
}

void conditionsOfTadSlotMove(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // RDT:1771-1773; TadSlotMoveStageHooks.h:143 (stage plan) and :175-176 (admitFamilyStage): describe(d.slot)
  // reads the slot alone and a reason declines every dispatch before any token.
  if (!d.hasProgram() || !tad_slot_move::describe(d.slot).reason.empty())
    out.insert(ProgramCondition::DISPATCH_DECLINED);
}

void conditionsOfIndependentCopy(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // RDT:1771-1773; IndependentCopyStageHooks.h:74 (stage plan) and :96-97 (admitFamilyStage).
  if (!d.hasProgram() || !independent_copy::describe(d.slot).reason.empty())
    out.insert(ProgramCondition::DISPATCH_DECLINED);
}

// ── compaction, optimizer-updater and spatial-transform kinds ────────────────────────────────────

// COMPACTION, POSITION entry. Everything is read from the program the hook itself builds
// (dispatchCompactionProgram, IWH.cpp:127-156; the same call familyStages IWH.cpp:271 and admitFamilyStage
// IWH:534 make). A program that is unsupported declines on every lane before any token (IWH.cpp:272, IWH:535),
// and so does a dispatch with no program (RDT:1771). The branches mirror compactionStageTokens (IWH.cpp:203-232)
// over the stage list compactionStagesOf builds (CompactionTemplates.h:458-498).
void conditionsOfCompaction(const RowDispatch& d, std::set<ProgramCondition>& out) {
  using Form = CompactionProgram::Form;
  using Kind = KernelSpec::CompactionKind;
  if (!d.hasProgram()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  const CompactionProgram program = dispatchCompactionProgram(d);
  if (!program.supported()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  if (program.form == Form::NMS) {
    out.insert(ProgramCondition::COMPACTION_NMS);
    out.insert(ProgramCondition::COMPACTION_PER_POSITION_ONLY);
    return;
  }
  // IWH.cpp:209-212: the membership stage; alwaysFalse is OrderTemplates.h's `classes <= 0 || k <= 0`.
  if (program.form == Form::MEMBERSHIP) {
    out.insert(program.membership.alwaysFalse ? ProgramCondition::COMPACTION_MEMBERSHIP_ALWAYS_FALSE
                                              : ProgramCondition::COMPACTION_MEMBERSHIP_LIVE);
    // familyStages of COMPACTION: a whole-space lane plans only the selection form and the coordinate gather.
    out.insert(ProgramCondition::COMPACTION_PER_POSITION_ONLY);
    return;
  }
  // IWH.cpp:213-214: the one SELECT stage of the selection form.
  if (program.form == Form::SELECT) {
    out.insert(ProgramCondition::COMPACTION_SELECTS);
    // The structural tokens the whole-operand selection asks beside WIDEN and SELECT, read from the very function
    // admission calls (admitWholeOperandSelection), so the two cannot drift: RESHAPE exactly when c.rowSelection,
    // BROADCAST exactly when the held condition, x or y shape differs from the output shape. A selection-form
    // program is built with exactly three inputs (CompactionTemplates.h compactionProgramOf), which that function reads.
    for (TensorOp op : indexed_write::wholeOperandSelectionTokens(program.c)) {
      if (op == TensorOp::RESHAPE) out.insert(ProgramCondition::COMPACTION_SELECT_ROW_MASK);
      if (op == TensorOp::BROADCAST) out.insert(ProgramCondition::COMPACTION_SELECT_OPERANDS_DIFFER);
    }
    return;
  }
  // IWH.cpp:215-229: FLAGS, SCAN_SEED and SCAN_STEP are in the stage list of every other form.
  out.insert(ProgramCondition::COMPACTION_SCANS);
  // IWH.cpp:226-227: the GATHER stage.
  if (program.form == Form::GATHER) out.insert(ProgramCondition::COMPACTION_GATHERS);
  // IWH.cpp:217-218: FLAGS of a key-comparing kind.
  const Kind kind = program.c.kind;
  if (kind == Kind::UNIQUE || kind == Kind::UNIQUE_COUNTS || kind == Kind::LIST_DIFF)
    out.insert(ProgramCondition::COMPACTION_COMPARES_KEYS);
  // familyStages of COMPACTION, wholeSpaceCoordinateStage: the coordinate gather (WHERE_COORDINATES, WHERE_NP) is the
  // one non-selection form a whole-space lane plans; every other form runs per-position stages over stage scratch.
  out.insert(indexed_write::wholeSpaceCoordinateStage(program, CompactionPart::GATHER)
                 ? ProgramCondition::COMPACTION_COORDINATE_GATHER
                 : ProgramCondition::COMPACTION_PER_POSITION_ONLY);
}

// The conversion tokens Walk::cast asks for a conversion from `from` to `to` (UpdaterStageHooks.h:103-129):
// nothing for equal types; WIDEN when the source is a narrow float or the target is wider, and NARROW as well
// when the target is a narrow float; otherwise NARROW.
void updaterCastTokens(DataType from, DataType to, bool& widens, bool& narrows) {
  if (from == to) return;
  const bool fromLow = elementTypeInfo(from).isNarrowFloat();
  const bool toLow = elementTypeInfo(to).isNarrowFloat();
  if (fromLow || DataTypeUtils::sizeOfElement(to) > DataTypeUtils::sizeOfElement(from)) {
    widens = true;
    if (toLow) narrows = true;
  } else {
    narrows = true;
  }
}

// OPTIMIZER_UPDATER, both presentations. A dispatch with no program (a describer declined it,
// RowDispatchSelect.cpp:2490-2527) or whose kind has no central program declines before any token (RDT:1771).
// The tokens are those the Walk asks (UpdaterStageHooks.h:36-155) over emitOptimizerUpdaterProgram
// (OptimizerUpdaterContract.h:429-); the branch conditions are read from the same fields.
void conditionsOfUpdater(const RowDispatch& d, std::set<ProgramCondition>& out) {
  using Kind = OptimizerUpdaterKind;
  const OptimizerUpdaterContract& contract = d.optimizerUpdater;
  if (!d.hasProgram() || !contract.ok()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  const Kind kind = contract.kind;
  // UpdaterStageHooks.h:45.
  const bool tensors = d.slot.inputs.size() > static_cast<size_t>(contract.operands);
  if (tensors) out.insert(ProgramCondition::UPDATER_TENSOR_HYPERPARAMETERS);
  // FILL: a plan-constant update reads a coefficient through literal() (UpdaterStageHooks.h:74-78, 94); a tensor
  // update builds its coefficients with constant / oneMinus / the guard's zero, which sgd's one hyper(0) does not.
  if (!tensors || kind != Kind::SGD) out.insert(ProgramCondition::UPDATER_FILLS);
  // SELECT: maxOf of ada_max / ams_grad (OptimizerUpdaterContract.h:246-); a tensor update's guardedEpsilon and
  // orEpsilon (OptimizerUpdaterContract.h:101-) for every kind that has one: not sgd, nesterovs, rms_prop.
  const bool picksMaximum = kind == Kind::ADA_MAX || kind == Kind::AMS_GRAD;
  const bool guardsEpsilon = kind == Kind::ADA_GRAD || kind == Kind::ADA_DELTA || kind == Kind::ADAM ||
                             kind == Kind::ADABELIEF || kind == Kind::ADA_MAX || kind == Kind::NADAM ||
                             kind == Kind::AMS_GRAD;
  if (picksMaximum || (tensors && guardsEpsilon)) out.insert(ProgramCondition::UPDATER_SELECTS);
  // OptimizerUpdaterContract.h:340 (hold), UpdaterStageHooks.h:103-129.
  if (elementTypeInfo(d.storage).isNarrowFloat()) out.insert(ProgramCondition::UPDATER_STORAGE_NARROW);
  // OptimizerUpdaterContract.h:79-84, 375-389.
  if (optimizerUpdaterUsesDoubleSteps(kind, d.storage, tensors)) out.insert(ProgramCondition::UPDATER_DOUBLE_STEPS);
  // OptimizerUpdaterContract.h:343-345: hyper(i) converts the hyperparameter's own type to the storage type.
  if (tensors) {
    bool widens = false;
    bool narrows = false;
    for (int i = 0; i < contract.tArgs; ++i)
      updaterCastTokens(d.slot.inputs.at(static_cast<size_t>(contract.operands + i)).type, d.storage, widens, narrows);
    if (widens) out.insert(ProgramCondition::UPDATER_HYPER_WIDENS);
    if (narrows) out.insert(ProgramCondition::UPDATER_HYPER_NARROWS);
  }
}

// What a random schedule asks beyond the tokens every walked plan asks, read from the instruction list the plan
// carries (the list emitRandomGenerationSchedule interprets through Walk::primitive and Walk::repeat,
// RandomStageHooks.h). Walk::repeat returns its initial carry without running its body when the REPEAT has no round
// (limit <= first) or no carried input (initial is the instruction's `inputs`); a REPEAT that runs asks LOOP
// (Walk::loop) and, per carried value, SELECT. SELECT is otherwise asked by predicateOf (an EXPRESSION output that
// planExprWalk marks boolean, and LESS) and by the SELECT op; AND / NOT map only. LOAD asks TAKE (Walk::load).
struct RandomScheduleReach {
  bool loads = false;
  bool selects = false;
  bool loops = false;
};

void scanRandomSchedule(const std::vector<RandomScheduleInstruction>& code, RandomScheduleReach& reach) {
  using Op = RandomScheduleOp;
  for (const RandomScheduleInstruction& instruction : code) {
    switch (instruction.op) {
      case Op::LOAD: reach.loads = true; break;
      case Op::LESS:
      case Op::SELECT: reach.selects = true; break;
      case Op::EXPRESSION: {
        const ExprWalkPlan walk = planExprWalk(instruction.expression);
        for (int32_t k = 0; walk.ok() && k < instruction.expression.outputCount(); ++k)
          if (walk.booleanValue[static_cast<size_t>(instruction.expression.outputIndex(k))] != 0) reach.selects = true;
        break;
      }
      case Op::REPEAT:
        if (instruction.limit > instruction.first && !instruction.inputs.empty()) {
          reach.loops = true;
          reach.selects = true;
          scanRandomSchedule(instruction.body, reach);
        }
        break;
      default: break;
    }
  }
}

// RANDOM_GENERATION, both presentations. Everything is read from randomFamilyPlanOf(d), the plan admitFamilyStage
// walks: a function of the row, the slot and the runtime-state binding that takes no lane. A plan with a reason
// (no program, a refused storage or operand layout, a permutation of 2^40 rows or more, a missing generator operand,
// ...) declines on every lane before any token (admitFamilyStage, familyStages). An empty output admits with no walk
// and no token, so no other condition holds for it.
void conditionsOfRandomGeneration(const RowDispatch& d, std::set<ProgramCondition>& out) {
  using Program = RandomFamilyProgram;
  const RandomFamilyPlan plan = randomFamilyPlanOf(d);
  if (!plan.ok()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  if (plan.elements == 0) return;
  out.insert(ProgramCondition::RANDOM_WALKS);
  // plan.draws: the program loads the generator state (Walk::loadState): a MAP with a DRAW input, INTEGER_UNIFORM,
  // DROPOUT, a BIAS_SUM that applies dropout, a schedule with a DRAW the program reaches (ScheduleFacts).
  if (plan.draws) out.insert(ProgramCondition::RANDOM_DRAWS);
  bool loads = false;
  bool selects = false;
  bool loops = false;
  switch (plan.program) {
    case Program::MAP:
      // Walk::mapProgram: a TENSOR input is a load of an operand element.
      for (const RandomGenerationMapInput& input : plan.map.inputs)
        if (input.source == RandomGenerationMapInput::Source::TENSOR) loads = true;
      break;
    case Program::INTEGER_UNIFORM:
      // Walk::integerProgram (through Walk::bound): a bound that names a tensor input is a scalar load.
      loads = plan.low.input >= 0 || plan.high.input >= 0;
      break;
    case Program::DROPOUT:   // Walk::dropoutProgram loads dropout's x
    case Program::BIAS_SUM:  // Walk::biasSumProgram loads x, bias and residual
      loads = true;
      break;
    case Program::SCHEDULE: {
      RandomScheduleReach reach;
      scanRandomSchedule(plan.schedule.instructions, reach);
      loads = reach.loads;
      selects = reach.selects;
      loops = reach.loops;
      break;
    }
    case Program::PERMUTATION:
      // Walk::permutationProgram: the element copy (fewer than two rows), the input's snapshot and the gather of its
      // rows are loads of the input; two or more rows also permute through the loops and swaps of the levels.
      loads = true;
      if (plan.permutationRows >= 2) out.insert(ProgramCondition::RANDOM_PERMUTES);
      break;
    case Program::BERNOULLI_WORDS:
      // Walk::bernoulliWordsProgram: the generator state and the draw's words; a tArg p is a FILL of its threshold
      // words, a scalar DOUBLE p tensor a load of its bits (Walk::loadBits) whose threshold maps in-kernel.
      loads = plan.bernoulliWords.input >= 0;
      break;
    case Program::NONE: break;  // unreachable: plan.ok()
  }
  if (loads) out.insert(ProgramCondition::RANDOM_READS_OPERAND);
  if (selects) out.insert(ProgramCondition::RANDOM_SELECTS);
  if (loops) out.insert(ProgramCondition::RANDOM_LOOPS);
}

// SPATIAL_TRANSFORM, both presentations. A dispatch with no program, or whose contract is unsupported, declines
// before any token (RDT:1771, SpatialTransformStageHooks.h:374). The one token is NARROW when the lane compute
// type differs from the storage type (STH:362-368, 380-382): AFFINE_GRID computes in
// floatAccumulatorOf(storage, DOUBLE_OR_FLOAT32) (familyLaneTypes, STH.cpp:42-47), DEFORMABLE_CONV2D in the
// contract's accumulator (native's AccT, familyLaneTypes), GRID_SAMPLE in the dispatch's own compute type
// (dispatchLaneTypes, RDS:626).
void conditionsOfSpatialTransform(const RowDispatch& d, std::set<ProgramCondition>& out) {
  const SpatialTransformerContract& c = d.spatialTransformer;
  if (!d.hasProgram() || !c.supported()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  const DataType compute = c.kind == SpatialTransformerKind::AFFINE_GRID
                               ? floatAccumulatorOf(c.storage, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32)
                               : c.kind == SpatialTransformerKind::DEFORMABLE_CONV2D ? c.accumulator : d.compute;
  if (compute != c.storage) out.insert(ProgramCondition::SPATIAL_TRANSFORM_COMPUTE_DIFFERS_FROM_STORAGE);
}

// The conditions of a supported attention row on a whole-space lane (attention_whole::planOf, AC; the composition
// attention_whole::admit walks): ATTENTION_WHOLE_DECLINED when the plan names a reason, otherwise the four coordinate
// conditions (a causal / sliding-window key exclusion; a split past / current KV buffer; a bias with more columns than
// the key extent; an active in-place KV cache, which the lane writes through its in-place-written-input write) and the
// shape condition of the key fold: admitGeometry's lane overload over the scores' last axis (extent == count, so the
// padded-axis rule never fires) asks PAD of an expanded fold exactly when the key extent is not what it pads to
// (KT:3721-3724). The conditions read nothing of the lane; the per-position presentation ignores the ones it does not
// state (it derives ATTENTION_CACHE_WRITE for its own cache-write stages below as well).
void addAttentionWholeConditions(const RowDispatch& d, std::set<ProgramCondition>& out) {
  const attention_whole::Plan whole = attention_whole::planOf(d);
  if (!whole.ok()) {
    out.insert(ProgramCondition::ATTENTION_WHOLE_DECLINED);
    return;
  }
  if (whole.bounded) out.insert(ProgramCondition::ATTENTION_WHOLE_BOUNDED);
  if (whole.dual) out.insert(ProgramCondition::ATTENTION_WHOLE_PAST_GATHER);
  if (whole.bias >= 0 && whole.biasColumns > whole.seqK) out.insert(ProgramCondition::ATTENTION_WHOLE_BIAS_PREFIX);
  if (whole.cacheWrite) out.insert(ProgramCondition::ATTENTION_CACHE_WRITE);
  if (kernel_templates::expandedPresentedExtent(whole.seqK) != whole.seqK)
    out.insert(ProgramCondition::REDUCE_EXTENT_NOT_POWER_OF_TWO);
}

// ATTENTION. AC =impl/AttentionStageHooks.cpp, AH = AttentionStageHooks.h, ABH = AttentionBpStageHooks.h.
void conditionsOfAttention(const RowDispatch& d, std::set<ProgramCondition>& out) {
  const AttentionContract& c = d.attention;
  // RDT:1771-1773 (a dispatch with no program) and AC:829 (dispatchAttentionFwdStages): an unsupported attention
  // contract has no stage, so every lane declines it. Fields read: d.attention.reason (through supported()).
  if (!c.supported()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // The whole-space composition's own conditions, decided before the per-position branches below return.
  addAttentionWholeConditions(d, out);
  // AH:1159-1168, AC:638: a projected row runs the staged program of dispatchAttentionFwdStages and never the
  // fused row walk. The traits it is built over only set each stage's lane count (attentionBpFixupReduceLanes,
  // AC:754-765), never a step or the rejection, so default traits state the program every lane admits. A program
  // that is not ok() is declined by admitStagedProgram on every lane (ABH:75). Fields read: d.attention.projected
  // and what the program builder reads of the dispatch (d.attention, d.storage, the build's native math).
  // A channel-first row (dot_product_attention) runs the same staged program
  // (attentionForwardRunsStagedProgram); ATTENTION_PROJECTED names that program.
  if (attentionForwardRunsStagedProgram(c)) {
    const AttentionBpStages program = dispatchAttentionFwdStages(d, LaneTableTraits{});
    if (!program.ok()) {
      out.insert(ProgramCondition::DISPATCH_DECLINED);
      return;
    }
    out.insert(ProgramCondition::ATTENTION_PROJECTED);
    // ABH:106, ABH:111: admitStagedProgram branches on each step's primitive.
    for (const AttentionBpStep& step : program.steps) {
      if (step.math.primitive == TensorOp::CONTRACT) out.insert(ProgramCondition::ATTENTION_PROJECTED_CONTRACT_STEP);
      if (step.math.primitive == TensorOp::REDUCE) out.insert(ProgramCondition::ATTENTION_PROJECTED_REDUCE_STEP);
    }
    return;
  }
  // AC:645-646: familyStages declines an operand layout the row walk does not address, ahead of its fold-order
  // branch, so every lane declines it. Fields read: c.qIsBSHD, c.kIsBSHD, c.dualBuffer, c.cacheBhsd.
  if (!c.qIsBSHD || (!c.kIsBSHD && !c.dualBuffer && !c.cacheBhsd)) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // The declines the host row program (attentionHostRowRejection, AttentionStageHooks.cpp:289) and the device-block
  // program (attentionDeviceRowRejection, AttentionStageHooks.cpp:391) share, read from the dispatch alone: an operand that is not one of
  // the slot's own, an unpacked query that is neither rank 3 nor rank 4, and a bias whose storage is not a
  // native float (native converts such a bias to the accumulator through NDArray::cast before its kernel; a
  // native-float bias of any width is read in its own storage and widened to compute, like native's <T, B>
  // kernels). Fields read: c, d.slot.inputs, d.row->attentionArgs.packedHeads.
  const attention_family::AttentionHostRowOperands operands = attention_family::attentionHostRowOperands(d);
  if (!operands.ok()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  const bool packed = d.row != nullptr && d.row->attentionArgs.packedHeads;
  if (!packed && operands.queryRank != 4 && operands.queryRank != 3) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  if (operands.bias >= 0 && !isNativeFloatStorage(d.slot.inputs.at(static_cast<size_t>(operands.bias)).type)) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  out.insert(ProgramCondition::ATTENTION_FUSED_ROW);
  // The declines only one fold order makes, read from the dispatch: the host row kernel declines a multi-row
  // query (AC:199-202) and an unpacked rank-3 query (AC:205-208). The entry turns each into a prerequisite on the
  // device-block fold. A split past / current KV buffer is no such decline: both fold orders walk it.
  if (c.seqQ != 1) out.insert(ProgramCondition::ATTENTION_MULTI_ROW_QUERY);
  if (!packed && operands.queryRank == 3) out.insert(ProgramCondition::ATTENTION_UNPACKED_RANK3_QUERY);
  // AC:79-91: an active in-place cache inserts the two cache-write stages, which admit only on a lane that
  // writes an input in place (admitAttentionCacheWriteStage, AH:877-880). Fields read: c.gguf.
  if (c.gguf) out.insert(ProgramCondition::ATTENTION_CACHE_WRITE);
}

// ATTENTION_BP. The program admission walks is dispatchAttentionBpStages(d, traits) (ABH:130, RDT:1833): its
// steps and their order come from d.attentionBp and the build alone, and the traits only resize a stage's lanes
// (AC:754-765), so default traits state the same program. Fields read: d.attentionBp (through the planner) and,
// per step, math.primitive and order.
void conditionsOfAttentionBp(const RowDispatch& d, std::set<ProgramCondition>& out) {
  const AttentionBpStages program = dispatchAttentionBpStages(d, LaneTableTraits{});
  // ABH:75 (the planner's rejection: an unsupported contract, a workspace past INT64, a fold order that is not one
  // explicit block) and RDT:1836-1837 (a program with no stage) decline on every lane before any token.
  if (!program.ok() || program.schedule.stages.empty()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  for (const AttentionBpStep& step : program.steps) {
    // ABH:106 and ABH:111, the two primitives a step's admission branches on.
    if (step.math.primitive == TensorOp::CONTRACT) out.insert(ProgramCondition::ATTENTION_BP_CONTRACT_STEP);
    if (step.math.primitive != TensorOp::REDUCE) continue;
    out.insert(ProgramCondition::ATTENTION_BP_REDUCE_STEP);
    // ABH:117-120: a fold block with no valid two-level group geometry declines the step on every lane (the
    // step's order is the program's own, set by the planner, AttentionBpTemplates.h:636).
    if (!kernel_templates::powerOfTwo(step.order.group) || step.order.lanes <= 0 ||
        step.order.lanes % std::min(step.order.lanes, step.order.group) != 0 ||
        step.order.lanes > step.order.group * step.order.group) {
      out.insert(ProgramCondition::DISPATCH_DECLINED);
      return;
    }
  }
}

// CONVOLUTION. RDT = RowDispatchTemplates.h, RDS = impl/RowDispatchStages.cpp.
void conditionsOfConvolution(const RowDispatch& d, std::set<ProgramCondition>& out) {
  // A dispatch whose stage plan is declined declines on every lane before any token (RDT:1833-1835): an
  // unsupported binding or schedule (RDS:204-221), a column program with a rejection (RDS:108), a separable chain
  // whose parts or scratch do not plan (RDS:122-203). The plan is dispatchStages itself, asked with the traits of
  // a lane that presents one position at a time: the CONVOLUTION branches read LaneTableTraits::wholeSpace and
  // nothing else of the traits (RDS:118, 233); a whole-space lane's plan is the same but for asking RESHAPE of a
  // separable chain (traits.wholeSpaceReshapeLegal, CONVOLUTION_SEPARABLE_CHAIN below, granted by plannerTraitsOf)
  // and never staging (RDS:233, whose other arm is the plain one-part stage, never a decline), so a plan rejected
  // here is rejected on every lane.
  // Fields read: whatever dispatchStages reads of the dispatch.
  if (!dispatchStages(d, LaneTableTraits{}).ok()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // RDS:109, 118-121. Fields read: through isSeparableConvolutionWithPointwise.
  if (isSeparableConvolutionWithPointwise(d)) out.insert(ProgramCondition::CONVOLUTION_SEPARABLE_CHAIN);
  // RDS:237-251, RDT:2220-2225: a carried-input convolution's snapshot output is its own positions stage
  // (ConvolutionCarry::PREFIX), whose masked store asks WHEN on a lane that stores per position (a whole-space lane
  // stores each output whole and asks nothing more). The stage list is the dispatch's own
  // (dispatchConvolutionOutputs), each stage's schedule the one admission reads (dispatchConvolutionSchedule): the
  // condition holds exactly when one of them is the snapshot.
  // Fields read: d.convolution.temporalHistory and, through the two calls, d.convolution / bindings / the slot shapes.
  if (d.convolution.temporalHistory) {
    for (const int output : dispatchConvolutionOutputs(d)) {
      if (dispatchConvolutionSchedule(d, output).carry == ConvolutionCarry::PREFIX) {
        out.insert(ProgramCondition::CONVOLUTION_PREFIX_SNAPSHOT);
        break;
      }
    }
  }
  // RDT:1066-1069, 1166-1168: every case but im2col asks LOOP and WIDEN. An im2col is a column program that does
  // not run in reverse; col2im (`reverse`) and every scheduled or separable convolution fold into an accumulator.
  // Fields read: d.convolution.expansion (through isColumnConvolution and dispatchColumnProgram).
  if (!isColumnConvolution(d) || dispatchColumnProgram(d).reverse)
    out.insert(ProgramCondition::CONVOLUTION_ACCUMULATES);
}

// WINDOW. The stage plan familyStages returns (AC:925, WindowInvocation.h:17-20) and the dry-run walk of each stage
// (window_family::Walk, AH:1354-1404) decide each DISPATCH_DECLINED below from d.window alone, so every one declines
// on every lane before any token, on the translated route this table transcribes. Fields read: d.window.rejection
// (through stages()), d.window.pooling, d.window.pool (contract.kernel / stride / dilation / padBefore, inputShape,
// pooledShape, maximum(), computeType()), d.window.resize (inputShape, outputShape) and each stage's rows.
void conditionsOfWindow(const RowDispatch& d, std::set<ProgramCondition>& out) {
  const WindowInvocation& w = d.window;
  // A window program with a rejection has no program (RowDispatchSelect.cpp declines the dispatch with it, so
  // admitSlot returns at RDT:1771-1773) and its stage plan is rejected (RDT:1834-1838).
  const KernelStages plan = w.stages();
  if (!plan.ok() || plan.stages.empty()) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  // Walk::integer refuses a constant beyond +/-2^53 (AH:1408-1412, 1552-1555). The integer operands the programs
  // build are each stage's rows, the operand extents and, for pooling, the window's kernel, stride, dilation and
  // pad (PoolingTemplates.h:154-352 through window_program::Ops::integer, WindowProgram.h:26;
  // ResizeTemplates.h:115-371 build only extents and small tap counts).
  std::vector<LongType> constants;
  for (const KernelStage& stage : plan.stages) constants.push_back(stage.rows);
  if (w.pooling) {
    const ConvolutionContract& c = w.pool.contract;
    for (int axis = 0; axis < w.pool.spatial(); ++axis) {
      constants.push_back(c.kernel[axis]);
      constants.push_back(c.stride[axis]);
      constants.push_back(c.dilation[axis]);
      constants.push_back(c.padBefore[axis]);
    }
    constants.insert(constants.end(), w.pool.inputShape.begin(), w.pool.inputShape.end());
    constants.insert(constants.end(), w.pool.pooledShape.begin(), w.pool.pooledShape.end());
  } else {
    constants.insert(constants.end(), w.resize.inputShape.begin(), w.resize.inputShape.end());
    constants.insert(constants.end(), w.resize.outputShape.begin(), w.resize.outputShape.end());
  }
  if (std::any_of(constants.begin(), constants.end(),
                  [](LongType n) { return n > (LongType{1} << 53) || n < -(LongType{1} << 53); })) {
    out.insert(ProgramCondition::DISPATCH_DECLINED);
    return;
  }
  if (!w.pooling) return;
  // A MAX pool no longer seeds its running maximum with a type-extreme constant (ADR 0181 rule 5: the first in-range
  // tap seeds the fold, PoolingTemplates.h scan()), so INT64 needs no unrepresentable (-2^63) constant and is not
  // declined here.
  // BOOL: a forward MAX pool folds the 0/1 UINT8 carrier (PoolingProgram::foldType), so Walk::compare / Walk::arithmetic
  // never see a BOOL operand; every other BOOL pooling declines in PoolingProgram::rejection(), which the plan.ok() check
  // at the top of this function already covers.
  out.insert(ProgramCondition::WINDOW_POOLING);
}

}  // namespace

const std::vector<ProgramPrimitiveEntry>& programPrimitiveTable() {
  static const std::vector<ProgramPrimitiveEntry> table = buildProgramPrimitiveTable();
  return table;
}

const ProgramPrimitiveEntry& programPrimitives(RowProgramKind kind, ProgramLanePresentation presentation) {
  const int ordinal = static_cast<int>(kind);
  const int lane = static_cast<int>(presentation);
  if (ordinal < kFirstProgramKind || ordinal >= kRowProgramKindCount || lane < 0 ||
      lane >= kProgramLanePresentationCount)
    THROW_EXCEPTION("programPrimitives: the kind has no program-primitive entry (NATIVE or out of range)");
  return programPrimitiveTable()[static_cast<size_t>((ordinal - kFirstProgramKind) * kProgramLanePresentationCount +
                                                     lane)];
}

// The slot rules (ProgramPrimitives.h programSlotRules): what admitDispatch (RowDispatchTemplates.h) declines before it
// consults the kind, so a statement about every kind and both presentations at once.
//   SLOT_DYNAMIC_OUTPUT_SIZE  a dispatch whose slot traits carry OP_TRAIT_DYNAMIC_OUTPUT_SIZE is declined on a lane whose
//                             registered traits do not say dataDependentExtents. The bit is the op's own trait narrowed by
//                             the per-kind describer to what the contract describes (describeCompaction clears it for a
//                             contract with no data-dependent output), so the condition reads the dispatch's own copy,
//                             as admission does.
const std::vector<ProgramWhen>& programSlotRules() {
  static const std::vector<ProgramWhen> rules = [] {
    using C = ProgramCondition;
    const std::vector<ProgramWhen> built = {
        {{C::SLOT_DYNAMIC_OUTPUT_SIZE}, {}, {}, {}, false, {}, {C::LANE_DATA_DEPENDENT_EXTENTS}}};
    for (const ProgramWhen& rule : built) {
      if (rule.allOf.empty()) THROW_EXCEPTION("a program-primitive slot rule names no condition");
      for (ProgramCondition condition : rule.allOf)
        if (programConditionSource(condition) != ProgramConditionSource::ROW)
          THROW_EXCEPTION("a program-primitive slot rule's allOf names a condition that slotConditionsOf does not decide");
      if (rule.requiresLane.empty())
        THROW_EXCEPTION("a program-primitive slot rule states no lane prerequisite");
      for (ProgramCondition condition : rule.requiresLane)
        if (programConditionSource(condition) != ProgramConditionSource::LANE)
          THROW_EXCEPTION("a program-primitive slot rule's requiresLane names a condition that is not a LANE condition");
      if (!rule.tensors.empty() || !rule.exprOps.empty() || !rule.monoids.empty() || rule.declinesByPresentation ||
          !rule.liftedByLane.empty())
        THROW_EXCEPTION("a program-primitive slot rule states more than a lane prerequisite");
    }
    return built;
  }();
  return rules;
}

const char* programConditionName(ProgramCondition condition) {
  switch (condition) {
    case ProgramCondition::CAST_NARROWS: return "CAST_NARROWS";
    case ProgramCondition::FILL_VALUE_FROM_TENSOR: return "FILL_VALUE_FROM_TENSOR";
    case ProgramCondition::FILL_VALUE_FROM_CONSTANT: return "FILL_VALUE_FROM_CONSTANT";
    case ProgramCondition::POSITION_READS_CONTROLS_OR_FILL_OPERAND: return "POSITION_READS_CONTROLS_OR_FILL_OPERAND";
    case ProgramCondition::POSITION_SELECTS_OWNED_READ: return "POSITION_SELECTS_OWNED_READ";
    case ProgramCondition::POSITION_FILLS: return "POSITION_FILLS";
    case ProgramCondition::POSITION_BODY_WITHOUT_MOVEMENT: return "POSITION_BODY_WITHOUT_MOVEMENT";
    case ProgramCondition::REDUCE_FOLDS: return "REDUCE_FOLDS";
    case ProgramCondition::REDUCE_INDEX_MONOID: return "REDUCE_INDEX_MONOID";
    case ProgramCondition::REDUCE_POSITION_CARRIER: return "REDUCE_POSITION_CARRIER";
    case ProgramCondition::SCATTER_INDEX_BASE_OPERAND: return "SCATTER_INDEX_BASE_OPERAND";
    case ProgramCondition::SCATTER_INDEX_FRESH_OUTPUT: return "SCATTER_INDEX_FRESH_OUTPUT";
    case ProgramCondition::SCATTER_INDEX_HAS_ROWS: return "SCATTER_INDEX_HAS_ROWS";
    case ProgramCondition::SCATTER_INDEX_FOLDS_VALUES: return "SCATTER_INDEX_FOLDS_VALUES";
    case ProgramCondition::SCATTER_INDEX_ACCUMULATES: return "SCATTER_INDEX_ACCUMULATES";
    case ProgramCondition::SCATTER_UPDATE_FOLDS: return "SCATTER_UPDATE_FOLDS";
    case ProgramCondition::SCATTER_UPDATE_CONVERTS: return "SCATTER_UPDATE_CONVERTS";
    case ProgramCondition::SCATTER_UPDATE_LOOPED: return "SCATTER_UPDATE_LOOPED";
    case ProgramCondition::ORDER_STAGE_READS_OPERANDS: return "ORDER_STAGE_READS_OPERANDS";
    case ProgramCondition::TOKEN_READS_MASK_OR_HISTORY: return "TOKEN_READS_MASK_OR_HISTORY";
    case ProgramCondition::TOKEN_STORED_ROWS: return "TOKEN_STORED_ROWS";
    case ProgramCondition::MAP_INDEX_READ_ALL_ZERO: return "MAP_INDEX_READ_ALL_ZERO";
    case ProgramCondition::MAP_INDEX_READ_ADDRESSED: return "MAP_INDEX_READ_ADDRESSED";
    case ProgramCondition::MAP_INDEX_READ_ID_STREAM: return "MAP_INDEX_READ_ID_STREAM";
    case ProgramCondition::MAP_INDEX_READ_SELECTS: return "MAP_INDEX_READ_SELECTS";
    case ProgramCondition::MAP_INDEX_READ_UNCLAMPED: return "MAP_INDEX_READ_UNCLAMPED";
    case ProgramCondition::MAP_BODY_PROGRAM: return "MAP_BODY_PROGRAM";
    case ProgramCondition::MAP_POSITIONS_STAGE: return "MAP_POSITIONS_STAGE";
    case ProgramCondition::MAP_BOUND_INPUT: return "MAP_BOUND_INPUT";
    case ProgramCondition::MAP_NARROWS_STORAGE: return "MAP_NARROWS_STORAGE";
    case ProgramCondition::MAP_SUMS_OUTPUT: return "MAP_SUMS_OUTPUT";
    case ProgramCondition::MAP_FOLDS_OUTPUT: return "MAP_FOLDS_OUTPUT";
    case ProgramCondition::NORM_PARAM_REALIGNED: return "NORM_PARAM_REALIGNED";
    case ProgramCondition::NORM_PARAM_GRADIENTS: return "NORM_PARAM_GRADIENTS";
    case ProgramCondition::LOSS_PASSES: return "LOSS_PASSES";
    case ProgramCondition::LOSS_SUMS_TO_WEIGHTS_SHAPE: return "LOSS_SUMS_TO_WEIGHTS_SHAPE";
    case ProgramCondition::MATMUL_STAGED: return "MATMUL_STAGED";
    case ProgramCondition::MATMUL_STAGED_SCRATCH: return "MATMUL_STAGED_SCRATCH";
    case ProgramCondition::MATMUL_OWN_CONTRACTION: return "MATMUL_OWN_CONTRACTION";
    case ProgramCondition::MATMUL_WHOLE_VIEW_INDIRECT: return "MATMUL_WHOLE_VIEW_INDIRECT";
    case ProgramCondition::MATMUL_PASSES: return "MATMUL_PASSES";
    case ProgramCondition::RECURRENT_SCAN_ACTUAL_LEN: return "RECURRENT_SCAN_ACTUAL_LEN";
    case ProgramCondition::RECURRENT_SCAN_PREFIX: return "RECURRENT_SCAN_PREFIX";
    case ProgramCondition::RECURRENT_SCAN_COMMIT: return "RECURRENT_SCAN_COMMIT";
    case ProgramCondition::EINSUM_REDUCTION_STAGE_FOLDS: return "EINSUM_REDUCTION_STAGE_FOLDS";
    case ProgramCondition::EINSUM_CONTRACTION_STAGE: return "EINSUM_CONTRACTION_STAGE";
    case ProgramCondition::DENSE_RECURRENCE_SEQ_LEN_MASK: return "DENSE_RECURRENCE_SEQ_LEN_MASK";
    case ProgramCondition::DENSE_RECURRENCE_SCRATCH_EXCEEDS_INT64: return "DENSE_RECURRENCE_SCRATCH_EXCEEDS_INT64";
    case ProgramCondition::COMPACTION_MEMBERSHIP_ALWAYS_FALSE: return "COMPACTION_MEMBERSHIP_ALWAYS_FALSE";
    case ProgramCondition::COMPACTION_MEMBERSHIP_LIVE: return "COMPACTION_MEMBERSHIP_LIVE";
    case ProgramCondition::COMPACTION_SELECTS: return "COMPACTION_SELECTS";
    case ProgramCondition::COMPACTION_SCANS: return "COMPACTION_SCANS";
    case ProgramCondition::COMPACTION_GATHERS: return "COMPACTION_GATHERS";
    case ProgramCondition::COMPACTION_COMPARES_KEYS: return "COMPACTION_COMPARES_KEYS";
    case ProgramCondition::COMPACTION_PER_POSITION_ONLY: return "COMPACTION_PER_POSITION_ONLY";
    case ProgramCondition::COMPACTION_COORDINATE_GATHER: return "COMPACTION_COORDINATE_GATHER";
    case ProgramCondition::COMPACTION_SELECT_ROW_MASK: return "COMPACTION_SELECT_ROW_MASK";
    case ProgramCondition::COMPACTION_NMS: return "COMPACTION_NMS";
    case ProgramCondition::UPDATER_TENSOR_HYPERPARAMETERS: return "UPDATER_TENSOR_HYPERPARAMETERS";
    case ProgramCondition::UPDATER_FILLS: return "UPDATER_FILLS";
    case ProgramCondition::UPDATER_SELECTS: return "UPDATER_SELECTS";
    case ProgramCondition::RANDOM_DRAWS: return "RANDOM_DRAWS";
    case ProgramCondition::RANDOM_READS_OPERAND: return "RANDOM_READS_OPERAND";
    case ProgramCondition::RANDOM_SELECTS: return "RANDOM_SELECTS";
    case ProgramCondition::RANDOM_LOOPS: return "RANDOM_LOOPS";
    case ProgramCondition::RANDOM_PERMUTES: return "RANDOM_PERMUTES";
    case ProgramCondition::KV_SCATTER_BATCHED: return "KV_SCATTER_BATCHED";
    case ProgramCondition::KV_SCATTER_DYNAMIC_STATUS: return "KV_SCATTER_DYNAMIC_STATUS";
    case ProgramCondition::DISPATCH_DECLINED: return "DISPATCH_DECLINED";
    case ProgramCondition::SLOT_DYNAMIC_OUTPUT_SIZE: return "SLOT_DYNAMIC_OUTPUT_SIZE";
    case ProgramCondition::ATTENTION_FUSED_ROW: return "ATTENTION_FUSED_ROW";
    case ProgramCondition::ATTENTION_PROJECTED: return "ATTENTION_PROJECTED";
    case ProgramCondition::ATTENTION_PROJECTED_CONTRACT_STEP: return "ATTENTION_PROJECTED_CONTRACT_STEP";
    case ProgramCondition::ATTENTION_PROJECTED_REDUCE_STEP: return "ATTENTION_PROJECTED_REDUCE_STEP";
    case ProgramCondition::ATTENTION_CACHE_WRITE: return "ATTENTION_CACHE_WRITE";
    case ProgramCondition::ATTENTION_BP_CONTRACT_STEP: return "ATTENTION_BP_CONTRACT_STEP";
    case ProgramCondition::ATTENTION_BP_REDUCE_STEP: return "ATTENTION_BP_REDUCE_STEP";
    case ProgramCondition::CONVOLUTION_ACCUMULATES: return "CONVOLUTION_ACCUMULATES";
    case ProgramCondition::CONVOLUTION_SEPARABLE_CHAIN: return "CONVOLUTION_SEPARABLE_CHAIN";
    case ProgramCondition::CONVOLUTION_PREFIX_SNAPSHOT: return "CONVOLUTION_PREFIX_SNAPSHOT";
    case ProgramCondition::WINDOW_POOLING: return "WINDOW_POOLING";
    case ProgramCondition::MATMUL_STAGED_READS_REAL_OUTPUT: return "MATMUL_STAGED_READS_REAL_OUTPUT";
    case ProgramCondition::FILL_COMPUTE_DIFFERS_FROM_STORAGE: return "FILL_COMPUTE_DIFFERS_FROM_STORAGE";
    case ProgramCondition::MATMUL_COMBINE_WIDENS: return "MATMUL_COMBINE_WIDENS";
    case ProgramCondition::MATMUL_COMBINE_NARROWS: return "MATMUL_COMBINE_NARROWS";
    case ProgramCondition::UPDATER_STORAGE_NARROW: return "UPDATER_STORAGE_NARROW";
    case ProgramCondition::UPDATER_DOUBLE_STEPS: return "UPDATER_DOUBLE_STEPS";
    case ProgramCondition::UPDATER_HYPER_WIDENS: return "UPDATER_HYPER_WIDENS";
    case ProgramCondition::UPDATER_HYPER_NARROWS: return "UPDATER_HYPER_NARROWS";
    case ProgramCondition::SPATIAL_TRANSFORM_COMPUTE_DIFFERS_FROM_STORAGE:
      return "SPATIAL_TRANSFORM_COMPUTE_DIFFERS_FROM_STORAGE";
    case ProgramCondition::KV_OUTPUT_STORAGE_INTEGRAL: return "KV_OUTPUT_STORAGE_INTEGRAL";
    case ProgramCondition::KV_INPUT_WRITE_NARROWS: return "KV_INPUT_WRITE_NARROWS";
    case ProgramCondition::PAGED_KV_APPEND_NARROWS: return "PAGED_KV_APPEND_NARROWS";
    case ProgramCondition::VISION_MERGE_NARROWS_VISION: return "VISION_MERGE_NARROWS_VISION";
    case ProgramCondition::REDUCE_EXTENT_PADDED: return "REDUCE_EXTENT_PADDED";
    case ProgramCondition::REDUCE_EXTENT_NOT_POWER_OF_TWO: return "REDUCE_EXTENT_NOT_POWER_OF_TWO";
    case ProgramCondition::PRESENTED_FOLD_EXTENT_NOT_POWER_OF_TWO: return "PRESENTED_FOLD_EXTENT_NOT_POWER_OF_TWO";
    case ProgramCondition::VISION_MERGE_HAS_VISION_TOKENS: return "VISION_MERGE_HAS_VISION_TOKENS";
    case ProgramCondition::ATTENTION_MULTI_ROW_QUERY: return "ATTENTION_MULTI_ROW_QUERY";
    case ProgramCondition::ATTENTION_UNPACKED_RANK3_QUERY: return "ATTENTION_UNPACKED_RANK3_QUERY";
    case ProgramCondition::MATMUL_PASS_ORDER_NOT_STREAMABLE: return "MATMUL_PASS_ORDER_NOT_STREAMABLE";
    case ProgramCondition::SCAN_PADDED_TILES_EXCEED_INT64: return "SCAN_PADDED_TILES_EXCEED_INT64";
    case ProgramCondition::EINSUM_WHOLE_OPERAND_SUM: return "EINSUM_WHOLE_OPERAND_SUM";
    case ProgramCondition::COMPACTION_SELECT_OPERANDS_DIFFER: return "COMPACTION_SELECT_OPERANDS_DIFFER";
    case ProgramCondition::NORM_MAIN_CAN_CHUNK: return "NORM_MAIN_CAN_CHUNK";
    case ProgramCondition::NORM_PARAM_CAN_CHUNK: return "NORM_PARAM_CAN_CHUNK";
    case ProgramCondition::REDUCE_CAN_CHUNK: return "REDUCE_CAN_CHUNK";
    case ProgramCondition::LOSS_CAN_CHUNK: return "LOSS_CAN_CHUNK";
    case ProgramCondition::MAP_FOLD_CAN_CHUNK: return "MAP_FOLD_CAN_CHUNK";
    case ProgramCondition::RANDOM_WALKS: return "RANDOM_WALKS";
    case ProgramCondition::REDUCE_EXPANDED: return "REDUCE_EXPANDED";
    case ProgramCondition::CONTRACT_EXPANDED_FOR_CALL: return "CONTRACT_EXPANDED_FOR_CALL";
    case ProgramCondition::LANE_INDEX_BRIDGE: return "LANE_INDEX_BRIDGE";
    case ProgramCondition::LANE_INPUT_WRITE: return "LANE_INPUT_WRITE";
    case ProgramCondition::LANE_OUTPUT_READ: return "LANE_OUTPUT_READ";
    case ProgramCondition::LANE_TENSORIZED_CARRIED_REGION: return "LANE_TENSORIZED_CARRIED_REGION";
    case ProgramCondition::LANE_NATIVE_SCAN_REGION: return "LANE_NATIVE_SCAN_REGION";
    case ProgramCondition::LANE_FOLD_ORDER_HOST_CHUNKS: return "LANE_FOLD_ORDER_HOST_CHUNKS";
    case ProgramCondition::LANE_FOLD_ORDER_DEVICE_BLOCK: return "LANE_FOLD_ORDER_DEVICE_BLOCK";
    case ProgramCondition::LANE_CHUNKED_FOLD: return "LANE_CHUNKED_FOLD";
    case ProgramCondition::LANE_DATA_DEPENDENT_EXTENTS: return "LANE_DATA_DEPENDENT_EXTENTS";
    case ProgramCondition::LANE_WHOLE_SPACE_COORDINATES_FOR_CALL: return "LANE_WHOLE_SPACE_COORDINATES_FOR_CALL";
    case ProgramCondition::COMPACTION_SELECT_BY_OPERANDS_FOR_CALL: return "COMPACTION_SELECT_BY_OPERANDS_FOR_CALL";
    case ProgramCondition::COMPACTION_SELECT_BY_POSITION_FOR_CALL: return "COMPACTION_SELECT_BY_POSITION_FOR_CALL";
    case ProgramCondition::OFFSET_EXPANDED: return "OFFSET_EXPANDED";
    case ProgramCondition::LANE_FLOAT_ONLY_INDEX_ARITHMETIC: return "LANE_FLOAT_ONLY_INDEX_ARITHMETIC";
    case ProgramCondition::LANE_GUARD_NORMALIZED_INT32_CONTROLS: return "LANE_GUARD_NORMALIZED_INT32_CONTROLS";
    case ProgramCondition::BELOW_EXPANDED: return "BELOW_EXPANDED";
    case ProgramCondition::FOLD_ORDER_CHUNKED_FOR_CALL: return "FOLD_ORDER_CHUNKED_FOR_CALL";
    case ProgramCondition::CONTRACT_STATEMENT_USED_FOR_CALL: return "CONTRACT_STATEMENT_USED_FOR_CALL";
    case ProgramCondition::LANE_INDEX_REGION_INT32: return "LANE_INDEX_REGION_INT32";
    case ProgramCondition::LANE_INDEX_REGION_INT64: return "LANE_INDEX_REGION_INT64";
    case ProgramCondition::MATMUL_WHOLE_VIEW_ADDRESSED_FOR_CALL: return "MATMUL_WHOLE_VIEW_ADDRESSED_FOR_CALL";
    case ProgramCondition::ATTENTION_WHOLE_DECLINED: return "ATTENTION_WHOLE_DECLINED";
    case ProgramCondition::ATTENTION_WHOLE_BOUNDED: return "ATTENTION_WHOLE_BOUNDED";
    case ProgramCondition::ATTENTION_WHOLE_PAST_GATHER: return "ATTENTION_WHOLE_PAST_GATHER";
    case ProgramCondition::ATTENTION_WHOLE_BIAS_PREFIX: return "ATTENTION_WHOLE_BIAS_PREFIX";
    case ProgramCondition::NORM_WINDOWED: return "NORM_WINDOWED";
    case ProgramCondition::NORM_ROW_STATISTICS: return "NORM_ROW_STATISTICS";
    case ProgramCondition::NORM_ROW_STATISTICS_GATHERS: return "NORM_ROW_STATISTICS_GATHERS";
    case ProgramCondition::LANE_WHOLE_SPACE_NORM_READY: return "LANE_WHOLE_SPACE_NORM_READY";
    case ProgramCondition::SCAN_FLOATING_MONOID_FOLD: return "SCAN_FLOATING_MONOID_FOLD";
    case ProgramCondition::READS_SHAPE_TABLE: return "READS_SHAPE_TABLE";
    case ProgramCondition::LANE_FOLDS_ORDER_FREE_INDEX_WHOLE: return "LANE_FOLDS_ORDER_FREE_INDEX_WHOLE";
    case ProgramCondition::RUNTIME_ROW_LOOPS: return "RUNTIME_ROW_LOOPS";
    case ProgramCondition::LANE_RUNTIME_LOOP_ROUNDS: return "LANE_RUNTIME_LOOP_ROUNDS";
    case ProgramCondition::MATMUL_STAGED_LOOPS: return "MATMUL_STAGED_LOOPS";
    case ProgramCondition::LANE_STAGE_LOOPS: return "LANE_STAGE_LOOPS";
    case ProgramCondition::TREE_FOLD_EXPANDED: return "TREE_FOLD_EXPANDED";
    case ProgramCondition::GATHER_ROW_EXPANDED: return "GATHER_ROW_EXPANDED";
    case ProgramCondition::CLASS_POSITION_EXPANDED: return "CLASS_POSITION_EXPANDED";
    case ProgramCondition::LANE_POSITIONS_ON_NARROW_CARRIER: return "LANE_POSITIONS_ON_NARROW_CARRIER";
    case ProgramCondition::MATMUL_STAGED_RETYPES_SCRATCH: return "MATMUL_STAGED_RETYPES_SCRATCH";
    case ProgramCondition::LANE_SCRATCH_RETYPE: return "LANE_SCRATCH_RETYPE";
    case ProgramCondition::LANE_WRITTEN_INPUTS_FIRST: return "LANE_WRITTEN_INPUTS_FIRST";
    case ProgramCondition::LANE_SERIAL_SCAN: return "LANE_SERIAL_SCAN";
    case ProgramCondition::LANE_SERIAL_AFFINE_SCAN: return "LANE_SERIAL_AFFINE_SCAN";
  }
  return "UNKNOWN_CONDITION";
}

ProgramConditionSource programConditionSource(ProgramCondition condition) {
  switch (condition) {
    case ProgramCondition::CAST_NARROWS:
    case ProgramCondition::FILL_VALUE_FROM_TENSOR:
    case ProgramCondition::FILL_VALUE_FROM_CONSTANT:
    case ProgramCondition::POSITION_READS_CONTROLS_OR_FILL_OPERAND:
    case ProgramCondition::POSITION_SELECTS_OWNED_READ:
    case ProgramCondition::POSITION_FILLS:
    case ProgramCondition::POSITION_BODY_WITHOUT_MOVEMENT:
    case ProgramCondition::REDUCE_FOLDS:
    case ProgramCondition::REDUCE_INDEX_MONOID:
    case ProgramCondition::REDUCE_POSITION_CARRIER:
    case ProgramCondition::SCATTER_INDEX_BASE_OPERAND:
    case ProgramCondition::SCATTER_INDEX_FRESH_OUTPUT:
    case ProgramCondition::SCATTER_INDEX_HAS_ROWS:
    case ProgramCondition::SCATTER_INDEX_FOLDS_VALUES:
    case ProgramCondition::SCATTER_INDEX_ACCUMULATES:
    case ProgramCondition::SCATTER_UPDATE_FOLDS:
    case ProgramCondition::SCATTER_UPDATE_CONVERTS:
    case ProgramCondition::SCATTER_UPDATE_LOOPED:
    case ProgramCondition::ORDER_STAGE_READS_OPERANDS:
    case ProgramCondition::TOKEN_READS_MASK_OR_HISTORY:
    case ProgramCondition::MAP_INDEX_READ_ALL_ZERO:
    case ProgramCondition::MAP_INDEX_READ_ADDRESSED:
    case ProgramCondition::MAP_INDEX_READ_ID_STREAM:
    case ProgramCondition::MAP_INDEX_READ_SELECTS:
    case ProgramCondition::MAP_INDEX_READ_UNCLAMPED:
    case ProgramCondition::MAP_BODY_PROGRAM:
    case ProgramCondition::MAP_POSITIONS_STAGE:
    case ProgramCondition::MAP_BOUND_INPUT:
    case ProgramCondition::MAP_NARROWS_STORAGE:
    case ProgramCondition::MAP_SUMS_OUTPUT:
    case ProgramCondition::MAP_FOLDS_OUTPUT:
    case ProgramCondition::NORM_PARAM_REALIGNED:
    case ProgramCondition::NORM_PARAM_GRADIENTS:
    case ProgramCondition::LOSS_PASSES:
    case ProgramCondition::LOSS_SUMS_TO_WEIGHTS_SHAPE:
    case ProgramCondition::MATMUL_STAGED:
    case ProgramCondition::MATMUL_STAGED_SCRATCH:
    case ProgramCondition::MATMUL_OWN_CONTRACTION:
    case ProgramCondition::MATMUL_WHOLE_VIEW_INDIRECT:
    case ProgramCondition::MATMUL_PASSES:
    case ProgramCondition::RECURRENT_SCAN_ACTUAL_LEN:
    case ProgramCondition::RECURRENT_SCAN_PREFIX:
    case ProgramCondition::RECURRENT_SCAN_COMMIT:
    case ProgramCondition::EINSUM_REDUCTION_STAGE_FOLDS:
    case ProgramCondition::EINSUM_CONTRACTION_STAGE:
    case ProgramCondition::DENSE_RECURRENCE_SEQ_LEN_MASK:
    case ProgramCondition::DENSE_RECURRENCE_SCRATCH_EXCEEDS_INT64:
    case ProgramCondition::COMPACTION_MEMBERSHIP_ALWAYS_FALSE:
    case ProgramCondition::COMPACTION_MEMBERSHIP_LIVE:
    case ProgramCondition::COMPACTION_SELECTS:
    case ProgramCondition::COMPACTION_SCANS:
    case ProgramCondition::COMPACTION_GATHERS:
    case ProgramCondition::COMPACTION_COMPARES_KEYS:
    case ProgramCondition::COMPACTION_PER_POSITION_ONLY:
    case ProgramCondition::COMPACTION_COORDINATE_GATHER:
    case ProgramCondition::COMPACTION_SELECT_ROW_MASK:
    case ProgramCondition::COMPACTION_NMS:
    case ProgramCondition::UPDATER_TENSOR_HYPERPARAMETERS:
    case ProgramCondition::UPDATER_FILLS:
    case ProgramCondition::UPDATER_SELECTS:
    case ProgramCondition::RANDOM_DRAWS:
    case ProgramCondition::RANDOM_READS_OPERAND:
    case ProgramCondition::RANDOM_SELECTS:
    case ProgramCondition::RANDOM_LOOPS:
    case ProgramCondition::RANDOM_PERMUTES:
    case ProgramCondition::KV_SCATTER_BATCHED:
    case ProgramCondition::KV_SCATTER_DYNAMIC_STATUS:
    case ProgramCondition::DISPATCH_DECLINED:
    case ProgramCondition::SLOT_DYNAMIC_OUTPUT_SIZE:
    case ProgramCondition::ATTENTION_FUSED_ROW:
    case ProgramCondition::ATTENTION_PROJECTED:
    case ProgramCondition::ATTENTION_PROJECTED_CONTRACT_STEP:
    case ProgramCondition::ATTENTION_PROJECTED_REDUCE_STEP:
    case ProgramCondition::ATTENTION_CACHE_WRITE:
    case ProgramCondition::ATTENTION_BP_CONTRACT_STEP:
    case ProgramCondition::ATTENTION_BP_REDUCE_STEP:
    case ProgramCondition::CONVOLUTION_ACCUMULATES:
    case ProgramCondition::CONVOLUTION_SEPARABLE_CHAIN:
    case ProgramCondition::CONVOLUTION_PREFIX_SNAPSHOT:
    case ProgramCondition::WINDOW_POOLING:
    case ProgramCondition::ATTENTION_WHOLE_DECLINED:
    case ProgramCondition::ATTENTION_WHOLE_BOUNDED:
    case ProgramCondition::ATTENTION_WHOLE_PAST_GATHER:
    case ProgramCondition::ATTENTION_WHOLE_BIAS_PREFIX:
    case ProgramCondition::NORM_WINDOWED:
    case ProgramCondition::NORM_ROW_STATISTICS:
    case ProgramCondition::NORM_ROW_STATISTICS_GATHERS:
    case ProgramCondition::TOKEN_STORED_ROWS:
    case ProgramCondition::READS_SHAPE_TABLE:
    case ProgramCondition::RUNTIME_ROW_LOOPS:
    case ProgramCondition::MATMUL_STAGED_LOOPS:
    case ProgramCondition::MATMUL_STAGED_RETYPES_SCRATCH:
    case ProgramCondition::MATMUL_STAGED_READS_REAL_OUTPUT: return ProgramConditionSource::ROW;
    case ProgramCondition::FILL_COMPUTE_DIFFERS_FROM_STORAGE:
    case ProgramCondition::MATMUL_COMBINE_WIDENS:
    case ProgramCondition::MATMUL_COMBINE_NARROWS:
    case ProgramCondition::UPDATER_STORAGE_NARROW:
    case ProgramCondition::UPDATER_DOUBLE_STEPS:
    case ProgramCondition::UPDATER_HYPER_WIDENS:
    case ProgramCondition::UPDATER_HYPER_NARROWS:
    case ProgramCondition::SPATIAL_TRANSFORM_COMPUTE_DIFFERS_FROM_STORAGE:
    case ProgramCondition::KV_OUTPUT_STORAGE_INTEGRAL:
    case ProgramCondition::KV_INPUT_WRITE_NARROWS:
    case ProgramCondition::PAGED_KV_APPEND_NARROWS:
    case ProgramCondition::SCAN_FLOATING_MONOID_FOLD:
    case ProgramCondition::VISION_MERGE_NARROWS_VISION: return ProgramConditionSource::DTYPE;
    case ProgramCondition::REDUCE_EXTENT_PADDED:
    case ProgramCondition::REDUCE_EXTENT_NOT_POWER_OF_TWO:
    case ProgramCondition::PRESENTED_FOLD_EXTENT_NOT_POWER_OF_TWO:
    case ProgramCondition::VISION_MERGE_HAS_VISION_TOKENS:
    case ProgramCondition::ATTENTION_MULTI_ROW_QUERY:
    case ProgramCondition::ATTENTION_UNPACKED_RANK3_QUERY:
    case ProgramCondition::MATMUL_PASS_ORDER_NOT_STREAMABLE:
    case ProgramCondition::SCAN_PADDED_TILES_EXCEED_INT64:
    case ProgramCondition::EINSUM_WHOLE_OPERAND_SUM:
    case ProgramCondition::COMPACTION_SELECT_OPERANDS_DIFFER: return ProgramConditionSource::SHAPE;
    case ProgramCondition::NORM_MAIN_CAN_CHUNK: return ProgramConditionSource::SHAPE;
    case ProgramCondition::NORM_PARAM_CAN_CHUNK: return ProgramConditionSource::SHAPE;
    case ProgramCondition::REDUCE_CAN_CHUNK: return ProgramConditionSource::SHAPE;
    case ProgramCondition::LOSS_CAN_CHUNK: return ProgramConditionSource::SHAPE;
    case ProgramCondition::MAP_FOLD_CAN_CHUNK: return ProgramConditionSource::SHAPE;
    case ProgramCondition::RANDOM_WALKS: return ProgramConditionSource::SHAPE;
    case ProgramCondition::REDUCE_EXPANDED:
    case ProgramCondition::CONTRACT_EXPANDED_FOR_CALL:
    case ProgramCondition::LANE_INDEX_BRIDGE:
    case ProgramCondition::LANE_INPUT_WRITE:
    case ProgramCondition::LANE_OUTPUT_READ:
    case ProgramCondition::LANE_TENSORIZED_CARRIED_REGION:
    case ProgramCondition::LANE_NATIVE_SCAN_REGION:
    case ProgramCondition::LANE_FOLD_ORDER_HOST_CHUNKS:
    case ProgramCondition::LANE_FOLD_ORDER_DEVICE_BLOCK:
    case ProgramCondition::LANE_CHUNKED_FOLD:
    case ProgramCondition::LANE_DATA_DEPENDENT_EXTENTS:
    case ProgramCondition::LANE_WHOLE_SPACE_COORDINATES_FOR_CALL:
    case ProgramCondition::COMPACTION_SELECT_BY_OPERANDS_FOR_CALL:
    case ProgramCondition::COMPACTION_SELECT_BY_POSITION_FOR_CALL:
    case ProgramCondition::OFFSET_EXPANDED:
    case ProgramCondition::LANE_FLOAT_ONLY_INDEX_ARITHMETIC:
    case ProgramCondition::LANE_GUARD_NORMALIZED_INT32_CONTROLS:
    case ProgramCondition::BELOW_EXPANDED:
    case ProgramCondition::FOLD_ORDER_CHUNKED_FOR_CALL:
    case ProgramCondition::CONTRACT_STATEMENT_USED_FOR_CALL:
    case ProgramCondition::LANE_INDEX_REGION_INT32:
    case ProgramCondition::LANE_INDEX_REGION_INT64:
    case ProgramCondition::LANE_FOLDS_ORDER_FREE_INDEX_WHOLE:
    case ProgramCondition::LANE_RUNTIME_LOOP_ROUNDS:
    case ProgramCondition::LANE_STAGE_LOOPS:
    case ProgramCondition::TREE_FOLD_EXPANDED:
    case ProgramCondition::GATHER_ROW_EXPANDED:
    case ProgramCondition::CLASS_POSITION_EXPANDED:
    case ProgramCondition::LANE_POSITIONS_ON_NARROW_CARRIER:
    case ProgramCondition::LANE_SCRATCH_RETYPE:
    case ProgramCondition::LANE_WHOLE_SPACE_NORM_READY:
    case ProgramCondition::LANE_WRITTEN_INPUTS_FIRST:
    case ProgramCondition::LANE_SERIAL_SCAN:
    case ProgramCondition::LANE_SERIAL_AFFINE_SCAN:
    case ProgramCondition::MATMUL_WHOLE_VIEW_ADDRESSED_FOR_CALL: return ProgramConditionSource::LANE;
  }
  return ProgramConditionSource::LANE;
}

const char* programConditionSourceName(ProgramConditionSource source) {
  switch (source) {
    case ProgramConditionSource::ROW: return "ROW";
    case ProgramConditionSource::DTYPE: return "DTYPE";
    case ProgramConditionSource::SHAPE: return "SHAPE";
    case ProgramConditionSource::LANE: return "LANE";
  }
  return "UNKNOWN_SOURCE";
}

const char* programLaneConditionScopeName(ProgramCondition condition) {
  if (programConditionSource(condition) != ProgramConditionSource::LANE) return "-";
  switch (condition) {
    case ProgramCondition::CONTRACT_EXPANDED_FOR_CALL:
    case ProgramCondition::LANE_WHOLE_SPACE_COORDINATES_FOR_CALL:
    case ProgramCondition::COMPACTION_SELECT_BY_OPERANDS_FOR_CALL:
    case ProgramCondition::COMPACTION_SELECT_BY_POSITION_FOR_CALL:
    case ProgramCondition::FOLD_ORDER_CHUNKED_FOR_CALL:
    case ProgramCondition::CONTRACT_STATEMENT_USED_FOR_CALL:
    case ProgramCondition::MATMUL_WHOLE_VIEW_ADDRESSED_FOR_CALL: return "PER_CALL";
    default: return "TYPE";
  }
}

const char* programLaneConditionGroupName(ProgramCondition condition) {
  switch (condition) {
    case ProgramCondition::LANE_FOLD_ORDER_HOST_CHUNKS:
    case ProgramCondition::LANE_FOLD_ORDER_DEVICE_BLOCK: return "FOLD_ORDER";
    case ProgramCondition::COMPACTION_SELECT_BY_OPERANDS_FOR_CALL:
    case ProgramCondition::COMPACTION_SELECT_BY_POSITION_FOR_CALL: return "COMPACTION_SELECT";
    default: return "-";
  }
}

const char* programLanePresentationName(ProgramLanePresentation presentation) {
  switch (presentation) {
    case ProgramLanePresentation::WHOLE: return "WHOLE";
    case ProgramLanePresentation::POSITION: return "POSITION";
  }
  return "UNKNOWN_PRESENTATION";
}

namespace {

// The conditions admitStage decides for `d`: what a dispatch states whether it is admitted as a slot of its
// own or as a part of a staged dispatch (RowDispatchTemplates.h:1583 admits a part through admitStage alone).
void stageConditionsOf(const RowDispatch& d, std::set<ProgramCondition>& found) {
  switch (d.kind) {
    case RowProgramKind::MAP: conditionsOfMap(d, found); break;
    case RowProgramKind::NORM: conditionsOfNorm(d, found); break;
    case RowProgramKind::LOSS_REDUCTION: conditionsOfLoss(d, found); break;
    case RowProgramKind::MATMUL:
    case RowProgramKind::ROW_GRAPH: conditionsOfMatmul(d, found); break;
    case RowProgramKind::ATTENTION: conditionsOfAttention(d, found); break;
    case RowProgramKind::ATTENTION_BP: conditionsOfAttentionBp(d, found); break;
    case RowProgramKind::CONVOLUTION: conditionsOfConvolution(d, found); break;
    case RowProgramKind::WINDOW: conditionsOfWindow(d, found); break;
    case RowProgramKind::CAST: conditionsOfCast(d, found); break;
    case RowProgramKind::FILL:
    case RowProgramKind::SCALAR_FILL: conditionsOfFill(d, found); break;
    case RowProgramKind::LAYOUT:
    case RowProgramKind::EYE:
    case RowProgramKind::SHAPE_METADATA:
    case RowProgramKind::DTYPE_LIMIT:
    case RowProgramKind::LINSPACE:
    case RowProgramKind::ARITHMETIC_SEQUENCE: conditionsOfPosition(d, found); break;
    case RowProgramKind::REDUCE: conditionsOfReduce(d, found); break;
    case RowProgramKind::SCATTER_INDEX: conditionsOfScatterIndex(d, found); break;
    case RowProgramKind::SCATTER_UPDATE: conditionsOfScatterUpdate(d, found); break;
    case RowProgramKind::ORDER: conditionsOfOrder(d, found); break;
    case RowProgramKind::TOKEN_FILTER:
    case RowProgramKind::TOKEN_SAMPLER: conditionsOfToken(d, found); break;
    case RowProgramKind::SCAN: conditionsOfScan(d, found); break;
    case RowProgramKind::RECURRENT_SCAN: conditionsOfRecurrentScan(d, found); break;
    case RowProgramKind::EINSUM: conditionsOfEinsum(d, found); break;
    case RowProgramKind::TRIANGULAR_SOLVE: conditionsOfTriangularSolve(d, found); break;
    case RowProgramKind::LINALG: conditionsOfLinalg(d, found); break;
    case RowProgramKind::CTC: conditionsOfCtc(d, found); break;
    case RowProgramKind::DENSE_RECURRENCE: conditionsOfDenseRecurrence(d, found); break;
    case RowProgramKind::ROTATION: conditionsOfRotation(d, found); break;
    case RowProgramKind::POSITION_BIAS: conditionsOfPositionBias(d, found); break;
    case RowProgramKind::ONE_HOT: conditionsOfOneHot(d, found); break;
    case RowProgramKind::SEQUENCE_MASK: conditionsOfSequenceMask(d, found); break;
    case RowProgramKind::BROADCAST_SHAPE: conditionsOfBroadcastShape(d, found); break;
    case RowProgramKind::REDUCTION_SHAPE: conditionsOfReductionShape(d, found); break;
    case RowProgramKind::KV_CACHE_UPDATE: conditionsOfKvCacheUpdate(d, found); break;
    case RowProgramKind::KV_SCATTER: conditionsOfKvScatter(d, found); break;
    case RowProgramKind::KV_SCATTER_DYNAMIC: conditionsOfKvScatterDynamic(d, found); break;
    case RowProgramKind::PAGED_KV_APPEND: conditionsOfPagedKvAppend(d, found); break;
    case RowProgramKind::VISION_EMBEDDING_MERGE: conditionsOfVisionEmbeddingMerge(d, found); break;
    case RowProgramKind::TAD_SLOT_MOVE: conditionsOfTadSlotMove(d, found); break;
    case RowProgramKind::INDEPENDENT_COPY: conditionsOfIndependentCopy(d, found); break;
    case RowProgramKind::COMPACTION: conditionsOfCompaction(d, found); break;
    case RowProgramKind::OPTIMIZER_UPDATER: conditionsOfUpdater(d, found); break;
    case RowProgramKind::RANDOM_GENERATION: conditionsOfRandomGeneration(d, found); break;
    case RowProgramKind::SPATIAL_TRANSFORM: conditionsOfSpatialTransform(d, found); break;
    default: break;  // a kind with no condition to decide (undeclared, or declared with no conditional token)
  }
}

// The conditions admitSlot decides before it plans a stage, which hold for a dispatch admitted as a slot of
// its own and NOT for a part (a part never passes through admitSlot). RowDispatchTemplates.h:1824-1831: on the
// translated route a block-quantized input is covered only by a MATMUL whose lane EMITs CONTRACT over that
// storage (a staged ROW_GRAPH answers the same test); for every other kind `!stagesAsMatmul(d.kind)` is true before any lane table is
// read, so the dispatch is declined on every lane, before dispatchStages and before any token.
void slotConditionsOf(const RowDispatch& d, std::set<ProgramCondition>& found) {
  // admitDispatch (RowDispatchTemplates.h) declines a dispatch whose slot traits carry OP_TRAIT_DYNAMIC_OUTPUT_SIZE on a
  // lane without dataDependentExtents before admitSlot and so before the kind is consulted: every kind, MATMUL included.
  if ((d.slot.opTraits & ops::OP_TRAIT_DYNAMIC_OUTPUT_SIZE) != 0) found.insert(ProgramCondition::SLOT_DYNAMIC_OUTPUT_SIZE);
  if (stagesAsMatmul(d.kind)) return;
  for (const SlotOperand& input : d.slot.inputs)
    if (input.quantFormat != QuantFormat::NONE) {
      found.insert(ProgramCondition::DISPATCH_DECLINED);
      return;
    }
}

// programAnswer for a dispatch admitted as a slot of its own (`part` false: slot and stage conditions) or as
// a part of a staged dispatch (`part` true: stage conditions only).
ProgramAnswer answerOf(const RowDispatch& d, ProgramLanePresentation presentation,
                       const std::vector<ProgramCondition>& laneConditions,
                       const ProgramLaneConditionProvider& provider, bool part) {
  const ProgramPrimitiveEntry& entry = programPrimitives(d.kind, presentation);

  // LANE conditions are the caller's statement about its lane; a ROW / DTYPE / SHAPE condition passed
  // here would let a caller override what the dispatch decides.
  std::set<ProgramCondition> lane;
  for (ProgramCondition condition : laneConditions) {
    if (programConditionSource(condition) != ProgramConditionSource::LANE)
      THROW_EXCEPTION("programTokens: a lane condition list names a condition that is decided from the dispatch");
    lane.insert(condition);
  }
  // The per-call lane conditions of THIS dispatch, held to the same rule.
  if (provider)
    for (ProgramCondition condition : provider(d)) {
      if (programConditionSource(condition) != ProgramConditionSource::LANE)
        THROW_EXCEPTION("programTokens: a lane condition provider names a condition that is decided from the dispatch");
      lane.insert(condition);
    }

  std::set<ProgramCondition> holds;
  if (!part) slotConditionsOf(d, holds);
  stageConditionsOf(d, holds);
  // A DECLINE known from the dispatch, whatever its kind and whether or not its entry is declared: its own
  // contract, plan or program carries a reason, so the translated route declines it on every lane before any
  // token: a reader takes the row as NOT covered by translation, never as maybe covered. Decided first: it
  // is the same answer on every lane.
  if (holds.count(ProgramCondition::DISPATCH_DECLINED) != 0) return {ProgramAnswerState::DISPATCH_DECLINED, {}};
  holds.insert(lane.begin(), lane.end());

  // The `when` blocks that match this dispatch on this lane.
  std::vector<const ProgramWhen*> matching;
  for (const ProgramWhen& when : entry.when)
    if (std::all_of(when.allOf.begin(), when.allOf.end(),
                    [&holds](ProgramCondition condition) { return holds.count(condition) != 0; }))
      matching.push_back(&when);

  // What the lane must be for the dispatch to run on this presentation, whatever the entry declares: the
  // entry's statement about every dispatch of the kind, and each matching block's about this one.
  const auto unlifted = [&lane](bool declines, const std::vector<ProgramCondition>& liftedByLane) {
    return declines && std::none_of(liftedByLane.begin(), liftedByLane.end(),
                                    [&lane](ProgramCondition condition) { return lane.count(condition) != 0; });
  };
  const auto lacks = [&lane](const std::vector<ProgramCondition>& requiresLane) {
    return std::any_of(requiresLane.begin(), requiresLane.end(),
                       [&lane](ProgramCondition condition) { return lane.count(condition) == 0; });
  };
  // A staged dispatch runs exactly its parts and combines (RDS:299-495): the parts are admitted as
  // dispatches of their own (RDT:1552-1585), so each is answered by its own (kind, presentation) entry with
  // its own conditions and its own per-call lane conditions, over d.matmulParts in order -- the list the
  // staged stage list is built from. Every part is answered, and before the dispatch's own lane statements
  // are decided, so the answer below is the first declined state over the dispatch AND all of its parts. A
  // part that THROWS (its conditions, its provider answer, its entry lookup) is not caught here: it
  // propagates to the caller unchanged, so a defect is reported as a defect (the probe's programTokens-threw)
  // and is never relabelled UNDECLARED.
  std::vector<ProgramAnswer> partAnswers;
  if (holds.count(ProgramCondition::MATMUL_STAGED) != 0)
    for (const RowDispatch& stagedPart : d.matmulParts)
      partAnswers.push_back(answerOf(stagedPart, presentation, laneConditions, provider, true));

  // Fail closed, never a partial union: a declined part (it holds DISPATCH_DECLINED, or its entry declines on
  // this presentation or for this lane) declines the whole dispatch (admission returns the part's reason),
  // whatever the other parts are. The answer is the first declined state in ProgramAnswerState order, so a
  // part no lane runs answers DECLINED:DISPATCH whatever this lane lacks for the dispatch or another part.
  bool declined = false;
  ProgramAnswerState declinedState = ProgramAnswerState::LANE_PREREQUISITE_DECLINES;
  const auto decline = [&declined, &declinedState](ProgramAnswerState state) {
    declined = true;
    declinedState = std::min(declinedState, state);
  };
  for (const ProgramAnswer& partAnswer : partAnswers)
    if (programAnswerDeclined(partAnswer.state)) decline(partAnswer.state);
  if (unlifted(entry.declinesByPresentation, entry.liftedByLane)) decline(ProgramAnswerState::PRESENTATION_DECLINES);
  for (const ProgramWhen* when : matching)
    if (unlifted(when->declinesByPresentation, when->liftedByLane)) decline(ProgramAnswerState::PRESENTATION_DECLINES);
  if (lacks(entry.requiresLane)) decline(ProgramAnswerState::LANE_PREREQUISITE_DECLINES);
  for (const ProgramWhen* when : matching)
    if (lacks(when->requiresLane)) decline(ProgramAnswerState::LANE_PREREQUISITE_DECLINES);
  // The slot rules: admitDispatch declines a dispatch admitted as a slot of its own before it consults the kind, so a
  // rule that holds declines it on a lane lacking its prerequisite whether or not the kind's entry is declared (the
  // check below on `declared` comes after this one). A part never passes through admitDispatch.
  if (!part)
    for (const ProgramWhen& rule : programSlotRules())
      if (std::all_of(rule.allOf.begin(), rule.allOf.end(),
                      [&holds](ProgramCondition condition) { return holds.count(condition) != 0; }) &&
          lacks(rule.requiresLane))
        decline(ProgramAnswerState::LANE_PREREQUISITE_DECLINES);
  if (declined) return {declinedState, {}};

  // No statement: the entry is not declared yet, or this lane takes a route the entry does not transcribe.
  const bool otherRoute = std::any_of(entry.undeclaredForLane.begin(), entry.undeclaredForLane.end(),
                                      [&lane](ProgramCondition condition) { return lane.count(condition) != 0; });
  if (!entry.declared || otherRoute)
    return {part ? ProgramAnswerState::STAGED_PART_UNDECLARED : ProgramAnswerState::KIND_UNDECLARED, {}};

  std::set<TensorOp> tokens(entry.tensors.begin(), entry.tensors.end());
  for (const ProgramWhen* when : matching) tokens.insert(when->tensors.begin(), when->tensors.end());
  // One part whose (kind, presentation) is undeclared leaves the whole answer undeclared.
  for (const ProgramAnswer& partAnswer : partAnswers) {
    if (partAnswer.state != ProgramAnswerState::DECLARED) return {ProgramAnswerState::STAGED_PART_UNDECLARED, {}};
    tokens.insert(partAnswer.tokens.begin(), partAnswer.tokens.end());
  }
  return {ProgramAnswerState::DECLARED, std::vector<TensorOp>(tokens.begin(), tokens.end())};
}

// programLaneConditionsNamed, into `found`. False when DISPATCH_DECLINED holds for `d` or for a part of it:
// the answer is then the same on every lane and the caller names no condition.
bool laneConditionsNamedInto(const RowDispatch& d, ProgramLanePresentation presentation, bool part,
                             std::set<ProgramCondition>& found) {
  const ProgramPrimitiveEntry& entry = programPrimitives(d.kind, presentation);
  std::set<ProgramCondition> holds;
  if (!part) slotConditionsOf(d, holds);
  stageConditionsOf(d, holds);
  if (holds.count(ProgramCondition::DISPATCH_DECLINED) != 0) return false;

  found.insert(entry.liftedByLane.begin(), entry.liftedByLane.end());
  found.insert(entry.requiresLane.begin(), entry.requiresLane.end());
  found.insert(entry.undeclaredForLane.begin(), entry.undeclaredForLane.end());
  // A slot rule that holds for `d` names its prerequisite, whatever the kind (answerOf applies it only to a slot).
  if (!part)
    for (const ProgramWhen& rule : programSlotRules())
      if (std::all_of(rule.allOf.begin(), rule.allOf.end(),
                      [&holds](ProgramCondition condition) { return holds.count(condition) != 0; }))
        found.insert(rule.requiresLane.begin(), rule.requiresLane.end());
  // A block whose ROW / DTYPE / SHAPE conditions do not all hold never matches `d`, whatever the lane.
  for (const ProgramWhen& when : entry.when) {
    const bool reachable = std::all_of(when.allOf.begin(), when.allOf.end(), [&holds](ProgramCondition condition) {
      return programConditionSource(condition) == ProgramConditionSource::LANE || holds.count(condition) != 0;
    });
    if (!reachable) continue;
    for (ProgramCondition condition : when.allOf)
      if (programConditionSource(condition) == ProgramConditionSource::LANE) found.insert(condition);
    found.insert(when.liftedByLane.begin(), when.liftedByLane.end());
    found.insert(when.requiresLane.begin(), when.requiresLane.end());
  }
  if (holds.count(ProgramCondition::MATMUL_STAGED) != 0)
    for (const RowDispatch& stagedPart : d.matmulParts)
      if (!laneConditionsNamedInto(stagedPart, presentation, true, found)) return false;
  return true;
}

}  // namespace

const char* programAnswerStateName(ProgramAnswerState state) {
  switch (state) {
    case ProgramAnswerState::DECLARED: return "DECLARED";
    case ProgramAnswerState::KIND_UNDECLARED: return "UNDECLARED:KIND";
    case ProgramAnswerState::STAGED_PART_UNDECLARED: return "UNDECLARED:STAGED_PART";
    case ProgramAnswerState::DISPATCH_DECLINED: return "DECLINED:DISPATCH";
    case ProgramAnswerState::PRESENTATION_DECLINES: return "DECLINED:PRESENTATION";
    case ProgramAnswerState::LANE_PREREQUISITE_DECLINES: return "DECLINED:LANE_PREREQUISITE";
  }
  return "UNKNOWN_ANSWER_STATE";
}

bool programAnswerDeclined(ProgramAnswerState state) {
  return state == ProgramAnswerState::DISPATCH_DECLINED || state == ProgramAnswerState::PRESENTATION_DECLINES ||
         state == ProgramAnswerState::LANE_PREREQUISITE_DECLINES;
}

ProgramAnswer programAnswer(const RowDispatch& d, ProgramLanePresentation presentation,
                            const std::vector<ProgramCondition>& laneConditions,
                            const ProgramLaneConditionProvider& provider) {
  return answerOf(d, presentation, laneConditions, provider, false);
}

std::vector<ProgramCondition> programLaneConditionsOfFacts(ProgramLaneFacts facts) {
  const auto holds = [facts](ProgramLaneFact fact) { return (facts & programLaneFactBit(fact)) != 0; };
  std::vector<ProgramCondition> conditions;
  if (holds(ProgramLaneFact::REDUCE_EXPANDED)) conditions.push_back(ProgramCondition::REDUCE_EXPANDED);
  if (holds(ProgramLaneFact::NATIVE_SCAN_REGION)) conditions.push_back(ProgramCondition::LANE_NATIVE_SCAN_REGION);
  if (holds(ProgramLaneFact::INDEX_BRIDGE)) conditions.push_back(ProgramCondition::LANE_INDEX_BRIDGE);
  if (holds(ProgramLaneFact::INPUT_WRITE)) conditions.push_back(ProgramCondition::LANE_INPUT_WRITE);
  if (holds(ProgramLaneFact::OUTPUT_READ)) conditions.push_back(ProgramCondition::LANE_OUTPUT_READ);
  if (holds(ProgramLaneFact::TENSORIZED_CARRIED_REGION))
    conditions.push_back(ProgramCondition::LANE_TENSORIZED_CARRIED_REGION);
  conditions.push_back(holds(ProgramLaneFact::FOLD_ORDER_HOST_CHUNKS) ? ProgramCondition::LANE_FOLD_ORDER_HOST_CHUNKS
                                                                      : ProgramCondition::LANE_FOLD_ORDER_DEVICE_BLOCK);
  if (holds(ProgramLaneFact::DATA_DEPENDENT_EXTENTS)) conditions.push_back(ProgramCondition::LANE_DATA_DEPENDENT_EXTENTS);
  if (holds(ProgramLaneFact::CHUNKED_FOLD)) conditions.push_back(ProgramCondition::LANE_CHUNKED_FOLD);
  if (holds(ProgramLaneFact::FLOAT_ONLY_INDEX_ARITHMETIC))
    conditions.push_back(ProgramCondition::LANE_FLOAT_ONLY_INDEX_ARITHMETIC);
  if (holds(ProgramLaneFact::GUARD_NORMALIZED_INT32_CONTROLS))
    conditions.push_back(ProgramCondition::LANE_GUARD_NORMALIZED_INT32_CONTROLS);
  if (holds(ProgramLaneFact::CONTRACT_EXPANDED_FOR_CALL)) conditions.push_back(ProgramCondition::CONTRACT_EXPANDED_FOR_CALL);
  if (holds(ProgramLaneFact::CONTRACT_STATEMENT_USED_FOR_CALL))
    conditions.push_back(ProgramCondition::CONTRACT_STATEMENT_USED_FOR_CALL);
  if (holds(ProgramLaneFact::FOLD_ORDER_CHUNKED_FOR_CALL))
    conditions.push_back(ProgramCondition::FOLD_ORDER_CHUNKED_FOR_CALL);
  if (holds(ProgramLaneFact::INDEX_REGION_INT32)) conditions.push_back(ProgramCondition::LANE_INDEX_REGION_INT32);
  if (holds(ProgramLaneFact::INDEX_REGION_INT64)) conditions.push_back(ProgramCondition::LANE_INDEX_REGION_INT64);
  if (holds(ProgramLaneFact::MATMUL_WHOLE_VIEW_ADDRESSED_FOR_CALL))
    conditions.push_back(ProgramCondition::MATMUL_WHOLE_VIEW_ADDRESSED_FOR_CALL);
  if (holds(ProgramLaneFact::WHOLE_SPACE_NORM_READY)) conditions.push_back(ProgramCondition::LANE_WHOLE_SPACE_NORM_READY);
  if (holds(ProgramLaneFact::FOLDS_ORDER_FREE_INDEX_WHOLE))
    conditions.push_back(ProgramCondition::LANE_FOLDS_ORDER_FREE_INDEX_WHOLE);
  if (holds(ProgramLaneFact::RUNTIME_LOOP_ROUNDS)) conditions.push_back(ProgramCondition::LANE_RUNTIME_LOOP_ROUNDS);
  if (holds(ProgramLaneFact::STAGE_LOOPS)) conditions.push_back(ProgramCondition::LANE_STAGE_LOOPS);
  if (holds(ProgramLaneFact::POSITIONS_ON_NARROW_CARRIER))
    conditions.push_back(ProgramCondition::LANE_POSITIONS_ON_NARROW_CARRIER);
  if (holds(ProgramLaneFact::SCRATCH_RETYPE)) conditions.push_back(ProgramCondition::LANE_SCRATCH_RETYPE);
  if (holds(ProgramLaneFact::WRITTEN_INPUTS_FIRST)) conditions.push_back(ProgramCondition::LANE_WRITTEN_INPUTS_FIRST);
  return conditions;
}

ProgramAdmission programAdmission(const RowDispatch& d, bool wholeSpace, ProgramLaneFacts facts) {
  return programAnswer(d, wholeSpace ? ProgramLanePresentation::WHOLE : ProgramLanePresentation::POSITION,
                       programLaneConditionsOfFacts(facts), ProgramLaneConditionProvider());
}

std::vector<ProgramCondition> programLaneConditionsNamed(const RowDispatch& d, ProgramLanePresentation presentation) {
  std::set<ProgramCondition> found;
  if (!laneConditionsNamedInto(d, presentation, false, found)) return {};
  return std::vector<ProgramCondition>(found.begin(), found.end());
}

std::vector<ProgramCondition> programConditionsOf(const RowDispatch& d) {
  std::set<ProgramCondition> found;
  slotConditionsOf(d, found);
  stageConditionsOf(d, found);
  return std::vector<ProgramCondition>(found.begin(), found.end());
}

std::vector<TensorOp> programTokens(const RowDispatch& d, ProgramLanePresentation presentation,
                                    const std::vector<ProgramCondition>& laneConditions,
                                    const ProgramLaneConditionProvider& provider, bool* declared) {
  ProgramAnswer answer = answerOf(d, presentation, laneConditions, provider, false);
  if (declared != nullptr) *declared = answer.state == ProgramAnswerState::DECLARED;
  return std::move(answer.tokens);
}

std::vector<TensorOp> programTokens(const RowDispatch& d, ProgramLanePresentation presentation,
                                    const std::vector<ProgramCondition>& laneConditions, bool* declared) {
  return programTokens(
      d, presentation, laneConditions,
      [](const RowDispatch&) { return std::vector<ProgramCondition>(); }, declared);
}

namespace {

// ── REDUCE (monoid, accumulator) pairs ───────────────────────────────────────────────────────────────────
// A lane is asked legality(TensorOp::REDUCE, monoid, accumulator) at exactly three places in the admission code
// (KernelTemplates.h): admitPasses, once for each pass's monoid and each of its extras' monoids, and
// admitPresentedFold, once for the monoid it folds. Every admission reaches them through the callers below:
//   admitReduce / admitStreamedReduce (admitReduceProgram), admitNorm / admitStreamedNormPasses /
//   admitStreamedNormParamOutput (admitNormProgram, admitPresentedFold, admitPasses), the loss family stage,
//   admitKernelExprMap / admitKernelExprMapFold, admitContractProgramGraphs, and the attention stage hooks.
// Everything else asks the token-only legality(TensorOp::REDUCE) (requireTokens), which carries no monoid.

// (monoid ordinal, accumulator ordinal): the order of the printed list, and unique.
using FoldSet = std::set<std::pair<int, int>>;

// The accumulator ordinal of a question that carries no accumulator. admitPasses and admitPresentedFold ask
// TensorLaneTable::foldLegality(monoid, accumulator, expanded): a call whose own REDUCE EXPANDs (REDUCE_EXPANDED) never
// reaches the lane's library REDUCE and asks legality(REDUCE, monoid) alone, so the accumulator-keyed clauses of the
// three-argument legality (TensorLaneTable::legality(op, monoid, accumulator)) are not asked:
//   - the association supply for a float SUM / PROD (reduceMonoidAssociationSensitive),
//   - the per-monoid accumulator coverage, the coupled MOMENTS monoid's included (monoidTypeRejection),
//   - the decline of a float MAX / MIN / ARGMAX / ARGMIN fold on a device whose float comparisons flush
//     (activeDeviceComparisonsFlush, asked only when REDUCE is EMITted),
// and the coupled passes' own decline (admitPasses: ONLINE_SOFTMAX, or MOMENTS without its extras, on an emitted
// REDUCE) holds only when REDUCE_EXPANDED is not held. Only an emitted call asks the pair.
constexpr int kFoldAccumulatorNotAsked = -1;

void addFold(FoldSet& out, ReduceMonoid monoid, DataType accumulator, bool expanded) {
  out.insert(std::make_pair(static_cast<int>(monoid), expanded ? kFoldAccumulatorNotAsked : static_cast<int>(accumulator)));
}

// ── The planner's stage objects (v9) ───────────────────────────────────────────────────────────────────────────
// Admission binds the lane with dispatchLaneTypes(d, stage) of a stage object the planner produced: dispatchStages(d,
// KernelLane::traits), which routes to the kind's own *StagesOf (kernelExprMapStagesOf, reduceStagesOf, normStagesOf,
// contractionStagesOf) or to familyStages. Every function below asks that same planner, with the traits the lane
// holds as far as the LANE conditions state them, and binds the stage objects it returns; none rebuilds a KernelStage
// from `part`. A plan the planner rejects declines the dispatch, so the caller asks nothing further.

// The LaneTableTraits admission's planner is called with for a lane holding `lane` on `presentation`: wholeSpace is the
// presentation; the fold order is HOST_CHUNKS exactly when LANE_FOLD_ORDER_HOST_CHUNKS is held (the one other
// registered value is DEVICE_BLOCK); outputReadBack, dataDependentExtents, floatOnlyIndexArithmetic and
// guardNormalizedInt32Controls are the facts the LANE conditions of the same names state, and indexRegionTypes the
// types LANE_INDEX_REGION_INT32 / LANE_INDEX_REGION_INT64 state (no planner reads it).
// wholeSpaceReshapeLegal is stated true, and it is not a lane fact of its own: its ONE writer is
// KernelLane::derivedTraits (KernelTemplates.h), `tensorTable.legality(TensorOp::RESHAPE).empty()`, which overwrites
// whatever a registration carried; no registered LaneTableTraits builder sets it (a search of libnd4j finds only that
// statement, the default `false`, and the planner's read in RowDispatchStages.cpp dispatchStages). It is therefore the
// lane's RESHAPE token, which the token half states (T::RESHAPE on MATMUL_STAGED_SCRATCH): a lane whose RESHAPE is not
// legal declines such a dispatch there, so no source is asked of it, and a lane whose RESHAPE is legal holds `true`
// (a declined token is not modelled here, the stance of every source function).
// Not stated, left at their defaults: the contraction tile bounds (contractTile, minContractTile,
// minContractTileBytes) and the remaining registration data, which only dispatchContractOrder reads.
LaneTableTraits plannerTraitsOf(ProgramLanePresentation presentation, const std::set<ProgramCondition>& lane) {
  LaneTableTraits traits;
  traits.wholeSpace = presentation == ProgramLanePresentation::WHOLE;
  traits.foldOrder = lane.count(ProgramCondition::LANE_FOLD_ORDER_HOST_CHUNKS) != 0 ? LaneFoldOrder::HOST_CHUNKS
                                                                                    : LaneFoldOrder::DEVICE_BLOCK;
  traits.outputReadBack = lane.count(ProgramCondition::LANE_OUTPUT_READ) != 0;
  traits.wholeSpaceReshapeLegal = true;
  traits.dataDependentExtents = lane.count(ProgramCondition::LANE_DATA_DEPENDENT_EXTENTS) != 0;
  traits.floatOnlyIndexArithmetic = lane.count(ProgramCondition::LANE_FLOAT_ONLY_INDEX_ARITHMETIC) != 0;
  traits.guardNormalizedInt32Controls = lane.count(ProgramCondition::LANE_GUARD_NORMALIZED_INT32_CONTROLS) != 0;
  // dispatchFoldOrder's REDUCE case reads it: the planner's order is the one admission dispatches.
  traits.foldsOrderFreeIndexWhole = lane.count(ProgramCondition::LANE_FOLDS_ORDER_FREE_INDEX_WHOLE) != 0;
  // dispatchStages reads it: a program that repeats a stage range (a RowGraph LOOP body; a family whose stages carry
  // KernelStages::loops) plans only on a lane whose executor runs the range for its trips. Stated per lane, so a
  // whole-space lane that runs loops (the reference interpreter) keeps them.
  traits.stageLoops = lane.count(ProgramCondition::LANE_STAGE_LOOPS) != 0;
  // dispatchStages reads it: a scratch edge through a storage view at another type (stagedScratchRetypeRejection).
  traits.retypesScratchStorage = lane.count(ProgramCondition::LANE_SCRATCH_RETYPE) != 0;
  // The whole-space token programs read it (token_stage::wholeSpaceIndexType); no planner does.
  traits.positionsOnNarrowCarrier = lane.count(ProgramCondition::LANE_POSITIONS_ON_NARROW_CARRIER) != 0;
  if (lane.count(ProgramCondition::LANE_INDEX_REGION_INT32) != 0) traits.indexRegionTypes.push_back(DataType::INT32);
  if (lane.count(ProgramCondition::LANE_INDEX_REGION_INT64) != 0) traits.indexRegionTypes.push_back(DataType::INT64);
  return traits;
}

// admitSlot's stage plan (dispatchStages) for `d` on `presentation` with the lane facts `lane`: false when the plan is
// rejected or empty.
bool plannedStagesOf(const RowDispatch& d, ProgramLanePresentation presentation, const std::set<ProgramCondition>& lane,
                     KernelStages& stages) {
  stages = dispatchStages(d, plannerTraitsOf(presentation, lane));
  return stages.ok() && !stages.stages.empty();
}

// The planned stage whose KernelStage::part is `part`, the first when the plan has several of that part (a GRID
// pass's publishing stages precede its merge stage; dispatchLaneTypes reads only the part), nullptr when the plan has
// none. The numbering is the planner's own: a REDUCE output k is part k, a MAP fold output k is part k and its
// positions stage -1, a NORM's main stage is -1 (unstaged: no gradient sums more than one term) or 0 and a summing
// gradient k is 1 + k, a staged
// MATMUL's part p is p and its combine c is parts + c.
const KernelStage* plannedStageOfPart(const KernelStages& stages, int part) {
  for (const KernelStage& stage : stages.stages)
    if (stage.part == part) return &stage;
  return nullptr;
}

// The stage a dispatch that has one stage runs: the planner's first (contractionStagesOf numbers a MATMUL's part 0, a
// whole-space plan numbers it -1, a family's single stage has its own numbering; dispatchLaneTypes of every one of
// them is the same).
const KernelStage& plannedFrontOf(const KernelStages& stages) { return stages.stages.front(); }

// ── The type binding of a source (ProgramExprSource::types) ───────────────────────────────────────────────────
// Admission binds the lane with bindLaneTypes(lane, LaneTypes) before every graph it asks, and the struct it binds is
// the one dispatchLaneTypes returns (RowDispatch.h) with the fields the site replaces. A source carries that struct and
// the reader binds it verbatim, so each helper below is the function admission itself calls (cited at the helper), or
// the exact statement the admission code makes inline (cited with its file and function). None of them is a default:
// a site binds dispatchLaneTypes(d, stage) of a planned stage (plannedStageOfPart / plannedFrontOf above) where
// admission binds that unchanged (RowDispatchTemplates.h bindLaneTypes(lane, dispatchLaneTypes(d, stage))).

// AccumulatorRegion::enter (RowDispatchTemplates.h accumulatorRegion): the stage's own types with compute rebound to
// `compute` -- storage, row and scalars kept -- and storageOnly cleared.
LaneTypes accumulatorRegionTypesOf(const LaneTypes& ambient, DataType compute) {
  LaneTypes types = ambient;
  types.compute = compute;
  types.storageOnly = false;
  return types;
}

// The INT64 index region of the attention families (AttentionStageHooks.h admitFamilyStage's `index`, and
// attention_bp_stage::admitStagedProgram's): the stage's types with the row nulled and compute and storage INT64; the
// scalars are the stage's own. The region is attention_family::attentionIndexRegionTypes, the one builder admission and
// emission both bind.
LaneTypes attentionIndexTypesOf(const LaneTypes& ambient) { return attention_family::attentionIndexRegionTypes(ambient); }

// The legality questions of admitPasses over `passes`:
//   - a pass whose accumulator differs from the ambient compute type (passAccumulatesApart) runs in an accumulator
//     region: with no region bound admitPasses returns before any legality question, with one the lane is rebound
//     to pass.accumulator and that is the accumulator asked;
//   - a position-carrier pass asks with INT64; every other pass with the lane's bound type;
//   - the pass's own monoid and every extra's monoid are asked, with that accumulator.
// `ambient`: the lane's bound compute type. `expanded`: the lane EXPANDs REDUCE (REDUCE_EXPANDED), so each pass asks its
// monoid alone (kFoldAccumulatorNotAsked). `regionBound`: the caller binds an accumulator region.
void addPassFolds(FoldSet& out, const std::vector<ReducePass>& passes, DataType ambient, bool expanded,
                  bool regionBound) {
  for (const ReducePass& pass : passes) {
    DataType accumulator = ambient;
    if (kernel_templates::passAccumulatesApart(pass, ambient)) {
      if (!regionBound) return;
      accumulator = pass.accumulator;
    }
    if (pass.needsReducePosition) accumulator = DataType::INT64;
    addFold(out, pass.monoid, accumulator, expanded);
    for (const ReduceExtra& extra : pass.extras) addFold(out, extra.monoid, accumulator, expanded);
  }
}

// The REDUCE steps of a staged attention workspace program (ATTENTION_BP, and the projected ATTENTION program):
// admitStagedProgram asks admitPasses over passOf(step), the lane bound to the step's own stage (stage s is step s
// of program.schedule). A CONTRACT step asks admitStreamedContract over a program with no pass, so it asks no monoid.
void addStepFolds(FoldSet& out, const RowDispatch& d, const AttentionBpStages& program, bool expanded) {
  for (size_t s = 0; s < program.steps.size() && s < program.schedule.stages.size(); ++s) {
    const AttentionBpStep& step = program.steps[s];
    if (step.math.primitive != TensorOp::REDUCE) continue;
    const std::vector<ReducePass> passes{attention_bp_stage::passOf(step)};
    addPassFolds(out, passes, dispatchLaneTypes(d, program.schedule.stages[s]).compute, expanded, false);
  }
}

// REDUCE. WHOLE: admitReduce -> admitReduceProgram -> admitPasses. POSITION: admitStreamedReduce: the lane must EXPAND
// REDUCE, then the same admitPasses. Neither passes an accumulator region, so a pass accumulating apart is declined
// before the question (none of the REDUCE programs builds one). A wired-empty-axes identity output asks nothing, and
// coequal streams of different shapes decline before any question (admitStage, RowDispatchTemplates.h).
// Not modelled: the chunk gate of admitStreamedReduce (a chunked non-index pass on a lane without LANE_CHUNKED_FOLD),
// which declines before the question whatever the pairs are: programAnswer states it (REDUCE_CAN_CHUNK).
bool foldsOfReduce(const RowDispatch& d, ProgramLanePresentation presentation, const std::set<ProgramCondition>& lane,
                   FoldSet& out) {
  const bool expanded = lane.count(ProgramCondition::REDUCE_EXPANDED) != 0;
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  for (size_t k = 0; k < d.reduceOutputs.size(); ++k) {
    const ReduceContract& contract = d.reduceOutputs[k];
    if (contract.identity) continue;
    if (!contract.supported()) return true;
    bool coequal = true;
    for (const std::vector<LongType>& shape : contract.inputShapes)
      if (shape != contract.inputShapes.front()) coequal = false;
    if (!coequal) return true;
    if (presentation == ProgramLanePresentation::POSITION && !expanded) return true;
    const ReduceProgram program = reduceProgramOf(contract);
    if (!program.ok() || program.passes.empty()) return true;
    const KernelStage* stage = plannedStageOfPart(planned, static_cast<int>(k));
    if (stage == nullptr) return true;
    addPassFolds(out, program.passes, dispatchLaneTypes(d, *stage).compute, expanded, false);
  }
  return true;
}

// NORM. WHOLE: admitNorm -> admitNormProgram -> admitPasses with the accumulator region the dispatcher binds, so a
// pass accumulating apart (layer_norm_bp's MOMENTS pass) asks with its own accumulator; each parameter gradient with
// a non-empty normParamSumAxes folds through admitPresentedFold(SUM), asked with the lane's bound type (the region
// has been left). POSITION: the lane must EXPAND REDUCE (admitStreamedNormPasses, admitStreamedNormParamOutput); the
// main stage asks the passes through admitNormProgram, each gradient stage asks them again and then
// admitPasses({termSumPass()}): SUM, whose accumulator is UNKNOWN, so the lane's bound type. The stage plan has one
// gradient stage per paramOutputTypes entry that sums more than one term (normStagesOf); the main stage writes the
// rest with no fold (normParamWrittenByRowStage).
// Not modelled: the chunk gates of admitStreamedNormPasses and admitStreamedNormParamOutput (NORM_MAIN_CAN_CHUNK,
// NORM_PARAM_CAN_CHUNK state them in programAnswer).
bool foldsOfNorm(const RowDispatch& d, ProgramLanePresentation presentation, const std::set<ProgramCondition>& lane,
                 FoldSet& out) {
  const NormContract& contract = d.norm;
  if (!contract.supported() || contract.row == nullptr) return true;
  const int numParams = static_cast<int>(contract.params.size());
  const NormProgram program = normProgramOf(*contract.row, numParams);
  if (!program.ok()) return true;
  for (const ReducePass& pass : program.passes)
    if (reduceMonoidIsIndex(pass.monoid)) return true;
  if (program.streams < 1 || program.streams > 1 + numParams) return true;
  const bool whole = presentation == ProgramLanePresentation::WHOLE;
  const bool expanded = lane.count(ProgramCondition::REDUCE_EXPANDED) != 0;
  if (!whole && !expanded) return true;
  // A windowed normalization is declined by every whole-space lane before any question (admitNorm), and a streamed
  // lane without the exact scalar index/value bridge declines it before any question (admitNormWindowStage): a
  // declared empty list in both.
  if (program.windowed && (whole || lane.count(ProgramCondition::LANE_INDEX_BRIDGE) == 0)) return true;
  // A row-statistics normalization is declined by every whole-space lane before any question (admitNorm). A streamed
  // lane asks the statistics' passes through admitNormProgram (the main stage below) and then, for the loss, the rows
  // fold's one-term SUM, which the staged branch below adds for its second stage (the gradient is the one unstaged row
  // kernel: no second stage, and its teacher gradient is stored as it is): the index bridge is asked after both, so a
  // lane without it still asked them.
  if ((program.hasRowFolds() || program.positionInput) && whole) return true;
  // The main stage: the one stage of a whole-space plan, else part 0 of a staged plan (a gradient that sums more
  // than one term) or the unstaged row kernel's part -1 (normStagesOf).
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  const KernelStage* mainStage = whole ? &plannedFrontOf(planned) : plannedStageOfPart(planned, planned.staged ? 0 : -1);
  if (mainStage == nullptr) return true;
  const DataType ambient = dispatchLaneTypes(d, *mainStage).compute;
  addPassFolds(out, program.passes, ambient, expanded, true);
  if (contract.paramOutputTypes.size() != program.paramOutputs.size()) return true;
  if (!whole) {
    // A gradient stage folds termSumPass; a gradient the row stage writes (normParamWrittenByRowStage) folds nothing.
    // A windowed normalization's two stages are its windows', not a gradient's: both ask the program's own passes
    // (admitNormWindowStage -> admitNormProgram), under the one accumulator type dispatchLaneTypes binds them in. A
    // row-statistics normalization's second stage is the rows fold, whose one-term SUM admitNormRowStatistics asks
    // (admitPasses({termSumPass()})) in the same accumulator type: the staged plan's second stage asks it.
    if (planned.staged && !program.windowed) addFold(out, ReduceMonoid::SUM, ambient, expanded);
    return true;
  }
  for (const NormParamOutput& output : program.paramOutputs) {
    if (output.like < 0 || output.like >= numParams) return true;
    if (!normParamSumAxes(contract, output.like).empty()) addFold(out, ReduceMonoid::SUM, ambient, expanded);
  }
  return true;
}

// LOSS_REDUCTION. Every stage of both presentations runs the same preamble of the loss family stage: admitPasses over
// the loss program's passes (when it has any), the lane bound to d.loss.accumulatorType (familyLaneTypes), no
// accumulator region. WHOLE adds one admitPasses({termSumPass()}) per output that sums down to the weights shape. A
// POSITION lane folds that output through admitLossBroadcastSegmentFold, which asks no monoid legality.
bool foldsOfLoss(const RowDispatch& d, ProgramLanePresentation presentation, const std::set<ProgramCondition>& lane,
                 FoldSet& out) {
  if (!d.loss.supported() || !d.lossProgram.ok()) return true;
  // familyStages (LossStageHooks.h): every stage of the plan binds the one accumulator type (familyLaneTypes), so the
  // planner's first stage states it.
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  const DataType ambient = dispatchLaneTypes(d, plannedFrontOf(planned)).compute;
  const bool expanded = lane.count(ProgramCondition::REDUCE_EXPANDED) != 0;
  if (!d.lossProgram.passes.empty()) addPassFolds(out, d.lossProgram.passes, ambient, expanded, false);
  if (presentation == ProgramLanePresentation::WHOLE)
    for (const auto& output : d.lossProgram.outputs)
      if (output.sumsToWeightsShape) addFold(out, ReduceMonoid::SUM, ambient, expanded);
  return true;
}

// MAP. An admitted body MAP (an index read asks nothing) folds each output summed over at least one axis
// (kernelExprMapFolds). WHOLE: admitKernelExprMap asks admitPresentedFold(SUM) with the lane's bound type; a lane that
// does not EXPAND REDUCE returns after that question, an expanding lane asks the same pair again through admitPasses:
// the pair set is the same. POSITION: admitKernelExprMapFold: the lane must EXPAND REDUCE, then
// admitPasses({termSumPass()}).
// Not modelled: the chunk gate of admitKernelExprMapFold (MAP_FOLD_CAN_CHUNK states it in programAnswer).
bool foldsOfMap(const RowDispatch& d, ProgramLanePresentation presentation, const std::set<ProgramCondition>& lane,
                FoldSet& out) {
  const KernelExprMapPlan& plan = d.map;
  if (!plan.admitted() || plan.indexRead.present) return true;
  const bool whole = presentation == ProgramLanePresentation::WHOLE;
  const bool expanded = lane.count(ProgramCondition::REDUCE_EXPANDED) != 0;
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  for (size_t k = 0; k < plan.outputs.size(); ++k) {
    if (!kernelExprMapFolds(plan.outputs[k])) continue;
    if (!whole && !expanded) return true;
    // WHOLE: the one stage of the whole-space plan. POSITION: fold stage k (kernelExprMapStagesOf / appendFoldStages).
    const KernelStage* stage = whole ? &plannedFrontOf(planned) : plannedStageOfPart(planned, static_cast<int>(k));
    if (stage == nullptr) return true;
    addFold(out, ReduceMonoid::SUM, dispatchLaneTypes(d, *stage).compute, expanded);
  }
  return true;
}

// MATMUL, a dispatch that runs its own contraction (a staged dispatch is unfolded by foldsOfKind). Only the program's
// passes ask a monoid, through admitContractProgramGraphs -> admitPasses (no order, no accumulator region). WHOLE:
// admitContract reaches it unless the dispatcher hands the call to the lane's native GEMM first
// (wholeContractExpansionReason, asked per right operand), which is CONTRACT_EXPANDED_FOR_CALL. POSITION:
// admitStreamedContract asks the passes before its own REDUCE-mode check. The expanded contraction's own SUM fold asks
// no monoid at admission (requireTokens {REDUCE, HALVES} is token-only).
bool foldsOfMatmul(const RowDispatch& d, ProgramLanePresentation presentation, const std::set<ProgramCondition>& lane,
                   FoldSet& out) {
  if (!d.matmulAddressing.supported()) return true;
  if (d.matmulProgram.passes.empty()) return true;
  if (presentation == ProgramLanePresentation::WHOLE && lane.count(ProgramCondition::CONTRACT_EXPANDED_FOR_CALL) != 0)
    return true;
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  addPassFolds(out, d.matmulProgram.passes, dispatchLaneTypes(d, plannedFrontOf(planned)).compute,
               lane.count(ProgramCondition::REDUCE_EXPANDED) != 0, false);
  return true;
}

// ATTENTION WHOLE (attention_whole::admit, AttentionWholeTemplates.h): admitPasses over the two mass passes (MAX, SUM) of
// attentionDeviceMassPasses along the key axis, after admitGeometry, in the stage's own types and with no accumulator
// region. A row the composition declines (planOf), or whose CONTRACT the lane expands (the contraction check precedes
// every fold), asks no fold.
bool foldsOfAttentionWhole(const RowDispatch& d, ProgramLanePresentation presentation,
                           const std::set<ProgramCondition>& lane, FoldSet& out) {
  const attention_whole::Plan plan = attention_whole::planOf(d);
  if (!plan.ok()) return true;
  if (lane.count(ProgramCondition::CONTRACT_EXPANDED_FOR_CALL) != 0) return true;
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  // attention_whole::Graphs::passes: the fused rows' attentionDeviceMassPasses, a staged row's softmax-op folds.
  addPassFolds(out, attention_whole::graphsOf(d, plan).passes, dispatchLaneTypes(d, plannedFrontOf(planned)).compute,
               lane.count(ProgramCondition::REDUCE_EXPANDED) != 0, false);
  return true;
}

// ATTENTION. A whole-space lane composes the row (foldsOfAttentionWhole); a lane with no index bridge declines a
// per-position row before any question (admitFamilyStage). On a POSITION lane:
//  - projected: the staged workspace program of dispatchAttentionFwdStages; its steps are the same on every lane (the
//    traits only resize a stage's lanes); REDUCE steps ask admitPasses (admitStagedProgram).
//  - fused row, HOST_CHUNKS lane: LOOP / FILL / WIDEN / NARROW / BROADCAST tokens and expression graphs only: no monoid.
//  - fused row, DEVICE_BLOCK lane: the lane must EXPAND REDUCE and the device fold order must be one power-of-two
//    block; then admitPasses over the two mass passes (MAX, SUM) when the P@V walk is sequential, else over the one
//    ONLINE_SOFTMAX pass with its SUM mass extra and per-feature extras, the lane bound to the dispatch's own types. A
//    split past / current KV buffer folds the same passes: only each key position's K / V address differs.
// A lane stating neither fold order cannot be answered for a fused row: declared == false.
bool foldsOfAttention(const RowDispatch& d, ProgramLanePresentation presentation,
                      const std::set<ProgramCondition>& lane, FoldSet& out) {
  const AttentionContract& c = d.attention;
  if (!c.supported()) return true;
  if (presentation == ProgramLanePresentation::WHOLE) return foldsOfAttentionWhole(d, presentation, lane, out);
  if (lane.count(ProgramCondition::LANE_INDEX_BRIDGE) == 0) return true;
  const bool expanded = lane.count(ProgramCondition::REDUCE_EXPANDED) != 0;
  if (attentionForwardRunsStagedProgram(c)) {
    const AttentionBpStages program = dispatchAttentionFwdStages(d, plannerTraitsOf(presentation, lane));
    if (program.ok()) addStepFolds(out, d, program, expanded);
    return true;
  }
  if (lane.count(ProgramCondition::LANE_FOLD_ORDER_HOST_CHUNKS) != 0) return true;
  if (lane.count(ProgramCondition::LANE_FOLD_ORDER_DEVICE_BLOCK) == 0) return false;
  if (!expanded) return true;
  const attention_family::AttentionHostRowOperands operands = attention_family::attentionHostRowOperands(d);
  if (!operands.ok()) return true;
  const DataType computeType = operands.type;
  const ReduceOrder order = attention_family::attentionDeviceFoldOrderFor(d, computeType);
  if (!kernel_templates::powerOfTwo(order.lanes) || !kernel_templates::powerOfTwo(order.group)) return true;
  if (order.chunks > 1 || order.blocks > 1) return true;
  // The fused row's one stage binds the dispatch's own types (familyStages of the attention family).
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  const DataType ambient = dispatchLaneTypes(d, plannedFrontOf(planned)).compute;
  if (attention_family::attentionDevicePvSequential(d, computeType)) {
    addPassFolds(out, attention_family::attentionDeviceMassPasses(), ambient, expanded, false);
    return true;
  }
  const LongType tileWidth =
      std::max<LongType>(1, attention_family::attentionDeviceFeatureTileWidth(d, order, computeType));
  const LongType tileFeatures = std::min<LongType>(tileWidth, c.valueDim);
  const std::vector<ReducePass> passes{
      attention_family::attentionDevicePass(tileFeatures, attentionNormalizeBeforePv(computeType))};
  addPassFolds(out, passes, ambient, expanded, false);
  return true;
}

// ATTENTION_BP. admitStagedProgram declines a whole-space lane and a lane with no index bridge before any question;
// then each REDUCE step of dispatchAttentionBpStages asks admitPasses. The program is the same on every lane (the
// traits only resize stage lanes).
bool foldsOfAttentionBp(const RowDispatch& d, ProgramLanePresentation presentation,
                        const std::set<ProgramCondition>& lane, FoldSet& out) {
  if (presentation == ProgramLanePresentation::WHOLE) return true;
  if (lane.count(ProgramCondition::LANE_INDEX_BRIDGE) == 0) return true;
  const AttentionBpStages program = dispatchAttentionBpStages(d, plannerTraitsOf(presentation, lane));
  if (program.ok()) addStepFolds(out, d, program, lane.count(ProgramCondition::REDUCE_EXPANDED) != 0);
  return true;
}

// One helper per kind that reaches admitPasses or admitPresentedFold. Every other kind asks its lane no monoid
// legality on any route (it reaches neither function), so it answers an empty list, declared. A staged MATMUL runs
// exactly its parts, each admitted as a dispatch of its own on the same presentation, so its answer is the union over
// the parts, and undeclared as soon as one part is. The `lane` set is applied to every part alike (programTokens'
// constant-provider form).
bool foldsOfKind(const RowDispatch& d, ProgramLanePresentation presentation, const std::set<ProgramCondition>& lane,
                 FoldSet& out) {
  switch (d.kind) {
    case RowProgramKind::MAP: return foldsOfMap(d, presentation, lane, out);
    case RowProgramKind::REDUCE: return foldsOfReduce(d, presentation, lane, out);
    case RowProgramKind::NORM: return foldsOfNorm(d, presentation, lane, out);
    case RowProgramKind::LOSS_REDUCTION: return foldsOfLoss(d, presentation, lane, out);
    case RowProgramKind::MATMUL:
    case RowProgramKind::ROW_GRAPH:
      if (d.matmulParts.empty()) return foldsOfMatmul(d, presentation, lane, out);
      for (const RowDispatch& part : d.matmulParts)
        if (!foldsOfKind(part, presentation, lane, out)) return false;
      return true;
    case RowProgramKind::ATTENTION: return foldsOfAttention(d, presentation, lane, out);
    case RowProgramKind::ATTENTION_BP: return foldsOfAttentionBp(d, presentation, lane, out);
    default: return true;
  }
}

// The lane facts foldsOfKind reads, the closed candidate list of programFoldLaneConditionsNamed.
const ProgramCondition kFoldLaneCandidates[] = {
    ProgramCondition::REDUCE_EXPANDED, ProgramCondition::CONTRACT_EXPANDED_FOR_CALL,
    ProgramCondition::LANE_INDEX_BRIDGE, ProgramCondition::LANE_FOLD_ORDER_HOST_CHUNKS,
    ProgramCondition::LANE_FOLD_ORDER_DEVICE_BLOCK};
constexpr int kFoldLaneCandidateCount = 5;

}  // namespace

std::vector<ProgramFold> programFolds(const RowDispatch& d, ProgramLanePresentation presentation,
                                      const std::set<ProgramCondition>& lane, bool* declared) {
  // LANE conditions are the caller's statement about its lane; a ROW / DTYPE / SHAPE condition passed here would let
  // a caller override what the dispatch decides (the same rule as programTokens).
  for (ProgramCondition condition : lane)
    if (programConditionSource(condition) != ProgramConditionSource::LANE)
      THROW_EXCEPTION("programFolds: a lane condition list names a condition that is decided from the dispatch");
  FoldSet folds;
  const bool known = foldsOfKind(d, presentation, lane, folds);
  if (declared != nullptr) *declared = known;
  std::vector<ProgramFold> result;
  if (!known) return result;
  for (const std::pair<int, int>& fold : folds) {
    const bool asked = fold.second != kFoldAccumulatorNotAsked;
    result.push_back(ProgramFold{static_cast<ReduceMonoid>(fold.first),
                                 asked ? static_cast<DataType>(fold.second) : DataType::UNKNOWN, asked});
  }
  return result;
}

std::vector<ProgramCondition> programFoldLaneConditionsNamed(const RowDispatch& d, ProgramLanePresentation presentation) {
  // A dispatch declined whatever the lane (its own contract, plan or program, or a part's, carries a reason) states no
  // fold: the answer is the same on every lane.
  if (programAnswer(d, presentation, {}, ProgramLaneConditionProvider()).state == ProgramAnswerState::DISPATCH_DECLINED)
    return {};
  // A candidate is named when some statement about the other candidates makes its holding change the answer: the pair
  // list or whether the kind's folds are declared at all. Decided by running programFolds itself, so the universe
  // cannot drift from the function it describes.
  const auto folds = [&](int mask, bool* declared) {
    std::set<ProgramCondition> lane;
    for (int i = 0; i < kFoldLaneCandidateCount; ++i)
      if (((mask >> i) & 1) != 0) lane.insert(kFoldLaneCandidates[i]);
    return programFolds(d, presentation, lane, declared);
  };
  const int subsets = 1 << kFoldLaneCandidateCount;
  // Each subset's folds are computed once, at first use (programFolds is a function of the dispatch, presentation and
  // lane set): the search asks the same pairs in the same order, without re-deriving a subset once per candidate.
  std::vector<std::vector<ProgramFold>> foldsOf(static_cast<size_t>(subsets));
  std::vector<int> declaredOf(static_cast<size_t>(subsets), -1);
  const auto subsetFolds = [&](int mask, bool* declared) -> const std::vector<ProgramFold>& {
    const size_t at = static_cast<size_t>(mask);
    if (declaredOf[at] < 0) {
      bool known = false;
      foldsOf[at] = folds(mask, &known);
      declaredOf[at] = known ? 1 : 0;
    }
    *declared = declaredOf[at] != 0;
    return foldsOf[at];
  };
  std::vector<ProgramCondition> named;
  for (int i = 0; i < kFoldLaneCandidateCount; ++i) {
    bool changes = false;
    for (int mask = 0; mask < subsets && !changes; ++mask) {
      if (((mask >> i) & 1) != 0) continue;
      bool declaredWithout = false;
      bool declaredWith = false;
      const std::vector<ProgramFold>& without = subsetFolds(mask, &declaredWithout);
      const std::vector<ProgramFold>& with = subsetFolds(mask | (1 << i), &declaredWith);
      if (declaredWithout != declaredWith || without.size() != with.size()) {
        changes = true;
        continue;
      }
      for (size_t k = 0; k < without.size(); ++k)
        if (without[k].monoid != with[k].monoid || without[k].accumulator != with[k].accumulator ||
            without[k].accumulatorAsked != with[k].accumulatorAsked)
          changes = true;
    }
    if (changes) named.push_back(kFoldLaneCandidates[i]);
  }
  std::sort(named.begin(), named.end());
  return named;
}

// ── The expression half: the graphs admission asks the lane's expression table ─────────────────────────────
// Every function below transcribes the admission function it names; the condition under which each source is asked is
// stated at the source. A source is a graph that reaches ExprLaneTable::legality (through kernel_templates::admitGraph,
// checkExprLane or admitOffset): a graph the templates emit and never ask is NOT a source. Since kernel_templates::admitBelow
// walks belowLessGraph (the graph Emitter::below's EXPAND branch maps over its IOTA) at lane.boundCompute() when the lane's
// BELOW token is EXPAND, that graph is asked on such a lane: it is a source exactly when BELOW_EXPANDED is held, at the
// sites admitGeometry's lane overload reaches admitBelow (addGeometryBelowSources, addPresentedFoldBelowSource). The IOTA
// coverage admitBelow checks beside it (coversType(IOTA, boundCompute)) is a coverage question of the lane's table, not a
// graph, so it is no source. The harness's own tables EMIT BELOW on every path (seal() ties an EXPANDed BELOW to a REJECTed
// CHUNK), so these sources are stated and never observed by the derive harness.
// The position carrier's start and identity literals (positionCarrierGraph) are asked by admitPasses and ARE sources.
// The graphs come from the same builders the templates call, never from a restatement of them, except where the template
// builds the graph inline (the presented fold's pass, below).

namespace {

// `types` is the LaneTypes admission binds before it asks this graph (see the helpers above the expression half); every
// caller states it, there is no overload that takes a bare compute type.
void addExprSource(std::vector<ProgramExprSource>& out, const ExprGraph& graph, int inputs, bool predicate,
                   const LaneTypes& types, const char* site) {
  ProgramExprSource source;
  source.graph = graph;
  source.inputs = inputs;
  source.predicate = predicate;
  source.types = types;
  source.site = site;
  out.push_back(std::move(source));
}

// The root's own booleanness, the `predicate` kernel_templates::admitGraph demands. A MAP body, an epilogue and an
// index-read address are admitted through checkExprLane alone (MapTemplates.h admitBody, admitIndexRead), which has no
// such check; stating the root's own booleanness makes admitGraph reach the same checkExprLane walk. A graph whose walk
// plan fails states false: admitGraph then returns the plan's error, as admission's own planExprWalk would.
bool exprRootIsBoolean(const ExprGraph& graph) {
  if (graph.rootIndex() < 0) return false;
  const ExprWalkPlan plan = planExprWalk(graph);
  return plan.ok() && plan.booleanValue[static_cast<size_t>(graph.rootIndex())] != 0;
}

// admitPresentedFold's `fold.pass` (KernelTemplates.h): kernel_templates::presentedFoldPass, the one builder admission,
// emission and this fact source all name.
ReducePass presentedFoldPassOf(ReduceMonoid monoid) { return kernel_templates::presentedFoldPass(monoid); }

// kernel_templates::admitPasses over `passes`, the graphs each pass hands admitGraph, in its order. `expanded` is the
// decision admitPasses takes through reduceExpands: for a lane whose REDUCE token is EXPAND, REDUCE_EXPANDED (a lane
// that is EMIT but declares kExpandsOrderedReduce expands a call with a non-trivial order: not modelled, only the MLX
// lane declares it). `ambient` is the lane's bound compute type when the passes are asked, which a position carrier's
// step / merge / finalize replace with INT64 (admitPositionGraphs binds the position region). Returns false where
// admitPasses declines for a reason the dispatch fixes, so the passes after it are not asked: a pass accumulating apart with no
// accumulator region (none of the callers below binds one), an index pass that is not the last or finalizes with
// arithmetic, an emitted index pick other than the first extreme, a position carrier beside extras, an ONLINE_SOFTMAX
// pass on an emitted REDUCE, an emitted MOMENTS pass without its (mean, M2) extras, and an expanded SUM / PROD whose
// start is not its identity.
bool addPassSources(std::vector<ProgramExprSource>& out, const std::vector<ReducePass>& passes, int numStreams,
                    bool finalizeIsPredicate, bool expanded, const LaneTypes& ambientOfRun, const LaneTypes* position,
                    bool regionBound = false) {
  for (size_t p = 0; p < passes.size(); ++p) {
    const ReducePass& pass = passes[p];
    const int earlier = static_cast<int>(p);
    const bool lastPass = p + 1 == passes.size();
    // `regionBound`: the caller binds an accumulator region (admitPasses' `accumulation`, a NORM dispatch's
    // accumulatorRegion), so a pass accumulating apart is admitted inside it, every graph of that pass (map, step,
    // merge, extras, finalize) under accumulatorRegionTypesOf(ambientOfRun, pass.accumulator); without one admitPasses
    // declines the pass. `ambient` below is the binding this pass's graphs are asked under. `position` is the INT64
    // region the dispatcher binds for a position carrier (row_dispatch::positionRegion: positionTypes of the stage at
    // INT64): nullptr where the caller binds none, and admitPositionGraphs then declines the carrier.
    const bool apart = kernel_templates::passAccumulatesApart(pass, ambientOfRun.compute);
    if (apart && !regionBound) return false;
    const LaneTypes ambient = apart ? accumulatorRegionTypesOf(ambientOfRun, pass.accumulator) : ambientOfRun;
    if (reduceMonoidIsIndex(pass.monoid)) {
      if (!lastPass || pass.finalize.rootIndex() < 0) return false;
      const ExprNode& root = pass.finalize.nodes()[static_cast<size_t>(pass.finalize.rootIndex())];
      if (root.op != ExprOp::INPUT || root.index != 0) return false;
      const IndexPick pick = indexPickOf(pass.monoid);
      if (expanded) {
        // The pair fold keeps (value, position) through the beats / ties masks, and a noneUnlessPositive finish masks
        // the position through the holds mask (admitPasses, the `expanded` index branch). Every one is a predicate.
        addExprSource(out, indexBeatsOf(pass.monoid), 2, true, ambient, "admitPasses:index-beats");
        addExprSource(out, indexTiesOf(), 2, true, ambient, "admitPasses:index-ties");
        if (pick.noneUnlessPositive) addExprSource(out, indexHoldsOf(), 1, true, ambient, "admitPasses:index-holds");
      } else if (!indexPickIsFirstExtreme(pass.monoid)) {
        return false;
      }
      // Both modes then admit the pass's own map; an index pass has no finalize walk and no step / merge.
      addExprSource(out, pass.map, numStreams + earlier, false, ambient, "admitPasses:index-map");
      continue;
    }
    if (pass.needsReducePosition) {
      // FIRST_MATCH / LAST_MATCH (matchPositionProgram): the map in the row's own types, then the step (expanded only),
      // the merge (expanded, or a start other than the identity), the start and identity literals and the finalize
      // inside the INT64 position region (admitPositionGraphs; the finalize is a predicate when it is the program's last
      // and the row's output is BOOL).
      if (!pass.extras.empty()) return false;
      addExprSource(out, pass.map, numStreams + earlier, false, ambient, "admitPasses:position-map");
      // admitPositionGraphs: no position region declines the carrier before its step / merge / finalize.
      if (position == nullptr) return false;
      if (expanded)
        addExprSource(out, kernel_templates::positionStepOf(pass.monoid), 2, false, *position,
                      "admitPositionGraphs:step");
      if (expanded || pass.start != reduceMonoidIdentity(pass.monoid))
        addExprSource(out, reduceMergeOf(pass.monoid), 2, false, *position, "admitPositionGraphs:merge");
      // The fold state's start literal (foldStart, emittedPass) and the identity literal a padded fold masks to: INT64
      // carrier values emission maps through the position region (positionCarrierFoldValue), which admitPasses walks as
      // the very graphs positionCarrierGraph builds (no input, not a predicate), in this order, before the finalize.
      addExprSource(out, kernel_templates::positionCarrierGraph(pass.start), 0, false, *position,
                    "admitPositionGraphs:start-literal");
      addExprSource(out, kernel_templates::positionCarrierGraph(reduceMonoidIdentity(pass.monoid)), 0, false, *position,
                    "admitPositionGraphs:identity-literal");
      addExprSource(out, pass.finalize, 2 + earlier, lastPass && finalizeIsPredicate, *position,
                    "admitPositionGraphs:finalize");
      continue;
    }
    const bool momentsPass = pass.monoid == ReduceMonoid::MOMENTS;
    const bool onlineSoftmaxPass = pass.monoid == ReduceMonoid::ONLINE_SOFTMAX;
    const bool coupledPass = momentsPass || onlineSoftmaxPass;
    // reduceMonoidIdentity throws for MOMENTS: the coupled passes short-circuit it, as admitPasses does.
    const bool identityStart = coupledPass || pass.start == reduceMonoidIdentity(pass.monoid);
    const std::vector<kernel_templates::PassGraphs> graphsPerSlot = kernel_templates::passGraphsPerSlotOf(pass);
    if (onlineSoftmaxPass && !expanded) return false;
    if (momentsPass && !expanded && pass.extras.size() != 2) return false;
    if (graphsPerSlot.size() < 1 + pass.extras.size()) return false;
    const int slotCount = static_cast<int>(graphsPerSlot.size());
    if (expanded) {
      if ((pass.monoid == ReduceMonoid::SUM || pass.monoid == ReduceMonoid::PROD) && !identityStart) return false;
      addExprSource(out, graphsPerSlot[0].step, slotCount + numStreams + earlier, false, ambient, "admitPasses:step");
      addExprSource(out, graphsPerSlot[0].merge, 2 * slotCount, false, ambient, "admitPasses:merge");
    } else {
      addExprSource(out, pass.map, numStreams + earlier, false, ambient, "admitPasses:map");
      if (!identityStart) addExprSource(out, graphsPerSlot[0].merge, 2, false, ambient, "admitPasses:merge");
    }
    for (size_t x = 0; x < pass.extras.size(); ++x) {
      const ReduceExtra& extra = pass.extras[x];
      const bool extraIdentityStart = extra.monoid == ReduceMonoid::MOMENTS ||
                                      extra.monoid == ReduceMonoid::ONLINE_SOFTMAX ||
                                      extra.start == reduceMonoidIdentity(extra.monoid);
      if (expanded) {
        if ((extra.monoid == ReduceMonoid::SUM || extra.monoid == ReduceMonoid::PROD) && !extraIdentityStart)
          return false;
        addExprSource(out, graphsPerSlot[1 + x].step, slotCount + numStreams + earlier, false, ambient,
                      "admitPasses:extra-step");
        addExprSource(out, graphsPerSlot[1 + x].merge, 2 * slotCount, false, ambient, "admitPasses:extra-merge");
      } else {
        addExprSource(out, extra.map, numStreams + earlier, false, ambient, "admitPasses:extra-map");
        if (!extraIdentityStart)
          addExprSource(out, graphsPerSlot[1 + x].merge, 2, false, ambient, "admitPasses:extra-merge");
      }
    }
    addExprSource(out, pass.finalize, 2 + static_cast<int>(pass.extras.size()) + earlier, lastPass && finalizeIsPredicate,
                  ambient, "admitPasses:finalize");
  }
  return true;
}

// kernel_templates::admitBelow's walk of an EXPANDed BELOW (the lane's BELOW token is EXPAND: BELOW_EXPANDED):
// belowLessGraph(width), one input (the position), walked through checkExprLane alone (no admitGraph, so the predicate
// flag is the root's own booleanness, as for a MAP body), at the binding admitBelow walks it under: `types` (the binding
// the lane holds when admitBelow runs) when its compute is an integer holding the spans, otherwise the integer position
// region choosePositionType enters (kernel_templates::centralPositionType -- INT32, then INT64 -- over the same spans,
// bound as indexRegionTypes(types, type), exactly the region bindLaneTypes records). A lane that holds neither integer
// type is the walk's own verdict (admission falls back to the in-place rule), not a different source here.
void addBelowSource(std::vector<ProgramExprSource>& out, const std::set<ProgramCondition>& lane, LongType width,
                    const LaneTypes& types, const char* site) {
  if (lane.count(ProgramCondition::BELOW_EXPANDED) == 0) return;
  const ExprGraph less = kernel_templates::belowLessGraph(width);
  const DataType index = kernel_templates::centralPositionType(
      types.compute, belowComputedSpans(std::vector<LongType>{width}));
  addExprSource(out, less, 1, exprRootIsBoolean(less), index == types.compute ? types : indexRegionTypes(types, index), site);
}

// The BELOW admissions of kernel_templates::admitGeometry's lane overload over `passes` presented in `shape`, reducing
// `axes`, `count` elements per slice, under `order` (nullptr where the caller passes none): the tensors-only
// admitGeometry's own arithmetic, restated up to the statement that decides whether BELOW is reached, then
//   - admitBelow over the widest mask the passes take (the presented last axis, padded to expandedPresentedExtent when
//     the lane's REDUCE expands, or the order's lanes when wider), at the lane's own types (`ambient`), when the geometry
//     is padded or the REDUCE expands;
//   - for a padded geometry whose emitted (not expanded) REDUCE folds a position-carrier pass, admitBelow again over the
//     presented axis inside the INT64 position region (`position`; nullptr declines, as admission does with no region).
// A decline of admitGeometry before that point (axes that are not ascending distinct axes of the shape, a presented
// extent short of the count, an expanded REDUCE over more than the last axis or an empty one or with no power-of-two
// single-block order, a padded emitted REDUCE over a non-last axis or an index pass) asks no BELOW. The lane's own
// declines (PAD, SELECT, BELOW tokens) are the token half's. Only a lane whose BELOW token is EXPAND asks a graph.
void addGeometryBelowSources(std::vector<ProgramExprSource>& out, const std::set<ProgramCondition>& lane,
                             const std::vector<ReducePass>& passes, const std::vector<LongType>& shape,
                             const std::vector<int>& axes, LongType count, const ReduceOrder* order,
                             const LaneTypes& ambient, const LaneTypes* position) {
  if (lane.count(ProgramCondition::BELOW_EXPANDED) == 0) return;
  const bool expanded = lane.count(ProgramCondition::REDUCE_EXPANDED) != 0;
  const int rank = static_cast<int>(shape.size());
  std::vector<LongType> presented = shape;
  LongType extent = 1;
  for (size_t i = 0; i < axes.size(); ++i) {
    const int axis = axes[i];
    if (axis < 0 || axis >= rank || (i > 0 && axis <= axes[i - 1])) return;
    extent *= shape[static_cast<size_t>(axis)];
  }
  if (count < 0 || extent < count) return;
  const bool lastAxisOnly = axes.size() == 1 && axes[0] == rank - 1;
  bool padded = extent > count;
  bool index = false;
  for (const ReducePass& pass : passes) index = index || reduceMonoidIsIndex(pass.monoid);
  if (expanded) {
    if (!lastAxisOnly || extent < 1) return;
    if (order == nullptr || !kernel_templates::powerOfTwo(order->lanes) || !kernel_templates::powerOfTwo(order->group) ||
        order->blocks != 1)
      return;
    const LongType width = kernel_templates::expandedPresentedExtent(extent);
    if (width != extent) {
      presented.back() = width;
      padded = true;
    }
  } else if (padded) {
    if (!lastAxisOnly || index) return;
  } else {
    return;
  }
  std::vector<LongType> masked = presented.empty() ? std::vector<LongType>{1} : presented;
  if (order != nullptr) masked.back() = std::max<LongType>(masked.back(), order->lanes);
  addBelowSource(out, lane, masked.back(), ambient, "admitGeometry:below");
  if (!padded) return;
  bool masksPositions = false;
  for (const ReducePass& pass : passes)
    if (pass.needsReducePosition && !expanded) masksPositions = true;
  if (!masksPositions || position == nullptr) return;
  addBelowSource(out, lane, presented.empty() ? static_cast<LongType>(1) : presented.back(), *position,
                 "admitGeometry:below-position-region");
}

// kernel_templates::admitPresentedFold's admitGeometry, reached only on a lane whose REDUCE expands (the caller states
// that): over `shape` reducing `axes` with count = the extent, which is the last axis alone (any other axes decline
// "expands REDUCE over the last axis only") and at least 1, in the fold order {width, width, 1}, width =
// expandedPresentedExtent(extent): the mask is that width, in the types the lane holds (`types`).
void addPresentedFoldBelowSource(std::vector<ProgramExprSource>& out, const std::set<ProgramCondition>& lane,
                                 const std::vector<LongType>& shape, const std::vector<int>& axes,
                                 const LaneTypes& types) {
  if (lane.count(ProgramCondition::BELOW_EXPANDED) == 0) return;
  const int rank = static_cast<int>(shape.size());
  if (axes.size() != 1 || axes[0] != rank - 1) return;
  const LongType extent = shape.back();
  if (extent < 1) return;
  addBelowSource(out, lane, kernel_templates::expandedPresentedExtent(extent), types, "admitPresentedFold:below");
}

// kernel_templates::admitOffset's walk of an EXPANDed OFFSET (the lane's OFFSET token is EXPAND: OFFSET_EXPANDED): the
// affine graph over the axes that vary (extent above 1 and a non-zero scale); no varying axis asks no graph.
void addAffineOffsetSource(std::vector<ProgramExprSource>& out, const std::vector<LongType>& shape,
                           const std::vector<LongType>& scales, LongType bound, const LaneTypes& types) {
  std::vector<LongType> termScales;
  for (size_t axis = 0; axis < shape.size() && axis < scales.size(); ++axis)
    if (shape[axis] > 1 && scales[axis] != 0) termScales.push_back(scales[axis]);
  if (termScales.empty()) return;
  // admitOffset walks the affine graph under the type choosePositionType picks (addBelowSource states the rule).
  std::vector<PositionSpan> spans;
  const DataType index = offsetComputedSpans(shape, scales, bound, spans)
                             ? kernel_templates::centralPositionType(types.compute, spans)
                             : types.compute;
  addExprSource(out, kernel_templates::affineOffsetGraph(termScales, bound), static_cast<int>(termScales.size()), false,
                index == types.compute ? types : indexRegionTypes(types, index), "admitOffset:affine");
}

// MapTemplates.h map_templates::admitIndexRead: an all-zero read asks tokens only. Otherwise, in this order: every
// admitOffset the program builds (one per id stream's idScales[j] / idBounds[j], then the base's baseScales), each an
// affine graph only when the lane EXPANDs OFFSET; then checkExprLane over the address graph, bound to
// idScales.size() + 1 inputs.
void addIndexReadSources(std::vector<ProgramExprSource>& out, const KernelExprMapPlan& plan,
                         const std::set<ProgramCondition>& lane, const LaneTypes& types) {
  const KernelExprIndexRead& read = plan.indexRead;
  if (read.allZero) return;
  if (lane.count(ProgramCondition::OFFSET_EXPANDED) != 0) {
    for (size_t j = 0; j < read.idScales.size() && j < read.idBounds.size(); ++j)
      addAffineOffsetSource(out, plan.space, read.idScales[j], read.idBounds[j], types);
    addAffineOffsetSource(out, plan.space, read.baseScales, 0, types);
  }
  addExprSource(out, read.address, static_cast<int>(read.idScales.size()) + 1, exprRootIsBoolean(read.address), types,
                "admitIndexRead:address");
}

// MapTemplates.h map_templates::admitBody: checkExprLane over the invocation's body (the dispatch's programSpec: the
// integral-promotion, shifted-input and fused-chain rewrites describeMap made, never the row's own body), then over
// each output's epilogue that has one. `only` is the output a streamed fold stage admits (admitKernelExprMapFold passes
// k); -1 admits every output's epilogue (admitKernelExprMap, admitKernelExprMapPositions).
void addBodySources(std::vector<ProgramExprSource>& out, const KernelExprMapPlan& plan, int only,
                    const LaneTypes& types) {
  const ExprGraph& body = plan.invocation.spec->body;
  addExprSource(out, body, static_cast<int>(plan.inputs.size()), exprRootIsBoolean(body), types, "admitBody:body");
  const auto& outputs = plan.invocation.spec->outputs;
  for (size_t k = 0; k < outputs.size(); ++k) {
    if ((only >= 0 && static_cast<size_t>(only) != k) || outputs[k].epilogue.outputCount() == 0) continue;
    addExprSource(out, outputs[k].epilogue, 1, exprRootIsBoolean(outputs[k].epilogue), types,
                  "admitBody:epilogue");
  }
}

// ── The position and shape-constant kinds: LAYOUT, EYE, SHAPE_METADATA, DTYPE_LIMIT, LINSPACE, ARITHMETIC_SEQUENCE
// (the shared position program, admitPosition) and ONE_HOT, SEQUENCE_MASK, BROADCAST_SHAPE, REDUCTION_SHAPE, ROTATION,
// POSITION_BIAS (shape_constant_hooks, ShapeConstantStageHooks.h). Both admission paths are the same on the WHOLE and the
// POSITION presentation (admitStage's hasPositionProgram branch and the family hook precede every whole / position
// distinction): the answer is the same on both, but the planner is asked with the presentation's traits like every other
// kind (plannedStagesOf), so these functions take it. Every position graph runs in the integral index region: the
// source's compute type is the index type the stage binds (positionIndexType / the hook's addrType), not the row's
// dtype. The expanded OFFSET of each flat position (admitOffset over the output shape) is the one lane-dependent graph;
// an OFFSET over no varying axis (each control's fixed position, the fill operand's) asks none. The stage every
// function binds is the planner's: dispatchStages builds one stage per output of a position program (KernelStage::part =
// the output) and a shape-constant family plans its one stage through familyStages.

// The expanded flat OFFSET over a dense output (kernel_templates::admitOffset with denseOffsetScales(shape) and bound 0),
// asked only when the lane EXPANDs OFFSET (OFFSET_EXPANDED).
void addFlatOffsetSource(std::vector<ProgramExprSource>& out, const std::set<ProgramCondition>& lane,
                         const std::vector<LongType>& shape, const LaneTypes& types) {
  if (lane.count(ProgramCondition::OFFSET_EXPANDED) == 0) return;
  addAffineOffsetSource(out, shape, denseOffsetScales(shape), 0, types);
}

// admitPosition (RowDispatchTemplates.h), once per planned stage (dispatchStages builds one stage per output: stage.part =
// the output; an unsupported program rejects the whole plan, so the dispatch asks nothing). In the order it asks, after
// its token and conversion checks: the lane bound to positionTypes(d, stage, indexType) (row nulled, storage the
// output's, scalars cleared), admitOffset over p.shape (OFFSET_EXPANDED), admitGraph over p.indices bound to the flat
// position and every control (1 + controls inputs) with the input bounds positionIndexBounds(p, d, &tables.traits),
// then, when the program has a body, the lane rebound to positionTypes(d, stage, p.compute) and admitGraph over p.body
// (one input). positionProgramOf builds every graph.
bool exprSourcesOfPosition(const RowDispatch& d, ProgramLanePresentation presentation,
                           const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  const LaneTableTraits traits = plannerTraitsOf(presentation, lane);
  for (const KernelStage& stage : planned.stages) {
    const PositionProgram p = positionProgramOf(d, static_cast<size_t>(stage.part < 0 ? 0 : stage.part));
    if (!p.supported()) {
      out.clear();
      return true;
    }
    const DataType indexType = row_dispatch::positionIndexType(p, d, traits);
    const LaneTypes indexRegion = row_dispatch::positionTypes(d, stage, indexType);
    addFlatOffsetSource(out, lane, p.shape, indexRegion);
    addExprSource(out, p.indices, 1 + static_cast<int>(p.controls.size()), false, indexRegion, "admitPosition:indices");
    out.back().inputBounds = row_dispatch::positionIndexBounds(p, d, &traits);
    if (!p.body.empty())
      addExprSource(out, p.body, 1 + static_cast<int>(p.bodyControls.size()), false,
                    row_dispatch::positionTypes(d, stage, p.compute), "admitPosition:body");
  }
  return true;
}

// admitOneHot: the lane bound to the address type (shapeAddressIndexType over the output), admitOffset over the output
// (OFFSET_EXPANDED), admitGraph over the digit graph (one input: the flat position, built over
// shape_constant_hooks::oneHotSuffixSizeOf); then the lane rebound to the comparison type
// (shape_constant_hooks::oneHotCompareTypeOf), admitGraph over the body (two inputs: the axis coordinate and the index
// read). Admission, emission and this function call the two builders; none states them inline.
bool exprSourcesOfOneHot(const RowDispatch& d, ProgramLanePresentation presentation,
                         const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  if (d.slot.outputs.empty() || !d.oneHot.ok()) return true;
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  const OneHotContract& c = d.oneHot;
  const std::vector<LongType>& outputShape = d.slot.outputs.at(0).shape;
  const DataType addrType = shape_constant_hooks::shapeAddressIndexType(outputShape);
  const DataType cmpType = shape_constant_hooks::oneHotCompareTypeOf(addrType, c.indicesType);
  // ShapeConstantStageHooks.h admitOneHot: bindLaneTypes(lane, rebind(d, stage, addrType)), then rebind(.., cmpType).
  const KernelStage& stage = plannedFrontOf(planned);
  const LaneTypes addressRegion = shape_constant_hooks::rebind(d, stage, addrType);
  addFlatOffsetSource(out, lane, outputShape, addressRegion);
  addExprSource(out,
                shape_constant_hooks::oneHotDigitsGraph(shape_constant_hooks::oneHotSuffixSizeOf(c.axis, outputShape),
                                                        c.depth),
                1, false, addressRegion, "admitOneHot:digits");
  addExprSource(out, shape_constant_hooks::oneHotMatchGraph(), 2, true,
                shape_constant_hooks::rebind(d, stage, cmpType), "admitOneHot:match");
  return true;
}

// admitSequenceMask: the same two steps as ONE_HOT, the comparison type decided from the lengths operand by
// shape_constant_hooks::sequenceMaskCompareTypeOf (the builder admission and emission both call).
bool exprSourcesOfSequenceMask(const RowDispatch& d, ProgramLanePresentation presentation,
                               const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  if (d.slot.outputs.empty() || !d.sequenceMask.ok() || d.sequenceMask.width <= 0) return true;
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  const SequenceMaskContract& c = d.sequenceMask;
  const std::vector<LongType>& outputShape = d.slot.outputs.at(0).shape;
  const DataType addrType = shape_constant_hooks::shapeAddressIndexType(outputShape);
  const DataType cmpType = shape_constant_hooks::sequenceMaskCompareTypeOf(c);
  // ShapeConstantStageHooks.h admitSequenceMask: rebind(d, stage, addrType), then rebind(.., cmpType).
  const KernelStage& stage = plannedFrontOf(planned);
  const LaneTypes addressRegion = shape_constant_hooks::rebind(d, stage, addrType);
  addFlatOffsetSource(out, lane, outputShape, addressRegion);
  addExprSource(out, shape_constant_hooks::sequenceMaskDigitsGraph(c.width), 1, false, addressRegion,
                "admitSequenceMask:digits");
  addExprSource(out, shape_constant_hooks::sequenceMaskBodyGraph(), 2, false,
                shape_constant_hooks::rebind(d, stage, cmpType), "admitSequenceMask:body");
  return true;
}

// admitBroadcastShape / admitReductionShape: the lane bound to the table's compute type
// (shape_constant_hooks::shapeTableComputeTypeOf, the builder all four admit / emit functions call; its argument order is
// needsWideCarrier, valuesFitInt32, shapeType), admitOffset over the output (OFFSET_EXPANDED), admitGraph over
// broadcastShapeTableGraph(values) (one input: the position). REDUCTION_SHAPE reuses BROADCAST_SHAPE's own builder.
bool exprSourcesOfShapeTable(const RowDispatch& d, ProgramLanePresentation presentation,
                             const std::set<ProgramCondition>& lane, DataType shapeType, bool needsWideCarrier,
                             bool valuesFitInt32, const std::vector<LongType>& values, const char* site,
                             std::vector<ProgramExprSource>& out) {
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  // admitBroadcastShape / admitReductionShape: bindLaneTypes(lane, rebind(d, stage, compute)).
  const LaneTypes types = shape_constant_hooks::rebind(
      d, plannedFrontOf(planned),
      shape_constant_hooks::shapeTableComputeTypeOf(needsWideCarrier, valuesFitInt32, shapeType));
  addFlatOffsetSource(out, lane, d.slot.outputs.at(0).shape, types);
  addExprSource(out, shape_constant_hooks::broadcastShapeTableGraph(values), 1, false, types, site);
  return true;
}

bool exprSourcesOfBroadcastShape(const RowDispatch& d, ProgramLanePresentation presentation,
                                 const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  if (d.slot.outputs.empty() || !d.broadcastShape.ok()) return true;
  const BroadcastShapeContract& c = d.broadcastShape;
  return exprSourcesOfShapeTable(d, presentation, lane, c.shapeType, c.needsWideCarrier, c.valuesFitInt32, c.values,
                                 "admitBroadcastShape:table", out);
}

bool exprSourcesOfReductionShape(const RowDispatch& d, ProgramLanePresentation presentation,
                                 const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  if (d.slot.outputs.empty() || !d.reductionShape.ok()) return true;
  const ReductionShapeContract& c = d.reductionShape;
  return exprSourcesOfShapeTable(d, presentation, lane, c.shapeType, c.needsWideCarrier, c.valuesFitInt32, c.values,
                                 "admitReductionShape:table", out);
}

// admitRotation: the lane bound to the address type (rotationAddressIndexType: the output's, widened by a cached
// call's tables), admitOffset over the output (OFFSET_EXPANDED), admitGraph over rotationIndexGraph (one input; the
// data operand's shape), and for a cached call the cos/sin table's address graph (two inputs for a rank-2 table, else
// three; the extents are not read by the walk, admission passes 0). Then the lane rebound to the contract's computation
// type: an uncached call walks the position graph (the sectioned assignment program, 4 inputs; or position + sequence
// coordinate, 2; or the static offset, 1), the row's own angle program (2) and the cos and sin programs (1 each), each
// restated at that type (rotationProgramIn); every call walks the row's own element program (5). The trig programs'
// nodes carry setNodePolicy(FLOAT32, true) before rotationProgramIn restates their scope.
bool exprSourcesOfRotation(const RowDispatch& d, ProgramLanePresentation presentation,
                           const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  if (d.slot.outputs.empty() || !d.rotation.supported() || d.row == nullptr || d.row->rotationElement.empty() ||
      d.row->rotationAngle.empty())
    return true;
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  const RotationContract& c = d.rotation;
  const SlotOperand& dataOperand = d.slot.inputs.at(static_cast<size_t>(c.dataInput));
  const DataType addrType = shape_constant_hooks::rotationAddressIndexType(d);
  const DataType compute = c.computationType;
  // ShapeConstantStageHooks.h admitRotation: bindLaneTypes(lane, rebind(d, stage, addrType)) for the flat OFFSET, the
  // index graph and a cached table's address graph; then bindLaneTypes(lane, rebind(d, stage, compute, c.scalars)) --
  // the contract's own scalars -- for the uncached position / angle / trig graphs and the element program.
  const KernelStage& stage = plannedFrontOf(planned);
  const LaneTypes addressRegion = shape_constant_hooks::rebind(d, stage, addrType);
  const LaneTypes computeRegion = shape_constant_hooks::rebind(d, stage, compute, c.scalars);
  addFlatOffsetSource(out, lane, d.slot.outputs.at(0).shape, addressRegion);
  addExprSource(out, shape_constant_hooks::rotationIndexGraph(c, dataOperand.shape), 1, false, addressRegion,
                "admitRotation:index");
  out.back().inputBounds = shape_constant_hooks::flatOffsetBounds(d.slot.outputs.at(0).shape);
  if (c.cached) {
    const SlotOperand& cosOperand = d.slot.inputs.at(static_cast<size_t>(c.cosineInput));
    const int rank = static_cast<int>(cosOperand.shape.size());
    const bool broadcastBatch = rank > 2 && cosOperand.shape.at(0) <= 1;
    addExprSource(out, shape_constant_hooks::rotationTableAddressGraph(rank, 0, 0, broadcastBatch), rank <= 2 ? 2 : 3,
                  false, addressRegion, "admitRotation:table-address");
  } else {
    if (c.sectioned)
      addExprSource(out,
                    rotationProgramIn(sectionedRotationAssignmentProgram(c.sectionsInterleaved, c.sectionT,
                                                                         c.sectionH, c.sectionW),
                                      compute),
                    4, false, computeRegion, "admitRotation:section-position");
    else if (c.positionInput >= 0)
      addExprSource(out, shape_constant_hooks::rotationPositionAddGraph(), 2, false, computeRegion,
                    "admitRotation:position-add");
    else
      addExprSource(out, shape_constant_hooks::rotationStaticPositionGraph(c.positionOffset), 1, false, computeRegion,
                    "admitRotation:static-position");
    addExprSource(out, rotationProgramIn(d.row->rotationAngle, compute), 2, false, computeRegion,
                  "admitRotation:angle");
    addExprSource(out, rotationProgramIn(rotationTrigProgram(false), compute), 1, false, computeRegion,
                  "admitRotation:cos");
    addExprSource(out, rotationProgramIn(rotationTrigProgram(true), compute), 1, false, computeRegion,
                  "admitRotation:sin");
  }
  addExprSource(out, rotationProgramIn(d.row->rotationElement, compute), 5, false, computeRegion,
                "admitRotation:element");
  return true;
}

// admitPositionBias: the lane bound to the address type, admitOffset over the output (OFFSET_EXPANDED), admitGraph over
// positionBiasDigitsGraph (one input: the flat position; the score operand's sequence and key extents, the contract's
// heads, batch * heads); then the lane rebound to FLOAT32 and admitGraph over the row's own positionBias program (three
// inputs: score, head, distance).
bool exprSourcesOfPositionBias(const RowDispatch& d, ProgramLanePresentation presentation,
                               const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  if (d.slot.outputs.empty() || !d.positionBias.supported() || d.row == nullptr || d.row->positionBias.empty())
    return true;
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  const PositionBiasContract& c = d.positionBias;
  const std::vector<LongType>& outputShape = d.slot.outputs.at(0).shape;
  const DataType addrType = shape_constant_hooks::shapeAddressIndexType(outputShape);
  const SlotOperand& scoreOperand = d.slot.inputs.at(0);
  // ShapeConstantStageHooks.h admitPositionBias: bindLaneTypes(lane, rebind(d, stage, addrType)), then
  // rebind(d, stage, FLOAT32, c.scalars) for the row's own bias program.
  const KernelStage& stage = plannedFrontOf(planned);
  const LaneTypes addressRegion = shape_constant_hooks::rebind(d, stage, addrType);
  addFlatOffsetSource(out, lane, outputShape, addressRegion);
  addExprSource(out,
                shape_constant_hooks::positionBiasDigitsGraph(scoreOperand.shape.at(2), scoreOperand.shape.at(3),
                                                              c.heads, scoreOperand.shape.at(0) * c.heads),
                1, false, addressRegion, "admitPositionBias:digits");
  addExprSource(out, d.row->positionBias, 3, false, shape_constant_hooks::rebind(d, stage, DataType::FLOAT32, c.scalars),
                "admitPositionBias:bias");
  return true;
}

// MAP. A plan the invocation or the plan itself rejects is DISPATCH_DECLINED (the caller states it).
//  WHOLE (admitStage's MAP case, then admitKernelExprMap): every shifted read first (shiftedMapReadGraph over
//   d.shiftedReads, bound to every operand of the slot); then an index read (admitIndexRead) or the body
//   (admitBody) with each epilogue; then, for each output that folds (kernelExprMapFolds: summed over at least one
//   axis), admitPresentedFold(SUM): when the lane EXPANDs REDUCE (REDUCE_EXPANDED) the SUM pass's step, merge and
//   finalize graphs through admitPasses; an emitted REDUCE asks none (a token-only legality). A summed output with no
//   axis to sum only RESHAPEs.
//  POSITION (kernelExprMapStagesOf, one stage per fold, then the positions stage when an output is not a fold or there
//   is none): each fold stage is admitKernelExprMapFold, which needs an EXPANDed REDUCE (declined before any graph
//   otherwise): the body and output k's epilogue (admitBody, CHUNK), then admitPasses({termSumPass()}). The positions
//   stage is admitKernelExprMapPositions: an index read or the body with every epilogue. No shifted-read graph: a
//   positions lane reads a shifted stream through its coordinates.
bool exprSourcesOfMap(const RowDispatch& d, ProgramLanePresentation presentation, const std::set<ProgramCondition>& lane,
                      std::vector<ProgramExprSource>& out) {
  const KernelExprMapPlan& plan = d.map;
  if (!plan.admitted()) return true;
  // admitStage's MAP case runs under the dispatcher's bindLaneTypes(lane, dispatchLaneTypes(d, stage)) of the planner's
  // stage: the one stage of a whole-space plan, else a fold stage (part k) or the positions stage (part -1) of
  // kernelExprMapStagesOf; admitKernelExprMap / admitKernelExprMapFold / admitKernelExprMapPositions rebind nothing.
  // The folds' admitPasses bind no position and no accumulator region (admitPresentedFold, MapTemplates.h).
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  const bool expanded = lane.count(ProgramCondition::REDUCE_EXPANDED) != 0;
  if (presentation == ProgramLanePresentation::WHOLE) {
    const LaneTypes types = dispatchLaneTypes(d, plannedFrontOf(planned));
    for (const auto& read : d.shiftedReads)
      addExprSource(out, row_dispatch::shiftedMapReadGraph(d, read.first, read.second),
                    static_cast<int>(d.slot.inputs.size()), false, types, "admitStage:MAP-shifted-read");
    if (plan.indexRead.present) {
      addIndexReadSources(out, plan, lane, types);
      return true;
    }
    addBodySources(out, plan, -1, types);
    if (!expanded) return true;
    for (const KernelExprMapOutput& output : plan.outputs)
      if (kernelExprMapFolds(output) &&
          addPassSources(out, {presentedFoldPassOf(ReduceMonoid::SUM)}, 1, false, true, types, nullptr))
        // admitPresentedFold's admitGeometry (the fold being expanded), over the plan's space and this output's sum axes.
        addPresentedFoldBelowSource(out, lane, plan.space, output.sumAxes, types);
    return true;
  }
  bool positions = plan.outputs.empty();
  for (size_t k = 0; k < plan.outputs.size(); ++k) {
    if (!kernelExprMapFolds(plan.outputs[k])) {
      positions = true;
      continue;
    }
    if (!expanded) return true;
    // A fold stage is KernelStage part k (appendFoldStages): dispatchLaneTypes of it takes that output's storage.
    const KernelStage* foldStage = plannedStageOfPart(planned, static_cast<int>(k));
    if (foldStage == nullptr) return true;
    const LaneTypes foldTypes = dispatchLaneTypes(d, *foldStage);
    addBodySources(out, plan, static_cast<int>(k), foldTypes);
    addPassSources(out, {kernel_templates::termSumPass()}, 1, false, true, foldTypes, nullptr);
  }
  if (!positions) return true;
  const KernelStage* positionsStage = plannedStageOfPart(planned, -1);
  if (positionsStage == nullptr) return true;
  const LaneTypes types = dispatchLaneTypes(d, *positionsStage);
  if (plan.indexRead.present)
    addIndexReadSources(out, plan, lane, types);
  else
    addBodySources(out, plan, -1, types);
  return true;
}

// REDUCE. One stage per output (admitStage's REDUCE case, in output order); a non-folding identity output asks
// nothing, coequal streams of different shapes and an unsupported contract or program decline before any graph.
//  WHOLE: admitReduce -> admitReduceProgram -> admitPasses over the program's passes, bound to the contract's
//   dataSrcs.size() streams, expanded when the lane EXPANDs REDUCE (REDUCE_EXPANDED).
//  POSITION: admitStreamedReduce: the lane must EXPAND REDUCE (declined before any graph otherwise), then the same
//   admitPasses with every pass expanded.
// The last pass's finalize is a predicate when the row's output is BOOL and the program does not end in a position
// (admitReduce / admitStreamedReduce's finalizeIsPredicate).
bool exprSourcesOfReduce(const RowDispatch& d, ProgramLanePresentation presentation,
                         const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  const bool expanded = lane.count(ProgramCondition::REDUCE_EXPANDED) != 0;
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  for (size_t k = 0; k < d.reduceOutputs.size(); ++k) {
    const ReduceContract& contract = d.reduceOutputs[k];
    if (contract.identity) continue;
    if (!contract.supported()) return true;
    bool coequal = true;
    for (const std::vector<LongType>& shape : contract.inputShapes)
      if (shape != contract.inputShapes.front()) coequal = false;
    if (!coequal) return true;
    const ReduceProgram program = reduceProgramOf(contract);
    if (!program.ok() || program.passes.empty()) return true;
    const bool whole = presentation == ProgramLanePresentation::WHOLE;
    if (!whole && !expanded) return true;
    const bool finalizeIsPredicate =
        contract.outputType == DataType::BOOL && reduceResultHeldType(program) != DataType::INT64;
    // admitStage's REDUCE case: the dispatcher binds dispatchLaneTypes(d, stage) of output k's stage and hands
    // admitReduce / admitStreamedReduce positionRegion(lane, d, stage) = positionTypes(d, stage, INT64) (no accumulator
    // region: a pass accumulating apart declines).
    const KernelStage* plannedStage = plannedStageOfPart(planned, static_cast<int>(k));
    if (plannedStage == nullptr) return true;
    const KernelStage& stage = *plannedStage;
    const LaneTypes ambient = dispatchLaneTypes(d, stage);
    const LaneTypes position = row_dispatch::positionTypes(d, stage, DataType::INT64);
    if (!addPassSources(out, program.passes, static_cast<int>(contract.dataSrcs.size()), finalizeIsPredicate,
                        whole ? expanded : true, ambient, &position))
      return true;
    // admitReduce (a whole-space lane only: admitStreamedReduce runs no admitGeometry), after admitReduceProgram: an empty
    // reduction that has no position declines, then admitGeometry's lane overload, under the contract's presented shape and
    // axes, the dispatched fold order (none when dispatchFoldOrder declines) and the position region.
    if (!whole) continue;
    const ReduceMonoid last = program.passes.back().monoid;
    if (reduceMonoidIsIndex(last) && !indexPickOf(last).noneUnlessPositive && contract.count == 0 &&
        kernel_templates::elementsOf(contract.outputShape) != 0)
      return true;
    ReduceOrder order;
    const bool ordered = dispatchFoldOrder(d, plannerTraitsOf(presentation, lane), stage, order).empty();
    addGeometryBelowSources(out, lane, program.passes, contract.inputShapes.at(0), contract.axes, contract.count,
                            ordered ? &order : nullptr, ambient, &position);
  }
  return true;
}

// ── the contraction family (package P2): MATMUL, EINSUM, TRIANGULAR_SOLVE, DENSE_RECURRENCE ────────────────────────
// Every graph below comes from the builder the template calls (contractMulGraph / contractAddGraph /
// contractStepGraph through contractStepRejection, the row's own MatmulProgram, matmulCombineGraph, einsumSumGraph,
// triangularSolveStepGraph / DivideGraph, denseRecurrenceGraphUses, the whole-matmul view's own index graph); the
// per-call fact "this lane expands CONTRACT for THIS call" is the LANE condition CONTRACT_EXPANDED_FOR_CALL.
// Not sources (emitted and never asked): convolutionEpilogue (CONVOLUTION's own sources are convolutionGraphUses').

// kernel_templates::admitContractProgramGraphs: the graphs of a MATMUL row's composite expansion in the order it asks
// them: leftPrologue, then the program's passes through admitPasses (no order, no accumulator region, one stream),
// then the epilogue. False where admission declines for a reason the program fixes, so nothing after is asked: a
// program that is not ok, a pass admitPasses declines.
bool addContractProgramSources(std::vector<ProgramExprSource>& out, const MatmulProgram& program, int numParams,
                               bool reduceExpanded, const LaneTypes& types) {
  if (!program.ok()) return false;
  if (program.hasLeftPrologue()) {
    const int arity = 1 + numParams + (program.leftPrologueReadsPasses ? static_cast<int>(program.passes.size()) : 0);
    addExprSource(out, program.leftPrologue, arity, false, types, "admitContractProgramGraphs:leftPrologue");
  }
  // admitContractProgramGraphs hands admitPasses neither a position nor an accumulator region.
  if (!program.passes.empty() && !addPassSources(out, program.passes, 1, false, reduceExpanded, types, nullptr))
    return false;
  const int inputs = 1 + program.epiloguePassInputs() + program.extraAccumulators +
                     (program.epilogueParams() ? numParams : 0);
  addExprSource(out, program.epilogue, inputs, false, types, "admitContractProgramGraphs:epilogue");
  return true;
}

// kernel_templates::admitStreamedContract, up to the point where it asks tokens only: the declines the program and the
// order fix (a K tile below 1, an epilogue reading more inputs than the streamed result binds, a not-expanded call whose
// tuple list is not one per GEMM), then the program's graphs (admitContractProgram / admitContractProgramGraphs ask the
// same), then an EXPANDed contraction's tile product and, for a K tile of 1, the typed step (contractStepRejection
// declines before it: no tuple, or a tuple without a compute type), and always the carried accumulate. The passes'
// order and REDUCE-mode checks that follow ask no graph. `expand` is mode == EXPAND || contractOrder.expand:
// CONTRACT_EXPANDED_FOR_CALL.
void addStreamedContractSources(std::vector<ProgramExprSource>& out, const MatmulProgram& program, int numParams,
                                const ContractOrder& order, bool expand, bool reduceExpanded, const LaneTypes& types) {
  if (order.tile < 1) return;
  const int resultInputs = 1 + program.epiloguePassInputs() + program.extraAccumulators +
                           (program.epilogueParams() ? numParams : 0);
  if (program.epilogue.inputArity() > resultInputs) return;
  if (!expand && order.signatures.size() != static_cast<size_t>(1 + program.extraAccumulators)) return;
  if (!addContractProgramSources(out, program, numParams, reduceExpanded, types)) return;
  if (expand) {
    addExprSource(out, contractMulGraph(), 2, false, types, "admitStreamedContract:tile-product");
    if (order.tile == 1) {
      if (!contractStepRejection(order).empty()) return;
      addExprSource(out, contractStepGraph(order), 3, false, types, "admitStreamedContract:tile-step");
    }
  }
  addExprSource(out, contractAddGraph(), 2, false, types, "admitStreamedContract:tile-accumulate");
}

// row_dispatch::admitWholeMatmulPresentation's walk over the whole-presented views: nothing when every operand view
// and the output view is a direct reshape. Otherwise, in the index type, each indirect view's flat OFFSET (an affine
// graph only when the lane EXPANDs OFFSET) and the view's own index graph over its dense position (bound by
// wholeMatmulIndexBounds, which admission hands admitGraph), then the output's inverting OFFSET when the output view is
// indirect. A device that cannot compute in the index type declines before every graph.
void addWholeMatmulPresentationSources(std::vector<ProgramExprSource>& out, const RowDispatch& d,
                                       const std::set<ProgramCondition>& lane, const KernelStage& stage) {
  const MatmulAddressing& a = d.matmulAddressing;
  const MatmulCanonical canonical = matmulCanonical(a);
  const std::vector<MatmulWholePresentation> views = row_dispatch::wholeMatmulInputs(d);
  bool indirect = false;
  for (const MatmulWholePresentation& view : views) indirect = indirect || !view.direct;
  const MatmulWholePresentation outputView =
      matmulWholePresentation(a.output, canonical.output, canonical.outputComponents);
  if (!indirect && outputView.direct) return;
  const DataType indexType = row_dispatch::wholeMatmulIndexType(d);
  const DeviceProfile& device = row_dispatch::admissionDevice(d);
  if ((indexType == DataType::INT64 && !device.hasOrLegalizes(DeviceCapability::INT64)) || !device.computesIn(indexType))
    return;
  const bool offsetExpanded = lane.count(ProgramCondition::OFFSET_EXPANDED) != 0;
  // admitWholeMatmulPresentation binds the lane to indexTypes(d, stage) (row nulled, compute = storage = the index
  // type, scalars cleared) once, before every OFFSET and view-index graph it asks; `stage` is the planner's stage.
  const LaneTypes indexRegion = row_dispatch::indexTypes(d, stage);
  for (const MatmulWholePresentation& view : views) {
    if (view.direct) continue;
    if (offsetExpanded)
      addAffineOffsetSource(out, view.shape, kernelspec::denseOffsetScales(view.shape), 0, indexRegion);
    addExprSource(out, view.index, 1, false, indexRegion, "admitWholeMatmulPresentation:view-index");
    out.back().inputBounds = row_dispatch::wholeMatmulIndexBounds(view);
  }
  if (!outputView.direct && offsetExpanded)
    addAffineOffsetSource(out, d.slot.outputs.at(0).shape, row_dispatch::wholeMatmulOutputScales(a), 0, indexRegion);
}

// MATMUL, a dispatch that runs its own contraction (a staged dispatch is unfolded by exprSourcesOfKind).
//  WHOLE (admitStage's MATMUL case, whole-space branch): the whole presentation's graphs; then, unless the dispatcher
//   hands the call to the lane's native GEMM (wholeContractExpansionReason: CONTRACT_EXPANDED_FOR_CALL, a SUPPLY that
//   returns before admitContract), admitContract's graphs, which are admitContractProgramGraphs' (admitContract's
//   own tuple list declines before them when it is not one per GEMM). admitGeometry / admitBelow ask tokens only.
//  POSITION: admitStreamedContract over the order dispatchContractOrder resolves for this call.
bool exprSourcesOfMatmul(const RowDispatch& d, ProgramLanePresentation presentation,
                         const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  const MatmulAddressing& a = d.matmulAddressing;
  if (!a.supported()) return true;
  // The dispatcher binds dispatchLaneTypes(d, stage) of the planner's MATMUL stage (contractionStagesOf: part 0; a
  // whole-space plan: part -1); admitContract and admitStreamedContract rebind nothing.
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  const KernelStage& stage = plannedFrontOf(planned);
  const LaneTypes types = dispatchLaneTypes(d, stage);
  const bool reduceExpanded = lane.count(ProgramCondition::REDUCE_EXPANDED) != 0;
  const bool expandsForCall = lane.count(ProgramCondition::CONTRACT_EXPANDED_FOR_CALL) != 0;
  if (presentation == ProgramLanePresentation::WHOLE) {
    addWholeMatmulPresentationSources(out, d, lane, stage);
    if (expandsForCall) return true;
    if (a.rightInputs.size() != static_cast<size_t>(1 + d.matmulProgram.extraAccumulators)) return true;
    if (!addContractProgramSources(out, d.matmulProgram, d.matmul.numParams, reduceExpanded, types)) return true;
    // admitContract after the program's graphs: a program with passes admits admitGeometry's lane overload over the
    // UNMODIFIED left operand's presented shape and its K axis, in the dispatched pass order (the stage's
    // dispatchFoldOrder: a decline there declines the whole stage before admitContract), at the stage's own types.
    if (d.matmulProgram.passes.empty()) return true;
    ReduceOrder passOrder;
    if (!dispatchFoldOrder(d, plannerTraitsOf(presentation, lane), stage, passOrder).empty()) return true;
    const MatmulCanonical canonical = matmulCanonical(a);
    if (canonical.kAxis < 0 || canonical.kAxis >= static_cast<int>(canonical.left.size())) return true;
    addGeometryBelowSources(out, lane, d.matmulProgram.passes, canonical.left, {canonical.kAxis},
                            canonical.left[static_cast<size_t>(canonical.kAxis)], &passOrder, types, nullptr);
    return true;
  }
  const ContractOrder order = dispatchContractOrder(d, expandsForCall, plannerTraitsOf(presentation, lane));
  addStreamedContractSources(out, d.matmulProgram, d.matmul.numParams, order, expandsForCall, reduceExpanded, types);
  return true;
}

// EINSUM (CarriedStageHooks.h admitFamilyStage). WHOLE: a whole-space lane has no carried region, so it declines
// before the plan is read (carriesRegion): declared, no graph. POSITION: a lane without the index bridge declines the
// same way, and a whole-operand sum is planned only for a HOST_CHUNKS fold order (familyStages rejects the plan, for
// every stage, otherwise). Then one stage per plan stage, the lane bound to that stage's own types: a one-operand stage
// asks einsumSumGraph (whether or not it folds contracted labels); any other stage is admitStreamedContract over
// einsumContractProgram with einsumContractOrder, expanded for this call (CONTRACT_EXPANDED_FOR_CALL).
bool exprSourcesOfEinsum(const RowDispatch& d, ProgramLanePresentation presentation,
                         const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  if (presentation == ProgramLanePresentation::WHOLE) return true;
  if (lane.count(ProgramCondition::LANE_INDEX_BRIDGE) == 0) return true;
  std::set<ProgramCondition> held;
  stageConditionsOf(d, held);
  if (held.count(ProgramCondition::EINSUM_WHOLE_OPERAND_SUM) != 0 &&
      lane.count(ProgramCondition::LANE_FOLD_ORDER_HOST_CHUNKS) == 0)
    return true;
  const EinsumPlan plan = carried::einsumPlan(d);
  if (!plan.ok()) return true;
  const bool reduceExpanded = lane.count(ProgramCondition::REDUCE_EXPANDED) != 0;
  const bool expandsForCall = lane.count(ProgramCondition::CONTRACT_EXPANDED_FOR_CALL) != 0;
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  for (size_t s = 0; s < plan.stages.size(); ++s) {
    const EinsumStagePlan& part = plan.stages[s];
    const KernelStage* plannedStage = plannedStageOfPart(planned, static_cast<int>(s));
    if (plannedStage == nullptr) return true;
    const KernelStage& stage = *plannedStage;
    // admitFamilyStage<EINSUM>: `values` = dispatchLaneTypes(d, stage) of this plan stage (familyLaneTypes resolves its
    // storage); the sum graph (admitBoundGraph) and the contraction (bindLaneTypes(lane, values)) are both asked under it.
    const LaneTypes values = dispatchLaneTypes(d, stage);
    if (part.operands.size() == 1) {
      addExprSource(out, einsumSumGraph(), 2, false, values, "admitFamilyStage:einsum-sum");
    } else {
      const MatmulProgram program = carried::einsumContractProgram(d, stage);
      const ContractOrder order =
          carried::einsumContractOrder(d, stage, part, plannerTraitsOf(presentation, lane), expandsForCall);
      addStreamedContractSources(out, program, 0, order, expandsForCall, reduceExpanded, values);
    }
  }
  return true;
}

// TRIANGULAR_SOLVE (CarriedStageHooks.h admitFamilyStage). A whole-space lane, and a streamed lane without the index
// bridge, decline before any graph (carriesRegion). One stage: the substitution step and the diagonal divide, the lane
// bound to the stage's types (floatAccumulatorOf the output storage).
bool exprSourcesOfTriangularSolve(const RowDispatch& d, ProgramLanePresentation presentation,
                                  const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  if (presentation == ProgramLanePresentation::WHOLE) return true;
  if (lane.count(ProgramCondition::LANE_INDEX_BRIDGE) == 0) return true;
  // admitFamilyStage<TRIANGULAR_SOLVE>: `values` = dispatchLaneTypes(d, stage) of the plan's one stage, both graphs through
  // admitBoundGraph.
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  const LaneTypes values = dispatchLaneTypes(d, plannedFrontOf(planned));
  addExprSource(out, triangularSolveStepGraph(), 3, false, values, "admitFamilyStage:substitution-step");
  addExprSource(out, triangularSolveDivideGraph(), 2, false, values, "admitFamilyStage:diagonal-divide");
  return true;
}

// LINALG (CarriedStageHooks.h admitFamilyStage). A whole-space lane, and a streamed lane without the index bridge,
// decline before any graph (carriesRegion); so does a dispatch carried::linalgReason declines (the stage plan, which
// plannedStagesOf answers). One stage, the lane bound to the stage's types (the contract's work type computing, the
// storage type rounding), then every graph linalgGraphUses lists for the op, each through admitBoundGraph with no
// predicate.
bool exprSourcesOfLinalg(const RowDispatch& d, ProgramLanePresentation presentation,
                         const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  if (presentation == ProgramLanePresentation::WHOLE) return true;
  if (lane.count(ProgramCondition::LANE_INDEX_BRIDGE) == 0) return true;
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  const LaneTypes values = dispatchLaneTypes(d, plannedFrontOf(planned));
  const LinalgGeometry geometry = carried::linalgGeometryOf(d);
  const LinalgGraphs graphs = linalgGraphsOf(geometry);
  for (const LinalgGraphUse& use : linalgGraphUses(geometry, graphs))
    addExprSource(out, use.graph, use.inputs, false, values, "admitFamilyStage:linalg-graph");
  return true;
}

// DENSE_RECURRENCE (CarriedStageHooks.h admitFamilyStage): WHOLE needs a lane with a tensorized carried region (every
// program of the kind runs on it: the SRU, LSTM_LAYER, GRU and ELMAN_RNN schedules of DenseRecurrenceTemplates.h);
// POSITION needs the index bridge and declines a runtime-loop ring beyond INT64 (the stage plan). Then every graph
// denseRecurrenceGraphUses lists, with the arguments admission passes it: a gate graph (the seqLen live / advance
// pair) in the INT64 position domain, every other in the stage's types with the use's own scalars (the program's
// cell / state / gate / out scalars).
bool exprSourcesOfDenseRecurrence(const RowDispatch& d, ProgramLanePresentation presentation,
                                  const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  if (presentation == ProgramLanePresentation::WHOLE) {
    if (lane.count(ProgramCondition::LANE_TENSORIZED_CARRIED_REGION) == 0) return true;
  } else {
    if (lane.count(ProgramCondition::LANE_INDEX_BRIDGE) == 0) return true;
    std::set<ProgramCondition> held;
    stageConditionsOf(d, held);
    if (held.count(ProgramCondition::DENSE_RECURRENCE_SCRATCH_EXCEEDS_INT64) != 0) return true;
  }
  // admitFamilyStage<DENSE_RECURRENCE>: `values` = dispatchLaneTypes(d, stage) and `gates` = carried::positionDomain(d,
  // stage) (row nulled, compute INT64, scalars cleared); every use is bound to `use.gate ? gates : values` with its
  // scalars replaced by the use's own (`types.scalars = *use.scalars`), the gate graphs included. `stage` is the plan's
  // one stage.
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  const KernelStage& stage = plannedFrontOf(planned);
  const LaneTypes values = dispatchLaneTypes(d, stage);
  const LaneTypes gates = carried::positionDomain(d, stage);
  const ExprGraph mac = denseRecurrenceMacGraph();
  const ExprGraph add = denseRecurrenceAddGraph();
  const ExprGraph mul = denseRecurrenceMulGraph();
  const ExprGraph round = denseRecurrenceRoundGraph();
  const ExprGraph live = denseRecurrenceLiveGraph();
  const ExprGraph advance = denseRecurrenceAdvanceGraph();
  const std::vector<double> none;
  const bool hasSeqLenMask = d.denseRecurrence.seqLenMaskSrc >= 0;
  for (const DenseRecurrenceGraphUse& use :
       denseRecurrenceGraphUses(d.denseRecurrence.program, mac, add, mul, round, none, d.denseRecurrence.maskSrc >= 0,
                                hasSeqLenMask, &live, &advance)) {
    LaneTypes types = use.gate ? gates : values;
    types.scalars = *use.scalars;
    addExprSource(out, *use.graph, use.inputs, use.predicate, types, "admitFamilyStage:dense-recurrence-graph");
  }
  return true;
}

// ── P3: NORM, LOSS_REDUCTION, ATTENTION, ATTENTION_BP ──────────────────────────────────────────────────────
// What these kinds' admission asks is not stated again here: every graph comes from the builder admission calls (the
// NormProgram / LossReductionProgram / AttentionBpStages the dispatch resolves, attentionHostRowGraphs, the
// attention* builders, contractMulGraph / contractAddGraph / contractStepGraph) and every pass goes through
// addPassSources. A decline that stage planning or a token makes before any graph (a chunked order on a lane
// without LANE_CHUNKED_FOLD, a rejected host row, a token a lane lacks) is not modelled: the token half states
// it, and the harness records such a path as a declined baseline, not as an ask.

// admitNormProgram (KernelTemplates.h), in its order: the prologue (when the program has one), admitPasses over the
// program's passes bound to program.streams streams in the accumulator region the dispatcher binds (a pass
// accumulating apart, layer_norm_bp's MOMENTS, is asked under its own accumulator), the epilogue, then each parameter
// gradient's term. `expanded`: the lane EXPANDs REDUCE. Returns false where admission declines on what the program
// itself fixes (a pass the helper declines, a gradient that takes the shape of no parameter operand).
bool addNormProgramSources(std::vector<ProgramExprSource>& out, const NormProgram& program, int numParams,
                           bool expanded, const LaneTypes& ambient) {
  if (program.hasPrologue())
    addExprSource(out, program.prologue, 1 + numParams, false, ambient, "admitNormProgram:prologue");
  // The NORM dispatcher hands admitNormProgram accumulatorRegion(lane, d, stage) and no position region.
  if (!addPassSources(out, program.passes, program.streams, false, expanded, ambient, nullptr, true)) return false;
  // A windowed program's staged term (lrn_bp): one more graph, over the element, the passes before the staged pass and
  // the parameters, asked between the passes and the epilogue.
  if (program.hasStagedTerm())
    addExprSource(out, program.stagedTerm, 1 + program.stagedPass + numParams, false, ambient,
                  "admitNormProgram:staged-term");
  // A row-statistics program (distillation_kl_loss) stores no element, so it has no epilogue and no parameter gradient:
  // after the passes it asks the gathered row term's index (one input: the label) and term (the label's parameter value,
  // the data element at the gathered class, then every pass), when it gathers, and the rows epilogue over the sums of
  // the statistics rowFolds names.
  if (program.hasRowFolds()) {
    if (program.hasGather()) {
      addExprSource(out, program.gatherIndex, 1, false, ambient, "admitNormProgram:gather-index");
      addExprSource(out, program.gatherTerm, 2 + static_cast<int>(program.passes.size()), false, ambient,
                    "admitNormProgram:gather-term");
    }
    addExprSource(out, program.rowsEpilogue, static_cast<int>(program.rowFolds.size()), false, ambient,
                  "admitNormProgram:rows-epilogue");
    return true;
  }
  // The element, every pass, every parameter and a program's position input (NormProgram::positionInput).
  const int inputs = 1 + static_cast<int>(program.passes.size()) + numParams + (program.positionInput ? 1 : 0);
  addExprSource(out, program.epilogue, inputs, false, ambient, "admitNormProgram:epilogue");
  for (const NormParamOutput& output : program.paramOutputs) {
    if (output.like < 0 || output.like >= numParams) return false;
    addExprSource(out, output.term, inputs, false, ambient, "admitNormProgram:parameter-gradient");
  }
  return true;
}

// admitNorm's admitNormTokenExpansions (KernelTemplates.h), asked right after a whole-space branch's token check and
// before admitNormProgram, in its order. On a lane whose TREE_FOLD token is EXPAND (TREE_FOLD_EXPANDED): every fold the
// lowering runs through the central walk -- a windowed program's serial window fold, or a row-statistics program's class
// fold per pass through the row's declared tree (nativeNormOrder) and, for the loss, its rows fold through the loss
// block's (nativeNormRowsOrder) -- asks kernel_templates::treeFoldWalkRejection's step, merge and finalize of the
// presented fold pass (two inputs each, in the row's types) after the fold's own checks (treeFoldExpansionRejection, a
// pass that is not a plain monoid fold from its identity, the declared orders). On a lane whose GATHER_ROW is EXPAND
// (GATHER_ROW_EXPANDED): the slot pick's predicate (gatherRowHoldsGraph, two inputs) after the span rule over the padded
// class axis. On a lane whose CLASS_POSITION is EXPAND (CLASS_POSITION_EXPANDED): only the span rule, no graph. False
// when one of those checks declines: admission asks nothing after it.
bool addNormTokenExpansionSources(std::vector<ProgramExprSource>& out, const std::set<ProgramCondition>& lane,
                                  const NormContract& contract, const NormProgram& program, const LaneTypes& ambient) {
  const bool foldExpands = lane.count(ProgramCondition::TREE_FOLD_EXPANDED) != 0;
  const DataType accType = contract.accumulatorType;
  const auto addFold = [&](ReduceMonoid monoid, int lanes, int group, const char* site) {
    if (!kernel_templates::treeFoldExpansionRejection(monoid, lanes, group, accType, ambient.compute).empty())
      return false;
    const ReducePass pass = kernel_templates::presentedFoldPass(monoid);
    const auto graphs = kernel_templates::passGraphsPerSlotOf(pass);
    addExprSource(out, graphs.at(0).step, 2, false, ambient, site);
    addExprSource(out, graphs.at(0).merge, 2, false, ambient, site);
    addExprSource(out, pass.finalize, 2, false, ambient, site);
    return true;
  };
  if (program.windowed) {
    if (!foldExpands) return true;
    const LongType taps = contract.windowBefore() + contract.windowAfter() + 1;
    return addFold(ReduceMonoid::SUM, 1, static_cast<int>(taps), "admitNormTokenExpansions:window-fold");
  }
  if (!program.hasRowFolds() && !program.positionInput) return true;
  if (foldExpands) {
    ReduceOrder classOrder;
    if (!nativeNormOrder(contract, classOrder).empty()) return false;
    for (const ReducePass& pass : program.passes) {
      if (!pass.extras.empty() || pass.nanFirst || pass.start != reduceMonoidIdentity(pass.monoid)) return false;
      if (!addFold(pass.monoid, classOrder.lanes, classOrder.group, "admitNormTokenExpansions:class-fold")) return false;
    }
    if (program.hasRowFolds()) {
      ReduceOrder rowsOrder;
      if (!nativeNormRowsOrder(contract, rowsOrder).empty()) return false;
      if (!addFold(ReduceMonoid::SUM, rowsOrder.lanes, rowsOrder.group, "admitNormTokenExpansions:rows-fold"))
        return false;
    }
  }
  const LongType classes = contract.inputShape.empty() ? 1 : contract.inputShape.back();
  if (program.hasGather() && lane.count(ProgramCondition::GATHER_ROW_EXPANDED) != 0) {
    const LongType width = kernel_templates::expandedPresentedExtent(classes);
    if (width < 1 || !positionSpanRejection(ambient.compute, 0, width - 1).empty()) return false;
    addExprSource(out, kernel_templates::gatherRowHoldsGraph(), 2, true, ambient, "admitNormTokenExpansions:gather-holds");
  }
  if (program.positionInput && lane.count(ProgramCondition::CLASS_POSITION_EXPANDED) != 0) {
    if (classes < 1 || !positionSpanRejection(ambient.compute, 0, classes - 1).empty()) return false;
  }
  return true;
}

// NORM. The program admission resolves (normProgramOf over the contract's row); a contract, program, index pass or
// stream count admitNormProgram declines is a declared empty list.
//  WHOLE (admitNorm): admitNormProgram; then, when the program's gradient count matches the contract's, each
//   gradient whose normParamSumAxes is not empty folds through admitPresentedFold(SUM): an expanding lane (REDUCE_EXPANDED)
//   asks the SUM pass's graphs through admitPasses, an emitted REDUCE asks none.
//  POSITION (normStagesOf: the main stage, then one stage per parameter gradient summing more than one term; each
//   lane must EXPAND REDUCE): admitStreamedNormPasses asks admitNormProgram (and the one-term sum's graph when the
//   main stage writes a gradient), and every admitStreamedNormParamOutput asks admitNormProgram again and then
//   admitPasses({termSumPass()}). A program whose gradient count differs from the contract's has no stage plan.
//   WHOLE also asks the one-term sum's graph for each gradient with nothing to sum (admitNorm).
bool exprSourcesOfNorm(const RowDispatch& d, ProgramLanePresentation presentation,
                       const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  const NormContract& contract = d.norm;
  if (!contract.supported() || contract.row == nullptr) return true;
  const int numParams = static_cast<int>(contract.params.size());
  const NormProgram program = normProgramOf(*contract.row, numParams);
  if (!program.ok()) return true;
  for (const ReducePass& pass : program.passes)
    if (reduceMonoidIsIndex(pass.monoid)) return true;
  if (program.streams < 1 || program.streams > 1 + numParams) return true;
  // A windowed normalization (lrn, lrn_bp): a whole-space lane that is not LANE_WHOLE_SPACE_NORM_READY declines it
  // before any graph (admitNorm), and a streamed lane without the exact scalar index/value bridge declines before any
  // graph too (admitNormWindowStage). A READY whole-space lane asks the graphs of the rest of admitNorm, the WHOLE
  // branch below. A streamed lane with the bridge asks admitNormProgram once per window stage, under the one
  // accumulator type dispatchLaneTypes binds both in: the main stage below states it.
  const bool wholeReady = lane.count(ProgramCondition::LANE_WHOLE_SPACE_NORM_READY) != 0;
  if (program.windowed && (presentation == ProgramLanePresentation::WHOLE
                               ? !wholeReady
                               : lane.count(ProgramCondition::LANE_INDEX_BRIDGE) == 0))
    return true;
  // A row-statistics normalization (distillation_kl_loss and its gradient): a whole-space lane that is not READY
  // declines it before any graph (admitNorm); a READY one asks the WHOLE branch's graphs below. A streamed lane asks
  // admitNormProgram once, for the statistics stage, and then -- for the loss -- the rows fold's one-term SUM: the main
  // stage and the rows stage below (the gradient is the one row stage, its teacher gradient stored as it is). The index
  // bridge is asked after all of those, so a lane without it still asked them.
  if ((program.hasRowFolds() || program.positionInput) && presentation == ProgramLanePresentation::WHOLE &&
      !wholeReady)
    return true;
  const bool expanded = lane.count(ProgramCondition::REDUCE_EXPANDED) != 0;
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  if (presentation == ProgramLanePresentation::WHOLE) {
    // One stage (a whole-space plan's): admitNorm runs under the dispatcher's dispatchLaneTypes(d, stage) and its
    // accumulator region.
    const LaneTypes ambient = dispatchLaneTypes(d, plannedFrontOf(planned));
    // admitNorm's whole-space branches ask the EXPANDed norm tokens' compositions first (admitNormTokenExpansions).
    if (!addNormTokenExpansionSources(out, lane, contract, program, ambient)) return true;
    if (!addNormProgramSources(out, program, numParams, expanded, ambient)) return true;
    // admitNorm after admitNormProgram: a hidden output with no prologue declines, then admitGeometry's lane overload over
    // the main passes (the presented input shape, the normalized axes, the dispatched main-pass order: none when
    // dispatchFoldOrder declines; no position region, a normalization pass is no position carrier), in the lane's own types.
    if (contract.hiddenSlot >= 0 && !program.hasPrologue()) return true;
    ReduceOrder mainOrder;
    const bool ordered =
        dispatchFoldOrder(d, plannerTraitsOf(presentation, lane), plannedFrontOf(planned), mainOrder).empty();
    addGeometryBelowSources(out, lane, program.passes, contract.inputShape, contract.axes, contract.count,
                            ordered ? &mainOrder : nullptr, ambient, nullptr);
    if (contract.paramOutputTypes.size() != program.paramOutputs.size()) return true;
    // admitNorm: a gradient with nothing to sum is the one-term sum's graph, on every lane.
    for (const NormParamOutput& output : program.paramOutputs)
      if (normParamSumAxes(contract, output.like).empty())
        addExprSource(out, kernel_templates::oneTermSumGraph(), 1, false, ambient, "admitNorm:one-term-sum");
    if (!expanded) return true;
    for (const NormParamOutput& output : program.paramOutputs) {
      const std::vector<int> sumAxes = normParamSumAxes(contract, output.like);
      if (sumAxes.empty()) continue;  // the one-term sum: its source is stated below, before the expanded gate
      // admitPresentedFold(SUM): its admitPasses, then (the fold being expanded) its admitGeometry.
      if (addPassSources(out, {presentedFoldPassOf(ReduceMonoid::SUM)}, 1, false, true, ambient, nullptr))
        addPresentedFoldBelowSource(out, lane, contract.inputShape, sumAxes, ambient);
    }
    return true;
  }
  if (!expanded) return true;
  if (contract.paramOutputTypes.size() != program.paramOutputs.size()) return true;
  // normStagesOf (RowDispatchStages.cpp): the main stage is part 0 when some parameter gradient sums more than one term
  // (part -1 otherwise), each such gradient k is part 1 + k; dispatchLaneTypes of a gradient stage takes that
  // gradient's output type as its storage. A gradient summing one term (normParamWrittenByRowStage) is written by the
  // main stage through the one-term sum's graph (admitStreamedNormPasses), under the main stage's types.
  const KernelStage* mainStage = plannedStageOfPart(planned, planned.staged ? 0 : -1);
  if (mainStage == nullptr) return true;
  const LaneTypes main = dispatchLaneTypes(d, *mainStage);
  if (!addNormProgramSources(out, program, numParams, true, main)) return true;
  // The rows fold of a row-statistics loss (normStagesOf's part 1): admitNormRowStatistics asks the one-term
  // SUM of the fold over the rows after the program's graphs, in the rows stage's own types. Its gradient has no
  // second stage: its teacher gradient is the main stage's, stored as it is (NormParamOutput::direct), so the
  // one-term sum below is never asked for it.
  if (program.hasRowFolds()) {
    const KernelStage* rowsStage = plannedStageOfPart(planned, 1);
    if (rowsStage == nullptr) return true;
    addPassSources(out, {kernel_templates::termSumPass()}, 1, false, true, dispatchLaneTypes(d, *rowsStage), nullptr);
    return true;
  }
  for (size_t gradient = 0; gradient < contract.paramOutputTypes.size(); ++gradient)
    if (normParamWrittenByRowStage(contract, program, gradient) && !program.paramOutputs[gradient].direct) {
      addExprSource(out, kernel_templates::oneTermSumGraph(), 1, false, main, "admitStreamedNormPasses:one-term-sum");
      break;
    }
  for (size_t gradient = 0; gradient < contract.paramOutputTypes.size(); ++gradient) {
    if (normParamWrittenByRowStage(contract, program, gradient)) continue;
    const KernelStage* gradientStage = plannedStageOfPart(planned, 1 + static_cast<int>(gradient));
    if (gradientStage == nullptr) return true;
    const LaneTypes stageTypes = dispatchLaneTypes(d, *gradientStage);
    if (!addNormProgramSources(out, program, numParams, true, stageTypes)) return true;
    addPassSources(out, {kernel_templates::termSumPass()}, 1, false, true, stageTypes, nullptr);
  }
  return true;
}

// LOSS_REDUCTION (LossStageHooks.h admitFamilyStage). Every stage of both presentations runs the same preamble, in
// this order: admitPasses over the loss program's passes (two streams, the lane bound to d.loss.accumulatorType, no
// accumulator region), then for each output the per-element loss graph (lossElementGraphFor over the row's authored
// element program, two inputs) and the output's epilogue (two inputs plus one per pass). The preamble is stated once:
// the number of stages a POSITION lane plans depends on its fold order, and the check compares op sets. WHOLE
// (a whole-space lane) then asks admitPasses({termSumPass()}) for every output summed down to the weights shape; a
// POSITION lane folds those outputs through admitLossBroadcastSegmentFold and the passes through
// admitStreamedLossReduction, which ask tokens only.
bool exprSourcesOfLoss(const RowDispatch& d, ProgramLanePresentation presentation,
                       const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  if (!d.loss.supported() || !d.lossProgram.ok() || d.loss.row == nullptr) return true;
  const bool expanded = lane.count(ProgramCondition::REDUCE_EXPANDED) != 0;
  const auto element = d.loss.row->lossReductionAuthored.build();
  // The preamble of admitFamilyStage<LOSS_REDUCTION> under `stageTypes` (= dispatchLaneTypes(d, stage) of the stage it
  // runs in): admitPasses with no position and no accumulator region, then each output's element graph and epilogue.
  // A whole-space lane (one stage) rebinds loss_stage::outputTypes(d, stage, k) around output k's two graphs; a
  // streamed lane's stage already carries its own types.
  const bool whole = presentation == ProgramLanePresentation::WHOLE;
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  // False where admission declines inside the preamble (a pass admitPasses declines), so nothing after it is asked.
  const auto preamble = [&](const KernelStage& stage) {
    const LaneTypes stageTypes = dispatchLaneTypes(d, stage);
    if (!d.lossProgram.passes.empty() &&
        !addPassSources(out, d.lossProgram.passes, 2, false, expanded, stageTypes, nullptr))
      return false;
    for (size_t k = 0; k < d.lossProgram.outputs.size(); ++k) {
      const LossReductionOutput& output = d.lossProgram.outputs[k];
      const LaneTypes outputTypes = whole || !d.loss.fp8BodyOutputs.empty()
                                        ? loss_stage::outputTypes(d, stage, k) : stageTypes;
      addExprSource(out, loss_stage::outputElementGraph(d, element, k, output.elementKind), 2, false, outputTypes,
                    "admitFamilyStage:LOSS-element");
      addExprSource(out, output.epilogue, 2 + static_cast<int>(d.lossProgram.passes.size()), false, outputTypes,
                    "admitFamilyStage:LOSS-epilogue");
    }
    return true;
  };
  if (whole) {
    // A whole-space lane plans one stage (familyStages, LossStageHooks.h).
    const KernelStage& wholeStage = plannedFrontOf(planned);
    if (!preamble(wholeStage)) return true;
    // The sums come after every output restored dispatchLaneTypes(d, stage), and after admitGeometry's lane overload over
    // the passes (the presented data shape, loss_stage::axesOf, the whole-row order loss_stage::orderOf), asked in the
    // restored types.
    const LaneTypes restored = dispatchLaneTypes(d, wholeStage);
    if (!d.lossProgram.passes.empty()) {
      const ReduceOrder order = loss_stage::orderOf(d, plannerTraitsOf(presentation, lane));
      addGeometryBelowSources(out, lane, d.lossProgram.passes, d.loss.dataShape, loss_stage::axesOf(d), d.loss.count,
                              &order, restored, nullptr);
    }
    for (const LossReductionOutput& output : d.lossProgram.outputs)
      if (output.sumsToWeightsShape)
        addPassSources(out, {kernel_templates::termSumPass()}, 1, false, expanded, restored, nullptr);
    return true;
  }
  // familyStages (LossStageHooks.h): the pass-fold stage is part 0 and output i's stage is part 1 + i; the preamble is
  // asked in every one of them under that stage's own types (the fold stage's order only splits it into several stages
  // of the same part: the first of each part is bound). The harness compares op sets, so a stage count the lane's fold
  // order changes is not modelled. familyStages plans the part-0 stage only when the program has passes
  // (appendFoldStages runs under `count != 0`); a pass-less program (e.g. reduction mode NONE) plans the output stages
  // alone, and each of them still runs the preamble.
  if (!d.lossProgram.passes.empty()) {
    const KernelStage* foldStage = plannedStageOfPart(planned, 0);
    if (foldStage == nullptr) return true;
    preamble(*foldStage);
  }
  for (size_t k = 0; k < d.lossProgram.outputs.size(); ++k) {
    const KernelStage* outputStage = plannedStageOfPart(planned, 1 + static_cast<int>(k));
    if (outputStage == nullptr) return true;
    preamble(*outputStage);
  }
  return true;
}

// admitStreamedContract over a staged attention step's CONTRACT (attention_bp_stage::contractProgram): the program's
// epilogue (admitContractProgram / admitContractProgramGraphs; the step program has no left prologue and no pass), then,
// when the lane expands CONTRACT for the call (CONTRACT_EXPANDED_FOR_CALL), the tile product and, for the one-position
// tile an expanded order always has, the K step the order's tuple calls for, and always the tile accumulate. A program
// that has a left prologue or a pass is not the one this transcribes: false (undeclared).
bool addContractStepSources(std::vector<ProgramExprSource>& out, const AttentionBpStep& step, bool expand,
                            const LaneTypes& types, const LaneTableTraits& traits) {
  const MatmulProgram program = attention_bp_stage::contractProgram(step);
  if (!program.ok()) return true;
  if (program.hasLeftPrologue() || !program.passes.empty()) return false;
  addExprSource(out, program.epilogue, 1 + program.epiloguePassInputs() + program.extraAccumulators, false, types,
                "admitStreamedContract:epilogue");
  if (expand) {
    const ContractOrder order = attention_bp_stage::contractOrder(step, traits, true);
    addExprSource(out, contractMulGraph(), 2, false, types, "admitStreamedContract:tile-product");
    if (order.tile == 1) {
      if (!contractStepRejection(order).empty()) return true;
      addExprSource(out, contractStepGraph(order), 3, false, types, "admitStreamedContract:tile-step");
    }
  }
  addExprSource(out, contractAddGraph(), 2, false, types, "admitStreamedContract:tile-accumulate");
  return true;
}

// attention_bp_stage::admitStagedProgram for every step of `program`, in step order (stage s is step s), the lane
// bound to that stage's own compute type: the step's body (one input for a CONTRACT, else one per read plus one for a
// predicate), each non-empty operand map (under the accumulator of the read's own storage when the map runs before the
// cast), the exclusion predicate in the INT64 index region (two inputs, a predicate), then the CONTRACT or the REDUCE
// the step is (admitPasses over the step's one pass, no order, no region).
bool addStagedProgramSources(std::vector<ProgramExprSource>& out, const RowDispatch& d, const AttentionBpStages& program,
                             const std::set<ProgramCondition>& lane, const LaneTableTraits& traits) {
  const bool expanded = lane.count(ProgramCondition::REDUCE_EXPANDED) != 0;
  const bool contractExpanded = lane.count(ProgramCondition::CONTRACT_EXPANDED_FOR_CALL) != 0;
  for (size_t s = 0; s < program.steps.size() && s < program.schedule.stages.size(); ++s) {
    const AttentionBpStep& step = program.steps[s];
    // admitStagedProgram: every graph under the stage's own dispatchLaneTypes(d, program.schedule.stages[s]), except the
    // operand map that runs before its cast (the stage's types with compute = the read's accumulator and storage = the
    // read's own storage) and the exclusion predicate (the INT64 index region: row nulled, compute = storage = INT64).
    const LaneTypes stageTypes = dispatchLaneTypes(d, program.schedule.stages[s]);
    const bool contract = step.math.primitive == TensorOp::CONTRACT;
    addExprSource(out, step.math.body,
                  contract ? 1 : static_cast<int>(step.reads.size()) + (step.predicate.empty() ? 0 : 1), false,
                  stageTypes, "admitStagedProgram:body");
    for (size_t i = 0; i < step.math.operandMaps.size(); ++i) {
      if (step.math.operandMaps[i].empty()) continue;
      LaneTypes domain = stageTypes;
      if (i < step.math.operandMapBeforeCast.size() && step.math.operandMapBeforeCast[i]) {
        const AttentionBpRead& read = step.reads.at(i);
        const DataType source = read.caller ? d.slot.inputs.at(static_cast<size_t>(read.stream)).type : read.storage;
        domain.compute = floatAccumulatorOf(source, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
        domain.storage = source;
      }
      addExprSource(out, step.math.operandMaps[i], 1, false, domain, "admitStagedProgram:operand-map");
    }
    if (!step.predicate.empty())
      addExprSource(out, step.predicate, 2, true, attentionIndexTypesOf(stageTypes), "admitStagedProgram:predicate");
    if (contract) {
      if (!addContractStepSources(out, step, contractExpanded, stageTypes, traits)) return false;
    } else if (step.math.primitive == TensorOp::REDUCE) {
      if (!addPassSources(out, {attention_bp_stage::passOf(step)}, static_cast<int>(step.reads.size()), false, expanded,
                          stageTypes, nullptr))
        return true;
    }
  }
  return true;
}

// The graphs of admitAttentionCacheWriteStage (one stage per cache: key, then value). The index and bound graphs are
// asked in the INT64 index region (attentionIndexTypesOf(compute): admitGraphsInIndexRegion, the region
// emitAttentionCacheWriteRows binds around them); the select graph under the stage's own binding `compute` (the full
// LaneTypes bindLaneTypes(lane, dispatchLaneTypes(d, stage)) makes).
// A key stage whose dispatch claims the kernel status record (`claimsWindow`) asks the window's refusal and start too.
void addAttentionCacheWriteSources(std::vector<ProgramExprSource>& out, const AttentionContract& c,
                                   const LaneTypes& compute, bool claimsWindow) {
  addExprSource(out, attention_family::attentionCacheWriteIndexGraph(c), 1, false, attentionIndexTypesOf(compute),
                "admitAttentionCacheWriteStage:index");
  addExprSource(out, attention_family::attentionCacheWriteBoundGraph(c), 1, true, attentionIndexTypesOf(compute),
                "admitAttentionCacheWriteStage:bound");
  addExprSource(out, attention_family::attentionCacheWriteSelectGraph(c), 3, false, compute,
                "admitAttentionCacheWriteStage:select");
  if (!claimsWindow) return;
  addExprSource(out, attention_family::attentionCacheWindowRefusedGraph(c), 1, true, attentionIndexTypesOf(compute),
                "admitAttentionCacheWriteStage:window-refused");
  addExprSource(out, attention_family::attentionCacheWindowStartGraph(c), 1, false, attentionIndexTypesOf(compute),
                "admitAttentionCacheWriteStage:window-start");
}

// admitFamilyStage<ATTENTION>'s HOST_CHUNKS primary stage: the host row program's graphs (the bias graph only when the
// row has a bias, the masked score only for a guarded cache row: gguf and causal) and, for that cache row, the key
// exclusion predicate in the INT64 index region (attentionIndexTypesOf(compute)). `compute` is the stage's own binding,
// the full LaneTypes of dispatchLaneTypes(d, stage).
void addAttentionHostRowSources(std::vector<ProgramExprSource>& out, const AttentionContract& c,
                                const LaneTypes& compute) {
  const attention_family::AttentionHostRowGraphs g = attention_family::attentionHostRowGraphs(c);
  // The written-prefix cap applies to every in-place cache call, causal or not (FlashAttentionHelper.cpp:172-175).
  const bool guardedCache = c.gguf;
  addExprSource(out, g.dotStep, 3, false, compute, "admitFamilyStage:ATTENTION-host-dot-step");
  addExprSource(out, g.dotJoin, g.dotLanes, false, compute, "admitFamilyStage:ATTENTION-host-dot-join");
  addExprSource(out, g.scaled, 1, false, compute, "admitFamilyStage:ATTENTION-host-scaled-dot");
  if (c.hasBias) addExprSource(out, g.biased, 2, false, compute, "admitFamilyStage:ATTENTION-host-bias");
  addExprSource(out, g.rowMax, 2, false, compute, "admitFamilyStage:ATTENTION-host-row-max");
  addExprSource(out, g.weight, 2, false, compute, "admitFamilyStage:ATTENTION-host-weight");
  addExprSource(out, g.massStep, 2, false, compute, "admitFamilyStage:ATTENTION-host-mass");
  addExprSource(out, g.numerator, 1, false, compute, "admitFamilyStage:ATTENTION-host-numerator");
  addExprSource(out, g.inverseMass, 1, false, compute, "admitFamilyStage:ATTENTION-host-inverse-mass");
  addExprSource(out, g.outputScale, 1, false, compute, "admitFamilyStage:ATTENTION-host-output-scale");
  addExprSource(out, g.product, 2, false, compute, "admitFamilyStage:ATTENTION-host-output");
  if (guardedCache) {
    addExprSource(out, g.masked, 2, false, compute, "admitFamilyStage:ATTENTION-host-masked");
    addExprSource(out, attention_family::attentionKeyExcludedGraph(c), 2, true, attentionIndexTypesOf(compute),
                  "admitFamilyStage:ATTENTION-host-key-exclusion");
  }
}

// admitFamilyStage<ATTENTION>'s device-block primary stage, in its order: the lane must EXPAND REDUCE and resolve one
// power-of-two block (else the stage declines before any graph: false); admitPasses over the two mass passes when the
// P@V walk is sequential, else over the one ONLINE_SOFTMAX pass (1 + tileFeatures streams) and one finalize graph per
// tile feature; the score graphs (the bias when the row has one, the masked score when it is causal or windowed); the
// sequential walk's weight / inverse mass / product; the key exclusion predicate in the INT64 region for a bounded row;
// and, for a split past / current KV buffer, the segment predicate in the INT64 region and the per-element pick.
bool addAttentionDeviceBlockSources(std::vector<ProgramExprSource>& out, const RowDispatch& d,
                                    const std::set<ProgramCondition>& lane, const LaneTypes& compute) {
  const AttentionContract& c = d.attention;
  if (lane.count(ProgramCondition::REDUCE_EXPANDED) == 0) return false;
  const attention_family::AttentionHostRowOperands operands = attention_family::attentionHostRowOperands(d);
  if (!operands.ok()) return false;
  const DataType computeType = operands.type;
  const int splitK =
      attention_family::attentionSplitKCount(d, plannerTraitsOf(ProgramLanePresentation::POSITION, lane));
  const ReduceOrder order = splitK > 1 ? attention_family::attentionSplitKOrder(d)
                                       : attention_family::attentionDeviceFoldOrderFor(d, computeType);
  if (!kernel_templates::powerOfTwo(order.lanes) || !kernel_templates::powerOfTwo(order.group)) return false;
  if (order.chunks > 1 || order.blocks > 1) return false;
  const bool normalized = attentionNormalizeBeforePv(computeType);
  const bool sequential = attention_family::attentionDevicePvSequential(d, computeType);
  const LongType tileWidth =
      std::max<LongType>(1, attention_family::attentionDeviceFeatureTileWidth(d, order, computeType));
  const LongType tileFeatures = std::min<LongType>(tileWidth, c.valueDim);
  if (sequential || splitK > 1) {
    // admitFamilyStage<ATTENTION> hands admitPasses neither a position nor an accumulator region.
    if (!addPassSources(out, attention_family::attentionDeviceMassPasses(), 1, false, true, compute, nullptr))
      return false;
  } else {
    const ReducePass pass = attention_family::attentionDevicePass(tileFeatures, normalized);
    if (!addPassSources(out, {pass}, static_cast<int>(1 + tileFeatures), false, true, compute, nullptr)) return false;
    for (LongType f = 0; f < tileFeatures; ++f)
      addExprSource(out, attention_family::attentionDeviceFinalize(f, normalized),
                    2 + static_cast<int>(pass.extras.size()), false, compute, "admitFamilyStage:ATTENTION-finalize");
  }
  // An in-place cache call (c.gguf) is bounded whatever its mask: native caps it at the written prefix.
  const bool bounded = c.causal || c.window > 0 || c.gguf;
  const bool splitBounded = splitK > 1 && (bounded || (c.seqK % splitK != 0));
  const attention_family::AttentionHostRowGraphs g = attention_family::attentionHostRowGraphs(c);
  addExprSource(out, g.dotStep, 3, false, compute, "admitFamilyStage:ATTENTION-device-dot-step");
  addExprSource(out, g.dotJoin, g.dotLanes, false, compute, "admitFamilyStage:ATTENTION-device-dot-join");
  addExprSource(out, g.scaled, 1, false, compute, "admitFamilyStage:ATTENTION-device-scaled-dot");
  if (c.hasBias || c.valueMaskSrc >= 0) addExprSource(out, g.biased, 2, false, compute, "admitFamilyStage:ATTENTION-device-bias");
  if (c.valueMaskSrc >= 0)
    addExprSource(out, attention_family::attentionValueMaskExclusionGraph(), 1, false, compute,
                  "admitFamilyStage:ATTENTION-device-value-mask");
  if (c.queryMaskSrc >= 0 && !sequential && splitK <= 1)
    addExprSource(out, g.product, 2, false, compute, "admitFamilyStage:ATTENTION-device-query-mask");
  if (splitK > 1 ? splitBounded : bounded)
    addExprSource(out, g.masked, 2, false, compute, "admitFamilyStage:ATTENTION-device-masked-score");
  if (sequential || splitK > 1) {
    addExprSource(out, g.weight, 2, false, compute, "admitFamilyStage:ATTENTION-device-weight");
    addExprSource(out, g.inverseMass, 1, false, compute, "admitFamilyStage:ATTENTION-device-inverse-mass");
    addExprSource(out, g.product, 2, false, compute, "admitFamilyStage:ATTENTION-device-product");
  }
  if (splitK > 1) {
    if (splitBounded) {
      addExprSource(out, attention_family::attentionSplitKeyExcludedGraph(c), 3, true, attentionIndexTypesOf(compute),
                    "admitFamilyStage:ATTENTION-splitk-key-exclusion");
      addExprSource(out, attention_family::attentionSplitKeyIncludedGraph(c), 3, true, attentionIndexTypesOf(compute),
                    "admitFamilyStage:ATTENTION-splitk-key-inclusion");
    }
  } else if (bounded) {
    addExprSource(out, attention_family::attentionKeyExcludedGraph(c), 2, true, attentionIndexTypesOf(compute),
                  "admitFamilyStage:ATTENTION-device-key-exclusion");
    addExprSource(out, attention_family::attentionKeyIncludedGraph(c), 2, true, attentionIndexTypesOf(compute),
                  "admitFamilyStage:ATTENTION-device-key-inclusion");
  }
  if (attention_family::attentionKeysSplit(c)) {
    addExprSource(out, attention_family::attentionKeyFromPastGraph(c.pastSeq), 1, true, attentionIndexTypesOf(compute),
                  "admitFamilyStage:ATTENTION-device-past-key-source");
    addExprSource(out, attention_family::attentionCacheWriteSelectGraph(c), 3, false, compute,
                  "admitFamilyStage:ATTENTION-device-past-pick");
  }
  return true;
}

// admitAttentionScoresStage (the attentionScores / attentionLogits aux stage, on every lane that admits the primary
// stage): the host row graphs it walks (the bias only for a biased row; the masked score only for a causal or windowed
// row, the one emitAttentionScoresRows builds) and, for that bounded row, the key exclusion predicate in the INT64
// region.
void addAttentionScoresStageSources(std::vector<ProgramExprSource>& out, const AttentionContract& c,
                                    const LaneTypes& compute) {
  const attention_family::AttentionHostRowGraphs g = attention_family::attentionHostRowGraphs(c);
  addExprSource(out, g.dotStep, 3, false, compute, "admitAttentionScoresStage:dot-step");
  addExprSource(out, g.dotJoin, g.dotLanes, false, compute, "admitAttentionScoresStage:dot-join");
  addExprSource(out, g.scaled, 1, false, compute, "admitAttentionScoresStage:scaled-dot");
  if (c.hasBias || c.valueMaskSrc >= 0) addExprSource(out, g.biased, 2, false, compute, "admitAttentionScoresStage:bias");
  if (c.valueMaskSrc >= 0)
    addExprSource(out, attention_family::attentionValueMaskExclusionGraph(), 1, false, compute,
                  "admitAttentionScoresStage:value-mask");
  addExprSource(out, g.rowMax, 2, false, compute, "admitAttentionScoresStage:row-max");
  addExprSource(out, g.weight, 2, false, compute, "admitAttentionScoresStage:weight");
  addExprSource(out, g.massStep, 2, false, compute, "admitAttentionScoresStage:mass");
  addExprSource(out, g.inverseMass, 1, false, compute, "admitAttentionScoresStage:inverse-mass");
  addExprSource(out, g.product, 2, false, compute, "admitAttentionScoresStage:probability");
  if (c.causal || c.window > 0) {
    addExprSource(out, g.masked, 2, false, compute, "admitAttentionScoresStage:masked");
    addExprSource(out, attention_family::attentionKeyExcludedGraph(c), 2, true, attentionIndexTypesOf(compute),
                  "admitAttentionScoresStage:key-exclusion");
  }
}

// ATTENTION WHOLE: attention_whole::admit (AttentionWholeTemplates.h), in its own order, every graph in the stage's types
// `ambient` unless noted: the host row program's scalar graphs the composition maps (scaled dot, weight, inverse mass,
// numerator, output scale, product; the bias graph of a biased row, the masked score of a bounded row, the past / current
// pick of a split buffer, the written / existing pick of an in-place cache); admitGeometry's BELOW mask and admitPasses
// over the two mass passes along the key axis in the trivial sequential order; then, for a bounded, split-buffer,
// wide-bias or in-place-cache row, the coordinates in the INT64 region (attentionIndexTypesOf): the affine graph of each
// admitOffset (only when the lane EXPANDs OFFSET), the key exclusion predicate (three inputs on a cache row: its position
// is a grid), for a split buffer the past / current index graphs of each feature width and the past-row predicate, for a
// wide bias the flat-position graph of its leading columns, and for an in-place cache the window-row index graph of each
// feature width and the window-hit predicate (and, for a dispatch that claims the kernel status record, the
// window-refused predicate writeCache's claim maps). A row planOf declines, and a row whose CONTRACT the lane expands (the
// contraction check precedes every graph), asks none.
bool addAttentionWholeSources(std::vector<ProgramExprSource>& out, const RowDispatch& d,
                              const std::set<ProgramCondition>& lane, const LaneTypes& ambient) {
  const attention_whole::Plan p = attention_whole::planOf(d);
  if (!p.ok()) return true;
  if (lane.count(ProgramCondition::CONTRACT_EXPANDED_FOR_CALL) != 0) return true;
  const attention_whole::Graphs graphs = attention_whole::graphsOf(d, p);
  if (graphs.staged) {
    // A projected / channel-first row: the staged native-mirror program's own steps (attention_whole::Graphs).
    if (!graphs.stagedScale.empty())
      addExprSource(out, graphs.stagedScale, 1, false, ambient, "attention_whole::admit:staged-scale");
    addExprSource(out, graphs.stagedExponential, 2, false, ambient, "attention_whole::admit:staged-exponential");
    addExprSource(out, graphs.stagedProbability, 2, false, ambient, "attention_whole::admit:staged-probability");
  } else {
    addExprSource(out, graphs.g.scaled, 1, false, ambient, "attention_whole::admit:scaled-dot");
    addExprSource(out, graphs.g.weight, 2, false, ambient, "attention_whole::admit:weight");
    addExprSource(out, graphs.g.inverseMass, 1, false, ambient, "attention_whole::admit:inverse-mass");
    addExprSource(out, graphs.g.numerator, 1, false, ambient, "attention_whole::admit:numerator");
    addExprSource(out, graphs.g.outputScale, 1, false, ambient, "attention_whole::admit:output-scale");
    addExprSource(out, graphs.g.product, 2, false, ambient, "attention_whole::admit:output");
    if (!graphs.finiteFallback.empty())
      addExprSource(out, graphs.finiteFallback, 2, false, ambient, "attention_whole::admit:finite-fallback");
  }
  if (p.bias >= 0) addExprSource(out, graphs.g.biased, 2, false, ambient, "attention_whole::admit:bias");
  if (p.valueMask >= 0) {
    addExprSource(out, graphs.valueMaskExclusion, 1, false, ambient, "attention_whole::admit:value-mask-exclusion");
    if (p.bias < 0) addExprSource(out, graphs.g.biased, 2, false, ambient, "attention_whole::admit:bias");
  }
  if (p.queryMask >= 0 && graphs.staged) addExprSource(out, graphs.g.product, 2, false, ambient, "attention_whole::admit:output");
  if (p.bounded) addExprSource(out, graphs.g.masked, 2, false, ambient, "attention_whole::admit:masked-score");
  if (p.dual) addExprSource(out, graphs.pick, 3, false, ambient, "attention_whole::admit:past-current-pick");
  if (p.cacheWrite) addExprSource(out, graphs.pick, 3, false, ambient, "attention_whole::admit:cache-write-pick");
  addGeometryBelowSources(out, lane, graphs.passes, p.scoresShape, std::vector<int>{3}, p.seqK, &graphs.order, ambient,
                          nullptr);
  if (!addPassSources(out, graphs.passes, 1, false, lane.count(ProgramCondition::REDUCE_EXPANDED) != 0, ambient,
                      nullptr))
    return true;
  const bool biasPrefix = p.bias >= 0 && p.biasColumns > p.seqK;
  if (!p.bounded && !p.dual && !biasPrefix && !p.cacheWrite) return true;
  const LaneTypes index = attentionIndexTypesOf(ambient);
  const bool offsetExpanded = lane.count(ProgramCondition::OFFSET_EXPANDED) != 0;
  const auto offset = [&](const std::vector<LongType>& shape, size_t axis) {
    if (offsetExpanded) addAffineOffsetSource(out, shape, attention_whole::axisScales(shape.size(), axis), 0, index);
  };
  if (p.bounded) {
    offset(p.maskShape, 0);
    offset(p.maskShape, 1);
    addExprSource(out, graphs.excluded, p.cacheWrite ? 3 : 2, true, index, "attention_whole::admit:key-exclusion");
  }
  if (p.dual) {
    for (const LongType features : {p.headDim, p.valueDim}) {
      const std::vector<LongType> shape{p.batch, p.kvHeads, p.seqK, features};
      for (size_t axis = 0; axis < shape.size(); ++axis) offset(shape, axis);
      addExprSource(out, attention_whole::pastAtGraph(p, features), 4, false, index, "attention_whole::admit:past-index");
      addExprSource(out, attention_whole::curAtGraph(p, features), 4, false, index,
                    "attention_whole::admit:current-index");
    }
    addExprSource(out, attention_whole::fromPastGraph(p), 1, true, index, "attention_whole::admit:from-past");
  }
  if (biasPrefix) {
    for (size_t axis = 0; axis < p.biasSliceShape.size(); ++axis) offset(p.biasSliceShape, axis);
    addExprSource(out, attention_whole::biasAtGraph(p), 4, false, index, "attention_whole::admit:bias-prefix-index");
  }
  if (p.cacheWrite) {
    for (const LongType features : {p.headDim, p.valueDim}) {
      const std::vector<LongType> shape{p.batch, p.seqK, p.kvHeads, features};
      for (size_t axis = 0; axis < shape.size(); ++axis) offset(shape, axis);
      addExprSource(out, attention_whole::windowAtGraph(p, features), 5, false, index,
                    "attention_whole::admit:window-index");
    }
    addExprSource(out, attention_whole::windowHitGraph(p), 2, true, index, "attention_whole::admit:window-hit");
    if (d.kernelStatusCode != 0)
      addExprSource(out, attention_whole::windowRefusedGraph(p), 1, true, index,
                    "attention_whole::admit:window-refused");
  }
  return true;
}

// ATTENTION (AttentionStageHooks.h admitFamilyStage). A whole-space lane composes the row (addAttentionWholeSources); a
// lane with no index bridge declines a per-position row before any graph. On a POSITION lane:
//  - projected: the staged workspace program of dispatchAttentionFwdStages, admitted step by step
//    (addStagedProgramSources, planned with the lane's traits: plannerTraitsOf);
//  - fused row: the stage list is the two in-place cache-write stages when the row has an active cache (gguf; a lane
//    that cannot write an input declines at the first of them), the primary stage, the present K / V stages (tokens
//    only) and the scores / logits stage when the row has one. The primary stage is the host row walk on a HOST_CHUNKS
//    lane and the device-block fold on a DEVICE_BLOCK lane (a lane stating neither cannot be answered: undeclared);
//    a device lane declines an unresolved operand set at stage planning.
bool exprSourcesOfAttention(const RowDispatch& d, ProgramLanePresentation presentation,
                            const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  const AttentionContract& c = d.attention;
  if (!c.supported()) return true;
  if (presentation == ProgramLanePresentation::WHOLE) {
    KernelStages planned;
    if (!plannedStagesOf(d, presentation, lane, planned)) return true;
    return addAttentionWholeSources(out, d, lane, dispatchLaneTypes(d, plannedFrontOf(planned)));
  }
  if (lane.count(ProgramCondition::LANE_INDEX_BRIDGE) == 0) return true;
  const LaneTableTraits traits = plannerTraitsOf(presentation, lane);
  if (attentionForwardRunsStagedProgram(c)) {
    const AttentionBpStages program = dispatchAttentionFwdStages(d, traits);
    if (!program.ok()) return true;
    return addStagedProgramSources(out, d, program, lane, traits);
  }
  const bool host = lane.count(ProgramCondition::LANE_FOLD_ORDER_HOST_CHUNKS) != 0;
  if (!host && lane.count(ProgramCondition::LANE_FOLD_ORDER_DEVICE_BLOCK) == 0) return false;
  if (!host && !attention_family::attentionHostRowOperands(d).ok()) return true;
  // Every fused-row stage binds dispatchLaneTypes(d, stage) (AttentionStageHooks.h admitFamilyStage; a non-projected
  // row has one uniform storage / compute, familyLaneTypes returns before it reads the stage part): the stage is the
  // planner's own (dispatchStages -> familyStages), the plan admission declines on declining here.
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  const LaneTypes compute = dispatchLaneTypes(d, plannedFrontOf(planned));
  if (c.gguf) {
    if (lane.count(ProgramCondition::LANE_INPUT_WRITE) == 0) return true;
    // Key stage, then value stage: only the key stage claims the record (emitAttentionCacheWriteRows).
    addAttentionCacheWriteSources(out, c, compute, d.kernelStatusCode != 0);
    addAttentionCacheWriteSources(out, c, compute, false);
  }
  if (host)
    addAttentionHostRowSources(out, c, compute);
  else if (!addAttentionDeviceBlockSources(out, d, lane, compute))
    return true;
  if (c.scoresSlot >= 0 || c.logitsSlot >= 0) addAttentionScoresStageSources(out, c, compute);
  return true;
}

// ATTENTION_BP. admitStagedProgram declines a whole-space lane and a lane with no index bridge before any graph;
// then every step of dispatchAttentionBpStages is admitted (the same program on every lane).
bool exprSourcesOfAttentionBp(const RowDispatch& d, ProgramLanePresentation presentation,
                              const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  if (presentation == ProgramLanePresentation::WHOLE) return true;
  if (lane.count(ProgramCondition::LANE_INDEX_BRIDGE) == 0) return true;
  const LaneTableTraits traits = plannerTraitsOf(presentation, lane);
  const AttentionBpStages program = dispatchAttentionBpStages(d, traits);
  if (!program.ok()) return true;
  return addStagedProgramSources(out, d, program, lane, traits);
}

// ── P5: the indexed-write families and the cache / movement families ────────────────────────────────────
// ORDER, COMPACTION, SCATTER_UPDATE, SCATTER_INDEX (IndexedWriteStageHooks.h), TAD_SLOT_MOVE
// (TadSlotMoveStageHooks.h), INDEPENDENT_COPY (IndependentCopyStageHooks.h), PAGED_KV_APPEND
// (PagedKvAppendStageHooks.h). admitSlot plans the stages (dispatchStages -> familyStages of the kind) and admits each
// through that kind's admitFamilyStage; a stage walks, in this order, indexed_write::admitUse over the stage's
// ProgramStageUse (every ProgramRegionGraph through admitGraph(graph, inputs, predicate), bound to the graph's own
// region compute) and then indexed_write::admitPosition (kernel_templates::admitOffset: the affine graph of a stage
// position, when the lane EXPANDs OFFSET). The stage plan and each ProgramStageUse come from the central functions
// admission calls (dispatchStages, dispatch*Program, the program's own use()), never from a restatement of a graph.
// Admission asks them in stage order and stops at the first stage that declines; a decline that depends on the lane's
// tokens or device (the TAKE coverage, an INT64 device, the span rule of an expanded OFFSET) is not modelled, so every
// stage is listed as if the earlier ones admitted (the same stance the pilot functions take).

// indexed_write::admitUse's and indexed_write::admitPosition's binding (IndexedWriteStageHooks.h): the stage's own
// dispatchLaneTypes(d, stage) with the row nulled, compute and storage the region's, and the scalars cleared (storageOnly
// stays the stage's). `stage` is the stage object dispatchStages planned, never a reconstruction.
LaneTypes indexedRegionTypesOf(const RowDispatch& d, const KernelStage& stage, DataType compute, DataType storage) {
  LaneTypes types = dispatchLaneTypes(d, stage);
  types.row = nullptr;
  types.compute = compute;
  types.storage = storage;
  types.scalars.clear();
  return types;
}

// admitSlot's plan of a hook-dispatched family on `presentation`: false when the plan is rejected or empty: familyStages
// of ORDER, TAD_SLOT_MOVE and INDEPENDENT_COPY reject every whole-space dispatch, and of COMPACTION every whole-space form
// but the selection and the coordinate gather (which also needs the lane's data-dependent extents). The traits the
// family path reads are the presentation (LaneTableTraits::wholeSpace), LANE_DATA_DEPENDENT_EXTENTS, and stageLoops for
// a family whose stages carry KernelStages::loops (ORDER's network; dispatchStages declines such a plan on a lane that
// runs no loops). Every lane presenting positions runs stage loops (the registrations: CpuKernelExprMetadata.h, which
// Hexagon re-registers; JitSimtLane.h; TritonKernelExprLane.cpp; SpirvFlavor.cpp; ReferenceKernelLane.cpp), and no
// family that plans loops admits a whole-space dispatch, so the presentation states it exactly here. The kind-agnostic
// slot rule SLOT_DYNAMIC_OUTPUT_SIZE is not decided here: programExprSources declines it for every kind (H2).
bool exprFamilyStagesOf(const RowDispatch& d, ProgramLanePresentation presentation,
                        const std::set<ProgramCondition>& lane, KernelStages& stages) {
  const bool dataDependentExtents = lane.count(ProgramCondition::LANE_DATA_DEPENDENT_EXTENTS) != 0;
  LaneTableTraits traits;
  traits.wholeSpace = presentation == ProgramLanePresentation::WHOLE;
  traits.dataDependentExtents = dataDependentExtents;
  traits.stageLoops = !traits.wholeSpace;
  stages = dispatchStages(d, traits);
  return stages.ok() && !stages.stages.empty();
}

// indexed_write::admitUse's graph walk: every graph of `use`, in list order, bound to its own region's compute type,
// with the arity and predicate the program states for it.
void addStageUseSources(std::vector<ProgramExprSource>& out, const RowDispatch& d, const KernelStage& stage,
                        const ProgramStageUse& use, const char* site) {
  for (const ProgramRegionGraph& entry : use.graphs)
    addExprSource(out, *entry.graph, entry.inputs, entry.predicate,
                  indexedRegionTypesOf(d, stage, entry.region.compute, entry.region.storage), site);
}

// indexed_write::admitPosition: kernel_templates::admitOffset over rowMajorWeights(shape), bound 0, in `compute`: the
// affine graph of the stage's own position, only when the lane EXPANDs OFFSET (OFFSET_EXPANDED), under the
// (compute, storage) region binding admitPosition makes (indexedRegionTypesOf).
void addStagePositionSources(std::vector<ProgramExprSource>& out, const std::set<ProgramCondition>& lane,
                             const RowDispatch& d, const KernelStage& stage, const std::vector<LongType>& shape,
                             DataType compute, DataType storage) {
  if (lane.count(ProgramCondition::OFFSET_EXPANDED) == 0) return;
  addAffineOffsetSource(out, shape, rowMajorWeights(shape), 0, indexedRegionTypesOf(d, stage, compute, storage));
}

// ORDER. WHOLE: familyStages and admitFamilyStage decline every dispatch of a whole-space lane (no graph). POSITION: one
// stage per OrderStage of the plan (MEMBERSHIP of in_top_k; SEED, STEP, COPY, the SELECT_* stages of an unsorted
// top_k, then GATHER of a sort), each admitUse over program.use(stage) (the network's step / choose / advance graphs,
// the comparator and combine, the seed / gather / membership graphs) and then admitPosition over {stage.rows} in
// INT64.
bool exprSourcesOfOrder(const RowDispatch& d, ProgramLanePresentation presentation,
                        const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  KernelStages stages;
  if (!exprFamilyStagesOf(d, presentation, lane, stages)) return true;
  const OrderProgram program = dispatchOrderProgram(d);
  if (!program.supported()) return true;
  for (const KernelStage& stage : stages.stages) {
    addStageUseSources(out, d, stage, program.use(static_cast<OrderStage>(stage.part)), "admitFamilyStage:ORDER");
    // admitFamilyStage<ORDER>: admitPosition(.., {stage.rows}, INT64, INT64).
    addStagePositionSources(out, lane, d, stage, std::vector<LongType>{stage.rows}, DataType::INT64, DataType::INT64);
  }
  return true;
}

// SCATTER_UPDATE. One stage on both presentations: admitUse over program.use() (the address graph and, for a folding
// opcode other than assign, the fold), then admitPosition over the output's shape on a whole-space lane and over
// {stage.rows} otherwise, in program.index.
bool exprSourcesOfScatterUpdate(const RowDispatch& d, ProgramLanePresentation presentation,
                                const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  KernelStages stages;
  if (!exprFamilyStagesOf(d, presentation, lane, stages)) return true;
  const ScatterUpdateProgram program = dispatchScatterUpdateProgram(d);
  if (!program.supported()) return true;
  for (const KernelStage& stage : stages.stages) {
    addStageUseSources(out, d, stage, program.use(), "admitFamilyStage:SCATTER_UPDATE");
    // admitPosition(.., shape, program.index, program.storage).
    addStagePositionSources(out, lane, d, stage,
                            presentation == ProgramLanePresentation::WHOLE ? program.shape
                                                                           : std::vector<LongType>{stage.rows},
                            program.index, program.storage);
  }
  return true;
}

// SCATTER_INDEX. One stage on both presentations: admitUse over program.use() (the coordinate and hit graphs, the
// refusal of a scatter that records its indices or of a segment reduction that records its ids, the fold, for ADD /
// SUB the combine, and the row flag for ADD / SUB or a recording program; none for a program with no rows), then the
// NARROW conversion
// pairs (tokens), then admitPosition over the output's shape on a whole-space lane and over {stage.rows} otherwise, in
// program.index.
bool exprSourcesOfScatterIndex(const RowDispatch& d, ProgramLanePresentation presentation,
                               const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  KernelStages stages;
  if (!exprFamilyStagesOf(d, presentation, lane, stages)) return true;
  const ScatterIndexProgram program = dispatchScatterIndexProgram(d);
  if (!program.supported()) return true;
  for (const KernelStage& stage : stages.stages) {
    // A row-shaped GRADIENT's ids-copy stage asks idsCopyUse over the ids output, as admitFamilyStage does.
    const bool idsCopy = program.rowShaped() && stage.part == kScatterIndexIdsCopyPart;
    addStageUseSources(out, d, stage, idsCopy ? program.idsCopyUse() : program.use(),
                       "admitFamilyStage:SCATTER_INDEX");
    // admitPosition(.., shape, program.index, program.storage / idsCopyStorage).
    const std::vector<LongType> whole = idsCopy ? program.idsCopyShape : program.shape;
    addStagePositionSources(out, lane, d, stage,
                            presentation == ProgramLanePresentation::WHOLE ? whole
                                                                           : std::vector<LongType>{stage.rows},
                            program.index, idsCopy ? program.idsCopyStorage : program.storage);
  }
  return true;
}

// COMPACTION (admitFamilyStage of COMPACTION), per stage of the plan.
//  WHOLE: the plan holds only the selection stage and the coordinate gather (exprFamilyStagesOf: any other form is
//   rejected before a stage is admitted).
//   - The coordinate gather asks the lane's own wholeSpaceCoordinatesReason and nothing else (no admitUse, no
//     admitPosition): no graph whether the lane holds LANE_WHOLE_SPACE_COORDINATES_FOR_CALL or declines, so that
//     condition changes no source list and is not a candidate of programExprLaneConditionsNamed.
//   - The selection stage takes one of two forms, the per-call fact the token half names: COMPACTION_SELECT_BY_OPERANDS_FOR_CALL
//     (indexed_write::wholeOperandSelection) admits admitWholeOperandSelection (the truth graph of the condition, in its
//     compare type, one input, a predicate; no admitPosition), COMPACTION_SELECT_BY_POSITION_FOR_CALL (the complement)
//     keeps the per-position form below over the output's shape. A lane stating neither asks neither form, as the token
//     half states only the unconditional tokens for it.
//  POSITION: admitUse over program.use(part, argument) (every graph of the stage, in the program's own order), then
//   admitPosition over {stage.rows} in INT64.
bool exprSourcesOfCompaction(const RowDispatch& d, ProgramLanePresentation presentation,
                             const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  KernelStages stages;
  if (!exprFamilyStagesOf(d, presentation, lane, stages)) return true;
  const CompactionProgram program = dispatchCompactionProgram(d);
  if (!program.supported()) return true;
  const bool whole = presentation == ProgramLanePresentation::WHOLE;
  if (program.form == CompactionProgram::Form::NMS) {
    if (whole || lane.count(ProgramCondition::LANE_INDEX_BRIDGE) == 0) return true;
    for (const KernelStage& stage : stages.stages) {
      addStageUseSources(out, d, stage, program.use(compactionPartOf(stage.part), 0),
                         "admitFamilyStage:COMPACTION-nms");
    }
    return true;
  }
  for (const KernelStage& stage : stages.stages) {
    const CompactionPart part = compactionPartOf(stage.part);
    std::vector<LongType> shape{stage.rows};
    if (whole) {
      if (indexed_write::wholeSpaceCoordinateStage(program, part)) continue;
      if (part != CompactionPart::SELECT) return true;
      if (lane.count(ProgramCondition::COMPACTION_SELECT_BY_OPERANDS_FOR_CALL) != 0) {
        // admitWholeOperandSelection: use.graph(.., program.truth, 1, true, orderCompareType(conditionType), conditionType).
        const DataType conditionType = program.c.inputTypes.at(0);
        addExprSource(out, program.truth, 1, true,
                      indexedRegionTypesOf(d, stage, orderCompareType(conditionType), conditionType),
                      "admitWholeOperandSelection:truth");
        continue;
      }
      if (lane.count(ProgramCondition::COMPACTION_SELECT_BY_POSITION_FOR_CALL) == 0) continue;
      shape = program.c.outputShapes.at(0);
    }
    addStageUseSources(out, d, stage, program.use(part, compactionPartArgument(stage.part)),
                       "admitFamilyStage:COMPACTION");
    // admitFamilyStage<COMPACTION>: admitPosition(.., shape, INT64, INT64).
    addStagePositionSources(out, lane, d, stage, shape, DataType::INT64, DataType::INT64);
  }
  return true;
}

// TAD_SLOT_MOVE. WHOLE: familyStages and admitFamilyStage decline every whole-space dispatch (no graph). POSITION: four
// parts per pair; a part with part % 4 >= 2 (the output stages) admits its pair's address graph (tad_slot_move::describe
// builds it), a snapshot part (part % 4 < 2) none; every stage then admits admitPosition over {stage.rows} in the
// program's index type. The stage's `use` is tad_slot_move::use(program, stage), the very record admitFamilyStage hands
// indexed_write::admitUse (the choice of address[part % 4 - 2] and the ask's arguments are stated there once, not here).
bool exprSourcesOfTadSlotMove(const RowDispatch& d, ProgramLanePresentation presentation,
                              const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  KernelStages stages;
  if (!exprFamilyStagesOf(d, presentation, lane, stages)) return true;
  const tad_slot_move::Program program = tad_slot_move::describe(d.slot);
  if (!program.reason.empty()) return true;
  for (const KernelStage& stage : stages.stages) {
    const tad_slot_move::Pair& pair = program.pairs.at(static_cast<size_t>(stage.part / 4));
    // admitFamilyStage<TAD_SLOT_MOVE>: indexed_write::admitUse over tad_slot_move::use(program, stage) -- the stage's
    // address graph (an output stage only: one input, no predicate, in the (index, storage) region) is that record's,
    // not restated here -- and admitPosition(.., {stage.rows}, p.index, q.storage).
    addStageUseSources(out, d, stage, tad_slot_move::use(program, stage), "admitFamilyStage:TAD_SLOT_MOVE");
    addStagePositionSources(out, lane, d, stage, std::vector<LongType>{stage.rows}, program.index, pair.storage);
  }
  return true;
}

// INDEPENDENT_COPY. WHOLE: declined by presentation (no graph). POSITION: one stage per input / output pair, each asking
// no expression graph (its `use` lists no graph) beyond admitPosition's affine offset over {stage.rows} in the pair's
// own index type (independent_copy::describe), when the lane EXPANDs OFFSET.
bool exprSourcesOfIndependentCopy(const RowDispatch& d, ProgramLanePresentation presentation,
                                  const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  KernelStages stages;
  if (!exprFamilyStagesOf(d, presentation, lane, stages)) return true;
  const independent_copy::Program program = independent_copy::describe(d.slot);
  if (!program.reason.empty()) return true;
  for (const KernelStage& stage : stages.stages) {
    // admitFamilyStage<INDEPENDENT_COPY>: admitPosition(.., {stage.rows}, pair.index, pair.storage).
    const independent_copy::Pair& pair = program.pairs.at(static_cast<size_t>(stage.part));
    addStagePositionSources(out, lane, d, stage, std::vector<LongType>{stage.rows}, pair.index, pair.storage);
  }
  return true;
}

// PAGED_KV_APPEND: admitFamilyStage asks the NARROW token (a stage whose source type differs from its target) and
// binds lane types, on the streamed lane that holds the index bridge and the input write; the whole-space lane is
// declined by presentation. It calls no admitUse, no admitPosition and no admitGraph, and PagedKvAppendTemplates.h
// builds no ExprGraph: a declared empty list on both presentations.

// ── SCAN, RECURRENT_SCAN, SPATIAL_TRANSFORM, CTC ────────────────────────────────────────────────────────────
// Hook families: the dispatcher reaches each through admitFamilyStage (RowDispatchTemplates.h admitStage default arm).
// OPTIMIZER_UPDATER is declared below: updater_stage::Walk (UpdaterStageHooks.h) is one statement for admission and
// emission, and its ordered asks (which primitive, in which type, with which predicate, between the literal / cast tokens)
// are produced by emitOptimizerUpdaterProgram<V> through Walk::graph, interleaved with the lane's values. They are read
// from the Walk's own ask sink (Walk::recordAsksTo, the RandomExprAsk precedent), never restated.
// TOKEN_SAMPLER / TOKEN_FILTER (token_stage::tokenStageChecks), WINDOW (window_family::windowGraphUses), CONVOLUTION
// (convolutionGraphUses), RANDOM_GENERATION (the random Walk's ask sink) and OPTIMIZER_UPDATER (the updater Walk's ask
// sink) are declared below.

// The graphs an AFFINE_FOLD step asks (scan_stage::tensorized::admit and the streamed branch of admitFamilyStage SCAN
// alike): the combine (4 inputs), the combine-where (5), and, when the plan carries P in scratch[0] (CUMPROD_BP, not
// CUMPROD_BP_SCAN), the final multiply by the prefix: scan_stage::scaleByPrefixGraph, the builder every one of the four
// sites (tensorized admit / emit, admitFamilyStage / emitFamilyStage) calls.
void addAffineScanSources(std::vector<ProgramExprSource>& out, const scan_stage::Plan& plan, const LaneTypes& types,
                          const char* combineSite, const char* whereSite, const char* scaleSite) {
  const ScanProgram program = scanProgramOfAffine();
  addExprSource(out, program.combine, 4, false, types, combineSite);
  addExprSource(out, program.combineBWhere, 5, false, types, whereSite);
  if (plan.scratch[0] >= 0) addExprSource(out, scan_stage::scaleByPrefixGraph(), 2, false, types, scaleSite);
}

// SCAN (ScanStageHooks.h admitFamilyStage, one call per stage of scan_stage::planOf, in order, each after the
// dispatcher bound dispatchLaneTypes of that stage: the accumulator type). The route is the lane's C++ type, tested in
// this order:
//  1. LANE_NATIVE_SCAN_REGION: scan_stage::native::admit asks tokens and the lane's own admitNativeScan: no graph.
//  2. LANE_TENSORIZED_CARRIED_REGION: scan_stage::tensorized::admit. A line of more than one axis declines before any
//     graph. An AXIS_ZERO step asks the tokens FILL and NARROW only (emit writes narrow(fill(0)) and nothing else), and
//     does so before the serial-fold check. An AFFINE_FOLD step asks the affine graphs, a SERIAL step the monoid's
//     combine. A lane that owes native's serial floating fold (owesSerialFold: it folds in host chunks or is
//     whole-space, and the line is floating and longer than two elements) asks an AFFINE_FOLD or a SERIAL step only
//     when the lane's own serial-scan callbacks (sequentialAffineScanAxis / sequentialScanAxis / scansSequentially)
//     say so, and declines it otherwise: a fact no LANE condition names, so such a dispatch is not declared.
//  3. a whole-space lane, or one with no exact index bridge, declines every dispatch: no graph.
//  4. the streamed branch: per stage, an AXIS_ZERO step asks the tokens FILL and NARROW only (admitFamilyStage returns
//     before the six-token check, the combine and belowGraph, as emitFamilyStage writes narrow(fill(0)) and returns);
//     every other step asks the affine graphs (AFFINE_FOLD) or the step monoid's combine, then belowGraph over INT64
//     positions (a predicate, 2 inputs).
// So the AXIS_ZERO step has no expression source on any route; the token set it asks is the tokens FILL and NARROW,
// which every other step of the same dispatch also asks. A plan planOf rejects declines before any stage asks. The
// MULTIPLY / DIVIDE derivative graphs of the streamed branch belong to phases planOf never schedules, so no dispatch
// asks them. The traits planOf is called with are the planner's (plannerTraitsOf).
bool exprSourcesOfScan(const RowDispatch& d, ProgramLanePresentation presentation,
                       const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  if (lane.count(ProgramCondition::LANE_NATIVE_SCAN_REGION) != 0) return true;
  const bool tensorized = lane.count(ProgramCondition::LANE_TENSORIZED_CARRIED_REGION) != 0;
  const LaneTableTraits traits = plannerTraitsOf(presentation, lane);
  if (!tensorized && (traits.wholeSpace || lane.count(ProgramCondition::LANE_INDEX_BRIDGE) == 0)) return true;
  const scan_stage::Plan plan = scan_stage::planOf(d, traits);
  if (!plan.schedule.ok()) return true;
  if (tensorized && !scan_stage::tensorized::supportedAxes(d, plan)) return true;
  for (size_t s = 0; s < plan.steps.size(); ++s) {
    const scan_stage::Step& step = plan.steps[s];
    // The stage's own dispatchLaneTypes(d, plan.schedule.stages[s]) (ScanStageHooks.h: `types` of tensorized::admit and of
    // the streamed branch); the streamed branch's belowGraph is asked in `index`, the same struct with compute and
    // storage INT64 (the row and the scalars are kept).
    const LaneTypes types = dispatchLaneTypes(d, plan.schedule.stages.at(s));
    // An AXIS_ZERO step asks tokens only on every route (tensorized::admit and admitFamilyStage return after requireTokens
    // {FILL, NARROW}, native::admit already did): no graph, no belowGraph.
    if (step.phase == scan_stage::AXIS_ZERO) continue;
    if (tensorized) {
      if (step.phase == scan_stage::AFFINE_FOLD) {
        if (scan_stage::tensorized::owesSerialAffineFold(plan) &&
            lane.count(ProgramCondition::LANE_SERIAL_AFFINE_SCAN) == 0)
          return true;
        addAffineScanSources(out, plan, types, "tensorized::admit:affine-combine", "tensorized::admit:affine-where",
                             "tensorized::admit:scale-by-prefix");
      } else if (step.phase == scan_stage::SERIAL) {
        if (scan_stage::tensorized::owesSerialFold(plan, traits) &&
            lane.count(ProgramCondition::LANE_SERIAL_SCAN) == 0)
          return true;
        if (scan_stage::tensorized::foldsTiled(plan, traits))
          addExprSource(out, scan_stage::combineWhereGraph(step.monoid), 4, false, types,
                        "tensorized::admit:tiled-combine-where");
        addExprSource(out, scanProgramOfMonoid(step.monoid).combine, 2, false, types, "tensorized::admit:combine");
      }
      continue;
    }
    if (step.phase == scan_stage::AFFINE_FOLD)
      addAffineScanSources(out, plan, types, "admitFamilyStage:SCAN-affine-combine",
                           "admitFamilyStage:SCAN-affine-where", "admitFamilyStage:SCAN-scale-by-prefix");
    else
      addExprSource(out, scanProgramOfMonoid(step.monoid).combine, 2, false, types, "admitFamilyStage:SCAN-combine");
    LaneTypes index = types;
    index.compute = index.storage = DataType::INT64;
    addExprSource(out, scan_stage::belowGraph(), 2, true, index, "admitFamilyStage:SCAN-below");
  }
  return true;
}

// RECURRENT_SCAN (CarriedStageHooks.h admitFamilyStage, the one stage of familyStages). carriesRecurrentScanRegion<Lane>
// needs, on a whole-space lane, the lane's tensorized carried region (LANE_TENSORIZED_CARRIED_REGION) and, on a
// streamed lane, the exact index bridge (LANE_INDEX_BRIDGE): any other lane declines before any graph. Otherwise the
// graphs are exactly recurrentScanGraphUses(program, operands), the list admission itself walks in order, each bound
// by carried::admitBoundGraph to the stage's value types (the program's compute type) or, for a gate graph, to
// positionDomain (INT64). The same graphs on both presentations: the tensorized region maps them over its iteration
// domain, the streamed region per invocation. The in-place commit form (operands.commitFlag >= 0) declines before any
// graph on a lane without LANE_INPUT_WRITE and on a whole-space lane without LANE_WRITTEN_INPUTS_FIRST
// (carried::recurrentScanCommitReason); its commit gate is one more use of recurrentScanGraphUses on both presentations.
bool exprSourcesOfRecurrentScan(const RowDispatch& d, ProgramLanePresentation presentation,
                                const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  const ProgramCondition carries = presentation == ProgramLanePresentation::WHOLE
                                       ? ProgramCondition::LANE_TENSORIZED_CARRIED_REGION
                                       : ProgramCondition::LANE_INDEX_BRIDGE;
  if (lane.count(carries) == 0) return true;
  const RecurrentScanProgram program = carried::recurrentScanProgram(d);
  const RecurrentScanOperands operands = carried::recurrentScanOperands(d);
  if (operands.commitFlag >= 0 && ((presentation == ProgramLanePresentation::WHOLE &&
                                    lane.count(ProgramCondition::LANE_WRITTEN_INPUTS_FIRST) == 0) ||
                                   lane.count(ProgramCondition::LANE_INPUT_WRITE) == 0))
    return true;
  // admitFamilyStage<RECURRENT_SCAN>: `values` = dispatchLaneTypes(d, stage) and `gates` = carried::positionDomain(d,
  // stage) (row nulled, compute INT64, scalars cleared); each use is bound to `use.gate ? gates : values` unchanged.
  // `stage` is the planner's own (dispatchStages -> familyStages), never a constructed one.
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  const KernelStage& stage = plannedFrontOf(planned);
  const LaneTypes values = dispatchLaneTypes(d, stage);
  const LaneTypes gates = carried::positionDomain(d, stage);
  for (const RecurrentScanGraphUse& use : recurrentScanGraphUses(program, operands))
    addExprSource(out, *use.graph, use.inputs, use.predicate, use.gate ? gates : values,
                  use.gate ? "admitFamilyStage:RECURRENT_SCAN-gate-graph" : "admitFamilyStage:RECURRENT_SCAN-value-graph");
  return true;
}

// CTC (CtcStageHooks.h admitFamilyStage, the one stage of familyStages). carriesRecurrenceRegion<Lane> needs, on a
// whole-space lane, the lane's tensorized carried region (LANE_TENSORIZED_CARRIED_REGION) and, on a streamed lane, the
// exact index bridge (LANE_INDEX_BRIDGE): any other lane declines before any graph. Otherwise the graphs are exactly
// ctcLatticeGraphUses(graphs, geometry, whole), the list admission itself walks in order, each bound by
// carried::admitBoundGraph to the stage's value types (the program's compute type) or, for a gate graph, to
// positionDomain (INT64). The streamed presentation lists the per-invocation sane-class graph, the whole-space one the
// tensor-domain graphs (the first-frame, inside and extended-row predicates); both name every graph the program's
// emission evaluates. A dispatch ctc_stage::reasonOf declines is DISPATCH_DECLINED (programConditionsOf), answered before
// this function is reached.
bool exprSourcesOfCtc(const RowDispatch& d, ProgramLanePresentation presentation, const std::set<ProgramCondition>& lane,
                      std::vector<ProgramExprSource>& out) {
  const bool whole = presentation == ProgramLanePresentation::WHOLE;
  const ProgramCondition carries =
      whole ? ProgramCondition::LANE_TENSORIZED_CARRIED_REGION : ProgramCondition::LANE_INDEX_BRIDGE;
  if (lane.count(carries) == 0) return true;
  // `stage` is the planner's own (dispatchStages -> familyStages), never a constructed one.
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  const KernelStage& stage = plannedFrontOf(planned);
  // admitFamilyStage<CTC>: `values` = dispatchLaneTypes(d, stage) and `gates` = carried::positionDomain(d, stage) (row
  // nulled, compute INT64, scalars cleared); each use is bound to `use.gate ? gates : values` unchanged.
  const LaneTypes values = dispatchLaneTypes(d, stage);
  const LaneTypes gates = carried::positionDomain(d, stage);
  const CtcLatticeGeometry geometry = ctc_stage::geometryOf(d);
  const CtcLatticeGraphs graphs = ctcLatticeGraphsOf(geometry);
  for (const CtcLatticeGraphUse& use : ctcLatticeGraphUses(graphs, geometry, whole))
    addExprSource(out, *use.graph, use.inputs, use.predicate, use.gate ? gates : values,
                  use.gate ? "admitFamilyStage:CTC-gate-graph" : "admitFamilyStage:CTC-value-graph");
  return true;
}

// SPATIAL_TRANSFORM (SpatialTransformStageHooks.h admitSpatialTransform, the one stage of familyStages, the same on
// both presentations: no lane fact reads). The kind has hooks (FamilyStageHooks.h registers them). One graph reaches
// the expression table, admitGraph(graph, 0 inputs): the affine-grid graph or
// the grid-sample graph of the contract, bound to the stage's types with the contract's storage.
bool exprSourcesOfSpatialTransform(const RowDispatch& d, ProgramLanePresentation presentation,
                                   const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  const SpatialTransformerContract& c = d.spatialTransformer;
  if (!c.supported()) return true;
  KernelStages planned;
  if (!plannedStagesOf(d, presentation, lane, planned)) return true;
  // The graph admission and emission both ask (spatial_transform_hooks::spatialTransformGraphOf).
  const ExprGraph graph = spatial_transform_hooks::spatialTransformGraphOf(c);
  // admitSpatialTransform: bindLaneTypes(lane, spatialTransformTypes(d, stage, c.storage)) (row nulled, storage the
  // contract's; the stage is the planner's).
  addExprSource(out, graph, 0, false,
                spatial_transform_hooks::spatialTransformTypes(d, plannedFrontOf(planned), c.storage),
                "admitSpatialTransform:graph");
  return true;
}

// KV_CACHE_UPDATE, KV_SCATTER, KV_SCATTER_DYNAMIC, VISION_EMBEDDING_MERGE. Each stage Walk builds its admitted graph
// through a named builder (kv_cache_stage::kvCacheUpdateGraphOf, kvScatterGraphOf, kvScatterDynamicGroupGraphOf,
// kvScatterDynamicAdvanceGraphOf, kvScatterDynamicStatusGraphsOf; vision_embedding_merge_stage::
// visionEmbeddingMergeGraphOf) and Walk::runGraph admits / emits exactly the builder's record (graph, operand count,
// predicate flag, compute type). The sources below are those records, over the stage plan admission walks
// (exprFamilyStagesOf), in the order the Walk asks them, each under the LaneTypes the Walk binds before it maps the graph
// (kvStageTypesOf, kvStatusTypesOf, visionStageTypesOf: dispatchLaneTypes of the PLANNED stage, the record's own compute).
// Both presentations run the family (these Walks have a whole-space and a streamed form); the lane facts that stop a
// stage before it builds its graph are the Walk's own refusals, stated from the lane set:
//  - requireIndexBridge: a streamed lane without LANE_INDEX_BRIDGE declines every stage of KV_CACHE_UPDATE and
//    VISION_EMBEDDING_MERGE, and every GROUP and STATUS stage of KV_SCATTER_DYNAMIC (its ADVANCE stage and the whole-
//    space presentation do not ask it);
//  - requireInputWrite: a lane without LANE_INPUT_WRITE declines a batched KV_SCATTER (the dispatch's own
//    KV_SCATTER_BATCHED fact) and, in admitFamilyStage, every stage of KV_SCATTER_DYNAMIC.
// The refusals decided from the dispatch alone (an invalid start position or cachePos, no pair, no copy) are
// DISPATCH_DECLINED (programConditionsOf), which programExprSources answers before this function is reached. Not
// modelled (token / device / conversion-pair facts the Walk asks before its graph and the baseline tables hold): the
// NARROW token of the STATUS stage and of the vision merge's narrowing, the device's compute-type check of bindStorage.
bool exprIndexBridgeDeclines(ProgramLanePresentation presentation, const std::set<ProgramCondition>& lane) {
  return presentation != ProgramLanePresentation::WHOLE && lane.count(ProgramCondition::LANE_INDEX_BRIDGE) == 0;
}

// KvCacheStageHooks.h Walk::bindStorage: the stage's own dispatchLaneTypes (familyLaneTypes: the part's output for
// kv_cache_update, the group's cache for a kv_scatter_dynamic scatter, the dispatch's otherwise) with the row nulled and
// the scalars cleared; `compute` is the record's own (dispatchLaneTypes(d, stage).compute).
LaneTypes kvStageTypesOf(const RowDispatch& d, const KernelStage& stage, DataType compute) {
  LaneTypes types = dispatchLaneTypes(d, stage);
  types.row = nullptr;
  types.compute = compute;
  types.scalars.clear();
  return types;
}

// KvCacheStageHooks.h Walk::bindStatusStorage(compute): the status stage's graphs map in INTEGRAL compute (INT64 for the
// word arithmetic, INT32 for the encoding and the write-once select) over the declared FLOAT32 status record.
LaneTypes kvStatusTypesOf(const RowDispatch& d, const KernelStage& stage, DataType compute) {
  LaneTypes types = dispatchLaneTypes(d, stage);
  types.row = nullptr;
  types.compute = compute;
  types.storage = DataType::FLOAT32;
  types.scalars.clear();
  return types;
}

// VisionEmbeddingMergeStageHooks.h Walk::bindStorage: INT64 compute over the dispatch's own storage.
LaneTypes visionStageTypesOf(const RowDispatch& d, const KernelStage& stage, DataType compute) {
  LaneTypes types = dispatchLaneTypes(d, stage);
  types.row = nullptr;
  types.compute = compute;
  types.storage = d.storage;
  types.scalars.clear();
  return types;
}

bool exprSourcesOfKvCacheUpdate(const RowDispatch& d, ProgramLanePresentation presentation,
                                const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  KernelStages stages;
  if (!exprFamilyStagesOf(d, presentation, lane, stages)) return true;
  if (exprIndexBridgeDeclines(presentation, lane)) return true;
  const LongType startPosition = kv_cache_stage::freshIArgOf(d, 0);
  // One stage per copy (part = the copy), each bound to its own copy's output storage (familyLaneTypes).
  for (const KernelStage& stage : stages.stages) {
    const kv_cache_stage::StageGraph built = kv_cache_stage::kvCacheUpdateGraphOf(d, stage, startPosition);
    addExprSource(out, built.graph, built.inputs, built.predicate, kvStageTypesOf(d, stage, built.compute),
                  "runCacheUpdate:graph");
  }
  return true;
}

bool exprSourcesOfKvScatter(const RowDispatch& d, ProgramLanePresentation presentation,
                            const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  KernelStages stages;
  if (!exprFamilyStagesOf(d, presentation, lane, stages)) return true;
  if (exprIndexBridgeDeclines(presentation, lane)) return true;
  const std::vector<ProgramCondition> conditions = programConditionsOf(d);
  const bool batched =
      std::find(conditions.begin(), conditions.end(), ProgramCondition::KV_SCATTER_BATCHED) != conditions.end();
  if (batched && lane.count(ProgramCondition::LANE_INPUT_WRITE) == 0) return true;
  const LongType cachePos = kv_cache_stage::freshIArgOf(d, 0);
  for (const KernelStage& stage : stages.stages) {
    const kv_cache_stage::StageGraph built = kv_cache_stage::kvScatterGraphOf(d, stage, cachePos);
    addExprSource(out, built.graph, built.inputs, built.predicate, kvStageTypesOf(d, stage, built.compute),
                  "runScatter:graph");
  }
  return true;
}

bool exprSourcesOfKvScatterDynamic(const RowDispatch& d, ProgramLanePresentation presentation,
                                   const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  KernelStages stages;
  if (!exprFamilyStagesOf(d, presentation, lane, stages)) return true;
  // admitFamilyStage: a lane with no in-place input write declines the family before it selects a stage.
  if (lane.count(ProgramCondition::LANE_INPUT_WRITE) == 0) return true;
  const bool declinesIndexBridge = exprIndexBridgeDeclines(presentation, lane);
  for (size_t s = 0; s < stages.stages.size(); ++s) {
    const KernelStage& stage = stages.stages[s];
    switch (kv_cache_stage::scatterDynamicStageOf(d, s)) {
      case kv_cache_stage::ScatterDynamicStage::ADVANCE: {
        const kv_cache_stage::StageGraph built = kv_cache_stage::kvScatterDynamicAdvanceGraphOf(d, stage);
        addExprSource(out, built.graph, built.inputs, built.predicate, kvStageTypesOf(d, stage, built.compute),
                      "runKvScatterDynamicAdvance:graph");
        break;
      }
      case kv_cache_stage::ScatterDynamicStage::GROUP: {
        if (declinesIndexBridge) break;
        const kv_cache_stage::StageGraph built =
            kv_cache_stage::kvScatterDynamicGroupGraphOf(d, stage, static_cast<int>(s));
        addExprSource(out, built.graph, built.inputs, built.predicate, kvStageTypesOf(d, stage, built.compute),
                      "runKvScatterDynamicGroup:graph");
        break;
      }
      case kv_cache_stage::ScatterDynamicStage::STATUS: {
        if (declinesIndexBridge) break;
        const kv_cache_stage::StatusGraphs built = kv_cache_stage::kvScatterDynamicStatusGraphsOf(
            d, stage, presentation == ProgramLanePresentation::WHOLE);
        // The Walk's own bindings: bindStatusStorage(word.compute) around the word and the failure flag,
        // bindStatusStorage(encode.compute) around the encoding and the write-once select.
        addExprSource(out, built.word.graph, built.word.inputs, built.word.predicate,
                      kvStatusTypesOf(d, stage, built.word.compute), "runKvScatterDynamicStatus:word");
        addExprSource(out, built.failure.graph, built.failure.inputs, built.failure.predicate,
                      kvStatusTypesOf(d, stage, built.word.compute), "runKvScatterDynamicStatus:failure");
        addExprSource(out, built.encode.graph, built.encode.inputs, built.encode.predicate,
                      kvStatusTypesOf(d, stage, built.encode.compute), "runKvScatterDynamicStatus:encode");
        addExprSource(out, built.preserve.graph, built.preserve.inputs, built.preserve.predicate,
                      kvStatusTypesOf(d, stage, built.encode.compute), "runKvScatterDynamicStatus:preserve");
        break;
      }
    }
  }
  return true;
}

bool exprSourcesOfVisionEmbeddingMerge(const RowDispatch& d, ProgramLanePresentation presentation,
                                       const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  KernelStages stages;
  if (!exprFamilyStagesOf(d, presentation, lane, stages)) return true;
  if (exprIndexBridgeDeclines(presentation, lane)) return true;
  const LongType targetTokenId = vision_embedding_merge_stage::freshIArgOf(d, 0);
  for (const KernelStage& stage : stages.stages) {
    const vision_embedding_merge_stage::StageGraph built =
        vision_embedding_merge_stage::visionEmbeddingMergeGraphOf(d, stage, targetTokenId);
    addExprSource(out, built.graph, built.inputs, built.predicate, visionStageTypesOf(d, stage, built.compute),
                  "run:graph");
  }
  return true;
}

// ── TOKEN_SAMPLER, TOKEN_FILTER, WINDOW, CONVOLUTION, RANDOM_GENERATION (v11) ──────────────────────────────────
// The text of a source's site: `ProgramExprSource::site` is a `const char*`, so a site built from a builder's own `what`
// is interned once and lives for the process (a node-stable set under a mutex).
const char* internedExprSite(const std::string& text) {
  static std::mutex guard;
  static std::set<std::string> sites;
  std::lock_guard<std::mutex> lock(guard);
  return sites.insert(text).first->c_str();
}

// TOKEN_SAMPLER and TOKEN_FILTER (TokenStageHooks.h admitTokenStage). A lane that holds neither route declines every
// dispatch before the raw-copy stage returns (admitTokenStage's branches): declared, no source. The two routes:
//   POSITION  a lane with the exact scalar index/value bridge: per planned stage, token_stage::tokenStageChecks states
//             every graph admission asks, in its order, with its input count, root booleanness and domain
//             (admitTokenProgram's list, then the draw row's two exact words);
//   WHOLE     a whole-space lane with the tensorized carried region (LANE_TENSORIZED_CARRIED_REGION): the one planned
//             stage, token_tensor::tensorChecks (admitTokenTensorStage's list: the whole-value program's graphs, then
//             on an INT64 index domain the same row words);
// each is asked under the stage's own domain types (token_stage::domainTypes, the function admission's bind callback
// calls). A row with no token program (a geometry refusal, an expansion without one) declines at its stage before any
// graph. Not modelled: TOKEN_FILTER's per-lane predicate scope (tables.tensors.predicateRejection(PER_LANE), table data
// and not a LANE condition: a lane that lacks it declines before any graph, so its list is over-stated), and the
// over-asks the list holds (a graph asked whenever its program exists that emission builds only conditionally: the
// context root, the index-fold beats and ties, PENALTIES' penalty and min-p graphs, TYPICAL_P's and XTC's folds). The
// whole-space route's own lane statements (the ordered sorts, the serial prefix scan, token_tensor::HasTokenRegion) are
// read from the lane, not from this table, and a lane that lacks them declines before any graph, so its list is
// over-stated in the same direction.
bool exprSourcesOfTokenProgram(const RowDispatch& d, ProgramLanePresentation presentation,
                               const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  const bool whole = presentation == ProgramLanePresentation::WHOLE;
  if (lane.count(whole ? ProgramCondition::LANE_TENSORIZED_CARRIED_REGION : ProgramCondition::LANE_INDEX_BRIDGE) == 0)
    return true;
  KernelStages stages;
  if (!plannedStagesOf(d, presentation, lane, stages)) return true;
  // The INDEX domain's type (token_stage::wholeSpaceIndexType): INT32 on a whole-space lane that rests positions on its
  // narrow carrier where tokenIndexCarrierProof holds, INT64 otherwise and on every position lane.
  const DataType indexType =
      whole ? token_stage::wholeSpaceIndexType(d, lane.count(ProgramCondition::LANE_POSITIONS_ON_NARROW_CARRIER) != 0)
            : DataType::INT64;
  for (const KernelStage& stage : stages.stages) {
    std::string rejection;
    const std::vector<TokenProgramCheck> checks = whole ? token_tensor::tensorChecks(d, stage, indexType, rejection)
                                                        : token_stage::tokenStageChecks(d, stage, rejection);
    if (!rejection.empty()) return true;
    for (const TokenProgramCheck& check : checks) {
      const bool rowWord = std::string(check.what) == "row word";
      const char* site = whole ? "admitTokenTensorStage:" : rowWord ? "admitTokenStage:" : "admitTokenProgram:";
      addExprSource(out, check.graph, check.inputs, check.predicate,
                    token_stage::domainTypes(d, stage, check.domain, indexType),
                    internedExprSite(std::string(site) + check.what));
    }
  }
  return true;
}

// AttentionStageHooks.h window_family::Walk::bind: the stage's own types with the row nulled, compute and storage both
// the ask's type, and the scalars cleared.
LaneTypes windowRegionTypesOf(const RowDispatch& d, const KernelStage& stage, DataType type) {
  LaneTypes types = dispatchLaneTypes(d, stage);
  types.row = nullptr;
  types.compute = type;
  types.storage = type;
  types.scalars.clear();
  return types;
}

// WINDOW (window_family::Walk, AttentionStageHooks.h). WHOLE: familyStages declines every dispatch of a whole-space lane
// (declared, no source). Per planned stage, window_family::windowGraphUses states the stage's asks, in order: the GRAPH
// uses are the graphs the walk hands admitGraph (Walk::map consumes the same list), the OFFSET use is the stage
// position's admitOffset (its affine graph only when the lane EXPANDs OFFSET, OFFSET_EXPANDED); the LOOP brackets mark
// the one body walk and ask nothing.
bool exprSourcesOfWindowProgram(const RowDispatch& d, ProgramLanePresentation presentation,
                                const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  KernelStages stages;
  if (!exprFamilyStagesOf(d, presentation, lane, stages)) return true;
  for (const KernelStage& stage : stages.stages) {
    for (const window_family::WindowGraphUse& use : window_family::windowGraphUses(d, stage)) {
      if (use.kind == window_family::WindowUseKind::GRAPH) {
        addExprSource(out, use.graph, use.inputs, false, windowRegionTypesOf(d, stage, use.type),
                      internedExprSite(std::string("window_family::Walk::map:") + use.what));
      } else if (use.kind == window_family::WindowUseKind::OFFSET && lane.count(ProgramCondition::OFFSET_EXPANDED) != 0) {
        addAffineOffsetSource(out, use.shape, use.scales, 0, windowRegionTypesOf(d, stage, use.type));
      }
    }
  }
  return true;
}

// CONVOLUTION (RowDispatchTemplates.h admitColumns / admitScheduledConvolution). Per planned stage, convolutionGraphUses
// states every ask in admission's order, each in its own typed region (admitConvolutionUses binds
// row_dispatch::positionTypes(d, stage, use.type) when the region changes): the OFFSET (an affine graph only under
// OFFSET_EXPANDED) and the GRAPH uses; a stage whose schedule or column program is rejected has no uses. The groups==1
// GEMM trial (the GEMM use) is asked after the typed regions are restored, under dispatchLaneTypes(d, stage): it needs
// the exact index bridge (admitConvolutionGemm declines without it, LANE_INDEX_BRIDGE), and its graphs are
// admitStreamedContract's over convolutionGemmProgram() with the order convolutionGemmUseOrder resolves from the one lane
// fact `expand` (CONTRACT_EXPANDED_FOR_CALL; the tile reads the lane's traits, which this table leaves at the planner's).
// The program has no passes, so REDUCE_EXPANDED reads nothing. The POSITIONS token the trial also needs is the token
// half's, not a source.
bool exprSourcesOfConvolutionProgram(const RowDispatch& d, ProgramLanePresentation presentation,
                                     const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  KernelStages stages;
  if (!plannedStagesOf(d, presentation, lane, stages)) return true;
  const bool offsetExpanded = lane.count(ProgramCondition::OFFSET_EXPANDED) != 0;
  const bool indexBridge = lane.count(ProgramCondition::LANE_INDEX_BRIDGE) != 0;
  const bool expand = lane.count(ProgramCondition::CONTRACT_EXPANDED_FOR_CALL) != 0;
  for (const KernelStage& stage : stages.stages) {
    const row_dispatch::ConvolutionStageUses plan = row_dispatch::convolutionGraphUses(d, stage);
    for (const row_dispatch::ConvolutionGraphUse& use : plan.uses) {
      if (use.kind == row_dispatch::ConvolutionUseKind::GEMM) {
        if (!indexBridge) continue;
        const ContractOrder order =
            row_dispatch::convolutionGemmUseOrder(use, expand, plannerTraitsOf(presentation, lane));
        addStreamedContractSources(out, convolutionGemmProgram(), 0, order, expand, false,
                                   dispatchLaneTypes(d, stage));
        continue;
      }
      const LaneTypes types = row_dispatch::positionTypes(d, stage, use.type);
      if (use.kind == row_dispatch::ConvolutionUseKind::OFFSET) {
        if (offsetExpanded) addAffineOffsetSource(out, use.shape, use.scales, 0, types);
        continue;
      }
      addExprSource(out, use.graph, use.inputs, false, types,
                    internedExprSite(std::string("admitConvolutionUses:") + use.what));
    }
  }
  return true;
}

// The asks random_family::Walk<Lane, false> makes of a dispatch's stage, in order: the walk admission runs, with the ask
// sink recording each graph and OFFSET (RandomStageHooks.h RandomExprAsk). The walk keeps asking past a lane's refusal
// (a refusal only gates the ask), so the list is the same on any lane that instantiates it; the reference streamed lane is
// the instance here (its real tables). THE LIST EQUALS WHAT THE RECORDED RUN OBSERVES BY CONSTRUCTION: both are the one
// walk's asks.
std::vector<RandomExprAsk> randomExprAsksOf(const RowDispatch& d, const KernelStage& stage, const RandomFamilyPlan& plan) {
  using Lane = reference::RefStreamedLane;
  const KernelLane<Lane>& tables = Lane::table();
  const AdmissionLaneTraitsScope traitsScope(tables.traits);
  Lane lane{};
  std::vector<RandomExprAsk> asks;
  random_family::Walk<Lane, false> walk(lane, tables, d, stage, plan, nullptr);
  walk.recordAsksTo(&asks);
  walk.run(std::function<void()>());
  return asks;
}

// RANDOM_GENERATION (RandomStageHooks.h admitFamilyStage). A plan the family rejects, or an empty output, asks nothing.
// Per planned stage, every GRAPH ask of the walk is a source in the typed region it was asked in
// (randomFamilyRegionTypes over the compute / storage the walk had bound), and an OFFSET ask contributes its affine graph
// only under OFFSET_EXPANDED, as indexed_write's position does.
bool exprSourcesOfRandomGeneration(const RowDispatch& d, ProgramLanePresentation presentation,
                                   const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  KernelStages stages;
  if (!exprFamilyStagesOf(d, presentation, lane, stages)) return true;
  const RandomFamilyPlan plan = randomFamilyPlanOf(d);
  if (!plan.ok() || plan.elements == 0) return true;
  for (const KernelStage& stage : stages.stages) {
    for (const RandomExprAsk& ask : randomExprAsksOf(d, stage, plan)) {
      const LaneTypes types = randomFamilyRegionTypes(d, stage, ask.compute, ask.storage);
      if (ask.offset) {
        if (lane.count(ProgramCondition::OFFSET_EXPANDED) != 0)
          addAffineOffsetSource(out, ask.shape, ask.scales, ask.bound, types);
      } else {
        addExprSource(out, ask.graph, ask.inputs, ask.predicate, types, "random_family::Walk::mapAll");
      }
    }
  }
  return true;
}

// The asks updater_stage::Walk<Lane, false> makes of a dispatch's stage, in order: the walk admission runs
// (UpdaterStageHooks.h admitFamilyStage), with the ask sink recording each graph, its INPUT count, its predicate and the
// type Walk::bind bound for it (updater_stage::ExprAsk). The walk keeps asking past a lane's refusal (Walk::refuse only
// keeps the first verdict; Walk::graph asks admitGraph regardless), and nothing it asks depends on the lane but the one
// compile-time gate of run() (a streamed lane with no exact scalar index bridge asks nothing: LANE_INDEX_BRIDGE, read by
// the caller). The reference lane of the presentation's own space is the instance, with its real tables.
// THE LIST EQUALS WHAT THE RECORDED RUN OBSERVES BY CONSTRUCTION: both are the one walk's asks.
template <typename Lane>
std::vector<updater_stage::ExprAsk> updaterExprAsksOf(const RowDispatch& d, const KernelStage& stage) {
  const KernelLane<Lane>& tables = Lane::table();
  const AdmissionLaneTraitsScope traitsScope(tables.traits);
  Lane lane{};
  std::vector<updater_stage::ExprAsk> asks;
  updater_stage::Walk<Lane, false> walk(lane, tables, d, stage, nullptr);
  walk.recordAsksTo(&asks);
  walk.run();
  return asks;
}

// OPTIMIZER_UPDATER (UpdaterStageHooks.h admitFamilyStage), both presentations: one positions stage
// (optimizerUpdaterStagesOf). A streamed lane without the exact scalar index/value bridge declines before any ask
// (Walk::run's first branch: exprIndexBridgeDeclines); a whole-space lane never needs it. A dispatch with no program
// (DISPATCH_DECLINED) is answered by programExprSources before this function. Per planned stage, every ask of the walk is
// a source bound to updater_stage::Walk::bind's own region: dispatchLaneTypes of the stage with the row nulled, compute
// and storage the bound type, scalars cleared (indexedRegionTypesOf). The coefficient projection of a plan-constant
// update that its central contract rejects ends the walk before any ask, and the recording walk does the same.
bool exprSourcesOfOptimizerUpdater(const RowDispatch& d, ProgramLanePresentation presentation,
                                   const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
  if (exprIndexBridgeDeclines(presentation, lane)) return true;
  KernelStages stages;
  if (!exprFamilyStagesOf(d, presentation, lane, stages)) return true;
  const bool whole = presentation == ProgramLanePresentation::WHOLE;
  for (const KernelStage& stage : stages.stages) {
    const std::vector<updater_stage::ExprAsk> asks = whole ? updaterExprAsksOf<reference::RefWholeLane>(d, stage)
                                                           : updaterExprAsksOf<reference::RefStreamedLane>(d, stage);
    for (const updater_stage::ExprAsk& ask : asks)
      addExprSource(out, ask.graph, ask.inputs, ask.predicate, indexedRegionTypesOf(d, stage, ask.type, ask.type),
                    "updater_stage::Walk::graph");
  }
  return true;
}

// CAST, FILL, SCALAR_FILL: admitStage's CAST and FILL / SCALAR_FILL cases ask TensorOp tokens and conversion pairs
// only (legality(NARROW), legality(FILL), legality(BROADCAST), conversionRejection, legality(RESHAPE)): no
// expression graph reaches the lane's expression table, on either presentation. A declared empty list.
// A staged MATMUL (d.matmulParts) runs exactly its parts and combines, in matmulExecutionOrder: each part is admitted
// as a dispatch of its own through admitStage alone (its sources, with its own per-call lane conditions from
// `provider`), each combine asks matmulCombineGraph bound to the program's own compute. The plan declines before any
// graph when a part reads a sibling's real output on a lane that cannot read an output back, and fails closed when a
// part's kind is not declared.
bool exprSourcesOfKind(const RowDispatch& d, ProgramLanePresentation presentation,
                       const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out,
                       const ProgramLaneConditionProvider* provider = nullptr) {
  if (!d.matmulParts.empty() && !stagesAsMatmul(d.kind)) return false;
  switch (d.kind) {
    case RowProgramKind::MAP: return exprSourcesOfMap(d, presentation, lane, out);
    case RowProgramKind::REDUCE: return exprSourcesOfReduce(d, presentation, lane, out);
    case RowProgramKind::MATMUL:
    case RowProgramKind::ROW_GRAPH: {
      if (d.matmulParts.empty()) return exprSourcesOfMatmul(d, presentation, lane, out);
      std::set<ProgramCondition> held;
      stageConditionsOf(d, held);
      if (held.count(ProgramCondition::MATMUL_STAGED_READS_REAL_OUTPUT) != 0 &&
          lane.count(ProgramCondition::LANE_OUTPUT_READ) == 0)
        return true;
      // The parent's own stage plan (dispatchStages -> contractionStagesOf): a plan the planner rejects declines before
      // any graph, and each combine binds the planned stage whose part is its ordinal in the execution order.
      KernelStages planned;
      if (!plannedStagesOf(d, presentation, lane, planned)) return true;
      for (int entry : matmulExecutionOrder(d)) {
        const size_t index = static_cast<size_t>(entry);
        if (index < d.matmulParts.size()) {
          const RowDispatch& part = d.matmulParts[index];
          std::set<ProgramCondition> partLane = lane;
          if (provider != nullptr && static_cast<bool>(*provider))
            for (ProgramCondition condition : (*provider)(part)) partLane.insert(condition);
          // A part is admitted as a dispatch of its own (admitStage's matmulPartOf branch binds
          // dispatchLaneTypes(*part, ...)): its sources carry the PART's types, never the parent's.
          if (!exprSourcesOfKind(part, presentation, partLane, out, provider)) return false;
        } else {
          const MatmulScratchCombine& combine = d.matmulCombines.at(index - d.matmulParts.size());
          // The combine stage is the parent's planned stage whose KernelStage::part is its ordinal in the execution order;
          // a plan without it cannot be answered (undeclared).
          const KernelStage* combineStage = plannedStageOfPart(planned, entry);
          if (combineStage == nullptr) return false;
          addExprSource(out, matmulCombineGraph(combine.op, combine.rightScale), 1, false,
                        dispatchLaneTypes(d, *combineStage), "admitStage:matmul-combine");
        }
      }
      return true;
    }
    case RowProgramKind::EINSUM: return exprSourcesOfEinsum(d, presentation, lane, out);
    case RowProgramKind::TRIANGULAR_SOLVE: return exprSourcesOfTriangularSolve(d, presentation, lane, out);
    case RowProgramKind::DENSE_RECURRENCE: return exprSourcesOfDenseRecurrence(d, presentation, lane, out);
    case RowProgramKind::NORM: return exprSourcesOfNorm(d, presentation, lane, out);
    case RowProgramKind::LOSS_REDUCTION: return exprSourcesOfLoss(d, presentation, lane, out);
    case RowProgramKind::ATTENTION: return exprSourcesOfAttention(d, presentation, lane, out);
    case RowProgramKind::ATTENTION_BP: return exprSourcesOfAttentionBp(d, presentation, lane, out);
    case RowProgramKind::CAST:
    case RowProgramKind::FILL:
    case RowProgramKind::SCALAR_FILL: return true;
    case RowProgramKind::LAYOUT:
    case RowProgramKind::EYE:
    case RowProgramKind::SHAPE_METADATA:
    case RowProgramKind::DTYPE_LIMIT:
    case RowProgramKind::LINSPACE:
    case RowProgramKind::ARITHMETIC_SEQUENCE: return exprSourcesOfPosition(d, presentation, lane, out);
    case RowProgramKind::ONE_HOT: return exprSourcesOfOneHot(d, presentation, lane, out);
    case RowProgramKind::SEQUENCE_MASK: return exprSourcesOfSequenceMask(d, presentation, lane, out);
    case RowProgramKind::BROADCAST_SHAPE: return exprSourcesOfBroadcastShape(d, presentation, lane, out);
    case RowProgramKind::REDUCTION_SHAPE: return exprSourcesOfReductionShape(d, presentation, lane, out);
    case RowProgramKind::ROTATION: return exprSourcesOfRotation(d, presentation, lane, out);
    case RowProgramKind::POSITION_BIAS: return exprSourcesOfPositionBias(d, presentation, lane, out);
    // The KV / vision kinds read the named builders the stage Walks call (KvCacheStageHooks.h,
    // VisionEmbeddingMergeStageHooks.h).
    case RowProgramKind::KV_CACHE_UPDATE: return exprSourcesOfKvCacheUpdate(d, presentation, lane, out);
    case RowProgramKind::KV_SCATTER: return exprSourcesOfKvScatter(d, presentation, lane, out);
    case RowProgramKind::KV_SCATTER_DYNAMIC: return exprSourcesOfKvScatterDynamic(d, presentation, lane, out);
    case RowProgramKind::VISION_EMBEDDING_MERGE: return exprSourcesOfVisionEmbeddingMerge(d, presentation, lane, out);
    // The token programs, the window program, the convolution schedule and the random walk: the builders the stage code
    // names (token_stage::tokenStageChecks, window_family::windowGraphUses, convolutionGraphUses, the Walk's ask sink).
    case RowProgramKind::TOKEN_SAMPLER:
    case RowProgramKind::TOKEN_FILTER: return exprSourcesOfTokenProgram(d, presentation, lane, out);
    case RowProgramKind::WINDOW: return exprSourcesOfWindowProgram(d, presentation, lane, out);
    case RowProgramKind::CONVOLUTION: return exprSourcesOfConvolutionProgram(d, presentation, lane, out);
    case RowProgramKind::RANDOM_GENERATION: return exprSourcesOfRandomGeneration(d, presentation, lane, out);
    case RowProgramKind::OPTIMIZER_UPDATER: return exprSourcesOfOptimizerUpdater(d, presentation, lane, out);
    case RowProgramKind::ORDER: return exprSourcesOfOrder(d, presentation, lane, out);
    case RowProgramKind::COMPACTION: return exprSourcesOfCompaction(d, presentation, lane, out);
    case RowProgramKind::SCATTER_UPDATE: return exprSourcesOfScatterUpdate(d, presentation, lane, out);
    case RowProgramKind::SCATTER_INDEX: return exprSourcesOfScatterIndex(d, presentation, lane, out);
    case RowProgramKind::TAD_SLOT_MOVE: return exprSourcesOfTadSlotMove(d, presentation, lane, out);
    case RowProgramKind::INDEPENDENT_COPY: return exprSourcesOfIndependentCopy(d, presentation, lane, out);
    case RowProgramKind::PAGED_KV_APPEND: return true;
    case RowProgramKind::SCAN: return exprSourcesOfScan(d, presentation, lane, out);
    case RowProgramKind::RECURRENT_SCAN: return exprSourcesOfRecurrentScan(d, presentation, lane, out);
    case RowProgramKind::SPATIAL_TRANSFORM: return exprSourcesOfSpatialTransform(d, presentation, lane, out);
    // LINALG's factorization programs are carried families (CarriedStageHooks.h): the graphs linalgGraphUses lists.
    case RowProgramKind::LINALG: return exprSourcesOfLinalg(d, presentation, lane, out);
    // CTC's forward-backward lattice is a carried family (CtcStageHooks.h): the graphs ctcLatticeGraphUses lists.
    case RowProgramKind::CTC: return exprSourcesOfCtc(d, presentation, lane, out);
    default: return false;
  }
}

// The lane facts the sources of `kind` read: THE candidate list of programExprLaneConditionsNamed, one per kind (the
// subsets it evaluates grow as 2^n, so a kind lists only the facts its exprSourcesOf function reads). The kind-agnostic
// LANE_DATA_DEPENDENT_EXTENTS (the slot rule of programExprSources) is added by programExprLaneConditionsNamed itself.
// An empty list: the kind's sources read no lane fact (declared empty or undeclared).
std::vector<ProgramCondition> exprLaneCandidatesOf(RowProgramKind kind) {
  using C = ProgramCondition;
  switch (kind) {
    // The pilot kinds: exprSourcesOfMap / exprSourcesOfReduce read the expansion of REDUCE and OFFSET, and (through the
    // planner's stage plan, dispatchStages -> nativeCpuReduceOrder on a HOST_CHUNKS lane) the fold order; the whole
    // presentation's REDUCE row and MAP fold output reach admitGeometry / admitPresentedFold, so the expansion of BELOW.
    case RowProgramKind::MAP:
      return {C::REDUCE_EXPANDED, C::OFFSET_EXPANDED, C::LANE_FOLD_ORDER_HOST_CHUNKS, C::BELOW_EXPANDED};
    // A REDUCE's dispatched order also reads LANE_FOLDS_ORDER_FREE_INDEX_WHOLE (dispatchFoldOrder: a whole-folding lane
    // takes a program of first-extreme index passes in the trivial order), which the geometry sources read.
    case RowProgramKind::REDUCE:
      return {C::REDUCE_EXPANDED, C::OFFSET_EXPANDED, C::LANE_FOLD_ORDER_HOST_CHUNKS, C::BELOW_EXPANDED,
              C::LANE_FOLDS_ORDER_FREE_INDEX_WHOLE};
    case RowProgramKind::CAST:
    case RowProgramKind::FILL:
    case RowProgramKind::SCALAR_FILL: return {C::REDUCE_EXPANDED, C::OFFSET_EXPANDED};
    // The contraction family (exprSourcesOfMatmul, exprSourcesOfEinsum, exprSourcesOfTriangularSolve,
    // exprSourcesOfDenseRecurrence); a MATMUL's plan reads the fold order (the side-reduction pass of a program with
    // passes) and the output read-back (a staged dispatch whose part touches a real output).
    case RowProgramKind::MATMUL:
      return {C::REDUCE_EXPANDED, C::OFFSET_EXPANDED, C::CONTRACT_EXPANDED_FOR_CALL, C::LANE_OUTPUT_READ,
              C::LANE_FOLD_ORDER_HOST_CHUNKS, C::BELOW_EXPANDED};
    case RowProgramKind::EINSUM:
      return {C::REDUCE_EXPANDED, C::CONTRACT_EXPANDED_FOR_CALL, C::LANE_INDEX_BRIDGE, C::LANE_FOLD_ORDER_HOST_CHUNKS};
    case RowProgramKind::TRIANGULAR_SOLVE: return {C::LANE_INDEX_BRIDGE};
    case RowProgramKind::LINALG: return {C::LANE_INDEX_BRIDGE};
    case RowProgramKind::DENSE_RECURRENCE: return {C::LANE_INDEX_BRIDGE, C::LANE_TENSORIZED_CARRIED_REGION};
    // NORM, LOSS_REDUCTION, ATTENTION, ATTENTION_BP.
    // (NORM and LOSS_REDUCTION also reach admitGeometry on a whole-space lane: BELOW_EXPANDED. A windowed NORM (lrn,
    // lrn_bp) is declined before any graph by a streamed lane without the exact scalar index/value bridge
    // (admitNormWindowStage): LANE_INDEX_BRIDGE. A row-statistics NORM (distillation_kl_loss) is declined by a whole-space
    // lane before any graph and asks its graphs (the statistics' passes, the gathered row term, the rows epilogue, the
    // rows fold's SUM) on a streamed lane that EXPANDs REDUCE, under the stage plan's fold order; its gather's bridge is
    // asked after them (admitNormRowStatistics), so it adds no candidate. ATTENTION's whole
    // composition reaches admitGeometry and, for a bounded or split-buffer row, admitOffset: BELOW_EXPANDED and
    // OFFSET_EXPANDED. ATTENTION_BP admits its folds through admitPasses only: no admitGeometry, no admitBelow.)
    // A READY whole-space lane that EXPANDs a whole-space norm token asks its composition's graphs first
    // (addNormTokenExpansionSources): TREE_FOLD_EXPANDED, GATHER_ROW_EXPANDED, CLASS_POSITION_EXPANDED.
    case RowProgramKind::NORM:
      return {C::REDUCE_EXPANDED,    C::LANE_FOLD_ORDER_HOST_CHUNKS, C::BELOW_EXPANDED,         C::LANE_INDEX_BRIDGE,
              C::TREE_FOLD_EXPANDED, C::GATHER_ROW_EXPANDED,         C::CLASS_POSITION_EXPANDED};
    case RowProgramKind::LOSS_REDUCTION: return {C::REDUCE_EXPANDED, C::BELOW_EXPANDED};
    case RowProgramKind::ATTENTION:
      return {C::REDUCE_EXPANDED,       C::CONTRACT_EXPANDED_FOR_CALL,     C::LANE_INDEX_BRIDGE,
              C::LANE_INPUT_WRITE,      C::LANE_FOLD_ORDER_HOST_CHUNKS,    C::LANE_FOLD_ORDER_DEVICE_BLOCK,
              C::OFFSET_EXPANDED,       C::BELOW_EXPANDED};
    case RowProgramKind::ATTENTION_BP: return {C::REDUCE_EXPANDED, C::CONTRACT_EXPANDED_FOR_CALL, C::LANE_INDEX_BRIDGE};
    // The position kinds: the planner's traits (plannerTraitsOf) carry the two index-arithmetic lane facts.
    case RowProgramKind::LAYOUT:
    case RowProgramKind::EYE:
    case RowProgramKind::SHAPE_METADATA:
    case RowProgramKind::DTYPE_LIMIT:
    case RowProgramKind::LINSPACE:
    case RowProgramKind::ARITHMETIC_SEQUENCE:
      return {C::OFFSET_EXPANDED, C::LANE_FLOAT_ONLY_INDEX_ARITHMETIC, C::LANE_GUARD_NORMALIZED_INT32_CONTROLS};
    // The shape-constant kinds read the expansion of OFFSET only.
    case RowProgramKind::ONE_HOT:
    case RowProgramKind::SEQUENCE_MASK:
    case RowProgramKind::BROADCAST_SHAPE:
    case RowProgramKind::REDUCTION_SHAPE:
    case RowProgramKind::ROTATION:
    case RowProgramKind::POSITION_BIAS: return {C::OFFSET_EXPANDED};
    // The hook-dispatched families (exprFamilyStagesOf, exprSourcesOfCompaction).
    case RowProgramKind::ORDER:
    case RowProgramKind::SCATTER_UPDATE:
    case RowProgramKind::TAD_SLOT_MOVE:
    case RowProgramKind::INDEPENDENT_COPY: return {C::OFFSET_EXPANDED};
    // SCATTER_INDEX also reads the index bridge for a program that reads its extents (READS_SHAPE_TABLE).
    case RowProgramKind::SCATTER_INDEX: return {C::OFFSET_EXPANDED, C::LANE_INDEX_BRIDGE};
    // The KV / vision Walks' own refusals (exprIndexBridgeDeclines, and the input-write tests of exprSourcesOfKvScatter /
    // exprSourcesOfKvScatterDynamic): exactly the facts each function reads. Their graphs ask no OFFSET and no fold.
    case RowProgramKind::KV_CACHE_UPDATE:
    case RowProgramKind::VISION_EMBEDDING_MERGE: return {C::LANE_INDEX_BRIDGE};
    case RowProgramKind::KV_SCATTER:
    case RowProgramKind::KV_SCATTER_DYNAMIC: return {C::LANE_INDEX_BRIDGE, C::LANE_INPUT_WRITE};
    case RowProgramKind::COMPACTION:
      return {C::OFFSET_EXPANDED, C::LANE_DATA_DEPENDENT_EXTENTS, C::LANE_INDEX_BRIDGE,
              C::COMPACTION_SELECT_BY_OPERANDS_FOR_CALL, C::COMPACTION_SELECT_BY_POSITION_FOR_CALL};
    // SCAN and RECURRENT_SCAN: the lane type's own traits and the fold order (a real lane holds exactly one fold order;
    // a subset that holds neither or both is read as HOST_CHUNKS held or not).
    case RowProgramKind::SCAN:
      return {C::LANE_NATIVE_SCAN_REGION, C::LANE_TENSORIZED_CARRIED_REGION, C::LANE_INDEX_BRIDGE,
              C::LANE_FOLD_ORDER_HOST_CHUNKS, C::LANE_SERIAL_SCAN, C::LANE_SERIAL_AFFINE_SCAN};
    // RECURRENT_SCAN also reads LANE_INPUT_WRITE and, on the whole-space presentation, LANE_WRITTEN_INPUTS_FIRST for the
    // in-place commit form (exprSourcesOfRecurrentScan).
    case RowProgramKind::RECURRENT_SCAN:
      return {C::LANE_INDEX_BRIDGE, C::LANE_TENSORIZED_CARRIED_REGION, C::LANE_INPUT_WRITE,
              C::LANE_WRITTEN_INPUTS_FIRST};
    // CTC: the carried-region fact of each presentation (exprSourcesOfCtc), nothing else; its graphs ask no OFFSET and no
    // fold.
    case RowProgramKind::CTC: return {C::LANE_INDEX_BRIDGE, C::LANE_TENSORIZED_CARRIED_REGION};
    // OPTIMIZER_UPDATER: the exact scalar index bridge (a streamed lane without it declines before any ask); the asks read
    // no other lane fact (no OFFSET, no fold, no contraction).
    case RowProgramKind::OPTIMIZER_UPDATER: return {C::LANE_INDEX_BRIDGE};
    // TOKEN_SAMPLER / TOKEN_FILTER: the index bridge (a position lane without it declines every dispatch), the tensorized
    // carried region (a whole-space lane without it declines every dispatch; with it, the whole-value program's graphs
    // are asked, token_tensor::tensorChecks) and the fold order (the position planner's stage width: 1 under
    // HOST_CHUNKS, else the contract's native width, which the geometry check and the history ownership graph read; the
    // whole-space plan is the one stage and reads no fold order).
    case RowProgramKind::TOKEN_SAMPLER:
    case RowProgramKind::TOKEN_FILTER:
      return {C::LANE_INDEX_BRIDGE, C::LANE_TENSORIZED_CARRIED_REGION, C::LANE_FOLD_ORDER_HOST_CHUNKS,
              C::LANE_POSITIONS_ON_NARROW_CARRIER};
    // WINDOW and RANDOM_GENERATION: the expansion of OFFSET (the stage position's admitOffset) only.
    case RowProgramKind::WINDOW:
    case RowProgramKind::RANDOM_GENERATION: return {C::OFFSET_EXPANDED};
    // CONVOLUTION: OFFSET's expansion, the exact index bridge (the GEMM trial) and the per-call contraction expansion
    // (the order the trial is asked with).
    case RowProgramKind::CONVOLUTION:
      return {C::OFFSET_EXPANDED, C::CONTRACT_EXPANDED_FOR_CALL, C::LANE_INDEX_BRIDGE};
    // ROW_GRAPH's list is a property of the dispatch (the parts its RowGraph nodes materialized), never of the kind
    // alone: it is asked through exprLaneCandidatesOf(const RowDispatch&) only.
    case RowProgramKind::ROW_GRAPH:
      THROW_EXCEPTION("exprLaneCandidatesOf: a ROW_GRAPH's candidate list is derived from its dispatch's parts");
    default: return {};
  }
}

// The candidate list of `d`: its kind's list, except for a ROW_GRAPH, whose list is DERIVED from its own parts.
// A ROW_GRAPH's sources are exprSourcesOfKind's staged branch. That branch itself reads LANE_OUTPUT_READ (the
// MATMUL_STAGED_READS_REAL_OUTPUT refusal, and the planner's outputReadBack through plannedStagesOf) and, for a
// program that repeats a stage range (d.matmulLoops), LANE_STAGE_LOOPS (the planner's stageLoops: dispatchStages
// declines the plan without it). It answers every part as a dispatch of its own under the same lane facts, so each part reads
// exactly its own candidate list (recursively for a nested staged part). The union over the parts
// describeRowGraphNodes materialized from the graph's nodes is therefore exact: no fact a reachable part kind reads is
// missing, and no fact is probed that none reads. The combines (matmulCombineGraph) are asked unconditionally and read
// no lane fact.
std::vector<ProgramCondition> exprLaneCandidatesOf(const RowDispatch& d) {
  if (d.kind != RowProgramKind::ROW_GRAPH) return exprLaneCandidatesOf(d.kind);
  std::vector<ProgramCondition> candidates{ProgramCondition::LANE_OUTPUT_READ};
  if (!d.matmulLoops.empty()) candidates.push_back(ProgramCondition::LANE_STAGE_LOOPS);
  // A scratch edge through a storage view at another type: the planner's retypesScratchStorage.
  if (stagedScratchRetypes(d)) candidates.push_back(ProgramCondition::LANE_SCRATCH_RETYPE);
  for (const RowDispatch& part : d.matmulParts)
    for (ProgramCondition condition : exprLaneCandidatesOf(part))
      if (std::find(candidates.begin(), candidates.end(), condition) == candidates.end())
        candidates.push_back(condition);
  return candidates;
}

// The types a source binds, compared field by field (the device is the dispatch's own, the same on every source).
bool sameLaneTypes(const LaneTypes& a, const LaneTypes& b) {
  return a.row == b.row && a.compute == b.compute && a.storage == b.storage && a.scalars == b.scalars &&
         a.inputQuantFormats == b.inputQuantFormats && a.storageOnly == b.storageOnly;
}

// Two source lists are the same when every source asks the same question: the same inputs, predicate, bound types, site,
// graph and input bounds (the intervals admission hands admitGraph, compared by value). The graph comparison is
// row_dispatch::sameGraphStructure, the one structural equality (op, children, literal, input ordinal, every node policy
// -- compute type, noContraction, positionCarrierConst and computeCastConst -- and every output, loop body, gather and
// carried-slot type), so a program that differs from another only by a compute-typed constant, or only inside a loop
// body, is a different program.
bool sameExprSources(const std::vector<ProgramExprSource>& a, const std::vector<ProgramExprSource>& b) {
  if (a.size() != b.size()) return false;
  const auto sameValue = [](double x, double y) { return x == y || (x != x && y != y); };
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].inputs != b[i].inputs || a[i].predicate != b[i].predicate || !sameLaneTypes(a[i].types, b[i].types) ||
        std::string(a[i].site) != std::string(b[i].site) ||
        !row_dispatch::sameGraphStructure(a[i].graph, b[i].graph) ||
        a[i].inputBounds.size() != b[i].inputBounds.size())
      return false;
    for (size_t k = 0; k < a[i].inputBounds.size(); ++k)
      if (!sameValue(a[i].inputBounds[k].lo, b[i].inputBounds[k].lo) ||
          !sameValue(a[i].inputBounds[k].hi, b[i].inputBounds[k].hi))
        return false;
  }
  return true;
}

// The kind-agnostic slot rule SLOT_DYNAMIC_OUTPUT_SIZE (programSlotRules): admitDispatch declines a dispatch whose slot
// carries OP_TRAIT_DYNAMIC_OUTPUT_SIZE on a lane without LaneTableTraits::dataDependentExtents before any plan or graph, for
// every kind. `held` is the lane's statement (LANE_DATA_DEPENDENT_EXTENTS is the lane fact), `conditions` the
// programConditionsOf answer.
bool exprSlotRuleDeclines(const std::vector<ProgramCondition>& conditions, const std::set<ProgramCondition>& held) {
  return held.count(ProgramCondition::LANE_DATA_DEPENDENT_EXTENTS) == 0 &&
         std::find(conditions.begin(), conditions.end(), ProgramCondition::SLOT_DYNAMIC_OUTPUT_SIZE) != conditions.end();
}

// programExprSources(d, presentation, lane) (no provider) of a staged dispatch (a MATMUL or ROW_GRAPH with parts),
// composed from per-part answers, each memoized over the subsets of the part's OWN candidate list. exprSourcesOfKind's
// staged branch hands every part the parent's whole lane set; a part reads exactly its own candidate list
// (exprLaneCandidatesOf, H4), so its answer under `lane` is its answer under lane ∩ its candidates, and a
// programExprLaneConditionsNamed search over the parent's 2^c subsets derives each part at most 2^{c_part} times
// instead of 2^c times. The parent's own reads are made under the whole `lane` on every call: the staged-output
// gate, plannedStagesOf, and the combines' planned stages. The composition replays programExprSources and the staged
// branch step for step:
//   - the slot rule (answered under lane ∪ {LANE_DATA_DEPENDENT_EXTENTS}, sources cleared);
//   - the gate and the planner;
//   - the parts and combines in matmulExecutionOrder, stopping at the first undeclared one;
//   - an undeclared answer's sources cleared.
// addExprSource only appends, so a part's sources concatenated equal the part appending into the shared list.
// Under sd::Environment::isDebug every composed answer is compared with programExprSources itself, and a difference
// THROWs: the witness that H4 holds for the dispatch.
class StagedExprSources {
 public:
  StagedExprSources(const RowDispatch& d, ProgramLanePresentation presentation)
      : d_(d), presentation_(presentation), applies_(composes(d)) {
    if (!applies_) return;
    conditions_ = programConditionsOf(d);
    std::set<ProgramCondition> held;
    stageConditionsOf(d, held);
    readsRealOutput_ = held.count(ProgramCondition::MATMUL_STAGED_READS_REAL_OUTPUT) != 0;
    for (const RowDispatch& part : d.matmulParts) parts_.push_back(Part{exprLaneCandidatesOf(part), {}});
  }

  // Whether `d` takes exprSourcesOfKind's staged branch: a MATMUL or ROW_GRAPH that has parts.
  static bool composes(const RowDispatch& d) { return !d.matmulParts.empty() && stagesAsMatmul(d.kind); }

  bool applies() const { return applies_; }

  std::vector<ProgramExprSource> sources(const std::set<ProgramCondition>& lane, bool* declared) {
    std::vector<ProgramExprSource> out;
    bool known = false;
    const bool dispatchDeclined = std::find(conditions_.begin(), conditions_.end(),
                                            ProgramCondition::DISPATCH_DECLINED) != conditions_.end();
    if (!dispatchDeclined && exprSlotRuleDeclines(conditions_, lane)) {
      std::set<ProgramCondition> past = lane;
      past.insert(ProgramCondition::LANE_DATA_DEPENDENT_EXTENTS);
      known = compose(past, out);
      out.clear();
    } else {
      known = !dispatchDeclined && compose(lane, out);
      if (!known) out.clear();
    }
    if (declared != nullptr) *declared = known;
    if (environmentDebugEnabled()) {
      bool fullDeclared = false;
      const std::vector<ProgramExprSource> full = programExprSources(d_, presentation_, lane, &fullDeclared);
      if (fullDeclared != known || !sameExprSources(full, out)) {
        const std::string message =
            std::string("programExprLaneConditionsNamed: a part of a staged ") + rowProgramKindName(d_.kind) +
            " dispatch reads a lane fact outside its own candidate list (exprLaneCandidatesOf): the answer composed "
            "from its parts' own answers differs from programExprSources under the same lane set";
        THROW_EXCEPTION(message.c_str());
      }
    }
    return out;
  }

 private:
  struct PartAnswer {
    bool declared = false;
    std::vector<ProgramExprSource> sources;
  };
  struct Part {
    std::vector<ProgramCondition> candidates;
    std::map<size_t, PartAnswer> answers;
  };

  // exprSourcesOfKind's staged branch under `lane`, with each part answered from its own candidates.
  bool compose(const std::set<ProgramCondition>& lane, std::vector<ProgramExprSource>& out) {
    if (readsRealOutput_ && lane.count(ProgramCondition::LANE_OUTPUT_READ) == 0) return true;
    KernelStages planned;
    if (!plannedStagesOf(d_, presentation_, lane, planned)) return true;
    for (int entry : matmulExecutionOrder(d_)) {
      const size_t index = static_cast<size_t>(entry);
      if (index < d_.matmulParts.size()) {
        const PartAnswer& part = partAnswer(index, lane);
        if (!part.declared) return false;
        out.insert(out.end(), part.sources.begin(), part.sources.end());
      } else {
        const MatmulScratchCombine& combine = d_.matmulCombines.at(index - d_.matmulParts.size());
        const KernelStage* combineStage = plannedStageOfPart(planned, entry);
        if (combineStage == nullptr) return false;
        addExprSource(out, matmulCombineGraph(combine.op, combine.rightScale), 1, false,
                      dispatchLaneTypes(d_, *combineStage), "admitStage:matmul-combine");
      }
    }
    return true;
  }

  // Part `index`'s exprSourcesOfKind answer under lane ∩ its own candidates, derived once per such subset.
  const PartAnswer& partAnswer(size_t index, const std::set<ProgramCondition>& lane) {
    Part& part = parts_[index];
    size_t key = 0;
    std::set<ProgramCondition> own;
    for (size_t k = 0; k < part.candidates.size(); ++k)
      if (lane.count(part.candidates[k]) != 0) {
        key |= static_cast<size_t>(1) << k;
        own.insert(part.candidates[k]);
      }
    const auto found = part.answers.find(key);
    if (found != part.answers.end()) return found->second;
    PartAnswer answer;
    answer.declared = exprSourcesOfKind(d_.matmulParts[index], presentation_, own, answer.sources);
    return part.answers.emplace(key, std::move(answer)).first->second;
  }

  const RowDispatch& d_;
  const ProgramLanePresentation presentation_;
  const bool applies_;
  std::vector<ProgramCondition> conditions_;
  bool readsRealOutput_ = false;
  std::vector<Part> parts_;
};

}  // namespace

std::vector<ProgramExprSource> programExprSources(const RowDispatch& d, ProgramLanePresentation presentation,
                                                  const std::set<ProgramCondition>& lane, bool* declared) {
  // LANE conditions are the caller's statement about its lane; a ROW / DTYPE / SHAPE condition passed here would let a
  // caller override what the dispatch decides (the same rule as programTokens and programFolds).
  for (ProgramCondition condition : lane)
    if (programConditionSource(condition) != ProgramConditionSource::LANE)
      THROW_EXCEPTION("programExprSources: a lane condition list names a condition that is decided from the dispatch");
  std::vector<ProgramExprSource> sources;
  // A dispatch no lane runs by translation has no sources (the token half answers it the same way).
  const std::vector<ProgramCondition> conditions = programConditionsOf(d);
  const bool declined =
      std::find(conditions.begin(), conditions.end(), ProgramCondition::DISPATCH_DECLINED) != conditions.end();
  // H2: the slot rule declines every kind before any graph: no sources. Whether the kind is declared stays the kind's own
  // statement (asked on a lane that holds LANE_DATA_DEPENDENT_EXTENTS, the sources discarded), so an undeclared kind is
  // never reported declared by the rule.
  if (!declined && exprSlotRuleDeclines(conditions, lane)) {
    std::set<ProgramCondition> past = lane;
    past.insert(ProgramCondition::LANE_DATA_DEPENDENT_EXTENTS);
    if (declared != nullptr) *declared = exprSourcesOfKind(d, presentation, past, sources);
    sources.clear();
    return sources;
  }
  const bool known = !declined && exprSourcesOfKind(d, presentation, lane, sources);
  if (declared != nullptr) *declared = known;
  if (!known) sources.clear();
  return sources;
}

// The same statement with the lane's PER-CALL facts supplied by `provider` (the one programTokens takes): the
// dispatch's own per-call conditions join `lane` (a staged dispatch runs no contraction of its own, so its own call
// states none), and each part of a staged dispatch is stated under `lane` plus the provider's answer for that part.
std::vector<ProgramExprSource> programExprSources(const RowDispatch& d, ProgramLanePresentation presentation,
                                                  const std::set<ProgramCondition>& lane,
                                                  const ProgramLaneConditionProvider& provider, bool* declared) {
  for (ProgramCondition condition : lane)
    if (programConditionSource(condition) != ProgramConditionSource::LANE)
      THROW_EXCEPTION("programExprSources: a lane condition list names a condition that is decided from the dispatch");
  std::set<ProgramCondition> held = lane;
  if (static_cast<bool>(provider) && d.matmulParts.empty())
    for (ProgramCondition condition : provider(d)) {
      if (programConditionSource(condition) != ProgramConditionSource::LANE)
        THROW_EXCEPTION("programExprSources: a lane condition provider names a condition that is decided from the dispatch");
      held.insert(condition);
    }
  std::vector<ProgramExprSource> sources;
  const std::vector<ProgramCondition> conditions = programConditionsOf(d);
  const bool declined =
      std::find(conditions.begin(), conditions.end(), ProgramCondition::DISPATCH_DECLINED) != conditions.end();
  // H2: the same kind-agnostic slot rule as the overload above (decided on the lane's held facts).
  if (!declined && exprSlotRuleDeclines(conditions, held)) {
    std::set<ProgramCondition> past = held;
    past.insert(ProgramCondition::LANE_DATA_DEPENDENT_EXTENTS);
    if (declared != nullptr) *declared = exprSourcesOfKind(d, presentation, past, sources, &provider);
    sources.clear();
    return sources;
  }
  const bool known = !declined && exprSourcesOfKind(d, presentation, held, sources, &provider);
  if (declared != nullptr) *declared = known;
  if (!known) sources.clear();
  return sources;
}

std::vector<ProgramCondition> programExprLaneConditionsNamed(const RowDispatch& d, ProgramLanePresentation presentation) {
  return programExprLaneConditionsNamed(d, presentation, ProgramExprSubsetVisitor());
}

std::vector<ProgramCondition> programExprLaneConditionsNamed(const RowDispatch& d, ProgramLanePresentation presentation,
                                                             const ProgramExprSubsetVisitor& eachNamedSubset) {
  const std::vector<ProgramCondition> conditions = programConditionsOf(d);
  if (std::find(conditions.begin(), conditions.end(), ProgramCondition::DISPATCH_DECLINED) != conditions.end()) {
    // Nothing is named, so the one subset is the empty one: programExprSources answers it undeclared with no sources.
    if (eachNamedSubset) {
      bool declared = false;
      const std::vector<ProgramExprSource> sources = programExprSources(d, presentation, {}, &declared);
      eachNamedSubset({}, declared, sources);
    }
    return {};
  }
  // A candidate is named when some statement about the other candidates makes its holding change the source list or
  // whether the kind's sources are declared: decided by running programExprSources itself, so the universe cannot
  // drift from the function it describes.
  // H4: THE per-kind candidate list (exprLaneCandidatesOf), plus the slot rule's own lane fact when this dispatch's slot
  // carries OP_TRAIT_DYNAMIC_OUTPUT_SIZE (programExprSources then declines without it, for every kind).
  std::vector<ProgramCondition> candidates = exprLaneCandidatesOf(d);
  if (std::find(conditions.begin(), conditions.end(), ProgramCondition::SLOT_DYNAMIC_OUTPUT_SIZE) != conditions.end() &&
      std::find(candidates.begin(), candidates.end(), ProgramCondition::LANE_DATA_DEPENDENT_EXTENTS) == candidates.end())
    candidates.push_back(ProgramCondition::LANE_DATA_DEPENDENT_EXTENTS);
  const int candidateCount = static_cast<int>(candidates.size());
  // A staged dispatch's subsets are answered from its parts' own memoized answers (StagedExprSources); every other
  // dispatch by programExprSources itself.
  StagedExprSources staged(d, presentation);
  const auto sourcesOf = [&](int mask, bool* declared) {
    std::set<ProgramCondition> lane;
    for (int i = 0; i < candidateCount; ++i)
      if (((mask >> i) & 1) != 0) lane.insert(candidates[static_cast<size_t>(i)]);
    return staged.applies() ? staged.sources(lane, declared) : programExprSources(d, presentation, lane, declared);
  };
  const int subsets = 1 << candidateCount;
  // Each subset's answer is computed once, at its first use, and kept as asked[mask] (that subset's own answer, which the
  // enumeration below hands out). It is interned for the search: representatives[k] is the first-asked subset of the k-th
  // distinct (declared, sources) answer under sameExprSources (field and structural equality, an equivalence),
  // answerOf[mask] its index or -1 before the subset is asked. Two subsets' answers differ exactly when their indexes differ, so the search below asks
  // the pairs it always asked, in the same order and with the same early exit, and names the same candidates. It only no
  // longer re-derives a subset once per candidate (candidateCount * 2^candidateCount programExprSources calls when no
  // candidate changes anything; now at most 2^candidateCount).
  struct AskedAnswer {
    bool declared = false;
    std::vector<ProgramExprSource> sources;
  };
  std::vector<AskedAnswer> asked(static_cast<size_t>(subsets));
  std::vector<int> representatives;
  std::vector<int> answerOf(static_cast<size_t>(subsets), -1);
  const auto answerIndex = [&](int mask) -> int {
    int& index = answerOf[static_cast<size_t>(mask)];
    if (index >= 0) return index;
    AskedAnswer& own = asked[static_cast<size_t>(mask)];
    own.sources = sourcesOf(mask, &own.declared);
    for (size_t k = 0; k < representatives.size(); ++k) {
      const AskedAnswer& first = asked[static_cast<size_t>(representatives[k])];
      if (first.declared == own.declared && sameExprSources(first.sources, own.sources)) {
        index = static_cast<int>(k);
        return index;
      }
    }
    representatives.push_back(mask);
    index = static_cast<int>(representatives.size() - 1);
    return index;
  };
  std::vector<ProgramCondition> named;
  for (int i = 0; i < candidateCount; ++i) {
    bool changes = false;
    for (int mask = 0; mask < subsets && !changes; ++mask) {
      if (((mask >> i) & 1) != 0) continue;
      const int without = answerIndex(mask);
      const int with = answerIndex(mask | (1 << i));
      if (without != with) changes = true;
    }
    if (changes) named.push_back(candidates[static_cast<size_t>(i)]);
  }
  std::sort(named.begin(), named.end());
  if (eachNamedSubset) {
    // Each named condition's candidate bit, in the sorted named order.
    std::vector<int> candidateBit;
    for (ProgramCondition condition : named)
      candidateBit.push_back(
          1 << static_cast<int>(std::find(candidates.begin(), candidates.end(), condition) - candidates.begin()));
    const size_t namedSubsets = static_cast<size_t>(1) << named.size();
    for (size_t subset = 0; subset < namedSubsets; ++subset) {
      std::vector<ProgramCondition> laneSet;
      int mask = 0;
      for (size_t i = 0; i < named.size(); ++i)
        if (((subset >> i) & 1) != 0) {
          laneSet.push_back(named[i]);
          mask |= candidateBit[i];
        }
      answerIndex(mask);
      const AskedAnswer& answer = asked[static_cast<size_t>(mask)];
      if (!eachNamedSubset(laneSet, answer.declared, answer.sources)) break;
    }
  }
  return named;
}

namespace {

// The name of a permutation stage in the stage-space report.
const char* permutationPhaseName(RandomPermutationPhase phase) {
  switch (phase) {
    case RandomPermutationPhase::COPY: return "COPY";
    case RandomPermutationPhase::IOTA: return "IOTA";
    case RandomPermutationPhase::CHUNK: return "CHUNK";
    case RandomPermutationPhase::MERGE: return "MERGE";
    case RandomPermutationPhase::TAIL: return "TAIL";
    case RandomPermutationPhase::SNAPSHOT: return "SNAPSHOT";
    case RandomPermutationPhase::GATHER: return "GATHER";
  }
  THROW_EXCEPTION("permutationPhaseName: not a RandomPermutationPhase");
  return "";
}

// The stages of the streamed permutation program over an output of `shape` (randomPermutationStages), each presented as
// a streamed lane presents a stage of no cooperating invocations: ProgramHolds::POSITIONS over the stage's `positions`
// (programPresentation reads KernelStage::rows, which familyStages sets to them). The stage declares its values in
// randomPermutationStageSpace, and heldPerPosition answers, as Emitter::apply does for every token, whether a lane holds
// such a value one per position or builds a tile of the declared shape beside the stage's position index. Appends one
// PERMUTATION_STAGE_SPACES line to `report` and returns the stages whose values are not held one per position.
int checkPermutationStageSpaces(const std::vector<LongType>& shape, std::string& report) {
  RandomFamilyPlan plan;
  plan.program = RandomFamilyProgram::PERMUTATION;
  plan.shape = shape;
  plan.elements = presentedElementsOf(shape);
  plan.permutationRows = shape.empty() ? 1 : shape[0];
  if (plan.elements > 0 && plan.permutationRows >= 2) {
    plan.permutationTrailing = plan.elements / plan.permutationRows;
    plan.permutationPower = PermutationPlan(plan.permutationRows).power;
  }
  const std::vector<RandomPermutationStage> stages = randomPermutationStages(plan);
  int perPosition = 0;
  std::string phases;
  for (const RandomPermutationStage& stage : stages) {
    ProgramPresentation presentation;
    presentation.holds = ProgramHolds::POSITIONS;
    presentation.positions = stage.positions;
    if (heldPerPosition(presentation, randomPermutationStageSpace(stage, shape))) ++perPosition;
    phases += (phases.empty() ? "" : ",") + std::string(permutationPhaseName(stage.phase));
  }
  std::string extents;
  for (size_t axis = 0; axis < shape.size(); ++axis) extents += (axis > 0 ? "," : "") + std::to_string(shape[axis]);
  report += "PERMUTATION_STAGE_SPACES shape=[" + extents + "] rows=" + std::to_string(plan.permutationRows) +
            " power=" + std::to_string(plan.permutationPower) + " stages=" + std::to_string(stages.size()) +
            " perPosition=" + std::to_string(perPosition) + " phases=" + phases + "\n";
  return static_cast<int>(stages.size()) - perPosition;
}

// checkPermutationStageSpaces over the output shapes that matter, then `PERMUTATION_STAGE_SPACES_ISSUES count=<n>`: the
// census probe's [2, 3] (one chunk of two rows, whose CHUNK stage runs one position), a longer single chunk, a vector, a
// rank-3 output, the copies of fewer than two rows (one row, a scalar) and a permutation of two merge levels (several
// units at the lower levels, one at the last).
std::string permutationStageSpaceReport() {
  std::string report;
  int issues = 0;
  try {
    const std::vector<std::vector<LongType>> shapes = {
        {2, 3}, {64, 3}, {7}, {3, 4, 5}, {1, 3}, {}, {(LongType(1) << 23) + 3, 2}};
    for (const std::vector<LongType>& shape : shapes) issues += checkPermutationStageSpaces(shape, report);
  } catch (const std::exception& e) {
    report += std::string("PERMUTATION_STAGE_SPACES_ERROR ") + e.what() + "\n";
    ++issues;
  }
  report += "PERMUTATION_STAGE_SPACES_ISSUES count=" + std::to_string(issues) + "\n";
  return report;
}

}  // namespace

// The plan-level self-check (NativeOpsDsp.h, kernelSpecProgramPlanSelfCheckReport):
//   PROGRAM_DISTINCT    the comparison that decides whether a lane condition changes the source list (sameExprSources) tells
//                       apart two programs that differ only in the policy of one node: a compute-typed constant
//                       (computeCastConst, native's static_cast<ComputeT>) and a position carrier constant
//                       (positionCarrierConst) each change what a lane emits for the literal, so a program that differs from
//                       another only there is a different program.
//   PERMUTATION_SLICES  the permutation program cut for each trace extent (formatPermutationSliceReport, RandomStageHooks.h).
//   PERMUTATION_STAGE_SPACES / PERMUTATION_STAGE_SPACES_ISSUES  the stages of the streamed permutation program over several
//                       output shapes, each held one value per position in the space the stage declares its values in
//                       (randomPermutationStageSpace; permutationStageSpaceReport above).
std::string formatProgramPlanSelfCheckReport() {
  std::string report;
  int issues = 0;
  try {
    const auto program = [](bool computeCast, bool positionCarrier) {
      ProgramExprSource source;
      const Expr input = source.graph.input(0);
      const Expr literal = source.graph.c(0.5);
      source.graph.setRoot(source.graph.binary(ExprOp::ADD, input, literal));
      if (computeCast) source.graph.markComputeCastConst(literal);
      if (positionCarrier) source.graph.markPositionCarrierConst(literal);
      source.inputs = 1;
      source.site = "selfCheck";
      return std::vector<ProgramExprSource>{source};
    };
    const bool identical = sameExprSources(program(false, false), program(false, false));
    const bool castDistinct = !sameExprSources(program(false, false), program(true, false));
    const bool carrierDistinct = !sameExprSources(program(false, false), program(false, true));
    const bool policiesDistinct = !sameExprSources(program(true, false), program(false, true));
    issues += (identical ? 0 : 1) + (castDistinct ? 0 : 1) + (carrierDistinct ? 0 : 1) + (policiesDistinct ? 0 : 1);
    report += std::string("PROGRAM_DISTINCT identical=") + (identical ? "1" : "0") +
              " computeCastConst=" + (castDistinct ? "1" : "0") + " positionCarrierConst=" + (carrierDistinct ? "1" : "0") +
              " bothPolicies=" + (policiesDistinct ? "1" : "0") + "\n";
  } catch (const std::exception& e) {
    report += std::string("PROGRAM_DISTINCT_ERROR ") + e.what() + "\n";
    ++issues;
  }
  report += "PROGRAM_DISTINCT_ISSUES count=" + std::to_string(issues) + "\n";
  report += permutationStageSpaceReport();
  report += formatPermutationSliceReport();
  return report;
}

}  // namespace kernelspec
}  // namespace sd
