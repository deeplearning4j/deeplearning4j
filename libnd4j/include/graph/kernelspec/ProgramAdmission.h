/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_PROGRAM_ADMISSION_H
#define LIBND4J_KERNELSPEC_PROGRAM_ADMISSION_H

// The small, stable face of the program-primitive table (ProgramPrimitives.h) that ADMISSION reads
// (ADR-0151 §7, STAGE 1): the lane facts a table answer depends on, read from the very Lane-type traits
// admission reads, and one non-template call that answers a dispatch for a lane holding them.
//
// Included from FamilyStageHooks.h in RowDispatch's context, ahead of every family hook, so it must NOT
// include RowDispatch.h or ProgramPrimitives.h. It is kept small on purpose: every lane TU includes it, and
// ProgramPrimitives.h (the table's full vocabulary, edited whenever a condition or entry is added) is
// included only by the table's own TU and its checks. The conformance check (KernelPrimitiveConformance.cpp)
// reads its lane conditions through programLaneTypeFactsOf too, so the check and admission cannot state
// different facts for one lane type.

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

namespace scan_stage {
namespace native {
// A lane that declares admitNativeScan(ScanMonoid, bool exclusive, bool reverse) -> std::string ("" means
// admitted) and emitNativeScan(Value, size_t axis, ScanMonoid, bool exclusive, bool reverse) -> Value hands a
// whole SERIAL scan fold to one vendor op (ScanStageHooks.h, scan_stage::native). Defined here, not in
// ScanStageHooks.h, because programLaneTypeFactsOf reads it and every family hook sees this header first.
template <typename Lane, typename = void>
struct HasNativeScanRegion : std::false_type {};
template <typename Lane>
struct HasNativeScanRegion<
    Lane, std::void_t<decltype(std::declval<const Lane&>().admitNativeScan(ScanMonoid::ADD, false, false)),
                      decltype(std::declval<Lane&>().emitNativeScan(std::declval<const typename Lane::Value&>(),
                                                                     size_t{0}, ScanMonoid::ADD, false, false))>>
    : std::true_type {};
}  // namespace native
}  // namespace scan_stage

namespace carried {
// A lane with a TensorizedCarriedRegionProvider holds a carried region on whole tensors (CarriedStageHooks.h).
// Defined here for the same reason as HasNativeScanRegion.
template <typename Lane, typename = void>
struct HasTensorizedCarriedRegion : std::false_type {};
template <typename Lane>
struct HasTensorizedCarriedRegion<Lane, std::void_t<typename Lane::TensorizedCarriedRegionProvider>> : std::true_type {};
}  // namespace carried

// One bit per LANE condition of ProgramPrimitives.h that admission states for the table: those a lane's TYPE (or
// its registered table's traits) decides, REDUCE_EXPANDED (a mode of its tensor table), and the per-call facts a
// converted family hands in for THIS dispatch (programAdmissionOn's `callFacts`, each decided by the very predicate
// the family's admitter branches on). programLaneConditionsOfFacts (ProgramPrimitives.h) maps each bit to its
// ProgramCondition. The COMPACTION per-call facts and token-mode facts other than REDUCE_EXPANDED are not here: no
// family converted so far reads them.
enum class ProgramLaneFact : uint8_t {
  NATIVE_SCAN_REGION = 0,
  INDEX_BRIDGE,
  INPUT_WRITE,
  OUTPUT_READ,
  TENSORIZED_CARRIED_REGION,
  FOLD_ORDER_HOST_CHUNKS,  // clear: LANE_FOLD_ORDER_DEVICE_BLOCK
  DATA_DEPENDENT_EXTENTS,
  CHUNKED_FOLD,
  FLOAT_ONLY_INDEX_ARITHMETIC,
  GUARD_NORMALIZED_INT32_CONTROLS,
  REDUCE_EXPANDED,
  // Per call (never set by programLaneTypeFactsOf).
  CONTRACT_EXPANDED_FOR_CALL,
  CONTRACT_STATEMENT_USED_FOR_CALL,
  FOLD_ORDER_CHUNKED_FOR_CALL,
  // Of the traits again (set by programLaneTypeFactsOf; appended so every earlier bit is unchanged).
  INDEX_REGION_INT32,
  INDEX_REGION_INT64,
  // Per call again (appended so every earlier bit is unchanged).
  MATMUL_WHOLE_VIEW_ADDRESSED_FOR_CALL,
  // Of the table data again (appended so every earlier bit is unchanged).
  WHOLE_SPACE_NORM_READY,
  // Of the traits again (appended so every earlier bit is unchanged): LaneTableTraits::foldsOrderFreeIndexWhole.
  FOLDS_ORDER_FREE_INDEX_WHOLE,
  // Of the table data again (appended so every earlier bit is unchanged): LaneTableTraits::runtimeLoopRounds.
  RUNTIME_LOOP_ROUNDS,
  // Of the traits again (appended so every earlier bit is unchanged): LaneTableTraits::stageLoops.
  STAGE_LOOPS,
  // Of the traits again (appended so every earlier bit is unchanged): LaneTableTraits::positionsOnNarrowCarrier.
  POSITIONS_ON_NARROW_CARRIER,
  // Of the type again (appended so every earlier bit is unchanged): HasScratchRetype<Lane>, which
  // LaneTableTraits::retypesScratchStorage is derived from.
  SCRATCH_RETYPE,
  // Of the traits again (appended so every earlier bit is unchanged): LaneTableTraits::writtenInputsBeforeOutputs.
  WRITTEN_INPUTS_FIRST,
};
inline constexpr int kProgramLaneFactCount = static_cast<int>(ProgramLaneFact::WRITTEN_INPUTS_FIRST) + 1;
using ProgramLaneFacts = uint32_t;

constexpr ProgramLaneFacts programLaneFactBit(ProgramLaneFact fact) {
  return ProgramLaneFacts{1} << static_cast<unsigned>(fact);
}

// The facts of `Lane`'s type and of its registered table's traits (`traits`, the KernelLane<Lane>::traits
// admission holds; a lane type has no static table of its own): the same reads admission makes
// (LaneIndexBridge, LaneInputWrite, HasOutputRead, LaneTableTraits, kernel_templates::LaneChunkedFold). Never
// REDUCE_EXPANDED, which is a mode of a TensorLaneTable, not of the type.
template <typename Lane>
ProgramLaneFacts programLaneTypeFactsOf(const LaneTableTraits& traits) {
  ProgramLaneFacts facts = 0;
  const auto set = [&facts](ProgramLaneFact fact, bool holds) {
    if (holds) facts |= programLaneFactBit(fact);
  };
  set(ProgramLaneFact::NATIVE_SCAN_REGION, scan_stage::native::HasNativeScanRegion<Lane>::value);
  set(ProgramLaneFact::INDEX_BRIDGE, LaneIndexBridge<Lane>::available);
  set(ProgramLaneFact::INPUT_WRITE, LaneInputWrite<Lane>::available);
  set(ProgramLaneFact::OUTPUT_READ, HasOutputRead<Lane>::value);
  set(ProgramLaneFact::TENSORIZED_CARRIED_REGION, carried::HasTensorizedCarriedRegion<Lane>::value);
  set(ProgramLaneFact::FOLD_ORDER_HOST_CHUNKS, traits.foldOrder == LaneFoldOrder::HOST_CHUNKS);
  set(ProgramLaneFact::DATA_DEPENDENT_EXTENTS, traits.dataDependentExtents);
  set(ProgramLaneFact::CHUNKED_FOLD, kernel_templates::LaneChunkedFold<Lane>::value);
  set(ProgramLaneFact::FLOAT_ONLY_INDEX_ARITHMETIC, traits.floatOnlyIndexArithmetic);
  set(ProgramLaneFact::GUARD_NORMALIZED_INT32_CONTROLS, traits.guardNormalizedInt32Controls);
  set(ProgramLaneFact::INDEX_REGION_INT32, traits.holdsIndexRegion(DataType::INT32));
  set(ProgramLaneFact::INDEX_REGION_INT64, traits.holdsIndexRegion(DataType::INT64));
  set(ProgramLaneFact::WHOLE_SPACE_NORM_READY, traits.wholeSpaceNormReady);
  set(ProgramLaneFact::FOLDS_ORDER_FREE_INDEX_WHOLE, traits.foldsOrderFreeIndexWhole);
  set(ProgramLaneFact::RUNTIME_LOOP_ROUNDS, traits.runtimeLoopRounds);
  set(ProgramLaneFact::STAGE_LOOPS, traits.stageLoops);
  set(ProgramLaneFact::POSITIONS_ON_NARROW_CARRIER, traits.positionsOnNarrowCarrier);
  set(ProgramLaneFact::SCRATCH_RETYPE, HasScratchRetype<Lane>::value);
  set(ProgramLaneFact::WRITTEN_INPUTS_FIRST, traits.writtenInputsBeforeOutputs);
  return facts;
}

// What the table states for one dispatch on one lane (ProgramPrimitives.h documents each state and the order
// in which the declined states are decided). `tokens` is empty in every state but DECLARED.
enum class ProgramAnswerState : uint8_t {
  DECLARED = 0,
  KIND_UNDECLARED,
  STAGED_PART_UNDECLARED,
  DISPATCH_DECLINED,
  PRESENTATION_DECLINES,
  LANE_PREREQUISITE_DECLINES
};

struct ProgramAdmission {
  ProgramAnswerState state = ProgramAnswerState::KIND_UNDECLARED;
  std::vector<TensorOp> tokens;
};

// programAnswer(d, WHOLE or POSITION, the LANE conditions of `facts`, no per-call provider), defined in
// ProgramPrimitives.cpp. `wholeSpace` is LaneWholeSpace<Lane>::value of the admitting lane.
ProgramAdmission programAdmission(const RowDispatch& d, bool wholeSpace, ProgramLaneFacts facts);

// True for the three declined states (DISPATCH_DECLINED, PRESENTATION_DECLINES, LANE_PREREQUISITE_DECLINES).
// Defined in ProgramPrimitives.cpp.
bool programAnswerDeclined(ProgramAnswerState state);

// FOLD_ORDER_CHUNKED_FOR_CALL of `d` on a lane registered with `traits`: some stage of the dispatch
// (dispatchStages) folds, through a pass that reaches the chunk fold, a native order (dispatchFoldOrder) of more
// than one threadRange chunk -- exactly the order the chunk guards of admitKernelExprMapFold (MAP),
// admitStreamedReduce (REDUCE: a pass that is not an index pass, under passFoldOrder), admitStreamedNormPasses /
// admitStreamedNormParamOutput (NORM) and admitStreamedLossReduction (LOSS_REDUCTION: a loss with passes, over the
// whole-row order loss_stage::orderOf resolves) test. False for every other kind. Defined in RowDispatchStages.cpp; admission
// (RowDispatchTemplates.h admitStage) and the conformance probe's per-call provider ask this one function.
bool dispatchFoldOrderChunked(const RowDispatch& d, const LaneTableTraits& traits);

// programAdmission for the lane admission runs on: its presentation (LaneWholeSpace), its type facts read from
// the traits of the registered table admission holds (`tables.traits`; a production lane type has no static
// table of its own), REDUCE_EXPANDED from the mode of its tensor table, and `callFacts`, the per-call facts the
// family decides for THIS dispatch (zero for a family whose entries name none). `Tables` is KernelLane<Lane>.
// Every converted family hook asks the table through this one call, so no family restates the facts.
template <typename Lane, typename Tables>
ProgramAdmission programAdmissionOn(const RowDispatch& d, const Tables& tables, ProgramLaneFacts callFacts = 0) {
  ProgramLaneFacts facts = programLaneTypeFactsOf<Lane>(tables.traits) | callFacts;
  if (tables.tensors.mode(TensorOp::REDUCE) == TensorTokenMode::EXPAND)
    facts |= programLaneFactBit(ProgramLaneFact::REDUCE_EXPANDED);
  ProgramAdmission answer = programAdmission(d, LaneWholeSpace<Lane>::value, facts);
  // The tokens the lane SUPPLYs are asked first. The first token admission finds illegal decides the slot: a
  // supplied one admits the whole slot as one native region (kernelspec::nativeRegionAdmission), so whether another
  // token of the dispatch is emitted or rejected must not decide it, and neither may the order the table lists its
  // tokens in. Otherwise the table's order is kept.
  std::stable_partition(answer.tokens.begin(), answer.tokens.end(),
                        [&tables](TensorOp op) { return tables.tensors.mode(op) == TensorTokenMode::SUPPLY; });
  return answer;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_PROGRAM_ADMISSION_H
