/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_PAGEDKVAPPENDSTAGEHOOKS_H
#define LIBND4J_KERNELSPEC_PAGEDKVAPPENDSTAGEHOOKS_H

// Included from FamilyStageHooks.h in RowDispatch's context. This family has
// two real sinks per invocation -- output 0 (the key pool as updated) and input
// 1 (the independently typed value pool marked mutable by the op descriptor) --
// and three ordered stages: a carry that writes every element of output 0 from
// the key pool, the key scatter that overwrites the appended entries of output
// 0, and the value scatter. The plan allocates output 0 as a new dense array (a
// framework-allocated output is never a view of input 0) and the op is
// OP_TRAIT_FULLY_WRITING, so nothing fills output 0 before the program runs: a
// program that scattered alone would return whatever the plan's reused output
// buffer last held.

#include <graph/kernelspec/PagedKvAppendTemplates.h>

namespace sd {
namespace kernelspec {

inline KernelStages familyStages(FamilyTag<RowProgramKind::PAGED_KV_APPEND>, const RowDispatch& d,
                                  const LaneTableTraits&) {
  KernelStages stages;
  if (!d.pagedKvAppend.ok()) {
    stages.rejection = d.pagedKvAppend.reason;
    return stages;
  }
  stages.staged = true;
  const LongType elements = d.pagedKvAppend.elements;
  // Launch order, not part order: the carry writes every element of output 0
  // before the key scatter overwrites the appended entries (both write output
  // 0, so the second stage orders after the first); the value scatter touches
  // only the value-pool input. An empty pool has nothing to carry.
  if (d.pagedKvAppend.poolElements > 0)
    stages.stages.push_back(KernelStage{paged_kv_append_templates::kCarryPart, -1, d.pagedKvAppend.poolElements, 0,
                                        {}, d.slot.outputs.at(0).shape});
  stages.stages.push_back(KernelStage{paged_kv_append_templates::kKeyPart, -1, elements, 0, {},
                                      d.slot.inputs.at(0).shape});
  stages.stages.push_back(KernelStage{paged_kv_append_templates::kValuePart, -1, elements, 0, {},
                                      d.slot.inputs.at(1).shape});
  return stages;
}

inline void familyLaneTypes(FamilyTag<RowProgramKind::PAGED_KV_APPEND>, const RowDispatch& d,
                            const KernelStage& stage, LaneTypes& types) {
  types.row = nullptr;
  types.compute = d.pagedKvAppend.computeType;
  types.storage = stage.part == paged_kv_append_templates::kValuePart ? d.pagedKvAppend.valuePoolType
                                                                       : d.pagedKvAppend.keyPoolType;
  types.scalars.clear();
}

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::PAGED_KV_APPEND>, Lane& lane,
                             const KernelLane<Lane>& tables, const RowDispatch& d,
                             const KernelStages& stages, size_t s) {
  const PagedKvAppendProgram& program = d.pagedKvAppend;
  if (!program.ok()) return program.reason;
  if (s >= stages.stages.size()) return "paged_kv_append: no stage for this lane";
  // The program-primitive table states this family's lane prerequisites and tokens (ADR-0151 §7 STAGE 1;
  // ProgramPrimitives.cpp PAGED_KV_APPEND entries): a whole-space lane declines (per-element indexed input and
  // output stores), a position lane needs LANE_INDEX_BRIDGE and LANE_INPUT_WRITE, and the dispatch needs NARROW
  // when a scatter narrows its new entries into its pool's type (PAGED_KV_APPEND_NARROWS). The answer is the
  // dispatch's, so a NARROW the key or value scatter needs is asked at every stage; admission needs every stage
  // (admitSlot), so the outcome is the same as asking it at the narrowing stage alone.
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  switch (answer.state) {
    case ProgramAnswerState::DECLARED:
      break;
    case ProgramAnswerState::DISPATCH_DECLINED:
      return program.reason;
    case ProgramAnswerState::PRESENTATION_DECLINES:
      return std::string(tables.tensors.laneName()) +
             ": paged_kv_append requires per-element indexed input and output stores";
    case ProgramAnswerState::LANE_PREREQUISITE_DECLINES:
      if (!LaneIndexBridge<Lane>::available)
        return std::string(tables.tensors.laneName()) +
               ": paged_kv_append requires the scalar integral index bridge";
      return std::string(tables.tensors.laneName()) +
             ": paged_kv_append mutates the value pool through an input write, unsupported by this lane";
    case ProgramAnswerState::KIND_UNDECLARED:
    case ProgramAnswerState::STAGED_PART_UNDECLARED:
      THROW_EXCEPTION("paged_kv_append admission: the program-primitive table states no answer for this dispatch");
  }
  for (TensorOp op : answer.tokens) {
    const RouteVerdict token = kernel_templates::requireTokens(tables.tensors, {op});
    if (!token.empty()) return token;
  }
  const KernelStage& stage = stages.stages[s];
  const bool value = stage.part == paged_kv_append_templates::kValuePart;
  const DataType target = value ? program.valuePoolType : program.keyPoolType;
  LaneTypes types = dispatchLaneTypes(d, stage);
  types.row = nullptr;
  types.compute = program.computeType;
  types.storage = target;
  types.scalars.clear();
  return bindLaneTypes(lane, types);
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::PAGED_KV_APPEND>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  if constexpr (LaneWholeSpace<Lane>::value || !LaneInputWrite<Lane>::available ||
                !LaneIndexBridge<Lane>::available) {
    THROW_EXCEPTION("paged_kv_append reached emission on a lane without indexed mutable-input stores");
  } else {
    const auto& program = d.pagedKvAppend;
    if (!program.ok()) THROW_EXCEPTION(program.reason.c_str());
    const KernelStage& stage = stages.stages.at(s);
    // The carry depends on neither the new entries nor the page table: a call
    // with nothing to append (or an empty table) still returns the whole key
    // pool. familyStages plans it only for a non-empty pool.
    const bool carry = stage.part == paged_kv_append_templates::kCarryPart;
    if (!carry && (program.elements == 0 || program.numBlocks == 0 || program.maxBlocksPerSequence == 0)) {
      if (epilogue) epilogue();
      return;
    }
    kernel_templates::Emitter<Lane> emitter{lane, tables};
    const auto store = [&]() {
      if (carry) paged_kv_append_templates::emitCarry(program, io);
      else paged_kv_append_templates::emit(program, io, emitter, stage.part);
    };
    row_dispatch::storeMemberRegion(stage, io, store, epilogue);
    const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
    if (!restore.empty()) THROW_EXCEPTION(restore.c_str());
  }
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_PAGEDKVAPPENDSTAGEHOOKS_H
