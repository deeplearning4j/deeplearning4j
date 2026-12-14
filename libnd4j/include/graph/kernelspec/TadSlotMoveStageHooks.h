/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) Contributors to the Deeplearning4j project.
 ******************************************************************************/

// Included from FamilyStageHooks.h, in RowDispatch's context. A paired TAD
// move is an indexed-write program: all payload snapshots finish before any
// output stage starts. Destination ownership makes every output store unique.

#ifndef LIBND4J_KERNELSPEC_TAD_SLOT_MOVE_STAGE_HOOKS_H
#define LIBND4J_KERNELSPEC_TAD_SLOT_MOVE_STAGE_HOOKS_H

#include <graph/kernelspec/IndexedWriteStageHooks.h>

namespace sd {
namespace kernelspec {
namespace tad_slot_move {

struct Pair {
  int x = 0, z = 0;
  LongType elements = 0;
  std::vector<LongType> shape;
  DataType storage = DataType::UNKNOWN;
  ExprGraph address[2];
};
struct Program {
  std::vector<Pair> pairs;
  DataType index = DataType::INT32;
  std::string reason;
};

inline Program describe(const SlotDescriptor& s) {
  using namespace scatter_update_templates;
  Program p;
  auto reject = [&](const std::string& why) {
    p.reason = "TAD_SLOT_MOVE: " + why;
    return p;
  };
  if (s.iArgs.empty() || s.iArgs[0] <= 0 || s.iArgs[0] > static_cast<LongType>(s.inputs.size() / 3))
    return reject("positive payload count and three inputs per pair required");
  const int count = static_cast<int>(s.iArgs[0]);
  if (s.inputs.size() != static_cast<size_t>(3 * count) || s.outputs.size() != static_cast<size_t>(2 * count))
    return reject("paired x/z outputs and INT32 move vectors required");
  size_t argument = 1;
  for (int pair = 0; pair < count; ++pair) {
    const SlotOperand& x = s.inputs[pair];
    const SlotOperand& z = s.inputs[count + pair];
    const SlotOperand& moves = s.inputs[2 * count + pair];
    if (x.shape != z.shape || x.shape != s.outputs[pair].shape || x.shape != s.outputs[count + pair].shape ||
        x.type != z.type || x.type != s.outputs[pair].type || x.type != s.outputs[count + pair].type)
      return reject("payload/output shapes and storage must match within each pair");
    if (argument >= s.iArgs.size() || s.iArgs[argument] <= 0 ||
        s.iArgs[argument] > static_cast<LongType>(s.iArgs.size() - argument - 1))
      return reject("missing or truncated positive TAD dimension vector");
    const LongType dimensions = s.iArgs[argument++];
    std::vector<int> axes;
    for (LongType d = 0; d < dimensions; ++d) {
      const LongType axis = s.iArgs[argument++];
      if (axis < 0 || axis >= static_cast<LongType>(x.shape.size()) || isAxis(axes, static_cast<int>(axis)))
        return reject("TAD dimensions must be distinct nonnegative axes within rank");
      axes.push_back(static_cast<int>(axis));
    }
    // The native rank-one form addresses individual elements, not a full-vector TAD.
    if (x.shape.size() == 1) axes.clear();
    const LongType moveElements = moves.empty() ? 0 : moves.elements();
    if (moves.type != DataType::INT32 || moves.shape.size() > 1 || moveElements % 2 != 0)
      return reject("slot moves must be an even-length INT32 vector");
    Pair q;
    q.x = pair;
    q.z = count + pair;
    q.shape = x.shape;
    q.elements = x.empty() ? 0 : x.elements();
    q.storage = x.type;
    if (!fitsInt32Positions({{2, q.elements}})) p.index = DataType::INT64;
    std::vector<LongType> inner, outer;
    for (size_t a = 0; a < x.shape.size(); ++a)
      (isAxis(axes, static_cast<int>(a)) ? inner : outer).push_back(x.shape[a]);
    LongType slots = 1;
    for (LongType extent : outer) slots *= extent;
    bool onePayload = x.id != SlotOperand::kUnwiredOperand && x.id == z.id;
    for (const auto& views : s.sameInputViews)
      if (views.first == pair && views.second == count + pair) onePayload = true;
    const LongType slotIds = onePayload ? slots : 2 * slots;
    const LongType moveCount = moveElements / 2;
    if (q.elements != 0 && moveCount != 0 &&
        (!moves.valuesKnown || moves.values.size() != static_cast<size_t>(moveElements)))
      return reject("move plan must be a described constant so bounds and unique destinations can be validated");
    if (q.elements != 0 && moveCount > slotIds) return reject("more moves than payload slots");
    std::vector<LongType> sources, destinations;
    if (q.elements != 0) {
      for (LongType m = 0; m < moveElements; ++m) {
        const double value = moves.values[static_cast<size_t>(m)];
        if (!(value >= 0 && value < static_cast<double>(slotIds) && value <= 2147483647.0))
          return reject("slot id outside the payload slot space");
        const LongType id = static_cast<LongType>(value);
        if (value != static_cast<double>(id)) return reject("nonintegral slot id");
        if (m < moveCount) sources.push_back(id);
        else {
          for (LongType previous : destinations)
            if (previous == id) return reject("destination slot is written twice");
          destinations.push_back(id);
        }
      }
    }
    for (int output = 0; output < 2; ++output) {
      ExprGraph& g = q.address[output];
      const Expr position = g.input(0);
      const auto digits = indexDigits(g, position, q.shape);
      std::vector<Expr> innerDigits, outerDigits;
      for (size_t a = 0; a < digits.size(); ++a)
        (isAxis(axes, static_cast<int>(a)) ? innerDigits : outerDigits).push_back(digits[a]);
      const Expr tad = indexCompose(g, outerDigits, rowMajorWeights(outer));
      const Expr element = indexCompose(g, innerDigits, rowMajorWeights(inner));
      const int payload = onePayload ? 0 : output;
      const Expr target = tad + exactIndexLiteral(g, payload * slots);
      Expr source = position + exactIndexLiteral(g, payload * q.elements);
      for (size_t m = 0; m < sources.size(); ++m) {
        const LongType sourcePayload = sources[m] / slots;
        const Expr moved = tadElement(g, q.shape, axes, sources[m] % slots, element) +
                           exactIndexLiteral(g, sourcePayload * q.elements);
        source = select(eq(target, exactIndexLiteral(g, destinations[m])), moved, source);
      }
      // Both scratch reads are in range; SELECT never speculatively reads past a payload.
      const Expr inX = source < exactIndexLiteral(g, q.elements);
      g.setRoot(indexRemainder(g, source, std::max<LongType>(1, q.elements)));
      g.addOutput(inX);
    }
    p.pairs.push_back(std::move(q));
  }
  if (argument != s.iArgs.size()) return reject("unexpected trailing dimension arguments");
  return p;
}

inline std::string wholeSpaceReason(const char* lane) {
  return std::string(lane) + ": TAD_SLOT_MOVE requires per-position TAKE over stage scratch; whole-space operands have no scratch address space";
}

// What stage `stage` of `program` reaches: the storage it TAKEs, the (index, storage) region it binds and, for an output
// stage (stage.part % 4 >= 2), its pair's address graph address[stage.part % 4 - 2] (one input, no predicate, in the
// program's index type). A snapshot stage (stage.part % 4 < 2) lists no graph. The one place the stage -> graph choice
// and the ask's arguments are stated: admitFamilyStage walks this very record, and the program-primitive table reads
// it. The returned record points into `program`, which must outlive it.
inline ProgramStageUse use(const Program& program, const KernelStage& stage) {
  const Pair& q = program.pairs.at(static_cast<size_t>(stage.part / 4));
  ProgramStageUse stageUse;
  stageUse.takes.push_back(q.storage);
  stageUse.regions.push_back({program.index, q.storage});
  if (stage.part % 4 >= 2)
    stageUse.graph("TAD move address", q.address[stage.part % 4 - 2], 1, false, program.index, q.storage);
  return stageUse;
}

}  // namespace tad_slot_move

inline KernelStages familyStages(FamilyTag<RowProgramKind::TAD_SLOT_MOVE>, const RowDispatch& d,
                                 const LaneTableTraits& traits) {
  KernelStages stages;
  const auto p = tad_slot_move::describe(d.slot);
  if (!p.reason.empty()) { stages.rejection = p.reason; return stages; }
  if (traits.wholeSpace) { stages.rejection = tad_slot_move::wholeSpaceReason("whole-space lane"); return stages; }
  stages.staged = true;
  for (size_t pair = 0; pair < p.pairs.size(); ++pair) {
    const auto& q = p.pairs[pair];
    for (int payload = 0; payload < 2; ++payload) {
      stages.scratch.push_back(KernelScratch{std::max<LongType>(1, q.elements), q.storage});
      stages.stages.push_back(KernelStage{static_cast<int>(4 * pair) + payload, -1, q.elements, 0,
                                          {static_cast<int>(2 * pair + payload)}, {q.elements}});
    }
  }
  for (size_t pair = 0; pair < p.pairs.size(); ++pair)
    for (int payload = 0; payload < 2; ++payload)
      stages.stages.push_back(KernelStage{static_cast<int>(4 * pair) + 2 + payload, -1, p.pairs[pair].elements, 0,
                                          {static_cast<int>(2 * pair), static_cast<int>(2 * pair + 1)},
                                          {p.pairs[pair].elements}});
  return stages;
}

inline void familyLaneTypes(FamilyTag<RowProgramKind::TAD_SLOT_MOVE>, const RowDispatch& d, const KernelStage& stage,
                             LaneTypes& types) {
  const auto p = tad_slot_move::describe(d.slot);
  types.row = nullptr;
  types.compute = p.index;
  types.storage = p.pairs.at(static_cast<size_t>(stage.part / 4)).storage;
  types.scalars.clear();
}

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::TAD_SLOT_MOVE>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  // The program-primitive table states this family's presentation and tokens (ADR-0151 §7 STAGE 1;
  // ProgramPrimitives.cpp TAD_SLOT_MOVE entries): a whole-space lane declines every dispatch, a position lane
  // asks OFFSET, TAKE and SELECT. The answer is the dispatch's, so SELECT (which only the output stages, the
  // ones listing the address graph, use) is asked at every stage; every pair has output stages and admission
  // needs every stage (admitSlot), so the outcome is the same as asking it at the output stages alone.
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  if constexpr (LaneWholeSpace<Lane>::value) {
    if (!programAnswerDeclined(answer.state))
      THROW_EXCEPTION("tad_slot_move admission: the program-primitive table admits a whole-space lane");
    return tad_slot_move::wholeSpaceReason(tables.tensors.laneName());
  }
  const auto p = tad_slot_move::describe(d.slot);
  if (!p.reason.empty()) return p.reason;
  if (answer.state != ProgramAnswerState::DECLARED)
    THROW_EXCEPTION("tad_slot_move admission: the program-primitive table states no answer for this dispatch");
  const auto& stage = stages.stages.at(s);
  const auto& q = p.pairs.at(static_cast<size_t>(stage.part / 4));
  const ProgramStageUse stageUse = tad_slot_move::use(p, stage);
  RouteVerdict why = indexed_write::admitUse(lane, tables, d, stage, stageUse, answer.tokens);
  if (why.empty()) why = indexed_write::admitPosition(lane, tables, d, stage, {stage.rows}, p.index, q.storage);
  return why;
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::TAD_SLOT_MOVE>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  if constexpr (LaneWholeSpace<Lane>::value) {
    THROW_EXCEPTION(tad_slot_move::wholeSpaceReason(tables.tensors.laneName()).c_str());
  } else {
    using Value = typename Lane::Value;
    using Store = indexed_write::StageStore<Value>;
    const auto p = tad_slot_move::describe(d.slot);
    if (!p.reason.empty()) THROW_EXCEPTION(p.reason.c_str());
    const auto& stage = stages.stages.at(s);
    const auto& q = p.pairs.at(static_cast<size_t>(stage.part / 4));
    const std::vector<LongType> shape{stage.rows};
    auto regions = indexed_write::bindRegions(lane, tables, d, stage, io, shape);
    auto index = regions.at(p.index, q.storage);
    const Value position = index.position(shape);
    if (stage.part % 4 < 2) {
      const Value value = index.take(stage.part % 4 == 0 ? q.x : q.z, position, shape, q.storage);
      indexed_write::restoreTypes(lane, d, stage);
      indexed_write::storeStage(d, stage, io, std::vector<Store>{Store{true, 0, value}}, epilogue);
    } else {
      std::vector<uint8_t> boolean;
      const auto address = index.mapAll(q.address[stage.part % 4 - 2], {position}, shape, boolean);
      const Value x = index.take(regions.scratch(0), address.at(0), shape, q.storage);
      const Value z = index.take(regions.scratch(1), address.at(0), shape, q.storage);
      const Value value = index.select(address.at(1), x, z);
      indexed_write::restoreTypes(lane, d, stage);
      indexed_write::storeStage(d, stage, io,
          std::vector<Store>{Store{false, stage.part % 4 == 2 ? q.x : q.z, value}}, epilogue);
    }
  }
}

}  // namespace kernelspec
}  // namespace sd
#endif  // LIBND4J_KERNELSPEC_TAD_SLOT_MOVE_STAGE_HOOKS_H
