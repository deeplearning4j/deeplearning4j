/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) Contributors to the Deeplearning4j project.
 ******************************************************************************/

// Included from FamilyStageHooks.h, in RowDispatch's context. An
// INDEPENDENT_COPY program is the plainest row kind: one typed domain per
// input/output pair, each pair's stage TAKEing its own storage type at its
// own position and storing it, unchanged, to the matching output. No
// ExprGraph, no fold, no scratch. RowDispatch::storageOnly() (RowDispatch.h)
// is true for this kind alone, so the central device-type and
// float-environment checks (laneTypesRejection) bind only the pair's
// storage and ignore the index type carried as `compute`.

#ifndef LIBND4J_KERNELSPEC_INDEPENDENT_COPY_STAGE_HOOKS_H
#define LIBND4J_KERNELSPEC_INDEPENDENT_COPY_STAGE_HOOKS_H

#include <graph/kernelspec/IndexedWriteStageHooks.h>

namespace sd {
namespace kernelspec {
namespace independent_copy {

struct Pair {
  int input = 0;
  int output = 0;
  LongType elements = 0;
  DataType storage = DataType::UNKNOWN;
  // Decided per pair, independently of every other pair: ADR-0141's "one
  // strided element address" never shares a domain across pairs here.
  DataType index = DataType::INT32;
};
struct Program {
  std::vector<Pair> pairs;
  std::string reason;
};

inline Program describe(const SlotDescriptor& s) {
  Program p;
  auto reject = [&](const std::string& why) {
    p.reason = "INDEPENDENT_COPY: " + why;
    return p;
  };
  if (s.inputs.empty() || s.inputs.size() != s.outputs.size())
    return reject("one output per input required, at least one pair");
  for (size_t i = 0; i < s.inputs.size(); ++i) {
    const SlotOperand& input = s.inputs[i];
    const SlotOperand& output = s.outputs[i];
    if (input.shape != output.shape || input.type != output.type)
      return reject("pair " + std::to_string(i) + " input/output shape and storage must match");
    Pair pair;
    pair.input = static_cast<int>(i);
    pair.output = static_cast<int>(i);
    pair.elements = input.elements();
    pair.storage = input.type;
    pair.index = fitsInt32Positions({{pair.elements}}) ? DataType::INT32 : DataType::INT64;
    p.pairs.push_back(pair);
  }
  return p;
}

inline std::string wholeSpaceReason(const char* lane) {
  return std::string(lane) +
         ": INDEPENDENT_COPY requires per-position TAKE over its own pair's storage; whole-space operands have no "
         "per-position address";
}

}  // namespace independent_copy

inline KernelStages familyStages(FamilyTag<RowProgramKind::INDEPENDENT_COPY>, const RowDispatch& d,
                                 const LaneTableTraits& traits) {
  KernelStages stages;
  const auto p = independent_copy::describe(d.slot);
  if (!p.reason.empty()) { stages.rejection = p.reason; return stages; }
  if (traits.wholeSpace) { stages.rejection = independent_copy::wholeSpaceReason("whole-space lane"); return stages; }
  stages.staged = p.pairs.size() > 1;
  for (size_t i = 0; i < p.pairs.size(); ++i)
    stages.stages.push_back(KernelStage{static_cast<int>(i), -1, p.pairs[i].elements, 0, {}});
  return stages;
}

inline void familyLaneTypes(FamilyTag<RowProgramKind::INDEPENDENT_COPY>, const RowDispatch& d,
                            const KernelStage& stage, LaneTypes& types) {
  const auto p = independent_copy::describe(d.slot);
  const auto& pair = p.pairs.at(static_cast<size_t>(stage.part));
  types.row = nullptr;
  types.compute = pair.index;
  types.storage = pair.storage;
  types.scalars.clear();
}

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::INDEPENDENT_COPY>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  // The program-primitive table states this family's presentation and tokens (ADR-0151 §7 STAGE 1;
  // ProgramPrimitives.cpp INDEPENDENT_COPY entries): a whole-space lane declines every dispatch, a position lane
  // asks OFFSET and TAKE.
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  if constexpr (LaneWholeSpace<Lane>::value) {
    if (!programAnswerDeclined(answer.state))
      THROW_EXCEPTION("independent_copy admission: the program-primitive table admits a whole-space lane");
    return independent_copy::wholeSpaceReason(tables.tensors.laneName());
  }
  const auto p = independent_copy::describe(d.slot);
  if (!p.reason.empty()) return p.reason;
  if (answer.state != ProgramAnswerState::DECLARED)
    THROW_EXCEPTION("independent_copy admission: the program-primitive table states no answer for this dispatch");
  const auto& stage = stages.stages.at(s);
  const auto& pair = p.pairs.at(static_cast<size_t>(stage.part));
  ProgramStageUse use;
  use.takes.push_back(pair.storage);
  use.regions.push_back({pair.index, pair.storage});
  RouteVerdict why = indexed_write::admitUse(lane, tables, d, stage, use, answer.tokens);
  if (why.empty())
    why = indexed_write::admitPosition(lane, tables, d, stage, {stage.rows}, pair.index, pair.storage);
  return why;
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::INDEPENDENT_COPY>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  if constexpr (LaneWholeSpace<Lane>::value) {
    THROW_EXCEPTION(independent_copy::wholeSpaceReason(tables.tensors.laneName()).c_str());
  } else {
    using Value = typename Lane::Value;
    using Store = indexed_write::StageStore<Value>;
    const auto p = independent_copy::describe(d.slot);
    if (!p.reason.empty()) THROW_EXCEPTION(p.reason.c_str());
    const auto& stage = stages.stages.at(s);
    const auto& pair = p.pairs.at(static_cast<size_t>(stage.part));
    const std::vector<LongType> shape{stage.rows};
    auto regions = indexed_write::bindRegions(lane, tables, d, stage, io, shape);
    auto region = regions.at(pair.index, pair.storage);
    const Value position = region.position(shape);
    const Value value = region.take(pair.input, position, shape, pair.storage);
    indexed_write::restoreTypes(lane, d, stage);
    indexed_write::storeStage(d, stage, io, std::vector<Store>{Store{false, pair.output, value}}, epilogue);
  }
}

}  // namespace kernelspec
}  // namespace sd
#endif  // LIBND4J_KERNELSPEC_INDEPENDENT_COPY_STAGE_HOOKS_H
