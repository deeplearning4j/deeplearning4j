/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

// The FamilyStageDispatch.h hooks of the indexed-write family:
// RowProgramKind::ORDER (OrderTemplates.h), SCATTER_UPDATE
// (ScatterUpdateTemplates.h / ScatterUpdateOwnerComputesTemplate.h) and
// COMPACTION (CompactionTemplates.h).
//
// None of the three stores at a data-dependent position. Each stage writes
// its own position -- an output element or a stage scratch element -- and
// every data-dependent read is a TAKE at a position the program's ExprGraphs
// computed:
//
//   ORDER           SEED, a stage loop of {STEP, COPY} running a bitonic
//                   network over INT64 indices under the composite (key,
//                   original index) order, then GATHER writes each output
//                   position from its ordered index (OrderTemplates.h).
//                   in_top_k is one MEMBERSHIP stage.
//   SCATTER_UPDATE  one owner-computes stage: each z element folds the
//                   entries of the group naming its TAD, in order.
//   SCATTER_INDEX   one owner-computes stage: each z element LOOPs over the
//                   index rows and folds the ones naming its target
//                   (ScatterIndexTemplates.h).
//   COMPACTION      flags, a Hillis-Steele prefix, then gathers by binary
//                   search over the prefix (CompactionTemplates.h).
//
// Admission reads the lane's tables only: the TensorOp tokens a stage runs,
// TAKE's covered storage types, every type binding the stage's regions use
// and every ExprGraph through admitGraph. Emission runs the same program;
// a refusal there is a lane defect (THROW).
//
// Included only from FamilyStageHooks.h, inside RowDispatch.h's context.

#ifndef LIBND4J_KERNELSPEC_INDEXED_WRITE_STAGE_HOOKS_H
#define LIBND4J_KERNELSPEC_INDEXED_WRITE_STAGE_HOOKS_H

#include <graph/kernelspec/CarriedStageHooks.h>
#include <graph/kernelspec/CompactionTemplates.h>
#include <graph/kernelspec/OrderTemplates.h>
#include <graph/kernelspec/ScatterIndexTemplates.h>
#include <graph/kernelspec/ScatterUpdateOwnerComputesTemplate.h>
#include <graph/kernelspec/ScatterUpdateTemplates.h>

#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

KernelStages familyStages(FamilyTag<RowProgramKind::ORDER>, const RowDispatch& dispatch, const LaneTableTraits& traits);
KernelStages familyStages(FamilyTag<RowProgramKind::SCATTER_UPDATE>, const RowDispatch& dispatch,
                          const LaneTableTraits& traits);
KernelStages familyStages(FamilyTag<RowProgramKind::COMPACTION>, const RowDispatch& dispatch,
                          const LaneTableTraits& traits);
KernelStages familyStages(FamilyTag<RowProgramKind::SCATTER_INDEX>, const RowDispatch& dispatch,
                          const LaneTableTraits& traits);
void familyLaneTypes(FamilyTag<RowProgramKind::ORDER>, const RowDispatch& dispatch, const KernelStage& stage,
                     LaneTypes& types);
void familyLaneTypes(FamilyTag<RowProgramKind::SCATTER_INDEX>, const RowDispatch& dispatch, const KernelStage& stage,
                     LaneTypes& types);
void familyLaneTypes(FamilyTag<RowProgramKind::SCATTER_UPDATE>, const RowDispatch& dispatch, const KernelStage& stage,
                     LaneTypes& types);
void familyLaneTypes(FamilyTag<RowProgramKind::COMPACTION>, const RowDispatch& dispatch, const KernelStage& stage,
                     LaneTypes& types);

// The central programs of a dispatch, from its contracts and its operand
// descriptors.
OrderProgram dispatchOrderProgram(const RowDispatch& dispatch);
ScatterUpdateProgram dispatchScatterUpdateProgram(const RowDispatch& dispatch);
CompactionProgram dispatchCompactionProgram(const RowDispatch& dispatch);
ScatterIndexProgram dispatchScatterIndexProgram(const RowDispatch& dispatch);

// The TensorOp tokens each COMPACTION stage's program runs. ORDER, SCATTER_UPDATE and SCATTER_INDEX admission
// read theirs from the program-primitive table (programAdmissionOn, ADR-0151 §7).
std::vector<TensorOp> compactionStageTokens(const CompactionProgram& program, CompactionPart part);

namespace indexed_write {

// One typed region: the lane's tokens under one (compute, storage) binding.
template <typename Lane>
struct Region {
  using Value = typename Lane::Value;
  row_dispatch::TypedRegionEmitter<Lane> typed;

  Value fill(const std::vector<LongType>& shape, double constant) { return typed.fill(shape, constant); }
  Value widen(const Value& value, DataType type) { return typed.widen(value, type); }
  Value narrow(const Value& value, DataType type) { return typed.narrow(value, type); }
  Value narrowFrom(const Value& value, DataType type, DataType from) {
    return typed.emitter().narrow(value, type, from);
  }
  Value broadcast(const Value& value, const std::vector<LongType>& shape) { return typed.broadcast(value, shape); }
  Value reshape(const Value& value, const std::vector<LongType>& shape) { return typed.reshape(value, shape); }
  Value select(const Value& mask, const Value& a, const Value& b) { return typed.select(mask, a, b); }
  Value take(int stream, const Value& at, const std::vector<LongType>& shape, DataType type) {
    return typed.take(stream, at, shape, type);
  }
  Value map(const ExprGraph& graph, std::vector<Value> inputs, const std::vector<LongType>& shape) {
    return typed.map(graph, std::move(inputs), shape);
  }
  std::vector<Value> mapAll(const ExprGraph& graph, std::vector<Value> inputs, const std::vector<LongType>& shape,
                            std::vector<uint8_t>& boolean) {
    return typed.mapAll(graph, std::move(inputs), shape, boolean);
  }
  std::vector<Value> loop(LongType count, std::vector<Value> initial,
                          const typename TensorTokenArgs<Value>::Body& body) {
    return typed.loop(count, std::move(initial), body);
  }
  // ADR-0194: `rounds` (a run-time [1] count) rounds of `body`.
  std::vector<Value> loopRuntime(const Value& rounds, std::vector<Value> initial,
                                 const typename TensorTokenArgs<Value>::Body& body) {
    return typed.loopRuntime(rounds, std::move(initial), body);
  }
  // The stage's own C-order position over `shape`.
  Value position(const std::vector<LongType>& shape) {
    return typed.emitter().offset(shape, rowMajorWeights(shape), 0);
  }
  // The kernel status record statement (RowDispatch.h section (l)) under this
  // region's binding: a SCATTER_INDEX program that checks its indices claims
  // it with its first refused row (ScatterIndexTemplates.h). Only a
  // DEVICE-memory lane's dispatch carries a status code
  // (dispatchRecordsKernelStatus), and every DEVICE lane implements the
  // statement (the catalog gate's KERNEL_STATUS_GAP), so reaching the throw is
  // a registration defect the gate already reports.
  void recordKernelStatus(const Value& refuse, int32_t code, const Value& at, const Value& limit) {
    if constexpr (LaneKernelStatus<Lane>::available) {
      const kernel_templates::Emitter<Lane> e = typed.emitter();
      if (e.enter) e.enter();
      typed.lane.recordKernelStatus(refuse, code, at, limit);
    } else {
      THROW_EXCEPTION("scatter: a lane without recordKernelStatus reached a checked scatter on device memory "
                      "(KERNEL_STATUS_GAP)");
    }
  }
};

// OrderTemplates.h's region concept over one dispatch stage: kernel input i
// is stream i; the stage's local scratch j is stream `scratchStreams + j`.
template <typename Lane>
struct Regions {
  using Value = typename Lane::Value;
  Lane& lane;
  const KernelLane<Lane>& tables;
  LaneTypes base;
  std::vector<LongType> shape;
  int scratchStreams = 0;

  Region<Lane> at(DataType compute, DataType storage) const {
    LaneTypes types = base;
    types.row = nullptr;
    types.compute = compute;
    types.storage = storage;
    types.scalars.clear();
    return Region<Lane>{row_dispatch::TypedRegionEmitter<Lane>{lane, tables, types}};
  }
  Region<Lane> atCompute(DataType compute, DataType storage) const {
    LaneTypes types = base;
    types.row = nullptr;
    types.compute = compute;
    types.storage = storage;
    types.storageOnly = false;
    types.scalars.clear();
    return Region<Lane>{row_dispatch::TypedRegionEmitter<Lane>{lane, tables, types}};
  }
  int input(int kernelInput) const { return kernelInput; }
  int scratch(int local) const { return scratchStreams + local; }
};

// Empty when the lane's tables run every token, TAKE type, region and graph
// `use` lists; otherwise the first one they do not, in the tables' words.
template <typename Lane>
RouteVerdict admitUse(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
                     const ProgramStageUse& use, const std::vector<TensorOp>& tokens) {
  for (TensorOp op : tokens) {
    RouteVerdict why = kernel_templates::requireTokens(tables.tensors, {op});
    if (!why.empty()) return why;
  }
  for (const SlotOperand& operand : d.slot.inputs)
    if (operand.quantFormat != QuantFormat::NONE)
      return std::string(tables.tensors.laneName()) + ": " + rowProgramKindName(d.kind) +
             " reads its operands at element positions; a block-quantized operand has none";
  for (DataType type : use.takes)
    if (!tables.tensors.coversType(TensorOp::TAKE, type))
      return std::string(tables.tensors.laneName()) + " TAKE does not translate " + DataTypeUtils::asString(type) +
             " storage";
  const DeviceProfile& device = row_dispatch::admissionDevice(d);
  RouteVerdict why;
  // A region the device cannot carry ends the walk at the restore below, like a binding the lane declines: an earlier
  // region's binding must not outlive this admission.
  for (const ProgramRegion& region : use.regions) {
    if (region.compute == DataType::INT64 && !device.hasOrLegalizes(DeviceCapability::INT64)) {
      why = std::string(rowProgramKindName(d.kind)) + " addresses in exact INT64, which the device lacks";
      break;
    }
    if (!device.computesIn(region.compute)) {
      why = std::string(rowProgramKindName(d.kind)) + " computes in " + DataTypeUtils::asString(region.compute) +
            ", which the device does not";
      break;
    }
    LaneTypes types = dispatchLaneTypes(d, stage);
    types.row = nullptr;
    types.compute = region.compute;
    types.storage = region.storage;
    types.scalars.clear();
    why = bindLaneTypes(lane, types);
    if (!why.empty()) break;
  }
  if (why.empty()) {
    for (const ProgramRegionGraph& graph : use.graphs) {
      LaneTypes types = dispatchLaneTypes(d, stage);
      types.row = nullptr;
      types.compute = graph.region.compute;
      types.storage = graph.region.storage;
      types.storageOnly = false;
      types.scalars.clear();
      why = bindLaneTypes(lane, types);
      if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, *graph.graph, graph.inputs, graph.predicate);
      if (!why.empty()) {
        why = graph.role + ": " + why;
        break;
      }
    }
  }
  const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  return !why.empty() ? why : restore;
}

// The stage's regions, with every kernel input and stage scratch bound as a
// TAKE stream.
template <typename Lane>
Regions<Lane> bindRegions(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
                          DispatchIO<Lane>& io, const std::vector<LongType>& shape) {
  using Value = typename Lane::Value;
  using Index = typename Lane::Index;
  DispatchIO<Lane>* pio = &io;
  // ADR-0194: a dispatch with a SHAPE_TABLE decomposes every operand position
  // through the extents of the call being run.
  row_dispatch::readShapeTableExtents(lane, d, io);
  for (size_t input = 0; input < d.slot.inputs.size(); ++input) {
    const std::vector<LongType> operand = d.slot.inputs[input].shape;
    const int stream = static_cast<int>(input);
    lane.bindStream(stream, [pio, stream, operand](Index at, char order) -> Value {
      if constexpr (LaneWholeSpace<Lane>::value) return pio->read(stream, {});
      else return pio->read(stream, pio->inputCoordinates(stream, operand, at, order));
    });
  }
  // ADR-0194: a SHAPE_TABLE runtime operand is one dense vector of words; a
  // program TAKEs a word at its (constant) position.
  for (size_t state = 0; state < d.runtimeState.size(); ++state) {
    if (runtimeStateContent(d, state) != RuntimeStateContent::SHAPE_TABLE) continue;
    const int stream = static_cast<int>(d.slot.inputs.size() + state);
    lane.bindStream(stream, [pio, stream](Index at, char) -> Value {
      if constexpr (LaneWholeSpace<Lane>::value) return pio->read(stream, {});
      else return pio->read(stream, {at});
    });
  }
  const int scratchStreams = static_cast<int>(d.slot.inputs.size() + d.runtimeState.size());
  if constexpr (!LaneWholeSpace<Lane>::value) {
    for (size_t local = 0; local < stage.scratch.size(); ++local) {
      const int scratch = pio->scratchSlot(stage.scratch.at(local));
      lane.bindStream(scratchStreams + static_cast<int>(local),
                      [pio, scratch](Index at, char) -> Value { return pio->lane.loadScratch(scratch, at); });
    }
  }
  return Regions<Lane>{lane, tables, dispatchLaneTypes(d, stage), shape, scratchStreams};
}

// Stores `stores` (kernel output or local scratch, at the stage's own
// position) in the region that owns them, then the range epilogue.
template <typename Lane, typename Store>
void storeStage(const RowDispatch& d, const KernelStage& stage, DispatchIO<Lane>& io, const std::vector<Store>& stores,
                const std::function<void()>& epilogue) {
  row_dispatch::storeMemberRegion(stage, io, [&]() {
    for (const Store& store : stores) {
      if constexpr (LaneWholeSpace<Lane>::value) {
        if (store.scratch) THROW_EXCEPTION("a whole-space lane has no stage scratch");
        io.write(store.target, {}, store.value);
      } else if (store.scratch) {
        io.lane.storeScratch(io.scratchSlot(stage.scratch.at(static_cast<size_t>(store.target))), io.row(),
                             store.value);
      } else {
        io.write(store.target,
                 io.outputCoordinates(store.target, d.slot.outputs.at(static_cast<size_t>(store.target)).shape,
                                      io.row(), 'c'),
                 store.value);
      }
    }
  }, epilogue);
}

template <typename Lane>
void restoreTypes(Lane& lane, const RowDispatch& d, const KernelStage& stage) {
  const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  if (!restore.empty()) THROW_EXCEPTION(restore.c_str());
}

// Region::position's OFFSET admitted centrally (kernel_templates::admitOffset)
// under the same (compute, storage) region binding Regions::at gives it, so
// its emission-time span check cannot fire for an admitted stage.
template <typename Lane>
RouteVerdict admitPosition(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
                          const std::vector<LongType>& shape, DataType compute, DataType storage) {
  LaneTypes types = dispatchLaneTypes(d, stage);
  types.row = nullptr;
  types.compute = compute;
  types.storage = storage;
  types.scalars.clear();
  RouteVerdict why = bindLaneTypes(lane, types);
  if (why.empty()) why = kernel_templates::admitOffset(lane, tables, shape, rowMajorWeights(shape), 0, compute);
  const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  return why.empty() ? restore : why;
}

template <typename Value>
struct StageStore {
  bool scratch = false;
  int target = 0;
  Value value;
};

inline std::string wholeSpaceReason(const char* laneName, RowProgramKind kind) {
  return std::string(laneName) + " holds whole operands; " + rowProgramKindName(kind) +
         " runs per-position stages over stage scratch with LOOP";
}

}  // namespace indexed_write

// ── ORDER ───────────────────────────────────────────────────────────────────

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::ORDER>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  if constexpr (LaneWholeSpace<Lane>::value) {
    const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
    if (!programAnswerDeclined(answer.state))
      THROW_EXCEPTION("ORDER admission: the program-primitive table admits a whole-space lane");
    return indexed_write::wholeSpaceReason(tables.tensors.laneName(), d.kind);
  } else {
    const OrderProgram program = dispatchOrderProgram(d);
    if (!program.supported()) return program.reason;
    // The table's answer for the dispatch is every stage's token list: an always-false in_top_k membership is
    // the program's only stage, and every stage of any other program runs the same list.
    const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
    if (answer.state != ProgramAnswerState::DECLARED)
      THROW_EXCEPTION("ORDER admission: the program-primitive table states no answer for this dispatch");
    const KernelStage& stage = stages.stages.at(s);
    const auto part = static_cast<OrderStage>(stage.part);
    const RouteVerdict why = indexed_write::admitUse(lane, tables, d, stage, program.use(part), answer.tokens);
    if (!why.empty()) return why;
    return indexed_write::admitPosition(lane, tables, d, stage, std::vector<LongType>{stage.rows}, DataType::INT64,
                                        DataType::INT64);
  }
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::ORDER>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  if constexpr (LaneWholeSpace<Lane>::value) {
    const std::string message = indexed_write::wholeSpaceReason(tables.tensors.laneName(), d.kind);
    THROW_EXCEPTION(message.c_str());
  } else {
    using Value = typename Lane::Value;
    using Store = indexed_write::StageStore<Value>;
    const OrderProgram program = dispatchOrderProgram(d);
    if (!program.supported()) THROW_EXCEPTION(program.reason.c_str());
    const KernelStage& stage = stages.stages.at(s);
    const std::vector<LongType> shape{stage.rows};
    auto regions = indexed_write::bindRegions(lane, tables, d, stage, io, shape);
    const Value position = regions.at(DataType::INT64, DataType::INT64).position(shape);
    std::vector<Store> stores;
    // A network stage stores only stage scratch, at its own position (OrderScratch is the stage-local index).
    const auto scratchStores = [&stores](const std::vector<std::pair<int, Value>>& values) {
      for (const auto& value : values) stores.push_back(Store{true, value.first, value.second});
    };
    const auto part = static_cast<OrderStage>(stage.part);
    switch (part) {
      case OrderStage::SEED:
        scratchStores(emitOrderSeed(regions, program, position));
        break;
      case OrderStage::STEP:
      case OrderStage::SELECT_STEP: {
        const OrderNetwork& network = program.network(part);
        stores.push_back(Store{true, network.to, emitOrderStep(regions, program, network, position)});
        break;
      }
      case OrderStage::COPY:
      case OrderStage::SELECT_COPY:
        scratchStores(emitOrderCopy(regions, program.network(part), position));
        break;
      case OrderStage::SELECT_SEED:
        scratchStores(emitOrderSelectionSeed(regions, program, position));
        break;
      case OrderStage::GATHER:
        for (const auto& output : emitOrderGather(regions, program, position))
          stores.push_back(Store{false, output.first, output.second});
        break;
      case OrderStage::MEMBERSHIP:
        stores.push_back(Store{false, program.membership.output, emitTopKMembership(regions, program.membership, position)});
        break;
    }
    indexed_write::restoreTypes(lane, d, stage);
    indexed_write::storeStage(d, stage, io, stores, epilogue);
  }
}

// ── SCATTER_UPDATE ──────────────────────────────────────────────────────────

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::SCATTER_UPDATE>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  const ScatterUpdateProgram program = dispatchScatterUpdateProgram(d);
  if (!program.supported()) return program.reason;
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  if (answer.state != ProgramAnswerState::DECLARED)
    THROW_EXCEPTION("SCATTER_UPDATE admission: the program-primitive table states no answer for this dispatch");
  const KernelStage& stage = stages.stages.at(s);
  const RouteVerdict why = indexed_write::admitUse(lane, tables, d, stage, program.use(), answer.tokens);
  if (!why.empty()) return why;
  const std::vector<LongType> shape =
      LaneWholeSpace<Lane>::value ? program.shape : std::vector<LongType>{stage.rows};
  return indexed_write::admitPosition(lane, tables, d, stage, shape, program.index, program.storage);
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::SCATTER_UPDATE>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  using Store = indexed_write::StageStore<Value>;
  const ScatterUpdateProgram program = dispatchScatterUpdateProgram(d);
  if (!program.supported()) THROW_EXCEPTION(program.reason.c_str());
  const KernelStage& stage = stages.stages.at(s);
  const std::vector<LongType> shape =
      LaneWholeSpace<Lane>::value ? program.shape : std::vector<LongType>{stage.rows};
  auto regions = indexed_write::bindRegions(lane, tables, d, stage, io, shape);
  const Value position = regions.at(program.index, program.storage).position(shape);
  const Value z = emitScatterUpdateOwnerComputes(regions, program, position);
  indexed_write::restoreTypes(lane, d, stage);
  indexed_write::storeStage(d, stage, io, std::vector<Store>{Store{false, program.output, z}}, epilogue);
}

// ── SCATTER_INDEX ───────────────────────────────────────────────────────────

// One program on every lane (ScatterIndexTemplates.h): a per-position lane runs it at each output
// position of its range, a whole-space lane once over the whole output shape -- the positions are
// then the output's own C-order positions, as SCATTER_UPDATE presents them. A vendor scatter
// primitive is not this program: it rejects or wraps an index outside the output where the op
// skips it, and folds repeated rows in its own order and type (ADR-0128), so no lane substitutes
// one.

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::SCATTER_INDEX>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  const ScatterIndexProgram program = dispatchScatterIndexProgram(d);
  if (!program.supported()) return program.reason;
  // The lane's own prerequisites for this dispatch, asked before the
  // program-primitive table: the table states an answer only for a dispatch
  // whose conditions the lane can meet (conditionsOfScatterIndex), so a lane
  // that lacks one is declined here with its reason and never reaches the
  // table's consistency check below.
  // ADR-0194: a program that reads its extents decomposes every operand
  // position through them (readShapeTableExtents), which a per-position lane
  // does only across an exact scalar index bridge (READS_SHAPE_TABLE).
  if constexpr (!LaneWholeSpace<Lane>::value && !LaneIndexBridge<Lane>::available) {
    if (program.runtimeExtents)
      return std::string(tables.tensors.laneName()) +
             " bridges no exact scalar index, which run-time extents cross to address operands (ADR-0194)";
  }
  // RUNTIME_ROW_LOOPS: a row-shaped program that reads its row values and
  // loops over a row count read at run time needs the lane's run-time loop
  // rounds (requireRuntimeLoop), the same predicate the table's entry states.
  if (program.runtimeExtents && program.rowShaped() && program.rowValuesRead() && program.rowLoops()) {
    RouteVerdict loop = kernel_templates::requireRuntimeLoop(tables.tensors);
    if (!loop.empty()) return loop;
  }
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  if (answer.state != ProgramAnswerState::DECLARED)
    THROW_EXCEPTION("SCATTER_INDEX admission: the program-primitive table states no answer for this dispatch");
  const KernelStage& stage = stages.stages.at(s);
  if (program.rowShaped()) {
    // A row-shaped segment program: the value stage over z, and a GRADIENT's
    // ids copy over its second output.
    const bool idsCopy = stage.part == kScatterIndexIdsCopyPart;
    RouteVerdict why = indexed_write::admitUse(lane, tables, d, stage,
                                               idsCopy ? program.idsCopyUse() : program.segmentRowUse(),
                                               answer.tokens);
    if (!why.empty()) return why;
    auto convertible = [&](TensorOp op, DataType from, DataType to) {
      if (why.empty() && from != to) why = tables.tensors.conversionRejection(op, from, to);
    };
    if (idsCopy) {
      convertible(TensorOp::NARROW, program.indexStorage, program.idsCopyStorage);
      if (!why.empty()) return why;
      const std::vector<LongType> shape =
          LaneWholeSpace<Lane>::value ? program.idsCopyShape : std::vector<LongType>{stage.rows};
      return indexed_write::admitPosition(lane, tables, d, stage, shape, program.index, program.idsCopyStorage);
    }
    if (program.rowValuesRead()) {
      convertible(TensorOp::NARROW, program.indexStorage, program.index);
      // Every operand is read in z's storage, then widened to the accumulator.
      for (const auto& read : program.rowReads()) convertible(TensorOp::NARROW, read.second, program.storage);
      if (why.empty()) why = tables.tensors.conversionRejection(TensorOp::WIDEN, program.storage, program.compute);
      if (program.rowCountsInCompute()) convertible(TensorOp::NARROW, program.index, program.compute);
      if (program.runtimeExtents) {
        // ADR-0194: the shape table's words convert into `index`, and every
        // LOOP runs the row count read at run time.
        convertible(TensorOp::NARROW, program.tableType, program.index);
      }
    }
    if (why.empty()) why = tables.tensors.conversionRejection(TensorOp::NARROW, program.compute, program.storage);
    if (!why.empty()) return why;
    const std::vector<LongType> shape =
        LaneWholeSpace<Lane>::value ? program.shape : std::vector<LongType>{stage.rows};
    return indexed_write::admitPosition(lane, tables, d, stage, shape, program.index, program.storage);
  }
  RouteVerdict why = indexed_write::admitUse(lane, tables, d, stage, program.use(), answer.tokens);
  if (!why.empty()) return why;
  if (program.rows > 0) {
    why = tables.tensors.conversionRejection(TensorOp::NARROW, program.indexStorage, program.index);
    if (program.segmented()) {
      // A segment folds its data rows in the reduction's accumulator, a mean
      // / sqrt_n divides by its row count there.
      if (why.empty())
        why = tables.tensors.conversionRejection(TensorOp::WIDEN, program.updatesStorage, program.compute);
      if (why.empty() && program.finishes())
        why = tables.tensors.conversionRejection(TensorOp::NARROW, program.index, program.compute);
    } else if (why.empty() && program.converts()) {
      why = tables.tensors.conversionRejection(TensorOp::NARROW, program.updatesStorage, program.storage);
    }
    if (!why.empty()) return why;
  }
  // A segment stores its accumulator, rounded once, in z's storage.
  if (program.segmented()) {
    why = tables.tensors.conversionRejection(TensorOp::NARROW, program.compute, program.storage);
    if (!why.empty()) return why;
  }
  const std::vector<LongType> shape =
      LaneWholeSpace<Lane>::value ? program.shape : std::vector<LongType>{stage.rows};
  return indexed_write::admitPosition(lane, tables, d, stage, shape, program.index, program.storage);
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::SCATTER_INDEX>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  using Store = indexed_write::StageStore<Value>;
  const ScatterIndexProgram program = dispatchScatterIndexProgram(d);
  if (!program.supported()) THROW_EXCEPTION(program.reason.c_str());
  const KernelStage& stage = stages.stages.at(s);
  if (program.rowShaped() && stage.part == kScatterIndexIdsCopyPart) {
    const std::vector<LongType> shape =
        LaneWholeSpace<Lane>::value ? program.idsCopyShape : std::vector<LongType>{stage.rows};
    auto regions = indexed_write::bindRegions(lane, tables, d, stage, io, shape);
    const Value position = regions.at(program.index, program.idsCopyStorage).position(shape);
    const Value ids = emitSegmentIdsCopy(regions, program, position);
    indexed_write::restoreTypes(lane, d, stage);
    indexed_write::storeStage(d, stage, io, std::vector<Store>{Store{false, 1, ids}}, epilogue);
    return;
  }
  const std::vector<LongType> shape =
      LaneWholeSpace<Lane>::value ? program.shape : std::vector<LongType>{stage.rows};
  auto regions = indexed_write::bindRegions(lane, tables, d, stage, io, shape);
  const Value position = regions.at(program.index, program.storage).position(shape);
  const Value z = emitScatterIndexOwnerComputes(regions, program, position);
  indexed_write::restoreTypes(lane, d, stage);
  indexed_write::storeStage(d, stage, io, std::vector<Store>{Store{false, program.output, z}}, epilogue);
}

// ── COMPACTION ──────────────────────────────────────────────────────────────

// Optional lane capability (ADR-0144): a whole-tensor lane that owns a coordinates-of-true
// primitive (ov::op::v3::NonZero) and whose backend sizes the data-dependent result extent
// (LaneTableTraits::dataDependentExtents) admits the coordinate forms -- Where's one-input form
// (one [count, rank] matrix) and where_np's (one [count] vector per axis) -- as one whole-operand
// stage (familyStages), with no scan scratch and no LOOP. The lane reads the shared
// CoordinateCompactionContract: `reason` is empty exactly when it holds every coordinate of that
// contract (its index carrier against fitsInt32Carrier, the condition's storage type), and
// `coordinates` returns one value per contract output, in output order, each of the contract's
// coordinateType, for a condition tested the way the row's native op tests it (x != 0, NaN true).
template <typename Lane, typename = void>
struct HasWholeSpaceCoordinates : std::false_type {};
template <typename Lane>
struct HasWholeSpaceCoordinates<
    Lane, std::void_t<decltype(std::declval<Lane&>().wholeSpaceCoordinatesReason(
                          std::declval<const CoordinateCompactionContract&>())),
                      decltype(std::declval<Lane&>().wholeSpaceCoordinates(
                          std::declval<const typename Lane::Value&>(),
                          std::declval<const CoordinateCompactionContract&>()))>> : std::true_type {};

namespace indexed_write {

// Whether `stage` of `program` is the whole-space coordinate stage familyStages plans.
inline bool wholeSpaceCoordinateStage(const CompactionProgram& program, CompactionPart part) {
  using Kind = KernelSpec::CompactionKind;
  return part == CompactionPart::GATHER && program.form == CompactionProgram::Form::GATHER &&
         (program.c.kind == Kind::WHERE_COORDINATES || program.c.kind == Kind::WHERE_NP);
}

// The selection forms (Where's and where_np's three-input calls) on a lane that holds whole
// operands: z = truthy(condition) ? x : y over the operands themselves, each numpy-broadcast
// into the output. The dim-0 mask (rowSelection: one flag per dim-0 slice of the output, read
// in the condition's own C order) is first laid out as [N, 1, ..., 1]. No operand is addressed
// by position, so the stage binds no INT64 region and TAKEs nothing: a lane or a device without
// exact INT64 addressing runs it all the same.

// The shape the condition is held in before it broadcasts into the output.
inline std::vector<LongType> selectionConditionShape(const CoordinateCompactionContract& c) {
  if (!c.rowSelection) return c.inputShapes.at(0);
  std::vector<LongType> mask(c.outputShapes.at(0).size(), 1);
  if (!mask.empty()) mask[0] = c.outputShapes.at(0)[0];
  return mask;
}

// The structural tokens the whole-operand selection runs beside WIDEN and SELECT.
inline std::vector<TensorOp> wholeOperandSelectionTokens(const CoordinateCompactionContract& c) {
  const std::vector<LongType>& shape = c.outputShapes.at(0);
  std::vector<TensorOp> tokens;
  if (c.rowSelection) tokens.push_back(TensorOp::RESHAPE);
  if (selectionConditionShape(c) != shape || c.inputShapes.at(1) != shape || c.inputShapes.at(2) != shape)
    tokens.push_back(TensorOp::BROADCAST);
  return tokens;
}

// Whether `lane` runs `program`'s selection stage on whole operands. A lane without one of the
// structural tokens the call needs keeps the per-position form, as does a dim-0 mask whose
// length is not the output's dim 0.
template <typename Lane>
bool wholeOperandSelection(const KernelLane<Lane>& tables, const CompactionProgram& program, CompactionPart part) {
  if (part != CompactionPart::SELECT || program.form != CompactionProgram::Form::SELECT) return false;
  const CoordinateCompactionContract& c = program.c;
  if (c.rowSelection && (c.outputShapes.at(0).empty() || c.inputLengths.at(0) != c.outputShapes.at(0)[0]))
    return false;
  for (TensorOp op : wholeOperandSelectionTokens(c))
    if (!kernel_templates::requireTokens(tables.tensors, {op}).empty()) return false;
  return true;
}

// The compute type used to test a whole-operand selection condition's truth:
// orderCompareType(conditionType), or FLOAT32 when orderCompareType picks INT32
// on a device that computes in FLOAT32 but not INT32 (e.g. oneDNN Graph) and
// conditionType converts into FLOAT32 without rounding (BOOL, <=16-bit integer/float).
inline DataType wholeOperandSelectionCompareType(const DeviceProfile& device, DataType conditionType) {
  const DataType compare = orderCompareType(conditionType);
  if (compare == DataType::INT32 && !device.computesIn(DataType::INT32) &&
      device.computesIn(DataType::FLOAT32)) {
    const ElementTypeInfo& info = elementTypeInfo(conditionType);
    if (conditionType == DataType::BOOL || (info.isInteger() && info.valueBits <= 16) ||
        (info.isFloat() && info.storageBits <= 16))
      return DataType::FLOAT32;
  }
  return compare;
}

// Empty when the lane's tables run the whole-operand selection: the truth of the condition in
// its own compare type, then SELECT under the dispatch's own (output, output) binding.
template <typename Lane>
RouteVerdict admitWholeOperandSelection(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                                        const KernelStage& stage, const CompactionProgram& program) {
  const DataType conditionType = program.c.inputTypes.at(0);
  ProgramStageUse use;
  use.graph("compaction condition truth", program.truth, 1, true,
            wholeOperandSelectionCompareType(d.slot.device, conditionType), conditionType);
  std::vector<TensorOp> tokens{TensorOp::WIDEN, TensorOp::SELECT};
  for (TensorOp op : wholeOperandSelectionTokens(program.c)) tokens.push_back(op);
  return admitUse(lane, tables, d, stage, use, tokens);
}

template <typename Lane>
typename Lane::Value emitWholeOperandSelection(const Regions<Lane>& regions, const CompactionProgram& program,
                                               DispatchIO<Lane>& io) {
  using Value = typename Lane::Value;
  const CoordinateCompactionContract& c = program.c;
  const std::vector<LongType>& shape = c.outputShapes.at(0);
  const DataType conditionType = c.inputTypes.at(0), outputType = c.outputTypes.at(0);
  auto presented = [&](Region<Lane>& region, const Value& value, const std::vector<LongType>& held) {
    return held == shape ? value : region.broadcast(value, shape);
  };
  auto tested = regions.atCompute(wholeOperandSelectionCompareType(regions.base.device, conditionType), conditionType);
  const std::vector<LongType> held = selectionConditionShape(c);
  Value flags = io.read(0, {});
  if (c.rowSelection) flags = tested.reshape(flags, held);
  const Value condition = presented(tested, tested.widen(flags, conditionType), held);
  const Value truth = tested.map(program.truth, {condition}, shape);
  // SELECT runs under the dispatch's own binding, the one admitWholeOperandSelection's admitUse restores and returns:
  // describeCompaction binds FLOAT32 compute over a HALF / BFLOAT16 output (RowDispatchSelect.cpp bindTypes), so an
  // (output, output) binding would bind narrow-float arithmetic, which bindLaneTypes declines centrally.
  auto stored = regions.at(regions.base.compute, regions.base.storage);
  const Value x = presented(stored, io.read(1, {}), c.inputShapes.at(1));
  const Value y = presented(stored, io.read(2, {}), c.inputShapes.at(2));
  return stored.select(truth, x, y);
}

}  // namespace indexed_write

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::COMPACTION>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  const CompactionProgram program = dispatchCompactionProgram(d);
  if (!program.supported()) return program.reason;
  const KernelStage& stage = stages.stages.at(s);
  const CompactionPart part = compactionPartOf(stage.part);
  if (part == CompactionPart::NMS || part == CompactionPart::NMS_RANK) {
    if constexpr (!carried::carriesRegion<Lane>()) {
      return carried::laneReason<Lane>(d.kind);
    } else {
      const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
      if (answer.state != ProgramAnswerState::DECLARED)
        THROW_EXCEPTION("COMPACTION NMS admission: the program-primitive table states no answer for this dispatch");
      RouteVerdict why = carried::requireCarriedTokens(d.kind, tables, answer.tokens);
      const LaneTypes values = dispatchLaneTypes(d, stage);
      for (const ProgramRegionGraph& g : program.use(part, 0).graphs) {
        if (!why.empty()) break;
        why = carried::admitBoundGraph(lane, tables, values, *g.graph, g.inputs, g.predicate, g.role.c_str());
      }
      const RouteVerdict restore = bindLaneTypes(lane, values);
      return why.empty() ? restore : why;
    }
  }
  std::vector<LongType> shape{stage.rows};
  std::vector<TensorOp> tokens;
  if constexpr (LaneWholeSpace<Lane>::value) {
    if constexpr (HasWholeSpaceCoordinates<Lane>::value) {
      if (indexed_write::wholeSpaceCoordinateStage(program, part)) return lane.wholeSpaceCoordinatesReason(program.c);
    }
    if (part != CompactionPart::SELECT) return indexed_write::wholeSpaceReason(tables.tensors.laneName(), d.kind);
    if (indexed_write::wholeOperandSelection(tables, program, part))
      return indexed_write::admitWholeOperandSelection(lane, tables, d, stage, program);
    shape = program.c.outputShapes.at(0);
    // The table's WHOLE entry depends on per-call facts (the coordinate hook, wholeOperandSelection) that
    // programAdmissionOn does not carry, so a whole-space lane keeps the stage's own list.
    tokens = compactionStageTokens(program, part);
  } else {
    // The table's answer for the dispatch (ADR-0151 §7) is the union of every stage's list: each stage of the plan
    // is named by the form, and the slot is admitted only when every stage is, so the union admits exactly what
    // the per-stage lists did. No position lane supplies a token, so SUPPLY-first ordering changes nothing here.
    const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
    if (answer.state != ProgramAnswerState::DECLARED)
      THROW_EXCEPTION("COMPACTION admission: the program-primitive table states no answer for this dispatch");
    tokens = answer.tokens;
  }
  const RouteVerdict why = indexed_write::admitUse(lane, tables, d, stage,
                                                  program.use(part, compactionPartArgument(stage.part)), tokens);
  if (!why.empty()) return why;
  return indexed_write::admitPosition(lane, tables, d, stage, shape, DataType::INT64, DataType::INT64);
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::COMPACTION>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  using Store = indexed_write::StageStore<Value>;
  const CompactionProgram program = dispatchCompactionProgram(d);
  if (!program.supported()) THROW_EXCEPTION(program.reason.c_str());
  const KernelStage& stage = stages.stages.at(s);
  const CompactionPart part = compactionPartOf(stage.part);
  if (part == CompactionPart::NMS_RANK) {
    if constexpr (!carried::carriesRegion<Lane>()) {
      carried::unadmittedCarried<RowProgramKind::COMPACTION>();
    } else {
      auto work = carried::carriedRegion(lane, tables, io, d, stage, stages, /*scratch=*/0);
      row_dispatch::storeMemberRegion(
          stage, io, [&]() { emitCompactionNmsRank(work, program, io.row()); }, epilogue);
      carried::restoreTypes(lane, d, stage);
    }
    return;
  }
  if (part == CompactionPart::NMS) {
    if constexpr (!carried::carriesRegion<Lane>()) {
      carried::unadmittedCarried<RowProgramKind::COMPACTION>();
    } else {
      LongType outputCap = 0;
      if (!d.slot.outputs.empty() && !d.slot.outputs[0].empty()) {
        outputCap = 1;
        for (LongType ext : d.slot.outputs[0].shape) outputCap *= ext;
      }
      auto work = carried::carriedRegion(lane, tables, io, d, stage, stages, /*scratch=*/0);
      auto countScratch = carried::carriedRegion(lane, tables, io, d, stage, stages, /*scratch=*/1);
      row_dispatch::storeMemberRegion(
          stage, io, [&]() { emitCompactionNms(work, countScratch, program, outputCap); }, epilogue);
      carried::restoreTypes(lane, d, stage);
    }
    return;
  }
  std::vector<LongType> shape{stage.rows};
  if constexpr (LaneWholeSpace<Lane>::value) {
    if constexpr (HasWholeSpaceCoordinates<Lane>::value) {
      if (indexed_write::wholeSpaceCoordinateStage(program, part)) {
        const RouteVerdict reason = lane.wholeSpaceCoordinatesReason(program.c);
        if (!reason.empty()) THROW_EXCEPTION(reason.c_str());
        const std::vector<Value> coordinates = lane.wholeSpaceCoordinates(io.read(0, {}), program.c);
        if (coordinates.size() != program.c.outputTypes.size())
          THROW_EXCEPTION("COMPACTION: the lane's whole-space coordinates do not cover the contract's outputs");
        row_dispatch::storeMemberRegion(
            stage, io,
            [&]() {
              for (size_t o = 0; o < coordinates.size(); ++o) io.write(static_cast<int>(o), {}, coordinates[o]);
            },
            epilogue);
        return;
      }
    }
    if (part != CompactionPart::SELECT) {
      const std::string message = indexed_write::wholeSpaceReason(tables.tensors.laneName(), d.kind);
      THROW_EXCEPTION(message.c_str());
    }
    shape = program.c.outputShapes.at(0);
    if (indexed_write::wholeOperandSelection(tables, program, part)) {
      const indexed_write::Regions<Lane> whole{lane, tables, dispatchLaneTypes(d, stage), shape, 0};
      const std::vector<Store> selected{
          Store{false, 0, indexed_write::emitWholeOperandSelection(whole, program, io)}};
      indexed_write::restoreTypes(lane, d, stage);
      indexed_write::storeStage(d, stage, io, selected, epilogue);
      return;
    }
  }
  auto regions = indexed_write::bindRegions(lane, tables, d, stage, io, shape);
  const Value position = regions.at(DataType::INT64, DataType::INT64).position(shape);
  std::vector<Store> stores;
  for (const auto& store : emitCompactionStage(regions, program, part, compactionPartArgument(stage.part), position))
    stores.push_back(Store{store.scratch, store.target, store.value});
  indexed_write::restoreTypes(lane, d, stage);
  indexed_write::storeStage(d, stage, io, stores, epilogue);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_INDEXED_WRITE_STAGE_HOOKS_H
