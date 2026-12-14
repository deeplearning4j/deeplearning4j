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

// The plain hooks of the indexed-write family (IndexedWriteStageHooks.h):
// stage plans, per-stage type bindings, the programs of a dispatch and the
// tokens each stage runs. The stage templates live in the header.

#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>

#include <algorithm>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {
namespace {

constexpr const char* kWholeSpaceStages =
    "a whole-space lane holds whole operands, and this program runs per-position stages over stage scratch with LOOP";

KernelStages rejectedStages(const std::string& reason) {
  KernelStages plan;
  plan.rejection = reason;
  return plan;
}

LongType elementsOf(const std::vector<LongType>& shape) {
  LongType count = 1;
  for (LongType extent : shape) count *= extent;
  return count;
}

void bindIndexTypes(LaneTypes& types, DataType compute, DataType storage) {
  types.row = nullptr;
  types.compute = compute;
  types.storage = storage;
  types.scalars.clear();
}

DataType outputTypeAt(const RowDispatch& d, int output) {
  return output >= 0 && static_cast<size_t>(output) < d.slot.outputs.size()
             ? d.slot.outputs[static_cast<size_t>(output)].type
             : DataType::INT64;
}

// The kernel output ORDER writes its sorted keys / values to.
int orderPrimaryOutput(const RowDispatch& d) {
  const OrderContract& c = d.order;
  if (c.outSlots.empty() || c.row == nullptr) return -1;
  const bool pair = c.kind == OrderKind::PAIR_SORT || c.kind == OrderKind::PAIR_TAD_SORT;
  const int position = pair ? c.row->orderArgs.keyInput : 0;
  if (position < 0 || static_cast<size_t>(position) >= c.outSlots.size()) return -1;
  return dispatchOutputOf(d, c.outSlots[static_cast<size_t>(position)]);
}

DataType scatterUpdateIndexType(const RowDispatch& d) {
  if (!d.runtimeState.empty()) return DataType::INT64;
  std::vector<std::vector<LongType>> shapes;
  for (const SlotOperand& operand : d.slot.inputs) shapes.push_back(operand.shape);
  for (const SlotOperand& operand : d.slot.outputs) shapes.push_back(operand.shape);
  return fitsInt32Positions(shapes) ? DataType::INT32 : DataType::INT64;
}

}  // namespace

// ── programs ────────────────────────────────────────────────────────────────

OrderProgram dispatchOrderProgram(const RowDispatch& d) {
  const OrderContract& c = d.order;
  OrderOperands operands;
  for (const SlotOperand& operand : d.slot.inputs) {
    operands.inputShapes.push_back(operand.shape);
    operands.inputTypes.push_back(operand.type);
  }
  for (const SlotOperand& operand : d.slot.outputs) {
    operands.outputShapes.push_back(operand.shape);
    operands.outputTypes.push_back(operand.type);
    operands.outputOrders.push_back(operand.order);
  }
  operands.key = dispatchInputOf(d, c.dataSrc);
  operands.pair = c.pairSrc >= 0 ? dispatchInputOf(d, c.pairSrc) : -1;
  operands.target = c.targetSrc >= 0 ? dispatchInputOf(d, c.targetSrc) : -1;
  for (int slot : c.outSlots) operands.outputs.push_back(dispatchOutputOf(d, slot));
  return orderProgramOf(c, operands);
}

ScatterUpdateProgram dispatchScatterUpdateProgram(const RowDispatch& d) {
  ScatterUpdateProgram rejected;
  if (d.slot.inputs.size() < 2 || d.slot.outputs.empty()) {
    rejected.reason = "scatter_update needs its operand/updates inputs and one output bound";
    return rejected;
  }
  const SlotOperand& data = d.slot.inputs[0];
  const SlotOperand& updates = d.slot.inputs[1];
  const SlotOperand& output = d.slot.outputs[0];
  if (data.type != d.scatterUpdate.dtype || output.type != d.scatterUpdate.dtype ||
      (!d.scatterUpdate.noOpFold && updates.type != d.scatterUpdate.dtype)) {
    rejected.reason = "scatter_update operands do not hold the fold's storage";
    return rejected;
  }
  ScatterUpdateOperands operands;
  operands.dataShape = data.shape;
  operands.updatesShape = updates.shape;
  operands.updatesStrides = updates.strides;
  operands.outputShape = output.shape;
  operands.outputStrides = output.strides;
  operands.iArgs = d.slot.iArgs;
  for (size_t state = 0; state < d.runtimeState.size(); ++state) {
    if (runtimeStateContent(d, state) != RuntimeStateContent::SHAPE_TABLE) continue;
    operands.shapeTableInput = static_cast<int>(d.slot.inputs.size() + state);
    operands.shapeTableType = d.runtimeState[state].type;
    const RuntimeShapeTableLayout layout = RuntimeShapeTableLayout::of(d.slot, shapeTableArgumentCount(d));
    if (layout.arguments() > 0) operands.shapeTableBase = layout.argumentWord(0);
  }
  ScatterUpdateProgram program = scatterUpdateProgramOf(d.scatterUpdate, operands);
  if (program.supported()) {
    const DataType idxType = scatterUpdateIndexType(d);
    program.index = (program.looped && program.shapeTableType == DataType::INT64) ? DataType::INT64 : idxType;
  }
  return program;
}

CompactionProgram dispatchCompactionProgram(const RowDispatch& d) {
  const CoordinateCompactionContract& c = d.compaction;
  if (c.ok()) {
    CompactionProgram rejected;
    if (c.inputShapes.size() != d.slot.inputs.size() || c.outputShapes.size() != d.slot.outputs.size()) {
      rejected.reason = "the compaction contract does not describe the slot's operands";
      return rejected;
    }
    for (size_t i = 0; i < c.inputShapes.size(); ++i)
      if (c.inputShapes[i] != d.slot.inputs[i].shape || c.inputTypes[i] != d.slot.inputs[i].type) {
        rejected.reason = "the compaction contract's input " + std::to_string(i) + " is not the slot's";
        return rejected;
      }
    for (size_t o = 0; o < c.outputShapes.size(); ++o)
      if (c.outputShapes[o] != d.slot.outputs[o].shape || c.outputTypes[o] != d.slot.outputs[o].type) {
        rejected.reason = "the compaction contract's output " + std::to_string(o) + " is not the slot's";
        return rejected;
      }
  }
  // ADR-0144: `c` describes the slot's own concrete (possibly data-dependent,
  // sample- or warmup-observed) operand shapes, just checked above against
  // `d.slot`. The dispatch kernel compactionProgramOf() builds always
  // addresses/stores a data-dependent output at the static upper bound a true
  // count can never exceed, so the contract handed to it must already be
  // widened to that bound -- compactionProgramOf()'s own ADR-0144 consistency
  // check requires it and never widens on the caller's behalf.
  CoordinateCompactionContract bound = c;
  if (bound.ok()) widenCompactionContractToUpperBound(bound);
  return compactionProgramOf(bound);
}

ScatterIndexProgram dispatchScatterIndexProgram(const RowDispatch& d) {
  ScatterIndexProgram rejected;
  if ((d.row == nullptr && d.movementOverride == nullptr) || d.slot.outputs.empty()) {
    rejected.reason = "the scatter dispatch has no row, no movement override, or no output bound";
    return rejected;
  }
  // ADR-0204 (a): a KEYED_FOLD node's segment-SUM part carries its movement
  // directly (DROP_OUTSIDE); every other dispatch reads its row's.
  const IndexMovement& m = d.movementOverride != nullptr ? *d.movementOverride : d.row->indexMovement;
  const auto bound = [&](int input) { return input >= 0 && static_cast<size_t>(input) < d.slot.inputs.size(); };
  if (!bound(m.indexOperand) || !bound(m.updatesOperand) || (m.dataOperand >= 0 && !bound(m.dataOperand)) ||
      (m.gradientOperand >= 0 && !bound(m.gradientOperand)) || (m.forwardOperand >= 0 && !bound(m.forwardOperand))) {
    rejected.reason = "the scatter row's operands are not bound to the slot's inputs";
    return rejected;
  }
  ScatterIndexOperands operands;
  if (m.dataOperand >= 0) {
    operands.dataShape = d.slot.inputs[static_cast<size_t>(m.dataOperand)].shape;
    operands.dataType = d.slot.inputs[static_cast<size_t>(m.dataOperand)].type;
  }
  operands.indicesShape = d.slot.inputs[static_cast<size_t>(m.indexOperand)].shape;
  operands.indicesType = d.slot.inputs[static_cast<size_t>(m.indexOperand)].type;
  operands.updatesShape = d.slot.inputs[static_cast<size_t>(m.updatesOperand)].shape;
  operands.updatesType = d.slot.inputs[static_cast<size_t>(m.updatesOperand)].type;
  operands.outputShape = d.slot.outputs[0].shape;
  operands.outputType = d.slot.outputs[0].type;
  // A single-axis scatter addresses its row's axis. A row that states none (gather_bp, IndexMovement::axis < 0)
  // names it per call, as gather_bp.cpp reads it: the tensor wired after the row's declared inputs when the call has
  // one, else iArg 0, either one counted from the output's last axis when negative.
  if (m.indexDepth == 0 && m.segment == SegmentReduction::NONE && m.segmentRows == SegmentRowForm::NONE) {
    if (m.axis >= 0) {
      operands.axis = m.axis;
    } else {
      const size_t declared = d.row != nullptr ? static_cast<size_t>(d.row->numInputs) : d.slot.inputs.size();
      LongType axis = 0;
      if (d.slot.inputs.size() > declared) {
        const SlotOperand& tensor = d.slot.inputs[declared];
        if (!tensor.holdsValues() || tensor.values.empty()) {
          rejected.reason = "the scatter names its axis by a tensor whose value the dispatch does not hold";
          return rejected;
        }
        axis = static_cast<LongType>(tensor.values[0]);
      } else if (!d.slot.iArgs.empty()) {
        axis = d.slot.iArgs[0];
      } else {
        rejected.reason = "the scatter row states no axis and the call names none";
        return rejected;
      }
      const LongType rank = static_cast<LongType>(operands.outputShape.size());
      if (axis < 0) axis += rank;
      if (axis < 0 || axis >= rank) {
        rejected.reason = "the scatter's axis does not address its rank-" + std::to_string(rank) + " output";
        return rejected;
      }
      operands.axis = static_cast<int>(axis);
    }
  }
  // A row-shaped segment program's gradient and forward operands, its second
  // output (a GRADIENT's ids copy) and the iArgs that carry a softmax's K.
  if (m.gradientOperand >= 0) {
    operands.gradientShape = d.slot.inputs[static_cast<size_t>(m.gradientOperand)].shape;
    operands.gradientType = d.slot.inputs[static_cast<size_t>(m.gradientOperand)].type;
  }
  if (m.forwardOperand >= 0) {
    operands.forwardShape = d.slot.inputs[static_cast<size_t>(m.forwardOperand)].shape;
    operands.forwardType = d.slot.inputs[static_cast<size_t>(m.forwardOperand)].type;
  }
  operands.outputs = static_cast<int>(d.slot.outputs.size());
  if (d.slot.outputs.size() > 1) {
    operands.idsCopyShape = d.slot.outputs[1].shape;
    operands.idsCopyType = d.slot.outputs[1].type;
  }
  operands.iArgs = d.slot.iArgs;
  // ADR-0194: the SHAPE_TABLE a converted program reads its extents from.
  for (size_t state = 0; state < d.runtimeState.size(); ++state) {
    if (runtimeStateContent(d, state) != RuntimeStateContent::SHAPE_TABLE) continue;
    operands.shapeTable = static_cast<int>(d.slot.inputs.size() + state);
    operands.shapeTableType = d.runtimeState[state].type;
    operands.shapeTableLayout = RuntimeShapeTableLayout::of(d.slot, shapeTableArgumentCount(d));
  }
  // The kernel status record the dispatch claims (describeScatterIndex): the program carries the refusal.
  operands.statusCode = d.kernelStatusCode;
  return scatterIndexProgramOf(m, operands);
}

// ── tokens ──────────────────────────────────────────────────────────────────

std::vector<TensorOp> compactionStageTokens(const CompactionProgram& program, CompactionPart part) {
  using Kind = KernelSpec::CompactionKind;
  const Kind kind = program.c.kind;
  std::vector<TensorOp> tokens{TensorOp::OFFSET, TensorOp::FILL};
  auto add = [&](std::initializer_list<TensorOp> more) { tokens.insert(tokens.end(), more); };
  switch (part) {
    case CompactionPart::MEMBERSHIP:
      if (program.membership.alwaysFalse) add({TensorOp::NARROW});
      else add({TensorOp::TAKE, TensorOp::SELECT, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::BROADCAST, TensorOp::LOOP});
      break;
    case CompactionPart::SELECT:
    case CompactionPart::REPLACE: add({TensorOp::TAKE, TensorOp::WIDEN, TensorOp::SELECT}); break;
    case CompactionPart::FLAGS:
      add({TensorOp::TAKE, TensorOp::WIDEN, TensorOp::SELECT, TensorOp::NARROW});
      if (kind == Kind::UNIQUE || kind == Kind::UNIQUE_COUNTS || kind == Kind::LIST_DIFF)
        add({TensorOp::LOOP, TensorOp::BROADCAST});
      break;
    case CompactionPart::SCAN_SEED:
    case CompactionPart::SCAN_STEP: add({TensorOp::TAKE, TensorOp::WIDEN, TensorOp::SELECT, TensorOp::NARROW}); break;
    case CompactionPart::COUNT: add({TensorOp::TAKE, TensorOp::WIDEN, TensorOp::NARROW}); break;
    case CompactionPart::INVERSE:
      add({TensorOp::TAKE, TensorOp::WIDEN, TensorOp::SELECT, TensorOp::NARROW, TensorOp::LOOP, TensorOp::BROADCAST});
      break;
    case CompactionPart::GATHER:
      add({TensorOp::TAKE, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::LOOP});
      if (kind == Kind::UNIQUE_COUNTS) add({TensorOp::SELECT, TensorOp::BROADCAST});
      break;
    case CompactionPart::NMS_RANK:
      add({TensorOp::LOOP, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::BROADCAST});
      break;
    case CompactionPart::NMS:
      add({TensorOp::LOOP, TensorOp::WHEN, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::BROADCAST});
      break;
  }
  return tokens;
}

// ── stage plans ─────────────────────────────────────────────────────────────

KernelStages familyStages(FamilyTag<RowProgramKind::ORDER>, const RowDispatch& d, const LaneTableTraits& traits) {
  if (traits.wholeSpace) return rejectedStages(kWholeSpaceStages);
  const OrderProgram program = dispatchOrderProgram(d);
  if (!program.supported()) return rejectedStages(program.reason);
  KernelStages plan;
  if (program.kind == OrderKind::IN_TOP_K) {
    plan.stages.push_back(KernelStage{static_cast<int>(OrderStage::MEMBERSHIP), -1, program.membership.rows, 0, {}});
    return plan;
  }
  // OrderTemplates.h's network: SEED, the sort network's {STEP, COPY} range, an unsorted top_k's SELECT_SEED and
  // {SELECT_STEP, SELECT_COPY} range, GATHER. Every stage binds the network scratches in OrderScratch order.
  // The trips are plan values of the same n the stage bodies hold (ADR-0184 decision 3); a network of one entry
  // per line has no round and no loop.
  plan.staged = true;
  for (int s = 0; s < kOrderScratchCount; ++s)
    plan.scratch.push_back(KernelScratch{std::max<LongType>(1, program.networkEntries()), DataType::INT64});
  std::vector<int> bound(kOrderScratchCount);
  for (int s = 0; s < kOrderScratchCount; ++s) bound[static_cast<size_t>(s)] = s;
  const auto stage = [&](OrderStage part, LongType rows) {
    plan.stages.push_back(KernelStage{static_cast<int>(part), -1, rows, 0, bound});
  };
  const auto network = [&](const OrderNetwork& net, OrderStage step, OrderStage copy, LongType rows) {
    if (net.trips == 0) return;
    plan.loops.push_back(KernelStageLoop{plan.stages.size(), 2, net.trips});
    stage(step, rows);
    stage(copy, rows);
  };
  stage(OrderStage::SEED, program.sortPositions());
  network(program.sort, OrderStage::STEP, OrderStage::COPY, program.sortPositions());
  if (program.unsortedSelection) {
    stage(OrderStage::SELECT_SEED, program.selectionPositions());
    network(program.selection, OrderStage::SELECT_STEP, OrderStage::SELECT_COPY, program.selectionPositions());
  }
  stage(OrderStage::GATHER, program.gatherElements());
  return plan;
}

KernelStages familyStages(FamilyTag<RowProgramKind::SCATTER_UPDATE>, const RowDispatch& d, const LaneTableTraits&) {
  const ScatterUpdateProgram program = dispatchScatterUpdateProgram(d);
  if (!program.supported()) return rejectedStages(program.reason);
  KernelStages plan;
  plan.stages.push_back(KernelStage{-1, -1, elementsOf(program.shape), 0, {}});
  return plan;
}

// One stage over the output on every lane: a whole-space lane presents the output's shape to the
// same program a per-position lane runs at each position (IndexedWriteStageHooks.h).
KernelStages familyStages(FamilyTag<RowProgramKind::SCATTER_INDEX>, const RowDispatch& d,
                          const LaneTableTraits& traits) {
  const ScatterIndexProgram program = dispatchScatterIndexProgram(d);
  if (!program.supported()) return rejectedStages(program.reason);
  KernelStages plan;
  const int outputBase = static_cast<int>(d.slot.inputs.size() + d.runtimeState.size());
  KernelStage valueStage{kScatterIndexValuePart, -1, elementsOf(program.shape), 0, {}};
  if (program.runtimeExtents && traits.stageRowsFromShapeTable && !d.slot.outputs.empty() &&
      d.slot.outputs[0].shape == program.shape) {
    for (size_t axis = 0; axis < program.shape.size(); ++axis)
      valueStage.rowExtents.push_back(KernelStageExtent{outputBase, static_cast<int>(axis)});
  }
  plan.stages.push_back(std::move(valueStage));
  // A row-shaped GRADIENT's second output, the ids copied: its own stage over
  // that output, independent of the value stage.
  if (program.copiesIds()) {
    plan.staged = true;
    KernelStage idsStage{kScatterIndexIdsCopyPart, -1, elementsOf(program.idsCopyShape), 0, {}};
    if (program.runtimeExtents && traits.stageRowsFromShapeTable && d.slot.outputs.size() > 1 &&
        d.slot.outputs[1].shape == program.idsCopyShape) {
      for (size_t axis = 0; axis < program.idsCopyShape.size(); ++axis)
        idsStage.rowExtents.push_back(KernelStageExtent{outputBase + 1, static_cast<int>(axis)});
    }
    plan.stages.push_back(std::move(idsStage));
  }
  return plan;
}

KernelStages familyStages(FamilyTag<RowProgramKind::COMPACTION>, const RowDispatch& d, const LaneTableTraits& traits) {
  const CompactionProgram program = dispatchCompactionProgram(d);
  if (!program.supported()) return rejectedStages(program.reason);
  if (traits.wholeSpace && program.form != CompactionProgram::Form::SELECT) {
    // The coordinate forms (Where's and where_np's one-input form, ADR-0144) are one whole-operand
    // stage on a whole-space lane whose backend sizes a data-dependent extent: the lane's own
    // coordinates-of-true primitive (HasWholeSpaceCoordinates, IndexedWriteStageHooks.h) writes every
    // output from the condition operand, with no scan scratch and no LOOP. Every other non-SELECT
    // form runs per-position stages over stage scratch.
    using Kind = KernelSpec::CompactionKind;
    const bool coordinates = program.form == CompactionProgram::Form::GATHER &&
                             (program.c.kind == Kind::WHERE_COORDINATES || program.c.kind == Kind::WHERE_NP);
    if (!coordinates || !traits.dataDependentExtents) return rejectedStages(kWholeSpaceStages);
    KernelStages plan;
    plan.staged = true;
    plan.stages.push_back(KernelStage{compactionPartCode(CompactionPart::GATHER, 0), -1, program.gatherRows, 0, {}});
    return plan;
  }
  KernelStages plan = compactionStagesOf(program);
  // The program addresses a data-dependent output at its upper bound (ADR-0144), but a GATHER stage
  // stores into the output the slot binds, so it runs over that output's own extent: the bound where
  // the output was grown to it before launch (growDataDependentOutputs), the true count where the
  // output was bound at its exact extent (an eager call, whose output the op's shape function sized).
  // Positions past the true count hold the clamped last item, never a result, so a stage over the
  // bound wrote them past the end of an exact output. Every gathered output has the length of output 0.
  if (program.form == CompactionProgram::Form::GATHER && !d.slot.outputs.empty()) {
    const LongType extent = elementsOf(d.slot.outputs[0].shape);
    for (KernelStage& stage : plan.stages)
      if (compactionPartOf(stage.part) == CompactionPart::GATHER && extent < stage.rows) stage.rows = extent;
  }
  return plan;
}

// ── per-stage type bindings ─────────────────────────────────────────────────

void familyLaneTypes(FamilyTag<RowProgramKind::ORDER>, const RowDispatch& d, const KernelStage& stage,
                     LaneTypes& types) {
  DataType storage = DataType::INT64;
  switch (static_cast<OrderStage>(stage.part)) {
    case OrderStage::SEED:
    case OrderStage::STEP:
    case OrderStage::COPY:
    case OrderStage::SELECT_SEED:
    case OrderStage::SELECT_STEP:
    case OrderStage::SELECT_COPY:
      break;
    case OrderStage::GATHER: storage = outputTypeAt(d, orderPrimaryOutput(d)); break;
    case OrderStage::MEMBERSHIP: storage = outputTypeAt(d, 0); break;
  }
  bindIndexTypes(types, DataType::INT64, storage);
}

void familyLaneTypes(FamilyTag<RowProgramKind::SCATTER_UPDATE>, const RowDispatch& d, const KernelStage&,
                     LaneTypes& types) {
  bindIndexTypes(types, scatterUpdateIndexType(d), d.scatterUpdate.dtype);
}

void familyLaneTypes(FamilyTag<RowProgramKind::SCATTER_INDEX>, const RowDispatch& d, const KernelStage& stage,
                     LaneTypes& types) {
  // The ids copy stores into the second output; every other stage into z.
  const size_t output = stage.part == kScatterIndexIdsCopyPart ? 1 : 0;
  bindIndexTypes(types, DataType::INT64,
                 d.slot.outputs.size() <= output ? DataType::INT64 : d.slot.outputs[output].type);
}

void familyLaneTypes(FamilyTag<RowProgramKind::COMPACTION>, const RowDispatch& d, const KernelStage& stage,
                     LaneTypes& types) {
  const CompactionPart part = compactionPartOf(stage.part);
  if (part == CompactionPart::NMS || part == CompactionPart::NMS_RANK) {
    const DataType work = (!d.compaction.inputTypes.empty() && d.compaction.inputTypes.at(0) == DataType::DOUBLE)
                              ? DataType::DOUBLE
                              : DataType::FLOAT32;
    types.compute = work;
    types.storage = work;
    types.scalars.clear();
    return;
  }
  DataType storage = DataType::INT64;
  switch (part) {
    case CompactionPart::FLAGS:
    case CompactionPart::SCAN_SEED:
    case CompactionPart::SCAN_STEP: break;
    case CompactionPart::INVERSE: storage = outputTypeAt(d, 1); break;
    case CompactionPart::GATHER:
    case CompactionPart::COUNT:
    case CompactionPart::SELECT:
    case CompactionPart::MEMBERSHIP:
    case CompactionPart::REPLACE: storage = outputTypeAt(d, 0); break;
    case CompactionPart::NMS:
    case CompactionPart::NMS_RANK: break;
  }
  // SELECT (where/select's 3-input ternary form -- CompactionTemplates.h's own
  // header doc: "the selection forms ... are one SELECT ... stage with no
  // scratch") copies x or y unchanged; its only index arithmetic is the
  // stage's own flat output position, admitted/emitted through a locally-
  // scoped INT64 region (this file's admitPosition / Regions::at(INT64,
  // INT64)) that rebinds the lane itself immediately before use. Nothing
  // downstream of THIS ambient/"restore" binding ever reads it again, so
  // leaving its compute at INT64 here only forces a lane whose KernelExpr/
  // window body can hold only its own declared value compute types (oneDNN
  // Graph: FLOAT32, or BFLOAT16/HALF at ISA parity) to decline the whole
  // stage merely to rest. Every other part genuinely folds/scans in INT64
  // (FLAGS/SCAN_SEED/SCAN_STEP/COUNT/INVERSE/REPLACE's prefix-sum reads,
  // GATHER's binary search), so only SELECT's ambient compute changes here.
  // That rest state does no arithmetic, so it binds storage-only: the central
  // narrow-compute rule (bindLaneTypes) governs arithmetic, never a HALF/
  // BFLOAT16 copy's rest (RowDispatchStages.cpp's body-less position program).
  bindIndexTypes(types, part == CompactionPart::SELECT ? storage : DataType::INT64, storage);
  types.storageOnly = part == CompactionPart::SELECT;
}

}  // namespace kernelspec
}  // namespace sd
