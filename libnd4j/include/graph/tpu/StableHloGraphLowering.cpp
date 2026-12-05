/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifdef SD_TPU

#include <graph/tpu/StableHloGraphLowering.h>

#include <array/DataTypeUtils.h>
#include <execution/KernelStatusRecord.h>
#include <graph/DspDiagnostics.h>
#include <graph/tpu/StableHloKernelExprEmitter.h>
#include <graph/tpu/PjrtClientManager.h>
#include <graph/GraphBackendCommon.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <graph/kernelspec/VendorTensorLayoutSlot.h>
#include <helpers/shape.h>
#include <ops/declarable/DeclarableOp.h>

#include <algorithm>
#include <iomanip>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sd {
namespace graph {
namespace {

// `array`'s tensor type, through the emitter's one spelling (stableHloTensorType).
std::string tensorType(NDArray* array) {
  if (array == nullptr) return "";
  std::vector<LongType> shape;
  for (int i = 0; i < array->rankOf(); ++i) shape.push_back(array->sizeAt(i));
  return stableHloTensorType(shape, array->dataType());
}

// `array`'s extents spelled as a tensor of `type`: the storage-view type a
// view operand reads or writes the array's bytes as (same width as the array's
// own element type, so the two tensors differ only in element type).
std::string tensorTypeAs(NDArray* array, DataType type) {
  if (array == nullptr) return "";
  std::vector<LongType> shape;
  for (int i = 0; i < array->rankOf(); ++i) shape.push_back(array->sizeAt(i));
  return stableHloTensorType(shape, type);
}

// The ONE place a module's boundary is typed (ADR-0141 "A storage-view operand"): the element
// type the module carries for boundary value `id` -- the parameter of an input source, the
// result of an output slot -- standing for an array of dtype `arrayType`. It is the type every
// operand that reads (`input`) or writes it names:
//  - a plain operand names the array's own dtype, exactly as before storage views;
//  - a view operand names the same-width integer of the array's storage (its `type`; its
//    `liveType` is the array's dtype). The bytes cross the boundary unchanged under that type
//    -- PjrtClientManager::createBuffer / bufferToArray take it explicitly -- so no
//    reinterpretation statement is emitted at the boundary, and BOOL needs none: a pred has no
//    bitcast_convert to or from an 8-bit integer, but a BOOL array read as INT8 is uploaded and
//    downloaded as s8, every byte exact. The view must bind the array it names
//    (kernelspec::operandBindsLive): that is the equal storage width this rests on.
// One boundary value is one parameter or result, so it carries one element type. Operands that
// name two (a view and a plain operand, or two different views) are refused with `reason` and
// UNKNOWN is returned. That is not a missing primitive -- stablehlo.bitcast_convert retypes a
// float/integer pair exactly -- but a request no admitted module makes: the module is one
// chained dispatch range (this lane is LaneKind::LOWERING), and planDispatchRange refuses, before
// emission, every producer/consumer edge ("an edge's producer and consumer disagree on its
// operand layout") and every shared argument ("shared range inputs disagree on operand layout")
// whose operands differ in type or liveType (sameOperand, RowDispatchRange.cpp). A view and a
// plain operand therefore only ever meet at a module boundary, through an array, where each side
// names its own type.
DataType boundaryElementType(NativeSlot* slots, const std::vector<kernelspec::RowDispatch>& members, int start,
                             int id, bool input, DataType arrayType, std::string& reason) {
  reason.clear();
  DataType carried = DataType::UNKNOWN;
  for (size_t m = 0; m < members.size(); ++m) {
    const auto& wiring = slots[start + static_cast<int>(m)].wiring;
    const std::vector<kernelspec::SlotOperand>& operands = input ? members[m].slot.inputs : members[m].slot.outputs;
    const int count = input ? wiring.numInputs : wiring.numOutputs;
    for (int k = 0; k < count; ++k) {
      if ((input ? wiring.inputSourceIndices[k] : wiring.outputSlotIndices[k]) != id) continue;
      const kernelspec::SlotOperand* operand =
          k < static_cast<int>(operands.size()) ? &operands[static_cast<size_t>(k)] : nullptr;
      const bool view = operand != nullptr && operand->liveType != DataType::UNKNOWN;
      if (view && !kernelspec::operandBindsLive(*operand, arrayType)) {
        reason = "a storage-view operand (" + DataTypeUtils::asString(operand->type) + " over " +
                 DataTypeUtils::asString(operand->liveType) + ") does not bind the " +
                 DataTypeUtils::asString(arrayType) + " array it " + (input ? "reads" : "writes");
        return DataType::UNKNOWN;
      }
      const DataType named = view ? operand->type : arrayType;
      if (carried != DataType::UNKNOWN && carried != named) {
        reason = std::string("boundary ") + (input ? "input " : "output ") + std::to_string(id) + " is " +
                 (input ? "read" : "written") + " at two element types (" + DataTypeUtils::asString(carried) +
                 " and " + DataTypeUtils::asString(named) + "); one module " + (input ? "parameter" : "result") +
                 " carries one";
        return DataType::UNKNOWN;
      }
      carried = named;
    }
  }
  return carried == DataType::UNKNOWN ? arrayType : carried;
}

std::string join(const std::vector<std::string>& values) {
  std::ostringstream result;
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) result << ", ";
    result << values[i];
  }
  return result.str();
}

}  // namespace

StableHloRuntimeInputs::~StableHloRuntimeInputs() {
  for (NDArray* array : arrays_) delete array;
}

std::string StableHloRuntimeInputs::stage(const std::vector<StableHloRuntimeMember>& members, NativeSlot* slots) {
  if (members.empty()) return "";
  if (slots == nullptr) return "the module reads RUNTIME_STATE operands and the execution supplies no slots";
  for (const StableHloRuntimeMember& member : members) {
    const NativeSlot& slot = slots[member.slot];
    // The live IArgs of this execution, never the describe-time snapshot; the
    // plan generator only when the member draws from one.
    if (kernelspec::runtimeStateMemberNeedsGenerator(member.dispatch) && slot.runtimeRandomGenerator == nullptr)
      return "slot " + std::to_string(member.slot) + ": a GENERATOR operand has no live plan generator";
    std::vector<std::vector<uint8_t>> operandBytes =
        staging_.bind(member.dispatch, slot.runtimeRandomGenerator, slot.args.runtimeIArgs(), slot.args.runtimeTArgs());
    for (size_t state = 0; state < member.dispatch.runtimeState.size(); ++state) {
      const kernelspec::SlotOperand& operand = member.dispatch.runtimeState[state];
      const size_t expected =
          static_cast<size_t>(operand.elements()) * static_cast<size_t>(DataTypeUtils::sizeOfElement(operand.type));
      if (operandBytes.at(state).size() != expected)
        return "slot " + std::to_string(member.slot) + ": a RUNTIME_STATE operand's bytes differ from its typed parameter";
      bytes_.push_back(std::move(operandBytes[state]));
      std::vector<LongType> shape = operand.shape;
      arrays_.push_back(new NDArray(bytes_.back().data(), 'c', shape, operand.type));
    }
  }
  return "";
}

// Planning uses the registered lane tables. Emission repeats central typed
// admission against the live operand binding, including eager callers that
// have no plan-time shape cache.

StableHloLoweringResult StableHloGraphLowering::lower(
    NativeSlot* slots, int start, int end,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    int totalSlots, int* requestedOutputSlotIndices,
    int numRequestedOutputs) {
  StableHloLoweringResult result;
  auto fail = [&](int slot, const std::string& message) {
    result.failedSlot = slot;
    result.error = message;
    DSP_DIAG(COMPILE, "StableHloGraphLowering: slot=%d %s", slot, message.c_str());
    return result;
  };
  if (slots == nullptr || start < 0 || end < start || end == std::numeric_limits<int>::max() ||
      totalSlots < 0 || (totalSlots > 0 && end >= totalSlots))
    return fail(-1, "invalid inclusive slot range");
  const int readableTotal = totalSlots > 0 ? totalSlots : end + 1;
  // admitOnRegisteredLane below reads the lane registry; register kEngineStableHlo
  // here too, since this lowering can be reached without the backend singleton.
  ensureStableHloLaneTables();
  const int ordinal = slots[start].targetDeviceId >= 0 ? slots[start].targetDeviceId
      : PjrtClientManager::getInstance().getCurrentDevice();
  kernelspec::DeviceProfile device;
  const std::string profileReason = kernelspec::findDeviceProfile(kernelspec::kEngineStableHlo, ordinal, device);
  if (!profileReason.empty()) return fail(-1, profileReason);
  std::vector<kernelspec::RowDispatch> members;
  for (int i = start; i <= end; ++i) {
    if (slots[i].targetDeviceId >= 0 && slots[i].targetDeviceId != ordinal)
      return fail(i, "the StableHLO module spans different devices");
    members.push_back(kernelspec::dispatchSlot(device, slots, i, readableTotal, outputSlots,
        totalOutputSlots, externalInputs, numExternalInputs));
    const std::string why = kernelspec::admitOnRegisteredLane(kernelspec::kEngineStableHlo, members.back()).text();
    if (!why.empty()) return fail(i, why);
  }

  result.boundary = computeFunctionalGraphBoundary(
      slots, start, end, totalSlots, externalInputs, numExternalInputs, outputSlots,
      totalOutputSlots, requestedOutputSlotIndices, numRequestedOutputs);
  if (result.boundary.outputSlotIndices.empty())
    return fail(-1, "segment has no externally visible outputs");

  // Operand roles and scalar epilogues come from the central dispatch. This
  // layer binds only the shared functional boundary; it neither synthesizes
  // output-as-input operands nor folds operation-specific scalar expressions.

  // ADR-0141 storage-view operands: a kernel operand may read or write an array
  // as the same-width signed integer of its storage (type = INTn, liveType =
  // the array's dtype). Every boundary value is typed by ONE helper
  // (boundaryElementType): the module's parameters and results carry the type
  // their operands name, a view operand's integer included, and the PJRT
  // transfer takes that element type explicitly (PjrtClientManager::
  // createBuffer / bufferToArray), so a view's bytes cross the boundary
  // unchanged and no statement reinterprets them. That is also why BOOL needs
  // no decline here: stablehlo.bitcast_convert is invalid for pred, but a BOOL
  // array read as INT8 is a plain s8 parameter.
  //
  // Nothing is retyped inside the module: the module is one chained dispatch
  // range, so no value is held at one type and read at another (see
  // boundaryElementType; beginKernel in StableHloKernelExprEmitter.cpp states
  // the invariant).

  std::unordered_map<LongType, std::string> values;
  std::vector<std::string> parameterTypes;
  for (size_t i = 0; i < result.boundary.inputSourceIndices.size(); ++i) {
    const int source = result.boundary.inputSourceIndices[i];
    NDArray* array = planSourceArray(source, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
    if (array == nullptr || tensorType(array).empty())
      return fail(-1, "boundary input is not a supported materialized tensor");
    std::string viewReason;
    const DataType carried =
        boundaryElementType(slots, members, start, source, /*input=*/true, array->dataType(), viewReason);
    if (carried == DataType::UNKNOWN) return fail(-1, viewReason);
    const std::string type = tensorTypeAs(array, carried);
    if (type.empty()) return fail(-1, "boundary input storage view has no StableHLO element type");
    const std::string name = "%arg" + std::to_string(i);
    // One boundary source names one parameter; a repeat is a broken boundary,
    // never last-write-wins.
    if (!values.emplace(source, name).second)
      THROW_EXCEPTION("StableHLO lowering: a boundary input source names more than one parameter");
    parameterTypes.push_back(type);
    result.boundaryInputTypes.push_back(carried);
  }

  std::vector<std::string> outputTypes;
  for (int output : result.boundary.outputSlotIndices) {
    NDArray* array = planSourceArray(output, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
    // kernelspec::VendorTensorLayout::isDenseC() (VendorTensorLayout.h): the
    // one dense-C-order predicate shared by every vendor delegation lane,
    // ignoring a size-1 axis's stride per "THE SIZE-1-AXIS RULE" -- a size-1
    // axis is only ever addressed at coordinate 0, so two layouts differing
    // only there address the same bytes. Strictly more permissive than the
    // former ordering()=='c' && shape::strideDescendingCAscendingF() pair
    // (which rejected some genuinely dense arrays over a size-1 axis's
    // incidental stride); never rejects anything that pair accepted.
    if (array == nullptr || !kernelspec::vendorTensorLayoutOf(*array).isDenseC()) {
      return fail(-1, "boundary output must be a dense C-order tensor");
    }
    if (tensorType(array).empty()) return fail(-1, "boundary output dtype is unsupported");
    // A storage-view output is the integer its operand writes, which bufferToArray
    // downloads under the same element type into the array's own bytes.
    std::string viewReason;
    const DataType carried =
        boundaryElementType(slots, members, start, output, /*input=*/false, array->dataType(), viewReason);
    if (carried == DataType::UNKNOWN) return fail(-1, viewReason);
    const std::string type = tensorTypeAs(array, carried);
    if (type.empty()) return fail(-1, "boundary output storage view has no StableHLO element type");
    outputTypes.push_back(type);
    result.boundaryOutputTypes.push_back(carried);
  }

  std::ostringstream body;
  int nextValueId = 0;
  const std::vector<LongType> published(result.boundary.outputSlotIndices.begin(), result.boundary.outputSlotIndices.end());
  // Range-level admission on exactly the live range about to be emitted, the
  // same predicate the planner applies through laneSegmentAdmission
  // (RowDispatchBackend.cpp) for a plan-time segment. This eager caller has
  // no plan-time shape cache to run the full planner admission against, but
  // it must still gate emission through the identical engine-keyed
  // admitRangeOnRegisteredLane predicate rather than relying solely on the
  // per-member admitOnRegisteredLane loop above.
  const std::string rangeRejection =
      kernelspec::admitRangeOnRegisteredLane(kernelspec::kEngineStableHlo, members, published).text();
  if (!rangeRejection.empty()) return fail(-1, rangeRejection);

  // Every member's RUNTIME_STATE operands (RowDispatch.h section 2b), as further parameters after the boundary
  // inputs: member order, then operand order. Each is keyed by the id the emitted kernel names it by, so the module
  // reads its words as values and no runtime value is a constant of its text: dispatchKernelOf's for one dispatch
  // (the operand's own id), planDispatchRange's range-wide id for a range (a member's own ids repeat across
  // members). Either kernel lists its RUNTIME_STATE inputs after every tensor input, in member then operand order.
  // The executor stages their bytes every execution (StableHloRuntimeInputs). A repeated id is a broken dispatch
  // range, never last-write-wins.
  bool readsRuntimeState = false;
  for (const kernelspec::RowDispatch& member : members) readsRuntimeState = readsRuntimeState || !member.runtimeState.empty();
  if (readsRuntimeState) {
    std::vector<LongType> runtimeIds;
    {
      std::vector<kernelspec::SlotOperand> kernelInputs;
      if (members.size() == 1) {
        kernelInputs = kernelspec::dispatchKernelOf(members.front()).inputs;
      } else {
        const kernelspec::DispatchRangePlan plan = kernelspec::planDispatchRange(members, published);
        if (!plan.ok()) return fail(-1, plan.rejection);
        kernelInputs = plan.kernel.inputs;
      }
      for (const kernelspec::SlotOperand& input : kernelInputs)
        if (input.role == kernelspec::OperandRole::RUNTIME_STATE) runtimeIds.push_back(input.id);
    }
    size_t runtimeIndex = 0;
    for (size_t m = 0; m < members.size(); ++m) {
      const kernelspec::RowDispatch& member = members[m];
      if (member.runtimeState.empty()) continue;
      const int slot = start + static_cast<int>(m);
      for (const kernelspec::SlotOperand& state : member.runtimeState) {
        if (runtimeIndex >= runtimeIds.size())
          return fail(slot, "the emitted kernel names fewer RUNTIME_STATE operands than its members declare");
        const std::string type = stableHloTensorType(state.shape, state.type);
        if (type.empty()) return fail(slot, "a RUNTIME_STATE operand has no StableHLO element type");
        const std::string name = "%arg" + std::to_string(parameterTypes.size());
        if (!values.emplace(runtimeIds[runtimeIndex++], name).second)
          return fail(slot, "a RUNTIME_STATE operand id names more than one module value");
        parameterTypes.push_back(type);
        result.runtimeInputTypes.push_back(state.type);
      }
      result.runtimeMembers.push_back(StableHloRuntimeMember{slot, member});
    }
    if (runtimeIndex != runtimeIds.size())
      return fail(-1, "the emitted kernel names more RUNTIME_STATE operands than its members declare");
  }

  // The kernel status record (execution/KernelStatusRecord.h) of a member that claims it. A range never carries one
  // (planDispatchRange runs such a member as its own dispatch), so it is the one member's: a value of the module that
  // starts cleared, which StableHloLane::recordKernelStatus replaces with a claim, returned as the module's last result
  // (StableHloLoweringResult::statusRecordResult).
  LongType statusRecordId = 0;
  for (size_t m = 0; m < members.size(); ++m) {
    if (members[m].kernelStatusCode == KERNEL_STATUS_OK) continue;
    const int slot = start + static_cast<int>(m);
    if (members.size() != 1)
      return fail(slot, "a member that claims the kernel status record runs as its own dispatch");
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(members[m]);
    const std::vector<LongType> words{static_cast<LongType>(KERNEL_STATUS_WORDS)};
    if (kernel.statusRecordInput < 0 || static_cast<size_t>(kernel.statusRecordInput) >= kernel.inputs.size())
      return fail(slot, "the member claims the kernel status record, but its kernel binds none");
    const kernelspec::SlotOperand& record = kernel.inputs[static_cast<size_t>(kernel.statusRecordInput)];
    if (record.role != kernelspec::OperandRole::STATUS_RECORD || record.type != DataType::INT32 || record.shape != words)
      return fail(slot, "the kernel status record is not an INT32 [KERNEL_STATUS_WORDS] operand");
    const std::string cleared = "%kernel_status_cleared";
    body << "    " << cleared << " = stablehlo.constant dense<" << KERNEL_STATUS_OK << "> : "
         << stableHloTensorType(words, DataType::INT32) << "\n";
    if (!values.emplace(record.id, cleared).second)
      return fail(slot, "the kernel status record id names another module value");
    statusRecordId = record.id;
    result.statusRecordResult = true;
  }

  const std::string emission = StableHloKernelExprEmitter::emitDispatches(members, published, values, nextValueId, body);
  if (!emission.empty()) return fail(-1, emission);

  std::vector<std::string> outputValues;
  for (int output : result.boundary.outputSlotIndices) {
    auto value = values.find(output);
    if (value == values.end()) return fail(-1, "boundary output has no SSA value");
    outputValues.push_back(value->second);
  }
  // The boundary inputs the segment wrote in place (kernelspec::LaneInputWrite): StableHloLane::storeInputTensor
  // replaces the SSA value of the operand's source, so a parameter whose value is no longer its own %arg was written.
  // Each is one more module result, at the element type its parameter carries; the executor
  // downloads it into the input's own array (StableHloLoweringResult::writtenInputSources), the write native performs
  // on that buffer. A parameter nothing wrote is never a result: its array is not rewritten with its own bytes.
  std::vector<std::pair<int, size_t>> written;
  for (size_t i = 0; i < result.boundary.inputSourceIndices.size(); ++i) {
    const int source = result.boundary.inputSourceIndices[i];
    const auto value = values.find(source);
    if (value == values.end()) return fail(-1, "boundary input has no SSA value");
    if (value->second != "%arg" + std::to_string(i)) written.emplace_back(source, i);
  }
  std::sort(written.begin(), written.end());
  // Every result in the lane's one landing order (kernelspec::wholeSpacePublishOrder, ADR-0141): by the program
  // position of the slot that last wrote it (kernelspec::rangeLastWriters), so TpuReplayHandle, which downloads the
  // results in order (each awaited before the next), lands the later writer of a shared buffer later, as sequential
  // native execution leaves it; within one slot the lane's registered LaneTableTraits::writtenInputsBeforeOutputs puts
  // its written inputs first, so gated_delta_rule's stateOut on its own stateIn lands last. Until here outputTypes /
  // boundaryOutputTypes hold the outputs' entries (the boundary loop above), in output order; moduleResultSources()
  // follows the same order from writtenInputsFirst and the writers.
  const std::vector<std::string> outputResultTypes = outputTypes;
  const std::vector<DataType> outputBoundaryTypes = result.boundaryOutputTypes;
  outputTypes.clear();
  result.boundaryOutputTypes.clear();
  for (const auto& entry : written) result.writtenInputSources.push_back(entry.first);
  result.writtenInputsFirst = kernelspec::laneLandsWrittenInputsFirst(kernelspec::kEngineStableHlo);
  const std::unordered_map<int, int> writers = kernelspec::rangeLastWriters(
      slots, start, end, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
  for (int output : result.boundary.outputSlotIndices)
    result.outputWriters.push_back(kernelspec::lastWriterOf(writers, output, "boundary output"));
  for (const auto& entry : written)
    result.writtenWriters.push_back(kernelspec::lastWriterOf(writers, entry.first, "written input"));
  std::vector<std::string> returnValues;
  for (const kernelspec::PublishedResult& next :
       kernelspec::wholeSpacePublishOrder(result.writtenInputsFirst, result.outputWriters, result.writtenWriters)) {
    if (next.kind == kernelspec::PublishedResultKind::OUTPUT) {
      returnValues.push_back(outputValues[next.ordinal]);
      outputTypes.push_back(outputResultTypes[next.ordinal]);
      result.boundaryOutputTypes.push_back(outputBoundaryTypes[next.ordinal]);
    } else {
      const auto& entry = written[next.ordinal];
      returnValues.push_back(values.at(entry.first));
      outputTypes.push_back(parameterTypes[entry.second]);
      result.boundaryOutputTypes.push_back(result.boundaryInputTypes[entry.second]);
    }
  }
  // The kernel status words, the last result (moduleResultSources() names them kStableHloStatusRecordSource).
  if (result.statusRecordResult) {
    const auto record = values.find(statusRecordId);
    if (record == values.end()) return fail(-1, "the kernel status record has no SSA value");
    returnValues.push_back(record->second);
    outputTypes.push_back(stableHloTensorType({static_cast<LongType>(KERNEL_STATUS_WORDS)}, DataType::INT32));
    result.boundaryOutputTypes.push_back(DataType::INT32);
  }

  std::ostringstream module;
  module << "module @dsp_segment_" << start << "_" << end << " {\n";
  module << "  func.func public @main(";
  for (size_t i = 0; i < parameterTypes.size(); ++i) {
    if (i > 0) module << ", ";
    module << "%arg" << i << ": " << parameterTypes[i];
  }
  module << ") -> ";
  module << (outputTypes.size() == 1 ? outputTypes[0]
                                     : "(" + join(outputTypes) + ")");
  module << " {\n" << body.str() << "    return " << join(returnValues)
         << " : " << join(outputTypes) << "\n  }\n}\n";
  const std::string moduleText = module.str();

  // The module is verified by the compiler that runs it: PJRT_Client_Compile (TpuReplayHandle::finalize,
  // reached from TpuGraphBackend::compileInternal and TpuEagerExecutor) type-checks every StableHLO op
  // against the plugin's own dialect and reports a rejection together with this module's text
  // (PjrtClientManager::describeRejectedProgram) -- on a TPU and on the PJRT CPU oracle alike (ADR 0072).
  // A local mlir::MLIRContext cannot stand in for that check and must not gate it: no stablehlo dialect
  // is registered in this tree, an unregistered dialect parses only generic-form operations, and this
  // emitter writes custom assembly ("stablehlo.negate %x : tensor<..>", "#stablehlo<..>" attributes), so a
  // local gate would refuse modules the plugin accepts before PJRT ever saw them.
  result.success = true;
  result.program = moduleText;
  return result;
}

}  // namespace graph
}  // namespace sd

#endif  // SD_TPU
