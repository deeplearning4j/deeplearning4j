/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/RuntimeOracles.h>

#include <algorithm>
#include <map>
#include <set>

namespace sd {
namespace kernelspec {
namespace {

DispatchRangePlan failedRange(const std::string& why) {
  DispatchRangePlan result;
  result.rejection = why;
  return result;
}

// The live dtype is part of the operand: a storage view and a plain operand of
// the same element type bind arrays of different dtypes, so an edge between
// them is a type change, not a shared operand (ADR-0141 "A storage-view operand").
bool sameOperand(const SlotOperand& a, const SlotOperand& b) {
  return a.type == b.type && a.liveType == b.liveType && a.shape == b.shape && a.strides == b.strides &&
         a.order == b.order && a.quantFormat == b.quantFormat && a.role == b.role;
}

// A single-pair shape-preserving logical CAST (e.g. mixed-precision cast F16<->F32)
// reads and writes the exact element space 1:1 through DispatchIO::read/write, so
// it chains cleanly alongside positions MAPs and as a REDUCE/MATMUL epilogue.
bool isChainableCast(const RowDispatch& d) {
  if (d.kind != RowProgramKind::CAST) return false;
  if (d.layout.storageAction != LayoutStorageAction::LOGICAL) return false;
  if (d.castPairs.size() != 1 || d.slot.inputs.size() != 1 || d.slot.outputs.size() != 1) return false;
  if (d.castPairs[0].source != 0) return false;
  const SlotOperand& in = d.slot.inputs[0];
  const SlotOperand& out = d.slot.outputs[0];
  return in.shape == out.shape && out.elements() > 0;
}

// A MAP body that addresses a member-local input ordinal directly (INPUT_GATHER,
// INPUT_LAST_AXIS_AT, INPUT_EXTENT) reads raw kernel inputs rather than remapped
// range arguments, so fusing it into a multi-member range would mis-index its
// operand against earlier members' inputs.
bool exprGraphAddressesMemberInputsDirectly(const ExprGraph& graph) {
  const auto& nodes = graph.nodes();
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprOp op = nodes[i].op;
    if (op == ExprOp::INPUT_GATHER || op == ExprOp::INPUT_LAST_AXIS_AT || op == ExprOp::INPUT_EXTENT) return true;
    if (op == ExprOp::BOUNDED_LOOP && exprGraphAddressesMemberInputsDirectly(graph.loopBody(static_cast<int32_t>(i)).body))
      return true;
  }
  return false;
}

// Replacing memory by a scalar edge is legal only when every use of this
// stream reads the value at exactly the producer's current logical index.
// This also proves reads of a published intermediate stay invocation-local.
bool identityRead(const RowDispatch& d, size_t input) {
  if (isChainableCast(d)) return input == 0;
  if (d.kind != RowProgramKind::MAP || d.map.indexRead.present) return false;
  for (const KernelExprMapInput& read : d.map.inputs) {
    if (read.bound) continue;
    int stream = read.stream;
    LongType shift = 0;
    if (stream >= static_cast<int>(d.slot.inputs.size())) {
      const size_t shifted = static_cast<size_t>(stream) - d.slot.inputs.size();
      if (shifted >= d.shiftedReads.size()) return false;
      stream = d.shiftedReads[shifted].first;
      shift = d.shiftedReads[shifted].second;
    }
    if (stream != static_cast<int>(input)) continue;
    const SlotOperand& operand = d.slot.inputs[input];
    if (!operand.shape.empty() && operand.shape.back() > 0 && shift % operand.shape.back() != 0) return false;
    if (!kernelExprReadIsIndex(operand.shape, read.read, d.map.space)) return false;
  }
  return true;
}

bool sameDeviceProfileCapabilities_(const DeviceProfile& a, const DeviceProfile& b) {
  if (a.engine != b.engine || a.deviceId != b.deviceId || a.acceleratorName != b.acceleratorName ||
      a.fp16 != b.fp16 || a.bf16 != b.bf16 || a.fp8 != b.fp8 || a.fp64 != b.fp64 || a.int64 != b.int64 ||
      a.int8 != b.int8 || a.storage16 != b.storage16 || a.storage8 != b.storage8 || a.int8Dot != b.int8Dot ||
      a.subgroups != b.subgroups || a.atomics != b.atomics || a.hostMemory != b.hostMemory ||
      a.floatEnvironment.arithmeticPreservesSubnormals != b.floatEnvironment.arithmeticPreservesSubnormals ||
      a.floatEnvironment.comparisonsPreserveSubnormals != b.floatEnvironment.comparisonsPreserveSubnormals ||
      a.floatEnvironment.conversionsPreserveSubnormals != b.floatEnvironment.conversionsPreserveSubnormals ||
      a.floatEnvironment.halfConversionsPreserveSubnormals != b.floatEnvironment.halfConversionsPreserveSubnormals ||
      a.floatEnvironment.bfloat16ConversionsPreserveSubnormals != b.floatEnvironment.bfloat16ConversionsPreserveSubnormals ||
      a.floatEnvironment.preservesSignedZero != b.floatEnvironment.preservesSignedZero ||
      a.floatEnvironment.preservesInfNan != b.floatEnvironment.preservesInfNan ||
      a.subgroupSize != b.subgroupSize || a.maxWorkgroupSize != b.maxWorkgroupSize ||
      a.sharedMemoryBytes != b.sharedMemoryBytes || a.fusedWorkingSetBytes != b.fusedWorkingSetBytes ||
      a.registerFileBytes != b.registerFileBytes || a.positionsPerProgram != b.positionsPerProgram ||
      a.mapExtentsFromShapeTable != b.mapExtentsFromShapeTable || a.storageTypes != b.storageTypes ||
      a.computeTypes != b.computeTypes || a.matrixUnitTypes != b.matrixUnitTypes || a.atomicTypes != b.atomicTypes ||
      a.quantizedFormats != b.quantizedFormats || a.apis.size() != b.apis.size()) {
    return false;
  }
  for (size_t i = 0; i < a.apis.size(); ++i) {
    if (a.apis[i].revision != b.apis[i].revision || a.apis[i].name != b.apis[i].name) return false;
  }
  return true;
}

}  // namespace

DispatchRangePlan planDispatchRange(const std::vector<RowDispatch>& members, const std::vector<LongType>& segmentOutputs) {
  if (members.empty()) return failedRange("the range has no member");
  DispatchRangePlan plan;
  plan.inputs.resize(members.size());
  plan.outputs.resize(members.size());
  if (members.size() == 1) {
    plan.kernel = dispatchKernelOf(members.front());
    const size_t inputs = plan.kernel.inputs.size();
    for (size_t i = 0; i < inputs; ++i) plan.inputs[0].push_back(RangeSource{static_cast<int>(i)});
    for (size_t k = 0; k < plan.kernel.outputs.size(); ++k) plan.outputs[0].push_back(static_cast<int>(k));
    return plan;
  }
  const RowDispatch& first = members.front();
  if (first.kind == RowProgramKind::REDUCE || stagesAsMatmul(first.kind)) {
    if (first.slot.outputs.size() != 1) return failedRange("a staged producer needs one output for a MAP epilogue");
    plan.producer = 0;
  } else if (first.kind != RowProgramKind::MAP && !isChainableCast(first)) {
    return failedRange("the range starts with neither a positions MAP nor a REDUCE/CONTRACT producer");
  }
  const std::vector<LongType> space =
      (plan.producer == 0 || isChainableCast(first)) ? first.slot.outputs.front().shape : first.map.space;
  // Cheap O(M) structural pre-check before allocating std::map/std::set/profileKey strings:
  // ~90% of adjacent op pairs fail on kind or index-space shape mismatch.
  for (size_t m = 0; m < members.size(); ++m) {
    const RowDispatch& d = members[m];
    if (!d.hasProgram()) return failedRange(d.nativeReason.empty() ? "a range member has no program" : d.nativeReason);
    if (dispatchDrawsRuntimeState(d)) return failedRange("a stateful draw needs its own ordered dispatch");
    if (d.kernelStatusCode != 0)
      return failedRange("a member that claims the kernel status record runs as its own dispatch");
    if (d.kind == RowProgramKind::MAP && d.map.invocation.spec != nullptr &&
        exprGraphAddressesMemberInputsDirectly(d.map.invocation.spec->body))
      return failedRange("a MAP reading member-local inputs via INPUT_GATHER/INPUT_EXTENT runs as its own dispatch");
    if (d.slot.device.ordinal != first.slot.device.ordinal)
      return failedRange("range members have different device profiles");
    if (static_cast<int>(m) != plan.producer) {
      if (isChainableCast(d)) {
        if (d.slot.outputs.front().shape != space)
          return failedRange("every chained member must be a MAP over the producer's output space");
      } else if (d.kind != RowProgramKind::MAP || d.map.space != space) {
        return failedRange("every chained member must be a MAP over the producer's output space");
      } else {
        for (const auto& output : d.map.outputs)
          if (kernelExprMapFolds(output) || output.shape != space)
            return failedRange("a chained MAP must write its whole index space without a fold");
      }
    }
  }
  // Flat linear-scan tables replace std::map/std::set red-black trees: ranges typically hold
  // 2-12 members and 4-24 operands, so linear scans eliminate all tree-node heap allocations.
  struct ProducerEntry {
    LongType id;
    size_t member;
    size_t output;
  };
  std::vector<ProducerEntry> producers;
  producers.reserve(members.size() * 2);
  auto findProducer = [&](LongType id) -> const ProducerEntry* {
    for (const auto& p : producers)
      if (p.id == id) return &p;
    return nullptr;
  };
  std::vector<LongType> consumed;
  consumed.reserve(members.size() * 2);
  auto hasId = [](const std::vector<LongType>& v, LongType id) -> bool {
    for (LongType x : v)
      if (x == id) return true;
    return false;
  };
  plan.kernel.name.reserve(members.size() * 12);
  plan.kernel.inputs.reserve(members.size() * 2);
  plan.kernel.outputs.reserve(members.size());
  for (size_t m = 0; m < members.size(); ++m) {
    const RowDispatch& d = members[m];
    plan.inputs[m].reserve(d.slot.inputs.size() + d.runtimeState.size());
    plan.outputs[m].reserve(d.slot.outputs.size());
    // ADR-0194 R1: a member's SHAPE_TABLE is not a range argument. The range binds one table for its kernel, whose
    // records name the kernel's own arguments and whose argument words hold every member's (appendRangeShapeTable,
    // below). Every other non-draw RUNTIME_STATE operand is a range argument.
    if (m > 0 && !sameDeviceProfileCapabilities_(d.slot.device, first.slot.device))
      return failedRange("range members have different device profiles");
    if (!plan.kernel.name.empty()) plan.kernel.name += "+";
    plan.kernel.name += row_dispatch::memberName(d);
    for (size_t i = 0; i < d.slot.inputs.size(); ++i) {
      const SlotOperand& input = d.slot.inputs[i];
      if (input.id == SlotOperand::kUnwiredOperand) return failedRange("range input has no plan identity");
      const ProducerEntry* producer = findProducer(input.id);
      if (producer == nullptr) continue;
      const SlotOperand& output = members[producer->member].slot.outputs[producer->output];
      if (!sameOperand(input, output)) return failedRange("an edge's producer and consumer disagree on its operand layout");
      if (!identityRead(d, i)) return failedRange("a range edge is not an identity-aligned read");
      if (!hasId(consumed, input.id)) consumed.push_back(input.id);
    }
    for (size_t k = 0; k < d.slot.outputs.size(); ++k) {
      const SlotOperand& output = d.slot.outputs[k];
      if (output.id == SlotOperand::kUnwiredOperand || output.id < 0) return failedRange("range output has no plan identity");
      if (findProducer(output.id) != nullptr)
        return failedRange("range outputs reuse a plan identity");
      producers.push_back(ProducerEntry{output.id, m, k});
    }
  }
  struct ArgEntry {
    LongType id;
    int index;
  };
  std::vector<ArgEntry> arguments;
  arguments.reserve(members.size() * 3);
  auto findArg = [&](LongType id) -> int {
    for (const auto& a : arguments)
      if (a.id == id) return a.index;
    return -1;
  };
  for (size_t m = 0; m < members.size(); ++m) {
    const RowDispatch& d = members[m];
    for (const SlotOperand& input : d.slot.inputs) {
      const ProducerEntry* source = findProducer(input.id);
      const bool fromRange = source != nullptr && source->member < m;
      if (source != nullptr && !fromRange)
        return failedRange("a range input reads an output before its producer");
      if (fromRange && !hasId(segmentOutputs, input.id)) {
        RangeSource edge;
        edge.member = static_cast<int>(source->member);
        edge.output = static_cast<int>(source->output);
        plan.inputs[m].push_back(edge);
      } else {
        int argIdx = findArg(input.id);
        if (argIdx < 0) {
          argIdx = static_cast<int>(plan.kernel.inputs.size());
          plan.kernel.inputs.push_back(input);
          arguments.push_back(ArgEntry{input.id, argIdx});
        } else if (!sameOperand(plan.kernel.inputs[static_cast<size_t>(argIdx)], input)) {
          return failedRange("shared range inputs disagree on operand layout");
        }
        plan.inputs[m].push_back(RangeSource{argIdx});
      }
    }
    for (const SlotOperand& output : d.slot.outputs) {
      if (hasId(consumed, output.id) && !hasId(segmentOutputs, output.id)) {
        plan.outputs[m].push_back(-1);
      } else {
        plan.outputs[m].push_back(static_cast<int>(plan.kernel.outputs.size()));
        plan.kernel.outputs.push_back(output);
      }
    }
  }
  // Every member's non-draw RUNTIME_STATE operands, after all tensor inputs (every lane binds runtime operands
  // after the tensor arguments), in member then operand order. Each takes a range-unique id in the reserved
  // runtime-operand range (kUnwiredOperand + 1 + its range-wide index; describeRuntimeState's ids are unique only
  // within one dispatch), and member m's input slot.inputs.size() + state -- the ordinal its templates read --
  // resolves to it through plan.inputs[m]. runtimeStateSources names the (member, state) behind each argument.
  for (size_t m = 0; m < members.size(); ++m) {
    const RowDispatch& d = members[m];
    for (size_t state = 0; state < d.runtimeState.size(); ++state) {
      if (runtimeStateContent(d, state) == RuntimeStateContent::SHAPE_TABLE) {
        // The range's one table takes its place (appendRangeShapeTable, below).
        plan.inputs[m].push_back(RangeSource{});
        continue;
      }
      SlotOperand operand = d.runtimeState[state];
      operand.id = SlotOperand::kUnwiredOperand + 1 + static_cast<LongType>(plan.kernel.runtimeStateSources.size());
      plan.inputs[m].push_back(RangeSource{static_cast<int>(plan.kernel.inputs.size())});
      plan.kernel.inputs.push_back(operand);
      plan.kernel.runtimeStateSources.push_back(
          DispatchKernel::RuntimeStateSource{static_cast<int>(m), static_cast<int>(state)});
    }
  }
  // ADR-0194 R1: the range kernel's SHAPE_TABLE, after every other runtime operand.
  appendRangeShapeTable(members, plan);
  return plan;
}

std::string storageRetypeEdgeRejection(const std::vector<RowDispatch>& members) {
  struct Held {
    LongType id;
    DataType type;
    DataType liveType;
    size_t member;
    bool output;
  };
  std::vector<Held> held;
  held.reserve(members.size() * 3);
  const auto typeName = [](DataType type, DataType liveType) {
    return liveType == DataType::UNKNOWN ? DataTypeUtils::asString(type)
                                         : DataTypeUtils::asString(type) + " (the storage view of a " +
                                               DataTypeUtils::asString(liveType) + " array)";
  };
  const auto visit = [&](const SlotOperand& operand, size_t member, bool output) -> std::string {
    if (operand.id == SlotOperand::kUnwiredOperand) return std::string();
    const Held* found = nullptr;
    for (const Held& h : held) {
      if (h.id == operand.id) {
        found = &h;
        break;
      }
    }
    if (found == nullptr) {
      held.push_back(Held{operand.id, operand.type, operand.liveType, member, output});
      return std::string();
    }
    const Held& first = *found;
    if (first.type == operand.type && first.liveType == operand.liveType) return std::string();
    if (first.liveType == DataType::UNKNOWN && operand.liveType == DataType::UNKNOWN) return std::string();
    return "value " + std::to_string(operand.id) + " is " + (first.output ? "written" : "read") + " by member " +
           std::to_string(first.member) + " as " + typeName(first.type, first.liveType) + " and " +
           (output ? "written" : "read") + " by member " + std::to_string(member) + " as " +
           typeName(operand.type, operand.liveType) +
           "; the lane declares no bit-exact retype inside one range (LaneTableTraits::retypesStorageViewsInRange), "
           "so the value crosses a segment cut through memory, bound at each side's own type";
  };
  for (size_t m = 0; m < members.size(); ++m) {
    for (const SlotOperand& operand : members[m].slot.inputs) {
      const std::string why = visit(operand, m, false);
      if (!why.empty()) return why;
    }
    for (const SlotOperand& operand : members[m].slot.outputs) {
      const std::string why = visit(operand, m, true);
      if (!why.empty()) return why;
    }
  }
  return std::string();
}

bool stagedScratchEdgeRetypes(const SlotOperand& operand, DataType held) {
  if (operand.liveType == DataType::UNKNOWN || held == DataType::UNKNOWN || operand.type == held) return false;
  const ElementTypeInfo& view = elementTypeInfo(operand.type);
  const ElementTypeInfo& own = elementTypeInfo(held);
  return !(view.isInteger() && own.isInteger() && view.storageBits == own.storageBits);
}

namespace {

// Each scratch edge of `d`'s parts, in part order: `visit(part, operand, ordinal, held, write)` for every scratch-bound
// read (an extended operand index, or a partInputRoles role, exactly as emitMemberStage binds them) and every row-call
// result sink (partOutputScratch, then each partMoreResultSinks entry), with the type the ordinal is held at. The first
// non-empty answer ends the walk.
template <typename Visit>
std::string visitStagedScratchEdges(const RowDispatch& d, Visit&& visit) {
  const size_t realInputs = d.slot.inputs.size();
  const size_t scratchCount = d.matmulScratchTypes.size();
  const auto heldOf = [&](int ordinal) {
    return ordinal >= 0 && static_cast<size_t>(ordinal) < scratchCount ? d.matmulScratchTypes[static_cast<size_t>(ordinal)]
                                                                        : DataType::UNKNOWN;
  };
  for (size_t p = 0; p < d.matmulParts.size(); ++p) {
    const RowDispatch& part = d.matmulParts[p];
    const auto read = [&](int role, size_t operand) -> std::string {
      if (operand >= part.slot.inputs.size()) return std::string();
      if (matmulOperandIsRealOutput(role, realInputs, scratchCount)) {
        const int outIdx = matmulRealOutputIndex(role, realInputs, scratchCount);
        const DataType held =
            outIdx >= 0 && static_cast<size_t>(outIdx) < d.slot.outputs.size()
                ? d.slot.outputs[static_cast<size_t>(outIdx)].type
                : DataType::UNKNOWN;
        return visit(p, part.slot.inputs[operand], -1, held, false);
      }
      if (!matmulOperandIsScratch(role, realInputs)) {
        const DataType held =
            role >= 0 && static_cast<size_t>(role) < d.slot.inputs.size()
                ? d.slot.inputs[static_cast<size_t>(role)].type
                : DataType::UNKNOWN;
        return visit(p, part.slot.inputs[operand], -1, held, false);
      }
      const int ordinal = matmulScratchOrdinal(role, realInputs);
      return visit(p, part.slot.inputs[operand], ordinal, heldOf(ordinal), false);
    };
    if (part.partInputRoles.empty()) {
      for (size_t at = 0; at < part.slot.inputs.size(); ++at) {
        if (part.slot.inputs[at].type == DataType::UNKNOWN) continue;
        const std::string why = read(static_cast<int>(at), at);
        if (!why.empty()) return why;
      }
    } else {
      for (size_t k = 0; k < part.partInputRoles.size(); ++k) {
        const std::string why = read(part.partInputRoles[k], k);
        if (!why.empty()) return why;
      }
    }
    bool hasScratch0 = part.partOutputScratch >= 0 || part.matmulAddressing.outputScratch >= 0;
    for (const ReduceContract& r : part.reduceOutputs) {
      if (r.outputScratch >= 0) {
        hasScratch0 = true;
        break;
      }
    }
    std::vector<int> sinks;
    if (part.partOutputScratch >= 0 || !part.partMoreResultSinks.empty()) {
      sinks.push_back(part.partOutputScratch);
      for (const RowDispatch::PartResultSink& sink : part.partMoreResultSinks) sinks.push_back(sink.scratch);
    } else if (part.matmulAddressing.outputScratch >= 0) {
      sinks.push_back(part.matmulAddressing.outputScratch);
    } else {
      for (const ReduceContract& r : part.reduceOutputs) sinks.push_back(r.outputScratch);
    }
    std::vector<int> realSinks{
        hasScratch0 ? -1
                    : (part.matmulAddressing.outputIndex >= 0 ? part.matmulAddressing.outputIndex
                                                              : static_cast<int>(p))};
    for (const RowDispatch::PartResultSink& sink : part.partMoreResultSinks) realSinks.push_back(sink.realOutput);
    const size_t sinkCount = std::min(std::max(sinks.size(), realSinks.size()), part.slot.outputs.size());
    for (size_t k = 0; k < sinkCount; ++k) {
      if (k < sinks.size() && sinks[k] >= 0) {
        const std::string why = visit(p, part.slot.outputs[k], sinks[k], heldOf(sinks[k]), true);
        if (!why.empty()) return why;
      } else if (k < realSinks.size() && realSinks[k] >= 0 &&
                 static_cast<size_t>(realSinks[k]) < d.slot.outputs.size()) {
        const std::string why =
            visit(p, part.slot.outputs[k], -1, d.slot.outputs[static_cast<size_t>(realSinks[k])].type, true);
        if (!why.empty()) return why;
      }
    }
  }
  return std::string();
}

}  // namespace

std::string stagedScratchRetypeRejection(const RowDispatch& d, bool laneRetypesScratch) {
  return visitStagedScratchEdges(
      d, [laneRetypesScratch](size_t part, const SlotOperand& operand, int ordinal, DataType held, bool write) {
        if (!stagedScratchEdgeRetypes(operand, held)) return std::string();
        const std::string targetDesc =
            ordinal >= 0 ? ("scratch ordinal " + std::to_string(ordinal))
                         : (write ? "a parent real output" : "a parent real operand");
        const std::string edge = "part " + std::to_string(part) + (write ? " writes " : " reads ") + targetDesc +
                                 " (" + DataTypeUtils::asString(held) + ") as " +
                                 DataTypeUtils::asString(operand.type) + ", the storage view of a " +
                                 DataTypeUtils::asString(operandLiveType(operand)) + " value";
        if (elementTypeInfo(operand.type).storageBits != elementTypeInfo(held).storageBits)
          return edge + ", whose width differs from the ordinal's (a storage view never changes width)";
        if (!laneRetypesScratch)
          return edge + "; the lane has no bit-exact scratch retype (LaneTableTraits::retypesScratchStorage, the "
                        "lane's retypeScratch), and a numeric conversion would change the bits";
        return std::string();
      });
}

bool stagedScratchRetypes(const RowDispatch& d) {
  return !visitStagedScratchEdges(d, [](size_t, const SlotOperand& operand, int, DataType held, bool) {
            return stagedScratchEdgeRetypes(operand, held) ? std::string("retype") : std::string();
          }).empty();
}

KernelStages dispatchRangeStages(const std::vector<RowDispatch>& members, const DispatchRangePlan& plan,
                                 const LaneTableTraits& traits) {
  if (!plan.ok() || members.empty()) {
    KernelStages result;
    result.rejection = !plan.ok() ? plan.rejection : "the range has no member";
    return result;
  }
  const size_t scheduled = plan.producer >= 0 ? static_cast<size_t>(plan.producer) : 0;
  if (scheduled >= members.size()) {
    KernelStages result;
    result.rejection = "the range names no producer";
    return result;
  }
  // A chained member reads or extends the producer's LAST stage; a producer that repeats a stage range
  // (U7 rowgraph-loop) runs alone, so its rounds never carry another member's work.
  if (members.size() > 1 && !members[scheduled].matmulLoops.empty()) {
    KernelStages result;
    result.rejection = "a program that repeats a stage range (a RowGraph LOOP body) does not chain";
    return result;
  }
  return dispatchRangeMemberStages(members, plan, traits, scheduled);
}

KernelStages dispatchRangeMemberStages(const std::vector<RowDispatch>& members, const DispatchRangePlan& plan,
                                       const LaneTableTraits& traits, size_t member) {
  const auto failed = [](const std::string& why) {
    KernelStages result;
    result.rejection = why;
    return result;
  };
  if (!plan.ok()) return failed(plan.rejection);
  if (member >= members.size() || member >= plan.inputs.size() || member >= plan.outputs.size())
    return failed("the range wires no member " + std::to_string(member));
  KernelStages stages = dispatchStages(members[member], traits);
  if (!stages.ok() || members.size() == 1) return stages;
  // ADR-0194 R1: a stage that counts its rows from SHAPE_TABLE extents names its program's own kernel arguments
  // (stageRowExtentsRejection: slot inputs, then the outputs after the runtime operands); the range kernel numbers
  // its arguments its own way (planDispatchRange), so each extent names the range kernel argument holding the same
  // extent: the member input's kernel argument, the member output's kernel output, or -- for an output that is an
  // internal edge, which is no argument -- kernel output 0, whose shape is the range's space like every range
  // output's (planDispatchRange's chained-MAP rule). The same rule for every member: the scheduled one's stages
  // run the range, and each MAP member after it is emitted from its own (emitAdmittedDispatchRangeStage), all
  // inside the one range kernel whose table the lane reads.
  const RowDispatch& d = members[member];
  const size_t slotInputs = d.slot.inputs.size();
  const size_t memberKernelInputs = slotInputs + d.runtimeState.size();
  const size_t rangeKernelInputs = plan.kernel.inputs.size();
  for (KernelStage& stage : stages.stages)
    for (KernelStageExtent& extent : stage.rowExtents) {
      const std::string which = row_dispatch::memberName(d) + ": a stage row extent";
      if (extent.argument >= 0 && static_cast<size_t>(extent.argument) < slotInputs) {
        const RangeSource& source = plan.inputs.at(member).at(static_cast<size_t>(extent.argument));
        if (source.argument < 0) return failed(which + " reads an internal edge, which the range table holds no record of");
        extent.argument = source.argument;
      } else if (extent.argument >= 0 && static_cast<size_t>(extent.argument) >= memberKernelInputs &&
                 static_cast<size_t>(extent.argument) - memberKernelInputs < d.slot.outputs.size()) {
        if (plan.kernel.outputs.empty()) return failed(which + " names an output of a range that stores none");
        const int target = plan.outputs.at(member).at(static_cast<size_t>(extent.argument) - memberKernelInputs);
        extent.argument = static_cast<int>(rangeKernelInputs) + (target >= 0 ? target : 0);
      } else {
        return failed(which + " names kernel argument " + std::to_string(extent.argument) +
                      ", which the SHAPE_TABLE holds no record of");
      }
    }
  return stages;
}

namespace {

bool exprOpIsExpensiveTranscendental(ExprOp op) {
  switch (op) {
    case ExprOp::EXP:
    case ExprOp::EXPM1:
    case ExprOp::LOG:
    case ExprOp::LOG1P:
    case ExprOp::SQRT:
    case ExprOp::TANH:
    case ExprOp::SIN:
    case ExprOp::COS:
    case ExprOp::TAN:
    case ExprOp::ERF:
    case ExprOp::ERFC:
    case ExprOp::POW:
    case ExprOp::ATAN2:
    case ExprOp::ASIN:
    case ExprOp::ACOS:
    case ExprOp::ATAN:
    case ExprOp::SINH:
    case ExprOp::COSH:
    case ExprOp::ASINH:
    case ExprOp::ACOSH:
    case ExprOp::ATANH:
    case ExprOp::FMOD:
    case ExprOp::REMAINDER:
      return true;
    default:
      return false;
  }
}

void accumulateExprGraphCost(const ExprGraph& graph, int& aluOps, bool& hasTranscendental) {
  const auto& nodes = graph.nodes();
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprOp op = nodes[i].op;
    if (op == ExprOp::INPUT || op == ExprOp::SCALAR_PARAM || op == ExprOp::CONST_F ||
        op == ExprOp::STORAGE_ROUND || op == ExprOp::POSITION_WORD) {
      continue;
    }
    if (op == ExprOp::BOUNDED_LOOP) {
      accumulateExprGraphCost(graph.loopBody(static_cast<int32_t>(i)).body, aluOps, hasTranscendental);
      continue;
    }
    ++aluOps;
    if (exprOpIsExpensiveTranscendental(op)) hasTranscendental = true;
  }
}

// TVM PR #21338 broadcast-recomputation guard: estimate redundant ALU work when a multi-member
// range contains an expensive producer (transcendental or >=4 arithmetic ops) whose inputs or
// internal edges expand across a GPU broadcast >= maxThreadsPerBlock. Cheap broadcasts (bias add,
// scale mul) and same-shape chains return 0.0.
double broadcastRecomputePenalty(const std::vector<RowDispatch>& members, const DispatchRangePlan& plan) {
  if (members.size() < 2) return 0.0;
  LongType maxThreadsPerBlock = 256;
  if (members.front().slot.device.maxWorkgroupSize > maxThreadsPerBlock) {
    maxThreadsPerBlock = members.front().slot.device.maxWorkgroupSize;
  }
  double penalty = 0.0;
  for (size_t m = 0; m < members.size(); ++m) {
    const RowDispatch& d = members[m];
    if (d.kind != RowProgramKind::MAP || d.map.invocation.spec == nullptr) continue;
    int aluOps = 0;
    bool hasTranscendental = false;
    accumulateExprGraphCost(d.map.invocation.spec->body, aluOps, hasTranscendental);
    if (!hasTranscendental && aluOps < 4) continue;

    LongType outElems = 0;
    for (const SlotOperand& out : d.slot.outputs) {
      if (out.elements() > outElems) outElems = out.elements();
    }
    if (outElems <= 0) continue;

    // Check whether this expensive member operates over a broadcast-expanded domain (all inputs
    // have fewer elements than outElems, or an internal-edge input is broadcast-expanded by >=
    // maxThreadsPerBlock across the consumer's output space).
    LongType maxExpansion = 1;
    bool allInputsSmaller = !d.slot.inputs.empty();
    for (size_t i = 0; i < d.slot.inputs.size(); ++i) {
      const LongType inElems = d.slot.inputs[i].elements();
      if (inElems <= 0 || inElems >= outElems) {
        allInputsSmaller = false;
        continue;
      }
      const LongType ratio = outElems / inElems;
      const bool isInternalEdge = (m < plan.inputs.size() && i < plan.inputs[m].size() && plan.inputs[m][i].member >= 0);
      if (isInternalEdge && ratio > maxExpansion) maxExpansion = ratio;
    }
    if (allInputsSmaller) {
      LongType maxInputElems = 1;
      for (const SlotOperand& in : d.slot.inputs) {
        if (in.elements() > maxInputElems) maxInputElems = in.elements();
      }
      const LongType domainExpansion = outElems / maxInputElems;
      if (domainExpansion > maxExpansion) maxExpansion = domainExpansion;
    }
    if (maxExpansion >= maxThreadsPerBlock) {
      const double cappedExpansion = static_cast<double>(std::min<LongType>(maxExpansion, 4096));
      const double opWeight = hasTranscendental ? 8.0 : 1.0;
      penalty += cappedExpansion * opWeight * static_cast<double>(aluOps) / 64.0;
    }
  }
  return penalty;
}

}  // namespace

double scoreDispatchRange(const std::vector<RowDispatch>& members, const DispatchRangePlan& plan) {
  if (!plan.ok() || members.empty() || !fusionScoringEnabled()) return 0.0;
  double bytes = 0.0;
  for (size_t m = 0; m < members.size(); ++m)
    for (size_t k = 0; k < plan.outputs.at(m).size(); ++k)
      if (plan.outputs[m][k] < 0) {
        const SlotOperand& output = members[m].slot.outputs.at(k);
        bytes += static_cast<double>(output.elements()) * DataTypeUtils::sizeOfElement(output.type);
      }
  double score = bytes * 10.0 / (1024.0 * 1024.0) + 15.0 * static_cast<double>(members.size() - 1);
  if (members.size() > 256) score -= 0.1 * static_cast<double>(members.size() - 256);
  for (size_t m = 1; m < members.size(); ++m)
    if ((stagesAsMatmul(members[m - 1].kind) || members[m - 1].kind == RowProgramKind::NORM) &&
        (members[m].kind == RowProgramKind::MAP || members[m].kind == RowProgramKind::CAST)) score += 40.0;
  score -= broadcastRecomputePenalty(members, plan);
  return score;
}

}  // namespace kernelspec
}  // namespace sd
