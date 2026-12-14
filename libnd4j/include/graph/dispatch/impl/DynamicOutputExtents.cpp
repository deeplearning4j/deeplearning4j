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

#include <graph/dispatch/DynamicOutputExtents.h>

#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <graph/Context.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/NativeSlotRegion.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/IndexMovement.h>
#include <graph/dispatch/IndexMovementSlot.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <graph/dispatch/CoordinateCompactionContractSlot.h>
#include <helpers/ConstantShapeHelper.h>
#include <ops/declarable/DeclarableOp.h>

#include <exception>

namespace sd {
namespace kernelspec {

namespace {

// The live array each input of `slot` reads: an earlier slot's output
// (source >= 0) or an external input (source -(i + 1)), the convention every
// plan source index follows. Null when the array is not there.
std::vector<NDArray*> liveSlotInputs(const graph::NativeSlot& slot, NDArray** externalInputs, int numExternalInputs,
                                     NDArray** outputSlots, int totalOutputSlots) {
  std::vector<NDArray*> inputs(static_cast<size_t>(slot.wiring.numInputs), nullptr);
  for (int i = 0; i < slot.wiring.numInputs; ++i) {
    const int src = slot.wiring.inputSourceIndices != nullptr ? slot.wiring.inputSourceIndices[i] : 0;
    if (src >= 0) {
      if (outputSlots != nullptr && src < totalOutputSlots) inputs[static_cast<size_t>(i)] = outputSlots[src];
    } else if (externalInputs != nullptr && -(src + 1) < numExternalInputs) {
      inputs[static_cast<size_t>(i)] = externalInputs[-(src + 1)];
    }
  }
  return inputs;
}

const LongType* compactionProgramOutputShapeInfo(const graph::NativeSlot& slot,
                                                 const std::vector<CompactionOperand>& inputs, int outputIndex,
                                                 bool dataDependentOnly, std::string& reason);

}  // namespace

bool hostShapesDataDependentExtent(const graph::NativeSlot& slot) {
  if (!slot.hasDynamicOutputSize() || slot.ident.op == nullptr) return false;
  const KernelSpec* row = metaOpRow(slot);
  if (row == nullptr || row->compactionKind != KernelSpec::CompactionKind::NONE) return false;
  const IndexCheckGuard guard = describeIndexCheckGuard(slot);
  if (guard.segment != SegmentReduction::NONE) {
    return guard.guardCase == IndexCheckGuardCase::FROZEN_CONSTANT ||
           guard.guardCase == IndexCheckGuardCase::EXTERNAL_INPUT ||
           guard.guardCase == IndexCheckGuardCase::DEVICE_PRODUCED;
  }
  if (row->composite == nullptr && row->compositeAlternatives.empty() && row->name != "dynamic_stitch") return false;
  const ops::OpDescriptor* descriptor = slot.ident.op->getOpDescriptor();
  return descriptor != nullptr && descriptor->declaresShapeValueInputs();
}

const LongType* hostShapedOutputShapeInfo(const graph::NativeSlot& slot, const std::vector<NDArray*>& inputs,
                                          const std::vector<const LongType*>& recordedShapes, int outputIndex,
                                          std::string& reason) {
  if (!hostShapesDataDependentExtent(slot)) {
    reason = "the slot's extent is not its shape function over operands its guard holds on the host";
    return nullptr;
  }
  if (outputIndex < 0 || outputIndex >= slot.wiring.numOutputs) {
    reason = "output " + std::to_string(outputIndex) + " is outside the slot's " +
             std::to_string(slot.wiring.numOutputs) + " outputs";
    return nullptr;
  }
  if (static_cast<int>(inputs.size()) != slot.wiring.numInputs) {
    reason = "the slot reads " + std::to_string(slot.wiring.numInputs) + " inputs, but " +
             std::to_string(inputs.size()) + " were given";
    return nullptr;
  }
  if (!recordedShapes.empty() && static_cast<int>(recordedShapes.size()) != slot.wiring.numInputs) {
    reason = "the slot reads " + std::to_string(slot.wiring.numInputs) + " inputs, but " +
             std::to_string(recordedShapes.size()) + " recorded shapes were given";
    return nullptr;
  }
  // The operands whose values the shape function reads: either the ones the
  // guard holds on the host, or (for composite dynamic-extent ops without an
  // index guard, e.g. bincount) the declared shape-value inputs. Any other
  // input is read for its shape alone.
  const IndexCheckGuard guard = describeIndexCheckGuard(slot);
  const ops::OpDescriptor* descriptor = slot.ident.op->getOpDescriptor();
  auto needsHostValues = [&](int index) -> bool {
    if (guard.segment != SegmentReduction::NONE) {
      return index == guard.indexOperand || index == guard.countOperand;
    }
    return descriptor != nullptr && descriptor->declaresShapeValueInputs() &&
           descriptor->usesInputValuesForShape(index, slot.wiring.numInputs, slot.args.numIArgs, slot.args.bArgs,
                                               slot.args.numBArgs);
  };
  ShapeList inputShapes;
  graph::Context ctx(1);
  // Shape-only stand-ins (no payload) for inputs known by their recorded
  // shape alone, the shape pre-pass's own stand-in form; owned here.
  std::vector<NDArray*> standIns;
  auto release = [&standIns]() {
    for (NDArray* standIn : standIns) delete standIn;
    standIns.clear();
  };
  for (int i = 0; i < slot.wiring.numInputs; ++i) {
    NDArray* input = inputs[static_cast<size_t>(i)];
    const bool hostValues = needsHostValues(i);
    if (input == nullptr) {
      if (hostValues) {
        reason = "input " + std::to_string(i) + " holds the values the shape function reads and has no live array";
        release();
        return nullptr;
      }
      const LongType* recorded = recordedShapes.empty() ? nullptr : recordedShapes[static_cast<size_t>(i)];
      if (recorded == nullptr) {
        reason = "input " + std::to_string(i) + " has neither a live array nor a recorded shape";
        release();
        return nullptr;
      }
      input = new NDArray(nullptr, const_cast<LongType*>(recorded), LaunchContext::defaultContext(), false, 0);
      standIns.push_back(input);
    } else if (hostValues && !input->isEmpty()) {
      auto* db = input->dataBuffer();
      if (db == nullptr || (db->primary() == nullptr && db->special() == nullptr)) {
        reason = "input " + std::to_string(i) +
                 " holds the values the shape function reads and has no materialized payload";
        release();
        return nullptr;
      }
    }
    inputShapes.push_back(input->shapeInfo());
    ctx.setInputArray(i, input);
  }
  graph::setSlotArguments(ctx, slot.args, slot.legacy.legacyOpType);
  ctx.setShapeFunctionOverride(false);
  ShapeList* shapes = nullptr;
  const LongType* result = nullptr;
  // The shape function reads the guard-held values on the host. Under graph capture or DSP
  // replay syncToPrimary skips the D2H and counts the read (tl_staleHostReadSkips), so a value
  // read here would be the stale host copy and the extent wrong. Reported the way
  // DeclarableOp::execute reports its own (STALE_HOST_READ, GRAPH_REPLAY). Diagnostic only:
  // it reads the thread-local counter and changes nothing.
  const bool staleHostReadDiag = DSP_DIAG_ENABLED(GRAPH_REPLAY);
  const long long staleHostReadsBefore = staleHostReadDiag ? tl_staleHostReadSkips : 0;
  try {
    shapes = slot.ident.op->calculateOutputShape(&inputShapes, ctx);
    if (shapes == nullptr || static_cast<int>(shapes->size()) <= outputIndex || shapes->at(outputIndex) == nullptr) {
      reason = "the shape function of " + slot.ident.opName + " stated no output " + std::to_string(outputIndex);
    } else {
      result = ConstantShapeHelper::getInstance().createFromExisting(const_cast<LongType*>(shapes->at(outputIndex)));
    }
  } catch (const std::exception& e) {
    reason = "the shape function of " + slot.ident.opName + " failed: " + e.what();
    result = nullptr;
  }
  if (staleHostReadDiag) {
    const long long staleHostReads = tl_staleHostReadSkips - staleHostReadsBefore;
    if (staleHostReads > 0) {
      DSP_DIAG(GRAPH_REPLAY,
               "STALE_HOST_READ site=hostShapedOutputShapeInfo op=%s output=%d reads=%lld replay=%d: the "
               "host-shaped extent read its guard-held values with the D2H skipped under graph capture or "
               "DSP replay, so the extent is stale",
               slot.ident.opName.c_str(), outputIndex, staleHostReads, tl_dspReplayActive ? 1 : 0);
    }
  }
  delete shapes;
  release();
  return result;
}

const LongType* dataDependentOutputProgramShapeInfo(const graph::NativeSlot& slot,
                                                    const std::vector<NDArray*>& inputs,
                                                    const std::vector<const LongType*>& recordedShapes,
                                                    int outputIndex, std::string& reason) {
  if (hostShapesDataDependentExtent(slot))
    return hostShapedOutputShapeInfo(slot, inputs, recordedShapes, outputIndex, reason);
  if (!slot.hasDynamicOutputSize()) {
    reason = "the slot has no data-dependent output extent";
    return nullptr;
  }
  if (static_cast<int>(inputs.size()) != slot.wiring.numInputs ||
      (!recordedShapes.empty() && static_cast<int>(recordedShapes.size()) != slot.wiring.numInputs)) {
    reason = "the slot reads " + std::to_string(slot.wiring.numInputs) + " inputs, but " +
             std::to_string(inputs.size()) + " arrays and " + std::to_string(recordedShapes.size()) +
             " recorded shapes were given";
    return nullptr;
  }
  std::vector<CompactionOperand> operands;
  for (int i = 0; i < slot.wiring.numInputs; ++i) {
    const size_t at = static_cast<size_t>(i);
    const LongType* info = inputs[at] != nullptr ? inputs[at]->shapeInfo()
                                                 : (recordedShapes.empty() ? nullptr : recordedShapes[at]);
    if (info == nullptr) {
      reason = "input " + std::to_string(i) + " has neither a live array nor a recorded shape";
      return nullptr;
    }
    const int rank = shape::rank(info);
    std::vector<LongType> extents(shape::shapeOf(info), shape::shapeOf(info) + rank);
    const LongType length = shape::isEmptyConst(info) ? LongType{0} : shape::length(info);
    operands.push_back(CompactionOperand{std::move(extents), length, ArrayOptions::dataType(info)});
  }
  // Every output of the program: unique's inverse indices have no recorded
  // shape before the slot first runs either, yet its inputs fix them exactly.
  return compactionProgramOutputShapeInfo(slot, operands, outputIndex, /*dataDependentOnly=*/false, reason);
}

bool resolveCompactionContractForSlot(const char* engine, int deviceOrdinal, graph::NativeSlot* slots,
                                      int slotIndex, NDArray** externalInputs, int numExternalInputs,
                                      NDArray** outputSlots, int totalOutputSlots,
                                      CoordinateCompactionContract& outContract, std::string& reason) {
  // An executing segment is not handed the plan's slot count. The slot and
  // every producer of its operands lie in slots[0, slotIndex], so that prefix
  // is the plan this description reads: describeSlot requires the slot to lie
  // inside the count it is given and resolves a producer's recorded shape only
  // below it. A count of 0 described no slot at all, so every data-dependent
  // output failed here after its lane had produced it (ADR-0144).
  DeviceProfile device;
  reason = findDeviceProfile(engine, deviceOrdinal, device);
  if (!reason.empty()) return false;
  const RowDispatch dispatch = dispatchSlot(device, slots, slotIndex, slotIndex + 1, outputSlots, totalOutputSlots,
                                            externalInputs, numExternalInputs);
  outContract = dispatch.compaction;
  if (outContract.kind == KernelSpec::CompactionKind::NONE || !outContract.ok()) {
    reason = outContract.reason.empty() ? "the dispatcher composed no compaction program for this slot"
                                        : outContract.reason;
    return false;
  }
  widenCompactionContractToUpperBound(outContract);
  return true;
}

const LongType* buildCompactionOutputShapeInfo(KernelSpec::CompactionKind kind, int outputIndex, int rank,
                                               DataType dtype, LongType length, std::string& reason) {
  using Kind = KernelSpec::CompactionKind;
  auto& helper = ConstantShapeHelper::getInstance();
  if (kind == Kind::WHERE_COORDINATES) {
    if (length > 0) {
      return helper.createShapeInfo(dtype, 'c', std::vector<LongType>{length, static_cast<LongType>(rank)});
    }
    std::vector<LongType> emptyShape{0, static_cast<LongType>(rank)};
    return helper.emptyShapeInfoWithShape(dtype, emptyShape);
  }
  if (kind == Kind::WHERE_NP) {
    // where_np's 1-input coordinate form declares its output dtype as a
    // fixed INT64 in its own native DECLARE_SHAPE_FN (generic/boolean/
    // where_np.cpp: vectorShapeInfo(numOfTrue, INT64) / emptyShapeInfo(INT64)
    // -- never parameterized on a caller-chosen type the way
    // WHERE_COORDINATES' INT32 build ABI is). Honour the caller's `dtype`
    // instead of silently overriding it: anything other than the op's one
    // fixed declaration is a contract violation, not a value to coerce.
    if (dtype != DataType::INT64) {
      reason = "where_np coordinate outputs are fixed to INT64 by its native DECLARE_SHAPE_FN; requested " +
               DataTypeUtils::asString(dtype) + " cannot be honoured";
      return nullptr;
    }
    return length > 0 ? helper.vectorShapeInfo(length, DataType::INT64) : helper.emptyShapeInfo(DataType::INT64);
  }
  if (kind == Kind::UNIQUE && outputIndex == 0) {
    return length > 0 ? helper.vectorShapeInfo(length, dtype) : helper.emptyShapeInfo(dtype);
  }
  if (kind == Kind::NON_MAX_SUPPRESSION) {
    std::vector<LongType> emptyShape{0};
    return length > 0 ? helper.vectorShapeInfo(length, DataType::INT32)
                      : helper.emptyShapeInfoWithShape(DataType::INT32, emptyShape);
  }
  // UNIQUE_COUNTS' values/counts and LIST_DIFF's values/indices: native
  // always uses vectorShapeInfo directly, length==0 included (listdiff.cpp;
  // unique.cpp's unique_with_counts neither branches on zero).
  return helper.vectorShapeInfo(length, dtype);
}

namespace {

// The shape output `outputIndex` of a compaction slot has in the program built
// over `inputs`: a data-dependent output at the upper bound
// widenCompactionContractToUpperBound derives, any other output (unique's
// inverse indices) at the contract's own extent, which its inputs fix exactly
// (native states it from the input's length). `dataDependentOnly` refuses the
// second kind, for a caller that sizes only what the program counts.
const LongType* compactionProgramOutputShapeInfo(const graph::NativeSlot& slot,
                                                 const std::vector<CompactionOperand>& inputs, int outputIndex,
                                                 bool dataDependentOnly, std::string& reason) {
  using Kind = KernelSpec::CompactionKind;
  const KernelSpec* row = metaOpRow(slot);
  if (row == nullptr || row->compactionKind == Kind::NONE) {
    reason = "the op has no compaction program";
    return nullptr;
  }
  if (inputs.empty()) {
    reason = "a compaction slot needs its inputs described to derive an output bound";
    return nullptr;
  }
  if (outputIndex < 0 || outputIndex >= slot.wiring.numOutputs) {
    reason = "output " + std::to_string(outputIndex) + " is outside the slot's " +
             std::to_string(slot.wiring.numOutputs) + " outputs";
    return nullptr;
  }
  // Placeholder outputs: the declared dtype of each output (native DECLARE_SHAPE_FN) at an extent that
  // satisfies describeCompactionContract's structural invariants (unique's inverse indices have the
  // input's length, counts and listdiff indices match the values). widenCompactionContractToUpperBound
  // below replaces every data-dependent extent, so none of these extents is read as a size.
  const CompactionOperand& first = inputs.front();
  const LongType placeholder = first.length;
  auto operand = [](DataType type, std::vector<LongType> shape) {
    LongType length = 1;
    for (LongType extent : shape) length *= extent;
    return CompactionOperand{std::move(shape), length, type};
  };
  std::vector<CompactionOperand> outputs;
  switch (row->compactionKind) {
    case Kind::WHERE_NP:
      // Native where_np states one INT64 coordinate vector per condition axis.
      for (size_t axis = 0; axis < first.shape.size(); ++axis)
        outputs.push_back(operand(DataType::INT64, {placeholder}));
      break;
    case Kind::WHERE_COORDINATES:
      // One [trueCount, rank] coordinate matrix in the build's coordinate type (where.cpp).
#if defined(HAS_LONG)
      outputs.push_back(operand(DataType::INT64, {placeholder, static_cast<LongType>(first.shape.size())}));
#else
      outputs.push_back(operand(DataType::INT32, {placeholder, static_cast<LongType>(first.shape.size())}));
#endif
      break;
    case Kind::UNIQUE:
      outputs.push_back(operand(first.type, {placeholder}));
      outputs.push_back(operand(DataType::INT64, {placeholder}));
      break;
    case Kind::UNIQUE_COUNTS:
      outputs.push_back(operand(first.type, {placeholder}));
      outputs.push_back(operand(DataType::INT64, {placeholder}));
      outputs.push_back(operand(DataType::INT64, {placeholder}));
      break;
    case Kind::LIST_DIFF:
      outputs.push_back(operand(first.type, {placeholder}));
      outputs.push_back(operand(DataType::INT64, {placeholder}));
      break;
    case Kind::NON_MAX_SUPPRESSION: {
      const LongType numBoxes = first.shape.empty() ? 0 : first.shape[0];
      outputs.push_back(operand(DataType::INT32, {numBoxes}));
      break;
    }
    default:
      reason = "the compaction kind has no data-dependent output";
      return nullptr;
  }
  if (static_cast<int>(outputs.size()) != slot.wiring.numOutputs) {
    reason = "the slot's " + std::to_string(slot.wiring.numOutputs) +
             " outputs do not match the compaction program's " + std::to_string(outputs.size());
    return nullptr;
  }
  CoordinateCompactionContract contract = describeCompactionContract(slot, inputs, outputs);
  if (!contract.ok()) {
    reason = contract.reason;
    return nullptr;
  }
  widenCompactionContractToUpperBound(contract);
  const size_t o = static_cast<size_t>(outputIndex);
  if (o >= contract.outputTypes.size() || o >= contract.outputLengths.size()) {
    reason = "the compaction contract states no output " + std::to_string(outputIndex);
    return nullptr;
  }
  const bool dataDependent =
      o < contract.outputIsDataDependentLength.size() && contract.outputIsDataDependentLength[o];
  if (dataDependentOnly && !dataDependent) {
    reason = "output " + std::to_string(outputIndex) + " is not data-dependent in length";
    return nullptr;
  }
  return buildCompactionOutputShapeInfo(contract.kind, outputIndex, contract.rank, contract.outputTypes[o],
                                        contract.outputLengths[o], reason);
}

}  // namespace

const LongType* dataDependentOutputUpperBoundShapeInfo(const graph::NativeSlot& slot,
                                                       const std::vector<CompactionOperand>& inputs,
                                                       int outputIndex, std::string& reason) {
  return compactionProgramOutputShapeInfo(slot, inputs, outputIndex, /*dataDependentOnly=*/true, reason);
}

Status growDataDependentOutputs(const char* engine, int deviceOrdinal, graph::NativeSlot* slots, int startSlot,
                                int endSlot, NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                                int totalOutputSlots, graph::DynamicOutputResizer* resizer, std::string& failReason) {
  if (resizer == nullptr) {
    failReason = "growDataDependentOutputs called with no DynamicOutputResizer";
    return Status::KERNEL_FAILURE;
  }
  for (int s = startSlot; s <= endSlot; s++) {
    if (!slots[s].hasDynamicOutputSize()) continue;
    if (hostShapesDataDependentExtent(slots[s])) {
      // Exact before launch: the shape function reads the operands the slot's
      // guard holds on the host, so every output is sized to the extent the
      // program writes and the shrink phase has nothing to read back.
      const std::vector<NDArray*> inputs =
          liveSlotInputs(slots[s], externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
      for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
        const int outSlotIdx = slots[s].wiring.outputSlotIndices[o];
        if (outSlotIdx < 0 || outSlotIdx >= totalOutputSlots) {
          failReason = "data-dependent output slot index out of range for slot " + std::to_string(s);
          return Status::KERNEL_FAILURE;
        }
        std::string shapeReason;
        const LongType* exactShape = hostShapedOutputShapeInfo(slots[s], inputs, {}, o, shapeReason);
        if (exactShape == nullptr) {
          failReason = "host-shaped extent unresolved for slot " + std::to_string(s) + ": " + shapeReason;
          return Status::KERNEL_FAILURE;
        }
        NDArray* sized = resizer->resizeDynamicOutputSlot(outSlotIdx, exactShape);
        if (sized == nullptr) {
          failReason = "resizeDynamicOutputSlot (exact) returned null for output slot " + std::to_string(outSlotIdx);
          return Status::KERNEL_FAILURE;
        }
        outputSlots[outSlotIdx] = sized;
      }
      continue;
    }
    CoordinateCompactionContract contract;
    std::string reason;
    if (!resolveCompactionContractForSlot(engine, deviceOrdinal, slots, s, externalInputs, numExternalInputs,
                                          outputSlots, totalOutputSlots, contract, reason)) {
      failReason = "upper-bound contract unresolved for slot " + std::to_string(s) + ": " + reason;
      return Status::KERNEL_FAILURE;
    }
    for (size_t o = 0; o < contract.outputIsDataDependentLength.size(); o++) {
      if (!contract.outputIsDataDependentLength[o]) continue;
      const int outSlotIdx = slots[s].wiring.outputSlotIndices[o];
      if (outSlotIdx < 0 || outSlotIdx >= totalOutputSlots) {
        failReason = "data-dependent output slot index out of range for slot " + std::to_string(s);
        return Status::KERNEL_FAILURE;
      }
      std::string shapeReason;
      const LongType* upperBoundShape = buildCompactionOutputShapeInfo(
          contract.kind, static_cast<int>(o), contract.rank, contract.outputTypes[o], contract.outputLengths[o],
          shapeReason);
      if (upperBoundShape == nullptr) {
        failReason = shapeReason.empty() ? ("could not build the upper-bound output shape for slot " +
                                            std::to_string(s))
                                         : shapeReason;
        return Status::KERNEL_FAILURE;
      }
      NDArray* grown = resizer->resizeDynamicOutputSlot(outSlotIdx, upperBoundShape);
      if (grown == nullptr) {
        failReason = "resizeDynamicOutputSlot (grow) returned null for output slot " + std::to_string(outSlotIdx);
        return Status::KERNEL_FAILURE;
      }
      outputSlots[outSlotIdx] = grown;
    }
  }
  return Status::OK;
}

Status shrinkDataDependentOutputs(const char* engine, int deviceOrdinal, graph::NativeSlot* slots, int startSlot,
                                  int endSlot, NDArray** externalInputs, int numExternalInputs,
                                  NDArray** outputSlots, int totalOutputSlots, graph::DynamicOutputResizer* resizer,
                                  DynamicExtentCountReader& reader, void* stream, bool provenNonCaptured,
                                  std::string& failReason) {
  if (resizer == nullptr) {
    failReason = "shrinkDataDependentOutputs called with no DynamicOutputResizer";
    return Status::KERNEL_FAILURE;
  }
  for (int s = startSlot; s <= endSlot; s++) {
    if (!slots[s].hasDynamicOutputSize()) continue;
    // The grow phase sized a host-shaped slot exactly; there is no count to
    // read, so neither the readback preconditions below nor a reader apply to
    // it: a lane without a count reader runs host-shaped slots.
    if (hostShapesDataDependentExtent(slots[s])) continue;
    CoordinateCompactionContract contract;
    std::string reason;
    // Re-resolving after the grow phase is safe: the dispatcher's compaction
    // contract's structural invariants (coordinate rank, unique/listdiff
    // length equalities) hold identically for the grown (upper-bound) shapes.
    if (!resolveCompactionContractForSlot(engine, deviceOrdinal, slots, s, externalInputs, numExternalInputs,
                                          outputSlots, totalOutputSlots, contract, reason)) {
      failReason = "post-launch contract unresolved for slot " + std::to_string(s) + ": " + reason;
      return Status::KERNEL_FAILURE;
    }
    bool anyDataDependent = false;
    for (bool dd : contract.outputIsDataDependentLength) anyDataDependent = anyDataDependent || dd;
    if (!anyDataDependent) continue;

    // Fail closed before touching the reader at all: a caller that has not
    // proven this call is outside any captured/replayed region, or a lane
    // whose count readback is unavailable (DynamicExtentCountReader::
    // available() == false), must never reach a device readback attempt here.
    if (!provenNonCaptured) {
      failReason = "shrinkDataDependentOutputs called without provenNonCaptured";
      return Status::KERNEL_FAILURE;
    }
    if (!reader.available()) {
      failReason = "data-dependent-extent count reader is not available on this lane";
      return Status::KERNEL_FAILURE;
    }

    LongType trueCount = 0;
    std::string readReason;
    if (!reader.readBackCount(s, contract, stream, trueCount, readReason)) {
      failReason =
          readReason.empty() ? ("count readback failed for data-dependent slot " + std::to_string(s)) : readReason;
      return Status::KERNEL_FAILURE;
    }
    if (trueCount < 0 || trueCount > contract.conditionLength) {
      failReason = "readback true count " + std::to_string(trueCount) + " exceeds the upper bound " +
                   std::to_string(contract.conditionLength) + " for slot " + std::to_string(s);
      return Status::KERNEL_FAILURE;
    }

    for (size_t o = 0; o < contract.outputIsDataDependentLength.size(); o++) {
      if (!contract.outputIsDataDependentLength[o]) continue;
      const int outSlotIdx = slots[s].wiring.outputSlotIndices[o];
      std::string shapeReason;
      const LongType* trueShape = buildCompactionOutputShapeInfo(
          contract.kind, static_cast<int>(o), contract.rank, contract.outputTypes[o], trueCount, shapeReason);
      if (trueShape == nullptr) {
        failReason = shapeReason.empty() ? ("could not build the true output shape for slot " + std::to_string(s))
                                         : shapeReason;
        return Status::KERNEL_FAILURE;
      }
      NDArray* shrunk = resizer->resizeDynamicOutputSlot(outSlotIdx, trueShape);
      if (shrunk == nullptr) {
        failReason = "resizeDynamicOutputSlot (shrink) returned null for output slot " + std::to_string(outSlotIdx);
        return Status::KERNEL_FAILURE;
      }
      outputSlots[outSlotIdx] = shrunk;
    }
  }
  return Status::OK;
}

}  // namespace kernelspec
}  // namespace sd
