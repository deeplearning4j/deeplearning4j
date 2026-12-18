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

#if HAVE_MLIR

#include <config.h>
#include <array/DataTypeUtils.h>
#include <graph/cpu/MlirCpuGraphBackend.h>
#include <graph/cpu/CpuKernelExprMetadata.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/FusedKernelAbi.h>
#include <graph/CanonicalBindingLayout.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <graph/kernelspec/CompactionTemplates.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/dispatch/DynamicOutputExtents.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/RuntimeShapeTable.h>
#include <graph/dispatch/ArtifactCacheWitness.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/dispatch/LaneSegmentAdmission.h>
// The lane templates and, through FamilyStageHooks.h, the indexed-write stage hooks.
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/dispatch/RuntimeStateStaging.h>
#include <helpers/shape.h>
#include <helpers/logger.h>
#include <system/Environment.h>
#include <system/common.h>

#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/BuiltinOps.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <cctype>
#include <mutex>
#include <map>
#include <stdexcept>

namespace sd {
namespace graph {

namespace {

// ADR-0194 R4 (M2, ruling 80608be6): a positions MAP that reads its extents from its SHAPE_TABLE
// (RowDispatch::mapReadsShapeTableExtents, set by describeRuntimeState for CPU_MLIR only) is the one CPU-MLIR program
// that declares less than every(). The lane holds every kernel argument's table record: argumentExtent,
// argumentStride and argumentBase read run-time words (CpuKernelExprLane.cpp:2406-2452), stridedElementOffset keeps
// every axis of a table-held argument and coordinatesInside bounds by its run-time extents
// (RowDispatchTemplates.h:4878-4938), and a stage with rowExtents always opens the loop form with a run-time count
// (CpuKernelExprLane.cpp:2249-2257). Its text therefore holds no extent and no stride of an argument, except the
// coordinate-0 read of an input's unit axis (kernelExprReadAxes).

// The array plan binding `id` names (ArgMapping::sourceIndex encoding: an external input -(index + 1), an output slot
// its index), or null.
NDArray* boundOperandArray(LongType id, bool output, NDArray** externalInputs, int numExternalInputs,
                           NDArray** outputSlots, int totalOutputSlots) {
  ArgMapping mapping;
  mapping.sourceIndex = static_cast<int>(id);
  mapping.isOutput = output;
  return resolveFusedKernelArgument(mapping, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
}

// The dispatch's one SHAPE_TABLE runtime-state index, or -1 when it carries none or more than one.
int mapShapeTableState(const kernelspec::RowDispatch& d) {
  int found = -1;
  for (size_t state = 0; state < d.runtimeState.size(); ++state) {
    if (kernelspec::runtimeStateContent(d, state) != kernelspec::RuntimeStateContent::SHAPE_TABLE) continue;
    if (found >= 0) return -1;
    found = static_cast<int>(state);
  }
  return found;
}

// The per-axis read map of slot input `input` (kernelExprReadAxes over the described operand and index space, a fact
// of the compiled program). Every positional read of the input must state the same map. `read` is false when no
// positional read reads it. False when a read states no map or two reads state different ones.
bool mapInputAxes(const kernelspec::RowDispatch& d, size_t input, std::vector<int>& axes, bool& read) {
  axes.clear();
  read = false;
  for (const kernelspec::KernelExprMapInput& mapInput : d.map.inputs) {
    if (mapInput.bound || mapInput.stream < 0 || static_cast<size_t>(mapInput.stream) != input) continue;
    std::vector<int> placed;
    if (!kernelspec::kernelExprReadAxes(d.slot.inputs[input].shape, mapInput.read, d.map.space, placed)) return false;
    if (read && placed != axes) return false;
    axes = std::move(placed);
    read = true;
  }
  return true;
}

// What the program compiled for `dispatch` bakes, one row per binding row (`mappings`, FusedKernelBinding order).
// every() unless the range is one member that is a positions MAP reading its extents from its own SHAPE_TABLE (no
// range table), and every operand the member describes is one binding row whose array it mirrors: the same rank and
// extents, and the same stride on every non-unit axis. The live table is staged from the bound arrays
// (liveMapShapeTable), so a described operand that is not its array's own layout would read words it was not
// described with. Under the record:
//  - an input is baked on its unit axes (kExtent), where the read places coordinate 0, and on nothing else;
//  - an output bakes nothing: its extents are the index space's, read from the table, and it is written at the row's
//    run-time coordinates;
//  - an input no positional read reads, and a row no member operand claims, stay baked on every extent and stride.
// A row two operands claim (x + x) bakes what either claim bakes.
BakedExtentDeclaration mapShapeTableBakedExtents(const CpuSegmentDispatch& dispatch,
                                                 const std::vector<ArgMapping>& mappings, NDArray** externalInputs,
                                                 int numExternalInputs, NDArray** outputSlots, int totalOutputSlots) {
  if (dispatch.members.size() != 1) return BakedExtentDeclaration::every();
  const kernelspec::RowDispatch& d = dispatch.members.front();
  if (!d.mapReadsShapeTableExtents || mapShapeTableState(d) < 0 || d.slot.outputs.size() != d.map.outputs.size())
    return BakedExtentDeclaration::every();
  for (const CpuSegmentDispatch::RuntimeOperand& runtime : dispatch.runtimeOperands)
    if (runtime.rangeShapeTable) return BakedExtentDeclaration::every();

  const uint8_t all = BakedExtentDeclaration::kExtent | BakedExtentDeclaration::kStride;
  BakedExtentDeclaration record;
  record.everyExtent = false;
  record.unrecordedBaked = true;
  record.baked.resize(mappings.size());
  std::vector<bool> claimed(mappings.size(), false);
  for (size_t row = 0; row < mappings.size(); ++row) {
    NDArray* array =
        resolveFusedKernelArgument(mappings[row], externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
    if (array == nullptr) return BakedExtentDeclaration::every();
    record.baked[row].assign(static_cast<size_t>(array->rankOf()), all);
  }
  auto rowOf = [&](LongType id, bool output) -> int {
    int found = -1;
    for (size_t row = 0; row < mappings.size(); ++row) {
      if (mappings[row].isOutput != output || static_cast<LongType>(mappings[row].sourceIndex) != id) continue;
      if (found >= 0) return -1;
      found = static_cast<int>(row);
    }
    return found;
  };
  auto mirrors = [&](const kernelspec::SlotOperand& operand, int row) {
    NDArray* array =
        resolveFusedKernelArgument(mappings[static_cast<size_t>(row)], externalInputs, numExternalInputs, outputSlots,
                                   totalOutputSlots);
    if (array == nullptr || static_cast<size_t>(array->rankOf()) != operand.shape.size() ||
        operand.strides.size() != operand.shape.size())
      return false;
    for (size_t axis = 0; axis < operand.shape.size(); ++axis) {
      if (array->sizeAt(static_cast<int>(axis)) != operand.shape[axis]) return false;
      if (operand.shape[axis] > 1 && array->strideAt(static_cast<int>(axis)) != operand.strides[axis]) return false;
    }
    return true;
  };
  auto claim = [&](int row, const std::vector<uint8_t>& mask) {
    std::vector<uint8_t>& bits = record.baked[static_cast<size_t>(row)];
    if (!claimed[static_cast<size_t>(row)]) {
      bits = mask;
      claimed[static_cast<size_t>(row)] = true;
      return;
    }
    for (size_t axis = 0; axis < bits.size() && axis < mask.size(); ++axis) bits[axis] |= mask[axis];
  };

  for (size_t k = 0; k < d.slot.outputs.size(); ++k) {
    const kernelspec::SlotOperand& operand = d.slot.outputs[k];
    const int row = rowOf(operand.id, true);
    if (row < 0 || !mirrors(operand, row) || operand.shape != d.map.space) return BakedExtentDeclaration::every();
    claim(row, std::vector<uint8_t>(operand.shape.size(), 0));
  }
  for (size_t k = 0; k < d.slot.inputs.size(); ++k) {
    const kernelspec::SlotOperand& operand = d.slot.inputs[k];
    const int row = rowOf(operand.id, false);
    std::vector<int> axes;
    bool read = false;
    if (row < 0 || !mirrors(operand, row) || !mapInputAxes(d, k, axes, read)) return BakedExtentDeclaration::every();
    std::vector<uint8_t> mask(operand.shape.size(), all);
    if (read)
      for (size_t axis = 0; axis < operand.shape.size(); ++axis)
        mask[axis] = operand.shape[axis] == 1 ? BakedExtentDeclaration::kExtent : 0;
    claim(row, mask);
  }
  return record;
}

// The live SHAPE_TABLE of a MAP whose record leaves extents unbaked, from the bound arrays (offset 0: the lane binds
// view-shifted pointers), the execution's live iArgs and its integral scalars. Empty on success with `words` set;
// otherwise why the live arrays cannot be served by the program:
//  - every output spans the live index space (output 0's extents);
//  - every axis a positional read places has the live index space's extent there (the program reads that
//    coordinate from the row; unit axes are baked, so the binding check already holds them at 1);
//  - the table and the row product fit the compiled table's index-width class (runtimeShapeTableIndexWidth with
//    elementsOf(space) as the derived count, as appendRuntimeShapeTable classified it).
// Called only after fusedKernelBindingMatches accepted the binding, so every operand's rank is the compiled one.
std::string liveMapShapeTable(const kernelspec::RowDispatch& d, const std::vector<LongType>& iArgs,
                              NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                              int totalOutputSlots, std::vector<int64_t>& words) {
  const int state = mapShapeTableState(d);
  if (state < 0) return "the MAP carries no single SHAPE_TABLE operand";
  std::vector<kernelspec::ShapeTableOperandValues> inputs;
  std::vector<kernelspec::ShapeTableOperandValues> outputs;
  std::vector<LongType> space;
  LongType rows = 0;
  for (size_t k = 0; k < d.slot.outputs.size(); ++k) {
    NDArray* array =
        boundOperandArray(d.slot.outputs[k].id, true, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
    if (array == nullptr) return "output " + std::to_string(k) + " has no bound array";
    const std::vector<LongType> shape(array->shapeOf(), array->shapeOf() + array->rankOf());
    if (k == 0) {
      space = shape;
      rows = array->lengthOf();
    } else if (shape != space) {
      return "output " + std::to_string(k) + " does not span the live index space";
    }
    outputs.push_back(kernelspec::ShapeTableOperandValues{array->shapeInfo(), 0});
  }
  if (space.size() != d.map.space.size()) return "the live index space has another rank than the program's";
  for (size_t k = 0; k < d.slot.inputs.size(); ++k) {
    NDArray* array =
        boundOperandArray(d.slot.inputs[k].id, false, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
    if (array == nullptr) return "input " + std::to_string(k) + " has no bound array";
    std::vector<int> axes;
    bool read = false;
    if (!mapInputAxes(d, k, axes, read)) return "input " + std::to_string(k) + " has a read no per-axis map states";
    if (read) {
      if (static_cast<size_t>(array->rankOf()) != d.slot.inputs[k].shape.size())
        return "input " + std::to_string(k) + " has another rank than the program's";
      for (size_t axis = 0; axis < axes.size(); ++axis)
        if (axes[axis] >= 0 && array->sizeAt(axes[axis]) != space[axis])
          return "input " + std::to_string(k) + " axis " + std::to_string(axes[axis]) +
                 " does not have the live index space's extent";
    }
    inputs.push_back(kernelspec::ShapeTableOperandValues{array->shapeInfo(), 0});
  }
  std::vector<LongType> arguments;
  for (const int ordinal : d.shapeTableIArgs) {
    if (ordinal < 0 || static_cast<size_t>(ordinal) >= iArgs.size())
      return "SHAPE_TABLE size argument iArg " + std::to_string(ordinal) + " is not carried by the execution";
    arguments.push_back(iArgs[static_cast<size_t>(ordinal)]);
  }
  const std::vector<LongType> scalars = kernelspec::integralScalarValues(d, iArgs);
  arguments.insert(arguments.end(), scalars.begin(), scalars.end());
  const kernelspec::RuntimeShapeTableLayout layout =
      kernelspec::RuntimeShapeTableLayout::of(d.slot, kernelspec::shapeTableArgumentCount(d));
  kernelspec::writeRuntimeShapeTable(layout, inputs, outputs, arguments, words);
  std::string unrepresentable;
  const kernelspec::IndexWidthClass width = kernelspec::runtimeShapeTableIndexWidth(layout, words, {rows}, unrepresentable);
  if (!unrepresentable.empty()) return unrepresentable;
  if (width == kernelspec::IndexWidthClass::WIDE && d.runtimeState[static_cast<size_t>(state)].type != DataType::INT64)
    return "the live table needs the wide index-width class; the program was compiled for the narrow one";
  return "";
}

}  // namespace

bool MlirCpuGraphBackend::CompiledSegment::matchesLiveBinding(
    NativeSlot* slots, NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
    int totalOutputSlots) const {
  for (size_t member = 0; member < dispatch.members.size(); ++member) {
    const auto& args = slots[dispatch.startSlot + static_cast<int>(member)].args;
    // This central check canonicalizes only declared mutable values. A source
    // class/policy change selects a different artifact rather than rebinding a
    // scalar input as generator state or folding a new seed into old source.
    const auto& descriptor = compilationDescriptors.at(member);
    auto same = [](const auto& expected, const auto* actual, int count) {
      return count >= 0 && expected.size() == static_cast<size_t>(count) &&
          (count == 0 || (actual != nullptr &&
              std::memcmp(expected.data(), actual, expected.size() * sizeof(*actual)) == 0));
    };
    // A BOUND_WORDS bound (ADR-0194) is projected to its ordinal in the descriptor: compare through the same rule
    // when the raw tArgs differ (compilationTArgs); the identical-arguments hot path copies nothing.
    if ((!same(descriptor.tArgs, args.tArgs, args.numTArgs) &&
         kernelspec::compilationTArgs(dispatch.members[member], args.runtimeTArgs()) != descriptor.tArgs) ||
        !same(descriptor.bArgs, args.bArgs, args.numBArgs) ||
        !same(descriptor.dArgs, args.dArgs, args.numDArgs) ||
        descriptor.sArgs.size() != static_cast<size_t>(args.numSArgs)) return false;
    for (size_t s = 0; s < descriptor.sArgs.size(); ++s)
      if (descriptor.sArgs[s] != args.sArgs[s]) return false;
    // Identical live/recording arguments already have the retained canonical
    // descriptor. In particular a recorded positive seed need not equal its
    // canonical class sentinel; do not copy every graph on that hot path.
    if (!same(dispatch.members[member].slot.iArgs, args.iArgs, args.numIArgs)) {
      const auto live = args.runtimeIArgs();
      if (!kernelspec::runtimeStateBindingRejection(dispatch.members[member], live, args.runtimeTArgs()).empty())
        return false;
      if (kernelspec::compilationIArgs(dispatch.members[member], live) != descriptor.iArgs) return false;
    }
  }
  if (!fusedKernelBindingMatches(argMappings, binding, externalInputs, numExternalInputs,
                                 outputSlots, totalOutputSlots))
    return false;
  if (binding.baked.everyExtent) return true;
  // ADR-0194 R4 (M2): a program whose record leaves extents unbaked (mapShapeTableBakedExtents: one member) serves
  // the live arrays only when they keep the relations it reads its extents under and fit its table's width class.
  std::vector<int64_t> words;
  return liveMapShapeTable(dispatch.members.front(), slots[dispatch.startSlot].args.runtimeIArgs(), externalInputs,
                           numExternalInputs, outputSlots, totalOutputSlots, words)
      .empty();
}

// Backend init registers the host CPU the lane compiles for, once (CpuIRBuilder::hostDeviceProfile:
// ordinal 0, the host's vector ISA and native FP16 / BF16 arithmetic).
// Registered under a lock held across the registration; `registered` is set only after it returns, so a registration
// that throws (registerDeviceProfile refusing a device-profile override that cannot hold on the host) leaves it unset
// and the next construction registers again. std::call_once's retry after a throw is not relied on (PR 66146).
MlirCpuGraphBackend::MlirCpuGraphBackend() {
  static std::mutex hostProfileMutex;
  static bool hostProfileRegistered = false;
  std::lock_guard<std::mutex> lock(hostProfileMutex);
  if (!hostProfileRegistered) {
    kernelspec::registerDeviceProfile(kernelspec::kEngineCpuMlir, CpuIRBuilder::hostDeviceProfile());
    hostProfileRegistered = true;
  }
}
MlirCpuGraphBackend::~MlirCpuGraphBackend() = default;

MlirCpuGraphBackend& MlirCpuGraphBackend::getInstance() {
  // Published only after the constructor returns: a constructor that throws leaves it null and the next call
  // constructs again. The fast path is one acquire load; the lock is held across the construction.
  static std::atomic<MlirCpuGraphBackend*> instance{nullptr};
  MlirCpuGraphBackend* current = instance.load(std::memory_order_acquire);
  if (current != nullptr) return *current;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  current = instance.load(std::memory_order_relaxed);
  if (current == nullptr) {
    current = new MlirCpuGraphBackend();
    instance.store(current, std::memory_order_release);
  }
  return *current;
}

bool MlirCpuGraphBackend::isAvailable() const {
  return sd::mlir_runtime::MLIREngine::getInstance().initialize();
}

sd::mlir_runtime::MLIRCompileOptions MlirCpuGraphBackend::compileOptions() const {
  return sd::mlir_runtime::MLIRCompileOptions();
}

bool MlirCpuGraphBackend::isResolvable(
    const GraphBackendRequest& request) const {
  // Lowers and JIT-compiles through MLIR at run time with no shipped-artifact
  // tier: a bundle-only request is never this backend's.
  if (!request.runtimeCompilationAllowed) return false;
  return request.executionMode == GraphExecutionMode::GEM_AUTO ||
         request.executionMode == GraphExecutionMode::GEM_PORTABLE_REPLAY;
}

int MlirCpuGraphBackend::resolutionPriority(
    const GraphBackendRequest& request) const {
  (void)request;
  return 100;
}

const char* MlirCpuGraphBackend::kernelLaneEngine() const { return kernelspec::kEngineCpuMlir; }

bool MlirCpuGraphBackend::isCpuBufferBytesSlot(const GraphBackendRequest& request, NativeSlot* slots,
                                               int slotIndex) const {
  if (slots == nullptr || slotIndex < 0) return false;
  kernelspec::DeviceProfile device;
  if (!slotDeviceProfile(request, slots, slotIndex, device).empty()) return false;
  const kernelspec::RowDispatch dispatch = dispatchLaneSlot(
      device, request, slots, slotIndex, request.totalSlots,
      const_cast<NDArray**>(request.liveOutputSlots), request.numLiveOutputSlots);
  return dispatch.hasProgram() && dispatch.kind == kernelspec::RowProgramKind::LAYOUT &&
         dispatch.layout.storageAction == kernelspec::LayoutStorageAction::BUFFER_BYTES;
}

bool MlirCpuGraphBackend::canResolveSlot(const GraphBackendRequest& request, NativeSlot* slots, int slotIndex) {
  return slotRejection(request, slots, slotIndex).empty();
}

bool MlirCpuGraphBackend::canResolveSegment(const GraphBackendRequest& request, NativeSlot* slots, int start, int end) {
  return segmentRejection(request, slots, start, end).empty();
}

std::string MlirCpuGraphBackend::slotRejection(const GraphBackendRequest& request, NativeSlot* slots, int slotIndex) {
  std::string rejection = laneSlotRejection(request, slots, slotIndex);
  if (!rejection.empty() && isCpuBufferBytesSlot(request, slots, slotIndex)) return "";
  return rejection;
}

std::string MlirCpuGraphBackend::segmentRejection(const GraphBackendRequest& request, NativeSlot* slots, int start,
                                                  int end) {
  std::string rejection = laneSegmentRejection(request, slots, start, end, request.totalSlots);
  if (!rejection.empty() && start == end && isCpuBufferBytesSlot(request, slots, start)) return "";
  return rejection;
}

BakedExtentDeclaration MlirCpuGraphBackend::bakedExtents(const GraphSegment& segment,
                                                         const std::vector<int>& crossInputBindings) const {
  if (segment.compiledGraphBackendArtifactOwner != this || !segment.compiledGraphBackendArtifact)
    return BakedExtentDeclaration::every();
  const auto bindings = std::static_pointer_cast<CompiledBindings>(segment.compiledGraphBackendArtifact);
  std::lock_guard<std::mutex> lock(bindings->mtx);
  if (!bindings->valid) return BakedExtentDeclaration::every();
  // A cross input's extent leaves the key only when no variant of the artifact bakes it. Output rows name no cross
  // input (kNoPlanBinding).
  bool any = false;
  BakedExtentDeclaration onto;
  for (const auto& variant : bindings->variants) {
    if (!variant->valid) continue;
    std::vector<int> rows;
    rows.reserve(variant->argMappings.size());
    for (const ArgMapping& mapping : variant->argMappings)
      rows.push_back(mapping.isOutput ? kNoPlanBinding : mapping.sourceIndex);
    const BakedExtentDeclaration mapped = bakedExtentsOnto(variant->binding.baked, rows, crossInputBindings);
    onto = any ? unionBakedExtents(onto, mapped) : mapped;
    any = true;
  }
  return any ? onto : BakedExtentDeclaration::every();
}

bool MlirCpuGraphBackend::compileSegment(GraphSegment& seg, NativeSlot* slots,
                                          NDArray** externalInputs, int numExternalInputs,
                                          NDArray** outputSlots, int totalOutputSlots,
                                          LongType shapeKey,
                                          int totalSlots,
                                          int* requestedOutputSlotIndices,
                                          int numRequestedOutputs) {
  return compileSegment(GraphBackendRequest{GraphExecutionMode::GEM_AUTO}, seg, slots, externalInputs,
                        numExternalInputs, outputSlots, totalOutputSlots, shapeKey, totalSlots,
                        requestedOutputSlotIndices, numRequestedOutputs);
}

bool MlirCpuGraphBackend::compileSegment(const GraphBackendRequest& request, GraphSegment& seg,
                                          NativeSlot* slots, NDArray** externalInputs,
                                          int numExternalInputs, NDArray** outputSlots,
                                          int totalOutputSlots, LongType shapeKey, int totalSlots,
                                          int* requestedOutputSlotIndices, int numRequestedOutputs) {
  int startSlot = seg.def.startSlot;
  int endSlot = seg.def.endSlot;
  // A declined compile publishes its reason as the segment's audit, so a caller
  // that fails closed (a pinned backend override) names why the lane declined.
  auto decline = [&](const std::string& reason) {
    CompilationAuditEntry entry;
    entry.slotIndex = startSlot;
    for (int i = startSlot; i <= endSlot; i++) {
      if (i != startSlot) entry.opName += ",";
      entry.opName += slots[i].ident.opName;
    }
    entry.reason = reason;
    lastCompilationAudit_.set({std::move(entry)});
    return false;
  };
  // A build that throws must not leave the previous segment's audit to be
  // reported as this one's.
  lastCompilationAudit_.clear();

  // The registered profile of the device the plan placed the range on: the
  // same one central admission (laneSegmentRejection) answered from, and the
  // one the module below is built for.
  kernelspec::DeviceProfile device;
  const std::string noDevice = slotDeviceProfile(request, slots, startSlot, device);
  if (!noDevice.empty()) return decline("no CPU-MLIR device profile: " + noDevice);

  // Admission validates the live aliasing and addressed spans before a
  // binding is looked up or compiled. The requested-output IDs cross into the
  // analysis, so admission, the argument mapping and the emitted module share
  // one visible-output boundary (CpuKernelExprMetadata.h).
  auto prepared = CpuIRBuilder::prepareSegment(device, slots, startSlot, endSlot, totalSlots,
      externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
      requestedOutputSlotIndices, numRequestedOutputs);
  const bool isRawBufferCopy = startSlot == endSlot && prepared.members.size() == 1 &&
                               prepared.members.front().hasProgram() &&
                               prepared.members.front().kind == kernelspec::RowProgramKind::LAYOUT &&
                               prepared.members.front().layout.storageAction ==
                                   kernelspec::LayoutStorageAction::BUFFER_BYTES &&
                               !prepared.mappings.empty();
  if (!prepared.rejection.empty() && !isRawBufferCopy) {
    DSP_DIAG(COMPILE, "MlirCpuGraphBackend: cannot compile segment [%d-%d]: %s",
              startSlot, endSlot, prepared.rejection.c_str());
    return decline(prepared.rejection);
  }

  auto failAdmitted = [&](const std::string& reason) -> bool {
    const std::string message = "MLIR CPU compilation failed after admission for segment [" +
        std::to_string(startSlot) + "-" + std::to_string(endSlot) + "]: " + reason;
    decline(message);
    safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), message.c_str());
    throw std::runtime_error(message);
  };

  // The same visible boundary the analysis and admission answered from: the
  // requested flat output-slot IDs PRODUCED IN THE RANGE union the consumers'
  // outputs. A variant selected only by storage binding must never reinterpret
  // a narrower published-output kernel as producing an extra output.
  auto argMappings = prepared.mappings;
  FusedKernelBinding binding;
  std::string bindingReason;
  if (!captureFusedKernelBinding(argMappings, externalInputs, numExternalInputs, outputSlots,
                                 totalOutputSlots, &binding, &bindingReason)) {
    DSP_DIAG(COMPILE, "MlirCpuGraphBackend: segment [%d-%d] %s", startSlot, endSlot,
             bindingReason.c_str());
    return failAdmitted(bindingReason);
  }
  // The segment's own artifact for this shape key; variants of another key or
  // a retired artifact are replaced, never consulted.
  std::shared_ptr<CompiledBindings> bindings;
  if (seg.compiledGraphBackendArtifactOwner == this &&
      seg.compiledGraphBackendArtifactShapeKey == shapeKey &&
      seg.compiledGraphBackendArtifact) {
    bindings = std::static_pointer_cast<CompiledBindings>(seg.compiledGraphBackendArtifact);
    std::vector<CompilationAuditEntry> hitAudit;
    // The variant served: the witness reports its binding, under the record it was compiled with.
    std::shared_ptr<CompiledSegment> hitVariant;
    bool hit = false;
    {
      std::lock_guard<std::mutex> lock(bindings->mtx);
      if (!bindings->valid) {
        bindings.reset();
      } else {
        for (const auto& variant : bindings->variants) {
          if (variant->valid && sameFusedKernelArguments(variant->argMappings, argMappings) &&
              sameFusedKernelBinding(variant->binding, binding) && variant->matchesLiveBinding(slots, externalInputs,
                  numExternalInputs, outputSlots, totalOutputSlots)) {
            if (!variant->cacheEvidencePublished.exchange(true)) {
              for (const auto& member : variant->dispatch.members)
                kernelspec::recordCentralLaneEvidence(kernelspec::kEngineCpuMlir, member,
                    kernelspec::CentralLaneEvidenceStage::CACHE_REUSED, variant->artifactIdentity);
            }
            hitAudit = variant->compilationAudit;
            hitVariant = variant;
            hit = true;
            break;
          }
        }
      }
    }
    if (hit) {
      if (kernelspec::artifactCacheWitnessEnabled())
        kernelspec::witnessCpuMlirLookup(&seg, shapeKey, argMappings, hitVariant->binding,
                                         kernelspec::artifactLookupProgram(startSlot, endSlot, &prepared.members), true,
                                         nullptr);
      lastCompilationAudit_.set(std::move(hitAudit));
      return true;
    }
  } else if (seg.compiledGraphBackendArtifactOwner == this &&
             seg.compiledGraphBackendArtifactShapeKey != shapeKey &&
             seg.compiledGraphBackendArtifact) {
    // Release stale shape-keyed MLIR JIT variants before compiling a new shapeKey so
    // dynamic-shape workloads (e.g. TTS) do not double-spike RSS on low-RAM ARM hosts.
    seg.clearCompiledGraphBackendArtifact();
  }

  // ADR-0194 R4 (M2): the record of the program this call compiles, on the binding it is stored under (only the
  // compiled side's record projects, sameFusedKernelBinding), and so on the identity the MISS witness reports.
  binding.baked = mapShapeTableBakedExtents(prepared, argMappings, externalInputs, numExternalInputs, outputSlots,
                                            totalOutputSlots);

  // ADR-0194 phase-4 witness (ArtifactCacheWitness.h, cpu_mlir): this segment's CompiledBindings missed -- none for the
  // shape key, or none of its variants binds these arguments.
  if (kernelspec::artifactCacheWitnessEnabled())
    kernelspec::witnessCpuMlirLookup(&seg, shapeKey, argMappings, binding,
                                     kernelspec::artifactLookupProgram(startSlot, endSlot, &prepared.members), false,
                                     bindings ? "no_variant_for_binding" : nullptr);

  if (isRawBufferCopy) {
    auto compiled = std::make_shared<CompiledSegment>();
    compiled->shapeKey = shapeKey;
    compiled->valid = true;
    compiled->rawBufferCopy = true;
    compiled->rawBufferReinterpret =
        prepared.members.front().row != nullptr && prepared.members.front().row->layoutReinterpret;
    compiled->argMappings = std::move(argMappings);
    compiled->binding = std::move(binding);
    compiled->totalSlots = totalSlots;
    compiled->dispatch = std::move(prepared);
    compiled->compilationDescriptors.reserve(compiled->dispatch.members.size());
    for (const auto& member : compiled->dispatch.members)
      compiled->compilationDescriptors.push_back(kernelspec::compilationSlotDescriptor(member));

    static std::atomic<uint64_t> nextRawArtifact{0};
    compiled->artifactIdentity = "mlir-cpu-jit:raw-buffer:" + std::to_string(++nextRawArtifact);

    CompilationAuditEntry entry;
    entry.slotIndex = startSlot;
    entry.opName = slots[startSlot].ident.opName;
    entry.wasCompiled = true;
    compiled->compilationAudit.push_back(entry);

    std::vector<CompilationAuditEntry> audit = compiled->compilationAudit;
    if (!bindings) {
      bindings = std::make_shared<CompiledBindings>();
      bindings->shapeKey = shapeKey;
      bindings->totalSlots = totalSlots;
      if (numRequestedOutputs > 0)
        bindings->requestedOutputs.assign(requestedOutputSlotIndices,
                                          requestedOutputSlotIndices + numRequestedOutputs);
      compiledArtifacts_.publish(bindings);
    }
    {
      std::lock_guard<std::mutex> lock(bindings->mtx);
      bindings->variants.push_back(compiled);
    }
    lastCompilationAudit_.set(audit);
    seg.compilationAudit = std::move(audit);
    seg.setCompiledGraphBackendArtifact(this, shapeKey, bindings);
    seg.def.shapeKeyState.markCompiled(shapeKey);
    for (const auto& member : compiled->dispatch.members)
      kernelspec::recordCentralLaneEvidence(kernelspec::kEngineCpuMlir, member,
          kernelspec::CentralLaneEvidenceStage::COMPILED, compiled->artifactIdentity);
    return true;
  }

  // Build MLIR module
  auto& engine = sd::mlir_runtime::MLIREngine::getInstance();
  if (!engine.isInitialized() && !engine.initialize()) {
    DSP_DIAG(BACKEND, "MlirCpuGraphBackend: failed to initialize MLIREngine");
    return failAdmitted("MLIREngine failed to initialize");
  }

  // true: this module is compiled and run through MLIREngine's own in-process JIT
  // (createStrictFusionEngine), which registers sd_mlir_parallel_for et al. via
  // registerSymbols() -- see MlirParallelRuntime.h. Never flip this to false here; that is only
  // correct for a target compiled ahead-of-time by a runtime this binary cannot register symbols
  // into (the Hexagon AOT lane -- see HexagonIRBuilder.cpp).
  std::string buildFailure;
  auto module = irBuilder_.buildModule(engine.getContext(), prepared, externalInputs, numExternalInputs,
      outputSlots, totalOutputSlots, /*parallelRuntimeAvailable=*/true, buildFailure);
  if (!module) {
    DSP_DIAG(COMPILE, "MlirCpuGraphBackend: failed to build MLIR module for segment [%d-%d]: %s",
              startSlot, endSlot, buildFailure.c_str());
    return failAdmitted("module build: " + buildFailure);
  }

  // Compile through MLIREngine's CPU pipeline
  auto kernel = engine.compileModule(std::move(module), "fused_kernel", compileOptions());
  if (!kernel || !kernel->isValid()) {
    DSP_DIAG(JIT, "MlirCpuGraphBackend: failed to JIT-compile segment [%d-%d]",
              startSlot, endSlot);
    return failAdmitted("the MLIR CPU pipeline failed to JIT-compile the module");
  }

  // Build argument mapping (must match the order CpuIRBuilder used)
  auto compiled = std::make_shared<CompiledSegment>();
  compiled->kernel = kernel;
  compiled->shapeKey = shapeKey;
  compiled->valid = true;
  compiled->argMappings = std::move(argMappings);
  compiled->binding = std::move(binding);
  compiled->totalSlots = totalSlots;
  compiled->dispatch = std::move(prepared);
  for (const auto& member : compiled->dispatch.members)
    compiled->compilationDescriptors.push_back(kernelspec::compilationSlotDescriptor(member));
  // ADR-0144/G1: record this segment's own persistent scratch ABI, via the
  // identical pure functions (dispatchCompactionProgram, compactionStagesOf,
  // compactionTotalScratch) CpuIRBuilder::buildModule just used above to
  // decide the extra fused_kernel memref arguments -- never a second,
  // independently-derived layout. Mirrors the JIT lanes' own
  // jitRecordCompactionTotalScratch exactly.
  if (compiled->dispatch.members.size() == 1 &&
      compiled->dispatch.members.front().compaction.kind != kernelspec::KernelSpec::CompactionKind::NONE) {
    const kernelspec::CompactionProgram program =
        kernelspec::dispatchCompactionProgram(compiled->dispatch.members.front());
    if (program.supported()) {
      const kernelspec::KernelStages compactionStages = kernelspec::compactionStagesOf(program);
      if (compactionStages.ok()) {
        compiled->scratchDescriptors = compactionStages.scratch;
        // kernelspec::compactionTotalScratch reads straight off the
        // dispatch's own contract (members.front().compaction), exactly as
        // jitRecordCompactionTotalScratch does -- not program.c, a second
        // (re-widened) copy of it.
        const kernelspec::CompactionTotalScratch total =
            kernelspec::compactionTotalScratch(compiled->dispatch.members.front().compaction);
        if (total.valid && total.buffer >= 0 &&
            static_cast<size_t>(total.buffer) < compiled->scratchDescriptors.size()) {
          compiled->compactionTotalScratchBuffer = total.buffer;
          compiled->compactionTotalScratchElement = total.element;
        }
      }
    }
  }
  // Process-local identity of this actual successful JIT artifact, never a
  // typed-admission or row-only identifier. Constructed once, not per token.
  static std::atomic<uint64_t> nextArtifact{0};
  compiled->artifactIdentity = "mlir-cpu-jit:" + std::to_string(++nextArtifact);

  // Build compilation audit: every slot of the range is in the one compiled module.
  for (int i = startSlot; i <= endSlot; i++) {
    CompilationAuditEntry entry;
    entry.slotIndex = i;
    entry.opName = slots[i].ident.opName;
    entry.wasCompiled = true;
    compiled->compilationAudit.push_back(entry);
  }

  DSP_DIAG(COMPILE, "MlirCpuGraphBackend: compiled segment [%d-%d] with %d buffer args (%d ops fused)",
            startSlot, endSlot, static_cast<int>(compiled->argMappings.size()),
            endSlot - startSlot + 1);

  std::vector<CompilationAuditEntry> audit = compiled->compilationAudit;
  if (!bindings) {
    bindings = std::make_shared<CompiledBindings>();
    bindings->shapeKey = shapeKey;
    bindings->totalSlots = totalSlots;
    if (numRequestedOutputs > 0)
      bindings->requestedOutputs.assign(requestedOutputSlotIndices,
                                        requestedOutputSlotIndices + numRequestedOutputs);
    compiledArtifacts_.publish(bindings);
  }
  {
    std::lock_guard<std::mutex> lock(bindings->mtx);
    bindings->variants.push_back(compiled);
  }
  lastCompilationAudit_.set(audit);
  seg.compilationAudit = std::move(audit);
  seg.setCompiledGraphBackendArtifact(this, shapeKey, bindings);
  seg.def.shapeKeyState.markCompiled(shapeKey);
  for (const auto& member : compiled->dispatch.members)
    kernelspec::recordCentralLaneEvidence(kernelspec::kEngineCpuMlir, member,
        kernelspec::CentralLaneEvidenceStage::COMPILED, compiled->artifactIdentity);
  return true;
}

Status MlirCpuGraphBackend::executeSegment(GraphSegment& seg, NativeSlot* slots,
                                            NDArray** externalInputs, int numExternalInputs,
                                            NDArray** outputSlots, int totalOutputSlots,
                                            void* stream) {
  // ADR-0144/G1: this overload carries no DynamicOutputResizer, so it can
  // never grow a data-dependent output before launch or shrink it to the
  // true count after -- running the compiled kernel here would either write
  // past an output sized for the wrong (stale) extent or leave it at its
  // upper-bound size forever. Fail closed instead of silently doing either;
  // mirrors NvrtcGraphBackend/TritonGraphBackend's own resizer-overload
  // guard, moved here too since this plain overload is reachable directly
  // (not only through executeSegmentWithSpecificBackend's resizer-aware
  // routing).
  if (seg.def.rangeHasDataDependentExtent) {
    const std::string message = "rangeHasDataDependentExtent segment reached the non-resizer executeSegment "
        "overload with no DynamicOutputResizer (ADR-0144/G1) [" + std::string(name()) + " segment " +
        std::to_string(seg.def.startSlot) + "-" + std::to_string(seg.def.endSlot) +
        ", status=KERNEL_FAILURE (50)]";
    safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), message.c_str());
    return Status::KERNEL_FAILURE;
  }
  return executeCompiledSegment(seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                                stream, /*outReadback=*/nullptr);
}

Status MlirCpuGraphBackend::executeCompiledSegment(GraphSegment& seg, NativeSlot* slots,
                                                    NDArray** externalInputs, int numExternalInputs,
                                                    NDArray** outputSlots, int totalOutputSlots,
                                                    void* stream, CompactionCountReadback* outReadback) {
  int startSlot = seg.def.startSlot;
  int endSlot = seg.def.endSlot;
  auto fail = [&](const std::string& reason, Status status = Status::KERNEL_FAILURE) {
    const std::string message =
        reason + " [" + name() + " segment " + std::to_string(startSlot) + "-" +
        std::to_string(endSlot) + ", status=" + statusName(status) + " (" +
        std::to_string(static_cast<int>(status)) + ")]";
    safeSetErrorContext(static_cast<int>(status), message.c_str());
    return status;
  };
  // Every refusal below names its cause on the error reference through fail(): a bare status would leave the
  // reference holding whatever an earlier, unrelated failure wrote there, and the caller would report that text.
  if (seg.compiledGraphBackendArtifactOwner != this || !seg.compiledGraphBackendArtifact) {
    DSP_DIAG(EXECUTE, "MlirCpuGraphBackend: seg[%d-%d] has no owned compiled artifact",
             startSlot, endSlot);
    return fail("the segment holds no compiled artifact this backend owns", Status::BAD_GRAPH);
  }
  // Retain the artifact while executing: invalidation or recompilation on
  // another thread must not destroy this invocation's kernel or its arguments.
  auto bindings = std::static_pointer_cast<CompiledBindings>(seg.compiledGraphBackendArtifact);
  if (bindings->shapeKey != seg.def.shapeKeyState.compiledShapeKey ||
      seg.compiledGraphBackendArtifactShapeKey != bindings->shapeKey) {
    DSP_DIAG(EXECUTE, "MlirCpuGraphBackend: seg[%d-%d] has stale compiled artifact",
             startSlot, endSlot);
    return fail("the compiled artifact's shape key " + std::to_string(bindings->shapeKey) +
                    " differs from the segment's compiled-shape record " +
                    std::to_string(seg.def.shapeKeyState.compiledShapeKey) + " (stale artifact)",
                Status::BAD_GRAPH);
  }

  std::shared_ptr<CompiledSegment> compiled;
  auto lookup = [&]() {
    std::lock_guard<std::mutex> lock(bindings->mtx);
    if (!bindings->valid) return false;
    for (const auto& variant : bindings->variants) {
      if (variant->valid && variant->matchesLiveBinding(slots, externalInputs, numExternalInputs,
                                                       outputSlots, totalOutputSlots)) {
        compiled = variant;
        break;
      }
    }
    return true;
  };
  if (!lookup()) {
    DSP_DIAG(EXECUTE, "MlirCpuGraphBackend: seg[%d-%d] compiled artifact was invalidated",
             startSlot, endSlot);
    return fail("the compiled artifact was invalidated", Status::BAD_GRAPH);
  }
  // The binding holds every live input of analyzeSegment (layouts and storage
  // relations; the slots are the plan's), so a matching variant was admitted
  // for exactly these arrays. A changed aliasing misses and recompiles, which
  // re-runs admission.
  if (!compiled) {
    // Same extents with new strides/order or aliasing need a different program.
    // Compile that variant once into the same artifact; an existing matching
    // variant is reused above.
    if (!compileSegment(seg, slots, externalInputs, numExternalInputs, outputSlots,
                        totalOutputSlots, bindings->shapeKey, bindings->totalSlots,
                        bindings->requestedOutputs.data(), static_cast<int>(bindings->requestedOutputs.size())) ||
        !lookup() || !compiled) {
      return fail("failed to compile the live MLIR CPU argument binding");
    }
  }

  if (compiled->rawBufferCopy) {
    const NativeSlot& slot = slots[startSlot];
    if (slot.wiring.numInputs < 1 || slot.wiring.inputSourceIndices == nullptr ||
        slot.wiring.numOutputs < 1 || slot.wiring.outputSlotIndices == nullptr) {
      return fail("raw-buffer layout slot is missing source or destination wiring");
    }
    const int srcIdx = slot.wiring.inputSourceIndices[0];
    const int dstIdx = slot.wiring.outputSlotIndices[0];
    NDArray* src = nullptr;
    if (srcIdx >= 0 && outputSlots != nullptr && srcIdx < totalOutputSlots) src = outputSlots[srcIdx];
    else if (srcIdx < 0 && externalInputs != nullptr && -(srcIdx + 1) < numExternalInputs)
      src = externalInputs[-(srcIdx + 1)];
    NDArray* dst = (dstIdx >= 0 && outputSlots != nullptr && dstIdx < totalOutputSlots) ? outputSlots[dstIdx] : nullptr;
    if (src == nullptr || dst == nullptr) {
      return fail("raw-buffer layout slot has null source or destination array");
    }
    if (!compiled->rawBufferReinterpret) {
      // linear_copy raw-byte transport: matches native DataBuffer::memcpy(dst, src, 0, 0).
      if (src->dataBuffer() != dst->dataBuffer()) {
        const LongType bytes = std::min(src->dataBuffer()->getLenInBytes(), dst->dataBuffer()->getLenInBytes());
        if (bytes > 0) {
          src->syncToHost();
          dst->syncToHost();
          std::memcpy(dst->dataBuffer()->primary(), src->dataBuffer()->primary(), static_cast<size_t>(bytes));
          dst->tickWriteHost();
        }
      }
    } else {
      // bitcast unequal-width reinterpretation: matches bitcast.cpp logical element order
      // across arbitrary views (offset, negative/permuted strides, F-order).
      if (src->isEmpty()) {
        if (!dst->isEmpty()) return fail("bitcast input is empty while output is non-empty");
      } else {
        const LongType inLen = src->lengthOf();
        const LongType outLen = dst->lengthOf();
        const size_t inWidth = DataTypeUtils::sizeOfElement(src->dataType());
        const size_t outWidth = DataTypeUtils::sizeOfElement(dst->dataType());
        if (inWidth == 0 || outWidth == 0 ||
            static_cast<size_t>(inLen) * inWidth != static_cast<size_t>(outLen) * outWidth) {
          return fail("bitcast raw-buffer byte count mismatch between input and output");
        }
        src->syncToHost();
        dst->syncToHost();
        const auto* srcBase = static_cast<const uint8_t*>(src->dataBuffer()->primary());
        auto* dstBase = static_cast<uint8_t*>(dst->dataBuffer()->primary());
        if (srcBase == nullptr || dstBase == nullptr) {
          return fail("bitcast raw-buffer host pointer is null");
        }
        auto logicalElementOffset = [](NDArray* arr, LongType linearIdx) -> LongType {
          const int rank = arr->rankOf();
          LongType off = arr->offset();
          if (rank <= 0) return off;
          const LongType* shape = arr->shapeOf();
          const LongType* strides = arr->stridesOf();
          LongType rem = linearIdx;
          for (int d = rank - 1; d >= 0; --d) {
            const LongType dim = shape[d];
            const LongType coord = dim > 1 ? (rem % dim) : 0;
            if (dim > 1) rem /= dim;
            off += coord * strides[d];
          }
          return off;
        };
        std::vector<uint8_t> packed(static_cast<size_t>(inLen) * inWidth);
        for (LongType i = 0; i < inLen; ++i) {
          const LongType elemOff = logicalElementOffset(src, i);
          std::memcpy(packed.data() + static_cast<size_t>(i) * inWidth,
                      srcBase + static_cast<size_t>(elemOff) * inWidth, inWidth);
        }
        for (LongType j = 0; j < outLen; ++j) {
          const LongType elemOff = logicalElementOffset(dst, j);
          std::memcpy(dstBase + static_cast<size_t>(elemOff) * outWidth,
                      packed.data() + static_cast<size_t>(j) * outWidth, outWidth);
        }
        dst->tickWriteHost();
      }
    }
    if (!compiled->executionEvidencePublished.load(std::memory_order_relaxed) &&
        !compiled->executionEvidencePublished.exchange(true)) {
      for (const auto& member : compiled->dispatch.members)
        kernelspec::recordCentralLaneEvidence(kernelspec::kEngineCpuMlir, member,
            kernelspec::CentralLaneEvidenceStage::EXECUTED, compiled->artifactIdentity);
    } else if (!compiled->cacheEvidencePublished.load(std::memory_order_relaxed) &&
               !compiled->cacheEvidencePublished.exchange(true)) {
      for (const auto& member : compiled->dispatch.members)
        kernelspec::recordCentralLaneEvidence(kernelspec::kEngineCpuMlir, member,
            kernelspec::CentralLaneEvidenceStage::CACHE_REUSED, compiled->artifactIdentity);
    }
    return Status::OK;
  }

  if (!compiled->kernel || !compiled->kernel->isValid()) {
    DSP_DIAG(EXECUTE, "MlirCpuGraphBackend::executeSegment [%d-%d]: kernel invalid", startSlot, endSlot);
    return fail("compiled MLIR JIT kernel handle is null or invalid");
  }

  // Runtime bytes and typed views belong to this invocation, never the JIT
  // module cache. Two plans can use one compiled kernel with different seeds
  // without overwriting each other's state. Views borrow the central bytes;
  // there is no second buffer allocation or per-call host-to-host state copy.
  struct RuntimeInvocation {
    std::vector<std::vector<uint8_t>> bytes;
    std::vector<NDArray*> arrays;
    ~RuntimeInvocation() { for (auto* array : arrays) delete array; }
  } runtime;
  runtime.bytes.reserve(compiled->dispatch.runtimeOperands.size() + compiled->scratchDescriptors.size());
  runtime.arrays.reserve(compiled->dispatch.runtimeOperands.size() + compiled->scratchDescriptors.size());
  std::unique_lock<std::mutex> planInvocation(bindings->invocationMtx, std::defer_lock);
  DSP_DIAG(EXECUTE, "MlirCpuGraphBackend::executeSegment [%d-%d]: executing with %d args",
           startSlot, endSlot, (int)compiled->argMappings.size());

  // The selected variant bakes each array's logical strides into its kernel; binding passes each
  // addressed span, including offset/F-order/negative-stride views.
  std::vector<NDArray*> inputArrays;
  std::vector<NDArray*> outputArrays;
  std::string bindReason;
  if (!bindFusedKernelArguments(compiled->argMappings, externalInputs, numExternalInputs,
                                outputSlots, totalOutputSlots, &inputArrays, &outputArrays,
                                &bindReason)) {
    return fail("JIT kernel " + bindReason);
  }

  // Read LIVE invocation IArgs every call, independently of pointer-table or
  // shape-cache generations. The central ABI alone supplies content/ordinals.
  // A segment can contain several draws from one real generator. Stage them
  // in dispatch order through the shared kernelspec::RuntimeStateStaging
  // policy (RuntimeStateStaging.h): bind() stages/advances a per-execution
  // copy without ever touching the live generator, and commit() publishes
  // every staged copy only after this call's synchronous execution succeeds.
  kernelspec::RuntimeStateStaging staging;
  const auto& members = compiled->dispatch.members;
  // Fast path: skip per-call memberBytes / memberIArgs heap allocations when no
  // member carries runtime state and there are no runtime operands.
  bool hasRuntimeState = !compiled->dispatch.runtimeOperands.empty();
  if (!hasRuntimeState) {
    for (const auto& member : members) {
      if (!member.runtimeState.empty()) {
        hasRuntimeState = true;
        break;
      }
    }
  }
  if (hasRuntimeState) {
    // Each member is staged once, in dispatch order, so consecutive draws see sequential state; its live iArgs are
    // kept for a range SHAPE_TABLE (ADR-0194 R1), whose words hold every member's. The kernel's runtime memrefs then
    // take the bytes in ABI order (CpuSegmentDispatch::runtimeOperands, the order buildModule declared them).
    std::vector<std::vector<std::vector<uint8_t>>> memberBytes(members.size());
    std::vector<std::vector<LongType>> memberIArgs(members.size());
    for (size_t m = 0; m < members.size(); ++m) {
      const auto& member = members[m];
      if (member.runtimeState.empty()) continue;
      const auto& slot = slots[compiled->dispatch.startSlot + static_cast<int>(m)];
      const auto live = slot.args.runtimeIArgs();
      const bool needsGenerator = kernelspec::runtimeStateMemberNeedsGenerator(member);
      if (needsGenerator) {
        if (slot.runtimeRandomGenerator == nullptr) return fail("central GENERATOR input has no live plan generator");
        if (!planInvocation.owns_lock()) planInvocation.lock();
      }
      memberBytes[m] = staging.bind(member, slot.runtimeRandomGenerator, live, slot.args.runtimeTArgs());
      memberIArgs[m] = live;
      // ADR-0194 R4 (M2): a variant whose record leaves extents unbaked serves arrays of other extents than the call it
      // was described for, so its SHAPE_TABLE holds the live arrays' records, never the described slot's.
      if (!compiled->binding.baked.everyExtent) {
        std::vector<int64_t> words;
        const std::string rejection =
            liveMapShapeTable(member, live, externalInputs, numExternalInputs, outputSlots, totalOutputSlots, words);
        if (!rejection.empty()) return fail("the live arrays do not form the SHAPE_TABLE the selected variant reads: " +
                                            rejection);
        const size_t state = static_cast<size_t>(mapShapeTableState(member));
        memberBytes[m].at(state) = kernelspec::runtimeShapeTableBytes(
            words, member.runtimeState.at(state).type == DataType::INT32 ? kernelspec::IndexWidthClass::NARROW
                                                                         : kernelspec::IndexWidthClass::WIDE);
      }
    }
    for (const auto& runtimeOperand : compiled->dispatch.runtimeOperands) {
      const kernelspec::SlotOperand* operand = nullptr;
      if (runtimeOperand.rangeShapeTable) {
        const kernelspec::DispatchKernel& kernel = compiled->dispatch.rangeKernel;
        if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size())
          return fail("a range SHAPE_TABLE input has no range kernel table");
        runtime.bytes.push_back(kernelspec::rangeShapeTableBytes(members, kernel, memberIArgs));
        operand = &kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)];
      } else {
        if (runtimeOperand.member >= members.size() ||
            runtimeOperand.state >= memberBytes[runtimeOperand.member].size())
          return fail("central runtime input names a member operand the staging did not bind");
        runtime.bytes.push_back(std::move(memberBytes[runtimeOperand.member][runtimeOperand.state]));
        operand = &members[runtimeOperand.member].runtimeState.at(runtimeOperand.state);
      }
      if (operand->type != runtimeOperand.type)
        return fail("central runtime input's type differs from the memref the module declared");
      if (runtime.bytes.back().size() != operand->elements() * DataTypeUtils::sizeOfElement(operand->type))
        return fail("central runtime input byte size differs from its typed CPU buffer");
      auto shape = operand->shape;
      auto* input = new NDArray(runtime.bytes.back().data(), 'c', shape, operand->type);
      runtime.arrays.push_back(input);
      inputArrays.push_back(input);
    }
  }
  // ADR-0144/G1: this invocation's own host scratch for a compaction
  // dispatch's persistent scratch ABI -- allocated fresh per call, exactly
  // like the runtime-state bytes just above (never shared across concurrent
  // invocations of this cached kernel). Zero-initialized defensively; every
  // compaction program's FLAGS stage is the first to run and writes every
  // position it later reads (CompactionTemplates.h), so correctness never
  // depends on this.
  std::vector<const uint8_t*> scratchHostPointers;
  std::vector<NDArray*> scratchArrays;
  scratchHostPointers.reserve(compiled->scratchDescriptors.size());
  scratchArrays.reserve(compiled->scratchDescriptors.size());
  for (const kernelspec::KernelScratch& descriptor : compiled->scratchDescriptors) {
    const LongType elements = std::max<LongType>(descriptor.elements, 1);
    const size_t bytes = static_cast<size_t>(elements) * static_cast<size_t>(DataTypeUtils::sizeOfElement(descriptor.type));
    runtime.bytes.push_back(std::vector<uint8_t>(bytes, 0));
    const uint8_t* base = runtime.bytes.back().data();
    scratchHostPointers.push_back(base);
    std::vector<LongType> shape{elements};
    auto* scratchArray = new NDArray(const_cast<uint8_t*>(base), 'c', shape, descriptor.type);
    runtime.arrays.push_back(scratchArray);
    scratchArrays.push_back(scratchArray);
  }

  const bool ok = compiled->kernel->execute(inputArrays, outputArrays, scratchArrays);
  if (!ok) {
    DSP_DIAG(EXECUTE, "MlirCpuGraphBackend: JIT execution failed for segment [%d-%d]",
              startSlot, endSlot);
    return fail("compiled MLIR JIT kernel execution returned false");
  }

  // ADR-0144/G1: the compaction-total count, read directly out of this
  // invocation's own host scratch bytes -- the kernel already ran,
  // synchronously, on this very thread, so this is a plain memcpy: no wait,
  // no event, no stream query. `runtime` (and scratchHostPointers, which
  // point into it) is still in scope here; it is not destroyed until this
  // function returns, which is why this readback must happen inside this
  // same function, not deferred to a reader constructed by the caller.
  if (outReadback != nullptr) {
    const int totalBuffer = compiled->compactionTotalScratchBuffer;
    if (totalBuffer < 0) {
      outReadback->reason = "segment has no recorded compaction-total scratch (ADR-0144/G1)";
    } else if (static_cast<size_t>(totalBuffer) >= scratchHostPointers.size()) {
      outReadback->reason = "recorded compaction-total scratch buffer index is out of range";
    } else {
      const kernelspec::KernelScratch& descriptor = compiled->scratchDescriptors[static_cast<size_t>(totalBuffer)];
      const size_t totalBytes = static_cast<size_t>(std::max<LongType>(descriptor.elements, 1)) *
                                static_cast<size_t>(DataTypeUtils::sizeOfElement(descriptor.type));
      const size_t byteOffset = static_cast<size_t>(compiled->compactionTotalScratchElement) * sizeof(LongType);
      if (byteOffset + sizeof(LongType) > totalBytes) {
        outReadback->reason = "recorded compaction-total byte offset exceeds this invocation's host scratch buffer";
      } else {
        LongType count = 0;
        std::memcpy(&count, scratchHostPointers[static_cast<size_t>(totalBuffer)] + byteOffset, sizeof(LongType));
        outReadback->valid = true;
        outReadback->count = count;
      }
    }
  }

  staging.commit();
  if (!compiled->executionEvidencePublished.load(std::memory_order_relaxed) &&
      !compiled->executionEvidencePublished.exchange(true)) {
    for (const auto& member : compiled->dispatch.members)
      kernelspec::recordCentralLaneEvidence(kernelspec::kEngineCpuMlir, member,
          kernelspec::CentralLaneEvidenceStage::EXECUTED, compiled->artifactIdentity);
  } else if (!compiled->cacheEvidencePublished.load(std::memory_order_relaxed) &&
             !compiled->cacheEvidencePublished.exchange(true)) {
    for (const auto& member : compiled->dispatch.members)
      kernelspec::recordCentralLaneEvidence(kernelspec::kEngineCpuMlir, member,
          kernelspec::CentralLaneEvidenceStage::CACHE_REUSED, compiled->artifactIdentity);
  }
  return Status::OK;
}

namespace {
// G1 / ADR-0144: CPU-MLIR's own DynamicExtentCountReader (kernelspec::
// DynamicOutputExtents.h). Unlike the JIT lanes (NVRTC/PTX) and Vulkan,
// whose compiled kernel runs asynchronously relative to the host and so
// need a genuine, scoped host-blocking wait (cudaEventSynchronize or
// equivalent) to observe the device's write before reading it back,
// CPU-MLIR's compiled kernel already ran, synchronously, to completion on
// this very host thread before executeSegment's DynamicOutputResizer
// overload even constructs this reader -- executeCompiledSegment's own
// return IS the completion signal. There is no wait, no event, no stream
// query here, ever: the count was already read directly out of this
// invocation's own host scratch bytes by executeCompiledSegment itself,
// while those bytes were still alive (they do not survive past that call).
// This reader is therefore a plain, already-resolved value carrier, not an
// I/O object.
class CpuMlirCompactionCountReader : public kernelspec::DynamicExtentCountReader {
 public:
  CpuMlirCompactionCountReader(bool valid, LongType count, std::string reason)
      : valid_(valid), count_(count), reason_(std::move(reason)) {}

  bool available() const override { return valid_; }

  bool readBackCount(int slotIndex, const kernelspec::CoordinateCompactionContract& /*contract*/,
                     void* /*stream*/, LongType& outCount, std::string& reason) override {
    if (!valid_) {
      reason = reason_.empty()
          ? "no host-scratch compaction-total readback for data-dependent slot " + std::to_string(slotIndex)
          : reason_;
      return false;
    }
    outCount = count_;
    return true;
  }

 private:
  bool valid_;
  LongType count_;
  std::string reason_;
};
}  // namespace

// G1: DynamicOutputResizer-carrying overload. Mirrors NvrtcGraphBackend's/
// TritonGraphBackend's proven grow/launch/shrink structure exactly, built on
// the same lane-neutral kernelspec::growDataDependentOutputs/
// shrinkDataDependentOutputs this backend shares with every other compiled
// lane. There is no CUDA-graph-capture (or any platform-replay) concept on
// this backend at all -- CPU-MLIR only ever executes its compiled kernel
// directly, synchronously, every call -- so provenNonCaptured=true below is
// unconditionally correct here, unlike the GPU JIT lanes' own
// DebugHelper::streamIsBeingCaptured() check (which exists only because CUDA graph
// capture is a real, ambient, cross-call state on those backends). Central
// admission (RowDispatchTemplates.h's admitDispatch, gated on this lane's
// LaneTableTraits::dataDependentExtents, CpuKernelExprMetadata.h) already
// keeps every rangeHasDataDependentExtent segment off this backend's own
// capture-eligible ranges in the first place (NativeSlot::isCapturable()
// excludes hasDynamicOutputSize() slots from capture candidacy, untouched by
// this ADR), so reaching here during a capture would be a dispatch bug, not
// a recoverable condition.
Status MlirCpuGraphBackend::executeSegment(
    const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
    int totalOutputSlots, void* stream, DynamicOutputResizer* dynamicOutputResizer) {
  (void)request;
  if (!seg.def.rangeHasDataDependentExtent) {
    return executeSegment(seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots, stream);
  }
  auto fail = [&](const std::string& reason, Status status = Status::KERNEL_FAILURE) {
    const std::string message = reason + " [" + name() + " segment " + std::to_string(seg.def.startSlot) + "-" +
        std::to_string(seg.def.endSlot) + ", status=" + statusName(status) + " (" +
        std::to_string(static_cast<int>(status)) + ")]";
    safeSetErrorContext(static_cast<int>(status), message.c_str());
    return status;
  };
  if (dynamicOutputResizer == nullptr) {
    return fail("rangeHasDataDependentExtent segment admitted with no DynamicOutputResizer");
  }
  // CpuIRBuilder::hostDeviceProfile(): the one host profile this lane ever
  // registers (kernelspec::kEngineCpuMlir), always ordinal 0 -- there is no
  // "current device" concept to query here, unlike cudaGetDevice() on the
  // GPU JIT lanes.
  const int ordinal = 0;
  std::string growFailReason;
  if (kernelspec::growDataDependentOutputs(kernelspec::kEngineCpuMlir, ordinal, slots, seg.def.startSlot,
                                           seg.def.endSlot, externalInputs, numExternalInputs, outputSlots,
                                           totalOutputSlots, dynamicOutputResizer, growFailReason) != Status::OK) {
    return fail(growFailReason);
  }

  CompactionCountReadback readback;
  Status launchStatus = executeCompiledSegment(seg, slots, externalInputs, numExternalInputs, outputSlots,
                                               totalOutputSlots, stream, &readback);
  if (launchStatus != Status::OK) return launchStatus;

  CpuMlirCompactionCountReader countReader(readback.valid, readback.count, readback.reason);
  std::string shrinkFailReason;
  if (kernelspec::shrinkDataDependentOutputs(kernelspec::kEngineCpuMlir, ordinal, slots, seg.def.startSlot,
                                             seg.def.endSlot, externalInputs, numExternalInputs, outputSlots,
                                             totalOutputSlots, dynamicOutputResizer, countReader, stream,
                                             /*provenNonCaptured=*/true, shrinkFailReason) != Status::OK) {
    return fail(shrinkFailReason);
  }
  return Status::OK;
}

void MlirCpuGraphBackend::invalidateCache() { compiledArtifacts_.invalidateAll(); }

std::vector<CompilationAuditEntry> MlirCpuGraphBackend::getLastCompilationAudit() const {
  return lastCompilationAudit_.get();
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLIR
