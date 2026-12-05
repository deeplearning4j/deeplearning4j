/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <exceptions/ErrorContextProbeGuard.h>
#include <graph/DspDiagnostics.h>
#include <graph/GraphBackend.h>
#include <graph/GraphBackendCommon.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/NativeSlotRegion.h>
#include <graph/RoutingPolicySegmentHelpers.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/dispatch/LaneSegmentAdmission.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <array/ArrayByteOverlap.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <unordered_map>

namespace sd {
namespace graph {
namespace {

// Scoped per-thread admission memo active ONLY for the duration of one
// NativeDynamicShapePlan::buildSegments() call (immutable slots/shapes within
// that call). Eliminates O(N^2) repeated slot dispatch + vendor probe calls
// when buildSegments extends a range [start, i] slot by slot.
struct BuildSegmentsSlotMemoEntry {
  kernelspec::RowDispatch member;
  bool nativeRegion = false;
  std::string rejection;
};

struct BuildSegmentsPrefixFailEntry {
  int firstRejectSlot = -1;
  std::string rejection;
};

struct BuildSegmentsHeldType {
  DataType type = DataType::UNKNOWN;
  DataType liveType = DataType::UNKNOWN;
  size_t member = 0;
  bool output = false;
};

// Incremental O(1)-per-slot prefix state for DELEGATION and
// rangeCompiledOutsideDispatchKernel lanes (Triton CPU/GPU, OpenVINO, OneDNN,
// MLX, StableHLO, Hexagon) when buildSegments extends [start, i-1] -> [start, i].
// Avoids O(N^2) RowDispatch copies and redundant admitDispatch re-verification
// across all prefix members.
struct BuildSegmentsPrefixState {
  int lastValidatedEnd = -1;
  bool laneComputesMember = false;
  kernelspec::RowProgramKind firstMemberKind{};
  bool hasShapeTable = false;
  size_t firstShapeTableMember = 0;
  std::string firstShapeTableName;
  uint64_t workingSetBytes = 0;
  std::unordered_map<LongType, BuildSegmentsHeldType> heldTypes;
  std::string retypeRejection;
  int firstRejectEnd = -1;
  std::string rejection;
};

struct BuildSegmentsAdmissionMemo {
  const NativeSlot* slots = nullptr;
  int depth = 0;
  std::unordered_map<std::string, BuildSegmentsSlotMemoEntry> slotEntries;
  std::unordered_map<std::string, BuildSegmentsPrefixFailEntry> prefixFails;
  std::unordered_map<std::string, BuildSegmentsPrefixState> prefixStates;
};

thread_local BuildSegmentsAdmissionMemo gBuildSegmentsMemo;

std::string buildSegmentsSlotKey(const char* engine, const kernelspec::DeviceProfile& device,
                                 const GraphBackendRequest& request, int readableTotal, int slotIndex) {
  std::string key;
  key.reserve(64);
  if (engine != nullptr) key.append(engine);
  key.push_back('|');
  key.append(device.profileKey());
  key.push_back('|');
  key.append(std::to_string(static_cast<int>(request.executionMode)));
  key.push_back('|');
  key.push_back(request.runtimeCompilationAllowed ? '1' : '0');
  key.push_back('|');
  key.append(std::to_string(readableTotal));
  key.push_back('|');
  key.append(std::to_string(slotIndex));
  return key;
}

std::string buildSegmentsPrefixKey(const char* engine, const kernelspec::DeviceProfile& device,
                                   const GraphBackendRequest& request, int readableTotal, int startSlot) {
  std::string key;
  key.reserve(64);
  if (engine != nullptr) key.append(engine);
  key.push_back('|');
  key.append(device.profileKey());
  key.push_back('|');
  key.append(std::to_string(static_cast<int>(request.executionMode)));
  key.push_back('|');
  key.push_back(request.runtimeCompilationAllowed ? '1' : '0');
  key.push_back('|');
  key.append(std::to_string(readableTotal));
  key.push_back('|');
  key.append(std::to_string(startSlot));
  return key;
}

std::string rangeBounds(const GraphBackendRequest& request, NativeSlot* slots, int start, int end, int totalSlots) {
  if (slots == nullptr) return "the plan has no slots";
  if (start < 0 || end < start || end == std::numeric_limits<int>::max()) return "invalid slot range";
  if (totalSlots < 0 || request.totalSlots < 0) return "negative plan slot count";
  if ((totalSlots > 0 && end >= totalSlots) || (request.totalSlots > 0 && end >= request.totalSlots))
    return "slot range is outside the plan";
  if (totalSlots > 0 && request.totalSlots > 0 && totalSlots != request.totalSlots)
    return "range and request disagree on the plan slot count";
  return "";
}

std::string placementRejection(const char* engine, const kernelspec::DeviceProfile& device,
                               NativeSlot* slots, int start, int end) {
  if (engine == nullptr || *engine == '\0') return "the backend names no KernelLane engine";
  if (device.engine != engine || device.ordinal < 0) return "the lane has no enumerated device profile";
  for (int s = start; s <= end; ++s)
    if (slots[s].targetDeviceId >= 0 && slots[s].targetDeviceId != device.ordinal)
      return "slot " + std::to_string(s) + " is placed on another device";
  return "";
}

// The ids a range ending at `end` publishes. Unknown consumers (knownTotal 0)
// imply no eliminable output: every member output. Otherwise every requested
// output and every output a slot after the range reads; terminal range outputs
// are retained by planDispatchRange itself.
std::string rangePublishedOutputs(const GraphBackendRequest& request, NativeSlot* slots, int end, int knownTotal,
                                  const std::vector<kernelspec::RowDispatch>& members,
                                  std::vector<LongType>& outputs) {
  outputs.clear();
  if (knownTotal == 0) {
    for (const auto& member : members)
      for (const auto& output : member.slot.outputs) outputs.push_back(output.id);
    return "";
  }
  if (request.numRequestedOutputs < 0 ||
      (request.numRequestedOutputs > 0 && request.requestedOutputSlotIndices == nullptr))
    return "invalid requested-output table";
  for (int i = 0; i < request.numRequestedOutputs; ++i) outputs.push_back(request.requestedOutputSlotIndices[i]);
  for (int s = end + 1; s < knownTotal; ++s) {
    const SlotWiring& wiring = slots[s].wiring;
    if (wiring.numInputs > 0 && wiring.inputSourceIndices == nullptr) return "a later slot has no input wiring";
    for (int i = 0; i < wiring.numInputs; ++i)
      if (wiring.inputSourceIndices[i] >= 0) outputs.push_back(wiring.inputSourceIndices[i]);
  }
  return "";
}

// The range-level half of the lane's admission over members it already
// admitted one by one: the central range admission on the lane's registered
// tables, then placement, asked once and last -- the ADR-0142 floor, and a
// range holding only native regions (laneComputesMember false), which has
// nothing of the lane in it.
std::string laneRangeAdmissionRejection(const char* engine, const GraphBackendRequest& request, int start, int end,
                                        const std::vector<kernelspec::RowDispatch>& members,
                                        const std::vector<LongType>& outputs, bool laneComputesMember) {
  std::string why = kernelspec::admitRangeOnRegisteredLane(engine, members, outputs).text();
  if (!why.empty()) return why;
  kernelspec::RegisteredLaneTables tables;
  if (!kernelspec::findLaneTables(engine, tables)) return "the lane registered no tables";
  why = kernelspec::dispatchProfitabilityRejection(members, tables.traits(tables.accessor), request.capabilityOnly,
                                                   laneComputesMember);
  if (!why.empty())
    why = std::string(engine) + " range [" + std::to_string(start) + "-" + std::to_string(end) + "]: " + why;
  return why;
}

// kernelLaneSegmentRejection's body, recording the members it dispatched and
// the outputs it published into `admission` (rejection included).
void admitLaneRange(const char* engine, const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                    NativeSlot* slots, int start, int end, int totalSlots, LaneSegmentAdmission& admission) {
  auto& members = admission.members;
  auto& outputs = admission.published;
  std::string& why = admission.rejection;
  why = rangeBounds(request, slots, start, end, totalSlots);
  if (!why.empty()) return;
  why = placementRejection(engine, device, slots, start, end);
  if (!why.empty()) return;
  try {
    // The catch below turns a lane exception into this range's decline and the
    // caller goes on to the next candidate, so THROW_EXCEPTION's error context
    // must not outlive the trial (ErrorContextProbeGuard.h): the next unrelated
    // native call would otherwise report this lane's decline as its own error.
    const ErrorContextProbeGuard callerError;
    const int knownTotal = totalSlots > 0 ? totalSlots : request.totalSlots;
    const int readableTotal = knownTotal > 0 ? knownTotal : end + 1;
    const bool useMemo = gBuildSegmentsMemo.depth > 0 && gBuildSegmentsMemo.slots == slots &&
                         request.runtimeArtifactDirectory.empty() && request.artifactOutputDirectory.empty();
    std::string prefixKey;
    if (useMemo) {
      prefixKey = buildSegmentsPrefixKey(engine, device, request, readableTotal, start);
      const auto pIt = gBuildSegmentsMemo.prefixFails.find(prefixKey);
      if (pIt != gBuildSegmentsMemo.prefixFails.end() && pIt->second.firstRejectSlot <= end) {
        why = pIt->second.rejection;
        return;
      }
    }
    bool laneComputesMember = false;
    for (int s = start; s <= end; ++s) {
      if (useMemo) {
        const std::string slotKey = buildSegmentsSlotKey(engine, device, request, readableTotal, s);
        auto it = gBuildSegmentsMemo.slotEntries.find(slotKey);
        if (it == gBuildSegmentsMemo.slotEntries.end()) {
          BuildSegmentsSlotMemoEntry entry;
          entry.member = dispatchLaneSlot(device, request, slots, s, readableTotal);
          entry.rejection =
              admitSlotMemberOnRegisteredLane(engine, entry.member, slots[s], &entry.nativeRegion).text();
          it = gBuildSegmentsMemo.slotEntries.emplace(slotKey, std::move(entry)).first;
        }
        members.push_back(it->second.member);
        if (!it->second.rejection.empty()) {
          why = "slot " + std::to_string(s) + ": " + it->second.rejection;
          gBuildSegmentsMemo.prefixFails[prefixKey] = BuildSegmentsPrefixFailEntry{s, why};
          return;
        }
        laneComputesMember = laneComputesMember || !it->second.nativeRegion;
      } else {
        members.push_back(dispatchLaneSlot(device, request, slots, s, readableTotal));
        bool nativeRegion = false;
        why = admitSlotMemberOnRegisteredLane(engine, members.back(), slots[s], &nativeRegion).text();
        if (!why.empty()) {
          why = "slot " + std::to_string(s) + ": " + why;
          return;
        }
        laneComputesMember = laneComputesMember || !nativeRegion;
      }
    }
    why = rangePublishedOutputs(request, slots, end, knownTotal, members, outputs);
    if (!why.empty()) return;
    why = laneRangeAdmissionRejection(engine, request, start, end, members, outputs, laneComputesMember);
  } catch (const std::exception& e) {
    // An exception escaping slot description or admission is a defect, never this range's decline: rethrown in
    // production, the census's answer inside a KernelSpecCensusProbeScope (CensusProbeScope.h).
    if (!kernelspec::kernelSpecCensusAbsorbsDefect()) throw;
    why = std::string(engine) + " range admission failed: " + e.what();
  }
}

// The byte span an array addresses in its lane's address space: the element
// reach is kernelspec::stridedSpanOf (ADR-0141's StridedSpan), the same
// checked per-axis sum every lane's addressing reads. False when there is
// nothing to compare (null, empty, or storage the lane does not address). An
// unresolvable reach answers the widest span, so the overlap test always
// reports a hazard against it rather than reading "nothing to check".
struct StorageSpan {
  const void* space = nullptr;
  intptr_t lo = 0;
  intptr_t hi = 0;
  bool dense = false;
};

// The address space of the lanes whose programs read and write HOST memory (hostStorageOrigin: CPU-MLIR,
// Hexagon). It is the one space the byte-level classifier (array/ArrayByteOverlap.h) also compares in --
// the buffers' primary pointers -- so a verdict it gives there is about the lane's own addresses. A
// device-pointer lane must not answer this: Triton on CUDA/HIP answers a null space over a DEVICE base
// (TritonSegmentPlanner.cpp), Vulkan answers the DataBuffer itself, and for those the host addresses the
// classifier reads are not the addresses the program stores to. Its own address is a unique non-null value
// no lane can produce by accident.
const void* const kHostAddressSpace = &kHostAddressSpace;

bool storageSpanOf(NDArray* array, const StorageOriginOf& originOf, StorageSpan& span) {
  if (array == nullptr || !array->hasValidShapeInfo() || array->isEmpty()) return false;
  DataBuffer* buffer = array->getDataBuffer();
  if (buffer == nullptr) return false;
  StorageOrigin origin;
  if (!originOf || !originOf(buffer, origin)) return false;
  const size_t elementBytes = array->sizeOfT();
  if (elementBytes == 0) return false;
  span.space = origin.space;
  const int rank = array->rankOf();
  const LongType* shapeOf = array->shapeOf();
  const LongType* stridesOf = array->stridesOf();
  const std::vector<LongType> shapeVec(shapeOf, shapeOf + rank);
  const std::vector<LongType> stridesVec(stridesOf, stridesOf + rank);
  const kernelspec::StridedSpan reach = kernelspec::stridedSpanOf(shapeVec, stridesVec);
  if (!reach.valid || reach.high == std::numeric_limits<LongType>::max()) {
    span.lo = std::numeric_limits<intptr_t>::min();
    span.hi = std::numeric_limits<intptr_t>::max();
    span.dense = false;
    return true;
  }
  // Dense in SOME axis order (C, F or any permutation): the non-unit axes, ordered by stride, have strides equal to
  // the running product of their extents. Then the address map is one-to-one over exactly [reach.low, reach.high],
  // which is all the exact-alias exemption below relies on; a zero, repeated or gapped stride is not dense.
  std::vector<std::pair<LongType, LongType>> strideExtents;
  for (int d = 0; d < rank; d++) {
    const LongType size = shapeVec[static_cast<size_t>(d)];
    if (size > 1) strideExtents.emplace_back(stridesVec[static_cast<size_t>(d)], size);
  }
  std::sort(strideExtents.begin(), strideExtents.end());
  LongType denseStride = 1;
  bool dense = true;
  for (const auto& axis : strideExtents) {
    if (axis.first != denseStride) dense = false;
    denseStride *= axis.second;
  }
  const intptr_t bytes = static_cast<intptr_t>(elementBytes);
  const intptr_t base = origin.base + static_cast<intptr_t>(array->offset()) * bytes;
  span.lo = base + static_cast<intptr_t>(reach.low) * bytes;
  span.hi = base + static_cast<intptr_t>(reach.high + 1) * bytes;
  span.dense = dense;
  return true;
}

bool sameLayout(const kernelspec::SlotOperand& a, const kernelspec::SlotOperand& b) {
  return a.type == b.type && a.shape == b.shape && a.strides == b.strides;
}

// The members [first, last] of `members` (indices into it).
std::vector<kernelspec::RowDispatch> memberSpan(const std::vector<kernelspec::RowDispatch>& members, int first,
                                                int last) {
  return std::vector<kernelspec::RowDispatch>(members.begin() + first, members.begin() + last + 1);
}

}  // namespace

kernelspec::SlotDescriptor describeLaneSlot(const kernelspec::DeviceProfile& device,
                                            const GraphBackendRequest& request, NativeSlot* slots, int slotIndex,
                                            int totalSlots, NDArray** outputSlots, int totalOutputSlots,
                                            NDArray** externalInputs, int numExternalInputs) {
  NDArray** resolvedOutputSlots =
      outputSlots != nullptr ? outputSlots : const_cast<NDArray**>(request.liveOutputSlots);
  const int resolvedTotalOutputSlots =
      outputSlots != nullptr ? totalOutputSlots : request.numLiveOutputSlots;
  kernelspec::SlotDescriptor described =
      kernelspec::describeSlot(device, slots, slotIndex, totalSlots, resolvedOutputSlots, resolvedTotalOutputSlots,
                               externalInputs, numExternalInputs,
                               request.externalInputShapeInfos, request.numExternalInputShapeInfos);
  // The plan's artifact policy reaches every admission described here, the emission probe included.
  described.compilation = request.compilationPolicy();
  if (request.externalInputValues == nullptr || request.externalInputValueCounts == nullptr) return described;
  // A keyed external operand takes the plan's record of the call before any array
  // describeSlot read. The record was taken at execute entry, while the caller's host
  // copy was current (for an external shape control it is also what the segment's
  // identity hashes, NativeDynamicShapePlan::computeSegmentShapeKey); an array handed to
  // a compile after the freeze has staged the call's inputs may no longer hold a
  // current host copy, so the array alone describes the operand differently than
  // admission did. A record whose element count is not the operand's does not describe
  // it, and the description describeSlot built stands.
  for (kernelspec::SlotOperand& operand : described.inputs) {
    if (!operand.valuesKeyed || operand.id >= 0) continue;
    const LongType ext = -(operand.id + 1);
    if (ext >= request.numExternalInputShapeInfos) continue;
    const double* values = request.externalInputValues[ext];
    const LongType count = request.externalInputValueCounts[ext];
    if (values == nullptr || count < 0 || count != operand.elements()) continue;
    operand.values.assign(values, values + count);
    operand.valuesKnown = true;
    operand.valuesPending = false;
    if (DataTypeUtils::isZ(operand.type)) {
      operand.keyedRangeKnown = true;
      if (count > 0) {
        operand.keyedMin = *std::min_element(values, values + count);
        operand.keyedMax = *std::max_element(values, values + count);
      }
    }
  }
  return described;
}

kernelspec::RowDispatch dispatchLaneSlot(const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                                         NativeSlot* slots, int slotIndex, int totalSlots, NDArray** outputSlots,
                                         int totalOutputSlots, NDArray** externalInputs, int numExternalInputs) {
  return kernelspec::dispatchSlot(describeLaneSlot(device, request, slots, slotIndex, totalSlots, outputSlots,
                                                   totalOutputSlots, externalInputs, numExternalInputs));
}

kernelspec::RouteVerdict admitSlotMemberOnLane(const kernelspec::RegisteredLaneTables& entry,
                                               const kernelspec::RowDispatch& member, const NativeSlot& slot,
                                               bool* nativeRegion, std::string* supplied) {
  if (nativeRegion != nullptr) *nativeRegion = false;
  if (supplied != nullptr) supplied->clear();
  bool region = false;
  std::string supply;
  const kernelspec::RouteVerdict admission = kernelspec::admitMemberOnLane(entry, member, &region, &supply);
  if (!admission.empty() || !region) return admission;
  // The lane's own registration says whether it binds the live generator into the region at execution
  // (LaneTableTraits::bindsNativeRegionRandomGenerator, declared next to the code that performs the bind); a lane
  // that does not gets nativeSlotRegionRejection's decline for any slot that draws from it.
  const std::string unbuildable =
      nativeSlotRegionRejection(slot, entry.traits(entry.accessor).bindsNativeRegionRandomGenerator);
  if (!unbuildable.empty())
    return kernelspec::RouteVerdict::decline(kernelspec::RouteCause::CARRIED_REGION, unbuildable);
  if (nativeRegion != nullptr) *nativeRegion = true;
  if (supplied != nullptr) *supplied = supply;
  return admission;
}

kernelspec::RouteVerdict admitSlotMemberOnRegisteredLane(const std::string& engine,
                                                         const kernelspec::RowDispatch& member, const NativeSlot& slot,
                                                         bool* nativeRegion) {
  if (nativeRegion != nullptr) *nativeRegion = false;
  kernelspec::RegisteredLaneTables entry;
  if (!kernelspec::findLaneTables(engine, entry))
    return kernelspec::admitMemberOnRegisteredLane(engine, member, nativeRegion);
  return admitSlotMemberOnLane(entry, member, slot, nativeRegion);
}

std::string rangeStorageHazard(const kernelspec::DispatchRangePlan& plan, NDArray** externalInputs,
                               int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                               const StorageOriginOf& originOf) {
  auto spanOf = [&](const kernelspec::SlotOperand& operand, StorageSpan& span) {
    if (operand.role != kernelspec::OperandRole::DATA) return false;
    return storageSpanOf(planSourceArray(static_cast<int>(operand.id), externalInputs, numExternalInputs,
                                         outputSlots, totalOutputSlots),
                         originOf, span);
  };
  auto overlaps = [](const StorageSpan& a, const StorageSpan& b) {
    return a.space == b.space && a.lo < b.hi && b.lo < a.hi;
  };
  // `overlaps` compares BOUNDING spans. Two disjoint views of one allocation whose element positions
  // interleave -- a FLOAT buffer's even and odd columns -- have the same bounding span, so it
  // reports them as meeting. In the host address space the classifier (ArrayByteOverlap.h, the one
  // rule the native helpers' storage contract and every compiled lane's eager bind refusal ask)
  // answers the same question this function asks, at byte level: only a PROVEN disjoint pair (every
  // element of one starts in residues the other never holds) is not a hazard. IN_PLACE and
  // MAY_OVERLAP stay hazards below, exactly as before, so a written input and a stored output that
  // do share a byte are still refused. Any other space keeps the bounding-span verdict unchanged.
  // Operands are resolved by central id, so the pair is the same one after readChecked re-packs
  // the outputs (resolvedViewRangeStorageHazard). A missing operand is never proven disjoint: the
  // classifier answers DISJOINT for a null or empty array, so both sides must be present before its
  // verdict is consulted.
  auto provablyDisjointInHostSpace = [&](const StorageSpan& a, const StorageSpan& b,
                                        const kernelspec::SlotOperand& aOperand,
                                        const kernelspec::SlotOperand& bOperand) {
    if (a.space != kHostAddressSpace || b.space != kHostAddressSpace) return false;
    NDArray* arrayA = planSourceArray(static_cast<int>(aOperand.id), externalInputs, numExternalInputs,
                                      outputSlots, totalOutputSlots);
    NDArray* arrayB = planSourceArray(static_cast<int>(bOperand.id), externalInputs, numExternalInputs,
                                      outputSlots, totalOutputSlots);
    if (arrayA == nullptr || arrayB == nullptr || arrayA->isEmpty() || arrayB->isEmpty()) return false;
    return classifyArrayByteOverlap(arrayA, arrayB) == ArrayByteOverlap::DISJOINT;
  };
  const auto& outputs = plan.kernel.outputs;
  const auto& inputs = plan.kernel.inputs;
  for (size_t k = 0; k < outputs.size(); ++k) {
    StorageSpan stored;
    if (!spanOf(outputs[k], stored)) continue;
    for (size_t j = k + 1; j < outputs.size(); ++j) {
      StorageSpan other;
      if (spanOf(outputs[j], other) && overlaps(stored, other))
        return "chained outputs " + std::to_string(k) + " and " + std::to_string(j) + " share storage";
    }
    for (size_t i = 0; i < inputs.size(); ++i) {
      StorageSpan read;
      if (!spanOf(inputs[i], read) || !overlaps(stored, read)) continue;
      if (provablyDisjointInHostSpace(stored, read, outputs[k], inputs[i])) continue;
      const bool laneLocal = plan.producer < 0 && stored.dense && read.dense && stored.lo == read.lo &&
                             stored.hi == read.hi && sameLayout(outputs[k], inputs[i]);
      if (!laneLocal)
        return "chained output " + std::to_string(k) + " shares storage with input " + std::to_string(i);
    }
  }
  return "";
}

StorageOriginOf hostStorageOrigin() {
  return [](DataBuffer* buffer, StorageOrigin& origin) {
    void* host = buffer != nullptr ? buffer->primary() : nullptr;
    if (host == nullptr) return false;
    // Names the host address space (kHostAddressSpace), which is what makes rangeStorageHazard's
    // byte-level exemption apply to this lane and to no device-pointer lane.
    origin.space = kHostAddressSpace;
    origin.base = reinterpret_cast<intptr_t>(host);
    return true;
  };
}

std::string resolvedViewRangeStorageHazard(const kernelspec::DispatchRangePlan& plan, NativeSlot* slots,
                                           int startSlot, NDArray** externalInputs, int numExternalInputs,
                                           NDArray** outputSlots, int totalOutputSlots,
                                           const StorageOriginOf& originOf) {
  // Stored outputs against each other: never exempt.
  kernelspec::DispatchRangePlan storedOnly = plan;
  storedOnly.kernel.inputs.clear();
  std::string hazard =
      rangeStorageHazard(storedOnly, externalInputs, numExternalInputs, outputSlots, totalOutputSlots, originOf);
  if (!hazard.empty()) return hazard;

  auto arrayOf = [&](const kernelspec::SlotOperand& operand) {
    return planSourceArray(static_cast<int>(operand.id), externalInputs, numExternalInputs, outputSlots,
                           totalOutputSlots);
  };
  // One allocation in the lane's address space: the same DataBuffer, or two
  // DataBuffers the lane addresses at the same origin.
  auto sameAllocation = [&](DataBuffer* a, DataBuffer* b) {
    if (a == nullptr || b == nullptr) return false;
    if (a == b) return true;
    StorageOrigin first, second;
    return originOf(a, first) && originOf(b, second) && first.space == second.space && first.base == second.base;
  };
  std::vector<char> resolvedView(plan.kernel.outputs.size(), 0);
  bool anyResolvedView = false;
  for (size_t member = 0; member < plan.outputs.size() && member < plan.inputs.size(); ++member) {
    if (slotRecordsDeviceWork(slots[startSlot + static_cast<int>(member)]) || plan.inputs[member].empty()) continue;
    const kernelspec::RangeSource& source = plan.inputs[member].front();
    if (source.internal() || source.argument < 0 ||
        static_cast<size_t>(source.argument) >= plan.kernel.inputs.size())
      continue;
    const kernelspec::SlotOperand& read = plan.kernel.inputs[static_cast<size_t>(source.argument)];
    if (read.role != kernelspec::OperandRole::DATA) continue;
    NDArray* input = arrayOf(read);
    if (input == nullptr) continue;
    for (const int output : plan.outputs[member]) {
      if (output < 0 || static_cast<size_t>(output) >= plan.kernel.outputs.size()) continue;
      const kernelspec::SlotOperand& stored = plan.kernel.outputs[static_cast<size_t>(output)];
      NDArray* view = arrayOf(stored);
      if (view == nullptr || !sameAllocation(view->dataBuffer(), input->dataBuffer()) ||
          view->dataType() != input->dataType() || stored.type != read.type)
        continue;
      resolvedView[static_cast<size_t>(output)] = 1;
      anyResolvedView = true;
    }
  }
  if (!anyResolvedView)
    return rangeStorageHazard(plan, externalInputs, numExternalInputs, outputSlots, totalOutputSlots, originOf);
  // Every other output keeps every central pair.
  kernelspec::DispatchRangePlan readChecked = plan;
  readChecked.kernel.outputs.clear();
  for (size_t output = 0; output < plan.kernel.outputs.size(); ++output)
    if (!resolvedView[output]) readChecked.kernel.outputs.push_back(plan.kernel.outputs[output]);
  return rangeStorageHazard(readChecked, externalInputs, numExternalInputs, outputSlots, totalOutputSlots, originOf);
}

std::vector<DispatchRun> planDispatchRuns(const std::vector<kernelspec::RowDispatch>& dispatches,
                                          const std::vector<std::string>& rejections,
                                          const DispatchRunPolicy& policy) {
  std::vector<DispatchRun> runs;
  const int count = static_cast<int>(dispatches.size());
  if (rejections.size() != dispatches.size())
    THROW_EXCEPTION("planDispatchRuns: the rejection list does not parallel the dispatch list");
  auto visibleFor = [&](int first, int last) {
    return policy.visibleOutputs ? policy.visibleOutputs(first, last) : std::vector<LongType>{};
  };
  auto finish = [&](DispatchRun&& run) {
    runs.push_back(std::move(run));
    if (policy.emitted) policy.emitted(runs.back());
  };
  for (int at = 0; at < count;) {
    if (!rejections[static_cast<size_t>(at)].empty()) {
      DispatchRun run;
      run.first = at;
      run.last = at;
      while (run.last + 1 < count && !rejections[static_cast<size_t>(run.last + 1)].empty()) run.last++;
      at = run.last + 1;
      finish(std::move(run));
      continue;
    }
    DispatchRun run;
    run.first = at;
    run.last = at;
    run.compiled = true;
    run.members.push_back(dispatches[static_cast<size_t>(at)]);
    while (policy.fuse && run.last + 1 < count &&
           (policy.maxMembers <= 0 || run.last + 1 - run.first + 1 <= policy.maxMembers) &&
           rejections[static_cast<size_t>(run.last + 1)].empty()) {
      const int next = run.last + 1;
      std::vector<kernelspec::RowDispatch> members = run.members;
      members.push_back(dispatches[static_cast<size_t>(next)]);
      const std::vector<LongType> visible = visibleFor(run.first, next);
      if (policy.beforePlan) {
        run.stopReason = policy.beforePlan(members, visible, run.first, run.last, next);
        if (!run.stopReason.empty()) break;
      }
      const kernelspec::DispatchRangePlan plan = kernelspec::planDispatchRange(members, visible);
      if (!plan.ok()) {
        run.stopReason = plan.rejection;
        break;
      }
      if (policy.afterPlan) {
        run.stopReason = policy.afterPlan(members, visible, plan, run.first, run.last, next);
        if (!run.stopReason.empty()) break;
      }
      run.members = std::move(members);
      run.last = next;
    }
    run.visible = visibleFor(run.first, run.last);
    at = run.last + 1;
    finish(std::move(run));
  }
  return runs;
}

std::string kernelLaneSlotRejection(const char* engine, const kernelspec::DeviceProfile& device,
                                    const GraphBackendRequest& request, NativeSlot* slots, int slotIndex) {
  std::string why = rangeBounds(request, slots, slotIndex, slotIndex, request.totalSlots);
  if (!why.empty()) return why;
  why = placementRejection(engine, device, slots, slotIndex, slotIndex);
  if (!why.empty()) return why;
  try {
    // Same contract as admitLaneRange: a lane exception is rethrown in production and is the census's answer
    // only inside a KernelSpecCensusProbeScope.
    const ErrorContextProbeGuard callerError;
    const int total = request.totalSlots > 0 ? request.totalSlots : slotIndex + 1;
    if (gBuildSegmentsMemo.depth > 0 && gBuildSegmentsMemo.slots == slots &&
        request.runtimeArtifactDirectory.empty() && request.artifactOutputDirectory.empty()) {
      const std::string slotKey = buildSegmentsSlotKey(engine, device, request, total, slotIndex);
      auto it = gBuildSegmentsMemo.slotEntries.find(slotKey);
      if (it == gBuildSegmentsMemo.slotEntries.end()) {
        BuildSegmentsSlotMemoEntry entry;
        entry.member = dispatchLaneSlot(device, request, slots, slotIndex, total);
        entry.rejection =
            admitSlotMemberOnRegisteredLane(engine, entry.member, slots[slotIndex], &entry.nativeRegion).text();
        it = gBuildSegmentsMemo.slotEntries.emplace(slotKey, std::move(entry)).first;
      }
      return it->second.rejection;
    }
    return admitSlotMemberOnRegisteredLane(engine, dispatchLaneSlot(device, request, slots, slotIndex, total),
                                           slots[slotIndex])
        .text();
  } catch (const std::exception& e) {
    if (!kernelspec::kernelSpecCensusAbsorbsDefect()) throw;
    return std::string(engine) + " slot admission failed: " + e.what();
  }
}

std::string kernelLaneSegmentRejection(const char* engine, const kernelspec::DeviceProfile& device,
                                       const GraphBackendRequest& request, NativeSlot* slots,
                                       int start, int end, int totalSlots) {
  const bool useMemo = gBuildSegmentsMemo.depth > 0 && gBuildSegmentsMemo.slots == slots &&
                       request.runtimeArtifactDirectory.empty() && request.artifactOutputDirectory.empty();
  if (useMemo) {
    std::string why = rangeBounds(request, slots, start, end, totalSlots);
    if (!why.empty()) return why;
    if (engine == nullptr || *engine == '\0') return "the backend names no KernelLane engine";
    if (device.engine != engine || device.ordinal < 0) return "the lane has no enumerated device profile";
    kernelspec::RegisteredLaneTables tables;
    if (!kernelspec::findLaneTables(engine, tables)) return "the lane registered no tables";
    const kernelspec::LaneTableTraits& traits = tables.traits(tables.accessor);
    if (traits.kind == kernelspec::LaneKind::DELEGATION || traits.rangeCompiledOutsideDispatchKernel) {
      const int knownTotal = totalSlots > 0 ? totalSlots : request.totalSlots;
      const int readableTotal = knownTotal > 0 ? knownTotal : end + 1;
      const std::string prefixKey = buildSegmentsPrefixKey(engine, device, request, readableTotal, start);
      auto& st = gBuildSegmentsMemo.prefixStates[prefixKey];
      if (st.firstRejectEnd >= 0 && st.firstRejectEnd <= end) {
        return st.rejection;
      }
      if (st.lastValidatedEnd < start || end >= st.lastValidatedEnd) {
        try {
          const ErrorContextProbeGuard callerError;
          const int firstToCheck = st.lastValidatedEnd < start ? start : (st.lastValidatedEnd + 1);
          const auto typeName = [](DataType type, DataType liveType) {
            return liveType == DataType::UNKNOWN ? DataTypeUtils::asString(type)
                                                 : DataTypeUtils::asString(type) + " (the storage view of a " +
                                                       DataTypeUtils::asString(liveType) + " array)";
          };
          for (int s = firstToCheck; s <= end; ++s) {
            if (slots[s].targetDeviceId >= 0 && slots[s].targetDeviceId != device.ordinal) {
              st.firstRejectEnd = s;
              st.rejection = "slot " + std::to_string(s) + " is placed on another device";
              return st.rejection;
            }
            const std::string slotKey = buildSegmentsSlotKey(engine, device, request, readableTotal, s);
            auto it = gBuildSegmentsMemo.slotEntries.find(slotKey);
            if (it == gBuildSegmentsMemo.slotEntries.end()) {
              BuildSegmentsSlotMemoEntry entry;
              entry.member = dispatchLaneSlot(device, request, slots, s, readableTotal);
              entry.rejection =
                  admitSlotMemberOnRegisteredLane(engine, entry.member, slots[s], &entry.nativeRegion).text();
              it = gBuildSegmentsMemo.slotEntries.emplace(slotKey, std::move(entry)).first;
            }
            const BuildSegmentsSlotMemoEntry& entry = it->second;
            if (!entry.rejection.empty()) {
              st.firstRejectEnd = s;
              st.rejection = "slot " + std::to_string(s) + ": " + entry.rejection;
              return st.rejection;
            }
            const size_t memberIdx = static_cast<size_t>(s - start);
            if (s == start) st.firstMemberKind = entry.member.kind;
            st.laneComputesMember = st.laneComputesMember || !entry.nativeRegion;

            // Incremental dispatchWorkingSetRejection (matches RowDispatchStages.cpp:1328).
            if (device.fusedWorkingSetBytes > 0) {
              const uint64_t limit = static_cast<uint64_t>(device.fusedWorkingSetBytes);
              for (const kernelspec::SlotOperand& output : entry.member.slot.outputs) {
                uint64_t elements = 1;
                for (LongType dim : output.shape) {
                  if (dim < 0) {
                    st.firstRejectEnd = s;
                    st.rejection = "working-set shape has a negative extent";
                    return st.rejection;
                  }
                  if (dim != 0 && elements > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(dim)) {
                    st.firstRejectEnd = s;
                    st.rejection = "working-set element count overflows";
                    return st.rejection;
                  }
                  elements *= static_cast<uint64_t>(dim);
                }
                const uint64_t width = DataTypeUtils::sizeOfElement(output.type);
                if (width == 0 ||
                    (elements != 0 && width > (std::numeric_limits<uint64_t>::max() - st.workingSetBytes) / elements)) {
                  st.firstRejectEnd = s;
                  st.rejection = "working-set byte count overflows or has an unknown storage width";
                  return st.rejection;
                }
                st.workingSetBytes += elements * width;
              }
              if (st.workingSetBytes > limit) {
                st.firstRejectEnd = s;
                st.rejection = "the estimated working set of " + std::to_string(st.workingSetBytes / 1024) +
                               "KB exceeds the " + std::to_string(limit / 1024) + "KB " + device.deviceId +
                               " capacity";
                return st.rejection;
              }
            }

            // Incremental storageRetypeEdgeRejection (matches RowDispatchRange.cpp:201).
            if (!traits.retypesStorageViewsInRange && st.retypeRejection.empty()) {
              auto visit = [&](const kernelspec::SlotOperand& operand, bool isOutput) {
                if (operand.id == kernelspec::SlotOperand::kUnwiredOperand || !st.retypeRejection.empty()) return;
                const auto found = st.heldTypes.find(operand.id);
                if (found == st.heldTypes.end()) {
                  st.heldTypes.emplace(operand.id, BuildSegmentsHeldType{operand.type, operand.liveType, memberIdx, isOutput});
                  return;
                }
                const BuildSegmentsHeldType& first = found->second;
                if (first.type == operand.type && first.liveType == operand.liveType) return;
                if (first.liveType == DataType::UNKNOWN && operand.liveType == DataType::UNKNOWN) return;
                st.retypeRejection = "value " + std::to_string(operand.id) + " is " +
                                     (first.output ? "written" : "read") + " by member " +
                                     std::to_string(first.member) + " as " + typeName(first.type, first.liveType) +
                                     " and " + (isOutput ? "written" : "read") + " by member " +
                                     std::to_string(memberIdx) + " as " + typeName(operand.type, operand.liveType) +
                                     "; the lane declares no bit-exact retype inside one range "
                                     "(LaneTableTraits::retypesStorageViewsInRange), so the value crosses a segment "
                                     "cut through memory, bound at each side's own type";
              };
              for (const kernelspec::SlotOperand& operand : entry.member.slot.inputs) visit(operand, false);
              for (const kernelspec::SlotOperand& operand : entry.member.slot.outputs) visit(operand, true);
            }

            // Incremental SHAPE_TABLE check (matches RowDispatchTemplates.h:5640).
            if (!traits.bindsRangeShapeTable && !st.hasShapeTable) {
              for (size_t state = 0; state < entry.member.runtimeState.size(); ++state) {
                if (kernelspec::runtimeStateContent(entry.member, state) == kernelspec::RuntimeStateContent::SHAPE_TABLE) {
                  st.hasShapeTable = true;
                  st.firstShapeTableMember = memberIdx;
                  st.firstShapeTableName = entry.member.slot.opName.empty() ? "op" : entry.member.slot.opName;
                  break;
                }
              }
            }
            st.lastValidatedEnd = s;
          }
        } catch (const std::exception& e) {
          if (!kernelspec::kernelSpecCensusAbsorbsDefect()) throw;
          return std::string(engine) + " range admission failed: " + e.what();
        }

        if (end > start && !st.retypeRejection.empty()) return st.retypeRejection;
        if (end > start && !traits.bindsRangeShapeTable && st.hasShapeTable) {
          return "member " + std::to_string(st.firstShapeTableMember) + " (" + st.firstShapeTableName +
                 ") carries a SHAPE_TABLE, which " + std::string(engine) +
                 " binds only per dispatch (LaneTableTraits::bindsRangeShapeTable, ADR-0194 R1)";
        }
        if (knownTotal > 0) {
          if (request.numRequestedOutputs < 0 ||
              (request.numRequestedOutputs > 0 && request.requestedOutputSlotIndices == nullptr)) {
            return "invalid requested-output table";
          }
        }
        // Profitability check (matches RowDispatchStages.cpp:1362).
        if (!st.laneComputesMember && !request.capabilityOnly) {
          return std::string(engine) + " range [" + std::to_string(start) + "-" + std::to_string(end) +
                 "]: the lane computes no member of the range: every member is a native region";
        }
        if (traits.foldOrder == kernelspec::LaneFoldOrder::HOST_CHUNKS && !traits.loneRangesProfitable &&
            (end - start + 1) < 2 && !request.capabilityOnly &&
            st.firstMemberKind != kernelspec::RowProgramKind::RANDOM_GENERATION) {
          return std::string(engine) + " range [" + std::to_string(start) + "-" + std::to_string(end) +
                 "]: ADR-0142: a host lane needs at least two members unless explicitly selected";
        }
        return "";
      }
    }
  }
  LaneSegmentAdmission admission;
  admitLaneRange(engine, device, request, slots, start, end, totalSlots, admission);
  return admission.rejection;
}

std::string GraphBackend::slotDeviceProfile(const GraphBackendRequest& request, NativeSlot* slots, int slotIndex,
                                           kernelspec::DeviceProfile& profile) const {
  const std::string why = rangeBounds(request, slots, slotIndex, slotIndex, request.totalSlots);
  if (!why.empty()) return why;
  const char* engine = kernelLaneEngine();
  if (engine == nullptr || *engine == '\0') return "the backend is not a KernelSpec lowering lane";
  return kernelspec::findDeviceProfile(engine, slots[slotIndex].targetDeviceId, profile);
}

std::string GraphBackend::laneSlotRejection(const GraphBackendRequest& request, NativeSlot* slots, int slotIndex) const {
  kernelspec::DeviceProfile profile;
  const std::string why = slotDeviceProfile(request, slots, slotIndex, profile);
  const char* engine = kernelLaneEngine();
  // Record this backend's display name -> lane engine pairing so coverage
  // reporting (KernelLaneCoverage.h's recordLaneBackendName) can map a
  // compiled segment's GraphBackend::name() back to its kEngineXxx lane,
  // regardless of whether this particular slot admits.
  if (engine != nullptr && *engine != '\0') kernelspec::recordLaneBackendName(name(), engine);
  return why.empty() ? kernelLaneSlotRejection(engine, profile, request, slots, slotIndex) : why;
}

LaneSegmentAdmission laneSegmentAdmission(const GraphBackend& backend, const GraphBackendRequest& request,
                                          NativeSlot* slots, int start, int end, int totalSlots) {
  LaneSegmentAdmission admission;
  std::string& why = admission.rejection;
  why = rangeBounds(request, slots, start, end, totalSlots);
  if (!why.empty()) return admission;
  kernelspec::DeviceProfile profile;
  why = backend.slotDeviceProfile(request, slots, start, profile);
  if (!why.empty()) return admission;
  // Resolve auto placement through the same registered-profile lookup, so
  // mixing an explicit placement with an auto slot cannot cross devices.
  const int startDevice = slots[start].targetDeviceId;
  for (int s = start + 1; s <= end; ++s) {
    if (slots[s].targetDeviceId == startDevice) continue;
    kernelspec::DeviceProfile member;
    why = backend.slotDeviceProfile(request, slots, s, member);
    if (!why.empty()) return admission;
    if (member.ordinal != profile.ordinal || member.profileKey() != profile.profileKey()) {
      why = "the range spans different device profiles";
      return admission;
    }
  }
  admission.device = profile;
  admitLaneRange(backend.kernelLaneEngine(), admission.device, request, slots, start, end, totalSlots, admission);
  return admission;
}

LaneSegmentAdmission laneSegmentAdmission(const char* engine, const kernelspec::DeviceProfile& device,
                                          const GraphBackendRequest& request, NativeSlot* slots, int start, int end,
                                          int totalSlots) {
  LaneSegmentAdmission admission;
  admission.device = device;
  admitLaneRange(engine, admission.device, request, slots, start, end, totalSlots, admission);
  return admission;
}

std::vector<LaneDispatchRun> laneDispatchRuns(const char* engine, const kernelspec::DeviceProfile& device,
                                              const GraphBackendRequest& request, NativeSlot* slots, int start,
                                              int end, int totalSlots, const LaneRangeCheck& check) {
  std::vector<LaneDispatchRun> runs;
  LaneDispatchRun whole;
  whole.first = start;
  whole.last = end;
  whole.admission.device = device;
  std::string& wholeWhy = whole.admission.rejection;
  wholeWhy = rangeBounds(request, slots, start, end, totalSlots);
  if (wholeWhy.empty()) wholeWhy = placementRejection(engine, device, slots, start, end);
  if (!wholeWhy.empty()) {
    runs.push_back(std::move(whole));
    return runs;
  }

  // Every member described and admitted once (admitLaneRange's member pass,
  // recording each refusal instead of stopping at the first).
  const int knownTotal = totalSlots > 0 ? totalSlots : request.totalSlots;
  const int readableTotal = knownTotal > 0 ? knownTotal : end + 1;
  const int count = end - start + 1;
  std::vector<kernelspec::RowDispatch> members(static_cast<size_t>(count));
  std::vector<std::string> rejections(static_cast<size_t>(count));
  std::vector<char> computes(static_cast<size_t>(count), 0);
  bool everyMemberAdmitted = true;
  for (int i = 0; i < count; ++i) {
    const size_t at = static_cast<size_t>(i);
    try {
      const ErrorContextProbeGuard callerError;
      members[at] = dispatchLaneSlot(device, request, slots, start + i, readableTotal);
      bool nativeRegion = false;
      rejections[at] = admitSlotMemberOnRegisteredLane(engine, members[at], slots[start + i], &nativeRegion).text();
      computes[at] = nativeRegion ? 0 : 1;
    } catch (const std::exception& e) {
      if (!kernelspec::kernelSpecCensusAbsorbsDefect()) throw;
      rejections[at] = std::string(engine) + " slot admission failed: " + e.what();
    }
    if (!rejections[at].empty()) {
      rejections[at] = "slot " + std::to_string(start + i) + ": " + rejections[at];
      everyMemberAdmitted = false;
    }
  }
  std::vector<LongType> published;
  wholeWhy = rangePublishedOutputs(request, slots, end, knownTotal, members, published);
  if (!wholeWhy.empty()) {
    // The plan's consumer tables are unreadable: no range of it can publish.
    runs.push_back(std::move(whole));
    return runs;
  }

  auto rangeRejection = [&](int first, int last, const std::vector<kernelspec::RowDispatch>& candidate,
                            const std::vector<LongType>& visible) -> std::string {
    bool laneComputesMember = false;
    for (int i = first; i <= last; ++i) laneComputesMember = laneComputesMember || computes[static_cast<size_t>(i)];
    try {
      const ErrorContextProbeGuard callerError;
      return laneRangeAdmissionRejection(engine, request, start + first, start + last, candidate, visible,
                                         laneComputesMember);
    } catch (const std::exception& e) {
      if (!kernelspec::kernelSpecCensusAbsorbsDefect()) throw;
      return std::string(engine) + " range admission failed: " + e.what();
    }
  };
  auto laneCheck = [&](const std::vector<kernelspec::RowDispatch>& candidate, const std::vector<LongType>& visible,
                       const kernelspec::DispatchRangePlan& plan) -> std::string {
    if (!check) return "";
    LaneSegmentAdmission admission;
    admission.device = device;
    admission.members = candidate;
    admission.published = visible;
    return check(admission, plan);
  };

  // The whole range first: exactly laneSegmentAdmission's decision, plus the
  // lane's own check against the plan.
  if (everyMemberAdmitted) {
    wholeWhy = rangeRejection(0, count - 1, members, published);
    if (wholeWhy.empty()) {
      const kernelspec::DispatchRangePlan plan = kernelspec::planDispatchRange(members, published);
      wholeWhy = plan.ok() ? laneCheck(members, published, plan) : plan.rejection;
    }
    if (wholeWhy.empty() || count == 1) {
      whole.admission.members = members;
      whole.admission.published = std::move(published);
      runs.push_back(std::move(whole));
      return runs;
    }
  } else if (count == 1) {
    wholeWhy = rejections.front();
    runs.push_back(std::move(whole));
    return runs;
  }
  DSP_DIAG(FUSION, "laneDispatchRuns: %s range [%d-%d] does not fuse whole (%s); partitioning", engine, start, end,
           everyMemberAdmitted ? wholeWhy.c_str() : "a member is refused");

  // Otherwise the shared greedy partition over the same members.
  DispatchRunPolicy policy;
  policy.maxMembers = device.maxFusedOps;
  policy.visibleOutputs = [&](int first, int last) {
    std::vector<LongType> visible;
    rangePublishedOutputs(request, slots, start + last, knownTotal,
                          knownTotal == 0 ? memberSpan(members, first, last) : std::vector<kernelspec::RowDispatch>{},
                          visible);
    return visible;
  };
  policy.beforePlan = [&](const std::vector<kernelspec::RowDispatch>& candidate, const std::vector<LongType>& visible,
                          int first, int, int next) { return rangeRejection(first, next, candidate, visible); };
  policy.afterPlan = [&](const std::vector<kernelspec::RowDispatch>& candidate, const std::vector<LongType>& visible,
                         const kernelspec::DispatchRangePlan& plan, int, int, int) {
    return laneCheck(candidate, visible, plan);
  };
  for (DispatchRun& run : planDispatchRuns(members, rejections, policy)) {
    LaneDispatchRun lane;
    lane.first = start + run.first;
    lane.last = start + run.last;
    lane.admission.device = device;
    if (!run.compiled) {
      lane.admission.rejection = rejections[static_cast<size_t>(run.first)];
    } else {
      if (run.members.size() < 2)
        lane.admission.rejection = run.stopReason.empty() ? "the run holds a single member" : run.stopReason;
      lane.admission.members = std::move(run.members);
      lane.admission.published = std::move(run.visible);
    }
    if (!run.stopReason.empty())
      DSP_DIAG(FUSION, "laneDispatchRuns: %s run [%d-%d] stops before slot %d: %s", engine, lane.first, lane.last,
               lane.last + 1, run.stopReason.c_str());
    runs.push_back(std::move(lane));
  }
  return runs;
}

std::string GraphBackend::laneSegmentRejection(const GraphBackendRequest& request, NativeSlot* slots,
                                              int start, int end, int totalSlots) const {
  const char* engine = kernelLaneEngine();
  if (engine != nullptr && *engine != '\0') kernelspec::recordLaneBackendName(name(), engine);
  std::string why = rangeBounds(request, slots, start, end, totalSlots);
  if (!why.empty()) return why;
  kernelspec::DeviceProfile profile;
  why = slotDeviceProfile(request, slots, start, profile);
  if (!why.empty()) return why;
  const int startDevice = slots[start].targetDeviceId;
  for (int s = start + 1; s <= end; ++s) {
    if (slots[s].targetDeviceId == startDevice) continue;
    kernelspec::DeviceProfile member;
    why = slotDeviceProfile(request, slots, s, member);
    if (!why.empty()) return why;
    if (member.ordinal != profile.ordinal || member.profileKey() != profile.profileKey()) {
      return "the range spans different device profiles";
    }
  }
  return kernelLaneSegmentRejection(engine, profile, request, slots, start, end, totalSlots);
}

void beginBuildSegmentsAdmissionMemo(const NativeSlot* slots) {
  if (gBuildSegmentsMemo.depth == 0 || gBuildSegmentsMemo.slots != slots) {
    gBuildSegmentsMemo.slotEntries.clear();
    gBuildSegmentsMemo.prefixFails.clear();
    gBuildSegmentsMemo.prefixStates.clear();
    gBuildSegmentsMemo.slots = slots;
  }
  ++gBuildSegmentsMemo.depth;
}

void endBuildSegmentsAdmissionMemo() {
  if (gBuildSegmentsMemo.depth > 0) {
    --gBuildSegmentsMemo.depth;
    if (gBuildSegmentsMemo.depth == 0) {
      gBuildSegmentsMemo.slotEntries.clear();
      gBuildSegmentsMemo.prefixFails.clear();
      gBuildSegmentsMemo.prefixStates.clear();
      gBuildSegmentsMemo.slots = nullptr;
    }
  }
}

}  // namespace graph
}  // namespace sd
