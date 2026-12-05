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

//
// TritonSegmentPlanner.h's implementation. No CUDA/HIP/Level-Zero driver
// call, no MLIR/LLVM call and no op name/category read anywhere in this
// file -- see the header comment for exactly what stays behind the
// TritonPlanningTarget primitive boundary instead.
//

#include <config.h>

#if HAVE_TRITON

#include <graph/gpu/TritonSegmentPlanner.h>

#include <array/NDArray.h>
#include <graph/DspDiagnostics.h>
#include <graph/GraphBackendCommon.h>
#include <graph/gpu/TritonCompileScope.h>
#include <graph/gpu/TritonKernelExprLane.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/dispatch/LaneSegmentAdmission.h>

#include <algorithm>
#include <limits>
#include <unordered_set>

namespace sd {
namespace graph {

std::vector<LongType> rangeVisibleOutputs(const NativeSlot* slots, int first, int last, int totalSlots,
                                          NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                                          int totalOutputSlots, const int* requested, int numRequested) {
  std::unordered_set<int> produced;
  for (int s = first; s <= last; ++s)
    for (int o = 0; o < slots[s].wiring.numOutputs; ++o) produced.insert(slots[s].wiring.outputSlotIndices[o]);
  std::unordered_set<int> consumedInside;
  std::unordered_set<int> visible;
  for (int s = 0; s < totalSlots; ++s) {
    const bool inside = s >= first && s <= last;
    for (int i = 0; i < slots[s].wiring.numInputs; ++i) {
      const int source = slots[s].wiring.inputSourceIndices[i];
      if (source < 0 || produced.count(source) == 0) continue;
      if (inside)
        consumedInside.insert(source);
      else
        visible.insert(source);
    }
  }
  if (requested != nullptr)
    for (int r = 0; r < numRequested; ++r)
      if (produced.count(requested[r]) != 0) visible.insert(requested[r]);
  // A member output nothing inside the range consumes is a terminal value:
  // either a real graph output, or a later consumer this range's own wiring
  // scan never inspects. Keep it visible either way (see the header
  // comment) rather than silently folding it away as dead -- unless the plan
  // elided it (ADR-0141), which no reader and no lane ever touches.
  for (int s = first; s <= last; ++s)
    for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
      const int id = slots[s].wiring.outputSlotIndices[o];
      if (consumedInside.count(id) != 0) continue;
      if (kernelspec::liveSlotOutputElided(slots[s], o, externalInputs, numExternalInputs, outputSlots,
                                           totalOutputSlots, "rangeVisibleOutputs"))
        continue;
      visible.insert(id);
    }
  std::vector<LongType> outputs(visible.begin(), visible.end());
  std::sort(outputs.begin(), outputs.end());
  return outputs;
}

// The shared check (LaneSegmentAdmission.h's rangeStorageHazard) with
// Triton's storage origin: every buffer in the one address space its kernels
// read through `target.storagePointer()` (device pointer on
// CUDA/HIP/Level-Zero, host pointer on triton-cpu) -- NDArray::specialBuffer()
// would migrate it.
std::string rangeStorageHazard(const kernelspec::DispatchRangePlan& plan, NDArray** externalInputs,
                               int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                               TritonPlanningTarget& target) {
  return rangeStorageHazard(plan, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                            StorageOriginOf([&target](DataBuffer* buffer, StorageOrigin& origin) {
                              void* storage = target.storagePointer(buffer);
                              if (storage == nullptr) return false;
                              origin.space = nullptr;
                              origin.base = reinterpret_cast<intptr_t>(storage);
                              return true;
                            }));
}

std::string dispatchAndAdmitSlots(const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                                  NativeSlot* slots, int first, int last, int totalSlots, NDArray** compileSlots,
                                  int totalOutputSlots, NDArray** externalInputs, int numExternalInputs,
                                  TritonPlanningTarget& target, bool& admittedFailure, TritonDispatchAdmission& out) {
  admittedFailure = false;
  const size_t segmentOps = static_cast<size_t>(last - first + 1);
  out.dispatches.resize(segmentOps);
  out.rejections.resize(segmentOps);
  // The Triton scope knobs (compileAll / includeTypes), read once for the segment.
  const TritonScopePolicy scopePolicy = tritonLiveScopePolicy();
  // The default compile scope and the shape-control demotion below decide
  // whether Triton SHOULD take a slot it can translate rather than leave it to
  // native execution. A pinned segment (a setSegmentBackendOverride pin, or an
  // ADR-0167 rule that excludes native: GraphBackendRequest::explicitSegmentOverride)
  // has no native competitor, and its admission already answered on capability
  // alone (capabilityOnly), so both rules are lifted exactly as a per-slot
  // ADR-0167 preference lifts them. Otherwise the pin is admitted and the build
  // silently runs every slot natively, so what was admitted is not what runs.
  const bool scopeLiftedByPin = request.explicitSegmentOverride;
  for (int s = first; s <= last; ++s) {
    const size_t at = static_cast<size_t>(s - first);
    out.dispatches[at] = dispatchLaneSlot(device, request, slots, s, totalSlots, compileSlots, totalOutputSlots,
                                          externalInputs, numExternalInputs);
    out.rejections[at] = tritonRangeRejection({out.dispatches[at]}, {});
    // Range-level admission (the planner's own predicate, by engine name) on
    // this one-member range too: admitDispatchRange's dispatchWorkingSetRejection
    // runs for a single member exactly as it would for a longer one, which
    // tritonRangeRejection's own single-member branch (admitDispatch alone)
    // skips.
    if (out.rejections[at].empty())
      out.rejections[at] =
          kernelspec::admitRangeOnRegisteredLane(kernelspec::kEngineTriton, {out.dispatches[at]}, {}).text();
    // "Should compile", kept separate from the two capability ("can
    // compile") checks above (TritonCompileScope.h, ADR-0136 C.7/B.6b): a
    // slot the lane can translate may still belong to a section type
    // outside Triton's default compile scope (unless an ADR-0167 pin or an
    // explicit include lifts it).
    if (out.rejections[at].empty() && !scopeLiftedByPin)
      out.rejections[at] =
          tritonCompileScopeRejection(slots[s], out.dispatches[at].row, scopePolicy, compileSlots, totalOutputSlots);
  }
  // The small-integer shape-control heuristic is a property of runs of
  // still-admitted slots and of live array metadata, so it runs over the whole
  // range after every slot's own scope decision and before any runtime state is
  // bound -- a slot demoted to native here must never have been bound.
  if (!scopeLiftedByPin)
    tritonDemoteShapeControlRuns(scopePolicy, slots, first, last, out.dispatches, out.rejections, compileSlots,
                                 totalOutputSlots, externalInputs, numExternalInputs);
  for (int s = first; s <= last; ++s) {
    const size_t at = static_cast<size_t>(s - first);
    if (!out.rejections[at].empty()) continue;
    const std::string bindingFailure = target.admitRuntimeState(out.dispatches[at], s);
    if (!bindingFailure.empty()) {
      admittedFailure = true;
      return "slot " + std::to_string(s) + " (" + slots[s].ident.opName +
             "): Triton cannot bind the runtime state: " + bindingFailure;
    }
  }
  return "";
}

std::vector<TritonPlannedStep> planCompileSegment(NativeSlot* slots, int first, int last, int totalSlots,
                                                  const int* requestedOutputSlotIndices, int numRequestedOutputs,
                                                  NDArray** externalInputs, int numExternalInputs,
                                                  NDArray** compileSlots, int totalOutputSlots,
                                                  const TritonDispatchAdmission& admission,
                                                  const TritonRangeChainLimits& limits, TritonPlanningTarget& target) {
  // The shared greedy partition (LaneSegmentAdmission.h's planDispatchRuns)
  // over the slots' own dispatches, with Triton's chaining rules as its
  // hooks. Run indices are relative to `first`.
  std::vector<TritonPlannedStep> steps;
  const auto& rejections = admission.rejections;
  DispatchRunPolicy policy;
  policy.fuse = limits.fusionEnabled;
  policy.maxMembers = limits.maxOpsCap;
  // Always computed, including for a single-member range (first == last):
  // see rangeVisibleOutputs' own header comment for why a one-op range's
  // real visible set, not an always-empty placeholder, is the one rule.
  policy.visibleOutputs = [&](int runFirst, int runLast) {
    return rangeVisibleOutputs(slots, first + runFirst, first + runLast, totalSlots, externalInputs,
                               numExternalInputs, compileSlots, totalOutputSlots, requestedOutputSlotIndices,
                               numRequestedOutputs);
  };
  policy.beforePlan = [&](const std::vector<kernelspec::RowDispatch>& members, const std::vector<LongType>& visible,
                          int runFirst, int runLast, int next) -> std::string {
    const std::string chainRejection = tritonRangeRejection(members, visible);
    if (!chainRejection.empty()) {
      DSP_DIAG(FUSION, "TritonSegmentPlanner: range [%d-%d] does not extend to slot %d: %s", first + runFirst,
               first + runLast, first + next, chainRejection.c_str());
      return chainRejection;
    }
    // The same engine-keyed range admission the planner applies
    // (laneSegmentAdmission / admitRangeOnRegisteredLane,
    // RowDispatchBackend.cpp) on exactly this candidate extension, right
    // before accepting it -- a working-set or profitability rejection on
    // the combined range must stop greedy growth at this exact boundary,
    // not just gate the whole segment after the fact.
    const std::string rangeRejection =
        kernelspec::admitRangeOnRegisteredLane(kernelspec::kEngineTriton, members, visible).text();
    if (!rangeRejection.empty())
      DSP_DIAG(FUSION, "TritonSegmentPlanner: range [%d-%d] does not extend to slot %d: %s", first + runFirst,
               first + runLast, first + next, rangeRejection.c_str());
    return rangeRejection;
  };
  policy.afterPlan = [&](const std::vector<kernelspec::RowDispatch>& members, const std::vector<LongType>&,
                         const kernelspec::DispatchRangePlan& plan, int runFirst, int runLast,
                         int next) -> std::string {
    // Always checked -- this is not an optional "GPU-only" extra. Skipping
    // it on a target that never had it (see the header comment) is
    // exactly the aliasing correctness gap this planner closes.
    const std::string hazard =
        rangeStorageHazard(plan, externalInputs, numExternalInputs, compileSlots, totalOutputSlots, target);
    if (!hazard.empty()) {
      DSP_DIAG(FUSION, "TritonSegmentPlanner: range [%d-%d] does not extend to slot %d: %s", first + runFirst,
               first + runLast, first + next, hazard.c_str());
      return hazard;
    }
    if (limits.fusionScoring) {
      const double score = kernelspec::scoreDispatchRange(members, plan);
      if (score < limits.fusionMinScore) {
        DSP_DIAG(FUSION, "TritonSegmentPlanner: range [%d-%d] does not extend to slot %d (score=%.2f < min=%.2f)",
                 first + runFirst, first + runLast, first + next, score, limits.fusionMinScore);
        return "fusion score " + std::to_string(score) + " is below the minimum " +
               std::to_string(limits.fusionMinScore);
      }
    }
    return "";
  };
  // Steps are built as each run is final, so the native-stretch diagnostics
  // interleave with the chaining ones in sweep order.
  policy.emitted = [&](const DispatchRun& run) {
    TritonPlannedStep step;
    step.first = first + run.first;
    step.last = first + run.last;
    if (!run.compiled) {
      step.native = true;
      for (int n = step.first; n <= step.last; ++n) {
        CompilationAuditEntry entry;
        entry.slotIndex = n;
        entry.opName = slots[n].ident.opName;
        entry.wasCompiled = false;
        entry.isNativeHandled = true;
        entry.reason = rejections[static_cast<size_t>(n - first)];
        step.nativeAudit.push_back(std::move(entry));
      }
      DSP_DIAG(COMPILE, "TritonSegmentPlanner: slots [%d-%d] run natively: %s", step.first, step.last,
               rejections[static_cast<size_t>(run.first)].c_str());
    } else {
      step.native = false;
      step.range.first = step.first;
      step.range.last = step.last;
      step.range.members = run.members;
      for (int n = step.first; n <= step.last; ++n) step.range.memberSlots.push_back(n);
      step.range.visibleOutputs = run.visible;
    }
    steps.push_back(std::move(step));
  };
  planDispatchRuns(admission.dispatches, rejections, policy);
  return steps;
}

std::string resolveSegmentCompileDevice(const NativeSlot* slots, int firstSlot, TritonPlanningTarget& target,
                                        int& compileDevice) {
  const int requestedDeviceId = (firstSlot >= 0) ? slots[firstSlot].targetDeviceId : -1;
  return target.resolveCompileDevice(requestedDeviceId, compileDevice);
}

std::string rebaseScratchAndBindRuntimeState(const std::vector<kernelspec::RowDispatch>& members, int scratchBase,
                                             size_t rangeScratchCount, std::vector<TritonKernelArg>& args,
                                             std::vector<int>& stateMembers,
                                             const kernelspec::DispatchKernel* rangeKernel,
                                             bool* hasRangeShapeTable) {
  stateMembers.clear();
  if (hasRangeShapeTable != nullptr) *hasRangeShapeTable = false;
  std::vector<std::vector<bool>> bound(members.size());
  for (size_t m = 0; m < members.size(); ++m) bound[m].assign(members[m].runtimeState.size(), false);
  std::vector<bool> memberRead(members.size(), false);
  size_t stateArguments = 0;
  size_t rangeTableArguments = 0;
  for (TritonKernelArg& argument : args) {
    if (argument.isScratch()) {
      if (argument.scratchIndex < 0 || static_cast<size_t>(argument.scratchIndex) >= rangeScratchCount)
        return "scratch argument " + std::to_string(argument.scratchIndex) + " is outside its range's " +
               std::to_string(rangeScratchCount) + " scratch buffer(s)";
      argument.scratchIndex += scratchBase;
    }
    if (!argument.isRuntimeState()) continue;
    if (argument.rangeShapeTable) {
      ++rangeTableArguments;
      if (rangeTableArguments > 1) return "stage binds more than one range SHAPE_TABLE argument";
      if (rangeKernel == nullptr || rangeKernel->shapeTableInput < 0 ||
          static_cast<size_t>(rangeKernel->shapeTableInput) >= rangeKernel->inputs.size())
        return "range SHAPE_TABLE argument has no central range kernel table descriptor";
      const auto& tableOperand = rangeKernel->inputs[static_cast<size_t>(rangeKernel->shapeTableInput)];
      if (argument.dtype != tableOperand.type || argument.shape != tableOperand.shape ||
          argument.strides != tableOperand.strides)
        return "range SHAPE_TABLE argument storage/layout differs from the central descriptor";
      continue;
    }
    // emitTritonStages names each argument's (member, state) from the dispatch
    // kernel's runtimeStateSources; never infer it from dtype/name/position.
    if (argument.runtimeMember < 0 || static_cast<size_t>(argument.runtimeMember) >= members.size())
      return "runtime-state argument names member " + std::to_string(argument.runtimeMember) +
             " outside its range's " + std::to_string(members.size());
    const size_t member = static_cast<size_t>(argument.runtimeMember);
    const auto& states = members[member].runtimeState;
    if (argument.runtimeStateIndex < 0 || static_cast<size_t>(argument.runtimeStateIndex) >= states.size())
      return "runtime-state argument ordinal is outside the central descriptor";
    const size_t index = static_cast<size_t>(argument.runtimeStateIndex);
    if (bound[member][index])
      return "runtime-state operand " + std::to_string(index) + " of range member " + std::to_string(member) +
             " is bound twice";
    bound[member][index] = true;
    memberRead[member] = true;
    ++stateArguments;
    const auto& state = states[index];
    if (argument.dtype != state.type || argument.shape != state.shape || argument.strides != state.strides)
      return "runtime-state argument storage/layout differs from the central descriptor";
  }
  const bool hasRangeTable = rangeTableArguments == 1;
  size_t declared = 0;
  for (const auto& member : members) {
    for (size_t s = 0; s < member.runtimeState.size(); ++s) {
      if (hasRangeTable &&
          kernelspec::runtimeStateContent(member, s) == kernelspec::RuntimeStateContent::SHAPE_TABLE)
        continue;
      ++declared;
    }
  }
  if (stateArguments != declared) return "runtime-state argument count differs from the central dispatch kernel ABI";
  if (hasRangeShapeTable != nullptr) *hasRangeShapeTable = hasRangeTable;
  for (size_t m = 0; m < members.size(); ++m)
    if (memberRead[m]) stateMembers.push_back(static_cast<int>(m));
  return {};
}

// ─── Segment admission ────────────────────────────────────────────────────
//
// See the header. Both Triton backends admit slot by slot again at compile
// time (dispatchAndAdmitSlots) and plan the compiled and native ranges from
// that (planCompileSegment), so this answer never stands in for a compile-time
// admission: it only says the segment is one the backend can build.

std::string tritonMixedSegmentRejection(GraphBackend& backend, const GraphBackendRequest& request,
                                        NativeSlot* slots, int start, int end) {
  if (start >= end || request.explicitSegmentOverride) {
    return backend.laneSegmentRejection(request, slots, start, end, request.totalSlots);
  }
  // Every member on the device profile of slots[start], as the central range
  // admission requires (laneSegmentAdmission): one segment runs on one device.
  kernelspec::DeviceProfile profile;
  std::string why = backend.slotDeviceProfile(request, slots, start, profile);
  if (!why.empty()) return why;
  const int startDevice = slots[start].targetDeviceId;
  for (int s = start + 1; s <= end; ++s) {
    if (slots[s].targetDeviceId == startDevice) continue;
    kernelspec::DeviceProfile member;
    why = backend.slotDeviceProfile(request, slots, s, member);
    if (!why.empty()) return why;
    if (member.ordinal != profile.ordinal || member.profileKey() != profile.profileKey()) {
      return "the range spans different device profiles";
    }
  }
  std::string firstRejection;
  for (int s = start; s <= end; ++s) {
    const std::string slotWhy = backend.laneSlotRejection(request, slots, s);
    if (slotWhy.empty()) return "";
    if (firstRejection.empty()) firstRejection = "slot " + std::to_string(s) + ": " + slotWhy;
  }
  return "the lane admits no slot in [" + std::to_string(start) + "-" + std::to_string(end) +
         "] (first: " + firstRejection + ")";
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
