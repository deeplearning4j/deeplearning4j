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
// TritonSegmentPlanner: the one target-neutral segment-planning body shared
// by TritonGraphBackend::compileSegment (CUDA/HIP/Level-Zero,
// TritonGraphBackend_compile.cu) and TritonCpuGraphBackend::obtainProgram
// (host CPU, TritonCpuGraphBackend.cpp). Covers everything compileSegment
// does before it reaches a target's own compile/load primitive: computing
// which slot outputs a chained range exposes outside itself
// (rangeVisibleOutputs), detecting whether a chained range's stored outputs
// would alias another output or an input it does not own
// (rangeStorageHazard), the one central dispatch + admission decision per
// slot (dispatchAndAdmitSlots), the greedy range-chaining sweep that groups
// a segment's slots into native stretches and admitted Triton ranges
// (planCompileSegment), resolving the segment's compile-device ordinal from
// the slot the same way for every target (resolveSegmentCompileDevice), and
// rebasing a compiled range's SCRATCH argument indices while binding its
// RUNTIME_STATE arguments (rebaseScratchAndBindRuntimeState).
//
// What stays behind the TritonPlanningTarget primitive boundary, per target
// (and therefore NOT in this file): device/stream selection and binding,
// the actual compile-to-binary/JIT and module load, the launch-workspace
// allocation and launch itself, and the device pointer vs. host pointer an
// array's storage is read through. No op is named, classified or emitted
// here, and nothing in this file issues a CUDA/HIP/Level-Zero driver call.
//

#ifndef LIBND4J_GRAPH_GPU_TRITONSEGMENTPLANNER_H
#define LIBND4J_GRAPH_GPU_TRITONSEGMENTPLANNER_H

#include <config.h>

#if HAVE_TRITON

#include <graph/GraphBackend.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/gpu/TritonIRBuilder_types.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/RowDispatch.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace graph {

// ─── Target primitive hook ────────────────────────────────────────────────

// The target-specific primitives the planner needs while it stays target-
// neutral. Every method here is the exact seam TritonGraphBackend_compile.cu
// and TritonCpuGraphBackend.cpp already reach a different implementation of
// today, named as one hook instead of an #ifdef/file split.
struct TritonPlanningTarget {
  virtual ~TritonPlanningTarget() = default;

  // Resolves and binds the physical/host device this segment compiles
  // against, from `requestedDeviceId` (the segment's first slot's own
  // NativeSlot::targetDeviceId; -1 when the slot is unplaced/"auto"). Sets
  // `resolvedDeviceId` on success. Empty on success, otherwise why the
  // request cannot be honored (e.g. an out-of-range ordinal) -- a target
  // must reject an impossible ordinal, never silently clamp it to its own
  // hardware default.
  virtual std::string resolveCompileDevice(int requestedDeviceId, int& resolvedDeviceId) = 0;

  // The address this target's compiled kernels actually read `buffer`
  // through: a CUDA/HIP/Level-Zero device pointer, or the host pointer on
  // triton-cpu. Used only by rangeStorageHazard to compare addresses for
  // aliasing -- the returned value is never dereferenced by the planner.
  virtual void* storagePointer(DataBuffer* buffer) const = 0;

  // Admits (or structurally rejects) `dispatch`'s RUNTIME_STATE operand, if
  // it has one, at the same fail-fast point for every target: right after
  // central admission accepts the slot onto Triton's lane, before it can be
  // chained into a range. A target whose binding can only be resolved once
  // its stage is emitted (triton-cpu, see TritonCpuGraphBackend.cpp's
  // rebaseScratchAndBindRuntimeState call site) returns success here
  // unconditionally and performs its real validation later, against the
  // emitted stage's own argument list -- this hook only closes the
  // admission-time gap; it does not force an early bind a target's memory
  // model cannot support.
  virtual std::string admitRuntimeState(const kernelspec::RowDispatch& dispatch, int slotIndex) = 0;
};

// ─── rangeVisibleOutputs: one rule ─────────────────────────────────────────

// The member outputs of slots [first, last] a reader outside the range
// sees: a slot outside the range consumes them, the caller requested them,
// or no slot inside the range consumes them (a terminal value -- nothing
// inside the chain reads it, so it is either a real graph output or a later
// consumer reached only through wiring this range never inspects; either
// way a chained range must not silently drop it) -- unless the plan elided it
// (ADR-0141, kernelspec::liveSlotOutputElided over the bound arrays): an
// elided output has no consumer and no requester by construction and no lane
// writes it. Every other member output is an internal edge the chained range
// forwards without storing. Always computed for every range, including a
// single-member one, where `first == last` makes the result "every output that
// slot produces and the plan did not elide".
std::vector<LongType> rangeVisibleOutputs(const NativeSlot* slots, int first, int last, int totalSlots,
                                          NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                                          int totalOutputSlots, const int* requested, int numRequested);

// ─── Storage-aliasing hazard check ─────────────────────────────────────────

// A chained range runs every member's loads and stores in one kernel, so a
// stored output may not share storage with another stored output, nor with
// an argument input some program still reads elsewhere. A MAP chain (no
// producer) reading and storing one dense span with one layout is exempt:
// element i belongs to the same program for both accesses. Empty when the
// range's storage is independent. `target.storagePointer()` supplies the
// one target-specific piece (which memory space an array's storage is
// compared in); the span/overlap math is otherwise target-neutral.
std::string rangeStorageHazard(const kernelspec::DispatchRangePlan& plan, NDArray** externalInputs,
                               int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                               TritonPlanningTarget& target,
                               const std::vector<kernelspec::RowDispatch>* members = nullptr);

// ─── Step 1: central dispatch + admission per slot ─────────────────────────

struct TritonDispatchAdmission {
  std::vector<kernelspec::RowDispatch> dispatches;
  std::vector<std::string> rejections;  // empty: slot admitted onto Triton's lane
};

// One central dispatch (dispatchLaneSlot, LaneSegmentAdmission.h) and admission
// decision (tritonRangeRejection + kernelspec::admitRangeOnRegisteredLane) per slot
// in [first, last], followed by target.admitRuntimeState() for every slot
// whose admission succeeded. The dispatch describes each slot from `request` and the
// live `compileSlots` / `externalInputs`, as central admission does: a keyed external
// operand takes the request's recorded values before its array's host copy, which may
// no longer be current once DSP has frozen. `out` is sized (last - first + 1)
// and indexed by slot - first. Returns empty on success. Returns non-empty with
// `admittedFailure` set to true only when an already-admitted slot's
// runtime-state operand cannot be bound: ADR-0141 requires the caller treat
// that as a hard segment failure (throw), never a native fallback, exactly
// as it already does for its own post-admission compile failures.
std::string dispatchAndAdmitSlots(const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                                  NativeSlot* slots, int first, int last, int totalSlots, NDArray** compileSlots,
                                  int totalOutputSlots, NDArray** externalInputs, int numExternalInputs,
                                  TritonPlanningTarget& target, bool& admittedFailure, TritonDispatchAdmission& out);

// ─── Step 2: range chaining ─────────────────────────────────────────────────

// One admitted, consecutive-slot range the dispatcher chained (or a single
// admitted slot): first/last are absolute slot indices, members/memberSlots
// are parallel, visibleOutputs is rangeVisibleOutputs(first, last).
struct TritonCompileRange {
  int first = 0;
  int last = 0;
  std::vector<kernelspec::RowDispatch> members;
  std::vector<int> memberSlots;
  std::vector<LongType> visibleOutputs;
};

// One step of compileSegment's forward sweep over [first, last]: either a
// native stretch (every member's admission was rejected) or one chained,
// admitted Triton range.
struct TritonPlannedStep {
  bool native = false;
  int first = 0;
  int last = 0;
  TritonCompileRange range;                       // valid when !native
  std::vector<CompilationAuditEntry> nativeAudit;  // valid when native
};

// Bounds and knobs the chaining sweep applies uniformly to every target,
// resolved by the caller from the segment's DeviceProfile and Environment
// before calling planCompileSegment: `maxOpsCap` is device.maxFusedOps (or
// the ND4J_TRITON_MAX_SUBSEGMENT_OPS env override when set), `fusionEnabled`
// is env.tritonSectionFusion(), `fusionScoring`/`fusionMinScore` are
// env.tritonFusionScoring()/tritonFusionMinScore().
struct TritonRangeChainLimits {
  int maxOpsCap = 0;
  bool fusionEnabled = true;
  bool fusionScoring = false;
  double fusionMinScore = 0.0;
};

// The forward sweep over [first, last]: groups native stretches and
// greedily chains admitted slots into ranges while the next candidate slot
// keeps the dispatcher chaining it (tritonRangeRejection), the planner's own
// range admission agrees (kernelspec::admitRangeOnRegisteredLane), the
// chained range's storage is independent (rangeStorageHazard, always
// checked -- not an optional "GPU-only" extra; this closes the gap where
// triton-cpu's own range extension previously ran no aliasing check at
// all), and -- when `limits.fusionScoring` is set -- the range's fusion
// score meets `limits.fusionMinScore`. One copy of
// TritonGraphBackend_compile.cu's Step 2 / TritonCpuGraphBackend.cpp's
// obtainProgram range-chaining loop.
std::vector<TritonPlannedStep> planCompileSegment(NativeSlot* slots, int first, int last, int totalSlots,
                                                  const int* requestedOutputSlotIndices, int numRequestedOutputs,
                                                  NDArray** externalInputs, int numExternalInputs,
                                                  NDArray** compileSlots, int totalOutputSlots,
                                                  const TritonDispatchAdmission& admission,
                                                  const TritonRangeChainLimits& limits, TritonPlanningTarget& target);

// ─── Device ordinal resolution ─────────────────────────────────────────────

// Reads the segment's compile-device ordinal the same way for every target
// -- the segment's first slot's own NativeSlot::targetDeviceId (-1 when
// unplaced) -- then resolves/binds it through target.resolveCompileDevice().
// No target may substitute a literal ordinal of its own; a target with
// exactly one device (triton-cpu) still validates the requested ordinal
// through its own primitive rather than ignoring it.
std::string resolveSegmentCompileDevice(const NativeSlot* slots, int firstSlot, TritonPlanningTarget& target,
                                        int& compileDevice);

// ─── Scratch rebasing + runtime-state argument binding ────────────────────

// Rebases `args`' SCRATCH argument indices by `scratchBase` (the running
// total of scratch buffers earlier ranges in this segment already
// contributed) and validates every RUNTIME_STATE argument against the range
// member it names (TritonKernelArg::runtimeMember / runtimeStateIndex, set by
// emitTritonStages from DispatchKernel::runtimeStateSources): the operand
// exists, matches its central storage/layout, is bound once, and every
// member's operands are all bound (a stage takes every kernel input). A
// stateful draw is never chained (tritonRangeRejection). Mutates `args` in
// place. `stateMembers` receives, in member order, the range members whose
// RUNTIME_STATE the stage reads (empty when none). Returns empty on success,
// otherwise why the range cannot bind --
// an admitted range's build failure, which the caller must throw rather
// than treat as a native fallback (ADR-0141). A SCRATCH argument whose raw
// index lies outside the range's own `rangeScratchCount` buffers is rejected
// before rebasing: rebased, it would look in-bounds for the segment and
// address another range's scratch on every target.
std::string rebaseScratchAndBindRuntimeState(const std::vector<kernelspec::RowDispatch>& members, int scratchBase,
                                             size_t rangeScratchCount, std::vector<TritonKernelArg>& args,
                                             std::vector<int>& stateMembers,
                                             const kernelspec::DispatchKernel* rangeKernel = nullptr,
                                             bool* hasRangeShapeTable = nullptr);

// ─── Segment admission ────────────────────────────────────────────────────

// The segmentRejection answer of a Triton backend (TritonGraphBackend and
// TritonCpuGraphBackend). planCompileSegment builds a mixed segment: admitted
// slots chain into compiled ranges and every other slot runs natively between
// them as an ordered range, so a multi-slot range a Triton backend can own is
// not "one kernel". It is admitted when its members share one device profile
// (`backend.slotDeviceProfile`) and the central dispatcher admits at least one
// of them (`backend.laneSlotRejection`). A single slot and a pinned range
// (request.explicitSegmentOverride: a routing pin may exclude native, so no
// native step may run inside it) keep the central one-kernel answer
// (laneSegmentRejection). request.capabilityOnly only skips profitability
// floors, which laneSlotRejection reads from the same request. Empty when
// admitted, otherwise why not.
std::string tritonMixedSegmentRejection(GraphBackend& backend, const GraphBackendRequest& request,
                                        NativeSlot* slots, int start, int end);

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
#endif  // LIBND4J_GRAPH_GPU_TRITONSEGMENTPLANNER_H
