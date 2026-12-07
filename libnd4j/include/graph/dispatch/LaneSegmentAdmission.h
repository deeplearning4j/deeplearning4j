/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
// The central range admission of a KernelSpec lowering lane, with what it
// decided from. GraphBackend::laneSegmentRejection is this function's
// `rejection`, so a caller that needs the admitted members (a compiler binding
// its arguments, an exporter naming the artifact's rows) reads the same
// decision the planner made, never a second admission.

#ifndef LIBND4J_KERNELSPEC_LANE_SEGMENT_ADMISSION_H
#define LIBND4J_KERNELSPEC_LANE_SEGMENT_ADMISSION_H

#include <array/NDArray.h>
#include <graph/GraphBackend.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/RowDispatch.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace sd {
namespace graph {

struct LaneSegmentAdmission {
  // Empty iff the lane admits [start, end] as one kernel on `device`.
  std::string rejection;
  // The device profile of slots[start] (every member resolved to it). Set
  // once the profile lookup succeeded, even when a later step rejects.
  kernelspec::DeviceProfile device;
  // One dispatchLaneSlot dispatch per member, in slot order, as far as
  // admission reached (all of them when `rejection` is empty).
  std::vector<kernelspec::RowDispatch> members;
  // The SlotOperand ids the range publishes, exactly as admission passed them
  // to admitRangeOnRegisteredLane (requested outputs, later-slot inputs; every
  // member output when the consumers are unknown).
  std::vector<LongType> published;

  bool admitted() const { return rejection.empty(); }
};

// GraphBackend::laneSegmentRejection(request, slots, start, end, totalSlots)
// with its inputs and decision: bounds, the per-member device profile check,
// then kernelLaneSegmentRejection. Defined in dispatch/impl/RowDispatchBackend.cpp,
// which implements laneSegmentRejection as this function's `rejection`.
SD_LIB_EXPORT LaneSegmentAdmission laneSegmentAdmission(const GraphBackend& backend,
                                                        const GraphBackendRequest& request, NativeSlot* slots,
                                                        int start, int end, int totalSlots);

// The same range admission on `engine`'s registered tables for a given
// `device` (kernelLaneSegmentRejection's inputs), with no backend: a host
// exporting artifacts for a device it does not have admits on that device's
// profile (kernelspec::artifactExportProfiles) exactly as the device will.
SD_LIB_EXPORT LaneSegmentAdmission laneSegmentAdmission(const char* engine, const kernelspec::DeviceProfile& device,
                                                        const GraphBackendRequest& request, NativeSlot* slots,
                                                        int start, int end, int totalSlots);

// ─── The one description of a plan slot ─────────────────────────────────────

// The descriptor of slots[slotIndex] that central admission (laneSegmentAdmission,
// laneDispatchRuns, kernelLaneSlotRejection) and the lane compiles that describe a
// slot again -- jitDispatchSegment (NVRTC, PTX) and TritonSegmentPlanner.h's
// dispatchAndAdmitSlots (Triton on CUDA and on CPU) -- all read, so a slot a lane
// admitted is described the same way when the lane builds it (ADR-0141: admission ==
// build). `outputSlots` / `externalInputs` are the live arrays a compile holds;
// admission passes none and reads only the request's shape records and the
// producers' cached shapes.
//
// A keyed external operand (a graph constant, or an external shape control) takes
// its values from the plan's record of the call -- GraphBackendRequest::
// externalInputValues / externalInputValueCounts, written by
// NativeDynamicShapePlan::recordExternalInputs at execute entry while the caller's
// host copy was current (the values of an external shape control are also what
// computeSegmentShapeKey hashes into a capturable segment's identity) -- whenever
// the request holds a record for it, with or without live arrays. A live array's
// host copy is not necessarily current once DSP has frozen and staged the call's
// inputs, so describing the operand from it at compile gave a different
// description than admission had. An operand the request holds no usable record
// for -- a request with no value table (a direct compile outside plan lowering, e.g.
// KernelPrimitiveLaneProbe), an array recordExternalInputs did not record (not
// host-current, over its element bound, a string), or a record whose element count is
// not the operand's -- stays as describeSlot describes it: pending without arrays,
// the live host-current values with them.
//
// A plan whose admission was made before those records existed is provisional
// (NativeDynamicShapePlan::segmentsAdmittedWithoutSources_):
// resolveProvisionalAdmissionIfNeeded, called from execute() and precompilePlan()
// after recordExternalInputs and the shape pre-pass, re-resolves it once both exist,
// and throws when the flag is still set after the plan has compiled or is replaying.
SD_LIB_EXPORT kernelspec::SlotDescriptor describeLaneSlot(const kernelspec::DeviceProfile& device,
                                                          const GraphBackendRequest& request, NativeSlot* slots,
                                                          int slotIndex, int totalSlots,
                                                          NDArray** outputSlots = nullptr, int totalOutputSlots = 0,
                                                          NDArray** externalInputs = nullptr,
                                                          int numExternalInputs = 0);

// kernelspec::dispatchSlot over describeLaneSlot: the one dispatch of a plan
// slot, for admission and compile alike.
SD_LIB_EXPORT kernelspec::RowDispatch dispatchLaneSlot(const kernelspec::DeviceProfile& device,
                                                       const GraphBackendRequest& request, NativeSlot* slots,
                                                       int slotIndex, int totalSlots, NDArray** outputSlots = nullptr,
                                                       int totalOutputSlots = 0, NDArray** externalInputs = nullptr,
                                                       int numExternalInputs = 0);

// ─── The one member admission of a plan slot ────────────────────────────────

// kernelspec::admitMemberOnLane for `member` (the dispatch of `slot`), then -- for a member admitted as a native
// region -- whether that region can be built for `slot` (nativeSlotRegionRejection, NativeSlotRegion.h): a
// control-flow slot has no op to run, an op the region cannot construct is not one, and a slot that draws from the
// context RandomGenerator (OP_TRAIT_STATEFUL after NativeSlot::resolveArgumentGatedRandomState) needs a lane whose own
// registration binds the live generator into the region at execution
// (LaneTableTraits::bindsNativeRegionRandomGenerator, read off `entry`, never an engine-name list). An unbuildable
// region is a CARRIED_REGION decline naming why, with `nativeRegion` false. The segment planner asks this of every
// slot it places on a lane (admitLaneRange, kernelLaneSlotRejection, laneDispatchRuns, the typed-verdict report in
// NativeDynamicShapePlan_segments.cpp) and the coverage census asks it of each cell's call slot
// (KernelLaneCoverage.cpp, ADR-0201 Decision 7.9): one question, one function. `supplied`, when given, receives the
// supplied primitive of a member admitted as a native region.
SD_LIB_EXPORT kernelspec::RouteVerdict admitSlotMemberOnLane(const kernelspec::RegisteredLaneTables& entry,
                                                             const kernelspec::RowDispatch& member,
                                                             const NativeSlot& slot, bool* nativeRegion = nullptr,
                                                             std::string* supplied = nullptr);

// admitSlotMemberOnLane on `engine`'s registered tables; an unregistered engine answers so.
SD_LIB_EXPORT kernelspec::RouteVerdict admitSlotMemberOnRegisteredLane(const std::string& engine,
                                                                       const kernelspec::RowDispatch& member,
                                                                       const NativeSlot& slot,
                                                                       bool* nativeRegion = nullptr);

// ─── Storage aliasing of one fused range ────────────────────────────────────

// Where a lane's compiled programs address a DataBuffer's bytes. `space`
// names the address space two spans are compared in (spans in different
// spaces never alias); `base` is the byte address of the buffer's element 0
// inside it. A device-pointer lane (Triton on CUDA/HIP/Level Zero, the host
// pointer on triton-cpu) answers one shared space and that pointer; a lane
// that binds every DataBuffer as its own device buffer (Vulkan's per-buffer
// binding) answers the DataBuffer itself and 0.
struct StorageOrigin {
  const void* space = nullptr;
  intptr_t base = 0;
};

// False when the lane addresses no storage for `buffer` (nothing to compare).
using StorageOriginOf = std::function<bool(DataBuffer* buffer, StorageOrigin& origin)>;

// A fused range runs every member's loads and stores as one program, so a
// stored output may not share storage with another stored output, nor with
// an argument input the program still reads. A MAP/cast chain (no producer)
// reading and storing one dense span with one layout is exempt ONLY when every
// member is a pure non-folding MAP or logical shape-preserving cast over the
// output space and every read of that input is an identity-aligned read at
// shift 0 (element i belongs to the same invocation for both accesses -- never
// reverse, color-space cross-channel reads, roll, transpose, or single-member
// non-MAP programs). When `members` is passed, that per-member proof is
// checked directly. Empty when the range's storage is independent, otherwise
// which operands collide. `originOf` is the one lane-specific piece; the span
// and overlap math is shared, and an unresolvable reach answers the widest
// span so it always reports a hazard.
SD_LIB_EXPORT std::string rangeStorageHazard(const kernelspec::DispatchRangePlan& plan, NDArray** externalInputs,
                                             int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                                             const StorageOriginOf& originOf,
                                             const std::vector<kernelspec::RowDispatch>* members = nullptr);

// The origin of a lane whose programs address host memory: one shared space,
// the buffer's host pointer. The fused-kernel ABI lanes (CPU-MLIR, Hexagon)
// bind every argument as a memref over NDArray::buffer() (graph/FusedKernelAbi.h),
// so two DataBuffers over one host allocation alias there too.
SD_LIB_EXPORT StorageOriginOf hostStorageOrigin();

// rangeStorageHazard over a range whose members are slots[startSlot...], plus
// the one lane-local pair the plan alone cannot show (INC-c276a78132c0): a
// resolved view member (slotRecordsDeviceWork false -- a view producer such as
// permute/reshape, or a forward identity alias) whose stored output is the
// plan's view of the member's own DATA argument (one allocation at `originOf`,
// same dtype and operand type). Its copy stores every element at the address it
// read it from, with the value it read, so that output is exempt from its input
// pairs whatever the two layouts are (rangeStorageHazard's exemption needs one
// layout, which a view never has). Stored outputs are still checked against each
// other with no exemption, and every other output keeps every pair.
SD_LIB_EXPORT std::string resolvedViewRangeStorageHazard(const kernelspec::DispatchRangePlan& plan, NativeSlot* slots,
                                                         int startSlot, NDArray** externalInputs,
                                                         int numExternalInputs, NDArray** outputSlots,
                                                         int totalOutputSlots, const StorageOriginOf& originOf,
                                                         const std::vector<kernelspec::RowDispatch>* members = nullptr);

// ─── Greedy partition into fused runs ───────────────────────────────────────

// One step of planDispatchRuns over a dispatch list: a stretch of members
// every one of which was refused on its own (`compiled` false), or one
// admitted run of consecutive members the lane compiles together (a single
// member when the next one would not extend it). `first`/`last` index the
// dispatch list; `members` and `visible` are set for a compiled run.
struct DispatchRun {
  int first = 0;
  int last = -1;
  bool compiled = false;
  std::vector<kernelspec::RowDispatch> members;
  std::vector<LongType> visible;
  // Why the run did not take the next member (empty when it reached the
  // list's end or a refused member).
  std::string stopReason;
};

// The lane's answers while the partition grows a run from `first` through
// `last` to `next`. Every hook is optional.
struct DispatchRunPolicy {
  // Whether runs grow at all.
  bool fuse = true;
  // The most members one run may hold; <= 0 is no ceiling (the
  // DeviceProfile::maxFusedOps convention).
  int maxMembers = 0;
  // The ids the range [first, last] publishes to readers outside it.
  std::function<std::vector<LongType>(int first, int last)> visibleOutputs;
  // Asked before the candidate is planned (lane chaining rules, the central
  // range admission): non-empty stops the run at `last`.
  std::function<std::string(const std::vector<kernelspec::RowDispatch>& members,
                            const std::vector<LongType>& visible, int first, int last, int next)>
      beforePlan;
  // Asked with the candidate's plan (storage hazards, scoring, device
  // binding limits): non-empty stops the run at `last`.
  std::function<std::string(const std::vector<kernelspec::RowDispatch>& members,
                            const std::vector<LongType>& visible, const kernelspec::DispatchRangePlan& plan,
                            int first, int last, int next)>
      afterPlan;
  // Called once per run, in order, as soon as the run is final.
  std::function<void(const DispatchRun& run)> emitted;
};

// The one greedy partition every fusing lane shares: consecutive refused
// members (`rejections[i]` non-empty) form one uncompiled run; from each
// admitted member a run takes the next admitted member while the size
// ceiling, beforePlan, the central planDispatchRange and afterPlan all agree,
// and stops at the first refusal. `rejections` parallels `dispatches`.
SD_LIB_EXPORT std::vector<DispatchRun> planDispatchRuns(const std::vector<kernelspec::RowDispatch>& dispatches,
                                                        const std::vector<std::string>& rejections,
                                                        const DispatchRunPolicy& policy);

// One run of laneDispatchRuns over plan slots [first, last]. `admission` is
// admitted exactly when the lane fuses the run as one program (two or more
// members), and then holds what laneSegmentAdmission would hold for that
// range; otherwise its rejection says why the run stands alone (a member the
// lane refuses, or why the run did not extend), and its slots record one by
// one.
struct LaneDispatchRun {
  int first = 0;
  int last = -1;
  LaneSegmentAdmission admission;

  bool fused() const { return admission.admitted() && admission.members.size() >= 2; }
};

// The lane's own answer for a candidate fused range with its plan (storage
// hazards against the live arrays, device binding limits): non-empty refuses
// the range.
using LaneRangeCheck =
    std::function<std::string(const LaneSegmentAdmission& candidate, const kernelspec::DispatchRangePlan& plan)>;

// The fused runs a KernelSpec lowering lane records [start, end] as. The whole
// range first, exactly as laneSegmentAdmission admits it plus `check`; when
// that refuses, planDispatchRuns over the same members, each candidate
// admitted by the same central range admission (admitRangeOnRegisteredLane
// and the placement floor) plus `check`, at most device.maxFusedOps members
// per run. Every slot of [start, end] lies in exactly one run, in order.
SD_LIB_EXPORT std::vector<LaneDispatchRun> laneDispatchRuns(const char* engine,
                                                            const kernelspec::DeviceProfile& device,
                                                            const GraphBackendRequest& request, NativeSlot* slots,
                                                            int start, int end, int totalSlots,
                                                            const LaneRangeCheck& check);

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LANE_SEGMENT_ADMISSION_H
