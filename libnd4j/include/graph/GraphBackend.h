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

#ifndef LIBND4J_GRAPH_BACKEND_H
#define LIBND4J_GRAPH_BACKEND_H

#include <array/NDArray.h>
#include <graph/GraphCompilationPolicy.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <system/common.h>

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace sd {
class NDArray;
namespace graph {

// Forward declarations — avoid circular include with NativeDynamicShapePlan.h
struct NativeSlot;
struct GraphSegment;
enum class GraphExecutionMode : int;

// GraphCompilationPolicy: graph/GraphCompilationPolicy.h.

/**
 * Backend-neutral request used by the DSP resolver.
 *
 * A backend owns the policy for deciding whether it can satisfy a requested
 * execution mode. NativeDynamicShapePlan only supplies the request and a
 * catalog of compiled backend implementations.
 */
struct GraphBackendRequest {
  GraphExecutionMode executionMode;
  bool runtimeCompilationAllowed = true;
  std::string runtimeArtifactDirectory;
  // Application-owned DSP disk-cache root. Backends create device/ABI-specific
  // subdirectories; callers clear this root only after retiring live plans.
  std::string deviceCompilationCacheDirectory;
  // Content-addressed model identity mixed into every persistent artifact key.
  std::string deviceCompilationCacheModelKey;
  // Explicit offline bundle-generation destination (see
  // GraphCompilationPolicy::artifactOutputDirectory). Empty for ordinary plans.
  std::string artifactOutputDirectory{};

  // Optional external-input shape-info table, filled in by the plan at every
  // resolver call site where it already holds live-recorded data (execute()'s
  // auto-seal, precompilePlan's explicit freeze, per-segment compile
  // dispatch). Admission predicates that need to resolve an external input's
  // real dtype/shape -- not just its static wiring -- read this instead of
  // declining whenever an operand traces back to an external input.
  //
  // This MUST NOT be raw NDArray pointers: NativeDynamicShapePlan's own
  // external-input arrays are caller-owned and only guaranteed live during the
  // execute() call that recorded them (see lastExternalInputs_'s contract in
  // NativeDynamicShapePlan.h). Admission can run between executes (frozen
  // multi-plan switch, resegmentForFreeze), so the request instead carries
  // pointers into NativeDynamicShapePlan::lastExternalInputRecords_[i].shapeInfo
  // -- an owned copy that stays valid independent of the caller's array
  // lifetime. Entry i is nullptr when that record is empty (no array was ever
  // bound at that index, or nothing has been recorded yet).
  //
  // Internal (slot-to-slot) operands are intentionally NOT threaded through
  // this request at all: slots[s].shapeCache.cachedOutputShapes already
  // covers them and is safe between executes (constant-cache shape infos, not
  // NDArray-owned), so admission reads that directly rather than through a
  // live outputSlots_ array -- which the plan may release or recycle between
  // executes.
  //
  // Defaults to null/0: a backend seeing numExternalInputShapeInfos==0 must
  // treat that as "no live data recorded yet" (e.g. buildSegments() running
  // before any execute()), not as "zero external inputs exist".
  const LongType* const* externalInputShapeInfos = nullptr;
  int numExternalInputShapeInfos = 0;
  // Parallel to externalInputShapeInfos: the recorded element offset of each external input
  // (NativeDynamicShapePlan::lastExternalInputOffsets_), so admission without live arrays sees
  // the same view offset that compile-time description reads from the live NDArray.
  const LongType* externalInputOffsets = nullptr;
  // Parallel to externalInputShapeInfos: the recorded elements of each keyed external
  // input (a graph constant, or an external shape control whose values are part of the
  // segment identity), owned by NativeDynamicShapePlan::lastExternalInputRecords_ like
  // the shape infos. describeLaneSlot (dispatch/LaneSegmentAdmission.h) describes such
  // an input with them before it reads any array, in central admission and in every
  // compile that describes through it (NVRTC, PTX, Triton). Count -1 (or null tables): no
  // values recorded, and the input keeps the description describeSlot built.
  const double* const* externalInputValues = nullptr;
  const LongType* externalInputValueCounts = nullptr;

  // Optional live output-slot table for per-segment admission during an active
  // executeSegmentWithGraphBackend call after upstream segments have synced
  // cross-segment shape-value controls to host. Null between executes so
  // buildSegments() / resegmentForFreeze() never dereference recycled buffers.
  NDArray* const* liveOutputSlots = nullptr;
  int numLiveOutputSlots = 0;

  // The plan's slot count, filled by the plan wherever it builds a request.
  // Central admission (kernelLaneSlotRejection / kernelLaneSegmentRejection)
  // resolves internal producers through slots[0, totalSlots) and decides a
  // range's published outputs from the consumers past it. 0: not filled, so
  // admission reads only slots up to the one admitted and a range publishes
  // every output.
  int totalSlots = 0;
  // The plan's requested outputs (flat output-slot indices,
  // NativeDynamicShapePlan::requestedOutputSlotIndices_), borrowed for the
  // request's lifetime: a range member output among them is published even
  // when no later slot reads it. Filled with totalSlots.
  const int* requestedOutputSlotIndices = nullptr;
  int numRequestedOutputs = 0;

  // True exactly for requests that resolve, compile or execute a segment pinned by
  // NativeDynamicShapePlan::setSegmentBackendOverride; every such request is built by
  // NativeDynamicShapePlan::makeSegmentGraphBackendRequest(seg), which derives this from the
  // segment's backendOverride, so the override's own validation and every later admission of
  // that segment agree. segmentGraphBackendCandidates() has already narrowed the candidate list
  // to the named backend, but the candidate list reaching backend->canResolveSegment() in
  // GraphBackendResolver::resolveSegment carries no indication of this, so the field is read
  // directly (there is no GraphExecutionMode the override is pinned to). A pinned segment's
  // rejection is terminal: no resolver tier absorbs it. A pin also sets capabilityOnly.
  bool explicitSegmentOverride = false;
  // Admission answers on capability alone: profitability floors (minimum fused op count,
  // anchor-op requirements) are skipped. Floors pick a winner among competing backends when a
  // segment is placed; they are not facts about what a backend can run. Set for a pinned
  // segment (there is no competitor to lose to) and for buildSegments' range-lead question:
  // partitioning draws boundaries where a backend's capability changes. A floor there would
  // hide every one-slot range from a floored lane, so its chains would split at each slot and
  // it would never lead one. Placement and lowering of an unpinned segment leave this false.
  bool capabilityOnly = false;

  GraphCompilationPolicy compilationPolicy() const {
    return {runtimeCompilationAllowed, runtimeArtifactDirectory,
            artifactOutputDirectory};
  }
};

/**
 * Backend-owned hints consumed by the generic plan lifecycle.
 *
 * These are optimization and preparation requirements, not backend selection.
 * NativeDynamicShapePlan applies the same mechanics regardless of which backend
 * supplied the policy.
 */
enum class GraphBackendArtifactKind : uint8_t {
  UNSPECIFIED = 0,
  DIRECT_COMPILED = 1,
  BACKEND_REPLAY_HANDLE = 2,
  PLATFORM_REPLAY_REQUIRED = 3,
};

/**
 * The extents and strides a segment's compiled artifact BAKES (ADR-0194; rulings 952fb945, 62cfec07):
 * which cross-segment input axes the emitted text holds as literals -- the axis's extent (kExtent),
 * its stride (kStride), or both -- rather than reading at run time from the runtime shape table,
 * which carries both (RuntimeShapeTable.h). The plan's range-based segment key mixes the live value
 * of every baked extent of a DYNAMIC axis and of every baked stride, so an artifact is never served
 * for an extent or a stride layout it did not bake. Indices are the segment's cross inputs in
 * computeSegmentShapeKey's order, then the axis.
 *
 * kExtent records everything the emitted text specializes from the extent, not only the literal
 * value: divisibility, vector width, alignment, tile fit, unrolled trip counts. An axis whose
 * extent class is anything but {0, 1, >1} counts as baked, and so does any axis the audit is unsure
 * of. kStride records a stride the text holds (a CPU MLIR memref type bakes its strides).
 *
 * A record should cover every axis of each argument's rank. An entry it omits -- an input past its
 * rows, an axis past its row -- counts as baked (unrecordedBaked), so a short row never silently
 * un-bakes an axis.
 *
 * every() -- every extent AND every stride -- is the conservative declaration every backend gives
 * until its emitted-text audit proves a smaller set; a compile result with no record is every().
 * none() is a segment with no compiled artifact, the one declaration whose unrecorded entries bake
 * nothing. The set only shrinks with proof, toward empty as programs read their extents and strides
 * from the runtime shape table; it never omits what the text bakes.
 */
struct BakedExtentDeclaration {
  static constexpr uint8_t kExtent = 1;
  static constexpr uint8_t kStride = 2;

  // True: every extent and every stride is baked (every()).
  bool everyExtent = true;
  // When !everyExtent: baked[input][axis], a kExtent | kStride mask.
  std::vector<std::vector<uint8_t>> baked;
  // When !everyExtent: whether an (input, axis) with no entry in `baked` is baked. True for a
  // record (when unsure, baked); false only for none().
  bool unrecordedBaked = true;

  static BakedExtentDeclaration every() { return BakedExtentDeclaration{}; }
  static BakedExtentDeclaration none() {
    BakedExtentDeclaration declaration;
    declaration.everyExtent = false;
    declaration.unrecordedBaked = false;
    return declaration;
  }
  // Whether the artifact bakes input `input`'s extent along `axis`.
  bool bakes(size_t input, size_t axis) const { return bakesAll(input, axis, kExtent); }
  // Whether the artifact bakes input `input`'s stride along `axis`.
  bool bakesStride(size_t input, size_t axis) const { return bakesAll(input, axis, kStride); }

 private:
  bool bakesAll(size_t input, size_t axis, uint8_t bits) const {
    if (everyExtent) return true;
    if (input >= baked.size() || axis >= baked[input].size()) return unrecordedBaked;
    return (baked[input][axis] & bits) == bits;
  }
};

struct GraphBackendPlanningPolicy {
  bool requiresShapePrePass = false;
  bool requiresSuccessfulShapePrePass = false;
  bool precompileBeforeFirstExecution = false;
  bool allowsShapeOnlyWarmup = false;
  // Keep every segment on the functional slot path until the complete plan has
  // produced values and frozen its shapes. Backends that calibrate fixed operand
  // metadata use the later plan compilation phase to lower exactly once.
  bool deferCompilationUntilPlanFreeze = false;
  // Explicitly authorizes one precommit functional warmup to produce values
  // required by calibration. This is not fallback: the segment remains
  // provisionally owned until compile/audit succeeds, and post-commit failures
  // remain terminal. A backend must opt in rather than inheriting raw warmup
  // from deferCompilationUntilPlanFreeze alone.
  bool requiresPrecommitFunctionalWarmup = false;
  // Split generic DSP segments where no backend admits the range, or where the
  // backend lowering would select for it (the first admitted) changes. Backends
  // own the capability predicates; the plan owns the partitioning mechanics.
  bool requiresCapabilityPartitioning = false;
  // The request must never escape to top-level slot execution when no backend
  // admits a numeric range. Mixed native ranges remain backend-owned; this gate
  // rejects only unresolved plan segments.
  bool requiresCompleteLowering = false;
  // The lowered artifact must be wrapped in a platform replay handle before the
  // plan may enter replay steady state. This is a backend property, not a CPU/GPU
  // distinction; direct graph runtimes leave it false.
  bool requiresPlatformReplayHandle = false;
  // A single captured artifact cannot order live host work between its kernels.
  // Backends without an ordered mixed-unit lifecycle require device-capture-safe
  // segment boundaries; the plan retains host work as an explicit native unit.
  bool requiresCaptureSafeNativeRanges = false;
  GraphBackendArtifactKind artifactKind =
      GraphBackendArtifactKind::UNSPECIFIED;
  // True when successful backend execution leaves every framework output slot
  // in the lowered range materialized and valid. Backends that intentionally
  // keep island-internal values private validate only their published boundary
  // tensors and set this false.
  bool materializesAllFrameworkSlots = true;
  // Split matrix-multiply/attention ranges from neighboring elementwise ranges.
  // The backend requests the topology; the plan owns the generic split mechanics.
  bool separateMatrixMultiplySegments = false;
  int preferredMaxSegmentOps = 0;  // zero means no backend-specific bound
  // The backend can admit a segment containing a data-dependent output extent
  // (OP_TRAIT_DYNAMIC_OUTPUT_SIZE, e.g. where_np/NonZero) and report the real
  // output shape back to the plan after execution, via the DynamicOutputResizer
  // passed into executeSegment(). This is a backend CAPABILITY, independent of
  // CUDA-graph capturability: NativeSlot::isCapturable() must never be relaxed
  // by this flag (a dynamic-extent segment can never be captured/replayed; it
  // stays a compiled-lane island and replay treats it as a gap). It only widens
  // NativeSlot::isCompilerBackendEligible() admission for compile-only modes.
  // See ADR-0144. The lane's registration states the same fact for central
  // admission (kernelspec::LaneTableTraits::dataDependentExtents); the two must
  // agree.
  bool supportsDataDependentExtents = false;
  // The backend lowers every admitted slot to its own device kernel that reads
  // live axes/sizes on the device, so no slot's CPU/CUDA helper body ever runs
  // for a segment it owns (a per-slot lowering recorder such as Vulkan's). A
  // helper's host readback (OP_TRAIT_HOST_READBACK) therefore does not shape
  // the plan's topology: the plan uses compiler topology for such a lane, never
  // pre-splits its ranges for a raw device recorder, and does not widen the
  // lane-program capture topology a JIT lane needs. The backend's own record
  // path decides support and fails closed.
  bool lowersEverySlotOnDevice = false;
  // The backend partitions every segment it lowers into fused ranges against
  // the plan's live slot storage: a candidate range whose stored output shares
  // storage with another stored output, or with an input the range still reads,
  // is cut there (rangeStorageHazard, dispatch/LaneSegmentAdmission.h), and a
  // slot outside every fused range runs as its own ordered unit. Storage the
  // plan shares between slots before the segment is lowered (first-pass buffer
  // coloring) therefore never meets inside one program, so until lowering the
  // plan orders storage reuse per step instead of per segment. A backend that
  // lowers an admitted segment as one program leaves this false.
  bool partitionsRangesByLiveStorage = false;
};

/**
 * Callback the generic plan injects into executeSegment() so a backend that
 * sets GraphBackendPlanningPolicy::supportsDataDependentExtents can resize or
 * reallocate a dynamic-output slot's NDArray using the plan's own ownership
 * bookkeeping (planOwnedArrays_ / deferredSlotDeletes_ / snapshot invalidation).
 *
 * Backends must NEVER new/delete outputSlots[] entries directly: a raw delete
 * leaves a ghost pointer in the plan's ownership table and corrupts the heap
 * the next time an allocator reuses that chunk (see the DYNAMIC_OUTPUT_REWIDEN
 * comment in NativeDynamicShapePlan_slotexec.cpp, step 3). This interface is
 * the only backend-safe path to resize such a slot; it shares the exact same
 * widen-in-place-if-capacity-fits-else-reallocate logic the native slot-by-slot
 * path already uses for runtime-sized outputs, so compiled-lane execution and
 * native execution of the same op never diverge in ownership semantics.
 */
class DynamicOutputResizer {
 public:
  virtual ~DynamicOutputResizer() = default;

  /**
   * Resize (zero-copy, if the existing DataBuffer has capacity) or reallocate
   * (fresh DataBuffer) outputSlots[slotIdx] so its logical shape matches
   * newShapeInfo exactly. Returns the (possibly new) NDArray* with a buffer
   * ready to receive shape::length(newShapeInfo) elements; the caller (the
   * backend) is responsible for populating that buffer. Never returns
   * nullptr; fails closed via DSP_THROW on an unrecoverable condition (no
   * fallback, no silent truncation).
   */
  virtual NDArray* resizeDynamicOutputSlot(int slotIdx,
                                           const LongType* newShapeInfo) = 0;
};

/**
 * Backend-owned controls consumed by the generic execution lifecycle.
 *
 * The plan applies these mechanics without knowing which backend requested
 * them. Backend-specific environment switches and diagnostics must be
 * translated into this contract by the backend implementation.
 */
struct GraphBackendExecutionPolicy {
  // Execute the plan through the portable slot path without dispatching
  // compiled backend artifacts. Intended for backend verification/debug modes.
  bool bypassCompiledExecution = false;
  // Permit the platform replay layer to wrap and replay lowered artifacts.
  bool allowPlatformGraphReplay = false;
  // Route through the full execution path so compiled results can be verified.
  bool verifyCompiledExecution = false;
};

/**
 * Backend-neutral result for immutable inputs required before lowering.
 *
 * Structural admission answers whether a backend understands a segment. This
 * separate gate answers whether the deployment supplied every finalized input
 * needed to compile it (for example calibrated quantization metadata). A
 * missing prerequisite is terminal: trying another backend or functional
 * replay would silently change the requested deployment contract.
 */
struct GraphBackendCompilationReadiness {
  bool ready = true;
  std::string reason;

  static GraphBackendCompilationReadiness blocked(std::string message) {
    GraphBackendCompilationReadiness result;
    result.ready = false;
    result.reason = std::move(message);
    return result;
  }
};

/**
 * Backend-agnostic compilation audit entry.
 * Tracks whether each op in a segment was compiled by the graph backend
 * or silently skipped. Skipped ops produce stale outputs on graph replay.
 */
struct CompilationAuditEntry {
  int slotIndex = -1;
  std::string opName;
  bool wasCompiled = false;    // true if backend compiled this op via its graph API
  bool isNativeHandled = false; // true if backend will execute this op natively (not an error)
  std::string reason;          // why it was skipped (e.g., "unmappable op kind")
  // Number of register-pressure cut points a backend marked on this slot's
  // own real emitted node graph before compiling it (0 if the backend has
  // no such concept, or if that graph fit the backend's vector-register
  // budget without needing any cuts). Currently populated only by
  // OpenVinoGraphBackend, for every central dispatch it emits (see
  // markOpenVinoRegisterPressureCuts / emitOpenVinoDispatch in
  // OpenVinoKernelExprLane.cpp); every other
  // backend leaves this at the default 0.
  int registerPressureCuts = 0;
};

/**
 * The central per-slot admission of a lowering backend (kernelspec/
 * RowDispatch.h): describeSlot(device, slots, slotIndex, ...) ->
 * dispatchSlot -> admitDispatch on `engine`'s registered KernelLane tables.
 * Empty iff the lane translates every primitive the slot's central row
 * program reaches on `device`; otherwise why the slot runs native. Defined
 * in kernelspec/impl/RowDispatch.cpp. Admission reads only the plan's shape
 * records (request.externalInputShapeInfos, producers' shape caches), never
 * a live array.
 */
SD_LIB_EXPORT std::string kernelLaneSlotRejection(const char* engine, const kernelspec::DeviceProfile& device,
                                                  const GraphBackendRequest& request, NativeSlot* slots,
                                                  int slotIndex);

/**
 * The same central admission for the contiguous range [start, end] as ONE
 * kernel: every slot admitted alone, then the dispatcher's range plan
 * (planDispatchRange: internal edges, chainability) and admitDispatchRange.
 * Slots whose outputs a later slot in (end, totalSlots) reads, and every
 * plan output, are the range's outputs; the rest are internal edges. With
 * totalSlots 0 the consumers past the range are unknown: every member output
 * is published and the range has no internal edges. Empty iff the lane
 * compiles the range as one kernel.
 */
SD_LIB_EXPORT std::string kernelLaneSegmentRejection(const char* engine, const kernelspec::DeviceProfile& device,
                                                     const GraphBackendRequest& request, NativeSlot* slots,
                                                     int start, int end, int totalSlots);

/**
 * Abstract graph backend interface for hardware-specific graph APIs.
 *
 * Graph compiler and recorder backends follow the same pattern:
 * 1. Detect fusible segments in the plan
 * 2. Compile the segment into a hardware-specific graph
 * 3. Execute the compiled graph
 *
 * Backend resolution is data-driven:
 * - isResolvable() declares whether this implementation accepts a request
 * - canResolveSegment() validates the concrete slot range
 * - compileSegment() lowers that accepted range into backend-specific form
 * - executeSegment() dispatches the lowered artifact
 *
 * NativeDynamicShapePlan owns only the generic filtering/cascade lifecycle.
 */
class SD_LIB_EXPORT GraphBackend {
 public:
  virtual ~GraphBackend() = default;

  using NativeSlotExecutor = std::function<Status(int startSlot, int endSlot)>;

  /**
   * Check if this backend is available at runtime.
   */
  virtual bool isAvailable() const = 0;

  /**
   * Request-level capability gate. Implementations opt into execution modes;
   * the shared resolver contains no backend-specific mode switch.
   */
  virtual bool isResolvable(const GraphBackendRequest& request) const {
    (void)request;
    return false;
  }

  /**
   * Higher values are attempted first when more than one backend resolves the
   * same request. Equal priorities retain catalog registration order.
   */
  virtual int resolutionPriority(const GraphBackendRequest& request) const {
    (void)request;
    return 0;
  }

  /**
   * Return backend-owned lifecycle hints for this request. The plan applies
   * these through one backend-neutral preparation and segmentation path.
   */
  virtual GraphBackendPlanningPolicy planningPolicy(
      const GraphBackendRequest& request) const {
    (void)request;
    return {};
  }

  /**
   * The extents and strides this backend's artifact for `segment` bakes (BakedExtentDeclaration),
   * indexed by the segment's cross inputs. crossInputBindings[i] is cross input i's plan binding id
   * in the ArgMapping::sourceIndex encoding (an external input -(index + 1), an output slot its
   * index), so a backend can map its artifact's record onto the cross inputs
   * (CanonicalBindingLayout.h bakedExtentsOnto). The default is every extent and stride: a backend
   * narrows it only for what its emitted-text audit proves it reads at run time, so the plan's key
   * never lets an artifact serve an extent or a stride it baked.
   */
  virtual BakedExtentDeclaration bakedExtents(const GraphSegment& segment,
                                              const std::vector<int>& crossInputBindings) const {
    (void)segment;
    (void)crossInputBindings;
    return BakedExtentDeclaration::every();
  }

  /**
   * Return backend-owned runtime controls for this request. The shared plan
   * never reads backend-specific environment flags directly.
   */
  virtual GraphBackendExecutionPolicy executionPolicy(
      const GraphBackendRequest& request) const {
    (void)request;
    return {};
  }

  /**
   * Validate immutable compilation prerequisites after structural admission
   * and before compileSegment(). The default keeps existing backends ready.
   */
  virtual GraphBackendCompilationReadiness compilationReadiness(
      const GraphBackendRequest& request, NativeSlot* slots, int start,
      int end) const {
    (void)request;
    (void)slots;
    (void)start;
    (void)end;
    return {};
  }

  /**
   * Check if a contiguous range of slots can be lowered by this backend.
   * Existing implementations express this through canFuseSegment(); the
   * resolver-facing name keeps selection semantics independent of graph API.
   */
  virtual bool canResolveSegment(NativeSlot* slots, int start, int end) {
    return canFuseSegment(slots, start, end);
  }

  virtual bool canResolveSegment(const GraphBackendRequest& request,
                                 NativeSlot* slots, int start, int end) {
    if (kernelLaneEngine() != nullptr) return laneSegmentRejection(request, slots, start, end, request.totalSlots).empty();
    return canResolveSegment(slots, start, end);
  }

  /**
   * Backend-owned operation capability used by the shared segment partitioner.
   * The default reuses single-slot segment admission. Backends whose segment
   * admission also includes profitability constraints override this method so
   * operation validity remains distinct from segment profitability.
   */
  virtual bool canResolveSlot(const GraphBackendRequest& request,
                              NativeSlot* slots, int slotIndex) {
    if (kernelLaneEngine() != nullptr) return laneSlotRejection(request, slots, slotIndex).empty();
    return canResolveSegment(request, slots, slotIndex, slotIndex);
  }

  /**
   * Request-free range admission (legacy callers without a request). A
   * lowering lane answers from the central dispatcher over an
   * execution-mode-free request; a backend that is not a KernelSpec lane
   * overrides this (no lane and no override admits nothing).
   */
  virtual bool canFuseSegment(NativeSlot* slots, int start, int end) {
    if (kernelLaneEngine() != nullptr) {
      // totalSlots 0: the consumers past the range are unknown, so every
      // member output is published and the range has no internal edges.
      GraphBackendRequest request{};
      return laneSegmentRejection(request, slots, start, end, 0).empty();
    }
    return false;
  }

  /**
   * The kernelspec::kEngineXxx lane whose registered KernelLane tables
   * (kernelspec::registerLaneTables) answer this backend's per-slot
   * admission. A lowering backend returns its engine and deletes its own
   * canResolveSlot / slotRejection overrides: the defaults then answer from
   * the central dispatcher (kernelLaneSlotRejection). nullptr: the backend
   * is not a KernelSpec lowering lane (its own canResolveSegment decides).
   */
  virtual const char* kernelLaneEngine() const { return nullptr; }

  /**
   * The capability profile of the device the plan layer placed slots[slotIndex]
   * on (slot.targetDeviceId; placement itself stays in the plan layer): empty
   * when `profile` is set, otherwise why there is none, which admission
   * reports as the slot's rejection. The default is the profile the backend
   * registered for that device (kernelspec::registerDeviceProfile at its
   * device enumeration; kernelspec::findDeviceProfile). A backend that
   * registered no profile for the device admits nothing there -- there is no
   * unrestricted stand-in. Defined in kernelspec/impl/RowDispatch.cpp.
   */
  virtual std::string slotDeviceProfile(const GraphBackendRequest& request, NativeSlot* slots, int slotIndex,
                                        kernelspec::DeviceProfile& profile) const;

  /**
   * The central admission of slots[slotIndex] on this lane's device:
   * slotDeviceProfile, then kernelLaneSlotRejection. Defined in
   * kernelspec/impl/RowDispatch.cpp.
   */
  std::string laneSlotRejection(const GraphBackendRequest& request, NativeSlot* slots, int slotIndex) const;

  /**
   * The central admission of [start, end] as one kernel on the device of
   * slots[start] (every member must be placed on that device):
   * slotDeviceProfile, then kernelLaneSegmentRejection. totalSlots 0 means
   * the consumers past the range are unknown: every member output is then
   * published and the range has no internal edges. Defined in
   * kernelspec/impl/RowDispatch.cpp.
   */
  std::string laneSegmentRejection(const GraphBackendRequest& request, NativeSlot* slots, int start, int end,
                                   int totalSlots) const;

  /**
   * Why canResolveSlot(request, slots, slotIndex) declines the operation;
   * empty when it admits. A lowering lane (kernelLaneEngine() set) answers
   * from the central dispatcher.
   */
  virtual std::string slotRejection(const GraphBackendRequest& request,
                                    NativeSlot* slots, int slotIndex) {
    if (kernelLaneEngine() != nullptr) return laneSlotRejection(request, slots, slotIndex);
    if (canResolveSlot(request, slots, slotIndex)) return "";
    return "declines slot " + std::to_string(slotIndex);
  }

  /**
   * Why canResolveSegment(request, slots, start, end) declines the range;
   * empty when it admits: the first slot's slotRejection, or the range as a
   * whole when every slot in it resolves alone.
   */
  virtual std::string segmentRejection(const GraphBackendRequest& request,
                                       NativeSlot* slots, int start, int end) {
    // A lowering lane's range admission names its own reason (a member, the
    // published outputs, profitability); report it instead of a summary.
    if (kernelLaneEngine() != nullptr) return laneSegmentRejection(request, slots, start, end, request.totalSlots);
    if (canResolveSegment(request, slots, start, end)) return "";
    for (int si = start; si <= end; ++si) {
      std::string reason = slotRejection(request, slots, si);
      if (!reason.empty()) return reason;
    }
    return "declines slots " + std::to_string(start) + "-" + std::to_string(end) +
           " as one range, though each resolves alone";
  }

  /**
   * Optional native-range executor used by mixed lowered/native segments.
   * Backends that do not need it inherit the no-op implementation.
   */
  virtual void setNativeSlotExecutor(NativeSlotExecutor executor) {
    (void)executor;
  }
  virtual void clearNativeSlotExecutor() {}

  /**
   * Compile a graph segment into backend-specific graph representation.
   * Returns true on success.
   *
   * @param seg The segment to compile
   * @param slots All slots in the plan
   * @param externalInputs External input arrays (constants, variables, placeholders)
   * @param numExternalInputs Count of external inputs
   * @param outputSlots The plan's output slot array (intermediate results)
   * @param totalOutputSlots Total number of output slots
   * @param shapeKey Shape signature for cache invalidation
   */
  virtual bool compileSegment(GraphSegment& seg, NativeSlot* slots,
                              NDArray** externalInputs, int numExternalInputs,
                              NDArray** outputSlots, int totalOutputSlots,
                              LongType shapeKey,
                              int totalSlots = 0,
                              int* requestedOutputSlotIndices = nullptr,
                              int numRequestedOutputs = 0) = 0;

  virtual bool compileSegment(const GraphBackendRequest& request,
                              GraphSegment& seg, NativeSlot* slots,
                              NDArray** externalInputs, int numExternalInputs,
                              NDArray** outputSlots, int totalOutputSlots,
                              LongType shapeKey, int totalSlots,
                              int* requestedOutputSlotIndices,
                              int numRequestedOutputs) {
    (void)request;
    return compileSegment(seg, slots, externalInputs, numExternalInputs,
                          outputSlots, totalOutputSlots, shapeKey, totalSlots,
                          requestedOutputSlotIndices, numRequestedOutputs);
  }

  /**
   * Prepare runtime resources on the actual platform capture stream BEFORE
   * capture begins. The stream uses executeSegment's pointer-to-handle ABI.
   * This must not execute the segment or change its semantic/admission policy.
   * Backends without stream-local capture resources need no preparation.
   */
  virtual void prepareSegmentForCapture(GraphSegment& seg, void* stream) {
    (void)seg;
    (void)stream;
  }

  /**
   * Execute a previously compiled segment.
   *
   * @param seg The compiled segment
   * @param slots All slots in the plan
   * @param externalInputs External input arrays
   * @param numExternalInputs Count of external inputs
   * @param outputSlots The plan's output slot array (written by execution)
   * @param totalOutputSlots Total number of output slots
   * @param stream Backend-specific execution stream (nullptr for CPU)
   *
   * Status contract: BAD_GRAPH is reserved for rejection before any backend
   * work starts. Once execution begins, failures must use another status so the
   * resolver cannot retry a different backend after partial execution.
   */
  virtual Status executeSegment(GraphSegment& seg, NativeSlot* slots,
                                NDArray** externalInputs, int numExternalInputs,
                                NDArray** outputSlots, int totalOutputSlots,
                                void* stream) = 0;

  virtual Status executeSegment(const GraphBackendRequest& request,
                                GraphSegment& seg, NativeSlot* slots,
                                NDArray** externalInputs, int numExternalInputs,
                                NDArray** outputSlots, int totalOutputSlots,
                                void* stream) {
    (void)request;
    return executeSegment(seg, slots, externalInputs, numExternalInputs,
                          outputSlots, totalOutputSlots, stream);
  }

  /**
   * Overload carrying the DynamicOutputResizer callback. Only backends that
   * set GraphBackendPlanningPolicy::supportsDataDependentExtents and are
   * admitted over a range containing a data-dependent output extent receive a
   * non-null resizer; every other backend's existing override (the two
   * overloads above) keeps running unmodified because this one defaults to
   * forwarding to the request-based overload and ignoring the resizer.
   */
  virtual Status executeSegment(const GraphBackendRequest& request,
                                GraphSegment& seg, NativeSlot* slots,
                                NDArray** externalInputs, int numExternalInputs,
                                NDArray** outputSlots, int totalOutputSlots,
                                void* stream,
                                DynamicOutputResizer* dynamicOutputResizer) {
    (void)dynamicOutputResizer;
    return executeSegment(request, seg, slots, externalInputs, numExternalInputs,
                          outputSlots, totalOutputSlots, stream);
  }

  /**
   * Invalidate all cached compiled graphs (e.g., on shape change).
   */
  virtual void invalidateCache() = 0;

  /**
   * Evict compiled state keyed on these live GraphSegment instances, before
   * the plan destroys them and their addresses become reusable. Only a
   * backend whose cache keys on segment identity (Triton, NVRTC, PTX)
   * overrides this; content-keyed caches keep the no-op.
   */
  virtual void invalidateCacheForSegments(const std::vector<const GraphSegment*>& segmentInstances) {
    (void)segmentInstances;
  }

  /**
   * Get the backend name for diagnostics.
   */
  virtual const char* name() const = 0;

  /**
   * Get the compilation audit for the most recent compileSegment() call.
   * Each entry shows whether a slot was compiled by the backend or skipped.
   * Skipped ops will produce stale outputs on graph replay.
   */
  virtual std::vector<CompilationAuditEntry> getLastCompilationAudit() const = 0;
};

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_BACKEND_H
