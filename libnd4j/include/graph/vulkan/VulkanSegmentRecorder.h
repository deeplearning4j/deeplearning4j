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

#ifndef LIBND4J_VULKAN_SEGMENT_RECORDER_H
#define LIBND4J_VULKAN_SEGMENT_RECORDER_H

#include <graph/GraphBackend.h>
#include <system/common.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <graph/RandomGenerator.h>
#include <graph/kernelspec/IndexMovement.h>
#include <graph/dispatch/LaneSegmentAdmission.h>
#include <graph/kernelspec/LayoutContract.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/RuntimeStateStaging.h>
#include <graph/vulkan/VulkanHazardTracker.h>

namespace sd {
class DataBuffer;
class NDArray;
namespace graph {

struct VulkanSharedScratchEntry;

struct NativeSlot;
class VulkanExecutionStream;
class VulkanReplayHandle;
class VulkanDeviceContext;
struct VulkanResolvedPipeline;

/**
 * VulkanSegmentRecorder -- records slots as Vulkan compute dispatches.
 *
 * Owned by VulkanReplayHandle. A slot arrives as the central dispatcher's
 * kernelspec::SlotDescriptor (describeSlot / describeBoundSlot) and records
 * as one dispatch per stage of its RowDispatch (kernelspec::dispatchStages on
 * Vulkan's lane traits): each stage is one pipeline compiled from the
 * RowDispatch carrier (vulkanRowDispatchCarrier), which VulkanOpLowerings'
 * pass lowers through emitDispatchStage and Vulkan's lane tables. Descriptor
 * sets bind the VkBuffers owned by each operand's DataBuffer::special()
 * allocation; the recorder never creates host mirrors.
 *
 * Lifecycle:
 *   1. recordOp(described, slot, ...)   -- per slot, during capture
 *   2. refreshExternalInputBindings()   -- per replay, re-resolve live arrays
 *   3. prepareReplayInputs(stream)      -- upload operands and runtime state
 *   4. [handle->replay()]               -- enqueue Vulkan work
 *   5. markReplayOutputs()              -- device side authoritative; advance
 *                                          the bound generators
 *   6. destructor                       -- descriptor pools, recorder buffers
 *
 * replay() enqueues and returns; the stream proves completion. Host materialization
 * remains the normal DataBuffer::syncToPrimary responsibility. Successful execution
 * evidence is published by completion retirement, not submission.
 */
class SD_LIB_EXPORT VulkanSegmentRecorder {
 public:
  /**
   * @param handle  The VulkanReplayHandle that owns this recorder; outlives it.
   * @param compilationPolicy Artifact policy of the owning plan/session (or
   *                GraphCompilationPolicy::standaloneEagerOp()); always
   *                explicit so a precompiled-only owner never lowers MLIR.
   */
  VulkanSegmentRecorder(VulkanReplayHandle* handle,
                        GraphCompilationPolicy compilationPolicy);
  ~VulkanSegmentRecorder();

  VulkanSegmentRecorder(const VulkanSegmentRecorder&) = delete;
  VulkanSegmentRecorder& operator=(const VulkanSegmentRecorder&) = delete;

  /**
   * Re-attach to the handle that now owns this recorder. Only for
   * VulkanReplayHandle's destructor, which moves its in-flight command
   * buffer, workspace and this recorder into a retirement handle released by
   * the stream once the last replay completed: the destructor here (descriptor
   * pools, recorder buffers) must consult that handle, not the destroyed one.
   */
  void rebindHandle(VulkanReplayHandle* handle) { handle_ = handle; }

  // ── Recording ──────────────────────────────────────────────────────────────

  /**
   * The arrays a slot's plan sources resolve through (an external input
   * source reads externalInputs, a slot source reads outputSlots). An eager
   * invocation's are its own operands: external input i is input i and slot j
   * is output j.
   */
  struct HostGuardArrays {
    NDArray** externalInputs = nullptr;
    int numExternalInputs = 0;
    NDArray** outputSlots = nullptr;
    int numOutputSlots = 0;
  };

  /**
   * Record one slot: kernelspec::dispatchSlot of `described` (as the carrier
   * holds it, vulkanCarrierDescriptor), admitted on Vulkan's registered lane
   * tables, then one dispatch per stage.
   *
   * @param described The slot as the central dispatcher describes it on the
   *                  replay device (describeSlot for a plan slot,
   *                  describeBoundSlot for an eager one).
   * @param slot      The plan slot, for its wiring (binding refresh tags).
   * @param inputs    The slot's tensor inputs, in slot order.
   * @param outputs   The slot's outputs, in slot order.
   * @param randomState The actual slot generator, required ONLY for declared
   *                  GENERATOR content. Scalar-only STEP_SEED / GENERATED_OFFSET
   *                  bindings pass nullptr and never draw or advance state.
   * @param hostGuards nullptr when the caller's plan validates this call's
   *                  ADR-0145 runtime operand guards itself
   *                  (NativeDynamicShapePlan::checkExternalInputRuntimeGuardsForReplay);
   *                  otherwise the arrays the slot's sources resolve through,
   *                  from which the recorder validates them before recording
   *                  (see lastHostGuardFailure()).
   * @return false on any failure (see lastRecordFailureReason()); the caller
   *         destroys this recorder and aborts recording of the segment.
   */
  bool recordOp(const kernelspec::SlotDescriptor& described,
                const NativeSlot& slot,
                NDArray** inputs, int numIn,
                NDArray** outputs, int numOut,
                RandomGenerator* randomState,
                const HostGuardArrays* hostGuards = nullptr,
                int runtimeSlotIndex = -1);

  /**
   * Record one admitted range [startSlot, endSlot] as ONE fused program: the
   * same central admission the caller already formed (kernelspec::
   * laneSegmentAdmission, mirroring CpuIRBuilder::prepareSegment) is turned
   * into kernelspec::dispatchRangeStages() stages over the range's combined,
   * externally-visible argument boundary (graph::buildArgMappings /
   * graph::computeExternallyVisibleOutputSlots, the same boundary CPU/Hexagon
   * use), and one carrier (vulkanRowDispatchRangeCarrier) is compiled and
   * dispatched per stage -- never one dispatch per member. Internal
   * producer/consumer values between members of the range are never bound as
   * arguments; RowDispatchRangeToSpirv's emitDispatchRangeStage materializes
   * them exactly like a CPU-MLIR fused kernel's SSA values do.
   *
   * A stateful draw, or a member reading its extents from a SHAPE_TABLE, never
   * reaches here admitted: kernelspec::planDispatchRange keeps such a member
   * in its own dispatch, and `admission` is already the result of the shared
   * admission path that calls it (laneSegmentAdmission -> ... ->
   * planDispatchRange). A member's other RUNTIME_STATE operands are range
   * arguments (DispatchKernel::runtimeStateSources): each is staged into
   * recorder-owned storage, one RuntimeConsumer per member, exactly as
   * recordOp() stages a single dispatch's.
   *
   * @param admission   The admitted range (kernelspec::laneSegmentAdmission());
   *                    must satisfy admission.admitted().
   * @param slots       The plan's full slot array (for wiring boundaries).
   * @param startSlot,endSlot  The admitted range, inclusive.
   * @param totalSlots  Total slots in the plan.
   * @param externalInputs,numExternalInputs  The plan/eager call's external
   *                    input arrays (as recordOp()'s HostGuardArrays).
   * @param outputSlots,totalOutputSlots      The plan's output-slot arrays.
   * @return false on any failure (see lastRecordFailureReason()).
   */
  bool recordRange(const LaneSegmentAdmission& admission,
                   NativeSlot* slots, int startSlot, int endSlot, int totalSlots,
                   NDArray** externalInputs, int numExternalInputs,
                   NDArray** outputSlots, int totalOutputSlots,
                   RandomGenerator* randomState);

  // Current invocation values, supplied by the resolver. Its boolean argument
  // requests an actual generator ONLY for declared GENERATOR content. No
  // pointer to a slot, Context, IArgs array or callback survives the refresh.
  // When iArgsView/tArgsView counts are >= 0, refreshRuntimeStateBindings()
  // compares against the cached vectors directly with zero heap allocations
  // and copies only when values actually changed.
  struct RuntimeStateValues {
    std::vector<LongType> iArgs;
    // The slot's CURRENT tArgs: a BOUND_WORDS operand's (ADR-0194) words.
    std::vector<double> tArgs;
    const LongType* iArgsView = nullptr;
    int numIArgsView = -1;
    const double* tArgsView = nullptr;
    int numTArgsView = -1;
    RandomGenerator* generator = nullptr;
  };
  using RuntimeStateResolver = std::function<bool(int, bool, RuntimeStateValues&)>;
  bool refreshRuntimeStateBindings(const RuntimeStateResolver& resolve);
  /**
   * O(1) steady-state fast path: when this recorder has no RNG runtime
   * consumers, all staged runtime-state buffers were already uploaded cleanly,
   * and neither `slotsPtr` nor `runtimeValueGen` changed since the last full
   * refresh, marks runtime state reused for the upcoming prepareReplayInputs()
   * and returns true so the caller can skip scanning all runtime consumers.
   */
  bool reuseUnchangedRuntimeState(const void* slotsPtr, uint64_t runtimeValueGen);
  void noteRuntimeStateSource(const void* slotsPtr, uint64_t runtimeValueGen);

  /**
   * True when the most recent recordOp() failed because Vulkan's lane tables
   * do not translate the slot's program (or the slot has none): an admission
   * answer, which an eager caller reports as a validation failure rather than
   * a recording fault.
   */
  bool lastRecordAdmissionRejected() const { return lastRecordAdmissionRejected_; }

  // Auto uses descriptors while they fit. Preference also selects physical
  // addressing for smaller buffers (AOT qualification and backend tuning).
  static void setBufferAddressPreference(bool enabled);
  static bool bufferAddressPreference();

  /**
   * Re-resolve every binding tagged with a direct external-input origin
   * (OperandBinding::externalInputIndex >= 0) to the CURRENT caller-supplied
   * array, and every binding tagged with an intra-segment producer-slot
   * origin (OperandBinding::internalSourceSlotIndex >= 0) to the CURRENT
   * live outputSlots_[] entry, before prepareReplayInputs() validates/
   * rebinds them -- instead of trusting the DataBuffer* captured at
   * recordOp() time, which can dangle (a plan-cache checkout replayed after
   * the capturing owner closed; a view-producer output sharing a closed
   * caller array's DataBuffer). Bindings whose index is out of range or whose
   * current array/DataBuffer is null are left untouched (bindingStaleReason()
   * then reports staleness instead of dereferencing a dangling pointer).
   *
   * Also re-resolves every offsetTables_ entry's OperandOffsetSource the
   * same way, by its OWN externalInputIndex/internalSourceSlotIndex tag
   * (independent of the shared OperandBinding above, since one binding can
   * back more than one argument at different offsets) -- including output
   * arguments, which are now tagged with their own output-slot index so a
   * moving output view is refreshed every replay instead of staying at its
   * record-time offset.
   */
  void refreshExternalInputBindings(NDArray** externalInputs,
                                    int numExternalInputs,
                                    NDArray** internalSlotOutputs,
                                    int numInternalSlotOutputs);

  /**
   * The ADR-0145 runtime-guard violation that failed the most recent
   * recordOp() (its HostGuardArrays held a rejected operand value), or empty.
   * The caller reports it as this call's BAD_PARAMS, not a recording fault.
   */
  const std::string& lastHostGuardFailure() const { return lastHostGuardFailure_; }

  // ── Device actuality ──────────────────────────────────────────────────────

  /**
   * Upload every operand whose host value is newer, outputs included, and
   * stage every RUNTIME_STATE operand's words on the exact replay stream: the
   * UMA in-place write when the buffer is host-coherent and the previous
   * replay completed, otherwise a staged copy on the replay stream. Consumers
   * of one generator are staged in record order from a staged copy that
   * advances after each, so chained consumers see the generator as native
   * execution leaves it. Returns false if any frozen binding no longer
   * resolves to the VkBuffer captured in the descriptor set.
   */
  bool prepareReplayInputs(VulkanExecutionStream* stream);

  /**
   * Detail of the most recent prepareReplayInputs() failure (which operand's
   * binding went stale and why), or empty if the last call succeeded.
   */
  const std::string& lastPrepareReplayInputsFailureReason() const {
    return lastPrepareReplayInputsFailureReason_;
  }

  /**
   * True when the most recent failed prepareReplayInputs() call failed
   * because a frozen input's size (not just its device address) changed
   * since capture, or an in-place written input moved: the caller
   * invalidates this segment's captures and re-records instead of treating
   * the failure as unrecoverable.
   */
  bool needsRecaptureAfterFailedPrepare() const {
    return lastPrepareReplayInputsNeedsRecapture_;
  }

  /**
   * Cause of the most recent recordOp() failure (descriptor, admission,
   * operand binding, pipeline compilation with its MLIR diagnostics,
   * descriptor ABI or dispatch recording), prefixed with the op name, or
   * empty if that call succeeded.
   */
  const std::string& lastRecordFailureReason() const {
    return lastRecordFailureReason_;
  }
  const std::string& lastRecordedProgramArtifact() const { return lastRecordArtifact_; }

  /**
   * True when there is at least one output and every output is a non-null,
   * zero-length array: the slot has nothing to compute, which CUDA handles
   * with an early return (no kernel launch); recordOp() records it as a
   * deliberate no-op.
   */
  static bool allOutputsEmpty(NDArray** outputs, int numOut);

  /**
   * Number of recordOp() calls that recorded nothing on purpose (every
   * output empty, or a view whose output already aliases its input).
   * Callers that require a non-empty recording accept a zero-dispatch handle
   * when this is positive.
   */
  int deliberateNoOpCount() const { return deliberateNoOps_; }

  /**
   * Byte size of every rebind-by-copy (a drifted frozen input refreshed into
   * the captured VkBuffer) issued by the most recent prepareReplayInputs()
   * call, one entry per copy (NativeDynamicShapePlan::noteReboundCopy).
   */
  const std::vector<uint64_t>& lastPrepareReboundCopyBytes() const {
    return lastPrepareReboundCopyBytes_;
  }

  /**
   * Mark every segment-written DataBuffer device allocation authoritative
   * after successful enqueue (no eager device-to-host copy), then advance
   * bound generators in stream order (kernelspec::advanceRuntimeState).
   * This coherence bookkeeping is not a successful-execution receipt.
   */
  void markReplayOutputs();

  // Hand this callback to submitExternal AT the original submission. Only
  // that pending entry's successful completion may invoke it. Destruction
  // (rejection/discard/teardown) releases metadata, never marks execution.
  std::function<void()> replaySuccessCallback();

  /**
   * ADR-0144/G1: the scratchBindings_ index and byte offset of `slotIndex`'s
   * compaction-total count element (kernelspec::compactionTotalScratch),
   * recorded by recordOp when its dispatch is a compaction program --
   * mirrors TritonGraphBackend.h's compactionTotalScratch/
   * compactionTotalByteOffset fields, addressed into this recorder's own
   * scratchBindings_ instead of a per-kernel scratch vector. False when
   * `slotIndex` recorded no compaction program (not a compaction op, or its
   * CompactionTotalScratch was invalid).
   */
  bool compactionTotalScratchForSlot(int slotIndex, int& outScratchIndex, size_t& outByteOffset) const {
    auto it = compactionTotalScratchBySlot_.find(slotIndex);
    if (it == compactionTotalScratchBySlot_.end()) return false;
    outScratchIndex = it->second.first;
    outByteOffset = it->second.second;
    return true;
  }

  /**
   * The pool-resolvable device pointer (OperandBinding::specialToken, the
   * same opaque-but-pointer-arithmetic-capable token VulkanMemoryPool's own
   * copy primitives take directly, see resolveRecord()'s doc comment) and
   * allocated byte size of the scratch binding at `scratchIndex`
   * (allocateScratchBuffer), without exposing the private OperandBinding
   * type itself. False when `scratchIndex` is out of range.
   */
  bool scratchBindingAt(size_t scratchIndex, void*& outDeviceToken, size_t& outBytes) const;

  // ADR-0145: a data-dependent argument with a host-actual value is validated
  // from the host at record/refresh time; a device-resident one is checked by
  // the kernel that reads it, which claims the device's kernel status record
  // (DispatchKernel::statusRecordInput, bound by statusRecordBinding). True
  // once a recorded dispatch bound that record: its submitter publishes it
  // (execution/vulkan/LaunchContext.cpp) with no host wait.
  bool bindsKernelStatusRecord() const { return statusRecordBinding_.specialToken != nullptr; }

 private:
  // ── Per-operand binding record ─────────────────────────────────────────────
  struct OperandBinding {
    DataBuffer*  dataBuffer        = nullptr;
    void*        specialToken      = nullptr;
    // VulkanAllocRecord::generation captured alongside specialToken/buffer at
    // bind time. specialToken (a raw VA reservation) and buffer (a VkBuffer
    // handle) are both independently reusable once freed, so equality of
    // either alone cannot tell the recorded allocation from a later one that
    // reused the token or handle (ABA); bindingStaleReason() compares this
    // against the pool's CURRENT record.
    uint64_t     generation        = 0;
    VkBuffer     buffer            = VK_NULL_HANDLE;
    // The word-padded VkBuffer allocation extent the descriptor exposes.
    VkDeviceSize bytes             = 0;
    // Exact DataBuffer::getLenInBytes() at bind time: the logical length the
    // recorded kernel indexes. prepareReplayInputs() tells a same-shape
    // drifted input (rebind by copy) from a size change (recapture) by it.
    VkDeviceSize exactLenBytes     = 0;
    bool         readBeforeWrite   = false;
    bool         writtenBySegment  = false;
    // False when this scratch binding borrows a device-shared transient scratch
    // buffer kept alive via sharedScratchRefs_ rather than owned directly.
    bool         ownsAllocation    = true;
    // Index into the segment's externalInputs[] when this binding was created
    // from a direct external input (a negative wiring source, "-(source+1) ==
    // external index"); -1 otherwise. refreshExternalInputBindings() re-resolves
    // `dataBuffer` from the CURRENT externalInputs[] through it on every replay,
    // like CUDA graph replay resolves externalInputs[i] fresh on every call.
    int externalInputIndex = -1;
    // The producing slot output (a wiring source >= 0) of an input binding;
    // -1 otherwise. A view-producer's output may share a caller array's
    // DataBuffer object, destroyed with it between calls:
    // refreshExternalInputBindings() re-resolves `dataBuffer` from the live
    // outputSlots_[] through this index.
    int internalSourceSlotIndex = -1;
    // NOTE: this binding is interned PER DATABUFFER (findBinding() matches
    // on `array->dataBuffer()`), so more than one op ARGUMENT can legally
    // share one OperandBinding (e.g. Q/K/V views of one fused projection
    // buffer, or a KV-cache read at offset 0 and a write at row t in the
    // same stage). The element offset is therefore NOT stored here anymore
    // -- it is a per-ARGUMENT fact tracked by OperandOffsetSource below, one
    // instance per stage argument rather than one per interned buffer. See
    // ADR-0141 "Runtime operand offsets".
  };

  // A recorder-owned buffer whose bytes the host stages before every replay:
  // a RUNTIME_STATE operand's words, or a buffer-address table. The upload is
  // skipped while the resident bytes and allocation generation still match
  // (CUDA argTableGeneration analog).
  struct StagedBuffer {
    OperandBinding operand;
    std::vector<uint8_t> bytes;
    std::vector<uint8_t> uploadedBytes;
    uint64_t uploadedGeneration = 0;
    bool uploaded = false;
    bool dirty = true;
  };

  // One ARGUMENT OCCURRENCE's live element-offset source. Deliberately NOT
  // folded into OperandBinding: OperandBinding is interned PER DATABUFFER
  // (one VkBuffer per backing allocation, so descriptor binding is cheap to
  // reuse), but two different op ARGUMENTS can view the SAME DataBuffer at
  // DIFFERENT offsets in one stage -- Q/K/V slices of one fused projection
  // buffer, or a KV-cache read at offset 0 plus a write at row t -- and each
  // needs its OWN offset, not whichever one last overwrote a shared field.
  // An output-only argument also needs the same per-replay re-resolution an
  // input gets; previously only inputs were tagged, so a moving OUTPUT view
  // was left at its record-time offset forever. See ADR-0141 "Runtime
  // operand offsets": the offset is a runtime-only, per-argument fact, never
  // baked into the kernel text or any cache key.
  struct OperandOffsetSource {
    // -(source+1) tag of the external input THIS argument occurrence reads
    // ("-(source+1) == external index"); -1 when this argument is not a
    // direct external input. Mirrors OperandBinding::externalInputIndex, but
    // one per stage argument instead of one per interned buffer.
    int externalInputIndex = -1;
    // >=0 selects internalSlotOutputs[] (as passed to
    // refreshExternalInputBindings()): either another slot's producer
    // output feeding this argument as an input, or -- for an OUTPUT
    // argument -- this op's OWN output slot (tagged with
    // slot.wiring.outputSlotIndices[k], the same table outputSlots_ is
    // indexed by), so the one existing refresh pass re-resolves output
    // offsets too. -1 otherwise.
    int internalSourceSlotIndex = -1;
    // The offset refreshExternalInputBindings() last resolved for this
    // occurrence, or the record-time value when neither index above
    // resolves (a placeholder/scratch argument, or an eager-mode call that
    // replays exactly once and so is never refreshed).
    LongType currentElementOffset = 0;
    // Element-offset alignment (> 1) required when this argument's carrier
    // memref was retyped to a wider word/vector type (e.g. i32 for Q4_K bytes,
    // vector<4xf16>/vector<4xf32> for coalesced GEMV). prepareReplayInputs()
    // rejects replay and forces recapture if a moving view ever breaks it.
    uint8_t requiredOffsetAlign = 1;
  };

  // One trailing per-argument element-offset table appended to a recorded
  // stage's kernel signature: one little-endian i64 per tensor argument
  // (inputs, then runtime-state, then outputs -- recordOp()'s `arguments`
  // order), refreshed from each argument's own OperandOffsetSource::
  // currentElementOffset before every replay (prepareReplayInputs) and added
  // into address computation inside the kernel (VulkanOpLowerings'
  // loadTensor/storeTensor), never baked into the compiled pipeline. This is
  // the Vulkan analogue of NVRTC/PTX's per-call JitDims strides argument,
  // scoped to just the offset term so shape/strides stay compile-time
  // specialized as today. `sources` is stored by value (not by pointer, and
  // not shared with OperandBinding): see OperandOffsetSource above for why
  // per-argument storage, rather than the interned-per-DataBuffer binding,
  // is the correct owner of this value.
  struct OperandOffsetTable {
    size_t stagedBufferIndex = 0;
    std::vector<OperandOffsetSource> sources;
  };

  // One recorded dispatch that reads RUNTIME_STATE: its RowDispatch (the one
  // definition of the operand's contents and of the advance, RowDispatch.h
  // section 2b), invocation values and optional actual generator, and each of
  // its RUNTIME_STATE operands. Kept in record order.
  struct RuntimeConsumer {
    kernelspec::RowDispatch dispatch;
    RandomGenerator* generator = nullptr;  // invocation-only, GENERATOR content only
    bool hasGenerator = false;
    std::vector<LongType> liveIArgs;
    std::vector<double> liveTArgs;  // BOUND_WORDS (ADR-0194) words resolve from these
    int slotIndex = -1;  // -1: single-use eager recording; no retained slot pointer
    bool valuesCurrent = true;
    bool everBound = false;
    bool valuesUnchanged = false;
    std::vector<size_t> stagedBuffers;
    // State ordinal in dispatch.runtimeState for each stagedBuffers entry.
    // Empty means every state 0..runtimeState.size()-1 in order (recordOp).
    // Populated by recordRange when a member's SHAPE_TABLE rides in a unified
    // RangeShapeTableConsumer instead of a per-member staged buffer.
    std::vector<size_t> stateIndices;
    bool replayPending = false;
  };

  // ADR-0194 R1: one recorded range's unified SHAPE_TABLE staged buffer.
  // Refreshed from every member's live invocation IArgs before each replay
  // (rangeShapeTableBytes) and uploaded through stagedBuffers_[stagedBufferIndex].
  struct RangeShapeTableConsumer {
    std::vector<kernelspec::RowDispatch> members;
    kernelspec::DispatchKernel kernel;
    int startSlot = -1;
    std::vector<std::vector<LongType>> memberIArgs;
    size_t stagedBufferIndex = 0;
    bool valuesCurrent = true;
    bool everBound = false;
    bool valuesUnchanged = false;
  };

  // Immutable exact program/artifact observation retained by the command
  // buffer owner. An intrusive publication lease safely outlives the recorder
  // when a pending submission holds its success callback; no slot, Context,
  // recorder, or device pointer is captured. Not a second coverage registry.
  struct ProgramEvidence {
    kernelspec::RowDispatch dispatch;
    std::string artifact;
  };
  struct EvidencePublication;
  struct EvidenceCompletion;

  // ── Helpers ────────────────────────────────────────────────────────────────

  /** Bind (allocating on first use) the empty-operand placeholder buffer. */
  OperandBinding* placeholderBinding();

  /**
   * Bind the replay device's kernel status record (vulkanKernelStatusWords):
   * INT32 [KERNEL_STATUS_WORDS] of pool memory the record owns for the
   * process (never freed by a recorder), claimed by a dispatch's
   * recordKernelStatus statement at DispatchKernel::statusRecordInput.
   */
  OperandBinding* statusRecordBinding();

  /**
   * Empty when the binding is still valid, else which sub-check tripped
   * (DataBuffer rebound, allocation untracked, handle/generation/device/size
   * mismatch). prepareReplayInputs() then decides between a live rebind and a
   * recapture.
   */
  std::string bindingStaleReason(const OperandBinding& binding) const;

  /**
   * Resolve the pool-owned Vulkan buffer backing the NDArray DataBuffer.
   * Input values are synchronized once before descriptor capture; output-only
   * values allocate device storage here and are uploaded, when the host is
   * newer, by prepareReplayInputs.
   * @return true when the allocation belongs to this replay handle's device.
   */
  bool allocateBinding(NDArray* arr, bool readBeforeWrite,
                       OperandBinding& binding);

  /**
   * Allocate a raw, NDArray-less pool buffer of exactly `bytes` (a stage's
   * scratch) into scratchBindings_, freed in the destructor once the replay
   * fence proves no recorded dispatch can still reference it. Returns the
   * new binding's index (resolve it only after every scratch buffer of the
   * slot is allocated: a later emplace_back may reallocate), or -1 on
   * allocation failure (see lastRecordFailureReason()).
   */
  int allocateScratchBuffer(VkDeviceSize bytes, bool readBeforeWrite);

  /**
   * Allocate or reuse a device-shared transient stage scratch buffer for
   * non-compaction RowGraph stages (e.g. ggml_qmatmul dequantized weight
   * scratch). Slot `slotIndex` isolates concurrent scratch buffers within one
   * op/range while allowing sequential ops and segments on the same serialized
   * compute queue to share one VkBuffer instead of multiplying peak VRAM by
   * layer count. Small buffers (< 64 KiB) remain private to preserve wavefront
   * parallelism across independent tiny ops.
   */
  int allocateReusableScratchBuffer(size_t slotIndex, VkDeviceSize bytes, bool readBeforeWrite);

  /**
   * Allocate a recorder-owned StagedBuffer of `bytes.size()` bytes holding
   * `bytes` (uploaded by prepareReplayInputs, never here). Returns its index
   * into stagedBuffers_, or -1 on allocation failure.
   */
  int allocateStagedBuffer(std::vector<uint8_t> bytes);

  /**
   * Compile (or reuse) one carrier module under `pipelineKey` and record its
   * dispatch over an explicit (groupX, groupY, groupZ) grid. `operands` are in
   * the carrier's function-signature order; `label` prefixes failure reasons.
   */
  bool recordCarrierStageDispatch(
      const std::string& label, const std::string& pipelineKey,
      const std::string& mlir, uint32_t groupX, uint32_t groupY,
      const std::vector<OperandBinding*>& operands, uint32_t groupZ = 1u,
      VulkanResolvedPipeline* successfulPipeline = nullptr);

  /**
   * Allocate a per-dispatch descriptor pool and set using descSetLayout,
   * bind all operand buffers (or their address table), and record the
   * dispatch with the barriers its hazards need.
   */
  bool recordDispatch(VkPipeline pipeline,
                      VkPipelineLayout pipelineLayout,
                      VkDescriptorSetLayout descSetLayout,
                      const std::vector<uint32_t>& descriptorBindings,
                      const std::vector<OperandBinding*>& operands,
                      uint32_t groupCountX,
                      uint32_t groupCountY,
                      uint32_t groupCountZ,
                      bool bufferAddresses = false);

  // ── Members ────────────────────────────────────────────────────────────────

  VulkanReplayHandle* handle_;                // owning handle (not owned by us)
  GraphCompilationPolicy compilationPolicy_;  // explicit artifact policy

  std::string lastPrepareReplayInputsFailureReason_;
  bool lastPrepareReplayInputsNeedsRecapture_ = false;
  std::vector<uint64_t> lastPrepareReboundCopyBytes_;
  std::string lastRecordFailureReason_;
  std::string lastRecordArtifact_;
  bool lastRecordAdmissionRejected_ = false;

  std::string lastHostGuardFailure_;

  // Unique DataBuffer bindings accumulated across recordOp() calls. A graph
  // value retains one VkBuffer across producer and consumer dispatches. A
  // deque (like stagedBuffers_ below) keeps earlier OperandBinding* pointers
  // valid while later recordOp() calls add bindings: `arguments` (built in
  // recordOp() and threaded into every stage's operand list) retains such
  // pointers across the whole recorder's lifetime, past any later recordOp()
  // call, so this container must never invalidate existing element addresses
  // on growth the way a reallocating vector would. OperandOffsetTable::
  // sources no longer retains OperandBinding* (see OperandOffsetSource):
  // offsets are per-argument values, not per-interned-buffer pointers.
  std::deque<OperandBinding> bindings_;
  // Lazy index of only bindings_ entries tagged with externalInputIndex >= 0 or
  // internalSourceSlotIndex >= 0 so refreshExternalInputBindings() skips internal
  // scratch/constant bindings on every replay.
  std::vector<OperandBinding*> refreshableBindings_;
  size_t refreshableBindingsBuiltSize_ = 0;
  // Deduplicated unique external/internal source refs touched by bindings_ and
  // offsetTables_, snapshotting (NDArray*, DataBuffer*, offset) from the last
  // refresh so unchanged steady-state replays skip all binding + offset-table walks.
  struct RefreshRefSnap {
    int index = -1;
    NDArray* arr = nullptr;
    DataBuffer* db = nullptr;
    LongType offset = 0;
    bool tracksOffset = false;
  };
  std::vector<RefreshRefSnap> uniqueExtRefs_;
  std::vector<RefreshRefSnap> uniqueIntRefs_;
  size_t refreshOffsetCount_ = 0;
  bool refreshSnapValid_ = false;
  bool snapHaveExt_ = false;
  int snapNumExt_ = 0;
  bool snapHaveInt_ = false;
  int snapNumInt_ = 0;

  // Lazy index of bindings_ entries with writtenBySegment == true so
  // markReplayOutputs() does not scan read-only weight bindings every token.
  std::vector<OperandBinding*> writtenBindings_;
  size_t writtenBindingsBuiltSize_ = 0;

  // O(1) steady-state runtime-state reuse gate (when no consumer uses an RNG
  // generator and neither slotsPtr nor runtimeValueGeneration moved).
  bool runtimeStateFastReady_ = false;
  bool runtimeStateFastReused_ = false;
  bool hasRuntimeGenerators_ = false;
  const void* lastRuntimeSlotsPtr_ = nullptr;
  uint64_t lastRuntimeValueGen_ = 0;

  // Recorder-owned staged buffers (RUNTIME_STATE words, buffer-address
  // tables). A deque keeps earlier operand addresses valid while later
  // dispatches add buffers.
  std::deque<StagedBuffer> stagedBuffers_;

  // Every dispatch that reads RUNTIME_STATE, in record order.
  std::vector<RuntimeConsumer> runtimeConsumers_;
  // Every fused range carrying a unified SHAPE_TABLE (ADR-0194 R1), in record order.
  std::vector<RangeShapeTableConsumer> rangeShapeTables_;
  // The staged generator copies the last prepareReplayInputs() bound, held
  // until markReplayOutputs() commits them after a successful enqueue (or a
  // failed prepare discards them). The one source of the live advance.
  kernelspec::RuntimeStateStaging pendingStaging_;
  // Every recorded dispatch's trailing per-argument element-offset table, in
  // record order. refreshExternalInputBindings() re-resolves each source's
  // CURRENT offset from the live external-input/producer-slot/output-slot
  // array it is tagged with; prepareReplayInputs() then rebuilds each
  // table's staged bytes from those per-argument OperandOffsetSource::
  // currentElementOffset values right before the generic staged-buffer
  // upload loop.
  std::vector<OperandOffsetTable> offsetTables_;
  std::vector<ProgramEvidence> programEvidence_;
  EvidencePublication* evidencePublication_ = nullptr;

  // Recorder-owned stage scratch (allocateScratchBuffer) and non-owning views
  // onto device-shared transient scratch buffers kept alive by sharedScratchRefs_.
  std::vector<OperandBinding> scratchBindings_;
  std::vector<std::shared_ptr<VulkanSharedScratchEntry>> sharedScratchRefs_;

  // ADR-0144/G1: slotIndex -> (scratchBindings_ index, byte offset) of that
  // slot's compaction-total count element, populated by recordOp when
  // dispatch.compaction.kind != NONE. See compactionTotalScratchForSlot().
  std::unordered_map<int, std::pair<int, size_t>> compactionTotalScratchBySlot_;

  // Recorder-owned storage bound for every empty operand. Kernels never read
  // it; it only satisfies the descriptor ABI, which cannot bind a zero-length
  // range. Allocated on first use, freed with the recorder.
  OperandBinding placeholderBinding_;

  // The device's kernel status record (statusRecordBinding): borrowed from
  // the record, which outlives every recorder; never freed here.
  OperandBinding statusRecordBinding_;

  // recordOp() calls that recorded nothing on purpose (deliberateNoOpCount).
  int deliberateNoOps_ = 0;

  // Chunked descriptor pools retained for the recorder's lifetime so every
  // recorded and cached VkDescriptorSet stays valid across replays.
  static constexpr uint32_t kDescriptorPoolChunkSets = 64u;
  static constexpr uint32_t kDescriptorPoolChunkDescriptors = 512u;
  std::vector<VkDescriptorPool> descriptorPools_;
  VkDescriptorPool activeDescriptorPool_ = VK_NULL_HANDLE;
  uint32_t activeDescriptorPoolSetsRemaining_ = 0u;
  uint32_t activeDescriptorPoolDescriptorsRemaining_ = 0u;

  // Immutable per-recorder VkDescriptorSet cache keyed by
  // (descSetLayout, [(binding, buffer, generation, offset, range)]).
  // `generation` prevents ABA hits on recycled VkBuffer handles.
  struct DescriptorBindingPart {
    uint32_t     binding    = 0u;
    VkBuffer     buffer     = VK_NULL_HANDLE;
    uint64_t     generation = 0u;
    VkDeviceSize offset     = 0u;
    VkDeviceSize range      = 0u;

    bool operator==(const DescriptorBindingPart& o) const noexcept {
      return binding == o.binding && buffer == o.buffer &&
             generation == o.generation && offset == o.offset && range == o.range;
    }
  };
  struct DescriptorSetCacheKey {
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    std::vector<DescriptorBindingPart> parts;

    bool operator==(const DescriptorSetCacheKey& o) const noexcept {
      return layout == o.layout && parts == o.parts;
    }
  };
  struct DescriptorSetCacheKeyHash {
    size_t operator()(const DescriptorSetCacheKey& k) const noexcept {
      uint64_t h = 14695981039346656037ULL;
      auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
      };
      mix(reinterpret_cast<uint64_t>(k.layout));
      mix(static_cast<uint64_t>(k.parts.size()));
      for (const auto& p : k.parts) {
        mix(p.binding);
        mix(reinterpret_cast<uint64_t>(p.buffer));
        mix(p.generation);
        mix(static_cast<uint64_t>(p.offset));
        mix(static_cast<uint64_t>(p.range));
      }
      return static_cast<size_t>(h);
    }
  };
  static constexpr size_t kMaxCachedDescriptorSets = 512u;
  std::unordered_map<DescriptorSetCacheKey, VkDescriptorSet, DescriptorSetCacheKeyHash> descriptorSetCache_;
  uint64_t descriptorCacheHits_ = 0u;
  uint64_t descriptorCacheMisses_ = 0u;

  VkDescriptorSet allocateDescriptorSetFromChunks(VkDevice dev,
                                                  VkDescriptorSetLayout descSetLayout,
                                                  uint32_t descriptorCount);

  // ── Dependency-aware byte-range barriers (CUDA in-order stream semantics) ─
  // Tracks [start, end) byte ranges read/written since the last barrier.
  // Disjoint slices of the same VkBuffer overlap without a barrier; overlapping
  // RAW/WAW emits a compute memory barrier and WAR-only emits an execution
  // barrier. Reset whenever the handle starts a new capture (captureEpoch).
  void recordHazardBarriers(const std::vector<OperandBinding*>& operands);
  VulkanHazardTracker hazardTracker_;
  uint64_t hazardEpoch_ = 0;
  // Per-descriptor write flags of the dispatch being recorded; null means
  // "undeclared": every operand is treated as written.
  const std::vector<uint8_t>* declaredDispatchWrites_ = nullptr;
  // Optional per-descriptor stationary byte ranges [start, end) for the
  // dispatch being recorded; null or [0, 0) entries fall back conservatively
  // to [0, operand->bytes).
  const std::vector<std::pair<VkDeviceSize, VkDeviceSize>>* declaredDispatchRanges_ = nullptr;

  // Steady-state pool validation cache: records the exact generation bands
  // covering every captured binding + staged buffer along with their pool
  // invalidation epochs at the time of the last full validation pass. When no
  // covered band has seen a free/quarantine/clear since then, steady-state
  // prepareReplayInputs() verifies pointer stability without taking
  // VulkanMemoryPool::registryMtx_ thousands of times per token.
  bool poolValidationCached_ = false;
  bool offsetTablesDirty_ = true;
  bool allStagedClean_ = false;
  uint64_t validatedClearEpoch_ = 0;
  std::vector<size_t> validatedBands_;
  std::vector<uint64_t> validatedBandEpochs_;
};

}  // namespace graph
}  // namespace sd

#endif  // defined(HAVE_VULKAN) && HAVE_VULKAN
#endif  // LIBND4J_VULKAN_SEGMENT_RECORDER_H
