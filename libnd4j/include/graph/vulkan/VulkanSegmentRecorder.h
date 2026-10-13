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
#include <string>
#include <vector>
#include <deque>

namespace sd {
class DataBuffer;
class NDArray;
namespace graph {

struct NativeSlot;
struct VulkanDeviceCaps;
class RandomGenerator;
class VulkanExecutionStream;
class VulkanReplayHandle;
class VulkanPipelineCache;
enum class VulkanLoweringContract : uint8_t;
enum class VulkanTokenSamplerStage : int32_t;

/**
 * VulkanSegmentRecorder — bridges nd4j slot ops to Vulkan compute dispatches.
 *
 * Owned by VulkanReplayHandle (via unique_ptr). Created during capture when
 * ALL ops in a segment are Vulkan-recordable. Records each op as a
 * vkCmdDispatch into the handle's command buffer. Descriptor sets bind the
 * VkBuffers already owned by each operand's DataBuffer::special() allocation;
 * the recorder never creates host mirrors or copies every result back to host.
 *
 * Lifecycle:
 *   1. opIsRecordable(slot, inputs, numIn, outputs, numOut) — static query
 *   2. recordOp(...)                                        — per op
 *   3. prepareReplayInputs(stream)                           — sync operands/state
 *   4. [handle->replay()]                                    — Vulkan executes
 *   5. markReplayOutputs()                                   — device side is authoritative
 *   6. destructor                                            — frees descriptor pools
 *
 * replay() is fence-complete before it returns. Host materialization therefore
 * remains the normal DataBuffer::syncToPrimary responsibility and is performed
 * only when a host consumer actually requests the data.
 *
 * Recordability is defined by the descriptor-hash handler registry. Each active
 * handler owns validation, MLIR emission, and dispatch geometry for its op.
 */
class SD_LIB_EXPORT VulkanSegmentRecorder {
 public:
  /**
   * Construct a recorder attached to the given replay handle.
   * @param handle  The VulkanReplayHandle that owns this recorder.
   *                Must outlive this recorder.
   * @param compilationPolicy Artifact policy of the owning plan/session (or
   *                GraphCompilationPolicy::standaloneEagerOp()); always
   *                explicit so a precompiled-only owner never lowers MLIR.
   */
  VulkanSegmentRecorder(VulkanReplayHandle* handle,
                        GraphCompilationPolicy compilationPolicy);
  ~VulkanSegmentRecorder();

  // Non-copyable, non-movable
  VulkanSegmentRecorder(const VulkanSegmentRecorder&) = delete;
  VulkanSegmentRecorder& operator=(const VulkanSegmentRecorder&) = delete;

  /**
   * Re-attach to the handle that now owns this recorder. Only for
   * VulkanReplayHandle's destructor, which moves its in-flight command
   * buffer, workspace and this recorder into a retirement handle released by
   * the stream once the last replay completed: the destructor here (descriptor
   * pools, scratch tokens) must consult that handle, not the destroyed one.
   */
  void rebindHandle(VulkanReplayHandle* handle) { handle_ = handle; }

  // ── Recordability gate ─────────────────────────────────────────────────────

  /**
   * Return true if the given op is Vulkan-recordable via the MLIR lowering
   * patterns in VulkanOpLowerings.  Conservative: any doubt → false.
   *
   * Supported forms are the exact contracts accepted by the descriptor-hash
   * handler registry, including their frozen arguments, shapes, and dtypes.
   *
   * @param slot      Captured op identity and immutable arguments.
   * @param inputs    Array of NDArray* input pointers.
   * @param numIn     Number of inputs.
   * @param outputs   Array of NDArray* output pointers.
   * @param numOut    Number of outputs.
   * @param rejectReason Optional; on rejection receives a one-line summary of
   *                  the failed contract (handler, argument contract, operand
   *                  dtypes/ranks) so callers can report it in their error.
   * @return true if all conditions for Vulkan dispatch are met.
   */
  static bool opIsRecordable(const NativeSlot& slot,
                             NDArray** inputs, int numIn,
                             NDArray** outputs, int numOut,
                             const VulkanDeviceCaps& caps,
                             std::string* rejectReason = nullptr);

  // ── Recording ──────────────────────────────────────────────────────────────

  /**
   * Record a single op dispatch into the handle's command buffer.
   *
   * Steps:
   *   1. Ensure each operand has a Vulkan DataBuffer::special() allocation and
   *      resolve its pool-owned VkBuffer.
   *   2. Emit the textual MLIR module for the op.
   *   3. Resolve the pipeline via handle->acquirePipeline(...), which pins it
   *      in the handle's recording pin set (VulkanPipelineCache::acquire) so
   *      the LRU cannot evict it while the recorded command buffer lives.
   *   4. Allocate a VkDescriptorSet, write direct device-buffer bindings, and
   *      record the dispatch.
   *   5. Record a compute barrier after the dispatch.
   *
   * @param slot    Captured op identity and immutable arguments.
   * @param inputs  Input NDArray* array.
   * @param numIn   Number of inputs.
   * @param outputs Output NDArray* array.
   * @param numOut  Number of outputs.
   * @param randomState Caller-owned RNG state for emitters carrying the generic
   *                    RANDOM_STATE contract; ignored by all other emitters.
   * @return true on success, false on any Vulkan or MLIR failure.
   *         On false the caller must destroy this recorder and abort Vulkan
   *         recording for the whole segment.
   */
  bool recordOp(const NativeSlot& slot,
                NDArray** inputs, int numIn,
                NDArray** outputs, int numOut,
                RandomGenerator* randomState);

  /**
   * Number of VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS buffers allocated so far,
   * in the order recordOp() (or recordTokenSamplerStages()) allocated them.
   * A replay-driving caller that knows there is exactly one such op in its
   * segment (e.g. VulkanTokenSamplerSession, which stages one logical
   * sampler op per decode session) can safely always address index 0.
   */
  size_t runtimeParamsBindingCount() const { return runtimeParamsBindings_.size(); }

  // Auto uses descriptors while they fit. Preference also selects physical
  // addressing for smaller buffers (AOT qualification and backend tuning).
  static void setBufferAddressPreference(bool enabled);
  static bool bufferAddressPreference();

  /**
   * Replace one runtime-parameter buffer's staged words -- the hook a
   * replay-driving caller with no NativeSlot to repack from (the decode
   * session) uses to retune a captured segment's sampling config without
   * recompiling or re-recording. The words are uploaded asynchronously on
   * the replay stream by the next prepareReplayInputs(), together with every
   * slot-backed binding's freshly repacked words, so no extra sync or
   * separate submission is introduced. `wordCount` must equal the binding's
   * recorded word count (for TOKEN_SAMPLER: the header plus the stop-id
   * block vulkanPackTokenSampleParamWords sized at record time); a
   * mismatched count fails instead of partially writing.
   */
  bool updateRuntimeParamsWords(size_t bindingIndex, const uint32_t* words,
                                size_t wordCount);

  /**
   * Re-resolve every binding tagged with a direct external-input origin
   * (OperandBinding::externalInputIndex >= 0) to the CURRENT caller-supplied
   * array, and every binding tagged with an intra-segment producer-slot
   * origin (OperandBinding::internalSourceSlotIndex >= 0) to the CURRENT
   * live outputSlots_[] entry, before prepareReplayInputs() validates/
   * rebinds them -- instead of trusting the DataBuffer* captured at
   * recordOp() time. That capture-time pointer can go dangling in two ways:
   * a direct external input replayed across owners (e.g. a plan-cache
   * checkout after the capturing SameDiff closed), or an intra-segment
   * view-producer slot (reshape/permute/slice) whose output shares its
   * SOURCE's DataBuffer object, where that source is transitively a
   * caller-supplied array closed between calls. Safe to call with either
   * array == nullptr or a shorter count than at capture time; bindings
   * whose index is out of range or whose current array/DataBuffer is null
   * are left untouched (bindingStaleReason() will then correctly report
   * staleness instead of dereferencing a dangling pointer).
   */
  void refreshExternalInputBindings(NDArray** externalInputs,
                                    int numExternalInputs,
                                    NDArray** internalSlotOutputs,
                                    int numInternalSlotOutputs);

  // ── Device actuality ──────────────────────────────────────────────────────

  /**
   * Upload every operand whose host value is newer, outputs included, and
   * upload caller-owned runtime state on the exact replay stream. Like CUDA's
   * per-launch operand upload, this keeps the host elements an output view or
   * partial write leaves untouched. Returns false if any frozen binding no
   * longer resolves to the VkBuffer captured in the descriptor set.
   */
  bool prepareReplayInputs(VulkanExecutionStream* stream);

  /**
   * Human-readable detail for the most recent prepareReplayInputs() failure
   * (e.g. which operand's binding went stale and why), or empty if the last
   * call succeeded. Lets callers distinguish a host-side staleness rejection
   * (frozen binding no longer matches its captured VkBuffer -- a buffer
   * lifetime/rebind issue) from a driver-level replay() failure when
   * reporting "vulkan_replay_submission_failed".
   */
  const std::string& lastPrepareReplayInputsFailureReason() const {
    return lastPrepareReplayInputsFailureReason_;
  }

  /**
   * True when the most recent failed prepareReplayInputs() call failed
   * because a frozen input's *size* (not just its device address) genuinely
   * changed since capture -- a live rebind-by-copy cannot fix this because
   * the recorded command buffer/pipeline is sized for the old shape. The
   * caller should invalidate this segment's captures (same as a detected
   * vulkan_boundary_shape_change) and let it fall through to re-record this
   * call, instead of treating the failure as an unrecoverable staleness
   * error. False for every other prepareReplayInputs() failure, including a
   * captured buffer that no longer exists with no successor to rebind onto.
   */
  /**
   * Human-readable cause of the most recent recordOp() failure (operand
   * binding, MLIR emission, pipeline compilation with its MLIR diagnostics,
   * descriptor ABI, dispatch geometry, or descriptor recording), prefixed with
   * the op name, or empty if that call succeeded. Eager and plan callers carry
   * it into their own error message the same way they carry
   * lastPrepareReplayInputsFailureReason().
   */
  const std::string& lastRecordFailureReason() const {
    return lastRecordFailureReason_;
  }

  /**
   * True when there is at least one output and every output is a non-null,
   * zero-length array: the op has nothing to compute, which CUDA handles with
   * an early return (no kernel launch). Admission accepts such a slot and
   * recordOp() records it as a deliberate no-op instead of binding a
   * zero-length DataBuffer.
   */
  static bool allOutputsEmpty(NDArray** outputs, int numOut);

  /**
   * Number of recordOp() calls that recorded nothing on purpose because every
   * output was empty. Callers that require a non-empty recording (eager
   * capture, plan segment capture/replay validation) accept a zero-dispatch
   * handle when this is positive.
   */
  int deliberateNoOpCount() const { return deliberateNoOps_; }

  bool needsRecaptureAfterFailedPrepare() const {
    return lastPrepareReplayInputsNeedsRecapture_;
  }

  /**
   * Byte size of every rebind-by-copy (a drifted frozen input refreshed into
   * the captured VkBuffer) issued by the most recent prepareReplayInputs()
   * call, one entry per copy. The plan feeds these into its REBOUND copy
   * counters (NativeDynamicShapePlan::noteReboundCopy), the same counters the
   * CUDA refreshCapturedManagedAddress path reports. Address-stable steady
   * replays leave it empty.
   */
  const std::vector<uint64_t>& lastPrepareReboundCopyBytes() const {
    return lastPrepareReboundCopyBytes_;
  }

  /**
   * Mark every segment-written DataBuffer device allocation authoritative after
   * the replay fence completes. No eager device-to-host copy is performed.
   */
  void markReplayOutputs();

  /**
   * Post-replay device status: the Vulkan form of CUDA's host-side check of a
   * device-computed error count (scatter checkIndices). A recorded op whose
   * argument error is only detectable on the device writes an i32/i64 count into
   * its op-owned scratch buffer `scratchIndex` (tokenSamplerScratchBindings_)
   * and registers it here with the op's error text. After a replay has
   * completed (the caller's markReplayOutputs() point), checkReplayStatus()
   * reads every registered word back on `stream` and fails with
   * `prefix + count + suffix` -- lastReplayStatusFailure() -- when any is
   * non-zero. Recordings without a registered status never pay the readback.
   * Generic: any recorded op with a device-side argument check reuses it.
   */
  void registerReplayStatus(int scratchIndex, std::string prefix, std::string suffix,
                            int elementBytes = 4);
  bool hasReplayStatusChecks() const { return !replayStatusChecks_.empty(); }
  bool checkReplayStatus(VulkanExecutionStream* stream);
  const std::string& lastReplayStatusFailure() const { return lastReplayStatusFailure_; }

 private:
  struct ReplayStatusCheck {
    int scratchIndex = -1;
    std::string prefix;
    std::string suffix;
    int elementBytes = 4;
  };
  std::vector<ReplayStatusCheck> replayStatusChecks_;
  std::string lastReplayStatusFailure_;
  std::string lastPrepareReplayInputsFailureReason_;
  bool lastPrepareReplayInputsNeedsRecapture_ = false;
  std::vector<uint64_t> lastPrepareReboundCopyBytes_;
  std::string lastRecordFailureReason_;

 public:
  // ── Per-operand binding record ─────────────────────────────────────────────
  // Public (as types only -- every instance stays recorder-owned) so the
  // file-local token-sampler stage helpers in VulkanSegmentRecorder.cpp and
  // the decode-session driver can name the binding they hand back and forth.
  struct OperandBinding {
    DataBuffer*  dataBuffer        = nullptr;
    void*        specialToken      = nullptr;
    // VulkanAllocRecord::generation captured alongside specialToken/buffer at
    // bind time. specialToken (a raw VA reservation) and buffer (a VkBuffer
    // handle) are both independently reusable by the OS/driver once freed, so
    // equality of either alone cannot distinguish the live allocation this
    // binding was recorded against from a later, different allocation that
    // coincidentally reused the same token or handle (ABA). bindingStaleReason()
    // compares this against the pool's CURRENT record for specialToken to
    // close that gap.
    uint64_t     generation        = 0;
    VkBuffer     buffer            = VK_NULL_HANDLE;
    VkDeviceSize bytes             = 0;
    // Exact DataBuffer::getLenInBytes() captured at bind time -- unlike
    // `bytes` (the word-padded VkBuffer allocation extent, which can be
    // larger), this is the precise logical byte length the recorded
    // shader's indexing was built against. Used by prepareReplayInputs() to
    // tell a same-shape drifted input (safe to rebind via a byte copy into
    // the captured buffer) from a genuine shape/size change (unsafe --
    // needs the segment to be invalidated and re-recorded instead).
    VkDeviceSize exactLenBytes     = 0;
    bool         readBeforeWrite   = false;
    bool         writtenBySegment  = false;
    // Index into the segment's externalInputs[]/numExternalInputs array when
    // this binding was first created from a direct external input (negative
    // NativeSlot::wiring.inputSourceIndices entry, per the plan's
    // established "-(source+1) == external index" convention). -1 when this
    // binding originates from an intra-segment producer slot or is an
    // output, in which case it is never refreshed from externalInputs[].
    //
    // `dataBuffer` above is captured ONCE, at recordOp() time -- it is a raw
    // DataBuffer* that is never otherwise updated. If the recorded segment
    // is later replayed by a different owner than the one that captured it
    // (e.g. a plan-cache checkout by a new SameDiff after the original
    // owner closed), that captured DataBuffer* can be dangling: reading
    // through it (e.g. calling special()) is undefined behavior rather than
    // a clean "stale" detection. prepareReplayInputs() uses this index to
    // re-resolve `dataBuffer` from the CURRENT caller-supplied externalInputs
    // array before validating/rebinding, exactly like CUDA graph replay
    // resolves `externalInputs[i]` fresh on every call instead of trusting a
    // capture-time pointer.
    int externalInputIndex = -1;
    // Analogous to externalInputIndex, but for a non-negative wiring source
    // index (NativeSlot::wiring.inputSourceIndices entry >= 0): this binding
    // originates from an intra-segment producer slot's output
    // (outputSlots_[internalSourceSlotIndex]), not a direct external input.
    // -1 when this binding is a direct external input or an output.
    //
    // A view-producer slot's output (reshape/permute/slice) commonly shares
    // its SOURCE's DataBuffer object rather than owning a fresh allocation
    // (the view wraps the same backing storage with different shape
    // metadata). If that source is, transitively, a caller-supplied
    // placeholder array that gets closed between calls (e.g. the test
    // idiom of building a fresh input, calling sd.output(), then closing
    // it), the C++ DataBuffer object this binding's `dataBuffer` pointer
    // refers to can be destroyed entirely -- not merely have its Vulkan
    // allocation freed. Reading through it (dataBuffer->special()) is then
    // undefined behavior: it was observed to read back garbage reused by
    // an unrelated heap allocation instead of cleanly failing a staleness
    // check. refreshExternalInputBindings() uses this index to re-resolve
    // `dataBuffer` from the CURRENT live outputSlots_[] on every replay,
    // exactly like it already does for direct external inputs via
    // externalInputIndex.
    int internalSourceSlotIndex = -1;
  };

  struct RandomStateBinding {
    RandomGenerator* hostState = nullptr;
    OperandBinding operand;
    LongType steps = 0;
    bool replayPending = false;
  };

  // Generic runtime-parameter buffer binding (VULKAN_EMITTER_TRAIT_RUNTIME_
  // PARAMS), modeled on RandomStateBinding above but for small POD config
  // words (temperature/topK/seed/... for TOKEN_SAMPLER; Adam bias-
  // correction coefficients for a future OPTIMIZER_UPDATER) instead of RNG
  // state. `contract` selects which vulkanPackRuntimeParamWords() case
  // (VulkanSegmentRecorder.cpp) produced -- and which updateRuntimeParamsWords()
  // callers must size their `words` buffer against via `wordCount`.
  //
  // Refresh contract: prepareReplayInputs() uploads `words` on the replay
  // stream before EVERY replay. When `slot` is non-null the words are first
  // repacked from that slot's CURRENT args (eager: the executor's local slot,
  // which outlives the recorder's single replay; plan: the plan-owned
  // slots_[] entry, stable for the plan's lifetime because the slot vector is
  // never resized after capture). Replay-driven callers with no slot (the
  // decode session) set `slot == nullptr` and push new words through
  // updateRuntimeParamsWords(), which stores them here for the next upload.
  struct RuntimeParamsBinding {
    OperandBinding operand;
    VulkanLoweringContract contract{};
    size_t wordCount = 0;
    std::vector<uint32_t> words;
    const NativeSlot* slot = nullptr;
    // sd::DataType (as int, keeping this header free of the dtype include)
    // the packer needs for dtype-dependent layouts (OPTIMIZER_UPDATER: one
    // f32 word vs. a lo/hi f64 word pair per coefficient).
    int dataTypeCode = 0;
    // Stage-PRESENCE fingerprint of the words at record time (which optional
    // stages the recorded sequence contains, e.g. greedy vs. sample, topK /
    // topP / minP / penalties configured). A slot-backed repack whose key
    // differs means the recorded stage sequence no longer matches the slot's
    // args: prepareReplayInputs() fails with needsRecapture instead of
    // replaying a structurally wrong sequence. Always 0 for slot == nullptr.
    uint64_t structureKey = 0;
    // Words last made resident in operand.buffer and the allocation
    // generation they were written to (CUDA argTableGeneration analog): the
    // per-replay refresh is skipped while both still match.
    std::vector<uint32_t> uploadedWords;
    uint64_t uploadedGeneration = 0;
    bool uploaded = false;
  };

  /**
   * Structural shape of a decode-session sampler pipeline (design §3.3),
   * resolved ONCE per decode from the step config exactly like the CPU's
   * tokenSamplePolicy resolves a step. Only stage PRESENCE lives here; every
   * numeric knob (seed, temperature, topK, topP, minP, penalties, typicalP,
   * XTC, stop ids, generated offset) is a runtime param word the session
   * rewrites per step via updateRuntimeParamsWords(0, ...).
   */
  struct TokenSamplerSessionPlan {
    bool greedy = false;        // GREEDY strategy: one kGreedy dispatch
    bool penalties = false;     // rep/freq/pres configured AND a history exists
    bool minP = false;          // minP > 0
    bool typicalP = false;      // 0 < typicalP < 1
    bool xtc = false;           // xtcProbability > 0
    bool temperature = false;   // temperature > 0 (inner tokenSample)
    bool topK = false;          // 0 < topK < V
    bool topP = false;          // 0 < topP < 1
    bool selectGreedy = false;  // inner tokenSample greedy (temp/topK/topP all <= 0)
  };

  /**
   * Record the fused decode-session sampler for ONE row of logits into this
   * (fresh) recorder, one block-per-row dispatch per present stage (CUDA
   * token_sample.cu shape): [kPenalties (counts rebuilt from `promptIds` on a
   * countsReset step; min-p fused at runtime) | kMinP] -> [kTypicalP] ->
   * [kXtc] -> kGreedy / kSampleSelect, which writes record[1,2] (token, f64
   * score bits) and appends the token to the resident counts. GREEDY is the
   * single kGreedy dispatch. `logitsRow` is any rank-1..3 array/view with one
   * row ([V], [1, V] or [1, S, V], last position) bound as external input 0
   * (re-resolved per step through refreshExternalInputBindings); `promptIds`
   * is a session-owned rank-2 [1, L] INT64 array of FIXED capacity
   * (kVulkanDecodeSamplerHistoryCapacity) whose live prefix length is the
   * runtime historyLength word, or nullptr when `plan.penalties` is false. Allocates exactly one
   * RuntimeParamsBinding (index 0, slot == nullptr) seeded with
   * `initialWords`. On success `recordScratchIndex` receives the index of the
   * 16-byte record buffer (resolve with tokenSamplerScratchBinding()).
   */
  bool recordTokenSamplerSession(sd::LongType opHash, NDArray* logitsRow,
                                 NDArray* promptIds,
                                 const TokenSamplerSessionPlan& plan,
                                 const std::vector<uint32_t>& initialWords,
                                 int& recordScratchIndex);

  /** Recorder-owned scratch binding by index (nullptr when out of range). */
  const OperandBinding* tokenSamplerScratchBinding(int index) const;

 private:

  // ── Helpers ────────────────────────────────────────────────────────────────

  /** Bind (allocating on first use) the absent-input placeholder buffer. */
  OperandBinding* placeholderBinding();

  /**
   * Returns empty when the binding is still valid, else a specific reason --
   * pinpoints exactly which sub-check tripped (DataBuffer rebound to a
   * different device pointer, pool lost track of the allocation entirely, or
   * the pool still has a same-handle record but with mismatched device/size).
   * Shared, read-only staleness check used by prepareReplayInputs(), which
   * then decides whether a rebind (live copy) or a full recapture can
   * recover from the specific staleness reason reported.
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
   * Allocate a raw, NDArray-less pool buffer of exactly `bytes` size
   * (push_back into tokenSamplerScratchBindings_ for destructor cleanup,
   * same lifetime contract as randomStateBindings_). Used by the token
   * sampler for the buffers that outlive one kernel (the penalties' counts
   * histogram, the decode session's typed working row, resident counts and
   * record[1,2]) and by the other multi-stage recorders for their
   * intermediates -- buffers with no backing NDArray/DataBuffer to bind
   * through allocateBinding() above.
   * `readBeforeWrite` only affects OperandBinding::readBeforeWrite's initial
   * value (scratch buffers are never host-synced either way -- they are
   * pure device-to-device intermediates written by one stage and consumed
   * by the next). Returns the new binding's INDEX into
   * tokenSamplerScratchBindings_ (resolve with
   * `&tokenSamplerScratchBindings_[index]` only AFTER every scratch buffer
   * for this logical op has been allocated -- emplace_back() below may
   * reallocate the vector on a later call, which would invalidate any
   * pointer returned by an earlier one), or -1 on pool-allocation failure
   * (see lastRecordFailureReason()).
   */
  int allocateScratchBuffer(VkDeviceSize bytes, bool readBeforeWrite);

  /**
   * Allocate (push_back into runtimeParamsBindings_) one
   * VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS buffer and stage its INITIAL words.
   * With a non-null `slot` the words come from
   * vulkanPackRuntimeParamWords(contract, *slot, ...) -- the one, contract-
   * keyed packer function (VulkanSegmentRecorder.cpp) every new runtime-
   * params consumer extends with one switch case -- and the binding keeps
   * `slot` so prepareReplayInputs() repacks from its CURRENT args before
   * every replay. With `slot == nullptr` (decode session) `words` is used
   * verbatim and later refreshed through updateRuntimeParamsWords(). No
   * upload happens here: prepareReplayInputs() uploads asynchronously on the
   * replay stream. Returns the new binding's OperandBinding* (to place in the
   * operand list), or nullptr on allocation/pack failure (see
   * lastRecordFailureReason()).
   */
  OperandBinding* allocateRuntimeParamsBinding(VulkanLoweringContract contract,
                                               const NativeSlot* slot,
                                               int dataTypeCode,
                                               std::vector<uint32_t> words = {},
                                               bool addressTable = false);

  /**
   * recordTokenSamplerStages — the TOKEN_SAMPLER-contract counterpart of
   * recordOp() above. Each standalone sampler op is ONE block-per-row
   * dispatch (CUDA token_sample.cu shape; VulkanTokenSamplerStage in
   * VulkanKernelEmitterCatalog.h): token_sample -> kGreedy or kSampleSelect
   * writing the INT64 [rows] output directly; sampling_penalties ->
   * kPenalties (history histogram in a [rows, V] i32 scratch, min-p fused);
   * typical_p_filter -> kTypicalP; xtc_filter -> kXtc. Logits may be rank
   * 1, 2 or 3 (rank 3 samples/filters the last sequence position) in any
   * SD_FLOAT_TYPES dtype the device can store. One RuntimeParamsBinding
   * carries every numeric knob. recordOp() forwards here via a guard clause
   * the moment it sees VulkanLoweringContract::TOKEN_SAMPLER; this method
   * NEVER calls back into recordOp().
   */
  bool recordTokenSamplerStages(const NativeSlot& slot,
                                NDArray** inputs, int numIn,
                                NDArray** outputs, int numOut);

  /**
   * Intern a caller-owned NDArray operand of a token-sampler stage sequence
   * into bindings_ with exactly recordOp()'s rules (DataBuffer identity,
   * readBeforeWrite for values originating outside the segment,
   * writtenBySegment for outputs). `externalInputIndex` /
   * `internalSourceSlotIndex` tag a newly created input binding for
   * refreshExternalInputBindings() (-1 = untagged). The caller reserves
   * bindings_ capacity for the whole logical op first.
   */
  OperandBinding* bindSamplerArray(NDArray* array, bool isOutput,
                                   int externalInputIndex,
                                   int internalSourceSlotIndex);

  /**
   * recordLegacySortStages — the VulkanLoweringContract::SORT counterpart of
   * recordOp() for the six legacy_sort descriptors, following the CUDA
   * NativeOps sort design. An optional copy stage (input -> output when they
   * are not the same view) is followed by either
   *   - full-array sort / sortByKey / sortByValue: the CUDA
   *     bitonicArbitraryStep network, L(L+1)/2 dispatches of ONE pipeline for
   *     L = log2(nextPow2(length)), each pass's (window, reverse) kernel
   *     argument supplied as a per-dispatch push constant; or
   *   - TAD sort / sortTadByKey / sortTadByValue: ONE dispatch of the CUDA
   *     oesTad odd-even transposition kernel, one workgroup per row
   *     (grid-stride over rows), rows cached in workgroup memory when they
   *     fit maxComputeSharedMemorySize.
   * B_ARG(0) (descending) is read from the sort's slot-backed runtime-params
   * word, repacked before every replay, so neither the MLIR text nor the
   * dispatch count depends on argument values. recordOp() forwards here via
   * a guard clause; this method never calls back into recordOp().
   */
  bool recordLegacySortStages(const NativeSlot& slot,
                              NDArray** inputs, int numIn,
                              NDArray** outputs, int numOut);

  /**
   * Records a VulkanLoweringContract::GENERAL_STAGES op (Where, where_np,
   * pad, mirror_pad, fill, sequence_mask, in_top_k, scatter_nd,
   * scatter_nd_add, scatter_nd_sub, scatter_nd_update, toggle_bits, layer_norm_bp, unique, unique_with_counts, listdiff,
   * linear_copy, legacy_shuffle, xw_plus_b, tensormmul) as a short sequence of carrier stage
   * dispatches lowered by GeneralOpToSpirv. The stage plan is the one
   * vulkanGeneralOpPlan() builds for admission. xw_plus_b and tensormmul
   * record their GEMM as a GEMM stage that GeneralOpToSpirv hands to the
   * shared lowerBlockMatmulCarrier, so the GEMM kernels stay the matmul
   * family's. recordOp() forwards here via a guard clause; this method never
   * calls back into recordOp().
   */
  bool recordGeneralOpStages(const NativeSlot& slot,
                             NDArray** inputs, int numIn,
                             NDArray** outputs, int numOut);

  /**
   * Records a VulkanLoweringContract::CONVOLUTION op (conv1d/2d/3d, depthwise,
   * separable and transposed convolution with their _bp variants, im2col,
   * im2col_bp, col2im, max/avg pool2d and their _bp, resize_bilinear,
   * resize_nearest_neighbor) as the CUDA ConvolutionUtils stage sequence:
   * vol2col/col2vol, copy, channel-sum, pooling, resize and bias carriers
   * lowered by ConvolutionToSpirv plus GEMM stages through the shared block
   * matmul (lowerBlockMatmulCarrier). Intermediates (col buffers, packed
   * operands, GEMM accumulators) are op-owned scratch. The plan is the one
   * planVulkanConvolution() builds for admission. recordOp() forwards here
   * via a guard clause; this method never calls back into recordOp().
   */
  bool recordConvolutionStages(const NativeSlot& slot,
                               NDArray** inputs, int numIn,
                               NDArray** outputs, int numOut);

  /**
   * Compile (or reuse) one carrier module under `pipelineKey` and record its
   * dispatch over an explicit (groupX, groupY, 1) grid. `operands` are in the
   * carrier's function-signature order; `label` prefixes failure reasons.
   * The grid must already be validated against maxComputeWorkGroupCount.
   *
   * `pushConstantWords` (default: none) are per-dispatch kernel arguments,
   * the Vulkan form of CUDA by-value kernel parameters. When non-empty, the
   * pipeline is compiled with a push-constant range of
   * 4 * pushConstantWords.size() bytes and the words are recorded with
   * vkCmdPushConstants before this dispatch only (see VulkanPipelineCache.h,
   * "Push-constant contract"). The carrier declares the matching argument as
   * its LAST func.func argument `%pc: i32 {nd4j.push_constant}` (emit it with
   * emitStageCarrierModule's pushConstant flag); that argument has no
   * descriptor binding, so `operands` lists only the memref operands. The
   * same carrier text and key can be recorded many times with different
   * words while sharing one pipeline.
   */
  bool recordCarrierStageDispatch(
      const std::string& label, const std::string& pipelineKey,
      const std::string& mlir, uint32_t groupX, uint32_t groupY,
      const std::vector<OperandBinding*>& operands,
      const std::vector<uint32_t>& pushConstantWords = {});

  /**
   * Emit the textual MLIR module for a captured slot and its operand NDArrays.
   * @return Non-empty string on success, empty on unsupported metadata or shape.
   */
  std::string emitMlirModule(const NativeSlot& slot,
                              NDArray** inputs, int numIn,
                              NDArray** outputs, int numOut) const;

  /**
   * Allocate a per-dispatch descriptor pool and set using descSetLayout,
   * bind all operand buffers, and record dispatch + barrier into the handle's
   * command buffer. `pushConstantWords` (default: none) are recorded with
   * vkCmdPushConstants right before the dispatch; `pipelineLayout` must come
   * from a pipeline compiled with pushConstantBytes >= 4 * their count.
   */
  bool recordDispatch(VkPipeline pipeline,
                      VkPipelineLayout pipelineLayout,
                      VkDescriptorSetLayout descSetLayout,
                      const std::vector<uint32_t>& descriptorBindings,
                      const std::vector<OperandBinding*>& operands,
                      uint32_t groupCountX,
                      uint32_t groupCountY,
                      uint32_t groupCountZ,
                      const std::vector<uint32_t>& pushConstantWords = {},
                      bool bufferAddresses = false);

  /**
   * Compile (or reuse) one token-sampler stage's carrier MLIR module and
   * record its dispatch of `grid` workgroups (the carrier's
   * nd4j.sampler_grid; every kernel grid-strides over its rows). The
   * pipeline-cache key is derived from (stage, opHash), since a decode
   * session records several stages sharing one opHash. `mlir` and
   * `operands` (in the carrier module's function-signature order: every
   * input then every output) are pre-built by the caller via the file-local
   * planSamplerStage() helper. A grid the device cannot launch is rejected,
   * never wrapped.
   */
  bool recordSamplerStageDispatch(sd::LongType opHash,
                                  VulkanTokenSamplerStage stage,
                                  const std::string& mlir,
                                  int64_t grid,
                                  const std::vector<OperandBinding*>& operands);

  // ── Members ────────────────────────────────────────────────────────────────

  VulkanReplayHandle* handle_;                // owning handle (not owned by us)
  GraphCompilationPolicy compilationPolicy_;  // explicit artifact policy

  // Unique DataBuffer bindings accumulated across recordOp() calls. A graph
  // value retains one VkBuffer across producer and consumer dispatches.
  std::vector<OperandBinding> bindings_;

  // Recorder-owned storage buffers paired with caller-owned host generators.
  // The buffers remain stable for the command buffer lifetime, matching CUDA's
  // captured random-state pointer contract.
  std::vector<RandomStateBinding> randomStateBindings_;

  // Recorder-owned small parameter buffers for VULKAN_EMITTER_TRAIT_RUNTIME_
  // PARAMS emitters (see RuntimeParamsBinding above). Index order is capture
  // order, documented via runtimeParamsBindingCount()/updateRuntimeParamsWords().
  // Stable element addresses while nested stage recording adds bindings.
  std::deque<RuntimeParamsBinding> runtimeParamsBindings_;
  // Separate from sampler/updater parameter numbering; uses the same lifetime
  // and generation-aware upload path, so unchanged address tables upload once.
  std::deque<RuntimeParamsBinding> bufferAddressBindings_;

  // Recorder-owned raw scratch buffers allocated by allocateScratchBuffer()
  // (token sampler counts / session working row / record[1,2], and the other
  // multi-stage recorders' intermediates). Same lifetime contract as
  // randomStateBindings_:
  // freed in the destructor only after waitForReplayIdle() proves no
  // recorded dispatch can still reference them.
  std::vector<OperandBinding> tokenSamplerScratchBindings_;

  // Recorder-owned storage bound for every absent optional input (an EMPTY
  // array at an index in the emitter's absentPlaceholderInputMask). Kernels
  // never read it; it only satisfies the descriptor ABI, which cannot bind a
  // zero-length range. Allocated on first use, freed with the recorder.
  OperandBinding placeholderBinding_;

  // recordOp() calls that recorded nothing because every output was empty
  // (see allOutputsEmpty / deliberateNoOpCount).
  int deliberateNoOps_ = 0;

  // One exactly-sized descriptor pool per recorded dispatch. Capture is finite,
  // and retaining the pools keeps all descriptor sets alive through replay.
  std::vector<VkDescriptorPool> descriptorPools_;

  // ── Dependency-aware barriers (CUDA in-order stream semantics) ──────────
  // Buffers written / read by dispatches recorded since the last barrier that
  // ordered them. recordHazardBarriers() emits a buffer memory barrier only
  // for RAW/WAW on a tracked write and an execution-only barrier for WAR,
  // instead of a full barrier after every dispatch. Reset whenever the
  // handle starts a new capture (captureEpoch).
  void recordHazardBarriers(const std::vector<OperandBinding*>& operands);
  std::vector<VkBuffer> hazardWrites_;
  std::vector<VkBuffer> hazardReads_;
  uint64_t hazardEpoch_ = 0;
  // Per-descriptor write flags of the dispatch being recorded (generic op
  // path); null means "undeclared": every operand is treated as written.
  const std::vector<uint8_t>* declaredDispatchWrites_ = nullptr;
};

}  // namespace graph
}  // namespace sd

#endif  // defined(HAVE_VULKAN) && HAVE_VULKAN
#endif  // LIBND4J_VULKAN_SEGMENT_RECORDER_H

