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

#ifndef LIBND4J_LEVELZERO_REPLAY_HANDLE_H
#define LIBND4J_LEVELZERO_REPLAY_HANDLE_H

#include <config.h>
#include <system/common.h>

#ifdef HAVE_LEVELZERO

#include <graph/GraphReplayHandle.h>
#include <graph/kernelspec/RowDispatch.h>
#if defined(HAVE_MLIR) && HAVE_MLIR
#include <graph/levelzero/LevelZeroKernelProducer.h>
#endif
#include <graph/dispatch/RuntimeStateStaging.h>
#include <graph/kernelspec/StageLaunchSchedule.h>
#include <graph/levelzero/LevelZeroDeviceRuntime.h>

#include <level_zero/ze_api.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
class NDArray;
namespace graph {

/**
 * Intel Level Zero implementation of GraphReplayHandle.
 *
 * Uses Level Zero Mutable Command Lists for replay:
 *   1. Create a command list with ze_mutable_command_list_exp_desc_t
 *   2. Record kernel launches with zeCommandListAppendLaunchKernel()
 *   3. Tag each command with zeCommandListGetNextCommandIdExp() for later mutation
 *   4. Close with zeCommandListClose() to seal the command list
 *   5. Execute with zeCommandQueueExecuteCommandLists()
 *   6. Between replays, update arguments via zeCommandListUpdateMutableCommandsExp()
 *
 * The mutable command list pattern is analogous to CUDA graph replay:
 *   - Capture phase  -> appending commands to the mutable command list
 *   - Finalize phase -> zeCommandListClose() (seals the command list)
 *   - Replay phase   -> zeCommandQueueExecuteCommandLists() (re-execute)
 *   - Mutation       -> zeCommandListUpdateMutableCommandsExp() + zeCommandListClose()
 *
 * Recording consumes the CENTRAL slot-command abstraction (ADR-0137/0141):
 * callers describe a live plan slot once with kernelspec::describeSlot, take
 * kernelspec::dispatchSlot, and hand the SlotDescriptor/RowDispatch pair to
 * recordSlotProgram(). The handle derives its launch shape from the slot's
 * central kernelspec::DeviceProfile and stages the recording transactionally:
 * commands accumulate in pendingCommands_ and are copied into the sealed
 * command list only when the caller commits with endCapture(). A failed
 * recordSlotProgram() publishes nothing — the caller aborts the capture and
 * the segment falls back to slot-by-slot execution.
 *
 * Kernel programs themselves are only recorded when the slot's program is
 * admitted on the engine named by its DeviceProfile
 * (kernelspec::admitOnRegisteredLane). The Level Zero lane engine
 * (graph/levelzero/LevelZeroLaneTables) registers the central CPU-MLIR lane's
 * tables under the "levelzero" engine name, so admission answers with the
 * central registry's own semantics. A recorded KERNEL command carries the
 * central program identity and its derived launch shape. The shared KERNEL-
 * flavor producer compiles from that central dispatch and can transfer
 * module/kernel ownership into this handle; recordSlotProgram() also builds
 * the complete argument-ownership contract itself (tensor input/output
 * device pointers, RUNTIME_STATE words, per-stage scratch, and the operand
 * element-offset table), so a program is launchable as soon as a kernel is
 * produced for every stage. A program with no producer kernel, or whose
 * ownership contract could not be built, fails transactionally rather than
 * publishing a half-bound command list.
 */
class SD_LIB_EXPORT LevelZeroReplayHandle : public GraphReplayHandle {
 public:
  explicit LevelZeroReplayHandle(int deviceId = 0);
  ~LevelZeroReplayHandle() override;

  // Non-copyable
  LevelZeroReplayHandle(const LevelZeroReplayHandle&) = delete;
  LevelZeroReplayHandle& operator=(const LevelZeroReplayHandle&) = delete;

  // ── GraphReplayHandle interface ───────────────────────────────────────

  /**
   * Begin capturing operations into a mutable command list.
   * Creates the command list with ze_mutable_command_list_exp_desc_t flag.
   * @param stream Ignored for Level Zero (command lists are explicit)
   * @return true if the mutable command list was created successfully
   */
  bool beginCapture(void* stream) override;

  /**
   * Commit the pending recording: appends every staged central slot command
   * to the mutable command list in recorded order, appends the completion
   * event signal, and closes the list. Nothing is published unless every
   * staged command still replays (transactional accumulate, as in
   * FunctionalReplayRecorder).
   * @param stream Ignored for Level Zero
   * @return true if zeCommandListClose() succeeded
   */
  bool endCapture(void* stream) override;

  /**
   * Finalize the captured command list for replay.
   * For Level Zero, zeCommandListClose() already finalizes the list,
   * so this transitions state from CAPTURED to READY.
   * @return true if the handle is in a valid state for replay
   */
  bool finalize() override;

  /**
   * Replay the captured command list.
   * Submits to the command queue and waits for completion via event.
   * @param stream Ignored for Level Zero (uses internal command queue)
   * @return true if execution completed successfully
   */
  bool replay(void* stream) override;

  ReplayState getState() const override;
  ReplayStatistics getStatistics() const override;
  const char* backendName() const override { return "Level Zero"; }

  // ── Workspace management ──────────────────────────────────────────────

  bool allocateWorkspace(size_t bytes, int deviceId = 0,
                         void* registryPtr = nullptr, int segIdx = 0) override;
  void releaseWorkspace(void* registryPtr = nullptr, int segIdx = 0) override;
  void freeHostPointers() override;

  // ── Central slot-command recording (the plan recorder's entry points) ──

  /**
   * Record the CENTRAL program of one live plan slot during capture.
   *
   * The caller supplies the value the central dispatcher already produces:
   *   - `described`: kernelspec::describeSlot(device, slots, slotIdx, ...)
   *   - `dispatch`:  kernelspec::dispatchSlot(described)
   *
   * Commands accumulate transactionally in the pending recording; endCapture()
   * commits them. Staged so far (call in any order, in plan order):
   *   - barrier: a device-side memory barrier command (recordBarrier())
   *   - memcpy:  a device-to-device copy command (recordMemcpy())
   *   - kernel:  ONLY when `dispatch` is admitted on the slot device's engine
   *              (kernelspec::admitOnRegisteredLane — Level Zero registers its
   *              own KERNEL-flavor SPIR-V lane tables, LevelZeroOpLowerings.cpp's
   *              levelZeroMetadataTables, built from the shared
   *              spirvLaneTableTraits). One KERNEL
   *              command per stage of kernelspec::dispatchStages(dispatch,
   *              lane traits), in stage order, each launched on the grid
   *              kernelspec::stageSchedule(stage.rows, stage.lanes, limits)
   *              gives (Vulkan's vulkanStageSchedule contract). The program
   *              identity is the admitted artifact identity
   *              (kernelspec::admittedArtifactIdentity: engine, profile,
   *              slot, KernelSpec row) over the kernel operands' types,
   *              extents and strides, plus the program contract (kind,
   *              types, scalars, program fingerprint, stage plan). The
   *              native module/kernel artifact of each stage is compiled
   *              from the shared KERNEL-flavor compiler and retained by this
   *              handle. This call also builds the complete argument-
   *              ownership contract (tensor input/output device pointers,
   *              RUNTIME_STATE words, per-stage scratch, and the operand
   *              element-offset table); endCapture() still rejects the
   *              record when no producer kernel exists yet for a stage
   *              (putProgramKernel/putProgramArtifact), since that is the
   *              one piece this call cannot build itself.
   *
 * @param described The slot descriptor (a value: no pointers held)
 * @param dispatch  The central row dispatch for `described`
 * @param slotIndex Plan slot this program was recorded for; the runtime-state
 *                  refresh resolver resolves live values by it
 * @param randomState The slot's live RandomGenerator when the dispatch
 *                    declares GENERATOR runtime-state content. The words are
 *                    staged from it at record time (central
 *                    kernelspec::runtimeStateBytes), re-armed before every
 *                    replay (refreshRuntimeStateValues), and the generator
 *                    advances only after a successful replay
 *                    (markReplayOutputs) — never a stale draw.
 * @param inputSourceIndices,outputSlotIndices The slot's own wiring (as
 *                    NativeSlot::wiring/NativeDynamicShapePlan's caller
 *                    already derives it: ">=0" selects an internal producer
 *                    slot via outputSlots[idx]; "<0" selects a direct
 *                    external input via externalInputs[-(idx+1)" — same
 *                    encoding VulkanSegmentRecorder::recordOp reads off
 *                    NativeSlot::wiring and TpuReplayHandle::setProgram
 *                    stores). One entry per `inputs`/`outputs` element,
 *                    tagging each bound operand with its ORIGIN rather than
 *                    only its record-time NDArray*, so
 *                    refreshRuntimeStateValues() can re-resolve the live
 *                    array (and rebind its device pointer if it moved)
 *                    ahead of every later replay instead of trusting a
 *                    pointer that can dangle once this call returns.
 * @return true when the slot's commands are staged; false on any failure
 *         with lastRecordFailureReason() set. Nothing is staged on failure.
 */
  bool recordSlotProgram(const kernelspec::SlotDescriptor& described,
                         const kernelspec::RowDispatch& dispatch,
                         int slotIndex,
                         graph::RandomGenerator* randomState,
                         NDArray** inputs, int numInputs,
                         NDArray** outputs, int numOutputs,
                         const int* inputSourceIndices,
                         const int* outputSlotIndices);

  /**
   * Record a device-side memory barrier as the next staged command.
   * Appends a real zeCommandListAppendMemoryRangesBarrier to the mutable
   * command list at commit time.
   */
  bool recordBarrier();

  /**
   * Record a device-to-device copy as the next staged command.
   * Both pointers must be device allocations owned by this handle's context
   * (e.g. capture-workspace ranges); they are validated at commit time.
   */
  bool recordMemcpy(void* dst, const void* src, size_t bytes);

  /**
   * Producer surface: register the ze_kernel_handle_t a Level Zero lowering
   * compiled for stage `stageIndex` of the central program identity
   * `programId` (the identity recordSlotProgram() derives; see its doc). The
   * producer — the L0 analog of Hexagon's FusedKernelAbi lowering, owning
   * kernel creation (zeKernelCreate) and its lifetime — calls this once per
   * program stage; the handle borrows the kernel for command-list appends and
   * never destroys it. Passing nullptr removes the binding (a later commit
   * then fails with "levelzero_no_kernel_producer" again — never a silent
   * replay of a stale kernel).
   *
   * The group count of each staged command is already the stage's
   * kernelspec::stageSchedule gridX; the producer sets the matching group
   * size (the schedule's blockSize, recorded on the command) and walks
   * rowGroups with a grid-stride loop when rowGroups > gridX. Argument
   * binding follows the L0 analog of Hexagon's FusedKernelAbi mapping (one
   * zeKernelSetArgument per DispatchKernel input/output/runtime-state word,
   * then the stage's scratch) and is entirely the producer's concern.
   *
   * @param programId  Central program identity
   * @param stageIndex Stage of the program's kernelspec::dispatchStages plan
   * @param kernel     Borrowed ze_kernel_handle_t (nullptr = unproduce)
   */
  void putProgramKernel(uint64_t programId, int stageIndex, ze_kernel_handle_t kernel);
#if defined(HAVE_MLIR) && HAVE_MLIR
  // Transfer a produced module/kernel artifact to this handle. The handle
  // keeps it alive until after its command list is destroyed; replacing an
  // artifact referenced by a captured list is rejected.
  // Takes ownership only when true is returned; otherwise the caller retains
  // ownership. Artifacts are destroyed after the handle's command list/queue.
  bool putProgramArtifact(
      uint64_t programId, int stageIndex, LevelZeroKernelArtifact* artifact);
  // Transfers ownership to the caller; only valid when no command list/queue
  // can reference the artifact.
  LevelZeroKernelArtifact* takeProgramArtifact(
      uint64_t programId, int stageIndex);
  // The SPIR-V target receipt a fresh handle on `deviceOrdinal` binds when it
  // initializes its device, as the key=value fields levelZeroDeviceProfileReport()
  // appends after a device's profile fields: the bound canonical profile id,
  // flavor and SPIR-V version beside the SPIR-V version the device itself reports,
  // and whether recordSlotProgram()'s receipt gate admits a slot described on
  // `canonicalDeviceId` (the profile the device was classified into). Creates and
  // releases one handle; the leading field is receipt=bound or receipt=unbound.
  static std::string spirvTargetReceiptReport(int deviceOrdinal,
                                              const std::string& canonicalDeviceId);
#endif

  /**
   * Record a native kernel launch during capture phase.
   * Appends the kernel to the mutable command list and retrieves a
   * command ID that can be used for later mutation. This is the direct
   * native-handle path used by a caller that has already lowered the slot's
   * central program itself (e.g. a future Level Zero lane engine).
   *
   * @param kernel       Level Zero kernel handle
   * @param launchArgs   Thread group dimensions for the launch
   * @param outCommandId Output: mutable command ID for this launch
   * @return true if the kernel was appended and command ID retrieved
   */
  bool recordKernelLaunch(ze_kernel_handle_t kernel,
                          const ze_group_count_t* launchArgs,
                          uint64_t* outCommandId);

  /**
   * Update kernel arguments for a previously recorded command.
   * Uses zeCommandListUpdateMutableCommandsExp() to mutate the sealed
   * command list, then re-closes it for the next execution.
   *
   * @param commandId  Command ID from recordKernelLaunch()
   * @param kernel     Updated kernel handle (may have new argument bindings)
   * @param launchArgs Updated thread group dimensions (nullptr = keep existing)
   * @return true if mutation and re-close succeeded
   */
  bool updateKernelArgs(uint64_t commandId, ze_kernel_handle_t kernel,
                        const ze_group_count_t* launchArgs);

  /** Get the number of commands committed by the last endCapture(). */
  int getNumCommands() const { return numCommands_; }

  /** Number of commands staged in the pending (uncommitted) recording. */
  int pendingCommandCount() const {
    return static_cast<int>(pendingCommands_.size());
  }

  /** Why the most recent recordSlotProgram() or runtime-state refresh
   *  failed, or empty. */
  const std::string& lastRecordFailureReason() const {
    return lastRecordFailureReason_;
  }

  // ── Runtime-state refresh (hook #4, VulkanSegmentRecorder analog) ─────

  /**
   * A drawing command's live invocation values: this call's IArgs plus the
   * plan-bound generator for GENERATOR content (nullptr otherwise).
   */
  struct RuntimeStateValues {
    std::vector<LongType> iArgs;
    // The slot's CURRENT tArgs: a BOUND_WORDS operand's (ADR-0194) words.
    std::vector<double> tArgs;
    graph::RandomGenerator* generator = nullptr;
  };
  using RuntimeStateResolver =
      std::function<bool(int slotIndex, bool needsGenerator,
                         RuntimeStateValues& values)>;

  /**
   * Re-arm every recorded drawing command's staged words with THIS call's
   * live values before a replay (Vulkan
   * refreshRuntimeStateBindings contract): invalidate first, resolve each
   * consumer in record order, reject a source-class/policy drift by name
   * (needsRecaptureAfterFailedRefresh), materialize from an ordered staged
   * copy of the generator so consecutive drawing slots see sequential state,
   * and set the replay gate.
   *
   * Also re-resolves every recorded program's tensor operand bindings
   * (VulkanSegmentRecorder::refreshExternalInputBindings' contract, folded
   * into this one pass rather than a second method/call site): each
   * ProgramOperandBinding's `inputExternalIndex`/`inputInternalSlotIndex`/
   * `outputInternalSlotIndex` tag (set at recordSlotProgram() time from the
   * slot's own wiring) selects the CURRENT live array out of `externalInputs`
   * or `internalSlotOutputs` — never the NDArray* retained at record time,
   * which can dangle exactly like VulkanSegmentRecorder::OperandBinding's
   * dataBuffer can (a plan-cache checkout replayed under a different owner
   * than the one that captured it; a view-producer output sharing a closed
   * caller array's storage). Every operand's kernel argument is the device
   * copy operandMirrors_ recorded for it, which never moves: when the live
   * array's host buffer (`dataBuffer()->primary()`) is another one than the
   * mirror was staging, the mirror is retargeted to it
   * (LevelZeroBufferMirrors::retarget), so the sealed command list and its
   * bound arguments stay as recorded. A host buffer of another size, operands
   * recorded on one buffer that now live on two, or two mirrors whose host
   * ranges now overlap fail the refresh with needsRecaptureAfterFailedRefresh().
   *
   * Finally, re-reads every recorded program's operand element-offset table
   * from each (possibly just-refreshed) retained NDArray*'s own offset()
   * (never through `resolve` — a view's position is a fact of the NDArray
   * object, not a drawn runtime-state value) and re-arms its own replay
   * gate; this half can never fail on its own.
   *
   * Returns false with lastRecordFailureReason() on any runtime-state or
   * operand-binding failure — replay() then declines with stale staging,
   * or (for a tagged operand that now resolves to no live array at all) the
   * caller invalidates this segment's capture via
   * needsRecaptureAfterFailedRefresh(), exactly like a RUNTIME_STATE
   * descriptor drift.
   *
   * @param externalInputs,numExternalInputs The segment's THIS-call external
   *                    inputs, as passed to dispatchSegment — resolves every
   *                    `inputExternalIndex`-tagged operand.
   * @param internalSlotOutputs,numInternalSlotOutputs The plan's live
   *                    producer-slot outputs (NativeDynamicShapePlan's
   *                    outputSlots_/totalOutputSlots_) — resolves every
   *                    `inputInternalSlotIndex`/`outputInternalSlotIndex`-
   *                    tagged operand.
   */
  bool refreshRuntimeStateValues(const RuntimeStateResolver& resolve,
                                 NDArray** externalInputs, int numExternalInputs,
                                 NDArray** internalSlotOutputs, int numInternalSlotOutputs);

  /** A refresh failure asked for a fresh recording (descriptor drift). */
  bool needsRecaptureAfterFailedRefresh() const {
    return runtimeStateNeedsRecapture_;
  }

  /**
   * Publish a successful replay: advance each drawing command's live
   * generator by its central draw count, in record order (exactly as the
   * staged copies advanced in refreshRuntimeStateValues), then invalidate
   * the staged words — the next replay requires refreshRuntimeStateValues()
   * first. Also invalidates the operand element-offset replay gate the same
   * way. A no-op for whichever half (runtime-state / operand offsets) has
   * nothing recorded or was already published.
   */
  void markReplayOutputs();

  /** Get the Level Zero device handle. */
  ze_device_handle_t getDevice() const { return device_; }

  /** Get the Level Zero context handle. */
  ze_context_handle_t getContext() const { return context_; }

 private:
  ReplayState state_;
  int deviceId_;

  // Level Zero handles (lazily initialized in beginCapture). driver_, device_ and context_ are borrowed from
  // LevelZeroDeviceRuntime (the device's one shared context, never destroyed here); the queue, list and events are
  // this handle's own.
  ze_driver_handle_t driver_ = nullptr;
  ze_context_handle_t context_ = nullptr;
  ze_device_handle_t device_ = nullptr;
  ze_command_list_handle_t cmdList_ = nullptr;
  ze_command_queue_handle_t cmdQueue_ = nullptr;
  ze_event_pool_handle_t eventPool_ = nullptr;
  ze_event_handle_t completionEvent_ = nullptr;
  // The device copies of every operand's host buffer the recording binds: the Level Zero chip's DataBuffers are
  // host-only (special() is null), so each tensor argument is a mirror, uploaded ahead of the recorded work,
  // downloaded after it, and staged host<->USM around every replay.
  LevelZeroBufferMirrors operandMirrors_;
  // zeDeviceGetComputeProperties (initDevice): the group-count ceiling a
  // stageSchedule clamps gridX to, and the group-size ceiling used when the
  // slot's central DeviceProfile names no maxWorkgroupSize.
  uint32_t maxGroupCountX_ = 1;
  uint32_t maxTotalGroupSize_ = 0;
  // Selected from this device's advertised compute queue groups and shared by
  // queue and command-list creation; never assume a fixed ordinal.
  int32_t computeQueueGroupOrdinal_ = -1;

  int replayCount_ = 0;
  int numCommands_ = 0;

  // Track device memory allocations for cleanup
  std::vector<void*> deviceAllocations_;

  // Track host memory allocations for cleanup
  std::vector<void*> hostAllocations_;

  // ── Central slot-command recording state ──────────────────────────────

  // One staged command of the pending recording. The pending list is the
  // transactional accumulator: endCapture() replays it into the real Level
  // Zero command list and only a fully successful pass transitions the
  // handle to CAPTURED. A failed staging leaves state_ == CAPTURING with
  // nothing appended, so the caller aborts cleanly.
  struct PendingCommand {
    enum class Kind : uint8_t { KERNEL = 0, BARRIER, MEMCPY } kind = Kind::BARRIER;
    // KERNEL: the central program identity this command replays; BARRIER:
    // scope byte count; MEMCPY: exact copy length.
    uint64_t programId = 0;
    size_t bytes = 0;
    // MEMCPY endpoints (device allocations inside this context).
    void* dst = nullptr;
    const void* src = nullptr;
    // KERNEL: the stage of the program's kernelspec::dispatchStages plan this
    // command launches (the kernel cache holds one kernel per stage).
    int stageIndex = 0;
    // KERNEL: the stage's kernelspec::stageSchedule -- group count gridX,
    // group size blockSize, and the rowGroups a gridX < rowGroups launch
    // walks with a grid-stride loop.
    uint32_t groupCountX = 1;
    uint32_t groupCountY = 1;
    uint32_t groupCountZ = 1;
    uint32_t groupSizeX = 1;
    uint64_t rowGroups = 1;
    // KERNEL: number of kernel arguments the stage binds (tensor inputs +
    // outputs + runtime-state words + the stage's scratch). Recording-level
    // ABI bookkeeping only; the Level Zero lane engine sets the real values.
    uint32_t kernelArgs = 0;
    // KERNEL: the exact argument-index layout commitPendingCommands binds,
    // set once at record time from the same DispatchKernel/KernelStages the
    // program compiled from: arg [0, numInputs) are tensor inputs, [numInputs,
    // numInputs+stateCount) are RUNTIME_STATE words, [+stateCount, +numOutputs)
    // are tensor outputs, [+numOutputs, +scratchCount) are this stage's own
    // scratch (scratchPointers, in kernelspec::KernelStage::scratch order),
    // and the one trailing argument (index kernelArgs-1) is the operand
    // element-offset table.
    uint32_t numInputs = 0;
    uint32_t numOutputs = 0;
    uint32_t stateCount = 0;
    uint32_t scratchCount = 0;
    // KERNEL: this stage's own scratch device pointers, resolved from
    // programScratchCache_ at record time (one allocation per (program,
    // global scratch index), shared by every stage that references it).
    std::vector<void*> scratchPointers;
    // Until every central operand, offset-table entry, runtime-state word,
    // scratch allocation and replay refresh has an owner, the command is
    // compiled but not launchable. commitPendingCommands fails closed.
    bool argumentsBound = false;
  };

  // Transactional accumulator (FunctionalReplayRecorder pattern): commands
  // land here during capture; endCapture() is the only commit.
  std::vector<PendingCommand> pendingCommands_;

  // The mutable command ID for each committed KERNEL command, indexed by
  // committed kernel order (updateKernelArgs() input).
  std::vector<uint64_t> committedCommandIds_;

  // Central compiled-kernel cache: one ze_kernel_handle_t per (program
  // identity, stage), keyed by stageKernelKey(). Owned artifacts retain the
  // module/kernel lifetime. Raw handles inserted via putProgramKernel remain
  // borrowed. Argument binding is a separate commit gate.
  std::unordered_map<uint64_t, ze_kernel_handle_t> programKernelCache_;
#if defined(HAVE_MLIR) && HAVE_MLIR
  // Owning raw pointers, deleted explicitly during cleanup after queue/list
  // teardown and before destroying the Level Zero context.
  std::unordered_map<uint64_t, LevelZeroKernelArtifact*> ownedProgramArtifacts_;
  std::string spirvProfileDeviceId_;
  kernelspec::SpirvTargetProfile spirvTargetProfile_;
  bool hasSpirvTargetProfile_ = false;
#endif

  // Detail for the most recent recordSlotProgram() failure.
  std::string lastRecordFailureReason_;

  // ── Runtime-state staging (hook #4) ────────────────────────────────────

  // One recorded dispatch that reads RUNTIME_STATE, in record order: its
  // RowDispatch (the one definition of the operand contents and of the
  // advance, RowDispatch.h section 2b), its plan slot, and the live
  // generator resolved at record/refresh time (invocation-only; advanced
  // post-success, then dropped — Vulkan RuntimeConsumer lifecycle).
  struct RuntimeStateCommand {
    uint32_t commandIndex = 0;
    kernelspec::RowDispatch dispatch;
    int slotIndex = -1;
    bool hasGenerator = false;
    graph::RandomGenerator* liveGenerator = nullptr;
  };

  // One staged RUNTIME_STATE operand of a drawing command: recorder-owned
  // device words plus a persistent host staging whose bytes the committed
  // host->device copy carries ahead of every replay. Both allocations live
  // until the next recording or shutdown (replay is synchronous, so the
  // copy's host source is always valid while the list can execute).
  struct ProgramOperandBinding {
    uint64_t programId = 0;
    int slotIndex = -1;
    // The pending-command range every KERNEL stage of this recordSlotProgram()
    // call occupies; commitPendingCommands binds this SAME operand/offset-
    // table data to each of those stage commands.
    uint32_t commandIndex = 0;
    uint32_t commandCount = 1;
    // dispatch.runtimeState.size() at record time -- the offset table's
    // RUNTIME_STATE entries (always 0) sit between the input and output
    // entries at this width, mirroring DispatchKernel's own argument order.
    uint32_t stateCount = 0;
    std::vector<NDArray*> inputs;
    std::vector<NDArray*> outputs;
    std::vector<void*> inputAddresses;
    std::vector<void*> outputAddresses;
    std::vector<size_t> inputByteLengths;
    std::vector<size_t> outputByteLengths;
    std::vector<kernelspec::SlotOperand> inputDescriptors;
    std::vector<kernelspec::SlotOperand> outputDescriptors;
    // Plan origin tag for each inputs[]/outputs[] occurrence, one entry per
    // element -- same "-(source+1) external, >=0 internal" encoding
    // VulkanSegmentRecorder::OperandBinding/OperandOffsetSource use, but
    // split into two parallel -1-sentineled vectors here instead of one
    // signed field, to stay index-aligned with `inputs`/`inputAddresses`/
    // `outputs`/`outputAddresses` above. -1 in both for a given index means
    // untagged (never refreshed; the record-time address/array is kept).
    // Outputs are never external (an op's output always writes to slot-
    // owned storage, even when later aliased out), so there is no
    // outputExternalIndex. Set once at recordSlotProgram() time from the
    // caller's slot.wiring.inputSourceIndices/outputSlotIndices; read by
    // refreshRuntimeStateValues() ahead of every later replay.
    std::vector<int> inputExternalIndex;
    std::vector<int> inputInternalSlotIndex;
    std::vector<int> outputInternalSlotIndex;
    // The mutable command ID endCapture()/commitPendingCommands() assigned
    // to each of this program's committed stage commands, in stage order
    // (parallel to the [commandIndex, commandIndex+commandCount) range
    // above). zeKernelSetArgumentValue only takes effect at the next
    // zeCommandListClose(); once the list is sealed, rebinding a changed
    // tensor address requires zeCommandListUpdateMutableCommandsExp against
    // the exact command ID, which only the committing commit pass can hand
    // back (recordKernelLaunch()'s outCommandId).
    std::vector<uint64_t> stageMutableCommandIds;
    // Operand element-offset table (ADR-0141 "runtime operand offsets"): one
    // little-endian i64 per argument above (inputs, then RUNTIME_STATE, then
    // outputs), refreshed from each retained NDArray*'s own offset() ahead of
    // every replay (refreshRuntimeStateValues) so a view whose position moves
    // every decode step is never a reason to recompile. Freed by
    // releaseProgramOperandBindings().
    void* offsetTableDeviceWords = nullptr;
    void* offsetTableHostStaging = nullptr;
    uint32_t offsetTableBytes = 0;
  };

  struct RuntimeStateBinding {
    // The drawing dispatch's first stage command; the words are copied
    // host->device ahead of it and bound to all `commandCount` stage
    // commands of that dispatch.
    uint32_t commandIndex = 0;
    uint32_t commandCount = 1;
    uint32_t argIndex = 0;  // central DispatchKernel ABI index (inputs + ordinal)
    size_t operandOrdinal = 0;
    void* deviceWords = nullptr;  // zeMemAllocDevice, freed here
    void* hostStaging = nullptr;  // zeMemAllocHost, freed here
    uint32_t bytes = 0;
  };

  std::vector<RuntimeStateCommand> runtimeStateCommands_;
  std::vector<RuntimeStateBinding> runtimeStateBindings_;
  std::vector<ProgramOperandBinding> programOperandBindings_;
  // Central scratch workspace: one device allocation per (programId, global
  // scratch index), keyed by the same FNV scheme as programKernelCache_,
  // shared by every stage of every recording that references it (Vulkan
  // scratchBindings_'s "allocated once for the program" contract). Freed in
  // cleanup(), alongside programKernelCache_ -- not per-recording, since a
  // later recordSlotProgram() of the identical program identity reuses it.
  std::unordered_map<uint64_t, void*> programScratchCache_;
  // ADR-0194 section 6d: the owner of every program-derived cache key above (stageKernelKey, scratchCacheKey): the
  // program identity's SHA-256 and the stage or scratch index. A key a different identity derives fails the record
  // closed (levelzero_program_identity_collision) instead of serving that program's kernel or scratch. Cleared with
  // the caches in cleanup().
  std::unordered_map<uint64_t, std::string> programKeyOwners_;
  // Replay gate: staging holds unsent words (set by record/refresh, cleared
  // by markReplayOutputs). replay() declines a stale command list rather
  // than replaying old draws.
  bool runtimeStatePending_ = false;
  bool runtimeStateNeedsRecapture_ = false;
  // Same replay gate as runtimeStatePending_, for programOperandBindings_'s
  // operand element-offset tables: set once at record time (the record-time
  // offsets are valid for the first replay), cleared by markReplayOutputs(),
  // re-armed only by refreshRuntimeStateValues().
  bool operandOffsetPending_ = false;
  // The staged generator copies the last complete refreshRuntimeStateValues()
  // bound; markReplayOutputs() commits them after a successful replay. The
  // one source of the live advance.
  kernelspec::RuntimeStateStaging pendingStaging_;

  // Free every staged word allocation and forget the consumers (fresh
  // recording or shutdown; nothing is in flight on either path).
  void releaseRuntimeStateStaging();

  // Free every programOperandBindings_ offset-table allocation and clear the
  // vector (fresh recording or shutdown; mirrors releaseRuntimeStateStaging).
  void releaseProgramOperandBindings();

  // Transactional record: drop the bindings a failed recordSlotProgram()
  // staged for its command. Earlier commands keep theirs — the caller
  // aborts the whole capture, whose beginCapture() clears the rest.
  void discardRuntimeStateBindingsFrom(size_t first);

  // Commit the pending recording into the real command list. Returns false
  // and leaves the list empty on failure (nothing published).
  bool commitPendingCommands();

  /**
   * Initialize Level Zero driver, device, context, command queue, and event.
   * Called lazily on first beginCapture() or allocateWorkspace(). Once the
   * device and its compute queue group are resolved, it measures this device's
   * SPIR-V target receipt and binds it (setSpirvTargetProfile) before any
   * context-owned object exists, so a device that cannot be targeted fails here
   * with lastRecordFailureReason() set and leaves no partial context behind.
   * @return true if all Level Zero objects were created successfully
   */
  bool initDevice();

#if defined(HAVE_MLIR) && HAVE_MLIR
  /**
   * Install the SPIR-V target receipt of THIS device: the canonical profile id
   * recordSlotProgram() admits slots against and the KERNEL-flavor target the
   * shared compiler lowers them for. Called by initDevice() alone, with the
   * profile and SPIR-V version measured on device_ itself
   * (LevelZeroKernelProducer::measureTargetProfile); no default or
   * vendor-derived profile is ever synthesized.
   */
  bool setSpirvTargetProfile(
      const std::string& canonicalDeviceId,
      const kernelspec::SpirvTargetProfile& profile);

  // True when the bound receipt covers a slot described on `canonicalDeviceId`:
  // a receipt is bound, it names that profile, and it is KERNEL flavor.
  // recordSlotProgram()'s gate and spirvTargetReceiptReport() evaluate this one
  // predicate.
  bool spirvTargetReceiptCovers(const std::string& canonicalDeviceId) const;
#endif

  /**
   * Destroy all Level Zero handles in reverse creation order.
   * Safe to call multiple times (handles are nulled after destruction).
   */
  void cleanup();
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_LEVELZERO
#endif  // LIBND4J_LEVELZERO_REPLAY_HANDLE_H
