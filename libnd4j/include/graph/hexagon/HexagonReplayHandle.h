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

#ifndef LIBND4J_HEXAGON_REPLAY_HANDLE_H
#define LIBND4J_HEXAGON_REPLAY_HANDLE_H

#include <system/common.h>

#ifdef HAVE_HEXAGON_MLIR

#include <graph/GraphReplayHandle.h>
#include <graph/GraphBackendCommon.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sd {
namespace graph {

/**
 * Hexagon NPU implementation of GraphReplayHandle.
 *
 * Records the segment's central range program — the ONE module
 * HexagonIRBuilder serialized from the admitted range's central
 * RowDispatch/KernelSpec program and HexagonRuntimeManager compiled or
 * imported (the same kernel HexagonGraphBackend dispatches directly):
 *   1. beginCapture(): open the capture window, lazily initialize the NPU device
 *   2. recordSegment(kernelHandle, npuContext, argMappings, start, end) per
 *      admitted segment; the recording holds the kernel handle and its
 *      FusedKernelAbi argument mapping, never raw argument pointers
 *   3. endCapture(): seal the command list
 *   4. finalize(): validate the recorded kernels and transition to READY
 *   5. bindReplayArrays(...); replay(): re-resolve every argument from the
 *      caller's live arrays through the shared FusedKernelAbi, submit, and
 *      wait for completion
 *
 * The workspace uses TCM (Tightly Coupled Memory) for staging buffers
 * between DDR and HVX vector operations. DMA operations manage transfers
 * between DDR and TCM.
 */
class SD_LIB_EXPORT HexagonReplayHandle : public GraphReplayHandle {
 public:
  explicit HexagonReplayHandle(int deviceId = 0);
  ~HexagonReplayHandle() override;

  // Non-copyable
  HexagonReplayHandle(const HexagonReplayHandle&) = delete;
  HexagonReplayHandle& operator=(const HexagonReplayHandle&) = delete;

  // ── GraphReplayHandle interface ───────────────────────────────────────

  /**
   * Begin capturing operations into an NPU command list.
   * Creates the command list and transitions to CAPTURING state.
   * @param stream Ignored for Hexagon NPU (command lists are explicit)
   * @return true if the command list was created successfully
   */
  bool beginCapture(void* stream) override;

  /**
   * End capturing by sealing the command list.
   * After sealing, no more commands can be appended.
   * @param stream Ignored for Hexagon NPU
   * @return true if the command list was sealed successfully
   */
  bool endCapture(void* stream) override;

  /**
   * Finalize the captured command list for replay.
   * Validates the recorded commands and transitions from CAPTURED to READY.
   * @return true if the handle is in a valid state for replay
   */
  bool finalize() override;

  /**
   * Replay the captured command list on the NPU.
   * Submits the sealed command list and waits for completion.
   * @param stream Ignored for Hexagon NPU (uses internal NPU scheduling)
   * @return true if execution completed successfully
   */
  bool replay(void* stream) override;

  ReplayState getState() const override;
  ReplayStatistics getStatistics() const override;
  const char* backendName() const override { return "Hexagon NPU"; }

  // ── Live replay bindings ─────────────────────────────────────────────

  /**
   * Supply THIS replay call's live arrays. Every replay re-resolves the
   * recorded kernel's arguments from exactly these arrays through the shared
   * FusedKernelAbi, so a caller passes its current externalInputs and
   * outputSlots before replay(stream) — the same fresh-resolution contract
   * as CUDA graph replay and VulkanSegmentRecorder::refreshExternalInputBindings.
   * The arrays are borrowed for the replay call only; no pointer is stored
   * past replay's return.
   */
  void bindReplayArrays(NDArray** externalInputs, int numExternalInputs,
                        NDArray** outputSlots, int totalOutputSlots) {
    replayExternalInputs_ = externalInputs;
    replayNumExternalInputs_ = numExternalInputs;
    replayOutputSlots_ = outputSlots;
    replayTotalOutputSlots_ = totalOutputSlots;
  }

  /**
   * Supply THIS replay call's staged RUNTIME_STATE inputs (the kernel's typed
   * runtime inputs, after its ordinary inputs, in member then operand order;
   * HexagonGraphBackend stages them through kernelspec::RuntimeStateStaging).
   * Borrowed for the replay call only; nullptr binds none. A recorded segment
   * replays only with exactly the runtime input count it was recorded with.
   */
  void bindReplayRuntimeInputs(const std::vector<NDArray*>* runtimeInputs) {
    replayRuntimeInputs_ = runtimeInputs;
  }

  // ── Workspace management ──────────────────────────────────────────────

  bool allocateWorkspace(size_t bytes, int deviceId = 0,
                         void* registryPtr = nullptr, int segIdx = 0) override;
  void releaseWorkspace(void* registryPtr = nullptr, int segIdx = 0) override;
  void freeHostPointers() override;

  // ── Segment recording ──────────────────────────────────────────────────

  /**
   * Record one admitted segment's compiled kernel for replay.
   *
   * The recorded unit is the central range program, not a hexagon-private
   * recipe: `kernelHandle` is the module HexagonIRBuilder serialized from the
   * central RowDispatch/KernelSpec program of the admitted [startSlot,
   * endSlot] range (CpuIRBuilder over the CPU-MLIR lane tables) and
   * HexagonRuntimeManager compiled or imported, exactly the handle
   * HexagonGraphBackend dispatches directly. Playback re-resolves every
   * argument from the caller's live arrays through the shared
   * FusedKernelAbi (bindFusedKernelArguments / FusedKernelArguments::pack,
   * graph/FusedKernelAbi.h) on every replay, so no argument pointer is ever
   * baked into the recording — the same live-rebind contract as CUDA graph
   * replay and VulkanSegmentRecorder::refreshExternalInputBindings.
   *
   * @param kernelHandle Compiled or AOT-imported kernel from
   *                     HexagonRuntimeManager (must stay valid for the
   *                     handle's lifetime; HexagonGraphBackend's cache owns
   *                     and pins it)
   * @param npuContext   Device context the kernel was compiled/loaded on
   * @param argMappings  The kernel's argument mapping (buildArgMappings
   *                     order); resolves the live arrays at replay
   * @param startSlot    First slot of the recorded segment range
   * @param endSlot      Last slot of the recorded segment range (inclusive)
   * @param runtimeInputCount The kernel's typed RUNTIME_STATE inputs, which
   *                     every replay binds through bindReplayRuntimeInputs
   * @return true if the command was recorded (state CAPTURING, arguments
   *         bindable); false on any failure with `lastRecordFailureReason`
   *         set — the caller aborts capture and falls back to direct
   *         dispatch rather than keeping a partial recording.
   */
  bool recordSegment(void* kernelHandle, void* npuContext,
                     const std::vector<ArgMapping>& argMappings,
                     int startSlot, int endSlot, size_t runtimeInputCount = 0);

  /** Why the most recent recordSegment() failed, or empty. */
  const std::string& lastRecordFailureReason() const {
    return lastRecordFailureReason_;
  }

  /**
   * True when the most recent replay() attempt submitted at least one
   * kernel dispatch before failing. A caller must never re-execute the
   * segment through another path in that case: the recording's effects are
   * already (partially) applied, and re-running the same range would
   * double-apply in-place, scatter and RNG effects.
   */
  bool lastReplayStartedWork() const { return lastReplayStartedWork_; }

  /** Get the number of recorded segment commands. */
  int getRecordedSegmentCount() const;

  /** Get the number of recorded commands (DMA + kernel dispatches). */
  int getNumCommands() const { return numCommands_; }

  /** Get the NPU device ID. */
  int getDeviceId() const { return deviceId_; }

  /** Get the TCM allocation list (for diagnostics). */
  const std::vector<void*>& getTcmAllocations() const { return tcmAllocations_; }

  /** Get the DDR allocation list (for diagnostics). */
  const std::vector<void*>& getDdrAllocations() const { return ddrAllocations_; }

 private:
  ReplayState state_;
  int deviceId_;

  // NPU handles (lazily initialized in beginCapture)
  void* npuContext_ = nullptr;     // Opaque NPU device context
  void* commandList_ = nullptr;    // Opaque NPU command list

  int replayCount_ = 0;
  int numCommands_ = 0;

  // Detail for the most recent recordSegment() failure.
  std::string lastRecordFailureReason_;

  // The recorded segment: one central range-program kernel over the shared
  // FusedKernelAbi. Recorded once during capture; replay re-binds every
  // argument from the caller's live arrays (no pointer is baked).
  struct RecordedSegment {
    void* kernelHandle = nullptr;                 // HexagonRuntimeManager kernel
    void* npuContext = nullptr;                   // device the kernel lives on
    std::vector<ArgMapping> argMappings;          // buildArgMappings order
    int startSlot = -1;
    int endSlot = -1;
    size_t runtimeInputCount = 0;                 // typed RUNTIME_STATE inputs after the ordinary inputs
  };
  std::vector<RecordedSegment> recordedSegments_;

  // THIS replay call's live arrays (bindReplayArrays); borrowed, never owned.
  NDArray** replayExternalInputs_ = nullptr;
  int replayNumExternalInputs_ = 0;
  NDArray** replayOutputSlots_ = nullptr;
  int replayTotalOutputSlots_ = 0;
  // THIS replay call's staged RUNTIME_STATE inputs (bindReplayRuntimeInputs); borrowed, never owned.
  const std::vector<NDArray*>* replayRuntimeInputs_ = nullptr;

  // Set when the most recent replay() submitted at least one dispatch before
  // failing (lastReplayStartedWork). Reset by beginCapture and every replay.
  bool lastReplayStartedWork_ = false;

  // Track TCM allocations for cleanup
  std::vector<void*> tcmAllocations_;

  // Track DDR allocations for cleanup
  std::vector<void*> ddrAllocations_;

  /**
   * Initialize the NPU device via HexagonRuntimeManager.
   * Called lazily on first beginCapture().
   * @return true if the NPU device was initialized successfully
   */
  bool initDevice();

  /**
   * Destroy all NPU handles and free allocations in reverse creation order.
   * Safe to call multiple times (handles are nulled after destruction).
   */
  void cleanup();
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_HEXAGON_MLIR
#endif  // LIBND4J_HEXAGON_REPLAY_HANDLE_H
