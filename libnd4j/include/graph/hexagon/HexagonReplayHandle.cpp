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

#ifdef HAVE_HEXAGON_MLIR

#include <graph/hexagon/HexagonReplayHandle.h>
#include <graph/hexagon/HexagonRuntimeManager.h>
#include <graph/FusedKernelAbi.h>
#include <graph/DspDiagnostics.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace sd {
namespace graph {

// ── Constructor / Destructor ────────────────────────────────────────────────

HexagonReplayHandle::HexagonReplayHandle(int deviceId)
    : state_(ReplayState::EMPTY),
      deviceId_(deviceId) {
}

HexagonReplayHandle::~HexagonReplayHandle() {
  // Release workspace if still allocated
  if (captureWorkspacePtr_ != nullptr && npuContext_ != nullptr) {
    HexagonRuntimeManager::getInstance().freeTcm(npuContext_, captureWorkspacePtr_);
    captureWorkspacePtr_ = nullptr;
    captureWorkspaceBytes_ = 0;
  }

  // Free pinned host pointers
  freeHostPointers();

  // Destroy all NPU handles
  cleanup();
}

// ── Device Initialization ───────────────────────────────────────────────────

bool HexagonReplayHandle::initDevice() {
  if (npuContext_ != nullptr) return true;  // Already initialized

  auto& runtime = HexagonRuntimeManager::getInstance();
  if (!runtime.isAvailable()) {
    DSP_DIAG(EXECUTE, "HexagonReplayHandle::initDevice: runtime not available");
    return false;
  }

  int deviceCount = runtime.getDeviceCount();
  if (deviceId_ >= deviceCount) {
    DSP_DIAG(EXECUTE, "HexagonReplayHandle::initDevice: deviceId %d >= deviceCount %d",
             deviceId_, deviceCount);
    return false;
  }

  npuContext_ = runtime.initDevice(deviceId_);
  if (npuContext_ == nullptr) {
    DSP_DIAG(EXECUTE, "HexagonReplayHandle::initDevice: failed to init device %d",
             deviceId_);
    return false;
  }

  DSP_DIAG(EXECUTE, "HexagonReplayHandle::initDevice: device %d initialized, ctx=%p",
           deviceId_, npuContext_);
  return true;
}

// ── Capture Lifecycle ───────────────────────────────────────────────────────

bool HexagonReplayHandle::beginCapture(void* /*stream*/) {
  if (state_ != ReplayState::EMPTY && state_ != ReplayState::ERRORED) {
    DSP_DIAG(EXECUTE, "HexagonReplayHandle::beginCapture: invalid state %d",
             static_cast<int>(state_));
    return false;
  }

  // Lazy initialization of NPU device
  if (!initDevice()) {
    state_ = ReplayState::ERRORED;
    return false;
  }

  // Clear any previously recorded commands
  recordedSegments_.clear();
  lastRecordFailureReason_.clear();
  numCommands_ = 0;

  state_ = ReplayState::CAPTURING;

  DSP_DIAG(EXECUTE, "HexagonReplayHandle::beginCapture: command list recording "
           "started on device %d", deviceId_);
  return true;
}

bool HexagonReplayHandle::endCapture(void* /*stream*/) {
  if (state_ != ReplayState::CAPTURING) {
    DSP_DIAG(EXECUTE, "HexagonReplayHandle::endCapture: not capturing (state %d)",
             static_cast<int>(state_));
    return false;
  }

  if (recordedSegments_.empty()) {
    DSP_DIAG(EXECUTE, "HexagonReplayHandle::endCapture: no segment recorded");
    lastRecordFailureReason_ = "capture sealed with no recorded segment";
    state_ = ReplayState::ERRORED;
    return false;
  }

  // Seal the command list — no more appends allowed
  state_ = ReplayState::CAPTURED;
  DSP_DIAG(EXECUTE, "HexagonReplayHandle::endCapture: command list sealed with "
           "%d segment command(s)", numCommands_);
  return true;
}

bool HexagonReplayHandle::finalize() {
  if (state_ == ReplayState::READY) return true;  // Already finalized

  if (state_ != ReplayState::CAPTURED) {
    DSP_DIAG(EXECUTE, "HexagonReplayHandle::finalize: not captured (state %d)",
             static_cast<int>(state_));
    return false;
  }

  // Validate all recorded segment kernels are still valid
  for (const auto& seg : recordedSegments_) {
    if (seg.kernelHandle == nullptr) {
      DSP_DIAG(EXECUTE, "HexagonReplayHandle::finalize: null kernel handle in "
               "recorded segment [%d, %d]", seg.startSlot, seg.endSlot);
      lastRecordFailureReason_ = "finalize: null kernel handle";
      state_ = ReplayState::ERRORED;
      return false;
    }
  }

  state_ = ReplayState::READY;

  DSP_DIAG(EXECUTE, "HexagonReplayHandle::finalize: ready for replay "
           "(%d segment command(s))", numCommands_);
  return true;
}

// ── Segment Recording ───────────────────────────────────────────────────────

bool HexagonReplayHandle::recordSegment(void* kernelHandle, void* npuContext,
                                        const std::vector<ArgMapping>& argMappings,
                                        int startSlot, int endSlot, size_t runtimeInputCount) {
  if (state_ != ReplayState::CAPTURING) {
    DSP_DIAG(EXECUTE, "HexagonReplayHandle::recordSegment: not capturing (state %d)",
             static_cast<int>(state_));
    lastRecordFailureReason_ = "recordSegment: not capturing";
    return false;
  }

  if (kernelHandle == nullptr) {
    DSP_DIAG(EXECUTE, "HexagonReplayHandle::recordSegment: null kernel handle");
    lastRecordFailureReason_ = "recordSegment: null kernel handle";
    return false;
  }

  if (argMappings.empty()) {
    DSP_DIAG(EXECUTE, "HexagonReplayHandle::recordSegment: empty argument mapping "
             "for segment [%d, %d]", startSlot, endSlot);
    lastRecordFailureReason_ = "recordSegment: no kernel arguments mapped";
    return false;
  }

  RecordedSegment seg;
  seg.kernelHandle = kernelHandle;
  seg.npuContext = npuContext;
  seg.argMappings = argMappings;
  seg.startSlot = startSlot;
  seg.endSlot = endSlot;
  seg.runtimeInputCount = runtimeInputCount;
  recordedSegments_.push_back(std::move(seg));
  numCommands_++;

  DSP_DIAG(EXECUTE, "HexagonReplayHandle::recordSegment: segment [%d, %d] recorded "
           "(kernel=%p, %zu mapped argument(s), command #%d)",
           startSlot, endSlot, kernelHandle, argMappings.size(), numCommands_);
  return true;
}

bool HexagonReplayHandle::replay(void* /*stream*/) {
  lastReplayStartedWork_ = false;
  if (state_ != ReplayState::READY) {
    DSP_DIAG(EXECUTE, "HexagonReplayHandle::replay: not ready (state %d)",
             static_cast<int>(state_));
    return false;
  }

  if (npuContext_ == nullptr) {
    DSP_DIAG(EXECUTE, "HexagonReplayHandle::replay: null NPU context");
    state_ = ReplayState::ERRORED;
    return false;
  }

  auto& runtime = HexagonRuntimeManager::getInstance();

  // Execute all recorded segment commands in order. Every replay re-resolves
  // the kernel's arguments from the caller's live arrays through the shared
  // FusedKernelAbi — no recorded pointer is ever reused (the same contract as
  // CUDA graph replay's fresh externalInputs resolution and Vulkan's
  // refreshExternalInputBindings).
  void* lastDispatchContext = nullptr;
  for (const auto& seg : recordedSegments_) {
    if (seg.kernelHandle == nullptr) {
      DSP_DIAG(EXECUTE, "HexagonReplayHandle::replay: null kernel handle for "
               "segment [%d, %d]", seg.startSlot, seg.endSlot);
      state_ = ReplayState::ERRORED;
      return false;
    }

    // Dispatch on the context the kernel was compiled/loaded on — the same
    // context the direct path uses; completion is waited on below, on this
    // exact context.
    void* context = seg.npuContext != nullptr ? seg.npuContext : npuContext_;
    if (context == nullptr) {
      DSP_DIAG(EXECUTE, "HexagonReplayHandle::replay: segment [%d, %d] has no NPU "
               "context", seg.startSlot, seg.endSlot);
      state_ = ReplayState::ERRORED;
      return false;
    }

    // Live argument binding: the caller re-resolved externalInputs and
    // outputSlots for THIS replay call before invoking replay(stream); the
    // mappings name the arrays. FusedKernelArguments holds the packed
    // descriptors for the duration of the dispatch.
    std::vector<NDArray*> inputs;
    std::vector<NDArray*> outputs;
    std::string bindReason;
    if (!bindFusedKernelArguments(seg.argMappings, replayExternalInputs_,
                                  replayNumExternalInputs_, replayOutputSlots_,
                                  replayTotalOutputSlots_, &inputs, &outputs,
                                  &bindReason)) {
      DSP_DIAG(EXECUTE, "HexagonReplayHandle::replay: segment [%d, %d] argument "
               "binding failed: %s", seg.startSlot, seg.endSlot, bindReason.c_str());
      state_ = ReplayState::ERRORED;
      return false;
    }
    // The kernel's typed RUNTIME_STATE inputs follow its ordinary inputs (the fused ABI): THIS call's
    // staged words, exactly as many as the recording's kernel takes.
    const size_t runtimeBound = replayRuntimeInputs_ == nullptr ? 0 : replayRuntimeInputs_->size();
    if (runtimeBound != seg.runtimeInputCount) {
      DSP_DIAG(EXECUTE, "HexagonReplayHandle::replay: segment [%d, %d] takes %zu runtime-state inputs; "
               "%zu were bound", seg.startSlot, seg.endSlot, seg.runtimeInputCount, runtimeBound);
      state_ = ReplayState::ERRORED;
      return false;
    }
    if (replayRuntimeInputs_ != nullptr)
      inputs.insert(inputs.end(), replayRuntimeInputs_->begin(), replayRuntimeInputs_->end());
    FusedKernelArguments arguments;
    if (!arguments.pack(inputs, outputs)) {
      DSP_DIAG(EXECUTE, "HexagonReplayHandle::replay: segment [%d, %d] argument "
               "packing failed: an addressed span does not fit int64",
               seg.startSlot, seg.endSlot);
      state_ = ReplayState::ERRORED;
      return false;
    }
    std::vector<void*>& kernelArgs = arguments.entries();

    // From here on this replay has started device work: a failure is a
    // post-start failure, never a pre-execution rejection.
    lastReplayStartedWork_ = true;
    if (!runtime.dispatchKernel(context, seg.kernelHandle, kernelArgs.data(),
                                static_cast<int>(kernelArgs.size()))) {
      DSP_DIAG(EXECUTE, "HexagonReplayHandle::replay: segment [%d, %d] dispatch "
               "failed", seg.startSlot, seg.endSlot);
      state_ = ReplayState::ERRORED;
      return false;
    }
    lastDispatchContext = context;
  }

  // Wait for all NPU operations to complete — on the context the kernels were
  // dispatched to.
  if (!runtime.waitForCompletion(lastDispatchContext != nullptr
                                     ? lastDispatchContext : npuContext_)) {
    DSP_DIAG(EXECUTE, "HexagonReplayHandle::replay: waitForCompletion failed");
    state_ = ReplayState::ERRORED;
    return false;
  }

  replayCount_++;

  DSP_DIAG(EXECUTE, "HexagonReplayHandle::replay: execution %d complete "
           "(%d segment command(s))", replayCount_, numCommands_);
  return true;
}

// ── State & Statistics ──────────────────────────────────────────────────────

ReplayState HexagonReplayHandle::getState() const {
  return state_;
}

ReplayStatistics HexagonReplayHandle::getStatistics() const {
  ReplayStatistics stats;
  stats.numOperations = numCommands_;
  stats.numMemoryOps = 0;  // Not separately tracked
  stats.estimatedMemory = captureWorkspaceBytes_;
  stats.captureTimeMs = 0.0;
  stats.lastReplayTimeMs = 0.0;
  stats.replayCount = replayCount_;
  return stats;
}

// ── Diagnostics ─────────────────────────────────────────────────────────────

int HexagonReplayHandle::getRecordedSegmentCount() const {
  return static_cast<int>(recordedSegments_.size());
}

// ── Workspace Management ────────────────────────────────────────────────────

bool HexagonReplayHandle::allocateWorkspace(size_t bytes, int deviceId,
                                             void* registryPtr, int segIdx) {
  if (captureWorkspacePtr_ != nullptr) return true;  // Already allocated

  // Ensure device is initialized
  if (!initDevice()) return false;

  auto& runtime = HexagonRuntimeManager::getInstance();

  // Allocate TCM for workspace staging
  void* ptr = runtime.allocateTcm(npuContext_, bytes);
  if (ptr == nullptr) {
    // Fall back to DDR if TCM is full
    ptr = runtime.allocateDdr(npuContext_, bytes);
    if (ptr == nullptr) {
      DSP_DIAG(MEMORY, "HexagonReplayHandle: workspace alloc failed for %zu bytes",
               bytes);
      return false;
    }
    ddrAllocations_.push_back(ptr);
    DSP_DIAG(MEMORY, "HexagonReplayHandle: allocated %zuKB DDR workspace (TCM full)",
             bytes / 1024);
  } else {
    tcmAllocations_.push_back(ptr);
    DSP_DIAG(MEMORY, "HexagonReplayHandle: allocated %zuKB TCM workspace",
             bytes / 1024);
  }

  captureWorkspacePtr_ = ptr;
  captureWorkspaceBytes_ = bytes;
  return true;
}

void HexagonReplayHandle::releaseWorkspace(void* registryPtr, int segIdx) {
  if (captureWorkspacePtr_ == nullptr) return;

  auto& runtime = HexagonRuntimeManager::getInstance();

  if (npuContext_ != nullptr) {
    // Check if it's in TCM or DDR allocations and free accordingly
    auto tcmIt = std::find(tcmAllocations_.begin(), tcmAllocations_.end(),
                           captureWorkspacePtr_);
    if (tcmIt != tcmAllocations_.end()) {
      runtime.freeTcm(npuContext_, captureWorkspacePtr_);
      tcmAllocations_.erase(tcmIt);
    } else {
      auto ddrIt = std::find(ddrAllocations_.begin(), ddrAllocations_.end(),
                             captureWorkspacePtr_);
      if (ddrIt != ddrAllocations_.end()) {
        runtime.freeDdr(npuContext_, captureWorkspacePtr_);
        ddrAllocations_.erase(ddrIt);
      }
    }

    DSP_DIAG(MEMORY, "HexagonReplayHandle: released workspace");
  }

  captureWorkspacePtr_ = nullptr;
  captureWorkspaceBytes_ = 0;
}

void HexagonReplayHandle::freeHostPointers() {
  // Host pointers are standard allocations — free with delete[]
  for (auto* ptr : capturedHostPtrs_) {
    if (ptr != nullptr) {
      delete[] static_cast<uint8_t*>(ptr);
    }
  }
  capturedHostPtrs_.clear();
}

// ── Cleanup ─────────────────────────────────────────────────────────────────

void HexagonReplayHandle::cleanup() {
  auto& runtime = HexagonRuntimeManager::getInstance();

  // Free TCM allocations
  if (npuContext_ != nullptr) {
    for (auto* ptr : tcmAllocations_) {
      if (ptr != nullptr) {
        runtime.freeTcm(npuContext_, ptr);
      }
    }
    tcmAllocations_.clear();

    // Free DDR allocations
    for (auto* ptr : ddrAllocations_) {
      if (ptr != nullptr) {
        runtime.freeDdr(npuContext_, ptr);
      }
    }
    ddrAllocations_.clear();
  }

  // Clear recorded commands
  recordedSegments_.clear();
  lastRecordFailureReason_.clear();
  replayExternalInputs_ = nullptr;
  replayNumExternalInputs_ = 0;
  replayOutputSlots_ = nullptr;
  replayTotalOutputSlots_ = 0;

  // Release NPU context last — all allocations must be freed first
  if (npuContext_ != nullptr) {
    runtime.releaseDevice(npuContext_);
    npuContext_ = nullptr;
  }

  commandList_ = nullptr;
  state_ = ReplayState::EMPTY;
  replayCount_ = 0;
  numCommands_ = 0;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_HEXAGON_MLIR
