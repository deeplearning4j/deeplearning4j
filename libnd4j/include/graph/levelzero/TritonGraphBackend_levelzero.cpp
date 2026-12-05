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
 *  SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// TritonGraphBackend on the Level Zero chip (ADR-0193 section 4): the launch and cache lifecycle of the Intel Triton
// lane. Compilation is the shared TritonGraphBackend_compile.cu; this file is the device half the CUDA chip keeps in
// TritonGraphBackend_execute.cu / _kernel.cu.
//
// Execution model. The chip runs the CPU tree: an array's DataBuffer is host memory only, the native gaps between
// compiled sub-kernels run on the host, and nothing is captured. A segment therefore executes as a sequence of
// WINDOWS, each a maximal run of compiled sub-kernels with no native gap between them. One window is one command list
// on this backend's Level Zero queue for the device: every array operand is mirrored once (LevelZeroBufferMirrors --
// one host buffer, one device copy) and uploaded before the first launch, the launches follow in plan order with a
// barrier between each, and every range a kernel writes is downloaded after the last; the window runs to completion
// and its writes are back in the arrays before the next native gap reads them. Kernels inside one window exchange
// intermediates on the device. Segment-owned memory (stage scratch, argument tables, global scratch) is allocated at
// compile time (allocateLevelZeroWorkspace) and lives with the cache entry.
//
// The launch ABI is the CUDA launcher's (TritonGraphBackend_kernel.cu): the indirect argument table or the direct
// pointers, n_elements (i32, or i64 when the module was built wide), Triton's global-scratch and profile pointers;
// TritonTargetDispatch::launchKernel appends the Intel local-memory argument. An output overlapping one of its kernel's
// inputs is written through scratch and copied back (TritonAliasPlanning.h). RUNTIME_STATE words are staged on the
// host (kernelspec::RuntimeStateStaging) once per dispatch and execution, uploaded with the window, and published to
// the plan's generator only after that window completed.
//

#include <config.h>

#if HAVE_TRITON && defined(SD_LEVEL_ZERO) && defined(HAVE_LEVELZERO)

#include <array/DataBuffer.h>
#include <array/DataTypeUtils.h>
#include <execution/LaunchContext.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspPhaseUtils.h>
#include <graph/DspSegmentOutputUtils.h>
#include <graph/dispatch/DynamicOutputExtents.h>
#include <graph/dispatch/RuntimeStateStaging.h>
#include <graph/gpu/TritonAliasPlanning.h>
#include <graph/gpu/TritonCudaDriverDispatch.h>
#include <graph/gpu/TritonGapOutputs.h>
#include <graph/gpu/TritonGraphBackend.h>
#include <graph/gpu/TritonGraphBackend_internal.h>
#include <graph/gpu/TritonTargetDispatch.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/levelzero/LevelZeroDeviceRuntime.h>
#include <helpers/logger.h>
#include <system/Environment.h>

#include <level_zero/ze_api.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

using namespace triton_internal;

namespace {

std::string zeFailure(const char* call, ze_result_t result) {
  char code[16];
  std::snprintf(code, sizeof(code), "0x%x", static_cast<unsigned>(result));
  return std::string(call) + " failed (ze_result_t=" + code + ")";
}

const LevelZeroDeviceHandles* levelZeroHandles(int ordinal, std::string& failure) {
  const LevelZeroDeviceHandles* handles = nullptr;
  failure = LevelZeroDeviceRuntime::getInstance().device(ordinal, &handles);
  return failure.empty() ? handles : nullptr;
}

std::string allocateDevice(const LevelZeroDeviceHandles& handles, size_t bytes, size_t alignment, void** out) {
  *out = nullptr;
  ze_device_mem_alloc_desc_t desc = {};
  desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  desc.ordinal = 0;
  const ze_result_t result = zeMemAllocDevice(handles.context, &desc, bytes, alignment, handles.device, out);
  if (result != ZE_RESULT_SUCCESS || *out == nullptr) {
    *out = nullptr;
    return zeFailure("zeMemAllocDevice", result) + " for " + std::to_string(bytes) + " bytes";
  }
  return "";
}

std::string allocateHost(const LevelZeroDeviceHandles& handles, size_t bytes, size_t alignment, void** out) {
  *out = nullptr;
  ze_host_mem_alloc_desc_t desc = {};
  desc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
  desc.flags = 0;
  const ze_result_t result = zeMemAllocHost(handles.context, &desc, bytes, alignment, out);
  if (result != ZE_RESULT_SUCCESS || *out == nullptr) {
    *out = nullptr;
    return zeFailure("zeMemAllocHost", result) + " for " + std::to_string(bytes) + " bytes";
  }
  return "";
}

void freeAllocation(const LevelZeroDeviceHandles& handles, void*& pointer) {
  if (pointer == nullptr) return;
  const ze_result_t result = zeMemFree(handles.context, pointer);
  if (result != ZE_RESULT_SUCCESS) {
    DSP_DIAG(MEMORY, "TritonGraphBackend(levelzero): %s for %p", zeFailure("zeMemFree", result).c_str(), pointer);
  }
  pointer = nullptr;
}

// The Triton lane's command queue on one device, created on first use and kept for the process (like the runtime's
// context). Submissions from different threads are serialized: Level Zero forbids concurrent execute calls on one
// queue, and each submission is synchronized before the next is executed.
struct TritonQueue {
  std::mutex mutex;
  ze_command_queue_handle_t queue = nullptr;
};

std::string tritonQueue(int ordinal, const LevelZeroDeviceHandles& handles, TritonQueue** out) {
  static std::mutex* mapMutex = new std::mutex();
  static auto* queues = new std::unordered_map<int, TritonQueue*>();
  std::lock_guard<std::mutex> lock(*mapMutex);
  auto found = queues->find(ordinal);
  if (found != queues->end()) {
    *out = found->second;
    return "";
  }
  ze_command_queue_desc_t desc = {};
  desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  desc.ordinal = handles.computeQueueOrdinal;
  desc.index = 0;
  desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
  desc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
  ze_command_queue_handle_t queue = nullptr;
  const ze_result_t result = zeCommandQueueCreate(handles.context, handles.device, &desc, &queue);
  if (result != ZE_RESULT_SUCCESS || queue == nullptr) return zeFailure("zeCommandQueueCreate", result);
  auto* entry = new TritonQueue();
  entry->queue = queue;
  (*queues)[ordinal] = entry;
  *out = entry;
  return "";
}

// One command list, executed on the device's Triton queue and synchronized before run() returns.
class Submission {
 public:
  Submission(const LevelZeroDeviceHandles& handles, TritonQueue& queue) : handles_(handles), queue_(queue) {}
  ~Submission() {
    if (list_ != nullptr) zeCommandListDestroy(list_);
  }
  Submission(const Submission&) = delete;
  Submission& operator=(const Submission&) = delete;

  std::string open() {
    ze_command_list_desc_t desc = {};
    desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    desc.commandQueueGroupOrdinal = handles_.computeQueueOrdinal;
    desc.flags = 0;
    const ze_result_t result = zeCommandListCreate(handles_.context, handles_.device, &desc, &list_);
    if (result != ZE_RESULT_SUCCESS || list_ == nullptr) {
      list_ = nullptr;
      return zeFailure("zeCommandListCreate", result);
    }
    return "";
  }

  ze_command_list_handle_t list() const { return list_; }

  std::string barrier() {
    const ze_result_t result = zeCommandListAppendBarrier(list_, nullptr, 0, nullptr);
    return result == ZE_RESULT_SUCCESS ? "" : zeFailure("zeCommandListAppendBarrier", result);
  }

  std::string copy(void* destination, const void* source, size_t bytes) {
    const ze_result_t result = zeCommandListAppendMemoryCopy(list_, destination, source, bytes, nullptr, 0, nullptr);
    return result == ZE_RESULT_SUCCESS ? "" : zeFailure("zeCommandListAppendMemoryCopy", result);
  }

  std::string run() {
    ze_result_t result = zeCommandListClose(list_);
    if (result != ZE_RESULT_SUCCESS) return zeFailure("zeCommandListClose", result);
    std::lock_guard<std::mutex> lock(queue_.mutex);
    result = zeCommandQueueExecuteCommandLists(queue_.queue, 1, &list_, nullptr);
    if (result != ZE_RESULT_SUCCESS) return zeFailure("zeCommandQueueExecuteCommandLists", result);
    result = zeCommandQueueSynchronize(queue_.queue, UINT64_MAX);
    return result == ZE_RESULT_SUCCESS ? "" : zeFailure("zeCommandQueueSynchronize", result);
  }

 private:
  const LevelZeroDeviceHandles& handles_;
  TritonQueue& queue_;
  ze_command_list_handle_t list_ = nullptr;
};

// Allocations one window (or one readback) owns; freed when it is destroyed, after its submission completed.
class WindowAllocations {
 public:
  explicit WindowAllocations(const LevelZeroDeviceHandles& handles) : handles_(handles) {}
  ~WindowAllocations() {
    for (void*& pointer : owned_) freeAllocation(handles_, pointer);
  }
  WindowAllocations(const WindowAllocations&) = delete;
  WindowAllocations& operator=(const WindowAllocations&) = delete;

  std::string device(size_t bytes, size_t alignment, void** out) {
    const std::string failure = allocateDevice(handles_, bytes, alignment, out);
    if (failure.empty()) owned_.push_back(*out);
    return failure;
  }
  std::string host(size_t bytes, size_t alignment, void** out) {
    const std::string failure = allocateHost(handles_, bytes, alignment, out);
    if (failure.empty()) owned_.push_back(*out);
    return failure;
  }

 private:
  const LevelZeroDeviceHandles& handles_;
  std::vector<void*> owned_;
};

// The device a segment compiles and executes on: the segment's first slot's own placement, else the chip's current
// device -- the rule resolveSegmentCompileDevice applies through this chip's planning target, so the cache key
// execution builds names the device compilation keyed.
int levelZeroSegmentDevice(const GraphSegment& seg, const NativeSlot* slots) {
  const int target = seg.def.startSlot >= 0 ? slots[seg.def.startSlot].targetDeviceId : -1;
  return target >= 0 ? target : tritonGetCurrentDevice();
}

// Synchronous device -> host copy of `bytes` at `device` (a data-dependent extent's published count).
std::string readDeviceWords(int ordinal, const void* device, void* host, size_t bytes) {
  std::string failure;
  const LevelZeroDeviceHandles* handles = levelZeroHandles(ordinal, failure);
  if (handles == nullptr) return failure;
  TritonQueue* queue = nullptr;
  failure = tritonQueue(ordinal, *handles, &queue);
  if (!failure.empty()) return failure;
  WindowAllocations allocations(*handles);
  void* staging = nullptr;
  failure = allocations.host(bytes, 64, &staging);
  if (!failure.empty()) return failure;
  Submission submission(*handles, *queue);
  failure = submission.open();
  if (failure.empty()) failure = submission.copy(staging, device, bytes);
  if (failure.empty()) failure = submission.run();
  if (!failure.empty()) return failure;
  std::memcpy(host, staging, bytes);
  return "";
}

}  // namespace

// The Level Zero DynamicExtentCountReader (kernelspec::DynamicOutputExtents.h): the count the compiled compaction
// published in its stage scratch, read back with one synchronous copy.
class LevelZeroCompactionCountReader : public kernelspec::DynamicExtentCountReader {
 public:
  LevelZeroCompactionCountReader(TritonGraphBackend& backend, GraphSegment& seg, NativeSlot* slots,
                                 NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                                 int totalOutputSlots, int ordinal)
      : backend_(backend),
        seg_(seg),
        slots_(slots),
        externalInputs_(externalInputs),
        numExternalInputs_(numExternalInputs),
        outputSlots_(outputSlots),
        totalOutputSlots_(totalOutputSlots),
        ordinal_(ordinal) {}

  bool readBackCount(int slotIndex, const kernelspec::CoordinateCompactionContract& /*contract*/, void* /*stream*/,
                     LongType& outCount, std::string& reason) override {
    void* scratchDevice = nullptr;
    size_t scratchBytes = 0;
    bool totalScratchValid = false;
    size_t totalScratchByteOffset = 0;
    if (!backend_.lookupCompiledSegmentGenericScratch(seg_, slots_, externalInputs_, numExternalInputs_,
                                                       outputSlots_, totalOutputSlots_, slotIndex, scratchDevice,
                                                       scratchBytes, totalScratchValid, totalScratchByteOffset)) {
      reason = "no cached generic-scratch buffer for data-dependent slot " + std::to_string(slotIndex);
      return false;
    }
    if (!totalScratchValid) {
      reason = "compiled sub-kernel has no recorded compaction-total scratch offset for slot " +
               std::to_string(slotIndex);
      return false;
    }
    if (totalScratchByteOffset + sizeof(LongType) > scratchBytes) {
      reason = "recorded count offset exceeds the cached generic-scratch buffer for slot " + std::to_string(slotIndex);
      return false;
    }
    const std::string failure =
        readDeviceWords(ordinal_, static_cast<const uint8_t*>(scratchDevice) + totalScratchByteOffset, &outCount,
                        sizeof(LongType));
    if (!failure.empty()) {
      reason = "count readback failed for data-dependent slot " + std::to_string(slotIndex) + ": " + failure;
      return false;
    }
    return true;
  }

 private:
  TritonGraphBackend& backend_;
  GraphSegment& seg_;
  NativeSlot* slots_;
  NDArray** externalInputs_;
  int numExternalInputs_;
  NDArray** outputSlots_;
  int totalOutputSlots_;
  int ordinal_;
};

// --- The plan's native-range runner is this backend's ordered range executor ---------------------------------------

void TritonGraphBackend::setNativeSlotExecutor(NativeSlotExecutor executor) {
  orderedRangeExecutor_ = std::move(executor);
}

void TritonGraphBackend::clearNativeSlotExecutor() { orderedRangeExecutor_ = nullptr; }

// --- Compile-time workspace --------------------------------------------------------------------------------------

std::string TritonGraphBackend::allocateLevelZeroWorkspace(CompiledSegment& seg, int device) {
  std::string failure;
  const LevelZeroDeviceHandles* handles = levelZeroHandles(device, failure);
  if (handles == nullptr) return "Level Zero workspace device " + std::to_string(device) + ": " + failure;
  seg.lzDeviceId = device;

  // The stages' exchange scratch: one buffer per KernelScratch, reused by every execution of this entry.
  for (auto& scratch : seg.stageScratch) {
    const size_t elementBytes = scratch.type == DataType::UNKNOWN ? 0 : DataTypeUtils::sizeOfElement(scratch.type);
    if (scratch.elements < 0 || elementBytes == 0 ||
        static_cast<uint64_t>(std::max<LongType>(scratch.elements, 1)) >
            std::numeric_limits<size_t>::max() / elementBytes) {
      return "central stage scratch has an invalid or overflowing byte extent";
    }
    const size_t bytes = std::max<size_t>(
        static_cast<size_t>(std::max<LongType>(scratch.elements, 1)) * elementBytes, sizeof(int64_t));
    failure = allocateDevice(*handles, bytes, 256, &scratch.device);
    if (!failure.empty()) return "stage scratch allocation failed: " + failure;
    scratch.bytes = bytes;
    scratch.deviceId = device;
    recordModuleAlloc(device, bytes);
  }

  for (auto& kernel : seg.subKernels) {
    if (kernel.useIndirectArgs) {
      const size_t tableBytes = std::max<size_t>(kernel.argSlotMapping.size() * sizeof(int64_t), sizeof(int64_t));
      failure = allocateDevice(*handles, tableBytes, 64, &kernel.lzArgTableDevice);
      if (!failure.empty()) return "indirect argument table allocation failed: " + failure;
      kernel.lzArgTableBytes = tableBytes;
      recordModuleAlloc(device, tableBytes);
      failure = allocateHost(*handles, tableBytes, 64, &kernel.lzArgTableHost);
      if (!failure.empty()) return "host argument table allocation failed: " + failure;
    }
    // Triton's per-program global scratch: globalScratchBytes for every program of the stage's grid.
    if (kernel.globalScratchBytes > 0) {
      const uint64_t programs = static_cast<uint64_t>(std::max(1u, kernel.gridX)) *
                                static_cast<uint64_t>(std::max(1u, kernel.gridY)) *
                                static_cast<uint64_t>(std::max(1u, kernel.gridZ));
      const uint64_t perProgram = static_cast<uint64_t>(kernel.globalScratchBytes);
      if (programs > std::numeric_limits<size_t>::max() / perProgram)
        return "global scratch byte extent overflows for sub-kernel [" + std::to_string(kernel.startSlot_) + "-" +
               std::to_string(kernel.endSlot_) + "]";
      const size_t bytes = static_cast<size_t>(perProgram * programs);
      const size_t alignment = kernel.globalScratchAlignment > 0 ? static_cast<size_t>(kernel.globalScratchAlignment) : 0;
      failure = allocateDevice(*handles, bytes, alignment, &kernel.lzGlobalScratchDevice);
      if (!failure.empty()) return "global scratch allocation failed: " + failure;
      kernel.lzGlobalScratchBytes = bytes;
      recordModuleAlloc(device, bytes);
    }
  }
  DSP_DIAG(COMPILE, "TritonGraphBackend(levelzero): workspace for %d sub-kernel(s), %d scratch buffer(s) on device %d",
           static_cast<int>(seg.subKernels.size()), static_cast<int>(seg.stageScratch.size()), device);
  return "";
}

void TritonGraphBackend::releaseLevelZeroWorkspace(CompiledSegment& seg) {
  if (seg.lzDeviceId < 0) return;
  std::string failure;
  const LevelZeroDeviceHandles* handles = levelZeroHandles(seg.lzDeviceId, failure);
  if (handles == nullptr) {
    THROW_EXCEPTION(("TritonGraphBackend(levelzero): workspace release cannot reach device " +
                     std::to_string(seg.lzDeviceId) + ": " + failure)
                        .c_str());
  }
  for (auto& scratch : seg.stageScratch) {
    if (scratch.device == nullptr) continue;
    freeAllocation(*handles, scratch.device);
    recordModuleFree(seg.lzDeviceId, scratch.bytes);
    scratch.bytes = 0;
    scratch.deviceId = -1;
  }
  for (auto& kernel : seg.subKernels) {
    if (kernel.lzArgTableDevice != nullptr) {
      freeAllocation(*handles, kernel.lzArgTableDevice);
      recordModuleFree(seg.lzDeviceId, kernel.lzArgTableBytes);
    }
    freeAllocation(*handles, kernel.lzArgTableHost);
    kernel.lzArgTableBytes = 0;
    if (kernel.lzGlobalScratchDevice != nullptr) {
      freeAllocation(*handles, kernel.lzGlobalScratchDevice);
      recordModuleFree(seg.lzDeviceId, kernel.lzGlobalScratchBytes);
    }
    kernel.lzGlobalScratchBytes = 0;
  }
  seg.lzDeviceId = -1;
}

// --- executeSegment ------------------------------------------------------------------------------------------------

Status TritonGraphBackend::executeSegment(GraphSegment& seg, NativeSlot* slots, NDArray** externalInputs,
                                          int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                                          void* stream) {
  // Submissions go to this backend's own Level Zero queue; the CPU-tree plan's stream is not a device queue.
  (void)stream;
  auto failSegment = [&](const std::string& reason) {
    std::string message = reason + " [Triton segment " + std::to_string(seg.def.startSlot) + "-" +
                          std::to_string(seg.def.endSlot) + ", status=KERNEL_FAILURE (50)]";
    auto* errorRef = LaunchContext::defaultContext()->errorReference();
    errorRef->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
    errorRef->setErrorMessage(message);
    return Status::KERNEL_FAILURE;
  };
  auto failKernel = [&](const CompiledKernel& kernel, const std::string& reason) {
    std::string message = reason + " [Triton kernel " + std::to_string(kernel.startSlot_) + "-" +
                          std::to_string(kernel.endSlot_) + ", status=KERNEL_FAILURE (50)]";
    auto* errorRef = LaunchContext::defaultContext()->errorReference();
    errorRef->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
    errorRef->setErrorMessage(message);
    return Status::KERNEL_FAILURE;
  };

  const int execDevice = levelZeroSegmentDevice(seg, slots);
  if (execDevice < 0) return failSegment("no Level Zero device is placed or current for this segment");
  std::string deviceFailure;
  const LevelZeroDeviceHandles* handles = levelZeroHandles(execDevice, deviceFailure);
  if (handles == nullptr) return failSegment("Level Zero device " + std::to_string(execDevice) + ": " + deviceFailure);
  TritonQueue* queue = nullptr;
  deviceFailure = tritonQueue(execDevice, *handles, &queue);
  if (!deviceFailure.empty()) return failSegment(deviceFailure);

  auto& execEnv = Environment::getInstance();
  // Must match the dtype hash used at compileSegment time so INT8 and FLOAT32 kernels for the same shapes map to
  // distinct cache entries.
  SegmentCacheKey key(seg.def.startSlot, seg.def.endSlot, seg.def.shapeKeyState.compiledShapeKey, execDevice,
                      execEnv.tritonGraphCapture(), &seg,
                      computeSegInternalDtypeHash(slots, seg.def.startSlot, seg.def.endSlot, externalInputs,
                                                  numExternalInputs, outputSlots, totalOutputSlots));
  CompiledSegment* compiledSeg = nullptr;
  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    auto it = cache_.find(key);
    compiledSeg = it != cache_.end() ? &it->second : findCompiledSegmentForLiveSegment(key);
    if (compiledSeg == nullptr) {
      int liveSegmentCandidates = 0;
      std::string candidateSummary;
      for (const auto& entry : cache_) {
        const SegmentCacheKey& cached = entry.first;
        if (cached.startSlot != seg.def.startSlot || cached.endSlot != seg.def.endSlot ||
            cached.segmentInstance != &seg)
          continue;
        liveSegmentCandidates++;
        if (candidateSummary.size() < 1024) {
          if (!candidateSummary.empty()) candidateSummary += ",";
          candidateSummary += "{shape=" + std::to_string(cached.shapeKey) + ",device=" +
                              std::to_string(cached.deviceId) + ",dtype=" +
                              std::to_string(cached.segInternalDtypeHash) + ",graphCapture=" +
                              std::to_string(cached.graphCapture ? 1 : 0) + "}";
        }
      }
      return failSegment("compiled kernel cache entry is missing requested={shape=" +
                         std::to_string(seg.def.shapeKeyState.compiledShapeKey) + ",device=" +
                         std::to_string(execDevice) + ",dtype=" + std::to_string(key.segInternalDtypeHash) +
                         ",graphCapture=" + std::to_string(key.graphCapture ? 1 : 0) +
                         "} liveSegmentCandidates=" + std::to_string(liveSegmentCandidates) + " [" +
                         candidateSummary + "]");
    }
  }
  if (!compiledSeg->subKernels.empty() && compiledSeg->lzDeviceId != execDevice) {
    return failSegment("the compiled workspace is on Level Zero device " + std::to_string(compiledSeg->lzDeviceId) +
                       ", the segment executes on device " + std::to_string(execDevice));
  }

  const bool tritonSkipKernels = execEnv.tritonSkipKernels();
  const int tritonMaxSubKernelIndex = execEnv.tritonMaxSubKernelIndex();
  if (execEnv.tritonVerifyKernels() || execEnv.tritonVerifyFullSnapshot()) {
    static bool verifyUnsupportedWarned = false;
    if (!verifyUnsupportedWarned) {
      verifyUnsupportedWarned = true;
      sd_printf("TRITON VERIFY: ND4J_TRITON_VERIFY_KERNELS / _FULL_SNAPSHOT are not supported on the "
                "async-only DSP execution path; verify is disabled for this run.\n");
    }
  }

  DSP_DIAG_SEG(EXECUTE, seg.def.startSlot,
               "TritonGraphBackend(levelzero)::executeSegment: segment [%d-%d] launching %d sub-kernels "
               "(orderedRanges=%d, device=%d, skipKernels=%d, maxSubKernelIdx=%d, execCount=%d)",
               seg.def.startSlot, seg.def.endSlot, static_cast<int>(compiledSeg->subKernels.size()),
               static_cast<int>(compiledSeg->orderedRanges.size()), execDevice, tritonSkipKernels ? 1 : 0,
               tritonMaxSubKernelIndex, seg.exec.executionCount);

  // This execution's runtime-state words, one entry per stateful dispatch (its plan slot): every stage of the
  // dispatch reads the same words, and the dispatch's generator advances once.
  std::unordered_map<int, std::vector<std::vector<uint8_t>>> runtimeWords;
  std::vector<int> windowKernels;

  struct LaunchArg {
    size_t size = 0;
    unsigned char bytes[8] = {};
  };
  struct DeviceCopy {
    void* destination;
    const void* source;
    size_t bytes;
  };
  struct Launch {
    CompiledKernel* kernel = nullptr;
    void* function = nullptr;
    bool zeroWork = false;
    unsigned int gridX = 1, gridY = 1, gridZ = 1;
    std::vector<LaunchArg> args;
    std::vector<DeviceCopy> seeds;
    std::vector<DeviceCopy> copybacks;
  };

  // One window: every kernel index in windowKernels, recorded, submitted and completed.
  auto runWindow = [&]() -> Status {
    if (windowKernels.empty()) return Status::OK;
    std::vector<int> kernels;
    kernels.swap(windowKernels);

    // Every module the window launches stays resident until the submission completed.
    ModuleResidencyLease lease(*this);
    {
      std::vector<SharedModulePtr> modules;
      modules.reserve(kernels.size());
      for (int ki : kernels) modules.push_back(compiledSeg->subKernels[static_cast<size_t>(ki)].module);
      reserveModuleResidency(lease, modules);
    }

    WindowAllocations allocations(*handles);
    LevelZeroBufferMirrors mirrors(execDevice);
    kernelspec::RuntimeStateStaging staging;
    std::vector<DeviceCopy> uploads;  // runtime-state words: USM host -> device, before the first launch
    std::vector<Launch> launches;
    launches.reserve(kernels.size());
    void* dummy = nullptr;

    for (int ki : kernels) {
      CompiledKernel& compiled = compiledSeg->subKernels[static_cast<size_t>(ki)];
      if (compiled.gpuModule() == nullptr) {
        const Status reloaded = reloadModuleIfEvicted(&compiled);
        if (reloaded != Status::OK) return reloaded;
      }
      touchModule(&compiled);
      Launch launch;
      launch.kernel = &compiled;
      {
        std::lock_guard<std::mutex> lock(loadedKernelsMtx_);
        launch.function = compiled.kernelFunction();
      }
      if (launch.function == nullptr) return failKernel(compiled, "Triton module was evicted concurrently before launch");

      // Every compiled member's output exists before its pointer is bound.
      for (auto& argMapping : compiled.argSlotMapping) {
        if (!argMapping.isOutput) continue;
        if (argMapping.slotIndex < 0 || argMapping.slotIndex >= totalOutputSlots) continue;
        if (outputSlots[argMapping.slotIndex] != nullptr) continue;
        if (!argMapping.shapeKnown) return failKernel(compiled, "output shape is unavailable");
        std::vector<LongType> shapeVec(argMapping.shape.begin(), argMapping.shape.end());
        // The slot's array is seen by the graph, so it takes the LIVE dtype; a storage-view argument's dtype is only
        // how the kernel reads those bytes.
        kernelspec::SlotOperand outputOperand;
        outputOperand.type = argMapping.dtype;
        outputOperand.liveType = argMapping.liveType;
        const DataType outputLiveType = kernelspec::operandLiveType(outputOperand);
        auto* newArr = new NDArray('c', shapeVec, outputLiveType, LaunchContext::defaultContext());
        outputSlots[argMapping.slotIndex] = newArr;
        if (seg.slotArrayCache) seg.slotArrayCache[argMapping.slotIndex] = newArr;
        DSP_DIAG(MEMORY, "PRE-ALLOC(levelzero): [%d-%d] slot %d dtype=%d", compiled.startSlot_, compiled.endSlot_,
                 argMapping.slotIndex, static_cast<int>(outputLiveType));
      }

      // Inputs an op of this kernel writes in place keep their prior contents and are written back.
      std::unordered_set<NDArray*> writtenInputs;
      for (int op = compiled.startSlot_; op <= compiled.endSlot_; ++op) {
        dsp::forEachOpWrittenInput(slots[op], externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                                   [&](int, int, NDArray* array) { writtenInputs.insert(array); });
      }

      std::vector<void*> ptrs;
      ptrs.reserve(compiled.argSlotMapping.size());
      for (auto& argMapping : compiled.argSlotMapping) {
        if (argMapping.isRuntimeState()) {
          if (argMapping.rangeShapeTable) {
            if (compiled.rangeShapeTable.members.empty() ||
                compiled.rangeShapeTable.memberSlots.size() != compiled.rangeShapeTable.members.size())
              return failKernel(compiled, "range SHAPE_TABLE argument has no bound range descriptor");
            std::vector<std::vector<LongType>> memberIArgs;
            memberIArgs.reserve(compiled.rangeShapeTable.memberSlots.size());
            for (size_t m = 0; m < compiled.rangeShapeTable.memberSlots.size(); ++m) {
              const auto liveIArgs = slots[compiled.rangeShapeTable.memberSlots[m]].args.runtimeIArgs();
              if (!compiled.rangeShapeTable.members[m].runtimeState.empty()) {
                const std::string rejected =
                    kernelspec::runtimeStateBindingRejection(compiled.rangeShapeTable.members[m], liveIArgs);
                if (!rejected.empty()) return failKernel(compiled, rejected);
              }
              memberIArgs.push_back(liveIArgs);
            }
            std::vector<uint8_t> tableWords;
            try {
              tableWords = kernelspec::rangeShapeTableBytes(compiled.rangeShapeTable.members,
                                                            compiled.rangeShapeTable.kernel, memberIArgs);
            } catch (const std::exception& error) {
              return failKernel(compiled, std::string("range SHAPE_TABLE binding failed: ") + error.what());
            }
            if (tableWords.empty()) return failKernel(compiled, "range SHAPE_TABLE has no staged words");
            void* deviceWords = nullptr;
            void* hostWords = nullptr;
            std::string failure = allocations.device(tableWords.size(), 64, &deviceWords);
            if (failure.empty()) failure = allocations.host(tableWords.size(), 64, &hostWords);
            if (!failure.empty()) return failKernel(compiled, "range SHAPE_TABLE storage: " + failure);
            std::memcpy(hostWords, tableWords.data(), tableWords.size());
            uploads.push_back({deviceWords, hostWords, tableWords.size()});
            ptrs.push_back(deviceWords);
            continue;
          }
          if (argMapping.randomSlotIndex < 0 || argMapping.runtimeStateIndex < 0)
            return failKernel(compiled, "the runtime state argument names no slot or central ordinal");
          auto bound = runtimeWords.find(argMapping.randomSlotIndex);
          if (bound == runtimeWords.end()) {
            const auto* stateMember = compiled.runtimeAt(argMapping.randomSlotIndex);
            if (stateMember == nullptr)
              return failKernel(compiled, "the runtime state argument's member has no binding");
            const kernelspec::RowDispatch& member = stateMember->binding.descriptor;
            const NativeSlot& stateSlot = slots[argMapping.randomSlotIndex];
            RandomGenerator* live =
                kernelspec::runtimeStateMemberNeedsGenerator(member) ? stateSlot.runtimeRandomGenerator : nullptr;
            std::vector<std::vector<uint8_t>> words;
            try {
              words = staging.bind(member, live, stateSlot.args.runtimeIArgs(), stateSlot.args.runtimeTArgs());
            } catch (const std::exception& error) {
              return failKernel(compiled, std::string("runtime state binding failed: ") + error.what());
            }
            bound = runtimeWords.emplace(argMapping.randomSlotIndex, std::move(words)).first;
          }
          const auto& operandWords = bound->second;
          const size_t ordinal = static_cast<size_t>(argMapping.runtimeStateIndex);
          if (ordinal >= operandWords.size() || operandWords[ordinal].empty())
            return failKernel(compiled, "runtime state operand " + std::to_string(ordinal) + " has no staged words");
          void* deviceWords = nullptr;
          void* hostWords = nullptr;
          std::string failure = allocations.device(operandWords[ordinal].size(), 64, &deviceWords);
          if (failure.empty()) failure = allocations.host(operandWords[ordinal].size(), 64, &hostWords);
          if (!failure.empty()) return failKernel(compiled, "runtime state storage: " + failure);
          std::memcpy(hostWords, operandWords[ordinal].data(), operandWords[ordinal].size());
          uploads.push_back({deviceWords, hostWords, operandWords[ordinal].size()});
          ptrs.push_back(deviceWords);
          continue;
        }
        if (argMapping.isScratch()) {
          if (argMapping.scratchIndex < 0 ||
              argMapping.scratchIndex >= static_cast<int>(compiledSeg->stageScratch.size()) ||
              compiledSeg->stageScratch[static_cast<size_t>(argMapping.scratchIndex)].device == nullptr)
            return failKernel(compiled, "stage scratch " + std::to_string(argMapping.scratchIndex) + " is not allocated");
          ptrs.push_back(compiledSeg->stageScratch[static_cast<size_t>(argMapping.scratchIndex)].device);
          continue;
        }
        NDArray* arr =
            planSourceArray(argMapping.slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
        // A gap slot skipped by the frozen-constant optimization leaves its output slot null; the array the warmup
        // produced is still in the slot cache.
        if (arr == nullptr && argMapping.slotIndex >= 0 && seg.slotArrayCache &&
            argMapping.slotIndex < totalOutputSlots) {
          NDArray* cached = seg.slotArrayCache[argMapping.slotIndex];
          if (cached != nullptr && cached->dataBuffer() != nullptr && cached->dataBuffer()->isValid()) {
            outputSlots[argMapping.slotIndex] = cached;
            arr = cached;
          }
        }
        if (arr == nullptr) return failKernel(compiled, "argument array is null");
        if (arr->isEmpty() || arr->lengthOf() == 0) {
          // An empty operand only satisfies the ABI; the emitter never reads it.
          if (dummy == nullptr) {
            const std::string failure = allocations.device(256, 256, &dummy);
            if (!failure.empty()) return failKernel(compiled, "empty argument pointer: " + failure);
          }
          ptrs.push_back(dummy);
          continue;
        }
        DataBuffer* buffer = arr->dataBuffer();
        if (buffer == nullptr || !buffer->isValid()) return failKernel(compiled, "argument DataBuffer is invalid");
        void* host = buffer->primary();
        const size_t hostBytes = static_cast<size_t>(buffer->getLenInBytes());
        if (host == nullptr || hostBytes == 0)
          return failKernel(compiled, "argument slot " + std::to_string(argMapping.slotIndex) +
                                          " has no host data buffer to mirror");
        const auto access = argMapping.isOutput || writtenInputs.count(arr) != 0
                                ? LevelZeroBufferMirrors::Access::READ_WRITE
                                : LevelZeroBufferMirrors::Access::READ;
        void* mirrored = nullptr;
        const std::string mirrorFailure = mirrors.mirror(host, hostBytes, access, &mirrored);
        if (!mirrorFailure.empty())
          return failKernel(compiled, "argument slot " + std::to_string(argMapping.slotIndex) + ": " + mirrorFailure);
        const std::ptrdiff_t viewOffset = static_cast<const char*>(arr->buffer()) - static_cast<const char*>(host);
        if (viewOffset < 0 || static_cast<size_t>(viewOffset) > hostBytes)
          return failKernel(compiled, "argument slot " + std::to_string(argMapping.slotIndex) +
                                          " is a view outside its data buffer");
        ptrs.push_back(static_cast<char*>(mirrored) + viewOffset);
      }

      // An output overlapping one of the kernel's inputs is written through scratch and copied back.
      const std::vector<size_t> aliasBytes =
          aliasArgBytes(compiled.argSlotMapping, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
      for (size_t o : overlappingOutputArgs(compiled.argSlotMapping, ptrs, aliasBytes)) {
        const auto& arg = compiled.argSlotMapping[o];
        const LongType origin = tritonAliasOrigin(arg);
        const size_t alignment = static_cast<size_t>(std::max(1, arg.requiredAlignment));
        void* block = nullptr;
        const std::string failure = allocations.device(aliasBytes[o] + alignment, 256, &block);
        if (!failure.empty()) return failKernel(compiled, "alias scratch: " + failure);
        char* logical = static_cast<char*>(block) - origin;
        const size_t adjustment = (alignment - reinterpret_cast<uintptr_t>(logical) % alignment) % alignment;
        char* scratch = logical + adjustment;
        char* original = static_cast<char*>(ptrs[o]);
        launch.seeds.push_back({scratch + origin, original + origin, aliasBytes[o]});
        launch.copybacks.push_back({original + origin, scratch + origin, aliasBytes[o]});
        ptrs[o] = scratch;
        DSP_DIAG(VERIFY, "TRITON_ALIAS_PREPARED(levelzero): [%d-%d] arg=%zu original=%p scratch=%p bytes=%zu",
                 compiled.startSlot_, compiled.endSlot_, o, static_cast<void*>(original), static_cast<void*>(scratch),
                 aliasBytes[o]);
        // The kernel's own readback of this output loads what it just stored: bind it to the same scratch
        // (readsBackOwnOutput), exactly as the CUDA launcher's prepareAliasBindings does.
        for (size_t i = 0; i < compiled.argSlotMapping.size() && i < ptrs.size(); ++i) {
          if (!readsBackOwnOutput(compiled.argSlotMapping, i, o)) continue;
          if (tritonAliasOrigin(compiled.argSlotMapping[i]) != origin)
            return failKernel(compiled, "Triton output readback disagrees with its output's physical origin");
          ptrs[i] = scratch;
          DSP_DIAG(VERIFY, "TRITON_ALIAS_READBACK(levelzero): [%d-%d] arg=%zu reads output arg=%zu slot=%d from "
                   "scratch=%p",
                   compiled.startSlot_, compiled.endSlot_, i, o, arg.slotIndex, static_cast<void*>(scratch));
        }
      }

      // n_elements: the LARGEST output, so a kernel fusing chains of different sizes covers every element.
      LongType nElements = 0;
      for (auto& argMapping : compiled.argSlotMapping) {
        if (!argMapping.isOutput) continue;
        const int slotIdx = argMapping.slotIndex;
        if (slotIdx >= 0 && slotIdx < totalOutputSlots && outputSlots[slotIdx]) {
          const LongType len = outputSlots[slotIdx]->isEmpty() ? 0 : outputSlots[slotIdx]->lengthOf();
          if (len > nElements) nElements = len;
        }
      }
      if (!compiled.useWideIndex && nElements > static_cast<LongType>(std::numeric_limits<int32_t>::max()))
        return failKernel(compiled, "launch domain exceeds the module's compiled i32 index range");

      // The launch grid is the stage geometry's; zero programs means zero work.
      launch.gridX = compiled.gridX;
      launch.gridY = compiled.gridY;
      launch.gridZ = compiled.gridZ;
      launch.zeroWork = compiled.gridX == 0 || compiled.gridY == 0 || compiled.gridZ == 0;

      auto pushValue = [&launch](const void* value, size_t size) {
        LaunchArg arg;
        arg.size = size;
        std::memcpy(arg.bytes, value, size);
        launch.args.push_back(arg);
      };
      auto pushPointer = [&pushValue](void* pointer) { pushValue(&pointer, sizeof(void*)); };
      for (size_t i = 0; i < ptrs.size(); ++i) {
        const int alignment = compiled.argSlotMapping[i].requiredAlignment;
        if (alignment > 1 && reinterpret_cast<uintptr_t>(ptrs[i]) % static_cast<uintptr_t>(alignment) != 0)
          return failKernel(compiled, "argument binding violates the kernel's compiled alignment");
      }
      if (compiled.useIndirectArgs) {
        const size_t tableBytes = ptrs.size() * sizeof(int64_t);
        if (compiled.lzArgTableDevice == nullptr || compiled.lzArgTableHost == nullptr ||
            compiled.lzArgTableBytes < tableBytes)
          return failKernel(compiled, "indirect argument table was not allocated at compile time");
        auto* table = static_cast<int64_t*>(compiled.lzArgTableHost);
        for (size_t i = 0; i < ptrs.size(); ++i) table[i] = reinterpret_cast<int64_t>(ptrs[i]);
        pushPointer(compiled.lzArgTableDevice);
      } else {
        for (void* pointer : ptrs) pushPointer(pointer);
      }
      if (compiled.useWideIndex) {
        const int64_t nElem64 = nElements;
        pushValue(&nElem64, sizeof(nElem64));
      } else {
        const int32_t nElem32 = static_cast<int32_t>(nElements);
        pushValue(&nElem32, sizeof(nElem32));
      }
      // Triton 3.6's implicit arguments: the global scratch base, then the profile pointer (unused).
      void* globalScratch = nullptr;
      if (compiled.globalScratchBytes > 0) {
        const uint64_t programs = static_cast<uint64_t>(std::max(1u, launch.gridX)) * std::max(1u, launch.gridY) *
                                  std::max(1u, launch.gridZ);
        if (compiled.lzGlobalScratchDevice == nullptr ||
            compiled.lzGlobalScratchBytes < static_cast<uint64_t>(compiled.globalScratchBytes) * programs)
          return failKernel(compiled, "global scratch was not allocated for the stage grid at compile time");
        globalScratch = compiled.lzGlobalScratchDevice;
      }
      pushPointer(globalScratch);
      pushPointer(nullptr);

      DSP_DIAG(EXECUTE, "LAUNCH(levelzero): [%d-%d] grid=%ux%ux%u group=%ux%ux%u localMem=%u nElements=%lld "
               "indirect=%d wide=%d args=%zu aliases=%zu",
               compiled.startSlot_, compiled.endSlot_, launch.gridX, launch.gridY, launch.gridZ, compiled.blockX,
               compiled.blockY, compiled.blockZ, compiled.sharedMemBytes, static_cast<long long>(nElements),
               compiled.useIndirectArgs ? 1 : 0, compiled.useWideIndex ? 1 : 0, launch.args.size(),
               launch.seeds.size());
      launches.push_back(std::move(launch));
    }

    // The command list: uploads, then per launch its argument table, alias seeds, the kernel and its copybacks,
    // each step ordered after the previous by a barrier, then the downloads.
    Submission submission(*handles, *queue);
    std::string failure = submission.open();
    if (failure.empty()) {
      mirrors.stageIn();
      failure = mirrors.appendUploads(submission.list());
    }
    for (const auto& upload : uploads) {
      if (!failure.empty()) break;
      failure = submission.copy(upload.destination, upload.source, upload.bytes);
    }
    if (failure.empty() && !uploads.empty()) failure = submission.barrier();
    for (auto& launch : launches) {
      if (!failure.empty()) break;
      CompiledKernel& compiled = *launch.kernel;
      if (compiled.useIndirectArgs) {
        failure = submission.copy(compiled.lzArgTableDevice, compiled.lzArgTableHost,
                                  compiled.argSlotMapping.size() * sizeof(int64_t));
        if (failure.empty()) failure = submission.barrier();
      }
      for (const auto& seed : launch.seeds) {
        if (failure.empty()) failure = submission.copy(seed.destination, seed.source, seed.bytes);
      }
      if (failure.empty() && !launch.seeds.empty()) failure = submission.barrier();
      if (failure.empty() && !launch.zeroWork) {
        std::vector<void*> values;
        std::vector<size_t> sizes;
        values.reserve(launch.args.size());
        sizes.reserve(launch.args.size());
        for (auto& arg : launch.args) {
          values.push_back(arg.bytes);
          sizes.push_back(arg.size);
        }
        if (!TritonTargetDispatch::launchKernel(launch.function, launch.gridX, launch.gridY, launch.gridZ,
                                                compiled.blockX, compiled.blockY, compiled.blockZ,
                                                compiled.sharedMemBytes, submission.list(), values.data(),
                                                static_cast<int>(values.size()), sizes.data())) {
          return failKernel(compiled, "kernel launch failed");
        }
      }
      if (failure.empty()) failure = submission.barrier();
      for (const auto& copyback : launch.copybacks) {
        if (failure.empty()) failure = submission.copy(copyback.destination, copyback.source, copyback.bytes);
      }
      if (failure.empty() && !launch.copybacks.empty()) failure = submission.barrier();
    }
    if (failure.empty()) failure = mirrors.appendDownloads(submission.list());
    if (failure.empty()) failure = submission.run();
    if (!failure.empty()) return failSegment("Level Zero window submission failed: " + failure);
    mirrors.stageOut();
    // The window completed: its draws are this execution's, so the plan's generators advance now.
    staging.commit();
    DSP_DIAG(EXECUTE, "TritonGraphBackend(levelzero): window of %d sub-kernel(s) completed for seg[%d-%d]",
             static_cast<int>(kernels.size()), seg.def.startSlot, seg.def.endSlot);
    return Status::OK;
  };

  int nextSlotToRun = seg.def.startSlot;
  // Output slots of every data-dependent slot that ran natively earlier in this segment: a later sub-kernel reads its
  // operands at the extents it was emitted with, so one that reads such an output at a different extent fails closed.
  std::vector<int> narrowedOutputs;
  auto noteNativeDataDependentOutputs = [&](int first, int last) {
    for (int s = first; s <= last; ++s) {
      if (!slots[s].hasDynamicOutputSize()) continue;
      for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
        const int outputSlot = slots[s].wiring.outputSlotIndices[o];
        if (outputSlot >= 0) narrowedOutputs.push_back(outputSlot);
      }
    }
  };

  for (int i = 0; i < static_cast<int>(compiledSeg->subKernels.size()); i++) {
    auto& subKernel = compiledSeg->subKernels[static_cast<size_t>(i)];

    if (nextSlotToRun < subKernel.startSlot_) {
      const Status flushed = runWindow();
      if (flushed != Status::OK) return flushed;
      if (!orderedRangeExecutor_) {
        DSP_THROW_SEG(FALLBACK, seg.def.startSlot,
                      "TritonGraphBackend(levelzero)::executeSegment: ordered range executor is missing for native "
                      "gap [%d-%d] before sub-kernel [%d-%d] in seg[%d-%d] -- admission/build mismatch: this backend "
                      "was admitted to run this range but was invoked without the plan's NativeSlotExecutor",
                      nextSlotToRun, subKernel.startSlot_ - 1, subKernel.startSlot_, subKernel.endSlot_,
                      seg.def.startSlot, seg.def.endSlot);
      }
      const Status gapStatus = orderedRangeExecutor_(nextSlotToRun, subKernel.startSlot_ - 1);
      if (gapStatus != Status::OK) {
        DSP_DIAG(FALLBACK, "TritonGraphBackend(levelzero)::executeSegment: ordered native range [%d-%d] failed with "
                 "%s (%d)",
                 nextSlotToRun, subKernel.startSlot_ - 1, dsp::dspStatusName(gapStatus), static_cast<int>(gapStatus));
        return gapStatus;
      }
      noteNativeDataDependentOutputs(nextSlotToRun, subKernel.startSlot_ - 1);
      // The gap ran on the host and returned after its last op, so its values are already where a value-dependent
      // shape function reads them: nothing to drain.
      std::string gapReshapeFailure;
      if (!tritonRevalidateOutputsAfterGap(slots, nextSlotToRun, subKernel.startSlot_, subKernel.endSlot_,
                                           externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                                           seg.slotArrayCache, [](int, int) -> std::string { return ""; },
                                           gapReshapeFailure)) {
        return failSegment(gapReshapeFailure);
      }
    }

    const bool skipThisKernel = tritonSkipKernels || (tritonMaxSubKernelIndex >= 0 && i > tritonMaxSubKernelIndex);
    if (skipThisKernel) {
      const Status flushed = runWindow();
      if (flushed != Status::OK) return flushed;
      if (orderedRangeExecutor_) {
        const Status skipStatus = orderedRangeExecutor_(subKernel.startSlot_, subKernel.endSlot_);
        if (skipStatus != Status::OK) {
          DSP_DIAG(FALLBACK, "TritonGraphBackend(levelzero)::executeSegment: native ordered range for skipped kernel "
                   "[%d-%d] failed with %s (%d)",
                   subKernel.startSlot_, subKernel.endSlot_, dsp::dspStatusName(skipStatus),
                   static_cast<int>(skipStatus));
          return skipStatus;
        }
        noteNativeDataDependentOutputs(subKernel.startSlot_, subKernel.endSlot_);
      }
    } else {
      if (!narrowedOutputs.empty()) {
        for (size_t ai = 0; ai < subKernel.argSlotMapping.size(); ++ai) {
          const auto& arg = subKernel.argSlotMapping[ai];
          if (!arg.isTensor() || arg.isOutput || !arg.shapeKnown ||
              std::find(narrowedOutputs.begin(), narrowedOutputs.end(), arg.slotIndex) == narrowedOutputs.end()) {
            continue;
          }
          NDArray* arr =
              planSourceArray(arg.slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
          if (arr == nullptr) {
            return failSegment("sub-kernel " + std::to_string(i) + " argument " + std::to_string(ai) + " (slot " +
                               std::to_string(arg.slotIndex) + ") resolved to a null array");
          }
          if (arr->lengthOf() != arg.elementCount()) {
            return failSegment("sub-kernel " + std::to_string(i) + " argument " + std::to_string(ai) + " (slot " +
                               std::to_string(arg.slotIndex) + ") was emitted for " +
                               std::to_string(static_cast<long long>(arg.elementCount())) +
                               " elements but its native data-dependent producer sized it to " +
                               std::to_string(static_cast<long long>(arr->lengthOf())) + " earlier in this segment");
          }
        }
      }
      DSP_DIAG(EXECUTE, "SUBKERNEL ENTRY(levelzero): subK[%d] [%d-%d] numArgs=%d indirect=%d", i,
               subKernel.startSlot_, subKernel.endSlot_, static_cast<int>(subKernel.argSlotMapping.size()),
               subKernel.useIndirectArgs ? 1 : 0);
      windowKernels.push_back(i);
    }
    totalKernelLaunches_++;
    if (subKernel.endSlot_ + 1 > nextSlotToRun) nextSlotToRun = subKernel.endSlot_ + 1;
  }

  {
    const Status flushed = runWindow();
    if (flushed != Status::OK) return flushed;
  }

  if (nextSlotToRun <= seg.def.endSlot) {
    if (!orderedRangeExecutor_) {
      DSP_THROW_SEG(FALLBACK, seg.def.startSlot,
                    "TritonGraphBackend(levelzero)::executeSegment: ordered range executor is missing for trailing "
                    "native gap [%d-%d] in seg[%d-%d] -- admission/build mismatch: this backend was admitted to run "
                    "this range but was invoked without the plan's NativeSlotExecutor",
                    nextSlotToRun, seg.def.endSlot, seg.def.startSlot, seg.def.endSlot);
    }
    const Status gapStatus = orderedRangeExecutor_(nextSlotToRun, seg.def.endSlot);
    if (gapStatus != Status::OK) {
      DSP_DIAG(FALLBACK, "TritonGraphBackend(levelzero)::executeSegment: trailing ordered native range [%d-%d] failed "
               "with %s (%d)",
               nextSlotToRun, seg.def.endSlot, dsp::dspStatusName(gapStatus), static_cast<int>(gapStatus));
      return gapStatus;
    }
  }
  return Status::OK;
}

// --- ADR-0144: data-dependent extents -------------------------------------------------------------------------------

bool TritonGraphBackend::lookupCompiledSegmentGenericScratch(GraphSegment& seg, NativeSlot* slots,
                                                             NDArray** externalInputs, int numExternalInputs,
                                                             NDArray** outputSlots, int totalOutputSlots,
                                                             int dataDependentSlot, void*& scratchDevice,
                                                             size_t& scratchBytes, bool& totalScratchValid,
                                                             size_t& totalScratchByteOffset) {
  scratchDevice = nullptr;
  scratchBytes = 0;
  totalScratchValid = false;
  totalScratchByteOffset = 0;
  const int execDevice = levelZeroSegmentDevice(seg, slots);
  if (execDevice < 0) return false;
  auto& scratchEnv = Environment::getInstance();
  SegmentCacheKey key(seg.def.startSlot, seg.def.endSlot, seg.def.shapeKeyState.compiledShapeKey, execDevice,
                      scratchEnv.tritonGraphCapture(), &seg,
                      computeSegInternalDtypeHash(slots, seg.def.startSlot, seg.def.endSlot, externalInputs,
                                                  numExternalInputs, outputSlots, totalOutputSlots));
  std::lock_guard<std::mutex> lock(cacheMtx_);
  auto it = cache_.find(key);
  const CompiledSegment* lookedUp = (it != cache_.end()) ? &it->second : nullptr;
  if (lookedUp == nullptr) lookedUp = findCompiledSegmentForLiveSegment(key);
  if (lookedUp == nullptr) return false;
  for (const auto& sk : lookedUp->subKernels) {
    if (dataDependentSlot < sk.startSlot_ || dataDependentSlot > sk.endSlot_) continue;
    if (sk.compactionTotalScratch < 0 || sk.compactionTotalScratch >= static_cast<int>(lookedUp->stageScratch.size()))
      return false;
    const auto& scratch = lookedUp->stageScratch[static_cast<size_t>(sk.compactionTotalScratch)];
    if (scratch.device == nullptr || scratch.bytes < sizeof(LongType) || scratch.type != DataType::INT64 ||
        sk.compactionTotalByteOffset > scratch.bytes - sizeof(LongType))
      return false;
    scratchDevice = scratch.device;
    scratchBytes = scratch.bytes;
    totalScratchValid = true;
    totalScratchByteOffset = sk.compactionTotalByteOffset;
    return true;
  }
  return false;
}

// GROW every compiled data-dependent output to its upper bound, LAUNCH the segment, SHRINK each to the count its
// compaction published (kernelspec::growDataDependentOutputs / shrinkDataDependentOutputs; see the CUDA overload in
// TritonGraphBackend_execute.cu for the contract). Nothing on this chip is captured, so the readback is always legal.
Status TritonGraphBackend::executeSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                                          NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                                          int totalOutputSlots, void* stream,
                                          DynamicOutputResizer* dynamicOutputResizer) {
  (void)request;
  if (!seg.def.rangeHasDataDependentExtent) {
    return executeSegment(seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots, stream);
  }
  auto* ddErrorRef = LaunchContext::defaultContext()->errorReference();
  auto failDd = [&](const std::string& reason) {
    std::string message = reason + " [Triton data-dependent-extent segment " + std::to_string(seg.def.startSlot) +
                          "-" + std::to_string(seg.def.endSlot) + ", ADR-0144, status=KERNEL_FAILURE (50)]";
    ddErrorRef->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
    ddErrorRef->setErrorMessage(message);
    DSP_DIAG_SEG(EXECUTE, seg.def.startSlot, "%s", message.c_str());
    return Status::KERNEL_FAILURE;
  };
  if (dynamicOutputResizer == nullptr) {
    return failDd("rangeHasDataDependentExtent segment admitted with no DynamicOutputResizer");
  }
  const int ordinal = levelZeroSegmentDevice(seg, slots);
  if (ordinal < 0) return failDd("the executing device is unknown");

  // GROW and SHRINK cover only the slots a compiled sub-kernel executes; a data-dependent slot the planner kept
  // native sizes its own output exactly.
  std::vector<std::pair<int, int>> compiledRanges;
  {
    auto& rangeEnv = Environment::getInstance();
    SegmentCacheKey key(seg.def.startSlot, seg.def.endSlot, seg.def.shapeKeyState.compiledShapeKey, ordinal,
                        rangeEnv.tritonGraphCapture(), &seg,
                        computeSegInternalDtypeHash(slots, seg.def.startSlot, seg.def.endSlot, externalInputs,
                                                    numExternalInputs, outputSlots, totalOutputSlots));
    std::lock_guard<std::mutex> lock(cacheMtx_);
    auto it = cache_.find(key);
    const CompiledSegment* compiled = (it != cache_.end()) ? &it->second : nullptr;
    if (compiled == nullptr) compiled = findCompiledSegmentForLiveSegment(key);
    if (compiled == nullptr) return failDd("no compiled segment is cached for the data-dependent-extent segment");
    for (const auto& sk : compiled->subKernels) {
      const int start = std::max(sk.startSlot_, seg.def.startSlot);
      const int end = std::min(sk.endSlot_, seg.def.endSlot);
      if (start <= end) compiledRanges.emplace_back(start, end);
    }
  }

  for (const auto& range : compiledRanges) {
    std::string growFailReason;
    if (kernelspec::growDataDependentOutputs(kernelspec::kEngineTriton, ordinal, slots, range.first, range.second,
                                             externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                                             dynamicOutputResizer, growFailReason) != Status::OK) {
      return failDd(growFailReason);
    }
  }

  const Status launchStatus =
      executeSegment(seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots, stream);
  if (launchStatus != Status::OK) return launchStatus;

  LevelZeroCompactionCountReader countReader(*this, seg, slots, externalInputs, numExternalInputs, outputSlots,
                                             totalOutputSlots, ordinal);
  for (const auto& range : compiledRanges) {
    std::string shrinkFailReason;
    if (kernelspec::shrinkDataDependentOutputs(kernelspec::kEngineTriton, ordinal, slots, range.first, range.second,
                                               externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                                               dynamicOutputResizer, countReader, nullptr,
                                               /*provenNonCaptured=*/true, shrinkFailReason) != Status::OK) {
      return failDd(shrinkFailReason);
    }
  }
  return Status::OK;
}

// --- Cache invalidation ----------------------------------------------------------------------------------------------

void TritonGraphBackend::invalidateCache() {
  std::lock_guard<std::mutex> lock(cacheMtx_);
  // Sub-kernel modules are shared (per device and content) and owned by the shared module table: clearing cache_
  // drops the segment references, and releaseOrphanSharedModules then unloads every module no segment holds.
  for (auto& entry : cache_) {
    releaseLevelZeroWorkspace(entry.second);
    for (auto& kernel : entry.second.subKernels) kernel.module.reset();
  }
  cache_.clear();
  noteBindingsChanged();
  aliasPreflightPassed_.clear();
  failedCache_.clear();
  dtypeIndex_.clear();
  lastCompilationAudit_.clear();
  releaseOrphanSharedModules();
}

void TritonGraphBackend::invalidateCacheForSegments(const std::vector<const GraphSegment*>& segmentInstances) {
  std::lock_guard<std::mutex> lock(cacheMtx_);
  int freedEntries = 0;
  int freedModules = 0;
  const std::unordered_set<const GraphSegment*> owners(segmentInstances.begin(), segmentInstances.end());
  auto it = cache_.begin();
  while (it != cache_.end()) {
    if (owners.count(it->first.segmentInstance) == 0) {
      ++it;
      continue;
    }
    releaseLevelZeroWorkspace(it->second);
    for (auto& kernel : it->second.subKernels) {
      if (kernel.module) {
        kernel.module.reset();
        freedModules++;
      }
    }
    const auto& k = it->first;
    dtypeIndex_.erase(DtypeIndexKey{k.startSlot, k.endSlot, k.shapeKey, k.deviceId, k.segmentInstance});
    aliasPreflightPassed_.erase(k.segmentInstance);
    noteBindingsChanged();
    freedEntries++;
    it = cache_.erase(it);
  }
  auto fit = failedCache_.begin();
  while (fit != failedCache_.end()) {
    if (owners.count(fit->segmentInstance) != 0) {
      fit = failedCache_.erase(fit);
    } else {
      ++fit;
    }
  }
  if (freedEntries > 0) {
    DSP_DIAG(MEMORY, "TritonGraphBackend(levelzero)::invalidateCacheForSegments: freed %d cache entries (released %d "
             "shared-module references) for %d segment instances",
             freedEntries, freedModules, static_cast<int>(segmentInstances.size()));
    evictAllDevicesIfOverBudget();
  }
}

// --- DspDeviceDispatch.h's Triton lane on this chip -------------------------------------------------------------------

GraphBackend* dspGetTritonBackend() { return &TritonGraphBackend::getInstance(); }

void dspTritonClearFailedCache() { TritonGraphBackend::getInstance().clearFailedSegmentCache(); }

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON && SD_LEVEL_ZERO && HAVE_LEVELZERO
