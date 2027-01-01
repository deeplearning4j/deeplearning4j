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

/**
 * NativeDynamicShapePlan - CUDA Platform Dispatch
 *
 * Contains all CUDA-specific platform dispatch implementations extracted from
 * NativeDynamicShapePlan.cpp. These functions are called by the platform-neutral
 * main .cpp file. On CPU builds, _cuda_stubs.cpp provides no-op/fallback
 * implementations instead.
 *
 * Also contains the CUDA graph capture audit methods (getHostOnlyOps,
 * printCaptureAudit, validateCapturedGraph).
 */

#ifdef SD_CUDA

// Win32 threading API (HANDLE/LPVOID/DWORD/CreateThread) is used in the _WIN32
// branch below to launch precompile workers with a 64 MB stack.
// MUST define these guards BEFORE including <windows.h>:
//   NOGDI  - suppresses wingdi.h's `#define ERROR 0`, which otherwise clobbers the
//            `ERROR` enumerator in execution/cuda/CudaGraphScheduler.h's
//            `enum class GraphState { ... ERROR }` (this TU includes that header),
//            producing nvcc "error: expected an identifier". We use no GDI here.
//   NOMINMAX - keeps windows.h from defining min()/max() macros that break the
//            templated CUDA/std code pulled in transitively.
//   WIN32_LEAN_AND_MEAN - trims rarely-used Win32 headers (also speeds the parse).
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef NOGDI
#define NOGDI
#endif
#include <windows.h>
#endif

#include <config.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/GraphBackendResolver.h>
#include <graph/ModeContract.h>
#include <graph/NativePlanCompiler.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspPhaseUtils.h>
#include <graph/DspHashUtils.h>
#include <graph/DspVerifyUtils.h>
#include <graph/DspSegmentLifecycle.h>
#include <graph/DspSegmentHelpers.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/dispatch/ArithmeticSequenceContractSlot.h>
#include <graph/cuda/CudaGraphReplayHandle.h>
#include <graph/DspStreamGuard.h>
#include <graph/DspThreadState.h>
#include <graph/gpu/DspCudaDispatch.h>
#include <graph/PlanExecutionContext.h>
#include <graph/CaptureStateGuard.h>
#include <graph/TeardownFault.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <helpers/cublasHelper.h>
#include <cublas_v2.h>
#include <execution/ZludaRuntime.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <memory/cuda/CaptureFreeWindow.h>
#include <memory/DspFaultCounters.h>
#include <execution/AffinityManager.h>
#include <execution/KernelStatusRecord.h>
#include <execution/LaunchContext.h>
#include <memory/MemoryCounter.h>
#include <helpers/cuda/CudaStreamCompat.h>
#include <helpers/cuda/ThreadCudaHandleRetirement.h>
#include <helpers/AttentionWorkspace.h>
#include <ops/declarable/helpers/kv_scatter.h>
#include <system/Environment.h>
#include <system/common.h>
#include <system/config/DispatchEpoch.h>
#include <optional>
#ifndef _WIN32
#include <pthread.h>
#endif
#if HAVE_TRITON
#include <graph/gpu/TritonGraphBackend.h>
#endif
#include <graph/GraphBackendNames.h>
#include <graph/RoutingPolicySegmentHelpers.h>
#include <graph/kernelspec/KernelSpec.h>

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <future>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <execution/ContextBuffers.h>

// Per-thread, per-device launch buffers (LaunchContext.cu); read directly so stream ordering
// never takes LaunchContext::defaultContext()'s global mutex (as DataBuffer.cu does).
sd::ContextBuffers& contextBuffersForCurrentDevice();
extern thread_local cudaStream_t tl_dspGapStream;
extern SD_TLS_EXPORT thread_local bool tl_cublasGapStreamReady;  // defined (global scope) in NativeDynamicShapePlan_batchgemm.cu

namespace sd {

void dspPublishThreadCompletionEvent(void* streamPtr);

namespace memory {
bool isCudaPoolStreamOrderedAllocation(void* ptr);
}  // namespace memory

namespace graph {

// Declared at namespace scope so MSVC/nvcc on Windows binds them to `sd::graph`
// rather than the global namespace.
extern bool dspHasSwitchedSegmentDevice();
extern uint64_t dspGetPlacementEpoch();
extern thread_local cudaStream_t tl_dspVerifiedNonCapturingStream;
extern thread_local bool tl_dspVerifiedNonCapturingScopeActive;

namespace dsp_host_arena {
void freePlanCaptureHostArena(const NativeDynamicShapePlan* plan);
}  // namespace dsp_host_arena

namespace {

// Every graph backend this artifact catalogs evicts the compiled state it keys on these live segment
// instances (GraphBackend::invalidateCacheForSegments) before the plan destroys them and their
// addresses become reusable. On a CUDA artifact the catalog is Triton GPU (HAVE_TRITON), NVRTC and PTX
// Template, the singletons the plan resolves (getGraphBackendCandidates checks the accessors against
// the table), so nothing is constructed here that the artifact does not already register. Call only
// after every listed segment's replay graphs are destroyed: a merged capture hands module ownership to
// handle 0 while later group graphs still reference those modules.
void invalidateBackendCachesForSegments(const std::vector<const GraphSegment*>& segmentInstances) {
  if (segmentInstances.empty()) return;
  for (const GraphBackendCatalogEntry& entry : graphBackendCatalogEntries()) {
    entry.instance()->invalidateCacheForSegments(segmentInstances);
  }
}

std::vector<const GraphSegment*> segmentInstancesOf(const std::vector<GraphSegment>& segments) {
  std::vector<const GraphSegment*> instances;
  instances.reserve(segments.size());
  for (const GraphSegment& segment : segments) instances.push_back(&segment);
  return instances;
}

void setCudaPlanFailureDetailV(const char* format, va_list args) {
  char message[512];
  std::vsnprintf(message, sizeof(message), format, args);
  auto* errorReference = LaunchContext::defaultContext()->errorReference();
  errorReference->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
  errorReference->setErrorMessage(message);
}

Status cudaPlanFailure(const char* format, ...) {
  va_list args;
  va_start(args, format);
  setCudaPlanFailureDetailV(format, args);
  va_end(args);
  return Status::KERNEL_FAILURE;
}

bool cudaPlanFailureBool(const char* format, ...) {
  va_list args;
  va_start(args, format);
  setCudaPlanFailureDetailV(format, args);
  va_end(args);
  return false;
}

// The plan's reusable cross-stream event on `device` (current). An event cannot be
// recorded on another device's stream, so it is re-created when the plan executes
// on a different device. Null if creation failed; consumers fail closed on null.
void* reusableCrossStreamEvent(void*& event, int& eventDevice, int device) {
  if (event != nullptr && eventDevice != device) {
    cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event));
    event = nullptr;
    eventDevice = -1;
  }
  if (event == nullptr) {
    cudaEvent_t created = nullptr;
    const cudaError_t createErr = cudaEventCreateWithFlags(&created, cudaEventDisableTiming);
    if (createErr == cudaSuccess) {
      event = static_cast<void*>(created);
      eventDevice = device;
    } else {
      DebugHelper::clearExpectedCudaError(createErr, "reusableCrossStreamEvent: cudaEventCreateWithFlags failed");
    }
  }
  return event;
}

void destroyReplayGraph(GraphReplayHandle* handle) {
  if (handle == nullptr) return;
  int currentDevice = -1;
  cudaGetDevice(&currentDevice);
  const int handleDevice = handle->getDeviceId();
  const bool switchedDevice =
      handleDevice >= 0 && currentDevice >= 0 && handleDevice != currentDevice;
  if (switchedDevice) cudaSetDevice(handleDevice);
  auto* cudaHandle = dynamic_cast<CudaGraphReplayHandle*>(handle);
  if (cudaHandle != nullptr) {
    cudaHandle->destroyGraphBeforeCapturedResources();
  }
  if (switchedDevice) cudaSetDevice(currentDevice);
}

void destroySegmentReplayGraphs(GraphSegment& seg) {
  destroyReplayGraph(seg.exec.replayHandle.get());
  for (auto& handle : seg.exec.compositeReplaySchedule.mergedReplayHandles) {
    destroyReplayGraph(handle.get());
  }
  for (auto& handle : seg.exec.compositeReplaySchedule.compositeReplayHandles) {
    destroyReplayGraph(handle.get());
  }
}

}  // namespace

// Passive BUF_FP diagnostic bridge for strided-batched matmuls.
// The bge lifecycle path invokes four accepted batched GEMMs during re-warmup
// and the same four again while building the outer composite. Ordinals 1/5
// identify slot 13; ordinal 7 identifies slot 49. Queue A/B/C fingerprints on
// the cuBLAS handle stream so they observe exact operands and results without
// synchronization.
static thread_local NativeDynamicShapePlan* tl_activeMmulFpPlan = nullptr;
static thread_local int tl_activeMmulFpStep = 0;
static thread_local int tl_activeMmulFpOrdinal = 0;

int recordActiveMmulFingerprintTriplet(const void* aPtr, size_t aBytes,
                                        const void* bPtr, size_t bBytes,
                                        const void* cPtr, size_t cBytes,
                                        cudaStream_t intendedStream,
                                        cudaStream_t handleStream,
                                        int mathMode, int pointerMode, int atomicsMode,
                                        bool deterministicWindow, bool ltDisabled,
                                        const void* workspacePtr, size_t workspaceBytes) {
  if (tl_activeMmulFpPlan == nullptr) return -1;
  const int ordinal = tl_activeMmulFpOrdinal++;
  if (ordinal != 1 && ordinal != 3 && ordinal != 5 && ordinal != 7) return ordinal;
  // Keep ordinal 7 (slot 49) on an isolated row: the earlier probes reuse
  // tracks 124-127, so sharing their post-capture row would overwrite evidence.
  const int fpStep = tl_activeMmulFpStep +
      (ordinal == 7 ? 40 : ((ordinal == 3 || ordinal >= 5) ? 32 : 0));
  tl_activeMmulFpPlan->recordBufFingerprintPublic(handleStream, fpStep, 124, aPtr, aBytes);
  tl_activeMmulFpPlan->recordBufFingerprintPublic(handleStream, fpStep, 125, bPtr, bBytes);
  tl_activeMmulFpPlan->recordBufFingerprintPublic(handleStream, fpStep, 126, cPtr, cBytes);
  DSP_DIAG(MEMORY,
           "BUF_FP_MMUL_SLOT plan=%p step=%d ordinal=%d slot=%d phase=%s A=%p bytesA=%zu B=%p bytesB=%zu C=%p bytesC=%zu intended=%p handle=%p math=%d pointer=%d atomics=%d deterministicWindow=%d ltDisabled=%d workspace=%p/%zu",
           (void*)tl_activeMmulFpPlan, fpStep, ordinal, ordinal == 7 ? 49 : 13,
           (ordinal == 3 || ordinal >= 5) ? "outer" : "warmup", aPtr, aBytes, bPtr, bBytes, cPtr, cBytes,
           (void*)intendedStream, (void*)handleStream, mathMode, pointerMode, atomicsMode,
           (int)deterministicWindow, (int)ltDisabled, workspacePtr, workspaceBytes);
  return ordinal;
}

void recordActiveMmulOutputFingerprint(int ordinal, const void* cPtr, size_t cBytes,
                                       cudaStream_t handleStream) {
  if (tl_activeMmulFpPlan == nullptr ||
      (ordinal != 1 && ordinal != 3 && ordinal != 5 && ordinal != 7)) return;
  const int fpStep = tl_activeMmulFpStep +
      (ordinal == 7 ? 40 : ((ordinal == 3 || ordinal >= 5) ? 32 : 0));
  tl_activeMmulFpPlan->recordBufFingerprintPublic(handleStream, fpStep, 127, cPtr, cBytes);
}

// Attributes a host wait issued by plan-executed backend code (Triton argument
// retirement, post-gap value-shape drains) to the plan executing on this
// thread (platformBeginExecution .. platformEndExecution); getPlanCaptureStats
// reports it as hostWaits=. No-op outside a plan execution.
void noteActivePlanHostWait() {
  if (tl_activeMmulFpPlan != nullptr) tl_activeMmulFpPlan->noteHostWait();
}

// -- Per-GPU CUDA graph capture/execution coordination -------------------
// Shared across _cuda.cu, _cudagraph.cu, and _gpubackend.cu (extern there).
//
// During CUDA graph capture, ANY concurrent CUDA operation on the same device
// that touches the legacy/default stream triggers cudaError 906. This includes
// cudaMemcpyAsync, kernel launches, and stream synchronization from other
// threads executing plans concurrently.
//
// Coordination strategy:
//   - captureActive[dev]: atomic flag, set when a thread is capturing on device
//   - captureCV[dev] + captureMtx[dev]: condition variable to wake blocked threads
//   - Before capture: set flag, wait for all concurrent executions to finish
//   - Before execution: wait if capture is active on this device
//
// The executing thread holds no long-lived lock - it just checks the flag at
// entry. The capture thread sets the flag and waits for a short drain period.
std::atomic<bool> g_captureActive[16] = {};
std::mutex g_captureMtx[16];
std::condition_variable g_captureCV[16];
// Count of threads currently executing on each device.
std::atomic<int> g_execCount[16] = {};

using SegmentLifecycleState = GraphSegmentExec::SegmentLifecycleState;

using namespace SegmentLifecycle;

namespace {

bool bindSegmentCudaDevice(const GraphSegment& segment,
                           NativeSlot* slots,
                           int numSlots,
                           const char* phase) {
  int targetDevice = -1;
  if (segment.def.startSlot >= 0 && segment.def.startSlot < numSlots) {
    targetDevice = slots[segment.def.startSlot].targetDeviceId;
  }
  if (targetDevice < 0) return true;

  // Device count never changes during a process lifetime - safe to cache.
  static thread_local int cachedDeviceCount = -1;
  if (cachedDeviceCount < 0) {
    int deviceCount = 0;
    cudaError_t countErr = cudaGetDeviceCount(&deviceCount);
    if (countErr != cudaSuccess || deviceCount <= 0) {
      DSP_DIAG(BACKEND, "NativeDSP::execute: %s seg[%d-%d] targetDeviceId=%d but CUDA device query failed: %s",
               phase, segment.def.startSlot, segment.def.endSlot, targetDevice,
               cudaGetErrorString(countErr));
      DebugHelper::clearExpectedCudaError(countErr, "bindSegmentCudaDevice: cudaGetDeviceCount failed");
      return cudaPlanFailureBool(
          "CUDA segment device binding failed during %s for seg[%d-%d]: "
          "cudaGetDeviceCount returned %d (%s), targetDevice=%d, deviceCount=%d",
          phase, segment.def.startSlot, segment.def.endSlot,
          static_cast<int>(countErr), cudaGetErrorString(countErr),
          targetDevice, deviceCount);
    }
    cachedDeviceCount = deviceCount;
  }
  if (targetDevice >= cachedDeviceCount) {
    DSP_DIAG(BACKEND, "NativeDSP::execute: %s seg[%d-%d] invalid targetDeviceId=%d (deviceCount=%d)",
             phase, segment.def.startSlot, segment.def.endSlot, targetDevice, cachedDeviceCount);
    return cudaPlanFailureBool(
        "CUDA segment device binding failed during %s for seg[%d-%d]: "
        "targetDevice=%d is outside deviceCount=%d",
        phase, segment.def.startSlot, segment.def.endSlot,
        targetDevice, cachedDeviceCount);
  }

  // Multi-GPU sharding: query the ACTUAL current device each time (do NOT cache it). Leaving
  // a segment bound to another device (platformRestoreSegmentDevice) restores the primary
  // device, so a cached "current device" would desync and skip a needed cudaSetDevice for
  // the next secondary segment. Only reached for targetDevice >= 0 (the sharding path);
  // single-GPU segments return at the targetDevice < 0 check above, so this adds no cost there.
  int currentDevice = -1;
  cudaError_t getErr = cudaGetDevice(&currentDevice);
  if (getErr != cudaSuccess) {
    DSP_DIAG(BACKEND, "NativeDSP::execute: %s seg[%d-%d] failed to query current CUDA device: %s",
             phase, segment.def.startSlot, segment.def.endSlot, cudaGetErrorString(getErr));
    DebugHelper::clearExpectedCudaError(getErr, "bindSegmentCudaDevice: cudaGetDevice failed");
    return cudaPlanFailureBool(
        "CUDA segment device binding failed during %s for seg[%d-%d]: "
        "cudaGetDevice returned %d (%s)",
        phase, segment.def.startSlot, segment.def.endSlot,
        static_cast<int>(getErr), cudaGetErrorString(getErr));
  }
  if (currentDevice != targetDevice) {
    cudaError_t setErr = cudaSetDevice(targetDevice);
    if (setErr != cudaSuccess) {
      DSP_DIAG(BACKEND, "NativeDSP::execute: %s seg[%d-%d] failed to switch CUDA device %d->%d: %s",
               phase, segment.def.startSlot, segment.def.endSlot,
               currentDevice, targetDevice, cudaGetErrorString(setErr));
      DebugHelper::clearExpectedCudaError(setErr, "bindSegmentCudaDevice: cudaSetDevice failed");
      return cudaPlanFailureBool(
          "CUDA segment device binding failed during %s for seg[%d-%d]: "
          "cudaSetDevice(%d) from device %d returned %d (%s)",
          phase, segment.def.startSlot, segment.def.endSlot,
          targetDevice, currentDevice, static_cast<int>(setErr),
          cudaGetErrorString(setErr));
    }
    DSP_DIAG(BACKEND, "NativeDSP::execute: %s seg[%d-%d] switched CUDA device %d->%d",
             phase, segment.def.startSlot, segment.def.endSlot, currentDevice, targetDevice);
  } else {
    DSP_DIAG(BACKEND, "NativeDSP::execute: %s seg[%d-%d] using CUDA device %d",
             phase, segment.def.startSlot, segment.def.endSlot, currentDevice);
  }
  return true;
}

// -- Multi-GPU op-segment sharding: per-segment device + TLS frames --------------
// platformBeginExecution pins the DSP stream/workspace thread-locals (tl_dspGapStream,
// tl_dspExecutionStream, tl_cublasWorkspacePtr, tl_cublasGapStreamReady) to the plan's
// PRIMARY device. A segment bound to another device (bindSegmentCudaDevice) would run every
// kernel/gemm/transfer on the primary device's stream and workspace (CUDA error 700 /
// CUBLAS_STATUS_EXECUTION_FAILED), so it gets this plan's NON-BLOCKING stream for its device.
// Not a blocking stream (per-thread or context stream): the segment's graphs are captured on
// it, and another thread's legacy-stream work on the same device invalidates a capture on a
// blocking stream (cudaErrorStreamCaptureImplicit). Each successful bind pushes a frame on
// this thread; leaving a frame restores the state it saved and the primary device. The
// segment loops live in host code (NativeDynamicShapePlan.cpp), which cannot touch CUDA TLS,
// so the member functions drive the frames rather than a RAII guard.
// Single-GPU (targetDeviceId < 0): frames without CUDA calls.
namespace {
struct SegmentDeviceFrame {
  const void* plan = nullptr;
  // Only a switched frame saved state; leaving any other frame is a no-op.
  bool switched = false;
  int primaryDevice = -1;
  int segmentDevice = -1;
  cudaStream_t gapStream = nullptr;
  decltype(tl_dspExecutionStream) execStream = nullptr;
  bool gapReady = false;
  decltype(tl_cublasWorkspacePtr) wsPtr = nullptr;
  decltype(tl_cublasWorkspaceSize) wsSize = 0;
  cudaStream_t segmentStream = nullptr;
  cudaEvent_t segmentEvent = nullptr;
};
// Innermost last. A bind can nest (a view materialized in its producer's segment scope);
// platformEndExecution closes the frames an early return or exception left open.
// SWEPT for the thread-exit CUDA-call-in-destructor hazard (see
// helpers/cuda/ThreadCudaHandleRetirement.h): SegmentDeviceFrame has no custom destructor, so the
// vector's implicit destructor touches no CUDA API at thread exit — an unconsumed frame's raw
// handles (gapStream/segmentStream/segmentEvent) just leak silently, they are never destroyed
// here. Safe as-is; no retire-pattern fix needed.
static thread_local std::vector<SegmentDeviceFrame> tl_segmentDeviceFrames;

// One past the index of the plan's innermost frame on this thread, or 0 if it has none.
size_t segmentFrameEnd(const void* plan) {
  size_t end = tl_segmentDeviceFrames.size();
  while (end > 0 && tl_segmentDeviceFrames[end - 1].plan != plan) end--;
  return end;
}

void leaveSegmentDevice(const SegmentDeviceFrame& frame) {
  if (!frame.switched) return;
  // ErrorReference is per device context. A failure recorded while this
  // segment was bound must reach the primary context the caller reads, and
  // must not stay behind to fail a later op on this device.
  auto* segmentErrors = LaunchContext::defaultContext()->errorReference();
  int pendingCode = segmentErrors->errorCode();
  const char* pending = segmentErrors->errorMessage();  // consumes the code
  std::string pendingMessage = pendingCode != 0 && pending != nullptr ? pending : "";
  if (pendingCode != 0 || (pending != nullptr && pending[0] != '\0')) {
    segmentErrors->setErrorCode(0);
    segmentErrors->setErrorMessage("");
  }
  // Later legacy- and blocking-stream work on this device (another plan, the copy that
  // delivers an output) must see the segment's writes, as it did when the segment ran on
  // the per-thread stream. Not inside a capture: the record would join it, the wait break it.
  cudaStream_t segmentStream = frame.segmentStream;
  cudaError_t orderError = cudaErrorStreamCaptureUnsupported;
  if (!DebugHelper::streamIsBeingCaptured(&segmentStream)) {
    orderError = cudaEventRecord(frame.segmentEvent, segmentStream);
    if (orderError == cudaSuccess) orderError = cudaStreamWaitEvent(nullptr, frame.segmentEvent, 0);
  }
  if (orderError != cudaSuccess) {
    // Reachable unprotected from ~NativeDynamicShapePlan() via platformFreePlanResources() ->
    // unwindSegmentDeviceFrames() (implicitly noexcept destructor path) as well as from the live
    // execute()/platformEndExecution() unwind at line ~3529 -- must not throw here either way: a
    // throw would also skip the cudaSetDevice(frame.primaryDevice) restore and the error-context
    // hand-off below, leaving the thread on the wrong device.
    DebugHelper::clearExpectedCudaErrorNoexcept(orderError, "leaveSegmentDevice: stream ordering failed");
    if (pendingCode == 0) {
      char message[256];
      std::snprintf(message, sizeof(message),
                    "DSP segment on device %d could not order its stream before returning to "
                    "device %d: %s",
                    frame.segmentDevice, frame.primaryDevice, cudaGetErrorString(orderError));
      pendingCode = static_cast<int>(Status::KERNEL_FAILURE);
      pendingMessage = message;
    }
  }
  tl_dspGapStream = frame.gapStream;
  tl_dspExecutionStream = frame.execStream;
  // Handles are per (thread, device): the primary device's handle still has the stream and
  // workspace this flag describes.
  tl_cublasGapStreamReady = frame.gapReady;
  tl_cublasWorkspacePtr = frame.wsPtr;
  tl_cublasWorkspaceSize = frame.wsSize;
  cudaSetDevice(frame.primaryDevice);
  if (pendingCode != 0) {
    auto* primaryErrors = LaunchContext::defaultContext()->errorReference();
    if (primaryErrors->errorCode() == 0) {
      primaryErrors->setErrorMessage(
          pendingMessage.empty()
              ? "DSP secondary-device segment failed without backend detail"
              : pendingMessage);
      primaryErrors->setErrorCode(pendingCode);
    }
  }
}

// Leaves frames innermost first until `depth` remain.
void unwindSegmentDeviceFrames(size_t depth) {
  while (tl_segmentDeviceFrames.size() > depth) {
    const SegmentDeviceFrame frame = tl_segmentDeviceFrames.back();
    tl_segmentDeviceFrames.pop_back();
    leaveSegmentDevice(frame);
  }
}

// Streams that can hold this execution's writes on the plan's primary device.
// Segments dispatch on the thread's DSP execution stream (dispatchSegment reads
// dspGetExecutionStream()): the plan-owned stream under execute(), the caller's
// stream on the frozen fast path and under executeSteadyState(). Without one
// (precompilePlan through the C API outside an execution) dispatch runs on the
// LaunchContext stream. Per-buffer write events are suppressed during DSP
// execution, so a cross-device reader must complete the stream a producer
// actually ran on. While a segment on another device is bound, the plan's
// outermost switched frame (tl_segmentDeviceFrames) holds them.
struct PrimaryProducerStreams {
  int device = -1;
  cudaStream_t execution = nullptr;
  cudaStream_t gap = nullptr;
};

PrimaryProducerStreams primaryProducerStreams(const void* plan) {
  PrimaryProducerStreams streams;
  for (const auto& frame : tl_segmentDeviceFrames) {
    if (frame.plan != plan || !frame.switched) continue;
    streams.device = frame.primaryDevice;
    streams.execution = reinterpret_cast<cudaStream_t>(frame.execStream);
    streams.gap = frame.gapStream;
    return streams;
  }
  const cudaError_t devErr = cudaGetDevice(&streams.device);
  if (devErr == cudaSuccess) {
    streams.execution = reinterpret_cast<cudaStream_t>(tl_dspExecutionStream);
    streams.gap = tl_dspGapStream;
    if (streams.execution == nullptr) {
      auto* launchStream = LaunchContext::defaultContext()->getCudaStream();
      if (launchStream != nullptr) streams.execution = *launchStream;
    }
  } else {
    DebugHelper::clearExpectedCudaError(devErr, "primaryProducerStreams: cudaGetDevice failed");
    streams.device = -1;
  }
  return streams;
}

// Whether `stream` is capturing. A capturing stream can neither record an event an eager stream
// waits on nor wait on an eager event (either would join or break the capture).
bool streamCapturing(cudaStream_t stream) {
  cudaStream_t probe = stream;
  return DebugHelper::streamIsBeingCaptured(&probe);
}

// Device of a stream handle; the legacy/per-thread pseudo handles name a stream of `current`.
// -1 when the query fails (the benign error is cleared). Never called on a capturing stream.
int streamDeviceOf(cudaStream_t stream, int current) {
  if (stream == nullptr || stream == cudaStreamPerThread || stream == cudaStreamLegacy) return current;
  int device = -1;
  const cudaError_t devErr = sd::cudaStreamGetDeviceCompat(stream, &device);
  if (devErr != cudaSuccess) {
    DebugHelper::clearExpectedCudaError(devErr, "streamDeviceOf: cudaStreamGetDevice failed");
    return -1;
  }
  return device;
}

// This thread's launch stream on the current device: the ContextBuffers exec stream ops use when
// no DSP stream override is installed. nullptr when this thread never launched there (it is not
// created just for ordering).
cudaStream_t threadLaunchStreamForCurrentDevice() {
  auto& buffers = contextBuffersForCurrentDevice();
  if (!buffers.isInitialized()) return nullptr;
  auto* stream = reinterpret_cast<cudaStream_t*>(buffers.execStream());
  return stream != nullptr ? *stream : nullptr;
}

// Orders one stream after another with per-thread events, one per device (an event records only
// on a stream of the device it was created on). Each handle is used with its own device current,
// so the per-thread pseudo handle names that device's stream. cudaStreamWaitEvent snapshots the
// record current when it is issued, so re-recording leaves earlier waits intact. Restores the
// current device. Device-side only: the host never waits.
struct CrossDeviceOrderEvents {
  std::vector<cudaEvent_t> events;

  ~CrossDeviceOrderEvents() {
    // No CUDA API call here — this thread may be mid-exit. See
    // helpers/cuda/ThreadCudaHandleRetirement.h for why (a thread_local destructor calling back
    // into the CUDA driver races libcuda's own per-thread teardown — confirmed live with gdb on a
    // hung CudaDataBufferCopyTest fork) and the shared retire()/drain() facility this struct and
    // order() below use.
    for (size_t device = 0; device < events.size(); device++) {
      if (events[device] != nullptr) sd::memory::retireEvent(events[device], static_cast<int>(device));
    }
  }

  cudaError_t order(cudaStream_t signaller, int signallerDevice, cudaStream_t waiter, int waiterDevice) {
    // Opportunistic, bounded, capture-safe drain of handles retired by threads that have since
    // exited. This call site is reached only by a live thread actively ordering a cross-device
    // dependency — UNLESS either stream is mid-capture, so both must be checked before draining
    // (drainRetiredThreadCudaHandles(stream) only gates on the one stream it is given).
    if (!sd::memory::callerStreamCaptures(signaller) && !sd::memory::callerStreamCaptures(waiter)) {
      sd::memory::drainRetiredThreadCudaHandles(signaller);
    }
    if (signallerDevice < 0 || waiterDevice < 0) return cudaErrorInvalidDevice;
    if (signaller == waiter && signallerDevice == waiterDevice) return cudaSuccess;
    int currentDevice = -1;
    cudaError_t err = cudaGetDevice(&currentDevice);
    if (err != cudaSuccess) return err;
    if (currentDevice != signallerDevice) err = cudaSetDevice(signallerDevice);
    if (err == cudaSuccess && events.size() <= static_cast<size_t>(signallerDevice))
      events.resize(static_cast<size_t>(signallerDevice) + 1, nullptr);
    if (err == cudaSuccess && events[signallerDevice] == nullptr) {
      err = cudaEventCreateWithFlags(&events[signallerDevice], cudaEventDisableTiming);
      if (err != cudaSuccess) events[signallerDevice] = nullptr;
    }
    if (err == cudaSuccess) err = cudaEventRecord(events[signallerDevice], signaller);
    if (err == cudaSuccess && waiterDevice != signallerDevice) err = cudaSetDevice(waiterDevice);
    if (err == cudaSuccess) err = cudaStreamWaitEvent(waiter, events[signallerDevice], 0);
    const cudaError_t restoreErr = cudaSetDevice(currentDevice);
    return err != cudaSuccess ? err : restoreErr;
  }
};
thread_local CrossDeviceOrderEvents tl_crossDeviceOrder;

// The streams that can hold this plan's writes to (or reads of) memory on `device`, which must
// be current: the plan's own stream there (segmentDeviceStream: the plan-owned stream, else the
// one its segments on that device run on), the primary execution and gap streams when `device`
// is the primary device, this thread's launch stream there (slot-by-slot ops without a DSP
// stream override) and the per-thread transfer stream (coherence/materialization). Distinct,
// non-null and uncaptured; never the whole device: another plan may be capturing on it.
struct DeviceProducerStreams {
  cudaStream_t streams[5] = {};
  int devices[5] = {-1, -1, -1, -1, -1};
  int count = 0;

  void add(cudaStream_t stream, int current) {
    if (stream == nullptr || count == 5) return;
    for (int i = 0; i < count; i++) {
      if (streams[i] == stream) return;
    }
    if (streamCapturing(stream)) return;
    const int device = streamDeviceOf(stream, current);
    if (device < 0) return;
    streams[count] = stream;
    devices[count] = device;
    count++;
  }
};

DeviceProducerStreams deviceProducerStreams(int device, const PrimaryProducerStreams& primary,
                                            cudaStream_t planStream, bool includeTransfer) {
  DeviceProducerStreams producers;
  producers.add(planStream, device);
  if (device == primary.device) {
    producers.add(primary.execution, device);
    producers.add(primary.gap, device);
  }
  producers.add(threadLaunchStreamForCurrentDevice(), device);
  if (includeTransfer) producers.add(cudaStreamPerThread, device);
  return producers;
}

// Per-thread pinned relay scratch for one (source, destination) device pair, reused across
// copies; DataBuffer::migrate's MigrateStageScratch protocol. `staged` (source device) marks a
// chunk landed in the scratch; `released` (destination device) marks the last copy that read it.
// A grown scratch is freed through CudaMemoryPool behind a stream that already waits for its
// last reader; the live one is retired with every tracked host allocation by
// CudaMemoryPool::release().
struct CrossDeviceRelayScratch {
  void* pointer = nullptr;
  size_t capacity = 0;
  cudaEvent_t staged = nullptr;
  int stagedDevice = -1;
  cudaEvent_t released = nullptr;
  int releasedDevice = -1;
  bool pending = false;

  ~CrossDeviceRelayScratch() {
    // No CUDA API call here — this thread may be mid-exit. See
    // helpers/cuda/ThreadCudaHandleRetirement.h.
    sd::memory::retireEvent(staged, stagedDevice);
    sd::memory::retireEvent(released, releasedDevice);
  }

  // Creates `event` on the current device `device` once.
  static cudaError_t ensureEvent(cudaEvent_t& event, int& eventDevice, int device) {
    if (event != nullptr && eventDevice == device) return cudaSuccess;
    if (event != nullptr) return cudaErrorInvalidResourceHandle;  // keyed per device pair
    cudaError_t err = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    if (err != cudaSuccess) {
      event = nullptr;
      return err;
    }
    eventDevice = device;
    return cudaSuccess;
  }

  // Scratch of at least `bytes` that `writer` (a stream of the current device) may fill: it
  // first waits for the previous reader. nullptr with `err` set on failure.
  void* acquire(memory::CudaMemoryPool& pool, size_t bytes, cudaStream_t writer, cudaError_t& err) {
    // Opportunistic, bounded, capture-safe drain of handles retired by threads that have since
    // exited. This call site is reached only by a live thread actively acquiring relay scratch on
    // `writer`, and the drain itself gates on whether `writer` is mid-capture, so a single-stream
    // call is safe unconditionally. See helpers/cuda/ThreadCudaHandleRetirement.h.
    sd::memory::drainRetiredThreadCudaHandles(writer);
    err = cudaSuccess;
    if (pending) {
      err = cudaStreamWaitEvent(writer, released, 0);
      if (err != cudaSuccess) return nullptr;
    }
    if (capacity < bytes) {
      // Freed behind `writer`, which already waits for the scratch's last reader.
      if (pointer != nullptr) pool.free(pointer, -1, writer);
      pointer = pool.allocatePinnedHost(bytes);
      capacity = pointer != nullptr ? bytes : 0;
      pending = false;
      if (pointer == nullptr) err = cudaErrorMemoryAllocation;
    }
    return pointer;
  }
};
thread_local std::unordered_map<uint32_t, CrossDeviceRelayScratch> tl_crossDeviceRelayScratch;
}  // namespace

}  // namespace

// ===============================================================================
// Platform dispatch: Frozen graph fast path
// ===============================================================================

extern thread_local const NativeDynamicShapePlan* tl_verifiedSlotHashPlan;
extern thread_local int tl_verifiedSlotHashStartSlot;
extern thread_local int tl_verifiedSlotHashEndSlot;
extern thread_local LongType tl_verifiedSlotHashValue;

// Steady-state host-path helpers (shared with prereplay/cudagraph via namespace sd::graph).
// Caches whether a non-null CUDA stream was created without cudaStreamNonBlocking
// (i.e. a default blocking stream, which CUDA implicitly synchronizes with stream 0).
bool dspIsBlockingCudaStream(cudaStream_t stream) {
  if (stream == nullptr) return false;
  struct BlockingStreamEntry {
    cudaStream_t stream = nullptr;
    bool blocking = false;
  };
  static thread_local BlockingStreamEntry tl_streamFlagsCache[16];
  static thread_local int tl_streamFlagsNext = 0;
  for (int i = 0; i < 16; ++i) {
    if (tl_streamFlagsCache[i].stream == stream) {
      return tl_streamFlagsCache[i].blocking;
    }
  }
  unsigned int flags = 0;
  cudaError_t err = cudaStreamGetFlags(stream, &flags);
  if (err != cudaSuccess) {
    DebugHelper::clearExpectedCudaError(err, "dspIsBlockingCudaStream: cudaStreamGetFlags failed");
    return false;
  }
  const bool blocking = ((flags & cudaStreamNonBlocking) == 0);
  tl_streamFlagsCache[tl_streamFlagsNext] = {stream, blocking};
  tl_streamFlagsNext = (tl_streamFlagsNext + 1) & 15;
  return blocking;
}

thread_local cudaStream_t tl_steadyStateLcOrderedStream = nullptr;
thread_local cudaStream_t tl_steadyStateDspOrderedStream = nullptr;

// Per-nesting-depth state for steady-state deterministic cuBLAS handling:
//   0 = not applied / not required (e.g. TF32 opt-in or mode does not require it)
//   1 = platformSetDeterministicCublas(true) was applied and must be restored on teardown
//   2 = deferred because all segments are pure captured graphs (0 live cuBLAS ops);
//       if platformTryFrozenFastPath falls back (Status::MAYBE), materialize it first.
static thread_local std::vector<uint8_t> tl_steadyStateDetCublasStack;

static bool canSkipLiveCublasForPureReplay(
    const NativeDynamicShapePlan* plan,
    const std::vector<GraphSegment>& segments,
    bool isReplaying,
    bool hasDynamicBoundaries,
    GraphExecutionMode mode) {
  if (!isReplaying || hasDynamicBoundaries || segments.empty()) return false;
  if (!ModeContract::forMode(mode).allowsFrozenFastPath) return false;
  for (const auto& seg : segments) {
    if (seg.def.allFrozenConstants) continue;
    if (!seg.def.isCapturable || isTerminalOutcome(seg.exec.outcome)) return false;
    if (seg.exec.executionCount == 0 || seg.exec.needsArgRefresh()) return false;
    if (seg.exec.replayHandle != nullptr && seg.exec.replayHandle->isReady()) {
      continue;
    }
    const auto& sched = seg.exec.compositeReplaySchedule;
    if (sched.units.empty() || sched.mergedReplayHandles.empty() || seg.exec.hasGapsInGraph()) {
      return false;
    }
    const size_t numHandles = sched.mergedReplayHandles.size();
    for (const auto& u : sched.units) {
      if (u.mergedGroupId < 0 ||
          u.mergedGroupId >= static_cast<int>(numHandles) ||
          sched.mergedReplayHandles[u.mergedGroupId] == nullptr) {
        return false;
      }
    }
  }
  return true;
}

static bool isSingleDevicePlanNoSwitch(
    const NativeDynamicShapePlan* plan,
    const NativeSlot* slots,
    int numSlots,
    int execDeviceId) {
  if (dspHasSwitchedSegmentDevice()) return false;
  struct SingleDevCache {
    const NativeDynamicShapePlan* plan = nullptr;
    const NativeSlot* slotsPtr = nullptr;
    int numSlots = 0;
    int execDeviceId = -1;
    uint64_t epoch = 0;
    bool singleDevice = false;
  };
  static thread_local SingleDevCache tl_cache[16];
  static thread_local int tl_next = 0;
  const uint64_t curEpoch = dspGetPlacementEpoch();
  for (int i = 0; i < 16; ++i) {
    const auto& e = tl_cache[i];
    if (e.plan == plan && e.slotsPtr == slots && e.numSlots == numSlots &&
        e.execDeviceId == execDeviceId && e.epoch == curEpoch) {
      return e.singleDevice;
    }
  }
  bool singleDev = true;
  for (int s = 0; s < numSlots; ++s) {
    const int td = slots[s].targetDeviceId;
    if (td >= 0 && td != execDeviceId) {
      singleDev = false;
      break;
    }
  }
  tl_cache[tl_next] = {plan, slots, numSlots, execDeviceId, curEpoch, singleDev};
  tl_next = (tl_next + 1) & 15;
  return singleDev;
}

Status NativeDynamicShapePlan::platformTryFrozenFastPath(
    NDArray** externalInputs, int numExternalInputs,
    NDArray** requestedOutputs, int numRequestedOutputs, void* stream,
    const std::vector<bool>* deliverOutputs) {

  // If platformSetupSteadyStateCuda deferred deterministic cuBLAS for pure graph
  // replay, materialize it automatically on ANY soft fallback (Status::MAYBE) so
  // phaseReplay() sees the exact same deterministic cuBLAS state as always.
  struct DeferredDetCublasFallbackGuard {
    NativeDynamicShapePlan* plan;
    bool succeeded = false;
    ~DeferredDetCublasFallbackGuard() {
      if (!succeeded && !tl_steadyStateDetCublasStack.empty() &&
          tl_steadyStateDetCublasStack.back() == 2) {
        plan->platformSetDeterministicCublas(true);
        tl_steadyStateDetCublasStack.back() = 1;
      }
    }
  } detCublasFallbackGuard{this, false};

  // Soft preconditions - return MAYBE so the caller falls through to normal execution.
  if (ModeContract::forMode(graphExecutionMode_).isSlotBySlot || planLifecycle_.isSlotBySlot()) {
    return Status::MAYBE;
  }
  if (executeCount_ < 1) {
    return Status::MAYBE;
  }
  // The frozen fast path requires shapes to be frozen and all segments to have
  // ready replay handles (monolithic or composite). Without this check, early
  // executions fall through to compositeReplay with empty schedules -> KERNEL_FAILURE.
  if (!planLifecycle_.isInFrozenOrReplayState() || !allSegmentsReplayReady()) {
    return Status::MAYBE;
  }
  // A dynamic cross-segment boundary must be produced first and then hashed by
  // ordered segment dispatch. Whole-plan replay cannot validate that dependency
  // and would launch a graph compiled for a prior boundary extent.
  if (hasDynamicSegmentBoundaries_) {
    return Status::MAYBE;
  }
  // After markVariable(), invalidateSegmentCaptures resets segment executionCount
  // to 0 and clears replay handles. However, the plan-level planLifecycle_.isShapesFrozen() stays
  // true and executeCount_ is NOT reset. If allSegmentsReplayReady() still returns
  // true (e.g., the handle wasn't fully cleared due to a code path bug), the
  // frozen fast path would replay a stale CUDA graph with baked-in addresses from
  // before markVariable - causing stuck/repeating outputs.
  //
  // Defensive gate: if ANY capturable segment has executionCount==0, it was
  // recently invalidated and needs warmup+recapture. Skip the frozen fast path
  // and let phaseReplay handle it through executeSegmentWithGraph (which does
  // slot-by-slot warmup when executionCount < CAPTURE_MIN_WARMUPS).
  for (auto& seg : segments_) {
    if (seg.def.allFrozenConstants) continue;
    if (isTerminalOutcome(seg.exec.outcome)) continue;
    if (!seg.def.isCapturable) continue;
    if (seg.exec.executionCount == 0) {
      DSP_DIAG(EXECUTE, "FROZEN_FAST_PATH: SKIP - seg[%d-%d] executionCount=0 "
               "(recently invalidated by markVariable), needs warmup+recapture",
               seg.def.startSlot, seg.def.endSlot);
      return Status::MAYBE;
    }
  }
  // Mode contract: some modes explicitly disable the frozen fast path.
  if (!ModeContract::forMode(graphExecutionMode_).allowsFrozenFastPath) {
    return Status::MAYBE;
  }

  // Ensure VERIFY diagnostics are enabled and at FULL level when tritonVerifyKernels is on.
  if (Environment::getInstance().tritonVerifyKernels()) {
    if (!DSP_DIAG_ENABLED(VERIFY)) {
      sd::graph::DspDiagnostics::getInstance().enableCategories(sd::graph::DSP_DIAG_VERIFY);
      sd::graph::DspDiagnostics::getInstance().setLevel(sd::graph::DSP_LEVEL_FULL);
    }
  }

  using Clock = std::chrono::high_resolution_clock;
  const bool timingOn = executionTimingEnabled_ || DSP_DIAG_ENABLED(TIMING);
  auto t0 = timingOn ? Clock::now() : Clock::time_point{};
  // Per-phase host time of this step (TIMING ledger; stamped only when enabled).
  auto stamp = [&]() { return timingOn ? Clock::now() : Clock::time_point{}; };
  auto elapsedUs = [](Clock::time_point from, Clock::time_point to) {
    return static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(to - from).count());
  };
  Clock::time_point tSynced, tViewsRefreshed, tDriftChecked;
  long long migrateUs = 0, replayUs = 0;

  // A pending CUDA error here means some earlier, unrelated work on this
  // thread left the context poisoned (there is no specific checked call right
  // before this one whose error we are clearing - see AGENTS.md "never a
  // fallback"). Replaying a captured graph on top of that would silently
  // produce garbage outputs instead of surfacing the real fault, so fail
  // closed through this function's existing Status return contract.
  const cudaError_t preReplayErr = cudaGetLastError();
  if (preReplayErr != cudaSuccess) {
    return cudaPlanFailure(
        "CUDA frozen fast-path replay entry found a pending CUDA error: %s",
        cudaGetErrorString(preReplayErr));
  }

  // Replay on the stream this execution installed: the plan-owned stream under
  // execute(), the caller's stream under executeSteadyState(). The execution
  // context, output delivery and the completion event all name that stream,
  // and entry/exit events order the caller's stream against it. Replaying on
  // the raw caller stream under execute() left delivery completing the idle
  // plan stream and gathering view outputs before the replay wrote them.
  cudaStream_t cudaStr = reinterpret_cast<cudaStream_t>(dspGetExecutionStream());
  if (cudaStr == nullptr && stream != nullptr) cudaStr = *static_cast<cudaStream_t*>(stream);
  stream = &cudaStr;
  sd::graph::DspStreamGuard dspStreamGuard(cudaStr);

  // Scoped non-capturing stream cache: populated inside ensureAndSyncStagingBuffers
  // only after a real cudaStreamIsCapturing query returns false on cudaStr, and
  // unconditionally cleared on exit (and by CudaGraphHandle::beginCapture).
  // Eliminates 2 redundant cudaStreamIsCapturing driver calls per step inside
  // CudaGraphHandle::launchTracked and TritonGraphBackend::recordArgumentSubmission.
  struct ScopedVerifiedNonCapturingGuard {
    cudaStream_t prevStream;
    bool prevActive;
    ScopedVerifiedNonCapturingGuard()
        : prevStream(tl_dspVerifiedNonCapturingStream),
          prevActive(tl_dspVerifiedNonCapturingScopeActive) {
      tl_dspVerifiedNonCapturingStream = nullptr;
      tl_dspVerifiedNonCapturingScopeActive = true;
    }
    ~ScopedVerifiedNonCapturingGuard() {
      tl_dspVerifiedNonCapturingStream = prevStream;
      tl_dspVerifiedNonCapturingScopeActive = prevActive;
    }
  } verifiedNonCapturingGuard;

  // Unified pre-replay sync for all segments: cross-stream ordering + H2D
  // variable inputs + D2D staging. Idempotent (PlanExecutionContext dedup flags).
  // Set GRAPH_REPLAY target: frozen fast path always replays captured graphs.
  {
    auto* execCtx = static_cast<PlanExecutionContext*>(activeExecCtx_);
    if (execCtx != nullptr) {
      execCtx->execTarget = ExecTarget::GRAPH_REPLAY;
    }
  }
  // A plan without external inputs stages nothing: its input array may be null.
  DspStagingSyncResult syncResult = performPreReplaySync(
      externalInputs, numExternalInputs, stream, "frozen_fast_path");
  if (!syncResult.ok() || (numExternalInputs > 0 && syncResult.effectiveExternals == nullptr)) {
    DSP_DIAG(EXECUTE,
             "FROZEN_FAST_PATH: input staging failed status=%d cudaError=%d - aborting",
             static_cast<int>(syncResult.status), syncResult.cudaError);
    return cudaPlanFailure(
        "CUDA frozen fast-path input staging failed: syncStatus=%d, "
        "cudaError=%d (%s)",
        static_cast<int>(syncResult.status), syncResult.cudaError,
        cudaGetErrorString(static_cast<cudaError_t>(syncResult.cudaError)));
  }
  // Keep the caller table as the source for every device. effectiveExternals_
  // is rewritten by each device's staging pass and cannot itself be that source.
  tSynced = stamp();

  // -- NO gap-stream guard at this layer (by design - do not re-add) ---------
  // The frozen fast path must NOT install a GapStreamGuard. Gap-stream ownership
  // belongs to whoever actually runs live inter-island gap ops, and only one
  // of the three per-segment branches below does:
  //   ? Composite segments  -> compositeReplay() installs its OWN GapStreamGuard
  //                           AFTER its own performPreReplaySync (gpubackend.cu
  //                           ~1099). It alone runs the gap matmuls; this path
  //                           delegates to it, exactly like the execute() path.
  //   ? Monolithic segments -> replayMonolithicGraph() replays a single captured
  //                           graph with every op baked in - no live gap ops.
  //   ? Terminal/non-capturable -> executeSegmentSlotBySlot() runs kernel-free
  //                           reshape/view/identity ops on the LaunchContext
  //                           stream - no cross-stream ordering requirement.
  //
  // A guard HERE is not merely redundant, it is doubly harmful:
  //   1. getCudaStream() overrides on tl_dspGapStream ONLY (LaunchContext.cu:224).
  //      With the guard active, performPreReplaySync (line 263) would observe
  //      getCudaStream()==cudaStr, so its cross-stream fence self-identifies
  //      (`defaultStream == cudaStr`) and is SILENTLY DROPPED -> the replayed
  //      Triton island reads stale capture-time attention masks / position_ids
  //      -> FROZEN token (the 27136-stuck decode). The retained DspStreamGuard
  //      above sets tl_dspExecutionStream (a different TL) and does NOT feed
  //      getCudaStream(), so the fence above fires correctly on the real stream.
  //   2. Holding the guard across the compositeReplay call double-routes the
  //      cuBLAS gap-stream setup -> null gap-matmul arg -> SIGSEGV in
  //      batchedGemmCastFloat2Half.
  // df8cee5d5f added a guard here (before the sync); the correct layer is inside
  // compositeReplay, not here.

  // -- Refresh stale view wrappers before replay ---------------------------
  // View ops (reshape, permute) create NDArray wrappers that alias their
  // input's DataBuffer. During CUDA graph capture, downstream compute kernels
  // (mmul, softmax) are recorded with the capture-time device addresses from
  // these view wrappers. If external input arrays are swapped between steps
  // (new NDArray objects with different specialBuffer() addresses), the view
  // wrappers become stale - but the captured CUDA graph still holds the old
  // addresses, causing error 700 on replay.
  //
  // The normal execute() path refreshes at NativeDynamicShapePlan.cpp line 2485,
  // but only when isShapesFrozen(). Once the plan enters REPLAYING, that guard
  // is false and the frozen fast path (this method) handles all execution -
  // so the refresh must happen here as well.
  int totalRefreshedViews = 0;
  for (size_t ri = 0; ri < segments_.size(); ri++) {
    totalRefreshedViews += refreshStaleViewWrappersInSegment(segments_[ri], syncResult.effectiveExternals, numExternalInputs);
  }
  tViewsRefreshed = stamp();

  // -- Slot address drift detection ------------------------------------------
  // The monolithic CUDA graph has native op (cuBLAS) pointer arguments baked
  // into graph nodes at capture time. If any output slot's specialBuffer()
  // address changed since capture (e.g., view wrapper refresh created new
  // NDArray objects backed by different DataBuffers), replaying the graph
  // would dereference stale device pointers -> CUDA error 700.
  //
  // Match compositeReplay's stability contract (kAddrStableSkipThreshold=3,
  // kAddrRecheckInterval=64): when refreshStaleViewWrappersInSegment made zero
  // changes, no arg refresh is pending, and the segment's slot hash has already
  // matched across >= 3 replays, skip the O(numSlots) hash except on every 64th
  // execution. Any refreshed view or pending arg refresh always forces a full check.
  static constexpr int kFastPathSlotStableSkipThreshold = 3;
  static constexpr int kFastPathSlotRecheckInterval = 64;
  for (size_t segIdx = 0; segIdx < segments_.size(); segIdx++) {
    GraphSegment& seg = segments_[segIdx];
    if (seg.def.allFrozenConstants) continue;
    if (isTerminalOutcome(seg.exec.outcome) || !seg.def.isCapturable) continue;
    if (seg.exec.capturedSlotAddrHash == 0) continue;

    const bool skipSlotDriftCheck =
        (totalRefreshedViews == 0) &&
        !seg.exec.needsArgRefresh() &&
        (seg.exec.slotAddrStableCount >= kFastPathSlotStableSkipThreshold) &&
        ((seg.exec.executionCount % kFastPathSlotRecheckInterval) != 0);
    if (!skipSlotDriftCheck) {
      LongType currentAddrHash = dspObservedSlotAddrHash(
          slots_, numSlots_, outputSlots_, seg.def.startSlot, seg.def.endSlot,
          totalOutputSlots_);
      if (seg.exec.slotAddrDrifted(currentAddrHash)) {
        seg.exec.slotAddrStableCount = 0;
        DSP_DIAG(EXECUTE,
                 "FROZEN_FAST_PATH: SLOT_ADDR_DRIFT for seg[%d-%d] "
                 "captured=0x%llx current=0x%llx - falling back to normal path for recapture",
                 seg.def.startSlot, seg.def.endSlot,
                 (long long)seg.exec.capturedSlotAddrHash, (long long)currentAddrHash);
        return Status::MAYBE;
      }
      // Monolithic segments do not enter compositeReplay, so advance their
      // stability counter here once the hash matches.
      if (seg.exec.replayHandle != nullptr && seg.exec.replayHandle->isReady()) {
        seg.exec.slotAddrStableCount++;
      }
    }
  }

  tDriftChecked = stamp();

  // Every soft refresh fallback must be decided before the first replay launch.
  // Returning MAYBE from inside the loop can restart ordered execution at segment
  // zero after earlier stateful segments already ran, duplicating their updates.
  for (const auto& seg : segments_) {
    if (seg.def.allFrozenConstants || isTerminalOutcome(seg.exec.outcome) ||
        !seg.def.isCapturable) {
      continue;
    }
    if (seg.exec.needsArgRefresh()) {
      DSP_DIAG(EXECUTE,
               "FROZEN_FAST_PATH: preflight arg refresh required for seg[%d-%d] - "
               "returning MAYBE before any segment launches",
               seg.def.startSlot, seg.def.endSlot);
      return Status::MAYBE;
    }
    const bool monolithicReady =
        seg.exec.replayHandle != nullptr && seg.exec.replayHandle->isReady();
    const bool compositeReady =
        !seg.exec.compositeReplaySchedule.units.empty();
    if (!monolithicReady && !compositeReady) {
      DSP_DIAG(EXECUTE,
               "FROZEN_FAST_PATH: preflight found no replay handle for seg[%d-%d] - "
               "returning MAYBE before any segment launches",
               seg.def.startSlot, seg.def.endSlot);
      return Status::MAYBE;
    }
  }

  // -- Per-segment replay iteration -----------------------------------------
  // Iterate all segments and replay each one. Every segment must have a replay
  // handle (monolithic or composite) - allSegmentsReplayReady() was checked
  // by the caller before entry.
  DSP_DIAG(EXECUTE, "FROZEN_FAST_PATH: replaying %d segments (execCount=%d)",
           (int)segments_.size(), (int)executeCount_);

  for (size_t segIdx = 0; segIdx < segments_.size(); segIdx++) {
    GraphSegment& seg = segments_[segIdx];

    // All-frozen-constant segments: outputs are already populated from warmup.
    // No capture, no replay, no execution needed.
    if (seg.def.allFrozenConstants) {
      seg.exec.executionCount++;
      continue;
    }

    // Match ordinary segment dispatch: switching devices must switch stream and
    // workspace TLS as well, and every exit must restore the caller's state.
    const SegmentRunProbe runProbe(seg, totalGraphReplays_);
    auto* runAccounting = static_cast<PlanExecutionContext*>(activeExecCtx_);
    if (!platformBindSegmentDevice(seg)) {
      runProbe.count(runAccounting, seg, totalGraphReplays_, Status::KERNEL_FAILURE);
      return Status::KERNEL_FAILURE;
    }
    struct RestoreSegmentDevice {
      NativeDynamicShapePlan* plan;
      ~RestoreSegmentDevice() { plan->platformRestoreSegmentDevice(); }
    } restoreSegmentDevice{this};
    // Same cast slots as dispatchSegment: the ones this segment's graphs baked.
    MmulHelper::CastCacheScopeGuard castScope(this, seg.def.startSlot);
    cudaStream_t segmentStream = dspGetExecutionStream() != nullptr
        ? reinterpret_cast<cudaStream_t>(dspGetExecutionStream()) : cudaStr;
    void* stream = &segmentStream;
    // Frozen replay has the same input/output publication boundary as warmup.
    // In particular, state replicas must be refreshed and written back on every
    // invocation, including the whole-plan fast path.
    auto tMigrate0 = stamp();
    auto migrationStatus = platformMigrateSegmentInputs(seg, externalInputs, numExternalInputs);
    if (migrationStatus != Status::OK) {
      platformCleanupMigratedInputs();
      runProbe.count(runAccounting, seg, totalGraphReplays_, migrationStatus);
      return migrationStatus;
    }
    auto tSegment0 = stamp();
    if (timingOn) migrateUs += elapsedUs(tMigrate0, tSegment0);
    auto executeSegment = [&]() -> Status {

    // Segments with terminal outcomes or non-capturable - no replay handles.
    // Execute slot-by-slot (reshape/view/identity ops with no kernels).
    if (isTerminalOutcome(seg.exec.outcome) || !seg.def.isCapturable) {
      // SyncOverride: frozen fast path has needsSync()=false (frozen steady
      // state, no contract override). Without this, executeSlot skips
      // registerSpecialUse - output actuality flags stay stale from the
      // previous step, causing the NEXT step to read stale device data.
      // This mirrors the TERMINAL_SLOT_BY_SLOT guard in
      // executeSegmentWithGpuGraph (NativeDynamicShapePlan_gpubackend.cu).
      SyncOverride frozenSbsSync(*this, "frozenFastPath_terminal_sbs");
      // Same input table dispatchSegment hands this segment: raw arrays for a
      // terminal outcome, the staged arrays otherwise. A view slot here must
      // wrap the buffer the ordered path wrapped, or every replay sees its
      // DataBuffer change and invalidates the captured segments after it.
      NDArray** sbsExternals = externalInputs;
      if (!isTerminalOutcome(seg.exec.outcome)) {
        DspStagingSyncResult sbsSync = performPreReplaySync(
            externalInputs, numExternalInputs, stream, "frozen_fast_path_sbs");
        if (!sbsSync.ok() || (numExternalInputs > 0 && sbsSync.effectiveExternals == nullptr)) {
          return cudaPlanFailure(
              "CUDA frozen fast-path slot-by-slot input staging failed: seg[%d-%d] "
              "syncStatus=%d, cudaError=%d (%s)",
              seg.def.startSlot, seg.def.endSlot,
              static_cast<int>(sbsSync.status), sbsSync.cudaError,
              cudaGetErrorString(static_cast<cudaError_t>(sbsSync.cudaError)));
        }
        sbsExternals = sbsSync.effectiveExternals;
      }
      auto sbsStatus = executeSegmentSlotBySlot(seg, sbsExternals, numExternalInputs, stream);
      if (sbsStatus != Status::OK) {
        DSP_DIAG(EXECUTE, "FROZEN_FAST_PATH: slot-by-slot FAILED seg[%d-%d] status=%s (%d) "
                 "(outcome=%d isCapturable=%d)",
                 seg.def.startSlot, seg.def.endSlot,
                 dsp::dspStatusName(sbsStatus), static_cast<int>(sbsStatus),
                 (int)seg.exec.outcome, (int)seg.def.isCapturable);
        return sbsStatus;
      }
      if (!pendingReboundWritebacks_.empty() && sbsExternals == effectiveExternals_) {
        const std::string writebackError = flushReboundWritebacks(
            stream != nullptr ? *static_cast<cudaStream_t*>(stream) : nullptr,
            seg.def.startSlot, seg.def.endSlot);
        if (!writebackError.empty()) {
          return cudaPlanFailure("CUDA frozen fast-path slot-by-slot write-back failed: seg[%d-%d]: %s",
                                 seg.def.startSlot, seg.def.endSlot, writebackError.c_str());
        }
      }
      seg.exec.executionCount++;
      return Status::OK;
    }

    bool hasMonolithicReplay = (seg.exec.replayHandle != nullptr && seg.exec.replayHandle->isReady());
    bool hasCompositeSchedule = !seg.exec.compositeReplaySchedule.units.empty();

    if (hasMonolithicReplay) {
      // -- Monolithic graph replay (consolidated) -------------------------
      // All pre-zero, arg refresh, replay, counters, fixup, and verify steps
      // are handled by the unified replayMonolithicGraph() method.

      // -- View-of-ext-input staleness guard -----------------------------
      // If any view slot's DataBuffer changed since capture (VIEW-BUF-CHANGE
      // in _slotexec.cpp bumped argTableGeneration), the monolithic CUDA graph
      // has stale baked device addresses for that view's output slot.
      // Replaying the graph with a stale address reads freed GPU memory -> err700.
      //
      // When needsArgRefresh() is true here (bumped by VIEW-BUF-CHANGE), fall
      // back to the normal execute() path which calls refreshStaleViewWrappers
      // + SLOT_ADDR_DRIFT detection + recapture.  The arg generation is NOT
      // cleared here - the normal path's segment dispatch will call
      // markArgsCurrent() after the recapture is committed.
      if (seg.exec.needsArgRefresh()) {
        recordPlanFailureIfMissing(
            Status::KERNEL_FAILURE,
            "DSP frozen replay arg-refresh state changed after replay iteration began");
        return Status::KERNEL_FAILURE;
      }

      DSP_DIAG(STREAM_SYNC,
               "FROZEN_FAST_PATH pre-replay: seg[%d-%d] execCount=%d "
               "cublasWsPtr=%p cublasWsSize=%zu deterministicCublas=%d cublasLtDisabled=%d",
               seg.def.startSlot, seg.def.endSlot, (int)executeCount_,
               cublasWorkspaceBuffer_, cublasWorkspaceSize_,
               (int)ModeContract::forMode(graphExecutionMode_).requiresDeterministicCublas,
               (int)tl_cublasLtDisabled);

      // A rehomed or sharded segment replays against the staging buffers of its
      // own device, whose addresses the graph baked at capture. The plan-level
      // sync above staged only the device it ran on, so a segment bound to a
      // different device refreshes that device's staging here. Replay still
      // receives the caller's table (MTP contract below).
      if (numExternalInputs > 0 && !externalInputIsVariable_.empty()) {
        int segmentDevice = -1;
        const cudaError_t deviceErr = cudaGetDevice(&segmentDevice);
        if (deviceErr != cudaSuccess) {
          DebugHelper::clearExpectedCudaError(deviceErr, "platformTryFrozenFastPath: cudaGetDevice (segment) failed");
          return cudaPlanFailure(
              "CUDA frozen fast-path segment device query failed: seg[%d-%d] "
              "cudaError=%d (%s)",
              seg.def.startSlot, seg.def.endSlot, static_cast<int>(deviceErr),
              cudaGetErrorString(deviceErr));
        }
        if (segmentDevice != activeStagingDevice_) {
          DSP_DIAG(MULTI_DEVICE,
                   "FROZEN_FAST_PATH: seg[%d-%d] staging device %d->%d before replay",
                   seg.def.startSlot, seg.def.endSlot, activeStagingDevice_,
                   segmentDevice);
          auto* execCtx = static_cast<PlanExecutionContext*>(activeExecCtx_);
          if (execCtx != nullptr) {
            execCtx->execTarget = ExecTarget::GRAPH_REPLAY;
          }
          DspStagingSyncResult segmentSync = performPreReplaySync(
              externalInputs, numExternalInputs, stream, "frozen_fast_path_segment");
          if (!segmentSync.ok() || (numExternalInputs > 0 && segmentSync.effectiveExternals == nullptr)) {
            DSP_DIAG(EXECUTE,
                     "FROZEN_FAST_PATH: seg[%d-%d] device=%d input staging failed "
                     "status=%d cudaError=%d - aborting",
                     seg.def.startSlot, seg.def.endSlot, segmentDevice,
                     static_cast<int>(segmentSync.status), segmentSync.cudaError);
            return cudaPlanFailure(
                "CUDA frozen fast-path segment input staging failed: seg[%d-%d] "
                "device=%d syncStatus=%d, cudaError=%d (%s)",
                seg.def.startSlot, seg.def.endSlot, segmentDevice,
                static_cast<int>(segmentSync.status), segmentSync.cudaError,
                cudaGetErrorString(static_cast<cudaError_t>(segmentSync.cudaError)));
          }
        }
      }

      // 2026-09-16 MTP acceptance regression: 136dfc0b44 added a SECOND
      // per-segment performPreReplaySync here and replayed with
      // segmentSync.effectiveExternals instead of the caller's externals.
      // For VARIABLE-classified inputs (the MTP carry arrays), the re-sync
      // between chained predictor calls can hand the graph different effective
      // arrays than the plan-level sync at the entry intended. The Sept-05
      // code (8cb739c8a6, 77% acceptance) used externalInputs directly.
      // Restored that behavior. performPreReplaySync still runs at plan entry,
      // and again above only when this segment's device differs from the last
      // staged device.
      auto replayStatus = replayMonolithicGraph(seg, externalInputs, numExternalInputs,
                                                stream, "frozen_fast_path");
      if (replayStatus == Status::MAYBE) {
        if (!tl_steadyStateDetCublasStack.empty() && tl_steadyStateDetCublasStack.back() == 2) {
          platformSetDeterministicCublas(true);
          tl_steadyStateDetCublasStack.back() = 1;
        }
        DSP_DIAG(EXECUTE,
                 "FROZEN_FAST_PATH: monolithic replay requested pre-launch rebuild "
                 "for seg[%d-%d]",
                 seg.def.startSlot, seg.def.endSlot);
        auto rebuildStatus = rebuildSegmentAfterPreLaunchReplayDrift(
            seg, externalInputs, numExternalInputs, stream,
            "monolithic_slot_addr_drift");
        return rebuildStatus;
      }
      if (replayStatus != Status::OK) return replayStatus;

    } else if (!seg.exec.compositeReplaySchedule.units.empty() && !seg.exec.hasGapsInGraph()) {
      // -- Composite replay (schedule has units - merged or island handles) --
      // Guard: hasGapsInGraph()=true when monolithic (native-only) capture baked the
      // gap ops into the CUDA graph. In that case replayHandle IS set; arriving here
      // means replayHandle is somehow null - fall through to the BUG branch rather
      // than trying composite replay with null handles (-> cudaLaunchKernel SIGSEGV).
      //
      // -- needsArgRefresh() guard (mirrors monolithic branch above) ---------
      // compositeReplay's internal SLOT_ADDR_DRIFT checks are only exercised
      // DURING replay (inside compositeReplay).  When needsArgRefresh()=true
      // (bumped each post-capture replay by bumpArgGeneration, or by a
      // VIEW-BUF-CHANGE event), the merged CUDA-graph nodes may have stale
      // baked cuBLAS device addresses that compositeReplay's drift checks will
      // NOT catch on this path because refreshArgTablesForReplay updates only
      // the Triton arg table.  Replaying with stale addresses reads freed GPU
      // memory -> err700 (observed in testBufferAliasVaryingInput).
      //
      // Return MAYBE to fall back to the normal execute() path which calls
      // refreshStaleViewWrappers + SLOT_ADDR_DRIFT detection + recapture.
      // The arg generation is NOT cleared here - the normal path's segment
      // dispatch will call markArgsCurrent() after recapture is committed.
      if (seg.exec.needsArgRefresh()) {
        recordPlanFailureIfMissing(
            Status::KERNEL_FAILURE,
            "DSP frozen composite arg-refresh state changed after replay iteration began");
        return Status::KERNEL_FAILURE;
      }

      struct ScopedVerifiedSlotHash {
        ScopedVerifiedSlotHash(const NativeDynamicShapePlan* plan, int startSlot, int endSlot, LongType hash) {
          tl_verifiedSlotHashPlan = plan;
          tl_verifiedSlotHashStartSlot = startSlot;
          tl_verifiedSlotHashEndSlot = endSlot;
          tl_verifiedSlotHashValue = hash;
        }
        ~ScopedVerifiedSlotHash() {
          tl_verifiedSlotHashPlan = nullptr;
          tl_verifiedSlotHashValue = 0;
        }
      } verifiedSlotHashGuard(
          segIdx == 0 && seg.exec.capturedSlotAddrHash != 0 ? this : nullptr,
          seg.def.startSlot, seg.def.endSlot, seg.exec.capturedSlotAddrHash);
      auto replayStatus = compositeReplay(seg, seg.exec.compositeReplaySchedule,
                                          externalInputs, numExternalInputs, stream);
      if (replayStatus == Status::MAYBE) {
        if (!tl_steadyStateDetCublasStack.empty() && tl_steadyStateDetCublasStack.back() == 2) {
          platformSetDeterministicCublas(true);
          tl_steadyStateDetCublasStack.back() = 1;
        }
        DSP_DIAG(EXECUTE,
                 "FROZEN_FAST_PATH: composite replay requested pre-launch rebuild "
                 "for seg[%d-%d]",
                 seg.def.startSlot, seg.def.endSlot);
        auto rebuildStatus = rebuildSegmentAfterPreLaunchReplayDrift(
            seg, externalInputs, numExternalInputs, stream,
            "merged_graph_addr_drift");
        // The bounded warmup produced this segment's outputs. Do not count it as
        // a graph replay; every later segment still executes exactly once.
        return rebuildStatus;
      }
      if (replayStatus != Status::OK) {
        DSP_DIAG(EXECUTE,
                 "FROZEN_FAST_PATH: composite replay FAILED seg[%d-%d] status=%s (%d)",
                 seg.def.startSlot, seg.def.endSlot,
                 dsp::dspStatusName(replayStatus), static_cast<int>(replayStatus));
        return replayStatus;
      }
      totalGraphReplays_++;
      seg.exec.executionCount++;
    } else {
      // -- No replay handles - this is a BUG, not a fallback --
      // If we reached the frozen fast path, allSegmentsReplayReady() was
      // supposed to be true. A capturable segment with no replay handles
      // means capture silently failed or was never attempted. Return MAYBE
      // so the caller falls back to full execute() which handles re-warmup
      // and re-capture. NEVER silently fall back to slot-by-slot here -
      // that hides bugs and makes it impossible to tell which path ran.
      DSP_DIAG(EXECUTE, "FROZEN_FAST_PATH: BUG - replay handles disappeared mid-iteration for seg[%d-%d] "
               "(capturable=%d outcome=%d compileFailed=%d execCount=%d compiledBy=%s) "
               "- failing closed",
               seg.def.startSlot, seg.def.endSlot,
               (int)seg.def.isCapturable, (int)seg.exec.outcome,
               (int)seg.exec.compilationFailed, seg.exec.executionCount,
               seg.exec.compiledByBackend.c_str());
      recordPlanFailureIfMissing(
          Status::KERNEL_FAILURE,
          "DSP frozen replay handles disappeared after replay iteration began");
      return Status::KERNEL_FAILURE;
    }
    return Status::OK;
    };
    Status segmentStatus;
    try {
      segmentStatus = executeSegment();
    } catch (...) {
      platformCleanupMigratedInputs();
      throw;
    }
    if (timingOn) replayUs += elapsedUs(tSegment0, Clock::now());
    platformCleanupMigratedInputs();
    runProbe.count(runAccounting, seg, totalGraphReplays_, segmentStatus);
    if (segmentStatus != Status::OK) return segmentStatus;
  }

  // Sync-free trace-slot fingerprint: capture the replay value on the DSP stream
  // before output materialization or the next execution can mutate the slot.
  if (!segments_.empty()) {
    platformTraceSlotValues(segments_.back(), stream, executeCount_);
  }

  // All segments replayed successfully. Deliver detached views without changing
  // any internal producer address captured by those segments. An output the
  // caller does not read stays resident in its slot: delivering a view blocks
  // the host on the replay, so undelivered outputs are returned as nullptr.
  auto tPublish0 = stamp();
  for (int i = 0; i < numRequestedOutputs_; i++) {
    int slotIdx = requestedOutputSlotIndices_[i];
    if (slotIdx >= 0 && slotIdx < totalOutputSlots_ &&
        hasControlFlow_ && slotIsDead_ != nullptr &&
        slotIdx < slotIsDeadSize_ && slotIsDead_[slotIdx]) {
      requestedOutputs[i] = nullptr;
      continue;
    }
    if (slotIdx < 0 || slotIdx >= totalOutputSlots_ ||
        outputSlots_[slotIdx] == nullptr) {
      DSP_DIAG(EXECUTE,
               "FROZEN_FAST_PATH: required output unpublished index=%d slot=%d",
               i, slotIdx);
      return Status::BAD_OUTPUT;
    }
    if (deliverOutputs != nullptr && !(*deliverOutputs)[i]) {
      requestedOutputs[i] = nullptr;
      continue;
    }
    // Match normal/steady-fallback publication: Java reads on device 0.
    // Returning a secondary-device producer directly lets specialBuffer() at
    // the JNI boundary migrate storage whose address is baked into live graphs.
    requestedOutputs[i] = platformGetOutputForDevice0(outputSlots_[slotIdx], slotIdx, i);
    if (requestedOutputs[i] == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
          "DSP frozen output migration returned null");
      return Status::BAD_OUTPUT;
    }
  }
  incrementExecuteCount("native_replay");

  if (timingOn) {
    auto tDone = Clock::now();
    DSP_DIAG(TIMING,
             "DSP timing: frozen_fast_path total=%lldus segs=%d preReplaySync=%lldus "
             "viewRefresh=%lldus addrDriftCheck=%lldus migrate=%lldus replay=%lldus "
             "publish=%lldus",
             elapsedUs(t0, tDone), (int)segments_.size(), elapsedUs(t0, tSynced),
             elapsedUs(tSynced, tViewsRefreshed), elapsedUs(tViewsRefreshed, tDriftChecked),
             migrateUs, replayUs, elapsedUs(tPublish0, tDone));
  }

  // -- Frozen fast path output diagnostics ---------------------------------
  // Mirror the normal execute() path's POST_EXEC and LOGITS_ARGMAX diagnostics.
  // Without this, the frozen fast path is a diagnostic black hole - no output
  // value logging, no argmax, no way to trace divergence without re-running
  // through the normal path.
  if (DSP_DIAG_ENABLED(VERIFY)) {
    // POST_EXEC slot/segment summary
    int nullSlots = 0, liveSlots = 0;
    int replaySegs = 0, slotBySlotSegsCount = 0;
    int frozenSegs = 0, directSegs = 0, pendingSegs = 0;
    for (int i = 0; i < totalOutputSlots_; i++) {
      if (outputSlots_[i] == nullptr) { nullSlots++; } else { liveSlots++; }
    }
    for (int i = 0; i < static_cast<int>(segments_.size()); i++) {
      switch (getSegmentReplayMode(i)) {
        case REPLAY_MODE_MONOLITHIC:
        case REPLAY_MODE_COMPOSITE: replaySegs++; break;
        case REPLAY_MODE_SLOT_BY_SLOT: slotBySlotSegsCount++; break;
        case REPLAY_MODE_FROZEN_CONSTANT: frozenSegs++; break;
        case REPLAY_MODE_DIRECT_COMPILED: directSegs++; break;
        default: pendingSegs++; break;
      }
    }
    DSP_DIAG(VERIFY, "POST_EXEC_FROZEN exec=%d: slots(live=%d null=%d/%d) "
             "segs(replay=%d sbs=%d frozenConst=%d direct=%d pending=%d/%d) graphReplays=%d",
             executeCount_, liveSlots, nullSlots, totalOutputSlots_,
             replaySegs, slotBySlotSegsCount, frozenSegs, directSegs, pendingSegs,
             (int)segments_.size(),
             (int)totalGraphReplays_);

    // Per-requested-output metadata. Host value dumps are intentionally omitted
    // here: frozen replay stays fully async and must not drain the DSP stream.
    for (int i = 0; i < numRequestedOutputs_; i++) {
      int slotIdx = requestedOutputSlotIndices_[i];
      NDArray* arr = (slotIdx >= 0 && slotIdx < totalOutputSlots_)
                     ? outputSlots_[slotIdx] : nullptr;
      void* sbuf = dspObservedBuffer(arr);
      if (arr != nullptr && sbuf != nullptr && arr->lengthOf() > 0) {
        DSP_DIAG_SLOT(VERIFY, slotIdx,
            "FROZEN_FAST_PATH reqOut[%d] exec=%d len=%lld dtype=%d sbuf=%p "
            "(async path: value dump skipped)",
            i, executeCount_, (long long)arr->lengthOf(),
            static_cast<int>(arr->dataType()), sbuf);
      } else if (arr == nullptr) {
        DSP_DIAG_SLOT(VERIFY, slotIdx, "FROZEN_FAST_PATH reqOut[%d] exec=%d nullptr",
                      i, executeCount_);
      }
    }

    // LOGITS_ARGMAX - reuse the standard diagnostic function
    platformDumpLogitsArgmax(executeCount_, stream);
  }

  // Diagnostic: metadata only. Do not block the stream to dump values here.
  if (Environment::getInstance().isDebug() && executeCount_ >= 10 && executeCount_ <= 22) {
    if (!segments_.empty()) {
      auto& lastSeg = segments_.back();
      // Use the last step's actual output slot index (not the step index)
      int lastStepIdx = lastSeg.def.endSlot;
      int lastOutSlot = -1;
      if (lastStepIdx >= 0 && lastStepIdx < numSlots_ && slots_[lastStepIdx].wiring.numOutputs > 0) {
        lastOutSlot = slots_[lastStepIdx].wiring.outputSlotIndices[0];
      }
      if (lastOutSlot >= 0 && lastOutSlot < totalOutputSlots_ && outputSlots_[lastOutSlot] != nullptr) {
        NDArray* logitsArr = outputSlots_[lastOutSlot];
        void* sbuf = dspObservedBuffer(logitsArr);
        if (logitsArr->lengthOf() > 0 && sbuf != nullptr) {
          DSP_DIAG(VERIFY, "REPLAY DEBUG: exec=%d slot=%d len=%lld dtype=%d sbuf=%p "
                           "(async path: argmax dump skipped)",
                   executeCount_, lastOutSlot, (long long)logitsArr->lengthOf(),
                   static_cast<int>(logitsArr->dataType()), sbuf);
        }
      }
    }
  }

  detCublasFallbackGuard.succeeded = true;
  return Status::OK;
}

// ===============================================================================
// Platform dispatch: Pre-execute setup
// ===============================================================================

void NativeDynamicShapePlan::platformPreExecuteSetup(
    NDArray** externalInputs, int numExternalInputs, void* stream) {

  // A pending CUDA error here means an earlier, already-returned call on this
  // thread left the context poisoned (no specific checked call precedes this
  // one - there is nothing to clear as "expected"). Running this execution's
  // CUDA calls on top of that would silently corrupt their results instead of
  // reporting the real fault, so fail closed instead of discarding it.
  const cudaError_t preExecuteErr = cudaGetLastError();
  if (preExecuteErr != cudaSuccess) {
    DSP_THROW_CUDA(EXECUTE, preExecuteErr, "platformPreExecuteSetup: pending CUDA error at entry");
  }

  // Attention scratch is plan-scoped by the owned CUDA stream and must survive
  // warmup through capture. Clearing it before every pre-replay execution reallocates
  // buffers between lifecycle phases; captured kernels then retain addresses and shape
  // metadata from a different allocation, producing unstable masked-attention output.
  // Shape changes are handled by AttentionWorkspace::getBuffer(), and the complete
  // scope is released after the plan stream is drained in platformFreePlanResources().

  // Free captured graphs for segments whose shapes have changed
  if (planLifecycle_.isSlotBySlot() || executeCount_ == 0) {
    for (auto& segment : segments_) {
      if (segment.exec.replayHandle) {
        LongType segShapeKey = computeSegmentShapeKey(segment, externalInputs, numExternalInputs);
        if (segment.exec.cachedShapeKey != segShapeKey) {
          platformCleanupSegmentForRebuild(segment);
        }
      }
    }
  }
}

// ===============================================================================
// Platform dispatch: Segment cache retention check
// ===============================================================================

bool NativeDynamicShapePlan::platformShouldKeepSegmentCache(const GraphSegment& seg) const {
  // Keep caches for segments with an instantiated graph that can replay.
  // compilationFailed now throws immediately (no silent fallback), so a segment
  // with compilationFailed=true will never reach cache retention checks.
  if (seg.exec.replayHandle != nullptr) return true;
  return false;
}

// ===============================================================================
// Platform dispatch: Bounded precompilation
// ===============================================================================

namespace {
bool syncSegmentLiveHostControlsOnCuda(const GraphSegment& seg, NativeSlot* slots, int numSlots,
                                       NDArray** outputSlots, int totalOutputSlots, void* stream,
                                       NativeDynamicShapePlan* plan) {
  if (outputSlots == nullptr || totalOutputSlots <= 0 || slots == nullptr ||
      seg.def.startSlot < 0 || seg.def.endSlot >= numSlots) {
    return true;
  }
  // Cache per-(plan, slots, startSlot, endSlot) whether ANY slot in the segment
  // can possibly require a live host-control sync (outputShapeDependsOnInputValues
  // or OP_TRAIT_HOST_READBACK). Avoids allocating a vector and scanning hundreds of
  // slots (e.g. 324-slot Vision ViT) on every replay when no slot qualifies.
  struct LiveHostControlKey {
    const NativeDynamicShapePlan* plan;
    const NativeSlot* slotsPtr;
    int startSlot;
    int endSlot;
    bool operator==(const LiveHostControlKey& o) const {
      return plan == o.plan && slotsPtr == o.slotsPtr &&
             startSlot == o.startSlot && endSlot == o.endSlot;
    }
  };
  struct LiveHostControlHash {
    size_t operator()(const LiveHostControlKey& k) const {
      size_t h = reinterpret_cast<uintptr_t>(k.plan);
      h ^= reinterpret_cast<uintptr_t>(k.slotsPtr) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
      h ^= (static_cast<size_t>(k.startSlot) * 2654435761ULL) + (h << 6) + (h >> 2);
      h ^= (static_cast<size_t>(k.endSlot) * 2246822519ULL) + (h << 6) + (h >> 2);
      return h;
    }
  };
  static thread_local std::unordered_map<LiveHostControlKey, uint8_t, LiveHostControlHash>
      tl_segHasLiveHostControl;
  const LiveHostControlKey lhcKey{plan, slots, seg.def.startSlot, seg.def.endSlot};
  auto lhcIt = tl_segHasLiveHostControl.find(lhcKey);
  if (lhcIt != tl_segHasLiveHostControl.end()) {
    if (lhcIt->second == 0) return true;
  } else {
    uint8_t anyCandidate = 0;
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
      const NativeSlot& slot = slots[s];
      if (slot.flags.outputShapeDependsOnInputValues ||
          slot.hasOpTrait(sd::ops::OP_TRAIT_HOST_READBACK)) {
        anyCandidate = 1;
        break;
      }
    }
    if (tl_segHasLiveHostControl.size() >= 2048) tl_segHasLiveHostControl.clear();
    tl_segHasLiveHostControl.emplace(lhcKey, anyCandidate);
    if (anyCandidate == 0) return true;
  }
  std::vector<NDArray*> pendingControls;
  for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
    const NativeSlot& slot = slots[s];
    const bool isValueDep = slot.flags.outputShapeDependsOnInputValues;
    const bool isHostReadback = slot.hasOpTrait(sd::ops::OP_TRAIT_HOST_READBACK);
    if (!isValueDep && !isHostReadback) continue;
    for (int i = 0; i < slot.wiring.numInputs; ++i) {
      const int srcIdx = slot.wiring.inputSourceIndices[i];
      if (srcIdx < 0 || srcIdx >= totalOutputSlots) continue;
      bool internalToSeg = false;
      for (int ps = seg.def.startSlot; ps <= seg.def.endSlot && !internalToSeg; ++ps) {
        for (int o = 0; o < slots[ps].wiring.numOutputs; ++o) {
          if (slots[ps].wiring.outputSlotIndices[o] == srcIdx) {
            internalToSeg = true;
            break;
          }
        }
      }
      if (internalToSeg) continue;
      NDArray* produced = outputSlots[srcIdx];
      if (produced == nullptr) continue;
      const bool needsSync =
          (isValueDep && dsp::isShapeValueControlInput(slot, i, produced)) ||
          (isHostReadback && produced->lengthOf() <= (LongType{1} << 16) &&
           kernelspec::constantSourceAdmissionReason(slots, s, i).empty());
      if (!needsSync) continue;
      auto* buf = produced->dataBuffer();
      if (buf != nullptr && !buf->isClosed() && buf->isSpecialActual() && !buf->isPrimaryActual()) {
        pendingControls.push_back(produced);
      }
    }
  }
  if (!pendingControls.empty()) {
    void* controlSyncStream = dspGetExecutionStream();
    if (controlSyncStream == nullptr) controlSyncStream = dspStreamPtrToValue(stream);
    if (dspStreamIsCapturing(controlSyncStream)) return true;
    if (controlSyncStream != nullptr) {
      if (plan != nullptr) plan->noteHostWait();
      if (!dspSynchronizeStream(controlSyncStream)) return false;
    }
    NDArray::preparePrimaryUse({}, pendingControls);
  }
  return true;
}
}  // namespace

}  // namespace graph
namespace kernelspec {
void beginBuildSegmentsConstSourceMemo(const graph::NativeSlot* slots, int numSlots);
void endBuildSegmentsConstSourceMemo();
}  // namespace kernelspec
namespace graph {
void beginBuildSegmentsAdmissionMemo(const NativeSlot* slots);
void endBuildSegmentsAdmissionMemo();

void NativeDynamicShapePlan::platformPrecompileSegments(
    NDArray** externalInputs, int numExternalInputs) {
  DSP_REQUIRE_PLAN_PHASE_AT_MOST(PlanPhase::SHAPES_FROZEN, "platformPrecompileSegments");
  using Clock = std::chrono::high_resolution_clock;

  // Guard: require at least one warmup execution (executeCount_ >= 1) so that
  // slot shape caches are populated before Triton IR build tries to read them.
  // Without this, cross-segment inputs have empty shapes -> all IR builds fail.
  if (planLifecycle_.compilationDone || executeCount_ < 1 ||
      ModeContract::forMode(graphExecutionMode_).isSlotBySlot ||
      Environment::getInstance().tritonSkipKernels()) {
    DSP_DIAG(COMPILE, "platformPrecompileSegments: skipped (compilationDone=%d execCount=%d mode=%d)",
             planLifecycle_.compilationDone ? 1 : 0, executeCount_, static_cast<int>(graphExecutionMode_));
    return;
  }

  const auto& backendCandidates = getGraphBackendCandidates();
  if (backendCandidates.empty()) {
    DSP_DIAG(COMPILE, "platformPrecompileSegments: no graph backend available");
    return;
  }

  struct PrecompileAdmissionMemoGuard {
    PrecompileAdmissionMemoGuard(const NativeSlot* s, int n) {
      beginBuildSegmentsAdmissionMemo(s);
      kernelspec::beginBuildSegmentsConstSourceMemo(s, n);
    }
    ~PrecompileAdmissionMemoGuard() {
      kernelspec::endBuildSegmentsConstSourceMemo();
      endBuildSegmentsAdmissionMemo();
    }
  } precompileMemoGuard(slots_, numSlots_);

  struct PrecompileTask {
    int segIdx;
    LongType shapeKey;
    int targetDevice;
  };
  auto hasDeadOrUnpopulatedInternalInput = [&](const GraphSegment& candidate) -> bool {
    if (!hasControlFlow_) return false;
    for (int s = candidate.def.startSlot; s <= candidate.def.endSlot; ++s) {
      const NativeSlot& slot = slots_[s];
      if (slot.wiring.inputSourceIndices == nullptr) continue;
      for (int i = 0; i < slot.wiring.numInputs; ++i) {
        const int src = slot.wiring.inputSourceIndices[i];
        if (src < 0) continue;
        if ((slotIsDead_ != nullptr && src < slotIsDeadSize_ && slotIsDead_[src]) ||
            outputSlots_ == nullptr || src >= totalOutputSlots_ || outputSlots_[src] == nullptr) {
          return true;
        }
      }
    }
    return false;
  };
  std::vector<PrecompileTask> tasks;
  for (int si = 0; si < static_cast<int>(segments_.size()); si++) {
    auto& seg = segments_[si];
    if (seg.exec.compilationFailed) continue;
    bool tryCapture = seg.def.isCapturable || (!planLifecycle_.isSlotBySlot() && executeCount_ > 0);
    if (!tryCapture) continue;
    if (hasDeadOrUnpopulatedInternalInput(seg)) {
      DSP_DIAG(COMPILE,
               "platformPrecompileSegments: seg[%d-%d] has dead/unpopulated control-flow inputs; deferring until live dispatch",
               seg.def.startSlot, seg.def.endSlot);
      continue;
    }
    syncSegmentLiveHostControlsOnCuda(seg, slots_, numSlots_, outputSlots_, totalOutputSlots_, nullptr, this);
    const GraphBackend* admitted = GraphBackendResolver::resolveFirstAdmitted(
        makeSegmentGraphBackendRequest(seg), segmentGraphBackendCandidates(seg), slots_,
        seg.def.startSlot, seg.def.endSlot, seg.resolvedGraphBackend);
    if (admitted == nullptr) {
      // A segment no candidate admits is not precompiled; record each candidate's own reason so a
      // later functional-replay handoff or slot-by-slot dispatch is traceable to its admission.
      DSP_DIAG(BACKEND, "platformPrecompileSegments: seg[%d-%d] admitted by no backend: %s",
               seg.def.startSlot, seg.def.endSlot,
               GraphBackendResolver::segmentRejection(
                   makeSegmentGraphBackendRequest(seg), segmentGraphBackendCandidates(seg), slots_,
                   seg.def.startSlot, seg.def.endSlot).c_str());
      continue;
    }
    LongType segShapeKey = computeSegmentShapeKey(seg, externalInputs, numExternalInputs);
    int currentDev = 0;
    cudaGetDevice(&currentDev);
    int segTargetDevice = currentDev;
    if (seg.def.startSlot >= 0 && seg.def.startSlot < numSlots_) {
      segTargetDevice = slots_[seg.def.startSlot].targetDeviceId;
      if (segTargetDevice < 0) segTargetDevice = currentDev;
    }
    tasks.push_back({si, segShapeKey, segTargetDevice});
  }

  if (tasks.empty()) return;

  // compileSegment() already owns the configured inner compilation worker pool.
  // Do not invoke it concurrently for multiple segments: GPU graph backends are
  // process-wide singletons and publish per-call state such as the most recent
  // compilation audit.  Concurrent outer calls raced those shared containers
  // and multiplied the configured inner worker budget (for example, 3 segments
  // x 8 Triton workers).  Serialize the outer calls across plans while retaining
  // eager compilation for every segment, including single-segment decode plans.
  DSP_DIAG(COMPILE, "NativeDSP::execute: serialized outer precompilation of %d segments "
           "with one active compileSegment call (executeCount=%d)",
           static_cast<int>(tasks.size()), executeCount_);
  auto precompileStart = Clock::now();

  // Force-initialize the op table before compilation starts.
  sd::kernelspec::registerBuiltinKernelSpecs();

  static std::mutex precompileCoordinatorMtx;
  std::unique_lock<std::mutex> coordinatorLock(precompileCoordinatorMtx);

  int precompileOk = 0;
  int precompileFail = 0;
  int previousDevice = -1;
  cudaGetDevice(&previousDevice);

  for (const auto& task : tasks) {
    cudaError_t setDevErr = cudaSetDevice(task.targetDevice);
    if (setDevErr != cudaSuccess) {
      DSP_DIAG(COMPILE, "NativeDSP::precompile: cudaSetDevice(%d) failed for segment %d: %s",
               task.targetDevice, task.segIdx, cudaGetErrorString(setDevErr));
      DebugHelper::clearExpectedCudaError(setDevErr, "platformPrecompileSegments: cudaSetDevice failed");
      precompileFail++;
      continue;
    }

    auto& seg = segments_[task.segIdx];
    const GraphBackendRequest backendRequest = makeSegmentGraphBackendRequest(seg);
    const auto lowering = GraphBackendResolver::lowerSegment(
        backendRequest, segmentGraphBackendCandidates(seg), seg.resolvedGraphBackend, seg,
        slots_, seg.def.startSlot, seg.def.endSlot, externalInputs,
        numExternalInputs, outputSlots_, totalOutputSlots_, task.shapeKey,
        numSlots_, requestedOutputSlotIndices_, numRequestedOutputs_);
    if (lowering.succeeded()) {
      const auto& audit = lowering.attempts.back().audit;
      const SegmentCompilationCoverage coverage = segmentCompilationCoverage(
          audit, *lowering.backend, backendRequest, slots_, seg.def.startSlot, seg.def.endSlot);
      if (coverage.failure.empty()) {
        seg.setResolvedGraphBackend(lowering.backend, backendRequest);
        seg.compilationAudit = audit;
        seg.def.shapeKeyState.markCompiled(task.shapeKey);
        precompileOk++;
      } else {
        DSP_DIAG(COMPILE,
                 "NativeDSP::precompile: incomplete coverage for seg[%d-%d] backend=%s: %s",
                 seg.def.startSlot, seg.def.endSlot, lowering.backend->name(),
                 coverage.failure.c_str());
        precompileFail++;
      }
    } else {
      if (lowering.prerequisiteBlocked()) {
        DSP_DIAG(COMPILE,
                 "NativeDSP::precompile: prerequisite blocked segment %d "
                 "backend=%s reason=%s",
                 task.segIdx, lowering.prerequisiteBlockedBackend->name(),
                 lowering.prerequisiteFailureReason.c_str());
      }
      precompileFail++;
    }
  }

  if (previousDevice >= 0) {
    cudaError_t restoreErr = cudaSetDevice(previousDevice);
    if (restoreErr != cudaSuccess) {
      DSP_DIAG(COMPILE, "NativeDSP::precompile: failed to restore CUDA device %d: %s",
               previousDevice, cudaGetErrorString(restoreErr));
      DebugHelper::clearExpectedCudaError(restoreErr, "platformPrecompileSegments: cudaSetDevice restore failed");
    }
  }

  auto precompileMs = std::chrono::duration_cast<std::chrono::milliseconds>(
      Clock::now() - precompileStart).count();
  DSP_DIAG(COMPILE, "NativeDSP::execute: serialized outer precompilation done in %lld ms "
           "(ok=%d, failed=%d)",
           static_cast<long long>(precompileMs), precompileOk, precompileFail);

#if HAVE_TRITON
  // Triton-specific maintenance is selected from the same per-segment backend
  // resolution used by admission, compilation, and execution. There is no
  // process-global "GPU backend" selector.
  TritonGraphBackend* tritonBackend = nullptr;
  for (const auto& task : tasks) {
    tritonBackend =
        dynamic_cast<TritonGraphBackend*>(segments_[task.segIdx].resolvedGraphBackend);
    if (tritonBackend != nullptr) break;
  }

  // Batched module preload: walk the cache once and make sure every
  // CompiledKernel has a live CUmodule loaded into GPU memory.  This avoids
  // paying lazy-load latency on the first replay of each segment and gives us
  // a single checkpoint where the projected per-device residency is compared
  // against env.triton().moduleResidencyBudgetBytes().  Preload happens on
  // every device that any task targeted so cross-device caches are warmed up
  // before execution begins.
  {
    if (tritonBackend != nullptr) {
      std::unordered_set<int> devicesToPreload;
      for (const auto& task : tasks) {
        devicesToPreload.insert(task.targetDevice);
      }
      int prevDev = 0;
      cudaGetDevice(&prevDev);
      for (int d : devicesToPreload) {
        if (d < 0) continue;
        cudaError_t setDevErr = cudaSetDevice(d);
        if (setDevErr != cudaSuccess) {
          cudaSetDevice(prevDev);
          DSP_THROW_CUDA(COMPILE, setDevErr,
                         "NativeDSP::precompile: cudaSetDevice(%d) failed before preloadAllModules",
                         d);
        }
        // Trim the memory pool before loading Triton modules to reclaim cached
        // buffers. Module loading allocates GPU memory for cubin modules, and on
        // memory-constrained GPUs this can fail if the pool holds reclaimable memory.
        memory::CudaMemoryPool::getInstance().trimPool(d);
        Status preloadStatus = tritonBackend->preloadAllModules(d);
        if (preloadStatus != Status::OK) {
          cudaSetDevice(prevDev);
          DSP_THROW(COMPILE,
                    "NativeDSP::precompile: preloadAllModules(device=%d) returned %s (%d)",
                    d, dsp::dspStatusName(preloadStatus),
                    static_cast<int>(preloadStatus));
        }
      }
      cudaSetDevice(prevDev);
    }
  }

  // Report per-device Triton memory: the full footprint (modules + argument
  // tables + scratch + sync counters) and the evictable module-only bytes the
  // module-residency budget and its LRU apply to.
  {
    if (tritonBackend != nullptr && DSP_DIAG_ENABLED(MEMORY)) {
      int numDevices = 0;
      cudaGetDeviceCount(&numDevices);
      for (int d = 0; d < std::min(numDevices, TritonGraphBackend::kMaxTritonDevices); d++) {
        const size_t footprintBytes = tritonBackend->getTritonModuleMemory(d);
        const size_t moduleBytes = tritonBackend->getResidentModuleBytes(d);
        if (footprintBytes == 0 && moduleBytes == 0) continue;
        size_t gpuFree = 0, gpuTotal = 0;
        int prevDev; cudaGetDevice(&prevDev);
        cudaSetDevice(d);
        cudaMemGetInfo(&gpuFree, &gpuTotal);
        cudaSetDevice(prevDev);
        DSP_DIAG(MEMORY, "TRITON_BUDGET device=%d: footprint=%zuMB modules=%zuMB gpuFree=%zuMB gpuTotal=%zuMB",
                 d, footprintBytes / (1024 * 1024), moduleBytes / (1024 * 1024),
                 gpuFree / (1024 * 1024), gpuTotal / (1024 * 1024));
      }
    }
  }
#endif
}

// ===============================================================================
// Platform dispatch: Segment device binding
// ===============================================================================

bool dspHasSwitchedSegmentDevice() {
  for (const auto& frame : tl_segmentDeviceFrames) {
    if (frame.switched) return true;
  }
  return false;
}

bool NativeDynamicShapePlan::platformBindSegmentDevice(const GraphSegment& segment) {
  // Detect a secondary-device segment and capture the primary device BEFORE the switch.
  int targetDevice = -1;
  if (segment.def.startSlot >= 0 && segment.def.startSlot < numSlots_)
    targetDevice = slots_[segment.def.startSlot].targetDeviceId;

  // Steady-state single-GPU fast path: when automatic placement (targetDevice < 0)
  // runs with no switched segment device frame active and every slot in this segment
  // already has its launch device and kernel-status flag recorded for activeStagingDevice_,
  // avoid the redundant per-segment cudaGetDevice() + slot-range write (135x/frame on Vision).
  if (targetDevice < 0 && planLifecycle_.pointersStable() &&
      activeStagingDevice_ >= 0 &&
      static_cast<size_t>(activeStagingDevice_) < kernelStatusDevices_.size() &&
      kernelStatusDevices_[static_cast<size_t>(activeStagingDevice_)].load(std::memory_order_acquire) != 0 &&
      !dspHasSwitchedSegmentDevice() &&
      segment.def.startSlot >= 0 && segment.def.endSlot < numSlots_ &&
      slotLaunchDevice(segment.def.startSlot) == activeStagingDevice_ &&
      slotLaunchDevice(segment.def.endSlot) == activeStagingDevice_) {
    struct BoundSegKey {
      const NativeDynamicShapePlan* plan;
      const NativeSlot* slotsPtr;
      int startSlot;
      int endSlot;
      int device;
      uint64_t placementEpoch;
      bool operator==(const BoundSegKey& o) const {
        return plan == o.plan && slotsPtr == o.slotsPtr &&
               startSlot == o.startSlot && endSlot == o.endSlot &&
               device == o.device && placementEpoch == o.placementEpoch;
      }
    };
    struct BoundSegHash {
      size_t operator()(const BoundSegKey& k) const {
        size_t h = reinterpret_cast<uintptr_t>(k.plan);
        h ^= reinterpret_cast<uintptr_t>(k.slotsPtr) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
        h ^= (static_cast<size_t>(k.startSlot) * 2654435761ULL) + (h << 6) + (h >> 2);
        h ^= (static_cast<size_t>(k.endSlot) * 2246822519ULL) + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.placementEpoch) + (static_cast<size_t>(k.device) << 24);
        return h;
      }
    };
    static thread_local std::unordered_set<BoundSegKey, BoundSegHash> tl_verifiedBoundSegments;
    const BoundSegKey bk{this, slots_, segment.def.startSlot, segment.def.endSlot,
                         activeStagingDevice_, dspGetPlacementEpoch()};
    bool allRecorded = (tl_verifiedBoundSegments.find(bk) != tl_verifiedBoundSegments.end());
    if (!allRecorded) {
      allRecorded = true;
      for (int s = segment.def.startSlot; s <= segment.def.endSlot; ++s) {
        if (slotLaunchDevice(s) != activeStagingDevice_) {
          allRecorded = false;
          break;
        }
      }
      if (allRecorded) {
        if (tl_verifiedBoundSegments.size() >= 2048) tl_verifiedBoundSegments.clear();
        tl_verifiedBoundSegments.insert(bk);
      }
    }
    if (allRecorded) {
      SegmentDeviceFrame frame;
      frame.plan = this;
      tl_segmentDeviceFrames.push_back(frame);
      return true;
    }
  }

  int primaryBefore = -1;
  bool willSwitch = false;
  if (targetDevice >= 0) {
    cudaGetDevice(&primaryBefore);
    willSwitch = (targetDevice != primaryBefore);
  }

  if (!bindSegmentCudaDevice(segment, slots_, numSlots_, "segmentExec")) return false;

  // Record the device this segment actually executes on: staging decisions
  // about where its in-place writes land use this, not the planned target.
  {
    int launchedDevice = -1;
    const cudaError_t launchedErr = cudaGetDevice(&launchedDevice);
    if (launchedErr == cudaSuccess) {
      recordSegmentLaunchDevice(segment.def.startSlot, segment.def.endSlot, launchedDevice);
      // Its launches may claim this device's kernel status record: the plan's boundaries cover it from now on.
      if (!noteKernelStatusDevice(launchedDevice)) {
        if (willSwitch) cudaSetDevice(primaryBefore);
        return cudaPlanFailureBool(
            "CUDA segment [%d-%d] launched on device %d, outside the %d devices counted at plan construction",
            segment.def.startSlot, segment.def.endSlot, launchedDevice,
            static_cast<int>(kernelStatusDevices_.size()));
      }
    } else {
      // Pre-existing edge: the launch is neither recorded nor flagged for the kernel status boundary when the
      // device cannot be read here; the bind continues as before.
      DebugHelper::clearExpectedCudaError(launchedErr, "segmentExec: cudaGetDevice (launched device) failed");
    }
  }

  SegmentDeviceFrame frame;
  frame.plan = this;
  if (!willSwitch) {
    tl_segmentDeviceFrames.push_back(frame);
    return true;
  }
  // Return to the primary device before reporting: the caller reads its ErrorReference.
  auto fail = [&](cudaError_t error, const char* stage) {
    DebugHelper::clearExpectedCudaError(error, stage);
    cudaSetDevice(primaryBefore);
    return cudaPlanFailureBool(
        "CUDA segment [%d-%d] could not enter device %d from device %d: %s returned %d (%s)",
        segment.def.startSlot, segment.def.endSlot, targetDevice, primaryBefore, stage,
        static_cast<int>(error), cudaGetErrorString(error));
  };
  if (targetDevice >= kMaxSegmentDevices) return fail(cudaErrorInvalidDevice, "segment stream table");
  // A capture cannot follow a device switch: the captured stream stays on the device being
  // left, and the entry ordering below uses the target device's legacy stream.
  cudaStream_t openCaptureCandidate = DebugHelper::currentCaptureStream();
  if (openCaptureCandidate != nullptr && DebugHelper::streamIsBeingCaptured(&openCaptureCandidate))
    return fail(cudaErrorStreamCaptureUnsupported, "open capture check");
  cudaStream_t stream = segmentDeviceStream(targetDevice);
  if (stream == nullptr) {
    const cudaError_t error = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (error != cudaSuccess) return fail(error, "cudaStreamCreateWithFlags");
    segmentDeviceStreams_[targetDevice] = stream;
    DSP_DIAG(BACKEND, "SEGMENT_DEVICE_STREAM: plan=%p device=%d stream=%p created",
             static_cast<void*>(this), targetDevice, static_cast<void*>(stream));
  }
  cudaEvent_t event = segmentDeviceEvents_[targetDevice];
  if (event == nullptr) {
    const cudaError_t error = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    if (error != cudaSuccess) return fail(error, "cudaEventCreateWithFlags");
    segmentDeviceEvents_[targetDevice] = event;
  }
  // The segment reads what this device's legacy and blocking streams wrote before it
  // entered, as it did when it ran on the per-thread stream.
  cudaError_t orderError = cudaEventRecord(event, nullptr);
  if (orderError != cudaSuccess) return fail(orderError, "cudaEventRecord");
  orderError = cudaStreamWaitEvent(stream, event, 0);
  if (orderError != cudaSuccess) return fail(orderError, "cudaStreamWaitEvent");

  frame.switched = true;
  frame.primaryDevice = primaryBefore;
  frame.segmentDevice = targetDevice;
  frame.gapStream = tl_dspGapStream;
  frame.execStream = tl_dspExecutionStream;
  frame.gapReady = tl_cublasGapStreamReady;
  frame.wsPtr = tl_cublasWorkspacePtr;
  frame.wsSize = tl_cublasWorkspaceSize;
  frame.segmentStream = stream;
  frame.segmentEvent = event;
  tl_segmentDeviceFrames.push_back(frame);
  // dispatchSegment reads dspGetExecutionStream() (== tl_dspExecutionStream) and its
  // DspThreadState RE-INSTALLS that value as BOTH tl_dspExecutionStream and tl_dspGapStream
  // for the segment; getCudaStream() returns tl_dspGapStream when non-null. Setting both
  // routes matmul / elementwise / transfer / pool resolution to this device's stream.
  // cuBLAS uses this device's handle with its own workspace.
  tl_dspGapStream = stream;
  tl_dspExecutionStream = reinterpret_cast<void*>(stream);
  tl_cublasGapStreamReady = false;
  tl_cublasWorkspacePtr = nullptr;
  tl_cublasWorkspaceSize = 0;
  return true;
}

// Leaves this plan's innermost segment frame on this thread: restores the primary-device
// execution state (streams/workspace TLS + CUDA device) a switched bind saved, after leaving
// any frame bound above it. Called by the segment loops after each segment's dispatch +
// post-checks so the next segment starts from the plan's primary-device state. Without an
// open frame (the second restore after a failed rebind) it does nothing.
void NativeDynamicShapePlan::platformRestoreSegmentDevice() {
  const size_t end = segmentFrameEnd(this);
  if (end == 0) {
    DSP_DIAG(BACKEND, "platformRestoreSegmentDevice: plan=%p has no bound segment on this thread "
             "(frames=%zu)", static_cast<void*>(this), tl_segmentDeviceFrames.size());
    return;
  }
  if (end < tl_segmentDeviceFrames.size()) {
    DSP_DIAG(BACKEND, "platformRestoreSegmentDevice: plan=%p leaves %zu frame(s) bound above its own",
             static_cast<void*>(this), tl_segmentDeviceFrames.size() - end);
  }
  unwindSegmentDeviceFrames(end - 1);
}

cudaStream_t NativeDynamicShapePlan::segmentDeviceStream(int device) const {
  if (ownedStream_ != nullptr && ownedStreamDeviceId_ == device) return *ownedStream_;
  if (device < 0 || device >= kMaxSegmentDevices) return nullptr;
  return segmentDeviceStreams_[device];
}

// ===============================================================================
// Kernel status boundary over every device the plan launched on (execution/KernelStatusRecord.h)
// ===============================================================================

namespace {

int planKernelStatusCurrentDevice(const char* boundary) {
  int device = -1;
  const cudaError_t error = cudaGetDevice(&device);
  if (error != cudaSuccess) {
    DebugHelper::clearExpectedCudaError(error, "kernel status boundary: cudaGetDevice");
    const std::string message = std::string("kernel status ") + boundary + ": cudaGetDevice failed: " +
                                cudaGetErrorString(error);
    THROW_EXCEPTION(message.c_str());
  }
  return device;
}

void planKernelStatusCheck(cudaError_t error, const char* boundary, const char* what, int device) {
  if (error == cudaSuccess) return;
  DebugHelper::clearExpectedCudaError(error, what);
  const std::string message = std::string("kernel status ") + boundary + " on device " + std::to_string(device) +
                              ": " + what + " failed: " + cudaGetErrorString(error);
  THROW_EXCEPTION(message.c_str());
}

// The stream the boundary itself runs on (the consumer's / the exit's).
cudaStream_t planKernelStatusBoundaryStream(void* stream) {
  if (stream != nullptr) return *static_cast<cudaStream_t*>(stream);
  cudaStream_t* contextStream = LaunchContext::defaultContext()->getCudaStream();
  if (contextStream == nullptr) THROW_EXCEPTION("kernel status boundary: the LaunchContext has no CUDA stream");
  return *contextStream;
}

// Enters other devices for the boundary and restores the boundary's device at scope exit, on every path.
class PlanKernelStatusDeviceScope {
 public:
  explicit PlanKernelStatusDeviceScope(int boundaryDevice) : boundaryDevice_(boundaryDevice) {}
  ~PlanKernelStatusDeviceScope() {
    const cudaError_t error = cudaSetDevice(boundaryDevice_);
    if (error != cudaSuccess) {
      DebugHelper::clearExpectedCudaErrorNoexcept(error, "kernel status boundary: restore the device");
      DSP_DIAG(EXECUTE, "kernel status boundary: restoring device %d failed: %s", boundaryDevice_,
               cudaGetErrorString(error));
    }
  }
  void enter(int device, const char* boundary) {
    planKernelStatusCheck(cudaSetDevice(device), boundary, "cudaSetDevice", device);
  }

 private:
  int boundaryDevice_;
};

}  // namespace

void NativeDynamicShapePlan::initKernelStatusDevices() {
  const int devices = AffinityManager::numberOfDevices();
  if (devices < 0) THROW_EXCEPTION("kernel status: AffinityManager::numberOfDevices() returned a negative count");
  std::vector<std::atomic<uint8_t>> flags(static_cast<size_t>(devices));
  kernelStatusDevices_.swap(flags);
  kernelStatusEvents_.assign(static_cast<size_t>(devices), nullptr);
}

bool NativeDynamicShapePlan::noteKernelStatusDevice(int device) const {
  if (device < 0 || static_cast<size_t>(device) >= kernelStatusDevices_.size()) return false;
  std::atomic<uint8_t>& flag = kernelStatusDevices_[static_cast<size_t>(device)];
  if (flag.load(std::memory_order_acquire) == 0) flag.store(1, std::memory_order_release);
  return true;
}

bool NativeDynamicShapePlan::kernelStatusOtherDevicesFlagged(int current) const {
  for (size_t device = 0; device < kernelStatusDevices_.size(); device++) {
    if (static_cast<int>(device) != current && kernelStatusDevices_[device].load(std::memory_order_acquire) != 0)
      return true;
  }
  return false;
}

cudaStream_t NativeDynamicShapePlan::kernelStatusDeviceStream(int device) const {
  cudaStream_t stream = segmentDeviceStream(device);
  return stream != nullptr ? stream : cudaStreamLegacy;
}

bool NativeDynamicShapePlan::platformConsumeKernelStatus(void* stream, std::string& detail) const {
  const int current = planKernelStatusCurrentDevice("consume");
  const int boundaryDevice =
      (stream != nullptr && ownedStream_ != nullptr && ownedStreamDeviceId_ >= 0) ? ownedStreamDeviceId_ : current;
  PlanKernelStatusDeviceScope scope(current);
  if (boundaryDevice != current) {
    scope.enter(boundaryDevice, "consume");
  }
  if (!noteKernelStatusDevice(boundaryDevice)) {
    const std::string message = "kernel status consume: device " + std::to_string(boundaryDevice) +
                                " is outside the " + std::to_string(kernelStatusDevices_.size()) +
                                " devices counted at plan construction";
    THROW_EXCEPTION(message.c_str());
  }
  KernelStatusReport report;
  if (consumeKernelStatus(LaunchContext::defaultContext(), stream, report)) {
    detail = describeKernelStatus(report);
    return true;
  }
  if (!kernelStatusOtherDevicesFlagged(boundaryDevice)) return false;
  // Under a capture of the boundary stream the other devices wait for the next boundary: their records are sticky.
  cudaStream_t boundaryStream = planKernelStatusBoundaryStream(stream);
  if (DebugHelper::streamIsBeingCaptured(&boundaryStream)) return false;
  const int devices = static_cast<int>(kernelStatusDevices_.size());
  for (int device = 0; device < devices; device++) {
    if (device == boundaryDevice || kernelStatusDevices_[device].load(std::memory_order_acquire) == 0) continue;
    scope.enter(device, "consume");
    cudaStream_t deviceStream = kernelStatusDeviceStream(device);
    if (consumeKernelStatus(LaunchContext::defaultContext(), &deviceStream, report)) {
      DSP_DIAG(EXECUTE, "kernel status: plan=%p consumed a refusal from device %d at a boundary on device %d",
               static_cast<const void*>(this), device, boundaryDevice);
      detail = describeKernelStatus(report);
      return true;
    }
  }
  return false;
}

void NativeDynamicShapePlan::platformPublishKernelStatus(void* stream) {
  const int current = planKernelStatusCurrentDevice("publish");
  const int boundaryDevice =
      (stream != nullptr && ownedStream_ != nullptr && ownedStreamDeviceId_ >= 0) ? ownedStreamDeviceId_ : current;
  PlanKernelStatusDeviceScope outerScope(current);
  if (boundaryDevice != current) {
    outerScope.enter(boundaryDevice, "publish");
  }
  if (!noteKernelStatusDevice(boundaryDevice)) {
    const std::string message = "kernel status publish: device " + std::to_string(boundaryDevice) +
                                " is outside the " + std::to_string(kernelStatusDevices_.size()) +
                                " devices counted at plan construction";
    THROW_EXCEPTION(message.c_str());
  }
  publishKernelStatus(LaunchContext::defaultContext(), stream);
  if (!kernelStatusOtherDevicesFlagged(boundaryDevice)) return;
  // A wait recorded into a capture would make the graph depend on another device's stream: under a capture of the
  // exit stream the other devices are published by the next boundary outside it (their records are sticky).
  cudaStream_t boundaryStream = planKernelStatusBoundaryStream(stream);
  if (DebugHelper::streamIsBeingCaptured(&boundaryStream)) return;
  const int devices = static_cast<int>(kernelStatusDevices_.size());
  std::lock_guard<std::mutex> lock(kernelStatusPublishMutex_);
  {
    PlanKernelStatusDeviceScope scope(boundaryDevice);
    for (int device = 0; device < devices; device++) {
      if (device == boundaryDevice || kernelStatusDevices_[device].load(std::memory_order_acquire) == 0) continue;
      scope.enter(device, "publish");
      cudaStream_t deviceStream = kernelStatusDeviceStream(device);
      publishKernelStatus(LaunchContext::defaultContext(), &deviceStream);
      cudaEvent_t& event = kernelStatusEvents_[static_cast<size_t>(device)];
      if (event == nullptr) {
        planKernelStatusCheck(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "publish",
                              "cudaEventCreateWithFlags", device);
      }
      planKernelStatusCheck(cudaEventRecord(event, deviceStream), "publish", "cudaEventRecord", device);
    }
  }
  // Back on the exit stream's device: retiring that stream retires every device's publication. Each event was
  // recorded above (or, for a device that is current here, by an earlier exit: a wait on that record is already
  // satisfied or ordered before this one).
  for (int device = 0; device < devices; device++) {
    if (device == boundaryDevice || kernelStatusEvents_[static_cast<size_t>(device)] == nullptr) continue;
    planKernelStatusCheck(cudaStreamWaitEvent(boundaryStream, kernelStatusEvents_[static_cast<size_t>(device)], 0),
                          "publish", "cudaStreamWaitEvent (exit stream after the device's publication)", device);
  }
}

// ===============================================================================
// Multi-device primitives. Migration, cleanup and output delivery themselves live
// in NativeDynamicShapePlan_multidevice.cpp, shared with every multi-device backend.
// ===============================================================================

NativeDynamicShapePlan::DspResidency NativeDynamicShapePlan::platformResidency(const void* pointer) {
  DspResidency residency;
  if (pointer == nullptr) return residency;
  cudaPointerAttributes attributes;
  const cudaError_t ptrErr = cudaPointerGetAttributes(&attributes, pointer);
  if (ptrErr != cudaSuccess) {
    // Unregistered host memory: a benign, expected query failure.
    DebugHelper::clearExpectedCudaError(ptrErr, "platformResidency: cudaPointerGetAttributes failed");
    return residency;
  }
  switch (attributes.type) {
    case cudaMemoryTypeDevice:
      residency.kind = DspResidency::Kind::DEVICE;
      residency.device = attributes.device;
      break;
    case cudaMemoryTypeHost:
      residency.kind = DspResidency::Kind::HOST;
      residency.device = attributes.device;
      break;
    case cudaMemoryTypeManaged:
      residency.kind = DspResidency::Kind::MANAGED;
      residency.device = attributes.device;
      break;
    default:
      break;
  }
  return residency;
}

NativeDynamicShapePlan::DspProducerStreams NativeDynamicShapePlan::platformPrimaryProducers() const {
  const PrimaryProducerStreams streams = primaryProducerStreams(this);
  DspProducerStreams producers;
  producers.device = streams.device;
  producers.execution = streams.execution;
  producers.gap = streams.gap;
  return producers;
}

std::string NativeDynamicShapePlan::platformOrderSourceProducers(
    int sourceDevice, const DspProducerStreams& primary) {
  PrimaryProducerStreams streams;
  streams.device = primary.device;
  streams.execution = reinterpret_cast<cudaStream_t>(primary.execution);
  streams.gap = reinterpret_cast<cudaStream_t>(primary.gap);
  // The transfer stream (cudaStreamPerThread of sourceDevice) is the waiter, not a producer.
  const DeviceProducerStreams producers =
      deviceProducerStreams(sourceDevice, streams, segmentDeviceStream(sourceDevice), /*includeTransfer=*/false);
  if (streamCapturing(cudaStreamPerThread)) return "source transfer stream is capturing";
  for (int i = 0; i < producers.count; i++) {
    DSP_DIAG(STREAM_SYNC, "SOURCE_PRODUCER_ORDER: device=%d stream=%p (%d/%d)",
             sourceDevice, static_cast<void*>(producers.streams[i]), i + 1, producers.count);
    const cudaError_t error = tl_crossDeviceOrder.order(producers.streams[i], producers.devices[i],
                                                        cudaStreamPerThread, sourceDevice);
    if (error != cudaSuccess) {
      DebugHelper::clearExpectedCudaError(error, "platformOrderSourceProducers: crossDeviceOrder failed");
      return cudaGetErrorString(error);
    }
  }
  return {};
}

void NativeDynamicShapePlan::platformPublishProducerWrites(
    DataBuffer* buffer, int sourceDevice, const DspProducerStreams& primary) {
  // Per-op events are suppressed inside DSP, so this cross-device boundary owns
  // the event explicitly. Primary segments use the bound execution stream (the
  // caller's stream on the frozen fast path, not dspStream); segments on another
  // device use the plan's stream for it. With neither, only recorded write
  // events precede.
  auto* execution = static_cast<PlanExecutionContext*>(activeExecutionContext());
  if (execution == nullptr)
    throw std::runtime_error("writable external migration has no execution context");
  cudaStream_t producerStream = segmentDeviceStream(sourceDevice);
  if (producerStream == nullptr) producerStream = cudaStreamPerThread;
  if (sourceDevice == execution->deviceId) {
    producerStream = sourceDevice == primary.device && primary.execution != nullptr
        ? reinterpret_cast<cudaStream_t>(primary.execution)
        : reinterpret_cast<cudaStream_t>(execution->dspStream);
  }
  if (producerStream == nullptr || DebugHelper::streamIsBeingCaptured(&producerStream))
    throw std::runtime_error("writable external migration requires an uncaptured producer stream");
  DspStreamGuard publishScope(nullptr);
  buffer->waitForSpecialWriteEvent(producerStream);
  buffer->recordSpecialWriteEvent(producerStream);
}

void NativeDynamicShapePlan::platformOrderTargetReaders(const DataBuffer* buffer) {
  auto* target = const_cast<DataBuffer*>(buffer);
  target->waitForSpecialWriteEvent(dspGetExecutionStream());
  auto* lcStream = LaunchContext::defaultContext()->getCudaStream();
  if (lcStream != nullptr) target->waitForSpecialWriteEvent(*lcStream);
}

void NativeDynamicShapePlan::platformOrderStreamAfterWrite(const DataBuffer* written,
                                                           const DataBuffer* /*read*/, void* stream) {
  // CUDA events order across devices: wait for the destination write directly.
  const_cast<DataBuffer*>(written)->waitForSpecialWriteEvent(stream);
}

void* NativeDynamicShapePlan::platformTransferStream() { return cudaStreamPerThread; }

NDArray* NativeDynamicShapePlan::platformMaterializeDense(NDArray* array, char order) {
  return array->dup(order);
}

cudaError_t NativeDynamicShapePlan::dspOrderedCrossDeviceCopy(void* dst, int dstDevice, cudaStream_t dstStream,
                                                              const void* src, int srcDevice,
                                                              cudaStream_t srcStream, size_t bytes) {
  if (bytes == 0) return cudaSuccess;
  if (dst == nullptr || src == nullptr || dstDevice < 0 || srcDevice < 0) return cudaErrorInvalidValue;
  cudaError_t err = cudaSetDevice(dstDevice);
  if (err != cudaSuccess) return err;
  const bool dstCapturing = dstStream != nullptr && streamCapturing(dstStream);
  // RAW on a named source stream (e.g. the replay stream a write-back reads after): the
  // consumer waits for it. A capturing consumer cannot wait on an eager event; it is ordered
  // by its own capture instead.
  const cudaStream_t directConsumer = dstStream != nullptr ? dstStream : cudaStreamPerThread;
  if (srcStream != nullptr && !dstCapturing && !(srcStream == directConsumer && srcDevice == dstDevice) &&
      !streamCapturing(srcStream)) {
    err = tl_crossDeviceOrder.order(srcStream, srcDevice, directConsumer, dstDevice);
    if (err != cudaSuccess) return err;
  }
  // Same-device and peer copies are issued on the destination stream itself; on a capturing
  // stream they become graph nodes exactly like any captured copy.
  if (srcDevice == dstDevice) {
    return memory::CudaMemoryPool::memcpyAsync(dst, src, bytes, cudaMemcpyDefault, directConsumer);
  }
  int canAccessForward = 0;
  int canAccessReverse = 0;
  cudaDeviceCanAccessPeer(&canAccessForward, dstDevice, srcDevice);
  cudaDeviceCanAccessPeer(&canAccessReverse, srcDevice, dstDevice);
  if (canAccessForward && canAccessReverse) {
    return memory::CudaMemoryPool::memcpyPeerAsync(dst, dstDevice, src, srcDevice, bytes, directConsumer);
  }

  // A capturing destination stream cannot wait on the eager source-side hand-off below, and a
  // pinned relay is not capturable. The relay then runs on uncaptured per-thread streams and is
  // completed once (capture setup only, never a replay step); counted as a host wait.
  const cudaStream_t consumer = dstCapturing ? cudaStreamPerThread : directConsumer;
  auto completeForCapture = [&](cudaError_t status) -> cudaError_t {
    if (status != cudaSuccess || !dstCapturing) return status;
    noteHostWait();
    return cudaStreamSynchronize(consumer);
  };

  // Non-peer pair: bounded pinned relay, event hand-offs in both directions. A single huge
  // staging allocation would recreate the memory pressure the bound prevents.
  auto& pool = memory::CudaMemoryPool::getInstance();
  const uint32_t pairKey = (static_cast<uint32_t>(srcDevice) << 16) | static_cast<uint32_t>(dstDevice);
  CrossDeviceRelayScratch& scratch = tl_crossDeviceRelayScratch[pairKey];
  const size_t chunkBytes = std::min(bytes, static_cast<size_t>(64) * 1024 * 1024);
  cudaStream_t stage = srcStream != nullptr ? srcStream : cudaStreamPerThread;
  // RAW: everything the consumer already waits for (the source's write event, the source
  // transfer stream hand-off) precedes the first device-to-host leg on the source device.
  if (stage != consumer || srcDevice != dstDevice) {
    err = tl_crossDeviceOrder.order(consumer, dstDevice, stage, srcDevice);
    if (err != cudaSuccess) return err;
  }
  for (size_t offset = 0; offset < bytes && err == cudaSuccess; offset += chunkBytes) {
    const size_t chunk = std::min(chunkBytes, bytes - offset);
    err = cudaSetDevice(srcDevice);
    if (err != cudaSuccess) break;
    void* hostStage = scratch.acquire(pool, chunkBytes, stage, err);
    if (hostStage == nullptr || err != cudaSuccess) break;
    err = memory::CudaMemoryPool::memcpyAsync(hostStage, static_cast<const char*>(src) + offset, chunk,
                                              cudaMemcpyDeviceToHost, stage);
    if (err == cudaSuccess) err = CrossDeviceRelayScratch::ensureEvent(scratch.staged, scratch.stagedDevice, srcDevice);
    if (err == cudaSuccess) err = cudaEventRecord(scratch.staged, stage);
    if (err != cudaSuccess) break;
    err = cudaSetDevice(dstDevice);
    if (err == cudaSuccess) err = cudaStreamWaitEvent(consumer, scratch.staged, 0);
    if (err == cudaSuccess)
      err = memory::CudaMemoryPool::memcpyAsync(static_cast<char*>(dst) + offset, hostStage, chunk,
                                                cudaMemcpyHostToDevice, consumer);
    if (err == cudaSuccess)
      err = CrossDeviceRelayScratch::ensureEvent(scratch.released, scratch.releasedDevice, dstDevice);
    if (err == cudaSuccess) err = cudaEventRecord(scratch.released, consumer);
    if (err == cudaSuccess) scratch.pending = true;
  }
  const cudaError_t restoreErr = cudaSetDevice(dstDevice);
  if (err == cudaSuccess) err = restoreErr;
  return completeForCapture(err);
}

std::string NativeDynamicShapePlan::platformCopyAcrossDevices(const DspCrossDeviceCopy& copy) {
  const int targetDevice = copy.destinationDevice;
  const int sourceDevice = copy.sourceDevice;
  const size_t srcLen = copy.bytes;
  DataBuffer* dstBuffer = copy.destination->dataBuffer();
  DataBuffer* srcBuffer = copy.source->dataBuffer();
  void* dstDev = dstBuffer->special();
  void* srcDev = srcBuffer->special();
  int canAccessForward = 0;
  int canAccessReverse = 0;
  if (sourceDevice >= 0 && sourceDevice != targetDevice) {
    cudaDeviceCanAccessPeer(&canAccessForward, targetDevice, sourceDevice);
    cudaDeviceCanAccessPeer(&canAccessReverse, sourceDevice, targetDevice);
  }
  const char* stage = "issue";
  cudaError_t copyErr = cudaSuccess;
  auto failure = [&]() -> std::string {
    DebugHelper::clearExpectedCudaError(copyErr, (std::string("platformCopyAcrossDevices: stage=") + stage).c_str());
    cudaSetDevice(targetDevice);
    char message[256];
    std::snprintf(message, sizeof(message), "stage=%s p2p=%d cudaError=%d (%s)", stage,
                  canAccessForward && canAccessReverse ? 1 : 0, static_cast<int>(copyErr),
                  cudaGetErrorString(copyErr));
    return message;
  };
  if (targetDevice < 0 || dstDev == nullptr || srcDev == nullptr) {
    copyErr = cudaErrorInvalidValue;
    stage = "validate";
    return failure();
  }

  // The copy is issued on the consumer when it belongs to the destination device (nothing to
  // hand off), else on the destination's per-thread transfer stream. Host-resident memory on
  // either side is crossed by one UVA copy issued from the device-resident side: a context
  // cannot dereference another device's memory without peer access.
  copyErr = cudaSetDevice(targetDevice);
  if (copyErr != cudaSuccess) return failure();
  const cudaStream_t requestedConsumer = reinterpret_cast<cudaStream_t>(copy.consumerStream);
  if (requestedConsumer != nullptr && streamCapturing(requestedConsumer)) {
    copyErr = cudaErrorStreamCaptureUnsupported;
    stage = "consumer capturing";
    return failure();
  }
  // A consumer of another device still waits for the copy below (event waits cross devices).
  cudaStream_t consumer = requestedConsumer != nullptr &&
                                  streamDeviceOf(requestedConsumer, targetDevice) == targetDevice
                              ? requestedConsumer
                              : nullptr;
  int issueDevice = targetDevice;
  cudaStream_t issue = consumer != nullptr ? consumer : cudaStreamPerThread;
  if (copy.sourceOnDevice && !copy.destinationOnDevice && sourceDevice >= 0) {
    issueDevice = sourceDevice;
    issue = cudaStreamPerThread;
  }
  copyErr = cudaSetDevice(issueDevice);
  if (copyErr != cudaSuccess) return failure();

  // RAW on the source: the source-device transfer stream carries the producer ordering
  // (platformOrderSourceProducers) and the coherence/materialization queued on it.
  if (sourceDevice >= 0 && !(issueDevice == sourceDevice && issue == cudaStreamPerThread)) {
    stage = "order after source transfer stream";
    copyErr = tl_crossDeviceOrder.order(cudaStreamPerThread, sourceDevice, issue, issueDevice);
    if (copyErr != cudaSuccess) return failure();
  }
  if (copy.sourceMaterialized && sourceDevice >= 0) {
    // NDArray::dup fills on the materialized array's context stream.
    auto* dupStreamPtr = copy.source->getContext() != nullptr ? copy.source->getContext()->getCudaStream() : nullptr;
    const cudaStream_t dupStream = dupStreamPtr != nullptr ? *dupStreamPtr : nullptr;
    if (dupStream != nullptr && dupStream != cudaStreamPerThread && dupStream != issue && !streamCapturing(dupStream)) {
      const int dupDevice = streamDeviceOf(dupStream, sourceDevice);
      stage = "order after materialization";
      copyErr = dupDevice >= 0 ? tl_crossDeviceOrder.order(dupStream, dupDevice, issue, issueDevice)
                               : cudaErrorInvalidResourceHandle;
      if (copyErr != cudaSuccess) return failure();
    }
  }
  // WAR on a reused destination: the previous copy and its consumers (retired behind the
  // segment stream by platformRetireAfterStream) precede this write.
  stage = "order after destination reuse";
  try {
    dstBuffer->waitForSpecialWriteEvent(issue);
  } catch (const std::exception&) {
    copyErr = cudaGetLastError();
    if (copyErr == cudaSuccess) copyErr = cudaErrorUnknown;
    return failure();
  }

  stage = "copy";
  if (!copy.sourceOnDevice || !copy.destinationOnDevice) {
    copyErr = memory::CudaMemoryPool::memcpyAsync(dstDev, srcDev, srcLen, cudaMemcpyDefault, issue);
  } else if (sourceDevice == targetDevice) {
    copyErr = memory::CudaMemoryPool::memcpyAsync(dstDev, srcDev, srcLen, cudaMemcpyDeviceToDevice, issue);
  } else if (!copy.boundedStaging && !(canAccessForward && canAccessReverse)) {
    // Delivery accepts the driver's own routed (host-staged) peer transfer.
    copyErr = memory::CudaMemoryPool::memcpyPeerAsync(dstDev, targetDevice, srcDev, sourceDevice, srcLen, issue);
  } else {
    // Peer copy, or the bounded pinned relay for non-peer pairs (migration).
    // The issue stream already orders after the source transfer stream (above); the relay
    // stages on that same per-thread stream (srcStream nullptr).
    copyErr = dspOrderedCrossDeviceCopy(dstDev, targetDevice, issue, srcDev, sourceDevice, nullptr, srcLen);
  }
  if (copyErr != cudaSuccess) return failure();
  copyErr = cudaSetDevice(issueDevice);
  if (copyErr != cudaSuccess) return failure();

  // Publish both copy accesses on the issuing stream. The source read belongs to its
  // allocation's lifetime even when it is a retained slot rather than a temporary:
  // producer-stream ordering alone does not protect retirement on another free stream.
  // These events change no freshness counters and introduce no host-wide wait.
  stage = "publish copy accesses";
  try {
    DspStreamGuard publishScope(nullptr);
    dstBuffer->recordSpecialWriteEvent(issue);
    if (srcBuffer != dstBuffer) srcBuffer->recordSpecialWriteEvent(issue);
  } catch (const std::exception&) {
    copyErr = cudaGetLastError();
    if (copyErr == cudaSuccess) copyErr = cudaErrorUnknown;
    return failure();
  }

  // Consumers on the destination device wait for the copy.
  copyErr = cudaSetDevice(targetDevice);
  if (copyErr != cudaSuccess) return failure();
  stage = "order consumers";
  cudaStream_t readers[3] = {requestedConsumer, reinterpret_cast<cudaStream_t>(copy.consumerGapStream),
                             threadLaunchStreamForCurrentDevice()};
  try {
    for (int i = 0; i < 3; i++) {
      const cudaStream_t reader = readers[i];
      if (reader == nullptr || (reader == issue && issueDevice == targetDevice)) continue;
      bool duplicate = false;
      for (int j = 0; j < i; j++) duplicate |= readers[j] == reader;
      if (duplicate) continue;
      dstBuffer->waitForSpecialWriteEvent(reader);  // skips a capturing stream
    }
  } catch (const std::exception&) {
    copyErr = cudaGetLastError();
    if (copyErr == cudaSuccess) copyErr = cudaErrorUnknown;
    return failure();
  }

  // WAR on the source: the plan's producers there must not rewrite `source` before the copy
  // has read it (the next replay reuses the same producer allocation).
  if (sourceDevice >= 0) {
    copyErr = cudaSetDevice(sourceDevice);
    if (copyErr != cudaSuccess) return failure();
    PrimaryProducerStreams primary;
    primary.device = copy.primary.device;
    primary.execution = reinterpret_cast<cudaStream_t>(copy.primary.execution);
    primary.gap = reinterpret_cast<cudaStream_t>(copy.primary.gap);
    const DeviceProducerStreams producers =
        deviceProducerStreams(sourceDevice, primary, segmentDeviceStream(sourceDevice), /*includeTransfer=*/true);
    stage = "order source producers after copy";
    for (int i = 0; i < producers.count; i++) {
      if (producers.streams[i] == issue && producers.devices[i] == issueDevice) continue;
      copyErr = tl_crossDeviceOrder.order(issue, issueDevice, producers.streams[i], producers.devices[i]);
      if (copyErr != cudaSuccess) return failure();
    }
  }
  copyErr = cudaSetDevice(targetDevice);
  if (copyErr != cudaSuccess) return failure();
  return {};
}

std::string NativeDynamicShapePlan::platformRetireAfterStream(const DataBuffer* buffer, void* stream) {
  if (buffer == nullptr || stream == nullptr) return {};
  cudaStream_t retireStream = reinterpret_cast<cudaStream_t>(stream);
  if (streamCapturing(retireStream)) return "retire stream is capturing";
  int currentDevice = -1;
  cudaError_t err = cudaGetDevice(&currentDevice);
  if (err != cudaSuccess) {
    DebugHelper::clearExpectedCudaError(err, "platformRetireAfterStream: cudaGetDevice failed");
    return cudaGetErrorString(err);
  }
  // The write event is created on the current device; record it there.
  const int streamDevice = streamDeviceOf(retireStream, currentDevice);
  if (streamDevice < 0) return "retire stream device query failed";
  if (streamDevice != currentDevice && (err = cudaSetDevice(streamDevice)) != cudaSuccess) {
    DebugHelper::clearExpectedCudaError(err, "platformRetireAfterStream: cudaSetDevice failed");
    return cudaGetErrorString(err);
  }
  std::string failure;
  try {
    DspStreamGuard retireScope(nullptr);
    buffer->recordSpecialWriteEvent(retireStream);
  } catch (const std::exception& error) {
    // Not a specific checked CUDA call: the exception may not even be
    // CUDA-related, so there is no single "expected" code to clear against.
    // Report whatever is pending (if anything) in the returned failure
    // instead of silently discarding it, then clear so it does not leak.
    const cudaError_t pending = cudaGetLastError();
    failure = pending != cudaSuccess
        ? std::string(error.what()) + "; also pending CUDA error: " + cudaGetErrorString(pending)
        : error.what();
  }
  if (streamDevice != currentDevice) cudaSetDevice(currentDevice);
  return failure;
}

// ===============================================================================
// Platform dispatch: Graph eligibility check
// Pre-segment sync is handled by performPreReplaySync (in _prereplay.cu),
// called from dispatchSegment. All sync tracked via PreReplaySyncPhase.

// ===============================================================================

bool NativeDynamicShapePlan::platformShouldUseGraph(const GraphSegment& segment) {
  auto mode = ModeContract::forMode(graphExecutionMode_);

  // -- Structural exemptions: these legitimately skip graph execution --
  if (mode.isSlotBySlot) return false;
  if (planLifecycle_.isSlotBySlot()) return false;
  if (!segment.def.isCapturable) return false;  // data-dependent / control-flow ops

  // ADR-0144: def.isCapturable is overloaded -- under a compiler-topology
  // mode (e.g. GEM_TRITON, useCompilerTopologyEligibility in buildSegments)
  // it means "backend-admission eligible", not "CUDA-graph capturable". A
  // range containing a data-dependent output extent (where/where_np
  // 1-input coordinate form, unique, listdiff, ...) can be widened to
  // eligible there once a candidate declares
  // GraphBackendPlanningPolicy::supportsDataDependentExtents, while
  // remaining permanently ineligible for real CUDA-graph capture/replay --
  // NativeSlot::isCapturable() itself is never relaxed. Check the persisted,
  // backend-neutral fact directly rather than isCapturable(): the capture
  // decision here must only ever get narrower, never wider.
  if (segment.def.rangeHasDataDependentExtent) {
    DSP_DIAG_SEG(EXECUTE, segment.def.startSlot,
                 "platformShouldUseGraph: false (rangeHasDataDependentExtent, ADR-0144 -- "
                 "compiled-but-not-replayed lane only)");
    return false;
  }

  // Secondary-device segments capture as their OWN islands on their target device: the
  // capture machinery is already device-parameterized (CudaGraphScheduler::beginCapture takes
  // a deviceId) and the capture workspace is already per-device (it is allocated on the current
  // device). platformBindSegmentDevice switches to the segment's device + routes its
  // execution TLS to that device's stream before capture; cross-device transitions between
  // islands are handled by eager GAP ops (peer copy + event join). No device-0-only restriction.

  if (Environment::getInstance().tritonSkipKernels()) {
    DSP_DIAG_SEG(EXECUTE, segment.def.startSlot,
                 "platformShouldUseGraph: false (tritonSkipKernels)");
    return false;
  }

  // -- Capturable segment, post-freeze, graph mode - should use graph --
  // No Triton-island check here: CUDA graph capture records ALL GPU operations
  // (cuBLAS, element-wise, Triton-compiled, etc.). A segment with 0 Triton
  // sub-kernels is still graph-capturable via monolithic capture. Triton is just
  // another kernel type - segments do NOT need it to be replayable.
  bool hasBackend = (segment.def.selectedBackend == SelectedBackend::GRAPH_BACKEND ||
                     segment.def.selectedBackend == SelectedBackend::DEVICE_REPLAY);
  bool canCapture = !segment.exec.compilationFailed &&
                    !isTerminalOutcome(segment.exec.outcome) && hasBackend;

  if (!canCapture) {
    DSP_DIAG_SEG(EXECUTE, segment.def.startSlot,
                 "platformShouldUseGraph: false (compilFailed=%d backend=%d outcome=%d)",
                 segment.exec.compilationFailed ? 1 : 0,
                 static_cast<int>(segment.def.selectedBackend),
                 static_cast<int>(segment.exec.outcome));
  }
  return canCapture;
}

// ===============================================================================
// Platform dispatch: Switch-based backend dispatch (hard error on failure)
// ===============================================================================

Status NativeDynamicShapePlan::platformExecuteSegmentWithBackends(
    GraphSegment& segment, NDArray** externalInputs, int numExternalInputs,
    void* stream, bool& usedGraph) {
  usedGraph = false;

  // Deterministic one-shot injection for ND4J_DSP_STAGING_FAULT=replay_owner_teardown (DspReplayVerifyTlsIsolationTest). This function
  // always runs inside dispatchSegment's DspThreadState scope, i.e. with `this` as the replay owner. getenv is read once per process.
  static const char* const replayOwnerFault = std::getenv("ND4J_DSP_STAGING_FAULT");
  static std::atomic<bool> replayOwnerFaultFired{false};
  if (replayOwnerFault != nullptr && std::strcmp(replayOwnerFault, "replay_owner_teardown") == 0 &&
      !replayOwnerFaultFired.exchange(true, std::memory_order_relaxed)) {
    const bool recorded = TeardownFault::recordIfReplayOwner(this);
    DSP_DIAG(EXECUTE, "platformExecuteSegmentWithBackends: injected replay_owner_teardown recorded=%d", recorded ? 1 : 0);
  }

  DSP_DIAG(EXECUTE, "NativeDSP::execute: seg[%d-%d] selectedBackend=%d isCapturable=%d executionCount=%d phase=%s",
           segment.def.startSlot, segment.def.endSlot,
           static_cast<int>(segment.def.selectedBackend), static_cast<int>(segment.def.isCapturable),
           segment.exec.executionCount, segment.exec.displayPhaseName());

  switch (segment.def.selectedBackend) {
    case SelectedBackend::GRAPH_BACKEND: {
      if (!syncSegmentLiveHostControlsOnCuda(segment, slots_, numSlots_, outputSlots_,
                                             totalOutputSlots_, stream, this)) {
        recordPlanFailureIfMissing(
            Status::KERNEL_FAILURE,
            "segment [" + std::to_string(segment.def.startSlot) + "-" +
                std::to_string(segment.def.endSlot) +
                "] failed to synchronize stream before shape-control host read");
        return Status::KERNEL_FAILURE;
      }
      // Steady-state sealed replay fast path (mirrors NativeDynamicShapePlan_gpubackend.cu):
      // when this segment is already sealed on a resolved backend and neither DispatchEpoch
      // nor execution mode changed since seal, skip re-running per-slot KernelSpec admission
      // and candidate ranking on every replay.
      const uint64_t currentDispatchFp =
          sd::config::DispatchEpoch::getInstance().fingerprint();
      const bool sealedBackendValid =
          segment.exec.segPhase.isSealed() &&
          segment.resolvedGraphBackend != nullptr &&
          segment.resolvedDispatchFingerprint != 0 &&
          segment.resolvedDispatchFingerprint == currentDispatchFp &&
          segment.resolvedExecutionMode == graphExecutionMode_;

      if (!sealedBackendValid) {
        const GraphBackendRequest backendRequest = makeSegmentGraphBackendRequest(segment);
        const auto backendCandidates = segmentGraphBackendCandidates(segment);
        if (backendCandidates.empty()) {
          // A graph backend was requested but none is available at runtime.
          // This is a configuration error - throw rather than silently degrading.
          DSP_THROW_SEG(COMPILE, segment.def.startSlot,
                        "NativeDSP::execute: seg[%d-%d] selectedBackend=GRAPH_BACKEND but "
                        "the shared resolver returned no candidates.",
                        segment.def.startSlot, segment.def.endSlot);
        }

        // compilationFailed is checked by platformShouldUseGraph() - the single
        // gate for graph eligibility.  If we reach here, it returned true, which
        // implies compilationFailed == false.

        // Apply the same backend-neutral admission gate used by CPU,
        // accelerator, and precompile paths. Rejection is not a compilation
        // failure; it requests explicit plan-level execution.
        GraphBackend* admitted = GraphBackendResolver::resolveFirstAdmitted(
            backendRequest, backendCandidates, slots_, segment.def.startSlot,
            segment.def.endSlot, segment.resolvedGraphBackend);
        if (admitted == nullptr && segment.exec.segPhase.isSealed() &&
            segment.resolvedGraphBackend != nullptr &&
            std::find(backendCandidates.begin(), backendCandidates.end(), segment.resolvedGraphBackend) !=
                backendCandidates.end()) {
          // Mirror NativeDynamicShapePlan_segments.cpp's sealed drift refresh: a sealed segment's
          // re-admission reads each output slot's recorded extent from the previous call. When a
          // boundary extent or declared shape-value input (e.g. gather axis, top_k k) has drifted,
          // the recorded output extent is stale by definition; hand the committed backend to
          // executeSegmentWithGpuGraph -> segDispatchCompile so shape-change warmup refreshes the
          // extents and re-admits on the live shapes.
          const LongType liveShapeKey = computeSegmentShapeKey(segment, externalInputs, numExternalInputs);
          const LongType compiledShapeKey = segment.def.shapeKeyState.compiledShapeKey;
          const bool drifted = compiledShapeKey != 0 && liveShapeKey != 0 && liveShapeKey != compiledShapeKey;
          DSP_DIAG(BACKEND,
                   "platformExecuteSegmentWithBackends: seg[%d-%d] sealed admission declined on recorded extents; "
                   "liveShapeKey=%lld compiledShapeKey=%lld drifted=%d -> %s",
                   segment.def.startSlot, segment.def.endSlot, static_cast<long long>(liveShapeKey),
                   static_cast<long long>(compiledShapeKey), drifted ? 1 : 0,
                   drifted ? "refresh shapes then re-admit on live extents via the committed backend"
                           : "fail closed (shapes unchanged)");
          if (drifted) {
            admitted = segment.resolvedGraphBackend;
          }
        }
        if (admitted == nullptr) {
          // A sealed segment owns a compiled artifact published by a backend
          // that admitted this range at compile time. A re-admission answer
          // that flips afterwards must not demote it: markNotFusible seals
          // through sealNonCapture(), which requires BUILDING, so on a sealed
          // segment it aborts an assert build and otherwise discards the valid
          // artifact for permanent slot-by-slot execution. The CPU cascade
          // (executeSegmentWithGraphBackend) holds the same contract: fail this
          // execution, named, without touching the sealed phase.
          if (segment.exec.segPhase.isSealed()) {
            const std::string reasons = GraphBackendResolver::segmentRejection(
                backendRequest, backendCandidates, slots_, segment.def.startSlot,
                segment.def.endSlot);
            DSP_DIAG(BACKEND,
                     "platformExecuteSegmentWithBackends: seg[%d-%d] declined post-seal: admission "
                     "re-check admitted no backend (reasons=%s); failing this execution without "
                     "touching the sealed artifact",
                     segment.def.startSlot, segment.def.endSlot, reasons.c_str());
            recordPlanFailureIfMissing(
                Status::KERNEL_FAILURE,
                "graph backend dispatch: no backend admitted sealed segment [" +
                    std::to_string(segment.def.startSlot) + "-" +
                    std::to_string(segment.def.endSlot) + "] for mode=" +
                    std::to_string(static_cast<int>(graphExecutionMode_)) + ": " + reasons);
            return Status::KERNEL_FAILURE;
          }
          // Still building: no compiler lane takes this range, so it seals as
          // NOT_FUSIBLE and its ops run as native kernels from here on.
          DSP_DIAG(BACKEND,
                   "platformExecuteSegmentWithBackends: no backend can resolve seg[%d-%d] "
                   "(sealing NOT_FUSIBLE; native slot-by-slot)",
                   segment.def.startSlot, segment.def.endSlot);
          SegmentLifecycle::markNotFusible(
              segment.exec, "gpu_compiler_not_fusible",
              segment.def.startSlot, segment.def.endSlot);
          return executeSegmentSlotBySlot(
              segment, externalInputs, numExternalInputs, stream);
        }
      }

      auto status = executeSegmentWithGpuGraph(segment, externalInputs, numExternalInputs, stream);
      if (status == Status::OK) {
        usedGraph = true;
        if (segment.exec.executionCount <= 1) {
          DSP_SET_SEG_PHASE(segment, ExecutionPhase::COMPILING, "gpu_graph_first_exec");
        } else {
          // Check merged + composite replay handles - Triton island+gap segments use
          // these instead of a monolithic replayHandle. The sentinel replayHandle
          // created during composite capture is NOT a captured graph (isReady()=false).
          bool hasComposite = false;
          // Check merged handles first (island-merged capture groups)
          for (auto& h : segment.exec.compositeReplaySchedule.mergedReplayHandles) {
            if (h != nullptr && h->isReady()) {
              hasComposite = true;
              break;
            }
          }
          // Fallback: check individual composite handles
          if (!hasComposite) {
            for (auto& u : segment.exec.compositeReplaySchedule.units) {
              if (u.kind == REPLAY_UNIT_TRITON_ISLAND && u.mergedGroupId < 0) {
                int idx = u.islandIndex;
                if (idx >= 0 && idx < static_cast<int>(segment.exec.compositeReplaySchedule.compositeReplayHandles.size()) &&
                    segment.exec.compositeReplaySchedule.compositeReplayHandles[idx] != nullptr &&
                    segment.exec.compositeReplaySchedule.compositeReplayHandles[idx]->isReady()) {
                  hasComposite = true;
                  break;
                }
              }
            }
          }
          if (hasComposite) {
            DSP_SET_SEG_PHASE(segment, ExecutionPhase::REPLAYING, "gpu_graph_composite_replay_ready");
          } else if (segment.exec.replayHandle && segment.exec.replayHandle->isReady()) {
            DSP_SET_SEG_PHASE(segment, ExecutionPhase::REPLAYING, "gpu_graph_replay_ready");
          } else {
            DSP_SET_SEG_PHASE(segment, ExecutionPhase::COMPILED, "gpu_graph_compiled_no_replay");
          }
        }
        return Status::OK;
      }

      if (status == Status::BAD_PARAMS) {
        // ADR-0145 runtime-guard rejection of this call's operands: do not poison the compiled segment.
        return status;
      }

      // GPU backend (Triton) capture/execution failed. POLICY: NEVER fall back to
      // slot-by-slot - a fallback masks the real capture failure (and silently drops to
      // ~8 tok/s). Mark permanently failed and throw so the root cause is fixed (capture
      // must actually engage), exactly like the CUDA_GRAPHS path below.
      const char* backendError =
          LaunchContext::defaultContext()->errorReference()->errorMessage();
      std::string backendErrorDetail;
      if (backendError != nullptr && backendError[0] != '\0') {
        backendErrorDetail = backendError;
      } else {
        backendErrorDetail =
            "graph backend returned " + std::string(dsp::dspStatusName(status)) + " (" +
            std::to_string(static_cast<int>(status)) +
            ") without native failure detail (phase=" +
            std::string(segment.exec.segPhase.displayName()) +
            ", outcome=" + segmentExecOutcomeName(segment.exec.outcome) +
            ", executionCount=" + std::to_string(segment.exec.executionCount) +
            ", replayHandle=" + std::to_string(segment.exec.replayHandle != nullptr ? 1 : 0) +
            ", compositeHandles=" + std::to_string(hasCompositeHandles(segment) ? 1 : 0) +
            ", compilationFailed=" + std::to_string(segment.exec.compilationFailed ? 1 : 0) + ")";
      }
      SegmentLifecycle::markFailed(segment.exec, "gpu_backend_exec_failed", segment.def.startSlot, segment.def.endSlot);
      DSP_THROW_SEG(COMPILE, segment.def.startSlot,
                    "%s [NativeDSP graph backend=%s seg[%d-%d] exec=%d returned %s (%d)]",
                    backendErrorDetail.c_str(),
                    segment.resolvedGraphBackend != nullptr
                        ? segment.resolvedGraphBackend->name()
                        : "<unresolved>",
                    segment.def.startSlot, segment.def.endSlot, executeCount_,
                    dsp::dspStatusName(status), static_cast<int>(status));
    }

    case SelectedBackend::DEVICE_REPLAY: {
      auto status = executeSegmentWithGraph(segment, externalInputs, numExternalInputs, stream);
      if (status == Status::MAYBE && !segment.exec.captureRehomePending &&
          segment.exec.captureRehomeSourceDevice >= 0 &&
          segment.exec.captureRehomeTargetDevice >= 0) {
        // This is a typed outer-loop request, not an execution success or a
        // reason to run slot-by-slot. phaseReplay owns device/stream rebinding.
        DSP_DIAG(MULTI_DEVICE,
                 "CUDA graph capture requested outer rehome for seg[%d-%d] "
                 "runtimeDevice=%d->%d",
                 segment.def.startSlot, segment.def.endSlot,
                 segment.exec.captureRehomeSourceDevice,
                 segment.exec.captureRehomeTargetDevice);
        return status;
      }
      if (status == Status::BAD_PARAMS) {
        // ADR-0145 runtime-guard rejection of this call's operands: do not poison the compiled segment.
        return status;
      }
      if (status != Status::OK) {
        // A genuine capture OOM is deferred by executeSegmentWithGraph only
        // before a rehome transaction starts. Rehome must either commit or fail.
        if (segment.exec.segPhase.oomRetryPending &&
            !segment.exec.captureRehomePending) {
          // The aborted capture only RECORDED ops into the stream-capture graph
          // (endCapture + sticky-error clear already ran inside
          // executeSegmentWithGraph); it never executed them, so outputSlots_
          // still hold whatever they held before this attempt (stale, or
          // uninitialized on a first invocation). Returning Status::OK here
          // without running anything used to hand the caller those stale
          // outputs. Deliver this invocation correctly by running it natively,
          // exactly like the capture-headroom refusal path does in
          // executeSegmentWithGraph (NativeDynamicShapePlan_cudagraph.cu) —
          // executeSegmentSlotBySlot() bumps executionCount itself, so no
          // separate dspSegIncrementExecCount() call is needed here.
          DSP_DIAG(MEMORY,
                   "CUDA graph capture OOM deferred for seg[%d-%d]; "
                   "retry=%d/%d after exec=%d — delivering this invocation via "
                   "slot-by-slot execution so outputs are correct",
                   segment.def.startSlot, segment.def.endSlot,
                   segment.exec.captureOomRetries,
                   GraphSegment::maxOomRetries(),
                   segment.exec.captureRetryAfterExec);
          SyncOverride deferredCaptureOomSync(*this, "capture_oom_deferred_sbs");
          return executeSegmentSlotBySlot(segment, externalInputs, numExternalInputs, stream);
        }

        // A rehome capture failure is returned to phaseReplay so it can clean
        // target staging and restore the original placement. Never fall back.
        if (segment.exec.captureRehomePending) {
          if (!segment.exec.segPhase.isFailed()) {
            SegmentLifecycle::markFailed(segment.exec,
                                         "cuda_graph_rehome_capture_failed",
                                         segment.def.startSlot,
                                         segment.def.endSlot);
          }
          return status;
        }

        // Non-OOM capture failures are terminal and must retain their original
        // lifecycle/diagnostic classification. Do not fall back to slot-by-slot.
        if (!segment.exec.segPhase.isFailed()) {
          SegmentLifecycle::markFailed(segment.exec,
                                       "cuda_graph_capture_failed",
                                       segment.def.startSlot,
                                       segment.def.endSlot);
        }
        auto* errorReference =
            LaunchContext::defaultContext()->errorReference();
        const char* captureError = errorReference->errorMessage();
        std::string captureDetail =
            captureError != nullptr && captureError[0] != '\0'
                ? std::string(captureError)
                : std::string("CUDA graph capture returned without native failure detail");
        DSP_THROW_SEG(COMPILE, segment.def.startSlot,
                      "%s [CUDA graph seg[%d-%d] returned %s (%d)]",
                      captureDetail.c_str(), segment.def.startSlot,
                      segment.def.endSlot, dsp::dspStatusName(status),
                      static_cast<int>(status));
      }

      // executeSegmentWithGraph can also return OK while an OOM retry remains
      // scheduled (the retry interval has not fired yet). Preserve that phase;
      // the normal success path must not overwrite OOM_DEFERRED with COMPILED.
      if (segment.exec.segPhase.oomRetryPending) {
        return Status::OK;
      }

      usedGraph = (segment.exec.replayHandle != nullptr && segment.exec.replayHandle->isReady() && !segment.exec.compilationFailed);
      if (usedGraph) {
        DSP_SET_SEG_PHASE(segment, ExecutionPhase::REPLAYING, "cuda_graph_replay_ready");
      } else if (segment.exec.executionCount <= 1) {
        DSP_SET_SEG_PHASE(segment, ExecutionPhase::COMPILING, "cuda_graph_first_exec");
      } else {
        DSP_SET_SEG_PHASE(segment, ExecutionPhase::COMPILED, "cuda_graph_compiled_no_replay");
      }
      return Status::OK;
    }

    case SelectedBackend::SLOT_BY_SLOT:
      DSP_SET_SEG_PHASE(segment, ExecutionPhase::SLOT_BY_SLOT, "backend_slot_by_slot");
      return executeSegmentSlotBySlot(segment, externalInputs, numExternalInputs, stream);

    default:
      DSP_THROW_SEG(EXECUTE, segment.def.startSlot,
                    "NativeDSP::execute: seg[%d-%d] unknown selectedBackend=%d",
                    segment.def.startSlot, segment.def.endSlot,
                    static_cast<int>(segment.def.selectedBackend));
  }
}

// ===============================================================================
// Platform dispatch: Post-segment error check
// ===============================================================================

Status NativeDynamicShapePlan::platformCheckPostSegment(GraphSegment& segment) {
  auto lastErr = cudaGetLastError();
  if (lastErr != cudaSuccess) {
    DSP_THROW_CUDA(EXECUTE, lastErr,
                   "CUDA error after segment [%d-%d] (execCount=%d shapesFrozen=%d): %d",
                   segment.def.startSlot, segment.def.endSlot,
                   executeCount_, static_cast<int>(planLifecycle_.isShapesFrozen()),
                   static_cast<int>(lastErr));
  }
  return Status::OK;
}

// ===============================================================================
// Platform dispatch: Graph-baked address pin/unpin
// ===============================================================================

void NativeDynamicShapePlan::platformPinGraphBakedAddress(void* ptr, int deviceId) {
  memory::CudaMemoryPool::getInstance().pinGraphBakedAddress(ptr, deviceId);
}

void NativeDynamicShapePlan::watchSealCandidates(GraphSegment& seg, NDArray** externalArrays, int numExt,
                                                 memory::CaptureFreeWindow& window) {
  std::vector<std::uintptr_t> candidates;
  pinSegmentGraphBakedSlots(seg, externalArrays, numExt, /*pinOwnedOutputs=*/true, &candidates);
  const std::size_t collected = candidates.size();
  window.watch(std::move(candidates));  // strong guarantee: a throw leaves the window unregistered
  DSP_DIAG(MEMORY, "SEAL_WINDOW_OPEN: seg[%d-%d] candidates=%zu", seg.def.startSlot, seg.def.endSlot, collected);
}

bool NativeDynamicShapePlan::checkSealWindow(GraphSegment& seg, memory::CaptureFreeWindow& window, const char* stage,
                                             std::string& detail) {
  // Deterministic one-shot injection for ND4J_DSP_STAGING_FAULT=seal_window_free. At the first
  // "pre_pin" check of the process it allocates a pool block, adds it to the watch set through the SAME window.watch()
  // route the real candidates take, and releases it through the production CudaMemoryPool::free() — i.e. "a to-be-pinned
  // address was freed between endCapture and the seal" without touching any plan-owned buffer (so no double free).
  // The block is a direct allocation so it never lands in a capture workspace (free() would no-op there by design).
  // getenv is read once per process (function-local static), so this costs nothing per call when the fault is unset.
  static const char* const injectedFault = std::getenv("ND4J_DSP_STAGING_FAULT");
  static std::atomic<bool> injectedFired{false};
  if (injectedFault != nullptr && std::strcmp(injectedFault, "seal_window_free") == 0 &&
      std::strcmp(stage, "pre_pin") == 0 && !injectedFired.exchange(true, std::memory_order_relaxed)) {
    const int device = AffinityManager::currentDeviceId();
    auto& pool = memory::CudaMemoryPool::getInstance();
    void* synthetic = pool.allocateDirect(256, device);
    if (synthetic == nullptr) {
      THROW_EXCEPTION("seal_window_free: injected fault could not allocate its watched block");
    }
    window.watch(std::vector<std::uintptr_t>{reinterpret_cast<std::uintptr_t>(synthetic)});
    DSP_DIAG(MEMORY, "seal_window_free: injected one-shot release of watched ptr=%p seg[%d-%d]", synthetic,
             seg.def.startSlot, seg.def.endSlot);
    pool.free(synthetic, device, nullptr);
  }

  const std::size_t released = window.releasedCount();
  if (released == 0) return true;

  void* shown[4] = {nullptr, nullptr, nullptr, nullptr};
  const std::size_t copied = window.copyReleased(shown, 4);
  char text[480];
  std::snprintf(text, sizeof(text),
                "seal window: %zu graph-baked address(es) were released between endCapture and the seal of seg[%d-%d] "
                "(stage=%s, first=%p%s%p); the captured graph would read storage its owner gave up, so the seal fails closed "
                "(no recapture, no fallback)",
                released, seg.def.startSlot, seg.def.endSlot, stage, copied > 0 ? shown[0] : nullptr,
                copied > 1 ? ", second=" : "", copied > 1 ? shown[1] : nullptr);
  detail.assign(text);
  DSP_DIAG(MEMORY, "SEAL_WINDOW_VIOLATION: %s", text);
  // Detection ONLY: no lifecycle write here. Order stays detect -> flavor teardown (abortCapture -> cleanupSegmentForRebuild) -> failSealWindow so the
  // throw is last and the plan failure is recorded once. The order is NOT what preserves FAILED:
  // SegmentLifecycle::resetForResourceRelease keeps a FAILED segment FAILED, so even a cleanup that runs after
  // markFailed (the guard destructor during unwinding) cannot turn it back into NEEDS_WARMUP and let the next execute recapture.
  return false;
}

void NativeDynamicShapePlan::failSealWindow(GraphSegment& seg, const std::string& detail) {
  // R1: the fault is counted FIRST, always-on (no diagnostics needed, no allocation, no sync), before anything below can throw.
  memory::recordDspFault(memory::DspFaultKind::SEAL_WINDOW, "seal_baked_address_released");
  SegmentLifecycle::markFailed(seg.exec, "seal_baked_address_released", seg.def.startSlot, seg.def.endSlot);
  recordPlanFailureIfMissing(Status::KERNEL_FAILURE, detail);
  THROW_EXCEPTION(detail.c_str());
}

void NativeDynamicShapePlan::platformFlushGraphBakedPins(void* streamVoid) {
  if (graphPinnedAddrs_.empty()) return;
  cudaStream_t freeStream = (ownedStream_ != nullptr) ? *ownedStream_
                            : (streamVoid != nullptr ? static_cast<cudaStream_t>(streamVoid) : nullptr);
  DSP_DIAG(MEMORY, "platformFlushGraphBakedPins: flushing %d graph-baked pins stream=%p",
           (int)graphPinnedAddrs_.size(), (void*)freeStream);
  for (auto& pa : graphPinnedAddrs_) {
    memory::CudaMemoryPool::getInstance().unpinGraphBakedAddress(pa.ptr, pa.deviceId, freeStream);
  }
  graphPinnedAddrs_.clear();
}

// ===============================================================================
// Platform dispatch: Segment cleanup for rebuild
// ===============================================================================

void NativeDynamicShapePlan::platformCleanupSegmentForRebuild(GraphSegment& seg) {
  // Every rebuild path (re-capture, invalidation, failed capture) runs here
  // before the segment's graphs are destroyed and re-baked. A drifted
  // in-place external's replayed writes still held only by a captured copy
  // are published to the live buffer first; a capture that re-bakes the live
  // address would otherwise leave them unidentifiable. Ordered on the
  // execution stream, no host wait. Failures are surfaced, never dropped.
  if (!pendingReboundWritebacks_.empty()) {
    const std::string publishError = publishDirtyReboundWritebacksBeforeCapture(
        reinterpret_cast<cudaStream_t>(dspGetExecutionStream()), "segment rebuild");
    if (!publishError.empty()) {
      DSP_DIAG(MEMORY, "platformCleanupSegmentForRebuild: seg[%d-%d] %s",
               seg.def.startSlot, seg.def.endSlot, publishError.c_str());
      safeSetErrorContext(1, ("CUDA segment rebuild: " + publishError).c_str());
    }
  }
#if HAVE_TRITON
  // Completion, not the preallocation-ready event, owns the final pinned-source
  // read and alias copyback. Retire it before graph/cache resource destruction.
  TritonGraphBackend::getInstance().awaitArgumentSubmissionsForRetirement(seg);
#endif
  // Merged capture transfers all pinned/module ownership to handle 0 even when
  // later group graphs reference those resources. Destroy every graph first.
  destroySegmentReplayGraphs(seg);
  // Compiled state keyed on this live GraphSegment (Triton runtime state; NVRTC/PTX modules for the
  // pre-rebuild shapeKey, orphaned the instant the rebuild commits a new compiledShapeKey) is evicted
  // before resegmentation destroys the object and permits address reuse.
  invalidateBackendCachesForSegments({&seg});
  DSP_DIAG_SEG(GRAPH_REPLAY, seg.def.startSlot,
               "platformCleanupSegmentForRebuild: seg[%d-%d] hasReplay=%d compositeHandles=%d",
               seg.def.startSlot, seg.def.endSlot, seg.exec.replayHandle ? 1 : 0,
               static_cast<int>(seg.exec.compositeReplaySchedule.compositeReplayHandles.size()));
  // Clear monolithic replay handle
  if (seg.exec.replayHandle) {
    if (seg.exec.replayHandle->getWorkspacePtr() != nullptr) {
      seg.exec.replayHandle->releaseWorkspace(nullptr, seg.def.startSlot);
    }
    seg.exec.replayHandle->freeHostPointers();
    seg.exec.replayHandle->clearExternalAddresses();
    seg.exec.replayHandle.reset();
    SegmentLifecycle::resetForResourceRelease(seg.exec);
  }
  // Clear merged replay handles (island-merged capture groups)
  for (auto& h : seg.exec.compositeReplaySchedule.mergedReplayHandles) {
    if (h) {
      if (h->getWorkspacePtr() != nullptr) {
        h->releaseWorkspace(nullptr, seg.def.startSlot);
      }
      h->freeHostPointers();
      h->clearExternalAddresses();
      h.reset();
    }
  }
  seg.exec.compositeReplaySchedule.mergedReplayHandles.clear();
  // Clear merged group tags on schedule units, then discard the units entirely so
  // that buildCompositeReplaySchedule() is forced to rebuild them after the next
  // recompile.  Without this, the lazy guard
  //   if (seg.exec.compositeReplaySchedule.units.empty() && ctx.tritonBackend != nullptr)
  // never fires when a plan is invalidated+recompiled with different Triton settings,
  // leaving stale island/gap boundaries that cause COMPOSITE_CAPTURE_FAILED.
  for (auto& u : seg.exec.compositeReplaySchedule.units) {
    u.mergedGroupId = -1;
    u.isMergedLeader = false;
  }
  seg.exec.compositeReplaySchedule.units.clear();
  // Clear composite (per-island) replay handles
  for (auto& h : seg.exec.compositeReplaySchedule.compositeReplayHandles) {
    if (h) {
      if (h->getWorkspacePtr() != nullptr) {
        h->releaseWorkspace(nullptr, seg.def.startSlot);
      }
      h->freeHostPointers();
      h->clearExternalAddresses();
      h.reset();
    }
  }
  seg.exec.compositeReplaySchedule.compositeReplayHandles.clear();
  seg.exec.gapOpsCapturedInGraph = false;
  seg.exec.markArgsStale();
  seg.resetGraphBackend();

  // Release graph-baked address pins for the segment being invalidated - but ONLY the
  // plan-owned intermediates (externalOwned=false). Their now-dead graph will not read them,
  // so unpinning (and any deferred free) here is safe. KEEP externally-owned pins (a
  // SOURCE_VARIABLE weight or a view over one): a later exec in the SAME execute() can still
  // read that buffer after a weight rebind, and if a user close() already set freeRequested,
  // unpinning here would issue cudaFreeAsync MID-execute and dangle the matmul's weight input
  // -> err700 illegal access. Externally-owned pins are flushed at plan teardown
  // (releaseGpuIntermediates -> platformFlushGraphBakedPins), after the owned stream is synced
  // and no exec can read the buffer. graphPinnedAddrs_ entries carry segStartSlot + externalOwned.
  if (!graphPinnedAddrs_.empty()) {
    cudaStream_t freeStream = (ownedStream_ != nullptr) ? *ownedStream_ : nullptr;
    int toFlush = 0, deferredExt = 0;
    std::vector<GraphPinnedAddr> remaining;
    for (auto& pa : graphPinnedAddrs_) {
      if (pa.segStartSlot == seg.def.startSlot && !pa.externalOwned) {
        memory::CudaMemoryPool::getInstance().unpinGraphBakedAddress(pa.ptr, pa.deviceId, freeStream);
        toFlush++;
      } else {
        if (pa.segStartSlot == seg.def.startSlot) deferredExt++;
        remaining.push_back(pa);
      }
    }
    graphPinnedAddrs_ = std::move(remaining);
    DSP_DIAG(MEMORY, "platformCleanupSegmentForRebuild: released %d intermediate pins for seg[%d-%d], "
             "deferred %d external-owned to teardown, %d total remaining",
             toFlush, seg.def.startSlot, seg.def.endSlot, deferredExt, (int)graphPinnedAddrs_.size());
  }
}

// ===============================================================================
// Platform dispatch: Plan resource cleanup (destructor)
// ===============================================================================

extern void dspBumpPlacementEpoch();

void NativeDynamicShapePlan::platformFreePlanResources() {
  DSP_DIAG(MEMORY, "platformFreePlanResources: segments=%d slots=%d outputs=%d",
           (int)segments_.size(), numSlots_, totalOutputSlots_);

  // This teardown frees the plan's constant DataBuffers and slot arrays; their
  // heap addresses will be reused. Invalidate every thread's cast-cache
  // skip-assign guards and pointer-keyed placement/addr/fixup caches so a
  // successor plan at a recycled address cannot silently reuse THIS plan's
  // cached state.
  MmulHelper::bumpCastCacheEpoch();
  dspBumpPlacementEpoch();

  // Drain any pending GPU work on the plan's owned stream BEFORE destroying
  // any resources.  Without this, in-flight kernels or CUDA graph replays
  // may still reference buffers, streams, or graph handles that are about
  // to be freed - producing SIGSEGV (use-after-free) or "invalid resource
  // handle" errors.  This is the root fix for Pattern B crashes where
  // executeDynamicShapePlan faults on a stale cudaStream_t.
  if (ownedStream_ != nullptr) {
    cudaError_t syncErr = cudaStreamSynchronize(*ownedStream_);
    if (syncErr != cudaSuccess) {
      // Stream sync can fail if the CUDA context is already destroyed
      // (e.g., during JVM shutdown) or if a prior async kernel error is
      // pending.  Clear the sticky error and continue with teardown -
      // we still need to null out pointers to prevent double-free.
      // Without clearing it, the sticky error propagates to the
      // next plan's cudaStreamBeginCapture -> cascade failure -> SIGABRT.
      DebugHelper::clearExpectedCudaErrorNoexcept(syncErr, "platformFreePlanResources: cudaStreamSynchronize failed");
      DSP_DIAG(MEMORY, "platformFreePlanResources: cudaStreamSynchronize failed: %s (cleared, continuing teardown)",
               cudaGetErrorString(syncErr));
    }
  }

  // Close any segment frame this plan left open on this thread, then drain and destroy
  // its per-device segment streams before any scratch they may still read is released.
  for (size_t end = segmentFrameEnd(this); end > 0; end = segmentFrameEnd(this))
    unwindSegmentDeviceFrames(end - 1);
  {
    int teardownDevice = -1;
    cudaGetDevice(&teardownDevice);
    for (int device = 0; device < kMaxSegmentDevices; device++) {
      if (segmentDeviceStreams_[device] == nullptr && segmentDeviceEvents_[device] == nullptr) continue;
      cudaSetDevice(device);
      if (segmentDeviceStreams_[device] != nullptr) {
        const cudaError_t syncErr = cudaStreamSynchronize(segmentDeviceStreams_[device]);
        if (syncErr != cudaSuccess) {
          DebugHelper::clearExpectedCudaErrorNoexcept(syncErr, "platformFreePlanResources: segment stream sync failed");
          DSP_DIAG(MEMORY, "platformFreePlanResources: segment stream device=%d sync failed: %s "
                   "(cleared, continuing teardown)", device, cudaGetErrorString(syncErr));
        }
        memory::CudaMemoryPool::getInstance().removeDirtyStream(device, segmentDeviceStreams_[device]);
        cudaStreamDestroy(segmentDeviceStreams_[device]);
        segmentDeviceStreams_[device] = nullptr;
      }
      if (segmentDeviceEvents_[device] != nullptr) {
        cudaEventDestroy(segmentDeviceEvents_[device]);
        segmentDeviceEvents_[device] = nullptr;
      }
    }
    // The kernel status events created at plan exits, each on its own device.
    for (size_t device = 0; device < kernelStatusEvents_.size(); device++) {
      if (kernelStatusEvents_[device] == nullptr) continue;
      cudaSetDevice(static_cast<int>(device));
      cudaEventDestroy(kernelStatusEvents_[device]);
      kernelStatusEvents_[device] = nullptr;
    }
    if (teardownDevice >= 0) cudaSetDevice(teardownDevice);
  }

  // Release only this plan's named attention scratch after its stream is drained
  // and before destroying the stream that identifies the ownership scope.
  if (ownedStream_ != nullptr) {
    AttentionWorkspace::getInstance()->clearScope(static_cast<void*>(*ownedStream_));
  }

  // Free plan-owned CUDA stream
  if (ownedStream_ != nullptr) {
    DSP_DIAG(MEMORY, "platformFreePlanResources: destroying plan-owned stream=%p",
             static_cast<void*>(*ownedStream_));
    int currentDevice = -1;
    cudaGetDevice(&currentDevice);
    const bool switchedDevice = ownedStreamDeviceId_ >= 0 &&
        currentDevice >= 0 && ownedStreamDeviceId_ != currentDevice;
    if (switchedDevice) cudaSetDevice(ownedStreamDeviceId_);
    if (ownedStreamDeviceId_ >= 0) {
      memory::CudaMemoryPool::getInstance().removeDirtyStream(
          ownedStreamDeviceId_, *ownedStream_);
    }
    cudaStreamDestroy(*ownedStream_);
    if (switchedDevice) cudaSetDevice(currentDevice);
    delete ownedStream_;
    ownedStream_ = nullptr;
    ownedStreamDeviceId_ = -1;
  }

  // Free sync-free buffer fingerprint ring (BUF_FP_RING instrumentation).
  if (d_fpRing_ != nullptr) { cudaFree(d_fpRing_); d_fpRing_ = nullptr; }
  if (h_fpRing_ != nullptr) { delete[] h_fpRing_; h_fpRing_ = nullptr; }
  fpRingEnabled_ = false; fpRingDrained_ = false;

  // Free CUDA event used for cross-stream sync (on the device it was created on).
  // Handle-value representation: executionCompleteEvent_ holds the cudaEvent_t handle directly
  // (matches dspCreateEvent and the steady-state path), NOT a pointer to a heap-allocated handle.
  // Previously this deref'd the void* as a cudaEvent_t* and delete'd it; when the steady-state
  // path created the event via dspCreateEvent (handle-value) that deref read garbage and
  // cudaEventDestroy segfaulted (TestNativeDecodeLoopRegression crash).
  if (executionCompleteEvent_ != nullptr) {
    cudaEvent_t evt = reinterpret_cast<cudaEvent_t>(executionCompleteEvent_);
    if (executionCompleteEventDeviceId_ >= 0) {
      int savedDev;
      cudaGetDevice(&savedDev);
      if (savedDev != executionCompleteEventDeviceId_) {
        cudaSetDevice(executionCompleteEventDeviceId_);
        cudaEventDestroy(evt);
        cudaSetDevice(savedDev);
      } else {
        cudaEventDestroy(evt);
      }
    } else {
      cudaEventDestroy(evt);
    }
    executionCompleteEvent_ = nullptr;
    executionCompleteEventDeviceId_ = -1;
  }

  // Free the reusable cross-stream sync event (WS-N4, same lifecycle).
  if (ownedCrossStreamEvent_ != nullptr) {
    cudaEvent_t xEvt = reinterpret_cast<cudaEvent_t>(ownedCrossStreamEvent_);
    if (ownedCrossStreamEventDeviceId_ >= 0) {
      int savedDev;
      cudaGetDevice(&savedDev);
      if (savedDev != ownedCrossStreamEventDeviceId_) {
        cudaSetDevice(ownedCrossStreamEventDeviceId_);
        cudaEventDestroy(xEvt);
        cudaSetDevice(savedDev);
      } else {
        cudaEventDestroy(xEvt);
      }
    } else {
      cudaEventDestroy(xEvt);
    }
    ownedCrossStreamEvent_ = nullptr;
    ownedCrossStreamEventDeviceId_ = -1;
  }

  // Free cached steady-state cross-stream event (created via dspCreateEvent -> handle-value).
  if (steadyStateCrossStreamEvent_ != nullptr) {
    sd::graph::dspDestroyEvent(steadyStateCrossStreamEvent_);
    steadyStateCrossStreamEvent_ = nullptr;
  }
  if (steadyStateExecCtx_ != nullptr) {
    delete static_cast<PlanExecutionContext*>(steadyStateExecCtx_);
    steadyStateExecCtx_ = nullptr;
  }

  // Destroy every graph before releasing compiled-cache ownership. Successful
  // merged captures aggregate captured modules and pinned sources on handle 0,
  // while later graph handles may still reference them.
  for (auto& seg : segments_) {
    destroySegmentReplayGraphs(seg);
  }

  // Always evict this plan's segment-keyed compiled state from the backend singletons (each compiled
  // CUmodule, arg-table device buffer, sync counter and global scratch allocation Triton holds;
  // NVRTC/PTX modules keyed by JitSegmentCacheKey's segment identity) before the segments are destroyed
  // and their addresses become reusable. Without this, sequential plan creation/destruction (a test
  // matrix running many configs, KernelSpecLaneRowParityTest's per-case plans) leaks GPU memory per
  // plan. The disk caches keep the compiled kernels, so reloading after eviction does not recompile.
  invalidateBackendCachesForSegments(segmentInstancesOf(segments_));

  // Flush all graph-baked address pins BEFORE destroying segment GPU resources.
  // Addresses pinned by writeOutputSlot are safe to release now because the
  // CUDA graphs that baked them are about to be destroyed below. Flushing here
  // (before replayHandle.reset()) ensures no graph can replay against the freed
  // addresses after unpinning.
  // NOTE: ownedStream_ was already destroyed above (cudaStreamDestroy + nullptr).
  // Use stream 0 (nullptr) for the deferred cudaFreeAsync - the pool will sync
  // it if needed during the next trimPool call.
  if (!graphPinnedAddrs_.empty()) {
    DSP_DIAG(MEMORY, "platformFreePlanResources: flushing %d graph-baked pins (stream 0)",
             (int)graphPinnedAddrs_.size());
    for (auto& pa : graphPinnedAddrs_) {
      memory::CudaMemoryPool::getInstance().unpinGraphBakedAddress(pa.ptr, pa.deviceId, nullptr);
    }
    graphPinnedAddrs_.clear();
  }

  // Graphs and compiled-cache ownership are already gone, but keep every replay
  // handle alive until the destructor has retired plan-owned DataBuffers. Handle
  // workspaces are registered capture arenas, and those DataBuffers may contain
  // interior pointers into them. platformFreeCaptureWorkspace() performs the
  // deferred workspace/host-pointer release after the array teardown boundary.
  for (auto& seg : segments_) {
    SegmentLifecycle::resetForResourceRelease(seg.exec);
    seg.exec.markArgsStale();
    seg.exec.gapOpsCapturedInGraph = false;
    seg.resetGraphBackend();
  }

  // Free pre-allocated cuBLAS workspace
  releaseCublasWorkspaces();
  // The thread's cuBLAS workspace pointer is not reset here: the execute() scope owns it (PlanExecutionContext
  // restores the value it displaced), and this teardown can run nested inside another plan's replay on the same
  // thread, where a reset would clear that live plan's workspace (INC-79a345ba443c).

  // Free this plan's per-segment cast scopes: only this plan's graphs baked
  // their device addresses. Other plans' scopes stay, because their graphs can
  // still replay (plan-cache ejection tears one plan down while others live).
  // Eviction is by plan identity only: the thread's default cast scope and Lt
  // algorithm cache belong to no plan (bumpCastCacheEpoch already makes
  // their pointer-keyed skip-assign guards invalid).
  MmulHelper::releaseCastCacheScopes(this);

  // The teardown invariants (INC-79a345ba443c; rulings D2, D3). Nothing else here touches thread-local DSP state:
  // each owner restores what it set. A destructor cannot throw, so a violation is RECORDED (TeardownFault: always-on
  // counter + DSP_DIAG at record time) and surfaces at the next JNI/C-API boundary (platformEndExecution and the
  // NativeOps_dsp entry points). No sync, no CUDA call.
  //   (1) capture owner: this plan must not be destroyed while ANOTHER plan owns the live capture scope on this thread.
  //       Predicate is `owner != nullptr && owner != this` (null means no owner-tagged scope is live).
  //   (2) replay owner: this plan must not be destroyed while it IS the plan whose execution scope is open on this
  //       thread (DspReplayOwner). Destroying a DIFFERENT plan under an outer replay is legitimate and is NOT a
  //       fault: that is performReplayVerify's reference plan.
  {
    const void* captureOwner = CaptureStateGuard::liveOwner();
    if (captureOwner != nullptr && captureOwner != static_cast<const void*>(this)) {
      char detail[256];
      std::snprintf(detail, sizeof(detail),
                    "plan %p was destroyed while plan %p owns the live capture scope on this thread",
                    static_cast<const void*>(this), captureOwner);
      TeardownFault::record(this, detail);
      safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), detail);
    }
    if (TeardownFault::recordIfReplayOwner(this)) {
      safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE),
                          "plan was torn down while it is the replay owner of this thread");
    }
  }

  // Free batch D2D resources
  freeBatchD2DResources();

  // Free batched GEMM resources
  freeBatchedGemmResources();

  // Reclaim stream-ordered frees at the plan lifetime boundary. Plan teardown
  // has already destroyed every graph and released every plan-owned workspace,
  // so synchronizing dirty free streams here cannot race a live replay. This
  // also drains the dedicated allocateDirect() stream; without this call, its
  // cudaFreeAsync operations remain pending until an allocation failure and a
  // sequence of short-lived plans can exhaust the process-wide CUDA pool.
  // This is the plan's teardown path: it must never throw (it can run during
  // JVM shutdown, see the cudaStreamSynchronize handling above), so a pending
  // error here - accumulated across many prior, individually-handled teardown
  // steps rather than one specific checked call - is reported (not silently
  // dropped) and then cleared rather than failed closed.
  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
      "platformFreePlanResources: pending CUDA error before pool trim");
  int trimDevice = -1;
  const cudaError_t trimDevErr = cudaGetDevice(&trimDevice);
  if (trimDevErr == cudaSuccess) {
    memory::CudaMemoryPool::getInstance().trimPool(trimDevice);
  } else {
    DebugHelper::clearExpectedCudaErrorNoexcept(trimDevErr, "platformFreePlanResources: cudaGetDevice before trim failed");
  }

  // Clear any sticky CUDA errors accumulated during teardown.
  // Without this, the next plan on this thread inherits the error -
  // cudaStreamBeginCapture fails immediately with the stale error,
  // the capture abort path can't recover, and the process gets SIGABRT.
  // Same teardown-must-not-throw rationale as above: report, then clear.
  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
      "platformFreePlanResources: pending CUDA error at teardown exit");
}

// ===============================================================================
// Platform dispatch: Statistics
// ===============================================================================

int NativeDynamicShapePlan::platformCountCapturedGraphSegments() const {
  int count = 0;
  for (const auto& seg : segments_) {
    // Check monolithic replay handle (raw CUDA graph capture)
    if (seg.exec.replayHandle && seg.exec.replayHandle->isReady()) {
      count++;
      continue;
    }
#if HAVE_TRITON
    // Check composite replay handles (per-island Triton capture)
    if (hasCompositeHandles(seg)) {
      count++;
    }
#endif
  }
  return count;
}

void NativeDynamicShapePlan::platformFreeCaptureWorkspace() {
  // All plan-owned DataBuffers have been retired before this deferred boundary,
  // so it is now safe to unregister and release handle-owned capture arenas.
  // Keep this after compiled-cache invalidation: captured pinned host sources and
  // modules may also be referenced by the Triton singleton until then.
  std::unordered_set<int> releasedWorkspaceDevices;
  for (auto& seg : segments_) {
    auto releaseHandle = [&](auto& handle) {
      if (handle == nullptr) return;
      int currentDevice = -1;
      cudaGetDevice(&currentDevice);
      const int handleDevice = handle->getDeviceId();
      const bool switchedDevice = handleDevice >= 0 && currentDevice >= 0 &&
          handleDevice != currentDevice;
      if (switchedDevice) cudaSetDevice(handleDevice);
      if (handle->getWorkspacePtr() != nullptr) {
        const int workspaceDevice = handleDevice;
        if (workspaceDevice >= 0) releasedWorkspaceDevices.insert(workspaceDevice);
        handle->releaseWorkspace(nullptr, seg.def.startSlot);
      }
      handle->freeHostPointers();
      handle->clearExternalAddresses();
      handle.reset();
      if (switchedDevice) cudaSetDevice(currentDevice);
    };
    releaseHandle(seg.exec.replayHandle);
    for (auto& handle :
         seg.exec.compositeReplaySchedule.mergedReplayHandles) {
      releaseHandle(handle);
    }
    for (auto& handle :
         seg.exec.compositeReplaySchedule.compositeReplayHandles) {
      releaseHandle(handle);
    }
    seg.exec.compositeReplaySchedule.mergedReplayHandles.clear();
    seg.exec.compositeReplaySchedule.compositeReplayHandles.clear();
    seg.exec.compositeReplaySchedule.units.clear();
  }

  // Handles borrow per-device plan arenas. Retire each allocation on its
  // owning GPU only after every borrowing handle above has been cleared.
  for (const auto& entry : captureWorkspacesByDevice_) {
    if (entry.second.first == nullptr) continue;
    auto& pool = memory::CudaMemoryPool::getInstance();
    releasedWorkspaceDevices.insert(entry.first);
    pool.unregisterCaptureWorkspace(entry.second.first);
    pool.free(entry.second.first, entry.first, nullptr);
    DSP_DIAG(MEMORY, "platformFreeCaptureWorkspace: released PLAN-OWNED capture workspace %zuMB on device %d",
             entry.second.second / (1024*1024), entry.first);
  }
  captureWorkspacesByDevice_.clear();
  sharedCaptureWorkspace_ = nullptr;
  sharedCaptureWorkspaceBytes_ = 0;
  sharedCaptureWorkspaceDevice_ = -1;

  // Release plan-owned pinned host capture arena slabs only after all replay
  // handles above have been retired and destroyed.
  dsp_host_arena::freePlanCaptureHostArena(this);

  // Workspace frees are stream ordered. Drain the pool's tracked free streams
  // and release newly unreserved pages at this ownership boundary so sequential
  // plan lifecycles cannot accumulate retired capture arenas.
  auto& pool = memory::CudaMemoryPool::getInstance();
  for (int device : releasedWorkspaceDevices) {
    pool.trimPool(device);
  }
}

void NativeDynamicShapePlan::platformMaybeSplitIfEnabled() {
  // Adaptive splitting removed - segments with shape instability simply recompile
  // via the shape key cache. No physical splitting needed.
}

// ===============================================================================
// CUDA Graph capture audit and validation
// ===============================================================================

// Capture ownership is per handle. A plan-global diagnostic snapshot cannot stand in
// for the merged/island artifacts owned by a different segment.
template <typename Visit>
static bool visitSegmentCaptureAudits(const GraphSegment& segment, Visit visit) {
  std::unordered_set<const ::sd::cuda::CudaGraphHandle*> seen;
  auto inspect = [&](GraphReplayHandle* handle) {
    auto* cuda = dynamic_cast<CudaGraphReplayHandle*>(handle);
    auto* native = cuda != nullptr ? cuda->getNativeHandle() : nullptr;
    // Composite sentinels and non-CUDA functional programs do not own CUDA graphs.
    if (native == nullptr || native->getGraph() == nullptr || !seen.insert(native).second) return;
    visit(*native);
  };
  inspect(segment.exec.replayHandle.get());
  for (const auto& handle : segment.exec.compositeReplaySchedule.mergedReplayHandles) inspect(handle.get());
  for (const auto& handle : segment.exec.compositeReplaySchedule.compositeReplayHandles) inspect(handle.get());
  return !seen.empty();
}

std::vector<::sd::cuda::CaptureAuditEntry> NativeDynamicShapePlan::getHostOnlyOps() const {
  std::vector<::sd::cuda::CaptureAuditEntry> result;
  std::unordered_set<int> reportedSteps;
  bool foundHandle = false;
  for (const auto& segment : segments_) {
    foundHandle |= visitSegmentCaptureAudits(segment, [&](const ::sd::cuda::CudaGraphHandle& handle) {
      for (const auto& entry : handle.getCaptureAudit()) {
        if (entry.isHostOnly() && reportedSteps.insert(entry.slotIndex).second) result.push_back(entry);
      }
    });
  }
  if (!foundHandle) {
    for (const auto& entry : lastCaptureAudit_) {
      if (entry.isHostOnly()) result.push_back(entry);
    }
  }
  return result;
}

void NativeDynamicShapePlan::printCaptureAudit() const {
  if (lastCaptureAudit_.empty()) {
    DSP_DIAG(SEGMENT, "NativeDynamicShapePlan: No capture audit data (no capture has occurred)");
    return;
  }

  DSP_DIAG(SEGMENT, "?==========================================================================?");
  DSP_DIAG(SEGMENT, "|           CUDA GRAPH CAPTURE AUDIT (per-op node count)                 |");
  DSP_DIAG(SEGMENT, "+==========================================================================?");
  DSP_DIAG(SEGMENT, "| Total ops in segment: %zu", lastCaptureAudit_.size());
  DSP_DIAG(SEGMENT, "+==========================================================================?");

  int hostOnlyCount = 0;
  int replayStableCount = 0;
  size_t totalNodes = 0;

  for (const auto& entry : lastCaptureAudit_) {
    totalNodes += entry.nodesContributed;
    if (entry.isHostOnly()) {
      hostOnlyCount++;
    } else if (entry.nodesContributed == 0) {
      replayStableCount++;
    }
  }

  DSP_DIAG(SEGMENT, "| TOP-10 OPS BY NODE COUNT:");
  std::vector<size_t> indices(lastCaptureAudit_.size());
  std::iota(indices.begin(), indices.end(), 0);
  std::sort(indices.begin(), indices.end(), [this](size_t a, size_t b) {
    return lastCaptureAudit_[a].nodesContributed > lastCaptureAudit_[b].nodesContributed;
  });
  int topN = std::min(static_cast<int>(indices.size()), 10);
  for (int i = 0; i < topN; i++) {
    const auto& entry = lastCaptureAudit_[indices[i]];
    DSP_DIAG(SEGMENT, "|  #%2d [slot %3d] %-25s  nodes: %3zu%s",
              i + 1, entry.slotIndex, entry.opName.c_str(), entry.nodesContributed,
              entry.isHostOnly() ? "  *** UNCOVERED HOST OUTPUT ***" :
                  entry.nodesContributed == 0 ? "  [REPLAY-STABLE OUTPUTS]" : "");
  }

  DSP_DIAG(SEGMENT, "+==========================================================================?");
  DSP_DIAG(SEGMENT, "| Total CUDA graph nodes: %zu from %zu ops",
            totalNodes, lastCaptureAudit_.size());
  DSP_DIAG(SEGMENT, "| Host-only ops: %d, replay-stable ops without nodes: %d, "
            "node-contributing ops: %zu",
            hostOnlyCount, replayStableCount,
            lastCaptureAudit_.size() - hostOnlyCount - replayStableCount);
  if (hostOnlyCount > 0) {
    DSP_DIAG(SEGMENT, "| *** WARNING: %d HOST-ONLY ops detected! ***", hostOnlyCount);
    DSP_DIAG(SEGMENT, "| Host-only ops do work during capture but NOT during replay.");
    DSP_DIAG(SEGMENT, "| Their outputs will be STALE on the 2nd+ graph execution.");
  } else {
    DSP_DIAG(SEGMENT, "| Every op contributed nodes or needs none on replay. Graph is complete.");
  }
  DSP_DIAG(SEGMENT, "+==========================================================================+");

  // Record summary into diagnostics
  DSP_DIAG(COMPILE, "capture audit: %zu nodes from %zu ops, %d host-only, %d replay-stable",
           totalNodes, lastCaptureAudit_.size(), hostOnlyCount, replayStableCount);
  if (hostOnlyCount > 0) {
    DSP_THROW(COMPILE, "%d host-only ops in captured graph - outputs stale on replay",
              hostOnlyCount);
  }
}

bool NativeDynamicShapePlan::validateCapturedGraph(int segmentIndex) const {
  if (segmentIndex < -1 || segmentIndex >= static_cast<int>(segments_.size())) return false;
  bool allOutputsCovered = true;
  for (int index = 0; index < static_cast<int>(segments_.size()); ++index) {
    if (segmentIndex >= 0 && index != segmentIndex) continue;
    visitSegmentCaptureAudits(segments_[index], [&](const ::sd::cuda::CudaGraphHandle& handle) {
      if (handle.validateCaptureAudit()) return;
      allOutputsCovered = false;
      if (!handle.hasCaptureAudit()) {
        DSP_DIAG_SEG(COMPILE, index, "CUDA GRAPH VALIDATION FAILURE: captured handle has no output coverage audit");
      }
      for (const auto& entry : handle.getCaptureAudit()) {
        if (entry.isHostOnly()) {
          DSP_DIAG_SLOT(COMPILE, entry.slotIndex, "CUDA GRAPH VALIDATION FAILURE: step %d (%s) has no captured writes "
                       "and no proven replay-stable output bindings",
                       entry.slotIndex, entry.opName.c_str());
        }
      }
    });
  }
  return allOutputsCovered;
}


// ===============================================================================
// Additional platform dispatch (extracted from NativeDynamicShapePlan.cpp)
// ===============================================================================

// Helper: log GPU memory state
static void logGpuMemState(const char* label) {
  size_t freeMem = 0, totalMem = 0;
  cudaMemGetInfo(&freeMem, &totalMem);
  size_t usedMem = totalMem - freeMem;

  int deviceId = 0;
  cudaGetDevice(&deviceId);

  size_t poolUsed = 0, poolReserved = 0;
  memory::CudaMemoryPool::getInstance().getStats(deviceId, poolUsed, poolReserved);

  DSP_DIAG(MEMORY,
      "[GPU-MEM %s] dev%d: used=%zu MB, free=%zu MB, total=%zu MB | "
      "pool: used=%llu MB, reserved=%llu MB, reclaimable=%llu MB",
      label, deviceId,
      usedMem / (1024*1024), freeMem / (1024*1024), totalMem / (1024*1024),
      poolUsed / (1024ULL*1024), poolReserved / (1024ULL*1024),
      (poolReserved - poolUsed) / (1024ULL*1024));
}

void* NativeDynamicShapePlan::platformBeginExecution(void* stream, bool frozen, int execCount) {
  const int fpInvocationStep = fpInvocationCount_.fetch_add(1, std::memory_order_relaxed);
  tl_activeMmulFpPlan = this;
  tl_activeMmulFpStep = fpInvocationStep;
  tl_activeMmulFpOrdinal = 0;
  if (fpLabels_[124].tag[0] == '\0') {
    snprintf(fpLabels_[124].tag, sizeof(fpLabels_[124].tag), "mmul.s13.a");
    fpLabels_[124].extIdx = -1;
    fpLabels_[124].groupIdx = -1;
    fpLabels_[124].whichAB = 0;
  }
  if (fpLabels_[125].tag[0] == '\0') {
    snprintf(fpLabels_[125].tag, sizeof(fpLabels_[125].tag), "mmul.s13.b");
    fpLabels_[125].extIdx = -1;
    fpLabels_[125].groupIdx = -1;
    fpLabels_[125].whichAB = 1;
  }
  if (fpLabels_[126].tag[0] == '\0') {
    snprintf(fpLabels_[126].tag, sizeof(fpLabels_[126].tag), "mmul.s13.c.pre");
    fpLabels_[126].extIdx = -1;
    fpLabels_[126].groupIdx = -1;
    fpLabels_[126].whichAB = 2;
  }
  if (fpLabels_[127].tag[0] == '\0') {
    snprintf(fpLabels_[127].tag, sizeof(fpLabels_[127].tag), "mmul.s13.c.post");
    fpLabels_[127].extIdx = -1;
    fpLabels_[127].groupIdx = -1;
    fpLabels_[127].whichAB = 2;
  }

  // Clear any sticky CUDA errors from a PREVIOUS, unrelated plan's teardown
  // (platformFreePlanResources) BEFORE creating the owned stream. Without
  // this, cudaStreamCreateWithFlags fails with the stale error, ownedStream_
  // stays null, ctx->dspStream inherits the Java caller's stale stream
  // pointer (from the destroyed previous plan), and cudaEventRecord in
  // platformEndExecution hits error 400 (invalid handle). There is no single
  // "expected" code here (platformFreePlanResources already reports and
  // clears its own errors individually, above, before this plan ever runs),
  // so this is a visibility upgrade only: log whatever is found, then clear -
  // failing THIS unrelated plan closed for a PRIOR plan's already-handled
  // teardown residue would reintroduce exactly the cascade this code exists
  // to prevent.
  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
      "platformBeginExecution: pending CUDA error from a prior plan's teardown");

  // A top-level DSP execute must not preserve a stale tl_dspExecutionStream
  // from an earlier plan. DspStreamGuard restores the previous TLS value on
  // destruction; if that previous value points at a destroyed ownedStream_,
  // subsequent Java-side putScalar()/syncToDevice() calls can enqueue work on
  // the dead stream and the next first-execute warmup reads zero/stale inputs.
  // Active capture/replay scopes legitimately own the TLS, so only clear the
  // idle leak state before installing this plan's guard.
  if (tl_dspExecutionStream != nullptr && !tl_graphExecutionActive &&
      !tl_dspReplayActive && tl_graphCaptureStream == nullptr) {
    DSP_DIAG(EXECUTE,
             "platformBeginExecution: clearing stale tl_dspExecutionStream=%p before installing plan guard",
             tl_dspExecutionStream);
    tl_dspExecutionStream = nullptr;
  }

  // -- Lazy-create plan-owned CUDA stream ---------------------------------
  // Each plan gets its own stream so that CUDA graph captures (which
  // happen on this stream) don't conflict with Java-side syncToDevice()
  // calls on the shared default stream from other threads. The stream
  // is created once and reused for all subsequent executions.
  if (ownedStream_ == nullptr) {
    ownedStream_ = new cudaStream_t();
    int streamDevice = -1;
    cudaGetDevice(&streamDevice);
    auto err = cudaStreamCreateWithFlags(ownedStream_, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
      DSP_DIAG(EXECUTE, "platformBeginExecution: failed to create plan-owned stream: %s (%d)",
               cudaGetErrorString(err), static_cast<int>(err));
      DebugHelper::clearExpectedCudaError(err, "platformBeginExecution: cudaStreamCreateWithFlags failed");
      delete ownedStream_;
      ownedStream_ = nullptr;
      ownedStreamDeviceId_ = -1;
    } else {
      ownedStreamDeviceId_ = streamDevice;
      DSP_DIAG(EXECUTE, "platformBeginExecution: created plan-owned stream=%p",
               static_cast<void*>(*ownedStream_));
    }
  }
  // If caller passed the old default stream but we have our own, override it.
  // The Java executor caches the stream from getExecutionStream() - on the
  // first call it gets the default (ownedStream_ not yet created), but on
  // subsequent calls getExecutionStream() returns ownedStream_. We must also
  // override here for the first execution where the caller still holds
  // the old default stream pointer.
  if (ownedStream_ != nullptr) {
    stream = reinterpret_cast<void*>(ownedStream_);
  } else {
    // ownedStream_ creation failed above (e.g. a stale CUDA error tripped
    // cudaStreamCreateWithFlags). Do NOT fall through to dereferencing the
    // caller-passed `stream`: the Java executor CACHES that pointer across
    // executions (DynamicShapePlanExecutor.cachedExecStream). It can dangle -
    // pointing at a previously-destroyed ownedStream_ (platformFreePlanResources
    // does `delete ownedStream_`) or into a thread-local ContextBuffers that was
    // since released. Dereferencing it yields a dead stream, and every pool
    // alloc/free + kernel stream-sync then fails with CUDA 201
    // (cudaErrorDeviceUninitialized). Resolve the LIVE current-thread stream
    // instead - getCudaStream() always returns a stream valid for this thread.
    auto* liveStreamPtr = LaunchContext::defaultContext()->getCudaStream();
    stream = (liveStreamPtr != nullptr) ? reinterpret_cast<void*>(liveStreamPtr) : nullptr;
    DSP_DIAG(EXECUTE,
             "platformBeginExecution: ownedStream_ unavailable - using live thread-local "
             "stream=%p instead of caller-cached pointer (avoids stale-stream CUDA 201)",
             stream);
  }

  // A retained stream keeps its creation device even when native decode re-enters
  // this plan from another GPU. Bind that owner BEFORE capture accounting, event
  // creation and segment dispatch. The execution guard restores the caller device
  // at platformEndExecution; segment guards continue to bracket secondary GPUs.
  auto* ctx = new PlanExecutionContext();
  if (stream != nullptr) {
    const auto executionStream = *static_cast<cudaStream_t*>(stream);
    const int executionDevice = ownedStream_ != nullptr ? ownedStreamDeviceId_ : -1;
    ctx->streamGuard = static_cast<void*>(new DspStreamGuard(executionStream, executionDevice));
  }

  // Wait if another thread is capturing a CUDA graph on this device.
  // During capture, ANY CUDA operation on this device from another thread
  // (including cudaMemcpyAsync on the legacy stream) triggers error 906.
  //
  // TOCTOU fix: hold the mutex across the check-and-increment so no thread
  // can slip past the gate between reading g_captureActive and incrementing
  // g_execCount.  Without the mutex, a capturing thread could set
  // g_captureActive *after* we read it as false but *before* we increment
  // g_execCount - the capturing thread would then see g_execCount==0
  // and start capture while this thread is still executing.
  // Single cudaGetDevice for this function (WS-N4): the result is reused for
  // the capture-gate index, ctx->deviceId, and the owned event's device - the
  // device cannot change between these uses (no cudaSetDevice intervenes).
  int currentDev = 0;
  cudaGetDevice(&currentDev);
  {
    int dev = currentDev;
    if (dev < 0 || dev >= 16) dev = 0;
    {
      std::unique_lock<std::mutex> lk(g_captureMtx[dev]);
      g_captureCV[dev].wait(lk, [dev]{ return !g_captureActive[dev].load(std::memory_order_acquire); });
      g_execCount[dev].fetch_add(1, std::memory_order_acq_rel);
    }
  }

  // Safety reset: clear stale TLS from any prior crashed execution that
  // didn't reach platformEndExecution. Without this, a crash in config A
  // leaves tl_cublasLtDisabled=true, poisoning every subsequent config.
  if (tl_cublasLtDisabled) {
    tl_cublasLtDisabled = false;
    // Only a handle this thread already holds can carry the leaked mode; creating one here
    // would allocate device memory outside the pool just to reset it.
    auto* handlePtr = reinterpret_cast<cublasHandle_t*>(CublasHelper::getInstance().existingHandle());
    if (handlePtr != nullptr) {
      cublasSetMathMode(*handlePtr, zluda::cublasHandleMathMode(CUBLAS_DEFAULT_MATH));
    }
    // Leaked flag = a prior begin never reached its end; balance the
    // deterministic window as well (clamped at zero if already closed).
    CublasHelper::exitDeterministicWindow();
  }

  ctx->execCount = execCount;
  ctx->fpStep = fpInvocationStep;
  ctx->frozen = frozen;
  ctx->previousAttentionWorkspaceScope = AttentionWorkspace::getActiveScope();
  // Thread state this execution displaces; the finalizer / abandonEntry restore it (never a literal null), so an
  // execution nested in another plan's scope returns that plan's state intact (INC-79a345ba443c).
  ctx->prevCublasWorkspacePtr = tl_cublasWorkspacePtr;
  ctx->prevCublasWorkspaceSize = tl_cublasWorkspaceSize;

  // Capture the CUDA device for this execution. All events and streams
  // created during this execute() must be on this device. The DspStreamGuard
  // pins the device via cudaSetDevice and restores on destruction, so even
  // if an op temporarily switches devices, the guard's destructor restores.
  ctx->deviceId = currentDev;
  ctx->segmentDeviceFrameDepth = tl_segmentDeviceFrames.size();

  // Sync decisions use anySegmentNeedsWarmup() - the SINGLE source of truth
  // for whether segments need warmup after invalidateSegmentCaptures.
  bool segWarmup = anySegmentNeedsWarmup();
  ctx->needsFullSync = !frozen || execCount <= 1 || segWarmup;
  ctx->isFrozenSteadyState = frozen && execCount > 1 && !segWarmup;

  // Cross-stream sync event: plan-owned and reused across executions (WS-N4 -
  // was created + destroyed per execute, ~2 driver calls per decode token).
  // The event is only ever recorded once and waited once per execution, so a
  // reusable handle is equivalent; re-create on device change (mirrors
  // executionCompleteEvent_). platformEndExecution must NOT destroy it.
  ctx->crossStreamEvent =
      reusableCrossStreamEvent(ownedCrossStreamEvent_, ownedCrossStreamEventDeviceId_, currentDev);

  // Entry precedes execute()'s PlatformEndGuard. An entry step that fails must
  // release the state acquired here, including the capture reservation, before
  // it throws.
  auto abandonEntry = [&]() {
    AttentionWorkspace::setActiveScope(ctx->previousAttentionWorkspaceScope);
    if (ctx->gapStreamPinned) {
      tl_dspGapStream = reinterpret_cast<cudaStream_t>(ctx->prevGapStream);
      ctx->gapStreamPinned = false;
    }
    tl_cublasWorkspacePtr = ctx->prevCublasWorkspacePtr;
    tl_cublasWorkspaceSize = ctx->prevCublasWorkspaceSize;
    if (tl_activeMmulFpPlan == this) {
      tl_activeMmulFpPlan = nullptr;
      tl_activeMmulFpOrdinal = 0;
    }
    int dev = ctx->deviceId;
    delete static_cast<DspStreamGuard*>(ctx->streamGuard);
    delete ctx;
    if (dev < 0 || dev >= 16) dev = 0;
    if (g_execCount[dev].fetch_sub(1, std::memory_order_acq_rel) <= 1)
      g_captureCV[dev].notify_all();
  };

  // Resolve CUDA streams and set up DspStreamGuard RAII
  if (stream != nullptr) {
    cudaStream_t cudaStr = *static_cast<cudaStream_t*>(stream);
    ctx->dspStream = static_cast<void*>(cudaStr);

    // Capture the real ContextBuffers stream before installing plan-scoped
    // stream overrides. In particular, tl_dspGapStream is pinned to cudaStr
    // below and LaunchContext::getCudaStream() honors it; resolving afterward
    // aliases lcDefault to dspStream and makes the event skip Java-side async
    // producers such as recurrent-state assign().
    auto* lcStreamPtr = LaunchContext::defaultContext()->getCudaStream();
    ctx->lcDefaultStream = static_cast<void*>((lcStreamPtr != nullptr) ? *lcStreamPtr : nullptr);

    AttentionWorkspace::setActiveScope(ctx->dspStream);
    // The stream/device guard was installed before per-device setup above.
    // Do not replace it here: it owns restoration to the original caller GPU.

    // Pin the gap-stream override for the WHOLE plan execution, not just
    // compositeReplay. Without this, slot-by-slot warmup ops launch on the
    // ContextBuffers exec stream (LaunchContext::getCudaStream) while pool
    // allocations AND frees resolve to tl_dspExecutionStream - a two-stream
    // split with no ordering between them. An op temp freed on the (idle)
    // DSP stream executes immediately while the async GEMM reading it is
    // still in flight on the LC stream; at OOM pressure the failover trims
    // then release that block back to the driver (unmap) and the in-flight
    // kernel faults: error 700 poisons the context (bge [32x512] warmup OOM
    // cascade). Control run: CUDA_LAUNCH_BLOCKING=1 survives 507
    // failover events with zero 700s - the crash is purely this ordering.
    // Capture/composite phases layer their own ScopedDspGapStream on top and
    // restore to this value, so inner redirects are unaffected.
    // The pin belongs to this execution: PlanExecutionContext carries the displaced value and platformEndExecution's
    // finalizer (or abandonEntry) restores it.
    ctx->prevGapStream = reinterpret_cast<void*>(tl_dspGapStream);
    ctx->gapStreamPinned = true;
    tl_dspGapStream = cudaStr;

  }

  // Stream ordering: ensure all async CUDA operations from Java complete
  // before DSP execution begins.
  if (stream != nullptr) {
    // Check for prior CUDA errors before attempting sync
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
        "platformBeginExecution: prior CUDA error before sync");
    DSP_DIAG(EXECUTE, "platformBeginExecution: frozen=%d execCount=%d dspStream=%p lcDefault=%p",
             static_cast<int>(frozen), execCount,
             ctx->dspStream, ctx->lcDefaultStream);

    // Cross-stream sync: make the DSP stream wait for both the LC default
    // stream and CUDA stream 0 before starting execution.
    // Advances PreReplaySyncPhase to CROSS_STREAM_DONE so performPreReplaySync
    // (called later from dispatchSegment) skips the redundant cross-stream sync.
    {
      cudaEvent_t evt = reinterpret_cast<cudaEvent_t>(ctx->crossStreamEvent);
      cudaStream_t dspStr = reinterpret_cast<cudaStream_t>(ctx->dspStream);
      cudaStream_t lcStr  = reinterpret_cast<cudaStream_t>(ctx->lcDefaultStream);
      auto requireEntryOrdering = [&](cudaError_t error, const char* stage) {
        if (error == cudaSuccess) return;
        std::string detail = std::string("DSP entry cross-stream ordering failed: ") +
            stage + " cudaError=" + std::to_string(static_cast<int>(error)) +
            " (" + cudaGetErrorString(error) + ")";
        abandonEntry();
        THROW_EXCEPTION(detail.c_str());
      };
      // 1) LC default stream -> DSP stream
      if (lcStr != nullptr && lcStr != dspStr) {
        const char* fault = std::getenv("ND4J_DSP_STAGING_FAULT");
        const bool inject = fault != nullptr && std::strcmp(fault, "cross_stream") == 0;
        requireEntryOrdering(inject ? cudaErrorUnknown : cudaEventRecord(evt, lcStr),
                             inject ? "cross_stream_injected" : "lc_event_record");
        requireEntryOrdering(cudaStreamWaitEvent(dspStr, evt, 0), "lc_event_wait");
      }
      // 2) CUDA stream 0 -> DSP stream (cuBLAS default handle, misc)
      requireEntryOrdering(cudaEventRecord(evt, nullptr), "default_event_record");
      requireEntryOrdering(cudaStreamWaitEvent(dspStr, evt, 0), "default_event_wait");
      ctx->recordEventSync();  // Track: cross-stream event ordering at entry
      ctx->markCrossStreamSynced();  // Advance sync phase - single source of truth
      DSP_DIAG(EXECUTE, "platformBeginExecution: cross-stream sync done (syncPhase=%s)",
               ctx->syncPhaseName());
    }
    if (ctx->needsFullSync) {
      // Early executions used to drain the DSP stream here. Stream-ordering is
      // sufficient: prior DSP work on the same stream naturally precedes this
      // step, and cross-stream producers were ordered above with events.
      DSP_DIAG(EXECUTE,
               "platformBeginExecution: early execution uses async event ordering "
               "(no blocking stream sync)");
    }
  }

  // -- Deterministic cuBLAS for SLOT_BY_SLOT and CUDA_GRAPHS ------------
  // Three-pronged determinism strategy so captured CUDA graph kernels
  // produce bit-identical results to live (SLOT_BY_SLOT) execution:
  //
  // 1. CUBLAS_PEDANTIC_MATH - forces cuBLAS to select bitwise-reproducible
  //    algorithms. Without this, even CUBLAS_GEMM_DEFAULT can pick algorithms
  //    whose threadblock scheduling order varies between graph capture and
  //    graph replay, producing tiny FP differences that compound through
  //    GDN recurrent state until token divergence (~step 14).
  //
  // 2. The plan's own workspace - CUBLAS_PEDANTIC_MATH with no workspace causes
  //    CUBLAS_GEMM_DEFAULT to produce all-zeros for FP16 inputs on some GPUs
  //    because the only PEDANTIC-compatible algorithm for that precision needs
  //    workspace.
  //
  // 3. tl_cublasLtDisabled - forces CUBLAS_GEMM_DEFAULT instead of
  //    CUBLAS_GEMM_DEFAULT_TENSOR_OP. cuBLASLt is deterministic by its own
  //    configuration (MmulHelper.cu tryLtMatmul) and runs either way.
  //
  // All three must be set for BOTH modes so they use identical cuBLAS state.
  // Modes requiring deterministic cuBLAS enforce PEDANTIC_MATH + workspace + GEMM_DEFAULT.
  // TRITON composite mode manages its own workspace/algorithm lifecycle.
  if (ModeContract::forMode(graphExecutionMode_).requiresDeterministicCublas) {
    // (2) first: ensureCublasWorkspace is idempotent (allocates once, through the
    // memory pool) and throws when the device cannot hold the workspace.
    try {
      ensureCublasWorkspace(sd::Environment::getInstance().dspCublasWorkspaceMb() * 1024ULL * 1024ULL);
    } catch (...) {
      abandonEntry();
      throw;
    }
    tl_cublasWorkspacePtr = cublasWorkspaceBuffer_;
    tl_cublasWorkspaceSize = cublasWorkspaceSize_;
    // The explicit fast-math opt-in (cublasTf32Enabled, e.g. applyOptimalLLMConfig)
    // chooses Tensor Core throughput (TF32 / FP16xFP16->FP32 in ggml_qmatmul) over
    // PEDANTIC bitwise determinism — matching CublasHelper::inDeterministicWindow().
    // Keep the plan's pre-allocated cuBLAS workspace bound so CUDA graph capture still
    // performs zero capture-time workspace allocations, without clamping handles to
    // CUBLAS_PEDANTIC_MATH or setting tl_cublasLtDisabled=true (which blocked both
    // CUBLAS_GEMM_DEFAULT_TENSOR_OP and ggml_qmatmul's FP16 Tensor Core prefill path).
    const bool fastMathOptIn = sd::Environment::getInstance().cublasTf32Enabled();
    auto* handlePtr = reinterpret_cast<cublasHandle_t*>(CublasHelper::getInstance().existingHandle());
    if (!fastMathOptIn) {
      // (1) Force bitwise-reproducible algorithms on the handle this thread already holds on
      // the primary device. Entry must NOT create one: cublasCreate allocates device memory
      // outside the memory pool (no failover), and the primary device may run no GEMM at all
      // (multi-GPU placement moved them to another device). A handle acquired later in this
      // execution gets PEDANTIC from CublasHelper::handle() (the deterministic window below is
      // open by then) and the workspace from tl_cublasWorkspacePtr at every GEMM's
      // cublasSetStream + reapply.
      if (handlePtr != nullptr) {
        // ZLUDA has no PEDANTIC math mode (supportsCublasPedanticMathMode): the set below returns
        // NOT_SUPPORTED there, and the GEMM's VENDOR order (nativeContractionOrder) — never an
        // assumed-deterministic one — is the contract.
        if (!zluda::supportsCublasPedanticMathMode()) {
          DSP_DIAG(EXECUTE, "CUBLAS_HANDLE_MODE: ZLUDA declines the plan's PEDANTIC math mode; the GEMMs run "
                   "with the handle's previous mode while the plan executes");
        }
        cublasSetMathMode(*handlePtr, zluda::cublasHandleMathMode(CUBLAS_PEDANTIC_MATH));
        cublasSetWorkspace(*handlePtr, cublasWorkspaceBuffer_, cublasWorkspaceSize_);
      }
      // (3) Force CUBLAS_GEMM_DEFAULT
      tl_cublasLtDisabled = true;
      // (4) Open the process-global deterministic window: cuBLAS handles are
      // THREAD-LOCAL, so the PEDANTIC set above only covers THIS thread. Gap
      // GEMMs dispatched from executor/pool threads acquire their own handles -
      // CublasHelper::handle() applies PEDANTIC to any handle acquired while
      // the window is open; otherwise off-thread GEMMs run DEFAULT/TF32 against
      // the PEDANTIC reference, producing bit-identical batch-only drift.
      CublasHelper::enterDeterministicWindow();
      DSP_DIAG(EXECUTE, "platformBeginExecution: deterministic cuBLAS for mode=%d "
               "(PEDANTIC_MATH + workspace=%p size=%zuMB + GEMM_DEFAULT + global window)",
               static_cast<int>(graphExecutionMode_),
               cublasWorkspaceBuffer_, cublasWorkspaceSize_ / (1024*1024));
    } else {
      if (handlePtr != nullptr) {
        cublasSetWorkspace(*handlePtr, cublasWorkspaceBuffer_, cublasWorkspaceSize_);
      }
      DSP_DIAG(EXECUTE, "platformBeginExecution: fast-math cuBLAS for mode=%d "
               "(cublasTf32Enabled=1, workspace=%p size=%zuMB, Tensor Cores enabled)",
               static_cast<int>(graphExecutionMode_),
               cublasWorkspaceBuffer_, cublasWorkspaceSize_ / (1024*1024));
    }
  }

  // Reset FP16 cast-cache indices at plan execution boundary. This resets the
  // thread's default cast scope, which interleaved plans share outside their
  // segments; each segment resets its own scope when it becomes active
  // (MmulHelper::enterCastCacheScope). Without resetting, plan2 inherits
  // plan1's stale index and reads wrong HALF-cast buffers, causing
  // maxDiff=83+ in mixed-precision FP16 matmuls.
  MmulHelper::resetCastCacheIndices();

  return static_cast<void*>(ctx);
}

void NativeDynamicShapePlan::platformEndExecution(void* executionState, void* stream, bool frozen, int execCount) {
  auto* ctx = static_cast<PlanExecutionContext*>(executionState);
  struct ExecutionFinalizer {
    NativeDynamicShapePlan* plan;
    PlanExecutionContext* ctx;
    ~ExecutionFinalizer() noexcept {
      if (ctx == nullptr) return;

      // End-of-execution cleanup must run even if CUDA/cuBLAS reporting throws.
      // Do not call into cuBLAS here: the CUDA context may already be unhealthy.
      tl_dspReplayActive = false;
      tl_graphExecutionActive = false;
      tl_graphCaptureStream = nullptr;
      tl_cublasWorkspacePtr = ctx->prevCublasWorkspacePtr;
      tl_cublasWorkspaceSize = ctx->prevCublasWorkspaceSize;
      if (tl_cublasLtDisabled) {
        tl_cublasLtDisabled = false;
        try {
          CublasHelper::exitDeterministicWindow();
        } catch (...) {
          safeSetErrorContext(1, "CUDA execution finalizer: failed to exit deterministic cuBLAS window");
        }
      }
      AttentionWorkspace::setActiveScope(ctx->previousAttentionWorkspaceScope);
      ctx->previousAttentionWorkspaceScope = nullptr;
      if (tl_activeMmulFpPlan == plan) {
        tl_activeMmulFpPlan = nullptr;
        tl_activeMmulFpOrdinal = 0;
      }
      if (ctx->gapStreamPinned) {
        tl_dspGapStream = reinterpret_cast<cudaStream_t>(ctx->prevGapStream);
        ctx->gapStreamPinned = false;
      }

      const int endDevice = ctx->deviceId;
      auto* streamGuard = static_cast<DspStreamGuard*>(ctx->streamGuard);
      ctx->streamGuard = nullptr;
      delete streamGuard;
      delete ctx;

      int device = endDevice;
      if (device < 0 || device >= 16) device = 0;
      if (g_execCount[device].fetch_sub(1, std::memory_order_acq_rel) <= 1)
        g_captureCV[device].notify_all();
    }
  } finalizer{this, ctx};

  // Close the segment frames an early return or exception left open, before the rest
  // runs on the primary device and the finalizer restores the caller's stream and device.
  if (ctx != nullptr) unwindSegmentDeviceFrames(ctx->segmentDeviceFrameDepth);

  // The caller reads its live buffers once this returns. A drifted in-place
  // external whose last writer never replayed in this call (or whose deferred
  // write-back is still pending) is published now, before the completion event
  // below, which the caller's streams wait on. A failed execution's pending
  // writes are dropped: its state is invalid and its borrowed arrays must not
  // be touched by a later call.
  if (!pendingReboundWritebacks_.empty()) {
    if (ctx != nullptr && cudaPeekAtLastError() == cudaSuccess) {
      const std::string writebackError = flushDirtyReboundWritebacks(
          -1, reinterpret_cast<cudaStream_t>(ctx->dspStream));
      if (!writebackError.empty()) {
        DSP_DIAG(EXECUTE, "platformEndExecution: REBOUND write-back failed: %s",
                 writebackError.c_str());
        safeSetErrorContext(1, ("CUDA plan exit: REBOUND write-back failed: " + writebackError).c_str());
        // The failure is surfaced above; the borrowed arrays of the
        // remaining entries must not be touched after this call returns.
        discardDirtyReboundWritebacks();
      }
    } else {
      // Unhealthy context (pending CUDA error) or no execution context: the
      // copies cannot be issued. Drop them only with the loss surfaced.
      const cudaError_t pendingErr = cudaPeekAtLastError();
      const int dropped = discardDirtyReboundWritebacks();
      if (dropped > 0) {
        const std::string detail = "CUDA plan exit: " + std::to_string(dropped) +
            " REBOUND captured-copy write-back(s) could not be published (" +
            (ctx == nullptr ? std::string("no execution context")
                            : std::string("pending CUDA error: ") + cudaGetErrorString(pendingErr)) +
            "); the caller's state buffers lack this call's in-place writes";
        DSP_DIAG(EXECUTE, "platformEndExecution: %s", detail.c_str());
        safeSetErrorContext(1, detail.c_str());
      }
    }
  }

  bool cudaContextHealthy = true;
  // Set below when slot execution itself left a sticky CUDA error pending (the
  // kind of fault cudaContextHealthy=false from a downstream event-creation
  // hiccup is NOT — that path keeps skipping the event sync unchanged). Checked
  // at the end of this function, after every existing cleanup/TLS-leak guard
  // below has run, so this failure branch cannot skip them.
  bool slotExecutionFailed = false;
  cudaError_t slotExecutionFailedError = cudaSuccess;
  // Cross-stream synchronization: make post-execution streams wait for DSP.
  if (stream != nullptr) {
    DSP_DIAG(EXECUTE, "platformEndExecution: frozen=%d execCount=%d syncLevel=%s "
             "dspStream=%p lcDefault=%p deviceId=%d",
             static_cast<int>(ctx->frozen), ctx->execCount, ctx->syncLevelName(),
             ctx->dspStream, ctx->lcDefaultStream,
             ctx->deviceId);

    // Ensure we're on the correct device before creating/recording events.
    // An op during slot execution may have temporarily switched devices
    // (e.g., cross-device memory failover). Events and streams must match.
    cudaSetDevice(ctx->deviceId);

    // Deterministic one-shot fault injection for ND4J_DSP_STAGING_FAULT=end_execution_pending
    // (DspExtInputStalenessTest#testEndExecutionPendingFaultFailsClosedAndRecovers). Plants a
    // non-sticky pending CUDA error right where a failed slot would leave one, so the
    // slotExecutionFailed/DSP_THROW_CUDA fail-closed branch at the end of this function is
    // exercised without a real kernel fault. cudaSetDevice(-1) is capture-legal here: the
    // unconditional cudaSetDevice(ctx->deviceId) directly above already runs at this exact spot
    // regardless of capture state, and cudaSetDevice(-1) fails without changing the current
    // device, so it does not disturb the healthy-path device binding. Fires once per process so
    // the test's next call on this same plan proves the error is non-sticky and the plan recovers.
    static std::atomic<bool> endExecutionPendingFaultFired{false};
    if (!endExecutionPendingFaultFired.load(std::memory_order_relaxed)) {
      const char* endExecFault = std::getenv("ND4J_DSP_STAGING_FAULT");
      if (endExecFault != nullptr && std::strcmp(endExecFault, "end_execution_pending") == 0) {
        endExecutionPendingFaultFired.store(true, std::memory_order_relaxed);
        DSP_DIAG(EXECUTE, "platformEndExecution: injected one-shot end_execution_pending fault");
        cudaSetDevice(-1);
      }
    }

    // Deterministic one-shot injection for ND4J_DSP_STAGING_FAULT=teardown_fault (DspReplayVerifyTlsIsolationTest):
    // plants the record a plan destroyed under another plan's live capture would leave, so the conversion below is
    // exercised without constructing that nesting. Fires once per process.
    static std::atomic<bool> teardownFaultInjected{false};
    if (!teardownFaultInjected.load(std::memory_order_relaxed)) {
      const char* injectedTeardownFault = std::getenv("ND4J_DSP_STAGING_FAULT");
      if (injectedTeardownFault != nullptr && std::strcmp(injectedTeardownFault, "teardown_fault") == 0) {
        teardownFaultInjected.store(true, std::memory_order_relaxed);
        TeardownFault::record(this, "injected");
      }
    }

    // Clear any sticky CUDA error from a failed slot execution (e.g., OOM
    // causing error 700 - illegal memory access). Without this, every CUDA
    // call below (cudaEventCreateWithFlags, cudaEventRecord, etc.) would
    // inherit the sticky error and crash the process.
    auto stickyErr = cudaGetLastError();
    cudaContextHealthy = (stickyErr == cudaSuccess);
    if (!cudaContextHealthy) {
      slotExecutionFailed = true;
      slotExecutionFailedError = stickyErr;
      DSP_DIAG(EXECUTE, "platformEndExecution: pending CUDA error after slot execution: %s - skipping "
               "event sync and failing this call closed",
               cudaGetErrorString(stickyErr));
    }

    if (cudaContextHealthy) {
      // Re-create executionCompleteEvent_ if it was created on a different device.
      if (executionCompleteEvent_ != nullptr && executionCompleteEventDeviceId_ != ctx->deviceId) {
        cudaEvent_t oldEvt = reinterpret_cast<cudaEvent_t>(executionCompleteEvent_);
        // Destroy on the device it was created on
        int savedDev;
        cudaGetDevice(&savedDev);
        cudaSetDevice(executionCompleteEventDeviceId_);
        cudaEventDestroy(oldEvt);
        cudaSetDevice(savedDev);
        executionCompleteEvent_ = nullptr;
        executionCompleteEventDeviceId_ = -1;
      }

      if (executionCompleteEvent_ == nullptr) {
        cudaEvent_t evt;
        auto createErr = cudaEventCreateWithFlags(&evt, cudaEventDisableTiming);
        if (createErr != cudaSuccess) {
          DebugHelper::clearExpectedCudaError(createErr, "platformEndExecution: cudaEventCreateWithFlags failed");
          DSP_DIAG(EXECUTE, "platformEndExecution: cudaEventCreateWithFlags failed: %s - skipping event sync",
                   cudaGetErrorString(createErr));
          cudaContextHealthy = false;
        } else {
          executionCompleteEvent_ = reinterpret_cast<void*>(evt);  // handle-value (consistent with dspCreateEvent)
          executionCompleteEventDeviceId_ = ctx->deviceId;
        }
      }
    }

    if (cudaContextHealthy && executionCompleteEvent_ != nullptr) {
      cudaEvent_t evt = reinterpret_cast<cudaEvent_t>(executionCompleteEvent_);
      cudaStream_t dspStr = reinterpret_cast<cudaStream_t>(ctx->dspStream);
      cudaStream_t lcStr  = reinterpret_cast<cudaStream_t>(ctx->lcDefaultStream);
      NDArray* fpRequested = nullptr;
      size_t fpBytes = 0;
      int fpSlot = -1;
      if (fpRingEnabled_ && numRequestedOutputs_ > 0 && requestedOutputSlotIndices_ != nullptr) {
        fpSlot = requestedOutputSlotIndices_[0];
        if (fpSlot >= 0 && fpSlot < totalOutputSlots_) fpRequested = outputSlots_[fpSlot];
        if (fpRequested != nullptr && fpRequested->dataBuffer() != nullptr &&
            DSP_BUF(fpRequested) != nullptr) {
          fpBytes = fpRequested->dataBuffer()->getLenInBytes() & ~static_cast<size_t>(7);
        }
      }
      if (fpBytes > 0) {
        if (fpLabels_[BUF_FP_END_DSP_TRACK].tag[0] == '\0') {
          snprintf(fpLabels_[BUF_FP_END_DSP_TRACK].tag,
                   sizeof(fpLabels_[BUF_FP_END_DSP_TRACK].tag), "req.end.dsp");
          fpLabels_[BUF_FP_END_DSP_TRACK].extIdx = -1;
          fpLabels_[BUF_FP_END_DSP_TRACK].groupIdx = -1;
          fpLabels_[BUF_FP_END_DSP_TRACK].whichAB = -1;
        }
        recordBufFingerprintPublic(dspStr, ctx->fpStep, BUF_FP_END_DSP_TRACK,
                                   DSP_BUF(fpRequested), fpBytes);
      }
      cudaEventRecord(evt, dspStr);
      sd::dspPublishThreadCompletionEvent(ctx->dspStream);
      // Make BOTH CUDA stream 0 AND the LC default stream wait for DSP.
      // Post-execution ops (KvScatter, assign, etc.) run on the LC default
      // stream. Without this ordering, they read outputs the DSP stream
      // hasn't finished writing yet. This is async and applies to warmup,
      // capture, and replay uniformly.
      cudaStreamWaitEvent(nullptr, evt, 0);  // CUDA stream 0
      if (lcStr != nullptr && lcStr != dspStr) {
        cudaStreamWaitEvent(lcStr, evt, 0);
        DSP_DIAG(EXECUTE, "platformEndExecution: lcDefault=%p waiting on DSP=%p",
                 ctx->lcDefaultStream, ctx->dspStream);
      }
      if (fpBytes > 0 && lcStr != nullptr) {
        if (fpLabels_[BUF_FP_END_LC_TRACK].tag[0] == '\0') {
          snprintf(fpLabels_[BUF_FP_END_LC_TRACK].tag,
                   sizeof(fpLabels_[BUF_FP_END_LC_TRACK].tag), "req.end.lc");
          fpLabels_[BUF_FP_END_LC_TRACK].extIdx = -1;
          fpLabels_[BUF_FP_END_LC_TRACK].groupIdx = -1;
          fpLabels_[BUF_FP_END_LC_TRACK].whichAB = -1;
        }
        recordBufFingerprintPublic(lcStr, ctx->fpStep, BUF_FP_END_LC_TRACK,
                                   DSP_BUF(fpRequested), fpBytes);
        DSP_DIAG(MEMORY, "BUF_FP_HANDOFF plan=%p step=%d slot=%d ptr=%p dsp=%p lc=%p",
                 (void*)this, ctx->fpStep, fpSlot, DSP_BUF(fpRequested),
                 ctx->dspStream, ctx->lcDefaultStream);
      }
      ctx->recordEventSync();  // Track: event-based ordering at exit
    }
  }

  // Cross-stream sync event is plan-owned and reused (WS-N4) - do NOT destroy
  // it here; it is freed with executionCompleteEvent_ in plan teardown.
  ctx->crossStreamEvent = nullptr;

  // Restore cuBLAS state for modes that enforced deterministic cuBLAS.
  if (ModeContract::forMode(graphExecutionMode_).requiresDeterministicCublas) {
    // A sticky CUDA failure makes handle acquisition unsafe (and can replace the
    // original execution error with a cuBLAS initialization failure). Restore
    // the device handle only while the context is healthy; the finalizer always
    // clears thread-local ownership and balances the global deterministic window.
    if (cudaContextHealthy) {
      // Restore only a handle this thread holds on this device: a device whose handle was
      // never acquired carries no plan workspace or mode, and creating a handle just to
      // reset it would allocate device memory outside the pool (no failover).
      // existingHandle() applies no lazy policy, so the explicit restore below stands.
      auto* handlePtr = reinterpret_cast<cublasHandle_t*>(CublasHelper::getInstance().existingHandle());
      if (handlePtr != nullptr) {
        if (tl_cublasWorkspacePtr != nullptr) cublasSetWorkspace(*handlePtr, nullptr, 0);
        cublasSetMathMode(*handlePtr, zluda::cublasHandleMathMode(CUBLAS_DEFAULT_MATH));
      }
    }
    tl_cublasWorkspacePtr = nullptr;
    tl_cublasWorkspaceSize = 0;
    tl_cublasLtDisabled = false;
    CublasHelper::exitDeterministicWindow();
  }

  // -- TLS STATE CLEANUP + ASSERTIONS -------------------------------------
  // Verify thread-local state consistency at execution boundary.
  // These catch state leaks: if any TLS was set during execution but not
  // properly restored, it poisons subsequent non-DSP operations.

  // tl_dspReplayActive MUST be false when execute() returns to Java.
  // The DspReplayGuard RAII in compositeReplay() should restore it, but if
  // any code path leaks (exception, longjmp, signal), the guard may not run.
  // A leaked tl_dspReplayActive=true causes syncToPrimary() to skip D2H
  // transfers for ALL subsequent DataBuffer reads on this thread - including
  // the output copy that Java does immediately after execute() returns.
  // Result: Java reads uninitialized zeros from the host buffer.
  if (tl_dspReplayActive) {
    DSP_DIAG(EXECUTE, "TLS_CLEANUP: tl_dspReplayActive=true at platformEndExecution - "
             "force-resetting (mode=%d execCount=%d). "
             "DspReplayGuard failed to restore - investigate the leak.",
             static_cast<int>(graphExecutionMode_), execCount);
    tl_dspReplayActive = false;
  }

  REQUIRE_TRUE(!tl_graphExecutionActive, 0,
               "TLS LEAK: tl_graphExecutionActive=true at platformEndExecution exit. "
               "A graph capture began but was not properly ended. "
               "mode=%d execCount=%d frozen=%d",
               static_cast<int>(graphExecutionMode_), execCount, static_cast<int>(frozen));
  // tl_cublasLtDisabled should be false by now (restored above for SBS/CG modes,
  // never set for TRITON/other modes). If a prior execution crashed before
  // platformEndExecution, this TLS may be stale. Force-reset it to prevent
  // cascading failures into subsequent configs.
  if (tl_cublasLtDisabled) {
    DSP_DIAG(EXECUTE, "TLS_CLEANUP: tl_cublasLtDisabled=true at platformEndExecution - "
             "force-resetting (mode=%d). Likely leaked from a prior crashed execution.",
              static_cast<int>(graphExecutionMode_));
    if (cudaContextHealthy) {
      auto* handlePtr = reinterpret_cast<cublasHandle_t*>(CublasHelper::getInstance().existingHandle());
      if (handlePtr != nullptr) cublasSetMathMode(*handlePtr, zluda::cublasHandleMathMode(CUBLAS_DEFAULT_MATH));
    }
    tl_cublasLtDisabled = false;
    // The leaked flag implies a begin that never reached its end - balance
    // the deterministic window too (exit clamps at zero if already closed).
    CublasHelper::exitDeterministicWindow();
  }
  // Capture stream must be null - active capture would mean we're inside beginCapture
  // but exited execution without endCapture.
  // Defensive cleanup: clear instead of throwing. The capture lifecycle guards should
  // have cleared this already, but edge cases in OOM_DEFERRED/retry paths or the
  // NATIVE_ONLY_CAPTURE re-capture path may leave it set. Throwing here blocks all
  // subsequent execution on this plan even though the actual execution succeeded.
  if (tl_graphCaptureStream != nullptr) {
    DSP_DIAG(EXECUTE, "TLS CLEANUP: tl_graphCaptureStream=%p was non-null at "
             "platformEndExecution exit (execCount=%d). Clearing defensively.",
             (void*)tl_graphCaptureStream, executeCount_);
    tl_graphCaptureStream = nullptr;
  }

  // The scope finalizer restores stream/TLS ownership, deletes the execution
  // context, and decrements the per-device execution count on every exit path.

  // A pending CUDA error from slot execution (e.g. error 700 - illegal memory
  // access) means this call's outputs may be garbage. Every cleanup/TLS-leak
  // guard above still ran (preserving platformEndExecution's existing
  // teardown contract); only now does this call report failure instead of
  // returning normally with unproven outputs. recordPlanFailureIfMissing
  // mirrors the plan's existing failure-recording path (NativeDynamicShapePlan.cpp:416,
  // used the same way at NativeDynamicShapePlan.cpp:8927 before a rethrow).
  // DebugHelper::streamIsBeingCaptured is the only capture-state authority in this
  // codebase; this function's own tl_graphExecutionActive invariant check
  // above (REQUIRE_TRUE(!tl_graphExecutionActive, ...)) already proves no
  // capture is active by this point, so no capture-abort routing applies here.
  if (slotExecutionFailed) {
    const std::string detail = std::string("CUDA plan execution failed: pending CUDA error after "
        "slot execution: ") + cudaGetErrorString(slotExecutionFailedError);
    recordPlanFailureIfMissing(Status::KERNEL_FAILURE, detail);
    DSP_THROW_CUDA(EXECUTE, slotExecutionFailedError,
                   "platformEndExecution: CUDA execution failed after slot execution");
  }

  // A plan destroyed on this thread under another plan's live capture left a teardown fault (its destructor
  // cannot throw). Fail this call closed so the caller sees a non-OK status. pending()/peek() do not consume:
  // PlatformEndGuard swallows a throw made while an earlier failure unwinds, and the JNI boundary consumes.
  if (TeardownFault::pending()) {
    char fault[TeardownFault::kCapacity];
    TeardownFault::peek(fault, sizeof(fault));
    recordPlanFailureIfMissing(Status::KERNEL_FAILURE, fault);
    DSP_THROW(EXECUTE, "platformEndExecution: %s", fault);
  }
}

void NativeDynamicShapePlan::platformSetDeterministicCublas(bool enable) {
  if (enable) {
    // Reset stale cublasLt state from prior non-DSP ops
    if (tl_cublasLtDisabled) {
      tl_cublasLtDisabled = false;
      auto* handlePtr = reinterpret_cast<cublasHandle_t*>(CublasHelper::getInstance().handle());
      if (handlePtr != nullptr) {
        cublasSetMathMode(*handlePtr, zluda::cublasHandleMathMode(CUBLAS_DEFAULT_MATH));
      }
    }
    // Set deterministic cuBLAS: PEDANTIC_MATH + no workspace + no cublasLt. ZLUDA has no PEDANTIC
    // math mode (supportsCublasPedanticMathMode): the set below returns NOT_SUPPORTED there, and the
    // GEMM's VENDOR order (nativeContractionOrder) — never an assumed-deterministic one — is the contract.
    if (!zluda::supportsCublasPedanticMathMode()) {
      DSP_DIAG(EXECUTE, "CUBLAS_HANDLE_MODE: ZLUDA declines the plan's PEDANTIC math mode; the GEMMs run "
               "with the handle's previous mode while the plan executes");
    }
    auto* handlePtr = reinterpret_cast<cublasHandle_t*>(CublasHelper::getInstance().handle());
    if (handlePtr != nullptr) {
      cublasSetMathMode(*handlePtr, zluda::cublasHandleMathMode(CUBLAS_PEDANTIC_MATH));
      cublasSetWorkspace(*handlePtr, nullptr, 0);
    }
    tl_cublasWorkspacePtr = nullptr;
    tl_cublasWorkspaceSize = 0;
    tl_cublasLtDisabled = true;
  } else {
    // Restore cuBLAS to default state
    tl_cublasWorkspacePtr = nullptr;
    tl_cublasWorkspaceSize = 0;
    tl_cublasLtDisabled = false;
    auto* handlePtr = reinterpret_cast<cublasHandle_t*>(CublasHelper::getInstance().handle());
    if (handlePtr != nullptr) {
      cublasSetMathMode(*handlePtr, zluda::cublasHandleMathMode(CUBLAS_DEFAULT_MATH));
    }
  }
}

void NativeDynamicShapePlan::platformSetupSteadyStateCuda(void* execCtxVoid, void* stream) {
  auto* execCtx = static_cast<PlanExecutionContext*>(execCtxVoid);

  // Capture the CUDA device for this execution - all events created during
  // execute() must be on this device to avoid cross-device handle errors.
  execCtx->deviceId = sd::graph::dspGetCurrentDevice();

  // Reuse cross-stream event (avoid cudaEventCreate/Destroy per step). It must live
  // on execCtx->deviceId: a step on another device than the previous one would
  // otherwise record a foreign event (cudaErrorInvalidResourceHandle).
  execCtx->crossStreamEvent =
      reusableCrossStreamEvent(ownedCrossStreamEvent_, ownedCrossStreamEventDeviceId_, execCtx->deviceId);

  // Resolve CUDA streams and set DSP execution stream. `stream` is a STREAM-POINTER
  // (cudaStream_t* - autoregressive_decode and the JNI both pass a pointer); the
  // PlanExecutionContext (ctx->dspStream), tl_dspExecutionStream, and the dspXxx helpers
  // below all consume a STREAM-VALUE (see DspCudaDispatch.h). Convert once. Storing the raw
  // pointer here previously made every steady-state event sync (dspEventRecord/WaitEvent on
  // ctx->dspStream) operate on a host address instead of the real stream.
  if (stream != nullptr) {
    void* streamVal = sd::graph::dspStreamPtrToValue(stream);
    execCtx->dspStream = streamVal;
    sd::graph::dspSetExecutionStream(streamVal);

    execCtx->lcDefaultStream = sd::graph::dspGetLcDefaultStream();

    // Event-based cross-stream ordering in steady state.
    void* evt = execCtx->crossStreamEvent;
    if (execCtx->lcDefaultStream != nullptr && execCtx->lcDefaultStream != execCtx->dspStream) {
      sd::graph::dspEventRecord(evt, execCtx->lcDefaultStream);
      sd::graph::dspStreamWaitEvent(streamVal, evt);
    }
    // A default blocking stream (created without cudaStreamNonBlocking) is
    // implicitly synchronized with CUDA legacy stream 0 by the CUDA runtime;
    // only non-blocking streams need an explicit stream-0 event fence.
    const cudaStream_t dspCudaStream = reinterpret_cast<cudaStream_t>(streamVal);
    if (!dspIsBlockingCudaStream(dspCudaStream)) {
      sd::graph::dspEventRecord(evt, nullptr);  // CUDA stream 0
      sd::graph::dspStreamWaitEvent(streamVal, evt);
    }
    tl_steadyStateLcOrderedStream = reinterpret_cast<cudaStream_t>(execCtx->lcDefaultStream);
    tl_steadyStateDspOrderedStream = dspCudaStream;
    // Advance sync phase so platformTryFrozenFastPath and compositeReplay skip the duplicate
    execCtx->markCrossStreamSynced();
  }

  // Deterministic cuBLAS for modes that require it (CUDA_GRAPHS, AUTO).
  // Defer the cuBLAS math-mode / workspace API calls when every segment is a
  // pure captured CUDA graph (zero live cuBLAS ops on the frozen fast path) or
  // when TF32 fast-math is explicitly enabled (matching platformBeginExecution).
  // Any fallback out of platformTryFrozenFastPath materializes it before live ops.
  if (ModeContract::forMode(graphExecutionMode_).requiresDeterministicCublas) {
    if (sd::Environment::getInstance().cublasTf32Enabled()) {
      tl_steadyStateDetCublasStack.push_back(0);
    } else if (canSkipLiveCublasForPureReplay(
                   this, segments_, planLifecycle_.isReplaying(),
                   hasDynamicSegmentBoundaries_, graphExecutionMode_)) {
      tl_steadyStateDetCublasStack.push_back(2);
    } else {
      platformSetDeterministicCublas(true);
      tl_steadyStateDetCublasStack.push_back(1);
    }
  } else {
    tl_steadyStateDetCublasStack.push_back(0);
  }
}

void NativeDynamicShapePlan::platformTeardownSteadyStateCuda(void* execCtxVoid, void* stream, void* prevDspStream) {
  auto* execCtx = static_cast<PlanExecutionContext*>(execCtxVoid);
  tl_steadyStateLcOrderedStream = nullptr;
  tl_steadyStateDspOrderedStream = nullptr;
  // Set when slot execution left a sticky CUDA error pending. Checked at the
  // end of this function (after the unchanged healthy-path event/cuBLAS
  // logic below has run) so this call reports failure instead of returning
  // normally with unproven outputs. executeSteadyState() only reaches this
  // teardown once steadyStateReplayEligible() has required
  // planLifecycle_.isReplaying() (NativeDynamicShapePlan.cpp:5476-5482), i.e.
  // capture has already completed — DebugHelper::streamIsBeingCaptured is the only
  // capture-state authority, and that precondition already proves it false
  // here, so no capture-abort routing applies.
  bool slotExecutionFailed = false;
  int slotExecutionFailedError = 0;

  // Event-based completion signal (reuses executionCompleteEvent_)
  if (stream != nullptr) {
    // Ensure correct device before event creation/recording (only needed when
    // multi-device placement could have switched devices during execution).
    if (!isSingleDevicePlanNoSwitch(this, slots_, numSlots_, execCtx->deviceId)) {
      sd::graph::dspSetCurrentDevice(execCtx->deviceId);
    }

    // Deterministic one-shot fault injection for ND4J_DSP_STAGING_FAULT=end_execution_pending
    // (DspExtInputStalenessTest#testEndExecutionPendingFaultFailsClosedAndRecovers). Same
    // rationale and capture-legality argument as the platformEndExecution injection above: this
    // is the native-steady-state sibling of that pending-error check, reached once the plan is
    // replaying instead of slot-by-slot executing. Separate one-shot latch from
    // platformEndExecution's: each call site fires independently the first time it is hit.
    static std::atomic<bool> teardownSteadyStatePendingFaultFired{false};
    if (!teardownSteadyStatePendingFaultFired.load(std::memory_order_relaxed)) {
      const char* teardownFault = std::getenv("ND4J_DSP_STAGING_FAULT");
      if (teardownFault != nullptr && std::strcmp(teardownFault, "end_execution_pending") == 0) {
        teardownSteadyStatePendingFaultFired.store(true, std::memory_order_relaxed);
        DSP_DIAG(EXECUTE, "platformTeardownSteadyStateCuda: injected one-shot end_execution_pending fault");
        cudaSetDevice(-1);
      }
    }

    // Clear any sticky CUDA error before event operations.
    int stickyErr = sd::graph::dspClearLastCudaError();
    bool cudaContextHealthy = (stickyErr == 0);
    if (!cudaContextHealthy) {
      slotExecutionFailed = true;
      slotExecutionFailedError = stickyErr;
      DSP_DIAG(EXECUTE, "platformTeardownSteadyStateCuda: pending CUDA error after slot execution: "
               "%s - skipping event sync and failing this call closed",
               sd::graph::dspCudaErrorString(stickyErr));
    }

    const bool needStream0Wait =
        !dspIsBlockingCudaStream(reinterpret_cast<cudaStream_t>(execCtx->dspStream));
    const bool needLcWait =
        (execCtx->lcDefaultStream != nullptr && execCtx->lcDefaultStream != execCtx->dspStream);

    if (cudaContextHealthy && (needStream0Wait || needLcWait)) {
      // Re-create executionCompleteEvent_ if it was created on a different device.
      if (executionCompleteEvent_ != nullptr && executionCompleteEventDeviceId_ != execCtx->deviceId) {
        int savedDev = sd::graph::dspGetCurrentDevice();
        sd::graph::dspSetCurrentDevice(executionCompleteEventDeviceId_);
        sd::graph::dspDestroyEvent(executionCompleteEvent_);
        sd::graph::dspSetCurrentDevice(savedDev);
        executionCompleteEvent_ = nullptr;
        executionCompleteEventDeviceId_ = -1;
      }

      if (executionCompleteEvent_ == nullptr) {
        void* newEvt = sd::graph::dspCreateEvent();
        if (newEvt == nullptr) {
          sd::graph::dspClearLastCudaError();
          cudaContextHealthy = false;
        } else {
          executionCompleteEvent_ = newEvt;
          executionCompleteEventDeviceId_ = execCtx->deviceId;
        }
      }
    }

    if (cudaContextHealthy) {
      if ((needStream0Wait || needLcWait) && executionCompleteEvent_ != nullptr) {
        void* evtVoid = executionCompleteEvent_;
        sd::graph::dspEventRecord(evtVoid, execCtx->dspStream);
        if (needStream0Wait) {
          sd::graph::dspStreamWaitEvent(nullptr, evtVoid);  // CUDA stream 0
        }
        if (needLcWait) {
          sd::graph::dspStreamWaitEvent(execCtx->lcDefaultStream, evtVoid);
        }
      }
      sd::graph::dspPublishThreadCompletionEvent(execCtx->dspStream);
    }

    // Restore DspStreamGuard
    sd::graph::dspSetExecutionStream(prevDspStream);
  }

  // Restore cuBLAS state only when setup/fallback actually applied deterministic cuBLAS.
  uint8_t appliedDetCublas = 0;
  if (!tl_steadyStateDetCublasStack.empty()) {
    appliedDetCublas = tl_steadyStateDetCublasStack.back();
    tl_steadyStateDetCublasStack.pop_back();
  }
  if (appliedDetCublas == 1) {
    platformSetDeterministicCublas(false);
  }

  // A pending CUDA error from slot execution means this steady-state call's
  // outputs may be garbage; report failure instead of returning normally.
  // The healthy-path event/cuBLAS restore logic above is unchanged and has
  // already run.
  if (slotExecutionFailed) {
    const cudaError_t err = static_cast<cudaError_t>(slotExecutionFailedError);
    const std::string detail = std::string("CUDA steady-state execution failed: pending CUDA error "
        "after slot execution: ") + sd::graph::dspCudaErrorString(slotExecutionFailedError);
    recordPlanFailureIfMissing(Status::KERNEL_FAILURE, detail);
    DSP_THROW_CUDA(EXECUTE, err,
                   "platformTeardownSteadyStateCuda: CUDA execution failed after slot execution");
  }

  // Same conversion as platformEndExecution for the native steady-state path (see there).
  if (TeardownFault::pending()) {
    char fault[TeardownFault::kCapacity];
    TeardownFault::peek(fault, sizeof(fault));
    recordPlanFailureIfMissing(Status::KERNEL_FAILURE, fault);
    DSP_THROW(EXECUTE, "platformTeardownSteadyStateCuda: %s", fault);
  }
}

void NativeDynamicShapePlan::platformResetGapCaches() {
  for (auto& seg : segments_) {
    seg.exec.compositeReplaySchedule.gapPrezeroTargets.clear();
    seg.exec.compositeReplaySchedule.gapPrezeroTargetsCached = false;
  }
  activeGapSlotsCachedSet_.clear();
  cachedActiveGapSlotsMap_.clear();
}

void NativeDynamicShapePlan::platformResetBatchD2D() {
  batchD2DCount_ = 0;
}

void NativeDynamicShapePlan::platformDumpExternalInputDiagnostics(NDArray** ext, int numExt, int execCount) {
  if (!DSP_DIAG_ENABLED(EXECUTE)) return;
  for (int dbgI = 0; dbgI < numExt; dbgI++) {
    NDArray* arr = ext[dbgI];
    if (arr == nullptr || arr->dataType() != FLOAT32 || arr->lengthOf() <= 0) continue;
    auto* db = arr->dataBuffer();
    const char* nm = (dbgI < (int)externalInputNames_.size()) ? externalInputNames_[dbgI].c_str() : "?";
    // Resident address only: specialBuffer() would move caller state that
    // lives on another device.
    DSP_DIAG(EXECUTE, "EXT_ENTRY execCount=%d ext[%d]='%s' arr=%p sbuf=%p len=%lld "
             "pAct=%d sAct=%d",
             execCount, dbgI, nm, (void*)arr, dspObservedBuffer(arr),
             (long long)arr->lengthOf(),
             db ? (db->isPrimaryActual() ? 1 : 0) : -1,
             db ? (db->isSpecialActual() ? 1 : 0) : -1);
  }
}

void NativeDynamicShapePlan::platformDumpExtInputGpuValues(NDArray* arr, int extIdx, int execCount, void* stream) {
  if (arr == nullptr) return;
  // Fingerprint raw device bytes for every dtype, including partial words for
  // scalar FLOAT/HALF/BOOL and INT64 control inputs such as actual_sequence_length.
  // This remains fully asynchronous and
  // does not materialize values on the host. It observes the resident
  // allocation only and never relocates it.
  void* sbuf = dspObservedBuffer(arr);
  if (sbuf != nullptr && arr->lengthOf() > 0) {
    DSP_DIAG(VERIFY, "EXT_INPUT_START: exec=%d extIdx=%d len=%lld dtype=%d sbuf=%p "
                     "(async path: value dump skipped)",
             execCount, extIdx, (long long)arr->lengthOf(),
             static_cast<int>(arr->dataType()), sbuf);
    int currentDevice = -1;
    cudaGetDevice(&currentDevice);
    if (arr->dataBuffer()->deviceId() != currentDevice) {
      DSP_DIAG(VERIFY, "EXT_INPUT_START: extIdx=%d resident on device %d, current %d "
                       "(fingerprint skipped)",
               extIdx, arr->dataBuffer()->deviceId(), currentDevice);
      return;
    }
    if (fpRingEnabled_) {
      if (fpLabels_[BUF_FP_TRACE_TRACK].tag[0] == '\0') {
        snprintf(fpLabels_[BUF_FP_TRACE_TRACK].tag,
                 sizeof(fpLabels_[BUF_FP_TRACE_TRACK].tag),
                 "ext[%d]", extIdx);
        fpLabels_[BUF_FP_TRACE_TRACK].extIdx = extIdx;
        fpLabels_[BUF_FP_TRACE_TRACK].groupIdx = -1;
        fpLabels_[BUF_FP_TRACE_TRACK].whichAB = -1;
      }
      cudaStream_t cudaStr = stream != nullptr
          ? *static_cast<cudaStream_t*>(stream) : nullptr;
      size_t fpBytes = static_cast<size_t>(arr->lengthOf()) * arr->sizeOfT();
      recordBufFingerprintPublic(cudaStr, execCount, BUF_FP_TRACE_TRACK,
                                 sbuf, fpBytes);
    }
  }
}

void NativeDynamicShapePlan::platformClearCastCache() {
  // Callers invalidate this plan's captures first, so no graph reads its
  // segment scopes any more. Plan identity only (see platformFreePlanResources).
  MmulHelper::releaseCastCacheScopes(this);
}

void NativeDynamicShapePlan::platformPostSegmentPoolManagement(bool frozen, int execCount) {
  int activeDevice = 0;
  cudaGetDevice(&activeDevice);
  size_t poolUsedPostSegs = 0, poolReservedPostSegs = 0;
  sd::memory::CudaMemoryPool::getInstance().getStats(activeDevice, poolUsedPostSegs, poolReservedPostSegs);
  DSP_DIAG(MEMORY, "post-segments: pool used=%zuMB reserved=%zuMB",
           poolUsedPostSegs / (1024*1024), poolReservedPostSegs / (1024*1024));

  if (frozen) {
    int trimInterval = Environment::getInstance().dspTrimInterval();
    if (trimInterval > 0 && (execCount == 0 || (execCount % trimInterval) == 0)) {
      int trimDeviceId = 0;
      cudaGetDevice(&trimDeviceId);
      sd::memory::CudaMemoryPool::getInstance().trimPool(trimDeviceId);
      DSP_DIAG(MEMORY, "post-segments: trimmed pool on device %d (frozen exec=%d, interval=%d)",
               trimDeviceId, execCount, trimInterval);
    }
  }
}

namespace {
// The snapshot owns its bytes: phaseCompile may overwrite the colored device
// allocation immediately after this function returns. Never use the primary
// mirror (possibly stale), syncToHost (may allocate frozen storage), or e<T>().
template <typename T>
void summarizePhaseCompileOutput(NDArray* arr, int slot, int outputIndex,
                                 cudaStream_t copyStream, int execCount, const char* boundary) {
  const auto length = arr->lengthOf();
  LongType lo = 0, hi = -1;
  if (length > 0) {
    lo = hi = arr->getOffset(0);  // absolute DataBuffer offsets, including views
    for (LongType i = 1; i < length; ++i) {
      const auto offset = arr->getOffset(i);
      lo = std::min(lo, offset);
      hi = std::max(hi, offset);
    }
  }
  auto* db = arr->dataBuffer();
  if (length > 0 && (db == nullptr || db->special() == nullptr || lo < 0 ||
      static_cast<uint64_t>(hi) >= db->getLenInBytes() / sizeof(T))) {
    DSP_DIAG_SLOT(VERIFY, slot, "PHASE_COMPILE_OUTPUT boundary=%s reqOut=%d unavailable=storage-span",
                  boundary, outputIndex);
    return;
  }
  std::vector<T> snapshot(static_cast<size_t>(hi - lo + 1));
  if (length > 0) {
    // Copy device memory on its owning device's per-thread stream. copyStream belongs
    // to the plan's primary device and cannot read a sharded segment's storage
    // (cudaErrorInvalidValue), and a warmup probe can run while a secondary segment is
    // bound. Every candidate producer stream has completed before this D2H, and leaving
    // a secondary segment joined its stream into that device's legacy stream, which
    // this blocking stream follows. Host or managed storage keeps copyStream. Use the
    // unshifted DataBuffer base with absolute offsets; do not double-add a view offset.
    int callerDevice = -1;
    int ownerDevice = -1;
    cudaGetDevice(&callerDevice);
    cudaPointerAttributes attrs{};
    const cudaError_t probeErr = cudaPointerGetAttributes(&attrs, db->special());
    if (probeErr == cudaSuccess) {
      if (attrs.type == cudaMemoryTypeDevice) ownerDevice = attrs.device;
    } else {
      // This probe's own failed query; none was pending at entry.
      DebugHelper::clearExpectedCudaError(probeErr, "slot-dump: cudaPointerGetAttributes failed");
    }
    const bool switchDevice = ownerDevice >= 0 && callerDevice >= 0 && ownerDevice != callerDevice;
    if (switchDevice) cudaSetDevice(ownerDevice);
    const cudaStream_t stream = ownerDevice >= 0 ? cudaStreamPerThread : copyStream;
    auto error = cudaMemcpyAsync(snapshot.data(), static_cast<const T*>(db->special()) + lo,
                                 snapshot.size() * sizeof(T), cudaMemcpyDefault, stream);
    if (error == cudaSuccess) error = cudaStreamSynchronize(stream);
    if (switchDevice) cudaSetDevice(callerDevice);
    if (error != cudaSuccess) {
      // Left pending, the probe's failure would reach platformEndExecution and skip the
      // execution's event sync. A sticky device error survives this and still fails it.
      DebugHelper::clearExpectedCudaError(error, "slot-dump: D2H snapshot failed");
      DSP_DIAG_SLOT(VERIFY, slot, "PHASE_COMPILE_OUTPUT boundary=%s reqOut=%d unavailable=D2H error=%s",
                    boundary, outputIndex, cudaGetErrorString(error));
      return;
    }
  }
  LongType finite = 0, nan = 0, posInf = 0, negInf = 0, argmax = -1;
  double minimum = std::numeric_limits<double>::infinity();
  double maximum = -std::numeric_limits<double>::infinity();
  for (LongType i = 0; i < length; ++i) {
    const double value = static_cast<double>(snapshot[arr->getOffset(i) - lo]);
    if (std::isnan(value)) ++nan;
    else if (std::isinf(value)) { if (value > 0) ++posInf; else ++negInf; }
    else {
      ++finite;
      minimum = std::min(minimum, value);
      if (argmax < 0 || value > maximum) { maximum = value; argmax = i; }
    }
  }
  DSP_DIAG_SLOT(VERIFY, slot,
      "PHASE_COMPILE_OUTPUT boundary=%s exec=%d reqOut=%d dtype=%d order=%c len=%lld "
      "finite=%lld nan=%lld +inf=%lld -inf=%lld min=%.17g max=%.17g finiteArgmax=%lld",
      boundary, execCount, outputIndex, static_cast<int>(arr->dataType()), arr->ordering(),
      (long long)length, (long long)finite, (long long)nan, (long long)posInf, (long long)negInf,
      minimum, maximum, (long long)argmax);
}
}  // namespace

void probePhaseCompileOutputs(NDArray** outputs, const int* slots, int count,
                              void* stream, int execCount, const char* boundary) {
  // Explicit VERIFY + full is the opt-in. Debug/verbose alone does not enable
  // this blocking probe. No new environment knob or production synchronization.
  const auto& diagnostics = DspDiagnostics::getInstance();
  if (!(diagnostics.getEnabledMask() & DSP_DIAG_VERIFY) || diagnostics.getLevel() != DSP_LEVEL_FULL) return;
  if (outputs == nullptr || slots == nullptr) return;
  // The execution owns any error already pending; the summaries consume only the
  // errors their own calls raise, which they can tell apart only when none is.
  const cudaError_t pendingError = cudaPeekAtLastError();
  if (pendingError != cudaSuccess) {
    DSP_DIAG(VERIFY, "PHASE_COMPILE_OUTPUT boundary=%s unavailable=pending-error error=%s",
             boundary, cudaGetErrorString(pendingError));
    return;
  }
  std::vector<cudaStream_t> streams = {
      reinterpret_cast<cudaStream_t>(dspStreamPtrToValue(stream)),
      reinterpret_cast<cudaStream_t>(dspGetLcDefaultStream()),
      reinterpret_cast<cudaStream_t>(dspGetExecutionStream()),
      reinterpret_cast<cudaStream_t>(dspGetGapStream()),
      reinterpret_cast<cudaStream_t>(dspGetGraphCaptureStream())};
  for (int i = 0; i < count; ++i) {
    if (outputs[i] != nullptr && outputs[i]->getContext() != nullptr &&
        outputs[i]->getContext()->getCudaStream() != nullptr)
      streams.push_back(*outputs[i]->getContext()->getCudaStream());
  }
  // Check every stream BEFORE synchronizing any. Fail closed on capture-query
  // errors too; never end/repair capture or clear a CUDA error the probe did not raise.
  // The thread-local capture stream is asked by ground truth (not the region flags): a region with no
  // capturing stream (live gap, pre-begin window) must not suppress this verification.
  cudaStream_t tlsCaptureCandidate = DebugHelper::currentCaptureStream();
  const bool tlsCaptureStreamCapturing =
      tlsCaptureCandidate != nullptr && DebugHelper::streamIsBeingCaptured(&tlsCaptureCandidate);
  for (auto candidate : streams) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (tlsCaptureStreamCapturing ||
        cudaStreamIsCapturing(candidate, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone) {
      DSP_DIAG(VERIFY, "PHASE_COMPILE_OUTPUT boundary=%s unavailable=capture-or-query-error", boundary);
      return;
    }
  }
  for (auto candidate : streams) {
    const auto error = cudaStreamSynchronize(candidate);
    if (error != cudaSuccess) {
      DSP_DIAG(VERIFY, "PHASE_COMPILE_OUTPUT boundary=%s unavailable=producer-sync error=%s",
               boundary, cudaGetErrorString(error));
      return;
    }
  }
  for (int i = 0; i < count; ++i) {
    auto* arr = outputs[i];
    if (arr == nullptr || !arr->hasValidShapeInfo()) continue;
    // Requested outputs, not intermediate slots: coloring invalidates later
    // intermediate reads. All floating dtypes, all strides, including empties.
    if (arr->dataType() == FLOAT32 || arr->dataType() == DOUBLE ||
        arr->dataType() == HALF || arr->dataType() == BFLOAT16) {
      BUILD_SINGLE_SELECTOR(arr->dataType(), summarizePhaseCompileOutput,
          (arr, slots[i], i, streams.front(), execCount, boundary), SD_FLOAT_TYPES);
    }
  }
}

void NativeDynamicShapePlan::platformDumpLogitsArgmax(int execCount, void* stream) {
  if (!DSP_DIAG_ENABLED(VERIFY) || execCount > 10) return;

  // Find the logits output metadata without blocking the DSP stream.
  for (int i = 0; i < numRequestedOutputs_; i++) {
    int slotIdx = requestedOutputSlotIndices_[i];
    NDArray* arr = (slotIdx >= 0 && slotIdx < totalOutputSlots_) ? outputSlots_[slotIdx] : nullptr;
    if (arr == nullptr) continue;
    void* sbuf = dspObservedBuffer(arr);
    // Logits: FLOAT32, length >= 10000 (any reasonable vocab), rank <= 3
    if (sbuf && arr->dataType() == FLOAT32 && arr->lengthOf() >= 10000 && arr->rankOf() <= 3) {
      DSP_DIAG_SLOT(VERIFY, slotIdx,
          "LOGITS_ARGMAX exec=%d reqOut[%d] len=%lld sbuf=%p "
          "(async path: argmax dump skipped)",
          execCount, i, (long long)arr->lengthOf(), sbuf);
    }
  }
}

void NativeDynamicShapePlan::platformDetectAndPrepareBatchedGemm(NDArray** ext, int numExt, void* stream) {
  // executeCount_ >= 1, not == 1: detection must run on the FIRST execute
  // where the plan has already left slot-by-slot, whichever execute count
  // that lands on. Some dtypes (HALF observed) need more than one warmup
  // iteration to exit slot-by-slot, so a plan that is still isSlotBySlot()
  // at executeCount_==1 skipped detection entirely under the old ==1 check --
  // executeCount_ only increases, so that one-shot window never reopens and
  // detectBatchedGemmGroups() never ran for the rest of that plan's life
  // (DspCpuBatchedGemmParityTest's HALF case: "never saw a
  // 'detectBatchedGemmGroups: found N groups' diagnostic line"). The
  // batchedGemmGroups_.empty() guard below still limits this to firing once.
  if (!planLifecycle_.isSlotBySlot() && executeCount_ >= 1 &&
      batchedGemmGroups_.empty() && slotToBatchedGemmGroup_.empty() &&
      Environment::getInstance().dspBatchedGemm()) {
    detectBatchedGemmGroups(ext, numExt);
    if (!batchedGemmGroups_.empty()) {
      // prepareBatchedGemmDevice reinterpret_casts its void* to cudaStream_t (stream VALUE),
      // so convert the JNI pointer param to a value first (matches executeBatchedGemmGroup).
      prepareBatchedGemmDevice(sd::graph::dspStreamPtrToValue(stream));
    }
  }
}

void NativeDynamicShapePlan::platformPreReplayPoolStats(size_t& poolUsedOut, size_t& poolReservedOut) {
  int activeDevice = 0;
  cudaGetDevice(&activeDevice);
  sd::memory::CudaMemoryPool::getInstance().getStats(activeDevice, poolUsedOut, poolReservedOut);
  DSP_DIAG(MEMORY, "pre-segments: pool used=%zuMB reserved=%zuMB",
           poolUsedOut / (1024*1024), poolReservedOut / (1024*1024));

  if (!planLifecycle_.isSlotBySlot() && executeCount_ > 0 &&
      cublasWorkspaceBuffer_ != nullptr && cublasWorkspaceSize_ > 0) {
    DSP_DIAG(MEMORY, "pre-segments: cuBLAS workspace PRESERVED (%zuMB) - plans stable",
             cublasWorkspaceSize_ / (1024*1024));
  }
}

void NativeDynamicShapePlan::platformPostReplayPoolManagement(size_t poolUsedPre, bool frozen, int execCount) {
  int activeDevice = 0;
  cudaGetDevice(&activeDevice);
  size_t poolUsedPostSegs = 0, poolReservedPostSegs = 0;
  sd::memory::CudaMemoryPool::getInstance().getStats(activeDevice, poolUsedPostSegs, poolReservedPostSegs);
  long long deltaMB = static_cast<long long>(poolUsedPostSegs - poolUsedPre) / (1024LL*1024);
  DSP_DIAG(MEMORY, "post-segments: pool used=%zuMB reserved=%zuMB (delta=%lldMB from pre-segs)",
           poolUsedPostSegs / (1024*1024), poolReservedPostSegs / (1024*1024), deltaMB);

  if (frozen) {
    int trimInterval = Environment::getInstance().dspTrimInterval();
    if (trimInterval > 0 && (execCount == 0 || (execCount % trimInterval) == 0)) {
      int trimDeviceId = 0;
      cudaGetDevice(&trimDeviceId);
      sd::memory::CudaMemoryPool::getInstance().trimPool(trimDeviceId);
      DSP_DIAG(MEMORY, "post-segments: trimmed pool on device %d (frozen exec=%d, interval=%d)",
               trimDeviceId, execCount, trimInterval);
    }
  }
}

void NativeDynamicShapePlan::platformTraceSlotValues(const GraphSegment& seg, void* stream, int execCount) {
  int traceSlot = sd::graph::DspDiagnostics::getInstance().traceSlot();
  // Trace the first slot-by-slot execution too: it is the correctness oracle for
  // later replay values. recordBufFingerprintPublic skips active graph capture,
  // so this remains an asynchronous post-segment measurement with no host sync.
  if (traceSlot >= 0 && traceSlot < totalOutputSlots_) {
    auto* arr = outputSlots_[traceSlot];
    if (arr != nullptr) {
      auto* db = arr->dataBuffer();
      void* gpuPtr = DSP_BUF(arr);
      if (gpuPtr != nullptr && arr->lengthOf() > 0 && arr->dataType() == FLOAT32) {
        DSP_DIAG(VERIFY, "SLOT_TRACE after seg[%d-%d]: slot=%d "
                "arr=%p gpuPtr=%p db=%p closed=%d pAct=%d sAct=%d "
                "len=%lld execCount=%d (async path: value dump skipped)",
                seg.def.startSlot, seg.def.endSlot, traceSlot,
                (void*)arr, gpuPtr, (void*)db,
                db ? db->isClosed() : -1,
                db ? (db->isPrimaryActual() ? 1 : 0) : -1,
                db ? (db->isSpecialActual() ? 1 : 0) : -1,
                (long long)arr->lengthOf(),
                execCount);
      }
      if (fpRingEnabled_ && gpuPtr != nullptr && arr->lengthOf() > 0) {
        if (fpLabels_[BUF_FP_TRACE_TRACK].tag[0] == '\0') {
          snprintf(fpLabels_[BUF_FP_TRACE_TRACK].tag,
                   sizeof(fpLabels_[BUF_FP_TRACE_TRACK].tag),
                   "slot[%d]", traceSlot);
          fpLabels_[BUF_FP_TRACE_TRACK].extIdx = -1;
          fpLabels_[BUF_FP_TRACE_TRACK].groupIdx = -1;
          fpLabels_[BUF_FP_TRACE_TRACK].whichAB = -1;
        }
        cudaStream_t cudaStr = stream != nullptr
            ? *static_cast<cudaStream_t*>(stream) : nullptr;
        size_t fpBytes = static_cast<size_t>(arr->lengthOf()) * arr->sizeOfT();
        recordBufFingerprintPublic(cudaStr, execCount, BUF_FP_TRACE_TRACK,
                                   gpuPtr, fpBytes);
      }
    }
  }
}

SelectedBackend NativeDynamicShapePlan::platformResolveBackend(bool isGraphCapture) const {
  return isGraphCapture ? SelectedBackend::DEVICE_REPLAY
                        : SelectedBackend::GRAPH_BACKEND;
}

// CUDA registers a real GraphBackend catalog candidate for every
// requiresCompilation mode it supports (Triton/NVRTC/PTX -- dspGetTritonBackend()/
// dspGetNvrtcBackend()/dspGetPtxBackend() in DspCudaDispatch.cu return the live
// singletons, never nullptr). A requiresCompilation mode reaching this hook with
// zero admitted candidates means the requested compiler genuinely has nothing to
// build here (e.g. the catalog resolved but every candidate declined this segment).
// Unlike Vulkan's override, there is no out-of-catalog compiled replay path to fall
// back to on CUDA -- preserve placeSegmentBackend's strict semantics unchanged.
SelectedBackend NativeDynamicShapePlan::platformCompilerReplayBackend(
    GraphExecutionMode /*mode*/) const {
  return SelectedBackend::GRAPH_BACKEND;
}

SelectedBackend NativeDynamicShapePlan::platformResolvePortableReplayBackend() const {
  const auto matrix = GraphReplayFactory::capabilities();
  // The CUDA plan recorder is only integrated with the native CUDA graph
  // handle. ZLUDA's HIP/Level Zero handles are intentionally handle-only in
  // the matrix until their slot recorders are wired end-to-end.
  return matrix.canExecute(ReplayBackend::CUDA)
             ? SelectedBackend::DEVICE_REPLAY
             : SelectedBackend::EMULATED_REPLAY;
}

bool NativeDynamicShapePlan::platformShouldBreakSegmentAtTraitBoundary(int currIdx, int prevIdx) const {
  (void)currIdx;
  (void)prevIdx;
  // CUDA graph capture records native gap kernels together with the surrounding
  // compiled islands. In-place ONNX MHA now binds its canonical KV buffers as
  // device-managed externals, so its writes remain visible without fragmenting
  // the decoder into one replay launch per layer.
  return false;
}

size_t NativeDynamicShapePlan::platformEstimateCaptureBudget() const {
  // Query actual GPU free memory and compute how much is available for
  // a single segment's intermediate buffers during CUDA graph capture.
  //
  // The budget accounts for:
  //   - capture workspace (512MB default, from DspConfig::captureWorkspaceMb)
  //   - cuBLAS workspace (from DspConfig::cublasWorkspaceMb)
  //   - graph metadata overhead (~20% of buffer footprint)
  //   - pinned host workspace for H2D nodes
  //   - safety margin for CUDA runtime allocations
  //
  // This adapts automatically to any GPU size (24GB, 48GB, 80GB) and any
  // model size (how much memory weights + KV cache consume).

  size_t gpuFree = 0, gpuTotal = 0;
  cudaMemGetInfo(&gpuFree, &gpuTotal);

  // Subtract fixed overhead that capture always needs
  size_t captureWsMb = static_cast<size_t>(sd::Environment::getInstance().dsp().captureWorkspaceMb());
  size_t cublasWsMb  = static_cast<size_t>(sd::Environment::getInstance().dsp().cublasWorkspaceMb());
  size_t fixedOverhead = (captureWsMb + cublasWsMb) * 1024ULL * 1024ULL;

  // Reserve 20% of remaining free memory as safety margin for graph metadata,
  // CUDA runtime internal allocations, and fragmentation.
  size_t safetyMargin = gpuFree / 5;

  size_t totalOverhead = fixedOverhead + safetyMargin;
  if (gpuFree <= totalOverhead) {
    // Almost no memory left - allow at most a small segment.
    // Return 64MB floor so we don't end up with 1-op segments.
    return 64ULL * 1024 * 1024;
  }

  size_t budget = gpuFree - totalOverhead;

  DSP_DIAG(MEMORY, "platformEstimateCaptureBudget: gpuFree=%zuMB gpuTotal=%zuMB "
           "fixedOverhead=%zuMB safetyMargin=%zuMB budget=%zuMB",
           gpuFree / (1024*1024), gpuTotal / (1024*1024),
           fixedOverhead / (1024*1024), safetyMargin / (1024*1024),
           budget / (1024*1024));

  return budget;
}

size_t NativeDynamicShapePlan::platformEstimateSegmentCaptureBytes(int startSlot, int endSlot) const {
  // During cudaStreamCapture every intermediate output a segment's slots produce is
  // allocated FROM the capture workspace (cudaMalloc is illegal mid-capture) and persists
  // (DSP keeps one array per slot), so the workspace must hold their aligned total. Add a
  // margin for transient native-op temporaries (matmul tiles, concat/attention staging).
  size_t total = 0;
  for (int s = startSlot; s <= endSlot && s < totalOutputSlots_; s++) {
    const NativeSlot& slot = slots_[s];
    for (int o = 0; o < slot.wiring.numOutputs; o++) {
      int outIdx = slot.wiring.outputSlotIndices[o];
      if (outIdx >= 0 && outIdx < totalOutputSlots_ && outputSlots_[outIdx] != nullptr) {
        size_t bytes = static_cast<size_t>(outputSlots_[outIdx]->lengthOf()) *
                       static_cast<size_t>(outputSlots_[outIdx]->sizeOfT());
        total += (bytes + 255ULL) & ~static_cast<size_t>(255ULL);  // 256B-aligned bump allocator
      }
    }
  }
  size_t withMargin = total + total / 2;  // +50% headroom for transient capture temporaries
  DSP_DIAG(MEMORY, "platformEstimateSegmentCaptureBytes: seg[%d-%d] slotOutputs=%zuMB withMargin=%zuMB",
           startSlot, endSlot, total / (1024*1024), withMargin / (1024*1024));
  return withMargin;
}

void NativeDynamicShapePlan::platformReleaseSegmentGpuResources() {
  if (segments_.empty()) {
    DSP_DIAG(MEMORY,
             "platformReleaseSegmentGpuResources: no segments - releasing plan-level resources only");
  }
  logGpuMemState("STEP-0-ENTRY");

  // Destroy graph executables now so no subsequent teardown step can launch
  // against retiring arrays. Keep the handle objects and their registered
  // workspaces until platformFreeCaptureWorkspace(), after all DataBuffers that
  // may point inside those arenas have been retired.
  for (auto& seg : segments_) {
    destroySegmentReplayGraphs(seg);
    for (auto& u : seg.exec.compositeReplaySchedule.units) {
      u.mergedGroupId = -1;
      u.isMergedLeader = false;
    }
    seg.exec.gapOpsCapturedInGraph = false;
    seg.exec.markArgsStale();
    seg.exec.resetCaptureKeys();
    // The plan release boundary hands the plan back for reuse: a FAILED segment starts clean, with the release as the stated reason.
    // Without this, initSegmentPhase below would clear phase and leave outcome=COMPILE_FAILED.
    SegmentLifecycle::clearFailedForRetry(seg.exec, "release_segment_gpu_resources", seg.def.startSlot, seg.def.endSlot);
    SegmentLifecycle::resetForResourceRelease(seg.exec);
    seg.exec.executionCount = 0;
    seg.exec.captureOomRetries = 0;
    seg.exec.captureRetryAfterExec = 0;
    seg.exec.compiledByBackend.clear();
    SegmentLifecycle::initSegmentPhase(seg.exec, seg.def.startSlot, seg.def.endSlot);
    seg.def.shapeKeyState.reset();
  }

  // Graph executables are gone, so the backend singletons' resources owned by these exact segment
  // instances (Triton runtime state, NVRTC/PTX modules keyed on the segment identity) can no longer be
  // launched. Evict them before any plan-owned array or graph-baked pin is retired; capture-owned
  // pinned sources remain valid in the deferred replay handles until the final arena release boundary.
  invalidateBackendCachesForSegments(segmentInstancesOf(segments_));
  logGpuMemState("STEP-1-AFTER-SEGMENTS");

  // Free cuBLAS workspace
  releaseCublasWorkspaces();

  // Free batch-D2D and batched-GEMM device arrays
  freeBatchD2DResources();
  freeBatchedGemmResources();
  logGpuMemState("STEP-1-AFTER-BATCH-RESOURCES");
}

void NativeDynamicShapePlan::platformMigrateWeightsAndClearCaches() {
  // Cleanup can follow a failed execution. Do not replace its diagnostic with a
  // secondary migration/ownership error (including one raised by a mutator).
  auto* errorReference = LaunchContext::defaultContext()->errorReference();
  cudaError_t priorCudaError = cudaGetLastError();
  if (priorCudaError != cudaSuccess) {
    DSP_DIAG(MEMORY, "Weight migration: prior CUDA error before cleanup: %s",
             cudaGetErrorString(priorCudaError));
    if (errorReference->errorCode() == 0) {
      errorReference->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
      errorReference->setErrorMessage(cudaGetErrorString(priorCudaError));
    }
  }
  struct PreserveExecutionError {
    ErrorReference* reference;
    int code;
    std::string message;
    ~PreserveExecutionError() {
      if (code != 0) {
        reference->setErrorCode(code);
        reference->setErrorMessage(message.c_str());
      }
    }
  } preserveError{errorReference, errorReference->errorCode(), errorReference->errorMessage()};

  DSP_DIAG(MEMORY, "releaseGpuIntermediates: freed intermediate NDArrays");
  logGpuMemState("STEP-2-AFTER-INTERMEDIATES");

  // NOTE: untrackedOutputCache_ cleanup is handled by step 4e in
  // releaseGpuIntermediates() (NativeDynamicShapePlan.cpp) which uses the
  // safe pattern (deleteBuffers + setShapeInfo(nullptr) before delete).
  // Raw delete here corrupts the heap: ~NDArray() tries to free() GPU
  // device pointers and ConstantShapeBuffer* interiors that were never
  // standalone malloc'd blocks.

  // Reset MmulHelper cast-cache INDICES only. The graph executables have already
  // been destroyed, but the process-wide cache can still be shared by other live
  // plans on this thread. Index-only reset is the same safe pattern used at
  // phaseFreeze / phaseWarmup boundaries; global cache destruction is not a
  // per-plan operation.
  MmulHelper::resetCastCacheIndices();
  logGpuMemState("STEP-4-AFTER-CAST-CACHE");

  // Migrate weight buffers to persistent pool allocations outside DSP capture/replay.
  {
    DspThreadState migrationState(
        static_cast<void*>(nullptr), static_cast<void*>(nullptr), false, false);
    int entryDevice = -1;
    cudaError_t entryDeviceErr = cudaGetDevice(&entryDevice);

    int migratedCount = 0;
    int skippedDirect = 0;
    int skippedStillFrozen = 0;
    int skippedNonDevice = 0;
    int failedMigrations = 0;
    size_t migratedBytes = 0;
    size_t totalWeightBytes = 0;
    auto& pool = memory::CudaMemoryPool::getInstance();
    std::unordered_set<int> migrationDevices;
    if (entryDeviceErr == cudaSuccess && entryDevice >= 0) migrationDevices.insert(entryDevice);

    auto migrationFailed = [&](const char* stage, int device, size_t bytes, const char* detail) {
      failedMigrations++;
      DSP_DIAG(MEMORY, "Weight migration FAILED: stage=%s device=%d bytes=%zu: %s",
               stage, device, bytes, detail);
    };

    DSP_DIAG(MEMORY, "Weight migration: %zu protected weight buffers to check",
             protectedWeightBuffers_.size());

    for (auto* db : protectedWeightBuffers_) {
      if (db == nullptr || db->special() == nullptr) continue;

      size_t bufSize = db->getLenInBytes();
      totalWeightBytes += bufSize;

      // Multiple cached plans can share immutable constant/weight DataBuffers.
      // After this plan drops its own frozen refs, a non-zero count means another
      // plan still has CUDA graph/slot contexts baked against the current pointer.
      // Teardown migration must defer until the last frozen owner releases it.
      if (db->isFrozenPlanRegistered()) {
        skippedStillFrozen++;
        DSP_DIAG(MEMORY,
            "Weight migration: deferring DataBuffer %p (%zu bytes) because "
            "another frozen plan still owns its special pointer",
            static_cast<void*>(db), bufSize);
        continue;
      }

      void* oldPtr = db->special();
      if (pool.isDirectAllocation(oldPtr)) {
        skippedDirect++;
        continue;
      }
      if (bufSize == 0) continue;
      if (entryDeviceErr != cudaSuccess || entryDevice < 0) {
        migrationFailed("getDevice", entryDevice, bufSize, cudaGetErrorString(entryDeviceErr));
        continue;
      }

      cudaPointerAttributes ptrAttrs{};
      cudaError_t attrErr = cudaPointerGetAttributes(&ptrAttrs, oldPtr);
      if (attrErr != cudaSuccess) {
        migrationFailed("pointer attributes", -1, bufSize, cudaGetErrorString(attrErr));
        DebugHelper::clearExpectedCudaError(attrErr, "weight migration: cudaPointerGetAttributes failed");
        continue;
      }
      if (ptrAttrs.type != cudaMemoryTypeDevice) {
        skippedNonDevice++;
        continue;
      }

      // On NVIDIA CUDA, allocateDirect() allocates via cudaMallocAsync from the
      // exact same default cudaMemPool_t as CudaMemoryPool::allocate(), and
      // CudaMemoryPool::free() already defers stream-ordered frees during capture.
      // Copying a buffer that is already a live stream-ordered pool allocation into
      // allocateDirect() does zero pool defragmentation while mutating its device
      // address and burning multi-GB synchronous D2D copies (e.g., 32x256 MiB KV
      // caches = 8.59 GB / 74 ms between chunked prefill plans). Keep the device
      // recorded for trimPool() and skip the redundant pool-to-same-pool copy.
      if (memory::isCudaPoolStreamOrderedAllocation(oldPtr)) {
        if (ptrAttrs.device >= 0) migrationDevices.insert(ptrAttrs.device);
        skippedDirect++;
        continue;
      }

      // Protected weights can reside on secondary GPUs. Resolve the context/stream
      // only AFTER binding the pointer's actual device and clearing DSP TLS overrides.
      const int deviceId = ptrAttrs.device;
      DspStreamGuard migrationDeviceGuard(nullptr, deviceId);
      int activeDevice = -1;
      cudaError_t deviceErr = cudaGetDevice(&activeDevice);
      if (deviceErr != cudaSuccess || activeDevice != deviceId) {
        migrationFailed("bind device", deviceId, bufSize,
                        deviceErr != cudaSuccess ? cudaGetErrorString(deviceErr) : "device switch failed");
        DebugHelper::clearExpectedCudaError(deviceErr, "weight migration: cudaGetDevice (bind) failed");
        continue;
      }
      migrationDevices.insert(deviceId);
      cudaStream_t migrationStream = nullptr;
      void* directPtr = nullptr;
      try {
        auto* lcStreamPtr = LaunchContext::defaultContext()->getCudaStream();
        if (lcStreamPtr == nullptr || *lcStreamPtr == nullptr) {
          migrationFailed("resolve stream", deviceId, bufSize, "no context stream");
          continue;
        }
        migrationStream = *lcStreamPtr;
        cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
        cudaError_t captureErr = cudaStreamIsCapturing(migrationStream, &captureStatus);
        if (captureErr != cudaSuccess || captureStatus != cudaStreamCaptureStatusNone) {
          migrationFailed("noncapture stream", deviceId, bufSize,
                          captureErr != cudaSuccess ? cudaGetErrorString(captureErr) : "stream is capturing");
          if (captureErr != cudaSuccess) {
            DebugHelper::clearExpectedCudaError(captureErr, "weight migration: cudaStreamIsCapturing failed");
          }
          continue;
        }

        // allocateDirect() materializes and tracks the candidate on a dedicated
        // non-capturing allocation stream. Keep this an equal-size, same-device
        // replacement: DataBuffer accounting must not acquire/release another charge.
        directPtr = pool.allocateDirect(bufSize, deviceId);
      } catch (const std::exception& e) {
        safeSetErrorContext(1, e.what());
        migrationFailed("prepare allocation", deviceId, bufSize, e.what());
        continue;
      }
      if (directPtr == nullptr) {
        migrationFailed("allocateDirect", deviceId, bufSize, "returned null");
        continue;
      }

      cudaError_t copyErr = cudaMemcpyAsync(directPtr, oldPtr, bufSize,
                                           cudaMemcpyDeviceToDevice, migrationStream);
      if (copyErr != cudaSuccess) {
        migrationFailed("memcpy", deviceId, bufSize, cudaGetErrorString(copyErr));
        DebugHelper::clearExpectedCudaError(copyErr, "weight migration: cudaMemcpyAsync failed");
        pool.free(directPtr, deviceId, migrationStream);
        continue;
      }

      // This teardown-only ownership handoff MUST wait for the copy. pool.free()
      // can select its own stream (not migrationStream), so enqueue ordering alone
      // cannot protect either the old buffer or the replacement's consumers.
      cudaError_t syncErr = cudaStreamSynchronize(migrationStream);
      if (syncErr != cudaSuccess) {
        migrationFailed("copy completion", deviceId, bufSize, cudaGetErrorString(syncErr));
        DSP_DIAG(MEMORY,
                 "Weight migration: retaining tracked candidate %p and original %p; "
                 "copy completion is unproven, freeing on the allocation stream is unsafe",
                 directPtr, oldPtr);
        DebugHelper::clearExpectedCudaError(syncErr, "weight migration: cudaStreamSynchronize (copy completion) failed");
        continue;
      }

      try {
        // Publish before releasing oldPtr so a frozen-owner rejection leaves the
        // original allocation intact. The copy has completed on every success path.
        db->replaceSpecialBuffer(directPtr, true);
      } catch (const std::exception& e) {
        safeSetErrorContext(1, e.what());
        migrationFailed("replaceSpecialBuffer", deviceId, bufSize, e.what());
        pool.free(directPtr, deviceId, migrationStream);
        continue;
      }
      pool.free(oldPtr, deviceId, migrationStream);
      // allocateDirect() already tracks directPtr for capture-safe free routing.
      migratedCount++;
      migratedBytes += bufSize;
    }

    DSP_DIAG(MEMORY,
        "Weight migration summary: total=%zu MB, migrated=%d (%zu MB), "
        "skippedDirect=%d, skippedStillFrozen=%d, skippedNonDevice=%d, failed=%d",
        totalWeightBytes / (1024*1024), migratedCount, migratedBytes / (1024*1024),
        skippedDirect, skippedStillFrozen, skippedNonDevice, failedMigrations);

    for (int deviceId : migrationDevices) pool.trimPool(deviceId);
    logGpuMemState("STEP-4b-AFTER-MIGRATION-AND-TRIM");

    // Shape/TAD helper caches are process-wide metadata caches. They can back
    // shape-info pointers on Java-owned arrays that are still alive while a
    // native plan is being torn down, so a per-plan cleanup path must not clear
    // them. Trimming the CUDA pool after weight migration is still safe.
    for (int deviceId : migrationDevices) pool.trimPool(deviceId);
    logGpuMemState("STEP-4c-AFTER-WEIGHT-MIGRATION-TRIM");
  }

  // Evict this plan's segment-keyed compiled state from every catalogued backend. A segment that
  // platformReleaseSegmentGpuResources already evicted is a no-op here.
  invalidateBackendCachesForSegments(segmentInstancesOf(segments_));
}

int NativeDynamicShapePlan::copyStagingToBuffer(int extIdx, sd::DataBuffer* dstDataBuffer) {
  NDArray** stagingBuffers = activeStagingBuffers_ != nullptr
      ? activeStagingBuffers_ : placeholderStagingBuffers_;
  if (stagingBuffers == nullptr || extIdx < 0 || extIdx >= numExternalInputs_)
    return -1;
  NDArray* staging = stagingBuffers[extIdx];
  if (staging == nullptr) return -1;

  auto* srcDb = staging->dataBuffer();
  if (srcDb == nullptr || srcDb->isClosed()) return -2;
  if (dstDataBuffer == nullptr) return -3;
  // The destination is a dense array with the staging's shape, order and type.
  const LongType length = staging->lengthOf();
  if (length <= 0 || dstDataBuffer->getDataType() != staging->dataType() ||
      dstDataBuffer->getLenInBytes() < static_cast<size_t>(length) * staging->sizeOfT())
    return -3;

  // A failure must not stay pending: the next unrelated CUDA user (an allocation,
  // plan teardown) would read it and report it as its own.
  auto failCopy = [extIdx](const char* stage, cudaError_t err) {
    DebugHelper::clearExpectedCudaError(err, "copyStagingToBuffer");
    DSP_DIAG(MEMORY, "copyStagingToBuffer ext[%d]: %s failed: %s",
             extIdx, stage, cudaGetErrorString(err));
    return -3;
  };
  auto* streamPtr = LaunchContext::defaultContext()->getCudaStream();
  cudaStream_t cudaStr = (streamPtr != nullptr) ? *streamPtr : nullptr;

  // Just-in-time staging sync: during warmup after markExternalInputVariable,
  // the staging buffer is pre-allocated but zero-filled (ensureAndSyncStagingBuffers
  // only runs during capture/replay, not during warmup slot-by-slot). Sync from the
  // last external input to the staging buffer now so the caller reads fresh data.
  // The binding that supplied that input may already have deleted its NDArray
  // wrapper, so read through the recorded buffer and layout. The buffer itself
  // stays valid while the caller holds the array, which this test API requires.
  if (extIdx < static_cast<int>(lastExternalInputRecords_.size())) {
    ExternalInputRecord& record = lastExternalInputRecords_[extIdx];
    DataBuffer* buffer = record.buffer;
    if (!record.shapeInfo.empty() && buffer != nullptr && buffer != srcDb && buffer->isValid() &&
        static_cast<size_t>(buffer->getLenInBytes()) == record.bufferBytes &&
        (buffer->special() == nullptr || buffer->special() != srcDb->special())) {
      NDArray source(buffer, record.shapeInfo.data(), LaunchContext::defaultContext(), record.offset);
      if (!source.isEmpty() && source.dataType() == staging->dataType() &&
          shape::shapeEquals(source.shapeInfo(), staging->shapeInfo())) {
        // Same rule as ensureAndSyncStagingBuffers: only a contiguous source may be
        // copied as raw bytes; a strided view is gathered by its strides.
        if (shape::strideDescendingCAscendingF(source.shapeInfo()) &&
            shape::strideDescendingCAscendingF(staging->shapeInfo()) &&
            source.ordering() == staging->ordering()) {
          sd::DataBuffer::memcpy(srcDb, buffer, source.offset(), staging->offset(), length);
        } else {
          staging->assign(&source);
        }
      }
    }
  }

  // Staging keeps the external's storage contract, so it can be an offset or
  // strided view of its storage. Copy only its logical elements, densely.
  if (shape::strideDescendingCAscendingF(staging->shapeInfo())) {
    // DataBuffer::memcpy does async D2D on the LC default stream outside capture.
    sd::DataBuffer::memcpy(dstDataBuffer, srcDb, staging->offset(), 0, length);
  } else {
    const LongType* stagingShape = shape::shapeOf(staging->shapeInfo());
    std::vector<LongType> dimensions(stagingShape, stagingShape + staging->rankOf());
    NDArray dense(dstDataBuffer, staging->ordering(), dimensions, staging->dataType(),
                  LaunchContext::defaultContext(), false, false, 0);
    dense.assign(staging);
  }

  // The async copy is on LaunchContext::defaultContext()->getCudaStream().
  // Order stream-0 consumers after it without blocking the host.
  if (cudaStr != nullptr) {
    cudaEvent_t copyDone = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&copyDone, cudaEventDisableTiming);
    if (err != cudaSuccess) return failCopy("order event create", err);
    err = cudaEventRecord(copyDone, cudaStr);
    if (err == cudaSuccess) err = cudaStreamWaitEvent(nullptr, copyDone, 0);
    cudaError_t destroyErr = cudaEventDestroy(copyDone);
    if (err == cudaSuccess) err = destroyErr;
    if (err != cudaSuccess) return failCopy("stream-0 ordering", err);
  }
  return 0;
}

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA
