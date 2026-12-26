/* ******************************************************************************
 *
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
// @author raver119@gmail.com
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <array/DataTypeUtils.h>
#include <helpers/cuda/CudaStreamCompat.h>
#include <climits>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <execution/AffinityManager.h>
#include <memory/DeviceAllocationAccounting.h>
#include <memory/MemoryCounter.h>
#include <memory/cuda/BackingLeases.h>
#include <memory/cuda/CudaCopyRoute.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <helpers/cuda/ThreadCudaHandleRetirement.h>
#include <system/CanaryConstants.h>
#include <system/Environment.h>
#include <system/common.h>
#include <system/env_functions.h>
#include <system/op_boilerplate.h>
#include <system/type_boilerplate.h>
#include <helpers/TransferMetrics.h>
#include <graph/DspDiagnostics.h>
#include <chrono>

#include "../DataBuffer.h"
#include "helpers/DebugHelper.h"

#include <execution/ContextBuffers.h>

#if defined(SD_GCC_FUNCTRACE)
#include <array/DataBufferLifecycleTracker.h>
#endif

// Per-thread, per-device launch buffers and the DSP gap-stream override (LaunchContext.cu).
// Read directly so use tracking never takes LaunchContext::defaultContext()'s global mutex.
sd::ContextBuffers& contextBuffersForCurrentDevice();
// Defined in LaunchContext.cu: the stream every kernel of a running DSP plan launches on.
extern thread_local cudaStream_t tl_dspGapStream;

namespace sd {
#if defined(__linux__)
int8_t* cpuAllocateZeroedLargePrimaryBuffer(size_t dataBytes, size_t paddingBytes);
bool cpuReleaseLargePrimaryBufferIfMapped(void* ptr);
#endif
namespace memory {
// Defined in CudaMemoryPool.cu: the MemoryCounter charge of the next allocate()
// request on this thread, admitted against the device's cap (-1: uncharged).
extern thread_local LongType tl_cappedAllocationCharge;
// Defined in CudaMemoryPool.cu: true iff at least one CUDA stream capture claim
// (CaptureStateGuard::beginStreamCapture) is live anywhere in the process.
bool cudaMemoryPoolHasActiveCaptureClaims() noexcept;
}  // namespace memory

namespace {
// Lock-free fast path for stream-capture checks: CaptureBeginRoutingSourcePinTest guarantees
// every cudaStreamBeginCapture claims the stream in CudaMemoryPool first. When 0 captures are
// active process-wide, skip the ~120ns cudaStreamIsCapturing driver call entirely.
SD_INLINE bool fastStreamIsBeingCaptured(cudaStream_t* stream) {
  if (stream == nullptr) return false;
  if (!sd::memory::cudaMemoryPoolHasActiveCaptureClaims()) return false;
  return DebugHelper::streamIsBeingCaptured(stream);
}

SD_INLINE int cachedCudaDeviceCount() noexcept {
  static std::atomic<int> count{-1};
  int c = count.load(std::memory_order_acquire);
  if (c > 0) return c;
  int queried = 0;
  if (cudaGetDeviceCount(&queried) == cudaSuccess && queried > 0) {
    count.store(queried, std::memory_order_release);
    return queried;
  }
  return 0;
}

SD_INLINE bool isConcreteCudaStream(cudaStream_t stream) noexcept {
  return stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread;
}

// 64-stripe lock-free spinlock LRU mapping DataBuffer::_writeEvent -> last concrete recording
// cudaStream_t. Lets waitForSpecialWriteEvent / recordSpecialWriteEvent skip redundant
// cudaStreamWaitEvent calls on the SAME FIFO stream (already strictly ordered by CUDA) with
// zero header ABI changes and zero heap allocation.
class WriteEventStreamCache {
 public:
  static constexpr size_t kStripes = 64;
  static constexpr size_t kSlots = 8;
  struct Entry {
    const void* eventPtr = nullptr;
    cudaStream_t stream = nullptr;
  };
  struct alignas(64) Stripe {
    std::atomic_flag lock = ATOMIC_FLAG_INIT;
    uint32_t cursor = 0;
    Entry entries[kSlots]{};
  };

  cudaStream_t lookup(const void* eventPtr) noexcept {
    if (eventPtr == nullptr) return nullptr;
    Stripe& s = stripeFor(eventPtr);
    while (s.lock.test_and_set(std::memory_order_acquire)) {}
    cudaStream_t result = nullptr;
    for (size_t i = 0; i < kSlots; ++i) {
      if (s.entries[i].eventPtr == eventPtr) {
        result = s.entries[i].stream;
        break;
      }
    }
    s.lock.clear(std::memory_order_release);
    return result;
  }

  void set(const void* eventPtr, cudaStream_t stream) noexcept {
    if (eventPtr == nullptr) return;
    Stripe& s = stripeFor(eventPtr);
    while (s.lock.test_and_set(std::memory_order_acquire)) {}
    size_t emptyIdx = kSlots;
    for (size_t i = 0; i < kSlots; ++i) {
      if (s.entries[i].eventPtr == eventPtr) {
        s.entries[i].stream = stream;
        s.lock.clear(std::memory_order_release);
        return;
      }
      if (emptyIdx == kSlots && s.entries[i].eventPtr == nullptr) emptyIdx = i;
    }
    const size_t slot = (emptyIdx < kSlots) ? emptyIdx : (s.cursor++ & (kSlots - 1));
    s.entries[slot].eventPtr = eventPtr;
    s.entries[slot].stream = stream;
    s.lock.clear(std::memory_order_release);
  }

  void erase(const void* eventPtr) noexcept {
    if (eventPtr == nullptr) return;
    Stripe& s = stripeFor(eventPtr);
    while (s.lock.test_and_set(std::memory_order_acquire)) {}
    for (size_t i = 0; i < kSlots; ++i) {
      if (s.entries[i].eventPtr == eventPtr) {
        s.entries[i].eventPtr = nullptr;
        s.entries[i].stream = nullptr;
        break;
      }
    }
    s.lock.clear(std::memory_order_release);
  }

 private:
  Stripe stripes_[kStripes]{};
  Stripe& stripeFor(const void* eventPtr) noexcept {
    const uintptr_t h = reinterpret_cast<uintptr_t>(eventPtr);
    return stripes_[((h >> 4) ^ (h >> 11)) & (kStripes - 1)];
  }
};

WriteEventStreamCache& writeEventStreamCache() {
  static WriteEventStreamCache cache;
  return cache;
}
}  // namespace

// Plain C++ declarable-op translation units cannot see DebugHelper's CUDA-only
// inline overloads. Expose the same capture authority for host-side scalar-op
// wrappers without duplicating the TLS/stream capture checks there.
SD_LIB_EXPORT bool isCudaGraphCaptureActiveForScalarOps(void* stream) {
  // Region OR ground truth, deliberately both. The callers (LegacyScalarOp / LegacyScalarBoolOp
  // scalarOperandOnCurrentDevice) choose between a capture replica and DataBuffer::migrate(). migrate()
  // declines inside a capture region (inCaptureRegion(): frozen storage) and when the launch stream really
  // captures (streamIsBeingCaptured), so this must be true in exactly those cases; otherwise a pre-begin
  // region would pick "migrate", be declined, and throw "could not be migrated".
  return DebugHelper::inCaptureRegion() ||
         fastStreamIsBeingCaptured(reinterpret_cast<cudaStream_t*>(stream));
}

SD_LIB_EXPORT DataBufferThreadState& dataBufferThreadState() {
  static thread_local DataBufferThreadState state;
  return state;
}

namespace {
SD_INLINE cudaStream_t captureSafeStreamOrDefault() {
  // Thin no-arg adapter over the authority: route async ops onto the active capture stream
  // (per-group / composite / ground-truth), else the LaunchContext stream.
  auto* streamPtr = LaunchContext::defaultContext()->getCudaStream();
  cudaStream_t lcStream = (streamPtr != nullptr) ? *streamPtr : nullptr;
  if (!DebugHelper::inCaptureRegion() && tl_compositeCaptureStream == nullptr &&
      !sd::memory::cudaMemoryPoolHasActiveCaptureClaims()) {
    return lcStream;
  }
  return DebugHelper::captureSafeStream(lcStream);
}

SD_INLINE cudaStream_t asyncTransferStream(bool switchedDevice) {
  // Any capture context (per-group flag OR composite outer region): route onto the recorded
  // capture stream so the transfer joins the graph, never cudaStreamPerThread. This is routing, not a
  // legality question: currentCaptureStream() says whether this thread has a recorded capture stream and
  // captureSafeStreamOrDefault resolves it; neither asks whether that stream captures right now.
  if (DebugHelper::currentCaptureStream() != nullptr) {
    cudaStream_t captureStream = captureSafeStreamOrDefault();
    return captureStream != nullptr ? captureStream : cudaStreamPerThread;
  }

  if (!switchedDevice) {
    // Route H2D copies to the DSP execution stream ONLY during actual DSP capture or replay.
    // When tl_graphExecutionActive=true we are inside a CUDA-graph capture scope; when
    // tl_dspReplayActive=true we are executing gap ops inside compositeReplay.  In both
    // cases every kernel also runs on this stream, so H2D ordering is correct.
    //
    // Do NOT route here during plain slot-by-slot execution (both flags false) even though
    // tl_dspExecutionStream may be non-null (platformBeginExecution pins it for the
    // entire execute() call).  In slot-by-slot mode the kernels run on the LC default
    // stream; routing H2D to the plan-owned stream creates a cross-stream race that
    // leaves K/V weight device buffers zeroed → dead attention → garbage decode output.
    // Regression introduced by commit 2cfdaeeeb5 (asyncTransferStream tl_dspExecutionStream
    // priority added without the capture/replay gate).
    if (tl_dspExecutionStream != nullptr && (tl_graphExecutionActive || tl_dspReplayActive)) {
      return reinterpret_cast<cudaStream_t>(tl_dspExecutionStream);
    }
    auto* streamPtr = LaunchContext::defaultContext()->getCudaStream();
    if (streamPtr != nullptr && *streamPtr != nullptr) {
      return *streamPtr;
    }
  }

  return cudaStreamPerThread;
}

SD_INLINE void throwCudaStatus(const char* caller, cudaError_t err) {
  std::string msg = std::string(caller) + ": " +
                    cudaGetErrorString(err) + " (" +
                    std::to_string(static_cast<int>(err)) + ")";
  THROW_EXCEPTION(msg.c_str());
}

// ThreadDspCompletionEvent, ThreadStreamOrderEvents and MigrateStageScratch below each own a
// CUDA event/stream whose destructor must never call a CUDA API directly — the thread may be
// mid-exit. See helpers/cuda/ThreadCudaHandleRetirement.h for the full rationale (a live gdb
// backtrace of a deadlocked CudaDataBufferCopyTest fork) and the retire()/drain() contract these
// destructors and tryOrderOn() below use.

SD_INLINE void synchronizeDspStream(cudaStream_t stream) {
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  auto err = cudaStreamIsCapturing(stream, &capture);
  if (err != cudaSuccess) {
    throwCudaStatus("DataBuffer: cudaStreamIsCapturing(DSP stream) failed", err);
  }
  // A capturing stream holds recorded work, not queued work; syncing it would invalidate the capture.
  if (capture != cudaStreamCaptureStatusNone) return;
  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) {
    throwCudaStatus("DataBuffer: cudaStreamSynchronize(DSP stream) failed", err);
  }
}

// While a DSP plan runs on this thread its kernels are queued on the plan's non-blocking stream,
// and no per-buffer write events are recorded (recordSpecialWriteEvent), so a host read must drain
// that stream first: the legacy stream that carries the copy back does not wait for it.
SD_INLINE void waitForDspStreamsBeforeHostRead() {
  cudaStream_t gapStream = tl_dspGapStream;
  cudaStream_t execStream = reinterpret_cast<cudaStream_t>(tl_dspExecutionStream);
  if (gapStream != nullptr) synchronizeDspStream(gapStream);
  if (execStream != nullptr && execStream != gapStream) synchronizeDspStream(execStream);
}

struct ThreadDspCompletionEvent {
  cudaEvent_t event = nullptr;
  bool recorded = false;
  int deviceId = -1;

  ~ThreadDspCompletionEvent() {
    // No CUDA API call here — see helpers/cuda/ThreadCudaHandleRetirement.h. This thread may be
    // mid-exit.
    sd::memory::retireEvent(event, deviceId);
    event = nullptr;
    recorded = false;
    deviceId = -1;
  }

  /**
   * Ensure the completion event exists and belongs to the current CUDA device.
   * Returns true on success, false if the CUDA context is corrupted (e.g., after
   * an OOM-triggered illegal memory access). Callers must check the return value
   * and skip event recording on failure.
   */
  bool ensureForCurrentDevice() {
    int currentDevice = -1;
    auto devErr = cudaGetDevice(&currentDevice);
    if (devErr != cudaSuccess) {
      // CUDA context is broken — clear the sticky error and bail.
      cudaGetLastError();
      sd_printf("ThreadDspCompletionEvent: cudaGetDevice failed: %s — skipping completion event\n",
                cudaGetErrorString(devErr));
      return false;
    }
    if (event != nullptr && deviceId != currentDevice) {
      cudaEventDestroy(event);
      event = nullptr;
      recorded = false;
      deviceId = -1;
    }
    if (event == nullptr) {
      auto eventErr = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
      if (eventErr != cudaSuccess) {
        // Clear the sticky error. This typically happens when a prior op caused
        // an illegal memory access (error 700) and the CUDA context is unusable.
        cudaGetLastError();
        sd_printf("ThreadDspCompletionEvent: cudaEventCreateWithFlags failed: %s — skipping completion event\n",
                  cudaGetErrorString(eventErr));
        return false;
      }
      deviceId = currentDevice;
    }
    return true;
  }
};

thread_local ThreadDspCompletionEvent tl_dspCompletionEvent;

SD_INLINE void waitForLastDspCompletionIfNeeded(cudaStream_t stream) {
  // Skip the cross-step DSP completion wait during capture (the graph records the ordering;
  // recording a wait on a prior step's event would bake a stale cross-replay dependency) or
  // when already on a DSP execution stream. streamIsBeingCaptured on `stream` is the capture authority:
  // a live gap inside a capture region records nothing, so it still waits.
  if (fastStreamIsBeingCaptured(&stream) || tl_dspExecutionStream != nullptr) return;
  if (!tl_dspCompletionEvent.recorded || tl_dspCompletionEvent.event == nullptr) return;
  auto waitErr = cudaStreamWaitEvent(stream, tl_dspCompletionEvent.event, 0);
  if (waitErr != cudaSuccess) {
    throwCudaStatus("DataBuffer: cudaStreamWaitEvent(last DSP completion) failed", waitErr);
  }
}

// Restores the caller's device on every exit path of a copy that switched device.
struct CopyDeviceScope {
  int original;
  bool switched;
  ~CopyDeviceScope() noexcept {
    if (switched) {
      auto err = cudaSetDevice(original);
      if (err != cudaSuccess) sd_printf("DataBuffer: copy device restore failed: %s\n", cudaGetErrorString(err));
    }
  }
};

// Device a stream handle belongs to. The legacy and per-thread pseudo handles name a stream of
// whichever device is current, so they resolve to contextDevice (the device current when the
// handle was chosen).
SD_INLINE int streamDevice(cudaStream_t stream, int contextDevice, const char* caller) {
  if (stream == nullptr || stream == cudaStreamPerThread || stream == cudaStreamLegacy) return contextDevice;
  if (cachedCudaDeviceCount() == 1) return 0;
  int device = -1;
  auto err = sd::cudaStreamGetDeviceCompat(stream, &device);
  if (err != cudaSuccess) throwCudaStatus(caller, err);
  return device;
}

// Orders one stream after another with per-thread events, one per device (an event is recorded
// only on a stream of the device it was created on). Re-recording leaves an earlier
// cudaStreamWaitEvent intact: it waits for the record that was current when it was issued.
// Also owns one non-blocking fork stream per device for work that must run on a buffer's own
// device. Nothing else is issued to a fork stream, so a capture that forks into one records only
// that work.
struct ThreadStreamOrderEvents {
  std::vector<cudaEvent_t> events;
  std::vector<cudaStream_t> forkStreams;

  ~ThreadStreamOrderEvents() {
    // No CUDA API call here — see helpers/cuda/ThreadCudaHandleRetirement.h. This thread may be
    // mid-exit.
    for (size_t device = 0; device < events.size(); device++) {
      if (events[device] != nullptr) sd::memory::retireEvent(events[device], static_cast<int>(device));
    }
    for (size_t device = 0; device < forkStreams.size(); device++) {
      if (forkStreams[device] != nullptr) sd::memory::retireStream(forkStreams[device], static_cast<int>(device));
    }
  }

  // Makes `waiter` wait for everything issued so far to `signaller`. Each *Context is the device
  // that was current when that handle was chosen; each side is used with its own device current.
  void order(cudaStream_t signaller, int signallerContext, cudaStream_t waiter, int waiterContext,
             const char* caller) {
    orderOn(signaller, streamDevice(signaller, signallerContext, caller), waiter,
            streamDevice(waiter, waiterContext, caller), caller);
  }

  // order() with each stream's device already resolved. A capturing stream's device cannot be
  // queried (cudaStreamGetDevice fails with cudaErrorStreamCaptureUnsupported and invalidates the
  // capture), so code that may run under capture resolves the devices itself and calls this.
  void orderOn(cudaStream_t signaller, int signallerDevice, cudaStream_t waiter, int waiterDevice,
               const char* caller) {
    if (signallerDevice < 0 || waiterDevice < 0) THROW_EXCEPTION(caller);
    auto err = tryOrderOn(signaller, signallerDevice, waiter, waiterDevice);
    if (err != cudaSuccess) throwCudaStatus(caller, err);
  }

  // Non-throwing core of orderOn() for destructor/free paths. Restores the current device.
  cudaError_t tryOrderOn(cudaStream_t signaller, int signallerDevice, cudaStream_t waiter,
                         int waiterDevice) noexcept {
    // Opportunistic, bounded, capture-safe drain of handles retired by threads that have since
    // exited (see helpers/cuda/ThreadCudaHandleRetirement.h). This call site is reached only by a
    // live thread actively doing DataBuffer CUDA work — on every copy, every free, every expand —
    // so it is a safe place to perform the deferred cudaEventDestroy/cudaStreamDestroy calls,
    // UNLESS either stream is mid-capture: drainRetiredThreadCudaHandles(stream) only gates on
    // the one stream it is given, so a two-stream call site must check both itself first.
    if (!sd::memory::callerStreamCaptures(signaller) && !sd::memory::callerStreamCaptures(waiter)) {
      sd::memory::drainRetiredThreadCudaHandles(signaller);
    }
    if (signallerDevice < 0 || waiterDevice < 0) return cudaErrorInvalidDevice;
    int currentDevice = -1;
    auto err = cudaGetDevice(&currentDevice);
    if (err != cudaSuccess) return err;
    CopyDeviceScope restore{currentDevice, currentDevice != signallerDevice || currentDevice != waiterDevice};
    if (currentDevice != signallerDevice) {
      err = cudaSetDevice(signallerDevice);
      if (err != cudaSuccess) return err;
    }
    if (events.size() <= static_cast<size_t>(signallerDevice)) events.resize(signallerDevice + 1, nullptr);
    if (events[signallerDevice] == nullptr) {
      err = cudaEventCreateWithFlags(&events[signallerDevice], cudaEventDisableTiming);
      if (err != cudaSuccess) {
        events[signallerDevice] = nullptr;
        return err;
      }
    }
    err = cudaEventRecord(events[signallerDevice], signaller);
    if (err == cudaSuccess && waiterDevice != signallerDevice) err = cudaSetDevice(waiterDevice);
    if (err == cudaSuccess) err = cudaStreamWaitEvent(waiter, events[signallerDevice], 0);
    return err;
  }

  // This thread's fork stream on `device`, created on first use; creating one while capturing is
  // allowed. Restores the current device.
  cudaStream_t forkStream(int device, const char* caller) {
    if (device < 0) THROW_EXCEPTION(caller);
    if (forkStreams.size() <= static_cast<size_t>(device)) forkStreams.resize(device + 1, nullptr);
    if (forkStreams[device] != nullptr) return forkStreams[device];
    int currentDevice = -1;
    auto err = cudaGetDevice(&currentDevice);
    if (err != cudaSuccess) throwCudaStatus(caller, err);
    CopyDeviceScope restore{currentDevice, currentDevice != device};
    if (currentDevice != device) {
      err = cudaSetDevice(device);
      if (err != cudaSuccess) throwCudaStatus(caller, err);
    }
    err = cudaStreamCreateWithFlags(&forkStreams[device], cudaStreamNonBlocking);
    if (err != cudaSuccess) {
      forkStreams[device] = nullptr;
      throwCudaStatus(caller, err);
    }
    return forkStreams[device];
  }
};

thread_local ThreadStreamOrderEvents tl_streamOrderEvents;

// A failed event order (record/wait) means the context is faulted; nothing waits on the host in
// its place. Outside a free the caller throws. Inside prepareSpecialFree (reachable from
// ~DataBuffer, where a throw is std::terminate) the first fault is recorded here and in the
// thread's error context, and the caller keeps the block out of the pool instead of handing back
// memory a stream may still touch.
thread_local int tl_specialFreeScopeDepth = 0;
thread_local cudaError_t tl_specialFreeFault = cudaSuccess;

struct SpecialFreeScope {
  SpecialFreeScope() {
    if (tl_specialFreeScopeDepth++ == 0) tl_specialFreeFault = cudaSuccess;
  }
  ~SpecialFreeScope() { tl_specialFreeScopeDepth--; }
};

void failStreamOrdering(const char* what, cudaError_t err) {
  if (tl_specialFreeScopeDepth == 0) throwCudaStatus(what, err);
  cudaGetLastError();
  if (tl_specialFreeFault == cudaSuccess) tl_specialFreeFault = err;
  DSP_DIAG(STREAM_SYNC, "%s: err=%d (%s); the block is retained", what, (int)err, cudaGetErrorString(err));
  safeSetErrorContext(static_cast<int>(err), what);
}

// The fault prepareSpecialFree recorded for this thread's last free, cleared on read.
cudaError_t takeSpecialFreeFault() {
  const cudaError_t fault = tl_specialFreeFault;
  tl_specialFreeFault = cudaSuccess;
  return fault;
}

// Bump-allocates staging from the pinned capture host workspace, which the replay handle adopts, so
// the staging outlives every replay. A capture must never record a copy whose host side is a
// caller-owned or short-lived address.
SD_INLINE void* captureHostStaging(size_t bytes, const char* caller) {
  const size_t used = tl_captureHostWorkspaceOffset;
  const size_t size = tl_captureHostWorkspaceSize;
  const bool fits = tl_captureHostWorkspace != nullptr && used <= size &&
                    bytes <= std::numeric_limits<size_t>::max() - 255 &&
                    ((bytes + 255) & ~size_t(255)) <= size - used;
  if (!fits) {
    std::string msg = std::string(caller) + ": capture host workspace unavailable or exhausted staging " +
                      std::to_string(bytes) + " bytes (" + std::to_string(used) + " of " + std::to_string(size) +
                      " used); refusing to record a copy with a short-lived host side";
    THROW_EXCEPTION(msg.c_str());
  }
  tl_captureHostWorkspaceOffset = used + ((bytes + 255) & ~size_t(255));
  return static_cast<int8_t*>(tl_captureHostWorkspace) + used;
}

// Copies host data into capture staging now. Replays then copy the values an eager copy would have
// read here, instead of re-reading an address the caller may free or reuse.
SD_INLINE void* captureHostSnapshot(const void* host, size_t bytes, const char* caller) {
  void* staging = captureHostStaging(bytes, caller);
  if (bytes > 0) std::memcpy(staging, host, bytes);
  return staging;
}

// Issues a copy routed by memory::routeCudaCopy onto `stream`, from the device that can address
// each side. A copy may be issued onto another device's stream, but a per-thread or legacy handle
// names a different stream once the device switches, so those are refused when a switch is needed.
// A capturing stream rejects the peer API (cudaErrorStreamCaptureUnsupported invalidates the
// capture), so under capture a copy between device memory on two devices is recorded as two plain
// hops through pinned capture staging: the source's device copies into staging, then the
// destination's device copies out. Replays re-read the source live. Restores the current device.
void issueRoutedCopy(void* dst, const cudaPointerAttributes& dstAttrs, const void* src,
                     const cudaPointerAttributes* srcAttrs, size_t bytes, cudaStream_t stream, int fallbackDevice,
                     const char* caller) {
  if (bytes == 0) return;
  const auto route = memory::routeCudaCopy(dstAttrs, srcAttrs, fallbackDevice);
  int current = -1;
  auto err = cudaGetDevice(&current);
  if (err != cudaSuccess) throwCudaStatus(caller, err);
  const bool pseudoStream = stream == nullptr || stream == cudaStreamPerThread || stream == cudaStreamLegacy;
  if (pseudoStream && (route.peer || route.device != current)) {
    std::string msg = std::string(caller) + ": a copy routed to device " + std::to_string(route.device) +
                      " from device " + std::to_string(current) + " needs a stream handle, not a per-thread or legacy one";
    THROW_EXCEPTION(msg.c_str());
  }
  CopyDeviceScope restore{current, true};
  auto issue = [&](int device, void* to, const void* from) {
    auto status = cudaSetDevice(device);
    if (status == cudaSuccess)
      status = memory::CudaMemoryPool::memcpyAsync(to, from, bytes, cudaMemcpyDefault, stream);
    if (status != cudaSuccess) throwCudaStatus(caller, status);
  };
  if (!route.peer) {
    issue(route.device, dst, src);
  } else if (!fastStreamIsBeingCaptured(&stream)) {
    err = cudaSetDevice(route.device);
    if (err == cudaSuccess)
      err = memory::CudaMemoryPool::memcpyPeerAsync(dst, dstAttrs.device, src, srcAttrs->device, bytes, stream);
    if (err != cudaSuccess) throwCudaStatus(caller, err);
  } else {
    void* staging = captureHostStaging(bytes, caller);
    issue(srcAttrs->device, staging, src);
    issue(dstAttrs.device, dst, staging);
  }
}

/**
 * Check if an allocation that failed over to a different device landed on a non-peer device.
 * Returns the effective device ID for the buffer.
 *
 * cudaMallocManaged memory (used by CudaMemoryPool for non-peer failover) is accessible
 * from ALL devices via UVA page migration — no replacement needed. Regular cudaMalloc
 * on a non-peer device would cause CUDA error 700, but the pool's non-peer path always
 * uses cudaMallocManaged so this case should not arise.
 *
 * @param buffer        Pointer to the allocated buffer (unchanged for managed/peer memory)
 * @param allocSize     Size of the allocation in bytes
 * @param requestedDevice  The device the caller wanted the allocation on
 * @param actualDevice     The device the allocation actually landed on
 * @param caller        Name of the calling function for diagnostics
 * @return The effective device ID (actualDevice — managed memory is accessible from requestedDevice via UVA)
 */
int handleNonPeerFailover(void*& buffer, size_t allocSize, int requestedDevice, int actualDevice, const char* caller) {
  if (actualDevice == requestedDevice) return actualDevice;
  if (memory::CudaMemoryPool::getInstance().isPeerAccessEnabled(requestedDevice, actualDevice)) return actualDevice;

  // Non-peer cross-device allocation. Check if the pointer is managed memory
  // (cudaMallocManaged) — if so, it's accessible from all devices via UVA page migration.
  cudaPointerAttributes attrs;
  cudaError_t queryErr = cudaPointerGetAttributes(&attrs, buffer);
  if (queryErr == cudaSuccess && attrs.type == cudaMemoryTypeManaged) {
    // Managed failover memory is kept host-resident (preferred location CPU);
    // do NOT prefetch pages back into the exhausted requestedDevice (causes OOM
    // error 700) and never touch the legacy default stream (nullptr). Ensure
    // requestedDevice has page-table access advised instead.
    cudaError_t adviseErr = cudaMemAdvise(buffer, allocSize, cudaMemAdviseSetAccessedBy, requestedDevice);
    if (adviseErr != cudaSuccess) {
      DebugHelper::clearExpectedCudaErrorNoexcept(adviseErr, "handleNonPeerFailover: cudaMemAdvise failed");
    }
    if (sd::Environment::getInstance().isVerbose()) {
      sd_printf("%s: Non-peer failover (device %d → %d) — managed memory, accessible via UVA (no pinned replacement needed)\n",
                caller, requestedDevice, actualDevice);
    }
    return actualDevice;
  }
  if (queryErr != cudaSuccess) {
    DSP_DIAG(MEMORY, "handleNonPeerFailover: cudaPointerGetAttributes failed err=%d (%s)",
             (int)queryErr, cudaGetErrorString(queryErr));
    DebugHelper::clearExpectedCudaErrorNoexcept(queryErr, "handleNonPeerFailover: cudaPointerGetAttributes failed");
  }

  // Non-managed, non-peer device memory — would cause CUDA error 700 on requestedDevice.
  // This path should not be hit with the current pool implementation (which uses
  // cudaMallocManaged for non-peer failover), but handle it defensively with pinned host.
  if (sd::Environment::getInstance().isVerbose()) {
    sd_printf("%s: Non-peer failover (device %d → %d) — non-managed memory, switching to pinned host\n",
              caller, requestedDevice, actualDevice);
  }

  void* pinnedPtr = nullptr;
  cudaError_t err = cudaMallocHost(&pinnedPtr, allocSize);
  if (err != cudaSuccess || pinnedPtr == nullptr) {
    std::string msg = std::string(caller) + ": pinned host allocation also failed for " + std::to_string(allocSize) + " bytes";
    THROW_EXCEPTION(msg.c_str());
  }

  void* oldBuffer = buffer;
  cudaSetDevice(actualDevice);
  memory::CudaMemoryPool::getInstance().free(oldBuffer, actualDevice, nullptr);
  cudaSetDevice(requestedDevice);

  memory::CudaMemoryPool::getInstance().registerHostAllocation(pinnedPtr, allocSize);
  buffer = pinnedPtr;
  return requestedDevice;
}

SD_INLINE bool isHostResidentSpecialAllocation(void* buffer, size_t allocSize, bool requireKnown = false) {
  if (buffer == nullptr || allocSize == 0) return false;
  if (memory::CudaMemoryPool::getInstance().isPinnedHostAllocation(buffer)) return true;

  cudaPointerAttributes attrs;
  cudaError_t queryErr = cudaPointerGetAttributes(&attrs, buffer);
  if (queryErr != cudaSuccess) {
    // Called with requireKnown=false from deleteSpecial()/freeGpuOnlyNoGuard(), reachable
    // unprotected from ~DataBuffer() — must not unconditionally throw here.
    DSP_DIAG(MEMORY, "isHostResidentSpecialAllocation: cudaPointerGetAttributes failed err=%d (%s)",
             (int)queryErr, cudaGetErrorString(queryErr));
    DebugHelper::clearExpectedCudaErrorNoexcept(queryErr,
        "isHostResidentSpecialAllocation: cudaPointerGetAttributes failed");
    if (requireKnown) throwCudaStatus("DataBuffer::migrate: cannot classify special allocation", queryErr);
    return false;
  }

  if (attrs.type == cudaMemoryTypeHost) return true;
  if (attrs.type != cudaMemoryTypeManaged) return false;

  int preferredLocation = -2;
  cudaError_t rangeErr = cudaMemRangeGetAttribute(&preferredLocation,
                                                  sizeof(preferredLocation),
                                                  cudaMemRangeAttributePreferredLocation,
                                                  buffer, allocSize);
  if (rangeErr != cudaSuccess) {
    DSP_DIAG(MEMORY, "isHostResidentSpecialAllocation: cudaMemRangeGetAttribute failed err=%d (%s)",
             (int)rangeErr, cudaGetErrorString(rangeErr));
    DebugHelper::clearExpectedCudaErrorNoexcept(rangeErr,
        "isHostResidentSpecialAllocation: cudaMemRangeGetAttribute failed");
    if (requireKnown) throwCudaStatus("DataBuffer::migrate: cannot classify managed residency", rangeErr);
    return false;
  }

  return preferredLocation == cudaCpuDeviceId;
}

// Migration is a storage transaction, unlike an ordinary asynchronous kernel.
// Keep CUDA/pool cleanup outside MemoryCounter's mutex, and never turn a cleanup
// exception after publication into a failed migration with changed buffer state.
struct MigrationDeviceScope {
  int device;
  ~MigrationDeviceScope() noexcept {
    auto err = cudaSetDevice(device);
    AffinityManager::syncThreadDeviceId(device);
    if (err != cudaSuccess)
      sd_printf("DataBuffer::migrate: failed to restore caller device %d: %s\n", device, cudaGetErrorString(err));
  }
};

struct MigrationAllocation {
  memory::CudaMemoryPool& pool;
  int device;
  void* pointer = nullptr;
  bool owned = true;

  MigrationAllocation(memory::CudaMemoryPool& pool, int device) : pool(pool), device(device) {}
  ~MigrationAllocation() noexcept {
    if (pointer == nullptr || !owned) return;
    try {
      // Also establishes the correct context for the pool's pinned-host path.
      AffinityManager::setCurrentNativeDevice(device);
      pool.free(pointer, device, cudaStreamPerThread);
    } catch (...) {
      safeSetErrorContext(1, "DataBuffer::migrate: pool retirement failed with an unknown exception");
      // Pool free is best-effort and has no success return. Do not retry a free
      // which might already have been enqueued, or mask the original exception.
      sd_printf("DataBuffer::migrate: pool retirement failed for ptr=%p device=%d\n", pointer, device);
    }
  }
};
}  // namespace

void dspPublishThreadCompletionEvent(void* streamPtr) {
  if (streamPtr == nullptr) return;

  // Clear any sticky CUDA error from a prior failed op (e.g., OOM during DSP
  // slot execution). Without this, cudaEventCreateWithFlags / cudaEventRecord
  // will fail with the propagated error and crash the process.
  auto stickyErr = cudaGetLastError();
  if (stickyErr != cudaSuccess) {
    sd_printf("dspPublishThreadCompletionEvent: cleared sticky CUDA error: %s — skipping completion event\n",
              cudaGetErrorString(stickyErr));
    tl_dspCompletionEvent.recorded = false;
    return;
  }

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(streamPtr);
  if (!tl_dspCompletionEvent.ensureForCurrentDevice()) {
    // CUDA context is broken — ensureForCurrentDevice already logged why.
    return;
  }
  auto err = cudaEventRecord(tl_dspCompletionEvent.event, stream);
  if (err != cudaSuccess) {
    cudaGetLastError();  // clear
    sd_printf("dspPublishThreadCompletionEvent: cudaEventRecord failed: %s — skipping\n",
              cudaGetErrorString(err));
    tl_dspCompletionEvent.recorded = false;
    return;
  }
  tl_dspCompletionEvent.recorded = true;
}

void DataBuffer::expand(const uint64_t size) {
  std::lock_guard<std::mutex> lock(_deleteMutex);
  throwIfFrozen("expand");
  if (closed || _lenInBytes < 0) THROW_EXCEPTION("DataBuffer::expand: invalid buffer state");
  // _lenInBytes==0 still owns one dtype-width element for a scalar.
  const LongType oldBytes = static_cast<LongType>(getLenInBytes());
  if (size <= static_cast<uint64_t>(oldBytes)) return;
  // Both the logical counters and the padded host allocator take signed lengths.
  if (size > static_cast<uint64_t>(LLONG_MAX) - HOST_ALLOC_PADDING - SD_ALLOC_PADDING - 1)
    THROW_EXCEPTION("DataBuffer::expand: allocation length overflow");

  const LongType bytes = static_cast<LongType>(size);
  void* const oldPrimary = _primaryBuffer;
  void* const oldSpecial = _specialBuffer;
  const bool oldPrimaryOwner = _isOwnerPrimary;
  const int oldSpecialDevice = _specialDeviceId.load();
  const int oldChargeDevice = oldSpecialDevice >= 0 ? oldSpecialDevice : _deviceId.load();
  const int requestedDevice = AffinityManager::currentDeviceId();
  MigrationDeviceScope restoreDevice{requestedDevice};
  auto& pool = memory::CudaMemoryPool::getInstance();
  auto& counter = memory::MemoryCounter::getInstance();
  if ((oldPrimary != nullptr && _primaryAllocBytes > 0 && _primaryAllocBytes < oldBytes) ||
      (oldSpecial != nullptr && _specialAllocBytes > 0 && _specialAllocBytes < oldBytes))
    THROW_EXCEPTION("DataBuffer::expand: source allocation is smaller than its logical length");

  struct Location {
    int device;
    cudaMemoryType type;
    bool host;
  };
  auto locate = [](void* pointer, size_t extent, int device) {
    cudaPointerAttributes attrs;
    auto err = cudaPointerGetAttributes(&attrs, pointer);
    if (err != cudaSuccess) throwCudaStatus("DataBuffer::expand: invalid special allocation", err);
    if (attrs.type != cudaMemoryTypeDevice && attrs.type != cudaMemoryTypeManaged && attrs.type != cudaMemoryTypeHost)
      THROW_EXCEPTION("DataBuffer::expand: unregistered special allocation");
    return Location{attrs.type == cudaMemoryTypeDevice ? attrs.device : device, attrs.type,
                    isHostResidentSpecialAllocation(pointer, extent, true)};
  };
  Location source{oldChargeDevice, cudaMemoryTypeHost, true};
  if (oldSpecial != nullptr)
    source = locate(oldSpecial, _specialAllocBytes > 0 ? _specialAllocBytes : oldBytes, oldChargeDevice);
  const bool oldCaptureWorkspace = oldSpecial != nullptr && pool.isInCaptureWorkspace(oldSpecial);
  const bool releaseSpecial = oldSpecial != nullptr && _isOwnerSpecial && _workspace == nullptr && !oldCaptureWorkspace;
  const bool releasePrimary = oldPrimary != nullptr && oldPrimaryOwner && _workspace == nullptr;
  const LongType oldCharge = releaseSpecial && !source.host ? oldBytes : 0;
  const int numDevices = AffinityManager::numberOfDevices();
  if (requestedDevice < 0 || requestedDevice >= numDevices ||
      (oldSpecial != nullptr && !source.host && (source.device < 0 || source.device >= numDevices)) ||
      (oldCharge > 0 && (oldChargeDevice < 0 || oldChargeDevice >= numDevices)))
    THROW_EXCEPTION("DataBuffer::expand: invalid device identity");

  cudaStream_t executionStream = asyncTransferStream(false);
  // The expansion is recorded (capture retirement, host snapshot, no host sync) when it belongs to a capture
  // region (the workspace that owns the old and new storage) or when the stream it is issued on really
  // captures. A composite window with no region flag and nothing capturing (live gap) is neither, so it
  // expands eagerly instead of throwing "requires a capture workspace"; a real capture with no region flag
  // still reaches the throw below.
  const bool capturing = DebugHelper::inCaptureRegion() || fastStreamIsBeingCaptured(&executionStream);
  if (capturing && _workspace == nullptr && (!DebugHelper::inCaptureRegion() || tl_captureWorkspace == nullptr))
    THROW_EXCEPTION("DataBuffer::expand: capture expansion requires a capture workspace");

  // A captured copy has not executed yet. The registered capture workspace will
  // own the old allocation AND its logical charge until the last graph pin dies.
  // Validate that retained charge too, without presenting it as spare capacity.
  if (capturing && oldCharge > 0)
    counter.transferDeviceAllocation(oldChargeDevice, oldCharge, oldChargeDevice, oldCharge, false);
  const LongType outgoingCharge = capturing ? 0 : oldCharge;
  const LongType requestedCharge = _workspace == nullptr && !capturing ? bytes : 0;
  if (!counter.transferDeviceAllocation(oldChargeDevice, outgoingCharge, requestedDevice, requestedCharge, false))
    THROW_EXCEPTION("DataBuffer::expand: requested target exceeds device or DEVICE-group memory limits");
  const LongType ownedHostCharge = releasePrimary ? oldBytes : 0;
  // A borrowed primary has no outgoing charge. Capture retains an owned old
  // primary as well, so in either case reserve the FULL replacement charge.
  const LongType hostDelta = oldPrimary != nullptr && _workspace == nullptr ?
      bytes - (capturing ? 0 : ownedHostCharge) : 0;
  if (!counter.reserveHostGrowth(ownedHostCharge, hostDelta, false))
    THROW_EXCEPTION("DataBuffer::expand: HOST growth exceeds memory limits");
  auto validateOldPrimaryCanary = [&]() {
    // Only a padded allocation made at the current length has its canary at oldBytes (see validateIntegrity).
    if (!releasePrimary || _primaryAllocBytes != oldBytes + HOST_ALLOC_PADDING) return;
    // _primaryAllocBytes == oldBytes + HOST_ALLOC_PADDING, so the whole canary prefix is in bounds.
    static_assert(sd::CanaryConstants::HOST_CANARY_FILL_BYTES <= HOST_ALLOC_PADDING,
                  "the canary prefix must fit inside the host allocation padding");
    if (sd::CanaryConstants::firstCorruptedHostCanary(static_cast<const int8_t*>(oldPrimary) + oldBytes) >= 0)
      THROW_EXCEPTION("DataBuffer::expand: old primary buffer canary corrupted");
  };

  // Outside capture, the copy and the retirement of the old storage are ordered on the GPU after
  // every writer/consumer of the source (below, once the copy stream is known): the execution
  // stream, the source device's launch stream, the pending write event, the last DSP completion
  // and every recorded use. No host wait.
  cudaStream_t sourceDeviceStream = nullptr;
  if (!capturing && oldSpecial != nullptr && source.device >= 0 && source.device != requestedDevice) {
    // Failover storage can still have consumers on the source GPU.
    AffinityManager::setCurrentNativeDevice(source.device);
    auto* sourceStream = LaunchContext::defaultContext()->getCudaStream();
    if (sourceStream != nullptr && *sourceStream != nullptr) {
      if (fastStreamIsBeingCaptured(sourceStream))
        THROW_EXCEPTION("DataBuffer::expand: source stream is capturing");
      sourceDeviceStream = *sourceStream;
    }
  }
  AffinityManager::setCurrentNativeDevice(requestedDevice);

  struct PrimaryAllocation {
    memory::Workspace* workspace;
    int8_t* pointer = nullptr;
    ~PrimaryAllocation() noexcept {
      if (pointer == nullptr) return;
#if defined(__linux__)
      if (workspace == nullptr && sd::cpuReleaseLargePrimaryBufferIfMapped(pointer)) {
        pointer = nullptr;
        return;
      }
#endif
      RELEASE(pointer, workspace);
    }
  };
  validateOldPrimaryCanary();
  PrimaryAllocation primary{_workspace};
  PrimaryAllocation retiredPrimary{_workspace};
  MigrationAllocation special(pool, requestedDevice);
  MigrationAllocation retiredSpecial(pool, source.device >= 0 ? source.device : requestedDevice);
  const size_t allocSize = static_cast<size_t>(bytes) + 8;
  const size_t hostAllocSize = static_cast<size_t>(bytes) + (_workspace == nullptr ? HOST_ALLOC_PADDING : 0);
  cudaStream_t copyStream = capturing ? executionStream : cudaStreamPerThread;
  if (!capturing && fastStreamIsBeingCaptured(&copyStream))
    THROW_EXCEPTION("DataBuffer::expand: allocation stream is capturing");
  special.pointer = _workspace == nullptr ? pool.allocate(allocSize, requestedDevice, copyStream, &special.device) :
      _workspace->allocateBytes(memory::MemoryType::DEVICE, allocSize);
  if (special.pointer == nullptr) THROW_EXCEPTION("[DEVICE] expand allocation failed");
  const bool targetCaptureWorkspace = pool.isInCaptureWorkspace(special.pointer);
  special.owned = _workspace == nullptr && !targetCaptureWorkspace;
  Location target = locate(special.pointer, allocSize, special.device);
  special.device = target.device >= 0 ? target.device : requestedDevice;
  if (special.device < 0 || special.device >= numDevices)
    THROW_EXCEPTION("DataBuffer::expand: invalid target device");

  // Preserve the existing non-peer policy, without replacing an unguarded raw
  // pointer or prefetching host-preferred managed failover back into VRAM.
  if (_workspace == nullptr && !capturing && target.type == cudaMemoryTypeDevice && special.device != requestedDevice &&
      !pool.isPeerAccessEnabled(requestedDevice, special.device)) {
    MigrationAllocation pinned(pool, requestedDevice);
    pinned.pointer = pool.allocatePinnedHost(allocSize);
    if (pinned.pointer == nullptr) THROW_EXCEPTION("DataBuffer::expand: non-peer pinned allocation failed");
    const auto pinnedLocation = locate(pinned.pointer, allocSize, requestedDevice);
    std::swap(special.pointer, pinned.pointer);
    std::swap(special.device, pinned.device);
    std::swap(special.owned, pinned.owned);
    target = pinnedLocation;
  }
  const LongType newCharge = special.owned && !target.host ? bytes : 0;
  if (!counter.transferDeviceAllocation(oldChargeDevice, outgoingCharge, special.device, newCharge, false))
    THROW_EXCEPTION("DataBuffer::expand: actual target exceeds device or DEVICE-group memory limits");

  // The old primary is read on the host below (and then retired): a device->host copy still landing
  // in it (primary-pending event) must complete first. No-op unless one was recorded; the event
  // object stays for reuse on the new primary. Never host-sync while a CUDA graph is capturing
  // (cudaEventSynchronize there is error 900) — fail closed instead; the caller must settle it
  // (any op that triggers waitPrimaryPending()) before capture begins.
  if (oldPrimary != nullptr) {
    if (capturing) {
      if (_primaryPendingRecorded.load(std::memory_order_acquire)) {
        THROW_EXCEPTION(
            "DataBuffer::expand: a device->host copy is still landing in the primary buffer "
            "while a CUDA graph is being captured. Settle it (host read, or any op that triggers "
            "waitPrimaryPending()) before capture begins.");
      }
    } else {
      waitPrimaryPending();
    }
  }
  if (oldPrimary != nullptr) {
    if (_workspace == nullptr) {
      // Zeroes the data and writes the canary prefix only (same region as allocatePrimary).
#if defined(__linux__)
      if (static_cast<size_t>(bytes) >= 262144u) {
        primary.pointer = sd::cpuAllocateZeroedLargePrimaryBuffer(static_cast<size_t>(bytes),
                                                                  static_cast<size_t>(HOST_ALLOC_PADDING));
      }
#endif
      if (primary.pointer == nullptr) {
        primary.pointer = sd::allocateCanaryPaddedHostBuffer(static_cast<size_t>(bytes),
                                                             static_cast<size_t>(HOST_ALLOC_PADDING));
      }
      if (primary.pointer == nullptr) THROW_EXCEPTION("DataBuffer::expand: host allocation failed");
    } else {
      ALLOCATE(primary.pointer, _workspace, hostAllocSize, int8_t);
    }
    if (oldBytes > 0) std::memcpy(primary.pointer, oldPrimary, oldBytes);
  }
  const bool copyPrimary = oldPrimary != nullptr && (oldSpecial == nullptr || !isSpecialActual());
  void* copySource = copyPrimary ? oldPrimary : oldSpecial;
  if (capturing && copyPrimary && oldBytes > 0)
    copySource = captureHostSnapshot(oldPrimary, static_cast<size_t>(oldBytes), "DataBuffer::expand");
  memory::CudaMemoryPool::CaptureRetirement* capturedSpecial = nullptr;
  memory::CudaMemoryPool::CaptureRetirement* capturedPrimary = nullptr;
  if (capturing) {
    validateOldPrimaryCanary();
    if (releaseSpecial)
      capturedSpecial = pool.prepareCaptureRetirement(tl_captureWorkspace, oldSpecial, source.device,
                                                       oldChargeDevice, oldCharge, false);
    if (releasePrimary)
      capturedPrimary = pool.prepareCaptureRetirement(tl_captureWorkspace, oldPrimary, requestedDevice,
                                                       -1, ownedHostCharge, true);
  }
  // Issue the copy where both sides are addressable (memory::routeCudaCopy): a pool source only
  // from its own device, also when copied into host-resident failover storage.
  cudaPointerAttributes targetAttrs{}, sourceAttrs{};
  targetAttrs.type = target.type;
  targetAttrs.device = special.device;
  sourceAttrs.type = source.type;
  sourceAttrs.device = source.device;
  const auto route = memory::routeCudaCopy(targetAttrs, copyPrimary ? nullptr : &sourceAttrs, special.device);
  if (!capturing) {
    AffinityManager::setCurrentNativeDevice(route.device);
    if (fastStreamIsBeingCaptured(&copyStream))
      THROW_EXCEPTION("DataBuffer::expand: target stream is capturing");
    // The copy stream (per-thread stream of route.device) waits for every writer/consumer of the
    // source; the old storage is later freed behind it (event waits, no host block).
    waitForSpecialWriteEvent(copyStream);
    waitForLastDspCompletionIfNeeded(copyStream);
    tl_streamOrderEvents.order(executionStream, requestedDevice, copyStream, route.device,
                               "DataBuffer::expand: execution-stream ordering failed");
    if (sourceDeviceStream != nullptr)
      tl_streamOrderEvents.order(sourceDeviceStream, source.device, copyStream, route.device,
                                 "DataBuffer::expand: source-stream ordering failed");
    orderStreamAfterUses(reinterpret_cast<void*>(copyStream), route.device, /*forFree=*/false);
    if (source.device >= 0 && source.device != route.device) {
      // orderStreamAfterUses' unknown-writer fallback covers route.device's legacy stream only.
      bool unknownWriters;
      {
        std::lock_guard<std::mutex> useLock(_useStreamsMutex);
        unknownWriters = _useStreamCount == 0 || _untrackedUse.load(std::memory_order_relaxed);
      }
      if (unknownWriters)
        tl_streamOrderEvents.orderOn(cudaStreamLegacy, source.device, copyStream, route.device,
                                     "DataBuffer::expand: source legacy-stream ordering failed");
    }
  }
  if (copySource != nullptr && oldBytes > 0 && capturing) {
    // The current device stays the requested one here; the copy picks its own issue device(s).
    issueRoutedCopy(special.pointer, targetAttrs, copySource, copyPrimary ? nullptr : &sourceAttrs,
                    static_cast<size_t>(oldBytes), copyStream, special.device, "DataBuffer::expand: copy failed");
  } else if (copySource != nullptr && oldBytes > 0) {
    cudaError_t err;
    if (route.peer) {
      err = memory::CudaMemoryPool::memcpyPeerAsync(special.pointer, special.device, copySource, source.device, oldBytes, copyStream);
    } else {
      err = memory::CudaMemoryPool::memcpyAsync(special.pointer, copySource, oldBytes, cudaMemcpyDefault, copyStream);
    }
    if (err != cudaSuccess) throwCudaStatus("DataBuffer::expand: copy failed", err);
  }
  if (!capturing) {
    // Everything that touches either block next is ordered behind the copy on the GPU:
    //  - the execution stream (later compute on the expanded buffer);
    //  - the per-thread streams MigrationAllocation frees on (old block on source.device, the new
    //    block on special.device if this transaction unwinds) when they differ from the copy's.
    // The old host primary needs nothing: a pageable source is staged before memcpyAsync returns.
    tl_streamOrderEvents.orderOn(copyStream, route.device, executionStream,
                                 streamDevice(executionStream, requestedDevice, "DataBuffer::expand"),
                                 "DataBuffer::expand: copy join failed");
    if (releaseSpecial && retiredSpecial.device >= 0 && retiredSpecial.device != route.device)
      tl_streamOrderEvents.orderOn(copyStream, route.device, cudaStreamPerThread, retiredSpecial.device,
                                   "DataBuffer::expand: retire ordering failed");
    if (special.device >= 0 && special.device != route.device)
      tl_streamOrderEvents.orderOn(copyStream, route.device, cudaStreamPerThread, special.device,
                                   "DataBuffer::expand: target ordering failed");
    // An old block carved from a workspace generation: the ledger learns that its uses, which the
    // copy stream is ordered after, belong to the current generation.
    if (oldSpecial != nullptr && oldBytes > 0) {
      auto err = memory::leases::noteAccess(oldSpecial, static_cast<size_t>(oldBytes), copyStream);
      if (err != cudaSuccess) throwCudaStatus("DataBuffer::expand: workspace generation ordering failed", err);
    }
  }
  AffinityManager::setCurrentDevice(requestedDevice);
  validateOldPrimaryCanary();

  // HOST admission and growth are atomic across different buffers. Keep that
  // reservation reversible until the DEVICE replacement commits; no CUDA/pool
  // operations run under MemoryCounter's mutex, and refusal changes no state.
  if (!counter.reserveHostGrowth(ownedHostCharge, hostDelta))
    THROW_EXCEPTION("DataBuffer::expand: HOST growth exceeds memory limits");
  try {
    if (capturing && oldCharge > 0)
      counter.transferDeviceAllocation(oldChargeDevice, oldCharge, oldChargeDevice, oldCharge, false);
    if (!counter.transferDeviceAllocation(oldChargeDevice, outgoingCharge, special.device, newCharge))
      THROW_EXCEPTION("DataBuffer::expand: actual target exceeds device or DEVICE-group memory limits");
  } catch (...) {
    counter.releaseHostGrowth(hostDelta);
    throw;
  }

  // Preparation already allocated the capture-lifetime records and pins. These
  // stores transfer ownership/charge without throwing after accounting commits.
  if (capturedSpecial != nullptr) capturedSpecial->committed = true;
  if (capturedPrimary != nullptr) capturedPrimary->committed = true;
  // No throwing work between accounting commit and pointer publication. Scoped
  // retirees free only non-captured owned storage, without a second countOut.
  _specialBuffer = special.pointer;
  _specialAllocBytes = allocSize;
  _isOwnerSpecial = !targetCaptureWorkspace;
  _deviceId.store(special.device);
  _specialDeviceId.store(special.device);
  special.pointer = nullptr;
  if (oldPrimary != nullptr) {
    _primaryBuffer = primary.pointer;
    _primaryAllocBytes = hostAllocSize;
    _isOwnerPrimary = true;
    primary.pointer = nullptr;
  }
  _lenInBytes = bytes;
  retiredSpecial.pointer = releaseSpecial && !capturing ? oldSpecial : nullptr;
  retiredPrimary.pointer = releasePrimary && !capturing ? static_cast<int8_t*>(oldPrimary) : nullptr;
  if (!capturing) {
    clearSpecialWriteEvent();
    // The recorded uses belonged to the old block (already ordered before the copy, and the old
    // block is freed behind it). Restart the set with this thread's launch stream, which waits
    // for the copy, so a later free/readback of the new block is ordered after the copy.
    orderStreamAfterUses(reinterpret_cast<void*>(copyStream), route.device, /*forFree=*/true);
    noteSpecialUse();
  }
  if (copyPrimary) readSpecial();
#if defined(SD_GCC_FUNCTRACE)
  try {
    auto& tracker = array::DataBufferLifecycleTracker::getInstance();
    if (releaseSpecial) tracker.recordDeallocation(oldSpecial, array::BufferType::SPECIAL);
    if (releasePrimary) tracker.recordDeallocation(oldPrimary, array::BufferType::PRIMARY);
    tracker.recordAllocation(_specialBuffer, bytes, _dataType, array::BufferType::SPECIAL, this, _workspace != nullptr);
    if (oldPrimary != nullptr)
      tracker.recordAllocation(_primaryBuffer, bytes, _dataType, array::BufferType::PRIMARY, this, _workspace != nullptr);
  } catch (...) {
    safeSetErrorContext(1, "DataBuffer::expand: lifecycle diagnostics failed with an unknown exception");
    sd_printf("DataBuffer::expand: lifecycle diagnostics failed after successful expansion\n", "");
  }
#endif
}

DataBuffer DataBuffer::dup() {
  DataBuffer result;
  result._dataType = _dataType;
  result._lenInBytes = _lenInBytes;
  result._primaryAllocBytes = 0;
  result._specialAllocBytes = 0;
  // Don't copy buffer pointers - allocateBuffers will create new ones
  result._primaryBuffer = nullptr;
  result._specialBuffer = nullptr;
  // Don't copy ownership flags - we'll own the new buffers
  result._isOwnerPrimary = false;
  result._isOwnerSpecial = false;
  result.allocateBuffers(true);
  result.copyCounters(*this);
  result.copyBufferFrom(*this);
  return result;
}

template <typename T>
void* DataBuffer::primaryAtOffset(const LongType offset) {
  // Validate buffer integrity before returning pointer to prevent use-after-free crashes in BLAS/cuBLAS
  validateIntegrity();

  if(_primaryBuffer == nullptr)
    return nullptr;
  T *type = reinterpret_cast<T*>(_primaryBuffer);
  return reinterpret_cast<void *>(type + offset);
}
template <typename T>
void* DataBuffer::specialAtOffset(const LongType offset) {
  // Validate buffer integrity before returning pointer to prevent use-after-free crashes
  validateIntegrity();

  if(_specialBuffer == nullptr)
    return nullptr;
  T *type = reinterpret_cast<T*>(_specialBuffer);
  return reinterpret_cast<void *>(type + offset);
}

// Explicit template instantiations for primaryAtOffset and specialAtOffset
// (ITERATE_LIST macro doesn't work with MSVC old preprocessor on Windows CUDA)
template SD_LIB_EXPORT void* DataBuffer::primaryAtOffset<bool>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::primaryAtOffset<float16>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::primaryAtOffset<float8>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::primaryAtOffset<float8_e5m2>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::primaryAtOffset<bfloat16>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::primaryAtOffset<float>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::primaryAtOffset<double>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::primaryAtOffset<int8_t>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::primaryAtOffset<uint8_t>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::primaryAtOffset<int16_t>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::primaryAtOffset<int32_t>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::primaryAtOffset<sd::LongType>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::primaryAtOffset<uint16_t>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::primaryAtOffset<uint32_t>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::primaryAtOffset<uint64_t>(sd::LongType offset);

template SD_LIB_EXPORT void* DataBuffer::specialAtOffset<bool>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::specialAtOffset<float16>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::specialAtOffset<float8>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::specialAtOffset<float8_e5m2>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::specialAtOffset<bfloat16>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::specialAtOffset<float>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::specialAtOffset<double>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::specialAtOffset<int8_t>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::specialAtOffset<uint8_t>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::specialAtOffset<int16_t>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::specialAtOffset<int32_t>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::specialAtOffset<sd::LongType>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::specialAtOffset<uint16_t>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::specialAtOffset<uint32_t>(sd::LongType offset);
template SD_LIB_EXPORT void* DataBuffer::specialAtOffset<uint64_t>(sd::LongType offset);


template <typename T>
void _printHostBuffer(DataBuffer* buffer, long offset) {
  sd::LongType len = buffer->getNumElements();
  auto buff = buffer->template primaryAsT<T>();


  sd::LongType limit = len;
  if (limit == -1 || limit >= buffer->getNumElements()) {
    limit = buffer->getNumElements();
  }

  const char* msg = nullptr;
  if (msg != nullptr) {
    printf("%s: ", msg);
  } else {
    printf("[");
  }

  sd::DataType dataType = buffer->getDataType();
  auto baseOffset = offset;
  if (dataType == sd::DataType::DOUBLE || dataType == sd::DataType::FLOAT32) {
    for (sd::LongType e = baseOffset; e < limit; e++) {
      if (e > offset) printf(", ");
      if (dataType == sd::DataType::DOUBLE) {
        printf("%.15f", buff[e]);
      } else {
        printf("%.15f", static_cast<float>(buff[e]));
      }
    }
  } else if (dataType == sd::DataType::INT64 || dataType == sd::DataType::UINT64 ||
             dataType == sd::DataType::INT32 || dataType == sd::DataType::UINT32) {
    for (sd::LongType e = baseOffset; e < limit; e++) {
      if (dataType == sd::DataType::INT64 || dataType == sd::DataType::UINT64) {
        printf("%lld", static_cast<long long>(buff[e]));
      } else {
        printf("%d", static_cast<int>(buff[e]));
      }

      if (e < limit - 1) {
        printf(", ");
      }
    }
  } else if (dataType == sd::DataType::BOOL) {
    for (sd::LongType e = baseOffset; e < limit; e++) {
      if (static_cast<bool>(buff[e])) {
        printf("true");
      } else {
        printf("false");
      }

      if (e < limit - 1) {
        printf(", ");
      }
    }
  } else if (dataType == sd::DataType::UTF8 || dataType == sd::DataType::UTF16 ||
             dataType == sd::DataType::UTF32) {
    for (sd::LongType e = baseOffset; e < limit; e++) {
      printf("\"%s\"", reinterpret_cast<const char*>(&buff[e]));
      if (e < limit - 1) {
        printf(", ");
      }
    }
  }

  printf("]\n");
  fflush(stdout);
}

void DataBuffer::printHostDevice(long offset) {
  THROW_EXCEPTION("");
}

void DataBuffer::printSpecialAllocationTraces() {
  //no op on purpose
}

void DataBuffer::showBufferLimited() {

}

template <typename T>
SD_KERNEL void printDeviceBufferKernel(void* buffer, sd::LongType offset, sd::LongType length) {
  T* typedBuffer = reinterpret_cast<T*>(buffer);

  if (threadIdx.x == 0 && blockIdx.x == 0) {
    printf("[ ");
    for (sd::LongType i = offset; i < offset + length; i++) {
      // Cast to double for consistent formatting
      printf("%g ", (double)typedBuffer[i]);
    }
    printf("]");
  }
}

BUILD_SINGLE_TEMPLATE( SD_KERNEL void printDeviceBufferKernel,(void* buffer, sd::LongType offset, sd::LongType length),SD_COMMON_TYPES);


// Wrapper function to launch the kernel
template <typename T>
void launchPrintDeviceBufferKernel(void* buffer, sd::LongType offset, sd::LongType length) {
  // Cache the stream reference for consistent usage
  auto stream = LaunchContext::defaultContext()->getCudaStream();
  printDeviceBufferKernel<T><<<1, 1, 32*1024, *stream>>>(
      buffer, offset, length);
  sd::DebugHelper::checkErrorCode(stream, "printBufferDebug kernel failed");
  // Debug print: device printf output is flushed to the host only when the kernel completes. The flush is the
  // stream-scoped wait of flushDevicePrintf (skipped while the stream is being captured); no data is read.
  sd::DebugHelper::flushDevicePrintf(stream, "printBufferDebug: device printf flush");
}
BUILD_SINGLE_TEMPLATE( void launchPrintDeviceBufferKernel,(void* buffer, sd::LongType offset, sd::LongType length),SD_COMMON_TYPES);


template <typename T>
void DataBuffer::printHostBufferContent(void* buffer, sd::LongType offset, sd::LongType length) {
  T* typedBuffer = reinterpret_cast<T*>(buffer);

  sd_printf("[ ", 0);
  for (sd::LongType i = offset; i < offset + length; i++) {
    // For numeric types, cast to double for consistent formatting
    if (std::is_arithmetic<T>::value) {
      sd_printf("%g ", (double)typedBuffer[i]);
    } else {
      // For non-numeric types, print as hex
      sd_printf("0x%x ", *reinterpret_cast<int*>(&typedBuffer[i]));
    }
  }
  sd_printf("]", 0);
}
BUILD_SINGLE_TEMPLATE( SD_LIB_EXPORT void DataBuffer::printHostBufferContent,(void* buffer, sd::LongType offset, sd::LongType length),SD_COMMON_TYPES);


// DataBuffer implementation for .cu file
void DataBuffer::printBufferDebug(const char* msg, sd::LongType offset, sd::LongType limit) {
  if (msg) sd_printf("%s:\n", msg);

  // Print metadata
  sd_printf("DataBuffer: DataType=%s, Length=%lld elements, DeviceId=%d\n",
            DataTypeUtils::asString(_dataType).c_str(), (long long)getNumElements(), deviceId());

  // Print host buffer content
  if (_primaryBuffer != nullptr) {
    sd_printf("Host buffer (@%p): ", _primaryBuffer);

    sd::LongType len = getNumElements();
    sd::LongType printLen = limit < 0 ? len : std::min(len - offset, limit);

    // Print based on datatype
    BUILD_SINGLE_SELECTOR(_dataType, printHostBufferContent,
                          (_primaryBuffer, offset, printLen), SD_COMMON_TYPES);

    if (offset + printLen < len) sd_printf("... ", 0);
    sd_printf("\n", 0);
  } else {
    sd_printf("Host buffer: nullptr\n", 0);
  }

  // Print device buffer using kernel
  if (_specialBuffer != nullptr) {
    sd_printf("Device buffer (@%p): ", _specialBuffer);

    sd::LongType len = getNumElements();
    sd::LongType printLen = limit < 0 ? len : std::min(len - offset, limit);

    // Launch kernel through wrapper function
    BUILD_SINGLE_SELECTOR(_dataType, launchPrintDeviceBufferKernel,
                          (_specialBuffer, offset, printLen), SD_COMMON_TYPES);

    sd_printf("\n", 0);
  } else {
    sd_printf("Device buffer: nullptr\n", 0);
  }

  // Print sync state counters
  sd_printf("Sync state: _counter=%lld, _writePrimary=%lld, _writeSpecial=%lld, _readPrimary=%lld, _readSpecial=%lld\n",
            (long long)_counter.load(), (long long)_writePrimary.load(), (long long)_writeSpecial.load(),
            (long long)_readPrimary.load(), (long long)_readSpecial.load());
  sd_printf("isPrimaryActual=%d, isSpecialActual=%d\n", isPrimaryActual(), isSpecialActual());
}



void DataBuffer::showCounters(const char* msg1, const char* msg2) {
  sd_debug("%s %s || primary %p special %p :: wP: %d wS: %d rP: %d rS: %d\n", msg1, msg2, _primaryBuffer,
           _specialBuffer, (int)_writePrimary.load(), (int)_writeSpecial.load(), (int)_readPrimary.load(),
           (int)_readSpecial.load());
}
////////////////////////////////////////////////////////////////////////
void DataBuffer::allocateSpecial() {
  // Fast path: if special buffer already exists on the correct device,
  // no mutation occurs — skip the frozen guard entirely.
  if (_specialBuffer != nullptr) {
    if (isConstant) {
      return;
    }
    auto currentDeviceId = AffinityManager::currentDeviceId();
    auto bufferDeviceId = _deviceId.load();
    if (bufferDeviceId == currentDeviceId) {
      return;  // Already allocated on correct device — no-op
    }
    // Buffer exists but on wrong device — migrate requires mutation.
    // If frozen, skip: the buffer is pinned to its freeze-time device.
    if (_frozenRefCount.load(std::memory_order_relaxed) > 0) {
      return;
    }
    migrate();
    return;
  }
  // Actual allocation needed — guard against frozen mutation
  throwIfFrozen("allocateSpecial");

  if (_lenInBytes == 0) {
    // Use getLenInBytes() which handles scalar fallback (sizeOfElement for 0-length buffers)
    auto computedLen = getLenInBytes();
    if (computedLen > 0) {
      // Scalar or uninitialized buffer — fix _lenInBytes and proceed with allocation
      _lenInBytes = computedLen;
    } else {
      std::string errorMessage;
      errorMessage += "DataBuffer::allocateSpecial: ";
      errorMessage += "Special buffer is already allocated";
      errorMessage += " or length is 0";
      errorMessage += "Length is: ";
      errorMessage += std::to_string(computedLen);
      errorMessage += "Special buffer is nullptr : ";
      errorMessage += std::to_string(_specialBuffer == nullptr);
      THROW_EXCEPTION(errorMessage.c_str());
    }
  }
#if defined(SD_GCC_FUNCTRACE)
  if(sd::env_isFuncTracePrintAllocate()) {
    allocationStackTraceSpecial = new StackTrace();
    allocationStackTraceSpecial->load_here();
  }

#endif

  if (_specialBuffer == nullptr) {
    auto deviceId = AffinityManager::currentDeviceId();

    // Log the error but continue - clearing it may allow allocation to proceed
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
        "DataBuffer::allocateSpecial: pending CUDA error before allocation");

    // The per-device cap is admitted inside CudaMemoryPool::allocate: a request over
    // deviceId's cap fails over to another device, then host memory, and only throws
    // when nothing can take it. actualDevice below records where it landed.

    // Allocate device memory, tracking which device it actually ends up on
    // (failover may place it on a different GPU or pinned host memory)
    int actualDevice = deviceId;
    if (_workspace == nullptr) {
      size_t allocSize = getLenInBytes() + 8;

      // ── Capture workspace bump allocation ────────────────────────────────
      // During CUDA graph capture, allocate from the pre-allocated capture
      // workspace (bump allocator) instead of CudaMemoryPool::allocate().
      //
      // WHY: CudaMemoryPool uses cudaMallocAsync, which creates MemAlloc
      // graph nodes. The async pool reuses freed GPU addresses within the
      // same step — two ops can get the same address if the first op's
      // output is freed before the second allocates. The captured graph
      // bakes these overlapping addresses. On replay, the pool may resolve
      // differently → address mismatch → wrong data flows between ops.
      // This was the root cause of the 49.6% accuracy mega-graph bug
      // (commit 321884f564).
      //
      // The capture workspace is a single contiguous GPU allocation made
      // BEFORE capture begins. Bump-allocating from it guarantees:
      //   1. No MemAlloc/MemFree graph nodes (no async pool interaction)
      //   2. Unique non-overlapping addresses (monotonic bump pointer)
      //   3. Addresses persist across replay (workspace lives for graph lifetime)
      //
      // Same pattern as PointersManager::allocateDevMem() (line 66-76).
      // deleteSpecial() already handles workspace-interior buffers correctly
      // (lines 1060-1079: checks isInCaptureWorkspace, skips CUDA free).
      if (DebugHelper::inCaptureRegion() && tl_captureWorkspace != nullptr) {
        size_t aligned = (allocSize + 255) & ~255ULL;  // 256-byte alignment
        if (tl_captureWorkspaceOffset + aligned <= tl_captureWorkspaceSize) {
          _specialBuffer = reinterpret_cast<int8_t*>(
              static_cast<char*>(tl_captureWorkspace) + tl_captureWorkspaceOffset);
          tl_captureWorkspaceOffset += aligned;
          tl_captureWorkspaceDataBufferBytes += aligned;
          // Workspace-allocated: NOT owned by this DataBuffer (workspace
          // lifecycle manages the memory). Set _isOwnerSpecial=false below
          // so deleteSpecial() doesn't try to free an interior pointer.
          _isOwnerSpecial = false;
          _specialAllocBytes = allocSize;
          _specialDeviceId.store(deviceId);
          _deviceId.store(deviceId);
          tl_dspAllocBytes += getLenInBytes();
          tl_dspAllocCount++;
#if defined(SD_GCC_FUNCTRACE)
          array::DataBufferLifecycleTracker::getInstance().recordAllocation(
              _specialBuffer, getLenInBytes(), getDataType(),
              array::BufferType::SPECIAL, this, true /*workspace*/);
#endif
          DSP_DIAG(MEMORY, "CAPTURE_WORKSPACE_ALLOC: %zu bytes @ offset=%zu/%zu ptr=%p",
                   allocSize, tl_captureWorkspaceOffset - aligned,
                   tl_captureWorkspaceSize, (void*)_specialBuffer);
          // Skip the pool allocation, failover, and memory counter paths below.
          // Jump to the end of the allocation block (after _isOwnerSpecial is set).
          goto alloc_done;
        }
        // Workspace exhausted mid-capture: FAIL the capture instead of baking
        // unsafe addresses. A cudaMallocAsync allocation here creates a MemAlloc
        // graph node whose address is baked into the graph; on replay the pool
        // may hand the same address to a different op (async-pool reuse), so the
        // captured graph silently reads garbage — the documented root cause of
        // the 49.6% accuracy mega-graph bug (commit 321884f564). Capture is a
        // contract for stable graphs only: when the capture cannot be made safe
        // (insufficient bump space), abort it. NOTE: DSP callers run with a
        // no-fallback contract — the caller surfaces this error rather than
        // silently degrading to slot-by-slot, so this message must NOT suggest
        // fallback or tuning paths.
        const size_t remainingWorkspace = tl_captureWorkspaceSize - tl_captureWorkspaceOffset;
        DSP_DIAG(MEMORY,
                 "CAPTURE_WORKSPACE_EXHAUSTED: device=%d buffer=%p dataBytes=%lld "
                 "allocBytes=%zu used=%zu/%zu need=%zu remaining=%zu "
                 "sources[data=%zu pointers=%zu pool=%zu extraArgs=%zu] — "
                 "failing capture (unsafe addresses would be baked into the graph)",
                 deviceId, static_cast<void*>(this),
                 static_cast<long long>(getLenInBytes()), allocSize,
                 tl_captureWorkspaceOffset, tl_captureWorkspaceSize,
                 aligned, remainingWorkspace, tl_captureWorkspaceDataBufferBytes,
                 tl_captureWorkspacePointerBytes, tl_captureWorkspacePoolBytes,
                 tl_captureWorkspaceExtraArgsBytes);
        const std::string exhaustionMessage = "CAPTURE_WORKSPACE_EXHAUSTED: capture workspace exhausted "
                        "during CUDA graph capture (need " +
                        std::to_string(aligned) + " bytes, " +
                        std::to_string(tl_captureWorkspaceSize - tl_captureWorkspaceOffset) +
                        " remaining). Capture aborted to avoid baking unsafe addresses.";
        THROW_EXCEPTION(exhaustionMessage.c_str());
      }

      // During CUDA graph capture, allocations MUST use the captured stream.
      // Using nullptr (legacy default stream) causes implicit sync with the captured
      // stream in DEFAULT scheduling mode, invalidating the capture (error 901).
      // LaunchContext is guaranteed to be initialized during capture (we're executing ops).
      // Ground truth on the stream the allocation would otherwise use: the legacy handle reports capturing
      // exactly when touching it now would invalidate a capture (DebugHelper::streamIsBeingCaptured). A
      // region around a non-capturing window keeps the legacy stream; CudaMemoryPool::resolveCaptureStream
      // still maps it to the recorded capture stream while the region flag is set.
      cudaStream_t allocStream = nullptr;
      cudaStream_t legacyProbe = nullptr;
      if (fastStreamIsBeingCaptured(&legacyProbe)) {
        allocStream = captureSafeStreamOrDefault();
      }
      // This allocation is charged getLenInBytes() below: the pool admits that charge
      // against the device's cap (not the padded allocSize).
      memory::tl_cappedAllocationCharge = getLenInBytes();
      _specialBuffer = reinterpret_cast<int8_t*>(
          memory::CudaMemoryPool::getInstance().allocate(allocSize, deviceId, allocStream, &actualDevice));
      if (_specialBuffer == nullptr) {
        THROW_EXCEPTION("[DEVICE] allocation failed");
      }
      void* poolAllocation = reinterpret_cast<void*>(_specialBuffer);
      // If failover landed on a non-peer device, switch to pinned host (UVA-accessible).
      void* specialBuf = poolAllocation;
      actualDevice = handleNonPeerFailover(specialBuf, allocSize, deviceId, actualDevice, "DataBuffer::allocateSpecial");
      _specialBuffer = reinterpret_cast<int8_t*>(specialBuf);
      if (DSP_DIAG_ENABLED(MEMORY)) {
        DSP_DIAG(MEMORY,
                 "DB_ALLOC_SPECIAL: db=%p poolPtr=%p finalPtr=%p bytes=%lld allocBytes=%zu "
                 "requestedDevice=%d actualDevice=%d stream=%p graphExecution=%d",
                 (void*)this, poolAllocation, specialBuf, (long long)getLenInBytes(), allocSize,
                 deviceId, actualDevice, (void*)allocStream, (int)tl_graphExecutionActive);
      }
    } else {
      size_t allocSize = getLenInBytes() + 8;
      DSP_DIAG(MEMORY, "DataBuffer::allocateSpecial via workspace: db=%p ws=%p bytes=%zu",
               (void*)this, (void*)_workspace, allocSize);
      _specialBuffer = reinterpret_cast<int8_t*>(
          _workspace->allocateBytes(memory::MemoryType::DEVICE, allocSize));
      actualDevice = deviceId;  // workspace allocations stay on requested device
    }
    _isOwnerSpecial = true;
    _specialAllocBytes = getLenInBytes() + 8;  // match actual allocation (getLenInBytes() + 8)
    tl_dspAllocBytes += getLenInBytes();
    tl_dspAllocCount++;

    // Store the ACTUAL device where special buffer was allocated, not the requested device
    // This is critical for multi-GPU: failover may allocate on a different GPU
    _deviceId.store(actualDevice);
    _specialDeviceId.store(actualDevice);

#if defined(SD_GCC_FUNCTRACE)
    // Record SPECIAL (device) buffer allocation
    array::DataBufferLifecycleTracker::getInstance().recordAllocation(
        _specialBuffer, getLenInBytes(), getDataType(),
       array::BufferType::SPECIAL, this, _workspace != nullptr);
#endif

    if (_workspace == nullptr) {
      if (isHostResidentSpecialAllocation(_specialBuffer, _specialAllocBytes)) {
        DSP_DIAG(MEMORY,
                 "DataBuffer::allocateSpecial: host-resident special buffer not charged to device MemoryCounter ptr=%p bytes=%zu actualDevice=%d requestedDevice=%d",
                 (void*)_specialBuffer, _specialAllocBytes, actualDevice, deviceId);
      } else {
        memory::chargeDeviceAllocation(actualDevice >= 0 ? actualDevice : deviceId, getLenInBytes());
      }
    }
alloc_done:  // Target for capture-workspace goto (skips pool alloc + counters already set)
    (void)0;  // Empty statement after label (C++ requires statement after label)
  } else if(getLenInBytes() == 0) {
    std::string errorMessage;
    errorMessage += "DataBuffer::allocateSpecial: ";
    errorMessage += "Special buffer is already allocated";
    errorMessage += " or length is 0";
    errorMessage += "Length is: ";
    errorMessage += std::to_string(getLenInBytes());
    errorMessage += "Special buffer is nullptr : ";
    errorMessage += std::to_string(_specialBuffer == nullptr);
    THROW_EXCEPTION(errorMessage.c_str());
  }
}

// Set by NativeDynamicShapePlan::ensureAndSyncStagingBuffers (via RAII guard)
// when performPreReplaySync has already verified `tl_dspWaiterStream` is not
// capturing, resolved its device (`tl_dspWaiterDevice`), and ordered
// `tl_dspWaiterPreOrderedLcStream -> tl_dspWaiterStream`. Deduplicates
// per-input stream-capture/device queries and repeated LC/legacy stream waits
// across the 4+ staged variable inputs of a single replay step.
thread_local cudaStream_t tl_dspWaiterStream = nullptr;
thread_local int tl_dspWaiterDevice = -1;
thread_local cudaStream_t tl_dspWaiterPreOrderedLcStream = nullptr;
thread_local bool tl_dspWaiterLegacyOrdered = false;

void DataBuffer::waitForSpecialWriteEvent(void* streamPtr) const {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(streamPtr);
  // Fast path: caller (DSP staging pass) already confirmed non-capturing stream
  // and resolved its owning device.
  int copyDevice = -1;
  if (tl_dspWaiterStream != nullptr && stream == tl_dspWaiterStream && tl_dspWaiterDevice >= 0) {
    copyDevice = tl_dspWaiterDevice;
  } else {
    // Write events are never recorded during capture (recordSpecialWriteEvent), so this one predates
    // any capture on `stream`. A capturing stream cannot wait on it: the wait fails with
    // cudaErrorStreamCaptureIsolation and invalidates the capture. An external wait node is no
    // answer either, since the event dies with this buffer while the graph lives on.
    if (fastStreamIsBeingCaptured(&stream)) return;
    // Copies are consumers too. Order them after the producer/use streams, not only after
    // previous copies that happened to publish a write event. This also prevents a write
    // into an allocation while a copy on another stream is still reading it.
    int currentDevice = -1;
    auto deviceErr = cudaGetDevice(&currentDevice);
    if (deviceErr != cudaSuccess)
      throwCudaStatus("DataBuffer::waitForSpecialWriteEvent: cudaGetDevice failed", deviceErr);
    copyDevice = streamDevice(stream, currentDevice, "DataBuffer::waitForSpecialWriteEvent");
  }
  orderStreamAfterUses(streamPtr, copyDevice, /*forFree=*/false);
  if (!_writeEventRecorded.load(std::memory_order_acquire) || _writeEvent == nullptr) return;
  if (isConcreteCudaStream(stream) && writeEventStreamCache().lookup(_writeEvent) == stream) return;
  auto err = cudaStreamWaitEvent(stream, reinterpret_cast<cudaEvent_t>(_writeEvent), 0);
  if (err != cudaSuccess) {
    throwCudaStatus("DataBuffer::waitForSpecialWriteEvent: cudaStreamWaitEvent failed", err);
  }
}

void DataBuffer::recordSpecialWriteEvent(void* streamPtr) const {
  // This event protects copy accesses, including a source read, without changing
  // the freshness counters. DSP TLS is not evidence of stream capture: eager
  // slot execution and replay gaps must still publish their copy-read lifetime.
  // Skipping this unconditionally during DSP execution (trusting tl_dspExecutionStream
  // ordering alone) would silently drop that publication; the device-drift hazard that
  // motivated such a skip is instead fixed below by deriving targetDevice from the
  // stream itself (streamDevice()), not from a possibly-stale _deviceId tag.

  // Per-buffer events are skipped on a capturing stream: a record there belongs to the
  // capture, and an eager wait on it later would cross the capture boundary.
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(streamPtr);
  if (fastStreamIsBeingCaptured(&stream)) {
    return;
  }

  int currentDevice = 0;
  int targetDevice = 0;
  if (cachedCudaDeviceCount() == 1) {
    currentDevice = 0;
    targetDevice = 0;
  } else if (tl_dspWaiterStream != nullptr && stream == tl_dspWaiterStream && tl_dspWaiterDevice >= 0) {
    auto devErr = cudaGetDevice(&currentDevice);
    if (devErr != cudaSuccess) {
      throwCudaStatus("DataBuffer::recordSpecialWriteEvent: cudaGetDevice failed", devErr);
    }
    targetDevice = tl_dspWaiterDevice;
  } else {
    auto devErr = cudaGetDevice(&currentDevice);
    if (devErr != cudaSuccess) {
      throwCudaStatus("DataBuffer::recordSpecialWriteEvent: cudaGetDevice failed", devErr);
    }
    // Events belong to the actual copy stream, not the allocation's affinity tag.
    targetDevice = streamDevice(stream, currentDevice, "DataBuffer::recordSpecialWriteEvent");
  }
  CopyDeviceScope restore{currentDevice, currentDevice != targetDevice};
  if (currentDevice != targetDevice) {
    auto setErr = cudaSetDevice(targetDevice);
    if (setErr != cudaSuccess)
      throwCudaStatus("DataBuffer::recordSpecialWriteEvent: cudaSetDevice failed", setErr);
  }
  // Preserve all previously published accesses before re-recording/replacing the
  // event. A cross-device wait consumes the old record, even after its destruction.
  // Skip the wait when re-recording on the exact same concrete FIFO stream (already ordered).
  const bool concreteStream = isConcreteCudaStream(stream);
  if (_writeEvent != nullptr && _writeEventRecorded.load(std::memory_order_acquire)) {
    if (!concreteStream || writeEventStreamCache().lookup(_writeEvent) != stream) {
      auto waitErr = cudaStreamWaitEvent(stream, reinterpret_cast<cudaEvent_t>(_writeEvent), 0);
      if (waitErr != cudaSuccess)
        throwCudaStatus("DataBuffer::recordSpecialWriteEvent: previous access wait failed", waitErr);
    }
  }

  int eventDevice = _writeEventDeviceId.load(std::memory_order_acquire);
  if (_writeEvent != nullptr && eventDevice != targetDevice) {
    writeEventStreamCache().erase(_writeEvent);
    // Event is on wrong device — destroy on its original device and recreate
    if (eventDevice >= 0 && eventDevice != targetDevice) {
      auto switchErr = cudaSetDevice(eventDevice);
      if (switchErr != cudaSuccess)
        throwCudaStatus("DataBuffer::recordSpecialWriteEvent: event device switch failed", switchErr);
      cudaEventDestroy(reinterpret_cast<cudaEvent_t>(_writeEvent));
      auto restoreErr = cudaSetDevice(targetDevice);
      if (restoreErr != cudaSuccess)
        throwCudaStatus("DataBuffer::recordSpecialWriteEvent: copy device restore failed", restoreErr);
    } else {
      cudaEventDestroy(reinterpret_cast<cudaEvent_t>(_writeEvent));
    }
    _writeEvent = nullptr;
    _writeEventRecorded.store(false, std::memory_order_release);
    _writeEventDeviceId.store(-1, std::memory_order_release);
  }

  if (_writeEvent == nullptr) {
    cudaEvent_t evt = nullptr;
    auto createErr = cudaEventCreateWithFlags(&evt, cudaEventDisableTiming);
    if (createErr != cudaSuccess) {
      throwCudaStatus("DataBuffer::recordSpecialWriteEvent: cudaEventCreateWithFlags failed", createErr);
    }
    _writeEvent = reinterpret_cast<void*>(evt);
    _writeEventDeviceId.store(targetDevice, std::memory_order_release);
  }

  auto recordErr = cudaEventRecord(reinterpret_cast<cudaEvent_t>(_writeEvent), stream);
  if (recordErr != cudaSuccess) {
    throwCudaStatus("DataBuffer::recordSpecialWriteEvent: cudaEventRecord failed", recordErr);
  }
  writeEventStreamCache().set(_writeEvent, concreteStream ? stream : nullptr);
  _writeEventRecorded.store(true, std::memory_order_release);
}

void DataBuffer::clearSpecialWriteEvent() const {
  if (_writeEvent == nullptr) return;
  writeEventStreamCache().erase(_writeEvent);

  int currentDevice = -1;
  bool switchedDevice = false;
  int eventDevice = _writeEventDeviceId.load(std::memory_order_acquire);
  if (cudaGetDevice(&currentDevice) == cudaSuccess && eventDevice >= 0 && currentDevice != eventDevice) {
    if (cudaSetDevice(eventDevice) == cudaSuccess) {
      switchedDevice = true;
    }
  }
  cudaEventDestroy(reinterpret_cast<cudaEvent_t>(_writeEvent));
  if (switchedDevice && currentDevice >= 0) {
    cudaSetDevice(currentDevice);
  }
  _writeEvent = nullptr;
  _writeEventRecorded.store(false, std::memory_order_release);
  _writeEventDeviceId.store(-1, std::memory_order_release);
}

////////////////////////////////////////////////////////////////////////
namespace {

// A read of the primary (host) buffer that is still in flight as the SOURCE of an async device
// copy (an H2D upload: DataBuffer::syncToSpecial's eager branch, DataBuffer::copyBufferFrom,
// DataBuffer::memcpyWithT) is tracked here, deliberately apart from DataBuffer's own
// _primaryPendingEvent/_primaryPendingRecorded (DataBuffer.h). That pair documents a single,
// different contract: a device->host copy WRITING INTO primary (checkpoint_offload.cu's
// checkpointOffloadD2H is the only producer). The two cannot share state: a pending WRITE must be
// waited on before anything reads the not-yet-landed host bytes (a real hazard for
// DataBuffer::syncToSpecial's capture-time host snapshot and DataBuffer::expand's host memcpy of
// the old primary). Recording a read into the write-only fields left _primaryPendingRecorded true
// for buffers that were never actually in a write hazard, and the capture-time waits above then
// called the host-blocking waitPrimaryPending() while a CUDA graph was capturing — illegal (error
// 900, "operation not permitted when stream is capturing") no matter which stream or event is
// being waited on.
//
// A pending read never conflicts with ANOTHER read (two concurrent readers of the same host bytes
// are always safe), but it DOES conflict with a later host WRITE into the same primary
// (write-after-read): DataBuffer::syncToPrimary's D2H landing into primary, and
// DataBuffer::setToZeroBuffers' host memset both order after (outside capture) or fail closed
// (under capture) against an entry here, the same way they already do against the write-only
// event. This hazard is real only because the primary can be pinned/page-locked
// (CudaMemoryPool::registerHostAllocation, the cudaMallocHost non-peer failover in this file) —
// pinned memory is what makes the H2D copy that recorded the read genuinely asynchronous. An
// unpinned/pageable source is fully consumed by cudaMemcpyAsync before the call returns, so there
// is nothing left to race for that case, but this table does not try to tell the two apart; it
// always tracks the read and lets the consultation sites above pay the (cheap, rare) cost of an
// event wait outside capture.
//
// Freeing the primary is the other consumer: it is consulted only outside capture (a capturing
// thread cannot wait on anything, same as the write-only event above). During capture, recording
// is a no-op — exactly like DataBuffer::recordPrimaryPendingEvent — and nothing here is ever
// waited on either: the existing deferred-retirement path (CudaMemoryPool::prepareCaptureRetirement,
// see DataBuffer::expand) already keeps the backing memory alive well past the point a same-buffer
// async read could still be in flight.
std::mutex g_primaryReadPendingMutex;
// A CUDA event belongs to the device that was current when it was created, and only streams on that device
// can record it, so each pending read keeps its event's device.
struct PrimaryReadPending {
  cudaEvent_t event = nullptr;
  int device = -1;
};
std::unordered_map<const sd::DataBuffer*, PrimaryReadPending> g_primaryReadPendingEvents;

void recordPrimaryReadPending(const sd::DataBuffer* buffer, cudaStream_t stream) {
  if (buffer == nullptr || stream == nullptr || fastStreamIsBeingCaptured(&stream)) return;
  // The stream belongs to the current device: every caller issues its copy on `stream` from that device.
  int device = -1;
  auto deviceErr = cudaGetDevice(&device);
  if (deviceErr != cudaSuccess) {
    sd::throwCudaStatus("DataBuffer::recordPrimaryReadPending: cudaGetDevice failed", deviceErr);
  }
  // Held for the whole lookup-or-create-then-record: this is a use-after-free guard (the eventual
  // free/overwrite waits on whatever ends up in the map), so a lost race that lets two threads
  // each create an event and one silently overwrite/leak the other's is not acceptable here the
  // way it is for a pure perf cache.
  std::lock_guard<std::mutex> lock(g_primaryReadPendingMutex);
  auto it = g_primaryReadPendingEvents.find(buffer);
  if (it != g_primaryReadPendingEvents.end() && it->second.device != device) {
    // A read from another device (a cross-device copy sourcing this primary) cannot record the earlier
    // device's event. Order this stream after that earlier read on the GPU, so the replacement event below
    // still covers it, then retire the old event (destroying a recorded event is deferred by the driver).
    auto chainErr = cudaStreamWaitEvent(stream, it->second.event, 0);
    if (chainErr != cudaSuccess) {
      sd::throwCudaStatus("DataBuffer::recordPrimaryReadPending: cross-device read chaining failed", chainErr);
    }
    cudaEventDestroy(it->second.event);
    g_primaryReadPendingEvents.erase(it);
    it = g_primaryReadPendingEvents.end();
  }
  cudaEvent_t event = (it != g_primaryReadPendingEvents.end()) ? it->second.event : nullptr;
  if (event == nullptr) {
    auto createErr = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    if (createErr != cudaSuccess) {
      sd::throwCudaStatus("DataBuffer::recordPrimaryReadPending: cudaEventCreateWithFlags failed", createErr);
    }
    g_primaryReadPendingEvents[buffer] = PrimaryReadPending{event, device};
  }
  auto recordErr = cudaEventRecord(event, stream);
  if (recordErr != cudaSuccess) {
    sd::throwCudaStatus("DataBuffer::recordPrimaryReadPending: cudaEventRecord failed", recordErr);
  }
}

// Whether `buffer` currently has a recorded, unsettled read pending. Used by the write-into-primary
// sites to fail closed under capture instead of attempting an illegal host sync.
bool hasPrimaryReadPending(const sd::DataBuffer* buffer) {
  if (buffer == nullptr) return false;
  std::lock_guard<std::mutex> lock(g_primaryReadPendingMutex);
  return g_primaryReadPendingEvents.find(buffer) != g_primaryReadPendingEvents.end();
}

// Settles (and drops) any pending read on `buffer` before its primary storage is freed,
// reallocated, or overwritten by a host write. Outside capture only — see the table comment
// above; a no-op during capture, deliberately never throws (called from free/detach/destructor
// paths, and from the write-into-primary sites, which check hasPrimaryReadPending() themselves
// under capture rather than relying on this to fail closed).
void clearPrimaryReadPending(const sd::DataBuffer* buffer) {
  if (buffer == nullptr) return;
  // No stream here: ground truth on the stream capture would record into (TLS-resolved). A live gap or
  // pre-begin window inside a capture region is not capturing, so the pending read is settled there.
  cudaStream_t captureRecordStream = sd::DebugHelper::currentCaptureStream();
  if (captureRecordStream != nullptr && fastStreamIsBeingCaptured(&captureRecordStream)) return;
  cudaEvent_t event = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_primaryReadPendingMutex);
    auto it = g_primaryReadPendingEvents.find(buffer);
    if (it == g_primaryReadPendingEvents.end()) return;
    event = it->second.event;
    g_primaryReadPendingEvents.erase(it);
  }
  // Free/detach/write path: never throws, matching DataBuffer::clearPrimaryPendingEvent's own
  // non-throwing report of the same condition on the write-only event.
  auto syncErr = cudaEventSynchronize(event);
  if (syncErr != cudaSuccess) {
    sd_printf("DataBuffer::clearPrimaryReadPending: cudaEventSynchronize failed: %s\n",
              cudaGetErrorString(syncErr));
    cudaGetLastError();
  }
  cudaEventDestroy(event);
}

}  // namespace

// Primary-pending event: an async device->host copy into the primary buffer that may still be in
// flight (checkpoint_offload_d2h ticks the primary current when it enqueues the copy). Host readers
// wait on it lazily in syncToPrimary, GPU consumers of the host bytes wait on it with
// cudaStreamWaitEvent, and frees/reallocations of the primary retire it first.
void DataBuffer::recordPrimaryPendingEvent(void* streamPtr) const {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(streamPtr);
  // A copy recorded into a capture runs only at replay; an eager event recorded there would
  // belong to the capture and could never be waited on eagerly. Replayed results reach the
  // host through the normal syncToPrimary path.
  if (fastStreamIsBeingCaptured(&stream)) return;

  int currentDevice = -1;
  auto devErr = cudaGetDevice(&currentDevice);
  if (devErr != cudaSuccess) {
    throwCudaStatus("DataBuffer::recordPrimaryPendingEvent: cudaGetDevice failed", devErr);
  }
  // The event must be created on, and recorded into, the copy stream's own device.
  const int targetDevice = streamDevice(stream, currentDevice, "DataBuffer::recordPrimaryPendingEvent");
  CopyDeviceScope restore{currentDevice, currentDevice != targetDevice};
  if (currentDevice != targetDevice) {
    auto setErr = cudaSetDevice(targetDevice);
    if (setErr != cudaSuccess) {
      throwCudaStatus("DataBuffer::recordPrimaryPendingEvent: cudaSetDevice failed", setErr);
    }
  }

  // An earlier copy into the same host bytes that has not been waited on yet: order this stream
  // after it before the event is re-recorded, so the new event covers both copies (cross-device
  // event waits are legal; no host sync).
  if (_primaryPendingEvent != nullptr && _primaryPendingRecorded.load(std::memory_order_acquire)) {
    auto chainErr = cudaStreamWaitEvent(stream, reinterpret_cast<cudaEvent_t>(_primaryPendingEvent), 0);
    if (chainErr != cudaSuccess) {
      throwCudaStatus("DataBuffer::recordPrimaryPendingEvent: cudaStreamWaitEvent(previous copy) failed", chainErr);
    }
  }

  const int eventDevice = _primaryPendingEventDeviceId.load(std::memory_order_acquire);
  if (_primaryPendingEvent != nullptr && eventDevice != targetDevice) {
    // The wait above already captured the old record; the event can be released on its device
    // (CUDA defers the release until outstanding work on it completes).
    if (eventDevice >= 0 && cudaSetDevice(eventDevice) == cudaSuccess) {
      cudaEventDestroy(reinterpret_cast<cudaEvent_t>(_primaryPendingEvent));
      auto backErr = cudaSetDevice(targetDevice);
      if (backErr != cudaSuccess) {
        throwCudaStatus("DataBuffer::recordPrimaryPendingEvent: cudaSetDevice(copy device) failed", backErr);
      }
    } else {
      cudaEventDestroy(reinterpret_cast<cudaEvent_t>(_primaryPendingEvent));
    }
    _primaryPendingEvent = nullptr;
    _primaryPendingRecorded.store(false, std::memory_order_release);
    _primaryPendingEventDeviceId.store(-1, std::memory_order_release);
  }

  if (_primaryPendingEvent == nullptr) {
    cudaEvent_t evt = nullptr;
    auto createErr = cudaEventCreateWithFlags(&evt, cudaEventDisableTiming);
    if (createErr != cudaSuccess) {
      throwCudaStatus("DataBuffer::recordPrimaryPendingEvent: cudaEventCreateWithFlags failed", createErr);
    }
    _primaryPendingEvent = reinterpret_cast<void*>(evt);
    _primaryPendingEventDeviceId.store(targetDevice, std::memory_order_release);
  }

  auto recordErr = cudaEventRecord(reinterpret_cast<cudaEvent_t>(_primaryPendingEvent), stream);
  if (recordErr != cudaSuccess) {
    throwCudaStatus("DataBuffer::recordPrimaryPendingEvent: cudaEventRecord failed", recordErr);
  }
  _primaryPendingRecorded.store(true, std::memory_order_release);
}

void DataBuffer::waitPrimaryPending() const {
  if (!_primaryPendingRecorded.load(std::memory_order_acquire)) return;
  if (_primaryPendingEvent == nullptr) {
    _primaryPendingRecorded.store(false, std::memory_order_release);
    return;
  }
  // Blocks only on this one copy (not the device, not the stream). An event of any device can be
  // synchronized from whichever device is current.
  auto err = cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(_primaryPendingEvent));
  if (err != cudaSuccess) {
    throwCudaStatus("DataBuffer::waitPrimaryPending: cudaEventSynchronize failed (the device->host copy "
                    "into the primary buffer did not complete)", err);
  }
  _primaryPendingRecorded.store(false, std::memory_order_release);
}

void DataBuffer::orderStreamAfterPrimaryPending(void* streamPtr) const {
  if (!_primaryPendingRecorded.load(std::memory_order_acquire) || _primaryPendingEvent == nullptr) return;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(streamPtr);
  if (fastStreamIsBeingCaptured(&stream)) {
    // A capturing stream cannot wait on an eager event (cudaErrorStreamCaptureIsolation, and the
    // event dies with this buffer while the graph lives on) — and the capturing thread cannot
    // settle it host-side either (cudaEventSynchronize is error 900, "operation not permitted
    // when stream is capturing", regardless of which event is being waited on). A pending
    // device->host write into this primary that is still unsettled here is a real hazard for
    // whatever is about to read those host bytes on a capturing stream: fail closed instead of
    // doing either illegal thing. The caller must settle it (any op that triggers
    // waitPrimaryPending()) before capture begins.
    if (_primaryPendingRecorded.load(std::memory_order_acquire)) {
      THROW_EXCEPTION(
          "DataBuffer::orderStreamAfterPrimaryPending: a device->host copy is still landing in "
          "the primary buffer while a CUDA graph is being captured. Settle it (host read, or any "
          "op that triggers waitPrimaryPending()) before capture begins.");
    }
    return;
  }
  auto err = cudaStreamWaitEvent(stream, reinterpret_cast<cudaEvent_t>(_primaryPendingEvent), 0);
  if (err != cudaSuccess) {
    throwCudaStatus("DataBuffer::orderStreamAfterPrimaryPending: cudaStreamWaitEvent failed", err);
  }
}

void DataBuffer::clearPrimaryPendingEvent() const {
  // This is the single function every free/detach/reset/destructor path (impl/DataBuffer.cpp)
  // already calls to retire the primary-pending state before the primary can be released or
  // reassigned — so it also retires the separate read-pending side-table entry (see its
  // definition above) for this buffer, keeping both mechanisms' cleanup in the same place.
  clearPrimaryReadPending(this);

  if (_primaryPendingEvent == nullptr) {
    _primaryPendingRecorded.store(false, std::memory_order_release);
    return;
  }
  // Free/detach/reset path: never throws. The host bytes may be released right after this, so a
  // copy still writing into them must land first — but never host-sync from inside an active
  // capture (cudaEventSynchronize there is error 900). Leave the event recorded and skip the sync;
  // the next non-capturing call to this function (or to waitPrimaryPending) retires it instead.
  if (_primaryPendingRecorded.load(std::memory_order_acquire)) {
    cudaStream_t captureRecordStream = DebugHelper::currentCaptureStream();
    if (captureRecordStream != nullptr && fastStreamIsBeingCaptured(&captureRecordStream)) {
      sd_printf("DataBuffer::clearPrimaryPendingEvent: skipping host sync of a pending "
                "device->host copy while a CUDA graph is capturing; deferred.\n");
      return;
    }
    auto syncErr = cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(_primaryPendingEvent));
    if (syncErr != cudaSuccess) {
      sd_printf("DataBuffer::clearPrimaryPendingEvent: cudaEventSynchronize failed: %s\n",
                cudaGetErrorString(syncErr));
      cudaGetLastError();
    }
  }

  int currentDevice = -1;
  bool switchedDevice = false;
  const int eventDevice = _primaryPendingEventDeviceId.load(std::memory_order_acquire);
  if (cudaGetDevice(&currentDevice) == cudaSuccess && eventDevice >= 0 && currentDevice != eventDevice) {
    if (cudaSetDevice(eventDevice) == cudaSuccess) {
      switchedDevice = true;
    }
  }
  cudaEventDestroy(reinterpret_cast<cudaEvent_t>(_primaryPendingEvent));
  if (switchedDevice && currentDevice >= 0) {
    cudaSetDevice(currentDevice);
  }
  _primaryPendingEvent = nullptr;
  _primaryPendingRecorded.store(false, std::memory_order_release);
  _primaryPendingEventDeviceId.store(-1, std::memory_order_release);
}

////////////////////////////////////////////////////////////////////////
// Stream-ordered lifetime of the special buffer.
//
// Every device use is ticked through readSpecial()/writeSpecial() right after the work is issued.
// noteSpecialUse() records the launching stream; frees and host readbacks then order their own
// stream after every recorded use with event waits. The host never blocks for a free, and a
// readback waits for its own stream only.
namespace {

// Device of a stream that is not capturing (pseudo handles: the current device); -1 on failure.
int queryStreamDevice(cudaStream_t stream) {
  int device = -1;
  if (stream == nullptr || stream == cudaStreamPerThread || stream == cudaStreamLegacy) {
    return cudaGetDevice(&device) == cudaSuccess ? device : -1;
  }
  if (const cudaError_t sgdErr = sd::cudaStreamGetDeviceCompat(stream, &device); sgdErr != cudaSuccess) {
    DSP_DIAG(STREAM_SYNC, "queryStreamDevice: cudaStreamGetDevice failed err=%d (%s)",
             (int)sgdErr, cudaGetErrorString(sgdErr));
    cudaGetLastError();
    return -1;
  }
  return device;
}

// Whether this thread's launches currently go to a plan-owned stream: DSP replay gap ops (the gap
// stream), graph capture, or a composite capture region. Plan-owned streams can be destroyed with
// the plan, so their handles are never recorded; DSP end publishes that work to the legacy stream
// and the thread's launch stream (platformEndExecution). Slot-by-slot DSP execution merely pins
// tl_dspExecutionStream (the free stream) while kernels still launch on the thread's exec stream,
// so those uses ARE recorded — that is what orders the DSP free stream after them.
SD_INLINE bool onPlanOwnedStreams() {
  // Region (not ground truth): plan-owned streams must stay unrecorded for the whole region.
  // currentCaptureStream() != nullptr is the composite stream or the per-group stream, read only here
  // through the routing helper.
  return tl_dspReplayActive || tl_dspGapStream != nullptr ||
         DebugHelper::inCaptureRegion() || DebugHelper::currentCaptureStream() != nullptr;
}

// A free from a thread without launch buffers for `device` goes on a process-lifetime per-device
// stream, never on cudaStreamPerThread. The per-thread stream lives as long as the calling OS
// thread: libcuda tears it down in its own thread-exit (TSD) destructor, after the thread_local
// destructors ThreadCudaHandleRetirement covers. A free ordered after an in-flight cross-device
// copy (staged through host when the devices have no peer access) left that teardown waiting on
// the copy while holding a driver lock every other CUDA caller then spun on, so the process
// deadlocked at exit. Peer and non-peer copies reach this path the same way, and nothing here
// depends on peer access. These streams are only ordered with event waits, as before; the
// tradeoff is that context-less frees on one device serialize on one stream. The table is leaked
// on purpose, like the random registry's service streams, so neither a thread exit nor static
// destruction can destroy a stream with frees still queued on it.
struct ContextlessFreeStreams {
  std::mutex mutex;
  std::vector<cudaStream_t> streams;
};

cudaStream_t contextlessFreeStream(int device) {
  static auto* table = new ContextlessFreeStreams();
  constexpr const char* caller = "DataBuffer: context-less free stream";
  if (device < 0) THROW_EXCEPTION("DataBuffer: context-less free on an unknown device");
  std::lock_guard<std::mutex> lock(table->mutex);
  if (table->streams.size() <= static_cast<size_t>(device)) table->streams.resize(device + 1, nullptr);
  if (table->streams[device] != nullptr) return table->streams[device];
  int currentDevice = -1;
  auto err = cudaGetDevice(&currentDevice);
  if (err != cudaSuccess) throwCudaStatus(caller, err);
  CopyDeviceScope restore{currentDevice, currentDevice != device};
  if (currentDevice != device) {
    err = cudaSetDevice(device);
    if (err != cudaSuccess) throwCudaStatus(caller, err);
  }
  cudaStream_t stream = nullptr;
  err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
  if (err != cudaSuccess) throwCudaStatus(caller, err);
  table->streams[device] = stream;
  return stream;
}

// The stream this thread issues work on for `device`, which must be current: the DSP execution
// stream (frees only, the same priority as CudaMemoryPool's null-stream resolution), else the DSP
// gap stream, else this thread's ContextBuffers exec stream. When this thread has no launch
// buffers for `device` yet (they are not created just for this) or the candidate belongs to
// another device (a secondary-device ContextBuffers slot can hold a device-0 stream), a free goes
// to contextlessFreeStream and a readback to the per-thread stream, which is host-waited and so
// leaves no work pending at thread exit. A capturing candidate is still returned as-is for a free
// (CudaMemoryPool defers frees on a capturing stream).
cudaStream_t threadStreamForDevice(int device, bool forFree) {
  cudaStream_t stream = nullptr;
  int knownDevice = -1;
  if (forFree && tl_dspExecutionStream != nullptr) {
    stream = reinterpret_cast<cudaStream_t>(tl_dspExecutionStream);
  } else if (tl_dspGapStream != nullptr) {
    stream = tl_dspGapStream;
  } else {
    auto& buffers = contextBuffersForCurrentDevice();
    if (!buffers.isInitialized()) return forFree ? contextlessFreeStream(device) : cudaStreamPerThread;
    auto* streamPtr = reinterpret_cast<cudaStream_t*>(buffers.execStream());
    if (streamPtr != nullptr) stream = *streamPtr;
    knownDevice = buffers.deviceId();
  }
  if (stream == nullptr) return forFree ? contextlessFreeStream(device) : cudaStreamPerThread;
  if (fastStreamIsBeingCaptured(&stream)) return forFree ? stream : cudaStreamPerThread;
  if (knownDevice < 0) knownDevice = queryStreamDevice(stream);
  if (knownDevice == device) return stream;
  return forFree ? contextlessFreeStream(device) : cudaStreamPerThread;
}

}  // namespace

void DataBuffer::noteSpecialUse() const {
  if (_specialBuffer == nullptr) return;
  if (onPlanOwnedStreams()) {
    if (!_untrackedUse.load(std::memory_order_relaxed)) {
      _untrackedUse.store(true, std::memory_order_relaxed);
    }
    return;
  }
  // Every launch on this thread (LaunchContext::getCudaStream) went to this stream.
  auto& buffers = contextBuffersForCurrentDevice();
  auto* streamPtr = buffers.isInitialized() ? reinterpret_cast<cudaStream_t*>(buffers.execStream()) : nullptr;
  if (streamPtr == nullptr || *streamPtr == nullptr) {
    _untrackedUse.store(true, std::memory_order_relaxed);
    return;
  }
  const cudaStream_t stream = *streamPtr;
  void* const handle = reinterpret_cast<void*>(stream);
  if (_lastUseStream.load(std::memory_order_acquire) == handle) return;

  std::lock_guard<std::mutex> lock(_useStreamsMutex);
  for (int i = 0; i < _useStreamCount; i++) {
    if (_useStreams[i] == handle) {
      _lastUseStream.store(handle, std::memory_order_release);
      return;
    }
  }
  const int device = buffers.deviceId() >= 0 ? buffers.deviceId() : queryStreamDevice(stream);
  if (_useStreamCount == kUseStreamSlots) {
    // Fold the oldest stream into this one: `stream` waits for everything issued to it so far, so
    // ordering after `stream` still covers those uses.
    auto oldest = reinterpret_cast<cudaStream_t>(_useStreams[0]);
    cudaStream_t newestStream = stream;
    const bool capturing = fastStreamIsBeingCaptured(&oldest) || fastStreamIsBeingCaptured(&newestStream);
    cudaError_t err = cudaErrorStreamCaptureUnsupported;
    if (!capturing) {
      const int oldestDevice = _useStreamDevices[0] >= 0 ? _useStreamDevices[0] : queryStreamDevice(oldest);
      err = tl_streamOrderEvents.tryOrderOn(oldest, oldestDevice, stream, device);
    }
    if (err != cudaSuccess) {
      if (!capturing) {
        // Event creation/record failed: the context is faulted. Dropping the oldest stream
        // unordered would let a free or readback race it.
        failStreamOrdering("DataBuffer::noteSpecialUse: ordering the newest use stream after the folded one failed",
                           err);
      } else {
        // A capturing stream cannot be ordered against eager work; fall back to the legacy-stream
        // ordering that untracked uses get.
        _untrackedUse.store(true, std::memory_order_relaxed);
      }
    }
    for (int i = 1; i < kUseStreamSlots; i++) {
      _useStreams[i - 1] = _useStreams[i];
      _useStreamDevices[i - 1] = _useStreamDevices[i];
    }
    _useStreamCount--;
  }
  _useStreams[_useStreamCount] = handle;
  _useStreamDevices[_useStreamCount] = device;
  _useStreamCount++;
  _lastUseStream.store(handle, std::memory_order_release);
}

void DataBuffer::orderStreamAfterUses(void* streamHandle, int device, bool forFree) const {
  const cudaStream_t waiter = reinterpret_cast<cudaStream_t>(streamHandle);
  const bool dspPreOrderedWaiter =
      !forFree && tl_dspWaiterStream != nullptr && waiter == tl_dspWaiterStream && tl_dspWaiterDevice == device;
  // A capturing stream cannot wait on eager work (cudaErrorStreamCaptureIsolation would
  // invalidate the capture). Nothing captured has run yet, so the recorded uses stay recorded.
  if (!dspPreOrderedWaiter) {
    cudaStream_t waiterProbe = waiter;
    if (fastStreamIsBeingCaptured(&waiterProbe)) return;
  }

  std::lock_guard<std::mutex> lock(_useStreamsMutex);
  for (int i = 0; i < _useStreamCount; i++) {
    const auto use = reinterpret_cast<cudaStream_t>(_useStreams[i]);
    if (use == waiter) continue;
    if (dspPreOrderedWaiter && tl_dspWaiterPreOrderedLcStream != nullptr &&
        use == tl_dspWaiterPreOrderedLcStream) {
      continue;
    }
    // Thread launch streams are never captured in this runtime (captures run on plan-owned
    // streams under the capture thread-locals); a capturing one cannot be recorded on.
    cudaStream_t useProbe = use;
    if (fastStreamIsBeingCaptured(&useProbe)) continue;
    const int useDevice = _useStreamDevices[i] >= 0 ? _useStreamDevices[i] : queryStreamDevice(use);
    auto err = tl_streamOrderEvents.tryOrderOn(use, useDevice, waiter, device);
    // Only reachable with a faulted context; the waiter would reuse or read memory `use` may
    // still access.
    if (err != cudaSuccess) failStreamOrdering("DataBuffer::orderStreamAfterUses: ordering after a use stream failed", err);
  }

  if (forFree) {
    for (int i = 0; i < _useStreamCount; i++) {
      _useStreams[i] = nullptr;
      _useStreamDevices[i] = -1;
    }
    _useStreamCount = 0;
    _lastUseStream.store(nullptr, std::memory_order_release);
    _untrackedUse.store(false, std::memory_order_relaxed);
    return;
  }

  // A read of a buffer whose writers are unknown (no recorded use) or include plan-owned streams:
  // order after the legacy stream, which DSP end and every blocking stream publish to. GPU-side
  // event wait; the host still waits for `waiter` only.
  // Within one DSP staging pass, ordering `cudaStreamLegacy -> waiter` once covers every staged
  // input in that pass (nothing issues to `cudaStreamLegacy` between staged inputs).
  if (_useStreamCount == 0 || _untrackedUse.load(std::memory_order_relaxed)) {
    if (!(dspPreOrderedWaiter && tl_dspWaiterLegacyOrdered)) {
      auto err = tl_streamOrderEvents.tryOrderOn(cudaStreamLegacy, device, waiter, device);
      if (err != cudaSuccess)
        failStreamOrdering("DataBuffer::orderStreamAfterUses: ordering after the legacy stream failed", err);
      if (dspPreOrderedWaiter) {
        tl_dspWaiterLegacyOrdered = true;
      }
    }
  }
}

void* DataBuffer::prepareSpecialFree(int device, void* callerStream) const {
  // Never throws or host-waits: an ordering fault is recorded (takeSpecialFreeFault) and the
  // caller keeps the block.
  const SpecialFreeScope freeScope;
  cudaStream_t freeStream = nullptr;
  if (callerStream != nullptr) {
    const cudaStream_t requested = *reinterpret_cast<cudaStream_t*>(callerStream);
    // streamIsBeingCaptured first: querying a capturing stream's device would invalidate its capture.
    cudaStream_t requestedProbe = requested;
    if (requested != nullptr && (fastStreamIsBeingCaptured(&requestedProbe) || queryStreamDevice(requested) == device))
      freeStream = requested;
  }
  if (freeStream == nullptr) freeStream = threadStreamForDevice(device, /*forFree=*/true);
  // CudaMemoryPool defers a free on a capturing stream; nothing to order yet.
  if (fastStreamIsBeingCaptured(&freeStream)) return reinterpret_cast<void*>(freeStream);

  if (_writeEventRecorded.load(std::memory_order_acquire) && _writeEvent != nullptr) {
    auto err = cudaStreamWaitEvent(freeStream, reinterpret_cast<cudaEvent_t>(_writeEvent), 0);
    if (err != cudaSuccess)
      failStreamOrdering("DataBuffer::prepareSpecialFree: free-stream wait on the write event failed", err);
  }
  // Uses under the plan thread-locals are not recorded (their stream may be plan-owned). The eager
  // ones that did not go to the gap stream (a gap op of a DSP replay without a gap stream) went to
  // this thread's exec stream: order the free after it (orderStreamAfterUses clears the flag).
  if (_untrackedUse.load(std::memory_order_relaxed)) {
    auto& buffers = contextBuffersForCurrentDevice();
    auto* execPtr = buffers.isInitialized() ? reinterpret_cast<cudaStream_t*>(buffers.execStream()) : nullptr;
    const cudaStream_t exec = execPtr != nullptr ? *execPtr : nullptr;
    cudaStream_t execProbe = exec;
    if (exec != nullptr && exec != freeStream && !fastStreamIsBeingCaptured(&execProbe)) {
      const int execDevice = buffers.deviceId() >= 0 ? buffers.deviceId() : queryStreamDevice(exec);
      auto err = tl_streamOrderEvents.tryOrderOn(exec, execDevice, freeStream, device);
      if (err != cudaSuccess)
        failStreamOrdering("DataBuffer::prepareSpecialFree: ordering after the thread exec stream failed", err);
    }
  }
  orderStreamAfterUses(reinterpret_cast<void*>(freeStream), device, /*forFree=*/true);

  // Gap ops of a DSP replay ran on the gap stream; when it is not the free stream, carry it over.
  if (tl_dspGapStream != nullptr && tl_dspGapStream != freeStream &&
      !fastStreamIsBeingCaptured(&tl_dspGapStream)) {
    auto err = tl_streamOrderEvents.tryOrderOn(tl_dspGapStream, queryStreamDevice(tl_dspGapStream), freeStream,
                                               device);
    if (err != cudaSuccess)
      failStreamOrdering("DataBuffer::prepareSpecialFree: ordering after the DSP gap stream failed", err);
  }
  return reinterpret_cast<void*>(freeStream);
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::syncToPrimary(const LaunchContext* context, const bool forceSync) {
  // An async device->host copy into the primary may still be in flight (checkpoint_offload_d2h
  // ticks the primary current when it enqueues the copy). Every host read comes through here, so
  // the copy is waited for lazily, only when the host actually reads, and before any early return
  // that hands the primary out as current. Inside a capture the host read is already a stale
  // skip (counted; no host wait), unless a forced sync is about to touch the bytes anyway.
  if (_primaryPendingRecorded.load(std::memory_order_acquire) && !closed) {
    // Ground truth on the stream capture records into (TLS-resolved; no stream of our own yet).
    cudaStream_t pendingCaptureStream = DebugHelper::currentCaptureStream();
    if (pendingCaptureStream != nullptr && fastStreamIsBeingCaptured(&pendingCaptureStream)) {
      // Never host-sync while a CUDA graph is capturing (cudaEventSynchronize there is error 900,
      // regardless of which event is being waited on — a forced sync is no exception). Without a
      // forced sync this is just a stale read, counted and allowed through; with one, the pending
      // write really is a hazard for whatever is about to read these bytes, so fail closed instead
      // of syncing illegally. The caller must settle it before capture begins.
      if (forceSync) {
        THROW_EXCEPTION(
            "DataBuffer::syncToPrimary: a forced sync requires a device->host copy still landing "
            "in the primary buffer to finish, but a CUDA graph is being captured. Settle it "
            "before capture begins.");
      }
      tl_staleHostReadSkips++;
    } else {
      waitPrimaryPending();
    }
  }
  if (_specialBuffer == nullptr || _lenInBytes == 0 || closed) {
    return;
  }

  // Constant buffers (shape DataBuffers created via dbCreateConstantExternalDataBuffer)
  // are initialized with valid host data (shapeCopy) and must NEVER be overwritten by
  // D2H transfers. The counter state for these buffers has _writeSpecial=1 and all
  // other counters=0, so isPrimaryActual() permanently returns false, causing every
  // syncToPrimary call to proceed. If the GPU shape pointer (_specialBuffer) becomes
  // stale (e.g., after DirectShapeTrie::clearCache() frees it), the cudaMemcpyAsync
  // would corrupt shapeCopy with whatever GPU memory happens to be at that address —
  // causing ConstantShapeBuffer data corruption and downstream crashes/wrong results.
  // EXCEPTION: forceSync=true bypasses this guard. Java setCloseable(false) marks
  // data buffers as constant to protect them from deallocation, but those buffers
  // still need D2H sync for serialization and cross-device migration.
  if (isConstant && !forceSync && _primaryBuffer != nullptr) {
    return;
  }

  // During graph execution (CUDA Graphs capture, oneDNN Graph, ACL Dynamic Fusion),
  // D2H transfers are forbidden — for CUDA, they create illegal dependencies between
  // the capture stream and the legacy stream; for CPU graphs, they cause unnecessary
  // data movement. Data stays on the compute device; the warmup pass already computed
  // any needed host-side values.
  // EXCEPTION: forceSync=true bypasses this guard. Cross-device migration (Java
  // CudaZeroHandler.memcpy) calls dbForceSyncToPrimary which sets forceSync=true.
  // Without this exception, migration during DSP execution sees zeros because the
  // D2H from the source device is skipped.
  // Skip D2H while a stream is actually capturing: a D2H here would drain/sync the legacy stream
  // (below) while another stream is mid-capture → error 906. Ground truth on the stream capture records
  // into (DebugHelper::currentCaptureStream, TLS-resolved; the readback stream is not chosen yet). A live gap
  // or pre-begin window inside a capture region is NOT capturing and must read the host copy (INC-30effbd0a500
  // H1: skipping there handed out stale extents). A skip that does happen stays counted (tl_staleHostReadSkips)
  // and a forced sync still bypasses it.
  cudaStream_t readCaptureStream = DebugHelper::currentCaptureStream();
  const bool readIsCapturing = readCaptureStream != nullptr && fastStreamIsBeingCaptured(&readCaptureStream);
  if (readIsCapturing && !forceSync) {
    if (!isPrimaryActual()) tl_staleHostReadSkips++;
    return;
  }

  // During DSP composite replay, gap ops run with frozen shapes — all shape
  // values are cached and don't need D2H sync. syncToPrimary triggers
  // cudaStreamSynchronize(stream=0) which is a full GPU pipeline drain
  // (~30-50us per call). With 818 reshape_no_copy calls per step, this adds
  // ~40ms/step of pure sync overhead. Skip D2H entirely during replay.
  // EXCEPTION: forceSync=true bypasses this guard for the same reason as above.
  if (tl_dspReplayActive && !forceSync) {
    if (!isPrimaryActual()) tl_staleHostReadSkips++;
    return;
  }

  if (isPrimaryActual() && !forceSync) {
    return;
  }
  // A forced read bypasses the constant / capture / replay skips above, never the content stamps: when the
  // host holds the newest write (a host write the device copy has not received yet), the device copy is
  // older, and copying it back would overwrite the newer host bytes.
  if (forceSync && _writePrimary.load() > _writeSpecial.load()) {
    return;
  }

  // Before any device switch below: the DSP streams belong to this thread's execution device.
  waitForDspStreamsBeforeHostRead();

  allocatePrimary();

  // If primary buffer exists but is undersized (e.g., setPrimaryBuffer was called
  // with a smaller size, then setSpecialBuffer increased _lenInBytes), reallocate
  // to prevent buffer overrun during cudaMemcpy.
  if (_primaryBuffer != nullptr && _primaryAllocBytes > 0 && _primaryAllocBytes < getLenInBytes()) {
    if (_isOwnerPrimary) deletePrimary();  // frees and counts out what allocatePrimary charged
    _primaryBuffer = nullptr;
    _primaryAllocBytes = 0;
    allocatePrimary();
  }

  // Use _specialDeviceId for operations on the special buffer
  auto bufferDeviceId = _specialDeviceId.load();
  if (bufferDeviceId < 0) {
    bufferDeviceId = _deviceId.load();  // Fallback for legacy code
  }
  auto currentDeviceId = AffinityManager::currentDeviceId();

  // Verify actual device of the GPU pointer. _deviceId metadata can get out of sync
  // with the actual pointer location during cross-device DSP execution (e.g., when
  // allocateFailover places data on a different device, or when Java-side device
  // routing overrides the expected allocation device). Using the wrong device causes
  // cudaMemcpyAsync to fail with cudaErrorInvalidValue.
  cudaPointerAttributes ptrAttrs;
  auto attrRes = cudaPointerGetAttributes(&ptrAttrs, _specialBuffer);
  if (attrRes == cudaSuccess && ptrAttrs.type == cudaMemoryTypeDevice) {
    if (ptrAttrs.device != bufferDeviceId) {
      bufferDeviceId = ptrAttrs.device;
    }
  } else {
    DebugHelper::clearExpectedCudaError(attrRes, "syncToPrimary: cudaPointerGetAttributes failed");
  }

  bool switchedDevice = false;
  if (currentDeviceId != bufferDeviceId) {
    cudaSetDevice(bufferDeviceId);
    switchedDevice = true;
  }

  // D2H on this thread's launch stream for the buffer device (the per-thread stream when this
  // thread has no launch buffers there; they are not created just for a readback), ordered by
  // event waits after the pending write event and every recorded use of the buffer — or after the
  // legacy stream when the writers are unknown. The host then waits for that one stream only,
  // never for the device or other threads' streams. CudaMemoryPool::memcpyAsync supplies
  // allocation readiness. The nonblocking DSP gap/exec streams are not ordered against this one
  // by any event here — waitForDspStreamsBeforeHostRead() above already drained them, so no
  // pending DSP-queued write can race this readback.
  int readDevice = bufferDeviceId;
  if (readDevice < 0 && cudaGetDevice(&readDevice) != cudaSuccess) {
    throwCudaStatus("DataBuffer::syncToPrimary: cudaGetDevice failed", cudaGetLastError());
  }
  cudaStream_t stream = threadStreamForDevice(readDevice, /*forFree=*/false);

  cudaError_t res;
  if (_writeEventRecorded.load()) {
    waitForSpecialWriteEvent(stream);
    _writeEventRecorded.store(false);  // the host waits for `stream` below, so the write is complete
  }
  orderStreamAfterUses(reinterpret_cast<void*>(stream), readDevice, /*forFree=*/false);

  // Track D2H transfer
  auto startTime = std::chrono::high_resolution_clock::now();

  // Use async memcpy - works best with pinned (page-locked) host memory
  // With CudaPinnedMemoryPool, _primaryBuffer is pinned, enabling true async DMA. A pinned
  // primary can still have an async H2D read in flight that sourced from it (recordPrimaryReadPending,
  // see the read-pending table above): this D2H is about to overwrite those same host bytes
  // (write-after-read), which is a real hazard only because the primary can be pinned (an
  // unpinned/pageable source is fully consumed by cudaMemcpyAsync before the call returns, so
  // there is nothing left to race there). Settle it first outside capture; fail closed instead of
  // host-syncing if a CUDA graph is capturing (cudaEventSynchronize there is error 900).
  if (readIsCapturing) {
    if (hasPrimaryReadPending(this)) {
      THROW_EXCEPTION(
          "DataBuffer::syncToPrimary: a pinned-memory read of the primary buffer is still in "
          "flight while a CUDA graph is being captured. Settle it before capture begins.");
    }
  } else {
    clearPrimaryReadPending(this);
  }
  res = memory::CudaMemoryPool::memcpyAsync(_primaryBuffer, _specialBuffer, getLenInBytes(), cudaMemcpyDeviceToHost, stream);
  if (res != cudaSuccess) {
    if (switchedDevice) {
      cudaSetDevice(currentDeviceId);
    }
    int actualDev = -1;
    cudaGetDevice(&actualDev);
    std::string errorMessage;
    errorMessage += "DataBuffer::syncToPrimary: cudaMemcpyAsync failed: ";
    errorMessage += std::to_string(getLenInBytes());
    errorMessage += " ";
    errorMessage += cudaGetErrorString(res);
    errorMessage += " (buffer device: ";
    errorMessage += std::to_string(bufferDeviceId);
    errorMessage += ", actual cuda device: ";
    errorMessage += std::to_string(actualDev);
    errorMessage += ", primary=";
    errorMessage += std::to_string(reinterpret_cast<uintptr_t>(_primaryBuffer));
    errorMessage += ", special=";
    errorMessage += std::to_string(reinterpret_cast<uintptr_t>(_specialBuffer));
    errorMessage += ", forceSync=";
    errorMessage += std::to_string(forceSync);
    errorMessage += ", stream=";
    errorMessage += std::to_string(reinterpret_cast<uintptr_t>(stream));
    // Query actual device ownership of the special buffer pointer
    cudaPointerAttributes ptrAttrs;
    auto attrRes = cudaPointerGetAttributes(&ptrAttrs, _specialBuffer);
    if (attrRes == cudaSuccess) {
      errorMessage += ", ptrDevice=";
      errorMessage += std::to_string(ptrAttrs.device);
      errorMessage += ", ptrType=";
      errorMessage += std::to_string(static_cast<int>(ptrAttrs.type));
    } else {
      errorMessage += ", ptrQuery=FAILED(";
      errorMessage += cudaGetErrorString(attrRes);
      errorMessage += ")";
      cudaGetLastError();
    }
    errorMessage += ")";
    THROW_EXCEPTION(errorMessage.c_str());
  }

  // Host readback (class c): the caller reads _primaryBuffer on return. Waits for the readback
  // stream only.
  res = cudaStreamSynchronize(stream);
  if (res != cudaSuccess) {
    if (switchedDevice) {
      cudaSetDevice(currentDeviceId);
    }
    std::string errorMessage;
    errorMessage += "DataBuffer::syncToPrimary: stream sync failed: ";
    errorMessage += cudaGetErrorString(res);
    THROW_EXCEPTION(errorMessage.c_str());
  }
  // The single backend-neutral host-read counter (DataBuffer::hostReadCount).
  DataBuffer::recordHostRead(getLenInBytes(), getNumElements());

  auto endTime = std::chrono::high_resolution_clock::now();
  auto durationNs = std::chrono::duration_cast<std::chrono::nanoseconds>(endTime - startTime).count();
  TransferMetrics::getInstance().recordTransfer(TransferType::DEVICE_TO_HOST, getLenInBytes(),
                                                 durationNs, bufferDeviceId, -1);

  // DSP diagnostics: D2H transfer
  DSP_DIAG(TRANSFER, "D2H: %lld bytes, dev=%d, duration=%.2f us",
           (long long)getLenInBytes(), bufferDeviceId, durationNs / 1000.0);

  // Restore original device if we switched
  if (switchedDevice) {
    cudaSetDevice(currentDeviceId);
  }

  readPrimary();
}

void dspBatchSyncBuffersToPrimary(DataBuffer* const* bufs, size_t count) {
  if (bufs == nullptr || count == 0) return;

  cudaStream_t readCaptureStream = DebugHelper::currentCaptureStream();
  if (readCaptureStream != nullptr && fastStreamIsBeingCaptured(&readCaptureStream)) {
    return;
  }
  if (tl_dspReplayActive) {
    return;
  }

  // Drain any pending DSP stream writes once for the whole batch.
  waitForDspStreamsBeforeHostRead();

  const int currentDeviceId = AffinityManager::currentDeviceId();
  if (currentDeviceId < 0) return;
  cudaStream_t stream = threadStreamForDevice(currentDeviceId, /*forFree=*/false);

  std::vector<DataBuffer*> copied;
  copied.reserve(count);

  for (size_t i = 0; i < count; ++i) {
    DataBuffer* db = bufs[i];
    if (db == nullptr || db->isClosed() || db->isConstant || db->isPrimaryActual() ||
        !db->isSpecialActual() || db->primaryPendingRecorded()) {
      continue;
    }
    void* specialPtr = db->special();
    const LongType lenBytes = db->getLenInBytes();
    if (specialPtr == nullptr || lenBytes <= 0) continue;

    // Verify exact device residency on currentDeviceId (skip cross-device / managed
    // buffers so the single-buffer syncToPrimary path handles them cleanly).
    cudaPointerAttributes ptrAttrs;
    const cudaError_t attrRes = cudaPointerGetAttributes(&ptrAttrs, specialPtr);
    if (attrRes != cudaSuccess) {
      DebugHelper::clearExpectedCudaError(attrRes, "dspBatchSyncBuffersToPrimary: cudaPointerGetAttributes failed");
      continue;
    }
    if (ptrAttrs.type != cudaMemoryTypeDevice || ptrAttrs.device != currentDeviceId) {
      continue;
    }

    if (db->primary() == nullptr) {
      db->allocatePrimary();
    }
    void* primaryPtr = db->primary();
    if (primaryPtr == nullptr) continue;

    if (db->writeEventRecorded()) {
      db->waitForSpecialWriteEvent(stream);
    }
    clearPrimaryReadPending(db);

    const cudaError_t res = memory::CudaMemoryPool::memcpyAsync(
        primaryPtr, specialPtr, lenBytes, cudaMemcpyDeviceToHost, stream);
    if (res != cudaSuccess) {
      DebugHelper::clearExpectedCudaError(res, "dspBatchSyncBuffersToPrimary: cudaMemcpyAsync failed");
      continue;
    }
    copied.push_back(db);
  }

  if (copied.empty()) return;

  const cudaError_t syncRes = cudaStreamSynchronize(stream);
  if (syncRes != cudaSuccess) {
    std::string errorMessage = "dspBatchSyncBuffersToPrimary: stream sync failed: ";
    errorMessage += cudaGetErrorString(syncRes);
    THROW_EXCEPTION(errorMessage.c_str());
  }

  for (DataBuffer* db : copied) {
    DataBuffer::recordHostRead(db->getLenInBytes(), db->getNumElements());
    db->readPrimary();
  }
}

////////////////////////////////////////////////////////////////////////
bool cudaWriteSmallHostMirrorAsync(DataBuffer* db, const void* srcBytes, size_t numBytes,
                                   const cudaStream_t* streamPtr) {
  if (db == nullptr || db->isClosed() || db->isConstant || srcBytes == nullptr ||
      numBytes == 0 || numBytes > 4096 || streamPtr == nullptr) {
    return false;
  }
  if (static_cast<size_t>(db->getLenInBytes()) < numBytes) {
    return false;
  }
  cudaStream_t stream = *streamPtr;
  cudaStream_t capStream = DebugHelper::currentCaptureStream();
  if (fastStreamIsBeingCaptured(&stream) ||
      (capStream != nullptr && fastStreamIsBeingCaptured(&capStream))) {
    return false;
  }
  const int currentDeviceId = AffinityManager::currentDeviceId();
  if (currentDeviceId < 0) return false;
  if (stream != nullptr &&
      streamDevice(stream, currentDeviceId, "cudaWriteSmallHostMirrorAsync") != currentDeviceId) {
    return false;
  }
  db->allocatePrimary();
  db->allocateSpecial();
  void* primaryPtr = db->primary();
  void* specialPtr = db->special();
  if (primaryPtr == nullptr || specialPtr == nullptr) {
    return false;
  }
  cudaPointerAttributes ptrAttrs{};
  const cudaError_t attrRes = cudaPointerGetAttributes(&ptrAttrs, specialPtr);
  if (attrRes != cudaSuccess) {
    DebugHelper::clearExpectedCudaErrorNoexcept(attrRes, "cudaWriteSmallHostMirrorAsync: cudaPointerGetAttributes");
    return false;
  }
  if (ptrAttrs.type == cudaMemoryTypeDevice && ptrAttrs.device != currentDeviceId) {
    return false;
  }
  if (db->writeEventRecorded()) {
    db->waitForSpecialWriteEvent(reinterpret_cast<void*>(stream));
  }
  // Stream-ordered H2D from the caller's small pageable stack buffer (<= 4096B): CUDA stages
  // small pageable H2D copies into the driver ring buffer synchronously on the host without any
  // GPU/stream sync, then DMAs in stream order on `stream`. Since `_primaryBuffer` is not the
  // H2D source, no recordPrimaryReadPending is needed.
  const cudaError_t copyErr =
      memory::CudaMemoryPool::memcpyAsync(specialPtr, srcBytes, numBytes, cudaMemcpyHostToDevice, stream);
  if (copyErr != cudaSuccess) {
    DebugHelper::clearExpectedCudaErrorNoexcept(copyErr, "cudaWriteSmallHostMirrorAsync: memcpyAsync");
    return false;
  }
  db->waitPrimaryPending();
  clearPrimaryReadPending(db);
  std::memcpy(primaryPtr, srcBytes, numBytes);
  // Mark host primary authoritative and device special synchronized:
  //   _writePrimary = T (> _writeSpecial) -> isPrimaryActual() == true, advances lastWriteTick()
  //   _readSpecial  = T + 1 (> _writePrimary) -> isSpecialActual() == true, calls noteSpecialUse()
  //   recordSpecialWriteEvent(stream) -> orders cross-stream consumers/frees after `stream`.
  db->writePrimary();
  db->readSpecial();
  db->recordSpecialWriteEvent(reinterpret_cast<void*>(stream));
  return true;
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::syncToSpecial(const bool forceSync) {
  // Nothing to do for null or zero-length buffers
  if (_primaryBuffer == nullptr || _lenInBytes == 0) return;

  if (isSpecialActual() && !forceSync) {
    return;
  }

  // If the host buffer was never written to, there is nothing meaningful to sync.
  // This prevents copying uninitialized host garbage to the device for newly created
  // output arrays (e.g., createUninitialized), which would overwrite valid device data
  // or create stale values that survive kernel execution due to stream ordering.
  //
  // Exception: when ALL counters are zero (neither host nor device is "actual") AND
  // the device buffer was never written to (_writeSpecial == 0), a host buffer with
  // valid data from external initialization (e.g., Java/JNI via DataBuffer ctor or
  // SameDiff.dup()) would never get synced. In this case, the host data should be
  // considered the source of truth — the device buffer is freshly allocated (zeros)
  // and needs the host data copied.
  if (!forceSync && !isPrimaryActual()) {
    // Only skip if the device was explicitly written at some point, meaning it has
    // real data and the host doesn't. When _writeSpecial == 0, the device buffer
    // was never written — fall through to do the H2D copy.
    if (_writeSpecial.load() > 0) {
      return;
    }
  }

  // During CUDA graph capture, use a capture-safe path:
  // - Use the captured stream instead of stream 0 (default stream syncs with captured stream)
  // - Skip cudaStreamSynchronize (explicit sync breaks capture)
  // - Issue the copy from the special's device. A captured copy addresses memory from the device
  //   current at issue: a pool special on another device fails there with cudaErrorInvalidValue,
  //   and the capture stays valid with the node silently dropped. cudaPointerGetAttributes is
  //   safe mid-capture.
  //
  //  Allocate a PINNED HOST COPY of the data and use it as the H2D source.
  // The original _primaryBuffer may be freed after capture (e.g., for temporary axis/dimension
  // parameter arrays in gap op Contexts). The CUDA graph's H2D memcpy node bakes the source
  // address — if that address points to freed memory, graph replay reads garbage data.
  // The copy comes from the pinned capture host workspace, which the replay handle frees.
  // Ground truth on the stream capture records into: the branch records an H2D into the graph through a
  // capture-host snapshot, so it must run only when that stream captures. A pre-begin or live-gap window in a
  // capture region takes the eager path below.
  cudaStream_t captureRecordStream = DebugHelper::currentCaptureStream();
  if (captureRecordStream != nullptr && fastStreamIsBeingCaptured(&captureRecordStream)) {
    allocateSpecial();
    if (_specialBuffer == nullptr) return;

    // If device data is already current, skip recording the H2D memcpy node.
    // Capture buffers (for placeholder external inputs) have both host and device
    // data initialized before capture. Recording a redundant H2D bakes a pinned
    // workspace address into the graph. On replay, the D2D copy correctly updates
    // the capture buffer with fresh data BEFORE graph launch, but then the graph's
    // H2D node overwrites it with stale pinned-workspace data from capture time.
    // Skipping the H2D when device is already current prevents this stale overwrite.
    // Temporary arrays (axis/dimension parameters) have isSpecialActual()=false
    // and still get the pinned workspace H2D treatment they need.
    if (isSpecialActual()) {
      return;
    }

    // Use capture host workspace bump allocator for persistent pinned copy.
    // The H2D memcpy node bakes the source address — if _primaryBuffer is freed
    // after capture, graph replay reads garbage. The pinned copy in the workspace
    // persists for the graph's lifetime (freed when replay handle is destroyed).
    const size_t copyBytes = static_cast<size_t>(getLenInBytes());
    // The snapshot reads the host bytes now, while a CUDA graph is capturing: never host-sync
    // here (cudaEventSynchronize from the capturing thread is error 900, "operation not permitted
    // when stream is capturing", regardless of which event is being waited on). An eager
    // device->host copy still landing in these bytes (primary-pending event, recorded outside
    // this capture — recordPrimaryPendingEvent() is itself a no-op while capturing) is a real
    // hazard for this snapshot: fail closed instead of syncing illegally. The caller must settle
    // it (any op that triggers waitPrimaryPending()) before capture begins.
    if (_primaryPendingRecorded.load(std::memory_order_acquire)) {
      THROW_EXCEPTION(
          "DataBuffer::syncToSpecial: a device->host copy is still landing in the primary buffer "
          "while a CUDA graph is being captured. Settle it (host read, or any op that triggers "
          "waitPrimaryPending()) before capture begins.");
    }
    void* h2dSource = captureHostSnapshot(_primaryBuffer, copyBytes, "DataBuffer::syncToSpecial");
    cudaPointerAttributes dstAttrs{};
    auto res = cudaPointerGetAttributes(&dstAttrs, _specialBuffer);
    int currentDevice = -1;
    if (res == cudaSuccess) res = cudaGetDevice(&currentDevice);
    if (res != cudaSuccess) throwCudaStatus("DataBuffer::syncToSpecial: captured copy target query failed", res);

    cudaStream_t capturedStream = captureRecordStream;
    issueRoutedCopy(_specialBuffer, dstAttrs, h2dSource, nullptr, copyBytes, capturedStream, currentDevice,
                    "DataBuffer::syncToSpecial: captured H2D copy failed");
    DSP_DIAG(EXECUTE, "CAPTURE_H2D(DataBuffer): size=%zu src=%p dst=%p dstDev=%d stream=%p",
             copyBytes, h2dSource, _specialBuffer,
             dstAttrs.type == cudaMemoryTypeDevice ? dstAttrs.device : currentDevice, (void*)capturedStream);
    writeSpecial();
    return;
  }

  allocateSpecial();

  // If special buffer exists but is undersized, reallocate to prevent overrun
  if (_specialBuffer != nullptr && _specialAllocBytes > 0 && _specialAllocBytes < getLenInBytes()) {
    if (_isOwnerSpecial) {
      //  Get device ID BEFORE releasing - buffer may be on different device due to failover
      auto bufferDeviceId = _specialDeviceId.load();
      if (bufferDeviceId < 0) {
        bufferDeviceId = _deviceId.load();
      }
      auto currentDeviceId = AffinityManager::currentDeviceId();
      bool switchedDevice = false;
      if (currentDeviceId != bufferDeviceId && bufferDeviceId >= 0) {
        cudaSetDevice(bufferDeviceId);
        switchedDevice = true;
      }
      if (_workspace == nullptr) {
        // Stream-ordered after the old block's last write and recorded uses (no host block).
        int freeDevice = bufferDeviceId;
        if (freeDevice < 0) {
          if (const cudaError_t getDevErr = cudaGetDevice(&freeDevice); getDevErr != cudaSuccess) {
            DSP_DIAG(MEMORY, "syncToSpecial: realloc-path cudaGetDevice failed err=%d (%s)",
                     (int)getDevErr, cudaGetErrorString(getDevErr));
            DebugHelper::clearExpectedCudaErrorNoexcept(getDevErr, "syncToSpecial: realloc-path cudaGetDevice failed");
            freeDevice = -1;
          }
        }
        cudaStream_t freeStream =
            freeDevice >= 0 ? reinterpret_cast<cudaStream_t>(prepareSpecialFree(freeDevice, nullptr)) : nullptr;
        const cudaError_t freeFault = freeDevice >= 0 ? takeSpecialFreeFault() : cudaSuccess;
        if (freeFault != cudaSuccess) {
          // Unordered against its uses: keep the old block out of the pool and fail this sync.
          if (switchedDevice) cudaSetDevice(currentDeviceId);
          throwCudaStatus("DataBuffer::syncToSpecial: the replaced block could not be ordered after its uses", freeFault);
        }
        memory::CudaMemoryPool::getInstance().free(_specialBuffer, freeDevice, freeStream);
      }
      if (switchedDevice) {
        cudaSetDevice(currentDeviceId);
      }
    }
    _specialBuffer = nullptr;
    _specialAllocBytes = 0;
    allocateSpecial();
  }

  // Use _specialDeviceId for operations on the special buffer
  auto bufferDeviceId = _specialDeviceId.load();
  if (bufferDeviceId < 0) {
    bufferDeviceId = _deviceId.load();  // Fallback for legacy code
  }
  auto currentDeviceId = AffinityManager::currentDeviceId();

  // Verify actual device of the GPU pointer (same as syncToPrimary — see comment there)
  cudaPointerAttributes ptrAttrsSync;
  auto attrResSync = cudaPointerGetAttributes(&ptrAttrsSync, _specialBuffer);
  if (attrResSync == cudaSuccess && ptrAttrsSync.type == cudaMemoryTypeDevice) {
    if (ptrAttrsSync.device != bufferDeviceId) {
      bufferDeviceId = ptrAttrsSync.device;
    }
  } else if (attrResSync == cudaSuccess &&
             (ptrAttrsSync.type == cudaMemoryTypeManaged || ptrAttrsSync.type == cudaMemoryTypeHost)) {
    // Allocation failover serves specials from host-preferred managed or pinned host memory, which
    // every context can address: keep it and its device tag. Treating it as invalid leaked it and
    // re-allocated the buffer into the pool the failover had just avoided.
  } else {
    // cudaPointerGetAttributes failed — _specialBuffer is NOT a valid CUDA pointer.
    // This can happen if the buffer was freed/corrupted between allocations.
    // Previously we silently continued and passed the bogus pointer to cudaMemcpyAsync,
    // which caused SIGSEGV inside libcuda.so when the driver tried to resolve the address.
    DSP_DIAG(MEMORY, "syncToSpecial: _specialBuffer=%p failed cudaPointerGetAttributes "
             "(err=%d: %s). len=%zu deviceId=%d isClosed=%d — attempting realloc",
             _specialBuffer, static_cast<int>(attrResSync), cudaGetErrorString(attrResSync),
             getLenInBytes(), bufferDeviceId, isClosed() ? 1 : 0);
    DebugHelper::clearExpectedCudaErrorNoexcept(attrResSync,
        "syncToSpecial: _specialBuffer failed cudaPointerGetAttributes");
    // Attempt to reallocate the special buffer on the correct device
    _specialBuffer = nullptr;
    _specialAllocBytes = 0;
    allocateSpecial();
    if (_specialBuffer == nullptr) {
      DSP_DIAG(MEMORY, "syncToSpecial: reallocation of _specialBuffer FAILED — aborting H2D copy");
      return;  // Cannot proceed without a valid device buffer
    }
    DSP_DIAG(MEMORY, "syncToSpecial: reallocated _specialBuffer=%p (%zu bytes)",
             _specialBuffer, _specialAllocBytes);
    // Re-verify the new allocation
    auto attrResRetry = cudaPointerGetAttributes(&ptrAttrsSync, _specialBuffer);
    if (attrResRetry != cudaSuccess) {
      DSP_DIAG(MEMORY, "syncToSpecial: reallocated buffer also failed pointer check — aborting");
      DebugHelper::clearExpectedCudaErrorNoexcept(attrResRetry,
          "syncToSpecial: reallocated buffer also failed pointer check");
      return;
    }
    if (ptrAttrsSync.type == cudaMemoryTypeDevice) {
      bufferDeviceId = ptrAttrsSync.device;
    }
  }

  bool switchedDevice = false;
  if (currentDeviceId != bufferDeviceId) {
    cudaSetDevice(bufferDeviceId);
    switchedDevice = true;
  }

  // Track H2D transfer
  auto startTime = std::chrono::high_resolution_clock::now();

  cudaStream_t stream = asyncTransferStream(switchedDevice);
  // The copy runs with the buffer's device current, so its stream must belong to that device. The
  // DSP execution stream is the plan's: a thread whose device is not the plan's (a plan entered
  // from another device) still resolves it here, and a copy or event issued to it from this device
  // fails with cudaErrorInvalidResourceHandle. Such a copy takes the buffer device's per-thread
  // stream, as it already does when the device had to be switched; consumers order after it through
  // the write event recorded below. A capturing stream is not queried (the device query invalidates
  // the capture) and capture runs with that stream's device current.
  try {
    if (!fastStreamIsBeingCaptured(&stream) &&
        streamDevice(stream, bufferDeviceId, "DataBuffer::syncToSpecial: stream device query failed") !=
            bufferDeviceId) {
      stream = cudaStreamPerThread;
    }
  } catch (...) {
    if (switchedDevice) cudaSetDevice(currentDeviceId);
    throw;
  }
  DSP_DIAG(STREAM_SYNC,
           "STREAM_ROUTE site=syncToSpecial db=%p ptr=%p bytes=%lld bufDev=%d resolved=%p",
           (void*)this, _specialBuffer, (long long)getLenInBytes(),
           _specialDeviceId.load(), (void*)stream);

  // Validate stream and check for latent CUDA errors before cudaMemcpyAsync.
  // Catches: stale/destroyed streams, latent errors from prior ops.
  {
    cudaError_t prevErr = cudaPeekAtLastError();
    if (prevErr != cudaSuccess) {
      DSP_DIAG(TRANSFER, "syncToSpecial: LATENT CUDA error before memcpy: %d (%s) "
               "dst=%p src=%p len=%zu stream=%p device=%d",
               (int)prevErr, cudaGetErrorString(prevErr),
               _specialBuffer, _primaryBuffer, getLenInBytes(), (void*)stream, bufferDeviceId);
      // clear so cudaMemcpyAsync doesn't inherit it
      DebugHelper::clearExpectedCudaErrorNoexcept(prevErr, "syncToSpecial: latent CUDA error before memcpy");
    }
    if (stream != 0) {
      // Skip cudaStreamQuery when the stream is being captured.
      // cudaStreamQuery is ILLEGAL during CUDA graph capture — it returns
      // cudaErrorStreamCaptureUnsupported (900) which permanently invalidates
      // the capture stream, causing all subsequent operations (cuLaunchKernel,
      // cudaMemcpyAsync, etc.) to fail with error 901 ("operation failed due
      // to a previous error during capture").
      bool skipStreamQuery = fastStreamIsBeingCaptured(&stream);
      if (!skipStreamQuery) {
        cudaError_t streamErr = cudaStreamQuery(stream);
        // cudaSuccess or cudaErrorNotReady both mean stream is valid
        if (streamErr != cudaSuccess && streamErr != cudaErrorNotReady) {
          DSP_DIAG(TRANSFER, "syncToSpecial: INVALID stream=%p err=%d (%s) — falling back to per-thread stream. "
                   "dst=%p src=%p len=%zu device=%d",
                   (void*)stream, (int)streamErr, cudaGetErrorString(streamErr),
                   _specialBuffer, _primaryBuffer, getLenInBytes(), bufferDeviceId);
          DebugHelper::clearExpectedCudaErrorNoexcept(streamErr, "syncToSpecial: invalid stream");
          stream = cudaStreamPerThread;
        }
      }
    }
  }

  // The host bytes may still be the target of an in-flight device->host copy (primary-pending
  // event): order this H2D after it on the GPU, no host wait.
  try {
    orderStreamAfterPrimaryPending(reinterpret_cast<void*>(stream));
  } catch (...) {
    if (switchedDevice) cudaSetDevice(currentDeviceId);
    throw;
  }

  auto res = memory::CudaMemoryPool::memcpyAsync(_specialBuffer, _primaryBuffer, getLenInBytes(), cudaMemcpyHostToDevice, stream);
  if (res != cudaSuccess) {
    // Restore device before throwing
    if (switchedDevice) {
      cudaSetDevice(currentDeviceId);
    }
    std::string errorMessage;
    errorMessage += "Failed to copy dataBuffer::syncToSpecial: ";
    errorMessage += std::to_string(getLenInBytes());
    errorMessage += " ";
    errorMessage += cudaGetErrorString(res);
    errorMessage += " (buffer device: ";
    errorMessage += std::to_string(bufferDeviceId);
    errorMessage += ")";
    THROW_EXCEPTION(errorMessage.c_str());
  }

  // This H2D copy reads the primary (it is the copy's SOURCE, not its destination) — track it in
  // the read-pending side-table, not the write-only primary-pending event (see that table's
  // definition above for why the two must not share state). Borrowed physical ownership is a
  // separate dependency, not supplied by this DataBuffer's tracking.
  recordPrimaryReadPending(this, stream);
  recordSpecialWriteEvent(stream);

  auto endTime = std::chrono::high_resolution_clock::now();
  auto durationNs = std::chrono::duration_cast<std::chrono::nanoseconds>(endTime - startTime).count();
  TransferMetrics::getInstance().recordTransfer(TransferType::HOST_TO_DEVICE, getLenInBytes(),
                                                 durationNs, -1, bufferDeviceId);

  // DSP diagnostics: H2D transfer
  DSP_DIAG(TRANSFER, "H2D: %lld bytes, dev=%d, duration=%.2f us",
           (long long)getLenInBytes(), bufferDeviceId, durationNs / 1000.0);

  // Restore original device if we switched
  if (switchedDevice) {
    cudaSetDevice(currentDeviceId);
  }

  readSpecial();
}

////////////////////////////////////////////////////////////////////////
// Defined in helpers/cuda/MmulHelper.cu (extern linkage): invalidates the FP16 cast cache's pointer-keyed
// skip-assign guards when a constant buffer dies — its object address can be
// heap-reused by the next graph's constant (ABA), which would silently skip
// the cast refresh and serve the DEAD constant's cast values.
void notifyConstantBufferFreedForCastCache();

// Workspace storage outlives the buffers carved from it: the workspace hands the same bytes to its
// next scope. A buffer leaving a workspace generation (or borrowing its storage) hands its recorded
// uses to the ledger on a stream ordered after all of them (prepareFree, which clears the uses: the
// buffer is leaving), so the next generation's users wait for them on the GPU.
template <typename PrepareFree>
static void retireWorkspaceSpecialUses(void* special, size_t bytes, int storageDevice, PrepareFree prepareFree) {
  int previousDevice = -1;
  auto err = cudaGetDevice(&previousDevice);
  if (err != cudaSuccess) throwCudaStatus("DataBuffer: workspace use retirement could not read the device", err);
  if (storageDevice < 0) storageDevice = previousDevice;
  if (storageDevice != previousDevice) {
    err = cudaSetDevice(storageDevice);
    if (err != cudaSuccess) throwCudaStatus("DataBuffer: workspace use retirement could not select the device", err);
  }
  auto retireStream = reinterpret_cast<cudaStream_t>(prepareFree(storageDevice));
  // An unordered retire stream would let the next generation's users race these uses.
  err = takeSpecialFreeFault();
  if (err == cudaSuccess) err = memory::leases::noteAccess(special, bytes, retireStream);
  if (storageDevice != previousDevice) cudaSetDevice(previousDevice);
  if (err != cudaSuccess) throwCudaStatus("DataBuffer: workspace use retirement failed", err);
}

void DataBuffer::deleteSpecial() {
  // The write event is destroyed on exit, but only after the free below has waited on it. A free
  // that is retried after a capture keeps it, so the retry still orders after the last write.
  struct ClearWriteEventOnExit {
    const DataBuffer* buffer;
    bool keep;
    ~ClearWriteEventOnExit() {
      if (!keep) buffer->clearSpecialWriteEvent();
    }
  } clearWriteEventOnExit{this, false};

  // Constant buffers feed the matmul cast cache keyed by this object's
  // address — drop those guards before the address can be recycled.
  // (Bump even if the capture-skip branch below defers the actual free:
  // the buffer is dying either way; an extra guard refresh is harmless.)
  if (isConstant) {
    notifyConstantBufferFreedForCastCache();
  }

  // Under capture nothing captured has run yet; the capture's pins lease the storage instead.
  if (_specialBuffer != nullptr && getLenInBytes() != 0 && (_workspace != nullptr || !_isOwnerSpecial) &&
      !DebugHelper::inCaptureRegion() && memory::leases::tracks(_specialBuffer)) {
    auto storageDevice = _specialDeviceId.load();
    if (storageDevice < 0) storageDevice = _deviceId.load();
    retireWorkspaceSpecialUses(_specialBuffer, static_cast<size_t>(getLenInBytes()), storageDevice,
                               [this](int device) { return prepareSpecialFree(device, nullptr); });
  }

  if (_isOwnerSpecial && _specialBuffer != nullptr && getLenInBytes() != 0) {
    // During CUDA graph capture, skip ALL GPU memory frees for non-workspace buffers.
    // Recording cudaFreeAsync for graph-external memory creates MemFree graph nodes
    // that reference stale addresses on cudaGraphLaunch → SIGSEGV.
    // The memory stays allocated; it will be freed when the NDArray is deleted
    // AFTER capture completes (via flushPendingClose or normal destruction).
    // Workspace-allocated memory is managed by the workspace lifecycle, not freed individually.
    if (DebugHelper::inCaptureRegion() && _workspace == nullptr) {
      // Check if this buffer is within the capture workspace (bump-allocated during capture)
      bool inWorkspace = false;
      if (tl_captureWorkspace != nullptr) {
        char* wsStart = static_cast<char*>(tl_captureWorkspace);
        char* wsEnd = wsStart + tl_captureWorkspaceSize;
        char* p = static_cast<char*>(_specialBuffer);
        inWorkspace = (p >= wsStart && p < wsEnd);
      }
      if (!inWorkspace) {
        // Non-workspace buffer — do NOT free, do NOT reset pointer.
        // Caller (NDArray destructor or flushPendingClose) will retry after capture.
        tl_dspFreeSkipCount++;
        clearWriteEventOnExit.keep = true;
        return;
      }
      // Workspace buffer — fall through to reset pointer (no actual CUDA free needed)
      _specialBuffer = nullptr;
      _specialDeviceId.store(-1);
      _isOwnerSpecial = false;
      return;
    }

    // Use the tracked device ID where special buffer was actually allocated
    // This is critical for multi-GPU: buffer may have been allocated on a different device
    // due to failover during OOM, and we must free from the correct device context
    auto bufferDeviceId = _specialDeviceId.load();
    if (bufferDeviceId < 0) {
      // Fallback to _deviceId if _specialDeviceId not set (legacy code path)
      bufferDeviceId = _deviceId.load();
    }

    auto currentDeviceId = AffinityManager::currentDeviceId();
    bool switchedDevice = false;

    if (currentDeviceId != bufferDeviceId && bufferDeviceId >= 0) {
      cudaSetDevice(bufferDeviceId);
      switchedDevice = true;
    }

    auto p = reinterpret_cast<int8_t*>(_specialBuffer);

    // Secondary guard: check if this buffer is within an active capture workspace.
    // The primary guard (line 968) only works DURING capture (tl_graphExecutionActive).
    // After capture ends, workspace-interior pointers from intermediates that outlive
    // capture would reach RELEASE_SPECIAL_WITH_DEVICE → CudaMemoryPool::free() →
    // cudaFreeAsync on interior pointer → "invalid argument" → cudaFree fallback →
    // CUDA context corruption. Short-circuit here to avoid all of that.
    if (memory::CudaMemoryPool::getInstance().isInCaptureWorkspace(_specialBuffer)) {
      _specialBuffer = nullptr;
      _specialDeviceId.store(-1);
      _isOwnerSpecial = false;
      if (switchedDevice) cudaSetDevice(currentDeviceId);
      return;
    }

#if defined(SD_GCC_FUNCTRACE)
    // Record SPECIAL (device) buffer deallocation before releasing
    array::DataBufferLifecycleTracker::getInstance().recordDeallocation(
        _specialBuffer,array::BufferType::SPECIAL);
#endif
    const bool countAsDeviceMemory = !isHostResidentSpecialAllocation(_specialBuffer, _specialAllocBytes);

    // Passive free-trace (MEMORY-diag-gated): log the device pointer being
    // released so stale-address reads can be cross-referenced against freed
    // addresses. NO writes, NO syncs — an active poison here is prohibited:
    // a sync memset serializes the device and breaks capture/replay timing,
    // and an async one races the pool's stream-ordered reuse.
    if (DSP_DIAG_ENABLED(MEMORY) && _workspace == nullptr) {
      DSP_DIAG(MEMORY, "DB_FREE_SPECIAL: db=%p ptr=%p bytes=%lld",
               (void*)this, (void*)p, (long long)getLenInBytes());
    }

    // Use device-aware free - critical for multi-GPU correctness
    tl_dspFreeBytes += getLenInBytes();
    tl_dspFreeCount++;
    bool retained = false;
    if (_workspace == nullptr) {
      // Stream-ordered free on the buffer's (now current) device: the free stream waits for the
      // last write and every recorded use, so the pool can hand the block out again without any
      // host synchronization.
      int freeDevice = bufferDeviceId;
      if (freeDevice < 0) {
        // deleteSpecial() is reachable unprotected from ~DataBuffer() -- never throw here.
        if (const cudaError_t getDevErr = cudaGetDevice(&freeDevice); getDevErr != cudaSuccess) {
          DSP_DIAG(MEMORY, "deleteSpecial: cudaGetDevice failed err=%d (%s)",
                   (int)getDevErr, cudaGetErrorString(getDevErr));
          DebugHelper::clearExpectedCudaErrorNoexcept(getDevErr, "deleteSpecial: cudaGetDevice failed");
          freeDevice = -1;
        }
      }
      cudaStream_t freeStream =
          freeDevice >= 0 ? reinterpret_cast<cudaStream_t>(prepareSpecialFree(freeDevice, nullptr)) : nullptr;
      // A fault recorded by prepareSpecialFree leaves the block unordered against its uses: it is
      // kept out of the pool (and stays charged) rather than handed to the next allocation.
      retained = freeDevice >= 0 && takeSpecialFreeFault() != cudaSuccess;
      if (!retained) memory::CudaMemoryPool::getInstance().free(p, freeDevice, freeStream);
    }

    // count out towards DataBuffer device, only if we're not in workspace
    if (_workspace == nullptr && countAsDeviceMemory && !retained) {
      sd::memory::dischargeDeviceAllocation(bufferDeviceId, getLenInBytes());
    }

    // Restore original device if we switched
    if (switchedDevice) {
      cudaSetDevice(currentDeviceId);
    }
  }

  // Always reset pointer and ownership flag after delete, regardless of whether we owned it
  // This prevents stale pointers from causing allocateSpecial() to skip allocation
  _specialBuffer = nullptr;
  _specialDeviceId.store(-1);
  _isOwnerSpecial = false;
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::freeGpuOnlyNoGuard() {
  deleteSpecial();
  deletePrimary();
  closed = true;
}

void DataBuffer::freeGpuOnly() {
  throwIfFrozen("freeGpuOnly");
  freeGpuOnlyNoGuard();
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::freeGpuOnStreamNoGuard(void* stream) {
  // Free GPU (special) buffer on the specified CUDA stream.
  // This is used by DSP mid-execution flushing to free on the execution stream
  // instead of the default stream 0. When allocations and frees happen on the
  // same stream, the pool can immediately reuse freed memory for new allocations
  // on that stream without cross-stream synchronization.
  if (_specialBuffer != nullptr && getLenInBytes() != 0 && (_workspace != nullptr || !_isOwnerSpecial) &&
      !DebugHelper::inCaptureRegion() && memory::leases::tracks(_specialBuffer)) {
    auto storageDevice = _specialDeviceId.load();
    if (storageDevice < 0) storageDevice = _deviceId.load();
    retireWorkspaceSpecialUses(_specialBuffer, static_cast<size_t>(getLenInBytes()), storageDevice,
                               [this, stream](int device) { return prepareSpecialFree(device, stream); });
  }
  if (_isOwnerSpecial && _specialBuffer != nullptr && getLenInBytes() != 0) {
    //  Use _specialDeviceId to get the device where buffer was actually allocated
    // This may differ from _deviceId due to failover during OOM
    auto bufferDeviceId = _specialDeviceId.load();
    if (bufferDeviceId < 0) {
      // Fallback to _deviceId if _specialDeviceId not set (legacy code path)
      bufferDeviceId = _deviceId.load();
    }
    auto currentDeviceId = AffinityManager::currentDeviceId();
    bool switchedDevice = false;

    if (currentDeviceId != bufferDeviceId) {
      cudaSetDevice(bufferDeviceId);
      switchedDevice = true;
    }

    auto p = reinterpret_cast<void*>(_specialBuffer);
    // 'stream' is a cudaStream_t* (pointer to the handle). prepareSpecialFree keeps it when it
    // belongs to the buffer's device (else this thread's stream for that device) and orders it
    // after the last write and every recorded use — event waits, no host block.
    const bool countAsDeviceMemory = !isHostResidentSpecialAllocation(_specialBuffer, _specialAllocBytes);
    bool retained = false;
    if (_workspace == nullptr) {
      int freeDevice = bufferDeviceId;
      if (freeDevice < 0) {
        if (const cudaError_t getDevErr = cudaGetDevice(&freeDevice); getDevErr != cudaSuccess) {
          DSP_DIAG(MEMORY, "freeGpuOnStreamNoGuard: cudaGetDevice failed err=%d (%s)",
                   (int)getDevErr, cudaGetErrorString(getDevErr));
          DebugHelper::clearExpectedCudaErrorNoexcept(getDevErr, "freeGpuOnStreamNoGuard: cudaGetDevice failed");
          freeDevice = -1;
        }
      }
      cudaStream_t freeStream =
          freeDevice >= 0 ? reinterpret_cast<cudaStream_t>(prepareSpecialFree(freeDevice, stream)) : nullptr;
      // Same contract as deleteSpecial: an unordered block is retained, never pooled.
      retained = freeDevice >= 0 && takeSpecialFreeFault() != cudaSuccess;
      if (!retained) memory::CudaMemoryPool::getInstance().free(p, freeDevice, freeStream);
    }

    // count out towards DataBuffer device, only if we're not in workspace
    if (_workspace == nullptr && countAsDeviceMemory && !retained) {
      sd::memory::dischargeDeviceAllocation(bufferDeviceId, getLenInBytes());
    }

    if (switchedDevice) {
      cudaSetDevice(currentDeviceId);
    }
  }

  // The free above already waited on the write event; it dies with the special buffer.
  clearSpecialWriteEvent();
  _specialBuffer = nullptr;
  _isOwnerSpecial = false;

  // Free host buffer and set closed=true so the destructor's deleteBuffers() is a no-op.
  deletePrimary();
  closed = true;
}

void DataBuffer::freeGpuOnStream(void* stream) {
  throwIfFrozen("freeGpuOnStream");
  freeGpuOnStreamNoGuard(stream);
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::setCountersToZero() {
  _counter.store(0L);
  _writePrimary.store(0L);
  _writeSpecial.store(0L);
  _readPrimary.store(0L);
  _readSpecial.store(0L);
  renewContentGeneration();

  // Write events are created lazily by async copy paths. Constructor/reset does
  // not allocate CUDA objects.
  if (_writeEvent != nullptr) {
    writeEventStreamCache().erase(_writeEvent);
  }
  _writeEventRecorded.store(false);
  _writeEventDeviceId.store(-1);
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::copyCounters(const DataBuffer& other) {
  _counter.store(other._counter);
  _writePrimary.store(other._readSpecial);
  _writeSpecial.store(other._readPrimary);
  _readPrimary.store(other._writeSpecial);
  _readSpecial.store(other._writePrimary);
  renewContentGeneration();
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::copyBufferFrom(const DataBuffer& other, size_t sizeToCopyinBytes, const sd::LongType offsetThis,
                                const sd::LongType offsetOther) {  // copies only to special buffer

  if (other._primaryBuffer == nullptr && other._specialBuffer == nullptr) {
    // A zero-length or closed source has nothing to copy (getLenInBytes reports one element for a
    // zero-length one); any other source without storage is an error, not an empty copy.
    if (other._lenInBytes == 0 || other.closed) return;
    THROW_EXCEPTION("DataBuffer::copyBufferFrom: the source has no buffers");
  }

  // Offsets count elements. Without an explicit size, copy what fits after both offsets.
  const auto thisLen = static_cast<sd::LongType>(getLenInBytes());
  const auto otherLen = static_cast<sd::LongType>(other.getLenInBytes());
  const sd::LongType thisOffsetBytes = offsetThis * static_cast<sd::LongType>(DataTypeUtils::sizeOfElement(_dataType));
  const sd::LongType otherOffsetBytes =
      offsetOther * static_cast<sd::LongType>(DataTypeUtils::sizeOfElement(other._dataType));
  if (offsetThis < 0 || offsetOther < 0 || thisOffsetBytes > thisLen || otherOffsetBytes > otherLen)
    THROW_EXCEPTION("DataBuffer::copyBufferFrom: copy offset is out of bounds");
  const auto thisRemaining = static_cast<size_t>(thisLen - thisOffsetBytes);
  const auto otherRemaining = static_cast<size_t>(otherLen - otherOffsetBytes);
  if (sizeToCopyinBytes == 0) sizeToCopyinBytes = thisRemaining < otherRemaining ? thisRemaining : otherRemaining;
  if (sizeToCopyinBytes == 0) return;
  if (sizeToCopyinBytes > thisRemaining || sizeToCopyinBytes > otherRemaining) {
    std::string msg = "DataBuffer::copyBufferFrom: copying " + std::to_string(sizeToCopyinBytes) +
                      " bytes is out of bounds: the destination has " + std::to_string(thisRemaining) +
                      " bytes after its offset and the source " + std::to_string(otherRemaining);
    THROW_EXCEPTION(msg.c_str());
  }
  if (_specialBuffer == nullptr) THROW_EXCEPTION("DataBuffer::copyBufferFrom: the destination has no special buffer");

  // Use _specialDeviceId for operations on the special buffer
  auto bufferDeviceId = _specialDeviceId.load();
  if (bufferDeviceId < 0) {
    bufferDeviceId = _deviceId.load();  // Fallback for legacy code
  }
  auto currentDeviceId = AffinityManager::currentDeviceId();
  auto* dstPointer = static_cast<int8_t*>(_specialBuffer) + offsetThis * DataTypeUtils::sizeOfElement(_dataType);
  // The device copy is the source whenever it is current, as in DataBuffer::memcpy: a host source
  // read under capture is snapshotted, so replay would re-copy the capture-time bytes instead of
  // the buffer's live contents. The host copy is the source only when it alone is current or when
  // there is no device copy (the guard above guarantees one of them exists).
  const bool primarySource =
      other._primaryBuffer != nullptr &&
      (other._specialBuffer == nullptr || (!other.isSpecialActual() && other.isPrimaryActual()));

  // A special source tagged with another device is routed by placement like DataBuffer::memcpy
  // (memory::routeCudaCopy). Equal tags need no routing: device memory is always tagged with its own
  // device (only host-resident failover keeps the requested device's tag), so every
  // device-memory side is addressable from the shared tag device.
  int copyDeviceId = bufferDeviceId;
  bool routedCopy = false;
  bool peerCopy = false;
  cudaPointerAttributes dstAttrs{}, srcAttrs{};
  if (!primarySource) {
    auto otherDeviceId = other._specialDeviceId.load();
    if (otherDeviceId < 0) otherDeviceId = other._deviceId.load();
    if (otherDeviceId != bufferDeviceId) {
      const void* srcPointer =
          static_cast<const int8_t*>(other._specialBuffer) + offsetOther * DataTypeUtils::sizeOfElement(other._dataType);
      auto attrErr = cudaPointerGetAttributes(&dstAttrs, dstPointer);
      if (attrErr == cudaSuccess) attrErr = cudaPointerGetAttributes(&srcAttrs, srcPointer);
      if (attrErr != cudaSuccess) throwCudaStatus("DataBuffer::copyBufferFrom: pointer attributes failed", attrErr);
      const auto route = memory::routeCudaCopy(dstAttrs, &srcAttrs, bufferDeviceId);
      copyDeviceId = route.device;
      peerCopy = route.peer;
      routedCopy = true;
    }
  }
  const bool switchedDevice = currentDeviceId != copyDeviceId;
  // Fork the copy from the caller's stream and join it back when it runs on another device (see
  // DataBuffer::memcpy); capture records the copy on the capture stream instead.
  cudaStream_t homeStream = asyncTransferStream(false);
  const bool forkJoin = switchedDevice && !fastStreamIsBeingCaptured(&homeStream);
  if (switchedDevice) {
    auto setErr = cudaSetDevice(copyDeviceId);
    if (setErr != cudaSuccess) throwCudaStatus("DataBuffer::copyBufferFrom: copy device switch failed", setErr);
  }
  CopyDeviceScope deviceScope{currentDeviceId, switchedDevice};

  int res = 0;
  cudaStream_t copyStream = asyncTransferStream(switchedDevice);
  // A capturing stream records the copy: a host source goes through a capture snapshot, and device
  // memory on two devices takes the two-hop route instead of the peer API (issueRoutedCopy).
  const bool capturedCopy = fastStreamIsBeingCaptured(&copyStream);
  if (forkJoin)
    tl_streamOrderEvents.order(homeStream, currentDeviceId, copyStream, copyDeviceId,
                               "DataBuffer::copyBufferFrom: copy fork failed");
  // A partial copy must land after an earlier write to this buffer published from another stream.
  if (!capturedCopy) waitForSpecialWriteEvent(copyStream);
  // A partial write must preserve the untouched primary-actual destination bytes, as DataBuffer::memcpy does.
  if (sizeToCopyinBytes < getLenInBytes() && !isSpecialActual() && isPrimaryActual() && _primaryBuffer != nullptr) {
    const void* preserved = _primaryBuffer;
    // Host bytes still landing from a device->host copy: GPU-ordered (host-settled under capture,
    // before the snapshot reads them).
    orderStreamAfterPrimaryPending(reinterpret_cast<void*>(copyStream));
    if (capturedCopy)
      preserved = captureHostSnapshot(preserved, getLenInBytes(), "DataBuffer::copyBufferFrom");
    auto preserveErr =
        memory::CudaMemoryPool::memcpyAsync(_specialBuffer, preserved, getLenInBytes(), cudaMemcpyDefault, copyStream);
    if (preserveErr != cudaSuccess)
      throwCudaStatus("DataBuffer::copyBufferFrom: destination preservation failed", preserveErr);
    // This copy reads `_primaryBuffer` (preserved) as its source: read-pending, not write-pending.
    recordPrimaryReadPending(this, copyStream);
  }
  if (primarySource) {
    // Always use cudaMemcpyAsync with a specific stream instead of synchronous cudaMemcpy.
    // Synchronous cudaMemcpy uses the legacy default stream (stream 0) which implicitly
    // synchronizes with ALL other streams. If any stream on the device has active or
    // recently-invalidated CUDA graph capture, cudaMemcpy fails with error 906
    // (cudaErrorStreamCaptureImplicit). Using cudaMemcpyAsync on a per-thread stream
    // avoids this because cudaStreamPerThread doesn't implicitly sync with named streams.
    const void* hostSource =
        static_cast<const int8_t*>(other._primaryBuffer) + offsetOther * DataTypeUtils::sizeOfElement(other._dataType);
    // The source's host bytes may still be landing from a device->host copy (checkpoint offload):
    // GPU-ordered here, host-settled under capture before the snapshot reads them.
    other.orderStreamAfterPrimaryPending(reinterpret_cast<void*>(copyStream));
    if (capturedCopy) hostSource = captureHostSnapshot(hostSource, sizeToCopyinBytes, "DataBuffer::copyBufferFrom");
    res = memory::CudaMemoryPool::memcpyAsync(dstPointer, hostSource, sizeToCopyinBytes, cudaMemcpyHostToDevice,
                                              copyStream);
    // This copy reads other's primary (hostSource) as its source: read-pending, not write-pending.
    if (res == cudaSuccess) recordPrimaryReadPending(&other, copyStream);
    other.readPrimary();
  } else {
    waitForLastDspCompletionIfNeeded(copyStream);
    other.waitForSpecialWriteEvent(copyStream);
    const void* srcPointer =
        static_cast<const int8_t*>(other._specialBuffer) + offsetOther * DataTypeUtils::sizeOfElement(other._dataType);
    if (peerCopy && capturedCopy) {
      issueRoutedCopy(dstPointer, dstAttrs, srcPointer, &srcAttrs, sizeToCopyinBytes, copyStream, bufferDeviceId,
                      "DataBuffer::copyBufferFrom: captured cross-device copy failed");
    } else if (peerCopy) {
      res = memory::CudaMemoryPool::memcpyPeerAsync(dstPointer, dstAttrs.device, srcPointer, srcAttrs.device,
                                                    sizeToCopyinBytes, copyStream);
    } else {
      res = memory::CudaMemoryPool::memcpyAsync(dstPointer, srcPointer, sizeToCopyinBytes,
                                                routedCopy ? cudaMemcpyDefault : cudaMemcpyDeviceToDevice, copyStream);
    }
    if (res == cudaSuccess) other.recordSpecialWriteEvent(reinterpret_cast<void*>(copyStream));
    other.readSpecial();
  }

  if (res == 0) {
    recordSpecialWriteEvent(copyStream);
    if (forkJoin)
      tl_streamOrderEvents.order(copyStream, copyDeviceId, homeStream, currentDeviceId,
                                 "DataBuffer::copyBufferFrom: copy join failed");
  }

  if (res != 0) {
    if (primarySource) {
      throwCudaStatus("DataBuffer::copyBufferFrom: cudaMemcpy_cudaMemcpyHostToDevice failed", static_cast<cudaError_t>(res));
    } else {
      throwCudaStatus("DataBuffer::copyBufferFrom: cudaMemcpy_cudaMemcpyDeviceToDevice failed", static_cast<cudaError_t>(res));
    }
  }

  writeSpecial();
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::copyBufferFromHost(const void* hostBuffer, size_t sizeToCopyinBytes, const sd::LongType offsetThis,
                                    const sd::LongType offsetHostBuffer) {  // copies only to special buffer

  if (hostBuffer == nullptr) return;

  // Offsets count elements. Without an explicit size, fill what follows the destination offset.
  const auto thisLen = static_cast<sd::LongType>(getLenInBytes());
  const sd::LongType thisOffsetBytes = offsetThis * static_cast<sd::LongType>(DataTypeUtils::sizeOfElement(_dataType));
  if (offsetThis < 0 || offsetHostBuffer < 0 || thisOffsetBytes > thisLen)
    THROW_EXCEPTION("DataBuffer::copyBufferFromHost: copy offset is out of bounds");
  const auto thisRemaining = static_cast<size_t>(thisLen - thisOffsetBytes);
  if (sizeToCopyinBytes == 0) sizeToCopyinBytes = thisRemaining;
  if (sizeToCopyinBytes == 0) return;
  if (sizeToCopyinBytes > thisRemaining) {
    std::string msg = "DataBuffer::copyBufferFromHost: copying " + std::to_string(sizeToCopyinBytes) +
                      " bytes is out of bounds: the destination has " + std::to_string(thisRemaining) +
                      " bytes after its offset";
    THROW_EXCEPTION(msg.c_str());
  }
  if (_specialBuffer == nullptr)
    THROW_EXCEPTION("DataBuffer::copyBufferFromHost: the destination has no special buffer");

  // Use _specialDeviceId for operations on the special buffer
  auto bufferDeviceId = _specialDeviceId.load();
  if (bufferDeviceId < 0) {
    bufferDeviceId = _deviceId.load();  // Fallback for legacy code
  }
  auto currentDeviceId = AffinityManager::currentDeviceId();
  const bool switchedDevice = currentDeviceId != bufferDeviceId;
  // Fork from and join back into the caller's stream when the copy runs on another device (see
  // DataBuffer::memcpy); capture records the copy on the capture stream instead.
  cudaStream_t homeStream = asyncTransferStream(false);
  const bool forkJoin = switchedDevice && !fastStreamIsBeingCaptured(&homeStream);
  if (switchedDevice) {
    auto setErr = cudaSetDevice(bufferDeviceId);
    if (setErr != cudaSuccess) throwCudaStatus("DataBuffer::copyBufferFromHost: copy device switch failed", setErr);
  }
  CopyDeviceScope deviceScope{currentDeviceId, switchedDevice};

  cudaStream_t copyStream = asyncTransferStream(switchedDevice);
  if (forkJoin)
    tl_streamOrderEvents.order(homeStream, currentDeviceId, copyStream, bufferDeviceId,
                               "DataBuffer::copyBufferFromHost: copy fork failed");
  // Ground truth on the copy stream: a capture region around a non-capturing window records nothing.
  const bool capturedCopy = fastStreamIsBeingCaptured(&copyStream);
  // A partial copy must land after an earlier write to this buffer published from another stream.
  if (!capturedCopy) waitForSpecialWriteEvent(copyStream);
  // A capturing stream records the host address and replays re-read it: copy through a snapshot.
  const void* hostSource =
      static_cast<const int8_t*>(hostBuffer) + offsetHostBuffer * DataTypeUtils::sizeOfElement(_dataType);
  if (capturedCopy)
    hostSource = captureHostSnapshot(hostSource, sizeToCopyinBytes, "DataBuffer::copyBufferFromHost");
  int res = memory::CudaMemoryPool::memcpyAsync(
      static_cast<int8_t*>(_specialBuffer) + offsetThis * DataTypeUtils::sizeOfElement(_dataType), hostSource,
      sizeToCopyinBytes, cudaMemcpyHostToDevice, copyStream);

  if (res == 0) {
    recordSpecialWriteEvent(copyStream);
    if (forkJoin)
      tl_streamOrderEvents.order(copyStream, bufferDeviceId, homeStream, currentDeviceId,
                                 "DataBuffer::copyBufferFromHost: copy join failed");
  }

  if (res != 0)
    throwCudaStatus("DataBuffer::copyBufferFromHost: cudaMemcpy_cudaMemcpyHostToDevice failed", static_cast<cudaError_t>(res));

  writeSpecial();
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::setSpecial(void* special, const bool isOwnerSpecial) {
  deleteSpecial();
  _specialBuffer = special;
  _isOwnerSpecial = isOwnerSpecial;

  if (special != nullptr) {
    // Determine the ACTUAL device the pointer lives on, not the thread's current device.
    // Multi-GPU routing can allocate on device 0 while the thread affinity says device 1.
    // Using AffinityManager::currentDeviceId() here would store the wrong device, causing
    // migrate() to attempt cudaMemcpyPeer from a device the pointer isn't actually on.
    int actualDevice = AffinityManager::currentDeviceId();  // fallback
    cudaPointerAttributes ptrAttrs;
    auto attrRes = cudaPointerGetAttributes(&ptrAttrs, special);
    if (attrRes == cudaSuccess && ptrAttrs.type == cudaMemoryTypeDevice) {
      actualDevice = ptrAttrs.device;
    } else if (attrRes != cudaSuccess) {
      DebugHelper::clearExpectedCudaError(attrRes, "setSpecial: cudaPointerGetAttributes failed");
    }
    _deviceId.store(actualDevice);
    _specialDeviceId.store(actualDevice);
  }
}

void DataBuffer::replaceSpecialBuffer(void* newPtr, bool isOwner) {
  throwIfFrozen("replaceSpecialBuffer");
  // Replace _specialBuffer WITHOUT calling deleteSpecial() — caller handles old pointer.
  // This is used for weight migration: old pool pointer already freed via cudaFreeAsync,
  // new direct pointer allocated via cudaMalloc.
  clearSpecialWriteEvent();
  _specialBuffer = newPtr;
  _isOwnerSpecial = isOwner;
  if (newPtr != nullptr) {
    // Determine actual device from CUDA pointer attributes, not thread affinity.
    int actualDevice = AffinityManager::currentDeviceId();  // fallback
    cudaPointerAttributes ptrAttrs;
    auto attrRes = cudaPointerGetAttributes(&ptrAttrs, newPtr);
    if (attrRes == cudaSuccess && ptrAttrs.type == cudaMemoryTypeDevice) {
      actualDevice = ptrAttrs.device;
    } else if (attrRes != cudaSuccess) {
      DebugHelper::clearExpectedCudaError(attrRes, "replaceSpecialBuffer: cudaPointerGetAttributes failed");
    }
    _deviceId.store(actualDevice);
    _specialDeviceId.store(actualDevice);
  }
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::allocateBuffers(const bool allocBoth) {  // always allocate special buffer only (cuda case)
  allocateSpecial();

  if (allocBoth) allocatePrimary();
}

////////////////////////////////////////////////////////////////////////
  void DataBuffer::setToZeroBuffers(const bool both) {
  if(getLenInBytes() < 1 || special() == nullptr)
    return;

  // Use _specialDeviceId for operations on the special buffer
  auto bufferDeviceId = _specialDeviceId.load();
  if (bufferDeviceId < 0) {
    bufferDeviceId = _deviceId.load();  // Fallback for legacy code
  }
  cudaPointerAttributes zeroPtrAttrs;
  auto zeroAttrRes = cudaPointerGetAttributes(&zeroPtrAttrs, special());
  if (zeroAttrRes == cudaSuccess && zeroPtrAttrs.type == cudaMemoryTypeDevice) {
    bufferDeviceId = zeroPtrAttrs.device;
  } else if (zeroAttrRes != cudaSuccess) {
    DebugHelper::clearExpectedCudaError(zeroAttrRes, "setToZeroBuffers: cudaPointerGetAttributes failed");
  }
  const int currentDeviceId = AffinityManager::currentDeviceId();
  // The memset runs with the buffer's device current, on a stream of that device: device memory is
  // addressable only from its own device, and a memset recorded onto another device's capture
  // stream fails at cudaGraphInstantiate. When the caller's stream belongs to another device, the
  // memset is forked onto this thread's fork stream for the buffer's device and joined back, which
  // keeps it ordered with the caller's work both eagerly and under capture. A capturing stream's
  // device cannot be queried (cudaStreamGetDevice invalidates the capture); capture runs with that
  // stream's device current, so the current device stands in for it.
  cudaStream_t homeStream = captureSafeStreamOrDefault();
  const bool homeCaptures = fastStreamIsBeingCaptured(&homeStream);
  const int homeDevice = homeCaptures ? currentDeviceId
                                      : streamDevice(homeStream, currentDeviceId,
                                                     "DataBuffer::setToZeroBuffers: stream device query failed");
  const bool forkJoin = homeDevice != bufferDeviceId;
  const bool switchedDevice = currentDeviceId != bufferDeviceId;
  if (switchedDevice) {
    auto setErr = cudaSetDevice(bufferDeviceId);
    if (setErr != cudaSuccess) throwCudaStatus("DataBuffer::setToZeroBuffers: device switch failed", setErr);
  }
  CopyDeviceScope deviceScope{currentDeviceId, switchedDevice};

  cudaStream_t stream = homeStream;
  if (forkJoin) {
    stream = tl_streamOrderEvents.forkStream(bufferDeviceId, "DataBuffer::setToZeroBuffers: fork stream creation failed");
    tl_streamOrderEvents.orderOn(homeStream, homeDevice, stream, bufferDeviceId,
                                 "DataBuffer::setToZeroBuffers: memset fork failed");
  }
  DSP_DIAG(STREAM_SYNC,
           "STREAM_ROUTE site=setToZeroBuffers db=%p ptr=%p bytes=%lld bufDev=%d homeDev=%d home=%p resolved=%p "
           "forkJoin=%d capture=%d",
           (void*)this, special(), (long long)getLenInBytes(), bufferDeviceId, homeDevice, (void*)homeStream,
           (void*)stream, forkJoin ? 1 : 0, homeCaptures ? 1 : 0);
  // Pool memory is memset only through CudaMemoryPool (allocation readiness contract).
  auto res = memory::CudaMemoryPool::memsetAsync(special(), 0, getLenInBytes(), stream);

  if (res == 901 || res == 906) {
    // cudaErrorStreamCaptureImplicit / cudaErrorStreamCaptureInvalidated
    // Captures diagnostics: stream state, capture flags, buffer details
    cudaStreamCaptureStatus capStatus = cudaStreamCaptureStatusNone;
    unsigned long long capId = 0;
    cudaStreamGetCaptureInfo(stream, &capStatus, &capId);
    cudaGetLastError();
    char msg[512];
    snprintf(msg, sizeof(msg),
             "setToZeroBuffers: pool-level capture error — "
             "err=%d stream=%p capStatus=%d capGraphId=%llu "
             "graphExecActive=%d graphCaptureStream=%p "
             "buf=%p bytes=%lld switchDev=%d dstDev=%d srcDev=%d",
             (int)res, (void*)stream, (int)capStatus, capId,
             (int)tl_graphExecutionActive, (void*)tl_graphCaptureStream,
             special(), (long long)getLenInBytes(),
             (int)switchedDevice, currentDeviceId, bufferDeviceId);
    THROW_EXCEPTION(msg);
  }

  if (res != cudaSuccess) {
    // Host storage the runtime refused to memset is zeroed by a stream-ordered host function, after
    // the stream's earlier work and before its later work, without blocking this thread. Never
    // while capturing: the host memset would be baked into the graph as a host node of a buffer
    // that does not outlive it.
    DebugHelper::clearExpectedCudaError(res, "setToZeroBuffers: cudaMemsetAsync failed");
    cudaPointerAttributes ptrAttrs;
    cudaError_t attrRes = cudaPointerGetAttributes(&ptrAttrs, special());
    bool isHostPtr = (attrRes == cudaSuccess && ptrAttrs.type == cudaMemoryTypeHost);
    if (!isHostPtr) {
      // Also check the pool's pinned host tracking as a fallback
      isHostPtr = sd::memory::CudaMemoryPool::getInstance().isPinnedHostAllocation(special());
    }
    if (attrRes != cudaSuccess) {
      DebugHelper::clearExpectedCudaError(attrRes, "setToZeroBuffers: cudaPointerGetAttributes (fallback) failed");
    }
    if (!isHostPtr || fastStreamIsBeingCaptured(&stream)) {
      // No silent "context recovery" for error 201/200/InvalidResourceHandle here.
      // A dead-stream 201 is a real bug (stale/cross-thread execution stream) and is
      // fixed at the root in platformBeginExecution / DynamicShapePlanExecutor. Fail
      // loud so any remaining stream-lifecycle defect surfaces instead of being masked.
      throwCudaStatus("DataBuffer::setToZeroBuffers: cudaMemsetAsync failed", res);
    }
    struct HostZero {
      void* pointer;
      size_t bytes;
      static void CUDART_CB run(void* data) {
        auto* zero = static_cast<HostZero*>(data);
        std::memset(zero->pointer, 0, zero->bytes);
        delete zero;
      }
    };
    auto* zero = new HostZero{special(), static_cast<size_t>(getLenInBytes())};
    auto hostErr = cudaLaunchHostFunc(stream, &HostZero::run, zero);
    if (hostErr != cudaSuccess) {
      delete zero;
      throwCudaStatus("DataBuffer::setToZeroBuffers: stream-ordered host zeroing failed", hostErr);
    }
  }
  // The zeroing (device memset or host function) is the buffer's latest write either way.
  recordSpecialWriteEvent(stream);
  if (forkJoin)
    tl_streamOrderEvents.orderOn(stream, bufferDeviceId, homeStream, homeDevice,
                                 "DataBuffer::setToZeroBuffers: memset join failed");

  writeSpecial();

  if (both) {
    // A device->host copy still landing in the primary would overwrite the zeros, and so would an
    // async H2D read still in flight on a pinned primary (write-after-read, recordPrimaryReadPending
    // above). Never host-sync while a CUDA graph is capturing (cudaEventSynchronize there is error
    // 900, no matter which of the two events it is) — fail closed instead; the caller must settle
    // either before capture begins.
    if (homeCaptures) {
      if (_primaryPendingRecorded.load(std::memory_order_acquire)) {
        THROW_EXCEPTION(
            "DataBuffer::setToZeroBuffers: a device->host copy is still landing in the primary "
            "buffer while a CUDA graph is being captured. Settle it before capture begins.");
      }
      if (hasPrimaryReadPending(this)) {
        THROW_EXCEPTION(
            "DataBuffer::setToZeroBuffers: a pinned-memory read of the primary buffer is still "
            "in flight while a CUDA graph is being captured. Settle it before capture begins.");
      }
    } else {
      clearPrimaryReadPending(this);
    }
    waitPrimaryPending();
    memset(primary(), 0, getLenInBytes());
    readPrimary();
  }
}



/////////////////////////


template <typename T>
void memcpyWithT(DataBuffer* dst, DataBuffer* src, sd::LongType startingOffset, sd::LongType dstOffset, sd::LongType n) {
  auto sizeOfElement = DataTypeUtils::sizeOfElement(src->getDataType());
  // Calculate copy size in bytes, accounting for offsets
  sd::LongType srcAvailable = src->getLenInBytes() - startingOffset * sizeOfElement;
  sd::LongType dstAvailable = dst->getLenInBytes() - dstOffset * sizeOfElement;
  sd::LongType copyBytes;
  if (n > 0) {
    copyBytes = n * sizeOfElement;
  } else {
    // When n=0, copy as much as fits (min of available src and dst)
    copyBytes = srcAvailable < dstAvailable ? srcAvailable : dstAvailable;
  }
  // Clamp to available space to prevent overruns
  if (copyBytes > srcAvailable) copyBytes = srcAvailable;
  if (copyBytes > dstAvailable) copyBytes = dstAvailable;
  if (copyBytes <= 0) return;

  const bool specialSource = src->isSpecialActual();
  if (!specialSource && !src->isPrimaryActual())
    THROW_EXCEPTION("DataBuffer::memcpy: source has no actual storage");
  if (dst->special() == nullptr || (specialSource ? src->special() : src->primary()) == nullptr)
    THROW_EXCEPTION("DataBuffer::memcpy: missing copy storage");
  void* dstPointer = dst->specialAtOffset<T>(dstOffset);
  void* srcPointer = specialSource ? src->specialAtOffset<T>(startingOffset)
                                   : src->primaryAtOffset<T>(startingOffset);

  // Route by physical placement, not affinity: migration and failover change a buffer's backing
  // independently of its device tag (a failed-over replica is host-resident managed memory still
  // tagged with the requested GPU). memory::routeCudaCopy picks the context that can address both
  // sides, and whether device memory on two devices needs the peer API.
  cudaPointerAttributes dstAttrs{}, srcAttrs{};
  auto res = cudaPointerGetAttributes(&dstAttrs, dstPointer);
  if (res != cudaSuccess) throwCudaStatus("DataBuffer::memcpy: destination attributes failed", res);
  if (specialSource) {
    res = cudaPointerGetAttributes(&srcAttrs, srcPointer);
    if (res != cudaSuccess) throwCudaStatus("DataBuffer::memcpy: source attributes failed", res);
  }
  const auto route = memory::routeCudaCopy(dstAttrs, specialSource ? &srcAttrs : nullptr, dst->deviceId());
  int currentDeviceId;
  res = cudaGetDevice(&currentDeviceId);
  if (res != cudaSuccess) throwCudaStatus("DataBuffer::memcpy: current device query failed", res);
  const bool switchedDevice = currentDeviceId != route.device;
  // The caller's kernels run on its own stream and do not wait on per-buffer write events, so a
  // copy issued on another device is forked from that stream and joined back into it. Capture
  // records the copy on the capture stream instead and needs neither.
  cudaStream_t homeStream = asyncTransferStream(false);
  const bool forkJoin = switchedDevice && !fastStreamIsBeingCaptured(&homeStream);
  if (switchedDevice) {
    res = cudaSetDevice(route.device);
    if (res != cudaSuccess) throwCudaStatus("DataBuffer::memcpy: copy device switch failed", res);
  }
  CopyDeviceScope deviceScope{currentDeviceId, switchedDevice};

  cudaStream_t stream = asyncTransferStream(switchedDevice);
  // A capturing stream records the copy: host sources go through capture snapshots, and device
  // memory on two devices takes the two-hop route instead of the peer API (issueRoutedCopy).
  const bool capturedCopy = fastStreamIsBeingCaptured(&stream);
  DSP_DIAG(STREAM_SYNC,
           "STREAM_ROUTE site=memcpyWithT dst=%p src=%p bytes=%lld dstDev=%d srcDev=%d copyDev=%d peer=%d "
           "forkJoin=%d resolved=%p",
           dst->special(), specialSource ? src->special() : src->primary(),
           (long long)copyBytes, dst->deviceId(), src->deviceId(), route.device, route.peer ? 1 : 0,
           forkJoin ? 1 : 0, (void*)stream);
  if (forkJoin)
    tl_streamOrderEvents.order(homeStream, currentDeviceId, stream, route.device, "DataBuffer::memcpy: copy fork failed");
  waitForLastDspCompletionIfNeeded(stream);
  dst->waitForSpecialWriteEvent(stream);
  if (copyBytes < dst->getLenInBytes() && !dst->isSpecialActual() && dst->isPrimaryActual()) {
    // A partial write must preserve the untouched primary-actual destination bytes.
    const void* preserved = dst->primary();
    // Host bytes still landing from a device->host copy: GPU-ordered (host-settled under capture).
    dst->orderStreamAfterPrimaryPending(reinterpret_cast<void*>(stream));
    if (capturedCopy)
      preserved = captureHostSnapshot(preserved, static_cast<size_t>(dst->getLenInBytes()), "DataBuffer::memcpy");
    res = memory::CudaMemoryPool::memcpyAsync(dst->special(), preserved, dst->getLenInBytes(), cudaMemcpyDefault, stream);
    if (res != cudaSuccess) throwCudaStatus("DataBuffer::memcpy: destination preservation failed", res);
    // This copy reads dst->primary() (preserved) as its source: read-pending, not write-pending.
    recordPrimaryReadPending(dst, stream);
  }
  if (specialSource) {
    src->waitForSpecialWriteEvent(stream);
    if (route.peer && capturedCopy) {
      issueRoutedCopy(dstPointer, dstAttrs, srcPointer, &srcAttrs, static_cast<size_t>(copyBytes), stream,
                      dst->deviceId(), "DataBuffer::memcpy: captured cross-device copy failed");
    } else if (route.peer) {
      res = memory::CudaMemoryPool::memcpyPeerAsync(dstPointer, dstAttrs.device, srcPointer, srcAttrs.device, copyBytes, stream);
    } else {
      res = memory::CudaMemoryPool::memcpyAsync(dstPointer, srcPointer, copyBytes, cudaMemcpyDefault, stream);
    }
  } else {
    // Host-actual input must read PRIMARY storage, not stale special storage.
    const void* hostSource = srcPointer;
    // The source's host bytes may still be landing from a device->host copy (checkpoint offload).
    src->orderStreamAfterPrimaryPending(reinterpret_cast<void*>(stream));
    if (capturedCopy) hostSource = captureHostSnapshot(srcPointer, static_cast<size_t>(copyBytes), "DataBuffer::memcpy");
    res = memory::CudaMemoryPool::memcpyAsync(dstPointer, hostSource, copyBytes, cudaMemcpyDefault, stream);
  }
  if (res != cudaSuccess) throwCudaStatus("DataBuffer::memcpy: asynchronous copy failed", res);

  // A copy is an asynchronous READ of its source too. Publish on the ORIGINAL
  // DataBuffer so releaseForOwner/deleteSpecial can order retirement after it.
  // A raw external pointer shell cannot convey its allocation owner's identity;
  // NDArray publication must use copyBufferFromNDArray instead of creating such a shell.
  if (specialSource) {
    src->recordSpecialWriteEvent(reinterpret_cast<void*>(stream));
    src->readSpecial();
  } else {
    // This copy reads src's primary (hostSource) as its source: read-pending, not write-pending.
    // Owning primary storage can retire this DMA read. Borrowed/workspace storage
    // additionally needs its physical owner (not a DataBuffer reference) retained.
    recordPrimaryReadPending(src, stream);
    src->readPrimary();
  }
  // Publish the destination access for consumers on other streams without a host barrier.
  dst->recordSpecialWriteEvent(stream);
  if (forkJoin)
    tl_streamOrderEvents.order(stream, route.device, homeStream, currentDeviceId, "DataBuffer::memcpy: copy join failed");
  dst->writeSpecial();
}
BUILD_SINGLE_TEMPLATE(void memcpyWithT, (DataBuffer* dst, DataBuffer* src, sd::LongType startingOffset, sd::LongType dstOffset, sd::LongType n), SD_COMMON_TYPES);
// FP8 storage is intentionally outside SD_COMMON_TYPES (and has no selective-rendering
// flag), so dispatch both formats explicitly. memcpyWithT uses T only for element-offset
// arithmetic, which is exact for any fixed-width type; string buffers (offset header plus
// variable-length payload) stay unsupported.
template void memcpyWithT<float8>(DataBuffer*, DataBuffer*, sd::LongType, sd::LongType, sd::LongType);
template void memcpyWithT<float8_e5m2>(DataBuffer*, DataBuffer*, sd::LongType, sd::LongType, sd::LongType);

void DataBuffer::memcpy(DataBuffer* dst, DataBuffer* src,
                        sd::LongType startingOffset, sd::LongType dstOffset, sd::LongType n) {
  const auto dataType = src->getDataType();
  if (dataType == DataType::FLOAT8) {
    memcpyWithT<float8>(dst, src, startingOffset, dstOffset, n);
    return;
  }
  if (dataType == DataType::FLOAT8_E5M2) {
    memcpyWithT<float8_e5m2>(dst, src, startingOffset, dstOffset, n);
    return;
  }
  BUILD_SINGLE_SELECTOR(dataType, memcpyWithT, (dst, src, startingOffset, dstOffset, n), SD_COMMON_TYPES);
}

namespace {
// Per-thread pinned staging for non-peer migrations, reused across calls (pinned allocation is
// expensive and shares the pinned budget with failover storage). Reuse is stream-ordered: the
// event `released` marks the completion of the last copy that read the scratch, and the next
// writer waits for it on the GPU. A replaced scratch is freed through CudaMemoryPool, which
// defers the pinned free until the stream it is handed has passed that point. The live scratch is
// retired with every other tracked host allocation by CudaMemoryPool::release().
struct MigrateStageScratch {
  void* pointer = nullptr;
  size_t capacity = 0;
  cudaEvent_t released = nullptr;
  int releasedDevice = -1;
  bool pending = false;

  ~MigrateStageScratch() {
    // No CUDA API call here — see helpers/cuda/ThreadCudaHandleRetirement.h. This thread may be
    // mid-exit.
    sd::memory::retireEvent(released, releasedDevice);
  }

  // Returns a scratch of at least `bytes` that `writer` (a stream of the current device) may
  // fill: `writer` first waits for the previous reader.
  void* acquire(memory::CudaMemoryPool& pool, size_t bytes, cudaStream_t writer) {
    if (pending) {
      auto err = cudaStreamWaitEvent(writer, released, 0);
      if (err != cudaSuccess) throwCudaStatus("DataBuffer::migrate: staging reuse wait failed", err);
    }
    if (capacity < bytes) {
      // Freed behind `writer`, which already waits for the scratch's last reader.
      if (pointer != nullptr) pool.free(pointer, -1, writer);
      pointer = pool.allocatePinnedHost(bytes);
      capacity = pointer != nullptr ? bytes : 0;
      pending = false;
    }
    return pointer;
  }

  // Marks `reader` (a stream of the current device) as the last stream reading the scratch.
  void releaseAfter(cudaStream_t reader) {
    int device = -1;
    auto err = cudaGetDevice(&device);
    if (err != cudaSuccess) throwCudaStatus("DataBuffer::migrate: staging device query failed", err);
    if (released != nullptr && releasedDevice != device) {
      // An event records only on its own device. Waits already enqueued on it stay valid.
      int restoreDevice = device;
      if (releasedDevice >= 0 && cudaSetDevice(releasedDevice) == cudaSuccess) {
        cudaEventDestroy(released);
        cudaSetDevice(restoreDevice);
      }
      released = nullptr;
      releasedDevice = -1;
    }
    if (released == nullptr) {
      err = cudaEventCreateWithFlags(&released, cudaEventDisableTiming);
      if (err != cudaSuccess) {
        released = nullptr;
        throwCudaStatus("DataBuffer::migrate: staging event creation failed", err);
      }
      releasedDevice = device;
    }
    err = cudaEventRecord(released, reader);
    if (err != cudaSuccess) throwCudaStatus("DataBuffer::migrate: staging release record failed", err);
    pending = true;
  }
};
thread_local MigrateStageScratch tl_migrateStageScratch;
}  // namespace

////////////////////////////////////////////////////////////////////////
void DataBuffer::migrate() {
  // Captured/frozen storage addresses must remain stable for replay.
  if (isConstant || DebugHelper::inCaptureRegion()) return;
  std::lock_guard<std::mutex> lock(_deleteMutex);
  if (closed || _frozenRefCount.load(std::memory_order_relaxed) > 0 || _lenInBytes == 0) return;

  const int requestedDevice = AffinityManager::currentDeviceId();
  MigrationDeviceScope restoreDevice{requestedDevice};
  auto& pool = memory::CudaMemoryPool::getInstance();
  auto& counter = memory::MemoryCounter::getInstance();

  // Snapshot accounting identity separately from CUDA's physical copy/free
  // device. A pointer-attribute correction must not lose the original charge.
  void* const oldBuffer = _specialBuffer;
  const int oldSpecialDevice = _specialDeviceId.load();
  const int oldChargeDevice = oldSpecialDevice >= 0 ? oldSpecialDevice : _deviceId.load();
  const bool oldOwner = _isOwnerSpecial;
  memory::Workspace* const oldWorkspace = _workspace;
  const LongType bytes = _lenInBytes;
  const LongType oldAllocBytes = _specialAllocBytes;
  constexpr LongType MAX_MIGRATE_BYTES = 16LL * 1024 * 1024 * 1024;
  if (bytes <= 0 || bytes > MAX_MIGRATE_BYTES ||
      static_cast<size_t>(bytes) < DataTypeUtils::sizeOfElement(_dataType))
    THROW_EXCEPTION("DataBuffer::migrate: invalid allocation length");
  if (oldBuffer != nullptr && oldAllocBytes > 0 && oldAllocBytes < bytes)
    THROW_EXCEPTION("DataBuffer::migrate: source allocation is smaller than its logical length");

  struct Location {
    int device;
    cudaMemoryType type;
    bool host;
  };
  auto locate = [](void* pointer, size_t extent, int allocationDevice) {
    cudaPointerAttributes attrs;
    auto err = cudaPointerGetAttributes(&attrs, pointer);
    if (err != cudaSuccess) throwCudaStatus("DataBuffer::migrate: invalid allocation pointer", err);
    if (attrs.type != cudaMemoryTypeDevice && attrs.type != cudaMemoryTypeManaged && attrs.type != cudaMemoryTypeHost)
      THROW_EXCEPTION("DataBuffer::migrate: unregistered special allocation");
    // Host-preferred managed allocations deliberately carry a GPU allocation ID.
    // Only device pointers have an authoritative physical device in attrs.device.
    return Location{attrs.type == cudaMemoryTypeDevice ? attrs.device : allocationDevice,
                    attrs.type, isHostResidentSpecialAllocation(pointer, extent, true)};
  };

  Location oldLocation{oldChargeDevice, cudaMemoryTypeHost, true};
  if (oldBuffer != nullptr)
    oldLocation = locate(oldBuffer, oldAllocBytes > 0 ? oldAllocBytes : bytes, oldChargeDevice);
  const bool oldCaptureWorkspace = oldBuffer != nullptr && pool.isInCaptureWorkspace(oldBuffer);
  const bool releaseOld = oldBuffer != nullptr && oldOwner && oldWorkspace == nullptr && !oldCaptureWorkspace;
  const LongType oldCharge = releaseOld && !oldLocation.host ? bytes : 0;
  const int numDevices = AffinityManager::numberOfDevices();
  if (requestedDevice < 0 || requestedDevice >= numDevices ||
      (oldBuffer != nullptr && !oldLocation.host && (oldLocation.device < 0 || oldLocation.device >= numDevices)) ||
      (oldCharge > 0 && (oldChargeDevice < 0 || oldChargeDevice >= numDevices)))
    THROW_EXCEPTION("DataBuffer::migrate: invalid device identity");

  // A real same-device allocation is a no-op, but repair BOTH IDs, including
  // the old pointer-attribute-correction early return. Host residency is not a
  // same-device allocation: migrating it to VRAM must acquire a new charge.
  if (oldBuffer != nullptr && !oldLocation.host && oldLocation.device == requestedDevice) {
    if (!counter.transferDeviceAllocation(oldChargeDevice, oldCharge, requestedDevice, oldCharge))
      THROW_EXCEPTION("DataBuffer::migrate: corrected device charge exceeds memory limits");
    _deviceId.store(requestedDevice);
    _specialDeviceId.store(requestedDevice);
    return;
  }

  // _workspace owns BOTH primary and special storage. Detaching just special
  // by clearing it would make deletePrimary free an interior workspace pointer;
  // leaving it set would leak the new pool allocation and suppress its charge.
  // This representation cannot express split ownership. Reject before allocating
  // rather than corrupt primary ownership or silently report a successful move.
  if (oldWorkspace != nullptr)
    THROW_EXCEPTION("DataBuffer::migrate: workspace-attached buffers require explicit detachment before migration");

  // Requested-device admission happens before any target allocation. Padding is
  // physical capacity only: MemoryCounter consistently charges logical bytes.
  // Admission and commit must validate the same live charge; pool reservations
  // are physical reuse capacity, not a discount on MemoryCounter's live bytes.
  if (!counter.transferDeviceAllocation(oldChargeDevice, oldCharge, requestedDevice, bytes, false)) {
      sd_printf("MIGRATION_ADMISSION_REJECT db=%p oldBuffer=%p physicalSourceDevice=%d oldChargeDevice=%d oldOwner=%d oldCaptureWorkspace=%d host=%d oldCharge=%lld bytes=%lld requestedDevice=%d\n",
                static_cast<void*>(this), oldBuffer, oldLocation.device, oldChargeDevice,
                static_cast<int>(oldOwner), static_cast<int>(oldCaptureWorkspace),
                static_cast<int>(oldLocation.host), static_cast<long long>(oldCharge),
                static_cast<long long>(bytes), requestedDevice);
      THROW_EXCEPTION("DataBuffer::migrate: requested target exceeds device or DEVICE-group memory limits");
  }

  auto* callerStream = LaunchContext::defaultContext()->getCudaStream();
  if (fastStreamIsBeingCaptured(callerStream)) return;
  const bool copyPrimary = _primaryBuffer != nullptr && (oldBuffer == nullptr || !isSpecialActual());
  void* const copySource = copyPrimary ? _primaryBuffer : oldBuffer;
  if (copyPrimary && _primaryAllocBytes > 0 && _primaryAllocBytes < bytes)
    THROW_EXCEPTION("DataBuffer::migrate: primary allocation is smaller than its logical length");

  // Source consumers/writers must finish before the copy reads the old storage and before it is
  // retired. Ordered on the GPU (event waits) on whichever stream reads the source; no host wait.
  const int sourceDevice = oldLocation.device >= 0 ? oldLocation.device : requestedDevice;
  cudaStream_t sourceLaunchStream = nullptr;
  if (oldBuffer != nullptr) {
    AffinityManager::setCurrentNativeDevice(sourceDevice);
    auto* sourceStream = LaunchContext::defaultContext()->getCudaStream();
    if (fastStreamIsBeingCaptured(sourceStream))
      THROW_EXCEPTION("DataBuffer::migrate: source stream is capturing");
    if (sourceStream != nullptr) sourceLaunchStream = *sourceStream;
  }
  // Makes `reader` (a stream of `readerDevice`) wait for the pending write event, the source
  // device's launch stream and every recorded use — or the source device's legacy stream when the
  // writers are unknown.
  auto orderAfterSource = [&](cudaStream_t reader, int readerDevice) {
    if (oldBuffer == nullptr) return;
    waitForSpecialWriteEvent(reader);
    if (sourceLaunchStream != nullptr)
      tl_streamOrderEvents.order(sourceLaunchStream, sourceDevice, reader, readerDevice,
                                 "DataBuffer::migrate: source-stream ordering failed");
    orderStreamAfterUses(reinterpret_cast<void*>(reader), readerDevice, /*forFree=*/false);
    if (sourceDevice != readerDevice) {
      bool unknownWriters;
      {
        std::lock_guard<std::mutex> useLock(_useStreamsMutex);
        unknownWriters = _useStreamCount == 0 || _untrackedUse.load(std::memory_order_relaxed);
      }
      if (unknownWriters)
        tl_streamOrderEvents.orderOn(cudaStreamLegacy, sourceDevice, reader, readerDevice,
                                     "DataBuffer::migrate: source legacy-stream ordering failed");
    }
  };

  const auto startTime = std::chrono::high_resolution_clock::now();
  const size_t allocSize = static_cast<size_t>(bytes) + 8;
  MigrationAllocation candidate(pool, requestedDevice);
  MigrationAllocation retired(pool, oldLocation.device >= 0 ? oldLocation.device : requestedDevice);
  AffinityManager::setCurrentNativeDevice(requestedDevice);
  candidate.pointer = pool.allocate(allocSize, requestedDevice, cudaStreamPerThread, &candidate.device);
  if (candidate.pointer == nullptr) THROW_EXCEPTION("[DEVICE] migrate allocation failed");
  candidate.owned = !pool.isInCaptureWorkspace(candidate.pointer);
  Location target = locate(candidate.pointer, allocSize, candidate.device);
  candidate.device = target.device >= 0 ? target.device : requestedDevice;
  if (candidate.device < 0 || candidate.device >= numDevices)
    THROW_EXCEPTION("DataBuffer::migrate: pool returned an invalid target device");

  // Preserve the non-peer safety policy without replacing an unguarded raw
  // candidate in handleNonPeerFailover(). The pool's normal non-peer path is
  // host-preferred managed memory; do NOT prefetch those pages back into VRAM.
  if (target.type == cudaMemoryTypeDevice && candidate.device != requestedDevice &&
      !pool.isPeerAccessEnabled(requestedDevice, candidate.device)) {
    MigrationAllocation pinned(pool, requestedDevice);
    pinned.pointer = pool.allocatePinnedHost(allocSize);
    if (pinned.pointer == nullptr) THROW_EXCEPTION("DataBuffer::migrate: non-peer pinned allocation failed");
    const auto pinnedLocation = locate(pinned.pointer, allocSize, requestedDevice);
    // Both allocations remain scoped until the replacement is fully classified.
    void* displaced = candidate.pointer;
    const int displacedDevice = candidate.device;
    const bool displacedOwner = candidate.owned;
    candidate.pointer = pinned.pointer;
    candidate.device = requestedDevice;
    candidate.owned = true;
    pinned.pointer = displaced;
    pinned.device = displacedDevice;
    pinned.owned = displacedOwner;
    target = pinnedLocation;
  }

  // Use explicit non-capturing stream ordering. The transaction is stream-ordered rather than
  // host-completed: accounting commit and pointer publication are host bookkeeping, and every
  // GPU consumer of either block (later compute, the retiring free, an unwinding free) is ordered
  // behind the copy stream with event waits below.
  AffinityManager::setCurrentNativeDevice(candidate.device);
  cudaStream_t copyStream = cudaStreamPerThread;
  if (fastStreamIsBeingCaptured(&copyStream))
    THROW_EXCEPTION("DataBuffer::migrate: target stream is capturing");
  if (copySource != nullptr) {
    cudaError_t err;
    // Remote-device source policy: without peer access, source memory on another
    // device is addressable ONLY from that device's context. The Device/Device
    // branch handles peer device-to-device copies, but pool failover can hand
    // back a HOST-RESIDENT target (managed preferred-CPU, or pinned) — host
    // pages are visible to every context, so the plain Default copy runs on this
    // context and raises cudaErrorInvalidValue when it dereferences the remote
    // source (observed: gdn_out_8 on dev1 -> managed failover target on dev0,
    // no P2P). Stage through pinned host on the SOURCE device instead — the
    // same non-peer safety policy the target guard above enforces.
    const bool remoteDeviceSource = !copyPrimary && oldLocation.type == cudaMemoryTypeDevice &&
                                    oldLocation.device != candidate.device;
    if (remoteDeviceSource && !pool.isPeerAccessEnabled(candidate.device, oldLocation.device)) {
      // Per-thread reusable pinned staging (MigrateStageScratch), stream-ordered end to end:
      // source-device D2H into the scratch, then the destination-device copy waits for it by
      // event, and the next reuse waits for that copy. No host wait.
      AffinityManager::setCurrentNativeDevice(oldLocation.device);
      cudaStream_t stageStream = cudaStreamPerThread;
      orderAfterSource(stageStream, oldLocation.device);
      if (target.type != cudaMemoryTypeDevice) {
        // Host-resident target (pinned or host-preferred managed) is addressable from the source
        // context: copy straight into it there, no staging and no host-to-host copy.
        err = memory::CudaMemoryPool::memcpyAsync(candidate.pointer, copySource, bytes, cudaMemcpyDefault,
                                                  stageStream);
        if (err != cudaSuccess) throwCudaStatus("DataBuffer::migrate: remote-source copy failed", err);
        tl_streamOrderEvents.orderOn(stageStream, oldLocation.device, cudaStreamPerThread, candidate.device,
                                     "DataBuffer::migrate: remote-source copy ordering failed");
        AffinityManager::setCurrentNativeDevice(candidate.device);
        copyStream = cudaStreamPerThread;
        err = cudaSuccess;
      } else {
        // Device target: D2H into the pinned scratch on the source device, then H2D on the
        // destination device behind it.
        void* stage = tl_migrateStageScratch.acquire(pool, allocSize, stageStream);
        if (stage == nullptr)
          THROW_EXCEPTION("DataBuffer::migrate: remote-source pinned staging allocation failed");
        err = memory::CudaMemoryPool::memcpyAsync(stage, copySource, bytes, cudaMemcpyDeviceToHost, stageStream);
        if (err != cudaSuccess) throwCudaStatus("DataBuffer::migrate: remote-source staging copy failed", err);
        tl_streamOrderEvents.orderOn(stageStream, oldLocation.device, cudaStreamPerThread, candidate.device,
                                     "DataBuffer::migrate: staging hand-off ordering failed");
        AffinityManager::setCurrentNativeDevice(candidate.device);
        copyStream = cudaStreamPerThread;
        err = memory::CudaMemoryPool::memcpyAsync(candidate.pointer, stage, bytes, cudaMemcpyHostToDevice,
                                                  copyStream);
        if (err == cudaSuccess) tl_migrateStageScratch.releaseAfter(copyStream);
      }
    } else if (!copyPrimary && oldLocation.type == cudaMemoryTypeDevice && target.type == cudaMemoryTypeDevice &&
        oldLocation.device != candidate.device) {
      orderAfterSource(copyStream, candidate.device);
      err = memory::CudaMemoryPool::memcpyPeerAsync(candidate.pointer, candidate.device, copySource, oldLocation.device, bytes, copyStream);
    } else {
      // Default direction handles pinned host and managed residency, as well as
      // actual-target-equals-source failover (a real copy, not an early return).
      orderAfterSource(copyStream, candidate.device);
      err = memory::CudaMemoryPool::memcpyAsync(candidate.pointer, copySource, bytes, cudaMemcpyDefault, copyStream);
    }
    if (err != cudaSuccess) throwCudaStatus("DataBuffer::migrate: copy failed", err);
  } else {
    // Nothing to copy, but the old storage is still retired behind its last use.
    orderAfterSource(copyStream, candidate.device);
  }
  // No host wait: everything that touches either block next is ordered behind the copy stream —
  // the caller's launch stream (later compute on the migrated buffer), the per-thread stream the
  // old block is retired on, and (on unwind) the candidate's own per-thread stream, which IS the
  // copy stream. A pageable primary source is staged before memcpyAsync returns.
  if (callerStream != nullptr && *callerStream != nullptr)
    tl_streamOrderEvents.orderOn(copyStream, candidate.device, *callerStream,
                                 streamDevice(*callerStream, requestedDevice, "DataBuffer::migrate"),
                                 "DataBuffer::migrate: caller-stream ordering failed");
  if (releaseOld && retired.device >= 0 && retired.device != candidate.device)
    tl_streamOrderEvents.orderOn(copyStream, candidate.device, cudaStreamPerThread, retired.device,
                                 "DataBuffer::migrate: retire ordering failed");

  // Publish the migration copy completion event on candidate.device while it is
  // active, so cross-thread readers/frees on any other stream (e.g. an async
  // transfer worker returning to a caller thread) order behind copyStream.
  recordSpecialWriteEvent(reinterpret_cast<void*>(copyStream));

  const LongType newCharge = candidate.owned && !target.host ? bytes : 0;
  // Restore the caller before the commit too: even a failed device switch must
  // leave the original allocation and accounting untouched.
  AffinityManager::setCurrentDevice(requestedDevice);
  if (!counter.transferDeviceAllocation(oldChargeDevice, oldCharge, candidate.device, newCharge))
    THROW_EXCEPTION("DataBuffer::migrate: actual target exceeds device or DEVICE-group memory limits");

  // Commit contains no allocation, CUDA call or throwing diagnostics. Destructors
  // retire old storage only AFTER publication and never count it out a second time.
  _specialBuffer = candidate.pointer;
  _specialAllocBytes = allocSize;
  _isOwnerSpecial = candidate.owned;
  _specialDeviceId.store(candidate.device);
  _deviceId.store(candidate.device);
  candidate.pointer = nullptr;
  retired.pointer = releaseOld ? oldBuffer : nullptr;

  // The copy stream already waited on the old write event and recorded uses (and the old block is
  // retired behind it). Keep the write event recorded on copyStream above and restart the use set
  // with this thread's launch stream, which waits for the copy.
  orderStreamAfterUses(reinterpret_cast<void*>(copyStream), candidate.device, /*forFree=*/true);
  noteSpecialUse();
  if (copyPrimary) readSpecial();
  tl_dspAllocBytes += bytes;
  tl_dspAllocCount++;
  if (releaseOld) {
    tl_dspFreeBytes += bytes;
    tl_dspFreeCount++;
  }

  try {
    const auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::high_resolution_clock::now() - startTime).count();
    if (copySource != nullptr) {
      const auto transferType = copyPrimary || oldLocation.host ? TransferType::HOST_TO_DEVICE :
          target.host ? TransferType::DEVICE_TO_HOST :
          oldLocation.device == candidate.device ? TransferType::DEVICE_TO_DEVICE : TransferType::PEER_TO_PEER;
      TransferMetrics::getInstance().recordTransfer(transferType, bytes, duration,
                                                     oldLocation.device, candidate.device);
    }
    DSP_DIAG(MEMORY, "DB_MIGRATE: db=%p old=%p new=%p bytes=%lld requested=%d actual=%d oldCharge=%lld newCharge=%lld",
             (void*)this, oldBuffer, _specialBuffer, (long long)bytes, requestedDevice, candidate.device,
             (long long)oldCharge, (long long)newCharge);
  } catch (...) {
    safeSetErrorContext(1, "DataBuffer::migrate: lifecycle diagnostics failed with an unknown exception");
    sd_printf("DataBuffer::migrate: diagnostics failed after successful migration\n", "");
  }
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::writePrimary() const {
  const LongType tick = _counter.fetch_add(1, std::memory_order_relaxed) + 1;
  _writePrimary.store(tick, std::memory_order_release);
}
void DataBuffer::writeSpecial() const {
  const LongType tick = _counter.fetch_add(1, std::memory_order_relaxed) + 1;
  _writeSpecial.store(tick, std::memory_order_release);
  // Remember the launching stream so the free/readback of this buffer is ordered after it
  // (noteSpecialUse). The allocator's readiness event covers allocation, not later writes.
  noteSpecialUse();
}
void DataBuffer::readPrimary() const {
  const LongType tick = _counter.fetch_add(1, std::memory_order_relaxed) + 1;
  _readPrimary.store(tick, std::memory_order_release);
}
void DataBuffer::readSpecial() const {
  const LongType tick = _counter.fetch_add(1, std::memory_order_relaxed) + 1;
  _readSpecial.store(tick, std::memory_order_release);
  noteSpecialUse();
}
bool DataBuffer::tracksContentWrites() const { return true; }
bool DataBuffer::isPrimaryActual() const {
  const LongType ws = _writeSpecial.load(std::memory_order_acquire);
  return (_writePrimary.load(std::memory_order_acquire) > ws ||
          _readPrimary.load(std::memory_order_acquire) > ws);
}
bool DataBuffer::isSpecialActual() const {
  const LongType wp = _writePrimary.load(std::memory_order_acquire);
  return (_writeSpecial.load(std::memory_order_acquire) > wp ||
          _readSpecial.load(std::memory_order_acquire) > wp);
}

}  // namespace sd
