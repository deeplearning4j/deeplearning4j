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

#include <helpers/cuda/ThreadCudaHandleRetirement.h>
#include <helpers/DebugHelper.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <graph/DspDiagnostics.h>

#include <atomic>
#include <mutex>
#include <vector>

namespace sd {
namespace memory {

namespace {

struct RetiredThreadCudaHandle {
  cudaEvent_t event = nullptr;
  cudaStream_t stream = nullptr;
  void* pinnedHostPointer = nullptr;
  cudaEvent_t waitOnEvent = nullptr;  // only meaningful together with pinnedHostPointer
  void* devicePoolPointer = nullptr;  // only meaningful together with releaseStream
  cudaStream_t releaseStream = nullptr;  // ordering stream for devicePoolPointer's pool free
  void* rawPinnedHostPointer = nullptr;  // freed via raw cudaFreeHost, NOT pool-tracked
  int device = -1;
};

std::mutex g_retiredThreadCudaHandlesMutex;
std::vector<RetiredThreadCudaHandle> g_retiredThreadCudaHandles;
// Relaxed-load fast path: lets every hot call site (tryOrderOn, cross-device order/relay
// acquisition, PinnedUploadRing::stage) skip the mutex entirely when there is nothing retired,
// which is true the overwhelming majority of calls (thread churn is comparatively rare).
std::atomic<size_t> g_retiredThreadCudaHandlesPending{0};

// Re-entrancy guard: drainRetiredThreadCudaHandles()'s pinned-pointer branch calls back into
// CudaMemoryPool::getInstance().free(), which (for an untracked pointer) could in principle reach
// another drain call site on the same thread before this call returns. Trivially destructible,
// so it is safe to touch even if read right up to thread-exit. The RAII guard below (an ordinary,
// non-thread_local stack object) is what actually sets/clears it on every return path; it runs at
// normal function-return time on a live thread, nothing like the banned "CUDA call from a
// thread_local destructor during TLS teardown" pattern this whole facility exists to avoid.
thread_local bool tl_drainingRetiredThreadCudaHandles = false;

struct DrainGuard {
  bool armed;
  DrainGuard() : armed(!tl_drainingRetiredThreadCudaHandles) {
    if (armed) tl_drainingRetiredThreadCudaHandles = true;
  }
  ~DrainGuard() {
    if (armed) tl_drainingRetiredThreadCudaHandles = false;
  }
  // Whether this guard actually acquired the re-entrancy slot (false means we are already
  // inside a drain on this thread and must bail out immediately without touching anything).
  bool acquired() const { return armed; }
};

// Clears a sticky CUDA error ONLY if it matches the error code just observed from `err` — mirrors
// the existing codebase idiom (see helpers/cuda/PointersManager.cu's reclaim(), which guards
// cudaGetLastError() behind `cudaPeekAtLastError() == cudaErrorNotReady`). This avoids swallowing
// a different, unrelated sticky error that may have been raised after `err` was captured.
void clearStickyError(cudaError_t err) {
  if (err != cudaSuccess && cudaPeekAtLastError() == err) cudaGetLastError();
}

// Called from thread_local destructors during TLS teardown: mutex + vector push only, zero CUDA
// calls. A failed push (allocation failure) leaks the handle rather than throwing out of a
// destructor, which would terminate the process.
void push(RetiredThreadCudaHandle&& handle) noexcept {
  try {
    std::lock_guard<std::mutex> lock(g_retiredThreadCudaHandlesMutex);
    g_retiredThreadCudaHandles.push_back(handle);
    g_retiredThreadCudaHandlesPending.fetch_add(1, std::memory_order_relaxed);
  } catch (...) {
  }
}

}  // namespace

bool callerStreamCaptures(cudaStream_t stream) {
  // Ground truth, no flags (INC-30effbd0a500). First on the stream capture records into when this thread
  // has one (TLS-resolved: per-group or composite stream), which also covers a caller that passes nullptr
  // or an unrelated stream while a capture runs elsewhere. Then on the caller's own stream. nullptr and
  // cudaStreamLegacy are queried like any handle: DebugHelper::queryStreamCapture reports capturing when a
  // blocking stream is capturing in global mode (cudaErrorStreamCaptureImplicit, consumed there), which is
  // exactly "the cudaStreamWaitEvent(cudaStreamLegacy) below would invalidate that capture". A region that
  // is not capturing (live gap, pre-begin) drains normally.
  cudaStream_t recording = sd::DebugHelper::currentCaptureStream();
  if (recording != nullptr && sd::DebugHelper::streamIsBeingCaptured(&recording)) return true;
  return sd::DebugHelper::streamIsBeingCaptured(&stream);
}

void retireEvent(cudaEvent_t event, int device) {
  if (event == nullptr) return;
  RetiredThreadCudaHandle handle;
  handle.event = event;
  handle.device = device;
  push(std::move(handle));
}

void retireStream(cudaStream_t stream, int device) {
  if (stream == nullptr) return;
  RetiredThreadCudaHandle handle;
  handle.stream = stream;
  handle.device = device;
  push(std::move(handle));
}

void retirePinnedHostPointer(void* pointer, int device, cudaEvent_t waitOnEvent) {
  if (pointer == nullptr) return;
  RetiredThreadCudaHandle handle;
  handle.pinnedHostPointer = pointer;
  handle.waitOnEvent = waitOnEvent;
  handle.device = device;
  push(std::move(handle));
}

void retireDevicePoolPointer(void* pointer, int device, cudaStream_t releaseStream) {
  if (pointer == nullptr) return;
  RetiredThreadCudaHandle handle;
  handle.devicePoolPointer = pointer;
  handle.releaseStream = releaseStream;
  handle.device = device;
  push(std::move(handle));
}

void retireRawPinnedHostPointer(void* pointer, int device) {
  if (pointer == nullptr) return;
  RetiredThreadCudaHandle handle;
  handle.rawPinnedHostPointer = pointer;
  handle.device = device;
  push(std::move(handle));
}

void drainRetiredThreadCudaHandles(cudaStream_t callerStream, size_t maxPerCall) {
  // Fast path: no mutex at all when nothing is retired (the common case on every hot call site).
  if (g_retiredThreadCudaHandlesPending.load(std::memory_order_relaxed) == 0) return;

  // Capture safety: cudaSetDevice/cudaEventDestroy/cudaStreamDestroy/pool frees are all illegal
  // while the calling thread's stream is being captured into a CUDA graph. Leave every handle
  // retired — a later non-capturing call drains them.
  if (callerStreamCaptures(callerStream)) return;

  // Re-entrancy guard: the pinned-pointer branch below calls back into
  // CudaMemoryPool::getInstance().free(). If that pointer is not tracked, free() can, in
  // principle, walk a path that reaches another drain call site on the same thread before this
  // call returns. Treat that as a no-op rather than corrupt g_retiredThreadCudaHandles or
  // deadlock on a mutex this same thread already holds further up the stack.
  DrainGuard guard;
  if (!guard.acquired()) return;

  for (size_t i = 0; i < maxPerCall; i++) {
    RetiredThreadCudaHandle handle;
    {
      std::lock_guard<std::mutex> lock(g_retiredThreadCudaHandlesMutex);
      if (g_retiredThreadCudaHandles.empty()) return;
      handle = g_retiredThreadCudaHandles.back();
      g_retiredThreadCudaHandles.pop_back();
      g_retiredThreadCudaHandlesPending.fetch_sub(1, std::memory_order_relaxed);
    }

    int currentDevice = -1;
    const bool restore = cudaGetDevice(&currentDevice) == cudaSuccess;
    cudaError_t err = cudaSuccess;
    const bool switched = handle.device >= 0 && (err = cudaSetDevice(handle.device)) == cudaSuccess;
    if (handle.device >= 0 && !switched) {
      clearStickyError(err);
      DSP_DIAG(MEMORY, "RETIRED_HANDLE_DRAIN_FAILED kind=setDevice device=%d err=%d", handle.device,
               static_cast<int>(err));
    }
    if (switched || handle.device < 0) {
      if (handle.event != nullptr) {
        err = cudaEventDestroy(handle.event);
        if (err != cudaSuccess) {
          clearStickyError(err);
          DSP_DIAG(MEMORY, "RETIRED_HANDLE_DRAIN_FAILED kind=eventDestroy device=%d err=%d",
                   handle.device, static_cast<int>(err));
        }
      }
      if (handle.stream != nullptr) {
        err = cudaStreamDestroy(handle.stream);
        if (err != cudaSuccess) {
          clearStickyError(err);
          DSP_DIAG(MEMORY, "RETIRED_HANDLE_DRAIN_FAILED kind=streamDestroy device=%d err=%d",
                   handle.device, static_cast<int>(err));
        }
      }
      if (handle.pinnedHostPointer != nullptr) {
        if (handle.waitOnEvent != nullptr) {
          err = cudaStreamWaitEvent(cudaStreamLegacy, handle.waitOnEvent, 0);
          if (err != cudaSuccess) {
            clearStickyError(err);
            DSP_DIAG(MEMORY, "RETIRED_HANDLE_DRAIN_FAILED kind=streamWaitEvent device=%d err=%d",
                     handle.device, static_cast<int>(err));
          }
        }
        // device=-1: pinned host memory is not device-specific in the pool's free bookkeeping,
        // matching the original PinnedUploadRing/MigrateStageScratch call sites.
        CudaMemoryPool::getInstance().free(handle.pinnedHostPointer, -1, cudaStreamLegacy);
        if (handle.waitOnEvent != nullptr) {
          err = cudaEventDestroy(handle.waitOnEvent);
          if (err != cudaSuccess) {
            clearStickyError(err);
            DSP_DIAG(MEMORY, "RETIRED_HANDLE_DRAIN_FAILED kind=waitEventDestroy device=%d err=%d",
                     handle.device, static_cast<int>(err));
          }
        }
      }
      if (handle.devicePoolPointer != nullptr) {
        // Exactly the call the original synchronous call site made directly (e.g.
        // ContextBuffers::release()'s _allocationPointer/_reductionPointer frees), just
        // performed here, later, by a thread guaranteed not to be mid-exit.
        CudaMemoryPool::getInstance().free(handle.devicePoolPointer, handle.device, handle.releaseStream);
      }
      if (handle.rawPinnedHostPointer != nullptr) {
        err = cudaFreeHost(handle.rawPinnedHostPointer);
        if (err != cudaSuccess) {
          clearStickyError(err);
          DSP_DIAG(MEMORY, "RETIRED_HANDLE_DRAIN_FAILED kind=rawFreeHost device=%d err=%d",
                   handle.device, static_cast<int>(err));
        }
      }
    } else {
      // Device switch failed (e.g. torn-down context): still drop the handle rather than retry
      // forever, matching the best-effort, never-throw contract every one of these destructors
      // already had. The sticky error was already cleared and reported above.
    }
    if (restore) {
      cudaError_t restoreErr = cudaSetDevice(currentDevice);
      if (restoreErr != cudaSuccess) {
        clearStickyError(restoreErr);
        DSP_DIAG(MEMORY, "RETIRED_HANDLE_DRAIN_FAILED kind=restoreDevice device=%d err=%d",
                 currentDevice, static_cast<int>(restoreErr));
      }
    }
  }
}

}  // namespace memory
}  // namespace sd
