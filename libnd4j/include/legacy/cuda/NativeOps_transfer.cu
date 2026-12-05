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
 * CUDA primitives behind the DataTransferManager test hooks (legacy/NativeOpsTransferHooks.h): raw
 * cudaMemcpyAsync and cudaMalloc, stream capture on cudaStreamPerThread, and the CUDA runtime's error, pointer
 * and device queries.
 */

#include <cuda_runtime.h>
#include <execution/LaunchContext.h>
#include <graph/CaptureStateGuard.h>
#include <helpers/DebugHelper.h>
#include <legacy/NativeOpsTransferHooks.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <system/common.h>

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <string>

namespace {

void throwIfFailed(const char* hook, const std::string& step, cudaError_t error) {
  if (error == cudaSuccess) return;
  sd::DebugHelper::clearExpectedCudaError(error, (std::string(hook) + ": " + step).c_str());
  const std::string message = std::string(hook) + ": " + step + " failed: " + cudaGetErrorString(error);
  THROW_EXCEPTION(message.c_str());
}

// Runs `call` with `device` current (the current device when negative), then restores the previous device.
cudaError_t onDevice(int device, const std::function<cudaError_t()>& call) {
  int previous = 0;
  cudaError_t error = cudaGetDevice(&previous);
  if (error != cudaSuccess) return error;
  const bool switchDevice = device >= 0 && device != previous;
  if (switchDevice) {
    error = cudaSetDevice(device);
    if (error != cudaSuccess) return error;
  }
  error = call();
  if (switchDevice) {
    const cudaError_t restored = cudaSetDevice(previous);
    if (error == cudaSuccess) error = restored;
  }
  return error;
}

// ---- INC-d7726c13d4fd test hook (dtmControl operation 23) ----

// One open hold per calling thread: a stream that carries a pool free issued BEFORE a ThreadLocal capture of it is
// opened and left open until the same thread ends it. `shared` holds borrow the stream another thread published
// (that thread owns it); every hold's begin goes through CaptureStateGuard::beginStreamCapture (ruling F(b): the guard's one
// begin claims the stream in the pool first), so `claimed` records the claim that begin took and the end must release.
struct PoolCaptureHold {
  bool open = false;
  bool shared = false;
  bool claimed = false;
  int device = -1;
  cudaStream_t stream = nullptr;
  void* scratch = nullptr;  // cudaMalloc'd target of the captured memset, outside the pool
  size_t baselineUsed = 0;
};
thread_local PoolCaptureHold tl_poolCaptureHold;

// The stream a FREE_SHARED call published for other threads to capture.
struct PoolSharedStream {
  std::mutex mutex;
  bool published = false;
  int device = -1;
  cudaStream_t stream = nullptr;
  void* scratch = nullptr;
};
PoolSharedStream g_poolShared;

// Holds a stream at a host function until released, so a pool host sync of it stays in flight. No deadline: the Java
// test releases it in every exit path.
struct PoolStreamGate {
  std::mutex mutex;
  std::condition_variable changed;
  bool open = true;
  bool blocking = false;  // the host function is inside its wait right now

  static void CUDART_CB hold(void* data) {
    auto* gate = static_cast<PoolStreamGate*>(data);
    std::unique_lock<std::mutex> lock(gate->mutex);
    gate->blocking = true;
    gate->changed.wait(lock, [gate]() { return gate->open; });
    gate->blocking = false;
  }
  void arm() {
    std::lock_guard<std::mutex> lock(mutex);
    open = false;
  }
  void release() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      open = true;
    }
    changed.notify_all();
  }
  bool isBlocking() {
    std::lock_guard<std::mutex> lock(mutex);
    return blocking;
  }
};
PoolStreamGate g_poolGate;

// Holds a thread's launch stream (actions 9-11): work queued on it after the gate cannot run until the gate opens, so
// a call that returns while the gate still blocks provably did not host-wait for that work. The Java test opens it in
// every exit path.
PoolStreamGate g_launchGate;

}  // namespace

namespace sd {
namespace transferhooks {

// A copy on a new non-blocking stream, so it is ordered after nothing the manager issued.
// The hook contract is a COMPLETED copy (the caller inspects/uses dst on return) and the private
// stream is destroyed here, so the wait is scoped to that private stream only — never the device
// or the manager's streams. Deliberately raw (not CudaMemoryPool): the hook simulates an
// out-of-band writer the DataTransferManager knows nothing about.
void rawCopy(int device, void* dst, const void* src, size_t bytes) {
  const cudaError_t error = onDevice(device, [&]() {
    cudaStream_t stream = nullptr;
    cudaError_t status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) status = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream);
    if (status == cudaSuccess) status = cudaStreamSynchronize(stream);
    if (stream != nullptr) {
      const cudaError_t destroyed = cudaStreamDestroy(stream);
      if (status == cudaSuccess) status = destroyed;
    }
    return status;
  });
  throwIfFailed("dtmTransfer",
                "the raw copy of " + std::to_string(bytes) + " bytes on device " + std::to_string(device), error);
}

void runInStreamCapture(const char* hook, const std::function<void()>& body) {
  // cudaStreamPerThread is per-thread, so this claim can never block another thread's pool reclaim.
  const int captureDevice = currentRuntimeDevice();
  throwIfFailed(hook, "cudaStreamBeginCapture",
                sd::graph::CaptureStateGuard::beginStreamCapture(captureDevice, cudaStreamPerThread,
                                                                 cudaStreamCaptureModeThreadLocal));
  std::exception_ptr bodyFailure;
  std::string bodyMessage;
  try {
    body();
  } catch (const std::exception& e) {
    bodyFailure = std::current_exception();
    bodyMessage = e.what();
  } catch (...) {
    bodyFailure = std::current_exception();
    bodyMessage = "an exception that is not a std::exception";
  }
  cudaGraph_t graph = nullptr;
  const cudaError_t ended = cudaStreamEndCapture(cudaStreamPerThread, &graph);
  sd::graph::CaptureStateGuard::releaseStreamCapture(captureDevice, cudaStreamPerThread);
  if (graph != nullptr) cudaGraphDestroy(graph);
  if (ended != cudaSuccess) {
    sd::DebugHelper::clearExpectedCudaError(ended, (std::string(hook) + ": cudaStreamEndCapture").c_str());
    std::string message = std::string(hook) + ": cudaStreamEndCapture failed: " + cudaGetErrorString(ended);
    if (bodyFailure) message += "; the hook body threw: " + bodyMessage;
    THROW_EXCEPTION(message.c_str());
  }
  if (bodyFailure) std::rethrow_exception(bodyFailure);
}

int takeRuntimeError() { return static_cast<int>(cudaGetLastError()); }

void pointerAttributes(const void* pointer, int* type, int* device) {
  cudaPointerAttributes attributes{};
  throwIfFailed("dtmControl", "cudaPointerGetAttributes", cudaPointerGetAttributes(&attributes, pointer));
  *type = static_cast<int>(attributes.type);
  *device = attributes.device;
}

// Explicit whole-device barrier requested BY NAME by the dtmControl caller (header contract:
// "waits for all work queued on `device`"); the only device-wide sync kept in legacy/cuda.
void synchronizeDevice(int device) {
  throwIfFailed("dtmControl", "cudaDeviceSynchronize on device " + std::to_string(device),
                onDevice(device, []() { return cudaDeviceSynchronize(); }));
}

int currentRuntimeDevice() {
  int current = -1;
  throwIfFailed("dtmControl", "cudaGetDevice", cudaGetDevice(&current));
  return current;
}

// Deliberately runtime-direct (header contract): these hooks hand tests memory the pool does not
// own, to exercise the transfer manager on foreign allocations.
void* rawAllocate(int device, size_t bytes) {
  void* pointer = nullptr;
  throwIfFailed("dtmAllocate", "cudaMalloc of " + std::to_string(bytes) + " bytes on device " + std::to_string(device),
                onDevice(device, [&]() { return cudaMalloc(&pointer, bytes); }));
  return pointer;
}

void rawRelease(int device, void* pointer) {
  throwIfFailed("dtmRelease", "cudaFree on device " + std::to_string(device),
                onDevice(device, [&]() { return cudaFree(pointer); }));
}

// Test hook behind dtmControl 23 (INC-d7726c13d4fd); the actions are documented at the declaration in
// legacy/NativeOpsTransferHooks.h. Every hold begins through CaptureStateGuard::beginStreamCapture (ruling F(b)), which
// claims the stream in the pool before the real begin; owned holds (0) and guarded holds (4) differ only in which
// stream they capture (a private one the hook created vs. the one another thread published).
void poolCaptureHold(int device, int action, double* result) {
  auto& hold = tl_poolCaptureHold;
  auto& pool = sd::memory::CudaMemoryPool::getInstance();
  int target = device;
  if (target < 0) throwIfFailed("dtmControl", "cudaGetDevice", cudaGetDevice(&target));
  auto endCapture = [&]() -> cudaError_t {
    cudaGraph_t graph = nullptr;
    const cudaError_t ended = cudaStreamEndCapture(hold.stream, &graph);
    if (graph != nullptr) cudaGraphDestroy(graph);
    hold.open = false;
    return ended;
  };
  // Opens the ThreadLocal capture of hold.stream with one recorded memset and leaves it open.
  auto beginCapture = [&]() -> cudaError_t {
    // The guard's one begin: claim FIRST (waits for pool syncs already in flight on the stream), THEN the real begin. A failed
    // begin unwinds its own claim, so `claimed` is set only for a begin that succeeded.
    cudaError_t status = sd::graph::CaptureStateGuard::beginStreamCapture(hold.device, hold.stream,
                                                                          cudaStreamCaptureModeThreadLocal);
    if (status == cudaSuccess) {
      hold.claimed = true;
      hold.open = true;
      status = cudaMemsetAsync(hold.scratch, 0, 256, hold.stream);
    }
    return status;
  };
  // Releases the claim (the capture has ended), then the stream and scratch the hold owns.
  auto release = [&]() {
    if (hold.claimed) pool.releaseCaptureStream(hold.device, hold.stream);
    if (!hold.shared) {
      onDevice(hold.device, [&]() {
        if (hold.stream != nullptr) {
          pool.removeDirtyStream(hold.device, hold.stream);
          cudaStreamDestroy(hold.stream);
        }
        if (hold.scratch != nullptr) cudaFree(hold.scratch);
        return cudaSuccess;
      });
    }
    hold = PoolCaptureHold();
    sd::DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "poolCaptureHold: release");
  };
  // A private stream carrying one 1 MiB pool free, tracked by the pool as a dirty free stream of THIS thread.
  auto freeOnPrivateStream = [&](cudaStream_t* stream, void** scratch) -> cudaError_t {
    cudaError_t status = cudaStreamCreateWithFlags(stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) status = cudaMalloc(scratch, 256);
    void* freed = nullptr;
    if (status == cudaSuccess) {
      freed = pool.allocate(1 << 20, target, *stream);
      if (freed == nullptr) status = cudaErrorMemoryAllocation;
    }
    if (status == cudaSuccess) pool.free(freed, target, *stream);
    return status;
  };

  if (action == 0) {
    if (hold.open) THROW_EXCEPTION("dtmControl: a pool capture hold is already open on this thread");
    hold.device = target;
    const cudaError_t began = onDevice(target, [&]() {
      size_t reserved = 0;
      pool.getStats(target, hold.baselineUsed, reserved);
      cudaError_t status = freeOnPrivateStream(&hold.stream, &hold.scratch);
      if (status == cudaSuccess) status = beginCapture();
      return status;
    });
    if (began != cudaSuccess) {
      if (hold.open) onDevice(target, endCapture);
      release();
      throwIfFailed("dtmControl", "poolCaptureHold begin", began);
    }
    return;
  }
  if (action == 1 || action == 2) {
    if (action == 1 && !hold.open) THROW_EXCEPTION("dtmControl: no pool capture hold is open on this thread");
    cudaError_t ended = cudaSuccess;
    if (hold.open) ended = onDevice(hold.device, endCapture);
    int claimDepthLeft = -1;
    if (hold.claimed) {  // the claim is released right after EndCapture returned, before anything reclaims
      claimDepthLeft = pool.releaseCaptureStream(hold.device, hold.stream);
      hold.claimed = false;
    }
    if (action == 1 && result != nullptr) {
      result[0] = ended == cudaSuccess ? 1.0 : 0.0;
      result[1] = static_cast<double>(ended);
      result[5] = static_cast<double>(claimDepthLeft);
    }
    sd::DebugHelper::clearExpectedCudaErrorNoexcept(ended, "poolCaptureHold: cudaStreamEndCapture");
    if (action == 1 && !hold.shared) {
      pool.trimPool(hold.device);  // the owner reclaims its own frees now that nothing captures
      size_t used = 0, reserved = 0;
      pool.getStats(hold.device, used, reserved);
      if (result != nullptr) {
        result[2] = static_cast<double>(hold.baselineUsed);
        result[3] = static_cast<double>(used);
      }
    }
    release();
    return;
  }
  if (action == 3) {
    std::lock_guard<std::mutex> lock(g_poolShared.mutex);
    if (g_poolShared.published) THROW_EXCEPTION("dtmControl: a shared pool stream is already published");
    cudaStream_t stream = nullptr;
    void* scratch = nullptr;
    const cudaError_t made = onDevice(target, [&]() { return freeOnPrivateStream(&stream, &scratch); });
    if (made != cudaSuccess) {
      onDevice(target, [&]() {
        if (stream != nullptr) {
          pool.removeDirtyStream(target, stream);
          cudaStreamDestroy(stream);
        }
        if (scratch != nullptr) cudaFree(scratch);
        return cudaSuccess;
      });
      sd::DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "poolCaptureHold: freeShared cleanup");
      throwIfFailed("dtmControl", "poolCaptureHold freeShared", made);
    }
    g_poolShared.published = true;
    g_poolShared.device = target;
    g_poolShared.stream = stream;
    g_poolShared.scratch = scratch;
    return;
  }
  if (action == 4) {
    if (hold.open) THROW_EXCEPTION("dtmControl: a pool capture hold is already open on this thread");
    {
      std::lock_guard<std::mutex> lock(g_poolShared.mutex);
      if (!g_poolShared.published) THROW_EXCEPTION("dtmControl: no shared pool stream is published");
      hold.device = g_poolShared.device;
      hold.stream = g_poolShared.stream;
      hold.scratch = g_poolShared.scratch;
      hold.shared = true;
    }
    size_t reserved = 0;
    pool.getStats(hold.device, hold.baselineUsed, reserved);
    // The guard's begin (beginCapture above) claims FIRST (it waits for pool syncs already in flight on the stream), THEN begins.
    // The shared mutex is not held here: the claim may block until a pool sync of the stream returns.
    const cudaError_t began = onDevice(hold.device, beginCapture);
    if (began != cudaSuccess) {
      if (hold.open) onDevice(hold.device, endCapture);
      release();
      throwIfFailed("dtmControl", "poolCaptureHold guarded begin", began);
    }
    if (result != nullptr) result[1] = g_poolGate.isBlocking() ? 1.0 : 0.0;
    return;
  }
  if (action == 5) {
    std::lock_guard<std::mutex> lock(g_poolShared.mutex);
    if (result != nullptr) {
      const auto stats = pool.getDirtyStreamStats(target);
      result[1] = g_poolShared.published && pool.isDirtyStreamTracked(target, g_poolShared.stream) ? 1.0 : 0.0;
      result[2] = static_cast<double>(stats.claimed);
      result[3] = static_cast<double>(stats.inFlight);
      result[4] = static_cast<double>(stats.skippedClaimed);
      result[5] = static_cast<double>(stats.skippedCapturing);
      result[6] = g_poolGate.isBlocking() ? 1.0 : 0.0;
      size_t used = 0, reserved = 0;
      pool.getStats(target, used, reserved);
      result[7] = static_cast<double>(used);
      result[8] = static_cast<double>(stats.claimFaults);
    }
    return;
  }
  if (action == 6) {
    g_poolGate.release();
    std::lock_guard<std::mutex> lock(g_poolShared.mutex);
    if (!g_poolShared.published) return;
    pool.removeDirtyStream(g_poolShared.device, g_poolShared.stream);
    onDevice(g_poolShared.device, [&]() {
      cudaStreamDestroy(g_poolShared.stream);  // async destroy: pending work still completes
      if (g_poolShared.scratch != nullptr) cudaFree(g_poolShared.scratch);
      return cudaSuccess;
    });
    g_poolShared.published = false;
    g_poolShared.stream = nullptr;
    g_poolShared.scratch = nullptr;
    sd::DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "poolCaptureHold: destroyShared");
    return;
  }
  if (action == 7) {
    std::lock_guard<std::mutex> lock(g_poolShared.mutex);
    if (!g_poolShared.published) THROW_EXCEPTION("dtmControl: no shared pool stream is published");
    g_poolGate.arm();
    const cudaError_t launched = cudaLaunchHostFunc(g_poolShared.stream, &PoolStreamGate::hold, &g_poolGate);
    if (launched != cudaSuccess) g_poolGate.release();
    throwIfFailed("dtmControl", "cudaLaunchHostFunc", launched);
    return;
  }
  if (action == 8) {
    g_poolGate.release();
    return;
  }
  if (action == 9) {
    // The calling thread's launch stream on `target`: every op, copy and DataBuffer use this thread issues there.
    const cudaError_t launched = onDevice(target, [&]() {
      auto* streamPtr = sd::LaunchContext::defaultContext()->getCudaStream();
      if (streamPtr == nullptr || *streamPtr == nullptr) return cudaErrorInvalidResourceHandle;
      g_launchGate.arm();
      const cudaError_t held = cudaLaunchHostFunc(*streamPtr, &PoolStreamGate::hold, &g_launchGate);
      if (held != cudaSuccess) g_launchGate.release();
      return held;
    });
    throwIfFailed("dtmControl", "launch-stream gate", launched);
    return;
  }
  if (action == 10) {
    g_launchGate.release();
    return;
  }
  if (action == 11) {
    if (result != nullptr) result[0] = g_launchGate.isBlocking() ? 1.0 : 0.0;
    return;
  }
  THROW_EXCEPTION("dtmControl: operation 23 action must be 0 to 11");
}

}  // namespace transferhooks
}  // namespace sd
