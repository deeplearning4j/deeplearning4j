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

#ifndef LIBND4J_CAPTURE_STATE_GUARD_H
#define LIBND4J_CAPTURE_STATE_GUARD_H

#include <system/common.h>

#ifdef SD_CUDA
#include <cuda.h>
#include <cuda_runtime.h>
#include <array/DataBuffer.h>
#include <graph/gpu/CapturedModuleRegistry.h>
#include <graph/gpu/GpuKernelLauncher.h>
#include <graph/DspDiagnostics.h>
#include <helpers/DebugHelper.h>
#include <memory/cuda/CudaMemoryPool.h>

namespace sd {
namespace graph {

/**
 * RAII guard for the thread-local CUDA graph capture state.
 *
 * On construction, saves all capture-related TLS variables and installs
 * the new capture state. On destruction, restores the previous state.
 * If commit() was NOT called, captured host pointers are freed and captured
 * module retains are released (capture failed). If commit() WAS called, host
 * pointer and module ownership has been transferred to the replay handle by
 * the caller.
 *
 * This eliminates the 6+ duplicated cleanup code blocks across
 * _cudagraph.cu and _gpubackend.cpp. Exception-safe: if any code
 * between construction and destruction throws, TLS is always restored.
 *
 * Usage:
 *   {
 *     CaptureStateGuard guard(captureStream, wsPtr, wsSize, hostWs, hostWsSize);
 *     // ... capture ops ...
 *     guard.commit();  // on success: host ptrs NOT freed in destructor
 *   } // TLS restored automatically; host ptrs freed if !committed
 */
class CaptureStateGuard {
 public:
  /**
   * The plan that owns the live capture scope on THIS thread, or nullptr when no owner-tagged scope is live. Compared, never
   * dereferenced. It is NOT a capture predicate (use the stream/region predicates for that): its only reader is the plan
   * teardown check, which records a fault when a plan is destroyed while ANOTHER plan owns the live capture scope.
   * A function-local thread_local keeps one instance per thread across every translation unit without an extern definition.
   */
  static const void* liveOwner() noexcept { return ownerSlot(); }

  /**
   * Installs `owner` as the live capture owner for the lifetime of the object and restores the previous owner on destruction
   * (nesting-safe, exception-safe). For capture scopes that own the capture TLS without being a CaptureStateGuard (the
   * composite/monolithic CaptureTeardownScope of NativeDynamicShapePlan_gpubackend.cu).
   */
  class OwnerScope {
   public:
    explicit OwnerScope(const void* owner) noexcept : previous_(ownerSlot()) { ownerSlot() = owner; }
    ~OwnerScope() { ownerSlot() = previous_; }
    OwnerScope(const OwnerScope&) = delete;
    OwnerScope& operator=(const OwnerScope&) = delete;
    OwnerScope(OwnerScope&&) = delete;
    OwnerScope& operator=(OwnerScope&&) = delete;

   private:
    const void* previous_;
  };

  /**
   * THE capture begin. Every CUDA stream-capture begin in libnd4j goes through this one function (source pin
   * CaptureBeginRoutingSourcePinTest): it claims `stream` in the memory pool BEFORE the one real cudaStreamBeginCapture, so no pool
   * reclaim host-synchronizes or queries a stream that is (about to be) capturing. claimCaptureStream issues no CUDA call; it THROWS
   * (nothing claimed, nothing begun) on a device index outside the pool and when the calling thread is inside a pool host sync, so
   * the throw becomes cudaErrorStreamCaptureUnsupported here and the begin does not happen. A failed real begin unwinds its own claim.
   * The claimer releases after the capture ended: releaseStreamCapture / releaseStreamCaptureIfEnded.
   */
  static cudaError_t beginStreamCapture(int device, cudaStream_t stream, cudaStreamCaptureMode mode) noexcept {
    try {
      sd::memory::CudaMemoryPool::getInstance().claimCaptureStream(device, stream);
    } catch (...) {
      return cudaErrorStreamCaptureUnsupported;  // the claim already recorded its fault; the begin must not happen
    }
    const cudaError_t began = cudaStreamBeginCapture(stream, mode);
    if (began != cudaSuccess) sd::memory::CudaMemoryPool::getInstance().releaseCaptureStream(device, stream);
    return began;
  }

  /** Releases the claim taken by beginStreamCapture. Call only after cudaStreamEndCapture returned. Never throws. */
  static void releaseStreamCapture(int device, cudaStream_t stream) noexcept {
    sd::memory::CudaMemoryPool::getInstance().releaseCaptureStream(device, stream);  // reports its own faults
  }

  /**
   * Abort/cleanup variant: releases only when the stream is provably not capturing (the permitted capture query on the capturing
   * thread's own stream; unknown counts as capturing). Returns true when the claim was released. A claim kept because the stream is
   * still capturing stays a REPORTED fault (error context + DSP_DIAG), never a silent drop.
   */
  static bool releaseStreamCaptureIfEnded(int device, cudaStream_t stream) noexcept {
    bool capturing = false;
    const cudaError_t queried = sd::DebugHelper::queryStreamCapture(stream, &capturing);
    if (queried != cudaSuccess || capturing) {
      try {
        DSP_DIAG(MEMORY, "capture claim kept: dev=%d stream=%p still capturing/unknown", device, static_cast<void*>(stream));
      } catch (...) {
      }
      return false;
    }
    releaseStreamCapture(device, stream);
    return true;
  }

  /** `owner` (optional) is the plan whose capture this guard scopes; nullptr leaves the live owner untouched. */
  CaptureStateGuard(cudaStream_t captureStream,
                    void* captureWs, size_t captureWsSize,
                    void* hostWs, size_t hostWsSize,
                    const void* owner = nullptr)
      : prevCaptureStream_(reinterpret_cast<cudaStream_t>(tl_graphCaptureStream)),
        prevGraphActive_(tl_graphExecutionActive),
        prevOwner_(ownerSlot()),
        committed_(false) {
    if (owner != nullptr) ownerSlot() = owner;
    tl_graphExecutionActive = true;
    tl_graphCaptureStream = captureStream;
    tl_captureWorkspace = captureWs;
    tl_captureWorkspaceSize = captureWsSize;
    tl_captureWorkspaceOffset = 0;
    tl_captureWorkspaceDataBufferBytes = 0;
    tl_captureWorkspacePointerBytes = 0;
    tl_captureWorkspacePoolBytes = 0;
    tl_captureWorkspaceExtraArgsBytes = 0;
    tl_captureHostWorkspace = hostWs;
    tl_captureHostWorkspaceSize = hostWsSize;
    tl_captureHostWorkspaceOffset = 0;
    tl_capturedHostPtrs.clear();
    tl_captureReplicateCache.clear();
  }

  ~CaptureStateGuard() {
    ownerSlot() = prevOwner_;
    tl_graphExecutionActive = prevGraphActive_;
    tl_graphCaptureStream = prevCaptureStream_;
    tl_captureWorkspace = nullptr;
    tl_captureWorkspaceSize = 0;
    tl_captureWorkspaceOffset = 0;
    tl_captureWorkspaceDataBufferBytes = 0;
    tl_captureWorkspacePointerBytes = 0;
    tl_captureWorkspacePoolBytes = 0;
    tl_captureWorkspaceExtraArgsBytes = 0;
    tl_captureHostWorkspace = nullptr;
    tl_captureHostWorkspaceSize = 0;
    tl_captureHostWorkspaceOffset = 0;
    if (!committed_) {
      for (auto* ptr : tl_capturedHostPtrs) {
        if (ptr != nullptr) cudaFreeHost(ptr);
      }
      // Discarded capture: no graph bakes these modules any more, so drop the
      // retain each Triton launch took under this capture. Unload only when
      // this was the last holder and the compile cache already released it.
      // On commit the caller moved them to the replay handle (and cleared
      // the list); that handle releases them when its graph dies.
      for (auto* mod : tl_capturedModules) {
        sd::graph::GpuKernelLauncher::releaseCapturedModule(mod);
      }
    }
    tl_capturedModules.clear();
    tl_capturedHostPtrs.clear();
    tl_captureReplicateCache.clear();
  }

  /**
   * Mark capture as successful. Caller has transferred host pointer
   * ownership to the replay handle — destructor will NOT free them.
   */
  void commit() { committed_ = true; }

  /**
   * Track a host pointer for lifetime management. If capture fails
   * (no commit()), this pointer will be freed in the destructor.
   */
  void trackHostPtr(void* ptr) {
    if (ptr != nullptr) tl_capturedHostPtrs.push_back(ptr);
  }

  /** Get workspace bytes consumed so far (for diagnostics). */
  size_t workspaceUsed() const { return tl_captureWorkspaceOffset; }

  /** Get the capture stream that was saved. */
  cudaStream_t previousCaptureStream() const { return prevCaptureStream_; }

  // Non-copyable, non-movable
  CaptureStateGuard(const CaptureStateGuard&) = delete;
  CaptureStateGuard& operator=(const CaptureStateGuard&) = delete;
  CaptureStateGuard(CaptureStateGuard&&) = delete;
  CaptureStateGuard& operator=(CaptureStateGuard&&) = delete;

 private:
  static const void*& ownerSlot() noexcept {
    static thread_local const void* owner = nullptr;
    return owner;
  }

  cudaStream_t prevCaptureStream_;
  bool prevGraphActive_;
  const void* prevOwner_;
  bool committed_;
};

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA
#endif  // LIBND4J_CAPTURE_STATE_GUARD_H
