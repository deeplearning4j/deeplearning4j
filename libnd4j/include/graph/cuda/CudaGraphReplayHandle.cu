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

#ifdef SD_CUDA

#include <graph/cuda/CudaGraphReplayHandle.h>
#include <graph/gpu/CaptureBufferRegistry.h>
#include <graph/DspDiagnostics.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <helpers/DebugHelper.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <graph/gpu/CapturedModuleRegistry.h>
#include <graph/gpu/GpuKernelLauncher.h>
#include <execution/LaunchContext.h>
#include <execution/cuda/CudaMemoryReceipts.h>

#include <exception>

namespace sd {
namespace graph {

CudaGraphReplayHandle::CudaGraphReplayHandle(int deviceId)
    : deviceId_(deviceId),
      handle_(std::make_shared<sd::cuda::CudaGraphHandle>(deviceId)) {
}

CudaGraphReplayHandle::~CudaGraphReplayHandle() {
  destroyGraphBeforeCapturedResources();
  // Release workspace via pool.free — no registry available at destruction time.
  // Pool-aware callers should call releaseWorkspace(registry, segIdx) explicitly
  // before destroying the handle. This is the safety net for direct allocations.
  if (captureWorkspacePtr_ != nullptr && !workspaceIsExternal_) {
    // Unregister from CudaMemoryPool so free() no longer skips interior pointers
    memory::CudaMemoryPool::getInstance().unregisterCaptureWorkspace(captureWorkspacePtr_);
    memory::CudaMemoryPool::getInstance().free(captureWorkspacePtr_, deviceId_);
    sd::cuda::CudaMemoryReceipts::instance().recordDeviceFree(captureWorkspaceBytes_);
    captureWorkspacePtr_ = nullptr;
    captureWorkspaceBytes_ = 0;
  } else if (workspaceIsExternal_) {
    // External workspace — just clear our reference, owner frees it
    captureWorkspacePtr_ = nullptr;
    captureWorkspaceBytes_ = 0;
  }
  // The graph is gone, so its pinned H2D sources and modules can now be released.
  freeHostPointers();
  // Capture buffers and external addresses cleaned by base class destructor.
}

void CudaGraphReplayHandle::destroyGraphBeforeCapturedResources() {
  if (handle_ != nullptr) {
    DSP_DIAG_DEV(EXECUTE, deviceId_,
                 "CudaGraphReplayHandle: destroying graph before captured resources handle=%p",
                 static_cast<void*>(handle_.get()));
    // reset() alone is not retirement when another shared owner remains.
    // Drain actual launches and invalidate the executable before our external
    // workspace, pinned sources, or module/scratch retains can be released.
    handle_->retire();
    handle_.reset();
  }
}

bool CudaGraphReplayHandle::beginCapture(void* stream) {
  if (!handle_) return false;
  cudaStream_t cudaStr = (stream != nullptr) ? *static_cast<cudaStream_t*>(stream) : nullptr;
  DSP_DIAG_DEV(EXECUTE, deviceId_,
               "CudaGraphReplayHandle::beginCapture stream=%p device=%d hostPtrs=%d",
               (void*)cudaStr, deviceId_, (int)capturedHostPtrs_.size());
  bool ok = handle_->beginCapture(cudaStr, cudaStreamCaptureModeThreadLocal);
  if (!ok) {
    DSP_DIAG_DEV(FALLBACK, deviceId_, "CudaGraphReplayHandle::beginCapture FAILED device=%d", deviceId_);
  }
  return ok;
}

bool CudaGraphReplayHandle::endCapture(void* stream) {
  if (!handle_) return false;
  cudaStream_t cudaStr = (stream != nullptr) ? *static_cast<cudaStream_t*>(stream) : nullptr;
  bool ok = handle_->endCapture(cudaStr);
  DSP_DIAG_DEV(EXECUTE, deviceId_,
               "CudaGraphReplayHandle::endCapture %s device=%d nodes=%zu",
               ok ? "OK" : "FAILED", deviceId_, ok ? handle_->getNumNodes() : 0);
  return ok;
}

bool CudaGraphReplayHandle::finalize() {
  if (!handle_) return false;
  bool ok = handle_->instantiate();
  DSP_DIAG_DEV(COMPILE, deviceId_,
               "CudaGraphReplayHandle::finalize (instantiate) %s device=%d",
               ok ? "OK" : "FAILED", deviceId_);
  return ok;
}

bool CudaGraphReplayHandle::replay(void* stream) {
  if (!handle_) {
    DSP_DIAG_DEV(FALLBACK, deviceId_,
                 "CudaGraphReplayHandle::replay: handle_ is NULL device=%d", deviceId_);
    auto* errorRef = LaunchContext::defaultContext()->errorReference();
    errorRef->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
    errorRef->setErrorMessage("CUDA graph replay handle is null");
    return false;
  }
  cudaStream_t cudaStr = (stream != nullptr) ? *static_cast<cudaStream_t*>(stream) : nullptr;
  cudaError_t fastLaunchError = cudaSuccess;

  // Keep the minimal submission path (no device query/timeline), but publish
  // completion under the native handle's retirement mutex. Launching a raw
  // graphExec here used to bypass external scratch/pinned-source lifetime.
  cudaGraphExec_t exec = handle_->getGraphExec();
  if (exec != nullptr) {
    DSP_DIAG_DEV(EXECUTE, deviceId_,
                 "CudaGraphReplayHandle::replay cudaGraphLaunch exec=%p stream=%p device=%d "
                 "nodes=%zu state=%d",
                 (void*)exec, (void*)cudaStr, deviceId_,
                 handle_->getNumNodes(), (int)handle_->getState());
    cudaError_t err;
    try {
      err = handle_->launchForReplay(cudaStr);
    } catch (const std::exception& e) {
      // A successful launch whose completion/random-state publication failed
      // must not be retried (it may already have advanced mutable state).
      DSP_DIAG_DEV(EXECUTE, deviceId_, "CudaGraphReplayHandle::replay submission FAILED: %s", e.what());
      auto* errorRef = LaunchContext::defaultContext()->errorReference();
      errorRef->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
      errorRef->setErrorMessage(e.what());
      return false;
    }
    if (err == cudaSuccess) {
      replayCount_++;
      return true;
    }
    fastLaunchError = err;
    // Launch failed — fall through to full launchAsync for detailed diagnostics
    DSP_DIAG_DEV(FALLBACK, deviceId_,
                 "CudaGraphReplayHandle::replay cudaGraphLaunch FAILED err=%d (%s) exec=%p stream=%p",
                 (int)err, cudaGetErrorString(err), (void*)exec, (void*)cudaStr);
    // Clear the error before retrying via launchAsync (the fallback below is the handling).
    DebugHelper::clearExpectedCudaError(err,
        "CudaGraphReplayHandle.cu: replay cudaGraphLaunch fast-path failure");
  } else {
    DSP_DIAG_DEV(FALLBACK, deviceId_,
                 "CudaGraphReplayHandle::replay: graphExec is NULL — using slow path device=%d state=%d",
                 deviceId_, (int)handle_->getState());
  }

  // Slow path: full launchAsync with diagnostics
  bool ok = handle_->launchAsync(cudaStr);
  if (ok) {
    replayCount_++;
  } else {
    DSP_DIAG_DEV(FALLBACK, deviceId_,
                 "CudaGraphReplayHandle::replay launchAsync FAILED device=%d state=%d",
                 deviceId_, (int)handle_->getState());
    char detail[512];
    std::snprintf(detail, sizeof(detail),
                  "CUDA graph replay failed on device %d: fastLaunchError=%d (%s), "
                  "graphExec=%p, stream=%p, state=%d",
                  deviceId_, static_cast<int>(fastLaunchError),
                  fastLaunchError == cudaSuccess ? "not attempted" : cudaGetErrorString(fastLaunchError),
                  static_cast<void*>(exec), static_cast<void*>(cudaStr),
                  static_cast<int>(handle_->getState()));
    auto* errorRef = LaunchContext::defaultContext()->errorReference();
    errorRef->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
    errorRef->setErrorMessage(detail);
  }
  return ok;
}

ReplayState CudaGraphReplayHandle::getState() const {
  if (!handle_) return ReplayState::ERRORED;
  switch (handle_->getState()) {
    case sd::cuda::GraphState::EMPTY:        return ReplayState::EMPTY;
    case sd::cuda::GraphState::CAPTURING:    return ReplayState::CAPTURING;
    case sd::cuda::GraphState::CAPTURED:     return ReplayState::CAPTURED;
    case sd::cuda::GraphState::INSTANTIATED: return ReplayState::READY;
    case sd::cuda::GraphState::EXECUTING:    return ReplayState::READY;
    case sd::cuda::GraphState::COMPLETED:    return ReplayState::READY;
    case sd::cuda::GraphState::ERROR:        return ReplayState::ERRORED;
    default:                                 return ReplayState::ERRORED;
  }
}

ReplayStatistics CudaGraphReplayHandle::getStatistics() const {
  ReplayStatistics stats;
  if (!handle_) return stats;

  auto cudaStats = handle_->getStatistics();
  stats.numOperations = cudaStats.numKernels;
  stats.numMemoryOps = cudaStats.numMemcpyH2D + cudaStats.numMemcpyD2H +
                       cudaStats.numMemcpyD2D + cudaStats.numMemsets;
  stats.estimatedMemory = cudaStats.totalMemoryOps;
  stats.captureTimeMs = cudaStats.estimatedTimeMs;
  stats.replayCount = replayCount_;
  return stats;
}

size_t CudaGraphReplayHandle::getNumNodes() const {
  if (!handle_) return 0;
  return handle_->getNumNodes();
}

size_t CudaGraphReplayHandle::getNumNodesDuringCapture(void* captureStream) const {
  if (!handle_) return 0;
  cudaStream_t cudaStr = (captureStream != nullptr)
      ? *static_cast<cudaStream_t*>(captureStream) : nullptr;
  return handle_->getNumNodesDuringCapture(cudaStr);
}

// ── Workspace management (pool-aware) ──────────────────────────────────────

bool CudaGraphReplayHandle::allocateWorkspace(size_t bytes, int deviceId,
                                               void* registryPtr, int segIdx) {
  if (captureWorkspacePtr_ != nullptr) return true;  // Already allocated

  if (registryPtr != nullptr) {
    auto* registry = static_cast<CaptureBufferRegistry*>(registryPtr);
    captureWorkspacePtr_ = registry->allocate(segIdx, bytes, deviceId);
    if (captureWorkspacePtr_ != nullptr) {
      captureWorkspaceBytes_ = bytes;
      // Register so CudaMemoryPool::free() skips interior pointers from this workspace
      memory::CudaMemoryPool::getInstance().registerCaptureWorkspace(captureWorkspacePtr_, bytes);
      DSP_DIAG(MEMORY, "CudaGraphReplayHandle: pool-allocated %zuMB workspace (seg %d, device %d)",
               bytes / (1024 * 1024), segIdx, deviceId);
      return true;
    }
    DSP_DIAG(MEMORY, "CudaGraphReplayHandle: registry alloc failed for seg %d, falling back to allocateDirect",
             segIdx);
  }

  // Fallback: allocateDirect routes through CudaMemoryPool on a dedicated
  // non-capturing stream — capture-safe (no graph mem-node), tracked so free()
  // routes to cudaFreeAsync on the same non-capturing stream.
  captureWorkspacePtr_ = memory::CudaMemoryPool::getInstance().allocateDirect(bytes, deviceId);
  if (captureWorkspacePtr_ != nullptr) {
    captureWorkspaceBytes_ = bytes;
    // Register so CudaMemoryPool::free() skips interior pointers from this workspace
    memory::CudaMemoryPool::getInstance().registerCaptureWorkspace(captureWorkspacePtr_, bytes);
    sd::cuda::CudaMemoryReceipts::instance().recordDeviceAlloc(bytes);
    if (sd::cuda::CudaMemoryReceipts::receiptsEnvEnabled()) {
      auto snap = sd::cuda::CudaMemoryReceipts::instance().takeUsage(false);
      auto line = sd::cuda::CudaMemoryReceipts::instance().formatReceiptJson(
          deviceId, sd::cuda::CudaMemoryReceipts::Phase::LOAD_END, false, snap);
      DSP_DIAG(MEMORY, "%s", line.c_str());
    }
    DSP_DIAG(MEMORY, "CudaGraphReplayHandle: allocateDirect %zuMB workspace (seg %d, device %d)",
             bytes / (1024 * 1024), segIdx, deviceId);
    return true;
  }

  // allocateDirect returned nullptr — pool OOM.
  captureWorkspacePtr_ = nullptr;
  captureWorkspaceBytes_ = 0;
  DSP_DIAG(MEMORY, "CudaGraphReplayHandle: workspace alloc FAILED on device %d — "
           "capture will be skipped for this segment. GPU %d may be out of memory.",
           deviceId, deviceId);
  return false;
}

void CudaGraphReplayHandle::releaseWorkspace(void* registryPtr, int segIdx) {
  // Captured kernels may retain workspace addresses. Destroy the graph first;
  // freeing the workspace under a live graph corrupts later plan lifecycles.
  destroyGraphBeforeCapturedResources();
  if (captureWorkspacePtr_ == nullptr) return;

  if (workspaceIsExternal_) {
    // External workspace — just clear our reference, owner frees it
    captureWorkspacePtr_ = nullptr;
    captureWorkspaceBytes_ = 0;
    return;
  }

  // Unregister from CudaMemoryPool before freeing
  memory::CudaMemoryPool::getInstance().unregisterCaptureWorkspace(captureWorkspacePtr_);

  void* wsBasePtr = captureWorkspacePtr_;
  size_t wsBytes  = captureWorkspaceBytes_;
  if (registryPtr != nullptr) {
    auto* registry = static_cast<CaptureBufferRegistry*>(registryPtr);
    registry->releaseSegment(segIdx);
    DSP_DIAG(MEMORY, "CudaGraphReplayHandle: pool-released workspace seg=%d base=%p size=%zu "
             "(any TAD-offset interior ptrs from this workspace are now invalid if not standalone)",
             segIdx, wsBasePtr, wsBytes);
  } else {
    memory::CudaMemoryPool::getInstance().free(captureWorkspacePtr_, deviceId_);
    DSP_DIAG(MEMORY, "CudaGraphReplayHandle: pool.free workspace base=%p size=%zu "
             "(any TAD-offset interior ptrs from this workspace are now invalid if not standalone)",
             wsBasePtr, wsBytes);
  }
  sd::cuda::CudaMemoryReceipts::instance().recordDeviceFree(wsBytes);
  if (sd::cuda::CudaMemoryReceipts::receiptsEnvEnabled()) {
    auto snap = sd::cuda::CudaMemoryReceipts::instance().takeUsage(false);
    auto line = sd::cuda::CudaMemoryReceipts::instance().formatReceiptJson(
        deviceId_, sd::cuda::CudaMemoryReceipts::Phase::CLEANUP_END, false, snap);
    DSP_DIAG(MEMORY, "%s", line.c_str());
  }
  captureWorkspacePtr_ = nullptr;
  captureWorkspaceBytes_ = 0;
}

void CudaGraphReplayHandle::freeHostPointers() {
  // H2D memcpy nodes retain pinned source addresses and kernel nodes retain
  // CUmodule functions. Neither may be released while the graph is alive.
  bool retirementProven = true;
  try {
    destroyGraphBeforeCapturedResources();
  } catch (const std::exception& e) {
    retirementProven = false;
    DSP_DIAG_DEV(MEMORY, deviceId_,
                 "CudaGraphReplayHandle::freeHostPointers: graph retirement failed (%s) — "
                 "quarantining %zu pinned host source(s) instead of freeing under active GPU work",
                 e.what(), capturedHostPtrs_.size());
  }
  if (retirementProven) {
    for (auto* ptr : capturedHostPtrs_) {
      if (ptr != nullptr) cudaFreeHost(ptr);
    }
    // Proven completion on this handle also lets any prior quarantined sources
    // for the default/unscoped stream be reaped safely once drained.
  } else {
    auto& custody = sd::cuda::CudaCopySourceCustody::instance();
    for (auto* ptr : capturedHostPtrs_) {
      if (ptr != nullptr) {
        custody.quarantinePinned(ptr, 4096u, nullptr, [](void* p) {
          if (p != nullptr) cudaFreeHost(p);
        });
      }
    }
  }
  capturedHostPtrs_.clear();
  // Captured modules die WITH the graph: only now are the baked kernel nodes
  // gone, so cuModuleUnload is finally legal.
  for (auto* mod : capturedModules_) {
    if (mod == nullptr) continue;
    // The Triton backend is a SINGLETON whose compiled cache outlives plans:
    // this module may still be served to later plans (cache hit) or baked by
    // other handles. Only the LAST holder unloads.
    if (GpuKernelLauncher::releaseCapturedModule(mod)) {
      DSP_DIAG_DEV(EXECUTE, deviceId_,
                   "CudaGraphReplayHandle: last ref — unloaded captured module=%p", mod);
    } else {
      DSP_DIAG_DEV(EXECUTE, deviceId_,
                   "CudaGraphReplayHandle: released captured module=%p (other holders remain)", mod);
    }
  }
  capturedModules_.clear();
}

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA
