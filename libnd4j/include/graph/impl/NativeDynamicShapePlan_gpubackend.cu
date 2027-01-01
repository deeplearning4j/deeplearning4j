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

// NativeDynamicShapePlan_gpubackend.cu
//
// CUDA-only implementation for DSP GPU backend execution:
//   - CUDA graph capture, replay, composite replay
//   - External input sync, cross-stream sync
//   - Segment dispatch: replay → capture → direct execution
//   - LRU graph eviction and proactive memory cleanup
//
// This translation unit is compiled only when SD_CUDA is defined.
// CPU-facing dispatch (shared resolver, segDispatchWarmup, segDispatchCompile,
// hasCompositeHandles, cleanupSegmentForRebuild) remains in _gpubackend.cpp.

#ifdef SD_CUDA

#include <graph/NativeDynamicShapePlan.h>
#include <graph/GraphBackendCommon.h>
#include <graph/GraphBackendResolver.h>
#include <graph/PlanExecutionContext.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/DspPhaseUtils.h>
#include <graph/gpu/CapturedModuleRegistry.h>
#include <graph/gpu/GpuKernelLauncher.h>
#include <graph/DspConstants.h>
#include <graph/DspHashUtils.h>
#include <graph/TritonDiskCacheLayout.h>
#include <graph/DspStreamGuard.h>
#include <graph/kernelspec/KernelTuningRegistry.h>
#include <graph/DspThreadState.h>
#include <graph/DspVerifyUtils.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/DspSegmentLifecycle.h>
#include <graph/CaptureStateGuard.h>
#include <graph/DspSegmentOutputUtils.h>
#include <graph/DspSlotWork.h>
#include <graph/gpu/ViewRecipe.h>
#include <graph/gpu/NvrtcGraphBackend.h>
#include <graph/gpu/PtxGraphBackend.h>
#include <graph/cuda/CudaGraphReplayHandle.h>
#include <graph/cuda/CudaGraphCaptureHeadroom.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <memory/cuda/CaptureFreeWindow.h>
#include <helpers/ShapeBuilders.h>
#include <helpers/MmulHelper.h>
#include <helpers/DebugHelper.h>
#include <ops/declarable/OpDescriptor.h>
#include <system/op_boilerplate.h>
#include <system/Environment.h>
#include <config.h>
#include <mutex>
#include <atomic>
#include <exception>
#include <condition_variable>

#if HAVE_TRITON
#include <graph/gpu/TritonGraphBackend.h>
#endif

#include <cublas_v2.h>  // N6: cublasSetStream_v2 / cublasSetWorkspace for hoisted gap setup
#include <cuda.h>       // driver API: cuGraphKernelNodeGetParams / cuFuncGetModule (NODE_AUDIT)

#include <algorithm>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// DSP gap-stream override — defined in LaunchContext.cu (file scope, no namespace).
extern thread_local cudaStream_t tl_dspGapStream;
// N6: defined in NativeDynamicShapePlan_batchgemm.cu — hoisted cuBLAS stream+workspace flag.
extern SD_TLS_EXPORT thread_local bool tl_cublasGapStreamReady;

// ── Isolation flags for debugging composite replay accuracy ──
static bool dsp_disable_view_fastpath() {
  return sd::Environment::getInstance().dsp().dspDisableViewFastpath();
}
static bool dsp_disable_cast_hwm() {
  return sd::Environment::getInstance().dsp().dspDisableCastHwm();
}
static bool dsp_disable_workspace_skip() {
  return sd::Environment::getInstance().dsp().dspDisableWorkspaceSkip();
}

namespace sd {
namespace graph {

// Defined in NativeDynamicShapePlan_slotexec.cpp. Declared at namespace scope: a block-scope
// declaration inside the warmup guard's member functions binds to the global namespace under
// nvcc on Windows, which leaves the link without sd::graph's definitions.
void pushOutputAxis1Slices(const sd::LongType* iArgs, size_t count);
void popOutputAxis1Slices();
extern thread_local bool tl_addrKeyVerifyManagedOnly;
extern thread_local bool tl_lastPostReplayFixupRanCudaWork;

namespace dsp_host_arena {

// Plan-owned pinned host capture arena.
// Replaces per-segment cudaMallocHost(32MB) calls during graph capture: a 135-segment
// plan (e.g. SmolDocling vision encoder) previously issued 134 separate 32MB cudaMallocHost
// calls (~18ms OS page-pinning each = ~2.4s + 4.3GB pinned RAM) while bump-allocating
// <1MB total across all segments. Segments borrow an uncommitted tail slice from the
// plan's slab and commit only the 256B-aligned bytes actually consumed on capture success.
// Failed / zero-node captures leave currentOffset untouched (zero waste, zero driver calls).
// All slabs live until NativeDynamicShapePlan::platformFreeCaptureWorkspace(), after every
// replay handle on the plan has been retired and destroyed.
struct PlanCaptureHostArena {
  std::vector<void*> slabs;
  void* currentSlab = nullptr;
  size_t currentSize = 0;
  size_t currentOffset = 0;
};

struct PlanCaptureHostArenaRegistry {
  std::mutex mtx;
  std::unordered_map<const NativeDynamicShapePlan*, PlanCaptureHostArena> arenas;
};

static PlanCaptureHostArenaRegistry& getPlanCaptureHostArenaRegistry() {
  static auto* registry = new PlanCaptureHostArenaRegistry();
  return *registry;
}

cudaError_t acquirePlanCaptureHostSlice(const NativeDynamicShapePlan* plan,
                                        size_t slabBytes,
                                        void*& outBase,
                                        size_t& outSize) {
  outBase = nullptr;
  outSize = 0;
  if (plan == nullptr) return cudaErrorInvalidValue;

  const size_t effectiveSlabBytes = std::max<size_t>(slabBytes, 4096ULL);
  const size_t minRemainingBytes =
      (effectiveSlabBytes >= 16ULL * 1024ULL * 1024ULL)
          ? (8ULL * 1024ULL * 1024ULL)
          : (effectiveSlabBytes / 2);

  auto& reg = getPlanCaptureHostArenaRegistry();
  {
    std::lock_guard<std::mutex> lock(reg.mtx);
    auto it = reg.arenas.find(plan);
    if (it != reg.arenas.end()) {
      auto& arena = it->second;
      if (arena.currentSlab != nullptr &&
          arena.currentSize >= arena.currentOffset &&
          (arena.currentSize - arena.currentOffset) >= minRemainingBytes) {
        outBase = static_cast<char*>(arena.currentSlab) + arena.currentOffset;
        outSize = arena.currentSize - arena.currentOffset;
        return cudaSuccess;
      }
    }
  }

  void* newSlab = nullptr;
  cudaError_t err = cudaMallocHost(&newSlab, effectiveSlabBytes);
  if (err != cudaSuccess) {
    return err;
  }

  {
    std::lock_guard<std::mutex> lock(reg.mtx);
    auto& arena = reg.arenas[plan];
    arena.slabs.push_back(newSlab);
    arena.currentSlab = newSlab;
    arena.currentSize = effectiveSlabBytes;
    arena.currentOffset = 0;
    outBase = newSlab;
    outSize = effectiveSlabBytes;
  }
  return cudaSuccess;
}

void commitPlanCaptureHostSlice(const NativeDynamicShapePlan* plan,
                                void* sliceBase,
                                size_t usedBytes) {
  if (plan == nullptr || sliceBase == nullptr || usedBytes == 0) return;
  const size_t alignedUsed = (usedBytes + 255ULL) & ~size_t(255ULL);
  auto& reg = getPlanCaptureHostArenaRegistry();
  std::lock_guard<std::mutex> lock(reg.mtx);
  auto it = reg.arenas.find(plan);
  if (it == reg.arenas.end()) return;
  auto& arena = it->second;
  if (arena.currentSlab == nullptr) return;
  char* expectedBase = static_cast<char*>(arena.currentSlab) + arena.currentOffset;
  if (expectedBase != static_cast<char*>(sliceBase)) return;
  const size_t avail = arena.currentSize - arena.currentOffset;
  arena.currentOffset += (alignedUsed <= avail) ? alignedUsed : avail;
}

void freePlanCaptureHostArena(const NativeDynamicShapePlan* plan) {
  if (plan == nullptr) return;
  std::vector<void*> slabsToFree;
  {
    auto& reg = getPlanCaptureHostArenaRegistry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    auto it = reg.arenas.find(plan);
    if (it == reg.arenas.end()) return;
    slabsToFree = std::move(it->second.slabs);
    reg.arenas.erase(it);
  }
  for (void* slab : slabsToFree) {
    if (slab != nullptr) {
      cudaFreeHost(slab);
    }
  }
}

}  // namespace dsp_host_arena

// Path of a flag-gated Triton graph diagnostic file (DOT export, graph stats)
// in tritonDiagnosticDir() -- the configured dump dir, else
// ~/.kompile/cache/triton/triton_dump, never the OS temp dir. The directory is
// created on demand so the export does not silently fail on a fresh home.
[[maybe_unused]] static std::string tritonGraphDiagnosticPath(const char* fileName) {
  std::string dir = tritonDiagnosticDir();
  std::error_code mkdirError;
  std::filesystem::create_directories(dir, mkdirError);
  if (mkdirError) {
    DSP_DIAG(EXECUTE, "Triton graph diagnostics: cannot create %s: %s", dir.c_str(), mkdirError.message().c_str());
  }
  if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir += '/';
  return dir + fileName;
}

// ── Legacy process-global capture-workspace registry ──────────────────────
// Kept for the backend dispatch ABI while plan-owned workspace migration is
// in flight. New plans deliberately never publish into these maps: CUDA graph
// nodes retain workspace addresses for the lifetime of the cached plan, so a
// workspace may be shared by segments of one plan but never by live plans.
std::mutex g_globalCaptureWorkspaceMtx;
std::unordered_map<int, void*> g_globalCaptureWorkspaceByDevice;
std::unordered_map<int, size_t> g_globalCaptureWorkspaceBytesByDevice;

// ── Per-GPU CUDA graph capture/execution coordination ───────────────────
// Defined in _cuda.cu. Capture sets captureActive, waits for execCount==0,
// then proceeds. Execution waits while captureActive is true.
extern std::atomic<bool> g_captureActive[16];
extern std::mutex g_captureMtx[16];
extern std::condition_variable g_captureCV[16];
extern std::atomic<int> g_execCount[16];

static bool slotHasOnlyTransparentAliasOutputs(
    const NativeSlot& slot,
    const SlotBufferInfo* ownership,
    NDArray** outputSlots,
    NDArray** externalArrays,
    int numExt,
    int totalOutputSlots) {
  // Replay-stable host-only classes: shape metadata, constants, fused tails,
  // and aliasing views/identity below. Keep this in sync with CUDA graph
  // coverage validation (classifyZeroNodeOutputs). Constant generation counts
  // only with a value-dependent shape (range, create, lin_space): fill ops
  // (zeros_as, ones_as, fill_as) and generator draws launch graph-safe kernels
  // and run inside the graph, where the audit sees the nodes they write.
  if (slot.frozenConstantSlot() ||
      slot.hasOpTrait(sd::ops::OP_TRAIT_SHAPE_ONLY_OUTPUT) ||
      (slot.hasOpTrait(sd::ops::OP_TRAIT_CONSTANT_GENERATION) &&
       slot.hasOpTrait(sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE)) ||
      slot.fusedChain.isFusedChainTail) {
    return true;
  }

  if (!(slot.isViewCapableOp() || slot.isIdentityOp()) ||
      slot.wiring.numOutputs <= 0 ||
      ownership == nullptr) {
    return false;
  }

  for (int o = 0; o < slot.wiring.numOutputs; o++) {
    int outIdx = slot.wiring.outputSlotIndices[o];
    if (outIdx < 0 || outIdx >= totalOutputSlots) return false;

    BufferOwnership owner = ownership[outIdx].ownership;
    if (owner == BufferOwnership::VIEW_OF_SLOT) {
      // A VIEW_OF_SLOT record is only a *transparent alias* when the recorded
      // parent is reachable through this slot's own wired inputs (the output
      // aliases data this slot actually reads). Warmup buffer-coloring reuses
      // dead producers' storage for later slots' outputs — a raw DataBuffer
      // match with an UNRELATED earlier slot. That recycle is storage reuse,
      // not a data alias: the slot still needs its (copy) kernel recorded in
      // the graph, and excluding it bakes consumers against a buffer no graph
      // node ever writes (tripleViewChain materializing-reshape divergence).
      // Walk the slot's input alias chain and require the recorded parent on
      // it; bounded to slot count with a visited set.
      int claimedParent = ownership[outIdx].parentSlotIdx;
      bool parentIsWired = false;
      if (claimedParent >= 0 && claimedParent < totalOutputSlots) {
        std::vector<bool> visited(static_cast<size_t>(totalOutputSlots), false);
        std::vector<int> frontier;
        for (int i = 0; i < slot.wiring.numInputs; i++) {
          int srcIdx = slot.wiring.inputSourceIndices[i];
          if (srcIdx >= 0 && srcIdx < totalOutputSlots) frontier.push_back(srcIdx);
        }
        while (!frontier.empty() && !parentIsWired) {
          int cur = frontier.back();
          frontier.pop_back();
          if (cur < 0 || cur >= totalOutputSlots || visited[static_cast<size_t>(cur)]) continue;
          visited[static_cast<size_t>(cur)] = true;
          if (cur == claimedParent) {
            parentIsWired = true;
            break;
          }
          // Follow the input slot's own recorded alias parent (view chains).
          if (ownership[cur].ownership == BufferOwnership::VIEW_OF_SLOT &&
              ownership[cur].parentSlotIdx >= 0) {
            frontier.push_back(ownership[cur].parentSlotIdx);
          }
        }
      }
      if (!parentIsWired) return false;
      continue;
    }
    if (owner != BufferOwnership::VIEW_OF_SLOT &&
        owner != BufferOwnership::VIEW_OF_WEIGHT) {
      NDArray* out = (outputSlots != nullptr) ? outputSlots[outIdx] : nullptr;
      DataBuffer* outDb = (out != nullptr) ? out->dataBuffer() : nullptr;
      bool aliasesExternalInput = false;
      if (outDb != nullptr && externalArrays != nullptr) {
        for (int i = 0; i < slot.wiring.numInputs; i++) {
          int srcIdx = slot.wiring.inputSourceIndices[i];
          if (srcIdx >= 0) continue;
          int extIdx = -(srcIdx + 1);
          if (extIdx >= 0 && extIdx < numExt &&
              externalArrays[extIdx] != nullptr &&
              externalArrays[extIdx]->dataBuffer() == outDb) {
            aliasesExternalInput = true;
            break;
          }
        }
      }
      if (!aliasesExternalInput) return false;
    }
  }
  return true;
}

// RAII guard for CUDA graph capture: signals "capture active" on this device,
// waits for all OTHER concurrent executions to drain, then holds exclusive
// access until destruction.
//
// Capture is always initiated from within execute(), so the current thread
// has already incremented g_execCount. We temporarily decrement it so the
// wait condition (execCount == 0) only checks OTHER threads. The destructor
// re-increments it to restore the invariant.
struct DeviceCaptureGuard {
  int dev_;
  std::unique_lock<std::mutex> lock_;   // held for entire capture duration
  bool acquired_;                        // true if capture lock was obtained
  bool countedOnDevice_;                 // execute() registered on this device

  // Try to acquire the capture guard. If another thread is already capturing,
  // this constructor returns immediately with acquired_=false instead of
  // blocking. This prevents deadlock when multiple concurrent threads each
  // try to capture simultaneously — the non-winning threads skip capture
  // for this execution and retry on the next call.
  explicit DeviceCaptureGuard(const PlanExecutionContext* execution)
    : dev_(0), lock_(), acquired_(false), countedOnDevice_(false) {
    cudaGetDevice(&dev_);
    if (dev_ < 0 || dev_ >= 16) dev_ = 0;
    // A sharded segment may capture on a different GPU from execute()'s
    // registration. Never subtract a self-count that does not exist there.
    countedOnDevice_ = execution != nullptr && execution->deviceId == dev_;

    // Try to acquire the mutex. If another thread is capturing, return
    // immediately — the caller checks acquired() and skips capture.
    lock_ = std::unique_lock<std::mutex>(g_captureMtx[dev_], std::try_to_lock);
    if (!lock_.owns_lock()) {
      return;  // Another thread is capturing — skip this attempt
    }

    // Temporarily remove this thread from the exec count
    if (countedOnDevice_) g_execCount[dev_].fetch_sub(1, std::memory_order_acq_rel);
    // Signal that capture is starting — new executions will wait
    g_captureActive[dev_].store(true, std::memory_order_release);
    // Wait for all OTHER in-flight executions to finish.
    // Use a timed wait to prevent deadlock: if other threads are also
    // stuck trying to capture (they'll fail try_lock now), we only wait
    // for threads that are genuinely executing (not blocked on capture).
    bool waitResult = g_captureCV[dev_].wait_for(lock_, std::chrono::seconds(5),
        [this]{ return g_execCount[dev_].load(std::memory_order_acquire) == 0; });
    if (!waitResult) {
      // Timeout: other threads didn't finish in time. Abort capture.
      g_captureActive[dev_].store(false, std::memory_order_release);
      if (countedOnDevice_) g_execCount[dev_].fetch_add(1, std::memory_order_acq_rel);
      lock_.unlock();
      g_captureCV[dev_].notify_all();
      return;  // acquired_ stays false
    }
    acquired_ = true;
    // lock_ stays held — no other thread can enter capture until destruction
  }
  ~DeviceCaptureGuard() {
    if (acquired_) {
      g_captureActive[dev_].store(false, std::memory_order_release);
      // Re-add this thread to the exec count (we're still executing)
      if (countedOnDevice_) g_execCount[dev_].fetch_add(1, std::memory_order_acq_rel);
      // Release the mutex, then notify waiters
      lock_.unlock();
      g_captureCV[dev_].notify_all();
    }
  }
  bool acquired() const { return acquired_; }
  DeviceCaptureGuard(const DeviceCaptureGuard&) = delete;
  DeviceCaptureGuard& operator=(const DeviceCaptureGuard&) = delete;
};

// File-level alias for the nested enum — avoids GraphSegmentExec:: prefix at call sites.
using SegmentLifecycleState = GraphSegmentExec::SegmentLifecycleState;

// SegmentLifecycle transition functions are defined as static inline in
// <graph/DspSegmentLifecycle.h>. Bring them into scope without the namespace prefix.
using namespace SegmentLifecycle;

// REMOVED: syncCrossStream — all cross-stream sync now goes through
// performPreReplaySync (tracked via PreReplaySyncPhase).

// ── Gap-stream scope helper ───────────────────────────────────────────────
struct ScopedGapStreamOverride {
  cudaStream_t prev = nullptr;
  explicit ScopedGapStreamOverride(cudaStream_t stream) : prev(tl_dspGapStream) {
    tl_dspGapStream = stream;
  }
  ~ScopedGapStreamOverride() { tl_dspGapStream = prev; }
};

// REMOVED: syncExternalInputs — all H2D sync now goes through
// performPreReplaySync (tracked via PreReplaySyncPhase).

// REMOVED: platformPreSegmentExec, syncCrossStream, syncExternalInputs —
// all were parallel sync paths that competed with performPreReplaySync.
// ALL sync now goes through performPreReplaySync (called from dispatchSegment),
// tracked via PreReplaySyncPhase. ONE function, ONE state machine.

static void fingerprintVariableInputs(NDArray** externalArrays, int numExt,
                                      const std::vector<bool>& externalInputIsVariable,
                                      const std::vector<std::string>& externalInputNames,
                                      const char* label, int execCount) {
  for (int ei = 0; ei < numExt; ei++) {
    if (externalArrays[ei] == nullptr) continue;
    if (ei >= static_cast<int>(externalInputIsVariable.size()) ||
        !externalInputIsVariable[ei]) continue;
    const char* name = (ei < static_cast<int>(externalInputNames.size()))
                       ? externalInputNames[ei].c_str() : "?";
    DSP_DIAG_FINGERPRINT(label, ei, name, externalArrays[ei], execCount);
  }
}

static bool pushPrimaryCtxIfConfigured(int deviceId, CUcontext* outPrimary,
                                       CUcontext* outPrev) {
  if (!Environment::getInstance().tritonGraphCtxPush()) return false;
  CUdevice cuDev;
  cuDeviceGet(&cuDev, deviceId);
  cuDevicePrimaryCtxRetain(outPrimary, cuDev);
  cuCtxGetCurrent(outPrev);
  if (*outPrev != *outPrimary) {
    cuCtxPushCurrent(*outPrimary);
    DSP_DIAG(EXECUTE, "Triton capture pushed primary ctx %p (was %p) for device %d",
             (void*)*outPrimary, (void*)*outPrev, deviceId);
    return true;
  }
  return false;
}

static void popPrimaryCtxIfPushed(bool didPush, int deviceId) {
  if (!didPush) return;
  CUcontext dummy;
  cuCtxPopCurrent(&dummy);
  CUdevice cuDev;
  cuDeviceGet(&cuDev, deviceId);
  cuDevicePrimaryCtxRelease(cuDev);
}

// ── Capture TLS cleanup helper ──────────────────────────────────────────
static void cleanupCaptureTlsState(bool freeHostPtrs, void* prevCaptureStream) {
  tl_graphExecutionActive = false;
  tl_captureWorkspace = nullptr;
  tl_captureWorkspaceSize = 0;
  tl_captureWorkspaceOffset = 0;
  if (freeHostPtrs) {
    for (auto* ptr : tl_capturedHostPtrs) {
      if (ptr != nullptr) {
        // Lifecycle log: a captured graph whose H2D node bakes this pinned base
        // dies at relaunch if this free fires while that graph is still live.
        DSP_DIAG(EXECUTE, "cleanupCaptureTlsState FREEING pinned host ws=%p", ptr);
        cudaFreeHost(ptr);
      }
    }
  } else if (!tl_capturedHostPtrs.empty()) {
    DSP_DIAG(EXECUTE, "cleanupCaptureTlsState keeping %zu pinned host ptrs (ownership moved)",
             tl_capturedHostPtrs.size());
  }
  if (freeHostPtrs) {
    // Failure path: captures were discarded, so their baked modules have no
    // graph to outlive — unload now (marks were set on the compiled kernels,
    // which will simply skip their own unload later).
    for (auto* mod : tl_capturedModules) {
      if (mod != nullptr) {
        // Discarded capture: drop the retain taken at bake time. Unload only
        // if this was the last holder AND the owner already released.
        if (sd::graph::GpuKernelLauncher::releaseCapturedModule(mod)) {
          DSP_DIAG(EXECUTE, "cleanupCaptureTlsState UNLOADED captured module=%p (capture discarded, last ref)", mod);
        } else {
          DSP_DIAG(EXECUTE, "cleanupCaptureTlsState released captured module=%p (holders remain)", mod);
        }
      }
    }
  } else if (!tl_capturedModules.empty()) {
    DSP_DIAG(EXECUTE, "cleanupCaptureTlsState keeping %zu captured modules (ownership moved)",
             tl_capturedModules.size());
  }
  tl_capturedModules.clear();
  tl_captureHostWorkspace = nullptr;
  tl_captureHostWorkspaceSize = 0;
  tl_captureHostWorkspaceOffset = 0;
  tl_capturedHostPtrs.clear();
  tl_captureReplicateCache.clear();
  tl_graphCaptureStream = prevCaptureStream;
  // Clear outer composite-capture scope stream — any composite capture (success or
  // abort) ends here, so async ops in subsequent slot-by-slot execution must not
  // see this stream.
  tl_compositeCaptureStream = nullptr;
}

// ── RAII guard: ensures tl_graphExecutionActive is ALWAYS cleared ───────────
// when the enclosing capture scope exits (normal return, exception, break, etc.)
// activate() is explicit so the guard can live at outer scope for merged capture
// while waiting for the capture to actually begin.
struct CaptureLifecycleGuard {
  bool active_ = false;
  void activate() {
    DSP_DIAG(EXECUTE, "CaptureLifecycleGuard::activate — tl_graphExecutionActive: %d->1 "
             "tl_graphCaptureStream=%p", (int)tl_graphExecutionActive, (void*)tl_graphCaptureStream);
    tl_graphExecutionActive = true;
    active_ = true;
  }
  void deactivate() {
    if (active_) {
      DSP_DIAG(EXECUTE, "CaptureLifecycleGuard::deactivate — tl_graphExecutionActive: %d->0 "
               "tl_graphCaptureStream=%p->nullptr", (int)tl_graphExecutionActive, (void*)tl_graphCaptureStream);
      tl_graphExecutionActive = false;
      tl_graphCaptureStream = nullptr;
      active_ = false;
    }
  }
  ~CaptureLifecycleGuard() { deactivate(); }
};

// Full abort: cleanup TLS + pop context + restore cuBLAS + restore slot state + destroy handle.
// This is the pattern repeated at every early-return from capture.

// Force-terminate any in-progress CUDA stream capture on `stream`. Mirrors the
// abortCapture body: the CUDA runtime is the authority on capture state — the
// handle's endCapture() is state-gated and can refuse while the stream is
// still capturing, which would poison every later launch on that stream.
static void terminateActiveStreamCapture(cudaStream_t stream, const char* site) {
  if (stream == nullptr) return;
  cudaStreamCaptureStatus capStatus = cudaStreamCaptureStatusNone;
  cudaError_t capErr = cudaStreamGetCaptureInfo_v2(
      stream, &capStatus, nullptr, nullptr, nullptr, nullptr);
  if (capErr != cudaSuccess || capStatus == cudaStreamCaptureStatusNone) return;
  cudaGraph_t discardedGraph = nullptr;
  cudaError_t endErr = cudaStreamEndCapture(stream, &discardedGraph);
  if (endErr == cudaSuccess && discardedGraph != nullptr) {
    cudaGraphDestroy(discardedGraph);
  }
  // Retire this stream's RandomStateRegistry CaptureRecord.
  // CudaGraphHandle::beginCapture() pushes a CaptureRecord keyed by this
  // stream pointer, and CudaGraphScheduler::abortCapture/abortAllCaptures
  // pair their own end-capture with randomStateCaptureAbort for the same
  // reason. A record left behind by a failed capture (KERNEL_FAILURE
  // mid-island, capture-workspace OOM) outlives the stream: the registry's
  // lazy self-heal (thisThreadIsCapturingLocked, reached from any later
  // bindRandomGenerator on any plan) would call cudaStreamIsCapturing() on
  // the dangling pointer. A no-op for a stream that never had a record.
  sd::graph::randomStateCaptureAbort(stream);
  // The end-capture failure is reported only after the capture record above is retired: a
  // throw here must not leave a CaptureRecord keyed by a stream whose capture already ended.
  if (endErr != cudaSuccess) DebugHelper::clearExpectedCudaError(endErr, "cudaStreamEndCapture (discard) failed");
  DSP_DIAG(EXECUTE, "terminateActiveStreamCapture[%s]: ended orphaned stream "
           "capture (status=%d endErr=%d) — stream unpoisoned",
           site, (int)capStatus, (int)endErr);
}

// ── abortCapture teardown helpers ────────────────────────────────────────
// Text of an exception, for DSP_DIAG reporting only. It never swallows the exception for
// control flow: callers keep the std::exception_ptr and rethrow it.
static std::string captureTeardownErrorMessage(std::exception_ptr error) {
  if (!error) return "none";
  try {
    std::rethrow_exception(error);
  } catch (const std::exception& e) {
    return e.what();
  } catch (...) {
    return "non-std exception";
  }
}

// Runs one abortCapture teardown step. Every step runs even when an earlier one threw: a
// partial teardown would leave this thread's capture TLS, pushed primary context, cuBLAS
// workspace, demoted slot phases or merged graphs set for the next capture. The FIRST
// exception is kept in firstError (abortCapture rethrows it after the last step); later ones
// are only reported, because one teardown can surface only one failure to its caller.
template <typename Step>
static void runCaptureTeardownStep(std::exception_ptr& firstError, const char* step, Step&& body) {
  try {
    body();
  } catch (...) {
    if (!firstError) firstError = std::current_exception();
    DSP_DIAG(EXECUTE, "abortCapture: teardown step '%s' threw (%s); the remaining steps still run",
             step, captureTeardownErrorMessage(std::current_exception()).c_str());
  }
}

// ── Deterministic composite-region fault injection ───────────────────────
// ND4J_DSP_STAGING_FAULT=composite_region_throw plus ND4J_DSP_STAGING_FAULT_SITE
// (preamble | mid_loop | no_owner) throws once per process from the named point of
// the composite capture region, so the CaptureTeardownScope unwind (abortCapture is
// the single teardown authority) is exercised without a real kernel or driver failure.
// Same opt-in env wiring as the other ND4J_DSP_STAGING_FAULT ids: platform-tests'
// pom.xml forwards nd4j.dsp.stagingFault and nd4j.dsp.stagingFaultSite.
static void injectCompositeRegionFault(const char* site) {
  static std::atomic<bool> fired{false};
  if (fired.load(std::memory_order_relaxed)) return;
  const char* fault = std::getenv("ND4J_DSP_STAGING_FAULT");
  if (fault == nullptr || std::strcmp(fault, "composite_region_throw") != 0) return;
  const char* wanted = std::getenv("ND4J_DSP_STAGING_FAULT_SITE");
  if (wanted == nullptr || std::strcmp(wanted, site) != 0) return;
  fired.store(true, std::memory_order_relaxed);
  DSP_DIAG(EXECUTE, "composite_region_throw: injected one-shot throw at site=%s", site);
  THROW_EXCEPTION("composite_region_throw: injected composite capture region failure");
}

void NativeDynamicShapePlan::abortCapture(GraphSegment& seg,
                                          bool freeHostPtrs,
                                          bool didPushCtx, int captureDevice,
                                          cudaStream_t prevCaptureStream,
                                          const std::vector<SlotPhase>& savedSlotPhases,
                                          void* stream,
                                          bool preserveCompiledBackend) {
  DSP_DIAG(EXECUTE, "abortCapture: seg[%d-%d] freeHostPtrs=%d didPushCtx=%d captureDevice=%d "
           "tl_graphExecutionActive=%d tl_cublasWorkspacePtr=%p/%zu",
           seg.def.startSlot, seg.def.endSlot, (int)freeHostPtrs, (int)didPushCtx, captureDevice,
           (int)tl_graphExecutionActive,
           (void*)tl_cublasWorkspacePtr, tl_cublasWorkspaceSize);
  // ── Teardown steps are independent: every step runs even if an earlier one threw ──
  // The FIRST exception is kept and rethrown after the last step so the caller still sees the
  // original failure; later failures are only reported (runCaptureTeardownStep). A handle
  // destructor is implicitly noexcept, so a failing graph retirement terminates instead of
  // reaching this function.
  std::exception_ptr firstError;
  // ── ALWAYS terminate an in-progress stream capture before cleanup ──────
  // Failure paths can reach this helper with cudaStreamBeginCapture still
  // active on the work stream (e.g. capture-workspace OOM mid-island). If the
  // stream is left capturing, EVERY later launch on it is illegal (CUDA 901)
  // and TritonGraphBackend::executeSegment sees cudaStreamIsCapturing==Active
  // forever — decode silently no-ops in an endless capture pass.
  // `stream` is the stream every capture begins on: executeSegmentWithGpuGraph builds it from
  // the same cudaStr it stores in ctx.cudaStr, which beginCapture, tl_graphCaptureStream and
  // tl_compositeCaptureStream are all taken from (segDispatchCaptureOrDirect's only caller).
  runCaptureTeardownStep(firstError, "terminate_stream_capture", [&] {
    cudaStream_t abortStream = (stream != nullptr)
        ? *static_cast<cudaStream_t*>(stream)
        : nullptr;
    if (abortStream == nullptr) {
      auto* defaultStreamPtr = LaunchContext::defaultContext()->getCudaStream();
      if (defaultStreamPtr != nullptr) abortStream = *defaultStreamPtr;
    }
    terminateActiveStreamCapture(abortStream, "abortCapture");
  });
#if HAVE_TRITON
  // A failed validation launch may already have queued H2D reads from TLS-owned
  // pinned sources. Retire those submissions before rollback frees the sources.
  runCaptureTeardownStep(firstError, "await_argument_submissions", [&] {
    TritonGraphBackend::getInstance().awaitArgumentSubmissionsForRetirement(seg);
  });
#endif
  // Retire every merged graph this capture produced BEFORE the TLS cleanup below
  // frees the pinned host sources and releases the captured-module retains those
  // graphs bake. Handle destruction destroys the graph first, then frees the handle's
  // pinned host pointers and releases its module retains (~CudaGraphReplayHandle ->
  // freeHostPointers). A no-op for every caller outside the composite region.
  runCaptureTeardownStep(firstError, "retire_merged_handles", [&] {
    auto& sched = seg.exec.compositeReplaySchedule;
    for (auto& handle : sched.mergedReplayHandles) handle.reset();
    sched.mergedReplayHandles.clear();
    for (auto& unit : sched.units) {
      unit.mergedGroupId = -1;
      unit.isMergedLeader = false;
    }
  });
  runCaptureTeardownStep(firstError, "cleanup_capture_tls", [&] {
    cleanupCaptureTlsState(freeHostPtrs, static_cast<void*>(prevCaptureStream));
  });
  runCaptureTeardownStep(firstError, "pop_primary_ctx", [&] {
    popPrimaryCtxIfPushed(didPushCtx, captureDevice);
  });
  runCaptureTeardownStep(firstError, "restore_cublas_workspace", [&] {
    restoreCublasWorkspaceAfterCapture(stream);
  });
  runCaptureTeardownStep(firstError, "restore_slot_phases", [&] {
    if (!savedSlotPhases.empty()) {
      for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
        slots_[s].slotPhase = savedSlotPhases[s - seg.def.startSlot];  // PRIMARY restore
      }
    }
  });
  // A capture sealed by SegmentLifecycle::markCaptured (a throw between the seal and
  // commit) cannot keep compiled state: its graph pins, baked-address records and
  // segment lifecycle are only released by the rebuild cleanup below.
  const bool sealedByThisCapture = seg.exec.segPhase.isSealed();
  const bool preserveBackend = preserveCompiledBackend && !sealedByThisCapture;
  bool compiledBackendRestored = preserveBackend;
#if HAVE_TRITON
  if (preserveBackend) {
    // TLS cleanup released the failed capture's old pinned sources and module
    // handle refs. Recreate pinned arg tables and clear temporary ownership
    // marks without discarding compiled kernels or unloading their modules.
    // A rollback that throws is a failed restore: the rebuild cleanup below runs.
    compiledBackendRestored = false;
    runCaptureTeardownStep(firstError, "rollback_capture_ownership", [&] {
      compiledBackendRestored =
          TritonGraphBackend::getInstance().rollbackCaptureOwnershipForSegments({&seg});
    });
  }
#endif
  if (compiledBackendRestored) {
    // The holder handle only references the shared capture workspace. Destroy
    // graph state and reset replay identity without invalidating Triton cache.
    runCaptureTeardownStep(firstError, "preserve_compiled_backend", [&] {
      seg.exec.replayHandle.reset();
      seg.exec.resetCaptureKeys();
      seg.exec.clearGraphContentFlags("capture_abort_preserve_compiled");
      seg.exec.markArgsStale();
    });
  } else {
    runCaptureTeardownStep(firstError, "cleanup_segment_for_rebuild", [&] {
      cleanupSegmentForRebuild(seg, preserveBackend
          ? "capture_abort_restore_failed"
          : "capture_abort");
    });
    // platformCleanupSegmentForRebuild resets the lifecycle only while the sentinel
    // replay handle is still present; a segment this capture sealed must not stay
    // selectable for replay either way, and the cleanup above may have thrown first.
    runCaptureTeardownStep(firstError, "unseal_segment", [&] {
      if (seg.exec.segPhase.isSealed()) {
        DSP_DIAG(EXECUTE, "abortCapture: seg[%d-%d] was sealed by the aborted capture - "
                 "resetting its lifecycle", seg.def.startSlot, seg.def.endSlot);
        SegmentLifecycle::resetForResourceRelease(seg.exec);
      }
    });
  }
  if (firstError) std::rethrow_exception(firstError);
}

// ── Slot state save/restore helpers ───────────────────────────────────────
// Demote FROZEN→SHAPE_CACHED for warmup/capture, preserving FROZEN_CONSTANT.
static void demoteFrozenSlotStates(NativeSlot* slots, int startSlot, int endSlot,
                                   std::vector<SlotPhase>& savedPhases) {
  savedPhases.resize(endSlot - startSlot + 1);
  for (int s = startSlot; s <= endSlot; s++) {
    savedPhases[s - startSlot] = slots[s].slotPhase;  // PRIMARY save
    if (slots[s].slotPhase.isSealed() && !slots[s].slotPhase.isConstant) {
      slots[s].slotPhase.unseal();
      slots[s].slotPhase.shapeCacheValid = true;  // PRIMARY demote
    }
  }
}

static void restoreSlotStates(NativeSlot* slots, int startSlot, int endSlot,
                              const std::vector<SlotPhase>& savedPhases) {
  for (int s = startSlot; s <= endSlot; s++) {
    slots[s].slotPhase = savedPhases[s - startSlot];  // PRIMARY restore
  }
}

// ── View-capable slot promotion helper ────────────────────────────────────
static int promoteViewCapableSlotsToFrozen(NativeSlot* slots, int startSlot, int endSlot) {
  int promoted = 0;
  for (int s = startSlot; s <= endSlot; s++) {
    auto& sl = slots[s];
    if (!sl.isViewCapableOp() || sl.slotPhase.isSealed()) continue;
    sl.slotPhase.seal(false);  // PRIMARY: promote to SEALED (non-constant)
    promoted++;
  }
  return promoted;
}

static void dumpSegFinalArgmax(const GraphSegment& seg,
                               NDArray** outputSlots, int totalOutputSlots,
                               int numSlots, NativeSlot* slots,
                               cudaStream_t cudaStr,
                               const char* label, int execCount) {
  if (!DSP_DIAG_ENABLED(EXECUTE)) return;
  int finalOutputSlot = -1;
  if (seg.def.endSlot < numSlots && slots[seg.def.endSlot].wiring.numOutputs > 0) {
    finalOutputSlot = slots[seg.def.endSlot].wiring.outputSlotIndices[0];
  }
  if (finalOutputSlot < 0 || finalOutputSlot >= totalOutputSlots) {
    finalOutputSlot = dsp::firstSegmentOutputSlot(
        slots, numSlots, seg.def.startSlot, seg.def.endSlot, totalOutputSlots);
  }
  if (finalOutputSlot < 0 || finalOutputSlot >= totalOutputSlots ||
      outputSlots[finalOutputSlot] == nullptr) return;
  auto* out = outputSlots[finalOutputSlot];
  if (out->dataType() != FLOAT32 || out->lengthOf() <= 0) return;
  DSP_DIAG(EXECUTE, "%s seg[%d-%d] slot=%d len=%lld sbuf=%p execCount=%d "
           "(async path: argmax/value dump skipped)",
           label, seg.def.startSlot, seg.def.endSlot, finalOutputSlot,
           (long long)out->lengthOf(), DSP_BUF(out), execCount);
}

class ScopedCudaAllocationRequestTracking {
 public:
  ScopedCudaAllocationRequestTracking()
      : pool_(memory::CudaMemoryPool::getInstance()) {
    pool_.beginAllocationRequestTracking();
  }

  ~ScopedCudaAllocationRequestTracking() {
    if (active_) pool_.endAllocationRequestTracking();
  }

  size_t finish() {
    if (!active_) return peakBytes_;
    peakBytes_ = pool_.endAllocationRequestTracking();
    active_ = false;
    return peakBytes_;
  }

 private:
  memory::CudaMemoryPool& pool_;
  size_t peakBytes_ = 0;
  bool active_ = true;
};

static void auditCapturedKernelArguments(const sd::cuda::CudaGraphNodeInfo& node,
                                        GraphBackend* backend, int deviceId, int groupId) {
#if HAVE_TRITON
  auto* triton = dynamic_cast<TritonGraphBackend*>(backend);
  const auto abi = triton != nullptr
      ? triton->getKernelParameterAudit(node.kernelFuncPtr, deviceId)
      : TritonGraphBackend::KernelParameterAudit{};
  if (abi.count >= 0) {
    // kernelParams is not terminated. Its bounds and value types must come
    // from the actual launch ABI, never an out-of-range CUDA API probe.
    CUDA_KERNEL_NODE_PARAMS params{};
    const auto status = cuGraphKernelNodeGetParams(
        reinterpret_cast<CUgraphNode>(node.nodeHandle), &params);
    if (status != CUDA_SUCCESS) {
      DSP_DIAG(EXECUTE, "NODE_AUDIT: group=%d node[%zu] PARAM_QUERY_FAILED driverStatus=%d",
               groupId, node.nodeIndex, static_cast<int>(status));
      return;
    }
    DSP_DIAG(EXECUTE, "NODE_AUDIT: group=%d node[%zu] paramCount=%d source=launch-abi",
             groupId, node.nodeIndex, abi.count);
    if (params.kernelParams == nullptr) {
      DSP_DIAG(EXECUTE, "NODE_AUDIT: group=%d node[%zu] PARAM_VALUES_UNAVAILABLE packed=%d",
               groupId, node.nodeIndex, params.extra != nullptr ? 1 : 0);
      return;
    }
    for (int p = 0; p < abi.count && p < 4; p++) {
      if (params.kernelParams[p] == nullptr) continue;
      if (abi.pointers[p] && abi.widths[p] == sizeof(void*)) {
        void* value = nullptr;
        memcpy(&value, params.kernelParams[p], sizeof(value));
        DSP_DIAG(EXECUTE, "NODE_AUDIT: group=%d node[%zu] PARAM[%d] ptr=%p",
                 groupId, node.nodeIndex, p, value);
      } else if (!abi.pointers[p] && abi.widths[p] == sizeof(int32_t)) {
        int32_t value = 0;
        memcpy(&value, params.kernelParams[p], sizeof(value));
        DSP_DIAG(EXECUTE, "NODE_AUDIT: group=%d node[%zu] PARAM[%d] i32=%d",
                 groupId, node.nodeIndex, p, value);
      } else {
        DSP_DIAG(EXECUTE, "NODE_AUDIT: group=%d node[%zu] PARAM[%d] size=%zu (not decoded)",
                 groupId, node.nodeIndex, p, abi.widths[p]);
      }
    }
    return;
  }
#endif
  // Opaque native/vendor launches still report names and geometry. No
  // signature is guessed and no unbounded parameter array is dereferenced.
  DSP_DIAG(EXECUTE, "NODE_AUDIT: group=%d node[%zu] PARAM_METADATA_UNAVAILABLE",
           groupId, node.nodeIndex);
}

static bool instantiateAndStoreMergedCapture(
    const char* diagPrefix,
    sd::cuda::CudaGraphHandle* nativeHandle,
    std::unique_ptr<GraphReplayHandle>& handle,
    ReplaySchedule& sched,
    int mergedGroupId, int startSlot, int endSlot,
    size_t nodeCount, size_t executionHeadroomBytes,
    bool* captureHeadroomLimited, cudaStream_t cudaStr, GraphBackend* backend) {

  if (nativeHandle == nullptr || !nativeHandle->validateCaptureAudit()) {
    DSP_DIAG(COMPILE, "%s: group=%d [%d-%d] has unverified captured-output coverage",
             diagPrefix, mergedGroupId, startSlot, endSlot);
    return false;
  }

  // ── Node type breakdown ──────────────────────────────────────────────
  // Log the full graph composition so crashes are self-diagnosing.
  auto stats = nativeHandle->getStatistics();
  DSP_DIAG(EXECUTE, "%s: group=%d [%d-%d] INSTANTIATE_BEGIN nodes=%zu "
           "[kernels=%d memcpyH2D=%d memcpyD2D=%d memcpyD2H=%d "
           "memsets=%d memAllocs=%d memFrees=%d hostCb=%d events=%d empty=%d] "
           "tl_graphExecutionActive=%d "
           "tl_captureWorkspace=%p tl_cublasWorkspacePtr=%p/%zu",
           diagPrefix, mergedGroupId, startSlot, endSlot, nodeCount,
           stats.numKernels, stats.numMemcpyH2D, stats.numMemcpyD2D, stats.numMemcpyD2H,
           stats.numMemsets, stats.numMemAllocs, stats.numMemFrees,
           stats.numHostCallbacks, stats.numEvents, stats.numEmpty,
           (int)tl_graphExecutionActive,
           (void*)tl_captureWorkspace, (void*)tl_cublasWorkspacePtr, tl_cublasWorkspaceSize);

  if (stats.numMemAllocs > 0 || stats.numMemFrees > 0) {
    DSP_DIAG(MEMORY, "%s: group=%d has %d MemAlloc + %d MemFree nodes "
             "(cuBLAS internal workspace — CUDA 12+ handles these on replay)",
             diagPrefix, mergedGroupId, stats.numMemAllocs, stats.numMemFrees);
  }
  if (stats.numHostCallbacks > 0) {
    DSP_DIAG(BACKEND, "%s: WARNING — group=%d has %d host callback nodes "
             "(these are NOT replay-safe and will cause SIGSEGV on cudaGraphLaunch)",
             diagPrefix, mergedGroupId, stats.numHostCallbacks);
  }

  // ── NODE_AUDIT (diagnostic, level=full): full kernel-node manifest ──────
  // At capture admission, dump every kernel node recorded in this merged
  // graph: node index, func pointer, grid/block/sharedMem. Compared against
  // the live LAUNCH CONFIG lines (one per Triton sub-kernel) this names any
  // node whose func/config matches NO live launch — e.g. a duplicate launch
  // with a different specialization, or a live-vs-captured resolution split.
  // SND-VERIFY: runtime cudaGraphKernelNodeGetParams returns error 98
  // (invalid device function) on stream-captured DRIVER-launched kernels
  // (CUfunction from cuModuleGetFunction). Fall back to the driver API
  // cuGraphKernelNodeGetParams per node — that reads func + launch geometry
  // for every captured kernel regardless of API flavor.
  //
  // EDGE AUDIT: a stream-captured graph is a total order ONLY if every
  // consecutive pair is linked. Nodes recorded on DIFFERENT streams (DSP
  // stream vs gap stream) form parallel branches; at replay the graph may
  // execute them CONCURRENTLY where the live run serialized them — a
  // deterministic capture-vs-replay divergence surface. 45 nodes need >= 44
  // edges to be a chain; fewer edges = a fork exists.
  if (DspDiagnostics::getInstance().getLevel() >= DSP_LEVEL_FULL) {
    // ── EDGE AUDIT: count + per-edge dependency dump ──────────────────
    // A stream-captured graph is a total order ONLY if every consecutive
    // pair is linked (45 nodes => >=44 edges). Nodes recorded on DIFFERENT
    // streams (DSP stream vs gap stream) form parallel branches; at replay
    // the graph may execute them CONCURRENTLY where the live run
    // serialized them — a deterministic capture-vs-replay divergence.
    size_t numEdges = 0;
    size_t numNodesLocal = 0;
    cudaGraphGetNodes(nativeHandle->getGraph(), nullptr, &numNodesLocal);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    cudaGraphGetEdges(nativeHandle->getGraph(), nullptr, nullptr, nullptr, &numEdges);
    std::vector<cudaGraphNode_t> edgeFrom(numEdges), edgeTo(numEdges);
    if (numEdges > 0)
      cudaGraphGetEdges(nativeHandle->getGraph(), edgeFrom.data(), edgeTo.data(),
                        nullptr, &numEdges);
#else
    cudaGraphGetEdges(nativeHandle->getGraph(), nullptr, nullptr, &numEdges);
    std::vector<cudaGraphNode_t> edgeFrom(numEdges), edgeTo(numEdges);
    if (numEdges > 0)
      cudaGraphGetEdges(nativeHandle->getGraph(), edgeFrom.data(), edgeTo.data(), &numEdges);
#endif
    DSP_DIAG(EXECUTE, "EDGE_AUDIT: group=%d nodes=%zu edges=%zu (chain requires >=%zu)",
             mergedGroupId, numNodesLocal, numEdges,
             numNodesLocal > 0 ? numNodesLocal - 1 : 0);
    const auto nodeInfos = nativeHandle->getDetailedNodeInfo();
    {
      std::unordered_map<void*, size_t> handleToIdx;
      for (const auto& ni : nodeInfos) handleToIdx[(void*)ni.nodeHandle] = ni.nodeIndex;
      std::vector<int> fanIn(nodeInfos.size(), 0), fanOut(nodeInfos.size(), 0);
      for (size_t e = 0; e < edgeFrom.size(); e++) {
        auto fi = handleToIdx.find((void*)edgeFrom[e]);
        auto ti = handleToIdx.find((void*)edgeTo[e]);
        size_t fromIdx = fi != handleToIdx.end() ? fi->second : SIZE_MAX;
        size_t toIdx = ti != handleToIdx.end() ? ti->second : SIZE_MAX;
        if (fromIdx != SIZE_MAX && toIdx != SIZE_MAX) {
          if (fromIdx < fanOut.size()) fanOut[fromIdx]++;
          if (toIdx < fanIn.size()) fanIn[toIdx]++;
        }
        DSP_DIAG(EXECUTE, "EDGE_AUDIT: group=%d edge[%zu] node[%zu] -> node[%zu]",
                 mergedGroupId, e, fromIdx, toIdx);
      }
      for (const auto& ni : nodeInfos) {
        if (ni.nodeIndex < fanIn.size() && (fanIn[ni.nodeIndex] > 1 || fanOut[ni.nodeIndex] > 1)) {
          DSP_DIAG(EXECUTE,
                   "EDGE_AUDIT: group=%d node[%zu] FORK/JOIN fanIn=%d fanOut=%d — "
                   "parallel branch in replayed graph",
                   mergedGroupId, ni.nodeIndex, fanIn[ni.nodeIndex],
                   fanOut[ni.nodeIndex]);
        }
      }
    }
    // ── per-node KERNEL/MEMCPY manifest ──
    for (const auto& ni : nodeInfos) {
      if (ni.type == cudaGraphNodeTypeKernel) {
        DSP_DIAG(EXECUTE,
                 "NODE_AUDIT: group=%d node[%zu] KERNEL(driver) func=%p grid=%ux%ux%u block=%ux%ux%u "
                 "sharedMem=%u name='%s'",
                 mergedGroupId, ni.nodeIndex, ni.kernelFuncPtr,
                 ni.gridX, ni.gridY, ni.gridZ,
                 ni.blockX, ni.blockY, ni.blockZ,
                 ni.sharedMemBytes, ni.kernelName.c_str());
        auditCapturedKernelArguments(ni, backend, nativeHandle->getDeviceId(), mergedGroupId);
      } else if (ni.type == cudaGraphNodeTypeMemcpy) {
        // H2D dst addresses map each arg-table node to its owning
        // CompiledKernel; a dst matching NO sub-kernel's argTableDevice
        // (or a duplicated dst) exposes the extra launch pair.
        DSP_DIAG(EXECUTE,
                 "NODE_AUDIT: group=%d node[%zu] MEMCPY %s %zu bytes src=%p dst=%p",
                 mergedGroupId, ni.nodeIndex, ni.memcpyKind.c_str(),
                 ni.memcpyBytes, ni.memcpySrcPtr, ni.memcpyDstPtr);
      }
    }
  }

  // ── Copyback-membership audit (capture-admission assertion) ─────────────
  // A TritonGraphBackend alias-scratch copyback (cudaMemcpyAsync temp→orig)
  // enqueued while the stream is capturing is only replay-correct if the
  // owning merged graph actually recorded it. Immutable alias metadata
  // (aliasBindingsCaptured) does NOT prove the copyback node exists in this
  // graph. Correlate every sealed sub-kernel with captured alias bindings
  // inside this group's slot range against the graph's per-slot capture
  // audit: a kernel node for the sub-kernel range must have been recorded
  // AFTER alias bindings were sealed (nodesBefore ≥ 21 ⇔ after the 21 Triton
  // sub-kernels), proving the copyback enqueue is inside the recorded span.
  // Diagnostic-only in this patch: reports COVERAGE_OK / UNPROVEN (does not
  // fail capture) so the failing prepared-binding scenario can be
  // characterized before any production behavior change.
  {
    const bool hasAudit = nativeHandle->hasCaptureAudit() &&
                          nativeHandle->getCaptureAudit().size() >= 2;
    if (hasAudit) {
      const auto& audit = nativeHandle->getCaptureAudit();
      bool anyAliasSubKernelInRange = false;
      for (const auto& entry : audit) {
        if (entry.slotIndex < startSlot || entry.slotIndex > endSlot) continue;
        if (entry.nodesContributed > 0) { anyAliasSubKernelInRange = true; break; }
      }
      if (anyAliasSubKernelInRange && stats.numKernels >= 1) {
        // Locate the LAST kernel-node-audit entry in range: it is the
        // recording boundary for the final captured producer (and, when
        // present, its copyback enqueue). Entries after it with zero
        // contributed nodes are host-only slots.
        size_t lastKernelNodesBefore = 0;
        int lastKernelSlot = -1;
        for (const auto& entry : audit) {
          if (entry.slotIndex < startSlot || entry.slotIndex > endSlot) continue;
          if (entry.nodesContributed > 0) {
            lastKernelNodesBefore = entry.nodesBefore;
            lastKernelSlot = entry.slotIndex;
          }
        }
        DSP_DIAG(EXECUTE,
                 "%s: ALIAS_COPYBACK_COVERAGE group=%d [%d-%d] "
                 "lastKernelSlot=%d lastKernelNodesBefore=%zu kernels=%d "
                 "memcpyD2D=%d memcpysTotal=%d — membership prologue recorded "
                 "(sm-kernel copyback ⇒ kernel node; CE copyback ⇒ memcpy node)",
                 diagPrefix, mergedGroupId, startSlot, endSlot,
                 lastKernelSlot, lastKernelNodesBefore,
                 stats.numKernels, stats.numMemcpyD2D,
                 stats.numMemcpyH2D + stats.numMemcpyD2D + stats.numMemcpyD2H);
      } else {
        DSP_DIAG(EXECUTE,
                 "%s: ALIAS_COPYBACK_COVERAGE group=%d [%d-%d] — no aliased "
                 "sub-kernel in range (nothing to audit)",
                 diagPrefix, mergedGroupId, startSlot, endSlot);
      }
    } else {
      DSP_DIAG(EXECUTE,
               "%s: ALIAS_COPYBACK_COVERAGE group=%d [%d-%d] — capture audit "
               "absent (<2 entries) for this handle; membership UNPROVEN by "
               "audit (fall back to node-stat arithmetic in analysis)",
               diagPrefix, mergedGroupId, startSlot, endSlot);
    }
  }

  // ── Pre-instantiate: verify stream is NOT still capturing ────────────
  {
    cudaStreamCaptureStatus capStat = cudaStreamCaptureStatusNone;
    cudaError_t capErr = cudaStreamGetCaptureInfo_v2(cudaStr, &capStat, nullptr, nullptr, nullptr, nullptr);
    if (capErr != cudaSuccess || capStat != cudaStreamCaptureStatusNone) {
      DSP_DIAG(EXECUTE, "%s: group=%d ABORT — stream %p still in capture mode "
               "(capStat=%d capErr=%d). Cannot instantiate.",
               diagPrefix, mergedGroupId, (void*)cudaStr, (int)capStat, (int)capErr);
      if (capErr != cudaSuccess) DebugHelper::clearExpectedCudaError(capErr, "pre-instantiate capture-status check failed");
      return false;
    }
  }

  // ── Clear any sticky CUDA error before instantiate ───────────────────
  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
      "cuda_graph_instantiate: pending CUDA error before instantiate");

  // ── Pre-instantiation memory gate ──────────────────────────────────────
  // Each cudaGraphExec_t instantiation reserves GPU memory for graph metadata,
  // kernel arguments, and dependency tables. Preserve the largest allocation
  // observed during the real pre-capture execution in addition to metadata
  // safety. Otherwise capture can succeed while leaving too little memory for
  // the same compiled segment to execute on the next prompt.
  // Shared capture-headroom contract; this path additionally keeps the warmup
  // execution peak and per-node instantiation tables free. No pool reclaim here:
  // the gates run between endCapture and instantiate/store.
  const size_t perNodeBytes = nodeCount * 4096ULL;
  const size_t captureOnlyBytes = executionHeadroomBytes <= SIZE_MAX - perNodeBytes
      ? executionHeadroomBytes + perNodeBytes : SIZE_MAX;
  {
    const CudaGraphCaptureHeadroom headroom = admitCudaGraphCaptureHeadroom(
        diagPrefix, startSlot, endSlot, captureOnlyBytes, false);
    if (!headroom.admitted) {
      if (captureHeadroomLimited != nullptr) *captureHeadroomLimited = true;
      DSP_DIAG(MEMORY, "%s: group=%d PRE-INSTANTIATE HEADROOM GATE: gpuFree=%zuMB < required=%zuMB "
               "(nodes=%zu, metadata=%zuMB, warmupPeak=%zuMB). Preserving compiled backend.",
               diagPrefix, mergedGroupId, headroom.gpuFree / (1024*1024),
               headroom.requiredBytes / (1024*1024), nodeCount,
               headroom.safetyBytes / (1024*1024), executionHeadroomBytes / (1024*1024));
      return false;
    }
  }

  bool instOk = nativeHandle->instantiate();
  if (instOk) {
    nativeHandle->upload(cudaStr);
  }
  if (!instOk) {
    // instantiate() clears the sticky error and destroys the rejected graph.
    // Its saved result, not cudaGetLastError(), is the authoritative cause.
    const auto instErr = static_cast<cudaError_t>(nativeHandle->getLastInstantiateError());
    if (instErr == cudaErrorMemoryAllocation && captureHeadroomLimited != nullptr)
      *captureHeadroomLimited = true;
    DSP_DIAG(COMPILE, "%s: group=%d instantiate FAILED — instantiateError=%d (%s) "
             "wasOom=%d nodes=%zu",
             diagPrefix, mergedGroupId, (int)instErr, cudaGetErrorString(instErr),
             nativeHandle->wasLastInstantiateOom() ? 1 : 0, nodeCount);
    return false;
  }

  // Instantiation itself can consume enough memory to cross the threshold,
  // including on the final merged group where no later pre-gate would run.
  {
    const CudaGraphCaptureHeadroom headroom = admitCudaGraphCaptureHeadroom(
        diagPrefix, startSlot, endSlot, captureOnlyBytes, false);
    if (!headroom.admitted) {
      if (captureHeadroomLimited != nullptr) *captureHeadroomLimited = true;
      DSP_DIAG(MEMORY, "%s: group=%d POST-INSTANTIATE HEADROOM GATE: gpuFree=%zuMB < required=%zuMB "
               "(metadata=%zuMB, warmupPeak=%zuMB). Discarding capture, retaining compilation.",
               diagPrefix, mergedGroupId, headroom.gpuFree / (1024*1024),
               headroom.requiredBytes / (1024*1024), headroom.safetyBytes / (1024*1024),
               executionHeadroomBytes / (1024*1024));
      return false;
    }
  }

  // Node autopsy: print every node's identity — for MEMCPY nodes the BAKED
  // src/dst addresses. A replay that SIGSEGVs inside cudaGraphLaunch means one
  // of these baked resources died; the src address names its allocator.
  // SND-VERIFY: 16-node cap raised to 128 so merged LLM decode groups (45+
  // nodes) get the same autopsy; the driver-API KERNEL branch below is the
  // only path that reads CUfunction/launch geometry for stream-captured
  // Triton nodes (runtime GetParams returns cudaErrorInvalidDeviceFunction
  // on driver-launched kernels).
  if (DSP_DIAG_ENABLED(EXECUTE) && nativeHandle->getGraph() != nullptr) {
    size_t nNodes = 0;
    cudaGraphGetNodes(nativeHandle->getGraph(), nullptr, &nNodes);
    if (nNodes > 0 && nNodes <= 128) {
      std::vector<cudaGraphNode_t> nodes(nNodes);
      cudaGraphGetNodes(nativeHandle->getGraph(), nodes.data(), &nNodes);
      for (size_t ni = 0; ni < nNodes; ni++) {
        cudaGraphNodeType nt;
        cudaGraphNodeGetType(nodes[ni], &nt);
        if (nt == cudaGraphNodeTypeMemcpy) {
          cudaMemcpy3DParms mp; memset(&mp, 0, sizeof(mp));
          if (cudaGraphMemcpyNodeGetParams(nodes[ni], &mp) == cudaSuccess) {
            DSP_DIAG(EXECUTE, "%s: group=%d NODE[%zu] MEMCPY kind=%d bytes=%zu srcHost=%p srcDev=%p dstDev=%p",
                     diagPrefix, mergedGroupId, ni, (int)mp.kind,
                     mp.extent.width, mp.srcPtr.ptr, (void*)nullptr, mp.dstPtr.ptr);
          }
        } else if (nt == cudaGraphNodeTypeKernel) {
          // Driver-API read: runtime cudaGraphKernelNodeGetParams fails on nodes
          // captured from cuLaunchKernel (Triton/NVRTC kernels). CUfunction +
          // owning CUmodule identify exactly which module a later unload kills
          // (CUDA 98 invalid device function at replay).
          CUDA_KERNEL_NODE_PARAMS dkp; memset(&dkp, 0, sizeof(dkp));
          if (cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(nodes[ni]), &dkp) == CUDA_SUCCESS) {
            CUmodule ownerMod = nullptr;
            if (dkp.func != nullptr) cuFuncGetModule(&ownerMod, dkp.func);
            DSP_DIAG(EXECUTE, "%s: group=%d NODE[%zu] KERNEL(driver) func=%p module=%p gridX=%u",
                     diagPrefix, mergedGroupId, ni, (void*)dkp.func, (void*)ownerMod, dkp.gridDimX);
          } else {
            cudaKernelNodeParams kp; memset(&kp, 0, sizeof(kp));
            if (cudaGraphKernelNodeGetParams(nodes[ni], &kp) == cudaSuccess) {
              DSP_DIAG(EXECUTE, "%s: group=%d NODE[%zu] KERNEL func=%p params=%p gridX=%u",
                       diagPrefix, mergedGroupId, ni, kp.func, (void*)kp.kernelParams, kp.gridDim.x);
            }
          }
        } else {
          DSP_DIAG(EXECUTE, "%s: group=%d NODE[%zu] type=%d", diagPrefix, mergedGroupId, ni, (int)nt);
        }
      }
    }
  }

  // The pre-capture SBS warmup has already executed the complete segment and
  // produced its visible output. Launching each captured island here would run
  // it outside the composite gap/group schedule and mutate live intermediates
  // before later islands are captured. Store the executable without launching;
  // the completed composite replays it after argument refresh in schedule order.
  DSP_DIAG(EXECUTE, "%s: group=%d [%d-%d] INSTANTIATE_COMPLETE nodes=%zu graphExec=%p "
           "(first launch deferred to schedule-ordered composite replay)",
           diagPrefix, mergedGroupId, startSlot, endSlot, nodeCount,
           (void*)nativeHandle->getGraphExec());
  sched.mergedReplayHandles.push_back(std::move(handle));
  return true;
}

// Default capture workspace sizes (configurable via env vars)
static size_t TRITON_CAPTURE_HOST_WORKSPACE_SIZE = []() -> size_t {
  size_t mb = static_cast<size_t>(Environment::getInstance().dsp().captureHostWorkspaceMb());
  return mb * 1024ULL * 1024ULL;
}();

// Capture workspace size for Triton graph capture (default 512MB).
// Configurable via ND4J_DSP_CAPTURE_WORKSPACE_MB env var or Java property nd4j.dsp.captureWorkspaceMb.
// Read dynamically so Java-side property changes (e.g., in tests) take effect.
static inline size_t tritonCaptureWorkspaceSize() {
  size_t mb = static_cast<size_t>(Environment::getInstance().dsp().captureWorkspaceMb());
  return mb * 1024ULL * 1024ULL;
}

// Status enum string helper — delegates to shared dsp::dspStatusName in DspPhaseUtils.h.
static inline const char* statusName_gpu(Status status) {
  return dsp::dspStatusName(status);
}

static Status setGpuBackendFailureDetail(GraphSegment& seg, const std::string& detail) {
  auto* errorRef = LaunchContext::defaultContext()->errorReference();
  const char* existing = errorRef->errorMessage();
  if (existing == nullptr || existing[0] == '\0') {
    std::string message = detail + " [GPU graph segment " +
                          std::to_string(seg.def.startSlot) + "-" +
                          std::to_string(seg.def.endSlot) + "]";
    errorRef->setErrorMessage(message);
  }
  errorRef->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
  return Status::KERNEL_FAILURE;
}

// Capture validity is a correctness check, not a logging feature. The historical
// DSP_CAPTURE_PROBE macro skips cudaStreamGetCaptureInfo_v2 entirely when GRAPH_REPLAY
// diagnostics are disabled, which makes capture failure attribution depend on logging
// configuration. Probe unconditionally during the one-time capture path; only event
// emission remains diagnostic-gated.
static bool probeCaptureStatusAlways(cudaStream_t stream, int slot, const char* tag,
                                     const char* op, std::string* failureDetail = nullptr) {
  if (!tl_graphExecutionActive) return false;
  cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
  cudaError_t captureError = cudaStreamGetCaptureInfo_v2(
      stream, &captureStatus, nullptr, nullptr, nullptr, nullptr);
  if (captureError == cudaSuccess && captureStatus != cudaStreamCaptureStatusInvalidated) {
    return false;
  }

  const char* safeTag = tag != nullptr ? tag : "?";
  const char* safeOp = op != nullptr ? op : "?";
  if (failureDetail != nullptr && failureDetail->empty()) {
    *failureDetail = "capture invalidated at " + std::string(safeTag) +
                     " slot=" + std::to_string(slot) + " op=" + safeOp +
                     " captureError=" + std::to_string(static_cast<int>(captureError)) +
                     " captureStatus=" + std::to_string(static_cast<int>(captureStatus));
  }
  if (DSP_DIAG_ENABLED(GRAPH_REPLAY)) {
    DSP_DIAG_SLOT(GRAPH_REPLAY, slot,
                  "CAPTURE_INVALIDATED: slot=%d tag=%s op=%s capErr=%d capStat=%d",
                  slot, safeTag, safeOp, static_cast<int>(captureError),
                  static_cast<int>(captureStatus));
  }
  if (captureError != cudaSuccess) DebugHelper::clearExpectedCudaError(captureError, "CAPTURE_INVALIDATED: pending capture error");
  return true;
}

// Combined capture validity probe + node-count query: retrieves captureStatus and capGraph
// in a single cudaStreamGetCaptureInfo_v2 call instead of separate probe + getNumNodes calls.
static bool probeCaptureAndGetNodes(cudaStream_t stream, int slot, const char* tag,
                                    const char* op, size_t* outNodes,
                                    std::string* failureDetail = nullptr) {
  if (!tl_graphExecutionActive) return false;
  cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
  cudaGraph_t capGraph = nullptr;
  unsigned long long captureId = 0;
  cudaError_t captureError = cudaStreamGetCaptureInfo_v2(
      stream, &captureStatus, &captureId, &capGraph, nullptr, nullptr);
  if (captureError == cudaSuccess && captureStatus != cudaStreamCaptureStatusInvalidated) {
    if (outNodes != nullptr) {
      if (captureStatus == cudaStreamCaptureStatusActive && capGraph != nullptr) {
        size_t numNodes = 0;
        cudaError_t nErr = cudaGraphGetNodes(capGraph, nullptr, &numNodes);
        if (nErr == cudaSuccess) {
          *outNodes = numNodes;
        } else {
          DebugHelper::clearExpectedCudaError(nErr, "probeCaptureAndGetNodes: cudaGraphGetNodes failed");
        }
      }
    }
    return false;
  }

  const char* safeTag = tag != nullptr ? tag : "?";
  const char* safeOp = op != nullptr ? op : "?";
  if (failureDetail != nullptr && failureDetail->empty()) {
    *failureDetail = "capture invalidated at " + std::string(safeTag) +
                     " slot=" + std::to_string(slot) + " op=" + safeOp +
                     " captureError=" + std::to_string(static_cast<int>(captureError)) +
                     " captureStatus=" + std::to_string(static_cast<int>(captureStatus));
  }
  if (DSP_DIAG_ENABLED(GRAPH_REPLAY)) {
    DSP_DIAG_SLOT(GRAPH_REPLAY, slot,
                  "CAPTURE_INVALIDATED: slot=%d tag=%s op=%s capErr=%d capStat=%d",
                  slot, safeTag, safeOp, static_cast<int>(captureError),
                  static_cast<int>(captureStatus));
  }
  if (captureError != cudaSuccess) DebugHelper::clearExpectedCudaError(captureError, "CAPTURE_INVALIDATED: pending capture error");
  return true;
}

// Snapshot existing addresses without synchronizing, allocating, or migrating
// arrays belonging to other devices. Preserve the view's byte offset.
static void extractDeviceAddrs(NDArray** arrays, int count, std::vector<void*>& out) {
  out.resize(count);
  for (int i = 0; i < count; i++) {
    NDArray* arr = arrays != nullptr ? arrays[i] : nullptr;
    auto* db = arr != nullptr ? arr->dataBuffer() : nullptr;
    void* base = db != nullptr && db->isValid() ? db->special() : nullptr;
    out[i] = base != nullptr
        ? static_cast<int8_t*>(base) + arr->offset() * arr->sizeOfT() : nullptr;
  }
}

// ── Address snapshot helpers ──────────────────────────────────────────────
// Thread-local vectors for snapshot storage to avoid repeated allocation.
static thread_local std::vector<void*> tl_snapshotOutputAddrs;
static thread_local std::vector<void*> tl_snapshotExtAddrs;

// ── Merged capture context flag ──────────────────────────────────────────
// When true, the tritonOrderedRangeGuard should NOT skip gap ops during
// capture. Merged capture records both islands AND their intervening gaps
// into a single CUDA graph. Gap ops within an island that are called via
// orderedRangeExecutor during merged capture MUST execute on the capture
// stream so their kernels are recorded. Without this flag, the guard
// unconditionally skips gaps when streamIsCapturing=true, which is only
// correct for per-island capture (where gaps are replayed fresh each step).
static thread_local bool tl_mergedCaptureActive = false;
// During merged capture, gap ops in the orderedRangeExecutor must use staging
// buffer externals (plan-owned stable addresses) instead of the original Java-
// side external arrays. This pointer is set before capture begins and cleared
// after. When non-null, the orderedRangeExecutor uses this instead of the
// captured externalArrays.
static thread_local NDArray** tl_mergedCaptureExternals = nullptr;

// ── Merged-capture TLS transitions ────────────────────────────────────────
// Every write to the merged-capture TLS cluster (tl_mergedCaptureActive,
// tl_mergedCaptureExternals, tl_islandSlotMin/Max) goes through these helpers
// so each transition is DSP_DIAG-logged and no call site can forget a field.
// The enter/exit pair brackets one merged capture group; the island filter
// has its own set/expand transitions because the leader sets it hard while
// gaps and extending islands only widen it.
static void enterMergedCaptureTls(NDArray** stagingExternals, const char* site) {
  tl_mergedCaptureActive = true;
  tl_mergedCaptureExternals = stagingExternals;
  DSP_DIAG(EXECUTE, "MERGED_CAPTURE_TLS_ENTER(%s): externals=%p",
           site, (void*)stagingExternals);
}
static void exitMergedCaptureTls(const char* site) {
  DSP_DIAG(EXECUTE, "MERGED_CAPTURE_TLS_EXIT(%s): wasActive=%d island=[%d,%d]",
           site, (int)tl_mergedCaptureActive, tl_islandSlotMin, tl_islandSlotMax);
  tl_mergedCaptureActive = false;
  tl_mergedCaptureExternals = nullptr;
  tl_islandSlotMin = INT_MAX;
  tl_islandSlotMax = INT_MIN;
}
// RAII owner of the merged-capture cluster (tl_mergedCaptureActive/Externals + the island range). A composite
// capture region that unwinds by exception otherwise leaves the cluster set: the plan-teardown wipe that used
// to reset it is deleted (INC-79a345ba443c). exitMergedCaptureTls is idempotent, so the explicit exits stay.
struct MergedCaptureTlsGuard {
  ~MergedCaptureTlsGuard() {
    if (tl_mergedCaptureActive || tl_islandSlotMin <= tl_islandSlotMax) {
      exitMergedCaptureTls("scope_unwind");
    }
  }
};
static void setIslandFilterTls(int startSlot, int endSlot, const char* site) {
  tl_islandSlotMin = startSlot;
  tl_islandSlotMax = endSlot;
  DSP_DIAG(EXECUTE, "ISLAND_FILTER_SET(%s): [%d,%d]", site, startSlot, endSlot);
}
static void expandIslandFilterTls(int startSlot, int endSlot, const char* site) {
  if (startSlot < tl_islandSlotMin) tl_islandSlotMin = startSlot;
  if (endSlot > tl_islandSlotMax) tl_islandSlotMax = endSlot;
  DSP_DIAG(EXECUTE, "ISLAND_FILTER_EXPAND(%s): +[%d,%d] -> [%d,%d]",
           site, startSlot, endSlot, tl_islandSlotMin, tl_islandSlotMax);
}

// ── Capture-workspace TLS binding ─────────────────────────────────────────
// Binds the bump-allocator TLS to a replay handle's device workspace before
// capture. All three fields move together — a partial bind leaves the bump
// allocator carving from a stale workspace (capture-time UAF class).
static void bindCaptureWorkspaceTls(GraphReplayHandle* handle, const char* site) {
  tl_captureWorkspace = handle->getWorkspacePtr();
  tl_captureWorkspaceSize = handle->getWorkspaceBytes();
  tl_captureWorkspaceOffset = 0;
  DSP_DIAG(MEMORY, "CAPTURE_WS_BIND(%s): ws=%p size=%zu offset=0",
           site, (void*)tl_captureWorkspace, tl_captureWorkspaceSize);
}
// Rewind the bump allocator to the start of the bound workspace (recapture
// after a failed first capture — the failure may have bumped the offset).
static void rewindCaptureWorkspaceTls(const char* site) {
  DSP_DIAG(MEMORY, "CAPTURE_WS_REWIND(%s): ws=%p size=%zu offset %zu -> 0",
           site, (void*)tl_captureWorkspace, tl_captureWorkspaceSize,
           tl_captureWorkspaceOffset);
  tl_captureWorkspaceOffset = 0;
}

// ── Capture-scoped cache clears ───────────────────────────────────────────
// The pointer-table upload cache is scoped to ONE captured graph: a later
// graph reusing a cached table address would skip recording its own H2D fill
// node. The pinned-host-ptr list tracks capture workspaces whose ownership
// transfers to the stored replay handle on success. Fresh capture scopes
// clear both; merged-group leaders clear ONLY the replicate cache (pinned
// workspace ownership spans the whole composite scope).
static void clearCaptureReplicateCacheTls(const char* site) {
  DSP_DIAG(MEMORY, "CAPTURE_REPLICATE_CACHE_CLEAR(%s): %zu entries",
           site, tl_captureReplicateCache.size());
  tl_captureReplicateCache.clear();
}
static void clearCaptureScopedCachesTls(const char* site) {
  DSP_DIAG(MEMORY, "CAPTURE_SCOPED_CACHES_CLEAR(%s): hostPtrs=%zu replicate=%zu",
           site, tl_capturedHostPtrs.size(), tl_captureReplicateCache.size());
  tl_capturedHostPtrs.clear();
  tl_captureReplicateCache.clear();
}

static void snapshotAddrs(NDArray** outputSlots, int totalOutputSlots,
                          NDArray** externalArrays, int numExt,
                          const char* label) {
  if (!DSP_DIAG_ENABLED(MEMORY)) return;
  extractDeviceAddrs(outputSlots, totalOutputSlots, tl_snapshotOutputAddrs);
  extractDeviceAddrs(externalArrays, numExt, tl_snapshotExtAddrs);
  DSP_DIAG(MEMORY, "ADDR_SNAPSHOT(%s): %d output + %d ext addrs captured",
           label, totalOutputSlots, numExt);
}

static void snapshotSlotOutputBuffers(const NativeSlot& slot, NDArray** outputSlots, int totalOutputSlots,
                                      void** outputBufs, int maxOutputs) {
  std::memset(outputBufs, 0, sizeof(void*) * maxOutputs);
  int numOutputs = slot.wiring.numOutputs < maxOutputs ? slot.wiring.numOutputs : maxOutputs;
  for (int i = 0; i < numOutputs; i++) {
    int outSi = slot.wiring.outputSlotIndices[i];
    if (outSi < 0 || outSi >= totalOutputSlots) continue;
    NDArray* outArr = outputSlots[outSi];
    // Always-on pointer tracking, not a diagnostic: keeps specialBuffer()'s
    // residency behaviour (INC-a446361bea71 open question).
    outputBufs[i] = outArr != nullptr ? outArr->specialBuffer() : nullptr;
  }
}

static bool slotOutputBuffersChanged(const NativeSlot& slot, NDArray** outputSlots, int totalOutputSlots,
                                     void** outputBufsBefore, int maxOutputs) {
  int numOutputs = slot.wiring.numOutputs < maxOutputs ? slot.wiring.numOutputs : maxOutputs;
  for (int i = 0; i < numOutputs; i++) {
    int outSi = slot.wiring.outputSlotIndices[i];
    if (outSi < 0 || outSi >= totalOutputSlots) continue;
    NDArray* outArr = outputSlots[outSi];
    // Always-on pointer tracking, not a diagnostic: keeps specialBuffer()'s
    // residency behaviour (INC-a446361bea71 open question).
    void* currentBuf = outArr != nullptr ? outArr->specialBuffer() : nullptr;
    if (currentBuf != outputBufsBefore[i]) {
      return true;
    }
  }
  return false;
}

static void dumpGpuContextState(int failedDeviceId, const char* errorType) {
  // 1. Check for pre-existing CUDA error (downstream error detection)
  cudaError_t preExisting = cudaPeekAtLastError();
  if (preExisting != cudaSuccess) {
    DSP_DIAG(MEMORY, "%s: PRE-EXISTING CUDA ERROR on device %d: %d (%s) — "
                     "this may be a downstream error from a previous operation",
             errorType, failedDeviceId,
             static_cast<int>(preExisting), cudaGetErrorString(preExisting));
  }

  // 2. Failed device: full detail
  {
    cudaDeviceProp props;
    cudaGetDeviceProperties(&props, failedDeviceId);
    size_t gpuFree = 0, gpuTotal = 0;
    cudaSetDevice(failedDeviceId);
    cudaMemGetInfo(&gpuFree, &gpuTotal);
    DSP_DIAG(MEMORY, "%s: device %d '%s' (cc=%d.%d): free=%zuMB total=%zuMB used=%zuMB "
                     "multiProcessorCount=%d",
             errorType, failedDeviceId, props.name,
             props.major, props.minor,
             gpuFree / (1024*1024), gpuTotal / (1024*1024),
             (gpuTotal - gpuFree) / (1024*1024),
             props.multiProcessorCount);
  }

  // 3. Other devices: one-line summary each
  int deviceCount = 0;
  cudaGetDeviceCount(&deviceCount);
  for (int d = 0; d < deviceCount; d++) {
    if (d == failedDeviceId) continue;
    cudaSetDevice(d);
    size_t otherFree = 0, otherTotal = 0;
    cudaMemGetInfo(&otherFree, &otherTotal);
    cudaError_t otherErr = cudaPeekAtLastError();
    DSP_DIAG(MEMORY, "%s: device %d: free=%zuMB total=%zuMB%s",
             errorType, d, otherFree / (1024*1024), otherTotal / (1024*1024),
             otherErr != cudaSuccess ?
             (std::string(" CUDA_ERROR=") + cudaGetErrorString(otherErr)).c_str() : "");
  }

  // 4. Restore original device
  cudaSetDevice(failedDeviceId);

  // 5. Report graph execution active state
  DSP_DIAG(MEMORY, "%s: tl_graphExecutionActive=%d",
           errorType, tl_graphExecutionActive ? 1 : 0);
}


static Status reportOomError(GraphSegment& seg, const char* phase,
                             size_t requestedBytes, int deviceId,
                             size_t slotOwnedBytes, size_t planOwnedArrays,
                             size_t captureWorkspaceBytes,
                             size_t cublasWorkspaceBytes) {
  dumpGpuContextState(deviceId, "OOM");
  size_t gpuFree = 0, gpuTotal = 0;
  cudaMemGetInfo(&gpuFree, &gpuTotal);
  size_t poolUsed = 0, poolReserved = 0;
  memory::CudaMemoryPool::getInstance().getStats(deviceId, poolUsed, poolReserved);
  auto& dsp = sd::Environment::getInstance().dsp();

  // Include allocator, plan ownership, and cache policy in the thrown error so
  // OOM diagnosis does not depend on an external profiler or a second run.
  char oomMsg[2048];
  std::snprintf(oomMsg, sizeof(oomMsg),
      "DSP OOM in seg[%d-%d] during '%s' on device %d: "
      "requested=%zuMB gpuFree=%zuMB gpuTotal=%zuMB gpuUsed=%zuMB "
      "poolUsed=%zuMB poolReserved=%zuMB poolReclaimable=%zuMB "
      "planOwnedArrays=%zu slotOwnedBytes=%zuMB captureWorkspace=%zuMB "
      "cublasWorkspace=%zuMB executionCount=%d planCacheMaxPlans=%d "
      "planCacheBudgetFraction=%.4f configuredCaptureWorkspace=%zuMB.",
      seg.def.startSlot, seg.def.endSlot, phase, deviceId,
      requestedBytes / (1024*1024), gpuFree / (1024*1024),
      gpuTotal / (1024*1024), (gpuTotal - gpuFree) / (1024*1024),
      poolUsed / (1024*1024), poolReserved / (1024*1024),
      poolReserved > poolUsed ? (poolReserved - poolUsed) / (1024*1024) : 0,
      planOwnedArrays, slotOwnedBytes / (1024*1024),
      captureWorkspaceBytes / (1024*1024),
      cublasWorkspaceBytes / (1024*1024),
      seg.exec.executionCount, dsp.planCacheMaxPlans(),
      dsp.planCacheBudgetFraction(),
      tritonCaptureWorkspaceSize() / (1024*1024));
  DSP_DIAG(MEMORY, "%s", oomMsg);
  SegmentLifecycle::markFailed(seg.exec, "oom", seg.def.startSlot, seg.def.endSlot);
  // Throw instead of silently returning KERNEL_FAILURE — OOM must produce a stack trace.
  THROW_EXCEPTION(oomMsg);
  return Status::KERNEL_FAILURE;  // unreachable, but satisfies return type
}

static Status reportCaptureError(NativeDynamicShapePlan* plan, GraphSegment& seg,
                                 const char* step,
                                 cudaError_t cudaErr, int deviceId) {
  dumpGpuContextState(deviceId, "CAPTURE");
  size_t gpuFree = 0, gpuTotal = 0;
  cudaMemGetInfo(&gpuFree, &gpuTotal);
  char captureMsg[1024];
  std::snprintf(captureMsg, sizeof(captureMsg),
      "CAPTURE ERROR in seg[%d-%d] at step '%s' on device %d: "
      "cudaError=%d (%s) gpuFree=%zuMB gpuTotal=%zuMB "
      "executionCount=%d numOps=%d compiledBy='%s'",
      seg.def.startSlot, seg.def.endSlot, step, deviceId,
      static_cast<int>(cudaErr), cudaGetErrorString(cudaErr),
      gpuFree / (1024*1024), gpuTotal / (1024*1024),
      seg.exec.executionCount, seg.def.endSlot - seg.def.startSlot + 1,
      seg.exec.compiledByBackend.c_str());
  DSP_DIAG(EXECUTE, "%s", captureMsg);
  auto* errorRef = LaunchContext::defaultContext()->errorReference();
  errorRef->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
  errorRef->setErrorMessage(captureMsg);
  // Capture errors are recoverable — reset segment for retry via lifecycle.
  // The CUDA context is NOT poisoned after endCapture + clearing the sticky
  // error already recorded above as captureMsg/errorRef.
  DebugHelper::clearExpectedCudaError(cudaErr, "reportCaptureError: capture failure");
  SegmentLifecycle::markCaptureErrorRetry(plan, seg, step);
  return Status::KERNEL_FAILURE;
}

static Status reportReplayError(GraphSegment& seg, const char* step,
                                cudaError_t cudaErr, int deviceId) {
  dumpGpuContextState(deviceId, "REPLAY");
  size_t gpuFree = 0, gpuTotal = 0;
  cudaMemGetInfo(&gpuFree, &gpuTotal);
  char replayMsg[1024];
  std::snprintf(replayMsg, sizeof(replayMsg),
      "REPLAY ERROR in seg[%d-%d] at step '%s' on device %d: "
      "cudaError=%d (%s) gpuFree=%zuMB gpuTotal=%zuMB "
      "executionCount=%d hasReplayHandle=%d",
      seg.def.startSlot, seg.def.endSlot, step, deviceId,
      static_cast<int>(cudaErr), cudaGetErrorString(cudaErr),
      gpuFree / (1024*1024), gpuTotal / (1024*1024),
      seg.exec.executionCount,
      seg.exec.replayHandle != nullptr ? 1 : 0);
  DSP_DIAG(EXECUTE, "%s", replayMsg);
  SegmentLifecycle::markFailed(seg.exec, step, seg.def.startSlot, seg.def.endSlot);
  DebugHelper::clearExpectedCudaError(cudaErr, "reportReplayError: replay failure");
  // Throw with full context — replay errors must never be silent.
  THROW_EXCEPTION(replayMsg);
  return Status::KERNEL_FAILURE;  // unreachable
}

#if HAVE_TRITON
static bool findUnsupportedTritonReplayGap(TritonGraphBackend* tritonBackend,
                                          const GraphSegment& seg,
                                          NativeSlot* slots,
                                          NDArray** outputSlots,
                                          int totalOutputSlots,
                                          int* firstGapSlot,
                                          int* lastCoveredSlot,
                                          int* gapSlotCount) {
 if (firstGapSlot != nullptr) *firstGapSlot = -1;
 if (lastCoveredSlot != nullptr) *lastCoveredSlot = -1;
 if (gapSlotCount != nullptr) *gapSlotCount = 0;
 if (tritonBackend == nullptr) return false;

 auto gapSlots = tritonBackend->getGapSlots(seg, slots, outputSlots, totalOutputSlots);
 if (gapSlotCount != nullptr) *gapSlotCount = static_cast<int>(gapSlots.size());
 if (gapSlots.empty()) return false;

 int maxCoveredSlot = -1;
 for (int slot = seg.def.startSlot; slot <= seg.def.endSlot; slot++) {
   if (gapSlots.find(slot) == gapSlots.end()) {
     maxCoveredSlot = slot;
   }
 }
 if (lastCoveredSlot != nullptr) *lastCoveredSlot = maxCoveredSlot;
 if (maxCoveredSlot < 0) return false;

 int earliestUnsupportedGap = -1;
 for (int slot = seg.def.startSlot; slot <= seg.def.endSlot; slot++) {
   if (gapSlots.find(slot) != gapSlots.end() && slot < maxCoveredSlot) {
     earliestUnsupportedGap = slot;
     break;
   }
 }
 if (firstGapSlot != nullptr) *firstGapSlot = earliestUnsupportedGap;
 return earliestUnsupportedGap >= 0;
}

/**
* Build an ordered replay schedule for a mixed Triton/gap segment.
*
* Given a segment like seg[200-399] with gaps at [298-312] and [347-369],
* this produces:
*   unit 0: TRITON_ISLAND [200-297]  islandIndex=0
*   unit 1: GAP            [298-312] islandIndex=-1
*   unit 2: TRITON_ISLAND [313-346]  islandIndex=1
*   unit 3: GAP            [347-369] islandIndex=-1
*   unit 4: TRITON_ISLAND [370-399]  islandIndex=2
*/
// Query whether every slot in [startSlot, endSlot] can be inside a CUDA graph
// capture.  Delegates to NativeSlot::isCapturable() — the single source of
// truth for control-flow, data-dependent, and view/identity/frozen checks.
// ── Merged-capture alias safety ─────────────────────────────────────────────
// Capture extends through "capture-safe" gaps so a single CUDA graph covers
// island + gap + island. When a gap is admitted into a merged capture, every
// device address its ops touch at capture time is BAKED into the graph —
// including op-internal workspace materializations (e.g. a reduce op's
// device-side scalar), which the warmup allocator legitimately reuses from the
// dead-buffer pool. During replay, every unit NOT merged into this group
// executes LIVE and rewrites its own output buffers. If a live unit's output
// range overlaps any address the merged graph bakes (observed: gap slot 23's
// reduce_norm2 op-internal scalar aliased gap slot 13's matmul output at the
// exact same device address 0x8274e7600), the live write clobbers the baked
// value and the merged graph replays deterministically wrong values from
// invocation 2 onward. The first post-capture replay only looks correct
// because CaptureLiveInputs restores inputs around that single replay.
static bool s_mergedCaptureGapAliasCheckDisabled() {
  static bool disabled = []() {
    const char* env = std::getenv("ND4J_DSP_MERGED_CAPTURE_GAP_ALIAS_CHECK_DISABLED");
    return (env != nullptr && (env[0] == '1' || env[0] == 't' || env[0] == 'T' ||
                               env[0] == 'y' || env[0] == 'Y'));
  }();
  return disabled;
}

struct MergedCaptureDeviceRange {
  const void* ptr;
  size_t bytes;
};

static bool mergedCaptureRangesOverlap(const void* aPtr, size_t aBytes,
                                       const void* bPtr, size_t bBytes) {
  if (aPtr == nullptr || bPtr == nullptr || aBytes == 0 || bBytes == 0) return false;
  uintptr_t aLo = reinterpret_cast<uintptr_t>(aPtr);
  uintptr_t bLo = reinterpret_cast<uintptr_t>(bPtr);
  uintptr_t aHi = aLo + aBytes;
  uintptr_t bHi = bLo + bBytes;
  if (aHi < aLo || bHi < bLo) return false;  // overflow guard
  return (aLo < bHi) && (bLo < aHi);
}

#endif  // HAVE_TRITON

// Used by CUDA gap replay with or without Triton.
// Steady-state eligibility of a value-dependent gap slot for the fast paths.
//
// Value-dependent shape ops (reshape with a shape tensor, tile with a
// multiples tensor) claim outputShapeDependsOnInputValues at the descriptor
// level, and the gap executor therefore routed them through the full
// shape-aware executeSlot every step. That path re-proves the output extent
// by re-reading the control tensor values on the host — a blocking D2H that
// drains the replay stream (iteration-2 quantization: 474 reshape/tile
// slots × ~2.8ms/step = 1.34s per decode step).
//
// During SHAPES_FROZEN/REPLAYING the output extent is contractual (replay-time
// shape drift is a hard lifecycle error) and compiled consumers bake concrete
// extents, so the per-step re-proof is redundant. A slot is fast-eligible
// when its frozen publication is intact, verified with host metadata only:
//   - not a dynamic-output-size op (that trait means a genuinely dynamic
//     extent — keep the full shape-aware path so it stays loud),
//   - a sealed shape cache exists, and the installed wrapper still matches it
//     exactly (dtype + shape + strides),
//   - input0 and the installed wrapper both resolve to valid DataBuffers.
// When the slot is additionally a view/identity alias whose single output
// shares input0's DataBuffer, it has NO device work at all (*tickOnly=true):
// it reduces to a dependency-generation tick. Otherwise (tile, broadcast_to)
// it takes the gap-fast kernel dispatch with the frozen shape override.
// A declined slot falls back to the full path, which re-derives the shape and
// surfaces any drift as an explicit error instead of a silent stale view.
static bool valueDepGapSlotFastEligible(const NativeSlot& slot,
                                        NDArray** outputSlots,
                                        int totalOutputSlots,
                                        NDArray** effectiveExternals,
                                        int numExt, bool* tickOnly) {
  *tickOnly = false;
  // Runtime-controlled slice-family ops (e.g. slice(hidden, begin, size) where begin varies
  // per call even though the output extent is fixed) and live-host ops read device-produced
  // control tensors on the host inside op->execute(). Bypassing executeSlot() skips the
  // pre-read producer stream sync (NativeDynamicShapePlan_slotexec.cpp), causing a cross-stream
  // D2H race that reads stale control values from the prior replay step.
  if (slot.flags.isDynamicShape || slot.hasDynamicOutputSize() ||
      slot.requiresLiveHostExecution() ||
      (slot.hasOpTrait(sd::ops::OP_TRAIT_SLICE) && slot.hasValueDependentShape())) {
    return false;
  }
  if (!slot.shapeCacheValid() || slot.shapeCache.cachedOutputShapes.empty() ||
      slot.shapeCache.cachedOutputShapes[0] == nullptr) {
    return false;
  }
  if (slot.wiring.numInputs < 1 || slot.wiring.numOutputs < 1) return false;

  const int outSi = slot.wiring.outputSlotIndices[0];
  const int inSrc = slot.wiring.inputSourceIndices[0];
  NDArray* currentOut = (outSi >= 0 && outSi < totalOutputSlots)
                            ? outputSlots[outSi] : nullptr;
  NDArray* input0 = planSourceArray(inSrc, effectiveExternals, numExt, outputSlots, totalOutputSlots);
  if (currentOut == nullptr || input0 == nullptr ||
      !currentOut->hasValidShapeInfo() || !input0->hasValidShapeInfo() ||
      currentOut->dataBuffer() == nullptr || input0->dataBuffer() == nullptr ||
      !currentOut->dataBuffer()->isValid() || !input0->dataBuffer()->isValid()) {
    return false;
  }
  const LongType* expectedShape = slot.shapeCache.cachedOutputShapes[0];
  if (currentOut->dataType() != ArrayOptions::dataType(expectedShape) ||
      !shape::shapeEquals(currentOut->shapeInfo(), expectedShape) ||
      !shape::strideEquals(currentOut->shapeInfo(), expectedShape)) {
    return false;
  }
  // A view/identity whose output aliases input0 has no device work: tick only.
  if (slot.aliasesInput() && slot.wiring.numOutputs == 1 &&
      currentOut->dataBuffer() == input0->dataBuffer()) {
    *tickOnly = true;
  }
  return true;
}

#if HAVE_TRITON
// Range collector used by mergedCaptureGapIsAliasSafe: appends [ptr, ptr+bytes)
// for a slot array, skipping null/empty/closed buffers.
static void mergedCaptureCollectRange(NDArray* arr, std::vector<MergedCaptureDeviceRange>& out) {
  if (arr == nullptr || arr->isEmpty()) return;
  auto* db = arr->dataBuffer();
  void* ptr = arr->specialBuffer();
  if (db == nullptr || ptr == nullptr) return;
  out.push_back({ptr, db->getLenInBytes()});
}

// Alias-safety gate for admitting a capture-safe gap into an ACTIVE merged
// capture. Collects every device range the gap slots' ops touch via their wired
// INPUT and OUTPUT arrays, and rejects the merge if any of those ranges
// overlaps the output range of a unit that will execute LIVE during replay (a
// REPLAY_UNIT_GAP unit that is not part of any merged group). Returns true when
// the gap may be merged; false when it must stay live (with a diagnostic
// emitted so the guard is observable).
//
// Soundness: op-internal workspace scalars cannot be enumerated exhaustively,
// so ANY overlap touching a gap slot's wired input/output range is treated as
// disqualifying. Leaving the gap live is always correct: the existing
// non-merged path executes its slots natively during replay.
//
// liveUnits marks the gap units that execute live during replay; see
// planMergedCaptureGaps, which decides them for the whole schedule before
// capture so a gap is not judged against later gaps that will themselves merge.
static bool mergedCaptureGapIsAliasSafe(const ReplaySchedule& sched,
                                        NativeSlot* slots,
                                        NDArray** outputSlots,
                                        int totalOutputSlots,
                                        const ReplayScheduleUnit* candidateUnit,
                                        int gapStartSlot,
                                        int gapEndSlot,
                                        const std::vector<char>& liveUnits) {
  if (s_mergedCaptureGapAliasCheckDisabled()) return true;

  // An established view/identity alias slot installs ZERO device work: its
  // capture-time execution hits the exact-frozen-view reuse (no launch) and
  // contributes 0 audit nodes, so the merged replay tick never marks its
  // output device-actual and slotSkipsPostReplayFixup() never re-executes it.
  // Its overlap with a live unit's output range is read-only aliasing of the
  // producer graph the live unit itself rewrites; ordering is preserved by
  // the single merged-capture stream. This includes value-dependent views
  // (reshape with a shape tensor): their shape descriptor is sealed during
  // warmup and isGapRangeCaptureSafe already classifies them as zero-compute
  // capture-safe. Treating that alias as a conflict split 770 gaps live in
  // the qwen decode plan and stranded 474 view/tile slots in per-unit ~2.8ms
  // gap execution. A genuinely publishing slot (wrapper not yet aliasing its
  // wired input, invalid buffers, multi-output) still fails this predicate
  // and keeps the conservative overlap rejection; if such a slot cannot
  // resolve at capture time the merged capture aborts loudly (the capture is
  // the enforcement, this gate is only an admission hint).
  auto establishedAliasSlot = [&](const NativeSlot& as) {
    if (dsp_disable_view_fastpath()) return false;
    if (!(as.isViewCapableOp() || as.isIdentityOp())) return false;
    if (as.flags.isDynamicShape || as.hasDynamicOutputSize() ||
        as.wiring.numOutputs != 1 || as.wiring.numInputs < 1) {
      return false;
    }
    const int aOut = as.wiring.outputSlotIndices[0];
    const int aIn = as.wiring.inputSourceIndices[0];
    if (aOut < 0 || aOut >= totalOutputSlots || aIn < 0 || aIn >= totalOutputSlots) {
      return false;
    }
    NDArray* outArr = outputSlots[aOut];
    NDArray* inArr = outputSlots[aIn];
    return outArr != nullptr && inArr != nullptr &&
           outArr->dataBuffer() != nullptr &&
           outArr->dataBuffer() == inArr->dataBuffer();
  };

  // 1) Collect the output ranges of all LIVE (unmerged gap) units — the units
  //    that execute natively during replay and can rewrite those addresses.
  //    The candidate unit itself is excluded: it is untagged (mergedGroupId
  //    still -1) at both decision points and would trivially overlap itself.
  std::vector<MergedCaptureDeviceRange> liveRanges;
  for (size_t unitIdx = 0; unitIdx < sched.units.size(); unitIdx++) {
    const auto& lu = sched.units[unitIdx];
    if (&lu == candidateUnit) continue;               // candidate itself
    if (!liveUnits[unitIdx]) continue;                // merged → replayed by graph
    for (int s = lu.startSlot; s <= lu.endSlot; s++) {
      if (s < 0) continue;
      const NativeSlot& ls = slots[s];
      for (int o = 0; o < ls.wiring.numOutputs; o++) {
        int si = ls.wiring.outputSlotIndices[o];
        if (si < 0 || si >= totalOutputSlots) continue;
        mergedCaptureCollectRange(outputSlots[si], liveRanges);
      }
    }
  }
  if (liveRanges.empty()) return true;                 // nothing executes live

  // 2) Compare every device range the candidate gap slots touch (inputs AND
  //    outputs) against those live ranges.
  for (int s = gapStartSlot; s <= gapEndSlot; s++) {
    if (s < 0) continue;
    const NativeSlot& gs = slots[s];
    if (establishedAliasSlot(gs)) continue;
    for (int wi = 0; wi < gs.wiring.numInputs; wi++) {
      int srcIdx = gs.wiring.inputSourceIndices[wi];
      NDArray* arr = nullptr;
      if (srcIdx >= 0 && srcIdx < totalOutputSlots) {
        arr = outputSlots[srcIdx];
      }
      if (arr == nullptr) continue;
      auto* db = arr->dataBuffer();
      void* ptr = arr->specialBuffer();
      if (db == nullptr || ptr == nullptr) continue;
      size_t bytes = db->getLenInBytes();
      if (bytes == 0) continue;
      for (const auto& lr : liveRanges) {
        if (mergedCaptureRangesOverlap(ptr, bytes, lr.ptr, lr.bytes)) {
          DSP_DIAG(EXECUTE,
                   "MERGED_CAPTURE_GAP_ALIAS: gap [%d-%d] slot=%d ptr=%p len=%zu overlaps "
                   "live unit output — leaving gap live",
                   gapStartSlot, gapEndSlot, s, ptr, bytes);
          return false;
        }
      }
    }
    for (int o = 0; o < gs.wiring.numOutputs; o++) {
      int si = gs.wiring.outputSlotIndices[o];
      if (si < 0 || si >= totalOutputSlots) continue;
      NDArray* out = outputSlots[si];
      if (out == nullptr) continue;
      auto* db = out->dataBuffer();
      void* ptr = out->specialBuffer();
      if (db == nullptr || ptr == nullptr) continue;
      size_t bytes = db->getLenInBytes();
      if (bytes == 0) continue;
      for (const auto& lr : liveRanges) {
        if (mergedCaptureRangesOverlap(ptr, bytes, lr.ptr, lr.bytes)) {
          DSP_DIAG(EXECUTE,
                   "MERGED_CAPTURE_GAP_ALIAS: gap [%d-%d] slot=%d ptr=%p len=%zu overlaps "
                   "live unit output — leaving gap live",
                   gapStartSlot, gapEndSlot, s, ptr, bytes);
          return false;
        }
      }
    }
  }
  return true;
}

static bool isGapRangeCaptureSafe(NativeSlot* slots, int startSlot, int endSlot, bool mergeViews,
                                  NDArray** outputSlots = nullptr, int totalOutputSlots = 0,
                                  NDArray** externalArrays = nullptr, int numExt = 0);

// Decides, for the whole schedule before capture, which gap units execute live
// during replay (the returned mask; every other gap merges into a capture). A
// gap is live if it is not capture-safe, if no capture is open when it is
// reached (a merged capture begins at an island and continues only through
// islands and merging gaps), or if it touches memory a live unit writes
// (mergedCaptureGapIsAliasSafe). With allowGapLeaders, a capture-safe gap that
// launches device work can begin a capture itself; a gap of views and frozen
// constants records no node, so it only extends one. Live only grows, so
// iterating to a fixpoint terminates, and each gap is judged against the gaps
// that really stay live — not against later gaps that will merge, which the
// in-order capture loop could not yet know.
static std::vector<char> planMergedCaptureGaps(const ReplaySchedule& sched, NativeSlot* slots,
                                               NDArray** outputSlots, int totalOutputSlots,
                                               NDArray** externalArrays, int numExt,
                                               bool mergeViews, bool allowGapLeaders) {
  const size_t n = sched.units.size();
  std::vector<char> live(n, 0);
  std::vector<char> captureSafe(n, 0);
  std::vector<char> leadsCapture(n, 0);
  for (size_t i = 0; i < n; i++) {
    const auto& unit = sched.units[i];
    if (unit.kind != REPLAY_UNIT_GAP) continue;
    captureSafe[i] = isGapRangeCaptureSafe(slots, unit.startSlot, unit.endSlot, mergeViews,
                                           outputSlots, totalOutputSlots, externalArrays, numExt) ? 1 : 0;
    if (!allowGapLeaders || !captureSafe[i]) continue;
    for (int s = unit.startSlot; s <= unit.endSlot && !leadsCapture[i]; s++) {
      leadsCapture[i] = (!slots[s].aliasesInput() && !slots[s].frozenConstantSlot()) ? 1 : 0;
    }
  }
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t i = 0; i < n; i++) {
      if (sched.units[i].kind != REPLAY_UNIT_GAP || live[i]) continue;
      const bool captureOpen = leadsCapture[i] ||
          (i > 0 && (sched.units[i - 1].kind != REPLAY_UNIT_GAP || !live[i - 1]));
      if (!captureSafe[i] || !captureOpen) {
        live[i] = 1;
        changed = true;
      }
    }
    for (size_t i = 0; i < n; i++) {
      const auto& unit = sched.units[i];
      if (unit.kind != REPLAY_UNIT_GAP || live[i]) continue;
      if (!mergedCaptureGapIsAliasSafe(sched, slots, outputSlots, totalOutputSlots, &unit,
                                       unit.startSlot, unit.endSlot, live)) {
        live[i] = 1;
        changed = true;
      }
    }
  }
  return live;
}

static bool isCaptureSafeInPlaceOnnxMha(const NativeSlot& slot,
                                        NDArray** outputSlots, int totalOutputSlots,
                                        NDArray** externalArrays, int numExt) {
  if (slot.ident.opName != "onnx_multi_head_attention" ||
      slot.wiring.numInputs < 7 || slot.wiring.numOutputs < 1 ||
      slot.wiring.inputSourceIndices == nullptr || slot.wiring.outputSlotIndices == nullptr) {
    return false;
  }
  // During schedule construction before staging externals exist, allow the candidate
  // through; planMergedCaptureGaps re-checks with the full staged arrays before capture.
  if (outputSlots == nullptr || externalArrays == nullptr) {
    return true;
  }
  auto resolveIn = [&](int idx) -> NDArray* {
    const int src = slot.wiring.inputSourceIndices[idx];
    if (src >= 0 && src < totalOutputSlots) return outputSlots[src];
    if (src < 0) {
      const int extIdx = -(src + 1);
      if (extIdx >= 0 && extIdx < numExt) return externalArrays[extIdx];
    }
    return nullptr;
  };
  auto isNativeFloat = [](DataType dt) {
    return dt == DataType::FLOAT32 || dt == DataType::HALF ||
           dt == DataType::BFLOAT16 || dt == DataType::DOUBLE;
  };
  auto isCContiguous = [](NDArray* arr) {
    return arr != nullptr && arr->shapeInfo() != nullptr &&
           shape::isDenseRowMajor(arr->shapeInfo());
  };

  NDArray* q = resolveIn(0);
  NDArray* k = resolveIn(1);
  NDArray* v = resolveIn(2);
  NDArray* bias = resolveIn(3);
  NDArray* pastK = resolveIn(4);
  NDArray* pastV = resolveIn(5);
  NDArray* cachePos = resolveIn(6);
  const int outSi = slot.wiring.outputSlotIndices[0];
  NDArray* out0 = (outSi >= 0 && outSi < totalOutputSlots) ? outputSlots[outSi] : nullptr;

  if (q == nullptr || k == nullptr || v == nullptr ||
      pastK == nullptr || pastV == nullptr || cachePos == nullptr || out0 == nullptr) {
    return false;
  }
  if (k->isEmpty() || v->isEmpty() || pastK->rankOf() != 4 || pastV->rankOf() != 4) {
    return false;
  }
  const DataType dt = q->dataType();
  if (!isNativeFloat(dt) ||
      k->dataType() != dt || v->dataType() != dt ||
      pastK->dataType() != dt || pastV->dataType() != dt || out0->dataType() != dt) {
    return false;
  }
  if (cachePos->dataType() != DataType::INT64) {
    return false;
  }
  if (bias != nullptr && !bias->isEmpty() && bias->rankOf() > 0 && !isNativeFloat(bias->dataType())) {
    return false;
  }
  // Ensure reshape('c', ..., false) on Q/K/V/out0 is zero-copy so capture does 0 allocations.
  if (!isCContiguous(q) || !isCContiguous(k) || !isCContiguous(v) || !isCContiguous(out0)) {
    return false;
  }
  return true;
}

static bool isCaptureSafeInPlaceDpaV2(const NativeSlot& slot,
                                      NDArray** outputSlots, int totalOutputSlots,
                                      NDArray** externalArrays, int numExt) {
  if (slot.ident.opName != "dot_product_attention_v2" ||
      slot.wiring.numInputs < 8 || slot.wiring.numOutputs < 1 ||
      slot.wiring.inputSourceIndices == nullptr || slot.wiring.outputSlotIndices == nullptr) {
    return false;
  }
  const double dropout = (slot.args.numTArgs > 1 && slot.args.tArgs != nullptr) ? slot.args.tArgs[1] : 0.0;
  const bool training = (slot.args.numBArgs > 1 && slot.args.bArgs != nullptr) ? slot.args.bArgs[1] : false;
  if (training && dropout > 0.0) {
    return false;
  }
  // During schedule construction before staging externals exist, allow the candidate
  // through; planMergedCaptureGaps re-checks with the full staged arrays before capture.
  if (outputSlots == nullptr || externalArrays == nullptr) {
    return true;
  }
  auto resolveIn = [&](int idx) -> NDArray* {
    if (idx >= slot.wiring.numInputs) return nullptr;
    const int src = slot.wiring.inputSourceIndices[idx];
    if (src >= 0 && src < totalOutputSlots) return outputSlots[src];
    if (src < 0) {
      const int extIdx = -(src + 1);
      if (extIdx >= 0 && extIdx < numExt) return externalArrays[extIdx];
    }
    return nullptr;
  };
  auto resolveOut = [&](int idx) -> NDArray* {
    if (idx >= slot.wiring.numOutputs) return nullptr;
    const int outSi = slot.wiring.outputSlotIndices[idx];
    return (outSi >= 0 && outSi < totalOutputSlots) ? outputSlots[outSi] : nullptr;
  };
  auto isNativeFloat = [](DataType dt) {
    return dt == DataType::FLOAT32 || dt == DataType::HALF ||
           dt == DataType::BFLOAT16 || dt == DataType::DOUBLE;
  };

  NDArray* q = resolveIn(0);
  NDArray* v = resolveIn(1);
  NDArray* k = resolveIn(2);
  NDArray* qMask = resolveIn(3);
  NDArray* vMask = resolveIn(4);
  NDArray* pastK = resolveIn(5);
  NDArray* pastV = resolveIn(6);
  NDArray* cachePos = resolveIn(7);
  NDArray* bias = resolveIn(8);
  NDArray* out0 = resolveOut(0);
  NDArray* auxScores = resolveOut(1);
  NDArray* auxLogits = resolveOut(2);
  NDArray* dropoutMask = resolveOut(3);

  auto reject = [&](const char* why) {
    DSP_DIAG(SEGMENT, "isCaptureSafeInPlaceDpaV2 REJECT op='%s': %s",
             slot.ident.opName.c_str(), why);
    return false;
  };
  if (q == nullptr || k == nullptr || v == nullptr ||
      pastK == nullptr || pastV == nullptr || cachePos == nullptr || out0 == nullptr) {
    return reject("null required operand");
  }
  if (q->isEmpty() || k->isEmpty() || v->isEmpty() ||
      pastK->isEmpty() || pastV->isEmpty() || cachePos->isEmpty() || out0->isEmpty()) {
    return reject("empty required operand");
  }
  if (q->rankOf() != 4 || k->rankOf() != 4 || v->rankOf() != 4 ||
      pastK->rankOf() != 4 || pastV->rankOf() != 4 || out0->rankOf() != 4) {
    return reject("non-rank-4 BSHD operand");
  }
  if ((qMask != nullptr && !qMask->isEmpty() && qMask->rankOf() > 0) ||
      (vMask != nullptr && !vMask->isEmpty() && vMask->rankOf() > 0)) {
    return reject("non-empty qMask or vMask");
  }
  if (dropoutMask != nullptr && !dropoutMask->isEmpty()) {
    return reject("non-empty dropoutMask");
  }
  // FlashAttentionHelper::forward4D handles any combination of native float dtypes
  // (HALF, BFLOAT16, FLOAT32, DOUBLE) via AttentionWorkspace::getBuffer, and
  // fusedGQADecodeQuantisedCuda + kvInPlaceWriteQuantised* handle INT8-stored
  // quantized KV caches (INT8 / FP8_E4M3 / FP8_E5M2 / INT4) via persistent
  // AttentionWorkspace / ensureGqaSplitScratch buffers with zero capture-time allocs.
  const DataType dt = q->dataType();
  const bool quantisedKv = (pastK->dataType() == DataType::INT8 && pastV->dataType() == DataType::INT8);
  if (!isNativeFloat(dt) ||
      !isNativeFloat(k->dataType()) || !isNativeFloat(v->dataType()) ||
      (!quantisedKv && (!isNativeFloat(pastK->dataType()) || !isNativeFloat(pastV->dataType()))) ||
      !isNativeFloat(out0->dataType())) {
    return reject("non-native-float operand dtype");
  }
  if (quantisedKv) {
    NDArray* keyScale = resolveIn(9);
    NDArray* valScale = resolveIn(10);
    if ((keyScale != nullptr && !keyScale->isEmpty() && keyScale->dataType() != DataType::FLOAT32) ||
        (valScale != nullptr && !valScale->isEmpty() && valScale->dataType() != DataType::FLOAT32)) {
      return reject("non-float32 quantized KV scale cache");
    }
  }
  if (cachePos->dataType() != DataType::INT64) {
    return reject("cachePos is not INT64");
  }
  if (bias != nullptr && !bias->isEmpty()) {
    const int sparseBlockSize = (slot.args.numIArgs > 3 && slot.args.iArgs != nullptr)
        ? static_cast<int>(slot.args.iArgs[3]) : 0;
    const bool isCompactSparseBlocks =
        (sparseBlockSize > 0 && bias->dataType() == DataType::INT32 && bias->rankOf() == 3);
    if (!isCompactSparseBlocks) {
      const LongType biasLast = bias->sizeAt(bias->rankOf() - 1);
      if (!isNativeFloat(bias->dataType()) || bias->rankOf() < 2 ||
          (biasLast != pastK->sizeAt(1) && biasLast != 1)) {
        return reject("incompatible bias rank/dtype/lastDim");
      }
    }
  }
  // Rank-4 dot_product_attention_v2 passes strided BSHD Q/K/V/out0 directly to
  // kvInPlaceWriteBSHD and fusedGQADecodeCuda/fusedGQAAttentionCudaWithScores
  // without reshape or workspace copies; non-contiguous views (e.g. sliced Q in
  // Qwen3.5 gated attention) are 100% capture-safe.
  auto auxDirect = [&](NDArray* aux) {
    if (aux == nullptr || aux->isEmpty()) return true;
    return aux->rankOf() == 4 && aux->dataType() == dt &&
           aux->sizeAt(0) == q->sizeAt(0) && aux->sizeAt(1) == q->sizeAt(2) &&
           aux->sizeAt(2) == q->sizeAt(1) && aux->sizeAt(3) == pastK->sizeAt(1);
  };
  if (!auxDirect(auxScores) || !auxDirect(auxLogits)) {
    return reject("non-direct aux scores/logits layout");
  }
  return true;
}

static bool isCaptureSafeStatelessDpaV2(const NativeSlot& slot,
                                        NDArray** outputSlots, int totalOutputSlots,
                                        NDArray** externalArrays, int numExt) {
  if (slot.ident.opName != "dot_product_attention_v2" ||
      slot.wiring.numInputs < 3 || slot.wiring.numInputs > 5 ||
      slot.wiring.numOutputs < 1 ||
      slot.wiring.inputSourceIndices == nullptr || slot.wiring.outputSlotIndices == nullptr) {
    return false;
  }
  const double dropout = (slot.args.numTArgs > 1 && slot.args.tArgs != nullptr) ? slot.args.tArgs[1] : 0.0;
  const bool training = (slot.args.numBArgs > 1 && slot.args.bArgs != nullptr) ? slot.args.bArgs[1] : false;
  if (training && dropout > 0.0) {
    return false;
  }
  if (outputSlots == nullptr || externalArrays == nullptr) {
    return true;
  }
  auto resolveIn = [&](int idx) -> NDArray* {
    if (idx >= slot.wiring.numInputs) return nullptr;
    const int src = slot.wiring.inputSourceIndices[idx];
    if (src >= 0 && src < totalOutputSlots) return outputSlots[src];
    if (src < 0) {
      const int extIdx = -(src + 1);
      if (extIdx >= 0 && extIdx < numExt) return externalArrays[extIdx];
    }
    return nullptr;
  };
  auto resolveOut = [&](int idx) -> NDArray* {
    if (idx >= slot.wiring.numOutputs) return nullptr;
    const int outSi = slot.wiring.outputSlotIndices[idx];
    return (outSi >= 0 && outSi < totalOutputSlots) ? outputSlots[outSi] : nullptr;
  };

  NDArray* q = resolveIn(0);
  NDArray* v = resolveIn(1);
  NDArray* k = resolveIn(2);
  NDArray* qMask = resolveIn(3);
  NDArray* vMask = resolveIn(4);
  NDArray* out0 = resolveOut(0);
  NDArray* auxScores = resolveOut(1);
  NDArray* auxLogits = resolveOut(2);
  NDArray* dropoutMask = resolveOut(3);

  if (q == nullptr || k == nullptr || v == nullptr || out0 == nullptr ||
      q->isEmpty() || k->isEmpty() || v->isEmpty() || out0->isEmpty()) {
    return false;
  }
  if (q->rankOf() != 4 || k->rankOf() != 4 || v->rankOf() != 4 || out0->rankOf() != 4) {
    return false;
  }
  if ((qMask != nullptr && !qMask->isEmpty() && qMask->rankOf() > 0) ||
      (vMask != nullptr && !vMask->isEmpty() && vMask->rankOf() > 0)) {
    return false;
  }
  if ((auxScores != nullptr && !auxScores->isEmpty()) ||
      (auxLogits != nullptr && !auxLogits->isEmpty()) ||
      (dropoutMask != nullptr && !dropoutMask->isEmpty())) {
    return false;
  }

  const DataType dt = q->dataType();
  const bool directFloat = (dt == DataType::FLOAT32 || dt == DataType::HALF || dt == DataType::BFLOAT16);
  if (!directFloat || k->dataType() != dt || v->dataType() != dt || out0->dataType() != dt) {
    return false;
  }

  const LongType batch = q->sizeAt(0);
  const LongType seqQ = q->sizeAt(1);
  const LongType numHeads = q->sizeAt(2);
  const LongType headDim = q->sizeAt(3);
  const LongType seqKV = k->sizeAt(1);
  const LongType numKvHeads = k->sizeAt(2);
  const LongType valueDim = v->sizeAt(3);
  if (batch <= 0 || batch > 65535 || seqQ <= 0 || seqKV <= 0 ||
      numHeads <= 0 || numHeads > 65535 || numKvHeads <= 0 || (numHeads % numKvHeads) != 0 ||
      headDim <= 0 || headDim > 256 || valueDim <= 0 || valueDim > 256) {
    return false;
  }
  if (k->sizeAt(0) != batch || k->sizeAt(3) != headDim ||
      v->sizeAt(0) != batch || v->sizeAt(1) != seqKV || v->sizeAt(2) != numKvHeads ||
      out0->sizeAt(0) != batch || out0->sizeAt(1) != seqQ ||
      out0->sizeAt(2) != numHeads || out0->sizeAt(3) != valueDim) {
    return false;
  }

  // Match FlashAttentionHelper::forward4D direct fusedGQADecodeCuda eligibility exactly
  // (zero workspace allocations, zero permute copies, single capture-safe CUDA kernel launch).
  const int headsPerKvHead = static_cast<int>(numHeads / numKvHeads);
  return (seqQ == 1) || (headsPerKvHead > 1) ||
         (seqQ >= 32 && (seqKV > 256 || dt == DataType::HALF || dt == DataType::BFLOAT16));
}

static bool isGapRangeCaptureSafe(NativeSlot* slots, int startSlot, int endSlot, bool mergeViews,
                                  NDArray** outputSlots, int totalOutputSlots,
                                  NDArray** externalArrays, int numExt) {
  // A gap is safe to merge into a CUDA graph capture if ALL its slots either:
  //   (a) are zero-compute ops (views, identity, frozen constants), OR
  //   (b) are replay-simple compute ops whose args are all plan-owned pointers.
  //
  // Category (b) is safe because:
  //   - syncToHost() is a no-op during capture (tl_graphExecutionActive guard)
  //   - effectiveExternalsForCapture provides stable staging pointers for ext inputs
  //   - outputSlots_ pointers are stable once pointersStable()=true
  //   - cuBLAS/external-workspace gaps are live by default; the opt-in capture
  //     path uses the explicit capture workspace and the same replay checks
  //   - Gather indices change per step but pointer args don't (data changes, not addresses)
  //   - Runtime-controlled slice-family ops are excluded by
  //     NativeSlot::isCapturable(): their begin/size tensors are read on the host
  //     during execution and must stay live; static argument slices are capture-safe.
  //   - Native attention is intentionally excluded below. If attention was not
  //     compiled as a Triton island, keep its helper live rather than capturing
  //     its multi-output/scratch/KV composition as generic gap glue.
  //
  // We limit captured gap size to avoid lifecycle conflicts in large gaps.
  // Small gaps (≤8 slots) between islands are "glue" ops (equals, broadcast_to,
  // Where, gather) that create unnecessary island boundaries. Merging them
  // through reduces the number of graph launch/end transitions.
  // Larger gaps may contain view ops that trigger frozen DataBuffer conflicts
  // during capture-phase allocation.
  // Configurable via ND4J_DSP_MAX_CAPTURABLE_GAP_SLOTS env var (default 32).
  const int maxCapturableGapSlots = Environment::getInstance().dspMaxCapturableGapSlots();
  // Configurable via ND4J_DSP_GAP_CAPTURE_BLOCK_EXTERNAL_WORKSPACE env var (default true).
  // When true, ops declaring OP_TRAIT_EXTERNAL_WORKSPACE (cuBLAS matmul, etc.) are
  // excluded from gap capture. When false, the external-workspace capture branch is
  // exercised for any otherwise capturable gap.
  const bool blockExtWorkspace = Environment::getInstance().dspGapCaptureBlockExternalWorkspace();

  int computeSlots = 0;
  int externalWorkspaceSlots = 0;
  int firstExternalWorkspaceSlot = -1;
  for (int s = startSlot; s <= endSlot; s++) {
    // Host-readback / dynamic-output / host-loop slots read device data on the
    // host mid-op: they must stay live gaps. isCapturable() also rejects them;
    // this check runs first so the diagnostic names the actual cause.
    if (slots[s].requiresLiveHostExecution()) {
      DSP_DIAG(SEGMENT,
               "isGapRangeCaptureSafe [%d-%d] UNSAFE: slot=%d op='%s' requires live host "
               "execution (DYNAMIC_OUTPUT_SIZE|HOST_READBACK|NATIVE_HOST_LOOP)",
               startSlot, endSlot, s, slots[s].ident.opName.c_str());
      return false;
    }
    if (!slots[s].isCapturable(mergeViews)) {
      DSP_DIAG(SEGMENT,
               "isGapRangeCaptureSafe [%d-%d] UNSAFE: slot=%d op='%s' isCapturable=false",
               startSlot, endSlot, s, slots[s].ident.opName.c_str());
      return false;
    }
    if (sd::kernelspec::hasActiveKernelTunings()) {
      sd::kernelspec::KernelTuningQuery pq;
      pq.backend = "cuda";
      pq.opName = slots[s].ident.opName;
      const sd::kernelspec::ResolvedKernelTuning pol = sd::kernelspec::resolveKernelTuning(pq);
      if (pol.matched && pol.config.allowGraphCapture == 0) {
        DSP_DIAG(SEGMENT,
                 "isGapRangeCaptureSafe [%d-%d] UNSAFE: slot=%d op='%s' denied by runtime policy allowGraphCapture=false",
                 startSlot, endSlot, s, slots[s].ident.opName.c_str());
        return false;
      }
    }
    // Zero-compute view/identity/frozen slots are capture-safe and record no
    // CUDA graph nodes, so they do not count against maxCapturableGapSlots.
    // For a value-dependent view, the shape descriptor and ConstantShapeBuffer
    // are sealed during warmup, while the segment create-value replay key detects
    // any changed graph-baked control values before replay.
    if (slots[s].aliasesInput() || slots[s].frozenConstantSlot()) continue;
    computeSlots++;
    if (computeSlots > maxCapturableGapSlots) {
      DSP_DIAG(SEGMENT,
               "isGapRangeCaptureSafe [%d-%d] UNSAFE: computeSlots=%d > maxCapturableGapSlots=%d",
               startSlot, endSlot, computeSlots, maxCapturableGapSlots);
      return false;
    }

    bool usesExternalWorkspace = slots[s].hasOpTrait(sd::ops::OP_TRAIT_EXTERNAL_WORKSPACE);
    if (slots[s].hasOpTrait(sd::ops::OP_TRAIT_ATTENTION) &&
        !isCaptureSafeInPlaceOnnxMha(slots[s], outputSlots, totalOutputSlots, externalArrays, numExt) &&
        !isCaptureSafeInPlaceDpaV2(slots[s], outputSlots, totalOutputSlots, externalArrays, numExt) &&
        !isCaptureSafeStatelessDpaV2(slots[s], outputSlots, totalOutputSlots, externalArrays, numExt)) {
      DSP_DIAG(SEGMENT,
               "isGapRangeCaptureSafe [%d-%d] UNSAFE: slot=%d op='%s' has OP_TRAIT_ATTENTION "
               "(effective=live_gap)",
               startSlot, endSlot, s, slots[s].ident.opName.c_str());
      return false;
    }
    if (blockExtWorkspace && usesExternalWorkspace) {
      DSP_DIAG(SEGMENT,
               "isGapRangeCaptureSafe [%d-%d] UNSAFE: slot=%d op='%s' has OP_TRAIT_EXTERNAL_WORKSPACE "
               "(effective=live_gap)",
               startSlot, endSlot, s, slots[s].ident.opName.c_str());
      return false;
    }
    if (usesExternalWorkspace) {
      externalWorkspaceSlots++;
      if (firstExternalWorkspaceSlot < 0) firstExternalWorkspaceSlot = s;
    }
    // A non-fully-writing slot (reduce, scatter, a beta-reading matmul) is still capture-safe
    // if it needsPrezero(): collectBatchZeroTargets is gap-slot-only and keys on exactly that
    // predicate, so it already memsets this slot's output fresh via cudaMemsetAsync before
    // every single composite replay (see NativeDynamicShapePlan_batchzero.cu) -- the zero
    // lands inside the captured graph, not as a host-side side channel, so capture/replay stays
    // intact and this gap range does not need to be demoted to live (uncaptured) execution.
    // Only a slot excluded from needsPrezero() for a reason OTHER than aliasesInput/
    // frozenConstantSlot (already continue'd above) -- i.e. isInPlaceFused() or a fused-chain
    // tail, whose output is zeroed (or deliberately left unzeroed) by the fusion host instead --
    // is genuinely uncovered here and must still force the range live.
    if (!slots[s].isFullyWriting() && !slots[s].needsPrezero()) {
      DSP_DIAG(SEGMENT,
               "isGapRangeCaptureSafe [%d-%d] UNSAFE: slot=%d op='%s' isFullyWriting=false "
               "needsPrezero=false (not covered by batch-zero)",
               startSlot, endSlot, s, slots[s].ident.opName.c_str());
      return false;
    }
  }
  (void)computeSlots;
  (void)externalWorkspaceSlots;
  (void)firstExternalWorkspaceSlot;
  return true;
}

static ReplaySchedule buildCompositeReplaySchedule(const GraphSegment& seg,
                                                  NativeSlot* slots,
                                                  NDArray** outputSlots,
                                                  int totalOutputSlots,
                                                  TritonGraphBackend* tritonBackend) {
 ReplaySchedule schedule;
 auto gap_slots = tritonBackend->getGapSlots(seg, slots, outputSlots, totalOutputSlots);

 int totalSegSlots = seg.def.endSlot - seg.def.startSlot + 1;
 DSP_DIAG(SEGMENT,
          "buildCompositeReplaySchedule ENTER: seg[%d-%d] totalSlots=%d gapSlots=%d islandSlots=%d firstSlotIsGap=%d",
          seg.def.startSlot, seg.def.endSlot, totalSegSlots,
          static_cast<int>(gap_slots.size()),
          totalSegSlots - static_cast<int>(gap_slots.size()),
          (gap_slots.find(seg.def.startSlot) != gap_slots.end()) ? 1 : 0);

 int islandIdx = 0;
 int rangeStart = seg.def.startSlot;
 bool inIsland = (gap_slots.find(seg.def.startSlot) == gap_slots.end());

 // An island whose every slot was marked capture-elided dead shape metadata
 // (or frozen constant) intentionally launches zero kernels during CUDA graph
 // capture (TritonGraphBackend_execute.cu) and has no live output consumers.
 // Emitting a REPLAY_UNIT_TRITON_ISLAND for it opens a 0-node merged capture
 // group whenever it is flanked by live gaps, causing COMPOSITE_CAPTURE_FAILED.
 auto isAllCaptureElidedIsland = [&](int startSlot, int endSlot) -> bool {
   if (seg.compilationAudit.empty() || startSlot > endSlot) return false;
   bool sawElided = false;
   for (int s = startSlot; s <= endSlot; ++s) {
     const int auditOff = s - seg.def.startSlot;
     if (auditOff >= 0 &&
         static_cast<size_t>(auditOff) < seg.compilationAudit.size() &&
         seg.compilationAudit[static_cast<size_t>(auditOff)].slotIndex == s &&
         (seg.compilationAudit[static_cast<size_t>(auditOff)].reason ==
              "capture-elided dead shape-metadata slot" ||
          seg.compilationAudit[static_cast<size_t>(auditOff)].reason ==
              "capture-elided frozen constant slot")) {
       sawElided = true;
       continue;
     }
     if (slots[s].frozenConstantSlot()) continue;
     return false;
   }
   return sawElided;
 };

 for (int slot = seg.def.startSlot; slot <= seg.def.endSlot + 1; slot++) {
   bool isGap = (slot <= seg.def.endSlot && gap_slots.find(slot) != gap_slots.end());
   bool atBoundary = (slot > seg.def.endSlot) || (inIsland && isGap) || (!inIsland && !isGap);

   if (atBoundary && slot > rangeStart) {
     if (inIsland) {
       if (isAllCaptureElidedIsland(rangeStart, slot - 1)) {
         DSP_DIAG_SEG(SEGMENT, rangeStart,
                      "compositeReplaySchedule SKIP_ELIDED_ISLAND startSlot=%d endSlot=%d segParent=[%d-%d]",
                      rangeStart, slot - 1, seg.def.startSlot, seg.def.endSlot);
       } else {
         DSP_DIAG_SEG(SEGMENT, rangeStart,
                      "compositeReplaySchedule UNIT kind=ISLAND islandBefore=%d startSlot=%d endSlot=%d segParent=[%d-%d]",
                      islandIdx, rangeStart, slot - 1, seg.def.startSlot, seg.def.endSlot);
         schedule.units.emplace_back(REPLAY_UNIT_TRITON_ISLAND, rangeStart, slot - 1, islandIdx++);
       }
     } else {
       DSP_DIAG_SEG(SEGMENT, rangeStart,
                    "compositeReplaySchedule UNIT kind=GAP startSlot=%d endSlot=%d segParent=[%d-%d]",
                    rangeStart, slot - 1, seg.def.startSlot, seg.def.endSlot);
       schedule.units.emplace_back(REPLAY_UNIT_GAP, rangeStart, slot - 1, -1);
     }
     rangeStart = slot;
     inIsland = !isGap;
   }
   // If at seg.def.endSlot+1 boundary with pending range, the loop above handles it
   if (slot == seg.def.endSlot + 1 && rangeStart <= seg.def.endSlot) {
     if (inIsland) {
       if (isAllCaptureElidedIsland(rangeStart, seg.def.endSlot)) {
         DSP_DIAG_SEG(SEGMENT, rangeStart,
                      "compositeReplaySchedule SKIP_ELIDED_ISLAND-tail startSlot=%d endSlot=%d segParent=[%d-%d]",
                      rangeStart, seg.def.endSlot, seg.def.startSlot, seg.def.endSlot);
       } else {
         DSP_DIAG_SEG(SEGMENT, rangeStart,
                      "compositeReplaySchedule UNIT kind=ISLAND-tail islandBefore=%d startSlot=%d endSlot=%d segParent=[%d-%d]",
                      islandIdx, rangeStart, seg.def.endSlot, seg.def.startSlot, seg.def.endSlot);
         schedule.units.emplace_back(REPLAY_UNIT_TRITON_ISLAND, rangeStart, seg.def.endSlot, islandIdx++);
       }
     } else {
       DSP_DIAG_SEG(SEGMENT, rangeStart,
                    "compositeReplaySchedule UNIT kind=GAP-tail startSlot=%d endSlot=%d segParent=[%d-%d]",
                    rangeStart, seg.def.endSlot, seg.def.startSlot, seg.def.endSlot);
       schedule.units.emplace_back(REPLAY_UNIT_GAP, rangeStart, seg.def.endSlot, -1);
     }
   }
 }

 // A consecutive Triton gap is a scheduling boundary, not a capturability
 // boundary. One live-only op (for example attention or an external-workspace
 // matmul) must not force otherwise capture-safe glue before it to execute
 // live as well. Refine mixed gaps into maximal ranges that preserve the
 // existing isGapRangeCaptureSafe() policy exactly.
 //
 // This deliberately does not reclassify any slot: a range is emitted as
 // capture-safe only when the same guard used by merged capture accepts the
 // complete range. Unsafe slots remain ordinary REPLAY_UNIT_GAP units.
 {
   const bool mergeViews =
       Environment::getInstance().triton().mergedCaptureThroughViews();
   std::vector<ReplayScheduleUnit> refined;
   refined.reserve(schedule.units.size());

   for (const auto& unit : schedule.units) {
     if (unit.kind != REPLAY_UNIT_GAP ||
         isGapRangeCaptureSafe(slots, unit.startSlot, unit.endSlot, mergeViews)) {
       refined.push_back(unit);
       continue;
     }

     int runStart = unit.startSlot;
     while (runStart <= unit.endSlot) {
       const bool runCaptureSafe =
           isGapRangeCaptureSafe(slots, runStart, runStart, mergeViews);
       int runEnd = runStart;

       while (runEnd < unit.endSlot) {
         const int candidateEnd = runEnd + 1;
         bool candidateMatches;
         if (runCaptureSafe) {
           candidateMatches =
               isGapRangeCaptureSafe(slots, runStart, candidateEnd, mergeViews);
         } else {
           candidateMatches =
               !isGapRangeCaptureSafe(slots, candidateEnd, candidateEnd, mergeViews);
         }
         if (!candidateMatches) break;
         runEnd = candidateEnd;
       }

       DSP_DIAG_SEG(SEGMENT, runStart,
                    "compositeReplaySchedule REFINED_GAP [%d-%d] from=[%d-%d] captureSafe=%d",
                    runStart, runEnd, unit.startSlot, unit.endSlot,
                    runCaptureSafe ? 1 : 0);
       refined.emplace_back(REPLAY_UNIT_GAP, runStart, runEnd, -1);
       runStart = runEnd + 1;
     }
   }

   schedule.units = std::move(refined);
 }

 // ── Gap classification: mark capture-safe gaps ──────────────────────
 // A gap is capture-safe iff ALL its slots are zero-copy metadata ops
 // (views, identity, frozen constants) — OR the gap contains compute ops
 // that launch CUDA kernels without allocating memory.
 //
 // When mergedCaptureThroughViews is enabled, gaps are classified as
 // Gap capturability is queried on-demand via isGapRangeCaptureSafe()
 // at the point of use — no cached isCaptureSafe flag to get out of sync.
 if (DSP_DIAG_ENABLED(SEGMENT)) {
   bool mv = Environment::getInstance().triton().mergedCaptureThroughViews();
   for (auto& unit : schedule.units) {
     if (unit.kind != REPLAY_UNIT_GAP) continue;
     DSP_DIAG_SEG(SEGMENT, unit.startSlot,
                  "compositeReplaySchedule GAP [%d-%d] captureSafe=%d",
                  unit.startSlot, unit.endSlot,
                  isGapRangeCaptureSafe(slots, unit.startSlot, unit.endSlot, mv) ? 1 : 0);
   }
 }

 // Pre-allocate replay handles for each island
 schedule.compositeReplayHandles.resize(schedule.units.size());

 // Exit summary: count islands vs gaps in the final schedule
 {
   int nIslands = 0, nGaps = 0;
   for (const auto& u : schedule.units) {
     if (u.kind == REPLAY_UNIT_TRITON_ISLAND) nIslands++;
     else nGaps++;
   }
   DSP_DIAG(SEGMENT,
            "buildCompositeReplaySchedule EXIT: seg[%d-%d] schedule units=%d (islands=%d gaps=%d) "
            "compositeHandlesAllocated=%d",
            seg.def.startSlot, seg.def.endSlot,
            static_cast<int>(schedule.units.size()), nIslands, nGaps,
            static_cast<int>(schedule.compositeReplayHandles.size()));
 }

 return schedule;
}
#endif  // HAVE_TRITON

thread_local const NativeDynamicShapePlan* tl_verifiedSlotHashPlan = nullptr;
thread_local int tl_verifiedSlotHashStartSlot = -1;
thread_local int tl_verifiedSlotHashEndSlot = -1;
thread_local LongType tl_verifiedSlotHashValue = 0;

Status NativeDynamicShapePlan::compositeReplay(
    GraphSegment& seg, ReplaySchedule& sched,
    NDArray** externalArrays, int numExt, void* stream) {

  using Clock = std::chrono::high_resolution_clock;
  auto t0 = executionTimingEnabled_ ? Clock::now() : Clock::time_point{};

  // Admission must supply an executable schedule, never a cleared capture.
  // An empty schedule is not a successful replay of a non-empty segment.
  if (sched.units.empty()) {
    return setGpuBackendFailureDetail(seg, "composite replay admitted an empty schedule");
  }

  // Entry: log unit count and type breakdown so the replay trace is self-contained.
  if (DSP_DIAG_ENABLED(EXECUTE)) {
    int nIslands = 0, nGaps = 0, nMergedLeaders = 0;
    for (const auto& u : sched.units) {
      if (u.kind == REPLAY_UNIT_TRITON_ISLAND) nIslands++;
      else nGaps++;
      if (u.isMergedLeader) nMergedLeaders++;
    }
    DSP_DIAG(EXECUTE,
             "COMPOSITE_REPLAY_ENTRY: seg[%d-%d] units=%d (islands=%d gaps=%d) "
             "mergedGroups=%d mergedLeaders=%d execCount=%d planPhase=%s",
             seg.def.startSlot, seg.def.endSlot,
             static_cast<int>(sched.units.size()), nIslands, nGaps,
             static_cast<int>(sched.mergedReplayHandles.size()), nMergedLeaders,
             seg.exec.executionCount, planLifecycle_.displayName());
  }

  // Phase assertion: compositeReplay MUST be called in SHAPES_FROZEN or later.
  // Calling during SLOT_BY_SLOT means shapes aren't stable and graph replay is unsafe.
  if (planLifecycle_.isSlotBySlot()) {
    DSP_DIAG(EXECUTE, "PHASE_VIOLATION: compositeReplay called in phase %s, "
                      "requires >= SHAPES_FROZEN. seg[%d-%d] execCount=%d",
             planLifecycle_.displayName(), seg.def.startSlot, seg.def.endSlot, executeCount_);
    REQUIRE_TRUE(false, 0,
                 "DSP phase contract violation: compositeReplay requires phase >= SHAPES_FROZEN "
                 "for seg[%d-%d].", seg.def.startSlot, seg.def.endSlot);
  }

  // ADR-0145 fast-replay gap fix: re-validate the checkIndices / cache-position /
  // band-bound guards on EVERY composite replay call, unconditionally —
  // independent of useFastReplay/needsArgRefresh (computed further below)
  // and of gapSlotsExecutedSinceArgCopy (checked per-unit, further still).
  // Neither of those gates tracks whether a placeholder's VALUE changed,
  // only whether its buffer ADDRESS did; a value can change every call while
  // staged into the same stable address. externalArrays here is this call's
  // own raw parameter; the guards read only host-actual values, with no
  // coherence call, and leave device-resident ones to the device record, so
  // no sync is introduced. See the method's own declaration comment
  // (NativeDynamicShapePlan.h) and definition comment
  // (impl/NativeDynamicShapePlan.cpp) for the full rationale.
  {
    const Status guardStatus =
        checkExternalInputRuntimeGuardsForReplay(seg, externalArrays, numExt);
    if (guardStatus != Status::OK) return guardStatus;
  }

  auto cudaStr = (stream != nullptr) ? *static_cast<cudaStream_t*>(stream) : nullptr;

#if HAVE_TRITON
  auto* cachedTritonBackend = dynamic_cast<TritonGraphBackend*>(seg.resolvedGraphBackend);
#else
  void* cachedTritonBackend = nullptr;
#endif

  // Classify schedule once per stable ReplaySchedule layout: when all units belong
  // to merged CUDA graphs (no unmerged REPLAY_UNIT_GAP), we can skip live-gap-only
  // host setup (cast-cache index reset, cuBLAS stream/workspace binding, gap prezero,
  // and scanning non-leader units).
  bool hasUnmergedGapUnits = false;
  int singleMergedLeaderIndex = -1;
  {
    struct CompositeScheduleFastMeta {
      const ReplaySchedule* schedPtr = nullptr;
      const void* unitsData = nullptr;
      size_t unitsSize = 0;
      size_t mergedCount = 0;
      size_t slotRangesSize = 0;
      const GraphReplayHandle* firstHandle = nullptr;
      int firstMgId = -2;
      int lastMgId = -2;
      bool hasUnmergedGap = true;
      int singleLeaderIdx = -1;
    };
    static thread_local CompositeScheduleFastMeta tl_schedMeta[16];
    static thread_local size_t tl_schedMetaCursor = 0;
    const auto* uData = sched.units.data();
    const size_t uSize = sched.units.size();
    const size_t mCount = sched.mergedReplayHandles.size();
    const size_t rSize = sched.mergedGroupSlotRanges.size();
    const GraphReplayHandle* h0 = mCount > 0 ? sched.mergedReplayHandles[0].get() : nullptr;
    const int fMg = uSize > 0 ? sched.units.front().mergedGroupId : -2;
    const int lMg = uSize > 0 ? sched.units.back().mergedGroupId : -2;
    bool hit = false;
    for (size_t i = 0; i < 16; ++i) {
      const auto& e = tl_schedMeta[i];
      if (e.schedPtr == &sched && e.unitsData == uData && e.unitsSize == uSize &&
          e.mergedCount == mCount && e.slotRangesSize == rSize && e.firstHandle == h0 &&
          e.firstMgId == fMg && e.lastMgId == lMg) {
        hasUnmergedGapUnits = e.hasUnmergedGap;
        singleMergedLeaderIndex = e.singleLeaderIdx;
        hit = true;
        break;
      }
    }
    if (!hit) {
      int activeUnits = 0;
      int leaderIdx = -1;
      for (size_t i = 0; i < uSize; ++i) {
        const auto& u = uData[i];
        if (u.mergedGroupId >= 0) {
          if (u.isMergedLeader) {
            ++activeUnits;
            leaderIdx = static_cast<int>(i);
          }
        } else {
          ++activeUnits;
          if (u.kind == REPLAY_UNIT_GAP) hasUnmergedGapUnits = true;
        }
      }
      if (!hasUnmergedGapUnits && activeUnits == 1 && leaderIdx >= 0) {
        singleMergedLeaderIndex = leaderIdx;
      }
      auto& slot = tl_schedMeta[tl_schedMetaCursor++ & 15u];
      slot.schedPtr = &sched;
      slot.unitsData = uData;
      slot.unitsSize = uSize;
      slot.mergedCount = mCount;
      slot.slotRangesSize = rSize;
      slot.firstHandle = h0;
      slot.firstMgId = fMg;
      slot.lastMgId = lMg;
      slot.hasUnmergedGap = hasUnmergedGapUnits;
      slot.singleLeaderIdx = singleMergedLeaderIndex;
    }
  }

  // Reset cast cache indices only when unmerged gap matmuls can run on replay.
  if (hasUnmergedGapUnits) {
    if (!dsp_disable_cast_hwm() &&
        !sched.mergedReplayHandles.empty() &&
        (sched.mergedCastHwmA > 0 || sched.mergedCastHwmB > 0)) {
      MmulHelper::resetCastCacheIndicesTo(sched.mergedCastHwmA, sched.mergedCastHwmB);
    } else {
      MmulHelper::resetCastCacheIndices();
    }
  }

  // ── cuBLAS workspace for replay gap ops ────────────────────────────────
  // Only needed when unmerged gap ops can run outside merged CUDA graphs.
  bool skipWorkspace = !hasUnmergedGapUnits ||
                       (!sched.mergedReplayHandles.empty() && !dsp_disable_workspace_skip());
  struct CublasWorkspaceReplayGuard {
    void* prevPtr;
    size_t prevSize;
    CublasWorkspaceReplayGuard(NativeDynamicShapePlan* p, bool skipWs)
        : prevPtr(tl_cublasWorkspacePtr), prevSize(tl_cublasWorkspaceSize) {
      if (!skipWs && sd::Environment::getInstance().cublasCaptureWorkspace()) {
        p->setCublasWorkspaceForWarmup();  // Same workspace as capture
      }
      // When skipWs is true, leave tl_cublasWorkspacePtr at its previous
      // value (typically nullptr after restoreCublasWorkspaceAfterCapture).
    }
    ~CublasWorkspaceReplayGuard() {
      tl_cublasWorkspacePtr = prevPtr;
      tl_cublasWorkspaceSize = prevSize;
    }
  } cublasWsGuard(this, skipWorkspace);

  // Per-step deduplication: access the active PlanExecutionContext to avoid
  // repeating plan-level operations (ext input sync, cross-stream ordering,
  // input address hashing) once per segment when we have 14+ segments.
  // compositeReplay runs inside execute(), so the context MUST be set.
  auto* execCtx = static_cast<PlanExecutionContext*>(activeExecutionContext());
  assert(execCtx != nullptr && "compositeReplay called outside execute() — activeExecCtx_ is null");

  // ── Unified pre-replay sync ─────────────────────────────────────────────
  // Cross-stream ordering, H2D variable input sync, and staging buffer D2D
  // are all handled by performPreReplaySync(). MUST be called BEFORE the
  // gap-stream override below — cross-stream sync reads the real default
  // stream via getCudaStream(). With the override active, getCudaStream()
  // returns cudaStr, making the cross-stream sync a no-op.
  // A plan without external inputs stages nothing: its input array may be null.
  DspStagingSyncResult syncResult = performPreReplaySync(
      externalArrays, numExt, stream, "compositeReplay");
  if (!syncResult.ok() || (numExt > 0 && syncResult.effectiveExternals == nullptr)) {
    DSP_DIAG(EXECUTE,
             "compositeReplay: input staging failed status=%d cudaError=%d — aborting",
             static_cast<int>(syncResult.status), syncResult.cudaError);
    return setGpuBackendFailureDetail(
        seg, "composite replay input staging failed: syncStatus=" +
                 std::to_string(static_cast<int>(syncResult.status)) +
                 ", cudaError=" + std::to_string(syncResult.cudaError) +
                 " (" + cudaGetErrorString(
                     static_cast<cudaError_t>(syncResult.cudaError)) + ")");
  }
  NDArray** effectiveExternals = syncResult.effectiveExternals;
  auto tPreSynced = executionTimingEnabled_ ? Clock::now() : Clock::time_point{};

  // ── Gap-stream unification ─────────────────────────────────────────────
  // Redirect LaunchContext::getCudaStream() to return cudaStr for the
  // duration of compositeReplay. This makes gap ops (matmul, reshape, etc.)
  // run on the same CUDA stream as Triton island graph replay, eliminating
  // all cross-stream event syncs (28 cudaEventRecord + cudaStreamWaitEvent
  // calls per segment per step with 14 islands). The cross-stream sync
  // guards below become no-ops because gapStream == cudaStr.
  // RAII: restored automatically on any exit path (early return, exception).
  struct GapStreamGuard {
    cudaStream_t prev;
    GapStreamGuard(cudaStream_t s) : prev(tl_dspGapStream) { tl_dspGapStream = s; }
    ~GapStreamGuard() { tl_dspGapStream = prev; }
  } gapStreamGuard(cudaStr);

  // Set DSP execution stream for async H2D copies
  sd::graph::DspStreamGuard dspStreamGuard(cudaStr);

  // ── Ext input sync + staging ──────────────────────────────────────────
  // H2D variable input sync and staging D2D are handled by
  // performPreReplaySync() above (before gap stream guard). effectiveExternals
  // already points to staging buffers (if active) or raw externals.
  //
  // Diagnostic-only: fingerprint + KV-stale detection (gated behind DSP_DIAG).
  // FULL level only — syncToHost() + FNV hash of entire variable inputs is O(data_size)
  // and blocks the GPU pipeline. Adds ~10-20ms per decode step.
  if (!planLifecycle_.isSlotBySlot() && !externalInputIsVariable_.empty() &&
      DspDiagnostics::getInstance().isEnabled(DSP_DIAG_EXECUTE) &&
      DspDiagnostics::getInstance().getLevel() >= DSP_LEVEL_FULL) {
    // Fingerprint variable inputs at replay entry.
    fingerprintVariableInputs(externalArrays, numExt, externalInputIsVariable_,
                              externalInputNames_, "replay-entry", seg.exec.executionCount);

    // KV-cache mutation detection: if ALL variable inputs have identical
    // fingerprints to the previous step, KV caches may not be updating.
    std::unordered_map<int, uint64_t> currentFingerprints;
    bool anyVariable = false;
    bool allMatch = true;

    for (int ei = 0; ei < numExt; ei++) {
      if (externalArrays[ei] == nullptr) continue;
      if (ei >= static_cast<int>(externalInputIsVariable_.size()) ||
          !externalInputIsVariable_[ei]) continue;

      anyVariable = true;
      NDArray* arr = externalArrays[ei];
      auto* db = arr->dataBuffer();
      uint64_t h = 0xcbf29ce484222325ULL;  // FNV-1a offset basis
      if (db != nullptr) {
        // Content-identity key, not address: ensureAndSyncStagingBuffers keeps
        // staging addresses stable for the plan's lifetime by design, so a
        // steady-state KV cache that is updated in place (same address, same
        // length, same isSpecialActual bi-actual state every step) previously
        // fingerprinted identically every step regardless of whether the
        // captured graph actually wrote new data — a permanent false positive.
        // (contentGeneration(), lastWriteTick()) is the framework's dedicated
        // per-content version key (see DataBuffer.h) and is bumped by
        // tickWriteDevice()/writeSpecial() on every device write the replay
        // performs on this buffer, so it changes exactly when the content does.
        h ^= static_cast<uint64_t>(db->contentGeneration());
        h *= 0x100000001b3ULL;
        h ^= static_cast<uint64_t>(db->lastWriteTick());
        h *= 0x100000001b3ULL;
        h ^= static_cast<uint64_t>(arr->lengthOf());
        h *= 0x100000001b3ULL;
      }
      currentFingerprints[ei] = h;

      auto prev = execCtx->prevVariableFingerprints.find(ei);
      if (prev != execCtx->prevVariableFingerprints.end() && prev->second != h) {
        allMatch = false;
      } else if (prev == execCtx->prevVariableFingerprints.end()) {
        allMatch = false;
      }
    }

    if (anyVariable && allMatch && !execCtx->prevVariableFingerprints.empty()) {
      DSP_DIAG(EXECUTE,
               "KV_CACHE_STALE_WARNING: seg[%d-%d] execCount=%d — ALL variable external "
               "inputs have identical fingerprints to the previous step. "
               "KV caches may not be updating between decode steps. "
               "numVariableInputs=%d",
               seg.def.startSlot, seg.def.endSlot, seg.exec.executionCount,
               static_cast<int>(currentFingerprints.size()));
      for (auto& kv : currentFingerprints) {
        const char* name = (kv.first < static_cast<int>(externalInputNames_.size()))
                           ? externalInputNames_[kv.first].c_str() : "?";
        DSP_DIAG(EXECUTE,
                 "  KV_CACHE_STALE: ext[%d] name='%s' fingerprint=0x%016llx (unchanged)",
                 kv.first, name, static_cast<unsigned long long>(kv.second));
      }
    }

    execCtx->prevVariableFingerprints = std::move(currentFingerprints);
  }

  // Diagnostic: staging buffer metadata only. Value dumps would require host
  // visibility and would block the GPU pipeline.
  if (DSP_DIAG_ENABLED(VERIFY) &&
      DspDiagnostics::getInstance().getLevel() >= DSP_LEVEL_FULL &&
      !cachedVariableExtIndices_.empty() && effectiveExternals_ != nullptr) {
    for (int vi : cachedVariableExtIndices_) {
      if (vi >= numExt) continue;
      NDArray* staging = effectiveExternals_[vi];
      NDArray* original = externalArrays[vi];
      if (staging == nullptr || staging->isEmpty()) continue;
      void* stagingBuf = staging->dataBuffer() != nullptr ? staging->dataBuffer()->special() : nullptr;
      void* origBuf = (original != nullptr && original->dataBuffer() != nullptr)
                          ? original->dataBuffer()->special() : nullptr;
      const char* name = (vi < static_cast<int>(externalInputNames_.size()))
                         ? externalInputNames_[vi].c_str() : "?";
      DSP_DIAG(VERIFY, "STAGING_D2D_CHECK: ext[%d] name='%s' stagingBuf=%p origBuf=%p "
               "bytes=%zu execCount=%d (async path: value dump skipped)",
               vi, name, stagingBuf, origBuf,
               static_cast<size_t>(staging->lengthOf()) * staging->sizeOfT(),
               seg.exec.executionCount);
    }
  }

  // Defensive address-drift checks: validate that external input and slot output
  // addresses haven't changed since the arg table was last synced. If drift is
  // detected with merged CUDA graph handles present, this is a LIFECYCLE ERROR —
  // merged graphs have device addresses baked in and cannot be patched. The graph
  // must be invalidated and re-captured. Drift with only Triton arg-table replay
  // is recoverable via refresh.
  //
  // OPTIMIZATION: Once addresses have been confirmed stable for kAddrStableSkipThreshold
  // consecutive steps, skip the expensive O(N) hash computation (N = total slot inputs
  // in segment, typically 2500+). Only recheck every kAddrRecheckInterval steps as a
  // safety net. This is safe because:
  //   1. Staging buffers provide pointer stability after capture by design
  //   2. Shape freeze prevents reallocation
  //   3. Legitimate address changes go through invalidation paths that reset counters
  //   4. Merged CUDA graphs would crash on drift anyway (baked-in addresses)
  //   4. Merged CUDA graphs would crash on drift anyway (baked-in addresses)
  //
  // Staging buffers (ensureAndSyncStagingBuffers) isolate merged CUDA graphs
  // from external address drift: graphs were captured against staging buffer
  // addresses which are stable for plan lifetime. The skip optimization is
  // therefore safe even with merged graphs.
  static constexpr int kAddrStableSkipThreshold = 3;
  static constexpr int kAddrRecheckInterval = 64;
  bool driftDetected = false;
  // Established below: the external-input address key and the output-slot
  // address hash each either matched the captured value or were skipped under
  // the stable-address policy. slotHashComputed: the slot hash was recomputed.
  bool inputAddressesVerified = false;
  bool slotAddressesVerified = false;
  bool slotHashComputed = false;
  const bool mergedAddressValidationRequired =
      !sched.mergedReplayHandles.empty() && seg.exec.needsArgRefresh();
  if ((!seg.exec.needsArgRefresh() || mergedAddressValidationRequired) &&
      seg.exec.capturedInputAddrKey != 0) {
    // Skip the O(N) hash when addresses have been stable for multiple consecutive steps.
    // Periodic recheck (every kAddrRecheckInterval steps) catches pathological cases.
    // When device-managed external inputs (e.g. static KV caches) are present, validate
    // ONLY those device-managed entries on steady-state steps (keeping 100% exact per-step
    // drift detection on every KV/state buffer while skipping hundreds of immutable weights).
    const bool stableWindow =
        !mergedAddressValidationRequired &&
        (seg.exec.addrKeyStableCount >= kAddrStableSkipThreshold) &&
        ((seg.exec.executionCount % kAddrRecheckInterval) != 0);
    const bool hasManagedExt = hasDeviceManagedExternalInputs(effectiveExternals, numExt);
    bool skipAddrCheck = stableWindow && !hasManagedExt;
    if (skipAddrCheck) {
      seg.exec.addrKeyStableCount++;
      inputAddressesVerified = true;
    } else {
    struct ScopedManagedOnlyAddrKey {
      bool prev;
      explicit ScopedManagedOnlyAddrKey(bool enable) : prev(tl_addrKeyVerifyManagedOnly) {
        tl_addrKeyVerifyManagedOnly = enable;
      }
      ~ScopedManagedOnlyAddrKey() { tl_addrKeyVerifyManagedOnly = prev; }
    } managedOnlyGuard(stableWindow && hasManagedExt);
    LongType currentAddrKey = computeSegmentInputAddrKey(seg, effectiveExternals, numExt);
    if (currentAddrKey != seg.exec.capturedInputAddrKey) {
      driftDetected = true;
      seg.exec.markArgsStale();

      // Trace which specific external inputs drifted
      DSP_DIAG(EXECUTE,
               "EXT_INPUT_REBIND_DETECTED: seg[%d-%d] addrKey current=%lld captured=%lld execCount=%d",
               seg.def.startSlot, seg.def.endSlot,
               (long long)currentAddrKey, (long long)seg.exec.capturedInputAddrKey,
               seg.exec.executionCount);
      // Detailed per-ext-input trace (first 20 unique ext inputs only to avoid log flood)
      {
        int traceCount = 0;
        std::unordered_set<int> seen;
        for (int i = seg.def.startSlot; i <= seg.def.endSlot && traceCount < 20; i++) {
          if (i >= numSlots_) break;
          auto& slot = slots_[i];
          // External inputs are encoded as negative indices in inputSourceIndices: -(idx+1)
          for (int wi = 0; wi < slot.wiring.numInputs && traceCount < 20; wi++) {
            int srcIdx = slot.wiring.inputSourceIndices[wi];
            if (srcIdx < 0) {
              int extIdx = -(srcIdx + 1);
              if (extIdx >= 0 && extIdx < numExt && seen.find(extIdx) == seen.end()) {
                seen.insert(extIdx);
                void* buf = dspObservedBuffer(effectiveExternals[extIdx]);
                DSP_DIAG(EXECUTE,
                         "  DRIFT_TRACE: extIdx=%d name='%s' currentBuf=%p",
                         extIdx,
                         (extIdx < static_cast<int>(externalInputNames_.size())
                          ? externalInputNames_[extIdx].c_str() : "?"),
                         buf);
                traceCount++;
              }
            }
          }
        }
      }
    } else {
      seg.exec.addrKeyStableCount++;
      inputAddressesVerified = true;
    }
    } // end !skipAddrCheck
  }

  if (!driftDetected &&
      (!seg.exec.needsArgRefresh() || mergedAddressValidationRequired) &&
      seg.exec.capturedSlotAddrHash != 0) {
    // Same skip optimization for slot address hash (O(slotRange) per step).
    // Staging buffers isolate merged graphs from external address drift, so
    // the skip threshold works correctly regardless of merged graph presence.
    const bool alreadyVerifiedByFastPath =
        !mergedAddressValidationRequired &&
        tl_verifiedSlotHashPlan == this &&
        tl_verifiedSlotHashStartSlot == seg.def.startSlot &&
        tl_verifiedSlotHashEndSlot == seg.def.endSlot &&
        tl_verifiedSlotHashValue == seg.exec.capturedSlotAddrHash;
    bool skipSlotCheck = alreadyVerifiedByFastPath ||
                         (!mergedAddressValidationRequired &&
                          (seg.exec.slotAddrStableCount >= kAddrStableSkipThreshold) &&
                          ((seg.exec.executionCount % kAddrRecheckInterval) != 0));
    if (skipSlotCheck) {
      seg.exec.slotAddrStableCount++;
      slotAddressesVerified = true;
    } else {
    slotHashComputed = true;
    LongType currentSlotHash = dspObservedSlotAddrHash(
        slots_, numSlots_, outputSlots_, seg.def.startSlot, seg.def.endSlot,
        totalOutputSlots_);
    if (currentSlotHash != seg.exec.capturedSlotAddrHash) {
      driftDetected = true;
      seg.exec.markArgsStale();

      DSP_DIAG(EXECUTE,
               "SLOT_ADDR_DRIFT_DETECTED: seg[%d-%d] hash current=0x%llx captured=0x%llx execCount=%d",
               seg.def.startSlot, seg.def.endSlot,
               (long long)currentSlotHash, (long long)seg.exec.capturedSlotAddrHash,
               seg.exec.executionCount);
      // Trace first 20 non-null slots to identify the drifting output
      {
        int traceCount = 0;
        dsp::forEachSegmentOutputSlot(
            slots_, numSlots_, seg.def.startSlot, seg.def.endSlot,
            totalOutputSlots_, [&](int, int outputSlot, int) {
              if (traceCount >= 20 || outputSlots_[outputSlot] == nullptr) return;
              void* buf = dspObservedBuffer(outputSlots_[outputSlot]);
              DSP_DIAG(EXECUTE, "  SLOT_DRIFT_TRACE: outputSlot=%d buf=%p len=%lld",
                       outputSlot, buf,
                       (long long)outputSlots_[outputSlot]->lengthOf());
              traceCount++;
            });
      }
    } else {
      seg.exec.slotAddrStableCount++;
      slotAddressesVerified = true;
    }
    } // end !skipSlotCheck
  }

  // GDR_DRIFT_TRIPWIRE: the wiring-walk hash (computeSegmentSlotAddrHash) visits
  // only slots reachable via op output wiring. If wiring is incomplete at this
  // point (null outputSlotIndices after a boundary clear / plan rebuild), the
  // hash degenerates to the bare FNV offset basis and "validates" as stable —
  // letting fast replay proceed against never-rechecked baked addresses.
  // Fail closed: a visited-slot count of zero over a non-empty op range means we
  // have NO drift information, so force a refresh instead of trusting the hash.
  // The tripwire checks that the slot hash covered the segment's output slots.
  // It depends only on the static wiring, so it runs when the hash was computed.
  if (!driftDetected && slotHashComputed &&
      (!seg.exec.needsArgRefresh() || mergedAddressValidationRequired) &&
      seg.exec.capturedSlotAddrHash != 0) {
    // Wiring is immutable for a given (plan, slots_, numSlots_, startSlot, endSlot),
    // so cache a passing static-wiring check to avoid walking 800-1500+ slots every step.
    struct VerifiedWiringRange {
      const NativeDynamicShapePlan* plan = nullptr;
      const NativeSlot* slotsPtr = nullptr;
      int numSlots = 0;
      int startSlot = 0;
      int endSlot = 0;
    };
    struct VerifiedWiringKey {
      const NativeDynamicShapePlan* plan;
      int startSlot;
      int endSlot;
      bool operator==(const VerifiedWiringKey& o) const {
        return plan == o.plan && startSlot == o.startSlot && endSlot == o.endSlot;
      }
    };
    struct VerifiedWiringHash {
      size_t operator()(const VerifiedWiringKey& k) const {
        size_t h = reinterpret_cast<uintptr_t>(k.plan);
        h ^= (static_cast<size_t>(k.startSlot) * 2654435761ULL) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
        h ^= (static_cast<size_t>(k.endSlot) * 2246822519ULL) + (h << 6) + (h >> 2);
        return h;
      }
    };
    static thread_local std::unordered_map<VerifiedWiringKey, VerifiedWiringRange, VerifiedWiringHash>
        tl_verifiedWiringRanges;
    const VerifiedWiringKey vwKey{this, seg.def.startSlot, seg.def.endSlot};
    bool wiringAlreadyVerified = false;
    auto vwIt = tl_verifiedWiringRanges.find(vwKey);
    if (vwIt != tl_verifiedWiringRanges.end()) {
      const auto& vw = vwIt->second;
      if (vw.slotsPtr == slots_ && vw.numSlots == numSlots_) {
        wiringAlreadyVerified = true;
      }
    }
    if (!wiringAlreadyVerified) {
      int visitedSlots = 0;
      int wiringNullSlots = 0;
      dsp::forEachSegmentOutputSlot(
          slots_, numSlots_, seg.def.startSlot, seg.def.endSlot,
          totalOutputSlots_, [&](int opIndex, int, int) {
            visitedSlots++;
            const auto& w = slots_[opIndex].wiring;
            if (w.outputSlotIndices == nullptr || w.numOutputs <= 0) wiringNullSlots++;
          });
      if (visitedSlots == 0) {
        driftDetected = true;
        seg.exec.markArgsStale();
        DSP_DIAG(EXECUTE,
                 "GDR_DRIFT_TRIPWIRE: seg[%d-%d] wiring-walk visited ZERO output slots "
                 "in range width=%d — hash is vacuous, forcing arg refresh (execCount=%d)",
                 seg.def.startSlot, seg.def.endSlot,
                 seg.def.endSlot - seg.def.startSlot + 1,
                 seg.exec.executionCount);
      } else if (wiringNullSlots > 0) {
        DSP_DIAG(EXECUTE,
                 "GDR_DRIFT_TRIPWIRE_PARTIAL: seg[%d-%d] %d of %d visited slots have "
                 "null output wiring — hash coverage incomplete (execCount=%d)",
                 seg.def.startSlot, seg.def.endSlot, wiringNullSlots, visitedSlots,
                 seg.exec.executionCount);
      } else {
        if (tl_verifiedWiringRanges.size() >= 512) tl_verifiedWiringRanges.clear();
        tl_verifiedWiringRanges[vwKey] = {this, slots_, numSlots_, seg.def.startSlot, seg.def.endSlot};
      }
    }
  }

  auto tValidated = executionTimingEnabled_ ? Clock::now() : Clock::time_point{};
#if HAVE_TRITON
  // Alias copyback destinations are baked even in unmerged island graphs.
  // Validate the entire schedule before any island, gap or output prezero runs.
  if (cachedTritonBackend != nullptr) {
    const bool addressesUnchanged = !driftDetected && !seg.exec.needsArgRefresh() &&
                                    inputAddressesVerified && slotAddressesVerified;
    auto aliasStatus = cachedTritonBackend->preflightAliasBindings(
        seg, effectiveExternals, numExt, outputSlots_, totalOutputSlots_, addressesUnchanged);
    if (aliasStatus != Status::OK) return aliasStatus;
  }
#endif
  auto tAliasChecked = executionTimingEnabled_ ? Clock::now() : Clock::time_point{};

  // LIFECYCLE: address drift with merged CUDA graph handles.
  // Merged graphs have device pointers baked into captured kernel nodes — they
  // cannot be updated via arg table refresh. Launching a merged graph with stale
  // addresses causes SIGSEGV in cudaGraphLaunch.
  //
  // This is still pre-launch: no schedule unit or output prezero has run.
  // Return the rebuild disposition BEFORE destroying captures. `sched` aliases
  // seg.exec.compositeReplaySchedule, which invalidation clears; continuing here
  // would execute zero units and incorrectly report the previous outputs as OK.
  // Both dispatch callers consume MAYBE through the segment-local rebuild lifecycle
  // after this function's stream/workspace guards unwind. That lifecycle executes
  // this invocation once and rebuilds the owning backend, without banning recapture
  // or changing the requested execution mode. Address drift alone is not evidence
  // of a device shift (same-shape external replacements also change addresses).
  if (driftDetected && !sched.mergedReplayHandles.empty()) {
    DSP_DIAG(EXECUTE,
             "COMPOSITE_REPLAY_PREFLIGHT_REBUILD: seg[%d-%d] address drift with %d merged "
             "graph handles — returning before any replay unit launches execCount=%d",
             seg.def.startSlot, seg.def.endSlot,
             static_cast<int>(sched.mergedReplayHandles.size()),
             seg.exec.executionCount);
    return Status::MAYBE;
  }

  // Refresh arg tables + D2D copy (skip when generation matches — fast replay path)
  // The generation counter is bumped by any address change; if capturedArgGeneration
  // matches argTableGeneration, no refresh is needed — correct by construction.
  bool useFastReplay = !seg.exec.needsArgRefresh() &&
                       !Environment::getInstance().tritonVerifyKernels();
#if HAVE_TRITON
  if (!useFastReplay) {
   auto* tritonBackend = cachedTritonBackend;
   if (tritonBackend != nullptr) {
     // The re-recorded arg tables address the LIVE externals and the
     // identity baseline is re-baked below: captured-copy writes not yet
     // published would become unidentifiable. Publish them first.
     const std::string prePublishError = publishDirtyReboundWritebacksBeforeCapture(
         cudaStr, "composite arg-table re-record");
     if (!prePublishError.empty()) {
       return setGpuBackendFailureDetail(
           seg, "composite replay seg[" + std::to_string(seg.def.startSlot) + "-" +
                    std::to_string(seg.def.endSlot) + "]: " + prePublishError);
     }
     auto refreshStatus = tritonBackend->refreshArgTablesForReplay(
         seg, effectiveExternals, numExt, outputSlots_, totalOutputSlots_, stream);
     if (refreshStatus != Status::OK) {
       DSP_DIAG(EXECUTE, "COMPOSITE_REPLAY: arg table refresh FAILED seg[%d-%d]",
                seg.def.startSlot, seg.def.endSlot);
       return refreshStatus;
     }
     tritonBackend->copyConsolidatedArgTableToDevice(seg, stream);

     // Mark arg table as current — generation now matches, enabling fast-replay
     // on the next step without needing to recompute address hashes.
     seg.exec.markArgsCurrent();
     // The refreshed arg tables now address the LIVE device-managed externals
     // (KV/state caches), exactly as a recapture would. Re-baseline their
     // identity on this device the same way: otherwise the staging identity
     // check keeps comparing against the pre-refresh address and reports
     // REBOUND on every later call - a full refresh copy into a captured
     // address no island reads any more, plus a queued write-back.
     recordManagedExtBakedAddrsForCapture(seg, effectiveExternals, numExt);
     // Legacy keys kept for diagnostic VERIFY checks
     seg.exec.recordReplayAddressKeys(
         computeSegmentInputAddrKey(seg, effectiveExternals, numExt),
         dspObservedSlotAddrHash(slots_, numSlots_, outputSlots_, seg.def.startSlot,
                             seg.def.endSlot, totalOutputSlots_),
         "composite_replay_arg_refresh");
   }
 }
#endif
  // Only check pending CUDA error here when arg refresh ran CUDA work above.
  if (!useFastReplay) {
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
        "COMPOSITE_REPLAY: pending CUDA error before arg dispatch");
  }

  auto tArgsReady = executionTimingEnabled_ ? Clock::now() : Clock::time_point{};
  int gapZeroCount = 0;
  if (hasUnmergedGapUnits) {
    // Cache prezero targets after first compute — gap slot set and slot flags are
    // static once shapes are frozen. Only device pointers need refreshing, and those
    // are stable in replay mode (no reallocation after freeze). The cache lives in
    // this segment's schedule: batchZeroEntries_ is plan-wide scratch that the next
    // segment's collection (on another device, possibly) overwrites.
    auto& targets = sched.gapPrezeroTargets;
    if (!sched.gapPrezeroTargetsCached) {
      std::unordered_set<int> gapSlots;
      for (const auto& unit : sched.units) {
        if (unit.kind != REPLAY_UNIT_GAP) continue;
        for (int s = unit.startSlot; s <= unit.endSlot; s++) {
          gapSlots.insert(s);
        }
      }
      // A member of a batched GEMM group whose trigger runs outside this schedule's
      // gap units is written before this schedule is entered, so the entry zero must
      // not cover it. The group's dispatch zeroes it there, and the gap loop zeroes
      // it when it runs on its own (runBatchedGemmGroupSlot).
      std::unordered_set<int> zeroedOnEntry;
      for (int s : gapSlots) {
        const int groupIdx = s < static_cast<int>(slotToBatchedGemmGroup_.size())
                                 ? slotToBatchedGemmGroup_[s] : -1;
        if (groupIdx >= 0 && groupIdx < static_cast<int>(batchedGemmGroups_.size())) {
          const int triggerSlot = batchedGemmGroups_[groupIdx].triggerSlot;
          if (triggerSlot != s && gapSlots.find(triggerSlot) == gapSlots.end()) continue;
        }
        zeroedOnEntry.insert(s);
      }

      collectBatchZeroTargets(zeroedOnEntry);
      targets = batchZeroEntries_;
      if (!planLifecycle_.isSlotBySlot()) {
        sched.gapPrezeroTargetsCached = true;
        DSP_DIAG(MEMORY, "compositeReplay: cached %d prezero targets for seg=[%d-%d] "
                 "(will skip recompute on subsequent steps)",
                 static_cast<int>(targets.size()), seg.def.startSlot, seg.def.endSlot);
      }
    } else {
      // Fast path: refresh device pointers from cached output slot indices.
      // N19: Skip refresh entirely when pointers are stable — outputSlots_ addresses
      // don't change after pointer stabilization, so cached ptrs are still valid.
      if (!planLifecycle_.pointersStable()) {
        for (auto& entry : targets) {
          NDArray* cached = outputSlots_[entry.outputSlotIndex];
          if (cached != nullptr) {
            entry.ptr = cached->specialBuffer();
            entry.bytes = static_cast<int>(cached->dataBuffer()->getLenInBytes());
          }
        }
      }
    }

    gapZeroCount = static_cast<int>(targets.size());
    if (gapZeroCount > 0) {
      DSP_DIAG_SEG(MEMORY, seg.def.startSlot,
                   "compositeReplay prezero seg=[%d-%d] stream=%p execCount=%d zeroTargets=%d cached=%d",
                   seg.def.startSlot, seg.def.endSlot, (void*)cudaStr, seg.exec.executionCount,
                   gapZeroCount, (int)sched.gapPrezeroTargetsCached);

      if (gapZeroCount == 1) {
        auto& entry = targets[0];
        if (entry.ptr != nullptr && entry.bytes > 0) {
          // Checked here: an unchecked failure stays pending and is reported by
          // whichever unrelated call reads the error next (unit-entry, 10-03).
          const cudaError_t memsetErr = cudaMemsetAsync(entry.ptr, 0, entry.bytes, cudaStr);
          if (memsetErr != cudaSuccess) {
            DSP_THROW_CUDA(MEMORY, memsetErr,
                           "compositeReplay prezero: cudaMemsetAsync failed for seg=[%d-%d] outIdx=%d bytes=%d stream=%p",
                           seg.def.startSlot, seg.def.endSlot, entry.outputSlotIndex, entry.bytes,
                           (void*)cudaStr);
          }
        }
      } else {
        // Stack arrays avoid heap alloc/free per decode step (up to 128 entries).
        constexpr int kStackCap = 128;
        void* stackPtrs[kStackCap];
        size_t stackSizes[kStackCap];
        void** dstPtrs = (gapZeroCount <= kStackCap) ? stackPtrs : new void*[gapZeroCount];
        size_t* sizes = (gapZeroCount <= kStackCap) ? stackSizes : new size_t[gapZeroCount];
        for (int i = 0; i < gapZeroCount; i++) {
          dstPtrs[i] = targets[i].ptr;
          sizes[i] = static_cast<size_t>(targets[i].bytes);
        }
        launchBatchMemset(cudaStr, dstPtrs, sizes, gapZeroCount);
        if (gapZeroCount > kStackCap) { delete[] dstPtrs; delete[] sizes; }
        DSP_DIAG(MEMORY, "compositeReplay gap-only prezero: batched %d buffers in 1 kernel launch",
                 gapZeroCount);
      }
    } else {
      DSP_DIAG_SEG(MEMORY, seg.def.startSlot,
                   "compositeReplay gap-only prezero skipped seg=[%d-%d] zeroTargets=0",
                   seg.def.startSlot, seg.def.endSlot);
    }
  }

  auto tPrezero = executionTimingEnabled_ ? Clock::now() : Clock::time_point{};

  // Cross-stream sync only needed when prezero actually issued memsets on cudaStr.
  if (gapZeroCount > 0) {
    auto* lcStream = LaunchContext::defaultContext()->getCudaStream();
    cudaStream_t gapStream = lcStream ? *lcStream : nullptr;
    if (gapStream != nullptr && gapStream != cudaStr) {
      cudaEvent_t evt = reinterpret_cast<cudaEvent_t>(execCtx->crossStreamEvent);
      cudaEventRecord(evt, cudaStr);
      cudaStreamWaitEvent(gapStream, evt, 0);
    }
  }

  // Execute units in program order, with merged group support.
  // Units in a merged group are handled by a single merged CUDA graph:
  //   - Leader unit (isMergedLeader=true): launches the merged graph
  //   - Non-leader units (mergedGroupId>=0, isMergedLeader=false): skipped
  //   - Unmerged units (mergedGroupId<0): same as original per-island replay
  int mergedGroupCount = static_cast<int>(sched.mergedReplayHandles.size());
  DSP_DIAG(EXECUTE, "COMPOSITE_REPLAY: seg[%d-%d] %d units, %d merged groups, execCount=%d",
           seg.def.startSlot, seg.def.endSlot,
           static_cast<int>(sched.units.size()), mergedGroupCount,
           seg.exec.executionCount);

  // ── Per-category timing accumulators (active when executionTimingEnabled_) ──
  // Islands replay only inside merged groups, so there are no per-island counters.
  long long tMergedLaunchUs = 0, tMergedDirtyUs = 0, tGapExecUs = 0;
  long long tArgRefreshUs = 0;
  int nMergedLaunches = 0, nGapUnits = 0, nArgRefreshes = 0;
  int nExecSlots = 0, nTickSlots = 0, nBatchedGemmSlots = 0;
  long long tGapFastSlotUs = 0, tGapShapeAwareSlotUs = 0;
  int nGapFastSlots = 0, nGapShapeAwareSlots = 0;
  // Per-op-name EXECUTE slot counters for gap profiling. Include the first
  // cached ultra-fast replay (executionCount == 5); execution 4 uses the cached
  // action layout but still runs the full executor while pointer stability settles.
  static thread_local std::unordered_map<std::string, int> execOpCounts;
  static thread_local std::unordered_map<std::string, int> shapeAwareExecOpCounts;
  static thread_local std::unordered_map<std::string, long long> execOpTimeUs;
  bool collectExecOpNames = executionTimingEnabled_ && seg.exec.executionCount < 6;
  if (executionTimingEnabled_) {
    if (!execOpCounts.empty()) execOpCounts.clear();
    if (!shapeAwareExecOpCounts.empty()) shapeAwareExecOpCounts.clear();
    if (!execOpTimeUs.empty()) execOpTimeUs.clear();
  }

  // ── N6: Hoist cuBLAS stream+workspace setup before gap loop ────────────────
  // All 60 bgemm groups use the same CUDA stream (cudaStr).  Per cuBLAS docs,
  // cublasSetStream resets the user workspace, so both calls are a coupled pair.
  // Calling once here and skipping 59 redundant pairs inside executeBatchedGemmGroup
  // eliminates 118 cuBLAS host-API calls per decode step.
  // RAII guard resets tl_cublasGapStreamReady on any exit path.
  struct CublasGapStreamGuard {
    CublasGapStreamGuard() { tl_cublasGapStreamReady = false; }
    ~CublasGapStreamGuard() { tl_cublasGapStreamReady = false; }
  } cublasGapStreamGuard;
  if (hasUnmergedGapUnits && !batchedGemmGroups_.empty() && !tl_graphExecutionActive) {
    auto* ctx2 = LaunchContext::defaultContext();
    // ADR-0159 B6 item (B): no deviceMutex() lock here. cuBLAS handles are
    // thread-local, so the older shared-handle locking convention this site once
    // copied from MmulHelper.cu no longer applies. Scope is already narrow (ends before any GEMM
    // dispatch); nothing else in it is shared (tl_cublasWorkspacePtr/Size, tl_cublasGapStreamReady
    // are thread_local).
    //
    // ADR-0159 B6 item (C): thread-local state rules out two threads fighting over one HANDLE's
    // workspace setting, not two threads writing through the same underlying BUFFER.
    // tl_cublasWorkspacePtr here is only ever this plan's own cublasWorkspaceBuffer_
    // (NativeDynamicShapePlan.h), set by setCublasWorkspaceForWarmup/Capture
    // (NativeDynamicShapePlan_cublas.cu) on the thread executing THIS plan object. No plan
    // instance ever executes on two threads concurrently: the native plan cache key includes
    // threadId (NativePlanCache::Key, graph/NativePlanCache.h), so a different thread requesting
    // the same graph/shape gets its own plan, and Java's DynamicShapePlanExecutor.nativeExecLock
    // serializes every executeNative() call on one executor's plan end to end. See the matching
    // comment on MmulHelper.cu's reapplyCublasWorkspace for the full chain.
    auto handle = reinterpret_cast<cublasHandle_t*>(ctx2->getCublasHandle());
    cublasSetStream_v2(*handle, cudaStr);
    if (tl_cublasWorkspacePtr != nullptr && tl_cublasWorkspaceSize > 0) {
      cublasSetWorkspace(*handle, tl_cublasWorkspacePtr, tl_cublasWorkspaceSize);
    }
    tl_cublasGapStreamReady = true;
  }

  // ── Tensor-core acceleration for steady-state gap matmuls (hoisted) ────────
  // Attribute pending CUDA failures to the replay boundary that produced them,
  // rather than letting a later unrelated gap kernel report the sticky error.
  auto checkReplayCudaError = [&](const char* phase, int start, int end) {
    const auto error = cudaPeekAtLastError();
    if (error != cudaSuccess) {
      int device = -1;
      cudaGetDevice(&device);
      DSP_THROW(MEMORY,
                "COMPOSITE_CUDA_ERROR phase=%s slots=[%d-%d] device=%d stream=%p error=%s",
                phase, start, end, device, (void*)cudaStr, cudaGetErrorString(error));
    }
  };
  bool gapSlotsExecutedSinceArgCopy = false;
  const size_t unitLoopStart =
      (!hasUnmergedGapUnits && singleMergedLeaderIndex >= 0)
          ? static_cast<size_t>(singleMergedLeaderIndex)
          : 0;
  const size_t unitLoopEnd =
      (!hasUnmergedGapUnits && singleMergedLeaderIndex >= 0)
          ? (unitLoopStart + 1)
          : sched.units.size();
  for (size_t unitIdx = unitLoopStart; unitIdx < unitLoopEnd; ++unitIdx) {
    auto& unit = sched.units[unitIdx];
    // ── Merged group: non-leader units skip entirely ──
    // The leader does dirty-mark + tickWriteDevice for ALL slots in the group
    // using pre-computed mergedGroupSlotRanges, so non-leaders are pure no-ops
    // and need no per-unit cudaPeekAtLastError() TLS check.
    if (unit.mergedGroupId >= 0 && !unit.isMergedLeader) {
      continue;
    }
    checkReplayCudaError("unit-entry", unit.startSlot, unit.endSlot);

    // ── Merged group leader: launch the merged graph ──
    if (unit.mergedGroupId >= 0 && unit.isMergedLeader) {
      // Re-copy arg table if gap slots ran since last H2D copy (same fix as island path)
      if (gapSlotsExecutedSinceArgCopy) {
        auto tAR0 = executionTimingEnabled_ ? Clock::now() : Clock::time_point();
#if HAVE_TRITON
        auto* tritonBackend2 = cachedTritonBackend;
        if (tritonBackend2 != nullptr) {
          Status refreshStatus = tritonBackend2->refreshArgTablesForReplay(
              seg, effectiveExternals, numExt, outputSlots_, totalOutputSlots_, stream);
          if (refreshStatus != Status::OK) {
            seg.exec.markArgsStale();
            DSP_DIAG(EXECUTE,
                     "COMPOSITE_REPLAY: post-gap arg-table refresh failed status=%s (%d) "
                     "seg[%d-%d] — aborting before next replay unit",
                     statusName_gpu(refreshStatus), static_cast<int>(refreshStatus),
                     seg.def.startSlot, seg.def.endSlot);
            return refreshStatus;
          }
          tritonBackend2->copyConsolidatedArgTableToDevice(seg, stream);
        }
#endif
        if (executionTimingEnabled_) {
          tArgRefreshUs += std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - tAR0).count();
          nArgRefreshes++;
        }
        gapSlotsExecutedSinceArgCopy = false;
      }

      int mgId = unit.mergedGroupId;
      if (mgId < 0 || mgId >= static_cast<int>(sched.mergedReplayHandles.size()) ||
          !sched.mergedReplayHandles[mgId] || !sched.mergedReplayHandles[mgId]->isReady()) {
        // Every caller admits this schedule only through hasCompositeHandles() /
        // segmentHasReadyCompositeHandles(), which require each merged leader's
        // handle to be ready, and nothing inside compositeReplay() invalidates a
        // handle before this point. Reaching here is a lifecycle defect: running the
        // group slot-by-slot would hide it as a silent replay-to-eager perf cliff.
        DSP_DIAG(FALLBACK,
                 "MERGED_REPLAY: group %d leader [%d-%d] has no ready replay handle "
                 "(handles=%d) — failing closed",
                 mgId, unit.startSlot, unit.endSlot,
                 static_cast<int>(sched.mergedReplayHandles.size()));
        SegmentLifecycle::markFailed(seg.exec, "merged_replay_handle_not_ready",
                                     seg.def.startSlot, seg.def.endSlot);
        return setGpuBackendFailureDetail(
            seg, "composite replay reached merged group " + std::to_string(mgId) +
                     " leader [" + std::to_string(unit.startSlot) + "-" +
                     std::to_string(unit.endSlot) +
                     "] without a ready replay handle; the replay-ready gate and "
                     "schedule disagree");
      }

      DSP_DIAG(EXECUTE, "MERGED_REPLAY: group %d leader [%d-%d] launching",
               mgId, unit.startSlot, unit.endSlot);
      // Diagnostic: staging buffer metadata before first merged group launch.
      // Keep this async; no host-visible value dump here.
      if (mgId == 0 && DSP_DIAG_ENABLED(VERIFY) &&
          DspDiagnostics::getInstance().getLevel() >= DSP_LEVEL_FULL &&
          effectiveExternals_ != nullptr && !cachedVariableExtIndices_.empty()) {
        for (int vi2 : cachedVariableExtIndices_) {
          if (vi2 >= numExt) continue;
          NDArray* staging = effectiveExternals_[vi2];
          if (staging == nullptr || staging->isEmpty()) continue;
          void* buf = dspObservedBuffer(staging);
          const char* nm = (vi2 < static_cast<int>(externalInputNames_.size()))
                           ? externalInputNames_[vi2].c_str() : "?";
          DSP_DIAG(VERIFY, "PRE_MERGED_LAUNCH_STAGING: ext[%d] name='%s' buf=%p "
                   "bytes=%zu execCount=%d (async path: value dump skipped)",
                   vi2, nm, buf,
                   static_cast<size_t>(staging->lengthOf()) * staging->sizeOfT(),
                   seg.exec.executionCount);
        }
      }
      auto tML0 = executionTimingEnabled_ ? Clock::now() : Clock::time_point();
#if defined(SD_CUDA) && HAVE_TRITON
      // ── ALIAS_PUB probe (BUF_FP_RING=1, diagnostic only) ────────────────
      // Fingerprint every captured alias buffer (scratch + logical) BEFORE the
      // merged graph launches. After the launch, the -B pairs are re-sampled
      // post-replay (async on the same stream) below; the A (pre-launch) vs B
      // (post-replay) split of scratch vs logical proves which side the stale
      // bytes live on, per alias, by name (trk<i> / bfr<i>).
      if (fpRingEnabled_) {
        if (auto* tri = dynamic_cast<TritonGraphBackend*>(seg.resolvedGraphBackend)) {
          // (a) Aliased buffers (scratch + logical, 4 tracks per alias)
          int track = BUF_FP_ALIAS_TRACK_BASE;
          for (const auto& afp : tri->getCapturedAliasBuffers(seg)) {
            if (track + 4 > BUF_FP_TRACE_TRACK) break;
            const int bS = track++, bO = track++;
            const int aS = track++, aO = track++;
            auto snap = [&](int trk, void* p, size_t n) {
              if (p == nullptr || n == 0) return;
              recordBufFingerprintPublic(cudaStr, seg.exec.executionCount, trk, p, n);
            };
            snap(bS, afp.scratchBefore, afp.bytes);
            snap(bO, afp.logicalBefore, afp.bytes);
            pendingAliasProbes_.push_back({cudaStr, seg.exec.executionCount,
                                           aS, aO, afp.bytes,
                                           afp.scratchBefore, afp.logicalBefore});
            if (fpLabels_[bS].tag[0] == '\0') {
              snprintf(fpLabels_[bS].tag, sizeof(fpLabels_[bS].tag), "trk%d.s.b", afp.slotIdx);
              snprintf(fpLabels_[bO].tag, sizeof(fpLabels_[bO].tag), "trk%d.o.b", afp.slotIdx);
              snprintf(fpLabels_[aS].tag, sizeof(fpLabels_[aS].tag), "trk%d.s.a", afp.slotIdx);
              snprintf(fpLabels_[aO].tag, sizeof(fpLabels_[aO].tag), "trk%d.o.a", afp.slotIdx);
            }
          }
          // (b) KERNEL_PUB: sub-kernel output buffers, 2 tracks per slot
          // (k<i>.b pre-launch = capture-execution values persisting; k<i>.a
          // post-replay). Filtered to the compute-heavy kernel groups so the
          // track budget [80,96) holds. First k<i> whose replay output differs
          // from its capture-execution output names the diverging kernel.
          // NOTE: pre-launch ("b") values only equal capture-execution output
          // when the buffer wasn't consumed/overwritten by a later writer in
          // the same graph run — interpret with the producer map in hand.
          // Track budget note: alias(4) + k8(2)+k9(2) + tbl(4) = 12 used; the
          // {37,37} group was dropped this run in favor of the device-table
          // tracks (k37's change is downstream of k8 and adds no information).
          constexpr int kFilterRanges[][2] = {{8, 9}};
          for (const auto& range : kFilterRanges) {
            for (const auto& kfp :
                 tri->getSubKernelOutputBuffers(seg, outputSlots_, totalOutputSlots_,
                                                range[0], range[1])) {
              if (track + 2 > BUF_FP_TRACE_TRACK) break;
              const int bK = track++, aK = track++;
              if (kfp.logicalBefore != nullptr && kfp.bytes > 0)
                recordBufFingerprintPublic(cudaStr, seg.exec.executionCount, bK,
                                           kfp.logicalBefore, kfp.bytes);
              pendingAliasProbes_.push_back({cudaStr, seg.exec.executionCount,
                                             aK, aK, kfp.bytes,
                                             kfp.logicalBefore, kfp.logicalBefore});
              if (fpLabels_[bK].tag[0] == '\0') {
                snprintf(fpLabels_[bK].tag, sizeof(fpLabels_[bK].tag), "k%d.%d.b",
                         kfp.slotIdx, kfp.slotIdx);
                snprintf(fpLabels_[aK].tag, sizeof(fpLabels_[aK].tag), "k%d.%d.a",
                         kfp.slotIdx, kfp.slotIdx);
              }
            }
          }
          // (c) CONST_EXT_PUB: fingerprint the non-staged CONSTANT externals the
          // captured kernels consume (weight/gamma rows in the arg tables). These
          // buffers are never staged/refreshed, so any post-capture write to them
          // changes replay output while every pointer row stays identical — the
          // last untested input surface for the diverging [8-8] rms_norm.
          constexpr int kConstExtFilter[] = {379};  // mtp.hnorm.weight (rms_norm gamma)
          for (int extIdx : kConstExtFilter) {
            if (extIdx >= numExt) continue;
            NDArray* ext = externalArrays[extIdx];
            if (ext == nullptr || ext->isEmpty()) continue;
            auto* db = ext->dataBuffer();
            if (db == nullptr || db->special() == nullptr) continue;
            if (track + 2 > BUF_FP_TRACE_TRACK) break;
            const int bC = track++, aC = track++;
            size_t bytes = static_cast<size_t>(ext->lengthOf()) * ext->sizeOfT();
            recordBufFingerprintPublic(cudaStr, seg.exec.executionCount, bC,
                                       db->special(), bytes);
            pendingAliasProbes_.push_back({cudaStr, seg.exec.executionCount,
                                           aC, aC, bytes, db->special(), db->special()});
            if (fpLabels_[bC].tag[0] == '\0') {
              snprintf(fpLabels_[bC].tag, sizeof(fpLabels_[bC].tag), "e%d.b", extIdx);
              snprintf(fpLabels_[aC].tag, sizeof(fpLabels_[aC].tag), "e%d.a", extIdx);
            }
          }
          // (d) DEVICE_TABLE_PUB: fingerprint the [8-8] DEVICE arg table itself
          // (the 24-byte region H2D node[0] writes — dst 0x840a28400 in the
          // NODE_AUDIT manifest, per-kernel table of sub-kernel [8-8]).
          // Pre-launch (b) = what refresh published; post-replay (a) = what the
          // in-graph H2D node left after re-copying pinned rows. If (a) != (b)
          // while pinned rows are unchanged, the in-graph H2D writes a
          // DIFFERENT table than the kernel reads — the root cause, by address.
          if (track + 4 <= BUF_FP_TRACE_TRACK) {
            void* tblDev = tri->getSubKernelArgTableDevice(seg, 0 /* subK[0] = [8-8] */);
            if (tblDev != nullptr) {
              const size_t tblBytes = 24;  // 3 args x 8B for [8-8]
              const int bT = track++, aT = track++;
              const int bT2 = track++, aT2 = track++;  // reserved: second probe step
              (void)bT2; (void)aT2;
              recordBufFingerprintPublic(cudaStr, seg.exec.executionCount, bT,
                                         tblDev, tblBytes);
              pendingAliasProbes_.push_back({cudaStr, seg.exec.executionCount,
                                             aT, aT, tblBytes, tblDev, tblDev});
              if (fpLabels_[bT].tag[0] == '\0') {
                snprintf(fpLabels_[bT].tag, sizeof(fpLabels_[bT].tag), "tbl8.b");
                snprintf(fpLabels_[aT].tag, sizeof(fpLabels_[aT].tag), "tbl8.a");
                DSP_DIAG(MEMORY,
                         "TBL8_ADDR: cachedArgTableDevice=%p — compare against NODE_AUDIT "
                         "node[0] H2D dst to prove H2D-write/kernel-read table identity",
                         tblDev);
              }
            }
          }
        }
      }
#endif
      bool launchOk = false;
#if HAVE_TRITON
      // Diagnostic-only one-shot per-kernel GPU profile on warmup step execCount==2
      // when TIMING is explicitly set to FULL level. Zero overhead otherwise, and
      // steps >= 3 replay the captured CUDA graph at full speed.
      if (DSP_DIAG_ENABLED(TIMING) &&
          DspDiagnostics::getInstance().getLevel() >= DSP_LEVEL_FULL &&
          seg.exec.executionCount == 2 &&
          sched.mergedReplayHandles.size() == 1 && mgId == 0) {
        if (auto* profBackend = dynamic_cast<TritonGraphBackend*>(seg.resolvedGraphBackend)) {
          struct ScopedProfRangeExec {
            ~ScopedProfRangeExec() { TritonGraphBackend::clearOrderedRangeExecutor(); }
          } profRangeGuard;
          TritonGraphBackend::setOrderedRangeExecutor(
              buildTritonOrderedRangeExecutor(seg, effectiveExternals, numExt, stream));
          Status profStatus = profBackend->executeSegment(
              seg, slots_, effectiveExternals, numExt, outputSlots_, totalOutputSlots_, stream);
          launchOk = (profStatus == Status::OK);
        }
      }
#endif
      if (!launchOk) {
        launchOk = sched.mergedReplayHandles[mgId]->replay(stream);
      }
#if HAVE_TRITON
      if (auto* backend = cachedTritonBackend) {
        // This merged group's CUDA graph only captured the sub-kernels whose
        // compiled range falls inside [minSlot, maxSlot] (see
        // mergedGroupSlotRanges population below and MERGED_CAPTURE above) —
        // scope the argument-submission event recording to that same range
        // instead of the whole segment (see recordArgumentSubmission's
        // comment for why the unscoped call was a ~40,000 cudaEventRecord/step
        // host-time regression). The merged graph holds its whole island+gap
        // group, not just the leader, so fall back to the leader unit's own
        // range only when this group has no recorded range yet.
        int argRangeMin = unit.startSlot, argRangeMax = unit.endSlot;
        if (mgId < static_cast<int>(sched.mergedGroupSlotRanges.size())) {
          argRangeMin = sched.mergedGroupSlotRanges[mgId].minSlot;
          argRangeMax = sched.mergedGroupSlotRanges[mgId].maxSlot;
        }
        backend->recordArgumentSubmission(seg, stream, argRangeMin, argRangeMax);
      }
#endif
      checkReplayCudaError("merged-launch", unit.startSlot, unit.endSlot);
      long long mergedUnitUs = 0;  // per-unit ledger (G3): launch + fixup for this leader
      if (executionTimingEnabled_) {
        long long mlUs = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - tML0).count();
        tMergedLaunchUs += mlUs;
        mergedUnitUs += mlUs;
        nMergedLaunches++;
      }
      if (!launchOk) {
        DSP_DIAG(EXECUTE, "MERGED_REPLAY: group %d launch FAILED", mgId);
        return setGpuBackendFailureDetail(
            seg, "merged replay group " + std::to_string(mgId) + " launch failed");
      }

      // ── Post-merged-replay island output diagnostic ──────────────────────
      // Metadata only; value dumps would require a blocking host read.
      if (DSP_DIAG_ENABLED(EXECUTE) &&
          DspDiagnostics::getInstance().getLevel() >= DSP_LEVEL_FULL) {
        int postRangeMin, postRangeMax;
        if (mgId < static_cast<int>(sched.mergedGroupSlotRanges.size())) {
          postRangeMin = sched.mergedGroupSlotRanges[mgId].minSlot;
          postRangeMax = sched.mergedGroupSlotRanges[mgId].maxSlot;
        } else {
          postRangeMin = unit.startSlot;
          postRangeMax = unit.endSlot;
        }
        for (int diagSlot = postRangeMin; diagSlot <= postRangeMax; diagSlot++) {
          if (diagSlot < 0 || diagSlot >= numSlots_) continue;
          const NativeSlot& dSlot = slots_[diagSlot];
          for (int dO = 0; dO < dSlot.wiring.numOutputs; dO++) {
            int outSi = dSlot.wiring.outputSlotIndices[dO];
            if (outSi < 0 || outSi >= totalOutputSlots_) continue;
            NDArray* outArr = outputSlots_[outSi];
            if (outArr == nullptr || outArr->lengthOf() == 0) continue;
            void* outBuf = dspObservedBuffer(outArr);
            if (outBuf == nullptr) continue;
            DSP_DIAG(EXECUTE,
                     "POST_MERGED_ISLAND_OUTPUT: mergedGroup=%d slot=%d outSlot=%d "
                     "op='%s' buf=%p len=%lld execCount=%d "
                     "(async path: value dump skipped)",
                     mgId, diagSlot, outSi, dSlot.ident.opName.c_str(),
                     outBuf, (long long)outArr->lengthOf(),
                     seg.exec.executionCount);
          }
        }
        // Also dump the effective external input values to verify D2D staging
        if (effectiveExternals_ != nullptr) {
          for (int ei = 0; ei < numExt; ei++) {
            NDArray* extArr = effectiveExternals_[ei];
            if (extArr == nullptr || extArr->lengthOf() == 0) continue;
            void* extBuf = dspObservedBuffer(extArr);
            if (extBuf == nullptr) continue;
            const char* eName = (ei < static_cast<int>(externalInputNames_.size()))
                                ? externalInputNames_[ei].c_str() : "?";
            DSP_DIAG(EXECUTE,
                     "POST_MERGED_EXT_INPUT: ext[%d] name='%s' buf=%p dtype=%d "
                     "len=%lld execCount=%d (async path: value dump skipped)",
                     ei, eName, extBuf, static_cast<int>(extArr->dataType()),
                     (long long)extArr->lengthOf(), seg.exec.executionCount);
          }
        }
      }

      // Dirty-generation marking stays blanket over the group range: it only
      // gates downstream view-refresh work (spurious marks are safe). Device
      // actuality is NOT blanket — postReplayFixupRange below ticks only
      // audit-confirmed graph-written slots and re-executes host-only ones
      // (blanket tickWriteDevice marked never-written device
      // buffers actual → uninitialized D2H reads via syncToPrimary →
      // oscillating ~4% bgeEncoder divergence).
      auto tMD0 = executionTimingEnabled_ ? Clock::now() : Clock::time_point();
      int rangeMin, rangeMax;
      if (mgId < static_cast<int>(sched.mergedGroupSlotRanges.size())) {
        rangeMin = sched.mergedGroupSlotRanges[mgId].minSlot;
        rangeMax = sched.mergedGroupSlotRanges[mgId].maxSlot;
      } else {
        rangeMin = unit.startSlot;
        rangeMax = unit.endSlot;
      }
      if (rangeMin == 0 && rangeMax == numSlots_ - 1) {
        std::fill(dirtySlotGenerations_.begin(), dirtySlotGenerations_.end(), currentDirtyGeneration_);
      } else {
        for (int stepIdx = rangeMin; stepIdx <= rangeMax; stepIdx++) {
          if (stepIdx < 0 || stepIdx >= numSlots_) continue;
          const NativeSlot& slot = slots_[stepIdx];
          for (int o = 0; o < slot.wiring.numOutputs; o++) {
            int outIdx = slot.wiring.outputSlotIndices[o];
            if (outIdx < 0 || outIdx >= totalOutputSlots_) continue;
            dirtySlotGenerations_[outIdx] = currentDirtyGeneration_;
          }
        }
      }
      auto mergedFixupStatus = postReplayFixupRange(
          sched.mergedReplayHandles[mgId].get(), rangeMin, rangeMax,
          effectiveExternals, numExt, stream, "MERGED_REPLAY");
      if (executionTimingEnabled_) {
        long long mdUs = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - tMD0).count();
        tMergedDirtyUs += mdUs;
        mergedUnitUs += mdUs;
        sched.recordUnitPerf(static_cast<size_t>(&unit - sched.units.data()), mergedUnitUs);
      }
      if (mergedFixupStatus != Status::OK) return mergedFixupStatus;
      if (tl_lastPostReplayFixupRanCudaWork) {
        checkReplayCudaError("merged-fixup", rangeMin, rangeMax);
      }
#if defined(SD_CUDA) && HAVE_TRITON
      // ── ALIAS_PUB probe: drain post-replay (B) fingerprints ─────────────
      // Same stream as launch + fixup ⇒ ordered after the graph's last node.
      // Diagnostic only; also drains here when the fixup path returns OK.
      for (auto it = pendingAliasProbes_.begin(); it != pendingAliasProbes_.end();) {
        if (it->stream == cudaStr && it->step == seg.exec.executionCount) {
          recordBufFingerprintPublic(cudaStr, it->step, it->trackScratch, it->scratchPtr, it->bytes);
          recordBufFingerprintPublic(cudaStr, it->step, it->trackLogical, it->logicalPtr, it->bytes);
          it = pendingAliasProbes_.erase(it);
        } else {
          ++it;
        }
      }
#endif
      continue;
    }

    // ── Unmerged units: original per-unit replay ──
    if (unit.kind == REPLAY_UNIT_GAP) {
      auto tGE0 = executionTimingEnabled_ ? Clock::now() : Clock::time_point();
      DSP_DIAG(EXECUTE, "COMPOSITE_REPLAY: gap [%d-%d]", unit.startSlot, unit.endSlot);

      // ── Pre-gap input diagnostic: metadata only, no host-blocking value dump.
      if (DSP_DIAG_ENABLED(EXECUTE) &&
          DspDiagnostics::getInstance().getLevel() >= DSP_LEVEL_FULL) {
        for (int gs = unit.startSlot; gs <= unit.endSlot && gs < numSlots_; gs++) {
          const NativeSlot& gSlot = slots_[gs];
          for (int gi = 0; gi < gSlot.wiring.numInputs; gi++) {
            int srcIdx = gSlot.wiring.inputSourceIndices[gi];
            NDArray* srcArr = planSourceArray(srcIdx, effectiveExternals, numExt, outputSlots_, totalOutputSlots_);
            if (srcArr == nullptr || srcArr->lengthOf() == 0) continue;
            void* srcBuf = dspObservedBuffer(srcArr);
            if (srcBuf == nullptr) continue;
            DSP_DIAG(EXECUTE,
                     "PRE_GAP_INPUT: gapSlot=%d input[%d] srcIdx=%d op='%s' "
                     "buf=%p len=%lld execCount=%d (async path: value dump skipped)",
                     gs, gi, srcIdx, gSlot.ident.opName.c_str(),
                     srcBuf, (long long)srcArr->lengthOf(),
                     seg.exec.executionCount);
          }
        }
      }
      sd::graph::DspReplayGuard replayGuard(true);
      bool gapOutputPointersChanged = false;
      bool skipPtrTracking = !seg.exec.needsArgRefresh() && planLifecycle_.pointersStable();

      const bool viewFastpathDisabled = dsp_disable_view_fastpath();

      // ── Active gap slot cache: skip 97% of slot iterations in steady state ──
      // On the first frozen+steady pass, classify every slot and cache only those
      // that need work. On subsequent steps, iterate over the compact cached list.
      // A schedule recapture can change endSlot without changing startSlot, so
      // cache identity must include both interval boundaries.
      const uint64_t gapCacheKey =
          (static_cast<uint64_t>(static_cast<uint32_t>(unit.startSlot)) << 32) |
          static_cast<uint32_t>(unit.endSlot);
      bool useCachedActiveSlots = activeGapSlotsCachedSet_.count(gapCacheKey)
                                  && !planLifecycle_.isSlotBySlot() && executeCount_ >= 3;

      // VIEW_TICK is valid only while the exact view publication established
      // when the cache was built is still present and aliases its current
      // source. refreshStaleViewWrappersInSegment() can demote a view producer
      // and clear its output when a value-dependent parent changes extent. A
      // cached VIEW_TICK must not silently survive that transition: it would
      // skip the producer and expose a null/stale input to the next gap slot.
      // Reclassify the whole interval so ordering, batched groups, and pointer
      // tracking are rebuilt together rather than repairing one cached entry.
      if (useCachedActiveSlots) {
        const auto cachedIt = cachedActiveGapSlotsMap_.find(gapCacheKey);
        bool cachedViewActionsValid = cachedIt != cachedActiveGapSlotsMap_.end();
        if (cachedViewActionsValid) {
          for (const auto& active : cachedIt->second) {
            if (active.action != ActiveSlotAction::VIEW_TICK) continue;
            const int slotIdx = active.slotIdx;
            if (viewFastpathDisabled || slotIdx < 0 || slotIdx >= numSlots_) {
              cachedViewActionsValid = false;
              break;
            }
            const auto& viewSlot = slots_[slotIdx];
            // NOTE: hasValueDependentShape() alone is NOT a rejection reason —
            // value-dependent views (reshape with a shape tensor) with an
            // intact frozen publication are legitimate VIEW_TICKs; the checks
            // below (buffer identity, shape/stride/dtype cache equality)
            // validate them per step. Only a genuinely dynamic output extent
            // disqualifies the tick outright.
            if (viewSlot.flags.isDynamicShape || viewSlot.hasDynamicOutputSize() ||
                viewSlot.wiring.numInputs < 1 || viewSlot.wiring.numOutputs < 1) {
              cachedViewActionsValid = false;
              break;
            }
            const int outSi = viewSlot.wiring.outputSlotIndices[0];
            const int inSrc = viewSlot.wiring.inputSourceIndices[0];
            NDArray* currentOut = outSi >= 0 && outSi < totalOutputSlots_
                                      ? outputSlots_[outSi]
                                      : nullptr;
            NDArray* input0 = planSourceArray(inSrc, effectiveExternals, numExt, outputSlots_, totalOutputSlots_);
            DataBuffer* currentOutBuffer = currentOut != nullptr
                                               ? currentOut->dataBuffer()
                                               : nullptr;
            DataBuffer* inputBuffer = input0 != nullptr ? input0->dataBuffer() : nullptr;
            if (currentOut == nullptr || input0 == nullptr ||
                !currentOut->hasValidShapeInfo() || !input0->hasValidShapeInfo() ||
                currentOutBuffer == nullptr || inputBuffer == nullptr ||
                !currentOutBuffer->isValid() || !inputBuffer->isValid() ||
                currentOutBuffer != inputBuffer) {
              cachedViewActionsValid = false;
              break;
            }
            if (!viewSlot.shapeCacheValid() ||
                viewSlot.shapeCache.cachedOutputShapes.empty() ||
                viewSlot.shapeCache.cachedOutputShapes[0] == nullptr) {
              cachedViewActionsValid = false;
              break;
            }
            const LongType* expectedShape = viewSlot.shapeCache.cachedOutputShapes[0];
            if (currentOut->dataType() != ArrayOptions::dataType(expectedShape) ||
                !shape::shapeEquals(currentOut->shapeInfo(), expectedShape) ||
                !shape::strideEquals(currentOut->shapeInfo(), expectedShape)) {
              cachedViewActionsValid = false;
              break;
            }
          }
        }
        if (!cachedViewActionsValid) {
          DSP_DIAG(EXECUTE,
                   "GAP_VIEW_CACHE_INVALIDATE: gap[%d-%d] cached view publication changed — reclassifying",
                   unit.startSlot, unit.endSlot);
          activeGapSlotsCachedSet_.erase(gapCacheKey);
          cachedActiveGapSlotsMap_.erase(gapCacheKey);
          useCachedActiveSlots = false;
        }
      }

      // ── One slot of a batched GEMM group ──
      // The whole batch at a trigger whose group may run here, nothing for a member
      // this invocation's batch already wrote, and otherwise the slot on its own
      // (the trigger's segment may have run it as a plain slot under capture or graph
      // replay). `batched` reports the first case.
      auto inGapUnit = [&sched](int slotIdx) {
        for (const auto& gapUnit : sched.units) {
          if (gapUnit.kind == REPLAY_UNIT_GAP && slotIdx >= gapUnit.startSlot &&
              slotIdx <= gapUnit.endSlot) {
            return true;
          }
        }
        return false;
      };
      auto prezeroGroupSlot = [&](int slotIdx) {
        GraphSegment zeroSeg;
        zeroSeg.def.startSlot = slotIdx;
        zeroSeg.def.endSlot = slotIdx;
        prezeroSegmentOutputs(zeroSeg, stream);
      };
      auto runBatchedGemmGroupSlot = [&](int slotIdx, int groupIdx, bool& batched) -> Status {
        batched = false;
        auto& group = batchedGemmGroups_[groupIdx];
        if (slotIdx == group.triggerSlot) {
          // Gap slots never run under a graph capture.
          if (batchedGemmGroupDispatchable(groupIdx, seg, false)) {
            // This schedule's entry zero covers its own gap slots. A member another
            // segment owns is zeroed here, where its output is written.
            for (int memberSlot : group.slotIndices) {
              if (slots_[memberSlot].needsPrezero() && !inGapUnit(memberSlot)) {
                prezeroGroupSlot(memberSlot);
              }
            }
            // executeBatchedGemmGroup reinterpret_casts its void* param to cudaStream_t
            // (stream VALUE), so pass cudaStr (the dereferenced value), NOT stream (the
            // raw cudaStream_t* pointer). Using the pointer address as a stream handle
            // causes an invalid-resource CUDA error on the cast kernel launch →
            // context poison → SIGSEGV on the next cudaLaunchKernel.
            Status status = executeBatchedGemmGroup(groupIdx, effectiveExternals, numExt,
                                                    static_cast<void*>(cudaStr));
            if (status == Status::OK) {
              noteBatchedGemmGroupDispatched(groupIdx, slotIdx, seg);
              batched = true;
            }
            return status;
          }
        } else {
          if (batchedGemmMemberCovered(slotIdx)) return Status::OK;
          // collectBatchZeroTargets leaves this slot out of the entry zero when its
          // trigger runs outside this schedule's gap units.
          if (slots_[slotIdx].needsPrezero() && !inGapUnit(group.triggerSlot)) {
            prezeroGroupSlot(slotIdx);
          }
        }
        return executeSlot(slotIdx, effectiveExternals, numExt, stream);
      };

      if (useCachedActiveSlots) {
        // ── FAST PATH: iterate only over pre-classified active slots ──
        auto& cachedSlots = cachedActiveGapSlotsMap_[gapCacheKey];
        for (auto& active : cachedSlots) {
          switch (active.action) {
            case ActiveSlotAction::IDENTITY_TICK: {
              int si = active.outputSlotIdx;
              if (si >= 0 && si < totalOutputSlots_ && outputSlots_[si] != nullptr) {
                outputSlots_[si]->tickWriteDevice();
              }
              if (executionTimingEnabled_) nTickSlots++;
              break;
            }
            case ActiveSlotAction::VIEW_TICK: {
              int si = active.outputSlotIdx;
              if (si >= 0 && si < totalOutputSlots_ && outputSlots_[si] != nullptr) {
                outputSlots_[si]->tickWriteDevice();
                dirtySlotGenerations_[si] = currentDirtyGeneration_;
              }
              if (executionTimingEnabled_) nTickSlots++;
              break;
            }
            case ActiveSlotAction::BATCHED_GEMM:
            case ActiveSlotAction::SKIP: {
              // A trigger and a member both read the group table again: whether the
              // group runs here, and whether it already ran, is decided per invocation.
              const int groupIdx =
                  active.slotIdx >= 0 && active.slotIdx < static_cast<int>(slotToBatchedGemmGroup_.size())
                      ? slotToBatchedGemmGroup_[active.slotIdx] : -1;
              bool batched = false;
              Status groupSlotStatus =
                  groupIdx >= 0 && groupIdx < static_cast<int>(batchedGemmGroups_.size())
                      ? runBatchedGemmGroupSlot(active.slotIdx, groupIdx, batched)
                      : executeSlot(active.slotIdx, effectiveExternals, numExt, stream);
              if (groupSlotStatus != Status::OK) {
                return groupSlotStatus;  // replayGuard restores tl_dspReplayActive
              }
              if (executionTimingEnabled_ && batched) nBatchedGemmSlots++;
              break;
            }
            case ActiveSlotAction::EXECUTE: {
              // ── N12: Reclassify EXECUTE → VIEW_TICK when view is now established ──
              // On cache build (executeCount_==2), reshape_no_copy may not yet share
              // dataBuffer with input, so it gets classified as EXECUTE. Once the view
              // is established in later steps, demote to VIEW_TICK to skip full op dispatch.
              if (!viewFastpathDisabled && executeCount_ >= 4 && skipPtrTracking) {
                auto& slot = slots_[active.slotIdx];
                // Value-dependent views (reshape with shape tensor) qualify
                // too, but only via the full frozen-publication proof: buffer
                // identity alone does not prove the installed wrapper matches
                // the sealed output extent. Non-value-dependent views keep the
                // historical buffer-identity-only demotion.
                bool vdDemoTick = false;
                const bool vdDemoEligible = slot.hasValueDependentShape()
                    ? valueDepGapSlotFastEligible(slot, outputSlots_, totalOutputSlots_,
                                                  effectiveExternals, numExt, &vdDemoTick)
                    : false;
                if (!slot.flags.isDynamicShape && !slot.hasDynamicOutputSize() &&
                    slot.isViewCapableOp() && slot.wiring.numInputs >= 1 &&
                    slot.wiring.numOutputs >= 1 &&
                    (!slot.hasValueDependentShape() || (vdDemoEligible && vdDemoTick))) {
                  int outSi = slot.wiring.outputSlotIndices[0];
                  if (outSi >= 0 && outSi < totalOutputSlots_) {
                    NDArray* currentOut = outputSlots_[outSi];
                    int inSrc = slot.wiring.inputSourceIndices[0];
                    NDArray* input0 = planSourceArray(inSrc, effectiveExternals, numExt, outputSlots_, totalOutputSlots_);
                    if (currentOut != nullptr && input0 != nullptr &&
                        currentOut->dataBuffer() != nullptr &&
                        currentOut->dataBuffer() == input0->dataBuffer()) {
                      // View is established — demote to VIEW_TICK permanently
                      currentOut->tickWriteDevice();
                      dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                      active.action = ActiveSlotAction::VIEW_TICK;
                      active.outputSlotIdx = outSi;
                      if (executionTimingEnabled_) nTickSlots++;
                      break;
                    }
                  }
                }
              }
              // The ultra-fast path deliberately bypasses shape inference and output
              // reconciliation. isDynamicShape propagates transitively to every
              // downstream slot, so it cannot decide whether this slot's own output
              // extent must be recomputed. Only concretely value-dependent output
              // shapes need the full path; shape-stable descendants can use the
              // frozen gap executor.
              auto& activeSlot = slots_[active.slotIdx];
              // Value-dependent VIEW/COPY slots (reshape with shape tensor,
              // tile with multiples) used to be routed through the full
              // shape-aware executeSlot unconditionally. In REPLAYING the
              // extent is contractual and its per-step re-proof is a blocking
              // D2H against the replay stream (~2.8ms/slot measured). When the
              // frozen publication is intact (host-metadata check only), the
              // slot re-uses the frozen shape: aliases tick, copies dispatch
              // via executeSlotGapFast. Genuinely dynamic-extent slots keep
              // the full shape-aware path so drift stays a loud error.
              bool vdTickOnly = false;
              // Gate matches the N12 demotion threshold: once shapes are frozen
              // and pointers have settled, the frozen-publication proof replaces
              // the per-step shape re-derivation.
              const bool vdFastEligible =
                  activeSlot.hasValueDependentShape() && !viewFastpathDisabled &&
                  executeCount_ >= 4
                      ? valueDepGapSlotFastEligible(
                            activeSlot, outputSlots_, totalOutputSlots_,
                            effectiveExternals, numExt, &vdTickOnly)
                      : false;
              const bool needsShapeAwareGapExec =
                  activeSlot.hasValueDependentShape() && !vdFastEligible;
              void* shapeAwareOutputBufsBefore[NativeDynamicShapePlan::MAX_OUTPUTS_PER_SLOT];
              if (needsShapeAwareGapExec) {
                snapshotSlotOutputBuffers(activeSlot, outputSlots_, totalOutputSlots_,
                                          shapeAwareOutputBufsBefore,
                                          NativeDynamicShapePlan::MAX_OUTPUTS_PER_SLOT);
                if (collectExecOpNames) {
                  shapeAwareExecOpCounts[activeSlot.ident.opName]++;
                }
              }

              const bool useGapFastPath =
                  executeCount_ >= 5 && skipPtrTracking && !needsShapeAwareGapExec;
              auto tGapSlot0 = executionTimingEnabled_ ? Clock::now() : Clock::time_point{};
              Status slotStatus;
              if (vdFastEligible && vdTickOnly) {
                // Established view/identity alias: metadata-only publication.
                // The value was not recomputed and no kernel runs — advance the
                // dependency generation and device-actuality tick exactly as
                // the VIEW_TICK action does. Every step the shape/stride/dtype
                // equality above held was re-verified this step.
                int outSi = activeSlot.wiring.outputSlotIndices[0];
                if (outSi >= 0 && outSi < totalOutputSlots_ && outputSlots_[outSi] != nullptr) {
                  outputSlots_[outSi]->tickWriteDevice();
                  dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
                }
                activeSlot.bumpGeneration();
                slotStatus = Status::OK;
                DSP_DIAG_SLOT(EXECUTE, active.slotIdx,
                    "GAP_VD_VIEW_TICK: slot=%d op=%s executeCount=%d",
                    active.slotIdx, activeSlot.ident.opName.c_str(), executeCount_);
              } else if (useGapFastPath) {
                slotStatus = executeSlotGapFast(active.slotIdx, effectiveExternals, numExt);
              } else {
                if (needsShapeAwareGapExec && executeCount_ >= 5) {
                  DSP_DIAG_SLOT(SHAPE, active.slotIdx,
                      "GAP_DYNAMIC_FULL_EXEC: slot=%d op=%s executeCount=%d "
                      "isDynamic=%d valueShape=%d",
                      active.slotIdx, activeSlot.ident.opName.c_str(), executeCount_,
                      activeSlot.flags.isDynamicShape ? 1 : 0,
                      activeSlot.flags.outputShapeDependsOnInputValues ? 1 : 0);
                }
                slotStatus = executeSlot(active.slotIdx, effectiveExternals, numExt, stream);
              }
              if (executionTimingEnabled_) {
                auto slotUs = std::chrono::duration_cast<std::chrono::microseconds>(
                                  Clock::now() - tGapSlot0).count();
                if (useGapFastPath || (vdFastEligible && !vdTickOnly)) {
                  tGapFastSlotUs += slotUs;
                  nGapFastSlots++;
                } else if (!vdTickOnly) {
                  tGapShapeAwareSlotUs += slotUs;
                  nGapShapeAwareSlots++;
                }
                if (collectExecOpNames) {
                  execOpTimeUs[activeSlot.ident.opName] += slotUs;
                }
              }
              if (slotStatus != Status::OK) {
                DSP_DIAG(EXECUTE,
                         "COMPOSITE_REPLAY: gap slot %d FAILED status=%s (%d)",
                         active.slotIdx, statusName_gpu(slotStatus),
                         static_cast<int>(slotStatus));
                setGpuBackendFailureDetail(
                    seg, "composite replay gap slot " +
                             std::to_string(active.slotIdx) + " (" +
                             slots_[active.slotIdx].ident.opName + ") returned " +
                             statusName_gpu(slotStatus) + " (" +
                             std::to_string(static_cast<int>(slotStatus)) + ")");
                return slotStatus;  // replayGuard restores tl_dspReplayActive
              }
              if (needsShapeAwareGapExec &&
                  slotOutputBuffersChanged(activeSlot, outputSlots_, totalOutputSlots_,
                                           shapeAwareOutputBufsBefore,
                                           NativeDynamicShapePlan::MAX_OUTPUTS_PER_SLOT)) {
                gapOutputPointersChanged = true;
                DSP_DIAG_SLOT(SHAPE, active.slotIdx,
                    "GAP_DYNAMIC_OUTPUT_REBOUND: slot=%d op=%s executeCount=%d",
                    active.slotIdx, activeSlot.ident.opName.c_str(), executeCount_);
              }
              if (executionTimingEnabled_) nExecSlots++;
              if (collectExecOpNames && active.slotIdx >= 0 && active.slotIdx < numSlots_) {
                execOpCounts[slots_[active.slotIdx].ident.opName]++;
              }
              break;
            }
          }
        }
      } else {
        // ── CLASSIFICATION PATH: run full logic, optionally build cache ──
        bool buildingCache = !planLifecycle_.isSlotBySlot() && executeCount_ >= 2
                             && !activeGapSlotsCachedSet_.count(gapCacheKey);
        if (buildingCache) {
          cachedActiveGapSlotsMap_[gapCacheKey].clear();
          cachedActiveGapSlotsMap_[gapCacheKey].reserve(128);  // ~82 expected
        }

      for (int s = unit.startSlot; s <= unit.endSlot; s++) {
        // ── Frozen constant / identity / fused-tail early skip ────────────
        if (!planLifecycle_.isSlotBySlot() && executeCount_ >= 2) {
          auto& gapSlot = slots_[s];
          if (gapSlot.frozenConstantSlot()) {
            // No cache entry needed — frozen constants never do anything
            continue;
          }
          if (gapSlot.isIdentityOp()) {
            if (gapSlot.wiring.numOutputs >= 1) {
              int si = gapSlot.wiring.outputSlotIndices[0];
              if (si >= 0 && si < totalOutputSlots_ && outputSlots_[si] != nullptr) {
                outputSlots_[si]->tickWriteDevice();
              }
              if (buildingCache) {
                cachedActiveGapSlotsMap_[gapCacheKey].push_back({s, ActiveSlotAction::IDENTITY_TICK, -1, si});
              }
            }
            continue;
          }
          if (gapSlot.fusedChain.isFusedChainTail) continue;
        }

        // ── Batched GEMM dispatch in gap loop ──────────────────────────
        if (!batchedGemmGroups_.empty() && s < (int)slotToBatchedGemmGroup_.size()) {
          int bgIdx = slotToBatchedGemmGroup_[s];
          if (bgIdx >= 0 && bgIdx < (int)batchedGemmGroups_.size()) {
            const bool isGroupTrigger = s == batchedGemmGroups_[bgIdx].triggerSlot;
            void* groupSlotBufsBefore[NativeDynamicShapePlan::MAX_OUTPUTS_PER_SLOT];
            if (!skipPtrTracking && !gapOutputPointersChanged) {
              snapshotSlotOutputBuffers(slots_[s], outputSlots_, totalOutputSlots_,
                                        groupSlotBufsBefore, NativeDynamicShapePlan::MAX_OUTPUTS_PER_SLOT);
            }
            bool batched = false;
            Status groupSlotStatus = runBatchedGemmGroupSlot(s, bgIdx, batched);
            if (groupSlotStatus != Status::OK) {
              DSP_DIAG(EXECUTE,
                       "COMPOSITE_REPLAY: batched GEMM group %d FAILED at slot %d status=%s (%d)",
                       bgIdx, s, statusName_gpu(groupSlotStatus),
                       static_cast<int>(groupSlotStatus));
              setGpuBackendFailureDetail(
                  seg, "composite replay batched GEMM group " +
                           std::to_string(bgIdx) + " at slot " +
                           std::to_string(s) + " returned " +
                           statusName_gpu(groupSlotStatus) + " (" +
                           std::to_string(static_cast<int>(groupSlotStatus)) + ")");
              return groupSlotStatus;  // replayGuard restores tl_dspReplayActive
            }
            if (!skipPtrTracking && !gapOutputPointersChanged &&
                slotOutputBuffersChanged(slots_[s], outputSlots_, totalOutputSlots_,
                                         groupSlotBufsBefore, NativeDynamicShapePlan::MAX_OUTPUTS_PER_SLOT)) {
              gapOutputPointersChanged = true;
            }
            // A group slot caches a group action, never EXECUTE: the cached path
            // decides per invocation whether the batch runs or already ran.
            if (buildingCache) {
              cachedActiveGapSlotsMap_[gapCacheKey].push_back(
                  {s, isGroupTrigger ? ActiveSlotAction::BATCHED_GEMM : ActiveSlotAction::SKIP, bgIdx, -1});
            }
            continue;
          }
        }

        // ── View-op fast path ──
        if (!viewFastpathDisabled &&
            s < totalOutputSlots_ &&
            slots_[s].isViewCapableOp() &&
            !slots_[s].flags.isDynamicShape &&
            !slots_[s].hasValueDependentShape() &&
            slots_[s].slotPhase.isSealed() &&
            slots_[s].wiring.numInputs >= 1 &&
            slots_[s].wiring.numOutputs >= 1) {
          int outSi = slots_[s].wiring.outputSlotIndices[0];
          if (outSi >= 0 && outSi < totalOutputSlots_) {
            NDArray* currentOut = outputSlots_[outSi];
            int inSrc = slots_[s].wiring.inputSourceIndices[0];
            NDArray* input0 = planSourceArray(inSrc, effectiveExternals, numExt, outputSlots_, totalOutputSlots_);
            if (currentOut != nullptr && input0 != nullptr &&
                currentOut->dataBuffer() != nullptr &&
                currentOut->dataBuffer() == input0->dataBuffer()) {
              currentOut->tickWriteDevice();
              dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
              if (buildingCache) {
                cachedActiveGapSlotsMap_[gapCacheKey].push_back({s, ActiveSlotAction::VIEW_TICK, -1, outSi});
              }
              continue;
            }
          }
        }

        // ── Full executeSlot path ──
        // Value-dependent view/copy slots with an intact frozen publication
        // bypass the full shape-aware executor here exactly like in the cached
        // fast path above: aliases tick (no device work), copies dispatch via
        // executeSlotGapFast with the frozen shape override. The cached-path
        // validity checks run every step on both paths, so classification and
        // steady state observe the same conditions.
        {
          NativeSlot& clsSlot = slots_[s];
          bool clsTickOnly = false;
          const bool clsFast =
              clsSlot.hasValueDependentShape() && !viewFastpathDisabled &&
              executeCount_ >= 4 &&
              valueDepGapSlotFastEligible(clsSlot, outputSlots_, totalOutputSlots_,
                                          effectiveExternals, numExt, &clsTickOnly);
          if (clsFast && clsTickOnly) {
            int clsOutSi = clsSlot.wiring.outputSlotIndices[0];
            if (clsOutSi >= 0 && clsOutSi < totalOutputSlots_ &&
                outputSlots_[clsOutSi] != nullptr) {
              outputSlots_[clsOutSi]->tickWriteDevice();
              dirtySlotGenerations_[clsOutSi] = currentDirtyGeneration_;
            }
            clsSlot.bumpGeneration();
            if (buildingCache) {
              cachedActiveGapSlotsMap_[gapCacheKey].push_back({s, ActiveSlotAction::VIEW_TICK, -1, clsOutSi});
            }
            if (executionTimingEnabled_) nExecSlots++;
            if (collectExecOpNames) {
              execOpCounts[clsSlot.ident.opName]++;
            }
            continue;
          }
          if (clsFast) {
            auto clsStatus = executeSlotGapFast(s, effectiveExternals, numExt);
            if (clsStatus != Status::OK) {
              DSP_DIAG(EXECUTE,
                       "COMPOSITE_REPLAY: gap slot %d FAILED status=%s (%d)",
                       s, statusName_gpu(clsStatus), static_cast<int>(clsStatus));
              setGpuBackendFailureDetail(
                  seg, "composite replay gap slot " +
                           std::to_string(s) + " (" +
                           clsSlot.ident.opName + ") returned " +
                           statusName_gpu(clsStatus) + " (" +
                           std::to_string(static_cast<int>(clsStatus)) + ")");
              return clsStatus;
            }
            if (buildingCache) {
              cachedActiveGapSlotsMap_[gapCacheKey].push_back({s, ActiveSlotAction::EXECUTE, -1, -1});
            }
            if (executionTimingEnabled_) {
              nGapFastSlots++;
              nExecSlots++;
            }
            if (collectExecOpNames) {
              execOpCounts[clsSlot.ident.opName]++;
            }
            continue;
          }
        }
        void* outputBufsBefore[NativeDynamicShapePlan::MAX_OUTPUTS_PER_SLOT];
        if (!skipPtrTracking && !gapOutputPointersChanged) {
          snapshotSlotOutputBuffers(slots_[s], outputSlots_, totalOutputSlots_,
                                    outputBufsBefore, NativeDynamicShapePlan::MAX_OUTPUTS_PER_SLOT);
        }

        auto slotStatus = executeSlot(s, effectiveExternals, numExt, stream);
        if (slotStatus != Status::OK) {
          DSP_DIAG(EXECUTE,
                   "COMPOSITE_REPLAY: gap slot %d FAILED status=%s (%d)",
                   s, statusName_gpu(slotStatus), static_cast<int>(slotStatus));
          setGpuBackendFailureDetail(
              seg, "composite replay gap slot " + std::to_string(s) +
                       " (" + slots_[s].ident.opName + ") returned " +
                       statusName_gpu(slotStatus) + " (" +
                       std::to_string(static_cast<int>(slotStatus)) + ")");
          return slotStatus;  // replayGuard restores tl_dspReplayActive
        }
        if (!skipPtrTracking && !gapOutputPointersChanged &&
            slotOutputBuffersChanged(slots_[s], outputSlots_, totalOutputSlots_,
                                     outputBufsBefore, NativeDynamicShapePlan::MAX_OUTPUTS_PER_SLOT)) {
          gapOutputPointersChanged = true;
        }
        if (buildingCache) {
          cachedActiveGapSlotsMap_[gapCacheKey].push_back({s, ActiveSlotAction::EXECUTE, -1, -1});
        }
        if (collectExecOpNames) {
          execOpCounts[slots_[s].ident.opName]++;
        }
      }

        if (buildingCache) {
          activeGapSlotsCachedSet_.insert(gapCacheKey);
          DSP_DIAG(EXECUTE, "COMPOSITE_REPLAY: gap[%d-%d] cached %d active gap slots out of %d total (%.1f%% skip rate)",
                   unit.startSlot, unit.endSlot,
                   static_cast<int>(cachedActiveGapSlotsMap_[gapCacheKey].size()),
                   unit.endSlot - unit.startSlot + 1,
                   100.0 * (1.0 - static_cast<double>(cachedActiveGapSlotsMap_[gapCacheKey].size()) /
                            std::max(1, unit.endSlot - unit.startSlot + 1)));
        }
      }  // end classification vs cached path

      // replayGuard destructor restores tl_dspReplayActive at scope end
      gapSlotsExecutedSinceArgCopy = gapOutputPointersChanged;
      DSP_DIAG(EXECUTE,
               "COMPOSITE_REPLAY: gap [%d-%d] outputPtrChanged=%d%s",
               unit.startSlot, unit.endSlot,
               gapOutputPointersChanged ? 1 : 0,
               gapOutputPointersChanged ? " -> refresh arg table before next Triton replay"
                                        : " -> skip arg table refresh");

      // Cross-stream sync after gap ops
      {
        auto* lcStream = LaunchContext::defaultContext()->getCudaStream();
        cudaStream_t gapStream = lcStream ? *lcStream : nullptr;
        if (gapStream != nullptr && gapStream != cudaStr) {
          cudaEvent_t evt = reinterpret_cast<cudaEvent_t>(execCtx->crossStreamEvent);
          cudaEventRecord(evt, gapStream);
          cudaStreamWaitEvent(cudaStr, evt, 0);
        }
      }
      if (executionTimingEnabled_) {
        long long geUs = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - tGE0).count();
        tGapExecUs += geUs;
        nGapUnits++;
        sched.recordUnitPerf(static_cast<size_t>(&unit - sched.units.data()), geUs);
      }

    } else {  // REPLAY_UNIT_TRITON_ISLAND without a merged group
      // Composite capture tags every island as a merged-group leader or member, or
      // aborts and clears every tag, so a replay-ready schedule never contains an
      // untagged island. No per-island replay graph is ever recorded; executing the
      // island slot-by-slot here would silently turn replay into eager execution.
      // (R's alternate path for this branch fell back to slot-by-slot execution via
      // an executeSlot loop whenever sched.compositeReplayHandles[idx] was not ready,
      // on the theory that capture "hasn't completed yet" after warmup/shape-drift
      // recompilation. That justification doesn't hold: real warmup runs through the
      // separate executeSegmentSlotBySlot/segDispatchCaptureOrDirect path on a warmupSeg
      // copy, and compositeReplay asserts phase >= SHAPES_FROZEN before this point, so a
      // not-ready handle here is a capture bug, not a timing window. This is the same
      // feedback_never_fallback pattern AGENTS.md bans — fail closed instead.)
      DSP_DIAG(FALLBACK,
               "COMPOSITE_REPLAY: island %d [%d-%d] has no merged replay group — failing closed",
               unit.islandIndex, unit.startSlot, unit.endSlot);
      SegmentLifecycle::markFailed(seg.exec, "composite_replay_unmerged_island",
                                   seg.def.startSlot, seg.def.endSlot);
      return setGpuBackendFailureDetail(
          seg, "composite replay reached Triton island " + std::to_string(unit.islandIndex) +
                   " [" + std::to_string(unit.startSlot) + "-" +
                   std::to_string(unit.endSlot) +
                   "] that composite capture never assigned to a merged replay group");
    }
  }


  auto tActTick = executionTimingEnabled_ ? Clock::now() : Clock::time_point{};

  // Diagnostic: check final output after composite replay
  dumpSegFinalArgmax(seg, outputSlots_, totalOutputSlots_, numSlots_, slots_,
                     cudaStr, "POST_COMPOSITE_REPLAY_ARGMAX", seg.exec.executionCount);

  // ── CRITICAL-PATH TIMING (active when executionTimingEnabled_) ──────────────
  if (executionTimingEnabled_) {
    auto tDone = Clock::now();
    auto totalUs = std::chrono::duration_cast<std::chrono::microseconds>(tDone - t0).count();
    auto prezeroUs = std::chrono::duration_cast<std::chrono::microseconds>(tPrezero - t0).count();
    auto actTickUs = std::chrono::duration_cast<std::chrono::microseconds>(tActTick - t0).count();
    auto unitsUs = actTickUs - prezeroUs;
    auto phaseUs = [&](Clock::time_point from, Clock::time_point to) {
      return static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(to - from).count());
    };
    DSP_DIAG(TIMING,
             "COMPOSITE_REPLAY_PREZERO: preReplaySync=%lldus addrValidate=%lldus aliasPreflight=%lldus "
             "args=%lldus gapPrezero=%lldus",
             phaseUs(t0, tPreSynced), phaseUs(tPreSynced, tValidated), phaseUs(tValidated, tAliasChecked),
             phaseUs(tAliasChecked, tArgsReady), phaseUs(tArgsReady, tPrezero));
    DSP_DIAG(TIMING,
             "COMPOSITE_REPLAY_TIMING: total=%lldus prezero=%lldus units=%lldus "
             "execCount=%d mergedGroups=%d "
             "BREAKDOWN: mergedLaunch=%lldus(%d) mergedDirty=%lldus gapExec=%lldus(%d) "
             "argRefresh=%lldus(%d) "
             "GAP_SLOTS: exec=%d tick=%d bgemm=%d "
             "GAP_EXEC_PATHS: fast=%lldus(%d) shapeAware=%lldus(%d)",
             totalUs, prezeroUs, unitsUs, seg.exec.executionCount,
             static_cast<int>(sched.mergedReplayHandles.size()),
             tMergedLaunchUs, nMergedLaunches, tMergedDirtyUs,
             tGapExecUs, nGapUnits,
             tArgRefreshUs, nArgRefreshes,
             nExecSlots, nTickSlots, nBatchedGemmSlots,
             tGapFastSlotUs, nGapFastSlots,
             tGapShapeAwareSlotUs, nGapShapeAwareSlots);
    // Per-op-name breakdown of EXECUTE gap slots (first 3 steps only to avoid log spam)
    if (!execOpCounts.empty()) {
      std::string opBreakdown = "GAP_EXEC_OPS:";
      for (auto& kv : execOpCounts) {
        opBreakdown += " " + kv.first + "=" + std::to_string(kv.second);
      }
      DSP_DIAG(TIMING, "%s", opBreakdown.c_str());
    }
    if (!shapeAwareExecOpCounts.empty()) {
      std::string opBreakdown = "GAP_SHAPE_AWARE_OPS:";
      for (auto& kv : shapeAwareExecOpCounts) {
        opBreakdown += " " + kv.first + "=" + std::to_string(kv.second);
      }
      DSP_DIAG(TIMING, "%s", opBreakdown.c_str());
    }
    if (!execOpTimeUs.empty()) {
      std::string opTiming = "GAP_EXEC_HOST_TIMING_US:";
      for (auto& kv : execOpTimeUs) {
        opTiming += " " + kv.first + "=" + std::to_string(kv.second);
      }
      DSP_DIAG(TIMING, "%s", opTiming.c_str());
    }

    // ── Per-unit performance ledger dump (Part II-G3) ────────────────────
    // Cross-execution accumulated stats per replay unit — the measured basis
    // for the replay-unit auction (G1/G2) and PGO (H1), and the automatic
    // form of the op-timing-diff regression technique. Early execs + every
    // 50th to keep logs bounded.
    if (!sched.unitPerf.empty() &&
        (seg.exec.executionCount <= 2 || seg.exec.executionCount % 50 == 0)) {
      for (size_t ui = 0; ui < sched.units.size() && ui < sched.unitPerf.size(); ui++) {
        auto& ps = sched.unitPerf[ui];
        if (ps.execs == 0) continue;
        auto& u = sched.units[ui];
        DSP_DIAG(TIMING,
                 "UNIT_LEDGER: unit=%zu kind=%s slots=[%d-%d] mg=%d execs=%lld "
                 "avgUs=%lld minUs=%lld maxUs=%lld lastUs=%lld totalUs=%lld",
                 ui,
                 u.kind == REPLAY_UNIT_GAP ? "GAP"
                     : (u.mergedGroupId >= 0 ? "MERGED" : "ISLAND"),
                 u.startSlot, u.endSlot, u.mergedGroupId, ps.execs,
                 ps.totalUs / ps.execs, ps.minUs, ps.maxUs, ps.lastUs, ps.totalUs);
      }
    }
  }

  // A complete ordered replay delivered this invocation. Merely recording or
  // instantiating its graphs never publishes an execution receipt.
  recordBackendExecution(seg);

  // Update replay tracking
  seg.exec.lastReplayExecCount = seg.exec.executionCount;

  // Exit summary: total units replayed, breakdown by kind, no failures
  DSP_DIAG(EXECUTE,
           "COMPOSITE_REPLAY_EXIT: seg[%d-%d] OK units=%d (merged=%d gaps=%d) "
           "execCount=%d",
           seg.def.startSlot, seg.def.endSlot,
           static_cast<int>(sched.units.size()),
           nMergedLaunches, nGapUnits,
           seg.exec.executionCount);

  // FORCE_RECAPTURE: invalidate after replay so next step re-captures
  if (Environment::getInstance().tritonForceRecapture()) {
    SegmentLifecycle::invalidateForRebuild(this, seg, "force_recapture_post_composite_replay");
    markBatchD2DInvalidated(seg, "force_recapture_post_composite_replay");
    DSP_DIAG(EXECUTE, "FORCE_RECAPTURE: invalidated after replay execCount=%d",
             seg.exec.executionCount);
  }

  return Status::OK;
}

// ── LRU GRAPH EVICTION ──────────────────────────────────────────────────────
// Evicts captured graphs to free GPU memory. Returns number of graphs evicted.
// When dspLruEviction is true, evicts least-recently-replayed graphs first.
// Otherwise evicts smallest (fewest nodes) first (legacy behavior).
int NativeDynamicShapePlan::evictLruGraphs(int segIdx, size_t neededBytes, void* stream) {
  auto cudaStr = (stream != nullptr) ? *static_cast<cudaStream_t*>(stream) : nullptr;
  bool lruMode = Environment::getInstance().dspLruEviction();
  int maxEvictions = Environment::getInstance().dspCaptureOomMaxRetries();
  int numEvicted = 0;

  for (int evictAttempt = 0; evictAttempt < maxEvictions; evictAttempt++) {
    // Check if we have enough memory already
    size_t gpuFree = 0, gpuTotal = 0;
    cudaMemGetInfo(&gpuFree, &gpuTotal);
    if (gpuFree >= neededBytes) {
      DSP_DIAG(MEMORY, "evictLruGraphs: have enough memory after %d evictions (%zuMB free >= %zuMB needed)",
               numEvicted, gpuFree / (1024*1024), neededBytes / (1024*1024));
      break;
    }

    // Find the best candidate to evict.
    // Composite-captured segments use a workspace-only sentinel as replayHandle
    // (state=EMPTY, isReady()=false) and store actual graphs in compositeReplayHandles[].
    // Ownership:
    //   - monolithic: seg.exec.replayHandle is READY → owns full cudaGraph + cudaGraphExec
    //   - composite:  seg.exec.replayHandle is EMPTY sentinel (workspace-only);
    //                 sched.compositeReplayHandles[i] own individual island cudaGraph+cudaGraphExec
    //   - cleanupSegmentForRebuild() → canonical cleanup of BOTH ownership paths
    int evictIdx = -1;
    if (lruMode) {
      // LRU: find segment with smallest lastReplayExecCount (least recently used)
      int lruExecCount = INT_MAX;
      for (size_t si = 0; si < segments_.size(); si++) {
        if (static_cast<int>(si) == segIdx) continue;
        auto& candidate = segments_[si];
        bool monolithicReady = candidate.exec.replayHandle && candidate.exec.replayHandle->isReady();
        bool compositeReady = hasCompositeHandles(candidate);
        if (!monolithicReady && !compositeReady) continue;
        if (candidate.exec.lastReplayExecCount < lruExecCount) {
          lruExecCount = candidate.exec.lastReplayExecCount;
          evictIdx = static_cast<int>(si);
        }
      }
    } else {
      // Smallest-first: find segment with fewest CUDA graph nodes.
      // For composite segments, sum node counts across all island handles.
      size_t smallestNodes = SIZE_MAX;
      for (size_t si = 0; si < segments_.size(); si++) {
        if (static_cast<int>(si) == segIdx) continue;
        auto& candidate = segments_[si];
        bool monolithicReady = candidate.exec.replayHandle && candidate.exec.replayHandle->isReady();
        bool compositeReady = hasCompositeHandles(candidate);
        if (!monolithicReady && !compositeReady) continue;
        size_t nodeCount = 0;
        if (monolithicReady) {
          auto* cudaReplay = dynamic_cast<CudaGraphReplayHandle*>(candidate.exec.replayHandle.get());
          nodeCount = cudaReplay ? cudaReplay->getNumNodes() : 1;
        } else {
          // Composite: sum node counts across merged + individual handles
          for (auto& h : candidate.exec.compositeReplaySchedule.mergedReplayHandles) {
            if (h && h->isReady()) {
              auto* cr = dynamic_cast<CudaGraphReplayHandle*>(h.get());
              nodeCount += cr ? cr->getNumNodes() : 1;
            }
          }
          for (auto& h : candidate.exec.compositeReplaySchedule.compositeReplayHandles) {
            if (h && h->isReady()) {
              auto* cr = dynamic_cast<CudaGraphReplayHandle*>(h.get());
              nodeCount += cr ? cr->getNumNodes() : 1;
            }
          }
        }
        if (nodeCount == 0) nodeCount = 1;
        if (nodeCount < smallestNodes) {
          smallestNodes = nodeCount;
          evictIdx = static_cast<int>(si);
        }
      }
    }

    if (evictIdx < 0) {
      DSP_DIAG(MEMORY, "evictLruGraphs: no more evictable segments (evicted %d)", numEvicted);
      break;
    }

    // Evict the selected segment via cleanupSegmentForRebuild(), which releases
    // both monolithic replayHandle and composite island handles.
    auto& evictSeg = segments_[evictIdx];
    bool evictIsComposite = hasCompositeHandles(evictSeg);
    DSP_DIAG(MEMORY, "evictLruGraphs: evicting seg[%d-%d] (lruExec=%d, captureMode=%s, algo=%s) "
                     "for seg idx=%d (attempt %d/%d)",
             evictSeg.def.startSlot, evictSeg.def.endSlot, evictSeg.exec.lastReplayExecCount,
             evictIsComposite ? "composite" : "monolithic",
             lruMode ? "LRU" : "smallest", segIdx, evictAttempt + 1, maxEvictions);

    SegmentLifecycle::invalidateForRebuild(this, evictSeg, "lru_eviction");

    numEvicted++;

    DSP_DIAG(MEMORY, "evictLruGraphs: invalidated seg[%d-%d] without blocking stream sync",
             evictSeg.def.startSlot, evictSeg.def.endSlot);
    // invalidateForRebuild frees CUDA graph resources; no single expected
    // code here. Report, then clear before the next eviction/retry.
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "evictLruGraphs: pending CUDA error after eviction");
  }

  // Final pool trim after evictions
  if (numEvicted > 0) {
    int deviceId = 0;
    cudaGetDevice(&deviceId);
    memory::CudaMemoryPool::getInstance().trimPool(deviceId);
    DSP_DIAG(MEMORY, "evictLruGraphs: evicted %d segments, trimmed pool on device %d", numEvicted, deviceId);
  }

  return numEvicted;
}


// ── PROACTIVE PRE-CAPTURE MEMORY CLEANUP ───────────────────────────────────
// Called before workspace allocation when about to capture a graph.
// Frees cached-but-unused GPU memory and evicts LRU graphs if needed.
void NativeDynamicShapePlan::proactivePreCaptureMemoryCleanup(GraphSegment& seg, int segIdx, void* stream) {
  auto cudaStr = (stream != nullptr) ? *static_cast<cudaStream_t*>(stream) : nullptr;
  int deviceId = 0;
  cudaGetDevice(&deviceId);

  // 1. Trim CUDA memory pool — cheap, can reclaim hundreds of MB
  DSP_DIAG(MEMORY, "proactive cleanup: trimming pool on device %d for seg[%d-%d]",
           deviceId, seg.def.startSlot, seg.def.endSlot);
  memory::CudaMemoryPool::getInstance().trimPool(deviceId);
  if (cudaStr != nullptr) {
    memory::CudaMemoryPool::getInstance().trimPoolOnStream(deviceId, cudaStr);
  }

  // 2. Check if we have enough memory
  size_t gpuFree = 0, gpuTotal = 0;
  cudaMemGetInfo(&gpuFree, &gpuTotal);

  // Estimate needed: the plan-owned capture workspace, cuBLAS workspace
  // (when not allocated), and safety margin. A workspace referenced by a live
  // cached CUDA graph cannot be borrowed from another plan.
  size_t neededBytes = 0;
  if (sharedCaptureWorkspace_ == nullptr) {
    neededBytes += tritonCaptureWorkspaceSize();
  }
  if (cublasWorkspaceBuffer_ == nullptr) {
    neededBytes += Environment::getInstance().dspCublasWorkspaceMb() * 1024ULL * 1024ULL;
  }
  const size_t captureSafetyBytes = cudaGraphCaptureSafetyBytes();
  neededBytes += captureSafetyBytes;

  DSP_DIAG(MEMORY, "proactive cleanup: gpuFree=%zuMB, needed=%zuMB (ws=%zuMB, cublas=%zuMB, safety=%zuMB) for seg[%d-%d]",
           gpuFree / (1024*1024), neededBytes / (1024*1024),
           (sharedCaptureWorkspace_ == nullptr ? tritonCaptureWorkspaceSize() : 0) / (1024*1024),
           (cublasWorkspaceBuffer_ == nullptr ? (size_t)(Environment::getInstance().dspCublasWorkspaceMb()) : 0),
           captureSafetyBytes / (1024*1024),
           seg.def.startSlot, seg.def.endSlot);

  if (gpuFree >= neededBytes) {
    DSP_DIAG(MEMORY, "proactive cleanup: sufficient memory (%zuMB >= %zuMB), no eviction needed",
             gpuFree / (1024*1024), neededBytes / (1024*1024));
    return;
  }

  // 3. LRU eviction
  DSP_DIAG(MEMORY, "proactive cleanup: insufficient memory (%zuMB < %zuMB), starting LRU eviction",
           gpuFree / (1024*1024), neededBytes / (1024*1024));
  int numEvicted = evictLruGraphs(segIdx, neededBytes, stream);

  // 4. Final trim after evictions
  if (numEvicted > 0) {
    memory::CudaMemoryPool::getInstance().trimPool(deviceId);
  }

  // Log final state
  cudaMemGetInfo(&gpuFree, &gpuTotal);
  DSP_DIAG(MEMORY, "proactive cleanup complete: evicted=%d, gpuFree=%zuMB/%zuMB for seg[%d-%d]",
           numEvicted, gpuFree / (1024*1024), gpuTotal / (1024*1024),
           seg.def.startSlot, seg.def.endSlot);
}

void NativeDynamicShapePlan::markReplayInvariantInvalidatedForDispatch(
    GraphSegment& seg, const char* reason,
    bool& extAddrsStable, bool& hasReplayHandle,
    bool& replayHandleNull, bool& hasComposite) {
  DSP_DIAG(EXECUTE,
           "REPLAY_INVARIANT_INVALIDATED: seg[%d-%d] reason=%s "
           "before{batchD2D=%d extAddrsStable=%d hasReplayHandle=%d "
           "replayHandleNull=%d hasComposite=%d} -> "
           "after{batchD2D=0 extAddrsStable=0 hasReplayHandle=0 "
           "replayHandleNull=1 hasComposite=0}",
           seg.def.startSlot, seg.def.endSlot, reason ? reason : "?",
           batchD2DCount_, extAddrsStable ? 1 : 0,
           hasReplayHandle ? 1 : 0, replayHandleNull ? 1 : 0,
           hasComposite ? 1 : 0);
  markBatchD2DInvalidated(seg, reason);
  extAddrsStable = false;
  hasReplayHandle = false;
  replayHandleNull = true;
  hasComposite = false;
}

void NativeDynamicShapePlan::markBatchD2DInvalidated(GraphSegment& seg, const char* reason) {
  DSP_DIAG(EXECUTE,
           "BATCH_D2D_INVALIDATED: seg[%d-%d] reason=%s batchD2DCount %d -> 0",
           seg.def.startSlot, seg.def.endSlot, reason ? reason : "?",
           batchD2DCount_);
  batchD2DCount_ = 0;
}

void NativeDynamicShapePlan::markGapOpsCapturedInGraph(
    GraphSegment& seg, bool captured, const char* reason) {
  DSP_DIAG(EXECUTE,
           "GAP_OPS_CAPTURED_FLAG: seg[%d-%d] reason=%s gapOpsCapturedInGraph %d -> %d",
           seg.def.startSlot, seg.def.endSlot, reason ? reason : "?",
           seg.exec.gapOpsCapturedInGraph ? 1 : 0, captured ? 1 : 0);
  seg.exec.gapOpsCapturedInGraph = captured;
}

void NativeDynamicShapePlan::markStaleGapGraphInvalidatedForDispatch(
    GraphSegment& seg, const char* reason, int captureMinExec,
    bool& extAddrsStable, bool& hasReplayHandle,
    bool& replayHandleNull, bool& isTritonCompiled) {
  DSP_DIAG(EXECUTE,
           "STALE_GAP_GRAPH_DISPATCH_RESET: seg[%d-%d] reason=%s "
           "before{batchD2D=%d gapOpsCaptured=%d executionCount=%d "
           "extAddrsStable=%d hasReplayHandle=%d replayHandleNull=%d "
           "isTritonCompiled=%d} -> after{batchD2D=0 gapOpsCaptured=0 "
           "executionCount=%d extAddrsStable=0 hasReplayHandle=0 "
           "replayHandleNull=1 isTritonCompiled=0}",
           seg.def.startSlot, seg.def.endSlot, reason ? reason : "?",
           batchD2DCount_, seg.exec.gapOpsCapturedInGraph ? 1 : 0,
           seg.exec.executionCount, extAddrsStable ? 1 : 0,
           hasReplayHandle ? 1 : 0, replayHandleNull ? 1 : 0,
           isTritonCompiled ? 1 : 0, captureMinExec);
  markBatchD2DInvalidated(seg, reason);
  markGapOpsCapturedInGraph(seg, false, reason);
  seg.exec.executionCount = captureMinExec;
  extAddrsStable = false;
  hasReplayHandle = false;
  replayHandleNull = true;
  isTritonCompiled = false;
}

Status NativeDynamicShapePlan::segDispatchReplay(
    GraphSegment& seg, NDArray** externalArrays, int numExt, void* stream,
    bool allowTritonCudaGraphReplay,
    bool createValuesStable, bool extAddrsStable,
    LongType segShapeKey, const char* backendName,
    bool& handled) {

  handled = false;

  // Replay is for stable graphs only. A device shift forbids replay for this
  // segment permanently — always fall through to slot-by-slot execution.
  if (seg.exec.replayForbidden) {
    DSP_DIAG(EXECUTE,
             "REPLAY_FORBIDDEN_SKIP: seg[%d-%d] reason=%s — slot-by-slot execution",
             seg.def.startSlot, seg.def.endSlot,
             seg.exec.replayForbiddenReason ? seg.exec.replayForbiddenReason : "unknown");
    return Status::OK;
  }

  bool hasComposite = hasCompositeHandles(seg);
  // gapOpsCapturedInGraph=true when monolithic (native-only) capture was used — gaps are
  // baked into the CUDA graph and must NOT be re-run live via compositeReplay.
  // The capture-path guard (ctx.nativeOnlyGraphCapture at line 3310) prevents composite
  // handles from being created for monolithic segments; this belt-and-suspenders check
  // catches any residual handles that might survive a plan rebuild or lifecycle edge case.
  //
  // RESTORE green (5f3f34b2a4) MONOLITHIC_REPLAY_GAP_DEMOTE invariant: a composite-captured
  // segment with LIVE cuBLAS gap slots (replayStability.gapSlotCount()>0) MUST replay via
  // composite so the gap matmuls re-run live with this step's KV/hidden values. The DSP/Triton
  // dispatch refactor let an erroneously-set hasGapsInGraph() (e.g. via the zero-node
  // native-capture fallback) drop such a segment into monolithic replay of capture-time baked
  // gaps → stale KV/hidden at step 6+ → wrong tokens (regression vs green). gapSlotCount() is
  // the cached structural live-gap count, so this adds no per-step recompute / perf cost.
  const bool segmentHasLiveGaps = seg.exec.replayStability.gapSlotCount() > 0;
  bool compositeReplayReady = hasComposite && (!seg.exec.hasGapsInGraph() || segmentHasLiveGaps);

  DSP_DIAG(EXECUTE, "COMPOSITE_REPLAY_READY_CHECK: seg[%d-%d] compositeReplayReady=%d "
                    "hasCompositeHandles=%d gapsInGraph=%d compiledBy='%s' execCount=%d",
           seg.def.startSlot, seg.def.endSlot, compositeReplayReady ? 1 : 0,
           hasComposite ? 1 : 0, seg.exec.hasGapsInGraph() ? 1 : 0,
           seg.exec.compiledByBackend.empty() ? "(empty)" : seg.exec.compiledByBackend.c_str(),
           seg.exec.executionCount);

  if (allowTritonCudaGraphReplay &&
      compositeReplayReady &&
      seg.exec.cachedShapeKey == segShapeKey &&
      createValuesStable &&
      extAddrsStable) {

    DSP_DIAG(EXECUTE, "COMPOSITE_REPLAY_ENTER: seg[%d-%d] → compositeReplay()",
             seg.def.startSlot, seg.def.endSlot);

    auto replayStatus = compositeReplay(seg, seg.exec.compositeReplaySchedule,
                                        externalArrays, numExt, stream);
    if (replayStatus == Status::OK) {
      seg.exec.executionCount++;
      totalGraphReplays_++;
      if (seg.exec.compiledByBackend.empty()) seg.exec.compiledByBackend = backendName;
      // Structured trace: lifecycle transition to REPLAYING.
      {
        int rlSegIdx = -1;
        for (int si = 0; si < static_cast<int>(segments_.size()); si++) {
          if (&segments_[si] == &seg) { rlSegIdx = si; break; }
        }
        DSP_TRACE_LIFECYCLE(trace_,
                            static_cast<int8_t>(rlSegIdx),
                            static_cast<uint8_t>(seg.exec.segPhase.toLegacyCode()),
                            static_cast<uint8_t>(SegmentLifecycleState::REPLAYING),
                            static_cast<uint32_t>(executeCount_));
      }
      // markCaptured() now transitions directly to REPLAYING — no separate
      // CAPTURED→REPLAYING step needed on first replay.

      // Assertion 3: Post-replay output non-zero check.
      // After the first capture step (execCount > 1), the last output slot of this
      // segment should contain non-zero values if any real compute happened.
      // An all-zero last-slot at execCount > 1 often indicates:
      //   - Graph captured with zeroed buffers and never wrote real values
      //   - Prezero wiping outputs that were never re-populated
      //   - Stale actuality flags causing the graph to read wrong inputs
      // Gated on EXECUTE diagnostics to avoid overhead in production.
      if (seg.exec.executionCount > 1 &&
          DspDiagnostics::getInstance().isEnabled(DSP_DIAG_EXECUTE)) {
        // Find the last occupied output slot in this segment.
        int lastSlot = -1;
        for (int s = seg.def.endSlot; s >= seg.def.startSlot; s--) {
          if (s < totalOutputSlots_ && outputSlots_[s] != nullptr &&
              outputSlots_[s]->dataBuffer() != nullptr &&
              !outputSlots_[s]->dataBuffer()->isClosed() &&
              outputSlots_[s]->lengthOf() > 0) {
            lastSlot = s;
            break;
          }
        }
        if (lastSlot >= 0) {
          NDArray* checkArr = outputSlots_[lastSlot];
          DSP_DIAG(EXECUTE,
                   "POST_REPLAY_OUTPUT_METADATA: seg[%d-%d] execCount=%d "
                   "lastSlot=%d len=%lld special=%p asyncValues=true",
                   seg.def.startSlot, seg.def.endSlot, seg.exec.executionCount,
                   lastSlot, (long long)checkArr->lengthOf(),
                   checkArr->dataBuffer() != nullptr ? checkArr->dataBuffer()->special() : nullptr);
        }
      }
    }
    // Pre-launch merged-graph drift requests a segment-local rebuild. Keep the
    // transition atomic inside this dispatch: invalidate the stale capture and
    // compiled artifact, run one coherent warmup for the current invocation, then
    // immediately rebuild the owner-scoped backend artifact before later segments run.
    if (replayStatus == Status::MAYBE) {
      DSP_DIAG(EXECUTE,
               "COMPOSITE_REPLAY_REBUILD: seg[%d-%d] pre-launch address drift — "
               "running bounded warmup and immediate recompile",
               seg.def.startSlot, seg.def.endSlot);
      handled = true;
      return rebuildSegmentAfterPreLaunchReplayDrift(
          seg, externalArrays, numExt, stream, "merged_graph_addr_drift");
    }

    // A different KERNEL_FAILURE may already have performed full invalidation.
    // Fail closed instead of falling through to capture/direct with an erased
    // owner-scoped backend artifact; the original failure remains observable.
    if (replayStatus == Status::KERNEL_FAILURE && seg.exec.replayHandle == nullptr) {
      DSP_DIAG(EXECUTE,
               "COMPOSITE_REPLAY_INVALIDATED: seg[%d-%d] graph and compiled artifact "
               "were invalidated during replay — failing closed",
               seg.def.startSlot, seg.def.endSlot);
      handled = true;
      return replayStatus;
    }
    // Any remaining KERNEL_FAILURE may follow a partially executed replay schedule.
    // Re-running the segment can duplicate in-place KV/recurrent updates, so fail closed.
    if (replayStatus == Status::KERNEL_FAILURE) {
      DSP_DIAG(EXECUTE,
               "COMPOSITE_REPLAY_KERNEL_FAILURE: seg[%d-%d] replay failed with handles intact — "
               "failing closed because replay progress is not retry-safe",
               seg.def.startSlot, seg.def.endSlot);
      handled = true;
      return replayStatus;
    }
    handled = true;
    return replayStatus;
  } else if (compositeReplayReady) {
    // Composite handles exist but a condition blocked replay — log which one.
    DSP_DIAG(EXECUTE, "COMPOSITE_REPLAY_BLOCKED: seg[%d-%d] allowReplay=%d shapeKeyMatch=%d "
             "(cached=%lld current=%lld) createValuesStable=%d extAddrsStable=%d "
             "— falling through to monolithic/capture path",
             seg.def.startSlot, seg.def.endSlot,
             allowTritonCudaGraphReplay ? 1 : 0,
             (seg.exec.cachedShapeKey == segShapeKey) ? 1 : 0,
             (long long)seg.exec.cachedShapeKey, (long long)segShapeKey,
             createValuesStable ? 1 : 0,
             extAddrsStable ? 1 : 0);
  }

  // ── MONOLITHIC REPLAY ─────────────────────────────────────────────────────
  // If composite handles aren't available but a monolithic replayHandle exists
  // (captured via the monolithic capture path), replay it directly.
  // All-frozen-constant segments are skipped before reaching here (their
  // replayHandle is cleared by ZERO_NODE_REJECT in the capture path).
  //
  // Gap ops are included in the monolithic CUDA graph when nativeOnlyGraphCapture
  // was used (compiledByBackend == "CUDA", gapOpsCapturedInGraph == true).
  // No demotion is needed — the monolithic graph is complete.
  // When createOpsExcludedFromGraph=true, create ops run live before cudaGraphLaunch
  // (see replayMonolithicGraph step 0.5), so their input values changing per decode
  // step is safe.  The createValuesStable check is bypassed in that case.
  const bool createStableForReplay = createValuesStable || seg.exec.createOpsExcludedFromGraph;
  if (allowTritonCudaGraphReplay &&
      seg.exec.replayHandle != nullptr &&
      seg.exec.replayHandle->isReady() &&
      seg.exec.cachedShapeKey == segShapeKey &&
      createStableForReplay &&
      extAddrsStable) {

    DSP_DIAG(EXECUTE, "MONOLITHIC_REPLAY_ENTER: seg[%d-%d] replayHandle=%p execCount=%d "
             "(createValuesStable=%d createOpsExcluded=%d)",
             seg.def.startSlot, seg.def.endSlot,
             (void*)seg.exec.replayHandle.get(), seg.exec.executionCount,
             createValuesStable ? 1 : 0, seg.exec.createOpsExcludedFromGraph ? 1 : 0);

    // Pre-replay sync: H2D variable inputs + cross-stream ordering.
    // performPreReplaySync is idempotent (dedup via PlanExecutionContext flags).
    DspStagingSyncResult syncResult = performPreReplaySync(
        externalArrays, numExt, stream, "monolithicReplay");
    if (!syncResult.ok() || (numExt > 0 && syncResult.effectiveExternals == nullptr)) {
      DSP_DIAG(EXECUTE,
               "monolithicReplay: input staging failed status=%d cudaError=%d — aborting",
               static_cast<int>(syncResult.status), syncResult.cudaError);
      return setGpuBackendFailureDetail(
          seg, "monolithic replay input staging failed: syncStatus=" +
                   std::to_string(static_cast<int>(syncResult.status)) +
                   ", cudaError=" + std::to_string(syncResult.cudaError) +
                   " (" + cudaGetErrorString(
                       static_cast<cudaError_t>(syncResult.cudaError)) + ")");
    }
    NDArray** effectiveExternals = syncResult.effectiveExternals;

    // Consolidated replay: arg refresh + prezero + cuBLAS zero + replay +
    // counters + post-fixup + verify — all in one call.
    auto replayStatus = replayMonolithicGraph(seg, effectiveExternals, numExt,
                                              stream, "gpubackend_monolithic");
    if (replayStatus == Status::MAYBE) {
      handled = true;
      return rebuildSegmentAfterPreLaunchReplayDrift(
          seg, externalArrays, numExt, stream, "monolithic_slot_addr_drift");
    }
    if (replayStatus != Status::OK) {
      DSP_DIAG(EXECUTE,
               "MONOLITHIC_REPLAY_FAILED: seg[%d-%d] status=%s (%d) — failing closed",
               seg.def.startSlot, seg.def.endSlot,
               dsp::dspStatusName(replayStatus), static_cast<int>(replayStatus));
      handled = true;
      return replayStatus;
    }
    if (seg.exec.compiledByBackend.empty()) seg.exec.compiledByBackend = backendName;
    handled = true;
    return Status::OK;
  }

  // Replay conditions not met — caller falls through to capture/direct
  DSP_DIAG(EXECUTE,
           "REPLAY_DISPATCH_PASS: seg[%d-%d] no replay path taken "
           "(hasComposite=%d hasMonolithic=%d allowReplay=%d) — falling through to capture/direct",
           seg.def.startSlot, seg.def.endSlot,
           hasCompositeHandles(seg) ? 1 : 0,
           (seg.exec.replayHandle != nullptr && seg.exec.replayHandle->isReady()) ? 1 : 0,
           allowTritonCudaGraphReplay ? 1 : 0);
  handled = false;
  return Status::OK;
}

// ═══════════════════════════════════════════════════════════════════════════
// SegCaptureCtx — bundles pre-computed state from the preamble that the
// capture dispatch method needs. Defined here (not in header) to avoid
// header bloat and rebuild cascades. The header forward-declares it.
// ═══════════════════════════════════════════════════════════════════════════
struct NativeDynamicShapePlan::SegCaptureCtx {
  // ── Segment identification ─────────────────────────────────────────────
  int segIdx = -1;

  // ── Shape / address keys ───────────────────────────────────────────────
  LongType segShapeKey = 0;
  LongType segInputAddrKey = 0;
  LongType createValueKey = 0;

  // ── Backend references ─────────────────────────────────────────────────
  const char* backendName = nullptr;
  GraphBackend* backend = nullptr;

  // ── CUDA stream ────────────────────────────────────────────────────────
  cudaStream_t cudaStr = nullptr;

  // ── Triton backend ─────────────────────────────────────────────────────
#if HAVE_TRITON
  TritonGraphBackend* tritonBackend = nullptr;
#else
  void* tritonBackend = nullptr;
#endif

  // ── Capture decision flags ─────────────────────────────────────────────
  int captureMinExec = 0;
  bool forceRecaptureEnabled = false;
  bool allowTritonCudaGraphReplay = false;
  bool requiresOrderedGapCapture = false;
  bool nativeOnlyGraphCapture = false;
  bool hasCudaStream = false;
};

// ═══════════════════════════════════════════════════════════════════════════
// buildTritonOrderedRangeExecutor — see declaration in NativeDynamicShapePlan.h
// for why this is factored into one shared function instead of being inlined
// at each Triton execute call site: segDispatchCaptureOrDirect (below) and
// executeSegmentWithSpecificBackend's ADR-0144 data-dependent-extent lane
// (NativeDynamicShapePlan_segments.cpp) both install the result of this exact
// function around their own call into TritonGraphBackend::executeSegment(),
// so admission (supportsDataDependentExtents) and build (this executor) can
// never drift apart. No Triton-specific symbol is referenced here (the
// closure only runs native gap slots via executeSegmentSlotBySlot), so this
// function itself needs no HAVE_TRITON guard — only its callers' install call
// (TritonGraphBackend::setOrderedRangeExecutor) do.
// ═══════════════════════════════════════════════════════════════════════════
GraphBackend::NativeSlotExecutor NativeDynamicShapePlan::buildTritonOrderedRangeExecutor(
    GraphSegment& seg, NDArray** externalArrays, int numExt, void* stream) {
  return [this, &seg, externalArrays, numExt, stream](int startSlot, int endSlot) -> Status {
    if (startSlot > endSlot) return Status::OK;

    GraphSegment gapSeg;
    gapSeg.def.startSlot = startSlot;
    gapSeg.def.endSlot = endSlot;
    gapSeg.exec.executionCount = seg.exec.executionCount;
    SegmentLifecycle::copyCompilationState(gapSeg.exec, seg.exec);

    // Check if the Triton stream is currently being captured (CUDA graph recording).
    // Ground-truth via the authority (DebugHelper.h), not an inline cudaStreamIsCapturing.
    bool streamIsCapturing = false;
    if (stream != nullptr) {
      cudaStream_t capQueryStream = *static_cast<cudaStream_t*>(stream);
      streamIsCapturing = DebugHelper::streamIsBeingCaptured(&capQueryStream);
    }

    cudaStream_t tritonStr = *static_cast<cudaStream_t*>(stream);
    auto* lcStream = LaunchContext::defaultContext()->getCudaStream();
    cudaStream_t gapStr = lcStream ? *lcStream : nullptr;
    bool streamsMatch = (tritonStr == gapStr);

    // One-time diagnostic: log whether streams match
    // -fno-threadsafe-statics: use std::call_once for thread-safe initialization.
    static std::once_flag streamDiagFlag;
    std::call_once(streamDiagFlag, [&]() {
      DSP_DIAG(BACKEND, "stream diag: tritonStr=%p gapStr=%p match=%d capturing=%d",
               (void*)tritonStr, (void*)gapStr, streamsMatch ? 1 : 0,
               streamIsCapturing ? 1 : 0);
    });

    if (streamIsCapturing && !tl_mergedCaptureActive) {
      // ── PER-ISLAND CAPTURE PATH: SKIP gap ops ──
      //
      // During per-island CUDA graph capture, Triton kernels are recorded
      // into the graph. Gap ops (matmul, attention, etc.) must NOT execute:
      //
      //  1. Executing on the capturing stream bakes stale addresses into the
      //     graph — on replay, gap ops read/write wrong buffers, producing
      //     garbage that accumulates across 30 transformer layers.
      //
      //  2. Executing on a separate stream also fails because native ops
      //     internally use the legacy stream (stream 0) for D2H copies,
      //     allocations, and syncs — all of which are illegal during capture
      //     (error 900/224: "operation would make the legacy stream depend
      //     on a capturing blocking stream").
      //
      // Solution: SKIP gap ops during per-island capture. Warmup already
      // executed them and populated outputSlots_ at the correct addresses.
      // On replay, the composite replay schedule executes gaps FRESH before
      // each island's graph replay.
      //
      // NOTE: This skip does NOT apply to merged capture
      // (tl_mergedCaptureActive=true). In merged capture, gap ops MUST
      // execute on the capture stream so their kernels are recorded into
      // the merged CUDA graph. Without this, gaps become non-leader units
      // in the merged group and are never re-executed during replay —
      // causing stale outputs (e.g., gather reading frozen input_ids →
      // repeating tokens).

      DSP_DIAG(EXECUTE, "GAP_SKIP_DURING_CAPTURE: gap[%d-%d] SKIPPED (warmup outputs "
               "already at stable addresses) for seg[%d-%d]",
               startSlot, endSlot, seg.def.startSlot, seg.def.endSlot);

      // gapOpsCapturedInGraph stays false — gaps are NOT in the graph
      return Status::OK;
    }

    if (streamIsCapturing && tl_mergedCaptureActive) {
      // ── MERGED CAPTURE PATH: gap ops on capture stream ──
      // Only execute gap ops that fall within the current island's merged
      // range. The Triton backend fires the orderedRangeExecutor for ALL
      // gaps in the segment (including trailing gaps beyond the island),
      // but gaps outside the island range are handled by the outer
      // composite capture loop. Executing them here would bake their
      // CUDA kernels into the island's graph with no arg-table refresh
      // mechanism — producing stale output on replay.
      if (tl_islandSlotMin <= tl_islandSlotMax &&
          (startSlot > tl_islandSlotMax || endSlot < tl_islandSlotMin)) {
        // Gap is outside the current island range — skip it.
        // The outer composite capture loop will execute it natively.
        DSP_DIAG(EXECUTE, "MERGED_CAPTURE_GAP_SKIP: gap[%d-%d] OUTSIDE island "
                 "range [%d-%d] — skipping (outer loop handles it)",
                 startSlot, endSlot, tl_islandSlotMin, tl_islandSlotMax);
        return Status::OK;
      }

      DSP_DIAG(EXECUTE, "MERGED_CAPTURE_GAP_EXEC: gap[%d-%d] executing on capture stream "
               "for seg[%d-%d]",
               startSlot, endSlot, seg.def.startSlot, seg.def.endSlot);

      NDArray** effectiveExt = tl_mergedCaptureExternals ? tl_mergedCaptureExternals : externalArrays;
      SyncOverride syncGuard(*this, "merged_capture_gap");
      auto gapStatus = executeSegmentSlotBySlot(gapSeg, effectiveExt, numExt, stream);
      return gapStatus;
    }

    // ── NON-CAPTURE PATH: normal gap execution on the Triton stream ──
    // Gap ops are routed onto tritonStr below, so same-stream ordering
    // ensures they see completed Triton outputs without blocking the host.
    // SyncOverride: TRITON and AUTO modes have forcesSyncOnFrozen=false,
    // so needsSync() returns false once executeCount>=2 + shapes frozen.
    // Without this override, gap ops skip prepareSpecialUse/registerSpecialUse,
    // causing stale device reads — the root cause of stuck output in
    // island-gap-island graphs (test47, SV12A).
    SyncOverride gapSyncGuard(*this, "triton_direct_gap");
    sd::graph::DspGraphActiveGuard graphGuard(false);
    // Use effectiveExternals_ (staging-swapped) when available so gap ops
    // read from D2D-refreshed staging buffers instead of raw Java arrays.
    // After markExternalInputVariable, effectiveExternals_ is re-created
    // zero-initialized but ensureAndSyncStagingBuffers may not have run
    // yet for this execution. Populate null entries from externalArrays
    // so gap ops don't see null inputs.
    // Only a table this exec's staging sync refreshed: otherwise its
    // passthrough entries may still be the previous call's wrappers.
    NDArray** gapExternals = externalArrays;
    if (stagingMaintainedThisExec_ &&
        effectiveExternals_ != nullptr &&
        !externalInputIsVariable_.empty() &&
        !planLifecycle_.isSlotBySlot()) {
      // Backfill null entries from externalArrays — ensureAndSyncStagingBuffers
      // does this via memcpy, but may not have run yet after markVariable.
      for (int ei = 0; ei < numExt; ei++) {
        if (effectiveExternals_[ei] == nullptr && externalArrays[ei] != nullptr) {
          effectiveExternals_[ei] = externalArrays[ei];
        }
      }
      gapExternals = effectiveExternals_;
    }
    // Route gap ops onto the Triton stream for this direct path. This removes
    // cross-stream launch ordering ambiguity between Triton sub-kernels and
    // native gap ops when capture is enabled but not yet active.
    ScopedGapStreamOverride gapStreamOverride(tritonStr);
    if (executionTimingEnabled_ && DSP_DIAG_ENABLED(TIMING) &&
        DspDiagnostics::getInstance().getLevel() >= DSP_LEVEL_FULL &&
        !streamIsCapturing && seg.exec.executionCount == 2 &&
        tritonStr != nullptr && endSlot > startSlot) {
      struct SlotGpuProfEntry {
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        std::string label;
      };
      std::vector<SlotGpuProfEntry> profEntries;
      profEntries.reserve(static_cast<size_t>(endSlot - startSlot + 1));
      auto destroyEvents = [&]() {
        for (auto& e : profEntries) {
          if (e.start) cudaEventDestroy(e.start);
          if (e.stop) cudaEventDestroy(e.stop);
        }
      };
      auto formatShape = [](NDArray* arr) -> std::string {
        if (arr == nullptr) return "?";
        std::string s = "[";
        for (int d = 0; d < arr->rankOf(); ++d) {
          if (d > 0) s += "x";
          s += std::to_string(arr->sizeAt(d));
        }
        s += "]";
        return s;
      };
      auto resolveInputArr = [&](int src) -> NDArray* {
        if (src >= 0 && src < totalOutputSlots_ && outputSlots_ != nullptr) return outputSlots_[src];
        if (src < 0 && gapExternals != nullptr) {
          const int eIdx = -(src + 1);
          if (eIdx >= 0 && eIdx < numExt) return gapExternals[eIdx];
        }
        return nullptr;
      };
      Status gapStatus = Status::OK;
      int cur = startSlot;
      while (cur <= endSlot) {
        int spanEnd = cur;
        if (cur >= 0 && cur < numSlots_ && slots_[cur].fusedChain.isFusedChainHead &&
            slots_[cur].fusedChain.fusedChainLength > 1) {
          const int lastSlot =
              slots_[cur].fusedChain.fusedChainSlots[slots_[cur].fusedChain.fusedChainLength - 1];
          if (lastSlot > spanEnd) spanEnd = std::min(endSlot, lastSlot);
        }
        SlotGpuProfEntry pe;
        if (cur >= 0 && cur < numSlots_) {
          const NativeSlot& sl = slots_[cur];
          pe.label = sl.ident.opName;
          if (sl.wiring.numInputs > 0 && sl.wiring.inputSourceIndices != nullptr) {
            NDArray* in0 = resolveInputArr(sl.wiring.inputSourceIndices[0]);
            pe.label += " " + formatShape(in0);
            if (sl.wiring.numInputs > 1) {
              NDArray* in1 = resolveInputArr(sl.wiring.inputSourceIndices[1]);
              if (in1 != nullptr && in1->rankOf() >= 2) {
                pe.label += "@" + formatShape(in1);
              } else if (sl.wiring.numInputs > 2) {
                NDArray* in2 = resolveInputArr(sl.wiring.inputSourceIndices[2]);
                if (in2 != nullptr && in2->rankOf() >= 2) {
                  pe.label += "@" + formatShape(in2);
                }
              }
            }
          }
          if (spanEnd > cur) {
            pe.label += "+chain(" + std::to_string(spanEnd - cur + 1) + ")";
          }
        } else {
          pe.label = "slot" + std::to_string(cur);
        }
        if (cudaEventCreate(&pe.start) == cudaSuccess && cudaEventCreate(&pe.stop) == cudaSuccess) {
          cudaEventRecord(pe.start, tritonStr);
        }
        GraphSegment singleSeg;
        singleSeg.def.startSlot = cur;
        singleSeg.def.endSlot = spanEnd;
        singleSeg.exec.executionCount = seg.exec.executionCount;
        SegmentLifecycle::copyCompilationState(singleSeg.exec, seg.exec);
        gapStatus = executeSegmentSlotBySlot(singleSeg, gapExternals, numExt, stream);
        if (pe.stop != nullptr) cudaEventRecord(pe.stop, tritonStr);
        profEntries.push_back(std::move(pe));
        if (gapStatus != Status::OK) break;
        cur = spanEnd + 1;
      }
      if (gapStatus == Status::OK && cudaStreamSynchronize(tritonStr) == cudaSuccess) {
        struct SlotProfAgg {
          int count = 0;
          double totalMs = 0.0;
          double maxMs = 0.0;
        };
        std::unordered_map<std::string, SlotProfAgg> byLabel;
        double sumMs = 0.0;
        for (const auto& e : profEntries) {
          if (!e.start || !e.stop) continue;
          float ms = 0.0f;
          if (cudaEventElapsedTime(&ms, e.start, e.stop) != cudaSuccess) continue;
          auto& agg = byLabel[e.label];
          agg.count++;
          agg.totalMs += static_cast<double>(ms);
          if (static_cast<double>(ms) > agg.maxMs) agg.maxMs = static_cast<double>(ms);
          sumMs += static_cast<double>(ms);
        }
        std::vector<std::pair<std::string, SlotProfAgg>> ranked(byLabel.begin(), byLabel.end());
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
          return a.second.totalMs > b.second.totalMs;
        });
        DSP_DIAG(TIMING, "CUDA_GPU_SLOT_PROFILE seg[%d-%d] range[%d-%d] exec=%d slots=%zu gpuSum=%.3fms",
                 seg.def.startSlot, seg.def.endSlot, startSlot, endSlot,
                 seg.exec.executionCount, profEntries.size(), sumMs);
        const size_t limit = std::min<size_t>(ranked.size(), 30);
        for (size_t ri = 0; ri < limit; ++ri) {
          const auto& lbl = ranked[ri].first;
          const auto& agg = ranked[ri].second;
          const double pct = sumMs > 0.0 ? (100.0 * agg.totalMs / sumMs) : 0.0;
          const double avgUs = agg.count > 0 ? (agg.totalMs * 1000.0 / agg.count) : 0.0;
          DSP_DIAG(TIMING, "CUDA_GPU_SLOT_PROFILE #%02zu: %6.3fms (%5.1f%%) count=%3d avg=%6.1fus max=%6.1fus | %s",
                   ri + 1, agg.totalMs, pct, agg.count, avgUs, agg.maxMs * 1000.0, lbl.c_str());
        }
      }
      destroyEvents();
      return gapStatus;
    }
    auto gapStatus = executeSegmentSlotBySlot(gapSeg, gapExternals, numExt, stream);
    return gapStatus;  // graphGuard + gapSyncGuard restored on any exit
  };
}

// ═══════════════════════════════════════════════════════════════════════════
// segDispatchCaptureOrDirect — CUDA graph capture + direct (non-capture)
// Triton execution. Contains TritonOrderedRangeGuard RAII, capture decision,
// composite/monolithic capture, and direct fallback.
// ═══════════════════════════════════════════════════════════════════════════
Status NativeDynamicShapePlan::segDispatchCaptureOrDirect(
    GraphSegment& seg, NDArray** externalArrays, int numExt, void* stream,
    SegCaptureCtx& ctx) {

#if HAVE_TRITON
  struct TritonOrderedRangeGuard {
   bool active = false;
   ~TritonOrderedRangeGuard() {
     if (active) TritonGraphBackend::clearOrderedRangeExecutor();
   }
 } tritonOrderedRangeGuard;

 if (ctx.tritonBackend != nullptr) {
   TritonGraphBackend::setOrderedRangeExecutor(
       buildTritonOrderedRangeExecutor(seg, externalArrays, numExt, stream));
   tritonOrderedRangeGuard.active = true;
 }
#endif  // HAVE_TRITON (ordered-range guard + callback setup)

  // ── CAPTURE + DIRECT EXECUTION ─────────────────────────────────────────────
  // This block handles CUDA graph capture and direct (non-capture) Triton
  // execution. It is ~1300 lines and deeply interleaved with preprocessor
  // conditionals, TLS state management, and a TritonOrderedRangeGuard RAII
  // object whose lifetime spans both capture and direct-exec paths.
  //
  // NOT extracted into segDispatchCapture() because:
  //   1. TritonOrderedRangeGuard RAII must span both capture and direct paths
  //   2. ~30 local variables from the preamble are referenced
  //   3. Complex #ifdef nesting makes function boundary extraction error-prone
  //   4. The guard's destructor interleaves with shared_ptr cleanup at scope exit
  //
  // The existing structure is: capture decision → capture body → direct fallback.
  // Each path has multiple early-return sites that deactivate the guard.

  Status status = Status::KERNEL_FAILURE;
  bool usedTritonGraphCapture = false;

  // Recompute shouldCaptureTritonGraph here (same logic as CAPTURE DECISION CHECK above).
  // This is the actual capture point - the diagnostic above just logs the decision.
  bool hasReplayHandleNow = (seg.exec.replayHandle != nullptr);
  bool replayHandleNullNow = (seg.exec.replayHandle == nullptr);
  bool execCountInWindowNow =
      seg.exec.captureWarmupWindowSatisfied(ctx.captureMinExec);
  bool captureWindowSatisfiedNow =
      execCountInWindowNow || ctx.requiresOrderedGapCapture;
  // compilationFailed prevents re-capture of permanently failed segments
  // (distinct from platformShouldUseGraph which gates graph USAGE).
  // Capture is legal only after the segment completed warmup and compilation.
  // Replay-invariant invalidation can reset the lifecycle to WARMUP in this same
  // invocation. Without this gate the function immediately re-captured anyway,
  // produced a ready handle, then correctly refused to seal it because the
  // lifecycle was not CAPTURING. That impossible state eventually tripped the
  // strict no-fallback phase-stall guard.
  bool shouldCaptureTritonGraphNow = ctx.allowTritonCudaGraphReplay &&
                                     seg.exec.segPhase.needsCapture() &&
                                     !hasReplayHandleNow &&
                                     replayHandleNullNow &&
                                     !seg.exec.compilationFailed &&
                                     captureWindowSatisfiedNow &&
                                     ctx.hasCudaStream;
  // OOM retry deferred check: if a previous capture attempt failed with OOM and
  // we haven't reached the retry-after execution count, skip capture for this
  // execution and keep the warmup path active.
  if (seg.exec.captureOomRetries > 0 &&
      seg.exec.executionCount < seg.exec.captureRetryAfterExec) {
    DSP_DIAG_SEG(EXECUTE, seg.def.startSlot,
                 "OOM RETRY DEFERRED: seg[%d-%d] retries=%d execCount=%d retryAfter=%d — warmup path",
                 seg.def.startSlot, seg.def.endSlot, seg.exec.captureOomRetries,
                 seg.exec.executionCount, seg.exec.captureRetryAfterExec);
    shouldCaptureTritonGraphNow = false;
  }

  // Proactive memory cleanup before capture: trim pool, evict LRU graphs if needed.
  if (shouldCaptureTritonGraphNow) {
    int captureDevice = -1;
    if (cudaGetDevice(&captureDevice) != cudaSuccess)
      THROW_EXCEPTION("capture workspace device query failed");
    auto arena = captureWorkspacesByDevice_.find(captureDevice);
    sharedCaptureWorkspace_ = arena != captureWorkspacesByDevice_.end() ? arena->second.first : nullptr;
    sharedCaptureWorkspaceBytes_ = arena != captureWorkspacesByDevice_.end() ? arena->second.second : 0;
    sharedCaptureWorkspaceDevice_ = captureDevice;
  }
  if (shouldCaptureTritonGraphNow && Environment::getInstance().dspProactiveEvictBeforeCapture()) {
    proactivePreCaptureMemoryCleanup(seg, ctx.segIdx, stream);
  }

  if (shouldCaptureTritonGraphNow) {
    DSP_DIAG_SEG(COMPILE, seg.def.startSlot,
                 "GRAPH CAPTURE BEGIN: seg[%d-%d] size=%d execCount=%d shapesFrozen=%d",
                 seg.def.startSlot, seg.def.endSlot, seg.def.endSlot - seg.def.startSlot + 1,
                 seg.exec.executionCount, planLifecycle_.isShapesFrozen() ? 1 : 0);
    // Compilation may have run on LaunchContext's default stream. The plan's
    // private execution stream is authoritative for this capture; prepare all
    // backend stream-local resources before capture TLS or CUDA capture begins.
    ctx.backend->prepareSegmentForCapture(seg, static_cast<void*>(&ctx.cudaStr));
    markGapOpsCapturedInGraph(seg, false, "graph_capture_begin");

    // Set up the stream-ordered capture workspace BEFORE beginCapture.
    // Native ordered range ops (matmul, attention, concat) need temporary buffers during execution.
    // With tl_graphExecutionActive=true, CudaMemoryPool allocates from this workspace
    // instead of adding allocation nodes during capture.
    // tritonCaptureWorkspaceSize() is now at file scope (above).

    // Create the replayHandle BEFORE capture — it must exist to store workspace, host ptrs, etc.
    {
      int deviceId = 0;
      cudaGetDevice(&deviceId);
      seg.emittedReplayArtifactOwner = nullptr;
      seg.exec.replayHandle = GraphReplayFactory::create(ReplayBackend::CUDA, deviceId);
    }

    if (seg.exec.replayHandle->getWorkspacePtr() == nullptr) {
      int deviceId = 0;
      cudaGetDevice(&deviceId);

      // One workspace is shared by this plan's sequential segments, but it
      // must remain exclusive to the plan. Merged CUDA graphs retain pointer
      // tables and temporary addresses inside this arena after capture; sharing
      // it with another live cached plan lets the second capture overwrite the
      // first graph's retained state.
      if (sharedCaptureWorkspace_ == nullptr) {
        // Trim pool to reclaim freed async memory before allocating.
        memory::CudaMemoryPool::getInstance().trimPool(deviceId);

        // Adaptive workspace sizing — scale down to fit available GPU memory.
        size_t gpuFree = 0, gpuTotal = 0;
        cudaMemGetInfo(&gpuFree, &gpuTotal);
        // Reserve both graph-metadata headroom and the cuBLAS capture
        // workspace that is allocated below. Reserving metadata alone lets the
        // later cuBLAS allocation consume the entire safety margin, making the
        // post-allocation gate fail deterministically on memory-tight plans.
        const size_t graphSafetyBytes = cudaGraphCaptureSafetyBytes();
        const size_t cublasReserveBytes = cublasWorkspaceBuffer_ == nullptr
            ? Environment::getInstance().dspCublasWorkspaceMb() * 1024ULL * 1024ULL
            : 0;
        size_t headroom = graphSafetyBytes + cublasReserveBytes;
        size_t workspaceSize = tritonCaptureWorkspaceSize();
        if (gpuFree > headroom) {
          size_t availableForWs = gpuFree - headroom;
          if (availableForWs < workspaceSize) {
            workspaceSize = availableForWs;
            DSP_DIAG_SEG(MEMORY, seg.def.startSlot,
                         "plan workspace scaled down: gpuFree=%zuMB headroom=%zuMB -> workspace=%zuMB (max=%zuMB)",
                         gpuFree / (1024*1024), headroom / (1024*1024),
                         workspaceSize / (1024*1024), tritonCaptureWorkspaceSize() / (1024*1024));
          }
        } else {
          workspaceSize = 32ULL * 1024 * 1024;
          DSP_DIAG_SEG(MEMORY, seg.def.startSlot,
                       "plan workspace minimal: gpuFree=%zuMB < headroom=%zuMB -> workspace=32MB",
                       gpuFree / (1024*1024), headroom / (1024*1024));
        }

        sharedCaptureWorkspace_ = memory::CudaMemoryPool::getInstance().allocateLocalAsync(
            workspaceSize, deviceId, ctx.cudaStr);
        cudaError_t err = sharedCaptureWorkspace_ != nullptr
            ? cudaSuccess : cudaErrorMemoryAllocation;
        if (err != cudaSuccess) {
          sharedCaptureWorkspace_ = nullptr;
        }
        if (sharedCaptureWorkspace_ != nullptr) {
          sharedCaptureWorkspaceBytes_ = workspaceSize;
          sharedCaptureWorkspaceDevice_ = deviceId;
          captureWorkspacesByDevice_[deviceId] = {sharedCaptureWorkspace_, sharedCaptureWorkspaceBytes_};
          memory::CudaMemoryPool::getInstance().registerCaptureWorkspace(
              sharedCaptureWorkspace_, sharedCaptureWorkspaceBytes_);
          DSP_DIAG_SEG(MEMORY, seg.def.startSlot,
                       "allocated PLAN-OWNED capture workspace: %zuMB on device %d (max=%zuMB)",
                       workspaceSize / (1024*1024), deviceId,
                       tritonCaptureWorkspaceSize() / (1024*1024));
        } else {
          SegmentLifecycle::invalidateForRebuild(this, seg, "oom_shared_workspace");
#if HAVE_TRITON
          tritonOrderedRangeGuard.active = false;
          TritonGraphBackend::clearOrderedRangeExecutor();
#endif
          return reportOomError(
              seg, "shared_workspace_allocation", workspaceSize, deviceId,
              estimatedOwnedBytes(), planOwnedArrays_.size(),
              sharedCaptureWorkspace_ != nullptr ? sharedCaptureWorkspaceBytes_ : 0,
              cublasWorkspaceBuffer_ != nullptr ? cublasWorkspaceSize_ : 0);
        }
      } else {
        DSP_DIAG_SEG(MEMORY, seg.def.startSlot,
                     "using shared workspace for seg[%d-%d]",
                     seg.def.startSlot, seg.def.endSlot);
      }

      // Point this segment's replay handle at the shared workspace
      seg.exec.replayHandle->useExternalWorkspace(
          sharedCaptureWorkspace_, sharedCaptureWorkspaceBytes_);
    }

    // Guard: if replay handle creation failed, crash immediately.
    // Silent fallthrough to slot-by-slot masks the real bug.
    if (seg.exec.replayHandle == nullptr) {
      int deviceId = 0;
      cudaGetDevice(&deviceId);
#if HAVE_TRITON
      tritonOrderedRangeGuard.active = false;
      TritonGraphBackend::clearOrderedRangeExecutor();
#endif
      DSP_THROW_SEG(COMPILE, seg.def.startSlot,
                    "NativeDSP: GraphReplayFactory::create returned nullptr for seg[%d-%d] on device %d. "
                    "Replay handle creation failed — fix the root cause.",
                    seg.def.startSlot, seg.def.endSlot, deviceId);
    } else {
      // Pre-allocate cuBLAS workspace to prevent internal cudaMalloc during capture.
      // cuBLAS internally allocates workspace on stream 0 for GEMM operations. During
      // graph capture on a named stream, this cross-stream allocation breaks capture,
      // producing invalid graph nodes that SIGSEGV on cudaGraphLaunch. Allocated before
      // any capture state is set up, so a device that cannot hold it fails like the
      // shared workspace above. This is a plain pool allocation/free with no stream
      // ordering (see ensureCublasWorkspace), so it is safe to run ahead of the
      // rebound-writeback publish below — matching the monolithic capture path, which
      // also allocates the cuBLAS workspace well before its own pre-capture publish.
      try {
        ensureCublasWorkspace(Environment::getInstance().dspCublasWorkspaceMb() * 1024ULL * 1024ULL);
      } catch (...) {
        SegmentLifecycle::invalidateForRebuild(this, seg, "oom_cublas_workspace");
#if HAVE_TRITON
        tritonOrderedRangeGuard.active = false;
        TritonGraphBackend::clearOrderedRangeExecutor();
#endif
        throw;
      }

      // Every capture this branch begins (merged island, monolithic Triton,
      // native-only re-capture) bakes live addresses. A drifted in-place
      // external's replayed writes still held only by an older captured copy
      // are published first, before any capture TLS is installed (the copy
      // and its write event must execute, not be recorded).
      {
        const std::string prePublishError =
            publishDirtyReboundWritebacksBeforeCapture(ctx.cudaStr, "composite capture");
        if (!prePublishError.empty()) {
#if HAVE_TRITON
          tritonOrderedRangeGuard.active = false;
          TritonGraphBackend::clearOrderedRangeExecutor();
#endif
          setGpuBackendFailureDetail(seg, prePublishError);
          DSP_THROW_SEG(COMPILE, seg.def.startSlot, "NativeDSP: capture of seg[%d-%d] blocked: %s",
                        seg.def.startSlot, seg.def.endSlot, prePublishError.c_str());
        }
      }
      // ── ONE capture-teardown scope for everything this capture entry takes ─────
      // Constructed before the FIRST acquisition below (the capture-workspace TLS bind) and
      // armed incrementally as each further resource is taken: the capture-workspace TLS
      // and pinned host workspace (tl_capture*), the graph-capture stream TLS (the previous
      // value is snapshotted here), the primary-context push (armPrimaryCtx), the demoted
      // slot phases (savedSlotPhases) and the composite-region stream marker
      // (armCompositeStream). It holds abortCapture's arguments as they become known.
      // The scope spans BOTH capture regions (composite and monolithic): every exit of
      // either one calls exactly one of commit() / abort(), or is left to the unwind path
      // (CaptureTeardownForwarder under the capture lock, otherwise this destructor).
      // abortCapture is the single teardown authority: abort() (explicit failure) and
      // abortNoThrow() (exception unwind) call it at most once, done_ set before the call;
      // commit() is the one non-abort teardown. A local class because abortCapture and
      // restoreCublasWorkspaceAfterCapture are private members (a local class has the
      // access of its enclosing member function).
      class CaptureTeardownScope {
       public:
        // Owned here so savedSlotPhasesTriton (declared later) can alias it: a plain local
        // declared after this scope would be destroyed before it.
        std::vector<SlotPhase> savedSlotPhases;

        CaptureTeardownScope(NativeDynamicShapePlan* plan, GraphSegment& seg, void* stream)
            : plan_(plan), seg_(seg), stream_(stream),
              prevCaptureStream_(reinterpret_cast<cudaStream_t>(tl_graphCaptureStream)) {}
        CaptureTeardownScope(const CaptureTeardownScope&) = delete;
        CaptureTeardownScope& operator=(const CaptureTeardownScope&) = delete;
        ~CaptureTeardownScope() { abortNoThrow("scope_destructor"); }

        cudaStream_t prevCaptureStream() const { return prevCaptureStream_; }

        // True until commit() / abort() / abortNoThrow() ran: what this entry acquired has
        // not been torn down yet.
        bool armed() const { return !done_; }

        // Primary-context push: released by abortCapture / commit via popPrimaryCtxIfPushed.
        void armPrimaryCtx(bool didPush, int device) {
          didPushCtx_ = didPush;
          captureDevice_ = device;
        }

        // Composite-region stream marker: cleared by cleanupCaptureTlsState (commit and
        // abortCapture) and, if teardown itself throws, by abortNoThrow.
        void armCompositeStream(cudaStream_t ctxStream) {
          cudaStream_t resolved = ctxStream;
          if (resolved == nullptr) {
            auto* defaultStreamPtr = LaunchContext::defaultContext()->getCudaStream();
            if (defaultStreamPtr != nullptr) resolved = *defaultStreamPtr;
          }
          tl_compositeCaptureStream = static_cast<void*>(resolved);
          DSP_DIAG(EXECUTE, "COMPOSITE_CAPTURE: set tl_compositeCaptureStream=%p "
                   "(ctx.cudaStr=%p resolved=%p)",
                   (void*)resolved, (void*)ctxStream, (void*)resolved);
        }

        // Success path: the TLS cleanup, context pop and cuBLAS restore every capture exit
        // ran as a hand-written triple. freeHostPtrs=false when ownership moved to a handle.
        void commit(bool freeHostPtrs) {
          if (done_) {
            DSP_DIAG(EXECUTE, "CaptureTeardownScope::commit ignored: teardown already done");
            return;
          }
          done_ = true;
          cleanupCaptureTlsState(freeHostPtrs, static_cast<void*>(prevCaptureStream_));
          popPrimaryCtxIfPushed(didPushCtx_, captureDevice_);
          plan_->restoreCublasWorkspaceAfterCapture(stream_);
        }

        // Explicit failure teardown: the one abortCapture call for this scope. abortCapture
        // runs every step and rethrows the FIRST failure after the last one.
        void abort(bool preserveCompiledBackend = false) {
          if (done_) return;
          done_ = true;
          plan_->abortCapture(seg_, true, didPushCtx_, captureDevice_, prevCaptureStream_,
                              savedSlotPhases, stream_, preserveCompiledBackend);
        }

        // Unwind teardown (forwarder, destructor, UntransferredCaptureModules): never throws.
        // abortCapture ran every step; its first failure is reported through DSP_DIAG because
        // an unwind cannot carry a second exception.
        void abortNoThrow(const char* site) {
          if (done_) return;
          done_ = true;
          DSP_DIAG(EXECUTE, "CaptureTeardownScope: %s - capture entry left without commit, "
                   "running abortCapture seg[%d-%d]", site,
                   seg_.def.startSlot, seg_.def.endSlot);
          // An exception unwind leaves the merged-capture TLS cluster (tl_mergedCaptureActive,
          // tl_mergedCaptureExternals, island filter) set; every explicit failure path already
          // calls exitMergedCaptureTls itself. Clear it with the rest of the capture state.
          exitMergedCaptureTls("scope_unwind");
          try {
            plan_->abortCapture(seg_, true, didPushCtx_, captureDevice_, prevCaptureStream_,
                                savedSlotPhases, stream_, false);
          } catch (...) {
            DSP_DIAG(EXECUTE, "CaptureTeardownScope: abortCapture seg[%d-%d] threw during %s "
                     "(every step still ran; first failure swallowed to keep the unwind alive): %s",
                     seg_.def.startSlot, seg_.def.endSlot, site,
                     captureTeardownErrorMessage(std::current_exception()).c_str());
            tl_compositeCaptureStream = nullptr;
          }
        }

       private:
        NativeDynamicShapePlan* plan_;
        GraphSegment& seg_;
        void* stream_;
        cudaStream_t prevCaptureStream_;
        bool didPushCtx_ = false;
        int captureDevice_ = 0;
        bool done_ = false;
      };
      CaptureTeardownScope captureScope(this, seg, stream);
      // D4: watches the to-be-pinned addresses from each successful endCapture to the seal. RAII (pool
      // registration is dropped on any exit), declared after captureScope so it is released first.
      memory::CaptureFreeWindow sealWindow;
      std::string sealDetail;
      // This plan owns the live capture scope on this thread until the scope below exits. The plan-teardown check reads it
      // (CaptureStateGuard::liveOwner) to fault a DIFFERENT plan destroyed under this capture.
      CaptureStateGuard::OwnerScope captureOwnerScope(this);
      // Order, not teardown: on an exception unwind this forwards to captureScope WHILE the
      // per-GPU capture lock (DeviceCaptureGuard) is still held. A local declared after the lock
      // is destroyed before it; the scope's own destructor would run after the lock was
      // released. It owns nothing, tears nothing down itself (abortCapture stays the single
      // teardown authority) and does nothing once the scope committed or aborted.
      class CaptureTeardownForwarder {
       public:
        explicit CaptureTeardownForwarder(CaptureTeardownScope& scope) : scope_(scope) {}
        CaptureTeardownForwarder(const CaptureTeardownForwarder&) = delete;
        CaptureTeardownForwarder& operator=(const CaptureTeardownForwarder&) = delete;
        ~CaptureTeardownForwarder() {
          if (scope_.armed()) scope_.abortNoThrow("capture_lock_unwind");
        }

       private:
        CaptureTeardownScope& scope_;
      };
      bindCaptureWorkspaceTls(seg.exec.replayHandle.get(), "composite_capture");
      clearCaptureScopedCachesTls("composite_capture");

      // Allocate pinned host workspace for H2D source copies during capture.
      // During capture, DataBuffer::syncToSpecial and PointersManager need a persistent
      // pinned buffer as H2D memcpy source. Without this, they use _primaryBuffer directly.
      // Temporary arrays (axis/dimension params for gap ops) get freed after the op completes,
      // but the graph's H2D memcpy node bakes the source address — reading freed memory on
      // launch causes SIGSEGV. The pinned workspace persists for the graph's lifetime.
      void* captureHostWs = nullptr;
      size_t captureHostWsSize = 0;
      {
        auto hostWsErr = dsp_host_arena::acquirePlanCaptureHostSlice(
            this, TRITON_CAPTURE_HOST_WORKSPACE_SIZE, captureHostWs, captureHostWsSize);
        if (hostWsErr != cudaSuccess) {
          DebugHelper::clearExpectedCudaError(hostWsErr, "composite_capture: cudaMallocHost failed");
          captureHostWs = nullptr;
          captureHostWsSize = 0;
          // Host workspace allocation failed — H2D copies during capture will use
          // non-pinned _primaryBuffer directly. When temporary arrays (axis/dimension
          // params for gap ops) are freed after the op completes, the graph's H2D
          // memcpy node still references the freed source address, causing SIGSEGV on
          // replay. This is a fatal error, not a degraded-but-correct path.
          int deviceId = 0;
          cudaGetDevice(&deviceId);
          // No TLS or context cleanup needed — capture hasn't started yet
          restoreCublasWorkspaceAfterCapture(stream);
          SegmentLifecycle::invalidateForRebuild(this, seg, "oom_host_workspace");
#if HAVE_TRITON
          tritonOrderedRangeGuard.active = false;
          TritonGraphBackend::clearOrderedRangeExecutor();
#endif
          DSP_THROW_SEG(COMPILE, seg.def.startSlot,
                        "NativeDSP: cudaMallocHost failed for capture host workspace (%zuMB) "
                        "seg[%d-%d] device %d cudaError=%d (%s). "
                        "Without pinned host workspace, graph replay will SIGSEGV on freed source addresses.",
                        TRITON_CAPTURE_HOST_WORKSPACE_SIZE / (1024*1024),
                        seg.def.startSlot, seg.def.endSlot, deviceId,
                        static_cast<int>(hostWsErr), cudaGetErrorString(hostWsErr));
        } else {
          DSP_DIAG(MEMORY, "acquired %zuKB pinned host workspace slice for Triton capture seg[%d-%d]",
                   captureHostWsSize / 1024, seg.def.startSlot, seg.def.endSlot);
        }
      }
      tl_captureHostWorkspace = captureHostWs;
      tl_captureHostWorkspaceSize = (captureHostWs != nullptr) ? captureHostWsSize : 0;
      tl_captureHostWorkspaceOffset = 0;
      // Plan-owned arena owns the backing slab (freed in platformFreeCaptureWorkspace()
      // after all replay handles are retired). Do NOT push onto tl_capturedHostPtrs;
      // only commit the bump offset on successful capture.

      // Set capture stream so captureSafeStreamOrDefault() routes ops to the correct stream.
      // Resolve null ctx.cudaStr to LaunchContext default to match the actual capture stream
      // (beginCapture passes ctx.cudaStr to cudaStreamBeginCapture; if null, CUDA uses the
      // default stream which is what LaunchContext::defaultContext()->getCudaStream() returns).
      // Snapshot taken when the capture scope was constructed: nothing between that
      // point and the assignment below writes tl_graphCaptureStream.
      const cudaStream_t prevCaptureStream = captureScope.prevCaptureStream();
      {
        cudaStream_t resolvedCaptureStream = ctx.cudaStr;
        if (resolvedCaptureStream == nullptr) {
          auto* defaultStreamPtr = LaunchContext::defaultContext()->getCudaStream();
          if (defaultStreamPtr != nullptr) resolvedCaptureStream = *defaultStreamPtr;
        }
        tl_graphCaptureStream = static_cast<void*>(resolvedCaptureStream);
      }
      // NOTE: setCublasWorkspaceForCapture is deferred to AFTER warmup (see below).
      // Calling it here sets cublasSetStream_v2 to the capture stream, which causes
      // cuBLAS matmuls in gap ops during warmup to run on tritonStr instead of gapStr.
      // This stream mismatch creates data races: cast ops on gapStr write matmul
      // inputs, but cuBLAS on tritonStr starts before gapStr completes.

      // Reset cast cache indices (NOT full clear) before warmup.
      // Previous segments' warmup entries may still be referenced by their captured
      // graphs — clearCastCache() would delete the NDArrays, causing cudaFreeAsync
      // on the GPU buffers. Those addresses are baked into the captured graph nodes
      // (assign + cuBLAS GEMM), so freeing them causes "illegal memory access" (700)
      // on replay. resetCastCacheIndices() preserves the buffers while letting this
      // segment's warmup reuse or append entries as needed.
      //
      // Note: Shape mismatches from speculative decode (draft vs target model) are
      // handled by the mid-execution clearCastCache() call inside MmulHelper::mmul
      // (lines ~761, 1058), which safely skips frees during capture.
      MmulHelper::resetCastCacheIndices();

      // ── Batch-zero preparation (OUTSIDE capture) ─────────────────────────
      // Collects the set of output buffers that need zeroing before each replay.
      // The pre-capture loop below consumes batchZeroEntries_ via cudaMemsetAsync.
      if (Environment::getInstance().dspBatchZero()) {
        std::unordered_set<int> gapSlots;
        if (Environment::getInstance().dspBatchZeroGapOnly()) {
#if HAVE_TRITON
          auto* tritonBE = dynamic_cast<TritonGraphBackend*>(ctx.backend);
         if (tritonBE != nullptr) {
           gapSlots = tritonBE->getGapSlots(seg, slots_, outputSlots_, totalOutputSlots_);
         } else
#endif
          {
            for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) gapSlots.insert(s);
          }
        } else {
          for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) gapSlots.insert(s);
        }
        collectBatchZeroTargets(gapSlots);
      }

      // Cross-stream + H2D + staging sync: already done by performPreReplaySync
      // in dispatchSegment (tracked via PreReplaySyncPhase). No redundant sync here.
      // No single expected code (the named cause - cudaFuncGetName on
      // driver-API functions - is a prior, unrelated operation, not one
      // this function just checked); stale errors from it would otherwise
      // contaminate capture and launch. Report, then clear.
      DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
          "capture entry: pending CUDA error from a prior operation");

      // Fingerprint variable inputs after sync (pre-capture).
      fingerprintVariableInputs(externalArrays, numExt, externalInputIsVariable_,
                                externalInputNames_, "capture-ext-sync",
                                seg.exec.executionCount);

      // Configurable: push primary CUDA context during capture.
      // Default OFF — the non-Triton path works without it. Pushing and then popping
      // after capture may cause SIGSEGV on replay (null pointer inside libcuda.so).
      // Enable via ND4J_TRITON_GRAPH_CTX_PUSH=1 for debugging.
      int tritonCaptureDevice = 0;
      cudaGetDevice(&tritonCaptureDevice);
      // Segment reservation may choose a device different from the bind-time slot
      // target. Preallocate its RNG copy before any island begins capture.
      if (hasStatefulSlots_)
        randomStatePrepareOnDevice(&planRandomState_, tritonCaptureDevice);
      CUcontext primaryCtx = nullptr;
      CUcontext prevCtx = nullptr;
      bool didPushCtx = pushPrimaryCtxIfConfigured(tritonCaptureDevice, &primaryCtx, &prevCtx);
      captureScope.armPrimaryCtx(didPushCtx, tritonCaptureDevice);

      // A segment's warmup may reuse a buffer that held an input produced by
      // an earlier segment. Capture records addresses only; the pass that
      // delivers this invocation must see the original live-in VALUES, not the
      // warmup's later writes to those addresses. That holds for native-only
      // capture too: its validation launch reads live-ins by address. Keep
      // invocation-local copies without changing any plan buffer assignment or
      // captured pointer.
      struct CaptureLiveInputs {
        std::vector<std::pair<int, NDArray*>> values;
        ~CaptureLiveInputs() {
          for (auto& value : values) delete value.second;
        }
      } captureLiveInputs;
      // An external the segment writes in place (externalInputWrittenInPlace_: a caller-owned
      // state such as gated_delta_rule's committed recurrent state) is a live-in the warmup
      // overwrites as well. The pass that delivers the invocation must start from the value the
      // warmup started from, or the invocation commits its state twice.
      struct CaptureLiveExternals {
        std::vector<std::pair<NDArray*, NDArray*>> values;  // (external, saved value)
        ~CaptureLiveExternals() {
          for (auto& value : values) delete value.second;
        }
      } captureLiveExternals;
      {
        std::unordered_set<int> producedOutputs;
        std::unordered_set<int> savedInputs;
        for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
          for (int o = 0; o < slots_[s].wiring.numOutputs; ++o) {
            producedOutputs.insert(slots_[s].wiring.outputSlotIndices[o]);
          }
        }
        // Snapshot only storage that segment execution can overwrite. Copying
        // every live-in duplicates immutable cross-segment weights (the LLM
        // projection alone is ~2 GiB). Compare whole backing allocations, not
        // logical lengths: strided/offset views may touch a wider byte range.
        auto mayOverwrite = [&](NDArray* input) {
          auto* inputBuffer = input->dataBuffer();
          if (inputBuffer == nullptr || inputBuffer->special() == nullptr) return true;
          const uintptr_t inputBase = reinterpret_cast<uintptr_t>(inputBuffer->special());
          const size_t inputBytes = inputBuffer->getLenInBytes();
          for (int output : producedOutputs) {
            if (output < 0 || output >= totalOutputSlots_) return true;
            NDArray* array = outputSlots_[output];
            if (array == nullptr) return true;  // no warmed storage proof yet
            if (array->isEmpty()) continue;
            auto* buffer = array->dataBuffer();
            if (buffer == nullptr || buffer->special() == nullptr) return true;
            if (buffer == inputBuffer) return true;
            const uintptr_t base = reinterpret_cast<uintptr_t>(buffer->special());
            const size_t bytes = buffer->getLenInBytes();
            // Difference comparison avoids overflowing an end address.
            if (base >= inputBase ? base - inputBase < inputBytes
                                  : inputBase - base < bytes) return true;
          }
          return false;
        };
        ScopedGapStreamOverride liveInputStream(ctx.cudaStr);
        for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
          for (int i = 0; i < slots_[s].wiring.numInputs; ++i) {
            int source = slots_[s].wiring.inputSourceIndices[i];
            if (source >= 0 && source < totalOutputSlots_ &&
                producedOutputs.count(source) == 0 && savedInputs.insert(source).second &&
                outputSlots_[source] != nullptr && !outputSlots_[source]->isEmpty()) {
              const bool snapshot = mayOverwrite(outputSlots_[source]);
              DSP_DIAG(MEMORY, "CAPTURE_LIVE_INPUT: seg[%d-%d] source=%d bytes=%lld snapshot=%d",
                       seg.def.startSlot, seg.def.endSlot, source,
                       (long long)(outputSlots_[source]->lengthOf() * outputSlots_[source]->sizeOfT()),
                       (int)snapshot);
              if (snapshot)
                captureLiveInputs.values.emplace_back(source, outputSlots_[source]->dup());
            }
          }
        }
        const int writtenExternals =
            std::min(numExt, static_cast<int>(externalInputWrittenInPlace_.size()));
        for (int extIdx = 0; externalArrays != nullptr && extIdx < writtenExternals; ++extIdx) {
          NDArray* external = externalArrays[extIdx];
          if (!externalInputWrittenInPlace_[extIdx] || external == nullptr || external->isEmpty()) continue;
          bool writtenBySegment = false;
          bool allWritersIdempotent = true;
          int firstWriterInSegment = seg.def.endSlot + 1;
          if (extIdx < static_cast<int>(externalInPlaceWriterSlots_.size())) {
            for (const int writer : externalInPlaceWriterSlots_[extIdx]) {
              if (writer >= seg.def.startSlot && writer <= seg.def.endSlot) {
                writtenBySegment = true;
                if (writer < firstWriterInSegment) firstWriterInSegment = writer;
                const auto& wSlot = slots_[writer];
                auto* desc = wSlot.ident.op != nullptr ? wSlot.ident.op->getOpDescriptor() : nullptr;
                if (desc == nullptr || wSlot.wiring.inputSourceIndices == nullptr) {
                  allWritersIdempotent = false;
                } else {
                  const int targetSource = -(extIdx + 1);
                  bool matchedDirect = false;
                  bool writerOk = true;
                  for (int j = 0; j < wSlot.wiring.numInputs; ++j) {
                    if (!desc->mayWriteInput(j, wSlot.wiring.numInputs, wSlot.args.iArgs, wSlot.args.numIArgs)) continue;
                    if (wSlot.wiring.inputSourceIndices[j] == targetSource) {
                      matchedDirect = true;
                      if (!desc->writesInputIdempotently(j, wSlot.wiring.numInputs)) {
                        writerOk = false;
                        break;
                      }
                    }
                  }
                  if (!matchedDirect) {
                    for (int j = 0; j < wSlot.wiring.numInputs; ++j) {
                      if (desc->mayWriteInput(j, wSlot.wiring.numInputs, wSlot.args.iArgs, wSlot.args.numIArgs) &&
                          !desc->writesInputIdempotently(j, wSlot.wiring.numInputs)) {
                        writerOk = false;
                        break;
                      }
                    }
                  }
                  if (!writerOk) allWritersIdempotent = false;
                }
              }
            }
          }
          if (!writtenBySegment) continue;
          if (allWritersIdempotent && extIdx < static_cast<int>(externalStorageAccessorSlots_.size())) {
            for (const int accessor : externalStorageAccessorSlots_[extIdx]) {
              if (accessor >= seg.def.startSlot && accessor < firstWriterInSegment) {
                allWritersIdempotent = false;
                break;
              }
            }
          }
          if (allWritersIdempotent) {
            DSP_DIAG(MEMORY, "CAPTURE_LIVE_EXTERNAL: seg[%d-%d] ext=%d bytes=%lld snapshot=0 (idempotent_overwrite)",
                     seg.def.startSlot, seg.def.endSlot, extIdx,
                     (long long)(external->lengthOf() * external->sizeOfT()));
            continue;
          }
          DSP_DIAG(MEMORY, "CAPTURE_LIVE_EXTERNAL: seg[%d-%d] ext=%d bytes=%lld snapshot=1",
                   seg.def.startSlot, seg.def.endSlot, extIdx,
                   (long long)(external->lengthOf() * external->sizeOfT()));
          captureLiveExternals.values.emplace_back(external, external->dup());
        }
      }

      // The plan generator is a live-in too. The warmup below draws this
      // invocation's random numbers eagerly; the pass that delivers the
      // invocation (validation launch, deferred native re-execution, live gap
      // schedule or composite replay) must draw the same numbers, so the
      // invocation advances the generator once. Saved without a host wait: a
      // device-to-device copy when a device copy holds the newest value.
      struct CaptureLiveRandomState {
        RandomGenerator* plan = nullptr;
        RandomGenerator saved;
        void restore() {
          if (plan == nullptr) return;
          randomStateAssign(plan, &saved);
          randomStateRelease(&saved);
          plan = nullptr;
        }
        ~CaptureLiveRandomState() {
          if (plan != nullptr) randomStateRelease(&saved);
        }
      } captureLiveRandomState;
      if (hasStatefulSlots_) {
        randomStateAssign(&captureLiveRandomState.saved, &planRandomState_);
        captureLiveRandomState.plan = &planRandomState_;
      }

      // Puts back the live-in values the warmup started from.
      const auto restoreLiveInputValues = [&]() {
        ScopedGapStreamOverride liveInputStream(ctx.cudaStr);
        for (auto& value : captureLiveInputs.values) {
          outputSlots_[value.first]->assign(value.second);
        }
        for (auto& value : captureLiveExternals.values) {
          value.first->assign(value.second);
        }
      };

      // Every pass that delivers this invocation after the warmup ran it starts
      // from the live-in values and generator state the warmup started from.
      const auto restoreLiveInsForDelivery = [&](const char* site) {
        DSP_DIAG(EXECUTE, "CAPTURE_LIVE_RESTORE: seg[%d-%d] site=%s liveInputs=%d liveExternals=%d randomState=%d",
                 seg.def.startSlot, seg.def.endSlot, site,
                 (int)captureLiveInputs.values.size(),
                 (int)captureLiveExternals.values.size(),
                 captureLiveRandomState.plan != nullptr ? 1 : 0);
        restoreLiveInputValues();
        captureLiveRandomState.restore();
      };

      // ── PRE-CAPTURE WARMUP EXECUTION ────────────────────────────────────────
      // During CUDA graph capture, GPU operations are NOT executed — they are only
      // recorded into the graph.  The capture step's output buffers retain whatever
      // values they had BEFORE capture started.  Without a warmup, those values are
      // from the PREVIOUS step's execution, producing a stale/wrong token that
      // corrupts the entire decode sequence.
      //
      // Fix: run a non-capture execution BEFORE capture to produce correct output
      // for this step.  The capture then records the same operations (for replay),
      // but the output buffers already have the correct values from the warmup.
      // This matches the non-Triton CUDA graph path (NativeDynamicShapePlan_cudagraph.cu
      // line 488-490) which runs executeSegmentSlotBySlot() before capture.
      {
        DSP_DIAG_SEG(EXECUTE, seg.def.startSlot, "Triton pre-capture warmup for seg[%d-%d] execCount=%d",
                     seg.def.startSlot, seg.def.endSlot, seg.exec.executionCount);

        // Prior work is ordered onto ctx.cudaStr by the execution context and
        // composite replay code. Run warmup on the same stream so it observes
        // preceding segment outputs without blocking the host.

        // Set cuBLAS workspace during warmup too, so cuBLAS selects the same GEMM
        // algorithms as during capture. Without this, warmup may use different
        // algorithms than capture, causing shape/result divergence.
        setCublasWorkspaceForWarmup();

        // Disable frozen fast path for warmup — same rationale as capture below.
        std::vector<SlotPhase> savedSlotPhasesWarmup;
        demoteFrozenSlotStates(slots_, seg.def.startSlot, seg.def.endSlot, savedSlotPhasesWarmup);

        // Use slot-by-slot for warmup — matches the REF path exactly.
        //
        // CRITICAL: Force host↔device sync during warmup.
        // executeSlot gates prepareSpecialUse/registerSpecialUse on:
        //   needsSync = !planLifecycle_.isShapesFrozen() || executeCount_ < 2
        // At exec=2, executeCount_=2 → needsSync=false → device coherency
        // calls are skipped entirely. The warmup NEEDS these calls because
        // prior segments' composite captures may have changed actuality flags
        // (composite replay writes device, ticks special-actual but not
        // primary-actual). Without prepareSpecialUse, ops read stale device
        // memory → zero outputs from seg[400+] onwards.
        // SyncOverride forces sync during pre-capture warmup.
        Status warmupStatus;
        {
          SyncOverride syncGuard(*this, "pre_capture_warmup");
          ScopedGapStreamOverride warmupStreamGuard(ctx.cudaStr);

          // Triton composite/merged capture executes every capture-safe gap matmul
          // individually through executeSlot() -> MmulHelper::castWithPersistentCache(),
          // never via batchedGemmGroups_. If pre-capture warmup dispatches batched GEMMs
          // for paired projections (e.g. k/v, gate/up), castSideB() is populated only for
          // unbatched matmuls; merged capture then shifts castSideB().index out of phase
          // at the very first paired projection, missing every subsequent HALF weight and
          // exhausting tl_captureWorkspace (512MB). Suppress batched GEMM during Triton
          // pre-capture warmup so warmup and merged capture execute the exact same matmul
          // sequence and share 100% of castWithPersistentCache entries.
          struct ScopedSuppressBatchedGemmForTritonWarmup {
            std::vector<int>& slotMap;
            std::vector<int> saved;
            bool active = false;
            ScopedSuppressBatchedGemmForTritonWarmup(std::vector<int>& m, bool suppress)
                : slotMap(m), active(suppress && !m.empty()) {
              if (active) {
                saved = std::move(slotMap);
                slotMap.clear();
              }
            }
            ~ScopedSuppressBatchedGemmForTritonWarmup() {
              if (active) {
                slotMap = std::move(saved);
              }
            }
          } suppressBatchedGemmGuard(slotToBatchedGemmGroup_,
                                     ctx.tritonBackend != nullptr && !ctx.nativeOnlyGraphCapture);

          // Merged capture disables OUTPUT_AXIS1_SLICE_MATMUL (dynamic row index), so
          // a terminal matmul like lm_head runs full M > 1 via castWithPersistentCache(castSideB()).
          // If pre-capture warmup slices it to M = 1, mmulMxM routes to mixedGemv and skips
          // castSideB(), leaving the 113MB FP32 weight cast unpopulated until capture where it
          // must allocate inside tl_captureWorkspace. Push an empty slice frame during warmup
          // so warmup and merged capture execute identical unsliced matmuls and share castSideB().
          struct ScopedSuppressOutputAxis1SliceForWarmup {
            bool active = false;
            explicit ScopedSuppressOutputAxis1SliceForWarmup(bool suppress) : active(suppress) {
              if (active) {
                pushOutputAxis1Slices(nullptr, 0);
              }
            }
            ~ScopedSuppressOutputAxis1SliceForWarmup() {
              if (active) {
                popOutputAxis1Slices();
              }
            }
          } suppressOutputAxis1SliceGuard(ctx.tritonBackend != nullptr && !ctx.nativeOnlyGraphCapture);

          GraphSegment warmupSeg;
          warmupSeg.def.startSlot = seg.def.startSlot;
          warmupSeg.def.endSlot = seg.def.endSlot;
          warmupSeg.exec.executionCount = seg.exec.executionCount;
          SegmentLifecycle::copyCompilationState(warmupSeg.exec, seg.exec);
          ScopedCudaAllocationRequestTracking allocationTracker;
          warmupStatus = executeSegmentSlotBySlot(warmupSeg, externalArrays, numExt, stream);
          const size_t warmupPeakBytes = allocationTracker.finish();
          if (warmupPeakBytes > seg.exec.peakWarmupAllocationBytes) {
            seg.exec.peakWarmupAllocationBytes = warmupPeakBytes;
          }
          DSP_DIAG(MEMORY,
                   "PRE-CAPTURE WARMUP ALLOCATION PEAK: seg[%d-%d] current=%zuMB retained=%zuMB",
                   seg.def.startSlot, seg.def.endSlot, warmupPeakBytes / (1024*1024),
                   seg.exec.peakWarmupAllocationBytes / (1024*1024));
        }
        restoreSlotStates(slots_, seg.def.startSlot, seg.def.endSlot, savedSlotPhasesWarmup);

        if (warmupStatus != Status::OK) {
          DSP_DIAG(EXECUTE, "FATAL: Triton pre-capture warmup FAILED for seg[%d-%d] status=%s (%d). "
                            "BLOCKING EXECUTION.",
                   seg.def.startSlot, seg.def.endSlot,
                   statusName_gpu(warmupStatus), static_cast<int>(warmupStatus));
          SegmentLifecycle::markFailed(seg.exec, "pre_capture_warmup_failed", seg.def.startSlot, seg.def.endSlot);
          // savedSlotPhasesTriton has not been populated yet (demote happens after warmup).
          // The scope's slot-phase list is still empty - no capture-phase slot demotion to undo here.
          captureScope.abort();
#if HAVE_TRITON
          // Deactivate guard: abortCapture cleaned up; destructor must not double-clear.
          tritonOrderedRangeGuard.active = false;
          TritonGraphBackend::clearOrderedRangeExecutor();
#endif
          return warmupStatus;
        }
        // warmupSeg is an ephemeral copy with its own execution counter. The
        // parent segment's counter tracks logical invocations and must not be
        // decremented here; doing so made capture attempts move the lifecycle
        // backwards and prevented bounded OOM retries from making progress.

        DSP_DIAG(EXECUTE, "Triton pre-capture warmup for seg[%d-%d] queued on capture stream=%p "
                          "(no blocking stream sync)",
                 seg.def.startSlot, seg.def.endSlot, (void*)ctx.cudaStr);
        // No single expected code here; report whatever is pending from the
        // warmup queue before capture starts, then clear.
        DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "Triton pre-capture warmup: pending CUDA error");

        // Reset cast cache indices after warmup so capture starts from index 0.
        // We intentionally preserve the warmup's cast cache entries (NOT full clear).
        // Capture reuses them via assign() — the graph records a cast kernel from the
        // real input to the cached buffer, then cuBLAS reads the cached buffer.
        // clearCastCache() would delete these entries, forcing capture to allocate
        // new ones from the capture workspace. Those workspace sub-allocations
        // cannot be individually freed by cudaFreeAsync (they're interior pointers
        // of the 32MB workspace block), so subsequent clearCastCache() calls
        // corrupt the CUDA memory pool → "illegal memory access" on replay.
        MmulHelper::resetCastCacheIndices();

        DSP_DIAG_SEG(EXECUTE, seg.def.startSlot, "Triton pre-capture warmup DONE for seg[%d-%d]",
                     seg.def.startSlot, seg.def.endSlot);

        // Diagnostic: dump warmup's final output argmax for comparison with replay
        dumpSegFinalArgmax(seg, outputSlots_, totalOutputSlots_, numSlots_, slots_,
                           ctx.cudaStr, "WARMUP_ARGMAX", seg.exec.executionCount);

        // ── RESTORE NULL OUTPUT SLOTS FROM CACHE ─────────────────────────────
        // The warmup execution may clear some outputSlots_ entries (e.g. control
        // flow CF_SWITCH dead outputs, or segment cleanup paths).  The values
        // were captured into outputSlots_ during execution, so restore any
      }

      // DIAGNOSTIC: warmup-only mode — skip capture, use warmup result directly.
      // Enables bisection: if warmup-only produces correct output but capture+replay
      // does not, the bug is in capture/replay.
      {
        // Read once per process — std::call_once protects against -fno-threadsafe-statics race
        static std::once_flag warmupOnceFlag;
        static bool warmupOnly = false;
        std::call_once(warmupOnceFlag, []() { warmupOnly = Environment::getInstance().triton().warmupOnly(); });
        if (warmupOnly) {
          DSP_DIAG(EXECUTE, "WARMUP_ONLY: skipping capture for seg[%d-%d], using warmup result",
                   seg.def.startSlot, seg.def.endSlot);
          SegmentLifecycle::markFailed(seg.exec, "warmup_only_mode", seg.def.startSlot, seg.def.endSlot);
          // savedSlotPhasesTriton has not been populated yet (demote happens after warmup).
          // The scope's slot-phase list is still empty - no capture-phase slot demotion to undo here.
          captureScope.abort();
#if HAVE_TRITON
          // Deactivate guard: abortCapture cleaned up; destructor must not double-clear.
          tritonOrderedRangeGuard.active = false;
          TritonGraphBackend::clearOrderedRangeExecutor();
#endif
          return Status::OK;
        }
      }

#if HAVE_TRITON
      // Reserve every module of this exact compiled segment before ANY capture
      // begins. Holding only the kernel about to launch loses later kernels to
      // preload/reload/other-plan sweeps under a small residency budget.
      TritonGraphBackend::ModuleResidencyLease captureModuleLease(
          ctx.tritonBackend != nullptr ? *ctx.tritonBackend : TritonGraphBackend::getInstance());
      if (ctx.tritonBackend != nullptr && !ctx.nativeOnlyGraphCapture) {
        Status leaseStatus;
        try {
          leaseStatus = ctx.tritonBackend->leaseModulesForCapture(seg, slots_,
              externalArrays, numExt, outputSlots_, totalOutputSlots_, captureModuleLease);
        } catch (...) {
          // Lease selection/reload can throw before the capture guard exists.
          // Restore the already-established context/workspace through the same abort path.
          captureScope.abort(true);
          tritonOrderedRangeGuard.active = false;
          TritonGraphBackend::clearOrderedRangeExecutor();
          throw;
        }
        if (leaseStatus != Status::OK) {
          captureScope.abort(true);
          tritonOrderedRangeGuard.active = false;
          TritonGraphBackend::clearOrderedRangeExecutor();
          return leaseStatus;
        }
      }
#endif

      // NOW set cuBLAS handle to capture stream — AFTER warmup completed.
      // During warmup, gap ops must use their default stream (gapStr) for cuBLAS.
      // Only during actual capture do we switch cuBLAS to tritonStr so GEMM nodes
      // are recorded into the CUDA graph on the correct stream.
      setCublasWorkspaceForCapture(stream);

      // cuBLAS workspace preservation during capture.
      //
      //  Once shapes are frozen (planLifecycle_.isShapesFrozen() == true), NEVER zero the cuBLAS workspace.
      // During capture, cuBLAS stores plan/descriptor data in the workspace. Captured CUDA graphs
      // inherit these cached plans and omit H2D re-upload nodes. Zeroing the workspace destroys
      // cached plans, causing GEMM kernels to read zeros and hang on replay.
      //
      // The workspace content must be preserved across ALL captures and replays once frozen.
      // cuBLAS plans are stable for fixed shapes, so preservation is safe.
      //
      // Pre-frozen (shapes not yet frozen): zeroing is acceptable as no graphs are captured yet.
      if (!planLifecycle_.isSlotBySlot() && cublasWorkspaceBuffer_ != nullptr && cublasWorkspaceSize_ > 0) {
        DSP_DIAG(MEMORY, "pre-capture: cuBLAS workspace PRESERVED (%zuMB) — shapes frozen, plans stable",
                 cublasWorkspaceSize_ / (1024*1024));
        // Do NOT zero — preserve cuBLAS plan data for captured graph replay
      }
      // Note: Pre-frozen zeroing removed entirely — not needed for correctness and
      // adds unnecessary overhead. cuBLAS handles uninitialized workspace correctly.

      // Disable frozen fast path during capture. Same rationale as non-Triton path:
      // capture may re-create views, and the frozen context has stale input/output pointers
      // from the prior non-capture execution. Using the full (non-frozen) path during capture
      // is a one-time cost — all context pointers are properly reconfigured with capture-time
      // arrays, including correct nullify() calls to zero output buffers.
      // Save and restore frozenContextReady after capture so replay uses frozen fast path.
      std::vector<SlotPhase>& savedSlotPhasesTriton = captureScope.savedSlotPhases;
      demoteFrozenSlotStates(slots_, seg.def.startSlot, seg.def.endSlot, savedSlotPhasesTriton);

#if HAVE_TRITON
      // Explicit success/abort paths consume TLS retains. Any other exit
      // (including an exception after the locked handle snapshot) must discard
      // capture and release them through the SAME existing abort lifecycle.
      // Declared after the residency lease: abort/handle retirement runs first.
      struct UntransferredCaptureModules {
        std::function<void()> abort;
        ~UntransferredCaptureModules() {
          if (!tl_capturedModules.empty()) abort();
        }
      } untransferredCaptureModules{[&]() {
        captureScope.abortNoThrow("untransferred_capture_modules");
      }};
#endif

      std::vector<std::pair<int, NDArray*>> savedExtForCapture;
      std::vector<std::pair<int, NDArray*>> savedSlotsForCapture;

      // Pre-capture promotion: view-capable slots should enter FROZEN state BEFORE
      // capture begins. The view installation path reuses the input's DataBuffer
      // directly, which is correct for BOTH constant and variable inputs:
      // - For constant inputs: the view sees the stable warmup value
      // - For variable inputs: the view shares the input's DataBuffer, so replay
      //   automatically sees updated values when the input is refreshed
      //
      // Without this promotion, view-capable slots go through normal execution
      // during capture: they allocate new output buffers and create H2D capture
      // nodes. Later, those H2D nodes can copy stale host data over the output,
      // corrupting the values downstream consumers depend on.
      //
      // isDataDependent is NOT a disqualifier: a reshape's output shape comes from
      // input values, but the view still shares the input's DataBuffer correctly.
      if (!planLifecycle_.isSlotBySlot()) {
        int promoted = promoteViewCapableSlotsToFrozen(slots_, seg.def.startSlot, seg.def.endSlot);
        if (promoted > 0) {
          DSP_DIAG(EXECUTE, "pre-capture view promotion: %d view-capable slots promoted to FROZEN for seg[%d-%d]",
                   promoted, seg.def.startSlot, seg.def.endSlot);
        }
      }

      // Build the composite replay schedule BEFORE the willUseCompositeCapture check and the
      // composite-capture gate (~3296). Without this the schedule is EMPTY on the FIRST
      // capture attempt — it was only built post-capture at ~4871 / in the direct-exec path
      // at ~5162 — so hasIslandUnits=false → composite capture is SKIPPED → the segment falls
      // back to the BANNED monolithic-with-gaps capture, whose baked cuBLAS-gap values churn
      // every step → createValuesStable=false → invalidateForRebuild every step → the plan
      // never reaches REPLAYING (permanent slot-by-slot ~8 tok/s). Valid here: segDispatchCompile
      // and the pre-capture warmup have completed, so getGapSlots() sees the compiled
      // sub-kernels. Regression: df8cee5d5f removed the pre-gate build, leaving only the
      // post-monolithic-capture one.
#if HAVE_TRITON
      // Skip building the composite schedule when monolithic (native-only) capture is
      // used (ctx.nativeOnlyGraphCapture=true). Monolithic capture bakes ALL ops —
      // including gap matmuls — into a single CUDA graph; there are no islands to
      // replay separately. If we pre-build the schedule here, units becomes non-empty,
      // and platformTryFrozenFastPath's `!units.empty()` check incorrectly fires
      // composite replay (with null handles) → cudaLaunchKernel SIGSEGV.
      if (ctx.tritonBackend != nullptr && seg.exec.compositeReplaySchedule.units.empty() &&
          !ctx.nativeOnlyGraphCapture) {
        seg.exec.compositeReplaySchedule = buildCompositeReplaySchedule(seg, slots_, outputSlots_, totalOutputSlots_, ctx.tritonBackend);
        DSP_DIAG(SHAPE, "COMPOSITE_SCHEDULE_PREBUILT: seg[%d-%d] units=%d (before composite gate)",
                 seg.def.startSlot, seg.def.endSlot,
                 (int)seg.exec.compositeReplaySchedule.units.size());
      }
#endif

      // Pre-capture batch-zero: zero all registered buffers BEFORE beginCapture.
      // These cudaMemsetAsync calls execute normally on the stream (not captured).
      //
      // Only MONOLITHIC preparation may batch-zero here. Composite recording
      // returns this invocation's completed warmup result, including live-gap-only
      // schedules. Zeroing now would destroy that result. Future composite replay
      // performs its own zeroing before executing producers and consumers in order.
      //
      bool willUseCompositeCapture = false;
#if HAVE_TRITON
      willUseCompositeCapture = ctx.tritonBackend != nullptr &&
          !ctx.nativeOnlyGraphCapture && !seg.exec.compositeReplaySchedule.units.empty();
#endif
      if (Environment::getInstance().dspBatchZero() && !batchZeroEntries_.empty() &&
          !willUseCompositeCapture) {
        for (auto& entry : batchZeroEntries_) {
          if (entry.ptr != nullptr && entry.bytes > 0) {
            cudaMemsetAsync(entry.ptr, 0, entry.bytes, ctx.cudaStr);
          }
        }
        DSP_DIAG(MEMORY, "pre-capture batch-zero: %d buffers zeroed via cudaMemsetAsync (fill engines, before beginCapture)",
                 static_cast<int>(batchZeroEntries_.size()));
      } else if (willUseCompositeCapture) {
        DSP_DIAG(MEMORY, "pre-capture batch-zero SKIPPED for composite recording — preserve completed warmup output");
      }

      // ── Save warmup output slot pointers BEFORE capture ─────────────────
      // Gap ops are skipped during capture (they return OK without executing).
      // outputSlots_[] retains warmup values throughout capture — no save/restore needed.
      // Downstream segments see valid warmup data. Triton sub-kernel arg tables
      // reference warmup addresses, which are stable.

      // Warmup can issue many cudaFreeAsync calls for temporary intermediates.
      // The proactive trim above runs before warmup, so without a second trim the
      // CUDA pool still reserves those now-unused blocks and cudaMemGetInfo reports
      // almost no memory for graph metadata. Synchronize the one-time warmup stream
      // and return unused pool pages to the driver before the capture gate.
      {
        int postWarmupDevice = 0;
        cudaGetDevice(&postWarmupDevice);
        size_t freeBeforeTrim = 0, totalBeforeTrim = 0;
        cudaMemGetInfo(&freeBeforeTrim, &totalBeforeTrim);
        if (ctx.cudaStr != nullptr) {
          memory::CudaMemoryPool::getInstance().trimPoolOnStream(
              postWarmupDevice, ctx.cudaStr);
        } else {
          memory::CudaMemoryPool::getInstance().trimPool(postWarmupDevice);
        }
        size_t freeAfterTrim = 0, totalAfterTrim = 0;
        cudaMemGetInfo(&freeAfterTrim, &totalAfterTrim);
        DSP_DIAG_SEG(MEMORY, seg.def.startSlot,
                     "POST-WARMUP TRIM: free=%zuMB -> %zuMB on device %d for seg[%d-%d]",
                     freeBeforeTrim / (1024*1024), freeAfterTrim / (1024*1024),
                     postWarmupDevice, seg.def.startSlot, seg.def.endSlot);
      }

      // Defers capture when the device lacks capacity for capture-only state
      // (graph metadata, alias scratch). Capture has not begun at either call
      // site. The pre-capture warmup above has already produced the correct result.
      const auto deferCaptureForCapacity = [&](const char* site, const std::string& detail) -> Status {
        const bool captureRetryWithinBudget =
            deferCudaGraphCaptureForHeadroom(seg, site, detail.c_str());

        // Complete the queued warmup before releasing its pinned host sources,
        // then tear down only capture-attempt state: retain compiled Triton
        // kernels, shape key, composite schedule, output buffers, and shared
        // workspaces for compiled direct execution. This teardown is required
        // whether or not the retry budget below is exhausted — it releases
        // warmup-local resources, not an in-progress capture.
        noteHostWait();
        cudaError_t warmupSyncErr = cudaStreamSynchronize(ctx.cudaStr);
        captureScope.commit(true);
        restoreSlotStates(slots_, seg.def.startSlot, seg.def.endSlot, savedSlotPhasesTriton);
        seg.exec.replayHandle.reset();

#if HAVE_TRITON
        tritonOrderedRangeGuard.active = false;
        TritonGraphBackend::clearOrderedRangeExecutor();
#endif

        if (warmupSyncErr != cudaSuccess) {
          DSP_DIAG_SEG(EXECUTE, seg.def.startSlot,
                       "%s DEFER warmup synchronization failed for seg[%d-%d]: "
                       "cudaError=%d (%s)",
                       site, seg.def.startSlot, seg.def.endSlot,
                       static_cast<int>(warmupSyncErr),
                       cudaGetErrorString(warmupSyncErr));
          SegmentLifecycle::markFailed(
              seg.exec, "capture_defer_warmup_sync_failed",
              seg.def.startSlot, seg.def.endSlot);
          return setGpuBackendFailureDetail(
              seg, "deferred capture warmup synchronization failed with CUDA error " +
                       std::to_string(static_cast<int>(warmupSyncErr)) + " (" +
                       cudaGetErrorString(warmupSyncErr) + ")");
        }

        if (!captureRetryWithinBudget) {
          // Retry budget exhausted: the segment is already marked FAILED by
          // deferCudaGraphCaptureForHeadroom. All invocation-local cleanup
          // above is complete, so it is now safe to fail closed instead of
          // silently running natively forever without ever landing a
          // compiled graph.
          DSP_THROW_SEG(MEMORY, seg.def.startSlot,
                        "%s: capture retry budget exhausted for seg[%d-%d] (%s, "
                        "retries=%d/%d)",
                        site, seg.def.startSlot, seg.def.endSlot, detail.c_str(),
                        seg.exec.captureOomRetries, GraphSegment::maxOomRetries());
        }

        if (willUseCompositeCapture) {
          // Composite preparation deliberately leaves warmup outputs intact.
          // Count this logical invocation once and return those correct outputs.
          seg.exec.executionCount++;
          return Status::OK;
        }

        // Monolithic preparation may have batch-zeroed warmup outputs before this
        // point. Re-execute natively once so callers never observe zeroed data.
        restoreLiveInsForDelivery("deferred_native_reexecution");
        SyncOverride deferredCaptureSync(*this, "capture_headroom_deferred_sbs");
        return executeSegmentSlotBySlot(seg, externalArrays, numExt, stream);
      };

      // POST-ALLOCATION MEMORY GATE: workspace + cuBLAS are allocated. CUDA
      // graph metadata is an optional optimization; insufficient metadata headroom
      // must not invalidate a successfully compiled Triton segment or fail inference.
      {
        // The post-warmup trim above already returned unused pool pages.
        const CudaGraphCaptureHeadroom headroom = admitCudaGraphCaptureHeadroom(
            "triton_post_alloc", seg.def.startSlot, seg.def.endSlot, 0, false);
        if (!headroom.admitted) {
          return deferCaptureForCapacity(
              "POST-ALLOC GATE", describeCudaGraphCaptureHeadroom(headroom));
        }
      }

      // ── STAGING BUFFERS FOR COMPOSITE CAPTURE ───────────────────────────────
      // Ensure plan-owned stable staging buffers exist and are populated with the
      // current external inputs BEFORE capture begins. This ensures that when gap
      // ops are captured into the merged CUDA graph, the device addresses baked
      // into the graph are stable (plan-lifetime) staging addresses rather than
      // Java-side NDArray addresses (which can be reallocated between steps).
      //
      // At replay time, compositeReplay() calls ensureAndSyncStagingBuffers() which
      // D2D-copies fresh external input data into these same staging buffers.  The
      // merged CUDA graph therefore always reads up-to-date data from its baked-in
      // staging addresses — there is no stale-address risk.
      //
      // performPreReplaySync in dispatchSegment already synced external inputs.
      // ensureAndSyncStagingBuffers() here creates the staging NDArrays (one-time,
      // outside capture) and D2D-copies the synced device data into them (async on
      // the stream, also outside capture).  After this call, effectiveExternals_
      // is populated and effectiveExternalsForCapture is valid for the entire
      // composite capture block below.
      NDArray** effectiveExternalsForCapture = externalArrays;
#if HAVE_TRITON
      {
        const auto abortStagingCapture = [&]() {
          captureScope.abort();
          tritonOrderedRangeGuard.active = false;
          TritonGraphBackend::clearOrderedRangeExecutor();
        };
        DspStagingSyncResult stagingResult;
        try {
          stagingResult = ensureAndSyncStagingBuffers(externalArrays, numExt, stream);
        } catch (...) {
          // Cleanup can itself allocate; retain the original staging exception.
          try {
            abortStagingCapture();
          } catch (...) {
            DSP_DIAG(EXECUTE, "pre-composite staging exception: capture cleanup also failed");
          }
          throw;
        }
        if (!stagingResult.ok() || (numExt > 0 && stagingResult.effectiveExternals == nullptr)) {
          abortStagingCapture();
          DSP_DIAG(EXECUTE,
                   "pre-composite-capture staging failed status=%d cudaError=%d — aborting",
                   static_cast<int>(stagingResult.status), stagingResult.cudaError);
          SegmentLifecycle::markFailed(
              seg.exec, "composite_capture_staging_failed",
              seg.def.startSlot, seg.def.endSlot);
          return setGpuBackendFailureDetail(
              seg, "pre-composite-capture input staging failed: syncStatus=" +
                       std::to_string(static_cast<int>(stagingResult.status)) +
                       ", cudaError=" + std::to_string(stagingResult.cudaError) +
                       " (" + cudaGetErrorString(
                           static_cast<cudaError_t>(stagingResult.cudaError)) + ")");
        }
        NDArray** staged = stagingResult.effectiveExternals;
        effectiveExternalsForCapture = staged;
        DSP_DIAG(MEMORY, "pre-composite-capture staging: effectiveExternalsForCapture=%p "
                 "(externalArrays=%p, staged=%p) seg[%d-%d]",
                 (void*)effectiveExternalsForCapture, (void*)externalArrays,
                 (void*)staged, seg.def.startSlot, seg.def.endSlot);
      }
#endif

#if HAVE_TRITON
      // Native warmup establishes alias/view metadata but does not run Triton's
      // launcher. Resolve views against the staged inputs, not their old raw
      // externals, before preparing scratch and immutable H2D source rows.
      if (auto* backend = dynamic_cast<TritonGraphBackend*>(seg.resolvedGraphBackend)) {
        if (refreshStaleViewWrappersInSegment(seg, effectiveExternalsForCapture, numExt) < 0) {
          captureScope.abort();
          tritonOrderedRangeGuard.active = false;
          TritonGraphBackend::clearOrderedRangeExecutor();
          SegmentLifecycle::markFailed(
              seg.exec, "capture_view_publication_failed",
              seg.def.startSlot, seg.def.endSlot);
          return setGpuBackendFailureDetail(seg, "Triton capture alias/view publication failed");
        }
        // A non-OK status is only a device-capacity failure for the alias
        // scratch arena; every other failure throws.
        if (backend->prepareAliasBindingsForCapture(seg, effectiveExternalsForCapture,
                numExt, outputSlots_, totalOutputSlots_, stream) != Status::OK) {
          auto* errorRef = LaunchContext::defaultContext()->errorReference();
          const std::string scratchDetail = errorRef->errorMessage();  // consumes the error code
          errorRef->setErrorMessage("");
          return deferCaptureForCapacity("CAPTURE-PREP ALIAS SCRATCH", scratchDetail);
        }
      }
#endif

      // ── MERGED COMPOSITE CAPTURE: island merging through capture-safe gaps ──
      // When a segment has interleaved gap ops between Triton islands, we merge
      // adjacent islands through capture-safe gaps (gaps where all ops launch CUDA
      // kernels). This produces fewer, larger merged CUDA graphs. View-only gaps
      // (reshape, expand_dims, etc.) break the merge — they're run natively.
      // Original per-island approach (for reference):
      //   1. Island A is captured → CudaGraphReplayHandle stored in compositeReplayHandles[0]
      //   2. Gap ops between A and B execute natively (fresh each replay)
      //   3. Island B is captured → compositeReplayHandles[1]
      //   ...repeat...
      // Replay then follows the schedule in program order:
      //   replay(island_A) → executeSlots(gap_B) → replay(island_C) → ...
      // This preserves data dependencies: gap_B reads fresh island_A output.
      // Declared before the #if block so it's visible to the monolithic path's guard.
      bool didCompositeCapture = false;
      // Skip capture entirely if the segment is in OOM_DEFERRED state (deferred by a
      // prior concurrent capture failure). This prevents multiple threads from
      // redundantly attempting capture on the same segment.
      if (seg.exec.captureOomRetries > 0 &&
          seg.exec.executionCount < seg.exec.captureRetryAfterExec) {
        didCompositeCapture = true;  // skip both composite and monolithic capture
        DSP_DIAG_SEG(EXECUTE, seg.def.startSlot,
                     "CAPTURE_SKIP: seg[%d-%d] is in OOM_DEFERRED state — "
                     "falling through to slot-by-slot (retryAfterExec=%d, current=%d)",
                     seg.def.startSlot, seg.def.endSlot,
                     seg.exec.captureRetryAfterExec, seg.exec.executionCount);
        // No capture ran, so nothing is left to commit: tear the capture entry down the way the
        // monolithic defer path does before this falls through to the direct path. The entry gate
        // (OOM RETRY DEFERRED) already disables capture on this predicate, so this should not run.
        captureScope.commit(true);
        restoreSlotStates(slots_, seg.def.startSlot, seg.def.endSlot, savedSlotPhasesTriton);
      }
#if HAVE_TRITON
      {
       auto& sched = seg.exec.compositeReplaySchedule;
       bool hasIslandUnits = false;
       for (auto& u : sched.units) {
         if (u.kind == REPLAY_UNIT_TRITON_ISLAND) { hasIslandUnits = true; break; }
       }
       // nativeOnlyGraphCapture=true when forceNativeCapture is set (e.g. gap slots
       // present) — in that case, ALL ops including gaps are baked into a single
       // monolithic CUDA graph; composite capture must NOT run here.
       // A non-empty schedule containing only live gaps is still a valid
       // composite execution plan. This occurs after a value-dependent op
       // changes an output pointer/shape and the rebuilt schedule can no longer
       // form a safe Triton island. Letting that schedule fall through to the
       // monolithic path bakes the live range/create values into a CUDA graph.
       // Run and seal the ordered live schedule here instead; subsequent calls
       // re-enter compositeReplay() and execute every component in program order.
       if (!sched.units.empty() && !didCompositeCapture &&
           !ctx.nativeOnlyGraphCapture) {
         // Serialize composite capture per GPU — hold lock for entire composite capture.
         DeviceCaptureGuard compositeCaptureGuard(
             static_cast<PlanExecutionContext*>(activeExecutionContext()));
         // The capture lock is held from here: an exception unwinding this block tears the
         // capture down (captureScope) before the lock is released.
         CaptureTeardownForwarder compositeTeardownForwarder(captureScope);
         if (!compositeCaptureGuard.acquired()) {
           // Warmup already completed this invocation. Contention postpones
           // recording only; falling through would execute stateful gaps twice.
           DSP_DIAG(COMPILE, "COMPOSITE_CAPTURE_DEFER: seg[%d-%d] another thread capturing, will retry next exec",
                    seg.def.startSlot, seg.def.endSlot);
           noteHostWait();
           cudaError_t warmupSyncErr = cudaStreamSynchronize(ctx.cudaStr);
           captureScope.commit(true);
           restoreSlotStates(slots_, seg.def.startSlot, seg.def.endSlot, savedSlotPhasesTriton);
           seg.exec.replayHandle.reset();
           tritonOrderedRangeGuard.active = false;
           TritonGraphBackend::clearOrderedRangeExecutor();
           if (warmupSyncErr != cudaSuccess) {
             return setGpuBackendFailureDetail(seg,
                 "capture contention warmup synchronization failed: " +
                 std::string(cudaGetErrorString(warmupSyncErr)));
           }
           seg.exec.executionCount++;
           return Status::OK;
         } else {
         DSP_DIAG(COMPILE,
                  "COMPOSITE_CAPTURE_ENTER: seg[%d-%d] units=%d hasIsland=%d liveGapOnly=%d execCount=%d",
                  seg.def.startSlot, seg.def.endSlot, (int)sched.units.size(),
                  hasIslandUnits ? 1 : 0, hasIslandUnits ? 0 : 1, executeCount_);
         DSP_DIAG(EXECUTE, "COMPOSITE_CAPTURE_BEGIN: seg[%d-%d] units=%d "
                  "segPhase=%s shapesFrozen=%d planPhase=%s executeCount=%d "
                  "tl_graphExecutionActive=%d tl_cublasWorkspacePtr=%p/%zu",
                  seg.def.startSlot, seg.def.endSlot, static_cast<int>(sched.units.size()),
                  seg.exec.segPhase.displayName(), (int)planLifecycle_.isShapesFrozen(),
                  planLifecycle_.displayName(), executeCount_,
                  (int)tl_graphExecutionActive, (void*)tl_cublasWorkspacePtr, tl_cublasWorkspaceSize);
         // Fault injection (ND4J_DSP_STAGING_FAULT=composite_region_throw, site "preamble"):
         // workspace, host workspace, context and slot phases are armed; no region state exists yet.
         injectCompositeRegionFault("preamble");
         // Resize compositeReplayHandles to accommodate all TRITON_ISLAND units.
         // islandIndex in TRITON_ISLAND units is the index into this vector.
         int maxIslandIdx = -1;
         for (auto& u : sched.units) {
           if (u.kind == REPLAY_UNIT_TRITON_ISLAND && u.islandIndex > maxIslandIdx) {
             maxIslandIdx = u.islandIndex;
           }
         }
         if (maxIslandIdx >= 0) {
           sched.compositeReplayHandles.resize(maxIslandIdx + 1);
         }

         // Gap capturability is checked on-demand via isGapRangeCaptureSafe()
         // — no reclassification needed since there's no cached flag.
         bool mergeViewsNow = Environment::getInstance().triton().mergedCaptureThroughViews();
         // Which gaps stay live is decided for the whole schedule up front
         // (planMergedCaptureGaps); the capture loop below follows that plan.
         const std::vector<char> liveGapUnits =
             planMergedCaptureGaps(sched, slots_, outputSlots_, totalOutputSlots_,
                                   effectiveExternalsForCapture, numExt, mergeViewsNow,
                                   /*allowGapLeaders=*/true);
         // Units recorded into a merged graph rather than executed by this loop.
         // While any exist, the loop defers live compute and the finished
         // schedule delivers the invocation (see the composite replay below).
         bool hasCapturedUnits = hasIslandUnits;
         for (size_t i = 0; i < sched.units.size() && !hasCapturedUnits; i++) {
           hasCapturedUnits = sched.units[i].kind == REPLAY_UNIT_GAP && !liveGapUnits[i];
         }
         // With no live gap at or after the first captured unit, all captured
         // Triton kernels live in one merged graph: nothing can change a Triton
         // argument address between its start and its kernels, so it carries one
         // consolidated argument-table copy instead of one copy node per kernel
         // (bakeConsolidatedArgTableIntoCapture). Leading zero-compute view gaps
         // before the first captured unit run before the graph begins.
         size_t firstCapturedIdx = sched.units.size();
         for (size_t i = 0; i < sched.units.size(); i++) {
           if (sched.units[i].kind != REPLAY_UNIT_GAP || !liveGapUnits[i]) {
             firstCapturedIdx = i;
             break;
           }
         }
         bool wholeSegmentMerged = firstCapturedIdx < sched.units.size();
         for (size_t i = firstCapturedIdx; i < sched.units.size() && wholeSegmentMerged; i++) {
           if (liveGapUnits[i] != 0) wholeSegmentMerged = false;
         }
         bool argTableBaked = false;
         struct BakedArgTableScope {
           TritonGraphBackend* backend;
           GraphSegment& segment;
           bool& baked;
           ~BakedArgTableScope() { if (baked) backend->endBakedArgTableCapture(segment); }
         } bakedArgTableScope{ctx.tritonBackend, seg, argTableBaked};
         if (DSP_DIAG_ENABLED(SEGMENT)) {
           int gaps = 0, live = 0;
           for (size_t i = 0; i < sched.units.size(); i++) {
             if (sched.units[i].kind != REPLAY_UNIT_GAP) continue;
             gaps++;
             live += liveGapUnits[i] ? 1 : 0;
           }
           DSP_DIAG(SEGMENT, "MERGED_CAPTURE_PLAN: seg[%d-%d] gaps=%d merging=%d live=%d",
                    seg.def.startSlot, seg.def.endSlot, gaps, gaps - live, live);
         }

         bool allIslandsOk = true;
         bool captureHeadroomLimited = false;
         std::string compositeCaptureFailureDetail;
         auto setCompositeCaptureFailureDetail = [&](const std::string& detail) {
           if (compositeCaptureFailureDetail.empty()) compositeCaptureFailureDetail = detail;
         };
         int deviceId = 0;
         cudaGetDevice(&deviceId);

         // ── Merged island capture ────────────────────────────────────────
         // Instead of capturing each island individually, extend captures
         // through capture-safe gaps (gaps where ALL slots launch CUDA
         // kernels). This produces fewer, larger CUDA graphs — reducing
         // cudaGraphLaunch calls and eliminating gap dispatch overhead.
         //
         // Flow: begin capture at first island → if next gap is capture-safe,
         // keep capture active and run gap ops on capture stream → continue
         // to next island → ... → end capture when a non-capture-safe gap
         // or end-of-schedule is reached.
         //
         // Safety: capture-safe gaps have no view ops, identity ops, or
         // frozen constants. Their ops (matmul, cast, gather, etc.) launch
         // real CUDA kernels captured into the graph. The capture workspace
         // bump allocator ensures no buffer overlap. tl_dspGapStream
         // directs cuBLAS to the capture stream.

          bool captureActive = false;
          CaptureLifecycleGuard mergedCapGuard;
          MergedCaptureTlsGuard mergedTlsGuard;
          std::unique_ptr<GraphReplayHandle> mergedHandle;
         sd::cuda::CudaGraphHandle* mergedNativeHandle = nullptr;
         int mergedGroupId = -1;          // Current merged group index
         int mergedLeaderUnitIdx = -1;    // Unit index of the group leader
         int mergedStartSlot = INT_MAX;   // Slot range of the entire merged group
         int mergedEndSlot = INT_MIN;
         size_t nodesAtCaptureStart = 0;  // Incremental node tracking

         // Release the in-flight merged handle state (function locals move
         // together; a partial release leaves mergedNativeHandle dangling
         // over a reset unique_ptr). TLS exit is separate — call
         // exitMergedCaptureTls first wherever the capture was active.
         auto releaseMergedHandle = [&](const char* site) {
           DSP_DIAG(EXECUTE, "MERGED_CAPTURE_HANDLE_RELEASE(%s): group=%d handle=%p",
                    site, mergedGroupId, (void*)mergedNativeHandle);
           captureActive = false;
           mergedHandle.reset();
           mergedNativeHandle = nullptr;
         };

         // ── Outer composite-capture scope stream ──────────────────────────────
         // tl_compositeCaptureStream is set for the ENTIRE composite-capture region (across
         // all merged groups and the native-gap slots between them).
         // CaptureLifecycleGuard::deactivate() clears tl_graphExecutionActive and
         // tl_graphCaptureStream between merged groups, so captureSafeStreamOrDefault() in
         // ConstantHelper/PointersManager/DataBuffer/NDArray would otherwise fall back to
         // cudaStreamPerThread for slots executing BETWEEN merged groups. It is armed on the
         // capture scope, so commit() (success) and abortCapture (failure and exception
         // unwind) clear it exactly once.
         captureScope.armCompositeStream(ctx.cudaStr);

         // Begins a merged capture group led by sched.units[leaderIdx]: an island,
         // or, in a schedule without islands, a gap the plan let lead
         // (planMergedCaptureGaps). Returns false, with the failure recorded,
         // when no capture began.
         auto beginMergedCapture = [&](size_t leaderIdx, const std::string& leader) -> bool {
           auto& leaderUnit = sched.units[leaderIdx];
           DSP_DIAG(EXECUTE, "MERGED_CAPTURE_BEGIN: %s [%d-%d] — starting new merged group",
                    leader.c_str(), leaderUnit.startSlot, leaderUnit.endSlot);

           auto newHandle = GraphReplayFactory::create(ReplayBackend::CUDA, deviceId);
           if (!newHandle) {
             DSP_DIAG(EXECUTE, "MERGED_CAPTURE: GraphReplayFactory::create failed for %s", leader.c_str());
             setCompositeCaptureFailureDetail("GraphReplayFactory::create failed for " + leader);
             return false;
           }
           newHandle->useExternalWorkspace(sharedCaptureWorkspace_, sharedCaptureWorkspaceBytes_);
           bindCaptureWorkspaceTls(newHandle.get(), "merged_leader");
           // Pointer-table uploads are CUDA graph nodes. The shared device workspace
           // is intentionally rewound for each merged graph, so the upload cache must
           // be scoped to that single graph as well; otherwise a later graph can reuse
           // a pointer table address without recording its own H2D fill node.
           // (Replicate cache ONLY — pinned host-ptr ownership spans the composite.)
           clearCaptureReplicateCacheTls("merged_leader");

           mergedHandle = std::move(newHandle);
           auto* cudaReplay = static_cast<CudaGraphReplayHandle*>(mergedHandle.get());
           mergedNativeHandle = cudaReplay->getNativeHandle();

           mergedGroupId = static_cast<int>(sched.mergedReplayHandles.size());
           mergedLeaderUnitIdx = static_cast<int>(leaderIdx);
           mergedStartSlot = leaderUnit.startSlot;
           mergedEndSlot = leaderUnit.endSlot;

           // Tag this unit as the merged group leader
           leaderUnit.mergedGroupId = mergedGroupId;
           leaderUnit.isMergedLeader = true;

           // Also update compositeReplayHandles — leader's island still indexed
           // (but won't be used during replay because merged handle supersedes it)

           DSP_DIAG(MEMORY, "MERGED_CAPTURE: %s — external inputs already device-actual "
                    "via syncToDevice+readSpecial (NO writeSpecial poisoning)", leader.c_str());

           // Set cuBLAS handle to capture stream and provide explicit workspace.
           // Without this, cuBLAS gap ops during merged capture either launch on
           // the wrong stream or create internal MemAlloc/MemFree graph nodes.
           setCublasWorkspaceForCapture(stream);

           bool beginOk = mergedNativeHandle->beginCapture(ctx.cudaStr, cudaStreamCaptureModeThreadLocal);
           if (!beginOk) {
             DSP_DIAG(EXECUTE, "MERGED_CAPTURE: %s beginCapture FAILED", leader.c_str());
             releaseMergedHandle("begin_fail");
             setCompositeCaptureFailureDetail("beginCapture failed for " + leader);
             return false;
           }
           nodesAtCaptureStart = 0;
           // Per-handle capture audit — merged replay reads this to
           // tick device-actuality only for slots the captured graph wrote.
           mergedNativeHandle->resetCaptureAudit();
           enterMergedCaptureTls(effectiveExternalsForCapture, "leader_begin");
           captureActive = true;
           mergedCapGuard.activate();
           if (wholeSegmentMerged && !argTableBaked && ctx.tritonBackend != nullptr) {
             cudaStream_t bakeStream = ctx.cudaStr;
             argTableBaked = ctx.tritonBackend->bakeConsolidatedArgTableIntoCapture(seg, &bakeStream);
           }
           // Set capture stream TLS immediately after every activate() call.
           // CaptureLifecycleGuard::deactivate() (called at end of each merged group)
           // nulls tl_graphCaptureStream. When a subsequent leader calls
           // activate() again, tl_graphCaptureStream is still null — causing
           // captureSafeStreamOrDefault() to return the default stream (which IS
           // actively capturing after beginCapture above), triggering CUDA error 901.
           {
             cudaStream_t resolvedMergedCaptureStream = ctx.cudaStr;
             if (resolvedMergedCaptureStream == nullptr) {
               auto* defaultStreamPtr = LaunchContext::defaultContext()->getCudaStream();
               if (defaultStreamPtr != nullptr) resolvedMergedCaptureStream = *defaultStreamPtr;
             }
             tl_graphCaptureStream = static_cast<void*>(resolvedMergedCaptureStream);
           }
           DSP_DIAG(EXECUTE, "MERGED_CAPTURE_TLS_STATE: after beginCapture+activate %s "
                    "tl_graphExecutionActive=%d tl_mergedCaptureActive=%d "
                    "tl_graphCaptureStream=%p tl_captureWorkspace=%p/%zu "
                    "tl_cublasWorkspacePtr=%p/%zu tl_dspGapStream=%p",
                    leader.c_str(), (int)tl_graphExecutionActive, (int)tl_mergedCaptureActive,
                    (void*)tl_graphCaptureStream, (void*)tl_captureWorkspace, tl_captureWorkspaceSize,
                    (void*)tl_cublasWorkspacePtr, tl_cublasWorkspaceSize, (void*)tl_dspGapStream);
           return true;
         };

         // A live-gap-only schedule delivers this invocation by executing every
         // gap in the loop below, after the warmup already ran the segment: give
         // it back the live-in values the warmup may have overwritten.
         if (!hasCapturedUnits) restoreLiveInsForDelivery("live_gap_schedule");

         for (size_t unitIdx = 0; unitIdx < sched.units.size() && allIslandsOk; unitIdx++) {
           auto& unit = sched.units[unitIdx];

            if (unit.kind == REPLAY_UNIT_GAP) {
              if (!liveGapUnits[unitIdx] && !captureActive) {
                // The plan merged this gap and judged other gaps assuming it
                // does not run live, so it begins a merged capture here.
                if (!beginMergedCapture(unitIdx, "gap=[" + std::to_string(unit.startSlot) + "-" +
                                                     std::to_string(unit.endSlot) + "]")) {
                  allIslandsOk = false;
                  break;
                }
              }
              if (captureActive && !liveGapUnits[unitIdx]) {
                // ── MERGED CAPTURE: gap ops recorded on capture stream ──────
                // tl_graphExecutionActive is already true from the preceding island.
                // tl_dspGapStream = ctx.cudaStr makes cuBLAS et al. use capture stream.
                // SyncOverride for prepareSpecialUse correctness at exec=2.
                 DSP_DIAG(EXECUTE, "MERGED_CAPTURE_GAP_BEGIN: gap [%d-%d] mergedGroup=%d "
                         "tl_dspGapStream=%p->%p tl_cublasWorkspacePtr=%p/%zu "
                         "tl_graphExecutionActive=%d ctx.cudaStr=%p",
                         unit.startSlot, unit.endSlot, mergedGroupId,
                         (void*)tl_dspGapStream, (void*)ctx.cudaStr,
                         (void*)tl_cublasWorkspacePtr, tl_cublasWorkspaceSize,
                         (int)tl_graphExecutionActive, (void*)ctx.cudaStr);

               // Expand the island filter to cover this capture-safe gap so the
               // gap handler in executeSegment also accepts gaps within this range.
               expandIslandFilterTls(unit.startSlot, unit.endSlot, "capture_gap");

               // Direct gap-stream to capture stream so cuBLAS records here.
               // RAII restore is required: executeSlot may throw.
               ScopedGapStreamOverride gapStreamOverride(ctx.cudaStr);
               SyncOverride gapSyncGuard(*this, "merged_capture_gap_begin");

               bool gapOk = true;
               size_t runningGapNodes = nodesAtCaptureStart;
               for (int s = unit.startSlot; s <= unit.endSlot; s++) {
                 // Skip frozen constant slots — their outputs are populated from
                 // warmup and excluding them reduces the captured graph node count.
                 if (slots_[s].frozenConstantSlot()) {
                   bool allPop = true;
                   for (int o = 0; o < slots_[s].wiring.numOutputs; o++) {
                     int si = slots_[s].wiring.outputSlotIndices[o];
                     if (si >= 0 && si < totalOutputSlots_ && outputSlots_[si] == nullptr) {
                       allPop = false;
                       break;
                     }
                   }
                   if (allPop) continue;
                 }
                   // Use effectiveExternalsForCapture (staging buffers) so the CUDA graph
                   // bakes in stable plan-owned device addresses, not Java-side pointers
                   // that may be reallocated between steps.
                   const size_t auditNodesBefore = runningGapNodes;
                   auto gapStatus = executeSlot(s, effectiveExternalsForCapture, numExt, stream);
                   size_t auditNodesAfter = auditNodesBefore;
                   {
                     if (probeCaptureAndGetNodes(ctx.cudaStr, s, "AFTER_GAP_SLOT",
                                                 slots_[s].ident.opName.c_str(),
                                                 mergedNativeHandle != nullptr ? &auditNodesAfter : nullptr,
                                                 &compositeCaptureFailureDetail)) {
                       gapOk = false;
                       break;
                     }
                   }
                  if (gapStatus != Status::OK) {
                    const char* slotError =
                        LaunchContext::defaultContext()->errorReference()->errorMessage();
                    DSP_DIAG(EXECUTE,
                             "MERGED_CAPTURE: gap slot %d FAILED status=%s (%d) error=%s",
                             s, statusName_gpu(gapStatus),
                             static_cast<int>(gapStatus),
                             (slotError != nullptr && slotError[0] != '\0') ? slotError : "<none>");
                    gapOk = false;
                    std::string gapDetail =
                        "captured gap slot=" + std::to_string(s) + " op=" +
                        slots_[s].ident.opName + " returned " +
                        statusName_gpu(gapStatus) + " (" +
                        std::to_string(static_cast<int>(gapStatus)) + ")";
                    if (slotError != nullptr && slotError[0] != '\0') {
                      gapDetail += ": ";
                      gapDetail += slotError;
                    }
                    setCompositeCaptureFailureDetail(gapDetail);
                    break;
                  }
                  // Per-slot capture audit: a "capture-safe" gap slot can
                  // still contribute 0 device nodes at runtime (cached-constant or
                  // zero-length fast paths). Record actual node deltas so the merged
                  // replay tick only marks device-actual what the graph truly wrote.
                  runningGapNodes = auditNodesAfter;
                  if (mergedNativeHandle != nullptr) {
                    mergedNativeHandle->recordAuditEntry(buildSlotCaptureAudit(
                        s, auditNodesBefore, auditNodesAfter,
                        effectiveExternalsForCapture, numExt, mergedNativeHandle->getCaptureAudit()));
                  }
                }

                if (!gapOk) {
                  setCompositeCaptureFailureDetail(
                      "capture-safe gap range [" + std::to_string(unit.startSlot) + "-" +
                      std::to_string(unit.endSlot) + "] invalidated capture");
                  DSP_DIAG(COMPILE, "COMPOSITE_CAPTURE_FAIL: gap [%d-%d] invalidated capture (gapOk=false)",
                           unit.startSlot, unit.endSlot);
                  // Gap op invalidated capture — likely a pool allocation
                  // (cudaMallocAsync/cudaFreeAsync) that's capture-incompatible.
                  // After capture invalidation the GPU stream state is undefined —
                  // re-executing slots on this stream causes illegal memory access
                  // (error 700). Instead: abort the entire merged capture and let
                  // the existing failure path (allIslandsOk=false) mark the segment
                  // non-capturable and fall through to slot-by-slot execution,
                  // which re-executes everything from scratch on a clean stream.
                  DSP_DIAG(EXECUTE, "MERGED_CAPTURE_GAP_ABORT: gap [%d-%d] invalidated "
                           "capture — aborting group=%d, will fall through to slot-by-slot",
                           unit.startSlot, unit.endSlot, mergedGroupId);
                  mergedCapGuard.deactivate();
                  exitMergedCaptureTls("gap_abort");
                  if (mergedNativeHandle->isCapturing()) {
                    mergedNativeHandle->endCapture(ctx.cudaStr);
                  }
                  // Belt-and-braces: the handle may have refused endCapture on a
                  // stale state while the STREAM itself is still capturing —
                  // sweep it so the shared work stream is never left poisoned.
                  terminateActiveStreamCapture(ctx.cudaStr, "gap_abort");
                  // Clear any lingering CUDA error from the invalidated
                  // capture; no single expected code (multiple capture/
                  // endCapture calls above may have each left one). The
                  // fallback slot-by-slot path uses this same stream, so
                  // stream order preserves cleanup/execution ordering
                  // without blocking the host here.
                  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
                      "MERGED_CAPTURE_GAP_ABORT: pending CUDA error");

                  releaseMergedHandle("gap_abort");
                  allIslandsOk = false;
                  break;
               }

               // ── Incremental node tracking: gap ──────────────────────────────
               if (mergedNativeHandle != nullptr) {
                 size_t nodesNow = runningGapNodes;
                 size_t delta = (nodesNow > nodesAtCaptureStart) ? (nodesNow - nodesAtCaptureStart) : 0;
                 int gapSlotCount = unit.endSlot - unit.startSlot + 1;
                 DSP_DIAG(EXECUTE, "MERGED_CAPTURE_NODES: after gap [%d-%d] (%d slots) "
                          "totalNodes=%zu delta=+%zu (%.1f nodes/slot) group=%d",
                          unit.startSlot, unit.endSlot, gapSlotCount,
                          nodesNow, delta,
                          gapSlotCount > 0 ? (double)delta / gapSlotCount : 0.0,
                          mergedGroupId);
                 nodesAtCaptureStart = nodesNow;
               }

               // Extend merged range to include this gap
               if (unit.endSlot > mergedEndSlot) mergedEndSlot = unit.endSlot;

               // Tag this unit as part of the merged group; unless it leads the
               // group, replay skips it.
               unit.mergedGroupId = mergedGroupId;
               unit.isMergedLeader = (mergedLeaderUnitIdx == static_cast<int>(unitIdx));

               continue;  // Stay in capture — check next unit
             }

               // Unmerged live gaps have already executed in warmup.
               // If capture was active, finalize the merged capture first.
                 if (captureActive) {
                  // End the merged capture
               mergedCapGuard.deactivate();
               exitMergedCaptureTls("gap_finalize");

               bool endOk = mergedNativeHandle->endCapture(ctx.cudaStr);
               size_t nodeCount = endOk ? mergedNativeHandle->getNumNodes() : 0;
               DSP_DIAG(EXECUTE, "MERGED_CAPTURE_END: group=%d [%d-%d] endCapture=%d nodes=%zu",
                        mergedGroupId, mergedStartSlot, mergedEndSlot, endOk ? 1 : 0, nodeCount);
               // D4: every successful merged endCapture (re)opens/extends the seal window.
               if (endOk) watchSealCandidates(seg, effectiveExternalsForCapture, numExt, sealWindow);

               if (endOk && nodeCount > 0) {
                 if (!instantiateAndStoreMergedCapture("MERGED_CAPTURE", mergedNativeHandle,
                         mergedHandle, sched, mergedGroupId, mergedStartSlot, mergedEndSlot,
                         nodeCount, seg.exec.peakWarmupAllocationBytes,
                         &captureHeadroomLimited, ctx.cudaStr, ctx.backend)) {
                   allIslandsOk = false;
                   setCompositeCaptureFailureDetail(
                       "merged group=" + std::to_string(mergedGroupId) + " [" +
                       std::to_string(mergedStartSlot) + "-" + std::to_string(mergedEndSlot) +
                       "] failed graph instantiation after gap finalize");
                 }
               } else {
                 DSP_DIAG(EXECUTE, "MERGED_CAPTURE: group=%d endCapture failed or 0 nodes", mergedGroupId);
                 allIslandsOk = false;
                 setCompositeCaptureFailureDetail(
                     "merged group=" + std::to_string(mergedGroupId) + " [" +
                     std::to_string(mergedStartSlot) + "-" + std::to_string(mergedEndSlot) +
                     "] gap finalize endCapture=" + std::to_string(endOk ? 1 : 0) +
                     " nodes=" + std::to_string(nodeCount));
               }
               releaseMergedHandle("gap_finalize");

               if (!allIslandsOk) break;
             }

              // Prepare host-only/alias gap outputs for subsequent capture argument
              // binding, but do not execute live compute against unlaunched producers.
              // Warmup populated shapes and storage, not every intermediate VALUE:
              // later warmup slots may already have reused an earlier producer's buffer.
              // The completed composite executes compute gaps in dependency order below.
              // A live-gap-only schedule has no deferred producers and executes here.
              DSP_DIAG(EXECUTE, "COMPOSITE_CAPTURE: gap unit [%d-%d] — executing slots natively",
                       unit.startSlot, unit.endSlot);
             {
               SyncOverride gapSync(*this, "composite_gap_native");
               for (int s = unit.startSlot; s <= unit.endSlot; s++) {
                 if (hasCapturedUnits && !slotHasOnlyTransparentAliasOutputs(
                         slots_[s], slotOwnership_, outputSlots_, effectiveExternalsForCapture,
                         numExt, totalOutputSlots_)) {
                   continue;
                 }
                 auto gapStatus = executeSlot(s, effectiveExternalsForCapture, numExt, stream);
                 if (gapStatus != Status::OK) {
                   DSP_DIAG(EXECUTE,
                            "COMPOSITE_CAPTURE: gap slot %d FAILED status=%s (%d)",
                            s, statusName_gpu(gapStatus),
                            static_cast<int>(gapStatus));
                   allIslandsOk = false;
                   setCompositeCaptureFailureDetail(
                       "native gap slot=" + std::to_string(s) + " op=" +
                       slots_[s].ident.opName + " returned " +
                       statusName_gpu(gapStatus) + " (" +
                       std::to_string(static_cast<int>(gapStatus)) + ")");
                   break;
                 }
               }
             }

             // Cross-stream sync after native gap ops
             {
               auto* lcStream = LaunchContext::defaultContext()->getCudaStream();
               cudaStream_t gapStream = lcStream ? *lcStream : nullptr;
               if (gapStream != nullptr && gapStream != ctx.cudaStr) {
                 auto* execCtxMergeCap = static_cast<PlanExecutionContext*>(activeExecutionContext());
                 cudaEvent_t evt = execCtxMergeCap ? reinterpret_cast<cudaEvent_t>(execCtxMergeCap->crossStreamEvent) : nullptr;
                 if (evt != nullptr) {
                   cudaEventRecord(evt, gapStream);
                   cudaStreamWaitEvent(ctx.cudaStr, evt, 0);
                 }
               }
             }
           } else {  // REPLAY_UNIT_TRITON_ISLAND
             int islandIdx = unit.islandIndex;

             if (!captureActive) {
               // ── Begin new merged capture ──────────────────────────────────
               if (!beginMergedCapture(unitIdx, "island=" + std::to_string(islandIdx))) {
                 allIslandsOk = false;
                 break;
               }
              } else {
               // ── Extend existing merged capture to this island ──────────────
               DSP_DIAG(EXECUTE, "MERGED_CAPTURE: extending to island %d [%d-%d] mergedGroup=%d",
                        islandIdx, unit.startSlot, unit.endSlot, mergedGroupId);
               if (unit.endSlot > mergedEndSlot) mergedEndSlot = unit.endSlot;
               // Expand the island filter so the gap handler accepts gaps within
               // the extended merged range (capture-safe gaps between islands).
               expandIslandFilterTls(unit.startSlot, unit.endSlot, "island_extend");

               // Tag this unit as part of the merged group (non-leader)
               unit.mergedGroupId = mergedGroupId;
               unit.isMergedLeader = false;
             }

             // Set island filter range and execute this island's Triton sub-kernels.
             // Use effectiveExternalsForCapture so Triton arg tables are built with
             // staging buffer addresses at capture time.  At replay time,
             // refreshArgTablesForReplay() overwrites these with current staging
             // addresses (same pointers, updated content via D2D), keeping the
             // arg tables consistent with what the merged gap nodes read.
             setIslandFilterTls(unit.startSlot, unit.endSlot, "island_exec");

              auto captureStatus = ctx.backend->executeSegment(
                  makeSegmentGraphBackendRequest(seg), seg, slots_,
                  effectiveExternalsForCapture, numExt, outputSlots_,
                  totalOutputSlots_, stream);

               size_t islandNodesNow = nodesAtCaptureStart;
               {
                 if (probeCaptureAndGetNodes(ctx.cudaStr, unit.startSlot,
                                             "AFTER_TRITON_ISLAND", "triton_island",
                                             mergedNativeHandle != nullptr ? &islandNodesNow : nullptr,
                                             &compositeCaptureFailureDetail)) {
                   captureStatus = Status::KERNEL_FAILURE;
                 }
               }

               // ── Incremental node tracking: island ────────────────────────────
               if (captureStatus == Status::OK && mergedNativeHandle != nullptr) {
                 size_t nodesNow = islandNodesNow;
                 size_t delta = (nodesNow > nodesAtCaptureStart) ? (nodesNow - nodesAtCaptureStart) : 0;
                 DSP_DIAG(EXECUTE, "MERGED_CAPTURE_NODES: after island %d [%d-%d] "
                          "totalNodes=%zu delta=+%zu group=%d",
                          islandIdx, unit.startSlot, unit.endSlot,
                          nodesNow, delta, mergedGroupId);
                 // Per-slot capture audit: the island executes as one
                 // fused range, so per-slot node attribution is impossible — but
                 // islands are kernel-backed by construction. Record the unit's
                 // before/after for every slot in the range; a 0-node island
                 // leaves its slots host-only so replay re-executes them instead
                 // of falsely ticking device actuality.
                 for (int s = unit.startSlot; s <= unit.endSlot; s++) {
                   if (s < 0 || s >= numSlots_) continue;
                   const int auditOff = s - seg.def.startSlot;
                   const bool isCaptureElidedMetadata =
                       auditOff >= 0 &&
                       static_cast<size_t>(auditOff) < seg.compilationAudit.size() &&
                       seg.compilationAudit[static_cast<size_t>(auditOff)].slotIndex == s &&
                       (seg.compilationAudit[static_cast<size_t>(auditOff)].reason ==
                            "capture-elided dead shape-metadata slot" ||
                        seg.compilationAudit[static_cast<size_t>(auditOff)].reason ==
                            "capture-elided frozen constant slot");
                   if (isCaptureElidedMetadata) {
                     ::sd::cuda::CaptureAuditEntry elidedEntry;
                     elidedEntry.slotIndex = s;
                     elidedEntry.opName = slots_[s].ident.opName;
                     elidedEntry.nodesBefore = nodesAtCaptureStart;
                     elidedEntry.nodesAfter = nodesAtCaptureStart;
                     elidedEntry.nodesContributed = 0;
                     elidedEntry.kernels = 0;
                     elidedEntry.outputCoverage.assign(
                         static_cast<size_t>(std::max(1, slots_[s].wiring.numOutputs)),
                         ::sd::cuda::CaptureOutputCoverage::STABLE_METADATA);
                     mergedNativeHandle->recordAuditEntry(std::move(elidedEntry));
                     continue;
                   }
                   mergedNativeHandle->recordSlotAudit(s, slots_[s].ident.opName,
                                                       nodesAtCaptureStart, nodesNow);
                 }
                 nodesAtCaptureStart = nodesNow;
               }

             // Check if next unit is a capture-safe gap — if so, keep capture active
             bool keepCaptureOpen = false;
             if (captureStatus == Status::OK && unitIdx + 1 < sched.units.size()) {
               auto& nextUnit = sched.units[unitIdx + 1];
               if (nextUnit.kind == REPLAY_UNIT_GAP && !liveGapUnits[unitIdx + 1]) {
                 // Next gap can be captured — don't end capture yet
                 keepCaptureOpen = true;
               }
               // If next unit is another island with no gap between, extend too
               if (nextUnit.kind == REPLAY_UNIT_TRITON_ISLAND) {
                 keepCaptureOpen = true;
               }
             }
             if (captureStatus == Status::OK && keepCaptureOpen) {
               // Keep capture active — tl_graphExecutionActive stays true
               // tl_islandSlotMin/Max will be updated when the next island is processed
               DSP_DIAG(EXECUTE, "MERGED_CAPTURE: island %d — keeping capture open for next unit",
                        islandIdx);
               continue;
             }

              // Either capture failed or this is the last unit / next gap is unsafe → end capture
              DSP_DIAG(EXECUTE, "MERGED_CAPTURE_END_MIDLOOP: island=%d group=%d [%d-%d] "
                       "captureStatus=%s (%d) keepCaptureOpen=%d — ending merged capture",
                       islandIdx, mergedGroupId, mergedStartSlot, mergedEndSlot,
                       statusName_gpu(captureStatus), static_cast<int>(captureStatus),
                       (int)keepCaptureOpen);
             mergedCapGuard.deactivate();
             exitMergedCaptureTls("midloop_end");

             if (captureStatus != Status::OK) {
               DSP_DIAG(COMPILE,
                        "COMPOSITE_CAPTURE_FAIL: island captureStatus=%s (%d) at group=%d [%d-%d]",
                        statusName_gpu(captureStatus), static_cast<int>(captureStatus),
                        mergedGroupId, mergedStartSlot, mergedEndSlot);
               if (mergedNativeHandle->isCapturing()) {
                 mergedNativeHandle->endCapture(ctx.cudaStr);
               }
               // Sweep the stream: handle state may be stale while the CUDA
               // stream is still capturing (OOM paths reset the handle only).
               terminateActiveStreamCapture(ctx.cudaStr, "island_fail");
               allIslandsOk = false;
               const char* backendError =
                   LaunchContext::defaultContext()->errorReference()->errorMessage();
               const std::string islandContext =
                   " [island=" + std::to_string(islandIdx) + " group=" +
                   std::to_string(mergedGroupId) + " range=" +
                   std::to_string(mergedStartSlot) + "-" +
                   std::to_string(mergedEndSlot) + " status=" +
                   statusName_gpu(captureStatus) + " (" +
                   std::to_string(static_cast<int>(captureStatus)) + ")]";
               setCompositeCaptureFailureDetail(
                   (backendError != nullptr && backendError[0] != '\0')
                       ? std::string(backendError) + islandContext
                       : std::string("Triton island returned without backend detail") +
                             islandContext);
               // Backend-returned native failures carry their own message. When the
               // message records a CUDA allocation refusal (out of memory), this island
               // failed from capacity exactly like a headroom refusal or an instantiate
               // OOM: entering OOM_RETRY lets the capacity-recovery path split the work
               // instead of permanently failing a healthy capture stream. Non-OOM backend
               // errors (capture-invalidating ops, bad inputs) stay fatal by design.
               if (backendError != nullptr &&
                   std::string(backendError).find("out of memory") != std::string::npos) {
                 captureHeadroomLimited = true;
               }
               releaseMergedHandle("island_fail");
               break;
             }

             // End merged capture, instantiate, and store for scheduled replay
             bool endOk = mergedNativeHandle->endCapture(ctx.cudaStr);
             size_t nodeCount = endOk ? mergedNativeHandle->getNumNodes() : 0;
             DSP_DIAG(EXECUTE, "MERGED_CAPTURE_END: group=%d [%d-%d] endCapture=%d nodes=%zu",
                      mergedGroupId, mergedStartSlot, mergedEndSlot, endOk ? 1 : 0, nodeCount);
             // D4: every successful merged endCapture (re)opens/extends the seal window.
             if (endOk) watchSealCandidates(seg, effectiveExternalsForCapture, numExt, sealWindow);

             if (endOk && nodeCount > 0) {
               if (!instantiateAndStoreMergedCapture("MERGED_CAPTURE", mergedNativeHandle,
                       mergedHandle, sched, mergedGroupId, mergedStartSlot, mergedEndSlot,
                       nodeCount, seg.exec.peakWarmupAllocationBytes,
                       &captureHeadroomLimited, ctx.cudaStr, ctx.backend)) {
                 DSP_DIAG(COMPILE, "COMPOSITE_CAPTURE_FAIL: instantiateAndStore FAILED group=%d [%d-%d] nodes=%zu",
                          mergedGroupId, mergedStartSlot, mergedEndSlot, nodeCount);
                 allIslandsOk = false;
                 setCompositeCaptureFailureDetail(
                     "merged group=" + std::to_string(mergedGroupId) + " [" +
                     std::to_string(mergedStartSlot) + "-" + std::to_string(mergedEndSlot) +
                     "] failed graph instantiation after island finalize");
               }
             } else {
               DSP_DIAG(COMPILE, "COMPOSITE_CAPTURE_FAIL: endCapture=%d nodeCount=%zu group=%d [%d-%d]",
                        endOk ? 1 : 0, nodeCount, mergedGroupId, mergedStartSlot, mergedEndSlot);
               allIslandsOk = false;
               setCompositeCaptureFailureDetail(
                   "merged group=" + std::to_string(mergedGroupId) + " [" +
                   std::to_string(mergedStartSlot) + "-" + std::to_string(mergedEndSlot) +
                   "] island finalize endCapture=" + std::to_string(endOk ? 1 : 0) +
                   " nodes=" + std::to_string(nodeCount));
             }

             exitMergedCaptureTls("post_validate");
             releaseMergedHandle("post_validate");
           }
         }  // end for each unit

         // If capture still active at end of schedule, finalize it
          if (captureActive) {
            DSP_DIAG(EXECUTE, "MERGED_CAPTURE_TAIL_FINALIZE: group=%d [%d-%d] — "
                     "tl_graphExecutionActive=%d tl_mergedCaptureActive=%d "
                     "tl_cublasWorkspacePtr=%p/%zu tl_captureWorkspace=%p/%zu",
                     mergedGroupId, mergedStartSlot, mergedEndSlot,
                     (int)tl_graphExecutionActive, (int)tl_mergedCaptureActive,
                     (void*)tl_cublasWorkspacePtr, tl_cublasWorkspaceSize,
                     (void*)tl_captureWorkspace, tl_captureWorkspaceSize);
           mergedCapGuard.deactivate();
           exitMergedCaptureTls("tail_finalize");

           bool endOk = mergedNativeHandle->endCapture(ctx.cudaStr);
           size_t nodeCount = endOk ? mergedNativeHandle->getNumNodes() : 0;
           DSP_DIAG(EXECUTE, "MERGED_CAPTURE_END_TAIL: group=%d [%d-%d] endCapture=%d nodes=%zu",
                    mergedGroupId, mergedStartSlot, mergedEndSlot, endOk ? 1 : 0, nodeCount);
           // D4: every successful merged endCapture (re)opens/extends the seal window.
           if (endOk) watchSealCandidates(seg, effectiveExternalsForCapture, numExt, sealWindow);

           if (endOk && nodeCount > 0) {
             if (!instantiateAndStoreMergedCapture("MERGED_CAPTURE_TAIL", mergedNativeHandle,
                     mergedHandle, sched, mergedGroupId, mergedStartSlot, mergedEndSlot,
                     nodeCount, seg.exec.peakWarmupAllocationBytes,
                     &captureHeadroomLimited, ctx.cudaStr, ctx.backend)) {
               allIslandsOk = false;
               setCompositeCaptureFailureDetail(
                   "tail merged group=" + std::to_string(mergedGroupId) + " [" +
                   std::to_string(mergedStartSlot) + "-" + std::to_string(mergedEndSlot) +
                   "] failed graph instantiation");
             }
           } else {
             allIslandsOk = false;
             setCompositeCaptureFailureDetail(
                 "tail merged group=" + std::to_string(mergedGroupId) + " [" +
                 std::to_string(mergedStartSlot) + "-" + std::to_string(mergedEndSlot) +
                 "] endCapture=" + std::to_string(endOk ? 1 : 0) +
                 " nodes=" + std::to_string(nodeCount));
           }
           releaseMergedHandle("tail_finalize");
         }

         if (allIslandsOk) {
           // All merged groups captured successfully, or a live-gap-only
           // schedule completed in order without creating a CUDA graph.
           // seg.exec.replayHandle is already created above (the sentinel).
           // Merged replay uses mergedReplayHandles indexed by mergedGroupId;
           // live-gap-only replay requires no native handles.

           // Record the cast-cache high-water mark.  During capture, merged
           // gap matmuls consumed this segment scope's A/B cast slots.  Those
           // slots contain device pointers baked into the merged CUDA graphs.
           // At replay time, unmerged gap matmuls must NOT reuse those slots —
           // they must start from the high-water mark instead of 0.
           {
             auto [hwmA, hwmB] = MmulHelper::getCastCacheHighWaterMark();
             sched.mergedCastHwmA = hwmA;
             sched.mergedCastHwmB = hwmB;
             DSP_DIAG(EXECUTE,
                      "MERGED_CAPTURE_COMPLETE: cast-cache HWM A=%zu B=%zu — "
                      "unmerged gap matmuls will start at these indices during replay",
                      hwmA, hwmB);
           }

           status = Status::OK;
           usedTritonGraphCapture = true;
           didCompositeCapture = true;
           snapshotExternalAddrs(seg, externalArrays, numExt);
           seg.exec.replayUnitCount = static_cast<int>(sched.units.size());
            // Guard: only seal a segment that actually reached BUILDING:CAPTURING.
            // Three cases:
            //   - needsCapture() (CAPTURING): a real capture completed → markCaptured → SEALED.
            //   - isSealed(): plan cache returned a previously captured+sealed segment;
            //     re-capturing updates handles but must NOT re-fire the lifecycle transition.
            //   - else (WARMUP/COMPILING): the segment was invalidated/reset and never
            //     reached CAPTURING → must NOT be sealed (see below).
            // Use ctx.segInputAddrKey: variable inputs are skipped in computeSegmentInputAddrKey,
            // so the key is identical whether computed against raw or staged externals.
            const LongType capturedCreateValueKey =
                computeCreateOpValueKey(seg, effectiveExternalsForCapture, numExt);
            if (seg.exec.segPhase.needsCapture()) {
              // Record baked device-managed addresses against the exact
              // externals table this capture used (staged or raw per input),
              // before markCaptured seals the graph.
              recordManagedExtBakedAddrsForCapture(seg, effectiveExternalsForCapture,
                                                   numExt);
              // Pin every device address this capture baked in (weights /
              // intermediates / outputs) so no later close()/rebind/pool-reuse
              // can hand a baked block to another plan between replays. The
              // raw-CUDA capture path pins at seal (cudagraph.cu); the Triton
              // path previously only RECORDED baked addresses without pinning,
              // letting the pool recycle those blocks to concurrent plans —
              // observed as 32 REBOUND drifts + stale reads on the nested MTP
              // predictor (Qwen3.6 K=1).
              // D4 seal window, pre-pin: no baked address may have been released since a merged endCapture.
              // Teardown order: flavor unwind (captureScope) first, then failSealWindow (markFailed + throw).
              if (!checkSealWindow(seg, sealWindow, "pre_pin", sealDetail)) {
                captureScope.abort();
#if HAVE_TRITON
                tritonOrderedRangeGuard.active = false;
                TritonGraphBackend::clearOrderedRangeExecutor();
#endif
                failSealWindow(seg, sealDetail);
                return Status::KERNEL_FAILURE;
              }
              pinSegmentGraphBakedSlots(seg, effectiveExternalsForCapture, numExt,
                                        /*pinOwnedOutputs=*/true);
              // Post-pin: catches a release that raced the pin loop; the pins just taken are undone by
              // the abort's cleanupSegmentForRebuild (flushes graphPinnedAddrs_).
              if (!checkSealWindow(seg, sealWindow, "post_pin", sealDetail)) {
                captureScope.abort();
#if HAVE_TRITON
                tritonOrderedRangeGuard.active = false;
                TritonGraphBackend::clearOrderedRangeExecutor();
#endif
                failSealWindow(seg, sealDetail);
                return Status::KERNEL_FAILURE;
              }
              SegmentLifecycle::markCaptured(seg.exec, ctx.segInputAddrKey, capturedCreateValueKey,
                  dspObservedSlotAddrHash(slots_, numSlots_, outputSlots_, seg.def.startSlot,
                             seg.def.endSlot, totalOutputSlots_),
                  ctx.backendName);
              seg.resolvedDispatchFingerprint =
                  sd::config::DispatchEpoch::getInstance().fingerprint();
              seg.resolvedExecutionMode = graphExecutionMode_;
              sealWindow.close();
            } else if (seg.exec.segPhase.isSealed()) {
              // Already sealed — just update the replay keys without lifecycle transition.
              seg.exec.sealCapture(ctx.segInputAddrKey, capturedCreateValueKey,
                  dspObservedSlotAddrHash(slots_, numSlots_, outputSlots_, seg.def.startSlot,
                             seg.def.endSlot, totalOutputSlots_),
                  ctx.backendName, false);
              seg.resolvedDispatchFingerprint =
                  sd::config::DispatchEpoch::getInstance().fingerprint();
              seg.resolvedExecutionMode = graphExecutionMode_;
              DSP_DIAG(EXECUTE, "COMPOSITE_CAPTURE: seg[%d-%d] already SEALED — updated replay keys without lifecycle transition",
                       seg.def.startSlot, seg.def.endSlot);
            } else {
              // BUILDING:WARMUP / BUILDING:COMPILING — the segment was reset/invalidated
              // (e.g. markCaptureErrorRetry on a capture failure) and never reached
              // CAPTURING. The previous guard `!isSealed()` is TRUE here, so it called
              // markCaptured → seal(), marking an UNCAPTURED segment SEALED; replay then
              // read stale capture-time data and the decode froze on one token (regression
              // from df8cee5d5f). Skip the seal so the segment re-warms → compiles →
              // captures on the next execution instead of sealing an empty graph.
              DSP_DIAG(EXECUTE, "COMPOSITE_CAPTURE_SEAL_GUARD: seg[%d-%d] in %s (not CAPTURING) "
                       "— skip seal, re-capture next exec",
                       seg.def.startSlot, seg.def.endSlot, seg.exec.segPhase.displayName());
            }
            if (seg.exec.segPhase.isSealed()) {
              seg.exec.cachedShapeKey = ctx.segShapeKey;
            }
            // Force arg-table refresh on the very first post-capture replay.
            // markCaptured() does NOT call markArgsCurrent(), so capturedArgGeneration
            // still equals argTableGeneration from the most-recent warmup execution.
            // When a new plan instance re-uses the same CompiledKernel singleton,
            // its cachedArgTableHostPinned may hold staging-buffer addresses from the
            // previous plan.  bumpArgGeneration() makes needsArgRefresh()=true,
            // guaranteeing refreshArgTablesForReplay() runs with this plan's own
            // effectiveExternals before the first CUDA graph launch.
            seg.exec.bumpArgGeneration();

            // Structured trace: record successful composite capture.
           DSP_TRACE_GRAPH_CAPTURED(trace_, static_cast<int8_t>(ctx.segIdx),
                                    static_cast<uint32_t>(executeCount_),
                                    seg.def.startSlot, seg.def.endSlot,
                                    static_cast<uint64_t>(sched.units.size()));

           int mergedGroupCount = static_cast<int>(sched.mergedReplayHandles.size());
           int unmergedUnitCount = 0;
           for (auto& u : sched.units) {
             if (u.mergedGroupId < 0) unmergedUnitCount++;
           }
           DSP_DIAG(EXECUTE, "MERGED_CAPTURE_COMPLETE: seg[%d-%d] %d merged groups, %d unmerged units, "
                    "%d total units",
                    seg.def.startSlot, seg.def.endSlot, mergedGroupCount, unmergedUnitCount,
                    static_cast<int>(sched.units.size()));

           // Diagnostic: check final output after composite capture
           dumpSegFinalArgmax(seg, outputSlots_, totalOutputSlots_, numSlots_, slots_,
                              ctx.cudaStr, "POST_COMPOSITE_CAPTURE_ARGMAX", seg.exec.executionCount);

           // No actuality reset needed — writeSpecial() is no longer called during
           // capture, so external input actuality flags remain in their natural bi-actual
           // state (isPrimaryActual()=true AND isSpecialActual()=true via readSpecial).
           DSP_DIAG(MEMORY, "MERGED_CAPTURE: no actuality reset needed — writeSpecial not called");

           // ── Post-merge slot dispatch reconciliation ────────────────
           // Slot-level dispatch tables (batchedGemmGroups_, slotToBatchedGemmGroup_)
           // are built before merging and can span units that are now in different
           // merged groups. Reconcile them with the final merge state so merged
           // slots aren't dispatched twice and unmerged slots aren't orphaned.
           reconcileSlotDispatchAfterMerge(sched);

           // ── Pre-compute per-merged-group slot ranges ─────────────────
           // Build [minSlot, maxSlot] for each merged group so the replay loop
           // can dirty-mark + tickWriteDevice in a single O(range) pass per
           // leader instead of scanning all units to find matching groups.
           {
             int numMergedGroups = static_cast<int>(sched.mergedReplayHandles.size());
             sched.mergedGroupSlotRanges.resize(numMergedGroups, {INT_MAX, INT_MIN});
             for (const auto& u : sched.units) {
               if (u.mergedGroupId >= 0 && u.mergedGroupId < numMergedGroups) {
                 auto& range = sched.mergedGroupSlotRanges[u.mergedGroupId];
                 if (u.startSlot < range.minSlot) range.minSlot = u.startSlot;
                 if (u.endSlot > range.maxSlot) range.maxSlot = u.endSlot;
               }
             }
           }

           // ── Cleanup after successful merged capture ───────────────────
           // Captured host ptrs: merged graphs may contain H2D memcpy nodes whose
           // source addresses point into the pinned host workspace. Move ownership
           // to the first merged handle so pinned memory persists for graph lifetime.
           if (!tl_capturedHostPtrs.empty() && !sched.mergedReplayHandles.empty() &&
               sched.mergedReplayHandles[0] != nullptr) {
             while (!tl_capturedHostPtrs.empty()) {
               auto* ptr = tl_capturedHostPtrs.back();
               DSP_DIAG(EXECUTE, "MERGED_CAPTURE: pinned host ws=%p ownership -> mergedGroup[0]", ptr);
               sched.mergedReplayHandles[0]->addCapturedHostPtr(ptr);
               // Consume each accepted pointer now. A later vector publication
               // failure must not let TLS cleanup free it a second time.
               tl_capturedHostPtrs.pop_back();
             }
             DSP_DIAG(EXECUTE, "MERGED_CAPTURE: preserved %zu pinned host ptrs on mergedGroup[0]",
                      sched.mergedReplayHandles[0]->getCapturedHostPtrs().size());
           }
           while (!tl_capturedModules.empty()) {
             auto* mod = tl_capturedModules.back();
             bool hasOwner = false;
           // Fault injection (site "no_owner"): the module is still in TLS and no owner has
           // taken a ref, the state of the no-owner throw below.
           injectCompositeRegionFault("no_owner");
             // TLS spans all merged groups. Each live graph must retain the
             // complete baked module/resource set, not borrow handle 0's ref:
             // group teardown/partial capture failure may retire it first.
             for (auto& owner : sched.mergedReplayHandles) {
               if (owner == nullptr) continue;
               modreg::retainForHandle(mod);
               try {
                 owner->addCapturedModule(mod);
               } catch (...) {
                 // The original TLS retain still owns this module, including
                 // when a prior group already accepted its additional ref.
                 modreg::releaseFromHandle(mod);
                 throw;
               }
               hasOwner = true;
               // Fault injection (site "mid_loop"): one owner holds its ref, the module is
               // still in TLS and the remaining owners have none.
               injectCompositeRegionFault("mid_loop");
             }
             if (!hasOwner) THROW_EXCEPTION("Captured modules have no merged replay handle owner");
             modreg::releaseFromHandle(mod);  // replace TLS's ref with graph-owned refs
             tl_capturedModules.pop_back();
           }
           // A live-gap-only schedule never starts CUDA capture, so no replay
           // handle can own the pinned capture workspace. Free any non-arena
           // host ptrs immediately; commit the plan host arena slice only when
           // at least one unit was actually captured.
           if (hasCapturedUnits && tl_captureHostWorkspace != nullptr) {
             dsp_host_arena::commitPlanCaptureHostSlice(
                 this, tl_captureHostWorkspace, tl_captureHostWorkspaceOffset);
           }
           captureScope.commit(!hasCapturedUnits);
           restoreSlotStates(slots_, seg.def.startSlot, seg.def.endSlot, savedSlotPhasesTriton);

           // Deliver this invocation only after capture metadata, cast-cache HWM,
           // dispatch reconciliation and TLS cleanup are complete. Individual merged
           // handles have not launched: replay the whole schedule exactly once so
           // native gaps consume their captured producers before buffer reuse.
           if (hasCapturedUnits) {
             restoreLiveInsForDelivery("composite_replay");
             status = compositeReplay(seg, sched, externalArrays, numExt, stream);
             if (status != Status::OK) return status;
           }

           // Captured schedules already apply FORCE_RECAPTURE in compositeReplay.
           // Live-gap-only schedules executed above and need the same invalidation.
           if (!hasCapturedUnits && Environment::getInstance().tritonForceRecapture()) {
             SegmentLifecycle::invalidateForRebuild(this, seg, "force_recapture_post_composite_capture");
             markBatchD2DInvalidated(seg, "force_recapture_post_composite_capture");
             DSP_DIAG(EXECUTE, "FORCE_RECAPTURE: invalidated after COMPOSITE capture+launch execCount=%d",
                      seg.exec.executionCount);
           }
         } else {
           // Partial failure — log which unit failed and why (COMPILE category
           // is always enabled for graph-capture configs, unlike EXECUTE).
           DSP_DIAG(COMPILE, "COMPOSITE_CAPTURE_FAILED_DETAIL: seg[%d-%d] allIslandsOk=false "
                    "units=%d mergedHandles=%d — scanning for first failure...",
                    seg.def.startSlot, seg.def.endSlot,
                    (int)sched.units.size(), (int)sched.mergedReplayHandles.size());
           for (size_t ui = 0; ui < sched.units.size(); ui++) {
             auto& u = sched.units[ui];
             DSP_DIAG(COMPILE, "  unit[%d] kind=%d [%d-%d] mergedGroupId=%d isMergedLeader=%d",
                      (int)ui, (int)u.kind, u.startSlot, u.endSlot, u.mergedGroupId,
                      u.isMergedLeader ? 1 : 0);
           }
           // The merged handles captured so far are retired by abortCapture below, before its TLS cleanup.
           size_t numCapturedIslands = sched.mergedReplayHandles.size();
           // Composite capture failed. Check if memory pressure is the cause —
           // concurrent captures can exhaust GPU memory, causing cudaMallocAsync
           // to fail during capture, which poisons the capture stream (error 901).
           // In that case, defer and retry rather than permanently failing.
           captureScope.abort(true /* preserveCompiledBackend */);
           tritonOrderedRangeGuard.active = false;
           TritonGraphBackend::clearOrderedRangeExecutor();

           // ── Device health check after capture abort ──────────────────
           // If error 700 (illegal memory access) already corrupted the device,
           // we must NOT fall through to slot-by-slot — it would SIGSEGV.
           // Sync the stream to surface any pending async errors, then check.
           {
             noteHostWait();
             cudaError_t syncErr = cudaStreamSynchronize(ctx.cudaStr);
             cudaError_t stickyErr = cudaGetLastError();
             if (syncErr == cudaErrorIllegalAddress || stickyErr == cudaErrorIllegalAddress) {
               DSP_DIAG_SEG(MEMORY, seg.def.startSlot,
                            "COMPOSITE_CAPTURE ABORT: device in error 700 state "
                            "(syncErr=%d stickyErr=%d). Cannot fall through to slot-by-slot.",
                            (int)syncErr, (int)stickyErr);
               SegmentLifecycle::markFailed(seg.exec, "device_error_700_after_capture_abort",
                                           seg.def.startSlot, seg.def.endSlot);
               DSP_THROW_SEG(EXECUTE, seg.def.startSlot,
                             "COMPOSITE_CAPTURE_DEVICE_ERROR: seg[%d-%d] device in unrecoverable "
                             "error 700 state after capture abort. GPU memory exhausted during "
                             "composite capture of %zu islands.",
                             seg.def.startSlot, seg.def.endSlot, numCapturedIslands);
             }
           }

           size_t gpuFreeAtFail = 0, gpuTotalAtFail = 0;
           cudaMemGetInfo(&gpuFreeAtFail, &gpuTotalAtFail);
           // Headroom refusal or an actual instantiation OOM may enter OOM_RETRY. A gap
           // capture invalidation (for example, an allocation performed by a view
           // wrapper constructor) is a deterministic capture-safety defect, not an
           // OOM. Misclassifying every capture error as OOM hid the failing slot and
           // silently ran the segment slot-by-slot with ample memory available.
           if (captureHeadroomLimited &&
               seg.exec.captureOomRetries < GraphSegment::maxOomRetries()) {
             // Retries remain: defer through the shared bookkeeping so this
             // composite capture is retried after GraphSegment::retryInterval()
             // executions, exactly like every other capture path (headroom
             // refusal, Triton monolithic OOM-retry below). There is no hazard
             // specific to retrying composite capture later: abortCapture()
             // above already fully reset the merged-group/capture state, and
             // the standard OOM-retry-deferred gate (seg.exec.captureOomRetries
             // > 0 && executionCount < captureRetryAfterExec, checked before
             // both composite and monolithic capture are attempted) already
             // prevents a premature re-attempt — the same mechanism that makes
             // retry safe for Triton monolithic capture. Setting retryAfter to
             // INT_MAX here unconditionally disabled retry even when the
             // budget allowed one, which is the actual defect: it is fixed by
             // routing through the shared helper like every other path.
             //
             // The outer condition above guarantees retries remain, so this
             // call always returns true here; the exhausted branch below is
             // still handled defensively, guarding against a budget-check edit
             // that could otherwise silently regress into running forever.
             char compositeDeferDetail[160];
             std::snprintf(compositeDeferDetail, sizeof(compositeDeferDetail),
                           "gpuFree=%zuMB warmupPeak=%zuMB",
                           gpuFreeAtFail / (1024 * 1024),
                           seg.exec.peakWarmupAllocationBytes / (1024 * 1024));
             if (!deferCudaGraphCaptureForHeadroom(seg, "COMPOSITE_CAPTURE_CAPACITY_GATE",
                                                   compositeDeferDetail)) {
               DSP_THROW_SEG(MEMORY, seg.def.startSlot,
                             "COMPOSITE_CAPTURE_OOM: seg[%d-%d] capture capacity retries "
                             "exhausted (%s, retries=%d/%d)",
                             seg.def.startSlot, seg.def.endSlot, compositeDeferDetail,
                             seg.exec.captureOomRetries, GraphSegment::maxOomRetries());
             }
             // Prevent fallthrough to monolithic capture — the segment state
             // was already cleaned up by abortCapture. Monolithic would try to
             // capture again with a stale replayHandle and fail.
             // abortCapture above has restored capture resources and slot state.
             // Recording preserved the completed warmup result: do not execute
             // stateful gaps a second time through the direct-dispatch path.
             seg.exec.executionCount++;
             return Status::OK;
           } else if (captureHeadroomLimited) {
             SegmentLifecycle::markFailed(
                 seg.exec, "composite_capture_capacity_retries_exhausted",
                 seg.def.startSlot, seg.def.endSlot);
             DSP_THROW_SEG(COMPILE, seg.def.startSlot,
                           "COMPOSITE_CAPTURE_OOM: seg[%d-%d] capture capacity retries exhausted "
                           "with gpuFree=%zuMB retries=%d. detail=%s",
                           seg.def.startSlot, seg.def.endSlot, gpuFreeAtFail / (1024*1024),
                           seg.exec.captureOomRetries,
                           compositeCaptureFailureDetail.empty()
                               ? "unspecified" : compositeCaptureFailureDetail.c_str());
           } else {
             SegmentLifecycle::markFailed(
                 seg.exec, "composite_capture_failed_non_oom",
                 seg.def.startSlot, seg.def.endSlot);
             DSP_THROW_SEG(COMPILE, seg.def.startSlot,
                           "COMPOSITE_CAPTURE_FAILED: seg[%d-%d] merged capture failed "
                           "with gpuFree=%zuMB and was not capacity-limited. detail=%s. Fix the "
                           "capture-invalidating operation; this is not an OOM and will "
                           "not fall back to slot-by-slot execution.",
                           seg.def.startSlot, seg.def.endSlot,
                           gpuFreeAtFail / (1024*1024),
                           compositeCaptureFailureDetail.empty()
                               ? "unspecified" : compositeCaptureFailureDetail.c_str());
           }
         }
         } // end else (compositeCaptureGuard.acquired())
       }
     }
#endif  // HAVE_TRITON

  if (!didCompositeCapture) {
    // ── MONOLITHIC CAPTURE (non-composite segments only) ──
    // Note: didCompositeCapture is false when:
    //   - HAVE_TRITON && SD_CUDA is not defined (no Triton composite path)
    //   - No island units existed in the composite schedule
    //   - Composite capture failed (guard deactivated before fall-through)

      // Null check: replayHandle could have been reset by an earlier path
      // (e.g., FORCE_RECAPTURE composite cleanup, stale-gap invalidation).
      if (!seg.exec.replayHandle) {
        DSP_DIAG(EXECUTE, "MONOLITHIC_CAPTURE_SKIP: seg[%d-%d] replayHandle is null — "
                          "was cleaned up by composite or invalidation path",
                 seg.def.startSlot, seg.def.endSlot);
        captureScope.commit(true);
        restoreSlotStates(slots_, seg.def.startSlot, seg.def.endSlot, savedSlotPhasesTriton);
        // NOTE: Do NOT clear orderedRangeExecutor_ here. The MONOLITHIC_CAPTURE_SKIP
        // path falls through to the direct exec path (line ~4184), which calls
        // ctx.backend->executeSegment(). That function needs the executor for gaps
        // between Triton sub-kernels. The RAII guard cleans up at function exit.
        // Fall through — usedTritonGraphCapture stays false → direct exec path.
      } else {

      auto* cudaReplay = static_cast<CudaGraphReplayHandle*>(seg.exec.replayHandle.get());
      // Raw pointer — no refcount increment, no risk of touching freed control block.
      auto* handle = cudaReplay->getNativeHandle();
      // Serialize capture per GPU — only one capture can be active per device at a time.
      DeviceCaptureGuard monolithicCaptureGuard(
          static_cast<PlanExecutionContext*>(activeExecutionContext()));
      // The capture lock is held from here when acquired: an exception unwinding this block
      // tears the capture down (captureScope) before the lock is released.
      CaptureTeardownForwarder monolithicTeardownForwarder(captureScope);
      if (!monolithicCaptureGuard.acquired()) {
        // Another thread is capturing — skip monolithic capture this iteration.
        // Falls through to direct slot-by-slot execution below.
        DSP_DIAG(COMPILE, "MONOLITHIC_CAPTURE_DEFER: seg[%d-%d] another thread capturing, will retry next exec",
                 seg.def.startSlot, seg.def.endSlot);
        captureScope.commit(true);
        restoreSlotStates(slots_, seg.def.startSlot, seg.def.endSlot, savedSlotPhasesTriton);
      } else {
      // Pinned host workspace for H2D source copies during capture. The capture
      // preamble already acquired an uncommitted slice from the plan's pinned
      // host arena into tl_captureHostWorkspace. If present, adopt it directly;
      // otherwise acquire a slice BEFORE beginCapture (cudaMallocHost is NOT
      // capture-safe). Slabs are owned by the plan's host arena (never pushed
      // onto tl_capturedHostPtrs) and committed only on capture success.
      void* monolithicCaptureHostWs = nullptr;
      size_t monolithicCaptureHostWsSize = 0;
      const bool adoptsPreambleHostWs = (tl_captureHostWorkspace != nullptr);
      if (adoptsPreambleHostWs) {
        monolithicCaptureHostWs = tl_captureHostWorkspace;
        monolithicCaptureHostWsSize = tl_captureHostWorkspaceSize;
      } else {
        auto hostWsErr = dsp_host_arena::acquirePlanCaptureHostSlice(
            this, TRITON_CAPTURE_HOST_WORKSPACE_SIZE,
            monolithicCaptureHostWs, monolithicCaptureHostWsSize);
        if (hostWsErr != cudaSuccess) {
          DebugHelper::clearExpectedCudaError(hostWsErr, "monolithic_capture: cudaMallocHost failed");
          monolithicCaptureHostWs = nullptr;
          monolithicCaptureHostWsSize = 0;
          DSP_DIAG(MEMORY, "MONOLITHIC: cudaMallocHost for capture host workspace failed (%zuMB) — "
                   "H2D copies during capture will use non-pinned buffers",
                   TRITON_CAPTURE_HOST_WORKSPACE_SIZE / (1024*1024));
        }
      }

      bool nativeOnlyCapture = ctx.nativeOnlyGraphCapture;
      const bool originallyNativeOnly = nativeOnlyCapture;  // track if we started as native-only
      bool captureOk = nativeOnlyCapture ||
                       handle->beginCapture(ctx.cudaStr, cudaStreamCaptureModeThreadLocal);
      if (captureOk) {
        CaptureLifecycleGuard capGuard;
        if (nativeOnlyCapture) {
          DSP_DIAG_SEG(EXECUTE, seg.def.startSlot,
                       "NATIVE_ONLY_CAPTURE: seg[%d-%d] has no Triton islands — "
                       "skipping empty Triton capture and capturing native ops directly",
                       seg.def.startSlot, seg.def.endSlot);
          // Activate capture lifecycle: sets tl_graphExecutionActive=true so that
          // PointersManager uses the persistent pinned host workspace for H2D copies.
          // Without this, gather/concat ops copy from temp stack buffers that are freed
          // after the op completes. The CUDA graph's H2D memcpy nodes bake the source
          // address — reading freed memory on replay causes error 700.
          capGuard.activate();
          tl_graphCaptureStream = static_cast<void*>(ctx.cudaStr);
        } else {
          DSP_DIAG_SEG(EXECUTE, seg.def.startSlot, "Triton graph capture started for seg[%d-%d] execCount=%d",
                       seg.def.startSlot, seg.def.endSlot, seg.exec.executionCount);
          capGuard.activate();
          tl_graphCaptureStream = static_cast<void*>(ctx.cudaStr);
        }

        // ── Set up capture workspace for monolithic path ─────────────────────
        // The composite capture path (line ~2891) sets these TLS variables so that
        // DataBuffer::allocateSpecial() and CudaMemoryPool::allocate() use the
        // pre-allocated capture workspace instead of cudaMallocAsync (which creates
        // MemAlloc graph nodes that corrupt the capture). The monolithic path was
        // missing this setup, causing CudaMemoryPool::allocate to throw
        // "called during CUDA graph capture but NO capture workspace is set".
        bindCaptureWorkspaceTls(seg.exec.replayHandle.get(), "monolithic_capture");
        if (adoptsPreambleHostWs) {
          // Only the pointer-table cache is per captured graph.
          clearCaptureReplicateCacheTls("monolithic_capture");
        } else {
          clearCaptureScopedCachesTls("monolithic_capture");
        }

        tl_captureHostWorkspace = monolithicCaptureHostWs;
        tl_captureHostWorkspaceSize = (monolithicCaptureHostWs != nullptr) ? monolithicCaptureHostWsSize : 0;
        tl_captureHostWorkspaceOffset = 0;

        // External inputs are already synced to device (syncToDevice before capture).
        // After syncToSpecial(), readSpecial() makes isSpecialActual()=true via
        // _readSpecial > _writePrimary. The capture-mode guard in DataBuffer::syncToSpecial
        // (if(isSpecialActual()) return;) prevents redundant H2D memcpy nodes.
        //
        // DO NOT call writeSpecial() here. It poisons isPrimaryActual()=false, causing
        // Java getFloat() to copy stale device zeros over valid host data across plans.
        // This was the root cause of the 20% VLM accuracy bug.
        //
        // Internal outputs keep their natural actuality state so nullify() records
        // memset nodes during capture for correct replay zeroing.
        DSP_DIAG(MEMORY, "capture: external inputs already device-actual via syncToDevice+readSpecial "
                         "(NO writeSpecial poisoning). Internal outputs NOT marked — nullify() records memset nodes");

        // Per-handle capture audit for fused monolithic backend execution. A graph
        // backend executes the entire range as one fused unit, so exact per-slot node
        // attribution is unavailable. Record the fused range's before/after node count
        // for every slot, matching the merged-island contract: nodesContributed>0 means
        // the captured fused range device-wrote that slot's outputs. Replay fixup must
        // never fall back to blanket actuality ticks for an audit-less handle.
        size_t monolithicAuditNodesBefore = 0;
        if (!nativeOnlyCapture) {
          handle->resetCaptureAudit();
          monolithicAuditNodesBefore = handle->getNumNodesDuringCapture(ctx.cudaStr);
          DSP_DIAG(EXECUTE, "Triton capture mid-check: %zu nodes recorded before executeSegment",
                   monolithicAuditNodesBefore);
        }

        // Snapshot all buffer addresses at capture entry — compare with replay to detect stale pointers
        {
          std::vector<void*> outAddrs, extAddrs;
          extractDeviceAddrs(outputSlots_, totalOutputSlots_, outAddrs);
          extractDeviceAddrs(externalArrays, numExt, extAddrs);
          DspDiagnostics::getInstance().clearAddressSnapshots();
          DSP_DIAG_SNAPSHOT_ADDRS("capture-entry", outAddrs.data(), totalOutputSlots_,
                                  extAddrs.data(), numExt);
        }

        auto captureStatus = nativeOnlyCapture
            ? Status::KERNEL_FAILURE
            : ctx.backend->executeSegment(
                  makeSegmentGraphBackendRequest(seg), seg, slots_,
                  effectiveExternalsForCapture, numExt, outputSlots_,
                  totalOutputSlots_, stream);

        if (!nativeOnlyCapture) {
          DSP_DIAG(EXECUTE,
                   "MONOLITHIC_CAPTURE: executeSegment returned status=%s (%d) for seg[%d-%d]",
                   statusName_gpu(captureStatus), static_cast<int>(captureStatus),
                   seg.def.startSlot, seg.def.endSlot);
          if (captureStatus == Status::OK) {
            size_t monolithicAuditNodesAfter =
                handle->getNumNodesDuringCapture(ctx.cudaStr);
            for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
              if (s < 0 || s >= numSlots_) continue;
              bool backendCapturedSlot = true;
#if HAVE_TRITON
              // Preserve explicit live-gap ownership: a compiled range may not claim
              // writes for a native unit it did not record. Handle validation rejects
              // an invalid monolithic mixed representation before its first launch.
              for (const auto& unit : seg.exec.compositeReplaySchedule.units) {
                if (unit.kind == REPLAY_UNIT_GAP &&
                    s >= unit.startSlot && s <= unit.endSlot) {
                  backendCapturedSlot = false;
                  break;
                }
              }
#endif
              const int auditOff = s - seg.def.startSlot;
              const bool isCaptureElidedMetadata =
                  auditOff >= 0 &&
                  static_cast<size_t>(auditOff) < seg.compilationAudit.size() &&
                  seg.compilationAudit[static_cast<size_t>(auditOff)].slotIndex == s &&
                  (seg.compilationAudit[static_cast<size_t>(auditOff)].reason ==
                       "capture-elided dead shape-metadata slot" ||
                   seg.compilationAudit[static_cast<size_t>(auditOff)].reason ==
                       "capture-elided frozen constant slot");
              if (isCaptureElidedMetadata) {
                ::sd::cuda::CaptureAuditEntry elidedEntry;
                elidedEntry.slotIndex = s;
                elidedEntry.opName = slots_[s].ident.opName;
                elidedEntry.nodesBefore = monolithicAuditNodesBefore;
                elidedEntry.nodesAfter = monolithicAuditNodesBefore;
                elidedEntry.nodesContributed = 0;
                elidedEntry.kernels = 0;
                elidedEntry.outputCoverage.assign(
                    static_cast<size_t>(std::max(1, slots_[s].wiring.numOutputs)),
                    ::sd::cuda::CaptureOutputCoverage::STABLE_METADATA);
                handle->recordAuditEntry(std::move(elidedEntry));
                continue;
              }
              handle->recordSlotAudit(s, slots_[s].ident.opName,
                                      monolithicAuditNodesBefore,
                                      backendCapturedSlot ? monolithicAuditNodesAfter : monolithicAuditNodesBefore);
            }
          }
        }

        // ── Zero-node detection: Triton backend returned OK but all ops were ──
        // gap-skipped during capture, producing 0 CUDA graph nodes. All-native
        // segments are selected BEFORE capture; an emitted capture reaching this
        // point must contain emitted work, not silently switch to a native owner.
        if (!nativeOnlyCapture && captureStatus == Status::OK) {
          size_t midNodes = 0;
          {
            cudaStreamCaptureStatus midStat = cudaStreamCaptureStatusNone;
            cudaGraph_t midGraph = nullptr;
            unsigned long long midId = 0;
            auto midErr = cudaStreamGetCaptureInfo_v2(ctx.cudaStr, &midStat, &midId, &midGraph, nullptr, nullptr);
            if (midErr == cudaSuccess && midGraph != nullptr) {
              cudaGraphGetNodes(midGraph, nullptr, &midNodes);
            }
          }
          // An empty capture is lost emitted work only when the segment HAS device
          // work. A segment whose every slot launches none (DspSlotWork.h, the rule the
          // slot executor skips by -- e.g. a shuffle of an empty input) records nothing
          // on any backend; it continues to endCapture, whose 0-node handling makes it a
          // zero-kernel segment exactly as the native-only capture path does.
          bool segmentHasDeviceWork = false;
          for (int s = seg.def.startSlot; s <= seg.def.endSlot && !segmentHasDeviceWork; s++) {
            const NativeSlot& slot = slots_[s];
            std::vector<NDArray*> slotOutputs;
            slotOutputs.reserve(static_cast<size_t>(std::max(0, slot.wiring.numOutputs)));
            for (int o = 0; o < slot.wiring.numOutputs; o++) {
              const int outIdx = slot.wiring.outputSlotIndices[o];
              slotOutputs.push_back(outIdx >= 0 && outIdx < totalOutputSlots_ ? outputSlots_[outIdx] : nullptr);
            }
            NDArray* primaryInput = slot.wiring.numInputs > 0
                ? resolveViewInput(slot.wiring.inputSourceIndices[0], externalArrays, numExt)
                : nullptr;
            segmentHasDeviceWork = !slotLaunchesNoDeviceWork(
                slot.isViewCapableOp(), slotOutputs.data(), static_cast<int>(slotOutputs.size()), primaryInput);
          }
          if (midNodes == 0 && segmentHasDeviceWork) {
            DSP_DIAG(EXECUTE, "MONOLITHIC_CAPTURE: executeSegment returned OK but 0 CUDA graph nodes "
                     "for emitted seg[%d-%d]; rejecting missing emitted work",
                     seg.def.startSlot, seg.def.endSlot);
            captureStatus = Status::KERNEL_FAILURE;
          } else if (midNodes == 0) {
            DSP_DIAG(EXECUTE, "MONOLITHIC_CAPTURE: emitted seg[%d-%d] recorded 0 nodes and launches no "
                     "device work (every slot's outputs are empty) — zero-kernel segment",
                     seg.def.startSlot, seg.def.endSlot);
          }
        }

        if (!originallyNativeOnly && captureStatus != Status::OK) {
          captureScope.abort();
#if HAVE_TRITON
          tritonOrderedRangeGuard.active = false;
          TritonGraphBackend::clearOrderedRangeExecutor();
#endif
          return setGpuBackendFailureDetail(
              seg, std::string(ctx.backendName) + " emitted capture failed or recorded no device work");
        }

        // ── NATIVE-ONLY GRAPH CAPTURE ─────────────────────────────────────────
        // A segment admitted as entirely native/gap captures GPU ops via executeSlot
        // with the gap stream redirected to the capture stream.  This records
        // cuBLAS matmuls, cuDNN attention, elementwise CUDA kernels, etc. into the
        // CUDA graph.  The same mechanism is used by merged gap capture in the
        // composite path above (tl_dspGapStream + SyncOverride + executeSlot).
        //
        // After successful capture, the monolithic replay path at
        // platformTryFrozenFastPath uses a single cudaGraphLaunch() per step
        // instead of hundreds of individual kernel launches via executeSlot().
        if (nativeOnlyCapture) {
          DSP_DIAG(EXECUTE, "NATIVE_ONLY_CAPTURE: seg[%d-%d] (%d slots) — no compiled Triton segment, "
                   "capturing native ops via executeSlot on capture stream",
                   seg.def.startSlot, seg.def.endSlot,
                   seg.def.endSlot - seg.def.startSlot + 1);

          // A monolithic graph replays every host decision made while it was
          // captured. Dispatch routes a segment holding a slot that must decide
          // on the host at each execution to the ordered composite path; reaching
          // here with one would replay its capture-time decision forever.
          for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
            if (!slots_[s].requiresLiveHostExecution()) continue;
            captureScope.abort();
#if HAVE_TRITON
            tritonOrderedRangeGuard.active = false;
            TritonGraphBackend::clearOrderedRangeExecutor();
#endif
            SegmentLifecycle::markFailed(seg.exec, "native_only_capture_live_host_slot",
                                         seg.def.startSlot, seg.def.endSlot);
            DSP_THROW_SEG(COMPILE, seg.def.startSlot,
                          "NATIVE_ONLY_CAPTURE: seg[%d-%d] slot %d (%s) must execute on the host "
                          "at every execution and cannot be baked into a monolithic graph",
                          seg.def.startSlot, seg.def.endSlot, s, slots_[s].ident.opName.c_str());
          }

          // ── Pre-capture: execute view/identity ops OUTSIDE capture scope ──
          // View-capable and identity ops (reshape, permute, squeeze, etc.)
          // only manipulate NDArray metadata (shape pointers, offsets, strides)
          // and never launch GPU kernels, so they record 0 graph nodes.  Their
          // view-install path (writeOutputSlot → DataBuffer swaps → potential
          // syncToSpecial) makes CUDA API calls that are NOT capture-safe and
          // will poison the capture stream (cudaStreamCaptureStatusInvalidated).
          //
          // Also execute value-shape CREATE ops (CONSTANT_GENERATION +
          // VALUE_DEPENDENT_SHAPE, e.g. range, create, lin_space) here.
          // Their inputs change every decode step (position IDs, sequence
          // lengths) so baking them into the CUDA graph causes
          // computeCreateOpValueKey to detect a mismatch → createValuesStable=false
          // → invalidateForRebuild every step → infinite capture-invalidate cycle
          // (replayCount stays at 1, plan never reaches REPLAYING state).
          // Running them live before each cudaGraphLaunch produces correct
          // per-step output values in the slot buffers that the graph reads.
          //
          // Execute both sets here before the fresh capture so downstream
          // compute ops see correct output slot pointers during capture.
          //
          // They run after the warmup and deliver this invocation's values for
          // the slots replay keeps live, so they start from the live-ins and the
          // generator state the warmup started from: a live generator draw
          // (randomuniform over a placeholder shape) takes the numbers the warmup
          // took, not the next ones. Replay runs these slots before the graph
          // launch, so the graph's own draws follow theirs; the validation
          // launch therefore restores only the live-in values (the generator
          // restore is one-shot and is consumed here).
          restoreLiveInsForDelivery("native_only_pre_capture");
          int viewPreExec = 0;
          int createOpPreExec = 0;
          for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
            if (slotHasOnlyTransparentAliasOutputs(
                    slots_[s], slotOwnership_, outputSlots_, effectiveExternalsForCapture,
                    numExt, totalOutputSlots_) &&
                slots_[s].wiring.numInputs >= 1) {
              auto viewStatus = executeSlot(s, effectiveExternalsForCapture, numExt, stream);
              if (viewStatus != Status::OK) {
                DSP_DIAG(EXECUTE,
                         "NATIVE_ONLY_CAPTURE: pre-capture view slot %d (%s) FAILED status=%s (%d)",
                         s, slots_[s].ident.opName.c_str(),
                         statusName_gpu(viewStatus), static_cast<int>(viewStatus));
                // Fail closed: this slot's output feeds captured compute nodes.
                // Capturing without it bakes stale/garbage state into every
                // replay (deterministic wrong values from the first post-capture
                // step). Surface the failure instead of capturing a known-bad
                // graph — the caller invalidates and retries next execution.
                captureStatus = viewStatus;
                break;
              }
              viewPreExec++;
            } else {
              // Value-shape create op: CONSTANT_GENERATION + VALUE_DEPENDENT_SHAPE
              const uint64_t slotTraits = slots_[s].opTraits();
              const bool isValueShapeCreate =
                  (slotTraits & sd::ops::OP_TRAIT_CONSTANT_GENERATION) != 0 &&
                  (slotTraits & sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE) != 0;
              if (isValueShapeCreate) {
                auto createStatus = executeSlot(s, effectiveExternalsForCapture, numExt, stream);
                if (createStatus != Status::OK) {
                  DSP_DIAG(EXECUTE,
                           "NATIVE_ONLY_CAPTURE: pre-capture create-op slot %d (%s) FAILED status=%s (%d)",
                           s, slots_[s].ident.opName.c_str(),
                           statusName_gpu(createStatus), static_cast<int>(createStatus));
                }
                createOpPreExec++;
              }
            }
          }
          if (viewPreExec > 0 || createOpPreExec > 0) {
            DSP_DIAG(EXECUTE, "NATIVE_ONLY_CAPTURE: pre-executed %d view/identity + %d value-shape-create slots outside capture scope",
                     viewPreExec, createOpPreExec);
          }

          // ── Start fresh capture for compute-only ops ──
          rewindCaptureWorkspaceTls("native_recapture");
          // Free host ptrs from the failed first capture before clearing
          for (void* hp : tl_capturedHostPtrs) {
            if (hp != nullptr) cudaFreeHost(hp);
          }
          clearCaptureScopedCachesTls("native_recapture");

          // Re-acquire uncommitted pinned host workspace slice from plan arena for re-capture
          {
            void* recaptureHostWs = nullptr;
            size_t recaptureHostWsSize = 0;
            auto hostWsErr = dsp_host_arena::acquirePlanCaptureHostSlice(
                this, TRITON_CAPTURE_HOST_WORKSPACE_SIZE, recaptureHostWs, recaptureHostWsSize);
            if (hostWsErr != cudaSuccess) {
              DebugHelper::clearExpectedCudaError(hostWsErr, "native_recapture: cudaMallocHost failed");
              recaptureHostWs = nullptr;
              recaptureHostWsSize = 0;
            }
            tl_captureHostWorkspace = recaptureHostWs;
            tl_captureHostWorkspaceSize = (recaptureHostWs != nullptr) ? recaptureHostWsSize : 0;
            tl_captureHostWorkspaceOffset = 0;
          }

          int slotsExecuted = 0;
          int frozenSkipped = 0;
          int viewSkipped = 0;
          int createOpSkipped = 0;
          std::vector<int> excludedViewSlots;
          bool nativeRecaptureOk = handle->beginCapture(ctx.cudaStr, cudaStreamCaptureModeThreadLocal);
          if (!nativeRecaptureOk) {
            DSP_DIAG(EXECUTE, "NATIVE_ONLY_CAPTURE: beginCapture for native re-capture FAILED");
            captureStatus = Status::KERNEL_FAILURE;
          } else {
            capGuard.activate();
            tl_graphCaptureStream = static_cast<void*>(ctx.cudaStr);
            // Per-handle capture audit: record which slots actually
            // contribute nodes to THIS graph so postGraphReplayFixup ticks
            // device-actuality only for graph-written slots and re-executes
            // captured-but-host-only ones. Without this, JIT/native-only
            // captures replayed with an empty audit → blanket ticks on
            // never-written buffers → uninitialized D2H reads.
            handle->resetCaptureAudit();

          // Exception-safe gap-stream routing during native-only capture slots.
          ScopedGapStreamOverride gapStreamOverride(ctx.cudaStr);

          captureStatus = Status::OK;
          {
            SyncOverride capSync(*this, "native_only_capture");
            size_t runningNativeNodes = handle->getNumNodesDuringCapture(ctx.cudaStr);
            for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
              if (slots_[s].frozenConstantSlot()) {
                bool allOutputsPopulated = true;
                for (int o = 0; o < slots_[s].wiring.numOutputs; o++) {
                  int si = slots_[s].wiring.outputSlotIndices[o];
                  if (si >= 0 && si < totalOutputSlots_ && outputSlots_[si] == nullptr) {
                    allOutputsPopulated = false;
                    break;
                  }
                }
                if (allOutputsPopulated) {
                  handle->recordAuditEntry(buildSlotCaptureAudit(
                      s, runningNativeNodes, runningNativeNodes, effectiveExternalsForCapture, numExt, handle->getCaptureAudit()));
                  frozenSkipped++;
                  continue;
                }
              }
              // Skip view/identity ops — already executed pre-capture above.
              // These ops produce 0 GPU graph nodes and their view-install path
              // poisons CUDA graph capture.
              if (slotHasOnlyTransparentAliasOutputs(
                      slots_[s], slotOwnership_, outputSlots_, effectiveExternalsForCapture,
                      numExt, totalOutputSlots_) &&
                  slots_[s].wiring.numInputs >= 1) {
                viewSkipped++;
                // Record the slot so monolithic replay executes it LIVE before
                // cudaGraphLaunch (same contract as createOpsExcludedFromGraph).
                // The captured graph reads this slot's output buffer through
                // baked-in node arguments but never writes it. A materializing
                // view slot (reshape of a non-contiguous permute) whose output
                // buffer was recycled from an in-graph producer's output would
                // otherwise replay stale/clobbered values indefinitely.
                handle->recordAuditEntry(buildSlotCaptureAudit(
                    s, runningNativeNodes, runningNativeNodes, effectiveExternalsForCapture, numExt, handle->getCaptureAudit()));
                excludedViewSlots.push_back(s);
                continue;
              }
              // Skip value-shape create ops — already executed pre-capture above.
              // These ops (range, create, lin_space) have inputs that change every
              // decode step (position IDs, step count).  Baking them into the CUDA
              // graph freezes their outputs to capture-time values.  Excluding them
              // allows correct per-step values and eliminates the
              // createValuesStable=false → invalidateForRebuild infinite cycle.
              {
                const uint64_t slotTraits = slots_[s].opTraits();
                if ((slotTraits & sd::ops::OP_TRAIT_CONSTANT_GENERATION) != 0 &&
                    (slotTraits & sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE) != 0) {
                  createOpSkipped++;
                  continue;
                }
              }
              const size_t auditNodesBefore = runningNativeNodes;
              auto slotStatus = executeSlot(s, effectiveExternalsForCapture, numExt, stream);
              slotsExecuted++;
              if (slotStatus != Status::OK) {
                DSP_DIAG(EXECUTE,
                         "NATIVE_ONLY_CAPTURE: slot %d (%s) FAILED status=%s (%d) after %d slots",
                         s, slots_[s].ident.opName.c_str(), statusName_gpu(slotStatus),
                         static_cast<int>(slotStatus), slotsExecuted);
                captureStatus = slotStatus;
                break;
              }
              size_t auditNodesAfter = auditNodesBefore;
              if (probeCaptureAndGetNodes(ctx.cudaStr, s, "AFTER_NATIVE_SLOT",
                                          slots_[s].ident.opName.c_str(), &auditNodesAfter)) {
                captureStatus = Status::KERNEL_FAILURE;
                break;
              }
              runningNativeNodes = auditNodesAfter;
              // Per-slot audit entry: exact node-type breakdown is populated in a single
              // O(N) pass after the loop via finalizeAuditNodeTypesDuringCapture (avoids
              // O(N^2) per-slot cudaGraphGetNodes full-graph copies during capture).
              {
                auto entry = buildSlotCaptureAudit(
                    s, auditNodesBefore, auditNodesAfter,
                    effectiveExternalsForCapture, numExt, handle->getCaptureAudit());
                handle->recordAuditEntry(std::move(entry));
              }
            }
          }
          if (frozenSkipped > 0 || viewSkipped > 0 || createOpSkipped > 0) {
            DSP_DIAG(EXECUTE, "NATIVE_ONLY_CAPTURE: skipped %d frozen constant + %d view/identity + %d value-shape-create slots (of %d total)",
                     frozenSkipped, viewSkipped, createOpSkipped, seg.def.endSlot - seg.def.startSlot + 1);
          }
          // Record that create ops were excluded from the graph so replay
          // knows to execute them live before cudaGraphLaunch.
          if (createOpSkipped > 0) {
            seg.exec.markCreateOpsExcludedFromGraph(true, "native_only_capture_live_create",
                                                    createOpSkipped);
            DSP_DIAG(EXECUTE, "NATIVE_ONLY_CAPTURE: %d create ops excluded — will execute live at each replay",
                     createOpSkipped);
          }
          // Record excluded view/identity slots so replay executes them live
          // before cudaGraphLaunch. Without this the captured graph replays
          // with whatever capture-time content those buffers hold — stale when
          // an in-graph producer rewrites the same recycled buffer each replay.
          if (!excludedViewSlots.empty()) {
            seg.exec.markViewSlotsExcludedFromGraph(std::move(excludedViewSlots),
                                                    "native_only_capture_live_views");
            DSP_DIAG(EXECUTE, "NATIVE_ONLY_CAPTURE: %zu view/identity slots excluded — "
                     "will execute live at each replay",
                     seg.exec.excludedViewSlotIndices.size());
          }
          } // end nativeRecaptureOk

          // Populate exact per-slot kernel/memcpy/memset counts in one O(N) graph scan.
          if (handle != nullptr) {
            handle->finalizeAuditNodeTypesDuringCapture(ctx.cudaStr);
          }

          // Check how many nodes are in the graph now
          size_t nativeNodes = 0;
          {
            cudaStreamCaptureStatus ncStat = cudaStreamCaptureStatusNone;
            cudaGraph_t ncGraph = nullptr;
            unsigned long long ncId = 0;
            auto ncErr = cudaStreamGetCaptureInfo_v2(ctx.cudaStr, &ncStat, &ncId, &ncGraph, nullptr, nullptr);
            if (ncErr == cudaSuccess && ncGraph != nullptr) {
              cudaGraphGetNodes(ncGraph, nullptr, &nativeNodes);
            }
          }

          DSP_DIAG(EXECUTE,
                   "NATIVE_ONLY_CAPTURE: seg[%d-%d] done — %d slots executed, %zu graph nodes, status=%s (%d)",
                   seg.def.startSlot, seg.def.endSlot, slotsExecuted, nativeNodes,
                   statusName_gpu(captureStatus), static_cast<int>(captureStatus));
        }

        // Snapshot addresses AFTER capture execution to detect pointer changes during capture
        {
          std::vector<void*> outAddrs, extAddrs;
          extractDeviceAddrs(outputSlots_, totalOutputSlots_, outAddrs);
          extractDeviceAddrs(externalArrays, numExt, extAddrs);
          DSP_DIAG_SNAPSHOT_ADDRS("capture-exit", outAddrs.data(), totalOutputSlots_,
                                  extAddrs.data(), numExt);
          int changed = DSP_DIAG_COMPARE_ADDRS("capture-entry", "capture-exit");
          if (changed > 0) {
            DSP_DIAG(EXECUTE, "WARNING: %d buffer addresses CHANGED during capture execution!", changed);
          }
        }

        // Diagnostic: capture workspace usage
        DSP_DIAG(MEMORY, "capture workspace used: %zu / %zu bytes (%.1f%%)",
                 tl_captureWorkspaceOffset, seg.exec.replayHandle->getWorkspaceBytes(),
                 seg.exec.replayHandle->getWorkspaceBytes() > 0 ? (100.0 * tl_captureWorkspaceOffset / seg.exec.replayHandle->getWorkspaceBytes()) : 0.0);
        // Check for CUDA errors generated during capture — these become invalid graph nodes.
        // Don't use cudaGetLastError (which clears) — peek first for diagnostics.
        {
          cudaError_t capPhaseErr = cudaPeekAtLastError();
          if (capPhaseErr != cudaSuccess) {
            DSP_DIAG(BACKEND, "WARNING - CUDA error during Triton capture phase: %s (%d)",
                     cudaGetErrorString(capPhaseErr), (int)capPhaseErr);
            // Clear it so endCapture can proceed (the graph may still be partially valid)
            DebugHelper::clearExpectedCudaError(capPhaseErr, "Triton capture phase: pending error before endCapture");
          }
        }

        // Query node count after execution to see how many ops were captured
        size_t postExecNodes = 0;
        {
          cudaStreamCaptureStatus capStat = cudaStreamCaptureStatusNone;
          cudaGraph_t capGraph = nullptr;
          unsigned long long capId = 0;
          auto capErr = cudaStreamGetCaptureInfo_v2(ctx.cudaStr, &capStat, &capId, &capGraph, nullptr, nullptr);
          if (capErr == cudaSuccess && capGraph != nullptr) {
            cudaGraphGetNodes(capGraph, nullptr, &postExecNodes);
          }
        }
        DSP_DIAG(EXECUTE,
                 "Triton capture post-exec: %zu nodes, captureStatus=%s (%d)",
                 postExecNodes, statusName_gpu(captureStatus),
                 static_cast<int>(captureStatus));

        bool endOk = false;
        if (captureStatus == Status::OK) {
          endOk = handle->endCapture(ctx.cudaStr);
        } else {
          DSP_DIAG(EXECUTE, "FATAL: Triton capture execution FAILED status=%s (%d) for seg[%d-%d]. "
                            "BLOCKING EXECUTION.",
                   statusName_gpu(captureStatus), static_cast<int>(captureStatus),
                   seg.def.startSlot, seg.def.endSlot);
          if (handle->isCapturing()) {
            handle->endCapture(ctx.cudaStr);
          }
        }

        DSP_DIAG(EXECUTE, "MONOLITHIC_CAPTURE: endCapture endOk=%d for seg[%d-%d]",
                 endOk ? 1 : 0, seg.def.startSlot, seg.def.endSlot);

        if (endOk) {
          size_t numGraphNodes = handle->getNumNodes();
          int segSize = seg.def.endSlot - seg.def.startSlot + 1;

          DSP_DIAG_SEG(COMPILE, seg.def.startSlot,
                       "GRAPH CAPTURE COMPLETE: seg[%d-%d] %zu nodes captured from %d slots (%.1f nodes/slot)",
                       seg.def.startSlot, seg.def.endSlot, numGraphNodes, segSize,
                       segSize > 0 ? (double)numGraphNodes / segSize : 0.0);
          DSP_DIAG(EXECUTE, "Triton capture endOk: graph has %zu nodes", numGraphNodes);

          // 0-node graphs mean every slot was a frozen constant (skipped during
          // capture). These segments should have been caught by allFrozenConstants
          // in buildSegments() and skipped before reaching capture. If we still end
          // up here, reject the capture — replaying a 0-node graph is a no-op that
          // wastes time and blocks real execution.
          if (numGraphNodes == 0) {
            DSP_DIAG_SEG(COMPILE, seg.def.startSlot,
                         "ZERO_NODE_REJECT: seg[%d-%d] captured 0 nodes from %d slots — "
                         "rejecting (will execute slot-by-slot, no re-capture)",
                         seg.def.startSlot, seg.def.endSlot, segSize);
            // Discard the 0-node graph and mark the segment so we don't re-attempt
            // capture every step. These ops produce no GPU kernels — slot-by-slot
            // execution is correct and avoids the begin/end capture overhead.
            seg.exec.replayHandle.reset();
            SegmentLifecycle::markZeroKernel(seg.exec, "zero_node_graph", seg.def.startSlot, seg.def.endSlot);
            captureScope.commit(true);
            restoreSlotStates(slots_, seg.def.startSlot, seg.def.endSlot, savedSlotPhasesTriton);
#if HAVE_TRITON
            tritonOrderedRangeGuard.active = false;
            TritonGraphBackend::clearOrderedRangeExecutor();
#endif
            return Status::OK;
          }

          // D4: from here to the seal every to-be-pinned address is watched; an owner release of
          // one of them (instantiate / validation launch / replay-handle work all run in this
          // window) fails the seal closed instead of publishing a graph over given-up storage.
          watchSealCandidates(seg, effectiveExternalsForCapture, numExt, sealWindow);

          // Sample final output AFTER endCapture (stream no longer capturing, safe)
          const int captureOutputSlot = dsp::firstSegmentOutputSlot(
              slots_, numSlots_, seg.def.startSlot, seg.def.endSlot,
              totalOutputSlots_);
          if (captureOutputSlot >= 0 && outputSlots_[captureOutputSlot] != nullptr) {
            auto* finalOut = outputSlots_[captureOutputSlot];
            if (finalOut->dataType() == FLOAT32) {
              DSP_DIAG_DUMP_SLOT("capture-post-endCapture", captureOutputSlot,
                                 DSP_BUF(finalOut), finalOut->lengthOf());
            }
          }
          // Dump top logit from capture execution via DSP_DIAG
          // Use outputSlotIndices[0] to get the ACTUAL final output slot
          // (matches GRAPH_REPLAY logic for apples-to-apples comparison)
          {
            int captureOutputSlot = -1;
            if (seg.def.endSlot < numSlots_ && slots_[seg.def.endSlot].wiring.numOutputs > 0) {
              captureOutputSlot = slots_[seg.def.endSlot].wiring.outputSlotIndices[0];
            }
            if (captureOutputSlot < 0 || captureOutputSlot >= totalOutputSlots_) {
              captureOutputSlot = dsp::firstSegmentOutputSlot(
                  slots_, numSlots_, seg.def.startSlot, seg.def.endSlot,
                  totalOutputSlots_);
            }
            if (captureOutputSlot >= 0 && captureOutputSlot < totalOutputSlots_ &&
                outputSlots_[captureOutputSlot] != nullptr) {
              auto* out = outputSlots_[captureOutputSlot];
              if (out->dataType() == FLOAT32 && out->lengthOf() > 0) {
                DSP_DIAG_DUMP_SEG_OUTPUT("CAPTURE_EXEC", captureOutputSlot, DSP_BUF(out),
                                         out->lengthOf(), seg.exec.executionCount, stream);
              }
            }
          }
        }

        if (endOk) {
          auto stats = handle->getStatistics();
          DSP_DIAG(EXECUTE, "Triton graph stats: %d kernels, %d memcpys, %d memsets, "
                            "%d memAllocs, %d memFrees, %d hostCallbacks, %d events, %d empty",
                   stats.numKernels, stats.numMemcpyH2D, stats.numMemsets,
                   stats.numMemAllocs, stats.numMemFrees,
                   stats.numHostCallbacks, stats.numEvents, stats.numEmpty);
          if (stats.numMemAllocs > 0 || stats.numMemFrees > 0) {
            DSP_DIAG(EXECUTE, "Triton graph has %d MemAlloc + %d MemFree nodes "
                              "(paired alloc/free from cuBLAS internal workspace - CUDA 12+ handles these on replay).",
                     stats.numMemAllocs, stats.numMemFrees);
          }
          if (stats.numHostCallbacks > 0) {
            DSP_DIAG(BACKEND, "WARNING - Graph has %d host callback nodes!",
                     stats.numHostCallbacks);
          }
        }

        // Skip DOT dump by default for Triton graphs — cudaGraphDebugDotPrint with verbose
        // flags may also call cudaGraphKernelNodeGetParams internally, causing the same
        // cudaErrorInvalidDeviceFunction poisoning as getDetailedNodeInfo().
        if (endOk && Environment::getInstance().tritonDumpGraphDot()) {
          std::string graphDebugPath = tritonGraphDiagnosticPath("triton_graph_debug.dot");
          cudaGraphDebugDotPrint(handle->getGraph(), graphDebugPath.c_str(), 0);
          DSP_DIAG(EXECUTE, "Triton graph dumped to %s", graphDebugPath.c_str());
        }

        // Skip getDetailedNodeInfo() for Triton graphs — it calls cudaFuncGetName on each
        // kernel node, which returns cudaErrorInvalidDeviceFunction (error 98) for Triton
        // kernels loaded via cuModuleLoadDataEx (driver API). The 658+ consecutive errors
        // poison the CUDA error state and cause cudaGraphLaunch to SIGSEGV.
        // Use getNumNodes() for basic stats instead (no per-node introspection).
        bool allKernelsValid = true;
        if (endOk) {
          size_t totalNodes = handle->getNumNodes();
          DSP_DIAG(EXECUTE, "Triton graph has %zu nodes (skipping per-node inspection to avoid error-98 poisoning)",
                   totalNodes);
          // Ensure no sticky errors before instantiation; no single expected
          // code (endCapture succeeded, so this is hygiene against residue
          // from the 658+ driver-API introspection errors this block avoids).
          DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
              "Triton graph: pending CUDA error before instantiate");
        }

        bool instantiateOk = endOk && allKernelsValid && handle->instantiate();
        if (instantiateOk) {
          handle->upload(ctx.cudaStr);
          DSP_DIAG(EXECUTE, "Triton graph instantiated OK (graphExec=%p), about to launch...",
                   handle->getGraphExec());
        }

        if (!instantiateOk) {
          int deviceId = 0;
          cudaGetDevice(&deviceId);

          // Check if instantiation failed due to OOM — retry with eviction if possible.
          // Also treat any instantiation error under memory pressure as retryable:
          // concurrent graph captures can starve each other, producing non-OOM errors
          // (e.g. cudaErrorInvalidValue) that resolve once memory is freed.
          auto* cudaReplayForOom = seg.exec.replayHandle
                                   ? dynamic_cast<CudaGraphReplayHandle*>(seg.exec.replayHandle.get()) : nullptr;
          bool isOom = cudaReplayForOom && cudaReplayForOom->wasLastInstantiateOom();
          // If not a classic OOM error but memory is critically low, treat as retryable
          if (!isOom && cudaReplayForOom && !endOk) {
            // endCapture failed — not an instantiation error, skip OOM heuristic
          } else if (!isOom && cudaReplayForOom) {
            size_t gpuFreeCheck = 0, gpuTotalCheck = 0;
            cudaMemGetInfo(&gpuFreeCheck, &gpuTotalCheck);
            // Under 512MB free: any instantiation failure is likely memory-pressure-related
            if (gpuFreeCheck < 512ULL * 1024 * 1024) {
              int actualErr = cudaReplayForOom->getLastInstantiateError();
              DSP_DIAG_SEG(MEMORY, seg.def.startSlot,
                           "INSTANTIATE FAIL err=%d under memory pressure (gpuFree=%zuMB) — "
                           "treating as retryable OOM",
                           actualErr, gpuFreeCheck / (1024*1024));
              isOom = true;
            }
          }
          if (isOom && seg.exec.captureOomRetries < GraphSegment::maxOomRetries()) {
            int retryAfter = seg.exec.executionCount + GraphSegment::retryInterval();
            SegmentLifecycle::markOomDeferred(seg.exec, retryAfter);
            DSP_DIAG_SEG(MEMORY, seg.def.startSlot,
                         "INSTANTIATE OOM — retry %d/%d, evicting LRU graphs. retryAfterExec=%d",
                         seg.exec.captureOomRetries, GraphSegment::maxOomRetries(),
                         seg.exec.captureRetryAfterExec);

            // Evict LRU graphs to free memory for the next attempt
            evictLruGraphs(ctx.segIdx, tritonCaptureWorkspaceSize(), stream);

            // Cleanup this failed attempt but do NOT set compilationFailed
            captureScope.abort();
            // abortCapture is the plan's capture-abort path; no single
            // expected code survives it. Report, then clear.
            DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "INSTANTIATE OOM abort: pending CUDA error");
            // OOM during graph instantiation — throw instead of silently falling back
            // to slot-by-slot. The eviction above freed memory; the next execution
            // attempt (deferred by captureRetryAfterExec) will retry capture.
            // Silently producing output via slot-by-slot masks the OOM and the caller
            // never knows the graph wasn't captured.
            {
#if HAVE_TRITON
              // Deactivate guard: abortCapture cleaned up; destructor must not double-clear.
              tritonOrderedRangeGuard.active = false;
              TritonGraphBackend::clearOrderedRangeExecutor();
#endif
              DSP_DIAG_SEG(COMPILE, seg.def.startSlot,
                            "NativeDSP: graph instantiation OOM for seg[%d-%d] on device %d "
                            "(retry %d/%d, retryAfterExec=%d). Evicted LRU graphs. "
                            "Returning KERNEL_FAILURE to caller — memory-budget segmentation "
                            "should prevent this.",
                            seg.def.startSlot, seg.def.endSlot, deviceId,
                            seg.exec.captureOomRetries, GraphSegment::maxOomRetries(),
                            seg.exec.captureRetryAfterExec);
              return setGpuBackendFailureDetail(
                  seg, "graph instantiation OOM deferred for retry " +
                           std::to_string(seg.exec.captureOomRetries) + "/" +
                           std::to_string(GraphSegment::maxOomRetries()));
            }
          }

          // Not OOM or retries exhausted — permanent failure.
          // Report the step that actually failed with the error the handle saved:
          // endCapture and instantiate each clear the sticky error, so
          // cudaGetLastError() here is cudaSuccess or unrelated.
          const char* failedStep = !endOk ? "endCapture" : "instantiate";
          int actualErr = 0;
          if (cudaReplayForOom != nullptr)
            actualErr = !endOk ? cudaReplayForOom->getLastCaptureError()
                               : cudaReplayForOom->getLastInstantiateError();
          cudaError_t reportErr = actualErr != 0
                                  ? static_cast<cudaError_t>(actualErr)
                                  : cudaGetLastError();
          captureScope.abort();
#if HAVE_TRITON
          // Deactivate guard: abortCapture cleaned up; destructor must not double-clear.
          tritonOrderedRangeGuard.active = false;
          TritonGraphBackend::clearOrderedRangeExecutor();
#endif
          return reportCaptureError(this, seg, failedStep, reportErr, deviceId);
        }

        // POST-INSTANTIATE MEMORY CHECK removed: the validation launch immediately
        // below will reveal if the graph is usable. No speculative memory gate needed.

        // Coverage belongs to the newly built handle and must pass before its first launch.
        if (!handle->validateCaptureAudit()) {
          captureScope.abort();
#if HAVE_TRITON
          tritonOrderedRangeGuard.active = false;
          TritonGraphBackend::clearOrderedRangeExecutor();
#endif
          return setGpuBackendFailureDetail(
              seg, "CUDA capture handle has unverified output coverage before launch");
        }

        // Graph instantiated — launch to validate the graph is not corrupted.
        // The launch delivers this invocation, so it reads the warmup's live-ins.
        bool launchOk = false;
        {
          int deviceId = 0;
          cudaGetDevice(&deviceId);
          // No single expected code here; if replay() below fails,
          // abortCapture handles it. Report, then clear.
          DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "validation_launch: pending CUDA error");
          restoreLiveInsForDelivery("validation_launch");
          bool replayResult = seg.exec.replayHandle->replay(stream);
#if HAVE_TRITON
          if (auto* backend = dynamic_cast<TritonGraphBackend*>(seg.resolvedGraphBackend))
            backend->recordArgumentSubmission(seg, stream);
#endif
          if (!replayResult) {
            captureScope.abort();
#if HAVE_TRITON
            // Deactivate guard: abortCapture cleaned up; destructor must not double-clear.
            tritonOrderedRangeGuard.active = false;
            TritonGraphBackend::clearOrderedRangeExecutor();
#endif
            return reportReplayError(seg, "validation_launch", cudaGetLastError(), deviceId);
          }
	          DSP_DIAG(EXECUTE, "VALIDATION LAUNCH QUEUED: seg[%d-%d] async graph launch accepted",
	                   seg.def.startSlot, seg.def.endSlot);
          // LRU tracking: record when this segment was last replayed for eviction ordering
          seg.exec.lastReplayExecCount = executeCount_;
          launchOk = true;
        }

        if (launchOk) {
          seg.emittedReplayArtifactOwner = nativeOnlyCapture ? nullptr : seg.resolvedGraphBackend;
          if (!nativeOnlyCapture) recordBackendExecution(seg);
          if (!pendingReboundWritebacks_.empty()) {
            const std::string writebackError = flushReboundWritebacks(
                stream != nullptr ? *static_cast<cudaStream_t*>(stream) : ctx.cudaStr,
                seg.def.startSlot, seg.def.endSlot);
            if (!writebackError.empty()) {
              captureScope.abort();
#if HAVE_TRITON
              tritonOrderedRangeGuard.active = false;
              TritonGraphBackend::clearOrderedRangeExecutor();
#endif
              return setGpuBackendFailureDetail(
                  seg, std::string(ctx.backendName) + " capture validation write-back failed: " + writebackError);
            }
          }
          const int replayOutputSlot = dsp::firstSegmentOutputSlot(
              slots_, numSlots_, seg.def.startSlot, seg.def.endSlot,
              totalOutputSlots_);
          if (replayOutputSlot >= 0 && outputSlots_[replayOutputSlot] != nullptr) {
            auto* finalOut = outputSlots_[replayOutputSlot];
            if (finalOut->dataType() == FLOAT32) {
              DSP_DIAG_DUMP_SLOT("capture-post-launch", replayOutputSlot,
                                 DSP_BUF(finalOut), finalOut->lengthOf());
            }
          }
          // Dump top logit from first replay (graph launch after capture) via DSP_DIAG
          const int replayArgmaxOutputSlot = dsp::firstSegmentOutputSlot(
              slots_, numSlots_, seg.def.startSlot, seg.def.endSlot,
              totalOutputSlots_);
          if (replayArgmaxOutputSlot >= 0 &&
              outputSlots_[replayArgmaxOutputSlot] != nullptr) {
            auto* out = outputSlots_[replayArgmaxOutputSlot];
            if (out->dataType() == FLOAT32 && out->lengthOf() > 0) {
              DSP_DIAG_DUMP_SEG_OUTPUT("REPLAY_LAUNCH", replayArgmaxOutputSlot,
                                       DSP_BUF(out), out->lengthOf(),
                                       seg.exec.executionCount, stream);
            }
          }
          // replayHandle already set (created before capture began)
          snapshotExternalAddrs(seg, externalArrays, numExt);
          // Guard: only seal a segment that actually reached BUILDING:CAPTURING.
          //   - needsCapture() (CAPTURING): a real capture completed → markCaptured → SEALED.
          //   - isSealed(): plan cache returned a previously captured+sealed segment;
          //     re-capturing updates handles but must NOT re-fire the lifecycle transition.
          //   - else (WARMUP/COMPILING): reset/invalidated, never reached CAPTURING → do
          //     NOT seal (the previous `!isSealed()` guard sealed an uncaptured segment →
          //     stale replay / stuck-token regression from df8cee5d5f).
          const LongType capturedCreateValueKey =
              computeCreateOpValueKey(seg, effectiveExternalsForCapture, numExt);
          // Capture preparation can rebind boundary/staging inputs. The replay
          // baseline must describe the addresses recorded by this capture,
          // not the earlier dispatch-time key.
          const LongType capturedInputAddrKey =
              computeSegmentInputAddrKey(seg, effectiveExternalsForCapture, numExt);
          if (seg.exec.segPhase.needsCapture()) {
            const char* captureBackendName = nativeOnlyCapture ? "CUDA" : ctx.backendName;
            // Record baked device-managed addresses against the exact externals
            // table this capture used (staged or raw per input), before
            // markCaptured seals the graph.
            recordManagedExtBakedAddrsForCapture(seg, effectiveExternalsForCapture,
                                                 numExt);
            // D4 seal window, pre-pin: nothing the capture baked may have been released since endCapture.
            // Teardown order: flavor unwind (captureScope) first, then failSealWindow (markFailed + throw).
            if (!checkSealWindow(seg, sealWindow, "pre_pin", sealDetail)) {
              captureScope.abort();
#if HAVE_TRITON
              tritonOrderedRangeGuard.active = false;
              TritonGraphBackend::clearOrderedRangeExecutor();
#endif
              failSealWindow(seg, sealDetail);
              return Status::KERNEL_FAILURE;
            }
            // Pin at seal — same contract as the raw-CUDA capture path:
            // recording the baked baseline without a pool pin left every
            // monolithically-captured block freeable by concurrent plans.
            pinSegmentGraphBakedSlots(seg, effectiveExternalsForCapture, numExt,
                                      /*pinOwnedOutputs=*/true);
            // Post-pin: a release that raced the pin loop itself (after its candidate was collected,
            // before its pin landed) is caught here. The pins just taken are undone by the teardown
            // (cleanupSegmentForRebuild flushes graphPinnedAddrs_).
            if (!checkSealWindow(seg, sealWindow, "post_pin", sealDetail)) {
              captureScope.abort();
#if HAVE_TRITON
              tritonOrderedRangeGuard.active = false;
              TritonGraphBackend::clearOrderedRangeExecutor();
#endif
              failSealWindow(seg, sealDetail);
              return Status::KERNEL_FAILURE;
            }
            SegmentLifecycle::markCaptured(seg.exec, capturedInputAddrKey, capturedCreateValueKey,
                dspObservedSlotAddrHash(slots_, numSlots_, outputSlots_, seg.def.startSlot,
                             seg.def.endSlot, totalOutputSlots_),
                captureBackendName, nativeOnlyCapture);
            seg.resolvedDispatchFingerprint =
                sd::config::DispatchEpoch::getInstance().fingerprint();
            seg.resolvedExecutionMode = graphExecutionMode_;
            sealWindow.close();
          } else if (seg.exec.segPhase.isSealed()) {
            // Already sealed — just update the replay keys without lifecycle transition.
            seg.exec.sealCapture(capturedInputAddrKey, capturedCreateValueKey,
                dspObservedSlotAddrHash(slots_, numSlots_, outputSlots_, seg.def.startSlot,
                             seg.def.endSlot, totalOutputSlots_),
                nativeOnlyCapture ? "CUDA" : ctx.backendName, nativeOnlyCapture);
            seg.resolvedDispatchFingerprint =
                sd::config::DispatchEpoch::getInstance().fingerprint();
            seg.resolvedExecutionMode = graphExecutionMode_;
            DSP_DIAG(EXECUTE, "MONOLITHIC_CAPTURE: seg[%d-%d] already SEALED — updated replay keys without lifecycle transition",
                     seg.def.startSlot, seg.def.endSlot);
          } else {
            // BUILDING:WARMUP / BUILDING:COMPILING — never reached CAPTURING. Skip the seal
            // so the segment re-warms → compiles → captures next execution rather than
            // sealing an uncaptured graph and replaying stale data.
            DSP_DIAG(EXECUTE, "MONOLITHIC_CAPTURE_SEAL_GUARD: seg[%d-%d] in %s (not CAPTURING) "
                     "— skip seal, re-capture next exec",
                     seg.def.startSlot, seg.def.endSlot, seg.exec.segPhase.displayName());
          }
          if (seg.exec.segPhase.isSealed()) {
            seg.exec.cachedShapeKey = ctx.segShapeKey;
          }
          // Force arg-table refresh on the first post-capture replay.
          // Same rationale as the composite-capture path above: markCaptured() does
          // not call markArgsCurrent(), but the shared CompiledKernel singleton may
          // already have cachedArgTableHostPinned populated from a prior plan instance.
          // bumpArgGeneration() guarantees needsArgRefresh()=true so
          // refreshArgTablesForReplay() always runs once with this plan's own
          // effectiveExternals before the first CUDA graph launch.
          seg.exec.bumpArgGeneration();

          // Structured trace: record successful monolithic capture.
          DSP_TRACE_GRAPH_CAPTURED(trace_, static_cast<int8_t>(ctx.segIdx),
                                   static_cast<uint32_t>(executeCount_),
                                   seg.def.startSlot, seg.def.endSlot, 1u);

          // No actuality reset needed — writeSpecial() is no longer called during
          // capture, so external input actuality flags remain in their natural bi-actual
          // state (isPrimaryActual()=true AND isSpecialActual()=true via readSpecial).
          DSP_DIAG(MEMORY, "MONOLITHIC_CAPTURE: no actuality reset needed — writeSpecial not called");

          // Export graph stats and DOT file for diagnostics
          auto stats = handle->getStatistics();
          DSP_DIAG_SEG(EXECUTE, seg.def.startSlot, "Triton graph CAPTURED and launched for seg[%d-%d]: "
                                                   "%d kernels, %d memcpy, %d memset, %d memAlloc, %d memFree "
                                                   "(workspace=%zuMB, offset=%zu)",
                       seg.def.startSlot, seg.def.endSlot,
                       stats.numKernels, stats.numMemcpyH2D + stats.numMemcpyD2H + stats.numMemcpyD2D,
                       stats.numMemsets, stats.numMemAllocs, stats.numMemFrees,
                       seg.exec.replayHandle->getWorkspaceBytes() / (1024*1024), tl_captureWorkspaceOffset);
          // Dump H2D memcpy node details to identify the source of baked-in host addresses
          if (stats.numMemcpyH2D > 0 && DSP_DIAG_ENABLED(EXECUTE)) {
            size_t numGraphNodes = 0;
            cudaGraphGetNodes(handle->getGraph(), nullptr, &numGraphNodes);
            if (numGraphNodes > 0) {
              std::vector<cudaGraphNode_t> graphNodes(numGraphNodes);
              cudaGraphGetNodes(handle->getGraph(), graphNodes.data(), &numGraphNodes);
              for (size_t ni = 0; ni < numGraphNodes; ni++) {
                cudaGraphNodeType nodeType;
                cudaGraphNodeGetType(graphNodes[ni], &nodeType);
                if (nodeType == cudaGraphNodeTypeMemcpy) {
                  cudaMemcpy3DParms mcpyParams;
                  memset(&mcpyParams, 0, sizeof(mcpyParams));
                  if (cudaGraphMemcpyNodeGetParams(graphNodes[ni], &mcpyParams) == cudaSuccess) {
                    size_t bytes = mcpyParams.extent.width *
                                   std::max(mcpyParams.extent.height, (size_t)1) *
                                   std::max(mcpyParams.extent.depth, (size_t)1);
                    const char* kindStr = (mcpyParams.kind == cudaMemcpyHostToDevice) ? "H2D" :
                                          (mcpyParams.kind == cudaMemcpyDeviceToDevice) ? "D2D" :
                                          (mcpyParams.kind == cudaMemcpyDeviceToHost) ? "D2H" : "other";
                    DSP_DIAG(EXECUTE, "GRAPH_NODE[%zu] MEMCPY %s: %zu bytes src=%p dst=%p "
                                      "seg[%d-%d]",
                             ni, kindStr, bytes,
                             mcpyParams.srcPtr.ptr, mcpyParams.dstPtr.ptr,
                             seg.def.startSlot, seg.def.endSlot);
                  }
                }
              }
            }
          }
          // Write DOT file for offline analysis -- only with tritonDumpGraphDot
          // (ND4J_TRITON_DUMP_GRAPH_DOT), the same gate as the debug DOT above;
          // it used to run on every monolithic capture.
          // Default: non-verbose (flag 0). Verbose queries kernel node params via
          // cudaFuncGetName, which returns cudaErrorInvalidDeviceFunction for
          // Triton CUfunction handles and may poison driver state.
          // Enable via ND4J_TRITON_GRAPH_DOT_VERBOSE=1 for debugging.
          if (Environment::getInstance().tritonDumpGraphDot()) {
            std::string dotPath = tritonGraphDiagnosticPath("triton_graph_captured.dot");
            unsigned int dotFlags = Environment::getInstance().tritonGraphDotVerbose()
                                    ? cudaGraphDebugDotFlagsVerbose : 0;
            auto dotErr = cudaGraphDebugDotPrint(handle->getGraph(), dotPath.c_str(), dotFlags);
            if (dotErr == cudaSuccess) {
              DSP_DIAG(EXECUTE, "Exported Triton graph DOT to %s (verbose=%d)",
                       dotPath.c_str(), dotFlags != 0);
            }
            DebugHelper::clearExpectedCudaError(dotErr, "Triton graph DOT export failed");
          }
          // Write stats to a file for diagnostic inspection
          if (sd::Environment::getInstance().isDebug()) {
            std::string statsPath = tritonGraphDiagnosticPath("triton_graph_stats.txt");
            FILE* f = fopen(statsPath.c_str(), "w");
            if (f) {
              fprintf(f, "segment=%d-%d\n", seg.def.startSlot, seg.def.endSlot);
              fprintf(f, "kernels=%d\n", stats.numKernels);
              fprintf(f, "memcpyH2D=%d\n", stats.numMemcpyH2D);
              fprintf(f, "memcpyD2H=%d\n", stats.numMemcpyD2H);
              fprintf(f, "memcpyD2D=%d\n", stats.numMemcpyD2D);
              fprintf(f, "memsets=%d\n", stats.numMemsets);
              fprintf(f, "memAllocs=%d\n", stats.numMemAllocs);
              fprintf(f, "memFrees=%d\n", stats.numMemFrees);
              fprintf(f, "hostCallbacks=%d\n", stats.numHostCallbacks);
              fprintf(f, "events=%d\n", stats.numEvents);
              fprintf(f, "childGraphs=%d\n", stats.numChildGraphs);
              fprintf(f, "totalNodes=%zu\n", handle->getNumNodes());
              fclose(f);
            }
          }
          status = Status::OK;
          usedTritonGraphCapture = true;

          // Native-only captures contain all gap/native work in the monolithic
          // CUDA graph. Do not tag them as Triton or build a gap-only composite
          // schedule; that would route replay back through live slot execution.
          if (nativeOnlyCapture) {
            seg.exec.compiledByBackend = "CUDA";
            seg.exec.compositeReplaySchedule = ReplaySchedule();
            DSP_DIAG(SHAPE, "NATIVE_ONLY_CAPTURE: seg[%d-%d] kept as CUDA monolithic graph "
                     "(no Triton composite schedule)",
                     seg.def.startSlot, seg.def.endSlot);
          } else {
            // CRITICAL: Mark this segment as Triton-compiled so subsequent replays
            // use the Triton replay path (arg table refresh, D2D copies) instead of
            // raw CUDA graph replay. Without this, isTritonCompiled=false on replay
            // and the code falls through to raw CUDA graph replay which doesn't invoke
            // Triton kernels -> tritonKernelLaunchCount stays at 0.
            seg.exec.compiledByBackend = ctx.backendName;
            // Build composite schedule now that Triton gap data is accurate.
#if HAVE_TRITON
            if (seg.exec.compositeReplaySchedule.units.empty() && ctx.tritonBackend != nullptr) {
              seg.exec.compositeReplaySchedule = buildCompositeReplaySchedule(seg, slots_, outputSlots_, totalOutputSlots_, ctx.tritonBackend);
              DSP_DIAG(SHAPE, "COMPOSITE_SCHEDULE_BUILT: seg[%d-%d] units=%d compiledBy=%s (capture path)",
                       seg.def.startSlot, seg.def.endSlot,
                       static_cast<int>(seg.exec.compositeReplaySchedule.units.size()),
                       seg.exec.compiledByBackend.c_str());
            }
#endif
          }

          // FORCE_RECAPTURE: invalidate graph immediately after capture+launch
          // so the NEXT step also re-captures instead of replaying a stale graph.
          // This ensures every single step is a fresh capture+launch with zero replays.
          if (Environment::getInstance().tritonForceRecapture()) {
            SegmentLifecycle::invalidateForRebuild(this, seg, "force_recapture_post_monolithic_capture");
            markBatchD2DInvalidated(seg, "force_recapture_post_monolithic_capture");
            DSP_DIAG(EXECUTE, "FORCE_RECAPTURE: invalidated after capture+launch execCount=%d", seg.exec.executionCount);
          }
#if HAVE_TRITON
          // Deactivate guard: monolithic capture done (success path), executor no longer needed.
          // Prevents destructor from interleaving with unrelated code at function exit.
          tritonOrderedRangeGuard.active = false;
          TritonGraphBackend::clearOrderedRangeExecutor();
#endif
        } else {
          int deviceId = 0;
          cudaGetDevice(&deviceId);
          captureScope.abort();
#if HAVE_TRITON
          // Deactivate guard: abortCapture cleaned up; destructor must not double-clear.
          tritonOrderedRangeGuard.active = false;
          TritonGraphBackend::clearOrderedRangeExecutor();
#endif
          return reportCaptureError(this, seg, "execute_during_capture", cudaGetLastError(), deviceId);
        }
      } else {
        // beginCapture failed — monolithicCaptureHostWs is an uncommitted slice of
        // the plan's pinned host arena, so leaving it uncommitted reclaims it
        // immediately with zero driver calls.
        monolithicCaptureHostWs = nullptr;
        monolithicCaptureHostWsSize = 0;
        int deviceId = 0;
        cudaGetDevice(&deviceId);

        // Check if beginCapture failed due to OOM — retry with eviction if possible.
        cudaError_t beginErr = cudaGetLastError();
        bool isOom = (beginErr == cudaErrorMemoryAllocation);
        if (isOom && seg.exec.captureOomRetries < GraphSegment::maxOomRetries()) {
          int retryAfter = seg.exec.executionCount + GraphSegment::retryInterval();
          SegmentLifecycle::markOomDeferred(seg.exec, retryAfter);
          DSP_DIAG_SEG(MEMORY, seg.def.startSlot,
                       "BEGIN_CAPTURE OOM — retry %d/%d, evicting LRU graphs. retryAfterExec=%d",
                       seg.exec.captureOomRetries, GraphSegment::maxOomRetries(),
                       seg.exec.captureRetryAfterExec);
          evictLruGraphs(ctx.segIdx, tritonCaptureWorkspaceSize(), stream);
          captureScope.abort();
          // OOM during beginCapture — throw instead of silently falling back to slot-by-slot.
          {
#if HAVE_TRITON
            // Deactivate guard: abortCapture cleaned up; destructor must not double-clear.
            tritonOrderedRangeGuard.active = false;
            TritonGraphBackend::clearOrderedRangeExecutor();
#endif
            DSP_THROW_SEG(COMPILE, seg.def.startSlot,
                          "NativeDSP: beginCapture OOM for seg[%d-%d] on device %d "
                          "(retry %d/%d, retryAfterExec=%d). Evicted LRU graphs. "
                          "Fix memory pressure — do NOT fall back to slot-by-slot.",
                          seg.def.startSlot, seg.def.endSlot, deviceId,
                          seg.exec.captureOomRetries, GraphSegment::maxOomRetries(),
                          seg.exec.captureRetryAfterExec);
          }
        }

        captureScope.abort();
#if HAVE_TRITON
        // Deactivate guard: abortCapture cleaned up; destructor must not double-clear.
        tritonOrderedRangeGuard.active = false;
        TritonGraphBackend::clearOrderedRangeExecutor();
#endif
        return reportCaptureError(this, seg, "beginCapture", beginErr, deviceId);
      }

      // ── Restore warmup output slots for downstream segment visibility ──
      // This MUST happen regardless of capture success/failure. During capture
      // execution, ops allocate outputs from capture workspace, overwriting
      // outputSlots_[] with workspace addresses. If capture fails (endCapture
      // error, instantiate error, or execution error), outputSlots_[] still
      // has the stale workspace addresses. Downstream segments reading from
      // these get garbage data → NaN propagation.
      //
      // No WARMUP_RESTORE needed: gap ops were skipped during capture, so
      // outputSlots_[] was never overwritten. Warmup data is intact.

      DSP_DIAG(EXECUTE, "CAPTURE_COMPLETE: seg[%d-%d] hasReplay=%d compilationFailed=%d "
                        "numCaptureBuffers=%d",
               seg.def.startSlot, seg.def.endSlot,
               seg.exec.replayHandle != nullptr,
               seg.exec.compilationFailed,
               0);

      // No external/cross-slot rewiring is needed now that replay uses the
      // canonical external and output buffers directly. The restore loops remain
      // harmless no-ops because the saved lists stay empty.
      for (auto& [extIdx, origArr] : savedExtForCapture) {
        externalArrays[extIdx] = origArr;
      }

      // Restore cross-segment output slots to warmup pointers.
      // The producing segment's replay writes fresh data to the warmup array's
      // GPU address (baked during capture). The D2D copy before the consuming
      // segment's replay reads from outputSlots_[] (warmup pointer, with fresh
      // GPU data from the producing segment's replay).
      for (auto& [slotIdx, origArr] : savedSlotsForCapture) {
        if (origArr != nullptr) {
          outputSlots_[slotIdx] = origArr;
        }
      }

      // Teardown order (TLS cleanup, context pop, cuBLAS restore) is owned by captureScope.commit
      // below, after the pinned host pointers and the captured modules move to the replay handle.

      // Pinned host ptrs: on success commit arena slice and move non-arena ptrs to replay handle.
      if (usedTritonGraphCapture && seg.exec.replayHandle) {
        if (tl_captureHostWorkspace != nullptr) {
          dsp_host_arena::commitPlanCaptureHostSlice(
              this, tl_captureHostWorkspace, tl_captureHostWorkspaceOffset);
        }
        // MOVE, not copy: a pointer leaves tl_capturedHostPtrs the moment the handle takes it.
        // The handle's add runs first, so a throwing add leaves the pointer in TLS (its only
        // owner); the pop that follows cannot throw. Exactly one owner at every instant, so an
        // abortCapture after a partial move frees each pinned block once: TLS cleanup frees what
        // is still in TLS, the handle's retirement frees what it already took.
        while (!tl_capturedHostPtrs.empty()) {
          auto* ptr = tl_capturedHostPtrs.back();
          seg.exec.replayHandle->addCapturedHostPtr(ptr);
          tl_capturedHostPtrs.pop_back();
        }
        DSP_DIAG(MEMORY, "preserved %zu pinned host ptrs for Triton graph replay",
                 seg.exec.replayHandle->getCapturedHostPtrs().size());
        // The capture's module retains (one per module baked into this graph,
        // taken at launch by executeSingleKernel) move to the handle that owns
        // the graph: its destruction releases them, which is what unpins the
        // modules for the residency LRU. Without this transfer the retains
        // outlived the graph and pinned the modules forever.
        while (!tl_capturedModules.empty()) {
          auto* mod = tl_capturedModules.back();
          seg.exec.replayHandle->addCapturedModule(mod);
          tl_capturedModules.pop_back();
        }
        DSP_DIAG(MEMORY, "preserved %zu captured modules for Triton graph replay",
                 seg.exec.replayHandle->getCapturedModules().size());
        tl_capturedModules.clear();
        captureScope.commit(false);  // false = pinned ptrs and modules moved to the handle
      } else {
        captureScope.commit(true);   // true = free ptrs
      }

      restoreSlotStates(slots_, seg.def.startSlot, seg.def.endSlot, savedSlotPhasesTriton);
    }  // end else (monolithicCaptureGuard.acquired())

    }  // end else (replayHandle != nullptr — workspace allocation succeeded)

    }  // end else (replayHandle null check — monolithic capture body)

  }  // end if (!didCompositeCapture) — monolithic capture only for non-composite segments

  }  // end if (shouldCaptureTritonGraphNow)

  if (!usedTritonGraphCapture) {
    // Cross-stream + H2D + staging sync: already done by performPreReplaySync
    // in dispatchSegment (tracked via PreReplaySyncPhase). No redundant sync here.

    // NOTE: We intentionally do NOT set cuBLAS workspace for direct/warmup execution.
    // Warmup runs with workspace=0, which causes cuBLAS to select algorithms that
    // don't require workspace. These algorithms are cached in tl_ltAlgoCache.
    // At capture time, setCublasWorkspaceForCapture() provides workspace for
    // capturability, but tryLtMatmul() hits the algo cache and reuses the warmup
    // algorithm — ensuring capture bakes in the SAME algorithm as warmup/live.
    // This makes merged CUDA graph replay numerically identical to live execution.

    // NOTE: Do NOT set tl_graphExecutionActive=true here for non-capture Triton execution.
    // That flag suppresses syncToPrimary (D2H transfers), error checking, and
    // PointersManager sync -- behaviors only appropriate during CUDA graph capture.
    // The ordered range executor already handles capture detection independently:
    // it checks cudaStreamIsCapturing() and only sets tl_graphExecutionActive=true
    // when actually capturing. Setting it unconditionally here caused native ordered ops
    // (matmul, gather, etc.) to read stale host data, producing wrong output.

    // Disable frozen fast path for gap ops during Triton segment execution.
    // Same rationale as the capture path (lines 5325-5329): the pre-execution
    // slot restoration at lines 4955-5032 may replace NDArray objects in
    // outputSlots_[], making the frozen context's cached input/output pointers
    // stale. Without clearing frozenContextReady, gap ops write to old arrays
    // while downstream ops read from new arrays, producing wrong output.
    // Save and restore so subsequent executions still benefit from frozen fast path.
    // Demote FROZEN→SHAPE_CACHED so gap ops don't use stale frozen contexts.
    // FROZEN_CONSTANT slots preserved: prezeroSegmentOutputs relies on them.
    std::vector<SlotPhase> savedSlotPhasesNonCapture;
    demoteFrozenSlotStates(slots_, seg.def.startSlot, seg.def.endSlot, savedSlotPhasesNonCapture);

    // Snapshot addresses for direct execution (baseline for comparison with capture/replay)
    snapshotAddrs(outputSlots_, totalOutputSlots_, externalArrays, numExt, "direct-entry");

    // ADR-0145 fast-replay/eager gap fix (coordinator review item 2): this is
    // the "tritonDirectExec" branch -- Triton (or another CUDA graph backend)
    // dispatched directly every call because capture never ran this time
    // (usedTritonGraphCapture == false: not yet captured, an ADR-0144
    // data-dependent-extent segment that is permanently uncapturable, or
    // graph capture disabled). The CUDA-graph REPLAY lanes
    // (compositeReplay/replayMonolithicGraph) already call the shared,
    // backend-neutral checkExternalInputRuntimeGuardsForReplay
    // unconditionally; this is the same check for the lane that never
    // reaches replay at all, so EVERY execution of a guarded segment -- eager
    // or replayed -- passes through it exactly once per call. Use the raw
    // externalArrays parameter, not the post-sync directExternals computed
    // below by performPreReplaySync: the guard reads the value at the address
    // the caller supplied, on the host only when that copy is current (a
    // device-resident value is the device record's case), and a
    // staging/effective-externals substitute does not change which value is
    // live. Checked before sync so a host-actual violation is refused before
    // any H2D/prezero/launch work happens.
    {
      const Status guardStatus =
          checkExternalInputRuntimeGuardsForReplay(seg, externalArrays, numExt);
      if (guardStatus != Status::OK) return guardStatus;
    }

    // Pre-execution sync: H2D variable external inputs + cross-stream ordering.
    // The frozen fast-path (forcesSyncOnFrozen=false for TRITON/AUTO) skips
    // prepareSpecialUse after execCount>=2, so variable placeholder inputs like
    // "x" have stale device buffers. performPreReplaySync forces H2D for inputs
    // classified as variable, regardless of frozen state. Without this, Triton
    // direct execution reads stale capture-time device data every step.
    DspStagingSyncResult syncResult = performPreReplaySync(
        externalArrays, numExt, stream, "tritonDirectExec");
  if (!syncResult.ok() || (numExt > 0 && syncResult.effectiveExternals == nullptr)) {
      DSP_DIAG(EXECUTE,
               "tritonDirectExec: input staging failed status=%d cudaError=%d — aborting",
               static_cast<int>(syncResult.status), syncResult.cudaError);
      return setGpuBackendFailureDetail(
          seg, "Triton direct execution input staging failed: syncStatus=" +
                   std::to_string(static_cast<int>(syncResult.status)) +
                   ", cudaError=" + std::to_string(syncResult.cudaError) +
                   " (" + cudaGetErrorString(
                       static_cast<cudaError_t>(syncResult.cudaError)) + ")");
    }
    NDArray** directExternals = syncResult.effectiveExternals;

    DSP_DIAG_SEG(MEMORY, seg.def.startSlot,
                 "direct-exec invoking prezeroSegmentOutputs seg=[%d-%d] stream=%p execCount=%d",
                 seg.def.startSlot, seg.def.endSlot, (void*)stream, seg.exec.executionCount);
    prezeroSegmentOutputs(seg, stream);

    // Entirely supplied segments have no emitted artifact to dispatch. Resolve
    // that planned contract BEFORE execution; a failed emitted dispatch is never
    // retried as supply. This also preserves direct execution when graph capture
    // is not requested for a legitimate all-native segment.
    const bool nativeSupplyOnly =
        static_cast<int>(seg.compilationAudit.size()) == seg.def.endSlot - seg.def.startSlot + 1 &&
        std::all_of(seg.compilationAudit.begin(), seg.compilationAudit.end(),
                    [](const CompilationAuditEntry& entry) { return entry.isNativeHandled; });
    try {
      if (nativeSupplyOnly) {
        ScopedGapStreamOverride gapStreamOverride(ctx.cudaStr);
        SyncOverride directSync(*this, "planned_native_supply");
        status = Status::OK;
        for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
          status = executeSlot(s, directExternals, numExt, stream);
          if (status != Status::OK) break;
        }
      } else {
        status = ctx.backend->executeSegment(
            makeSegmentGraphBackendRequest(seg), seg, slots_, directExternals, numExt,
            outputSlots_, totalOutputSlots_, stream);
        if (status == Status::OK) recordBackendExecution(seg);
      }
    } catch (...) {
      restoreSlotStates(slots_, seg.def.startSlot, seg.def.endSlot, savedSlotPhasesNonCapture);
      throw;
    }

    // Admission/lowering already committed this backend. A dispatch failure
    // is not a capability decline and may follow partial device execution.
    // Never turn it into successful native output under the emitted owner.
    restoreSlotStates(slots_, seg.def.startSlot, seg.def.endSlot, savedSlotPhasesNonCapture);
    if (status != Status::OK) {
      return setGpuBackendFailureDetail(
          seg, std::string(ctx.backendName) + " committed direct execution failed: " +
                   statusName_gpu(status) + " (" +
                   std::to_string(static_cast<int>(status)) + ")");
    }

    // Mark output slot device buffers as current after Triton kernel writes.
    // The Triton kernel writes directly to device memory via specialBuffer(),
    // but does not update NDArray actuality flags. Without tickWriteDevice(),
    // subsequent Java-side .dup() reads from stale host data (isPrimaryActual
    // was true from prior H2D sync), producing identical outputs every step.
    if (status == Status::OK) {
      dsp::forEachSegmentOutputSlot(
          slots_, numSlots_, seg.def.startSlot, seg.def.endSlot,
          totalOutputSlots_, [&](int, int outputSlot, int) {
            if (outputSlots_[outputSlot] != nullptr &&
                outputSlots_[outputSlot]->dataBuffer() != nullptr) {
              outputSlots_[outputSlot]->tickWriteDevice();
            }
          });
      for (int op = seg.def.startSlot; op <= seg.def.endSlot; ++op) {
        dsp::forEachOpWrittenInput(slots_[op], directExternals, numExt, outputSlots_, totalOutputSlots_,
            [&](int, int source, NDArray* array) {
              if (array->dataBuffer() == nullptr || array->dataBuffer()->isClosed()) return;
              array->tickWriteDevice();
              if (source >= 0) dirtySlotGenerations_[source] = currentDirtyGeneration_;
            });
      }
      if (!pendingReboundWritebacks_.empty()) {
        const std::string writebackError =
            flushReboundWritebacks(ctx.cudaStr, seg.def.startSlot, seg.def.endSlot);
        if (!writebackError.empty()) {
          return setGpuBackendFailureDetail(
              seg, std::string(ctx.backendName) + " direct execution write-back failed: " + writebackError);
        }
      }
    }

    // DSP_DIAG-gated diagnostics for Triton direct execution path.
    // All output verification is behind DSP_DIAG_ENABLED checks to avoid
    // unconditional host-side value dumps on every step.
    if (DSP_DIAG_ENABLED(EXECUTE)) {
      // Dump final output for direct Triton path (baseline comparison).
      const int directOutputSlot = dsp::firstSegmentOutputSlot(
          slots_, numSlots_, seg.def.startSlot, seg.def.endSlot,
          totalOutputSlots_);
      if (status == Status::OK && directOutputSlot >= 0 &&
          outputSlots_[directOutputSlot] != nullptr) {
        auto* finalOut = outputSlots_[directOutputSlot];
        if (finalOut->dataType() == FLOAT32) {
          DSP_DIAG_DUMP_SLOT("direct", directOutputSlot,
                             DSP_BUF(finalOut), finalOut->lengthOf());
        }
      }
      // Segment exit argmax
      if (status == Status::OK) {
        dumpSegFinalArgmax(seg, outputSlots_, totalOutputSlots_, numSlots_, slots_,
                           ctx.cudaStr, "SEG_EXIT_ARGMAX", seg.exec.executionCount);
      }
    }

    DSP_DIAG(EXECUTE, "executeSegmentWithGpuGraph: exec%d seg[%d-%d]: backend=%s %s status=%s (%d) "
                      "executionCount=%d compilationFailed=%d usedCapture=%d",
             seg.exec.executionCount, seg.def.startSlot, seg.def.endSlot,
             ctx.backendName, status == Status::OK ? "OK" : "FAILED",
             statusName_gpu(status), static_cast<int>(status),
             seg.exec.executionCount,
             seg.exec.compilationFailed ? 1 : 0, usedTritonGraphCapture ? 1 : 0);

    if (status == Status::OK) {
      seg.exec.cachedShapeKey = ctx.segShapeKey;
      seg.exec.executionCount++;
      totalGraphReplays_++;
      if (seg.exec.compiledByBackend.empty()) {
        seg.exec.compiledByBackend = ctx.backendName;
      }

#if HAVE_TRITON
      // segDispatchCompile can set compiledByBackend before the first direct
      // execution. Build the composite schedule whenever it is missing, not only
      // on the transition from an empty compiledByBackend. Without the schedule,
      // composite capture has no island units and the segment can remain
      // BUILDING:CAPTURING with no replay handles.
      if (ctx.tritonBackend != nullptr &&
          seg.exec.compiledByBackend == ctx.backendName &&
          seg.exec.compositeReplaySchedule.units.empty()) {
        seg.exec.compositeReplaySchedule = buildCompositeReplaySchedule(seg, slots_, outputSlots_, totalOutputSlots_, ctx.tritonBackend);
        DSP_DIAG(SHAPE, "COMPOSITE_SCHEDULE_BUILT: seg[%d-%d] units=%d compiledBy=%s (direct path)",
                 seg.def.startSlot, seg.def.endSlot,
                 static_cast<int>(seg.exec.compositeReplaySchedule.units.size()),
                 seg.exec.compiledByBackend.c_str());
      }
#endif
    }

    if (Environment::getInstance().tritonVerifyKernels()) {
      DSP_DIAG(VERIFY, "SEG_EXIT seg[%d-%d] status=%s execCount=%d",
               seg.def.startSlot, seg.def.endSlot, statusName_gpu(status), seg.exec.executionCount);
    }

#if HAVE_TRITON
    // Deactivate guard before return on direct execution path.
    if (tritonOrderedRangeGuard.active) {
      TritonGraphBackend::clearOrderedRangeExecutor();
      tritonOrderedRangeGuard.active = false;
    }
#endif

    if (status != Status::OK) {
      setGpuBackendFailureDetail(
          seg, "capture/direct dispatch returned " +
                   std::string(statusName_gpu(status)) + " (" +
                   std::to_string(static_cast<int>(status)) + ")");
    }
    return status;

  }  // end if (!usedTritonGraphCapture)

  // Reached when usedTritonGraphCapture == true (capture succeeded and status was set).
  // Explicitly deactivate guard before return — prevents the destructor from interleaving
  // shared_ptr/register operations with clearOrderedRangeExecutor() at function exit.
  // All success paths above SHOULD have deactivated already, but this is a safety net.
#if HAVE_TRITON
  if (tritonOrderedRangeGuard.active) {
    TritonGraphBackend::clearOrderedRangeExecutor();
    tritonOrderedRangeGuard.active = false;
  }
#endif
  if (status == Status::OK && usedTritonGraphCapture) {
    // Capture consumes one logical segment invocation. The pre-capture warmup
    // executes through an ephemeral segment copy, so it does not update this
    // counter itself.
    seg.exec.executionCount++;
    totalGraphReplays_++;
  }
  if (status != Status::OK) {
    setGpuBackendFailureDetail(
        seg, "GPU graph capture dispatch returned " +
                 std::string(statusName_gpu(status)) + " (" +
                 std::to_string(static_cast<int>(status)) + ")");
  }
  return status;

}  // segDispatchCaptureOrDirect

Status NativeDynamicShapePlan::executeSegmentWithGpuGraph(
    GraphSegment& seg, NDArray** externalArrays, int numExt, void* stream) {

  // Segment binding owns device and stream selection. The caller can enter from
  // ANY GPU (not necessarily device 0), so a targetDeviceId > 0 heuristic leaves
  // device-0 segments using a foreign caller stream during native decode.
  // Use the bound execution stream for compilation, staging, capture and replay.
  // Dispatch is synchronous; callbacks are cleared before this local handle expires.
  void* boundStream = dspGetExecutionStream();
  cudaStream_t cudaStr = boundStream != nullptr
      ? reinterpret_cast<cudaStream_t>(boundStream)
      : (stream != nullptr ? *static_cast<cudaStream_t*>(stream) : nullptr);
  if (cudaStr == nullptr) {
    auto* defaultStreamPtr = LaunchContext::defaultContext()->getCudaStream();
    if (defaultStreamPtr != nullptr) cudaStr = *defaultStreamPtr;
  }
  stream = static_cast<void*>(&cudaStr);

  // ADR-0144 defense in depth: a range carrying a data-dependent output
  // extent (where/where_np 1-input coordinate form, unique, listdiff, ...)
  // must never enter real CUDA-graph capture/replay -- platformShouldUseGraph()
  // is supposed to be the single gate that keeps such a segment out of this
  // function entirely, routed instead through the compiled-but-not-replayed
  // executeSegmentWithGraphBackend() lane. Throw here rather than silently
  // capturing a kernel whose output extent (and therefore buffer contents)
  // is only known after this call's own execution -- a replayed graph would
  // freeze that decision and corrupt every later call with a different
  // true count. This must never be relaxed; fix the caller, not this check.
  if (seg.def.rangeHasDataDependentExtent) {
    DSP_THROW_SEG(EXECUTE, seg.def.startSlot,
                  "executeSegmentWithGpuGraph: seg[%d-%d] carries a data-dependent output "
                  "extent (ADR-0144) and must never enter CUDA-graph capture/replay -- "
                  "platformShouldUseGraph() should have routed this to "
                  "executeSegmentWithGraphBackend() instead",
                  seg.def.startSlot, seg.def.endSlot);
  }

  // All-frozen-constant segments: outputs already populated from warmup.
  // Should have been caught earlier but defend here too.
  if (seg.def.allFrozenConstants) {
    seg.exec.executionCount++;
    DSP_DIAG_SEG(EXECUTE, seg.def.startSlot,
                 "FROZEN_CONST_SKIP_GPU: seg[%d-%d] all frozen constants — skipping graph path",
                 seg.def.startSlot, seg.def.endSlot);
    return Status::OK;
  }

  // Derive segIdx for proactive eviction and OOM retry (O(1) pointer diff when in segments_).
  int segIdx = -1;
  if (!segments_.empty() && &seg >= segments_.data() &&
      &seg < segments_.data() + segments_.size()) {
    segIdx = static_cast<int>(&seg - segments_.data());
  } else {
    for (int si = 0; si < static_cast<int>(segments_.size()); si++) {
      if (&segments_[si] == &seg) { segIdx = si; break; }
    }
  }

  {
    const char* mode = seg.exec.segPhase.displayName();
    DSP_DIAG_SEG(SHAPE, seg.def.startSlot,
                 "executeSegmentWithGpuGraph: ENTER seg[%d-%d] phase=%s execCount=%d capturable=%d",
                 seg.def.startSlot, seg.def.endSlot, mode, seg.exec.executionCount, seg.def.isCapturable ? 1 : 0);
  }

  // ── Segment lifecycle: SEG_ENTER ──────────────────────────────────────
  if (Environment::getInstance().tritonVerifyKernels()) {
    // Ensure VERIFY diagnostic category is enabled and output level is FULL
    // when tritonVerifyKernels is on (may be set at runtime via Java, after
    // DspDiagnostics constructor)
    if (!DSP_DIAG_ENABLED(VERIFY)) {
      sd::graph::DspDiagnostics::getInstance().enableCategories(sd::graph::DSP_DIAG_VERIFY);
      sd::graph::DspDiagnostics::getInstance().setLevel(sd::graph::DSP_LEVEL_FULL);
    }
    const char* lifecycle = seg.exec.segPhase.displayName();
    DSP_DIAG(VERIFY, "SEG_ENTER seg[%d-%d] execCount=%d phase=%s",
             seg.def.startSlot, seg.def.endSlot, seg.exec.executionCount, lifecycle);
    // Dump external input actuality flags for first N inputs
    int detailLimit = sd::graph::DspDiagnostics::getInstance().diagDetailLimit();
    int dumpCount = std::min(numExt, detailLimit);
    for (int i = 0; i < dumpCount; i++) {
      if (externalArrays[i] != nullptr && externalArrays[i]->dataBuffer() != nullptr) {
        auto* db = externalArrays[i]->dataBuffer();
        DSP_DIAG(VERIFY, "  EXT_INPUT[%d] dtype=%s len=%lld pAct=%d sAct=%d addr=%p",
                 i, DataTypeUtils::asString(externalArrays[i]->dataType()).c_str(),
                 (long long)externalArrays[i]->lengthOf(),
                 db->isPrimaryActual() ? 1 : 0, db->isSpecialActual() ? 1 : 0,
                 DSP_BUF(externalArrays[i]));
      }
    }
    if (numExt > detailLimit) {
      DSP_DIAG(VERIFY, "  ... and %d more external inputs", numExt - detailLimit);
    }
  }

  // NOTE: Do NOT substitute effectiveExternals_ here. This function is called
  // from phaseReplay with original externalInputs. When compositeReplay is the
  // actual replay path (line ~1911), it receives externalArrays from here and
  // handles staging internally: performPreReplaySync does H2D on originals first,
  // then D2D copy to staging buffers. Substituting here would pass staging pointers
  // which would skip H2D sync on the originals (staging buffers are device-
  // authoritative), leaving Java-side input data stranded on the host.

  // If compilation previously failed validation, never try again
  if (seg.exec.segPhase.isFailed()) {
    DSP_DIAG(FALLBACK, "EXEC_SEG_FAILED_GATE: seg[%d-%d] phase=%s — returning KERNEL_FAILURE",
              seg.def.startSlot, seg.def.endSlot, seg.exec.segPhase.displayName());
    return setGpuBackendFailureDetail(
        seg, "segment entered dispatch in failed phase " +
                 std::string(seg.exec.segPhase.displayName()));
  }

  // Steady-state sealed replay fast path (mirrors NativeDynamicShapePlan_segments.cpp):
  // when this segment is already sealed on a resolved backend and neither DispatchEpoch
  // nor execution mode changed since seal, skip re-running per-slot KernelSpec admission
  // and candidate ranking on every replay.
  const uint64_t currentDispatchFp =
      sd::config::DispatchEpoch::getInstance().fingerprint();
  const bool sealedBackendValid =
      seg.exec.segPhase.isSealed() &&
      seg.resolvedGraphBackend != nullptr &&
      seg.resolvedDispatchFingerprint != 0 &&
      seg.resolvedDispatchFingerprint == currentDispatchFp &&
      seg.resolvedExecutionMode == graphExecutionMode_;

  GraphBackend* backend = seg.resolvedGraphBackend;
  GraphBackend* admitted = nullptr;
  if (sealedBackendValid) {
    admitted = backend;
  } else {
    const auto segmentCandidates = segmentGraphBackendCandidates(seg);
    if (backend == nullptr) {
      backend = segmentCandidates.empty() ? nullptr : segmentCandidates.front();
    }
    if (backend == nullptr) {
      DSP_DIAG(BACKEND, "executeSegmentWithGpuGraph: no GPU backend selected for seg[%d-%d]",
               seg.def.startSlot, seg.def.endSlot);
      return setGpuBackendFailureDetail(seg, "no GPU backend was selected");
    }
    const GraphBackendRequest backendRequest = makeSegmentGraphBackendRequest(seg);
    admitted = GraphBackendResolver::resolveFirstAdmitted(
        backendRequest, segmentCandidates, slots_, seg.def.startSlot,
        seg.def.endSlot, seg.resolvedGraphBackend);
    if (admitted == nullptr && seg.exec.segPhase.isSealed() &&
        seg.resolvedGraphBackend != nullptr &&
        std::find(segmentCandidates.begin(), segmentCandidates.end(), seg.resolvedGraphBackend) !=
            segmentCandidates.end()) {
      const LongType liveShapeKey = computeSegmentShapeKey(seg, externalArrays, numExt);
      const LongType compiledShapeKey = seg.def.shapeKeyState.compiledShapeKey;
      const bool drifted = compiledShapeKey != 0 && liveShapeKey != 0 && liveShapeKey != compiledShapeKey;
      if (drifted) {
        admitted = seg.resolvedGraphBackend;
      }
    }
  }
  const char* backendName = backend->name();
#if HAVE_TRITON
  auto* tritonBackend = dynamic_cast<TritonGraphBackend*>(backend);
#else
  void* tritonBackend = nullptr;
#endif
  if (admitted == nullptr) {
    DSP_DIAG(BACKEND,
             "executeSegmentWithGpuGraph: no resolver candidate admits seg[%d-%d]",
             seg.def.startSlot, seg.def.endSlot);
    return setGpuBackendFailureDetail(seg, "no graph backend candidate admitted the segment");
  }

  // First execution: run slot-by-slot warmup BEFORE compilation.
  if (seg.exec.segPhase.needsWarmup()) {
    // Shape key not yet computed at this point — record 0 (warmup has no cached key).
    DSP_TRACE_SEG_DISPATCH(trace_, static_cast<int8_t>(segIdx),
                           static_cast<uint8_t>(seg.def.selectedBackend),
                           seg.def.startSlot, seg.def.endSlot,
                           static_cast<uint32_t>(executeCount_), 0u);
    return segDispatchWarmup(seg, externalArrays, numExt, stream);
  }

  // Compute shape key for cache lookup.
  // When shapes are frozen and the key was already computed, reuse it — the shapes
  // cannot change so the hash is stable. Saves iterating all cross-segment inputs.
  // EXCEPTION: segments with value-dependent ops must ALWAYS recompute the shape key
  // because input VALUES (hashed by computeSegmentShapeKey for small inputs ≤32 elements)
  // can change even when shapes are frozen. Without this guard, the cached key would
  // miss value changes in reshape targets, broadcast dims, etc., causing CUDA graph
  // replay with stale output shapes.
  //
  // When shapes are frozen and the key is cached, shape key computation is skipped —
  // createValueKey/address stability checks handle value-dependent inputs separately.
  // ── Shape key: detect if segment needs recompilation ──
  // Frozen + cached key: reuse. Otherwise: compute once and cache.
  const bool hasInternalValueShapeInputs =
      dsp::segmentHasInternalValueShapeInputs(seg, slots_);
  const bool hasDynamicBoundaryInputs = seg.def.hasDynamicBoundaryInputs;
  LongType segShapeKey =
      computeSegmentShapeKey(seg, externalArrays, numExt);

  // Diagnostic: scan all outputSlots_ entries for freed DataBuffers.
  // During warmup, this runs unconditionally (handles invalidation + rebuild).
  // During frozen replay, this only runs when DSP_DIAG VERIFY is enabled —
  // stale buffers in frozen replay indicate a bug, not a recoverable state.
  bool runStaleBufferScan = planLifecycle_.isSlotBySlot() ||
                            DspDiagnostics::getInstance().isEnabled(DSP_DIAG_VERIFY);

  // View-producer slots that wrap a placeholder DataBuffer are legitimately
  // stale whenever SameDiff replaces the placeholder between calls (e.g.
  // EMULATED_REPLAY supplies a fresh external input every step). Refresh
  // those wrappers in place on EVERY frozen replay — the gate below only
  // controls the expensive stale-buffer scan, but view-wrapper refresh must
  // always run or the slot's DataBuffer will dangle into slot-by-slot exec,
  // where writeOutputSlot's frozen-phase guard rejects the replacement as a
  // lifecycle violation.
  if (!planLifecycle_.isSlotBySlot()) {
    // refreshStaleViewWrappersInSegment self-marks args stale (markArgsStale) when
    // it refreshes/demotes wrappers — fresh wrappers expose new device addresses,
    // forcing the argTable refresh on the next replay (graph stays valid; no
    // recapture). No manual bump+reset needed here.
    int viewRefreshResult =
        refreshStaleViewWrappersInSegment(seg, externalArrays, numExt);
    if (viewRefreshResult > 0) {
      DSP_DIAG(MEMORY,
               "executeSegmentWithGpuGraph: refreshed %d stale view wrappers in seg[%d-%d]",
               viewRefreshResult, seg.def.startSlot, seg.def.endSlot);
    }
  }

  if (runStaleBufferScan) {
    int invalidCount = 0;
    dsp::forEachSegmentOutputSlot(
        slots_, numSlots_, seg.def.startSlot, seg.def.endSlot,
        totalOutputSlots_, [&](int opIndex, int outputSlot, int) {
          // Never invalidate frozen constant outputs — their buffers were
          // validated at classification time and hold frozen refs.
          if (slots_[opIndex].frozenConstantSlot()) return;
          NDArray* cached = outputSlots_[outputSlot];
          if (cached != nullptr && cached->hasValidShapeInfo() && !cached->isEmpty()) {
            auto* db = cached->dataBuffer();
            if (db == nullptr || !db->isValid()) {
              DSP_DIAG_SLOT(MEMORY, outputSlot,
                            "STALE outputSlots_[%d] produced by op[%d] detected "
                            "(arr=%p, db=%p, dbValid=%d, frozenConst=%d). Invalidating.",
                            outputSlot, opIndex, (void*)cached, (void*)db,
                            db ? (db->isValid() ? 1 : 0) : -1,
                            slots_[opIndex].frozenConstantSlot() ? 1 : 0);
              outputSlots_[outputSlot] = nullptr;
              if (slots_[opIndex].slotPhase.isSealed() &&
                  slots_[opIndex].slotPhase.isConstant) {
                slots_[opIndex].slotPhase.isConstant = false;
              }
              invalidCount++;
            }
          }
        });
    for (int ei = 0; ei < numExt; ei++) {
      NDArray* ext = externalArrays[ei];
      if (ext != nullptr && !ext->isEmpty()) {
        auto* db = ext->dataBuffer();
        if (db == nullptr || !db->isValid()) {
          DSP_DIAG(MEMORY, "STALE externalInput[%d] detected "
                           "(arr=%p, db=%p, dbValid=%d)",
                   ei, (void*)ext, (void*)db, db ? (db->isValid() ? 1 : 0) : -1);
          invalidCount++;
        }
      }
    }
    if (invalidCount > 0) {
      DSP_DIAG(MEMORY, "executeSegmentWithGpuGraph: found %d stale entries in slot/external arrays",
               invalidCount);
      if (!planLifecycle_.isSlotBySlot() && seg.exec.executionCount > 1) {
        // After warmup with frozen shapes, stale buffers mean a bug in array lifecycle management
        REQUIRE_TRUE(false, 0, "Stale buffer detected after warmup (executionCount=%d, frozen=%d, "
                               "invalidCount=%d) in seg[%d-%d]. This indicates a bug in DSP array persistence.",
                     seg.exec.executionCount, (int)planLifecycle_.isShapesFrozen(), invalidCount,
                     seg.def.startSlot, seg.def.endSlot);
      }
      // During warmup/transitions, invalidate and re-execute
      SegmentLifecycle::invalidateForRebuild(this, seg, "stale_view_wrappers");
      markBatchD2DInvalidated(seg, "stale_view_wrappers");
      DSP_THROW_SEG(COMPILE, seg.def.startSlot,
                    "graph invalidated for seg[%d-%d] due to %d stale view wrapper entries",
                    seg.def.startSlot, seg.def.endSlot, invalidCount);
    }
  }

  // Pre-execution: ensure all output slots in the segment have live arrays.
  // The Triton kernel's arg mapping references outputSlots_ for both inputs
  // (from prior ops) and outputs (to write results). Slot-by-slot warmup may
  // have released intermediate arrays via releaseAtStep_, leaving entries null.
  // First restore from outputSlots_, then allocate any remaining nulls
  // using cached shape info from warmup.
  //
  //  This MUST happen BEFORE compilation. The compiler resolves
  // arg mappings from outputSlots_ — if intermediate slots are null (released
  // after warmup), the compiler omits them from the arg table, producing
  // sub-kernels with missing inputs that read stale/garbage data on first
  // execution. By populating all slots before compilation, the compiler sees
  // all arrays and builds correct arg mappings.
  //
  // IMPORTANT: Java may close() output arrays between execution steps (e.g.,
  // prefill KV outputs via setCloseable(true)+close()). This frees the underlying
  // DataBuffer while outputSlots_ still holds the NDArray*. Validate the
  // DataBuffer before reusing — invalidate entries pointing to freed buffers.
  //
  //  If any output slot within the segment is allocated at a NEW address
  // (different from capture time), the cached CUDA graph becomes invalid. Triton
  // arg tables are refreshed with new addresses, but native ops (cuBLAS matmul)
  // have addresses baked into the graph. This address inconsistency causes the
  // graph to read stale data from old addresses while Triton writes to new ones.
  // Track any new allocations and invalidate the graph if needed.
  //
  // OPTIMIZATION: Skip when shapes are frozen and we have a valid replay handle.
  // In frozen replay, outputSlots_ are stable — no arrays are released or freed
  // between steps. Segments without a replay handle (pre-capture) MUST always
  // get pre-exec restoration — cleanup may have nulled cross-segment input slots.
  int preExecAllocCount = 0;
  if (!(!planLifecycle_.isSlotBySlot() && seg.exec.replayHandle != nullptr)) {
    for (int stepIdx = seg.def.startSlot; stepIdx <= seg.def.endSlot; stepIdx++) {
      NativeSlot& slot = slots_[stepIdx];
      // Validate input DataBuffers — Java close() may have freed them.
      for (int i = 0; i < slot.wiring.numInputs; i++) {
        int srcIdx = slot.wiring.inputSourceIndices[i];
        if (srcIdx >= 0 && srcIdx < totalOutputSlots_ && outputSlots_[srcIdx] != nullptr) {
          // srcIdx is a flat output slot. Resolve its producing operation
          // before consulting operation-slot lifecycle state.
          const int producerOp = dsp::findSegmentOutputProducer(
              slots_, numSlots_, 0, numSlots_ - 1, totalOutputSlots_, srcIdx);
          // Skip frozen constants — their buffers are protected by frozen refs.
          if (producerOp >= 0 && slots_[producerOp].frozenConstantSlot()) continue;
          // Empty arrays (including optional attention outputs) intentionally have
          // no payload. A missing DataBuffer does not make their shape-only binding stale.
          if (outputSlots_[srcIdx]->hasValidShapeInfo() && outputSlots_[srcIdx]->isEmpty()) continue;
          auto* db = outputSlots_[srcIdx]->dataBuffer();
          if (db == nullptr || !db->isValid()) {
            outputSlots_[srcIdx] = nullptr;
            if (producerOp >= 0 && slots_[producerOp].slotPhase.isSealed() &&
                slots_[producerOp].slotPhase.isConstant) {
              slots_[producerOp].slotPhase.isConstant = false;  // PRIMARY: demote constant → sealed
            }
          }
        }
      }
      // Validate or allocate output slot entries
      for (int i = 0; i < slot.wiring.numOutputs; i++) {
        int slotIdx = slot.wiring.outputSlotIndices[i];
        if (slotIdx < 0 || slotIdx >= totalOutputSlots_) continue;
        // DIAGNOSTIC: trace configured slot pre-exec validation (ND4J_DSP_TRACE_SLOT)
        if (DSP_DIAG_ENABLED(MEMORY)) {
          int ts = sd::graph::DspDiagnostics::getInstance().traceSlot();
          if (ts >= 0 && slotIdx == ts && !planLifecycle_.isSlotBySlot()) {
            auto* arr = outputSlots_[slotIdx];
            auto* db = arr != nullptr ? arr->dataBuffer() : nullptr;
            DSP_DIAG_SLOT(MEMORY, stepIdx,
                          "PRE_EXEC_VALIDATE: slot=%d arr=%p db=%p valid=%d exec=%d",
                          slotIdx, (void*)arr, (void*)db,
                          db != nullptr && db->isValid() ? 1 : 0,
                          seg.exec.executionCount);
          }
        }
        // Preserve intentional empty placeholders: restoring their logical shape as
        // dense storage would materialize unused attention scores/logits on every prefill.
        if (outputSlots_[slotIdx] != nullptr && outputSlots_[slotIdx]->hasValidShapeInfo() &&
            outputSlots_[slotIdx]->isEmpty()) continue;
        // Validate existing entry — skip frozen constants (protected by frozen refs)
        if (outputSlots_[slotIdx] != nullptr && !slot.frozenConstantSlot()) {
          auto* db = outputSlots_[slotIdx]->dataBuffer();
          if (db == nullptr || !db->isValid()) {
            if (DSP_DIAG_ENABLED(MEMORY)) {
              int ts = sd::graph::DspDiagnostics::getInstance().traceSlot();
              if (ts >= 0 && slotIdx == ts) {
                DSP_DIAG_SLOT(MEMORY, stepIdx,
                              "PRE_EXEC_NULL: slot=%d db=%p was nullOrInvalid exec=%d",
                              slotIdx, (void*)db, seg.exec.executionCount);
              }
            }
            outputSlots_[slotIdx] = nullptr;
            if (stepIdx < numSlots_ && slots_[stepIdx].slotPhase.isSealed() && slots_[stepIdx].slotPhase.isConstant) {
              slots_[stepIdx].slotPhase.isConstant = false;  // PRIMARY: demote constant → sealed
            }
          }
        }
        if (outputSlots_[slotIdx] == nullptr) {
          // After warmup with frozen shapes, null output slots indicate a persistence bug.
          // Frozen constant slots are exempt (they never allocate output arrays).
          // Warn but continue — the allocation path below will recover.
          if (!planLifecycle_.isSlotBySlot() && seg.exec.executionCount > 1 && !slot.frozenConstantSlot()) {
            DSP_DIAG_SLOT(VERIFY, slotIdx,
                          "BUG: Null output slot %d (%s) after warmup with frozen shapes — persistence bug. execCount=%d",
                          slotIdx, slot.ident.opName.c_str(), seg.exec.executionCount);
          }
          // Phase assertion: allocating a new NDArray during REPLAYING phase is a bug.
          // Output slots should already be populated from warmup/capture. New allocations
          // during replay mean the slot was freed or not persisted correctly.
          if (seg.exec.segPhase.isSealed() && !slot.frozenConstantSlot()) {
            DSP_DIAG(EXECUTE, "PHASE_VIOLATION: new NDArray allocation for slot %d (%s) during "
                              "SEALED phase — output should already exist from warmup. "
                              "seg[%d-%d] execCount=%d planPhase=%s",
                     slotIdx, slot.ident.opName.c_str(),
                     seg.def.startSlot, seg.def.endSlot, seg.exec.executionCount,
                     planLifecycle_.displayName());
            REQUIRE_TRUE(false, 0,
                         "DSP phase contract violation: new NDArray allocation for slot %d (%s) "
                         "during REPLAYING phase for seg[%d-%d].",
                         slotIdx, slot.ident.opName.c_str(), seg.def.startSlot, seg.def.endSlot);
          }
          // Allocate from cached shape info (populated during warmup)
          const LongType* shapeInfo = nullptr;
          if (i < static_cast<int>(slot.shapeCache.cachedOutputShapes.size()) && slot.shapeCache.cachedOutputShapes[i]) {
            shapeInfo = slot.shapeCache.cachedOutputShapes[i];
          }
          // For identity/view-like ops that don't cache output shapes,
          // derive the shape from the first input source's existing array
          if (!shapeInfo && slot.wiring.numInputs > 0) {
            int srcIdx = slot.wiring.inputSourceIndices[0];
            NDArray* srcArr = planSourceArray(srcIdx, externalArrays, numExt, outputSlots_, totalOutputSlots_);
            if (srcArr) shapeInfo = srcArr->shapeInfo();
          }
          if (shapeInfo) {
            auto dt = ArrayOptions::dataType(shapeInfo);
            // For cast ops, the output type must match the declared target type,
            // not the input type. When cachedOutputShapes is empty and the
            // using the input source's shape, the dtype would be wrong
            // (e.g., INT64 input for a cast-to-FLOAT op).
            if (slot.ident.op && slot.ident.op->getOpDescriptor() &&
                slot.ident.op->getOpDescriptor()->hasAnyTrait(sd::ops::OP_TRAIT_CAST) &&
                slot.args.numIArgs > 0 && slot.args.iArgs) {
              auto castDt = static_cast<DataType>(slot.args.iArgs[0]);
              if (castDt != dt) {
                DSP_DIAG(EXECUTE, "PRE_EXEC_ALLOC: cast dtype override slot=%d from %s to %s",
                         slotIdx, DataTypeUtils::asString(dt).c_str(),
                         DataTypeUtils::asString(castDt).c_str());
                dt = castDt;
              }
            }
            auto order = shape::order(shapeInfo);
            LongType rank = shape::rank(shapeInfo);
            std::vector<LongType> shapeVec(rank);
            for (int d = 0; d < rank; d++) shapeVec[d] = shapeInfo[d + 1];
            // Restoration allocates plan-owned storage just like normal slot execution.
            // Register before publication so a validation exception still leaves an owner;
            // replacements and teardown must not treat this allocation as a borrowed input.
            auto* arr = registerOwned(new NDArray(order, shapeVec, dt));
            writeOutputSlot(slotIdx, arr, "pre-exec-restore");
            preExecAllocCount++;
            {
              int ts = sd::graph::DspDiagnostics::getInstance().traceSlot();
              if (ts >= 0 && slotIdx == ts) {
                auto* newDb = arr != nullptr ? arr->dataBuffer() : nullptr;
                DSP_DIAG_SLOT(MEMORY, stepIdx,
                              "PRE_EXEC_ALLOC: slot=%d arr=%p db=%p exec=%d",
                              slotIdx, (void*)arr, (void*)newDb, seg.exec.executionCount);
              }
            }
            if (Environment::getInstance().tritonVerifyKernels()) {
              DSP_DIAG(VERIFY, "SLOT_WRITE slot=%d tag=ALLOC dtype=%s len=%lld addr=%p",
                       slotIdx, DataTypeUtils::asString(dt).c_str(),
                       (long long)arr->lengthOf(), DSP_BUF(arr));
            }
          }
        }
      }
    }
  } // end if (!(planLifecycle_.isShapesFrozen() && replayHandle))

  // ── COMPILE DISPATCH ──────────────────────────────────────────────────────
  // segDispatchCompile handles: phase guard, shape-change mini-warmup,
  // backend->compileSegment(), markCompiled(), and first-compilation audit.
  // segShapeKey is passed by reference — shape-change recompile updates it.
  // Pre-exec output slot allocation above ensures all slots are populated
  // before the compiler resolves arg mappings.
  {
    if (seg.exec.segPhase.needsCompile()) {
      DSP_TRACE_SEG_DISPATCH(trace_, static_cast<int8_t>(segIdx),
                             static_cast<uint8_t>(seg.def.selectedBackend),
                             seg.def.startSlot, seg.def.endSlot,
                             static_cast<uint32_t>(executeCount_),
                             static_cast<uint64_t>(segShapeKey));
    }
    bool invocationSatisfiedByWarmup = false;
    auto compileStatus = segDispatchCompile(
        seg, externalArrays, numExt, stream, segShapeKey,
        invocationSatisfiedByWarmup);
    if (compileStatus != Status::OK) {
      DSP_TRACE_ERROR(trace_, static_cast<int8_t>(segIdx), seg.def.startSlot,
                      static_cast<uint32_t>(executeCount_),
                      static_cast<uint64_t>(compileStatus));
      setGpuBackendFailureDetail(
          seg, "compile dispatch returned status " +
                   std::to_string(static_cast<int>(compileStatus)));
      return compileStatus;
    }
    if (invocationSatisfiedByWarmup) {
      DSP_DIAG(EXECUTE,
               "SHAPE_CHANGE_WARMUP_OUTPUT_COMMITTED: seg[%d-%d] key=%lld — capture deferred to next invocation",
               seg.def.startSlot, seg.def.endSlot,
               static_cast<long long>(segShapeKey));
      return Status::OK;
    }
    backend = seg.resolvedGraphBackend;
    if (backend == nullptr) {
      return setGpuBackendFailureDetail(seg, "compiled segment lost its resolved backend");
    }
    backendName = backend->name();
#if HAVE_TRITON
    tritonBackend = dynamic_cast<TritonGraphBackend*>(backend);
#endif
    // NOTE: shapeKeyState.markCompiled(segShapeKey) is now called inside
    // segDispatchCompile, only when compilation actually occurs. Previously
    // it was unconditional here, which on exec2 with changed shapes (KV cache
    // growth) overwrote compiledShapeKey with a value that had no compiled
    // kernel in the Triton cache — causing KERNEL_FAILURE on lookup.
  }

  // If any output slots were re-allocated at new addresses, the cached CUDA graph
  // is invalid — native ops (cuBLAS) have the old addresses baked in while Triton
  // arg tables were refreshed with new addresses. Invalidate and re-capture.
  // Check both monolithic (replayHandle non-null) and composite
  // (hasCompositeHandles) paths — composite sentinels have state=EMPTY.
  bool hasAnyCapturedGraph = (seg.exec.replayHandle != nullptr) || hasCompositeHandles(seg);
  if (preExecAllocCount > 0 && hasAnyCapturedGraph) {
    DSP_DIAG(EXECUTE, "GRAPH INVALIDATED: %d output slots re-allocated at new addresses "
                      "(cache entries freed by Java). seg[%d-%d] will re-capture.",
             preExecAllocCount, seg.def.startSlot, seg.def.endSlot);
    SegmentLifecycle::invalidateForRebuild(this, seg, "output_addr_change");
    markBatchD2DInvalidated(seg, "output_addr_change");
  }

  // CUDA graph capture is BLOCKED when tritonSkipKernels=true. Without Triton
  // kernels, capture bakes syncToSpecial() H2D memcpy nodes into the graph.
  // On replay these overwrite freshly-synced device data with stale values.
  // Debug mode disables graph capture: debug tracing adds syncToHost calls
  // that cannot be captured and cause capture workspace OOM.
  // Capture gate. ModeContract.isSlotBySlot is the PERMANENT mode guard: it blocks
  // GEM_SLOT_BY_SLOT regardless of phase. Without it, SLOT_BY_SLOT composite-captured
  // the 2419-slot prefill and OOM-crashed once shapes froze and the TRANSIENT
  // planLifecycle_.isSlotBySlot() warmup guard went false. usesGraphCapture lets an
  // explicit graph mode (CUDA_GRAPHS/NVRTC_JIT/PTX_JIT/TRITON/AUTO) capture even when
  // tritonGraphCapture() is false (BenchmarkConfigApplier resets it for non-Triton
  // configs) — else NVRTC_JIT/PTX_JIT hit the MODE VIOLATION throw (NDSP.cpp:3948).
  const ModeContract modeContract = ModeContract::forMode(graphExecutionMode_);
  bool allowTritonCudaGraphReplay =
      (Environment::getInstance().tritonGraphCapture() || modeContract.usesGraphCapture)
      && !modeContract.isSlotBySlot
      && !planLifecycle_.isSlotBySlot()
      && !Environment::getInstance().tritonSkipKernels();

  int captureMinExec = Environment::getInstance().tritonCaptureMinExec();
  bool forceRecaptureEnabled = Environment::getInstance().tritonForceRecapture();
  // hasReplayHandle is true for both monolithic (READY handle) and composite
  // (EMPTY sentinel). In both cases it blocks new monolithic capture.
  bool hasReplayHandle = (seg.exec.replayHandle != nullptr);
  bool replayHandleNull = (seg.exec.replayHandle == nullptr);
  bool hasComposite = hasCompositeHandles(seg);  // true only for composite-captured segments
  bool notCaptureFailed = !seg.exec.compilationFailed;
  bool execCountInWindow =
      seg.exec.captureWarmupWindowSatisfied(captureMinExec);
  bool hasCudaStream = (cudaStr != nullptr);
  bool requiresOrderedGapCapture = false;

  DSP_DIAG(EXECUTE, "=== CAPTURE DECISION CHECK seg[%d-%d] ===", seg.def.startSlot, seg.def.endSlot);
  DSP_DIAG(EXECUTE, "  tritonGraphCapture()=%d, planFrozen=%d, tritonSkipKernels=%d => allowTritonCudaGraphReplay=%d",
           Environment::getInstance().tritonGraphCapture() ? 1 : 0,
           planLifecycle_.isShapesFrozen() ? 1 : 0,
           Environment::getInstance().tritonSkipKernels() ? 1 : 0,
           allowTritonCudaGraphReplay ? 1 : 0);
  DSP_DIAG(EXECUTE, "  seg.exec.executionCount=%d, rebuildWarmupCaptureCredit=%d, captureMinExec=%d, window=[%d,inf), inWindow=%d",
           seg.exec.executionCount,
           seg.exec.hasBoundedRebuildWarmupCaptureCredit() ? 1 : 0,
           captureMinExec, captureMinExec, execCountInWindow ? 1 : 0);
  // hasReplayHandle=1 + hasComposite=1 means composite-captured (sentinel + island handles).
  // hasReplayHandle=1 + hasComposite=0 means monolithic-captured (full graph in replayHandle).
  // hasReplayHandle=0 means no capture yet.
  DSP_DIAG(EXECUTE, "  hasReplayHandle=%d, replayHandleNull=%d, hasCompositeHandles=%d",
           hasReplayHandle ? 1 : 0, replayHandleNull ? 1 : 0, hasComposite ? 1 : 0);
  DSP_DIAG(EXECUTE, "  compilationFailed=%d, cudaStr!=nullptr=%d",
           seg.exec.compilationFailed ? 1 : 0, hasCudaStream ? 1 : 0);

  bool shouldCaptureTritonGraph = false;

  int tritonGapSlotCount = 0;
  bool nativeOnlyCapture = false;
  bool gapSlotsComputed = false;
  auto computeGapSlotsIfNeeded = [&]() {
    if (gapSlotsComputed) return;
    gapSlotsComputed = true;
#if HAVE_TRITON
    // Composite schedule is built at compiledByBackend-set-time (capture and
    // direct paths in segDispatchCaptureOrDirect).  All-gap detection is handled
    // by platformShouldUseGraph() — the single eligibility gate.
    if (tritonBackend != nullptr) {
      auto gapSlots = tritonBackend->getGapSlots(seg, slots_, outputSlots_, totalOutputSlots_);
      tritonGapSlotCount = static_cast<int>(gapSlots.size());
      int totalSegSlots = seg.def.endSlot - seg.def.startSlot + 1;
      const bool allSlotsAreGaps = (tritonGapSlotCount == totalSegSlots);
      // A monolithic graph replays every host decision made while it was
      // captured: a slot that reads device values on the host (an axis or size
      // tensor) would replay its capture-time value. Such a segment takes the
      // ordered composite path, which keeps that slot live and still captures
      // the capture-safe runs around it.
      bool hasLiveHostSlot = false;
      for (int s = seg.def.startSlot; s <= seg.def.endSlot && !hasLiveHostSlot; s++) {
        hasLiveHostSlot = slots_[s].requiresLiveHostExecution();
      }
      // A member of a batched GEMM group that spans segments is computed by the
      // group's one batched call, which a live dispatch site issues. Baked into this
      // segment's graph it would run as a lone matmul on every replay, and a trigger
      // baked that way would keep the whole group from ever dispatching. Such a slot
      // stays live, on the same ordered path a host-reading slot takes.
      bool hasCrossSegmentGroupSlot = false;
      for (int s = seg.def.startSlot;
           s <= seg.def.endSlot && !hasCrossSegmentGroupSlot &&
           s < static_cast<int>(slotToBatchedGemmGroup_.size()); s++) {
        const int groupIdx = slotToBatchedGemmGroup_[s];
        if (groupIdx < 0 || groupIdx >= static_cast<int>(batchedGemmGroups_.size())) continue;
        for (int memberSlot : batchedGemmGroups_[groupIdx].slotIndices) {
          if (memberSlot < seg.def.startSlot || memberSlot > seg.def.endSlot) {
            hasCrossSegmentGroupSlot = true;
            break;
          }
        }
      }
      const bool keepsSlotLive = hasLiveHostSlot || hasCrossSegmentGroupSlot;
      if (!gapSlots.empty() && (!allSlotsAreGaps || keepsSlotLive)) {
        requiresOrderedGapCapture = true;
      }
      nativeOnlyCapture = allSlotsAreGaps && !keepsSlotLive;
    }
#else
    seg.exec.compositeReplaySchedule = ReplaySchedule();
#endif
  };
  // For a sealed, already-captured segment on steady-state replay, capture is
  // unreachable unless segDispatchReplay falls through — skip the mutex-locked
  // Triton cache lookup + gap set construction until/unless capture runs.
  if (sealedBackendValid && hasReplayHandle && !forceRecaptureEnabled &&
      seg.exec.replayStability.valid()) {
    tritonGapSlotCount = seg.exec.replayStability.gapSlotCount();
  } else {
    computeGapSlotsIfNeeded();
  }

  // When ANY gap slots exist, use native-only monolithic capture. This captures
  // ALL ops (Triton islands + cuBLAS gaps) into a single CUDA graph via
  // executeSlot() on the capture stream. Phases stay linear: no composite
  // schedule, no demotion, no re-capture. The monolithic graph is complete.
  //
  // Previously, mixed segments used Triton capture (which skips gap ops) then
  // tried composite replay (islands from sub-graphs + gaps live). This required
  // demotion from monolithic→composite and caused error 700 crashes. Native-only
  // capture avoids all of this by recording everything in one graph.
  // Mixed segments (Triton islands + cuBLAS gaps) MUST take the COMPOSITE path:
  // islands captured into sub-graphs, cuBLAS gaps replayed LIVE each step with fresh
  // inputs. Monolithic native-only capture BAKES the gap matmuls (embedding/KV -> logits)
  // at capture-time addresses+VALUES into a single graph, so every replay reads frozen
  // capture-time state and the decode self-locks on one token. That freeze is
  // non-deterministic: a "lucky" capture (buffers already hold sane values) looks varied,
  // while most captures replay stale state. Composite replay re-executes the gaps
  // each step and preserves both correctness and REPLAYING performance.
  bool forceNativeCapture = false;
  (void)tritonGapSlotCount;

  bool captureWindowSatisfied = execCountInWindow || requiresOrderedGapCapture;

  shouldCaptureTritonGraph = allowTritonCudaGraphReplay &&
                             seg.exec.segPhase.needsCapture() &&
                             !hasReplayHandle &&
                             replayHandleNull &&
                             notCaptureFailed &&
                             captureWindowSatisfied &&
                             hasCudaStream;

  if (requiresOrderedGapCapture) {
    DSP_DIAG(EXECUTE,
             "GAP_CAPTURE_MODE: seg[%d-%d] has %d gap slots — %s",
             seg.def.startSlot, seg.def.endSlot, tritonGapSlotCount,
             forceNativeCapture
               ? "native-only monolithic capture (gaps INCLUDED in CUDA graph)"
               : "ordered gap capture (gaps excluded, composite replay)");
  }

  DSP_DIAG(EXECUTE, "  => shouldCaptureTritonGraph=%d", shouldCaptureTritonGraph ? 1 : 0);
  if (!shouldCaptureTritonGraph) {
    if (!allowTritonCudaGraphReplay)
      DSP_DIAG(EXECUTE, "  BLOCKED: allowTritonCudaGraphReplay=false (tritonGraphCapture=%d OR planFrozen=%d OR tritonSkipKernels=%d)",
               Environment::getInstance().tritonGraphCapture() ? 1 : 0, planLifecycle_.isShapesFrozen() ? 1 : 0,
               Environment::getInstance().tritonSkipKernels() ? 1 : 0);
    if (!seg.exec.segPhase.needsCapture())
      DSP_DIAG(EXECUTE, "  BLOCKED: segment lifecycle=%s (capture requires BUILDING:CAPTURING)",
               seg.exec.segPhase.displayName());
    if (!replayHandleNull)
      DSP_DIAG(EXECUTE, "  BLOCKED: replayHandle already exists (%s capture already done or in progress)",
               hasComposite ? "composite" : "monolithic");
    if (seg.exec.compilationFailed)
      DSP_DIAG(EXECUTE, "  BLOCKED: compilationFailed=true (previous capture failed, warmup path only)");
    if (!captureWindowSatisfied)
      DSP_DIAG(EXECUTE, "  BLOCKED: executionCount=%d below captureMinExec=%d",
               seg.exec.executionCount, captureMinExec);
    if (!hasCudaStream)
      DSP_DIAG(EXECUTE, "  BLOCKED: cudaStr=nullptr (no CUDA stream available)");
  } else {
    DSP_DIAG(EXECUTE, "  >>> CAPTURE WILL BE ATTEMPTED <<<");
  }
  DSP_DIAG(EXECUTE, "=== END CAPTURE DECISION CHECK ===");

  // NOTE: shouldCaptureTritonGraph is ONLY checked when we don't have a captured graph.
  // Once captured, we use useFastReplay based on generation counter, not executionCount.
  // The executionCount window check prevents repeated capture attempts after success.

  // OPTIMIZATION: When generation matches (no addr drift), skip the expensive
  // hash/comparison loops over all external inputs.
  LongType segInputAddrKey;
  bool extAddrsStable;
  LongType createValueKey;
  bool canSkipReplayInvariantRecompute =
      !seg.exec.needsArgRefresh() && allowTritonCudaGraphReplay &&
      !hasInternalValueShapeInputs &&
      !hasDeviceManagedExternalInputs(externalArrays, numExt);
  if (canSkipReplayInvariantRecompute) {
    // Fast path: arg table is stable, all addresses are known-good
    DSP_DIAG_SEG(EXECUTE, seg.def.startSlot,
                 "seg[%d-%d] needsArgRefresh()=false → FAST PATH (skip addr/createValue recompute)",
                 seg.def.startSlot, seg.def.endSlot);
    segInputAddrKey = seg.exec.capturedInputAddrKey;
    extAddrsStable = true;
    createValueKey = seg.exec.capturedCreateValueKey;
  } else {
    segInputAddrKey = computeSegmentInputAddrKey(seg, externalArrays, numExt);
    // ── THE external-address-stability decision (single point of truth) ──
    // For graph backends wrapped in platform replay (for example Triton), the
    // graph is captured against STAGING buffers
    // (ensureAndSyncStagingBuffers) that are stable for the plan's lifetime. The RAW
    // external input addresses churn every step — fresh Java-side placeholder wrappers —
    // but the captured graph reads from the stable staging buffers, so that churn is
    // BENIGN: the graph's address dependencies do not move. Comparing the raw input key
    // against the staged captured key could therefore NEVER match → extAddrsStable stuck
    // false → needsArgRefresh stuck true → argStable false → segmentHasStablePointersForPlanPhase
    // false → the plan never promoted SHAPES_FROZEN -> REPLAYING (permanent slot-by-slot,
    // ~8 tok/s) despite a ready graph. A captured Triton graph is address-stable by
    // construction; REAL drift (output-buffer realloc / workspace release) is caught
    // separately by capturedSlotAddrHash. Backends that bake the ACTUAL input device
    // addresses (e.g. CUDA_GRAPHS) snapshot them → compare via externalAddrsMatch; if no
    // snapshot exists, fall back to the legacy raw key. This was the root of "we keep
    // struggling with code paths": the address-stability answer differed by path/source.
    if (seg.resolvedGraphBackend != nullptr &&
        seg.exec.capturedInputAddrKey != 0) {
      extAddrsStable = true;
    } else if (seg.exec.replayHandle &&
               !seg.exec.replayHandle->getCapturedExternalAddresses().empty()) {
      extAddrsStable = externalAddrsMatch(seg, externalArrays, numExt);
    } else if (seg.exec.capturedInputAddrKey != 0) {
      extAddrsStable = (seg.exec.capturedInputAddrKey == segInputAddrKey);
    } else {
      extAddrsStable = false;
    }
    createValueKey = computeCreateOpValueKey(seg, externalArrays, numExt);
    DSP_DIAG(EXECUTE, "ADDR_CHECK_SLOW: seg[%d-%d] extAddrsStable=%d addrKey=%lld (cached=%lld)",
             seg.def.startSlot, seg.def.endSlot, extAddrsStable ? 1 : 0,
             (long long)segInputAddrKey, (long long)seg.exec.capturedInputAddrKey);
  }
  bool createValuesStable = (createValueKey == 0) ||  // no create ops
                            (seg.exec.capturedCreateValueKey == createValueKey);
  // ── Record the replay-stability decision in ONE place (encapsulated), then drive the
  // arg-generation counter from its verdict. Replaces the scattered extAddrs/createValues/
  // shapeKey checks that were recomputed independently per path (the desync that blocked
  // REPLAYING). Observable post-decode via getPlanSegmentStatisticsJson — DSP_DIAG is
  // silent in the native op. computeCreateOpValueKey() is schedule-aware: it hashes
  // only create ops whose values are actually baked into a graph. Live composite
  // gap creates and monolithic create-excluded slots return key=0 and are stable.
  {
    const bool shapeKeyStable = (seg.exec.cachedShapeKey == 0) || (seg.exec.cachedShapeKey == segShapeKey);
    seg.exec.replayStability.record(extAddrsStable,
                                    createValuesStable || seg.exec.createOpsExcludedFromGraph,
                                    shapeKeyStable,
                                    hasInternalValueShapeInputs || hasDynamicBoundaryInputs,
                                    tritonGapSlotCount);
    // Only value-shape segments can go stale on value/addr churn; sync the generation
    // counter to the verdict (recover when stable, invalidate when not). Not gated on the
    // prior state — that one-way latch was a prior bug that made recovery unreachable.
    if (hasInternalValueShapeInputs || hasDynamicBoundaryInputs) {
      const bool wasStable = !seg.exec.needsArgRefresh();
      const bool nowStable = seg.exec.replayStability.isStable();
      if (wasStable && !nowStable)      seg.exec.bumpArgGeneration();
      else if (!wasStable && nowStable) seg.exec.markArgsCurrent();
    }
  }
  // Create-value-key invalidation: only for MONOLITHIC captures where create ops
  // (ConstantOfShape, etc.) may be baked into the CUDA graph with specific memset sizes.
  // Composite captures only skip invalidation when computeCreateOpValueKey()
  // proves the create op is live (key=0). If a composite key mismatch remains,
  // a merged/island graph has a baked stale create value and must be rebuilt.
  //
  // ALSO skip invalidation for native-only (CUDA) monolithic captures where
  // value-shape create ops were EXCLUDED from the graph (createOpsExcludedFromGraph=true).
  // Those ops execute live before each cudaGraphLaunch (see replayMonolithicGraph),
  // so their input values changing per decode step is handled naturally — no need
  // to invalidate and re-capture the entire graph.
  auto rebuildForCreateValueDrift = [&](const char* reason) -> Status {
    const LongType capturedCreateValueKeyBefore =
        seg.exec.capturedCreateValueKey;
    Status rebuildStatus = runBoundedSegmentRebuildWarmup(
        seg, externalArrays, numExt, stream, reason);
    markReplayInvariantInvalidatedForDispatch(
        seg, reason, extAddrsStable, hasReplayHandle, replayHandleNull,
        hasComposite);
    if (rebuildStatus != Status::OK) return rebuildStatus;

    LongType rebuiltShapeKey = computeSegmentShapeKey(
        seg, externalArrays, numExt);
    char compileReason[160];
    std::snprintf(compileReason, sizeof(compileReason),
                  "%s (createValueKey %lld->%lld)", reason ? reason : "?",
                  static_cast<long long>(capturedCreateValueKeyBefore),
                  static_cast<long long>(createValueKey));
    recordMidExecutionCompile(seg.def.startSlot, seg.def.endSlot, compileReason);
    bool compileWarmupSatisfied = false;
    return segDispatchCompile(seg, externalArrays, numExt, stream,
                              rebuiltShapeKey, compileWarmupSatisfied);
  };

  if (!createValuesStable && seg.exec.replayHandle && !hasComposite &&
      !seg.exec.createOpsExcludedFromGraph) {
    DSP_DIAG(EXECUTE, "CREATE_VALUE_KEY mismatch: captured=%lld current=%lld → invalidating MONOLITHIC graph seg[%d-%d]",
             (long long)seg.exec.capturedCreateValueKey, (long long)createValueKey, seg.def.startSlot, seg.def.endSlot);
    return rebuildForCreateValueDrift("create_value_key_mismatch");
  } else if (!createValuesStable && !hasComposite && seg.exec.createOpsExcludedFromGraph) {
    DSP_DIAG(EXECUTE, "CREATE_VALUE_KEY mismatch: captured=%lld current=%lld — MONOLITHIC seg[%d-%d] "
             "skipping invalidation (create ops excluded from graph, execute live at replay)",
             (long long)seg.exec.capturedCreateValueKey, (long long)createValueKey,
             seg.def.startSlot, seg.def.endSlot);
  } else if (!createValuesStable && hasComposite) {
    DSP_DIAG(EXECUTE, "CREATE_VALUE_KEY mismatch: captured=%lld current=%lld — invalidating "
             "COMPOSITE graph seg[%d-%d] (captured create value changed)",
             (long long)seg.exec.capturedCreateValueKey, (long long)createValueKey,
             seg.def.startSlot, seg.def.endSlot);
    return rebuildForCreateValueDrift(
        "composite_create_value_key_mismatch");
  }

  // Triton graph replay conditions:
  // 1. Shape key matches (frozen shapes)
  // 2. Create op input values stable (ConstantOfShape shapes unchanged)
  // 3. Input addresses are unchanged since capture
  //  Only enter the Triton replay path for segments actually compiled by Triton.
  // Segments captured by the raw CUDA graph path (NativeDynamicShapePlan_cudagraph.cu)
  // have replayHandles but NO Triton arg tables. The Triton replay path's D2D copy +
  // arg table refresh is incompatible with raw CUDA graphs — it can corrupt cross-segment
  // data, causing downstream segments to read zeros instead of valid output → NaN.
  // compiledByBackend is set to backendName ONLY after a successful Triton execution.
  // Raw CUDA captures leave it empty → excluded from this path → fall through to
  // executeSegmentWithGraph() in cudagraph.cu which handles replay correctly.
  bool isTritonCompiled = (!seg.exec.compiledByBackend.empty() && seg.exec.compiledByBackend == backendName);

  // Invalidate stale graphs that have gap ops baked in. Gap ops must NOT be
  // captured into CUDA graphs — their baked addresses go stale on replay.
  // New captures exclude gap ops; this catches legacy pre-fix graphs.
  if (allowTritonCudaGraphReplay &&
      seg.exec.replayHandle != nullptr &&
      seg.exec.replayHandle->isReady() &&
      isTritonCompiled &&
      seg.exec.gapOpsCapturedInGraph) {
    DSP_DIAG(EXECUTE,
             "STALE_GAP_GRAPH_INVALIDATE: invalidating seg[%d-%d] replay handle "
             "because gap ops were baked into the graph (stale addresses on replay).",
             seg.def.startSlot, seg.def.endSlot);
    SegmentLifecycle::invalidateForRebuild(this, seg, "stale_gap_graph");
    markStaleGapGraphInvalidatedForDispatch(
        seg, "stale_gap_graph", captureMinExec,
        extAddrsStable, hasReplayHandle, replayHandleNull, isTritonCompiled);
  }

  if (allowTritonCudaGraphReplay && seg.exec.replayHandle != nullptr &&
      seg.exec.replayHandle->isReady() && !isTritonCompiled) {
    DSP_DIAG(EXECUTE, "TRITON_REPLAY_SKIP: seg[%d-%d] has replayHandle but compiledBy='%s' (not %s) "
                      "→ falling through to raw CUDA graph replay path",
             seg.def.startSlot, seg.def.endSlot,
             seg.exec.compiledByBackend.empty() ? "(empty)" : seg.exec.compiledByBackend.c_str(),
             backendName);
  }

  // ── REPLAY DISPATCH ───────────────────────────────────────────────────────
  {
    bool replayHandled = false;
    auto replayResult = segDispatchReplay(seg, externalArrays, numExt, stream,
                                          allowTritonCudaGraphReplay,
                                          createValuesStable, extAddrsStable,
                                          segShapeKey, backendName,
                                          replayHandled);
    if (replayHandled) {
      if (replayResult == Status::OK) {
        DSP_TRACE_GRAPH_REPLAYED(trace_, static_cast<int8_t>(segIdx),
                                 static_cast<uint32_t>(executeCount_),
                                 seg.def.startSlot, seg.def.endSlot);
      } else {
        DSP_TRACE_ERROR(trace_, static_cast<int8_t>(segIdx), seg.def.startSlot,
                        static_cast<uint32_t>(executeCount_),
                        static_cast<uint64_t>(replayResult));
      }
      return replayResult;
    }
  }
  // Fall through to capture or direct execution.

  // Segments with terminal outcomes execute slots directly — no GPU graph.
  // This covers ZERO_KERNEL_SBS (0 GPU nodes), NOT_FUSIBLE, COMPILE_FAILED.
  if (isTerminalOutcome(seg.exec.outcome)) {
    DSP_DIAG(BACKEND,
             "TERMINAL_SLOT_BY_SLOT: seg[%d-%d] outcome=%s — "
             "executing %d slots directly (no GPU graph) execCount=%d",
             seg.def.startSlot, seg.def.endSlot,
             segmentExecOutcomeName(seg.exec.outcome),
             seg.def.endSlot - seg.def.startSlot + 1, seg.exec.executionCount);
    // Cross-stream + H2D + staging sync handled by dispatchSegment ->
    // performPreReplaySync (ONE function, ONE state machine).
    // SyncOverride forces prepareSpecialUse/registerSpecialUse in frozen mode.
    SyncOverride zeroNodeSyncGuard(*this, "terminal_sbs");
    return executeSegmentSlotBySlot(seg, externalArrays, numExt, stream);
  }

  // ── CAPTURE + DIRECT EXECUTION ─────────────────────────────────────────────
  {
    computeGapSlotsIfNeeded();
    SegCaptureCtx ctx;
    ctx.segIdx = segIdx;
    ctx.segShapeKey = segShapeKey;
    ctx.segInputAddrKey = segInputAddrKey;
    ctx.createValueKey = createValueKey;
    ctx.backendName = backendName;
    ctx.backend = backend;
    ctx.cudaStr = cudaStr;
#if HAVE_TRITON
    ctx.tritonBackend = tritonBackend;
#endif
    ctx.captureMinExec = captureMinExec;
    ctx.forceRecaptureEnabled = forceRecaptureEnabled;
    ctx.allowTritonCudaGraphReplay = allowTritonCudaGraphReplay;
    ctx.requiresOrderedGapCapture = requiresOrderedGapCapture;
    ctx.nativeOnlyGraphCapture = nativeOnlyCapture || forceNativeCapture;
    ctx.hasCudaStream = hasCudaStream;
    return segDispatchCaptureOrDirect(seg, externalArrays, numExt, stream, ctx);
  }

}  // executeSegmentWithGpuGraph

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA
