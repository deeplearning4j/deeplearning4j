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

//
// @author Yurii Shyrma (iuriish@yahoo.com), created on 06.02.2019
// @author raver119@gmail.com
//
#include <array/DataBuffer.h>
#include <graph/DspDiagnostics.h>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <helpers/PointersManager.h>
#include <helpers/StringUtils.h>
#include <helpers/cuda/CudaStreamCompat.h>
#include <helpers/logger.h>
#include <memory/Workspace.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <helpers/cuda/ThreadCudaHandleRetirement.h>

#include "helpers/DebugHelper.h"

namespace sd {

namespace {
SD_INLINE cudaStream_t captureSafeStream(const LaunchContext* context) {
  // Thin adapter over the authority — see DebugHelper::captureSafeStream. The three-tier
  // priority lives ONCE there; never re-derive the tl_* checks here.
  // PointersManager guarantees a non-null context with a stream (see the constructor).
  cudaStream_t lcStream = *context->getCudaStream();
  return DebugHelper::captureSafeStream(lcStream);
}

SD_INLINE bool recordingCudaGraph(const LaunchContext* context) {
  (void)context;  // capture-workspace ownership is region state, not a stream query (INC-30effbd0a500)
  return DebugHelper::inCaptureRegion();
}

SD_INLINE void throwCudaError(const std::string& caller, const char* what, cudaError_t err) {
  std::string msg = caller + ": " + what + " failed: " + cudaGetErrorString(err) + " (" +
                    std::to_string(static_cast<int>(err)) + ")";
  THROW_EXCEPTION(msg.c_str());
}

// Device a (non-capturing) stream belongs to. The legacy and per-thread pseudo handles name a
// stream of whichever device is current.
SD_INLINE int uploadStreamDevice(cudaStream_t stream, const std::string& caller) {
  int current = -1;
  auto err = cudaGetDevice(&current);
  if (err != cudaSuccess) throwCudaError(caller, "cudaGetDevice", err);
  if (stream == nullptr || stream == cudaStreamPerThread || stream == cudaStreamLegacy) return current;
  int device = -1;
  err = sd::cudaStreamGetDeviceCompat(stream, &device);
  if (err != cudaSuccess) throwCudaError(caller, "cudaStreamGetDevice", err);
  return device;
}

// Restores the current device on scope exit when it was switched.
struct UploadDeviceScope {
  int original = -1;
  bool switched = false;
  UploadDeviceScope(int target, const std::string& caller) {
    auto err = cudaGetDevice(&original);
    if (err != cudaSuccess) throwCudaError(caller, "cudaGetDevice", err);
    if (original != target) {
      err = cudaSetDevice(target);
      if (err != cudaSuccess) throwCudaError(caller, "cudaSetDevice", err);
      switched = true;
    }
  }
  ~UploadDeviceScope() noexcept {
    if (switched) cudaSetDevice(original);
  }
};

// Pinned host staging for replicatePointer uploads outside graph capture.
//
// A host table handed to replicatePointer may be pageable (std::vector, stack) or pinned (workspace
// host memory, pinned primaries). A pinned source makes cudaMemcpyAsync a true async DMA that
// reads the caller's memory after the call returns, so the caller used to keep it alive with a
// host stream synchronization. Instead the table is copied into a pinned slice owned by this
// ring and the H2D reads the slice: the caller's buffer is free the moment replicatePointer
// returns, and the upload stays a stream-ordered async DMA.
//
// One ring per thread and device, backed by CudaMemoryPool::allocatePinnedHost chunks (tracked
// and limited by the pool). Every slice of the open chunk is uploaded on one stream and the
// chunk's event is re-recorded on that stream after each upload; the chunk is closed when it
// fills or the upload stream changes, and it is reused only after a non-blocking
// cudaEventQuery reports its event complete. Retired chunks go back to
// the pool through CudaMemoryPool::free, which defers the pinned free behind an event on the
// supplied stream (its existing deferred-free mechanism). The host blocks only when the ring is
// at its byte budget, pinned memory is exhausted and every chunk is still in flight
// (back-pressure on the oldest upload, never a per-op barrier).
class PinnedUploadRing {
 public:
  explicit PinnedUploadRing(int device) : device_(device) {}
  PinnedUploadRing(const PinnedUploadRing&) = delete;
  PinnedUploadRing& operator=(const PinnedUploadRing&) = delete;

  ~PinnedUploadRing() noexcept {
    // No CUDA API call here — this thread may be mid-exit. See
    // helpers/cuda/ThreadCudaHandleRetirement.h for why (a thread_local destructor calling back
    // into the CUDA driver races libcuda's own per-thread teardown — confirmed live with gdb on a
    // hung CudaDataBufferCopyTest fork) and the shared retire()/drain() facility used here.
    // Each in-flight chunk's pinned pointer is retired together with its sealing event, so the
    // drain waits for the chunk's last recorded upload (preserving the original ordering) before
    // freeing it, exactly as this destructor used to do directly. A non-in-flight chunk's event
    // (if any) is retired independently since nothing needs to wait for it.
    for (auto& chunk : chunks_) {
      if (chunk.inFlight) {
        sd::memory::retirePinnedHostPointer(chunk.base, device_, chunk.sealed);
      } else {
        sd::memory::retirePinnedHostPointer(chunk.base, device_, nullptr);
        if (chunk.sealed != nullptr) sd::memory::retireEvent(chunk.sealed, device_);
      }
    }
  }

  // Copies `bytes` of `src` into a pinned slice that stays untouched until every upload issued
  // from it on `stream` has completed. The caller must enqueue its H2D from the returned slice on
  // `stream` and then call uploaded() before the next stage() call on this thread.
  void* stage(const void* src, size_t bytes, cudaStream_t stream, const std::string& caller) {
    // Opportunistic, bounded, capture-safe drain of handles retired by threads that have since
    // exited (see helpers/cuda/ThreadCudaHandleRetirement.h). This call site is reached only by a
    // live thread actively staging an upload on `stream`, and the drain itself gates on whether
    // `stream` is mid-capture, so it is safe to call unconditionally here.
    sd::memory::drainRetiredThreadCudaHandles(stream);
    const size_t aligned = (bytes + kAlign - 1) & ~(kAlign - 1);
    if (open_ >= 0 && (openStream_ != stream || chunks_[open_].used + aligned > chunks_[open_].size)) {
      close();
    }
    if (open_ < 0) {
      open_ = acquire(aligned, caller);
      openStream_ = stream;
    }
    Chunk& chunk = chunks_[open_];
    void* slice = chunk.base + chunk.used;
    chunk.used += aligned;
    std::memcpy(slice, src, bytes);
    return slice;
  }

  // Records the open chunk's completion event after the H2D just enqueued from it, so the chunk
  // is protected by an event on a live stream at every point (a DSP stream may be destroyed
  // later; the recorded event stays valid and completes with the work it covers).
  void uploaded(const std::string& caller) {
    if (open_ < 0) return;
    Chunk& chunk = chunks_[open_];
    if (chunk.sealed == nullptr) {
      UploadDeviceScope scope(device_, caller);
      auto err = cudaEventCreateWithFlags(&chunk.sealed, cudaEventDisableTiming);
      if (err != cudaSuccess) {
        chunk.sealed = nullptr;
        throwCudaError(caller, "staging cudaEventCreateWithFlags", err);
      }
    }
    auto err = cudaEventRecord(chunk.sealed, openStream_);
    if (err != cudaSuccess) throwCudaError(caller, "staging cudaEventRecord", err);
    chunk.inFlight = true;
    chunk.sealSequence = ++sealCounter_;
  }

 private:
  struct Chunk {
    int8_t* base = nullptr;
    size_t size = 0;
    size_t used = 0;
    cudaEvent_t sealed = nullptr;
    bool inFlight = false;
    uint64_t sealSequence = 0;
  };

  static constexpr size_t kAlign = 256;
  static constexpr size_t kChunkBytes = 256 * 1024;
  static constexpr size_t kRingBudgetBytes = 64ull * 1024 * 1024;

  // Stops bump-allocating from the open chunk. Its event already covers every upload issued
  // from it (uploaded() re-records after each one).
  void close() {
    open_ = -1;
    openStream_ = nullptr;
  }

  // True when the chunk can be reused: never used, or its last upload has completed.
  bool reclaim(Chunk& chunk, const std::string& caller) {
    if (!chunk.inFlight) {
      chunk.used = 0;
      return true;
    }
    auto err = cudaEventQuery(chunk.sealed);
    if (err == cudaErrorNotReady) {
      if (cudaPeekAtLastError() == cudaErrorNotReady) cudaGetLastError();
      return false;
    }
    if (err != cudaSuccess) throwCudaError(caller, "staging cudaEventQuery", err);
    chunk.inFlight = false;
    chunk.used = 0;
    return true;
  }

  int acquire(size_t need, const std::string& caller) {
    // The drain now happens once in stage() above (which has the caller's stream in hand);
    // acquire() is only ever reached from stage() with the chunk lock already in a consistent
    // state, so draining again here would be redundant.
    UploadDeviceScope scope(device_, caller);
    // A completed chunk that fits.
    for (size_t i = 0; i < chunks_.size(); i++) {
      if (chunks_[i].size >= need && reclaim(chunks_[i], caller)) {
        chunks_[i].used = 0;
        return static_cast<int>(i);
      }
    }
    const size_t size = need > kChunkBytes ? need : kChunkBytes;
    // Over budget: hand completed chunks that are too small back to the pool first.
    if (totalBytes_ + size > kRingBudgetBytes) releaseCompleted(caller);
    // A single table larger than the whole budget gets a dedicated chunk once the completed
    // chunks are returned (nothing else could ever fit it).
    if (totalBytes_ + size <= kRingBudgetBytes || (size > kRingBudgetBytes && !hasFitting(size))) {
      void* base = memory::CudaMemoryPool::getInstance().allocatePinnedHost(size);
      if (base != nullptr) {
        Chunk chunk;
        chunk.base = static_cast<int8_t*>(base);
        chunk.size = size;
        chunks_.push_back(chunk);
        totalBytes_ += size;
        return static_cast<int>(chunks_.size() - 1);
      }
    }
    // Budget or pinned memory exhausted with every fitting chunk in flight: wait for the oldest
    // fitting upload (back-pressure, the only host wait in this path).
    int oldest = -1;
    for (size_t i = 0; i < chunks_.size(); i++) {
      if (chunks_[i].size >= need && chunks_[i].inFlight &&
          (oldest < 0 || chunks_[i].sealSequence < chunks_[oldest].sealSequence))
        oldest = static_cast<int>(i);
    }
    if (oldest < 0) {
      std::string msg = caller + ": pinned upload staging exhausted (" + std::to_string(need) +
                        " bytes requested, " + std::to_string(totalBytes_) + " bytes staged)";
      THROW_EXCEPTION(msg.c_str());
    }
    auto err = cudaEventSynchronize(chunks_[oldest].sealed);
    if (err != cudaSuccess) throwCudaError(caller, "staging cudaEventSynchronize", err);
    chunks_[oldest].inFlight = false;
    chunks_[oldest].used = 0;
    return oldest;
  }

  bool hasFitting(size_t need) const {
    for (const auto& chunk : chunks_)
      if (chunk.size >= need) return true;
    return false;
  }

  void releaseCompleted(const std::string& caller) {
    auto& pool = memory::CudaMemoryPool::getInstance();
    for (size_t i = 0; i < chunks_.size();) {
      if (static_cast<int>(i) != open_ && reclaim(chunks_[i], caller)) {
        pool.free(chunks_[i].base, -1, cudaStreamLegacy);
        if (chunks_[i].sealed != nullptr) cudaEventDestroy(chunks_[i].sealed);
        totalBytes_ -= chunks_[i].size;
        chunks_.erase(chunks_.begin() + static_cast<std::ptrdiff_t>(i));
      } else {
        i++;
      }
    }
  }

  int device_;
  std::vector<Chunk> chunks_;
  int open_ = -1;
  cudaStream_t openStream_ = nullptr;
  size_t totalBytes_ = 0;
  uint64_t sealCounter_ = 0;
};

struct ThreadUploadRings {
  std::vector<std::unique_ptr<PinnedUploadRing>> rings;

  PinnedUploadRing& forDevice(int device) {
    if (rings.size() <= static_cast<size_t>(device)) rings.resize(static_cast<size_t>(device) + 1);
    if (!rings[device]) rings[device] = std::make_unique<PinnedUploadRing>(device);
    return *rings[device];
  }
};

thread_local ThreadUploadRings tl_uploadRings;
}  // namespace

//////////////////////////////////////////////////////////////////////////
PointersManager::PointersManager(const LaunchContext* context, const std::string& funcName) {
  // Every PointersManager is bound to a real LaunchContext stream: a caller without one gets the
  // thread's default LaunchContext, so H2D copies, pooled frees and synchronize() are always
  // ordered on that stream. There is no context-less (unordered or blocking) path.
  _context = const_cast<LaunchContext*>(context != nullptr ? context : LaunchContext::defaultContext());
  _funcName = funcName;
  if (_context == nullptr || _context->getCudaStream() == nullptr) {
    THROW_EXCEPTION((funcName + ": PointersManager requires a LaunchContext with a CUDA stream").c_str());
  }
  _workspaceWasActive = _context->getWorkspace() != nullptr;
}

//////////////////////////////////////////////////////////////////////////
void* PointersManager::allocateDevMem(const size_t sizeInBytes) {
  // An empty table (an op's dimension list when its axes cover the whole array) needs no
  // memory: the pool returns null for zero bytes, which used to be reported as exhaustion.
  if (sizeInBytes == 0) return nullptr;

  void* dst = nullptr;
  bool fromCudaMalloc = false;

  // During CUDA graph capture, allocate from the capture workspace (bump allocator).
  // This memory persists for the graph's lifetime, so device pointers baked into
  // graph nodes (e.g., TAD shapeInfo/offsets passed to kernels) remain valid on replay.
  // Without this, CudaMemoryPool allocations get freed by ~PointersManager() after
  // each gap op completes, but tl_captureReplicateCache still holds the freed pointer.
  // The next op with identical TAD content gets a cache hit → dangling device pointer →
  // GPU hang on graph replay (DMA reads from freed/remapped memory).
  const bool graphRecording = recordingCudaGraph(_context);
  if (graphRecording && tl_captureWorkspace != nullptr) {
    size_t aligned = (sizeInBytes + 255) & ~255ULL;
    if (tl_captureWorkspaceOffset + aligned <= tl_captureWorkspaceSize) {
      dst = static_cast<char*>(tl_captureWorkspace) + tl_captureWorkspaceOffset;
      tl_captureWorkspaceOffset += aligned;
      tl_captureWorkspacePointerBytes += aligned;
      fromCudaMalloc = false;  // workspace — don't free in destructor
      _allocatedPointers.emplace_back(dst, fromCudaMalloc);
      return dst;
    }
    THROW_EXCEPTION((_funcName + ": capture workspace exhausted while allocating pointer table (" +
                     std::to_string(sizeInBytes) + " bytes)").c_str());
  }

  if (graphRecording) {
    THROW_EXCEPTION((_funcName + ": CUDA graph capture is active but no capture workspace is set").c_str());
  }

  if (_context->getWorkspace() == nullptr) {
    // Use CUDA memory pool for efficient, stream-ordered allocation
    auto& pool = memory::CudaMemoryPool::getInstance();
    int deviceId = 0;
    cudaGetDevice(&deviceId);

    dst = pool.allocate(sizeInBytes, deviceId, *_context->getCudaStream());
    if (dst == nullptr) {
      std::string msg = _funcName + ": cannot allocate global memory on device!; Error code: [" + std::to_string((int)cudaErrorMemoryAllocation) + "]";
      THROW_EXCEPTION(msg.c_str());
    }
    fromCudaMalloc = true;
  } else {
    // Allocate from workspace - workspace manages lifecycle
    dst = _context->getWorkspace()->allocateBytes(memory::MemoryType::DEVICE, sizeInBytes);
    fromCudaMalloc = false;
    if (dst != nullptr && tl_dspWarmupAllocationTracking) {
      tl_dspWarmupAllocationBytes += static_cast<long long>(sizeInBytes);
      tl_dspWarmupAllocationCount++;
    }
  }

  // Declare the request to the DSP capture sizing: capture will serve this same
  // request from the bump workspace (above), so the warmup records it at the
  // bump alignment and the plan reserves it before capture begins.
  if (tl_dspWarmupAllocationTracking) {
    tl_dspWarmupScratchBytes += (sizeInBytes + 255) & ~255ULL;
  }

  // Track allocation with its source
  _allocatedPointers.emplace_back(dst, fromCudaMalloc);
  return dst;
}

//////////////////////////////////////////////////////////////////////////
/**
 * FNV-1a hash for small byte arrays (dimension/axis arrays are typically 4-32 bytes).
 * Combined with size to form the cache key.
 */
static uint64_t fnvHash(const void* data, size_t len) {
  uint64_t hash = 0xcbf29ce484222325ULL;
  auto* bytes = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < len; i++) {
    hash ^= bytes[i];
    hash *= 0x100000001b3ULL;
  }
  return hash;
}

void* PointersManager::replicatePointer(const void* src, const size_t numberOfBytes) {
  // Nothing to copy: kernels receive the table with its zero length and never read it.
  if (numberOfBytes == 0) return nullptr;

  const bool graphRecording = recordingCudaGraph(_context);
  if (src && graphRecording && numberOfBytes <= 256) {
    // During CUDA graph capture, check if identical content was already uploaded.
    // Dimension/axis arrays (e.g., [0,1] for reduce) are reused by many ops —
    // deduplicating avoids redundant cudaMemcpyAsync graph nodes on every replay.
    uint64_t key = fnvHash(src, numberOfBytes) ^ (numberOfBytes * 0x9e3779b97f4a7c15ULL);
    auto it = tl_captureReplicateCache.find(key);
    if (it != tl_captureReplicateCache.end()) {
      // Verify content match (hash collision check)
      // The cached pointer points to capture workspace memory — still valid during capture
      return it->second;
    }
  }

  // allocateDevMem already tracks the allocation
  void* dst = allocateDevMem(numberOfBytes);
  if (src) {
    if (graphRecording) {
      // During CUDA graph capture, H2D copies are recorded as graph nodes with the HOST
      // source address baked in. On replay, the graph reads from that same address.
      // If the host data was on the stack or in a temp buffer, it's invalid at replay time.
      // Use capture host workspace bump allocator for persistent pinned copy.
      const void* h2dSrc = src;
      if (tl_captureHostWorkspace == nullptr) {
        THROW_EXCEPTION((_funcName + ": CUDA graph capture is active but no capture host workspace is set").c_str());
      }
      size_t aligned = (numberOfBytes + 255) & ~255ULL;
      if (tl_captureHostWorkspaceOffset + aligned > tl_captureHostWorkspaceSize) {
        THROW_EXCEPTION((_funcName + ": capture host workspace exhausted while staging pointer table (" +
                         std::to_string(numberOfBytes) + " bytes)").c_str());
      }
      void* pinnedCopy = static_cast<char*>(tl_captureHostWorkspace) + tl_captureHostWorkspaceOffset;
      tl_captureHostWorkspaceOffset += aligned;
      std::memcpy(pinnedCopy, src, numberOfBytes);
      h2dSrc = pinnedCopy;

      cudaStream_t capturedStream = captureSafeStream(_context);
      auto copyStatus = memory::CudaMemoryPool::memcpyAsync(dst, h2dSrc, numberOfBytes, cudaMemcpyHostToDevice,
                                                            capturedStream);
      if (copyStatus != cudaSuccess) throwCudaError(_funcName, "capture pointer-table upload", copyStatus);
      DSP_DIAG(EXECUTE, "CAPTURE_H2D(PointersManager): size=%zu src=%p dst=%p isPinned=%d stream=%p func=%s",
               numberOfBytes, h2dSrc, dst,
               (h2dSrc != src) ? 1 : 0, (void*)capturedStream, _funcName.c_str());

      // Cache for future calls with same content (only for small arrays)
      if (numberOfBytes <= 256) {
        uint64_t key = fnvHash(src, numberOfBytes) ^ (numberOfBytes * 0x9e3779b97f4a7c15ULL);
        tl_captureReplicateCache[key] = dst;
      }
    } else {
      // Stream-ordered on the context stream the caller's kernels run on. The source is staged
      // into a pinned slice the ring keeps alive until this upload has completed (event
      // ordered), so the caller's table may be released as soon as this returns: no host sync
      // is needed to protect it, whether it was pageable or pinned.
      cudaStream_t stream = *_context->getCudaStream();
      auto& ring = tl_uploadRings.forDevice(uploadStreamDevice(stream, _funcName));
      void* staged = ring.stage(src, numberOfBytes, stream, _funcName);
      auto copyStatus =
          memory::CudaMemoryPool::memcpyAsync(dst, staged, numberOfBytes, cudaMemcpyHostToDevice, stream);
      if (copyStatus != cudaSuccess) throwCudaError(_funcName, "pointer-table upload", copyStatus);
      ring.uploaded(_funcName);
    }
  }
  // NOTE: We don't add to _allocatedPointers here because allocateDevMem already did

  return dst;
}

//////////////////////////////////////////////////////////////////////////
void PointersManager::synchronize() const {
  // A host readback barrier is a REQUIRED wait, so it never skips silently. During CUDA graph capture a stream
  // synchronization is illegal on the captured stream (error 900) and would invalidate the capture, so a barrier
  // requested while this context's stream is being captured THROWs. The question is ground truth on the stream
  // (DebugHelper::streamIsBeingCaptured), not the thread-local region flags: a composite-capture live gap has them
  // set while nothing captures, and the wait is legal there. Every caller is a never-captured op (bincount,
  // confusion_matrix, the reference-lane libm harness) or has dropped its barrier (image_resize, histogram);
  // scatter checkIndices is tracked separately (INC-ca8e9e89a7d2).
  if (DebugHelper::streamIsBeingCaptured(_context->getCudaStream())) {
    std::string msg = _funcName + ": host readback barrier requested while the stream is being captured";
    THROW_EXCEPTION(msg.c_str());
  }

  // Host readback barrier ONLY: call this when the host is about to read memory a kernel on
  // this context stream produced (a D2H into a host variable). It waits for this one stream,
  // never the device. It is NOT a lifetime barrier and must not be used as one:
  //  - temporaries from allocateDevMem/replicatePointer are freed stream-ordered on this
  //    stream by ~PointersManager (CudaMemoryPool::free);
  //  - replicatePointer stages host tables into event-tracked pinned memory, so the caller's
  //    table is free to go when replicatePointer returns;
  //  - temporary NDArray/DataBuffer frees are ordered after their last-use stream
  //    (DataBuffer::deleteSpecial).

  cudaError_t cudaResult = cudaStreamSynchronize(*_context->getCudaStream());
  if (cudaResult != 0) {
    std::string msg = _funcName + ": cuda stream synchronization failed !; Error code: [" + std::to_string((int)cudaResult) + "]";
    THROW_EXCEPTION(msg.c_str());
  }
}

//////////////////////////////////////////////////////////////////////////
PointersManager::~PointersManager() {
  if (_allocatedPointers.empty()) {
    return;
  }

  // Check if we have any cudaMalloc allocations that need freeing
  bool hasCudaMallocAllocations = false;
  for (const auto& alloc : _allocatedPointers) {
    if (alloc.fromCudaMalloc && alloc.ptr != nullptr) {
      hasCudaMallocAllocations = true;
      break;
    }
  }

  if (!hasCudaMallocAllocations) {
    // All allocations are from workspace - nothing to free
    return;
  }

  // Use CUDA memory pool for async free - no sync needed
  // cudaFreeAsync handles stream ordering automatically
  auto& pool = memory::CudaMemoryPool::getInstance();
  int deviceId = 0;
  cudaGetDevice(&deviceId);

  // Stream-ordered free on the context stream the allocations were used on
  cudaStream_t stream = *_context->getCudaStream();

  // Free allocations via pool (returns memory to pool without blocking)
  for (const auto& alloc : _allocatedPointers) {
    if (alloc.fromCudaMalloc && alloc.ptr != nullptr) {
      pool.free(alloc.ptr, deviceId, stream);
    }
  }
}

////////////////////////////////////////////////////////////////////////
template <typename T>
static SD_KERNEL void printDevContentOnDev_(const void* pDev, const LongType len, const int tid) {
  PointersManager::printDevContentOnDev<T>(pDev, len, tid);
}

////////////////////////////////////////////////////////////////////////
template <typename T>
void PointersManager::printDevContentOnDevFromHost(const void* pDev, const LongType len, const int tid) {
  // Debug print: launch exactly enough single-thread blocks for global thread `tid` to exist
  // (blockIdx.x * 1 + 0 == tid); the kernel uses no shared memory. The stream sync is the
  // point of this host-driven debug helper (flushes device printf before returning).
  cudaStream_t stream = *LaunchContext::defaultContext()->getCudaStream();
  printDevContentOnDev_<T><<<static_cast<unsigned int>(tid) + 1, 1, 0, stream>>>(pDev, len, tid);
  DebugHelper::checkErrorCode(&stream, "PointersManager::printDevContentOnDevFromHost failed");
}
template void PointersManager::printDevContentOnDevFromHost<LongType>(const void* pDev, const LongType len,
                                                                          const int tid);
template void PointersManager::printDevContentOnDevFromHost<int>(const void* pDev, const LongType len,
                                                                 const int tid);
template void PointersManager::printDevContentOnDevFromHost<float>(const void* pDev, const LongType len,
                                                                   const int tid);
template void PointersManager::printDevContentOnDevFromHost<double>(const void* pDev, const LongType len,
                                                                    const int tid);


////////////////////////////////////////////////////////////////////////
template <typename T>
void PointersManager::printDevContentOnHost(const void* pDev, const LongType len) const {
  printf("host print out\n");
  std::vector<T> host(static_cast<size_t>(len));

  cudaMemcpyAsync(host.data(), pDev, sizeof(T) * len, cudaMemcpyDeviceToHost, *_context->getCudaStream());
  cudaError_t cudaResult = cudaStreamSynchronize(*_context->getCudaStream());
  if (cudaResult != 0) THROW_EXCEPTION("PointersManager::printDevContentOnHost: cudaStreamSynchronize failed!");

  for (LongType i = 0; i < len; ++i) printf("%f, ", (double)host[i]);
  printf("\n");
}

template void PointersManager::printDevContentOnHost<LongType>(const void* pDev, const LongType len) const;
template void PointersManager::printDevContentOnHost<int>(const void* pDev, const LongType len) const;
template void PointersManager::printDevContentOnHost<float>(const void* pDev, const LongType len) const;
template void PointersManager::printDevContentOnHost<double>(const void* pDev, const LongType len) const;

}  // namespace sd
