/* ******************************************************************************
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
// @author Adam Gibson
//

#include <memory/cuda/BackingLeases.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <memory/cuda/DeviceAllocationFailureCounters.h>
#include <helpers/cuda/ThreadCudaHandleRetirement.h>
#include <memory/DeviceFailoverPolicy.h>
#include <array/DataBuffer.h>
#include <memory/MemoryCounter.h>
#include <system/Environment.h>
#include <system/common.h>
#include <helpers/DebugHelper.h>
#include <execution/LaunchContext.h>
#include <graph/DspDiagnostics.h>
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
#include <memory/cuda/ZludaHipMemoryBridge.h>
#endif
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <map>
#include <stdexcept>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace memory {

// kFailoverFloorMinBytes and the candidate admission/ordering/host-limit policy
// live in memory/DeviceFailoverPolicy.h (backend-neutral, shared with Vulkan).

// ── Persistent-allocation failure counters (DeviceAllocationFailureCounters.h) ──
// Failures are rare and never on a hot path, so a mutex-guarded per-device map
// keeps the counters unbounded in device count.
namespace {
struct DeviceFailureCounter {
  std::mutex mutex;
  std::unordered_map<int, uint64_t> perDevice;

  void record(int deviceId) {
    std::lock_guard<std::mutex> lock(mutex);
    ++perDevice[deviceId];
  }

  uint64_t count(int deviceId) {
    std::lock_guard<std::mutex> lock(mutex);
    if (deviceId >= 0) {
      auto it = perDevice.find(deviceId);
      return it == perDevice.end() ? 0 : it->second;
    }
    uint64_t total = 0;
    for (const auto& entry : perDevice) total += entry.second;
    return total;
  }
};

DeviceFailureCounter& directAllocationFailures() {
  static DeviceFailureCounter counter;
  return counter;
}

DeviceFailureCounter& cublasWorkspaceAllocationFailures() {
  static DeviceFailureCounter counter;
  return counter;
}
}  // namespace

void recordDirectAllocationFailure(int deviceId) { directAllocationFailures().record(deviceId); }

uint64_t directAllocationFailureCount(int deviceId) {
  return directAllocationFailures().count(deviceId);
}

void recordCublasWorkspaceAllocationFailure(int deviceId) {
  cublasWorkspaceAllocationFailures().record(deviceId);
}

uint64_t cublasWorkspaceAllocationFailureCount(int deviceId) {
  return cublasWorkspaceAllocationFailures().count(deviceId);
}

namespace {
struct AllocationReadiness {
  size_t bytes;
  int device;
  cudaStream_t stream;
  uint64_t threadGeneration;
  cudaEvent_t event;
};

// One entry/event per live allocation generation, not per address forever.
// Keep lookup, wait enqueue and retirement under the same mutex: an event cannot
// be destroyed/replaced while another thread is enqueueing its dependency.
std::mutex allocationReadinessMutex;
std::map<uintptr_t, AllocationReadiness> allocationReadiness;
std::atomic<uint64_t> nextAllocationThreadGeneration{1};
// OS thread IDs can be recycled while allocations outlive their allocating thread.
thread_local const uint64_t allocationThreadGeneration =
    nextAllocationThreadGeneration.fetch_add(1, std::memory_order_relaxed);

cudaError_t waitAllocationLocked(const void* ptr, size_t bytes, cudaStream_t stream) {
  if (ptr == nullptr || bytes == 0) return cudaSuccess;
  auto address = reinterpret_cast<uintptr_t>(ptr);
  auto it = allocationReadiness.upper_bound(address);
  if (it == allocationReadiness.begin()) return cudaSuccess;
  --it;
  size_t offset = address - it->first;
  const auto& allocation = it->second;
  if (offset >= allocation.bytes) return cudaSuccess;
  if (bytes > allocation.bytes - offset) return cudaErrorInvalidValue;
  int device;
  auto status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  // Per-thread stream handles are tokens, not globally unique streams.
  if (device == allocation.device && stream == allocation.stream &&
      (stream != cudaStreamPerThread || allocation.threadGeneration == allocationThreadGeneration))
    return cudaSuccess;
  // Publish the allocation dependency on every distinct consumer stream.
  // Host-side completion polling must not elide this stream-ordering edge;
  // a wait on an already-completed event is nonblocking for the host.
  // Allocation events are recorded outside graph capture. Represent their
  // dependencies as external event nodes instead of attempting to join the
  // allocation stream to the consumer's capture (cudaErrorStreamCaptureIsolation).
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  // The legacy stream cannot be captured. Querying it while another stream
  // captures can itself raise cudaErrorStreamCaptureImplicit.
  if (stream != nullptr && stream != cudaStreamLegacy) {
    status = cudaStreamIsCapturing(stream, &capture);
    if (status != cudaSuccess) return status;
    if (capture == cudaStreamCaptureStatusInvalidated) return cudaErrorStreamCaptureInvalidated;
  }
  const unsigned int flags = capture == cudaStreamCaptureStatusActive
      ? cudaEventWaitExternal : cudaEventWaitDefault;
  status = cudaStreamWaitEvent(stream, allocation.event, flags);
  DSP_DIAG(STREAM_SYNC, "ALLOCATION_READY_WAIT: base=%p offset=%zu bytes=%zu allocationDevice=%d allocationStream=%p consumerDevice=%d consumerStream=%p status=%d",
           reinterpret_cast<void*>(it->first), offset, bytes, allocation.device,
           reinterpret_cast<void*>(allocation.stream), device, reinterpret_cast<void*>(stream), (int)status);
  return status;
}
}  // namespace

// Lock order: the workspace ledger is taken only after the readiness lock is released.
// noteAccess and orderBeforeAccess never free, so they never re-enter the pool.
cudaError_t CudaMemoryPool::memcpyAsync(void* dst, const void* src, size_t bytes,
                                       cudaMemcpyKind kind, cudaStream_t stream) {
  // Reused workspace storage: the copy waits on the GPU for the users of earlier generations.
  auto status = leases::orderBeforeAccess(dst, bytes, stream);
  if (status == cudaSuccess) status = leases::orderBeforeAccess(src, bytes, stream);
  if (status != cudaSuccess) return status;
  {
    std::lock_guard<std::mutex> lock(allocationReadinessMutex);
    status = waitAllocationLocked(dst, bytes, stream);
    if (status == cudaSuccess) status = waitAllocationLocked(src, bytes, stream);
    if (status == cudaSuccess) status = cudaMemcpyAsync(dst, src, bytes, kind, stream);
  }
  if (status != cudaSuccess) return status;
  status = leases::noteAccess(dst, bytes, stream);
  if (status == cudaSuccess) status = leases::noteAccess(src, bytes, stream);
  return status;
}

cudaError_t CudaMemoryPool::memcpyPeerAsync(void* dst, int dstDevice, const void* src,
                                           int srcDevice, size_t bytes, cudaStream_t stream) {
  auto status = leases::orderBeforeAccess(dst, bytes, stream);
  if (status == cudaSuccess) status = leases::orderBeforeAccess(src, bytes, stream);
  if (status != cudaSuccess) return status;
  {
    std::lock_guard<std::mutex> lock(allocationReadinessMutex);
    status = waitAllocationLocked(dst, bytes, stream);
    if (status == cudaSuccess) status = waitAllocationLocked(src, bytes, stream);
    if (status == cudaSuccess) status = cudaMemcpyPeerAsync(dst, dstDevice, src, srcDevice, bytes, stream);
  }
  if (status != cudaSuccess) return status;
  status = leases::noteAccess(dst, bytes, stream);
  if (status == cudaSuccess) status = leases::noteAccess(src, bytes, stream);
  return status;
}

cudaError_t CudaMemoryPool::memsetAsync(void* dst, int value, size_t bytes, cudaStream_t stream) {
  auto status = leases::orderBeforeAccess(dst, bytes, stream);
  if (status != cudaSuccess) return status;
  {
    std::lock_guard<std::mutex> lock(allocationReadinessMutex);
    status = waitAllocationLocked(dst, bytes, stream);
    if (status == cudaSuccess) status = cudaMemsetAsync(dst, value, bytes, stream);
  }
  if (status != cudaSuccess) return status;
  return leases::noteAccess(dst, bytes, stream);
}

SD_INLINE cudaError_t streamOrderedMalloc(void** ptr, size_t size, cudaStream_t stream) {
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  // Do not allocate through HIP behind ZLUDA's CUDA ABI. ZLUDA tracks pointers
  // created by cuMemAlloc/cudaMalloc in its allocation map; HIP-native async
  // pointers bypass that registration and crash when a later kernel launch
  // resolves the pointer. The CUDA call is synchronous on this compatibility
  // path, but preserves the pointer ownership contract for every ROCm version.
  (void)stream;
  return cudaMalloc(ptr, size);
#else
  std::lock_guard<std::mutex> lock(allocationReadinessMutex);
  auto status = cudaMallocAsync(ptr, size, stream);
  if (status != cudaSuccess || *ptr == nullptr) return status;
  cudaStreamCaptureStatus capture;
  status = cudaStreamIsCapturing(stream, &capture);
  // Graph-owned allocations have graph-local lifetime/order. Do not publish a
  // host readiness event for them; workspace suballocations never reach here.
  if (status == cudaSuccess && capture == cudaStreamCaptureStatusActive) return cudaSuccess;
  if (status == cudaSuccess && capture == cudaStreamCaptureStatusInvalidated)
    status = cudaErrorStreamCaptureInvalidated;
  cudaEvent_t event = nullptr;
  cudaPointerAttributes attributes{};
  int previousDevice = -1;
  bool restoreDevice = false;
  if (status == cudaSuccess) status = cudaPointerGetAttributes(&attributes, *ptr);
  if (status == cudaSuccess) status = cudaGetDevice(&previousDevice);
  if (status == cudaSuccess && previousDevice != attributes.device) {
    status = cudaSetDevice(attributes.device);
    restoreDevice = status == cudaSuccess;
  }
  if (status == cudaSuccess) status = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
  if (status == cudaSuccess) status = cudaEventRecord(event, stream);
  if (restoreDevice) {
    auto restoreStatus = cudaSetDevice(previousDevice);
    if (status == cudaSuccess) status = restoreStatus;
  }
  if (status == cudaSuccess) {
    try {
      auto inserted = allocationReadiness.emplace(reinterpret_cast<uintptr_t>(*ptr),
          AllocationReadiness{size, attributes.device, stream, allocationThreadGeneration, event});
      if (inserted.second) return cudaSuccess;
      throw std::runtime_error("Duplicate live CUDA allocation readiness address");
    } catch (...) {
      cudaEventDestroy(event);
      cudaFreeAsync(*ptr, stream);
      *ptr = nullptr;
      throw;
    }
  }
  if (event != nullptr) cudaEventDestroy(event);
  cudaFreeAsync(*ptr, stream);
  *ptr = nullptr;
  // This is a bookkeeping failure, not OOM: never invoke allocator failover.
  throw std::runtime_error(std::string("CUDA allocation readiness: ") + cudaGetErrorString(status));
#endif
}

SD_INLINE cudaError_t streamOrderedFree(void* ptr, cudaStream_t stream) {
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  // Match the ZLUDA allocation path above. cudaFree removes the allocation
  // from ZLUDA's registry; hipFree/hipFreeAsync cannot do that.
  (void)stream;
  return cudaFree(ptr);
#else
  std::lock_guard<std::mutex> lock(allocationReadinessMutex);
  auto status = waitAllocationLocked(ptr, 1, stream);
  if (status != cudaSuccess) return status;
  status = cudaFreeAsync(ptr, stream);
  if (status == cudaSuccess) {
    auto it = allocationReadiness.find(reinterpret_cast<uintptr_t>(ptr));
    if (it != allocationReadiness.end()) {
      // CUDA retains already-enqueued waits when their event is destroyed.
      // Erase before releasing the lock so address reuse gets a fresh event.
      auto event = it->second.event;
      allocationReadiness.erase(it);
      auto destroyStatus = cudaEventDestroy(event);
      if (destroyStatus != cudaSuccess)
        throw std::runtime_error(std::string("CUDA allocation event retirement: ") +
                                 cudaGetErrorString(destroyStatus));
    }
  }
  return status;
#endif
}

SD_INLINE const char* streamOrderedErrorString(cudaError_t status) {
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  const char* detail = zluda_hip::lastError();
  return detail != nullptr && detail[0] != '\0' ? detail : cudaGetErrorString(status);
#else
  return cudaGetErrorString(status);
#endif
}

// Per-thread ordering events, one per device (an event can only be recorded on a stream of the
// device it was created on). Re-recording leaves an already-enqueued cudaStreamWaitEvent intact.
// FreeOrderEvents' own destructor never calls a CUDA API — the thread may be mid-exit. See
// helpers/cuda/ThreadCudaHandleRetirement.h for the full root-cause writeup (a thread_local
// destructor calling back into the CUDA driver races libcuda's own per-thread teardown — confirmed
// live with gdb on a hung CudaDataBufferCopyTest fork) and the shared retire() facility this
// struct uses to hand its events off. orderStreamAfter() below must NEVER call the matching
// drainRetiredThreadCudaHandles(): it runs from inside CudaMemoryPool::free() while
// directAllocMutex_ is already held, and the drain's pinned-pointer branch re-enters
// CudaMemoryPool::getInstance().free() — for an untracked pointer that re-entrant call reaches
// the same directAllocMutex_-guarded block again on the same thread and self-deadlocks on that
// non-recursive mutex. The retirement queue is process-global, so the other call sites
// (DataBuffer.cu's tryOrderOn, PointersManager.cu's PinnedUploadRing::stage,
// NativeDynamicShapePlan_cuda.cu's CrossDeviceOrderEvents::order and
// CrossDeviceRelayScratch::acquire) drain it just as well without this risk.
struct FreeOrderEvents {
  std::vector<cudaEvent_t> events;
  ~FreeOrderEvents() {
    for (size_t device = 0; device < events.size(); device++) {
      if (events[device] != nullptr) sd::memory::retireEvent(events[device], static_cast<int>(device));
    }
  }
};
thread_local FreeOrderEvents tl_freeOrderEvents;

// Makes `waiter` wait (GPU-side, no host block) for everything issued so far to `signaller`, a
// stream of the CURRENT device. Used where a free must run on a different stream than the one
// the caller ordered after the buffer's last use.
//
// Deliberately does NOT call sd::memory::drainRetiredThreadCudaHandles() — see the comment above
// FreeOrderEvents for why that would self-deadlock (this function's only caller,
// CudaMemoryPool::free(), holds directAllocMutex_ across this call).
SD_INLINE cudaError_t orderStreamAfter(cudaStream_t signaller, cudaStream_t waiter) {
  if (signaller == waiter) return cudaSuccess;
  int device = -1;
  auto err = cudaGetDevice(&device);
  if (err != cudaSuccess) return err;
  auto& events = tl_freeOrderEvents.events;
  if (events.size() <= static_cast<size_t>(device)) events.resize(device + 1, nullptr);
  if (events[device] == nullptr) {
    err = cudaEventCreateWithFlags(&events[device], cudaEventDisableTiming);
    if (err != cudaSuccess) {
      events[device] = nullptr;
      return err;
    }
  }
  err = cudaEventRecord(events[device], signaller);
  if (err == cudaSuccess) err = cudaStreamWaitEvent(waiter, events[device], 0);
  return err;
}

namespace {

// Diagnostics-only ownership ledger for stream-ordered pool allocations. Keep
// this implementation state out of CudaMemoryPool.h so enabling one missing
// counter does not invalidate every CUDA translation unit.
struct DiagnosticPoolAllocation {
  size_t size;
  int deviceId;
  std::string source;
  uint64_t sequence;
};

std::mutex diagnosticPoolAllocMutex;
std::unordered_map<void*, DiagnosticPoolAllocation> diagnosticPoolAllocations;
std::atomic<bool> diagnosticPoolTrackingActive{false};
std::atomic<uint64_t> diagnosticPoolSequence{0};

void recordDiagnosticPoolAllocation(void* ptr, size_t size, int deviceId, const char* source) {
  if (ptr == nullptr || !DSP_DIAG_ENABLED(MEMORY)) return;
  diagnosticPoolTrackingActive.store(true, std::memory_order_release);
  DiagnosticPoolAllocation allocation{size, deviceId, source == nullptr ? "unknown" : source,
                                      diagnosticPoolSequence.fetch_add(1, std::memory_order_relaxed) + 1};
  std::lock_guard<std::mutex> lock(diagnosticPoolAllocMutex);
  diagnosticPoolAllocations[ptr] = std::move(allocation);
}

void eraseDiagnosticPoolAllocation(void* ptr) {
  if (ptr == nullptr || !diagnosticPoolTrackingActive.load(std::memory_order_acquire)) return;
  std::lock_guard<std::mutex> lock(diagnosticPoolAllocMutex);
  diagnosticPoolAllocations.erase(ptr);
}

void reportDiagnosticPoolAllocations(int deviceId) {
  if (!diagnosticPoolTrackingActive.load(std::memory_order_acquire) || !DSP_DIAG_ENABLED(MEMORY)) return;

  struct SnapshotEntry {
    void* ptr;
    DiagnosticPoolAllocation allocation;
  };
  std::vector<SnapshotEntry> entries;
  {
    std::lock_guard<std::mutex> lock(diagnosticPoolAllocMutex);
    entries.reserve(diagnosticPoolAllocations.size());
    for (const auto& item : diagnosticPoolAllocations) {
      if (item.second.deviceId == deviceId) entries.push_back({item.first, item.second});
    }
  }

  size_t totalBytes = 0;
  std::unordered_map<std::string, std::pair<size_t, size_t>> bySource;
  std::unordered_map<size_t, size_t> bySize;
  for (const auto& entry : entries) {
    totalBytes += entry.allocation.size;
    auto& source = bySource[entry.allocation.source];
    source.first++;
    source.second += entry.allocation.size;
    bySize[entry.allocation.size]++;
  }

  DSP_DIAG(MEMORY, "POOL_LEDGER dev=%d outstanding=%zu bytes=%zu mb=%zu sequence=%llu",
           deviceId, entries.size(), totalBytes, totalBytes >> 20,
           static_cast<unsigned long long>(diagnosticPoolSequence.load(std::memory_order_relaxed)));
  for (const auto& source : bySource) {
    DSP_DIAG(MEMORY, "POOL_LEDGER_SOURCE dev=%d source=%s count=%zu bytes=%zu mb=%zu",
             deviceId, source.first.c_str(), source.second.first, source.second.second,
             source.second.second >> 20);
  }

  std::vector<std::pair<size_t, size_t>> sizes(bySize.begin(), bySize.end());
  std::sort(sizes.begin(), sizes.end(), [](const auto& left, const auto& right) {
    const size_t leftTotal = left.first * left.second;
    const size_t rightTotal = right.first * right.second;
    return leftTotal == rightTotal ? left.first > right.first : leftTotal > rightTotal;
  });
  for (size_t i = 0; i < sizes.size() && i < 12; i++) {
    DSP_DIAG(MEMORY, "POOL_LEDGER_SIZE dev=%d rank=%zu allocationBytes=%zu count=%zu totalBytes=%zu totalMb=%zu",
             deviceId, i + 1, sizes[i].first, sizes[i].second,
             sizes[i].first * sizes[i].second, (sizes[i].first * sizes[i].second) >> 20);
  }

  std::sort(entries.begin(), entries.end(), [](const SnapshotEntry& left, const SnapshotEntry& right) {
    return left.allocation.size == right.allocation.size
               ? left.allocation.sequence > right.allocation.sequence
               : left.allocation.size > right.allocation.size;
  });
  for (size_t i = 0; i < entries.size() && i < 8; i++) {
    DSP_DIAG(MEMORY, "POOL_LEDGER_TOP dev=%d rank=%zu ptr=%p source=%s bytes=%zu sequence=%llu",
             deviceId, i + 1, entries[i].ptr, entries[i].allocation.source.c_str(),
             entries[i].allocation.size,
             static_cast<unsigned long long>(entries[i].allocation.sequence));
  }
}

}  // namespace

SD_INLINE cudaStream_t resolveCaptureStream(cudaStream_t stream) {
  if (tl_graphExecutionActive && stream == nullptr && tl_graphCaptureStream != nullptr) {
    return reinterpret_cast<cudaStream_t>(tl_graphCaptureStream);
  }
  return stream;
}

// Guard against re-entrancy when resolving LaunchContext stream.
// LaunchContext::defaultContext()->getCudaStream() can trigger ContextBuffers::initialize()
// which calls CudaMemoryPool::allocate() → infinite recursion.
static thread_local bool tl_resolvingContextStream = false;

// Per-thread peak allocation request tracking. This is intentionally scoped by
// callers so persistent model loads do not inflate execution headroom estimates.
static thread_local int tl_allocationRequestTrackingDepth = 0;
static thread_local size_t tl_peakAllocationRequestBytes = 0;

// Resolve nullptr stream to a valid CUDA stream. Priority:
// 1. DSP execution stream (set during DSP plan execution)
// 2. LaunchContext default stream (if not re-entrant)
// 3. nullptr (stream 0) as last resort
SD_INLINE cudaStream_t resolveNullStream(cudaStream_t stream) {
  if (stream != nullptr) return stream;
  if (tl_dspExecutionStream != nullptr) return reinterpret_cast<cudaStream_t>(tl_dspExecutionStream);
  if (!tl_resolvingContextStream) {
    tl_resolvingContextStream = true;
    auto* ctxStream = sd::LaunchContext::defaultContext()->getCudaStream();
    tl_resolvingContextStream = false;
    if (ctxStream != nullptr) return *ctxStream;
  }
  return nullptr;  // Last resort — first-time context init
}

CudaMemoryPool& CudaMemoryPool::getInstance() {
  static CudaMemoryPool* instance = nullptr;
  static std::once_flag initFlag;
  std::call_once(initFlag, []() {
    instance = new CudaMemoryPool();
  });
  return *instance;
}

void CudaMemoryPool::beginAllocationRequestTracking() {
  if (tl_allocationRequestTrackingDepth++ == 0) {
    tl_peakAllocationRequestBytes = 0;
  }
}

size_t CudaMemoryPool::endAllocationRequestTracking() {
  if (tl_allocationRequestTrackingDepth <= 0) {
    return 0;
  }
  const size_t peak = tl_peakAllocationRequestBytes;
  if (--tl_allocationRequestTrackingDepth == 0) {
    tl_peakAllocationRequestBytes = 0;
  }
  return peak;
}

void CudaMemoryPool::setMemoryPressureCallback(MemoryPressureCallback callback) {
  std::lock_guard<std::mutex> lock(callbackMutex_);
  memoryPressureCallback_ = callback;
}

void CudaMemoryPool::setSoftLimitPercent(int percent) {
  if (percent < 0) percent = 0;
  if (percent > 100) percent = 100;
  softLimitPercent_.store(percent, std::memory_order_relaxed);
  if (sd::Environment::getInstance().isVerbose()) {
    sd_printf("CudaMemoryPool: Soft limit set to %d%% (0=disabled)\n", percent);
  }
}

CudaMemoryPool::CudaMemoryPool() {
  try {
    if (sd::Environment::getInstance().isDebug() || sd::Environment::getInstance().isVerbose()) {
      sd_debug("CudaMemoryPool: Beginning construction...\n", "");
    }

    std::memset(pools_, 0, sizeof(pools_));
    std::memset(poolInitialized_, 0, sizeof(poolInitialized_));
    std::memset(peerAccessEnabled_, 0, sizeof(peerAccessEnabled_));
    supported_ = checkSupport();

    if (supported_) {
      sd_debug("CUDA Memory Pools: Supported and enabled\n", "");
    } else {
      sd_debug("CUDA Memory Pools: Not supported (CUDA < 11.2), using fallback\n", "");
    }

    // Initialize pinned host memory limit from Environment.
    // Configurable via SD_CUDA_PINNED_HOST_LIMIT env var (in MB) or
    // Environment::setCudaPinnedHostLimit() from Java. Default is 8 GB.
    // Pinned host memory is a last-resort fallback when all GPUs are exhausted.
    // A large limit causes excessive host memory consumption that counts toward
    // JavaCPP's maxPhysicalBytes, triggering OOM during long-running workloads.
    int64_t limitMB = Environment::getInstance().cudaPinnedHostLimit();
    size_t limit = static_cast<size_t>(limitMB) * 1024ULL * 1024ULL;
    pinnedHostBytesLimit_.store(limit);
    if (sd::Environment::getInstance().isVerbose()) {
      sd_printf("CudaMemoryPool: Pinned host memory limit: %zu bytes (%.1f GB)\n",
                limit, limit / (1024.0 * 1024.0 * 1024.0));
    }

    // Initialize proactive soft-limit from Environment.
    // Configurable via SD_CUDA_SOFT_LIMIT_PERCENT env var or
    // Environment::setCudaSoftLimitPercent() from Java. Default is 0 (disabled).
    // Set to e.g. 70 to proactively route allocations to other devices when
    // GPU usage exceeds 70%, preventing cumulative exhaustion from many small
    // allocations (DSP warmup intermediates) before the watchdog kills at 92%.
    int softLimit = Environment::getInstance().cudaSoftLimitPercent();
    if (softLimit > 0 && softLimit <= 100) {
      softLimitPercent_.store(softLimit, std::memory_order_relaxed);
      if (sd::Environment::getInstance().isVerbose()) {
        sd_printf("CudaMemoryPool: Proactive soft limit: %d%% (from Environment)\n", softLimit);
      }
    }

    initializePeerAccess();

    if (sd::Environment::getInstance().isDebug() || sd::Environment::getInstance().isVerbose()) {
      sd_debug("CudaMemoryPool: Construction completed successfully\n", "");
    }
  } catch (...) {
    safeSetErrorContext(1, "CudaMemoryPool: pool construction failed with an unknown exception");
    supported_ = false;
    sd_debug("CudaMemoryPool: Exception during construction - disabling CUDA memory pools\n", "");
  }
}

void CudaMemoryPool::initializePeerAccess() {
  if (peerAccessInitialized_) return;
  peerAccessInitialized_ = true;

  int deviceCount = 0;
  cudaGetDeviceCount(&deviceCount);
  if (deviceCount <= 1) return;

  int prevDev = -1;
  cudaGetDevice(&prevDev);

  for (int i = 0; i < deviceCount && i < MAX_DEVICES; i++) {
    peerAccessEnabled_[i][i] = true;  // device can always access its own memory
    for (int j = 0; j < deviceCount && j < MAX_DEVICES; j++) {
      if (i == j) continue;
      int canAccess = 0;
      cudaDeviceCanAccessPeer(&canAccess, i, j);
      if (canAccess) {
        cudaError_t setDeviceErr = cudaSetDevice(i);
        if (setDeviceErr != cudaSuccess) {
          cudaGetLastError();
          continue;
        }
        cudaError_t err = cudaDeviceEnablePeerAccess(j, 0);
        if (err == cudaSuccess || err == cudaErrorPeerAccessAlreadyEnabled) {
          peerAccessEnabled_[i][j] = true;
          sd_debug("CudaMemoryPool: Enabled peer access from device %d to device %d\n", i, j);
        } else {
          cudaGetLastError();  // clear error
          sd_debug("CudaMemoryPool: Failed to enable peer access from device %d to device %d\n", i, j);
        }
      }
    }
  }

  cudaSetDevice(prevDev);
}

CudaMemoryPool::~CudaMemoryPool() {
  releaseAll();
}

bool CudaMemoryPool::checkSupport() {
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  // ZLUDA does not implement cuMemAllocAsync, but it forwards CUstream handles
  // directly as hipStream_t. Query the underlying ROCm allocator instead.
  return zluda_hip::memoryPoolsSupported(0);
#else
  // Memory pools require CUDA 11.2+
  int driverVersion = 0;
  cudaDriverGetVersion(&driverVersion);

  // CUDA version is encoded as 1000*major + 10*minor
  // 11.2 = 11020
  if (driverVersion < 11020) {
    return false;
  }

  // Also check that the device supports memory pools
  int deviceCount = 0;
  cudaGetDeviceCount(&deviceCount);

  if (deviceCount == 0) {
    return false;
  }

  // Check first device for memory pool support
  int supportsMemoryPools = 0;
  cudaDeviceGetAttribute(&supportsMemoryPools, cudaDevAttrMemoryPoolsSupported, 0);

  return supportsMemoryPools != 0;
#endif
}

bool CudaMemoryPool::initializeForDevice(int deviceId) {
  if (!supported_ || deviceId < 0 || deviceId >= MAX_DEVICES) {
    return false;
  }

  std::lock_guard<std::mutex> lock(initMutex_);

  if (poolInitialized_[deviceId]) {
    return true;  // Already initialized
  }

  // This API is public, so it must not assume the caller already switched to
  // the target device before querying device-local pool and memory attributes.
  int savedDev = -1;
  cudaError_t getDevErr = cudaGetDevice(&savedDev);
  bool needDeviceRestore = (getDevErr == cudaSuccess && savedDev != deviceId);
  if (needDeviceRestore) {
    cudaError_t setDevErr = cudaSetDevice(deviceId);
    if (setDevErr != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
  }

  auto restoreDevice = [needDeviceRestore, savedDev]() {
    if (needDeviceRestore) cudaSetDevice(savedDev);
  };

  // Configure the pool release threshold based on device memory ratio.
  // The pool holds reserved memory for reuse. Setting this to a fraction of total
  // GPU memory ensures the pool returns excess memory to the driver, leaving headroom
  // for CUDA contexts, streams, cuDNN workspaces, and other non-pool allocations.
  size_t devFree = 0, devTotal = 0;
  cudaMemGetInfo(&devFree, &devTotal);
  int releasePercent = Environment::getInstance().memory().poolReleaseThresholdPercent();
  uint64_t threshold = static_cast<uint64_t>(devTotal * (releasePercent / 100.0));
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  auto poolStatus = zluda_hip::configureDefaultPool(deviceId, threshold);
  cudaError_t err = poolStatus == zluda_hip::Status::SUCCESS ? cudaSuccess : cudaErrorUnknown;
#else
  cudaError_t err = cudaDeviceGetDefaultMemPool(&pools_[deviceId], deviceId);
  if (err == cudaSuccess) {
    err = cudaMemPoolSetAttribute(pools_[deviceId], cudaMemPoolAttrReleaseThreshold, &threshold);
  }
#endif
  if (err != cudaSuccess) {
    sd_debug("Warning: Could not configure stream-ordered pool: %s\n", streamOrderedErrorString(err), "");
    restoreDevice();
    return false;
  } else {
    sd_debug("CudaMemoryPool: Device %d pool release threshold set to %zu MB (%d%% of %zu MB total)\n",
              deviceId, threshold / (1024*1024), releasePercent, devTotal / (1024*1024));
  }

  poolInitialized_[deviceId] = true;
  sd_debug("CUDA Memory Pool initialized for device %d\n", deviceId, "");
  restoreDevice();

  return true;
}

void* CudaMemoryPool::allocateLocalAsync(size_t size, int deviceId, cudaStream_t stream) {
  if (released_.load(std::memory_order_acquire) || size == 0 ||
      deviceId < 0 || deviceId >= MAX_DEVICES || !enabled_.load() || !supported_) {
    return nullptr;
  }

  int savedDev = -1;
  cudaError_t getDevErr = cudaGetDevice(&savedDev);
  bool restore = getDevErr == cudaSuccess && savedDev != deviceId;
  if (restore && cudaSetDevice(deviceId) != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }

  if (!poolInitialized_[deviceId] && !initializeForDevice(deviceId)) {
    if (restore) cudaSetDevice(savedDev);
    return nullptr;
  }

  void* ptr = nullptr;
  cudaError_t err = streamOrderedMalloc(&ptr, size, stream);
  if (err != cudaSuccess || ptr == nullptr) {
    sd_printf("CudaMemoryPool::allocateLocalAsync failed dev=%d size=%zu stream=%p: %s\n",
              deviceId, size, reinterpret_cast<void*>(stream), streamOrderedErrorString(err));
    ptr = nullptr;
  } else {
    recordDiagnosticPoolAllocation(ptr, size, deviceId, "local-async");
  }
  if (restore) cudaSetDevice(savedDev);
  return ptr;
}

void* CudaMemoryPool::allocate(size_t size, int deviceId, cudaStream_t stream, int* actualDeviceId) {
  if (tl_allocationRequestTrackingDepth > 0 && size > tl_peakAllocationRequestBytes) {
    tl_peakAllocationRequestBytes = size;
  }
  if (tl_dspWarmupAllocationTracking && !tl_graphExecutionActive && size > 0) {
    tl_dspWarmupAllocationBytes += static_cast<long long>(size);
    tl_dspWarmupAllocationCount++;
  }

  // After releaseAll(), the pool is torn down. Return nullptr.
  if (released_.load(std::memory_order_acquire)) {
    return nullptr;
  }

  // Reap event-deferred direct frees whose consumers completed (task #57).
  // The atomic gate makes this a no-op load in the common (empty) case.
  if (deferredFreeCount_.load(std::memory_order_acquire) != 0) {
    drainDeferredDirectFrees();
  }

  // During CUDA graph capture, use pre-allocated workspace instead of cudaMallocAsync.
  // This eliminates cudaGraphMemAllocNode from the captured graph, preventing
  // "invalid argument" on cudaGraphLaunch from unpaired alloc/free nodes.
  if (tl_graphExecutionActive && tl_captureWorkspace != nullptr) {
    // Align to 256 bytes for GPU memory alignment
    size_t aligned = (size + 255) & ~255ULL;
    if (tl_captureWorkspaceOffset + aligned <= tl_captureWorkspaceSize) {
      void* ptr = static_cast<char*>(tl_captureWorkspace) + tl_captureWorkspaceOffset;
      tl_captureWorkspaceOffset += aligned;
      tl_captureWorkspacePoolBytes += aligned;
      if (actualDeviceId) *actualDeviceId = deviceId;
      return ptr;
    }
    // Workspace exhausted — THROW so the caller gets a stack trace.
    // Falling through to cudaMallocAsync during graph capture corrupts the capture
    // stream (error 901 / invalid argument), making the entire capture invalid.
    // Previously returned nullptr (silent failure) — the caller got a null buffer
    // and crashed with a misleading KERNEL_FAILURE. Now we throw with actionable
    // diagnostic info so the user can increase the workspace size.
    {
      std::string errMsg =
          "CudaMemoryPool: CAPTURE WORKSPACE OOM — workspace exhausted during CUDA graph capture.\n"
          "  workspace_used=" + std::to_string(tl_captureWorkspaceOffset / (1024*1024)) + "MB"
          "  requested=" + std::to_string(aligned / (1024*1024)) + "MB"
          "  workspace_total=" + std::to_string(tl_captureWorkspaceSize / (1024*1024)) + "MB"
          "  (used+requested=" + std::to_string((tl_captureWorkspaceOffset + aligned) / (1024*1024)) + "MB"
          " > total=" + std::to_string(tl_captureWorkspaceSize / (1024*1024)) + "MB)\n"
          "  FIX: Increase capture workspace via Environment property:\n"
          "    -Dnd4j.dsp.captureWorkspaceMb=512  (or higher)\n"
          "  or env var: ND4J_DSP_CAPTURE_WORKSPACE_MB=512";
      THROW_EXCEPTION(errMsg.c_str());
    }
  }
  if (tl_graphExecutionActive && tl_captureWorkspace == nullptr) {
    // This should be unreachable: the capture code in NativeDynamicShapePlan_gpubackend.cpp
    // aborts capture if workspace allocation fails. If we get here, it means
    // capture is active without a workspace — this will corrupt the capture stream.
    // Fail loudly per design: capture failures must not be silently recovered from.
    std::string errMsg = "CudaMemoryPool::allocate called during CUDA graph capture but NO capture workspace is set! "
                         "size=" + std::to_string(size) + " bytes. "
                         "This indicates a bug in the capture setup — capture should have been aborted "
                         "when workspace allocation failed.";
    THROW_EXCEPTION(errMsg.c_str());
  }

  // Clear any previous CUDA errors to ensure clean state for allocation
  cudaError_t prevErr = cudaGetLastError();
  if (prevErr != cudaSuccess) {
    sd_debug("CudaMemoryPool::allocate: Cleared previous CUDA error before allocation: %s\n",
             cudaGetErrorString(prevErr), "");
  }

  if (actualDeviceId) *actualDeviceId = deviceId;

  // Ensure we're on the requested device. cudaMallocAsync and cudaMalloc both
  // allocate on the CURRENT device, not on the deviceId parameter. Without this
  // check, callers that forgot to cudaSetDevice() before allocate() would silently
  // allocate on the wrong GPU, causing "invalid argument" errors during cross-device
  // copies when the pointer doesn't belong to the expected device.
  // We save and restore the original device to avoid side effects on the caller.
  int savedDev = -1;
  cudaGetDevice(&savedDev);
  bool needDeviceRestore = (savedDev != deviceId);
  if (needDeviceRestore) {
    cudaError_t setDevErr = cudaSetDevice(deviceId);
    if (setDevErr != cudaSuccess) {
      cudaGetLastError();
      return nullptr;
    }
  }

  // Helper to restore device before returning
  auto restoreDevice = [needDeviceRestore, savedDev]() {
    if (needDeviceRestore) cudaSetDevice(savedDev);
  };

  // Resolve the consumer/allocation stream up front — the soft-limit failover
  // below needs it for managed-fallback prefetch ordering (task #57).
  cudaStream_t allocStream = resolveCaptureStream(stream);
  allocStream = resolveNullStream(allocStream);

  // CROSS-DEVICE PLACEMENT: cudaMallocAsync allocates from the mem pool of the STREAM'S
  // device, NOT the current device. The resolved allocStream (tl_dspExecutionStream / the
  // LaunchContext stream) can be bound to the plan's PRIMARY device (a bound segment's stream
  // is on its own device). For a secondary-device allocation using it silently places the
  // buffer on the primary device even though we cudaSetDevice(deviceId) above — and a later device-`deviceId` H2D onto
  // that device-0 buffer then fails with cudaErrorInvalidValue. We are already on deviceId
  // here, so use its per-thread stream to guarantee the allocation lands in device
  // `deviceId`'s VRAM. Device 0 keeps the resolved DSP stream (single-GPU hot path untouched).
#if !defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  // Keep the buffer's work on its own device: use the resolved stream only when it
  // belongs to deviceId (same stream the H2D/kernels use — stays stream-ordered);
  // fall back to the per-thread stream only for a genuinely foreign stream.
  if (allocStream != cudaStreamPerThread) {
    int resolvedDev = -1;
    if (cudaStreamGetDevice(allocStream, &resolvedDev) != cudaSuccess) {
      cudaGetLastError();
      resolvedDev = -1;
    }
    if (resolvedDev != deviceId) allocStream = cudaStreamPerThread;
  }
#endif
  DSP_DIAG(STREAM_SYNC,
           "STREAM_ROUTE site=pool.allocate dev=%d resolved=%p final=%p",
           deviceId, (void*)resolveNullStream(resolveCaptureStream(stream)), (void*)allocStream);

  // ─── Proactive soft-limit check ───────────────────────────────────────────
  // When enabled, check device usage BEFORE attempting local allocation.
  // If the device is above the soft-limit threshold, route to allocateFailover()
  // proactively. This prevents cumulative exhaustion from many small allocations
  // (e.g., DSP slot-by-slot warmup intermediates) that individually succeed
  // but collectively fill the GPU, racing past the watchdog's kill threshold.
  //
  // Skipped during CUDA graph capture (tl_graphExecutionActive) because
  // failover is impossible during capture — stream sync would break it.
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  const int softLimit = 0;  // no cross-placement failover in the DSP/ZLUDA path
#else
  int softLimit = softLimitPercent_.load(std::memory_order_relaxed);
#endif
  if (softLimit > 0 && !tl_graphExecutionActive) {
    size_t freeMem = 0, totalMem = 0;
    cudaGetLastError();  // clear any sticky error before querying
    cudaError_t memInfoErr = cudaMemGetInfo(&freeMem, &totalMem);
    if (memInfoErr == cudaSuccess && totalMem > 0) {
      double usagePercent = 100.0 * (1.0 - static_cast<double>(freeMem) / static_cast<double>(totalMem));
      if (usagePercent >= static_cast<double>(softLimit)) {
        if (sd::Environment::getInstance().isVerbose()) {
          sd_printf("CudaMemoryPool::allocate: Proactive failover — device %d at %.1f%% usage "
                    "(soft limit %d%%), routing %zu bytes to another device\n",
                    deviceId, usagePercent, softLimit, size);
        }
        // skipSameDeviceRetry=true: the whole point of the soft limit is to route
        // to another device. If we let Step 1 trim-and-retry on the same device,
        // it succeeds (pool's own usage is low — the high cudaMemGetInfo reading
        // is from other processes), keeping all allocations on device 0 while
        // device 1 sits idle with gigabytes free.
        auto result = allocateFailover(size, deviceId, actualDeviceId,
                                       /*skipSameDeviceRetry=*/true, allocStream);
        if (result != nullptr) {
          restoreDevice();
          return result;
        }
        // All other devices also full — fall through to attempt local allocation.
        // This is the correct behavior: better to try and potentially succeed
        // (the soft limit is conservative) than to fail without trying.
        if (sd::Environment::getInstance().isVerbose()) {
          sd_printf("CudaMemoryPool::allocate: Proactive failover found no alternative, "
                    "attempting local allocation on device %d\n", deviceId);
        }
      }
    }
  }

  // (allocStream resolved above, before the soft-limit block.)

  // ZLUDA allocations use the CUDA ABI so every pointer is registered by
  // ZLUDA before it reaches a kernel. If the optional HIP pool is unavailable,
  // keep using registered synchronous CUDA allocations instead of changing
  // execution or placement mode.
  if (!enabled_.load() || !supported_) {
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, size);
    if (err == cudaSuccess && ptr != nullptr) {
      registerDirectAllocation(ptr, size);
      restoreDevice();
      return ptr;
    }
    sd_printf("CudaMemoryPool::allocate: ZLUDA CUDA allocation failed on device %d size=%zu: %s\n",
              deviceId, size, cudaGetErrorString(err));
    cudaGetLastError();
    restoreDevice();
    return nullptr;
#else
    void* ptr = nullptr;
    if (tl_graphExecutionActive) {
      cudaError_t err = streamOrderedMalloc(&ptr, size, allocStream);
      if (err != cudaSuccess) {
        cudaGetLastError();
        restoreDevice();
        return nullptr;
      }
      recordDiagnosticPoolAllocation(ptr, size, deviceId, "allocate-pools-off-capture");
      restoreDevice();
      return ptr;
    }
    cudaError_t err = cudaMalloc(&ptr, size);
    if (err == cudaSuccess && ptr != nullptr) {
      registerDirectAllocation(ptr, size);
      restoreDevice();
      return ptr;
    }
    sd_debug("cudaMalloc (pools-off path) failed: %s\n", cudaGetErrorString(err), "");
    auto result = allocateFailover(size, deviceId, actualDeviceId,
                                   /*skipSameDeviceRetry=*/false, allocStream);
    restoreDevice();
    return result;
#endif
  }

  // Initialize pool for this device if needed.
  if (!poolInitialized_[deviceId] && !initializeForDevice(deviceId)) {
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
    // The HIP pool is an optimization, not a prerequisite for ZLUDA. Fall
    // back to cudaMalloc so ZLUDA registers this pointer before launch.
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, size);
    if (err == cudaSuccess && ptr != nullptr) {
      registerDirectAllocation(ptr, size);
      restoreDevice();
      return ptr;
    }
    sd_printf("CudaMemoryPool::allocate: failed to initialize optional ROCm pool and CUDA allocation failed on device %d: %s\n",
              deviceId, cudaGetErrorString(err));
    cudaGetLastError();
    restoreDevice();
    return nullptr;
#else
    void* ptr = nullptr;
    if (tl_graphExecutionActive) {
      cudaError_t err = streamOrderedMalloc(&ptr, size, allocStream);
      if (err != cudaSuccess) {
        cudaGetLastError();
        restoreDevice();
        return nullptr;
      }
      recordDiagnosticPoolAllocation(ptr, size, deviceId, "allocate-pools-off-capture");
      restoreDevice();
      return ptr;
    }
    cudaError_t err = cudaMalloc(&ptr, size);
    if (err == cudaSuccess && ptr != nullptr) {
      registerDirectAllocation(ptr, size);
      restoreDevice();
      return ptr;
    }
    sd_debug("cudaMalloc (uninit-device path) failed: %s\n", cudaGetErrorString(err), "");
    auto result = allocateFailover(size, deviceId, actualDeviceId,
                                   /*skipSameDeviceRetry=*/false, allocStream);
    restoreDevice();
    return result;
#endif
  }

  // ─── Per-process device budget (Environment::maxDeviceMemory) ─────────────
  // When a bound is set (>0), cap THIS process's device pool usage: if serving
  // `size` locally would push pool-used past the budget, route to
  // allocateFailover (host-resident managed / peer — safe post-#57) instead of
  // growing device reservation. Uses the pool's OWN usage (cudaMemPoolAttr-
  // UsedMemCurrent via getStats), NOT cudaMemGetInfo, so co-tenant processes on
  // the same GPU don't distort the accounting — this is the bound a scheduler
  // packs against (kompile embedding lane: "this process gets N GB of the GPU").
  // Skipped during capture (failover would break it) and when unbounded
  // (-1 default: a single atomic load, zero behavioral change for every existing
  // caller — the whole regression surface is off unless a bound is explicitly set
  // via Nd4j.getEnvironment().setMaxDeviceMemory() or SD_MAX_DEVICE_BYTES).
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  const int64_t deviceBudget = -1;  // preserve ROCm stream/device placement
#else
  const int64_t deviceBudget = Environment::getInstance().maxDeviceMemory();
#endif
  if (deviceBudget > 0 && !tl_graphExecutionActive && poolInitialized_[deviceId]) {
    size_t poolUsed = 0, poolReserved = 0;
    getStats(deviceId, poolUsed, poolReserved);
    if (poolUsed + size > static_cast<size_t>(deviceBudget)) {
      DSP_DIAG(MEMORY,
               "DEVICE_BUDGET_EXCEEDED: dev=%d poolUsed=%zu + req=%zu > budget=%lld — failover to host/peer",
               deviceId, poolUsed, size, static_cast<long long>(deviceBudget));
      auto result = allocateFailover(size, deviceId, actualDeviceId,
                                     /*skipSameDeviceRetry=*/true, allocStream);
      if (result != nullptr) {
        restoreDevice();
        return result;
      }
      // Failover exhausted every device + host — fall through to a local attempt
      // rather than hard-failing (the caller still handles a null return). A bound
      // that cannot be met even with host spill is a genuine, unavoidable OOM.
      DSP_DIAG(MEMORY, "DEVICE_BUDGET_EXCEEDED: failover found no home — attempting local (device %d)",
               deviceId);
    }
  }

  // Use async allocation from pool - THIS IS THE FAST PATH (no tracking needed)
  void* ptr = nullptr;
  // Use the stream provided by the caller. During graph capture, nullptr is resolved
  // to the active capture stream to avoid cross-stream capture invalidation.
  // Outside capture, nullptr means default stream 0 and allows broad pool reuse.
  // Callers that need a specific compute stream (e.g., Workspace.cu) should resolve
  // it themselves before calling allocate(). We intentionally do NOT auto-detect the
  // stream here because it would cause recursive ContextBuffers initialization:
  // CudaMemoryPool::allocate() -> LaunchContext::defaultContext() -> getCudaStream()
  // -> ContextBuffers::initialize() -> CudaMemoryPool::allocate() -> ...
  cudaError_t err = streamOrderedMalloc(&ptr, size, allocStream);

#if !defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  if (err == cudaErrorNotSupported && !tl_graphExecutionActive) {
    // CUDA-ABI compatibility runtimes may implement cudaMalloc/cudaFree without
    // stream-ordered allocation. Preserve device placement with a tracked direct
    // allocation instead of treating a missing API as memory pressure.
    cudaGetLastError();
    ptr = nullptr;
    err = cudaMalloc(&ptr, size);
    if (err == cudaSuccess && ptr != nullptr) {
      registerDirectAllocation(ptr, size);
      restoreDevice();
      return ptr;
    }
  }
#endif

  if (err != cudaSuccess) {
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
    // Never synchronize, spill, or switch execution mode on the ROCm/ZLUDA
    // path. DSP capture/replay requires the allocation to remain ordered on
    // this exact HIP stream.
    sd_printf("CudaMemoryPool::allocate: ZLUDA-compatible device allocation failed on device %d size=%zu stream=%p: %s\n",
              deviceId, size, reinterpret_cast<void*>(allocStream), streamOrderedErrorString(err));
    restoreDevice();
    return nullptr;
#endif
    // During CUDA graph capture, error recovery (stream sync, failover) would break
    // capture. Return nullptr — the caller must handle allocation failure during capture.
    if (tl_graphExecutionActive) {
      cudaGetLastError();  // clear sticky error
      restoreDevice();
      return nullptr;
    }

    // cudaMallocAsync failure places an error both on the host-side sticky state
    // AND on the stream.  We must clear both before retrying.
    cudaGetLastError();  // clear host-side sticky error
    if (allocStream != nullptr) {
      cudaStreamSynchronize(allocStream);
    }
    cudaGetLastError();  // clear any error surfaced by the sync

    // STREAM MISMATCH FIX: The most common cause of cudaMallocAsync failure is
    // that memory was freed on a different stream (e.g., execStream) than the
    // allocation stream (nullptr/stream 0). The pool can't reuse freed memory
    // across streams without synchronization. Sync dirty free streams and retry
    // BEFORE going to the heavyweight allocateFailover path.
    {
      bool syncedAny = false;
      std::lock_guard<std::mutex> lock(dirtyStreamsMutex_[deviceId]);
      for (auto s : dirtyFreeStreams_[deviceId]) {
        if (s != allocStream) {  // only sync OTHER streams (our stream already synced above)
          cudaStreamSynchronize(s);
          syncedAny = true;
        }
      }
      if (syncedAny) {
        dirtyFreeStreams_[deviceId].clear();
        cudaGetLastError();  // clear any error from syncs
        ptr = nullptr;
        err = streamOrderedMalloc(&ptr, size, allocStream);
        if (err == cudaSuccess && ptr != nullptr) {
          recordDiagnosticPoolAllocation(ptr, size, deviceId, "allocate-retry-dirty-stream");
          restoreDevice();
          return ptr;  // Success after stream sync — no failover needed
        }
        cudaGetLastError();
      }
    }

    // CROSS-DEVICE STREAM FIX: the resolved allocStream (e.g. tl_dspExecutionStream, the DSP
    // execution stream) can belong to a DIFFERENT device than `deviceId`. During multi-GPU
    // op-segment sharding a secondary device's constants can be allocated while that device is
    // current but no segment is bound there (e.g. weight preload), so tl_dspExecutionStream is
    // still the primary device's stream — and cudaMallocAsync
    // requires a stream on the allocating device, so it fails. Retry on the target device's OWN
    // per-thread stream (valid: we are on `deviceId` here) BEFORE spilling to managed host
    // memory, so the constant lands in device `deviceId`'s VRAM (where an async H2D is valid)
    // instead of host-resident managed pages (which force slow UVA faults for every device op).
    {
      cudaGetLastError();
      ptr = nullptr;
      cudaError_t perThreadErr = streamOrderedMalloc(&ptr, size, cudaStreamPerThread);
      if (perThreadErr == cudaSuccess && ptr != nullptr) {
        recordDiagnosticPoolAllocation(ptr, size, deviceId, "allocate-retry-per-thread");
        restoreDevice();
        return ptr;
      }
      cudaGetLastError();
    }

    // Still failed after stream sync. Log and go to full failover.
    size_t poolUsed = 0, poolReserved = 0;
    getStats(deviceId, poolUsed, poolReserved);
    sd_printf("CudaMemoryPool::allocate: cudaMallocAsync failed on device %d (size=%zu): %s\n"
              "  Pool: used=%zu MB, reserved=%zu MB (reclaimable=%zu MB)\n",
              deviceId, size, cudaGetErrorString(err),
              poolUsed / (1024*1024), poolReserved / (1024*1024),
              (poolReserved > poolUsed ? (poolReserved - poolUsed) : 0) / (1024*1024));

    //  Do NOT fall back to cudaMalloc here. Direct cudaMalloc allocations
    // bypass pool stats (cudaMemPoolAttrUsedMemCurrent won't track them), causing
    // getStats() to underreport memory usage. Go straight to allocateFailover()
    // which does trimPool + retry in a controlled way.
    auto result = allocateFailover(size, deviceId, actualDeviceId,
                                   /*skipSameDeviceRetry=*/false, allocStream);
    restoreDevice();
    return result;
  }

  // Pool allocation succeeded. Track ownership only while MEMORY diagnostics are enabled.
  recordDiagnosticPoolAllocation(ptr, size, deviceId, "allocate");
  restoreDevice();
  return ptr;
}

void* CudaMemoryPool::allocateFailover(size_t size, int currentDeviceId, int* actualDeviceId,
                                       bool skipSameDeviceRetry, cudaStream_t consumerStream) {
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  // DSP/ZLUDA must preserve the requested device and consumer stream. Cross-device,
  // managed, pinned-host, or synchronous allocation changes replay semantics.
  sd_printf("CudaMemoryPool::allocateFailover: disabled for ROCm/ZLUDA "
            "(device=%d size=%zu stream=%p)\n",
            currentDeviceId, size, reinterpret_cast<void*>(consumerStream));
  return nullptr;
#endif
  // Policy (reason, candidate admission/order, pressure event, host limits,
  // diagnostics) is the backend-neutral memory/DeviceFailoverPolicy.h.
  static const char* const kWho = "CudaMemoryPool::allocateFailover";
  const char* failoverReason = failoverReasonName(skipSameDeviceRetry);
  logFailoverBegin(kWho, failoverReason, currentDeviceId, size, skipSameDeviceRetry,
                   (const void*)consumerStream);

  // OOM path: reap any completed deferred direct frees first — their memory may
  // be exactly what this allocation needs (task #57).
  drainDeferredDirectFrees();

  // Get available memory on current device for pressure event
  size_t currentFreeMem = 0, currentTotalMem = 0;
  int prevDev = -1;
  cudaGetDevice(&prevDev);
  if (prevDev != currentDeviceId) {
    cudaSetDevice(currentDeviceId);
  }
  // Clear any sticky CUDA error before querying memory — a pending error causes
  // cudaMemGetInfo to fail and return total=0, masking the real memory state.
  cudaGetLastError();
  auto memInfoErr = cudaMemGetInfo(&currentFreeMem, &currentTotalMem);
  if (memInfoErr != cudaSuccess) {
    sd_printf("CudaMemoryPool::allocateFailover: cudaMemGetInfo FAILED on device %d: %s (error %d)\n",
              currentDeviceId, cudaGetErrorString(memInfoErr), static_cast<int>(memInfoErr));
    cudaGetLastError();  // Clear the error from the failed cudaMemGetInfo call itself
  }

  // Diagnostic: show pool stats alongside cudaMemGetInfo so we can distinguish
  // "pool holds reserved memory" from "GPU genuinely full"
  if (DSP_DIAG_ENABLED(MEMORY)) {
    size_t poolUsed = 0, poolReserved = 0;
    getStats(currentDeviceId, poolUsed, poolReserved);

    size_t mcDevice = MemoryCounter::getInstance().allocatedDevice(currentDeviceId);
    size_t mcHost = MemoryCounter::getInstance().allocatedGroup(MemoryType::HOST);
    size_t mcDeviceGroup = MemoryCounter::getInstance().allocatedGroup(MemoryType::DEVICE);
    size_t pinnedUsed = pinnedHostBytesUsed_.load();

    sd_printf("CudaMemoryPool::allocateFailover: MEMORY DIAGNOSTIC on device %d:\n"
              "  cudaMemGetInfo: free=%zu MB, total=%zu MB\n"
              "  Pool: used=%zu MB, reserved=%zu MB (reclaimable=%zu MB)\n"
              "  MemoryCounter: device[%d]=%zu MB, deviceGroup=%zu MB, hostGroup=%zu MB\n"
              "  Pinned host fallback: %zu MB\n"
              "  Requested: %zu bytes (%.2f MB)\n",
              currentDeviceId,
              currentFreeMem / (1024*1024), currentTotalMem / (1024*1024),
              poolUsed / (1024*1024), poolReserved / (1024*1024), (poolReserved - poolUsed) / (1024*1024),
              currentDeviceId, mcDevice / (1024*1024), mcDeviceGroup / (1024*1024), mcHost / (1024*1024),
              pinnedUsed / (1024*1024),
              size, size / (1024.0*1024.0));
  }

  if (prevDev != currentDeviceId) {
    cudaSetDevice(prevDev);
  }

  // Step 1: Trim pool and retry on the SAME device.
  // trimPool() syncs only streams with pending cudaFreeAsync (tracked in dirtyFreeStreams_),
  // then releases pool-reserved memory back to the driver.
  //
  // SKIP when skipSameDeviceRetry is true (proactive soft-limit path). The soft limit's
  // purpose is to route allocations to ANOTHER device when cudaMemGetInfo reports high
  // overall GPU usage. But trim-and-retry succeeds when the pool's own usage is low
  // (the high usage is from other CUDA processes sharing the GPU). Succeeding here
  // keeps all allocations on the overloaded device, defeating the soft limit entirely.
  if (!skipSameDeviceRetry && supported_ && poolInitialized_[currentDeviceId]) {
    trimPool(currentDeviceId);

    // Log post-trim state to see how much memory was actually recovered
    if (DSP_DIAG_ENABLED(MEMORY)) {
      size_t postTrimFree = 0, postTrimTotal = 0;
      size_t postTrimPoolUsed = 0, postTrimPoolReserved = 0;
      {
        int prevDev2 = -1;
        cudaGetDevice(&prevDev2);
        if (prevDev2 != currentDeviceId) cudaSetDevice(currentDeviceId);
        cudaMemGetInfo(&postTrimFree, &postTrimTotal);
        if (prevDev2 != currentDeviceId) cudaSetDevice(prevDev2);
      }
      getStats(currentDeviceId, postTrimPoolUsed, postTrimPoolReserved);
      sd_printf("CudaMemoryPool::allocateFailover: After trim on device %d: "
                "cudaFree=%zu MB (was %zu MB, recovered %zu MB), pool used=%zu MB, reserved=%zu MB\n",
                currentDeviceId,
                postTrimFree / (1024*1024), currentFreeMem / (1024*1024),
                (postTrimFree > currentFreeMem ? (postTrimFree - currentFreeMem) : 0) / (1024*1024),
                postTrimPoolUsed / (1024*1024), postTrimPoolReserved / (1024*1024));
    }

    // trimPool() restores the caller's original device. Switch back to the
    // requested device before retrying so the retry allocation lands where the
    // diagnostics and actualDeviceId expect.
    int retryPrevDev = -1;
    cudaGetDevice(&retryPrevDev);
    bool retryNeedRestore = (retryPrevDev != currentDeviceId);
    if (retryNeedRestore) {
      cudaSetDevice(currentDeviceId);
    }

    // Try cudaMallocAsync first (reuses pool memory directly)
    // Use nullptr (default stream) to avoid LaunchContext recursion.
    void* ptr = nullptr;
    cudaError_t err = streamOrderedMalloc(&ptr, size, nullptr);
    if (err == cudaSuccess && ptr != nullptr) {
      sd_debug("CudaMemoryPool::allocateFailover: Succeeded via pool after trim on device %d\n", currentDeviceId);
      if (actualDeviceId) *actualDeviceId = currentDeviceId;
      recordDiagnosticPoolAllocation(ptr, size, currentDeviceId, "allocate-failover-local");
      if (retryNeedRestore) cudaSetDevice(retryPrevDev);
      return ptr;
    }
    cudaGetLastError();  // clear error

    // No raw cudaMalloc fallback here: the cudaMallocAsync above already reuses the
    // driver memory released by trimPool(). If it still failed, fall through to other
    // devices rather than introducing a non-pool (cudaMalloc) allocation that bypasses
    // pool stats and needs special cudaFree routing.
    if (retryNeedRestore) cudaSetDevice(retryPrevDev);
    cudaGetLastError();  // clear error
  }

  // Step 2: Try ALL other GPU devices with free memory.
  // IMPORTANT: Do NOT skip non-peer devices. On multi-GPU systems without NVLink
  // (e.g. RTX 3070 Ti + RTX 4090 on separate PCIe), peer access is unavailable
  // but cudaMallocManaged provides transparent UVA page migration that works
  // correctly. Blocking non-peer devices causes unnecessary OOM crashes when
  // there are gigabytes of free memory on other GPUs.
  // Peer devices: use cudaMallocAsync/cudaMalloc (fastest, direct P2P).
  // Non-peer devices: use cudaMallocManaged (UVA page migration, still GPU-speed
  //   after first touch — far better than pinned host memory).
  int deviceCount = 0;
  cudaGetDeviceCount(&deviceCount);

  std::vector<FailoverCandidate> candidates = collectFailoverCandidates(
      deviceCount, MAX_DEVICES, currentDeviceId, size,
      [this](int d) { return isDeviceExcludedFromFailover(d); },
      [this, currentDeviceId](int d, size_t& freeMem, size_t& totalMem, bool& isPeer) {
        isPeer = peerAccessEnabled_[currentDeviceId][d];
        cudaError_t setDeviceErr = cudaSetDevice(d);
        if (setDeviceErr != cudaSuccess) {
          DSP_DIAG(MEMORY,
                   "ALLOCATE_FAILOVER_CANDIDATE_SKIP: device=%d reason=cudaSetDevice-failed error=%d message=%s",
                   d, (int)setDeviceErr, cudaGetErrorString(setDeviceErr));
          cudaGetLastError();
          return false;
        }

        // Trim this device's pool before checking free memory. Without trimming,
        // cudaMemGetInfo reports free memory MINUS pool reserved, which can be
        // much lower than actual available memory.
        if (supported_ && poolInitialized_[d]) {
          trimPool(d);
        }

        cudaGetLastError();
        cudaError_t infoErr = cudaMemGetInfo(&freeMem, &totalMem);
        if (infoErr != cudaSuccess) {
          DSP_DIAG(MEMORY,
                   "ALLOCATE_FAILOVER_CANDIDATE_SKIP: device=%d reason=cudaMemGetInfo-failed error=%d message=%s",
                   d, (int)infoErr, cudaGetErrorString(infoErr));
          cudaGetLastError();
          return false;
        }
        // Admission (10% margin + failover floor) is admitFailoverCandidate().
        return true;
      });
  cudaSetDevice(prevDev);

  // Sort: peer devices first (faster access), then by free memory descending
  sortFailoverCandidates(candidates);
  logFailoverCandidates(kWho, failoverReason, currentDeviceId, deviceCount, candidates, size,
                        "non-peer/managed");

  // MEMORY PRESSURE EVENT: Build and report to callback
  MemoryPressureEvent event = makeMemoryPressureEvent(currentDeviceId, size, currentFreeMem, candidates);

  // Store the event and set flag
  {
    std::lock_guard<std::mutex> lock(pressureEventMutex_);
    lastPressureEvent_ = event;
    memoryPressureDetected_.store(true);
  }

  // Call registered callback if any
  bool allowAllocation = true;
  {
    std::lock_guard<std::mutex> lock(callbackMutex_);
    if (memoryPressureCallback_) {
      allowAllocation = memoryPressureCallback_(event);
      if (!allowAllocation) {
        sd_debug("CudaMemoryPool::allocateFailover: Callback rejected allocation on device %d\n", currentDeviceId);
        cudaSetDevice(prevDev);
        return nullptr;
      }
    }
  }

  for (const auto& candidate : candidates) {
    int d = candidate.id;
    bool isPeer = candidate.isPeer;
    sd_debug("CudaMemoryPool::allocateFailover: Trying device %d (%s, free: %zu MB) for %zu bytes\n",
              d, isPeer ? "peer" : "non-peer/managed", candidate.freeMem / (1024*1024), size);
    cudaError_t setDeviceErr = cudaSetDevice(d);
    if (setDeviceErr != cudaSuccess) {
      cudaGetLastError();
      continue;
    }

    if (isPeer) {
      // Peer device: allocate from the async pool. cudaMallocAsync uses device d's
      // default memory pool even when our wrapper pool isn't explicitly initialized
      // for d, so no raw cudaMalloc fallback is needed. If it fails, fall through to
      // the next device.
      void* ptr = nullptr;
      cudaError_t err = streamOrderedMalloc(&ptr, size, nullptr);
      if (err == cudaSuccess && ptr != nullptr) {
        sd_debug("CudaMemoryPool::allocateFailover: Succeeded via pool on peer device %d for %zu bytes\n", d, size);
        if (actualDeviceId) *actualDeviceId = d;
        logFailoverChosenPeerDevice(kWho, failoverReason, currentDeviceId, d, size, candidate.freeMem);
        recordDiagnosticPoolAllocation(ptr, size, d, "allocate-failover-peer");
        cudaSetDevice(prevDev);
        return ptr;
      }
      DSP_DIAG(MEMORY,
               "ALLOCATE_FAILOVER_CANDIDATE_FAILED: device=%d kind=peer-device error=%d message=%s bytes=%zu",
               d, (int)err, cudaGetErrorString(err), size);
      cudaGetLastError();
    } else {
      // Non-peer device: use cudaMallocManaged for transparent UVA access.
      // Without P2P/NVLink, currentDeviceId's kernels cannot read device d's
      // memory directly, and migrating pages INTO currentDeviceId cannot work
      // either — this path only runs when currentDeviceId is FULL, so a
      // demand-paging fault has no evictable frames to migrate into (the
      // device is packed with unevictable cudaMallocAsync pool memory). The
      // driver then fails the fault and kills the context with error 700
      // (the bge [32x512] warmup OOM cascade, task #57 / WS-O3).
      // The only residency BOTH devices can stably use is HOST: pin pages
      // there (preferred location CPU) and pre-establish the GPU mapping
      // (SetAccessedBy), so consumer kernels do PCIe reads with NO page
      // faults — pinned-host semantics with managed bookkeeping.
      void* ptr = nullptr;
      cudaError_t err = cudaMallocManaged(&ptr, size, cudaMemAttachGlobal);
      if (err == cudaSuccess && ptr != nullptr) {
        cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId);
        // Map the host-resident pages into both GPUs' page tables up front so
        // access never takes a fault-and-migrate path.
        cudaMemAdvise(ptr, size, cudaMemAdviseSetAccessedBy, currentDeviceId);
        cudaMemAdvise(ptr, size, cudaMemAdviseSetAccessedBy, d);
        // Populate host residency ordered on the CONSUMER stream. A
        // default-stream prefetch gives the consuming kernels (DSP/LC exec
        // stream) no ordering against population — the kernel races the
        // residency setup. Enqueue-order on the consumer stream is sufficient
        // (consumers on that stream run strictly after it); NO host sync here
        // (WS-N mandate). Only an ENQUEUE failure is checked — a bad stream /
        // bad range surfaces synchronously from the async call itself.
        cudaError_t prefetchErr = cudaMemPrefetchAsync(ptr, size, cudaCpuDeviceId, consumerStream);
        if (prefetchErr != cudaSuccess) {
          cudaGetLastError();
          sd_printf("CudaMemoryPool::allocateFailover: prefetch enqueue failed on managed "
                    "fallback (host-resident, for device %d): %s — freeing and trying next candidate\n",
                    currentDeviceId, cudaGetErrorString(prefetchErr));
          cudaFree(ptr);  // fresh allocation, never handed out — no consumers to order against
          continue;
        }
        sd_debug("CudaMemoryPool::allocateFailover: Succeeded via cudaMallocManaged "
                  "(host-resident, mapped for device %d) for %zu bytes\n",
                  currentDeviceId, size);
        registerDirectAllocation(ptr, size);
        if (actualDeviceId) *actualDeviceId = currentDeviceId;
        logFailoverChosenHostResident(kWho, failoverReason, "managed-host-resident", currentDeviceId, d,
                                      currentDeviceId, size, candidate.freeMem);
        cudaSetDevice(prevDev);
        return ptr;
      }
      DSP_DIAG(MEMORY,
               "ALLOCATE_FAILOVER_CANDIDATE_FAILED: device=%d kind=managed-host-resident error=%d message=%s bytes=%zu",
               d, (int)err, cudaGetErrorString(err), size);
      cudaGetLastError();
    }
  }
  cudaSetDevice(prevDev);

  // Step 3: Fall back to pinned host memory
  // WARNING: Pinned host memory is accessible from GPU via UVA but at PCIe bandwidth.
  // actualDeviceId is set to currentDeviceId because CUDA operations from that device
  // can still access pinned host memory. The hostAllocations_ map tracks these pointers
  // and sizes for correct deallocation via cudaFreeHost.

  // Check pinned host memory budget before allocating
  size_t limit = pinnedHostBytesLimit_.load();
  size_t currentUsage = pinnedHostBytesUsed_.load();

  // Also check host-side memory (MemoryCounter HOST group + pinned fallback) —
  // checkHostFallbackLimits() prints the limit / WARNING line.
  size_t hostGroupUsed = 0;
  const HostFallbackVerdict hostVerdict =
      checkHostFallbackLimits(kWho, currentDeviceId, size, currentUsage, limit, &hostGroupUsed);
  if (hostVerdict == HostFallbackVerdict::HOST_LIMIT_EXCEEDED) {
    THROW_EXCEPTION("CUDA out of memory: all GPU devices exhausted and total host memory "
                    "(primary buffers + pinned fallback) would exceed host memory limit. "
                    "Set SD_MAX_PRIMARY_BYTES to increase the host limit.");
  }
  if (hostVerdict == HostFallbackVerdict::PINNED_LIMIT_EXCEEDED) {
    THROW_EXCEPTION("CUDA out of memory: all GPU devices exhausted and pinned host memory limit exceeded. "
                    "Set SD_CUDA_PINNED_HOST_LIMIT (in MB) to increase the limit.");
  }
  cudaGetLastError();  // clear error state
  void* ptr = nullptr;
  cudaError_t err = cudaMallocHost(&ptr, size);
  if (err == cudaSuccess && ptr != nullptr) {
    {
      std::lock_guard<std::mutex> lock(fallbackAllocMutex_);
      hostAllocations_[ptr] = size;
    }
    pinnedHostBytesUsed_.fetch_add(size);
    sd_debug("CudaMemoryPool::allocateFailover: Pinned host fallback succeeded for %zu bytes (ptr=%p, total pinned: %zu)\n", size, ptr, pinnedHostBytesUsed_.load());
    if (actualDeviceId) *actualDeviceId = currentDeviceId;
    logFailoverChosenPinnedHost(kWho, failoverReason, currentDeviceId, size,
                                pinnedHostBytesUsed_.load(), hostGroupUsed);
    return ptr;
  }

  DSP_DIAG(MEMORY,
           "ALLOCATE_FAILOVER_FAILED: reason=%s currentDevice=%d requestedBytes=%zu cudaHostAllocError=%d message=%s",
           failoverReason, currentDeviceId, size, (int)err, cudaGetErrorString(err));
  sd_debug("CudaMemoryPool::allocateFailover: All allocation attempts failed for %zu bytes\n", size, "");
  return nullptr;
}

void CudaMemoryPool::free(void* ptr, int deviceId, cudaStream_t stream) {
  if (ptr == nullptr) {
    return;
  }

  // After releaseAll() (called from ~CudaMemoryPool during shutdown), all internal
  // maps are cleared. Any free() call at this point would walk freed map nodes →
  // SIGSEGV. This happens when GC finalizer threads race with C++ static destruction.
  // The OS reclaims all GPU memory when the process exits, so skipping is safe.
  if (released_.load(std::memory_order_acquire)) {
    return;
  }

  // Check if this pointer falls within an active capture workspace.
  // Capture workspaces are single cudaMalloc blocks used as bump allocators during
  // CUDA graph capture. Interior pointers (sub-allocations) cannot be freed individually —
  // cudaFreeAsync on them returns "invalid argument", and the cudaFree fallback
  // corrupts the CUDA context. The workspace block is freed as a whole when the
  // replay handle is destroyed or releaseGpuIntermediates() is called.
  // This guard catches frees AFTER capture ends (when tl_graphExecutionActive is false).
  if (isInCaptureWorkspace(ptr)) {
    return;  // No-op — managed by workspace lifecycle
  }

  // Capture-constant arena interior pointer: a process-lifetime shape/TAD constant
  // bump-allocated by allocateFromCaptureArena(). It is never freed individually —
  // the whole arena is released as a block in releaseAll(). A cudaFree(Async) on an
  // arena-interior pointer would return "invalid argument" and leak/corrupt.
  if (isInCaptureArena(ptr)) {
    return;  // No-op — arena freed as a block at releaseAll()
  }

  // Record retirement BEFORE the capture/host/direct-allocation early returns.
  // A graph pin protects every allocation kind, not just async-pool memory.
  {
    std::lock_guard<std::mutex> lock(graphBakedMutex_);
    auto it = graphBakedPins_.find(ptr);
    if (it != graphBakedPins_.end()) {
      it->second.freeRequested = true;
      DSP_DIAG(MEMORY, "GRAPH_PIN defer-free ptr=%p dev=%d refCount=%d freeRequested=1",
               ptr, deviceId, it->second.refCount);
      return;
    }
  }

  // During CUDA graph capture, skip ALL frees to avoid recording MemFree graph nodes.
  // Workspace addresses: managed by the workspace buffer lifecycle (bump allocator).
  // Non-workspace (graph-external) addresses: cudaFreeAsync records a MemFree graph node
  // for memory allocated OUTSIDE the capture. On cudaGraphLaunch, the MemFree node
  // references a stale/invalid address → SIGSEGV. DataBuffer::deleteSpecial() is the
  // primary guard (returns early during capture for non-workspace memory), but this
  // serves as defense-in-depth for any code path that bypasses DataBuffer.
  if (tl_graphExecutionActive && tl_captureWorkspace != nullptr) {
    char* wsStart = static_cast<char*>(tl_captureWorkspace);
    char* wsEnd = wsStart + tl_captureWorkspaceSize;
    char* p = static_cast<char*>(ptr);
    if (p >= wsStart && p < wsEnd) {
      return;  // Within workspace — no-op (managed by workspace lifecycle)
    }
    // Non-workspace memory during capture — also skip to prevent MemFree graph nodes
    return;
  }

  // Check host allocations with exception handling.
  // Two checks: (1) exact match for base pointers, (2) range check for interior
  // pointers (views/sub-allocations into a pinned host block). Interior pointers
  // cannot be freed individually — only the base allocation can be cudaFreeHost'd.
  try {
    std::lock_guard<std::mutex> lock(fallbackAllocMutex_);
    auto hostIt = hostAllocations_.find(ptr);
    if (hostIt != hostAllocations_.end()) {
      size_t freedSize = hostIt->second;
      hostAllocations_.erase(hostIt);
      pinnedHostBytesUsed_.fetch_sub(freedSize);

      if (sd::Environment::getInstance().isDebug() || sd::Environment::getInstance().isVerbose()) {
        sd_printf("CudaMemoryPool::free: Freed pinned host memory %p (%zu bytes)\n", ptr, freedSize);
      }

      // cudaFreeHost is synchronous and stream-oblivious — same in-flight-consumer
      // hazard as the direct-allocation cudaFree (task #57): a pinned-host failover
      // buffer read by a still-running kernel must not be unmapped under it.
      // NO host sync (WS-N mandate): event-deferred, reaped when the consumer
      // stream's work at free time has provably completed.
      deferDirectFree(ptr, freedSize, /*deviceId=*/-1, /*isHostAlloc=*/true,
                      resolveNullStream(resolveCaptureStream(stream)));
      return;
    }

    // Range check: if ptr is an interior pointer into any pinned host block,
    // skip the free. This happens when NDArray views (subarray, reshape) create
    // DataBuffers that point into the middle of a pinned host allocation.
    // cudaFreeAsync on such pointers returns "invalid argument" and the memory
    // leaks. By detecting them here, we avoid the failed cudaFreeAsync entirely.
    char* p = static_cast<char*>(ptr);
    for (const auto& entry : hostAllocations_) {
      char* base = static_cast<char*>(entry.first);
      size_t sz = entry.second;
      if (p > base && p < base + sz) {
        // Interior pointer — no-op. The base allocation will be freed when
        // the parent DataBuffer is destroyed.
        return;
      }
    }
  } catch (...) {
    safeSetErrorContext(1, "CudaMemoryPool::free: accessing host allocations failed with an unknown exception");
    // DO NOT call cudaFreeHost(ptr) here — if the map lookup threw, we don't know
    // whether ptr is pinned (cudaMallocHost) or GPU (cudaMallocAsync) or regular heap (malloc).
    // Calling cudaFreeHost on a malloc'd pointer would munmap the pages, corrupting the
    // glibc heap and causing SIGSEGV on the next malloc/free. Just log and fall through
    // to the GPU free path below, which handles non-pinned pointers correctly.
    sd_printf("CudaMemoryPool::free: WARNING - Exception accessing hostAllocations_ for ptr=%p. "
              "Treating as GPU memory (NOT calling cudaFreeHost).\n", ptr);
  }

  // Check if CUDA context is still alive before calling any CUDA APIs.
  // During JVM shutdown, the CUDA runtime may destroy the context before GC
  // finalizes remaining DataBuffers. Any CUDA call on a destroyed context
  // causes SIGSEGV (the VM Thread has no CUDA context).
  int savedDev = -1;
  cudaError_t contextCheck = cudaGetDevice(&savedDev);
  if (contextCheck != cudaSuccess) {
    // Context is destroyed — skip cleanup. The OS reclaims all GPU memory
    // when the process exits; attempting cudaFree/cudaFreeAsync here would crash.
    cudaGetLastError();  // clear the sticky error
    return;
  }

  // Ensure we're on the correct device for the free. cudaFreeAsync with a stream
  // from a different device than the allocation can fail silently for non-P2P GPUs.
  // This mirrors the save/restore pattern in allocate().
  bool needDeviceRestore = (deviceId >= 0 && savedDev != deviceId);
  if (needDeviceRestore) {
    cudaError_t setDevErr = cudaSetDevice(deviceId);
    if (setDevErr != cudaSuccess) {
      cudaGetLastError();
      return;
    }
  }

  // Resolve nullptr streams only AFTER switching to the allocation device.
  // Otherwise LaunchContext/defaultContext can hand us a stream handle from the
  // caller's device, and cudaFreeAsync would run on a foreign stream/device pair.
  cudaStream_t freeStream = resolveCaptureStream(stream);
  freeStream = resolveNullStream(freeStream);

  // CROSS-DEVICE PLACEMENT (mirror of allocate): cudaFreeAsync must run on a stream that
  // belongs to the buffer's device. The resolved freeStream can be bound to the plan's
  // primary device; freeing a secondary-device buffer on it fails silently / leaks. We are on
  // deviceId here (cudaSetDevice above), so use its per-thread stream. deviceId <= 0 (primary
  // or unknown) keeps the resolved stream so the single-GPU path is untouched.
#if !defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  // Mirror of allocate: free on the resolved stream when it belongs to deviceId;
  // per-thread only for a genuinely foreign stream.
  if (freeStream != cudaStreamPerThread) {
    int resolvedDev = -1;
    if (cudaStreamGetDevice(freeStream, &resolvedDev) != cudaSuccess) {
      cudaGetLastError();
      resolvedDev = -1;
    }
    if (resolvedDev != deviceId) freeStream = cudaStreamPerThread;
  }
#endif
  DSP_DIAG(STREAM_SYNC,
           "STREAM_ROUTE site=pool.free dev=%d resolved=%p final=%p",
           deviceId, (void*)resolveNullStream(resolveCaptureStream(stream)), (void*)freeStream);

  // Persistent capture-safe allocations from allocateDirect() are pool memory
  // (cudaMallocAsync) bound to a dedicated non-capturing allocation stream. Free
  // them with cudaFreeAsync on THAT stream so the alloc/free ordering stays on the
  // same stream and no graph mem-node is recorded. Checked before the direct/cudaFree
  // path below.
  {
    std::lock_guard<std::mutex> lock(directAllocMutex_);
    auto asyncIt = directAsyncAllocations_.find(ptr);
    if (asyncIt != directAsyncAllocations_.end()) {
      int dev = asyncIt->second.deviceId;
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
      cudaStream_t s = freeStream;
#else
      cudaStream_t s = (dev >= 0 && dev < MAX_DEVICES) ? directAllocStreams_[dev] : nullptr;
      // The caller ordered freeStream after the buffer's last use; the free itself runs on the
      // dedicated allocation stream, so carry that ordering across (GPU-side event wait, no host
      // block). A capturing freeStream cannot be waited on from outside the capture: keep the
      // allocation tracked (releaseAll() frees it) instead of freeing it under in-flight work.
      if (s != freeStream) {
        cudaStreamCaptureStatus freeCapture = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(freeStream, &freeCapture) != cudaSuccess) {
          cudaGetLastError();
          freeCapture = cudaStreamCaptureStatusNone;
        }
        cudaError_t orderErr = freeCapture != cudaStreamCaptureStatusNone ? cudaErrorStreamCaptureUnsupported
                                                                         : orderStreamAfter(freeStream, s);
        if (orderErr != cudaSuccess) {
          if (orderErr != cudaErrorStreamCaptureUnsupported) cudaGetLastError();
          if (sd::Environment::getInstance().isDebug()) {
            sd_printf("CudaMemoryPool::free: allocateDirect ptr=%p dev=%d kept until releaseAll: %s\n", ptr, dev,
                      orderErr == cudaErrorStreamCaptureUnsupported ? "free stream is capturing"
                                                                    : cudaGetErrorString(orderErr));
          }
          if (needDeviceRestore) cudaSetDevice(savedDev);
          return;
        }
      }
#endif
      directAsyncAllocations_.erase(asyncIt);
      cudaError_t err = streamOrderedFree(ptr, s);
      if (err == cudaSuccess) {
        eraseDiagnosticPoolAllocation(ptr);
#if !defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
        // Direct async allocations use their dedicated allocation stream. Track
        // that stream exactly like ordinary pool frees so trimPool() and
        // trimPoolOnStream() synchronize the deferred free before reclaiming it.
        int trackDevice = (dev >= 0 && dev < MAX_DEVICES) ? dev : 0;
        std::lock_guard<std::mutex> dirtyLock(dirtyStreamsMutex_[trackDevice]);
        dirtyFreeStreams_[trackDevice].insert(s);
#endif
      } else {
        // Clear and leak rather than risk a context-corrupting cudaFree on pool memory.
        cudaGetLastError();
        if (sd::Environment::getInstance().isDebug()) {
          sd_printf("CudaMemoryPool::free: cudaFreeAsync failed for allocateDirect ptr=%p dev=%d: %s (leaked)\n",
                    ptr, dev, streamOrderedErrorString(err));
        }
      }
      if (needDeviceRestore) cudaSetDevice(savedDev);
      return;
    }
  }

  // Check if this is a direct (cudaMalloc/cudaMallocManaged) allocation — these
  // MUST use cudaFree, NOT cudaFreeAsync. Direct allocations are weight buffers
  // migrated out of the async pool, and OOM-failover fallbacks (managed/host-
  // resident) from allocateFailover. Using cudaFreeAsync on a cudaMalloc pointer
  // returns "invalid argument" and leaks the memory.
  {
    bool isDirect = false;
    size_t freedSize = 0;
    {
      std::lock_guard<std::mutex> lock(directAllocMutex_);
      auto directIt = directAllocations_.find(ptr);
      if (directIt != directAllocations_.end()) {
        isDirect = true;
        freedSize = directIt->second;
        directAllocations_.erase(directIt);
      }
    }
    if (isDirect) {
      // cudaFree is SYNCHRONOUS and ignores stream ordering: freeing a managed
      // failover buffer unmaps its UVM range IMMEDIATELY, even while an enqueued
      // kernel that reads it is still in flight (async cuBLAS GEMMs inside
      // dot_product_attention_v2 deliberately don't sync). Pool buffers survive
      // this dtor-after-enqueue pattern because cudaFreeAsync is stream-ordered
      // behind the consumer — direct allocations got no such protection, so the
      // first OOM-failover temp consumed by an async GEMM died with a driver-
      // level fault: error 700 poisoned the context (bge [32x512] warmup OOM
      // cascade, task #57). NO host sync here (WS-N mandate): defer the free
      // behind an event recorded on the consumer stream; it is reaped by
      // drainDeferredDirectFrees() once cudaEventQuery reports completion.
      deferDirectFree(ptr, freedSize, deviceId, /*isHostAlloc=*/false, freeStream);
      if (needDeviceRestore) cudaSetDevice(savedDev);
      return;
    }
  }

  // Allocation provenance survives changes to the pool-enabled setting.
  bool streamOrderedAllocation;
  {
    std::lock_guard<std::mutex> lock(allocationReadinessMutex);
    streamOrderedAllocation = allocationReadiness.count(reinterpret_cast<uintptr_t>(ptr)) != 0;
  }
  // Device memory: preserve async lifetime and retire its readiness generation.
  if ((enabled_.load() && supported_) || streamOrderedAllocation) {
    // CAPTURE-SAFE DEFER: if a CUDA graph capture is ACTIVELY in progress on freeStream,
    // issuing cudaFreeAsync now corrupts it. For a capture-time (workspace-interior) buffer
    // the call fails "invalid argument", and any cudaFreeAsync that references a pointer not
    // owned by this capture's mempool poisons the capture — so the subsequent
    // cudaStreamEndCapture fails ("operation failed due to a previous error during capture")
    // and the segment reports KERNEL_FAILURE (status=50). The tl_captureWorkspace skip above
    // misses the window after unregisterCaptureWorkspace() while the capture is still open, so
    // detect the live capture state directly here (cudaStreamIsCapturing is a pure query — no
    // sync, capture-safe). The buffer is owned by the capture workspace and released as a unit
    // after the capture completes, so deferring its individual free is correct and mirrors the
    // tl_captureWorkspace skip above.
    cudaStreamCaptureStatus capStatus = cudaStreamCaptureStatusNone;
    cudaError_t capErr = cudaStreamIsCapturing(freeStream, &capStatus);
    if (capErr == cudaSuccess && capStatus != cudaStreamCaptureStatusNone) {
      if (sd::Environment::getInstance().isDebug()) {
        sd_printf("CudaMemoryPool::free: DEFER ptr=%p dev=%d stream=%p — CUDA capture active "
                  "(status=%d); individual free owned by capture workspace, released after capture\n",
                  ptr, deviceId, (void*)freeStream, (int)capStatus);
      }
      if (needDeviceRestore) cudaSetDevice(savedDev);
      return;
    }
    if (capErr != cudaSuccess) cudaGetLastError();  // clear benign capture-query error
    cudaError_t err = streamOrderedFree(ptr, freeStream);
    if (err == cudaSuccess) {
      eraseDiagnosticPoolAllocation(ptr);
#if !defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
      // NVIDIA trimming historically synchronizes only streams with pending frees.
      int trackDevice = (deviceId >= 0 && deviceId < MAX_DEVICES) ? deviceId : 0;
      {
        std::lock_guard<std::mutex> lock(dirtyStreamsMutex_[trackDevice]);
        dirtyFreeStreams_[trackDevice].insert(freeStream);  // nullptr (stream 0) is valid
      }
#endif
      if (needDeviceRestore) cudaSetDevice(savedDev);
      return;
    }
    // Log failed cudaFreeAsync for debugging — this path means memory is LEAKED.
    //  Do NOT call cudaFree() as fallback. cudaFreeAsync failures typically
    // mean the pointer was allocated by cudaMallocAsync on a different stream or during
    // graph capture. Calling cudaFree() on such a pointer corrupts the CUDA context
    // permanently (error 700 "illegal memory access" on all subsequent CUDA calls).
    // Leaking the memory is vastly preferable to corrupting the entire GPU context.
    static int cudaFreeAsyncFailCount = 0;
    if (cudaFreeAsyncFailCount < 10) {
      sd_printf("CudaMemoryPool::free: cudaFreeAsync FAILED for ptr=%p dev=%d stream=%p: %s (LEAKED, no cudaFree fallback)\n",
                ptr, deviceId, (void*)freeStream, streamOrderedErrorString(err));
      // Check if this is an interior pointer within a pinned host allocation
      {
        std::lock_guard<std::mutex> lock2(fallbackAllocMutex_);
        char* p = static_cast<char*>(ptr);
        for (const auto& entry : hostAllocations_) {
          char* base = static_cast<char*>(entry.first);
          size_t sz = entry.second;
          if (p >= base && p < base + sz) {
            sd_printf("CudaMemoryPool::free: ptr=%p is INTERIOR POINTER into pinned host block base=%p size=%zu (offset=%lld). "
                      "This DataBuffer is a sub-allocation that was never independently tracked.\n",
                      ptr, (void*)base, sz, (long long)(p - base));
            break;
          }
        }
      }
      cudaFreeAsyncFailCount++;
      if (cudaFreeAsyncFailCount == 10) {
        sd_printf("CudaMemoryPool::free: suppressing further cudaFreeAsync failure messages\n", "");
      }
    }
    cudaGetLastError();  // clear error
    if (needDeviceRestore) cudaSetDevice(savedDev);
    return;
  }
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  // Preserve stream ordering even if the pool was disabled after allocation.
  streamOrderedFree(ptr, freeStream);
#else
  // This path is only reached for tracked synchronous NVIDIA allocations.
  cudaFree(ptr);
#endif
  if (needDeviceRestore) cudaSetDevice(savedDev);
}

void CudaMemoryPool::removeDirtyStream(int deviceId, cudaStream_t stream) {
  if (deviceId >= 0 && deviceId < MAX_DEVICES) {
    std::lock_guard<std::mutex> lock(dirtyStreamsMutex_[deviceId]);
    dirtyFreeStreams_[deviceId].erase(stream);
  }
}

// ─── Pinned Host Memory Management ─────────────────────────────────────

void* CudaMemoryPool::allocatePinnedHost(size_t size) {
  if (released_.load(std::memory_order_acquire)) {
    return nullptr;
  }
  // Enforce limit if set
  size_t limit = pinnedHostBytesLimit_.load();
  size_t currentUsage = pinnedHostBytesUsed_.load();
  if (limit > 0 && currentUsage + size > limit) {
    // Check if we can free some old allocations first (LRU not implemented — just reject)
    return nullptr;
  }

  void* ptr = nullptr;
  cudaError_t err = cudaMallocHost(&ptr, size);
  if (err != cudaSuccess || ptr == nullptr) {
    return nullptr;
  }

  // Track this allocation
  std::lock_guard<std::mutex> lock(fallbackAllocMutex_);
  hostAllocations_[ptr] = size;
  pinnedHostBytesUsed_.fetch_add(size);
  return ptr;
}

bool CudaMemoryPool::freePinnedHost(void* ptr) {
  if (ptr == nullptr) return true;

  std::lock_guard<std::mutex> lock(fallbackAllocMutex_);
  auto it = hostAllocations_.find(ptr);
  if (it != hostAllocations_.end()) {
    size_t freedSize = it->second;
    // Lifecycle log: pinned blocks can be BAKED as H2D sources inside captured
    // CUDA graphs (Triton arg tables). Freeing one while such a graph is live
    // kills the driver's host registration — the next cudaGraphLaunch of that
    // graph SIGSEGVs host-side. This line + the NODE[] srcHost dump pointer-match
    // the killer to the victim.
    DSP_DIAG(EXECUTE, "CudaMemoryPool::freePinnedHost ptr=%p bytes=%zu", ptr, freedSize);
    hostAllocations_.erase(it);
    pinnedHostBytesUsed_.fetch_sub(freedSize);
    cudaFreeHost(ptr);
    return true;
  }

  // Not tracked — fall back to direct cudaFreeHost.
  // This handles pointers from raw cudaMallocHost calls in legacy code.
  cudaFreeHost(ptr);
  return false;
}

bool CudaMemoryPool::relinquishPinnedHost(void* ptr) {
  if (ptr == nullptr) return false;
  std::lock_guard<std::mutex> lock(fallbackAllocMutex_);
  auto it = hostAllocations_.find(ptr);
  if (it == hostAllocations_.end()) return false;
  // Ownership handed to an external holder (e.g. a CUDA graph replay handle's
  // capturedHostPtrs, which cudaFreeHost's at handle death). Drop bookkeeping
  // WITHOUT freeing so a later freePinnedHost of this ptr is a no-op instead of
  // a double free.
  DSP_DIAG(EXECUTE, "CudaMemoryPool::relinquishPinnedHost ptr=%p bytes=%zu (ownership -> external)",
           ptr, it->second);
  pinnedHostBytesUsed_.fetch_sub(it->second);
  hostAllocations_.erase(it);
  return true;
}

bool CudaMemoryPool::isPinnedHostAllocation(void* ptr) const {
  if (ptr == nullptr) return false;
  std::lock_guard<std::mutex> lock(fallbackAllocMutex_);
  return hostAllocations_.count(ptr) > 0;
}

void CudaMemoryPool::getStats(int deviceId, size_t& usedBytes, size_t& reservedBytes) {
  usedBytes = 0;
  reservedBytes = 0;

  if (!supported_ || !poolInitialized_[deviceId]) {
    return;
  }

#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  zluda_hip::getDefaultPoolStats(deviceId, &usedBytes, &reservedBytes);
#else
  cudaMemPoolGetAttribute(pools_[deviceId], cudaMemPoolAttrUsedMemCurrent, &usedBytes);
  cudaMemPoolGetAttribute(pools_[deviceId], cudaMemPoolAttrReservedMemCurrent, &reservedBytes);
#endif
}

void CudaMemoryPool::trimPool(int deviceId) {
  if (!supported_ || deviceId < 0 || deviceId >= MAX_DEVICES || !poolInitialized_[deviceId]) {
    return;
  }

  int prevDevice = 0;
  cudaError_t getDevErr = cudaGetDevice(&prevDevice);
  if (getDevErr != cudaSuccess) {
    cudaGetLastError();
    return;
  }
  if (prevDevice != deviceId) {
    cudaError_t setDevErr = cudaSetDevice(deviceId);
    if (setDevErr != cudaSuccess) {
      cudaGetLastError();
      return;
    }
  }

#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  size_t preUsed = 0, preReserved = 0;
  getStats(deviceId, preUsed, preReserved);
  zluda_hip::trimDefaultPool(deviceId, 0);
  size_t postUsed = 0, postReserved = 0;
  getStats(deviceId, postUsed, postReserved);
  if (sd::Environment::getInstance().isDebug() || sd::Environment::getInstance().isVerbose()) {
    sd_printf("CudaMemoryPool::trimPool ROCm dev=%d: used=%zuMB->%zuMB reserved=%zuMB->%zuMB\n",
              deviceId, preUsed >> 20, postUsed >> 20, preReserved >> 20, postReserved >> 20);
  }
  if (prevDevice != deviceId) cudaSetDevice(prevDevice);
#else

  // Sync only the streams that have had cudaFreeAsync issued on them.
  // free() records each stream into dirtyFreeStreams_[deviceId].
  // We drain that set here so only streams with pending frees are synced,
  // leaving unrelated compute work on other streams unblocked.
  {
    std::vector<cudaStream_t> streamsToSync;
    {
      std::lock_guard<std::mutex> lock(dirtyStreamsMutex_[deviceId]);
      streamsToSync.assign(dirtyFreeStreams_[deviceId].begin(),
                           dirtyFreeStreams_[deviceId].end());
      dirtyFreeStreams_[deviceId].clear();
    }
    for (auto s : streamsToSync) {
      cudaError_t err = cudaStreamSynchronize(s);
      if (err != cudaSuccess) {
        cudaGetLastError();  // clear error
      }
    }
  }
  // Log pool state before trim when verbose/debug
  size_t preUsed = 0, preReserved = 0;
  cudaMemPoolGetAttribute(pools_[deviceId], cudaMemPoolAttrUsedMemCurrent, &preUsed);
  cudaMemPoolGetAttribute(pools_[deviceId], cudaMemPoolAttrReservedMemCurrent, &preReserved);

  cudaError_t trimErr = cudaMemPoolTrimTo(pools_[deviceId], 0);
  if (trimErr != cudaSuccess) {
    // Clear the sticky error so callers (e.g. cudaStreamCreate) don't pick it up.
    cudaGetLastError();
  }

  size_t postUsed = 0, postReserved = 0;
  cudaMemPoolGetAttribute(pools_[deviceId], cudaMemPoolAttrUsedMemCurrent, &postUsed);
  cudaMemPoolGetAttribute(pools_[deviceId], cudaMemPoolAttrReservedMemCurrent, &postReserved);

  if (sd::Environment::getInstance().isDebug() || sd::Environment::getInstance().isVerbose()) {
    if (preReserved > 0 || preUsed > 0) {
      sd_printf("CudaMemoryPool::trimPool dev=%d: BEFORE used=%zuMB reserved=%zuMB AFTER used=%zuMB reserved=%zuMB freed=%zuMB\n",
                deviceId, preUsed/(1024*1024), preReserved/(1024*1024),
                postUsed/(1024*1024), postReserved/(1024*1024),
                (preReserved > postReserved ? preReserved - postReserved : 0)/(1024*1024));
    }
  }

  reportDiagnosticPoolAllocations(deviceId);

  if (prevDevice != deviceId) {
    cudaSetDevice(prevDevice);
  }
#endif
}

void CudaMemoryPool::trimPoolOnStream(int deviceId, cudaStream_t stream) {
  if (!supported_ || deviceId < 0 || deviceId >= MAX_DEVICES || !poolInitialized_[deviceId]) {
    return;
  }

  int prevDevice = 0;
  cudaError_t getDevErr = cudaGetDevice(&prevDevice);
  if (getDevErr != cudaSuccess) {
    cudaGetLastError();
    return;
  }

  if (prevDevice != deviceId) {
    cudaError_t setDevErr = cudaSetDevice(deviceId);
    if (setDevErr != cudaSuccess) {
      cudaGetLastError();
      return;
    }
  }

#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  // Keep the ROCm pool maintenance path available for SDK diagnostics. ZLUDA
  // device allocations themselves use the CUDA ABI above, so no HIP-native
  // allocation is handed to a later kernel launch.
  size_t preUsed = 0, preReserved = 0;
  getStats(deviceId, preUsed, preReserved);
  zluda_hip::trimDefaultPool(deviceId, 0);
  size_t postUsed = 0, postReserved = 0;
  getStats(deviceId, postUsed, postReserved);
  DSP_DIAG(MEMORY,
           "trimPoolOnStream ROCm(dev=%d stream=%p): used=%zuMB->%zuMB reserved=%zuMB->%zuMB",
           deviceId, reinterpret_cast<void*>(stream), preUsed >> 20, postUsed >> 20,
           preReserved >> 20, postReserved >> 20);
  if (prevDevice != deviceId) cudaSetDevice(prevDevice);
#else

  // Diagnostic: pool state BEFORE trim
  size_t preUsed = 0, preReserved = 0;
  if (DSP_DIAG_ENABLED(MEMORY)) {
    cudaMemPoolGetAttribute(pools_[deviceId], cudaMemPoolAttrUsedMemCurrent, &preUsed);
    cudaMemPoolGetAttribute(pools_[deviceId], cudaMemPoolAttrReservedMemCurrent, &preReserved);
  }

  // Sync the provided stream first (caller expects this stream's work to complete).
  if (stream != nullptr) {
    cudaError_t err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
      cudaGetLastError();  // clear error from stale/destroyed stream
    }
  }

  //  Also drain ALL dirty streams tracked by free(). Without this,
  // cudaFreeAsync calls from previous execution streams (which change each chunk
  // when ContextBuffers reinitializes) remain unsynced. The pool can't reuse their
  // memory for new allocations on stream 0, causing OOM despite having enough total
  // memory. This matches trimPool()'s behavior but is called more frequently
  // (every periodic flush vs only on allocation failure).
  int numDirtySynced = 0;
  {
    std::vector<cudaStream_t> streamsToSync;
    {
      std::lock_guard<std::mutex> lock(dirtyStreamsMutex_[deviceId]);
      streamsToSync.assign(dirtyFreeStreams_[deviceId].begin(),
                           dirtyFreeStreams_[deviceId].end());
      dirtyFreeStreams_[deviceId].clear();
    }
    for (auto s : streamsToSync) {
      // Only skip if the stream was actually synced above (non-null).
      // When stream==nullptr, the initial sync block is skipped, so we must
      // still sync nullptr entries here (default stream frees from destructors).
      if (s == stream && stream != nullptr) continue;
      cudaError_t err = cudaStreamSynchronize(s);
      if (err != cudaSuccess) {
        cudaGetLastError();  // clear error from stale/destroyed stream
      }
      numDirtySynced++;
    }
  }

  // Diagnostic: pool state AFTER sync, BEFORE trim
  size_t postSyncUsed = 0, postSyncReserved = 0;
  if (DSP_DIAG_ENABLED(MEMORY)) {
    cudaMemPoolGetAttribute(pools_[deviceId], cudaMemPoolAttrUsedMemCurrent, &postSyncUsed);
    cudaMemPoolGetAttribute(pools_[deviceId], cudaMemPoolAttrReservedMemCurrent, &postSyncReserved);
  }

  // Trim to release unused reserved memory back to the device
  cudaError_t trimErr = cudaMemPoolTrimTo(pools_[deviceId], 0);
  if (trimErr != cudaSuccess) {
    cudaGetLastError();  // clear sticky error
  }

  // Diagnostic: pool state AFTER trim
  size_t postTrimUsed = 0, postTrimReserved = 0;
  if (DSP_DIAG_ENABLED(MEMORY)) {
    cudaMemPoolGetAttribute(pools_[deviceId], cudaMemPoolAttrUsedMemCurrent, &postTrimUsed);
    cudaMemPoolGetAttribute(pools_[deviceId], cudaMemPoolAttrReservedMemCurrent, &postTrimReserved);
  }

  DSP_DIAG(MEMORY, "trimPoolOnStream(dev=%d stream=%p): "
            "dirtyStreams=%d | "
            "pre: used=%zu MB reserved=%zu MB | "
            "postSync: used=%zu MB (freed %zu MB) | "
            "postTrim: used=%zu MB reserved=%zu MB (released %zu MB)",
            deviceId, (void*)stream,
            numDirtySynced,
            preUsed/(1024*1024), preReserved/(1024*1024),
            postSyncUsed/(1024*1024),
            (preUsed > postSyncUsed) ? (preUsed - postSyncUsed)/(1024*1024) : (size_t)0,
            postTrimUsed/(1024*1024), postTrimReserved/(1024*1024),
            (postSyncReserved > postTrimReserved) ? (postSyncReserved - postTrimReserved)/(1024*1024) : (size_t)0);

  reportDiagnosticPoolAllocations(deviceId);

  if (prevDevice != deviceId) {
    cudaSetDevice(prevDevice);
  }

  // NOTE: Do NOT call malloc_trim(0) here. malloc_trim walks the glibc heap
  // metadata, and if any C++ op has overrun a host buffer (corrupting adjacent
  // malloc chunk headers), malloc_trim discovers the corruption and triggers
  // "double free or corruption" SIGABRT. Since this is called ~20 times per
  // vision encoder execution, it amplifies the chance of hitting corruption.
  // The madvise(MADV_DONTNEED) in freeGpuOnStream already releases physical
  // pages without touching glibc metadata. RSS stays under control.
#endif
}

void CudaMemoryPool::registerCaptureWorkspace(void* basePtr, size_t bytes) {
  if (basePtr == nullptr || bytes == 0) return;
  std::lock_guard<std::mutex> lock(captureWorkspaceMutex_);
  captureWorkspaceRanges_[basePtr] = bytes;
  sd_debug("CudaMemoryPool: registered capture workspace %p (%zu bytes, %zu total ranges)\n",
           basePtr, bytes, captureWorkspaceRanges_.size());
}

CudaMemoryPool::CaptureRetirement* CudaMemoryPool::prepareCaptureRetirement(
    void* workspace, void* pointer, int deviceId, int chargeDevice, LongType logicalBytes, bool primary) {
  if (workspace == nullptr || pointer == nullptr || logicalBytes < 0 ||
      (!primary && logicalBytes > 0 && chargeDevice < 0))
    THROW_EXCEPTION("CudaMemoryPool::prepareCaptureRetirement: invalid source or charge");
  std::lock_guard<std::mutex> workspaceLock(captureWorkspaceMutex_);
  // Composite handles can use slices of a plan-owned registered workspace.
  void* base = nullptr;
  const auto address = reinterpret_cast<uintptr_t>(workspace);
  for (const auto& range : captureWorkspaceRanges_) {
    const auto start = reinterpret_cast<uintptr_t>(range.first);
    if (address >= start && address - start < range.second) { base = range.first; break; }
  }
  if (base == nullptr)
    THROW_EXCEPTION("CudaMemoryPool::prepareCaptureRetirement: capture workspace has no lifetime owner");
  auto& records = captureRetirements_[base];
  auto* record = new CaptureRetirement{pointer, deviceId, chargeDevice, logicalBytes, primary};
  try {
    records.push_back(record);
  } catch (...) {
    delete record;
    throw;
  }
  try {
    // No CUDA operations: source protection must be established before recording
    // the copy, while the DataBuffer still owns and accounts for this allocation.
    if (!primary) {
      {
        std::lock_guard<std::mutex> pinLock(graphBakedMutex_);
        auto& info = graphBakedPins_[pointer];
        info.refCount++;
        info.deviceId = deviceId;
      }
      // Each pin holds one storage lease; unpinGraphBakedAddress returns it.
      leases::acquireCaptureLease(pointer);
    }
  } catch (...) {
    records.pop_back();
    delete record;
    throw;
  }
  return record;
}

void CudaMemoryPool::unregisterCaptureWorkspace(void* basePtr) {
  if (basePtr == nullptr) return;
  std::vector<CaptureRetirement*> retirements;
  {
    std::lock_guard<std::mutex> lock(captureWorkspaceMutex_);
    auto records = captureRetirements_.find(basePtr);
    if (records != captureRetirements_.end()) {
      retirements.swap(records->second);
      captureRetirements_.erase(records);
    }
    captureWorkspaceRanges_.erase(basePtr);
  }
  // The workspace owner destroys its graphs before unregistering (including all
  // handles sharing a composite workspace). Keep each old charge until its last
  // pin is gone, even if another live graph also references the retired source.
  for (auto* record : retirements) {
    if (record->primary) {
      if (record->committed) {
        MemoryCounter::getInstance().releaseHostGrowth(record->logicalBytes);
        auto* host = static_cast<int8_t*>(record->pointer);
        RELEASE(host, nullptr);
      }
      delete record;
      continue;
    }
    if (record->committed) {
      std::lock_guard<std::mutex> lock(graphBakedMutex_);
      auto& info = graphBakedPins_.at(record->pointer);
      if (info.retired)
        THROW_EXCEPTION("CudaMemoryPool: duplicate captured allocation retirement");
      info.freeRequested = true;
      info.retired = true;
      info.chargeDevice = record->chargeDevice;
      info.logicalBytes = record->logicalBytes;
    }
    unpinGraphBakedAddress(record->pointer, record->deviceId);
    delete record;
  }
}

// ─── Graph-Baked Address Protection ────────────────────────────────────────

void CudaMemoryPool::pinGraphBakedAddress(void* ptr, int deviceId) {
  if (ptr == nullptr) return;
  {
    std::lock_guard<std::mutex> lock(graphBakedMutex_);
    auto& info = graphBakedPins_[ptr];
    info.refCount++;
    info.deviceId = deviceId;
    DSP_DIAG(MEMORY, "GRAPH_PIN pin ptr=%p dev=%d refCount=%d",
             ptr, deviceId, info.refCount);
  }
  // A graph-baked address inside reusable workspace storage keeps that storage, and its
  // contents, for the graph: the workspace continues on fresh storage at its next scope exit.
  leases::acquireCaptureLease(ptr);
}

void CudaMemoryPool::unpinGraphBakedAddress(void* ptr, int deviceId, cudaStream_t stream) {
  if (ptr == nullptr) return;
  bool shouldFree = false;
  bool freeRequested = false;
  int remainingRefCount = -1;
  {
    std::lock_guard<std::mutex> lock(graphBakedMutex_);
    auto it = graphBakedPins_.find(ptr);
    if (it == graphBakedPins_.end()) {
      DSP_DIAG(MEMORY, "GRAPH_PIN unpin-missing ptr=%p dev=%d", ptr, deviceId);
      return;
    }
    remainingRefCount = it->second.refCount - 1;
    freeRequested = it->second.freeRequested;
    if (remainingRefCount <= 0) {
      // Free ONLY if the owner actually requested a free() while the buffer was pinned.
      // A buffer that was pinned for protection but never free()'d (a SameDiff weight/
      // constant that outlives the plan) must NOT be freed here — it is externally owned;
      // freeing it would double-free a live weight (→ err700) or fail for a non-pool
      // constant (cudaFreeAsync "invalid argument" → leak).
      shouldFree = freeRequested;
      if (it->second.retired) {
        // Only expansion-retired allocations carry a logical counter charge;
        // ordinary free() callers already released their own accounting.
        MemoryCounter::getInstance().transferDeviceAllocation(
            it->second.chargeDevice, it->second.logicalBytes, deviceId, 0);
      }
      graphBakedPins_.erase(it);
    } else {
      it->second.refCount = remainingRefCount;
    }
  }
  DSP_DIAG(MEMORY,
           "GRAPH_PIN unpin ptr=%p dev=%d remainingRefCount=%d freeRequested=%d release=%d",
           ptr, deviceId, remainingRefCount, freeRequested ? 1 : 0, shouldFree ? 1 : 0);
  // The pin's storage lease, outside graphBakedMutex_: released storage whose last lease
  // this was returns to the pool here.
  leases::releaseCaptureLease(ptr, stream);
  if (shouldFree) {
    // Deferred-free path: free() was skipped while pinned (freeRequested); now that no
    // live segment holds the address, release it to the pool on the provided stream.
    free(ptr, deviceId, stream);
  }
}

bool CudaMemoryPool::isGraphBakedPinned(void* ptr) const {
  if (ptr == nullptr) return false;
  std::lock_guard<std::mutex> lock(graphBakedMutex_);
  return graphBakedPins_.count(ptr) > 0;
}

bool CudaMemoryPool::isInCaptureWorkspace(void* ptr) const {
  if (ptr == nullptr) return false;
  std::lock_guard<std::mutex> lock(captureWorkspaceMutex_);
  char* p = static_cast<char*>(ptr);
  for (const auto& entry : captureWorkspaceRanges_) {
    char* wsStart = static_cast<char*>(entry.first);
    size_t wsSize = entry.second;
    if (p >= wsStart && p < wsStart + wsSize) {
      return true;
    }
  }
  return false;
}

cudaStream_t CudaMemoryPool::ensureDirectAllocStream(int deviceId) {
  if (deviceId < 0 || deviceId >= MAX_DEVICES) return nullptr;
  std::lock_guard<std::mutex> lock(directAllocStreamMutex_);
  if (directAllocStreams_[deviceId] == nullptr) {
    int prevDev = -1;
    cudaGetDevice(&prevDev);
    bool restore = (prevDev != deviceId && cudaSetDevice(deviceId) == cudaSuccess);
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err == cudaSuccess && s != nullptr) {
      directAllocStreams_[deviceId] = s;
    } else {
      cudaGetLastError();
    }
    if (restore) cudaSetDevice(prevDev);
  }
  return directAllocStreams_[deviceId];
}

void* CudaMemoryPool::allocateDirect(size_t size, int deviceId) {
  if (released_.load(std::memory_order_acquire) || size == 0) return nullptr;
  if (deviceId < 0) {
    cudaGetDevice(&deviceId);
  }

  // ZLUDA still observes the DSP/LaunchContext stream for capture checks.
  // Its allocations use the synchronous CUDA ABI so ZLUDA can register pointers;
  // NVIDIA keeps its dedicated non-capturing allocation stream.
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  cudaStream_t s = resolveNullStream(nullptr);
  if (s != nullptr) {
    cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &captureStatus) == cudaSuccess &&
        captureStatus != cudaStreamCaptureStatusNone) {
      sd_printf("CudaMemoryPool::allocateDirect: refusing mid-capture ROCm allocation; "
                "capture constants must come from the preallocated arena\n", "");
      recordDirectAllocationFailure(deviceId);
      return nullptr;
    }
  }
#else
  cudaStream_t s = ensureDirectAllocStream(deviceId);
  if (s == nullptr) {
    // Cannot guarantee a capture-safe standalone allocation without a dedicated
    // stream — fail rather than risk a workspace-interior or graph-node allocation.
    static int noStreamFailCount = 0;
    if (noStreamFailCount < 15) {
      noStreamFailCount++;
      sd_printf("CudaMemoryPool::allocateDirect: NO dedicated alloc stream for dev=%d size=%zu "
                "graphExecActive=%d (ensureDirectAllocStream returned null)\n",
                deviceId, size, (int)tl_graphExecutionActive);
    }
    recordDirectAllocationFailure(deviceId);
    return nullptr;
  }
#endif

  int prevDev = -1;
  cudaGetDevice(&prevDev);
  bool restore = (prevDev != deviceId && cudaSetDevice(deviceId) == cudaSuccess);

  void* ptr = nullptr;
  cudaError_t err = streamOrderedMalloc(&ptr, size, s);
#if !defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  if (err == cudaErrorNotSupported && !tl_graphExecutionActive) {
    // Compatibility runtimes such as ZLUDA expose cudaMalloc/cudaFree but may
    // not implement stream-ordered allocation. Track the synchronous pointer so
    // the normal free() path selects cudaFree instead of cudaFreeAsync.
    cudaGetLastError();
    ptr = nullptr;
    err = cudaMalloc(&ptr, size);
    if (err == cudaSuccess && ptr != nullptr) {
      registerDirectAllocation(ptr, size);
      if (sd::Environment::getInstance().isDebug()) {
        sd_printf("CudaMemoryPool::allocateDirect: tracked cudaMalloc compatibility allocation "
                  "ptr=%p size=%zu dev=%d\n", ptr, size, deviceId);
      }
      if (restore) cudaSetDevice(prevDev);
      return ptr;
    }
  }
#endif
  if (err == cudaSuccess && ptr != nullptr) {
    // Materialize the allocation so the buffer is valid for cross-stream reads by the
    // captured graph at replay. cudaStreamSynchronize is a HOST-side wait — and under a
    // CUDA-graph capture (all beginCapture() calls use cudaStreamCaptureModeThreadLocal)
    // ANY host sync issued ON THE CAPTURING THREAD is illegal, regardless of which stream
    // it targets. allocateDirect is reached on the capturing thread during capture (e.g.
    // ConstantHelper::replicatePointer materializing a TAD-offset/constant for a slice
    // strided-copy segment), so syncing here invalidates the capture → CudaGraphHandle::
    // endCapture reports "previous error during capture" → seg KERNEL_FAILURE/status=50.
    // During the DSP capture/replay region we MUST skip the host sync: the dedicated
    // NON-capturing stream's tiny allocation completes long before the first
    // cudaGraphLaunch, and replicatePointer's H2D fill is already an async cudaMemcpyAsync
    // node on the captured stream (ordered before the reader kernel), so the buffer is
    // valid at replay without a host sync. Outside capture, keep the sync so eager
    // cross-stream callers see an immediately-materialized buffer.
#if !defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
    if (!tl_graphExecutionActive) {
      cudaStreamSynchronize(s);
      cudaGetLastError();
    }
#endif
    {
      std::lock_guard<std::mutex> lock(directAllocMutex_);
      directAsyncAllocations_[ptr] = DirectAsyncInfo{size, deviceId};
    }
    recordDiagnosticPoolAllocation(ptr, size, deviceId, "allocate-direct");
    if (sd::Environment::getInstance().isDebug()) {
      sd_printf("CudaMemoryPool::allocateDirect: persistent capture-safe alloc ptr=%p size=%zu dev=%d "
                "(non-capturing stream, survives workspace/graph teardown)\n",
                ptr, size, deviceId);
    }
  } else {
    // DIAGNOSTIC (bounded, failure-only): allocateDirect failing mid-capture is the
    // status=50 root for ops that replicate a constant during capture (e.g. slice's output
    // shape buffer via CudaShapeBufferCreator → replicatePointer). Surface the cudaError +
    // capture state so the reason (capture-illegal alloc vs real OOM) is visible WITHOUT
    // global setDebug (which corrupts the capture). Bounded like the cudaFreeAsync-LEAKED log.
    static int allocDirectFailCount = 0;
    if (allocDirectFailCount < 15) {
      allocDirectFailCount++;
      sd_printf("CudaMemoryPool::allocateDirect: cudaMallocAsync FAILED dev=%d size=%zu "
                "graphExecActive=%d err=%d (%s)\n",
                deviceId, size, (int)tl_graphExecutionActive, (int)err, streamOrderedErrorString(err));
    }
    // The log above is bounded; the counter is not, so every failure stays observable
    // (NativeOps getDirectAllocationFailureCount).
    recordDirectAllocationFailure(deviceId);
    cudaGetLastError();
    ptr = nullptr;
  }

  if (restore) cudaSetDevice(prevDev);
  return ptr;
}

void CudaMemoryPool::ensureCaptureArena(int deviceId) {
  if (released_.load(std::memory_order_acquire)) return;
  if (deviceId < 0) cudaGetDevice(&deviceId);
  if (deviceId < 0 || deviceId >= MAX_DEVICES) return;

  const size_t ARENA_BYTES = 64ull * 1024ull * 1024ull;  // 64MB per block ≈ 1800 padded shape buffers

  std::lock_guard<std::mutex> lock(captureArenaMutex_);
  // Headroom check: if the last existing block still has a full ARENA_BYTES of free space,
  // there is sufficient headroom for the upcoming capture — no new block needed.
  // (A single allocation is capped by ARENA_BYTES in allocateFromCaptureArena, so this
  // guarantees at least one arena-sized alloc will succeed without growing mid-capture.)
  if (!captureArenaBlocks_[deviceId].empty()) {
    const ArenaBlock& last = captureArenaBlocks_[deviceId].back();
    size_t freeBytes = last.capacity - last.offset;
    if (freeBytes >= ARENA_BYTES) return;  // last block has sufficient headroom
    // Otherwise fall through to append a fresh block below.
  }

  // A new block can only be allocated when NO capture is ACTIVELY in progress on this
  // thread (cudaMallocAsync on the capturing thread = err900 cudaErrorStreamCaptureUnsupported).
  // tl_graphExecutionActive spans the whole DSP region incl. warmup AND the pre-beginCapture
  // window (CaptureStateGuard sets it before beginCapture) — where no capture is yet active and
  // alloc is legal — so we MUST check the REAL capture state, not the flag. Both call sites
  // (_gpubackend.cu:2745 + _cudagraph.cu:904) are BEFORE beginCapture, so the alloc is legal.
  bool captureActive = false;
  if (tl_graphCaptureStream != nullptr) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(tl_graphCaptureStream), &cs) == cudaSuccess) {
      captureActive = (cs != cudaStreamCaptureStatusNone);
    }
    cudaGetLastError();
  }
  if (captureActive) return;  // cannot materialize mid-capture; allocateFromCaptureArena reports

  int prevDev = -1; cudaGetDevice(&prevDev);
  bool restore = (prevDev != deviceId && cudaSetDevice(deviceId) == cudaSuccess);
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  cudaStream_t s = resolveNullStream(nullptr);  // same stream that will capture/use the arena
  void* base = nullptr;
  cudaError_t err = streamOrderedMalloc(&base, ARENA_BYTES, s);
#else
  cudaStream_t s = ensureDirectAllocStream(deviceId);  // dedicated NON-capturing stream
  void* base = nullptr;
  cudaError_t err = (s != nullptr) ? streamOrderedMalloc(&base, ARENA_BYTES, s) : cudaErrorMemoryAllocation;
#endif
  if (err == cudaSuccess && base != nullptr) {
#if !defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
    cudaStreamSynchronize(s);  // materialize — legal here (not capturing)
    cudaGetLastError();
#endif
    size_t blockIdx = captureArenaBlocks_[deviceId].size();
    ArenaBlock blk;
    blk.base     = base;
    blk.capacity = ARENA_BYTES;
    blk.offset   = 0;
    captureArenaBlocks_[deviceId].push_back(blk);
    recordDiagnosticPoolAllocation(base, ARENA_BYTES, deviceId, "capture-arena");
    if (sd::Environment::getInstance().isDebug()) {
      sd_printf("CudaMemoryPool::ensureCaptureArena: materialized block[%zu] %zuMB capture-constant arena "
                "for dev=%d base=%p\n", blockIdx, ARENA_BYTES >> 20, deviceId, base);
    }
  } else {
    cudaGetLastError();
  }
  if (restore) cudaSetDevice(prevDev);
}

void* CudaMemoryPool::allocateFromCaptureArena(size_t size, int deviceId) {
  if (released_.load(std::memory_order_acquire) || size == 0) return nullptr;
  if (deviceId < 0) cudaGetDevice(&deviceId);
  if (deviceId < 0 || deviceId >= MAX_DEVICES) return nullptr;

  // 256B-align: shape buffers (+ canary padding) are read as LongType arrays.
  const size_t ALIGN = 256;
  const size_t alignedSize = (size + (ALIGN - 1)) & ~static_cast<size_t>(ALIGN - 1);

  // Materialize the first block if not present — no-op if it already exists, or if a capture
  // is active (then the bump below falls through to the growth path, which also checks capture
  // state and returns nullptr if active). The pre-capture ensureCaptureArena() call normally
  // allocates block[0] before any capture-time bump.
  ensureCaptureArena(deviceId);

  std::lock_guard<std::mutex> lock(captureArenaMutex_);

  if (captureArenaBlocks_[deviceId].empty()) {
    // No block at all: either capture is active (ensureCaptureArena bailed) or alloc failed.
    return nullptr;
  }

  // Try to bump from the last block (common path).
  ArenaBlock& last = captureArenaBlocks_[deviceId].back();
  if (last.offset + alignedSize <= last.capacity) {
    void* ptr = static_cast<char*>(last.base) + last.offset;
    last.offset += alignedSize;
    return ptr;
  }

  // Last block is full. Attempt to grow by appending a new block only when no
  // graph capture is active. A mid-capture allocation would change the graph contract.
  bool captureActive = false;
  if (tl_graphCaptureStream != nullptr) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(tl_graphCaptureStream), &cs) == cudaSuccess) {
      captureActive = (cs != cudaStreamCaptureStatusNone);
    }
    cudaGetLastError();
  }
  if (captureActive) {
    size_t totalCapacity = 0;
    size_t totalUsed = 0;
    for (const auto& blk : captureArenaBlocks_[deviceId]) {
      totalCapacity += blk.capacity;
      totalUsed += blk.offset;
    }
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
    std::string errMsg =
        "CudaMemoryPool: ROCm/ZLUDA capture arena exhausted during active DSP capture; "
        "refusing eager or slot-by-slot fallback. device=" + std::to_string(deviceId) +
        " requested=" + std::to_string(alignedSize) +
        " capacity=" + std::to_string(totalCapacity) +
        " used=" + std::to_string(totalUsed);
    THROW_EXCEPTION(errMsg.c_str());
#else
    static int growBlockCount = 0;
    if (growBlockCount < 15) {
      growBlockCount++;
      if (sd::Environment::getInstance().isDebug()) {
        sd_printf("CudaMemoryPool::allocateFromCaptureArena: capture ACTIVE, cannot grow dev=%d "
                  "need=%zu blocks=%zu cap=%zuMB used=%zuMB\n",
                  deviceId, alignedSize, captureArenaBlocks_[deviceId].size(),
                  totalCapacity >> 20, totalUsed >> 20);
      }
    }
    return nullptr;
#endif
  }

  // Not capturing: allocate a new block on the dedicated non-capturing stream and push it.
  // Block size: at least ARENA_BYTES, or larger if a single request exceeds it.
  const size_t ARENA_BYTES = 64ull * 1024ull * 1024ull;
  size_t newBlockSize = (alignedSize > ARENA_BYTES) ? alignedSize : ARENA_BYTES;

  int prevDev = -1; cudaGetDevice(&prevDev);
  bool restore = (prevDev != deviceId && cudaSetDevice(deviceId) == cudaSuccess);
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  cudaStream_t s = resolveNullStream(nullptr);
  void* newBase = nullptr;
  cudaError_t err = streamOrderedMalloc(&newBase, newBlockSize, s);
#else
  cudaStream_t s = ensureDirectAllocStream(deviceId);  // must NOT be holding captureArenaMutex_ when calling ...
  // NOTE: ensureDirectAllocStream acquires directAllocStreamMutex_, not captureArenaMutex_,
  // so calling it under captureArenaMutex_ is deadlock-free (distinct mutexes, consistent order).
  void* newBase = nullptr;
  cudaError_t err = (s != nullptr) ? streamOrderedMalloc(&newBase, newBlockSize, s) : cudaErrorMemoryAllocation;
#endif
  if (err == cudaSuccess && newBase != nullptr) {
#if !defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
    cudaStreamSynchronize(s);   // materialize — legal here (not capturing)
    cudaGetLastError();
#endif
    size_t blockIdx = captureArenaBlocks_[deviceId].size();
    ArenaBlock blk;
    blk.base     = newBase;
    blk.capacity = newBlockSize;
    blk.offset   = alignedSize;  // immediately consume the request
    captureArenaBlocks_[deviceId].push_back(blk);
    recordDiagnosticPoolAllocation(newBase, newBlockSize, deviceId, "capture-arena");
    if (sd::Environment::getInstance().isDebug()) {
      sd_printf("CudaMemoryPool::allocateFromCaptureArena: GREW arena dev=%d block[%zu] "
                "%zuMB base=%p (total blocks=%zu)\n",
                deviceId, blockIdx, newBlockSize >> 20, newBase,
                captureArenaBlocks_[deviceId].size());
    }
    if (restore) cudaSetDevice(prevDev);
    return newBase;  // ptr = base of new block (offset was 0, now alignedSize)
  }

  // Growth failed (unlikely OOM). Log and return nullptr.
  cudaGetLastError();
  if (restore) cudaSetDevice(prevDev);
  static int growFailCount = 0;
  if (growFailCount < 15) {
    growFailCount++;
    sd_printf("CudaMemoryPool::allocateFromCaptureArena: failed to grow arena dev=%d "
              "need=%zu err=%d (arena exhausted and alloc failed)\n",
              deviceId, newBlockSize, (int)err);
  }
  return nullptr;
}

bool CudaMemoryPool::isInCaptureArena(void* ptr) const {
  if (ptr == nullptr) return false;
  std::lock_guard<std::mutex> lock(const_cast<std::mutex&>(captureArenaMutex_));
  char* p = static_cast<char*>(ptr);
  for (int d = 0; d < MAX_DEVICES; d++) {
    for (const auto& blk : captureArenaBlocks_[d]) {
      char* base = static_cast<char*>(blk.base);
      if (base != nullptr && p >= base && p < base + blk.capacity) return true;
    }
  }
  return false;
}

void CudaMemoryPool::immediateDirectFree(void* ptr, size_t size, int deviceId, bool isHostAlloc) {
  DSP_DIAG(MEMORY, "IMMEDIATE_DIRECT_FREE: ptr=%p size=%zu dev=%d host=%d",
           ptr, size, deviceId, (int)isHostAlloc);
  if (isHostAlloc) {
    cudaError_t err = cudaFreeHost(ptr);
    if (err != cudaSuccess) {
      sd_printf("CudaMemoryPool::immediateDirectFree: cudaFreeHost failed ptr=%p size=%zu: %s\n",
                ptr, size, cudaGetErrorString(err));
      cudaGetLastError();
    }
    return;
  }
  int savedDev = -1;
  cudaGetDevice(&savedDev);
  bool restore = (deviceId >= 0 && savedDev != deviceId && cudaSetDevice(deviceId) == cudaSuccess);
  cudaError_t err = cudaFree(ptr);
  if (err != cudaSuccess) {
    sd_printf("CudaMemoryPool::immediateDirectFree: cudaFree failed for direct allocation ptr=%p size=%zu: %s\n",
              ptr, size, cudaGetErrorString(err));
    cudaGetLastError();
  }
  if (restore) cudaSetDevice(savedDev);
}

void CudaMemoryPool::deferDirectFree(void* ptr, size_t size, int deviceId, bool isHostAlloc,
                                     cudaStream_t orderStream) {
  // Async-only ordering (no host sync): record an event on the consumer stream
  // at free time. The synchronous cudaFree/cudaFreeHost only happens after
  // cudaEventQuery reports that everything enqueued before the free completed —
  // so an in-flight consumer (async cuBLAS GEMM reading a failover temp) can
  // never have its memory unmapped underneath it (task #57).
  cudaEvent_t evt = nullptr;
  if (orderStream != nullptr && !tl_graphExecutionActive) {
    if (cudaEventCreateWithFlags(&evt, cudaEventDisableTiming) != cudaSuccess) {
      cudaGetLastError();
      evt = nullptr;
    } else if (cudaEventRecord(evt, orderStream) != cudaSuccess) {
      cudaGetLastError();
      cudaEventDestroy(evt);
      evt = nullptr;
    }
  }
  if (evt == nullptr) {
    // No orderable stream (teardown edge, capture guard) — legacy immediate free.
    DSP_DIAG(MEMORY, "DEFER_DIRECT_FREE: no orderable stream (capture=%d) — immediate free ptr=%p size=%zu",
             (int)tl_graphExecutionActive, ptr, size);
    immediateDirectFree(ptr, size, deviceId, isHostAlloc);
    return;
  }
  int pending;
  {
    std::lock_guard<std::mutex> lock(deferredFreeMutex_);
    deferredDirectFrees_.push_back({ptr, size, deviceId, static_cast<void*>(evt), isHostAlloc});
    pending = static_cast<int>(deferredDirectFrees_.size());
  }
  deferredFreeCount_.fetch_add(1, std::memory_order_release);
  DSP_DIAG(MEMORY, "DEFER_DIRECT_FREE: ptr=%p size=%zu dev=%d host=%d orderStream=%p pending=%d",
           ptr, size, deviceId, (int)isHostAlloc, (void*)orderStream, pending);
}

void CudaMemoryPool::drainDeferredDirectFrees(bool force) {
  if (deferredFreeCount_.load(std::memory_order_acquire) == 0) return;
  std::vector<DeferredDirectFree> ready;
  {
    std::lock_guard<std::mutex> lock(deferredFreeMutex_);
    auto it = deferredDirectFrees_.begin();
    while (it != deferredDirectFrees_.end()) {
      bool reap = force;
      if (!reap) {
        // Reap only once every event of the entry completed.
        reap = true;
        auto queryReady = [&](void* event) {
          cudaError_t q = cudaEventQuery(reinterpret_cast<cudaEvent_t>(event));
          if (q == cudaErrorNotReady) return false;
          if (q != cudaSuccess) {
            // Event unusable (poisoned/destroyed context) — reap anyway; leaking
            // here would compound an already-fatal state.
            DSP_DIAG(MEMORY, "DRAIN_DEFERRED_FREES: event query error %d for ptr=%p — reaping anyway",
                     (int)q, it->ptr);
            cudaGetLastError();
          }
          return true;
        };
        if (!queryReady(it->readyEvent)) reap = false;
        for (size_t e = 0; reap && e < it->extraReadyEvents.size(); e++) {
          if (!queryReady(it->extraReadyEvents[e])) reap = false;
        }
      }
      if (reap) {
        ready.push_back(*it);
        it = deferredDirectFrees_.erase(it);
      } else {
        ++it;
      }
    }
    deferredFreeCount_.store(static_cast<int>(deferredDirectFrees_.size()), std::memory_order_release);
  }
  if (!ready.empty()) {
    DSP_DIAG(MEMORY, "DRAIN_DEFERRED_FREES: reaped=%zu remaining=%d force=%d",
             ready.size(), deferredFreeCount_.load(std::memory_order_acquire), (int)force);
  }
  for (auto& e : ready) {
    cudaEventDestroy(reinterpret_cast<cudaEvent_t>(e.readyEvent));
    for (void* extra : e.extraReadyEvents) cudaEventDestroy(reinterpret_cast<cudaEvent_t>(extra));
    cudaGetLastError();
    immediateDirectFree(e.ptr, e.size, e.deviceId, e.isHostAlloc);
  }
}

cudaError_t CudaMemoryPool::deferPinnedHostFree(void* ptr) {
  if (ptr == nullptr) return cudaSuccess;
  if (released_.load(std::memory_order_acquire)) {
    // Teardown: releaseAll already reaped every deferred free; nothing consumes this block.
    cudaError_t err = cudaFreeHost(ptr);
    if (err != cudaSuccess) cudaGetLastError();
    return err;
  }
  drainDeferredDirectFrees();

  // A capturing thread cannot touch the legacy stream (it would join the capture's implicit
  // synchronization and invalidate it) and cannot call cudaFreeHost either: park the pointer.
  // The memory is not reused while parked, so nothing in flight can observe it being freed.
  if (tl_graphExecutionActive || DebugHelper::inGraphCapture(nullptr)) {
    std::lock_guard<std::mutex> lock(deferredFreeMutex_);
    pinnedHostFreesAwaitingEvents_.push_back(ptr);
    DSP_DIAG(MEMORY, "DEFER_PINNED_HOST_FREE: capture active — parked ptr=%p", ptr);
    return cudaSuccess;
  }

  std::vector<void*> ptrs;
  {
    std::lock_guard<std::mutex> lock(deferredFreeMutex_);
    ptrs.swap(pinnedHostFreesAwaitingEvents_);
  }
  ptrs.push_back(ptr);

  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess) {
    cudaGetLastError();
    current = -1;
  }
  int deviceCount = 0;
  if (cudaGetDeviceCount(&deviceCount) != cudaSuccess) {
    cudaGetLastError();
    deviceCount = 0;
  }
  if (deviceCount > MAX_DEVICES) deviceCount = MAX_DEVICES;

  // One event set per pointer (drain destroys an entry's events with it). Devices in use are the
  // current one and every device whose pool was initialized; a device without a context runs no
  // work and is not touched (recording there would create its context).
  bool recordedAll = true;
  std::vector<std::vector<void*>> eventsPerPtr(ptrs.size());
  for (int d = 0; d < deviceCount && recordedAll; d++) {
    if (d != current && !poolInitialized_[d]) continue;
    if (d != current && cudaSetDevice(d) != cudaSuccess) {
      cudaGetLastError();
      recordedAll = false;
      break;
    }
    for (size_t i = 0; i < ptrs.size(); i++) {
      cudaEvent_t evt = nullptr;
      if (cudaEventCreateWithFlags(&evt, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        recordedAll = false;
        break;
      }
      if (cudaEventRecord(evt, cudaStreamLegacy) != cudaSuccess) {
        cudaGetLastError();
        cudaEventDestroy(evt);
        recordedAll = false;
        break;
      }
      eventsPerPtr[i].push_back(static_cast<void*>(evt));
    }
  }
  if (current >= 0) cudaSetDevice(current);

  if (!recordedAll || eventsPerPtr[0].empty()) {
    // No usable ordering point: cudaFreeHost itself waits for the device, which is the only
    // remaining way to release the memory without unmapping it under in-flight copies.
    for (auto& events : eventsPerPtr) {
      for (void* evt : events) cudaEventDestroy(reinterpret_cast<cudaEvent_t>(evt));
    }
    cudaGetLastError();
    cudaError_t firstError = cudaSuccess;
    for (void* p : ptrs) {
      cudaError_t err = cudaFreeHost(p);
      if (err != cudaSuccess) {
        cudaGetLastError();
        if (firstError == cudaSuccess) firstError = err;
      }
    }
    DSP_DIAG(MEMORY, "DEFER_PINNED_HOST_FREE: no ordering event — synchronous free of %zu ptrs result=%d",
             ptrs.size(), (int)firstError);
    return firstError;
  }

  int pending;
  {
    std::lock_guard<std::mutex> lock(deferredFreeMutex_);
    for (size_t i = 0; i < ptrs.size(); i++) {
      DeferredDirectFree entry{ptrs[i], 0, -1, eventsPerPtr[i][0], /*isHostAlloc=*/true, {}};
      entry.extraReadyEvents.assign(eventsPerPtr[i].begin() + 1, eventsPerPtr[i].end());
      deferredDirectFrees_.push_back(std::move(entry));
    }
    pending = static_cast<int>(deferredDirectFrees_.size());
    deferredFreeCount_.store(pending, std::memory_order_release);
  }
  DSP_DIAG(MEMORY, "DEFER_PINNED_HOST_FREE: ptr=%p queued=%zu events/ptr=%zu pending=%d",
           ptr, ptrs.size(), eventsPerPtr[0].size(), pending);
  return cudaSuccess;
}

void CudaMemoryPool::registerDirectAllocation(void* ptr, size_t size) {
  if (ptr == nullptr || size == 0) return;
  std::lock_guard<std::mutex> lock(directAllocMutex_);
  directAllocations_[ptr] = size;
}

bool CudaMemoryPool::isDirectAllocation(void* ptr) const {
  if (ptr == nullptr) return false;
  std::lock_guard<std::mutex> lock(directAllocMutex_);
  return directAllocations_.count(ptr) > 0 || directAsyncAllocations_.count(ptr) > 0;
}

void CudaMemoryPool::releaseAll() {
  // Signal all concurrent free() calls to become no-ops BEFORE touching any maps.
  // GC finalizer threads may be in CudaMemoryPool::free() right now, walking the
  // hostAllocations_ or directAllocations_ hash maps. If we clear() those maps
  // while another thread is iterating, the iterator dereferences freed bucket nodes
  // → SIGSEGV on the VMThread. Setting released_ first makes concurrent free()
  // callers bail out at the top, so by the time we acquire the mutexes below,
  // no other thread is inside the critical sections.
  released_.store(true, std::memory_order_release);

  // Force-reap all event-deferred direct frees — at teardown nothing consumes
  // these buffers anymore, so event state no longer matters (task #57).
  drainDeferredDirectFrees(/*force=*/true);
  {
    // Pinned host frees parked during a capture (deferPinnedHostFree): nothing consumes them now.
    std::vector<void*> parked;
    {
      std::lock_guard<std::mutex> lock(deferredFreeMutex_);
      parked.swap(pinnedHostFreesAwaitingEvents_);
    }
    for (void* p : parked) {
      if (cudaFreeHost(p) != cudaSuccess) cudaGetLastError();
    }
  }

  if (!supported_) {
    return;
  }

  // SAFETY: Wrap cleanup in try-catch to prevent destructor crashes
  try {
    // Free and clear fallback pinned host allocations
    {
      std::lock_guard<std::mutex> lock(fallbackAllocMutex_);

      // Create a copy of pointers to avoid iterator invalidation
      std::vector<void*> pointersToFree;
      pointersToFree.reserve(hostAllocations_.size());

      for (const auto& pair : hostAllocations_) {
        if (pair.first != nullptr) {
          pointersToFree.push_back(pair.first);
        }
      }

      if (sd::Environment::getInstance().isDebug() || sd::Environment::getInstance().isVerbose()) {
        sd_printf("CudaMemoryPool::releaseAll: Freeing %zu pinned host allocations\n", pointersToFree.size());
      }

      // Clear the map before freeing
      hostAllocations_.clear();
      pinnedHostBytesUsed_.store(0);

      // Now free the pointers
      for (void* ptr : pointersToFree) {
        cudaFreeHost(ptr);
      }
    }

    for (int i = 0; i < MAX_DEVICES; i++) {
      if (poolInitialized_[i]) {
        trimPool(i);
        poolInitialized_[i] = false;
      }
    }

    // Free direct (cudaMalloc) allocations — weight buffers migrated out of pool
    {
      std::lock_guard<std::mutex> lock(directAllocMutex_);
      for (const auto& entry : directAllocations_) {
        if (entry.first != nullptr) {
          cudaFree(entry.first);
        }
      }
      directAllocations_.clear();

      // Free persistent capture-safe allocations from allocateDirect() on their
      // dedicated streams (pool memory → cudaFreeAsync), then destroy the streams.
      for (const auto& entry : directAsyncAllocations_) {
        if (entry.first != nullptr) {
          int dev = entry.second.deviceId;
          cudaStream_t s = (dev >= 0 && dev < MAX_DEVICES) ? directAllocStreams_[dev] : nullptr;
          streamOrderedFree(entry.first, s);
        }
      }
      directAsyncAllocations_.clear();
    }
    {
      std::lock_guard<std::mutex> lock(directAllocStreamMutex_);
      // Free all per-device capture-constant arena blocks (allocateFromCaptureArena backing)
      // on their dedicated streams BEFORE the streams are destroyed below.
      {
        std::lock_guard<std::mutex> alock(captureArenaMutex_);
        for (int d = 0; d < MAX_DEVICES; d++) {
          for (auto& blk : captureArenaBlocks_[d]) {
            if (blk.base != nullptr) {
              streamOrderedFree(blk.base, directAllocStreams_[d]);
              blk.base = nullptr;
            }
          }
          captureArenaBlocks_[d].clear();
        }
      }
      for (int d = 0; d < MAX_DEVICES; d++) {
        if (directAllocStreams_[d] != nullptr) {
          cudaStreamSynchronize(directAllocStreams_[d]);
          cudaStreamDestroy(directAllocStreams_[d]);
          directAllocStreams_[d] = nullptr;
        }
      }
    }
  } catch (...) {
    safeSetErrorContext(1, "CudaMemoryPool::releaseAll: pool cleanup failed with an unknown exception");
    if (sd::Environment::getInstance().isDebug() || sd::Environment::getInstance().isVerbose()) {
      sd_debug("CudaMemoryPool::releaseAll: Exception during cleanup - possible heap corruption\n", "");
    }
  }
  // No consumers may be submitted after pool teardown. Pending CUDA waits
  // retain their event dependency even after the host event handle is destroyed.
  {
    std::lock_guard<std::mutex> lock(allocationReadinessMutex);
    for (const auto& entry : allocationReadiness) {
      auto status = cudaEventDestroy(entry.second.event);
      if (status != cudaSuccess)
        DSP_DIAG(MEMORY, "ALLOCATION_READY_EVENT_TEARDOWN_FAILED: base=%p status=%d",
                 reinterpret_cast<void*>(entry.first), (int)status);
    }
    allocationReadiness.clear();
  }
}

// ─── Device exclusion list for failover ───────────────────────────────────────

void CudaMemoryPool::addExcludedFailoverDevice(int deviceId) {
  excludedFailoverDevices_.add(deviceId);
  sd_debug("CudaMemoryPool: Device %d added to failover exclusion list\n", deviceId);
}

void CudaMemoryPool::removeExcludedFailoverDevice(int deviceId) {
  excludedFailoverDevices_.remove(deviceId);
  sd_debug("CudaMemoryPool: Device %d removed from failover exclusion list\n", deviceId);
}

void CudaMemoryPool::clearExcludedFailoverDevices() {
  excludedFailoverDevices_.clear();
  sd_debug("CudaMemoryPool: Failover exclusion list cleared\n", "");
}

bool CudaMemoryPool::isDeviceExcludedFromFailover(int deviceId) const {
  return excludedFailoverDevices_.contains(deviceId);
}

}  // namespace memory
}  // namespace sd
