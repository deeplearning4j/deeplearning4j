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
#include <memory/cuda/CaptureFreeWindow.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <memory/cuda/DeviceAllocationFailureCounters.h>
#include <memory/DspFaultCounters.h>
#include <helpers/cuda/CudaStreamCompat.h>
#include <helpers/cuda/ThreadCudaHandleRetirement.h>
#include <memory/DeviceFailoverPolicy.h>
#include <array/DataBuffer.h>
#include <memory/MemoryCounter.h>
#include <memory/MemoryUtils.h>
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
#if defined(__linux__)
bool cpuReleaseLargePrimaryBufferIfMapped(void* ptr);
#endif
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

// Errors after which the CUDA context is unusable: every later runtime call on
// it (allocation and cudaMemGetInfo included) reports the same error, so they
// say nothing about memory pressure. Failover must not treat them as OOM.
bool isContextFatalCudaError(cudaError_t err) {
  switch (err) {
    case cudaErrorIllegalAddress:
    case cudaErrorLaunchTimeout:
    case cudaErrorHardwareStackError:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorInvalidAddressSpace:
    case cudaErrorInvalidPc:
    case cudaErrorLaunchFailure:
    case cudaErrorAssert:
    case cudaErrorECCUncorrectable:
      return true;
    default:
      return false;
  }
}

void throwContextFatalAllocationError(const char* where, int deviceId, size_t size, cudaError_t err) {
  const std::string message = std::string(where) + ": device " + std::to_string(deviceId) +
                              " allocation of " + std::to_string(size) +
                              " bytes failed because the CUDA context is unusable after an earlier "
                              "device fault: " + cudaGetErrorString(err) + " (error " +
                              std::to_string(static_cast<int>(err)) + ")";
  THROW_EXCEPTION(message.c_str());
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

// Dirty free streams: owner-tagged reclaim and capture claims (INC-d7726c13d4fd, ruling D1).
//
// A stream carrying an unreclaimed cudaFreeAsync is tracked per device with the generation of each thread that
// freed on it. Only a thread carrying the tag (or any thread, for the pool's own never-captured allocation
// stream, kSharedDirtyOwner) host-synchronizes it. An entry leaves the set only after its sync succeeded (or its
// stream was untracked by removeDirtyStream); nothing is dropped, and streams that are not synchronized are
// counted and reported.
//
// Capture claim protocol. A host sync of a stream another thread has begun capturing is an illegal operation on
// a capturing stream and invalidates that capture. Owner tags alone leave a window (thread A freed on S, thread B
// begins capturing S, A reclaims between its capture query and its sync). The claim closes it with no lock held
// across a CUDA call and no CUDA call in claimCaptureStream:
//   reader (every pool host sync of a stream, one StreamSyncAdmission around the sync):
//     lock { if claimed(S) skip, else inFlight[S]++ }  ->  sync S  ->  lock { inFlight[S]--, notify }
//   claimer (the capture guard, BEFORE the one real cudaStreamBeginCapture):
//     lock { claims[S]++, wait until inFlight[S] == 0 }  ->  return  ->  the caller begins the capture
// Both critical sections take the same mutex, so they are totally ordered: a reader is either seen by the claimer
// (which waits for that sync to return) or sees the claim (and does not sync). When claimCaptureStream returns no
// pool sync of S is running and none can start until releaseCaptureStream, which runs after cudaStreamEndCapture.
//
// There is no deadline and no timeout. The wait ends when the syncs already admitted on S return, and a sync
// returns when the work already enqueued on S ends; none of that work waits for a later host action of the
// claimer (the only host functions enqueued on pool-synced streams are DataBuffer::setToZeroBuffers' HostZero,
// which takes no lock, and the test gates). A thread that is itself inside an admitted sync cannot end the wait,
// so claimCaptureStream refuses (recorded fault, no wait) when the calling thread holds ANY admission: that is the
// same-stream self wait of the ruling and also the two-thread cycle "X admitted on S2 claims S1 while Y admitted
// on S1 claims S2". Neither is reachable today (DESIGN 10.8); the check is what keeps it that way.
using DirtyStreamOwners = std::unordered_map<cudaStream_t, std::vector<uint64_t>>;
constexpr uint64_t kSharedDirtyOwner = 0;  // allocationThreadGeneration starts at 1

// Key of a capture claim or an in-flight sync. cudaStreamPerThread is one handle that names a different stream on
// every thread, so it is qualified by the thread; every other handle names one stream process-wide.
using StreamKey = std::pair<cudaStream_t, uint64_t>;
StreamKey streamKeyFor(cudaStream_t stream) {
  return StreamKey(stream, stream == cudaStreamPerThread ? allocationThreadGeneration : 0);
}

void trackDirtyStream(DirtyStreamOwners& dirty, std::mutex& mutex, cudaStream_t stream, uint64_t owner) {
  std::lock_guard<std::mutex> lock(mutex);
  auto& owners = dirty[stream];
  if (std::find(owners.begin(), owners.end(), owner) == owners.end()) owners.push_back(owner);
}

// Records a stream fault in the thread's error context (never throws: callers include noexcept teardown) and in the
// DSP diagnostics ring. No CUDA call. The caller keeps the entry tracked; nothing is dropped.
void reportPoolStreamFault(cudaError_t code, const char* site, int deviceId, cudaStream_t stream,
                           const char* what) noexcept {
  // R1: always-on counter, first. The literal is fixed; `site`/`what` are dynamic and stay in the error context and DSP_DIAG.
  recordDspFault(DspFaultKind::CAPTURE_CLAIM, "capture_claim_fault");
  try {
    const std::string message = std::string(site) + ": " + what + " (device " + std::to_string(deviceId) +
                                ", stream " + std::to_string(reinterpret_cast<uintptr_t>(stream)) + ", " +
                                cudaGetErrorString(code) + ")";
    safeSetErrorContext(static_cast<int>(code), message.c_str());
    DSP_DIAG(MEMORY, "%s", message.c_str());
  } catch (...) {
  }
}

// A failed capture query or sync: records it (the entry stays tracked) and consumes the sticky copy of that error.
// This replaces the old clearExpectedCudaErrorNoexcept(err, ...) with expected == err, an unconditional silent return.
void reportDirtyStreamFailure(cudaError_t err, const char* site, int deviceId, cudaStream_t stream,
                              const char* what) noexcept {
  reportPoolStreamFault(err, site, deviceId, stream, what);
  DebugHelper::clearExpectedCudaErrorNoexcept(err, site);
}

class StreamSyncAdmission;
// The admissions the calling thread holds right now, innermost first (a chain through the stack objects: they are
// strictly nested). Trivially destructible, so it is safe during thread teardown.
thread_local const StreamSyncAdmission* tl_admissionChain = nullptr;

// Admission of ONE pool host sync of `key`: the decision "not capture-claimed" and the in-flight mark are one
// critical section (construction); the in-flight mark is dropped when the object dies, on every path, after the
// sync returned. admitted() == false: the stream is claimed, the caller must not sync (nor query) it.
class StreamSyncAdmission {
 public:
  StreamSyncAdmission(CudaCaptureClaimState& state, const StreamKey& key)
      : state_(state), key_(key), outer_(tl_admissionChain) {
    std::lock_guard<std::mutex> lock(state_.mutex);
    if (state_.claims.find(key_) != state_.claims.end()) {
      state_.skippedClaimed++;
      return;
    }
    state_.inFlight[key_]++;
    admitted_ = true;
    tl_admissionChain = this;
  }
  ~StreamSyncAdmission() {
    if (!admitted_) return;
    tl_admissionChain = outer_;
    std::lock_guard<std::mutex> lock(state_.mutex);
    if (capturing_) state_.skippedCapturing++;
    auto it = state_.inFlight.find(key_);
    if (it != state_.inFlight.end() && --it->second <= 0) {
      state_.inFlight.erase(it);
      state_.drained.notify_all();
    }
  }
  StreamSyncAdmission(const StreamSyncAdmission&) = delete;
  StreamSyncAdmission& operator=(const StreamSyncAdmission&) = delete;

  bool admitted() const { return admitted_; }
  // The attempt ends without a sync because the capture query reported a capture nobody claimed.
  void markCapturing() { capturing_ = true; }
  const StreamKey& key() const { return key_; }
  // The innermost admission of the calling thread, or nullptr when it is inside no pool host sync.
  static const StreamSyncAdmission* heldByThisThread() { return tl_admissionChain; }

 private:
  CudaCaptureClaimState& state_;
  StreamKey key_;
  const StreamSyncAdmission* outer_;
  bool admitted_ = false;
  bool capturing_ = false;
};

enum class StreamSyncOutcome { Claimed, Capturing, QueryFailed, SyncFailed, Synced };

// One host sync of `stream` under admission. `queryFirst`: ask the capture query before syncing, which catches a capture
// begun by code that does not claim; the claim check always comes first, and a claimed stream is neither queried nor
// synced. `*error` carries the failing code for QueryFailed / SyncFailed. The admission ends when this returns.
StreamSyncOutcome syncStreamAdmitted(CudaCaptureClaimState& claims, cudaStream_t stream, bool queryFirst,
                                     cudaError_t* error) {
  StreamSyncAdmission admission(claims, streamKeyFor(stream));
  if (!admission.admitted()) return StreamSyncOutcome::Claimed;
  if (queryFirst) {
    bool capturing = false;
    const cudaError_t queryErr = DebugHelper::queryStreamCapture(stream, &capturing);
    if (queryErr != cudaSuccess) {
      *error = queryErr;
      return StreamSyncOutcome::QueryFailed;
    }
    if (capturing) {
      admission.markCapturing();
      return StreamSyncOutcome::Capturing;
    }
  }
  const cudaError_t syncErr = cudaStreamSynchronize(stream);
  if (syncErr != cudaSuccess) {
    *error = syncErr;
    return StreamSyncOutcome::SyncFailed;
  }
  return StreamSyncOutcome::Synced;
}

struct DirtyReclaim {
  int synced = 0;     // synchronized and untracked
  int foreign = 0;    // tagged for another thread: retained for that thread's own boundary
  int claimed = 0;    // capture-claimed: no sync, no query, retained
  int capturing = 0;  // capturing without a claim (a begin site that does not claim): retained
  int failed = 0;     // capture query or sync failed: retained, recorded in the error context
};

// Host-synchronizes the dirty streams this thread owns, skipping claimed and capturing ones.
// `alreadySynced` (may be null) is a stream the caller just synchronized itself under admission.
DirtyReclaim reclaimDirtyStreams(DirtyStreamOwners& dirty, std::mutex& dirtyMutex, CudaCaptureClaimState& claims,
                                 int deviceId, const cudaStream_t* alreadySynced, const char* site) {
  DirtyReclaim result;
  // Every owned stream with the tags it carried BEFORE any sync below started: each tag stands for a free that was
  // enqueued before that, so the sync covers it. A tag added meanwhile is not covered and stays tracked.
  std::vector<std::pair<cudaStream_t, std::vector<uint64_t>>> mine;
  {
    std::lock_guard<std::mutex> lock(dirtyMutex);
    for (const auto& entry : dirty) {
      bool owned = false;
      for (uint64_t owner : entry.second) {
        if (owner == kSharedDirtyOwner || owner == allocationThreadGeneration) {
          owned = true;
        } else {
          result.foreign++;
        }
      }
      if (owned) mine.emplace_back(entry.first, entry.second);
    }
  }
  for (const auto& item : mine) {
    const cudaStream_t stream = item.first;
    const bool syncedHere = alreadySynced == nullptr || stream != *alreadySynced;
    if (syncedHere) {
      cudaError_t error = cudaSuccess;
      switch (syncStreamAdmitted(claims, stream, true, &error)) {
        case StreamSyncOutcome::Claimed:  // claimed for capture: no sync, no query, the entry stays tracked
          result.claimed++;
          continue;
        case StreamSyncOutcome::Capturing:
          result.capturing++;
          continue;
        case StreamSyncOutcome::QueryFailed:
          result.failed++;
          reportDirtyStreamFailure(error, site, deviceId, stream, "cudaStreamIsCapturing failed");
          continue;
        case StreamSyncOutcome::SyncFailed:
          result.failed++;
          reportDirtyStreamFailure(error, site, deviceId, stream, "cudaStreamSynchronize failed");
          continue;
        case StreamSyncOutcome::Synced:
          break;
      }
    }
    std::lock_guard<std::mutex> lock(dirtyMutex);
    auto it = dirty.find(stream);
    if (it != dirty.end()) {
      auto& owners = it->second;
      owners.erase(std::remove_if(owners.begin(), owners.end(),
                                  [&](uint64_t o) {
                                    if (o == kSharedDirtyOwner || o == allocationThreadGeneration) return true;
                                    // another thread's free enqueued before our own sync started: covered by it
                                    return syncedHere && std::find(item.second.begin(), item.second.end(), o) != item.second.end();
                                  }),
                   owners.end());
      if (owners.empty()) dirty.erase(it);
    }
    result.synced++;
  }
  if (result.foreign > 0 || result.claimed > 0 || result.capturing > 0 || result.failed > 0) {
    DSP_DIAG(MEMORY,
             "%s dev=%d dirty-stream reclaim: synced=%d retainedForeign=%d retainedClaimed=%d "
             "retainedCapturing=%d failed=%d (retained entries stay tracked; their owners reclaim at their own "
             "boundary, claimed streams once the capture ended)",
             site, deviceId, result.synced, result.foreign, result.claimed, result.capturing, result.failed);
  }
  return result;
}

// Per-thread stream handles are one constant value (cudaStreamPerThread) that names a different stream on
// every thread, destroyed with the thread; the exiting thread's tag on it no longer refers to anything.
struct DirtyOwnerGuard {
  DirtyStreamOwners* dirty;
  std::mutex* mutexes;
  int devices;
  ~DirtyOwnerGuard() {  // mutex-only, zero CUDA calls: safe during TLS teardown
    for (int device = 0; device < devices; device++) {
      std::lock_guard<std::mutex> lock(mutexes[device]);
      auto it = dirty[device].find(cudaStreamPerThread);
      if (it == dirty[device].end()) continue;
      auto& owners = it->second;
      owners.erase(std::remove(owners.begin(), owners.end(), allocationThreadGeneration), owners.end());
      if (owners.empty()) dirty[device].erase(it);
    }
  }
};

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
        // streamOrderedFree() is reachable unprotected (no try/catch) from ~DataBuffer() via
        // CudaMemoryPool::free() (implicitly noexcept) -- see the comment at
        // CudaMemoryPool::free()'s definition. Record, don't throw.
        DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "streamOrderedFree: cudaEventDestroy failed");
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

// MemoryCounter charge of the allocation the calling thread is about to request
// from allocate(), declared by the charging caller (DataBuffer::allocateSpecial
// declares it with an extern in its own translation unit). -1: the allocation is
// never charged, so the per-device cap does not apply to it. allocate() consumes
// it on entry.
thread_local LongType tl_cappedAllocationCharge = -1;
// The charge of the allocate() call in progress on this thread, for failover's
// per-candidate cap check.
static thread_local LongType tl_failoverCappedCharge = -1;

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
    for (int i = 0; i < MAX_DEVICES; ++i) {
      unifiedMemoryDevice_[i].store(-1, std::memory_order_relaxed);
    }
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

bool CudaMemoryPool::isUnifiedMemoryDevice(int deviceId) {
  if (deviceId < 0 || deviceId >= MAX_DEVICES) {
    return false;
  }
  const int cached = unifiedMemoryDevice_[deviceId].load(std::memory_order_acquire);
  if (cached >= 0) {
    return cached == 1;
  }
  int integrated = 0;
  int hostPageTables = 0;
  cudaError_t errInt = cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, deviceId);
  if (errInt != cudaSuccess) {
    DebugHelper::clearExpectedCudaError(errInt, "isUnifiedMemoryDevice: cudaDevAttrIntegrated failed");
  }
  cudaError_t errPts =
      cudaDeviceGetAttribute(&hostPageTables, cudaDevAttrPageableMemoryAccessUsesHostPageTables, deviceId);
  if (errPts != cudaSuccess) {
    DebugHelper::clearExpectedCudaError(
        errPts, "isUnifiedMemoryDevice: cudaDevAttrPageableMemoryAccessUsesHostPageTables failed");
  }
  if (errInt != cudaSuccess && errPts != cudaSuccess) {
    return false;
  }
  const bool unified = (integrated == 1) || (hostPageTables == 1);
  unifiedMemoryDevice_[deviceId].store(unified ? 1 : 0, std::memory_order_release);
  if (unified) {
    DSP_DIAG(MEMORY,
             "UNIFIED_MEMORY_APU_DETECTED: device=%d integrated=%d hostPageTables=%d",
             deviceId, integrated, hostPageTables);
    sd_debug("CudaMemoryPool: Detected unified-memory/APU device %d (integrated=%d, hostPageTables=%d)\n",
             deviceId, integrated, hostPageTables);
  }
  return unified;
}

cudaError_t CudaMemoryPool::queryDeviceMemory(int deviceId, size_t& freeMem, size_t& totalMem) {
  cudaError_t err = cudaMemGetInfo(&freeMem, &totalMem);
  if (err == cudaSuccess && totalMem > 0 && isUnifiedMemoryDevice(deviceId)) {
    const size_t sysFree = sd::memory::MemoryUtils::getSystemFreeMemoryBytes();
    if (sysFree > freeMem) {
      freeMem = std::min(sysFree, totalMem);
    }
  }
  return err;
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
          DebugHelper::clearExpectedCudaError(setDeviceErr, "initializePeerAccess: cudaSetDevice failed");
          continue;
        }
        cudaError_t err = cudaDeviceEnablePeerAccess(j, 0);
        if (err == cudaSuccess || err == cudaErrorPeerAccessAlreadyEnabled) {
          if (err == cudaErrorPeerAccessAlreadyEnabled) {
            DebugHelper::clearExpectedCudaError(err, "initializePeerAccess: cudaDeviceEnablePeerAccess already enabled");
          }
          peerAccessEnabled_[i][j] = true;
          sd_debug("CudaMemoryPool: Enabled peer access from device %d to device %d\n", i, j);
        } else {
          DebugHelper::clearExpectedCudaError(err, "initializePeerAccess: cudaDeviceEnablePeerAccess failed");
          sd_debug("CudaMemoryPool: Failed to enable peer access from device %d to device %d\n", i, j);
        }
      }
    }
  }

  if (prevDev >= 0) {
    cudaSetDevice(prevDev);
  }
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
      DebugHelper::clearExpectedCudaError(setDevErr, "initializeForDevice: cudaSetDevice failed");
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
  if (err == cudaSuccess) {
    // cudaDeviceEnablePeerAccess only covers legacy cudaMalloc allocations.
    // Stream-ordered pool allocations (cudaMallocAsync) require explicit
    // cudaMemPoolSetAccess for every peer device whose kernels may read/write
    // peer-failover buffers allocated from this pool.
    int devCount = 0;
    if (cudaGetDeviceCount(&devCount) == cudaSuccess) {
      for (int peer = 0; peer < devCount && peer < MAX_DEVICES; peer++) {
        if (peer == deviceId || !peerAccessEnabled_[peer][deviceId]) continue;
        cudaMemAccessDesc accessDesc{};
        accessDesc.location.type = cudaMemLocationTypeDevice;
        accessDesc.location.id = peer;
        accessDesc.flags = cudaMemAccessFlagsProtReadWrite;
        cudaError_t accessErr = cudaMemPoolSetAccess(pools_[deviceId], &accessDesc, 1);
        if (accessErr != cudaSuccess) {
          DebugHelper::clearExpectedCudaError(accessErr, "initializeForDevice: cudaMemPoolSetAccess failed");
          peerAccessEnabled_[peer][deviceId] = false;
          sd_debug("CudaMemoryPool: cudaMemPoolSetAccess failed for peer %d -> pool device %d: %s\n",
                   peer, deviceId, cudaGetErrorString(accessErr));
        }
      }
    }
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
  if (restore) {
    const cudaError_t setDevErr = cudaSetDevice(deviceId);
    if (setDevErr != cudaSuccess) {
      DebugHelper::clearExpectedCudaError(setDevErr, "allocateLocalAsync: cudaSetDevice failed");
      return nullptr;
    }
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
  // Consume the caller's declared charge first so no nested allocation (stream or
  // context initialization below) inherits it.
  const LongType cappedCharge = tl_cappedAllocationCharge;
  tl_cappedAllocationCharge = -1;
  // allocateFailover holds peer candidates to their own caps with this charge.
  struct FailoverChargeScope {
    LongType saved;
    explicit FailoverChargeScope(LongType charge) : saved(tl_failoverCappedCharge) {
      tl_failoverCappedCharge = charge;
    }
    ~FailoverChargeScope() { tl_failoverCappedCharge = saved; }
  } failoverChargeScope(cappedCharge);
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

  // Reap event-deferred direct frees whose consumers completed.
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

  // INVARIANT: tl_graphExecutionActive is FALSE from here to the end of this function. With the flag set,
  // the capture-workspace branch above returns a workspace block or throws (workspace exhausted), and the
  // branch after it throws (flag set, no workspace). Nothing below writes the thread-local, so the code
  // below needs no capture-region test.

  // Clear any previous CUDA errors to ensure clean state for allocation
  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
      "CudaMemoryPool::allocate: pending CUDA error before allocation");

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
      DebugHelper::clearExpectedCudaError(setDevErr, "allocate: cudaSetDevice failed");
      return nullptr;
    }
  }

  // Helper to restore device before returning
  auto restoreDevice = [needDeviceRestore, savedDev]() {
    if (needDeviceRestore) cudaSetDevice(savedDev);
  };

  // Resolve the consumer/allocation stream up front — the soft-limit failover
  // below needs it for managed-fallback prefetch ordering.
  cudaStream_t allocStream = resolveNullStream(stream);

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
    const cudaError_t resolvedDevErr = sd::cudaStreamGetDeviceCompat(allocStream, &resolvedDev);
    if (resolvedDevErr != cudaSuccess) {
      DebugHelper::clearExpectedCudaError(resolvedDevErr, "allocate: cudaStreamGetDevice failed");
      resolvedDev = -1;
    }
    if (resolvedDev != deviceId) allocStream = cudaStreamPerThread;
  }
#endif
  DSP_DIAG(STREAM_SYNC,
           "STREAM_ROUTE site=pool.allocate dev=%d resolved=%p final=%p",
           deviceId, (void*)resolveNullStream(stream), (void*)allocStream);

  // ─── Proactive soft-limit check ───────────────────────────────────────────
  // When enabled, check device usage BEFORE attempting local allocation.
  // If the device is above the soft-limit threshold, route to allocateFailover()
  // proactively. This prevents cumulative exhaustion from many small allocations
  // (e.g., DSP slot-by-slot warmup intermediates) that individually succeed
  // but collectively fill the GPU, racing past the watchdog's kill threshold.
  //
  // The capture region (tl_graphExecutionActive) never reaches this point: it returned a capture
  // workspace block or threw above, so failover here cannot run inside a capture.
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  const int softLimit = 0;  // no cross-placement failover in the DSP/ZLUDA path
#else
  int softLimit = softLimitPercent_.load(std::memory_order_relaxed);
#endif
  if (softLimit > 0) {
    // Proactive soft-limit routing moves allocations to ANOTHER GPU when the current
    // device is heavily loaded. On a single-GPU host (including APUs like DGX Spark),
    // there is no other GPU to route to, so skip proactive failover and attempt local
    // device allocation directly.
    int softLimitDeviceCount = 0;
    cudaError_t devCountErr = cudaGetDeviceCount(&softLimitDeviceCount);
    if (devCountErr != cudaSuccess) {
      DebugHelper::clearExpectedCudaError(devCountErr, "allocate: soft-limit cudaGetDeviceCount failed");
      softLimitDeviceCount = 0;
    }
    if (softLimitDeviceCount > 1) {
      size_t freeMem = 0, totalMem = 0;
      // No single expected code; this is a clean-baseline clear before the
      // soft-limit query, not a reaction to a specific checked call.
      DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
          "CudaMemoryPool::allocate: pending CUDA error before soft-limit query");
      cudaError_t memInfoErr = queryDeviceMemory(deviceId, freeMem, totalMem);
      if (memInfoErr == cudaSuccess && totalMem > 0) {
        double usagePercent = 100.0 * (1.0 - static_cast<double>(freeMem) / static_cast<double>(totalMem));
        if (usagePercent >= static_cast<double>(softLimit)) {
          if (sd::Environment::getInstance().isVerbose()) {
            sd_printf("CudaMemoryPool::allocate: Proactive failover — device %d at %.1f%% usage "
                      "(soft limit %d%%), routing %zu bytes to another device\n",
                      deviceId, usagePercent, softLimit, size);
          }
          // skipSameDeviceRetry=true: route to another GPU without retrying locally.
          // allowHostFallback=false: if no other GPU has room, return nullptr and fall
          // through to the local GPU attempt below instead of diverting to pinned host
          // memory (and throwing on the pinned host limit) before trying local VRAM.
          auto result = allocateFailover(size, deviceId, actualDeviceId,
                                         /*skipSameDeviceRetry=*/true, allocStream,
                                         /*allowHostFallback=*/false);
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
  }

  // ─── Per-device cap (MemoryCounter device limit) ──────────────────────────
  // The configured cap (Environment::setDeviceLimit; DeviceMemoryManager writes its
  // cap through to it) is checked BEFORE allocating, against the bytes the caller
  // will charge to MemoryCounter (cappedCharge; allocations that are never charged
  // are not capped). A request that would push this device's charged buffers past
  // its cap goes to another device first (peers directly), then to host-resident
  // memory once every device is exhausted. When nothing can take it, that is a
  // genuine out-of-memory and it is reported as one.
  if (cappedCharge > 0 && !MemoryCounter::getInstance().validateDevice(deviceId, cappedCharge)) {
    const long long capBytes = static_cast<long long>(MemoryCounter::getInstance().deviceLimit(deviceId));
    const long long chargedBytes = static_cast<long long>(MemoryCounter::getInstance().allocatedDevice(deviceId));
    DSP_DIAG(MEMORY, "DEVICE_CAP_EXCEEDED: dev=%d charged=%lld + charge=%lld > cap=%lld — failover",
             deviceId, chargedBytes, static_cast<long long>(cappedCharge), capBytes);
    void* result = allocateFailover(size, deviceId, actualDeviceId,
                                    /*skipSameDeviceRetry=*/true, allocStream);
    restoreDevice();
    if (result == nullptr) {
      std::string message = "CUDA out of memory: device " + std::to_string(deviceId) + " is at its cap (charged=" +
                            std::to_string(chargedBytes) + " cap=" + std::to_string(capBytes) +
                            " requested=" + std::to_string(cappedCharge) +
                            ") and no other device or host memory could take the allocation";
      THROW_EXCEPTION(message.c_str());
    }
    return result;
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
    DebugHelper::clearExpectedCudaError(err, "allocate: ZLUDA cudaMalloc failed");
    restoreDevice();
    return nullptr;
#else
    void* ptr = nullptr;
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
    DebugHelper::clearExpectedCudaError(err, "allocate: ZLUDA fallback cudaMalloc failed");
    restoreDevice();
    return nullptr;
#else
    void* ptr = nullptr;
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
  // Not reached in the capture region (see the INVARIANT note above); skipped when unbounded
  // (-1 default: a single atomic load, zero behavioral change for every existing
  // caller — the whole regression surface is off unless a bound is explicitly set
  // via Nd4j.getEnvironment().setMaxDeviceMemory() or SD_MAX_DEVICE_BYTES).
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  const int64_t deviceBudget = -1;  // preserve ROCm stream/device placement
#else
  const int64_t deviceBudget = Environment::getInstance().maxDeviceMemory();
#endif
  if (deviceBudget > 0 && poolInitialized_[deviceId]) {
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
  // Use allocStream, resolved above from the caller's stream: null becomes the DSP execution stream,
  // else the LaunchContext stream (resolveNullStream), and a stream of another device is replaced by
  // cudaStreamPerThread. The capture region never reaches here: its workspace branch returns or throws.
  // Callers that need a specific compute stream (e.g., Workspace.cu) should resolve
  // it themselves before calling allocate(). We intentionally do NOT auto-detect the
  // stream here because it would cause recursive ContextBuffers initialization:
  // CudaMemoryPool::allocate() -> LaunchContext::defaultContext() -> getCudaStream()
  // -> ContextBuffers::initialize() -> CudaMemoryPool::allocate() -> ...
  cudaError_t err = streamOrderedMalloc(&ptr, size, allocStream);

#if !defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  if (err == cudaErrorNotSupported) {
    // CUDA-ABI compatibility runtimes may implement cudaMalloc/cudaFree without
    // stream-ordered allocation. Preserve device placement with a tracked direct
    // allocation instead of treating a missing API as memory pressure.
    DebugHelper::clearExpectedCudaError(err, "allocate: streamOrderedMalloc not supported");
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

    // A pending device fault surfaces here as the allocation's error. No retry,
    // trim or failover can succeed on this context, so report the fault itself.
    if (isContextFatalCudaError(err)) {
      restoreDevice();
      throwContextFatalAllocationError("CudaMemoryPool::allocate", deviceId, size, err);
    }

    // cudaMallocAsync failure places an error both on the host-side sticky state
    // AND on the stream.  We must clear both before retrying.
    DebugHelper::clearExpectedCudaError(err, "allocate: streamOrderedMalloc failed (host-side)");
    bool allocStreamSynced = false;
    if (allocStream != nullptr) {
      // The caller's own allocation stream, through the same admission as every reclaim sync: a stream another
      // thread has claimed for capture is never synchronized here (ruling D1). Our own capture returned above.
      cudaError_t allocStreamSyncErr = cudaSuccess;
      const StreamSyncOutcome outcome = syncStreamAdmitted(captureClaim_, allocStream, false, &allocStreamSyncErr);
      if (outcome == StreamSyncOutcome::Claimed) {
        reportPoolStreamFault(cudaErrorStreamCaptureUnsupported, "CudaMemoryPool::allocate", deviceId, allocStream,
                              "the allocation stream is capture-claimed, not synchronized");
      } else if (outcome == StreamSyncOutcome::SyncFailed) {
        reportDirtyStreamFailure(allocStreamSyncErr, "CudaMemoryPool::allocate", deviceId, allocStream,
                                 "cudaStreamSynchronize(allocStream) failed");
      } else {
        allocStreamSynced = true;
      }
    }

    // STREAM MISMATCH FIX: The most common cause of cudaMallocAsync failure is
    // that memory was freed on a different stream (e.g., execStream) than the
    // allocation stream (nullptr/stream 0). The pool can't reuse freed memory
    // across streams without synchronization. Sync dirty free streams and retry
    // BEFORE going to the heavyweight allocateFailover path.
    {
      // Reclaim what THIS thread freed (plus the pool's allocation stream). Streams other threads freed on
      // stay tracked for their owners and claimed streams are never synchronized: a foreign host sync could
      // invalidate a capture the owner has begun on the stream since (INC-d7726c13d4fd). Our own stream
      // was synchronized above.
      const DirtyReclaim reclaim = reclaimDirtyStreams(dirtyFreeStreams_[deviceId], dirtyStreamsMutex_[deviceId],
                                                       captureClaim_, deviceId,
                                                       allocStreamSynced ? &allocStream : nullptr,
                                                       "CudaMemoryPool::allocate");
      if (reclaim.synced > 0) {
        // No single expected code (several streams were synced above).
        DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
            "CudaMemoryPool::allocate: pending CUDA error after dirty-stream sync");
        ptr = nullptr;
        err = streamOrderedMalloc(&ptr, size, allocStream);
        if (err == cudaSuccess && ptr != nullptr) {
          recordDiagnosticPoolAllocation(ptr, size, deviceId, "allocate-retry-dirty-stream");
          restoreDevice();
          return ptr;  // Success after stream sync — no failover needed
        }
        DebugHelper::clearExpectedCudaError(err, "allocate: streamOrderedMalloc retry (dirty-stream) failed");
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
      // No single expected code; establish a clean baseline before this retry.
      DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
          "CudaMemoryPool::allocate: pending CUDA error before per-thread-stream retry");
      ptr = nullptr;
      cudaError_t perThreadErr = streamOrderedMalloc(&ptr, size, cudaStreamPerThread);
      if (perThreadErr == cudaSuccess && ptr != nullptr) {
        recordDiagnosticPoolAllocation(ptr, size, deviceId, "allocate-retry-per-thread");
        restoreDevice();
        return ptr;
      }
      DebugHelper::clearExpectedCudaError(perThreadErr, "allocate: streamOrderedMalloc retry (per-thread) failed");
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
                                       bool skipSameDeviceRetry, cudaStream_t consumerStream,
                                       bool allowHostFallback) {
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
  // be exactly what this allocation needs.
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
  // No single expected code here (this is a pre-query baseline, not a reaction
  // to a specific checked call).
  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
      "CudaMemoryPool::allocateFailover: pending CUDA error before cudaMemGetInfo");
  auto memInfoErr = queryDeviceMemory(currentDeviceId, currentFreeMem, currentTotalMem);
  if (memInfoErr != cudaSuccess) {
    sd_printf("CudaMemoryPool::allocateFailover: cudaMemGetInfo FAILED on device %d: %s (error %d)\n",
              currentDeviceId, cudaGetErrorString(memInfoErr), static_cast<int>(memInfoErr));
    DebugHelper::clearExpectedCudaError(memInfoErr, "allocateFailover: cudaMemGetInfo failed");
    if (isContextFatalCudaError(memInfoErr)) {
      if (prevDev >= 0 && prevDev != currentDeviceId) cudaSetDevice(prevDev);
      throwContextFatalAllocationError(kWho, currentDeviceId, size, memInfoErr);
    }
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

  if (prevDev >= 0 && prevDev != currentDeviceId) {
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
    DebugHelper::clearExpectedCudaError(err, "allocateFailover: streamOrderedMalloc after trim failed");

    // No raw cudaMalloc fallback here: the cudaMallocAsync above already reuses the
    // driver memory released by trimPool(). If it still failed, fall through to other
    // devices rather than introducing a non-pool (cudaMalloc) allocation that bypasses
    // pool stats and needs special cudaFree routing.
    if (retryNeedRestore) {
      const cudaError_t restoreRetryErr = cudaSetDevice(retryPrevDev);
      DebugHelper::clearExpectedCudaError(restoreRetryErr, "allocateFailover: cudaSetDevice restore failed");
    }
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
      [this, currentDeviceId, size](int d, size_t& freeMem, size_t& totalMem, bool& isPeer) {
        isPeer = peerAccessEnabled_[currentDeviceId][d];
        // Honor a configured per-device MemoryCounter cap on EVERY candidate device
        // (peer and non-peer alike). When a test or operator caps multiple GPUs via
        // Environment::setDeviceLimit, an exhausted candidate must be skipped so
        // failover deterministically advances to another uncapped GPU or Step 3
        // (pinned host / OOM) without requiring manual device-exclusion workarounds.
        // Uncapped devices (deviceLimit(d) == 0) are unaffected.
        const LongType charge = tl_failoverCappedCharge > 0 ? tl_failoverCappedCharge
                                                             : static_cast<LongType>(size);
        auto& counter = MemoryCounter::getInstance();
        if (counter.deviceLimit(d) > 0 && !counter.validateDevice(d, charge)) {
          DSP_DIAG(MEMORY, "ALLOCATE_FAILOVER_CANDIDATE_SKIP: device=%d reason=device-cap charge=%lld peer=%d",
                   d, static_cast<long long>(charge), static_cast<int>(isPeer));
          return false;
        }
        cudaError_t setDeviceErr = cudaSetDevice(d);
        if (setDeviceErr != cudaSuccess) {
          DSP_DIAG(MEMORY,
                   "ALLOCATE_FAILOVER_CANDIDATE_SKIP: device=%d reason=cudaSetDevice-failed error=%d message=%s",
                   d, (int)setDeviceErr, cudaGetErrorString(setDeviceErr));
          DebugHelper::clearExpectedCudaError(setDeviceErr, "allocateFailover candidate: cudaSetDevice failed");
          return false;
        }

        // Trim this device's pool before checking free memory. Without trimming,
        // cudaMemGetInfo reports free memory MINUS pool reserved, which can be
        // much lower than actual available memory.
        if (supported_ && poolInitialized_[d]) {
          trimPool(d);
        }

        // No single expected code (trimPool above owns its own error handling).
        DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
            "CudaMemoryPool::allocateFailover: pending CUDA error before candidate cudaMemGetInfo");
        cudaError_t infoErr = queryDeviceMemory(d, freeMem, totalMem);
        if (infoErr != cudaSuccess) {
          DSP_DIAG(MEMORY,
                   "ALLOCATE_FAILOVER_CANDIDATE_SKIP: device=%d reason=cudaMemGetInfo-failed error=%d message=%s",
                   d, (int)infoErr, cudaGetErrorString(infoErr));
          DebugHelper::clearExpectedCudaError(infoErr, "allocateFailover candidate: cudaMemGetInfo failed");
          return false;
        }
        // Admission (10% margin + failover floor) is admitFailoverCandidate().
        return true;
      });
  if (prevDev >= 0) cudaSetDevice(prevDev);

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
        if (prevDev >= 0) cudaSetDevice(prevDev);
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
      DebugHelper::clearExpectedCudaError(setDeviceErr, "allocateFailover: cudaSetDevice(candidate) failed");
      continue;
    }

    if (isPeer) {
      // Peer device: ensure device d's default pool is initialized and has
      // cudaMemPoolSetAccess granted for currentDeviceId before issuing
      // streamOrderedMalloc. Without cudaMemPoolSetAccess, kernels on
      // currentDeviceId hit error 700 when accessing cudaMallocAsync pointers
      // allocated on peer device d.
      if (supported_ && !poolInitialized_[d]) {
        initializeForDevice(d);
      }
      if (peerAccessEnabled_[currentDeviceId][d]) {
        void* ptr = nullptr;
        cudaError_t err = streamOrderedMalloc(&ptr, size, cudaStreamPerThread);
        if (err == cudaSuccess && ptr != nullptr) {
          sd_debug("CudaMemoryPool::allocateFailover: Succeeded via pool on peer device %d for %zu bytes\n", d, size);
          if (actualDeviceId) *actualDeviceId = d;
          logFailoverChosenPeerDevice(kWho, failoverReason, currentDeviceId, d, size, candidate.freeMem);
          recordDiagnosticPoolAllocation(ptr, size, d, "allocate-failover-peer");
          if (prevDev >= 0) cudaSetDevice(prevDev);
          return ptr;
        }
        DSP_DIAG(MEMORY,
                 "ALLOCATE_FAILOVER_CANDIDATE_FAILED: device=%d kind=peer-device error=%d message=%s bytes=%zu",
                 d, (int)err, cudaGetErrorString(err), size);
        DebugHelper::clearExpectedCudaError(err, "allocateFailover: streamOrderedMalloc (peer) failed");
      } else {
        // Pool P2P access was unavailable for this pair; fall through to
        // host-resident managed allocation below so this device is still usable.
        isPeer = false;
      }
    }
    if (!isPeer) {
      // Non-peer device: use cudaMallocManaged for transparent UVA access.
      // Without P2P/NVLink, currentDeviceId's kernels cannot read device d's
      // memory directly, and migrating pages INTO currentDeviceId cannot work
      // either — this path only runs when currentDeviceId is FULL, so a
      // demand-paging fault has no evictable frames to migrate into (the
      // device is packed with unevictable cudaMallocAsync pool memory). The
      // driver then fails the fault and kills the context with error 700
      // (the bge [32x512] warmup OOM cascade / WS-O3).
      // The only residency BOTH devices can stably use is HOST: pin pages
      // there (preferred location CPU) and pre-establish the GPU mapping
      // (SetAccessedBy), so consumer kernels do PCIe reads with NO page
      // faults — pinned-host semantics with managed bookkeeping.
      // Because pages are host-resident (/dev/nvidia-uvm backed by system RAM),
      // enforce the same host-fallback budget as Step 3 so runaway allocations
      // cannot exhaust system RAM and trigger Linux OOM / kernel compaction bugs.
      const size_t hostFallbackLimit = pinnedHostBytesLimit_.load();
      const size_t hostFallbackUsed =
          pinnedHostBytesUsed_.load() + managedHostFailoverBytesUsed_.load();
      size_t managedHostGroupUsed = 0;
      const HostFallbackVerdict managedVerdict = checkHostFallbackLimits(
          kWho, currentDeviceId, size, hostFallbackUsed, hostFallbackLimit, &managedHostGroupUsed);
      if (managedVerdict != HostFallbackVerdict::ALLOWED) {
        DSP_DIAG(MEMORY,
                 "ALLOCATE_FAILOVER_CANDIDATE_FAILED: device=%d kind=managed-host-resident-budget-exceeded verdict=%d bytes=%zu hostFallbackUsed=%zu limit=%zu",
                 d, static_cast<int>(managedVerdict), size, hostFallbackUsed, hostFallbackLimit);
        continue;
      }
      void* ptr = nullptr;
      cudaError_t err = cudaMallocManaged(&ptr, size, cudaMemAttachGlobal);
      if (err == cudaSuccess && ptr != nullptr) {
        cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId);
        // Map the host-resident pages into both GPUs' page tables up front so
        // access never takes a fault-and-migrate path.
        cudaMemAdvise(ptr, size, cudaMemAdviseSetAccessedBy, currentDeviceId);
        cudaMemAdvise(ptr, size, cudaMemAdviseSetAccessedBy, d);
        // Populate host residency ordered on the CONSUMER stream. Switch back to
        // currentDeviceId first because consumerStream belongs to currentDeviceId
        // (and cudaStreamPerThread resolves against the thread's CURRENT device).
        cudaError_t consumerDevErr = cudaSetDevice(currentDeviceId);
        cudaError_t prefetchErr = consumerDevErr == cudaSuccess
                                      ? cudaMemPrefetchAsync(ptr, size, cudaCpuDeviceId, consumerStream)
                                      : consumerDevErr;
        if (prefetchErr != cudaSuccess) {
          DebugHelper::clearExpectedCudaError(prefetchErr, "allocateFailover: cudaMemPrefetchAsync failed");
          sd_printf("CudaMemoryPool::allocateFailover: prefetch enqueue failed on managed "
                    "fallback (host-resident, for device %d): %s — freeing and trying next candidate\n",
                    currentDeviceId, cudaGetErrorString(prefetchErr));
          cudaFree(ptr);  // fresh allocation, never handed out — no consumers to order against
          continue;
        }
        sd_debug("CudaMemoryPool::allocateFailover: Succeeded via cudaMallocManaged "
                  "(host-resident, mapped for device %d) for %zu bytes\n",
                  currentDeviceId, size);
        {
          std::lock_guard<std::mutex> lock(directAllocMutex_);
          directAllocations_[ptr] = size;
          managedHostFailoverAllocations_[ptr] = size;
        }
        managedHostFailoverBytesUsed_.fetch_add(size);
        if (actualDeviceId) *actualDeviceId = currentDeviceId;
        logFailoverChosenHostResident(kWho, failoverReason, "managed-host-resident", currentDeviceId, d,
                                      currentDeviceId, size, candidate.freeMem);
        if (prevDev >= 0) cudaSetDevice(prevDev);
        return ptr;
      }
      DSP_DIAG(MEMORY,
               "ALLOCATE_FAILOVER_CANDIDATE_FAILED: device=%d kind=managed-host-resident error=%d message=%s bytes=%zu",
               d, (int)err, cudaGetErrorString(err), size);
      DebugHelper::clearExpectedCudaError(err, "allocateFailover: cudaMallocManaged failed");
    }
  }
  if (prevDev >= 0) cudaSetDevice(prevDev);

  // Step 3: Fall back to pinned host memory
  // WARNING: Pinned host memory is accessible from GPU via UVA but at PCIe bandwidth.
  // actualDeviceId is set to currentDeviceId because CUDA operations from that device
  // can still access pinned host memory. The hostAllocations_ map tracks these pointers
  // and sizes for correct deallocation via cudaFreeHost.
  if (!allowHostFallback) {
    sd_debug("CudaMemoryPool::allocateFailover: Skipping pinned host fallback "
             "(peer-only proactive routing) on device %d for %zu bytes\n",
             currentDeviceId, size);
    return nullptr;
  }
  if (isUnifiedMemoryDevice(currentDeviceId)) {
    // On an APU / unified-memory SoC (DGX Spark GB10, Jetson, Grace-Hopper), host and
    // device share one physical memory pool. Failing over to cudaMallocHost cannot free
    // physical RAM and only burns page-locked memory against the 8 GB pinned-host cap.
    DSP_DIAG(MEMORY,
             "ALLOCATE_FAILOVER_SKIP_HOST_APU: reason=%s currentDevice=%d requestedBytes=%zu",
             failoverReason, currentDeviceId, size);
    sd_debug("CudaMemoryPool::allocateFailover: Skipping pinned host fallback on "
             "unified-memory/APU device %d for %zu bytes (host and device share physical RAM)\n",
             currentDeviceId, size);
    return nullptr;
  }

  // Check pinned host memory budget before allocating (include host-resident managed failover bytes)
  size_t limit = pinnedHostBytesLimit_.load();
  size_t currentUsage = pinnedHostBytesUsed_.load() + managedHostFailoverBytesUsed_.load();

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
  // No single expected code (multiple candidate devices were tried above).
  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
      "CudaMemoryPool::allocateFailover: pending CUDA error before pinned-host fallback");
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
  // Reachable unprotected (no try/catch) from ~DataBuffer() via deleteSpecial() ->
  // CudaMemoryPool::free() on every ordinary buffer teardown, not just process shutdown.
  // ~DataBuffer() is implicitly noexcept, so nothing in this function (or anything it
  // calls: deferDirectFree, streamOrderedFree, orderStreamAfter) may throw.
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

  // Record retirement BEFORE the capture/host/direct-allocation early returns.
  // A graph pin protects every allocation kind, not just async-pool memory.
  {
    std::lock_guard<std::mutex> lock(graphBakedMutex_);
    // D4 (ruling R3): tell any open capture free window that its owner gave this address up. Count the owner's release REQUEST, never the physical
    // free: another plan's pin may defer the free (freeRequested below), but the address is abandoned the moment the owner asks, and that pin can vanish.
    // Placed BEFORE the pin-defer return and BEFORE the capture-time skip below, and it must stay there (moving it below either defeats R3).
    // Empty registry (every non-capture free) is one predictable branch inside a lock this path already holds.
    if (!freeWindows_.empty()) noteReleaseLocked(ptr);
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
  bool matchedHostAlloc = false;
  size_t matchedHostSize = 0;
  try {
    std::lock_guard<std::mutex> lock(fallbackAllocMutex_);
    auto hostIt = hostAllocations_.find(ptr);
    if (hostIt != hostAllocations_.end()) {
      matchedHostAlloc = true;
      matchedHostSize = hostIt->second;
      hostAllocations_.erase(hostIt);
      pinnedHostBytesUsed_.fetch_sub(matchedHostSize);
    } else {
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
  if (matchedHostAlloc) {
    if (sd::Environment::getInstance().isDebug() || sd::Environment::getInstance().isVerbose()) {
      sd_printf("CudaMemoryPool::free: Freed pinned host memory %p (%zu bytes)\n", ptr, matchedHostSize);
    }

    // Switch to the consumer's device BEFORE resolving the stream and creating
    // the ordering event. Otherwise a GC/finalizer thread on device 0 freeing a
    // device-1 pinned failover buffer creates an event on device 0 and fails to
    // record it on device 1's stream (cudaErrorInvalidResourceHandle), falling
    // back to immediate cudaFreeHost while device-1 kernels are still reading it.
    int hostSavedDev = -1;
    cudaError_t hostCtxErr = cudaGetDevice(&hostSavedDev);
    if (hostCtxErr != cudaSuccess) {
      DebugHelper::clearExpectedCudaErrorNoexcept(hostCtxErr, "CudaMemoryPool::free(host): context destroyed");
      return;
    }
    const bool hostNeedRestore = (deviceId >= 0 && hostSavedDev != deviceId);
    if (hostNeedRestore) {
      cudaError_t hostSetErr = cudaSetDevice(deviceId);
      if (hostSetErr != cudaSuccess) {
        DebugHelper::clearExpectedCudaErrorNoexcept(hostSetErr, "CudaMemoryPool::free(host): cudaSetDevice failed");
        immediateDirectFree(ptr, matchedHostSize, /*deviceId=*/-1, /*isHostAlloc=*/true);
        return;
      }
    }
    cudaStream_t hostOrderStream = resolveNullStream(resolveCaptureStream(stream));
#if !defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
    if (deviceId >= 0 && hostOrderStream != nullptr && hostOrderStream != cudaStreamPerThread) {
      int streamDev = -1;
      const cudaError_t streamDevErr = sd::cudaStreamGetDeviceCompat(hostOrderStream, &streamDev);
      if (streamDevErr != cudaSuccess) {
        DebugHelper::clearExpectedCudaErrorNoexcept(streamDevErr, "CudaMemoryPool::free(host): cudaStreamGetDevice failed");
        streamDev = -1;
      }
      if (streamDev != deviceId) hostOrderStream = cudaStreamPerThread;
    }
#endif
    deferDirectFree(ptr, matchedHostSize, deviceId, /*isHostAlloc=*/true, hostOrderStream);
    if (hostNeedRestore) cudaSetDevice(hostSavedDev);
    return;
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
    DebugHelper::clearExpectedCudaErrorNoexcept(contextCheck, "CudaMemoryPool::free: context destroyed");
    return;
  }

  // Ensure we're on the correct device for the free. cudaFreeAsync with a stream
  // from a different device than the allocation can fail silently for non-P2P GPUs.
  // This mirrors the save/restore pattern in allocate().
  bool needDeviceRestore = (deviceId >= 0 && savedDev != deviceId);
  if (needDeviceRestore) {
    cudaError_t setDevErr = cudaSetDevice(deviceId);
    if (setDevErr != cudaSuccess) {
      DebugHelper::clearExpectedCudaErrorNoexcept(setDevErr, "CudaMemoryPool::free: cudaSetDevice failed");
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
    const cudaError_t freeResolvedDevErr = sd::cudaStreamGetDeviceCompat(freeStream, &resolvedDev);
    if (freeResolvedDevErr != cudaSuccess) {
      DebugHelper::clearExpectedCudaErrorNoexcept(freeResolvedDevErr,
          "CudaMemoryPool::free: cudaStreamGetDevice failed");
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
        const bool freeCapturing = DebugHelper::streamIsBeingCaptured(&freeStream);
        cudaError_t orderErr = freeCapturing ? cudaErrorStreamCaptureUnsupported
                                              : orderStreamAfter(freeStream, s);
        if (orderErr != cudaSuccess) {
          if (orderErr != cudaErrorStreamCaptureUnsupported) {
            DebugHelper::clearExpectedCudaErrorNoexcept(orderErr,
                "CudaMemoryPool::free: orderStreamAfter failed");
          }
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
        // The dedicated allocation stream is never captured: any thread may reclaim it.
        trackDirtyStream(dirtyFreeStreams_[trackDevice], dirtyStreamsMutex_[trackDevice], s, kSharedDirtyOwner);
#endif
      } else {
        // Clear and leak rather than risk a context-corrupting cudaFree on pool memory.
        DebugHelper::clearExpectedCudaErrorNoexcept(err, "CudaMemoryPool::free: allocateDirect leaked (orderStream dirty)");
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
    bool isManagedHostFailover = false;
    size_t freedSize = 0;
    {
      std::lock_guard<std::mutex> lock(directAllocMutex_);
      auto directIt = directAllocations_.find(ptr);
      if (directIt != directAllocations_.end()) {
        isDirect = true;
        freedSize = directIt->second;
        directAllocations_.erase(directIt);
        auto managedIt = managedHostFailoverAllocations_.find(ptr);
        if (managedIt != managedHostFailoverAllocations_.end()) {
          isManagedHostFailover = true;
          managedHostFailoverAllocations_.erase(managedIt);
        }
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
      // cascade). NO host sync here (WS-N mandate): defer the free
      // behind an event recorded on the consumer stream; it is reaped by
      // drainDeferredDirectFrees() once cudaEventQuery reports completion.
      deferDirectFree(ptr, freedSize, deviceId, /*isHostAlloc=*/false, freeStream, isManagedHostFailover);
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
    const bool capturing = DebugHelper::streamIsBeingCaptured(&freeStream);
    if (capturing) {
      if (sd::Environment::getInstance().isDebug()) {
        sd_printf("CudaMemoryPool::free: DEFER ptr=%p dev=%d stream=%p — CUDA capture active; "
                  "individual free owned by capture workspace, released after capture\n",
                  ptr, deviceId, (void*)freeStream);
      }
      if (needDeviceRestore) cudaSetDevice(savedDev);
      return;
    }
    cudaError_t err = streamOrderedFree(ptr, freeStream);
#if !defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
    // Slow error recovery for cross-device / peer-failover frees where the caller
    // passed the requested deviceId rather than the pointer's physical device.
    // Querying cudaPointerGetAttributes only on error keeps the fast path free
    // of extra driver calls.
    if (err != cudaSuccess) {
      cudaPointerAttributes attrs{};
      const cudaError_t attrErr = cudaPointerGetAttributes(&attrs, ptr);
      if (attrErr == cudaSuccess && attrs.type == cudaMemoryTypeDevice &&
          attrs.device >= 0 && attrs.device < MAX_DEVICES && attrs.device != deviceId) {
        DebugHelper::clearExpectedCudaErrorNoexcept(err, "CudaMemoryPool::free: cross-device retry");
        if (cudaSetDevice(attrs.device) == cudaSuccess) {
          cudaError_t retryErr = streamOrderedFree(ptr, cudaStreamPerThread);
          if (retryErr == cudaSuccess) {
            eraseDiagnosticPoolAllocation(ptr);
            thread_local DirtyOwnerGuard tl_dirtyOwnerGuard{dirtyFreeStreams_, dirtyStreamsMutex_, MAX_DEVICES};
            (void)tl_dirtyOwnerGuard;
            trackDirtyStream(dirtyFreeStreams_[attrs.device], dirtyStreamsMutex_[attrs.device],
                             cudaStreamPerThread, allocationThreadGeneration);
            cudaSetDevice(savedDev);
            return;
          }
          err = retryErr;
        }
        cudaSetDevice(needDeviceRestore ? savedDev : deviceId);
      } else if (attrErr != cudaSuccess) {
        DebugHelper::clearExpectedCudaErrorNoexcept(attrErr, "CudaMemoryPool::free: cudaPointerGetAttributes failed");
      }
    }
#endif
    if (err == cudaSuccess) {
      eraseDiagnosticPoolAllocation(ptr);
#if !defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
      // Tag the stream with this thread: only this thread host-syncs it (INC-d7726c13d4fd).
      // The guard drops the tag on cudaStreamPerThread when the thread exits.
      thread_local DirtyOwnerGuard tl_dirtyOwnerGuard{dirtyFreeStreams_, dirtyStreamsMutex_, MAX_DEVICES};
      (void)tl_dirtyOwnerGuard;
      int trackDevice = (deviceId >= 0 && deviceId < MAX_DEVICES) ? deviceId : 0;
      trackDirtyStream(dirtyFreeStreams_[trackDevice], dirtyStreamsMutex_[trackDevice], freeStream,
                       allocationThreadGeneration);  // nullptr (stream 0) is valid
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
    DebugHelper::clearExpectedCudaErrorNoexcept(err, "CudaMemoryPool::free: cudaFreeAsync failed (leaked)");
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

static std::atomic<int> g_activeCudaCaptureClaims{0};

bool cudaMemoryPoolHasActiveCaptureClaims() noexcept {
  return g_activeCudaCaptureClaims.load(std::memory_order_acquire) > 0;
}

void CudaMemoryPool::claimCaptureStream(int deviceId, cudaStream_t stream) {
  if (deviceId < 0 || deviceId >= MAX_DEVICES) {
    reportPoolStreamFault(cudaErrorInvalidDevice, "CudaMemoryPool::claimCaptureStream", deviceId, stream,
                          "the device index is outside the pool's range; the capture must not begin");
    THROW_EXCEPTION("CudaMemoryPool::claimCaptureStream: the device index is outside the pool's range");
    return;
  }
  if (const StreamSyncAdmission* held = StreamSyncAdmission::heldByThisThread()) {
    // This thread is inside an admitted pool host sync. The wait below ends when every admitted sync of the stream
    // has returned, and one of them would be this thread's own (or, for another stream, a cycle through the other
    // claimer), so it could never end. Fail closed: no wait, no claim inserted, the capture must not begin.
    {
      std::lock_guard<std::mutex> lock(captureClaim_.mutex);
      captureClaim_.reentrantClaimFaults++;
    }
    reportPoolStreamFault(cudaErrorInvalidValue, "CudaMemoryPool::claimCaptureStream", deviceId, stream,
                          held->key().first == stream
                              ? "refused: the claiming thread is inside a pool host sync of this very stream"
                              : "refused: the claiming thread is inside a pool host sync of another stream");
    THROW_EXCEPTION("CudaMemoryPool::claimCaptureStream: called from inside a pool host sync; refused instead of waiting");
    return;
  }
  const StreamKey key = streamKeyFor(stream);
  bool nested = false;
  {
    std::unique_lock<std::mutex> lock(captureClaim_.mutex);
    // Claim first: from this insertion on no reader admits the stream. Then wait for the readers admitted
    // before it. The in-flight count of the key can only fall from here, so the wait ends when the syncs
    // already running have returned; the claimer calls no CUDA API and the wait has no deadline.
    nested = captureClaim_.claims[key]++ > 0;
    g_activeCudaCaptureClaims.fetch_add(1, std::memory_order_acq_rel);
    captureClaim_.drained.wait(lock, [this, &key]() {
      return captureClaim_.inFlight.find(key) == captureClaim_.inFlight.end();
    });
  }
  if (nested) {
    reportPoolStreamFault(cudaErrorStreamCaptureUnmatched, "CudaMemoryPool::claimCaptureStream", deviceId, stream,
                          "the stream is already capture-claimed (nested claim)");
  }
}

int CudaMemoryPool::releaseCaptureStream(int deviceId, cudaStream_t stream) noexcept {
  const char* const site = "CudaMemoryPool::releaseCaptureStream";
  if (deviceId < 0 || deviceId >= MAX_DEVICES) {
    reportPoolStreamFault(cudaErrorInvalidDevice, site, deviceId, stream, "the device index is outside the pool's range");
    return -1;
  }
  const StreamKey key = streamKeyFor(stream);
  int remaining = -1;
  try {
    std::lock_guard<std::mutex> lock(captureClaim_.mutex);
    auto it = captureClaim_.claims.find(key);
    if (it != captureClaim_.claims.end()) {
      g_activeCudaCaptureClaims.fetch_sub(1, std::memory_order_acq_rel);
      remaining = it->second - 1;
      if (remaining <= 0) {
        captureClaim_.claims.erase(it);
        remaining = 0;
      } else {
        it->second = remaining;
      }
    }
  } catch (...) {
    remaining = -1;
  }
  if (remaining == 0 && stream != cudaStreamPerThread) {
    // The capturing thread owns the stream: hand it the pending free so it can reclaim it once the capture is over.
    try {
      std::lock_guard<std::mutex> lock(dirtyStreamsMutex_[deviceId]);
      auto entry = dirtyFreeStreams_[deviceId].find(stream);
      if (entry != dirtyFreeStreams_[deviceId].end() &&
          std::find(entry->second.begin(), entry->second.end(), allocationThreadGeneration) == entry->second.end()) {
        entry->second.push_back(allocationThreadGeneration);
      }
    } catch (...) {
    }
  }
  if (remaining < 0) {
    reportPoolStreamFault(cudaErrorStreamCaptureUnmatched, site, deviceId, stream, "release without a matching claim");
  } else if (remaining > 0) {
    reportPoolStreamFault(cudaErrorStreamCaptureUnmatched, site, deviceId, stream,
                          "a claim outlives its release (nested claim depth left)");
  }
  return remaining;
}

CudaDirtyStreamStats CudaMemoryPool::getDirtyStreamStats(int deviceId) {
  CudaDirtyStreamStats stats;
  {
    std::lock_guard<std::mutex> lock(captureClaim_.mutex);
    stats.claimed = captureClaim_.claims.size();
    for (const auto& entry : captureClaim_.inFlight) stats.inFlight += static_cast<size_t>(entry.second);
    stats.skippedClaimed = captureClaim_.skippedClaimed;
    stats.skippedCapturing = captureClaim_.skippedCapturing;
    stats.claimFaults = captureClaim_.reentrantClaimFaults;
  }
  if (deviceId >= 0 && deviceId < MAX_DEVICES) {
    std::lock_guard<std::mutex> lock(dirtyStreamsMutex_[deviceId]);
    stats.tracked = dirtyFreeStreams_[deviceId].size();
  }
  return stats;
}

bool CudaMemoryPool::isDirtyStreamTracked(int deviceId, cudaStream_t stream) {
  if (deviceId < 0 || deviceId >= MAX_DEVICES) return false;
  std::lock_guard<std::mutex> lock(dirtyStreamsMutex_[deviceId]);
  return dirtyFreeStreams_[deviceId].find(stream) != dirtyFreeStreams_[deviceId].end();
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

  // trimPool() is reachable unprotected (no try/catch) from ~NativeDynamicShapePlan() via
  // platformFreePlanResources() and platformFreeCaptureWorkspace() (both implicitly noexcept
  // destructor paths), as well as from live cleanup call sites (evictLruGraphs,
  // proactivePreCaptureMemoryCleanup) that already tolerate a trim failure without aborting the
  // op. Every clearExpectedCudaError in this function must therefore never throw.
  int prevDevice = 0;
  cudaError_t getDevErr = cudaGetDevice(&prevDevice);
  if (getDevErr != cudaSuccess) {
    DebugHelper::clearExpectedCudaErrorNoexcept(getDevErr, "trimPool: cudaGetDevice failed");
    return;
  }
  if (prevDevice != deviceId) {
    cudaError_t setDevErr = cudaSetDevice(deviceId);
    if (setDevErr != cudaSuccess) {
      DebugHelper::clearExpectedCudaErrorNoexcept(setDevErr, "trimPool: cudaSetDevice failed");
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

  // Reclaim the stream-ordered frees THIS thread issued, plus the pool's own allocation stream.
  // free() tags each stream it frees on with the freeing thread (dirtyFreeStreams_[deviceId]); a
  // stream another thread freed on is retained for that thread and reported, and a stream claimed
  // for capture is never synchronized (claimCaptureStream): a host sync of a capturing stream is
  // illegal and invalidates the capture (INC-d7726c13d4fd).
  reclaimDirtyStreams(dirtyFreeStreams_[deviceId], dirtyStreamsMutex_[deviceId], captureClaim_, deviceId, nullptr,
                      "CudaMemoryPool::trimPool");
  // Log pool state before trim when verbose/debug
  size_t preUsed = 0, preReserved = 0;
  cudaMemPoolGetAttribute(pools_[deviceId], cudaMemPoolAttrUsedMemCurrent, &preUsed);
  cudaMemPoolGetAttribute(pools_[deviceId], cudaMemPoolAttrReservedMemCurrent, &preReserved);

  cudaError_t trimErr = cudaMemPoolTrimTo(pools_[deviceId], 0);
  if (trimErr != cudaSuccess) {
    // Clear the sticky error so callers (e.g. cudaStreamCreate) don't pick it up.
    DebugHelper::clearExpectedCudaErrorNoexcept(trimErr, "trimPool: cudaMemPoolTrimTo failed");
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
    DebugHelper::clearExpectedCudaError(getDevErr, "trimPoolOnStream: cudaGetDevice failed");
    return;
  }

  if (prevDevice != deviceId) {
    cudaError_t setDevErr = cudaSetDevice(deviceId);
    if (setDevErr != cudaSuccess) {
      DebugHelper::clearExpectedCudaError(setDevErr, "trimPoolOnStream: cudaSetDevice failed");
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

  // Sync the provided stream first (caller expects this stream's work to complete). The caller owns it
  // and must not be capturing on it: a stream another thread has claimed for capture, or one that reports
  // capturing, is NOT synchronized (a host sync of a capturing stream invalidates the capture) and the
  // misuse is recorded in the error context.
  const char* const site = "CudaMemoryPool::trimPoolOnStream";
  bool explicitStreamSynced = false;
  if (stream != nullptr) {
    cudaError_t err = cudaSuccess;
    switch (syncStreamAdmitted(captureClaim_, stream, true, &err)) {
      case StreamSyncOutcome::Claimed:
        reportPoolStreamFault(cudaErrorStreamCaptureUnsupported, site, deviceId, stream,
                              "the requested stream is capture-claimed, not synchronized");
        break;
      case StreamSyncOutcome::Capturing:
        reportPoolStreamFault(cudaErrorStreamCaptureUnsupported, site, deviceId, stream,
                              "the requested stream is capturing, not synchronized");
        break;
      case StreamSyncOutcome::QueryFailed:
        reportDirtyStreamFailure(err, site, deviceId, stream, "cudaStreamIsCapturing failed");
        break;
      case StreamSyncOutcome::SyncFailed:
        reportDirtyStreamFailure(err, site, deviceId, stream, "cudaStreamSynchronize failed");
        break;
      case StreamSyncOutcome::Synced:
        explicitStreamSynced = true;
        break;
    }
  }

  // Then reclaim the dirty streams this thread owns (owner-tagged and claim-aware, see trimPool); frees
  // other threads issued stay tracked for them. When stream==nullptr the explicit sync above is skipped and
  // nullptr entries (default stream frees from destructors) are reclaimed here.
  int numDirtySynced = reclaimDirtyStreams(dirtyFreeStreams_[deviceId], dirtyStreamsMutex_[deviceId], captureClaim_,
                                           deviceId, explicitStreamSynced ? &stream : nullptr, site)
                           .synced;

  // Diagnostic: pool state AFTER sync, BEFORE trim
  size_t postSyncUsed = 0, postSyncReserved = 0;
  if (DSP_DIAG_ENABLED(MEMORY)) {
    cudaMemPoolGetAttribute(pools_[deviceId], cudaMemPoolAttrUsedMemCurrent, &postSyncUsed);
    cudaMemPoolGetAttribute(pools_[deviceId], cudaMemPoolAttrReservedMemCurrent, &postSyncReserved);
  }

  // Trim to release unused reserved memory back to the device
  cudaError_t trimErr = cudaMemPoolTrimTo(pools_[deviceId], 0);
  if (trimErr != cudaSuccess) {
    DebugHelper::clearExpectedCudaError(trimErr, "trimPoolOnStream: cudaMemPoolTrimTo failed");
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
#if defined(__linux__)
        if (!sd::cpuReleaseLargePrimaryBufferIfMapped(host)) {
          RELEASE(host, nullptr);
        }
#else
        RELEASE(host, nullptr);
#endif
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

// ─── Capture free windows (D4) ─────────────────────────────────────────────
// Lock discipline: every function below takes graphBakedMutex_ only, never while holding the workspace ledger's mutex and
// never around another lock, so no new lock-order edge exists (free() already holds graphBakedMutex_ across DSP_DIAG).

void CudaMemoryPool::noteReleaseLocked(const void* ptr) noexcept {
  const auto key = reinterpret_cast<std::uintptr_t>(ptr);
  for (CaptureFreeWindow* window : freeWindows_) {
    auto& watched = window->watched_;
    auto it = std::lower_bound(watched.begin(), watched.end(), key);
    if (it == watched.end() || *it != key) continue;
    const std::size_t index = static_cast<std::size_t>(it - watched.begin());
    if (window->released_[index] != 0) continue;
    window->released_[index] = 1;
    ++window->releasedCount_;
    DSP_DIAG(MEMORY, "SEAL_WINDOW released watched ptr=%p released=%zu/%zu", ptr, window->releasedCount_, watched.size());
  }
}

void CudaMemoryPool::noteStorageRelease(const void* base, std::size_t bytes) noexcept {
  if (base == nullptr || bytes == 0 || openFreeWindowCount_.load(std::memory_order_relaxed) == 0) return;
  const auto lo = reinterpret_cast<std::uintptr_t>(base);
  const auto hi = lo + bytes;
  std::lock_guard<std::mutex> lock(graphBakedMutex_);
  for (CaptureFreeWindow* window : freeWindows_) {
    auto& watched = window->watched_;
    for (auto it = std::lower_bound(watched.begin(), watched.end(), lo); it != watched.end() && *it < hi; ++it) {
      const std::size_t index = static_cast<std::size_t>(it - watched.begin());
      if (window->released_[index] != 0) continue;
      window->released_[index] = 1;
      ++window->releasedCount_;
      DSP_DIAG(MEMORY, "SEAL_WINDOW released watched ptr=%p via workspace backing [%p,+%zu)",
               reinterpret_cast<void*>(*it), base, bytes);
    }
  }
}

void CudaMemoryPool::watchFreeWindow(CaptureFreeWindow& window, std::vector<std::uintptr_t>&& addresses) {
  std::sort(addresses.begin(), addresses.end());
  addresses.erase(std::unique(addresses.begin(), addresses.end()), addresses.end());
  // Build the merged set outside the lock (only the owning thread ever changes watched_'s SIZE, so reading it here is
  // race-free). Inside the lock the merge only writes into reserved capacity: no allocation under the mutex.
  std::vector<std::uintptr_t> merged;
  std::vector<std::uint8_t> flags;
  merged.reserve(window.watched_.size() + addresses.size());
  flags.reserve(window.watched_.size() + addresses.size());
  {
    std::lock_guard<std::mutex> lock(graphBakedMutex_);
    std::size_t i = 0, j = 0, released = 0;
    while (i < window.watched_.size() || j < addresses.size()) {
      if (j == addresses.size() || (i < window.watched_.size() && window.watched_[i] <= addresses[j])) {
        const bool same = j < addresses.size() && window.watched_[i] == addresses[j];
        merged.push_back(window.watched_[i]);
        flags.push_back(window.released_[i]);
        released += window.released_[i];
        ++i;
        if (same) ++j;
      } else {
        merged.push_back(addresses[j++]);
        flags.push_back(0);
      }
    }
    // The registry push is the only step here that can throw; do it before any state changes (strong guarantee).
    if (!window.open_) freeWindows_.push_back(&window);
    window.watched_.swap(merged);
    window.released_.swap(flags);
    window.releasedCount_ = released;
    if (!window.open_) {
      window.open_ = true;
      openFreeWindowCount_.fetch_add(1, std::memory_order_relaxed);
    }
  }
  // merged/flags now hold the superseded vectors and are freed here, outside the lock.
}

void CudaMemoryPool::unwatchFreeWindow(CaptureFreeWindow& window) noexcept {
  std::lock_guard<std::mutex> lock(graphBakedMutex_);
  auto it = std::find(freeWindows_.begin(), freeWindows_.end(), &window);
  if (it != freeWindows_.end()) {
    freeWindows_.erase(it);
    openFreeWindowCount_.fetch_sub(1, std::memory_order_relaxed);
  }
  window.open_ = false;
}

std::size_t CudaMemoryPool::freeWindowReleasedCount(const CaptureFreeWindow& window) const {
  std::lock_guard<std::mutex> lock(graphBakedMutex_);
  return window.releasedCount_;
}

std::size_t CudaMemoryPool::freeWindowCopyReleased(const CaptureFreeWindow& window, void** out, std::size_t max) const {
  std::lock_guard<std::mutex> lock(graphBakedMutex_);
  std::size_t copied = 0;
  for (std::size_t i = 0; i < window.watched_.size() && copied < max; ++i) {
    if (window.released_[i] != 0) out[copied++] = reinterpret_cast<void*>(window.watched_[i]);
  }
  return copied;
}

void CaptureFreeWindow::watch(std::vector<std::uintptr_t>&& addresses) {
  CudaMemoryPool::getInstance().watchFreeWindow(*this, std::move(addresses));
}
void CaptureFreeWindow::close() noexcept {
  if (open_) CudaMemoryPool::getInstance().unwatchFreeWindow(*this);
}
std::size_t CaptureFreeWindow::releasedCount() const { return CudaMemoryPool::getInstance().freeWindowReleasedCount(*this); }
std::size_t CaptureFreeWindow::copyReleased(void** out, std::size_t max) const {
  return CudaMemoryPool::getInstance().freeWindowCopyReleased(*this, out, max);
}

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
      DebugHelper::clearExpectedCudaError(err, "ensureDirectAllocStream: cudaStreamCreateWithFlags failed");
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
    if (DebugHelper::streamIsBeingCaptured(&s)) {
      sd_printf("CudaMemoryPool::allocateDirect: refusing mid-capture ROCm allocation; "
                "capture allocations must come from the capture workspace\n", "");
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
    DebugHelper::clearExpectedCudaError(err, "allocateDirect: streamOrderedMalloc notSupported retry");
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
      const cudaError_t syncErr = cudaStreamSynchronize(s);
      if (syncErr != cudaSuccess) {
        DebugHelper::clearExpectedCudaError(syncErr, "allocateDirect: materializing cudaStreamSynchronize failed");
      }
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
    DebugHelper::clearExpectedCudaError(err, "allocateDirect: streamOrderedMalloc failed");
    ptr = nullptr;
  }

  if (restore) cudaSetDevice(prevDev);
  return ptr;
}

void CudaMemoryPool::immediateDirectFree(void* ptr, size_t size, int deviceId, bool isHostAlloc,
                                         bool isManagedHostFailover) {
  // Reachable unprotected (no try/catch) from ~CudaMemoryPool() via releaseAll() ->
  // drainDeferredDirectFrees() -- never throw from here (destructor is implicitly noexcept).
  DSP_DIAG(MEMORY, "IMMEDIATE_DIRECT_FREE: ptr=%p size=%zu dev=%d host=%d managedHost=%d",
           ptr, size, deviceId, (int)isHostAlloc, (int)isManagedHostFailover);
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
  if (isManagedHostFailover && size > 0) {
    size_t cur = managedHostFailoverBytesUsed_.load(std::memory_order_relaxed);
    while (cur > 0) {
      size_t next = (cur > size) ? (cur - size) : 0;
      if (managedHostFailoverBytesUsed_.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
        break;
      }
    }
  }
  if (restore) cudaSetDevice(savedDev);
}

void CudaMemoryPool::deferDirectFree(void* ptr, size_t size, int deviceId, bool isHostAlloc,
                                     cudaStream_t orderStream, bool isManagedHostFailover) {
  // Called from CudaMemoryPool::free(), itself reachable unprotected from ~DataBuffer()
  // (implicitly noexcept) — never throw from here.
  // Async-only ordering (no host sync): record an event on the consumer stream
  // at free time. The synchronous cudaFree/cudaFreeHost only happens after
  // cudaEventQuery reports that everything enqueued before the free completed —
  // so an in-flight consumer (async cuBLAS GEMM reading a failover temp) can
  // never have its memory unmapped underneath it.
  cudaEvent_t evt = nullptr;
  if (orderStream != nullptr && !tl_graphExecutionActive) {
    const cudaError_t createErr = cudaEventCreateWithFlags(&evt, cudaEventDisableTiming);
    if (createErr != cudaSuccess) {
      DebugHelper::clearExpectedCudaErrorNoexcept(createErr,
          "CudaMemoryPool::orderStreamAfter: cudaEventCreateWithFlags failed");
      evt = nullptr;
    } else {
      const cudaError_t recordErr = cudaEventRecord(evt, orderStream);
      if (recordErr != cudaSuccess) {
        DebugHelper::clearExpectedCudaErrorNoexcept(recordErr,
            "CudaMemoryPool::orderStreamAfter: cudaEventRecord failed");
        cudaEventDestroy(evt);
        evt = nullptr;
      }
    }
  }
  if (evt == nullptr) {
    // No orderable stream (teardown edge, capture guard) — legacy immediate free.
    DSP_DIAG(MEMORY, "DEFER_DIRECT_FREE: no orderable stream (capture=%d) — immediate free ptr=%p size=%zu",
             (int)tl_graphExecutionActive, ptr, size);
    immediateDirectFree(ptr, size, deviceId, isHostAlloc, isManagedHostFailover);
    return;
  }
  int pending;
  {
    std::lock_guard<std::mutex> lock(deferredFreeMutex_);
    deferredDirectFrees_.push_back({ptr, size, deviceId, static_cast<void*>(evt), isHostAlloc, {},
                                    isManagedHostFailover});
    pending = static_cast<int>(deferredDirectFrees_.size());
  }
  deferredFreeCount_.fetch_add(1, std::memory_order_release);
  DSP_DIAG(MEMORY, "DEFER_DIRECT_FREE: ptr=%p size=%zu dev=%d host=%d managedHost=%d orderStream=%p pending=%d",
           ptr, size, deviceId, (int)isHostAlloc, (int)isManagedHostFailover, (void*)orderStream, pending);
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
            // here would compound an already-fatal state. drainDeferredDirectFrees is
            // called unprotected (no try/catch) from ~CudaMemoryPool() via releaseAll() —
            // never throw from here (destructor is implicitly noexcept).
            DSP_DIAG(MEMORY, "DRAIN_DEFERRED_FREES: event query error %d for ptr=%p — reaping anyway",
                     (int)q, it->ptr);
            DebugHelper::clearExpectedCudaErrorNoexcept(q, "CudaMemoryPool::drainDeferredDirectFrees: cudaEventQuery failed");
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
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
        "CudaMemoryPool::drainDeferredDirectFrees: cudaEventDestroy failed");
    immediateDirectFree(e.ptr, e.size, e.deviceId, e.isHostAlloc, e.isManagedHostFailover);
  }
}

cudaError_t CudaMemoryPool::deferPinnedHostFree(void* ptr) {
  if (ptr == nullptr) return cudaSuccess;
  if (released_.load(std::memory_order_acquire)) {
    // Teardown: releaseAll already reaped every deferred free; nothing consumes this block.
    // This branch runs after released_ was set by ~CudaMemoryPool()'s releaseAll() (shutdown
    // ordering) -- must not throw here.
    cudaError_t err = cudaFreeHost(ptr);
    if (err != cudaSuccess) DebugHelper::clearExpectedCudaErrorNoexcept(err, "deferPinnedHostFree: teardown cudaFreeHost failed");
    return err;
  }
  drainDeferredDirectFrees();

  // A capturing thread cannot touch the legacy stream (it would join the capture's implicit
  // synchronization and invalidate it) and cannot call cudaFreeHost either: park the pointer.
  // The memory is not reused while parked, so nothing in flight can observe it being freed.
  if (DebugHelper::inCaptureRegion()) {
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
  if (const cudaError_t getDevErr = cudaGetDevice(&current); getDevErr != cudaSuccess) {
    DebugHelper::clearExpectedCudaError(getDevErr, "deferPinnedHostFree: cudaGetDevice failed");
    current = -1;
  }
  int deviceCount = 0;
  if (const cudaError_t getCountErr = cudaGetDeviceCount(&deviceCount); getCountErr != cudaSuccess) {
    DebugHelper::clearExpectedCudaError(getCountErr, "deferPinnedHostFree: cudaGetDeviceCount failed");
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
    if (d != current) {
      if (const cudaError_t setDevErr = cudaSetDevice(d); setDevErr != cudaSuccess) {
        DebugHelper::clearExpectedCudaError(setDevErr, "deferPinnedHostFree: cudaSetDevice failed");
        recordedAll = false;
        break;
      }
    }
    for (size_t i = 0; i < ptrs.size(); i++) {
      cudaEvent_t evt = nullptr;
      if (const cudaError_t createErr = cudaEventCreateWithFlags(&evt, cudaEventDisableTiming);
          createErr != cudaSuccess) {
        DebugHelper::clearExpectedCudaError(createErr, "deferPinnedHostFree: cudaEventCreateWithFlags failed");
        recordedAll = false;
        break;
      }
      if (const cudaError_t recordErr = cudaEventRecord(evt, cudaStreamLegacy); recordErr != cudaSuccess) {
        DebugHelper::clearExpectedCudaError(recordErr, "deferPinnedHostFree: cudaEventRecord failed");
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
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
        "CudaMemoryPool::deferPinnedHostFree: cudaEventDestroy failed");
    cudaError_t firstError = cudaSuccess;
    for (void* p : ptrs) {
      cudaError_t err = cudaFreeHost(p);
      if (err != cudaSuccess) {
        DebugHelper::clearExpectedCudaError(err, "deferPinnedHostFree: fallback cudaFreeHost failed");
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

bool isCudaPoolStreamOrderedAllocation(void* ptr) {
#if defined(HAVE_ZLUDA_HIP_MEMORY_BRIDGE)
  (void)ptr;
  return false;
#else
  auto& pool = CudaMemoryPool::getInstance();
  if (ptr == nullptr || !pool.isEnabled()) return false;
  if (pool.isInCaptureWorkspace(ptr)) return false;
  std::lock_guard<std::mutex> lock(allocationReadinessMutex);
  return allocationReadiness.count(reinterpret_cast<uintptr_t>(ptr)) != 0;
#endif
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
  // these buffers anymore, so event state no longer matters.
  drainDeferredDirectFrees(/*force=*/true);
  {
    // Pinned host frees parked during a capture (deferPinnedHostFree): nothing consumes them now.
    std::vector<void*> parked;
    {
      std::lock_guard<std::mutex> lock(deferredFreeMutex_);
      parked.swap(pinnedHostFreesAwaitingEvents_);
    }
    for (void* p : parked) {
      // releaseAll() runs from ~CudaMemoryPool() — never throw from here (destructor).
      if (const cudaError_t freeErr = cudaFreeHost(p); freeErr != cudaSuccess) {
        DebugHelper::clearExpectedCudaErrorNoexcept(freeErr,
            "CudaMemoryPool::releaseAll: parked cudaFreeHost failed");
      }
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
      managedHostFailoverAllocations_.clear();
      managedHostFailoverBytesUsed_.store(0);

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
