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
// Generation ledger for reusable CUDA workspace storage. See BackingLeases.h.
//
#include <graph/DspDiagnostics.h>
#include <helpers/DebugHelper.h>
#include <helpers/cuda/CudaStreamCompat.h>
#include <memory/cuda/BackingLeases.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <system/common.h>

#include <atomic>
#include <cstdint>
#include <iterator>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace sd {
namespace memory {
namespace leases {

namespace {

std::atomic<uint64_t> nextThreadGeneration{1};
// cudaStreamPerThread is a per-thread token, and OS thread ids are recycled.
thread_local const uint64_t threadGeneration = nextThreadGeneration.fetch_add(1, std::memory_order_relaxed);

struct StreamKey {
  cudaStream_t stream;
  int device;
  uint64_t thread;

  bool operator==(const StreamKey& other) const {
    return stream == other.stream && device == other.device && thread == other.thread;
  }
};

struct Access {
  StreamKey key;
  cudaEvent_t event;
};

struct Fence {
  cudaEvent_t event;
  int device;
  // A captured graph holds an external wait node on this event. Re-recording it
  // would change what every replay waits for, so it is never recycled.
  bool captureReferenced;
};

struct Backing {
  size_t bytes;
  int device;
  BackingKind kind;
  uint64_t generation = 0;
  // Current generation: the latest event per accessing stream.
  std::vector<Access> accesses;
  // Ended generations. Completed fences are pruned outside capture.
  std::vector<Fence> fences;
  // Streams already ordered after every fence of the current generation.
  std::vector<StreamKey> ordered;
  int captureLeases = 0;
  // The owner released the storage; it is freed once leases and events allow.
  bool released = false;
};

struct PendingFree {
  void* base;
  int device;
  BackingKind kind;
  cudaStream_t stream;
  size_t bytes = 0;  // extent of the returned storage: lets a capture free window match interior watched addresses (D4)
};

struct Ledger {
  std::mutex mutex;
  std::map<uintptr_t, Backing> backings;
  // Graph-baked pointer -> (backing base, outstanding lease count).
  std::map<const void*, std::pair<uintptr_t, int>> leasedPointers;
  std::map<int, std::vector<cudaEvent_t>> spareEvents;
  std::atomic<int> count{0};
};

// Never destroyed: workspaces and finalizers can release storage during static
// destruction, after the CUDA context is gone.
Ledger& ledger() {
  static auto* instance = new Ledger();
  return *instance;
}

class DeviceScope {
 public:
  explicit DeviceScope(int device) {
    _status = cudaGetDevice(&_previous);
    if (_status == cudaSuccess && device >= 0 && _previous != device) {
      _status = cudaSetDevice(device);
      _restore = _status == cudaSuccess;
    }
  }
  ~DeviceScope() {
    if (_restore) cudaSetDevice(_previous);
  }
  cudaError_t status() const { return _status; }

 private:
  int _previous = -1;
  bool _restore = false;
  cudaError_t _status;
};

void throwCuda(const char* what, cudaError_t status) {
  std::string message = std::string("Workspace storage ledger: ") + what + ": " + cudaGetErrorString(status);
  THROW_EXCEPTION(message.c_str());
}

// Finalizer threads can release workspace storage while the CUDA runtime
// unloads at process exit. The process reclaims device and pinned memory, so
// once the runtime is gone the ledger stops issuing CUDA work and forgets
// released storage instead of freeing it.
std::atomic<bool> runtimeUnloaded{false};

bool unloaded(cudaError_t status) {
  if (status == cudaErrorCudartUnloading) {
    DebugHelper::clearExpectedCudaError(status, "BackingLeases: unloaded() cudartUnloading");
    runtimeUnloaded.store(true, std::memory_order_release);
  }
  return runtimeUnloaded.load(std::memory_order_acquire);
}

cudaError_t unlessUnloaded(cudaError_t status) {
  return status != cudaSuccess && unloaded(status) ? cudaSuccess : status;
}

bool isSpecialStream(cudaStream_t stream) {
  return stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread;
}

cudaError_t captureStatus(cudaStream_t stream, cudaStreamCaptureStatus* status) {
  *status = cudaStreamCaptureStatusNone;
  // The legacy stream cannot be captured, and querying it while another stream
  // captures can itself raise cudaErrorStreamCaptureImplicit.
  if (stream == nullptr || stream == cudaStreamLegacy) return cudaSuccess;
  auto result = cudaStreamIsCapturing(stream, status);
  if (result == cudaSuccess && *status == cudaStreamCaptureStatusInvalidated)
    return cudaErrorStreamCaptureInvalidated;
  return result;
}

// Only for non-capturing streams: querying a capturing stream's device can
// invalidate the capture.
cudaError_t streamDevice(cudaStream_t stream, int* device) {
  auto result = cudaGetDevice(device);
  if (result != cudaSuccess || isSpecialStream(stream)) return result;
  return sd::cudaStreamGetDeviceCompat(stream, device);
}

StreamKey keyFor(cudaStream_t stream, int device) {
  return StreamKey{stream, device, stream == cudaStreamPerThread ? threadGeneration : 0};
}

std::map<uintptr_t, Backing>::iterator locate(Ledger& l, const void* ptr, size_t* offset) {
  auto address = reinterpret_cast<uintptr_t>(ptr);
  auto it = l.backings.upper_bound(address);
  if (it == l.backings.begin()) return l.backings.end();
  --it;
  if (address - it->first >= it->second.bytes) return l.backings.end();
  if (offset != nullptr) *offset = address - it->first;
  return it;
}

// The current device must be `device`.
cudaError_t takeEvent(Ledger& l, int device, cudaEvent_t* event) {
  auto& spare = l.spareEvents[device];
  if (!spare.empty()) {
    *event = spare.back();
    spare.pop_back();
    return cudaSuccess;
  }
  return cudaEventCreateWithFlags(event, cudaEventDisableTiming);
}

// Waits already enqueued on an event keep the record they were enqueued
// against, so an eagerly waited event can be re-recorded at once. An event a
// graph waits on is neither recycled nor destroyed: graphs do not retain the
// events of their wait nodes, so it lives as long as the process.
void retireEvent(Ledger& l, cudaEvent_t event, int device, bool captureReferenced) {
  if (!captureReferenced) l.spareEvents[device].push_back(event);
}

cudaError_t recordAccessLocked(Ledger& l, Backing& backing, cudaStream_t stream, int device) {
  auto key = keyFor(stream, device);
  DeviceScope scope(device);
  if (scope.status() != cudaSuccess) return scope.status();
  for (auto& access : backing.accesses) {
    // A later record on the same stream implies every earlier one.
    if (access.key == key) return cudaEventRecord(access.event, stream);
  }
  cudaEvent_t event = nullptr;
  auto result = takeEvent(l, device, &event);
  if (result != cudaSuccess) return result;
  result = cudaEventRecord(event, stream);
  if (result != cudaSuccess) {
    l.spareEvents[device].push_back(event);
    return result;
  }
  backing.accesses.push_back(Access{key, event});
  return cudaSuccess;
}

// Polls a fence without blocking. Returns true when it completed.
bool fenceComplete(cudaEvent_t event) {
  auto result = cudaEventQuery(event);
  if (result == cudaSuccess) return true;
  if (result == cudaErrorNotReady) return false;
  if (unloaded(result)) return true;
  DebugHelper::clearExpectedCudaError(result, "event query");
  throwCuda("event query", result);
  return false;
}

void pruneFencesLocked(Ledger& l, Backing& backing) {
  auto it = backing.fences.begin();
  while (it != backing.fences.end()) {
    if (!it->captureReferenced && fenceComplete(it->event)) {
      l.spareEvents[it->device].push_back(it->event);
      it = backing.fences.erase(it);
    } else {
      ++it;
    }
  }
}

bool allEventsCompleteLocked(Backing& backing) {
  for (auto& fence : backing.fences)
    if (!fenceComplete(fence.event)) return false;
  for (auto& access : backing.accesses)
    if (!fenceComplete(access.event)) return false;
  return true;
}

// Orders `stream` after every event of the backing. The stream must not be capturing.
cudaError_t orderAfterAllLocked(Backing& backing, cudaStream_t stream) {
  for (auto& fence : backing.fences) {
    auto result = cudaStreamWaitEvent(stream, fence.event, cudaEventWaitDefault);
    if (result != cudaSuccess) return result;
  }
  for (auto& access : backing.accesses) {
    auto result = cudaStreamWaitEvent(stream, access.event, cudaEventWaitDefault);
    if (result != cudaSuccess) return result;
  }
  return cudaSuccess;
}

void dropEventsLocked(Ledger& l, Backing& backing) {
  for (auto& fence : backing.fences) retireEvent(l, fence.event, fence.device, fence.captureReferenced);
  for (auto& access : backing.accesses) retireEvent(l, access.event, access.key.device, false);
  backing.fences.clear();
  backing.accesses.clear();
  backing.ordered.clear();
}

void eraseLocked(Ledger& l, std::map<uintptr_t, Backing>::iterator it) {
  l.backings.erase(it);
  l.count.fetch_sub(1, std::memory_order_release);
}

// Releases a released, unleased backing when its storage can be freed now.
// Device storage is freed on `stream` (or, when that stream belongs to another
// device or is capturing, on the backing device's per-thread stream outside
// capture). Pinned host storage waits for its events to complete.
bool tryFinishLocked(Ledger& l, std::map<uintptr_t, Backing>::iterator it, cudaStream_t stream,
                     std::vector<PendingFree>& frees) {
  auto& backing = it->second;
  if (!backing.released || backing.captureLeases > 0) return false;
  void* base = reinterpret_cast<void*>(it->first);
  // Events die with the runtime; the process reclaims the storage.
  auto forget = [&]() {
    DSP_DIAG(MEMORY, "WORKSPACE_STORAGE_RELEASE: base=%p bytes=%zu runtime unloaded, storage left to process exit",
             base, backing.bytes);
    eraseLocked(l, it);
    return true;
  };
  if (unloaded(cudaSuccess)) return forget();
  if (DebugHelper::inCaptureRegion()) return false;
  if (backing.kind == BackingKind::PINNED_HOST) {
    if (!allEventsCompleteLocked(backing)) return false;
    if (unloaded(cudaSuccess)) return forget();
    dropEventsLocked(l, backing);
    frees.push_back(PendingFree{base, backing.device, backing.kind, nullptr});
  } else {
    cudaStream_t freeStream = stream;
    bool usable = freeStream != nullptr && freeStream != cudaStreamLegacy;
    if (usable) {
      cudaStreamCaptureStatus capture;
      auto result = captureStatus(freeStream, &capture);
      if (unloaded(result)) return forget();
      if (result != cudaSuccess) throwCuda("free stream capture query", result);
      usable = capture == cudaStreamCaptureStatusNone;
    }
    if (usable && freeStream != cudaStreamPerThread) {
      int device = -1;
      auto result = streamDevice(freeStream, &device);
      if (unloaded(result)) return forget();
      if (result != cudaSuccess) throwCuda("free stream device", result);
      usable = device == backing.device;
    }
    DeviceScope scope(backing.device);
    if (unloaded(scope.status())) return forget();
    if (scope.status() != cudaSuccess) throwCuda("select backing device", scope.status());
    // The pool frees a foreign-device stream's request on the device's per-thread
    // stream; order that stream so the wait and the free share one stream.
    if (!usable) freeStream = cudaStreamPerThread;
    auto result = orderAfterAllLocked(backing, freeStream);
    if (unloaded(result)) return forget();
    if (result != cudaSuccess) throwCuda("order storage release", result);
    dropEventsLocked(l, backing);
    frees.push_back(PendingFree{base, backing.device, backing.kind, freeStream, backing.bytes});
  }
  DSP_DIAG(MEMORY, "WORKSPACE_STORAGE_RELEASE: base=%p bytes=%zu device=%d kind=%s generation=%llu",
           base, backing.bytes, backing.device, backing.kind == BackingKind::DEVICE ? "device" : "pinned-host",
           static_cast<unsigned long long>(backing.generation));
  eraseLocked(l, it);
  return true;
}

void reapLocked(Ledger& l, std::vector<PendingFree>& frees) {
  if (DebugHelper::inCaptureRegion()) return;
  auto it = l.backings.begin();
  while (it != l.backings.end()) {
    auto next = std::next(it);
    if (it->second.released) tryFinishLocked(l, it, nullptr, frees);
    it = next;
  }
}

// Runs outside the ledger lock: the pool's free paths take their own locks and
// the copy wrappers call into the ledger while holding the readiness lock.
void performFrees(const std::vector<PendingFree>& frees) {
  auto& pool = CudaMemoryPool::getInstance();
  for (const auto& entry : frees) {
    if (entry.kind == BackingKind::DEVICE) {
      // D4: runs outside the ledger lock. A watched address INSIDE this backing is released with it even though
      // pool.free only sees the base; the base address itself is also noted by free().
      pool.noteStorageRelease(entry.base, entry.bytes);
      pool.free(entry.base, entry.device, entry.stream);
    } else {
      auto result = pool.deferPinnedHostFree(entry.base);
      if (result != cudaSuccess) throwCuda("pinned host storage release", result);
    }
  }
}

}  // namespace

void registerBacking(void* base, size_t bytes, int device, BackingKind kind) {
  if (base == nullptr || bytes == 0) return;
  auto& l = ledger();
  std::vector<PendingFree> frees;
  {
    std::lock_guard<std::mutex> lock(l.mutex);
    reapLocked(l, frees);
    auto address = reinterpret_cast<uintptr_t>(base);
    auto next = l.backings.lower_bound(address);
    bool overlaps = next != l.backings.end() && next->first - address < bytes;
    if (!overlaps && next != l.backings.begin()) {
      auto previous = std::prev(next);
      overlaps = address - previous->first < previous->second.bytes;
    }
    if (overlaps) {
      std::string message = "Workspace storage ledger: storage at " +
                            std::to_string(static_cast<unsigned long long>(address)) +
                            " overlaps registered workspace storage";
      THROW_EXCEPTION(message.c_str());
    }
    Backing backing;
    backing.bytes = bytes;
    backing.device = device;
    backing.kind = kind;
    l.backings.emplace(address, std::move(backing));
    l.count.fetch_add(1, std::memory_order_release);
  }
  performFrees(frees);
  DSP_DIAG(MEMORY, "WORKSPACE_STORAGE_REGISTER: base=%p bytes=%zu device=%d kind=%s",
           base, bytes, device, kind == BackingKind::DEVICE ? "device" : "pinned-host");
}

bool tracks(const void* ptr) {
  if (ptr == nullptr) return false;
  auto& l = ledger();
  if (l.count.load(std::memory_order_acquire) == 0) return false;
  std::lock_guard<std::mutex> lock(l.mutex);
  return locate(l, ptr, nullptr) != l.backings.end();
}

cudaError_t noteAccess(const void* ptr, size_t bytes, cudaStream_t stream) {
  if (ptr == nullptr || bytes == 0) return cudaSuccess;
  auto& l = ledger();
  if (l.count.load(std::memory_order_acquire) == 0 || unloaded(cudaSuccess)) return cudaSuccess;
  std::lock_guard<std::mutex> lock(l.mutex);
  auto it = locate(l, ptr, nullptr);
  if (it == l.backings.end()) return cudaSuccess;
  cudaStreamCaptureStatus capture;
  auto result = captureStatus(stream, &capture);
  if (result != cudaSuccess || capture == cudaStreamCaptureStatusActive) return unlessUnloaded(result);
  int device = -1;
  result = streamDevice(stream, &device);
  if (result != cudaSuccess) return unlessUnloaded(result);
  return unlessUnloaded(recordAccessLocked(l, it->second, stream, device));
}

cudaError_t orderBeforeAccess(const void* ptr, size_t bytes, cudaStream_t stream) {
  if (ptr == nullptr || bytes == 0) return cudaSuccess;
  auto& l = ledger();
  if (l.count.load(std::memory_order_acquire) == 0 || unloaded(cudaSuccess)) return cudaSuccess;
  std::lock_guard<std::mutex> lock(l.mutex);
  size_t offset = 0;
  auto it = locate(l, ptr, &offset);
  if (it == l.backings.end()) return cudaSuccess;
  auto& backing = it->second;
  if (bytes > backing.bytes - offset) return cudaErrorInvalidValue;
  if (backing.fences.empty()) return cudaSuccess;
  cudaStreamCaptureStatus capture;
  auto result = captureStatus(stream, &capture);
  if (result != cudaSuccess) return unlessUnloaded(result);
  const bool capturing = capture == cudaStreamCaptureStatusActive;
  int device = -1;
  result = capturing ? cudaGetDevice(&device) : streamDevice(stream, &device);
  if (result != cudaSuccess) return unlessUnloaded(result);
  auto key = keyFor(stream, device);
  for (const auto& ordered : backing.ordered)
    if (ordered == key) return cudaSuccess;
  // Fences were recorded outside capture: a capturing stream depends on them
  // through external event nodes rather than joining their streams.
  const unsigned int flags = capturing ? cudaEventWaitExternal : cudaEventWaitDefault;
  for (auto& fence : backing.fences) {
    result = cudaStreamWaitEvent(stream, fence.event, flags);
    if (result != cudaSuccess) return unlessUnloaded(result);
    if (capturing) fence.captureReferenced = true;
  }
  backing.ordered.push_back(key);
  DSP_DIAG(STREAM_SYNC,
           "WORKSPACE_GENERATION_WAIT: base=%p offset=%zu bytes=%zu generation=%llu fences=%zu stream=%p device=%d capture=%d",
           reinterpret_cast<void*>(it->first), offset, bytes, static_cast<unsigned long long>(backing.generation),
           backing.fences.size(), reinterpret_cast<void*>(stream), device, capturing ? 1 : 0);
  return cudaSuccess;
}

bool endGeneration(void* base, cudaStream_t scopeStream) {
  if (base == nullptr) return false;
  auto& l = ledger();
  std::vector<PendingFree> frees;
  bool leased = false;
  {
    std::lock_guard<std::mutex> lock(l.mutex);
    auto it = l.backings.find(reinterpret_cast<uintptr_t>(base));
    if (it == l.backings.end()) return false;
    auto& backing = it->second;
    if (unloaded(cudaSuccess)) return false;
    if (scopeStream != nullptr && scopeStream != cudaStreamLegacy) {
      cudaStreamCaptureStatus capture;
      auto result = captureStatus(scopeStream, &capture);
      if (unloaded(result)) return false;
      if (result != cudaSuccess) throwCuda("scope stream capture query", result);
      if (capture == cudaStreamCaptureStatusNone) {
        int device = -1;
        result = streamDevice(scopeStream, &device);
        if (result == cudaSuccess) result = recordAccessLocked(l, backing, scopeStream, device);
        if (unloaded(result)) return false;
        if (result != cudaSuccess) throwCuda("record scope fence", result);
      }
    }
    if (!DebugHelper::inCaptureRegion()) pruneFencesLocked(l, backing);
    for (auto& access : backing.accesses) backing.fences.push_back(Fence{access.event, access.key.device, false});
    backing.accesses.clear();
    backing.ordered.clear();
    backing.generation++;
    leased = backing.captureLeases > 0;
    DSP_DIAG(MEMORY, "WORKSPACE_GENERATION_END: base=%p generation=%llu fences=%zu leases=%d",
             base, static_cast<unsigned long long>(backing.generation), backing.fences.size(),
             backing.captureLeases);
    reapLocked(l, frees);
  }
  performFrees(frees);
  return leased;
}

bool hostReusable(void* base) {
  if (base == nullptr) return true;
  auto& l = ledger();
  std::lock_guard<std::mutex> lock(l.mutex);
  auto it = l.backings.find(reinterpret_cast<uintptr_t>(base));
  if (it == l.backings.end()) return true;
  auto& backing = it->second;
  if (backing.fences.empty() && backing.accesses.empty()) return true;
  if (unloaded(cudaSuccess)) return true;
  cudaStream_t captureCandidate = DebugHelper::currentCaptureStream();
  if (captureCandidate != nullptr && DebugHelper::streamIsBeingCaptured(&captureCandidate)) {
    THROW_EXCEPTION("Workspace storage ledger: pinned host workspace storage has GPU accesses that cannot be "
                    "observed during graph capture; host reuse cannot be proven");
  }
  pruneFencesLocked(l, backing);
  return allEventsCompleteLocked(backing);
}

void releaseBacking(void* base, cudaStream_t freeStream) {
  if (base == nullptr) return;
  auto& l = ledger();
  std::vector<PendingFree> frees;
  {
    std::lock_guard<std::mutex> lock(l.mutex);
    auto it = l.backings.find(reinterpret_cast<uintptr_t>(base));
    if (it == l.backings.end()) {
      std::string message = "Workspace storage ledger: release of unregistered storage " +
                            std::to_string(reinterpret_cast<uintptr_t>(base));
      THROW_EXCEPTION(message.c_str());
    }
    if (it->second.released) {
      std::string message = "Workspace storage ledger: duplicate release of storage " +
                            std::to_string(reinterpret_cast<uintptr_t>(base));
      THROW_EXCEPTION(message.c_str());
    }
    it->second.released = true;
    if (!tryFinishLocked(l, it, freeStream, frees)) {
      DSP_DIAG(MEMORY, "WORKSPACE_STORAGE_PARKED: base=%p leases=%d fences=%zu accesses=%zu",
               base, it->second.captureLeases, it->second.fences.size(), it->second.accesses.size());
    }
    reapLocked(l, frees);
  }
  performFrees(frees);
}

void acquireCaptureLease(const void* ptr) {
  if (ptr == nullptr) return;
  auto& l = ledger();
  if (l.count.load(std::memory_order_acquire) == 0) return;
  std::lock_guard<std::mutex> lock(l.mutex);
  auto it = locate(l, ptr, nullptr);
  if (it == l.backings.end()) return;
  it->second.captureLeases++;
  auto& lease = l.leasedPointers[ptr];
  lease.first = it->first;
  lease.second++;
  DSP_DIAG(MEMORY, "WORKSPACE_CAPTURE_LEASE: acquire ptr=%p base=%p leases=%d", ptr,
           reinterpret_cast<void*>(it->first), it->second.captureLeases);
}

void releaseCaptureLease(const void* ptr, cudaStream_t stream) {
  if (ptr == nullptr) return;
  auto& l = ledger();
  std::vector<PendingFree> frees;
  {
    std::lock_guard<std::mutex> lock(l.mutex);
    auto lease = l.leasedPointers.find(ptr);
    if (lease == l.leasedPointers.end()) return;
    auto base = lease->second.first;
    if (--lease->second.second == 0) l.leasedPointers.erase(lease);
    auto it = l.backings.find(base);
    if (it == l.backings.end() || it->second.captureLeases <= 0)
      THROW_EXCEPTION("Workspace storage ledger: capture lease released without its storage");
    it->second.captureLeases--;
    DSP_DIAG(MEMORY, "WORKSPACE_CAPTURE_LEASE: release ptr=%p base=%p leases=%d", ptr,
             reinterpret_cast<void*>(base), it->second.captureLeases);
    tryFinishLocked(l, it, stream, frees);
  }
  performFrees(frees);
}

void reap() {
  auto& l = ledger();
  if (l.count.load(std::memory_order_acquire) == 0) return;
  std::vector<PendingFree> frees;
  {
    std::lock_guard<std::mutex> lock(l.mutex);
    reapLocked(l, frees);
  }
  performFrees(frees);
}

}  // namespace leases
}  // namespace memory
}  // namespace sd
