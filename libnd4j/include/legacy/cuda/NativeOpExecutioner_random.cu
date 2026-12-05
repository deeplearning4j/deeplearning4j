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
#include <array/ConstantDataBuffer.h>
#include <array/DataTypeUtils.h>
#include <array/ShapeDescriptor.h>

#include <execution/cuda/LaunchDims.h>
#include <graph/RandomGenerator.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <graph/kernelspec/RandomGenerationContract.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <legacy/NativeOpExecutioner.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <loops/broadcasting.h>
#include <loops/broadcasting_bool.h>
#include <loops/broadcasting_int.h>
#include <loops/indexreduce.h>
#include <loops/pairwise_bool.h>
#include <loops/pairwise_int.h>
#include <loops/pairwise_transform.h>
#include <loops/random.h>
#include <loops/reduce3.h>
#include <loops/reduce_bool.h>
#include <loops/reduce_float.h>
#include <loops/reduce_long.h>
#include <loops/reduce_same.h>
#include <loops/scalar.h>
#include <loops/scalar_bool.h>
#include <loops/scalar_int.h>
#include <loops/special_kernels.h>
#include <loops/summarystatsreduce.h>
#include <loops/transform_any.h>
#include <loops/transform_bool.h>
#include <loops/transform_float.h>
#include <loops/transform_same.h>
#include <loops/transform_strict.h>
#include <system/op_boilerplate.h>
#include <helpers/ConstantTadHelper.h>
#include <system/selective_rendering.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

////////////////////////////////////////////////////////////////////////
// Device-resident RandomGenerator state. Contract: graph/RandomGeneratorDeviceState.h.
////////////////////////////////////////////////////////////////////////
namespace sd {
namespace graph {

// Attributes a host wait to the plan executing on this thread (hostWaits= in
// getPlanCaptureStats); a no-op outside plan execution. NativeDynamicShapePlan_cuda.cu.
void noteActivePlanHostWait();

namespace {

constexpr int kMaxRandomStateDevices = 64;

// One persistent device copy of one host generator on one device.
struct DeviceRandomState {
  RandomGenerator* host = nullptr;               // generator this copy follows; nullptr once orphaned
  const RandomGenerator* formerHost = nullptr;   // orphaned: the destroyed generator (diagnostics)
  int deviceId = 0;
  RandomGenerator* dState = nullptr;             // CudaMemoryPool::allocateDirect: outlives captures and graphs
  alignas(RandomGenerator) unsigned char snapshot[sizeof(RandomGenerator)] = {};  // host value last synchronized
  bool stale = true;    // lags the generator's newest value (host value or another copy)
  bool ahead = false;   // holds a value newer than the host value
  int openCaptures = 0;                     // open captures that baked dState
  std::unordered_set<const void*> graphs;   // graph execs (keys) that baked dState: the reference count
  cudaEvent_t useEvent = nullptr;           // recorded after the last device work that read or wrote dState
  bool useRecorded = false;

  bool orphaned() const { return host == nullptr; }
  bool referenced() const { return openCaptures > 0 || !graphs.empty(); }
  bool hostDiffersFromSnapshot() const {
    return host != nullptr && std::memcmp(host, snapshot, sizeof(RandomGenerator)) != 0;
  }
  void takeSnapshot() {
    if (host != nullptr) std::memcpy(snapshot, host, sizeof(RandomGenerator));
  }
};

// One capture begun through a graph hook. Keyed by its origin stream; streams forked into
// the capture are matched by capture id.
struct CaptureRecord {
  cudaStream_t origin = nullptr;
  unsigned long long id = 0;
  std::thread::id owner;
  std::vector<DeviceRandomState*> entries;  // copies this capture baked (each counted once)
  // Generators an op body wrote (a seed argument) while this capture was open, not yet
  // recorded into it: replays never re-run the body, so the write becomes a captured node.
  std::vector<const RandomGenerator*> hostWrites;
};

struct RandomStateRegistry {
  std::mutex mutex;
  std::vector<std::unique_ptr<DeviceRandomState>> entries;  // a handful: bound/captured generators only
  std::vector<CaptureRecord> captures;                      // open captures, any thread
  std::atomic<int> size{0};
  // Registry-owned non-blocking stream per device: read-backs, device-side assignments and
  // stream-ordered frees. Never captured.
  cudaStream_t serviceStreams[kMaxRandomStateDevices] = {};
  std::atomic<uint64_t> hostSyncs{0};
};

// Intentionally leaked: captured graphs and generators can be torn down during static destruction.
RandomStateRegistry& registry() {
  static auto* instance = new RandomStateRegistry();
  return *instance;
}

// Lock-free negative filter over host generator addresses, so the eager hot path (contexts
// created and destroyed per op, generators without a device copy) never takes the registry lock.
std::atomic<uint64_t> g_keyFilter[16];

unsigned keyBit(const void* p) {
  uint64_t x = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
  x ^= x >> 17;
  x *= 0x9E3779B97F4A7C15ULL;
  return static_cast<unsigned>(x >> 54);  // 10 bits
}

bool mayBeRegistered(const void* p) {
  const unsigned b = keyBit(p);
  return ((g_keyFilter[b >> 6].load(std::memory_order_acquire) >> (b & 63u)) & 1ULL) != 0;
}

void markRegistered(const void* p) {
  const unsigned b = keyBit(p);
  g_keyFilter[b >> 6].fetch_or(1ULL << (b & 63u), std::memory_order_release);
}

SD_KERNEL void randomStateSetKernel(RandomGenerator* state, RandomGenerator value) { *state = value; }

// Same rewindH() the host applies eagerly, so a replay advances the device copy by the eager amount.
SD_KERNEL void randomStateAdvanceKernel(RandomGenerator* state, uint64_t steps, uint64_t repeats) {
  RandomGenerator value = *state;
  for (uint64_t r = 0; r < repeats; r++) value.rewindH(steps);
  *state = value;
}

struct DeviceSwitch {
  int previous = -1;
  explicit DeviceSwitch(int deviceId) {
    int current = 0;
    if (cudaGetDevice(&current) == cudaSuccess && current != deviceId) {
      previous = current;
      cudaSetDevice(deviceId);
    }
  }
  ~DeviceSwitch() {
    if (previous >= 0) cudaSetDevice(previous);
  }
};

bool streamIsBeingCaptured(cudaStream_t stream) {
  return sd::DebugHelper::streamIsBeingCaptured(&stream);
}

void throwOnCuda(cudaError_t err, const char* what) {
  if (err == cudaSuccess) return;
  cudaGetLastError();
  std::string message = std::string("RandomGenerator device state: ") + what + ": " + cudaGetErrorString(err);
  THROW_EXCEPTION(message.c_str());
}

void throwOnLaunchError(const char* what) { throwOnCuda(cudaGetLastError(), what); }

void requireDeviceIndex(int deviceId) {
  if (deviceId < 0 || deviceId >= kMaxRandomStateDevices) {
    std::string message = "RandomGenerator device state: device " + std::to_string(deviceId) +
                          " is outside the supported range [0, " + std::to_string(kMaxRandomStateDevices) + ")";
    THROW_EXCEPTION(message.c_str());
  }
}

cudaStream_t serviceStreamLocked(RandomStateRegistry& reg, int deviceId) {
  requireDeviceIndex(deviceId);
  if (reg.serviceStreams[deviceId] == nullptr) {
    DeviceSwitch onDevice(deviceId);
    throwOnCuda(cudaStreamCreateWithFlags(&reg.serviceStreams[deviceId], cudaStreamNonBlocking),
                "service stream creation");
  }
  return reg.serviceStreams[deviceId];
}

DeviceRandomState* findLocked(RandomStateRegistry& reg, const RandomGenerator* host, int deviceId) {
  if (host == nullptr) return nullptr;
  for (auto& e : reg.entries)
    if (e->host == host && e->deviceId == deviceId) return e.get();
  return nullptr;
}

DeviceRandomState* findByStateLocked(RandomStateRegistry& reg, const RandomGenerator* dState) {
  for (auto& e : reg.entries)
    if (e->dState == dState) return e.get();
  return nullptr;
}

bool hasCopyLocked(RandomStateRegistry& reg, const RandomGenerator* host) {
  for (auto& e : reg.entries)
    if (e->host == host) return true;
  return false;
}

// Outside capture only (allocation, stream and event creation).
DeviceRandomState* createLocked(RandomStateRegistry& reg, RandomGenerator* host, int deviceId) {
  requireDeviceIndex(deviceId);
  serviceStreamLocked(reg, deviceId);
  void* mem = memory::CudaMemoryPool::getInstance().allocateDirect(sizeof(RandomGenerator), deviceId);
  if (mem == nullptr) {
    std::string message = "RandomGenerator device state: allocateDirect(" + std::to_string(sizeof(RandomGenerator)) +
                          " bytes) failed on device " + std::to_string(deviceId);
    THROW_EXCEPTION(message.c_str());
  }
  auto entry = std::make_unique<DeviceRandomState>();
  {
    DeviceSwitch onDevice(deviceId);
    const cudaError_t err = cudaEventCreateWithFlags(&entry->useEvent, cudaEventDisableTiming);
    if (err != cudaSuccess) {
      memory::CudaMemoryPool::getInstance().free(mem, deviceId, reg.serviceStreams[deviceId]);
      throwOnCuda(err, "use event creation");
    }
    // allocateDirect can be stream-ordered on a different, non-capturing stream.
    // The pool memset joins its allocation-ready event on our service stream;
    // publish that edge through useEvent before any raw RNG kernel uses the copy.
    // This is one preparation-time device memset, never a host synchronization.
    cudaError_t ready = memory::CudaMemoryPool::memsetAsync(
        mem, 0, sizeof(RandomGenerator), reg.serviceStreams[deviceId]);
    if (ready == cudaSuccess) ready = cudaEventRecord(entry->useEvent, reg.serviceStreams[deviceId]);
    if (ready != cudaSuccess) {
      cudaEventDestroy(entry->useEvent);
      memory::CudaMemoryPool::getInstance().free(mem, deviceId, reg.serviceStreams[deviceId]);
      throwOnCuda(ready, "allocation-ready ordering");
    }
    entry->useRecorded = true;
  }
  entry->host = host;
  entry->deviceId = deviceId;
  entry->dState = static_cast<RandomGenerator*>(mem);
  entry->stale = true;  // the allocation holds no value yet
  entry->takeSnapshot();
  markRegistered(host);
  reg.entries.push_back(std::move(entry));
  reg.size.store(static_cast<int>(reg.entries.size()), std::memory_order_release);
  return reg.entries.back().get();
}

bool sharesGenerator(const DeviceRandomState& a, const DeviceRandomState& b) {
  return &a == &b || (a.host != nullptr && a.host == b.host);
}

// Order `stream` after every recorded device use of e's generator (all its copies, any
// device: cross-device event waits are legal). A GPU-side wait; never a host wait.
void orderAfterUsesLocked(RandomStateRegistry& reg, const DeviceRandomState& e, cudaStream_t stream) {
  for (auto& other : reg.entries) {
    if (!other->useRecorded || !sharesGenerator(e, *other)) continue;
    throwOnCuda(cudaStreamWaitEvent(stream, other->useEvent, 0), "cross-stream ordering");
  }
}

// `stream` must belong to e.deviceId.
void recordUseLocked(DeviceRandomState& e, cudaStream_t stream) {
  throwOnCuda(cudaEventRecord(e.useEvent, stream), "use event record");
  e.useRecorded = true;
}

void noteHostValueLocked(RandomStateRegistry& reg, const RandomGenerator* host) {
  for (auto& e : reg.entries)
    if (e->host == host) e->takeSnapshot();
}

// The host value became the newest (a host write).
void markHostWrittenLocked(RandomStateRegistry& reg, const RandomGenerator* host) {
  for (auto& e : reg.entries) {
    if (e->host != host) continue;
    e->stale = true;
    e->ahead = false;
  }
}

// A direct host write (one that bypassed randomStateHostWritten) wins over every copy.
void detectDirectHostWriteLocked(RandomStateRegistry& reg, const RandomGenerator* host) {
  for (auto& e : reg.entries) {
    if (e->host != host || !e->hostDiffersFromSnapshot()) continue;
    markHostWrittenLocked(reg, host);
    noteHostValueLocked(reg, host);
    return;
  }
}

// `e` now holds the generator's newest value: the other copies lag it.
void markOthersStaleLocked(RandomStateRegistry& reg, const DeviceRandomState& e) {
  if (e.host == nullptr) return;
  for (auto& other : reg.entries) {
    if (other.get() == &e || other->host != e.host) continue;
    other->stale = true;
    other->ahead = false;
  }
}

// A non-lagging copy holding a value newer than the host value, or nullptr (host is newest).
DeviceRandomState* newestCopyLocked(RandomStateRegistry& reg, const RandomGenerator* host) {
  for (auto& e : reg.entries)
    if (e->host == host && !e->stale && e->ahead) return e.get();
  return nullptr;
}

// Make `e` hold the newest value before its next use on `stream` (e.deviceId, not capturing):
// an ordered device write of the host value, or a device-to-device copy from the copy that is
// ahead. Ordered after every earlier use of the generator. No host wait.
void refreshLocked(RandomStateRegistry& reg, DeviceRandomState& e, cudaStream_t stream) {
  if (e.host != nullptr) detectDirectHostWriteLocked(reg, e.host);
  orderAfterUsesLocked(reg, e, stream);
  if (!e.stale || e.host == nullptr) return;
  DeviceRandomState* source = newestCopyLocked(reg, e.host);
  if (source != nullptr) {
    // Pool copies wait for allocation readiness (allocateDirect is stream-ordered).
    const cudaError_t err =
        source->deviceId == e.deviceId
            ? memory::CudaMemoryPool::memcpyAsync(e.dState, source->dState, sizeof(RandomGenerator),
                                                  cudaMemcpyDeviceToDevice, stream)
            : memory::CudaMemoryPool::memcpyPeerAsync(e.dState, e.deviceId, source->dState, source->deviceId,
                                                      sizeof(RandomGenerator), stream);
    throwOnCuda(err, "device-to-device refresh");
    e.ahead = true;
  } else {
    RandomGenerator value = *e.host;
    randomStateSetKernel<<<1, 1, 0, stream>>>(e.dState, value);
    throwOnLaunchError("RandomGenerator device state upload");
    e.ahead = false;
  }
  e.stale = false;
  e.takeSnapshot();
  // The source copy's next writer waits for this read through e's event.
  recordUseLocked(e, stream);
}

// On-demand device->host read-back of the copy that is ahead: the registry's only host wait.
void pullLocked(RandomStateRegistry& reg, DeviceRandomState& e) {
  alignas(RandomGenerator) unsigned char value[sizeof(RandomGenerator)];
  {
    DeviceSwitch onDevice(e.deviceId);
    cudaStream_t stream = serviceStreamLocked(reg, e.deviceId);
    orderAfterUsesLocked(reg, e, stream);
    throwOnCuda(memory::CudaMemoryPool::memcpyAsync(value, e.dState, sizeof(RandomGenerator),
                                                    cudaMemcpyDeviceToHost, stream),
                "read-back copy");
    throwOnCuda(cudaStreamSynchronize(stream), "read-back wait");
  }
  reg.hostSyncs.fetch_add(1, std::memory_order_relaxed);
  noteActivePlanHostWait();
  std::memcpy(e.host, value, sizeof(RandomGenerator));
  noteHostValueLocked(reg, e.host);
  // Copies that held the newest value now equal the host value.
  for (auto& other : reg.entries)
    if (other->host == e.host) other->ahead = false;
}

// Free in stream order after the copy's last use (and after every peer read through the
// generator's other copies), on the registry's service stream: no host wait, and no
// dependence on launch streams that may already be destroyed.
void eraseLocked(RandomStateRegistry& reg, DeviceRandomState* e) {
  {
    DeviceSwitch onDevice(e->deviceId);
    cudaStream_t stream = serviceStreamLocked(reg, e->deviceId);
    orderAfterUsesLocked(reg, *e, stream);
    memory::CudaMemoryPool::getInstance().free(e->dState, e->deviceId, stream);
    if (e->useEvent != nullptr) cudaEventDestroy(e->useEvent);  // released once its pending record completes
  }
  for (size_t i = 0; i < reg.entries.size(); i++) {
    if (reg.entries[i].get() == e) {
      reg.entries.erase(reg.entries.begin() + static_cast<std::ptrdiff_t>(i));
      break;
    }
  }
  reg.size.store(static_cast<int>(reg.entries.size()), std::memory_order_release);
}

// An orphaned copy no open capture and no graph exec references any more is freed.
void collectLocked(RandomStateRegistry& reg, DeviceRandomState* e) {
  if (e->orphaned() && !e->referenced()) eraseLocked(reg, e);
}

// Ends capture record `index`: its copies are referenced by graphKey (nullptr: the capture
// produced no graph).
void endCaptureRecordLocked(RandomStateRegistry& reg, size_t index, const void* graphKey) {
  CaptureRecord record = std::move(reg.captures[index]);
  reg.captures.erase(reg.captures.begin() + static_cast<std::ptrdiff_t>(index));
  for (auto* e : record.entries) {
    e->openCaptures--;
    if (graphKey != nullptr) e->graphs.insert(graphKey);
  }
  for (auto* e : record.entries) {
    // A copy can be listed once per record; erase at most once.
    if (findByStateLocked(reg, e->dState) == e) collectLocked(reg, e);
  }
}

// The open capture `stream` belongs to (its origin stream, or a stream forked into it).
CaptureRecord* captureRecordLocked(RandomStateRegistry& reg, cudaStream_t stream) {
  for (auto& r : reg.captures)
    if (r.origin == stream) return &r;
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  unsigned long long id = 0;
  if (cudaStreamGetCaptureInfo(stream, &status, &id) != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }
  if (status != cudaStreamCaptureStatusActive || id == 0) return nullptr;
  for (auto& r : reg.captures)
    if (r.id == id) return &r;
  return nullptr;
}

// Whether the calling thread has an open capture. Records whose capture ended without the
// hooks (a stale capture ended by the plan's cleanup) are retired here.
bool thisThreadIsCapturingLocked(RandomStateRegistry& reg) {
  if (reg.captures.empty()) return false;
  const std::thread::id self = std::this_thread::get_id();
  bool capturing = false;
  for (size_t i = reg.captures.size(); i-- > 0;) {
    if (reg.captures[i].owner != self) continue;
    if (streamIsBeingCaptured(reg.captures[i].origin)) {
      capturing = true;
    } else {
      endCaptureRecordLocked(reg, i, nullptr);
    }
  }
  return capturing;
}

void noteCapturedLocked(CaptureRecord& record, DeviceRandomState& e) {
  for (auto* seen : record.entries)
    if (seen == &e) return;
  record.entries.push_back(&e);
  e.openCaptures++;
}

// A host write made while the calling thread captures (an op body applying its seed argument)
// happens once, at capture time. The thread's open captures keep it until the op's launch
// records it (recordCaptureHostWriteLocked).
void noteCaptureHostWriteLocked(RandomStateRegistry& reg, const RandomGenerator* host) {
  if (!thisThreadIsCapturingLocked(reg)) return;
  const std::thread::id self = std::this_thread::get_id();
  for (auto& r : reg.captures) {
    if (r.owner != self) continue;
    if (std::find(r.hostWrites.begin(), r.hostWrites.end(), host) == r.hostWrites.end()) r.hostWrites.push_back(host);
  }
}

// The launch that follows a capture-time host write records it as a device write of the written
// value, so every replay rewrites the copy exactly as the op body did at capture time. Writes made
// before the capture are not recorded: the flush before each launch refreshes a lagging copy, and
// a node would reset the state on every replay.
void recordCaptureHostWriteLocked(RandomStateRegistry& reg, DeviceRandomState& e, cudaStream_t stream) {
  if (e.host == nullptr) return;
  const std::thread::id self = std::this_thread::get_id();
  bool written = false;
  for (auto& r : reg.captures) {
    if (r.owner != self) continue;
    auto it = std::find(r.hostWrites.begin(), r.hostWrites.end(), e.host);
    if (it == r.hostWrites.end()) continue;
    r.hostWrites.erase(it);
    written = true;
  }
  if (!written) return;
  RandomGenerator value = *e.host;
  randomStateSetKernel<<<1, 1, 0, stream>>>(e.dState, value);
  throwOnLaunchError("RandomGenerator device state captured host write");
}

RandomStateLease scratchLease(RandomGenerator* host, cudaStream_t stream, RandomStateLease lease) {
  // No device copy: the per-launch upload this launcher always used.
  auto& pool = memory::CudaMemoryPool::getInstance();
  void* mem = pool.allocate(sizeof(RandomGenerator), lease.deviceId, stream);
  if (mem == nullptr) THROW_EXCEPTION("execRandom: RandomGenerator scratch state allocation failed");
  const cudaError_t copied =
      memory::CudaMemoryPool::memcpyAsync(mem, host, sizeof(RandomGenerator), cudaMemcpyHostToDevice, stream);
  if (copied != cudaSuccess) {
    // No lease reaches the caller, so no advance would release the scratch state.
    pool.free(mem, lease.deviceId, stream);
    checkCudaErrors(copied);
  }
  lease.device = static_cast<RandomGenerator*>(mem);
  lease.scratch = true;
  return lease;
}

}  // namespace

RandomStateLease randomStateAcquire(RandomGenerator* host, void* cudaStream) {
  if (host == nullptr) THROW_EXCEPTION("randomStateAcquire: RandomGenerator pointer is nullptr");
  auto stream = static_cast<cudaStream_t>(cudaStream);
  RandomStateLease lease;
  cudaGetDevice(&lease.deviceId);
  lease.capturing = streamIsBeingCaptured(stream);
  if (!lease.capturing && !mayBeRegistered(host)) return scratchLease(host, stream, lease);

  auto& reg = registry();
  std::unique_lock<std::mutex> lock(reg.mutex);
  DeviceRandomState* e = findLocked(reg, host, lease.deviceId);
  if (lease.capturing) {
    if (e == nullptr) {
      std::string message = "randomStateAcquire: random op captured with generator " +
                            std::to_string(reinterpret_cast<uintptr_t>(host)) + " which has no device copy on device " +
                            std::to_string(lease.deviceId) +
                            "; a capture never allocates: prepare it first (randomStatePrepareOnDevice; plans do "
                            "this in bindRandomGenerator for every device their segments target)";
      THROW_EXCEPTION(message.c_str());
    }
    CaptureRecord* record = captureRecordLocked(reg, stream);
    if (record == nullptr) {
      THROW_EXCEPTION(
          "randomStateAcquire: random op recorded in a CUDA graph capture that was not begun through "
          "CudaGraphHandle, LaunchContext or CudaGraphScheduler: its launches could not keep the generator's stream");
    }
    // A lagging copy is refreshed by the flush before this graph's first launch: a write
    // recorded here would reset the state on every replay. Only the op body's own capture-time
    // write is recorded.
    noteCapturedLocked(*record, *e);
    recordCaptureHostWriteLocked(reg, *e, stream);
    lease.device = e->dState;
    return lease;
  }
  if (e == nullptr) {
    if (!hasCopyLocked(reg, host)) {
      lock.unlock();
      return scratchLease(host, stream, lease);
    }
    // Another device holds a copy (possibly ahead of the host): this device gets its own copy,
    // refreshed device-to-device below, so no host read-back is needed.
    e = createLocked(reg, host, lease.deviceId);
  }
  refreshLocked(reg, *e, stream);
  lease.device = e->dState;
  return lease;
}

void randomStateAdvance(RandomGenerator* host, const RandomStateLease& lease, void* cudaStream, uint64_t steps,
                        uint64_t repeats) {
  auto stream = static_cast<cudaStream_t>(cudaStream);
  if (lease.scratch) {
    memory::CudaMemoryPool::getInstance().free(lease.device, lease.deviceId, stream);
    for (uint64_t r = 0; r < repeats; r++) host->rewindH(steps);
    return;
  }
  if (repeats > 0) {
    randomStateAdvanceKernel<<<1, 1, 0, stream>>>(lease.device, steps, repeats);
    throwOnLaunchError("RandomGenerator device state advance");
  }
  if (lease.capturing) return;  // graph launches advance the copy (randomStateFlushForLaunch)

  auto& reg = registry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  DeviceRandomState* e = findByStateLocked(reg, lease.device);
  if (e == nullptr) return;
  if (repeats > 0 && e->host != nullptr) {
    if (!e->ahead) {
      // Lockstep: the host advances exactly like the copy, so eager host reads need no read-back.
      for (uint64_t r = 0; r < repeats; r++) e->host->rewindH(steps);
      noteHostValueLocked(reg, e->host);
    }
    markOthersStaleLocked(reg, *e);
  }
  recordUseLocked(*e, stream);
}

void randomStateHostWritten(RandomGenerator* host) {
  if (host == nullptr || !mayBeRegistered(host)) return;
  auto& reg = registry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  markHostWrittenLocked(reg, host);
  noteCaptureHostWriteLocked(reg, host);
}

void randomStateSyncToHost(RandomGenerator* host) {
  if (host == nullptr || !mayBeRegistered(host)) return;
  auto& reg = registry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  if (thisThreadIsCapturingLocked(reg)) return;  // no host waits inside a capture
  detectDirectHostWriteLocked(reg, host);
  DeviceRandomState* ahead = newestCopyLocked(reg, host);
  if (ahead != nullptr) pullLocked(reg, *ahead);
}

void randomStateRelease(RandomGenerator* host) {
  if (host == nullptr || !mayBeRegistered(host)) return;
  auto& reg = registry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  for (size_t i = reg.entries.size(); i-- > 0;) {
    DeviceRandomState* e = reg.entries[i].get();
    if (e->host != host) continue;
    if (e->referenced()) {
      // A live graph still reads (and advances) this copy: it stays, detached, until the last
      // graph exec that baked it is destroyed.
      e->formerHost = host;
      e->host = nullptr;
      e->stale = false;
      e->ahead = false;
    } else {
      eraseLocked(reg, e);
    }
  }
}

void randomStatePrepareOnDevice(RandomGenerator* host, int deviceId) {
  if (host == nullptr) return;
  requireDeviceIndex(deviceId);
  auto& reg = registry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  if (thisThreadIsCapturingLocked(reg)) {
    THROW_EXCEPTION("randomStatePrepareOnDevice: called inside a CUDA graph capture; prepare before capturing");
  }
  if (findLocked(reg, host, deviceId) == nullptr) createLocked(reg, host, deviceId);
}

void randomStatePrepare(RandomGenerator* host) {
  int deviceId = 0;
  cudaGetDevice(&deviceId);
  randomStatePrepareOnDevice(host, deviceId);
}

void randomStateAssign(RandomGenerator* dst, RandomGenerator* src) {
  if (dst == nullptr || src == nullptr || dst == src) return;
  if (!mayBeRegistered(src)) {
    *dst = *src;
    randomStateHostWritten(dst);
    return;
  }
  auto& reg = registry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  detectDirectHostWriteLocked(reg, src);
  DeviceRandomState* source = newestCopyLocked(reg, src);
  if (source == nullptr) {
    // src's host value is its newest value.
    *dst = *src;
    markHostWrittenLocked(reg, dst);
    return;
  }
  DeviceRandomState* target = findLocked(reg, dst, source->deviceId);
  if (target == nullptr) target = createLocked(reg, dst, source->deviceId);
  {
    DeviceSwitch onDevice(source->deviceId);
    cudaStream_t stream = serviceStreamLocked(reg, source->deviceId);
    orderAfterUsesLocked(reg, *source, stream);
    orderAfterUsesLocked(reg, *target, stream);
    throwOnCuda(memory::CudaMemoryPool::memcpyAsync(target->dState, source->dState, sizeof(RandomGenerator),
                                                    cudaMemcpyDeviceToDevice, stream),
                "device-side assignment");
    recordUseLocked(*source, stream);
    recordUseLocked(*target, stream);
  }
  // The root state never advances on the device, so dst's host root is set now; its node state
  // lags the copy, which is marked ahead.
  dst->setRootState(src->rootState());
  noteHostValueLocked(reg, dst);
  target->stale = false;
  target->ahead = true;
  markOthersStaleLocked(reg, *target);
}

uint64_t randomStateHostSyncCount() { return registry().hostSyncs.load(std::memory_order_relaxed); }

void randomStateCaptureBegin(void* cudaStream) {
  auto stream = static_cast<cudaStream_t>(cudaStream);
  CaptureRecord record;
  record.origin = stream;
  record.owner = std::this_thread::get_id();
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  if (cudaStreamGetCaptureInfo(stream, &status, &record.id) != cudaSuccess) {
    cudaGetLastError();
    record.id = 0;
  }
  auto& reg = registry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  // A record left on this stream belongs to a capture that ended without the hooks.
  for (size_t i = reg.captures.size(); i-- > 0;)
    if (reg.captures[i].origin == stream) endCaptureRecordLocked(reg, i, nullptr);
  reg.captures.push_back(std::move(record));
}

void randomStateCaptureEnd(void* cudaStream, const void* graphKey) {
  auto stream = static_cast<cudaStream_t>(cudaStream);
  auto& reg = registry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  for (size_t i = reg.captures.size(); i-- > 0;) {
    if (reg.captures[i].origin != stream) continue;
    endCaptureRecordLocked(reg, i, graphKey);
    return;
  }
}

void randomStateCaptureAbort(void* cudaStream) { randomStateCaptureEnd(cudaStream, nullptr); }

void randomStateForgetGraph(const void* graphKey) {
  if (graphKey == nullptr || registry().size.load(std::memory_order_acquire) == 0) return;
  auto& reg = registry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  for (size_t i = reg.entries.size(); i-- > 0;) {
    DeviceRandomState* e = reg.entries[i].get();
    if (e->graphs.erase(graphKey) == 0) continue;
    collectLocked(reg, e);
  }
}

void randomStateMoveGraph(const void* fromKey, const void* toKey) {
  if (fromKey == nullptr || fromKey == toKey || registry().size.load(std::memory_order_acquire) == 0) return;
  auto& reg = registry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  for (size_t i = reg.entries.size(); i-- > 0;) {
    DeviceRandomState* e = reg.entries[i].get();
    if (e->graphs.erase(fromKey) == 0) continue;
    if (toKey != nullptr) {
      e->graphs.insert(toKey);
    } else {
      collectLocked(reg, e);
    }
  }
}

void randomStateAliasGraph(const void* fromKey, const void* toKey) {
  if (fromKey == nullptr || toKey == nullptr || fromKey == toKey ||
      registry().size.load(std::memory_order_acquire) == 0)
    return;
  auto& reg = registry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  for (auto& e : reg.entries)
    if (e->graphs.count(fromKey) != 0) e->graphs.insert(toKey);
}

void randomStateFlushForLaunch(const void* graphKey, void* cudaStream) {
  auto& reg = registry();
  if (graphKey == nullptr || reg.size.load(std::memory_order_acquire) == 0) return;
  auto stream = static_cast<cudaStream_t>(cudaStream);
  int deviceId = 0;
  cudaGetDevice(&deviceId);
  std::lock_guard<std::mutex> lock(reg.mutex);
  int capturingState = -1;  // lazily queried: a launch nested in a capture must not record the write
  for (auto& owned : reg.entries) {
    DeviceRandomState& e = *owned;
    if (e.deviceId != deviceId || e.graphs.count(graphKey) == 0) continue;
    if (capturingState < 0) capturingState = streamIsBeingCaptured(stream) ? 1 : 0;
    if (capturingState == 0) refreshLocked(reg, e, stream);
    // This launch may advance the copy: it holds the newest value afterwards.
    if (e.host != nullptr) {
      e.ahead = true;
      markOthersStaleLocked(reg, e);
    }
  }
}

void randomStateLaunched(const void* graphKey, void* cudaStream) {
  auto& reg = registry();
  if (graphKey == nullptr || reg.size.load(std::memory_order_acquire) == 0) return;
  auto stream = static_cast<cudaStream_t>(cudaStream);
  int deviceId = 0;
  cudaGetDevice(&deviceId);
  std::lock_guard<std::mutex> lock(reg.mutex);
  int capturingState = -1;
  for (auto& owned : reg.entries) {
    DeviceRandomState& e = *owned;
    if (e.deviceId != deviceId || e.graphs.count(graphKey) == 0) continue;
    if (capturingState < 0) capturingState = streamIsBeingCaptured(stream) ? 1 : 0;
    if (capturingState == 0) recordUseLocked(e, stream);
  }
}

}  // namespace graph
}  // namespace sd

namespace {

// The one launch every execRandom overload makes: the operands
// kernelspec::requireRandomGenerationWiring passes reach the kernel, the rest are null, so the
// arity launched is the wiring's.
void launchRandom(sd::LaunchContext* lc, int opNum, sd::Pointer stateHost,
                  const sd::kernelspec::RandomGenerationWiring& wiring, sd::LongType const* hXShapeInfo,
                  void const* dX, sd::LongType const* dXShapeInfo, sd::LongType const* hYShapeInfo, void const* dY,
                  sd::LongType const* dYShapeInfo, sd::LongType const* hZShapeInfo, void* dZ,
                  sd::LongType const* dZShapeInfo, void* extraArguments) {
  const auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  // The op reads every operand it is given as z's type.
  if (wiring.passX && sd::ArrayOptions::dataType(hXShapeInfo) != zType)
    THROW_EXCEPTION("execRandom: x must have the output's data type");
  if (wiring.passY && sd::ArrayOptions::dataType(hYShapeInfo) != zType)
    THROW_EXCEPTION("execRandom: y must have the output's data type");
  // A zero-extent output draws nothing and leaves the generator as it was (ADR-0126): no
  // lease, no launch, no advance (advancing by 0 steps still moves the state).
  if (shape::length(hZShapeInfo) == 0) return;

  auto stream = lc->getCudaStream();
  auto rng = reinterpret_cast<sd::graph::RandomGenerator*>(stateHost);
  dim3 launchDims = getLaunchDims("random");
  void const* x = wiring.passX ? dX : nullptr;
  sd::LongType const* xShapeInfo = wiring.passX ? dXShapeInfo : nullptr;
  // The kernel reads the generator through a device pointer; under CUDA graph capture that
  // pointer is the generator's persistent device copy, advanced inside the graph below.
  auto lease = sd::graph::randomStateAcquire(rng, *stream);

  try {
    if (wiring.passY) {
      BUILD_SINGLE_SELECTOR(zType, functions::random::RandomFunction,
                            ::executeCudaTriple(launchDims, stream, opNum, lease.device, x, xShapeInfo, dY,
                                                dYShapeInfo, dZ, dZShapeInfo, extraArguments),
                            SD_FLOAT_TYPES);
    } else if (wiring.passX) {
      BUILD_SINGLE_SELECTOR(
          zType, functions::random::RandomFunction,
          ::executeCudaDouble(launchDims, stream, opNum, lease.device, x, xShapeInfo, dZ, dZShapeInfo, extraArguments),
          SD_FLOAT_TYPES);
    } else {
      BUILD_SINGLE_SELECTOR(zType, functions::random::RandomFunction,
                            ::executeCudaSingle(launchDims, stream, opNum, lease.device, dZ, dZShapeInfo,
                                                extraArguments),
                            SD_FLOAT_TYPES);
    }
  } catch (...) {
    // Zero repeats releases the lease (a scratch copy included) without advancing, so a rejected
    // launch leaves the generator as it was.
    sd::graph::randomStateAdvance(rng, lease, *stream, 0, 0);
    throw;
  }

  sd::graph::randomStateAdvance(rng, lease, *stream, static_cast<uint64_t>(shape::length(hZShapeInfo)));
}

}  // namespace

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execRandom(sd::LaunchContext* lc, int opNum, sd::Pointer stateHost, void* hZ,
                                     sd::LongType const* hZShapeInfo, void* dZ, sd::LongType const* dZShapeInfo,
                                     void* extraArguments) {
  // Validate stateHost pointer - it must point to a valid RandomGenerator object
  if (stateHost == nullptr) {
    THROW_EXCEPTION("execRandom: stateHost is nullptr - RandomGenerator pointer is invalid");
  }
  const auto wiring =
      sd::kernelspec::requireRandomGenerationWiring(opNum, /*hasX=*/false, /*hasY=*/false, /*yIsZ=*/false);
  launchRandom(lc, opNum, stateHost, wiring, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, hZShapeInfo, dZ,
               dZShapeInfo, extraArguments);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execRandom(sd::LaunchContext* lc, int opNum, sd::Pointer stateHost, void const* hX,
                                     sd::LongType const* hXShapeInfo, void const* dX, sd::LongType const* dXShapeInfo, void* hZ,
                                     sd::LongType const* hZShapeInfo, void* dZ, sd::LongType const* dZShapeInfo,
                                     void* extraArguments) {
  // Validate stateHost pointer - it must point to a valid RandomGenerator object
  if (stateHost == nullptr) {
    THROW_EXCEPTION("execRandom: stateHost is nullptr - RandomGenerator pointer is invalid");
  }
  const auto wiring =
      sd::kernelspec::requireRandomGenerationWiring(opNum, /*hasX=*/hX != nullptr, /*hasY=*/false, /*yIsZ=*/false);
  launchRandom(lc, opNum, stateHost, wiring, hXShapeInfo, dX, dXShapeInfo, nullptr, nullptr, nullptr, hZShapeInfo, dZ,
               dZShapeInfo, extraArguments);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execRandom(sd::LaunchContext* lc, int opNum, sd::Pointer stateHost, void const* hX,
                                     sd::LongType const* hXShapeInfo, void const* dX, sd::LongType const* dXShapeInfo,
                                     void const* hY, sd::LongType const* hYShapeInfo, void const* dY,
                                     sd::LongType const* dYShapeInfo, void* hZ, sd::LongType const* hZShapeInfo, void* dZ,
                                     sd::LongType const* dZShapeInfo, void* extraArguments) {
  // Validate stateHost pointer - it must point to a valid RandomGenerator object
  if (stateHost == nullptr) {
    THROW_EXCEPTION("execRandom: stateHost is nullptr - RandomGenerator pointer is invalid");
  }
  // y given as z (device-side: the kernel only sees device pointers) is the wiring's to read
  // (requireRandomGenerationWiring), never the kernel's.
  const auto wiring = sd::kernelspec::requireRandomGenerationWiring(opNum, /*hasX=*/hX != nullptr,
                                                                    /*hasY=*/hY != nullptr, /*yIsZ=*/dY == dZ);
  launchRandom(lc, opNum, stateHost, wiring, hXShapeInfo, dX, dXShapeInfo, hYShapeInfo, dY, dYShapeInfo, hZShapeInfo,
               dZ, dZShapeInfo, extraArguments);
}

////////////////////////////////////////////////////////////////////////
