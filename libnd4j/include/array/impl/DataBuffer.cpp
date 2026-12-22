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
// @author raver119@gmail.com
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <graph/DspDiagnostics.h>
#include <atomic>
#include <cstdint>
#include <array/DataBuffer.h>
#include <array/DataTypeUtils.h>
#include <execution/AffinityManager.h>
#include <helpers/logger.h>
#include <memory/MemoryCounter.h>
#include <system/CanaryConstants.h>
#include <system/Environment.h>
#include <system/PointerValidation.h>
#include <system/env_functions.h>
#include <sstream>
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
#include <cstdlib>
#include <cstring>
#include <execution/Threads.h>
#endif
#if defined(__linux__) && !defined(SD_VULKAN)
#include <mutex>
#include <sys/mman.h>
#include <unistd.h>
#include <unordered_map>
#endif

#if defined(SD_GCC_FUNCTRACE)
#include <array/DataBufferLifecycleTracker.h>
#endif
#if defined(SD_VULKAN)
#include <graph/vulkan/VulkanMemoryPool.h>
#endif

namespace sd {
#if defined(SD_VULKAN)
// Defined in array/vulkan/DataBuffer.cpp: the registry vulkanSuspend() sweeps
// (every buffer that holds a device special) and its device-loss state.
SD_LIB_EXPORT void vulkanDataBufferTrackSpecialHolder(DataBuffer* buffer);
SD_LIB_EXPORT void vulkanDataBufferForget(DataBuffer* buffer);
SD_LIB_EXPORT void vulkanDataBufferTransfer(DataBuffer* from, DataBuffer* to);
SD_LIB_EXPORT void vulkanDataBufferFlushPendingEager(const DataBuffer* buffer);
#endif
#if defined(__linux__) && !defined(SD_VULKAN)
namespace {
struct CpuLargeMmapRegistry_ {
  std::mutex mtx;
  std::unordered_map<void*, size_t> sizes;
  std::atomic<size_t> count{0};
  size_t pageSize = 4096u;
  CpuLargeMmapRegistry_() {
    long ps = ::sysconf(_SC_PAGESIZE);
    if (ps > 0 && (ps & (ps - 1)) == 0) pageSize = static_cast<size_t>(ps);
  }
};

CpuLargeMmapRegistry_& cpuLargeMmapRegistry_() {
  static auto* reg = new CpuLargeMmapRegistry_();
  return *reg;
}
}  // namespace

// Page-aligned OS-zeroed anonymous mapping for large CPU non-workspace buffers (>= 256 KB).
// Guarantees alignment >= 4096 (exceeding SD_DESIRED_ALIGNMENT) and kernel-provided zero pages
// without eager memset or physical page faults on untouched/dead buffers.
int8_t* cpuAllocateZeroedLargePrimaryBuffer(size_t dataBytes, size_t paddingBytes) {
  auto& reg = cpuLargeMmapRegistry_();
  const size_t rawBytes = dataBytes + paddingBytes + static_cast<size_t>(SD_ALLOC_PADDING);
  const size_t totalBytes = (rawBytes + reg.pageSize - 1u) & ~(reg.pageSize - 1u);
  if (totalBytes < rawBytes) return nullptr;
  void* ptr = ::mmap(nullptr, totalBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (ptr == MAP_FAILED || ptr == nullptr) return nullptr;
#if defined(MADV_HUGEPAGE)
  // Advise THP only on very large buffers (>= 32 MiB, e.g. 605 MB prefill logits, 41 MB causal masks)
  // to slash 155k 4 KiB page faults to ~300 2 MiB faults without triggering synchronous THP defrag
  // compaction on short-lived 3-12 MiB Vision frame buffers.
  if (totalBytes >= (32u << 20)) {
    ::madvise(ptr, totalBytes, MADV_HUGEPAGE);
  }
#endif
  {
    std::lock_guard<std::mutex> lock(reg.mtx);
    reg.sizes.emplace(ptr, totalBytes);
    reg.count.fetch_add(1u, std::memory_order_release);
  }
  auto* buf = static_cast<int8_t*>(ptr);
  CanaryConstants::fillHostCanary(buf + dataBytes);
  return buf;
}

bool cpuReleaseLargePrimaryBufferIfMapped(void* ptr) {
  if (ptr == nullptr) return false;
  auto& reg = cpuLargeMmapRegistry_();
  if ((reinterpret_cast<uintptr_t>(ptr) & (reg.pageSize - 1u)) != 0u ||
      reg.count.load(std::memory_order_acquire) == 0u) {
    return false;
  }
  size_t mappedBytes = 0;
  {
    std::lock_guard<std::mutex> lock(reg.mtx);
    auto it = reg.sizes.find(ptr);
    if (it == reg.sizes.end()) return false;
    mappedBytes = it->second;
    reg.sizes.erase(it);
    reg.count.fetch_sub(1u, std::memory_order_release);
  }
  ::munmap(ptr, mappedBytes);
  return true;
}
#endif
///// IMPLEMENTATION OF COMMON METHODS /////

////////////////////////////////////////////////////////////////////////
// default constructor
DataBuffer::DataBuffer() {
  if(sd::env_isLogNativeNDArrayCreation()) {
    printf("DataBuffer::DataBuffer() default constructor\n");
    fflush(stdout);
  }
  _primaryBuffer = nullptr;
  _specialBuffer = nullptr;
  _lenInBytes = 0;
  _dataType = INT8;
  _workspace = nullptr;
  _isOwnerPrimary = false;
  _isOwnerSpecial = false;
  _deviceId = AffinityManager::currentDeviceId();
#if defined(SD_GCC_FUNCTRACE)
  // - Stack trace capture via backward-cpp's backtrace() is NOT safe during early JVM initialization
  // - The JVM's memory mappings and signal handlers aren't fully set up yet
  // - This causes SIGSEGV crashes at addresses like 0x7f647edc2000 inside glibc internals
  // - A try-catch here cannot help: the SIGSEGV is a signal, not a C++ exception
  // - DataBufferLifecycleTracker already captures stack traces separately for leak detection
  // - The creationStackTrace was redundant and only used for constructor error messages
  // - Solution: Leave creationStackTrace as nullptr (getCreationTraceAsString() handles this gracefully)
  // - This eliminates crashes while preserving all leak detection functionality
  creationStackTrace = nullptr;
#endif
  setCountersToZero();
}

////////////////////////////////////////////////////////////////////////
// copy constructor
DataBuffer::DataBuffer(const DataBuffer& other) {
  if(other._dataType == DataType::UNKNOWN) {
    THROW_EXCEPTION("DataBuffer constructor: dataType is UNKNOWN !");
  }
  if(sd::env_isLogNativeNDArrayCreation()) {
    printf("DataBuffer::DataBuffer(const DataBuffer& other) copy constructor\n");
    fflush(stdout);
  }
  _lenInBytes = other._lenInBytes;
  _primaryAllocBytes = 0;
  _specialAllocBytes = 0;
  _dataType = other._dataType;
  _workspace = other._workspace;
#if defined(SD_GCC_FUNCTRACE)
  // Don't share stack traces - they will be created fresh when we allocate
  allocationStackTracePrimary = nullptr;
  allocationStackTraceSpecial = nullptr;
  creationStackTrace = nullptr;
#endif
  // A copy owns independent backend storage. Starting from null pointers is
  // required so allocateBuffers()/copyBufferFrom() perform the backend-native
  // deep copy instead of treating the source allocations as already present.
  _primaryBuffer = nullptr;
  _specialBuffer = nullptr;
  _isOwnerPrimary = false;
  _isOwnerSpecial = false;

#if defined(SD_GCC_FUNCTRACE)
  // - Stack trace capture via backward-cpp's backtrace() is NOT safe during early JVM initialization
  // - The JVM's memory mappings and signal handlers aren't fully set up yet
  // - This causes SIGSEGV crashes at addresses like 0x7f647edc2000 inside glibc internals
  // - A try-catch here cannot help: the SIGSEGV is a signal, not a C++ exception
  // - DataBufferLifecycleTracker already captures stack traces separately for leak detection
  // - The creationStackTrace was redundant and only used for constructor error messages
  // - Solution: Leave creationStackTrace as nullptr (getCreationTraceAsString() handles this gracefully)
  // - This eliminates crashes while preserving all leak detection functionality
  creationStackTrace = nullptr;
#endif

  _deviceId.store(other._deviceId.load());

  setCountersToZero();

  allocateBuffers();
  copyBufferFrom(other);
}

////////////////////////////////////////////////////////////////////////
DataBuffer::DataBuffer(void* primary, void* special, const size_t lenInBytes, const DataType dataType,
                       const bool isOwnerPrimary, const bool isOwnerSpecial, memory::Workspace* workspace) {
  if(dataType == DataType::UNKNOWN) {
    THROW_EXCEPTION("DataBuffer constructor: dataType is UNKNOWN !");
  }
  if(sd::env_isLogNativeNDArrayCreation()) {
    printf(
        "DataBuffer::DataBuffer(void* primary, void* special, const size_t lenInBytes, const DataType dataType, const bool isOwnerPrimary, const bool isOwnerSpecial, memory::Workspace* workspace) constructor\n");
    fflush(stdout);
  }
  _primaryBuffer = primary;
  _specialBuffer = special;
  _lenInBytes = lenInBytes;
  _dataType = dataType;
  _workspace = workspace;
  if (workspace != nullptr) {
    static std::atomic<int> wsCreateLogBudget{400};
    if (wsCreateLogBudget.fetch_sub(1) > 0) {
      DSP_DIAG(MEMORY, "DataBuffer CREATED workspace-attached: db=%p ws=%p bytes=%zu",
               (void*)this, (void*)workspace, (size_t)getLenInBytes());
    }
  }
  _isOwnerPrimary = isOwnerPrimary;
  _isOwnerSpecial = isOwnerSpecial;
  _deviceId = AffinityManager::currentDeviceId();
#if defined(SD_VULKAN)
  // An adopted Vulkan allocation belongs to the device the pool allocated it
  // on, not to the caller's current device. setSpecial/replaceSpecialBuffer
  // resolve it the same way; without it recordSpecialWriteEvent has no device.
  if (special != nullptr) {
    const int specialDevice = graph::VulkanMemoryPool::getInstance().getDeviceId(special);
    if (specialDevice >= 0) {
      _deviceId = specialDevice;
      _specialDeviceId.store(specialDevice);
    }
    vulkanDataBufferTrackSpecialHolder(this);
  }
#endif
#if defined(SD_GCC_FUNCTRACE)
  // - Stack trace capture via backward-cpp's backtrace() is NOT safe during early JVM initialization
  // - The JVM's memory mappings and signal handlers aren't fully set up yet
  // - This causes SIGSEGV crashes at addresses like 0x7f647edc2000 inside glibc internals
  // - A try-catch here cannot help: the SIGSEGV is a signal, not a C++ exception
  // - DataBufferLifecycleTracker already captures stack traces separately for leak detection
  // - The creationStackTrace was redundant and only used for constructor error messages
  // - Solution: Leave creationStackTrace as nullptr (getCreationTraceAsString() handles this gracefully)
  // - This eliminates crashes while preserving all leak detection functionality
  creationStackTrace = nullptr;
#endif
  setCountersToZero();

  // deletePrimary discharges an owned non-workspace primary, so adopting one charges it (as allocatePrimary would).
  if (_isOwnerPrimary && _primaryBuffer != nullptr && _workspace == nullptr) {
    if (sd::env_isCPU()) memory::MemoryCounter::getInstance().countIn(_deviceId, getLenInBytes());
    memory::MemoryCounter::getInstance().countIn(memory::MemoryType::HOST, getLenInBytes());
  }
#if defined(SD_VULKAN)
  // Vulkan deleteSpecial()/freeGpuOnStream discharge an owned special its
  // getLenInBytes() from the pool-recorded device, so adopting one takes that
  // charge here, exactly as allocateSpecial() and setSpecial(owner) do. The DSP
  // adopts pool allocations this way (cross-device input replicas and
  // requested-output copies); without the charge their release drove the
  // per-device counters negative.
  if (_isOwnerSpecial && _specialBuffer != nullptr && getLenInBytes() != 0) {
    const int specialDevice = _specialDeviceId.load();
    if (specialDevice < 0) {
      THROW_EXCEPTION("DataBuffer constructor: an adopted Vulkan special allocation has no pool device identity");
    }
    memory::MemoryCounter::getInstance().countIn(specialDevice, getLenInBytes());
    memory::MemoryCounter::getInstance().countIn(memory::MemoryType::DEVICE, getLenInBytes());
  }
#endif

  if (primary != nullptr) {
    readPrimary();
  }
  if (special != nullptr) {
    readSpecial();
  }
}

////////////////////////////////////////////////////////////////////////
DataBuffer::DataBuffer(void* primary, const size_t lenInBytes, const DataType dataType, const bool isOwnerPrimary,
                       memory::Workspace* workspace)
    : DataBuffer(primary, nullptr, lenInBytes, dataType, isOwnerPrimary, false, workspace) {
  if(dataType == DataType::UNKNOWN) {
    THROW_EXCEPTION("DataBuffer constructor: dataType is UNKNOWN !");
  }

  if(sd::env_isLogNativeNDArrayCreation()) {
    printf("DataBuffer::DataBuffer(void* primary, const size_t lenInBytes, const DataType dataType, const bool isOwnerPrimary, memory::Workspace* workspace) constructor\n");
    fflush(stdout);
  }

  if(primary != nullptr)
    syncToSpecial(true);

#if defined(SD_GCC_FUNCTRACE)
  // - Stack trace capture via backward-cpp's backtrace() is NOT safe during early JVM initialization
  // - The JVM's memory mappings and signal handlers aren't fully set up yet
  // - This causes SIGSEGV crashes at addresses like 0x7f647edc2000 inside glibc internals
  // - A try-catch here cannot help: the SIGSEGV is a signal, not a C++ exception
  // - DataBufferLifecycleTracker already captures stack traces separately for leak detection
  // - The creationStackTrace was redundant and only used for constructor error messages
  // - Solution: Leave creationStackTrace as nullptr (getCreationTraceAsString() handles this gracefully)
  // - This eliminates crashes while preserving all leak detection functionality
  creationStackTrace = nullptr;
#endif
}

////////////////////////////////////////////////////////////////////////
// copies data from hostBuffer to own memory buffer
DataBuffer::DataBuffer(const void* hostBuffer, const DataType dataType, const size_t lenInBytes,
                       memory::Workspace* workspace) {
  if(dataType == DataType::UNKNOWN) {
    THROW_EXCEPTION("DataBuffer constructor: dataType is UNKNOWN !");
  }

  if(sd::env_isLogNativeNDArrayCreation()) {
    printf("DataBuffer::DataBuffer(const void* hostBuffer, const DataType dataType, const size_t lenInBytes, memory::Workspace* workspace) constructor\n");
    fflush(stdout);
  }
  if (hostBuffer == nullptr) {
#if defined(SD_GCC_FUNCTRACE)
    std::string traceInfo = getCreationTraceAsString();
    std::string errorMsg = "DataBuffer constructor: can't be initialized with nullptr host buffer !";
    if (!traceInfo.empty()) {
      errorMsg += "\n\nDataBuffer allocation trace:\n" + traceInfo;
    }
    THROW_EXCEPTION(errorMsg.c_str());
#else
    THROW_EXCEPTION("DataBuffer constructor: can't be initialized with nullptr host buffer !");
#endif
  }
  if (lenInBytes == 0) {
#if defined(SD_GCC_FUNCTRACE)
    std::string traceInfo = getCreationTraceAsString();
    std::string errorMsg = "DataBuffer constructor: can't be initialized with zero length !";
    if (!traceInfo.empty()) {
      errorMsg += "\n\nDataBuffer allocation trace:\n" + traceInfo;
    }
    THROW_EXCEPTION(errorMsg.c_str());
#else
    THROW_EXCEPTION("DataBuffer constructor: can't be initialized with zero length !");
#endif
  }

  _primaryBuffer = nullptr;
  _specialBuffer = nullptr;
  _lenInBytes = lenInBytes;
  _dataType = dataType;
  _workspace = workspace;
  if (workspace != nullptr) {
    static std::atomic<int> wsCreateLogBudget{400};
    if (wsCreateLogBudget.fetch_sub(1) > 0) {
      DSP_DIAG(MEMORY, "DataBuffer CREATED workspace-attached: db=%p ws=%p bytes=%zu",
               (void*)this, (void*)workspace, (size_t)getLenInBytes());
    }
  }

  _deviceId = AffinityManager::currentDeviceId();

  setCountersToZero();

  allocateBuffers();

  copyBufferFromHost(hostBuffer, lenInBytes);

#if defined(SD_GCC_FUNCTRACE)
  // - Stack trace capture via backward-cpp's backtrace() is NOT safe during early JVM initialization
  // - The JVM's memory mappings and signal handlers aren't fully set up yet
  // - This causes SIGSEGV crashes at addresses like 0x7f647edc2000 inside glibc internals
  // - A try-catch here cannot help: the SIGSEGV is a signal, not a C++ exception
  // - DataBufferLifecycleTracker already captures stack traces separately for leak detection
  // - The creationStackTrace was redundant and only used for constructor error messages
  // - Solution: Leave creationStackTrace as nullptr (getCreationTraceAsString() handles this gracefully)
  // - This eliminates crashes while preserving all leak detection functionality
  creationStackTrace = nullptr;
#endif
}

////////////////////////////////////////////////////////////////////////
DataBuffer::DataBuffer(const sd::LongType lenInBytes, const DataType dataType, memory::Workspace* workspace,
                       const bool allocBoth) {

  if(dataType == DataType::UNKNOWN) {
    THROW_EXCEPTION("DataBuffer constructor: dataType is UNKNOWN !");
  }

  if(sd::env_isLogNativeNDArrayCreation()) {
    printf("DataBuffer::DataBuffer(const size_t lenInBytes, const DataType dataType, memory::Workspace* workspace, const bool allocBoth) constructor\n");
    fflush(stdout);
  }



  _dataType = dataType;
  _workspace = workspace;
  if (workspace != nullptr) {
    static std::atomic<int> wsCreateLogBudget{400};
    if (wsCreateLogBudget.fetch_sub(1) > 0) {
      DSP_DIAG(MEMORY, "DataBuffer CREATED workspace-attached: db=%p ws=%p bytes=%zu",
               (void*)this, (void*)workspace, (size_t)getLenInBytes());
    }
  }
  _lenInBytes = lenInBytes;

  _primaryBuffer = nullptr;
  _specialBuffer = nullptr;
  _isOwnerPrimary = false;
  _isOwnerSpecial = false;

  _deviceId = AffinityManager::currentDeviceId();

  setCountersToZero();

  allocateBuffers(allocBoth);
  // The fresh device copy is the authoritative one, but no stream has touched it: only the content
  // stamp is set. writeSpecial() would also record this thread's launch stream as a use, so the first
  // upload or free would wait for whatever that stream runs by then, work that never touched this buffer.
  // The allocation itself is ordered by the pool's readiness event.
  _writeSpecial.store(++_counter);

#if defined(SD_GCC_FUNCTRACE)
  // - Stack trace capture via backward-cpp's backtrace() is NOT safe during early JVM initialization
  // - The JVM's memory mappings and signal handlers aren't fully set up yet
  // - This causes SIGSEGV crashes at addresses like 0x7f647edc2000 inside glibc internals
  // - A try-catch here cannot help: the SIGSEGV is a signal, not a C++ exception
  // - DataBufferLifecycleTracker already captures stack traces separately for leak detection
  // - The creationStackTrace was redundant and only used for constructor error messages
  // - Solution: Leave creationStackTrace as nullptr (getCreationTraceAsString() handles this gracefully)
  // - This eliminates crashes while preserving all leak detection functionality
  creationStackTrace = nullptr;
#endif

}

////////////////////////////////////////////////////////////////////////
// move constructor
DataBuffer::DataBuffer(DataBuffer&& other) {

  if(other._dataType == DataType::UNKNOWN) {
    THROW_EXCEPTION("DataBuffer constructor: dataType is UNKNOWN !");
  }

  if(sd::env_isLogNativeNDArrayCreation()) {
    printf("DataBuffer::DataBuffer(DataBuffer&& other) move constructor\n");
    fflush(stdout);
  }
  _primaryBuffer = other._primaryBuffer;
  _specialBuffer = other._specialBuffer;
  _lenInBytes = other._lenInBytes;
  _primaryAllocBytes = other._primaryAllocBytes;
  _specialAllocBytes = other._specialAllocBytes;
  _dataType = other._dataType;
  _workspace = other._workspace;
  _isOwnerPrimary = other._isOwnerPrimary;
  _isOwnerSpecial = other._isOwnerSpecial;
  _deviceId.store(other._deviceId);
  _specialDeviceId.store(other._specialDeviceId.load());  // Also copy special device ID for multi-GPU

  // Move semantics: preserve counters exactly as-is from source.
  // copyCounters() swaps read↔write (it encodes the dup/copy relationship and is
  // only correct in DataBuffer::dup() where copyBufferFrom then calls writeSpecial()).
  // Using copyCounters here zeroes _writeSpecial when moving a device-written buffer
  // (_writeSpecial=N, _readPrimary=0 → dest._writeSpecial = src._readPrimary = 0),
  // making isSpecialActual()=FALSE and causing syncToSpecial() to H2D-overwrite the
  // valid device data with uninitialized host zeros.
  _counter.store(other._counter.load());
  _writePrimary.store(other._writePrimary.load());
  _writeSpecial.store(other._writeSpecial.load());
  _readPrimary.store(other._readPrimary.load());
  _readSpecial.store(other._readSpecial.load());
  _writeEvent = other._writeEvent;
  _writeEventRecorded.store(other._writeEventRecorded.load(std::memory_order_acquire),
                            std::memory_order_release);
  _writeEventDeviceId.store(other._writeEventDeviceId.load(std::memory_order_acquire),
                            std::memory_order_release);
  other._writeEvent = nullptr;
  other._writeEventRecorded.store(false, std::memory_order_release);
  other._writeEventDeviceId.store(-1, std::memory_order_release);
  // A device->host copy still in flight into the primary travels with the primary.
  _primaryPendingEvent = other._primaryPendingEvent;
  _primaryPendingRecorded.store(other._primaryPendingRecorded.load(std::memory_order_acquire),
                                std::memory_order_release);
  _primaryPendingEventDeviceId.store(other._primaryPendingEventDeviceId.load(std::memory_order_acquire),
                                     std::memory_order_release);
  other._primaryPendingEvent = nullptr;
  other._primaryPendingRecorded.store(false, std::memory_order_release);
  other._primaryPendingEventDeviceId.store(-1, std::memory_order_release);
  // The special buffer's pending uses travel with it, so its eventual free stays ordered.
  moveUseStreamsFrom(other);
#if defined(SD_GCC_FUNCTRACE)
  allocationStackTracePrimary = other.allocationStackTracePrimary;
  allocationStackTraceSpecial = other.allocationStackTraceSpecial;
  creationStackTrace = other.creationStackTrace;
  // Transfer ownership - null out the source pointers to prevent double-free
  other.allocationStackTracePrimary = nullptr;
  other.allocationStackTraceSpecial = nullptr;
  other.creationStackTrace = nullptr;
#endif
  other._primaryBuffer = other._specialBuffer = nullptr;
  other.setAllocFlags(false, false);
  other._lenInBytes = 0;
  other._primaryAllocBytes = 0;
  other._specialAllocBytes = 0;
#if defined(SD_VULKAN)
  vulkanDataBufferTransfer(&other, this);
#endif

#if defined(SD_GCC_FUNCTRACE)
  // - Stack trace capture via backward-cpp's backtrace() is NOT safe during early JVM initialization
  // - The JVM's memory mappings and signal handlers aren't fully set up yet
  // - This causes SIGSEGV crashes at addresses like 0x7f647edc2000 inside glibc internals
  // - A try-catch here cannot help: the SIGSEGV is a signal, not a C++ exception
  // - DataBufferLifecycleTracker already captures stack traces separately for leak detection
  // - The creationStackTrace was redundant and only used for constructor error messages
  // - Solution: Leave creationStackTrace as nullptr (getCreationTraceAsString() handles this gracefully)
  // - This eliminates crashes while preserving all leak detection functionality
  creationStackTrace = nullptr;
#endif
}

void DataBuffer::markConstant(bool reallyConstant) {
  isConstant = reallyConstant;
}

////////////////////////////////////////////////////////////////////////
// Frozen-phase mutation guard.
// Throws immediately if this buffer is registered in one or more frozen
// NativeDynamicShapePlan contexts. Call from any mutator that would change
// the identity of the backing storage (reallocate, free, setPrimary/Special,
// replaceSpecial, expand, migrate, close, etc.). Content-only writes
// (writePrimary/writeSpecial/syncTo*) must NOT call this — they don't change
// the underlying pointer.
void DataBuffer::throwIfFrozen(const char* op) const {
  int refCount = _frozenRefCount.load(std::memory_order_relaxed);
  if (refCount > 0) {
    char msg[384];
    snprintf(msg, sizeof(msg),
             "DataBuffer LIFECYCLE VIOLATION: %s called on frozen DataBuffer %p "
             "(frozenRefCount=%d, primary=%p, special=%p, lenInBytes=%lld) - "
             "mutation of identity during frozen-phase execution would invalidate "
             "baked-in GPU addresses held by frozen slot contexts / CUDA graph replay handles",
             op ? op : "<unknown>",
             static_cast<const void*>(this),
             refCount,
             _primaryBuffer,
             _specialBuffer,
             static_cast<long long>(_lenInBytes));
    THROW_EXCEPTION(msg);
  }
}

void DataBuffer::addFrozenRef() {
  std::lock_guard<std::mutex> lock(_deleteMutex);
  _frozenRefCount.fetch_add(1, std::memory_order_relaxed);
}

void DataBuffer::addLifetimeRef() {
  std::lock_guard<std::mutex> lock(_deleteMutex);
  ++_lifetimeRefCount;
}

void DataBuffer::removeFrozenRef() { removePlanRef(true); }
void DataBuffer::removeLifetimeRef() { removePlanRef(false); }

void DataBuffer::removePlanRef(bool frozen) {
  ReleaseKind kind = ReleaseKind::CLOSE;
  LongType bytes = 0;
  {
    std::lock_guard<std::mutex> lock(_deleteMutex);
    if (frozen) {
      const int count = _frozenRefCount.load(std::memory_order_relaxed);
      if (count <= 0) return;
      _frozenRefCount.store(count - 1, std::memory_order_release);
    } else {
      if (_lifetimeRefCount <= 0) return;
      --_lifetimeRefCount;
    }
    if (_frozenRefCount.load(std::memory_order_relaxed) != 0 || _lifetimeRefCount != 0 ||
        !_releasePending.exchange(false, std::memory_order_acq_rel)) return;
    kind = _pendingReleaseKind.load(std::memory_order_relaxed);
    bytes = _lenInBytes;
  }
  // Never release storage/delete the object under its own mutex. The pending
  // owner release was claimed above, so no other ref drain can delete it.
  try {
    performRelease(kind, nullptr);
  } catch (...) {
    // Preserve the existing no-throw deferred-release contract at teardown.
  }
  recordOwnerRelease(bytes);
  delete this;
}

bool DataBuffer::releaseForOwner(ReleaseKind kind, void* stream) {
  bool deferred = false;
  {
    // Serialize publishing owner release with the final reference drain.
    // Publishing first and then reading a count without this handoff allowed
    // a racing drain to delete this object before that read.
    std::lock_guard<std::mutex> lock(_deleteMutex);
    _pendingReleaseKind.store(kind, std::memory_order_relaxed);
    _pendingReleaseStream.store(nullptr, std::memory_order_relaxed);
    deferred = _frozenRefCount.load(std::memory_order_relaxed) > 0 || _lifetimeRefCount > 0;
    _releasePending.store(deferred, std::memory_order_release);
    if (deferred) ++_lifetimeRefCount;  // Retain identity through registry publication.
  }
  if (deferred) {
    struct NotificationLifetime {
      DataBuffer* buffer;
      ~NotificationLifetime() { buffer->removeLifetimeRef(); }
    } notificationLifetime{this};
    // Notify outside _deleteMutex to preserve lock order. The temporary ref
    // also prevents a delayed notification from marking a recycled address.
    notifyFrozenPinTrackerOfOwnerRelease(this);
    return false;
  }
  performRelease(kind, stream);
  return true;
}

////////////////////////////////////////////////////////////////////////
// Shared core of releaseForOwner() / removeFrozenRef()'s deferred drain-to-
// zero path (see DataBuffer.h). Never throws and never consults
// _frozenRefCount -- by the time either caller reaches this, it has already
// established that doing the release now is safe.
void DataBuffer::performRelease(ReleaseKind kind, void* stream) {
  switch (kind) {
    case ReleaseKind::FREE_GPU_ONLY:
      freeGpuOnlyNoGuard();
      break;
    case ReleaseKind::FREE_GPU_ON_STREAM:
      freeGpuOnStreamNoGuard(stream);
      break;
    case ReleaseKind::CLOSE:
    default:
      this->deleteBuffers();
      break;
  }
}

////////////////////////////////////////////////////////////////////////
// Owner-release accounting shared by removeFrozenRef()'s deferred
// drain-to-zero path and each backend's dbCloseGetDiagnostics()/
// dbCloseResetDiagnostics() (see the doc comment on recordOwnerRelease() in
// DataBuffer.h). Plain statics, not atomics in the header, so parsing this
// header for JNI bindings never sees an atomic in the class interface --
// exactly like the backends' own g_dbClose* counters, this file is compiled
// once per backend .so, so each backend gets its own independent instance.
namespace {
std::atomic<int64_t> g_ownerReleaseDeletedCount{0};
std::atomic<int64_t> g_ownerReleaseFreedBytes{0};
}  // namespace

void DataBuffer::recordOwnerRelease(sd::LongType bytes) {
  g_ownerReleaseDeletedCount.fetch_add(1, std::memory_order_relaxed);
  g_ownerReleaseFreedBytes.fetch_add(static_cast<int64_t>(bytes), std::memory_order_relaxed);
}

int64_t DataBuffer::ownerReleaseDeletedCount() {
  return g_ownerReleaseDeletedCount.load(std::memory_order_relaxed);
}

int64_t DataBuffer::ownerReleaseFreedBytes() {
  return g_ownerReleaseFreedBytes.load(std::memory_order_relaxed);
}

void DataBuffer::resetOwnerReleaseStats() {
  g_ownerReleaseDeletedCount.store(0, std::memory_order_relaxed);
  g_ownerReleaseFreedBytes.store(0, std::memory_order_relaxed);
}

////////////////////////////////////////////////////////////////////////
// Host-read accounting (see recordHostRead() in DataBuffer.h). Same plain-static
// pattern as the owner-release counters: one instance per backend .so.
namespace {
std::atomic<int64_t> g_hostReadCount{0};
std::atomic<int64_t> g_hostReadBytes{0};
std::atomic<int64_t> g_hostWideReadCount{0};
std::atomic<int64_t> g_hostWideReadThreshold{INT64_MAX};
}  // namespace

void DataBuffer::recordHostRead(sd::LongType bytes, sd::LongType elements) {
  g_hostReadCount.fetch_add(1, std::memory_order_relaxed);
  g_hostReadBytes.fetch_add(static_cast<int64_t>(bytes), std::memory_order_relaxed);
  if (static_cast<int64_t>(elements) >= g_hostWideReadThreshold.load(std::memory_order_relaxed))
    g_hostWideReadCount.fetch_add(1, std::memory_order_relaxed);
}

int64_t DataBuffer::hostReadCount() { return g_hostReadCount.load(std::memory_order_relaxed); }

int64_t DataBuffer::hostReadBytes() { return g_hostReadBytes.load(std::memory_order_relaxed); }

int64_t DataBuffer::hostWideReadCount() { return g_hostWideReadCount.load(std::memory_order_relaxed); }

void DataBuffer::setHostWideReadThreshold(sd::LongType elements) {
  // Zero or negative switches wide counting off ("never"), the default.
  g_hostWideReadThreshold.store(elements > 0 ? static_cast<int64_t>(elements) : INT64_MAX,
                                std::memory_order_relaxed);
}

void DataBuffer::resetHostReadStats() {
  g_hostReadCount.store(0, std::memory_order_relaxed);
  g_hostReadBytes.store(0, std::memory_order_relaxed);
  g_hostWideReadCount.store(0, std::memory_order_relaxed);
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::moveUseStreamsFrom(const DataBuffer& other) {
  std::lock_guard<std::mutex> lockOther(other._useStreamsMutex);
  std::lock_guard<std::mutex> lockThis(_useStreamsMutex);
  for (int i = 0; i < kUseStreamSlots; i++) {
    _useStreams[i] = other._useStreams[i];
    _useStreamDevices[i] = other._useStreamDevices[i];
    other._useStreams[i] = nullptr;
    other._useStreamDevices[i] = -1;
  }
  _useStreamCount = other._useStreamCount;
  other._useStreamCount = 0;
  _lastUseStream.store(other._lastUseStream.load(std::memory_order_acquire), std::memory_order_release);
  other._lastUseStream.store(nullptr, std::memory_order_release);
  _untrackedUse.store(other._untrackedUse.load(std::memory_order_acquire), std::memory_order_release);
  other._untrackedUse.store(false, std::memory_order_release);
}

////////////////////////////////////////////////////////////////////////
// Validation method following DirectShapeTrie pattern
// Checks for use-after-free, corrupted pointers, and invalid state
void DataBuffer::validateIntegrity() const {
  // Check magic number first - if wrong, pointer is dangling/corrupted
  if (_magicNumber != MAGIC_NUMBER) {
    // Magic number doesn't match - this is a freed/corrupted DataBuffer!
    std::stringstream ss;
    ss << "DataBuffer integrity check FAILED!\n";
    ss << "  Expected magic number: 0x" << std::hex << MAGIC_NUMBER << "\n";
    ss << "  Actual magic number: 0x" << std::hex << _magicNumber << "\n";
    ss << "  Likely causes:\n";
    ss << "    1. Use-after-free: DataBuffer was deleted but pointer still used\n";
    ss << "    2. Corrupted pointer: Pointer points to invalid memory\n";
    ss << "    3. Uninitialized memory: DataBuffer was never properly constructed\n";
    ss << "  This indicates a SERIOUS BUG in buffer lifecycle management!\n";
    ss << "  Check where this DataBuffer pointer came from and ensure it's still valid.\n";
    THROW_EXCEPTION(ss.str().c_str());
  }

  // Check if buffer has been closed
  if (closed) {
    std::stringstream ss;
    ss << "DataBuffer integrity check FAILED!\n";
    ss << "  Buffer has been closed (freed) but is still being accessed\n";
    ss << "  Magic number is valid (0x" << std::hex << _magicNumber << ") but closed flag is true\n";
    ss << "  This indicates use-after-close: buffer was explicitly closed but pointer retained\n";
    THROW_EXCEPTION(ss.str().c_str());
  }

  // Sanity check data type
  if (_dataType == DataType::UNKNOWN) {
    std::stringstream ss;
    ss << "DataBuffer integrity check FAILED!\n";
    ss << "  DataType is UNKNOWN - buffer was not properly initialized\n";
    THROW_EXCEPTION(ss.str().c_str());
  }

  // Sanity check length (negative or excessively large values indicate corruption)
  if (_lenInBytes < 0 || _lenInBytes > (1LL << 40)) {  // 1TB limit
    std::stringstream ss;
    ss << "DataBuffer integrity check FAILED!\n";
    ss << "  Length is invalid: " << _lenInBytes << " bytes\n";
    ss << "  Valid range is 0 to " << (1LL << 40) << " bytes (1TB)\n";
    ss << "  This indicates memory corruption\n";
    THROW_EXCEPTION(ss.str().c_str());
  }

  // Validate canary values to detect buffer overruns.
  // FIX: Skip canary check for zero-length buffers - the canary would be at offset 0
  // (start of buffer), and any write to the buffer would corrupt it.
  // Only an owned padded allocation made at the current length has its canary at _lenInBytes: a borrowed
  // primary has none, and after a length change (setSpecialBuffer) the canary is still at the old length.
  if (_workspace == nullptr && _isOwnerPrimary && _lenInBytes > 0 && _primaryBuffer != nullptr &&
      _primaryAllocBytes == _lenInBytes + HOST_ALLOC_PADDING) {
    // Only the HOST_CANARY_FILL_BYTES prefix of the padding is filled (see CanaryConstants), so that is
    // exactly the region verified here and in deletePrimary().
    static_assert(sd::CanaryConstants::HOST_CANARY_FILL_BYTES <= HOST_ALLOC_PADDING,
                  "the canary prefix must fit inside the host allocation padding");
    const uint64_t* canary = reinterpret_cast<const uint64_t*>(
        static_cast<const int8_t*>(_primaryBuffer) + _lenInBytes);
    const sd::LongType corrupted = sd::CanaryConstants::firstCorruptedHostCanary(canary);
    if (corrupted >= 0) {
      const size_t i = static_cast<size_t>(corrupted);
      std::stringstream ss;
      ss << "DataBuffer integrity check FAILED - BUFFER OVERRUN DETECTED!\n";
      ss << "  Canary value at offset " << (i * sizeof(uint64_t)) << " is corrupted\n";
      ss << "  Expected: 0xDEADBEEFCAFEBABE\n";
      ss << "  Actual: 0x" << std::hex << canary[i] << "\n";
      ss << std::dec;
      ss << "  Buffer size: " << _lenInBytes << " bytes (allocBytes=" << _primaryAllocBytes << ")\n";
      ss << "  DataBuffer this=" << (void*)this << " primaryBuffer=" << _primaryBuffer << "\n";
      ss << "  DataType=" << (int)_dataType << " isConstant=" << isConstant << " workspace=" << (void*)_workspace << "\n";
      ss << "  This indicates an operation wrote past the end of the buffer!\n";
      THROW_EXCEPTION(ss.str().c_str());
    }
  }
}

////////////////////////////////////////////////////////////////////////
void* DataBuffer::primary() {
  return _primaryBuffer;
}

////////////////////////////////////////////////////////////////////////
void* DataBuffer::special() {
  return _specialBuffer;
}

////////////////////////////////////////////////////////////////////////
DataType DataBuffer::getDataType() { return _dataType; }

////////////////////////////////////////////////////////////////////////
size_t DataBuffer::getLenInBytes() const {
  // Check if buffer has been closed/freed
  if(closed) {
    return 0;
  }
  //we need minimum 1 for scalars
  if(_lenInBytes == 0) {
   if(_dataType == DataType::UNKNOWN) {
     THROW_EXCEPTION("DataBuffer getLenInBytes: dataType is UNKNOWN !");
   }
    return DataTypeUtils::sizeOfElement(_dataType);
  }
  return _lenInBytes;
}
size_t DataBuffer::getNumElements()   {
  return _lenInBytes / DataTypeUtils::sizeOfElement(getDataType());
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::allocatePrimary() {
  // Fast path: if primary buffer already exists, no mutation — skip frozen guard.
  if (_primaryBuffer != nullptr) return;
  // Allocating HOST (primary) memory does NOT change the device pointer (_specialBuffer)
  // that frozen DSP plans bake into GPU kernel arguments / CUDA graph replay handles.
  // Only block mutations that change _specialBuffer (the GPU address).
  // This allows safe host-side readback of frozen GPU-only buffers (e.g. when a
  // different plan shares a weight buffer that was frozen by another plan).
#if defined(SD_GCC_FUNCTRACE)
  // DataBufferLifecycleTracker already captures allocations for leak detection
  if(allocationStackTracePrimary != nullptr) {
    delete allocationStackTracePrimary;
    allocationStackTracePrimary = nullptr;
  }
#endif
  {
    auto deviceId = AffinityManager::currentDeviceId();
    // check if this allocation won't bring us above limit
    if (_workspace == nullptr) {
      // Proactive soft limit check: reject early if system RAM usage exceeds threshold.
      // This prevents cumulative exhaustion from many small allocations (e.g. DSP warmup)
      // that individually succeed but collectively push the system into swap/OOM.
      if (!memory::MemoryCounter::getInstance().validateSoftLimit(getLenInBytes())) {
        std::string __alloc_msg = std::string("Allocation would breach CPU soft memory limit") +
            "; Limit bytes: [" + std::to_string(memory::MemoryCounter::getInstance().allocatedGroup(memory::MemoryType::HOST)) +
            "]; Requested bytes: [" + std::to_string(getLenInBytes()) + "]";
        THROW_EXCEPTION(__alloc_msg.c_str());
      }

      if (sd::env_isCPU()) {
        // on cpu backend we validate against device 0 for now
        if (!memory::MemoryCounter::getInstance().validate(getLenInBytes())) {
          std::string __alloc_msg = std::string("Requested amount exceeds HOST device limits") +
              "; Limit bytes: [" + std::to_string(memory::MemoryCounter::getInstance().deviceLimit(deviceId)) +
              "]; Requested bytes: [" + std::to_string(getLenInBytes()) + "]";
          THROW_EXCEPTION(__alloc_msg.c_str());
        }
      } else {
        // in heterogenuous mode we validate against device group
        if (!memory::MemoryCounter::getInstance().validateGroup(memory::MemoryType::HOST, getLenInBytes())) {
          std::string __alloc_msg = std::string("Requested amount exceeds HOST group limits") +
              "; Limit bytes: [" + std::to_string(memory::MemoryCounter::getInstance().groupLimit(memory::MemoryType::HOST)) +
              "]; Requested bytes: [" + std::to_string(getLenInBytes()) + "]";
          THROW_EXCEPTION(__alloc_msg.c_str());
        }
      }
    }



    // Add padding for non-workspace heap allocations. C++ ops can overrun output
    // buffers by a few bytes, corrupting adjacent glibc malloc chunk headers.
    // Workspace allocations use bump allocation where overruns are harmless.
    // The heap path zeroes only the data and writes only the canary prefix of the padding
    // (allocateCanaryPaddedHostBuffer); ALLOCATE would zero-fill the whole padding as well.
    size_t allocSize = getLenInBytes() + (_workspace == nullptr ? static_cast<size_t>(HOST_ALLOC_PADDING) : 0);
    if (_workspace == nullptr) {
#if defined(__linux__) && !defined(SD_VULKAN)
      const size_t dataBytes = static_cast<size_t>(getLenInBytes());
      if (dataBytes >= 262144u) {
        _primaryBuffer = cpuAllocateZeroedLargePrimaryBuffer(dataBytes, static_cast<size_t>(HOST_ALLOC_PADDING));
      }
      if (_primaryBuffer == nullptr) {
        _primaryBuffer = sd::allocateCanaryPaddedHostBuffer(dataBytes, static_cast<size_t>(HOST_ALLOC_PADDING));
      }
#elif !defined(SD_CUDA) && !defined(SD_VULKAN) && defined(SD_ALIGNED_ALLOC)
      const size_t dataBytes = static_cast<size_t>(getLenInBytes());
      if (dataBytes >= 262144u) {
        const size_t alignedBytes =
            (allocSize + SD_ALLOC_PADDING + SD_DESIRED_ALIGNMENT - 1) & (-static_cast<size_t>(SD_DESIRED_ALIGNMENT));
        int8_t* fastBuf = static_cast<int8_t*>(aligned_alloc(SD_DESIRED_ALIGNMENT, alignedBytes));
        if (fastBuf != nullptr) {
          constexpr size_t kChunk = 65536u;
          const LongType numChunks = static_cast<LongType>((dataBytes + kChunk - 1) / kChunk);
          auto zeroFunc = PRAGMA_THREADS_FOR {
            const size_t byteStart = static_cast<size_t>(start) * kChunk;
            const size_t byteStop = std::min<size_t>(dataBytes, static_cast<size_t>(stop) * kChunk);
            if (byteStop > byteStart) std::memset(fastBuf + byteStart, 0, byteStop - byteStart);
          };
          samediff::Threads::parallel_tad(zeroFunc, 0, numChunks);
          CanaryConstants::fillHostCanary(fastBuf + dataBytes);
          _primaryBuffer = fastBuf;
        }
      } else {
        _primaryBuffer = sd::allocateCanaryPaddedHostBuffer(dataBytes, static_cast<size_t>(HOST_ALLOC_PADDING));
      }
#else
      _primaryBuffer = sd::allocateCanaryPaddedHostBuffer(static_cast<size_t>(getLenInBytes()),
                                                          static_cast<size_t>(HOST_ALLOC_PADDING));
#endif
      if (_primaryBuffer == nullptr) {
        std::string __alloc_msg = std::string("DataBuffer::allocatePrimary: host allocation of ") +
                                  std::to_string(allocSize) + " bytes failed";
        THROW_EXCEPTION(__alloc_msg.c_str());
      }
    } else {
      ALLOCATE(_primaryBuffer, _workspace, allocSize, int8_t);
    }
    _isOwnerPrimary = true;
    _primaryAllocBytes = allocSize;
    // Fresh host storage holds nothing newer than the device copy: whatever the primary counters
    // said about an earlier (deleted) primary does not describe these bytes, so they are not current
    // until the host is written or refreshed from the device.
    _writePrimary.store(0);
    _readPrimary.store(0);

    // count in towards current deviceId if we're not in workspace mode
    if (_workspace == nullptr) {
      if (sd::env_isCPU())  // we don't want this counter to be added to CUDA device
        memory::MemoryCounter::getInstance().countIn(deviceId, getLenInBytes());

      memory::MemoryCounter::getInstance().countIn(memory::MemoryType::HOST, getLenInBytes());
    }

#if defined(SD_GCC_FUNCTRACE)
    // Record allocation in lifecycle tracker
    array::DataBufferLifecycleTracker::getInstance().recordAllocation(
        _primaryBuffer, getLenInBytes(), getDataType(),
        array::BufferType::PRIMARY, this, _workspace != nullptr);
#endif
  }
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::setAllocFlags(const bool isOwnerPrimary, const bool isOwnerSpecial) {
  _isOwnerPrimary = isOwnerPrimary;
  _isOwnerSpecial = isOwnerSpecial;
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::deletePrimary() {
#if defined(SD_GCC_FUNCTRACE)
  printPrimaryAllocationStackTraces();

#endif
  // The primary is about to be freed or detached: a device->host copy still in flight into it
  // must land first (waits only when one was recorded and has not been waited on).
  clearPrimaryPendingEvent();
  if (_isOwnerPrimary && _primaryBuffer != nullptr) {
    // Check canary values before freeing to detect buffer overruns.
    // allocatePrimary() writes 0xDEADBEEFCAFEBABE in the HOST_ALLOC_PADDING region
    // after the data. If any canary is corrupted, a C++ op wrote past this buffer.
    // FIX: Skip canary check for zero-length buffers - the canary would be at offset 0
    // (start of buffer), and any write to the buffer would corrupt it.
    // The canary sits at _lenInBytes only while the length is the one the padded allocation was made for.
    bool canaryCorrupted = false;
    if (_workspace == nullptr && _lenInBytes > 0 && _primaryAllocBytes == _lenInBytes + HOST_ALLOC_PADDING) {
      // Verify the same HOST_CANARY_FILL_BYTES prefix allocatePrimary()/expand() filled.
      auto canary = reinterpret_cast<const uint64_t*>(
          static_cast<const int8_t*>(_primaryBuffer) + _lenInBytes);
      const sd::LongType corrupted = sd::CanaryConstants::firstCorruptedHostCanary(canary);
      if (corrupted >= 0) {
        canaryCorrupted = true;
        // Always reported through the DSP diagnostics framework (MEMORY): the buffer is leaked below, and
        // an op that overruns would otherwise leak every call without a trace.
        DSP_DIAG(MEMORY,
                 "DB_CANARY_CORRUPTED: LEAKING BUFFER db=%p buffer=%p lenInBytes=%zu allocBytes=%zu dtype=%d "
                 "first corrupted canary word=%lld (byte offset %lld past data end) value=0x%016llx",
                 (void*)this, _primaryBuffer, static_cast<size_t>(_lenInBytes),
                 static_cast<size_t>(_primaryAllocBytes), static_cast<int>(_dataType),
                 static_cast<long long>(corrupted),
                 static_cast<long long>(corrupted * static_cast<sd::LongType>(sizeof(uint64_t))),
                 static_cast<unsigned long long>(canary[corrupted]));
      }
    }

    if (canaryCorrupted) {
      // Buffer overrun detected: the op that used this buffer wrote past its end,
      // corrupting the canary region and potentially the adjacent malloc chunk header.
      // Calling free() on this buffer would crash with "double free or corruption (!prev)"
      // because glibc validates chunk metadata during free(). Instead, we intentionally
      // leak the buffer — a small memory leak is far better than a process crash.
      // The DB_CANARY_CORRUPTED DSP_DIAG(MEMORY) event above identifies which buffer was corrupted.
      _primaryBuffer = nullptr;
      _isOwnerPrimary = false;
    } else if(sd::env_isDeletePrimary()) {
#if defined(SD_GCC_FUNCTRACE)
      // Record deallocation before releasing memory
      array::DataBufferLifecycleTracker::getInstance().recordDeallocation(
          _primaryBuffer, array::BufferType::PRIMARY);
#endif
      auto p = reinterpret_cast<int8_t*>(_primaryBuffer);
      bool releasedMapped = false;
#if defined(__linux__) && !defined(SD_VULKAN)
      if (_workspace == nullptr) {
        releasedMapped = cpuReleaseLargePrimaryBufferIfMapped(_primaryBuffer);
      }
#endif
      if (!releasedMapped) {
        RELEASE(p, _workspace);
      }
      // Always nullify pointer and clear ownership flag, regardless of isDeletePrimary
      _primaryBuffer = nullptr;
      _isOwnerPrimary = false;
    } else {
      _primaryBuffer = nullptr;
      _isOwnerPrimary = false;
    }

    // count out towards DataBuffer device, only if we're not in workspace
    if (_workspace == nullptr) {
      if (sd::env_isCPU()) memory::MemoryCounter::getInstance().countOut(_deviceId, getLenInBytes());

      memory::MemoryCounter::getInstance().countOut(memory::MemoryType::HOST, getLenInBytes());
    }
  }
}

void DataBuffer::printPrimaryAllocationStackTraces() {
#if defined(SD_GCC_FUNCTRACE)

#endif

}

////////////////////////////////////////////////////////////////////////
void DataBuffer::deleteBuffers() {
  if(isConstant || closed) {
    return;
  }
  // Ground-truth close tracing: pairs with
  // OPAQUE_LEN_ZERO's db=%p so the trail names WHO freed the view's parent
  // (native teardown path; Java-driven closes log DB_CLOSE_JNI in dbClose).
  // owns=1: this deletion frees storage, an owned primary or special allocation outside any workspace
  // (internal_release_host, deleteSpecial). owns=0: the object held no storage of its own, so deleting it
  // releases nothing.
  const bool ownsStorage = _workspace == nullptr && ((_isOwnerPrimary && _primaryBuffer != nullptr) ||
                                                     (_isOwnerSpecial && _specialBuffer != nullptr));
  DSP_DIAG(MEMORY, "DB_DELETE_BUFFERS: db=%p bytes=%lld owns=%d",
           (void*)this, (long long)getLenInBytes(), ownsStorage ? 1 : 0);

  // NOTE: intentionally no throwIfFrozen() here. The destructor calls
  // deleteBuffers() directly, and throwing from a destructor would call
  // std::terminate. The frozen guard is enforced at the public close()
  // entry point and at every mutator that replaces pointers
  // (setPrimaryBuffer, setSpecialBuffer, replaceSpecialBuffer, expand,
  // migrate, freeGpuOnly, freeGpuOnStream). If a buffer reaches the
  // destructor while still frozen, that's a separate lifetime bug that
  // should be caught by the release-path checks in NativeDynamicShapePlan.
  std::lock_guard<std::mutex> lock(_deleteMutex);
  deletePrimary();
  deleteSpecial();

  // Clean up stack traces to prevent memory leak
#if defined(SD_GCC_FUNCTRACE)
  if(allocationStackTracePrimary != nullptr) {
    delete allocationStackTracePrimary;
    allocationStackTracePrimary = nullptr;
  }
  if(allocationStackTraceSpecial != nullptr) {
    delete allocationStackTraceSpecial;
    allocationStackTraceSpecial = nullptr;
  }
  if(creationStackTrace != nullptr) {
    delete creationStackTrace;
    creationStackTrace = nullptr;
  }
#endif

  closed = true;
  _lenInBytes = 0;
}

////////////////////////////////////////////////////////////////////////
// Defined in graph/impl/NativeDynamicShapePlan.cpp (this file is already inside
// namespace sd). A buffer destroyed while a frozen plan still pins it
// (addFrozenRef) must drop out of the plan's pin registry, or the plan's
// teardown writes removeFrozenRef() through a dangling pointer (heap
// corruption — hs_err_pid927393). Declared locally to keep this seam out of
// the widely-included DataBuffer.h.
SD_LIB_EXPORT void notifyFrozenPinTrackerOfDestruction(DataBuffer* db);

DataBuffer::~DataBuffer() {
  // Fast path: only buffers destroyed while pinned by a frozen plan (an
  // out-of-order teardown, e.g. Java freeing model arrays before close)
  // need deregistration — everyone else skips the registry lock entirely.
  if (isFrozenPlanRegistered()) {
    notifyFrozenPinTrackerOfDestruction(this);
  }
#if defined(SD_VULKAN)
  // Leave the vulkanSuspend registry before the storage goes away.
  vulkanDataBufferForget(this);
#endif
  // Clear magic number to detect use-after-free
  // If anyone tries to use this buffer after destruction, validateIntegrity() will catch it
  _magicNumber = MAGIC_DESTROYED;
  deleteBuffers();
  // deleteBuffers skips constant/closed buffers; the pending-copy event must not outlive this object.
  clearPrimaryPendingEvent();
}


// An owned non-workspace primary is charged getLenInBytes() and counted out at the length it has when it is
// freed (deletePrimary), so changing the length while it stays owned moves the charge by the difference.
static void moveOwnedPrimaryCharge(int deviceId, LongType oldCharge, LongType newCharge) {
  auto& counter = memory::MemoryCounter::getInstance();
  if (newCharge > oldCharge) {
    if (sd::env_isCPU()) counter.countIn(deviceId, newCharge - oldCharge);
    counter.countIn(memory::MemoryType::HOST, newCharge - oldCharge);
  } else if (newCharge < oldCharge) {
    if (sd::env_isCPU()) counter.countOut(deviceId, oldCharge - newCharge);
    counter.countOut(memory::MemoryType::HOST, oldCharge - newCharge);
  }
}

void DataBuffer::setPrimaryBuffer(void* buffer, size_t length) {
  const bool isHostEvictionWhileDeviceAuthoritative =
      buffer == nullptr && _specialBuffer != nullptr && isSpecialActual();
  if (!isHostEvictionWhileDeviceAuthoritative) {
    throwIfFrozen("setPrimaryBuffer");
  }
  std::lock_guard<std::mutex> lock(_deleteMutex);
  const LongType newLenInBytes = static_cast<LongType>(length) * DataTypeUtils::sizeOf(_dataType);
  // The length is shared with the special. Changing it under an owned special would leave that allocation
  // mis-sized and its DEVICE charge (taken at the old length) wrong, so refuse before mutating anything.
  // Compare charges, not raw lengths: allocateSpecial sizes a zero-length buffer as one element.
  const LongType newCharge =
      newLenInBytes > 0 ? newLenInBytes : static_cast<LongType>(DataTypeUtils::sizeOfElement(_dataType));
  if (_isOwnerSpecial && _specialBuffer != nullptr && newCharge != static_cast<LongType>(getLenInBytes())) {
    THROW_EXCEPTION("DataBuffer::setPrimaryBuffer: cannot change the length of a buffer that owns its special "
                    "allocation; use expand");
  }
#if defined(SD_GCC_FUNCTRACE)
  // DataBufferLifecycleTracker already captures allocations for leak detection
  if(allocationStackTracePrimary != nullptr) {
    delete allocationStackTracePrimary;
    allocationStackTracePrimary = nullptr;
  }
#endif
  const LongType oldCharge = static_cast<LongType>(getLenInBytes());
  // Replacing an owned primary frees it (4608fae71b dropped this, orphaning every owned primary a caller
  // swapped out); re-setting the current pointer keeps it and its ownership.
  if (buffer != _primaryBuffer) {
    deletePrimary();  // frees and counts out only an owned primary, sized by the old _lenInBytes
    _isOwnerPrimary = false;  // External buffer - caller manages lifetime (JavaCPP Pointer, workspace, etc.)
  }
  _primaryBuffer = buffer;
  _lenInBytes = newLenInBytes;
  if (_isOwnerPrimary && _primaryBuffer != nullptr) {
    // The same owned allocation stays: keep its real size (expand and syncToPrimary trust _primaryAllocBytes)
    // and move the charge deletePrimary will count out at the new length.
    if (_workspace == nullptr) moveOwnedPrimaryCharge(_deviceId.load(), oldCharge, static_cast<LongType>(getLenInBytes()));
  } else {
    _primaryAllocBytes = _lenInBytes;
  }
  if (!isHostEvictionWhileDeviceAuthoritative) {
    renewContentGeneration();
  }
}

void DataBuffer::setSpecialBuffer(void* buffer, size_t length) {
  throwIfFrozen("setSpecialBuffer");
  std::lock_guard<std::mutex> lock(_deleteMutex);
  const LongType newLenInBytes = static_cast<LongType>(length) * DataTypeUtils::sizeOf(_dataType);
  // Without device memory setSpecial stores nothing and the primary is the only storage, so a longer length
  // would let readers and writers run past that allocation. Refuse before mutating anything; expand reallocates.
  if (sd::env_isCPU() && _primaryBuffer != nullptr && newLenInBytes > _lenInBytes) {
    THROW_EXCEPTION("DataBuffer::setSpecialBuffer: cannot grow a buffer whose primary is its only storage; use "
                    "expand");
  }
#if defined(SD_GCC_FUNCTRACE)
  // DataBufferLifecycleTracker already captures allocations for leak detection
  if(allocationStackTraceSpecial != nullptr) {
    delete allocationStackTraceSpecial;
    allocationStackTraceSpecial = nullptr;
  }
#endif
  this->setSpecial(buffer, false);
  const LongType oldCharge = static_cast<LongType>(getLenInBytes());
  _lenInBytes = newLenInBytes;
  _specialAllocBytes = _lenInBytes;
  // An owned primary keeps its allocation (syncToPrimary replaces one that is now too small), but deletePrimary
  // counts it out at the new length, so its charge moves with the length.
  if (_isOwnerPrimary && _primaryBuffer != nullptr && _workspace == nullptr)
    moveOwnedPrimaryCharge(_deviceId.load(), oldCharge, static_cast<LongType>(getLenInBytes()));
  renewContentGeneration();
}

void DataBuffer::setDataType(DataType dataType) {
  if(dataType == DataType::UNKNOWN) {
    THROW_EXCEPTION("DataBuffer setDataType: dataType is UNKNOWN !");
  }
  _dataType = dataType;
}

void DataBuffer::printAllocationTrace() {
  if(closed) {
    printf("DataBuffer::printAllocationTrace() - buffer is closed\n");
    fflush(stdout);
  }
#if defined(SD_GCC_FUNCTRACE)
  //print whether each stack trace is null or not:
  Printer p;
  if(allocationStackTracePrimary != nullptr) {
    p.print(*allocationStackTracePrimary);
  }
  if(allocationStackTraceSpecial != nullptr) {
    p.print(*allocationStackTraceSpecial);
  }
  if(creationStackTrace != nullptr) {
    p.print(*creationStackTrace);
  }
#endif
}

std::string DataBuffer::getCreationTraceAsString() const {
#if defined(SD_GCC_FUNCTRACE)
  if (creationStackTrace == nullptr || creationStackTrace->size() == 0) {
    return "";
  }

  std::ostringstream oss;
  backward::TraceResolver resolver;
  resolver.load_stacktrace(*creationStackTrace);

  for (size_t i = 0; i < creationStackTrace->size(); ++i) {
    const backward::ResolvedTrace &trace = resolver.resolve((*creationStackTrace)[i]);

    // Format: #frame function_name at source_file:line
    oss << "#" << i << " ";

    if (!trace.object_function.empty()) {
      oss << trace.object_function;
    } else {
      oss << "???";
    }

    if (!trace.source.filename.empty()) {
      oss << " at " << trace.source.filename;
      if (trace.source.line > 0) {
        oss << ":" << trace.source.line;
      }
    }

    oss << "\n";
  }

  return oss.str();
#else
  return "";
#endif
}

int DataBuffer::deviceId() const { return _deviceId.load(); }

void DataBuffer::close() {
  throwIfFrozen("close");
#if defined(SD_VULKAN)
  // Flush any parked Vulkan eager batch holding this DataBuffer before
  // deleteBuffers() tears down primary/special storage or acquires _deleteMutex.
  vulkanDataBufferFlushPendingEager(this);
#endif
  this->deleteBuffers();
}

void DataBuffer::setDeviceId(int deviceId) { _deviceId = deviceId; }

void DataBuffer::resetCounters() {
  _writePrimary.store(0);
  _writeSpecial.store(0);
  _readPrimary.store(0);
  _readSpecial.store(0);
  renewContentGeneration();
}

uint64_t DataBuffer::nextContentGeneration() {
  static std::atomic<uint64_t> sequence{0};
  return sequence.fetch_add(1, std::memory_order_relaxed) + 1;
}

void DataBuffer::renewContentGeneration() {
  _contentGeneration.store(nextContentGeneration(), std::memory_order_release);
  // Write ticks restart or move between lineages, so a validation stamped
  // against the previous generation no longer describes these contents.
  _contentValidationStamp.store(0, std::memory_order_release);
}
}  // namespace sd
