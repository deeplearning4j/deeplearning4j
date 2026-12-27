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

/**
 * DataBuffer — Vulkan (SD_VULKAN) chip implementation.
 *
 * Implements the dual-buffer state machine (primary = host, special = device)
 * over VulkanMemoryPool. Every special allocation owns a real DEVICE_LOCAL
 * VkBuffer; unified-memory devices may expose that same memory type to the host,
 * but allocation placement never changes tier.
 *
 * The actuality counter semantics mirror array/cuda/DataBuffer.cu. H2D, D2H,
 * fill, and release update those counters only after the corresponding Vulkan
 * operation has completed successfully. DEVICE_LOCAL registry tokens are never
 * dereferenced on the host.
 *
 * @author (Vulkan port)
 */

// This translation unit is only meaningful for SD_VULKAN chip builds.
// When cmake's REMOVE_ITEM fails to exclude it (e.g. stale Makefile from a
// prior configure), the SD_VULKAN guard below ensures it compiles to an empty
// TU on CPU/CUDA builds rather than producing duplicate symbols or missing
// template instantiations.
#if defined(SD_VULKAN)

#if !defined(HAVE_VULKAN)
#error "SD_VULKAN requires a Vulkan SDK and HAVE_VULKAN=1"
#endif

#include <array/DataBuffer.h>
#include <array/DataTypeUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanDeviceManager.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <memory/DeviceAllocationAccounting.h>
#include <memory/MemoryCounter.h>
#include <system/CanaryConstants.h>
#include <system/env_functions.h>
#include <system/type_boilerplate.h>
#include <types/types.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(SD_GCC_FUNCTRACE)
#include <array/DataBufferLifecycleTracker.h>
#endif

// Vulkan handles remain encapsulated by the pool; DataBuffer never dereferences
// a DEVICE_LOCAL registry token on the host.

namespace sd {
namespace graph {
// Defined in VulkanMemoryPool.cpp: the MemoryCounter charge of the next allocate()
// request on this thread, admitted against the device's cap (-1: uncharged).
extern thread_local LongType tl_cappedAllocationCharge;
extern void vulkanEagerFlushBatchesReferencing(void* ptr);
extern void vulkanEagerFlushBatchesReferencingBuffer(const DataBuffer* buf);
extern void vulkanPushPreResolvedCopyRecords(
    uint64_t clearEpoch,
    const void* ptrA, const VulkanAllocRecord* recA, VkDeviceSize offA,
    const void* ptrB, const VulkanAllocRecord* recB, VkDeviceSize offB);
extern void vulkanClearPreResolvedCopyRecords();
}  // namespace graph

// ─── Thread-local state (required by DataBuffer.h macros) ──────────────────────
SD_LIB_EXPORT DataBufferThreadState& dataBufferThreadState() {
  static thread_local DataBufferThreadState state;
  return state;
}

// ─── Internal helpers ───────────────────────────────────────────────────────────

namespace {

inline int currentVulkanDeviceId() {
  return sd::graph::VulkanDeviceManager::currentDeviceId();
}

inline int resolveVulkanAllocationDevice(
    void* pointer, std::atomic<int>& specialDeviceId,
    std::atomic<int>& deviceId, const char* invalidIdentityMessage) {
  if (pointer == nullptr) return -1;
  const int actualDevice =
      sd::graph::VulkanMemoryPool::getInstance().getDeviceId(pointer);
  if (actualDevice < 0) {
    THROW_EXCEPTION(invalidIdentityMessage);
  }

  int expectedDevice = -1;
  if (!specialDeviceId.compare_exchange_strong(
          expectedDevice, actualDevice, std::memory_order_acq_rel,
          std::memory_order_acquire) &&
      expectedDevice != actualDevice) {
    THROW_EXCEPTION(invalidIdentityMessage);
  }
  deviceId.store(actualDevice, std::memory_order_release);
  return actualDevice;
}

inline int validateVulkanAllocationDevice(
    void* pointer, const std::atomic<int>& specialDeviceId,
    const char* invalidIdentityMessage) {
  if (pointer == nullptr) return -1;
  const int actualDevice =
      sd::graph::VulkanMemoryPool::getInstance().getDeviceId(pointer);
  const int trackedDevice =
      specialDeviceId.load(std::memory_order_acquire);
  if (actualDevice < 0 ||
      (trackedDevice >= 0 && trackedDevice != actualDevice)) {
    THROW_EXCEPTION(invalidIdentityMessage);
  }
  return actualDevice;
}

inline VkDeviceSize checkedElementByteOffset(
    LongType elementOffset, LongType lengthBytes, size_t elementSize,
    const char* message) {
  if (elementOffset < 0 || lengthBytes < 0 || elementSize == 0) {
    THROW_EXCEPTION(message);
  }
  const auto offset = static_cast<VkDeviceSize>(elementOffset);
  const auto length = static_cast<VkDeviceSize>(lengthBytes);
  if (offset > length / static_cast<VkDeviceSize>(elementSize)) {
    THROW_EXCEPTION(message);
  }
  return offset * static_cast<VkDeviceSize>(elementSize);
}

inline VkDeviceSize checkedHostByteOffset(
    LongType elementOffset, size_t elementSize, const char* message) {
  if (elementOffset < 0 || elementSize == 0) {
    THROW_EXCEPTION(message);
  }
  const auto offset = static_cast<VkDeviceSize>(elementOffset);
  const auto size = static_cast<VkDeviceSize>(elementSize);
  if (offset > std::numeric_limits<VkDeviceSize>::max() / size) {
    THROW_EXCEPTION(message);
  }
  return offset * size;
}

// ─── Device MemoryCounter accounting (memory/DeviceAllocationAccounting.h) ─────
//
// Every charge and discharge site computes the amount with ownedSpecialCharge()
// from the same (_isOwnerSpecial, _specialBuffer, getLenInBytes()) triple that
// guards the release in deleteSpecial()/freeGpuOnStreamNoGuard(), so the charge
// condition and the discharge condition cannot diverge. Vulkan's allocateSpecial
// never carves specials out of a Workspace (the pool owns every special), so
// there is no workspace exemption.
//
// A failover placement (VulkanFailoverPlacement HOST_RESIDENT / PINNED_HOST) is
// host memory and is never charged to the device, as CUDA's
// isHostResidentSpecialAllocation keeps host-resident specials off the device
// counter. The classification reads the pool record, so every site computes the
// charge while the allocation is still registered (before it is retired/freed).
inline bool isFailoverHostSpecial(const void* special) {
  sd::graph::VulkanAllocRecord record;
  return sd::graph::VulkanMemoryPool::getInstance().queryRecord(const_cast<void*>(special), record) &&
         record.failoverPlacement != sd::graph::VulkanFailoverPlacement::NONE;
}

inline LongType ownedSpecialCharge(bool isOwnerSpecial, const void* special,
                                   size_t lenInBytes) {
  return isOwnerSpecial && special != nullptr && !isFailoverHostSpecial(special)
             ? static_cast<LongType>(lenInBytes)
             : 0;
}

// Tracked device of the current special, CUDA's oldChargeDevice snapshot.
inline int trackedSpecialDevice(const std::atomic<int>& specialDeviceId,
                                const std::atomic<int>& deviceId) {
  const int special = specialDeviceId.load(std::memory_order_acquire);
  return special >= 0 ? special : deviceId.load(std::memory_order_acquire);
}

// ─── Backend suspension / device-loss registry (vulkanSuspend) ────────────────
//
// Every DataBuffer that has held a Vulkan special since it was constructed is
// tracked here so vulkanSuspend() can make each one host-authoritative and drop
// its device copy. A buffer stays tracked until it is destroyed (a re-acquired
// special needs no re-registration). The lost map holds buffers whose only
// valid copy was on a device that was lost when the backend tore down: every
// later data access on them throws instead of returning stale or zeroed bytes.

std::recursive_mutex& specialHolderMutex() {
  static auto* mutex = new std::recursive_mutex();
  return *mutex;
}

std::unordered_set<DataBuffer*>& specialHolders() {
  static auto* holders = new std::unordered_set<DataBuffer*>();
  return *holders;
}

// buffer -> device whose loss took its only valid copy
std::unordered_map<const DataBuffer*, int>& lostBuffers() {
  static auto* lost = new std::unordered_map<const DataBuffer*, int>();
  return *lost;
}

// Lock-free fast path for the data-access checks: zero in every process that
// never lost a device.
std::atomic<uint64_t> g_lostBufferCount{0};

void trackSpecialHolder(DataBuffer* buffer) {
  if (buffer == nullptr) return;
  std::lock_guard<std::recursive_mutex> lock(specialHolderMutex());
  specialHolders().insert(buffer);
}

void throwIfContentsLost(const DataBuffer* buffer, const char* operation) {
  if (g_lostBufferCount.load(std::memory_order_acquire) == 0) return;
  int device = -1;
  {
    std::lock_guard<std::recursive_mutex> lock(specialHolderMutex());
    auto it = lostBuffers().find(buffer);
    if (it == lostBuffers().end()) return;
    device = it->second;
  }
  const std::string message =
      std::string(operation) + ": DataBuffer contents were lost with Vulkan device " +
      std::to_string(device) +
      " (VK_ERROR_DEVICE_LOST); the only valid copy was device-resident. Recreate the "
      "array from its source data.";
  THROW_EXCEPTION(message.c_str());
}

// A lost device's memory is undefined even where the host can still map it
// (UMA), so nothing may be read back from it.
void throwIfDeviceLost(int deviceId, const char* operation) {
  if (sd::graph::VulkanDeviceContext::isSuspended()) {
    const std::string message =
        std::string(operation) +
        ": the Vulkan backend is suspended (vulkanSuspend); call vulkanResume() before "
        "using device memory.";
    THROW_EXCEPTION(message.c_str());
  }
  if (deviceId < 0) return;
  auto* context = sd::graph::VulkanDeviceContext::existingContext(deviceId);
  if (context == nullptr || !context->isLost()) return;
  const std::string message =
      std::string(operation) + ": Vulkan device " + std::to_string(deviceId) +
      " was lost (VK_ERROR_DEVICE_LOST); its memory cannot be read. Call vulkanResume() "
      "to recover the backend.";
  THROW_EXCEPTION(message.c_str());
}

}  // namespace

// ─── Actuality tick implementations ────────────────────────────────────────────
//
// Match CUDA's proven timestamp model exactly: every read or write takes
// the next global counter value, and actuality compares the latest timestamp
// observed on each side.

void DataBuffer::setCountersToZero() {
  _counter.store(0L);
  _writePrimary.store(0L);
  _writeSpecial.store(0L);
  _readPrimary.store(0L);
  _readSpecial.store(0L);
  _writeEventRecorded.store(false);
  _writeEventDeviceId.store(-1);
}

void DataBuffer::copyCounters(const DataBuffer& other) {
  _counter.store(other._counter);
  _writePrimary.store(other._readSpecial);
  _writeSpecial.store(other._readPrimary);
  _readPrimary.store(other._writeSpecial);
  _readSpecial.store(other._writePrimary);
}

void DataBuffer::writePrimary() const { _writePrimary = ++_counter; }

void DataBuffer::writeSpecial() const { _writeSpecial = ++_counter; }
bool DataBuffer::tracksContentWrites() const { return true; }

void DataBuffer::readPrimary() const { _readPrimary = ++_counter; }

void DataBuffer::readSpecial() const { _readSpecial = ++_counter; }

bool DataBuffer::isPrimaryActual() const {
  return (_writePrimary.load(std::memory_order_acquire) > _writeSpecial.load(std::memory_order_acquire) ||
          _readPrimary.load(std::memory_order_acquire) > _writeSpecial.load(std::memory_order_acquire));
}

bool DataBuffer::isSpecialActual() const {
  return (_writeSpecial.load(std::memory_order_acquire) > _writePrimary.load(std::memory_order_acquire) ||
          _readSpecial.load(std::memory_order_acquire) > _writePrimary.load(std::memory_order_acquire));
}

// ─── Per-buffer stream ordering ───────────────────────────────────────────────

void DataBuffer::waitForSpecialWriteEvent(void* stream) const {
  if (!_writeEventRecorded.load(std::memory_order_acquire)) return;
  const int deviceId = _writeEventDeviceId.load(std::memory_order_acquire);
  if (deviceId < 0) {
    THROW_EXCEPTION("DataBuffer::waitForSpecialWriteEvent: invalid Vulkan event");
  }
  auto* target = stream == nullptr
      ? sd::graph::VulkanExecutionStream::defaultExecution(deviceId)
      : sd::graph::VulkanExecutionStream::fromOpaque(stream, false);
  if (target == nullptr || !target->isActive() || target->deviceId() != deviceId) {
    THROW_EXCEPTION("DataBuffer::waitForSpecialWriteEvent: Vulkan stream/event ordering failed");
  }
  // All streams on one Vulkan logical device submit through one canonical
  // VkQueue; queue submission is externally synchronized by VulkanDeviceContext,
  // so every later submission on `target` follows the prior write on `deviceId`.
}

void DataBuffer::recordSpecialWriteEvent(void* stream) const {
  int deviceId = _specialDeviceId.load(std::memory_order_acquire);
  if (deviceId < 0) {
    THROW_EXCEPTION("DataBuffer::recordSpecialWriteEvent: missing Vulkan device identity");
  }
  auto* source = stream == nullptr
      ? sd::graph::VulkanExecutionStream::defaultExecution(deviceId)
      : sd::graph::VulkanExecutionStream::fromOpaque(stream, false);
  if (source == nullptr || !source->isActive() || source->deviceId() != deviceId) {
    THROW_EXCEPTION("DataBuffer::recordSpecialWriteEvent: invalid Vulkan stream");
  }
  // Flush only an open eager batch that actually references this buffer's device
  // token (O(1) no-op for newly allocated / unreferenced buffers), instead of
  // calling VulkanExecutionEvent::record() -> enqueueHostCallback([]() {}) which
  // unconditionally flushed every open eager batch on `source` and submitted a
  // redundant empty vkQueueSubmit + VkFence on every fill/H2D copy.
  if (_specialBuffer != nullptr) {
    sd::graph::vulkanEagerFlushBatchesReferencing(_specialBuffer);
  }
  _writeEventDeviceId.store(deviceId, std::memory_order_release);
  _writeEventRecorded.store(true, std::memory_order_release);
}

void DataBuffer::clearSpecialWriteEvent() const {
  auto* event = sd::graph::VulkanExecutionEvent::fromOpaque(_writeEvent);
  if (event != nullptr && !sd::graph::VulkanExecutionEvent::destroy(event)) {
    THROW_EXCEPTION("DataBuffer::clearSpecialWriteEvent: Vulkan event destroy failed");
  }
  _writeEvent = nullptr;
  _writeEventRecorded.store(false, std::memory_order_release);
  _writeEventDeviceId.store(-1, std::memory_order_release);
}

// Primary-pending events track async device->host copies that the CUDA checkpoint-offload helper
// enqueues; Vulkan builds use the generic helper (NDArray::assign), which never leaves a
// device->host copy in flight, so these are no-ops.
void DataBuffer::recordPrimaryPendingEvent(void* stream) const {}

void DataBuffer::waitPrimaryPending() const {}

void DataBuffer::orderStreamAfterPrimaryPending(void* stream) const {}

void DataBuffer::clearPrimaryPendingEvent() const {}

// ─── replaceSpecialBuffer ───────────────────────────────────────────────────────

void DataBuffer::replaceSpecialBuffer(void* newPtr, bool isOwner) {
  throwIfFrozen("replaceSpecialBuffer");
  sd::graph::vulkanEagerFlushBatchesReferencingBuffer(this);
  if (_specialBuffer != nullptr) sd::graph::vulkanEagerFlushBatchesReferencing(_specialBuffer);
  int devId = -1;
  if (newPtr != nullptr) {
    devId = sd::graph::VulkanMemoryPool::getInstance().getDeviceId(newPtr);
    if (devId < 0) {
      THROW_EXCEPTION("DataBuffer::replaceSpecialBuffer: pointer is not a Vulkan allocation");
    }
  }
  clearSpecialWriteEvent();
  // The caller retires the old pointer itself, but the DEVICE charge belongs to
  // this buffer's ownership state: drop the charge of an owned old special and
  // take one for an owned replacement, so deleteSpecial() later discharges
  // exactly what is held.
  sd::memory::dischargeDeviceAllocation(trackedSpecialDevice(_specialDeviceId, _deviceId),
                             ownedSpecialCharge(_isOwnerSpecial, _specialBuffer, getLenInBytes()));
  _isOwnerSpecial = false;
  _specialBuffer = nullptr;
  sd::memory::chargeDeviceAllocation(devId, ownedSpecialCharge(isOwner, newPtr, getLenInBytes()));
  _specialBuffer = newPtr;
  _isOwnerSpecial = isOwner;
  _deviceId.store(devId);
  _specialDeviceId.store(devId);
  if (newPtr != nullptr) trackSpecialHolder(this);
}

// ─── allocateSpecial ───────────────────────────────────────────────────────────

void DataBuffer::allocateSpecial() {
  throwIfContentsLost(this, "DataBuffer::allocateSpecial");
  // Fast path: already allocated on the correct device.
  if (_specialBuffer != nullptr) {
    const int bufferDevice = resolveVulkanAllocationDevice(
        _specialBuffer, _specialDeviceId, _deviceId,
        "DataBuffer::allocateSpecial: invalid Vulkan allocation identity");
    if (isConstant) return;
    const int curDev = currentVulkanDeviceId();
    if (bufferDevice == curDev) return;
    // A frozen allocation cannot silently remain bound to the wrong device.
    // Callers must end the frozen lifetime before requesting migration.
    if (_frozenRefCount.load(std::memory_order_relaxed) > 0) {
      std::string message =
          "DataBuffer::allocateSpecial: frozen Vulkan allocation is bound to device ";
      message += std::to_string(_specialDeviceId.load());
      message += ", current device is ";
      message += std::to_string(curDev);
      THROW_EXCEPTION(message.c_str());
    }
    migrate();
    return;
  }

  throwIfFrozen("allocateSpecial");

  LongType lenBytes = getLenInBytes();
  if (lenBytes == 0) {
    lenBytes = _lenInBytes;
    if (lenBytes == 0) {
      // A device allocation must have a concrete byte extent.
      THROW_EXCEPTION("DataBuffer::allocateSpecial: length is 0, cannot allocate");
    }
  }

  int deviceId = currentVulkanDeviceId();
  throwIfDeviceLost(deviceId, "DataBuffer::allocateSpecial");
  auto& pool = sd::graph::VulkanMemoryPool::getInstance();

  // The per-device cap is admitted inside VulkanMemoryPool::allocate: a request
  // over deviceId's cap goes through the failover policy and fails as out of
  // memory only when nothing can take it. chargeBytes is exactly the
  // ownedSpecialCharge() the owned, non-null special published below carries.
  const LongType chargeBytes = static_cast<LongType>(getLenInBytes());

  sd::graph::tl_cappedAllocationCharge = chargeBytes;
  void* ptr = pool.allocate(deviceId, static_cast<VkDeviceSize>(lenBytes));

  if (ptr == nullptr) {
    std::string msg = "DataBuffer::allocateSpecial (Vulkan): allocation of ";
    msg += std::to_string(lenBytes);
    msg += " bytes failed on device ";
    msg += std::to_string(deviceId);
    msg += ": ";
    msg += sd::graph::VulkanMemoryPool::lastAllocationError();
    THROW_EXCEPTION(msg.c_str());
  }

  _specialBuffer     = ptr;
  _specialAllocBytes = lenBytes;
  _isOwnerSpecial    = true;
  _deviceId.store(deviceId);
  _specialDeviceId.store(deviceId);
  trackSpecialHolder(this);

  // The pool allocates for exactly deviceId; a failover placement is host memory
  // and carries no device charge. deleteSpecial discharges the same
  // ownedSpecialCharge() from the same pool-recorded device.
  sd::memory::chargeDeviceAllocation(deviceId, ownedSpecialCharge(true, ptr, getLenInBytes()));

  DSP_DIAG(MEMORY, "Vulkan::allocateSpecial: %lld bytes @ ptr=%p dev=%d",
           (long long)lenBytes, ptr, deviceId);

#if defined(SD_GCC_FUNCTRACE)
  sd::array::DataBufferLifecycleTracker::getInstance().recordAllocation(
      _specialBuffer, lenBytes, _dataType,
      sd::array::BufferType::SPECIAL, this, _workspace != nullptr);
#endif

  tl_dspAllocBytes += lenBytes;
  tl_dspAllocCount++;
}

// ─── deleteSpecial ─────────────────────────────────────────────────────────────

void DataBuffer::deleteSpecial() {
  sd::graph::vulkanEagerFlushBatchesReferencingBuffer(this);
  if (_specialBuffer != nullptr) sd::graph::vulkanEagerFlushBatchesReferencing(_specialBuffer);
  if (_isOwnerSpecial && _specialBuffer != nullptr && getLenInBytes() != 0) {
    auto& pool = sd::graph::VulkanMemoryPool::getInstance();
    // If the allocation was already invalidated by vulkanSuspend() or
    // DeviceManager::shutdown() (suspendRelease), or the Vulkan runtime has
    // already shut down (vulkanShutdown() reclaimed pool memory and events),
    // clear our bookkeeping cleanly without throwing from ~DataBuffer() (noexcept).
    if (pool.releaseInvalidated(_specialBuffer) ||
        !sd::graph::VulkanDeviceManager::getInstance().isInitialized()) {
      _writeEvent = nullptr;
      _writeEventRecorded.store(false, std::memory_order_release);
      _writeEventDeviceId.store(-1, std::memory_order_release);
      _specialBuffer = nullptr;
      _specialDeviceId.store(-1);
      _deviceId.store(-1);
      _isOwnerSpecial = false;
      return;
    }

    const int devId = resolveVulkanAllocationDevice(
        _specialBuffer, _specialDeviceId, _deviceId,
        "DataBuffer::deleteSpecial: owned Vulkan allocation has invalid device identity");

    DSP_DIAG(MEMORY,
             "Vulkan::deleteSpecial: ordered release ptr=%p dev=%d len=%lld",
             _specialBuffer, devId, (long long)getLenInBytes());

#if defined(SD_GCC_FUNCTRACE)
    sd::array::DataBufferLifecycleTracker::getInstance().recordDeallocation(
        _specialBuffer, sd::array::BufferType::SPECIAL);
#endif

    auto* releaseStream =
        sd::graph::VulkanExecutionStream::currentOrDefault(devId);
    if (releaseStream == nullptr || releaseStream->deviceId() != devId) {
      THROW_EXCEPTION(
          "DataBuffer::deleteSpecial: owning Vulkan stream is unavailable");
    }
    waitForSpecialWriteEvent(releaseStream);
    // Classified while the allocation is still registered.
    const LongType charge = ownedSpecialCharge(_isOwnerSpecial, _specialBuffer, getLenInBytes());
    if (!releaseStream->retireAllocation(_specialBuffer)) {
      THROW_EXCEPTION(
          "DataBuffer::deleteSpecial: deferred Vulkan release failed");
    }

    // Mirrors CUDA deleteSpecial's countOut(bufferDeviceId)+countOut(DEVICE),
    // only once the release is committed: a failed retire keeps the owned
    // allocation and its charge together.
    sd::memory::dischargeDeviceAllocation(devId, charge);

    tl_dspFreeBytes += getLenInBytes();
    tl_dspFreeCount++;
  }

  clearSpecialWriteEvent();
  _specialBuffer = nullptr;
  _specialDeviceId.store(-1);
  _deviceId.store(-1);
  _isOwnerSpecial = false;
}

// ─── freeGpuOnly / freeGpuOnStream ─────────────────────────────────────────────

void DataBuffer::freeGpuOnlyNoGuard() {
  deleteSpecial();
  deletePrimary();
  closed = true;
}

void DataBuffer::freeGpuOnly() {
  throwIfFrozen("freeGpuOnly");
  freeGpuOnlyNoGuard();
}

void DataBuffer::freeGpuOnStreamNoGuard(void* stream) {
  sd::graph::vulkanEagerFlushBatchesReferencingBuffer(this);
  if (_specialBuffer != nullptr) sd::graph::vulkanEagerFlushBatchesReferencing(_specialBuffer);
  if (_isOwnerSpecial && _specialBuffer != nullptr && getLenInBytes() != 0) {
    const int deviceId = resolveVulkanAllocationDevice(
        _specialBuffer, _specialDeviceId, _deviceId,
        "DataBuffer::freeGpuOnStream: invalid Vulkan allocation identity");
    auto* executionStream = stream == nullptr
        ? sd::graph::VulkanExecutionStream::defaultExecution(deviceId)
        : sd::graph::VulkanExecutionStream::fromOpaque(stream, false);
    if (executionStream == nullptr || executionStream->deviceId() != deviceId) {
      THROW_EXCEPTION("DataBuffer::freeGpuOnStream: stream belongs to another device");
    }
    waitForSpecialWriteEvent(executionStream);
    // Classified while the allocation is still registered.
    const LongType charge = ownedSpecialCharge(_isOwnerSpecial, _specialBuffer, getLenInBytes());
    if (!executionStream->retireAllocation(_specialBuffer)) {
      THROW_EXCEPTION("DataBuffer::freeGpuOnStream: deferred Vulkan release failed");
    }
    // Mirrors CUDA freeGpuOnStreamNoGuard's countOut after the pool free.
    sd::memory::dischargeDeviceAllocation(deviceId, charge);
    tl_dspFreeBytes += getLenInBytes();
    tl_dspFreeCount++;
  }

  clearSpecialWriteEvent();
  _specialBuffer = nullptr;
  _specialDeviceId.store(-1);
  _deviceId.store(-1);
  _isOwnerSpecial = false;
  deletePrimary();
  closed = true;
}

void DataBuffer::freeGpuOnStream(void* stream) {
  throwIfFrozen("freeGpuOnStream");
  freeGpuOnStreamNoGuard(stream);
}

// ─── syncToPrimary ─────────────────────────────────────────────────────────────

void DataBuffer::syncToPrimary(const LaunchContext* /*context*/, const bool forceSync) {
  throwIfContentsLost(this, "DataBuffer::syncToPrimary");
  if (_specialBuffer == nullptr || _lenInBytes == 0 || closed) return;
  // Match CUDA DataBuffer::syncToPrimary: keep constant buffers with live host
  // storage (e.g., ConstantShapeBuffer) untouched, while still allowing a
  // frozen constant weight whose host primary was evicted (_primaryBuffer == nullptr)
  // to lazily re-sync from authoritative device storage if ever read on host.
  if (isConstant && !forceSync && _primaryBuffer != nullptr) return;
  if (tl_graphExecutionActive && !forceSync) return;
  if (isPrimaryActual() && !forceSync) return;
  // A forced read bypasses the skips above, never the content stamps: a newer host write must not be
  // overwritten by the older device copy.
  if (forceSync && _writePrimary.load() > _writeSpecial.load()) return;

  allocatePrimary();
  if (_primaryBuffer == nullptr) {
    THROW_EXCEPTION("DataBuffer::syncToPrimary: primary allocation failed");
  }

  const int deviceId = resolveVulkanAllocationDevice(
      _specialBuffer, _specialDeviceId, _deviceId,
      "DataBuffer::syncToPrimary: invalid Vulkan allocation identity");
  throwIfDeviceLost(deviceId, "DataBuffer::syncToPrimary");
  auto* copyStream = sd::graph::VulkanExecutionStream::defaultCopy(deviceId);
  if (copyStream == nullptr) {
    THROW_EXCEPTION("DataBuffer::syncToPrimary: Vulkan copy stream unavailable");
  }
  waitForSpecialWriteEvent(copyStream);

  const bool diagMemory = DSP_DIAG_ENABLED(MEMORY);
  const auto startTime = diagMemory
      ? std::chrono::high_resolution_clock::now()
      : std::chrono::high_resolution_clock::time_point{};
  if (!sd::graph::VulkanMemoryPool::getInstance().copyDeviceToHost(
          _primaryBuffer, _specialBuffer,
          static_cast<VkDeviceSize>(getLenInBytes()))) {
    THROW_EXCEPTION("DataBuffer::syncToPrimary: Vulkan D2H transfer failed");
  }
  // The single backend-neutral host-read counter (DataBuffer::hostReadCount).
  DataBuffer::recordHostRead(getLenInBytes(), getNumElements());

  if (diagMemory) {
    auto durationNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::high_resolution_clock::now() - startTime).count();
    DSP_DIAG(MEMORY, "Vulkan::syncToPrimary: %lld bytes dev=%d dt=%.2f us",
             (long long)getLenInBytes(), deviceId, durationNs / 1000.0);
  }
  readPrimary();
}

// ─── syncToSpecial ─────────────────────────────────────────────────────────────

void DataBuffer::syncToSpecial(const bool forceSync) {
  throwIfContentsLost(this, "DataBuffer::syncToSpecial");
  if (_primaryBuffer == nullptr || _lenInBytes == 0) return;
  if (isSpecialActual() && !forceSync) return;
  if (!forceSync && !isPrimaryActual() && _writeSpecial.load() > 0) return;
  if (tl_graphExecutionActive && !forceSync) return;

  allocateSpecial();
  if (_specialBuffer == nullptr) {
    THROW_EXCEPTION("DataBuffer::syncToSpecial: special allocation failed");
  }

  const int deviceId = resolveVulkanAllocationDevice(
      _specialBuffer, _specialDeviceId, _deviceId,
      "DataBuffer::syncToSpecial: invalid Vulkan allocation identity");
  throwIfDeviceLost(deviceId, "DataBuffer::syncToSpecial");
  // CUDA syncToSpecial: cudaMemcpyAsync on the current stream +
  // recordSpecialWriteEvent, no host wait. enqueueCopy snapshots the host
  // bytes into staging at enqueue, so the host may rewrite _primaryBuffer
  // immediately; device readers are ordered by the canonical per-device queue
  // (the copy's own transfer barriers), cross-device readers by the source
  // queue (exported semaphore / through-host read on that queue). The host
  // waits only where it consumes device data.
  auto* copyStream = sd::graph::VulkanExecutionStream::currentOrDefault(deviceId);
  if (copyStream == nullptr || copyStream->deviceId() != deviceId) {
    THROW_EXCEPTION("DataBuffer::syncToSpecial: Vulkan copy stream unavailable");
  }
  waitForSpecialWriteEvent(copyStream);

  const bool diagMemory = DSP_DIAG_ENABLED(MEMORY);
  const auto startTime = diagMemory
      ? std::chrono::high_resolution_clock::now()
      : std::chrono::high_resolution_clock::time_point{};
  if (!sd::graph::VulkanMemoryPool::getInstance().copyHostToDeviceAsync(
          _specialBuffer, _primaryBuffer,
          static_cast<VkDeviceSize>(getLenInBytes()), copyStream)) {
    THROW_EXCEPTION("DataBuffer::syncToSpecial: Vulkan H2D transfer failed");
  }
  recordSpecialWriteEvent(copyStream);

  if (diagMemory) {
    auto durationNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::high_resolution_clock::now() - startTime).count();
    DSP_DIAG(MEMORY, "Vulkan::syncToSpecial: %lld bytes dev=%d enqueue=%.2f us",
             (long long)getLenInBytes(), deviceId, durationNs / 1000.0);
  }
  // Match CUDA's dual-buffer state machine: H2D synchronization copies the
  // authoritative host value; it is not a device-side mutation.
  readSpecial();
}

// ─── allocateBuffers ──────────────────────────────────────────────────────────

void DataBuffer::allocateBuffers(const bool allocBoth) {
  // Match CUDA's device-backend contract: native arrays always own device
  // storage, while callers request host staging explicitly through allocBoth.
  allocateSpecial();
  if (allocBoth) allocatePrimary();
}

// ─── setSpecial ───────────────────────────────────────────────────────────────

void DataBuffer::setSpecial(void* special, const bool isOwnerSpecial) {
  int devId = -1;
  if (special != nullptr) {
    devId = sd::graph::VulkanMemoryPool::getInstance().getDeviceId(special);
    if (devId < 0) {
      THROW_EXCEPTION("DataBuffer::setSpecial: pointer is not a Vulkan allocation");
    }
  }
  deleteSpecial();  // releases and discharges an owned old special
  // Adopting ownership takes the charge deleteSpecial() will later discharge,
  // so an adopted allocation is never discharged without having been charged.
  sd::memory::chargeDeviceAllocation(devId, ownedSpecialCharge(isOwnerSpecial, special, getLenInBytes()));
  _specialBuffer = special;
  _isOwnerSpecial = isOwnerSpecial;
  _deviceId.store(devId);
  _specialDeviceId.store(devId);
  if (special != nullptr) trackSpecialHolder(this);
}

// ─── setToZeroBuffers ─────────────────────────────────────────────────────────

void DataBuffer::setToZeroBuffers(const bool both) {
  if (getLenInBytes() < 1 || _specialBuffer == nullptr) return;

  const int deviceId = resolveVulkanAllocationDevice(
      _specialBuffer, _specialDeviceId, _deviceId,
      "DataBuffer::setToZeroBuffers: invalid Vulkan allocation identity");

  // CUDA setToZeroBuffers: cudaMemsetAsync on the current stream +
  // recordSpecialWriteEvent + writeSpecial, no host wait. Every later reader
  // or writer of this allocation is ordered after the fill by the device queue.
  auto* fillStream = sd::graph::VulkanExecutionStream::currentOrDefault(deviceId);
  if (fillStream == nullptr || fillStream->deviceId() != deviceId) {
    THROW_EXCEPTION("DataBuffer::setToZeroBuffers: Vulkan stream unavailable");
  }
  waitForSpecialWriteEvent(fillStream);
  if (!sd::graph::VulkanMemoryPool::getInstance().fillAsync(
          _specialBuffer, 0,
          static_cast<VkDeviceSize>(getLenInBytes()), fillStream)) {
    THROW_EXCEPTION("DataBuffer::setToZeroBuffers: Vulkan device fill failed");
  }
  recordSpecialWriteEvent(fillStream);
  writeSpecial();

  if (both && _primaryBuffer != nullptr) {
    std::memset(_primaryBuffer, 0, getLenInBytes());
    readPrimary();
  }

  DSP_DIAG(MEMORY, "Vulkan::setToZeroBuffers: %lld bytes dev=%d both=%d",
           (long long)getLenInBytes(), deviceId, both ? 1 : 0);
}

// ─── migrate ──────────────────────────────────────────────────────────────────

void DataBuffer::migrate() {
  // Migration is a direct Vulkan device-to-device operation. The host copy is
  // neither read nor written, so primary/special actuality remains unchanged.
  if (isConstant) return;
  std::lock_guard<std::mutex> lock(_deleteMutex);
  if (closed || getLenInBytes() == 0) return;

  const int newDev = currentVulkanDeviceId();
  if (newDev < 0) {
    THROW_EXCEPTION("DataBuffer::migrate: invalid target Vulkan device identity");
  }

  // Host-only buffer with no device allocation yet: just update its target
  // device tag (when not frozen) so subsequent allocateSpecial/syncToSpecial
  // lands on newDev instead of staying stuck on the old device.
  if (_specialBuffer == nullptr) {
    if (_deviceId.load() == newDev) return;
    throwIfFrozen("migrate");
    if (_workspace != nullptr) {
      THROW_EXCEPTION(
          "DataBuffer::migrate: workspace-attached buffers require explicit detachment before migration");
    }
    _deviceId.store(newDev);
    return;
  }

  auto& pool = sd::graph::VulkanMemoryPool::getInstance();
  // Resolving the allocation's pool-recorded device repairs stale _deviceId
  // metadata (e.g. a buffer constructed while device 0 was current but
  // allocated by a device-1 segment). That repair, and a real same-device
  // VRAM no-op, keep the storage identity, so they are legal on frozen buffers:
  // a frozen plan's own producer-device view materialization reaches this point
  // through NDArray::syncToDevice. Only an actual move (cross-device or
  // host-resident failover promotion) mutates identity.
  const int oldDev = resolveVulkanAllocationDevice(
      _specialBuffer, _specialDeviceId, _deviceId,
      "DataBuffer::migrate: invalid Vulkan allocation identity");
  sd::graph::VulkanAllocRecord sourceRecord;
  const bool hasSourceRecord = pool.queryRecord(_specialBuffer, sourceRecord);
  const bool oldHostResident = hasSourceRecord && sourceRecord.hostAllocation;
  if (oldDev == newDev && !oldHostResident) return;
  throwIfFrozen("migrate");

  // _workspace owns BOTH primary and special storage. Detaching only special
  // would corrupt workspace ownership or leak the new pool allocation.
  if (_workspace != nullptr) {
    THROW_EXCEPTION(
        "DataBuffer::migrate: workspace-attached buffers require explicit detachment before migration");
  }

  if (oldDev != newDev) {
    std::string capabilityReason;
    if (!sd::graph::VulkanExecutionStream::isCrossDeviceTransferAvailable(
            oldDev, newDev, &capabilityReason)) {
      std::string message =
          "DataBuffer::migrate: Vulkan cross-device transfer is unavailable: ";
      message += capabilityReason;
      THROW_EXCEPTION(message.c_str());
    }
  }

  auto* targetStream =
      sd::graph::VulkanExecutionStream::currentOrDefault(newDev);
  if (targetStream == nullptr || targetStream->deviceId() != newDev) {
    THROW_EXCEPTION(
        "DataBuffer::migrate: destination Vulkan stream is unavailable");
  }

  const auto bytes = static_cast<VkDeviceSize>(getLenInBytes());

  // Mirrors CUDA migrate: move the DEVICE charge with the storage. The old
  // device holds a charge only for an owned device-resident special. Migration
  // is an explicit request for newDev, so admission (commit=false) validates
  // the full logical bytes there before the target allocation and a refusal
  // changes no state. The commit charges what the new allocation actually is:
  // a failover host placement carries no device charge (as CUDA's newCharge).
  auto& counter = sd::memory::MemoryCounter::getInstance();
  const LongType oldCharge =
      ownedSpecialCharge(_isOwnerSpecial, _specialBuffer, getLenInBytes());
  if (!counter.transferDeviceAllocation(oldDev, oldCharge, newDev,
                                        static_cast<LongType>(getLenInBytes()),
                                        false)) {
    THROW_EXCEPTION(
        "DataBuffer::migrate: requested target exceeds device or DEVICE-group memory limits");
  }

  void* newBuffer = pool.allocate(newDev, bytes);
  if (newBuffer == nullptr) {
    const std::string msg =
        "DataBuffer::migrate: destination Vulkan allocation of " +
        std::to_string(static_cast<unsigned long long>(bytes)) +
        " bytes failed on device " + std::to_string(newDev) + ": " +
        sd::graph::VulkanMemoryPool::lastAllocationError();
    THROW_EXCEPTION(msg.c_str());
  }
  const LongType newCharge = ownedSpecialCharge(true, newBuffer, getLenInBytes());

  void* oldBuffer = _specialBuffer;
  const bool releaseOld = _isOwnerSpecial;
  // Order the read of oldBuffer after the last recorded write on both the
  // host-staged path (source copy queue) and the direct peer/same-device path
  // (targetStream) so migration never copies half-written bytes.
  if (hasSourceRecord &&
      !sd::graph::VulkanExecutionStream::canReadDirectly(sourceRecord, newDev)) {
    auto* sourceCopyStream =
        sd::graph::VulkanExecutionStream::defaultCopy(oldDev);
    if (sourceCopyStream == nullptr) {
      pool.freeImmediate(newBuffer);
      THROW_EXCEPTION(
          "DataBuffer::migrate: source Vulkan copy stream is unavailable");
    }
    waitForSpecialWriteEvent(sourceCopyStream);
  } else {
    waitForSpecialWriteEvent(targetStream);
  }
  if (!pool.copyDeviceToDeviceAsync(
          newBuffer, oldBuffer, bytes, targetStream)) {
    targetStream->retireAllocation(newBuffer);
    std::string message =
        "DataBuffer::migrate: Vulkan device-to-device copy failed for device pair ";
    message += std::to_string(oldDev);
    message += " -> ";
    message += std::to_string(newDev);
    THROW_EXCEPTION(message.c_str());
  }

  // Commit revalidates the same live charge (a concurrent allocation may have
  // consumed the admitted capacity) before the old allocation's release is
  // ordered, so a refusal still leaves the original allocation and charge.
  if (!counter.transferDeviceAllocation(oldDev, oldCharge, newDev, newCharge)) {
    // Stream-ordered rollback, including partial staged-copy submission. A
    // failed retirement retains pool ownership until teardown, never a UAF.
    targetStream->retireAllocation(newBuffer);
    THROW_EXCEPTION(
        "DataBuffer::migrate: actual target exceeds device or DEVICE-group memory limits");
  }

  if (releaseOld &&
      targetStream->enqueueHostCallback([oldBuffer]() {
        sd::graph::VulkanMemoryPool::getInstance().freeImmediate(oldBuffer);
      }) == 0) {
    // The old allocation stays published and owned: return its charge from the
    // new device to the old one without limit checks (oldDev != newDev here,
    // so the commit moved exactly these per-device and DEVICE-group amounts).
    sd::memory::dischargeDeviceAllocation(newDev, newCharge);
    sd::memory::chargeDeviceAllocation(oldDev, oldCharge);
    targetStream->retireAllocation(newBuffer);
    THROW_EXCEPTION("DataBuffer::migrate: failed to order source allocation release");
  }

#if defined(SD_GCC_FUNCTRACE)
  sd::array::DataBufferLifecycleTracker::getInstance().recordAllocation(
      newBuffer, getLenInBytes(), _dataType,
      sd::array::BufferType::SPECIAL, this, _workspace != nullptr);
  if (releaseOld) {
    sd::array::DataBufferLifecycleTracker::getInstance().recordDeallocation(
        oldBuffer, sd::array::BufferType::SPECIAL);
  }
#endif

  _specialBuffer = newBuffer;
  _specialAllocBytes = getLenInBytes();
  _isOwnerSpecial = true;
  _specialDeviceId.store(newDev);
  _deviceId.store(newDev);
  trackSpecialHolder(this);

  tl_dspAllocBytes += getLenInBytes();
  tl_dspAllocCount++;
  if (releaseOld) {
    tl_dspFreeBytes += getLenInBytes();
    tl_dspFreeCount++;
  }

  // Reuse the target-stream event as the completion proof for every later
  // consumer and for destruction of the newly owned allocation.
  recordSpecialWriteEvent(targetStream);

  DSP_DIAG(MEMORY,
           "Vulkan::migrate: external-memory peer copy %d -> %d ptr=%p "
           "newPtr=%p len=%lld",
           oldDev, newDev, oldBuffer, newBuffer,
           (long long)getLenInBytes());
}

// ─── Diagnostics / printing ────────────────────────────────────────────────────

void DataBuffer::printSpecialAllocationTraces() {
  // No-op on Vulkan (no StackTrace infra wired to pool).
}

void DataBuffer::showBufferLimited() {
  // No-op.
}

void DataBuffer::showCounters(const char* msg1, const char* msg2) {
  sd_debug("%s %s || primary %p special %p :: wP: %d wS: %d rP: %d rS: %d\n",
           msg1, msg2, _primaryBuffer, _specialBuffer,
           (int)_writePrimary.load(), (int)_writeSpecial.load(),
           (int)_readPrimary.load(), (int)_readSpecial.load());
}

// Must be defined before printHostDevice which uses BUILD_SINGLE_SELECTOR on it.
template <typename T>
void _printHostBuffer(DataBuffer* buffer, long offset) {
  sd::LongType len = buffer->getNumElements();
  auto buff = buffer->template primaryAsT<T>();
  sd::LongType limit = len;
  printf("[");
  sd::DataType dataType = buffer->getDataType();
  for (sd::LongType e = offset; e < limit; e++) {
    if (e > offset) printf(", ");
    if (dataType == sd::DataType::DOUBLE)
      printf("%.15f", (double)buff[e]);
    else if (dataType == sd::DataType::FLOAT32)
      printf("%.15f", (float)buff[e]);
    else if (dataType == sd::DataType::INT64 || dataType == sd::DataType::UINT64)
      printf("%lld", (long long)buff[e]);
    else if (dataType == sd::DataType::INT32 || dataType == sd::DataType::UINT32)
      printf("%d", (int)buff[e]);
    else if (dataType == sd::DataType::BOOL)
      printf("%s", (bool)buff[e] ? "true" : "false");
    else
      printf("%g", (double)buff[e]);
  }
  printf("]\n");
  fflush(stdout);
}

// Explicit instantiations so that BUILD_SINGLE_SELECTOR in printHostDevice
// can resolve _printHostBuffer<T> for every SD_COMMON_TYPES specialisation.
BUILD_SINGLE_TEMPLATE(SD_LIB_EXPORT void _printHostBuffer,
                      (sd::DataBuffer*, long),
                      SD_COMMON_TYPES);

void DataBuffer::printHostDevice(long offset) {
  auto xType = getDataType();
  BUILD_SINGLE_SELECTOR(xType, _printHostBuffer, (this, offset), SD_COMMON_TYPES);
}

void DataBuffer::printBufferDebug(const char* msg, sd::LongType offset, sd::LongType limit) {
  if (msg) sd_printf("%s:\n", msg);
  sd_printf("DataBuffer(Vulkan): DataType=%s, Length=%lld elements, DeviceId=%d\n",
            DataTypeUtils::asString(_dataType).c_str(), (long long)getNumElements(), deviceId());
  if (_primaryBuffer != nullptr) {
    sd_printf("Host buffer (@%p): first element = <see printHostDevice>\n", _primaryBuffer);
  } else {
    sd_printf("Host buffer: nullptr\n");
  }
  if (_specialBuffer != nullptr) {
    sd_printf("Device buffer (@%p): [Vulkan token — use syncToPrimary to read]\n", _specialBuffer);
  } else {
    sd_printf("Device buffer: nullptr\n");
  }
  sd_printf("Sync state: wP=%lld wS=%lld rP=%lld rS=%lld isPrimaryActual=%d isSpecialActual=%d\n",
            (long long)_writePrimary.load(), (long long)_writeSpecial.load(),
            (long long)_readPrimary.load(), (long long)_readSpecial.load(),
            isPrimaryActual() ? 1 : 0, isSpecialActual() ? 1 : 0);
}

// ─── Template instantiations ────────────────────────────────────────────────────

template <typename T>
void DataBuffer::printHostBufferContent(void* buffer, sd::LongType offset, sd::LongType length) {
  T* typedBuffer = reinterpret_cast<T*>(buffer);
  sd_printf("[ ");
  for (sd::LongType i = offset; i < offset + length; i++) {
    if (std::is_arithmetic<T>::value) {
      sd_printf("%g ", (double)typedBuffer[i]);
    } else {
      sd_printf("0x%x ", *reinterpret_cast<int*>(&typedBuffer[i]));
    }
  }
  sd_printf("]");
}
BUILD_SINGLE_TEMPLATE(SD_LIB_EXPORT void DataBuffer::printHostBufferContent,
                      (void* buffer, sd::LongType offset, sd::LongType length),
                      SD_COMMON_TYPES);

template <typename T>
void* DataBuffer::primaryAtOffset(const LongType offset) {
  if (_primaryBuffer == nullptr) return nullptr;
  T* type = reinterpret_cast<T*>(_primaryBuffer);
  return reinterpret_cast<void*>(type + offset);
}

template <typename T>
void* DataBuffer::specialAtOffset(const LongType offset) {
  if (_specialBuffer == nullptr) return nullptr;

  // Vulkan special pointers are stable allocation identities used to recover
  // VkBuffer/VkDeviceMemory records. DEVICE_LOCAL identities are never
  // arithmetic values; callers carry byte/element offsets in shape or
  // descriptor metadata.
  (void)offset;
  return _specialBuffer;
}

// Explicit instantiations for primaryAtOffset / specialAtOffset.
#define MAKE_OFFSET_INST(T)  \
  template SD_LIB_EXPORT void* DataBuffer::primaryAtOffset<T>(sd::LongType); \
  template SD_LIB_EXPORT void* DataBuffer::specialAtOffset<T>(sd::LongType);

MAKE_OFFSET_INST(bool)
MAKE_OFFSET_INST(float16)
MAKE_OFFSET_INST(float8)
MAKE_OFFSET_INST(float8_e5m2)
MAKE_OFFSET_INST(bfloat16)
MAKE_OFFSET_INST(float)
MAKE_OFFSET_INST(double)
MAKE_OFFSET_INST(int8_t)
MAKE_OFFSET_INST(uint8_t)
MAKE_OFFSET_INST(int16_t)
MAKE_OFFSET_INST(int32_t)
MAKE_OFFSET_INST(sd::LongType)
MAKE_OFFSET_INST(uint16_t)
MAKE_OFFSET_INST(uint32_t)
MAKE_OFFSET_INST(uint64_t)

#undef MAKE_OFFSET_INST

// ─── expand ───────────────────────────────────────────────────────────────────

void DataBuffer::expand(const uint64_t size) {
  throwIfFrozen("expand");
  if (static_cast<LongType>(size) <= _lenInBytes) return;

  // allocatePrimary charges a non-workspace primary its _lenInBytes and deletePrimary discharges the
  // final _lenInBytes, so charge only the growth over an owned primary. A borrowed one was never charged.
  const LongType ownedBytes = _isOwnerPrimary && _primaryBuffer != nullptr ? _lenInBytes : 0;
  const LongType growth = _workspace == nullptr ? static_cast<LongType>(size) - ownedBytes : 0;
  auto& counter = sd::memory::MemoryCounter::getInstance();
  if (growth > 0 && (!counter.validateSoftLimit(growth) ||
                     (sd::env_isCPU() ? !counter.validateDevice(_deviceId, growth)
                                      : !counter.validateGroup(sd::memory::MemoryType::HOST, growth)))) {
    std::string msg = "DataBuffer::expand: growth of " + std::to_string(growth) +
                      " bytes exceeds HOST memory limits";
    THROW_EXCEPTION(msg.c_str());
  }

  // DEVICE admission, mirroring CUDA expand's transferDeviceAllocation
  // preflight: the owned old special's charge is released and allocateSpecial()
  // charges the expanded logical length on the current device whenever it
  // allocates (an owned or absent special; a borrowed one is kept as is).
  // Refuse before any host or device state changes.
  const LongType oldSpecialCharge =
      ownedSpecialCharge(_isOwnerSpecial, _specialBuffer, getLenInBytes());
  const int oldSpecialDevice = oldSpecialCharge > 0
      ? resolveVulkanAllocationDevice(
            _specialBuffer, _specialDeviceId, _deviceId,
            "DataBuffer::expand: owned Vulkan allocation has invalid device identity")
      : -1;
  const LongType newSpecialCharge =
      _specialBuffer == nullptr || _isOwnerSpecial ? static_cast<LongType>(size) : 0;
  if (!counter.transferDeviceAllocation(oldSpecialDevice, oldSpecialCharge,
                                        currentVulkanDeviceId(),
                                        newSpecialCharge, false)) {
    THROW_EXCEPTION(
        "DataBuffer::expand: requested target exceeds device or DEVICE-group memory limits");
  }

  // Expand host (primary) buffer.
  int8_t* newBuffer = nullptr;
  size_t allocSize = size + (_workspace == nullptr ? static_cast<size_t>(HOST_ALLOC_PADDING) : 0);
  if (_workspace == nullptr) {
    // Zeroes the data and writes the canary prefix only (same region as allocatePrimary).
    newBuffer = sd::allocateCanaryPaddedHostBuffer(static_cast<size_t>(size),
                                                   static_cast<size_t>(HOST_ALLOC_PADDING));
    if (newBuffer == nullptr) {
      std::string msg = "DataBuffer::expand: host allocation of " + std::to_string(allocSize) + " bytes failed";
      THROW_EXCEPTION(msg.c_str());
    }
  } else {
    ALLOCATE(newBuffer, _workspace, allocSize, int8_t);
  }
  if (_primaryBuffer != nullptr && _lenInBytes > 0) {
    std::memcpy(newBuffer, _primaryBuffer, _lenInBytes);
  }
  if (_isOwnerPrimary) {
    auto ipb = reinterpret_cast<int8_t*>(_primaryBuffer);
    RELEASE(ipb, _workspace);
  }
  _primaryBuffer     = newBuffer;
  _primaryAllocBytes = allocSize;
  _isOwnerPrimary    = true;

  // Retire the old allocation after its queued readers, then allocate the
  // replacement without draining the device.
  if (_isOwnerSpecial && _specialBuffer != nullptr) {
    if (!sd::graph::VulkanMemoryPool::getInstance().free(
            _specialBuffer)) {
      THROW_EXCEPTION("DataBuffer::expand: deferred Vulkan release failed");
    }
    // The length has not changed yet, so this is exactly the charge taken for
    // the released allocation; allocateSpecial() below charges the new length.
    sd::memory::dischargeDeviceAllocation(oldSpecialDevice, oldSpecialCharge);
    _specialBuffer  = nullptr;
    _isOwnerSpecial = false;
  }
  _lenInBytes = size;
  // Charge with _lenInBytes so a throw from the special release above leaves deletePrimary balanced.
  if (growth > 0) {
    if (sd::env_isCPU()) counter.countIn(_deviceId, growth);
    counter.countIn(sd::memory::MemoryType::HOST, growth);
  }
  allocateSpecial();

  // Sync new host data → device.
  syncToSpecial(/*forceSync=*/true);
}

// ─── copyBufferFrom / copyBufferFromHost ──────────────────────────────────────

void DataBuffer::copyBufferFrom(const DataBuffer& other,
                                size_t sizeToCopyinBytes,
                                const sd::LongType offsetThis,
                                const sd::LongType offsetOther) {
  throwIfContentsLost(&other, "DataBuffer::copyBufferFrom (source)");
  if (other._primaryBuffer == nullptr && other._specialBuffer == nullptr) {
    // A zero-length or closed source has nothing to copy (getLenInBytes reports one element for a
    // zero-length one); any other source without storage is an error, not an empty copy.
    if (other._lenInBytes == 0 || other.closed) return;
    THROW_EXCEPTION("DataBuffer::copyBufferFrom: the source has no buffers");
  }

  const VkDeviceSize dstOffset = checkedElementByteOffset(
      offsetThis, getLenInBytes(),
      DataTypeUtils::sizeOfElement(_dataType),
      "DataBuffer::copyBufferFrom: destination offset is out of bounds");
  const VkDeviceSize srcOffset = checkedElementByteOffset(
      offsetOther, other.getLenInBytes(),
      DataTypeUtils::sizeOfElement(other._dataType),
      "DataBuffer::copyBufferFrom: source offset is out of bounds");
  const VkDeviceSize dstRemaining =
      static_cast<VkDeviceSize>(getLenInBytes()) - dstOffset;
  const VkDeviceSize srcRemaining =
      static_cast<VkDeviceSize>(other.getLenInBytes()) - srcOffset;
  const VkDeviceSize copyBytes =
      sizeToCopyinBytes == 0
          ? std::min(dstRemaining, srcRemaining)
          : static_cast<VkDeviceSize>(sizeToCopyinBytes);
  if (copyBytes == 0) return;
  if (copyBytes > dstRemaining || copyBytes > srcRemaining) {
    THROW_EXCEPTION("DataBuffer::copyBufferFrom: copy range is out of bounds");
  }

  if (_specialBuffer == nullptr) allocateSpecial();
  auto& pool = sd::graph::VulkanMemoryPool::getInstance();
  sd::graph::VulkanAllocRecord dstRecord{};
  VkDeviceSize dstInterior = 0;
  if (_specialBuffer == nullptr || !pool.resolveRecord(_specialBuffer, dstRecord, dstInterior) ||
      dstRecord.deviceId < 0) {
    THROW_EXCEPTION(
        "DataBuffer::copyBufferFrom: invalid destination Vulkan allocation identity");
  }
  const int dstDevice = dstRecord.deviceId;
  {
    int expectedDevice = -1;
    if (!_specialDeviceId.compare_exchange_strong(
            expectedDevice, dstDevice, std::memory_order_acq_rel,
            std::memory_order_acquire) &&
        expectedDevice != dstDevice) {
      THROW_EXCEPTION(
          "DataBuffer::copyBufferFrom: invalid destination Vulkan allocation identity");
    }
    _deviceId.store(dstDevice, std::memory_order_release);
  }

  auto* copyStream =
      sd::graph::VulkanExecutionStream::currentOrDefault(dstDevice);
  if (copyStream == nullptr || copyStream->deviceId() != dstDevice) {
    THROW_EXCEPTION(
        "DataBuffer::copyBufferFrom: destination Vulkan stream is unavailable");
  }
  waitForSpecialWriteEvent(copyStream);

  struct ScopedCopyRecords {
    ScopedCopyRecords(uint64_t epoch,
                      const void* ptrA, const sd::graph::VulkanAllocRecord* recA, VkDeviceSize offA,
                      const void* ptrB, const sd::graph::VulkanAllocRecord* recB, VkDeviceSize offB) {
      sd::graph::vulkanPushPreResolvedCopyRecords(epoch, ptrA, recA, offA, ptrB, recB, offB);
    }
    ~ScopedCopyRecords() { sd::graph::vulkanClearPreResolvedCopyRecords(); }
  };

  // A partial write must preserve the untouched primary-actual destination
  // bytes.
  if (copyBytes < static_cast<VkDeviceSize>(getLenInBytes()) &&
      !isSpecialActual() && isPrimaryActual() && _primaryBuffer != nullptr) {
    ScopedCopyRecords copyRecs(pool.registryClearEpoch(),
                               _specialBuffer, &dstRecord, dstInterior,
                               nullptr, nullptr, 0);
    if (!pool.copyHostToDeviceAsync(
            _specialBuffer, _primaryBuffer,
            static_cast<VkDeviceSize>(getLenInBytes()), copyStream, 0, 0)) {
      THROW_EXCEPTION(
          "DataBuffer::copyBufferFrom: Vulkan destination preservation failed");
    }
  }

  // The device copy is the source whenever it is current: a recorded segment that read the host
  // copy would replay the recording-time bytes instead of the buffer's live contents. The host
  // copy is the source only when it alone is current or when there is no device copy (the guard
  // above guarantees one of them exists).
  const bool primarySource =
      other._primaryBuffer != nullptr &&
      (other._specialBuffer == nullptr ||
       (!other.isSpecialActual() && other.isPrimaryActual()));
  if (primarySource) {
    ScopedCopyRecords copyRecs(pool.registryClearEpoch(),
                               _specialBuffer, &dstRecord, dstInterior,
                               nullptr, nullptr, 0);
    if (!pool.copyHostToDeviceAsync(
            _specialBuffer, other._primaryBuffer, copyBytes, copyStream,
            dstOffset, srcOffset)) {
      THROW_EXCEPTION(
          "DataBuffer::copyBufferFrom: Vulkan host-to-device copy failed");
    }
    other.readPrimary();
  } else {
    if (other._specialBuffer == nullptr) {
      THROW_EXCEPTION(
          "DataBuffer::copyBufferFrom: source has no authoritative Vulkan storage");
    }
    sd::graph::VulkanAllocRecord sourceRecord{};
    VkDeviceSize srcInterior = 0;
    const int trackedSrcDevice =
        other._specialDeviceId.load(std::memory_order_acquire);
    if (!pool.resolveRecord(other._specialBuffer, sourceRecord, srcInterior) ||
        sourceRecord.deviceId < 0 ||
        (trackedSrcDevice >= 0 && trackedSrcDevice != sourceRecord.deviceId)) {
      THROW_EXCEPTION(
          "DataBuffer::copyBufferFrom: invalid source Vulkan allocation identity");
    }
    const int srcDevice = sourceRecord.deviceId;

    // A device with no direct path to the source's memory reads it through
    // host memory on defaultCopy(srcDevice). Order that stream after the last
    // recorded write on srcDevice (mirroring DataBuffer::migrate()).
    const bool direct =
        srcDevice == dstDevice ||
        sd::graph::VulkanExecutionStream::canReadDirectly(sourceRecord, dstDevice);
    auto* sourceStream = direct
        ? sd::graph::VulkanExecutionStream::currentOrDefault(srcDevice)
        : sd::graph::VulkanExecutionStream::defaultCopy(srcDevice);
    if (sourceStream == nullptr || sourceStream->deviceId() != srcDevice) {
      THROW_EXCEPTION(
          "DataBuffer::copyBufferFrom: source Vulkan stream is unavailable");
    }
    other.waitForSpecialWriteEvent(sourceStream);

    ScopedCopyRecords copyRecs(pool.registryClearEpoch(),
                               _specialBuffer, &dstRecord, dstInterior,
                               other._specialBuffer, &sourceRecord, srcInterior);
    const bool copied =
        direct ? pool.copyDeviceToDeviceAsync(
                     _specialBuffer, other._specialBuffer, copyBytes,
                     copyStream, dstOffset, srcOffset)
               : pool.copyDeviceToDeviceThroughHost(
                     _specialBuffer, other._specialBuffer, copyBytes,
                     copyStream, dstOffset, srcOffset);
    if (!copied) {
      THROW_EXCEPTION(
          "DataBuffer::copyBufferFrom: Vulkan device-to-device copy failed");
    }
    other.readSpecial();
  }

  recordSpecialWriteEvent(copyStream);
  writeSpecial();
}

void DataBuffer::copyBufferFromHost(const void* hostBuffer, size_t sizeToCopyinBytes,
                                    const sd::LongType offsetThis,
                                    const sd::LongType offsetHostBuffer) {
  if (hostBuffer == nullptr) return;

  const size_t elementSize = DataTypeUtils::sizeOfElement(_dataType);
  const VkDeviceSize dstOffset = checkedElementByteOffset(
      offsetThis, getLenInBytes(), elementSize,
      "DataBuffer::copyBufferFromHost: destination offset is out of bounds");
  const VkDeviceSize srcOffset = checkedHostByteOffset(
      offsetHostBuffer, elementSize,
      "DataBuffer::copyBufferFromHost: host offset is out of bounds");
  const VkDeviceSize remaining =
      static_cast<VkDeviceSize>(getLenInBytes()) - dstOffset;
  const VkDeviceSize copyBytes =
      sizeToCopyinBytes == 0
          ? remaining
          : static_cast<VkDeviceSize>(sizeToCopyinBytes);
  if (copyBytes == 0) return;
  if (copyBytes > remaining) {
    THROW_EXCEPTION(
        "DataBuffer::copyBufferFromHost: copy range is out of bounds");
  }

  if (_specialBuffer == nullptr) allocateSpecial();
  auto& pool = sd::graph::VulkanMemoryPool::getInstance();
  const int dstDevice = resolveVulkanAllocationDevice(
      _specialBuffer, _specialDeviceId, _deviceId,
      "DataBuffer::copyBufferFromHost: invalid Vulkan allocation identity");

  auto* copyStream =
      sd::graph::VulkanExecutionStream::currentOrDefault(dstDevice);
  if (copyStream == nullptr || copyStream->deviceId() != dstDevice) {
    THROW_EXCEPTION(
        "DataBuffer::copyBufferFromHost: Vulkan stream is unavailable");
  }
  waitForSpecialWriteEvent(copyStream);

  if (!pool.copyHostToDeviceAsync(
          _specialBuffer, hostBuffer, copyBytes, copyStream,
          dstOffset, srcOffset)) {
    THROW_EXCEPTION(
        "DataBuffer::copyBufferFromHost: Vulkan host-to-device copy failed");
  }

  recordSpecialWriteEvent(copyStream);
  writeSpecial();
}

// ─── memcpy (static) ──────────────────────────────────────────────────────────

template <typename T>
void memcpyWithT(DataBuffer* dst, DataBuffer* src, sd::LongType startingOffset,
                 sd::LongType dstOffset, sd::LongType n) {
  const auto sizeOfElement =
      static_cast<sd::LongType>(DataTypeUtils::sizeOfElement(src->getDataType()));
  sd::LongType srcAvailable =
      src->getLenInBytes() - startingOffset * sizeOfElement;
  sd::LongType dstAvailable =
      dst->getLenInBytes() - dstOffset * sizeOfElement;
  sd::LongType copyBytes =
      n > 0 ? n * sizeOfElement
            : (srcAvailable < dstAvailable ? srcAvailable : dstAvailable);
  if (copyBytes > srcAvailable) copyBytes = srcAvailable;
  if (copyBytes > dstAvailable) copyBytes = dstAvailable;
  if (copyBytes <= 0) return;

  // DataBuffer::memcpy is the device-side copy primitive on accelerator
  // backends.  copyBufferFrom preserves Vulkan stream ordering, chooses H2D
  // or D2D from the source actuality counters, records the destination write
  // event, and marks the destination special buffer authoritative.
  dst->copyBufferFrom(*src, static_cast<size_t>(copyBytes), dstOffset,
                      startingOffset);
}

// Explicit instantiations for memcpyWithT so BUILD_SINGLE_SELECTOR can resolve them.
BUILD_SINGLE_TEMPLATE(SD_LIB_EXPORT void memcpyWithT,
                      (sd::DataBuffer*, sd::DataBuffer*, sd::LongType, sd::LongType, sd::LongType),
                      SD_COMMON_TYPES);
// FP8 storage is intentionally outside SD_COMMON_TYPES (and has no selective-rendering
// flag), so dispatch both formats explicitly. The copy is byte-sized from the source
// element width, which is exact for any fixed-width type; string buffers (offset header
// plus variable-length payload) stay unsupported.
template SD_LIB_EXPORT void memcpyWithT<float8>(sd::DataBuffer*, sd::DataBuffer*, sd::LongType,
                                                sd::LongType, sd::LongType);
template SD_LIB_EXPORT void memcpyWithT<float8_e5m2>(sd::DataBuffer*, sd::DataBuffer*, sd::LongType,
                                                     sd::LongType, sd::LongType);

void DataBuffer::memcpy(DataBuffer* dst, DataBuffer* src,
                        sd::LongType startingOffset, sd::LongType dstOffset, sd::LongType n) {
  const auto dataType = src->getDataType();
  if (dataType == DataType::FLOAT8) {
    memcpyWithT<float8>(dst, src, startingOffset, dstOffset, n);
    return;
  }
  if (dataType == DataType::FLOAT8_E5M2) {
    memcpyWithT<float8_e5m2>(dst, src, startingOffset, dstOffset, n);
    return;
  }
  BUILD_SINGLE_SELECTOR(dataType, memcpyWithT,
                        (dst, src, startingOffset, dstOffset, n), SD_COMMON_TYPES);
}

// ─── DataBuffer::dup ──────────────────────────────────────────────────────────

DataBuffer DataBuffer::dup() {
  DataBuffer result;
  result._dataType   = _dataType;
  result._lenInBytes = _lenInBytes;
  result._primaryBuffer  = nullptr;
  result._specialBuffer  = nullptr;
  result._isOwnerPrimary = false;
  result._isOwnerSpecial = false;
  result.allocateBuffers(true);
  result.copyCounters(*this);
  result.copyBufferFrom(*this);
  return result;
}

// ─── Backend suspension (vulkanSuspend / vulkanResume) ────────────────────────

// Defined in graph/impl/NativeDynamicShapePlan.cpp: the plans pinning a buffer,
// read from the frozen-pin registry without dereferencing the buffer.
SD_LIB_EXPORT std::string describeFrozenPinOwners(DataBuffer* db);

class VulkanDataBufferLifecycle {
 public:
  static void forget(DataBuffer* buffer) {
    std::lock_guard<std::recursive_mutex> lock(specialHolderMutex());
    specialHolders().erase(buffer);
    if (lostBuffers().erase(buffer) > 0) {
      g_lostBufferCount.fetch_sub(1, std::memory_order_acq_rel);
    }
  }

  // `to` took over `from`'s storage (move construction / move assignment).
  static void transfer(DataBuffer* from, DataBuffer* to) {
    if (from == nullptr || to == nullptr || from == to) return;
    std::lock_guard<std::recursive_mutex> lock(specialHolderMutex());
    if (lostBuffers().erase(to) > 0) {
      g_lostBufferCount.fetch_sub(1, std::memory_order_acq_rel);
    }
    if (specialHolders().count(from) > 0) specialHolders().insert(to);
    auto lostIt = lostBuffers().find(from);
    if (lostIt != lostBuffers().end()) {
      // The lost state travels with the (stale) storage; the count is unchanged.
      const int device = lostIt->second;
      lostBuffers().erase(lostIt);
      lostBuffers()[to] = device;
    }
  }

  // See vulkanSuspendDataBuffers() below.
  static int suspend(std::string& error, uint64_t& hostSynced, uint64_t& released,
                     uint64_t& lostNow) {
    hostSynced = 0;
    released = 0;
    lostNow = 0;
    auto& pool = sd::graph::VulkanMemoryPool::getInstance();
    std::lock_guard<std::recursive_mutex> lock(specialHolderMutex());

    struct Pending {
      DataBuffer* buffer;
      int device;
      bool lost;
    };
    std::vector<Pending> pending;
    pending.reserve(specialHolders().size());

    // 1. Classify. Nothing is mutated until every buffer has been checked.
    //    A buffer a frozen plan still pins aborts the suspend; every such
    //    buffer is named (address, device allocation, size, dtype, device,
    //    pin count) together with the plans pinning it.
    constexpr size_t kMaxNamedPins = 8;
    size_t pinnedBuffers = 0;
    std::string pinnedDetail;
    for (DataBuffer* buffer : specialHolders()) {
      if (buffer->closed || buffer->_specialBuffer == nullptr) continue;
      const int pins = buffer->_frozenRefCount.load(std::memory_order_acquire);
      if (pins > 0) {
        if (++pinnedBuffers <= kMaxNamedPins) {
          char addresses[96];
          std::snprintf(addresses, sizeof(addresses), "DataBuffer@%p (device allocation %p)",
                        static_cast<void*>(buffer), buffer->_specialBuffer);
          const std::string owners = describeFrozenPinOwners(buffer);
          pinnedDetail += "\n  ";
          pinnedDetail += addresses;
          pinnedDetail += ": " + std::to_string(buffer->getLenInBytes()) + " bytes " +
                          DataTypeUtils::asString(buffer->getDataType()) + " on Vulkan device " +
                          std::to_string(buffer->_specialDeviceId.load(std::memory_order_acquire)) +
                          ", " + std::to_string(pins) + " pin(s), pinned by " +
                          (owners.empty() ? std::string("an untracked frozen reference") : owners);
        }
        continue;
      }
      int device = buffer->_specialDeviceId.load(std::memory_order_acquire);
      if (device < 0) device = pool.getDeviceId(buffer->_specialBuffer);
      auto* context =
          device >= 0 ? sd::graph::VulkanDeviceContext::existingContext(device) : nullptr;
      const bool deviceLost = context != nullptr && context->isLost();
      const bool deviceOnly = !buffer->isPrimaryActual() && buffer->isSpecialActual();
      pending.push_back({buffer, device, deviceLost && deviceOnly});
    }
    if (pinnedBuffers > 0) {
      error = "vulkanSuspend: " + std::to_string(pinnedBuffers) +
              " DataBuffer(s) pinned by a frozen dynamic-shape plan hold device addresses "
              "across the suspension; clear the native plan caches first "
              "(DeviceLifecycle.suspend()/resume() do) or close the pinning plans:" +
              pinnedDetail;
      if (pinnedBuffers > kMaxNamedPins) {
        error += "\n  ... and " + std::to_string(pinnedBuffers - kMaxNamedPins) + " more";
      }
      return 1;
    }

    // 2. Copy every device-only value home while all specials still exist (a
    //    borrowed special may alias another buffer's owned allocation).
    for (const auto& entry : pending) {
      DataBuffer* buffer = entry.buffer;
      if (entry.lost || buffer->_lenInBytes == 0) continue;
      if (buffer->isPrimaryActual() || !buffer->isSpecialActual()) continue;
      try {
        buffer->syncToPrimary(nullptr, true);
      } catch (const std::exception& e) {
        error = std::string("vulkanSuspend: copying a device-resident DataBuffer to the host "
                            "failed on Vulkan device ") +
                std::to_string(entry.device) + ": " + e.what();
        return 1;
      }
      ++hostSynced;
    }

    // 3. Drop every special. The caller drained the queues, so owned
    //    allocations are released immediately (a lost device included: Vulkan
    //    permits destroying objects of a lost device).
    for (const auto& entry : pending) {
      DataBuffer* buffer = entry.buffer;
      void* special = buffer->_specialBuffer;
      if (buffer->_isOwnerSpecial && special != nullptr) {
        const LongType charge =
            ownedSpecialCharge(buffer->_isOwnerSpecial, special, buffer->getLenInBytes());
        pool.freeImmediate(special);
        sd::memory::dischargeDeviceAllocation(entry.device, charge);
        ++released;
      }
      try {
        buffer->clearSpecialWriteEvent();
      } catch (const std::exception&) {
        // The event's device is gone; forget it rather than abort mid-sweep.
        buffer->_writeEvent = nullptr;
        buffer->_writeEventRecorded.store(false, std::memory_order_release);
        buffer->_writeEventDeviceId.store(-1, std::memory_order_release);
      }
      buffer->_specialBuffer = nullptr;
      buffer->_specialAllocBytes = 0;
      buffer->_isOwnerSpecial = false;
      buffer->_specialDeviceId.store(-1);
      // The buffer keeps its device affinity; its next device use re-allocates
      // there and uploads the host copy.
      if (entry.device >= 0) buffer->_deviceId.store(entry.device);
      if (entry.lost) {
        if (lostBuffers().emplace(buffer, entry.device).second) {
          g_lostBufferCount.fetch_add(1, std::memory_order_acq_rel);
        }
        ++lostNow;
      } else if (buffer->_primaryBuffer != nullptr) {
        // Host-authoritative: the next device use must upload, never trust a
        // special-side read tick left over from before the suspension.
        buffer->writePrimary();
      }
    }
    return 0;
  }
};

// Hooks for array/impl/DataBuffer.cpp (constructors / destructor) and
// legacy/vulkan/NativeOps.cpp (vulkanSuspend). Declared at their call sites to
// keep this seam out of DataBuffer.h.
SD_LIB_EXPORT void vulkanDataBufferTrackSpecialHolder(DataBuffer* buffer) {
  trackSpecialHolder(buffer);
}

SD_LIB_EXPORT void vulkanDataBufferForget(DataBuffer* buffer) {
  // Flush any parked Vulkan eager batch holding this DataBuffer* or its
  // backing special token (for views sharing the same device allocation) BEFORE
  // ~DataBuffer() marks MAGIC_DESTROYED or skips deleteSpecial() for
  // constant/non-owning buffers (e.g. NDArrayFactory::create constant scalars).
  sd::graph::vulkanEagerFlushBatchesReferencingBuffer(buffer);
  if (buffer != nullptr) {
    if (void* sp = buffer->special()) sd::graph::vulkanEagerFlushBatchesReferencing(sp);
  }
  VulkanDataBufferLifecycle::forget(buffer);
}

SD_LIB_EXPORT void vulkanDataBufferTransfer(DataBuffer* from, DataBuffer* to) {
  sd::graph::vulkanEagerFlushBatchesReferencingBuffer(from);
  if (from != nullptr) {
    if (void* sp = from->special()) sd::graph::vulkanEagerFlushBatchesReferencing(sp);
  }
  VulkanDataBufferLifecycle::transfer(from, to);
}

SD_LIB_EXPORT void vulkanDataBufferFlushPendingEager(const DataBuffer* buffer) {
  sd::graph::vulkanEagerFlushBatchesReferencingBuffer(buffer);
  if (buffer != nullptr) {
    if (void* sp = const_cast<DataBuffer*>(buffer)->special()) {
      sd::graph::vulkanEagerFlushBatchesReferencing(sp);
    }
  }
}

/**
 * Makes every tracked DataBuffer host-authoritative and drops its device copy.
 * Device-only contents are copied to the host first; a buffer whose only valid
 * copy is on a lost device is recorded as lost instead (every later data access
 * throws). The caller must have drained every queue and must hold the backend
 * quiescent. Returns 0 on success, non-zero with `error` set otherwise; on
 * failure no special has been dropped yet.
 */
SD_LIB_EXPORT int vulkanSuspendDataBuffers(std::string& error, uint64_t& hostSynced,
                                           uint64_t& released, uint64_t& lostNow) {
  return VulkanDataBufferLifecycle::suspend(error, hostSynced, released, lostNow);
}

SD_LIB_EXPORT uint64_t vulkanLostDataBufferCount() {
  return g_lostBufferCount.load(std::memory_order_acquire);
}

}  // namespace sd

#endif  // SD_VULKAN
