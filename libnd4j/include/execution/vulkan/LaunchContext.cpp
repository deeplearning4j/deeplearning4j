/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <execution/KernelStatusRecord.h>
#include <execution/LaunchContext.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanDeviceManager.h>
#include <graph/vulkan/VulkanMemoryPool.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

namespace {

struct ContextBuffersTls {
  sd::ContextBuffers dev0;
  std::map<int, sd::ContextBuffers> others;
};

thread_local ContextBuffersTls g_contextBuffersTls;
std::atomic<sd::LaunchContext*> g_defaultContext0{nullptr};

std::mutex& streamBindingsMutex() {
  static auto* mutex = new std::mutex();
  return *mutex;
}

std::map<const sd::LaunchContext*, sd::Pointer>& streamBindings() {
  static auto* bindings =
      new std::map<const sd::LaunchContext*, sd::Pointer>();
  return *bindings;
}

sd::ContextBuffers& contextBuffersForDevice(int deviceId) {
  if (deviceId == 0) return g_contextBuffersTls.dev0;
  return g_contextBuffersTls.others[deviceId];
}

sd::ContextBuffers& contextBuffersForCurrentDevice() {
  return contextBuffersForDevice(sd::graph::VulkanDeviceManager::currentDeviceId());
}

sd::ContextBuffers& initializedContextBuffers() {
  const int deviceId = sd::graph::VulkanDeviceManager::currentDeviceId();
  auto& buffers = contextBuffersForDevice(deviceId);
  if (!buffers.isInitialized() || buffers.deviceId() != deviceId) {
    buffers.initialize();
  }
  return buffers;
}

}  // namespace

namespace sd {
namespace graph {

void bindVulkanExecutionStream(LaunchContext* context, Pointer stream) {
  if (context == nullptr) {
    THROW_EXCEPTION("Cannot bind a Vulkan stream to a null LaunchContext");
  }

  std::lock_guard<std::mutex> lock(streamBindingsMutex());
  if (stream == nullptr) {
    streamBindings().erase(context);
  } else {
    streamBindings()[context] = stream;
  }
}

Pointer vulkanExecutionStream(const LaunchContext* context) {
  if (context == nullptr) return nullptr;

  std::lock_guard<std::mutex> lock(streamBindingsMutex());
  const auto it = streamBindings().find(context);
  return it == streamBindings().end() ? nullptr : it->second;
}

void releaseVulkanExecutionStream(const LaunchContext* context) {
  if (context == nullptr) return;
  std::lock_guard<std::mutex> lock(streamBindingsMutex());
  streamBindings().erase(context);
}

size_t releaseAllVulkanExecutionStreamBindings() {
  std::lock_guard<std::mutex> lock(streamBindingsMutex());
  const size_t dropped = streamBindings().size();
  streamBindings().clear();
  return dropped;
}

}  // namespace graph

std::vector<LaunchContext*>& LaunchContext::contexts() {
  static auto* managedContexts = new std::vector<LaunchContext*>();
  return *managedContexts;
}

std::mutex LaunchContext::_mutex;
SD_MAP_IMPL<int, std::mutex*> LaunchContext::_deviceMutexes;

LaunchContext::LaunchContext()
    : _deviceID(graph::VulkanDeviceManager::currentDeviceId()) {}

LaunchContext::LaunchContext(Pointer stream, Pointer reductionPointer,
                             Pointer scalarPointer, Pointer allocationPointer)
    : _deviceID(graph::VulkanDeviceManager::currentDeviceId()) {
  Pointer validatedStream = nullptr;
  if (stream != nullptr) {
    auto* executionStream =
        graph::VulkanExecutionStream::fromOpaque(stream, false);
    if (executionStream == nullptr) {
      THROW_EXCEPTION("Invalid Vulkan execution stream");
    }
    if (executionStream->deviceId() != _deviceID) {
      THROW_EXCEPTION("Vulkan execution stream belongs to a different device");
    }
    validatedStream = executionStream;
  }

  auto& buffers = initializedContextBuffers();
  buffers.setReductionBuffer(reductionPointer);
  buffers.setScalarBuffer(scalarPointer);
  buffers.setAllocationBuffer(allocationPointer);

  if (validatedStream != nullptr) {
    graph::bindVulkanExecutionStream(this, validatedStream);
  }
}

LaunchContext::~LaunchContext() {
  graph::releaseVulkanExecutionStream(this);
}

bool LaunchContext::isManagedContext(LaunchContext* contextPtr) {
  std::lock_guard<std::mutex> lock(_mutex);
  const auto& managedContexts = contexts();
  return std::find(managedContexts.begin(), managedContexts.end(), contextPtr) !=
         managedContexts.end();
}

void LaunchContext::operator delete(void* ptr) noexcept {
  if (ptr == nullptr) return;
  auto* context = reinterpret_cast<LaunchContext*>(ptr);
  if (isManagedContext(context)) return;
  ::operator delete(ptr);
}

#ifndef __JAVACPP_HACK__
std::mutex* LaunchContext::deviceMutex() {
  const int deviceId = graph::VulkanDeviceManager::currentDeviceId();
  std::lock_guard<std::mutex> lock(_mutex);
  auto& mutex = _deviceMutexes[deviceId];
  if (mutex == nullptr) mutex = new std::mutex();
  return mutex;
}
#endif

LaunchContext* LaunchContext::defaultContext() {
  auto& manager = graph::VulkanDeviceManager::getInstance();
  if (manager.isInitialized()) {
    const int fastDev = graph::VulkanDeviceManager::currentDeviceId();
    if (fastDev == 0) {
      if (LaunchContext* cached = g_defaultContext0.load(std::memory_order_acquire)) {
        return cached;
      }
    }
  } else if (!manager.initialize()) {
    THROW_EXCEPTION("Vulkan device initialization failed");
  }

  const int deviceId = graph::VulkanDeviceManager::currentDeviceId();
  if (deviceId < 0 || deviceId >= manager.deviceCount()) {
    THROW_EXCEPTION("Invalid current Vulkan device");
  }

  std::lock_guard<std::mutex> lock(_mutex);
  const size_t requiredSize = static_cast<size_t>(deviceId + 1);
  if (contexts().size() < requiredSize) {
    contexts().resize(requiredSize, nullptr);
  }
  if (_deviceMutexes[deviceId] == nullptr) {
    _deviceMutexes[deviceId] = new std::mutex();
  }
  if (contexts()[deviceId] == nullptr) {
    contexts()[deviceId] = new LaunchContext();
  }
  LaunchContext* ctx = contexts()[deviceId];
  if (deviceId == 0 && ctx != nullptr) {
    g_defaultContext0.store(ctx, std::memory_order_release);
  }
  return ctx;
}

bool LaunchContext::isInitialized() {
  // defaultContext() and errorReference() need only an initialized manager and
  // a valid current device. A thread's context buffers are set up lazily, so
  // requiring them made safeSetErrorContext drop the errors of every thread
  // that had not used them on its current device.
  auto& manager = graph::VulkanDeviceManager::getInstance();
  if (!manager.isInitialized()) return false;
  const int deviceId = graph::VulkanDeviceManager::currentDeviceId();
  return deviceId >= 0 && deviceId < manager.deviceCount();
}

void LaunchContext::releaseBuffers() {
  const int deviceId = graph::VulkanDeviceManager::currentDeviceId();
  if (deviceId == 0) {
    g_contextBuffersTls.dev0.release();
    return;
  }
  auto it = g_contextBuffersTls.others.find(deviceId);
  if (it != g_contextBuffersTls.others.end()) it->second.release();
}

void LaunchContext::swapContextBuffers(ContextBuffers& buffers) {
  contextBuffersForCurrentDevice() = std::move(buffers);
}

ErrorReference* LaunchContext::errorReference() {
  return contextBuffersForCurrentDevice().errorReference();
}

ErrorReference* LaunchContext::currentErrorReference() {
  auto& manager = graph::VulkanDeviceManager::getInstance();
  if (!manager.isInitialized()) return nullptr;
  const int deviceId = graph::VulkanDeviceManager::currentDeviceId();
  if (deviceId < 0 || deviceId >= manager.deviceCount()) return nullptr;
  return contextBuffersForDevice(deviceId).errorReference();
}

void* LaunchContext::engine() { return _engine; }

// The Vulkan device record (execution/KernelStatusRecord.h): one INT32 [KERNEL_STATUS_WORDS] pool allocation per
// device, which a compiled lane's recordKernelStatus claims (SpirvSimtLane: an atomic OR of KERNEL_STATUS_CLAIM_BIT)
// at DispatchKernel::statusRecordInput, where VulkanSegmentRecorder binds vulkanKernelStatusWords(device). One
// stream-ordered download publishes it to the host mirror; a landed failure is consumed once, and the clear is a
// stream-ordered fill after it. Every stream of a device runs on the device's canonical queue, so a download follows
// every dispatch queued before it and a clear precedes every dispatch queued after it. Nothing waits on the host.
// kv_scatter keeps its plan-owned record (helpers/vulkan/kv_scatter.cpp).
class KernelStatusRecord {
 public:
  void* words = nullptr;                          // pool token; null before the first bind and after a suspend
  const int32_t* directMappedWords = nullptr;     // UMA HOST_COHERENT mapped view of `words`, or null
  int32_t mirror[KERNEL_STATUS_WORDS] = {};       // the last publication's destination
  graph::VulkanExecutionStream* owner = nullptr;  // the stream the outstanding publication was queued on
  uint64_t ownerId = 0;
  uint64_t published = 0;                         // that publication's sequence; 0 when none is outstanding
  bool directRead = false;                        // true when publication observes `directMappedWords` directly
  std::mutex mutex;
};

namespace {

constexpr VkDeviceSize kKernelStatusBytes = sizeof(int32_t) * KERNEL_STATUS_WORDS;

std::mutex& kernelStatusRegistryMutex() {
  static auto* mutex = new std::mutex();
  return *mutex;
}

// One record per device, created on first use and never deleted (a suspend only resets it), so a record pointer a
// caller holds stays valid.
std::vector<KernelStatusRecord*>& kernelStatusRegistry() {
  static auto* records = new std::vector<KernelStatusRecord*>();
  return *records;
}

KernelStatusRecord* deviceKernelStatusRecord(int deviceId, bool create) {
  if (deviceId < 0) return nullptr;
  std::lock_guard<std::mutex> lock(kernelStatusRegistryMutex());
  auto& records = kernelStatusRegistry();
  if (static_cast<size_t>(deviceId) >= records.size()) {
    if (!create) return nullptr;
    records.resize(static_cast<size_t>(deviceId) + 1, nullptr);
  }
  KernelStatusRecord*& record = records[static_cast<size_t>(deviceId)];
  if (record == nullptr && create) record = new KernelStatusRecord();
  return record;
}

// The stream a record operation is ordered on: `stream` when it is a live stream of the device, else the device's
// current stream (one canonical queue per device, so either orders the same).
graph::VulkanExecutionStream* kernelStatusStream(void* stream, int deviceId) {
  auto* resolved = stream != nullptr ? graph::VulkanExecutionStream::fromOpaque(stream, false) : nullptr;
  if (resolved == nullptr || resolved->deviceId() != deviceId)
    resolved = graph::VulkanExecutionStream::currentOrDefault(deviceId);
  return resolved;
}

// The outstanding publication's stream, or null when it was destroyed or retired: such a stream completed its work
// first, so the publication landed. Never dereference a dead owner.
graph::VulkanExecutionStream* liveOwner(const KernelStatusRecord& record) {
  auto* live = graph::VulkanExecutionStream::fromOpaque(record.owner, false);
  return live != nullptr && live->uniqueId() == record.ownerId ? live : nullptr;
}

void forgetPublication(KernelStatusRecord& record) {
  record.owner = nullptr;
  record.ownerId = 0;
  record.published = 0;
  record.directRead = false;
  std::fill(std::begin(record.mirror), std::end(record.mirror), KERNEL_STATUS_OK);
}

}  // namespace

namespace graph {

void* vulkanKernelStatusWords(int deviceId) {
  KernelStatusRecord* record = deviceKernelStatusRecord(deviceId, true);
  if (record == nullptr) THROW_EXCEPTION("Vulkan kernel status record: no device to own it");
  std::lock_guard<std::mutex> lock(record->mutex);
  if (record->words != nullptr) return record->words;
  auto& pool = VulkanMemoryPool::getInstance();
  void* words = pool.allocate(deviceId, kKernelStatusBytes);
  auto* stream = VulkanExecutionStream::currentOrDefault(deviceId);
  if (words == nullptr || stream == nullptr || !stream->enqueueFill(words, 0, kKernelStatusBytes)) {
    if (words != nullptr) pool.freeImmediate(words);
    THROW_EXCEPTION("Vulkan kernel status record: allocating or clearing the device words failed");
  }
  record->words = words;
  record->directMappedWords = nullptr;
  VulkanAllocRecord allocRec;
  VkDeviceSize interior = 0;
  auto* ctx = VulkanDeviceContext::existingContext(deviceId);
  if (ctx != nullptr && ctx->caps().uma && pool.resolveRecord(words, allocRec, interior) &&
      allocRec.hostVisible && allocRec.mappedPtr != nullptr &&
      (allocRec.memoryPropertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0 &&
      interior <= allocRec.logicalSize && kKernelStatusBytes <= allocRec.logicalSize - interior) {
    record->directMappedWords = reinterpret_cast<const int32_t*>(
        static_cast<const uint8_t*>(allocRec.mappedPtr) + interior);
  }
  forgetPublication(*record);
  return words;
}

bool consumeVulkanKernelStatus(int deviceId, void* stream, KernelStatusReport& report) {
  KernelStatusRecord* record = deviceKernelStatusRecord(deviceId, false);
  if (record == nullptr) return false;
  std::lock_guard<std::mutex> lock(record->mutex);
  if (record->words == nullptr || record->published == 0) return false;
  auto* owner = liveOwner(*record);
  if (owner != nullptr && !owner->isComplete(record->published)) return false;
  const bool directRead = record->directRead && record->directMappedWords != nullptr;
  record->published = 0;
  record->directRead = false;
  if (directRead) {
    std::memcpy(record->mirror, record->directMappedWords, kKernelStatusBytes);
  }
  if (record->mirror[0] == KERNEL_STATUS_OK) return false;
  const KernelStatusReport landed = decodeKernelStatus(record->mirror);
  auto* clearing = kernelStatusStream(stream, deviceId);
  if (clearing == nullptr || !clearing->enqueueFill(record->words, 0, kKernelStatusBytes))
    THROW_EXCEPTION("Vulkan kernel status record: clearing a consumed record failed");
  forgetPublication(*record);
  // A claim whose code never landed (claim bit alone) is cleared above and reports nothing.
  if (landed.code <= KERNEL_STATUS_OK) return false;
  report = landed;
  return true;
}

void publishVulkanKernelStatus(int deviceId, void* stream) {
  KernelStatusRecord* record = deviceKernelStatusRecord(deviceId, false);
  if (record == nullptr) return;
  std::lock_guard<std::mutex> lock(record->mutex);
  if (record->words == nullptr) return;
  if (record->published != 0) {
    auto* owner = liveOwner(*record);
    if (owner != nullptr && !owner->isComplete(record->published)) return;
  }
  auto* publishing = kernelStatusStream(stream, deviceId);
  if (publishing == nullptr)
    THROW_EXCEPTION("Vulkan kernel status record: queueing its publication failed");
  // UMA HOST_COHERENT fast path: when `publishing` already covers the device's latest queue order,
  // its fence/timeline completion guarantees host visibility of `directMappedWords` (Vulkan 1.2 §7.4),
  // eliminating a per-step vkCmdCopyBuffer + staging allocation + GPU transfer barrier.
  if (record->directMappedWords != nullptr) {
    auto* ctx = VulkanDeviceContext::existingContext(deviceId);
    uint64_t coveredSeq = 0;
    if (ctx != nullptr && !ctx->isLost() &&
        publishing->latestSequenceCoversQueueOrder(ctx->latestQueueOrder(), coveredSeq)) {
      record->owner = publishing;
      record->ownerId = publishing->uniqueId();
      record->published = coveredSeq;
      record->directRead = true;
      return;
    }
  }
  if (!publishing->enqueueCopy(record->mirror, record->words, kKernelStatusBytes, 2))
    THROW_EXCEPTION("Vulkan kernel status record: queueing its publication failed");
  record->owner = publishing;
  record->ownerId = publishing->uniqueId();
  record->published = publishing->lastSequence();
  record->directRead = false;
}

void resetAllVulkanKernelStatusRecords() {
  std::lock_guard<std::mutex> lock(kernelStatusRegistryMutex());
  for (KernelStatusRecord* record : kernelStatusRegistry()) {
    if (record == nullptr) continue;
    std::lock_guard<std::mutex> recordLock(record->mutex);
    record->words = nullptr;
    record->directMappedWords = nullptr;
    forgetPublication(*record);
  }
}

}  // namespace graph

KernelStatusRecord* LaunchContext::kernelStatusRecord(bool create) {
  return deviceKernelStatusRecord(_deviceID, create);
}

bool consumeKernelStatus(LaunchContext* context, void* streamPtr, KernelStatusReport& report) {
  if (context == nullptr) return false;
  return graph::consumeVulkanKernelStatus(context->getDeviceID(), streamPtr, report);
}

void surfaceKernelStatus(LaunchContext* context) {
  KernelStatusReport report;
  if (consumeKernelStatus(context, nullptr, report)) throwKernelStatus(report);
}

void publishKernelStatus(LaunchContext* context, void* streamPtr) {
  if (context == nullptr) return;
  graph::publishVulkanKernelStatus(context->getDeviceID(), streamPtr);
}

}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
