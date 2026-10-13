/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <execution/DataTransferManager.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/DataBuffer.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <graph/vulkan/VulkanDeviceManager.h>
#include <graph/vulkan/VulkanMemoryPool.h>

#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>

namespace sd {
namespace modelparallel {

namespace {
// The Vulkan device whose memory ptr is, or -1 for host memory: memory the pool does not know, and its pinned host
// allocations, which are host memory even on a device whose only memory type is device-local.
int owningDevice(const void* ptr, graph::VulkanAllocRecord& record) {
  if (!graph::VulkanMemoryPool::getInstance().queryRecord(const_cast<void*>(ptr), record) ||
      record.hostAllocation) {
    return -1;
  }
  return record.deviceId;
}

// Copies bytes from src to dst wherever each one lives, and waits for the copy. Returns the error, or an empty
// string. A copy out of device memory into host memory runs on the source's device; any other copy runs on the
// destination's, reading another device's memory through host memory when there is no direct path.
std::string copyBetween(void* dst, const void* src, size_t bytes) {
  graph::VulkanAllocRecord srcRecord;
  graph::VulkanAllocRecord dstRecord;
  const int srcDevice = owningDevice(src, srcRecord);
  const int dstDevice = owningDevice(dst, dstRecord);
  if (srcDevice < 0 && dstDevice < 0) {
    std::memmove(dst, src, bytes);
    return std::string();
  }

  const int streamDevice = dstDevice >= 0 ? dstDevice : srcDevice;
  auto* stream = graph::VulkanExecutionStream::defaultCopy(streamDevice);
  if (stream == nullptr) {
    return "the copy stream of Vulkan device " + std::to_string(streamDevice) + " is unavailable";
  }
  auto& pool = graph::VulkanMemoryPool::getInstance();
  const auto size = static_cast<VkDeviceSize>(bytes);
  void* source = const_cast<void*>(src);
  bool submitted;
  if (srcDevice < 0) {
    submitted = pool.copyHostToDeviceAsync(dst, src, size, stream);
  } else if (dstDevice < 0) {
    submitted = pool.copyDeviceToHostAsync(dst, source, size, stream);
  } else if (graph::VulkanExecutionStream::canReadDirectly(srcRecord, dstDevice)) {
    submitted = pool.copyDeviceToDeviceAsync(dst, source, size, stream);
  } else {
    submitted = pool.copyDeviceToDeviceThroughHost(dst, source, size, stream);
  }
  if (!submitted) return "submitting the copy failed";
  if (!stream->synchronize()) return "waiting for the copy failed";
  return std::string();
}
}  // namespace

RingBuffer::~RingBuffer() {
  auto& pool = graph::VulkanMemoryPool::getInstance();
  for (void* buffer : _buffers) {
    if (buffer != nullptr && pool.getDeviceId(buffer) >= 0) {
      pool.freeSynchronized(buffer);
    }
  }
}

void RingBuffer::synchronize() {
  DataTransferManager::getInstance().barrier(_deviceIds);
}

bool DataTransferManager::initialize(const ModelParallelConfig& config) {
  std::lock_guard<std::mutex> queueLock(_queueMutex);
  if (_initialized.load()) return true;

  auto& devices = graph::VulkanDeviceManager::getInstance();
  if (!devices.initialize() || devices.deviceCount() <= 0) return false;

  _config = config;
  _shutdownRequested.store(false);

  {
    std::lock_guard<std::mutex> peerLock(_p2pMutex);
    _p2pEnabled.clear();
    _p2pBandwidth.clear();
  }
  if (config.enableP2P) initializeP2PConnections();

  std::vector<void*> newStaging;
  newStaging.reserve(static_cast<size_t>(_maxConcurrentTransfers));
  for (int i = 0; i < _maxConcurrentTransfers; ++i) {
    void* buffer = allocatePinnedMemory(_stagingBufferSize);
    if (buffer == nullptr) {
      auto& pool = graph::VulkanMemoryPool::getInstance();
      for (void* allocated : newStaging) {
        pool.freeSynchronized(allocated);
      }
      return false;
    }
    newStaging.push_back(buffer);
  }

  {
    std::lock_guard<std::mutex> stagingLock(_stagingMutex);
    for (void* buffer : newStaging) {
      _stagingBuffers.emplace_back(buffer, _stagingBufferSize);
      _stagingInUse.push_back(false);
    }
  }
  _initialized.store(true);
  return true;
}

bool DataTransferManager::setupP2PAccess(int device1, int device2) {
  std::string reason;
  const bool supported =
      graph::VulkanExecutionStream::isCrossDeviceCopySupported(
          device1, device2, &reason);
  std::lock_guard<std::mutex> lock(_p2pMutex);
  _p2pEnabled[{device1, device2}] = supported;
  _p2pEnabled[{device2, device1}] = supported;
  return supported;
}

void DataTransferManager::initializeP2PConnections() {
  auto& devices = graph::VulkanDeviceManager::getInstance();
  if (!devices.initialize()) return;

  for (int device = 0; device < devices.deviceCount(); ++device) {
    std::lock_guard<std::mutex> lock(_p2pMutex);
    _p2pEnabled[{device, device}] = true;
  }
  for (int first = 0; first < devices.deviceCount(); ++first) {
    for (int second = first + 1; second < devices.deviceCount(); ++second) {
      setupP2PAccess(first, second);
    }
  }
}

void DataTransferManager::shutdown() {
  _shutdownRequested.store(true);

  // Nothing to wait for: every transfer has finished when its call returns, and pending async
  // NDArray copies belong to the threads that issued them (waitAll).
  {
    std::lock_guard<std::mutex> stagingLock(_stagingMutex);
    auto& pool = graph::VulkanMemoryPool::getInstance();
    for (auto& entry : _stagingBuffers) {
      if (entry.first != nullptr && pool.getDeviceId(entry.first) >= 0) {
        pool.freeSynchronized(entry.first);
      }
    }
    _stagingBuffers.clear();
    _stagingInUse.clear();
  }
  {
    std::lock_guard<std::mutex> peerLock(_p2pMutex);
    _p2pEnabled.clear();
    _p2pBandwidth.clear();
  }
  {
    std::lock_guard<std::mutex> queueLock(_queueMutex);
    _activeTransfers.clear();
    _initialized.store(false);
  }
}

TransferResult DataTransferManager::doSyncTransfer(TransferRequest& request) {
  beginTransfer(request);
  if (request.bytes == 0) return finishTransfer(request, TransferStatus::COMPLETED);
  if (request.srcPtr == nullptr || request.dstPtr == nullptr) {
    return finishTransfer(request, TransferStatus::FAILED,
                          "DataTransferManager: the source or destination pointer is null");
  }
  // A copy issued now would race the replay's writes.
  if (tl_dspReplayActive) {
    return finishTransfer(request, TransferStatus::FAILED,
                          "DataTransferManager: transfers are refused during a DSP replay");
  }

  // Transfers follow their pointers, as CUDA's do; the request's device ids only choose its statistics.
  const std::string error = copyBetween(request.dstPtr, request.srcPtr, request.bytes);
  if (!error.empty()) {
    return finishTransfer(request, TransferStatus::FAILED,
                          "DataTransferManager: copying " + std::to_string(request.bytes) +
                              " bytes from device " + std::to_string(request.srcDevice) +
                              " to device " + std::to_string(request.dstDevice) + " failed: " + error);
  }
  return finishTransfer(request, TransferStatus::COMPLETED);
}

TransferResult DataTransferManager::p2pTransfer(void* srcPtr, void* dstPtr, size_t bytes,
                                                int srcDevice, int dstDevice, bool async) {
  TransferRequest request;
  request.transferId = _nextTransferId.fetch_add(1);
  request.srcPtr = srcPtr;
  request.dstPtr = dstPtr;
  request.bytes = bytes;
  request.srcDevice = srcDevice;
  request.dstDevice = dstDevice;
  request.direction = TransferDirection::DEVICE_TO_DEVICE;
  request.async = async;

  if (srcDevice < 0 || dstDevice < 0) {
    beginTransfer(request);
    return finishTransfer(request, TransferStatus::FAILED,
                          "DataTransferManager: p2pTransfer needs two devices, got " +
                              std::to_string(srcDevice) + " and " + std::to_string(dstDevice));
  }
  return doSyncTransfer(request);
}

void DataTransferManager::synchronizeDevice(int deviceId) {
  if (deviceId < 0) return;
  if (!graph::VulkanExecutionStream::synchronizeDevice(deviceId)) {
    const std::string message =
        "DataTransferManager: synchronizing Vulkan device " + std::to_string(deviceId) + " failed";
    THROW_EXCEPTION(message.c_str());
  }
}

void DataTransferManager::copyArrayStorage(DataBuffer& dst, DataBuffer& src, size_t bytes, LongType dstOffset,
                                           LongType srcOffset, int deviceId, bool async) {
  if (tl_dspReplayActive) throw std::runtime_error("transfers are refused during a DSP replay");

  // copyBufferFrom orders a device-side source through its write event on the source's own stream,
  // which does not order the copy stream of another device, so drain that device first.
  const bool readsSpecial = src.special() != nullptr && (src.primary() == nullptr || !src.isPrimaryActual());
  if (readsSpecial && src.deviceId() >= 0 && src.deviceId() != deviceId &&
      !graph::VulkanExecutionStream::synchronizeDevice(src.deviceId())) {
    throw std::runtime_error("synchronizing the source's Vulkan device " + std::to_string(src.deviceId()) +
                             " failed");
  }

  // A partial copy keeps the rest of dst. When dst only has a host buffer, mark it newer than the
  // device buffer copyBufferFrom allocates, so the untouched bytes are carried over.
  const bool partial = dstOffset != 0 || bytes < dst.getLenInBytes();
  if (partial && dst.special() == nullptr && dst.primary() != nullptr) dst.writePrimary();
  dst.copyBufferFrom(src, bytes, dstOffset, srcOffset);

  if (!async && !graph::VulkanExecutionStream::synchronizeDevice(deviceId)) {
    throw std::runtime_error("synchronizing Vulkan device " + std::to_string(deviceId) + " failed");
  }
}

void* DataTransferManager::allocatePinnedMemory(size_t bytes) {
  if (bytes == 0) return nullptr;

  auto& devices = graph::VulkanDeviceManager::getInstance();
  if (!devices.initialize()) return nullptr;
  const int deviceId = graph::VulkanDeviceManager::currentDeviceId();
  if (deviceId < 0 || deviceId >= devices.deviceCount()) return nullptr;

  return graph::VulkanMemoryPool::getInstance().allocateHostVisible(
      deviceId, static_cast<VkDeviceSize>(bytes));
}

void DataTransferManager::freePinnedMemory(void* ptr) {
  if (ptr == nullptr) return;

  auto& pool = graph::VulkanMemoryPool::getInstance();
  graph::VulkanAllocRecord record;
  if (!pool.queryRecord(ptr, record) || !record.hostAllocation) {
    THROW_EXCEPTION(
        "DataTransferManager: pointer is not a Vulkan pinned host allocation");
  }
  if (!pool.freeSynchronized(ptr)) {
    THROW_EXCEPTION(
        "DataTransferManager: failed to release Vulkan pinned host allocation");
  }
}

void* DataTransferManager::allocateDeviceMemory(int deviceId, size_t bytes) {
  if (bytes == 0) return nullptr;

  auto& devices = graph::VulkanDeviceManager::getInstance();
  if (!devices.initialize() || deviceId < 0 ||
      deviceId >= devices.deviceCount()) {
    return nullptr;
  }
  return graph::VulkanMemoryPool::getInstance().allocate(
      deviceId, static_cast<VkDeviceSize>(bytes));
}

void DataTransferManager::freeDeviceMemory(int deviceId, void* ptr) {
  if (ptr == nullptr) return;

  auto& pool = graph::VulkanMemoryPool::getInstance();
  graph::VulkanAllocRecord record;
  const bool known = pool.queryRecord(ptr, record);
  if (known && record.hostAllocation) {
    THROW_EXCEPTION(
        "DataTransferManager: pointer is a Vulkan pinned host allocation, not device memory");
  }
  if (!known || record.deviceId != deviceId) {
    THROW_EXCEPTION(
        "DataTransferManager: Vulkan allocation/device ownership mismatch");
  }
  if (!pool.freeSynchronized(ptr)) {
    THROW_EXCEPTION(
        "DataTransferManager: failed to release Vulkan device allocation");
  }
}

float DataTransferManager::benchmarkBandwidth(int srcDevice, int dstDevice,
                                              size_t bytes) {
  if (bytes == 0) return 0.0f;

  void* src = srcDevice >= 0 ? allocateDeviceMemory(srcDevice, bytes)
                             : allocatePinnedMemory(bytes);
  void* dst = dstDevice >= 0 ? allocateDeviceMemory(dstDevice, bytes)
                             : allocatePinnedMemory(bytes);
  auto release = [this](void* ptr, int deviceId) {
    if (ptr == nullptr) return;
    if (deviceId >= 0) {
      freeDeviceMemory(deviceId, ptr);
    } else {
      freePinnedMemory(ptr);
    }
  };

  if (src == nullptr || dst == nullptr) {
    release(src, srcDevice);
    release(dst, dstDevice);
    return 0.0f;
  }

  TransferResult warmup =
      transfer(src, dst, bytes, srcDevice, dstDevice, false);
  if (!warmup.success) {
    release(src, srcDevice);
    release(dst, dstDevice);
    return 0.0f;
  }

  constexpr int iterations = 10;
  const auto start = std::chrono::steady_clock::now();
  bool success = true;
  for (int i = 0; i < iterations; ++i) {
    if (!transfer(src, dst, bytes, srcDevice, dstDevice, false).success) {
      success = false;
      break;
    }
  }
  const auto end = std::chrono::steady_clock::now();

  release(src, srcDevice);
  release(dst, dstDevice);
  if (!success) return 0.0f;

  const double milliseconds =
      std::chrono::duration<double, std::milli>(end - start).count();
  const float bandwidth =
      milliseconds > 0.0
          ? static_cast<float>(
                (static_cast<double>(bytes) * iterations / 1.0e9) /
                (milliseconds / 1000.0))
          : 0.0f;
  {
    std::lock_guard<std::mutex> lock(_p2pMutex);
    _p2pBandwidth[{srcDevice, dstDevice}] = bandwidth;
  }
  return bandwidth;
}

}  // namespace modelparallel
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
