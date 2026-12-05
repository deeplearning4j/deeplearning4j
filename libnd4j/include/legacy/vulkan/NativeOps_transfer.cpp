/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

/**
 * Vulkan primitives behind the DataTransferManager test hooks (legacy/NativeOpsTransferHooks.h): raw copies
 * and allocations straight from the VulkanMemoryPool, device synchronization through VulkanExecutionStream, and
 * the pool's record of a pointer. Vulkan has no CUDA-style stream capture and no sticky runtime error.
 */

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <execution/vulkan/VulkanExecutionStream.h>
#include <graph/vulkan/VulkanDeviceManager.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <legacy/NativeOpsTransferHooks.h>
#include <system/common.h>

#include <cstring>
#include <string>

namespace sd {
namespace transferhooks {

namespace {

void fail(const std::string& message) { THROW_EXCEPTION(message.c_str()); }

int deviceOrCurrent(int device) { return device < 0 ? graph::VulkanDeviceManager::currentDeviceId() : device; }

}  // namespace

// The pool's checked synchronous copies, on the copy stream of the device that owns the allocation (the
// destination's for a device-to-device copy). A pointer the pool does not know, and the pool's pinned host
// allocations, are host memory.
void rawCopy(int device, void* dst, const void* src, size_t bytes) {
  if (bytes == 0) return;
  if (dst == nullptr || src == nullptr) fail("dtmTransfer: the raw copy got a null pointer");
  auto& pool = graph::VulkanMemoryPool::getInstance();
  auto* source = const_cast<void*>(src);
  auto isDeviceMemory = [&pool](void* pointer) {
    graph::VulkanAllocRecord record;
    return pool.queryRecord(pointer, record) && !record.hostAllocation;
  };
  const bool dstOnDevice = isDeviceMemory(dst);
  const bool srcOnDevice = isDeviceMemory(source);
  const auto size = static_cast<VkDeviceSize>(bytes);
  bool copied = true;
  if (dstOnDevice && srcOnDevice) {
    copied = pool.copyDeviceToDevice(dst, source, size);
  } else if (dstOnDevice) {
    copied = pool.copyHostToDevice(dst, src, size);
  } else if (srcOnDevice) {
    copied = pool.copyDeviceToHost(dst, source, size);
  } else {
    std::memmove(dst, src, bytes);
  }
  if (!copied) fail("dtmTransfer: the raw Vulkan copy of " + std::to_string(bytes) + " bytes failed");
}

void runInStreamCapture(const char* hook, const std::function<void()>& body) {
  fail(std::string(hook) + ": scope 1 is a CUDA stream capture, which the Vulkan backend does not have");
}

void poolCaptureHold(int device, int action, double* result) {
  fail("dtmControl: operation 23 holds a CUDA stream capture open, which the Vulkan backend does not have");
}

int takeRuntimeError() { return 0; }

// Pinned host allocations are host memory, even on a device whose only memory type is device-local. Every other
// pool allocation is device memory, host-visible or not.
void pointerAttributes(const void* pointer, int* type, int* device) {
  graph::VulkanAllocRecord record;
  if (!graph::VulkanMemoryPool::getInstance().queryRecord(const_cast<void*>(pointer), record)) {
    *type = 0;
    *device = -1;
    return;
  }
  *type = record.hostAllocation ? 1 : 2;
  *device = record.deviceId;
}

void synchronizeDevice(int device) {
  const int target = deviceOrCurrent(device);
  if (!graph::VulkanExecutionStream::synchronizeDevice(target)) {
    fail("dtmControl: synchronizing Vulkan device " + std::to_string(target) + " failed");
  }
}

int currentRuntimeDevice() { return graph::VulkanDeviceManager::currentDeviceId(); }

void* rawAllocate(int device, size_t bytes) {
  if (bytes == 0) return nullptr;
  const int target = deviceOrCurrent(device);
  auto& devices = graph::VulkanDeviceManager::getInstance();
  if (!devices.initialize() || target < 0 || target >= devices.deviceCount()) {
    fail("dtmAllocate: Vulkan device " + std::to_string(target) + " does not exist");
  }
  void* pointer = graph::VulkanMemoryPool::getInstance().allocate(target, static_cast<VkDeviceSize>(bytes));
  if (pointer == nullptr) {
    fail("dtmAllocate: allocating " + std::to_string(bytes) + " bytes on Vulkan device " + std::to_string(target) +
         " failed");
  }
  return pointer;
}

void rawRelease(int device, void* pointer) {
  if (pointer == nullptr) return;
  auto& pool = graph::VulkanMemoryPool::getInstance();
  graph::VulkanAllocRecord record;
  if (!pool.queryRecord(pointer, record)) fail("dtmRelease: the pointer is not a Vulkan pool allocation");
  if (record.hostAllocation) fail("dtmRelease: the pointer is a Vulkan pinned host allocation, not device memory");
  const int target = deviceOrCurrent(device);
  if (record.deviceId != target) {
    fail("dtmRelease: the allocation belongs to Vulkan device " + std::to_string(record.deviceId) + ", not " +
         std::to_string(target));
  }
  if (!pool.free(pointer)) fail("dtmRelease: releasing the Vulkan allocation failed");
}

}  // namespace transferhooks
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
