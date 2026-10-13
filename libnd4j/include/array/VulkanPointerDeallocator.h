/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef SD_VULKAN_POINTER_DEALLOCATOR_H_
#define SD_VULKAN_POINTER_DEALLOCATOR_H_

#include <array/PointerDeallocator.h>
#include <system/common.h>

#include <cstdint>

namespace sd {

// Releases a VulkanMemoryPool allocation. Constructed with the allocation's
// generation (VulkanMemoryPool::allocationGeneration() of the pointer it will
// release), the release acts on exactly that identity: if the allocation was
// invalidated by vulkanSuspend its tombstone is consumed, and if the address
// now belongs to a different allocation the release is a counted no-op.
class SD_LIB_EXPORT VulkanPointerDeallocator : public PointerDeallocator {
 public:
  VulkanPointerDeallocator() = default;
  explicit VulkanPointerDeallocator(uint64_t generation) : _generation(generation) {}
  ~VulkanPointerDeallocator() override = default;

  void release(void* ptr) override;

  uint64_t generation() const { return _generation; }

 private:
  // 0 = address-only (an allocation whose identity was not recorded).
  uint64_t _generation = 0;
};

}  // namespace sd

#endif  // SD_VULKAN_POINTER_DEALLOCATOR_H_
