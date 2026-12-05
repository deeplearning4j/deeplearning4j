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

#ifndef LIBND4J_VULKAN_DEVICE_CAPS_H
#define LIBND4J_VULKAN_DEVICE_CAPS_H

// The Vulkan device capability record and the pure capability predicates over it: what the SPIR-V lowering
// (VulkanSpirvLowering.cpp), the pipeline cache key and admission read, with no device-context, pool or driver
// state. VulkanDeviceContext.h includes it; a lowering-side consumer includes this header alone.

#include <system/common.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>

namespace sd {
namespace graph {

// ---------------------------------------------------------------------------
// Device capability flags queried once at context creation time.
// ---------------------------------------------------------------------------
struct VulkanDeviceCaps {
  bool fp16           = false;  // shaderFloat16 enabled on the logical device
  bool fp64           = false;  // shaderFloat64 enabled on the logical device
  // VK_KHR_shader_float_controls (core 1.2): bits 0/1/2 are 16/32/64.
  // Arithmetic feature bits alone do not promise IEEE denorm/signed-zero modes.
  uint8_t denormPreserveMask = 0;
  // Bits 0/1/2 (16/32/64) empirically proven preserved by raw hardware execution
  // via a 1-thread compute shader probe at VulkanDeviceContext init (never used
  // to emit unsupported SPIR-V OpExecutionMode DenormPreserve declarations).
  uint8_t hardwareDenormPreserveMask = 0;
  // Fine-grained per-operation-family bitmask of empirically proven raw-hardware
  // subnormal preservation (same bit layout as kernelspec::kSpirvHwDenorm*):
  //   F32: 0x0001 basic arith (+,-,*,/), 0x0002 cmp, 0x0004 fma, 0x0008 sqrt/rsqrt,
  //        0x0010 min/max, 0x0020 round/floor/ceil/trunc, 0x0040 f16<->f32 conv
  //   F64: 0x0100 basic arith (+,-,*,/), 0x0200 cmp, 0x0400 fma, 0x0800 sqrt/rsqrt,
  //        0x1000 min/max, 0x2000 round/floor/ceil/trunc, 0x4000 f32<->f64 conv
  uint32_t hardwareDenormPreserveOps = 0;
  uint8_t signedZeroInfNanPreserveMask = 0;
  bool int64          = false;  // shaderInt64 enabled on the logical device
  bool bufferDeviceAddress = false;  // enabled feature and resolved core/KHR entry point
  bool int8           = false;  // shaderInt8 enabled on the logical device
  bool int16          = false;  // shaderInt16 enabled on the logical device
  bool storage16      = false;  // storageBuffer16BitAccess enabled on the logical device
  bool storage8       = false;  // storageBuffer8BitAccess enabled on the logical device
  bool int8Dot        = false;  // shaderIntegerDotProduct enabled on the logical device (1.3 / KHR)
  bool timelineSem    = false;  // VK_KHR_timeline_semaphore or Vulkan 1.2 core
  bool memoryBudget   = false;  // VK_EXT_memory_budget
  bool extMemHost     = false;  // VK_EXT_external_memory_host (zero-copy staging)
  bool externalMemoryFd = false;  // VK_KHR_external_memory_fd enabled and usable
  bool externalSemaphoreFd = false;  // VK_KHR_external_semaphore_fd enabled and usable
  bool externalMemoryDedicatedOnly = false;  // exported buffers require dedicated allocation
  uint32_t subgroupSize = 0;    // physical subgroup size
  // VkPhysicalDeviceSubgroupProperties.supportedOperations / supportedStages
  // (VkSubgroupFeatureFlags / VkShaderStageFlags), from the same query. 0 when
  // the device is Vulkan 1.0 or the query was not made.
  uint32_t subgroupSupportedOperations = 0;
  uint32_t subgroupSupportedStages = 0;
  uint32_t apiVersion = 0;      // negotiated API version (VK_API_VERSION_*)
  uint32_t computeQueueFamily  = UINT32_MAX;
  uint32_t transferQueueFamily = UINT32_MAX;  // dedicated transfer queue, or UINT32_MAX
  // VkPhysicalDeviceLimits.maxComputeWorkGroupCount[0..2], copied verbatim from the
  // same VkPhysicalDeviceProperties2 query already used for subgroup size. Used to
  // admission-reject dispatch geometry that would exceed the device's compute grid
  // (e.g. a single-dispatch row sweep over an oversized vocabulary) instead of
  // silently truncating or wrapping it. 0 means "not yet queried".
  uint32_t maxComputeWorkGroupCount[3] = {0, 0, 0};
  // VkPhysicalDeviceLimits workgroup bounds (CUDA maxThreadsPerBlock /
  // sharedMemPerBlock analogs) from the same query. 0 means "not yet queried".
  uint32_t maxComputeWorkGroupInvocations = 0;
  uint32_t maxComputeWorkGroupSizeX = 0;
  uint32_t maxComputeSharedMemorySize = 0;
  // VkPhysicalDeviceLimits storage-buffer descriptor bounds from the same
  // query. Every recorded kernel operand (input, output, and any
  // recorder-owned scratch) is one STORAGE_BUFFER binding of the compute
  // stage, so these bound how many operands ONE dispatch may bind. 0 means
  // "not yet queried". Read through vulkanMaxStorageBuffersPerDispatch().
  uint32_t maxPerStageDescriptorStorageBuffers = 0;
  uint32_t maxDescriptorSetStorageBuffers = 0;
  // VkPhysicalDeviceLimits.maxStorageBufferRange: the largest `range` one
  // STORAGE_BUFFER descriptor may bind (a uint32_t limit -- Vulkan has no
  // 64-bit storage-buffer range; the spec minimum is 2^27 bytes). A binding
  // wider than this is undefined behaviour, so every recorded binding is
  // admission-checked against it (vulkanStorageBindingFits) and an operand
  // that does not fit is bound as a window. 0 means "not yet queried".
  uint32_t maxStorageBufferRange = 0;
  // VkPhysicalDeviceLimits.minStorageBufferOffsetAlignment: a STORAGE_BUFFER
  // descriptor's `offset` must be a multiple of it (windowed bindings).
  uint64_t minStorageBufferOffsetAlignment = 0;
  // VkPhysicalDeviceMaintenance4Properties.maxBufferSize (Vulkan 1.3 core or
  // VK_KHR_maintenance4): the largest VkBuffer the device creates. 0 means
  // the device does not report it (pre-1.3 without maintenance4).
  uint64_t maxBufferSize = 0;
  // VkPhysicalDeviceLimits.maxPushConstantsSize (bytes).
  uint32_t maxPushConstantsSize = 0;
  // Unified memory architecture: device-local memory the host can map
  // directly. Classified once per device context by vulkanDeviceIsUma().
  bool uma = false;
  // VK_KHR_portability_subset was advertised and enabled on the logical
  // device (a non-conformant implementation -- MoltenVK on Apple Silicon is
  // the one in practice). The spec requires enabling it whenever the ICD
  // advertises it (VUID-VkDeviceCreateInfo-pProperties-04451), so this is set
  // unconditionally from that advertisement, never inferred from the vendor.
  // Every portability-subset restriction is graphics/sampler/tessellation
  // state (constantAlphaColorBlendFactors, events, image view reinterpret /
  // swizzle, multisample array images, mutable comparison samplers, point
  // polygon mode, sampler mip LOD bias, separate stencil mask ref, sample-
  // rate shading, tessellation iso-lines / point mode, triangle fans, vertex
  // attribute access beyond stride) that the compute-only kernel lane (no
  // VkImage, VkSampler, VkEvent or graphics pipeline anywhere in this
  // backend) never exercises, so no additional admission gate reads this
  // flag today; it exists so a future graphics/sampler path cannot silently
  // assume full portability-subset conformance.
  bool portabilitySubset = false;
};

/**
 * Storage-buffer bindings one compute dispatch may carry on this device: the
 * smaller of the per-stage and per-set limits (a recorded kernel uses one
 * descriptor set holding only compute-stage storage buffers). 0 when the
 * limits were not queried.
 */
inline uint32_t vulkanMaxStorageBuffersPerDispatch(const VulkanDeviceCaps& caps) {
  const uint32_t perStage = caps.maxPerStageDescriptorStorageBuffers;
  const uint32_t perSet = caps.maxDescriptorSetStorageBuffers;
  if (perStage == 0) return perSet;
  if (perSet == 0) return perStage;
  return perStage < perSet ? perStage : perSet;
}

/**
 * Whether a shader on this device reads and writes 16-bit values in a storage buffer directly (SPIR-V
 * StorageBuffer16BitAccess): the feature bit AND a 16-bit type to load the value into -- shaderInt16 for the raw i16
 * carriers (BFLOAT16 / INT16 / UINT16, and HALF's UINT16 code when it has no native storage), shaderFloat16 for native
 * f16. The feature bit alone is no usable access (the SPIR-V declares the capability but cannot name the 16-bit type),
 * so such a device packs 16-bit storage two to a 32-bit word exactly as a device without the feature does. One
 * predicate for the DeviceProfile's STORAGE16 capability and the SPIR-V target, so admission and the lowering agree.
 */
inline bool vulkanUsable16BitStorage(const VulkanDeviceCaps& caps) { return caps.storage16 && (caps.int16 || caps.fp16); }

/**
 * Whether the device holds HALF natively: a shader can name an f16 and read / write it in a storage buffer
 * (shaderFloat16 AND storageBuffer16BitAccess). It is the fact the DeviceProfile's storage list carries for HALF and
 * the one gate of the f16 software lowering (TypeLegalization::FP16_WIDEN_NARROW): where it holds, no f16 is
 * legalized and the kernels are the native ones; where it does not, VulkanPipelineCache lowers every f16 value of the
 * module to its UINT16 code before SPIR-V sees it.
 */
inline bool vulkanNativeHalfStorage(const VulkanDeviceCaps& caps) { return caps.fp16 && caps.storage16; }

/**
 * True when the physical device has a single memory system shared with the
 * host, so a HOST_VISIBLE|DEVICE_LOCAL memory type is ordinary device memory
 * and a workspace there needs no staging (integrated/mobile GPUs, CPU devices).
 * A discrete GPU is never UMA, even though it exposes HOST_VISIBLE|DEVICE_LOCAL
 * through its PCIe BAR window (256 MiB, or all of VRAM with Resizable BAR).
 * That window is a small separate heap on non-ReBAR boards, and host access to
 * it crosses PCIe either way.
 */
inline bool vulkanDeviceIsUma(VkPhysicalDeviceType deviceType,
                              const VkPhysicalDeviceMemoryProperties& memProps) {
  if (deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return false;
  const VkMemoryPropertyFlags umaFlags =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
    if ((memProps.memoryTypes[i].propertyFlags & umaFlags) == umaFlags) return true;
  }
  return false;
}

/**
 * CUDA-style block size for a multi-invocation Vulkan kernel: the largest
 * power of two <= preferred that the device admits as a 1-D workgroup
 * (maxComputeWorkGroupInvocations and maxComputeWorkGroupSize[0]) and whose
 * workgroup scratch of bytesPerInvocation fits maxComputeSharedMemorySize.
 * Mirrors the CUDA launch-dims policy (LaunchDims.cu clamps the named block
 * size to the device) instead of hardcoding one device's number. Returns 1
 * only when the limits are unknown. The chosen size is part of the emitted
 * MLIR (nd4j.workgroup_size), so it is part of the pipeline-cache key.
 */
inline int64_t vulkanWorkgroupSize(const VulkanDeviceCaps& caps,
                                   int64_t preferred = 256,
                                   int64_t bytesPerInvocation = 0) {
  int64_t limit = static_cast<int64_t>(caps.maxComputeWorkGroupInvocations);
  if (caps.maxComputeWorkGroupSizeX != 0) {
    limit = std::min<int64_t>(limit, caps.maxComputeWorkGroupSizeX);
  }
  if (bytesPerInvocation > 0 && caps.maxComputeSharedMemorySize != 0) {
    limit = std::min<int64_t>(
        limit, static_cast<int64_t>(caps.maxComputeSharedMemorySize) /
                   bytesPerInvocation);
  }
  if (limit <= 0) return 1;
  int64_t size = 1;
  while (size * 2 <= preferred && size * 2 <= limit) size *= 2;
  return size;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN
#endif  // LIBND4J_VULKAN_DEVICE_CAPS_H
