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

#ifndef LIBND4J_KERNELSPEC_SPIRVTARGETPROFILE_H
#define LIBND4J_KERNELSPEC_SPIRVTARGETPROFILE_H

// Shared SPIR-V target-flavor selection. The ONE place that decides SPIR-V
// execution model (Shader vs Kernel), addressing model, buffer storage class
// and numeric capabilities for every MLIR-to-SPIR-V compiled backend.
//
// Vulkan is the SHADER flavor: GLCompute execution model, Logical or
// PhysicalStorageBuffer64 addressing, StorageBuffer/PushConstant storage
// classes, ClientAPI::Vulkan (VulkanPipelineCache.cpp's
// mlirToSpirvFromCaps). Intel Level Zero is the KERNEL flavor: Kernel
// execution model, Physical32/64 addressing, CrossWorkgroup storage class,
// ClientAPI::OpenCL (zeModuleCreate(ZE_MODULE_FORMAT_IL_SPIRV) consumes
// exactly this).
//
// Both flavors reuse the SAME upstream MLIR passes unmodified:
// mlir::createConvertGPUToSPIRVPass(/*mapMemorySpace=*/true) and
// mlir::spirv::createSPIRVLowerABIAttributesPass() are already
// flavor-generic -- they key off the TargetEnvAttr's declared
// Capability::Shader vs Capability::Kernel (mlir::spirv::getExecutionModel /
// getAddressingModel, mlir/Dialect/SPIRV/IR/TargetAndABI.cpp) and the
// mapMemorySpace flag resolves buffer storage class to StorageBuffer
// (Vulkan) or CrossWorkgroup (OpenCL) accordingly
// (GPUToSPIRVPass.cpp's mapMemorySpaceToVulkanStorageClass /
// mapMemorySpaceToOpenCLStorageClass). This header is the ONLY place that
// decides which of those two environments a compile targets; nothing here
// duplicates the conversion passes themselves.
//
// Include only from translation units already compiled against MLIR
// (HAVE_MLIR), same contract as KernelExprMlirEmitter.h.

#include <cstdint>

#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/SpirvFlavor.h>

#include <mlir/Dialect/SPIRV/IR/SPIRVDialect.h>
#include <mlir/Dialect/SPIRV/IR/TargetAndABI.h>
#include <mlir/IR/MLIRContext.h>

namespace sd {
namespace kernelspec {

// SpirvFlavor itself, spirvFlavorNeedsInterfaceVarAbi() and
// spirvFlavorWorkgroupSizeIsCompileTimeConstant() live in the pure-C++
// SpirvFlavor.h (no MLIR dependency), not here: VulkanLaneMetadata.h
// registers kernelspec::LaneTableTraits in every Vulkan build, with or
// without the MLIR compiler ("Pure C++: no MLIR or Vulkan API dependency" --
// its own doc comment), so anything it needs to depend on must not drag in
// an MLIR include. This header carries only the MLIR-typed half: the
// TargetEnvAttr builder below, which no non-MLIR translation unit calls.

// Per-operation-family bitmask of empirically proven raw-hardware subnormal
// preservation (matches VulkanDeviceCaps::hardwareDenormPreserveOps).
constexpr uint32_t kSpirvHwDenormF32BasicArith = 1u << 0;  // f32 add/sub/mul/div
constexpr uint32_t kSpirvHwDenormF32Cmp        = 1u << 1;  // f32 cmpf
constexpr uint32_t kSpirvHwDenormF32Fma        = 1u << 2;  // f32 fma
constexpr uint32_t kSpirvHwDenormF32Sqrt       = 1u << 3;  // f32 sqrt/rsqrt
constexpr uint32_t kSpirvHwDenormF32MinMax     = 1u << 4;  // f32 min/max
constexpr uint32_t kSpirvHwDenormF32Round      = 1u << 5;  // f32 floor/ceil/trunc/round
constexpr uint32_t kSpirvHwDenormF16F32Conv    = 1u << 6;  // f16 <-> f32 extf/truncf
constexpr uint32_t kSpirvHwDenormF32AllArith   = 0x003Fu;
constexpr uint32_t kSpirvHwDenormF64BasicArith = 1u << 8;  // f64 add/sub/mul/div
constexpr uint32_t kSpirvHwDenormF64Cmp        = 1u << 9;  // f64 cmpf
constexpr uint32_t kSpirvHwDenormF64Fma        = 1u << 10; // f64 fma
constexpr uint32_t kSpirvHwDenormF64Sqrt       = 1u << 11; // f64 sqrt/rsqrt
constexpr uint32_t kSpirvHwDenormF64MinMax     = 1u << 12; // f64 min/max
constexpr uint32_t kSpirvHwDenormF64Round      = 1u << 13; // f64 floor/ceil/trunc/round
constexpr uint32_t kSpirvHwDenormF32F64Conv    = 1u << 14; // f32 <-> f64 extf/truncf
constexpr uint32_t kSpirvHwDenormF64AllArith   = 0x3F00u;

// Flavor-independent + flavor-specific device facts buildSpirvTargetEnv()
// turns into a mlir::spirv::TargetEnvAttr. Every field here is a numeric
// device capability (or an addressing/interface choice that depends only on
// such a capability) -- never a backend name -- so a Level Zero profile and
// a Vulkan profile answer the same questions about the same device facts
// (DeviceProfile.h's DeviceCapability enum / VulkanDeviceCaps) through the
// identical builder.
struct SpirvTargetProfile {
  SpirvFlavor flavor = SpirvFlavor::SHADER;

  // The target SPIR-V version, already resolved by the caller (Vulkan:
  // VkPhysicalDeviceProperties.apiVersion tiers into SPIR-V 1.0/1.3/1.5;
  // Level Zero: the module's own stated IL target). Kept as a pre-resolved
  // version rather than a raw API version so this function never depends on
  // a Vulkan-only macro (VK_API_VERSION_*).
  mlir::spirv::Version version = mlir::spirv::Version::V_1_0;

  // Numeric capabilities, named exactly like DeviceProfile's fields so a
  // caller can populate this profile directly from one (VulkanDeviceCaps
  // and a future LevelZeroDeviceCaps both reduce to these same bits).
  bool fp16 = false;
  bool fp64 = false;
  bool int8 = false;
  bool int16 = false;
  bool int64 = false;
  // SHADER only: 16-bit STORAGE access under Vulkan's logical StorageBuffer
  // storage class (Capability::StorageBuffer16BitAccess). KERNEL's physical
  // CrossWorkgroup pointers need no separate storage-access capability for
  // 16-bit element types -- Capability::Int16/Float16 alone already cover
  // the type; this bit is ignored for KERNEL.
  bool storage16 = false;
  // SHADER only (SPIR-V 1.3+): Vulkan VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT
  // in compute stage, enabling OpGroupNonUniformShuffle / OpGroupNonUniformShuffleXor for subgroup
  // halving reductions and broadcasts without workgroup shared memory or barriers.
  bool subgroupShuffle = false;
  // Physical subgroup size (0 = keep MLIR's default 32). Propagated into
  // spirv::ResourceLimitsAttr::subgroup_size so GPUToSPIRV's GPUShuffleConversion
  // (which requires shuffle width == target subgroup_size) lowers 16-lane (Mali/V3D)
  // and 64-lane (Adreno/AMD) shuffles instead of rejecting them against default 32.
  uint32_t subgroupSize = 0;
  uint8_t denormPreserveMask = 0;            // bits 0/1/2 = 16/32/64-bit driver-declared DenormPreserve
  uint8_t hardwareDenormPreserveMask = 0;    // bits 0/1/2 = 16/32/64-bit hardware-probed denorm preservation
  uint32_t hardwareDenormPreserveOps = 0;    // kSpirvHwDenorm* fine-grained hardware-probed op preservation
  uint8_t signedZeroInfNanPreserveMask = 0;  // bits 0/1/2 = 16/32/64-bit preserve-inf/nan

  // SHADER only: the module addresses buffers through one physical 64-bit
  // pointer (nd4j.buffer_device_address) instead of bound StorageBuffer
  // descriptors (VulkanPipelineCache::withBufferAddresses). KERNEL ignores
  // this field -- Kernel-flavor buffer pointers are always
  // CrossWorkgroup/Physical, chosen by GPUToSPIRVPass's own memory-space
  // map, never a profile decision.
  bool physicalStorageBufferAddresses = false;

  // KERNEL only: Physical64 vs Physical32 addressing
  // (spirv::getAddressingModel, TargetAndABI.cpp). True for every real
  // Level Zero device this codebase targets; SHADER ignores this field.
  bool use64BitKernelAddress = true;

  // Deliberately NOT here: the CONTRACT vector-tiling width
  // (kernelspec::LaneTableTraits::contractTile) is an admission-time lane
  // fact, not a TargetEnvAttr capability -- it never changes the
  // capability/extension list buildSpirvTargetEnv() emits. It is carried as
  // a plain int64_t into spirvLaneTableTraits() (SpirvFlavor.h) instead, so
  // that pure-C++, no-MLIR registration path never needs to construct one of
  // these MLIR-typed profiles. See spirvLaneTableTraits()'s doc comment for
  // the exact SPIR-V vector-size rule and why KERNEL defaults to 1.
};

// Builds the mlir::spirv::TargetEnvAttr for `profile`: SPIR-V version,
// capability list (always Shader or Kernel first, per flavor), extension
// list, and ClientAPI (Vulkan or OpenCL).
//
// Factored out of VulkanPipelineCache::mlirToSpirvFromCaps's former inline
// construction (VulkanPipelineCache.cpp, "Describe the exact contract
// enabled on this logical device" section) so Vulkan and Level Zero share
// one definition. Called with flavor=SHADER and the same caps.* inputs in
// the same order, this returns a capability/extension list identical to the
// pre-refactor code (same version precondition folded into `profile.version`
// by the caller, same push order).
mlir::spirv::TargetEnvAttr buildSpirvTargetEnv(mlir::MLIRContext& ctx, const SpirvTargetProfile& profile);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SPIRVTARGETPROFILE_H
