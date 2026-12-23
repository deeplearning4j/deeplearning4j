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

// HAVE_MLIR arrives as a command-line definition on MLIR-enabled builds
// (Dependencies.cmake add_compile_definitions), same gate
// KernelExprMlirEmitterCheck.cpp uses; on non-MLIR builds this TU is
// intentionally empty so it adds no unconditioned translation unit to a
// build that never loaded the SPIR-V dialect.
#include <config.h>

#if HAVE_MLIR

#include <graph/kernelspec/SpirvTargetProfile.h>

#include <llvm/ADT/SmallVector.h>

namespace sd {
namespace kernelspec {

mlir::spirv::TargetEnvAttr buildSpirvTargetEnv(mlir::MLIRContext& ctx, const SpirvTargetProfile& profile) {
  llvm::SmallVector<mlir::spirv::Capability, 8> targetCapabilities;
  llvm::SmallVector<mlir::spirv::Extension, 4> targetExtensions;
  mlir::spirv::ClientAPI clientApi;

  if (profile.flavor == SpirvFlavor::SHADER) {
    clientApi = mlir::spirv::ClientAPI::Vulkan;
    targetCapabilities.push_back(mlir::spirv::Capability::Shader);
    if (profile.physicalStorageBufferAddresses) {
      targetCapabilities.push_back(mlir::spirv::Capability::PhysicalStorageBufferAddresses);
      targetExtensions.push_back(mlir::spirv::Extension::SPV_KHR_physical_storage_buffer);
    }
    // StorageBuffer became core SPIR-V in 1.3; a Shader target below that
    // version needs its KHR extension explicitly in the target environment
    // (equivalent to the pre-refactor "caps.apiVersion < VK_API_VERSION_1_1"
    // check: Vulkan 1.0 is exactly the apiVersion tier that resolves to
    // SPIR-V < 1.3).
    if (profile.version < mlir::spirv::Version::V_1_3) {
      targetExtensions.push_back(mlir::spirv::Extension::SPV_KHR_storage_buffer_storage_class);
    }
  } else {
    clientApi = mlir::spirv::ClientAPI::OpenCL;
    targetCapabilities.push_back(mlir::spirv::Capability::Kernel);
    // Physical32/64 addressing (spirv::getAddressingModel) requires the
    // Addresses capability to be declared; Logical addressing (the
    // SHADER-flavor default) does not use this capability at all.
    targetCapabilities.push_back(mlir::spirv::Capability::Addresses);
  }

  if (profile.fp16) {
    targetCapabilities.push_back(mlir::spirv::Capability::Float16);
  }
  // StorageBuffer16BitAccess is a Vulkan/Shader storage-class capability
  // (16-bit element access through the logical StorageBuffer storage
  // class); it has no meaning for KERNEL's physical CrossWorkgroup
  // pointers, where Int16/Float16 alone already cover 16-bit element types.
  if (profile.storage16 && profile.flavor == SpirvFlavor::SHADER) {
    targetCapabilities.push_back(mlir::spirv::Capability::StorageBuffer16BitAccess);
    if (profile.version < mlir::spirv::Version::V_1_3) {
      targetExtensions.push_back(mlir::spirv::Extension::SPV_KHR_16bit_storage);
    }
  }
  if (profile.fp64) {
    targetCapabilities.push_back(mlir::spirv::Capability::Float64);
  }
  if (profile.denormPreserveMask != 0) {
    targetCapabilities.push_back(mlir::spirv::Capability::DenormPreserve);
  }
  if (profile.signedZeroInfNanPreserveMask != 0) {
    targetCapabilities.push_back(mlir::spirv::Capability::SignedZeroInfNanPreserve);
  }
  if ((profile.denormPreserveMask | profile.signedZeroInfNanPreserveMask) != 0 &&
      profile.version < mlir::spirv::Version::V_1_4) {
    targetExtensions.push_back(mlir::spirv::Extension::SPV_KHR_float_controls);
  }
  if (profile.int64) {
    targetCapabilities.push_back(mlir::spirv::Capability::Int64);
  }
  if (profile.int8) {
    targetCapabilities.push_back(mlir::spirv::Capability::Int8);
  }
  // Without Int16, SPIR-V conversion widens i16 scalars to i32 while a
  // 16-bit storage buffer keeps i16 elements, so i16 loads and stores fail
  // to legalize (same reasoning as the pre-refactor Vulkan-only comment).
  if (profile.int16) {
    targetCapabilities.push_back(mlir::spirv::Capability::Int16);
  }
  if (profile.subgroupShuffle && profile.flavor == SpirvFlavor::SHADER &&
      profile.version >= mlir::spirv::Version::V_1_3) {
    targetCapabilities.push_back(mlir::spirv::Capability::GroupNonUniform);
    targetCapabilities.push_back(mlir::spirv::Capability::GroupNonUniformShuffle);
  }

  auto targetTriple =
      mlir::spirv::VerCapExtAttr::get(profile.version, targetCapabilities, targetExtensions, &ctx);
  auto limits = mlir::spirv::getDefaultResourceLimits(&ctx);
  if (profile.subgroupSize > 0 && static_cast<int>(profile.subgroupSize) != limits.getSubgroupSize()) {
    limits = mlir::spirv::ResourceLimitsAttr::get(
        &ctx, limits.getMaxComputeSharedMemorySize(), limits.getMaxComputeWorkgroupInvocations(),
        limits.getMaxComputeWorkgroupSize(), static_cast<int>(profile.subgroupSize), limits.getMinSubgroupSize(),
        limits.getMaxSubgroupSize(), limits.getCooperativeMatrixPropertiesKhr(),
        limits.getCooperativeMatrixPropertiesNv());
  }
  return mlir::spirv::TargetEnvAttr::get(targetTriple, limits, clientApi);
}

// spirvLaneTableTraits() lives in SpirvFlavor.cpp (pure C++, no MLIR
// dependency) -- not here, since it's registered by translation units that
// never load MLIR (VulkanLaneMetadata.h's own doc comment).

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_MLIR
