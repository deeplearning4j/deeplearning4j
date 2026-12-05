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
// The Vulkan MLIR -> SPIR-V lowering (ADR-0191 §3): the one translation unit that maps a row-dispatch carrier's
// MLIR text to SPIR-V words, and the root of the Vulkan lowering-ABI closure (cmake/VulkanLoweringSources.cmake).
// Nothing about caching, pipelines or residency lives here, so editing the artifact layer
// (VulkanPipelineCache, VulkanSpirvDiskCache, KernelArtifactStore) never moves LIBND4J_VULKAN_LOWERING_ABI or
// invalidates a cached shader.
//

#ifndef LIBND4J_VULKAN_SPIRV_LOWERING_H
#define LIBND4J_VULKAN_SPIRV_LOWERING_H

#include <system/common.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

#include <graph/vulkan/VulkanDeviceCaps.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace graph {

/** Serialized SPIR-V and its exact set-zero descriptor bindings. Empty on any lowering failure. */
struct VulkanSpirvModule {
  std::vector<uint32_t> bytecode;
  std::vector<uint32_t> descriptorBindings;
  // The emission-oracle tape of this lowering (kernelspec/RuntimeOracles.h, ADR-0192 section 4): every fact outside
  // the pre-lowering module text the emitter read, encoded. A disk entry of these words records it, and is served
  // only while every recorded answer still holds.
  std::string emissionOracles;

  // Set only when the MLIR pass pipeline itself failed: the failing pass (with its stage for a canonicalizer) and
  // the reason. The artifact layer records the failure and keeps the failing input module.
  bool pipelineFailed = false;
  std::string failedPass;
  std::string failureReason;

  bool empty() const { return bytecode.empty(); }
};

/**
 * Lower `mlirModuleStr` to SPIR-V for a device with `caps` (the hardware features minus what a device-profile
 * override removes). `pushConstantBytes` is the pipeline layout's push-constant range; a kernel's push-constant
 * block must fit in it. A failure other than a pass-pipeline failure is recorded through
 * vulkanRecordCompileFailure before the empty result is returned.
 */
SD_LIB_HIDDEN VulkanSpirvModule vulkanLowerMlirToSpirv(const std::string& mlirModuleStr, uint32_t pushConstantBytes,
                                                       const VulkanDeviceCaps& caps);

/**
 * The calling thread's last Vulkan compile failure: recorders and eager callers surface it in their own error.
 * vulkanRecordCompileFailure formats it and keeps the stderr line for interactive diagnosis.
 */
SD_LIB_HIDDEN std::string& vulkanCompileFailureReason();
SD_LIB_HIDDEN void vulkanRecordCompileFailure(const char* format, ...);

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN
#endif  // LIBND4J_VULKAN_SPIRV_LOWERING_H
