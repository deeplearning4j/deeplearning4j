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

#ifndef LIBND4J_WEBGPU_SPIRV_LOWERING_H
#define LIBND4J_WEBGPU_SPIRV_LOWERING_H

#include <system/common.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace graph {

/**
 * Target capability profile for WebGPU SPIR-V lowering.
 *
 * WebGPU core guarantees:
 *   - 32-bit floats and 32-bit ints (no f64, no i64, no i8/i16 storage buffers, no bf16)
 *   - Logical addressing only (no PhysicalStorageBufferAddresses)
 *   - Uniform + StorageBuffer bindings only (no PushConstant storage class)
 *   - No SPV_KHR_float_controls / DenormPreserve execution mode
 *   - maxStorageBuffersPerShaderStage >= 8
 *   - maxStorageBufferBindingSize >= 128 MiB
 *
 * Optional WebGPU features:
 *   - shaderF16: WebGPU `shader-f16` feature (native f16 storage + arithmetic)
 *   - subgroups: WebGPU `subgroups` feature (subgroup shuffle collectives)
 */
struct WebGpuDeviceCaps {
  bool shaderF16 = false;
  bool subgroups = false;
  uint32_t subgroupSize = 32;
  uint32_t maxStorageBuffersPerShaderStage = 8;
  uint32_t maxStorageBufferBindingSize = 128u * 1024u * 1024u;
  uint32_t minStorageBufferOffsetAlignment = 256u;
  uint32_t maxComputeWorkgroupSizeX = 256u;
  uint32_t maxComputeInvocationsPerWorkgroup = 256u;
  uint32_t maxComputeWorkgroupsPerDimension = 65535u;
};

enum class WebGpuBindingKind : uint8_t {
  STORAGE_READ_ONLY = 0,
  STORAGE_READ_WRITE = 1,
  UNIFORM = 2,
};

struct WebGpuShaderBinding {
  uint32_t binding = 0;
  WebGpuBindingKind kind = WebGpuBindingKind::STORAGE_READ_WRITE;
};

/**
 * Result of lowering a KernelSpec RowDispatch MLIR carrier to WebGPU-legal SPIR-V 1.3.
 * Ready for translation to WGSL via Naga/Tint (sdx-web compile-spirv) or direct validation.
 */
struct WebGpuSpirvModule {
  std::vector<uint32_t> bytecode;
  std::string entryPoint;
  uint32_t workgroupSize[3] = {1, 1, 1};
  std::vector<WebGpuShaderBinding> bindings;
  std::string emissionOracles;

  bool pipelineFailed = false;
  std::string failedPass;
  std::string failureReason;

  bool empty() const { return bytecode.empty(); }
};

/**
 * Lower a KernelSpec RowDispatch MLIR module (`mlirModuleStr`) to WebGPU-legal SPIR-V 1.3.
 *
 * Reuses the shared KernelSpec SPIR-V legalization stack (soft binary64, wide-int 64->2x32,
 * narrow-int promotion + packed 8/16-bit storage, bf16/f16 software lowering, software subnormal
 * legalization, rank-0 view offset fix, GPU kernel outlining), replaces Vulkan push constants with
 * Uniform bindings, applies MLIR's WebGPU extended-multiplication expansion (preserving exact
 * NaN/Inf bit semantics), and verifies WebGPU binding-count and storage-class invariants.
 */
SD_LIB_EXPORT WebGpuSpirvModule webGpuLowerMlirToSpirv(const std::string& mlirModuleStr,
                                                       const WebGpuDeviceCaps& caps);

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_WEBGPU_SPIRV_LOWERING_H
