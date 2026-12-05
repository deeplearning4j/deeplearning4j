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

#ifndef LIBND4J_KERNELSPEC_SPIRVFLAVOR_H
#define LIBND4J_KERNELSPEC_SPIRVFLAVOR_H

// The pure-C++ half of the SPIR-V flavor split (kernelspec/SpirvTargetProfile.h
// carries the MLIR-dependent half: the TargetEnvAttr builder). This header has
// NO MLIR dependency so admission-only translation units that register a SIMT
// lane's kernelspec::LaneTableTraits without ever loading an MLIR dialect
// (VulkanLaneMetadata.h's own doc comment: "compiled in every Vulkan build,
// with or without the MLIR compiler... Pure C++: no MLIR or Vulkan API
// dependency") can depend on it safely. Do not add an MLIR include here; put
// MLIR-typed additions in SpirvTargetProfile.h instead.

#include <cstdint>

#include <graph/kernelspec/KernelLaneTables.h>

namespace sd {
namespace kernelspec {

// Which SPIR-V execution/addressing/storage-class family a compiled module
// targets. SHADER: Vulkan's compute-shader flavor. KERNEL: the OpenCL-
// flavored SPIR-V Level Zero's zeModuleCreate(ZE_MODULE_FORMAT_IL_SPIRV)
// consumes. (Full rationale in SpirvTargetProfile.h.)
enum class SpirvFlavor : uint8_t { SHADER = 0, KERNEL = 1 };

// Whether `flavor` needs a real per-argument mlir::spirv::InterfaceVarABIAttr
// (descriptor set/binding/storage class). True only for SHADER --
// spirv::needsInterfaceVarABIAttrs(targetEnv) answers false for
// Capability::Kernel upstream (TargetAndABI.cpp), so a Kernel-flavor kernel
// function needs none: GPUToSPIRVPass's own mapMemorySpace step already
// resolved its buffer storage class to CrossWorkgroup.
inline bool spirvFlavorNeedsInterfaceVarAbi(SpirvFlavor flavor) {
  return flavor == SpirvFlavor::SHADER;
}

// Whether the workgroup size must be a compile-time SPIR-V
// ExecutionMode::LocalSize (SHADER -- a Vulkan dispatch has no per-launch
// group-size call, so the shader's own LocalSize is the only source of
// truth) or is left dynamic for the runtime to set per-launch (KERNEL --
// Level Zero's zeKernelSetGroupSize, already called at commit time in
// LevelZeroReplayHandle::commitPendingCommands). An attach-ABI pass for
// KERNEL still must stamp an EMPTY-workgroup-size EntryPointABI attribute
// (spirv::getEntryPointABIAttr(ctx, /*workgroupSize=*/{})) so the mandatory
// GPUFuncOpConversion lookup succeeds without baking in a fixed size.
inline bool spirvFlavorWorkgroupSizeIsCompileTimeConstant(SpirvFlavor flavor) {
  return flavor == SpirvFlavor::SHADER;
}

// The kernelspec::LaneTableTraits of a SIMT lane registered for `flavor`:
// every SPIR-V SIMT lane (Vulkan today, Level Zero once its lane lands)
// folds in DEVICE_BLOCK order (one workgroup of cooperating invocations per
// row, or one invocation per position), never a whole-tensor value
// (wholeSpace=false), honors a single-product sum/difference contraction the
// way native's own materializedSum boundary does (fmaPolicy =
// CONTRACT_ONE_PRODUCT, KernelTemplates.h's doc), and tiles CONTRACT to
// `maxVectorComponents`. No per-backend copy of this logic: Vulkan's
// vulkanLaneTableTraits() and any Level Zero equivalent both call this one
// function with their own flavor/tile instead of re-deriving the same
// traits.
//
// `maxVectorComponents` -- the widest SPIR-V vector a CONTRACT token may
// fold into one op -- is the caller's own proven value, not derived here.
// SPIR-V's own composite-type rule (mlir/Dialect/SPIRV/IR/SPIRVTypes.cpp,
// CompositeType::isValid) admits vector sizes {2,3,4,8,16} for either client
// API -- 8 and 16 additionally require declaring Capability::Vector16, which
// neither flavor's SpirvTargetProfile declares today. Vulkan passes 4 (its
// proven, unchanged value: the former VulkanLaneMetadata.h
// kVulkanContractVectorWidth literal). A Level Zero caller has no proof yet
// that the vector-dot lowering Vulkan's vulkanTensorContract emits
// (spirv.Dot, through the GPU/Arith/Vector-to-SPIR-V legalization Vulkan's
// pipeline wires) is admitted and verified end-to-end for a Kernel-flavor
// target on this codebase -- type validity alone is necessary, not
// sufficient, for that op's lowering to be wired. Until a KERNEL-flavor
// self-check actually serializes a CONTRACT-bearing module, pass 1 for
// KERNEL (no vectorized CONTRACT; every row folds scalar-at-a-time) rather
// than assuming Vulkan's proven 4 carries over.
// `dataDependentExtents` (G1, lowering-parity audit, default false): whether
// the caller's lane sizes a data-dependent output extent itself (ADR-0144:
// where_np/unique/listdiff-style OP_TRAIT_DYNAMIC_OUTPUT_SIZE slots) --
// LaneTableTraits::dataDependentExtents, read by central admission
// (RowDispatchTemplates.h's admitDispatch). Held at the default false for
// Vulkan today: the grow/launch/shrink mechanism (kernelspec::
// DynamicOutputExtents.h, shared with Triton/OpenVINO) needs a device-side
// count readback this lane does not have wired yet (no approved
// host-blocking wait on the fresh-record, non-cached Vulkan execution path --
// see graph/vulkan/NativeDynamicShapePlan.cpp's VulkanCompactionCountReader).
// Exposed as a parameter rather than hardcoded so a future Level Zero call
// site can opt in independently of Vulkan's own decision, and so flipping it
// for either SPIR-V SIMT lane is a one-argument change at its own call site,
// not an edit to this shared function's body.
LaneTableTraits spirvLaneTableTraits(SpirvFlavor flavor, int64_t maxVectorComponents,
                                     bool dataDependentExtents = false,
                                     bool bindsRangeShapeTable = false);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SPIRVFLAVOR_H
