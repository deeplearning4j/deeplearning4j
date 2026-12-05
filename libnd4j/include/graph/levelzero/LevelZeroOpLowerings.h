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

// ADR-0160: the Level Zero KERNEL-flavor SPIR-V producer. Mirrors
// graph/vulkan/VulkanOpLowerings.{h,cpp} exactly: one emission lane
// (kernelspec::SpirvSimtLane<SpirvFlavor::KERNEL>, declared
// graph/kernelspec/SpirvSimtLane.h) plus one admission-only metadata lane
// (kernelspec::SpirvMetadataLane<SpirvFlavor::KERNEL>, declared
// graph/vulkan/VulkanLaneMetadata.h -- stays Vulkan-named per the lead's C3
// scoping, serves both flavors). Both expand the SAME
// SD_VULKAN_EXPR_TRANSLATIONS / SD_VULKAN_TENSOR_TRANSLATIONS macros
// VulkanOpLowerings.cpp expands (VulkanLaneMetadata.h): one KernelSpec-
// derived translation table, never a per-backend op list. No per-op pattern,
// catalog or handler exists here, same as Vulkan's own file.

#ifndef LIBND4J_LEVELZERO_OP_LOWERINGS_H
#define LIBND4J_LEVELZERO_OP_LOWERINGS_H

#include <config.h>
#include <system/common.h>

#if defined(HAVE_LEVELZERO) && HAVE_LEVELZERO

#include <string>

namespace sd {
namespace graph {

// Registers kEngineLevelZero's admission tables (the KERNEL-flavor expansion
// of SD_VULKAN_EXPR_TRANSLATIONS / SD_VULKAN_TENSOR_TRANSLATIONS over
// SpirvMetadataLane<KERNEL>) into the planner-visible registry, once; later
// calls are no-ops. The sole registration of the engine: a build without the
// Level Zero chip (-Dlibnd4j.chip=levelzero / -DSD_LEVEL_ZERO=ON) registers no
// levelzero lane at all.
// Same table construction and registration as graph/vulkan/
// VulkanLaneMetadata.h's ensureVulkanKernelLaneMetadata(); it claims no
// device or compiler.
void ensureLevelZeroKernelLaneMetadata();

}  // namespace graph
}  // namespace sd

#if defined(HAVE_MLIR) && HAVE_MLIR

#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/SpirvFlavor.h>
#include <graph/kernelspec/SpirvSimtLane.h>
#include <cstddef>
#include <memory>
#include <mlir/Pass/Pass.h>

namespace sd {
namespace graph {

// The one Level Zero emission lane and its one KernelLane, the KERNEL-flavor
// analogue of VulkanOpLowerings.cpp's VulkanSimtLane / vulkanKernelLane().
using LevelZeroSimtLane = kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::KERNEL>;

const kernelspec::KernelLane<LevelZeroSimtLane>& levelZeroKernelLane();

// Build the KERNEL-flavor lowering pass using the central dispatch selected
// for this captured stage. The shared SPIR-V row lowering performs all
// expression/tensor emission from KernelSpec-derived tables.
std::unique_ptr<mlir::Pass> createLevelZeroOpLoweringPass(
    const kernelspec::RowDispatch& dispatch, size_t stage);

// The lowering's FP64_SOFT_EXACT legalization (kernelspec::TypeLegalization, ADR-0184) has no pass of its own: for a
// module whose SPIR-V target environment lacks Float64 (a device without hardware binary64) the producer runs the
// SPIR-V pipeline's shared f64 math expansion and exact soft binary64 pass (createVulkanF64MathExpansionPass /
// createVulkanSoftFloat64Pass, graph/vulkan/VulkanOpLowerings.h, over the one algorithm definition
// kernelspec/SoftFloat64.h), so a DOUBLE is computed bit-identically to native and never narrowed.

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLIR

#endif  // HAVE_LEVELZERO

#endif  // LIBND4J_LEVELZERO_OP_LOWERINGS_H
