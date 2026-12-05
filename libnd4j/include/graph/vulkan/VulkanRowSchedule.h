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
 *  SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// The launch geometry of one RowDispatch stage (kernelspec::KernelStage),
// shared by the Vulkan segment recorder (the vkCmdDispatch group count) and
// VulkanSimtLane::beginKernel (the gpu.launch it opens), so both sides
// compute the identical plan from this header and the MLIR gpu.launch grid
// (which kernel outlining folds into gpu.grid_dim) always equals the
// vkCmdDispatch group count.
//
// A thin Vulkan-named wrapper over the shared kernelspec::stageSchedule
// (StageSchedule.h): this file now carries only Vulkan's own
// kernelspec::ScheduleLimits constants, never its own copy of the packing/
// grid-stride math (concept-review finding: the same schedule concept was
// implemented twice, once here with grid-stride and once in Triton with a
// hard rejection instead -- StageSchedule.h is the one shared computation
// now; see ADR-0141).
//
// A stage folding each row across stage.lanes cooperating invocations runs
// one workgroup of exactly stage.lanes invocations per row
// (vulkanOrderedRowSchedule). A positions stage (stage.lanes == 0) runs one
// invocation per position, packed into workgroups of the preferred size
// capped at the device's maxComputeWorkGroupInvocations (vulkanRowSchedule
// with a row length of 1).
//
// The grid is the number of row groups clamped to the Vulkan 1.0 guaranteed
// maxComputeWorkGroupCount[0] (65535, a spec minimum every device meets, not a
// device constant); the kernels walk row groups with a workgroup-uniform
// grid-stride loop when there are more.
//
// Pure C++: no Vulkan or MLIR dependency.
//
#ifndef LIBND4J_VULKAN_ROW_SCHEDULE_H
#define LIBND4J_VULKAN_ROW_SCHEDULE_H

#include <graph/kernelspec/StageSchedule.h>

#include <cstdint>

namespace sd {
namespace graph {

/**
 * Vulkan's kernelspec::ScheduleLimits, built from a device descriptor
 * through the ONE shared builder (kernelspec::spirvDeviceScheduleLimits,
 * StageSchedule.h, ADR-0141/0154/0160 lane-sharing cleanup): no local copy
 * of the Vulkan 1.0 spec-guaranteed maxComputeWorkGroupCount[0] minimum, the
 * preferred workgroup size or the scratch-per-invocation budget lives here
 * anymore -- those are kernelspec::kSpirvPortableMaxGroupCount /
 * kSpirvRowPreferredWorkgroupSize / kSpirvRowScratchBytesPerInvocation, one
 * definition, shared by every SPIR-V SIMT flavor. `device.maxGroupCountX`
 * (VulkanDeviceContext.cpp's vulkanDeviceProfile queries
 * VkPhysicalDeviceLimits::maxComputeWorkGroupCount[0] into it) wins over the
 * spec minimum whenever the device actually reports one.
 */
inline kernelspec::ScheduleLimits vulkanScheduleLimits(const kernelspec::DeviceProfile& device) {
  return kernelspec::spirvDeviceScheduleLimits(device);
}

/** Convenience overload for a caller with no DeviceProfile at hand: a
 *  synthetic profile naming only maxWorkgroupSize, so maxGroupCountX still
 *  falls back to the shared spec-guaranteed minimum. */
inline kernelspec::ScheduleLimits vulkanScheduleLimits(int64_t maxWorkgroupSize) {
  kernelspec::DeviceProfile device;
  device.maxWorkgroupSize = static_cast<int>(maxWorkgroupSize);
  return kernelspec::spirvDeviceScheduleLimits(device);
}

inline int64_t vulkanRowNextPowerOfTwo(int64_t value) { return kernelspec::nextPowerOfTwo(value); }

inline int64_t vulkanRowCeilDiv(int64_t a, int64_t b) { return kernelspec::ceilDiv(a, b); }

using VulkanRowSchedule = kernelspec::StageSchedule;

/**
 * Plan rows x rowLength. blockSize must be a power of two. rows == 0 still
 * yields a valid one-group plan whose kernels skip every row; the recorder
 * never dispatches an empty stage.
 */
inline VulkanRowSchedule vulkanRowSchedule(int64_t rows, int64_t rowLength, int64_t blockSize) {
  return kernelspec::rowPackedSchedule(rows, rowLength, blockSize, vulkanScheduleLimits(int64_t{0}));
}

/**
 * Fixed-lane-count schedule: one workgroup of exactly `lanes` invocations per
 * row, never vulkanRowSchedule()'s packing of several short rows into one
 * workgroup. The shared templates' HALVES/BELOW/SELECT/PRECEDES statements
 * assume every invocation of a row is a distinct fold participant addressed
 * by its raw lane id, which packing (rowsPerGroup > 1) would alias across
 * rows; a short row loops its CHUNK/LOOP tokens over the same `lanes`
 * invocations, exactly as a long row does.
 */
inline VulkanRowSchedule vulkanOrderedRowSchedule(int64_t rows, int64_t lanes) {
  return kernelspec::orderedRowSchedule(rows, lanes, vulkanScheduleLimits(int64_t{0}));
}

/**
 * The schedule of one RowDispatch stage of `rows` rows (KernelStage::rows):
 * `lanes` > 0 folds each row across exactly `lanes` invocations of its own
 * workgroup; `lanes` == 0 runs one invocation per position, in workgroups of
 * the preferred size halved until it fits `device`'s maxWorkgroupSize (the
 * device's maxComputeWorkGroupInvocations; 0 when unknown). The grid-X
 * ceiling is `device`'s own queried maxGroupCountX when it reports one,
 * else the Vulkan 1.0 spec-guaranteed minimum (vulkanScheduleLimits above).
 */
inline VulkanRowSchedule vulkanStageSchedule(int64_t rows, int64_t lanes, const kernelspec::DeviceProfile& device,
                                             bool dynamicRows = false) {
  return kernelspec::spirvStageSchedule(rows, lanes, dynamicRows, device);
}

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_VULKAN_ROW_SCHEDULE_H
