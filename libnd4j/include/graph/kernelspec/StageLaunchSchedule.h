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

// The device-derived ceiling on a RowDispatch stage's lane count
// (kernelspec::KernelStage; a lanes > 0 stage runs one row per block/
// workgroup of `lanes` cooperating invocations). Every GPU JIT/graph lane
// that turns stage.lanes into an actual block or workgroup size reads this
// ONE function instead of keeping its own device-blind compile-time
// constant, so none of them can admit or launch a stage the chosen
// device's own thread-per-block limit (DeviceProfile::maxWorkgroupSize)
// does not actually hold.
//
// Today's consumers and status (ADR device-profile audit):
//   - NVRTC/PTX (graph/gpu/JitGraphBackendCommon.h's JIT_MAX_STAGE_LANES):
//     admission (NvrtcKernelExprLane.h / PtxKernelExprLane.h beginKernel)
//     runs before a specific device is chosen -- the lane emits
//     device-agnostic CUDA C / PTX text that NVRTC/ptxas then compiles per
//     device -- so it keeps JIT_MAX_STAGE_LANES as the conservative,
//     device-blind ceiling for that early check. The per-device launch
//     path (JitGraphBackendCommon.cu's jitExecuteSegment, where the
//     compiled module's JitCompiledKernel already is device-specific) is
//     the correct place to validate stage.lanes against
//     stageLaunchMaxLanes(profile) for that device; wiring that requires a
//     device-resolved bound stored on JitCompiledKernel at compile time
//     (NvrtcGraphBackend.cu / PtxGraphBackend.cu's compile paths), which is
//     left as follow-up: every CUDA architecture this codebase currently
//     targets reports maxThreadsPerBlock == JIT_MAX_STAGE_LANES == 1024
//     (cudaDevAttrMaxThreadsPerBlock has been 1024 since Fermi, sm_20), so
//     there is no live disagreement today to justify a hot-path change
//     without a demonstrated bug behind it.
//   - Triton (graph/gpu/TritonKernelExprLane.cpp, the tile/numWarps
//     geometry around tritonLaunchGeometry): clamps numWarps to a fixed
//     [1, 8] range (256 threads) regardless of the device's own
//     maxWorkgroupSize. Not migrated here: TritonKernelExprLane.cpp
//     belongs to the SIMT worker.
//   - Vulkan (graph/vulkan/VulkanRowSchedule.h's vulkanRowSchedule /
//     vulkanStageSchedule): already device-aware -- it takes the device's
//     maxWorkgroupSize as an explicit parameter from every call site
//     (VulkanSegmentRecorder.cpp, VulkanOpLowerings.cpp) -- so it has no
//     live bug; migrating it here would only dedupe its own
//     kVulkanRowPreferredWorkgroupSize heuristic onto this function. Not
//     migrated here: Vulkan lane files belong to the SIMT worker.

#ifndef LIBND4J_KERNELSPEC_STAGE_LAUNCH_SCHEDULE_H
#define LIBND4J_KERNELSPEC_STAGE_LAUNCH_SCHEDULE_H

#include <graph/kernelspec/DeviceProfile.h>

#include <cstdint>
#include <string>

namespace sd {
namespace kernelspec {

// The device-blind ceiling used before a specific device is known (NVRTC/
// PTX module-text admission), and the fallback stageLaunchMaxLanes returns
// for a profile that named no maxWorkgroupSize. Every CUDA compute
// capability this codebase targets reports exactly this value for
// cudaDevAttrMaxThreadsPerBlock (fixed since Fermi, sm_20).
constexpr int kStageLaunchFallbackMaxLanes = 1024;

// The most cooperating invocations one block/workgroup of a lanes > 0
// RowDispatch stage may hold on `profile`'s device: the device's own
// maxWorkgroupSize when it named one, else kStageLaunchFallbackMaxLanes.
inline int stageLaunchMaxLanes(const DeviceProfile& profile) {
  return profile.maxWorkgroupSize > 0 ? profile.maxWorkgroupSize : kStageLaunchFallbackMaxLanes;
}

// Empty iff `lanes` fits in one block/workgroup of `profile`'s device;
// otherwise the reason, naming both the requested lane count and the
// device's actual ceiling, so a caller never has to re-derive the message.
inline std::string stageLanesExceedDeviceLimit(int64_t lanes, const DeviceProfile& profile) {
  const int limit = stageLaunchMaxLanes(profile);
  if (lanes >= 0 && lanes <= limit) return "";
  return "stage folds each row over " + std::to_string(lanes) + " lanes; device " +
         (profile.deviceId.empty() ? profile.engine : profile.deviceId) + " holds at most " +
         std::to_string(limit);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_STAGE_LAUNCH_SCHEDULE_H
