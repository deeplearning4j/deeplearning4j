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

// Per-backend runtime kernel tuning registry (KernelSpec SideLoader v2).
//
// Pure POD/STL header with zero runtime/dispatch/NDArray includes so it remains
// safe inside the Vulkan/LevelZero lowering-ABI closure while being queried from
// stage planners, lane routers, Triton/Vulkan emitters, and CUDA LaunchDims.

#ifndef LIBND4J_GRAPH_KERNELSPEC_KERNELTUNINGREGISTRY_H
#define LIBND4J_GRAPH_KERNELSPEC_KERNELTUNINGREGISTRY_H

#include <system/common.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

struct KernelTuningMatch {
  std::string backend;        // "", "*", "cpu", "cuda", "vulkan", "triton", "nvrtc", "ptx", "openvino", "onednn", "mlx", "levelzero"
  std::string devicePattern;  // "", "*", or glob matched case-insensitively against accelerator/deviceId
  std::string vendorId;       // "", "*", or vendor ID token matched against structured deviceId (e.g. "0x10de", "0x14e4", "broadcom")
  std::string deviceId;       // "", "*", or glob/exact device ID matched against structured deviceId (e.g. "vulkan:0x14e4:*", "0x2684")
  std::string computeCap;     // "", "*", or CUDA compute cap ("sm_89", "sm_80+" for >= 80)
  int minSubgroupSize = 0;    // 0 = unset; minimum device subgroupSize required
  int maxSubgroupSize = 0;    // 0 = unset; maximum device subgroupSize allowed (e.g. 16 for V3D narrow-subgroup GPUs)
  std::string op;             // "", "*", or exact op name (case-insensitive)
  std::string category;       // "", "*", or KernelCategory name (case-insensitive)
  std::vector<std::string> dtypes;  // empty = any dtype; tokens like "F32", "BF16", "FLOAT32"
  std::string quantFormat;    // "", "*", or quant format name (e.g. "Q4_K", "Q8_0")
  int64_t minNumel = -1;
  int64_t maxNumel = -1;
  int64_t minRows = -1;
  int64_t maxRows = -1;
  int64_t minCols = -1;
  int64_t maxCols = -1;
};

struct KernelTuningConfig {
  // Lane routing preference order (e.g. {"triton", "nvrtc"} or {"openvino", "native"}).
  std::vector<std::string> lanes;

  // Shared StageSchedule overrides (StageSchedule.h ScheduleLimits). 0 = unset.
  int64_t preferredWorkgroupSize = 0;
  int64_t maxWorkgroupSize = 0;
  int64_t positionsPerProgram = 0;
  int64_t minTileAxis = 0;

  // CUDA / Triton lowering overrides. 0 = unset.
  int tileM = 0;
  int tileN = 0;
  int tileK = 0;
  int numWarps = 0;
  int numStages = 0;
  int splitK = 0;

  // CUDA native LaunchDims override (getLaunchDims(key)).
  std::string launchDimsKey;
  unsigned int launchX = 0;
  unsigned int launchY = 0;
  unsigned int launchZ = 0;

  // Vulkan lowering & fusion overrides. -1 = unset for booleans/thresholds, 0 = unset for counts.
  int maxFusedOps = 0;
  int maxFusedExprWeight = 0;
  int vecWidth = 0;            // 1, 2, or 4
  int subgroupPerRow = -1;     // -1 = auto, 0 = false, 1 = true
  int tiledGemmMinTiles = -1;  // -1 = auto, >=0 overrides min-tile threshold in buildVulkanTiledGemmPlan
  int convTileTier = -1;       // -1 = auto, 0..3 overrides conv1d/deconv2d canonical tile tier
  int convWPack = -1;          // -1 = auto, 0 = disable w_pack, 1 = force-enable w_pack when shape-valid

  // ReduceBlock / ScanBlock overrides. 0 = unset.
  int reduceThreads = 0;
  int reduceMaxBlocks = 0;
  int scanThreads = 0;
  int64_t scanSharedBytesBudget = 0;

  // Runtime policy overrides (capture deny-list, compute precision floor, memory budget).
  int allowGraphCapture = -1;       // -1 = auto, 0 = deny graph capture for matching op/device, 1 = allow
  int forceComputePrecision = 0;    // 0 = auto, 1 = FP32 (never narrows; promotes lower-precision compute)
  int64_t workspaceBudgetBytes = 0; // 0 = auto, >0 caps workspace/weight-pack memory budget in bytes

  // Optional DeviceProfileOverride restriction snippet (e.g. "vulkan=-SUBGROUP").
  std::string deviceProfileOverride;
};

struct KernelTuningRule {
  std::string id;
  std::string bundleId;
  int priority = 0;
  KernelTuningMatch match;
  KernelTuningConfig config;
};

struct KernelTuningQuery {
  std::string backend;       // active backend/engine name (e.g. "cuda", "triton", "vulkan", "cpu")
  std::string deviceName;    // device acceleratorName
  std::string deviceId;      // structured deviceId (e.g. "cuda:sm_89", "vulkan:0x14e4:0x...:<driver>")
  int subgroupSize = 0;      // active device subgroupSize (0 if unknown/NA)
  std::string opName;        // canonical op name
  std::string category;      // KernelCategory name (optional)
  std::string dtype;         // canonical or short dtype token (e.g. "FLOAT32" / "F32")
  std::string quantFormat;   // optional quant format token
  int64_t numel = -1;
  int64_t rows = -1;
  int64_t cols = -1;
};

struct ResolvedKernelTuning {
  bool matched = false;
  std::vector<std::string> matchedRuleIds;
  KernelTuningConfig config;
};

// Lock-free O(1) atomic check: false when no tuning packs are registered.
SD_LIB_EXPORT bool hasActiveKernelTunings() noexcept;

// Monotonic counter incremented whenever tuning rules are added, removed, or reset.
SD_LIB_EXPORT uint64_t kernelTuningsGeneration() noexcept;

// Deterministic hex digest of all currently active tuning rules (empty when none).
SD_LIB_EXPORT std::string kernelTuningsDigest();

// Human-readable diagnostic summary of all active tuning rules.
SD_LIB_EXPORT std::string describeKernelTunings();

// Validates a tuning rule (returns empty string when valid, else human-readable error).
SD_LIB_EXPORT std::string validateKernelTuningRule(const KernelTuningRule& rule);

// Atomically registers all tuning rules belonging to `bundleId` (replacing any prior rules
// for the same bundleId). Returns false and sets *error on validation failure.
SD_LIB_EXPORT bool registerKernelTuningBundle(const std::string& bundleId,
                                              const std::vector<KernelTuningRule>& rules,
                                              std::string* error = nullptr);

// Removes all tuning rules belonging to `bundleId`. Returns true if any rule was removed.
SD_LIB_EXPORT bool unregisterKernelTuningBundle(const std::string& bundleId);

// Clears all registered tuning rules.
SD_LIB_EXPORT void resetKernelTunings();

// Resolves and merges all active rules matching `query` in ascending specificity order
// (most specific rule wins per field).
SD_LIB_EXPORT ResolvedKernelTuning resolveKernelTuning(const KernelTuningQuery& query);

// Fast lookup for CUDA LaunchDims.cu::getLaunchDims(key). Returns true if an active tuning
// overrides `launchKey` for `deviceName`, writing non-zero components to *x/*y/*z.
SD_LIB_EXPORT bool resolveLaunchDimsTuning(const std::string& launchKey, const std::string& deviceName,
                                           unsigned int* x, unsigned int* y, unsigned int* z);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_KERNELSPEC_KERNELTUNINGREGISTRY_H
