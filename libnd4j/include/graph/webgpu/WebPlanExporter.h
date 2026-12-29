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

#ifndef LIBND4J_WEB_PLAN_EXPORTER_H
#define LIBND4J_WEB_PLAN_EXPORTER_H

#include <array/NDArray.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/webgpu/WebGpuSpirvLowering.h>
#include <graph/webgpu/WebPlanFormat.h>
#include <system/common.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace graph {

/**
 * Location of a weight tensor inside a STORED `.sdnb` entry of an `.sdz` archive.
 * When supplied to `exportWebPlan`, the exported `SDWP` Weight Table references
 * this exact byte slice directly so `sdx-web-runtime` streams weights straight from
 * `.sdz` into WebGPU `WeightSlab` buffers without duplicating bytes.
 */
struct WebSdzWeightRef {
  std::string sdzEntryName;
  uint64_t sdzEntryOffset = 0;
  uint64_t byteLength = 0;
};

struct WebPlanExportOptions {
  WebGpuDeviceCaps caps;
  /// Directory where `plan.bin` and `artifacts/webgpu/*.spv` are written.
  std::string outputDirectory;
  /// Optional path to the source `.sdz` archive. When provided, STORED `.sdnb` shards
  /// are scanned for appended tensor byte ranges so `plan.bin` references them directly
  /// (`WebWeightStorage::SDZ_ENTRY_RANGE`) without duplicating weight bytes.
  std::string sourceSdzPath;
  /// Optional map: external variable name -> byte range in source `.sdz` `.sdnb` shard.
  /// Any variable not present here is serialized as inline weight bytes in `plan.bin`.
  std::unordered_map<std::string, WebSdzWeightRef> sdzWeightRefs;
  /// Optional plan-level external input indices that are public runtime inputs (placeholders).
  /// When non-empty, indices in this list become `EXTERNAL_INPUT` buffers and all other
  /// external inputs become `WEIGHT_SLAB` constants.
  std::vector<int> publicInputIndices;
  /// Optional human-readable names for `def->requestedOutputSlots()` (same order).
  std::vector<std::string> requestedOutputNames;
};

struct WebPlanExportResult {
  bool ok = false;
  std::string errorMessage;
  std::string planPath;
  std::vector<std::string> shaderPaths;
  size_t numBuffers = 0;
  size_t numWeights = 0;
  size_t numShaders = 0;
  size_t numSteps = 0;
};

/**
 * Export a compiled/shaped `NativeDynamicShapePlan` into an executable SDWP v1
 * `plan.bin` + WebGPU-legal SPIR-V 1.3 shader directory (`artifacts/webgpu/*.spv`).
 *
 * The exported directory + `.sdnb` weight shards can be packaged into a `STORED`
 * `.sdz` archive (with optional `sdx-web compile-spirv` pre-translation to `.wgsl`)
 * and executed directly by `sdx-web-runtime` in browser WASM or headless `wgpu`.
 */
SD_LIB_EXPORT WebPlanExportResult exportWebPlan(const NativeDynamicShapePlan* plan,
                                                NDArray** externalInputs, int numExternalInputs,
                                                NDArray** outputSlots, int totalOutputSlots,
                                                const WebPlanExportOptions& options);

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_WEB_PLAN_EXPORTER_H
