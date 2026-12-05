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
// Inventory, size report and purge of every persistent native disk cache
// (ADR 0115 / ADR 0093 amendments). Compiled into every native artifact; a
// tier whose cache this artifact cannot produce (the Vulkan tiers outside
// SD_VULKAN) is simply absent.
//
// Tiers:
//   vulkan_spirv            Tier-1 SPIR-V entries (spv_<key>.spv/.meta/.mlir)
//   vulkan_pipeline_binary  Tier-2 driver pipeline binaries (<key>.<deviceTag>.vkpc)
//   vulkan_failed_modules   MLIR modules dumped by failed Vulkan lowerings
//   triton_kernel           Triton kernel cache (ttir_<hash>.ptx/.meta)
//   triton_diagnostics      Triton IR / graph dumps in the Triton dump dir
//   jit_<engine>            CUDA JIT artifacts (jit_<sha256>.<payload>/.meta/.src in <replay root>/jit/<engine>)
//   dsp_replay              DSP replay artifacts (ReplayCacheManager), except <replay root>/jit
//
// An entry is stale when this runtime can never serve it (wrong cache or
// lowering ABI, another native build, a driver/device no longer present, a
// leftover temp file, or a diagnostic dump nothing reads back). Only files
// the inventory attributes to an entry are ever removed; unrecognized files
// in a cache directory and read-only override directories are never touched.
//

#ifndef LIBND4J_GRAPH_DISK_CACHE_INVENTORY_H
#define LIBND4J_GRAPH_DISK_CACHE_INVENTORY_H

#include <system/common.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace graph {

struct DiskCacheEntry {
  std::string key;
  std::string opName;
  int64_t bytes = 0;
  // Empty when the entry is live; otherwise why it can never be served.
  std::string staleReason;
  std::vector<std::string> files;
};

struct DiskCacheTier {
  std::string name;
  std::vector<std::string> directories;
  std::vector<DiskCacheEntry> entries;
};

/** Every tier this native artifact owns, scanned now. */
SD_LIB_EXPORT std::vector<DiskCacheTier> collectNativeDiskCacheTiers();

/**
 * Tab-separated report, one record per line:
 *   DISK_CACHE_TIER  tier= entries= bytes= staleEntries= staleBytes= dirs=<dir>[;<dir>...]
 *   DISK_CACHE_STALE tier= reason= entries= bytes=
 *   DISK_CACHE_OP    tier= op= entries= bytes= staleBytes=   (the `topOps` largest ops per tier)
 */
SD_LIB_EXPORT std::string formatNativeDiskCacheReport(int topOps);

/**
 * Remove entries of `tier` ("all" for every tier). `scope` is "all" (every
 * entry), "stale" (only stale entries) or "op" (entries recording exactly
 * `opName`). Returns the bytes removed, or -1 when the tier or scope is
 * unknown or scope "op" has no op name.
 */
SD_LIB_EXPORT int64_t purgeNativeDiskCache(const std::string& tier, const std::string& scope,
                                           const std::string& opName);

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_DISK_CACHE_INVENTORY_H
