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
// The disk tier of every compiled engine's kernel artifacts (ADR-0191).
//
// An entry is <dir>/<prefix><key><payloadExtension> plus <dir>/<prefix><key>.meta, a key=value sidecar. Writes are
// atomic (<final>.tmp.<pid>.<tid> + rename), payload first, so a .meta never names a missing payload. The key is the
// engine's own identity (a 16-hex FNV-1a64 for Triton and Vulkan); the store never computes or changes it, so every
// entry an engine wrote before it moved here is still served.
//
// The store owns the gates every engine shares: an entry is served only when its .meta records this layout's
// cacheAbi and loweringAbi. Engine-specific checks (Vulkan's content digest and descriptor ABI, Triton's kernel name
// and shared-memory record) are checks on the fields a load returns.
//
// Pure file I/O: no device, compiler or MLIR dependency, so every native artifact links it and the disk-cache
// inventory reports every engine's tier through it.
//
// Size budget: a layout's cache directory (only that one; override, export and bundle directories are never
// touched) is kept within Environment::dspKernelArtifactCacheMaxBytes (ND4J_KERNEL_ARTIFACT_CACHE_MAX_BYTES,
// default 4 GiB per tier, 0 = unbounded). Every store into it removes whole least-recently-used entries until the
// tier fits, never the entry just stored; every hit served from it refreshes that entry's recency.
//

#ifndef LIBND4J_GRAPH_KERNEL_ARTIFACT_STORE_H
#define LIBND4J_GRAPH_KERNEL_ARTIFACT_STORE_H

#include <graph/DiskCacheInventory.h>
#include <system/common.h>

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

using KernelArtifactFields = std::map<std::string, std::string>;
using KernelArtifactFieldList = std::vector<std::pair<std::string, std::string>>;

/** One engine's on-disk layout. Built per call: the directories follow the live configuration. */
struct KernelArtifactLayout {
  std::string tier;              // inventory tier name, e.g. "triton_kernel", "vulkan_spirv"
  std::string filePrefix;        // e.g. "ttir_", "spv_"
  std::string payloadExtension;  // e.g. ".ptx", ".spv"
  std::string cacheAbi;          // entry-format identity recorded as cacheAbi=
  // This runtime's lowering ABI, recorded as loweringAbi= and required on load. Empty in a runtime that does not
  // contain the engine's lowering: such a runtime reports the tier but never judges an entry lowering-abi stale.
  std::string loweringAbi;
  std::string loweringToolchain;  // informational, recorded as loweringToolchain=
  std::string opNameField;        // the .meta field naming the op or kernel, e.g. "kernelName", "opName"
  std::string cacheDir;           // read/write
  std::string overrideDir;        // read-only, checked before cacheDir; empty when the engine has none
  // Directories nothing reads any more (an earlier default location). The inventory reports their entries as
  // "inactive-dir" so they can be purged; loads never look there.
  std::vector<std::string> inactiveDirs;
  // The engine's own CACHED-gate check of what an entry's lowering read outside its key (ADR-0192 section 4): ""
  // when the entry may be served, else the stale reason. Null when the key covers everything the lowering reads.
  // A function pointer, so the store stays pure file I/O.
  std::string (*oracleStaleReason)(const KernelArtifactFields& fields) = nullptr;
};

enum class KernelArtifactGate {
  // .meta required, cacheAbi and loweringAbi equal to the layout's.
  CACHED,
  // A hand-placed artifact (a kernel override): .meta optional, no ABI gate.
  HAND_PLACED,
};

class SD_LIB_EXPORT KernelArtifactStore {
 public:
  /** Recursive mkdir. False when a component exists and is not a directory, or on any other failure. */
  static bool ensureDir(const std::string& dir);

  /** Atomic write: <finalPath>.tmp.<pid>.<tid> + rename. False on any IO failure (the temp file is removed). */
  static bool atomicWrite(const std::string& finalPath, const void* data, size_t bytes);

  /**
   * Refresh the LRU recency timestamp of `path` when `dir` is `layout`'s active cache directory. Used by both
   * loadFromDirectory() and self-framed binary tiers (Vulkan Tier-2 .vkpc) so every kernel cache tier obeys the
   * exact same recency rule.
   */
  static void touchCacheEntry(const KernelArtifactLayout& layout, const std::string& dir, const std::string& path);

  /**
   * Atomic write of a single-file cache payload at `finalPath`, followed by the shared LRU budget trim on `dir`
   * (Environment::dspKernelArtifactCacheMaxBytes) when `dir` is `layout`'s active cache directory. Preserves `key`
   * during the trim. Used by tiers whose metadata lives inside the payload (Vulkan Tier-2 .vkpc) so they share the
   * exact same budget and LRU eviction rules as Triton and Vulkan Tier-1.
   */
  static bool writeCachePayloadAndTrim(const KernelArtifactLayout& layout, const std::string& dir,
                                       const std::string& key, const std::string& finalPath, const void* data,
                                       size_t bytes);

  /** <dir>/<prefix><key>: the payload and .meta paths append their extensions. */
  static std::string basePath(const KernelArtifactLayout& layout, const std::string& dir, const std::string& key);

  /** key=value lines of a .meta file. Empty when it is absent. */
  static KernelArtifactFields readFields(const std::string& metaPath);

  /**
   * Why an entry with these fields can never be served by this runtime ("cache-abi", "lowering-abi", or the layout's
   * oracleStaleReason), or "".
   */
  static std::string staleReason(const KernelArtifactLayout& layout, const KernelArtifactFields& fields);

  /**
   * Load one entry from `dir`. True with `payload` and `fields` filled on a hit. On a miss `reason`, when given,
   * names why: "absent", "empty", "no-meta" or a staleReason.
   */
  static bool loadFromDirectory(const KernelArtifactLayout& layout, const std::string& dir, const std::string& key,
                                KernelArtifactGate gate, std::string& payload, KernelArtifactFields& fields,
                                std::string* reason = nullptr);

  /** The override directory, then the cache directory, both CACHED-gated. `fromOverride` reports which served. */
  static bool load(const KernelArtifactLayout& layout, const std::string& key, std::string& payload,
                   KernelArtifactFields& fields, bool* fromOverride = nullptr);

  /**
   * Publish an entry in `dir`: the payload, then a .meta holding cacheAbi, loweringAbi (the ABI that produced the
   * payload; it must be non-empty), loweringToolchain and nativeBuildInfoHash (provenance only), followed by
   * `engineFields` in order.
   */
  static bool storeToDirectory(const KernelArtifactLayout& layout, const std::string& dir, const std::string& key,
                               const void* payload, size_t bytes, const KernelArtifactFieldList& engineFields,
                               const std::string& loweringAbi);

  /** storeToDirectory into the layout's cache directory under the layout's own lowering ABI. */
  static bool store(const KernelArtifactLayout& layout, const std::string& key, const void* payload, size_t bytes,
                    const KernelArtifactFieldList& engineFields);

  /**
   * Remove one entry's files (<prefix><key>.*, finished or temporary) from the cache directory. The override
   * directory is never touched. Returns the bytes removed.
   */
  static int64_t evict(const KernelArtifactLayout& layout, const std::string& key);

  /** Remove every cache-directory entry whose .meta names `opName`. Returns the bytes removed. */
  static int64_t evictOp(const KernelArtifactLayout& layout, const std::string& opName);

  /** The inventory tier of this layout: the cache directory, then every inactive directory. Keys are bare. */
  static DiskCacheTier collectTier(const KernelArtifactLayout& layout);

  /**
   * Bundle (ADR-0191): every live entry of the layout's cache directory, all of its files, in one STORED zip
   * (kernels/<file>) whose manifest.json names the tier, its ABIs and the device each entry records. `archField` is
   * the .meta field recording the device an entry was lowered for, "" when entries are device-portable. Written
   * atomically. Returns the entries exported, or -1 (nothing to export, or an IO failure).
   */
  static int exportBundle(const KernelArtifactLayout& layout, const std::string& archField,
                          const std::string& outputPath);

  /**
   * Publish a bundle's entries into `targetDir`. Each entry needs its .meta and must pass staleReason: an entry this
   * runtime can never serve is not written. With `validateArch` and a non-empty `archField` it must also record
   * `hostArch`, because an engine that mixes the device into its key never looks up another device's entry. Every
   * file is written atomically, the .meta last, so a reader never sees a partial entry. Returns the entries
   * published, -1 for an unreadable bundle or a bundle of another tier, or -2 when every device-gated entry was for
   * another device.
   */
  static int importBundle(const KernelArtifactLayout& layout, const std::string& archField,
                          const std::string& hostArch, const std::string& bundlePath, const std::string& targetDir,
                          bool validateArch);

  /** A bundle's manifest.json, or {"error": ...}. */
  static std::string inspectBundle(const std::string& bundlePath);
};

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_KERNEL_ARTIFACT_STORE_H
