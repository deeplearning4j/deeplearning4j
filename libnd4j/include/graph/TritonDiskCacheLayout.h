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
// On-disk layout of the Triton kernel cache: the cache ABI literal and the
// directory resolution. Shared by the Triton backend (which writes and reads
// the cache) and the backend-neutral disk-cache inventory (which reports and
// purges it in every native artifact, Triton-enabled or not), so both always
// agree on where entries live and which ones this runtime can still serve.
//

#ifndef LIBND4J_GRAPH_TRITON_DISK_CACHE_LAYOUT_H
#define LIBND4J_GRAPH_TRITON_DISK_CACHE_LAYOUT_H

#include <system/Environment.h>

#include <string>

namespace sd {
namespace graph {

// Triton PTX disk-cache ABI identity, mixed into the cache key hash and
// recorded in each entry's metadata (cacheAbi=). History, because both merge
// lineages reused the literal "v3" for two different compiler pipelines:
//   B v2: original disk-cache identity.
//   R v3 (0db143187b): libdevice helpers are inlined after linking; v2 PTX
//     carries them as out-of-line calls and must not be reused.
//   S v3: FP contraction no longer reaches linked libdevice bodies, so PTX
//     cached under v2 rounds differently and must not be reused. This is a
//     different compiler pipeline than R's v3 despite the matching literal.
//   S v4: libdevice bodies are inlined; S's own v3 PTX still calls them as
//     out-of-line .func, so v3 output cannot be reused under v4 either.
//   v5 (merged): a fresh identity for the combined pipeline (R's inlining
//     plus S's strict no-contraction-into-libdevice rule), since neither
//     historical v3 nor v4 alone describes it. Every cacheAbi site must read
//     this one constant so the key hash and the metadata line can never
//     diverge again.
//   v6: the key mixes the Triton lowering ABI (LIBND4J_TRITON_LOWERING_ABI, a
//     content hash of the TTIR -> binary compile path, cmake/TritonLoweringSources.cmake)
//     in place of the native build stamp, so a rebuild with an unchanged lowering
//     keeps every kernel and kernels are shareable across machines. Entries record
//     loweringAbi=. A compiler-pipeline change like v3-v5 above now moves the
//     lowering ABI by itself; this constant changes only when the key or the entry
//     format does.
inline constexpr const char* TRITON_DISK_CACHE_ABI = "triton-disk-cache-v6";

// Resolve a Triton cache-family directory.
inline std::string configuredOrDefaultTritonDir(const std::string& configured,
                                                const std::string& home,
                                                const char* defaultLeaf) {
  // Priority 1: explicit caller-supplied path (from ND4J_TRITON_CACHE_DIR /
  // ND4J_TRITON_DUMP_DIR env vars read by TritonConfig).
  if (!configured.empty()) {
    return configured;
  }
  // Priority 2: fall back to the cache dir from the subsystem config
  // (TritonConfig::initFromEnvironment reads ND4J_TRITON_CACHE_DIR).
  std::string cfgCacheDir = sd::Environment::getInstance().triton().cacheDir();
  if (!cfgCacheDir.empty()) {
    if (cfgCacheDir.back() != '/' && cfgCacheDir.back() != '\\') cfgCacheDir += '/';
    return cfgCacheDir + defaultLeaf;
  }
  // Priority 3: default to ~/.kompile/cache/triton/<leaf>.
  if (!home.empty()) {
    return home + "/.kompile/cache/triton/" + defaultLeaf;
  }
  return std::string(".kompile/cache/triton/") + defaultLeaf;
}

// The directory TritonGraphBackend::getDiskCacheDir reads and writes.
inline std::string tritonKernelCacheDir() {
  const auto& env = sd::Environment::getInstance();
  return configuredOrDefaultTritonDir(env.tritonCacheDir(), env.homeDirectory(), "triton_cache");
}

// Where FAILURE diagnostics go (verification/pass/translation/launch failure
// dumps): the configured dump dir, else <cacheDir>/triton_dump, else
// ~/.kompile/cache/triton/triton_dump -- never the OS temp dir. An unset dump
// dir is NOT an opt-in: writers that dump on success (TTGIR, TritonCPU stages,
// the first-kernels IR dump) read env.tritonDumpDir() and stay off when it is
// empty. TritonConfig therefore never defaults the dump dir.
inline std::string tritonDiagnosticDir() {
  const auto& env = sd::Environment::getInstance();
  return configuredOrDefaultTritonDir(env.tritonDumpDir(), env.homeDirectory(), "triton_dump");
}

// The directory TritonConfig used as BOTH cache and dump dir before
// 2026-11-22. Nothing reads or writes it any more; the disk-cache inventory
// still scans it so entries left there are reported and purgeable.
inline std::string tritonLegacyRootDir() {
  const std::string home = sd::Environment::getInstance().homeDirectory();
  return home.empty() ? std::string(".kompile/cache/triton") : home + "/.kompile/cache/triton";
}

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_TRITON_DISK_CACHE_LAYOUT_H
