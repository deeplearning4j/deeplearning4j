/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifndef LIBND4J_LEVELZERO_SPIRV_DISK_CACHE_H
#define LIBND4J_LEVELZERO_SPIRV_DISK_CACHE_H

#include <system/common.h>

#if defined(HAVE_LEVELZERO) && HAVE_LEVELZERO

#include <graph/KernelArtifactStore.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace graph {

/**
 * LevelZeroSpirvDiskCache -- the Level Zero SPIR-V disk tier on the shared KernelArtifactStore (ADR-0191 phase 2).
 *
 * Key: the SHA-256 (64 lowercase hex) the producer computes over the emitted module text (the stage carrier after
 * createLevelZeroOpLoweringPass) and the KERNEL-flavor SpirvTargetProfile. Emission has already run, so every answer
 * the dispatch and the emitter read is in the text, as Triton's TTIR key holds its own: the layout records no
 * emission-oracle tape (ADR-0192 section 4, "Scope"). What maps that text to SPIR-V is the "levelzero" lowering ABI
 * (cmake/LoweringAbiConsumers.cmake, rooted at LevelZeroSpirvLowering.cpp), recorded in every .meta and required on
 * load. Nothing machine-local enters the key, so an entry is portable across hosts with the same lowering sources.
 *
 * Entry: lzspv_<key>.spv (SPIR-V words) + .meta (entryPoint, spirvWords, artifactSha256, opName and the target
 * profile, informational). The payload digest is checked on load: a truncated or bit-flipped entry is never handed to
 * zeModuleCreate. The driver still builds the IL on every load; a per-device native-binary tier
 * (zeModuleGetNativeBinary) is Tier 2.
 *
 * Directories: ~/.kompile/cache/levelzero/spirv_cache (read/write) and ~/.kompile/cache/levelzero/spirv_override
 * (read-only pre-seed, checked first); .kompile/cache/levelzero/<leaf> when $HOME is empty.
 *
 * Pure file I/O: no Level Zero or MLIR dependency, so the disk-cache inventory reports the tier.
 */
class SD_LIB_EXPORT LevelZeroSpirvDiskCache {
 public:
  /** The store layout of this tier, built per call from the live configuration. */
  static KernelArtifactLayout layout();

  /** This runtime's LIBND4J_LEVELZERO_LOWERING_ABI. */
  static const char* loweringAbi();

  static std::string cacheDir();
  static std::string overrideDir();

  /**
   * The override directory, then the cache directory. True with `words` and `entryPoint` filled on a hit; any entry
   * that fails a gate (cache ABI, lowering ABI, payload digest, malformed SPIR-V or entry point) is a miss.
   */
  static bool load(const std::string& key, std::vector<uint32_t>& words, std::string& entryPoint);

  /** Atomic store into the cache directory (never the override directory). `profileText` is informational. */
  static bool store(const std::string& key, const std::string& opName, const std::vector<uint32_t>& words,
                    const std::string& entryPoint, const std::string& profileText);

  /** Remove one entry (memory-free: this tier holds nothing in memory). Returns the bytes removed. */
  static int64_t evict(const std::string& key);
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_LEVELZERO
#endif  // LIBND4J_LEVELZERO_SPIRV_DISK_CACHE_H
