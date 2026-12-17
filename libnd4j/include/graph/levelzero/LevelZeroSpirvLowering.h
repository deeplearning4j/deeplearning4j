/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifndef LIBND4J_LEVELZERO_SPIRV_LOWERING_H
#define LIBND4J_LEVELZERO_SPIRV_LOWERING_H

#include <config.h>
#include <system/common.h>

#if defined(HAVE_LEVELZERO) && HAVE_LEVELZERO && defined(HAVE_MLIR) && HAVE_MLIR

#include <graph/kernelspec/SpirvTargetProfile.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace graph {

/** The SPIR-V of one emitted Level Zero stage and the entry point the loader names. */
struct LevelZeroSpirvModule {
  std::vector<uint32_t> words;
  std::string entryPoint;
  std::string failure;  // empty on success

  bool ok() const { return failure.empty() && !words.empty() && !entryPoint.empty(); }
};

/**
 * The Level Zero lowering after emission (ADR-0191 phase 2). It turns the emitted module text into SPIR-V words:
 * the stage carrier after createLevelZeroOpLoweringPass (LevelZeroKernelProducer).
 *
 * It reads only `emittedModuleText` and `profile`, with no runtime state. So the disk-cache key, which is that text
 * plus that profile, and the "levelzero" lowering ABI (cmake/LoweringAbiConsumers.cmake, whose root is this
 * translation unit) together name what it returns. This is the same arrangement as Triton keying the emitted TTIR.
 *
 * The passes are those Level Zero ran after its op lowering before this split, in the same order: the shared soft
 * binary64, BF16 and HALF lowerings, the rank-zero view-offset fix, outlining, KERNEL-flavor entry-point ABI,
 * GPU-to-SPIR-V and the SPIR-V ABI passes.
 */
SD_LIB_HIDDEN LevelZeroSpirvModule levelZeroLowerEmittedToSpirv(const std::string& emittedModuleText,
                                                                const kernelspec::SpirvTargetProfile& profile);

}  // namespace graph
}  // namespace sd

#endif  // HAVE_LEVELZERO && HAVE_MLIR
#endif  // LIBND4J_LEVELZERO_SPIRV_LOWERING_H
