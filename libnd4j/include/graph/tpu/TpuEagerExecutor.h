/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifndef LIBND4J_TPU_EAGEREXECUTOR_H
#define LIBND4J_TPU_EAGEREXECUTOR_H

#include <system/common.h>

#ifdef SD_TPU

#include <string>

namespace sd {
namespace graph {

class Context;

/**
 * One-op execution through the same trait/KernelSpec/StableHLO/PJRT path used by
 * DSP segments. Unsupported descriptors fail; eager TPU never invokes the
 * source-authored CPU numerical implementation.
 */
class SD_LIB_EXPORT TpuEagerExecutor {
 public:
  // A registered custom op, by descriptor hash.
  static Status execute(LongType descriptorHash, Context& context,
                        std::string* errorMessage = nullptr);

  // A legacy op, by its (family, opNum) tuple (graph/LegacyOpTypeCodes.h). The row is resolved
  // through KernelSpecRegistry::findLegacy, as for a DSP plan's legacy slot. This is the entry
  // the TPU build's legacy exec* JNI functions (legacy/tpu/NativeOps_execution.cpp) use, the same
  // tuple-keyed route Vulkan's legacy entries take (executeVulkanLegacy). No registry
  // placeholder is involved. `context` carries the legacy slot argument contract: operands,
  // iArgs/axis, tArgs, bArgs and, for a random op, a bound generator.
  static Status executeLegacy(int legacyOpType, int legacyOpNum, Context& context,
                              std::string* errorMessage = nullptr);
};

}  // namespace graph
}  // namespace sd

#endif  // SD_TPU
#endif  // LIBND4J_TPU_EAGEREXECUTOR_H
