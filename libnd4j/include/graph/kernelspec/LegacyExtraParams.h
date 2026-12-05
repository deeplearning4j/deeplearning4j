/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_KERNELSPEC_LEGACYEXTRAPARAMS_H
#define LIBND4J_KERNELSPEC_LEGACYEXTRAPARAMS_H

#include <array/DataType.h>

#include <cstddef>
#include <vector>

namespace sd {
namespace kernelspec {

// A legacy exec* entry point's raw extraParams buffer, as the op's tArgs. The buffer IS the legacy
// op's tArg list, but its length is not passed. The (legacyType, opNum) tuple's KernelSpec row
// (KernelSpecRegistry::findLegacy) names, per scalar, the tArg it reads (ScalarParamSpec::tArgIndex)
// or the tArg group whose presence it reads (boundGroupSize). This returns exactly the prefix those
// reach, read in the dtype the caller allocated the buffer in: the shared operand dtype, or reduce3's
// output dtype. The native functor reads no further, so nothing past what the caller allocated is
// read.
// Empty for a null buffer. Throws, naming the tuple and the resolver's reason, when the tuple has no
// KernelSpec row. Every lane that receives legacy exec* calls (Vulkan, TPU) sizes its tArgs here.
std::vector<double> legacyExtraParamsAsTArgs(int legacyType, int opNum, const void* extraParams,
                                             DataType extraParamsDataType);

// The first `count` values of a raw extraParams buffer allocated in `extraParamsDataType`, as
// doubles. Used when the count comes from another central contract, such as the random-op wiring's
// extra-argument count (RandomGenerationContract.h's requireRandomGenerationWiring). Throws when
// count > 0 and the buffer is null.
std::vector<double> legacyExtraParamsPrefix(const void* extraParams, DataType extraParamsDataType, size_t count);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LEGACYEXTRAPARAMS_H
