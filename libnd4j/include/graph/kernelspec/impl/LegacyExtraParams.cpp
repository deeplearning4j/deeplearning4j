/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <graph/kernelspec/LegacyExtraParams.h>

#include <graph/kernelspec/KernelSpec.h>
#include <system/op_enums.h>
#include <system/type_boilerplate.h>
#include <types/bfloat16.h>
#include <types/float16.h>
#include <types/types.h>

#include <algorithm>
#include <sstream>

namespace sd {
namespace kernelspec {
namespace {

template <typename T>
double readTypedExtraParam(const void* extraParams, size_t index) {
  return static_cast<double>(static_cast<const T*>(extraParams)[index]);
}

// Element `index` of a raw extraParams buffer as a double, read in the dtype the buffer was
// allocated in (any numeric or BOOL type: a BOOL legacy call allocates its extraParams as BOOL).
// extraParams is non-null whenever this is called.
double legacyExtraParamAsDouble(const void* extraParams, DataType dtype, size_t index) {
  // The selector's default case rejects any other dtype. THROW_EXCEPTION only throws when C++
  // exceptions are enabled, so the value starts defined.
  double value = 0.0;
  BUILD_SINGLE_SELECTOR(dtype, value = readTypedExtraParam, (extraParams, index), SD_COMMON_TYPES);
  return value;
}

}  // namespace

std::vector<double> legacyExtraParamsAsTArgs(int legacyType, int opNum, const void* extraParams,
                                             DataType extraParamsDataType) {
  if (extraParams == nullptr) return {};

  const auto& registry = KernelSpecRegistry::getInstance();
  const KernelSpec* row = registry.findLegacy(legacyType, opNum);
  if (row == nullptr) {
    std::ostringstream message;
    message << "legacy execution has no KernelSpec row for legacy type " << legacyType << " opNum " << opNum << ": "
            << registry.findLegacyRejectionReason(legacyType, opNum);
    THROW_EXCEPTION(message.str().c_str());
  }
  size_t count = 0;
  for (const ScalarParamSpec& scalar : row->scalars) {
    if (scalar.boundGroupSize > 0)
      count = std::max(count, static_cast<size_t>(scalar.tArgIndex + scalar.boundGroupSize));
    else if (scalarReadsTArg(scalar))
      count = std::max(count, static_cast<size_t>(scalar.tArgIndex + 1));
  }
  return legacyExtraParamsPrefix(extraParams, extraParamsDataType, count);
}

std::vector<double> legacyExtraParamsPrefix(const void* extraParams, DataType extraParamsDataType, size_t count) {
  std::vector<double> values;
  if (count == 0) return values;
  if (extraParams == nullptr) THROW_EXCEPTION("legacy execution requires the op's extra arguments");
  values.reserve(count);
  for (size_t index = 0; index < count; ++index)
    values.push_back(legacyExtraParamAsDouble(extraParams, extraParamsDataType, index));
  return values;
}

}  // namespace kernelspec
}  // namespace sd
