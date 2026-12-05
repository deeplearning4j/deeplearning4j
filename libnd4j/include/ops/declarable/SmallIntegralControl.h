/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_OPS_DECLARABLE_SMALL_INTEGRAL_CONTROL_H
#define LIBND4J_OPS_DECLARABLE_SMALL_INTEGRAL_CONTROL_H

// A leaf header (DataType / LongType only) for the one "tiny integral/BOOL tensor" predicate with
// explicit length bounds. OpDescriptor::isSmallIntegralControl(dtype, length) -- the predicate DSP and
// SameDiff's shape caches key on -- is this function with the bounds [1, 32]; it is defined next to it
// in impl/OpDescriptor.cpp so the dtype set exists in exactly one place. A caller that needs a different
// length window (the Triton shape-control heuristic keeps HEAD's [0, 64]) passes its own bounds here
// instead of re-implementing the dtype switch. Declared in a separate header, not in OpDescriptor.h,
// because OpDescriptor.h is reached by every declarable op translation unit and a declaration added
// there would invalidate the compiler cache for all of them.

#include <array/DataType.h>
#include <system/BackendNamespace.h>
#include <system/common.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN

// True iff `dtype` is BOOL or a plain integer storage type (INT8..INT64, UINT8..UINT64) and
// minLength <= length <= maxLength. Quantized and placeholder types never qualify.
SD_LIB_EXPORT bool isSmallIntegralControlBounded(DataType dtype, LongType length, LongType minLength,
                                                  LongType maxLength);

SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPS_DECLARABLE_SMALL_INTEGRAL_CONTROL_H
