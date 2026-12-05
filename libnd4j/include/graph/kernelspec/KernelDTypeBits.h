/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
// The KernelDTypeMask single bits (KernelSpec.h's KDT_*) as values: their
// documented enumeration order and names, and the sd::DataType each one is.
// Emitter and census read the same two tables; they are emitter values, so
// they live here, in the hashed lowering sources (ADR-0192), not in the
// census (dispatch/KernelLaneCoverage.h).

#ifndef LIBND4J_KERNELSPEC_KERNEL_DTYPE_BITS_H
#define LIBND4J_KERNELSPEC_KERNEL_DTYPE_BITS_H

#include <array/DataType.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

// Fixed, documented (bit, name) enumeration order for KernelDTypeMask single
// bits (KDT_F32 first, matching KernelSpec::dtypes' own default), followed by
// every remaining bit of the mask's width as BIT_<n>, so a declared bit with
// no DataType binding surfaces as an explicit unknown-dtype cell.
const std::vector<std::pair<uint32_t, std::string>>& kernelDTypeBitNames();

// The sd::DataType matching one KernelDTypeMask single bit, in the same
// (bit, name) order kernelDTypeBitNames() documents; UNKNOWN for any other
// value. One table, sourced directly from KernelSpec.h's KDT_* definitions.
DataType kernelDTypeBitToDataType(uint32_t bit);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_KERNEL_DTYPE_BITS_H
