/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 * This program is made available under the Apache License, Version 2.0.
 ******************************************************************************/
#ifndef LIBND4J_ONEDNN_INDEX_READ_PRIMITIVES_H
#define LIBND4J_ONEDNN_INDEX_READ_PRIMITIVES_H
#include <graph/dispatch/DelegationBackend.h>
namespace sd {
namespace ops {
namespace platforms {
kernelspec::VendorPrimitive& oneDnnIndexReadPrimitive();
}  // namespace platforms
}  // namespace ops
}  // namespace sd
#endif
