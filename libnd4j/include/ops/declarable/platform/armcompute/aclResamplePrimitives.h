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

#ifndef LIBND4J_ARMCOMPUTE_ACLRESAMPLEPRIMITIVES_H
#define LIBND4J_ARMCOMPUTE_ACLRESAMPLEPRIMITIVES_H

#include <graph/dispatch/DelegationBackend.h>

// ADR-0159: the ACL RESAMPLE/1 VendorPrimitive, the ACL twin of onednnResamplePrimitives.h and kept
// in its own file because aclPrimitives.h/.cpp hold the other ACL VendorPrimitive rows. NEAREST only:
// arm_compute::NEScale with NEAREST_NEIGHBOR, ported verbatim from the deleted resize_nearest.cpp's
// PLATFORM_IMPL/PLATFORM_CHECK(resize_nearest_neighbor, ENGINE_ARM). capability() keeps that CHECK's
// exhaustive per-axis admission -- NEScale's own nearest index (nearest_neon_scale) must equal the
// op's resizeNearestSourceIndex for every output index of this (in, out, alignCorners,
// halfPixelCenters), which also keeps NEScale (which does not clamp) in bounds -- so the row is exact
// wherever it runs. alignCorners/halfPixelCenters come from the resolved call's "coordinate_transform"
// attribute, the same ResizeProgram the CHECK read through armWindowInvocation.
#include "armcomputeUtils.h"

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

kernelspec::VendorPrimitive& aclResamplePrimitive();

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_ARMCOMPUTE_ACLRESAMPLEPRIMITIVES_H
