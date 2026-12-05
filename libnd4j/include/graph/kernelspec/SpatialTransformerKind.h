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

#ifndef LIBND4J_KERNELSPEC_SPATIALTRANSFORMERKIND_H
#define LIBND4J_KERNELSPEC_SPATIALTRANSFORMERKIND_H

#include <cstdint>

// The spatial-transformer op vocabulary (affine_grid, grid_sample, deformable_conv2d; ADR-0159), on its own so
// KernelSpec.h can name a row's spatial-transform op without pulling in the contract (RecurrentLayerContract.h).
namespace sd {
namespace kernelspec {

// NONE: a KernelSpec row that states no spatial-transform op (KernelSpec::spatialTransformOp). DEFORMABLE_CONV2D has
// the compiled lanes' position program only (SpatialTransformStageHooks.h): SPATIAL_TRANSFORM/1, the vendor region,
// states affine_grid and grid_sample.
enum class SpatialTransformerKind : uint8_t { NONE = 0, AFFINE_GRID, GRID_SAMPLE, DEFORMABLE_CONV2D };

// The native op's name ("none" for NONE). Defined in impl/RecurrentLayerContract.cpp.
const char* spatialTransformerKindName(SpatialTransformerKind kind);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SPATIALTRANSFORMERKIND_H
