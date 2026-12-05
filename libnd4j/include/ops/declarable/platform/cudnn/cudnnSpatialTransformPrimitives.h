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

//
// ADR-0159: cuDNN's SPATIAL_TRANSFORM/1 delegation rows (affine_grid, grid_sample). spatial_transformer.cu defines
// them (cudnnSpatialTfGridGeneratorForward / cudnnSpatialTfSamplerForward over spatialTransformRegionMapping);
// cudnnOps.cu registers them.
//

#ifndef SD_CUDNN_SPATIAL_TRANSFORM_PRIMITIVES_H
#define SD_CUDNN_SPATIAL_TRANSFORM_PRIMITIVES_H

#include <graph/dispatch/DelegationBackend.h>

#include <vector>

namespace sd {
namespace ops {
namespace platforms {

// affine_grid (FLOAT32) and grid_sample (HALF, FLOAT32, DOUBLE), on api "cudnn.spatial_transform".
std::vector<kernelspec::DelegatedOp> cudnnSpatialTransformRows();

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_CUDNN_SPATIAL_TRANSFORM_PRIMITIVES_H
