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

#ifndef LIBND4J_KERNELSPEC_SPATIALTRANSFORMREGIONMAPPING_H
#define LIBND4J_KERNELSPEC_SPATIALTRANSFORMREGIONMAPPING_H

#include <graph/kernelspec/RecurrentLayerContract.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>

// ADR-0159: the SPATIAL_TRANSFORM/1 mapping builder and its one shared decode (affine_grid, grid_sample). A vendor
// primitive registers spatialTransformRegionMapping and reads the call through decodeSpatialTransformRegion -- never
// through its own iArg / role / extent decode.
//
// The projected attribute vocabulary (dispatchProgramMetadata's SPATIAL_TRANSFORM case writes these; constraint names
// are also projected, since resolution does not forward a constraint by itself; the shared dispatch tail's
// input_{shape,strides,order,storage}_k and output_*_0 are projected as well):
//   spatial_transform_op        {SpatialTransformerKind}                       (constraint)
//   compute_type                {storage}                                      (constraint)
//   storage_type                {storage}                                      (constraint)
//   spatial_transform_extents   {spatialRank, batch, channels}                 (channels 0 for affine_grid)
//   spatial_transform_input     {data spatial extents...}                      (empty for affine_grid)
//   spatial_transform_output    {grid / output spatial extents...}
//   spatial_transform_sampling  {mode, paddingMode, alignCorners}              (mode/padding 0 for affine_grid)
// Operands: affine_grid binds theta only (its size operand feeds the shape function alone, so no value is baked into
// a call); grid_sample binds input, grid. One result.
namespace sd {
namespace kernelspec {

ProgramApiMapping spatialTransformRegionMapping(const std::string& api, const std::string& entry, int revision,
                                                DataType storage, SpatialTransformerKind op,
                                                ProgramRoute route = ProgramRoute::DELEGATE);

// The call's region as a SpatialTransformerContract (roles, flags, extents, storage; no arrays). `reason` is
// non-empty when the projected attributes do not state a complete region.
SpatialTransformerContract decodeSpatialTransformRegion(const ResolvedProgramCall& call);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SPATIALTRANSFORMREGIONMAPPING_H
