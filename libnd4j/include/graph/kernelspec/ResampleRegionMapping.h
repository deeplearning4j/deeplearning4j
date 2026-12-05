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

#ifndef LIBND4J_KERNELSPEC_RESAMPLEREGIONMAPPING_H
#define LIBND4J_KERNELSPEC_RESAMPLEREGIONMAPPING_H

#include <graph/kernelspec/ResizeTemplates.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>

// RESAMPLE/1 (ADR-0159): the resize family's dispatch-side region already
// exists -- RowDispatch.cpp's dispatchProgramMetadata, RowProgramKind::WINDOW
// non-pooling branch, resolves ResizeProgram (ResizeTemplates.h) into a
// "RESAMPLE/1" ResolvedProgramCall with the exact attribute set this builder
// mirrors verbatim (method, input_shape, output_shape, data_layout,
// coordinate_transform, spatial_scales, index_rounding, arithmetic, types, and
// for a NEAREST call nearest_index_rule, below).
// Unlike LAYOUT/1 and INDEX_READ/1, RESAMPLE/1 needed no new central dispatch
// case -- only this vendor-facing convenience builder was missing, the same
// gap ScanFillRegionMapping.h closed for PREFIX_SCAN/1 and FILL/1.
//
// A resize call is always exactly one data operand in, one out (the row's
// shape geometry -- input/output extents, scale, coordinate transform -- is
// carried entirely as attributes, never as separate operands), so this
// builder has no variadic-arity question the LAYOUT/1 CONCAT/SPLIT builders
// do.
namespace sd {
namespace kernelspec {

// "nearest_index_rule" (RowDispatch.cpp's RESAMPLE/1 dispatch, NEAREST calls only): which index rule the
// op's own per-call source-index sequence equals on BOTH spatial axes. It is a fact about the op and this
// call, independent of any vendor, computed exactly (resampleNearestIndexRule in RowDispatch.cpp):
//  - kResampleNearestHalfPixelFloor: for every output index y of each axis the op reads source index
//    floor((2y + 1) * in / (2 * out)) (integer arithmetic) -- the half-pixel-centers rule, floor((y + 1/2) *
//    in / out), in exact arithmetic. The op's three transforms reach this rule at different sizes: half
//    pixel centers always, the default and aligned-corners ones only at some (identity, integer-factor
//    upscale, an axis of one pixel, ...), so the attribute is per call, not per coordinate_transform.
//  - kResampleNearestOpRule: anything else -- the sequence differs from that rule somewhere, or the op's own
//    index is not the one the check can evaluate (image_resize's own coordinate-transform/nearest-mode
//    contract, a DOUBLE work type, an extent outside [1, 2^24]).
// BILINEAR, BICUBIC and AREA calls do not carry it: a nearest index is not a fact about them.
constexpr const char* kResampleNearestHalfPixelFloor = "half_pixel_floor/1";
constexpr const char* kResampleNearestOpRule = "op_rule/1";

// One registration per (api, entry, inputStorage, storage, method) a vendor's
// own resize primitive actually implements: oneDNN's resampling primitive,
// ACL's NEResize function, cuDNN's spatial transformer sampler. `method` is
// fixed as a constraint (a vendor registers NEAREST and BILINEAR as two
// separate rows when it supports both, exactly like activationRow registers
// one row per EpilogueActivation); every per-call geometry/rounding/arithmetic
// field passes through unchanged for the vendor primitive's own runtime decode
// via callInts/callReals/callText (DelegationBackend.h).
//
// `storage` is the region's type, which is the OUTPUT's: a resize promotes an
// integer image to a FLOAT32 output (helpers/image_resize.h), so the image's
// own type is a second fact, `inputStorage`, constrained as input_storage_0.
// Left unstated, every integer image resolved a FLOAT32 mapping and the
// vendor declined each call (DELEGATION_ROW_SAMPLE_DECLINED): a vendor that
// converts registers one mapping per image type it reads.
//
// This overload claims every index rule: a NEAREST mapping projects nearest_index_rule through unconstrained,
// like coordinate_transform. It is for a vendor whose nearest index equals the op's in every call it admits
// to by its own check (ACL's NEScale: its index equals the op's in all three coordinate transforms,
// aclResamplePrimitives.cpp, so its per-call check decides only float evaluation order).
ProgramApiMapping resampleRegionMapping(const std::string& api, const std::string& entry, int revision,
                                        DataType inputStorage, DataType storage, ResizeProgramKind method,
                                        ProgramRoute route = ProgramRoute::DELEGATE);

// The NEAREST registration claiming ONE index rule: nearest_index_rule is a constraint (an exact value,
// ProgramApiMapping::constraints), not a pass-through, so the mapping resolves only the calls whose op index
// sequence the central describer states equal to `nearestIndexRule` (kResampleNearestHalfPixelFloor) and every
// other call runs native. A vendor whose own nearest rule is that canonical one (oneDNN,
// onednnResamplePrimitives.cpp) states the claim beside its rule; coordinate_transform stays a pass-through the
// primitive reads for its per-call check, which is then left to decide only float evaluation order.
ProgramApiMapping resampleNearestRegionMapping(const std::string& api, const std::string& entry, int revision,
                                               DataType inputStorage, DataType storage,
                                               const std::string& nearestIndexRule,
                                               ProgramRoute route = ProgramRoute::DELEGATE);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_RESAMPLEREGIONMAPPING_H
