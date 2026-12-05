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

#ifndef LIBND4J_ONEDNNRESAMPLEPRIMITIVES_H
#define LIBND4J_ONEDNNRESAMPLEPRIMITIVES_H

#include <graph/dispatch/DelegationBackend.h>

// ADR-0159 2026-10-30 third follow-up (RESAMPLE/1): the oneDNN vendor
// primitive for the resize family, sibling to onednnLayoutPrimitives.h for
// the identical reason delegationCore1 holds onednnPrimitives.cpp (ADR-0159
// coordination note) -- a new file so two workers' CMake-globbed .cpp
// additions under platform/mkldnn/ never touch the same locked TU.
//
// NEAREST only: this ports resize.cpp's existing PLATFORM_IMPL(resize_nearest_neighbor,
// ENGINE_ONEDNN) verbatim (nhwcImageDesc / onednnNearestIndex / sameNearestIndices),
// the already-proven-correct exhaustive per-axis admission that oneDNN's
// resampling_nearest formula (roundf((y + 0.5) * in / out - 0.5), ADR-0134)
// agrees with the op's own resizeNearestSourceIndex for every output index of
// this exact (in, out, alignCorners, halfPixelCenters) combination, not a new
// derivation. There is deliberately no oneDNN BILINEAR row: resize.cpp's own
// header comment states oneDNN's linear resampling interpolates in f32 while
// the op interpolates in DOUBLE (ADR-0134) -- a precision mismatch, not a
// missing feature, so "linear" is out of scope for oneDNN here (ACL's own
// resize primitive is a separate question, noted in the ADR).
namespace sd {
namespace ops {
namespace platforms {

kernelspec::VendorPrimitive& oneDnnResamplePrimitive();

// One (image, output) type pair the primitive resamples: the output is one of the
// op's own for that image (helpers::imageResizeOutputType -- a floating image keeps
// its type; an integer image gives FLOAT32, or its own type under nearest).
struct OneDnnResampleRow {
  DataType image;
  DataType output;
};

// The rows the primitive runs, derived once: the element types oneDNN's
// resampling loads and stores (f32, s32, bf16, f16, s8, u8 in every
// implementation), taken through oneDNN's one storage table, each paired with
// the op's output type and kept where oneDNN's conversion equals the op's (see
// oneDnnResampleConversionProven in the .cpp). The registration's one mapping
// per row and capability() both read this list, so neither claims a pair the
// other declines.
const std::vector<OneDnnResampleRow>& oneDnnResampleRows();

// The RESAMPLE/1 "nearest_index_rule" oneDNN's nearest index equals (ResampleRegionMapping.h): the
// half-pixel-centers rule, floor((2y + 1) * in / (2 * out)). Its derivation sits beside onednnNearestIndex in the
// .cpp. The registration's mapping constrains the attribute to this value, so oneDNN is offered exactly the calls
// whose op index sequence equals its own, whichever coordinate transform they state.
const char* oneDnnResampleNearestIndexRule();

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_ONEDNNRESAMPLEPRIMITIVES_H
