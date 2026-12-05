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

#ifndef LIBND4J_ARMCOMPUTE_ACLLAYOUTPRIMITIVES_H
#define LIBND4J_ARMCOMPUTE_ACLLAYOUTPRIMITIVES_H

#include <graph/dispatch/DelegationBackend.h>

// ADR-0159 Section 3j: the ACL LAYOUT/1 VendorPrimitive -- the ACL twin of
// onednnLayoutPrimitives.h, kept in its own file because aclPrimitives.h/.cpp
// hold the other ACL VendorPrimitive rows. It now serves every LAYOUT
// sub-kind registered through the central LayoutRegionMapping
// builders:
//   CONCAT     -> arm_compute::NEConcatenateLayer, ported from concat.cpp's
//                 PLATFORM_IMPL(concat, ENGINE_ARM) (empty inputs dropped, a
//                 rank-0 input staged as a [1] vector, a single non-empty
//                 input copied); concatLayoutMapping, variadicOperands.
//   SPLIT /    -> arm_compute::NESplit, ported from split.cpp's and
//   UNSTACK       unstack.cpp's PLATFORM_IMPL (identical body: unstack's
//                 outputs are already the squeezed shape the contract
//                 resolved, so no extra reshape step is needed); both via
//                 splitLikeLayoutMapping, variadicResults.
//   PERMUTE /  -> arm_compute::NEPermute, ported from transpose.cpp's
//   TRANSPOSE     PLATFORM_IMPL (ACL's reversed axis order); permuteLayoutMapping.
//   RESHAPE    -> arm_compute::NEReshapeLayer, unifying squeeze.cpp's AND
//                 flatten.cpp's PLATFORM_IMPL under one flat-copy function,
//                 the same way onednnLayoutPrimitives.cpp unifies them (a
//                 Fortran-order flatten declines centrally and runs native);
//                 flatCopyLayoutMapping. Closes a real admission gap:
//                 squeeze.cpp's PLATFORM_CHECK never verified dense row-major
//                 operands even though its PLATFORM_IMPL needs it -- this row's
//                 capability() does (denseRowMajorPair).
//   BROADCAST /-> arm_compute::NETile (ACL has no dedicated broadcast
//   TILE          primitive), ported from broadcast_to.cpp's and tile.cpp's
//                 PLATFORM_IMPL. Both derive their Multiples purely from the
//                 resolved call's own input/output NDArray shapes (no new
//                 central attribute needed); shapeRatioLayoutMapping.
//   STACK      -> arm_compute::NEStackLayer, ported from stack.cpp's
//                 PLATFORM_IMPL verbatim (a dedicated ACL primitive -- no
//                 insert-axis-then-concat trick needed); stackLayoutMapping,
//                 variadicOperands. RowDispatch.cpp's `concatLike` covers
//                 STACK too, so `result.variadicInputs` is set for it (a
//                 dispatch-side concern, not an ACL-side decision).
//   PAD        -> arm_compute::NEPadLayer, ported from pad.cpp's
//                 PLATFORM_IMPL and widened from CONSTANT-only to every
//                 arm_compute::PaddingMode (CONSTANT/REFLECT/SYMMETRIC map
//                 1:1 onto LayoutBoundaryRule); padLayoutMapping. Declines a
//                 runtime pad_value_input (PixelValue is baked in at
//                 configure() time) or mirror_pad's padLinear branch (no
//                 confirmed REFLECT/SYMMETRIC parity) -- see capability().
//   REVERSE    -> arm_compute::NEReverse, ported from reverse.cpp's
//                 PLATFORM_IMPL but collapsed into one call across every
//                 axis (the per-axis temp-tensor chain was never required by
//                 the API); reverseLayoutMapping. Declines a runtime
//                 axes_input (no established pattern for re-populating
//                 NEReverse's axis ITensor from a second runtime operand
//                 inside run()) -- see capability().
//   SLICE      -> arm_compute::NESlice (unit stride, no shrink) or
//                 arm_compute::NEStridedSlice (otherwise), chosen per call
//                 from the resolved window, not from which op produced it.
//                 One row (sliceLayoutMapping, registered twice as
//                 "acl_slice" and "acl_strided_slice") covers BOTH
//                 slice.cpp's BEGIN_SIZE and strided_slice.cpp's
//                 MASKED_BEGIN_END_STRIDE conventions, ported from both
//                 PLATFORM_IMPLs. Unlike PAD/REVERSE, needs NO runtime-
//                 operand index: LayoutContract.cpp's own readFixedValues
//                 only ever bakes a constant source or a declared shape-
//                 value input for begin/end/size/strides (they determine the
//                 output shape, so a non-constant value would already mean
//                 a different plan), so slice_begin/slice_end/slice_stride/
//                 slice_output_axis are always fully resolved -- masks and
//                 all -- by the time a ResolvedProgramCall exists. Declines
//                 a new axis (slice_output_axis's kept-axis count below the
//                 output rank -- no NESlice/NEStridedSlice form inserts a
//                 dimension), rank > 4 (both functions' own documented
//                 limit), and a zero-extent output (a begin==end dense axis;
//                 no ACL TensorInfo/Dimensions form for an empty dimension,
//                 unlike the native op's own empty-output early return -- a
//                 gap a parity-test review surfaced before it could crash on
//                 real hardware).
// Admission for every row is armOperandRejection with AclStorageClass::FLOAT (RESHAPE and the
// identity copy: AclStorageClass::MOVEMENT; armcomputeUtils.h), UNIT_INNER_C layout (the
// default), on every real operand. Axis-taking rows
// read the resolved call's "axis" attribute (LayoutContract::axis); ACL's
// axis order is reversed (innermost first), so the ACL axis is
// rank - 1 - axis, exactly as every hand file already computes it.
//
// STACK/PAD/REVERSE's central attributes (paddings/pad_mode/pad_constant/
// pad_value_input/pad_linear for PAD; axes/axes_input for REVERSE;
// variadicInputs for STACK) are wired through RowDispatch.cpp, verified
// PASS on cpu/cuda/vulkan; this file's own rows above are the ACL side of
// that wiring.
//
// SLICE: RowDispatch.cpp's LAYOUT case projects slice_begin/slice_end/
// slice_stride/slice_output_axis (the central decode in LayoutContract.cpp
// resolves them -- see the SLICE entry above and LayoutRegionMapping.h's
// sliceLayoutMapping doc comment for the exact read); no dispatch work
// remains for it.
//
// concat.cpp/split.cpp/unstack.cpp/transpose.cpp/squeeze.cpp/flatten.cpp/
// broadcast_to.cpp/tile.cpp/stack.cpp/pad.cpp/reverse.cpp/slice.cpp/
// strided_slice.cpp are DELETED: the rows above are their only
// (descriptorHash, ENGINE_ARM) registration now. Correctness relies on
// AclDerivedDelegationParityTest's bit-exact comparison against the native
// CPU op (run on whatever backend the test host actually has), the same as
// every other derived row in this repo.
#include "armcomputeUtils.h"

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

kernelspec::VendorPrimitive& aclLayoutPrimitive();

// CAST/1, from == to only (identity/stop_gradient/assign's same-storage-type
// passthrough -- every IDENTITY-category row's signature binds all of its
// operands to one shared storage type, KernelSpecBuiltinRegistration.h's
// builtinNativeFloatSignature/builtinIntegerSignature/builtinBoolSignature,
// so describeCast's (from, to) pair is always equal for these rows): the same
// arm_compute::NECopy this file's copyRun() runs, reached here through
// CAST/1, since identity/stop_gradient/assign dispatch through
// RowProgramKind::CAST (RowDispatchSelect.cpp's metaForwardedInput/
// describeCast), never RowProgramKind::LAYOUT.
kernelspec::VendorPrimitive& aclCastPrimitive();

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_ARMCOMPUTE_ACLLAYOUTPRIMITIVES_H
