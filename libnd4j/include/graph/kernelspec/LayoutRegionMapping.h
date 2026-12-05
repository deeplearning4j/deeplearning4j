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

#ifndef LIBND4J_KERNELSPEC_LAYOUTREGIONMAPPING_H
#define LIBND4J_KERNELSPEC_LAYOUTREGIONMAPPING_H

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>

// LAYOUT/1 (ADR-0159): the pure index-remapping / data-movement region every
// PERMUTE/TRANSPOSE/RESHAPE/CONCAT/SPLIT/STACK/UNSTACK/TILE/PAD/REVERSE/
// BROADCAST/space-batch-depth op shares (LayoutExpansion, KernelSpec.h),
// already fully decoded by the existing LayoutContract (LayoutContract.h/.cpp
// -- axis, permutation, chunkExtents, multiples, axes, flatCopy, every field
// a hand-written PLATFORM_IMPL currently reads via
// kernelspec::describeEagerLayoutContract). This header is the vendor-facing
// convenience builder ScanFillRegionMapping.h's doc comment calls out as
// missing for this family: it shapes an already-resolved LayoutContract
// field set into a declarative ProgramApiMapping a vendor's own DelegatedOp
// table registers, the same relationship scanRegionMapping/fillRegionMapping
// have to RowDispatch.cpp's PREFIX_SCAN/FILL dispatch cases.
//
// This header covers the FIXED-ARITY LAYOUT sub-kinds (one data input, one
// output): PERMUTE, TRANSPOSE, RESHAPE-family aliases (SQUEEZE, the FLATTEN
// pair -- RESHAPE/EXPAND_DIMS themselves are dead code on oneDNN, see
// onednnLayoutPrimitives.cpp), AND the two variadic-arity sub-kinds, CONCAT
// (N data inputs) and SPLIT/SPLIT_V/UNSTACK (N outputs) -- ADR-0159 G6.
// The variadic builders set
// ProgramApiMapping::variadicOperands / variadicResults (KernelTemplates.h)
// instead of a literal operand/result permutation: RowDispatch.cpp's
// resolveProgramRegionMapping binds every actual operand/result for a given
// call in call order when the flag is set, and dispatchProgramMetadata's new
// LAYOUT case builds the region's `.inputs`/`.outputs` with the real,
// per-call-varying count (dispatchInputOf/dispatchOutputOf over
// LayoutContract::dataSrcs / outSlots). A vendor registers exactly one
// uniform binding (DelegationBackend.h's chain()/admitSlots apply it to
// every actual slot) instead of one binding per fixed index.
//
// ADR-0159 (the SmolDocling patch-embed regression): every builder below
// passes the FULL per-operand shape/strides/order
// through (the same "input_shape_0"/"input_strides_0"/"input_order_0"
// convention scanRegionMapping already uses), so a vendor can bind
// DelegationBackend.h's new denseInDeclaredOrder() adapter to decline a
// non-dense call centrally instead of a vendor-local bypass/dup() -- see that
// adapter's own doc comment for the regression this replaces.
namespace sd {
namespace kernelspec {

// PERMUTE/TRANSPOSE: output dimension d reads input dimension
// permutation[d] (LayoutContract::permutation, already normalized the way
// permute.cpp/transpose.cpp each normalize it). `expansion` is
// LayoutExpansion::PERMUTE or LayoutExpansion::TRANSPOSE -- the two share
// this builder because both resolve the identical coordinate math
// (LayoutContract's own comment: "TRANSPOSE never sets viewResult even
// though it shares PERMUTE's coordinate math"); a vendor registers one row
// per expansion value it actually implements, since their eager fast paths
// (the same-buffer view early return) differ.
ProgramApiMapping permuteLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                       DataType storage, LayoutExpansion expansion,
                                       ProgramRoute route = ProgramRoute::DELEGATE);

// RESHAPE-family aliases that perform a real flat copy: SQUEEZE, FLATTEN,
// FLATTEN_2D, and (KernelSpecOpTable.cpp's own "reshape"/"expand_dims" rows)
// RESHAPE and EXPAND_DIMS themselves are all registered through this
// builder, sharing LayoutContract.cpp's RESHAPE case (a view, never a copy,
// when the shape-only alias is safe -- see that case's own viewResult
// comment). `fortranOrderFlatten` is meaningful only for FLATTEN
// (LayoutContract's own field is false for every other alias).
ProgramApiMapping flatCopyLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                        DataType storage, LayoutExpansion expansion,
                                        ProgramRoute route = ProgramRoute::DELEGATE);

// CONCAT: N data inputs -> 1 output (N decided per call, never at
// registration). The vendor reads each actual input's shape/strides/order
// directly off its own NDArray (DelegationBackend.h's AdapterQuery/
// OperandAdapter already work this way; onednnLayoutPrimitives.cpp's
// capability()/run() never read a central "input_shape_i" attribute), so
// this mapping carries only the single call-wide scalar every input/output
// shares: `axis` (LayoutContract::axis, the same normalized axis
// concat.cpp's existing PLATFORM_IMPL already reads via
// describeEagerLayoutContract). `denseInDeclaredOrder()` (or any other
// adapter) is bound once, uniformly, across every actual input -- see
// DelegationBackend.h's chain()/admitSlots.
ProgramApiMapping concatLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                      DataType storage, ProgramRoute route = ProgramRoute::DELEGATE);

// SPLIT / SPLIT_V / UNSTACK: 1 data input -> N outputs (N decided per call).
// Mirrors concatLayoutMapping with variadicResults instead of
// variadicOperands. `chunk_extents` (LayoutContract::chunkExtents) is the
// per-output axis extent SPLIT_V reads explicitly and SPLIT/UNSTACK compute
// uniformly -- decoded once centrally either way, never re-derived by a
// vendor from iArgs.
ProgramApiMapping splitLikeLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                         DataType storage, LayoutExpansion expansion,
                                         ProgramRoute route = ProgramRoute::DELEGATE);

// BROADCAST / TILE: 1 data input -> 1 output, no expansion-specific
// attribute beyond fixedArityLayoutEnvelope's own per-operand
// shape/strides/order pass-through (RowDispatch.cpp's LAYOUT case emits
// "input_shape_0"/"output_shape_0" etc. for every fixed-arity row
// unconditionally, not only for the whitelisted expansions that also get an
// extra attribute). Both broadcast_to.cpp and tile.cpp's existing
// PLATFORM_IMPL already derive their ACL `Multiples` purely from
// input_shape_0/output_shape_0 (TILE: multiples[d] = outputShape[d] /
// inputShapes[0][d]; BROADCAST: the same division after left-padding the
// input shape with leading 1s for a rank-mismatched numpy-style broadcast),
// so no new central decode is required for either -- unlike PAD/REVERSE,
// which need their own padAxes/boundary/padConstant or axes attributes,
// emitted by RowDispatch.cpp's LAYOUT case's own PAD/REVERSE branches (see
// padLayoutMapping/reverseLayoutMapping below).
ProgramApiMapping shapeRatioLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                          DataType storage, LayoutExpansion expansion,
                                          ProgramRoute route = ProgramRoute::DELEGATE);

// STACK: N data inputs -> 1 output (N decided per call, like CONCAT, which
// it mirrors exactly). RowDispatch.cpp's `concatLike` now covers both CONCAT
// and STACK (dispatchProgramMetadata's LAYOUT case sets
// `result.variadicInputs = concatLike;` where
// `concatLike = expansion == CONCAT || expansion == STACK`), so STACK reads
// the same `axis` scalar CONCAT does -- a vendor inserts a new size-1 axis
// at `axis` before concatenating, rather than concatenating along an
// existing one.
ProgramApiMapping stackLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                     DataType storage, ProgramRoute route = ProgramRoute::DELEGATE);

// PAD: 1 data input -> 1 output, fixed arity. RowDispatch.cpp's LAYOUT case
// now emits, for LayoutExpansion::PAD:
// `paddings` (flattened (rank,2) before/after pairs, LayoutContract::padAxes),
// `pad_mode` (LayoutContract::boundary, the LayoutBoundaryRule enum value),
// `pad_constant` (REALS; LayoutContract::padConstant), `pad_value_input`
// (LayoutContract::padValueInput -- the runtime fill-value operand's index
// in dataSrcs, or -1 when the fill value is a host constant), and
// `pad_linear` (LayoutContract::padLinear, mirror_pad's own scalar/vector
// branch flag). A vendor's capability() reads all five and declines whatever
// combination it cannot serve (e.g. a runtime pad_value_input, since most
// vendor pad primitives bake the fill value in at configure/plan time).
ProgramApiMapping padLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                   DataType storage, ProgramRoute route = ProgramRoute::DELEGATE);

// REVERSE: 1 data input -> 1 output, fixed arity. RowDispatch.cpp's LAYOUT
// case now emits, for
// LayoutExpansion::REVERSE: `axes` (LayoutContract::axes, normalized/sorted/
// deduped host-constant axis list) and `axes_input` (LayoutContract::
// axesInput -- the runtime axes operand's index in dataSrcs, or -1 when
// `axes` is already a host constant and this is empty). A vendor's
// capability() declines a runtime axes_input it cannot serve.
ProgramApiMapping reverseLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                       DataType storage, ProgramRoute route = ProgramRoute::DELEGATE);

// SLICE: 1 data input -> 1 output, fixed arity. Covers BOTH slice.cpp
// (LayoutSliceArgs::BEGIN_SIZE) and strided_slice.cpp
// (LayoutSliceArgs::MASKED_BEGIN_END_STRIDE) under the single
// LayoutExpansion::SLICE value LayoutContract.cpp already resolves both
// through (the BEGIN_SIZE/MASKED_BEGIN_END_STRIDE distinction lives in
// KernelSpecOpTable.cpp's per-row `layoutSliceArgs`, resolved before
// LayoutContract runs -- a ResolvedProgramCall never needs to know which
// convention produced its windows).
//
// Unlike PAD/REVERSE, SLICE needs no runtime-operand index field. Read
// LayoutContract.cpp's own `readFixedValues`/`fixedValueInput` directly (not
// assumed): slice/strided_slice's begin/end/size/strides inputs are either a
// constant source OR a declared shape-value input (their bytes key the
// plan's shape cache, same as split_v's sizes) -- `readFixedValues` returns
// false and the whole row rejects for anything else. Because these values
// are shape-determining (a different begin/end is a different output shape,
// hence a different plan already), there is no free-floating "runtime, not
// baked" case the way PAD's fill value or REVERSE's axes tensor have: by the
// time a ResolvedProgramCall exists, `sliceBegin`/`sliceEnd`/`sliceStride`/
// `sliceOutputAxis` are already fully resolved, masks and all (the five TF
// masks are folded in by the shared `_preprocess_strided_slice` core
// LayoutContract.cpp calls directly -- see its own SLICE case comment).
// `slice_output_axis` carries -1 for an input axis the resolved window
// shrinks away (no output axis). A new axis (an output axis no input axis
// maps to, new_axis_mask) passes LayoutContract.cpp's SLICE case fine --
// `finalShape` already includes it and matches `c.outputShape` -- but
// leaves `slice_output_axis`'s kept-axis count below the output rank; a
// vendor without a rank-inserting slice primitive declines on exactly that
// mismatch in its own capability(), the way armcompute/strided_slice.cpp's
// existing `armStridedSliceExpressible` check already does today.
ProgramApiMapping sliceLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                     DataType storage, ProgramRoute route = ProgramRoute::DELEGATE);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LAYOUTREGIONMAPPING_H
