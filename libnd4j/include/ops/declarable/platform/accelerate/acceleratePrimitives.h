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
// Apple Accelerate framework - composed delegation builder primitives (ADR-0159 Section 3a).
//
// One VendorPrimitive subclass PER ACCELERATE PRIMITIVE KIND (never per op): a vForce unary-math
// map, a vDSP binary map, a vDSP / BLAS reduction, a vDSP activation (relu, clamp, tanh), a vDSP
// sort, an index reduction, a layout reverse, a copy, a BNNS convolution, a BNNS pooling, a vDSP
// fill and the BLAS contractions. Every DelegatedOp row built in accelerateOps.cpp names one of
// these and differs only in its ProgramApiMapping (op, storage type, literal). No class here
// decodes an op name, an iArg or a tArg: every parameter comes from ResolvedProgramCall attributes
// (callInts/callReals/callText) or from the mapping's own `entry` string, exactly as
// DelegationBackend.h requires.
//
// ADR-0184: Accelerate's delegation is the list of ops the vendor implements. Each row runs ONE
// vDSP / vForce / BLAS / BNNS function per result (a vendor call that must be staged -- an operand
// copy into an in-place vendor call, a per-output-element loop of one function -- is translation,
// not a second operation). An op whose Accelerate form chains several vendor calls, finishes in
// native code, or is a hand loop (sigmoid, silu, elu, selu, softplus, hardsigmoid, softsign, leaky
// relu and the activation gradients; product, max / min, norm_max, logsumexp and variance / stdev
// reductions; cumsum / cumprod; softmax, layer_norm and batchnorm; concat, pad and tile) is not
// on the Accelerate list: the central dispatcher runs it elsewhere.
//
// No row here is a CONTRACT_EPILOGUE/1 row and none names an epilogue profile: Accelerate's BNNS
// convolution reads its bias as an ordinary CONVOLUTION/1 operand (the same way native does), as
// part of the one BNNS convolution filter.
//
// UNVERIFIED: this host has no Apple toolchain. Every vDSP/vForce/BNNS call signature below is
// carried over verbatim from the hand-written Accelerate helpers these primitives replace (see the
// accelerateOps.cpp header for the file-by-file provenance of each primitive).

#ifndef SD_ACCELERATE_PRIMITIVES_H
#define SD_ACCELERATE_PRIMITIVES_H

#include <array/NDArray.h>
#include <graph/dispatch/DelegationBackend.h>
#include <graph/kernelspec/ConvolutionContract.h>
#include <graph/kernelspec/OrderRegionMapping.h>

#include <cstdint>

#include "accelerateUtils.h"

namespace sd {
namespace ops {
namespace platforms {
namespace accelerate {

using kernelspec::DelegationArtifactCache;
using kernelspec::ResolvedProgramCall;
using kernelspec::StatefulVendorPrimitive;
using kernelspec::VendorPrimitive;

// ─── ELEMENTWISE/1 UNARY_MATH: vForce unary transcendental/exact map ───────────────────────────
// Entries: accelerate.elementwise/{vforce_exp,vforce_log,vforce_expm1,vforce_log1p,vforce_sin,
// vforce_cos,vforce_tan,vforce_asin,vforce_acos,vforce_atan,vforce_sinh,vforce_cosh,vforce_asinh,
// vforce_acosh,vforce_atanh,vforce_rint,vdsp_square}_{f32,f64}. One call per `entry` over the whole
// buffer; the function pair (float, double) is selected once by `entry` and cached, never branched
// on dtype inside run() beyond picking which half of the pair to call.
class AccelerateUnaryMathPrimitive final : public VendorPrimitive {
 public:
  const char* name() const override { return "accelerate.unaryMath"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping& mapping) const override {
    return {"unary_op"};
  }
  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override;
  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override;
};

// ─── ELEMENTWISE_BINARY/1: vDSP exact arithmetic + vDSP min/max picks + vForce Pow ─────────────
// Entries: accelerate.elementwise_binary/{vdsp_add,vdsp_sub,vdsp_mul,vdsp_div,vdsp_max,vdsp_min,
// vforce_pow}_{f32,f64}. vdsp_max/vdsp_min (undocumented NaN/tie rule) run on every call and the
// native fix-up (VendorNativeFixup.h) recomputes every element whose pick is not provably native's
// (they replace comparison.cpp's deleted maximum/minimum PLATFORM_IMPL/PLATFORM_CHECK pairs).
class AccelerateBinaryMathPrimitive final : public StatefulVendorPrimitive {
 public:
  const char* name() const override { return "accelerate.binaryMath"; }
  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// ─── ELEMENTWISE/1 ACTIVATION: RELU / CLAMP / TANH ──────────────────────────────────────────────
// One Accelerate function per row: RELU is vDSP_vthr, CLAMP is vDSP_vclip over the call's own bounds
// (the literal bounds of a static clamp -- relu6's [threshold, 6], a tArg-bound clipbyvalue's
// [left, right] -- or the bound operands of a runtime-bound clip_by_value, whose inverted or [0, 0]
// pair declines) and TANH is
// vvtanh. Every row runs on every element at the vendor's accuracy; TANH is an
// approximate-transcendental row (a report fact). Activations whose Accelerate form is a
// chain of several vDSP / vForce calls or ends in a native loop (sigmoid, silu, elu, selu, softplus,
// hardsigmoid, softsign, leaky relu) have no row. Entries:
// accelerate.elementwise/{vdsp_relu,vdsp_clamp_relu6,vforce_tanh}_{f32,f64}.
class AccelerateActivationPrimitive final : public StatefulVendorPrimitive {
 public:
  const char* name() const override { return "accelerate.activation"; }
  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// ─── REDUCE/1: vDSP_sve, vDSP_meanv, cblas_?asum, cblas_?nrm2 ───────────────────────────────────
// One Accelerate function per row, over the whole buffer into a scalar. Entries:
// accelerate.reduce/{vdsp_sum,vdsp_mean,cblas_asum,cblas_nrm2}_{f32,f64}. reduce_norm1 /
// reduce_norm2 are reducePreMapRegionMapping(SUM, ABS, IDENTITY) / (SUM, SQUARE, SQRT) rows -- the
// same (monoid, finalize) shape cuDNN's own reduce_norm1 / reduce_norm2 rows share
// (cudnnPrimitives.h) -- read centrally via the "reduce_premap" attribute. A reduction Accelerate
// has no single function for has no row: the product (a hand loop), max / min and max of |x| (an
// explicit NaN-first scan, because vDSP_maxv / minv document no NaN position), logsumexp (vDSP_maxv,
// vForce exp, vDSP_sve and vForce log chained) and the MOMENTS-based variance / stdev (native folds
// one Chan/Welford pass; vDSP_meanv followed by a second pass over the centered squares is a
// different association) run elsewhere.
class AccelerateReducePrimitive final : public StatefulVendorPrimitive {
 public:
  const char* name() const override { return "accelerate.reduce"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping&) const override {
    return {"reduce"};
  }
  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// ─── REDUCE/1 index output (ARGMAX/ARGMIN): vDSP_maxvi/vDSP_minvi ──────────────────────────────
// ADR-0159 G16. Ported from comparison.cpp's Context-bound PLATFORM_IMPL(argmax/argmin,
// ENGINE_ACCELERATE): vDSP_maxvi/vDSP_minvi (F32) and vDSP_maxviD/vDSP_minviD (DOUBLE) scan the
// WHOLE flattened buffer and return one index -- there is no per-axis vDSP index-reduction entry
// point, so unlike cuDNN/ACL's single-reduced-axis primitives, this one only admits the full-array
// case (every axis reduced, output a scalar), exactly the restriction comparison.cpp's own
// PLATFORM_CHECK already enforced via accelerateFullIndexReduction. comparison.cpp's argmax/argmin
// stay UNCHANGED for eager (non-DSP) execution. Entries: accelerate.index_reduce/{argmax,argmin}_{f32,f64}.
class AccelerateIndexReducePrimitive final : public VendorPrimitive {
 public:
  const char* name() const override { return "accelerate.index_reduce"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping& mapping) const override {
    return {"axes"};
  }
  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override;
  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override;
};

// ─── FILL/1: vDSP_vfill ─────────────────────────────────────────────────────────────────────────
// Entries: accelerate.fill/vdsp_fill_{f32,f64}.
class AccelerateFillPrimitive final : public VendorPrimitive {
 public:
  const char* name() const override { return "accelerate.fill"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping& mapping) const override {
    return {"value"};
  }
  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override;
  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override;
};

// ─── LAYOUT/1: REVERSE ──────────────────────────────────────────────────────────────────────────
// ONE vDSP_vrvrs over the flattened buffer for a reverse of every axis with no runtime axes operand
// (the restriction utilities.cpp's deleted hand pair already enforced off the EAGER-only
// kernelspec::describeEagerLayoutContract) -- this primitive reads the SAME facts off the resolved
// call's central LAYOUT/1 attributes (reverseLayoutMapping, LayoutRegionMapping.h) instead, so the
// identical vDSP body also runs for DSP-graph calls, not only eager ones. Concat, pad and tile have
// no row: vDSP has no single function for them (each deleted hand body was several vDSP / cblas
// calls assembling one result). Entries: accelerate.layout/accelerate_reverse_{f32,f64}.
class AccelerateLayoutPrimitive final : public VendorPrimitive {
 public:
  const char* name() const override { return "accelerate.layout"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping& mapping) const override;
  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override;
  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override;
};

// ─── CAST/1: identity (from == to) flat copy via cblas_?copy ──────────────────────────────────
// Ported from the (deleted) blas_extra.cpp PLATFORM_IMPL/CHECK(assign, ENGINE_ACCELERATE): a
// same-shape, same-dtype assign(x, y) is exactly a CAST/1 row whose `from` and `to` are identical
// (projectCastRegion/castDelegateMapping/decodeCastRegion, RowDispatch.h -- "a cast never
// broadcasts", so the broadcasting assign(x, y) form this primitive does NOT cover keeps running
// the generic op, exactly as the deleted hand CHECK's own isSameShape(x, z) requirement already
// restricted it to). Entries: accelerate.cast/accelerate_identity_copy_{f32,f64}.
class AccelerateCastPrimitive final : public VendorPrimitive {
 public:
  const char* name() const override { return "accelerate.cast"; }
  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override;
  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override;
};

// ─── ELEMENTWISE_BINARY/1 IDIOM AXPY: cblas_?axpy / catlas_?axpby ──────────────────────────────
// Entries: accelerate.elementwise/cblas_axpy_{f32,f64}[_scale_operand]. z = a * y + x (native's
// pairwise::Axpy, params[0] * d1 + d2 in Z), the recipe the deleted axpy.cpp hand file used; the
// scale is the region's bound idiom_scalar, or element 0 of API operand 2 (idiom_scalar_operand).
// Dense C x, y, z of one shape (FULL/FULL), FLOAT32 or DOUBLE. One vendor function per call: z aliasing x runs
// cblas_?axpy alone; any other z is first staged with y by a native copy (the in-place operand
// catlas_?axpby reads, not a second vendor operation) and catlas_?axpby runs once.
class AccelerateAxpyPrimitive final : public StatefulVendorPrimitive {
 public:
  const char* name() const override { return "accelerate.axpy"; }
  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// ─── CONTRACT/1: cblas_sgemm/dgemm bare GEMM (rank 2/3 contract presentation, alpha=1, beta=0) ──
// Ported from the (deleted) matmul.cpp's "same rank >= 2, c-contiguous" branch, reached via
// ContractRegion.h's eagerContractMapping instead of a bespoke PLATFORM_IMPL/PLATFORM_CHECK pair
// (ADR-0159 Section 3a: denseContractMapping is the GRAPH-lane-only
// CONTRACT/1 mapping; eagerContractMapping is the eager counterpart this row needs, and
// is reachable once a plain alpha=1/beta=0 GEMM's epilogue graph is recognised as bare-input by
// RowDispatch.cpp). No OperandBinding is attached to either input: cblas takes CBLAS_TRANSPOSE
// directly (the "preferred, no copy" option DelegationBackend.h documents for transposedLastTwo),
// so capability() requires full C-contiguity of the operand AS STORED (matching the removed
// PLATFORM_CHECK's accelerateUtils::isContiguous calls) and run() reads the "transpose" attribute
// itself instead of permuting a view.
//
// contract_presentation: the central executor reshapes every
// contraction operand to rank 2 [rows, cols] (batch 1) or rank 3 [b, rows, cols] (b in {1, batch},
// b == 1 meaning that operand is SHARED/broadcast across the batch -- a rank-2 weight against a
// batched activation arrives here as [1, K, N]). capability()/run() read this presentation directly
// off the NDArrays (never the input_shape_* attributes, which describe the raw pre-reshape
// operands) and run() steps a shared operand's pointer by 0 per batch index instead of advancing it
// -- a technique cblas's explicit per-call pointer arguments make straightforward and exact, unlike
// a vendor batched-GEMM call whose own broadcast semantics this host cannot verify (see
// MpsMatmulPrimitive in mps_blas.mm, which declines the asymmetric-batch case for that reason).
//
// rank1 x rank1 (dot), rank2 x rank1 / rank1 x rank2 (gemv) and batched_gemm's operand-list
// convention are NOT covered by this bare CONTRACT/1 row (RowDispatch's "ordinary" addressing check
// only matches a physically rank>=2 operand) and now run on native BLAS instead of Accelerate's
// cblas_sdot/cblas_sgemv -- a speed-only narrowing (ADR-0159 B9), not a correctness regression,
// exactly like the Pow scalar-broadcast narrowing transcendental.cpp's header already documents.
//
// No CONTRACT_EPILOGUE/1 row: cblas_sgemm/dgemm's own alpha/beta parameters could honestly serve a
// LINEAR-only epilogue row (an epilogue profile with appliesAfterLinear=true), exactly as
// MPSMatrixMultiplication's do for MpsMatmulPrimitive in mps_blas.mm, but this backend registers
// only the bare alpha=1/beta=0 row.
class AccelerateMatmulPrimitive final : public VendorPrimitive {
 public:
  const char* name() const override { return "accelerate.matmul"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping& mapping) const override {
    return {"transpose"};
  }
  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override;
  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override;
};

// ─── POOL/1: BNNS max/average pooling (rank 2 spatial, forward only) ──────────────────────────
// windowRegionMapping's `types` accumulator slot reads
// `tuple.compute`, so a POOL/1 row resolves. capability()/run() decode the call's WindowRegion (RowDispatch.h) and bridge it
// into a kernelspec::ConvolutionContract (poolingContractFromRegion, acceleratePrimitives.cpp) so
// this primitive can call the EXISTING accelerateUtils::bnnsPooling2dForward/Rejection unchanged --
// no new BNNS descriptor code, no re-guessed field mapping. Ported from the deleted pooling2d.cpp's
// PLATFORM_IMPL/PLATFORM_CHECK pairs for maxpool2d and avgpool2d (both call the same two BNNS
// functions already); the bridge only translates WindowRegion's resolved geometry into the exact
// ConvolutionContract fields those functions read (kernel/stride/padBefore, isNCHW, avgPoolIncludePad
// -- the "exclude_pad" literal's polarity is inverted from windowRegionMapping's own `includePad`
// tuple field, confirmed by reading its exact construction in RowDispatch.cpp). No depthwise, no
// backward: POOL/1's own `backward` tuple field is false for every row this primitive serves.
class AcceleratePoolingPrimitive final : public StatefulVendorPrimitive {
 public:
  const char* name() const override { return "accelerate.pooling"; }
  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// ─── CONVOLUTION/1: BNNS convolution (rank 2 spatial, forward only, non-depthwise) ─────────────
// Same central fix and WindowRegion -> ConvolutionContract bridge as AcceleratePoolingPrimitive
// above, now calling the EXISTING accelerateUtils::bnnsConvolutionForward/Rejection (which already
// repacks ANY wFormat into BNNS's OIHW via convolutionWeightsToFormat1 -- unlike cuDNN's own
// composed-builder CONVOLUTION/1 row (cudnnPrimitives.cu, read for the region.roles[0]/[1]/[2] =
// data/weights/bias input-index convention this primitive mirrors), this one does NOT need to
// decline a non-canonical weight layout). Declines depthMultiplier != 0 (depthwise has a distinct
// weights layout and its own DEPTHWISE_IM2COL_GEMM expansion, not covered here) and anything
// decodeWindowRegion/the bridge itself declines. Two rows share this primitive with empty bindings
// (conv2d's own bias is an ORDINARY operand at region.roles[2], read directly by the one BNNS
// convolution filter): one with a bias operand, one without. Ported from the
// (surgically edited, not deleted) conv2d.cpp's conv2d PLATFORM_IMPL/PLATFORM_CHECK pair.
// conv2d_bp (CONV_IM2COL_GEMM_BP) is also served here: capability()/run() branch on
// region.forwardOnly() and call the new accelerateUtils::bnnsConvolutionBackward/Rejection, which
// runs BNNSFilterApplyBackwardBatch on the SAME BNNSFilter layout the forward call above builds
// (Apple's Accelerate docs list it as a "Backpropagation Function" operating on the identical
// BNNSFilter opaque type BNNSFilterApply/BNNSFilterCreateLayerConvolution use, not a separate
// training-only filter type). conv2d.cpp's hand PLATFORM_IMPL/PLATFORM_CHECK pair (which always
// declined -- a dead CHECK, not a real row) is deleted.
class AccelerateConvolutionPrimitive final : public StatefulVendorPrimitive {
 public:
  const char* name() const override { return "accelerate.convolution"; }
  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// conv1d / depthwise_conv2d: both share AccelerateConvolutionPrimitive too.
// accelerateUtils.h documents bnnsConvolutionForward/Rejection as "the BNNS convolution
// path shared by conv1d / conv2d / depthwise_conv2d" -- the vendor call is generic; this
// primitive's capability()/run() read `region.expansion` (WindowRegion's own field, RowDispatch.h:
// "every vendor primitive reads region.expansion directly instead of re-deriving an op-kind tag")
// and pass it straight to windowRegionToConvolutionContract, so a DEPTHWISE_IM2COL_GEMM row runs
// the identical bnnsConvolutionForward/Rejection the old depthwise_conv2d.cpp PLATFORM_IMPL called
// directly, and a rank-1 CONV_IM2COL_GEMM row runs the identical call the old conv1d.cpp PLATFORM_IMPL
// called (ConvolutionContract.cpp's calcPadding pins H to 1/0/1 for a rank-1 contract, the same
// reduction conv1d.cpp's own comment described). Only the depthMultiplier-vs-CONV_IM2COL_GEMM
// mismatch is still declined (a CONV_IM2COL_GEMM row with grouped weights is still wrong).
//
// NOTE on the remaining CONVOLUTION/1 / POOL/1 gap: conv3d-family (conv3d/maxpool3d/avgpool3d) and
// depthwise_conv2d_bp stay hand-written/native -- no RANK_3D row and no DEPTHWISE_IM2COL_GEMM_BP
// row is built in this pass; see accelerateOps.cpp's header for the full gap list. conv2d_bp is
// covered (CONV_IM2COL_GEMM_BP, above): BNNSFilterApplyBackwardBatch is a real, documented
// Accelerate C entry point (Apple Developer: "Applying Filters" > "Backpropagation Functions"),
// not the Swift-only BNNS.ConvolutionLayer.applyBackward protocol method.

// ─── ORDER/1: vDSP_vsort / vDSP_vsortD whole-buffer sort (legacy_sort) ─────────────────────────
// delegation-central-gaps G-B opened the ORDER/1 projection (kernelspec::sortRegionMapping);
// utilities.cpp's hand-written legacy_sort PLATFORM_IMPL/CHECK -- the file this gap was reported
// against -- registers here instead, over kernelspec::decodeOrderRegion, ported verbatim from the
// deleted pair's own body: vDSP_vsort(output, n, +-1) in place over a copied (unless already
// aliased) rank-1 buffer. FULL_SORT only (no paired key/value, no TAD axis): Accelerate's vDSP has
// no bitonic-network / TAD-sort primitive to register sortRegionMapping(paired=true)/`tad=true`
// against, the same restriction the deleted hand file's own rankOf()==1 check already enforced, so
// no row for those kinds is built. top_k/in_top_k: no vDSP top-k primitive either, so no
// topkRegionMapping/inTopKRegionMapping row is built -- those two ops stay on the native op body
// (never had an Accelerate hand pair to retire).
//
// Stability is moot for FULL_SORT (no companion payload: swapping two equal elements changes
// nothing observable), but Apple documents no NaN-ordering guarantee for vDSP_vsort -- the same
// "undocumented vendor NaN rule" class as AccelerateBinaryMathPrimitive's vdsp_max/vdsp_min rows and
// AccelerateIndexReducePrimitive's vDSP_maxvi/vDSP_minvi above -- while OrderComparator's native
// rule (OrderContract.h) places NaN at a specific, direction-dependent end and keeps tied keys (+0
// vs -0, NaN vs NaN) in original order. vDSP_vsort is not stable either, so run() places the NaNs at
// native's end itself, sorts only the NaN-free run with vDSP and rewrites that run's zero block in its
// original sign order; no call declines on its values (ADR-0201 Decision 4).
class AccelerateSortPrimitive final : public StatefulVendorPrimitive {
 public:
  const char* name() const override { return "accelerate.order"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping& mapping) const override {
    return kernelspec::orderAttributeReads();
  }
  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// ─── LINALG/1: LAPACK dense linear algebra (linalg.cpp) ────────────────────────────────────────
// One AccelerateLinalgPrimitive per op that is exactly one LAPACK routine per matrix (lu = getrf, cholesky = potrf,
// svd = gesvd) x {FLOAT32, DOUBLE}, each a linalgRegionMapping on accelerate.linalg that admits and runs from
// decodeLinalgRegion(call) alone. No qr / solve / matrix_inverse / matrix_determinant row (several LAPACK calls, or
// a native edit of the LAPACK result) and no log_matrix_determinant row (no LAPACK body).
std::vector<kernelspec::DelegatedOp> accelerateLinalgRows();

// ─── CONTRACT_LIST/1: batched_gemm through looped CBLAS (batch_ops.cpp) ───────────────────────
// ADR-0159 Section 5 G5: one cblas_sgemm/dgemm per pair kernelspec::decodeContractListRegion names,
// column-major with lda/ldb = the stored row counts, over 'f'-packed operands; FLOAT32 and DOUBLE
// rows on accelerate.matmul. Replaces the hand PLATFORM_IMPL/CHECK(batched_gemm, ENGINE_ACCELERATE).
std::vector<kernelspec::DelegatedOp> accelerateBatchedGemmRows();

}  // namespace accelerate
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_ACCELERATE_PRIMITIVES_H
