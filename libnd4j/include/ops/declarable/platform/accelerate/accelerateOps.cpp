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
// Apple Accelerate framework - the composed delegation backend (ADR-0159 Section 3a).
//
// Replaces the per-family DerivedDelegationHelper/DelegationMappedExecutor pattern the (deleted)
// activationsDerived.cpp and reductionsDerived.cpp hand-wrote with ONE declarative list of
// DelegatedOp rows, registered through registerDelegationBackendProvider. No row here decodes an
// op name, an iArg or a tArg; every row is a central ProgramApiMapping (RowDispatch.h /
// ElementwiseBinaryRegion.h / ScanFillRegionMapping.h builders) plus one shared VendorPrimitive from
// acceleratePrimitives.h.
//
// ADR-0184: the list is the ops Accelerate implements, one vDSP / vForce / BLAS / BNNS function per
// row. A row never chains vendor calls, never finishes in a native loop and never carries a native
// callback; an op whose Accelerate form would (the activations sigmoid, silu, elu, selu, softplus,
// hardsigmoid, softsign and leaky relu with their gradients; the product, max / min, max of |x|,
// logsumexp, variance and stdev reductions; cumsum / cumprod; softmax, layer_norm and batchnorm;
// concat, pad and tile) has no row and the central dispatcher runs it elsewhere.
//
// ─── Provenance (file this row's body was lifted from, verbatim) ────────────────────────────────
//   ELEMENTWISE/1 UNARY_MATH (Exp/Log/Expm1/Log1p/trig/rint/square): NEW rows. Exp/Log/Expm1/Log1p/
//     Sin/Cosine/Tan/ASin/ACos/ATan/Sinh/Cosh/ATanh/ASinh/ACosh on ENGINE_ACCELERATE previously had
//     hand-written PLATFORM_TRANSFORM_STRICT_IMPL/CHECK pairs (transcendental.cpp, trigonometric.cpp)
//     that registered via OpRegistrator::registerHelperLegacy on the SAME
//     (LegacyOpFamily::TRANSFORM_STRICT, transform::StrictOps::<Op>, ENGINE_ACCELERATE) slot these 15
//     rows reach through DerivedDelegationLegacyHelper (ADR-0155 Section 9's legacy bridge,
//     DerivedDelegationHelper.cpp's kDerivedLegacyFamilies) -- an EARLIER pass's comment here called
//     this "an architecturally distinct dispatch path... left untouched", but that was never traced
//     against the legacy bridge and was wrong: the two mechanisms target the identical registration
//     key, so the hand-written pair won (registrator.getPlatformHelperLegacy() found it first, DerivedDelegationHelper.cpp
//     recorded the row HAND_WRITTEN and skipped it) and these 15 rows were dead code. Both files are
//     deleted so the rows actually run. rint and square DID have real
//     PLATFORM_IMPL/PLATFORM_CHECK pairs (rounding.cpp, deleted): ported verbatim, exact (no
//     approximateTranscendental).
//   ELEMENTWISE_BINARY/1 (add/subtract/multiply/divide/Pow): add/subtract/multiply/divide ported
//     verbatim from the deleted arithmetic.cpp. Pow ported verbatim from transcendental.cpp (its
//     hand-written Pow PLATFORM_IMPL/PLATFORM_CHECK pair is removed from that file in this same
//     change -- OpRegistrator::registerHelper throws on a duplicate (op, engine) registration, so
//     the old pair and this new row can never coexist).
//   ELEMENTWISE/1 ACTIVATION (RELU/CLAMP(relu6)/TANH): the single-function rows of the deleted
//     activationsDerived.cpp (vDSP_vthr, vDSP_vclip, vvtanh); its sigmoid/silu/elu chains and
//     elementwise.cpp's selu/softplus/hardsigmoid/softsign/lrelu pairs have no row (ADR-0184).
//   REDUCE/1 (sum/mean/norm1/norm2): the single-function rows of the deleted reductionsDerived.cpp
//     (vDSP_sve, vDSP_meanv, cblas_?asum, cblas_?nrm2); its product loop has no row.
//   FILL/1 (fill): ported verbatim from utilities.cpp's accelerateFillConstant/PLATFORM_IMPL(fill);
//     utilities.cpp itself is NOT deleted (legacy_sort stays ORDER/1 and reverse LAYOUT/1, see below),
//     only its fill PLATFORM_IMPL/PLATFORM_CHECK pair is removed in this same change.
//   cumsum/cumprod (PREFIX_SCAN/1), softmax/softmax_bp and the activation gradients: no row. The
//     deleted cumulative.cpp was a hand loop with no vendor call, and the vDSP chains of softmax,
//     softmax_bp, elu_bp, selu_bp, softplus_bp and softsign_bp are several vendor calls assembling
//     one result (ADR-0184).
//   CONTRACT/1 matmul (bare GEMM, contract-presentation rank 2/3, alpha=1, beta=0): ported from the
//     deleted matmul.cpp's "same rank >= 2, c-contiguous" branch via ContractRegion.h's
//     eagerContractMapping, the eager counterpart to denseContractMapping (the GRAPH-lane-only
//     CONTRACT/1 builder, which this row does NOT use -- the two are easy to conflate since both
//     project a CONTRACT/1 semantic, but only eagerContractMapping reaches an eager PLATFORM_IMPL
//     call). No
//     OperandBinding: AccelerateMatmulPrimitive reads the "transpose" attribute directly and passes
//     CBLAS_TRANSPOSE straight to cblas_sgemm/dgemm (the "preferred, no copy" option), so it keeps
//     the removed PLATFORM_CHECK's accelerateUtils::isContiguous requirement instead of a
//     transposedLastTwo/denseC() view. A later central addition reshapes every contraction operand
//     to the executor's own rank 2 [rows,cols] / rank 3 [b,rows,cols] contract presentation (b in
//     {1, batch} marking a SHARED operand); AccelerateMatmulPrimitive's batch loop re-reads a shared
//     operand with a zero pointer step instead of advancing it (acceleratePrimitives.h's class
//     comment has the detail, including why MPS declines that case instead).
//
// ─── NOT ported (kept hand-written), with the missing central fact per ADR-0159 Section 3 ───────
//   batched_gemm: covered (ADR-0159 G5) by the accelerate.matmul CONTRACT_LIST/1 rows
//     (batch_ops.cpp, accelerateBatchedGemmRows) over RowDispatch.cpp's projectContractListRegion;
//     its hand PLATFORM_IMPL/CHECK pair is deleted.
//   matmul's own rank1 x rank1 (dot), rank2 x rank1 / rank1 x rank2 (gemv) cases: the bare
//     CONTRACT/1 row above only matches RowDispatch.cpp's "ordinary"
//     addressing check, which requires the physical operand to already be rank >= 2 -- a true
//     rank-1 operand never gets promoted into that shape for a bare eager mapping, so these cases
//     are not covered by any row and now run on native BLAS instead of Accelerate's
//     cblas_sdot/cblas_sgemv (a speed-only narrowing, ADR-0159 B9, not a correctness regression;
//     deleting matmul.cpp's single PLATFORM_IMPL/PLATFORM_CHECK pair could not keep a partial
//     registration for just these ranks -- OpRegistrator admits one PlatformHelper per (op, engine),
//     same constraint as the Pow/fill conflicts resolved elsewhere in this file).
//   An alpha/beta-scaled or biased matmul (CONTRACT_EPILOGUE/1): still has no vendor-table builder
//     registered for Accelerate in this pass; stays on the bare CONTRACT/1 row's native fallback.
//   maxpool2d, avgpool2d, conv2d (forward, non-depthwise): covered. windowRegionMapping's `types`
//     accumulator slot reads `tuple.compute` for a non-weighted/non-accumulating row (a pool or
//     plain conv), so these rows match. The eager-vs-composed-builder bridging is closed by
//     windowRegionToConvolutionContract (acceleratePrimitives.cpp): it translates decodeWindowRegion's
//     WindowRegion into the exact kernelspec::ConvolutionContract fields the EXISTING
//     accelerateUtils::bnnsConvolutionForward/Rejection and bnnsPooling2dForward/Rejection already
//     read, so neither BNNS function needed to change. See acceleratePrimitives.h's class comments
//     for AcceleratePoolingPrimitive/AccelerateConvolutionPrimitive for the full detail, including
//     the region.roles[0]/[1]/[2] = data/weights/bias convention mirrored from cuDNN's own
//     already-shipped CONVOLUTION/1 primitive (cudnnPrimitives.cu).
//   conv1d, depthwise_conv2d: covered as CONV_IM2COL_GEMM (spatial=1) / DEPTHWISE_
//     IM2COL_GEMM windowRegionMapping rows sharing AccelerateConvolutionPrimitive with conv2d above
//     (addConvolutionRows); the primitive reads region.expansion instead of assuming
//     CONV_IM2COL_GEMM, so it runs the identical accelerateUtils::bnnsConvolutionForward/Rejection
//     call the deleted conv1d.cpp/depthwise_conv2d.cpp PLATFORM_IMPL pairs called directly
//     (accelerateUtils.h documents that call as shared by all three ops). Their hand pairs are
//     deleted along with conv1d.cpp.
//   conv3d/maxpool3d/avgpool3d-family: not covered -- no RANK_3D row built.
//   conv2d_bp: covered. cuDNN's own CONVOLUTION/1 backward row (cudnnOps.cu's CONV_IM2COL_GEMM_BP)
//     is mirrored here: addConvolutionRows' Conv2DBp/Conv2DBiasBp CONV_IM2COL_GEMM_BP rows share
//     AccelerateConvolutionPrimitive with the forward rows above, calling the new
//     accelerateUtils::bnnsConvolutionBackward/Rejection (BNNSFilterApplyBackwardBatch on the SAME
//     BNNSFilter layout the forward bnnsConvolutionForward call builds -- a real, documented
//     Accelerate C "Backpropagation Function", not the Swift-only BNNS.ConvolutionLayer.
//     applyBackward protocol method). conv2d.cpp's hand PLATFORM_IMPL/PLATFORM_CHECK pair (which
//     always declined -- a dead CHECK, not a real row) is deleted. depthwise_conv2d_bp is not
//     covered in this pass -- no DEPTHWISE_IM2COL_GEMM_BP row is built.
//   axpy: covered (ADR-0159 G18 part 2) by the cblas_axpy ELEMENTWISE_BINARY/1 IDIOM
//     rows (addAxpyRows, AccelerateAxpyPrimitive); axpy.cpp's hand-written pair is deleted.
//   Where/select (select.cpp): Where is a true ternary (condition, x, y), outside
//     ELEMENTWISE_BINARY/1's two-tensor-stream shape entirely; no Accelerate change in this pass.
//   reverse (utilities.cpp): covered. LayoutRegionMapping.h's reverseLayoutMapping carries the axes /
//     axes_input attributes RowDispatch.cpp's LAYOUT case projects; the full-reverse, no-runtime-axes
//     restriction the hand file already enforced is the SAME restriction addLayoutRows registers
//     (ONE vDSP_vrvrs, AccelerateLayoutPrimitive in acceleratePrimitives.cpp); its
//     PLATFORM_IMPL/PLATFORM_CHECK pair is deleted from utilities.cpp.
//   pad, tile, concat (select.cpp): no row. vDSP has no single concatenate / pad / tile function:
//     the deleted hand bodies were a vDSP_vfill plus a cblas copy (pad), a copy per repetition
//     (tile) and a copy per operand (concat), several vendor calls assembling one result
//     (ADR-0184); the generic ops run.
//   maximum, minimum: covered by the vdsp_max/vdsp_min ELEMENTWISE_BINARY/1 rows above;
//     comparison.cpp's hand-written pairs are deleted. vDSP_vmax/vDSP_vmin's NaN/tie rule is
//     undocumented, so the rows run on every call and AccelerateBinaryMathPrimitive's native fix-up
//     (VendorNativeFixup.h) recomputes every NaN, +-0-pair and subnormal element with sd_max/sd_min.
//   clipbyvalue (comparison.cpp): covered by AccelerateActivationPrimitive's CLAMP row (see this
//     file's later clipbyvalue bullet). vDSP_vclip runs the documented compare chain; the elements
//     where its NaN pick, its +-0 tie at a zero bound or a flushed subnormal could differ from native
//     are recomputed by the CLAMP native fix-up, NaN per the descriptor's clampNan. Its hand
//     PLATFORM_IMPL/PLATFORM_CHECK pair is deleted.
//   reduce_norm_max (comparison.cpp): no row. Its Accelerate form is cblas_i?amax, which returns an
//     INDEX, plus a native read of that element -- and the NaN-first max(|x|) the row must honor
//     (ADR-0182) is an explicit native scan, because cblas documents no NaN behavior. The hand
//     PLATFORM_IMPL/CHECK pair is deleted; only clipbyvalue remains in comparison.cpp.
//   reduce_logsumexp (statistical_reductions.cpp): no row. The deleted PLATFORM_IMPL chained
//     vDSP_maxv, a vDSP_vsadd shift, vForce exp, vDSP_sve and vForce log -- five vendor calls
//     assembling one scalar (ADR-0184). Its hand PLATFORM_IMPL/PLATFORM_CHECK pair is deleted.
//   reduce_variance, reduce_stdev (statistical_reductions.cpp): no row. Native folds MOMENTS as one
//     sequential Chan/Welford (n, mean, M2) running pass; vDSP has no such primitive, only a
//     two-pass "mean, then sum of squared deviations" association (vDSP_meanv, then
//     vDSP_vsadd/vDSP_vsq/vDSP_sve) that rounds differently and chains several calls. MOMENTS
//     carries no association error-bound exception (ReduceContract.h's
//     reduceMonoidAssociationSensitive routes it to native supply on every lane). Both hand
//     PLATFORM_IMPL/PLATFORM_CHECK pairs are deleted.
//   moments (formerly statistical_reductions.cpp): NOT covered by a composed delegation row, and
//     its hand PLATFORM_IMPL/PLATFORM_CHECK pair is deleted -- it now has no Accelerate platform
//     helper at all and always runs native. "moments" is a reduceOutputs multi-output REDUCTION row
//     (KernelSpecPilots.cpp: output 0 = reduce_mean's plain program, output 1 = reduce_variance's
//     non-bias-corrected MOMENTS program, "each output's value/program/accumulator/dtype comes from
//     its own member row instead") with no body/triple/expansion of its own. RowDispatch.h's own
//     RowDispatch struct carries exactly one ReduceContract/ReduceProgram per call (`ReduceContract
//     reduce;` / `ReduceProgram reduceProgram;`, RowDispatch.h:572,572+4), never one per
//     reduceOutputs entry, and dispatchProgramMetadata's REDUCE case (RowDispatch.cpp) still
//     "projects exactly ONE DispatchProgramMetadata per call" (the delegation-central-gaps G-A
//     report's own coordination note) -- so "moments" structurally cannot resolve any REDUCE/1
//     ProgramApiMapping today, DELEGATE or otherwise, regardless of vendor. Even if it could, the
//     former hand pair's vDSP_meanv + two-pass vDSP_vsadd/vDSP_vsq/vDSP_sve association rounds
//     differently from native's online Chan/Welford (n, mean, M2) fold -- the same reason
//     reduce_variance/reduce_stdev decline above -- so deleting the hand pair loses no proven-exact
//     behavior; native is the correct replacement, not a regression.
//   reduce_max, reduce_min (reductions.cpp): no row. vDSP_maxv/minv document no NaN position, and
//     reduceRegionMapping's central MAX/MIN contract (ADR-0182: the first NaN wins with its exact
//     bits) can only be met by an explicit native scan, which is a native region, not a vendor
//     operation (ADR-0184). The hand pair is deleted.
//     argmax, argmin: covered (ADR-0159 G16, addIndexReduceRows): ONE vDSP_maxvi/minvi, admitted
//     only for an operand the host proves NaN-free.
//   reverse (partial-axis): the one whole-buffer-reverse case reverse.cpp's hand file already served
//     is now addLayoutRows' reverseLayoutMapping row (AccelerateLayoutPrimitive); a partial-axis
//     reverse still has no central attribute distinguishing it and runs native.
//   legacy_sort (utilities.cpp): covered. delegation-central-gaps G-B opened the ORDER/1 projection
//     (dispatchProgramMetadata's `case RowProgramKind::ORDER`, kernelspec::sortRegionMapping) this
//     file's own earlier pass found entirely missing; addOrderRows' vdsp_vsort entries
//     (AccelerateSortPrimitive) run the deleted PLATFORM_IMPL's own vDSP_vsort/vDSP_vsortD body
//     verbatim, admitted only when the host proves the operand NaN-free (vDSP documents no
//     NaN-ordering rule; see AccelerateSortPrimitive's own class comment). No paired/TAD/top_k/
//     in_top_k row: vDSP has no bitonic-network, TAD-axis or top-k primitive to register
//     sortRegionMapping(paired/tad=true) or topkRegionMapping/inTopKRegionMapping against -- the
//     same rank-1-only restriction the deleted hand CHECK already enforced. Its hand
//     PLATFORM_IMPL/PLATFORM_CHECK pair is deleted.
//   lu, cholesky, svd (linalg.cpp): the accelerate.linalg LINALG/1 rows (accelerateLinalgRows), one LAPACK
//     routine per matrix. qr, solve, matrix_inverse, matrix_determinant have no row (several LAPACK calls, or a
//     native edit of the LAPACK result; ADR-0184) and run native.
//   layer_norm, layer_norm_bp, batchnorm (layer_norm.cpp, batchnorm.cpp): no row. The deleted bodies
//     were vDSP_meanv/vDSP_vsadd/vDSP_vsq/vDSP_vsmul/vDSP_vmul/vDSP_vadd sequences per row (and
//     BNNSFilterCreateLayerNormalization, NCHW-only, for batchnorm), several vendor calls assembling
//     one result (ADR-0184). Their hand PLATFORM_IMPL/CHECK pairs and layer_norm.cpp/batchnorm.cpp
//     themselves are deleted; a BNNS normalization filter would be a new row, written and checked on
//     an Apple toolchain.
//   elu_bp, selu_bp, softplus_bp, softsign_bp: no row. Each gradient is a vendor exp / abs / add /
//     square / divide chain finished by a native gradO multiply (ADR-0184); gradients.cpp's
//     hand-written pairs are deleted.
//   sigmoid_bp, tanh_bp, silu_bp: no Accelerate form. Each gradient carries a 1 - s (1 - t * t)
//     cancellation that amplifies any vForce-vs-libm ulp in s or t (the oneDNN forms measured 19 and
//     7 ulp from native at x = 3 and x = 2); native computes the same cancellation with libm, so no
//     reformulation matches it. relu_bp, lrelu_bp, hardsigmoid_bp: the removed pairs were host loops
//     with no vDSP/vForce call, so there is no vendor kernel to express.
//   dot.cpp (legacy reduce3 Dot): no helper. It reused native's thread partition, called cblas_sdot / cblas_ddot once
//     per native chunk and merged the chunk partials natively, so the result was assembled by native code from
//     several vendor results and matched native only up to the in-chunk summation order (ADR-0184). The file and its
//     DECLARE_PLATFORM_REDUCE3 are deleted; reduce3 Dot runs the native op.
//   assign (blas_extra.cpp): covered for the same-shape, same-dtype case. The prior "no central
//     mapping reaches a bare passthrough body" reasoning was right about ELEMENTWISE/1 UNARY_MATH
//     (classifyUnaryMathDispatch truly has no bare-input idiom) but missed CAST/1: assign's
//     KernelSpec row is `.category(IDENTITY)`, body `g.input(1)` (KernelSpecOpTable.cpp), and
//     RowDispatchSelect.cpp's `row->category == KernelCategory::IDENTITY` branch already routes
//     every such row through `describeCast(d, metaForwardedInput(row))` -- MetaOpTable.h's own doc
//     comment states it explicitly ("the INPUT ordinal an IDENTITY or CAST row's output takes its
//     value from... assign forwards input 1"). A same-dtype assign is CAST/1's identity (from ==
//     to) case, which addCastRows' castDelegateMapping rows now serve via AccelerateCastPrimitive
//     (cblas_?copy), mirroring onednnIdiomPrimitives.cpp's OneDnnCastPrimitive (dnnl::reorder)
//     precedent narrowed to the trivial from==to copy. The broadcasting assign(x, y) form (x and y
//     of different shapes) is NOT covered -- CAST/1 "never broadcasts" (RowDispatch.h) -- and keeps
//     running the generic op, the same restriction the deleted hand CHECK's own isSameShape(x, z)
//     check already enforced. Its hand PLATFORM_IMPL/PLATFORM_CHECK pair is deleted from
//     blas_extra.cpp.
//   clipbyvalue (comparison.cpp): covered. The prior "CLAMP has no runtime-bound attribute channel"
//     claim was checked against the wrong code: RowDispatch.cpp's classifyActivationDispatch (the
//     ELEMENTWISE/1 ACTIVATION path CLAMP already resolves through, not a fused-epilogue field)
//     projects `activation_parameters`'s clampLow/clampHigh slots AND a `clamp_bound_inputs`
//     attribute naming which API input(s) carry a DYNAMIC bound, appending that operand to the
//     resolved call's inputs -- exactly the channel onednnOps.cpp's own eltwise_clamp row already
//     reads for this exact op ("this one entry serves ... clip_by_value's select-chain ... never
//     keyed on an op name"). AccelerateActivationPrimitive's CLAMP branch (acceleratePrimitives.cpp)
//     now reads clampLowInput/clampHighInput the same way instead of hardcoding relu6's literal
//     [0, 6]; a STATIC clamp (no dynamic input: relu6 with its threshold, a tArg-bound clipbyvalue)
//     runs the SAME single vDSP_vclip over the literal bounds the call names (offered.clampLow/
//     clampHigh), never over constants of this row, inside the vendor-exact domain. A runtime-bound
//     pair that is no clamp (inverted, or [0, 0]) is declined whole by capability()
//     (kernelspec::resolveValueBakedClamp) and the native op runs it. Its hand
//     PLATFORM_IMPL/PLATFORM_CHECK pair is deleted from comparison.cpp -- OpRegistrator would
//     otherwise shadow the derived row exactly as the deleted fill/pad/tile/concat/reverse/
//     reduce_max/reduce_min hand pairs did.
//
// The rows and tables in this file are plain C++: they compile on any host against a stub of
// Accelerate/Accelerate.h. The vDSP_*/vv*/BNNS entry points acceleratePrimitives.cpp calls are
// Apple-only, so their bodies are UNVERIFIED away from an Apple toolchain.
//

#include "acceleratePrimitives.h"

#include <graph/kernelspec/ContractRegion.h>
#include <graph/kernelspec/ElementwiseBinaryRegion.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/LayoutRegionMapping.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/NormRegion.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/ScanFillRegionMapping.h>
#include <graph/kernelspec/VendorActivationMap.h>
#include <execution/Engine.h>

#include <algorithm>
#include <string>

#include <vector>

namespace sd {
namespace ops {
namespace platforms {
namespace accelerate {

#ifdef HAVE_ACCELERATE

using kernelspec::DelegatedOp;
using kernelspec::delegate;
using kernelspec::DeviceProfile;
using kernelspec::EpilogueActivation;
using kernelspec::ExprOp;
using kernelspec::ElementwisePlacements;
using kernelspec::ReduceFinalizeShape;
using kernelspec::ReduceMonoid;
using kernelspec::ReducePreMap;

namespace {

using kernelspec::fillRegionMapping;

using accelerateUtils::AccelerateFamily;
using accelerateUtils::accelerateEntrySuffix;
using accelerateUtils::accelerateFamilyStorage;

// The compute types the rows below take from the central policies: element-wise rows widen HALF and BFLOAT16
// (WIDEN_HALF_BF16, RowDispatchSelect.cpp), normalization rows use DOUBLE_OR_FLOAT32 (NormContract.cpp) and
// GEMM-lowered rows use the matmul accumulator.
DataType widened(DataType storage) {
  return kernelspec::floatAccumulatorOf(storage, kernelspec::FloatAccumulatorPolicy::WIDEN_HALF_BF16);
}
DataType gemmAccumulator(DataType storage) { return kernelspec::matmulGemmAccumulator(storage, storage, storage); }

AccelerateUnaryMathPrimitive& unaryMathPrimitive() {
  static AccelerateUnaryMathPrimitive primitive;
  return primitive;
}
AccelerateBinaryMathPrimitive& binaryMathPrimitive() {
  static AccelerateBinaryMathPrimitive primitive;
  return primitive;
}
AccelerateActivationPrimitive& activationPrimitive() {
  static AccelerateActivationPrimitive primitive;
  return primitive;
}
AccelerateReducePrimitive& reducePrimitive() {
  static AccelerateReducePrimitive primitive;
  return primitive;
}
AccelerateSortPrimitive& sortPrimitive() {
  static AccelerateSortPrimitive primitive;
  return primitive;
}
AccelerateIndexReducePrimitive& indexReducePrimitive() {
  static AccelerateIndexReducePrimitive primitive;
  return primitive;
}
AccelerateFillPrimitive& fillPrimitive() {
  static AccelerateFillPrimitive primitive;
  return primitive;
}
AccelerateLayoutPrimitive& layoutPrimitive() {
  static AccelerateLayoutPrimitive primitive;
  return primitive;
}
AccelerateCastPrimitive& castPrimitive() {
  static AccelerateCastPrimitive primitive;
  return primitive;
}
AccelerateMatmulPrimitive& matmulPrimitive() {
  static AccelerateMatmulPrimitive primitive;
  return primitive;
}
AcceleratePoolingPrimitive& poolingPrimitive() {
  static AcceleratePoolingPrimitive primitive;
  return primitive;
}
AccelerateConvolutionPrimitive& convolutionPrimitive() {
  static AccelerateConvolutionPrimitive primitive;
  return primitive;
}
AccelerateAxpyPrimitive& axpyPrimitive() {
  static AccelerateAxpyPrimitive primitive;
  return primitive;
}

// ELEMENTWISE_BINARY/1 IDIOM AXPY (ADR-0159 G18 part 2): the axpy KernelSpec row's body
// ADD(MUL(s, y), x), proved by classifyBinaryIdiomBody. One row per storage dtype and per scale
// source (bound tArg/default value, or a one-element tensor operand).
void addAxpyRows(std::vector<DelegatedOp>& ops) {
  const ElementwisePlacements full{kernelspec::ElementwisePlacement::FULL, kernelspec::ElementwisePlacement::FULL};
  for (DataType storage : accelerateFamilyStorage(AccelerateFamily::VECTOR)) {
    const std::string suffix = accelerateEntrySuffix(storage);
    for (bool scaleOperand : {false, true}) {
      const std::string entry = "cblas_axpy" + suffix + (scaleOperand ? "_scale_operand" : "");
      ops.push_back(delegate(kernelspec::binaryIdiomMapping("accelerate.elementwise", entry.c_str(), 1,
                                                            kernelspec::BinaryIdiom::AXPY, storage, full,
                                                            scaleOperand),
                             axpyPrimitive()));
    }
  }
}

// One row per (op, storage dtype) of AccelerateFamily::VECTOR -- the same table
// accelerateUtils::accelerateOperandRule admits.
void addUnaryMathRows(std::vector<DelegatedOp>& ops) {
  struct Entry { ExprOp op; const char* base; bool approximate; };
  static const Entry kEntries[] = {
      {ExprOp::EXP, "vforce_exp", true},     {ExprOp::LOG, "vforce_log", true},
      {ExprOp::EXPM1, "vforce_expm1", true}, {ExprOp::LOG1P, "vforce_log1p", true},
      {ExprOp::SIN, "vforce_sin", true},     {ExprOp::COS, "vforce_cos", true},
      {ExprOp::TAN, "vforce_tan", true},     {ExprOp::ASIN, "vforce_asin", true},
      {ExprOp::ACOS, "vforce_acos", true},   {ExprOp::ATAN, "vforce_atan", true},
      {ExprOp::SINH, "vforce_sinh", true},   {ExprOp::COSH, "vforce_cosh", true},
      {ExprOp::ASINH, "vforce_asinh", true}, {ExprOp::ACOSH, "vforce_acosh", true},
      {ExprOp::ATANH, "vforce_atanh", true}, {ExprOp::RINT, "vforce_rint", false},
  };
  for (const Entry& e : kEntries) {
    for (DataType storage : accelerateFamilyStorage(AccelerateFamily::VECTOR)) {
      const std::string entry = std::string(e.base) + accelerateEntrySuffix(storage);
      ops.push_back(delegate(kernelspec::unaryElementwiseMapping("accelerate.elementwise", entry.c_str(), 1, e.op,
                                                                  storage, widened(storage), e.approximate),
                             unaryMathPrimitive()));
    }
  }
  // square = MUL(x, x) (classifyUnaryMathDispatch's square idiom); exact. Reported as
  // ExprOp::POW/exponent=2.0, unified with cube/reciprocal/rsqrt so
  // `unary_op` alone never collides between idioms -- see classifyUnaryMathDispatch's
  // declaration comment, RowDispatch.h. This row's own vDSP primitive is
  // vDSP_vsq, a dedicated square, not vForce's pow.
  for (DataType storage : accelerateFamilyStorage(AccelerateFamily::VECTOR)) {
    const std::string entry = std::string("vdsp_square") + accelerateEntrySuffix(storage);
    ops.push_back(delegate(kernelspec::unaryElementwiseMapping("accelerate.elementwise", entry.c_str(), 1,
                                                                ExprOp::POW, storage, widened(storage), false,
                                                                /*exponent=*/2.0),
                           unaryMathPrimitive()));
  }
}

void addBinaryMathRows(std::vector<DelegatedOp>& ops) {
  struct Entry { ExprOp op; const char* base; bool approximate; };
  static const Entry kEntries[] = {
      {ExprOp::ADD, "vdsp_add", false}, {ExprOp::SUB, "vdsp_sub", false}, {ExprOp::MUL, "vdsp_mul", false},
      {ExprOp::DIV, "vdsp_div", false}, {ExprOp::POW, "vforce_pow", true},
      // Ordered picks: exact (no rounding), admitted per call against native's pick by the
      // primitive's VendorPickContract (AccelerateBinaryMathPrimitive::capability).
      {ExprOp::MAX, "vdsp_max", false}, {ExprOp::MIN, "vdsp_min", false},
  };
  const ElementwisePlacements full{};  // FULL, FULL (default-constructed)
  for (const Entry& e : kEntries) {
    for (DataType storage : accelerateFamilyStorage(AccelerateFamily::VECTOR)) {
      const std::string entry = std::string(e.base) + accelerateEntrySuffix(storage);
      ops.push_back(delegate(kernelspec::binaryElementwiseMapping("accelerate.elementwise_binary", entry.c_str(), 1,
                                                                   e.op, storage, widened(storage), storage, full,
                                                                   e.approximate),
                             binaryMathPrimitive()));
    }
  }
}

// The Accelerate column of the shared VendorActivationMap.h registry, the one place a surveyed
// activation's exactness is recorded. A row that registry does not mark as covered by Accelerate is a
// registration error, never a silently exact row.
bool accelerateSurveyedApproximate(EpilogueActivation activation) {
  const kernelspec::VendorActivationCoverageRow* row = kernelspec::vendorActivationCoverageOf(activation);
  if (row == nullptr || row->accelerate == kernelspec::VendorActivationExactness::UNSUPPORTED)
    THROW_EXCEPTION(("accelerate.elementwise: activation " + std::to_string(static_cast<int>(activation)) +
                     " has no Accelerate entry in VendorActivationMap.h").c_str());
  return row->accelerate == kernelspec::VendorActivationExactness::APPROXIMATE;
}

// ELEMENTWISE/1 ACTIVATION: the activations Accelerate computes with ONE function (ADR-0184) --
// RELU (vDSP_vthr), CLAMP (vDSP_vclip) and TANH (vvtanh). Sigmoid, silu, elu, selu, softplus,
// hardsigmoid, softsign and leaky relu would each be a chain of vDSP / vForce calls finished by a
// native loop, so they have no row.
void addActivationRows(std::vector<DelegatedOp>& ops) {
  struct Entry { EpilogueActivation activation; const char* base; bool approximate; };
  static const Entry kEntries[] = {
      // RELU/CLAMP exactness is read from the shared registry (ADR-0159 B6 NORM-epilogue survey)
      // rather than a hardcoded `false` literal. The CLAMP row (entry label "vdsp_clamp_relu6",
      // kept from the relu6-only row it replaced) is ONE vDSP_vclip over the call's own bounds: the
      // literal bounds of a static clamp (relu6's [threshold, 6], a tArg-bound clipbyvalue's
      // [left, right]) or the bound operands of a runtime-bound clip_by_value. Exactness is stated
      // per call shape by AccelerateActivationPrimitive::capability(): a static clamp inside the
      // vendor-exact domain, a runtime-bound clamp whose resolved pair is a clamp.
      {EpilogueActivation::RELU, "vdsp_relu", accelerateSurveyedApproximate(EpilogueActivation::RELU)},
      {EpilogueActivation::CLAMP, "vdsp_clamp_relu6", accelerateSurveyedApproximate(EpilogueActivation::CLAMP)},
      {EpilogueActivation::TANH, "vforce_tanh", true},
  };
  for (const Entry& e : kEntries) {
    for (DataType storage : accelerateFamilyStorage(AccelerateFamily::VECTOR)) {
      const std::string entry = std::string(e.base) + accelerateEntrySuffix(storage);
      ops.push_back(delegate(kernelspec::elementwiseRegionMapping("accelerate.elementwise", entry.c_str(), 1, storage,
                                                                   e.activation, e.approximate),
                             activationPrimitive()));
    }
  }
}

// REDUCE/1: the whole-buffer reductions Accelerate computes with ONE function (ADR-0184) --
// vDSP_sve, vDSP_meanv, cblas_?asum and cblas_?nrm2. The product (a hand loop), max / min and max
// of |x| (an explicit NaN-first scan), logsumexp (four chained calls) and the MOMENTS-based
// variance / stdev have no row.
void addReduceRows(std::vector<DelegatedOp>& ops) {
  for (DataType storage : accelerateFamilyStorage(AccelerateFamily::VECTOR)) {
    const char* suffix = accelerateEntrySuffix(storage);
    ops.push_back(delegate(kernelspec::reduceRegionMapping("accelerate.reduce", (std::string("vdsp_sum") + suffix).c_str(),
                                                            1, storage, ReduceMonoid::SUM, ReduceFinalizeShape::IDENTITY),
                           reducePrimitive()));
    ops.push_back(delegate(kernelspec::reduceRegionMapping("accelerate.reduce", (std::string("vdsp_mean") + suffix).c_str(),
                                                            1, storage, ReduceMonoid::SUM,
                                                            ReduceFinalizeShape::DIVIDE_BY_COUNT),
                           reducePrimitive()));
    // reduce_norm1 / reduce_norm2 (ADR-0159 Section 5 G16): replace the
    // deleted hand-written PLATFORM_IMPL/PLATFORM_CHECK(reduce_norm1 /
    // reduce_norm2, ENGINE_ACCELERATE) blocks in reductions.cpp.
    // reduceRegionMapping's own doc (RowDispatch.h) already explains why it
    // could never cover them (its row is always bare-map); this is exactly
    // the gap reducePreMapRegionMapping was built for. AccelerateReducePrimitive::
    // capability() already requires z->isScalar() unconditionally for every
    // entry it serves, so the deleted hand files' "only full reduction" rule
    // needed no new admission code, only the run()-side premap branches
    // (acceleratePrimitives.cpp).
    ops.push_back(delegate(kernelspec::reducePreMapRegionMapping(
                                "accelerate.reduce", (std::string("cblas_asum") + suffix).c_str(), 1, storage,
                                ReduceMonoid::SUM, ReducePreMap::ABS, ReduceFinalizeShape::IDENTITY),
                           reducePrimitive()));
    ops.push_back(delegate(kernelspec::reducePreMapRegionMapping(
                                "accelerate.reduce", (std::string("cblas_nrm2") + suffix).c_str(), 1, storage,
                                ReduceMonoid::SUM, ReducePreMap::SQUARE, ReduceFinalizeShape::SQRT),
                           reducePrimitive()));
  }
}

// ORDER/1 (delegation-central-gaps G-B, kernelspec::sortRegionMapping): legacy_sort's whole-array
// vDSP_vsort/vDSP_vsortD row. See AccelerateSortPrimitive's own class comment (acceleratePrimitives.h)
// for the NaN-rule admission and why no paired/TAD/top_k/in_top_k row is built.
void addOrderRows(std::vector<DelegatedOp>& ops) {
  for (DataType storage : accelerateFamilyStorage(AccelerateFamily::VECTOR)) {
    const char* suffix = accelerateEntrySuffix(storage);
    ops.push_back(delegate(kernelspec::sortRegionMapping("accelerate.order", (std::string("vdsp_vsort") + suffix).c_str(),
                                                          1, storage, /*paired=*/false, /*tad=*/false),
                           sortPrimitive()));
  }
}

// LAYOUT/1: REVERSE of every axis -- ONE vDSP_vrvrs (ADR-0184). Concat, pad and tile would each be
// several vendor copies / fills assembling one result, so they have no row. legacy_sort is
// ORDER/1 (addOrderRows, AccelerateSortPrimitive).
void addLayoutRows(std::vector<DelegatedOp>& ops) {
  for (DataType storage : accelerateFamilyStorage(AccelerateFamily::VECTOR)) {
    const std::string suffix = accelerateEntrySuffix(storage);
    ops.push_back(delegate(
        kernelspec::reverseLayoutMapping("accelerate.layout", ("accelerate_reverse" + suffix).c_str(), 1, storage),
        layoutPrimitive()));
  }
}

// CAST/1, from == to only: assign(x, y)'s same-shape, same-dtype case -- replaces the deleted
// hand-written PLATFORM_IMPL/CHECK(assign, ENGINE_ACCELERATE) pair in blas_extra.cpp. The
// broadcasting assign(x, y) form (x and y of different shapes) is outside CAST/1 ("a cast never
// broadcasts", RowDispatch.h) and keeps running the generic op, exactly as the deleted hand CHECK's
// own isSameShape(x, z) requirement already restricted it to.
void addCastRows(std::vector<DelegatedOp>& ops) {
  for (DataType storage : accelerateFamilyStorage(AccelerateFamily::VECTOR))
    ops.push_back(delegate(kernelspec::castDelegateMapping("accelerate.cast",
                                                           (std::string("accelerate_identity_copy") +
                                                            accelerateEntrySuffix(storage))
                                                               .c_str(),
                                                           1, storage, storage),
                           castPrimitive()));
}

// argmax / argmin (ADR-0159 G16): the ONLY Accelerate path --
// comparison.cpp's Context-bound PLATFORM_IMPL(argmax/argmin) is deleted, so
// eager and DSP calls both reach AccelerateIndexReducePrimitive (full
// reduction to one position only; vDSP_maxvi/minvi have no per-axis form).
// One row per (value storage, declared index type). The result binds
// kernelspec::denseAs(INT64) -- vDSP_Length's width -- so the core, never the
// primitive, translates into an INT32-declared index.
void addIndexReduceRows(std::vector<DelegatedOp>& ops) {
  const std::vector<kernelspec::OperandBinding> indexResult = {{kernelspec::denseAs(DataType::INT64)}};
  for (DataType indexType : accelerateFamilyStorage(AccelerateFamily::INDEX)) {
    for (DataType storage : accelerateFamilyStorage(AccelerateFamily::VECTOR)) {
      const char* suffix = accelerateEntrySuffix(storage);
      ops.push_back(delegate(kernelspec::indexReduceRegionMapping(
                                  "accelerate.index_reduce", (std::string("argmax") + suffix).c_str(), 1, storage,
                                  ReduceMonoid::ARGMAX, indexType),
                             indexReducePrimitive(), {}, indexResult));
      ops.push_back(delegate(kernelspec::indexReduceRegionMapping(
                                  "accelerate.index_reduce", (std::string("argmin") + suffix).c_str(), 1, storage,
                                  ReduceMonoid::ARGMIN, indexType),
                             indexReducePrimitive(), {}, indexResult));
    }
  }
}

void addFillRows(std::vector<DelegatedOp>& ops) {
  for (DataType storage : accelerateFamilyStorage(AccelerateFamily::VECTOR)) {
    const char* suffix = accelerateEntrySuffix(storage);
    ops.push_back(
        delegate(fillRegionMapping("accelerate.fill", std::string("vdsp_fill") + suffix, 1, storage), fillPrimitive()));
  }
}

// CONTRACT/1: bare GEMM (rank >= 2, alpha=1, beta=0). eagerContractMapping(transposes=true) passes
// the "transpose" attribute through for AccelerateMatmulPrimitive's own CBLAS_TRANSPOSE read; no
// OperandBinding is attached (the "preferred, no copy" option DelegationBackend.h documents for a
// vendor whose call takes a transpose flag directly).
void addMatmulRows(std::vector<DelegatedOp>& ops) {
  for (DataType storage : accelerateFamilyStorage(AccelerateFamily::VECTOR))
    ops.push_back(delegate(
        kernelspec::eagerContractMapping("accelerate.matmul", "MatMul", 1, storage, gemmAccumulator(storage), true),
        matmulPrimitive()));
}

// POOL/1: windowRegionMapping's `types` accumulator slot reads
// `tuple.compute`, so a non-weighted/non-accumulating row (a pool) matches it. One row per
// AccelerateFamily::BNNS type, the table bnnsPooling2dRejection/bnnsConvolutionRejection admit from -- a
// type outside it would never admit, so none is registered (dead entries are not harmless
// bookkeeping; they are just noise). MaxPool2D is a
// single row (BNNS max pooling has no divisor mode); AvgPool2D registers one row per includePad
// literal (0 and 1), matching oneDNN's own poolMappings() loop shape -- "association"/"max_policy"
// are pinned by windowRegionMapping itself from the shared kWindow*Policy constants, not
// re-literal here. Only Accelerate's own rank-2 BNNS pooling path: no RANK_1D/RANK_3D pooling row.
void addPoolingRows(std::vector<DelegatedOp>& ops) {
  using Tuple = kernelspec::WindowRegionTuple;
  using Expansion = kernelspec::ConvolutionExpansion;
  for (DataType storage : accelerateFamilyStorage(AccelerateFamily::BNNS)) {
    // A pool computes in its storage precision (the "storage" pooling policy, PoolingTemplates.h).
    ops.push_back(delegate(
        kernelspec::windowRegionMapping("accelerate.pool",
                                        Tuple{Expansion::MAX_POOL, "MaxPool2D", 1, 1, true, false, false, 2, 0,
                                              storage, storage}),
        poolingPrimitive()));
    for (int includePad : {0, 1})
      ops.push_back(delegate(
          kernelspec::windowRegionMapping("accelerate.pool",
                                          Tuple{Expansion::AVG_POOL, "AvgPool2D", 1, 1, true, true, false, 2,
                                                includePad, storage, storage}),
          poolingPrimitive()));
  }
}

// CONVOLUTION/1 (same AccelerateFamily::BNNS reasoning as pooling above). Conv2D
// (data, weights -- 2 inputs) and Conv2DBias (data, weights, bias -- 3 inputs) share
// AccelerateConvolutionPrimitive with empty bindings, forward, non-depthwise, rank 2.
// Conv1D/Conv1DBias (spatial=1) and DepthwiseConv2D/DepthwiseConv2DBias (DEPTHWISE_
// IM2COL_GEMM) share the SAME primitive, which reads region.expansion generically -- see
// acceleratePrimitives.h's class comment and accelerateUtils.h's own "shared by conv1d / conv2d /
// depthwise_conv2d" doc for bnnsConvolutionForward/Rejection. conv2d_bp is the CONV_IM2COL_GEMM_BP
// pair below; the conv3d-family and every other backward direction have no row and run natively
// (acceleratePrimitives.h's class comment has the full gap list).
void addConvolutionRows(std::vector<DelegatedOp>& ops) {
  using Tuple = kernelspec::WindowRegionTuple;
  using Expansion = kernelspec::ConvolutionExpansion;
  for (DataType storage : accelerateFamilyStorage(AccelerateFamily::BNNS)) {
    const DataType compute = gemmAccumulator(storage);
    ops.push_back(delegate(
        kernelspec::windowRegionMapping("accelerate.conv",
                                        Tuple{Expansion::CONV_IM2COL_GEMM, "Conv2D", 2, 1, false, false, false, 2, 0,
                                              storage, compute}),
        convolutionPrimitive()));
    ops.push_back(delegate(
        kernelspec::windowRegionMapping("accelerate.conv",
                                        Tuple{Expansion::CONV_IM2COL_GEMM, "Conv2DBias", 3, 1, false, false, false, 2,
                                              0, storage, compute}),
        convolutionPrimitive()));
    ops.push_back(delegate(
        kernelspec::windowRegionMapping("accelerate.conv",
                                        Tuple{Expansion::CONV_IM2COL_GEMM, "Conv1D", 2, 1, false, false, false, 1, 0,
                                              storage, compute}),
        convolutionPrimitive()));
    ops.push_back(delegate(
        kernelspec::windowRegionMapping("accelerate.conv",
                                        Tuple{Expansion::CONV_IM2COL_GEMM, "Conv1DBias", 3, 1, false, false, false, 1,
                                              0, storage, compute}),
        convolutionPrimitive()));
    // conv2d_bp: 3 inputs (x, w, gradO) / 2 outputs (gradI, gradW) without bias; 4 inputs (x, w,
    // bias, gradO) / 3 outputs (gradI, gradW, gradB) with bias -- same arity convention as cuDNN's
    // own CONV_IM2COL_GEMM_BP rows (cudnnOps.cu's cudnnConvolutionRows). The bias VALUE is never
    // read for backward (only gradO/gradI/gradW/gradB), but its slot still needs an input role so
    // the 4-input arity resolves; AccelerateConvolutionPrimitive reads region.extended, not
    // region.roles[2], for every backward operand.
    ops.push_back(delegate(
        kernelspec::windowRegionMapping("accelerate.conv",
                                        Tuple{Expansion::CONV_IM2COL_GEMM_BP, "Conv2DBp", 3, 2, false, false, true, 2,
                                              0, storage, compute}),
        convolutionPrimitive()));
    ops.push_back(delegate(
        kernelspec::windowRegionMapping("accelerate.conv",
                                        Tuple{Expansion::CONV_IM2COL_GEMM_BP, "Conv2DBiasBp", 4, 3, false, false,
                                              true, 2, 0, storage, compute}),
        convolutionPrimitive()));
    ops.push_back(delegate(
        kernelspec::windowRegionMapping("accelerate.conv",
                                        Tuple{Expansion::DEPTHWISE_IM2COL_GEMM, "DepthwiseConv2D", 2, 1, false, false,
                                              false, 2, 0, storage, compute}),
        convolutionPrimitive()));
    ops.push_back(delegate(
        kernelspec::windowRegionMapping("accelerate.conv",
                                        Tuple{Expansion::DEPTHWISE_IM2COL_GEMM, "DepthwiseConv2DBias", 3, 1, false,
                                              false, false, 2, 0, storage, compute}),
        convolutionPrimitive()));
  }
}

}  // namespace

DeviceProfile accelerateDeviceProfile() {
  DeviceProfile device;
  device.engine = "Accelerate";
  device.deviceId = "accelerate:cpu";
  device.ordinal = 0;
  device.hostMemory = true;
  // Every type of the Accelerate element table: the VECTOR and BNNS element types, plus the INDEX types of
  // the accelerate.index_reduce and accelerate.linalg results. The compute types are the VECTOR and BNNS ones.
  const auto appendUnique = [](std::vector<DataType>& into, const std::vector<DataType>& types) {
    for (DataType type : types)
      if (std::find(into.begin(), into.end(), type) == into.end()) into.push_back(type);
  };
  for (AccelerateFamily family : {AccelerateFamily::VECTOR, AccelerateFamily::BNNS}) {
    appendUnique(device.storageTypes, accelerateFamilyStorage(family));
    appendUnique(device.computeTypes, accelerateFamilyStorage(family));
  }
  appendUnique(device.storageTypes, accelerateFamilyStorage(AccelerateFamily::INDEX));
  device.apis = {{"accelerate.elementwise", 1},    {"accelerate.elementwise_binary", 1},
                 {"accelerate.reduce", 1},         {"accelerate.fill", 1},
                 {"accelerate.matmul", 1},         {"accelerate.pool", 1},
                 {"accelerate.conv", 1},           {"accelerate.index_reduce", 1},
                 {"accelerate.linalg", 1},         {"accelerate.layout", 1},
                 {"accelerate.cast", 1},           {"accelerate.order", 1}};
  return device;
}

std::vector<DelegatedOp> accelerateOps() {
  std::vector<DelegatedOp> ops;
  addUnaryMathRows(ops);
  addBinaryMathRows(ops);
  addActivationRows(ops);
  addReduceRows(ops);
  addOrderRows(ops);
  addIndexReduceRows(ops);
  addFillRows(ops);
  addMatmulRows(ops);
  addPoolingRows(ops);
  addConvolutionRows(ops);
  addAxpyRows(ops);
  addLayoutRows(ops);
  addCastRows(ops);
  for (DelegatedOp& row : accelerateLinalgRows()) ops.push_back(row);
  for (DelegatedOp& row : accelerateBatchedGemmRows()) ops.push_back(row);
  return ops;
}

[[maybe_unused]] const bool kAccelerateDelegationBackendRegistered = kernelspec::registerDelegationBackendProvider(
    "Accelerate", samediff::Engine::ENGINE_ACCELERATE, &accelerateDeviceProfile, &accelerateOps);

#endif  // HAVE_ACCELERATE

}  // namespace accelerate
}  // namespace platforms
}  // namespace ops
}  // namespace sd
