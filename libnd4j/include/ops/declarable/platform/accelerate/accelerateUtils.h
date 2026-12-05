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
// Apple Accelerate framework helper utilities
// Provides optimized BLAS (vecLib), vDSP (signal processing), and BNNS (neural networks)
//

#ifndef SD_ACCELERATEUTILS_H
#define SD_ACCELERATEUTILS_H

#include <array/NDArray.h>
#include <execution/Threads.h>
#include <graph/Context.h>
#include <graph/kernelspec/ConvolutionContract.h>
#include <graph/kernelspec/VendorAdmission.h>

#include <initializer_list>

#include <string>
#include <vector>
#include <system/env_functions.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/platform_boilerplate.h>
#include "AccelerateVersionProvider.h"
static sd::ops::platforms::VersionProviderRegistrar legacyAccelerateVersion(
    sd::ops::platforms::HelperNames::ACCELERATE,
    sd::ops::platforms::accelerate::AccelerateVersionProvider::getInfo);
#include <system/RequirementsHelper.h>

#ifdef HAVE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
// No file-level SD_NS wrap: DECLARE_PLATFORM opens it per declaration
// (platform_boilerplate.h); wrapping the list again nests SD_NS in itself.

/**
 * Platform helper declarations for Apple Accelerate framework: there are none. Every op Accelerate serves is a
 * delegation row (accelerateOps.cpp: matmul, add/subtract/multiply/divide/Pow/maximum/minimum, the 15 vForce
 * TRANSFORM_STRICT unary maths through DerivedDelegationLegacyHelper, conv1d/conv2d/depthwise_conv2d/
 * avgpool2d/maxpool2d, the relu / clip / tanh activations, reduce_sum/mean/norm1/norm2, rint, square, fill,
 * reverse, argmax/argmin, axpy, batched_gemm, linalg), and a DECLARE_PLATFORM without its PLATFORM_IMPL is an
 * orphan class that PlatformRegistrationSourceTest rejects. An op Accelerate has no single function for (ADR-0184)
 * has no declaration and no row, and runs on the native op.
 *
 * The legacy reduce3 Dot helper (dot.cpp) is deleted for that reason: it reused native's thread partition, called
 * cblas_sdot / cblas_ddot once per native chunk and merged the chunk partials natively, so its result was assembled
 * by native code from several vendor results and equalled native's only up to the in-chunk summation order. With it
 * went the per-native-thread admission thresholds and accelerateElementsPerNativeThread, which no other helper read.
 * reduce3 Dot runs the native op.
 */

// conv2d_bp is now the accelerate.conv CONV_IM2COL_GEMM_BP windowRegionMapping row
// (accelerateOps.cpp's addConvolutionRows, AccelerateConvolutionPrimitive), calling the new
// accelerateUtils::bnnsConvolutionBackward/Rejection below through the SAME BNNSFilter layout
// bnnsConvolutionForward builds (BNNSFilterApplyBackwardBatch is a documented Accelerate
// "Backpropagation Function" operating on the identical BNNSFilter type BNNSFilterApply uses) --
// no DECLARE_PLATFORM entry here (conv2d.cpp's hand PLATFORM_IMPL/CHECK pair is deleted).

// batchnorm, layer_norm and layer_norm_bp have no Accelerate helper: their vDSP bodies were sequences of several
// vDSP calls per row (ADR-0184), so the native ops run them.

// clipbyvalue (the addActivationRows CLAMP row), assign (the addCastRows CAST/1 identity row) and reverse (the
// addLayoutRows LAYOUT/1 row) are DelegatedOp rows (accelerateOps.cpp), not hand-written helpers, so none of them
// has a DECLARE_PLATFORM entry here. reduce_max, reduce_min, reduce_norm_max, pad, tile and concat have no Accelerate
// row or helper (an explicit NaN-first scan, or several vDSP / cblas calls assembling one result), so the native ops
// run them. Element-wise maximum/minimum are the vdsp_max/vdsp_min ELEMENTWISE_BINARY/1 delegation rows;
// argmax/argmin are the accelerate.index_reduce REDUCE/1 rows (ADR-0159 G16).

// conv1d and depthwise_conv2d are CONVOLUTION/1 rows of accelerate.conv (AccelerateConvolutionPrimitive), not hand
// helpers: no DECLARE_PLATFORM entry here.

// Linear algebra (lu, cholesky, svd via LAPACK) is the accelerate.linalg LINALG/1 delegation rows (linalg.cpp,
// accelerateLinalgRows), not hand helpers.

// Utility operations (via vDSP). legacy_sort is now the accelerate.order ORDER/1 row
// (accelerateOps.cpp's addOrderRows, AccelerateSortPrimitive) over sortRegionMapping, ported from
// this file's former hand pair; not a hand-written helper, so no DECLARE_PLATFORM entry here.

// Gradient/backward operations: none. softmax_bp, elu_bp, selu_bp, softplus_bp and softsign_bp have no Accelerate
// function of their own (the deleted bodies chained several vDSP / vForce calls and finished in a native loop,
// ADR-0184), and sigmoid_bp / tanh_bp / silu_bp have no Accelerate form either (accelerateOps.cpp's header
// records why): the native ops run all of them.

// Statistical reductions (via vDSP). reduce_variance, reduce_stdev, reduce_logsumexp and moments have no Accelerate
// helper and no row: native folds MOMENTS as one online Chan/Welford (n, mean, M2) pass, which vDSP's two-pass
// "mean, then sum of squared deviations" association (several calls, a different rounding) does not reproduce, and
// reduce_logsumexp was a five-call chain. The native ops run them, which reproduces the Chan/Welford fold
// bit-exactly by construction.

// No batched_gemm helper: the accelerate.matmul CONTRACT_LIST/1 rows (batch_ops.cpp,
// accelerateBatchedGemmRows) serve it.

}  // namespace platforms

SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
namespace accelerateUtils {

/**
 * The one Accelerate element table. A row (accelerateOps.cpp, linalg.cpp, batch_ops.cpp) is registered for exactly
 * the types its family lists and a CHECK (isAccelerateSupported, accelerateOperandRule, the BNNS rejections, the
 * index-result checks) admits exactly those types, because both read this table.
 *  - VECTOR: the vDSP / vForce / vecLib BLAS and LAPACK entry points, bound here in their single- and
 *    double-precision forms (vDSP_*, vv*f / vv*, cblas_s* / cblas_d*, s* / d* LAPACK).
 *  - BNNS: the BNNS ImageCHW and OIHW descriptors, built here with BNNSDataTypeFloat32 only.
 *  - INDEX: a declared index or pivot result; vDSP_Length is 64 bits wide and an op may declare INT32.
 * Excluded, once: HALF and BFLOAT16 (no entry point in this directory is bound for them), DOUBLE for BNNS (no
 * float64 descriptor is built), and every integer type for VECTOR (no integer vector kernel is bound).
 */
enum class AccelerateFamily : int { VECTOR = 0, BNNS, INDEX, COUNT };

/** The element types of `family`, in registration order. */
const std::vector<sd::DataType>& accelerateFamilyStorage(AccelerateFamily family);

/** True when `type` is one of accelerateFamilyStorage(family). */
bool accelerateFamilyStores(AccelerateFamily family, sd::DataType type);

/** The family's element types as a decline reason names them ("FLOAT32 or DOUBLE"). */
std::string accelerateFamilyTypeNames(AccelerateFamily family);

/**
 * The suffix (`_f32` / `_f64`) of the entry-point names of the rows keyed on `type`: the single- or double-precision
 * vDSP / vForce / cblas form. Throws for a type outside AccelerateFamily::VECTOR, which has no such entry point.
 */
const char* accelerateEntrySuffix(sd::DataType type);

/**
 * Check if the given data type is supported by Accelerate framework
 * @param dtype The data type to check
 * @return true if the data type is in AccelerateFamily::VECTOR
 */
bool isAccelerateSupported(sd::DataType dtype);

/**
 * Dense C strides with size-1 axes ignored (kernelspec::VendorTensorLayout::isDenseC).
 */
bool isContiguous(const NDArray& arr);

/**
 * The central vendor operand rule for the Accelerate helpers
 * (kernelspec/VendorAdmission.h): plain host float / double pointers
 * (AccelerateFamily::VECTOR compute, one dtype across operands), non-empty, dense C,
 * length that fits the int-count vDSP / vForce entry points.
 */
kernelspec::VendorOperandRule accelerateOperandRule(const char* consumer = "Accelerate");

/** "" when every operand is admitted by accelerateOperandRule, else the first reason. */
std::string accelerateOperandRejection(std::initializer_list<NDArray*> operands,
                                       const char* consumer = "Accelerate");

/**
 * The BNNS convolution path shared by conv1d / conv2d / depthwise_conv2d (AccelerateConvolutionPrimitive,
 * acceleratePrimitives.cpp). Everything it runs comes from the central CONVOLUTION contract and its operand
 * bindings; a spatial-rank-1 call is a rank-2 call with H = 1.
 *
 * BNNS layout semantics this path relies on:
 *  - BNNSDataLayoutImageCHW: size[0] = W, size[1] = H, size[2] = C, packed W-fastest, then H, then C --
 *    one batch element of channel-first (NCW / NCHW) c-order memory. BNNS has no channel-last image
 *    layout, so NWC / NHWC data is declined, never reinterpreted.
 *  - BNNSDataLayoutConvolutionWeightsOIHW: size[0] = kW, size[1] = kH, size[2] = I per group,
 *    size[3] = O, packed [O][I][kH][kW]. Every contract weight format (wFormat 0/1/2) and the
 *    depthwise [iC][mC] output-channel order (output channel ic*mC + m) are repacked into that layout.
 *  - x_padding / y_padding are symmetric: a contract whose trailing padding differs from its leading
 *    padding (odd SAME split, CAUSAL) is declined.
 *
 * @return an empty string when BNNS reproduces this call exactly, else the named reason the
 *         row's capability() declines with.
 */
std::string bnnsConvolutionRejection(const kernelspec::ConvolutionContract& contract, const NDArray* input,
                                     const NDArray* weights, const NDArray* bias, const NDArray* output);

/**
 * BNNS 2D convolution backward (training) admission for conv2d_bp (CONV_IM2COL_GEMM_BP, decoded
 * from the WindowRegion the SAME way bnnsConvolutionRejection's forward call is -- the contract's
 * own `expansion` is the plain CONV_IM2COL_GEMM/DEPTHWISE_IM2COL_GEMM forward tag; backward-ness is
 * the WindowRegion/extended-roles distinction, not a separate ConvolutionContract state). Same
 * channel-first/FLOAT32/symmetric-padding/OIHW-repackable rule as bnnsConvolutionRejection, plus:
 * at least one of gradInput/gradWeights must be requested, and a requested gradWeights/gradBias
 * must be a dense, non-empty FLOAT32 operand shaped like weights/bias respectively (the SAME
 * format1 permutation bnnsConvolutionForward packs weights with is inverted to unpack gradWeights
 * back into weights' own wFormat order, so gradWeights must be assignable from that packed shape).
 *
 * @return an empty string when BNNS reproduces this gradient exactly, else the named reason the
 *         row's capability() declines with.
 */
std::string bnnsConvolutionBackwardRejection(const kernelspec::ConvolutionContract& contract, const NDArray* input,
                                             const NDArray* weights, const NDArray* gradOutput,
                                             const NDArray* gradInput, const NDArray* gradWeights,
                                             const NDArray* gradBias);

/**
 * BNNS 2D pooling admission for maxpool2d / avgpool2d (AcceleratePoolingPrimitive): channel-first
 * contiguous float32, no dilation, symmetric padding, and for average pooling the contract's divisor
 * mode (include / exclude padding; the window-SUM mode has no BNNS pooling function). Max pooling with
 * nonzero padding is declined: BNNS does not specify the value its max pooling reads in the padded
 * border, while native max pooling reads only real elements.
 *
 * @return an empty string when BNNS reproduces this call exactly, else the named reason.
 */
std::string bnnsPooling2dRejection(const kernelspec::ConvolutionContract& contract, const NDArray* input,
                                   const NDArray* output);

#ifdef HAVE_ACCELERATE
/**
 * Runs the BNNS convolution admitted by bnnsConvolutionRejection. Throws on a BNNS failure (no
 * post-admission fallback).
 */
void bnnsConvolutionForward(const kernelspec::ConvolutionContract& contract, NDArray* input, NDArray* weights,
                            NDArray* bias, NDArray* output);

/**
 * Runs the BNNS pooling admitted by bnnsPooling2dRejection. Throws on a BNNS failure.
 */
void bnnsPooling2dForward(const kernelspec::ConvolutionContract& contract, NDArray* input, NDArray* output);

/**
 * Runs the BNNS convolution backward admitted by bnnsConvolutionBackwardRejection:
 * BNNSFilterApplyBackwardBatch on the SAME BNNSFilter layout bnnsConvolutionForward builds (packed
 * OIHW weights, ImageCHW data). gradInput/gradWeights/gradBias are written only when non-null.
 * Throws on a BNNS failure (no post-admission fallback).
 */
void bnnsConvolutionBackward(const kernelspec::ConvolutionContract& contract, NDArray* input, NDArray* weights,
                             NDArray* gradOutput, NDArray* gradInput, NDArray* gradWeights, NDArray* gradBias);
#endif

}  // namespace accelerateUtils
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd

#endif  // SD_ACCELERATEUTILS_H
