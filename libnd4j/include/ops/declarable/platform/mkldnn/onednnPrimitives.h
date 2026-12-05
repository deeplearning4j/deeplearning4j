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
// ADR-0159 Section 3a: the oneDNN delegation backend's VendorPrimitive set.
// One class per oneDNN primitive KIND (never per op): eltwise (forward +
// backward, serving ELEMENTWISE/1 activations, UNARY_MATH and the
// ELEMENTWISE_BINARY/1 activation-gradient shape), reduction, pooling,
// softmax, batch_normalization and matmul. onednnOps.cpp composes the
// DelegatedOp table that names these; no PLATFORM_IMPL, no op name, no
// iArg/tArg decode lives here -- every parameter is read from the resolved
// call's attributes (central projections) or a literal `onednnOps.cpp`
// attached to the mapping via kernelspec::withLiteral.
//

#ifndef LIBND4J_MKLDNN_ONEDNN_PRIMITIVES_H
#define LIBND4J_MKLDNN_ONEDNN_PRIMITIVES_H

#include <graph/dispatch/DelegationBackend.h>

namespace sd {
namespace ops {
namespace platforms {

// Serves:
//  - ELEMENTWISE/1 (activation shape): 1 input, 1 output, decodes the four
//    central activation attributes, dispatches through
//    onednnUtils::onednnActivationAlgorithm
//    + eltwiseFwdMKLDNN. capability() admits every call whose activation oneDNN
//    implements: the clamp family's NaN / +-0 tie / subnormal picks are completed
//    by the native fix-up (VendorNativeFixup.h), and every other activation's
//    distance from the native functor is its parity tolerance, never a pre-call
//    value scan (ADR-0201 Decision 4).
//  - UNARY_MATH (bare unary math shape): 1 input, 1 output. The row attaches
//    its own "onednn_alg"/"onednn_alpha"/"onednn_beta" literals (withLiteral)
//    at table-build time; this primitive only reads them back and calls
//    eltwiseFwdMKLDNN. No domain scan: every UNARY_MATH row this file registers
//    (SQUARE/SQRT/ABS/NEG/RINT) is exact over its whole admitted domain,
//    exactly as the one-line DEFINE_MKLDNN_ELTWISE_FWD files it replaces
//    never carried one either. The repeated-multiplication rows (square/cube)
//    are the exception: they scan their operand for subnormal products.
//  - ELEMENTWISE_BINARY/1 ACTIVATION_GRADIENT shape: 2 inputs (x, gradO), 1
//    output (gradI). Decodes the same four central activation attributes as
//    the forward shape (the gradient classifier publishes them identically,
//    ADR-0159 G2), dispatches through its own cached EltwiseBackwardArtifact
//    (buildEltwiseBackward/runEltwiseBackward, a forward hint plus the
//    backward primitive -- the legacy eltwiseBpMKLDNN this once called
//    directly is deleted; its only callers were the now-deleted elu.cpp and
//    hardsigmoid.cpp). capability() admits a call only when every (x, gradO)
//    pair lies in the domain on which the matching backward kernel (RELU, CLAMP
//    open/closed per EpilogueClampNaN, LEAKY_RELU, SOFTPLUS, HARD_SIGMOID,
//    ELU) equals the native gradient.
kernelspec::VendorPrimitive& oneDnnEltwisePrimitive();

// REDUCE/1: dnnl::reduction (sum/mean/prod), built primitives cached through
// the shared kernelspec::DelegationArtifactCache.
kernelspec::VendorPrimitive& oneDnnReductionPrimitive();

// POOL/1: dnnl pooling forward/backward (max/avg, 2d/3d). The geometry comes
// from the window region (poolGeometry); built primitives are reused through
// DelegationArtifactCache by call fingerprint.
kernelspec::VendorPrimitive& oneDnnPoolingPrimitive();

// NORM/1 SOFTMAX/LOG_SOFTMAX/SOFTMAX_BP: dnnl softmax forward/backward.
kernelspec::VendorPrimitive& oneDnnSoftmaxPrimitive();

// NORM/1 BATCHNORM: dnnl batch_normalization forward inference with supplied
// moments.
kernelspec::VendorPrimitive& oneDnnBatchNormPrimitive();

// NORM/1 LOCAL_RESPONSE: dnnl lrn_forward (across_channels), ported verbatim
// from lrn.cpp's PLATFORM_IMPL(lrn, ENGINE_ONEDNN), reading geometry from the
// DSP-resolved call's NormRegion (decodeNormRegion) instead of
// EagerInvocation. Declines (capability()) the asymmetric-window case
// exactly like the deleted hand file's PLATFORM_CHECK did (ADR-0159 §3n: the
// hand file shadowed this row and its approximate-transcendental permission).
kernelspec::VendorPrimitive& oneDnnLrnPrimitive();

// NORM/1 LOCAL_RESPONSE_BP (lrn_bp: x, gradO -> gradI): dnnl lrn_backward
// (across_channels) behind a forward_training lrn_forward that recomputes the
// workspace each call -- the max-pool backward pattern. Same window/symmetry
// rules as the forward primitive.
kernelspec::VendorPrimitive& oneDnnLrnBackwardPrimitive();

// TERNARY_SELECT/1 (ADR-0159 G18, TernarySelectRegion.h): dnnl::binary with
// algorithm::binary_select, dst = src2 ? src0 : src1 -- the picked value is
// copied, so the result is exact. The BOOL condition is bound as s8 (one
// byte, 0/1: the same bits); every operand dense and identically shaped
// (FULL placements). capability() also builds the primitive descriptor with
// allow_empty, so a (dtype, ISA) pair this oneDNN cannot select declines.
kernelspec::VendorPrimitive& oneDnnSelectPrimitive();

// CONTRACT/1 (plain matmul) and CONTRACT_EPILOGUE/1 (the region's own bias and
// activation as post-ops, read with regionEpilogue()): dnnl::matmul. CONTRACT/1's
// canonical [...,M,K]x[...,K,N]
// axes mean the operands arrive already in GEMM order -- no transpose/permute
// handling is needed the way matmul.cpp's hand file needed it for native's
// arbitrary transposeA/transposeB flags.
kernelspec::VendorPrimitive& oneDnnMatmulPrimitive();

// CONTRACT_LIST/1 (ADR-0159 Section 5 G5, batched_gemm): one dnnl::matmul per distinct (alpha,
// beta, operand layouts) over every pair kernelspec::decodeContractListRegion names; each operand
// described by its own strides (row- or column-major with a leading dimension). Defined in
// batched_gemm.cpp.
kernelspec::VendorPrimitive& oneDnnBatchedGemmPrimitive();

// ELEMENTWISE/1 UNARY_MATH, ERF/ERFC (ADR-0159 Section 3a): Intel MKL VML
// (vsErf/vdErf, vsErfc/vdErfc), registered on this CPU adapter's ENGINE_ONEDNN exactly like every
// other row here (registerDerivedDelegationHelpers, no PLATFORM_IMPL) even though the vendor
// primitive itself is VML, not a dnnl::eltwise_forward -- there is no dnnl algorithm for erf/erfc
// to bind to. Only registered when HAVE_MKL_VML (without it, sd::vml::erf is a single-threaded
// std::erf loop that cannot beat the native parallel transform, so there is nothing to
// register). FLOAT32 and DOUBLE both admitted -- unlike every other row in
// this file, which the dnnl eltwise primitive itself restricts to FLOAT32 (oneDNN's CPU eltwise
// primitive cannot create an f64 primitive descriptor).
kernelspec::VendorPrimitive& oneDnnVmlErfPrimitive();

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_MKLDNN_ONEDNN_PRIMITIVES_H
