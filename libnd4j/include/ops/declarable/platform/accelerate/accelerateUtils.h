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

// Legacy helper admission by work per native thread.
//
// A legacy helper (PLATFORM_TRANSFORM_* / PLATFORM_REDUCE3_*) preempts the native transform or reduce3 whenever its
// CHECK passes, so it must beat native, not just match it. The helper and native split the array over the same
// number of threads (legacyedges::fusedBlocks and dot.cpp reuse the native partition), so the wall-clock saving is
// the per-element saving times the elements ONE thread processes, while the dispatch cost (Context and NDArray views
// built by OpRegistrator::tryInvokeHelperLegacy*, the CHECK itself, about 1-2 us) is paid once. Each threshold below
// is the elements per native thread at which saving >= ~3x the dispatch cost:
//  - trigonometric / hyperbolic: libm sinf/asinhf/... cost ~5-20 ns per element, vForce ~1 ns: >= 4 ns saved,
//    1024 elements per thread -> >= 4 us saved;
//  - Exp / Log / Expm1 / Log1p: libm expf/logf/expm1f/log1pf ~2-4 ns per element, vvexpf/vvlogf/vvexpm1f/vvlog1pf
//    ~0.3-0.5 ns: >= 1.5 ns saved, 4096 elements;
//  - Dot: the native per-chunk sum is one loop-carried FP add chain (~1 ns per element at 3-4 cycles latency, not
//    reassociated without fast-math), cblas_sdot/ddot accumulate in SIMD lanes (~0.1 ns): ~0.9 ns saved, 8192.
// One-pass memory-bound transforms (Abs, Neg, Sqrt, Floor, Ceiling, Sign) save nothing per element against a native
// loop that already streams at memory bandwidth, so they have no Accelerate legacy helper. These are static
// estimates; PlatformLegacyHelperPerfTests measures every registered legacy helper against native on an Accelerate
// build and fails any admitted size where the helper is not faster.
static constexpr sd::LongType kAccelerateTrigMinElementsPerThread = 1024;
static constexpr sd::LongType kAccelerateExpLogMinElementsPerThread = 4096;
static constexpr sd::LongType kAccelerateDotMinElementsPerThread = 8192;

// Elements one thread processes when native splits n elements over at most maxThreads threads
// (Threads::parallel_for / parallel_do: max(1, min(n / 1024, maxThreads)) threads).
static inline sd::LongType accelerateElementsPerNativeThread(sd::LongType n, int maxThreads) {
  return n / samediff::ThreadsHelper::numberOfThreads(maxThreads < 1 ? 1 : maxThreads, static_cast<uint64_t>(n));
}

/**
 * Platform helper declarations for Apple Accelerate framework
 */

// BLAS operations (via vecLib)
DECLARE_PLATFORM(matmul, ENGINE_ACCELERATE);
DECLARE_PLATFORM(axpy, ENGINE_ACCELERATE);
// Legacy reduce3 Dot, full reduction only, from kAccelerateDotMinElementsPerThread elements per native chunk
// (dot.cpp; no declarable op named "dot" exists).
DECLARE_PLATFORM_REDUCE3(Dot, ENGINE_ACCELERATE);

// Element-wise arithmetic operations (via vDSP)
DECLARE_PLATFORM(add, ENGINE_ACCELERATE);
DECLARE_PLATFORM(subtract, ENGINE_ACCELERATE);
DECLARE_PLATFORM(multiply, ENGINE_ACCELERATE);
DECLARE_PLATFORM(divide, ENGINE_ACCELERATE);

// vForce kernel + native recompute of the elements outside the trusted domain, fused per block
// (legacy_transform_edges.h fusedUnary), from kAccelerateExpLogMinElementsPerThread.
DECLARE_PLATFORM_TRANSFORM_STRICT(Exp, ENGINE_ACCELERATE);
DECLARE_PLATFORM_TRANSFORM_STRICT(Log, ENGINE_ACCELERATE);
// True expm1 / log1p in vForce (vvexpm1f / vvlog1pf), matching the native sd_expm1 / sd_log1p at every |x|.
DECLARE_PLATFORM_TRANSFORM_STRICT(Expm1, ENGINE_ACCELERATE);
DECLARE_PLATFORM_TRANSFORM_STRICT(Log1p, ENGINE_ACCELERATE);
// Binary declarable Pow; lowercase pow is the unrelated legacy scalar op.
DECLARE_PLATFORM(Pow, ENGINE_ACCELERATE);

// Convolution operations (via BNNS)
DECLARE_PLATFORM(conv2d, ENGINE_ACCELERATE);
DECLARE_PLATFORM(conv2d_bp, ENGINE_ACCELERATE);

// Pooling operations (via BNNS)
DECLARE_PLATFORM(avgpool2d, ENGINE_ACCELERATE);
DECLARE_PLATFORM(maxpool2d, ENGINE_ACCELERATE);

// Normalization (via BNNS)
DECLARE_PLATFORM(batchnorm, ENGINE_ACCELERATE);

// Activation functions (via BNNS/vDSP)
DECLARE_PLATFORM(relu, ENGINE_ACCELERATE);
DECLARE_PLATFORM(relu6, ENGINE_ACCELERATE);
DECLARE_PLATFORM(lrelu, ENGINE_ACCELERATE);
// elu / selu / softplus: vForce true expm1 / log1p, blocked over the native thread count (elementwise.cpp).
DECLARE_PLATFORM(elu, ENGINE_ACCELERATE);
DECLARE_PLATFORM(selu, ENGINE_ACCELERATE);
DECLARE_PLATFORM(softmax, ENGINE_ACCELERATE);
DECLARE_PLATFORM(tanh, ENGINE_ACCELERATE);
DECLARE_PLATFORM(sigmoid, ENGINE_ACCELERATE);
DECLARE_PLATFORM(silu, ENGINE_ACCELERATE);
DECLARE_PLATFORM(softplus, ENGINE_ACCELERATE);
DECLARE_PLATFORM(hardsigmoid, ENGINE_ACCELERATE);
DECLARE_PLATFORM(softsign, ENGINE_ACCELERATE);

// Trigonometric functions (via vForce, blocked over the native thread count; from
// kAccelerateTrigMinElementsPerThread)
DECLARE_PLATFORM_TRANSFORM_STRICT(Sin, ENGINE_ACCELERATE);
DECLARE_PLATFORM_TRANSFORM_STRICT(Cosine, ENGINE_ACCELERATE);
DECLARE_PLATFORM_TRANSFORM_STRICT(Tan, ENGINE_ACCELERATE);
DECLARE_PLATFORM_TRANSFORM_STRICT(ASin, ENGINE_ACCELERATE);
DECLARE_PLATFORM_TRANSFORM_STRICT(ACos, ENGINE_ACCELERATE);
DECLARE_PLATFORM_TRANSFORM_STRICT(ATan, ENGINE_ACCELERATE);
DECLARE_PLATFORM_TRANSFORM_STRICT(Sinh, ENGINE_ACCELERATE);
DECLARE_PLATFORM_TRANSFORM_STRICT(Cosh, ENGINE_ACCELERATE);
DECLARE_PLATFORM_TRANSFORM_STRICT(ASinh, ENGINE_ACCELERATE);
DECLARE_PLATFORM_TRANSFORM_STRICT(ACosh, ENGINE_ACCELERATE);
DECLARE_PLATFORM_TRANSFORM_STRICT(ATanh, ENGINE_ACCELERATE);

// Reduction operations (via vDSP)
DECLARE_PLATFORM(reduce_sum, ENGINE_ACCELERATE);
DECLARE_PLATFORM(reduce_mean, ENGINE_ACCELERATE);
DECLARE_PLATFORM(reduce_max, ENGINE_ACCELERATE);
DECLARE_PLATFORM(reduce_min, ENGINE_ACCELERATE);
DECLARE_PLATFORM(reduce_prod, ENGINE_ACCELERATE);
DECLARE_PLATFORM(reduce_norm1, ENGINE_ACCELERATE);
DECLARE_PLATFORM(reduce_norm2, ENGINE_ACCELERATE);

// Rounding functions (via vForce)
DECLARE_PLATFORM(rint, ENGINE_ACCELERATE);

// Additional math functions (via vDSP)
DECLARE_PLATFORM(square, ENGINE_ACCELERATE);

// Comparison and element-wise min/max (via vDSP)
DECLARE_PLATFORM(maximum, ENGINE_ACCELERATE);
DECLARE_PLATFORM(minimum, ENGINE_ACCELERATE);
DECLARE_PLATFORM(clipbyvalue, ENGINE_ACCELERATE);
DECLARE_PLATFORM(argmax, ENGINE_ACCELERATE);
DECLARE_PLATFORM(argmin, ENGINE_ACCELERATE);
DECLARE_PLATFORM(reduce_norm_max, ENGINE_ACCELERATE);

// 1D Convolution (via vDSP)
DECLARE_PLATFORM(conv1d, ENGINE_ACCELERATE);
DECLARE_PLATFORM(depthwise_conv2d, ENGINE_ACCELERATE);

// Native copy aliases assign; use its canonical descriptor hash (via vecLib).
DECLARE_PLATFORM(assign, ENGINE_ACCELERATE);

// Linear algebra operations (via LAPACK)
DECLARE_PLATFORM(lu, ENGINE_ACCELERATE);
DECLARE_PLATFORM(cholesky, ENGINE_ACCELERATE);
DECLARE_PLATFORM(qr, ENGINE_ACCELERATE);
DECLARE_PLATFORM(svd, ENGINE_ACCELERATE);
DECLARE_PLATFORM(solve, ENGINE_ACCELERATE);
DECLARE_PLATFORM(matrix_inverse, ENGINE_ACCELERATE);
DECLARE_PLATFORM(matrix_determinant, ENGINE_ACCELERATE);

// Utility operations (via vDSP)
DECLARE_PLATFORM(reverse, ENGINE_ACCELERATE);
DECLARE_PLATFORM(legacy_sort, ENGINE_ACCELERATE);
DECLARE_PLATFORM(fill, ENGINE_ACCELERATE);

// Selection and indexing operations
DECLARE_PLATFORM(Where, ENGINE_ACCELERATE);
DECLARE_PLATFORM(gather, ENGINE_ACCELERATE);
DECLARE_PLATFORM(scatter_upd, ENGINE_ACCELERATE);
DECLARE_PLATFORM(scatter_add, ENGINE_ACCELERATE);
DECLARE_PLATFORM(pad, ENGINE_ACCELERATE);
DECLARE_PLATFORM(tile, ENGINE_ACCELERATE);
DECLARE_PLATFORM(concat, ENGINE_ACCELERATE);

// Gradient/backward operations
DECLARE_PLATFORM(relu_bp, ENGINE_ACCELERATE);
DECLARE_PLATFORM(sigmoid_bp, ENGINE_ACCELERATE);
DECLARE_PLATFORM(tanh_bp, ENGINE_ACCELERATE);
DECLARE_PLATFORM(elu_bp, ENGINE_ACCELERATE);
DECLARE_PLATFORM(softplus_bp, ENGINE_ACCELERATE);
DECLARE_PLATFORM(lrelu_bp, ENGINE_ACCELERATE);
DECLARE_PLATFORM(selu_bp, ENGINE_ACCELERATE);
DECLARE_PLATFORM(softmax_bp, ENGINE_ACCELERATE);
DECLARE_PLATFORM(silu_bp, ENGINE_ACCELERATE);
DECLARE_PLATFORM(hardsigmoid_bp, ENGINE_ACCELERATE);
DECLARE_PLATFORM(softsign_bp, ENGINE_ACCELERATE);

// Statistical reductions (via vDSP)
DECLARE_PLATFORM(reduce_variance, ENGINE_ACCELERATE);
DECLARE_PLATFORM(reduce_stdev, ENGINE_ACCELERATE);
DECLARE_PLATFORM(reduce_logsumexp, ENGINE_ACCELERATE);
DECLARE_PLATFORM(moments, ENGINE_ACCELERATE);

// Normalization operations
DECLARE_PLATFORM(layer_norm, ENGINE_ACCELERATE);
DECLARE_PLATFORM(layer_norm_bp, ENGINE_ACCELERATE);

// Cumulative operations (via vDSP)
DECLARE_PLATFORM(cumsum, ENGINE_ACCELERATE);
DECLARE_PLATFORM(cumprod, ENGINE_ACCELERATE);

// Batch operations (via vecLib)
DECLARE_PLATFORM(batched_gemm, ENGINE_ACCELERATE);

}  // namespace platforms

SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
namespace accelerateUtils {

/**
 * Check if the given data type is supported by Accelerate framework
 * @param dtype The data type to check
 * @return true if the data type is supported
 */
bool isAccelerateSupported(sd::DataType dtype);

/**
 * Check if the array layout is compatible with Accelerate (contiguous, proper ordering)
 * @param arr The NDArray to check
 * @return true if the array is Accelerate-friendly
 */
bool isAccelerateFriendly(const NDArray& arr);

/**
 * Check if the array is contiguous in memory
 * @param arr The NDArray to check
 * @return true if the array is contiguous
 */
bool isContiguous(const NDArray& arr);

#ifdef HAVE_ACCELERATE
/**
 * Get BNNS data type from ND4J data type
 * @param dtype The ND4J data type
 * @return The corresponding BNNSDataType
 */
BNNSDataType getBNNSDataType(sd::DataType dtype);
#endif

/**
 * Add Accelerate requirements check to the requirements block
 * @param reqs The requirements block
 * @param block The context block
 * @param input The input NDArray (can be nullptr)
 * @param output The output NDArray (can be nullptr)
 */
void checkAccelerateRequirements(Requirements& reqs, sd::graph::Context& block,
                                  const NDArray* input = nullptr, const NDArray* output = nullptr);

/**
 * Check if Accelerate BLAS can be used for the given arrays
 * @param a First input array
 * @param b Second input array (optional)
 * @param c Output array (optional)
 * @return true if Accelerate BLAS can be used
 */
bool canUseAccelerateBlas(const NDArray& a, const NDArray* b = nullptr, const NDArray* c = nullptr);

}  // namespace accelerateUtils
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd

#endif  // SD_ACCELERATEUTILS_H
