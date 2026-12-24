/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Yurii Shyrma (iuriish@yahoo.com), created on 05.06.2018
//

#ifndef LIBND4J_MMULHELPER_H
#define LIBND4J_MMULHELPER_H
#include "array/NDArray.h"
#include <utility>

namespace sd {

/**
 * MmulHelper - Matrix multiplication helper with automatic backend dispatch
 *
 * Provides unified interface for matrix operations with automatic selection of:
 * - OneDNN (MKL) batched matmul for 3D tensors when available
 * - BLAS batched GEMM (cblas_sgemm_batch) when available
 * - BLAS per-batch GEMM calls as fallback
 * - Optimized manual implementation for non-standard types
 *
 * Key methods:
 * - mmul(): General matrix multiply with automatic dispatch
 * - matmul(): High-level matmul with transpose support
 * - tensorDot(): Tensor contraction along specified axes
 */
class SD_LIB_EXPORT MmulHelper {
 private:
  // ============== Core Matrix Operations ==============

  // Matrix x Matrix: [M,K] x [K,N] = [M,N]
  static NDArray* mmulMxM(NDArray* A, NDArray* B, NDArray* C, double alpha = 1.0,
                          double beta = 0.0, const char outOrder = 'f');

  // Matrix x Vector: [M,N] x [N] = [M]
  static NDArray* mmulMxV(NDArray* A, NDArray* B, NDArray* C, double alpha = 1.0,
                          double beta = 0.0, const char outOrder = 'f');

  // Dot product: [N] x [N] = scalar
  static NDArray* dot(NDArray* X, NDArray* Y, NDArray* Z, const double alpha = 1.0,
                      const double beta = 0.0);

  // N-dimensional batched matmul: [...,M,K] x [...,K,N] = [...,M,N]
  static NDArray* mmulNxN(NDArray* A, NDArray* B, NDArray* C, const double alpha = 1.0,
                          const double beta = 0.0, const char outOrder = 'f');

  // ============== Batched Matmul with Backend Dispatch ==============

  /**
   * Batched matrix multiplication with automatic backend selection
   *
   * Tries backends in order of preference:
   * 1. OneDNN batched matmul (single primitive for entire batch)
   * 2. BLAS batched GEMM (cblas_sgemm_batch)
   * 3. Per-batch BLAS GEMM calls
   * 4. Manual parallel implementation
   *
   * @param A Input tensor [batch..., M, K]
   * @param B Input tensor [batch..., K, N]
   * @param C Output tensor [batch..., M, N]
   * @param alpha Scalar multiplier for A*B
   * @param beta Scalar multiplier for C (accumulation)
   * @return true if computation succeeded, false on error
   */
  static bool mmulBatched(NDArray* A, NDArray* B, NDArray* C,
                          double alpha = 1.0, double beta = 0.0);

  /**
   * Try OneDNN batched matmul for 3D tensors
   * @return true if OneDNN handled the operation
   */
  static bool tryOneDnnBatched(NDArray* A, NDArray* B, NDArray* C,
                               double alpha, double beta);

  /**
   * Try strided batch GEMM for contiguous batched data
   *
   * On CPU (MKL): Uses cblas_sgemm_batch_strided/cblas_dgemm_batch_strided
   * On GPU (cuBLAS): Uses cublasSgemmStridedBatched/cublasDgemmStridedBatched/cublasHgemmStridedBatched
   *
   * More efficient than pointer-array batch GEMM as it avoids building pointer arrays
   * and allows the library to optimize memory access patterns.
   *
   * @return true if strided batch GEMM handled the operation
   */
  static bool tryBlasStridedBatched(NDArray* A, NDArray* B, NDArray* C,
                                     double alpha, double beta,
                                     bool transA = false, bool transB = false);

  /**
   * Try BLAS batched GEMM (cblas_sgemm_batch/cblas_dgemm_batch)
   * @return true if batched BLAS handled the operation
   */
  static bool tryBlasBatched(NDArray* A, NDArray* B, NDArray* C,
                             double alpha, double beta);

  /**
   * Try per-batch BLAS GEMM calls
   * @return true if per-batch BLAS handled the operation
   */
  static bool tryBlasPerBatch(NDArray* A, NDArray* B, NDArray* C,
                              double alpha, double beta);

  /**
   * Manual parallel batched matmul fallback
   * Always succeeds for supported types
   */
  static void manualBatchedGemm(NDArray* A, NDArray* B, NDArray* C,
                                double alpha, double beta);

 public:
  // ============== Public Interface ==============

  // Explicit matmul iArg[3] == 1 contract. Same storage dtype on all operands;
  // FLOAT accumulation for HALF/BFLOAT16/FLOAT, DOUBLE for DOUBLE. Never BLAS.
  static void matmulSerial(LaunchContext* context, NDArray* x, NDArray* y, NDArray* z,
                          bool transX, bool transY, double alpha, double beta);

  /**
   * General matrix multiplication with automatic dispatch
   *
   * Handles:
   * - Dot product (vector x vector)
   * - Matrix x vector
   * - Vector x matrix
   * - Matrix x matrix
   * - Batched matmul (3D+)
   *
   * @param A First input array
   * @param B Second input array
   * @param C Output array (optional, created if null)
   * @param alpha Scalar for A*B
   * @param beta Scalar for C accumulation
   * @param outOrder Memory order for output ('c' or 'f')
   * @return Result array (C if provided, new array otherwise)
   */
  static NDArray* mmul(NDArray* A, NDArray* B, NDArray* C = nullptr,
                       const double alpha = 1.0, const double beta = 0.0,
                       const char outOrder = 'f');

  /**
   * High-level matmul with transpose support
   *
   * Supports arbitrary ranks with broadcasting.
   * Transpose flags apply to the last two dimensions.
   *
   * @param x First input
   * @param y Second input
   * @param z Output (must be pre-allocated with correct shape)
   * @param transX Transpose x's last two dims
   * @param transY Transpose y's last two dims
   * @param alpha Scalar for x*y
   * @param beta Scalar for z accumulation
   * @param realFinalResult Optional final destination (for chained ops)
   */
  static void matmul(NDArray* x, NDArray* y, NDArray* z,
                     const bool transX, const bool transY,
                     double alpha, double beta,
                     NDArray* realFinalResult = nullptr);

  /**
   * Retire an owned temporary behind its last CUDA-stream consumer, then delete
   * the host-side NDArray wrapper. CPU temporaries use ordinary destruction.
   * The array must own its DataBuffer; never pass a view.
   */
  static void deleteTemporary(NDArray* array);

  // A DSP matmul epilogue chain (bias add + activation) reaches the GEMM as a
  // central offer bound to the output extent, never as per-thread state:
  // graph/kernelspec/MatmulEpilogueBinding.h (claim/consume by cuBLASLt, the
  // oneDNN matmul helper and Vulkan's xw_plus_b program).

  /**
   * Reset the mixed-precision cast cache indices of the ACTIVE cast-cache scope
   * (see enterCastCacheScope) to 0.
   * Must be called before CUDA graph capture to ensure cached buffers are
   * reused in the same order as the non-capture warmup execution.
   */
  static void resetCastCacheIndices();

  /**
   * Invalidate the skip-assign source-pointer guards of ALL threads' cast
   * caches (lazily, at each thread's next cast). The guard keys on the raw
   * source DataBuffer pointer; across a plan teardown those objects are freed
   * and the heap reuses their addresses, so a NEW plan's same-shape constant
   * can alias a retired guard entry and skip the refresh — the matmul then
   * consumes the PREVIOUS plan's cast weight values (bit-identical batch-only
   * drift). Call whenever constant DataBuffers may have been freed (plan
   * destruction). Cheap: one relaxed atomic increment.
   */
  static void bumpCastCacheEpoch();

  /**
   * Reset the mixed-precision cast cache indices to the given high-water-mark
   * values instead of 0.  Used during composite replay when a merged CUDA
   * graph already "owns" cast-cache slots [0, hwmA) / [0, hwmB): unmerged
   * gap matmuls must start from the high-water mark so they don't alias the
   * baked-in device pointers inside the merged graph.
   *
   * @param hwmA  First A-cache index not owned by any merged graph
   * @param hwmB  First B-cache index not owned by any merged graph
   */
  static void resetCastCacheIndicesTo(size_t hwmA, size_t hwmB);

  /**
   * Return the active scope's cast-cache indices (A and B) as a pair.
   * Called after merged-capture completes to record the high-water mark:
   * the merged graph owns cache slots [0, idxA) and [0, idxB).
   */
  static std::pair<size_t, size_t> getCastCacheHighWaterMark();

  /**
   * Clear the calling thread's DEFAULT cast cache (delete buffers and reset
   * indices) and its cuBLAS Lt algorithm cache. Segment scopes are released by
   * their owner (releaseCastCacheScopes): their arrays can be baked into a
   * live plan's captured graphs.
   */
  static void clearCastCache();

  /**
   * Read-only size of the CALLING THREAD's cuBLAS Lt algorithm cache
   * (tl_ltAlgoCache). Never clears or mutates the cache. Intended for the DSP
   * plan-teardown MEMORY diagnostic to report alongside the shape/TAD/constant
   * cache counters; the cache is thread_local, so this reports the calling
   * thread's entries only, not a process-wide total.
   */
  static size_t getLtAlgoCacheSize();

  /**
   * Make the cast-cache scope of (owner, unit) the calling thread's active scope
   * and return the previously active one for restoreCastCacheScope. A captured
   * CUDA graph bakes the device addresses of the cast slots it used, so each DSP
   * segment casts into its own slots: a slot list shared across segments made a
   * segment on another device, or with other shapes, re-cast or migrate slots
   * that other segments' graphs still read. Entering a different scope resets its
   * indices; re-entering the active scope keeps them. A null owner selects the
   * thread's default scope.
   */
  static void* enterCastCacheScope(const void* owner, LongType unit);

  /** Restore the scope returned by enterCastCacheScope. */
  static void restoreCastCacheScope(void* previous);

  /**
   * Free every cast-cache scope of owner. Call only when no captured graph that
   * used those scopes can replay again (plan teardown, capture invalidation).
   */
  static void releaseCastCacheScopes(const void* owner);

  // Activates a cast-cache scope for the lifetime of the guard.
  class CastCacheScopeGuard {
   public:
    CastCacheScopeGuard(const void* owner, LongType unit)
        : previous_(enterCastCacheScope(owner, unit)) {}
    ~CastCacheScopeGuard() { restoreCastCacheScope(previous_); }
    CastCacheScopeGuard(const CastCacheScopeGuard&) = delete;
    CastCacheScopeGuard& operator=(const CastCacheScopeGuard&) = delete;

   private:
    void* previous_;
  };

  /**
   * Resolve transpose flags based on dimension compatibility
   * @return true if dimensions are compatible
   */
  static bool resolveTranspose(NDArray& a, NDArray& b, bool& transA, bool& transB);

  // ============== Tensor Dot Operations ==============

  static NDArray* tensorDot(NDArray* A, NDArray* B,
                            const std::initializer_list<LongType>& axesA,
                            const std::initializer_list<LongType>& axesB = {});

  static NDArray* tensorDot(NDArray* A, NDArray* B,
                            const std::vector<LongType>& axesA,
                            const std::vector<LongType>& axesB);

  static void tensorDot(NDArray* a, NDArray* b, NDArray* c,
                        std::vector<LongType>& axes_a,
                        std::vector<LongType>& axes_b,
                        std::vector<LongType>& permutForC);

  static void computeNewShapesAndAxes(
      NDArray& as_, const std::vector<LongType>& axes_a,
      NDArray& bs, const std::vector<LongType>& axes_b,
      std::vector<LongType>& newshape_a, std::vector<LongType>& newaxes_a,
      std::vector<LongType>& newshape_b, std::vector<LongType>& newaxes_b);

#if defined(SD_CUDA) && !defined(__JAVACPP_HACK__)
  /**
   * Scaled low-precision GEMM on tensor cores through cuBLASLt:
   *   z[rows, columns] = (xScale * wScale) * x[rows, depth] . w[columns, depth]^T
   * x, w and z are dense row-major device buffers; x and w share operandType
   * (e.g. FLOAT8). xScale/wScale are device FP32 scalars (nullptr means 1).
   * The algorithm is a pure function of the problem class and excludes split-K
   * reductions, so results are bit-reproducible and the call is valid under
   * CUDA graph capture/replay. Calls of up to 16 rows share one algorithm: a
   * row's result does not depend on how many rows the call carries.
   * Returns false, without launching, when cuBLASLt has no algorithm.
   */
  static bool ltMatmulScaled(LaunchContext* context, const void* x, const void* w, void* z,
                             LongType rows, LongType columns, LongType depth,
                             DataType operandType, DataType outputType,
                             const float* xScale, const float* wScale,
                             LongType ldc = 0,
                             const float* alphaDevice = nullptr,
                             const float* betaDeviceZero = nullptr);

  /**
   * Blackwell (sm_100+) native NVFP4 block-scaled GEMM through cuBLASLt:
   *   z[rows, columns] = alphaDevice * (xFp4, xScaleSwizzled) . (wFp4, wScaleSwizzled)^T
   * xFp4 [rows, depth/2] and wFp4 [columns, depth/2] are packed CUDA_R_4F_E2M1 (row-major).
   * xScaleSwizzled and wScaleSwizzled are 128x4 swizzled CUDA_R_8F_UE4M3 (VEC16_UE4M3).
   * alphaDevice and betaDeviceZero are device FP32 scalars. workspace is caller-provided
   * (capture-safe). Returns false without launching when unavailable or unsupported.
   */
  static bool ltMatmulNvfp4(LaunchContext* context, const void* xFp4, const void* wFp4, void* z,
                            const void* xScaleSwizzled, const void* wScaleSwizzled,
                            LongType rows, LongType columns, LongType depth,
                            DataType outputType, const float* alphaDevice, const float* betaDeviceZero,
                            void* workspace, size_t workspaceBytes);

  /**
   * Native FP8 (E4M3FN) W8A8 GEMM with per-channel (W) + per-token (X) FP32 outer-vector
   * scaling through cuBLASLt (CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F):
   *   z[rows, columns] = diag(xRowScale) . (xFp8 . wFp8^T) . diag(wColScale)
   * xFp8 [rows, depth] and wFp8 [columns, depth] are dense row-major CUDA_R_8F_E4M3.
   * xRowScale [rows] and wColScale [columns] are device FP32 vectors. workspace is
   * caller-provided (capture-safe). Returns false without launching when unavailable.
   */
  static bool ltMatmulFp8OuterVec(LaunchContext* context, const void* xFp8, const void* wFp8, void* z,
                                  const float* xRowScale, const float* wColScale,
                                  LongType rows, LongType columns, LongType depth,
                                  DataType outputType, void* workspace, size_t workspaceBytes);

  /**
   * Unscaled native FP8 (E4M3FN) GEMM into FP32 output through cuBLASLt (works on all sm_89+):
   *   zFp32[rows, columns] = xFp8[rows, depth] . wFp8[columns, depth]^T
   * Used as the universal fallback when OUTER_VEC_32F is unavailable on the current GPU,
   * followed by a fused per-token * per-channel FP32 scaling epilogue into the final output.
   */
  static bool ltMatmulFp8RawFp32(LaunchContext* context, const void* xFp8, const void* wFp8, float* zFp32,
                                 LongType rows, LongType columns, LongType depth,
                                 void* workspace, size_t workspaceBytes);

  /**
   * Native Blackwell (sm_100+) MXFP8 (E4M3FN + 128x4 swizzled VEC32_UE8M0 block scales) GEMM
   * through cuBLASLt:
   *   z[rows, columns] = (xFp8 * xScaleSwizzled) . (wFp8 * wScaleSwizzled)^T
   * Writes directly to HALF/BFLOAT16/FLOAT32 output with zero post-GEMM scaling epilogue.
   * Returns false without launching when unavailable or unsupported on the current device/dtype.
   */
  static bool ltMatmulMxfp8(LaunchContext* context, const void* xFp8, const void* wFp8, void* z,
                            const void* xScaleSwizzled, const void* wScaleSwizzled,
                            LongType rows, LongType columns, LongType depth,
                            DataType outputType, void* workspace, size_t workspaceBytes);
  static bool ltMatmulMxfp8KnownUnsupported(int deviceId, DataType outputType);
#endif

#ifndef __JAVACPP_HACK__
  static void tensorDot(NDArray* a, NDArray* b, NDArray* c,
                        std::vector<std::vector<LongType>>& modifA,
                        std::vector<std::vector<LongType>>& modifB,
                        std::vector<std::vector<LongType>>& modifC);

  static NDArray* tensorDot(NDArray* a, NDArray* b,
                            std::vector<std::vector<LongType>>& modifA,
                            std::vector<std::vector<LongType>>& modifB);

  static void tensorDot2(NDArray* a, NDArray* b, NDArray* c,
                         const std::vector<LongType>& axes_a,
                         const std::vector<LongType>& axes_b,
                         std::vector<LongType>& permutAt,
                         std::vector<LongType>& permuteBt,
                         std::vector<LongType>& permuteCt,
                         NDArray* realFinalResult = nullptr);
#endif
};

}  // namespace sd

#endif  // LIBND4J_MMULHELPER_H
