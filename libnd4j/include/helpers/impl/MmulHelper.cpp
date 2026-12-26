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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 05.06.2018
//

#ifndef LIBND4J_MMULHELPER_CPP
#define LIBND4J_MMULHELPER_CPP
#include "../MmulHelper.h"

#include <array/DataBuffer.h>
#include <array/NDArrayFactory.h>
#include <array/ShapeDescriptor.h>
#include <execution/LaunchContext.h>
#include <execution/Threads.h>
#include <helpers/BlasHelper.h>
#include <helpers/ManualBatchedGemmAlpha.h>
#include <helpers/ShapeUtils.h>
#include <helpers/logger.h>
#include <system/Environment.h>
#include <system/common.h>
#include <ops/declarable/headers/shape.h>
#include <ops/declarable/helpers/batched_gemm.h>
#include <system/openmp_pragmas.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>
#include <vector>

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__aarch64__)) && !defined(__CUDACC__)
#if defined(__x86_64__)
#include <helpers/cpu/x86_cpu_features.h>
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#endif

#include "ops/declarable/headers/blas.h"

#if !defined(__STANDALONE_BUILD__)
#include "config.h"
#endif

#if HAVE_ONEDNN
#include <dnnl.hpp>
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL
#include <dnnl_threadpool.hpp>
#endif
#include <graph/kernelspec/OneDnnNumerics.h>
#include <ops/declarable/platform/mkldnn/mkldnnUtils.h>
#endif
#if !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU) && !defined(SD_HEXAGON) && !defined(SD_LEVEL_ZERO) && \
    (defined(__aarch64__) || (HAVE_ONEDNN && (DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL)))
#include <ops/declarable/platform/mkldnn/OneDnnFastSgemm.h>
#endif

#if defined(HAVE_MKL)
#include <helpers/MklBlasHelper.h>
#endif
#include <graph/DspDeviceDispatch.h>
#include <graph/DspDiagnostics.h>

namespace sd {

namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail

// ============================================================================
// BATCHED MATMUL BACKEND DISPATCH
// ============================================================================

// tryBlasBatched and tryBlasPerBatch build their
// per-batch pointers as `base + b * (M*K)` (and the K*N/M*N equivalents for
// B/C) -- an ASSUMED standard C-contiguous batch stride that neither
// function ever validates against the array's real per-axis stride (unlike
// tryBlasStridedBatched, which explicitly checks strideAt(0) against the
// same expected value and declines otherwise). A zero-copy broadcast VIEW
// (stride 0 on a size-1-vs-N batch axis -- e.g. einsum's ellipsis
// broadcasting, which never materializes a tile) is exactly the kind of
// input this blind assumption gets wrong: it would silently read through
// the wrong offsets instead of correctly reading the same slice for every
// batch index. This is a pre-existing root-cause gap independent of any one
// caller -- any non-standard-batch-stride array (a broadcast view, or a
// transposed/permuted batch ordering) hitting either fast path was already
// exposed to this. Both call sites below must decline (return false) so
// dispatch falls through to a path that reads the real per-axis stride
// (ultimately MmulHelper::mmulNxN's general COORDS2INDEX-based loop).
static bool mmulBatchIsFullyContiguous(NDArray* arr) {
  const int rank = arr->rankOf();
  LongType expected = 1;
  for (int i = rank - 1; i >= 0; --i) {
    if (arr->strideAt(i) != expected) return false;
    expected *= arr->sizeAt(i);
  }
  return true;
}

#if HAVE_ONEDNN
//////////////////////////////////////////////////////////////////////////
bool MmulHelper::tryOneDnnBatched(NDArray* A, NDArray* B, NDArray* C,
                                   double alpha, double beta) {
  if (sd::graph::dspHasDeviceMemory()) return false;

  const auto aRank = A->rankOf();
  const auto bRank = B->rankOf();
  const auto cRank = C->rankOf();

  // Handle 3D and 4D batched cases
  if ((aRank != 3 && aRank != 4) || aRank != bRank || bRank != cRank) {
    return false;
  }

  // env_helpersAllowed is the one helper gate: it also honours a
  // BlasHelper::ThreadDelegationOff scope, so a native-baseline run keeps a
  // nested batched matmul on manualBatchedGemm instead of oneDNN.
  if (!sd::env_helpersAllowed()) {
    return false;
  }

  const auto xType = A->dataType();
  const auto yType = B->dataType();
  const auto zType = C->dataType();

  // Check supported types
  if (xType != yType || yType != zType) {
    return false;
  }
  if (xType != DataType::FLOAT32 && xType != DataType::BFLOAT16 && xType != DataType::HALF) {
    return false;
  }

  // Calculate batch size (flatten all leading dimensions)
  LongType bS = 1;
  for (int i = 0; i < aRank - 2; ++i) {
    bS *= A->sizeAt(i);
  }
  if (bS < 1) {
    return false;
  }

  const LongType M = A->sizeAt(-2);
  const LongType K = A->sizeAt(-1);
  const LongType N = B->sizeAt(-1);

  // Verify shape compatibility
  if (B->sizeAt(-2) != K) {
    return false;
  }
  if (C->sizeAt(-2) != M || C->sizeAt(-1) != N) {
    return false;
  }

  // Check if arrays are contiguous enough for OneDNN
  // For 3D: stride[0] should be >= M*K, stride[1] >= K, stride[2] == 1
  // For 4D: we need contiguous batch dims
  bool aContiguous, bContiguous, cContiguous;

  if (aRank == 3) {
    aContiguous = (A->strideAt(2) == 1) && (A->strideAt(1) >= K) && (A->strideAt(0) >= M * K);
    bContiguous = (B->strideAt(2) == 1) && (B->strideAt(1) >= N) && (B->strideAt(0) >= K * N);
    cContiguous = (C->strideAt(2) == 1) && (C->strideAt(1) >= N) && (C->strideAt(0) >= M * N);
  } else {
    // For 4D, the two batch dims flatten into one batch dim of stride strideAt(1) only when
    // strideAt(0) == sizeAt(1) * strideAt(1) (each operand's own batch extent): a padded or
    // permuted batch layout cannot be one uniform stride and goes to the general paths.
    aContiguous = (A->strideAt(3) == 1) && (A->strideAt(2) >= K) && (A->strideAt(1) >= M * A->strideAt(2)) &&
                  (A->strideAt(0) == A->sizeAt(1) * A->strideAt(1));
    bContiguous = (B->strideAt(3) == 1) && (B->strideAt(2) >= N) && (B->strideAt(1) >= K * B->strideAt(2)) &&
                  (B->strideAt(0) == B->sizeAt(1) * B->strideAt(1));
    cContiguous = (C->strideAt(3) == 1) && (C->strideAt(2) >= N) && (C->strideAt(1) >= M * C->strideAt(2)) &&
                  (C->strideAt(0) == C->sizeAt(1) * C->strideAt(1));
  }

  if (!aContiguous || !bContiguous || !cContiguous) {
    return false;
  }

  try {
    auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
    // One stream per thread per engine, owned centrally (ADR-0155 Section 5).
    dnnl::stream& stream = onednnUtils::threadStream();

    dnnl::memory::data_type dtype;
    if (xType == DataType::FLOAT32)
      dtype = dnnl::memory::data_type::f32;
    else if (xType == DataType::BFLOAT16)
      dtype = dnnl::memory::data_type::bf16;
    else if (xType == DataType::HALF)
      dtype = dnnl::memory::data_type::f16;
    else
      return false;

    // Use 3D view regardless of original rank (flattened batch)
    dnnl::memory::dims aShape = {bS, M, K};
    dnnl::memory::dims bShape = {bS, K, N};
    dnnl::memory::dims cShape = {bS, M, N};

    // Calculate effective strides for 3D view
    dnnl::memory::dims aStrides, bStrides, cStrides;
    if (aRank == 3) {
      aStrides = {A->strideAt(0), A->strideAt(1), A->strideAt(2)};
      bStrides = {B->strideAt(0), B->strideAt(1), B->strideAt(2)};
      cStrides = {C->strideAt(0), C->strideAt(1), C->strideAt(2)};
    } else {
      // For 4D, the flattened batch stride is the inner batch dim's own stride (the check above
      // proved strideAt(0) == sizeAt(1) * strideAt(1), so one stride walks every matrix).
      aStrides = {A->strideAt(1), A->strideAt(2), A->strideAt(3)};
      bStrides = {B->strideAt(1), B->strideAt(2), B->strideAt(3)};
      cStrides = {C->strideAt(1), C->strideAt(2), C->strideAt(3)};
    }

    auto a_md = dnnl::memory::desc(aShape, dtype, aStrides);
    auto b_md = dnnl::memory::desc(bShape, dtype, bStrides);
    auto c_md = dnnl::memory::desc(cShape, dtype, cStrides);

    // Configure alpha/beta via post_ops
    dnnl::primitive_attr attr = kernelspec::oneDnnStrictAttr();
    dnnl::post_ops po;

    if (alpha != 1.0) {
      po.append_eltwise(dnnl::algorithm::eltwise_linear, static_cast<float>(alpha), 0.f);
    }
    if (beta != 0.0) {
      po.append_sum(static_cast<float>(beta));
    }
    if (alpha != 1.0 || beta != 0.0) {
      attr.set_post_ops(po);
    }

    dnnl::matmul::primitive_desc matmul_pd(engine, a_md, b_md, c_md, attr);

    dnnl::memory a_mem(a_md, engine, A->buffer());
    dnnl::memory b_mem(b_md, engine, B->buffer());
    dnnl::memory c_mem(c_md, engine, C->buffer());

    std::unordered_map<int, dnnl::memory> args;
    args[DNNL_ARG_SRC] = a_mem;
    args[DNNL_ARG_WEIGHTS] = b_mem;
    args[DNNL_ARG_DST] = c_mem;

    dnnl::matmul(matmul_pd).execute(stream, args);
    stream.wait();

    return true;
  } catch (const dnnl::error& e) {
    safeSetErrorContext(1, e.what());
    return false;
  }
}
#else
bool MmulHelper::tryOneDnnBatched(NDArray* A, NDArray* B, NDArray* C,
                                   double alpha, double beta) {
  return false;  // OneDNN not available
}
#endif

//////////////////////////////////////////////////////////////////////////
// tryBlasStridedBatched is provided by each platform MmulHelper
// implementation; the selected artifact supplies exactly one definition.

//////////////////////////////////////////////////////////////////////////
bool MmulHelper::tryBlasBatched(NDArray* A, NDArray* B, NDArray* C,
                                 double alpha, double beta) {
  if (sd::graph::dspHasDeviceMemory()) return false;
  if (!Environment::getInstance().isEnableBlas()) {
    return false;
  }

  const int aRank = A->rankOf();
  const int bRank = B->rankOf();
  const int cRank = C->rankOf();

  // Only handle 3D and 4D
  if (aRank < 3 || aRank > 4 || aRank != bRank || bRank != cRank) {
    return false;
  }

  const auto xType = A->dataType();
  const auto yType = B->dataType();
  const auto zType = C->dataType();

  // Types must match
  if (xType != yType || yType != zType) {
    return false;
  }

  // Only float and double supported
  if (xType != DataType::FLOAT32 && xType != DataType::DOUBLE) {
    return false;
  }

  // Check if batched GEMM is available
  const bool hasFloat = (xType == DataType::FLOAT32) && BlasHelper::getInstance().hasBatchedGEMM<float>();
  const bool hasDouble = (xType == DataType::DOUBLE) && BlasHelper::getInstance().hasBatchedGEMM<double>();

  if (!hasFloat && !hasDouble) {
    return false;
  }

  // Check function pointers
  if (hasFloat && BlasHelper::getInstance().sgemmBatched() == nullptr) {
    return false;
  }
  if (hasDouble && BlasHelper::getInstance().dgemmBatched() == nullptr) {
    return false;
  }

  // Compute dimensions
  LongType batchSize = 1;
  for (int i = 0; i < aRank - 2; ++i) {
    batchSize *= A->sizeAt(i);
  }

  const int M = static_cast<int>(A->sizeAt(-2));
  const int K = static_cast<int>(A->sizeAt(-1));
  const int N = static_cast<int>(B->sizeAt(-1));

  // Validate buffers
  if (A->buffer() == nullptr || B->buffer() == nullptr || C->buffer() == nullptr) {
    return false;
  }
  if (M <= 0 || K <= 0 || N <= 0) {
    return false;
  }

  // Check for row-major contiguous layout
  const bool aRowMajor = (A->strideAt(-1) == 1) && (A->strideAt(-2) == K);
  const bool bRowMajor = (B->strideAt(-1) == 1) && (B->strideAt(-2) == N);
  const bool cRowMajor = (C->strideAt(-1) == 1) && (C->strideAt(-2) == N);

  if (!aRowMajor || !bRowMajor || !cRowMajor) {
    return false;
  }

  // The pointer arithmetic below assumes every leading batch axis is itself
  // standard C-contiguous (see mmulBatchIsFullyContiguous's banner) -- decline
  // otherwise instead of silently walking the wrong offsets.
  if (!mmulBatchIsFullyContiguous(A) || !mmulBatchIsFullyContiguous(B) ||
      !mmulBatchIsFullyContiguous(C)) {
    return false;
  }

  const int batchCount = static_cast<int>(batchSize);
  const LongType strideA = static_cast<LongType>(M) * K;
  const LongType strideB = static_cast<LongType>(K) * N;
  const LongType strideC = static_cast<LongType>(M) * N;

  // Prepare batch arrays
  std::vector<CBLAS_TRANSPOSE> transA_arr(batchCount, CblasNoTrans);
  std::vector<CBLAS_TRANSPOSE> transB_arr(batchCount, CblasNoTrans);
  std::vector<int> M_arr(batchCount, M);
  std::vector<int> N_arr(batchCount, N);
  std::vector<int> K_arr(batchCount, K);
  std::vector<int> lda_arr(batchCount, K);
  std::vector<int> ldb_arr(batchCount, N);
  std::vector<int> ldc_arr(batchCount, N);

  int groupSize = batchCount;
  auto blasLock = BlasHelper::getInstance().lockBlas();

  if (hasFloat) {
    std::vector<float*> A_arr(batchCount);
    std::vector<float*> B_arr(batchCount);
    std::vector<float*> C_arr(batchCount);
    std::vector<float> alpha_arr(batchCount, static_cast<float>(alpha));
    std::vector<float> beta_arr(batchCount, static_cast<float>(beta));

    float* aPtr = A->bufferAsT<float>();
    float* bPtr = B->bufferAsT<float>();
    float* cPtr = C->bufferAsT<float>();

    for (int b = 0; b < batchCount; ++b) {
      A_arr[b] = aPtr + b * strideA;
      B_arr[b] = bPtr + b * strideB;
      C_arr[b] = cPtr + b * strideC;
    }

    BlasHelper::getInstance().sgemmBatched()(
        CblasRowMajor, transA_arr.data(), transB_arr.data(),
        M_arr.data(), N_arr.data(), K_arr.data(),
        alpha_arr.data(), A_arr.data(), lda_arr.data(),
        B_arr.data(), ldb_arr.data(),
        beta_arr.data(), C_arr.data(), ldc_arr.data(),
        1, &groupSize);
  } else {
    std::vector<double*> A_arr(batchCount);
    std::vector<double*> B_arr(batchCount);
    std::vector<double*> C_arr(batchCount);
    std::vector<double> alpha_arr(batchCount, alpha);
    std::vector<double> beta_arr(batchCount, beta);

    double* aPtr = A->bufferAsT<double>();
    double* bPtr = B->bufferAsT<double>();
    double* cPtr = C->bufferAsT<double>();

    for (int b = 0; b < batchCount; ++b) {
      A_arr[b] = aPtr + b * strideA;
      B_arr[b] = bPtr + b * strideB;
      C_arr[b] = cPtr + b * strideC;
    }

    BlasHelper::getInstance().dgemmBatched()(
        CblasRowMajor, transA_arr.data(), transB_arr.data(),
        M_arr.data(), N_arr.data(), K_arr.data(),
        alpha_arr.data(), A_arr.data(), lda_arr.data(),
        B_arr.data(), ldb_arr.data(),
        beta_arr.data(), C_arr.data(), ldc_arr.data(),
        1, &groupSize);
  }

  return true;
}

//////////////////////////////////////////////////////////////////////////
bool MmulHelper::tryBlasPerBatch(NDArray* A, NDArray* B, NDArray* C,
                                  double alpha, double beta) {
  if (sd::graph::dspHasDeviceMemory()) return false;
  if (!Environment::getInstance().isEnableBlas()) {
    return false;
  }

  const int aRank = A->rankOf();
  const int bRank = B->rankOf();
  const int cRank = C->rankOf();

  // Handle 3D and 4D
  if ((aRank != 3 && aRank != 4) || aRank != bRank || bRank != cRank) {
    return false;
  }

  const auto xType = A->dataType();
  const auto yType = B->dataType();
  const auto zType = C->dataType();

  if (xType != yType || yType != zType) {
    return false;
  }
  if (xType != DataType::FLOAT32 && xType != DataType::DOUBLE) {
    return false;
  }
  if (!BlasHelper::getInstance().hasGEMM(xType)) {
    return false;
  }

  const int M = static_cast<int>(A->sizeAt(-2));
  const int K = static_cast<int>(A->sizeAt(-1));
  const int N = static_cast<int>(B->sizeAt(-1));

  // Check row-major contiguous for last 2 dimensions
  const bool aRowMajor = (A->strideAt(-1) == 1) && (A->strideAt(-2) == K);
  const bool bRowMajor = (B->strideAt(-1) == 1) && (B->strideAt(-2) == N);
  const bool cRowMajor = (C->strideAt(-1) == 1) && (C->strideAt(-2) == N);

  if (!aRowMajor || !bRowMajor || !cRowMajor) {
    return false;
  }

  // The pointer arithmetic below assumes every leading batch axis is itself
  // standard C-contiguous (see mmulBatchIsFullyContiguous's banner) -- decline
  // otherwise instead of silently walking the wrong offsets.
  if (!mmulBatchIsFullyContiguous(A) || !mmulBatchIsFullyContiguous(B) ||
      !mmulBatchIsFullyContiguous(C)) {
    return false;
  }

  if (A->buffer() == nullptr || B->buffer() == nullptr || C->buffer() == nullptr) {
    return false;
  }

  // Calculate total batch size (flatten leading dimensions)
  LongType batchSize = 1;
  for (int i = 0; i < aRank - 2; ++i) {
    batchSize *= A->sizeAt(i);
  }

  const LongType strideA = static_cast<LongType>(M) * K;
  const LongType strideB = static_cast<LongType>(K) * N;
  const LongType strideC = static_cast<LongType>(M) * N;

  auto& blasHelper = BlasHelper::getInstance();
  auto blasLock = blasHelper.lockBlas();

  if (xType == DataType::FLOAT32) {
    float* aPtr = A->bufferAsT<float>();
    float* bPtr = B->bufferAsT<float>();
    float* cPtr = C->bufferAsT<float>();
    const float alphaF = static_cast<float>(alpha);
    const float betaF = static_cast<float>(beta);

    for (LongType b = 0; b < batchSize; ++b) {
      blasHelper.sgemm()(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                         M, N, K, alphaF,
                         aPtr + b * strideA, K,
                         bPtr + b * strideB, N,
                         betaF,
                         cPtr + b * strideC, N);
    }
  } else {
    double* aPtr = A->bufferAsT<double>();
    double* bPtr = B->bufferAsT<double>();
    double* cPtr = C->bufferAsT<double>();

    for (LongType b = 0; b < batchSize; ++b) {
      blasHelper.dgemm()(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                         M, N, K, alpha,
                         aPtr + b * strideA, K,
                         bPtr + b * strideB, N,
                         beta,
                         cPtr + b * strideC, N);
    }
  }

  return true;
}

//////////////////////////////////////////////////////////////////////////
void MmulHelper::manualBatchedGemm(NDArray* A, NDArray* B, NDArray* C,
                                    double alpha, double beta) {
  if (sd::graph::dspHasDeviceMemory()) {
    THROW_EXCEPTION(
        "MmulHelper host batched kernel cannot consume device-memory arrays");
  }

  const int aRank = A->rankOf();
  const auto xType = A->dataType();

  // Calculate total batch size and matrix dimensions
  LongType totalBatchSize = 1;
  for (int i = 0; i < aRank - 2; ++i) {
    totalBatchSize *= A->sizeAt(i);
  }

  const int M = static_cast<int>(A->sizeAt(-2));
  const int K = static_cast<int>(A->sizeAt(-1));
  const int N = static_cast<int>(B->sizeAt(-1));

  // The dense fast path's gate, stated once in helpers/ManualBatchedGemmAlpha.h (the kernelspec attention composition
  // reads the same gate to know where this kernel applies alpha): each operand row-major in its last two axes with its
  // batches contiguous (rank 3 or 4; higher ranks take the slice path), and one FLOAT32 / DOUBLE storage type for all
  // three -- the path reads B and writes C through A's element type; mixed storage takes the slice path, whose mmul
  // casts. The fast path folds alpha into each A element before its product; the slice path scales the finished sum.
  if (manualBatchedGemmFastLayout(aRank, A->shapeOf(), A->stridesOf()) &&
      manualBatchedGemmFastLayout(B->rankOf(), B->shapeOf(), B->stridesOf()) &&
      manualBatchedGemmFastLayout(C->rankOf(), C->shapeOf(), C->stridesOf()) &&
      manualBatchedGemmScalesLeftOperand(xType, B->dataType(), C->dataType())) {
    // Optimized parallel implementation
    const LongType totalRows = totalBatchSize * M;
    const LongType strideA = static_cast<LongType>(M) * K;
    const LongType strideB = static_cast<LongType>(K) * N;
    const LongType strideC = static_cast<LongType>(M) * N;
    const LongType totalWorkOps = totalRows * static_cast<LongType>(K) * static_cast<LongType>(N);

    auto dispatchBatchedRows = [&](auto&& runRange) {
      if (totalRows <= 1 || totalWorkOps < 16384) {
        if (totalRows > 0) runRange(0, totalRows);
        return;
      }
      const LongType physMax = std::min<LongType>(
          16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
      const bool useWide = totalWorkOps > 262144;
      const int nW = static_cast<int>(std::min<LongType>(
          totalRows, useWide ? std::min<LongType>(physMax, detail::cpuWideSpinPoolMaxThreads())
                             : std::min<LongType>(8, physMax)));
      if (nW >= 2) {
        using FnT = typename std::remove_reference<decltype(runRange)>::type;
        struct SpinCtx {
          FnT* fn;
          LongType total;
          int workers;
        } ctx{&runRange, totalRows, nW};
        auto spinFn = +[](int taskId, void* raw) {
          auto* c = static_cast<SpinCtx*>(raw);
          const LongType s0 = (static_cast<LongType>(taskId) * c->total) / c->workers;
          const LongType s1 = (static_cast<LongType>(taskId + 1) * c->total) / c->workers;
          if (s0 < s1) (*c->fn)(s0, s1);
        };
        const bool ran = useWide ? detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                                 : detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
        if (ran) return;
      }
      auto func = PRAGMA_THREADS_FOR { runRange(static_cast<LongType>(start), static_cast<LongType>(stop)); };
      samediff::Threads::parallel_tad(func, 0, totalRows, 1, std::min<LongType>(totalRows, physMax));
    };

    if (xType == DataType::FLOAT32) {
      float* aPtr = A->bufferAsT<float>();
      float* bPtr = B->bufferAsT<float>();
      float* cPtr = C->bufferAsT<float>();
      const float alphaF = static_cast<float>(alpha);
      const float betaF = static_cast<float>(beta);
      const bool betaPresent = (beta != 0.0);

      dispatchBatchedRows([&](LongType start, LongType stop) {
        for (LongType rowIdx = start; rowIdx < stop; ++rowIdx) {
          const LongType b = rowIdx / M;
          const LongType m = rowIdx % M;
          float* aRow = aPtr + b * strideA + m * K;
          float* bBase = bPtr + b * strideB;
          float* cRow = cPtr + b * strideC + m * N;

          if (betaPresent) {
            PRAGMA_OMP_SIMD
            for (int n = 0; n < N; ++n) {
              cRow[n] *= betaF;
            }
          } else {
            PRAGMA_OMP_SIMD
            for (int n = 0; n < N; ++n) {
              cRow[n] = 0.0f;
            }
          }

          for (int k = 0; k < K; ++k) {
            const float aVal = alphaF * aRow[k];
            const float* bRow = bBase + k * N;
            PRAGMA_OMP_SIMD
            for (int n = 0; n < N; ++n) {
              cRow[n] += aVal * bRow[n];
            }
          }
        }
      });
    } else {
      double* aPtr = A->bufferAsT<double>();
      double* bPtr = B->bufferAsT<double>();
      double* cPtr = C->bufferAsT<double>();
      const bool betaPresent = (beta != 0.0);

      dispatchBatchedRows([&](LongType start, LongType stop) {
        for (LongType rowIdx = start; rowIdx < stop; ++rowIdx) {
          const LongType b = rowIdx / M;
          const LongType m = rowIdx % M;
          double* aRow = aPtr + b * strideA + m * K;
          double* bBase = bPtr + b * strideB;
          double* cRow = cPtr + b * strideC + m * N;

          if (betaPresent) {
            PRAGMA_OMP_SIMD
            for (int n = 0; n < N; ++n) {
              cRow[n] *= beta;
            }
          } else {
            PRAGMA_OMP_SIMD
            for (int n = 0; n < N; ++n) {
              cRow[n] = 0.0;
            }
          }

          for (int k = 0; k < K; ++k) {
            const double aVal = alpha * aRow[k];
            const double* bRow = bBase + k * N;
            PRAGMA_OMP_SIMD
            for (int n = 0; n < N; ++n) {
              cRow[n] += aVal * bRow[n];
            }
          }
        }
      });
    }
  } else if ((aRank == 3 || aRank == 4) && aRank == B->rankOf() && aRank == C->rankOf() &&
             xType == B->dataType() && xType == C->dataType() &&
             (xType == DataType::FLOAT32 || xType == DataType::DOUBLE) &&
             A->buffer() != nullptr && B->buffer() != nullptr && C->buffer() != nullptr &&
             A->buffer() != C->buffer() && B->buffer() != C->buffer() &&
             A->sizeAt(0) == B->sizeAt(0) && A->sizeAt(0) == C->sizeAt(0) &&
             (aRank == 3 || (A->sizeAt(1) == B->sizeAt(1) && A->sizeAt(1) == C->sizeAt(1))) &&
             A->sizeAt(-2) == M && A->sizeAt(-1) == K &&
             B->sizeAt(-2) == K && B->sizeAt(-1) == N &&
             C->sizeAt(-2) == M && C->sizeAt(-1) == N &&
             (K == 1 || A->strideAt(-1) == 1) && (N == 1 || C->strideAt(-1) == 1) &&
             ((N == 1 || B->strideAt(-1) == 1) || (K == 1 || B->strideAt(-2) == 1)) &&
             M > 0 && K > 0 && N > 0 && totalBatchSize > 0) {
    // Zero-alloc strided 3D/4D batched GEMM fast path (e.g. attention permute(0,2,1,3) V and
    // permute(0,2,3,1) K^T views in Kokoro ALBERT and Piper encoder): eliminates per-head subarray
    // allocations and dup('c') copies while preserving the slice fallback's exact alpha rounding.
    const LongType d1 = (aRank == 4) ? A->sizeAt(1) : 1;
    const LongType aS0 = A->strideAt(0);
    const LongType aS1 = (aRank == 4) ? A->strideAt(1) : 0;
    const LongType lda = A->strideAt(-2);
    const LongType bS0 = B->strideAt(0);
    const LongType bS1 = (aRank == 4) ? B->strideAt(1) : 0;
    const LongType bRowStride = B->strideAt(-2);
    const LongType bColStride = B->strideAt(-1);
    const bool bRowUnit = (N == 1 || bColStride == 1);
    const LongType cS0 = C->strideAt(0);
    const LongType cS1 = (aRank == 4) ? C->strideAt(1) : 0;
    const LongType ldc = C->strideAt(-2);
    const LongType totalRows = totalBatchSize * M;
    const LongType totalWorkOps = totalRows * static_cast<LongType>(K) * static_cast<LongType>(N);

    auto dispatchStridedRows = [&](auto&& runRange) {
      if (totalRows <= 1 || totalWorkOps < 16384) {
        if (totalRows > 0) runRange(0, totalRows);
        return;
      }
      const LongType physMax = std::min<LongType>(
          16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
      const bool useWide = totalWorkOps > 262144;
      const int nW = static_cast<int>(std::min<LongType>(
          totalRows, useWide ? std::min<LongType>(physMax, detail::cpuWideSpinPoolMaxThreads())
                             : std::min<LongType>(8, physMax)));
      if (nW >= 2) {
        using FnT = typename std::remove_reference<decltype(runRange)>::type;
        struct StridedSpinCtx {
          FnT* fn;
          LongType total;
          int workers;
        } ctx{&runRange, totalRows, nW};
        auto spinFn = +[](int taskId, void* raw) {
          auto* c = static_cast<StridedSpinCtx*>(raw);
          const LongType s0 = (static_cast<LongType>(taskId) * c->total) / c->workers;
          const LongType s1 = (static_cast<LongType>(taskId + 1) * c->total) / c->workers;
          if (s0 < s1) (*c->fn)(s0, s1);
        };
        const bool ran = useWide ? detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                                 : detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
        if (ran) return;
      }
      auto func = PRAGMA_THREADS_FOR { runRange(static_cast<LongType>(start), static_cast<LongType>(stop)); };
      samediff::Threads::parallel_tad(func, 0, totalRows, 1, std::min<LongType>(totalRows, physMax));
    };

    auto runStridedTyped = [&](auto tag) {
      using T = decltype(tag);
      const T* aPtr = A->bufferAsT<T>();
      const T* bPtr = B->bufferAsT<T>();
      T* cPtr = C->bufferAsT<T>();
      const T alphaT = static_cast<T>(alpha);
      const T betaT = static_cast<T>(beta);
      const bool alphaIsOne = (alpha == 1.0);
      const bool betaPresent = (beta != 0.0);

      dispatchStridedRows([&](LongType start, LongType stop) {
        std::vector<T> tmpRow;
        if (!alphaIsOne && betaPresent && bRowUnit) tmpRow.resize(static_cast<size_t>(N));
        for (LongType rowIdx = start; rowIdx < stop; ++rowIdx) {
          const LongType bIdx = rowIdx / M;
          const LongType m = rowIdx % M;
          const LongType b0 = (aRank == 4) ? (bIdx / d1) : bIdx;
          const LongType b1 = (aRank == 4) ? (bIdx % d1) : 0;
          const T* aRow = aPtr + b0 * aS0 + b1 * aS1 + m * lda;
          const T* bBase = bPtr + b0 * bS0 + b1 * bS1;
          T* cRow = cPtr + b0 * cS0 + b1 * cS1 + m * ldc;

          if (bRowUnit) {
            if (!alphaIsOne && betaPresent) {
              T* acc = tmpRow.data();
              PRAGMA_OMP_SIMD
              for (int n = 0; n < N; ++n) acc[n] = static_cast<T>(0);
              for (int k = 0; k < K; ++k) {
                const T aVal = aRow[k];
                const T* bRow = bBase + k * bRowStride;
                PRAGMA_OMP_SIMD
                for (int n = 0; n < N; ++n) acc[n] += aVal * bRow[n];
              }
              PRAGMA_OMP_SIMD
              for (int n = 0; n < N; ++n) cRow[n] = alphaT * acc[n] + betaT * cRow[n];
            } else {
              if (betaPresent) {
                PRAGMA_OMP_SIMD
                for (int n = 0; n < N; ++n) cRow[n] *= betaT;
              } else {
                PRAGMA_OMP_SIMD
                for (int n = 0; n < N; ++n) cRow[n] = static_cast<T>(0);
              }
              for (int k = 0; k < K; ++k) {
                const T aVal = aRow[k];
                const T* bRow = bBase + k * bRowStride;
                PRAGMA_OMP_SIMD
                for (int n = 0; n < N; ++n) cRow[n] += aVal * bRow[n];
              }
              if (!alphaIsOne) {
                PRAGMA_OMP_SIMD
                for (int n = 0; n < N; ++n) cRow[n] *= alphaT;
              }
            }
          } else {
            // B has unit stride along K (e.g. permute(0, 2, 3, 1) K^T view): dot product per column n.
            for (int n = 0; n < N; ++n) {
              const T* bCol = bBase + n * bColStride;
              T sum = static_cast<T>(0);
              PRAGMA_OMP_SIMD
              for (int k = 0; k < K; ++k) sum += aRow[k] * bCol[k];
              if (betaPresent) {
                cRow[n] = alphaT * sum + betaT * cRow[n];
              } else {
                cRow[n] = alphaIsOne ? sum : (alphaT * sum);
              }
            }
          }
        }
      });
    };

    if (xType == DataType::FLOAT32) {
      runStridedTyped(float{});
    } else {
      runStridedTyped(double{});
    }
  } else {
    // Generic slice-based fallback for non-contiguous or unsupported types
    const LongType outerBatchSize = A->sizeAt(0);
    for (LongType b = 0; b < outerBatchSize; ++b) {
      auto aSlice = (*A)(b, {0});
      auto bSlice = (*B)(b, {0});
      auto cSlice = (*C)(b, {0});
      mmul(aSlice, bSlice, cSlice, alpha, beta);
      delete aSlice;
      delete bSlice;
      delete cSlice;
    }
  }
}

//////////////////////////////////////////////////////////////////////////
bool MmulHelper::mmulBatched(NDArray* A, NDArray* B, NDArray* C,
                              double alpha, double beta) {
  // Device-memory backends must stay entirely on their backend-owned execution
  // path. A failed fast path is followed by the backend's general batched
  // implementation; host BLAS and the manual host kernel are CPU-only.
  if (sd::graph::dspHasDeviceMemory()) {
    if (tryBlasStridedBatched(A, B, C, alpha, beta)) {
      return true;
    }
    mmulNxN(A, B, C, alpha, beta, C->ordering());
    return true;
  }

  // Try CPU backends in order of preference:
  // 1. OneDNN (single batched primitive - most efficient for bf16/f16)
  if (tryOneDnnBatched(A, B, C, alpha, beta)) {
    return true;
  }

  // 2. MKL strided batch GEMM (cblas_sgemm_batch_strided) - most efficient for f32/f64
  //    This is faster than pointer-array batch GEMM as it avoids building pointer arrays
  if (tryBlasStridedBatched(A, B, C, alpha, beta)) {
    return true;
  }

  // 3. BLAS pointer-array batched GEMM (cblas_sgemm_batch)
  if (tryBlasBatched(A, B, C, alpha, beta)) {
    return true;
  }

  // 4. Per-batch BLAS calls
  if (tryBlasPerBatch(A, B, C, alpha, beta)) {
    return true;
  }

  // 5. Manual parallel implementation (CPU only).
  manualBatchedGemm(A, B, C, alpha, beta);
  return true;
}

// ============================================================================
// TENSOR DOT OPERATIONS
// ============================================================================

//////////////////////////////////////////////////////////////////////////
NDArray* MmulHelper::tensorDot(NDArray* A, NDArray* B,
                               const std::initializer_list<LongType>& axesA,
                               const std::initializer_list<LongType>& axesB) {
  std::vector<LongType> aA(axesA);
  std::vector<LongType> aB(axesB);
  return tensorDot(A, B, aA, aB);
}

//////////////////////////////////////////////////////////////////////////
NDArray* MmulHelper::tensorDot(NDArray* A, NDArray* B, const std::vector<LongType>& axesA,
                               const std::vector<LongType>& axesB) {
  std::vector<LongType> permutAt, permutBt;
  std::vector<LongType> shapeAt, shapeBt;

  auto outShape = ShapeUtils::evalShapeForTensorDot(A, B, axesA, axesB, permutAt, permutBt, shapeAt, shapeBt);

  NDArray* aP = permutAt.empty() ? A : A->permute(permutAt, false, false);
  NDArray* bP = permutBt.empty() ? B : B->permute(permutBt, false, false);

  // Both operands flatten their axes in logical (C) order whatever their memory order, so the
  // contracted elements pair up and the free axes come back in outShape's order.
  NDArray* aPR = aP->isSameShape(shapeAt) ? aP : aP->reshape('c', shapeAt);
  NDArray* bPR = bP->isSameShape(shapeBt) ? bP : bP->reshape('c', shapeBt);

  NDArray* c = mmul(aPR, bPR, nullptr, 1.0, 0.0);
  c->reshapei('c', outShape);

  if (aPR != A && aPR != aP) delete aPR;
  if (bPR != B && bPR != bP) delete bPR;
  if (aP != A) delete aP;
  if (bP != B) delete bP;

  return c;
}

//////////////////////////////////////////////////////////////////////////
void MmulHelper::computeNewShapesAndAxes(
    NDArray& as_, const std::vector<LongType>& axes_a,
    NDArray& bs, const std::vector<LongType>& axes_b,
    std::vector<LongType>& newshape_a, std::vector<LongType>& newaxes_a,
    std::vector<LongType>& newshape_b, std::vector<LongType>& newaxes_b) {

  const int aRank = as_.rankOf();
  const int bRank = bs.rankOf();

  std::vector<LongType> notin_a;
  for (int k = 0; k < aRank; ++k) {
    if (std::find(axes_a.begin(), axes_a.end(), k) == axes_a.end())
      notin_a.push_back(k);
  }

  newaxes_a.clear();
  std::copy(notin_a.begin(), notin_a.end(), std::back_inserter(newaxes_a));
  std::copy(axes_a.begin(), axes_a.end(), std::back_inserter(newaxes_a));

  LongType N2_a = std::accumulate(axes_a.begin(), axes_a.end(), 1L, [&](LongType product, LongType i) {
    return product * as_.sizeAt(i);
  });

  newshape_a.clear();
  newshape_a.push_back(std::accumulate(notin_a.begin(), notin_a.end(), 1L, [&](LongType product, LongType i) {
    return product * as_.sizeAt(i);
  }));
  newshape_a.push_back(N2_a);

  std::vector<LongType> notin_b;
  for (int k = 0; k < bRank; ++k) {
    if (std::find(axes_b.begin(), axes_b.end(), k) == axes_b.end())
      notin_b.push_back(k);
  }

  newaxes_b.clear();
  std::copy(axes_b.begin(), axes_b.end(), std::back_inserter(newaxes_b));
  std::copy(notin_b.begin(), notin_b.end(), std::back_inserter(newaxes_b));

  LongType N2_b = std::accumulate(axes_b.begin(), axes_b.end(), 1L, [&](LongType product, LongType i) {
    return product * bs.sizeAt(i);
  });

  newshape_b.clear();
  newshape_b.push_back(N2_b);
  newshape_b.push_back(std::accumulate(notin_b.begin(), notin_b.end(), 1L, [&](LongType product, LongType i) {
    return product * bs.sizeAt(i);
  }));
}

//////////////////////////////////////////////////////////////////////////
void MmulHelper::tensorDot2(NDArray* a, NDArray* b, NDArray* c, const std::vector<LongType>& axes_a,
                            const std::vector<LongType>& axes_b, std::vector<LongType>& permutAt,
                            std::vector<LongType>& permuteBt, std::vector<LongType>& permuteCt,
                            NDArray* realFinalResult) {
  NDArray* cP = permuteCt.empty() ? c : c->permute(permuteCt, false, false);

  std::vector<LongType> newshape_a, newaxes_a, newshape_b, newaxes_b;
  computeNewShapesAndAxes(*a, axes_a, *b, axes_b, newshape_a, newaxes_a, newshape_b, newaxes_b);

  NDArray* aP = permutAt.empty() ? a : a->permute(permutAt, false, false);
  NDArray* bP = permuteBt.empty() ? b : b->permute(permuteBt, false, false);

  // reshape (copyToNewBuff=false) returns a view sharing the source's DataBuffer when the strides
  // allow one, and a dense copy with its own DataBuffer otherwise.
  NDArray* aPermuted = aP->permute(newaxes_a, false, false);
  NDArray* aPR = aPermuted->reshape('c', newshape_a, false);

  NDArray* bPermuted = bP->permute(newaxes_b, false, false);
  NDArray* bPR = bPermuted->reshape('c', newshape_b, false);

  std::vector<LongType> requiredCshape = {aPR->sizeAt(0), bPR->sizeAt(1)};
  NDArray* cPR = cP->reshape('f', requiredCshape, false);

  mmul(aPR, bPR, cPR, 1.0, 0.0);

  // Tell a copy from a view by DataBuffer identity, never by host pointer: buffer() is null for
  // device-only arrays during graph execution, and outside it allocates and syncs a host copy.
  if (cPR->getDataBuffer() != cP->getDataBuffer()) {
    // cPR is a copy: write the product back through cP's strides, pairing elements in the F order
    // cPR was flattened in (an assign across shapes would pair them differently)
    std::vector<LongType> cPShape(cP->shapeOf(), cP->shapeOf() + cP->rankOf());
    NDArray* product = cPR->reshape('f', cPShape, false);
    cP->assign(product);
    delete product;
  }

  if (realFinalResult != nullptr && realFinalResult != c) {
    realFinalResult->assign(c);
  }

  // Every wrapper created here is deleted: a view wrapper never frees the storage it shares,
  // and a copy owns its buffer.
  if (aPR != aPermuted) delete aPR;
  if (aPermuted != aP) delete aPermuted;
  if (aP != a) delete aP;

  if (bPR != bPermuted) delete bPR;
  if (bPermuted != bP) delete bPermuted;
  if (bP != b) delete bP;

  if (cPR != cP) delete cPR;
  if (cP != c) delete cP;
}

//////////////////////////////////////////////////////////////////////////
void MmulHelper::tensorDot(NDArray* a, NDArray* b, NDArray* c,
                           std::vector<LongType>& axes_a, std::vector<LongType>& axes_b,
                           std::vector<LongType>& permutForC) {
  std::vector<LongType> permutAt, permutBt;
  std::vector<LongType> shapeAt, shapeBt;
  ShapeUtils::evalShapeForTensorDot(a, b, axes_a, axes_b, permutAt, permutBt, shapeAt, shapeBt);

  NDArray* cP = permutForC.empty() ? c : c->permute(permutForC, false, false);
  NDArray* aP = permutAt.empty() ? a : a->permute(permutAt, false, false);
  NDArray* bP = permutBt.empty() ? b : b->permute(permutBt, false, false);

  // A, B and C flatten their axes in logical (C) order whatever their memory order, so the
  // contracted elements pair up and the free axes land where permutForC puts them. reshape
  // (copyToNewBuff=false) returns a view sharing the source's DataBuffer when the strides allow
  // one, and a dense copy with its own DataBuffer otherwise.
  NDArray* aPR = aP->isSameShape(shapeAt) ? aP : aP->reshape('c', shapeAt, false);
  NDArray* bPR = bP->isSameShape(shapeBt) ? bP : bP->reshape('c', shapeBt, false);

  std::vector<LongType> requiredCshape = {aPR->sizeAt(0), bPR->sizeAt(1)};
  NDArray* cPR = cP->isSameShape(requiredCshape) ? cP : cP->reshape('c', requiredCshape, false);

  mmul(aPR, bPR, cPR, 1.0, 0.0);

  // Tell a copy from a view by DataBuffer identity, never by host pointer: buffer() is null for
  // device-only arrays during graph execution (two copies compare equal and the product is
  // dropped from the captured graph), and outside it allocates and syncs a host copy.
  if (cPR->getDataBuffer() != cP->getDataBuffer()) {
    // cPR is a copy: write the product back through cP's strides, element for element in the
    // same logical order (an assign across shapes would pair the elements differently)
    std::vector<LongType> cPShape(cP->shapeOf(), cP->shapeOf() + cP->rankOf());
    NDArray* product = cPR->reshape('c', cPShape, false);
    cP->assign(product);
    if (product != cPR) delete product;
  }

  // Every wrapper created here is deleted: a view wrapper never frees the storage it shares,
  // and a copy owns its buffer.
  if (aPR != aP) delete aPR;
  if (bPR != bP) delete bPR;
  if (cPR != cP) delete cPR;
  if (aP != a) delete aP;
  if (bP != b) delete bP;
  if (cP != c) delete cP;
}

#ifndef __JAVACPP_HACK__
//////////////////////////////////////////////////////////////////////////
void MmulHelper::tensorDot(NDArray* a, NDArray* b, NDArray* c,
                           std::vector<std::vector<LongType>>& modifA,
                           std::vector<std::vector<LongType>>& modifB,
                           std::vector<std::vector<LongType>>& modifC) {
  NDArray *aPR(const_cast<NDArray*>(a)), *bPR(const_cast<NDArray*>(b));
  std::string whatToDoWithA, whatToDoWithB, whatToDoWithC;

  for (const auto& arr : modifA)
    whatToDoWithA = (std::find(arr.begin(), arr.end(), 0) != arr.end())
                    ? whatToDoWithA + "p" : whatToDoWithA + "r";
  for (const auto& arr : modifB)
    whatToDoWithB = (std::find(arr.begin(), arr.end(), 0) != arr.end())
                    ? whatToDoWithB + "p" : whatToDoWithB + "r";
  for (const auto& arr : modifC)
    whatToDoWithC = (std::find(arr.begin(), arr.end(), 0) != arr.end())
                    ? whatToDoWithC + "p" : whatToDoWithC + "r";

  // The modifiers are permutations and logical (C order) reshapes: a reshape keeps an array's
  // elements in C order whatever its memory order, as the callers' axis bookkeeping assumes.
  // reshape/reshapei give a view when the strides allow one and a copy otherwise.
  if (!whatToDoWithA.empty())
    aPR = (whatToDoWithA[0] == 'p') ? a->permute(modifA[0], false, false)
                                    : a->reshape('c', modifA[0], false);
  if (!whatToDoWithB.empty())
    bPR = (whatToDoWithB[0] == 'p') ? b->permute(modifB[0], false, false)
                                    : b->reshape('c', modifB[0], false);

  for (size_t i = 1; i < whatToDoWithA.size(); ++i)
    if (whatToDoWithA[i] == 'p')
      aPR->permutei(modifA[i], false, false);
    else
      aPR->reshapei('c', modifA[i]);

  for (size_t i = 1; i < whatToDoWithB.size(); ++i)
    if (whatToDoWithB[i] == 'p')
      bPR->permutei(modifB[i], false, false);
    else
      bPR->reshapei('c', modifB[i]);

  std::vector<NDArray*> cArrs = {c};
  if (!whatToDoWithC.empty()) {
    cArrs = std::vector<NDArray*>(whatToDoWithC.size() + 1, c);
    for (size_t i = 0; i < cArrs.size() - 1; ++i)
      cArrs[i + 1] = (whatToDoWithC[i] == 'p')
                     ? cArrs[i]->permute(modifC[i], false, false)
                     : cArrs[i]->reshape('c', modifC[i], false);
  }

  mmul(aPR, bPR, cArrs[cArrs.size() - 1], 1.0, 0.0);

  if (!whatToDoWithC.empty()) {
    for (int i = cArrs.size() - 1; i > 0; --i) {
      // A permute or reshape view shares its source's DataBuffer; a reshape copy has its own.
      // (Host pointers can't tell them apart: buffer() is null for device-only arrays during
      // graph execution, and outside it allocates and syncs a host copy.)
      if (cArrs[i]->getDataBuffer() != cArrs[i - 1]->getDataBuffer()) {
        // When the reshape created a copy, the result must be written back
        // through the intermediate view. Reshape the result to match the
        // target's shape so assign can do a correct element-wise copy.
        if (cArrs[i]->lengthOf() == cArrs[i - 1]->lengthOf() &&
            !cArrs[i]->isSameShape(cArrs[i - 1])) {
          std::vector<LongType> shapeVec(cArrs[i - 1]->shapeOf(), cArrs[i - 1]->shapeOf() + cArrs[i - 1]->rankOf());
          auto reshaped = cArrs[i]->reshape('c', shapeVec, false);
          cArrs[i - 1]->assign(reshaped);
          delete reshaped;
        } else {
          cArrs[i - 1]->assign(cArrs[i]);
        }
      }
      delete cArrs[i];
    }
  }

  if (aPR != a) delete aPR;
  if (bPR != b) delete bPR;
}

//////////////////////////////////////////////////////////////////////////
NDArray* MmulHelper::tensorDot(NDArray* a, NDArray* b,
                               std::vector<std::vector<LongType>>& modifA,
                               std::vector<std::vector<LongType>>& modifB) {
  NDArray *aPR(const_cast<NDArray*>(a)), *bPR(const_cast<NDArray*>(b));
  std::string whatToDoWithA, whatToDoWithB;

  for (const auto& arr : modifA)
    whatToDoWithA = (std::find(arr.begin(), arr.end(), 0) != arr.end())
                    ? whatToDoWithA + "p" : whatToDoWithA + "r";
  for (const auto& arr : modifB)
    whatToDoWithB = (std::find(arr.begin(), arr.end(), 0) != arr.end())
                    ? whatToDoWithB + "p" : whatToDoWithB + "r";

  // Permutations and logical (C order) reshapes, as in the overload that writes into c
  if (!whatToDoWithA.empty())
    aPR = (whatToDoWithA[0] == 'p') ? a->permute(modifA[0], false, false)
                                    : a->reshape('c', modifA[0], false);
  if (!whatToDoWithB.empty())
    bPR = (whatToDoWithB[0] == 'p') ? b->permute(modifB[0], false, false)
                                    : b->reshape('c', modifB[0], false);

  for (size_t i = 1; i < whatToDoWithA.size(); ++i)
    if (whatToDoWithA[i] == 'p')
      aPR->permutei(modifA[i], false, false);
    else
      aPR->reshapei('c', modifA[i]);

  for (size_t i = 1; i < whatToDoWithB.size(); ++i)
    if (whatToDoWithB[i] == 'p')
      bPR->permutei(modifB[i], false, false);
    else
      bPR->reshapei('c', modifB[i]);

  NDArray* result = mmul(aPR, bPR, nullptr, 1.0, 0.0);

  return result;
}
#endif

//////////////////////////////////////////////////////////////////////////
bool MmulHelper::resolveTranspose(sd::NDArray& a, sd::NDArray& b, bool& transA, bool& transB) {
  int rowsA = a.sizeAt(-2);
  int colsA = a.sizeAt(-1);
  int rowsB = b.sizeAt(-2);
  int colsB = b.sizeAt(-1);

  transA = false;
  transB = false;

  if (colsA == rowsB) {
    return true;
  } else if (rowsA == rowsB) {
    transA = true;
    return true;
  } else if (colsA == colsB) {
    transB = true;
    return true;
  }
  return false;
}

// ============================================================================
// HIGH-LEVEL MATMUL WITH TRANSPOSE SUPPORT
// ============================================================================

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__aarch64__)) && !defined(__CUDACC__)
namespace {

static inline void mmulSpinPause_() {
#if defined(__x86_64__)
  _mm_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

struct MmulDecodeTopology_ {
  static constexpr int kMaxCpuMap = 256;
  int maxThreads = 1;
  int maxWideThreads = 1;
  int decodeWorkerCount = 0;
  std::vector<int> workerCpus;       // -1 = unpinned
  std::vector<int> workerPhysCore;   // physical core index [0..totalPhys-1] or -1
  std::vector<int> workerDomain;     // L3 domain index [0..numDomains-1] or -1
  int cpuToPhysCore[kMaxCpuMap];     // logical CPU (incl. SMT siblings) -> physical core id
  int cpuToDomain[kMaxCpuMap];       // logical CPU (incl. SMT siblings) -> L3 domain id
  MmulDecodeTopology_() {
    for (int i = 0; i < kMaxCpuMap; ++i) {
      cpuToPhysCore[i] = -1;
      cpuToDomain[i] = -1;
    }
  }
};

static const MmulDecodeTopology_& mmulImplDetectDecodeTopology_() {
  static const MmulDecodeTopology_ topo = []() -> MmulDecodeTopology_ {
    MmulDecodeTopology_ out;
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    const bool haveMask = (sched_getaffinity(0, sizeof(cpu_set_t), &allowed) == 0);
    std::map<std::pair<int, int>, int> coreToPhysId;
    std::map<std::string, int> l3KeyToDom;
    std::vector<std::vector<int>> domCpus;
    for (int cpu = 0; cpu < 1024; ++cpu) {
      if (haveMask && (cpu >= CPU_SETSIZE || !CPU_ISSET(cpu, &allowed))) continue;
      std::ifstream pkgFile("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id");
      std::ifstream coreFile("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id");
      if (!pkgFile.is_open() || !coreFile.is_open()) continue;
      int pkg = 0, core = 0;
      if (!(pkgFile >> pkg) || !(coreFile >> core)) continue;
      std::string l3Key = "pkg" + std::to_string(pkg);
      {
        std::ifstream l3File("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache/index3/shared_cpu_list");
        std::string line;
        if (l3File.is_open() && std::getline(l3File, line) && !line.empty()) l3Key = line;
      }
      int domIdx = 0;
      auto dIt = l3KeyToDom.find(l3Key);
      if (dIt == l3KeyToDom.end()) {
        domIdx = static_cast<int>(domCpus.size());
        l3KeyToDom[l3Key] = domIdx;
        domCpus.emplace_back();
      } else {
        domIdx = dIt->second;
      }
      int physId = 0;
      bool isFirstLogical = false;
      auto cIt = coreToPhysId.find({pkg, core});
      if (cIt == coreToPhysId.end()) {
        physId = static_cast<int>(coreToPhysId.size());
        coreToPhysId[{pkg, core}] = physId;
        isFirstLogical = true;
      } else {
        physId = cIt->second;
      }
      if (cpu >= 0 && cpu < MmulDecodeTopology_::kMaxCpuMap) {
        out.cpuToPhysCore[cpu] = physId;
        out.cpuToDomain[cpu] = domIdx;
      }
      if (isFirstLogical) {
        domCpus[domIdx].push_back(cpu);
      }
    }
    const int totalPhys = static_cast<int>(coreToPhysId.size());
    if (totalPhys > 0 && !domCpus.empty()) {
      const int l3Cores = static_cast<int>(domCpus[0].size());
      auto pushWorker = [&](int cpu, int domIdx) {
        out.workerCpus.push_back(cpu);
        out.workerPhysCore.push_back(
            (cpu >= 0 && cpu < MmulDecodeTopology_::kMaxCpuMap) ? out.cpuToPhysCore[cpu] : -1);
        out.workerDomain.push_back(domIdx);
      };
      if (domCpus.size() >= 2 && totalPhys >= 8) {
        // Multi-CCD / multi-L3 system (e.g. dual-CCD Zen 3): decode calls run up to 8 active threads
        // (l3Cores) across the first 8 workers (4+4 cross-CCD) to stay below all-core PPT boost
        // throttling; wide compute-bound calls (prefill GEMM, Vision xw_plus_b) can wake all
        // remaining physical cores (totalPhys, e.g. 16) with zero-futex spin dispatch while keeping
        // the extra workers parked on cv.wait during decode.
        out.maxThreads = std::max(1, std::min(totalPhys, l3Cores));
        const int wantDecodeWorkers = std::min(totalPhys, out.maxThreads);
        std::vector<size_t> cursors(domCpus.size(), 0);
        const auto& dom0 = domCpus[0];
        size_t dom0Pos = dom0.size();
        while (static_cast<int>(out.workerCpus.size()) < wantDecodeWorkers) {
          bool added = false;
          for (size_t d = 1; d < domCpus.size() && static_cast<int>(out.workerCpus.size()) < wantDecodeWorkers; ++d) {
            const auto& vec = domCpus[d];
            if (cursors[d] < vec.size()) {
              pushWorker(vec[cursors[d]++], static_cast<int>(d));
              added = true;
            }
          }
          if (static_cast<int>(out.workerCpus.size()) < wantDecodeWorkers && dom0Pos > 1) {
            pushWorker(dom0[--dom0Pos], 0);
            added = true;
          }
          if (!added) break;
        }
        out.decodeWorkerCount = static_cast<int>(out.workerCpus.size());
        if (out.decodeWorkerCount < out.maxThreads - 1) {
          out.maxThreads = out.decodeWorkerCount + 1;
        }
        const int wantAllWorkers = std::min(totalPhys, 32);
        while (static_cast<int>(out.workerCpus.size()) < wantAllWorkers) {
          bool added = false;
          for (size_t d = 1; d < domCpus.size() && static_cast<int>(out.workerCpus.size()) < wantAllWorkers; ++d) {
            const auto& vec = domCpus[d];
            if (cursors[d] < vec.size()) {
              pushWorker(vec[cursors[d]++], static_cast<int>(d));
              added = true;
            }
          }
          if (static_cast<int>(out.workerCpus.size()) < wantAllWorkers && dom0Pos > 0) {
            pushWorker(dom0[--dom0Pos], 0);
            added = true;
          }
          if (!added) break;
        }
        out.maxWideThreads = std::max(out.maxThreads, std::min(totalPhys, static_cast<int>(out.workerCpus.size())));
        return out;
      }
      out.maxThreads = std::max(1, l3Cores);
      const auto& dom0 = domCpus[0];
#if defined(__aarch64__)
      // On heterogeneous ARM64 big.LITTLE SoCs (e.g. Pixel Tensor G3: 1x X3 + 4x A715 + 4x A510),
      // splitting equal rows across LITTLE cores causes big/mid cores to spin-wait for slow LITTLE
      // stragglers and inflates background CPU usage. Filter to performance cores via Linux EAS
      // cpu_capacity (fallback: cpuinfo_max_freq) when heterogeneity is detected.
      std::vector<std::pair<long long, int>> scoredCpus;
      scoredCpus.reserve(dom0.size());
      long long maxCap = 0, minCap = std::numeric_limits<long long>::max();
      bool allHaveCap = !dom0.empty();
      for (int cpu : dom0) {
        std::ifstream capFile("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpu_capacity");
        long long cap = 0;
        if (capFile.is_open() && (capFile >> cap) && cap > 0) {
          scoredCpus.emplace_back(cap, cpu);
          maxCap = std::max(maxCap, cap);
          minCap = std::min(minCap, cap);
        } else {
          allHaveCap = false;
          break;
        }
      }
      int perfThresholdPct = 50;
      if (!allHaveCap) {
        scoredCpus.clear();
        maxCap = 0;
        minCap = std::numeric_limits<long long>::max();
        bool allHaveFreq = !dom0.empty();
        for (int cpu : dom0) {
          std::ifstream freqFile("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/cpuinfo_max_freq");
          long long freq = 0;
          if (freqFile.is_open() && (freqFile >> freq) && freq > 0) {
            scoredCpus.emplace_back(freq, cpu);
            maxCap = std::max(maxCap, freq);
            minCap = std::min(minCap, freq);
          } else {
            allHaveFreq = false;
            break;
          }
        }
        allHaveCap = allHaveFreq;
        perfThresholdPct = 68;
      }
      if (allHaveCap && maxCap > minCap && scoredCpus.size() >= 2) {
        const long long cutoff = (maxCap * perfThresholdPct) / 100;
        std::vector<std::pair<long long, int>> perfCpus;
        for (const auto& entry : scoredCpus) {
          if (entry.first >= cutoff) perfCpus.push_back(entry);
        }
        if (perfCpus.size() >= 2 && perfCpus.size() < scoredCpus.size()) {
          std::sort(perfCpus.begin(), perfCpus.end(),
                    [](const auto& a, const auto& b) {
                      return a.first != b.first ? a.first > b.first : a.second > b.second;
                    });
          out.maxThreads = static_cast<int>(perfCpus.size());
          for (const auto& entry : perfCpus) {
            pushWorker(entry.second, 0);
          }
          out.decodeWorkerCount = static_cast<int>(out.workerCpus.size());
          out.maxWideThreads = out.maxThreads;
          return out;
        }
      }
      // On small single-cluster ARM64 systems (e.g. 4-core Cortex-A72 Pi 4B with one shared L2),
      // hard-pinning spin workers onto CPUs 0..3 collides directly with OpenBLAS / ACL / JVM threads
      // on the exact same 4 cores. Leave workers unpinned so the Linux scheduler can migrate cleanly.
      const bool pinSingleClusterWorkers = (totalPhys > 4);
#else
      const bool pinSingleClusterWorkers = true;
#endif
      const int wantWorkers = std::min(static_cast<int>(dom0.size()), out.maxThreads);
      for (size_t i = dom0.size(); i > 0 && static_cast<int>(out.workerCpus.size()) < wantWorkers; --i) {
        if (pinSingleClusterWorkers) {
          pushWorker(dom0[i - 1], 0);
        } else {
          out.workerCpus.push_back(-1);
          out.workerPhysCore.push_back(-1);
          out.workerDomain.push_back(0);
        }
      }
      out.decodeWorkerCount = static_cast<int>(out.workerCpus.size());
      if (out.decodeWorkerCount < out.maxThreads - 1) {
        out.maxThreads = out.decodeWorkerCount + 1;
      }
      out.maxWideThreads = out.maxThreads;
      return out;
    }
#endif
    const unsigned hc = std::thread::hardware_concurrency();
    out.maxThreads = hc > 0 ? static_cast<int>(hc) : 1;
    out.maxWideThreads = out.maxThreads;
    const int nW = std::max(0, out.maxThreads - 1);
    out.decodeWorkerCount = nW;
    out.workerCpus.assign(static_cast<size_t>(nW), -1);
    out.workerPhysCore.assign(static_cast<size_t>(nW), -1);
    out.workerDomain.assign(static_cast<size_t>(nW), -1);
    return out;
  }();
  return topo;
}

#if defined(__x86_64__)
template <int NVECS, bool Accumulate>
static __attribute__((target("avx2,fma"))) void mmulImplF32RowMajorM1Tile_(
    const float* aRow, const float* bBase, float* cRow,
    sd::LongType kBegin, sd::LongType kEnd, sd::LongType n0, sd::LongType ykS) {
  __m256 acc[NVECS];
  float* dst = cRow + n0;
  if constexpr (Accumulate) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 12
#endif
    for (int v = 0; v < NVECS; ++v) acc[v] = _mm256_loadu_ps(dst + v * 8);
  } else {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 12
#endif
    for (int v = 0; v < NVECS; ++v) acc[v] = _mm256_setzero_ps();
  }
  const float* yr = bBase + kBegin * ykS + n0;
  for (sd::LongType k = kBegin; k < kEnd; ++k) {
    const __m256 va = _mm256_set1_ps(aRow[k]);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 12
#endif
    for (int v = 0; v < NVECS; ++v) {
      acc[v] = _mm256_fmadd_ps(va, _mm256_loadu_ps(yr + v * 8), acc[v]);
    }
    yr += ykS;
  }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 12
#endif
  for (int v = 0; v < NVECS; ++v) {
    _mm256_storeu_ps(dst + v * 8, acc[v]);
  }
}

template <bool Accumulate>
static void mmulImplF32RowMajorM1RangeK_(
    const float* aRow, const float* bBase, float* cRow,
    sd::LongType kBegin, sd::LongType kEnd, sd::LongType n0, sd::LongType n1, sd::LongType ykS) {
  sd::LongType c = n0;
  for (; c + 96 <= n1; c += 96) {
    mmulImplF32RowMajorM1Tile_<12, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);
  }
  const sd::LongType remVecs = (n1 - c) / 8;
  switch (remVecs) {
    case 11: mmulImplF32RowMajorM1Tile_<11, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS); c += 88; break;
    case 10: mmulImplF32RowMajorM1Tile_<10, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS); c += 80; break;
    case 9:  mmulImplF32RowMajorM1Tile_<9, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 72; break;
    case 8:  mmulImplF32RowMajorM1Tile_<8, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 64; break;
    case 7:  mmulImplF32RowMajorM1Tile_<7, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 56; break;
    case 6:  mmulImplF32RowMajorM1Tile_<6, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 48; break;
    case 5:  mmulImplF32RowMajorM1Tile_<5, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 40; break;
    case 4:  mmulImplF32RowMajorM1Tile_<4, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 32; break;
    case 3:  mmulImplF32RowMajorM1Tile_<3, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 24; break;
    case 2:  mmulImplF32RowMajorM1Tile_<2, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 16; break;
    case 1:  mmulImplF32RowMajorM1Tile_<1, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 8;  break;
    default: break;
  }
  if (c < n1) {
    for (sd::LongType col = c; col < n1; ++col) {
      float acc = Accumulate ? cRow[col] : 0.0f;
      const float* bp = bBase + kBegin * ykS + col;
      for (sd::LongType k = kBegin; k < kEnd; ++k) {
        acc = std::fmaf(aRow[k], *bp, acc);
        bp += ykS;
      }
      cRow[col] = acc;
    }
  }
}

static void mmulImplF32RowMajorM1Avx2_(
    const float* aRow, const float* bBase, float* cRow,
    sd::LongType K, sd::LongType n0, sd::LongType n1, sd::LongType ykS) {
  if (ykS >= 4096 && (n1 - n0) > 256 && K > 64) {
    constexpr sd::LongType kColBlock = 1024;
    constexpr sd::LongType kRowBlock = 64;
    for (sd::LongType c0 = n0; c0 < n1; c0 += kColBlock) {
      const sd::LongType c1 = (c0 + kColBlock < n1) ? (c0 + kColBlock) : n1;
      for (sd::LongType k0 = 0; k0 < K; k0 += kRowBlock) {
        const sd::LongType k1 = (k0 + kRowBlock < K) ? (k0 + kRowBlock) : K;
        if (k0 == 0) {
          mmulImplF32RowMajorM1RangeK_<false>(aRow, bBase, cRow, k0, k1, c0, c1, ykS);
        } else {
          mmulImplF32RowMajorM1RangeK_<true>(aRow, bBase, cRow, k0, k1, c0, c1, ykS);
        }
      }
    }
    return;
  }
  mmulImplF32RowMajorM1RangeK_<false>(aRow, bBase, cRow, 0, K, n0, n1, ykS);
}

static __attribute__((target("avx2,fma"))) void mmulImplF32KContigM1Avx2_(
    const float* aRow, const float* bBase, float* cRow,
    sd::LongType K, sd::LongType n0, sd::LongType n1, sd::LongType ynS) {
  sd::LongType n = n0;
  const sd::LongType kVec16 = (K / 16) * 16;
  const sd::LongType kVec8 = (K / 8) * 8;
  for (; n + 4 <= n1; n += 4) {
    const float* b0 = bBase + (n + 0) * ynS;
    const float* b1 = bBase + (n + 1) * ynS;
    const float* b2 = bBase + (n + 2) * ynS;
    const float* b3 = bBase + (n + 3) * ynS;
    __m256 s0a = _mm256_setzero_ps(), s0b = _mm256_setzero_ps();
    __m256 s1a = _mm256_setzero_ps(), s1b = _mm256_setzero_ps();
    __m256 s2a = _mm256_setzero_ps(), s2b = _mm256_setzero_ps();
    __m256 s3a = _mm256_setzero_ps(), s3b = _mm256_setzero_ps();
    sd::LongType k = 0;
    for (; k < kVec16; k += 16) {
      if (k + 48 < K) {
        _mm_prefetch(reinterpret_cast<const char*>(b0 + k + 48), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(b1 + k + 48), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(b2 + k + 48), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(b3 + k + 48), _MM_HINT_T0);
      }
      const __m256 va0 = _mm256_loadu_ps(aRow + k);
      const __m256 va1 = _mm256_loadu_ps(aRow + k + 8);
      s0a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b0 + k), s0a);
      s0b = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b0 + k + 8), s0b);
      s1a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b1 + k), s1a);
      s1b = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b1 + k + 8), s1b);
      s2a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b2 + k), s2a);
      s2b = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b2 + k + 8), s2b);
      s3a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b3 + k), s3a);
      s3b = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b3 + k + 8), s3b);
    }
    s0a = _mm256_add_ps(s0a, s0b);
    s1a = _mm256_add_ps(s1a, s1b);
    s2a = _mm256_add_ps(s2a, s2b);
    s3a = _mm256_add_ps(s3a, s3b);
    for (; k < kVec8; k += 8) {
      const __m256 va0 = _mm256_loadu_ps(aRow + k);
      s0a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b0 + k), s0a);
      s1a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b1 + k), s1a);
      s2a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b2 + k), s2a);
      s3a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b3 + k), s3a);
    }
    __m128 h0 = _mm_add_ps(_mm256_castps256_ps128(s0a), _mm256_extractf128_ps(s0a, 1));
    __m128 h1 = _mm_add_ps(_mm256_castps256_ps128(s1a), _mm256_extractf128_ps(s1a, 1));
    __m128 h2 = _mm_add_ps(_mm256_castps256_ps128(s2a), _mm256_extractf128_ps(s2a, 1));
    __m128 h3 = _mm_add_ps(_mm256_castps256_ps128(s3a), _mm256_extractf128_ps(s3a, 1));
    __m128 p01 = _mm_hadd_ps(h0, h1);
    __m128 p23 = _mm_hadd_ps(h2, h3);
    __m128 sums = _mm_hadd_ps(p01, p23);
    alignas(16) float out4[4];
    _mm_store_ps(out4, sums);
    for (sd::LongType kt = k; kt < K; ++kt) {
      const float av = aRow[kt];
      out4[0] += av * b0[kt];
      out4[1] += av * b1[kt];
      out4[2] += av * b2[kt];
      out4[3] += av * b3[kt];
    }
    cRow[n + 0] = out4[0];
    cRow[n + 1] = out4[1];
    cRow[n + 2] = out4[2];
    cRow[n + 3] = out4[3];
  }
  for (; n < n1; ++n) {
    const float* bn = bBase + n * ynS;
    __m256 sa = _mm256_setzero_ps();
    sd::LongType k = 0;
    for (; k < kVec8; k += 8) {
      sa = _mm256_fmadd_ps(_mm256_loadu_ps(aRow + k), _mm256_loadu_ps(bn + k), sa);
    }
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(sa), _mm256_extractf128_ps(sa, 1));
    h = _mm_hadd_ps(h, h);
    h = _mm_hadd_ps(h, h);
    float sum = _mm_cvtss_f32(h);
    for (; k < K; ++k) sum += aRow[k] * bn[k];
    cRow[n] = sum;
  }
}
#endif  // defined(__x86_64__)

// Self-parking short-spin cross-CCD worker pool dedicated to M=1 FP32 decode GEMV & decode attention.
// Eliminates per-op mutex/futex roundtrips (~40us x 241 ops/token) during active decode while parking
// all workers on cv.wait after 200us idle (0% CPU waste during Vision/Prefill/OpenVINO).
// Uses per-worker wake controls + vDSO sched_getcpu() caller-core avoidance so every dispatch runs on
// distinct physical cores with 50/50 cross-CCD balance and zero core/SMT collisions.
class MmulM1SpinPool_ {
  static constexpr int kMaxPoolWorkers = 32;

  struct Job {
    const float* aRow = nullptr;
    const float* bBase = nullptr;
    float* cRow = nullptr;
    sd::LongType K = 0;
    sd::LongType N = 0;
    sd::LongType stride = 0;
    bool bNContig = true;
    int activeThreads = 1;
    void (*customFn)(int, void*) = nullptr;
    void* customCtx = nullptr;
    int customNumTasks = 0;
  };

  struct alignas(64) WorkerCtrl {
    std::atomic<uint64_t> gen{0};
    std::atomic<int> sleeping{0};
    int slot = -1;
    std::mutex mtx;
    std::condition_variable cv;
  };

  const MmulDecodeTopology_& topo_;
  alignas(64) std::atomic<int> done_{0};
  alignas(64) std::atomic<int> nextChunk_{0};
  alignas(64) std::atomic<bool> inUse_{false};
  alignas(64) std::atomic<bool> earlyPark_{false};
  std::atomic<bool> stop_{false};

  static std::atomic<MmulM1SpinPool_*>& liveInstancePtr_() {
    static std::atomic<MmulM1SpinPool_*> ptr{nullptr};
    return ptr;
  }
  uint64_t dispatchSeq_ = 0;
  uint32_t workerRot_ = 0;
  Job job_;
  int maxThreads_ = 1;
  int maxWideThreads_ = 1;
  int decodeWorkerCount_ = 0;
  int numWorkers_ = 0;
  std::vector<WorkerCtrl*> ctrls_;
  std::vector<std::thread> workers_;

  void execSlice_(int tid) {
    if (job_.customFn != nullptr) {
      for (int task = tid; task < job_.customNumTasks; task += job_.activeThreads) {
        job_.customFn(task, job_.customCtx);
      }
      return;
    }
#if defined(__x86_64__)
    // Dynamic 768-column (8x96 exact NVECS=12 tiles) work-stealing for wide row-major vocab/LM-head
    // projections, 96-column (exact NVECS=12 tile) work-stealing for medium/large row-major
    // projections (N >= 576), and 48-column (exact NVECS=6 / 192B cache-line-aligned tile)
    // work-stealing for narrow projections (192 <= N < 576, e.g. SmolDocling k/v 576x192):
    // eliminates straggler wait stalls while preserving exact 0-ULP ascending k=0..K-1 FMA order.
    if (job_.bNContig && job_.N >= 192) {
      const sd::LongType kChunkCols =
          (job_.stride >= 4096 && job_.N >= 8192) ? 768 : (job_.N >= 576 ? 96 : 48);
      const int numChunks = static_cast<int>((job_.N + kChunkCols - 1) / kChunkCols);
      for (;;) {
        const int chunk = nextChunk_.fetch_add(1, std::memory_order_relaxed);
        if (chunk >= numChunks) break;
        const sd::LongType c0 = static_cast<sd::LongType>(chunk) * kChunkCols;
        const sd::LongType c1 = (c0 + kChunkCols < job_.N) ? (c0 + kChunkCols) : job_.N;
        mmulImplF32RowMajorM1Avx2_(job_.aRow, job_.bBase, job_.cRow, job_.K, c0, c1, job_.stride);
      }
      return;
    }
    const sd::LongType nVecs = (job_.N + 7) / 8;
    const sd::LongType base = nVecs / job_.activeThreads;
    const sd::LongType rem = nVecs % job_.activeThreads;
    const sd::LongType v0 = tid * base + (tid < rem ? tid : rem);
    const sd::LongType v1 = v0 + base + (tid < rem ? 1 : 0);
    const sd::LongType c0 = v0 * 8;
    const sd::LongType c1 = (v1 * 8 < job_.N) ? (v1 * 8) : job_.N;
    if (c0 >= c1) return;
    if (job_.bNContig) {
      mmulImplF32RowMajorM1Avx2_(job_.aRow, job_.bBase, job_.cRow, job_.K, c0, c1, job_.stride);
    } else {
      mmulImplF32KContigM1Avx2_(job_.aRow, job_.bBase, job_.cRow, job_.K, c0, c1, job_.stride);
    }
#endif
  }

  void workerLoop_(int wIdx, int pinCpu) {
#if defined(__linux__)
    if (pinCpu >= 0 && pinCpu < CPU_SETSIZE) {
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(pinCpu, &set);
      (void)sched_setaffinity(0, sizeof(cpu_set_t), &set);
    }
#else
    (void)pinCpu;
#endif
    WorkerCtrl& ctrl = *ctrls_[static_cast<size_t>(wIdx)];
    uint64_t myGen = 0;
    bool firstWait = true;
    for (;;) {
      uint64_t curGen = ctrl.gen.load(std::memory_order_acquire);
      if (!firstWait && curGen == myGen && !stop_.load(std::memory_order_acquire) &&
          !earlyPark_.load(std::memory_order_acquire)) {
#if defined(__aarch64__)
        // Keep 500us idle spin on pinned big.LITTLE performance cores (e.g. Android Tensor G3
        // where LITTLE cores absorb OS/JVM work), but restore 25us on unpinned <=4-core ARM64
        // single-cluster hosts (e.g. Raspberry Pi 4B) so idle spin workers do not starve OS/JVM/
        // OpenBLAS/single-threaded ops across the same 4 cores at 4T.
        const auto kIdleSpinWindow =
            (pinCpu < 0) ? std::chrono::microseconds(25) : std::chrono::microseconds(500);
#else
        constexpr auto kIdleSpinWindow = std::chrono::microseconds(1500);
#endif
        const auto deadline = std::chrono::steady_clock::now() + kIdleSpinWindow;
        int iter = 0;
        while (true) {
          curGen = ctrl.gen.load(std::memory_order_acquire);
          if (curGen != myGen || stop_.load(std::memory_order_acquire) ||
              earlyPark_.load(std::memory_order_acquire)) break;
          for (int p = 0; p < 4; ++p) mmulSpinPause_();
          if ((++iter & 255) == 0 && std::chrono::steady_clock::now() >= deadline) break;
        }
      }
      if (curGen == myGen) {
        if (stop_.load(std::memory_order_acquire)) return;
        ctrl.sleeping.store(1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        curGen = ctrl.gen.load(std::memory_order_acquire);
        if (curGen == myGen && !stop_.load(std::memory_order_acquire)) {
          std::unique_lock<std::mutex> lk(ctrl.mtx);
          ctrl.cv.wait(lk, [&]() {
            return ctrl.gen.load(std::memory_order_acquire) != myGen ||
                   stop_.load(std::memory_order_acquire);
          });
          curGen = ctrl.gen.load(std::memory_order_acquire);
        }
        ctrl.sleeping.store(0, std::memory_order_release);
      }
      if (stop_.load(std::memory_order_acquire)) return;
      firstWait = false;
      myGen = curGen;
      const int slot = ctrl.slot;
      if (slot > 0 && slot < job_.activeThreads) {
        execSlice_(slot);
      }
      done_.fetch_add(1, std::memory_order_release);
    }
  }

  // Pick `need` workers avoiding the caller's physical core (and SMT siblings) while alternating
  // across L3 domains starting with the opposite domain from the caller (exact 50/50 cross-CCD balance).
  // For partial dispatches (need < nOther + nSame), rotate starting indices across both domains so
  // every worker stays active within the 200us spin window instead of starving the last workers into
  // per-layer futex sleeps between 8T gate/up projections.
  int selectWorkers_(int need, int chosen[kMaxPoolWorkers], int& callerCpuOut, bool& hasCollisionOut,
                     bool allowWide = false) {
    hasCollisionOut = false;
    int callerCpu = -1;
#if defined(__linux__)
    callerCpu = sched_getcpu();
#endif
    callerCpuOut = callerCpu;
    const int callerPhys =
        (callerCpu >= 0 && callerCpu < MmulDecodeTopology_::kMaxCpuMap) ? topo_.cpuToPhysCore[callerCpu] : -1;
    const int callerDom =
        (callerCpu >= 0 && callerCpu < MmulDecodeTopology_::kMaxCpuMap) ? topo_.cpuToDomain[callerCpu] : -1;

    const bool wideMode = allowWide && (need > maxThreads_ - 1);
    const int workerLimit = wideMode ? numWorkers_ : std::min(numWorkers_, decodeWorkerCount_);

    int otherList[kMaxPoolWorkers];
    int sameList[kMaxPoolWorkers];
    int nOther = 0;
    int nSame = 0;
    int collisionW = -1;
    for (int w = 0; w < workerLimit; ++w) {
      if (callerPhys >= 0 && topo_.workerPhysCore[static_cast<size_t>(w)] == callerPhys) {
        collisionW = w;
        continue;
      }
      if (callerDom >= 0 && topo_.workerDomain[static_cast<size_t>(w)] == callerDom) {
        sameList[nSame++] = w;
      } else {
        otherList[nOther++] = w;
      }
    }
    // Cap active non-colliding workers to tier limit - 1 (dropping spare same-domain workers first
    // so caller + same-domain workers stay balanced 50/50 with other-domain workers). Without this
    // cap, when the caller lands on a core outside workerCpus (e.g. core 0/16), 8 non-colliding
    // workers rotate across 7-worker gate/up calls, waking the 8th spare worker on every layer.
    const int maxActiveWorkers = std::max(1, (wideMode ? maxWideThreads_ : maxThreads_) - 1);
    while (nOther + nSame > maxActiveWorkers) {
      if (nSame >= nOther && nSame > 0) {
        --nSame;
      } else {
        --nOther;
      }
    }
    const bool unpinnedPool = !topo_.workerPhysCore.empty() && topo_.workerPhysCore[0] < 0;
    const uint32_t rot = (!wideMode && !unpinnedPool && need < nOther + nSame) ? workerRot_++ : 0u;
    int count = 0;
    int io = 0;
    int is = 0;
    while (count < need && (io < nOther || is < nSame)) {
      if (io < nOther && count < need) {
        chosen[count++] = otherList[static_cast<int>((rot + static_cast<uint32_t>(io)) % static_cast<uint32_t>(nOther))];
        ++io;
      }
      if (is < nSame && count < need) {
        chosen[count++] = sameList[static_cast<int>((rot + static_cast<uint32_t>(is)) % static_cast<uint32_t>(nSame))];
        ++is;
      }
    }
    if (count < need && collisionW >= 0) {
      chosen[count++] = collisionW;
      hasCollisionOut = true;
    }
    // Unpinned workers (e.g. <=4-core ARM64 single-cluster) can share a core with the caller
    // or OpenBLAS/JVM threads; signal hasCollisionOut so the caller yields early instead of
    // busy-spinning 524,288 pauses while a worker is preempted on the same core.
    for (int i = 0; i < count; ++i) {
      if (topo_.workerPhysCore[static_cast<size_t>(chosen[i])] < 0) {
        hasCollisionOut = true;
        break;
      }
    }
    return count;
  }

  explicit MmulM1SpinPool_(const MmulDecodeTopology_& topo)
      : topo_(topo),
        maxThreads_(std::max(1, topo.maxThreads)),
        maxWideThreads_(std::max(maxThreads_, topo.maxWideThreads)),
        decodeWorkerCount_(std::min(kMaxPoolWorkers, topo.decodeWorkerCount)),
        numWorkers_(std::min(kMaxPoolWorkers, static_cast<int>(topo.workerCpus.size()))) {
    ctrls_.reserve(static_cast<size_t>(numWorkers_));
    workers_.reserve(static_cast<size_t>(numWorkers_));
    for (int w = 0; w < numWorkers_; ++w) {
      ctrls_.push_back(new WorkerCtrl());
    }
    for (int w = 0; w < numWorkers_; ++w) {
      workers_.emplace_back(&MmulM1SpinPool_::workerLoop_, this, w, topo.workerCpus[static_cast<size_t>(w)]);
    }
    liveInstancePtr_().store(this, std::memory_order_release);
  }

 public:
  ~MmulM1SpinPool_() {
    liveInstancePtr_().store(nullptr, std::memory_order_release);
    stop_.store(true, std::memory_order_seq_cst);
    for (int w = 0; w < numWorkers_; ++w) {
      {
        std::lock_guard<std::mutex> lk(ctrls_[static_cast<size_t>(w)]->mtx);
      }
      ctrls_[static_cast<size_t>(w)]->cv.notify_one();
    }
    for (auto& w : workers_) {
      if (w.joinable()) w.join();
    }
    for (int w = 0; w < numWorkers_; ++w) {
      delete ctrls_[static_cast<size_t>(w)];
    }
  }

  static MmulM1SpinPool_& instance() {
    static MmulM1SpinPool_ pool(mmulImplDetectDecodeTopology_());
    return pool;
  }

  static void parkIfLive() {
    MmulM1SpinPool_* pool = liveInstancePtr_().load(std::memory_order_acquire);
    if (pool != nullptr) {
      pool->earlyPark_.store(true, std::memory_order_release);
    }
  }

  bool tryDispatchCustom(int numTasks, void (*fn)(int, void*), void* ctx, int envMax, bool allowWide = false) {
    if (numWorkers_ <= 0 || numTasks <= 1 || fn == nullptr) return false;
    const int capMax = allowWide ? maxWideThreads_ : maxThreads_;
    const int active = std::min(numTasks, std::min(envMax, std::min(capMax, numWorkers_ + 1)));
    if (active <= 1) return false;
    if (inUse_.exchange(true, std::memory_order_acquire)) return false;
    struct Guard {
      std::atomic<bool>& flag;
      ~Guard() { flag.store(false, std::memory_order_release); }
    } guard{inUse_};

    int chosen[kMaxPoolWorkers];
    int callerCpu = -1;
    bool hasCollision = false;
    const int need = selectWorkers_(active - 1, chosen, callerCpu, hasCollision, allowWide);
    const int effActive = need + 1;
    if (effActive <= 1) return false;

    job_ = {};
    job_.activeThreads = effActive;
    job_.customFn = fn;
    job_.customCtx = ctx;
    job_.customNumTasks = numTasks;
    earlyPark_.store(false, std::memory_order_release);
    done_.store(0, std::memory_order_relaxed);
    const uint64_t nextGen = ++dispatchSeq_;
    for (int i = 0; i < need; ++i) {
      WorkerCtrl& ctrl = *ctrls_[static_cast<size_t>(chosen[i])];
      ctrl.slot = i + 1;
      ctrl.gen.store(nextGen, std::memory_order_release);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int i = 0; i < need; ++i) {
      WorkerCtrl& ctrl = *ctrls_[static_cast<size_t>(chosen[i])];
      if (ctrl.sleeping.load(std::memory_order_relaxed) != 0) {
        {
          std::lock_guard<std::mutex> lk(ctrl.mtx);
        }
        ctrl.cv.notify_one();
      }
    }
    execSlice_(0);
    uint32_t waitIters = 0;
    while (done_.load(std::memory_order_acquire) < need) {
      if (hasCollision) {
#if defined(__aarch64__)
        if (++waitIters >= 32768u && (waitIters & 4095u) == 0u) {
#else
        if (++waitIters >= 8192u && (waitIters & 255u) == 0u) {
#endif
          std::this_thread::yield();
        } else {
          mmulSpinPause_();
        }
      } else {
        // Every active worker is pinned to a distinct physical core from the caller;
        // yielding after ~139us (8192 pauses) causes Linux CFS to preempt the caller for
        // a 4-8ms timeslice during normal multi-ms GEMM/attention worker variance.
        if (++waitIters >= 524288u && (waitIters & 4095u) == 0u) {
          std::this_thread::yield();
        } else {
          mmulSpinPause_();
        }
      }
    }
    return true;
  }

  bool tryDispatch(const float* aRow, const float* bBase, float* cRow,
                   sd::LongType K, sd::LongType N, sd::LongType stride,
                   bool bNContig, int numThreads) {
    if (numWorkers_ <= 0) return false;
    if (inUse_.exchange(true, std::memory_order_acquire)) return false;
    struct Guard {
      std::atomic<bool>& flag;
      ~Guard() { flag.store(false, std::memory_order_release); }
    } guard{inUse_};

    const bool diagTiming =
        sd::graph::DspDiagnostics::getInstance().isEnabled(sd::graph::DSP_DIAG_TIMING);
    const auto tStart = diagTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    int active = std::min(numThreads, std::min(maxThreads_, numWorkers_ + 1));
    if (bNContig && N >= 192) {
      const sd::LongType kChunkCols = (stride >= 4096 && N >= 8192) ? 768 : (N >= 576 ? 96 : 48);
      const int numChunks = static_cast<int>((N + kChunkCols - 1) / kChunkCols);
      if (numChunks < active) active = std::max(1, numChunks);
    }
    int chosen[kMaxPoolWorkers];
    int callerCpu = -1;
    bool hasCollision = false;
    const int need = selectWorkers_(active - 1, chosen, callerCpu, hasCollision);
    const int effActive = need + 1;
    job_ = {aRow, bBase, cRow, K, N, stride, bNContig, effActive, nullptr, nullptr, 0};
    earlyPark_.store(false, std::memory_order_release);
    done_.store(0, std::memory_order_relaxed);
    nextChunk_.store(0, std::memory_order_relaxed);
    const uint64_t nextGen = ++dispatchSeq_;
    bool wokeCv = false;
    for (int i = 0; i < need; ++i) {
      WorkerCtrl& ctrl = *ctrls_[static_cast<size_t>(chosen[i])];
      ctrl.slot = i + 1;
      ctrl.gen.store(nextGen, std::memory_order_release);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int i = 0; i < need; ++i) {
      WorkerCtrl& ctrl = *ctrls_[static_cast<size_t>(chosen[i])];
      if (ctrl.sleeping.load(std::memory_order_relaxed) != 0) {
        wokeCv = true;
        {
          std::lock_guard<std::mutex> lk(ctrl.mtx);
        }
        ctrl.cv.notify_one();
      }
    }
    const auto tAfterWake = diagTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    execSlice_(0);
    const auto tAfterSlice0 = diagTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    uint32_t waitIters = 0;
    while (done_.load(std::memory_order_acquire) < need) {
      if (hasCollision) {
#if defined(__aarch64__)
        if (++waitIters >= 32768u && (waitIters & 4095u) == 0u) {
#else
        if (++waitIters >= 8192u && (waitIters & 255u) == 0u) {
#endif
          std::this_thread::yield();
        } else {
          mmulSpinPause_();
        }
      } else {
        if (++waitIters >= 524288u && (waitIters & 4095u) == 0u) {
          std::this_thread::yield();
        } else {
          mmulSpinPause_();
        }
      }
    }
    if (diagTiming) {
      const auto tEnd = std::chrono::steady_clock::now();
      const double wakeUs = std::chrono::duration<double, std::micro>(tAfterWake - tStart).count();
      const double s0Us = std::chrono::duration<double, std::micro>(tAfterSlice0 - tAfterWake).count();
      const double waitUs = std::chrono::duration<double, std::micro>(tEnd - tAfterSlice0).count();
      struct DiagBucket {
        uint64_t cnt = 0, wakeCnt = 0, contigCnt = 0;
        double wakeSum = 0, s0Sum = 0, waitSum = 0;
      };
      static uint64_t totalCnt = 0;
      static DiagBucket bGate, bDown, bQO, bKV, bLM, bOther;
      auto accBucket = [&](DiagBucket& b) {
        ++b.cnt;
        if (wokeCv) ++b.wakeCnt;
        if (bNContig) ++b.contigCnt;
        b.wakeSum += wakeUs;
        b.s0Sum += s0Us;
        b.waitSum += waitUs;
      };
      if (K == 576 && N == 1536) accBucket(bGate);
      else if (K == 1536 && N == 576) accBucket(bDown);
      else if (K == 576 && N == 576) accBucket(bQO);
      else if (K == 576 && N == 192) accBucket(bKV);
      else if (K == 576 && N == 49280) accBucket(bLM);
      else accBucket(bOther);
      ++totalCnt;
      if (totalCnt == 422 || totalCnt == 633) {
        auto dump = [&](const char* name, const DiagBucket& b) {
          if (b.cnt == 0) return;
          const double inv = 1.0 / static_cast<double>(b.cnt);
          DSP_DIAG(TIMING,
                   "MmulM1SpinPool %s cnt=%llu bNContig=%llu cvWakes=%llu avgTotal=%.1fus (wake=%.1f s0=%.1f wait=%.1f)",
                   name, static_cast<unsigned long long>(b.cnt), static_cast<unsigned long long>(b.contigCnt),
                   static_cast<unsigned long long>(b.wakeCnt),
                   (b.wakeSum + b.s0Sum + b.waitSum) * inv, b.wakeSum * inv, b.s0Sum * inv, b.waitSum * inv);
        };
        DSP_DIAG(TIMING, "MmulM1SpinPool SUMMARY total=%llu workers=%d active=%d callerCpu=%d",
                 static_cast<unsigned long long>(totalCnt), numWorkers_, effActive, callerCpu);
        dump("gate/up(576x1536)", bGate);
        dump("down(1536x576)   ", bDown);
        dump("q/o(576x576)     ", bQO);
        dump("k/v(576x192)     ", bKV);
        dump("lm(576x49280)    ", bLM);
        dump("other            ", bOther);
        bGate = {}; bDown = {}; bQO = {}; bKV = {}; bLM = {}; bOther = {};
      }
    }
    return true;
  }
};

#if defined(__x86_64__)
static bool tryCpuM1SpinGemvF32_(NDArray* x, NDArray* y, NDArray* z,
                                 bool transY, sd::LongType K, sd::LongType N,
                                 sd::LongType aKStride, sd::LongType cNStride,
                                 int yRowAxis = 0, int yColAxis = 1) {
  static const bool hasAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  if (!hasAvx2Fma || !sd::env_helpersAllowed() || BlasHelper::getInstance().delegationOff()) return false;
  if (x->buffer() == nullptr || y->buffer() == nullptr || z->buffer() == nullptr) return false;
  if (x->getDataBuffer() == z->getDataBuffer() || y->getDataBuffer() == z->getDataBuffer()) return false;

  const bool aKContig = (K == 1 || aKStride == 1);
  const bool cNContig = (N == 1 || cNStride == 1);
  if (!aKContig || !cNContig) return false;

  const sd::LongType yRowStride = y->strideAt(yRowAxis);
  const sd::LongType yColStride = y->strideAt(yColAxis);
  const bool bNContig = transY ? (N == 1 || yRowStride == 1) : (N == 1 || yColStride == 1);
  const bool bKContig = !bNContig && (transY ? (K == 1 || yColStride == 1) : (K == 1 || yRowStride == 1));
  if (!bNContig && !bKContig) return false;

  const sd::LongType ykS = transY ? ((K > 1) ? yColStride : N) : ((K > 1) ? yRowStride : N);
  const sd::LongType ynS = transY ? ((N > 1) ? yRowStride : K) : ((N > 1) ? yColStride : K);
  if (ykS < 0 || ynS < 0) return false;

  const float* aRow = x->bufferAsT<float>();
  const float* bBase = y->bufferAsT<float>();
  float* cRow = z->bufferAsT<float>();
  const sd::LongType stride = bNContig ? ykS : ynS;

  const sd::LongType nVecs8 = (N + 7) / 8;
  const sd::LongType totalMacs = N * K;
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int poolMax = std::min(envMax, mmulImplDetectDecodeTopology_().maxThreads);

  int capThreads = poolMax;
  if (totalMacs <= 49152LL) {
    capThreads = std::min(capThreads, 2);
  } else if (totalMacs <= 163840LL) {
    capThreads = std::min(capThreads, 4);
  }
  const int numThreads = static_cast<int>(std::max<sd::LongType>(1, std::min<sd::LongType>(capThreads, nVecs8)));

  if (totalMacs <= 8192LL || nVecs8 <= 1 || numThreads <= 1) {
    if (bNContig) {
      mmulImplF32RowMajorM1Avx2_(aRow, bBase, cRow, K, 0, N, ykS);
    } else {
      mmulImplF32KContigM1Avx2_(aRow, bBase, cRow, K, 0, N, ynS);
    }
    return true;
  }

  return MmulM1SpinPool_::instance().tryDispatch(aRow, bBase, cRow, K, N, stride, bNContig, numThreads);
}

template <bool OutputF32>
static __attribute__((target("avx2,fma,f16c"))) void mmulImplF16RowMajorM1Avx2_(
    const float* aRowF32, const uint16_t* bBase, void* cRowRaw,
    sd::LongType K, sd::LongType n0, sd::LongType n1, sd::LongType ykS) {
  constexpr sd::LongType kTile = 96;
  alignas(32) float accum[kTile];
  for (sd::LongType c0 = n0; c0 < n1; c0 += kTile) {
    const sd::LongType cnt = (c0 + kTile < n1) ? kTile : (n1 - c0);
    std::memset(accum, 0, static_cast<size_t>(cnt) * sizeof(float));
    for (sd::LongType k = 0; k < K; ++k) {
      const float aVal = aRowF32[k];
      const __m256 vA = _mm256_set1_ps(aVal);
      const uint16_t* bPtr = bBase + k * ykS + c0;
      sd::LongType j = 0;
      for (; j + 16 <= cnt; j += 16) {
        const __m256 b0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bPtr + j)));
        const __m256 b1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bPtr + j + 8)));
        _mm256_store_ps(accum + j, _mm256_fmadd_ps(vA, b0, _mm256_load_ps(accum + j)));
        _mm256_store_ps(accum + j + 8, _mm256_fmadd_ps(vA, b1, _mm256_load_ps(accum + j + 8)));
      }
      for (; j + 8 <= cnt; j += 8) {
        const __m256 b0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bPtr + j)));
        _mm256_store_ps(accum + j, _mm256_fmadd_ps(vA, b0, _mm256_load_ps(accum + j)));
      }
      for (; j < cnt; ++j) {
        const float bVal = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(bPtr[j]))));
        accum[j] = std::fmaf(aVal, bVal, accum[j]);
      }
    }
    if constexpr (OutputF32) {
      float* dst = reinterpret_cast<float*>(cRowRaw) + c0;
      std::memcpy(dst, accum, static_cast<size_t>(cnt) * sizeof(float));
    } else {
      uint16_t* dst = reinterpret_cast<uint16_t*>(cRowRaw) + c0;
      sd::LongType j = 0;
      for (; j + 8 <= cnt; j += 8) {
        const __m128i outH = _mm256_cvtps_ph(_mm256_load_ps(accum + j), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + j), outH);
      }
      for (; j < cnt; ++j) {
        dst[j] = static_cast<uint16_t>(_mm_cvtsi128_si32(
            _mm_cvtps_ph(_mm_set_ss(accum[j]), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
      }
    }
  }
}

template <bool OutputF32>
static __attribute__((target("avx2,fma,f16c"))) void mmulImplF16KContigM1Avx2_(
    const float* aRowF32, const uint16_t* bBase, void* cRowRaw,
    sd::LongType K, sd::LongType n0, sd::LongType n1, sd::LongType ynS) {
  sd::LongType n = n0;
  const sd::LongType kVec16 = (K / 16) * 16;
  const sd::LongType kVec8 = (K / 8) * 8;
  for (; n + 4 <= n1; n += 4) {
    const uint16_t* b0 = bBase + (n + 0) * ynS;
    const uint16_t* b1 = bBase + (n + 1) * ynS;
    const uint16_t* b2 = bBase + (n + 2) * ynS;
    const uint16_t* b3 = bBase + (n + 3) * ynS;
    __m256 s0a = _mm256_setzero_ps(), s0b = _mm256_setzero_ps();
    __m256 s1a = _mm256_setzero_ps(), s1b = _mm256_setzero_ps();
    __m256 s2a = _mm256_setzero_ps(), s2b = _mm256_setzero_ps();
    __m256 s3a = _mm256_setzero_ps(), s3b = _mm256_setzero_ps();
    sd::LongType k = 0;
    for (; k < kVec16; k += 16) {
      if (k + 64 < K) {
        _mm_prefetch(reinterpret_cast<const char*>(b0 + k + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(b1 + k + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(b2 + k + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(b3 + k + 64), _MM_HINT_T0);
      }
      const __m256 va0 = _mm256_loadu_ps(aRowF32 + k);
      const __m256 va1 = _mm256_loadu_ps(aRowF32 + k + 8);
      s0a = _mm256_fmadd_ps(va0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + k))), s0a);
      s0b = _mm256_fmadd_ps(va1, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + k + 8))), s0b);
      s1a = _mm256_fmadd_ps(va0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + k))), s1a);
      s1b = _mm256_fmadd_ps(va1, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + k + 8))), s1b);
      s2a = _mm256_fmadd_ps(va0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b2 + k))), s2a);
      s2b = _mm256_fmadd_ps(va1, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b2 + k + 8))), s2b);
      s3a = _mm256_fmadd_ps(va0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b3 + k))), s3a);
      s3b = _mm256_fmadd_ps(va1, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b3 + k + 8))), s3b);
    }
    s0a = _mm256_add_ps(s0a, s0b);
    s1a = _mm256_add_ps(s1a, s1b);
    s2a = _mm256_add_ps(s2a, s2b);
    s3a = _mm256_add_ps(s3a, s3b);
    for (; k < kVec8; k += 8) {
      const __m256 va0 = _mm256_loadu_ps(aRowF32 + k);
      s0a = _mm256_fmadd_ps(va0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + k))), s0a);
      s1a = _mm256_fmadd_ps(va0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + k))), s1a);
      s2a = _mm256_fmadd_ps(va0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b2 + k))), s2a);
      s3a = _mm256_fmadd_ps(va0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b3 + k))), s3a);
    }
    __m128 h0 = _mm_add_ps(_mm256_castps256_ps128(s0a), _mm256_extractf128_ps(s0a, 1));
    __m128 h1 = _mm_add_ps(_mm256_castps256_ps128(s1a), _mm256_extractf128_ps(s1a, 1));
    __m128 h2 = _mm_add_ps(_mm256_castps256_ps128(s2a), _mm256_extractf128_ps(s2a, 1));
    __m128 h3 = _mm_add_ps(_mm256_castps256_ps128(s3a), _mm256_extractf128_ps(s3a, 1));
    __m128 p01 = _mm_hadd_ps(h0, h1);
    __m128 p23 = _mm_hadd_ps(h2, h3);
    __m128 sums = _mm_hadd_ps(p01, p23);
    alignas(16) float out4[4];
    _mm_store_ps(out4, sums);
    for (sd::LongType kt = k; kt < K; ++kt) {
      const float av = aRowF32[kt];
      out4[0] = std::fmaf(av, _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(b0[kt])))), out4[0]);
      out4[1] = std::fmaf(av, _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(b1[kt])))), out4[1]);
      out4[2] = std::fmaf(av, _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(b2[kt])))), out4[2]);
      out4[3] = std::fmaf(av, _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(b3[kt])))), out4[3]);
    }
    if constexpr (OutputF32) {
      _mm_storeu_ps(reinterpret_cast<float*>(cRowRaw) + n, _mm_load_ps(out4));
    } else {
      const __m128i out4H = _mm_cvtps_ph(_mm_load_ps(out4), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      std::memcpy(reinterpret_cast<uint16_t*>(cRowRaw) + n, &out4H, 8);
    }
  }
  for (; n < n1; ++n) {
    const uint16_t* bn = bBase + n * ynS;
    __m256 sa = _mm256_setzero_ps();
    sd::LongType k = 0;
    for (; k < kVec8; k += 8) {
      sa = _mm256_fmadd_ps(_mm256_loadu_ps(aRowF32 + k),
                           _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bn + k))), sa);
    }
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(sa), _mm256_extractf128_ps(sa, 1));
    h = _mm_hadd_ps(h, h);
    h = _mm_hadd_ps(h, h);
    float acc = _mm_cvtss_f32(h);
    for (sd::LongType kt = k; kt < K; ++kt) {
      acc = std::fmaf(aRowF32[kt], _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(bn[kt])))), acc);
    }
    if constexpr (OutputF32) {
      reinterpret_cast<float*>(cRowRaw)[n] = acc;
    } else {
      reinterpret_cast<uint16_t*>(cRowRaw)[n] = static_cast<uint16_t>(_mm_cvtsi128_si32(
          _mm_cvtps_ph(_mm_set_ss(acc), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    }
  }
}

static __attribute__((target("avx2,f16c"))) void mmulImplConvertF16ToF32_(const uint16_t* src, float* dst,
                                                                         sd::LongType K) {
  sd::LongType k = 0;
  for (; k + 8 <= K; k += 8) {
    _mm256_storeu_ps(dst + k, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + k))));
  }
  for (; k < K; ++k) {
    dst[k] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(src[k]))));
  }
}

static bool tryCpuM1SpinGemvF16_(NDArray* x, NDArray* y, NDArray* z,
                                 bool transY, sd::LongType K, sd::LongType N,
                                 sd::LongType aKStride, sd::LongType cNStride,
                                 int yRowAxis = 0, int yColAxis = 1) {
  static const bool hasAvx2FmaF16c =
      __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && sd::cpuSupportsF16c();
  if (!hasAvx2FmaF16c || !sd::env_helpersAllowed() || BlasHelper::getInstance().delegationOff()) return false;
  if (x->buffer() == nullptr || y->buffer() == nullptr || z->buffer() == nullptr) return false;
  if (x->getDataBuffer() == z->getDataBuffer() || y->getDataBuffer() == z->getDataBuffer()) return false;
  const bool outF32 = (z->dataType() == DataType::FLOAT32);
  if (!outF32 && z->dataType() != DataType::HALF) return false;

  const bool aKContig = (K == 1 || aKStride == 1);
  const bool cNContig = (N == 1 || cNStride == 1);
  if (!aKContig || !cNContig) return false;

  const sd::LongType yRowStride = y->strideAt(yRowAxis);
  const sd::LongType yColStride = y->strideAt(yColAxis);
  const bool bNContig = transY ? (N == 1 || yRowStride == 1) : (N == 1 || yColStride == 1);
  const bool bKContig = !bNContig && (transY ? (K == 1 || yColStride == 1) : (K == 1 || yRowStride == 1));
  if (!bNContig && !bKContig) return false;

  const sd::LongType ykS = transY ? ((K > 1) ? yColStride : N) : ((K > 1) ? yRowStride : N);
  const sd::LongType ynS = transY ? ((N > 1) ? yRowStride : K) : ((N > 1) ? yColStride : K);
  if (ykS < 0 || ynS < 0) return false;

  const uint16_t* aRowH = reinterpret_cast<const uint16_t*>(x->buffer());
  const uint16_t* bBase = reinterpret_cast<const uint16_t*>(y->buffer());
  void* cRow = z->buffer();
  const sd::LongType stride = bNContig ? ykS : ynS;

  alignas(32) float stackA[4096];
  std::vector<float> heapA;
  float* aRowF32 = stackA;
  if (K > 4096) {
    heapA.resize(static_cast<size_t>(K));
    aRowF32 = heapA.data();
  }
  mmulImplConvertF16ToF32_(aRowH, aRowF32, K);

  const sd::LongType nVecs8 = (N + 7) / 8;
  const sd::LongType totalMacs = N * K;
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int poolMax = std::min(envMax, mmulImplDetectDecodeTopology_().maxThreads);
  int capThreads = poolMax;
  if (totalMacs <= 49152LL) {
    capThreads = std::min(capThreads, 2);
  } else if (totalMacs <= 163840LL) {
    capThreads = std::min(capThreads, 4);
  }
  const int numThreads = static_cast<int>(std::max<sd::LongType>(1, std::min<sd::LongType>(capThreads, nVecs8)));

  if (totalMacs <= 8192LL || nVecs8 <= 1 || numThreads <= 1) {
    if (outF32) {
      if (bNContig) mmulImplF16RowMajorM1Avx2_<true>(aRowF32, bBase, cRow, K, 0, N, ykS);
      else mmulImplF16KContigM1Avx2_<true>(aRowF32, bBase, cRow, K, 0, N, ynS);
    } else {
      if (bNContig) mmulImplF16RowMajorM1Avx2_<false>(aRowF32, bBase, cRow, K, 0, N, ykS);
      else mmulImplF16KContigM1Avx2_<false>(aRowF32, bBase, cRow, K, 0, N, ynS);
    }
    return true;
  }

  // Assign each worker ONE contiguous column/row block (aligned to 8 cols) for linear hardware
  // streaming prefetch across wide projections such as lm_head (N=248320).
  struct F16GemvTaskCtx {
    const float* aRowF32;
    const uint16_t* bBase;
    void* cRow;
    sd::LongType K;
    sd::LongType N;
    sd::LongType stride;
    bool bNContig;
    bool outF32;
    int numTasks;
  };
  F16GemvTaskCtx ctx{aRowF32, bBase, cRow, K, N, stride, bNContig, outF32, numThreads};
  auto taskFn = [](int taskIdx, void* raw) {
    const auto* c = static_cast<const F16GemvTaskCtx*>(raw);
    const sd::LongType nVecs = (c->N + 7) / 8;
    const sd::LongType base = nVecs / c->numTasks;
    const sd::LongType rem = nVecs % c->numTasks;
    const sd::LongType v0 = taskIdx * base + (taskIdx < rem ? taskIdx : rem);
    const sd::LongType v1 = v0 + base + (taskIdx < rem ? 1 : 0);
    const sd::LongType c0 = v0 * 8;
    const sd::LongType c1 = (v1 * 8 < c->N) ? (v1 * 8) : c->N;
    if (c0 >= c1) return;
    if (c->outF32) {
      if (c->bNContig) mmulImplF16RowMajorM1Avx2_<true>(c->aRowF32, c->bBase, c->cRow, c->K, c0, c1, c->stride);
      else mmulImplF16KContigM1Avx2_<true>(c->aRowF32, c->bBase, c->cRow, c->K, c0, c1, c->stride);
    } else {
      if (c->bNContig) mmulImplF16RowMajorM1Avx2_<false>(c->aRowF32, c->bBase, c->cRow, c->K, c0, c1, c->stride);
      else mmulImplF16KContigM1Avx2_<false>(c->aRowF32, c->bBase, c->cRow, c->K, c0, c1, c->stride);
    }
  };
  return MmulM1SpinPool_::instance().tryDispatchCustom(numThreads, taskFn, &ctx, numThreads);
}
#endif  // defined(__x86_64__)

}  // namespace

namespace detail {
int cpuDecodeSpinPoolMaxThreads() {
  return mmulImplDetectDecodeTopology_().maxThreads;
}

int cpuWideSpinPoolMaxThreads() {
  return mmulImplDetectDecodeTopology_().maxWideThreads;
}

bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx) {
  if (numTasks <= 1 || fn == nullptr) return false;
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  if (envMax <= 1) return false;
  return MmulM1SpinPool_::instance().tryDispatchCustom(numTasks, fn, ctx, envMax, false);
}

bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx) {
  if (numTasks <= 1 || fn == nullptr) return false;
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  if (envMax <= 1) return false;
  return MmulM1SpinPool_::instance().tryDispatchCustom(numTasks, fn, ctx, envMax, true);
}

void parkCpuSpinPoolForExternalPool() {
  MmulM1SpinPool_::parkIfLive();
}

size_t cpuLastLevelCacheBytes() {
  static const size_t cached = []() -> size_t {
    size_t maxBytes = 0;
#if defined(__linux__)
    for (int idx = 0; idx < 8; ++idx) {
      std::string path = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(idx) + "/size";
      std::ifstream f(path);
      if (!f.is_open()) continue;
      std::string token;
      if (!(f >> token) || token.empty()) continue;
      size_t mult = 1;
      char last = token.back();
      if (last == 'K' || last == 'k') {
        mult = 1024ULL;
        token.pop_back();
      } else if (last == 'M' || last == 'm') {
        mult = 1024ULL * 1024ULL;
        token.pop_back();
      } else if (last == 'G' || last == 'g') {
        mult = 1024ULL * 1024ULL * 1024ULL;
        token.pop_back();
      }
      try {
        const size_t val = static_cast<size_t>(std::stoull(token)) * mult;
        if (val > maxBytes) maxBytes = val;
      } catch (...) {
      }
    }
#endif
    if (maxBytes == 0) {
#if defined(__aarch64__)
      maxBytes = 1024ULL * 1024ULL;  // Conservative 1 MiB L2 fallback (e.g. Raspberry Pi 4B)
#else
      maxBytes = 16ULL * 1024ULL * 1024ULL;
#endif
    }
    return maxBytes;
  }();
  return cached;
}

size_t cpuConv1dTileColBytes() {
  static const size_t cached = []() -> size_t {
    const char* envKb = std::getenv("SD_CONV1D_TILE_KB");
    if (envKb != nullptr) {
      try {
        const long long kb = std::stoll(std::string(envKb));
        if (kb >= 64 && kb <= 65536) {
          return static_cast<size_t>(kb) * 1024ULL;
        }
      } catch (...) {
      }
    }
    // Keep the 1D im2col/col2im tile large enough (16 MiB default) to amortize reading and
    // packing large HiFi-GAN/VITS weight matrices (e.g. 11.5 MB conv1d, 33.5 MB deconv2d)
    // across wide GEMM N dimensions instead of shrinking tileW to 16-23 on 1 MiB-L2 ARM64
    // devices (which caused 32x extra weight DRAM traffic and 2.4x slowdown on cori-high),
    // while still bounding temporary scratch RSS to <= 16 MiB (vs 180+ MiB un-tiled).
    return 16ULL * 1024ULL * 1024ULL;
  }();
  return cached;
}
}  // namespace detail
#else
namespace detail {
int cpuDecodeSpinPoolMaxThreads() { return 0; }
int cpuWideSpinPoolMaxThreads() { return 0; }
bool tryRunCpuDecodeSpinTasks(int, void (*)(int, void*), void*) { return false; }
bool tryRunCpuWideSpinTasks(int, void (*)(int, void*), void*) { return false; }
void parkCpuSpinPoolForExternalPool() {}
size_t cpuLastLevelCacheBytes() { return 16ULL * 1024ULL * 1024ULL; }
size_t cpuConv1dTileColBytes() { return 8ULL * 1024ULL * 1024ULL; }
}  // namespace detail
#endif

//////////////////////////////////////////////////////////////////////////
void MmulHelper::matmul(NDArray* x, NDArray* y, NDArray* z, const bool transX, const bool transY,
                        double alpha, double beta, NDArray* realFinalResult) {
  int xRank = x->rankOf();
  int yRank = y->rankOf();

  // Zero-alloc fast path for CPU small-M 3D [1, M<=4, K] x (2D [K, N] or 3D [1, K, N]) FP32/FP16 decode:
  // skips ShapeUtils::evalShapeForMatmul heap vector; for M==1 uses the self-parking
  // short-spin single-CCD GEMV pool (zero per-op futex barriers, zero y->permute alloc).
  if (!sd::graph::dspHasDeviceMemory() && xRank == 3 && (yRank == 2 || (yRank == 3 && y->sizeAt(0) == 1)) &&
      z->rankOf() == 3 && !transX &&
      x->sizeAt(0) == 1 && z->sizeAt(0) == 1 && x->sizeAt(1) >= 1 && x->sizeAt(1) <= 4 &&
      (x->dataType() == DataType::FLOAT32 || x->dataType() == DataType::HALF) &&
      y->dataType() == x->dataType() &&
      (z->dataType() == x->dataType() || (x->dataType() == DataType::HALF && z->dataType() == DataType::FLOAT32)) &&
      alpha == 1.0 && beta == 0.0 && realFinalResult == nullptr &&
      x->buffer() != z->buffer() && y->buffer() != z->buffer()) {
    const LongType M = x->sizeAt(1);
    const LongType K = x->sizeAt(2);
    const int yRowAxis = (yRank == 3) ? 1 : 0;
    const int yColAxis = (yRank == 3) ? 2 : 1;
    const LongType yK = transY ? y->sizeAt(yColAxis) : y->sizeAt(yRowAxis);
    const LongType N = transY ? y->sizeAt(yRowAxis) : y->sizeAt(yColAxis);
    if (K == yK && z->sizeAt(1) == M && z->sizeAt(2) == N && M > 0 && K > 0 && N > 0) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(__CUDACC__)
      if (M == 1) {
        if (x->dataType() == DataType::FLOAT32 &&
            tryCpuM1SpinGemvF32_(x, y, z, transY, K, N, x->strideAt(2), z->strideAt(2), yRowAxis, yColAxis)) {
          return;
        }
        if (x->dataType() == DataType::HALF &&
            tryCpuM1SpinGemvF16_(x, y, z, transY, K, N, x->strideAt(2), z->strideAt(2), yRowAxis, yColAxis)) {
          return;
        }
      }
#endif
      if (M > 1 && x->dataType() == DataType::FLOAT32 && yRank == 2) {
        if (!transY) {
          mmulNxN(x, y, z, 1.0, 0.0, z->ordering());
          return;
        }
        if ((y->sizeAt(1) <= 1 || y->strideAt(1) == 1) && (y->sizeAt(0) <= 1 || y->strideAt(0) == y->sizeAt(1))) {
          std::vector<LongType> permut = {1, 0};
          NDArray* yView = y->permute(permut, false, false);
          mmulNxN(x, yView, z, 1.0, 0.0, z->ordering());
          delete yView;
          return;
        }
      }
    }
  }

  // Zero-alloc fast path for CPU M=1 2D [1, K] x 2D [K, N] FP32/FP16 decode.
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(__CUDACC__)
  if (!sd::graph::dspHasDeviceMemory() && xRank == 2 && yRank == 2 && z->rankOf() == 2 && !transX &&
      x->sizeAt(0) == 1 && z->sizeAt(0) == 1 &&
      (x->dataType() == DataType::FLOAT32 || x->dataType() == DataType::HALF) &&
      y->dataType() == x->dataType() &&
      (z->dataType() == x->dataType() || (x->dataType() == DataType::HALF && z->dataType() == DataType::FLOAT32)) &&
      alpha == 1.0 && beta == 0.0 && realFinalResult == nullptr &&
      x->buffer() != z->buffer() && y->buffer() != z->buffer()) {
    const LongType K = x->sizeAt(1);
    const LongType yK = transY ? y->sizeAt(1) : y->sizeAt(0);
    const LongType N = transY ? y->sizeAt(0) : y->sizeAt(1);
    if (K == yK && z->sizeAt(1) == N && K > 0 && N > 0) {
      if (x->dataType() == DataType::FLOAT32 &&
          tryCpuM1SpinGemvF32_(x, y, z, transY, K, N, x->strideAt(1), z->strideAt(1))) {
        return;
      }
      if (x->dataType() == DataType::HALF &&
          tryCpuM1SpinGemvF16_(x, y, z, transY, K, N, x->strideAt(1), z->strideAt(1))) {
        return;
      }
    }
  }
#endif

  auto outShape = ShapeUtils::evalShapeForMatmul(x->shapeInfo(), y->shapeInfo(), transX, transY);
  if (!z->isSameShape(outShape)) {
    std::string errorMessage = "NDArrayFactory::matmul: output shape mismatch, actual is ";
    errorMessage += ShapeUtils::shapeAsString(z) + " expected " + ShapeUtils::shapeAsString(outShape);
    THROW_EXCEPTION(errorMessage.c_str());
  }

  if (z->isEmpty()) return;

#if !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU) && !defined(SD_HEXAGON) && !defined(SD_LEVEL_ZERO) && \
    (defined(__aarch64__) || (HAVE_ONEDNN && (DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL)))
  // Universal zero-futex spin-pool oneDNN/NEON SGEMM fast path for CPU FP32 rank >= 2 matmuls
  // (2D, 3D, 4D+, broadcast batch dims, row-major OR col-major A/B, transX/transY, dense row-major C).
  // Eliminates batchedGemm's naive scalar/INDEX2COORDS fallback on 3D col-major B (e.g. Piper
  // permute(0,2,1)) and 4D broadcast attention/rel-pos matmuls (e.g. [1,2,256,511] x [1,1,511,96]),
  // and avoids 32-thread samediff::ThreadPool futex wakeups on medium GEMMs.
  if (!sd::graph::dspHasDeviceMemory() && sd::env_helpersAllowed() &&
      x->dataType() == DataType::FLOAT32 && y->dataType() == DataType::FLOAT32 &&
      z->dataType() == DataType::FLOAT32 &&
      !x->hasPaddedBuffer() && !y->hasPaddedBuffer() && !z->hasPaddedBuffer() &&
      x->dataBuffer() != z->dataBuffer() && y->dataBuffer() != z->dataBuffer()) {
    const int zRank = z->rankOf();
    if (zRank >= 2 && xRank >= 2 && yRank >= 2 && xRank <= zRank && yRank <= zRank) {
      const LongType M = z->sizeAt(zRank - 2);
      const LongType N = z->sizeAt(zRank - 1);
      const LongType xM = transX ? x->sizeAt(xRank - 1) : x->sizeAt(xRank - 2);
      const LongType K = transX ? x->sizeAt(xRank - 2) : x->sizeAt(xRank - 1);
      const LongType yK = transY ? y->sizeAt(yRank - 1) : y->sizeAt(yRank - 2);
      const LongType yN = transY ? y->sizeAt(yRank - 2) : y->sizeAt(yRank - 1);
      if (M >= 1 && N >= 1 && K >= 1 && xM == M && yK == K && yN == N) {
        const LongType* aS = x->stridesOf();
        const LongType* bS = y->stridesOf();
        const LongType* cS = z->stridesOf();
        const LongType aStrideM = transX ? aS[xRank - 1] : aS[xRank - 2];
        const LongType aStrideK = transX ? aS[xRank - 2] : aS[xRank - 1];
        const LongType bStrideK = transY ? bS[yRank - 1] : bS[yRank - 2];
        const LongType bStrideN = transY ? bS[yRank - 2] : bS[yRank - 1];
        const bool aRowMaj = (K <= 1 || aStrideK == 1) && (M <= 1 || aStrideM >= K);
        const bool aColMaj = !aRowMaj && (M <= 1 || aStrideM == 1) && (K <= 1 || aStrideK >= M);
        const bool bRowMaj = (N <= 1 || bStrideN == 1) && (K <= 1 || bStrideK >= N);
        const bool bColMaj = !bRowMaj && (K <= 1 || bStrideK == 1) && (N <= 1 || bStrideN >= K);
        const bool cRowMaj = (N <= 1 || cS[zRank - 1] == 1) && (M <= 1 || cS[zRank - 2] >= N);
        const int batchRank = zRank - 2;
        if ((aRowMaj || aColMaj) && (bRowMaj || bColMaj) && cRowMaj && batchRank <= SD_MAX_RANK) {
          const int xBatchOff = batchRank - (xRank - 2);
          const int yBatchOff = batchRank - (yRank - 2);
          LongType zBatchShape[SD_MAX_RANK];
          LongType aBatchStride[SD_MAX_RANK];
          LongType bBatchStride[SD_MAX_RANK];
          LongType cBatchStride[SD_MAX_RANK];
          LongType totalBatch = 1;
          bool batchOk = true;
          for (int d = 0; d < batchRank; ++d) {
            const LongType dz = z->sizeAt(d);
            const LongType dx = (d < xBatchOff) ? 1 : x->sizeAt(d - xBatchOff);
            const LongType dy = (d < yBatchOff) ? 1 : y->sizeAt(d - yBatchOff);
            if (dz <= 0 || (dx != dz && dx != 1) || (dy != dz && dy != 1)) {
              batchOk = false;
              break;
            }
            const LongType aStr = (d < xBatchOff || dx == 1) ? 0 : aS[d - xBatchOff];
            const LongType bStr = (d < yBatchOff || dy == 1) ? 0 : bS[d - yBatchOff];
            const LongType cStr = cS[d];
            if (aStr < 0 || bStr < 0 || cStr < 0) {
              batchOk = false;
              break;
            }
            zBatchShape[d] = dz;
            aBatchStride[d] = aStr;
            bBatchStride[d] = bStr;
            cBatchStride[d] = cStr;
            totalBatch *= dz;
          }
          if (batchOk && totalBatch >= 1 &&
              static_cast<double>(totalBatch) * static_cast<double>(M) * static_cast<double>(N) *
                      static_cast<double>(K) >=
                  16384.0) {
            const char effTransA = aRowMaj ? 'N' : 'T';
            const char effTransB = bRowMaj ? 'N' : 'T';
            const LongType lda = aRowMaj ? (M > 1 ? aStrideM : K) : (K > 1 ? aStrideK : M);
            const LongType ldb = bRowMaj ? (K > 1 ? bStrideK : N) : (N > 1 ? bStrideN : K);
            const LongType ldc = (M > 1 ? cS[zRank - 2] : N);

            const float* xPtr = x->bufferAsT<float>();
            const float* yPtr = y->bufferAsT<float>();
            float* zPtr = z->bufferAsT<float>();
            const float alphaF = static_cast<float>(alpha);
            const float betaF = static_cast<float>(beta);

            const LongType totalMacs = totalBatch * M * N * K;
            const bool logTiming = DSP_DIAG_ENABLED(TIMING) && totalMacs >= 1000000LL;
            const auto t0 = logTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const int physMax = std::max(1, Environment::getInstance().maxMasterThreads());
            const bool useWidePool = (totalMacs >= 4194304LL);
            const int poolCap =
                useWidePool ? std::min(physMax, std::max(1, detail::cpuWideSpinPoolMaxThreads()))
                            : std::min(physMax, std::max(1, detail::cpuDecodeSpinPoolMaxThreads()));
            const int maxWorkers = (totalMacs < 32768LL) ? 1 : poolCap;

            LongType mTile = M;
            LongType nTile = N;
            if (maxWorkers > 1 && totalBatch < maxWorkers) {
              const LongType wantPerBatch = (static_cast<LongType>(maxWorkers) + totalBatch - 1) / totalBatch;
              const LongType maxMTiles = (M >= 32) ? std::min<LongType>(wantPerBatch, M / 16) : 1;
              const LongType maxNTiles = (N >= 64) ? std::min<LongType>(wantPerBatch, N / 32) : 1;
              if (maxNTiles >= maxMTiles && maxNTiles > 1 && M < wantPerBatch * 16) {
                const LongType nTilesWant = std::min<LongType>(wantPerBatch, maxNTiles);
                nTile = std::max<LongType>(32, (N + nTilesWant - 1) / nTilesWant);
                const LongType actualNTiles = (N + nTile - 1) / nTile;
                const LongType remWant = (wantPerBatch + actualNTiles - 1) / actualNTiles;
                if (remWant > 1 && M >= 32) {
                  mTile = std::max<LongType>(16, (M + remWant - 1) / remWant);
                }
              } else if (maxMTiles > 1) {
                const LongType mTilesWant = std::min<LongType>(wantPerBatch, maxMTiles);
                mTile = std::max<LongType>(16, (M + mTilesWant - 1) / mTilesWant);
                const LongType actualMTiles = (M + mTile - 1) / mTile;
                const LongType remWant = (wantPerBatch + actualMTiles - 1) / actualMTiles;
                if (remWant > 1 && N >= 64) {
                  nTile = std::max<LongType>(32, (N + remWant - 1) / remWant);
                }
              }
            }
            const LongType mTiles = (M + mTile - 1) / mTile;
            const LongType nTiles = (N + nTile - 1) / nTile;
            const LongType mnTiles = mTiles * nTiles;
            const LongType totalTasks = totalBatch * mnTiles;
            std::atomic<bool> anyFailed{false};

            auto runTaskRange = [&](LongType tStart, LongType tStop) {
              for (LongType t = tStart; t < tStop; ++t) {
                const LongType b = t / mnTiles;
                const LongType mn = t - b * mnTiles;
                const LongType mt = mn / nTiles;
                const LongType nt = mn - mt * nTiles;
                const LongType m0 = mt * mTile;
                const LongType mLen = std::min(mTile, M - m0);
                const LongType n0 = nt * nTile;
                const LongType nLen = std::min(nTile, N - n0);
                LongType rem = b;
                LongType aOff = 0;
                LongType bOff = 0;
                LongType cOff = 0;
                for (int d = batchRank - 1; d >= 0; --d) {
                  const LongType dim = zBatchShape[d];
                  const LongType coord = rem % dim;
                  rem /= dim;
                  aOff += coord * aBatchStride[d];
                  bOff += coord * bBatchStride[d];
                  cOff += coord * cBatchStride[d];
                }
                const float* aTile = xPtr + aOff + (effTransA == 'N' ? m0 * lda : m0);
                const float* bTile = yPtr + bOff + (effTransB == 'N' ? n0 : n0 * ldb);
                float* cTile = zPtr + cOff + m0 * ldc + n0;
                if (!detail::fastSingleThreadSgemmF32(effTransA, effTransB, mLen, nLen, K, alphaF, aTile, lda, bTile, ldb,
                                                      betaF, cTile, ldc)) {
                  anyFailed.store(true, std::memory_order_relaxed);
                  return;
                }
              }
            };

            if (maxWorkers <= 1 || totalTasks <= 1) {
              runTaskRange(0, totalTasks);
            } else {
              const int numWorkers = static_cast<int>(std::min<LongType>(totalTasks, maxWorkers));
              struct SpinCtx {
                decltype(runTaskRange)* fn;
                LongType total;
                int workers;
              } sctx{&runTaskRange, totalTasks, numWorkers};
              auto spinFn = [](int tid, void* raw) {
                auto* c = static_cast<SpinCtx*>(raw);
                const LongType s = (c->total * tid) / c->workers;
                const LongType e = (c->total * (tid + 1)) / c->workers;
                if (s < e) (*c->fn)(s, e);
              };
              const bool ran = useWidePool ? detail::tryRunCpuWideSpinTasks(numWorkers, spinFn, &sctx)
                                           : detail::tryRunCpuDecodeSpinTasks(numWorkers, spinFn, &sctx);
              if (!ran) {
                auto work = PRAGMA_THREADS_FOR { runTaskRange(start, stop); };
                samediff::Threads::parallel_for(work, 0, totalTasks, 1, numWorkers);
              }
            }

            if (!anyFailed.load(std::memory_order_relaxed)) {
              if (logTiming) {
                const double us = std::chrono::duration<double, std::micro>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count();
                DSP_DIAG(TIMING,
                         "mmul_matmul_detail path=spin_sgemm trans=(%c,%c) B=%lld M=%lld N=%lld K=%lld "
                         "ld=(%lld,%lld,%lld) mTile=%lld tasks=%lld wide=%d total_us=%.1f",
                         effTransA, effTransB, static_cast<long long>(totalBatch), static_cast<long long>(M),
                         static_cast<long long>(N), static_cast<long long>(K), static_cast<long long>(lda),
                         static_cast<long long>(ldb), static_cast<long long>(ldc), static_cast<long long>(mTile),
                         static_cast<long long>(totalTasks), useWidePool ? 1 : 0, us);
              }
              if (realFinalResult != nullptr && realFinalResult != z &&
                  (realFinalResult->getDataBuffer() != z->getDataBuffer() ||
                   realFinalResult->offset() != z->offset() ||
                   realFinalResult->lengthOf() != z->lengthOf())) {
                realFinalResult->assign(z);
              }
              return;
            }
          }
        }
      }
    }
  }
#endif

  // Let cuBLAS (CUDA) or MKL sgemmBatchStrided (CPU) consume transposed batched
  // operands directly before creating any permute+dup temporaries. Besides avoiding
  // the materialization (and CPU manualBatchedGemm fallback on QK^T), this prevents
  // an unused asynchronous dup from being destroyed while its kernel is in flight.
  if ((sd::graph::dspIsCudaBuild() || !sd::graph::dspHasDeviceMemory()) && (transX || transY) &&
      tryBlasStridedBatched(x, y, z, alpha, beta, transX, transY)) {
    if (realFinalResult != nullptr && realFinalResult != z &&
        (realFinalResult->getDataBuffer() != z->getDataBuffer() ||
         realFinalResult->offset() != z->offset() ||
         realFinalResult->lengthOf() != z->lengthOf())) {
      realFinalResult->assign(z);
    }
    return;
  }

  // Fast path for 2D with BLAS transpose flags (CPU only)
  if (!sd::graph::dspHasDeviceMemory() && xRank == 2 && yRank == 2 &&
      Environment::getInstance().isEnableBlas()) {
    const auto xType = x->dataType();
    const bool sameTypes = (xType == y->dataType()) && (xType == z->dataType());
    const bool isFloat = (xType == DataType::FLOAT32);
    const bool isDouble = (xType == DataType::DOUBLE);

    // Compute dimensions first so we can validate leading dimensions
    const LongType M = transX ? x->sizeAt(1) : x->sizeAt(0);
    const LongType K = transX ? x->sizeAt(0) : x->sizeAt(1);
    const LongType N = transY ? y->sizeAt(0) : y->sizeAt(1);

    const int ldA = static_cast<int>(x->strideAt(0));
    const int ldB = static_cast<int>(y->strideAt(0));
    const int ldC = static_cast<int>(z->strideAt(0));

    // Check inner stride == 1 AND outer stride meets BLAS lda/ldb/ldc constraints.
    // For CblasRowMajor: lda/ldb must be >= the number of columns of the stored matrix.
    // NoTrans A is M×K stored → lda >= K;  Trans A is K×M stored → lda >= M
    // NoTrans B is K×N stored → ldb >= N;  Trans B is N×K stored → ldb >= K
    const LongType xLdMin = transX ? M : K;
    const LongType yLdMin = transY ? K : N;
    const bool xRowMajor = (x->strideAt(1) == 1) && (ldA >= xLdMin);
    const bool yRowMajor = (y->strideAt(1) == 1) && (ldB >= yLdMin);
    const bool zRowMajor = (z->strideAt(1) == 1) && (ldC >= N);

    // For small-M FP32 decode (M <= 4, !transX, alpha=1, beta=0) on x86_64 CPU, let mmulMxMImpl's
    // AVX2+FMA single-CCD decode kernel handle it instead of waking OpenBLAS's 32-thread GEMM pool.
    const bool preferSmallMCpuDecode =
        isFloat && !transX && M >= 1 && M <= 4 && K >= 1 && N >= 1 && alpha == 1.0 && beta == 0.0 &&
        x->buffer() != z->buffer() && y->buffer() != z->buffer() &&
        sd::env_isEnableBlas() && !BlasHelper::getInstance().delegationOff();

    // The inline BLAS call is no matmul-epilogue consumer: an offered DSP
    // epilogue (kernelspec/MatmulEpilogueBinding.h) stays unclaimed and its
    // chain members execute as their own ops.
    if (!preferSmallMCpuDecode && sameTypes && (isFloat || isDouble) && xRowMajor && yRowMajor && zRowMajor &&
        x->dataBuffer() != z->dataBuffer() && y->dataBuffer() != z->dataBuffer() &&
        sd::env_isEnableBlas() && BlasHelper::getInstance().hasGEMM(xType)) {

      bool usedOneDnnSgemm = false;
#if HAVE_ONEDNN && (DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL)
      // Prefer oneDNN JIT AVX2+FMA sgemm on samediff::ThreadPool for large FP32 2D GEMMs:
      // 13-21% faster than MKL on AMD Zen 3 (e.g. SigLIP Vision xw_plus_b) and avoids waking
      // libiomp5's separate OpenMP pool whose 200ms spin-wait fights samediff::ThreadPool.
      if (isFloat && sd::env_helpersAllowed() && K >= 8 && M * N * K >= 65536LL) {
        dnnl::stream& stream = onednnUtils::threadStream();
        auto* tp = dnnl::threadpool_interop::get_threadpool(stream);
        if (tp != nullptr) {
          const char ta = transX ? 'T' : 'N';
          const char tb = transY ? 'T' : 'N';
          if (dnnl::threadpool_interop::sgemm(
                  ta, tb, static_cast<dnnl_dim_t>(M), static_cast<dnnl_dim_t>(N), static_cast<dnnl_dim_t>(K),
                  static_cast<float>(alpha), x->bufferAsT<float>(), static_cast<dnnl_dim_t>(ldA),
                  y->bufferAsT<float>(), static_cast<dnnl_dim_t>(ldB), static_cast<float>(beta),
                  z->bufferAsT<float>(), static_cast<dnnl_dim_t>(ldC), tp) == dnnl::status::success) {
            usedOneDnnSgemm = true;
          }
        }
      }
#endif

      if (!usedOneDnnSgemm) {
        const CBLAS_TRANSPOSE transAblas = transX ? CblasTrans : CblasNoTrans;
        const CBLAS_TRANSPOSE transBblas = transY ? CblasTrans : CblasNoTrans;

        auto& blasHelper = BlasHelper::getInstance();
        auto blasLock = blasHelper.lockBlas();

        if (isFloat) {
          blasHelper.sgemm()(CblasRowMajor, transAblas, transBblas,
                             static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                             static_cast<float>(alpha),
                             x->bufferAsT<float>(), ldA,
                             y->bufferAsT<float>(), ldB,
                             static_cast<float>(beta),
                             z->bufferAsT<float>(), ldC);
        } else {
          blasHelper.dgemm()(CblasRowMajor, transAblas, transBblas,
                             static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                             alpha,
                             x->bufferAsT<double>(), ldA,
                             y->bufferAsT<double>(), ldB,
                             beta,
                             z->bufferAsT<double>(), ldC);
        }
      }

      if (realFinalResult != nullptr && realFinalResult != z) {
        realFinalResult->assign(z);
      }
      return;
    }
  }

  // Fast path for CPU 3D [B, M, K] x (2D [K, N] or broadcast 3D [1, K, N]) with BLAS/oneDNN transpose flags:
  // flattens batch-contiguous [B, M, K] to [B*M, K], avoids y->permute()->dup() weight copies on transY,
  // and routes large FP32 Prefill GEMMs to oneDNN JIT AVX2+FMA sgemm on samediff::ThreadPool.
  if (!sd::graph::dspHasDeviceMemory() && xRank == 3 &&
      (yRank == 2 || (yRank == 3 && y->sizeAt(0) == 1)) && z->rankOf() == 3 && !transX &&
      Environment::getInstance().isEnableBlas()) {
    const auto xType = x->dataType();
    const bool sameTypes = (xType == y->dataType()) && (xType == z->dataType());
    const bool isFloat = (xType == DataType::FLOAT32);
    const bool isDouble = (xType == DataType::DOUBLE);

    const LongType B = x->sizeAt(0);
    const LongType M = x->sizeAt(1);
    const LongType K = x->sizeAt(2);
    const LongType BM = B * M;
    const int yRowAxis = (yRank == 3) ? 1 : 0;
    const int yColAxis = (yRank == 3) ? 2 : 1;
    const LongType yK = transY ? y->sizeAt(yColAxis) : y->sizeAt(yRowAxis);
    const LongType N = transY ? y->sizeAt(yRowAxis) : y->sizeAt(yColAxis);

    const bool dimsMatch = (B > 0 && M > 0 && K > 0 && N > 0 && K == yK &&
                            z->sizeAt(0) == B && z->sizeAt(1) == M && z->sizeAt(2) == N);
    const bool preferSmallMCpuDecode =
        isFloat && BM >= 1 && BM <= 4 && K >= 1 && N >= 1 && alpha == 1.0 && beta == 0.0 &&
        x->buffer() != z->buffer() && y->buffer() != z->buffer();

    if (dimsMatch && !preferSmallMCpuDecode && sameTypes && (isFloat || isDouble) &&
        x->buffer() != z->buffer() && y->buffer() != z->buffer() &&
        sd::env_isEnableBlas() && BlasHelper::getInstance().hasGEMM(xType)) {
      const LongType ldA64 = (BM == 1) ? K : x->strideAt(1);
      const LongType yRows = transY ? N : K;
      const LongType yCols = transY ? K : N;
      const LongType ldB64 = (yRows == 1) ? yCols : y->strideAt(yRowAxis);
      const LongType ldC64 = (BM == 1) ? N : z->strideAt(1);

      const bool xRowMajor = (K == 1 || x->strideAt(2) == 1) &&
                             (BM == 1 || (ldA64 >= K && (B == 1 || x->strideAt(0) == M * ldA64)));
      const bool yRowMajor = (yCols == 1 || y->strideAt(yColAxis) == 1) &&
                             (yRows == 1 || ldB64 >= yCols);
      const bool zRowMajor = (N == 1 || z->strideAt(2) == 1) &&
                             (BM == 1 || (ldC64 >= N && (B == 1 || z->strideAt(0) == M * ldC64)));
      const LongType kIntMax = static_cast<LongType>(std::numeric_limits<int>::max());
      const bool fitsInt = (BM <= kIntMax && N <= kIntMax && K <= kIntMax &&
                            ldA64 <= kIntMax && ldB64 <= kIntMax && ldC64 <= kIntMax);

      if (xRowMajor && yRowMajor && zRowMajor && fitsInt) {
        const int ldA = static_cast<int>(ldA64);
        const int ldB = static_cast<int>(ldB64);
        const int ldC = static_cast<int>(ldC64);
        bool usedOneDnnSgemm = false;
#if HAVE_ONEDNN && (DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL)
        if (isFloat && sd::env_helpersAllowed() && K >= 8 && BM * N * K >= 65536LL) {
          dnnl::stream& stream = onednnUtils::threadStream();
          auto* tp = dnnl::threadpool_interop::get_threadpool(stream);
          if (tp != nullptr) {
            const char tb = transY ? 'T' : 'N';
            if (dnnl::threadpool_interop::sgemm(
                    'N', tb, static_cast<dnnl_dim_t>(BM), static_cast<dnnl_dim_t>(N), static_cast<dnnl_dim_t>(K),
                    static_cast<float>(alpha), x->bufferAsT<float>(), static_cast<dnnl_dim_t>(ldA64),
                    y->bufferAsT<float>(), static_cast<dnnl_dim_t>(ldB64), static_cast<float>(beta),
                    z->bufferAsT<float>(), static_cast<dnnl_dim_t>(ldC64), tp) == dnnl::status::success) {
              usedOneDnnSgemm = true;
            }
          }
        }
#endif
        if (!usedOneDnnSgemm) {
          const CBLAS_TRANSPOSE transBblas = transY ? CblasTrans : CblasNoTrans;
          auto& blasHelper = BlasHelper::getInstance();
          auto blasLock = blasHelper.lockBlas();
          if (isFloat) {
            blasHelper.sgemm()(CblasRowMajor, CblasNoTrans, transBblas,
                               static_cast<int>(BM), static_cast<int>(N), static_cast<int>(K),
                               static_cast<float>(alpha),
                               x->bufferAsT<float>(), ldA,
                               y->bufferAsT<float>(), ldB,
                               static_cast<float>(beta),
                               z->bufferAsT<float>(), ldC);
          } else {
            blasHelper.dgemm()(CblasRowMajor, CblasNoTrans, transBblas,
                               static_cast<int>(BM), static_cast<int>(N), static_cast<int>(K),
                               alpha,
                               x->bufferAsT<double>(), ldA,
                               y->bufferAsT<double>(), ldB,
                               beta,
                               z->bufferAsT<double>(), ldC);
          }
        }

        if (realFinalResult != nullptr && realFinalResult != z) {
          realFinalResult->assign(z);
        }
        return;
      }
    }
  }

  // Handle transpose via permute + dup
  NDArray *xT = const_cast<NDArray*>(x);
  NDArray *yT = const_cast<NDArray*>(y);
  NDArray *zT = z;

  if ((transX && xRank > 1) || (transY && yRank > 1)) {
    // Each operand swaps its own last two axes; a broadcast pairs a 2D operand with a
    // higher-rank one, so the two permutations can differ in length.
    auto lastTwoSwapped = [](const int rank) {
      std::vector<LongType> permut(rank);
      for (int i = 0; i < rank - 2; ++i) permut[i] = i;
      permut[rank - 2] = rank - 1;
      permut[rank - 1] = rank - 2;
      return permut;
    };

    if (transX && xRank > 1) {
      std::vector<LongType> permut = lastTwoSwapped(xRank);
      NDArray* permutedView = x->permute(permut, false, false);
      xT = permutedView->dup();
      delete permutedView;
    }
    if (transY && yRank > 1) {
      std::vector<LongType> permut = lastTwoSwapped(yRank);
      NDArray* permutedView = y->permute(permut, false, false);
      // On CPU, 2D row-major HALF/FLOAT32 weights [N, K] transposed to [K, N] are consumed
      // directly as a zero-copy col-major view by usualGemm (usualGemmF16ColMajorBBlock_)
      // and mixedGemv (mixedGemvF16DepthMajorAvx2_), avoiding a per-token dup() copy of
      // gigabytes of model weights.
      // On CUDA, MmulHelper::mmulMxM handles zero-copy col-major 2D views directly in cuBLAS
      // (rowOpB=CUBLAS_OP_T / rowVectorFastPath OP_T / cuBLASLt bColMajor=true), avoiding an
      // O(K*N) device allocation and transpose copy on every linear projection (prefill & decode)
      // and preventing CUDA graph capture from recording per-projection weight transpose copies.
      const bool singleBatchM1 =
          xRank == 3 && x->sizeAt(0) == 1 && x->sizeAt(1) == 1 &&
          z->rankOf() == 3 && z->sizeAt(0) == 1 && z->sizeAt(1) == 1;
      const bool yDense2d = yRank == 2 &&
                            (xRank <= 2 || (!sd::graph::dspHasDeviceMemory() && singleBatchM1)) &&
                            (y->sizeAt(1) <= 1 || y->strideAt(1) == 1) &&
                            (y->sizeAt(0) <= 1 || y->strideAt(0) == y->sizeAt(1));
      const bool cpuZeroCopyWeightView =
          !sd::graph::dspHasDeviceMemory() && yDense2d && !transX &&
          y->dataBuffer() != z->dataBuffer() &&
          (y->dataType() == DataType::HALF || y->dataType() == DataType::BFLOAT16 ||
           y->dataType() == DataType::FLOAT32);
      const bool cudaZeroCopyWeightView =
          sd::graph::dspIsCudaBuild() && yDense2d && !y->hasPaddedBuffer() &&
          y->dataBuffer() != z->dataBuffer();
      if (cpuZeroCopyWeightView || cudaZeroCopyWeightView) {
        yT = permutedView;
      } else {
        yT = permutedView->dup();
        delete permutedView;
      }
    }
  }

  if (xRank <= 2 && yRank <= 2) {
    // 2D or lower
    NDArray* xReshaped = nullptr;
    NDArray* zReshaped = nullptr;

    if (xRank == 1 && yRank == 2) {
      std::vector<sd::LongType> xShape = {1, xT->lengthOf()};
      std::vector<sd::LongType> zShape = {1, z->lengthOf()};

      NDArray* xPermuted = (xT != x) ? xT : nullptr;
      NDArray* zPermuted = (zT != z) ? zT : nullptr;

      xReshaped = xT->reshape(xT->ordering(), xShape, false);
      xT = xReshaped;
      zReshaped = z->reshape(z->ordering(), zShape, false);
      zT = zReshaped;

      if (xPermuted != nullptr && !xPermuted->isView()) delete xPermuted;
      if (zPermuted != nullptr && !zPermuted->isView()) delete zPermuted;
    }

    mmul(xT, yT, zT, alpha, beta);

    if (zT != z) {
      z->assign(zT);
      delete zT;
      zT = z;
    }
    if (xReshaped != nullptr && xReshaped != x) {
      delete xReshaped;
      xT = x;
    }
  } else if (!sd::graph::dspHasDeviceMemory() &&
             xT->rankOf() == 3 && yT->rankOf() == 2 && zT->rankOf() == 3 &&
             xT->sizeAt(0) == 1 && xT->sizeAt(1) == 1 &&
             zT->sizeAt(0) == 1 && zT->sizeAt(1) == 1 &&
             xT->dataBuffer() != nullptr && zT->dataBuffer() != nullptr &&
             !xT->hasPaddedBuffer() && !zT->hasPaddedBuffer()) {
    // Zero-copy 2D squeeze for CPU single-token [1, 1, K] x [K, N] -> [1, 1, N] decode
    // (notably tied BFLOAT16/HALF lm_head [1, 1, 1024] x [248320, 1024]^T -> FLOAT32).
    // Dispatches directly into mmulMxM -> mixedGemv (NEON/AVX2) without allocating a
    // full-weight transpose dup or FLOAT32 cast or falling into batchedGemm INDEX2COORDS.
    const LongType xK = xT->sizeAt(2);
    const LongType xS = xT->strideAt(2);
    const LongType zN = zT->sizeAt(2);
    const LongType zS = zT->strideAt(2);
    ShapeDescriptor xDesc(xT->dataType(), 'c', std::vector<LongType>{1, xK},
                          std::vector<LongType>{xK * xS, xS});
    ShapeDescriptor zDesc(zT->dataType(), 'c', std::vector<LongType>{1, zN},
                          std::vector<LongType>{zN * zS, zS});
    NDArray x2d(xT->dataBuffer(), &xDesc, xT->getContext(), xT->offset());
    NDArray z2d(zT->dataBuffer(), &zDesc, zT->getContext(), zT->offset());
    mmul(&x2d, yT, &z2d, alpha, beta);
  } else {
    // Batched matmul - use unified dispatch.
    // For batch-broadcasted operands (e.g. [1,2,17,96] @ [1,1,96,33] or 4D @ 3D), build a
    // zero-copy stride-0 broadcast view over the leading batch axes so CPU/CUDA mmulNxN
    // (COORDS2INDEX) and CUDA dup->cuBLAS handle arbitrary batch broadcasts cleanly.
    const int xRankT = xT->rankOf();
    const int yRankT = yT->rankOf();
    const int zRankT = zT->rankOf();

    auto broadcastBatchView = [](NDArray* src, int targetRank, const LongType* targetShapeAll) -> NDArray* {
      const int srcRank = src->rankOf();
      const int batchRank = targetRank - 2;
      bool needsView = (srcRank != targetRank);
      if (!needsView) {
        for (int i = 0; i < batchRank; ++i) {
          if (src->sizeAt(i) != targetShapeAll[i]) {
            needsView = true;
            break;
          }
        }
      }
      if (!needsView) return src;

      std::vector<LongType> bShape(targetRank);
      std::vector<LongType> bStrides(targetRank);
      const int batchOffset = batchRank - (srcRank - 2);
      for (int i = 0; i < batchRank; ++i) {
        bShape[i] = targetShapeAll[i];
        const int srcIdx = i - batchOffset;
        if (srcIdx < 0 || (src->sizeAt(srcIdx) == 1 && targetShapeAll[i] != 1)) {
          bStrides[i] = 0;
        } else {
          bStrides[i] = src->strideAt(srcIdx);
        }
      }
      bShape[targetRank - 2] = src->sizeAt(srcRank - 2);
      bShape[targetRank - 1] = src->sizeAt(srcRank - 1);
      bStrides[targetRank - 2] = src->strideAt(srcRank - 2);
      bStrides[targetRank - 1] = src->strideAt(srcRank - 1);
      ShapeDescriptor descriptor(src->dataType(), src->ordering(), bShape, bStrides);
      return new NDArray(src->dataBuffer(), &descriptor, src->getContext(), src->offset());
    };

    NDArray* xRun = xT;
    NDArray* yRun = yT;
    const bool keep2DBroadcast = (xRankT == 2 || yRankT == 2);
    if (!keep2DBroadcast && zRankT > 2) {
      xRun = broadcastBatchView(xT, zRankT, zT->shapeOf());
      yRun = broadcastBatchView(yT, zRankT, zT->shapeOf());
    }

    const int xRankR = xRun->rankOf();
    const int yRankR = yRun->rankOf();
    if ((xRankR == 3 || xRankR == 4) && xRankR == yRankR && yRankR == zRankT) {
      if (sd::graph::dspHasDeviceMemory()) {
        // A supported transpose was already handled on the original operands above.
        // If it was unsupported, use the materialized operands and retain the generic
        // fallback for non-contiguous layouts and data types.
        if (!tryBlasStridedBatched(xRun, yRun, zT, alpha, beta)) {
          NDArray* xDup = xRun->dup();
          NDArray* yDup = yRun->dup();
          if (!tryBlasStridedBatched(xDup, yDup, zT, alpha, beta)) {
            mmulNxN(xDup, yDup, zT, alpha, beta, z->ordering());
          }
          deleteTemporary(xDup);
          deleteTemporary(yDup);
        }
      } else {
        // CPU: use mmulBatched for 3D/4D with matching ranks (uses OneDNN/BLAS; declines stride-0 views to mmulNxN)
        mmulBatched(xRun, yRun, zT, alpha, beta);
      }
    } else {
      // Fall back to mmulNxN for other cases
      mmulNxN(xRun, yRun, zT, alpha, beta, z->ordering());
    }

    if (xRun != xT) delete xRun;
    if (yRun != yT) delete yRun;
  }

  // Cleanup. CUDA temporaries are retired behind their last stream consumer;
  // CPU temporaries retain ordinary synchronous destruction.
  if (xT != x && xT != nullptr) deleteTemporary(xT);
  if (yT != y && yT != nullptr) deleteTemporary(yT);

  if (realFinalResult != nullptr && realFinalResult != z) {
    // Skip redundant copy when the result already shares the same buffer.
    if (realFinalResult->getDataBuffer() != z->getDataBuffer() ||
        realFinalResult->offset() != z->offset() ||
        realFinalResult->lengthOf() != z->lengthOf()) {
      realFinalResult->assign(z);
    }
  }
}

namespace ops {
namespace helpers {
SD_LIB_HIDDEN void fusedUnaryPreciseGeluRangeF32(const float* x, float* z, LongType start, LongType stop);
}  // namespace helpers
}  // namespace ops

namespace detail {

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDACC__)
static __attribute__((target("avx2"))) void mmulAddBiasTileAvx2F32_(
    float* __restrict cTile, LongType ldc, const float* __restrict bTile, LongType mLen, LongType nLen) {
  for (LongType i = 0; i < mLen; ++i) {
    float* __restrict row = cTile + i * ldc;
    LongType j = 0;
    for (; j + 16 <= nLen; j += 16) {
      _mm256_storeu_ps(row + j, _mm256_add_ps(_mm256_loadu_ps(row + j), _mm256_loadu_ps(bTile + j)));
      _mm256_storeu_ps(row + j + 8, _mm256_add_ps(_mm256_loadu_ps(row + j + 8), _mm256_loadu_ps(bTile + j + 8)));
    }
    for (; j + 8 <= nLen; j += 8) {
      _mm256_storeu_ps(row + j, _mm256_add_ps(_mm256_loadu_ps(row + j), _mm256_loadu_ps(bTile + j)));
    }
    for (; j < nLen; ++j) row[j] += bTile[j];
  }
}

static __attribute__((target("avx2"))) void mmulReluTileAvx2F32_(
    float* __restrict cTile, LongType ldc, LongType mLen, LongType nLen) {
  const __m256 vZero = _mm256_setzero_ps();
  for (LongType i = 0; i < mLen; ++i) {
    float* __restrict row = cTile + i * ldc;
    LongType j = 0;
    for (; j + 16 <= nLen; j += 16) {
      __m256 v0 = _mm256_loadu_ps(row + j);
      __m256 v1 = _mm256_loadu_ps(row + j + 8);
      _mm256_storeu_ps(row + j, _mm256_blendv_ps(v0, vZero, _mm256_cmp_ps(v0, vZero, _CMP_LT_OQ)));
      _mm256_storeu_ps(row + j + 8, _mm256_blendv_ps(v1, vZero, _mm256_cmp_ps(v1, vZero, _CMP_LT_OQ)));
    }
    for (; j + 8 <= nLen; j += 8) {
      __m256 v0 = _mm256_loadu_ps(row + j);
      _mm256_storeu_ps(row + j, _mm256_blendv_ps(v0, vZero, _mm256_cmp_ps(v0, vZero, _CMP_LT_OQ)));
    }
    for (; j < nLen; ++j) {
      if (row[j] < 0.0f) row[j] = 0.0f;
    }
  }
}

template <int MR>
static SD_INLINE __attribute__((target("avx2,fma"))) void mmulSmallMNNKernelMRx16Avx2Fma_(
    const float* __restrict aBase, LongType lda,
    const float* __restrict bStrip, LongType ldb,
    float* __restrict bBlk, bool packFromB,
    float* __restrict cBlk, LongType kc, bool firstK) {
  __m256 c0[MR];
  __m256 c1[MR];
  if (firstK) {
    for (int r = 0; r < MR; ++r) {
      c0[r] = _mm256_setzero_ps();
      c1[r] = _mm256_setzero_ps();
    }
  } else {
    for (int r = 0; r < MR; ++r) {
      c0[r] = _mm256_load_ps(cBlk + r * 16);
      c1[r] = _mm256_load_ps(cBlk + r * 16 + 8);
    }
  }
  if (packFromB) {
    for (LongType kk = 0; kk < kc; ++kk) {
      const float* bRow = bStrip + kk * ldb;
      if (kk + 4 < kc) {
        _mm_prefetch(reinterpret_cast<const char*>(bRow + 4 * ldb), _MM_HINT_T0);
      }
      const __m256 b0 = _mm256_loadu_ps(bRow);
      const __m256 b1 = _mm256_loadu_ps(bRow + 8);
      if (bBlk != nullptr) {
        _mm256_store_ps(bBlk + kk * 16, b0);
        _mm256_store_ps(bBlk + kk * 16 + 8, b1);
      }
      for (int r = 0; r < MR; ++r) {
        const __m256 ar = _mm256_broadcast_ss(aBase + r * lda + kk);
        c0[r] = _mm256_fmadd_ps(ar, b0, c0[r]);
        c1[r] = _mm256_fmadd_ps(ar, b1, c1[r]);
      }
    }
  } else {
    for (LongType kk = 0; kk < kc; ++kk) {
      const __m256 b0 = _mm256_load_ps(bBlk + kk * 16);
      const __m256 b1 = _mm256_load_ps(bBlk + kk * 16 + 8);
      for (int r = 0; r < MR; ++r) {
        const __m256 ar = _mm256_broadcast_ss(aBase + r * lda + kk);
        c0[r] = _mm256_fmadd_ps(ar, b0, c0[r]);
        c1[r] = _mm256_fmadd_ps(ar, b1, c1[r]);
      }
    }
  }
  for (int r = 0; r < MR; ++r) {
    _mm256_store_ps(cBlk + r * 16, c0[r]);
    _mm256_store_ps(cBlk + r * 16 + 8, c1[r]);
  }
}

// L1-tiled AVX2+FMA 6x16 small-M (1 <= M <= 64) row-major NN matmul + bias + optional activation.
// Eliminates catastrophic L1D/L2 4K-aliasing on power-of-2 ldb/ldc (e.g. N=2048 -> 8192B stride in
// ALBERT/Transformer FFNs) by streaming each 16-col strip of B once into a contiguous 4KB stack block
// during the first m-panel pass and accumulating into a contiguous 4KB stack cBlk before fusing bias
// and activation in L1D and writing each output row to C once.
static __attribute__((target("avx2,fma"))) void mmulSmallMNNTile16StripsAvx2FmaF32_(
    const float* __restrict aTile, LongType lda,
    const float* __restrict bTile, LongType ldb,
    const float* __restrict biasTile,
    float* __restrict cTile, LongType ldc,
    LongType mLen, LongType nFull16, LongType K, int postAct) {
  constexpr LongType kKC = 64;
  alignas(32) float bBlk[kKC * 16];
  alignas(32) float cBlk[64 * 16];
  const bool needPackB = (mLen > 6);
  const __m256 vZero = _mm256_setzero_ps();

  for (LongType j0 = 0; j0 < nFull16; j0 += 16) {
    for (LongType k0 = 0; k0 < K; k0 += kKC) {
      const LongType kc = std::min<LongType>(kKC, K - k0);
      const bool firstK = (k0 == 0);
      const float* bStrip = bTile + k0 * ldb + j0;
      LongType m = 0;
      for (; m + 6 <= mLen; m += 6) {
        const bool packNow = (m == 0);
        mmulSmallMNNKernelMRx16Avx2Fma_<6>(aTile + m * lda + k0, lda, bStrip, ldb,
                                           needPackB ? bBlk : nullptr, packNow, cBlk + m * 16, kc, firstK);
      }
      const LongType mRem = mLen - m;
      if (mRem > 0) {
        const bool packNow = (m == 0);
        switch (mRem) {
          case 5:
            mmulSmallMNNKernelMRx16Avx2Fma_<5>(aTile + m * lda + k0, lda, bStrip, ldb,
                                               needPackB ? bBlk : nullptr, packNow, cBlk + m * 16, kc, firstK);
            break;
          case 4:
            mmulSmallMNNKernelMRx16Avx2Fma_<4>(aTile + m * lda + k0, lda, bStrip, ldb,
                                               needPackB ? bBlk : nullptr, packNow, cBlk + m * 16, kc, firstK);
            break;
          case 3:
            mmulSmallMNNKernelMRx16Avx2Fma_<3>(aTile + m * lda + k0, lda, bStrip, ldb,
                                               needPackB ? bBlk : nullptr, packNow, cBlk + m * 16, kc, firstK);
            break;
          case 2:
            mmulSmallMNNKernelMRx16Avx2Fma_<2>(aTile + m * lda + k0, lda, bStrip, ldb,
                                               needPackB ? bBlk : nullptr, packNow, cBlk + m * 16, kc, firstK);
            break;
          default:
            mmulSmallMNNKernelMRx16Avx2Fma_<1>(aTile + m * lda + k0, lda, bStrip, ldb,
                                               needPackB ? bBlk : nullptr, packNow, cBlk + m * 16, kc, firstK);
            break;
        }
      }
    }

    const __m256 b0 = _mm256_loadu_ps(biasTile + j0);
    const __m256 b1 = _mm256_loadu_ps(biasTile + j0 + 8);
    if (postAct == 0) {
      for (LongType m = 0; m < mLen; ++m) {
        float* cRow = cTile + m * ldc + j0;
        _mm256_storeu_ps(cRow, _mm256_add_ps(_mm256_load_ps(cBlk + m * 16), b0));
        _mm256_storeu_ps(cRow + 8, _mm256_add_ps(_mm256_load_ps(cBlk + m * 16 + 8), b1));
      }
    } else if (postAct == 2) {
      for (LongType m = 0; m < mLen; ++m) {
        float* cRow = cTile + m * ldc + j0;
        const __m256 v0 = _mm256_add_ps(_mm256_load_ps(cBlk + m * 16), b0);
        const __m256 v1 = _mm256_add_ps(_mm256_load_ps(cBlk + m * 16 + 8), b1);
        _mm256_storeu_ps(cRow, _mm256_blendv_ps(v0, vZero, _mm256_cmp_ps(v0, vZero, _CMP_LT_OQ)));
        _mm256_storeu_ps(cRow + 8, _mm256_blendv_ps(v1, vZero, _mm256_cmp_ps(v1, vZero, _CMP_LT_OQ)));
      }
    } else {
      for (LongType m = 0; m < mLen; ++m) {
        _mm256_store_ps(cBlk + m * 16, _mm256_add_ps(_mm256_load_ps(cBlk + m * 16), b0));
        _mm256_store_ps(cBlk + m * 16 + 8, _mm256_add_ps(_mm256_load_ps(cBlk + m * 16 + 8), b1));
      }
      sd::ops::helpers::fusedUnaryPreciseGeluRangeF32(cBlk, cBlk, 0, mLen * 16);
      for (LongType m = 0; m < mLen; ++m) {
        float* cRow = cTile + m * ldc + j0;
        _mm256_storeu_ps(cRow, _mm256_load_ps(cBlk + m * 16));
        _mm256_storeu_ps(cRow + 8, _mm256_load_ps(cBlk + m * 16 + 8));
      }
    }
  }
}
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__) && !defined(SD_CUDA) && \
    !defined(SD_VULKAN) && !defined(SD_TPU) && !defined(SD_HEXAGON) && !defined(SD_LEVEL_ZERO)
// Wave 113 ARM64: L1-tiled NEON 4x8 small-M (1 <= M <= 64) row-major NN matmul + bias + optional activation.
// Mirrors x86_64 AVX2 6x16 small-M NN kernel: streams each 8-col strip of B once into a contiguous 2KB stack
// block, accumulates into a contiguous 2KB stack cBlk, and fuses bias + GELU/ReLU before writing C once.
template <int MR>
static SD_INLINE void mmulSmallMNNKernelMRx8Neon_(
    const float* __restrict aBase, LongType lda,
    const float* __restrict bStrip, LongType ldb,
    float* __restrict bBlk, bool packFromB,
    float* __restrict cBlk, LongType kc, bool firstK) {
  float32x4_t c0[MR];
  float32x4_t c1[MR];
  if (firstK) {
    for (int r = 0; r < MR; ++r) {
      c0[r] = vdupq_n_f32(0.0f);
      c1[r] = vdupq_n_f32(0.0f);
    }
  } else {
    for (int r = 0; r < MR; ++r) {
      c0[r] = vld1q_f32(cBlk + r * 8);
      c1[r] = vld1q_f32(cBlk + r * 8 + 4);
    }
  }
  if (packFromB) {
    for (LongType kk = 0; kk < kc; ++kk) {
      const float* bRow = bStrip + kk * ldb;
      const float32x4_t b0 = vld1q_f32(bRow);
      const float32x4_t b1 = vld1q_f32(bRow + 4);
      if (bBlk != nullptr) {
        vst1q_f32(bBlk + kk * 8, b0);
        vst1q_f32(bBlk + kk * 8 + 4, b1);
      }
      for (int r = 0; r < MR; ++r) {
        const float32x4_t ar = vdupq_n_f32(aBase[r * lda + kk]);
        c0[r] = vfmaq_f32(c0[r], ar, b0);
        c1[r] = vfmaq_f32(c1[r], ar, b1);
      }
    }
  } else {
    for (LongType kk = 0; kk < kc; ++kk) {
      const float32x4_t b0 = vld1q_f32(bBlk + kk * 8);
      const float32x4_t b1 = vld1q_f32(bBlk + kk * 8 + 4);
      for (int r = 0; r < MR; ++r) {
        const float32x4_t ar = vdupq_n_f32(aBase[r * lda + kk]);
        c0[r] = vfmaq_f32(c0[r], ar, b0);
        c1[r] = vfmaq_f32(c1[r], ar, b1);
      }
    }
  }
  for (int r = 0; r < MR; ++r) {
    vst1q_f32(cBlk + r * 8, c0[r]);
    vst1q_f32(cBlk + r * 8 + 4, c1[r]);
  }
}

static void mmulSmallMNNTile8StripsNeonF32_(
    const float* __restrict aTile, LongType lda,
    const float* __restrict bTile, LongType ldb,
    const float* __restrict biasTile,
    float* __restrict cTile, LongType ldc,
    LongType mLen, LongType nFull8, LongType K, int postAct) {
  constexpr LongType kKC = 64;
  alignas(16) float bBlk[kKC * 8];
  alignas(16) float cBlk[64 * 8];
  const bool needPackB = (mLen > 4);
  const float32x4_t vZero = vdupq_n_f32(0.0f);

  for (LongType j0 = 0; j0 < nFull8; j0 += 8) {
    for (LongType k0 = 0; k0 < K; k0 += kKC) {
      const LongType kc = std::min<LongType>(kKC, K - k0);
      const bool firstK = (k0 == 0);
      const float* bStrip = bTile + k0 * ldb + j0;
      LongType m = 0;
      for (; m + 4 <= mLen; m += 4) {
        const bool packNow = (m == 0);
        mmulSmallMNNKernelMRx8Neon_<4>(aTile + m * lda + k0, lda, bStrip, ldb,
                                       needPackB ? bBlk : nullptr, packNow, cBlk + m * 8, kc, firstK);
      }
      const LongType mRem = mLen - m;
      if (mRem > 0) {
        const bool packNow = (m == 0);
        switch (mRem) {
          case 3:
            mmulSmallMNNKernelMRx8Neon_<3>(aTile + m * lda + k0, lda, bStrip, ldb,
                                           needPackB ? bBlk : nullptr, packNow, cBlk + m * 8, kc, firstK);
            break;
          case 2:
            mmulSmallMNNKernelMRx8Neon_<2>(aTile + m * lda + k0, lda, bStrip, ldb,
                                           needPackB ? bBlk : nullptr, packNow, cBlk + m * 8, kc, firstK);
            break;
          default:
            mmulSmallMNNKernelMRx8Neon_<1>(aTile + m * lda + k0, lda, bStrip, ldb,
                                           needPackB ? bBlk : nullptr, packNow, cBlk + m * 8, kc, firstK);
            break;
        }
      }
    }

    const float32x4_t b0 = vld1q_f32(biasTile + j0);
    const float32x4_t b1 = vld1q_f32(biasTile + j0 + 4);
    if (postAct == 0) {
      for (LongType m = 0; m < mLen; ++m) {
        float* cRow = cTile + m * ldc + j0;
        vst1q_f32(cRow, vaddq_f32(vld1q_f32(cBlk + m * 8), b0));
        vst1q_f32(cRow + 4, vaddq_f32(vld1q_f32(cBlk + m * 8 + 4), b1));
      }
    } else if (postAct == 2) {
      for (LongType m = 0; m < mLen; ++m) {
        float* cRow = cTile + m * ldc + j0;
        const float32x4_t v0 = vaddq_f32(vld1q_f32(cBlk + m * 8), b0);
        const float32x4_t v1 = vaddq_f32(vld1q_f32(cBlk + m * 8 + 4), b1);
        vst1q_f32(cRow, vbslq_f32(vcltq_f32(v0, vZero), vZero, v0));
        vst1q_f32(cRow + 4, vbslq_f32(vcltq_f32(v1, vZero), vZero, v1));
      }
    } else {
      for (LongType m = 0; m < mLen; ++m) {
        vst1q_f32(cBlk + m * 8, vaddq_f32(vld1q_f32(cBlk + m * 8), b0));
        vst1q_f32(cBlk + m * 8 + 4, vaddq_f32(vld1q_f32(cBlk + m * 8 + 4), b1));
      }
      sd::ops::helpers::fusedUnaryPreciseGeluRangeF32(cBlk, cBlk, 0, mLen * 8);
      for (LongType m = 0; m < mLen; ++m) {
        float* cRow = cTile + m * ldc + j0;
        vst1q_f32(cRow, vld1q_f32(cBlk + m * 8));
        vst1q_f32(cRow + 4, vld1q_f32(cBlk + m * 8 + 4));
      }
    }
  }
}
#endif

static void mmulAddBiasTileF32_(
    float* __restrict cTile, LongType ldc, const float* __restrict bTile, LongType mLen, LongType nLen) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDACC__)
  static const bool hasAvx2 = __builtin_cpu_supports("avx2");
  if (hasAvx2) {
    mmulAddBiasTileAvx2F32_(cTile, ldc, bTile, mLen, nLen);
    return;
  }
#endif
  for (LongType i = 0; i < mLen; ++i) {
    float* __restrict row = cTile + i * ldc;
    PRAGMA_OMP_SIMD
    for (LongType j = 0; j < nLen; ++j) row[j] += bTile[j];
  }
}

static void mmulApplyPostActTileF32_(
    float* __restrict cTile, LongType ldc, LongType mLen, LongType nLen, int postAct) {
  if (postAct == 1) {
    for (LongType i = 0; i < mLen; ++i) {
      float* row = cTile + i * ldc;
      sd::ops::helpers::fusedUnaryPreciseGeluRangeF32(row, row, 0, nLen);
    }
  } else if (postAct == 2) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDACC__)
    static const bool hasAvx2 = __builtin_cpu_supports("avx2");
    if (hasAvx2) {
      mmulReluTileAvx2F32_(cTile, ldc, mLen, nLen);
      return;
    }
#endif
    for (LongType i = 0; i < mLen; ++i) {
      float* __restrict row = cTile + i * ldc;
      for (LongType j = 0; j < nLen; ++j) {
        if (row[j] < 0.0f) row[j] = 0.0f;
      }
    }
  }
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDACC__)
static __attribute__((target("avx2,fma"))) void mmulN1SmallKDotBiasAvx2FmaF32_(
    const float* __restrict aTile, LongType lda, const float* __restrict wLocal, float bias0,
    float* __restrict cTile, LongType mLen, LongType K) {
  LongType m = 0;
  if (K >= 8) {
    const LongType k8 = K & ~static_cast<LongType>(7);
    const __m256 vw0 = _mm256_loadu_ps(wLocal);
    if (K == 8) {
      for (; m + 4 <= mLen; m += 4) {
        const __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(aTile + (m + 0) * lda), vw0);
        const __m256 p1 = _mm256_mul_ps(_mm256_loadu_ps(aTile + (m + 1) * lda), vw0);
        const __m256 p2 = _mm256_mul_ps(_mm256_loadu_ps(aTile + (m + 2) * lda), vw0);
        const __m256 p3 = _mm256_mul_ps(_mm256_loadu_ps(aTile + (m + 3) * lda), vw0);
        const __m256 h01 = _mm256_hadd_ps(p0, p1);
        const __m256 h23 = _mm256_hadd_ps(p2, p3);
        const __m256 h = _mm256_hadd_ps(h01, h23);
        const __m128 sum4 = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
        _mm_storeu_ps(cTile + m, _mm_add_ps(sum4, _mm_set1_ps(bias0)));
      }
    } else if (K == 9) {
      const float w8 = wLocal[8];
      const __m128 vw8 = _mm_set1_ps(w8);
      const __m128 vb = _mm_set1_ps(bias0);
      for (; m + 4 <= mLen; m += 4) {
        const float* r0 = aTile + (m + 0) * lda;
        const float* r1 = aTile + (m + 1) * lda;
        const float* r2 = aTile + (m + 2) * lda;
        const float* r3 = aTile + (m + 3) * lda;
        const __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(r0), vw0);
        const __m256 p1 = _mm256_mul_ps(_mm256_loadu_ps(r1), vw0);
        const __m256 p2 = _mm256_mul_ps(_mm256_loadu_ps(r2), vw0);
        const __m256 p3 = _mm256_mul_ps(_mm256_loadu_ps(r3), vw0);
        const __m256 h01 = _mm256_hadd_ps(p0, p1);
        const __m256 h23 = _mm256_hadd_ps(p2, p3);
        const __m256 h = _mm256_hadd_ps(h01, h23);
        const __m128 sum4 = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
        const __m128 tail4 = _mm_set_ps(r3[8], r2[8], r1[8], r0[8]);
        _mm_storeu_ps(cTile + m, _mm_add_ps(_mm_fmadd_ps(tail4, vw8, sum4), vb));
      }
    } else {
      const __m128 vb = _mm_set1_ps(bias0);
      for (; m + 4 <= mLen; m += 4) {
        const float* r0 = aTile + (m + 0) * lda;
        const float* r1 = aTile + (m + 1) * lda;
        const float* r2 = aTile + (m + 2) * lda;
        const float* r3 = aTile + (m + 3) * lda;
        __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(r0), vw0);
        __m256 p1 = _mm256_mul_ps(_mm256_loadu_ps(r1), vw0);
        __m256 p2 = _mm256_mul_ps(_mm256_loadu_ps(r2), vw0);
        __m256 p3 = _mm256_mul_ps(_mm256_loadu_ps(r3), vw0);
        for (LongType k = 8; k < k8; k += 8) {
          const __m256 vw = _mm256_loadu_ps(wLocal + k);
          p0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + k), vw, p0);
          p1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + k), vw, p1);
          p2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + k), vw, p2);
          p3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + k), vw, p3);
        }
        const __m256 h01 = _mm256_hadd_ps(p0, p1);
        const __m256 h23 = _mm256_hadd_ps(p2, p3);
        const __m256 h = _mm256_hadd_ps(h01, h23);
        const __m128 sum4 = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
        alignas(16) float s[4];
        _mm_store_ps(s, _mm_add_ps(sum4, vb));
        for (LongType k = k8; k < K; ++k) {
          const float wk = wLocal[k];
          s[0] += r0[k] * wk;
          s[1] += r1[k] * wk;
          s[2] += r2[k] * wk;
          s[3] += r3[k] * wk;
        }
        cTile[m + 0] = s[0];
        cTile[m + 1] = s[1];
        cTile[m + 2] = s[2];
        cTile[m + 3] = s[3];
      }
    }
  }
  for (; m < mLen; ++m) {
    const float* r = aTile + m * lda;
    float acc = bias0;
    for (LongType k = 0; k < K; ++k) acc += r[k] * wLocal[k];
    cTile[m] = acc;
  }
}
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
static void mmulN1SmallKDotBiasNeonF32_(
    const float* __restrict aTile, LongType lda, const float* __restrict wLocal, float bias0,
    float* __restrict cTile, LongType mLen, LongType K) {
  LongType m = 0;
  const LongType k4 = K & ~static_cast<LongType>(3);
  if (k4 > 0) {
    for (; m + 4 <= mLen; m += 4) {
      const float* r0 = aTile + (m + 0) * lda;
      const float* r1 = aTile + (m + 1) * lda;
      const float* r2 = aTile + (m + 2) * lda;
      const float* r3 = aTile + (m + 3) * lda;
      float32x4_t p0 = vdupq_n_f32(0.0f);
      float32x4_t p1 = vdupq_n_f32(0.0f);
      float32x4_t p2 = vdupq_n_f32(0.0f);
      float32x4_t p3 = vdupq_n_f32(0.0f);
      for (LongType k = 0; k < k4; k += 4) {
        const float32x4_t vw = vld1q_f32(wLocal + k);
        p0 = vfmaq_f32(p0, vld1q_f32(r0 + k), vw);
        p1 = vfmaq_f32(p1, vld1q_f32(r1 + k), vw);
        p2 = vfmaq_f32(p2, vld1q_f32(r2 + k), vw);
        p3 = vfmaq_f32(p3, vld1q_f32(r3 + k), vw);
      }
      float s0 = vaddvq_f32(p0) + bias0;
      float s1 = vaddvq_f32(p1) + bias0;
      float s2 = vaddvq_f32(p2) + bias0;
      float s3 = vaddvq_f32(p3) + bias0;
      for (LongType k = k4; k < K; ++k) {
        const float wk = wLocal[k];
        s0 += r0[k] * wk;
        s1 += r1[k] * wk;
        s2 += r2[k] * wk;
        s3 += r3[k] * wk;
      }
      cTile[m + 0] = s0;
      cTile[m + 1] = s1;
      cTile[m + 2] = s2;
      cTile[m + 3] = s3;
    }
  }
  for (; m < mLen; ++m) {
    const float* r = aTile + m * lda;
    float acc = bias0;
    for (LongType k = 0; k < K; ++k) acc += r[k] * wLocal[k];
    cTile[m] = acc;
  }
}
#endif

// Zero-allocation fused FP32 xw_plus_b (x @ w + bias [+ precise_gelu | relu]) on CPU spin pools:
// - M == 1 (rank 2 [1, K] or rank 3 [1, 1, K]): routes through MmulM1SpinPool_ + inline AVX2/NEON bias + act.
// - M >= 2 (rank 2 [M, K] or rank 3 [B, S, K]): fuses bias + optional activation into each worker's L1-hot
//   (mTile x nTile) SGEMM output tile right after fastSingleThreadSgemmF32, eliminating evalShapeForMatmul
//   heap allocations and separate bias/activation passes (72x ALBERT + 73x AdaIN projections in Kokoro).
SD_LIB_HIDDEN bool tryRunCpuSpinMatmulBiasActF32(
    NDArray* x, NDArray* w, NDArray* bias, NDArray* z, bool transB, int postAct) {
#if !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU) && !defined(SD_HEXAGON) && !defined(SD_LEVEL_ZERO) && \
    (defined(__aarch64__) || (HAVE_ONEDNN && (DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL)))
  if (sd::graph::dspHasDeviceMemory() || !sd::env_helpersAllowed() || BlasHelper::getInstance().delegationOff()) {
    return false;
  }
  if (x == nullptr || w == nullptr || bias == nullptr || z == nullptr) return false;
  if (x->isEmpty() || w->isEmpty() || bias->isEmpty() || z->isEmpty()) return false;
  if (x->dataType() != DataType::FLOAT32 || w->dataType() != DataType::FLOAT32 ||
      bias->dataType() != DataType::FLOAT32 || z->dataType() != DataType::FLOAT32) {
    return false;
  }
  if (x->hasPaddedBuffer() || w->hasPaddedBuffer() || bias->hasPaddedBuffer() || z->hasPaddedBuffer()) {
    return false;
  }
  if (x->dataBuffer() == z->dataBuffer() || w->dataBuffer() == z->dataBuffer() ||
      bias->dataBuffer() == z->dataBuffer()) {
    return false;
  }
  const int xRank = x->rankOf();
  if ((xRank != 2 && xRank != 3) || w->rankOf() != 2 || z->rankOf() != xRank) return false;

  const LongType K = transB ? w->sizeAt(1) : w->sizeAt(0);
  const LongType N = transB ? w->sizeAt(0) : w->sizeAt(1);
  if (K < 1 || N < 1 || bias->lengthOf() != N || !shape::isDenseRowMajor(bias->shapeInfo())) return false;
  if (!shape::isDenseRowMajor(z->shapeInfo())) return false;

  LongType M = 0;
  LongType lda = 0;
  char effTransA = 'N';
  if (xRank == 2) {
    M = x->sizeAt(0);
    if (M < 1 || x->sizeAt(1) != K || z->sizeAt(0) != M || z->sizeAt(1) != N) return false;
    const LongType* aS = x->stridesOf();
    const bool aRowMaj = (K <= 1 || aS[1] == 1) && (M <= 1 || aS[0] >= K);
    const bool aColMaj = !aRowMaj && (M <= 1 || aS[0] == 1) && (K <= 1 || aS[1] >= M);
    if (!aRowMaj && !aColMaj) return false;
    effTransA = aRowMaj ? 'N' : 'T';
    lda = aRowMaj ? (M > 1 ? aS[0] : K) : (K > 1 ? aS[1] : M);
  } else {
    const LongType B = x->sizeAt(0);
    const LongType S = x->sizeAt(1);
    if (B < 1 || S < 1 || x->sizeAt(2) != K || z->sizeAt(0) != B || z->sizeAt(1) != S || z->sizeAt(2) != N) {
      return false;
    }
    const LongType* aS = x->stridesOf();
    if (K > 1 && aS[2] != 1) return false;
    if (B > 1 && aS[0] != S * (S > 1 ? aS[1] : K)) return false;
    M = B * S;
    if (M > 1 && S > 1 && aS[1] < K) return false;
    effTransA = 'N';
    lda = (S > 1) ? aS[1] : K;
  }

  const float* biasPtr = bias->bufferAsT<float>();
  float* zPtr = z->bufferAsT<float>();

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(__CUDACC__)
  if (M == 1) {
    const LongType aKStride = (xRank == 2) ? x->strideAt(1) : x->strideAt(2);
    const LongType cNStride = (xRank == 2) ? z->strideAt(1) : z->strideAt(2);
    if (tryCpuM1SpinGemvF32_(x, w, z, transB, K, N, aKStride, cNStride)) {
      mmulAddBiasTileF32_(zPtr, N, biasPtr, 1, N);
      if (postAct != 0) mmulApplyPostActTileF32_(zPtr, N, 1, N, postAct);
      return true;
    }
  }
#elif defined(__aarch64__) && !defined(__CUDACC__)
  // ARM64 NEON M==1 GEMV + fused bias + post-activation (e.g. Kokoro 73x AdaIN projections on Pi 4B).
  if (M == 1 && (K == 1 || ((xRank == 2) ? x->strideAt(1) : x->strideAt(2)) == 1)) {
    const LongType* bS = w->stridesOf();
    const LongType bStrideK = transB ? bS[1] : bS[0];
    const LongType bStrideN = transB ? bS[0] : bS[1];
    const bool bNContig = (N <= 1 || bStrideN == 1) && (K <= 1 || bStrideK >= N);
    const bool bKContig = !bNContig && (K <= 1 || bStrideK == 1) && (N <= 1 || bStrideN >= K);
    const LongType totalMacs = N * K;
    if ((bNContig || bKContig) && totalMacs <= 524288LL) {
      const float* xPtr = x->bufferAsT<float>();
      const float* yPtr = w->bufferAsT<float>();
      auto runNeonM1Range = [&](LongType nBegin, LongType nEnd) {
        if (bNContig) {
          const LongType ldb = (K > 1) ? bStrideK : N;
          LongType n = nBegin;
          for (; n + 16 <= nEnd; n += 16) {
            float32x4_t a0 = vld1q_f32(biasPtr + n + 0);
            float32x4_t a1 = vld1q_f32(biasPtr + n + 4);
            float32x4_t a2 = vld1q_f32(biasPtr + n + 8);
            float32x4_t a3 = vld1q_f32(biasPtr + n + 12);
            const float* wp = yPtr + n;
            for (LongType k = 0; k < K; ++k, wp += ldb) {
              const float32x4_t vx = vdupq_n_f32(xPtr[k]);
              a0 = vfmaq_f32(a0, vx, vld1q_f32(wp + 0));
              a1 = vfmaq_f32(a1, vx, vld1q_f32(wp + 4));
              a2 = vfmaq_f32(a2, vx, vld1q_f32(wp + 8));
              a3 = vfmaq_f32(a3, vx, vld1q_f32(wp + 12));
            }
            vst1q_f32(zPtr + n + 0, a0);
            vst1q_f32(zPtr + n + 4, a1);
            vst1q_f32(zPtr + n + 8, a2);
            vst1q_f32(zPtr + n + 12, a3);
          }
          for (; n + 4 <= nEnd; n += 4) {
            float32x4_t a0 = vld1q_f32(biasPtr + n);
            const float* wp = yPtr + n;
            for (LongType k = 0; k < K; ++k, wp += ldb) {
              a0 = vfmaq_f32(a0, vdupq_n_f32(xPtr[k]), vld1q_f32(wp));
            }
            vst1q_f32(zPtr + n, a0);
          }
          for (; n < nEnd; ++n) {
            float acc = biasPtr[n];
            const float* wp = yPtr + n;
            for (LongType k = 0; k < K; ++k, wp += ldb) acc += xPtr[k] * (*wp);
            zPtr[n] = acc;
          }
        } else {
          const LongType ldb = (N > 1) ? bStrideN : K;
          LongType n = nBegin;
          for (; n + 4 <= nEnd; n += 4) {
            const float* w0 = yPtr + (n + 0) * ldb;
            const float* w1 = yPtr + (n + 1) * ldb;
            const float* w2 = yPtr + (n + 2) * ldb;
            const float* w3 = yPtr + (n + 3) * ldb;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            LongType k = 0;
            for (; k + 4 <= K; k += 4) {
              const float32x4_t vx = vld1q_f32(xPtr + k);
              a0 = vfmaq_f32(a0, vx, vld1q_f32(w0 + k));
              a1 = vfmaq_f32(a1, vx, vld1q_f32(w1 + k));
              a2 = vfmaq_f32(a2, vx, vld1q_f32(w2 + k));
              a3 = vfmaq_f32(a3, vx, vld1q_f32(w3 + k));
            }
            float s0 = vaddvq_f32(a0) + biasPtr[n + 0];
            float s1 = vaddvq_f32(a1) + biasPtr[n + 1];
            float s2 = vaddvq_f32(a2) + biasPtr[n + 2];
            float s3 = vaddvq_f32(a3) + biasPtr[n + 3];
            for (; k < K; ++k) {
              const float xk = xPtr[k];
              s0 += xk * w0[k];
              s1 += xk * w1[k];
              s2 += xk * w2[k];
              s3 += xk * w3[k];
            }
            zPtr[n + 0] = s0;
            zPtr[n + 1] = s1;
            zPtr[n + 2] = s2;
            zPtr[n + 3] = s3;
          }
          for (; n < nEnd; ++n) {
            const float* wr = yPtr + n * ldb;
            float32x4_t acc = vdupq_n_f32(0.0f);
            LongType k = 0;
            for (; k + 4 <= K; k += 4) acc = vfmaq_f32(acc, vld1q_f32(xPtr + k), vld1q_f32(wr + k));
            float s = vaddvq_f32(acc) + biasPtr[n];
            for (; k < K; ++k) s += xPtr[k] * wr[k];
            zPtr[n] = s;
          }
        }
        if (postAct != 0) mmulApplyPostActTileF32_(zPtr + nBegin, N, 1, nEnd - nBegin, postAct);
      };
      const int maxW = std::min(4, std::min(std::max(1, Environment::getInstance().maxMasterThreads()),
                                            std::max(1, cpuDecodeSpinPoolMaxThreads())));
      const int nTasks = (totalMacs > 65536LL && N >= 64) ? std::min<int>(maxW, static_cast<int>(N / 32)) : 1;
      bool ranPar = false;
      if (nTasks > 1) {
        struct NeonM1Ctx { decltype(runNeonM1Range)* fn; LongType N; int nTasks; } nctx{&runNeonM1Range, N, nTasks};
        auto nSpinFn = [](int tid, void* raw) {
          auto* c = static_cast<NeonM1Ctx*>(raw);
          const LongType s = (c->N * tid) / c->nTasks;
          const LongType e = (c->N * (tid + 1)) / c->nTasks;
          if (s < e) (*c->fn)(s, e);
        };
        ranPar = tryRunCpuDecodeSpinTasks(nTasks, nSpinFn, &nctx);
      }
      if (!ranPar) runNeonM1Range(0, N);
      return true;
    }
  }
#endif

  const LongType* bS = w->stridesOf();
  const LongType bStrideK = transB ? bS[1] : bS[0];
  const LongType bStrideN = transB ? bS[0] : bS[1];
  const bool bRowMaj = (N <= 1 || bStrideN == 1) && (K <= 1 || bStrideK >= N);
  const bool bColMaj = !bRowMaj && (K <= 1 || bStrideK == 1) && (N <= 1 || bStrideN >= K);
  if (!bRowMaj && !bColMaj) return false;

  const char effTransB = bRowMaj ? 'N' : 'T';
  const LongType ldb = bRowMaj ? (K > 1 ? bStrideK : N) : (N > 1 ? bStrideN : K);
  const LongType ldc = N;

  const float* xPtr = x->bufferAsT<float>();
  const float* yPtr = w->bufferAsT<float>();
  const LongType totalMacs = M * N * K;
  const bool logTiming = DSP_DIAG_ENABLED(TIMING) && totalMacs >= 1000000LL;
  const auto t0 = logTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

  const int physMax = std::max(1, Environment::getInstance().maxMasterThreads());
  const bool useWidePool = (totalMacs >= 4194304LL);
  const int poolCap =
      useWidePool ? std::min(physMax, std::max(1, cpuWideSpinPoolMaxThreads()))
                  : std::min(physMax, std::max(1, cpuDecodeSpinPoolMaxThreads()));
  const int maxWorkers = (totalMacs < 32768LL) ? 1 : poolCap;

  LongType mTile = M;
  LongType nTile = N;
  if (maxWorkers > 1) {
    const LongType want = static_cast<LongType>(maxWorkers);
    const LongType maxMTiles = (M >= 32) ? std::min<LongType>(want, M / 16) : 1;
    const LongType maxNTiles = (N >= 64) ? std::min<LongType>(want, N / 32)
                                         : ((N >= 32 && totalMacs >= 65536LL) ? std::min<LongType>(want, N / 16) : 1);
    if (maxNTiles >= maxMTiles && maxNTiles > 1 && M < want * 16) {
      const LongType nTilesWant = std::min<LongType>(want, maxNTiles);
      LongType rawNTile = std::max<LongType>(N >= 64 ? 32 : 16, (N + nTilesWant - 1) / nTilesWant);
      if (N >= 64) rawNTile = (rawNTile + 15) & ~static_cast<LongType>(15);
      nTile = std::min<LongType>(N, rawNTile);
      const LongType actualNTiles = (N + nTile - 1) / nTile;
      const LongType remWant = (want + actualNTiles - 1) / actualNTiles;
      if (remWant > 1 && M >= 32) {
        mTile = std::max<LongType>(16, (M + remWant - 1) / remWant);
      }
    } else if (maxMTiles > 1) {
      const LongType mTilesWant = std::min<LongType>(want, maxMTiles);
      mTile = std::max<LongType>(16, (M + mTilesWant - 1) / mTilesWant);
      const LongType actualMTiles = (M + mTile - 1) / mTile;
      const LongType remWant = (want + actualMTiles - 1) / actualMTiles;
      if (remWant > 1 && N >= 64) {
        LongType rawNTile = std::max<LongType>(32, (N + remWant - 1) / remWant);
        rawNTile = (rawNTile + 15) & ~static_cast<LongType>(15);
        nTile = std::min<LongType>(N, rawNTile);
      }
    }
  }
  const LongType mTiles = (M + mTile - 1) / mTile;
  const LongType nTiles = (N + nTile - 1) / nTile;
  const LongType totalTasks = mTiles * nTiles;
  std::atomic<bool> anyFailed{false};
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDACC__)
  static const bool hasAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  const bool useAvx2SmallMNN = hasAvx2Fma && effTransA == 'N' && effTransB == 'N' && mTile >= 1 && mTile <= 64 && N >= 16;
  const bool useNeonSmallMNN = false;
  const bool useN1SmallK = effTransA == 'N' && N == 1 && K >= 1 && K <= 64;
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
  const bool useAvx2SmallMNN = false;
  const bool useNeonSmallMNN = effTransA == 'N' && effTransB == 'N' && mTile >= 1 && mTile <= 64 && N >= 8;
  const bool useN1SmallK = effTransA == 'N' && N == 1 && K >= 1 && K <= 64;
#else
  const bool useAvx2SmallMNN = false;
  const bool useNeonSmallMNN = false;
  const bool useN1SmallK = effTransA == 'N' && N == 1 && K >= 1 && K <= 64;
#endif
  alignas(32) float wLocalN1[64];
  if (useN1SmallK) {
    for (LongType k = 0; k < K; ++k) {
      wLocalN1[k] = yPtr[k * bStrideK];
    }
  }

  auto runTaskRange = [&](LongType tStart, LongType tStop) {
    for (LongType t = tStart; t < tStop; ++t) {
      const LongType mt = t / nTiles;
      const LongType nt = t - mt * nTiles;
      const LongType m0 = mt * mTile;
      const LongType mLen = std::min(mTile, M - m0);
      const LongType n0 = nt * nTile;
      const LongType nLen = std::min(nTile, N - n0);
      const float* aTile = xPtr + (effTransA == 'N' ? m0 * lda : m0);
      const float* bTile = yPtr + (effTransB == 'N' ? n0 : n0 * ldb);
      float* cTile = zPtr + m0 * ldc + n0;
      if (useN1SmallK) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDACC__)
        if (hasAvx2Fma) {
          mmulN1SmallKDotBiasAvx2FmaF32_(aTile, lda, wLocalN1, biasPtr[0], cTile, mLen, K);
        } else {
          for (LongType m = 0; m < mLen; ++m) {
            const float* r = aTile + m * lda;
            float acc = biasPtr[0];
            for (LongType k = 0; k < K; ++k) acc += r[k] * wLocalN1[k];
            cTile[m] = acc;
          }
        }
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
        mmulN1SmallKDotBiasNeonF32_(aTile, lda, wLocalN1, biasPtr[0], cTile, mLen, K);
#else
        for (LongType m = 0; m < mLen; ++m) {
          const float* r = aTile + m * lda;
          float acc = biasPtr[0];
          for (LongType k = 0; k < K; ++k) acc += r[k] * wLocalN1[k];
          cTile[m] = acc;
        }
#endif
        if (postAct != 0) mmulApplyPostActTileF32_(cTile, 1, mLen, 1, postAct);
        continue;
      }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDACC__)
      if (useAvx2SmallMNN && mLen <= 64 && nLen >= 16) {
        const LongType nFull16 = nLen & ~static_cast<LongType>(15);
        mmulSmallMNNTile16StripsAvx2FmaF32_(aTile, lda, bTile, ldb, biasPtr + n0, cTile, ldc, mLen, nFull16, K,
                                            postAct);
        const LongType nRem = nLen - nFull16;
        if (nRem > 0) {
          if (!fastSingleThreadSgemmF32(effTransA, effTransB, mLen, nRem, K, 1.0f, aTile, lda, bTile + nFull16, ldb,
                                        0.0f, cTile + nFull16, ldc)) {
            anyFailed.store(true, std::memory_order_relaxed);
            return;
          }
          mmulAddBiasTileF32_(cTile + nFull16, ldc, biasPtr + n0 + nFull16, mLen, nRem);
          if (postAct != 0) mmulApplyPostActTileF32_(cTile + nFull16, ldc, mLen, nRem, postAct);
        }
        continue;
      }
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
      if (useNeonSmallMNN && mLen <= 64 && nLen >= 8) {
        const LongType nFull8 = nLen & ~static_cast<LongType>(7);
        mmulSmallMNNTile8StripsNeonF32_(aTile, lda, bTile, ldb, biasPtr + n0, cTile, ldc, mLen, nFull8, K, postAct);
        const LongType nRem = nLen - nFull8;
        if (nRem > 0) {
          if (!fastSingleThreadSgemmF32(effTransA, effTransB, mLen, nRem, K, 1.0f, aTile, lda, bTile + nFull8, ldb,
                                        0.0f, cTile + nFull8, ldc)) {
            anyFailed.store(true, std::memory_order_relaxed);
            return;
          }
          mmulAddBiasTileF32_(cTile + nFull8, ldc, biasPtr + n0 + nFull8, mLen, nRem);
          if (postAct != 0) mmulApplyPostActTileF32_(cTile + nFull8, ldc, mLen, nRem, postAct);
        }
        continue;
      }
#endif
      if (!fastSingleThreadSgemmF32(effTransA, effTransB, mLen, nLen, K, 1.0f, aTile, lda, bTile, ldb,
                                    0.0f, cTile, ldc)) {
        anyFailed.store(true, std::memory_order_relaxed);
        return;
      }
      mmulAddBiasTileF32_(cTile, ldc, biasPtr + n0, mLen, nLen);
      if (postAct != 0) mmulApplyPostActTileF32_(cTile, ldc, mLen, nLen, postAct);
    }
  };

  if (maxWorkers <= 1 || totalTasks <= 1) {
    runTaskRange(0, totalTasks);
  } else {
    const int numWorkers = static_cast<int>(std::min<LongType>(totalTasks, maxWorkers));
    struct SpinCtx {
      decltype(runTaskRange)* fn;
      LongType total;
      int workers;
    } sctx{&runTaskRange, totalTasks, numWorkers};
    auto spinFn = [](int tid, void* raw) {
      auto* c = static_cast<SpinCtx*>(raw);
      const LongType s = (c->total * tid) / c->workers;
      const LongType e = (c->total * (tid + 1)) / c->workers;
      if (s < e) (*c->fn)(s, e);
    };
    const bool ran = useWidePool ? tryRunCpuWideSpinTasks(numWorkers, spinFn, &sctx)
                                 : tryRunCpuDecodeSpinTasks(numWorkers, spinFn, &sctx);
    if (!ran) {
      auto work = PRAGMA_THREADS_FOR { runTaskRange(start, stop); };
      samediff::Threads::parallel_for(work, 0, totalTasks, 1, numWorkers);
    }
  }
  if (anyFailed.load(std::memory_order_relaxed)) return false;

  if (logTiming) {
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    const char* pathTag = useAvx2SmallMNN
                              ? (postAct == 1 ? "spin_avx2_nn_bias_gelu"
                                              : (postAct == 2 ? "spin_avx2_nn_bias_relu" : "spin_avx2_nn_bias"))
                              : (useNeonSmallMNN
                                     ? (postAct == 1 ? "spin_neon_nn_bias_gelu"
                                                     : (postAct == 2 ? "spin_neon_nn_bias_relu" : "spin_neon_nn_bias"))
                                     : (postAct == 1 ? "spin_sgemm_bias_gelu"
                                                     : (postAct == 2 ? "spin_sgemm_bias_relu" : "spin_sgemm_bias")));
    DSP_DIAG(TIMING,
             "mmul_matmul_detail path=%s trans=(%c,%c) B=1 M=%lld N=%lld K=%lld "
             "ld=(%lld,%lld,%lld) mTile=%lld tasks=%lld wide=%d total_us=%.1f",
             pathTag,
             effTransA, effTransB, static_cast<long long>(M), static_cast<long long>(N),
             static_cast<long long>(K), static_cast<long long>(lda), static_cast<long long>(ldb),
             static_cast<long long>(ldc), static_cast<long long>(mTile), static_cast<long long>(totalTasks),
             useWidePool ? 1 : 0, us);
  }
  return true;
#else
  (void)x;
  (void)w;
  (void)bias;
  (void)z;
  (void)transB;
  (void)postAct;
  return false;
#endif
}

SD_LIB_HIDDEN bool tryRunCpuSpinMatmulBiasF32(NDArray* x, NDArray* w, NDArray* bias, NDArray* z, bool transB) {
  return tryRunCpuSpinMatmulBiasActF32(x, w, bias, z, transB, 0);
}

}  // namespace detail

}  // namespace sd

#endif
