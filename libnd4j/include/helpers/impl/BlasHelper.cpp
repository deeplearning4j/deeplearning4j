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
//  @author raver119@gmail.com
//
#include <helpers/BlasHelper.h>
#include <helpers/BlasDelegation.h>
#include <execution/Threads.h>
#include <system/Environment.h>
#include <system/env_functions.h>

namespace sd {
namespace detail {
void parkCpuSpinPoolForExternalPool();
}  // namespace detail
}  // namespace sd
#include <graph/DspDeviceDispatch.h>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

// MKL VML detection - only include VML functions, not full MKL (to avoid CBLAS conflicts with OpenBLAS)
// Note: We use MklVmlHelper.h for VML functions, which handles HAVE_MKL_VML internally
// Do NOT include mkl.h here as it conflicts with OpenBLAS cblas.h
#ifdef HAVE_MKL
#define MKL_AVAILABLE 1
#else
#define MKL_AVAILABLE 0
#endif

// BLAS thread control function declarations
// When MKL is available, use MKL thread functions; otherwise use OpenBLAS
#if defined(HAVE_MKL)
// MKL is primary BLAS - use MKL thread control
#include <mkl_service.h>

// Global constructor that runs at library load time
namespace {
  struct MklThreadInitializer {
    MklThreadInitializer() {
      // (no-op for the default case) Leave MKL at its native multi-threaded
      // default (all cores). Previously this pinned MKL to 1 thread at library
      // load, which serialized every BLAS-bound op (transformer / embedding
      // GEMMs) onto a single core. MKL is thread-safe; cross-caller safety comes
      // from BLAS call serialization (enabled by default, SD_BLAS_SERIALIZE),
      // not from single-threading. Explicit MKL_NUM_THREADS is honored by MKL
      // itself; SD_OPENBLAS_THREADS is applied in initializeBlasThreading().
      // Mirrors the OpenBlasThreadInitializer de-pin below.
    }
  };
  static MklThreadInitializer __mkl_thread_init;
}

#elif HAVE_OPENBLAS && !defined(SD_CUDA)
// OpenBLAS is primary BLAS (CPU builds only - CUDA uses cuBLAS)
extern "C" void openblas_set_num_threads(int num_threads);
extern "C" int openblas_get_num_threads(void);

// Global constructor that runs at library load time
// This ensures OpenBLAS is set to single-threaded mode BEFORE any other code runs,
// preventing TLS corruption crashes with OpenMP threading.
namespace {
  struct OpenBlasThreadInitializer {
    OpenBlasThreadInitializer() {
      // (no-op) Leave OpenBLAS at its native multi-threaded default (all cores).
      // Previously this pinned OpenBLAS to 1 thread at library load, which serialized
      // every BLAS-bound op (transformer / embedding GEMMs) onto a single core.
      // OPENBLAS_NUM_THREADS is honored by OpenBLAS itself; SD_OPENBLAS_THREADS is applied
      // in initializeBlasThreading(). Thread-safety comes from BLAS call serialization
      // (enabled by default), not from single-threading.
    }
  };
  // This global variable's constructor runs at library load time
  static OpenBlasThreadInitializer __openblas_thread_init;
}
#endif

extern "C" SD_LIB_EXPORT int nd4j_process_blas_symbols_abi_v1() { return 1; }

namespace sd {

namespace {
// The process BLAS entry points BlasHelper calls, in initializeFunctions' slot order. No LAPACK routine is
// resolved here: the dense linear-algebra ops reach LAPACK/cuSOLVER through their own helpers and the
// LINALG/1 delegation region (ADR-0159 Section 3p), never through a BlasHelper function pointer.
constexpr int kBlasFunctionCount = 6;
const char* const kBlasFunctionSymbols[kBlasFunctionCount] = {
    "cblas_sgemv", "cblas_dgemv", "cblas_sgemm", "cblas_dgemm", "cblas_sgemm_batch", "cblas_dgemm_batch"};

void resolveProcessBlasFunctions(Pointer* functions) {
#if !defined(_WIN32)
  for (int i = 0; i < kBlasFunctionCount; ++i) {
    functions[i] = dlsym(RTLD_DEFAULT, kBlasFunctionSymbols[i]);
  }
#else
  (void)functions;
#endif
}

// Process-resolved GEMM entry points (initializeFunctions) that the zero-seeded guards below forward to
// when the build links no BLAS directly.
CblasSgemm gProcessSgemm = nullptr;
CblasDgemm gProcessDgemm = nullptr;
CblasSgemmBatch gProcessSgemmBatch = nullptr;
CblasDgemmBatch gProcessDgemmBatch = nullptr;

// A K == 1 GEMM is the outer product C[m,n] = alpha * (0 + opA[m,0] * opB[0,n]). The native contract
// (usualGemm, OpenBLAS, cuBLAS, MKL for K >= 2) seeds each dot product with +0 and adds +0 for an absent
// beta, so a (+0) * (-0) product stores +0 whatever alpha's sign. MKL's K == 1, beta == 0 shortcut stores
// the raw scaled product instead and reports -0 for every alpha > 0. The outer product is bound by its
// M*N stores, so computing it here costs what the vendor kernel costs and keeps every BLAS on one contract.
template <typename T>
bool needsZeroSeededOuterProduct(int K, T alpha, T beta) {
  return K == 1 && beta == static_cast<T>(0) && alpha != static_cast<T>(0);
}

template <typename T>
void zeroSeededOuterProduct(CBLAS_ORDER layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, int M, int N,
                            T alpha, const T* A, int lda, const T* B, int ldb, T* C, int ldc, bool parallel) {
  const bool rowMajor = layout == CblasRowMajor;
  const bool aTrans = transA != CblasNoTrans;
  const bool bTrans = transB != CblasNoTrans;
  // Element step of opA[m,0] along m and of opB[0,n] along n in the caller's storage order.
  const LongType aStep = rowMajor ? (aTrans ? 1 : lda) : (aTrans ? lda : 1);
  const LongType bStep = rowMajor ? (bTrans ? ldb : 1) : (bTrans ? 1 : ldb);
  // C lines run along its leading dimension: rows of a row-major C, columns of a column-major C.
  const LongType lines = rowMajor ? M : N;
  const LongType lineLength = rowMajor ? N : M;
  const T* lineVector = rowMajor ? A : B;
  const T* elementVector = rowMajor ? B : A;
  const LongType lineStep = rowMajor ? aStep : bStep;
  const LongType elementStep = rowMajor ? bStep : aStep;
  const T zero = static_cast<T>(0);

  auto func = PRAGMA_THREADS_FOR_2D {
    for (auto line = start_x; line < stop_x; ++line) {
      const T lineValue = lineVector[line * lineStep];
      T* cLine = C + line * static_cast<LongType>(ldc);
      PRAGMA_OMP_SIMD
      for (auto e = start_y; e < stop_y; ++e) {
        cLine[e] = alpha * (zero + lineValue * elementVector[e * elementStep]) + zero;
      }
    }
  };
  if (parallel && lines * lineLength >= Environment::getInstance().elementwiseThreshold()) {
    samediff::Threads::parallel_for(func, 0, lines, 1, 0, lineLength, 1);
  } else {
    func(0, 0, lines, 1, 0, lineLength, 1);
  }
}

std::atomic<bool> gExplicitBlasThreadsEnv_{false};
std::atomic<int> gLastSyncedBlasThreads_{0};

void syncExternalBlasThreadsAndParkSpinPool_() {
  sd::detail::parkCpuSpinPoolForExternalPool();
#if defined(HAVE_MKL) || (HAVE_OPENBLAS && !defined(SD_CUDA))
  if (!gExplicitBlasThreadsEnv_.load(std::memory_order_relaxed)) {
    const int envMax = sd::Environment::getInstance().maxMasterThreads();
    if (envMax > 0 && envMax != gLastSyncedBlasThreads_.load(std::memory_order_relaxed)) {
      gLastSyncedBlasThreads_.store(envMax, std::memory_order_relaxed);
      BlasHelper::getInstance().setOpenblasThreads(envMax);
    }
  }
#endif
}

template <typename T, typename Gemm>
void zeroSeededGemm(Gemm forward, CBLAS_ORDER layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, int M, int N,
                    int K, T alpha, T* A, int lda, T* B, int ldb, T beta, T* C, int ldc) {
  if (needsZeroSeededOuterProduct(K, alpha, beta)) {
    zeroSeededOuterProduct<T>(layout, transA, transB, M, N, alpha, A, lda, B, ldb, C, ldc, true);
    return;
  }
  syncExternalBlasThreadsAndParkSpinPool_();
  forward(layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}

// Grouped batch: zero-seeded groups run here (parallel across the group's matrices); a call with none
// is forwarded whole, otherwise each remaining group is forwarded alone with its slice of the arrays.
template <typename T, typename GemmBatch>
void zeroSeededGemmBatch(GemmBatch forward, CBLAS_ORDER layout, CBLAS_TRANSPOSE* transA, CBLAS_TRANSPOSE* transB,
                         int* M, int* N, int* K, T* alpha, T** A, int* lda, T** B, int* ldb, T* beta, T** C,
                         int* ldc, int groupCount, int* groupSize) {
  bool anySeeded = false;
  for (int g = 0; g < groupCount && !anySeeded; ++g) {
    anySeeded = needsZeroSeededOuterProduct(K[g], alpha[g], beta[g]);
  }
  if (!anySeeded) {
    syncExternalBlasThreadsAndParkSpinPool_();
    forward(layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, groupCount, groupSize);
    return;
  }

  LongType first = 0;
  for (int g = 0; g < groupCount; ++g) {
    if (needsZeroSeededOuterProduct(K[g], alpha[g], beta[g])) {
      const bool single = groupSize[g] == 1;
      auto func = PRAGMA_THREADS_FOR {
        for (auto i = start; i < stop; ++i) {
          zeroSeededOuterProduct<T>(layout, transA[g], transB[g], M[g], N[g], alpha[g], A[first + i], lda[g],
                                    B[first + i], ldb[g], C[first + i], ldc[g], single);
        }
      };
      if (single) {
        func(0, 0, 1, 1);
      } else {
        samediff::Threads::parallel_tad(func, 0, groupSize[g]);
      }
    } else {
      forward(layout, transA + g, transB + g, M + g, N + g, K + g, alpha + g, A + first, lda + g, B + first,
              ldb + g, beta + g, C + first, ldc + g, 1, groupSize + g);
    }
    first += groupSize[g];
  }
}

#if defined(HAS_FLOAT32)
void zeroSeededSgemm(CBLAS_ORDER layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, int M, int N, int K,
                     float alpha, float* A, int lda, float* B, int ldb, float beta, float* C, int ldc) {
#if __EXTERNAL_BLAS__ || HAVE_OPENBLAS
  zeroSeededGemm<float>((CblasSgemm)&cblas_sgemm, layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#else
  zeroSeededGemm<float>(gProcessSgemm, layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#endif
}

void zeroSeededSgemmBatch(CBLAS_ORDER layout, CBLAS_TRANSPOSE* transA, CBLAS_TRANSPOSE* transB, int* M, int* N,
                          int* K, float* alpha, float** A, int* lda, float** B, int* ldb, float* beta, float** C,
                          int* ldc, int groupCount, int* groupSize) {
#if __EXTERNAL_BLAS__
  zeroSeededGemmBatch<float>((CblasSgemmBatch)&cblas_sgemm_batch, layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C,
                             ldc, groupCount, groupSize);
#else
  zeroSeededGemmBatch<float>(gProcessSgemmBatch, layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C,
                             ldc, groupCount, groupSize);
#endif
}
#endif

#if defined(HAS_DOUBLE)
void zeroSeededDgemm(CBLAS_ORDER layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, int M, int N, int K,
                     double alpha, double* A, int lda, double* B, int ldb, double beta, double* C, int ldc) {
#if __EXTERNAL_BLAS__ || HAVE_OPENBLAS
  zeroSeededGemm<double>((CblasDgemm)&cblas_dgemm, layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#else
  zeroSeededGemm<double>(gProcessDgemm, layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#endif
}

void zeroSeededDgemmBatch(CBLAS_ORDER layout, CBLAS_TRANSPOSE* transA, CBLAS_TRANSPOSE* transB, int* M, int* N,
                          int* K, double* alpha, double** A, int* lda, double** B, int* ldb, double* beta,
                          double** C, int* ldc, int groupCount, int* groupSize) {
#if __EXTERNAL_BLAS__
  zeroSeededGemmBatch<double>((CblasDgemmBatch)&cblas_dgemm_batch, layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C,
                              ldc, groupCount, groupSize);
#else
  zeroSeededGemmBatch<double>(gProcessDgemmBatch, layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C,
                              ldc, groupCount, groupSize);
#endif
}
#endif
}  // namespace

BlasHelper::BlasHelper() {
  // Detect MKL availability at compile time
#if MKL_AVAILABLE
  _hasMkl = true;
  _hasMklBatchStrided = true;  // MKL always has strided batch GEMM
  _hasBf16gemm = true;         // MKL supports bf16 GEMM
  _hasBf16gemmBatch = true;    // MKL supports batched bf16 GEMM
  sd_debug("Intel MKL detected - enabling extended BLAS features\n", "");
#else
  _hasMkl = false;
  _hasMklBatchStrided = false;
  _hasBf16gemm = false;
  _hasBf16gemmBatch = false;
#endif

  // Initialize BLAS threading configuration from environment
  initializeBlasThreading();

  // If MKL is available, disable serialization by default since MKL is thread-safe
#if MKL_AVAILABLE
  // Don't override if user explicitly set SD_BLAS_SERIALIZE
  const char* serializeEnv = std::getenv("SD_BLAS_SERIALIZE");
  if (serializeEnv == nullptr) {
    _serializeBlasCalls.store(false);
    sd_debug("BLAS serialization disabled (MKL is thread-safe)\n", "");
  }
#endif
}

BlasHelper &BlasHelper::getInstance() {
  static BlasHelper* instance = nullptr;
  static std::once_flag initFlag;
  std::call_once(initFlag, []() {
    instance = new BlasHelper();
  });
  return *instance;
}

void BlasHelper::initializeFunctions(Pointer *functions) {
  sd_debug("Initializing BLAS\n", "");

  Pointer resolvedFunctions[kBlasFunctionCount] = {};
  if (functions == nullptr) {
    resolveProcessBlasFunctions(resolvedFunctions);
    functions = resolvedFunctions;
  }

  _hasSgemv = functions[0] != nullptr;
  _hasSgemm = functions[2] != nullptr;

  _hasDgemv = functions[1] != nullptr;
  _hasDgemm = functions[3] != nullptr;

  _hasSgemmBatch = functions[4] != nullptr;
  _hasDgemmBatch = functions[5] != nullptr;
  if (!sd::graph::dspIsCudaBuild()) {
    this->cblasSgemv = (CblasSgemv)functions[0];
    this->cblasDgemv = (CblasDgemv)functions[1];
    this->cblasSgemm = (CblasSgemm)functions[2];
    this->cblasDgemm = (CblasDgemm)functions[3];
    this->cblasSgemmBatch = (CblasSgemmBatch)functions[4];
    this->cblasDgemmBatch = (CblasDgemmBatch)functions[5];
    gProcessSgemm = this->cblasSgemm;
    gProcessDgemm = this->cblasDgemm;
    gProcessSgemmBatch = this->cblasSgemmBatch;
    gProcessDgemmBatch = this->cblasDgemmBatch;
  }
}

void BlasHelper::initializeDeviceFunctions(Pointer *functions) {
  sd_debug("Initializing device BLAS\n", "");

}

namespace {
// Function-local thread_local avoids MSVC C2492 with dllexport.
bool& threadDelegationOff() {
  static thread_local bool off = false;
  return off;
}
}  // namespace

BlasHelper::ThreadDelegationOff::ThreadDelegationOff() : _previous(threadDelegationOff()) {
  threadDelegationOff() = true;
}

BlasHelper::ThreadDelegationOff::~ThreadDelegationOff() { threadDelegationOff() = _previous; }

bool BlasHelper::delegationOff() {
  return sd::env_blasFallback() || threadDelegationOff() || !sd::env_isEnableBlas();
}

bool blasDelegationOff() { return BlasHelper::delegationOff(); }

bool BlasHelper::threadDelegationOffActive() { return threadDelegationOff(); }

#if defined(HAS_FLOAT32)
template <>
bool BlasHelper::hasGEMV<float>() {
  if (delegationOff()) return false;

#if __EXTERNAL_BLAS__ || HAVE_OPENBLAS
  return true;
#else
  return _hasSgemv;
#endif
}
#endif

#if defined(HAS_DOUBLE)
template <>
bool BlasHelper::hasGEMV<double>() {
  if (delegationOff()) return false;

#if __EXTERNAL_BLAS__ || HAVE_OPENBLAS
  return true;
#else
  return _hasDgemv;
#endif
}
#endif

#if defined(HAS_FLOAT16)
template <>
bool BlasHelper::hasGEMV<float16>() {
  return false;
}
#endif

#if defined(HAS_BFLOAT16)
template <>
bool BlasHelper::hasGEMV<bfloat16>() {
  return false;
}
#endif

#if defined(HAS_BOOL)
template <>
bool BlasHelper::hasGEMV<bool>() {
  return false;
}
#endif

#if defined(HAS_INT32)
template <>
bool BlasHelper::hasGEMV<int>() {
  return false;
}
#endif

#if defined(HAS_INT8)
template <>
bool BlasHelper::hasGEMV<int8_t>() {
  return false;
}
#endif

#if defined(HAS_UINT8)
template <>
bool BlasHelper::hasGEMV<uint8_t>() {
  return false;
}
#endif

#if defined(HAS_INT16)
template <>
bool BlasHelper::hasGEMV<int16_t>() {
  return false;
}
#endif

#if defined(HAS_LONG)
template <>
bool BlasHelper::hasGEMV<LongType>() {
  return false;
}
#endif

bool BlasHelper::hasGEMV(const DataType dtype) {
#if defined(HAS_FLOAT32)
  if (dtype == FLOAT32) {
    if (delegationOff()) return false;

#if __EXTERNAL_BLAS__ || HAVE_OPENBLAS
    return true;
#else
    return _hasSgemv;
#endif
  }
#endif
#if defined(HAS_DOUBLE)
  if (dtype == DOUBLE) {
    if (delegationOff()) return false;

#if __EXTERNAL_BLAS__ || HAVE_OPENBLAS
    return true;
#else
    return _hasDgemv;
#endif
  }
#endif
  return false;
}

#if defined(HAS_FLOAT32)
template <>
bool BlasHelper::hasGEMM<float>() {
  if (delegationOff()) return false;

#if __EXTERNAL_BLAS__ || HAVE_OPENBLAS
  return true;
#else
  return _hasSgemm;
#endif
}
#endif

#if defined(HAS_DOUBLE)
template <>
bool BlasHelper::hasGEMM<double>() {
  if (delegationOff()) return false;

#if __EXTERNAL_BLAS__ || HAVE_OPENBLAS
  return true;
#else
  return _hasDgemm;
#endif
}
#endif

#if defined(HAS_FLOAT16)
template <>
bool BlasHelper::hasGEMM<float16>() {
  if (delegationOff()) return false;
  // MKL supports float16 GEMM via cblas_gemm_f16f16f32
#if MKL_AVAILABLE
  return true;
#else
  return false;
#endif
}
#endif

#if defined(HAS_BFLOAT16)
template <>
bool BlasHelper::hasGEMM<bfloat16>() {
  if (delegationOff()) return false;
  // MKL supports bfloat16 GEMM via cblas_gemm_bf16bf16f32
  return _hasBf16gemm;
}
#endif

#if defined(HAS_INT32)
template <>
bool BlasHelper::hasGEMM<int>() {
  return false;
}
#endif

#if defined(HAS_UINT8)
template <>
bool BlasHelper::hasGEMM<uint8_t>() {
  return false;
}
#endif

#if defined(HAS_INT8)
template <>
bool BlasHelper::hasGEMM<int8_t>() {
  return false;
}
#endif

#if defined(HAS_INT16)
template <>
bool BlasHelper::hasGEMM<int16_t>() {
  return false;
}
#endif

#if defined(HAS_BOOL)
template <>
bool BlasHelper::hasGEMM<bool>() {
  return false;
}
#endif

#if defined(HAS_LONG)
template <>
bool BlasHelper::hasGEMM<LongType>() {
  return false;
}
#endif

bool BlasHelper::hasGEMM(const DataType dtype) {
#if defined(HAS_FLOAT32)
  if (dtype == FLOAT32) {
    if (delegationOff()) return false;

#if __EXTERNAL_BLAS__ || HAVE_OPENBLAS
    return true;
#else
    return _hasSgemm;
#endif
  }
#endif
#if defined(HAS_DOUBLE)
  if (dtype == DOUBLE) {
    if (delegationOff()) return false;

#if __EXTERNAL_BLAS__ || HAVE_OPENBLAS
    return true;
#else
    return _hasDgemm;
#endif
  }
#endif
#if defined(HAS_FLOAT16)
  if (dtype == HALF) {
    if (delegationOff()) return false;
#if MKL_AVAILABLE
    return true;
#else
    return false;
#endif
  }
#endif
#if defined(HAS_BFLOAT16)
  if (dtype == BFLOAT16) {
    if (delegationOff()) return false;
    return _hasBf16gemm;
  }
#endif
  return false;
}

#if defined(HAS_FLOAT32)
template <>
bool BlasHelper::hasBatchedGEMM<float>() {
  if (delegationOff()) return false;

  // Note: cblas_sgemm_batch may not be available in all OpenBLAS builds
  // Only enable for __EXTERNAL_BLAS__ which is typically MKL
#if __EXTERNAL_BLAS__
  return true;
#elif HAVE_OPENBLAS
  // OpenBLAS batched GEMM can crash with invalid function pointers
  // Use the fallback path which is reliable
  return false;
#else
  return _hasSgemmBatch;
#endif
}
#endif

#if defined(HAS_DOUBLE)
template <>
bool BlasHelper::hasBatchedGEMM<double>() {
  if (delegationOff()) return false;

  // Note: cblas_dgemm_batch may not be available in all OpenBLAS builds
  // Only enable for __EXTERNAL_BLAS__ which is typically MKL
#if __EXTERNAL_BLAS__
  return true;
#elif HAVE_OPENBLAS
  // OpenBLAS batched GEMM can crash with invalid function pointers
  // Use the fallback path which is reliable
  return false;
#else
  return _hasDgemmBatch;
#endif
}
#endif

#if defined(HAS_FLOAT16)
template <>
bool BlasHelper::hasBatchedGEMM<float16>() {
  if (delegationOff()) return false;
  // MKL supports batched float16 GEMM via cblas_gemm_bf16bf16f32_batch
#if MKL_AVAILABLE
  return true;
#else
  return false;
#endif
}
#endif

#if defined(HAS_BFLOAT16)
template <>
bool BlasHelper::hasBatchedGEMM<bfloat16>() {
  if (delegationOff()) return false;
  // MKL supports batched bfloat16 GEMM
  return _hasBf16gemmBatch;
}
#endif

#if defined(HAS_LONG)
template <>
bool BlasHelper::hasBatchedGEMM<LongType>() {
  return false;
}
#endif

#if defined(HAS_INT32)
template <>
bool BlasHelper::hasBatchedGEMM<int>() {
  return false;
}
#endif

#if defined(HAS_INT8)
template <>
bool BlasHelper::hasBatchedGEMM<int8_t>() {
  return false;
}
#endif

#if defined(HAS_UINT8)
template <>
bool BlasHelper::hasBatchedGEMM<uint8_t>() {
  return false;
}
#endif

#if defined(HAS_INT16)
template <>
bool BlasHelper::hasBatchedGEMM<int16_t>() {
  return false;
}
#endif

#if defined(HAS_BOOL)
template <>
bool BlasHelper::hasBatchedGEMM<bool>() {
  return false;
}
#endif

#if defined(HAS_FLOAT32)
CblasSgemv BlasHelper::sgemv() {
#if __EXTERNAL_BLAS__ || HAVE_OPENBLAS
  return (CblasSgemv)&cblas_sgemv;
#else
  return this->cblasSgemv;
#endif
}

// GEMM accessors hand out the zero-seeded guards, which forward everything but K == 1 outer products.
CblasSgemm BlasHelper::sgemm() {
#if __EXTERNAL_BLAS__ || HAVE_OPENBLAS
  return &zeroSeededSgemm;
#else
  return this->cblasSgemm != nullptr ? &zeroSeededSgemm : nullptr;
#endif
}

CblasSgemmBatch BlasHelper::sgemmBatched() {
#if __EXTERNAL_BLAS__
  return &zeroSeededSgemmBatch;
#elif HAVE_OPENBLAS
  // OpenBLAS does not reliably provide cblas_sgemm_batch.
  // hasBatchedGEMM<float>() already returns false for OpenBLAS,
  // so callers should never reach here. Return nullptr as a safeguard.
  return nullptr;
#else
  return this->cblasSgemmBatch != nullptr ? &zeroSeededSgemmBatch : nullptr;
#endif
}
#endif

#if defined(HAS_DOUBLE)
CblasDgemv BlasHelper::dgemv() {
#if __EXTERNAL_BLAS__ || HAVE_OPENBLAS
  return (CblasDgemv)&cblas_dgemv;
#else
  return this->cblasDgemv;
#endif
}

CblasDgemm BlasHelper::dgemm() {
#if __EXTERNAL_BLAS__ || HAVE_OPENBLAS
  return &zeroSeededDgemm;
#else
  return this->cblasDgemm != nullptr ? &zeroSeededDgemm : nullptr;
#endif
}

CblasDgemmBatch BlasHelper::dgemmBatched() {
#if __EXTERNAL_BLAS__
  return &zeroSeededDgemmBatch;
#elif HAVE_OPENBLAS
  // OpenBLAS does not reliably provide cblas_dgemm_batch.
  // hasBatchedGEMM<double>() already returns false for OpenBLAS,
  // so callers should never reach here. Return nullptr as a safeguard.
  return nullptr;
#else
  return this->cblasDgemmBatch != nullptr ? &zeroSeededDgemmBatch : nullptr;
#endif
}
#endif

// BLAS call serialization implementation

std::unique_lock<std::mutex> BlasHelper::lockBlas() const {
  if (_serializeBlasCalls.load()) {
    return std::unique_lock<std::mutex>(_blasMutex);
  }
  // Return an unlocked lock if serialization is disabled
  return std::unique_lock<std::mutex>(_blasMutex, std::defer_lock);
}

bool BlasHelper::isSerializeBlasCalls() const {
  return _serializeBlasCalls.load();
}

void BlasHelper::setSerializeBlasCalls(bool serialize) {
  _serializeBlasCalls.store(serialize);
}

int BlasHelper::getOpenblasThreads() const {
  return _openblasThreads.load();
}

static int blasPhysicalCores_() {
  static const int cores = []() -> int {
#if defined(__linux__)
    std::set<int> presentCpus;
    {
      std::ifstream presentFile("/sys/devices/system/cpu/present");
      std::string line;
      if (presentFile.is_open() && std::getline(presentFile, line)) {
        size_t pos = 0;
        while (pos < line.size()) {
          while (pos < line.size() && (line[pos] == ',' || line[pos] == ' ' || line[pos] == '\n' || line[pos] == '\r'))
            ++pos;
          if (pos >= line.size()) break;
          size_t end = line.find(',', pos);
          std::string tok = line.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
          size_t dash = tok.find('-');
          try {
            if (dash == std::string::npos) {
              presentCpus.insert(std::stoi(tok));
            } else {
              int lo = std::stoi(tok.substr(0, dash));
              int hi = std::stoi(tok.substr(dash + 1));
              for (int c = lo; c <= hi; ++c) presentCpus.insert(c);
            }
          } catch (...) {
          }
          if (end == std::string::npos) break;
          pos = end + 1;
        }
      }
    }
    if (presentCpus.empty()) {
      const unsigned hc = std::thread::hardware_concurrency();
      const int maxCpu = std::max(32, static_cast<int>(hc) * 2);
      for (int cpu = 0; cpu < maxCpu; ++cpu) presentCpus.insert(cpu);
    }
    std::set<std::pair<int, int>> uniqueCores;
    for (int cpu : presentCpus) {
      std::ifstream pkgFile("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id");
      std::ifstream coreFile("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id");
      if (!pkgFile.is_open() || !coreFile.is_open()) continue;
      int pkg = 0, core = 0;
      if ((pkgFile >> pkg) && (coreFile >> core)) {
        uniqueCores.insert({pkg, core});
      }
    }
    if (!uniqueCores.empty()) return static_cast<int>(uniqueCores.size());
#endif
    const unsigned hc = std::thread::hardware_concurrency();
    return hc > 0 ? static_cast<int>(hc) : 1;
  }();
  return cores;
}

static int clampBlasThreadsToPhysicalCores_(int requested) {
  if (requested <= 0) return requested;
  const char* allowSmt = std::getenv("SD_ALLOW_SMT_BLAS");
  if (allowSmt != nullptr && std::string(allowSmt) == "1") return requested;
  return std::min(requested, blasPhysicalCores_());
}

void BlasHelper::setOpenblasThreads(int threads) {
  const int effective = clampBlasThreadsToPhysicalCores_(threads);
  _openblasThreads.store(effective);
  if (effective > 0) {
#if defined(HAVE_MKL)
    mkl_set_num_threads(effective);
    sd_debug("MKL threads set to %d (requested %d)\n", effective, threads);
#elif HAVE_OPENBLAS && !defined(SD_CUDA)
    openblas_set_num_threads(effective);
    sd_debug("OpenBLAS threads set to %d (requested %d)\n", effective, threads);
#endif
  }
}

void BlasHelper::initializeBlasThreading() {
  // Check SD_BLAS_SERIALIZE environment variable
  // Default is true (serialization enabled) for OpenBLAS safety
  const char* serializeEnv = std::getenv("SD_BLAS_SERIALIZE");
  if (serializeEnv != nullptr) {
    std::string val(serializeEnv);
    if (val == "0" || val == "false" || val == "FALSE" || val == "no" || val == "NO") {
      _serializeBlasCalls.store(false);
      sd_debug("BLAS call serialization DISABLED via SD_BLAS_SERIALIZE=%s\n", serializeEnv);
    } else {
      _serializeBlasCalls.store(true);
      sd_debug("BLAS call serialization ENABLED via SD_BLAS_SERIALIZE=%s\n", serializeEnv);
    }
  } else {
    // Default: enable serialization for OpenBLAS safety
    _serializeBlasCalls.store(true);
    sd_debug("BLAS call serialization ENABLED by default (set SD_BLAS_SERIALIZE=0 to disable)\n", "");
  }

  // Check SD_OPENBLAS_THREADS environment variable for BLAS thread count.
  // Cap to physical cores (unless SD_ALLOW_SMT_BLAS=1): AVX2/FMA GEMM saturates execution ports
  // at 1 thread per physical core; spawning 2x SMT threads causes L1/L2 thrashing during SGEMM and
  // leaves libiomp5 spin-wait hyperthreads stealing cycles from subsequent kernels.
  const char* threadsEnv = std::getenv("SD_OPENBLAS_THREADS");
  if (threadsEnv != nullptr) {
    try {
      int threads = std::stoi(std::string(threadsEnv));
      if (threads > 0) {
        gExplicitBlasThreadsEnv_.store(true, std::memory_order_relaxed);
        setOpenblasThreads(threads);
      }
    } catch (...) {
      // Invalid value, ignore
    }
  }

  // Also check OPENBLAS_NUM_THREADS / MKL_NUM_THREADS if SD_OPENBLAS_THREADS not set
  if (_openblasThreads.load() == 0) {
    const char* openblasEnv = std::getenv("OPENBLAS_NUM_THREADS");
    if (openblasEnv == nullptr) openblasEnv = std::getenv("MKL_NUM_THREADS");
    if (openblasEnv != nullptr) {
      try {
        int threads = std::stoi(std::string(openblasEnv));
        if (threads > 0) {
          gExplicitBlasThreadsEnv_.store(true, std::memory_order_relaxed);
          setOpenblasThreads(threads);
        }
      } catch (...) {
        // Invalid value, ignore
      }
    }
  }

  if (_openblasThreads.load() == 0) {
    // No explicit override: respect Environment::maxMasterThreads() and cap to physical cores
    // instead of SMT logical count so OpenBLAS/MKL never oversubscribe libnd4j's thread budget.
    const int envMax = sd::Environment::getInstance().maxMasterThreads();
#if defined(HAVE_MKL)
    const int desired = envMax > 0 ? std::min(envMax, mkl_get_max_threads()) : mkl_get_max_threads();
    gLastSyncedBlasThreads_.store(desired, std::memory_order_relaxed);
    setOpenblasThreads(desired);
#elif HAVE_OPENBLAS && !defined(SD_CUDA)
    const int desired = envMax > 0 ? std::min(envMax, openblas_get_num_threads()) : openblas_get_num_threads();
    gLastSyncedBlasThreads_.store(desired, std::memory_order_relaxed);
    setOpenblasThreads(desired);
#endif
  }
}

// destructor
BlasHelper::~BlasHelper() noexcept {}
}  // namespace sd