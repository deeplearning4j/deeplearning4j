/* SPDX-License-Identifier: Apache-2.0 */
// Single-source HIP build shim: maps <cublas_v2.h> to <hipblas/hipblas.h>.
// Placed on the include path ONLY when SD_HIP=ON.
#pragma once
#ifndef HIPBLAS_V2
#define HIPBLAS_V2
#endif
#include <gpu/HipRuntimeCompat.h>
#include <hipblas/hipblas.h>

using cublasHandle_t      = hipblasHandle_t;
using cublasStatus_t      = hipblasStatus_t;
using cublasOperation_t   = hipblasOperation_t;
using cublasGemmAlgo_t    = hipblasGemmAlgo_t;
using cublasPointerMode_t = hipblasPointerMode_t;
using cublasComputeType_t = hipblasComputeType_t;
using cudaDataType_t      = hipDataType;
using cudaDataType        = hipDataType;

inline constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS           = HIPBLAS_STATUS_SUCCESS;
inline constexpr cublasStatus_t CUBLAS_STATUS_NOT_SUPPORTED     = HIPBLAS_STATUS_NOT_SUPPORTED;
inline constexpr cublasOperation_t CUBLAS_OP_N                  = HIPBLAS_OP_N;
inline constexpr cublasOperation_t CUBLAS_OP_T                  = HIPBLAS_OP_T;
inline constexpr cublasOperation_t CUBLAS_OP_C                  = HIPBLAS_OP_C;
inline constexpr cublasGemmAlgo_t CUBLAS_GEMM_DEFAULT           = HIPBLAS_GEMM_DEFAULT;
inline constexpr cublasGemmAlgo_t CUBLAS_GEMM_DEFAULT_TENSOR_OP = HIPBLAS_GEMM_DEFAULT;
inline constexpr cublasPointerMode_t CUBLAS_POINTER_MODE_HOST   = HIPBLAS_POINTER_MODE_HOST;
inline constexpr cublasPointerMode_t CUBLAS_POINTER_MODE_DEVICE = HIPBLAS_POINTER_MODE_DEVICE;

inline constexpr cudaDataType_t CUDA_R_16F  = HIP_R_16F;
inline constexpr cudaDataType_t CUDA_R_16BF = HIP_R_16BF;
inline constexpr cudaDataType_t CUDA_R_32F  = HIP_R_32F;
inline constexpr cudaDataType_t CUDA_R_64F  = HIP_R_64F;
inline constexpr cudaDataType_t CUDA_R_8I   = HIP_R_8I;
inline constexpr cudaDataType_t CUDA_R_32I  = HIP_R_32I;

inline constexpr cublasComputeType_t CUBLAS_COMPUTE_32F          = HIPBLAS_COMPUTE_32F;
inline constexpr cublasComputeType_t CUBLAS_COMPUTE_32F_FAST_16F = HIPBLAS_COMPUTE_32F_FAST_16F;
inline constexpr cublasComputeType_t CUBLAS_COMPUTE_16F          = HIPBLAS_COMPUTE_16F;
inline constexpr cublasComputeType_t CUBLAS_COMPUTE_64F          = HIPBLAS_COMPUTE_64F;
inline constexpr cublasComputeType_t CUBLAS_COMPUTE_32I          = HIPBLAS_COMPUTE_32I;

using cublasMath_t = int;
inline constexpr cublasMath_t CUBLAS_DEFAULT_MATH                         = 0;
inline constexpr cublasMath_t CUBLAS_TENSOR_OP_MATH                       = 1;
inline constexpr cublasMath_t CUBLAS_PEDANTIC_MATH                        = 2;
inline constexpr cublasMath_t CUBLAS_TF32_TENSOR_OP_MATH                  = 3;
inline constexpr cublasMath_t CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION = 16;

using cublasAtomicsMode_t = hipblasAtomicsMode_t;
inline constexpr cublasAtomicsMode_t CUBLAS_ATOMICS_NOT_ALLOWED = HIPBLAS_ATOMICS_NOT_ALLOWED;
inline constexpr cublasAtomicsMode_t CUBLAS_ATOMICS_ALLOWED     = HIPBLAS_ATOMICS_ALLOWED;

inline cublasStatus_t cublasCreate(cublasHandle_t* h) { return hipblasCreate(h); }
inline cublasStatus_t cublasCreate_v2(cublasHandle_t* h) { return hipblasCreate(h); }
inline cublasStatus_t cublasDestroy(cublasHandle_t h) { return hipblasDestroy(h); }
inline cublasStatus_t cublasDestroy_v2(cublasHandle_t h) { return hipblasDestroy(h); }
inline cublasStatus_t cublasSetStream(cublasHandle_t h, cudaStream_t s) { return hipblasSetStream(h, s); }
inline cublasStatus_t cublasSetStream_v2(cublasHandle_t h, cudaStream_t s) { return hipblasSetStream(h, s); }
inline cublasStatus_t cublasSetPointerMode(cublasHandle_t h, cublasPointerMode_t m) {
    return hipblasSetPointerMode(h, m);
}
inline cublasStatus_t cublasSetAtomicsMode(cublasHandle_t h, cublasAtomicsMode_t m) {
    return hipblasSetAtomicsMode(h, m);
}
inline cublasStatus_t cublasSetMathMode(cublasHandle_t, cublasMath_t) {
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) {
    // hipBLAS manages workspace internally; cuBLAS workspace hint is a benign no-op.
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGetVersion(cublasHandle_t, int* version) {
    if (version != nullptr) {
#if defined(HIPBLAS_VERSION_MAJOR) && defined(HIPBLAS_VERSION_MINOR) && defined(HIPBLAS_VERSION_PATCH)
        *version = HIPBLAS_VERSION_MAJOR * 10000 + HIPBLAS_VERSION_MINOR * 100 + HIPBLAS_VERSION_PATCH;
#else
        *version = 0;
#endif
    }
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSgemm(cublasHandle_t h, cublasOperation_t transa, cublasOperation_t transb,
                                  int m, int n, int k, const float* alpha, const float* A, int lda,
                                  const float* B, int ldb, const float* beta, float* C, int ldc) {
    return hipblasSgemm(h, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
inline cublasStatus_t cublasDgemm(cublasHandle_t h, cublasOperation_t transa, cublasOperation_t transb,
                                  int m, int n, int k, const double* alpha, const double* A, int lda,
                                  const double* B, int ldb, const double* beta, double* C, int ldc) {
    return hipblasDgemm(h, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
inline cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t transa, cublasOperation_t transb,
                                   int m, int n, int k, const void* alpha,
                                   const void* A, cudaDataType_t Atype, int lda,
                                   const void* B, cudaDataType_t Btype, int ldb,
                                   const void* beta,
                                   void* C, cudaDataType_t Ctype, int ldc,
                                   cublasComputeType_t computeType, cublasGemmAlgo_t algo) {
    return hipblasGemmEx(h, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb,
                         beta, C, Ctype, ldc, computeType, algo);
}
inline cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t h, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const void* alpha,
    const void* A, cudaDataType_t Atype, int lda, long long strideA,
    const void* B, cudaDataType_t Btype, int ldb, long long strideB,
    const void* beta,
    void* C, cudaDataType_t Ctype, int ldc, long long strideC,
    int batchCount, cublasComputeType_t computeType, cublasGemmAlgo_t algo) {
    return hipblasGemmStridedBatchedEx(h, transa, transb, m, n, k, alpha,
                                       A, Atype, lda, strideA, B, Btype, ldb, strideB,
                                       beta, C, Ctype, ldc, strideC, batchCount, computeType, algo);
}
