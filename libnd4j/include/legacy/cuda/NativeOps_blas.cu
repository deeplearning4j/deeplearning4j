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

#include <legacy/NativeOpsCudaBlas.h>

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#if !defined(HAVE_ZLUDA)
#include <cusolverDn.h>
#endif

namespace {

inline cublasStatus_t bindCublasStream(sd::Pointer handle, sd::Pointer stream, cublasHandle_t* outHandle) {
  auto h = reinterpret_cast<cublasHandle_t>(handle);
  auto s = reinterpret_cast<cudaStream_t>(stream);
  *outHandle = h;
  return cublasSetStream_v2(h, s);
}

#if defined(HAVE_ZLUDA)
constexpr int kCusolverStatusNotSupported = 9;
#endif

}  // namespace

// ========================
// CUDA Runtime Probes
// ========================

int cudaGetDeviceCountRaw(int* count) {
  return static_cast<int>(cudaGetDeviceCount(count));
}

const char* cudaGetErrorStringRaw(int errorCode) {
  return cudaGetErrorString(static_cast<cudaError_t>(errorCode));
}

// ========================
// cuBLAS Level 1
// ========================

int cudaBlasSdot(sd::Pointer handle, sd::Pointer stream, int n,
                 const float* x, int incx, const float* y, int incy, float* result) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasSdot_v2(h, n, x, incx, y, incy, result));
}

int cudaBlasDdot(sd::Pointer handle, sd::Pointer stream, int n,
                 const double* x, int incx, const double* y, int incy, double* result) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasDdot_v2(h, n, x, incx, y, incy, result));
}

int cudaBlasSnrm2(sd::Pointer handle, sd::Pointer stream, int n,
                  const float* x, int incx, float* result) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasSnrm2_v2(h, n, x, incx, result));
}

int cudaBlasDnrm2(sd::Pointer handle, sd::Pointer stream, int n,
                  const double* x, int incx, double* result) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasDnrm2_v2(h, n, x, incx, result));
}

int cudaBlasIsamax(sd::Pointer handle, sd::Pointer stream, int n,
                   const float* x, int incx, int* result) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasIsamax_v2(h, n, x, incx, result));
}

int cudaBlasIdamax(sd::Pointer handle, sd::Pointer stream, int n,
                   const double* x, int incx, int* result) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasIdamax_v2(h, n, x, incx, result));
}

int cudaBlasSswap(sd::Pointer handle, sd::Pointer stream, int n,
                  float* x, int incx, float* y, int incy) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasSswap_v2(h, n, x, incx, y, incy));
}

int cudaBlasDswap(sd::Pointer handle, sd::Pointer stream, int n,
                  double* x, int incx, double* y, int incy) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasDswap_v2(h, n, x, incx, y, incy));
}

int cudaBlasScopy(sd::Pointer handle, sd::Pointer stream, int n,
                  const float* x, int incx, float* y, int incy) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasScopy_v2(h, n, x, incx, y, incy));
}

int cudaBlasDcopy(sd::Pointer handle, sd::Pointer stream, int n,
                  const double* x, int incx, double* y, int incy) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasDcopy_v2(h, n, x, incx, y, incy));
}

int cudaBlasSscal(sd::Pointer handle, sd::Pointer stream, int n,
                  float alpha, float* x, int incx) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasSscal_v2(h, n, &alpha, x, incx));
}

int cudaBlasDscal(sd::Pointer handle, sd::Pointer stream, int n,
                  double alpha, double* x, int incx) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasDscal_v2(h, n, &alpha, x, incx));
}

// ========================
// cuBLAS Level 2
// ========================

int cudaBlasSgemv(sd::Pointer handle, sd::Pointer stream, int trans, int m, int n,
                  float alpha, const float* A, int lda,
                  const float* x, int incx, float beta, float* y, int incy) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(
      cublasSgemv_v2(h, static_cast<cublasOperation_t>(trans), m, n, &alpha, A, lda, x, incx, &beta, y, incy));
}

int cudaBlasDgemv(sd::Pointer handle, sd::Pointer stream, int trans, int m, int n,
                  double alpha, const double* A, int lda,
                  const double* x, int incx, double beta, double* y, int incy) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(
      cublasDgemv_v2(h, static_cast<cublasOperation_t>(trans), m, n, &alpha, A, lda, x, incx, &beta, y, incy));
}

// ========================
// cuBLAS Level 3
// ========================

int cudaBlasHgemm(sd::Pointer handle, sd::Pointer stream, int transA, int transB,
                  int m, int n, int k, float alpha,
                  sd::Pointer A, int lda, sd::Pointer B, int ldb,
                  float beta, sd::Pointer C, int ldc) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasGemmEx(h, static_cast<cublasOperation_t>(transA),
                                       static_cast<cublasOperation_t>(transB), m, n, k,
                                       &alpha, A, CUDA_R_16F, lda, B, CUDA_R_16F, ldb,
                                       &beta, C, CUDA_R_16F, ldc,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

int cudaBlasSgemm(sd::Pointer handle, sd::Pointer stream, int transA, int transB,
                  int m, int n, int k, float alpha,
                  const float* A, int lda, const float* B, int ldb,
                  float beta, float* C, int ldc) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasSgemm_v2(h, static_cast<cublasOperation_t>(transA),
                                         static_cast<cublasOperation_t>(transB), m, n, k,
                                         &alpha, A, lda, B, ldb, &beta, C, ldc));
}

int cudaBlasDgemm(sd::Pointer handle, sd::Pointer stream, int transA, int transB,
                  int m, int n, int k, double alpha,
                  const double* A, int lda, const double* B, int ldb,
                  double beta, double* C, int ldc) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasDgemm_v2(h, static_cast<cublasOperation_t>(transA),
                                         static_cast<cublasOperation_t>(transB), m, n, k,
                                         &alpha, A, lda, B, ldb, &beta, C, ldc));
}

int cudaBlasSsymm(sd::Pointer handle, sd::Pointer stream, int side, int uplo,
                  int m, int n, float alpha,
                  const float* A, int lda, const float* B, int ldb,
                  float beta, float* C, int ldc) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasSsymm_v2(h, static_cast<cublasSideMode_t>(side),
                                         static_cast<cublasFillMode_t>(uplo), m, n,
                                         &alpha, A, lda, B, ldb, &beta, C, ldc));
}

int cudaBlasDsymm(sd::Pointer handle, sd::Pointer stream, int side, int uplo,
                  int m, int n, double alpha,
                  const double* A, int lda, const double* B, int ldb,
                  double beta, double* C, int ldc) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasDsymm_v2(h, static_cast<cublasSideMode_t>(side),
                                         static_cast<cublasFillMode_t>(uplo), m, n,
                                         &alpha, A, lda, B, ldb, &beta, C, ldc));
}

int cudaBlasSsyrk(sd::Pointer handle, sd::Pointer stream, int uplo, int trans,
                  int n, int k, float alpha,
                  const float* A, int lda, float beta, float* C, int ldc) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasSsyrk_v2(h, static_cast<cublasFillMode_t>(uplo),
                                         static_cast<cublasOperation_t>(trans), n, k,
                                         &alpha, A, lda, &beta, C, ldc));
}

int cudaBlasDsyrk(sd::Pointer handle, sd::Pointer stream, int uplo, int trans,
                  int n, int k, double alpha,
                  const double* A, int lda, double beta, double* C, int ldc) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasDsyrk_v2(h, static_cast<cublasFillMode_t>(uplo),
                                         static_cast<cublasOperation_t>(trans), n, k,
                                         &alpha, A, lda, &beta, C, ldc));
}

int cudaBlasDsyr2k(sd::Pointer handle, sd::Pointer stream, int uplo, int trans,
                   int n, int k, double alpha,
                   const double* A, int lda, const double* B, int ldb,
                   double beta, double* C, int ldc) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasDsyr2k_v2(h, static_cast<cublasFillMode_t>(uplo),
                                          static_cast<cublasOperation_t>(trans), n, k,
                                          &alpha, A, lda, B, ldb, &beta, C, ldc));
}

int cudaBlasDtrmm(sd::Pointer handle, sd::Pointer stream, int side, int uplo,
                  int transA, int diag, int m, int n, double alpha,
                  const double* A, int lda, const double* B, int ldb,
                  double* C, int ldc) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasDtrmm_v2(h, static_cast<cublasSideMode_t>(side),
                                         static_cast<cublasFillMode_t>(uplo),
                                         static_cast<cublasOperation_t>(transA),
                                         static_cast<cublasDiagType_t>(diag), m, n,
                                         &alpha, A, lda, B, ldb, C, ldc));
}

int cudaBlasStrsm(sd::Pointer handle, sd::Pointer stream, int side, int uplo,
                  int transA, int diag, int m, int n, float alpha,
                  const float* A, int lda, float* B, int ldb) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasStrsm_v2(h, static_cast<cublasSideMode_t>(side),
                                         static_cast<cublasFillMode_t>(uplo),
                                         static_cast<cublasOperation_t>(transA),
                                         static_cast<cublasDiagType_t>(diag), m, n,
                                         &alpha, A, lda, B, ldb));
}

int cudaBlasDtrsm(sd::Pointer handle, sd::Pointer stream, int side, int uplo,
                  int transA, int diag, int m, int n, double alpha,
                  const double* A, int lda, double* B, int ldb) {
  cublasHandle_t h = nullptr;
  cublasStatus_t st = bindCublasStream(handle, stream, &h);
  if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
  return static_cast<int>(cublasDtrsm_v2(h, static_cast<cublasSideMode_t>(side),
                                         static_cast<cublasFillMode_t>(uplo),
                                         static_cast<cublasOperation_t>(transA),
                                         static_cast<cublasDiagType_t>(diag), m, n,
                                         &alpha, A, lda, B, ldb));
}

// ========================
// cuSOLVER Dense LAPACK
// ========================

int cudaSolverSetStream(sd::Pointer handle, sd::Pointer stream) {
#if defined(HAVE_ZLUDA)
  (void)handle;
  (void)stream;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnSetStream(reinterpret_cast<cusolverDnHandle_t>(handle),
                          reinterpret_cast<cudaStream_t>(stream)));
#endif
}

int cudaSolverSgetrfBufferSize(sd::Pointer handle, int m, int n, float* A, int lda, int* lwork) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)m; (void)n; (void)A; (void)lda; (void)lwork;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnSgetrf_bufferSize(reinterpret_cast<cusolverDnHandle_t>(handle), m, n, A, lda, lwork));
#endif
}

int cudaSolverSgetrf(sd::Pointer handle, int m, int n, float* A, int lda,
                     float* workspace, int* devIpiv, int* devInfo) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)m; (void)n; (void)A; (void)lda; (void)workspace; (void)devIpiv; (void)devInfo;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnSgetrf(reinterpret_cast<cusolverDnHandle_t>(handle), m, n, A, lda, workspace, devIpiv, devInfo));
#endif
}

int cudaSolverDgetrfBufferSize(sd::Pointer handle, int m, int n, double* A, int lda, int* lwork) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)m; (void)n; (void)A; (void)lda; (void)lwork;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnDgetrf_bufferSize(reinterpret_cast<cusolverDnHandle_t>(handle), m, n, A, lda, lwork));
#endif
}

int cudaSolverDgetrf(sd::Pointer handle, int m, int n, double* A, int lda,
                     double* workspace, int* devIpiv, int* devInfo) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)m; (void)n; (void)A; (void)lda; (void)workspace; (void)devIpiv; (void)devInfo;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnDgetrf(reinterpret_cast<cusolverDnHandle_t>(handle), m, n, A, lda, workspace, devIpiv, devInfo));
#endif
}

int cudaSolverSgeqrfBufferSize(sd::Pointer handle, int m, int n, float* A, int lda, int* lwork) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)m; (void)n; (void)A; (void)lda; (void)lwork;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnSgeqrf_bufferSize(reinterpret_cast<cusolverDnHandle_t>(handle), m, n, A, lda, lwork));
#endif
}

int cudaSolverSgeqrf(sd::Pointer handle, int m, int n, float* A, int lda,
                     float* tau, float* workspace, int lwork, int* devInfo) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)m; (void)n; (void)A; (void)lda; (void)tau; (void)workspace; (void)lwork; (void)devInfo;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnSgeqrf(reinterpret_cast<cusolverDnHandle_t>(handle), m, n, A, lda, tau, workspace, lwork, devInfo));
#endif
}

int cudaSolverDgeqrfBufferSize(sd::Pointer handle, int m, int n, double* A, int lda, int* lwork) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)m; (void)n; (void)A; (void)lda; (void)lwork;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnDgeqrf_bufferSize(reinterpret_cast<cusolverDnHandle_t>(handle), m, n, A, lda, lwork));
#endif
}

int cudaSolverDgeqrf(sd::Pointer handle, int m, int n, double* A, int lda,
                     double* tau, double* workspace, int lwork, int* devInfo) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)m; (void)n; (void)A; (void)lda; (void)tau; (void)workspace; (void)lwork; (void)devInfo;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnDgeqrf(reinterpret_cast<cusolverDnHandle_t>(handle), m, n, A, lda, tau, workspace, lwork, devInfo));
#endif
}

int cudaSolverSorgqrBufferSize(sd::Pointer handle, int m, int n, int k,
                               const float* A, int lda, const float* tau, int* lwork) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)m; (void)n; (void)k; (void)A; (void)lda; (void)tau; (void)lwork;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnSorgqr_bufferSize(reinterpret_cast<cusolverDnHandle_t>(handle), m, n, k, A, lda, tau, lwork));
#endif
}

int cudaSolverSorgqr(sd::Pointer handle, int m, int n, int k,
                     float* A, int lda, const float* tau, float* workspace, int lwork, int* devInfo) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)m; (void)n; (void)k; (void)A; (void)lda; (void)tau; (void)workspace; (void)lwork; (void)devInfo;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnSorgqr(reinterpret_cast<cusolverDnHandle_t>(handle), m, n, k, A, lda, tau, workspace, lwork, devInfo));
#endif
}

int cudaSolverDorgqrBufferSize(sd::Pointer handle, int m, int n, int k,
                               const double* A, int lda, const double* tau, int* lwork) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)m; (void)n; (void)k; (void)A; (void)lda; (void)tau; (void)lwork;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnDorgqr_bufferSize(reinterpret_cast<cusolverDnHandle_t>(handle), m, n, k, A, lda, tau, lwork));
#endif
}

int cudaSolverDorgqr(sd::Pointer handle, int m, int n, int k,
                     double* A, int lda, const double* tau, double* workspace, int lwork, int* devInfo) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)m; (void)n; (void)k; (void)A; (void)lda; (void)tau; (void)workspace; (void)lwork; (void)devInfo;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnDorgqr(reinterpret_cast<cusolverDnHandle_t>(handle), m, n, k, A, lda, tau, workspace, lwork, devInfo));
#endif
}

int cudaSolverSpotrfBufferSize(sd::Pointer handle, int uplo, int n, float* A, int lda, int* lwork) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)uplo; (void)n; (void)A; (void)lda; (void)lwork;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnSpotrf_bufferSize(reinterpret_cast<cusolverDnHandle_t>(handle),
                                  static_cast<cublasFillMode_t>(uplo), n, A, lda, lwork));
#endif
}

int cudaSolverSpotrf(sd::Pointer handle, int uplo, int n, float* A, int lda,
                     float* workspace, int lwork, int* devInfo) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)uplo; (void)n; (void)A; (void)lda; (void)workspace; (void)lwork; (void)devInfo;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnSpotrf(reinterpret_cast<cusolverDnHandle_t>(handle),
                       static_cast<cublasFillMode_t>(uplo), n, A, lda, workspace, lwork, devInfo));
#endif
}

int cudaSolverDpotrfBufferSize(sd::Pointer handle, int uplo, int n, double* A, int lda, int* lwork) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)uplo; (void)n; (void)A; (void)lda; (void)lwork;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnDpotrf_bufferSize(reinterpret_cast<cusolverDnHandle_t>(handle),
                                  static_cast<cublasFillMode_t>(uplo), n, A, lda, lwork));
#endif
}

int cudaSolverDpotrf(sd::Pointer handle, int uplo, int n, double* A, int lda,
                     double* workspace, int lwork, int* devInfo) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)uplo; (void)n; (void)A; (void)lda; (void)workspace; (void)lwork; (void)devInfo;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnDpotrf(reinterpret_cast<cusolverDnHandle_t>(handle),
                       static_cast<cublasFillMode_t>(uplo), n, A, lda, workspace, lwork, devInfo));
#endif
}

int cudaSolverSgetrs(sd::Pointer handle, int trans, int n, int nrhs,
                     const float* A, int lda, const int* devIpiv,
                     float* B, int ldb, int* devInfo) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)trans; (void)n; (void)nrhs; (void)A; (void)lda; (void)devIpiv; (void)B; (void)ldb; (void)devInfo;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnSgetrs(reinterpret_cast<cusolverDnHandle_t>(handle),
                       static_cast<cublasOperation_t>(trans), n, nrhs, A, lda, devIpiv, B, ldb, devInfo));
#endif
}

int cudaSolverDgetrs(sd::Pointer handle, int trans, int n, int nrhs,
                     const double* A, int lda, const int* devIpiv,
                     double* B, int ldb, int* devInfo) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)trans; (void)n; (void)nrhs; (void)A; (void)lda; (void)devIpiv; (void)B; (void)ldb; (void)devInfo;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnDgetrs(reinterpret_cast<cusolverDnHandle_t>(handle),
                       static_cast<cublasOperation_t>(trans), n, nrhs, A, lda, devIpiv, B, ldb, devInfo));
#endif
}

int cudaSolverSgesvdBufferSize(sd::Pointer handle, int m, int n, int* lwork) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)m; (void)n; (void)lwork;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnSgesvd_bufferSize(reinterpret_cast<cusolverDnHandle_t>(handle), m, n, lwork));
#endif
}

int cudaSolverSgesvd(sd::Pointer handle, int jobu, int jobvt, int m, int n,
                     float* A, int lda, float* S,
                     float* U, int ldu, float* VT, int ldvt,
                     float* work, int lwork, float* rwork, int* devInfo) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)jobu; (void)jobvt; (void)m; (void)n; (void)A; (void)lda; (void)S;
  (void)U; (void)ldu; (void)VT; (void)ldvt; (void)work; (void)lwork; (void)rwork; (void)devInfo;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnSgesvd(reinterpret_cast<cusolverDnHandle_t>(handle),
                       static_cast<signed char>(jobu), static_cast<signed char>(jobvt),
                       m, n, A, lda, S, U, ldu, VT, ldvt, work, lwork, rwork, devInfo));
#endif
}

int cudaSolverDgesvdBufferSize(sd::Pointer handle, int m, int n, int* lwork) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)m; (void)n; (void)lwork;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnDgesvd_bufferSize(reinterpret_cast<cusolverDnHandle_t>(handle), m, n, lwork));
#endif
}

int cudaSolverDgesvd(sd::Pointer handle, int jobu, int jobvt, int m, int n,
                     double* A, int lda, double* S,
                     double* U, int ldu, double* VT, int ldvt,
                     double* work, int lwork, double* rwork, int* devInfo) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)jobu; (void)jobvt; (void)m; (void)n; (void)A; (void)lda; (void)S;
  (void)U; (void)ldu; (void)VT; (void)ldvt; (void)work; (void)lwork; (void)rwork; (void)devInfo;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnDgesvd(reinterpret_cast<cusolverDnHandle_t>(handle),
                       static_cast<signed char>(jobu), static_cast<signed char>(jobvt),
                       m, n, A, lda, S, U, ldu, VT, ldvt, work, lwork, rwork, devInfo));
#endif
}

int cudaSolverSsyevdBufferSize(sd::Pointer handle, int jobz, int uplo, int n,
                               const float* A, int lda, const float* W, int* lwork) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)jobz; (void)uplo; (void)n; (void)A; (void)lda; (void)W; (void)lwork;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnSsyevd_bufferSize(reinterpret_cast<cusolverDnHandle_t>(handle),
                                  static_cast<cusolverEigMode_t>(jobz),
                                  static_cast<cublasFillMode_t>(uplo), n, A, lda, W, lwork));
#endif
}

int cudaSolverSsyevd(sd::Pointer handle, int jobz, int uplo, int n,
                     float* A, int lda, float* W,
                     float* work, int lwork, int* devInfo) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)jobz; (void)uplo; (void)n; (void)A; (void)lda; (void)W;
  (void)work; (void)lwork; (void)devInfo;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnSsyevd(reinterpret_cast<cusolverDnHandle_t>(handle),
                       static_cast<cusolverEigMode_t>(jobz),
                       static_cast<cublasFillMode_t>(uplo), n, A, lda, W, work, lwork, devInfo));
#endif
}

int cudaSolverDsyevdBufferSize(sd::Pointer handle, int jobz, int uplo, int n,
                               const double* A, int lda, const double* W, int* lwork) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)jobz; (void)uplo; (void)n; (void)A; (void)lda; (void)W; (void)lwork;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnDsyevd_bufferSize(reinterpret_cast<cusolverDnHandle_t>(handle),
                                  static_cast<cusolverEigMode_t>(jobz),
                                  static_cast<cublasFillMode_t>(uplo), n, A, lda, W, lwork));
#endif
}

int cudaSolverDsyevd(sd::Pointer handle, int jobz, int uplo, int n,
                     double* A, int lda, double* W,
                     double* work, int lwork, int* devInfo) {
#if defined(HAVE_ZLUDA)
  (void)handle; (void)jobz; (void)uplo; (void)n; (void)A; (void)lda; (void)W;
  (void)work; (void)lwork; (void)devInfo;
  return kCusolverStatusNotSupported;
#else
  return static_cast<int>(
      cusolverDnDsyevd(reinterpret_cast<cusolverDnHandle_t>(handle),
                       static_cast<cusolverEigMode_t>(jobz),
                       static_cast<cublasFillMode_t>(uplo), n, A, lda, W, work, lwork, devInfo));
#endif
}
