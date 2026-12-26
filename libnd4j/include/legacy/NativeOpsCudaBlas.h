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
// Direct CUDA runtime / cuBLAS / cuSOLVER JNI bridge declarations.
//
// Parsed by JavaCPP (Nd4jCudaPresets) so nd4j-cuda / nd4j-cuda-backend-common / nd4j-zluda
// route all CUDA device probes, cuBLAS L1/L2/L3, and cuSOLVER LAPACK calls through
// NativeOps (Nd4j.getNativeOps()) without depending on org.bytedeco:cuda preset JARs.
//
// Kept separate from NativeOps.h to avoid recompilation blast radius.
//

#ifndef NATIVEOPSCUDABLAS_H
#define NATIVEOPSCUDABLAS_H

#include <system/common.h>

// ========================
// CUDA Runtime Probes
// ========================

SD_LIB_EXPORT int cudaGetDeviceCountRaw(int* count);
SD_LIB_EXPORT const char* cudaGetErrorStringRaw(int errorCode);

// ========================
// cuBLAS Level 1
// ========================

SD_LIB_EXPORT int cudaBlasSdot(sd::Pointer handle, sd::Pointer stream, int n,
                               const float* x, int incx, const float* y, int incy, float* result);
SD_LIB_EXPORT int cudaBlasDdot(sd::Pointer handle, sd::Pointer stream, int n,
                               const double* x, int incx, const double* y, int incy, double* result);
SD_LIB_EXPORT int cudaBlasSnrm2(sd::Pointer handle, sd::Pointer stream, int n,
                                const float* x, int incx, float* result);
SD_LIB_EXPORT int cudaBlasDnrm2(sd::Pointer handle, sd::Pointer stream, int n,
                                const double* x, int incx, double* result);
SD_LIB_EXPORT int cudaBlasIsamax(sd::Pointer handle, sd::Pointer stream, int n,
                                 const float* x, int incx, int* result);
SD_LIB_EXPORT int cudaBlasIdamax(sd::Pointer handle, sd::Pointer stream, int n,
                                 const double* x, int incx, int* result);
SD_LIB_EXPORT int cudaBlasSswap(sd::Pointer handle, sd::Pointer stream, int n,
                                float* x, int incx, float* y, int incy);
SD_LIB_EXPORT int cudaBlasDswap(sd::Pointer handle, sd::Pointer stream, int n,
                                double* x, int incx, double* y, int incy);
SD_LIB_EXPORT int cudaBlasScopy(sd::Pointer handle, sd::Pointer stream, int n,
                                const float* x, int incx, float* y, int incy);
SD_LIB_EXPORT int cudaBlasDcopy(sd::Pointer handle, sd::Pointer stream, int n,
                                const double* x, int incx, double* y, int incy);
SD_LIB_EXPORT int cudaBlasSscal(sd::Pointer handle, sd::Pointer stream, int n,
                                float alpha, float* x, int incx);
SD_LIB_EXPORT int cudaBlasDscal(sd::Pointer handle, sd::Pointer stream, int n,
                                double alpha, double* x, int incx);

// ========================
// cuBLAS Level 2
// ========================

SD_LIB_EXPORT int cudaBlasSgemv(sd::Pointer handle, sd::Pointer stream, int trans, int m, int n,
                                float alpha, const float* A, int lda,
                                const float* x, int incx, float beta, float* y, int incy);
SD_LIB_EXPORT int cudaBlasDgemv(sd::Pointer handle, sd::Pointer stream, int trans, int m, int n,
                                double alpha, const double* A, int lda,
                                const double* x, int incx, double beta, double* y, int incy);

// ========================
// cuBLAS Level 3
// ========================

SD_LIB_EXPORT int cudaBlasHgemm(sd::Pointer handle, sd::Pointer stream, int transA, int transB,
                                int m, int n, int k, float alpha,
                                sd::Pointer A, int lda, sd::Pointer B, int ldb,
                                float beta, sd::Pointer C, int ldc);
SD_LIB_EXPORT int cudaBlasSgemm(sd::Pointer handle, sd::Pointer stream, int transA, int transB,
                                int m, int n, int k, float alpha,
                                const float* A, int lda, const float* B, int ldb,
                                float beta, float* C, int ldc);
SD_LIB_EXPORT int cudaBlasDgemm(sd::Pointer handle, sd::Pointer stream, int transA, int transB,
                                int m, int n, int k, double alpha,
                                const double* A, int lda, const double* B, int ldb,
                                double beta, double* C, int ldc);
SD_LIB_EXPORT int cudaBlasSsymm(sd::Pointer handle, sd::Pointer stream, int side, int uplo,
                                int m, int n, float alpha,
                                const float* A, int lda, const float* B, int ldb,
                                float beta, float* C, int ldc);
SD_LIB_EXPORT int cudaBlasDsymm(sd::Pointer handle, sd::Pointer stream, int side, int uplo,
                                int m, int n, double alpha,
                                const double* A, int lda, const double* B, int ldb,
                                double beta, double* C, int ldc);
SD_LIB_EXPORT int cudaBlasSsyrk(sd::Pointer handle, sd::Pointer stream, int uplo, int trans,
                                int n, int k, float alpha,
                                const float* A, int lda, float beta, float* C, int ldc);
SD_LIB_EXPORT int cudaBlasDsyrk(sd::Pointer handle, sd::Pointer stream, int uplo, int trans,
                                int n, int k, double alpha,
                                const double* A, int lda, double beta, double* C, int ldc);
SD_LIB_EXPORT int cudaBlasDsyr2k(sd::Pointer handle, sd::Pointer stream, int uplo, int trans,
                                 int n, int k, double alpha,
                                 const double* A, int lda, const double* B, int ldb,
                                 double beta, double* C, int ldc);
SD_LIB_EXPORT int cudaBlasDtrmm(sd::Pointer handle, sd::Pointer stream, int side, int uplo,
                                int transA, int diag, int m, int n, double alpha,
                                const double* A, int lda, const double* B, int ldb,
                                double* C, int ldc);
SD_LIB_EXPORT int cudaBlasStrsm(sd::Pointer handle, sd::Pointer stream, int side, int uplo,
                                int transA, int diag, int m, int n, float alpha,
                                const float* A, int lda, float* B, int ldb);
SD_LIB_EXPORT int cudaBlasDtrsm(sd::Pointer handle, sd::Pointer stream, int side, int uplo,
                                int transA, int diag, int m, int n, double alpha,
                                const double* A, int lda, double* B, int ldb);

// ========================
// cuSOLVER Dense LAPACK
// ========================

SD_LIB_EXPORT int cudaSolverSetStream(sd::Pointer handle, sd::Pointer stream);

SD_LIB_EXPORT int cudaSolverSgetrfBufferSize(sd::Pointer handle, int m, int n,
                                             float* A, int lda, int* lwork);
SD_LIB_EXPORT int cudaSolverSgetrf(sd::Pointer handle, int m, int n,
                                   float* A, int lda, float* workspace, int* devIpiv, int* devInfo);
SD_LIB_EXPORT int cudaSolverDgetrfBufferSize(sd::Pointer handle, int m, int n,
                                             double* A, int lda, int* lwork);
SD_LIB_EXPORT int cudaSolverDgetrf(sd::Pointer handle, int m, int n,
                                   double* A, int lda, double* workspace, int* devIpiv, int* devInfo);

SD_LIB_EXPORT int cudaSolverSgeqrfBufferSize(sd::Pointer handle, int m, int n,
                                             float* A, int lda, int* lwork);
SD_LIB_EXPORT int cudaSolverSgeqrf(sd::Pointer handle, int m, int n,
                                   float* A, int lda, float* tau, float* workspace, int lwork, int* devInfo);
SD_LIB_EXPORT int cudaSolverDgeqrfBufferSize(sd::Pointer handle, int m, int n,
                                             double* A, int lda, int* lwork);
SD_LIB_EXPORT int cudaSolverDgeqrf(sd::Pointer handle, int m, int n,
                                   double* A, int lda, double* tau, double* workspace, int lwork, int* devInfo);

SD_LIB_EXPORT int cudaSolverSorgqrBufferSize(sd::Pointer handle, int m, int n, int k,
                                             const float* A, int lda, const float* tau, int* lwork);
SD_LIB_EXPORT int cudaSolverSorgqr(sd::Pointer handle, int m, int n, int k,
                                   float* A, int lda, const float* tau, float* workspace, int lwork, int* devInfo);
SD_LIB_EXPORT int cudaSolverDorgqrBufferSize(sd::Pointer handle, int m, int n, int k,
                                             const double* A, int lda, const double* tau, int* lwork);
SD_LIB_EXPORT int cudaSolverDorgqr(sd::Pointer handle, int m, int n, int k,
                                   double* A, int lda, const double* tau, double* workspace, int lwork, int* devInfo);

SD_LIB_EXPORT int cudaSolverSpotrfBufferSize(sd::Pointer handle, int uplo, int n,
                                             float* A, int lda, int* lwork);
SD_LIB_EXPORT int cudaSolverSpotrf(sd::Pointer handle, int uplo, int n,
                                   float* A, int lda, float* workspace, int lwork, int* devInfo);
SD_LIB_EXPORT int cudaSolverDpotrfBufferSize(sd::Pointer handle, int uplo, int n,
                                             double* A, int lda, int* lwork);
SD_LIB_EXPORT int cudaSolverDpotrf(sd::Pointer handle, int uplo, int n,
                                   double* A, int lda, double* workspace, int lwork, int* devInfo);

SD_LIB_EXPORT int cudaSolverSgetrs(sd::Pointer handle, int trans, int n, int nrhs,
                                   const float* A, int lda, const int* devIpiv,
                                   float* B, int ldb, int* devInfo);
SD_LIB_EXPORT int cudaSolverDgetrs(sd::Pointer handle, int trans, int n, int nrhs,
                                   const double* A, int lda, const int* devIpiv,
                                   double* B, int ldb, int* devInfo);

SD_LIB_EXPORT int cudaSolverSgesvdBufferSize(sd::Pointer handle, int m, int n, int* lwork);
SD_LIB_EXPORT int cudaSolverSgesvd(sd::Pointer handle, int jobu, int jobvt, int m, int n,
                                   float* A, int lda, float* S,
                                   float* U, int ldu, float* VT, int ldvt,
                                   float* work, int lwork, float* rwork, int* devInfo);
SD_LIB_EXPORT int cudaSolverDgesvdBufferSize(sd::Pointer handle, int m, int n, int* lwork);
SD_LIB_EXPORT int cudaSolverDgesvd(sd::Pointer handle, int jobu, int jobvt, int m, int n,
                                   double* A, int lda, double* S,
                                   double* U, int ldu, double* VT, int ldvt,
                                   double* work, int lwork, double* rwork, int* devInfo);

SD_LIB_EXPORT int cudaSolverSsyevdBufferSize(sd::Pointer handle, int jobz, int uplo, int n,
                                             const float* A, int lda, const float* W, int* lwork);
SD_LIB_EXPORT int cudaSolverSsyevd(sd::Pointer handle, int jobz, int uplo, int n,
                                   float* A, int lda, float* W,
                                   float* work, int lwork, int* devInfo);
SD_LIB_EXPORT int cudaSolverDsyevdBufferSize(sd::Pointer handle, int jobz, int uplo, int n,
                                             const double* A, int lda, const double* W, int* lwork);
SD_LIB_EXPORT int cudaSolverDsyevd(sd::Pointer handle, int jobz, int uplo, int n,
                                   double* A, int lda, double* W,
                                   double* work, int lwork, int* devInfo);

#endif  // NATIVEOPSCUDABLAS_H
