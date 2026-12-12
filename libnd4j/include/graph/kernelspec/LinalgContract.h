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

#ifndef LIBND4J_KERNELSPEC_LINALGCONTRACT_H
#define LIBND4J_KERNELSPEC_LINALGCONTRACT_H

#include <array/DataType.h>
#include <array/DataTypeUtils.h>
#include <graph/kernelspec/LinalgOpKind.h>
#include <math/templatemath.h>
#include <system/common.h>

#include <string>
#include <vector>

// The LINALG region (ADR-0159): the one backend-neutral statement of what the dense linear-algebra
// ops (lu, cholesky, qr, svd, solve, matrix_inverse, matrix_determinant, log_matrix_determinant)
// mean, so a delegation vendor (LAPACK/Accelerate, cuSOLVER, rocSOLVER, ...) receives translated
// facts instead of re-deriving them. The authority for every field is the native op: the
// declarables under ops/declarable/generic/linalg/ and the CPU helpers (helpers/cpu/lup.cpp,
// qr.cpp, solve.cpp, svd.cpp), read in full.
//
// Layout rules (every vendor here is column-major; every native array is row-major dense C):
//   - A row-major m x n buffer read column-major IS A^T (an n x m matrix, leading dimension n).
//   - getrf/getrs/getri: the native op factorizes a specific matrix M (A, or A^T for solve's
//     adjoint) with partial ROW pivoting; to reproduce native's pivot sequence a vendor factorizes
//     exactly M. `factorRawBuffer` says whether the raw row-major buffer already is M read
//     column-major (M = A^T), or whether a transposed copy is needed (M = A).
//   - potrf: a row-major LOWER factor is a column-major UPPER factor (`vendorUplo` = 'U'); reading
//     the raw buffer with uplo 'U' reads A's lower triangle, which is the triangle native reads.
//   - gesvd on the raw buffer factors A^T = U' S V'^T, so A = V' S U'^T: U comes from V'^T and V
//     from U' (`swapUV`).
//   - geqrf/orgqr need A itself (transposed copy); native's R has a non-negative diagonal, so the
//     vendor's Householder signs are normalized (row j of R and column j of Q negated when
//     R_jj < 0).
// Pivots: LAPACK-family getrf returns a 1-based SWAP SEQUENCE; native lu returns a 0-based
// PERMUTATION (row i of PA is row perm[i] of A). pivotSwapsToPermutation is the one conversion.
namespace sd {
namespace kernelspec {

// LinalgOpKind and linalgOpKindName: LinalgOpKind.h.

// How a factorization's row interchanges are written.
enum class PivotEncoding : uint8_t {
  SWAP_SEQUENCE_ONE_BASED = 0,  // LAPACK / cuSOLVER / rocSOLVER getrf ipiv
  SWAP_SEQUENCE_ZERO_BASED,
  PERMUTATION_ZERO_BASED,       // native lu's output
};

// Whether a vendor runs one call per matrix or one batched call. Every matrix of a LINALG region is
// an independent dense C block `matrixStride` elements after the previous one, so both are legal;
// this is the policy the native CUDA path already uses per routine (potrfBatched for Cholesky, a
// per-matrix loop for getrf/getrs/gesvd).
enum class LinalgBatchPolicy : uint8_t { LOOP = 0, BATCHED };

// One matrix's vendor info word under the native op's own semantics. Every singular / not-positive-
// definite outcome is ENCODED IN THE RESULT, never in a host status or exception: the info word stays
// on the device (a host read would need a stream synchronization, which CUDA graph capture/replay and
// the no-sync rule forbid), so every backend -- CPU, CUDA, Accelerate -- writes the same result data.
// (ADR-0159 §3p "behaviour change": lu used to throw and matrix_inverse used to return VALIDATION.)
enum class LinalgInfoOutcome : uint8_t {
  OK = 0,
  BAD_ARGUMENT,               // info < 0: a defect in the vendor call itself
  SINGULAR_CONTINUES,         // lu/solve: a pivot column that is exactly zero at and below the diagonal
                              // gets no row exchange and no scaling (LAPACK getrf): U_kk = 0, the L column
                              // stays zero, the factorization continues; solve divides by U_kk (inf/NaN)
  SINGULAR_NAN_INVERSE,       // matrix_inverse: linalgFactorsSingular -> that matrix's inverse is all NaN;
                              // the other matrices of the batch are inverted normally; Status::OK
  SINGULAR_ZERO_DETERMINANT,  // determinant: the product has a zero factor (log: -inf); Status::OK
  NOT_POSITIVE_DEFINITE,      // cholesky: that matrix's lower triangle is NaN, strict upper 0; Status::OK
  NOT_CONVERGED,              // svd: Status::KERNEL_FAILURE
};

LinalgInfoOutcome classifyLinalgInfo(LinalgOpKind op, LongType info, LongType n);
// Status::OK for every outcome the native op completes with (all singular outcomes are result-encoded).
Status linalgOutcomeStatus(LinalgInfoOutcome outcome);
const char* linalgOutcomeMessage(LinalgInfoOutcome outcome);

// The compute type a vendor factorizes in: FLOAT32/DOUBLE as stored; HALF/BFLOAT16 upcast to
// FLOAT32 (the cuSOLVER policy native CUDA already applies, helpers/cuda/lup.cu); every other type
// UNKNOWN (no LINALG region).
DataType linalgWorkType(DataType storage);

struct LinalgFlags {
  bool fullMatrices = false;  // qr B_ARG(0); svd INT_ARG(0) (fullUV, forced false without calcUV)
  bool computeUV = true;      // svd INT_ARG(1)
  bool adjoint = false;       // solve B_ARG(0)
  bool fast = true;           // lstsq / solve_ls B_ARG(0): the normal equations through Cholesky, else QR
  double l2 = 0.0;            // lstsq / solve_ls T_ARG(0): added to the normal matrix's diagonal (fast only)
};

struct LinalgContract {
  // Non-empty: this call's native semantics cannot be reproduced by a delegated vendor (the native
  // op still runs; a vendor primitive's capability() returns this reason).
  std::string reason;
  bool supported() const { return reason.empty(); }

  LinalgOpKind op = LinalgOpKind::NONE;
  // Batch extents: every leading axis folded into `batch`; each matrix m x n (square ops: m == n).
  LongType batch = 0, m = 0, n = 0, k = 0;  // k = min(m, n)
  LongType nrhs = 0;                        // solve / lstsq: B's last extent
  LongType matrixStride = 0;                // elements between consecutive input matrices
  LinalgBatchPolicy batchPolicy = LinalgBatchPolicy::LOOP;

  DataType storage = DataType::UNKNOWN;
  DataType work = DataType::UNKNOWN;        // linalgWorkType(storage)

  LinalgFlags flags;
  // svd output extents (computeUV): U is m x uCols, V is n x vCols. qr: Q is m x k, R is k x n for
  // every admitted call (see `reason` for the two native shapes no vendor can reproduce).
  LongType uCols = 0, vCols = 0;

  // lu: native writes a 0-based permutation in `pivotType` (INT32 / INT64).
  PivotEncoding pivotOutput = PivotEncoding::PERMUTATION_ZERO_BASED;
  DataType pivotType = DataType::UNKNOWN;

  // Row-major <-> column-major rules (header comment).
  bool factorRawBuffer = false;  // getrf: the raw row-major buffer read column-major is the matrix native factors
  char vendorUplo = 'U';         // potrf: row-major lower == column-major upper
  bool swapUV = true;            // gesvd on the raw buffer: U from V'^T, V from U'
  bool normalizeRSigns = true;   // geqrf: native R_jj >= 0

  // Whether the vendor routine family sizes its workspace with a query (LAPACK lwork = -1,
  // cuSOLVER/rocSOLVER *_bufferSize). getrf/getrs/potrf take none on LAPACK.
  bool workspaceQuery = false;
};

// Shape/dtype core (no NDArray): the RowDispatch classifier calls this. Input/output shapes and types are in the
// native op's own order.
LinalgContract describeLinalgContract(LinalgOpKind op, const std::vector<std::vector<LongType>>& inputShapes,
                                      const std::vector<DataType>& inputTypes,
                                      const std::vector<std::vector<LongType>>& outputShapes,
                                      const std::vector<DataType>& outputTypes, const LinalgFlags& flags);

// LAPACK's workspace query answer (a real) as an element count, at least 1.
LongType lapackWorkspaceCount(double query);

// ---------------------------------------------------------------------------------------------
// Shared conversions (host and device).

// Applies a getrf swap sequence (`steps` entries, `base` 0 or 1) to the identity: perm[i] is then the
// row of A that ends at row i of P A -- native lu's permutation output. `perm` is written through
// `permStride`.
template <typename P, typename I>
SD_HOST_DEVICE SD_INLINE void pivotSwapsToPermutation(const P* swaps, LongType steps, LongType n, int base, I* perm,
                                                      LongType permStride) {
  for (LongType i = 0; i < n; i++) perm[i * permStride] = static_cast<I>(i);
  for (LongType i = 0; i < steps; i++) {
    const LongType j = static_cast<LongType>(swaps[i]) - base;
    if (j != i) {
      const I t = perm[i * permStride];
      perm[i * permStride] = perm[j * permStride];
      perm[j * permStride] = t;
    }
  }
}

// Whether a swap sequence exchanges rows an odd number of times (det sign).
template <typename P>
SD_HOST_DEVICE SD_INLINE bool pivotSwapsOddParity(const P* swaps, LongType steps, int base) {
  bool odd = false;
  for (LongType i = 0; i < steps; i++)
    if (static_cast<LongType>(swaps[i]) - base != i) odd = !odd;
  return odd;
}

// THE singularity rule of the LINALG region, the only statement of it (CPU inverse_, the CUDA inverse
// kernel and Accelerate's matrix_inverse all call it): a pivot whose magnitude is at most the smallest
// positive value of the type the factorization was computed in.
template <typename T>
SD_HOST_DEVICE SD_INLINE bool linalgPivotSingular(T pivot) {
  return sd::math::sd_abs<T, T>(pivot) <= DataTypeUtils::min_positive<T>();
}

// An n x n LU factorization (row- or column-major: the diagonal is element k * (n + 1) either way) is
// singular when any of its pivots is (linalgPivotSingular).
template <typename T>
SD_HOST_DEVICE SD_INLINE bool linalgFactorsSingular(const T* lu, LongType n) {
  for (LongType k = 0; k < n; k++)
    if (linalgPivotSingular(lu[k * (n + 1)])) return true;
  return false;
}

// SINGULAR_NAN_INVERSE's result for one matrix: every element NaN.
template <typename T>
SD_HOST_DEVICE SD_INLINE T linalgSingularInverseValue() {
  return DataTypeUtils::nanOrZero<T>();
}

// dst (cols x rows read column-major, i.e. A stored column-major with ld = rows) from a row-major
// rows x cols matrix: dst[c * rows + r] = src[r * cols + c].
template <typename T>
void linalgRowToColumnMajor(const T* src, LongType rows, LongType cols, T* dst) {
  for (LongType r = 0; r < rows; r++)
    for (LongType c = 0; c < cols; c++) dst[c * rows + r] = src[r * cols + c];
}

// Row-major rows x cols matrix from a column-major one with leading dimension ld (>= rows).
template <typename T>
void linalgColumnToRowMajor(const T* src, LongType rows, LongType cols, LongType ld, T* dst) {
  for (LongType r = 0; r < rows; r++)
    for (LongType c = 0; c < cols; c++) dst[r * cols + c] = src[c * ld + r];
}

// Writes a non-positive-definite matrix's Cholesky result (NOT_POSITIVE_DEFINITE): lower triangle NaN,
// strict upper zero, row-major n x n.
template <typename T>
void linalgFillNotPositiveDefinite(T* rowMajor, LongType n) {
  const T nan = DataTypeUtils::nanOrZero<T>();
  for (LongType r = 0; r < n; r++)
    for (LongType c = 0; c < n; c++) rowMajor[r * n + c] = c <= r ? nan : static_cast<T>(0);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LINALGCONTRACT_H
