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
// Apple Accelerate framework - dense linear algebra through LAPACK, buildable
// only under HAVE_ACCELERATE (macOS/iOS).
//
// Every convention below is the LINALG region's (graph/kernelspec/LinalgContract.h), the same one
// native CUDA's cuSOLVER paths
// use (helpers/cuda/lup.cu: "cuSOLVER sees a row-major matrix A as A^T"):
//   - LAPACK is column-major; every operand here is a dense C (row-major) matrix batch. A row-major
//     buffer read column-major is A^T. Where the native op factorizes A itself (lu) the matrix is
//     transposed into a column-major scratch first, so LAPACK takes exactly native's pivot sequence.
//   - cholesky: row-major lower == column-major upper, so potrf runs with uplo 'U' on the raw buffer
//     (reading A's lower triangle, the triangle native reads) and leaves the row-major lower factor.
//   - svd: gesvd on the raw buffer factors A^T = U' S V'^T, so U comes from V'^T and V from U'.
//   - lu's permutation output is converted from getrf's 1-based swap sequence by the one shared
//     kernelspec::pivotSwapsToPermutation.
//   - every info word is mapped by kernelspec::classifyLinalgInfo to the native op's own status.
//   - the workspace size comes from LAPACK's own lwork = -1 query.
//
// ADR-0159 Section 3p: these are LINALG/1 delegation rows (accelerateLinalgRows, registered by accelerateOps.cpp's
// provider), not hand PLATFORM_IMPL / PLATFORM_CHECK pairs. One AccelerateLinalgPrimitive per op admits and runs
// from decodeLinalgRegion(call) alone, and each op is exactly one LAPACK routine per matrix: lu = getrf,
// cholesky = potrf, svd = gesvd. qr, solve, matrix_inverse and matrix_determinant have no row (ADR-0184): each is
// several LAPACK calls, or completes the LAPACK result with native code.
//

#include <graph/kernelspec/LinalgContract.h>
#include <graph/kernelspec/LinalgRegionMapping.h>

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "acceleratePrimitives.h"
#include "accelerateUtils.h"

#ifdef HAVE_ACCELERATE

// LAPACK function declarations
extern "C" {
// LU decomposition
int sgetrf_(__CLPK_integer* m, __CLPK_integer* n, float* a, __CLPK_integer* lda, __CLPK_integer* ipiv,
            __CLPK_integer* info);
int dgetrf_(__CLPK_integer* m, __CLPK_integer* n, double* a, __CLPK_integer* lda, __CLPK_integer* ipiv,
            __CLPK_integer* info);

// Cholesky decomposition
int spotrf_(char* uplo, __CLPK_integer* n, float* a, __CLPK_integer* lda, __CLPK_integer* info);
int dpotrf_(char* uplo, __CLPK_integer* n, double* a, __CLPK_integer* lda, __CLPK_integer* info);

// SVD
int sgesvd_(char* jobu, char* jobvt, __CLPK_integer* m, __CLPK_integer* n, float* a, __CLPK_integer* lda, float* s,
            float* u, __CLPK_integer* ldu, float* vt, __CLPK_integer* ldvt, float* work, __CLPK_integer* lwork,
            __CLPK_integer* info);
int dgesvd_(char* jobu, char* jobvt, __CLPK_integer* m, __CLPK_integer* n, double* a, __CLPK_integer* lda, double* s,
            double* u, __CLPK_integer* ldu, double* vt, __CLPK_integer* ldvt, double* work, __CLPK_integer* lwork,
            __CLPK_integer* info);
}

namespace sd {
namespace ops {
namespace platforms {
namespace accelerate {

namespace {

using lapack_int = __CLPK_integer;

// float / double overloads, so every op body is one template
void getrf(lapack_int* m, lapack_int* n, float* a, lapack_int* lda, lapack_int* ipiv, lapack_int* info) {
  sgetrf_(m, n, a, lda, ipiv, info);
}
void getrf(lapack_int* m, lapack_int* n, double* a, lapack_int* lda, lapack_int* ipiv, lapack_int* info) {
  dgetrf_(m, n, a, lda, ipiv, info);
}
void potrf(char* uplo, lapack_int* n, float* a, lapack_int* lda, lapack_int* info) { spotrf_(uplo, n, a, lda, info); }
void potrf(char* uplo, lapack_int* n, double* a, lapack_int* lda, lapack_int* info) { dpotrf_(uplo, n, a, lda, info); }
void gesvd(char* jobu, char* jobvt, lapack_int* m, lapack_int* n, float* a, lapack_int* lda, float* s, float* u,
           lapack_int* ldu, float* vt, lapack_int* ldvt, float* work, lapack_int* lwork, lapack_int* info) {
  sgesvd_(jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, info);
}
void gesvd(char* jobu, char* jobvt, lapack_int* m, lapack_int* n, double* a, lapack_int* lda, double* s, double* u,
           lapack_int* ldu, double* vt, lapack_int* ldvt, double* work, lapack_int* lwork, lapack_int* info) {
  dgesvd_(jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, info);
}

// Every LAPACK extent / leading dimension below is a matrix extent or a product of two: all must fit
// lapack_int.
bool fitsLapackInt(LongType value) {
  return value >= 0 && value <= static_cast<LongType>(std::numeric_limits<lapack_int>::max());
}

std::string lapackExtentRejection(const kernelspec::LinalgContract& c) {
  for (LongType extent : {c.m, c.n, c.m * c.n, c.m * c.m, c.n * c.n})
    if (!fitsLapackInt(extent)) return "a matrix extent exceeds LAPACK's integer";
  return "";
}

// Maps one matrix's info word to the native op's own status. Every singular outcome is encoded in the result
// (LinalgContract.h): an lu zero pivot continues exactly as getrf does, so only BAD_ARGUMENT fails here.
Status linalgInfoStatus(kernelspec::LinalgOpKind op, lapack_int info, LongType n) {
  return kernelspec::linalgOutcomeStatus(kernelspec::classifyLinalgInfo(op, info, n));
}

//==============================================================================
// LU: P A = L U. Native luNN_ factorizes A with partial row pivoting: getrf on a column-major copy of
// A takes the same pivots. Output: packed L\U row-major, 0-based permutation.
//==============================================================================
template <typename T, typename I>
Status luAccelerate(const kernelspec::LinalgContract& c, NDArray* input, NDArray* outputLU, NDArray* outputP) {
  lapack_int n = static_cast<lapack_int>(c.n);
  lapack_int lda = n;
  const LongType n2 = c.n * c.n;
  const T* in = input->bufferAsT<T>();
  T* out = outputLU->bufferAsT<T>();
  I* perm = outputP->bufferAsT<I>();
  std::vector<T> a(n2);
  std::vector<lapack_int> ipiv(c.n);
  for (LongType b = 0; b < c.batch; b++) {
    kernelspec::linalgRowToColumnMajor(in + b * n2, c.n, c.n, a.data());
    lapack_int info = 0;
    getrf(&n, &n, a.data(), &lda, ipiv.data(), &info);
    const Status status = linalgInfoStatus(c.op, info, c.n);
    if (status != Status::OK) return status;
    kernelspec::linalgColumnToRowMajor(a.data(), c.n, c.n, c.n, out + b * n2);
    kernelspec::pivotSwapsToPermutation(ipiv.data(), c.n, c.n, 1, perm + b * c.n, 1);
  }
  return Status::OK;
}

//==============================================================================
// CHOLESKY: A = L L^T. potrf 'U' on the raw row-major buffer (row-major lower == column-major upper).
//==============================================================================
template <typename T>
Status choleskyAccelerate(const kernelspec::LinalgContract& c, NDArray* input, NDArray* output) {
  lapack_int n = static_cast<lapack_int>(c.n);
  lapack_int lda = n;
  char uplo = c.vendorUplo;
  const LongType n2 = c.n * c.n;
  const T* in = input->bufferAsT<T>();
  T* out = output->bufferAsT<T>();
  std::vector<T> a(n2);
  for (LongType b = 0; b < c.batch; b++) {
    std::copy(in + b * n2, in + (b + 1) * n2, a.begin());
    lapack_int info = 0;
    potrf(&uplo, &n, a.data(), &lda, &info);
    const kernelspec::LinalgInfoOutcome outcome = kernelspec::classifyLinalgInfo(c.op, info, c.n);
    T* matrix = out + b * n2;
    if (outcome == kernelspec::LinalgInfoOutcome::NOT_POSITIVE_DEFINITE) {
      kernelspec::linalgFillNotPositiveDefinite(matrix, c.n);
      continue;
    }
    if (outcome != kernelspec::LinalgInfoOutcome::OK) return kernelspec::linalgOutcomeStatus(outcome);
    // the row-major lower factor; the strict upper triangle still holds A's (unread) upper half
    for (LongType r = 0; r < c.n; r++)
      for (LongType col = 0; col < c.n; col++) matrix[r * c.n + col] = col <= r ? a[r * c.n + col] : static_cast<T>(0);
  }
  return Status::OK;
}

//==============================================================================
// SVD: A = U diag(S) V^T. gesvd on the raw buffer factors A^T (n x m, column-major) = U' S V'^T:
// U (m x uCols, row-major) is V'^T read row-major (ldvt = uCols); V (n x vCols) is U' transposed.
//==============================================================================
template <typename T>
Status svdAccelerate(const kernelspec::LinalgContract& c, NDArray* input, NDArray* outputS, NDArray* outputU,
                     NDArray* outputV) {
  const bool computeUV = c.flags.computeUV;
  const bool full = c.flags.fullMatrices;
  // A^T: rows n, columns m
  lapack_int rows = static_cast<lapack_int>(c.n);
  lapack_int cols = static_cast<lapack_int>(c.m);
  lapack_int lda = rows;
  char jobu = computeUV ? (full ? 'A' : 'S') : 'N';
  char jobvt = jobu;
  // U' is n x vCols (column-major, ld n); V'^T is uCols x m (column-major, ld uCols)
  lapack_int ldu = rows;
  lapack_int ldvt = computeUV ? static_cast<lapack_int>(c.uCols) : 1;

  const T* in = input->bufferAsT<T>();
  T* sOut = outputS->bufferAsT<T>();
  std::vector<T> a(c.matrixStride);
  std::vector<T> u(computeUV ? c.n * c.vCols : 1);
  std::vector<T> vt(computeUV ? c.uCols * c.m : 1);

  lapack_int query = -1, info = 0;
  T workQuery = 0;
  gesvd(&jobu, &jobvt, &rows, &cols, a.data(), &lda, sOut, u.data(), &ldu, vt.data(), &ldvt, &workQuery, &query,
        &info);
  if (info != 0) return linalgInfoStatus(c.op, info, c.k);
  const LongType workCount = kernelspec::lapackWorkspaceCount(static_cast<double>(workQuery));
  if (!fitsLapackInt(workCount)) return Status::BAD_ARGUMENTS;
  std::vector<T> work(workCount);
  lapack_int lwork = static_cast<lapack_int>(workCount);

  for (LongType b = 0; b < c.batch; b++) {
    std::copy(in + b * c.matrixStride, in + (b + 1) * c.matrixStride, a.begin());
    gesvd(&jobu, &jobvt, &rows, &cols, a.data(), &lda, sOut + b * c.k, u.data(), &ldu, vt.data(), &ldvt, work.data(),
          &lwork, &info);
    if (info != 0) return linalgInfoStatus(c.op, info, c.k);
    if (!computeUV) continue;
    // U[i][j] = V'[i][j] = V'^T[j][i] = vt[i * uCols + j]: V'^T's column-major storage is U row-major
    std::copy(vt.begin(), vt.begin() + c.m * c.uCols, outputU->bufferAsT<T>() + b * c.m * c.uCols);
    // V[i][j] = U'[i][j] = u[j * n + i]
    kernelspec::linalgColumnToRowMajor(u.data(), c.n, c.vCols, c.n, outputV->bufferAsT<T>() + b * c.n * c.vCols);
  }
  return Status::OK;
}

//==============================================================================
// The LINALG/1 primitive: one instance per op, admitting and running from decodeLinalgRegion(call) alone.
//==============================================================================
constexpr const char* kAccelerateLinalgApi = "accelerate.linalg";

bool isPermutationType(DataType type) {
  return accelerateUtils::accelerateFamilyStores(accelerateUtils::AccelerateFamily::INDEX, type);
}

// The LINALG/1 region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::LinalgContract& linalgRegion(const kernelspec::ResolvedProgramCall& call,
                                               kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::LinalgContract>(
      call, [](const kernelspec::ResolvedProgramCall& r) { return kernelspec::decodeLinalgRegion(r); });
}

class AccelerateLinalgPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  AccelerateLinalgPrimitive(kernelspec::LinalgOpKind op, const char* name) : op_(op), name_(name) {}

  const char* name() const override { return name_; }

  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::LinalgContract& c = linalgRegion(call, state);
    if (!c.supported()) return c.reason;
    if (c.op != op_) return std::string("Accelerate LINALG: the call's op is not ") + name_;
    const std::string operands = operandRejection(c, inputs, outputs);
    if (!operands.empty()) return operands;
    return lapackExtentRejection(c);
  }

  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
             const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const kernelspec::LinalgContract& c = linalgRegion(call, state);
    if (!c.supported()) THROW_EXCEPTION(("Accelerate LINALG: " + c.reason).c_str());
    const std::string operands = operandRejection(c, inputs, outputs);
    if (!operands.empty()) THROW_EXCEPTION(operands.c_str());
    const std::string extents = lapackExtentRejection(c);
    if (!extents.empty()) THROW_EXCEPTION(("Accelerate LINALG: " + extents).c_str());

    NDArray* input = inputs[0];
    const bool isDouble = input->dataType() == DataType::DOUBLE;
    switch (c.op) {
      case kernelspec::LinalgOpKind::LU:
        if (outputs[1]->dataType() == DataType::INT64)
          return isDouble ? luAccelerate<double, LongType>(c, input, outputs[0], outputs[1])
                          : luAccelerate<float, LongType>(c, input, outputs[0], outputs[1]);
        return isDouble ? luAccelerate<double, int32_t>(c, input, outputs[0], outputs[1])
                        : luAccelerate<float, int32_t>(c, input, outputs[0], outputs[1]);
      case kernelspec::LinalgOpKind::CHOLESKY:
        return isDouble ? choleskyAccelerate<double>(c, input, outputs[0])
                        : choleskyAccelerate<float>(c, input, outputs[0]);
      case kernelspec::LinalgOpKind::SVD: {
        NDArray* outputU = c.flags.computeUV ? outputs[1] : nullptr;
        NDArray* outputV = c.flags.computeUV ? outputs[2] : nullptr;
        return isDouble ? svdAccelerate<double>(c, input, outputs[0], outputU, outputV)
                        : svdAccelerate<float>(c, input, outputs[0], outputU, outputV);
      }
      default:
        THROW_EXCEPTION(("Accelerate LINALG: no LAPACK body for " + std::string(name_)).c_str());
    }
    return Status::KERNEL_FAILURE;
  }

 private:
  // The operands the native op binds (its own order), each admitted by the central Accelerate operand rule;
  // the lu permutation is an integer output written by linear index.
  static std::string operandRejection(const kernelspec::LinalgContract& c, const std::vector<NDArray*>& inputs,
                                      const std::vector<NDArray*>& outputs) {
    size_t expectedOutputs = 1;
    if (c.op == kernelspec::LinalgOpKind::LU) expectedOutputs = 2;
    if (c.op == kernelspec::LinalgOpKind::SVD) expectedOutputs = c.flags.computeUV ? 3 : 1;
    if (inputs.size() != 1) return "Accelerate LINALG: the call binds an unexpected input count";
    if (outputs.size() != expectedOutputs) return "Accelerate LINALG: the call binds an unexpected output count";
    for (NDArray* input : inputs)
      if (input == nullptr) return "Accelerate LINALG: an input is not bound";
    for (NDArray* output : outputs)
      if (output == nullptr) return "Accelerate LINALG: an output is not bound";

    NDArray* input = inputs[0];
    switch (c.op) {
      case kernelspec::LinalgOpKind::LU: {
        NDArray* perm = outputs[1];
        if (!isPermutationType(perm->dataType())) return "Accelerate LINALG: the permutation must be INT32 or INT64";
        if (!accelerateUtils::isContiguous(*perm)) return "Accelerate LINALG: the permutation output must be dense C";
        if (perm->lengthOf() != c.batch * c.n)
          return "Accelerate LINALG: the permutation output must hold one n-vector per matrix";
        return accelerateUtils::accelerateOperandRejection({input, outputs[0]}, "Accelerate LINALG");
      }
      case kernelspec::LinalgOpKind::SVD:
        if (outputs[0]->lengthOf() != c.batch * c.k) return "Accelerate LINALG: S must hold min(m, n) values";
        if (!c.flags.computeUV)
          return accelerateUtils::accelerateOperandRejection({input, outputs[0]}, "Accelerate LINALG");
        if (outputs[1]->lengthOf() != c.batch * c.m * c.uCols) return "Accelerate LINALG: U must be m x uCols";
        if (outputs[2]->lengthOf() != c.batch * c.n * c.vCols) return "Accelerate LINALG: V must be n x vCols";
        return accelerateUtils::accelerateOperandRejection({input, outputs[0], outputs[1], outputs[2]},
                                                           "Accelerate LINALG");
      case kernelspec::LinalgOpKind::CHOLESKY:
        return accelerateUtils::accelerateOperandRejection({input, outputs[0]}, "Accelerate LINALG");
      default:
        return "Accelerate LINALG: no LAPACK body for this op";
    }
  }

  kernelspec::LinalgOpKind op_;
  const char* name_;
};

AccelerateLinalgPrimitive& linalgPrimitive(kernelspec::LinalgOpKind op) {
  static AccelerateLinalgPrimitive lu(kernelspec::LinalgOpKind::LU, "accelerate_lu");
  static AccelerateLinalgPrimitive cholesky(kernelspec::LinalgOpKind::CHOLESKY, "accelerate_cholesky");
  static AccelerateLinalgPrimitive svd(kernelspec::LinalgOpKind::SVD, "accelerate_svd");
  switch (op) {
    case kernelspec::LinalgOpKind::LU:
      return lu;
    case kernelspec::LinalgOpKind::CHOLESKY:
      return cholesky;
    case kernelspec::LinalgOpKind::SVD:
      return svd;
    default:
      THROW_EXCEPTION("Accelerate LINALG: no LAPACK body for this op");
  }
  return lu;
}

}  // namespace

// One row per op that is exactly one LAPACK routine per matrix: lu (getrf), cholesky (potrf), svd (gesvd). qr is
// geqrf + orgqr followed by a native R-sign normalization; solve is getrf + getrs; matrix_inverse is getrf + getri
// followed by a native singular fill; matrix_determinant is getrf followed by a native diagonal product; there is
// no LAPACK body for log_matrix_determinant. None of the five has a row.
std::vector<kernelspec::DelegatedOp> accelerateLinalgRows() {
  using kernelspec::LinalgOpKind;
  std::vector<kernelspec::DelegatedOp> rows;
  for (DataType storage : accelerateUtils::accelerateFamilyStorage(accelerateUtils::AccelerateFamily::VECTOR)) {
    for (LinalgOpKind op : {LinalgOpKind::LU, LinalgOpKind::CHOLESKY, LinalgOpKind::SVD}) {
      AccelerateLinalgPrimitive& primitive = linalgPrimitive(op);
      rows.push_back(kernelspec::delegate(
          kernelspec::linalgRegionMapping(kAccelerateLinalgApi, primitive.name(), 1, storage, op), primitive));
    }
  }
  return rows;
}

}  // namespace accelerate
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_ACCELERATE
