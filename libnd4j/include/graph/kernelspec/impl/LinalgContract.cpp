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

#include <graph/kernelspec/LinalgContract.h>

#include <graph/kernelspec/ElementTypeTable.h>

#include <algorithm>
#include <cmath>

namespace sd {
namespace kernelspec {

const char* linalgOpKindName(LinalgOpKind op) {
  switch (op) {
    case LinalgOpKind::LU: return "lu";
    case LinalgOpKind::CHOLESKY: return "cholesky";
    case LinalgOpKind::QR: return "qr";
    case LinalgOpKind::SVD: return "svd";
    case LinalgOpKind::SOLVE: return "solve";
    case LinalgOpKind::INVERSE: return "matrix_inverse";
    case LinalgOpKind::DETERMINANT: return "matrix_determinant";
    case LinalgOpKind::LOG_ABS_DETERMINANT: return "log_matrix_determinant";
    case LinalgOpKind::LOGDET_CHOLESKY: return "logdet";
    case LinalgOpKind::LSTSQ: return "lstsq";
    case LinalgOpKind::EIG: return "eig";
    case LinalgOpKind::SQRTM: return "sqrtm";
    case LinalgOpKind::NONE: break;
  }
  return "none";
}

LinalgInfoOutcome classifyLinalgInfo(LinalgOpKind op, LongType info, LongType n) {
  if (info == 0) return LinalgInfoOutcome::OK;
  if (info < 0) return LinalgInfoOutcome::BAD_ARGUMENT;
  switch (op) {
    // getrf's info is the 1-based index of the first exactly-zero pivot column; like helpers/cpu/lup.cpp
    // luNN_ it exchanges no rows and scales nothing for that column and finishes the factorization.
    case LinalgOpKind::LU:
    case LinalgOpKind::SOLVE: return LinalgInfoOutcome::SINGULAR_CONTINUES;
    // a zero pivot is singular under linalgFactorsSingular too (the rule inverse callers apply directly)
    case LinalgOpKind::INVERSE: return LinalgInfoOutcome::SINGULAR_NAN_INVERSE;
    case LinalgOpKind::DETERMINANT:
    case LinalgOpKind::LOG_ABS_DETERMINANT: return LinalgInfoOutcome::SINGULAR_ZERO_DETERMINANT;
    // logdet and lstsq's fast path factorize through cholesky_ and carry its NaN factor into their result.
    case LinalgOpKind::CHOLESKY:
    case LinalgOpKind::LOGDET_CHOLESKY:
    case LinalgOpKind::LSTSQ: return LinalgInfoOutcome::NOT_POSITIVE_DEFINITE;
    case LinalgOpKind::SVD:
    case LinalgOpKind::EIG:
    case LinalgOpKind::SQRTM: return LinalgInfoOutcome::NOT_CONVERGED;
    // geqrf / orgqr never report info > 0.
    case LinalgOpKind::QR:
    case LinalgOpKind::NONE: break;
  }
  return LinalgInfoOutcome::BAD_ARGUMENT;
}

Status linalgOutcomeStatus(LinalgInfoOutcome outcome) {
  switch (outcome) {
    case LinalgInfoOutcome::OK:
    case LinalgInfoOutcome::SINGULAR_CONTINUES:
    case LinalgInfoOutcome::SINGULAR_NAN_INVERSE:
    case LinalgInfoOutcome::SINGULAR_ZERO_DETERMINANT:
    case LinalgInfoOutcome::NOT_POSITIVE_DEFINITE: return Status::OK;
    case LinalgInfoOutcome::BAD_ARGUMENT: return Status::BAD_ARGUMENTS;
    case LinalgInfoOutcome::NOT_CONVERGED: return Status::KERNEL_FAILURE;
  }
  return Status::KERNEL_FAILURE;
}

const char* linalgOutcomeMessage(LinalgInfoOutcome outcome) {
  switch (outcome) {
    case LinalgInfoOutcome::OK: return "ok";
    case LinalgInfoOutcome::SINGULAR_CONTINUES: return "a pivot column is zero: U_kk = 0, the factorization continues";
    case LinalgInfoOutcome::SINGULAR_NAN_INVERSE: return "the matrix is singular: its inverse is NaN";
    case LinalgInfoOutcome::SINGULAR_ZERO_DETERMINANT: return "the LU factorization has a zero pivot";
    case LinalgInfoOutcome::NOT_POSITIVE_DEFINITE: return "the matrix is not positive definite";
    case LinalgInfoOutcome::NOT_CONVERGED: return "the SVD did not converge";
    case LinalgInfoOutcome::BAD_ARGUMENT: return "the vendor routine rejected an argument (info < 0)";
  }
  return "unknown";
}

DataType linalgWorkType(DataType storage) {
  // LAPACK/BLAS factorization has no FP8 path: restrict to the element table's
  // float kind at >=16 bits, then take the NATIVE_FLOAT "held as" widening
  // (ElementTypeTable.h) instead of re-listing HALF/BFLOAT16 -> FLOAT32 by hand.
  const ElementTypeInfo& info = elementTypeInfo(storage);
  if (!info.isFloat() || info.storageBits < 16) return DataType::UNKNOWN;
  return info.heldAs;
}

LongType lapackWorkspaceCount(double query) {
  const LongType count = static_cast<LongType>(std::ceil(query));
  return count > 0 ? count : 1;
}

namespace {

LongType elementsOf(const std::vector<LongType>& shape) {
  LongType length = 1;
  for (LongType d : shape) length *= d;
  return length;
}

LongType batchOf(const std::vector<LongType>& shape) {
  LongType batch = 1;
  for (size_t d = 0; d + 2 < shape.size(); d++) batch *= shape[d];
  return batch;
}

std::string shapeText(const std::vector<LongType>& shape) {
  std::string text = "[";
  for (size_t d = 0; d < shape.size(); d++) text += (d ? ", " : "") + std::to_string(shape[d]);
  return text + "]";
}

bool sameLeading(const std::vector<LongType>& a, const std::vector<LongType>& b, size_t trailing) {
  if (a.size() != b.size() || a.size() < trailing) return false;
  return std::equal(a.begin(), a.end() - trailing, b.begin());
}

}  // namespace

LinalgContract describeLinalgContract(LinalgOpKind op, const std::vector<std::vector<LongType>>& inputShapes,
                                      const std::vector<DataType>& inputTypes,
                                      const std::vector<std::vector<LongType>>& outputShapes,
                                      const std::vector<DataType>& outputTypes, const LinalgFlags& flags) {
  LinalgContract c;
  c.op = op;
  c.flags = flags;
  const std::string name = linalgOpKindName(op);
  if (op == LinalgOpKind::NONE) {
    c.reason = "no LINALG op";
    return c;
  }
  if (inputShapes.empty() || inputTypes.empty() || outputShapes.empty() || outputTypes.empty()) {
    c.reason = name + ": operands are not bound";
    return c;
  }
  const std::vector<LongType>& a = inputShapes[0];
  if (a.size() < 2) {
    c.reason = name + ": input rank " + std::to_string(a.size()) + " < 2";
    return c;
  }
  c.m = a[a.size() - 2];
  c.n = a[a.size() - 1];
  c.k = std::min(c.m, c.n);
  c.batch = batchOf(a);
  c.matrixStride = c.m * c.n;
  c.storage = inputTypes[0];
  // A matrix of a type with no factorization type never reaches this contract through an op that declares it a VALUE
  // input (matrix_determinant, log_matrix_determinant, logdet): that call is the converted row call
  // (describeConvertedRowCall), a cast node to the output's floating type and then this row over the converted matrix.
  c.work = linalgWorkType(c.storage);
  if (c.work == DataType::UNKNOWN) {
    c.reason = name + ": storage " + DataTypeUtils::asString(c.storage) + " has no factorization type";
    return c;
  }
  if (elementsOf(a) == 0 || c.batch == 0 || c.m == 0 || c.n == 0) {
    // native's own empty rules (lu returns early, determinant of a 0 x 0 matrix is 1, ...)
    c.reason = name + ": empty input " + shapeText(a) + " keeps native's own empty-input rules";
    return c;
  }
  // every float output is written at the factorization's storage width
  for (size_t o = 0; o < outputTypes.size(); o++) {
    const DataType t = outputTypes[o];
    if (t == DataType::UNKNOWN) continue;
    const bool pivotOutput = op == LinalgOpKind::LU && o == 1;
    if (!pivotOutput && t != c.storage) {
      c.reason = name + ": output " + std::to_string(o) + " type " + DataTypeUtils::asString(t) +
                 " differs from the input's " + DataTypeUtils::asString(c.storage);
      return c;
    }
  }
  const bool square = c.m == c.n;

  switch (op) {
    case LinalgOpKind::LU: {
      if (!square) {
        c.reason = name + ": input " + shapeText(a) + " is not square";
        return c;
      }
      c.pivotType = outputTypes.size() > 1 ? outputTypes[1] : DataType::INT32;
      if (c.pivotType != DataType::INT32 && c.pivotType != DataType::INT64) {
        c.reason = name + ": permutation type " + DataTypeUtils::asString(c.pivotType) + " is not INT32/INT64";
        return c;
      }
      // native luNN_ factorizes A itself with partial row pivoting: a transposed copy
      c.factorRawBuffer = false;
      return c;
    }
    case LinalgOpKind::CHOLESKY: {
      if (!square) {
        c.reason = name + ": input " + shapeText(a) + " is not square";
        return c;
      }
      // helpers/cpu/lup.cpp cholesky_ reads A's lower triangle and writes the lower factor; the strict upper
      // triangle of the output is zero. Row-major lower == column-major upper.
      c.vendorUplo = 'U';
      c.factorRawBuffer = true;
      c.batchPolicy = LinalgBatchPolicy::BATCHED;
      return c;
    }
    case LinalgOpKind::QR: {
      // helpers/cpu/qr.cpp qrSingle writes Q's first k columns and R's first k rows. Two native output shapes
      // are larger than that and keep unwritten elements, which no vendor can reproduce:
      //  - reduced with m < n: Q is m x n and R is n x n (columns/rows k..n-1 unwritten);
      //  - full with m > n: R is m x n (rows n..m-1 unwritten) and Q's extra columns are identity columns,
      //    not an orthogonal completion.
      if (!flags.fullMatrices && c.m < c.n) {
        c.reason = name + ": reduced QR of a wide matrix " + shapeText(a) +
                   " leaves native Q columns / R rows k..n-1 unwritten";
        return c;
      }
      if (flags.fullMatrices && c.m > c.n) {
        c.reason = name + ": full QR of a tall matrix " + shapeText(a) +
                   " leaves native R rows n..m-1 unwritten and completes Q with identity columns";
        return c;
      }
      c.factorRawBuffer = false;
      c.normalizeRSigns = true;
      c.workspaceQuery = true;
      return c;
    }
    case LinalgOpKind::SVD: {
      LinalgFlags f = flags;
      if (!f.computeUV) f.fullMatrices = false;
      c.flags = f;
      if (f.computeUV) {
        c.uCols = f.fullMatrices ? c.m : c.k;
        c.vCols = f.fullMatrices ? c.n : c.k;
      }
      c.factorRawBuffer = true;
      c.swapUV = true;
      c.workspaceQuery = true;
      return c;
    }
    case LinalgOpKind::SOLVE: {
      if (!square) {
        c.reason = name + ": coefficient matrix " + shapeText(a) + " is not square";
        return c;
      }
      if (inputShapes.size() < 2 || inputShapes[1].size() < 2) {
        c.reason = name + ": the right-hand side must be rank >= 2";
        return c;
      }
      const std::vector<LongType>& b = inputShapes[1];
      if (inputTypes.size() > 1 && inputTypes[1] != c.storage) {
        c.reason = name + ": right-hand side type " + DataTypeUtils::asString(inputTypes[1]) +
                   " differs from the matrix's " + DataTypeUtils::asString(c.storage);
        return c;
      }
      if (b[b.size() - 2] != c.n || !sameLeading(a, b, 2)) {
        c.reason = name + ": right-hand side " + shapeText(b) + " does not match " + shapeText(a);
        return c;
      }
      c.nrhs = b[b.size() - 1];
      // helpers/cpu/solve.cpp: with adjoint native factorizes A^T (adjointMatrix), whose column-major reading
      // is the raw row-major buffer; otherwise it factorizes A (a transposed copy). getrs then runs untransposed.
      c.factorRawBuffer = flags.adjoint;
      return c;
    }
    case LinalgOpKind::INVERSE:
    case LinalgOpKind::DETERMINANT:
    case LinalgOpKind::LOG_ABS_DETERMINANT: {
      if (!square) {
        c.reason = name + ": input " + shapeText(a) + " is not square";
        return c;
      }
      // native lup_ factorizes A itself
      c.factorRawBuffer = false;
      c.workspaceQuery = op == LinalgOpKind::INVERSE;  // getri
      return c;
    }
    case LinalgOpKind::LOGDET_CHOLESKY: {
      if (!square) {
        c.reason = name + ": input " + shapeText(a) + " is not square";
        return c;
      }
      // helpers/cpu/lup.cpp logdetFunctor_: cholesky_ of the matrix, then the log-sum of the factor's diagonal.
      c.vendorUplo = 'U';
      c.factorRawBuffer = true;
      return c;
    }
    case LinalgOpKind::LSTSQ: {
      // lstsq.cpp:46-55: both operands rank >= 2 with equal row counts; the batch walk of the two triangular solves
      // (allTensorsAlongDimension) pairs the leading axes one to one. The output is [.., n, nrhs] (:99-116).
      if (inputShapes.size() < 2 || inputShapes[1].size() < 2) {
        c.reason = name + ": the right-hand side must be rank >= 2";
        return c;
      }
      const std::vector<LongType>& b = inputShapes[1];
      if (b[b.size() - 2] != c.m || !sameLeading(a, b, 2)) {
        c.reason = name + ": right-hand side " + shapeText(b) + " does not match " + shapeText(a);
        return c;
      }
      c.nrhs = b[b.size() - 1];
      const std::vector<LongType>& x = outputShapes[0];
      if (!sameLeading(a, x, 2) || x[x.size() - 2] != c.n || x[x.size() - 1] != c.nrhs) {
        c.reason = name + ": output " + shapeText(x) + " is not the solution of " + shapeText(a) + " against " +
                   shapeText(b);
        return c;
      }
      // helpers/cpu/lstsq.cpp:109-131: the QR path factors A into an m x m Q and an m x n R with fullMatrices, then
      // back-solves the n unknowns against R's rows 0 .. n-1. qrSingle writes R's first min(m, n) rows only, so a
      // wide system reads rows the factorization never wrote.
      if (!flags.fast && c.m < c.n) {
        c.reason = name + ": the QR path of a wide system " + shapeText(a) +
                   " back-solves against R rows m..n-1, which native's qr never writes";
        return c;
      }
      c.factorRawBuffer = false;
      return c;
    }
    case LinalgOpKind::EIG: {
      if (a.size() != 2 || !square) {
        c.reason = name + ": input " + shapeText(a) + " is not a 2D square matrix";
        return c;
      }
      if (outputShapes.size() < 2 || outputShapes[0].size() != 2 || outputShapes[0][0] != c.n ||
          outputShapes[0][1] != 2 || outputShapes[1].size() != 3 || outputShapes[1][0] != c.n ||
          outputShapes[1][1] != c.n || outputShapes[1][2] != 2) {
        c.reason = name + ": outputs must have shapes [n, 2] and [n, n, 2]";
        return c;
      }
      c.factorRawBuffer = false;
      return c;
    }
    case LinalgOpKind::SQRTM: {
      if (!square) {
        c.reason = name + ": input " + shapeText(a) + " is not square";
        return c;
      }
      if (outputShapes[0] != a) {
        c.reason = name + ": output " + shapeText(outputShapes[0]) + " does not match input " + shapeText(a);
        return c;
      }
      c.factorRawBuffer = false;
      return c;
    }
    case LinalgOpKind::NONE: break;
  }
  c.reason = name + ": no LINALG op";
  return c;
}

}  // namespace kernelspec
}  // namespace sd
