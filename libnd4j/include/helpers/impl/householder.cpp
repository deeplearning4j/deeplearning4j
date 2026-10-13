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
// Created by Yurii Shyrma on 18.12.2017
//
#include <execution/Threads.h>
#include <helpers/householder.h>

#include <vector>

namespace sd {
namespace ops {
namespace helpers {

namespace {
// Reflector dot products accumulate in float for half/bfloat16/float and in double for double.
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

// Element stride of a rank-1 array or of a row/column vector view.
LongType reflectorTailStride(const NDArray& tail) {
  if (tail.rankOf() == 1) return tail.strideAt(0);
  return tail.sizeAt(0) == 1 ? tail.strideAt(1) : tail.strideAt(0);
}

// The reflector is v = [1; tail], so tail must hold reflectorLength - 1 elements.
void validateReflectorOperands(const NDArray& matrix, const NDArray& tail, const LongType reflectorLength) {
  if (matrix.rankOf() != 2)
    THROW_EXCEPTION("ops::helpers::Householder: reflector can only be applied to a rank-2 matrix!");
  if (reflectorLength <= 1) return;
  if (tail.dataType() != matrix.dataType())
    THROW_EXCEPTION("ops::helpers::Householder: reflector tail and matrix must have the same data type!");
  const bool vectorLike =
      tail.rankOf() == 1 || (tail.rankOf() == 2 && (tail.sizeAt(0) == 1 || tail.sizeAt(1) == 1));
  if (!vectorLike || tail.lengthOf() != reflectorLength - 1)
    THROW_EXCEPTION("ops::helpers::Householder: reflector tail must be a vector one element shorter than the reflected dimension!");
}

#ifdef SD_CUDA
// Keep the reflector on device using NDArray's native CUDA primitives. The flat-buffer CPU
// specialization below must not turn a CUDA SVD into host tensor arithmetic.
template <typename T>
void applyDeviceReflector(NDArray& matrix, NDArray& tail, const T coeff, const bool left) {
  const LongType length = matrix.sizeAt(left ? 0 : 1);
  if (length == 1) {
    NDArray* scaled = matrix * (static_cast<T>(1) - coeff);
    matrix.assign(scaled);
    delete scaled;
    return;
  }

  NDArray* first = left ? matrix({0, 1, 0, 0}, true) : matrix({0, 0, 0, 1}, true);
  NDArray* rest = left ? matrix({1, length, 0, 0}, true) : matrix({0, 0, 1, length}, true);
  NDArray* transposedTail = tail.transpose();
  NDArray& rowTail = tail.isColumnVector() ? *transposedTail : tail;
  NDArray& columnTail = tail.isColumnVector() ? tail : *transposedTail;

  NDArray* projection = left ? mmul(rowTail, *rest) : mmul(*rest, columnTail);
  NDArray* sum = *projection + *first;
  delete projection;
  NDArray* scaled = *sum * coeff;
  delete sum;
  NDArray* updatedFirst = *first - *scaled;
  first->assign(updatedFirst);
  delete updatedFirst;

  NDArray* outer = left ? mmul(columnTail, *scaled) : mmul(*scaled, rowTail);
  NDArray* updatedRest = *rest - *outer;
  rest->assign(updatedRest);
  delete updatedRest;
  delete outer;
  delete scaled;
  delete transposedTail;
  delete rest;
  delete first;
}
#endif
}  // namespace

//////////////////////////////////////////////////////////////////////////


//////////////////////////////////////////////////////////////////////////
template <typename T>
void Householder<T>::evalHHmatrixData(NDArray& x, NDArray& tail, T& coeff, T& normX) {
  // input validation
  if (x.rankOf() != 1 && !x.isScalar())
    THROW_EXCEPTION(
        "ops::helpers::Householder::evalHHmatrixData method: input array must have rank = 1 or to be scalar!");

  if (!x.isScalar() && x.lengthOf() != tail.lengthOf() + 1)
    THROW_EXCEPTION(
        "ops::helpers::Householder::evalHHmatrixData method: input tail vector must have length less than unity "
        "compared to input x vector!");

  const auto xLen = x.lengthOf();

  NDArray *xTail = xLen > 1 ? x({1, -1}) : nullptr;

  T tailXnorm;
  if (xLen > 1) {
    auto* tailNormPtr = xTail->reduceNumber(reduce::SquaredNorm);
    tailXnorm = tailNormPtr->t<T>(0);
    delete tailNormPtr;
  } else {
    tailXnorm = (T)0;
  }

  const auto xFirstElem = x.t<T>(0);

  if (tailXnorm <= DataTypeUtils::min<T>()) {
    normX = xFirstElem;
    coeff = (T)0.f;
    tail = (T)0.f;
  } else {
    normX = math::sd_sqrt<T, T>(xFirstElem * xFirstElem + tailXnorm);

    if (xFirstElem >= (T)0.f) normX = -normX;  // choose opposite sign to lessen roundoff error

    coeff = (normX - xFirstElem) / normX;
    T divisor = xFirstElem - normX;
    NDArray *tailAssign = (*xTail) / divisor;
    tail.assign(tailAssign);
    delete tailAssign;
  }

  if (xTail != nullptr) delete xTail;
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
void Householder<T>::evalHHmatrixDataI(NDArray& x, T& coeff, T& normX) {
  // input validation
  if (x.rankOf() != 1 && !x.isScalar())
    THROW_EXCEPTION(
        "ops::helpers::Householder::evalHHmatrixDataI method: input array must have rank = 1 or to be scalar!");

  int rows = (int)x.lengthOf() - 1;
  int num = 1;

  if (rows == 0) {
    rows = 1;
    num = 0;
  }

  NDArray *tailPtr = x({num, -1});
  NDArray tail = *tailPtr;
  delete tailPtr;

  evalHHmatrixData(x, tail, coeff, normX);
}

//////////////////////////////////////////////////////////////////////////
// matrix := (I - coeff * v * v^T) * matrix with v = [1; tail]: every column j gets
// s_j = coeff * (v . column_j) subtracted along v. Columns are independent, and tail never
// aliases matrix (callers pass a disjoint view or a separate array), so the update is in place.
template <typename T>
void Householder<T>::mulLeft(NDArray& matrix, NDArray& tail, const T coeff) {
  if (coeff == (T)0.f || matrix.lengthOf() == 0) return;

  using AccT = typename AccType<T>::type;
  const LongType rows = matrix.sizeAt(0);
  const LongType cols = matrix.sizeAt(1);
  validateReflectorOperands(matrix, tail, rows);

#ifdef SD_CUDA
  applyDeviceReflector(matrix, tail, coeff, true);
#else
  NDArray::preparePrimaryUse({&matrix}, {&tail}, true);
  T* m = matrix.bufferAsT<T>();
  const T* v = rows > 1 ? tail.bufferAsT<T>() : nullptr;
  const LongType rowStride = matrix.strideAt(0);
  const LongType colStride = matrix.strideAt(1);
  const LongType vStride = rows > 1 ? reflectorTailStride(tail) : 0;
  const AccT c = static_cast<AccT>(coeff);

  // Row-outer traversal over a column chunk keeps C-order rows contiguous; each column's
  // dot product is still summed in row order, so results do not depend on the chunking.
  auto func = PRAGMA_THREADS_FOR {
    std::vector<AccT> dots(stop - start);
    for (auto j = start; j < stop; j++) dots[j - start] = static_cast<AccT>(m[j * colStride]);
    for (LongType i = 1; i < rows; i++) {
      const AccT vi = static_cast<AccT>(v[(i - 1) * vStride]);
      const T* row = m + i * rowStride;
      for (auto j = start; j < stop; j++) dots[j - start] += vi * static_cast<AccT>(row[j * colStride]);
    }
    for (auto j = start; j < stop; j++) {
      dots[j - start] *= c;
      m[j * colStride] = static_cast<T>(static_cast<AccT>(m[j * colStride]) - dots[j - start]);
    }
    for (LongType i = 1; i < rows; i++) {
      const AccT vi = static_cast<AccT>(v[(i - 1) * vStride]);
      T* row = m + i * rowStride;
      for (auto j = start; j < stop; j++)
        row[j * colStride] = static_cast<T>(static_cast<AccT>(row[j * colStride]) - vi * dots[j - start]);
    }
  };
  samediff::Threads::parallel_for(func, 0, cols);

  NDArray::registerPrimaryUse({&matrix}, {&tail});
#endif
}

//////////////////////////////////////////////////////////////////////////
// matrix := matrix * (I - coeff * v * v^T) with v = [1; tail]: every row r gets
// s_r = coeff * (row_r . v) subtracted along v^T. Rows are independent and updated in place.
template <typename T>
void Householder<T>::mulRight(NDArray& matrix, NDArray& tail, const T coeff) {
  if (coeff == (T)0.f || matrix.lengthOf() == 0) return;

  using AccT = typename AccType<T>::type;
  const LongType rows = matrix.sizeAt(0);
  const LongType cols = matrix.sizeAt(1);
  validateReflectorOperands(matrix, tail, cols);

#ifdef SD_CUDA
  applyDeviceReflector(matrix, tail, coeff, false);
#else
  NDArray::preparePrimaryUse({&matrix}, {&tail}, true);
  T* m = matrix.bufferAsT<T>();
  const T* v = cols > 1 ? tail.bufferAsT<T>() : nullptr;
  const LongType rowStride = matrix.strideAt(0);
  const LongType colStride = matrix.strideAt(1);
  const LongType vStride = cols > 1 ? reflectorTailStride(tail) : 0;
  const AccT c = static_cast<AccT>(coeff);

  auto func = PRAGMA_THREADS_FOR {
    for (auto r = start; r < stop; r++) {
      T* row = m + r * rowStride;
      AccT s = static_cast<AccT>(row[0]);
      for (LongType j = 1; j < cols; j++)
        s += static_cast<AccT>(row[j * colStride]) * static_cast<AccT>(v[(j - 1) * vStride]);
      s *= c;
      row[0] = static_cast<T>(static_cast<AccT>(row[0]) - s);
      for (LongType j = 1; j < cols; j++)
        row[j * colStride] =
            static_cast<T>(static_cast<AccT>(row[j * colStride]) - s * static_cast<AccT>(v[(j - 1) * vStride]));
    }
  };
  samediff::Threads::parallel_for(func, 0, rows);

  NDArray::registerPrimaryUse({&matrix}, {&tail});
#endif
}

BUILD_SINGLE_TEMPLATE( class Householder, , SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
