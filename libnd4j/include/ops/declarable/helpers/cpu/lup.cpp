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
#include <array/NDArrayFactory.h>
#include <execution/Threads.h>
#include <graph/kernelspec/LinalgContract.h>
#include <helpers/MmulHelper.h>
#include <ops/op_types.h>
#include <ops/declarable/helpers/top_k.h>
#include <system/env_functions.h>

#include <vector>
#if NOT_EXCLUDED(OP_lup)
namespace sd {
namespace ops {
namespace helpers {

template <typename T>
static void swapRows_(NDArray* matrix, sd::LongType theFirst, sd::LongType theSecond) {
  if (theFirst != theSecond)
    for (sd::LongType i = 0; i < matrix->columns(); i++) {
      math::sd_swap(matrix->r<T>(theFirst, i), matrix->r<T>(theSecond, i));
    }
}
BUILD_SINGLE_TEMPLATE( void swapRows_, (NDArray * matrix, sd::LongType theFirst, sd::LongType theSecond), SD_FLOAT_TYPES);

template <typename T>
static void swapRows(T* matrixBuf, sd::LongType const* matrixShape, sd::LongType theFirst, sd::LongType theSecond) {
  if (theFirst != theSecond) {
    auto n = shape::sizeAt(matrixShape, static_cast<sd::LongType>(-1));

    auto loop = PRAGMA_THREADS_FOR {
      for (auto i = start; i < stop; i++) {
        sd::LongType theFirstPos[] = {theFirst, i};
        sd::LongType theSecondPos[] = {theSecond, i};

        sd::LongType theFirstIndex;
        COORDS2INDEX(shape::rank(matrixShape), shape::stride(matrixShape), theFirstPos, theFirstIndex);

        sd::LongType theSecondIndex;
        COORDS2INDEX(shape::rank(matrixShape), shape::stride(matrixShape), theSecondPos, theSecondIndex);

        math::sd_swap(matrixBuf[theFirstIndex], matrixBuf[theSecondIndex]);
      }
    };

    samediff::Threads::parallel_tad(loop, 0, n, 1);
  }
}

void swapRows(NDArray* matrix, sd::LongType theFirst, sd::LongType theSecond) {
  BUILD_SINGLE_SELECTOR(matrix->dataType(), swapRows_, (matrix, theFirst, theSecond), SD_FLOAT_TYPES);
}

template <typename T>
static void invertLowerMatrix_(NDArray* inputMatrix, NDArray* invertedMatrix) {
  sd::LongType n = inputMatrix->rows();
  invertedMatrix->setIdentity();

  if (inputMatrix->isIdentityMatrix()) return;

  auto invertDiagonals = PRAGMA_THREADS_FOR {
    for (sd::LongType i = start; i < stop; i += increment) invertedMatrix->r<T>(i, i) /= inputMatrix->t<T>(i, i);
  };

  auto invertSubDiagonals = PRAGMA_THREADS_FOR {
    for (sd::LongType i = start; i < stop; i += increment)
      invertedMatrix->r<T>(i, i - 1) -=
          (inputMatrix->t<T>(i, i - 1) * invertedMatrix->t<T>(i - 1, i - 1) / inputMatrix->t<T>(i, i));
  };

  samediff::Threads::parallel_for(invertDiagonals, 0, n, 1);
  samediff::Threads::parallel_for(invertSubDiagonals, 1, n, 1);

  for (sd::LongType i = 1; i < n; i++) {
    for (sd::LongType j = 0; j < i - 1; j++)
      for (sd::LongType k = j; k < i; k++)
        invertedMatrix->r<T>(i, j) -=
            ((invertedMatrix->t<T>(k, j) * inputMatrix->t<T>(i, k) / inputMatrix->t<T>(i, i)));
  }
}

BUILD_SINGLE_TEMPLATE( void invertLowerMatrix_, (NDArray * inputMatrix, NDArray* invertedMatrix);
                      , SD_FLOAT_TYPES);

void invertLowerMatrix(NDArray* inputMatrix, NDArray* invertedMatrix) {
  BUILD_SINGLE_SELECTOR(inputMatrix->dataType(), invertLowerMatrix_, (inputMatrix, invertedMatrix), SD_FLOAT_TYPES);
}

template <typename T>
static void _invertUpperMatrix(NDArray* inputMatrix, NDArray* invertedMatrix) {
  sd::LongType n = inputMatrix->rows();
  invertedMatrix->setIdentity();

  if (inputMatrix->isIdentityMatrix()) {  // the inverse for I is I
    return;
  }

  auto invertDiagonals = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; i += increment) invertedMatrix->r<T>(i, i) /= inputMatrix->t<T>(i, i);
  };

  // PRAGMA_OMP_PARALLEL_FOR_IF(n > Environment::getInstance().elementwiseThreshold())
  auto invertUpDiagonals = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; i += increment)
      invertedMatrix->r<T>(i, i + 1) -=
          (inputMatrix->t<T>(i, i + 1) * invertedMatrix->t<T>(i + 1, i + 1) / inputMatrix->t<T>(i, i));
  };

  samediff::Threads::parallel_for(invertDiagonals, 0, n, 1);
  samediff::Threads::parallel_for(invertUpDiagonals, 0, n - 1, 1);

  for (auto i = n - 2; i >= 0; i--) {
    for (auto j = i + 2; j < n; j++)
      for (auto k = i + 1; k <= j; k++)
        invertedMatrix->r<T>(i, j) -=
            ((invertedMatrix->t<T>(k, j) * inputMatrix->t<T>(i, k) / inputMatrix->t<T>(i, i)));
  }
}

BUILD_SINGLE_TEMPLATE( void _invertUpperMatrix, (NDArray * inputMatrix, NDArray* invertedMatrix);
                      , SD_FLOAT_TYPES);

void invertUpperMatrix(NDArray* inputMatrix, NDArray* invertedMatrix) {
  BUILD_SINGLE_SELECTOR(inputMatrix->dataType(), _invertUpperMatrix, (inputMatrix, invertedMatrix), SD_FLOAT_TYPES);
}

template <typename T, typename I>
static NDArray lup_(LaunchContext* context, NDArray* input, NDArray* compound, NDArray* permutation) {
  const sd::LongType rowNum = input->rows();
  const sd::LongType columnNum = input->columns();

  // FIXED: Use stack allocation instead of heap to avoid memory leak
  NDArray determinant(DataTypeUtils::fromT<T>(), context, true);  // scalar initialized to 0
  determinant.r<T>(0) = static_cast<T>(1.f);                      // set value to 1
  // BUGFIX: Do NOT use copy constructor (creates a VIEW sharing input's buffer).
  // NDArray(input, false, context) also shared input's buffer until that constructor was fixed to allocate.
  // Both caused setIdentity() to corrupt input before LUP decomposition started.
  // Instead create independent arrays with their own buffers and copy data explicitly.
  auto* compoundMatrixPtr = NDArrayFactory::create('c', {rowNum, columnNum}, DataTypeUtils::fromT<T>(), context);
  compoundMatrixPtr->assign(input);
  NDArray& compoundMatrix = *compoundMatrixPtr;
  auto* permutationMatrixPtr = NDArrayFactory::create('c', {rowNum, columnNum}, DataTypeUtils::fromT<T>(), context);
  NDArray& permutationMatrix = *permutationMatrixPtr;
  permutationMatrix.setIdentity();

  T pivotValue;  // = T(0.0);
  sd::LongType pivot;     // = -1;
  sd::LongType swapCount = 0;

  for (sd::LongType i = 0; i < rowNum; i++) {
    pivotValue = T(0.0);
    pivot = -1;
    for (sd::LongType rowCounter = i; rowCounter < rowNum; rowCounter++) {
      if (sd::math::sd_abs<T,T>(compoundMatrix.t<T>(rowCounter, i)) > pivotValue) {
        pivotValue = sd::math::sd_abs<T,T>(compoundMatrix.t<T>(rowCounter, i));
        pivot = rowCounter;
      }
    }

    if (pivotValue > DataTypeUtils::min<T>()) {
      swapRows(&compoundMatrix, pivot, i);
      swapRows(&permutationMatrix, pivot, i);
      if (pivot != i) swapCount++;

      for (sd::LongType j = i + 1; j < rowNum; j++) {
        compoundMatrix.r<T>(j, i) /= compoundMatrix.t<T>(i, i);
        for (sd::LongType k = i + 1; k < rowNum; k++) {
          compoundMatrix.r<T>(j, k) -= compoundMatrix.t<T>(j, i) * compoundMatrix.t<T>(i, k);
        }
      }
    }
  }

  T detValue = determinant.t<T>(0);
  for (sd::LongType e = 0; e < rowNum; e++) {
    detValue *= compoundMatrix.t<T>(e, e);
  }
  if (swapCount % 2)  {
    detValue = -detValue;
  }
  determinant.r<T>(0) = detValue;
  determinant.tickWriteHost();
  determinant.syncToDevice();
  if (compound != nullptr) compound->assign(&compoundMatrix);
  if (permutation != nullptr) {
    auto permutaionVector = NDArrayFactory::create('c', {rowNum}, DataTypeUtils::fromT<I>(), input->getContext());
    for (auto i = 0; i < rowNum; i++) {
      for (auto j = 0; j < columnNum; j++) {
        if (permutationMatrix.t<T>(i, j) != 0) {
          permutaionVector->template r<I>(i) = j;
        }
      }
    }
    if (permutationMatrix.isSameShape(permutation))
      permutation->assign(&permutationMatrix);
    else if (permutation->isSameShape(permutaionVector)) {
      permutation->assign(permutaionVector);
    }
    delete permutaionVector;
  }
  delete compoundMatrixPtr;
  delete permutationMatrixPtr;
  return determinant;  // FIXED: Return stack-allocated object instead of dereferencing pointer
}

BUILD_DOUBLE_TEMPLATE( NDArray lup_,
                      (LaunchContext * context, NDArray* input, NDArray* output, NDArray* permutation), SD_FLOAT_TYPES,
                      SD_INDEXING_TYPES);
/*
 * lu decomposition with naive algorithm with partial pivoting
 * */
template <typename T, typename I>
static I argmaxCol(I column, T* compoundBuffer, sd::LongType const* compoundShape) {
  auto rowNum = shape::sizeAt(compoundShape, static_cast<sd::LongType>(0));
  sd::LongType xInitial[] = {column, column};
  sd::LongType xInitialIndex;
  COORDS2INDEX(shape::rank(compoundShape), shape::stride(compoundShape), xInitial, xInitialIndex);
  auto maxValue = T(0);
  auto result = -1;
  auto start = column;
  auto stop = rowNum;
  auto increment = 1;
  for (auto rowCounter = start; rowCounter < stop; rowCounter++) {
    sd::LongType xPos[] = {rowCounter, column};
    sd::LongType xIndex;
    COORDS2INDEX(shape::rank(compoundShape), shape::stride(compoundShape), xPos, xIndex);
    if (sd::math::sd_abs<T,T>(compoundBuffer[xIndex]) > maxValue) {
      maxValue = sd::math::sd_max(maxValue, sd::math::sd_abs<T,T>(compoundBuffer[xIndex]));
      result = rowCounter;
    }
  }

  return result;
}

template <typename T>
void processColumns(sd::LongType currentRow, sd::LongType rowNum, T* compoundBuf, sd::LongType const* compoundShape) {
  sd::LongType xDiag[] = {currentRow, currentRow};
  sd::LongType diagIndex;
  COORDS2INDEX(shape::rank(compoundShape), shape::stride(compoundShape), xDiag, diagIndex);
  auto loop = PRAGMA_THREADS_FOR {
    for (auto j = start; j < stop; j++) {
      sd::LongType xRow[] = {j, currentRow};
      sd::LongType rowIndex;
      COORDS2INDEX(shape::rank(compoundShape), shape::stride(compoundShape), xRow, rowIndex);
      compoundBuf[rowIndex] /= compoundBuf[diagIndex];  // output->t<T>(i, i);
      for (sd::LongType k = currentRow + 1; k < rowNum; k++) {
        sd::LongType yRow[] = {j, k};
        sd::LongType yCol[] = {currentRow, k};
        sd::LongType rowIndexY, colIndex;
        COORDS2INDEX(shape::rank(compoundShape), shape::stride(compoundShape), yRow, rowIndexY);
        COORDS2INDEX(shape::rank(compoundShape), shape::stride(compoundShape), yCol, colIndex);
        compoundBuf[rowIndexY] -= compoundBuf[rowIndex] * compoundBuf[colIndex];
      }
    }
  };
  samediff::Threads::parallel_tad(loop, currentRow + 1, rowNum, 1);
}

template <typename T>
static void doolitleLU(LaunchContext* context, NDArray* compound, sd::LongType rowNum) {
  auto input = compound->dup();
  compound->nullify();
  // The dot products accumulate in the framework accumulator of T (an integer sum truncated every product).
  using AccT = typename simdOps::AggregateType<T>::type;

  // Decomposing matrix into Upper and Lower
  // triangular matrix
  for (sd::LongType i = 0; i < rowNum; i++) {
    // Upper Triangular
    for (sd::LongType k = i; k < rowNum; k++) {
      // Summation of L(i, j) * U(j, k)
      AccT sum = static_cast<AccT>(0);
      for (sd::LongType j = 0; j < i; j++)
        sum += static_cast<AccT>(compound->t<T>(i, j)) * static_cast<AccT>(compound->t<T>(j, k));

      // Evaluating U(i, k)
      compound->r<T>(i, k) = static_cast<T>(static_cast<AccT>(input->t<T>(i, k)) - sum);
    }

    // Lower Triangular
    for (sd::LongType k = i + 1; k < rowNum; k++) {
      // Summation of L(k, j) * U(j, i)
      AccT sum = static_cast<AccT>(0);
      for (sd::LongType j = 0; j < i; j++)
        sum += static_cast<AccT>(compound->t<T>(k, j)) * static_cast<AccT>(compound->t<T>(j, i));

      // Evaluating L(k, i)
      compound->r<T>(k, i) =
          static_cast<T>((static_cast<AccT>(input->t<T>(k, i)) - sum) / static_cast<AccT>(compound->t<T>(i, i)));
    }
  }
  delete input;  // Clean up duped array
}

template <typename T, typename I>
static void luNN_(LaunchContext* context, NDArray* compound, NDArray* permutation, sd::LongType rowNum) {
  if (permutation) {  // LUP algorithm
    // Initialize permutation array
    permutation->linspace(0);

    // Cache all buffers and shape data upfront
    auto permutationBuf = permutation->bufferAsT<I>();
    auto compoundBuf = compound->bufferAsT<T>();
    auto compoundShape = compound->shapeInfo();
    auto permutationShape = permutation->shapeInfo();

    // Cache shape-related values outside the main loop
    const int permRank = shape::rank(permutationShape);
    const sd::LongType* permShape = shape::shapeOf(permutationShape);
    const sd::LongType* permStride = shape::stride(permutationShape);

    // Main LU decomposition loop
    for (sd::LongType i = 0; i < rowNum - 1; i++) {
      auto pivotIndex = argmaxCol(i, compoundBuf, compoundShape);
      // LINALG SINGULAR_CONTINUES (kernelspec/LinalgContract.h), LAPACK getrf's rule: a column that is
      // exactly zero at and below the diagonal gets no row exchange and no scaling -- U_ii = 0, the L
      // column stays zero and the trailing update it would apply is zero -- and the factorization goes on.
      if (pivotIndex < 0) continue;

      // Use cached shape values for coordinate transforms
      sd::LongType firstIndexCoords[SD_MAX_RANK];
      sd::LongType secondIndexCoords[SD_MAX_RANK];
      sd::LongType firstIndex;
      sd::LongType secondIndex;

      // Transform coordinates using cached shape data
      INDEX2COORDS(i, permRank, permShape, firstIndexCoords);
      COORDS2INDEX(permRank, permStride, firstIndexCoords, firstIndex);

      INDEX2COORDS(pivotIndex, permRank, permShape, secondIndexCoords);
      COORDS2INDEX(permRank, permStride, secondIndexCoords, secondIndex);

      // Perform the swaps
      math::sd_swap(permutationBuf[firstIndex], permutationBuf[secondIndex]);
      swapRows(compoundBuf, compoundShape, i, pivotIndex);

      // Process remaining columns
      processColumns(i, rowNum, compoundBuf, compoundShape);
    }
  } else {  // Doolitle algorithm with LU decomposition
    doolitleLU<T>(context, compound, rowNum);
  }
}
template <typename T, typename I>
static void lu_(LaunchContext* context, NDArray* input, NDArray* output, NDArray* permutationVectors) {
  auto n = input->sizeAt(-1);

  output->assign(input);  // copy input data to output

  // For unbatched (2D) inputs, allTensorsAlongDimension({-2,-1}) produces rank-0 TADs
  // which breaks coordinate-based indexing in luNN_. Process the single matrix directly.
  if (input->rankOf() == 2) {
    luNN_<T, I>(context, output, permutationVectors, n);
    return;
  }

  ResultSet outputs = output->allTensorsAlongDimension({-2, -1});
  ResultSet permutations;
  // One pivot vector per matrix: split along the last axis named by index. A lone {-1} is the
  // TAD helper's "all dimensions" sentinel and would return the whole [..., n] array as one TAD.
  if (permutationVectors) {
    permutations = permutationVectors->allTensorsAlongDimension(
        {static_cast<sd::LongType>(permutationVectors->rankOf()) - 1});
  }

  auto loop = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; i++) {
      luNN_<T, I>(context, outputs.at(i), permutationVectors ? permutations.at(i) : nullptr, n);
    }
  };
  samediff::Threads::parallel_for(loop, 0, outputs.size(), 1);
}

void lu(LaunchContext* context, NDArray* input, NDArray* output, NDArray* permutation) {
  BUILD_DOUBLE_SELECTOR(input->dataType(), permutation ? permutation->dataType() : DataType::INT32, lu_,
                        (context, input, output, permutation), SD_FLOAT_TYPES, SD_INDEXING_TYPES);
}



template <typename T>
static sd::Status determinant_(LaunchContext* context, NDArray* input, NDArray* output) {
  sd::LongType n = input->sizeAt(-1);
  sd::LongType n2 = n * n;

  auto matrix =
      NDArrayFactory::create(input->ordering(), {n, n}, input->dataType(), context);

  for (sd::LongType e = 0; e < output->lengthOf(); e++) {
    for (sd::LongType k = e * n2, row = 0; k < (e + 1) * n2; ++k, ++row) matrix->r<T>(row) = input->t<T>(k);
    matrix->tickWriteHost();
    matrix->syncToDevice();

    // Compute determinant using LU decomposition
    T determinant = static_cast<T>(1.0);
    NDArray compoundMatrix = *matrix;
    sd::LongType swapCount = 0;

    for (sd::LongType i = 0; i < n; i++) {
      T pivotValue = T(0.0);
      sd::LongType pivot = -1;
      for (sd::LongType rowCounter = i; rowCounter < n; rowCounter++) {
        if (sd::math::sd_abs<T,T>(compoundMatrix.t<T>(rowCounter, i)) > pivotValue) {
          pivotValue = sd::math::sd_abs<T,T>(compoundMatrix.t<T>(rowCounter, i));
          pivot = rowCounter;
        }
      }

      if (pivotValue > DataTypeUtils::min<T>()) {
        if (pivot != i) {
          swapRows(&compoundMatrix, pivot, i);
          swapCount++;
        }

        for (sd::LongType j = i + 1; j < n; j++) {
          compoundMatrix.r<T>(j, i) /= compoundMatrix.t<T>(i, i);
          for (sd::LongType k = i + 1; k < n; k++) {
            compoundMatrix.r<T>(j, k) -= compoundMatrix.t<T>(j, i) * compoundMatrix.t<T>(i, k);
          }
        }
      }
    }

    for (sd::LongType e2 = 0; e2 < n; e2++) {
      determinant *= compoundMatrix.t<T>(e2, e2);
    }
    if (swapCount % 2) {
      determinant = -determinant;
    }

    output->r<T>(e) = determinant;
  }
  output->tickWriteHost();
  output->syncToDevice();
  delete matrix;

  return sd::Status::OK;
}

sd::Status determinant(sd::LaunchContext* context, NDArray* input, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), return determinant_, (context, input, output), SD_FLOAT_TYPES);
}

template <typename T>
sd::Status logAbsDeterminant_(LaunchContext* context, NDArray* input, NDArray* output) {
  sd::LongType n = input->sizeAt(-1);
  sd::LongType n2 = n * n;

  NDArray *matrix =
      NDArrayFactory::create(input->ordering(), {n, n}, input->dataType(), context);  //, block.getWorkspace());
  NDArray *compound = NDArrayFactory::create('c', {n, n}, input->dataType(), context);
  using AccT = typename simdOps::AggregateType<T>::type;
  for (sd::LongType e = 0; e < output->lengthOf(); e++) {
    for (sd::LongType k = e * n2, row = 0; k < (e + 1) * n2; ++k, ++row) {
      matrix->r<T>(row) = input->t<T>(k);
    }
    matrix->tickWriteHost();
    matrix->syncToDevice();
    lup_<T, sd::LongType>(context, matrix, compound, (NDArray*)nullptr);
    // log |det| = sum log |U_ii|: no product to overflow or underflow, and a singular matrix gives -inf. Every
    // output element is written.
    AccT logAbsDet = static_cast<AccT>(0);
    for (sd::LongType k = 0; k < n; k++) {
      const AccT u = static_cast<AccT>(compound->t<T>(k, k));
      // a zero pivot is a singular matrix: log |det| = -inf (sd_log takes log 0 as log epsilon)
      if (u == static_cast<AccT>(0)) {
        logAbsDet = -DataTypeUtils::infinityOrMax<AccT>();
        break;
      }
      logAbsDet += sd::math::sd_log<AccT, AccT>(sd::math::sd_abs<AccT, AccT>(u));
    }
    output->r<T>(e) = static_cast<T>(logAbsDet);
  }
  output->tickWriteHost();
  output->syncToDevice();

  delete matrix;
  delete compound;
  return sd::Status::OK;
}

sd::Status logAbsDeterminant(sd::LaunchContext* context, NDArray* input, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), return logAbsDeterminant_, (context, input, output), SD_FLOAT_TYPES);
}

template <typename T>
static sd::Status inverse_(LaunchContext* context, NDArray* input, NDArray* output) {
  auto n = input->sizeAt(-1);
  auto n2 = n * n;
  auto totalCount = output->lengthOf() / n2;
  float zerof = 0.f;

  // matrix_inverse is declared in-place capable (output may alias input's buffer).
  // Snapshot every input element into an independent array before any write to
  // output: zero-filling output below would otherwise clobber input first and the
  // per-matrix copy loop further down would read back zeros instead of the real
  // matrix contents. Always copy (rather than only when aliasing is detected) so
  // correctness does not depend on being able to prove non-aliasing from pointers.
  NDArray* inputSnapshot = input->dup();

  output->assign(zerof);  // fill up output tensor with zeros
  auto matrix = NDArrayFactory::create('c', {n, n}, DataTypeUtils::fromT<T>(), context);
  auto compound = NDArrayFactory::create('c', {n, n}, DataTypeUtils::fromT<T>(), context);
  auto permutation = NDArrayFactory::create('c', {n, n}, DataTypeUtils::fromT<T>(), context);
  auto lowerMatrix = NDArrayFactory::create('c', {n, n}, DataTypeUtils::fromT<T>(), context);
  auto upperMatrix = NDArrayFactory::create('c', {n, n}, DataTypeUtils::fromT<T>(), context);
  float zero = 0.f;
  for (sd::LongType e = 0; e < totalCount; e++) {
    if (e) matrix->assign(zero);

    for (sd::LongType k = e * n2, row = 0; k < (e + 1) * n2; k++) {
      matrix->template r<T>(row++) = inputSnapshot->template t<T>(k);
    }
    matrix->tickWriteHost();
    matrix->syncToDevice();
    lup_<T, sd::LongType>(context, matrix, compound, permutation);

    // LINALG SINGULAR_NAN_INVERSE (kernelspec/LinalgContract.h): singular under the region's one rule
    // (linalgFactorsSingular: a negligible pivot; lup_ skips eliminating with such a pivot -- the determinant's
    // size says nothing about it, 0.1 * I of size 8 has determinant 1e-8 and an exact inverse). That matrix's
    // inverse is all NaN, the rest of the batch is inverted, and the status stays OK: the CUDA path reads the
    // same fact on the device and cannot return a host status without a synchronization.
    if (kernelspec::linalgFactorsSingular(compound->template bufferAsT<T>(), n)) {
      for (sd::LongType k = e * n2; k < (e + 1) * n2; k++)
        output->template r<T>(k) = kernelspec::linalgSingularInverseValue<T>();
      continue;
    }
    lowerMatrix->setIdentity();     // set up L to identity matrix
    for (sd::LongType k = 1; k < n; k++) {  // and then put all values under main diagonal on to it
      for (sd::LongType j = 0; j < k; j++) lowerMatrix->template r<T>(k, j) = compound->template t<T>(k, j);
    }
    upperMatrix->setIdentity();     // set up U to identity matrix
    for (sd::LongType k = 0; k < n; k++) {  // and then put all values on or above main diagonal on to it
      for (sd::LongType j = k; j < n; j++) upperMatrix->template r<T>(k, j) = compound->template t<T>(k, j);
    }
    invertUpperMatrix(upperMatrix, matrix);

    invertLowerMatrix(lowerMatrix, upperMatrix);

    sd::MmulHelper::mmul(matrix, upperMatrix, compound, 1.0, 0.0);
    sd::MmulHelper::mmul(compound, permutation, matrix, 1.0, 0.0);
    for (sd::LongType k = e * n2, row = 0; k < (e + 1) * n2; k++) {
      output->r<T>(k) = matrix->template t<T>(row++);
    }
  }
  output->tickWriteHost();
  output->syncToDevice();

  delete matrix;
  delete compound;
  delete permutation;
  delete upperMatrix;
  delete lowerMatrix;
  delete inputSnapshot;

  return sd::Status::OK;
}

template <typename T>
static sd::Status lowerInverse_(LaunchContext* context, NDArray* input, NDArray* output) {
  auto n = input->sizeAt(-1);
  auto n2 = n * n;
  auto totalCount = output->lengthOf() / n2;
  float zero = 0.f;
  output->assign(zero);  // fill up output tensor with zeros
  auto matrix = NDArrayFactory::create('c', {n, n}, DataTypeUtils::fromT<T>(), context);
  auto compound = NDArrayFactory::create('c', {n, n}, DataTypeUtils::fromT<T>(), context);
  auto permutation = NDArrayFactory::create('c', {n, n}, DataTypeUtils::fromT<T>(), context);
  auto lowerMatrix = NDArrayFactory::create('c', {n, n}, DataTypeUtils::fromT<T>(), context);
  auto upperMatrix = NDArrayFactory::create('c', {n, n}, DataTypeUtils::fromT<T>(), context);
  for (sd::LongType e = 0; e < totalCount; e++) {
    if (e) matrix->assign(zero);

    for (sd::LongType k = e * n2, row = 0; k < (e + 1) * n2; k++) {
      matrix->template r<T>(row++) = input->template t<T>(k);
    }
    matrix->tickWriteHost();
    matrix->syncToDevice();
    T det = T(1.f);
    for (sd::LongType i = 0; i < n; i++) {
      det *= matrix->template t<T>(i, i);
    }

    if (sd::math::sd_abs<T,T>(det) < T(0.000001)) {
      sd_printf("matrix_inverse: The matrix %i has no inverse due determinant is %lf. Quitting...\n", (int)e, (double)det);
      delete matrix;
      delete compound;
      delete permutation;
      delete upperMatrix;
      delete lowerMatrix;
      return sd::Status::VALIDATION;
    }
    lowerMatrix->nullify();
    invertLowerMatrix(matrix, lowerMatrix);

    for (sd::LongType k = e * n2, row = 0; k < (e + 1) * n2; k++) {
      output->r<T>(k) = lowerMatrix->template t<T>(row++);
    }
  }
  output->tickWriteHost();
  output->syncToDevice();

  delete matrix;
  delete compound;
  delete permutation;
  delete upperMatrix;
  delete lowerMatrix;

  return sd::Status::OK;
}

template <typename T>
static sd::Status upperInverse_(LaunchContext* context, NDArray* input, NDArray* output) {
  output->nullify();  // fill up output tensor with zeros

  // For unbatched (2D) inputs, allTensorsAlongDimension({-2,-1}) produces rank-0 TADs.
  if (input->rankOf() == 2) {
    invertUpperMatrix(input, output);
    return sd::Status::OK;
  }

  auto inputPart = input->allTensorsAlongDimension({-2, -1});
  auto outputPart = output->allTensorsAlongDimension({-2, -1});
  auto totalCount = outputPart.size();
  for (sd::LongType e = 0; e < totalCount; e++) {
    invertUpperMatrix(inputPart.at(e), outputPart.at(e));
  }
  return sd::Status::OK;
}

sd::Status inverse(sd::LaunchContext* context, NDArray* input, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), return inverse_, (context, input, output), SD_FLOAT_TYPES);
}

sd::Status lowerInverseFunctor(sd::LaunchContext* context, NDArray* input, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), return lowerInverse_, (context, input, output), SD_FLOAT_TYPES);
}

sd::Status upperInverseFunctor(sd::LaunchContext* context, NDArray* input, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), return upperInverse_, (context, input, output), SD_FLOAT_TYPES);
}

template <typename T>
static bool checkCholeskyInput_(sd::LaunchContext* context, NDArray * input) {
  // For unbatched (2D) inputs, process directly to avoid rank-0 TAD issues
  auto checkMatrix = [&](NDArray* thisMatrix) -> bool {
    for (sd::LongType r = 0; r < thisMatrix->rows(); r++)
      for (sd::LongType c = 0; c < thisMatrix->columns(); c++)
        if (sd::math::sd_abs<T,T>(thisMatrix->t<T>(r, c) - thisMatrix->t<T>(c, r)) >
            DataTypeUtils::min<T>())
          return false;

    NDArray *output = NDArrayFactory::create<T>(static_cast<T>(0.), context);
    if (sd::Status::OK != determinant(context, thisMatrix, output)) { delete output; return false; }
    if (output->t<T>(0) <= T(0)) { delete output; return false; }
    // the inverse goes to an array of its own: the copy constructor would give a view of the matrix,
    // and inverse() zero-fills its output before reading the input, so a shared buffer would corrupt
    // thisMatrix before computing. Only the shape matters here -- inverse() overwrites every element,
    // so there is no need to copy thisMatrix's values into reversedMatrix the way dup() would.
    NDArray reversedMatrix(thisMatrix->shapeInfo(), false, context);
    bool positive = sd::Status::OK == inverse(context, thisMatrix, &reversedMatrix) &&
                    sd::Status::OK == determinant(context, &reversedMatrix, output) &&
                    output->t<T>(0) > T(0);
    delete output;
    return positive;
  };

  if (input->rankOf() == 2) {
    return checkMatrix(input);
  }

  ResultSet lastMatrixList = input->allTensorsAlongDimension({input->rankOf() - 2, input->rankOf() - 1});
  for (sd::LongType i = 0; i < lastMatrixList.size(); i++) {
    if (!checkMatrix(lastMatrixList.at(i))) return false;
  }

  return true;
}

bool checkCholeskyInput(sd::LaunchContext* context, NDArray * input) {
  BUILD_SINGLE_SELECTOR(input->dataType(), return checkCholeskyInput_, (context, input), SD_FLOAT_TYPES);
}

template <typename T>
sd::Status cholesky_(LaunchContext* context, NDArray* input, NDArray* output, bool inplace) {
  // The LINALG work type (kernelspec::linalgWorkType): 16-bit (and FP8) storage factorizes in FLOAT32 -- the
  // policy native CUDA applies (helpers/cuda/lup.cu cholesky_) -- FLOAT32 / DOUBLE as stored. Computing in the
  // storage type made the positive-definiteness decision, and every L entry, at 8- or 11-bit precision.
  using W = typename simdOps::AggregateType<T>::type;
  auto n = input->sizeAt(-1);
  auto n2 = n * n;
  auto totalCount = output->lengthOf() / n2;
  float zero = 0.f;
  if (!inplace) output->assign(zero);  // fill up output tensor with zeros only inplace=false

  // Host work buffers: each matrix is read whole before its output is written, so an in-place call (output
  // aliasing input) stays correct.
  std::vector<W> matrix(n2);
  std::vector<W> lower(n2);
  std::vector<T> result(n2);

  for (sd::LongType e = 0; e < totalCount; e++) {
    for (sd::LongType k = e * n2, l = 0; k < (e + 1) * n2; k++) matrix[l++] = static_cast<W>(input->t<T>(k));
    lower.assign(n2, static_cast<W>(0));

    // The LINALG contract (kernelspec/LinalgContract.h): only A's lower triangle (and diagonal) is read,
    // the triangle cuSOLVER/LAPACK potrf read through the row-major == column-major-upper flip; a matrix
    // that is not positive definite (a radicand <= 0 or NaN, LAPACK info > 0) yields a NaN lower
    // triangle and a zero strict upper triangle.
    bool positiveDefinite = true;
    for (sd::LongType col = 0; col < n && positiveDefinite; col++) {
      for (sd::LongType row = 0; row < col; row++) {
        W rowSum = static_cast<W>(0);
        for (sd::LongType k = 0; k < row; ++k) rowSum += lower[col * n + k] * lower[row * n + k];
        lower[col * n + row] = (matrix[col * n + row] - rowSum) / lower[row * n + row];
      }
      W diagonalSum = static_cast<W>(0);
      for (sd::LongType k = 0; k < col; ++k) diagonalSum += lower[col * n + k] * lower[col * n + k];
      const W radicand = matrix[col * n + col] - diagonalSum;
      if (!(radicand > static_cast<W>(0))) {
        positiveDefinite = false;
        break;
      }
      lower[col * n + col] = sd::math::sd_sqrt<W, W>(radicand);
    }
    // NOT_POSITIVE_DEFINITE is filled in the storage type: T's own NaN (DataTypeUtils::nanOrZero, the canonical
    // bits for 16-bit storage), not a work-type NaN narrowed per build.
    if (positiveDefinite) {
      for (sd::LongType l = 0; l < n2; l++) result[l] = static_cast<T>(lower[l]);
    } else {
      kernelspec::linalgFillNotPositiveDefinite(result.data(), n);
    }
    for (sd::LongType k = e * n2, l = 0; k < (e + 1) * n2; k++) output->r<T>(k) = result[l++];
  }
  output->tickWriteHost();
  output->syncToDevice();
  return sd::Status::OK;
}

sd::Status cholesky(sd::LaunchContext* context, NDArray* input, NDArray* output, bool inplace) {
  BUILD_SINGLE_SELECTOR(input->dataType(), return cholesky_, (context, input, output, inplace), SD_FLOAT_TYPES);
}

template <typename T>
sd::Status logdetFunctor_(LaunchContext* context, NDArray* input, NDArray* output) {
  auto tempOutput = input->dup();
  auto res = cholesky_<T>(context, input, tempOutput, false);
  if (res != sd::Status::OK) { delete tempOutput; return res; }
  auto n = input->sizeAt(-1);
  auto totalCount = output->lengthOf();
  using AccT = typename simdOps::AggregateType<T>::type;

  // For unbatched (2D) inputs, process directly to avoid rank-0 TAD issues.
  // Each output element is written, not accumulated into: an op's output starts uninitialized.
  if (input->rankOf() == 2) {
    AccT sum = static_cast<AccT>(0);
    for (sd::LongType i = 0; i < n; ++i) {
      const AccT diagonal = static_cast<AccT>(tempOutput->t<T>(i, i));
      sum += sd::math::sd_log<AccT, AccT>(diagonal * diagonal);
    }
    output->r<T>(0) = static_cast<T>(sum);
    output->tickWriteHost();
    output->syncToDevice();
    delete tempOutput;
    return sd::Status::OK;
  }

  ResultSet matrices = tempOutput->allTensorsAlongDimension({input->rankOf() - 2, input->rankOf() - 1});

  for (sd::LongType e = 0; e < totalCount; e++) {
    AccT sum = static_cast<AccT>(0);
    for (sd::LongType i = 0; i < n; ++i) {
      const AccT diagonal = static_cast<AccT>(matrices.at(e)->t<T>(i, i));
      sum += sd::math::sd_log<AccT, AccT>(diagonal * diagonal);
    }
    output->r<T>(e) = static_cast<T>(sum);
  }
  output->tickWriteHost();
  output->syncToDevice();
  delete tempOutput;
  return sd::Status::OK;
}

sd::Status logdetFunctor(sd::LaunchContext* context, NDArray* input, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), return logdetFunctor_, (context, input, output), SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif