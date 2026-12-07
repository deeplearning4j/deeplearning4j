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
#include <system/Environment.h>
#include <system/env_functions.h>

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>
#if NOT_EXCLUDED(OP_lup)
namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
static inline bool lupIsDenseC_(NDArray* arr) {
  if (arr == nullptr || arr->isEmpty()) return false;
  if (arr->ordering() != 'c') return false;
  return shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(arr->shapeInfo()));
}

template <typename Fn>
static void lupRunSpinOrParallel_(sd::LongType workItems, sd::LongType totalOps, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalOps <= 8192) {
    fn(0, workItems);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    sd::LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->total / c->workers;
    const sd::LongType rem = c->total % c->workers;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalOps <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalOps / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalOps / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, workItems, 1, std::min<sd::LongType>(workItems, physMax));
}
}  // namespace

template <typename T>
static void swapRows_(NDArray* matrix, sd::LongType theFirst, sd::LongType theSecond) {
  if (theFirst != theSecond) {
    T* buf = matrix->bufferAsT<T>();
    const sd::LongType cols = matrix->columns();
    const sd::LongType s0 = matrix->strideAt(0);
    const sd::LongType s1 = matrix->strideAt(1);
    T* r1 = buf + theFirst * s0;
    T* r2 = buf + theSecond * s0;
    if (s1 == 1) {
      for (sd::LongType i = 0; i < cols; ++i) math::sd_swap(r1[i], r2[i]);
    } else {
      for (sd::LongType i = 0; i < cols; ++i) math::sd_swap(r1[i * s1], r2[i * s1]);
    }
  }
}
BUILD_SINGLE_TEMPLATE( void swapRows_, (NDArray * matrix, sd::LongType theFirst, sd::LongType theSecond), SD_FLOAT_TYPES);

template <typename T>
static void swapRows(T* matrixBuf, sd::LongType const* matrixShape, sd::LongType theFirst, sd::LongType theSecond) {
  if (theFirst != theSecond) {
    const sd::LongType n = shape::sizeAt(matrixShape, static_cast<sd::LongType>(-1));
    const sd::LongType* st = shape::stride(matrixShape);
    const sd::LongType s0 = st[0];
    const sd::LongType s1 = st[1];
    T* r1 = matrixBuf + theFirst * s0;
    T* r2 = matrixBuf + theSecond * s0;
    if (s1 == 1) {
      for (sd::LongType i = 0; i < n; ++i) math::sd_swap(r1[i], r2[i]);
    } else {
      for (sd::LongType i = 0; i < n; ++i) math::sd_swap(r1[i * s1], r2[i * s1]);
    }
  }
}

void swapRows(NDArray* matrix, sd::LongType theFirst, sd::LongType theSecond) {
  BUILD_SINGLE_SELECTOR(matrix->dataType(), swapRows_, (matrix, theFirst, theSecond), SD_FLOAT_TYPES);
}

template <typename T>
static void invertLowerMatrix_(NDArray* inputMatrix, NDArray* invertedMatrix) {
  const sd::LongType n = inputMatrix->rows();
  invertedMatrix->setIdentity();

  if (inputMatrix->isIdentityMatrix()) return;

  const T* inBuf = inputMatrix->bufferAsT<T>();
  T* invBuf = invertedMatrix->bufferAsT<T>();
  const sd::LongType inS0 = inputMatrix->strideAt(0);
  const sd::LongType inS1 = inputMatrix->strideAt(1);
  const sd::LongType invS0 = invertedMatrix->strideAt(0);
  const sd::LongType invS1 = invertedMatrix->strideAt(1);

  for (sd::LongType i = 0; i < n; ++i) {
    invBuf[i * invS0 + i * invS1] /= inBuf[i * inS0 + i * inS1];
  }
  for (sd::LongType i = 1; i < n; ++i) {
    invBuf[i * invS0 + (i - 1) * invS1] -=
        (inBuf[i * inS0 + (i - 1) * inS1] * invBuf[(i - 1) * invS0 + (i - 1) * invS1] / inBuf[i * inS0 + i * inS1]);
  }

  for (sd::LongType i = 1; i < n; ++i) {
    const T inDiag = inBuf[i * inS0 + i * inS1];
    const T* inRow = inBuf + i * inS0;
    T* invRow = invBuf + i * invS0;
    for (sd::LongType j = 0; j < i - 1; ++j) {
      T& dst = invRow[j * invS1];
      const sd::LongType jOff = j * invS1;
      for (sd::LongType k = j; k < i; ++k) {
        dst -= (invBuf[k * invS0 + jOff] * inRow[k * inS1] / inDiag);
      }
    }
  }
}

BUILD_SINGLE_TEMPLATE( void invertLowerMatrix_, (NDArray * inputMatrix, NDArray* invertedMatrix);
                      , SD_FLOAT_TYPES);

void invertLowerMatrix(NDArray* inputMatrix, NDArray* invertedMatrix) {
  BUILD_SINGLE_SELECTOR(inputMatrix->dataType(), invertLowerMatrix_, (inputMatrix, invertedMatrix), SD_FLOAT_TYPES);
}

template <typename T>
static void _invertUpperMatrix(NDArray* inputMatrix, NDArray* invertedMatrix) {
  const sd::LongType n = inputMatrix->rows();
  invertedMatrix->setIdentity();

  if (inputMatrix->isIdentityMatrix()) {  // the inverse for I is I
    return;
  }

  const T* inBuf = inputMatrix->bufferAsT<T>();
  T* invBuf = invertedMatrix->bufferAsT<T>();
  const sd::LongType inS0 = inputMatrix->strideAt(0);
  const sd::LongType inS1 = inputMatrix->strideAt(1);
  const sd::LongType invS0 = invertedMatrix->strideAt(0);
  const sd::LongType invS1 = invertedMatrix->strideAt(1);

  for (sd::LongType i = 0; i < n; ++i) {
    invBuf[i * invS0 + i * invS1] /= inBuf[i * inS0 + i * inS1];
  }
  for (sd::LongType i = 0; i < n - 1; ++i) {
    invBuf[i * invS0 + (i + 1) * invS1] -=
        (inBuf[i * inS0 + (i + 1) * inS1] * invBuf[(i + 1) * invS0 + (i + 1) * invS1] / inBuf[i * inS0 + i * inS1]);
  }

  for (sd::LongType i = n - 2; i >= 0; --i) {
    const T inDiag = inBuf[i * inS0 + i * inS1];
    const T* inRow = inBuf + i * inS0;
    T* invRow = invBuf + i * invS0;
    for (sd::LongType j = i + 2; j < n; ++j) {
      T& dst = invRow[j * invS1];
      const sd::LongType jOff = j * invS1;
      for (sd::LongType k = i + 1; k <= j; ++k) {
        dst -= (invBuf[k * invS0 + jOff] * inRow[k * inS1] / inDiag);
      }
    }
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

  T* cBuf = compoundMatrix.bufferAsT<T>();
  T* pBuf = permutationMatrix.bufferAsT<T>();
  const T minPivot = DataTypeUtils::min<T>();

  T pivotValue;
  sd::LongType pivot;
  sd::LongType swapCount = 0;

  for (sd::LongType i = 0; i < rowNum; ++i) {
    pivotValue = T(0.0);
    pivot = -1;
    for (sd::LongType rowCounter = i; rowCounter < rowNum; ++rowCounter) {
      const T absVal = sd::math::sd_abs<T, T>(cBuf[rowCounter * columnNum + i]);
      if (absVal > pivotValue) {
        pivotValue = absVal;
        pivot = rowCounter;
      }
    }

    if (pivotValue > minPivot) {
      if (pivot != i) {
        T* cRow1 = cBuf + pivot * columnNum;
        T* cRow2 = cBuf + i * columnNum;
        T* pRow1 = pBuf + pivot * columnNum;
        T* pRow2 = pBuf + i * columnNum;
        for (sd::LongType c = 0; c < columnNum; ++c) {
          math::sd_swap(cRow1[c], cRow2[c]);
          math::sd_swap(pRow1[c], pRow2[c]);
        }
        swapCount++;
      }

      const T* cRowI = cBuf + i * columnNum;
      const T diagVal = cRowI[i];
      for (sd::LongType j = i + 1; j < rowNum; ++j) {
        T* cRowJ = cBuf + j * columnNum;
        const T factor = cRowJ[i] / diagVal;
        cRowJ[i] = factor;
        for (sd::LongType k = i + 1; k < rowNum; ++k) {
          cRowJ[k] -= factor * cRowI[k];
        }
      }
    }
  }

  T detValue = determinant.t<T>(0);
  for (sd::LongType e = 0; e < rowNum; ++e) {
    detValue *= cBuf[e * columnNum + e];
  }
  if (swapCount % 2) {
    detValue = -detValue;
  }
  determinant.r<T>(0) = detValue;
  determinant.tickWriteHost();
  determinant.syncToDevice();
  if (compound != nullptr) compound->assign(&compoundMatrix);
  if (permutation != nullptr) {
    if (permutationMatrix.isSameShape(permutation)) {
      permutation->assign(&permutationMatrix);
    } else {
      auto permutaionVector = NDArrayFactory::create('c', {rowNum}, DataTypeUtils::fromT<I>(), input->getContext());
      I* pvBuf = permutaionVector->template bufferAsT<I>();
      for (sd::LongType i = 0; i < rowNum; ++i) {
        const T* pRow = pBuf + i * columnNum;
        for (sd::LongType j = 0; j < columnNum; ++j) {
          if (pRow[j] != T(0)) {
            pvBuf[i] = static_cast<I>(j);
          }
        }
      }
      if (permutation->isSameShape(permutaionVector)) {
        permutation->assign(permutaionVector);
      }
      delete permutaionVector;
    }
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
  const sd::LongType rowNum = shape::sizeAt(compoundShape, static_cast<sd::LongType>(0));
  const sd::LongType* st = shape::stride(compoundShape);
  const sd::LongType s0 = st[0];
  const sd::LongType colOff = static_cast<sd::LongType>(column) * st[1];
  T maxValue = T(0);
  I result = -1;
  for (sd::LongType rowCounter = column; rowCounter < rowNum; ++rowCounter) {
    const T absVal = sd::math::sd_abs<T, T>(compoundBuffer[rowCounter * s0 + colOff]);
    if (absVal > maxValue) {
      maxValue = absVal;
      result = static_cast<I>(rowCounter);
    }
  }

  return result;
}

template <typename T>
void processColumns(sd::LongType currentRow, sd::LongType rowNum, T* compoundBuf, sd::LongType const* compoundShape,
                    bool allowParallel = true) {
  const sd::LongType* st = shape::stride(compoundShape);
  const sd::LongType s0 = st[0];
  const sd::LongType s1 = st[1];
  const T* rowI = compoundBuf + currentRow * s0;
  const T diagVal = rowI[currentRow * s1];
  const sd::LongType numRows = rowNum - (currentRow + 1);
  if (numRows <= 0) return;

  auto runRange = [=](sd::LongType rStart, sd::LongType rStop) {
    const sd::LongType colOff = currentRow * s1;
    if (s1 == 1) {
      for (sd::LongType r = rStart; r < rStop; ++r) {
        const sd::LongType j = currentRow + 1 + r;
        T* rowJ = compoundBuf + j * s0;
        const T factor = rowJ[colOff] / diagVal;
        rowJ[colOff] = factor;
        for (sd::LongType k = currentRow + 1; k < rowNum; ++k) {
          rowJ[k] -= factor * rowI[k];
        }
      }
    } else {
      for (sd::LongType r = rStart; r < rStop; ++r) {
        const sd::LongType j = currentRow + 1 + r;
        T* rowJ = compoundBuf + j * s0;
        const T factor = rowJ[colOff] / diagVal;
        rowJ[colOff] = factor;
        for (sd::LongType k = currentRow + 1; k < rowNum; ++k) {
          rowJ[k * s1] -= factor * rowI[k * s1];
        }
      }
    }
  };

  if (allowParallel && numRows >= 64) {
    lupRunSpinOrParallel_(numRows, numRows * (rowNum - currentRow), runRange);
  } else {
    runRange(0, numRows);
  }
}

template <typename T>
static void doolitleLU(LaunchContext* context, NDArray* compound, sd::LongType rowNum) {
  auto input = compound->dup();
  compound->nullify();
  // The dot products accumulate in the framework accumulator of T (an integer sum truncated every product).
  using AccT = typename simdOps::AggregateType<T>::type;

  const T* inBuf = input->bufferAsT<T>();
  T* cBuf = compound->bufferAsT<T>();
  const sd::LongType inS0 = input->strideAt(0);
  const sd::LongType inS1 = input->strideAt(1);
  const sd::LongType cS0 = compound->strideAt(0);
  const sd::LongType cS1 = compound->strideAt(1);

  // Decomposing matrix into Upper and Lower triangular matrix
  for (sd::LongType i = 0; i < rowNum; ++i) {
    const T* cRowI = cBuf + i * cS0;
    const T* inRowI = inBuf + i * inS0;
    T* cRowIMut = cBuf + i * cS0;
    // Upper Triangular
    for (sd::LongType k = i; k < rowNum; ++k) {
      AccT sum = static_cast<AccT>(0);
      const sd::LongType kOff = k * cS1;
      for (sd::LongType j = 0; j < i; ++j)
        sum += static_cast<AccT>(cRowI[j * cS1]) * static_cast<AccT>(cBuf[j * cS0 + kOff]);

      cRowIMut[kOff] = static_cast<T>(static_cast<AccT>(inRowI[k * inS1]) - sum);
    }

    const AccT diagAcc = static_cast<AccT>(cBuf[i * cS0 + i * cS1]);
    // Lower Triangular
    for (sd::LongType k = i + 1; k < rowNum; ++k) {
      AccT sum = static_cast<AccT>(0);
      const T* cRowK = cBuf + k * cS0;
      const sd::LongType iOff = i * cS1;
      for (sd::LongType j = 0; j < i; ++j)
        sum += static_cast<AccT>(cRowK[j * cS1]) * static_cast<AccT>(cBuf[j * cS0 + iOff]);

      cBuf[k * cS0 + iOff] =
          static_cast<T>((static_cast<AccT>(inBuf[k * inS0 + i * inS1]) - sum) / diagAcc);
    }
  }
  delete input;  // Clean up duped array
}

template <typename T, typename I>
static void luNN_(LaunchContext* context, NDArray* compound, NDArray* permutation, sd::LongType rowNum,
                  bool allowInnerParallel = true) {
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
    const sd::LongType permS0 = permRank == 1 ? permStride[0] : 0;

    // Main LU decomposition loop
    for (sd::LongType i = 0; i < rowNum - 1; ++i) {
      auto pivotIndex = argmaxCol(i, compoundBuf, compoundShape);
      if (pivotIndex < 0) continue;

      sd::LongType firstIndex;
      sd::LongType secondIndex;
      if (permRank == 1) {
        firstIndex = i * permS0;
        secondIndex = pivotIndex * permS0;
      } else {
        sd::LongType firstIndexCoords[SD_MAX_RANK];
        sd::LongType secondIndexCoords[SD_MAX_RANK];
        INDEX2COORDS(i, permRank, permShape, firstIndexCoords);
        COORDS2INDEX(permRank, permStride, firstIndexCoords, firstIndex);
        INDEX2COORDS(pivotIndex, permRank, permShape, secondIndexCoords);
        COORDS2INDEX(permRank, permStride, secondIndexCoords, secondIndex);
      }

      // Perform the swaps
      math::sd_swap(permutationBuf[firstIndex], permutationBuf[secondIndex]);
      swapRows(compoundBuf, compoundShape, i, pivotIndex);

      // Process remaining columns
      processColumns(i, rowNum, compoundBuf, compoundShape, allowInnerParallel);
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
    luNN_<T, I>(context, output, permutationVectors, n, true);
    return;
  }

  ResultSet outputs = output->allTensorsAlongDimension({-2, -1});
  ResultSet permutations;
  if (permutationVectors) {
    permutations = permutationVectors->allTensorsAlongDimension(
        {static_cast<sd::LongType>(permutationVectors->rankOf()) - 1});
  }

  const sd::LongType batchCount = static_cast<sd::LongType>(outputs.size());
  const sd::LongType opsPerMat = std::max<sd::LongType>(1, n * n * n);
  lupRunSpinOrParallel_(batchCount, batchCount * opsPerMat, [&](sd::LongType start, sd::LongType stop) {
    for (sd::LongType i = start; i < stop; ++i) {
      luNN_<T, I>(context, outputs.at(i), permutationVectors ? permutations.at(i) : nullptr, n, batchCount <= 1);
    }
  });
}

void lu(LaunchContext* context, NDArray* input, NDArray* output, NDArray* permutation) {
  BUILD_DOUBLE_SELECTOR(input->dataType(), permutation ? permutation->dataType() : DataType::INT32, lu_,
                        (context, input, output, permutation), SD_FLOAT_TYPES, SD_INDEXING_TYPES);
}



template <typename T>
static sd::Status determinant_(LaunchContext* context, NDArray* input, NDArray* output) {
  const sd::LongType n = input->sizeAt(-1);
  const sd::LongType n2 = n * n;
  const sd::LongType totalCount = output->lengthOf();
  if (totalCount <= 0) return sd::Status::OK;

  const bool inDense = lupIsDenseC_(input);
  const bool outDense = lupIsDenseC_(output);
  const T* inBuf = inDense ? input->bufferAsT<T>() : nullptr;
  T* outBuf = outDense ? output->bufferAsT<T>() : nullptr;
  std::vector<T> detTmp;
  if (!outDense) detTmp.resize(static_cast<size_t>(totalCount));
  T* detOut = outDense ? outBuf : detTmp.data();
  const T minPivot = DataTypeUtils::min<T>();

  const sd::LongType opsPerMat = std::max<sd::LongType>(1, n * n * n);
  lupRunSpinOrParallel_(totalCount, totalCount * opsPerMat, [&](sd::LongType start, sd::LongType stop) {
    std::vector<T> buf(static_cast<size_t>(n2));
    T* m = buf.data();
    for (sd::LongType e = start; e < stop; ++e) {
      if (inDense) {
        std::memcpy(m, inBuf + e * n2, static_cast<size_t>(n2) * sizeof(T));
      } else {
        for (sd::LongType k = 0; k < n2; ++k) m[k] = input->t<T>(e * n2 + k);
      }

      T determinant = static_cast<T>(1.0);
      sd::LongType swapCount = 0;

      for (sd::LongType i = 0; i < n; ++i) {
        T pivotValue = T(0.0);
        sd::LongType pivot = -1;
        for (sd::LongType rowCounter = i; rowCounter < n; ++rowCounter) {
          const T absVal = sd::math::sd_abs<T, T>(m[rowCounter * n + i]);
          if (absVal > pivotValue) {
            pivotValue = absVal;
            pivot = rowCounter;
          }
        }

        if (pivotValue > minPivot) {
          if (pivot != i) {
            T* r1 = m + pivot * n;
            T* r2 = m + i * n;
            for (sd::LongType c = 0; c < n; ++c) math::sd_swap(r1[c], r2[c]);
            swapCount++;
          }

          const T* rowI = m + i * n;
          const T diagVal = rowI[i];
          for (sd::LongType j = i + 1; j < n; ++j) {
            T* rowJ = m + j * n;
            const T factor = rowJ[i] / diagVal;
            rowJ[i] = factor;
            for (sd::LongType k = i + 1; k < n; ++k) {
              rowJ[k] -= factor * rowI[k];
            }
          }
        }
      }

      for (sd::LongType e2 = 0; e2 < n; ++e2) {
        determinant *= m[e2 * n + e2];
      }
      if (swapCount % 2) {
        determinant = -determinant;
      }

      detOut[e] = determinant;
    }
  });

  if (!outDense) {
    for (sd::LongType e = 0; e < totalCount; ++e) output->r<T>(e) = detTmp[static_cast<size_t>(e)];
  }
  output->tickWriteHost();
  output->syncToDevice();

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
  const sd::LongType n = input->sizeAt(-1);
  const sd::LongType n2 = n * n;
  const sd::LongType totalCount = output->lengthOf() / n2;

  // matrix_inverse is declared in-place capable (output may alias input's buffer).
  NDArray* inputSnapshot = input->dup('c');
  const T* snapBuf = inputSnapshot->bufferAsT<T>();
  const bool outDense = lupIsDenseC_(output);
  T* outBuf = outDense ? output->bufferAsT<T>() : nullptr;

  auto matrix = NDArrayFactory::create('c', {n, n}, DataTypeUtils::fromT<T>(), context);
  auto compound = NDArrayFactory::create('c', {n, n}, DataTypeUtils::fromT<T>(), context);
  auto permutation = NDArrayFactory::create('c', {n, n}, DataTypeUtils::fromT<T>(), context);
  auto lowerMatrix = NDArrayFactory::create('c', {n, n}, DataTypeUtils::fromT<T>(), context);
  auto upperMatrix = NDArrayFactory::create('c', {n, n}, DataTypeUtils::fromT<T>(), context);
  T* matBuf = matrix->template bufferAsT<T>();
  T* cmpBuf = compound->template bufferAsT<T>();
  T* lowBuf = lowerMatrix->template bufferAsT<T>();
  T* uppBuf = upperMatrix->template bufferAsT<T>();

  for (sd::LongType e = 0; e < totalCount; ++e) {
    std::memcpy(matBuf, snapBuf + e * n2, static_cast<size_t>(n2) * sizeof(T));
    matrix->tickWriteHost();
    matrix->syncToDevice();
    lup_<T, sd::LongType>(context, matrix, compound, permutation);

    if (kernelspec::linalgFactorsSingular(cmpBuf, n)) {
      const T nanVal = kernelspec::linalgSingularInverseValue<T>();
      if (outDense) {
        std::fill_n(outBuf + e * n2, n2, nanVal);
      } else {
        for (sd::LongType k = e * n2; k < (e + 1) * n2; ++k) output->template r<T>(k) = nanVal;
      }
      continue;
    }
    std::fill_n(lowBuf, n2, T(0));
    std::fill_n(uppBuf, n2, T(0));
    for (sd::LongType k = 0; k < n; ++k) {
      lowBuf[k * n + k] = T(1);
      for (sd::LongType j = 0; j < k; ++j) lowBuf[k * n + j] = cmpBuf[k * n + j];
      for (sd::LongType j = k; j < n; ++j) uppBuf[k * n + j] = cmpBuf[k * n + j];
    }
    invertUpperMatrix(upperMatrix, matrix);
    invertLowerMatrix(lowerMatrix, upperMatrix);

    sd::MmulHelper::mmul(matrix, upperMatrix, compound, 1.0, 0.0);
    sd::MmulHelper::mmul(compound, permutation, matrix, 1.0, 0.0);
    if (outDense) {
      std::memcpy(outBuf + e * n2, matBuf, static_cast<size_t>(n2) * sizeof(T));
    } else {
      for (sd::LongType k = 0; k < n2; ++k) output->r<T>(e * n2 + k) = matBuf[k];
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
  using W = typename simdOps::AggregateType<T>::type;
  const sd::LongType n = input->sizeAt(-1);
  const sd::LongType n2 = n * n;
  const sd::LongType totalCount = output->lengthOf() / n2;
  if (totalCount <= 0 || n <= 0) return sd::Status::OK;

  const bool inDense = lupIsDenseC_(input);
  const bool outDense = lupIsDenseC_(output);
  const bool canParallel = inDense && outDense;

  if (canParallel) {
    const T* inBuf = input->bufferAsT<T>();
    T* outBuf = output->bufferAsT<T>();
    const sd::LongType opsPerMat = std::max<sd::LongType>(1, n * n * n);
    lupRunSpinOrParallel_(totalCount, totalCount * opsPerMat, [=](sd::LongType start, sd::LongType stop) {
      std::vector<W> matrix(static_cast<size_t>(n2));
      std::vector<W> lower(static_cast<size_t>(n2));
      std::vector<T> result(static_cast<size_t>(n2));
      for (sd::LongType e = start; e < stop; ++e) {
        const T* src = inBuf + e * n2;
        for (sd::LongType l = 0; l < n2; ++l) matrix[static_cast<size_t>(l)] = static_cast<W>(src[l]);
        std::fill(lower.begin(), lower.end(), static_cast<W>(0));

        bool positiveDefinite = true;
        for (sd::LongType col = 0; col < n && positiveDefinite; ++col) {
          W* lowerCol = lower.data() + col * n;
          const W* matCol = matrix.data() + col * n;
          for (sd::LongType row = 0; row < col; ++row) {
            const W* lowerRow = lower.data() + row * n;
            W rowSum = static_cast<W>(0);
            for (sd::LongType k = 0; k < row; ++k) rowSum += lowerCol[k] * lowerRow[k];
            lowerCol[row] = (matCol[row] - rowSum) / lowerRow[row];
          }
          W diagonalSum = static_cast<W>(0);
          for (sd::LongType k = 0; k < col; ++k) diagonalSum += lowerCol[k] * lowerCol[k];
          const W radicand = matCol[col] - diagonalSum;
          if (!(radicand > static_cast<W>(0))) {
            positiveDefinite = false;
            break;
          }
          lowerCol[col] = sd::math::sd_sqrt<W, W>(radicand);
        }
        T* dst = outBuf + e * n2;
        if (positiveDefinite) {
          for (sd::LongType l = 0; l < n2; ++l) dst[l] = static_cast<T>(lower[static_cast<size_t>(l)]);
        } else {
          kernelspec::linalgFillNotPositiveDefinite(result.data(), n);
          std::memcpy(dst, result.data(), static_cast<size_t>(n2) * sizeof(T));
        }
      }
    });
    output->tickWriteHost();
    output->syncToDevice();
    return sd::Status::OK;
  }

  // General (non-dense / view) fallback: preserves in-place aliasing safety.
  std::vector<W> matrix(static_cast<size_t>(n2));
  std::vector<W> lower(static_cast<size_t>(n2));
  std::vector<T> result(static_cast<size_t>(n2));

  for (sd::LongType e = 0; e < totalCount; ++e) {
    for (sd::LongType k = e * n2, l = 0; k < (e + 1) * n2; ++k) matrix[static_cast<size_t>(l++)] = static_cast<W>(input->t<T>(k));
    lower.assign(static_cast<size_t>(n2), static_cast<W>(0));

    bool positiveDefinite = true;
    for (sd::LongType col = 0; col < n && positiveDefinite; ++col) {
      W* lowerCol = lower.data() + col * n;
      const W* matCol = matrix.data() + col * n;
      for (sd::LongType row = 0; row < col; ++row) {
        const W* lowerRow = lower.data() + row * n;
        W rowSum = static_cast<W>(0);
        for (sd::LongType k = 0; k < row; ++k) rowSum += lowerCol[k] * lowerRow[k];
        lowerCol[row] = (matCol[row] - rowSum) / lowerRow[row];
      }
      W diagonalSum = static_cast<W>(0);
      for (sd::LongType k = 0; k < col; ++k) diagonalSum += lowerCol[k] * lowerCol[k];
      const W radicand = matCol[col] - diagonalSum;
      if (!(radicand > static_cast<W>(0))) {
        positiveDefinite = false;
        break;
      }
      lowerCol[col] = sd::math::sd_sqrt<W, W>(radicand);
    }
    if (positiveDefinite) {
      for (sd::LongType l = 0; l < n2; ++l) result[static_cast<size_t>(l)] = static_cast<T>(lower[static_cast<size_t>(l)]);
    } else {
      kernelspec::linalgFillNotPositiveDefinite(result.data(), n);
    }
    for (sd::LongType k = e * n2, l = 0; k < (e + 1) * n2; ++k) output->r<T>(k) = result[static_cast<size_t>(l++)];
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