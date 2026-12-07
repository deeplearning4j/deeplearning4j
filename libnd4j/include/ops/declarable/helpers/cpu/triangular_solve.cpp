/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
//  @author GS <sgazeos@gmail.com>
//
#include "../triangular_solve.h"

#include <array/NDArray.h>
#include <execution/Threads.h>
#include <ops/op_types.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>

#include <algorithm>
#include <vector>

#if NOT_EXCLUDED(OP_triangular_solve)
namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail

namespace ops {
namespace helpers {

template <typename T>
static void lowerTriangularSolvePtr_(const T* lPtr, sd::LongType lS0, sd::LongType lS1,
                                     const T* rPtr, sd::LongType rS0, sd::LongType rS1,
                                     T* oPtr, sd::LongType oS0, sd::LongType oS1,
                                     sd::LongType rows, sd::LongType cols, bool unitsOnDiag) {
  using AccT = typename simdOps::AggregateType<T>::type;
  if (rows <= 0 || cols <= 0) return;

  if (cols > 1 && rS1 == 1 && oS1 == 1) {
    std::vector<AccT> rowAcc(static_cast<size_t>(cols));
    for (sd::LongType r = 0; r < rows; ++r) {
      const T* rRow = rPtr + r * rS0;
      const T* lRow = lPtr + r * lS0;
      PRAGMA_OMP_SIMD
      for (sd::LongType j = 0; j < cols; ++j) {
        rowAcc[static_cast<size_t>(j)] = static_cast<AccT>(rRow[j]);
      }
      for (sd::LongType c = 0; c < r; ++c) {
        const AccT lrc = static_cast<AccT>(lRow[c * lS1]);
        const T* oC = oPtr + c * oS0;
        PRAGMA_OMP_SIMD
        for (sd::LongType j = 0; j < cols; ++j) {
          rowAcc[static_cast<size_t>(j)] -= lrc * static_cast<AccT>(oC[j]);
        }
      }
      T* oRow = oPtr + r * oS0;
      if (unitsOnDiag) {
        PRAGMA_OMP_SIMD
        for (sd::LongType j = 0; j < cols; ++j) oRow[j] = static_cast<T>(rowAcc[static_cast<size_t>(j)]);
      } else {
        const AccT diag = static_cast<AccT>(lRow[r * lS1]);
        PRAGMA_OMP_SIMD
        for (sd::LongType j = 0; j < cols; ++j) oRow[j] = static_cast<T>(rowAcc[static_cast<size_t>(j)] / diag);
      }
    }
    return;
  }

  for (sd::LongType r = 0; r < rows; ++r) {
    const T* lRow = lPtr + r * lS0;
    const T* rRow = rPtr + r * rS0;
    T* oRow = oPtr + r * oS0;
    const AccT diag = unitsOnDiag ? static_cast<AccT>(1) : static_cast<AccT>(lRow[r * lS1]);
    for (sd::LongType j = 0; j < cols; ++j) {
      AccT sum = static_cast<AccT>(rRow[j * rS1]);
      for (sd::LongType c = 0; c < r; ++c) {
        sum -= static_cast<AccT>(lRow[c * lS1]) * static_cast<AccT>(oPtr[c * oS0 + j * oS1]);
      }
      oRow[j * oS1] = unitsOnDiag ? static_cast<T>(sum) : static_cast<T>(sum / diag);
    }
  }
}

template <typename T>
static void upperTriangularSolvePtr_(const T* lPtr, sd::LongType lS0, sd::LongType lS1,
                                     const T* rPtr, sd::LongType rS0, sd::LongType rS1,
                                     T* oPtr, sd::LongType oS0, sd::LongType oS1,
                                     sd::LongType rows, sd::LongType cols, bool unitsOnDiag) {
  using AccT = typename simdOps::AggregateType<T>::type;
  if (rows <= 0 || cols <= 0) return;

  if (cols > 1 && rS1 == 1 && oS1 == 1) {
    std::vector<AccT> rowAcc(static_cast<size_t>(cols));
    for (sd::LongType r = rows; r > 0; --r) {
      const sd::LongType rm1 = r - 1;
      const T* rRow = rPtr + rm1 * rS0;
      const T* lRow = lPtr + rm1 * lS0;
      PRAGMA_OMP_SIMD
      for (sd::LongType j = 0; j < cols; ++j) {
        rowAcc[static_cast<size_t>(j)] = static_cast<AccT>(rRow[j]);
      }
      for (sd::LongType c = r; c < rows; ++c) {
        const AccT lrc = static_cast<AccT>(lRow[c * lS1]);
        const T* oC = oPtr + c * oS0;
        PRAGMA_OMP_SIMD
        for (sd::LongType j = 0; j < cols; ++j) {
          rowAcc[static_cast<size_t>(j)] -= lrc * static_cast<AccT>(oC[j]);
        }
      }
      T* oRow = oPtr + rm1 * oS0;
      if (unitsOnDiag) {
        PRAGMA_OMP_SIMD
        for (sd::LongType j = 0; j < cols; ++j) oRow[j] = static_cast<T>(rowAcc[static_cast<size_t>(j)]);
      } else {
        const AccT diag = static_cast<AccT>(lRow[rm1 * lS1]);
        PRAGMA_OMP_SIMD
        for (sd::LongType j = 0; j < cols; ++j) oRow[j] = static_cast<T>(rowAcc[static_cast<size_t>(j)] / diag);
      }
    }
    return;
  }

  for (sd::LongType r = rows; r > 0; --r) {
    const sd::LongType rm1 = r - 1;
    const T* lRow = lPtr + rm1 * lS0;
    const T* rRow = rPtr + rm1 * rS0;
    T* oRow = oPtr + rm1 * oS0;
    const AccT diag = unitsOnDiag ? static_cast<AccT>(1) : static_cast<AccT>(lRow[rm1 * lS1]);
    for (sd::LongType j = 0; j < cols; ++j) {
      AccT sum = static_cast<AccT>(rRow[j * rS1]);
      for (sd::LongType c = r; c < rows; ++c) {
        sum -= static_cast<AccT>(lRow[c * lS1]) * static_cast<AccT>(oPtr[c * oS0 + j * oS1]);
      }
      oRow[j * oS1] = unitsOnDiag ? static_cast<T>(sum) : static_cast<T>(sum / diag);
    }
  }
}

template <typename T>
static void lowerTriangularSolve(sd::LaunchContext* context, NDArray * leftInput, NDArray * rightInput,
                                 bool const unitsOnDiag, NDArray* output) {
  lowerTriangularSolvePtr_<T>(leftInput->bufferAsT<T>(), leftInput->strideAt(0), leftInput->strideAt(1),
                              rightInput->bufferAsT<T>(), rightInput->strideAt(0), rightInput->strideAt(1),
                              output->bufferAsT<T>(), output->strideAt(0), output->strideAt(1),
                              leftInput->rows(), rightInput->columns(), unitsOnDiag);
}

template <typename T>
static void upperTriangularSolve(sd::LaunchContext* context, NDArray * leftInput, NDArray * rightInput,
                                 bool const unitsOnDiag, NDArray* output) {
  upperTriangularSolvePtr_<T>(leftInput->bufferAsT<T>(), leftInput->strideAt(0), leftInput->strideAt(1),
                              rightInput->bufferAsT<T>(), rightInput->strideAt(0), rightInput->strideAt(1),
                              output->bufferAsT<T>(), output->strideAt(0), output->strideAt(1),
                              leftInput->rows(), rightInput->columns(), unitsOnDiag);
}

template <typename Fn>
static void triSolveRunSpinOrParallel_(sd::LongType numBatches, sd::LongType workPerBatch, Fn&& runRange) {
  if (numBatches <= 0) return;
  const int maxMaster = std::max(1, static_cast<int>(sd::Environment::getInstance().maxMasterThreads()));
  const sd::LongType totalWork = numBatches * std::max<sd::LongType>(1, workPerBatch);
  if (numBatches <= 1 || totalWork < 4096 || maxMaster <= 1) {
    runRange(0, numBatches);
    return;
  }
  const bool useWide = (totalWork >= 65536);
  const int poolMax = useWide ? sd::detail::cpuWideSpinPoolMaxThreads() : 8;
  const int nW = static_cast<int>(std::min<sd::LongType>(
      numBatches, std::min<sd::LongType>(maxMaster, std::min<int>(useWide ? 16 : 8, std::max(1, poolMax)))));
  if (nW >= 2) {
    using FnT = typename std::remove_reference<Fn>::type;
    struct SpinCtx {
      FnT* fn;
      sd::LongType total;
      int workers;
    } ctx{&runRange, numBatches, nW};
    auto spinFn = +[](int tid, void* raw) {
      auto* c = static_cast<SpinCtx*>(raw);
      const sd::LongType s0 = (static_cast<sd::LongType>(tid) * c->total) / c->workers;
      const sd::LongType s1 = (static_cast<sd::LongType>(tid + 1) * c->total) / c->workers;
      if (s0 < s1) (*c->fn)(s0, s1);
    };
    const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                             : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
    if (ran) return;
  }
  auto func = PRAGMA_THREADS_FOR { runRange(static_cast<sd::LongType>(start), static_cast<sd::LongType>(stop)); };
  samediff::Threads::parallel_tad(func, 0, numBatches, 1);
}

///  triangularSolve2D - 2D implementation of triangularSolveFunctor
/// \tparam T - type of NDArray output
/// \param context - launch context pointer
/// \param leftInput  - T matrix of equation Tx = b
/// \param rightInput  - b vector of equation Tx = b
/// \param lower - lower or upper triangular matrix
/// \param unitsOnDiag - solve for case when only units (1.0) on diagonal is assumed
/// \param output - output vector (x on equation Tx = b)
///
template <typename T>
void triangularSolve2D(sd::LaunchContext* context, NDArray& leftInput, NDArray& rightInput,
                       bool const lower, bool const unitsOnDiag, NDArray& output) {
  if (lower) {
    lowerTriangularSolve<T>(context, &leftInput, &rightInput, unitsOnDiag, &output);
  } else {
    upperTriangularSolve<T>(context, &leftInput, &rightInput, unitsOnDiag, &output);
  }
}
BUILD_SINGLE_TEMPLATE( void triangularSolve2D,
                      (sd::LaunchContext * context, NDArray& leftInput, NDArray& rightInput,
                          bool const lower, bool const unitsOnDiag, NDArray& output),
                      SD_FLOAT_TYPES);

template <typename T>
static sd::Status triangularSolveFunctor_(sd::LaunchContext* context, NDArray* leftInput, NDArray* rightInput,
                                          bool lower, bool adjoint, NDArray* output) {

  // For unbatched (2D) inputs, allTensorsAlongDimension({-2,-1}) produces rank-0 TADs
  // which breaks coordinate-based indexing. Process the single matrix directly.
  if (leftInput->rankOf() == 2) {
    if (lower) {
      lowerTriangularSolve<T>(context, leftInput, rightInput, false, output);
    } else {
      upperTriangularSolve<T>(context, leftInput, rightInput, false, output);
    }
    return sd::Status::OK;
  }

  const int rank = leftInput->rankOf();
  const sd::LongType rows = leftInput->sizeAt(rank - 2);
  const sd::LongType cols = rightInput->sizeAt(rank - 1);
  sd::LongType numBatches = 1;
  for (int d = 0; d < rank - 2; ++d) numBatches *= leftInput->sizeAt(d);
  if (numBatches <= 0) return sd::Status::OK;

  const T* lBase = leftInput->bufferAsT<T>();
  const T* rBase = rightInput->bufferAsT<T>();
  T* oBase = output->bufferAsT<T>();
  const sd::LongType* lShape = leftInput->shapeOf();
  const sd::LongType* lStrides = leftInput->stridesOf();
  const sd::LongType* rStrides = rightInput->stridesOf();
  const sd::LongType* oStrides = output->stridesOf();
  const sd::LongType lS0 = lStrides[rank - 2], lS1 = lStrides[rank - 1];
  const sd::LongType rS0 = rStrides[rank - 2], rS1 = rStrides[rank - 1];
  const sd::LongType oS0 = oStrides[rank - 2], oS1 = oStrides[rank - 1];
  const int batchRank = rank - 2;

  triSolveRunSpinOrParallel_(numBatches, rows * rows * cols, [&](sd::LongType start, sd::LongType stop) {
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType b = start; b < stop; ++b) {
      INDEX2COORDS(b, batchRank, lShape, coords);
      sd::LongType lOff = 0, rOff = 0, oOff = 0;
      for (int d = 0; d < batchRank; ++d) {
        lOff += coords[d] * lStrides[d];
        rOff += coords[d] * rStrides[d];
        oOff += coords[d] * oStrides[d];
      }
      if (lower) {
        lowerTriangularSolvePtr_<T>(lBase + lOff, lS0, lS1, rBase + rOff, rS0, rS1, oBase + oOff, oS0, oS1,
                                    rows, cols, false);
      } else {
        upperTriangularSolvePtr_<T>(lBase + lOff, lS0, lS1, rBase + rOff, rS0, rS1, oBase + oOff, oS0, oS1,
                                    rows, cols, false);
      }
    }
  });

  return sd::Status::OK;
}
template <typename T>
static void adjointTriangularMatrix_(sd::LaunchContext* context, NDArray * input, bool const lower,
                                     NDArray* output) {
  const int rank = input->rankOf();
  const sd::LongType rows = input->sizeAt(rank - 2);
  const sd::LongType cols = input->sizeAt(rank - 1);
  const T* inBase = input->bufferAsT<T>();
  T* outBase = output->bufferAsT<T>();
  const sd::LongType* inStrides = input->stridesOf();
  const sd::LongType* outStrides = output->stridesOf();
  const sd::LongType inS0 = inStrides[rank - 2], inS1 = inStrides[rank - 1];
  const sd::LongType outS0 = outStrides[rank - 2], outS1 = outStrides[rank - 1];

  auto runMatrix = [&](const T* inM, T* outM) {
    if (!lower) {
      for (sd::LongType r = 0; r < rows; ++r) {
        T* outRow = outM + r * outS0;
        const T* inCol = inM + r * inS1;
        for (sd::LongType c = 0; c <= r; ++c) {
          outRow[c * outS1] = inCol[c * inS0];
        }
      }
    } else {
      for (sd::LongType r = 0; r < rows; ++r) {
        T* outRow = outM + r * outS0;
        const T* inCol = inM + r * inS1;
        for (sd::LongType c = r; c < cols; ++c) {
          outRow[c * outS1] = inCol[c * inS0];
        }
      }
    }
  };

  if (rank == 2) {
    runMatrix(inBase, outBase);
    return;
  }

  sd::LongType numBatches = 1;
  const sd::LongType* inShape = input->shapeOf();
  const int batchRank = rank - 2;
  for (int d = 0; d < batchRank; ++d) numBatches *= inShape[d];
  if (numBatches <= 0) return;

  triSolveRunSpinOrParallel_(numBatches, rows * cols, [&](sd::LongType start, sd::LongType stop) {
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType b = start; b < stop; ++b) {
      INDEX2COORDS(b, batchRank, inShape, coords);
      sd::LongType inOff = 0, outOff = 0;
      for (int d = 0; d < batchRank; ++d) {
        inOff += coords[d] * inStrides[d];
        outOff += coords[d] * outStrides[d];
      }
      runMatrix(inBase + inOff, outBase + outOff);
    }
  });
}

sd::Status triangularSolveFunctor(sd::LaunchContext* context, NDArray* leftInput, NDArray* rightInput, bool lower,
                                  bool adjoint, NDArray* output) {
  BUILD_SINGLE_SELECTOR(leftInput->dataType(), return triangularSolveFunctor_,
                        (context, leftInput, rightInput, lower, adjoint, output), SD_FLOAT_TYPES);


}

void adjointMatrix(sd::LaunchContext* context, NDArray * input, bool const lower, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), adjointTriangularMatrix_, (context, input, lower, output), SD_FLOAT_TYPES);
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif