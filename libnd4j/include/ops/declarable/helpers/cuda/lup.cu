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
#include <cusolverDn.h>
#include <graph/kernelspec/LinalgContract.h>
#include <execution/cuda/LaunchDims.h>
#include <execution/cuda/VendorWorkspace.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/MmulHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>
#include <ops/op_types.h>
#include <ops/declarable/helpers/top_k.h>

#include "execution/Threads.h"
#include "helpers/DebugHelper.h"

#include <type_traits>


namespace sd {
namespace ops {
namespace helpers {

// ------------------------------------------------------------------------------------------------------------------ //
// Padded copy kernel: copies n×n elements between two contiguous C-order matrices with different row strides.
// srcBatchStride / dstBatchStride = number of elements between consecutive batch matrices.
// srcRowStride / dstRowStride = number of elements between consecutive rows within a matrix.
// Copies only the n×n top-left block (for padding smaller into larger matrices).
template <typename T>
static SD_KERNEL void copyPaddedBatch(const T *srcBuf, LongType srcBatchStride, LongType srcRowStride,
                                      T *dstBuf, LongType dstBatchStride, LongType dstRowStride,
                                      LongType batchIdx, LongType n) {
  auto srcPtr = srcBuf + batchIdx * srcBatchStride;
  auto dstPtr = dstBuf + batchIdx * dstBatchStride;
  auto n2 = n * n;

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType i = tid; i < n2; i += step) {
    LongType row = i / n;
    LongType col = i % n;
    dstPtr[row * dstRowStride + col] = srcPtr[row * srcRowStride + col];
  }
}


template <typename T>
static void swapRows_(NDArray *matrix, LongType theFirst, LongType theSecond) {
  if (theFirst != theSecond)
    for (LongType i = 0; i < matrix->columns(); i++) {
      math::sd_swap(matrix->r<T>(theFirst, i), matrix->r<T>(theSecond, i));
    }
}
BUILD_SINGLE_TEMPLATE( void swapRows_, (NDArray * matrix, sd::LongType theFirst, sd::LongType theSecond),
                      SD_FLOAT_TYPES);

void swapRows(NDArray *matrix, LongType theFirst, LongType theSecond) {
  BUILD_SINGLE_SELECTOR(matrix->dataType(), swapRows_, (matrix, theFirst, theSecond), SD_FLOAT_TYPES);
}

template <typename T>
void processColumns(LongType currentRow, LongType rowNum, T *compoundBuf, LongType const *compoundShape) {
  LongType xDiag[] = {currentRow, currentRow};
  LongType diagIndex;
  COORDS2INDEX(shape::rank(compoundShape), shape::stride(compoundShape), xDiag, diagIndex);

  auto loop = PRAGMA_THREADS_FOR {
    for (auto j = start; j < stop; j++) {
      LongType xRow[] = {j, currentRow};
      LongType rowIndex;
      COORDS2INDEX(shape::rank(compoundShape), shape::stride(compoundShape), xRow, rowIndex);
      compoundBuf[rowIndex] /= compoundBuf[diagIndex];  // output->t<T>(i, i);

      for (LongType k = currentRow + 1; k < rowNum; k++) {
        LongType yRow[] = {j, k};
        LongType yCol[] = {currentRow, k};
        LongType rowIndexY, colIndex;
        COORDS2INDEX(shape::rank(compoundShape), shape::stride(compoundShape), yRow, rowIndexY);
        COORDS2INDEX(shape::rank(compoundShape), shape::stride(compoundShape), yCol, colIndex);
        compoundBuf[rowIndexY] -= compoundBuf[rowIndex] * compoundBuf[colIndex];
      }
    }
  };
  samediff::Threads::parallel_tad(loop, currentRow + 1, rowNum, 1);
}
// #define INSTANTIATE_PROCESS_COLUMNS(T) template void processColumns<GET_SECOND(T)>(LongType currentRow, LongType rowNum, GET_SECOND(T) *compoundBuf, LongType const *compoundShape);
// ITERATE_LIST((SD_FLOAT_NATIVE), INSTANTIATE_PROCESS_COLUMNS)
template void processColumns<float>(LongType currentRow, LongType rowNum, float *compoundBuf, LongType const *compoundShape);
template void processColumns<double>(LongType currentRow, LongType rowNum, double *compoundBuf, LongType const *compoundShape);
template void processColumns<float16>(LongType currentRow, LongType rowNum, float16 *compoundBuf, LongType const *compoundShape);
template void processColumns<bfloat16>(LongType currentRow, LongType rowNum, bfloat16 *compoundBuf, LongType const *compoundShape);

template <typename T>
static void swapRows(T *matrixBuf, LongType const *matrixShape, LongType theFirst, LongType theSecond) {
  if (theFirst != theSecond) {
    auto n = shape::sizeAt(matrixShape, static_cast<LongType>(-1));

    auto loop = PRAGMA_THREADS_FOR {
      for (auto i = start; i < stop; i++) {
        LongType theFirstPos[] = {theFirst, i};
        LongType theSecondPos[] = {theSecond, i};
        LongType theFirstIndex, theSecondIndex;
        COORDS2INDEX(shape::rank(matrixShape), shape::stride(matrixShape), theFirstPos, theFirstIndex);
        COORDS2INDEX(shape::rank(matrixShape), shape::stride(matrixShape), theSecondPos, theSecondIndex);
        math::sd_swap(matrixBuf[theFirstIndex], matrixBuf[theSecondIndex]);
      }
    };

    samediff::Threads::parallel_tad(loop, 0, n, 1);
  }
}
template <typename T>
static void doolitleLU(LaunchContext *context, NDArray *compound, LongType rowNum) {
  auto input = compound->dup();
  compound->nullify();
  // The dot products accumulate in the framework accumulator of T (an integer sum truncated every product).
  using AccT = typename simdOps::AggregateType<T>::type;

  // Decomposing matrix into Upper and Lower
  // triangular matrix
  for (LongType i = 0; i < rowNum; i++) {
    // Upper Triangular
    for (LongType k = i; k < rowNum; k++) {
      // Summation of L(i, j) * U(j, k)
      AccT sum = static_cast<AccT>(0);
      for (LongType j = 0; j < i; j++)
        sum += static_cast<AccT>(compound->t<T>(i, j)) * static_cast<AccT>(compound->t<T>(j, k));

      // Evaluating U(i, k)
      compound->r<T>(i, k) = static_cast<T>(static_cast<AccT>(input->t<T>(i, k)) - sum);
    }

    // Lower Triangular
    for (LongType k = i + 1; k < rowNum; k++) {
      // Summation of L(k, j) * U(j, i)
      AccT sum = static_cast<AccT>(0);
      for (LongType j = 0; j < i; j++)
        sum += static_cast<AccT>(compound->t<T>(k, j)) * static_cast<AccT>(compound->t<T>(j, i));

      // Evaluating L(k, i)
      compound->r<T>(k, i) =
          static_cast<T>((static_cast<AccT>(input->t<T>(k, i)) - sum) / static_cast<AccT>(compound->t<T>(i, i)));
    }
  }

  delete input;
}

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
      T absVal = sd::math::sd_abs<T,T>(compoundBuffer[xIndex]);
      maxValue = maxValue > absVal ? maxValue : absVal;
      result = rowCounter;
    }
  }

  return result;
}

template <typename T, typename I>
static void luNN_(LaunchContext *context, NDArray *compound, NDArray *permutation, LongType rowNum) {
  // compound is read+written (Gaussian elimination reads existing values, then overwrites);
  // permutation is written (linspace + pivot swaps). BOTH go in the write list so the standard
  // registerPrimaryUse call below ticks their host writes — coherence is handled by prepare/
  // register ONLY, never manual ticks. compound is also in the read list so it syncs device→host
  // before bufferAsT<T>() reads it.
  NDArray::preparePrimaryUse({compound, permutation}, {compound});

  if (permutation) {  // LUP algorithm
    permutation->linspace(0);

    // Cache rank, shape, and stride values
    sd::LongType permRank = shape::rank(permutation->shapeInfo());
    const sd::LongType* permShape = shape::shapeOf(permutation->shapeInfo());
    const sd::LongType* permStride = shape::stride(permutation->shapeInfo());

    auto permutationBuf = permutation->bufferAsT<I>();
    auto compoundBuf = compound->bufferAsT<T>();
    auto compoundShape = compound->shapeInfo();

    for (LongType i = 0; i < rowNum - 1; i++) {
      auto pivotIndex = argmaxCol(i, compoundBuf, compoundShape);
      // LINALG SINGULAR_CONTINUES (kernelspec/LinalgContract.h): an exactly-zero pivot column gets no
      // exchange and no scaling, and the factorization goes on (LAPACK getrf's rule, helpers/cpu/lup.cpp).
      if (pivotIndex < 0) continue;

      // Precompute coordinates and offsets for permutation swaps
      sd::LongType permIndex1, permIndex2;
      sd::LongType permCoords1[SD_MAX_RANK], permCoords2[SD_MAX_RANK];

      INDEX2COORDS(i, permRank, permShape, permCoords1);
      COORDS2INDEX(permRank, permStride, permCoords1, permIndex1);

      INDEX2COORDS(pivotIndex, permRank, permShape, permCoords2);
      COORDS2INDEX(permRank, permStride, permCoords2, permIndex2);

      // Swap permutation elements
      math::sd_swap(permutationBuf[permIndex1], permutationBuf[permIndex2]);

      // Swap rows in the compound matrix
      swapRows(compoundBuf, compoundShape, i, pivotIndex);

      // Process the columns for LU decomposition
      processColumns(i, rowNum, compoundBuf, compoundShape);
    }
    // permutation's host writes (linspace + pivot swaps) are registered by registerPrimaryUse
    // below — coherence is handled by the standard prepare/register calls, never manual ticks.
  } else {  // Doolittle algorithm with LU decomposition
    doolitleLU<T>(context, compound, rowNum);
  }

  NDArray::registerPrimaryUse({compound, permutation}, {});
}

#if defined(HAVE_ZLUDA)
// ZLUDA has no cuSOLVER: lu runs the host elimination above (a D2H/H2D round trip, not capture-safe). This is
// the ZLUDA build's only lu implementation, not a fallback of the cuSOLVER build; ADR-0159 §3p records it as a
// gap the LINALG region's rocSOLVER/hipSOLVER getrf row closes. Every other build uses the device lu_ below
// luBatch_.
template <typename T, typename I>
static void lu_(LaunchContext *context, NDArray *input, NDArray *output, NDArray *permutationVectors) {
  NDArray::preparePrimaryUse({output}, {input, permutationVectors});

  auto n = input->sizeAt(-1);

  output->assign(input);  // copy input data to output

  // For unbatched (2D) inputs, allTensorsAlongDimension({-2,-1}) produces rank-0 TADs
  // which breaks coordinate-based indexing in luNN_. Process the single matrix directly.
  if (input->rankOf() == 2) {
    luNN_<T, I>(context, output, permutationVectors, n);
    NDArray::registerPrimaryUse({output}, {input, permutationVectors});
    // Host wrote output; push to device so callers using specialBuffer() see the result.
    NDArray::prepareSpecialUse({output}, {output});
    NDArray::registerSpecialUse({output}, {});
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
  NDArray::registerPrimaryUse({output}, {input, permutationVectors});
  // Host wrote output; push to device so callers using specialBuffer() see the result.
  NDArray::prepareSpecialUse({output}, {output});
  NDArray::registerSpecialUse({output}, {});
}

// Every float type the op declares (lu's ALL_FLOATS, like the CPU helper): BFLOAT16 was missing.
void lu(LaunchContext *context, NDArray *input, NDArray *output, NDArray *permutations) {
  BUILD_DOUBLE_SELECTOR(input->dataType(), permutations->dataType(), lu_, (context, input, output, permutations),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);
}
#endif

#if !defined(HAVE_ZLUDA)
// cuSOLVER's LU factorization (getrf) and solve (getrs) for the two types it factorizes
static cusolverStatus_t getrfBufferSize(cusolverDnHandle_t handle, int n, float *a, int *lwork) {
  return cusolverDnSgetrf_bufferSize(handle, n, n, a, n, lwork);
}
static cusolverStatus_t getrfBufferSize(cusolverDnHandle_t handle, int n, double *a, int *lwork) {
  return cusolverDnDgetrf_bufferSize(handle, n, n, a, n, lwork);
}
static cusolverStatus_t getrf(cusolverDnHandle_t handle, int n, float *a, float *work, int *pivots, int *info) {
  return cusolverDnSgetrf(handle, n, n, a, n, work, pivots, info);
}
static cusolverStatus_t getrf(cusolverDnHandle_t handle, int n, double *a, double *work, int *pivots, int *info) {
  return cusolverDnDgetrf(handle, n, n, a, n, work, pivots, info);
}
static cusolverStatus_t getrs(cusolverDnHandle_t handle, cublasOperation_t trans, int n, const float *a,
                              const int *pivots, float *b, int *info) {
  return cusolverDnSgetrs(handle, trans, n, n, a, n, pivots, b, n, info);
}
static cusolverStatus_t getrs(cusolverDnHandle_t handle, cublasOperation_t trans, int n, const double *a,
                              const int *pivots, double *b, int *info) {
  return cusolverDnDgetrs(handle, trans, n, n, a, n, pivots, b, n, info);
}
#endif

// ------------------------------------------------------------------------------------------------------------------ //
// LU-factorizes the n x n matrices of a batch (n * n elements apart) in place with partial pivoting: the pivots of
// matrix m go to pivots + m * n (1-based rows) and getrf's info to infos[m] (k > 0: U's k-th pivot is zero). cuSOLVER
// works on column-major matrices, so it factorizes whatever matrix the buffer holds column-major: a row-major A
// buffer is A^T (det A = det A^T), a column-major copy of A is A itself. A null `pivots` factorizes without pivoting
// (getrf's own no-pivot mode). Nothing is read back to the host: the info words stay on the device.
template <typename F>
static void luBatch_(LaunchContext *context, F *a, int *pivots, int *infos, LongType n, LongType batch) {
#if defined(HAVE_ZLUDA)
  THROW_EXCEPTION("LU factorization requires cuSolver and is not supported by the ZLUDA backend");
#else
  auto stream = context->getCudaStream();
  // The old per-matrix custom-kernel batch loop (copyTadToMatrix + determinantKernel, driven by a
  // PointersManager-staged device-resident 1.0) was superseded by cuSolver's native batched getrf
  // below: determinant_/logAbsDeterminant_ now both route through determinantFromLu_, which sums
  // log|U_ii| from this LU batch instead of taking log of a (possibly overflowing/underflowing)
  // product. copyTadToMatrix/determinantKernel no longer exist in this file, so the old call site
  // would not even compile here -- luBatch_'s own signature (F*, pivots, infos; no output/input/
  // batchSize/packX/matrix in scope) requires this cuSolver arm.
  // ADR-0159 B6 item (B): no deviceMutex() lock here -- getCusolverHandle() now returns a
  // thread-local cusolverDnHandle_t (CublasHelper::solverThreadLocal), never shared across
  // threads, so setStream+enqueue on it cannot race the way a per-device shared handle could.
  auto handle = reinterpret_cast<cusolverDnHandle_t *>(context->getCusolverHandle());
  auto status = cusolverDnSetStream(*handle, *stream);
  if (status != CUSOLVER_STATUS_SUCCESS) {
    std::string msg = "helpers::luBatch_: Cannot set up stream for cuda solver; Error code: [" + std::to_string(status) + "]";
    THROW_EXCEPTION(msg.c_str());
  }
  const int dim = static_cast<int>(n);
  int lwork = 0;
  status = getrfBufferSize(*handle, dim, a, &lwork);
  if (status != CUSOLVER_STATUS_SUCCESS) {
    std::string msg = "helpers::luBatch_: Cannot size the LU workspace; Error code: [" + std::to_string(status) + "]";
    THROW_EXCEPTION(msg.c_str());
  }
  // RAII scratch (VendorWorkspace, ADR-0159 B6 item (A)): released on scope exit on every path,
  // including a THROW_EXCEPTION out of the getrf loop below -- the manual pool.allocate()/
  // pool.free() pairing this replaced leaked the workspace on that path.
  VendorWorkspace workWs(context, sizeof(F) * static_cast<size_t>(lwork > 0 ? lwork : 1), "LU workspace");
  auto work = reinterpret_cast<F *>(workWs.data());
  for (LongType m = 0; m < batch; m++) {
    status = getrf(*handle, dim, a + m * n * n, work, pivots != nullptr ? pivots + m * n : nullptr, infos + m);
    if (status != CUSOLVER_STATUS_SUCCESS) {
      std::string msg = "helpers::luBatch_: LU factorization failed; Error code: [" + std::to_string(status) + "]";
      THROW_EXCEPTION(msg.c_str());
    }
  }
#endif
}

// ------------------------------------------------------------------------------------------------------------------ //
// The LINALG region's layout bridge (kernelspec/LinalgContract.h): a batch of row-major n x n matrices, any view, to
// and from the column-major work buffer cuSOLVER factorizes. Each element is reached through the array's own shape
// and strides (logical C-order linear index -> coordinates -> offset), so offset, stepped and F-order views are read
// and written correctly. Grid-stride over the batch's n * n * batch elements.
template <typename T, typename F>
static SD_KERNEL void linalgColumnMajorGatherKernel(const T *x, const LongType *xShapeInfo, F *dst, LongType n,
                                                    LongType total) {
  const int rank = shape::rank(xShapeInfo);
  const LongType *shapeOf = shape::shapeOf(xShapeInfo);
  const LongType *strideOf = shape::stride(xShapeInfo);
  const LongType n2 = n * n;
  LongType coords[SD_MAX_RANK];
  for (LongType e = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; e < total;
       e += static_cast<LongType>(gridDim.x) * blockDim.x) {
    // dst[m n^2 + c n + r] = A_m(r, c)
    const LongType m = e / n2, within = e % n2, c = within / n, r = within % n;
    const LongType linearIndex = m * n2 + r * n + c;
    LongType xOffset;
    INDEX2COORDS(linearIndex, rank, shapeOf, coords);
    COORDS2INDEX(rank, strideOf, coords, xOffset);
    dst[e] = static_cast<F>(x[xOffset]);
  }
}

template <typename F, typename T>
static SD_KERNEL void linalgColumnMajorScatterKernel(const F *src, T *z, const LongType *zShapeInfo, LongType n,
                                                     LongType total) {
  const int rank = shape::rank(zShapeInfo);
  const LongType *shapeOf = shape::shapeOf(zShapeInfo);
  const LongType *strideOf = shape::stride(zShapeInfo);
  const LongType n2 = n * n;
  LongType coords[SD_MAX_RANK];
  for (LongType e = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; e < total;
       e += static_cast<LongType>(gridDim.x) * blockDim.x) {
    // z_m(r, c) = src[m n^2 + c n + r], e the logical C-order index of (m, r, c)
    const LongType m = e / n2, within = e % n2, r = within / n, c = within % n;
    LongType zOffset;
    INDEX2COORDS(e, rank, shapeOf, coords);
    COORDS2INDEX(rank, strideOf, coords, zOffset);
    z[zOffset] = static_cast<T>(src[m * n2 + c * n + r]);
  }
}

// lu's permutation output from getrf's 1-based swap sequences, through the region's one conversion
// (kernelspec::pivotSwapsToPermutation): row i of P A is row perm[i] of A. Each permutation vector is the last axis
// of `perm`, so its first element is reached through the array's shape/strides and the rest one last-axis stride
// apart. One thread per matrix (grid-stride).
template <typename I>
static SD_KERNEL void luPermutationKernel(const int *pivots, I *perm, const LongType *permShapeInfo, LongType n,
                                          LongType batch) {
  const int rank = shape::rank(permShapeInfo);
  const LongType *shapeOf = shape::shapeOf(permShapeInfo);
  const LongType *strideOf = shape::stride(permShapeInfo);
  const LongType lastStride = strideOf[rank - 1];
  LongType coords[SD_MAX_RANK];
  for (LongType m = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; m < batch;
       m += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType firstOffset;
    INDEX2COORDS(m * n, rank, shapeOf, coords);
    COORDS2INDEX(rank, strideOf, coords, firstOffset);
    kernelspec::pivotSwapsToPermutation(pivots + m * n, n, n, 1, perm + firstOffset, lastStride);
  }
}

// lu through cuSOLVER getrf on the context stream, nothing read back to the host (capture-safe):
//   1. a column-major work copy of every matrix (so cuSOLVER factorizes A itself and pivots A's rows, like the
//      native helpers), in the LINALG work type (FLOAT32 for HALF/BFLOAT16);
//   2. getrf per matrix (luBatch_), the info words left on the device: a zero pivot column is the region's
//      SINGULAR_CONTINUES -- no exchange, no scaling, U_kk = 0 -- which getrf already does;
//   3. the packed L\U factors written back row-major through the output's strides, and the permutation from the
//      swap sequences. A null permutation output factorizes without pivoting.
#if !defined(HAVE_ZLUDA)
template <typename T, typename I>
static void lu_(LaunchContext *context, NDArray *input, NDArray *output, NDArray *permutationVectors) {
  using F = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
  const LongType n = input->sizeAt(-1);
  const LongType total = input->lengthOf();
  if (n == 0 || total == 0) return;
  const LongType batch = total / (n * n);

  auto stream = context->getCudaStream();
  // RAII scratch (VendorWorkspace, ADR-0159 B6 item (A)): released on scope exit on every path.
  // A null permutationVectors asks VendorWorkspace for 0 bytes, which (like the pool.allocate()
  // this replaced) returns a null pivots pointer -- not an allocation failure.
  VendorWorkspace workWs(context, sizeof(F) * static_cast<size_t>(total), "LU work");
  VendorWorkspace pivotsWs(context,
                           permutationVectors != nullptr ? sizeof(int) * static_cast<size_t>(n * batch) : 0,
                           "LU pivots");
  VendorWorkspace infosWs(context, sizeof(int) * static_cast<size_t>(batch), "LU infos");
  auto work = reinterpret_cast<F *>(workWs.data());
  auto pivots = reinterpret_cast<int *>(pivotsWs.data());
  auto infos = reinterpret_cast<int *>(infosWs.data());

  NDArray::prepareSpecialUse({output, permutationVectors}, {input});
  const dim3 dims = getLaunchDims("lup");
  linalgColumnMajorGatherKernel<T, F><<<dims.x, dims.y, 0, *stream>>>(
      reinterpret_cast<const T *>(input->specialBuffer()), input->specialShapeInfo(), work, n, total);
  sd::DebugHelper::checkErrorCode(stream, "linalgColumnMajorGatherKernel failed");

  luBatch_<F>(context, work, pivots, infos, n, batch);

  linalgColumnMajorScatterKernel<F, T><<<dims.x, dims.y, 0, *stream>>>(
      work, reinterpret_cast<T *>(output->specialBuffer()), output->specialShapeInfo(), n, total);
  sd::DebugHelper::checkErrorCode(stream, "linalgColumnMajorScatterKernel failed");
  if (permutationVectors != nullptr) {
    luPermutationKernel<I><<<dims.x, dims.y, 0, *stream>>>(
        pivots, reinterpret_cast<I *>(permutationVectors->specialBuffer()), permutationVectors->specialShapeInfo(), n,
        batch);
    sd::DebugHelper::checkErrorCode(stream, "luPermutationKernel failed");
  }
  NDArray::registerSpecialUse({output, permutationVectors}, {input});

  // workWs/pivotsWs/infosWs release here (scope exit): stream-ordered frees that wait for the
  // kernels above on *stream, on every path including an exception unwind.
}

// Every float type the op declares (lu's ALL_FLOATS, like the CPU helper).
void lu(LaunchContext *context, NDArray *input, NDArray *output, NDArray *permutations) {
  BUILD_DOUBLE_SELECTOR(input->dataType(), permutations->dataType(), lu_, (context, input, output, permutations),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);
}
#endif

// ------------------------------------------------------------------------------------------------------------------ //
// det A = (-1)^(row exchanges) * prod U_ii and log |det A| = sum log |U_ii| from luBatch_'s factors (det A^T = det A);
// each output element is reached through the output's own strides
template <typename F, typename T>
static SD_KERNEL void determinantFromLuKernel(const F *factors, const int *pivots, LongType n, LongType batch,
                                              bool logAbs, T *output, const LongType *outputShape) {
  const int outputRank = shape::rank(outputShape);
  const LongType *outputShapeOf = shape::shapeOf(outputShape);
  const LongType *outputStride = shape::stride(outputShape);
  LongType zCoords[SD_MAX_RANK];

  for (LongType m = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; m < batch;
       m += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const F *lu = factors + m * n * n;
    const int *p = pivots + m * n;
    F value = logAbs ? static_cast<F>(0) : static_cast<F>(1);
    bool negative = false, singular = false;
    for (LongType e = 0; e < n; e++) {
      const F u = lu[e * n + e];
      if (u == static_cast<F>(0)) singular = true;
      if (logAbs)
        value += math::sd_log<F, F>(math::sd_abs<F, F>(u));
      else
        value *= u;
      // the pivots are 1-based rows: a pivot other than row e + 1 is a row exchange
      if (p[e] != e + 1) negative = !negative;
    }
    if (!logAbs && negative) value = -value;
    // a zero pivot is a singular matrix: log |det| = -inf (sd_log takes log 0 as log epsilon)
    if (logAbs && singular) value = -DataTypeUtils::infinityOrMax<F>();

    LongType zOffset;
    INDEX2COORDS(m, outputRank, outputShapeOf, zCoords);
    COORDS2INDEX(outputRank, outputStride, zCoords, zOffset);
    output[zOffset] = static_cast<T>(value);
  }
}

template <typename T>
static Status determinantFromLu_(LaunchContext *context, NDArray *input, NDArray *output, bool logAbs) {
  const LongType n = input->sizeAt(-1);
  const LongType batch = output->lengthOf();
  if (batch == 0) return Status::OK;
  if (n == 0) {  // the determinant of a 0 x 0 matrix is 1
    float value = logAbs ? 0.f : 1.f;
    output->assign(value);
    return Status::OK;
  }
  // cuSOLVER factorizes FLOAT32 and DOUBLE matrices: the other types are factorized in FLOAT32
  const DataType workType = DataTypeUtils::fromT<T>() == DOUBLE ? DOUBLE : FLOAT32;
  std::vector<LongType> shape(input->shapeOf(), input->shapeOf() + input->rankOf());
  NDArray factors('c', shape, workType, context);
  factors.assign(input);

  auto stream = context->getCudaStream();
  // RAII scratch (VendorWorkspace, ADR-0159 B6 item (A)): released on scope exit on every path,
  // including a THROW_EXCEPTION out of luBatch_ between allocation and the explicit frees the
  // manual pool.allocate()/pool.free() pairing this replaced used to leak on.
  VendorWorkspace pivotsWs(context, sizeof(int) * static_cast<size_t>(n * batch), "determinant pivots");
  VendorWorkspace infosWs(context, sizeof(int) * static_cast<size_t>(batch), "determinant infos");
  auto pivots = reinterpret_cast<int *>(pivotsWs.data());
  auto infos = reinterpret_cast<int *>(infosWs.data());

  std::vector<NDArray *> factorsList{&factors};
  std::vector<NDArray *> outputList{output};

  NDArray::prepareSpecialUse(factorsList, {});
  if (workType == DOUBLE)
    luBatch_<double>(context, reinterpret_cast<double *>(factors.specialBuffer()), pivots, infos, n, batch);
  else
    luBatch_<float>(context, reinterpret_cast<float *>(factors.specialBuffer()), pivots, infos, n, batch);
  NDArray::registerSpecialUse(factorsList, {});

  NDArray::prepareSpecialUse(outputList, factorsList);
  dim3 launchDims = getLaunchDims("logAbsDeterminant");
  auto outputBuf = reinterpret_cast<T *>(output->specialBuffer());
  if (workType == DOUBLE)
    determinantFromLuKernel<double, T><<<launchDims.x, launchDims.y, 0, *stream>>>(
        reinterpret_cast<const double *>(factors.specialBuffer()), pivots, n, batch, logAbs, outputBuf,
        output->specialShapeInfo());
  else
    determinantFromLuKernel<float, T><<<launchDims.x, launchDims.y, 0, *stream>>>(
        reinterpret_cast<const float *>(factors.specialBuffer()), pivots, n, batch, logAbs, outputBuf,
        output->specialShapeInfo());
  sd::DebugHelper::checkErrorCode(stream, "determinantFromLuKernel failed");
  NDArray::registerSpecialUse(outputList, factorsList);

  // pivotsWs/infosWs release here (scope exit): stream-ordered frees on every path including an
  // exception unwind.
  return Status::OK;
}

template <typename T>
static Status determinant_(LaunchContext *context, NDArray *input, NDArray *output) {
  return determinantFromLu_<T>(context, input, output, false);
}
// Every float type the ops declare: the LINALG work-type policy factorizes HALF/BFLOAT16 in FLOAT32 (BFLOAT16 was
// missing from the selectors).
BUILD_SINGLE_TEMPLATE(Status determinant_, (LaunchContext *context, NDArray *input, NDArray *output), SD_FLOAT_TYPES);

Status determinant(LaunchContext *context, NDArray *input, NDArray *output) {
  NDArray::prepareSpecialUse({output}, {input});
  // returning straight from the selector skipped the registration, leaving the device-written output unmarked
  Status status = Status::OK;
  BUILD_SINGLE_SELECTOR(input->dataType(), status = determinant_, (context, input, output), SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, {input});
  return status;
}

template <typename T>
Status logAbsDeterminant_(LaunchContext *context, NDArray *input, NDArray *output) {
  return determinantFromLu_<T>(context, input, output, true);
}
BUILD_SINGLE_TEMPLATE(Status logAbsDeterminant_, (LaunchContext *context, NDArray *input, NDArray *output), SD_FLOAT_TYPES);

Status logAbsDeterminant(LaunchContext *context, NDArray *input, NDArray *output) {
  NDArray::prepareSpecialUse({output}, {input});
  Status status = Status::OK;
  BUILD_SINGLE_SELECTOR(input->dataType(), status = logAbsDeterminant_, (context, input, output), SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, {input});
  return status;
}


// ------------------------------------------------------------------------------------------------------------------ //
// One identity matrix per matrix of the batch, written on the device: no host-staged data a graph replay would have
// to re-read.
template <typename F>
static SD_KERNEL void identityBatchKernel(F *x, LongType n, LongType total) {
  const LongType n2 = n * n;
  for (LongType e = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; e < total;
       e += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const LongType within = e % n2;
    x[e] = within / n == within % n ? static_cast<F>(1) : static_cast<F>(0);
  }
}

// LINALG SINGULAR_NAN_INVERSE (kernelspec/LinalgContract.h): a matrix whose LU factors are singular under the
// region's one rule (linalgFactorsSingular, the predicate helpers/cpu/lup.cpp inverse_ applies) gets an all-NaN
// inverse; its neighbours are untouched. The factors are judged on the device, so nothing synchronizes. One block
// per matrix (grid-stride); every thread evaluates the block-uniform predicate itself (n diagonal reads), so no
// barrier is needed.
template <typename F>
static SD_KERNEL void singularInverseKernel(const F *factors, F *inverses, LongType n, LongType batch) {
  const LongType n2 = n * n;
  for (LongType m = blockIdx.x; m < batch; m += gridDim.x) {
    if (!kernelspec::linalgFactorsSingular(factors + m * n2, n)) continue;
    F *inverse = inverses + m * n2;
    for (LongType e = threadIdx.x; e < n2; e += blockDim.x) inverse[e] = kernelspec::linalgSingularInverseValue<F>();
  }
}

// x_m[e] (C-order matrices, n * n apart) to the output through its own shape and strides.
template <typename F, typename T>
static SD_KERNEL void linalgRowMajorScatterKernel(const F *src, T *z, const LongType *zShapeInfo, LongType total) {
  const int rank = shape::rank(zShapeInfo);
  const LongType *shapeOf = shape::shapeOf(zShapeInfo);
  const LongType *strideOf = shape::stride(zShapeInfo);
  LongType coords[SD_MAX_RANK];
  for (LongType e = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; e < total;
       e += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType zOffset;
    INDEX2COORDS(e, rank, shapeOf, coords);
    COORDS2INDEX(rank, strideOf, coords, zOffset);
    z[zOffset] = static_cast<T>(src[e]);
  }
}

// Inverts the n x n matrices of a batch (n * n elements apart) with nothing read back to the host (capture-safe).
// `a` holds each matrix COLUMN-major (linalgColumnMajorGatherKernel), so getrf factorizes A itself and pivots A's rows
// like the native helpers: the singularity rule judges the same factorization on every backend. `x` holds an
// identity per matrix; getrs with CUBLAS_OP_T solves A^T Y = I, i.e. Y = (A^-1)^T stored column-major, which read
// row-major is A^-1. A singular matrix's getrs result (a division by its zero pivot) is replaced by NaN.
template <typename F>
static void invertBatch_(LaunchContext *context, F *a, F *x, LongType n, LongType batch) {
#if defined(HAVE_ZLUDA)
  THROW_EXCEPTION("Matrix inversion requires cuSolver and is not supported by the ZLUDA backend");
#else
  auto stream = context->getCudaStream();
  // RAII scratch (VendorWorkspace, ADR-0159 B6 item (A)): released on scope exit on every path,
  // including a THROW_EXCEPTION out of luBatch_/getrs below.
  VendorWorkspace pivotsWs(context, sizeof(int) * static_cast<size_t>(n * batch), "inverse pivots");
  VendorWorkspace infosWs(context, sizeof(int) * static_cast<size_t>(batch), "inverse infos");
  auto pivots = reinterpret_cast<int *>(pivotsWs.data());
  auto infos = reinterpret_cast<int *>(infosWs.data());

  luBatch_<F>(context, a, pivots, infos, n, batch);
  {
    // ADR-0159 B6 item (B): no lock here -- see the matching comment in luBatch_ above.
    auto handle = reinterpret_cast<cusolverDnHandle_t *>(context->getCusolverHandle());
    auto status = cusolverDnSetStream(*handle, *stream);
    if (status != CUSOLVER_STATUS_SUCCESS) {
      std::string msg = "helpers::inverse: Cannot set up stream for cuda solver; Error code: [" + std::to_string(status) + "]";
      THROW_EXCEPTION(msg.c_str());
    }
    const int dim = static_cast<int>(n);
    for (LongType m = 0; m < batch; m++) {
      status = getrs(*handle, CUBLAS_OP_T, dim, a + m * n * n, pivots + m * n, x + m * n * n, infos + m);
      if (status != CUSOLVER_STATUS_SUCCESS) {
        std::string msg = "helpers::inverse: Solving for the inverse failed; Error code: [" + std::to_string(status) + "]";
        THROW_EXCEPTION(msg.c_str());
      }
    }
  }

  const dim3 dims = getLaunchDims("lup");
  singularInverseKernel<F><<<dims.x, dims.y, 0, *stream>>>(a, x, n, batch);
  sd::DebugHelper::checkErrorCode(stream, "singularInverseKernel failed");

  // pivotsWs/infosWs release here (scope exit): stream-ordered frees that wait for getrf/getrs
  // and the kernel above on *stream, on every path including an exception unwind.
#endif
}

// matrix_inverse, stream-ordered end to end (capture-safe, no host synchronization): the input gathered column-major
// into the LINALG work type (FLOAT32 for HALF/BFLOAT16), an identity per matrix, invertBatch_, then the inverses
// written through the output's strides. Every input element is read into the work buffer before the output is
// written, so an in-place call (output aliasing input) is safe. Singular matrices come back NaN (SINGULAR_NAN_INVERSE)
// and the status is OK, as on every backend. The work buffers are pool allocations freed stream-ordered after the
// last kernel that reads them -- no wait on the host.
template <typename T>
static Status inverse_(LaunchContext *context, NDArray *input, NDArray *output) {
  using F = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
  const LongType n = input->sizeAt(-1);
  const LongType total = input->lengthOf();
  if (n == 0 || total == 0 || output->lengthOf() == 0) return Status::OK;
  const LongType batch = total / (n * n);
#if defined(HAVE_ZLUDA)
  // before any allocation or launch (invertBatch_ has no ZLUDA implementation either)
  THROW_EXCEPTION("Matrix inversion requires cuSolver and is not supported by the ZLUDA backend");
#endif

  auto stream = context->getCudaStream();
  // RAII scratch (VendorWorkspace, ADR-0159 B6 item (A)): released on scope exit on every path,
  // including a THROW_EXCEPTION out of invertBatch_/the kernels below.
  VendorWorkspace aWs(context, sizeof(F) * static_cast<size_t>(total), "inverse work a");
  VendorWorkspace xWs(context, sizeof(F) * static_cast<size_t>(total), "inverse work x");
  auto a = reinterpret_cast<F *>(aWs.data());
  auto x = reinterpret_cast<F *>(xWs.data());

  const dim3 dims = getLaunchDims("lup");
  linalgColumnMajorGatherKernel<T, F><<<dims.x, dims.y, 0, *stream>>>(
      reinterpret_cast<const T *>(input->specialBuffer()), input->specialShapeInfo(), a, n, total);
  sd::DebugHelper::checkErrorCode(stream, "linalgColumnMajorGatherKernel failed");
  identityBatchKernel<F><<<dims.x, dims.y, 0, *stream>>>(x, n, total);
  sd::DebugHelper::checkErrorCode(stream, "identityBatchKernel failed");

  invertBatch_<F>(context, a, x, n, batch);

  linalgRowMajorScatterKernel<F, T><<<dims.x, dims.y, 0, *stream>>>(
      x, reinterpret_cast<T *>(output->specialBuffer()), output->specialShapeInfo(), total);
  sd::DebugHelper::checkErrorCode(stream, "linalgRowMajorScatterKernel failed");

  // aWs/xWs release here (scope exit): stream-ordered frees on every path including an exception
  // unwind.
  return Status::OK;
}

Status inverse(LaunchContext *context, NDArray *input, NDArray *output) {
  NDArray::prepareSpecialUse({output}, {input});
  // Returning straight from the selector skipped the registration, leaving the device-written output unmarked.
  Status status = Status::OK;
  BUILD_SINGLE_SELECTOR(input->dataType(), status = inverse_, (context, input, output), SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, {input});
  return status;
}

bool checkCholeskyInput(LaunchContext *context, NDArray *input) { return true; }

template <typename F>
SD_KERNEL SD_INLINE void fillBatchKernel(F **dArrayBatch, F *buf, const LongType *offsets, LongType batchSize) {
  const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  for (LongType i = start; i < batchSize; i += step) {
    dArrayBatch[i] = buf + offsets[i];
  }
}

template <typename F>
SD_KERNEL SD_INLINE void adjustResultsKernel(F *dArray, const LongType *shape, const LongType *offsets, LongType batchSize,
                                   LongType n) {
  // auto i = blockIdx.x * blockDim.x + threadIdx.x;
  LongType *shapeOf = shape::shapeOf(shape);
  LongType *strideOf = shape::stride(shape);

  for (auto i = blockIdx.x; i < batchSize; i += gridDim.x) {
    auto current = dArray + offsets[i];
    for (auto r = threadIdx.x; r < n; r += blockDim.x) {
      for (auto c = r + 1; c < n; c++) {
        LongType posRC[] = {r, c};
        auto pos = r * n + c;
        current[pos] = 0.;
      }
    }
  }
}
// The LINALG contract's non-positive-definite Cholesky result (kernelspec/LinalgContract.h, NOT_POSITIVE_DEFINITE, the
// same rule helpers/cpu/lup.cpp cholesky_ applies): a matrix whose potrf info word is nonzero gets a NaN lower triangle
// and a zero strict upper triangle. The info words are read on the device, so nothing synchronizes (capture-safe).
// One block per matrix (grid-stride), its threads over the n * n elements; a block's branch on its own info word is
// uniform and no barrier follows it.
template <typename F>
static SD_KERNEL void choleskyNotPositiveDefiniteKernel(F *factors, const int *infos, LongType n, LongType batchSize) {
  const F nan = DataTypeUtils::nanOrZero<F>();
  const LongType n2 = n * n;
  for (LongType m = blockIdx.x; m < batchSize; m += gridDim.x) {
    if (infos[m] == 0) continue;
    F *matrix = factors + m * n2;
    for (LongType e = threadIdx.x; e < n2; e += blockDim.x) {
      const LongType r = e / n, c = e % n;
      matrix[e] = c <= r ? nan : static_cast<F>(0);
    }
  }
}

// Explicit template instantiations for CUDA kernel functions
template SD_KERNEL SD_INLINE void fillBatchKernel<float>(float **dArrayBatch, float *buf, const LongType *offsets, LongType batchSize);
template SD_KERNEL SD_INLINE void fillBatchKernel<double>(double **dArrayBatch, double *buf, const LongType *offsets, LongType batchSize);
template SD_KERNEL SD_INLINE void adjustResultsKernel<float>(float *dArray, const LongType *shape, const LongType *offsets, LongType batchSize, LongType n);
template SD_KERNEL SD_INLINE void adjustResultsKernel<double>(double *dArray, const LongType *shape, const LongType *offsets, LongType batchSize, LongType n);

#if !defined(HAVE_ZLUDA)
// potrfBatched on the launch context's cuSOLVER handle bound to its stream (thread-local,
// ADR-0159 B6 item (B) -- no device mutex needed, unlike before; luBatch_/invertBatch_/svd.cu
// dropped theirs the same way). A per-call cusolverDnCreate/cusolverDnDestroy pair was a
// device-wide implicit synchronization and could not be captured.
static cusolverStatus_t potrfBatched(cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, float **batch, int lda,
                                     int *infos, int batchSize) {
  return cusolverDnSpotrfBatched(handle, uplo, n, batch, lda, infos, batchSize);
}
static cusolverStatus_t potrfBatched(cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, double **batch, int lda,
                                     int *infos, int batchSize) {
  return cusolverDnDpotrfBatched(handle, uplo, n, batch, lda, infos, batchSize);
}

template <typename F>
static cusolverStatus_t contextPotrfBatched(LaunchContext *context, cublasFillMode_t uplo, int n, F **batch, int lda,
                                            int *infos, int batchSize) {
  // ADR-0159 B6 item (B): no lock here -- see the matching comment in luBatch_ above.
  auto handle = reinterpret_cast<cusolverDnHandle_t *>(context->getCusolverHandle());
  auto status = cusolverDnSetStream(*handle, *context->getCudaStream());
  if (status != CUSOLVER_STATUS_SUCCESS) return status;
  return potrfBatched(*handle, uplo, n, batch, lda, infos, batchSize);
}
#endif

template <typename F>
Status cholesky__(LaunchContext *context, NDArray *input, NDArray *output, bool inplace) {
#if defined(HAVE_ZLUDA)
  THROW_EXCEPTION("Cholesky factorization requires cuSolver and is not supported by the ZLUDA backend");
  // THROW_EXCEPTION is not declared [[noreturn]], so MSVC requires this.
  return Status::OK;
#else
  if (!inplace) output->assign(input);
  // the batch pointers below step n * n elements per matrix: the factorization works on a C-order copy
  auto tempOutput = output->dup('c');
  auto n = input->sizeAt(-1);
  auto n2 = n * n;
  NDArray::prepareSpecialUse({output}, {input});

  cusolverStatus_t status = CUSOLVER_STATUS_SUCCESS;
  F **dArrayBatch = nullptr;
  // Compute batch size directly: product of all dims except the last two.
  // TAD along {rank-2, rank-1} on rank-2 arrays produces per-element scalar TADs
  // (batchSize = n*n) because dimsToExclude is empty, which is wrong for batch
  // matrix ops that need batchSize = 1 for a single matrix.
  const LongType rank = tempOutput->rankOf();
  LongType batchSize = 1;
  for (LongType d = 0; d < rank - 2; d++) {
    batchSize *= tempOutput->sizeAt(d);
  }
  int *dInfoArray = nullptr;
  auto stream = context->getCudaStream();
  // Stream-ordered temporaries on the launch stream, released when the manager leaves scope.
  // replicatePointer stages the host tables (copied into the capture workspace under capture),
  // so the host vectors may die right after the call.
  PointersManager manager(context, "helpers::cholesky_");
  dInfoArray = reinterpret_cast<int*>(manager.allocateDevMem(sizeof(LongType) * batchSize));
  // Build batch pointer array on host: each n×n matrix is n2 elements apart.
  {
    auto baseBuf = reinterpret_cast<F*>(tempOutput->specialBuffer());
    std::vector<F*> hostBatchPtrs(batchSize);
    for (LongType i = 0; i < batchSize; i++) {
      hostBatchPtrs[i] = baseBuf + i * n2;
    }
    dArrayBatch = reinterpret_cast<F**>(manager.replicatePointer(hostBatchPtrs.data(), sizeof(F*) * batchSize));
  }

  // cuSOLVER's internal potrfBatched kernel uses 32-element tiles. When n < 32 it reads
  // past the n×n matrix. Pad each matrix to lda=32 so the tiling never OOBs.
  const cublasFillMode_t uplo = CUBLAS_FILL_MODE_UPPER;
  const int lda = (n < 32) ? 32 : static_cast<int>(n);

  if (n < 32) {
    // cuSOLVER potrfBatched uses 32-element tiles internally — OOB when lda < 32.
    // Create a padded NDArray [batchSize, lda, lda] so TAD gives correct offsets,
    // then use fillBatchKernel + potrfBatched with lda=32 — same pattern as n>=32.
    std::vector<LongType> paddedShape;
    if (batchSize > 1)
      paddedShape = {batchSize, static_cast<LongType>(lda), static_cast<LongType>(lda)};
    else
      paddedShape = {static_cast<LongType>(lda), static_cast<LongType>(lda)};

    auto paddedArr = NDArrayFactory::create_('c', paddedShape, input->dataType(), context);
    paddedArr->nullify();  // zero-fill

    // Copy each n×n matrix into the top-left corner of each lda×lda padded matrix using kernel.
    // Both arrays are C-order contiguous, so we know the exact layout without TAD:
    //   tempOutput: batch stride = n*n, row stride = n
    //   paddedArr:  batch stride = lda*lda, row stride = lda
    auto tempBuf = reinterpret_cast<F*>(tempOutput->specialBuffer());
    auto paddedBuf = reinterpret_cast<F*>(paddedArr->specialBuffer());
    // copyPaddedBatch is grid-stride over the n * n elements and uses no shared memory: the named launch covers it
    const dim3 copyDims = getLaunchDims("lup");
    for (LongType i = 0; i < batchSize; i++) {
      copyPaddedBatch<F><<<copyDims.x, copyDims.y, 0, *stream>>>(
          tempBuf, static_cast<LongType>(n * n), static_cast<LongType>(n),
          paddedBuf, static_cast<LongType>(lda * lda), static_cast<LongType>(lda),
          i, n);
    }
    sd::DebugHelper::checkErrorCode(stream, "copyPaddedBatch (to padded) failed");


    // Build batch pointer array on host and copy to device.
    // Each pointer = paddedBuf + batch * lda * lda (contiguous C-order matrices).
    std::vector<F*> hostPtrs(batchSize);
    for (LongType i = 0; i < batchSize; i++) {
      hostPtrs[i] = paddedBuf + i * lda * lda;
    }
    F **paddedBatch = reinterpret_cast<F**>(manager.replicatePointer(hostPtrs.data(), sizeof(F*) * batchSize));

    status = contextPotrfBatched<F>(context, uplo, static_cast<int>(n), paddedBatch, lda, dInfoArray,
                                    static_cast<int>(batchSize));

    if (CUSOLVER_STATUS_SUCCESS != status) {
      NDArray::registerSpecialUse({paddedArr}, {});
      delete paddedArr;
      { std::string msg = "helpers::cholesky_: Cholesky factorization failed for batch; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }
    }


    // Copy results back: padded lda×lda -> original n×n using kernel
    for (LongType i = 0; i < batchSize; i++) {
      copyPaddedBatch<F><<<copyDims.x, copyDims.y, 0, *stream>>>(
          paddedBuf, static_cast<LongType>(lda * lda), static_cast<LongType>(lda),
          tempBuf, static_cast<LongType>(n * n), static_cast<LongType>(n),
          i, n);
    }
    sd::DebugHelper::checkErrorCode(stream, "copyPaddedBatch (from padded) failed");

    // Record the padded scratch writes so its stream-ordered DataBuffer free waits for them.
    NDArray::registerSpecialUse({paddedArr}, {});
    delete paddedArr;
  } else {
    // n >= 32: no padding needed, use original batch pointers directly
    status = contextPotrfBatched<F>(context, uplo, static_cast<int>(n), dArrayBatch, static_cast<int>(n), dInfoArray,
                                    static_cast<int>(batchSize));

    if (CUSOLVER_STATUS_SUCCESS != status) {
      { std::string msg = "helpers::cholesky_: Cholesky factorization failed for batch; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }
    }

  }

  // Build batch offsets for adjustResultsKernel: each matrix is n2 elements apart.
  std::vector<LongType> hostOffsets(batchSize);
  for (LongType i = 0; i < batchSize; i++) {
    hostOffsets[i] = i * n2;
  }
  auto devOffsets = reinterpret_cast<const LongType*>(
      manager.replicatePointer(hostOffsets.data(), sizeof(LongType) * batchSize));

  // the kernel strides over the matrices by block and over the rows by thread: any launch size covers them
  dim3 adjustDims = getLaunchDims("lup");
  adjustResultsKernel<F><<<adjustDims.x, adjustDims.y, 0, *stream>>>(reinterpret_cast<F *>(tempOutput->specialBuffer()),
                                                                     tempOutput->specialShapeInfo(), devOffsets,
                                                                     batchSize, n);
  sd::DebugHelper::checkErrorCode(stream, "adjustResultsKernel failed");

  choleskyNotPositiveDefiniteKernel<F><<<adjustDims.x, adjustDims.y, 0, *stream>>>(
      reinterpret_cast<F *>(tempOutput->specialBuffer()), dInfoArray, n, batchSize);
  sd::DebugHelper::checkErrorCode(stream, "choleskyNotPositiveDefiniteKernel failed");

  // cuSOLVER and the copy kernels wrote tempOutput on *stream: record that write so the assign
  // below (whatever stream it runs on) and tempOutput's stream-ordered free are ordered after it.
  NDArray::registerSpecialUse({tempOutput}, {});

  if (!inplace)
    output->assign(tempOutput);
  else
    input->assign(tempOutput);

  delete tempOutput;
  NDArray::registerSpecialUse({output}, {input});
  return Status::OK;
#endif
}

//    template <typename T>
Status cholesky_(LaunchContext *context, NDArray *input, NDArray *output, bool inplace) {
  NDArray::prepareSpecialUse({output}, {input});
  if (input->dataType() == DOUBLE)
    cholesky__<double>(context, input, output, inplace);
  else if (input->dataType() == FLOAT32)
    cholesky__<float>(context, input, output, inplace);
  else {
    auto* shapePtr = input->getShapeAsVector();
    std::vector<sd::LongType> shape = *shapePtr;
    delete shapePtr;
    NDArray *tempOutput = NDArrayFactory::create_('c', shape, FLOAT32, context);
    tempOutput->assign(input);
    cholesky__<float>(context, tempOutput, tempOutput, true);
    output->assign(tempOutput);
    delete tempOutput;
  }
  NDArray::registerSpecialUse({output}, {input});
  return Status::OK;
}

Status cholesky(LaunchContext *context, NDArray *input, NDArray *output, bool inplace) {
  return cholesky_(context, input, output, inplace);
}

BUILD_SINGLE_TEMPLATE( sd::Status inverse_, (sd::LaunchContext * context, NDArray *input, NDArray *output),
                      SD_FLOAT_TYPES);

// log det A = sum over the diagonal of A's Cholesky factor L of log(L_ii^2). The factors are a C-order copy, n * n
// elements apart; each output element is reached through the output's own strides, whatever its rank.
template <typename T>
static SD_KERNEL void logDetKernel(const T *factors, LongType n, LongType batchNum, T *output,
                                   const LongType *outputShape) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const int outputRank = shape::rank(outputShape);
  const LongType *outputShapeOf = shape::shapeOf(outputShape);
  const LongType *outputStride = shape::stride(outputShape);
  LongType zCoords[SD_MAX_RANK];

  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < batchNum;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const T *current = factors + i * n * n;
    AccT sum = static_cast<AccT>(0);
    for (LongType e = 0; e < n; e++) {
      const AccT diagonal = static_cast<AccT>(current[e * n + e]);
      sum += math::sd_log<AccT, AccT>(diagonal * diagonal);
    }
    LongType zOffset;
    INDEX2COORDS(i, outputRank, outputShapeOf, zCoords);
    COORDS2INDEX(outputRank, outputStride, zCoords, zOffset);
    output[zOffset] = static_cast<T>(sum);
  }
}

template <typename T>
Status logdetFunctor_(LaunchContext *context, NDArray *input, NDArray *output) {
  NDArray::prepareSpecialUse({output}, {input});
  auto stream = context->getCudaStream();
  // logDetKernel (above) takes (factors, n, batchNum, output, outputShape), computing log|det| as a
  // sum of log(diagonal^2) from the Cholesky factor's diagonal -- numerically stable, unlike logging
  // a product. The old TAD-pack-based 7-arg call site (tempOutput/packX) matched a different, now-
  // removed kernel overload and would not compile against this signature.
  // the Cholesky factors go to a C-order array of their own: the input stays as it is
  NDArray *factors = input->dup('c');
  cholesky(context, input, factors, false);

  const LongType n = input->sizeAt(-1);
  const LongType batchNum = output->lengthOf();
  dim3 launchDims = getLaunchDims("logAbsDeterminant");
  logDetKernel<T><<<launchDims.x, launchDims.y, 0, *stream>>>(reinterpret_cast<const T *>(factors->specialBuffer()), n,
                                                             batchNum, reinterpret_cast<T *>(output->specialBuffer()),
                                                             output->specialShapeInfo());
  sd::DebugHelper::checkErrorCode(stream, "logDetKernel failed");

  NDArray::registerSpecialUse({output}, {input});
  delete factors;
  return Status::OK;
}
BUILD_SINGLE_TEMPLATE(Status logdetFunctor_, (LaunchContext *context, NDArray *input, NDArray *output), SD_FLOAT_TYPES);

Status logdetFunctor(LaunchContext *context, NDArray *input, NDArray *output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), return logdetFunctor_, (context, input, output), SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
