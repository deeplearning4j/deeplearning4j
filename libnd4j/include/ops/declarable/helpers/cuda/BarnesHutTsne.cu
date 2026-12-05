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
// @author George A. Shulinok <sgazeos@gmail.com>, created on 4/18/2019
//
#include <array/NDArrayFactory.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <helpers/shape.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/BarnesHutTsne.h>
#include <ops/declarable/helpers/prefix.h>


namespace sd {
namespace ops {
namespace helpers {
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// count rows kernel - count input pRows and pCols and put result onto pRowCounts
// pRowCounts - array of ints, with length N
// pRows - array of ints with length N, vals from 0 to N-1
// pCols - array of ints with length < N and vals between 0 and max(pRows)
//
static SD_KERNEL void countRowsKernel(int* pRowCounts, int const* pRows, int const* pCols, LongType N) {
  LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x;
  LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;
  for (LongType n = threadIdx.x + start; n < N; n += step) {
    int begin = pRows[n];    //->e<int>(n);
    int end = pRows[n + 1];  // rowP->e<int>(n + 1);
    for (int i = begin; i < end; i++) {
      bool present = false;
      // loop between near pRows
      for (int m = pRows[pCols[i]]; m < pRows[pCols[i] + 1]; m++)
        if (pCols[m] == n) {  // mark index as existed with columns array
          present = true;
          break;
        }

      atomicAdd(&pRowCounts[n], 1);

      if (!present)  // increment row counter for given index
        atomicAdd(&pRowCounts[pCols[i]], 1);
    }
  }
}
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// row counter caller
LongType barnes_row_count(NDArray* rowP, NDArray* colP, LongType N, NDArray& rowCounts) {
  auto stream = rowCounts.getContext()->getCudaStream();
  // The row count is read back on the host to size the (data-dependent) outputs. Under graph
  // capture the recorded kernels have not run, so the value would be stale: reject capture.
  if (sd::DebugHelper::streamIsBeingCaptured(stream))
    THROW_EXCEPTION("barnes_row_count: data-dependent host readback is not capturable in a CUDA graph");

  // countRowsKernel atomically accumulates into rowCounts, so its current contents must be on
  // the device; register the write so the host copy is marked stale.
  NDArray::prepareSpecialUse({&rowCounts}, {rowP, colP}, true);
  int* pRowCounts = reinterpret_cast<int*>(rowCounts.specialBuffer());
  int const* pRows = reinterpret_cast<int const*>(rowP->specialBuffer());
  int const* pCols = reinterpret_cast<int const*>(colP->specialBuffer());
  dim3 barnesRowCountDims = getLaunchDims("barnesRowCount");
  countRowsKernel<<<barnesRowCountDims.x, barnesRowCountDims.y, barnesRowCountDims.z, *stream>>>(pRowCounts, pRows, pCols, N);
  sd::DebugHelper::checkErrorCode(stream, "countRows  failed");
  NDArray::registerSpecialUse({&rowCounts}, {rowP, colP});

  // e<T>() reads through DataBuffer::syncToPrimary (stream-scoped sync before the D2H).
  NDArray numElementsArr = rowCounts.sumNumber();
  auto numElements = numElementsArr.e<LongType>(0);
  return numElements;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// The [start, end) range of a dense array's last axis whose leading axes all have extent 1.
static NDArray* lastAxisRange(NDArray* array, LongType start, LongType end) {
  std::vector<LongType> idx(2 * array->rankOf(), 0);
  idx[idx.size() - 2] = start;
  idx[idx.size() - 1] = end;
  return (*array)(idx);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Shared lookup used by every symmetrize kernel below: does `row`'s CSR segment contain a
// column equal to `value`? Mirrors the inline present-check scan in the CPU reference
// (helpers/cpu/BarnesHutTsne.cpp barnes_symmetrize_, lines 79-89): that loop does NOT break on
// the first hit, so if a row ever has the same column stored more than once, the LAST matching
// index is the one whose value survives (the write statement inside the loop keeps overwriting
// the same output slot). Scan the whole segment and keep the last match for bit-exact parity,
// including that degenerate duplicate-column case. `matchIdx` (optional) receives it.
static SD_DEVICE bool findRowEntry(int const* pRows, int const* pCols, int row, int value, int* matchIdx) {
  int begin = pRows[row];
  int end = pRows[row + 1];
  bool found = false;
  for (int m = begin; m < end; m++) {
    if (pCols[m] == value) {
      found = true;
      if (matchIdx != nullptr) *matchIdx = m;
    }
  }
  return found;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// symmetrize routine kernels
//
// The CPU reference (helpers/cpu/BarnesHutTsne.cpp) fills every output row sequentially: it
// walks n = 0..N-1, and for each n walks n's own CSR entries ascending, so the *entire*
// traversal order is simply the flat index order of (rowP, colP, valP). Every stored entry
// (n, i) with column colPI either:
//   - is skipped (the symmetric mirror (colPI, n) already wrote this pair when outer=colPI,
//     which only happens when colPI < n and the mirror is present), or
//   - writes exactly one slot into row n AND one slot into row colPI (the same slot when
//     colPI == n), merging with the mirror value when present.
// Because every valid write touches row n unconditionally and row colPI only when colPI != n,
// row r's final entries interleave into three temporal bands, in CPU order:
//   Wave1: entries from OTHER rows s < r whose column is r (always included, symmetric or not).
//   Wave2: r's own CSR entries, in their stored order, skipping (present && column < r).
//   Wave3: entries from OTHER rows s > r whose column is r, but only when asymmetric (a
//          symmetric s > r pair is already covered by Wave2 when r's own scan reaches column s).
// The previous implementation used a live atomicAdd cursor (offset[row]) shared by every row
// that targets `row`; the ORDER two threads raced to claim slot 0 vs slot 1 depended on GPU
// thread scheduling, so repeated runs (or CPU vs CUDA) produced the same set of entries in a
// different order. Fixing this requires computing each row's final order as a pure function of
// (rowP, colP, valP) alone, with no atomics deciding placement.
//
// Pass 1 (symmetrizeCountIncomingKernel) + an exclusive prefix scan + Pass 2
// (symmetrizeScatterIncomingKernel) build a transpose adjacency list ("who points at me") the
// same way symRowP itself is built from rowCounts: histogram, scan, scatter. The scatter's
// internal order is irrelevant (atomics there only decide a scratch slot, not a symColP/pOutput
// position), because Pass 3 (symmetrizeGatherKernel) re-derives each entry's Wave1/Wave3 rank
// deterministically from its source row index, then writes Wave1, Wave2, Wave3 in that order.
// Cost stays O(nnz * avgDegree): each row still pays one O(degree) present-check per own entry
// (Wave2, same as before) and the Wave1/Wave3 rank computation costs O(inDegree(row)^2), which
// is the same O(nnz * avgDegree) order as the existing present-check cost.
//
// pRows - rows buffer (ints)
// pCols - column buffer (ints) with vals between 0 and max(pRows)
// pVals - values vector (floats)
// N - pRows length (number of rows)

// Pass 1: for every entry (n, i) with column colPI != n that is NOT skipped (i.e. colPI >= n,
// or colPI < n and asymmetric), count one incoming reference at inDegree[colPI]. This matches
// Wave1 (always counted when colPI < n, since then n > colPI so the skip test — present &&
// colPI < n evaluated from colPI's own row — can't apply here) and Wave3 (counted only when
// asymmetric, since a symmetric colPI > n pair is instead handled entirely by colPI's own Wave2
// scan). Self-references (colPI == n) are excluded: they resolve to a single slot inside the
// row's own Wave2 scan and must not also occupy a transpose slot.
static SD_KERNEL void symmetrizeCountIncomingKernel(int const* pRows, int const* pCols, int* inDegree, LongType N) {
  LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;

  for (LongType n = start; n < N; n += step) {
    int nI = static_cast<int>(n);
    int begin = pRows[n];
    int bound = pRows[n + 1];
    for (int i = begin; i < bound; i++) {
      int colPI = pCols[i];
      if (colPI == nI) continue;
      bool present = findRowEntry(pRows, pCols, colPI, nI, nullptr);
      bool skip = present && (colPI < nI);
      if (!skip) atomicAdd(&inDegree[colPI], 1);
    }
  }
}

// Pass 2: scatter (sourceRow, flatIndex) into the bucket for column colPI, using transposeOffsets
// (the exclusive prefix scan of inDegree) as each bucket's base and a zero-initialized cursor
// for the position within the bucket. The within-bucket order produced by this atomicAdd is
// unordered by design — symmetrizeGatherKernel re-sorts by source row deterministically — so
// this atomic does not decide any symColP/pOutput placement.
static SD_KERNEL void symmetrizeScatterIncomingKernel(int const* pRows, int const* pCols,
                                                      int const* transposeOffsets, int* transposeCursor,
                                                      int* transposeSourceRow, int* transposeFlatIndex,
                                                      LongType N) {
  LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;

  for (LongType n = start; n < N; n += step) {
    int nI = static_cast<int>(n);
    int begin = pRows[n];
    int bound = pRows[n + 1];
    for (int i = begin; i < bound; i++) {
      int colPI = pCols[i];
      if (colPI == nI) continue;
      bool present = findRowEntry(pRows, pCols, colPI, nI, nullptr);
      bool skip = present && (colPI < nI);
      if (skip) continue;
      int slot = transposeOffsets[colPI] + atomicAdd(&transposeCursor[colPI], 1);
      transposeSourceRow[slot] = nI;
      transposeFlatIndex[slot] = i;
    }
  }
}

// Pass 3: build row r's final entries by assembling Wave1, Wave2, Wave3 in that exact order.
// Every count and rank below is a pure function of (pRows, pCols, r, the transpose bucket); no
// atomic decides a symColP/pOutput position, so repeated runs and CPU vs CUDA agree exactly.
template <typename T>
static SD_KERNEL void symmetrizeGatherKernel(int const* pRows, int const* pCols, T const* pVals,
                                             int const* transposeOffsets, int const* transposeSourceRow,
                                             int const* transposeFlatIndex, int const* symRowP, int* symColP,
                                             T* pOutput, LongType N) {
  LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;

  for (LongType r = start; r < N; r += step) {
    int rI = static_cast<int>(r);
    int base = symRowP[r];
    int bucketBegin = transposeOffsets[r];
    int bucketEnd = transposeOffsets[r + 1];

    // Wave1: incoming entries from source rows < r, in ascending source-row order. Ties (which
    // should not occur for a well-formed CSR row, but are broken deterministically regardless)
    // resolve by ascending original flat index.
    int wave1Count = 0;
    for (int b = bucketBegin; b < bucketEnd; b++)
      if (transposeSourceRow[b] < rI) wave1Count++;

    for (int b = bucketBegin; b < bucketEnd; b++) {
      int srcRow = transposeSourceRow[b];
      if (srcRow >= rI) continue;
      int flatIdx = transposeFlatIndex[b];
      int rank = 0;
      for (int b2 = bucketBegin; b2 < bucketEnd; b2++) {
        int srcRow2 = transposeSourceRow[b2];
        if (srcRow2 >= rI) continue;
        if (srcRow2 < srcRow || (srcRow2 == srcRow && transposeFlatIndex[b2] < flatIdx)) rank++;
      }
      int mirrorIdx = -1;
      bool present = findRowEntry(pRows, pCols, rI, srcRow, &mirrorIdx);
      T value = present ? (pVals[flatIdx] + pVals[mirrorIdx]) : pVals[flatIdx];
      symColP[base + rank] = srcRow;
      pOutput[base + rank] = value;
    }

    // Wave2: r's own CSR entries, in stored order, skipping (present && column < r) — those
    // pairs were already written above as part of Wave1 when the other endpoint's row scanned
    // its own entries and found the mirror back to r.
    int localCounter = wave1Count;
    int begin = pRows[r];
    int bound = pRows[r + 1];
    for (int i = begin; i < bound; i++) {
      int colPI = pCols[i];
      int mirrorIdx = -1;
      bool present = findRowEntry(pRows, pCols, colPI, rI, &mirrorIdx);
      if (present && colPI < rI) continue;
      T value = present ? (pVals[i] + pVals[mirrorIdx]) : pVals[i];
      symColP[base + localCounter] = colPI;
      pOutput[base + localCounter] = value;
      localCounter++;
    }
    int wave2End = localCounter;

    // Wave3: incoming entries from source rows > r. By construction (see
    // symmetrizeCountIncomingKernel/symmetrizeScatterIncomingKernel) every such bucket entry is
    // asymmetric, so no mirror merge is needed here.
    for (int b = bucketBegin; b < bucketEnd; b++) {
      int srcRow = transposeSourceRow[b];
      if (srcRow <= rI) continue;
      int flatIdx = transposeFlatIndex[b];
      int rank = 0;
      for (int b2 = bucketBegin; b2 < bucketEnd; b2++) {
        int srcRow2 = transposeSourceRow[b2];
        if (srcRow2 <= rI) continue;
        if (srcRow2 < srcRow || (srcRow2 == srcRow && transposeFlatIndex[b2] < flatIdx)) rank++;
      }
      symColP[base + wave2End + rank] = srcRow;
      pOutput[base + wave2End + rank] = pVals[flatIdx];
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// symmetrize algorithm itself
//
template <typename T>
static void barnes_symmetrize_(NDArray* rowP, NDArray* colP, NDArray* valP, LongType N,
                               NDArray* outputRows, NDArray* outputCols, NDArray* outputVals, NDArray* rowCounts) {
  // Register device reads/writes instead of the former outputRows->syncToHost() (nothing on the
  // host reads outputRows here; later host reads go through the stream-scoped syncToPrimary).
  // The gather kernel below scatters into the outputs, so their current contents are kept on
  // device. Allocate every scratch array on the launch context so use/free are tracked on
  // `stream`.
  auto context = outputCols->getContext();
  auto stream = context->getCudaStream();
  LongType nnz = colP->lengthOf();
  auto inDegreeArr = NDArrayFactory::create<int>('c', {N}, context);
  auto transposeOffsetsArr = NDArrayFactory::create<int>('c', {N + 1}, context);
  auto transposeCursorArr = NDArrayFactory::create<int>('c', {N}, context);
  auto transposeSourceRowArr = NDArrayFactory::create<int>('c', {nnz > 0 ? nnz : 1}, context);
  auto transposeFlatIndexArr = NDArrayFactory::create<int>('c', {nnz > 0 ? nnz : 1}, context);
  inDegreeArr->nullify();
  transposeCursorArr->nullify();

  NDArray::prepareSpecialUse(
      {outputRows, outputCols, outputVals, inDegreeArr, transposeOffsetsArr, transposeCursorArr,
       transposeSourceRowArr, transposeFlatIndexArr},
      {rowP, colP, valP, rowCounts}, true);
  int const* pRows = reinterpret_cast<int const*>(rowP->specialBuffer());
  int* symRowP = reinterpret_cast<int*>(outputRows->specialBuffer());
  // symRowP[n] = rowCounts[0] + ... + rowCounts[n - 1] for n in [0, N], in int32 like the CPU loop:
  // a zero head, then the inclusive scan of rowCounts. One O(N) tiled device scan on this stream.
  if (outputRows->lengthOf() != N + 1 || outputRows->sizeAt(-1) != N + 1 || rowCounts->lengthOf() != N)
    THROW_EXCEPTION("barnes_symmetrize: outputRows must hold N + 1 row offsets on its last axis and rowCounts N counts");
  NDArray* symRowHead = lastAxisRange(outputRows, 0, 1);
  symRowHead->nullify();
  delete symRowHead;
  if (N > 0) {
    NDArray* symRowTail = lastAxisRange(outputRows, 1, N + 1);
    prefix(context, scalar::Add, rowCounts, symRowTail, /*exclusive=*/false, /*reverse=*/false);
    delete symRowTail;
  }

  int* symColP = reinterpret_cast<int*>(outputCols->specialBuffer());
  int const* pCols = reinterpret_cast<int const*>(colP->specialBuffer());
  T const* pVals = reinterpret_cast<T const*>(valP->specialBuffer());
  T* pOutput = reinterpret_cast<T*>(outputVals->specialBuffer());
  int* inDegree = reinterpret_cast<int*>(inDegreeArr->specialBuffer());
  int* transposeOffsets = reinterpret_cast<int*>(transposeOffsetsArr->specialBuffer());
  int* transposeCursor = reinterpret_cast<int*>(transposeCursorArr->specialBuffer());
  int* transposeSourceRow = reinterpret_cast<int*>(transposeSourceRowArr->specialBuffer());
  int* transposeFlatIndex = reinterpret_cast<int*>(transposeFlatIndexArr->specialBuffer());

  dim3 barnesSymmetrizeDims = getLaunchDims("barnesSymmetrize");

  if (N > 0) {
    // Pass 1: histogram incoming (transpose) references per target column.
    symmetrizeCountIncomingKernel<<<barnesSymmetrizeDims.x, barnesSymmetrizeDims.y, barnesSymmetrizeDims.z, *stream>>>(
        pRows, pCols, inDegree, N);
    sd::DebugHelper::checkErrorCode(stream, "symmetrizeCountIncomingKernel  failed");

    // transposeOffsets[n] = inDegree[0] + ... + inDegree[n - 1]: a zero head, then the inclusive
    // scan of inDegree — exactly the same scan shape used for symRowP above.
    NDArray* transposeHead = lastAxisRange(transposeOffsetsArr, 0, 1);
    transposeHead->nullify();
    delete transposeHead;
    NDArray* transposeTail = lastAxisRange(transposeOffsetsArr, 1, N + 1);
    prefix(context, scalar::Add, inDegreeArr, transposeTail, /*exclusive=*/false, /*reverse=*/false);
    delete transposeTail;

    // Pass 2: scatter (sourceRow, flatIndex) into each target column's bucket (unordered).
    symmetrizeScatterIncomingKernel<<<barnesSymmetrizeDims.x, barnesSymmetrizeDims.y, barnesSymmetrizeDims.z,
                                      *stream>>>(pRows, pCols, transposeOffsets, transposeCursor, transposeSourceRow,
                                                 transposeFlatIndex, N);
    sd::DebugHelper::checkErrorCode(stream, "symmetrizeScatterIncomingKernel  failed");

    // Pass 3: gather Wave1 + Wave2 + Wave3 into the final output, in CPU order, deterministically.
    symmetrizeGatherKernel<T><<<barnesSymmetrizeDims.x, barnesSymmetrizeDims.y, barnesSymmetrizeDims.z, *stream>>>(
        pRows, pCols, pVals, transposeOffsets, transposeSourceRow, transposeFlatIndex, symRowP, symColP, pOutput, N);
    sd::DebugHelper::checkErrorCode(stream, "symmetrizeGatherKernel  failed");
  }

  NDArray::registerSpecialUse(
      {outputRows, outputCols, outputVals, inDegreeArr, transposeOffsetsArr, transposeCursorArr,
       transposeSourceRowArr, transposeFlatIndexArr},
      {rowP, colP, valP, rowCounts});
  delete inDegreeArr;
  delete transposeOffsetsArr;
  delete transposeCursorArr;
  delete transposeSourceRowArr;
  delete transposeFlatIndexArr;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// symmetrize caller and adoption
//
void barnes_symmetrize(NDArray* rowP, NDArray* colP, NDArray* valP, LongType N,
                       NDArray* outputRows, NDArray* outputCols, NDArray* outputVals, NDArray* rowCounts) {
  BUILD_SINGLE_SELECTOR(valP->dataType(), barnes_symmetrize_,
                        (rowP, colP, valP, N, outputRows, outputCols, outputVals, rowCounts), SD_NUMERIC_TYPES);

  *outputVals /= 2.0;
}
BUILD_SINGLE_TEMPLATE( void barnes_symmetrize_,
                      (NDArray* rowP, NDArray* colP, NDArray* valP, sd::LongType N,
                       NDArray* outputRows, NDArray* outputCols, NDArray* outputVals, NDArray* rowCounts),
                      SD_NUMERIC_TYPES);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// edge forces implementation
//
template <typename T>
static SD_KERNEL void edgeForcesKernel(int const* pRows, int const* pCols, T const* dataP, T const* vals, T* outputP,
                                       int N, int colCount, int rowSize) {
  //        std::vector<T> buffer(colCount);

  LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;

  for (LongType n = start; n < N; n += step) {
    int start = pRows[n];
    int end = pRows[n + 1];
    int shift = n * colCount;
    for (int i = start; i < end; i++) {
      T const* thisSlice = dataP + pCols[i] * colCount;
      T res = static_cast<T>(1);

      for (int k = 0; k < colCount; k++) {
        auto valTemp = dataP[shift + k] - thisSlice[k];  // thisSlice[k];
        res += valTemp * valTemp;  // (dataP[shift + k] * dataP[shift + k] - 2 * dataP[shift + k] * thisSlice[k] +
                                   // thisSlice[k] * thisSlice[k])
      }
      res = vals[i] / res;
      for (int k = 0; k < colCount; k++)
        math::atomics::sd_atomicAdd(&outputP[shift + k], T((dataP[shift + k] - thisSlice[k]) * res));
    }
  }
}
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// edge forces algorithm
//

template <typename T>
static void barnes_edge_forces_(NDArray* rowP, NDArray * colP, NDArray * valP, int N,
                                NDArray * data, NDArray* output) {
  NDArray::prepareSpecialUse({output}, {data, rowP, colP, valP, valP});
  T const* dataP = reinterpret_cast<T const*>(data->specialBuffer());
  T const* vals = reinterpret_cast<T const*>(valP->specialBuffer());
  T* outputP = reinterpret_cast<T*>(output->specialBuffer());
  int const* pRows = reinterpret_cast<int const*>(rowP->specialBuffer());
  int const* pCols = reinterpret_cast<int const*>(colP->specialBuffer());
  int colCount = data->columns();
  // auto shift = 0;
  auto rowSize = sizeof(T) * colCount;
  auto stream = output->getContext()->getCudaStream();
  dim3 barnesEdgeForcesDims = getLaunchDims("barnesEdgeForces");
  edgeForcesKernel<T><<<barnesEdgeForcesDims.x, barnesEdgeForcesDims.y, barnesEdgeForcesDims.z, *stream>>>(pRows, pCols, dataP, vals, outputP, N, colCount, rowSize);
  sd::DebugHelper::checkErrorCode(stream, "edgeForces  failed");

  NDArray::registerSpecialUse({output}, {rowP, colP, valP, data});
}
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// edge forces caller
//
void barnes_edge_forces(NDArray* rowP, NDArray * colP, NDArray * valP, int N, NDArray* output,
                        NDArray& data) {
  NDArray* rowInt32 = rowP->dataType() != DataType::INT32 ? rowP->cast(DataType::INT32) : nullptr;
  NDArray* colInt32 = colP->dataType() != DataType::INT32 ? colP->cast(DataType::INT32) : nullptr;
  // Loop over all edges in the graph
  BUILD_SINGLE_SELECTOR(output->dataType(), barnes_edge_forces_,
                        (rowInt32 ? rowInt32 : rowP, colInt32 ? colInt32 : colP, valP, N, &data, output),
                        SD_FLOAT_TYPES);
  delete rowInt32;
  delete colInt32;
}
BUILD_SINGLE_TEMPLATE( void barnes_edge_forces_,
                      (NDArray* rowP, NDArray * colP, NDArray * valP, int N, NDArray * data,
                       NDArray* output),
                      SD_FLOAT_TYPES);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// barnes_gains kernel: per-element triplewise update
//   inputs:  x (gains), grad (gradient), eps (previous step / epsilon)
//   formula: res = (sign(grad) != sign(eps)) ? x + 0.2 : x * 0.8
//            res = max(res, 0.01)
//
template <typename T>
static SD_KERNEL void barnesGainsCuda(const void* vx,  const LongType* xShapeInfo,
                                      const void* vg,  const LongType* gShapeInfo,
                                      const void* ve,  const LongType* eShapeInfo,
                                      void* vz,        const LongType* zShapeInfo) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* g = reinterpret_cast<const T*>(vg);
  const T* e = reinterpret_cast<const T*>(ve);
  T*       z = reinterpret_cast<T*>(vz);

  __shared__ LongType len, totalThreads;
  __shared__ int rank;
  __shared__ const LongType *xShape, *gShape, *eShape, *zShape;
  __shared__ const LongType *xStride, *gStride, *eStride, *zStride;

  if (threadIdx.x == 0) {
    len          = shape::length(zShapeInfo);
    totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;
    rank         = shape::rank(zShapeInfo);
    xShape  = shape::shapeOf(xShapeInfo);
    gShape  = shape::shapeOf(gShapeInfo);
    eShape  = shape::shapeOf(eShapeInfo);
    zShape  = shape::shapeOf(zShapeInfo);
    xStride = shape::stride(xShapeInfo);
    gStride = shape::stride(gShapeInfo);
    eStride = shape::stride(eShapeInfo);
    zStride = shape::stride(zShapeInfo);
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  LongType xCoords[SD_MAX_RANK], gCoords[SD_MAX_RANK], eCoords[SD_MAX_RANK], zCoords[SD_MAX_RANK];

  for (LongType i = tid; i < len; i += totalThreads) {
    INDEX2COORDS(i, rank, zShape, zCoords);
    INDEX2COORDS(i, rank, xShape, xCoords);
    INDEX2COORDS(i, rank, gShape, gCoords);
    INDEX2COORDS(i, rank, eShape, eCoords);

    LongType xIdx, gIdx, eIdx, zIdx;
    COORDS2INDEX(rank, xStride, xCoords, xIdx);
    COORDS2INDEX(rank, gStride, gCoords, gIdx);
    COORDS2INDEX(rank, eStride, eCoords, eIdx);
    COORDS2INDEX(rank, zStride, zCoords, zIdx);

    T xVal   = x[xIdx];
    T gVal   = g[gIdx];
    T eVal   = e[eIdx];

    T res = (math::sd_sign<T, T>(gVal) != math::sd_sign<T, T>(eVal))
                ? xVal + static_cast<T>(0.2)
                : xVal * static_cast<T>(0.8);

    if (res < static_cast<T>(0.01)) res = static_cast<T>(0.01);

    z[zIdx] = res;
  }
}

template <typename T>
static SD_HOST void barnesGainsCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                            const cudaStream_t* stream,
                                            const void* vx, const LongType* xShapeInfo,
                                            const void* vg, const LongType* gShapeInfo,
                                            const void* ve, const LongType* eShapeInfo,
                                            void* vz,       const LongType* zShapeInfo) {
  barnesGainsCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(
      vx, xShapeInfo, vg, gShapeInfo, ve, eShapeInfo, vz, zShapeInfo);
  DebugHelper::checkErrorCode(const_cast<cudaStream_t*>(stream), "barnesGainsCuda failed");
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// gains - run a function T((x + 2.) * sd::math::sd_sign<T,T>(grad) != sd::math::sd_sign<T,T>(eps)) + T(x * 0.8 *
// sd::math::sd_sign<T,T>(grad) != sd::math::sd_sign<T,T>(eps)); for all members in input and put all in output
//
template <typename T>
void barnes_gains_(NDArray* input, NDArray* gradX, NDArray* epsilon, NDArray* output) {
  NDArray::prepareSpecialUse({output}, {input, gradX, epsilon});

  dim3 launchDims = getLaunchDims("barnesGains");
  auto stream = output->getContext()->getCudaStream();

  BUILD_SINGLE_SELECTOR(input->dataType(), barnesGainsCudaLauncher,
                        (launchDims.x, launchDims.y, launchDims.z, stream,
                         input->specialBuffer(),   input->specialShapeInfo(),
                         gradX->specialBuffer(),   gradX->specialShapeInfo(),
                         epsilon->specialBuffer(), epsilon->specialShapeInfo(),
                         output->specialBuffer(),  output->specialShapeInfo()),
                        SD_NUMERIC_TYPES);

  NDArray::registerSpecialUse({output}, {input, gradX, epsilon});
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// gains caller
void barnes_gains(NDArray* input, NDArray* gradX, NDArray* epsilon, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), barnes_gains_, (input, gradX, epsilon, output), SD_NUMERIC_TYPES);
}
BUILD_SINGLE_TEMPLATE( void barnes_gains_, (NDArray * input, NDArray* gradX, NDArray* epsilon, NDArray* output),
                      SD_NUMERIC_TYPES);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// cell contains - check cells for given point
//
bool cell_contains(NDArray* corner, NDArray* width, NDArray* point, LongType dimension) {
  auto cornerMinusWidth = *corner - *width;
  auto cornerPlusWidth = *corner + *width;
  // Executes on the host: e<double>() reads through DataBuffer::syncToPrimary (stream-scoped
  // sync + D2H) because the pairwise ops registered their device writes, so no explicit
  // syncToHost is needed.
  for (LongType i = 0; i < dimension; i++) {
    if (cornerMinusWidth->e<double>(i) > point->e<double>(i)) {
      delete cornerMinusWidth;
      delete cornerPlusWidth;
      return false;
    }
    if (cornerPlusWidth->e<double>(i) < point->e<double>(i)) {
      delete cornerMinusWidth;
      delete cornerPlusWidth;
      return false;
    }
  }

  delete cornerMinusWidth;
  delete cornerPlusWidth;
  return true;
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
