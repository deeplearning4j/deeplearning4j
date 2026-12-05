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
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See
 * the License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// @author raver119@gmail.com
// @author Yurii Shyrma, created on 28.11.2018
//
#include <ops/specials_cuda.h>
#include <ops/declarable/helpers/top_k.h>

// One compare-exchange step (j, k) of the bitonic sorting network over the length logical elements of a
// power-of-two array: element i is compared with element i ^ j and the pair is ordered by the direction of the
// k-sized block that holds i. The pairs of one step are disjoint (the lower index of each decides), so the grid
// walks the indices with a grid-stride loop: any launch covers every element however long the array is.
// Every element is addressed through the array's own shape and strides.

//////////////////////////////////////////////////////////////////////////
// ADR-0141 ORDER stability fix: `vidx` is a scratch buffer, seeded 0..length-1 by the caller
// before the first compare-exchange step, carried in lockstep with every x/y swap below. The
// compare-exchange decision uses the composite (key, originalIndex) order
// ops/declarable/helpers/top_k.h's legacySortExchangeGreater defines: NaN ranks as the extreme
// value on whichever side `descending` puts it, and the originalIndex tie-break is pre-rotated so
// the OBSERVED tie order always comes out ascending by index, in both directions -- see that
// header's doc comment for why two shapes exist for the one policy. This closes two gaps the old
// `(xi != xixj) ? (xi > xixj) : (vidx[i] > vidx[ixj])` form had: `!=` is true whenever EITHER side
// is NaN (even NaN vs NaN), so the old tie-break branch was unreachable for any NaN-involving
// pair, leaving NaN comparisons non-total; and a direction-fixed tie-break reverses under this
// kernel's own `descending`-flip composition below, breaking stability for descending sorts.
template <typename X, typename Y>
SD_KERNEL SD_INLINE void bitonicSortStepKernelKey(
    void* vx,
    const sd::LongType* xShapeInfo,
    void* vy,
    const sd::LongType* yShapeInfo,
    sd::LongType* vidx,
    sd::LongType j,
    sd::LongType k,
    sd::LongType length,
    bool descending) {

  auto x = static_cast<X*>(vx);
  // y == nullptr: no carried payload (the single-operand sort orders x and vidx alone); yShapeInfo is
  // then never read. The test is uniform across the grid, so it does not diverge.
  auto y = static_cast<Y*>(vy);

  __shared__ sd::LongType xRank;
  __shared__ const sd::LongType* xShapePtr;
  __shared__ const sd::LongType* xStridePtr;

  __shared__ sd::LongType yRank;
  __shared__ const sd::LongType* yShapePtr;
  __shared__ const sd::LongType* yStridePtr;

  if (threadIdx.x == 0) {
    xRank      = shape::rank(xShapeInfo);
    xShapePtr  = shape::shapeOf(xShapeInfo);
    xStridePtr = shape::stride(xShapeInfo);

    if (y != nullptr) {
      yRank      = shape::rank(yShapeInfo);
      yShapePtr  = shape::shapeOf(yShapeInfo);
      yStridePtr = shape::stride(yShapeInfo);
    }
  }
  __syncthreads();

  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;
  for (sd::LongType i = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < length; i += step) {
    const sd::LongType ixj = i ^ j;
    if (ixj <= i || ixj >= length) continue;

    sd::LongType iCoords[SD_MAX_RANK];
    sd::LongType ixjCoords[SD_MAX_RANK];
    sd::LongType iOffset;
    sd::LongType ixjOffset;

    INDEX2COORDS(i, xRank, xShapePtr, iCoords);
    COORDS2INDEX(xRank, xStridePtr, iCoords, iOffset);

    INDEX2COORDS(ixj, xRank, xShapePtr, ixjCoords);
    COORDS2INDEX(xRank, xStridePtr, ixjCoords, ixjOffset);

    const bool ascending = ((i & k) == 0);
    X xi = x[iOffset];
    X xixj = x[ixjOffset];

    // composite (key, originalIndex) order, NaN-safe and direction-stable (see the ADR-0141 note
    // above the kernel and top_k.h's legacySortExchangeGreater doc comment).
    const bool xiGreater = sd::ops::helpers::legacySortExchangeGreater(xi, vidx[i], xixj, vidx[ixj], descending);
    // ascending blocks put the smaller key first (the larger when descending), descending blocks the reverse
    const bool exchange = ascending ? (!descending == xiGreater) : (!descending == !xiGreater);
    if (exchange) {
      x[iOffset]      = xixj;
      x[ixjOffset]    = xi;

      const sd::LongType idxi = vidx[i];
      vidx[i]   = vidx[ixj];
      vidx[ixj] = idxi;

      if (y != nullptr) {
        sd::LongType iCoordsY[SD_MAX_RANK];
        sd::LongType ixjCoordsY[SD_MAX_RANK];
        sd::LongType iOffsetY;
        sd::LongType ixjOffsetY;

        INDEX2COORDS(i, yRank, yShapePtr, iCoordsY);
        COORDS2INDEX(yRank, yStridePtr, iCoordsY, iOffsetY);

        INDEX2COORDS(ixj, yRank, yShapePtr, ixjCoordsY);
        COORDS2INDEX(yRank, yStridePtr, ixjCoordsY, ixjOffsetY);

        Y yi   = y[iOffsetY];
        Y yixj = y[ixjOffsetY];
        y[iOffsetY]   = yixj;
        y[ixjOffsetY] = yi;
      }
    }
  }
}

//////////////////////////////////////////////////////////////////////////
// The launchers enqueue one step on the caller's stream. The step kernels use no dynamic shared memory, so none is
// requested (launchDims.z is the size getSortFullDims reserves for them), and the launch is checked without a
// stream synchronization: a sort runs hundreds of steps and the caller waits for the result once.
template <typename X, typename Y>
SD_HOST void bitonicSortStepGenericKey(
    dim3 &launchDims,
    cudaStream_t *stream,
    void* vx,
    const sd::LongType* xShapeInfo,
    void* vy,
    const sd::LongType* yShapeInfo,
    sd::LongType* vidx,
    sd::LongType j,
    sd::LongType k,
    sd::LongType length,
    bool descending) {

  bitonicSortStepKernelKey<X, Y>
      <<<launchDims.x, launchDims.y, 0, *stream>>>(
          vx,
          xShapeInfo,
          vy,
          yShapeInfo,
          vidx,
          j,
          k,
          length,
          descending);

  if (!sd::DebugHelper::streamIsBeingCaptured(stream)) sd::DebugHelper::checkGlobalErrorCode("bitonicSortStepGenericKey failed");
}

//////////////////////////////////////////////////////////////////////////
// Value version: compares by Y values, swaps both X and Y. Same ADR-0141 ORDER stability fix
// as bitonicSortStepKernelKey above (`vidx` carries the original index, used only as the
// tie-break for genuinely-equal, non-NaN Y values).
template <typename X, typename Y>
SD_KERNEL SD_INLINE void bitonicSortStepKernelValue(
    void* vx,
    const sd::LongType* xShapeInfo,
    void* vy,
    const sd::LongType* yShapeInfo,
    sd::LongType* vidx,
    sd::LongType j,
    sd::LongType k,
    sd::LongType length,
    bool descending) {

  auto x = static_cast<X*>(vx);
  auto y = static_cast<Y*>(vy);

  __shared__ sd::LongType xRank;
  __shared__ const sd::LongType* xShapePtr;
  __shared__ const sd::LongType* xStridePtr;

  __shared__ sd::LongType yRank;
  __shared__ const sd::LongType* yShapePtr;
  __shared__ const sd::LongType* yStridePtr;

  if (threadIdx.x == 0) {
    xRank      = shape::rank(xShapeInfo);
    xShapePtr  = shape::shapeOf(xShapeInfo);
    xStridePtr = shape::stride(xShapeInfo);

    yRank      = shape::rank(yShapeInfo);
    yShapePtr  = shape::shapeOf(yShapeInfo);
    yStridePtr = shape::stride(yShapeInfo);
  }
  __syncthreads();

  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;
  for (sd::LongType i = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < length; i += step) {
    const sd::LongType ixj = i ^ j;
    if (ixj <= i || ixj >= length) continue;

    sd::LongType iCoordsY[SD_MAX_RANK];
    sd::LongType ixjCoordsY[SD_MAX_RANK];
    sd::LongType iOffsetY;
    sd::LongType ixjOffsetY;

    INDEX2COORDS(i, yRank, yShapePtr, iCoordsY);
    COORDS2INDEX(yRank, yStridePtr, iCoordsY, iOffsetY);

    INDEX2COORDS(ixj, yRank, yShapePtr, ixjCoordsY);
    COORDS2INDEX(yRank, yStridePtr, ixjCoordsY, ixjOffsetY);

    const bool ascending = ((i & k) == 0);
    Y yi = y[iOffsetY];
    Y yixj = y[ixjOffsetY];

    // composite (value, originalIndex) order, NaN-safe and direction-stable -- see the ADR-0141
    // note on bitonicSortStepKernelKey and top_k.h's legacySortExchangeGreater doc comment.
    const bool yiGreater = sd::ops::helpers::legacySortExchangeGreater(yi, vidx[i], yixj, vidx[ixj], descending);
    // the values decide: ascending blocks put the smaller value first (the larger when descending), descending
    // blocks the reverse
    const bool exchange = ascending ? (!descending == yiGreater) : (!descending == !yiGreater);
    if (exchange) {
      y[iOffsetY]      = yixj;
      y[ixjOffsetY]    = yi;

      const sd::LongType idxi = vidx[i];
      vidx[i]   = vidx[ixj];
      vidx[ixj] = idxi;

      sd::LongType iCoordsX[SD_MAX_RANK];
      sd::LongType ixjCoordsX[SD_MAX_RANK];
      sd::LongType iOffsetX;
      sd::LongType ixjOffsetX;

      INDEX2COORDS(i, xRank, xShapePtr, iCoordsX);
      COORDS2INDEX(xRank, xStridePtr, iCoordsX, iOffsetX);

      INDEX2COORDS(ixj, xRank, xShapePtr, ixjCoordsX);
      COORDS2INDEX(xRank, xStridePtr, ixjCoordsX, ixjOffsetX);

      X xi   = x[iOffsetX];
      X xixj = x[ixjOffsetX];
      x[iOffsetX]   = xixj;
      x[ixjOffsetX] = xi;
    }
  }
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Y>
SD_HOST void bitonicSortStepGenericValue(
    dim3 &launchDims,
    cudaStream_t *stream,
    void* vx,
    const sd::LongType* xShapeInfo,
    void* vy,
    const sd::LongType* yShapeInfo,
    sd::LongType* vidx,
    sd::LongType j,
    sd::LongType k,
    sd::LongType length,
    bool descending) {

  bitonicSortStepKernelValue<X, Y>
      <<<launchDims.x, launchDims.y, 0, *stream>>>(
          vx,
          xShapeInfo,
          vy,
          yShapeInfo,
          vidx,
          j,
          k,
          length,
          descending);

  if (!sd::DebugHelper::streamIsBeingCaptured(stream)) sd::DebugHelper::checkGlobalErrorCode("bitonicSortStepGenericValue failed");
}

#ifdef SD_SPLIT_TYPE_INDEX
#define SD_COMMON_TYPES_FIRST SD_SPLIT_TYPE_LIST
#else
#define SD_COMMON_TYPES_FIRST SD_COMMON_TYPES
#endif
#if !defined(SD_SPLIT_TYPE_INDEX) || (COUNT_NARG(SD_COMMON_TYPES) > SD_SPLIT_TYPE_INDEX)
BUILD_DOUBLE_TEMPLATE( void bitonicSortStepGenericKey,
    (dim3 & launchDims, cudaStream_t *stream, void *vx, sd::LongType const *xShapeInfo,
     void *vy, sd::LongType const *yShapeInfo, sd::LongType *vidx, sd::LongType j, sd::LongType k, sd::LongType length, bool descending),
    SD_COMMON_TYPES_FIRST, SD_COMMON_TYPES);

BUILD_DOUBLE_TEMPLATE( void bitonicSortStepGenericValue,
    (dim3 & launchDims, cudaStream_t *stream, void *vx, sd::LongType const *xShapeInfo,
     void *vy, sd::LongType const *yShapeInfo, sd::LongType *vidx, sd::LongType j, sd::LongType k, sd::LongType length, bool descending),
    SD_COMMON_TYPES_FIRST, SD_COMMON_TYPES);
#endif
#ifdef SD_COMMON_TYPES_FIRST
#undef SD_COMMON_TYPES_FIRST
#endif
