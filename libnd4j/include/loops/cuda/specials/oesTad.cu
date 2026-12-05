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
// @author raver119@gmail.com
//
#include <ops/specials_cuda.h>
#include <ops/declarable/helpers/top_k.h>

// Odd-even transposition sort of every TAD: a block per TAD (grid-stride over the TADs), its threads stride over the
// pairs of a round, and a TAD of n elements takes n rounds. Lengths, counts and positions are 64-bit: an array of 2^31
// elements or more has TADs to count in 64 bits.

//////////////////////////////////////////////////////////////////////////
// `vidx`: ADR-0141 ORDER stability fix, same convention as the bitonic step kernels
// (loops/cuda/specials/bitonicSortStep.cu / bitonicArbitraryStep.cu) -- a scratch buffer
// seeded 0..xLength-1 by the caller. Scratch is dense in (TAD, logical element)
// order, NOT in the operand's physical layout: a stepped view may span many
// more storage elements than xLength. Using tadOffsets/strides for this dense
// allocation would read/write past its end. Each row's original indices are
// increasing in logical TAD order, independent of the operand's view strides.
template <typename X, typename Y>
SD_KERNEL SD_INLINE void execOesTadKernelKey(void *vx, sd::LongType const *xShapeInfo, void *vy, sd::LongType const *yShapeInfo,
                                   sd::LongType *vidx,
                                   sd::LongType *dimension, long long int dimensionLength, sd::LongType const *tadShapeInfo,
                                   sd::LongType const *tadOffsets, bool descending) {
  auto x = static_cast<X *>(vx);
  auto y = static_cast<Y *>(vy);

  __shared__ sd::LongType xLength;
  __shared__ sd::LongType xTadLength;
  __shared__ sd::LongType numTads;
  __shared__ sd::LongType tadRank;
  __shared__ sd::LongType *tadShape;
  __shared__ sd::LongType *tadStride;

  if (threadIdx.x == 0) {
    xLength = shape::length(xShapeInfo);
    xTadLength = shape::length(tadShapeInfo);
    numTads = xLength / xTadLength;

    // Cache shape information
    tadRank = shape::rank(tadShapeInfo);
    tadShape = shape::shapeOf(tadShapeInfo);
    tadStride = shape::stride(tadShapeInfo);
  }
  __syncthreads();

  for (sd::LongType r = blockIdx.x; r < numTads; r += gridDim.x) {
    auto dx = x + tadOffsets[r];
    auto dy = y + tadOffsets[r];
    auto didx = vidx + r * xTadLength;

    // this is general loop, we go uncached
    sd::LongType iterations = xTadLength;

    for (sd::LongType i = 0; i < iterations; i++) {
      if (i % 2 == 0) {
        for (sd::LongType tid = threadIdx.x; tid < xTadLength; tid += blockDim.x) {
          auto top = 2 * tid + 1;
          if (top < xTadLength) {
            sd::LongType t0Coords[SD_MAX_RANK], t1Coords[SD_MAX_RANK];
            sd::LongType t0Offset, t1Offset;

            INDEX2COORDS(top - 1, tadRank, tadShape, t0Coords);
            COORDS2INDEX(tadRank, tadStride, t0Coords, t0Offset);
            INDEX2COORDS(top, tadRank, tadShape, t1Coords);
            COORDS2INDEX(tadRank, tadStride, t1Coords, t1Offset);

            // composite (key, originalIndex) order, NaN-safe and direction-stable -- ADR-0141
            // ORDER stability fix, see the doc comment above this kernel and top_k.h's
            // legacySortExchangeGreater doc comment.
            const bool t0Greater = sd::ops::helpers::legacySortExchangeGreater(
                dx[t0Offset], didx[top - 1], dx[t1Offset], didx[top], descending);
            if (descending ? !t0Greater : t0Greater) {
              X dt0 = dx[t0Offset];
              dx[t0Offset] = dx[t1Offset];
              dx[t1Offset] = dt0;

              Y dy0 = dy[t0Offset];
              dy[t0Offset] = dy[t1Offset];
              dy[t1Offset] = dy0;

              const sd::LongType didx0 = didx[top - 1];
              didx[top - 1] = didx[top];
              didx[top] = didx0;
            }
          }
        }
      } else {
        for (sd::LongType tid = threadIdx.x; tid < xTadLength; tid += blockDim.x) {
          auto top = 2 * tid + 2;
          if (top < xTadLength) {
            sd::LongType t0Coords[SD_MAX_RANK], t1Coords[SD_MAX_RANK];
            sd::LongType t0Offset, t1Offset;

            INDEX2COORDS(top - 1, tadRank, tadShape, t0Coords);
            COORDS2INDEX(tadRank, tadStride, t0Coords, t0Offset);
            INDEX2COORDS(top, tadRank, tadShape, t1Coords);
            COORDS2INDEX(tadRank, tadStride, t1Coords, t1Offset);

            const bool t0Greater = sd::ops::helpers::legacySortExchangeGreater(
                dx[t0Offset], didx[top - 1], dx[t1Offset], didx[top], descending);
            if (descending ? !t0Greater : t0Greater) {
              X dt0 = dx[t0Offset];
              dx[t0Offset] = dx[t1Offset];
              dx[t1Offset] = dt0;

              Y dy0 = dy[t0Offset];
              dy[t0Offset] = dy[t1Offset];
              dy[t1Offset] = dy0;

              const sd::LongType didx0 = didx[top - 1];
              didx[top - 1] = didx[top];
              didx[top] = didx0;
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

//////////////////////////////////////////////////////////////////////////
// sharedBytes is the dynamic shared memory the launch gave the block: a TAD that fits in it is sorted there
template <typename T>
SD_KERNEL SD_INLINE void execOesTadKernel(void *vx, sd::LongType const *xShapeInfo, sd::LongType *dimension,
                                sd::LongType dimensionLength,
                                sd::LongType const *tadShapeInfo, sd::LongType const *tadOffsets, bool descending,
                                sd::LongType sharedBytes) {
  auto x = static_cast<T *>(vx);

  __shared__ sd::LongType xLength;
  __shared__ sd::LongType xTadLength;
  __shared__ sd::LongType numTads;
  __shared__ T *shmem;
  __shared__ bool cached;
  __shared__ sd::LongType tadRank;
  __shared__ sd::LongType *tadShape;
  __shared__ sd::LongType *tadStride;

  if (threadIdx.x == 0) {
    xLength = shape::length(xShapeInfo);
    xTadLength = shape::length(tadShapeInfo);
    numTads = xLength / xTadLength;

    extern __shared__ unsigned char shrd[];
    shmem = (T *)shrd;

    cached = xTadLength <= (sharedBytes / static_cast<sd::LongType>(sizeof(T)));

    // Cache shape information
    tadRank = shape::rank(tadShapeInfo);
    tadShape = shape::shapeOf(tadShapeInfo);
    tadStride = shape::stride(tadShapeInfo);
  }
  __syncthreads();

  for (sd::LongType r = blockIdx.x; r < numTads; r += gridDim.x) {
    auto dx = x + tadOffsets[r];

    // this is general loop, we go uncached
    sd::LongType iterations = xTadLength;
    if (cached) {
      for (sd::LongType tid = threadIdx.x; tid < xTadLength; tid += blockDim.x) {
        sd::LongType xCoords[SD_MAX_RANK];
        sd::LongType xOffset;
        INDEX2COORDS(tid, tadRank, tadShape, xCoords);
        COORDS2INDEX(tadRank, tadStride, xCoords, xOffset);
        shmem[tid] = dx[xOffset];
      }

      __syncthreads();
      dx = shmem;
    }

    for (sd::LongType i = 0; i < iterations; i++) {
      if (i % 2 == 0) {
        for (sd::LongType tid = threadIdx.x; tid < xTadLength; tid += blockDim.x) {
          auto top = 2 * tid + 1;
          if (top < xTadLength) {
            sd::LongType t0Offset, t1Offset;
            if (cached) {
              // shmem is loaded linearly [0..n-1]; use linear indices directly
              t0Offset = top - 1;
              t1Offset = top;
            } else {
              sd::LongType t0Coords[SD_MAX_RANK], t1Coords[SD_MAX_RANK];
              INDEX2COORDS(top - 1, tadRank, tadShape, t0Coords);
              COORDS2INDEX(tadRank, tadStride, t0Coords, t0Offset);
              INDEX2COORDS(top, tadRank, tadShape, t1Coords);
              COORDS2INDEX(tadRank, tadStride, t1Coords, t1Offset);
            }

            // Composite (key, position) order, NaN-safe and direction-stable (top_k.h's
            // legacySortExchangeGreater) -- the companion of execOesTadKernelKey above. This plain path
            // has no original-index buffer. The tie IS observable (a sort is a move: +0/-0 and NaN
            // payloads are distinct bits). Odd-even transposition exchanges ADJACENT logical positions
            // alone, so two equal keys never pass each other, and their current LOGICAL order is their
            // original order -- CPU's std::stable_sort order (specials_single.hpp sortGeneric) -- provided
            // a tie never exchanges. The tie-break is therefore the logical positions top - 1 < top,
            // exactly what the Key kernel's didx holds for two never-exchanged neighbours. It is never
            // the physical offsets: a TAD whose memory order runs against its logical order (a permuted
            // or F-ordered multi-axis TAD) has t0Offset > t1Offset for some neighbours, which exchanged
            // equal keys.
            const bool t0Greater = sd::ops::helpers::legacySortExchangeGreater(
                dx[t0Offset], top - 1, dx[t1Offset], top, descending);
            if (descending ? !t0Greater : t0Greater) {
              T dt0 = dx[t0Offset];
              dx[t0Offset] = dx[t1Offset];
              dx[t1Offset] = dt0;
            }
          }
        }
      } else {
        for (sd::LongType tid = threadIdx.x; tid < xTadLength; tid += blockDim.x) {
          auto top = 2 * tid + 2;
          if (top < xTadLength) {
            sd::LongType t0Offset, t1Offset;
            if (cached) {
              // shmem is loaded linearly [0..n-1]; use linear indices directly
              t0Offset = top - 1;
              t1Offset = top;
            } else {
              sd::LongType t0Coords[SD_MAX_RANK], t1Coords[SD_MAX_RANK];
              INDEX2COORDS(top - 1, tadRank, tadShape, t0Coords);
              COORDS2INDEX(tadRank, tadStride, t0Coords, t0Offset);
              INDEX2COORDS(top, tadRank, tadShape, t1Coords);
              COORDS2INDEX(tadRank, tadStride, t1Coords, t1Offset);
            }

            // Logical positions as the tie-break -- see the i%2==0 branch above.
            const bool t0Greater = sd::ops::helpers::legacySortExchangeGreater(
                dx[t0Offset], top - 1, dx[t1Offset], top, descending);
            if (descending ? !t0Greater : t0Greater) {
              T dt0 = dx[t0Offset];
              dx[t0Offset] = dx[t1Offset];
              dx[t1Offset] = dt0;
            }
          }
        }
      }
      __syncthreads();
    }

    if (cached) {
      dx = x + tadOffsets[r];
      for (sd::LongType tid = threadIdx.x; tid < xTadLength; tid += blockDim.x) {
        sd::LongType xCoords[SD_MAX_RANK];
        sd::LongType xOffset;
        INDEX2COORDS(tid, tadRank, tadShape, xCoords);
        COORDS2INDEX(tadRank, tadStride, xCoords, xOffset);
        dx[xOffset] = shmem[tid];
      }
    }
  }
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
SD_HOST void oesTadGeneric(dim3 &launchDims, cudaStream_t *stream, void *vx, sd::LongType const *xShapeInfo,
                           sd::LongType *dimension, sd::LongType dimensionLength, sd::LongType const *tadShapeInfo,
                           sd::LongType const *tadOffsets, bool descending) {
  // threads-first dims (getSortTadLarge): x = threads per block, y = blocks, z = dynamic shared bytes, which the
  // kernel uses to hold a TAD
  execOesTadKernel<T><<<launchDims.y, launchDims.x, launchDims.z, *stream>>>(
      vx, xShapeInfo, dimension, dimensionLength, tadShapeInfo, tadOffsets, descending,
      static_cast<sd::LongType>(launchDims.z));

  sd::DebugHelper::checkErrorCode(stream, "execOesTadKernel failed");
}

template <typename X, typename Y>
SD_HOST void oesTadGenericKey(dim3 &launchDims, cudaStream_t *stream, void *vx, sd::LongType const *xShapeInfo,
                              void *vy, sd::LongType const *yShapeInfo, sd::LongType *vidx,
                              sd::LongType *dimension,
                              sd::LongType dimensionLength,
                              sd::LongType const *tadShapeInfo, sd::LongType const *tadOffsets, bool descending) {
  execOesTadKernelKey<X, Y><<<launchDims.y, launchDims.x, launchDims.z, *stream>>>(
      vx, xShapeInfo, vy, yShapeInfo, vidx, dimension, dimensionLength, tadShapeInfo, tadOffsets, descending);
  sd::DebugHelper::checkErrorCode(stream, "execOesTadKernelKey failed");
}

#ifdef SD_SPLIT_TYPE_INDEX
#define SD_COMMON_TYPES_FIRST SD_SPLIT_TYPE_LIST
#else
#define SD_COMMON_TYPES_FIRST SD_COMMON_TYPES
#endif
#if !defined(SD_SPLIT_TYPE_INDEX) || (COUNT_NARG(SD_COMMON_TYPES) > SD_SPLIT_TYPE_INDEX)
BUILD_SINGLE_TEMPLATE( void oesTadGeneric,
                      (dim3 & launchDims, cudaStream_t *stream, void *vx, sd::LongType const *xShapeInfo,
                       sd::LongType *dimension, sd::LongType dimensionLength, sd::LongType const *tadShapeInfo,
                       sd::LongType const *tadOffsets, bool descending),
                      SD_COMMON_TYPES_FIRST);

BUILD_DOUBLE_TEMPLATE( void oesTadGenericKey,
                      (dim3 & launchDims, cudaStream_t *stream, void *vx, sd::LongType const *xShapeInfo, void *vy,
                       sd::LongType const *yShapeInfo, sd::LongType *vidx, sd::LongType *dimension,
                       sd::LongType dimensionLength,
                       sd::LongType const *tadShapeInfo, sd::LongType const *tadOffsets, bool descending),
                      SD_COMMON_TYPES_FIRST, SD_COMMON_TYPES);
#endif
#ifdef SD_COMMON_TYPES_FIRST
#undef SD_COMMON_TYPES_FIRST
#endif
