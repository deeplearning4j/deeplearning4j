/* ******************************************************************************
*
*
* This program and the accompanying materials are made available under the
* terms of the Apache License, Version 2.0 which is available at
* https://www.apache.org/licenses/LICENSE-2.0.
*
*  See the NOTICE file distributed with this work for additional
*  information regarding copyright ownership.
* Unless required by applicable law or agreed to in writing,
* software distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT
* WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See
* the License for the specific language governing permissions and
* limitations under the License.
*
* SPDX-License-Identifier: Apache-2.0
******************************************************************************/

//
// Created by raver on 4/9/2018.
//
#include <helpers/DebugHelper.h>
#include <system/env_functions.h>
#include <system/op_boilerplate.h>
#include <types/types.h>
//note: keep this. It's required for proper linker work

#include "../indexreduce.h"
#include "../legacy_ops.h"


using namespace simdOps;

template <typename X, typename Z>
static SD_KERNEL void simpleIndexReduceGeneric(const int op, void const *dx, sd::LongType const *xShapeInfo,
                                              sd::LongType xRank,
                                              void *extraParams, void *result, sd::LongType const *zShapeInfo, sd::LongType zRank,
                                              sd::LongType *dimension, sd::LongType dimensionLength, int postProcessOrNot, sd::LongType *allocationBuffer, void *reductionBuffer,
                                              sd::LongType const *tadOnlyShapeInfo, sd::LongType const *tadOffsets) {
 functions::indexreduce::IndexReduce<X, Z>::transform(op, dx, xShapeInfo, extraParams, result, zShapeInfo, dimension,
                                                      dimensionLength, postProcessOrNot, allocationBuffer,
                                                      reductionBuffer, tadOnlyShapeInfo, tadOffsets);
}

namespace functions {
namespace indexreduce {

template <typename X, typename Z>
SD_HOST void IndexReduce<X, Z>::executeIndexReduceScalar(
   dim3 launchDims, cudaStream_t *stream, const int opNum, void const *dx, sd::LongType const *xShapeInfo,
   sd::LongType xRank,
   void *extraParams, void *result, sd::LongType const *zShapeInfo, sd::LongType zRank,
   sd::LongType *dimension, sd::LongType dimensionLength,
   int postProcessOrNot,sd::LongType *allocationBuffer, void *reductionBuffer, sd::LongType const *tadOnlyShapeInfo,
   sd::LongType const *tadOffsets) {
 simpleIndexReduceGeneric<X, Z><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
     opNum, dx, xShapeInfo, xRank, extraParams, result, zShapeInfo, 0, nullptr, 0, 1, allocationBuffer,
     reductionBuffer, tadOnlyShapeInfo, tadOffsets);
 sd::DebugHelper::checkErrorCode(stream, "executeIndexReduceScalar(...) failed");

}

template <typename X, typename Z>
SD_HOST void IndexReduce<X, Z>::executeIndexReduce(dim3 launchDims,
                                                  cudaStream_t *stream,
                                                  const int opNum,
                                                  void const *dx,
                                                  sd::LongType const *xShapeInfo,
                                                  sd::LongType xRank,
                                                  void *extraParams,
                                                  void *result,
                                                  sd::LongType const *zShapeInfo,
                                                  sd::LongType zRank,
                                                  sd::LongType *dimension,
                                                  sd::LongType dimensionLength,
                                                  int postProcessOrNot,
                                                  sd::LongType *allocationBuffer,
                                                  void *reductionBuffer,
                                                  sd::LongType const *tadOnlyShapeInfo,
                                                  sd::LongType const *tadOffsets) {
 simpleIndexReduceGeneric<X, Z><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
     opNum, dx, xShapeInfo, xRank, extraParams, result, zShapeInfo, zRank, dimension, dimensionLength, postProcessOrNot,
     allocationBuffer, reductionBuffer, tadOnlyShapeInfo, tadOffsets);
 sd::DebugHelper::checkErrorCode(stream, "executeIndexReduce(...) failed");

}

// This is the un-specialized struct.  Note that we prevent instantiation of this
// struct by putting an undefined symbol in the function body so it won't compile.
template <typename T>
struct SharedIndexValue {
 // Ensure that we won't compile any un-specialized types
 SD_DEVICE T *getPointer() {
   extern SD_DEVICE void error(void);
   error();
   return 0;
 }
};

// Following are the specializations for the following types.
// int, sd::Unsigned, char, uchar, short, ushort, long long, ulong long, bool, float, and double
// One could also specialize it for user-defined types.

template <>
struct SharedIndexValue<float> {
 SD_DEVICE IndexValue<float> *getPointer() {
   extern __shared__ IndexValue<float> s_int2[];
   return s_int2;
 }
};
// Following are the specializations for the following types.
// int, sd::Unsigned, char, uchar, short, ushort, long long, ulong long, bool, float, and double
// One could also specialize it for user-defined types.

template <>
struct SharedIndexValue<double> {
 SD_DEVICE IndexValue<double> *getPointer() {
   extern __shared__ IndexValue<double> s_int6[];
   return s_int6;
 }
};

template <typename X, typename Z>
template <typename OpType>
SD_DEVICE void IndexReduce<X, Z>::aggregatePartials(IndexValue<X> *sPartials, sd::LongType tid,
                                                   sd::LongType numElements, void *vextraParams) {
 // start the shared memory loop on the next power of 2 less
 // than the block size.  If block size is not a power of 2,
 // accumulate the intermediate sums in the remainder range.
 auto extraParams = static_cast<X *>(vextraParams);
 sd::LongType floorPow2 = static_cast<sd::LongType>(blockDim.x);

 if (floorPow2 & (floorPow2 - 1)) {
   while (floorPow2 & (floorPow2 - 1)) {
     floorPow2 &= floorPow2 - 1;
   }

   if (tid >= floorPow2) {
     IndexValue<X> prev = sPartials[tid - floorPow2];
     IndexValue<X> curr = sPartials[tid];
     sPartials[tid - floorPow2] = OpType::update(prev, curr, extraParams);
   }
   __syncthreads();
 }

 for (sd::LongType activeThreads = floorPow2 >> 1; activeThreads; activeThreads >>= 1) {
   if (tid < activeThreads && tid + activeThreads < numElements) {
     IndexValue<X> curr = sPartials[tid];
     IndexValue<X> next = sPartials[tid + activeThreads];
     sPartials[tid] = OpType::update(curr, next, extraParams);
   }
   __syncthreads();
 }
}

template <typename X, typename Z>
SD_DEVICE void IndexReduce<X, Z>::transform(int opNum, void const *x, sd::LongType const *xShapeInfo,
                                           void *extraParams, void *result, sd::LongType const *zShapeInfo, sd::LongType *dimension,
                                           sd::LongType dimensionLength, int postProcessOrNot,
                                           sd::LongType *allocationBuffer, void *reductionBuffer,
                                           sd::LongType const *tadShapeInfo, sd::LongType const *tadOffset) {
 DISPATCH_BY_OPNUM_TT(transform,
                      PARAMS(x, xShapeInfo, extraParams, result, zShapeInfo, dimension, dimensionLength,
                             postProcessOrNot, allocationBuffer, reductionBuffer, tadShapeInfo, tadOffset),
                      INDEX_REDUCE_OPS);
}

template <typename X, typename Z>
template <typename OpType>
SD_DEVICE void IndexReduce<X, Z>::transform(void const *vdx, sd::LongType const *xShapeInfo, void *vextraParams,
                                           void *vz, sd::LongType const *zShapeInfo, sd::LongType *dimension,
                                           sd::LongType dimensionLength, int postProcessOrNot,
                                           sd::LongType *allocationBuffer,
                                           void *vreductionBuffer, sd::LongType const *tadOnlyShapeInfo,
                                           sd::LongType const *tadOffsets) {
 auto dx = reinterpret_cast<X const *>(vdx);
 auto z = reinterpret_cast<Z *>(vz);
 auto extraParams = static_cast<X *>(vextraParams);
 auto reductionBuffer = static_cast<unsigned int *>(vreductionBuffer);
 auto order = shape::order(xShapeInfo);
 sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
 __shared__ volatile bool resultScalar;

 __shared__ IndexValue<X> sPartials[SD_CUDA_BLOCK_SIZE];

 sPartials[threadIdx.x] = OpType::startingIndexValue(dx);

 __shared__ volatile sd::LongType xLength;

 __shared__ volatile sd::LongType zLen;

 IndexValue<X> reduction = OpType::startingIndexValue(dx);
 sd::LongType threadIdxX = static_cast<sd::LongType>(threadIdx.x);
 sd::LongType blockDimX = static_cast<sd::LongType>(blockDim.x);
 sd::LongType blockIdxX = static_cast<sd::LongType>(blockIdx.x);
 sd::LongType gridDimX = static_cast<sd::LongType>(gridDim.x);

 if (threadIdxX == 0) {
   if (zShapeInfo != nullptr)
     zLen = shape::length(zShapeInfo);
   else
     zLen = 1;

   if (zLen == 1)
     resultScalar = true;
   else
     resultScalar = false;

   xLength = shape::length(xShapeInfo);
 }
 __syncthreads();

 if (!resultScalar) {
   __shared__ sd::LongType tadLength;
   __shared__ sd::LongType numTads;

   if (threadIdx.x == 0) {
     // tadOnlyShapeInfo is null when the caller (NativeOps_reduce.cu's execIndexReduce)
     // skipped TAD creation because x is the EMPTY-typed array
     // ConstantTadHelper::tadForDimensions unconditionally rejects; every TAD is then
     // length-0 by definition (x itself holds no elements), the same degenerate case
     // a non-empty x with a 0-length reduced axis already produces below.
     tadLength = tadOnlyShapeInfo == nullptr ? 0 : shape::length(tadOnlyShapeInfo);
     // zLen (already computed above) is this reduction's own TAD count by
     // construction -- one z slot per TAD. Dividing xShapeInfo's length by
     // tadLength instead is equivalent only while tadLength > 0; a TAD built
     // from a reduced axis with 0 in its shape (empty-slice index-reduce,
     // "no match" -> -1) makes tadLength 0, so that division is undefined.
     numTads = zLen;
   }
   __syncthreads();

   if (dimensionLength > 1) {
     for (sd::LongType r = blockIdxX; r < numTads; r += gridDimX) {
       // tadOffsets is null exactly when tadOnlyShapeInfo is (the same empty-x skip
       // above); tadLength is 0 in that case, so this offset is never read below --
       // substitute 0 rather than dereference a null tadOffsets.
       auto tadOffsetForBlock = tadOffsets == nullptr ? static_cast<sd::LongType>(0) : tadOffsets[r];
       sPartials[threadIdxX] = OpType::startingIndexValue(dx);

       for (sd::LongType i = threadIdxX; i < tadLength; i += blockDimX) {
         sd::LongType coords[SD_MAX_RANK];
         sd::LongType xOffset;
         INDEX2COORDS(i, shape::rank(tadOnlyShapeInfo), shape::shapeOf(tadOnlyShapeInfo), coords);
         COORDS2INDEX(shape::rank(tadOnlyShapeInfo),  shape::stride(tadOnlyShapeInfo), coords, xOffset);
         xOffset += tadOffsetForBlock;
         IndexValue<X> comp{dx[xOffset], i};
         sPartials[threadIdxX] = OpType::update(sPartials[threadIdxX], comp, extraParams);
       }

       __syncthreads();
       aggregatePartials<OpType>(sPartials,threadIdxX, sd::math::sd_min<sd::LongType,sd::LongType>(blockDimX, tadLength), extraParams);

       __syncthreads();
       if (threadIdxX == 0) {
         z[r] = static_cast<Z>(sPartials[threadIdxX].index);
       }
       __syncthreads();
     }
   } else {
     for (sd::LongType i = blockIdxX; i < numTads; i += gridDimX) {
       // See the dimensionLength > 1 branch above: null tadOffsets only ever
       // pairs with tadLength == 0, so this substituted offset is never read.
       sd::LongType tadOffsetForBlock = tadOffsets == nullptr ? static_cast<sd::LongType>(0) : tadOffsets[i];

       sPartials[threadIdxX] = OpType::startingIndexValue(dx);

       for (sd::LongType x = threadIdxX; x < tadLength; x += blockDimX) {
         sd::LongType coords[SD_MAX_RANK];
         sd::LongType xOffset;
         INDEX2COORDS(x, shape::rank(tadOnlyShapeInfo), shape::shapeOf(tadOnlyShapeInfo), coords);
         COORDS2INDEX(shape::rank(tadOnlyShapeInfo), shape::stride(tadOnlyShapeInfo), coords, xOffset);
         IndexValue<X> comp{dx[tadOffsetForBlock + xOffset], x};
         sPartials[threadIdxX] = OpType::update(sPartials[threadIdxX], comp, extraParams);
       }

       __syncthreads();
       aggregatePartials<OpType>(sPartials, threadIdxX, sd::math::sd_min<sd::LongType,sd::LongType>(blockDim.x, tadLength), extraParams);

       __syncthreads();
       if (threadIdxX == 0) {
         z[i] = static_cast<Z>(sPartials[threadIdxX].index);
       }
       __syncthreads();
     }
   }
 } else {
   auto n = shape::length(xShapeInfo);

   for (sd::LongType i = tid; i < n; i += (gridDimX * blockDimX)) {
     sd::LongType coords[SD_MAX_RANK];
     sd::LongType xOffset;
     INDEX2COORDS(i, shape::rank(xShapeInfo), shape::shapeOf(xShapeInfo), coords);
     COORDS2INDEX(shape::rank(xShapeInfo), shape::stride(xShapeInfo), coords, xOffset);
     IndexValue<X> comp{dx[xOffset], i};
     reduction = OpType::update(reduction, comp, extraParams);
   }

   sPartials[threadIdxX] = reduction;
   __syncthreads();
   aggregatePartials<OpType>(sPartials, threadIdxX, sd::math::sd_min<sd::LongType,sd::LongType>(blockDim.x, n), extraParams);
   if (gridDimX > 1) {
     __shared__ bool amLast;
     unsigned int *unsignedSharedMemory = (unsigned int *)reductionBuffer;
     // Store both value and index for each block's partial result so the
     // merge phase can compare actual values. Previously only the index was
     // stored and reconstructed with value=0, making the first block always
     // win regardless of actual maximum (0 > 0 == false).
     auto partialResults = reinterpret_cast<IndexValue<X>*>(reductionBuffer);
     tid = threadIdx.x;
     if (threadIdx.x == 0)
       partialResults[blockIdx.x] = sPartials[0];

     __threadfence();
     __syncthreads();

     if (threadIdx.x == 0) {
       unsigned int ticket = atomicInc(&unsignedSharedMemory[16384], gridDim.x);
       amLast = (ticket == gridDim.x - 1);
     }

     __syncthreads();

     if (amLast) {
       sPartials[threadIdx.x] = OpType::startingIndexValue(dx);
       for (sd::LongType i = threadIdx.x; i < gridDim.x; i += blockDim.x) {
         sPartials[threadIdx.x] = OpType::update(sPartials[threadIdx.x], partialResults[i], extraParams);
       }
       __syncthreads();
       aggregatePartials<OpType>(sPartials, threadIdxX, gridDim.x, extraParams);

       if (threadIdx.x == 0) {
         z[0] = static_cast<Z>(sPartials[threadIdx.x].index);
         unsignedSharedMemory[16384] = 0;
       }
     }
   } else {
     if (threadIdx.x == 0) {
       z[0] = static_cast<Z>(sPartials[threadIdx.x].index);
     }

   }
 }
}

}  // namespace indexreduce
}  // namespace functions