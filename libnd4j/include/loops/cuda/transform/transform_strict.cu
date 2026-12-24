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
#include <helpers/DebugHelper.h>
#include <loops/legacy_ops.h>
#include <loops/transform_strict.h>
#include <system/env_functions.h>
#include <system/op_boilerplate.h>
#include <types/types.h>


using namespace simdOps;

template <typename X, typename OpType>
SD_KERNEL SD_INLINE void transformStrictSimple(const void *x, const sd::LongType *xShapeInfo, sd::LongType xRank, void *params, void *z,
                                    const sd::LongType *zShapeInfo, sd::LongType zRank,
                                    sd::LongType *allocationPointer,
                                    void *reductionPointer, const sd::LongType *tadShapeInfo,
                                    const sd::LongType *tadOffsets) {
 functions::transform::TransformStrict<X>::template transformCuda<OpType>(
     x, xShapeInfo, params, z, zShapeInfo, allocationPointer, reductionPointer, tadShapeInfo, tadOffsets);
}

namespace functions {
namespace transform {

template <typename X>
SD_HOST void TransformStrict<X>::executeTransformShaped(dim3 launchDims, cudaStream_t *stream, const int opNum,
                                                       const void *x, const sd::LongType *xShape, sd::LongType xRank,
                                                       void *extraParams, void *z, const sd::LongType *zShape,
                                                       sd::LongType zRank, sd::LongType *allocationPointer, void *reductionPointer,
                                                       const sd::LongType *tadShapeInfo,
                                                       const sd::LongType *tadOffsets) {
 DISPATCH_BY_OPNUM_T(intermediateShaped,
                     PARAMS(launchDims, stream, x, xShape, xRank, extraParams, z, zShape, zRank, allocationPointer,
                            reductionPointer, tadShapeInfo, tadOffsets),
                     TRANSFORM_STRICT_OPS);

 sd::DebugHelper::checkErrorCode(stream, "transformStrict(...) failed");
}

template <typename X>
template <typename OpType>
SD_DEVICE void TransformStrict<X>::transformCuda(const void *vx, const sd::LongType *xShapeInfo, void *vparams,
                                                 void *vz, const sd::LongType *zShapeInfo,
                                                 sd::LongType *allocationPointer,
                                                 void *vreductionPointer, const sd::LongType *tadShapeInfo,
                                                 const sd::LongType *tadOffsets) {
 auto x = static_cast<const X *>(vx);
 auto z = static_cast<X *>(vz);
 auto params = static_cast<X *>(vparams);
 auto reductionPointer = static_cast<X *>(vreductionPointer);

 if (OpType::requiresSpecial) {
   OpType::execSpecialCuda(x, xShapeInfo, z, zShapeInfo, params, allocationPointer, reductionPointer, tadShapeInfo,
                           tadOffsets);
   return;
 } else {
   __shared__ sd::LongType length;

   // Cache shape information for x buffer
   __shared__ sd::LongType xRank;
   __shared__ const sd::LongType* xShapePtr;
   __shared__ const sd::LongType* xStridePtr;

   // Cache shape information for z buffer
   __shared__ sd::LongType zRank;
   __shared__ const sd::LongType* zShapePtr;
   __shared__ const sd::LongType* zStridePtr;
   __shared__ bool sameDense;

   if (threadIdx.x == 0) {
     length = shape::length(xShapeInfo);

     // Cache x shape information
     xRank = shape::rank(xShapeInfo);
     xShapePtr = shape::shapeOf(xShapeInfo);
     xStridePtr = shape::stride(xShapeInfo);

     // Cache z shape information
     zRank = shape::rank(zShapeInfo);
     zShapePtr = shape::shapeOf(zShapeInfo);
     zStridePtr = shape::stride(zShapeInfo);

     const bool lenMatch = (length > 0) && (shape::length(zShapeInfo) == length);
     auto isDenseC = [](sd::LongType rank, const sd::LongType* shp, const sd::LongType* str, char ord) -> bool {
       if (rank <= 0 || ord != 'c') return false;
       sd::LongType expected = 1;
       for (sd::LongType d = rank - 1; d >= 0; --d) {
         if (shp[d] > 1) {
           if (str[d] != expected) return false;
           expected *= shp[d];
         }
       }
       return true;
     };
     auto isDenseF = [](sd::LongType rank, const sd::LongType* shp, const sd::LongType* str, char ord) -> bool {
       if (rank <= 0 || ord != 'f') return false;
       sd::LongType expected = 1;
       for (sd::LongType d = 0; d < rank; ++d) {
         if (shp[d] > 1) {
           if (str[d] != expected) return false;
           expected *= shp[d];
         }
       }
       return true;
     };
     const char xOrd = shape::order(xShapeInfo);
     const char zOrd = shape::order(zShapeInfo);
     sameDense = lenMatch && (
         (isDenseC(xRank, xShapePtr, xStridePtr, xOrd) && isDenseC(zRank, zShapePtr, zStridePtr, zOrd)) ||
         (isDenseF(xRank, xShapePtr, xStridePtr, xOrd) && isDenseF(zRank, zShapePtr, zStridePtr, zOrd)));
   }
   __syncthreads();

   sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
   sd::LongType totalThreads = static_cast<sd::LongType>(gridDim.x) * blockDim.x;

   if (sameDense) {
     const uintptr_t xAddr = reinterpret_cast<uintptr_t>(x);
     const uintptr_t zAddr = reinterpret_cast<uintptr_t>(z);
     if constexpr (sizeof(X) == 4) {
       if ((xAddr & 15u) == 0u && (zAddr & 15u) == 0u && length >= 4) {
         const sd::LongType vecLen = length >> 2;
         const uint4* xVec = reinterpret_cast<const uint4*>(x);
         uint4* zVec = reinterpret_cast<uint4*>(z);
         for (sd::LongType i = tid; i < vecLen; i += totalThreads) {
           const uint4 inRaw = __ldg(xVec + i);
           const X* xv = reinterpret_cast<const X*>(&inRaw);
           uint4 outRaw;
           X* zv = reinterpret_cast<X*>(&outRaw);
           zv[0] = OpType::op(xv[0], params);
           zv[1] = OpType::op(xv[1], params);
           zv[2] = OpType::op(xv[2], params);
           zv[3] = OpType::op(xv[3], params);
           zVec[i] = outRaw;
         }
         for (sd::LongType i = (vecLen << 2) + tid; i < length; i += totalThreads) {
           z[i] = OpType::op(x[i], params);
         }
         return;
       }
     } else if constexpr (sizeof(X) == 2) {
       if ((xAddr & 15u) == 0u && (zAddr & 15u) == 0u && length >= 8) {
         const sd::LongType vecLen = length >> 3;
         const uint4* xVec = reinterpret_cast<const uint4*>(x);
         uint4* zVec = reinterpret_cast<uint4*>(z);
         for (sd::LongType i = tid; i < vecLen; i += totalThreads) {
           const uint4 inRaw = __ldg(xVec + i);
           const X* xv = reinterpret_cast<const X*>(&inRaw);
           uint4 outRaw;
           X* zv = reinterpret_cast<X*>(&outRaw);
           #pragma unroll
           for (int k = 0; k < 8; ++k) {
             zv[k] = OpType::op(xv[k], params);
           }
           zVec[i] = outRaw;
         }
         for (sd::LongType i = (vecLen << 3) + tid; i < length; i += totalThreads) {
           z[i] = OpType::op(x[i], params);
         }
         return;
       }
     }
     for (sd::LongType i = tid; i < length; i += totalThreads) {
       z[i] = OpType::op(x[i], params);
     }
     return;
   }

   for (sd::LongType i = tid; i < length; i += totalThreads) {
     sd::LongType xCoords[SD_MAX_RANK];
     sd::LongType zCoords[SD_MAX_RANK];
     sd::LongType xOffset;
     sd::LongType zOffset;

     INDEX2COORDS(i, xRank, xShapePtr, xCoords);
     COORDS2INDEX(xRank, xStridePtr, xCoords, xOffset);
     INDEX2COORDS(i, zRank, zShapePtr, zCoords);
     COORDS2INDEX(zRank, zStridePtr, zCoords, zOffset);

     z[zOffset] = OpType::op(x[xOffset], params);
   }
 }
};
template <typename X>
template <typename OpType>
SD_HOST void TransformStrict<X>::intermediateShaped(dim3 launchDims, cudaStream_t *stream, const void *x,
                                                   const sd::LongType *xShape, sd::LongType xRank, void *extraParams, void *z,
                                                   const sd::LongType *zShape, sd::LongType zRank,
                                                   sd::LongType *allocationPointer,
                                                   void *reductionPointer, const sd::LongType *tadShapeInfo,
                                                   const sd::LongType *tadOffsets) {
 transformStrictSimple<X, OpType><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
     x, xShape, xRank, extraParams, z, zShape, zRank, allocationPointer, reductionPointer, tadShapeInfo, tadOffsets);
 sd::DebugHelper::checkErrorCode(stream, "transformStrict(...) failed");
}

#ifdef SD_SPLIT_TYPE_INDEX
#if COUNT_NARG(SD_COMMON_TYPES) > SD_SPLIT_TYPE_INDEX
BUILD_SINGLE_TEMPLATE( class TransformStrict, , SD_SPLIT_TYPE_LIST);
#endif
#else
BUILD_SINGLE_TEMPLATE( class TransformStrict, , SD_COMMON_TYPES);
#endif
}  // namespace transform
}  // namespace functions
