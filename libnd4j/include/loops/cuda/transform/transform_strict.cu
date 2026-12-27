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
SD_KERNEL __launch_bounds__(256, 4) SD_INLINE void transformStrictSimple(const void *x, const sd::LongType *xShapeInfo, sd::LongType xRank, void *params, void *z,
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
   __shared__ bool sameShape;
   __shared__ bool innerVec4Same;
   __shared__ bool innerVec8Same;
   __shared__ sd::LongType sXShape[8];
   __shared__ sd::LongType sXStride[8];
   __shared__ sd::LongType sZShape[8];
   __shared__ sd::LongType sZStride[8];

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

     sameShape = false;
     innerVec4Same = false;
     innerVec8Same = false;
     if (!sameDense && lenMatch) {
       if (xRank > 0 && xRank <= 8) {
         for (sd::LongType d = 0; d < xRank; ++d) {
           sXShape[d] = xShapePtr[d];
           sXStride[d] = xStridePtr[d];
         }
       }
       if (zRank > 0 && zRank <= 8) {
         for (sd::LongType d = 0; d < zRank; ++d) {
           sZShape[d] = zShapePtr[d];
           sZStride[d] = zStridePtr[d];
         }
       }
       if (xRank == zRank && xRank > 0 && xRank <= 8) {
         bool eq = true;
         for (sd::LongType d = 0; d < xRank; ++d) {
           if (sXShape[d] != sZShape[d]) { eq = false; break; }
         }
         sameShape = eq;
         if (eq && sXShape[xRank - 1] > 1 && sXStride[xRank - 1] == 1 && sZStride[xRank - 1] == 1) {
           const uintptr_t xAddr = reinterpret_cast<uintptr_t>(x);
           const uintptr_t zAddr = reinterpret_cast<uintptr_t>(z);
           const sd::LongType innerLen = sXShape[xRank - 1];
           if constexpr (sizeof(X) == 4) {
             if ((xAddr & 15u) == 0u && (zAddr & 15u) == 0u && (innerLen & 3) == 0) {
               bool ok = true;
               for (sd::LongType d = 0; d < xRank - 1; ++d) {
                 if (sXShape[d] > 1 && (((sXStride[d] & 3) != 0) || ((sZStride[d] & 3) != 0))) {
                   ok = false; break;
                 }
               }
               innerVec4Same = ok;
             }
           } else if constexpr (sizeof(X) == 2) {
             if ((xAddr & 15u) == 0u && (zAddr & 15u) == 0u && (innerLen & 7) == 0) {
               bool ok = true;
               for (sd::LongType d = 0; d < xRank - 1; ++d) {
                 if (sXShape[d] > 1 && (((sXStride[d] & 7) != 0) || ((sZStride[d] & 7) != 0))) {
                   ok = false; break;
                 }
               }
               innerVec8Same = ok;
             }
           }
         }
       }
     }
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
         if (vecLen <= 0x7fffffffLL) {
           const uint32_t vlen32 = static_cast<uint32_t>(vecLen);
           const uint32_t step32 = static_cast<uint32_t>(totalThreads);
           for (uint32_t i = static_cast<uint32_t>(tid); i < vlen32; i += step32) {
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
         } else {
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
         if (vecLen <= 0x7fffffffLL) {
           const uint32_t vlen32 = static_cast<uint32_t>(vecLen);
           const uint32_t step32 = static_cast<uint32_t>(totalThreads);
           for (uint32_t i = static_cast<uint32_t>(tid); i < vlen32; i += step32) {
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
         } else {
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

   if (innerVec4Same) {
     if constexpr (sizeof(X) == 4) {
       const sd::LongType vecLen = length >> 2;
       const sd::LongType innerVec = sXShape[xRank - 1] >> 2;
       const int rk = static_cast<int>(xRank);
       if (vecLen <= 0x7fffffffLL) {
         const uint32_t vlen32 = static_cast<uint32_t>(vecLen);
         const uint32_t step32 = static_cast<uint32_t>(totalThreads);
         const uint32_t ivec32 = static_cast<uint32_t>(innerVec);
         for (uint32_t vi = static_cast<uint32_t>(tid); vi < vlen32; vi += step32) {
           uint32_t row = vi / ivec32;
           const uint32_t colVec = vi - row * ivec32;
           sd::LongType baseX = 0, baseZ = 0;
           for (int d = rk - 2; d >= 0; --d) {
             const uint32_t dim = static_cast<uint32_t>(sXShape[d]);
             const uint32_t coord = (d > 0) ? (row % dim) : row;
             if (d > 0) row /= dim;
             baseX += static_cast<sd::LongType>(coord) * sXStride[d];
             baseZ += static_cast<sd::LongType>(coord) * sZStride[d];
           }
           const uint4 inRaw = __ldg(reinterpret_cast<const uint4*>(x + baseX) + colVec);
           const X* xv = reinterpret_cast<const X*>(&inRaw);
           uint4 outRaw;
           X* zv = reinterpret_cast<X*>(&outRaw);
           zv[0] = OpType::op(xv[0], params);
           zv[1] = OpType::op(xv[1], params);
           zv[2] = OpType::op(xv[2], params);
           zv[3] = OpType::op(xv[3], params);
           reinterpret_cast<uint4*>(z + baseZ)[colVec] = outRaw;
         }
       } else {
         for (sd::LongType vi = tid; vi < vecLen; vi += totalThreads) {
           sd::LongType row = vi / innerVec;
           const sd::LongType colVec = vi - row * innerVec;
           sd::LongType baseX = 0, baseZ = 0;
           for (int d = rk - 2; d >= 0; --d) {
             const sd::LongType dim = sXShape[d];
             const sd::LongType coord = (d > 0) ? (row % dim) : row;
             if (d > 0) row /= dim;
             baseX += coord * sXStride[d];
             baseZ += coord * sZStride[d];
           }
           const uint4 inRaw = __ldg(reinterpret_cast<const uint4*>(x + baseX) + colVec);
           const X* xv = reinterpret_cast<const X*>(&inRaw);
           uint4 outRaw;
           X* zv = reinterpret_cast<X*>(&outRaw);
           zv[0] = OpType::op(xv[0], params);
           zv[1] = OpType::op(xv[1], params);
           zv[2] = OpType::op(xv[2], params);
           zv[3] = OpType::op(xv[3], params);
           reinterpret_cast<uint4*>(z + baseZ)[colVec] = outRaw;
         }
       }
       return;
     }
   } else if (innerVec8Same) {
     if constexpr (sizeof(X) == 2) {
       const sd::LongType vecLen = length >> 3;
       const sd::LongType innerVec = sXShape[xRank - 1] >> 3;
       const int rk = static_cast<int>(xRank);
       if (vecLen <= 0x7fffffffLL) {
         const uint32_t vlen32 = static_cast<uint32_t>(vecLen);
         const uint32_t step32 = static_cast<uint32_t>(totalThreads);
         const uint32_t ivec32 = static_cast<uint32_t>(innerVec);
         for (uint32_t vi = static_cast<uint32_t>(tid); vi < vlen32; vi += step32) {
           uint32_t row = vi / ivec32;
           const uint32_t colVec = vi - row * ivec32;
           sd::LongType baseX = 0, baseZ = 0;
           for (int d = rk - 2; d >= 0; --d) {
             const uint32_t dim = static_cast<uint32_t>(sXShape[d]);
             const uint32_t coord = (d > 0) ? (row % dim) : row;
             if (d > 0) row /= dim;
             baseX += static_cast<sd::LongType>(coord) * sXStride[d];
             baseZ += static_cast<sd::LongType>(coord) * sZStride[d];
           }
           const uint4 inRaw = __ldg(reinterpret_cast<const uint4*>(x + baseX) + colVec);
           const X* xv = reinterpret_cast<const X*>(&inRaw);
           uint4 outRaw;
           X* zv = reinterpret_cast<X*>(&outRaw);
           #pragma unroll
           for (int k = 0; k < 8; ++k) {
             zv[k] = OpType::op(xv[k], params);
           }
           reinterpret_cast<uint4*>(z + baseZ)[colVec] = outRaw;
         }
       } else {
         for (sd::LongType vi = tid; vi < vecLen; vi += totalThreads) {
           sd::LongType row = vi / innerVec;
           const sd::LongType colVec = vi - row * innerVec;
           sd::LongType baseX = 0, baseZ = 0;
           for (int d = rk - 2; d >= 0; --d) {
             const sd::LongType dim = sXShape[d];
             const sd::LongType coord = (d > 0) ? (row % dim) : row;
             if (d > 0) row /= dim;
             baseX += coord * sXStride[d];
             baseZ += coord * sZStride[d];
           }
           const uint4 inRaw = __ldg(reinterpret_cast<const uint4*>(x + baseX) + colVec);
           const X* xv = reinterpret_cast<const X*>(&inRaw);
           uint4 outRaw;
           X* zv = reinterpret_cast<X*>(&outRaw);
           #pragma unroll
           for (int k = 0; k < 8; ++k) {
             zv[k] = OpType::op(xv[k], params);
           }
           reinterpret_cast<uint4*>(z + baseZ)[colVec] = outRaw;
         }
       }
       return;
     }
   }

   if (sameShape) {
     const int rk = static_cast<int>(xRank);
     if (length <= 0x7fffffffLL) {
       const uint32_t len32 = static_cast<uint32_t>(length);
       const uint32_t step32 = static_cast<uint32_t>(totalThreads);
       for (uint32_t i = static_cast<uint32_t>(tid); i < len32; i += step32) {
         uint32_t rem = i;
         sd::LongType xOffset = 0, zOffset = 0;
         for (int d = rk - 1; d >= 0; --d) {
           const uint32_t dim = static_cast<uint32_t>(sXShape[d]);
           const uint32_t coord = (d > 0) ? (rem % dim) : rem;
           if (d > 0) rem /= dim;
           xOffset += static_cast<sd::LongType>(coord) * sXStride[d];
           zOffset += static_cast<sd::LongType>(coord) * sZStride[d];
         }
         z[zOffset] = OpType::op(x[xOffset], params);
       }
     } else {
       for (sd::LongType i = tid; i < length; i += totalThreads) {
         sd::LongType rem = i;
         sd::LongType xOffset = 0, zOffset = 0;
         for (int d = rk - 1; d >= 0; --d) {
           const sd::LongType dim = sXShape[d];
           const sd::LongType coord = (d > 0) ? (rem % dim) : rem;
           if (d > 0) rem /= dim;
           xOffset += coord * sXStride[d];
           zOffset += coord * sZStride[d];
         }
         z[zOffset] = OpType::op(x[xOffset], params);
       }
     }
     return;
   }

   const sd::LongType* xSh = (xRank > 0 && xRank <= 8) ? sXShape : xShapePtr;
   const sd::LongType* xSt = (xRank > 0 && xRank <= 8) ? sXStride : xStridePtr;
   const sd::LongType* zSh = (zRank > 0 && zRank <= 8) ? sZShape : zShapePtr;
   const sd::LongType* zSt = (zRank > 0 && zRank <= 8) ? sZStride : zStridePtr;
   for (sd::LongType i = tid; i < length; i += totalThreads) {
     sd::LongType xOffset = 0, zOffset = 0;
     {
       sd::LongType rem = i;
       for (sd::LongType d = xRank - 1; d >= 0; --d) {
         const sd::LongType dim = xSh[d];
         const sd::LongType coord = (d > 0) ? (rem % dim) : rem;
         if (d > 0) rem /= dim;
         xOffset += coord * xSt[d];
       }
     }
     {
       sd::LongType rem = i;
       for (sd::LongType d = zRank - 1; d >= 0; --d) {
         const sd::LongType dim = zSh[d];
         const sd::LongType coord = (d > 0) ? (rem % dim) : rem;
         if (d > 0) rem /= dim;
         zOffset += coord * zSt[d];
       }
     }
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
