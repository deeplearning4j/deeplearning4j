/******************************************************************************
*
* This program and the accompanying materials are made available under the
* terms of the Apache License, Version 2.0 which is available at
* https://www.apache.org/licenses/LICENSE-2.0.
*
*  See the NOTICE file distributed with this work for additional
*  information regarding copyright ownership.
* Unless required by applicable law or agreed to in writing,
* software distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*
* SPDX-License-Identifier: Apache-2.0
******************************************************************************/

//
// @author raver119@gmail.com
//
#include <helpers/DebugHelper.h>
#include <loops/legacy_ops.h>
#include <loops/transform_any.h>
#include <loops/transform_any_fp8.h>
#include <system/env_functions.h>
#include <system/op_boilerplate.h>
#include <types/types.h>

using namespace simdOps;

////////////////////////////////////////////////////////////////////////////////
// The kernel that calls the transform CUDA method,
// caching shape info in shared memory for offset computations.
template <typename X, typename Z, typename OpType>
SD_KERNEL SD_INLINE void transformAnySimpleCached(
    const void* x,
    const sd::LongType* xShapeInfo,
    sd::LongType xRank,
    void* params,
    void* z,
    const sd::LongType* zShapeInfo,
    sd::LongType zRank,
    sd::LongType* allocationPointer,
    void* reductionPointer,
    const sd::LongType* tadShapeInfo,
    const sd::LongType* tadOffsets)
{
  // Just delegate to transformCuda,
  // which will do the shape caching logic for coords->offset conversions.
  functions::transform::TransformAny<X, Z>::template transformCuda<OpType>(
      x, xShapeInfo, params, z, zShapeInfo, allocationPointer, reductionPointer, tadShapeInfo, tadOffsets);
}

namespace functions {
namespace transform {

////////////////////////////////////////////////////////////////////////////////
// Implementation of the "executeTransformShaped" that calls the new cached kernel
template <typename X, typename Z>
SD_HOST void TransformAny<X, Z>::executeTransformShaped(
    dim3 launchDims,
    cudaStream_t* stream,
    const int opNum,
    const void* x,
    const sd::LongType* xShape,
    sd::LongType xRank,
    void* extraParams,
    void* z,
    const sd::LongType* zShape,
    sd::LongType zRank,
    sd::LongType* allocationPointer,
    void* reductionPointer,
    const sd::LongType* tadShapeInfo,
    const sd::LongType* tadOffsets)
{
  DISPATCH_BY_OPNUM_TT(
      intermediateShaped,
      PARAMS(launchDims, stream, x, xShape, xRank, extraParams, z, zShape, zRank, allocationPointer,
             reductionPointer, tadShapeInfo, tadOffsets),
      TRANSFORM_ANY_OPS);

  sd::DebugHelper::checkErrorCode(stream, "transformAny executeTransformShaped(...) failed");
}

////////////////////////////////////////////////////////////////////////////////
// The transformCuda method that uses shared memory for shape/stride caching,
// then does coords->offset conversions.
template <typename X, typename Z>
template <typename OpType>
SD_DEVICE void TransformAny<X, Z>::transformCuda(
    const void* vx,
    const sd::LongType* xShapeInfo,
    void* vparams,
    void* vz,
    const sd::LongType* zShapeInfo,
    sd::LongType* allocationPointer,
    void* vreductionPointer,
    const sd::LongType* tadShapeInfo,
    const sd::LongType* tadOffsets)
{
  // cast pointers
  auto x      = reinterpret_cast<const X*>(vx);
  auto z      = reinterpret_cast<Z*>(vz);
  auto params = reinterpret_cast<X*>(vparams);

  if (x == nullptr || z == nullptr) return;

  // cache shape info in shared memory
  __shared__ sd::LongType length;
  __shared__ int xRank;
  __shared__ const sd::LongType* xShapePtr;
  __shared__ const sd::LongType* xStridePtr;

  __shared__ int zRank;
  __shared__ const sd::LongType* zShapePtr;
  __shared__ const sd::LongType* zStridePtr;
  __shared__ bool sameDense;

  if (threadIdx.x == 0) {
    length      = shape::length(xShapeInfo);

    xRank       = shape::rank(xShapeInfo);
    xShapePtr   = shape::shapeOf(xShapeInfo);
    xStridePtr  = shape::stride(xShapeInfo);

    zRank       = shape::rank(zShapeInfo);
    zShapePtr   = shape::shapeOf(zShapeInfo);
    zStridePtr  = shape::stride(zShapeInfo);

    const bool lenMatch = (length > 0) && (shape::length(zShapeInfo) == length);
    auto isDenseC = [](int rank, const sd::LongType* shp, const sd::LongType* str, char ord) -> bool {
      if (rank <= 0 || ord != 'c') return false;
      sd::LongType expected = 1;
      for (int d = rank - 1; d >= 0; --d) {
        if (shp[d] > 1) {
          if (str[d] != expected) return false;
          expected *= shp[d];
        }
      }
      return true;
    };
    auto isDenseF = [](int rank, const sd::LongType* shp, const sd::LongType* str, char ord) -> bool {
      if (rank <= 0 || ord != 'f') return false;
      sd::LongType expected = 1;
      for (int d = 0; d < rank; ++d) {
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

  // do the transform
  const sd::LongType tid          = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType totalThreads = static_cast<sd::LongType>(gridDim.x) * blockDim.x;

  if (sameDense) {
    if constexpr (std::is_same<OpType, simdOps::Assign<X, Z>>::value) {
      const uintptr_t xAddr = reinterpret_cast<uintptr_t>(x);
      const uintptr_t zAddr = reinterpret_cast<uintptr_t>(z);
      if constexpr (sizeof(X) == 4 && sizeof(Z) == 2) {
        if ((xAddr & 15u) == 0u && (zAddr & 7u) == 0u && length >= 4) {
          const sd::LongType vecLen = length >> 2;
          const uint4* xVec = reinterpret_cast<const uint4*>(x);
          uint2* zVec = reinterpret_cast<uint2*>(z);
          for (sd::LongType i = tid; i < vecLen; i += totalThreads) {
            const uint4 inRaw = __ldg(xVec + i);
            const X* xv = reinterpret_cast<const X*>(&inRaw);
            uint2 outRaw;
            Z* zv = reinterpret_cast<Z*>(&outRaw);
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
      } else if constexpr (sizeof(X) == 2 && sizeof(Z) == 4) {
        if ((xAddr & 7u) == 0u && (zAddr & 15u) == 0u && length >= 4) {
          const sd::LongType vecLen = length >> 2;
          const uint2* xVec = reinterpret_cast<const uint2*>(x);
          uint4* zVec = reinterpret_cast<uint4*>(z);
          for (sd::LongType i = tid; i < vecLen; i += totalThreads) {
            const uint2 inRaw = __ldg(xVec + i);
            const X* xv = reinterpret_cast<const X*>(&inRaw);
            uint4 outRaw;
            Z* zv = reinterpret_cast<Z*>(&outRaw);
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
      } else if constexpr (sizeof(X) == 2 && sizeof(Z) == 2) {
        if ((xAddr & 15u) == 0u && (zAddr & 15u) == 0u && length >= 8) {
          const sd::LongType vecLen = length >> 3;
          const uint4* xVec = reinterpret_cast<const uint4*>(x);
          uint4* zVec = reinterpret_cast<uint4*>(z);
          for (sd::LongType i = tid; i < vecLen; i += totalThreads) {
            const uint4 inRaw = __ldg(xVec + i);
            const X* xv = reinterpret_cast<const X*>(&inRaw);
            uint4 outRaw;
            Z* zv = reinterpret_cast<Z*>(&outRaw);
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
      } else if constexpr (sizeof(X) == 4 && sizeof(Z) == 4) {
        if ((xAddr & 15u) == 0u && (zAddr & 15u) == 0u && length >= 4) {
          const sd::LongType vecLen = length >> 2;
          const uint4* xVec = reinterpret_cast<const uint4*>(x);
          uint4* zVec = reinterpret_cast<uint4*>(z);
          for (sd::LongType i = tid; i < vecLen; i += totalThreads) {
            const uint4 inRaw = __ldg(xVec + i);
            const X* xv = reinterpret_cast<const X*>(&inRaw);
            uint4 outRaw;
            Z* zv = reinterpret_cast<Z*>(&outRaw);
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
      }
    }
    for (sd::LongType i = tid; i < length; i += totalThreads) {
      z[i] = OpType::op(x[i], params);
    }
    return;
  }

  for (sd::LongType i = tid; i < length; i += totalThreads) {
    sd::LongType coordsX[SD_MAX_RANK];
    sd::LongType coordsZ[SD_MAX_RANK];
    sd::LongType offsetX;
    sd::LongType offsetZ;

    // convert i -> coords -> offset for x
    INDEX2COORDS(i, xRank, xShapePtr, coordsX);
    COORDS2INDEX(xRank, xStridePtr, coordsX, offsetX);

    // convert i -> coords -> offset for z
    INDEX2COORDS(i, zRank, zShapePtr, coordsZ);
    COORDS2INDEX(zRank, zStridePtr, coordsZ, offsetZ);

    z[offsetZ] = OpType::op(x[offsetX], params);
  }
}

////////////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
template <typename OpType>
SD_HOST void TransformAny<X, Z>::intermediateShaped(
    dim3 launchDims,
    cudaStream_t* stream,
    const void* x,
    const sd::LongType* xShape,
    sd::LongType xRank,
    void* extraParams,
    void* z,
    const sd::LongType* zShape,
    sd::LongType zRank,
    sd::LongType* allocationPointer,
    void* reductionPointer,
    const sd::LongType* tadShapeInfo,
    const sd::LongType* tadOffsets)
{
  // We call the new transformAnySimpleCached kernel
  transformAnySimpleCached<X, Z, OpType>
  <<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      x,
      xShape,
      xRank,
      extraParams,
      z,
      zShape,
      zRank,
      allocationPointer,
      reductionPointer,
      tadShapeInfo,
      tadOffsets);

  sd::DebugHelper::checkErrorCode(stream, "transformAny(...) cached kernel failed");
}

////////////////////////////////////////////////////////////////////////////////
template <typename F8>
template <typename T>
SD_HOST void TransformAnyFp8<F8>::executeToFp8(dim3 launchDims, cudaStream_t* stream, int opNum, const void* x,
                                               const sd::LongType* xShape, sd::LongType xRank, void* extraParams,
                                               void* z, const sd::LongType* zShape, sd::LongType zRank) {
  TransformAny<T, F8>::executeTransformShaped(launchDims, stream, opNum, x, xShape, xRank, extraParams, z, zShape,
                                              zRank, nullptr, nullptr, nullptr, nullptr);
}

////////////////////////////////////////////////////////////////////////////////
template <typename F8>
template <typename T>
SD_HOST void TransformAnyFp8<F8>::executeFromFp8(dim3 launchDims, cudaStream_t* stream, int opNum, const void* x,
                                                 const sd::LongType* xShape, sd::LongType xRank, void* extraParams,
                                                 void* z, const sd::LongType* zShape, sd::LongType zRank) {
  TransformAny<F8, T>::executeTransformShaped(launchDims, stream, opNum, x, xShape, xRank, extraParams, z, zShape,
                                              zRank, nullptr, nullptr, nullptr, nullptr);
}

#ifdef SD_SPLIT_TYPE_INDEX
#if COUNT_NARG(SD_COMMON_TYPES) > SD_SPLIT_TYPE_INDEX
BUILD_DOUBLE_TEMPLATE( class TransformAny, , SD_SPLIT_TYPE_LIST, SD_COMMON_TYPES);
#endif
#else
BUILD_DOUBLE_TEMPLATE( class TransformAny, , SD_COMMON_TYPES, SD_COMMON_TYPES);
#endif

#if defined(HAS_FLOAT8)
// Conversions between FP8 and the common types split with the arithmetic
// matrix; conversions between the FP8 encodings are emitted once.
#define SD_TRANSFORM_ANY_FP8_ARGS                                                                             \
  (dim3 launchDims, cudaStream_t * stream, int opNum, const void* x, const sd::LongType* xShape,             \
   sd::LongType xRank, void* extraParams, void* z, const sd::LongType* zShape, sd::LongType zRank)

#if !defined(SD_SPLIT_TYPE_INDEX) || SD_SPLIT_TYPE_INDEX == 0
template void TransformAnyFp8<sd::float8>::executeToFp8<sd::float8> SD_TRANSFORM_ANY_FP8_ARGS;
template void TransformAnyFp8<sd::float8>::executeToFp8<sd::float8_e5m2> SD_TRANSFORM_ANY_FP8_ARGS;
template void TransformAnyFp8<sd::float8_e5m2>::executeToFp8<sd::float8> SD_TRANSFORM_ANY_FP8_ARGS;
template void TransformAnyFp8<sd::float8_e5m2>::executeToFp8<sd::float8_e5m2> SD_TRANSFORM_ANY_FP8_ARGS;
#endif

#ifdef SD_SPLIT_TYPE_INDEX
#if COUNT_NARG(SD_COMMON_TYPES) > SD_SPLIT_TYPE_INDEX
BUILD_SINGLE_TEMPLATE(void TransformAnyFp8<sd::float8>::executeToFp8, SD_TRANSFORM_ANY_FP8_ARGS,
                      SD_SPLIT_TYPE_LIST);
BUILD_SINGLE_TEMPLATE(void TransformAnyFp8<sd::float8>::executeFromFp8, SD_TRANSFORM_ANY_FP8_ARGS,
                      SD_SPLIT_TYPE_LIST);
BUILD_SINGLE_TEMPLATE(void TransformAnyFp8<sd::float8_e5m2>::executeToFp8, SD_TRANSFORM_ANY_FP8_ARGS,
                      SD_SPLIT_TYPE_LIST);
BUILD_SINGLE_TEMPLATE(void TransformAnyFp8<sd::float8_e5m2>::executeFromFp8, SD_TRANSFORM_ANY_FP8_ARGS,
                      SD_SPLIT_TYPE_LIST);
#endif
#else
BUILD_SINGLE_TEMPLATE(void TransformAnyFp8<sd::float8>::executeToFp8, SD_TRANSFORM_ANY_FP8_ARGS,
                      SD_COMMON_TYPES);
BUILD_SINGLE_TEMPLATE(void TransformAnyFp8<sd::float8>::executeFromFp8, SD_TRANSFORM_ANY_FP8_ARGS,
                      SD_COMMON_TYPES);
BUILD_SINGLE_TEMPLATE(void TransformAnyFp8<sd::float8_e5m2>::executeToFp8, SD_TRANSFORM_ANY_FP8_ARGS,
                      SD_COMMON_TYPES);
BUILD_SINGLE_TEMPLATE(void TransformAnyFp8<sd::float8_e5m2>::executeFromFp8, SD_TRANSFORM_ANY_FP8_ARGS,
                      SD_COMMON_TYPES);
#endif

#undef SD_TRANSFORM_ANY_FP8_ARGS
#endif

}  // namespace transform
}  // namespace functions
