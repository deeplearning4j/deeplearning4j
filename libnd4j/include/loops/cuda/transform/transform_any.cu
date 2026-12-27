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
#include <cuda_bf16.h>
#include <cuda_fp16.h>

using namespace simdOps;

namespace {
template <typename X, typename Z, typename OpType>
SD_DEVICE __forceinline__ uint2 assignCast4To2(const uint4 inRaw, void* params) {
  uint2 outRaw;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same<OpType, simdOps::Assign<X, Z>>::value &&
                std::is_same<X, float>::value && std::is_same<Z, bfloat16>::value) {
    const float4 fv = *reinterpret_cast<const float4*>(&inRaw);
    const __nv_bfloat162 lo = __floats2bfloat162_rn(fv.x, fv.y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(fv.z, fv.w);
    outRaw.x = *reinterpret_cast<const uint32_t*>(&lo);
    outRaw.y = *reinterpret_cast<const uint32_t*>(&hi);
    return outRaw;
  } else if constexpr (std::is_same<OpType, simdOps::Assign<X, Z>>::value &&
                       std::is_same<X, float>::value && std::is_same<Z, float16>::value) {
    const float4 fv = *reinterpret_cast<const float4*>(&inRaw);
    const __half2 lo = __floats2half2_rn(fv.x, fv.y);
    const __half2 hi = __floats2half2_rn(fv.z, fv.w);
    outRaw.x = *reinterpret_cast<const uint32_t*>(&lo);
    outRaw.y = *reinterpret_cast<const uint32_t*>(&hi);
    return outRaw;
  }
#endif
  const X* xv = reinterpret_cast<const X*>(&inRaw);
  Z* zv = reinterpret_cast<Z*>(&outRaw);
  zv[0] = OpType::op(xv[0], static_cast<X*>(params));
  zv[1] = OpType::op(xv[1], static_cast<X*>(params));
  zv[2] = OpType::op(xv[2], static_cast<X*>(params));
  zv[3] = OpType::op(xv[3], static_cast<X*>(params));
  return outRaw;
}

template <typename X, typename Z, typename OpType>
SD_DEVICE __forceinline__ uint4 assignCast2To4(const uint2 inRaw, void* params) {
  uint4 outRaw;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same<OpType, simdOps::Assign<X, Z>>::value &&
                std::is_same<X, bfloat16>::value && std::is_same<Z, float>::value) {
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&inRaw.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&inRaw.y));
    const float4 fv = make_float4(lo.x, lo.y, hi.x, hi.y);
    return *reinterpret_cast<const uint4*>(&fv);
  } else if constexpr (std::is_same<OpType, simdOps::Assign<X, Z>>::value &&
                       std::is_same<X, float16>::value && std::is_same<Z, float>::value) {
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&inRaw.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&inRaw.y));
    const float4 fv = make_float4(lo.x, lo.y, hi.x, hi.y);
    return *reinterpret_cast<const uint4*>(&fv);
  }
#endif
  const X* xv = reinterpret_cast<const X*>(&inRaw);
  Z* zv = reinterpret_cast<Z*>(&outRaw);
  zv[0] = OpType::op(xv[0], static_cast<X*>(params));
  zv[1] = OpType::op(xv[1], static_cast<X*>(params));
  zv[2] = OpType::op(xv[2], static_cast<X*>(params));
  zv[3] = OpType::op(xv[3], static_cast<X*>(params));
  return outRaw;
}
} // namespace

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
  __shared__ bool sameShape;
  __shared__ bool innerContigSame;
  __shared__ bool innerVec4Same;
  __shared__ bool innerVec8Same;
  __shared__ bool innerVec4To2Same;
  __shared__ bool innerVec2To4Same;
  __shared__ sd::LongType sXShape[8];
  __shared__ sd::LongType sXStride[8];
  __shared__ sd::LongType sZShape[8];
  __shared__ sd::LongType sZStride[8];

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

    sameShape = false;
    innerContigSame = false;
    innerVec4Same = false;
    innerVec8Same = false;
    innerVec4To2Same = false;
    innerVec2To4Same = false;
    if (!sameDense && lenMatch) {
      if (xRank > 0 && xRank <= 8) {
        for (int d = 0; d < xRank; ++d) {
          sXShape[d] = xShapePtr[d];
          sXStride[d] = xStridePtr[d];
        }
      }
      if (zRank > 0 && zRank <= 8) {
        for (int d = 0; d < zRank; ++d) {
          sZShape[d] = zShapePtr[d];
          sZStride[d] = zStridePtr[d];
        }
      }
      if (xRank == zRank && xRank > 0 && xRank <= 8) {
        bool eq = true;
        for (int d = 0; d < xRank; ++d) {
          if (sXShape[d] != sZShape[d]) { eq = false; break; }
        }
        sameShape = eq;
        if (eq && sXShape[xRank - 1] > 1 && sXStride[xRank - 1] == 1 && sZStride[xRank - 1] == 1) {
          innerContigSame = true;
          if constexpr (std::is_same<OpType, simdOps::Assign<X, Z>>::value) {
            const uintptr_t xAddr = reinterpret_cast<uintptr_t>(x);
            const uintptr_t zAddr = reinterpret_cast<uintptr_t>(z);
            const sd::LongType innerLen = sXShape[xRank - 1];
            if constexpr (sizeof(X) == 4 && sizeof(Z) == 4) {
              if ((xAddr & 15u) == 0u && (zAddr & 15u) == 0u && (innerLen & 3) == 0) {
                bool ok = true;
                for (int d = 0; d < xRank - 1; ++d) {
                  if (sXShape[d] > 1 && (((sXStride[d] & 3) != 0) || ((sZStride[d] & 3) != 0))) {
                    ok = false; break;
                  }
                }
                innerVec4Same = ok;
              }
            } else if constexpr (sizeof(X) == 2 && sizeof(Z) == 2) {
              if ((xAddr & 15u) == 0u && (zAddr & 15u) == 0u && (innerLen & 7) == 0) {
                bool ok = true;
                for (int d = 0; d < xRank - 1; ++d) {
                  if (sXShape[d] > 1 && (((sXStride[d] & 7) != 0) || ((sZStride[d] & 7) != 0))) {
                    ok = false; break;
                  }
                }
                innerVec8Same = ok;
              }
            } else if constexpr (sizeof(X) == 4 && sizeof(Z) == 2) {
              if ((xAddr & 15u) == 0u && (zAddr & 7u) == 0u && (innerLen & 3) == 0) {
                bool ok = true;
                for (int d = 0; d < xRank - 1; ++d) {
                  if (sXShape[d] > 1 && (((sXStride[d] & 3) != 0) || ((sZStride[d] & 3) != 0))) {
                    ok = false; break;
                  }
                }
                innerVec4To2Same = ok;
              }
            } else if constexpr (sizeof(X) == 2 && sizeof(Z) == 4) {
              if ((xAddr & 7u) == 0u && (zAddr & 15u) == 0u && (innerLen & 3) == 0) {
                bool ok = true;
                for (int d = 0; d < xRank - 1; ++d) {
                  if (sXShape[d] > 1 && (((sXStride[d] & 3) != 0) || ((sZStride[d] & 3) != 0))) {
                    ok = false; break;
                  }
                }
                innerVec2To4Same = ok;
              }
            }
          }
        }
      }
    }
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
        if ((xAddr & 15u) == 0u && (zAddr & 15u) == 0u && length >= 8) {
          const sd::LongType vec8Len = length >> 3;
          const uint4* xVec = reinterpret_cast<const uint4*>(x);
          uint4* zVec = reinterpret_cast<uint4*>(z);
          for (sd::LongType i = tid; i < vec8Len; i += totalThreads) {
            const uint4 in0 = __ldg(xVec + (i << 1));
            const uint4 in1 = __ldg(xVec + (i << 1) + 1);
            const uint2 o0 = assignCast4To2<X, Z, OpType>(in0, params);
            const uint2 o1 = assignCast4To2<X, Z, OpType>(in1, params);
            zVec[i] = make_uint4(o0.x, o0.y, o1.x, o1.y);
          }
          for (sd::LongType i = (vec8Len << 3) + tid; i < length; i += totalThreads) {
            z[i] = OpType::op(x[i], params);
          }
          return;
        }
        if ((xAddr & 15u) == 0u && (zAddr & 7u) == 0u && length >= 4) {
          const sd::LongType vecLen = length >> 2;
          const uint4* xVec = reinterpret_cast<const uint4*>(x);
          uint2* zVec = reinterpret_cast<uint2*>(z);
          for (sd::LongType i = tid; i < vecLen; i += totalThreads) {
            zVec[i] = assignCast4To2<X, Z, OpType>(__ldg(xVec + i), params);
          }
          for (sd::LongType i = (vecLen << 2) + tid; i < length; i += totalThreads) {
            z[i] = OpType::op(x[i], params);
          }
          return;
        }
      } else if constexpr (sizeof(X) == 2 && sizeof(Z) == 4) {
        if ((xAddr & 15u) == 0u && (zAddr & 15u) == 0u && length >= 8) {
          const sd::LongType vec8Len = length >> 3;
          const uint4* xVec = reinterpret_cast<const uint4*>(x);
          uint4* zVec = reinterpret_cast<uint4*>(z);
          for (sd::LongType i = tid; i < vec8Len; i += totalThreads) {
            const uint4 inRaw = __ldg(xVec + i);
            zVec[i << 1]       = assignCast2To4<X, Z, OpType>(make_uint2(inRaw.x, inRaw.y), params);
            zVec[(i << 1) + 1] = assignCast2To4<X, Z, OpType>(make_uint2(inRaw.z, inRaw.w), params);
          }
          for (sd::LongType i = (vec8Len << 3) + tid; i < length; i += totalThreads) {
            z[i] = OpType::op(x[i], params);
          }
          return;
        }
        if ((xAddr & 7u) == 0u && (zAddr & 15u) == 0u && length >= 4) {
          const sd::LongType vecLen = length >> 2;
          const uint2* xVec = reinterpret_cast<const uint2*>(x);
          uint4* zVec = reinterpret_cast<uint4*>(z);
          for (sd::LongType i = tid; i < vecLen; i += totalThreads) {
            zVec[i] = assignCast2To4<X, Z, OpType>(__ldg(xVec + i), params);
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

  if (innerVec4Same) {
    if constexpr (std::is_same<OpType, simdOps::Assign<X, Z>>::value && sizeof(X) == 4 && sizeof(Z) == 4) {
      const sd::LongType vecLen = length >> 2;
      const sd::LongType innerVec = sXShape[xRank - 1] >> 2;
      const int rk = xRank;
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
          Z* zv = reinterpret_cast<Z*>(&outRaw);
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
          Z* zv = reinterpret_cast<Z*>(&outRaw);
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
    if constexpr (std::is_same<OpType, simdOps::Assign<X, Z>>::value && sizeof(X) == 2 && sizeof(Z) == 2) {
      const sd::LongType vecLen = length >> 3;
      const sd::LongType innerVec = sXShape[xRank - 1] >> 3;
      const int rk = xRank;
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
          Z* zv = reinterpret_cast<Z*>(&outRaw);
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
          Z* zv = reinterpret_cast<Z*>(&outRaw);
          #pragma unroll
          for (int k = 0; k < 8; ++k) {
            zv[k] = OpType::op(xv[k], params);
          }
          reinterpret_cast<uint4*>(z + baseZ)[colVec] = outRaw;
        }
      }
      return;
    }
  } else if (innerVec4To2Same) {
    if constexpr (std::is_same<OpType, simdOps::Assign<X, Z>>::value && sizeof(X) == 4 && sizeof(Z) == 2) {
      const sd::LongType vecLen = length >> 2;
      const sd::LongType innerVec = sXShape[xRank - 1] >> 2;
      const int rk = xRank;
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
          reinterpret_cast<uint2*>(z + baseZ)[colVec] = assignCast4To2<X, Z, OpType>(inRaw, params);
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
          reinterpret_cast<uint2*>(z + baseZ)[colVec] = assignCast4To2<X, Z, OpType>(inRaw, params);
        }
      }
      return;
    }
  } else if (innerVec2To4Same) {
    if constexpr (std::is_same<OpType, simdOps::Assign<X, Z>>::value && sizeof(X) == 2 && sizeof(Z) == 4) {
      const sd::LongType vecLen = length >> 2;
      const sd::LongType innerVec = sXShape[xRank - 1] >> 2;
      const int rk = xRank;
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
          const uint2 inRaw = __ldg(reinterpret_cast<const uint2*>(x + baseX) + colVec);
          reinterpret_cast<uint4*>(z + baseZ)[colVec] = assignCast2To4<X, Z, OpType>(inRaw, params);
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
          const uint2 inRaw = __ldg(reinterpret_cast<const uint2*>(x + baseX) + colVec);
          const X* xv = reinterpret_cast<const X*>(&inRaw);
          uint4 outRaw;
          Z* zv = reinterpret_cast<Z*>(&outRaw);
          zv[0] = OpType::op(xv[0], params);
          zv[1] = OpType::op(xv[1], params);
          zv[2] = OpType::op(xv[2], params);
          zv[3] = OpType::op(xv[3], params);
          reinterpret_cast<uint4*>(z + baseZ)[colVec] = outRaw;
        }
      }
      return;
    }
  }

  if (sameShape) {
    const int rk = xRank;
    if (length <= 0x7fffffffLL) {
      const uint32_t len32 = static_cast<uint32_t>(length);
      const uint32_t step32 = static_cast<uint32_t>(totalThreads);
      for (uint32_t i = static_cast<uint32_t>(tid); i < len32; i += step32) {
        uint32_t rem = i;
        sd::LongType offsetX = 0, offsetZ = 0;
        for (int d = rk - 1; d >= 0; --d) {
          const uint32_t dim = static_cast<uint32_t>(sXShape[d]);
          const uint32_t coord = (d > 0) ? (rem % dim) : rem;
          if (d > 0) rem /= dim;
          offsetX += static_cast<sd::LongType>(coord) * sXStride[d];
          offsetZ += static_cast<sd::LongType>(coord) * sZStride[d];
        }
        z[offsetZ] = OpType::op(x[offsetX], params);
      }
    } else {
      for (sd::LongType i = tid; i < length; i += totalThreads) {
        sd::LongType rem = i;
        sd::LongType offsetX = 0, offsetZ = 0;
        for (int d = rk - 1; d >= 0; --d) {
          const sd::LongType dim = sXShape[d];
          const sd::LongType coord = (d > 0) ? (rem % dim) : rem;
          if (d > 0) rem /= dim;
          offsetX += coord * sXStride[d];
          offsetZ += coord * sZStride[d];
        }
        z[offsetZ] = OpType::op(x[offsetX], params);
      }
    }
    return;
  }

  const sd::LongType* xSh = (xRank > 0 && xRank <= 8) ? sXShape : xShapePtr;
  const sd::LongType* xSt = (xRank > 0 && xRank <= 8) ? sXStride : xStridePtr;
  const sd::LongType* zSh = (zRank > 0 && zRank <= 8) ? sZShape : zShapePtr;
  const sd::LongType* zSt = (zRank > 0 && zRank <= 8) ? sZStride : zStridePtr;
  for (sd::LongType i = tid; i < length; i += totalThreads) {
    sd::LongType offsetX = 0, offsetZ = 0;
    {
      sd::LongType rem = i;
      for (int d = xRank - 1; d >= 0; --d) {
        const sd::LongType dim = xSh[d];
        const sd::LongType coord = (d > 0) ? (rem % dim) : rem;
        if (d > 0) rem /= dim;
        offsetX += coord * xSt[d];
      }
    }
    {
      sd::LongType rem = i;
      for (int d = zRank - 1; d >= 0; --d) {
        const sd::LongType dim = zSh[d];
        const sd::LongType coord = (d > 0) ? (rem % dim) : rem;
        if (d > 0) rem /= dim;
        offsetZ += coord * zSt[d];
      }
    }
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
