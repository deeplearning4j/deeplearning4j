/********************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ********************************************************************************/

//
//  @author raver119@gmail.com
//  @author Yurii Shyrma (iuriish@yahoo.com), created on 08.11.2018
//
#ifndef PAIRWISE_BOOL_CU
#define PAIRWISE_BOOL_CU

#include "../pairwise_bool.h"

using namespace simdOps;

////////////////////////////////////////////////////////////////////////////////
template <typename X, typename Z, typename OpType>
SD_KERNEL void pairwiseSimpleShaped(
    void const* vx,
    sd::LongType const* xShapeInfo,
    void const* vy,
    sd::LongType const* yShapeInfo,
    void* vz,
    sd::LongType const* zShapeInfo,
    void* vextraParams) {

  auto x            = reinterpret_cast<const X*>(vx);
  auto y            = reinterpret_cast<const X*>(vy);
  auto z            = reinterpret_cast<Z*>(vz);
  auto extraParams  = reinterpret_cast<X*>(vextraParams);

  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  __shared__ sd::LongType length;

  // Cache shape info
  __shared__ int xRank;
  __shared__ const sd::LongType* xShapePtr;
  __shared__ const sd::LongType* xStridePtr;

  __shared__ int yRank;
  __shared__ const sd::LongType* yShapePtr;
  __shared__ const sd::LongType* yStridePtr;

  __shared__ int zRank;
  __shared__ const sd::LongType* zShapePtr;
  __shared__ const sd::LongType* zStridePtr;
  __shared__ bool sameDense;
  __shared__ bool sameShapeAll;
  __shared__ sd::LongType sXShape[8];
  __shared__ sd::LongType sXStride[8];
  __shared__ sd::LongType sYShape[8];
  __shared__ sd::LongType sYStride[8];
  __shared__ sd::LongType sZShape[8];
  __shared__ sd::LongType sZStride[8];

  if (threadIdx.x == 0) {
    length      = shape::length(xShapeInfo);

    xRank       = shape::rank(xShapeInfo);
    xShapePtr   = shape::shapeOf(xShapeInfo);
    xStridePtr  = shape::stride(xShapeInfo);

    yRank       = shape::rank(yShapeInfo);
    yShapePtr   = shape::shapeOf(yShapeInfo);
    yStridePtr  = shape::stride(yShapeInfo);

    zRank       = shape::rank(zShapeInfo);
    zShapePtr   = shape::shapeOf(zShapeInfo);
    zStridePtr  = shape::stride(zShapeInfo);

    const bool lenMatch = (length > 0) && (shape::length(yShapeInfo) == length) && (shape::length(zShapeInfo) == length);
    auto isDenseC = [](int r, const sd::LongType* shp, const sd::LongType* str, char ord) -> bool {
      if (r <= 0 || ord != 'c') return false;
      sd::LongType expected = 1;
      for (int d = r - 1; d >= 0; --d) {
        if (shp[d] > 1) {
          if (str[d] != expected) return false;
          expected *= shp[d];
        }
      }
      return true;
    };
    auto isDenseF = [](int r, const sd::LongType* shp, const sd::LongType* str, char ord) -> bool {
      if (r <= 0 || ord != 'f') return false;
      sd::LongType expected = 1;
      for (int d = 0; d < r; ++d) {
        if (shp[d] > 1) {
          if (str[d] != expected) return false;
          expected *= shp[d];
        }
      }
      return true;
    };
    const char xOrd = shape::order(xShapeInfo);
    const char yOrd = shape::order(yShapeInfo);
    const char zOrd = shape::order(zShapeInfo);
    sameDense = lenMatch && (
        (isDenseC(xRank, xShapePtr, xStridePtr, xOrd) && isDenseC(yRank, yShapePtr, yStridePtr, yOrd) && isDenseC(zRank, zShapePtr, zStridePtr, zOrd)) ||
        (isDenseF(xRank, xShapePtr, xStridePtr, xOrd) && isDenseF(yRank, yShapePtr, yStridePtr, yOrd) && isDenseF(zRank, zShapePtr, zStridePtr, zOrd)));
    sameShapeAll = false;
    if (!sameDense && lenMatch) {
      if (xRank > 0 && xRank <= 8) {
        for (int d = 0; d < xRank; ++d) { sXShape[d] = xShapePtr[d]; sXStride[d] = xStridePtr[d]; }
      }
      if (yRank > 0 && yRank <= 8) {
        for (int d = 0; d < yRank; ++d) { sYShape[d] = yShapePtr[d]; sYStride[d] = yStridePtr[d]; }
      }
      if (zRank > 0 && zRank <= 8) {
        for (int d = 0; d < zRank; ++d) { sZShape[d] = zShapePtr[d]; sZStride[d] = zStridePtr[d]; }
      }
      if (xRank == yRank && xRank == zRank && xRank > 0 && xRank <= 8) {
        bool eq = true;
        for (int d = 0; d < xRank; ++d) {
          if (sXShape[d] != sYShape[d] || sXShape[d] != sZShape[d]) { eq = false; break; }
        }
        sameShapeAll = eq;
      }
    }
  }
  __syncthreads();

  const sd::LongType totalThreads = static_cast<sd::LongType>(gridDim.x) * blockDim.x;
  if (sameDense) {
    const uintptr_t xAddr = reinterpret_cast<uintptr_t>(x);
    const uintptr_t yAddr = reinterpret_cast<uintptr_t>(y);
    const uintptr_t zAddr = reinterpret_cast<uintptr_t>(z);
    if constexpr (sizeof(X) == 1 && sizeof(Z) == 1) {
      if (((xAddr | yAddr | zAddr) & 15u) == 0u && length >= 16) {
        const sd::LongType vecLen = length >> 4;
        const uint4* xVec = reinterpret_cast<const uint4*>(x);
        const uint4* yVec = reinterpret_cast<const uint4*>(y);
        uint4* zVec = reinterpret_cast<uint4*>(z);
        for (sd::LongType i = tid; i < vecLen; i += totalThreads) {
          const uint4 xRaw = __ldg(xVec + i);
          const uint4 yRaw = __ldg(yVec + i);
          const X* xv = reinterpret_cast<const X*>(&xRaw);
          const X* yv = reinterpret_cast<const X*>(&yRaw);
          uint4 zRaw;
          Z* zv = reinterpret_cast<Z*>(&zRaw);
          #pragma unroll
          for (int k = 0; k < 16; ++k) {
            zv[k] = OpType::op(xv[k], yv[k], extraParams);
          }
          zVec[i] = zRaw;
        }
        for (sd::LongType i = (vecLen << 4) + tid; i < length; i += totalThreads) {
          z[i] = OpType::op(x[i], y[i], extraParams);
        }
        return;
      }
    } else if constexpr (sizeof(X) == 4 && sizeof(Z) == 1) {
      if (((xAddr | yAddr) & 15u) == 0u && (zAddr & 3u) == 0u && length >= 4) {
        const sd::LongType vecLen = length >> 2;
        const uint4* xVec = reinterpret_cast<const uint4*>(x);
        const uint4* yVec = reinterpret_cast<const uint4*>(y);
        uint32_t* zVec = reinterpret_cast<uint32_t*>(z);
        for (sd::LongType i = tid; i < vecLen; i += totalThreads) {
          const uint4 xRaw = __ldg(xVec + i);
          const uint4 yRaw = __ldg(yVec + i);
          const X* xv = reinterpret_cast<const X*>(&xRaw);
          const X* yv = reinterpret_cast<const X*>(&yRaw);
          uint32_t zRaw;
          Z* zv = reinterpret_cast<Z*>(&zRaw);
          zv[0] = OpType::op(xv[0], yv[0], extraParams);
          zv[1] = OpType::op(xv[1], yv[1], extraParams);
          zv[2] = OpType::op(xv[2], yv[2], extraParams);
          zv[3] = OpType::op(xv[3], yv[3], extraParams);
          zVec[i] = zRaw;
        }
        for (sd::LongType i = (vecLen << 2) + tid; i < length; i += totalThreads) {
          z[i] = OpType::op(x[i], y[i], extraParams);
        }
        return;
      }
    } else if constexpr (sizeof(X) == 2 && sizeof(Z) == 1) {
      if (((xAddr | yAddr) & 15u) == 0u && (zAddr & 7u) == 0u && length >= 8) {
        const sd::LongType vecLen = length >> 3;
        const uint4* xVec = reinterpret_cast<const uint4*>(x);
        const uint4* yVec = reinterpret_cast<const uint4*>(y);
        uint2* zVec = reinterpret_cast<uint2*>(z);
        for (sd::LongType i = tid; i < vecLen; i += totalThreads) {
          const uint4 xRaw = __ldg(xVec + i);
          const uint4 yRaw = __ldg(yVec + i);
          const X* xv = reinterpret_cast<const X*>(&xRaw);
          const X* yv = reinterpret_cast<const X*>(&yRaw);
          uint2 zRaw;
          Z* zv = reinterpret_cast<Z*>(&zRaw);
          #pragma unroll
          for (int k = 0; k < 8; ++k) {
            zv[k] = OpType::op(xv[k], yv[k], extraParams);
          }
          zVec[i] = zRaw;
        }
        for (sd::LongType i = (vecLen << 3) + tid; i < length; i += totalThreads) {
          z[i] = OpType::op(x[i], y[i], extraParams);
        }
        return;
      }
    }
    for (sd::LongType i = tid; i < length; i += totalThreads) {
      z[i] = OpType::op(x[i], y[i], extraParams);
    }
    return;
  }

  if (sameShapeAll) {
    const int rk = xRank;
    if (length <= 0x7fffffffLL) {
      const uint32_t len32 = static_cast<uint32_t>(length);
      const uint32_t step32 = static_cast<uint32_t>(totalThreads);
      for (uint32_t i = static_cast<uint32_t>(tid); i < len32; i += step32) {
        uint32_t rem = i;
        sd::LongType xOff = 0, yOff = 0, zOff = 0;
        for (int d = rk - 1; d >= 0; --d) {
          const uint32_t dim = static_cast<uint32_t>(sXShape[d]);
          const uint32_t coord = (d > 0) ? (rem % dim) : rem;
          if (d > 0) rem /= dim;
          xOff += static_cast<sd::LongType>(coord) * sXStride[d];
          yOff += static_cast<sd::LongType>(coord) * sYStride[d];
          zOff += static_cast<sd::LongType>(coord) * sZStride[d];
        }
        z[zOff] = OpType::op(x[xOff], y[yOff], extraParams);
      }
    } else {
      for (sd::LongType i = tid; i < length; i += totalThreads) {
        sd::LongType rem = i;
        sd::LongType xOff = 0, yOff = 0, zOff = 0;
        for (int d = rk - 1; d >= 0; --d) {
          const sd::LongType dim = sXShape[d];
          const sd::LongType coord = (d > 0) ? (rem % dim) : rem;
          if (d > 0) rem /= dim;
          xOff += coord * sXStride[d];
          yOff += coord * sYStride[d];
          zOff += coord * sZStride[d];
        }
        z[zOff] = OpType::op(x[xOff], y[yOff], extraParams);
      }
    }
    return;
  }

  const sd::LongType* xSh = (xRank > 0 && xRank <= 8) ? sXShape : xShapePtr;
  const sd::LongType* xSt = (xRank > 0 && xRank <= 8) ? sXStride : xStridePtr;
  const sd::LongType* ySh = (yRank > 0 && yRank <= 8) ? sYShape : yShapePtr;
  const sd::LongType* ySt = (yRank > 0 && yRank <= 8) ? sYStride : yStridePtr;
  const sd::LongType* zSh = (zRank > 0 && zRank <= 8) ? sZShape : zShapePtr;
  const sd::LongType* zSt = (zRank > 0 && zRank <= 8) ? sZStride : zStridePtr;
  for (sd::LongType i = tid; i < length; i += totalThreads) {
    sd::LongType offsetX = 0, offsetY = 0, offsetZ = 0;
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
      for (int d = yRank - 1; d >= 0; --d) {
        const sd::LongType dim = ySh[d];
        const sd::LongType coord = (d > 0) ? (rem % dim) : rem;
        if (d > 0) rem /= dim;
        offsetY += coord * ySt[d];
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
    z[offsetZ] = OpType::op(x[offsetX], y[offsetY], extraParams);
  }
}

namespace functions {
namespace pairwise_transforms {

////////////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
template <typename OpType>
void SD_HOST PairWiseBoolTransform<X,Z>::intermediateShaped(
    dim3& launchDims,
    cudaStream_t* stream,
    void const* vx,
    sd::LongType const* xShapeInfo,
    void const* vy,
    sd::LongType const* yShapeInfo,
    void* vz,
    sd::LongType const* zShapeInfo,
    void* vextraParams) {

  pairwiseSimpleShaped<X, Z, OpType>
      <<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
          vx,
          xShapeInfo,
          vy,
          yShapeInfo,
          vz,
          zShapeInfo,
          vextraParams);

  sd::DebugHelper::checkErrorCode(
      stream,
      "PairWiseBoolTransform intermediateShaped(...) failed");
}

////////////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
void PairWiseBoolTransform<X,Z>::executeCudaShaped(
    dim3& launchDims,
    cudaStream_t* stream,
    int opNum,
    void const* vx,
    sd::LongType const* xShapeInfo,
    void const* vy,
    sd::LongType const* yShapeInfo,
    void* vz,
    sd::LongType const* zShapeInfo,
    void* vextraParams) {

  DISPATCH_BY_OPNUM_TT(
      intermediateShaped,
      PARAMS(launchDims, stream, vx, xShapeInfo, vy, yShapeInfo, vz, zShapeInfo, vextraParams),
      PAIRWISE_BOOL_OPS);
}

#ifdef SD_SPLIT_TYPE_INDEX
#if COUNT_NARG(SD_COMMON_TYPES) > SD_SPLIT_TYPE_INDEX
BUILD_DOUBLE_TEMPLATE( class PairWiseBoolTransform, , SD_SPLIT_TYPE_LIST, SD_BOOL_TYPES);
#endif
#else
BUILD_DOUBLE_TEMPLATE( class PairWiseBoolTransform, , SD_COMMON_TYPES, SD_BOOL_TYPES);
#endif

}  // namespace pairwise_transforms
}  // namespace functions

#endif  // PAIRWISE_BOOL_CU
