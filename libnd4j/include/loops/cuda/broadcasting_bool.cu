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
 * software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See
 * the License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
//  @author raver119@gmail.com
//
#include <cuda.h>
#include <cuda_runtime.h>
#include <helpers/StringUtils.h>
#include <loops/broadcasting_bool.h>
#include <loops/legacy_ops.h>
#include <system/env_functions.h>
#include <system/op_boilerplate.h>
#include <types/types.h>

    using namespace simdOps;

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z, typename OpClass>
static SD_KERNEL SD_INLINE void broadcastBoolSimple(
    void const* x,
    sd::LongType const* xShapeInfo,
    void const* y,
    sd::LongType const* yShapeInfo,
    void* z,
    sd::LongType const* zShapeInfo,
    void* extraParams,
    sd::LongType* dimension,
    sd::LongType dimensionLength,
    sd::LongType const* tadOnlyShapeInfo,
    sd::LongType const* tadOffsets,
    sd::LongType const* tadOnlyShapeInfoZ,
    sd::LongType const* tadOffsetsZ) {

  functions::broadcast::BroadcastBool<X, Z>::template transformCuda<OpClass>(
      x,
      xShapeInfo,
      y,
      yShapeInfo,
      z,
      zShapeInfo,
      extraParams,
      dimension,
      dimensionLength,
      tadOnlyShapeInfo,
      tadOffsets,
      tadOnlyShapeInfoZ,
      tadOffsetsZ);
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z, typename OpClass>
static SD_KERNEL SD_INLINE void broadcastBoolSimple(
    const void* x,
    const sd::LongType* xShapeInfo,
    const void* y,
    const sd::LongType* yShapeInfo,
    void* z,
    const sd::LongType* zShapeInfo,
    void* extraParams) {

  functions::broadcast::BroadcastBool<X, Z>::template transformCuda<OpClass>(
      x,
      xShapeInfo,
      y,
      yShapeInfo,
      z,
      zShapeInfo,
      extraParams);
}

namespace functions {
namespace broadcast {

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
template <typename OpClass>
SD_HOST void BroadcastBool<X, Z>::intermediateBroadcast(
    dim3 launchDims,
    cudaStream_t* stream,
    void const* x,
    sd::LongType const* xShapeInfo,
    void const* y,
    sd::LongType const* yShapeInfo,
    void* z,
    sd::LongType const* zShapeInfo,
    void* extraParams,
    sd::LongType* dimension,
    sd::LongType dimensionLength,
    sd::LongType const* tadOnlyShapeInfo,
    sd::LongType const* tadOffsets,
    sd::LongType const* tadOnlyShapeInfoZ,
    sd::LongType const* tadOffsetsZ) {

  broadcastBoolSimple<X, Z, OpClass>
      <<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
          x,
          xShapeInfo,
          y,
          yShapeInfo,
          z,
          zShapeInfo,
          extraParams,
          dimension,
          dimensionLength,
          tadOnlyShapeInfo,
          tadOffsets,
          tadOnlyShapeInfoZ,
          tadOffsetsZ);

  sd::DebugHelper::checkErrorCode(stream, "intermediateBroadcastBool(...) failed");
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
template <typename OpClass>
SD_HOST void BroadcastBool<X, Z>::intermediateBroadcast(
    dim3 launchDims,
    cudaStream_t* stream,
    const void* x,
    const sd::LongType* xShapeInfo,
    const void* y,
    const sd::LongType* yShapeInfo,
    void* z,
    const sd::LongType* zShapeInfo,
    void* extraParams) {

  broadcastBoolSimple<X, Z, OpClass>
      <<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
          x,
          xShapeInfo,
          y,
          yShapeInfo,
          z,
          zShapeInfo,
          extraParams);

  sd::DebugHelper::checkErrorCode(stream, "intermediateBroadcastBool(...) failed");
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
SD_HOST void BroadcastBool<X, Z>::execBroadcast(
    dim3 launchDims,
    cudaStream_t* stream,
    int opNum,
    void const* x,
    sd::LongType const* xShapeInfo,
    void const* y,
    sd::LongType const* yShapeInfo,
    void* z,
    sd::LongType const* zShapeInfo,
    void* extraParams,
    sd::LongType* dimension,
    sd::LongType dimensionLength,
    sd::LongType const* tadOnlyShapeInfo,
    sd::LongType const* tadOffsets,
    sd::LongType const* tadOnlyShapeInfoZ,
    sd::LongType const* tadOffsetsZ) {

  DISPATCH_BY_OPNUM_TT(
      intermediateBroadcast,
      PARAMS(launchDims, stream, x, xShapeInfo, y, yShapeInfo, z, zShapeInfo, extraParams,
             dimension, dimensionLength, tadOnlyShapeInfo, tadOffsets,
             tadOnlyShapeInfoZ, tadOffsetsZ),
      OPS_A(BROADCAST_BOOL_OPS));

  sd::DebugHelper::checkErrorCode(stream, "execBroadcast(...) failed");
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
SD_HOST void BroadcastBool<X, Z>::execBroadcast(
    dim3 launchDims,
    cudaStream_t* stream,
    const int opNum,
    const void* x,
    const sd::LongType* xShapeInfo,
    const void* y,
    const sd::LongType* yShapeInfo,
    void* z,
    const sd::LongType* zShapeInfo,
    void* extraParams) {

  DISPATCH_BY_OPNUM_TT(
      intermediateBroadcast,
      PARAMS(launchDims, stream, x, xShapeInfo, y, yShapeInfo, z, zShapeInfo, extraParams),
      OPS_A(BROADCAST_BOOL_OPS));

  DEBUG_KERNEL(stream, opNum);
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
template <typename OpType>
SD_DEVICE void BroadcastBool<X, Z>::transformCuda(
    void const* vx,
    sd::LongType const* xShapeInfo,
    void const* vy,
    sd::LongType const* yShapeInfo,
    void* vz,
    sd::LongType const* zShapeInfo,
    void* vextraParams,
    sd::LongType* dimension,
    sd::LongType dimensionLength,
    sd::LongType const* tadOnlyShapeInfo,
    sd::LongType const* tadOffsets,
    sd::LongType const* tadOnlyShapeInfoZ,
    sd::LongType const* tadOffsetsZ) {

  if (tadOnlyShapeInfoZ == nullptr) {
    tadOnlyShapeInfoZ = tadOnlyShapeInfo;
    tadOffsetsZ       = tadOffsets;
  }

  auto x          = reinterpret_cast<const X*>(vx);
  auto y          = reinterpret_cast<const X*>(vy);
  auto z          = reinterpret_cast<Z*>(vz);
  auto extraParams= reinterpret_cast<X*>(vextraParams);

  __shared__ sd::LongType tadLength;
  __shared__ sd::LongType numTads;

  __shared__ sd::LongType xRank;
  __shared__ const sd::LongType* xShapePtr;
  __shared__ const sd::LongType* xStridePtr;

  __shared__ sd::LongType yRank;
  __shared__ const sd::LongType* yShapePtr;
  __shared__ const sd::LongType* yStridePtr;

  __shared__ sd::LongType zRank;
  __shared__ const sd::LongType* zShapePtr;
  __shared__ const sd::LongType* zStridePtr;
  __shared__ bool allDense;
  __shared__ sd::LongType sXShape[8];
  __shared__ sd::LongType sXStride[8];
  __shared__ sd::LongType sYShape[8];
  __shared__ sd::LongType sYStride[8];
  __shared__ sd::LongType sZShape[8];
  __shared__ sd::LongType sZStride[8];

  if (threadIdx.x == 0) {
    tadLength = shape::length(tadOnlyShapeInfo);
    numTads   = shape::length(xShapeInfo) / tadLength;

    xRank     = shape::rank(tadOnlyShapeInfo);
    xShapePtr = shape::shapeOf(tadOnlyShapeInfo);
    xStridePtr= shape::stride(tadOnlyShapeInfo);

    yRank     = shape::rank(yShapeInfo);
    yShapePtr = shape::shapeOf(yShapeInfo);
    yStridePtr= shape::stride(yShapeInfo);

    zRank     = shape::rank(tadOnlyShapeInfoZ);
    zShapePtr = shape::shapeOf(tadOnlyShapeInfoZ);
    zStridePtr= shape::stride(tadOnlyShapeInfoZ);

    auto isDenseC = [](sd::LongType r, const sd::LongType* shp, const sd::LongType* str, char ord) -> bool {
      if (r <= 0 || ord != 'c') return false;
      sd::LongType expected = 1;
      for (sd::LongType d = r - 1; d >= 0; --d) {
        if (shp[d] > 1) {
          if (str[d] != expected) return false;
          expected *= shp[d];
        }
      }
      return true;
    };
    auto isDenseF = [](sd::LongType r, const sd::LongType* shp, const sd::LongType* str, char ord) -> bool {
      if (r <= 0 || ord != 'f') return false;
      sd::LongType expected = 1;
      for (sd::LongType d = 0; d < r; ++d) {
        if (shp[d] > 1) {
          if (str[d] != expected) return false;
          expected *= shp[d];
        }
      }
      return true;
    };
    const bool lenOk = (tadLength > 0) && (shape::length(yShapeInfo) == tadLength) && (shape::length(tadOnlyShapeInfoZ) == tadLength);
    const char xOrd = shape::order(tadOnlyShapeInfo);
    const char yOrd = shape::order(yShapeInfo);
    const char zOrd = shape::order(tadOnlyShapeInfoZ);
    allDense = lenOk && (
        (isDenseC(xRank, xShapePtr, xStridePtr, xOrd) && isDenseC(yRank, yShapePtr, yStridePtr, yOrd) && isDenseC(zRank, zShapePtr, zStridePtr, zOrd)) ||
        (isDenseF(xRank, xShapePtr, xStridePtr, xOrd) && isDenseF(yRank, yShapePtr, yStridePtr, yOrd) && isDenseF(zRank, zShapePtr, zStridePtr, zOrd)));
    if (!allDense) {
      if (xRank > 0 && xRank <= 8) { for (sd::LongType d = 0; d < xRank; ++d) { sXShape[d] = xShapePtr[d]; sXStride[d] = xStridePtr[d]; } }
      if (yRank > 0 && yRank <= 8) { for (sd::LongType d = 0; d < yRank; ++d) { sYShape[d] = yShapePtr[d]; sYStride[d] = yStridePtr[d]; } }
      if (zRank > 0 && zRank <= 8) { for (sd::LongType d = 0; d < zRank; ++d) { sZShape[d] = zShapePtr[d]; sZStride[d] = zStridePtr[d]; } }
    }
  }
  __syncthreads();

  if (allDense) {
    if (tadLength < 128) {
      const sd::LongType totalElems = numTads * tadLength;
      const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
      const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;
      if (totalElems <= 0x7fffffffLL) {
        const uint32_t total32 = static_cast<uint32_t>(totalElems);
        const uint32_t step32 = static_cast<uint32_t>(step);
        const uint32_t tlen32 = static_cast<uint32_t>(tadLength);
        for (uint32_t idx = static_cast<uint32_t>(tid); idx < total32; idx += step32) {
          const uint32_t r = idx / tlen32;
          const uint32_t i = idx - r * tlen32;
          z[tadOffsetsZ[r] + i] = OpType::op(x[tadOffsets[r] + i], y[i], extraParams);
        }
      } else {
        for (sd::LongType idx = tid; idx < totalElems; idx += step) {
          const sd::LongType r = idx / tadLength;
          const sd::LongType i = idx - r * tadLength;
          z[tadOffsetsZ[r] + i] = OpType::op(x[tadOffsets[r] + i], y[i], extraParams);
        }
      }
      return;
    }
    for (sd::LongType r = blockIdx.x; r < numTads; r += gridDim.x) {
      auto rX = x + tadOffsets[r];
      auto rZ = z + tadOffsetsZ[r];
      for (sd::LongType i = threadIdx.x; i < tadLength; i += blockDim.x) {
        rZ[i] = OpType::op(rX[i], y[i], extraParams);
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
  for (sd::LongType r = blockIdx.x; r < numTads; r += gridDim.x) {
    auto rX = x + tadOffsets[r];
    auto rZ = z + tadOffsetsZ[r];

    for (sd::LongType i = threadIdx.x; i < tadLength; i += blockDim.x) {
      sd::LongType xOffset = 0, yOffset = 0, zOffset = 0;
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
        for (sd::LongType d = yRank - 1; d >= 0; --d) {
          const sd::LongType dim = ySh[d];
          const sd::LongType coord = (d > 0) ? (rem % dim) : rem;
          if (d > 0) rem /= dim;
          yOffset += coord * ySt[d];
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

      rZ[zOffset] = OpType::op(rX[xOffset], y[yOffset], extraParams);
    }
  }
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
template <typename OpType>
SD_DEVICE void BroadcastBool<X, Z>::transformCuda(
    const void* vx,
    const sd::LongType* xShapeInfo,
    const void* vy,
    const sd::LongType* yShapeInfo,
    void* vz,
    const sd::LongType* zShapeInfo,
    void* vextraParams) {

  const auto x = reinterpret_cast<const X*>(vx);
  const auto y = reinterpret_cast<const X*>(vy);
  auto z       = reinterpret_cast<Z*>(vz);
  auto extraParams = reinterpret_cast<X*>(vextraParams);

  __shared__ sd::LongType zLen;
  __shared__ int xRank, yRank, zRank;
  __shared__ bool xzSameOffsets, yzSameOffsets;
  __shared__ bool zDenseC;
  __shared__ bool fast2d;
  __shared__ sd::LongType fast2dCols;
  __shared__ sd::LongType fast2dXRowSt;
  __shared__ sd::LongType fast2dXColSt;
  __shared__ sd::LongType fast2dYRowSt;
  __shared__ sd::LongType fast2dYColSt;

  // We'll store stride data for each shape in shared mem
  __shared__ const sd::LongType* xStridePtr;
  __shared__ const sd::LongType* yStridePtr;
  __shared__ const sd::LongType* zStridePtr;

  __shared__ const sd::LongType* xShapePtr;
  __shared__ const sd::LongType* yShapePtr;
  __shared__ const sd::LongType* zShapePtr;
  __shared__ sd::LongType sZShape[8];
  __shared__ sd::LongType sXStride[8];
  __shared__ sd::LongType sYStride[8];
  __shared__ sd::LongType sZStride[8];

  if (threadIdx.x == 0) {
    zLen           = shape::length(zShapeInfo);

    xRank          = shape::rank(xShapeInfo);
    yRank          = shape::rank(yShapeInfo);
    zRank          = shape::rank(zShapeInfo);

    xShapePtr      = shape::shapeOf(xShapeInfo);
    yShapePtr      = shape::shapeOf(yShapeInfo);
    zShapePtr      = shape::shapeOf(zShapeInfo);

    xStridePtr     = shape::stride(xShapeInfo);
    yStridePtr     = shape::stride(yShapeInfo);
    zStridePtr     = shape::stride(zShapeInfo);

    xzSameOffsets  = shape::haveSameShapeAndStrides(xShapeInfo, zShapeInfo);
    yzSameOffsets  = shape::haveSameShapeAndStrides(yShapeInfo, zShapeInfo);

    zDenseC = (zRank > 0 && shape::order(zShapeInfo) == 'c');
    if (zDenseC) {
      sd::LongType expected = 1;
      for (int d = zRank - 1; d >= 0; --d) {
        if (zShapePtr[d] > 1) {
          if (zStridePtr[d] != expected) { zDenseC = false; break; }
          expected *= zShapePtr[d];
        }
      }
    }

    fast2d = false;
    fast2dCols = 1;
    fast2dXRowSt = 0; fast2dXColSt = 0;
    fast2dYRowSt = 0; fast2dYColSt = 0;

    if (zRank > 0 && zRank <= 8 && xRank == zRank && yRank == zRank) {
      for (int d = 0; d < zRank; ++d) {
        sZShape[d]  = zShapePtr[d];
        sXStride[d] = xStridePtr[d];
        sYStride[d] = yStridePtr[d];
        sZStride[d] = zStridePtr[d];
      }
      if (zDenseC && zLen > 0) {
        sd::LongType cSh[8], cXSt[8], cYSt[8];
        int n = 0;
        for (int d = 0; d < zRank; ++d) {
          if (sZShape[d] > 1) {
            cSh[n] = sZShape[d];
            cXSt[n] = xzSameOffsets ? sZStride[d] : sXStride[d];
            cYSt[n] = yzSameOffsets ? sZStride[d] : sYStride[d];
            ++n;
          }
        }
        int m = 0;
        for (int i = 0; i < n; ++i) {
          if (m > 0 &&
              cXSt[m - 1] == cXSt[i] * cSh[i] &&
              cYSt[m - 1] == cYSt[i] * cSh[i]) {
            cSh[m - 1] *= cSh[i];
            cXSt[m - 1] = cXSt[i];
            cYSt[m - 1] = cYSt[i];
          } else {
            cSh[m] = cSh[i];
            cXSt[m] = cXSt[i];
            cYSt[m] = cYSt[i];
            ++m;
          }
        }
        if (m == 1) {
          fast2d = true;
          fast2dCols = cSh[0];
          fast2dXRowSt = 0; fast2dXColSt = cXSt[0];
          fast2dYRowSt = 0; fast2dYColSt = cYSt[0];
        } else if (m == 2) {
          fast2d = true;
          fast2dCols = cSh[1];
          fast2dXRowSt = cXSt[0]; fast2dXColSt = cXSt[1];
          fast2dYRowSt = cYSt[0]; fast2dYColSt = cYSt[1];
        }
      }
    }
  }
  __syncthreads();

  const sd::LongType tid          = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType totalThreads = static_cast<sd::LongType>(blockDim.x) * gridDim.x;

  if (fast2d) {
    const sd::LongType cols = fast2dCols;
    const sd::LongType xRowSt = fast2dXRowSt;
    const sd::LongType xColSt = fast2dXColSt;
    const sd::LongType yRowSt = fast2dYRowSt;
    const sd::LongType yColSt = fast2dYColSt;
    if (xRowSt == 0 && yRowSt == 0) {
      for (sd::LongType i = tid; i < zLen; i += totalThreads) {
        z[i] = OpType::op(x[i * xColSt], y[i * yColSt], extraParams);
      }
      return;
    }
    if (zLen <= 0x7fffffffLL) {
      const uint32_t len32 = static_cast<uint32_t>(zLen);
      const uint32_t step32 = static_cast<uint32_t>(totalThreads);
      const uint32_t cols32 = static_cast<uint32_t>(cols);
      for (uint32_t i = static_cast<uint32_t>(tid); i < len32; i += step32) {
        const uint32_t row = i / cols32;
        const uint32_t col = i - row * cols32;
        const sd::LongType xOff = static_cast<sd::LongType>(row) * xRowSt + static_cast<sd::LongType>(col) * xColSt;
        const sd::LongType yOff = static_cast<sd::LongType>(row) * yRowSt + static_cast<sd::LongType>(col) * yColSt;
        z[i] = OpType::op(x[xOff], y[yOff], extraParams);
      }
    } else {
      for (sd::LongType i = tid; i < zLen; i += totalThreads) {
        const sd::LongType row = i / cols;
        const sd::LongType col = i - row * cols;
        z[i] = OpType::op(x[row * xRowSt + col * xColSt], y[row * yRowSt + col * yColSt], extraParams);
      }
    }
    return;
  }

  const bool cachedAll = (zRank > 0 && zRank <= 8 && xRank == zRank && yRank == zRank);
  const sd::LongType* zSh = cachedAll ? sZShape  : zShapePtr;
  const sd::LongType* xSt = cachedAll ? sXStride : xStridePtr;
  const sd::LongType* ySt = cachedAll ? sYStride : yStridePtr;
  const sd::LongType* zSt = cachedAll ? sZStride : zStridePtr;

  if (cachedAll && zLen <= 0x7fffffffLL) {
    const uint32_t len32 = static_cast<uint32_t>(zLen);
    const uint32_t step32 = static_cast<uint32_t>(totalThreads);
    for (uint32_t i = static_cast<uint32_t>(tid); i < len32; i += step32) {
      uint32_t rem = i;
      sd::LongType zOffset = zDenseC ? static_cast<sd::LongType>(i) : 0;
      sd::LongType xOffset = 0;
      sd::LongType yOffset = 0;
      for (int d = zRank - 1; d >= 0; --d) {
        const uint32_t dim = static_cast<uint32_t>(zSh[d]);
        const uint32_t coord = (d > 0) ? (rem % dim) : rem;
        if (d > 0) rem /= dim;
        if (!zDenseC) zOffset += static_cast<sd::LongType>(coord) * zSt[d];
        if (!xzSameOffsets) xOffset += static_cast<sd::LongType>(coord) * xSt[d];
        if (!yzSameOffsets) yOffset += static_cast<sd::LongType>(coord) * ySt[d];
      }
      if (xzSameOffsets) xOffset = zOffset;
      if (yzSameOffsets) yOffset = zOffset;
      z[zOffset] = OpType::op(x[xOffset], y[yOffset], extraParams);
    }
    return;
  }

  for (sd::LongType i2 = tid; i2 < zLen; i2 += totalThreads) {
    sd::LongType rem = i2;
    sd::LongType zOffset = zDenseC ? i2 : 0;
    sd::LongType xOffset = 0;
    sd::LongType yOffset = 0;
    for (int d = zRank - 1; d >= 0; --d) {
      const sd::LongType dim = zSh[d];
      const sd::LongType coord = (d > 0) ? (rem % dim) : rem;
      if (d > 0) rem /= dim;
      if (!zDenseC) zOffset += coord * zSt[d];
      if (!xzSameOffsets && d < xRank) xOffset += coord * xSt[d];
      if (!yzSameOffsets && d < yRank) yOffset += coord * ySt[d];
    }
    if (xzSameOffsets) xOffset = zOffset;
    if (yzSameOffsets) yOffset = zOffset;
    z[zOffset] = OpType::op(x[xOffset], y[yOffset], extraParams);
  }
}

// build the class
#ifdef SD_SPLIT_TYPE_INDEX
#if COUNT_NARG(SD_COMMON_TYPES) > SD_SPLIT_TYPE_INDEX
BUILD_DOUBLE_TEMPLATE( class BroadcastBool, , SD_SPLIT_TYPE_LIST, SD_BOOL_TYPES);
#endif
#else
BUILD_DOUBLE_TEMPLATE( class BroadcastBool, , SD_COMMON_TYPES, SD_BOOL_TYPES);
#endif

}  // namespace broadcast
}  // namespace functions
