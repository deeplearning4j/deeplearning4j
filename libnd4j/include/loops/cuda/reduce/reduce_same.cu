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
//  @author raver119@gmail.com
//  @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <execution/LaunchContext.h>
#include <algorithm>
#include <string>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/DebugHelper.h>
#include <helpers/StringUtils.h>
#include <system/env_functions.h>
#include <loops/legacy_ops.h>
#include <loops/reduce_same.h>
#include <loops/scalar.h>
#include <system/op_boilerplate.h>
#include <types/types.h>

using namespace simdOps;

// Scalar-reduce scratch layout (execution/cuda/ContextBuffers.cu:222-223: an 8 MiB reduction buffer, zeroed at :293). Bytes [0, kReduceStagingBytes)
// stage one OpType::InterType partial per block; the last-block-done ticket is the unsigned word at index kReduceTicketIndex, i.e. byte
// kReduceStagingBytes. intermediateScalar refuses a launch whose partials would reach the ticket.
constexpr sd::LongType kReduceTicketIndex = 16384;
constexpr sd::LongType kReduceStagingBytes = kReduceTicketIndex * static_cast<sd::LongType>(sizeof(unsigned int));  // 65536

////////////////////////////////////////////////////////////////////////
// Stores an empty reduction's starting value, passed BY VALUE, on the launch stream. Replaces a
// host-to-device copy from a stack variable: during CUDA graph capture that copy recorded the
// (dead) stack address into the graph, and a pageable H2D adds a host staging step per call.
template <typename T>
SD_KERNEL static void reduceSameStoreStartingValue(T* dst, T value) {
  *dst = value;
}

////////////////////////////////////////////////////////////////////////
template <typename X, typename OpType>
SD_KERNEL __launch_bounds__(256, 4) void simpleReduceSameSmallTad(
    const void* vx,
    const sd::LongType* outerXTadShapeInfo,
    sd::LongType tadLen,
    sd::LongType innerStride,
    void* vextraParams,
    void* vz,
    const sd::LongType* zShapeInfo) {
  using Y = typename OpType::InterType;
  auto x = reinterpret_cast<const X*>(vx);
  auto z = reinterpret_cast<X*>(vz);
  auto extraParams = reinterpret_cast<X*>(vextraParams);

  __shared__ sd::LongType sNumTads;
  __shared__ sd::LongType sOuterRank;
  __shared__ const sd::LongType* sOuterShape;
  __shared__ const sd::LongType* sOuterStride;
  __shared__ sd::LongType sZRank;
  __shared__ const sd::LongType* sZShape;
  __shared__ const sd::LongType* sZStride;
  __shared__ sd::LongType sOuterShapeCache[8];
  __shared__ sd::LongType sOuterStrideCache[8];
  __shared__ sd::LongType sZShapeCache[8];
  __shared__ sd::LongType sZStrideCache[8];
  __shared__ bool sSameOffsets;
  __shared__ bool sOuterLinear;
  __shared__ bool sZLinear;
  __shared__ bool sOuter2dFast;
  __shared__ sd::LongType sOuterLinStride;
  __shared__ sd::LongType sZLinStride;
  __shared__ sd::LongType sOuter2dCols;
  __shared__ sd::LongType sOuter2dRowStride;
  __shared__ sd::LongType sOuter2dColStride;

  if (threadIdx.x == 0) {
    sOuterRank = shape::rank(outerXTadShapeInfo);
    sOuterShape = shape::shapeOf(outerXTadShapeInfo);
    sOuterStride = shape::stride(outerXTadShapeInfo);
    sZRank = shape::rank(zShapeInfo);
    sZShape = shape::shapeOf(zShapeInfo);
    sZStride = shape::stride(zShapeInfo);
    sNumTads = shape::length(outerXTadShapeInfo);
    sSameOffsets = shape::haveSameShapeAndStrides(zShapeInfo, outerXTadShapeInfo);

    if (sOuterRank <= 8) {
      for (sd::LongType d = 0; d < sOuterRank; ++d) {
        sOuterShapeCache[d] = sOuterShape[d];
        sOuterStrideCache[d] = sOuterStride[d];
      }
    }
    if (sZRank <= 8) {
      for (sd::LongType d = 0; d < sZRank; ++d) {
        sZShapeCache[d] = sZShape[d];
        sZStrideCache[d] = sZStride[d];
      }
    }

    auto checkLinear = [](sd::LongType rank, const sd::LongType* sh, const sd::LongType* st, sd::LongType& outSt) -> bool {
      if (rank <= 0) { outSt = 0; return true; }
      if (rank == 1) { outSt = st[0]; return true; }
      const sd::LongType base = st[rank - 1];
      sd::LongType expected = base;
      for (sd::LongType d = rank - 2; d >= 0; --d) {
        expected *= sh[d + 1];
        if (sh[d] > 1 && st[d] != expected) return false;
      }
      outSt = base;
      return true;
    };
    sOuterLinear = checkLinear(sOuterRank, sOuterShape, sOuterStride, sOuterLinStride);
    sZLinear = sSameOffsets ? sOuterLinear : checkLinear(sZRank, sZShape, sZStride, sZLinStride);

    sOuter2dFast = false;
    sOuter2dCols = 1;
    sOuter2dRowStride = 0;
    sOuter2dColStride = 1;
    if (!sOuterLinear && sOuterRank >= 2) {
      int nonUnit = 0;
      sd::LongType d0 = -1, d1 = -1;
      for (sd::LongType d = 0; d < sOuterRank; ++d) {
        if (sOuterShape[d] > 1) {
          if (nonUnit == 0) d0 = d;
          else if (nonUnit == 1) d1 = d;
          ++nonUnit;
        }
      }
      if (nonUnit == 2) {
        sOuter2dFast = true;
        sOuter2dCols = sOuterShape[d1];
        sOuter2dRowStride = sOuterStride[d0];
        sOuter2dColStride = sOuterStride[d1];
      }
    }
  }
  __syncthreads();

  const sd::LongType numTads = sNumTads;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;
  const bool outerLinear = sOuterLinear;
  const bool zLinear = sZLinear;
  const bool sameOffsets = sSameOffsets;
  const bool outer2dFast = sOuter2dFast;
  const sd::LongType outerLinStride = sOuterLinStride;
  const sd::LongType zLinStride = sZLinStride;
  const sd::LongType cols2d = sOuter2dCols;
  const sd::LongType rowSt2d = sOuter2dRowStride;
  const sd::LongType colSt2d = sOuter2dColStride;
  const sd::LongType outerRank = sOuterRank;
  const sd::LongType zRank = sZRank;
  const sd::LongType* outerSh = (outerRank <= 8) ? sOuterShapeCache : sOuterShape;
  const sd::LongType* outerSt = (outerRank <= 8) ? sOuterStrideCache : sOuterStride;
  const sd::LongType* zSh = (zRank <= 8) ? sZShapeCache : sZShape;
  const sd::LongType* zSt = (zRank <= 8) ? sZStrideCache : sZStride;

  for (sd::LongType r = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
       r < numTads; r += step) {
    sd::LongType outerOffset;
    if (outerLinear) {
      outerOffset = r * outerLinStride;
    } else if (outer2dFast) {
      const sd::LongType row = r / cols2d;
      const sd::LongType col = r - row * cols2d;
      outerOffset = row * rowSt2d + col * colSt2d;
    } else {
      sd::LongType rem = r;
      outerOffset = 0;
      for (sd::LongType d = outerRank - 1; d >= 0; --d) {
        const sd::LongType dim = outerSh[d];
        const sd::LongType coord = (d > 0) ? (rem % dim) : rem;
        if (d > 0) rem /= dim;
        outerOffset += coord * outerSt[d];
      }
    }

    sd::LongType zOffset;
    if (sameOffsets) {
      zOffset = outerOffset;
    } else if (zLinear) {
      zOffset = r * zLinStride;
    } else {
      sd::LongType rem = r;
      zOffset = 0;
      for (sd::LongType d = zRank - 1; d >= 0; --d) {
        const sd::LongType dim = zSh[d];
        const sd::LongType coord = (d > 0) ? (rem % dim) : rem;
        if (d > 0) rem /= dim;
        zOffset += coord * zSt[d];
      }
    }

    const X* xTad = x + outerOffset;
    Y acc = OpType::startingValueInter(xTad);
    for (sd::LongType i = 0; i < tadLen; ++i) {
      acc = OpType::updateInter(
          acc,
          simdOps::reduceOpInterAt<OpType>(xTad[i * innerStride], i, extraParams),
          extraParams);
    }
    z[zOffset] = OpType::postProcessInter(acc, tadLen, extraParams);
  }
}

////////////////////////////////////////////////////////////////////////
template <typename X, typename OpType>
SD_KERNEL SD_INLINE void simpleReduce(
    const void* x,
    const sd::LongType* outerXTadShapeInfo,
    const sd::LongType* innerXTadShapeInfo,
    void* extraParams,
    void* vreductionBuffer,
    void* z,
    const sd::LongType* zShapeInfo) {

  functions::reduce::ReduceSameFunction<X>::template transformCuda<OpType>(
      x,
      outerXTadShapeInfo,
      innerXTadShapeInfo,
      extraParams,
      vreductionBuffer,
      z,
      zShapeInfo);
}

////////////////////////////////////////////////////////////////////////
template <typename X, typename OpType>
SD_KERNEL SD_INLINE void simpleScalar(
    const void* x,
    const sd::LongType* xShapeInfo,
    void* extraParams,
    void* z,
    const sd::LongType* zShapeInfo,
    sd::LongType* dimension,
    sd::LongType dimensionLength,
    void* reductionBuffer,
    const sd::LongType* tadOnlyShapeInfo) {

  functions::reduce::ReduceSameFunction<X>::template execScalarCuda<OpType>(
      x, xShapeInfo, extraParams, z, zShapeInfo, reductionBuffer, tadOnlyShapeInfo);
}

namespace functions {
namespace reduce {

template <typename X>
template <typename OpType>
SD_DEVICE SD_INLINE  void ReduceSameFunction<X>::aggregatePartials(
    void* vsPartials,
    sd::LongType tid,
    sd::LongType numItems,
    void* vextraParams) {

  // Partials are OpType::InterType (float for X=HALF/BF16): HALF-typed Sum/Prod
  // accumulation saturates the fp16 mantissa and overflows at 65504.
  using Y = typename OpType::InterType;
  auto sPartials   = reinterpret_cast<Y*>(vsPartials);
  auto extraParams = reinterpret_cast<X*>(vextraParams);

  sd::LongType floorPow2 = numItems;
  if (floorPow2 & (floorPow2 - 1)) {
    while (floorPow2 & (floorPow2 - 1)) {
      floorPow2 &= floorPow2 - 1;
    }
    // Only threads holding items fold: threads at or beyond numItems would
    // otherwise write slots other threads are still reading (WAR race).
    if (tid >= floorPow2 && tid < numItems) {
      sPartials[tid - floorPow2] =
          OpType::updateInter(sPartials[tid - floorPow2], sPartials[tid], extraParams);
    }
    __syncthreads();
  }

  for (sd::LongType activeThreads = (floorPow2 >> 1); activeThreads; activeThreads >>= 1) {
    if (tid < activeThreads && (tid + activeThreads) < numItems) {
      sPartials[tid] =
          OpType::updateInter(sPartials[tid], sPartials[tid + activeThreads], extraParams);
    }
    __syncthreads();
  }
}

// Checks whether C-order linear indexing `i * outStride` reproduces COORDS2INDEX(INDEX2COORDS(i))
// bit-for-bit without consulting deprecated ews(). Handles rank 0/1, contiguous arrays, and strided views.
SD_DEVICE SD_INLINE bool reduceSameLinearStride_(sd::LongType rank, const sd::LongType* shape,
                                                 const sd::LongType* stride, sd::LongType& outStride) {
  if (rank <= 0) {
    outStride = 0;
    return true;
  }
  if (rank == 1) {
    outStride = stride[0];
    return true;
  }
  const sd::LongType base = stride[rank - 1];
  sd::LongType expected = base;
  for (sd::LongType d = rank - 2; d >= 0; --d) {
    expected *= shape[d + 1];
    if (shape[d] > 1 && stride[d] != expected) return false;
  }
  outStride = base;
  return true;
}

////////////////////////////////////////////////////////////////////////
template <typename X>
template <typename OpType>
SD_DEVICE SD_INLINE  void ReduceSameFunction<X>::transformCuda(
    const void* vx,
    const sd::LongType* outerXTadShapeInfo,
    const sd::LongType* innerXTadShapeInfo,
    void* vextraParams,
    void* vreductionBuffer,
    void* vz,
    const sd::LongType* zShapeInfo) {

  auto x           = reinterpret_cast<const X*>(vx);
  auto z           = reinterpret_cast<X*>(vz);
  auto extraParams = reinterpret_cast<X*>(vextraParams);

  // Accumulate in InterType (see aggregatePartials) — output narrows at postProcessInter.
  using Y = typename OpType::InterType;
  __shared__ Y sPartials[SD_CUDA_BLOCK_SIZE];
  __shared__ sd::LongType tadLen;
  __shared__ sd::LongType numTads;
  __shared__ bool sameOffsets;
  __shared__ bool outerLinear;
  __shared__ bool innerLinear;
  __shared__ bool zLinear;
  __shared__ sd::LongType outerLinearStride;
  __shared__ sd::LongType innerLinearStride;
  __shared__ sd::LongType zLinearStride;
  __shared__ sd::LongType sOuterOffset;
  __shared__ sd::LongType sZOffset;

  // Cache shape info for outer/inner and z if needed
  __shared__ sd::LongType outerRank;
  __shared__ sd::LongType innerRank;
  __shared__ sd::LongType zRank;

  __shared__ const sd::LongType* outerShapePtr;
  __shared__ const sd::LongType* outerStridePtr;

  __shared__ const sd::LongType* innerShapePtr;
  __shared__ const sd::LongType* innerStridePtr;

  __shared__ const sd::LongType* zShapePtr;
  __shared__ const sd::LongType* zStridePtr;

  if (threadIdx.x == 0) {
    outerRank      = shape::rank(outerXTadShapeInfo);
    outerShapePtr  = shape::shapeOf(outerXTadShapeInfo);
    outerStridePtr = shape::stride(outerXTadShapeInfo);

    innerRank      = shape::rank(innerXTadShapeInfo);
    innerShapePtr  = shape::shapeOf(innerXTadShapeInfo);
    innerStridePtr = shape::stride(innerXTadShapeInfo);

    zRank          = shape::rank(zShapeInfo);
    zShapePtr      = shape::shapeOf(zShapeInfo);
    zStridePtr     = shape::stride(zShapeInfo);

    sameOffsets    = shape::haveSameShapeAndStrides(zShapeInfo, outerXTadShapeInfo);
    tadLen         = shape::length(innerXTadShapeInfo);
    numTads        = shape::length(outerXTadShapeInfo);

    outerLinear    = reduceSameLinearStride_(outerRank, outerShapePtr, outerStridePtr, outerLinearStride);
    innerLinear    = reduceSameLinearStride_(innerRank, innerShapePtr, innerStridePtr, innerLinearStride);
    zLinear        = sameOffsets ? outerLinear : reduceSameLinearStride_(zRank, zShapePtr, zStridePtr, zLinearStride);
  }
  __syncthreads();

  for (sd::LongType r = blockIdx.x; r < numTads; r += gridDim.x) {
    sd::LongType outerOffset;
    sd::LongType zOffset;
    if (outerLinear && (sameOffsets || zLinear)) {
      outerOffset = r * outerLinearStride;
      zOffset = sameOffsets ? outerOffset : (r * zLinearStride);
    } else {
      if (threadIdx.x == 0) {
        sd::LongType coords[SD_MAX_RANK];
        if (outerLinear) {
          sOuterOffset = r * outerLinearStride;
        } else {
          INDEX2COORDS(r, outerRank, outerShapePtr, coords);
          COORDS2INDEX(outerRank, outerStridePtr, coords, sOuterOffset);
        }
        if (sameOffsets) {
          sZOffset = sOuterOffset;
        } else if (zLinear) {
          sZOffset = r * zLinearStride;
        } else {
          INDEX2COORDS(r, zRank, zShapePtr, coords);
          COORDS2INDEX(zRank, zStridePtr, coords, sZOffset);
        }
      }
      __syncthreads();
      outerOffset = sOuterOffset;
      zOffset = sZOffset;
    }

    const X* xTad = x + outerOffset;
    Y acc = OpType::startingValueInter(xTad);

    if (innerLinear) {
      const sd::LongType stride = innerLinearStride;
      for (sd::LongType i = threadIdx.x; i < tadLen; i += blockDim.x) {
        acc = OpType::updateInter(
            acc,
            simdOps::reduceOpInterAt<OpType>(xTad[i * stride], i, extraParams),
            extraParams);
      }
    } else {
      sd::LongType iCoords[SD_MAX_RANK];
      for (sd::LongType i = threadIdx.x; i < tadLen; i += blockDim.x) {
        sd::LongType xOffset;
        INDEX2COORDS(i, innerRank, innerShapePtr, iCoords);
        COORDS2INDEX(innerRank, innerStridePtr, iCoords, xOffset);

        acc = OpType::updateInter(
            acc,
            simdOps::reduceOpInterAt<OpType>(xTad[xOffset], i, extraParams),
            extraParams);
      }
    }
    sPartials[threadIdx.x] = acc;
    __syncthreads();

    aggregatePartials<OpType>(
        sPartials,
        threadIdx.x,
        sd::math::sd_min<int>(blockDim.x, tadLen),
        extraParams);
    __syncthreads();

    if (threadIdx.x == 0) {
      z[zOffset] = OpType::postProcessInter(sPartials[0], tadLen, extraParams);
    }
    __syncthreads();
  }
}

////////////////////////////////////////////////////////////////////////
template <typename X>
SD_DEVICE SD_INLINE  void ReduceSameFunction<X>::execScalarCudaLegacy(
    int opNum,
    const void* vx,
    const sd::LongType* xShapeInfo,
    void* vextraParams,
    void* vz,
    const sd::LongType* zShapeInfo,
    void* vreductionBuffer,
    const sd::LongType* tadOnlyShapeInfo) {

  DISPATCH_BY_OPNUM_T(
      execScalarCuda,
      PARAMS(vx, xShapeInfo, vextraParams, vz, zShapeInfo, vreductionBuffer, tadOnlyShapeInfo),
      REDUCE_SAME_OPS);
}

////////////////////////////////////////////////////////////////////////
template <typename X>
template <typename OpType>
SD_DEVICE SD_INLINE  void ReduceSameFunction<X>::execScalarCuda(
    const void* vx,
    const sd::LongType* xShapeInfo,
    void* vextraParams,
    void* vz,
    const sd::LongType* zShapeInfo,
    void* vreductionBuffer,
    const sd::LongType* tadOnlyShapeInfo) {

  auto x           = reinterpret_cast<const X*>(vx);
  auto z           = reinterpret_cast<X*>(vz);
  auto extraParams = reinterpret_cast<X*>(vextraParams);

  // Accumulate AND stage cross-block partials in InterType: X=HALF partial sums
  // saturate/overflow (65504) both in shared memory and in the staging buffer.
  // The staging region (bytes [0, kReduceStagingBytes) before the ticket at tc[kReduceTicketIndex])
  // holds kReduceStagingBytes / sizeof(InterType) partials; intermediateScalar refuses a grid that
  // would need more (a positional Max/Min/AMax/AMin partial is a 16-byte IndexValue<Acc>).
  using Y = typename OpType::InterType;
  __shared__ Y sPartials[SD_CUDA_BLOCK_SIZE];
  __shared__ sd::LongType length;
  auto reductionBuffer = reinterpret_cast<Y *>(vreductionBuffer);

  // Cache shape info
  __shared__ sd::LongType xRank;
  __shared__ const sd::LongType* xShapePtr;
  __shared__ const sd::LongType* xStridePtr;
  __shared__ bool xLinear;
  __shared__ sd::LongType xLinearStride;

  sd::LongType tid = static_cast<sd::LongType>(blockDim.x) * blockIdx.x + threadIdx.x;
  if (threadIdx.x == 0) {
    length     = shape::length(xShapeInfo);
    xRank      = shape::rank(xShapeInfo);
    xShapePtr  = shape::shapeOf(xShapeInfo);
    xStridePtr = shape::stride(xShapeInfo);
    xLinear    = reduceSameLinearStride_(xRank, xShapePtr, xStridePtr, xLinearStride);
  }
  __syncthreads();

  Y acc = OpType::startingValueInter(x);

  sd::LongType gridSize = static_cast<sd::LongType>(gridDim.x) * blockDim.x;
  if (xLinear) {
    const sd::LongType stride = xLinearStride;
    for (sd::LongType i = tid; i < length; i += gridSize) {
      acc = OpType::updateInter(
          acc,
          simdOps::reduceOpInterAt<OpType>(x[i * stride], i, extraParams),
          extraParams);
    }
  } else {
    sd::LongType xCoords[SD_MAX_RANK];
    for (sd::LongType i = tid; i < length; i += gridSize) {
      sd::LongType xOffset;
      INDEX2COORDS(i, xRank, xShapePtr, xCoords);
      COORDS2INDEX(xRank, xStridePtr, xCoords, xOffset);

      acc = OpType::updateInter(
          acc,
          simdOps::reduceOpInterAt<OpType>(x[xOffset], i, extraParams),
          extraParams);
    }
  }
  sPartials[threadIdx.x] = acc;
  __syncthreads();

  aggregatePartials<OpType>(
      sPartials,
      threadIdx.x,
      sd::math::sd_min<int>(blockDim.x, length),
      extraParams);
  __syncthreads();

  if (gridDim.x > 1) {
    auto tc = reinterpret_cast<unsigned int*>(vreductionBuffer);
    __shared__ bool amLast;

    if (threadIdx.x == 0) {
      reductionBuffer[blockIdx.x] = sPartials[0];
    }
    __threadfence();
    __syncthreads();

    if (threadIdx.x == 0) {
      unsigned int ticket = atomicInc(&tc[kReduceTicketIndex], gridDim.x);
      amLast              = (ticket == (gridDim.x - 1));
    }
    __syncthreads();

    if (amLast) {
      tc[kReduceTicketIndex] = 0;
      sPartials[threadIdx.x] = OpType::startingValueInter(x);

      for (sd::LongType i = threadIdx.x; i < gridDim.x; i += blockDim.x) {
        sPartials[threadIdx.x] =
            OpType::updateInter(sPartials[threadIdx.x], reductionBuffer[i], extraParams);
      }
      __syncthreads();

      aggregatePartials<OpType>(
          sPartials,
          threadIdx.x,
          sd::math::sd_min<int>(gridDim.x, blockDim.x),
          extraParams);
      __syncthreads();

      if (threadIdx.x == 0) {
        z[0] = OpType::postProcessInter(sPartials[0], length, extraParams);
      }
    }
  } else {
    if (threadIdx.x == 0) {
      auto tc   = reinterpret_cast<unsigned int*>(vreductionBuffer);
      tc[kReduceTicketIndex] = 0;
      z[0]      = OpType::postProcessInter(sPartials[0], length, extraParams);
    }
  }
}

////////////////////////////////////////////////////////////////////////
template <typename X>
template <typename OpType>
SD_HOST SD_INLINE void ReduceSameFunction<X>::intermediate(
    dim3 launchDims,
    cudaStream_t* stream,
    const void* x,
    const sd::LongType* dXShapeInfo,
    const sd::LongType* hXShapeInfo,
    void* extraParams,
    void* vreductionBuffer,
    void* z,
    const sd::LongType* dZShapeInfo,
    const sd::LongType* hZShapeInfo,
    const sd::LongType* dims) {

  if (shape::isEmptyConst(hXShapeInfo)) {
    // If input is empty, skip unless z is also empty
    if (shape::isEmptyConst(hZShapeInfo)) return;

    const auto startingVal =
        static_cast<X>(OpType::startingValue(reinterpret_cast<const X*>(x)));
    auto ptr = sd::LaunchContext::defaultContext()->getScalarPointer();
    reduceSameStoreStartingValue<X><<<1, 1, 0, *stream>>>(reinterpret_cast<X*>(ptr), startingVal);
    auto res = cudaGetLastError();
    if (res != 0) {
      std::string msg = "ReduceSameFunction<X>::intermediate: failed to copy temporary scalar; Error code: [" + std::to_string(res) + "]";
      THROW_EXCEPTION(msg.c_str());
    }

    // scalar assign: z is both operand and result, so both host shapes are z's (as in the bool and
    // float variants); the EMPTY input's hXShapeInfo described the wrong array.
    scalar::ScalarTransform<X,X,X>::executeCudaShaped(
        launchDims,
        stream,
        14,
        z,
        dZShapeInfo,
        hZShapeInfo,
        z,
        dZShapeInfo,
        hZShapeInfo,
        ptr,
        nullptr);
  } else {
    const sd::LongType zRank   = shape::rank(hZShapeInfo);
    const sd::LongType tadRank = shape::rank(hXShapeInfo) - zRank;
    // ADR-0182: a positional op numbers an element by its C-order index inside the inner sub-array, whose axes are taken in ASCENDING
    // order whatever order the caller listed them in (see ReduceSameFunction::exec on the CPU). Sorted on the host before the pack is built.
    sd::LongType sortedTail[SD_MAX_RANK];
    const sd::LongType* tail = dims + zRank;
    if constexpr (simdOps::hasOpInterAt<OpType>::value) {
      for (sd::LongType d = 0; d < tadRank; d++) sortedTail[d] = dims[zRank + d];
      std::sort(sortedTail, sortedTail + tadRank);
      tail = sortedTail;
    }

    auto outerPack = sd::ConstantShapeHelper::getInstance()
        .createSubArrShapeInfo(
            const_cast<sd::LongType*>(hXShapeInfo), const_cast<sd::LongType*>(dims), zRank);
    auto innerPack = sd::ConstantShapeHelper::getInstance()
        .createSubArrShapeInfo(
            const_cast<sd::LongType*>(hXShapeInfo), const_cast<sd::LongType*>(tail), tadRank);

    const sd::LongType hostTadLen = shape::length(innerPack->primary());
    const sd::LongType hostNumTads = shape::length(outerPack->primary());
    bool hostInnerLinear = false;
    sd::LongType hostInnerStride = 0;
    if (hostTadLen > 0 && hostTadLen <= 32 && hostNumTads >= 256) {
      const sd::LongType iRank = shape::rank(innerPack->primary());
      const sd::LongType* iShape = shape::shapeOf(innerPack->primary());
      const sd::LongType* iStride = shape::stride(innerPack->primary());
      if (iRank <= 0) {
        hostInnerStride = 0;
        hostInnerLinear = true;
      } else if (iRank == 1) {
        hostInnerStride = iStride[0];
        hostInnerLinear = true;
      } else {
        const sd::LongType base = iStride[iRank - 1];
        sd::LongType expected = base;
        hostInnerLinear = true;
        for (sd::LongType d = iRank - 2; d >= 0; --d) {
          expected *= iShape[d + 1];
          if (iShape[d] > 1 && iStride[d] != expected) {
            hostInnerLinear = false;
            break;
          }
        }
        hostInnerStride = base;
      }
    }

    if (hostInnerLinear) {
      const unsigned int smallBlocks = static_cast<unsigned int>(
          std::min<sd::LongType>((hostNumTads + 255) / 256, 65535));
      simpleReduceSameSmallTad<X, OpType>
      <<<smallBlocks, 256u, 0, *stream>>>(
          x,
          outerPack->special(),
          hostTadLen,
          hostInnerStride,
          extraParams,
          z,
          dZShapeInfo);
    } else {
      simpleReduce<X, OpType>
      <<<launchDims.x, launchDims.y, 0, *stream>>>(
          x,
          outerPack->special(),
          innerPack->special(),
          extraParams,
          vreductionBuffer,
          z,
          dZShapeInfo);
    }
    sd::DebugHelper::checkErrorCode(stream, "ReduceSameFunction intermediate(...) failed");
  }
}

////////////////////////////////////////////////////////////////////////
template <typename X>
template <typename OpType>
SD_HOST SD_INLINE void ReduceSameFunction<X>::intermediateScalar(
    dim3 launchDims,
    cudaStream_t* stream,
    const void* x,
    const sd::LongType* xShapeInfo,
    const sd::LongType* hXShapeInfo,
    void* extraParams,
    void* z,
    const sd::LongType* zShapeInfo,
    const sd::LongType* hZShapeInfo,
    sd::LongType* dimension,
    sd::LongType dimensionLength,
    void* reductionBuffer,
    const sd::LongType* tadOnlyShapeInfo) {

  if (shape::isEmptyConst(hXShapeInfo)) {
    if (shape::isEmptyConst(hZShapeInfo)) return;

    const auto startingVal =
        static_cast<X>(OpType::startingValue(reinterpret_cast<const X*>(x)));
    reduceSameStoreStartingValue<X><<<1, 1, 0, *stream>>>(reinterpret_cast<X*>(z), startingVal);
    auto res = cudaGetLastError();
    if (res != 0) {
      std::string msg = "ReduceSameFunction<X>::intermediateScalar: failed to copy resulting scalar; Error code: [" + std::to_string(res) + "]";
      THROW_EXCEPTION(msg.c_str());
    }
  } else {
    // The block partials are staged below the ticket word: grid.x * sizeof(InterType) must fit kReduceStagingBytes or the last
    // partials overwrite the ticket. resolveReduceBlock caps grid.x at 512 (graph/kernelspec/impl/ReduceBlock.cpp:178-179, via
    // reduceKernelBlock() :212-215, no environment override), i.e. 512 * 16 B = 8192 B <= 65536 B for a positional partial and
    // 512 * 4..8 B for the others; a larger launch is an error here, never a corrupted reduction.
    const sd::LongType stagedBytes = static_cast<sd::LongType>(launchDims.x) *
                                     static_cast<sd::LongType>(sizeof(typename OpType::InterType));
    if (stagedBytes > kReduceStagingBytes) {
      std::string msg = "ReduceSameFunction<X>::intermediateScalar: " + std::to_string(launchDims.x) + " blocks of " +
                        std::to_string(sizeof(typename OpType::InterType)) + "-byte partials need " + std::to_string(stagedBytes) +
                        " staging bytes; only " + std::to_string(kReduceStagingBytes) + " lie below the ticket";
      THROW_EXCEPTION(msg.c_str());
    }
    simpleScalar<X, OpType>
    <<<launchDims.x, launchDims.y, 0, *stream>>>(
        x,
        xShapeInfo,
        extraParams,
        z,
        zShapeInfo,
        dimension,
        dimensionLength,
        reductionBuffer,
        tadOnlyShapeInfo);
  }
  sd::DebugHelper::checkErrorCode(stream, "ReduceSameFunction intermediateScalar(...) failed");
}

////////////////////////////////////////////////////////////////////////
template <typename X>
SD_HOST SD_INLINE  void ReduceSameFunction<X>::execReduceScalar(
    dim3 launchDims,
    cudaStream_t* stream,
    int opNum,
    const void* x,
    const sd::LongType* xShapeInfo,
    const sd::LongType* hXShapeInfo,
    void* extraParams,
    void* z,
    const sd::LongType* zShapeInfo,
    const sd::LongType* hZShapeInfo,
    sd::LongType* dimension,
    sd::LongType dimensionLength,
    void* reductionBuffer,
    const sd::LongType* tadOnlyShapeInfo) {

  DISPATCH_BY_OPNUM_T(
      intermediateScalar,
      PARAMS(
          launchDims, stream, x, xShapeInfo, hXShapeInfo, extraParams, z,
          zShapeInfo, hZShapeInfo, dimension, dimensionLength, reductionBuffer, tadOnlyShapeInfo),
      REDUCE_SAME_OPS);
  sd::DebugHelper::checkErrorCode(stream, "execReduceScalarSame(...) failed");
}

////////////////////////////////////////////////////////////////////////
template <typename X>
SD_HOST SD_INLINE  void ReduceSameFunction<X>::execReduce(
    dim3 launchDims,
    cudaStream_t* stream,
    const int opNum,
    const void* x,
    const sd::LongType* dXShapeInfo,
    const sd::LongType* hXShapeInfo,
    void* extraParams,
    void* vreductionBuffer,
    void* z,
    const sd::LongType* dZShapeInfo,
    const sd::LongType* hZShapeInfo,
    const sd::LongType* dims) {

  if (shape::length(hZShapeInfo) == 1) {
    execReduceScalar(
        launchDims, stream, opNum,
        x, dXShapeInfo, hXShapeInfo,
        extraParams, z,
        dZShapeInfo, hZShapeInfo,
        nullptr, 0, vreductionBuffer, nullptr);
  } else {
    DISPATCH_BY_OPNUM_T(
        intermediate,
        PARAMS(
            launchDims, stream, x, dXShapeInfo, hXShapeInfo, extraParams, vreductionBuffer, z, dZShapeInfo,
            hZShapeInfo, dims),
        REDUCE_SAME_OPS);
  }
  DEBUG_KERNEL(stream, opNum);
}

////////////////////////////////////////////////////////////////////////
template <typename X>
SD_DEVICE void initializeShared(X* extraParams, X** sPartials, int sMemSize) {
  int sPartialsLength = sMemSize / sizeof(X);
  X* sPartialsDeref   = reinterpret_cast<X*>(*sPartials);
  for (int i = 0; i < sPartialsLength; i++) {
    sPartialsDeref[i] = extraParams[0];
  }
}


#define INSTANT_PROCESS_SINGLE(a1) \
    template void functions::reduce::ReduceSameFunction<GET_SECOND(a1)>::execReduce( \
        dim3 launchDims, \
        cudaStream_t* stream, \
        const int opNum, \
        const void* x, \
        const sd::LongType* dXShapeInfo, \
        const sd::LongType* hXShapeInfo, \
        void* extraParams, \
        void* vreductionBuffer, \
        void* z, \
        const sd::LongType* dZShapeInfo, \
        const sd::LongType* hZShapeInfo, \
        const sd::LongType* dims); \
    \
    template void functions::reduce::ReduceSameFunction<GET_SECOND(a1)>::execReduceScalar( \
        dim3 launchDims, \
        cudaStream_t* stream, \
        int opNum, \
        const void* x, \
        const sd::LongType* xShapeInfo, \
        const sd::LongType* hXShapeInfo, \
        void* extraParams, \
        void* z, \
        const sd::LongType* zShapeInfo, \
        const sd::LongType* hZShapeInfo, \
        sd::LongType* dimension, \
        sd::LongType dimensionLength, \
        void* reductionBuffer, \
        const sd::LongType* tadOnlyShapeInfo);

#ifdef SD_SPLIT_TYPE_INDEX
#if COUNT_NARG(SD_COMMON_TYPES) > SD_SPLIT_TYPE_INDEX
INSTANT_PROCESS_SINGLE(SD_SPLIT_TYPE_LIST)
#endif
#else
// ITERATE_LIST((SD_COMMON_TYPES), INSTANT_PROCESS_SINGLE)
INSTANT_PROCESS_SINGLE((BOOL, bool))
INSTANT_PROCESS_SINGLE((FLOAT16, float16))
INSTANT_PROCESS_SINGLE((BFLOAT16, bfloat16))
INSTANT_PROCESS_SINGLE((FLOAT32, float))
INSTANT_PROCESS_SINGLE((DOUBLE, double))
INSTANT_PROCESS_SINGLE((INT8, int8_t))
INSTANT_PROCESS_SINGLE((UINT8, uint8_t))
INSTANT_PROCESS_SINGLE((INT16, int16_t))
INSTANT_PROCESS_SINGLE((INT32, int32_t))
INSTANT_PROCESS_SINGLE((INT64, sd::LongType))
INSTANT_PROCESS_SINGLE((UINT16, uint16_t))
INSTANT_PROCESS_SINGLE((UINT32, uint32_t))
INSTANT_PROCESS_SINGLE((UINT64, uint64_t))
#endif

}  // namespace reduce
}  // namespace functions
