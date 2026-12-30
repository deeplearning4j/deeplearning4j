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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 07.03.2019
//

#include <helpers/ConstantShapeHelper.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/gather.h>
#include <ops/declarable/helpers/cuda/gather_index_cast.cuh>
#include <execution/KernelStatusRecord.h>

#include <cstdint>
#include <cstdlib>
#include <string>

#include "execution/cuda/LaunchDims.h"
#include "helpers/DebugHelper.h"

namespace sd {
class DataBuffer;
bool cudaWriteSmallHostMirrorAsync(DataBuffer* db, const void* srcBytes, size_t numBytes,
                                   const cudaStream_t* streamPtr);
}  // namespace sd

namespace sd {
namespace ops {
namespace helpers {

static inline bool isDenseCShapeHost(const LongType* shapeInfo) {
  const int r = shape::rank(shapeInfo);
  if (r == 0) return true;
  const LongType* shp = shape::shapeOf(shapeInfo);
  const LongType* str = shape::stride(shapeInfo);
  LongType expected = 1;
  for (int d = r - 1; d >= 0; --d) {
    if (shp[d] == 0) return true;
    if (shp[d] > 1) {
      if (str[d] != expected) return false;
      expected *= shp[d];
    }
  }
  return true;
}

static SD_DEVICE SD_INLINE bool isDenseCShapeDevice(const LongType* shapeInfo) {
  const int r = shape::rank(shapeInfo);
  if (r == 0) return true;
  const LongType* shp = shape::shapeOf(shapeInfo);
  const LongType* str = shape::stride(shapeInfo);
  LongType expected = 1;
  for (int d = r - 1; d >= 0; --d) {
    if (shp[d] > 1 && str[d] != expected) return false;
    expected *= shp[d];
  }
  return true;
}

static SD_DEVICE SD_INLINE LongType gatherLinearOffset(const LongType linearIdx, const LongType rank,
                                                       const LongType* shapePtr, const LongType* stridePtr) {
  LongType rem = linearIdx;
  LongType offset = 0;
  for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
    const LongType dim = shapePtr[d];
    if (dim > 1) {
      const LongType coord = rem % dim;
      rem /= dim;
      offset += coord * stridePtr[d];
    }
  }
  return offset;
}

////////////////////////////////////////////////////////////////////////
// Cross-backend gather index contract (ADR 0128; identical to helpers/cpu/gather.cpp and to
// gather_nd/embedding_lookup on CPU/CUDA/Vulkan/Triton): an out-of-range index (negative, or >=
// the size of the dimension being gathered) produces ZERO for the whole slice it would have
// selected -- it is never clamped to the nearest valid element. `dim` is the size of the gathered
// axis (per axis, never the total input length). Every output element is still written -- the op
// is a total function, just with a defined-zero branch for bad indices. When the op was asked to
// check its indices (checkIndices), `status` is the device's KernelStatusRecord and the kernels also
// record the first out-of-range index there (KERNEL_STATUS_GATHER_INDEX); otherwise it is nullptr
// and the zero slice is silent.
template <typename Y>
static SD_DEVICE SD_INLINE bool gatherIndexInRangeDevice(const Y value, const LongType dim, LongType& index) {
  index = static_cast<LongType>(value);
  return index >= 0 && index < dim;
}

////////////////////////////////////////////////////////////////////////
// Rank-1 input (axis 0): every gathered slice is one element and output shape == indices shape,
// so output logical index i pairs with indices logical index i. All operands may be arbitrary
// (offset/stepped) views: special buffers are already shifted and offsets are stride-derived.
template <typename X, typename Y>
SD_KERNEL static void gatherCudaLinearKernel(const void* vx, const LongType* xShapeInfo, const void* vy,
                                             const LongType* yShapeInfo, void* vz, const LongType* zShapeInfo,
                                             int32_t* status) {
  const X* x = reinterpret_cast<const X*>(vx);
  const Y* y = reinterpret_cast<const Y*>(vy);
  X* z = reinterpret_cast<X*>(vz);

  __shared__ LongType zLen, yRank, zRank, xDim, xStride;
  __shared__ const LongType *yShapePtr, *yStridePtr;
  __shared__ const LongType *zShapePtr, *zStridePtr;
  __shared__ bool yDenseC, zDenseC;

  if (threadIdx.x == 0) {
    zLen = shape::length(zShapeInfo);
    yRank = shape::rank(yShapeInfo);
    zRank = shape::rank(zShapeInfo);

    // rank-1 input: zero-fill limit is the size of the (only) gathered axis
    xDim = shape::shapeOf(xShapeInfo)[0];
    xStride = shape::stride(xShapeInfo)[0];

    yShapePtr = shape::shapeOf(yShapeInfo);
    yStridePtr = shape::stride(yShapeInfo);

    zShapePtr = shape::shapeOf(zShapeInfo);
    zStridePtr = shape::stride(zShapeInfo);

    yDenseC = isDenseCShapeDevice(yShapeInfo);
    zDenseC = isDenseCShapeDevice(zShapeInfo);
  }
  __syncthreads();

  const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;

  if (yDenseC && zDenseC) {
    const bool unitX = (xStride == 1);
    for (LongType linearIndex = start; linearIndex < zLen; linearIndex += step) {
      LongType gatherIndex;
      const bool inRange = gatherIndexInRangeDevice<Y>(y[linearIndex], xDim, gatherIndex);
      if (!inRange && status != nullptr) recordKernelStatus(status, KERNEL_STATUS_GATHER_INDEX, gatherIndex, xDim);
      z[linearIndex] = inRange ? x[unitX ? gatherIndex : gatherIndex * xStride] : static_cast<X>(0);
    }
    return;
  }

  for (LongType linearIndex = start; linearIndex < zLen; linearIndex += step) {
    const LongType zOffset = zDenseC ? linearIndex : gatherLinearOffset(linearIndex, zRank, zShapePtr, zStridePtr);
    const LongType yOffset = yDenseC ? linearIndex : gatherLinearOffset(linearIndex, yRank, yShapePtr, yStridePtr);

    // An out-of-range index gathers zero (ADR 0128), never clamped to the nearest element; with a
    // status record it is also recorded (the first claim wins).
    LongType gatherIndex;
    const bool inRange = gatherIndexInRangeDevice<Y>(y[yOffset], xDim, gatherIndex);
    if (!inRange && status != nullptr) recordKernelStatus(status, KERNEL_STATUS_GATHER_INDEX, gatherIndex, xDim);
    z[zOffset] = inRange ? x[gatherIndex * xStride] : static_cast<X>(0);
  }
}


//////////////////////////////////////////////////////////////////////
// Rank >= 2 input: one block per output sub-array (grid-strided). Output sub-array i (TAD over
// every output dim except the indices dims) receives input sub-array indices[i] (TAD over every
// input dim except the gathered axis) if indices[i] is in range, otherwise zero (ADR 0128).
// numInputTads == input->sizeAt(axis) is the per-axis range limit. TAD shapes/offsets are
// device-resident constant TAD packs; both TADs have the same logical shape, and each side maps
// the shared logical element index through its own strides.
template <typename X, typename Y>
SD_KERNEL static void gatherCuda(const LongType numOfSubArrs, const LongType numInputTads, const void* vx,
                                 const LongType* xShapeInfo, const LongType* xOffsets, const void* vy,
                                 const LongType* yShapeInfo, void* vz, const LongType* zShapeInfo,
                                 const LongType* zOffsets, int32_t* status) {
  const Y* y = reinterpret_cast<const Y*>(vy);

  __shared__ const X* x;
  __shared__ X* z;
  __shared__ bool inRange;
  __shared__ LongType tadLen, yRank, xRank, zRank;
  __shared__ const LongType *xShapePtr, *xStridePtr, *yShapePtr, *yStridePtr, *zShapePtr, *zStridePtr;
  __shared__ bool yDenseC, xDenseC, zDenseC;

  if (threadIdx.x == 0) {
    tadLen = shape::length(xShapeInfo);
    yRank = shape::rank(yShapeInfo);
    xRank = shape::rank(xShapeInfo);
    zRank = shape::rank(zShapeInfo);

    xShapePtr = shape::shapeOf(xShapeInfo);
    xStridePtr = shape::stride(xShapeInfo);
    yShapePtr = shape::shapeOf(yShapeInfo);
    yStridePtr = shape::stride(yShapeInfo);
    zShapePtr = shape::shapeOf(zShapeInfo);
    zStridePtr = shape::stride(zShapeInfo);

    yDenseC = isDenseCShapeDevice(yShapeInfo);
    xDenseC = isDenseCShapeDevice(xShapeInfo);
    zDenseC = isDenseCShapeDevice(zShapeInfo);
  }
  __syncthreads();

  // block-uniform loop bound: every thread of a block reaches the same barriers
  for (LongType subArrIndex = blockIdx.x; subArrIndex < numOfSubArrs; subArrIndex += gridDim.x) {
    if (threadIdx.x == 0) {
      const LongType yOffset = yDenseC ? subArrIndex : gatherLinearOffset(subArrIndex, yRank, yShapePtr, yStridePtr);

      // An index outside the input's TADs gathers zeros (ADR 0128): it is never clamped to the
      // nearest TAD, which would copy another slice's data. With a status record it is also
      // recorded (one thread per sub-array; the first claim wins).
      LongType gatherIndex;
      inRange = gatherIndexInRangeDevice<Y>(y[yOffset], numInputTads, gatherIndex);
      if (!inRange && status != nullptr) {
        recordKernelStatus(status, KERNEL_STATUS_GATHER_INDEX, gatherIndex, numInputTads);
      }

      x = reinterpret_cast<const X*>(vx) + (inRange ? xOffsets[gatherIndex] : 0);
      z = reinterpret_cast<X*>(vz) + zOffsets[subArrIndex];
    }
    __syncthreads();

    if (xDenseC && zDenseC) {
      if (inRange) {
        if constexpr (sizeof(X) <= 16 && (16 % sizeof(X) == 0)) {
          constexpr LongType elemsPerVec = static_cast<LongType>(16 / sizeof(X));
          if (tadLen >= elemsPerVec &&
              ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
              ((reinterpret_cast<uintptr_t>(z) & 15u) == 0u)) {
            const LongType vecCount = tadLen / elemsPerVec;
            const uint4* x4 = reinterpret_cast<const uint4*>(x);
            uint4* z4 = reinterpret_cast<uint4*>(z);
            for (LongType vi = threadIdx.x; vi < vecCount; vi += blockDim.x) {
              z4[vi] = x4[vi];
            }
            for (LongType ei = vecCount * elemsPerVec + threadIdx.x; ei < tadLen; ei += blockDim.x) {
              z[ei] = x[ei];
            }
          } else {
            for (LongType ei = threadIdx.x; ei < tadLen; ei += blockDim.x) {
              z[ei] = x[ei];
            }
          }
        } else {
          for (LongType ei = threadIdx.x; ei < tadLen; ei += blockDim.x) {
            z[ei] = x[ei];
          }
        }
      } else {
        for (LongType ei = threadIdx.x; ei < tadLen; ei += blockDim.x) {
          z[ei] = static_cast<X>(0);
        }
      }
    } else {
      for (LongType elementIndex = threadIdx.x; elementIndex < tadLen; elementIndex += blockDim.x) {
        const LongType zOffset = zDenseC ? elementIndex : gatherLinearOffset(elementIndex, zRank, zShapePtr, zStridePtr);

        if (inRange) {
          const LongType xOffset = xDenseC ? elementIndex : gatherLinearOffset(elementIndex, xRank, xShapePtr, xStridePtr);
          z[zOffset] = x[xOffset];
        } else {
          z[zOffset] = static_cast<X>(0);
        }
      }
    }
    // protect the shared x/z sub-array pointers before thread 0 rewrites them
    __syncthreads();
  }
}

//////////////////////////////////////////////////////////////////////
template <typename X, typename Y>
SD_HOST static void gatherCudaLinear(cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                     const void* vy, const LongType* yShapeInfo, void* vz,
                                     const LongType* zShapeInfo, const LongType outputLength, int32_t* status) {
  if (outputLength <= 0) return;
  // x = min(GRID_SIZE_GATHER_LINEAR cap, ceil(len / threads)), y = threads, z = shared; every
  // value (including env overrides) is validated by getGridStrideLaunchDims. The kernel is
  // grid-strided, so any positive grid covers the whole output.
  const dim3 launchDims = getGridStrideLaunchDims("gather_linear", outputLength);
  gatherCudaLinearKernel<X, Y><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(vx, xShapeInfo, vy, yShapeInfo,
                                                                                      vz, zShapeInfo, status);
  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("gatherCudaLinearKernel failed");
  }
}

//////////////////////////////////////////////////////////////////////
// Warp-per-row fast path for rank >= 2 dense C-contiguous gather along ANY axis
// (input: [outerLen, dimSize, rowLen], output: [outerLen, numIndices, rowLen],
// covering axis==0 embedding/PLE tables, [1, S, D] axis==1 QSA K-cache gather, AND
// [B, L, H, D] axis==2 GDN/GQA gatherHeadRows). 8 warps/block, zero shared memory,
// zero __syncthreads(), coalesced uint4 copies with direct arithmetic (no TAD tables).
template <typename X, typename Y>
SD_KERNEL __launch_bounds__(256, 4) static void gatherCudaDenseWarpKernel(
    const LongType outerLen, const LongType numIndices, const LongType numInputTads, const LongType rowLen,
    const LongType xOuterStride, const LongType xAxisStride, const LongType zOuterStride, const LongType zAxisStride,
    const void* vx, const void* vy, const LongType* yShapeInfo, void* vz, int32_t* status) {
  constexpr int kWarpsPerBlock = 8;
  const int warpId = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const LongType totalRows = outerLen * numIndices;
  const LongType totalWarps = static_cast<LongType>(gridDim.x) * kWarpsPerBlock;

  const Y* y = reinterpret_cast<const Y*>(vy);
  const bool yDenseC = isDenseCShapeDevice(yShapeInfo);
  const LongType yRank = yDenseC ? 0 : shape::rank(yShapeInfo);
  const LongType* yShapePtr = yDenseC ? nullptr : shape::shapeOf(yShapeInfo);
  const LongType* yStridePtr = yDenseC ? nullptr : shape::stride(yShapeInfo);

  for (LongType rowId = static_cast<LongType>(blockIdx.x) * kWarpsPerBlock + warpId;
       rowId < totalRows; rowId += totalWarps) {
    const LongType outerIdx = (outerLen == 1) ? 0 : (rowId / numIndices);
    const LongType idxPos = (outerLen == 1) ? rowId : (rowId - outerIdx * numIndices);

    LongType gatherIndex = 0;
    int inRangeInt = 0;
    if (lane == 0) {
      const LongType yOffset = yDenseC ? idxPos : gatherLinearOffset(idxPos, yRank, yShapePtr, yStridePtr);
      const bool inRange = gatherIndexInRangeDevice<Y>(y[yOffset], numInputTads, gatherIndex);
      if (!inRange && status != nullptr) {
        recordKernelStatus(status, KERNEL_STATUS_GATHER_INDEX, gatherIndex, numInputTads);
      }
      inRangeInt = inRange ? 1 : 0;
    }
    inRangeInt = __shfl_sync(0xFFFFFFFFu, inRangeInt, 0);
    gatherIndex = __shfl_sync(0xFFFFFFFFu, gatherIndex, 0);

    X* z = reinterpret_cast<X*>(vz) + outerIdx * zOuterStride + idxPos * zAxisStride;
    if (inRangeInt) {
      const X* x = reinterpret_cast<const X*>(vx) + outerIdx * xOuterStride + gatherIndex * xAxisStride;
      if constexpr (sizeof(X) <= 16 && (16 % sizeof(X) == 0)) {
        constexpr LongType elemsPerVec = static_cast<LongType>(16 / sizeof(X));
        if (rowLen >= elemsPerVec &&
            ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(z) & 15u) == 0u)) {
          const LongType vecCount = rowLen / elemsPerVec;
          const uint4* x4 = reinterpret_cast<const uint4*>(x);
          uint4* z4 = reinterpret_cast<uint4*>(z);
          for (LongType vi = lane; vi < vecCount; vi += 32) {
            z4[vi] = __ldg(x4 + vi);
          }
          for (LongType ei = vecCount * elemsPerVec + lane; ei < rowLen; ei += 32) {
            z[ei] = x[ei];
          }
        } else {
          for (LongType ei = lane; ei < rowLen; ei += 32) {
            z[ei] = x[ei];
          }
        }
      } else {
        for (LongType ei = lane; ei < rowLen; ei += 32) {
          z[ei] = x[ei];
        }
      }
    } else {
      for (LongType ei = lane; ei < rowLen; ei += 32) {
        z[ei] = static_cast<X>(0);
      }
    }
  }
}

//////////////////////////////////////////////////////////////////////
// Element-per-thread fast path for rank >= 2 dense/strided-outer gather with small
// inner rowLen < 16 (e.g. [B, L, H] axis==2 GDN projection head gather where rowLen==1).
// Eliminates 97% idle warp lanes and TAD overhead, STACK:0, zero shared memory.
template <typename X, typename Y>
SD_KERNEL __launch_bounds__(256, 4) static void gatherCudaDenseElemKernel(
    const LongType outerLen, const LongType numIndices, const LongType numInputTads, const LongType rowLen,
    const LongType xOuterStride, const LongType xAxisStride, const LongType zOuterStride, const LongType zAxisStride,
    const void* vx, const void* vy, const LongType* yShapeInfo, void* vz, int32_t* status) {
  const LongType totalElems = outerLen * numIndices * rowLen;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  const X* x = reinterpret_cast<const X*>(vx);
  const Y* y = reinterpret_cast<const Y*>(vy);
  X* z = reinterpret_cast<X*>(vz);

  const bool yDenseC = isDenseCShapeDevice(yShapeInfo);
  const LongType yRank = yDenseC ? 0 : shape::rank(yShapeInfo);
  const LongType* yShapePtr = yDenseC ? nullptr : shape::shapeOf(yShapeInfo);
  const LongType* yStridePtr = yDenseC ? nullptr : shape::stride(yShapeInfo);

  for (LongType e = tid; e < totalElems; e += step) {
    const LongType rowId = (rowLen == 1) ? e : (e / rowLen);
    const LongType innerIdx = (rowLen == 1) ? 0 : (e - rowId * rowLen);
    const LongType outerIdx = (outerLen == 1) ? 0 : (rowId / numIndices);
    const LongType idxPos = (outerLen == 1) ? rowId : (rowId - outerIdx * numIndices);

    const LongType yOffset = yDenseC ? idxPos : gatherLinearOffset(idxPos, yRank, yShapePtr, yStridePtr);
    LongType gatherIndex = 0;
    const bool inRange = gatherIndexInRangeDevice<Y>(y[yOffset], numInputTads, gatherIndex);
    if (!inRange && status != nullptr) {
      recordKernelStatus(status, KERNEL_STATUS_GATHER_INDEX, gatherIndex, numInputTads);
    }
    const LongType zOff = outerIdx * zOuterStride + idxPos * zAxisStride + innerIdx;
    z[zOff] = inRange ? x[outerIdx * xOuterStride + gatherIndex * xAxisStride + innerIdx] : static_cast<X>(0);
  }
}

template <typename X, typename Y>
SD_HOST static void gatherCudaDenseWarpLauncher(cudaStream_t* stream, const LongType outerLen,
                                                const LongType numIndices, const LongType numInputTads,
                                                const LongType rowLen, const LongType xOuterStride,
                                                const LongType xAxisStride, const LongType zOuterStride,
                                                const LongType zAxisStride, const void* vx, const void* vy,
                                                const LongType* yShapeInfo, void* vz, int32_t* status) {
  const LongType totalRows = outerLen * numIndices;
  if (totalRows <= 0 || rowLen <= 0) return;
  if (rowLen < 16) {
    const LongType totalElems = totalRows * rowLen;
    const LongType blocks = std::min<LongType>((totalElems + 255) / 256, 65535);
    gatherCudaDenseElemKernel<X, Y><<<static_cast<unsigned int>(blocks), 256u, 0, *stream>>>(
        outerLen, numIndices, numInputTads, rowLen, xOuterStride, xAxisStride, zOuterStride, zAxisStride,
        vx, vy, yShapeInfo, vz, status);
    if (!DebugHelper::streamIsBeingCaptured(stream)) {
      DebugHelper::checkGlobalErrorCode("gatherCudaDenseElemKernel failed");
    }
    return;
  }
  constexpr LongType kWarpsPerBlock = 8;
  const LongType blocks = std::min<LongType>((totalRows + kWarpsPerBlock - 1) / kWarpsPerBlock, 65535);
  gatherCudaDenseWarpKernel<X, Y><<<static_cast<unsigned int>(blocks), 256u, 0, *stream>>>(
      outerLen, numIndices, numInputTads, rowLen, xOuterStride, xAxisStride, zOuterStride, zAxisStride,
      vx, vy, yShapeInfo, vz, status);
  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("gatherCudaDenseWarpKernel failed");
  }
}

// Host layout check for gatherCudaDenseWarpKernel/ElemKernel: inner dims (axis+1..rank-1) must
// be contiguous C-order (stride 1 at innermost), and outer dims (0..axis-1) must collapse into
// a single linear stride (covers both dense-C tensors AND sliced QKV/GDN views like [1,L,H,D]
// where stride[1] = QKV > H*D).
static bool tryGetStridedAxisLayoutHost(const LongType* shapeInfo, LongType axis, LongType& outerLen,
                                        LongType& rowLen, LongType& outerStride, LongType& axisStride) {
  if (shapeInfo == nullptr || shape::isEmptyConst(shapeInfo)) return false;
  const LongType rank = shape::rank(shapeInfo);
  if (axis < 0 || axis >= rank) return false;
  const LongType* dims = shape::shapeOf(shapeInfo);
  const LongType* strides = shape::stride(shapeInfo);
  rowLen = 1;
  for (LongType d = rank - 1; d > axis; --d) {
    if (dims[d] <= 0) return false;
    if (dims[d] > 1 && strides[d] != rowLen) return false;
    rowLen *= dims[d];
  }
  axisStride = strides[axis];
  outerLen = 1;
  outerStride = 0;
  LongType baseStride = 0;
  LongType runningOuter = 1;
  for (LongType d = axis - 1; d >= 0; --d) {
    if (dims[d] <= 0) return false;
    if (dims[d] > 1) {
      if (baseStride == 0) {
        baseStride = strides[d];
        outerStride = baseStride;
      } else if (strides[d] != runningOuter * baseStride) {
        return false;
      }
      runningOuter *= dims[d];
    }
    outerLen *= dims[d];
  }
  return true;
}

//////////////////////////////////////////////////////////////////////
template <typename X, typename Y>
SD_HOST static void gatherCudaLauncher(cudaStream_t* stream, const LongType numOfSubArrs,
                                       const LongType numInputTads, const void* vx, const LongType* xShapeInfo,
                                       const LongType* xOffsets, const void* vy, const LongType* yShapeInfo, void* vz,
                                       const LongType* zShapeInfo, const LongType* zOffsets, int32_t* status) {
  if (numOfSubArrs <= 0) return;
  // getGatherLinear returns x = blocks (one per sub-array, capped to INT_MAX or the validated
  // GRID_SIZE_GATHER override), y = threads, z = shared; the kernel grid-strides over the rest.
  const dim3 launchDims = getGatherLinear(numOfSubArrs);
  gatherCuda<X, Y><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      numOfSubArrs, numInputTads, vx, xShapeInfo, xOffsets, vy, yShapeInfo, vz, zShapeInfo, zOffsets, status);
  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("gatherCudaLauncher failed");
  }
}

//////////////////////////////////////////////////////////////////////
void gather(LaunchContext* context, NDArray* input, NDArray* indices, NDArray* output,
            const std::vector<LongType>& intArgs, const bool checkIndices) {
  const LongType inputRank = input->rankOf();
  const LongType numOfIntArgs = intArgs.size();

  LongType axis = numOfIntArgs > 0 ? intArgs[0] : 0;
  if (axis < 0) axis += inputRank;

  // Zero-fill limit (ADR 0128): size of the gathered axis (for rank-1 input this equals the length).
  const LongType dimSize = input->sizeAt(axis);

  // Index validation (checkIndices) never waits on the host. The generic gather op checks
  // host-actual indices itself and fails the op. The kernels below are armed with the device's
  // KernelStatusRecord whenever checkIndices is set, whatever the indices' residency: a kernel
  // captured over host-actual indices must still record a device-written out-of-range index on a
  // later replay. The record (KERNEL_STATUS_GATHER_INDEX) fails the next op on the device, or the
  // plan at its exit. Every kernel writes the defined zero slice for an out-of-range index
  // (ADR 0128) and never clamps; with checkIndices off the zero slice is the whole contract.

  // Eager non-capturing fast path for 1D host-actual scalar gather (e.g. gather(shape_of(x), idx)
  // feeding stack([B, L, H, D]) -> reshape). Reads the element on the host and mirrors it
  // asynchronously to device so downstream stack() and reshape() stay host-actual without
  // an 8B GPU D2D copy, stackScalarsCuda launch, or VALUE_SHAPE_PRODUCER_SYNC + 32B D2H.
  // Returns false immediately during CUDA graph capture.
  if (context != nullptr && inputRank == 1 && !input->isEmpty() && !output->isEmpty() &&
      output->lengthOf() == 1 && !output->isView() && output->offset() == 0 &&
      input->dataType() == output->dataType()) {
    auto* inDb = input->dataBuffer();
    if (inDb != nullptr && !inDb->isClosed() && inDb->isPrimaryActual() && inDb->primary() != nullptr) {
      bool haveHostIdx = false;
      LongType hostIdx = -1;
      if (indices == nullptr && numOfIntArgs == 2) {
        haveHostIdx = true;
        hostIdx = intArgs[1];
      } else if (indices != nullptr && !indices->isEmpty() && indices->lengthOf() == 1 &&
                 DataTypeUtils::isZ(indices->dataType())) {
        auto* idxDb = indices->dataBuffer();
        if (idxDb != nullptr && !idxDb->isClosed() && idxDb->isPrimaryActual() && idxDb->primary() != nullptr) {
          idxDb->waitPrimaryPending();
          const LongType idxOff = indices->offset();
          switch (indices->dataType()) {
            case INT64:
              hostIdx = static_cast<const LongType*>(idxDb->primary())[idxOff];
              haveHostIdx = true;
              break;
            case INT32:
              hostIdx = static_cast<LongType>(static_cast<const int32_t*>(idxDb->primary())[idxOff]);
              haveHostIdx = true;
              break;
            case INT16:
              hostIdx = static_cast<LongType>(static_cast<const int16_t*>(idxDb->primary())[idxOff]);
              haveHostIdx = true;
              break;
            case INT8:
              hostIdx = static_cast<LongType>(static_cast<const int8_t*>(idxDb->primary())[idxOff]);
              haveHostIdx = true;
              break;
            default:
              break;
          }
        }
      }
      if (haveHostIdx && hostIdx >= 0 && hostIdx < dimSize) {
        const size_t elemBytes = DataTypeUtils::sizeOf(input->dataType());
        if (elemBytes > 0 && elemBytes <= 16) {
          inDb->waitPrimaryPending();
          const LongType elemOff = input->offset() + hostIdx * input->strideAt(0);
          const auto* srcBytes =
              static_cast<const uint8_t*>(inDb->primary()) + static_cast<size_t>(elemOff) * elemBytes;
          if (::sd::cudaWriteSmallHostMirrorAsync(output->dataBuffer(), srcBytes, elemBytes,
                                                  context->getCudaStream())) {
            return;
          }
        }
      }
    }
  }

  if (indices == nullptr && numOfIntArgs == 2) {
    // Single int-arg index: a host value, so the range check happens on the host (no device read,
    // no sync). An out-of-range index yields a zero sub-array -- never the nearest valid element.
    if (intArgs[1] < 0 || intArgs[1] >= dimSize) {
      output->nullify();
      return;
    }
    // In range: the sub-array view + assign is an on-stream device copy.
    NDArray* scalar = (*input)(intArgs[1], {axis});
    output->assign(scalar);
    delete scalar;
    return;
  }

  // Device path for indices arrays (any rank, including scalar) and int-arg index vectors.
  // PointersManager owns only the replicated int-arg index table: replicatePointer issues an
  // on-stream H2D copy (staged through the capture host workspace under graph capture) and the
  // destructor frees through the stream-ordered pool, so the table outlives the kernel without a
  // host synchronization.
  PointersManager manager(context, "gather");
  cudaStream_t* stream = context->getCudaStream();
  // The device's record exists from its first LaunchContext::defaultContext(), so this allocates
  // nothing (and never under capture).
  int32_t* status = checkIndices ? kernelStatusDeviceWords(context) : nullptr;
  // Host-actual indices (int args included) were checked by the generic op over the same values,
  // so an armed kernel cannot record for them and an eager call has nothing to publish.
  const bool indicesHostChecked = indices == nullptr || indices->isActualOnHostSide();

  NDArray::prepareSpecialUse({output}, {input, indices});

  const void* yBuffer = nullptr;
  const LongType* yShapeInfo = nullptr;
  DataType yType = INT64;
  LongType indicesRank = 0;
  LongType numIndices = 0;
  if (indices != nullptr) {
    // INT32/INT64 in place; any other integer dtype widened on-stream to a dense INT64 temporary
    // owned by `manager` (CPU value semantics, see gather_index_cast.cuh).
    gatherResolveDeviceIndices(context, manager, indices, yBuffer, yShapeInfo, yType, "gather");
    indicesRank = indices->rankOf();
    numIndices = indices->lengthOf();
  } else {
    // int-arg vector (numOfIntArgs > 2 here; the shape function gives it rank 1)
    numIndices = numOfIntArgs - 1;
    indicesRank = 1;
    yBuffer = manager.replicatePointer(intArgs.data() + 1, static_cast<size_t>(numIndices) * sizeof(LongType));
    yShapeInfo = ConstantShapeHelper::getInstance().bufferForShapeInfo(INT64, 'c', {numIndices})->special();
    yType = INT64;
  }

  // Pure bit-copy: alias 1-byte FLOAT8/FLOAT8_E5M2 onto UINT8 (0x00 zero-fill == +0.0f) with zero template explosion.
  const DataType gatherXType =
      (input->dataType() == DataType::FLOAT8 || input->dataType() == DataType::FLOAT8_E5M2) ? DataType::UINT8 : input->dataType();

  if (inputRank == 1) {
    // Rank-1 input: element gather (output shape == indices shape). Routed on INPUT rank: the
    // linear kernel indexes x through its single stride and zero-fills indices outside the axis
    // size (ADR 0128).
    BUILD_DOUBLE_SELECTOR(gatherXType, yType, gatherCudaLinear,
                          (stream, input->specialBuffer(), input->specialShapeInfo(), yBuffer, yShapeInfo,
                           output->specialBuffer(), output->specialShapeInfo(), output->lengthOf(), status),
                          SD_COMMON_TYPES, SD_INDEXING_TYPES);
  } else {
    // Fast path: direct gather along ANY axis for dense-C OR strided-outer views (e.g. sliced QKV/GDN
    // [B, L, H, D] views where stride[1] = QKV > H*D, previously starved to 32 TAD blocks taking 315ms
    // on Qwen4!), [1, S, D] axis==1 QSA K-cache gathers, and axis==0 embedding/PLE tables.
    LongType outerLen = 0, rowLen = 0, xOuterStride = 0, xAxisStride = 0;
    const bool xStridedOk = tryGetStridedAxisLayoutHost(input->shapeInfo(), axis, outerLen, rowLen,
                                                        xOuterStride, xAxisStride);
    LongType zOuterStride = 0, zAxisStride = 0;
    bool zStridedOk = false;
    if (xStridedOk) {
      if (isDenseCShapeHost(output->shapeInfo())) {
        zAxisStride = rowLen;
        zOuterStride = numIndices * rowLen;
        zStridedOk = true;
      } else if (indicesRank == 1) {
        LongType zOuterLen = 0, zRowLen = 0;
        zStridedOk = tryGetStridedAxisLayoutHost(output->shapeInfo(), axis, zOuterLen, zRowLen,
                                                 zOuterStride, zAxisStride) &&
                     zOuterLen == outerLen && zRowLen == rowLen;
      }
    }
    const LongType totalRows = outerLen * numIndices;
    const bool useDenseWarp = xStridedOk && zStridedOk && outerLen > 0 && rowLen > 0 && numIndices > 0 &&
                              (outerLen > 1 || (rowLen <= 4096 && totalRows >= 32)) &&
                              output->lengthOf() == totalRows * rowLen &&
                              std::getenv("GRID_SIZE_GATHER") == nullptr &&
                              std::getenv("BLOCK_SIZE_GATHER") == nullptr &&
                              std::getenv("SHARED_MEM_SIZE_GATHER") == nullptr;
    if (useDenseWarp) {
      BUILD_DOUBLE_SELECTOR(gatherXType, yType, gatherCudaDenseWarpLauncher,
                            (stream, outerLen, numIndices, dimSize, rowLen, xOuterStride, xAxisStride,
                             zOuterStride, zAxisStride, input->specialBuffer(), yBuffer, yShapeInfo,
                             output->specialBuffer(), status),
                            SD_COMMON_TYPES, SD_INDEXING_TYPES);
    } else {
      // Rank >= 2 input. Input sub-arrays: TADs over every dim except the axis (sizeAt(axis) of
      // them). Output sub-arrays: TADs over every dim except [axis, axis + indicesRank) (one per
      // index; scalar indices -> the whole output is a single TAD). Constant TAD packs carry
      // device-resident shapes/offsets built with the same sub-array algorithm as
      // getSubArrShapeAndOffsets, so no host tables are replicated and nothing host-side must
      // outlive the launch.
      std::vector<LongType> inTadDims;
      inTadDims.reserve(static_cast<size_t>(inputRank - 1));
      for (LongType d = 0; d < inputRank; d++) {
        if (d != axis) inTadDims.push_back(d);
      }
      const LongType outputRank = output->rankOf();
      std::vector<LongType> outTadDims;
      outTadDims.reserve(static_cast<size_t>(outputRank));
      for (LongType d = 0; d < outputRank; d++) {
        if (d < axis || d >= axis + indicesRank) outTadDims.push_back(d);
      }

      auto inPack = ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), &inTadDims);
      auto outPack = ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), &outTadDims);

      const LongType inTadLen = shape::length(inPack->primaryShapeInfo());
      const LongType outTadLen = shape::length(outPack->primaryShapeInfo());
      if (inTadLen != outTadLen || inPack->numberOfTads() != dimSize || outPack->numberOfTads() != numIndices) {
        std::string error = "gather: sub-array mismatch - input TAD length ";
        error += std::to_string(inTadLen);
        error += " x ";
        error += std::to_string(inPack->numberOfTads());
        error += " (axis size ";
        error += std::to_string(dimSize);
        error += "), output TAD length ";
        error += std::to_string(outTadLen);
        error += " x ";
        error += std::to_string(outPack->numberOfTads());
        error += " (indices ";
        error += std::to_string(numIndices);
        error += "). Input shape: ";
        error += ShapeUtils::shapeAsString(input->shapeInfo());
        error += ", Output shape: ";
        error += ShapeUtils::shapeAsString(output->shapeInfo());
        error += ", axis: ";
        error += std::to_string(axis);
        THROW_EXCEPTION(error.c_str());
      }

      const LongType* xTadShapeInfo = inPack->specialShapeInfo();
      const LongType* xTadOffsets = inPack->specialOffsets();
      const LongType* zTadShapeInfo = outPack->specialShapeInfo();
      const LongType* zTadOffsets = outPack->specialOffsets();

      BUILD_DOUBLE_SELECTOR(gatherXType, yType, gatherCudaLauncher,
                            (stream, numIndices, dimSize, input->specialBuffer(), xTadShapeInfo, xTadOffsets, yBuffer,
                             yShapeInfo, output->specialBuffer(), zTadShapeInfo, zTadOffsets, status),
                            SD_COMMON_TYPES, SD_INDEXING_TYPES);
    }
  }

  NDArray::registerSpecialUse({output}, {input, indices});
  // No host wait: a recorded index reaches the host mirror asynchronously. publishKernelStatus
  // skips itself under capture; a replay publishes at the plan exit.
  if (status != nullptr && !indicesHostChecked) publishKernelStatus(context, static_cast<void*>(stream));
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
