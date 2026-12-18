/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <array/NDArrayFactory.h>
#include <array/ResultSet.h>
#include <execution/cuda/LaunchDims.h>

#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>
#include <memory/cuda/CudaMemoryPool.h>

#include <ops/declarable/helpers/transforms.h>

#include <numeric>

namespace sd {
namespace ops {
namespace helpers {

static bool splitIsDenseCHost(NDArray* arr) {
  const LongType* si = arr->shapeInfo();
  const int r = shape::rank(si);
  if (r == 0) return true;
  const LongType* shp = shape::shapeOf(si);
  const LongType* str = shape::stride(si);
  LongType expected = 1;
  for (int d = r - 1; d >= 0; --d) {
    if (shp[d] > 1 && str[d] != expected) return false;
    expected *= shp[d];
  }
  return true;
}

template <typename T>
SD_KERNEL static void splitDenseCCuda(const void* vx, void* const* outBuffers, const int numSplits,
                                      const LongType xLen, const LongType totalAxis,
                                      const LongType zDim, const LongType innerSize) {
  const T* x = reinterpret_cast<const T*>(vx);
  constexpr int kMaxSharedSplits = 128;
  __shared__ void* shOut[kMaxSharedSplits];
  const bool useShared = (numSplits <= kMaxSharedSplits);
  if (useShared) {
    for (int s = threadIdx.x; s < numSplits; s += blockDim.x) shOut[s] = outBuffers[s];
    __syncthreads();
  }
  void* const* outs = useShared ? shOut : outBuffers;

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  const bool useU32 = (xLen <= 0xFFFFFFFFLL);
  const bool unitInner = (innerSize == 1);

  for (LongType i = tid; i < xLen; i += step) {
    LongType outer, ax, inner;
    if (useU32) {
      const uint32_t ui = static_cast<uint32_t>(i);
      const uint32_t uTotalAx = static_cast<uint32_t>(totalAxis);
      if (unitInner) {
        const uint32_t o = ui / uTotalAx;
        outer = static_cast<LongType>(o);
        ax = static_cast<LongType>(ui - o * uTotalAx);
        inner = 0;
      } else {
        const uint32_t uInner = static_cast<uint32_t>(innerSize);
        const uint32_t q = ui / uInner;
        inner = static_cast<LongType>(ui - q * uInner);
        const uint32_t o = q / uTotalAx;
        outer = static_cast<LongType>(o);
        ax = static_cast<LongType>(q - o * uTotalAx);
      }
    } else {
      if (unitInner) {
        outer = i / totalAxis;
        ax = i - outer * totalAxis;
        inner = 0;
      } else {
        const LongType q = i / innerSize;
        inner = i - q * innerSize;
        outer = q / totalAxis;
        ax = q - outer * totalAxis;
      }
    }

    const LongType split = ax / zDim;
    const LongType localAx = ax - split * zDim;
    reinterpret_cast<T*>(outs[split])[(outer * zDim + localAx) * innerSize + inner] = x[i];
  }
}

template <typename T>
SD_HOST static void splitDenseCCudaLauncher(const dim3& launchDims, const cudaStream_t* stream,
                                            const void* vx, void* const* outBuffers, const int numSplits,
                                            const LongType xLen, const LongType totalAxis,
                                            const LongType zDim, const LongType innerSize) {
  splitDenseCCuda<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      vx, outBuffers, numSplits, xLen, totalAxis, zDim, innerSize);
  sd::DebugHelper::checkErrorCode(const_cast<cudaStream_t*>(stream), "splitDenseCCuda failed");
}

///////////////////////////////////////////////////////////////////
// Every thread grid-strides over the input's logical C-order elements. Output
// s receives the elements whose split-axis coordinate lies in
// [s * zDim, (s + 1) * zDim), at that coordinate minus s * zDim, addressed
// through its own shape info, so outputs with different layouts (views,
// F-order) each use their own strides. Coordinates live in registers, so any
// rank up to SD_MAX_RANK launches without shared memory.
template <typename T>
SD_KERNEL static void splitCuda(const void* vx, const LongType* xShapeInfo, void* const* outBuffers,
                                const LongType* const* outShapeInfos, const LongType axis, const LongType zDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  __shared__ int xRank;
  __shared__ const LongType* xShape;
  __shared__ const LongType* xStride;
  __shared__ LongType xLen, axisInnerStride, xAxisSize;

  if (threadIdx.x == 0) {
    xRank = shape::rank(xShapeInfo);
    xShape = shape::shapeOf(xShapeInfo);
    xStride = shape::stride(xShapeInfo);
    xLen = shape::length(xShapeInfo);
    xAxisSize = xShape[axis];
    LongType inner = 1;
    for (int d = static_cast<int>(axis) + 1; d < xRank; ++d) {
      inner *= xShape[d];
    }
    axisInnerStride = inner;
  }
  __syncthreads();

  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < xLen; i += step) {
    const LongType axisCoord = (xAxisSize > 1) ? ((i / axisInnerStride) % xAxisSize) : static_cast<LongType>(0);
    const LongType split = axisCoord / zDim;
    const LongType zAxisCoord = axisCoord - split * zDim;
    const LongType* zStride = shape::stride(outShapeInfos[split]);

    LongType rem = i;
    LongType xOffset = 0;
    LongType zOffset = 0;
    for (int d = xRank - 1; d >= 0; --d) {
      const LongType dim = xShape[d];
      LongType c = 0;
      if (dim > 1) {
        c = rem % dim;
        rem /= dim;
      }
      xOffset += c * xStride[d];
      zOffset += (d == axis ? zAxisCoord : c) * zStride[d];
    }
    reinterpret_cast<T*>(outBuffers[split])[zOffset] = x[xOffset];
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
SD_HOST static void splitCudaLauncher(const dim3& launchDims, const cudaStream_t* stream, const void* vx,
                                      const LongType* xShapeInfo, void* const* outBuffers,
                                      const LongType* const* outShapeInfos, const LongType axis, const LongType zDim) {
  splitCuda<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(vx, xShapeInfo, outBuffers, outShapeInfos, axis,
                                                                      zDim);
  sd::DebugHelper::checkErrorCode(const_cast<cudaStream_t *>(stream), "splitCuda failed");
}
BUILD_SINGLE_TEMPLATE(void splitCudaLauncher,
                      (const dim3& launchDims, const cudaStream_t* stream, const void* vx,
                       const sd::LongType* xShapeInfo, void* const* outBuffers,
                       const sd::LongType* const* outShapeInfos, const sd::LongType axis, const sd::LongType zDim),
                      SD_COMMON_TYPES);

//////////////////////////////////////////////////////////////////////////
void split(LaunchContext* context, NDArray& input, std::vector<NDArray*>& outArrs, const LongType axis) {
  const int numOfSubArrs = outArrs.size();
  const auto sizeofT = input.sizeOfT();

  // Prepare input and outputs for device access
  NDArray::prepareSpecialUse(outArrs, {&input});

  const bool inputContiguous = shape::strideDescendingCAscendingF(input.shapeInfo());
  const int xRank = input.rankOf();
  bool luckCase1 = ((axis == 0 && input.ordering() == 'c') ||
                    (axis == xRank - 1 && input.ordering() == 'f')) &&
                   inputContiguous;

  if (luckCase1) {
    for (LongType i = 0; i < numOfSubArrs; ++i) {
      const bool outContiguous = shape::strideDescendingCAscendingF(outArrs[i]->shapeInfo());
      luckCase1 &= outArrs[i]->ordering() == input.ordering() && outContiguous;
      if (!luckCase1) break;
    }
  }

  if (luckCase1) {  // for example {1,10} + {2,10} + {3,10} = {6, 10} order c; or {10,1} + {10,2} + {10,3} = {10, 6}
                    // order f

    auto x = static_cast<const int8_t*>(input.specialBuffer());

    for (LongType i = 0; i < numOfSubArrs; ++i) {
      const auto memAmountToCopy = outArrs[i]->lengthOf() * sizeofT;
      const cudaError_t copyStatus = sd::memory::CudaMemoryPool::memcpyAsync(
          static_cast<int8_t*>(outArrs[i]->specialBuffer()), x, memAmountToCopy, cudaMemcpyDeviceToDevice,
          *context->getCudaStream());
      if (copyStatus != cudaSuccess)
        THROW_EXCEPTION(("split cuda: luckCase1 device copy failed: " +
                         std::string(cudaGetErrorString(copyStatus))).c_str());
      x = static_cast<const int8_t*>(x) + memAmountToCopy;
    }

    // No sync: stream ordering already guarantees the copies complete before any downstream
    // work on the same stream; nothing is read on the host here.

    // Register that outputs were written on device
    NDArray::registerSpecialUse(outArrs, {&input});

    return;
  }



  const dim3 launchDims = getLaunchDims("split");

  // device tables of every output's buffer and shape info
  std::vector<void*> hOutBuffers(numOfSubArrs);
  bool allDenseC = (xRank > 0 && axis >= 0 && axis < xRank && numOfSubArrs > 0 &&
                    outArrs[0]->sizeAt(axis) > 0 && splitIsDenseCHost(&input));
  for (int i = 0; i < numOfSubArrs; ++i) {
    hOutBuffers[i] = outArrs[i]->specialBuffer();
    if (allDenseC && (!splitIsDenseCHost(outArrs[i]) || outArrs[i]->rankOf() != xRank ||
                      outArrs[i]->sizeAt(axis) != outArrs[0]->sizeAt(axis))) {
      allDenseC = false;
    }
  }

  if (allDenseC) {
    LongType innerSize = 1;
    for (int d = static_cast<int>(axis) + 1; d < xRank; ++d) innerSize *= input.sizeAt(d);
    const LongType totalAxis = input.sizeAt(axis);
    const LongType zDim = outArrs[0]->sizeAt(axis);
    const LongType xLen = input.lengthOf();

    PointersManager manager(context, "helpers::split_dense_c");
    auto dOutBuffers =
        static_cast<void* const*>(manager.replicatePointer(hOutBuffers.data(), hOutBuffers.size() * sizeof(void*)));
    BUILD_SINGLE_SELECTOR(input.dataType(), splitDenseCCudaLauncher,
                          (launchDims, context->getCudaStream(), input.specialBuffer(), dOutBuffers, numOfSubArrs,
                           xLen, totalAxis, zDim, innerSize),
                          SD_COMMON_TYPES);
    NDArray::registerSpecialUse(outArrs, {&input});
    return;
  }

  std::vector<const LongType*> hOutShapeInfos(numOfSubArrs);
  for (int i = 0; i < numOfSubArrs; ++i) {
    hOutShapeInfos[i] = outArrs[i]->specialShapeInfo();
  }

  PointersManager manager(context, "helpers::split");

  auto dOutBuffers =
      static_cast<void* const*>(manager.replicatePointer(hOutBuffers.data(), hOutBuffers.size() * sizeof(void*)));
  auto dOutShapeInfos = static_cast<const LongType* const*>(
      manager.replicatePointer(hOutShapeInfos.data(), hOutShapeInfos.size() * sizeof(LongType*)));

  BUILD_SINGLE_SELECTOR(input.dataType(), splitCudaLauncher,
                        (launchDims, context->getCudaStream(), input.specialBuffer(), input.specialShapeInfo(),
                         dOutBuffers, dOutShapeInfos, axis, outArrs[0]->sizeAt(axis)),
                        SD_COMMON_TYPES);

  // The replicated pointer table is freed stream-ordered by the manager at scope exit.

  // Register that outputs were written on device
  NDArray::registerSpecialUse(outArrs, {&input});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
