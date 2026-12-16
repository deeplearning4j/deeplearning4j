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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 30.05.2019
//

#include <array/NDArrayFactory.h>
#include <array/ResultSet.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>

#include <ops/declarable/helpers/one_hot.h>
#include <types/saturating_cast.h>

#include <numeric>

#include "execution/cuda/LaunchDims.h"
#include "helpers/DebugHelper.h"


namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////
// x - indices, z - output
template <typename X, typename Z>
SD_KERNEL static void onehotCuda(const void *vx, const LongType *xShapeInfo, void *vz,
                                 const LongType *zShapeInfo, const LongType axis, const LongType depth,
                                 const Z on, const Z off) {
  const auto x = reinterpret_cast<const X *>(vx);
  auto z = reinterpret_cast<Z *>(vz);

  __shared__ int xRank, zRank;
  __shared__ LongType zLen, totalThreads, innerSize;
  __shared__ LongType shXStride[SD_MAX_RANK];
  __shared__ LongType shZShape[SD_MAX_RANK], shZStride[SD_MAX_RANK];
  __shared__ bool xDenseC, zDenseC;

  if (threadIdx.x == 0) {
    xRank = shape::rank(xShapeInfo);
    zRank = shape::rank(zShapeInfo);
    zLen = shape::length(zShapeInfo);
    totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;

    const LongType *xShape = shape::shapeOf(xShapeInfo);
    const LongType *xStride = shape::stride(xShapeInfo);
    const LongType *zShape = shape::shapeOf(zShapeInfo);
    const LongType *zStride = shape::stride(zShapeInfo);

    LongType expected = 1;
    bool xd = true;
    for (int d = xRank - 1; d >= 0; --d) {
      shXStride[d] = xStride[d];
      if (xShape[d] > 1 && xStride[d] != expected) xd = false;
      expected *= xShape[d];
    }
    xDenseC = xd;

    expected = 1;
    bool zd = true;
    for (int d = zRank - 1; d >= 0; --d) {
      shZShape[d] = zShape[d];
      shZStride[d] = zStride[d];
      if (zShape[d] > 1 && zStride[d] != expected) zd = false;
      expected *= zShape[d];
    }
    zDenseC = zd;

    LongType inner = 1;
    for (int d = static_cast<int>(axis) + 1; d < zRank; ++d) inner *= shZShape[d];
    innerSize = inner;
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool useU32 = (zLen <= 0xFFFFFFFFLL);

  if (xDenseC && zDenseC) {
    const bool unitInner = (innerSize == 1);
    const uint32_t uDepth = static_cast<uint32_t>(depth);
    const uint32_t uInner = static_cast<uint32_t>(innerSize);
    for (LongType i = tid; i < zLen; i += totalThreads) {
      LongType xIdx, depthCoord;
      if (useU32) {
        const uint32_t ui = static_cast<uint32_t>(i);
        if (unitInner) {
          const uint32_t q = ui / uDepth;
          xIdx = static_cast<LongType>(q);
          depthCoord = static_cast<LongType>(ui - q * uDepth);
        } else {
          const uint32_t q = ui / uInner;
          const uint32_t inner = ui - q * uInner;
          const uint32_t outer = q / uDepth;
          depthCoord = static_cast<LongType>(q - outer * uDepth);
          xIdx = static_cast<LongType>(outer) * innerSize + static_cast<LongType>(inner);
        }
      } else {
        if (unitInner) {
          xIdx = i / depth;
          depthCoord = i - xIdx * depth;
        } else {
          const LongType q = i / innerSize;
          const LongType inner = i - q * innerSize;
          const LongType outer = q / depth;
          depthCoord = q - outer * depth;
          xIdx = outer * innerSize + inner;
        }
      }
      const LongType idx = sd::sd_cast<X, LongType>(x[xIdx]);
      z[i] = (depthCoord == idx) ? on : off;
    }
    return;
  }

  for (LongType i = tid; i < zLen; i += totalThreads) {
    LongType zOffset = zDenseC ? i : 0;
    LongType xOffset = 0;
    LongType depthCoord = 0;
    if (useU32) {
      uint32_t q = static_cast<uint32_t>(i);
      for (int d = zRank - 1; d >= 0; --d) {
        const uint32_t dim = static_cast<uint32_t>(shZShape[d]);
        const uint32_t next = q / dim;
        const LongType c = static_cast<LongType>(q - next * dim);
        q = next;
        if (!zDenseC) zOffset += c * shZStride[d];
        if (d == axis) {
          depthCoord = c;
        } else {
          const int xd = (d > axis) ? (d - 1) : d;
          xOffset += c * shXStride[xd];
        }
      }
    } else {
      LongType q = i;
      for (int d = zRank - 1; d >= 0; --d) {
        const LongType dim = shZShape[d];
        const LongType next = q / dim;
        const LongType c = q - next * dim;
        q = next;
        if (!zDenseC) zOffset += c * shZStride[d];
        if (d == axis) {
          depthCoord = c;
        } else {
          const int xd = (d > axis) ? (d - 1) : d;
          xOffset += c * shXStride[xd];
        }
      }
    }

    const LongType idx = sd::sd_cast<X, LongType>(x[xOffset]);
    z[zOffset] = (depthCoord == idx) ? on : off;
  }
}


///////////////////////////////////////////////////////////////////
template <typename Y>
static void onehotCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                               const cudaStream_t *stream, const void *vx, const LongType *xShapeInfo, void *vz,
                               const LongType *zShapeInfo, const LongType axis, const LongType depth,
                               const double on, const double off) {
  onehotCuda<LongType, Y><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vz, zShapeInfo, axis,
                                                                                  depth, static_cast<Y>(on),
                                                                                  static_cast<Y>(off));
  sd::DebugHelper::checkErrorCode(const_cast<cudaStream_t *>(stream), "onehotCuda failed");
}

///////////////////////////////////////////////////////////////////
void onehot(const LaunchContext *context, NDArray *indices, NDArray *output, const LongType axis,
            const LongType depth, const double on, const double off) {
  const auto zType = output->dataType();

  // onehotCuda converts indices to LongType via sd_cast<X, LongType>; pre-casting
  // non-INT64 indices via NDArray::cast (same saturating sd_cast rule) cuts 169 -> 13
  // CUDA kernel instantiations with zero-copy on INT64 indices.
  std::unique_ptr<NDArray> castedIndices;
  NDArray *idxSrc = indices;
  if (indices->dataType() != DataType::INT64) {
    castedIndices.reset(indices->cast(DataType::INT64));
    idxSrc = castedIndices.get();
  }

  dim3 oneHotLaunch = oneHotDims(output->lengthOf(), output->rankOf(), sizeof(decltype(*output->shapeInfo())));

  NDArray::prepareSpecialUse({output}, {idxSrc});
  BUILD_SINGLE_SELECTOR(
      zType, onehotCudaLauncher,
      (oneHotLaunch.y, oneHotLaunch.x, oneHotLaunch.z, context->getCudaStream(), idxSrc->specialBuffer(),
       idxSrc->specialShapeInfo(), output->specialBuffer(), output->specialShapeInfo(), axis, depth, on, off),
      SD_COMMON_TYPES);
  NDArray::registerSpecialUse({output}, {idxSrc});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
