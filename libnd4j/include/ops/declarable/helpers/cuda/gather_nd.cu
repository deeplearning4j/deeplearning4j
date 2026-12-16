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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 20.04.2018
//

#include <array/NDArrayFactory.h>
#include <array/ResultSet.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>

#include <execution/KernelStatusRecord.h>
#include <ops/declarable/helpers/transforms.h>

#include <numeric>

#include "execution/cuda/LaunchDims.h"
#include "gather_index_cast.cuh"


namespace sd {
namespace ops {
namespace helpers {
///////////////////////////////////////////////////////////////////
// x - input, y - indices, z - output; status - the device's KernelStatusRecord when the op was asked
// to check its indices (checkIndices), else nullptr
template <typename X, typename Y>
SD_KERNEL static void gatherNDCuda(const void *vx, const LongType *xShapeInfo, const void *vy,
                                   const LongType *yShapeInfo, void *vz, const LongType *zShapeInfo,
                                   int32_t *status) {
  const auto x = reinterpret_cast<const X *>(vx);
  const auto y = reinterpret_cast<const Y *>(vy);
  auto z = reinterpret_cast<X *>(vz);

  __shared__ int xRank, yRank, zRank, yPrefixRank, yLastDim;
  __shared__ LongType zLen, totalThreads, yLastStride;
  __shared__ LongType shXShape[SD_MAX_RANK], shXStride[SD_MAX_RANK];
  __shared__ LongType shYStride[SD_MAX_RANK];
  __shared__ LongType shZShape[SD_MAX_RANK], shZStride[SD_MAX_RANK];
  __shared__ bool zDenseC;

  if (threadIdx.x == 0) {
    xRank = shape::rank(xShapeInfo);
    yRank = shape::rank(yShapeInfo);
    zRank = shape::rank(zShapeInfo);
    yPrefixRank = yRank - 1;

    zLen = shape::length(zShapeInfo);
    totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;

    const LongType *xShapePtr = shape::shapeOf(xShapeInfo);
    const LongType *xStridePtr = shape::stride(xShapeInfo);
    const LongType *yShapePtr = shape::shapeOf(yShapeInfo);
    const LongType *yStridePtr = shape::stride(yShapeInfo);
    const LongType *zShapePtr = shape::shapeOf(zShapeInfo);
    const LongType *zStridePtr = shape::stride(zShapeInfo);

    yLastDim = static_cast<int>(yShapePtr[yRank - 1]);
    yLastStride = yStridePtr[yRank - 1];

    for (int d = 0; d < xRank; ++d) {
      shXShape[d] = xShapePtr[d];
      shXStride[d] = xStridePtr[d];
    }
    for (int d = 0; d < yPrefixRank; ++d) {
      shYStride[d] = yStridePtr[d];
    }
    LongType expected = 1;
    bool dense = true;
    for (int d = zRank - 1; d >= 0; --d) {
      shZShape[d] = zShapePtr[d];
      shZStride[d] = zStridePtr[d];
      if (shZShape[d] > 1 && shZStride[d] != expected) dense = false;
      expected *= shZShape[d];
    }
    zDenseC = dense;
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool useU32 = (zLen <= 0xFFFFFFFFLL);

  for (LongType i = tid; i < zLen; i += totalThreads) {
    LongType zOffset = zDenseC ? i : 0;
    LongType yOffset = 0;
    LongType xTailOffset = 0;

    if (useU32) {
      uint32_t q = static_cast<uint32_t>(i);
      for (int d = zRank - 1; d >= yPrefixRank; --d) {
        const uint32_t dim = static_cast<uint32_t>(shZShape[d]);
        const uint32_t next = q / dim;
        const LongType c = static_cast<LongType>(q - next * dim);
        q = next;
        if (!zDenseC) zOffset += c * shZStride[d];
        xTailOffset += c * shXStride[d - yPrefixRank + yLastDim];
      }
      for (int d = yPrefixRank - 1; d >= 0; --d) {
        const uint32_t dim = static_cast<uint32_t>(shZShape[d]);
        const uint32_t next = q / dim;
        const LongType c = static_cast<LongType>(q - next * dim);
        q = next;
        if (!zDenseC) zOffset += c * shZStride[d];
        yOffset += c * shYStride[d];
      }
    } else {
      LongType q = i;
      for (int d = zRank - 1; d >= yPrefixRank; --d) {
        const LongType dim = shZShape[d];
        const LongType next = q / dim;
        const LongType c = q - next * dim;
        q = next;
        if (!zDenseC) zOffset += c * shZStride[d];
        xTailOffset += c * shXStride[d - yPrefixRank + yLastDim];
      }
      for (int d = yPrefixRank - 1; d >= 0; --d) {
        const LongType dim = shZShape[d];
        const LongType next = q / dim;
        const LongType c = q - next * dim;
        q = next;
        if (!zDenseC) zOffset += c * shZStride[d];
        yOffset += c * shYStride[d];
      }
    }

    // ADR 0128: an out-of-range coordinate zero-fills the whole gathered slice; never clamps.
    LongType xOffset = xTailOffset;
    bool outOfRange = false;
    for (int j = 0; j < yLastDim; ++j) {
      const LongType idx = static_cast<LongType>(y[yOffset + j * yLastStride]);
      if (idx < 0 || idx >= shXShape[j]) {
        if (status != nullptr) recordKernelStatus(status, KERNEL_STATUS_GATHER_ND_INDEX, idx, shXShape[j]);
        outOfRange = true;
        break;
      }
      xOffset += idx * shXStride[j];
    }

    z[zOffset] = outOfRange ? static_cast<X>(0) : x[xOffset];
  }
}

///////////////////////////////////////////////////////////////////
template <typename X, typename Y>
static void gatherNDCudaLauncher(const unsigned int blocksPerGrid, const unsigned int threadsPerBlock,
                                 const unsigned int sharedMem, cudaStream_t *stream, const void *vx,
                                 const LongType *xShapeInfo, const void *vy, const LongType *yShapeInfo, void *vz,
                                 const LongType *zShapeInfo, int32_t *status) {
  gatherNDCuda<X, Y>
      <<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vy, yShapeInfo, vz, zShapeInfo, status);
  // capture-aware sticky launch-error check; the gather stays asynchronous on the op stream
  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("gatherNDCuda failed");
  }
}

///////////////////////////////////////////////////////////////////
void gatherND(LaunchContext *context, NDArray &input, NDArray &indices, NDArray &output, const bool checkIndices) {
  // Early return if output or indices is empty - no work to do
  // Note: scalars have lengthOf() == 1, so this won't affect scalar inputs/outputs
  if (output.isEmpty()) {
    return;
  }
  if (indices.isEmpty()) {
    return;
  }

  const int maxRank = sd::math::sd_max<int>(indices.rankOf(), sd::math::sd_max<int>(input.rankOf(), output.rankOf()));


  // x = blocks, y = threads, z = dynamic shared memory (validated, see LaunchDims getGatherNd)
  const dim3 gatherNdDims = getGatherNd(output.lengthOf(), maxRank);
  const auto xType = input.dataType();

  // gather_nd declares its indices as every integer dtype (ALL_INTS). INT32/INT64 run in place;
  // INT8/UINT8/INT16/UINT16/UINT32/UINT64 are widened on device, on the op stream, to a dense
  // C-order INT64 temporary (gatherResolveDeviceIndices: static_cast<LongType> semantics, so a
  // uint64 above INT64_MAX becomes negative and zero-fills the slice below per ADR 0128, exactly
  // as on CPU). The temporary is stream-ordered and owned by `manager`, which outlives the
  // launch: no sync.
  // checkIndices arms the kernel with the device's record whatever the indices' residency, so a
  // kernel captured over host-actual indices still records a device-written out-of-range coordinate
  // on a later replay (KERNEL_STATUS_GATHER_ND_INDEX). The device's record exists from its first
  // LaunchContext::defaultContext(), so this allocates nothing (and never under capture).
  int32_t* status = checkIndices ? kernelStatusDeviceWords(context) : nullptr;
  // Host-actual indices were checked by the generic op over the same values: nothing to publish.
  const bool indicesHostChecked = indices.isActualOnHostSide();
  NDArray::prepareSpecialUse({&output}, {&input, &indices});
  PointersManager manager(context, "gatherND");
  const void* yBuffer = nullptr;
  const LongType* yShapeInfo = nullptr;
  DataType yType = indices.dataType();
  gatherResolveDeviceIndices(context, manager, &indices, yBuffer, yShapeInfo, yType, "gather_nd");
  BUILD_DOUBLE_SELECTOR(xType, yType, gatherNDCudaLauncher,
                        (gatherNdDims.x, gatherNdDims.y, gatherNdDims.z, context->getCudaStream(), input.specialBuffer(),
                         input.specialShapeInfo(), yBuffer, yShapeInfo, output.specialBuffer(),
                         output.specialShapeInfo(), status),
                        SD_COMMON_TYPES, SD_INDEXING_TYPES);
  NDArray::registerSpecialUse({&output}, {&input, &indices});
  // No host wait: a recorded coordinate reaches the host mirror asynchronously. publishKernelStatus
  // skips itself under capture; a replay publishes at the plan exit.
  if (status != nullptr && !indicesHostChecked) {
    publishKernelStatus(context, static_cast<void*>(context->getCudaStream()));
  }
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
