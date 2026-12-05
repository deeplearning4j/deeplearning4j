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

  __shared__ int xRank, yRank, zRank, maxRank, yLastDim;
  __shared__ LongType zLen, totalThreads;
  __shared__ const LongType *xShapePtr, *xStridePtr;
  __shared__ const LongType *yShapePtr, *yStridePtr;
  __shared__ const LongType *zShapePtr, *zStridePtr;

  if (threadIdx.x == 0) {
    xRank = shape::rank(xShapeInfo);
    yRank = shape::rank(yShapeInfo);
    zRank = shape::rank(zShapeInfo);
    maxRank = sd::math::sd_max<int>(yRank, sd::math::sd_max<int>(xRank, zRank));

    zLen = shape::length(zShapeInfo);
    yLastDim = shape::shapeOf(yShapeInfo)[yRank - 1];

    totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;

    xShapePtr = shape::shapeOf(xShapeInfo);
    xStridePtr = shape::stride(xShapeInfo);
    yShapePtr = shape::shapeOf(yShapeInfo);
    yStridePtr = shape::stride(yShapeInfo);
    zShapePtr = shape::shapeOf(zShapeInfo);
    zStridePtr = shape::stride(zShapeInfo);
  }
  __syncthreads();

  extern __shared__ unsigned char shmem[];
  auto coord = reinterpret_cast<LongType *>(shmem) + threadIdx.x * maxRank;

  LongType *zCoordStart, *xCoordStart;

  if (yLastDim == xRank) {
    zCoordStart = coord;
    xCoordStart = coord;
  } else if (zRank >= xRank) {
    zCoordStart = coord;
    xCoordStart = coord + zRank - xRank;
  } else {
    zCoordStart = coord + xRank - zRank;
    xCoordStart = coord;
  }

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  for (LongType i = tid; i < zLen; i += totalThreads) {
    // Compute z coordinates and offset
    INDEX2COORDS(i, zRank, zShapePtr, zCoordStart);
    LongType zOffset;
    COORDS2INDEX(zRank, zStridePtr, zCoordStart, zOffset);

    // Save and modify last y coordinate
    int coordToRestore = (yLastDim != xRank) ? static_cast<int>(zCoordStart[yRank - 1]) : 0;
    zCoordStart[yRank - 1] = 0;

    // Compute y offset
    LongType yOffset;
    COORDS2INDEX(yRank, yStridePtr, zCoordStart, yOffset);

    // Restore z coordinate
    if (yLastDim != xRank) zCoordStart[yRank - 1] = coordToRestore;

    // ADR 0128: an out-of-range coordinate (negative, or >= the size of the dimension it indexes)
    // zero-fills the WHOLE gathered slice for this output element -- never clamped to the nearest
    // valid element, and no input read happens once any coordinate of the tuple is out of range.
    // With a status record the first out-of-range coordinate is also recorded (the first claim wins).
    bool outOfRange = false;
    for (LongType j = 0; j < yLastDim; ++j) {
      const LongType idx = y[yOffset + j * yStridePtr[yRank - 1]];
      if (idx < 0 || idx >= xShapePtr[j]) {
        if (status != nullptr) recordKernelStatus(status, KERNEL_STATUS_GATHER_ND_INDEX, idx, xShapePtr[j]);
        outOfRange = true;
        break;
      }
      xCoordStart[j] = idx;
    }

    if (outOfRange) {
      z[zOffset] = static_cast<X>(0);
      continue;
    }

    // Compute x offset
    LongType xOffset;
    COORDS2INDEX(xRank, xStridePtr, xCoordStart, xOffset);

    // Assign value to z
    z[zOffset] = x[xOffset];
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
