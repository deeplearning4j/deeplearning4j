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
// @author raver119@gmail.com
// @author Yurii Shyrma, created on 15.11.2018
//
#include <loops/special_kernels.h>

    namespace sd {

  // Gather-family index contract (identical to the CPU legacy pullRowsGeneric in
  // legacy/cpu/NativeOps.cpp and the Vulkan legacy_pull_rows lowering): every pull
  // id is clamped into [0, numInputTads - 1]; negative ids are NOT wrapped. The
  // host launcher never launches with numInputTads < 1. `indexes` may be any
  // (offset/stepped) INT64 view: the special buffer is already shifted and the
  // id offset is derived from indexShapeInfo's strides.
  template <typename T>
  SD_DEVICE void pullRowsKernel(
      void* vx,
      void* vz,
      LongType len,
      LongType* indexes,
      const LongType* indexShapeInfo,
      LongType numInputTads,
      LongType* tadShapeInfo,
      LongType* tadOffsets,
      LongType* zTadShapeInfo,
      LongType* zTadOffsets) {

    auto x = reinterpret_cast<T*>(vx);
    auto z = reinterpret_cast<T*>(vz);

    __shared__ int tadRank;
    __shared__ const sd::LongType* tadShapePtr;
    __shared__ const sd::LongType* tadStridePtr;
    __shared__ int zTadRank;
    __shared__ const sd::LongType* zTadShapePtr;
    __shared__ const sd::LongType* zTadStridePtr;
    __shared__ sd::LongType tadLen;

    if (threadIdx.x == 0) {
      tadRank       = shape::rank(tadShapeInfo);
      tadShapePtr   = shape::shapeOf(tadShapeInfo);
      tadStridePtr  = shape::stride(tadShapeInfo);

      zTadRank      = shape::rank(zTadShapeInfo);
      zTadShapePtr  = shape::shapeOf(zTadShapeInfo);
      zTadStridePtr = shape::stride(zTadShapeInfo);

      tadLen        = shape::length(tadShapeInfo);
    }
    __syncthreads();

    // Each block handles some subset of the total 'len' (the number of TAD pulls);
    // the loop bound is block-uniform.
    for (sd::LongType pull = blockIdx.x; pull < len; pull += gridDim.x) {
      const sd::LongType indexRank = shape::rank(indexShapeInfo);
      const sd::LongType* indexShape = shape::shapeOf(indexShapeInfo);
      const sd::LongType* indexStride = shape::stride(indexShapeInfo);
      sd::LongType indexCoords[SD_MAX_RANK];
      sd::LongType indexOffset;
      INDEX2COORDS(pull, indexRank, indexShape, indexCoords);
      COORDS2INDEX(indexRank, indexStride, indexCoords, indexOffset);
      sd::LongType sourceTad = indexes[indexOffset];
      if (sourceTad < 0) sourceTad = 0;
      if (sourceTad >= numInputTads) sourceTad = numInputTads - 1;
      const auto xTadOffset = tadOffsets[sourceTad];
      const auto zTadOffset = zTadOffsets[pull];

      auto rX = x + xTadOffset;
      auto rZ = z + zTadOffset;

      for (sd::LongType i = threadIdx.x; i < tadLen; i += blockDim.x) {
        sd::LongType xCoords[SD_MAX_RANK];
        sd::LongType zCoords[SD_MAX_RANK];
        sd::LongType xOffset;
        sd::LongType zOffset;

        INDEX2COORDS(i, tadRank, tadShapePtr, xCoords);
        COORDS2INDEX(tadRank, tadStridePtr, xCoords, xOffset);

        INDEX2COORDS(i, zTadRank, zTadShapePtr, zCoords);
        COORDS2INDEX(zTadRank, zTadStridePtr, zCoords, zOffset);

        rZ[zOffset] = rX[xOffset];
      }
    }
  }

  template <typename T>
  SD_KERNEL SD_INLINE void execPullRowsKernel(
      void* vx,
      void* vz,
      LongType len,
      LongType* indexes,
      const LongType* indexShapeInfo,
      LongType numInputTads,
      LongType* tadShapeInfo,
      LongType* tadOffsets,
      LongType* zTadShapeInfo,
      LongType* zTadOffsets) {

    pullRowsKernel<T>(
        vx, vz, len, indexes, indexShapeInfo, numInputTads, tadShapeInfo, tadOffsets,
        zTadShapeInfo, zTadOffsets);
  }

  template <typename T>
  SD_HOST void pullRowsKernelGeneric(
      dim3 &launchDims,
      cudaStream_t* stream,
      void* vx,
      void* vz,
      LongType len,
      LongType* indexes,
      const LongType* indexShapeInfo,
      LongType numInputTads,
      LongType* tadShapeInfo,
      LongType* tadOffsets,
      LongType* zTadShapeInfo,
      LongType* zTadOffsets) {
    // Same early-out as the CPU legacy pullRowsGeneric: no pulls, or no source
    // TAD to clamp to.
    if (len <= 0 || numInputTads <= 0) return;

    execPullRowsKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
        vx, vz, len, indexes, indexShapeInfo, numInputTads, tadShapeInfo, tadOffsets,
        zTadShapeInfo, zTadOffsets);

    // Non-blocking, capture-aware launch and execution error check on the launch stream.
    DebugHelper::checkErrorCode(stream, "pullRows(...) failed");
  }

  BUILD_SINGLE_TEMPLATE(
      void pullRowsKernelGeneric,
      (dim3 &launchDims,
       cudaStream_t* stream,
       void* vx,
       void* vz,
       sd::LongType len,
       sd::LongType* indexes,
       const sd::LongType* indexShapeInfo,
       sd::LongType numInputTads,
       sd::LongType* tadShapeInfo,
       sd::LongType* tadOffsets,
       sd::LongType* zTadShapeInfo,
       sd::LongType* zTadOffsets),
      SD_COMMON_TYPES);

}  // namespace sd
