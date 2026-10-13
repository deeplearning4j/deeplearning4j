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

#include <string>

#include "execution/cuda/LaunchDims.h"
#include "helpers/DebugHelper.h"


namespace sd {
namespace ops {
namespace helpers {

////////////////////////////////////////////////////////////////////////
// Cross-backend gather index contract (identical to helpers/cpu/gather.cpp and to gather_nd on
// CPU/CUDA): an out-of-range index is CLAMPED to [0, dim - 1], where dim is the size of the
// gathered axis (per axis, never the total input length). Negative indices are not wrapped (they
// clamp to 0); framework wrapping happens at import time. Every output element is written.
template <typename Y>
static SD_DEVICE SD_INLINE LongType clampGatherIndexDevice(const Y value, const LongType dim) {
  const LongType v = static_cast<LongType>(value);
  return v < 0 ? 0 : (v >= dim ? dim - 1 : v);
}

////////////////////////////////////////////////////////////////////////
// Rank-1 input (axis 0): every gathered slice is one element and output shape == indices shape,
// so output logical index i pairs with indices logical index i. All operands may be arbitrary
// (offset/stepped) views: special buffers are already shifted and offsets are stride-derived.
template <typename X, typename Y>
SD_KERNEL static void gatherCudaLinearKernel(const void* vx, const LongType* xShapeInfo, const void* vy,
                                             const LongType* yShapeInfo, void* vz, const LongType* zShapeInfo) {
  const X* x = reinterpret_cast<const X*>(vx);
  const Y* y = reinterpret_cast<const Y*>(vy);
  X* z = reinterpret_cast<X*>(vz);

  __shared__ LongType zLen, yRank, zRank, xDim, xStride;
  __shared__ const LongType *yShapePtr, *yStridePtr;
  __shared__ const LongType *zShapePtr, *zStridePtr;

  if (threadIdx.x == 0) {
    zLen = shape::length(zShapeInfo);
    yRank = shape::rank(yShapeInfo);
    zRank = shape::rank(zShapeInfo);

    // rank-1 input: clamp limit is the size of the (only) gathered axis
    xDim = shape::shapeOf(xShapeInfo)[0];
    xStride = shape::stride(xShapeInfo)[0];

    yShapePtr = shape::shapeOf(yShapeInfo);
    yStridePtr = shape::stride(yShapeInfo);

    zShapePtr = shape::shapeOf(zShapeInfo);
    zStridePtr = shape::stride(zShapeInfo);
  }
  __syncthreads();

  const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;

  for (LongType linearIndex = start; linearIndex < zLen; linearIndex += step) {
    LongType zOffset, yOffset;
    LongType zCoords[SD_MAX_RANK], yCoords[SD_MAX_RANK];

    INDEX2COORDS(linearIndex, zRank, zShapePtr, zCoords);
    COORDS2INDEX(zRank, zStridePtr, zCoords, zOffset);

    INDEX2COORDS(linearIndex, yRank, yShapePtr, yCoords);
    COORDS2INDEX(yRank, yStridePtr, yCoords, yOffset);

    const LongType gatherIndex = clampGatherIndexDevice<Y>(y[yOffset], xDim);
    z[zOffset] = x[gatherIndex * xStride];
  }
}


//////////////////////////////////////////////////////////////////////
// Rank >= 2 input: one block per output sub-array (grid-strided). Output sub-array i (TAD over
// every output dim except the indices dims) receives input sub-array clamp(indices[i]) (TAD over
// every input dim except the gathered axis). numInputTads == input->sizeAt(axis) is the per-axis
// clamp limit. TAD shapes/offsets are device-resident constant TAD packs; both TADs have the same
// logical shape, and each side maps the shared logical element index through its own strides.
template <typename X, typename Y>
SD_KERNEL static void gatherCuda(const LongType numOfSubArrs, const LongType numInputTads, const void* vx,
                                 const LongType* xShapeInfo, const LongType* xOffsets, const void* vy,
                                 const LongType* yShapeInfo, void* vz, const LongType* zShapeInfo,
                                 const LongType* zOffsets) {
  const Y* y = reinterpret_cast<const Y*>(vy);

  __shared__ const X* x;
  __shared__ X* z;
  __shared__ LongType tadLen, yRank, xRank, zRank;
  __shared__ const LongType *xShapePtr, *xStridePtr, *yShapePtr, *yStridePtr, *zShapePtr, *zStridePtr;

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
  }
  __syncthreads();

  // block-uniform loop bound: every thread of a block reaches the same barriers
  for (LongType subArrIndex = blockIdx.x; subArrIndex < numOfSubArrs; subArrIndex += gridDim.x) {
    if (threadIdx.x == 0) {
      LongType yOffset;
      LongType yCoords[SD_MAX_RANK];

      INDEX2COORDS(subArrIndex, yRank, yShapePtr, yCoords);
      COORDS2INDEX(yRank, yStridePtr, yCoords, yOffset);

      // index read on device and clamped per axis (never skipped)
      const LongType gatherIndex = clampGatherIndexDevice<Y>(y[yOffset], numInputTads);

      x = reinterpret_cast<const X*>(vx) + xOffsets[gatherIndex];
      z = reinterpret_cast<X*>(vz) + zOffsets[subArrIndex];
    }
    __syncthreads();

    for (LongType elementIndex = threadIdx.x; elementIndex < tadLen; elementIndex += blockDim.x) {
      LongType zOffset, xOffset;
      LongType zCoords[SD_MAX_RANK], xCoords[SD_MAX_RANK];

      INDEX2COORDS(elementIndex, zRank, zShapePtr, zCoords);
      COORDS2INDEX(zRank, zStridePtr, zCoords, zOffset);

      INDEX2COORDS(elementIndex, xRank, xShapePtr, xCoords);
      COORDS2INDEX(xRank, xStridePtr, xCoords, xOffset);

      z[zOffset] = x[xOffset];
    }
    // protect the shared x/z sub-array pointers before thread 0 rewrites them
    __syncthreads();
  }
}

//////////////////////////////////////////////////////////////////////
template <typename X, typename Y>
SD_HOST static void gatherCudaLinear(cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                     const void* vy, const LongType* yShapeInfo, void* vz,
                                     const LongType* zShapeInfo, const LongType outputLength) {
  if (outputLength <= 0) return;
  // x = min(GRID_SIZE_GATHER_LINEAR cap, ceil(len / threads)), y = threads, z = shared; every
  // value (including env overrides) is validated by getGridStrideLaunchDims. The kernel is
  // grid-strided, so any positive grid covers the whole output.
  const dim3 launchDims = getGridStrideLaunchDims("gather_linear", outputLength);
  gatherCudaLinearKernel<X, Y><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(vx, xShapeInfo, vy, yShapeInfo,
                                                                                      vz, zShapeInfo);
  if (!DebugHelper::inGraphCapture(stream)) {
    DebugHelper::checkGlobalErrorCode("gatherCudaLinearKernel failed");
  }
}

//////////////////////////////////////////////////////////////////////
template <typename X, typename Y>
SD_HOST static void gatherCudaLauncher(cudaStream_t* stream, const LongType numOfSubArrs,
                                       const LongType numInputTads, const void* vx, const LongType* xShapeInfo,
                                       const LongType* xOffsets, const void* vy, const LongType* yShapeInfo, void* vz,
                                       const LongType* zShapeInfo, const LongType* zOffsets) {
  if (numOfSubArrs <= 0) return;
  // getGatherLinear returns x = blocks (one per sub-array, capped to INT_MAX or the validated
  // GRID_SIZE_GATHER override), y = threads, z = shared; the kernel grid-strides over the rest.
  const dim3 launchDims = getGatherLinear(numOfSubArrs);
  gatherCuda<X, Y><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      numOfSubArrs, numInputTads, vx, xShapeInfo, xOffsets, vy, yShapeInfo, vz, zShapeInfo, zOffsets);
  if (!DebugHelper::inGraphCapture(stream)) {
    DebugHelper::checkGlobalErrorCode("gatherCudaLauncher failed");
  }
}

//////////////////////////////////////////////////////////////////////
void gather(LaunchContext* context, NDArray* input, NDArray* indices, NDArray* output,
            const std::vector<LongType>& intArgs) {
  const LongType inputRank = input->rankOf();
  const LongType numOfIntArgs = intArgs.size();

  LongType axis = numOfIntArgs > 0 ? intArgs[0] : 0;
  if (axis < 0) axis += inputRank;

  // Clamp limit: size of the gathered axis (for rank-1 input this equals the length).
  const LongType dimSize = input->sizeAt(axis);

  // NOTE: eager index validation (checkIndices=true) is done in the generic gather op only when
  // the indices are already host-visible; every kernel below clamps so gather stays memory-safe
  // and backend-consistent when validation is off, skipped, or the indices are device-only.

  if (indices == nullptr && numOfIntArgs == 2) {
    // Single int-arg index: a host value, so it is clamped on the host (no device read, no sync).
    // The sub-array view + assign is an on-stream device copy.
    const LongType hostIndex = intArgs[1] < 0 ? 0 : (intArgs[1] >= dimSize ? dimSize - 1 : intArgs[1]);
    NDArray* scalar = (*input)(hostIndex, {axis});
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

  if (inputRank == 1) {
    // Rank-1 input: element gather (output shape == indices shape). Routed on INPUT rank: the
    // linear kernel indexes x through its single stride and clamps to the axis size.
    BUILD_DOUBLE_SELECTOR(input->dataType(), yType, gatherCudaLinear,
                          (stream, input->specialBuffer(), input->specialShapeInfo(), yBuffer, yShapeInfo,
                           output->specialBuffer(), output->specialShapeInfo(), output->lengthOf()),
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

    BUILD_DOUBLE_SELECTOR(input->dataType(), yType, gatherCudaLauncher,
                          (stream, numIndices, dimSize, input->specialBuffer(), xTadShapeInfo, xTadOffsets, yBuffer,
                           yShapeInfo, output->specialBuffer(), zTadShapeInfo, zTadOffsets),
                          SD_COMMON_TYPES, SD_INDEXING_TYPES);
  }

  NDArray::registerSpecialUse({output}, {input, indices});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
