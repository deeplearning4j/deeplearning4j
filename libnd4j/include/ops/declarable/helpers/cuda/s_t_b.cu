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
// Created by raver119 on 19.01.18.
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/s_t_b.h>

#include "execution/cuda/LaunchDims.h"


namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL static void batchToSpaceCuda(const void* vx, const LongType* xShapeInfo, void* vz,
                                       const LongType* zShapeInfo, const LongType cropBottom,
                                       const LongType cropLeft) {
  const auto x = reinterpret_cast<const T*>(vx);
  auto z = reinterpret_cast<T*>(vz);

  __shared__ int rank;
  __shared__ LongType zLen, xCropBase;
  __shared__ bool zDenseC;
  __shared__ LongType shZShape[SD_MAX_RANK];
  __shared__ LongType shZStride[SD_MAX_RANK];
  __shared__ LongType shXStride[SD_MAX_RANK];

  if (threadIdx.x == 0) {
    rank = static_cast<int>(shape::rank(zShapeInfo));
    zLen = shape::length(zShapeInfo);
    const LongType* xStride = shape::stride(xShapeInfo);
    const LongType* zShape = shape::shapeOf(zShapeInfo);
    const LongType* zStride = shape::stride(zShapeInfo);
    for (int d = 0; d < rank; ++d) {
      shZShape[d] = zShape[d];
      shZStride[d] = zStride[d];
      shXStride[d] = xStride[d];
    }
    xCropBase = (rank > 1 ? cropBottom * xStride[1] : 0) + (rank > 2 ? cropLeft * xStride[2] : 0);
    zDenseC = shape::isDenseRowMajor(zShapeInfo);
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  const T* xCropped = x + xCropBase;

  if (zLen <= 0xFFFFFFFFLL) {
    for (LongType i = tid; i < zLen; i += step) {
      uint32_t rem = static_cast<uint32_t>(i);
      LongType zOffset = zDenseC ? i : 0;
      LongType xOffset = 0;
      for (int d = rank - 1; d >= 0; --d) {
        const uint32_t dim = static_cast<uint32_t>(shZShape[d]);
        const uint32_t c = rem % dim;
        rem /= dim;
        const LongType cl = static_cast<LongType>(c);
        if (!zDenseC) zOffset += cl * shZStride[d];
        xOffset += cl * shXStride[d];
      }
      z[zOffset] = xCropped[xOffset];
    }
  } else {
    for (LongType i = tid; i < zLen; i += step) {
      LongType rem = i;
      LongType zOffset = zDenseC ? i : 0;
      LongType xOffset = 0;
      for (int d = rank - 1; d >= 0; --d) {
        const LongType dim = shZShape[d];
        const LongType c = rem % dim;
        rem /= dim;
        if (!zDenseC) zOffset += c * shZStride[d];
        xOffset += c * shXStride[d];
      }
      z[zOffset] = xCropped[xOffset];
    }
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
static void batchToSpaceCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                     const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                     void* vz, const LongType* zShapeInfo, const LongType cropBottom,
                                     const LongType cropLeft) {
  batchToSpaceCuda<T>
      <<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vz, zShapeInfo, cropBottom, cropLeft);
  if (!sd::DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t *>(stream))) {
    sd::DebugHelper::checkGlobalErrorCode("batchToSpaceCuda failed");
  }
}
BUILD_SINGLE_TEMPLATE( void batchToSpaceCudaLauncher,
                      (const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                       const cudaStream_t* stream, const void* vx, const sd::LongType* xShapeInfo, void* vz,
                       const sd::LongType* zShapeInfo, const sd::LongType cropBottom, const sd::LongType cropLeft),
                      SD_COMMON_TYPES);

///////////////////////////////////////////////////////////////////
void batchToSpace(sd::LaunchContext* context, NDArray input, NDArray& output,
                  const sd::LongType cropBottom, const sd::LongType cropTop, const sd::LongType cropLeft,
                  const sd::LongType cropRight, const sd::LongType blockSize) {
  // [bS*blockSize*blockSize, H/blockSize, W/blockSize, iC] is rearranged/permuted to [bS, oH, oW, iC]
  // oH = H - cropTop  - cropBottom
  // oW = W - cropLeft - cropRight

  // Registry key "batch_to_space": GRID = cap on the blocks (the kernel grid-strides), BLOCK = threads per block (each owns rank
  // coordinates in dynamic shared), SHARED = slack added to BLOCK * sizeof(LongType) * rank. Validated before any temporary is
  // created and before the bracket below opens; only the copy branch launches.
  dim3 launchDims(0, 0, 0);
  int sharedMem = 0;
  if (input.lengthOf() != output.lengthOf()) {
    launchDims = getGridStrideLaunchDims("batch_to_space", output.lengthOf());
    const size_t sharedBytes = static_cast<size_t>(launchDims.y) * sizeof(LongType) * output.rankOf() + launchDims.z;
    if (sharedBytes > 48 * 1024) {
      THROW_EXCEPTION("batch_to_space: BLOCK_SIZE * 8 * rank + SHARED_MEM_SIZE exceeds 48 KiB of dynamic shared memory");
    }
    sharedMem = static_cast<int>(sharedBytes);
  }

  std::vector<sd::LongType> rearrShape =  {blockSize, blockSize, output.sizeAt(0), input.sizeAt(1), input.sizeAt(2), input.sizeAt(3)};
  auto inputRearranged0 = input.reshape('c', rearrShape,false);
  inputRearranged0->permutei({2, 3, 0, 4, 1, 5}, false, false);

  if (input.lengthOf() == output.lengthOf()) {
    output.assign(inputRearranged0);
  } else {
    std::vector<sd::LongType> outputShape =  {output.sizeAt(0), input.sizeAt(1) * blockSize, input.sizeAt(2) * blockSize, input.sizeAt(3)};
    auto inputRearranged1 = inputRearranged0->reshape('c', outputShape);

    const int threadsPerBlock = static_cast<int>(launchDims.y);
    const int blocksPerGrid = static_cast<int>(launchDims.x);

    NDArray::prepareSpecialUse({&output}, {inputRearranged1});
    BUILD_SINGLE_SELECTOR(
        input.dataType(), batchToSpaceCudaLauncher,
        (blocksPerGrid, threadsPerBlock, sharedMem, context->getCudaStream(), inputRearranged1->specialBuffer(),
         inputRearranged1->specialShapeInfo(), output.specialBuffer(), output.specialShapeInfo(), cropBottom, cropLeft),
        SD_COMMON_TYPES);
    NDArray::registerSpecialUse({&output}, {inputRearranged1});

    // Device frees of the rearranged arrays are ordered after the kernel (DataBuffer free ordering).
    delete inputRearranged1;
  }
  delete inputRearranged0;
}

///////////////////////////////////////////////////////////////////
template <typename X, typename Y>
SD_KERNEL static void batchToSpaceNDCuda(const void* vx, const LongType* xShapeInfo, const void* vy,
                                         const LongType* yShapeInfo, void* vz, const LongType* zShapeInfo,
                                         const LongType numOfSpatialDims) {
  // x - input, y - crop, z - output

  const auto x = reinterpret_cast<const X*>(vx);
  const auto y = reinterpret_cast<const Y*>(vy);
  auto z = reinterpret_cast<X*>(vz);

  __shared__ int rank;
  __shared__ LongType zLen, xCropBase;
  __shared__ bool zDenseC;
  __shared__ LongType shZShape[SD_MAX_RANK];
  __shared__ LongType shZStride[SD_MAX_RANK];
  __shared__ LongType shXStride[SD_MAX_RANK];

  if (threadIdx.x == 0) {
    rank = static_cast<int>(shape::rank(zShapeInfo));
    zLen = shape::length(zShapeInfo);
    const LongType* xStride = shape::stride(xShapeInfo);
    const LongType* zShape = shape::shapeOf(zShapeInfo);
    const LongType* zStride = shape::stride(zShapeInfo);
    for (int d = 0; d < rank; ++d) {
      shZShape[d] = zShape[d];
      shZStride[d] = zStride[d];
      shXStride[d] = xStride[d];
    }
    const LongType yStride0 = yShapeInfo[3];
    LongType cropOff = 0;
    for (LongType j = 1; j <= numOfSpatialDims; ++j) {
      cropOff += static_cast<LongType>(y[(j - 1) * yStride0]) * xStride[j];
    }
    xCropBase = cropOff;
    zDenseC = shape::isDenseRowMajor(zShapeInfo);
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  const X* xCropped = x + xCropBase;

  if (zLen <= 0xFFFFFFFFLL) {
    for (LongType i = tid; i < zLen; i += step) {
      uint32_t rem = static_cast<uint32_t>(i);
      LongType zOffset = zDenseC ? i : 0;
      LongType xOffset = 0;
      for (int d = rank - 1; d >= 0; --d) {
        const uint32_t dim = static_cast<uint32_t>(shZShape[d]);
        const uint32_t c = rem % dim;
        rem /= dim;
        const LongType cl = static_cast<LongType>(c);
        if (!zDenseC) zOffset += cl * shZStride[d];
        xOffset += cl * shXStride[d];
      }
      z[zOffset] = xCropped[xOffset];
    }
  } else {
    for (LongType i = tid; i < zLen; i += step) {
      LongType rem = i;
      LongType zOffset = zDenseC ? i : 0;
      LongType xOffset = 0;
      for (int d = rank - 1; d >= 0; --d) {
        const LongType dim = shZShape[d];
        const LongType c = rem % dim;
        rem /= dim;
        if (!zDenseC) zOffset += c * shZStride[d];
        xOffset += c * shXStride[d];
      }
      z[zOffset] = xCropped[xOffset];
    }
  }
}


///////////////////////////////////////////////////////////////////
template <typename X, typename Y>
static void batchToSpaceNDCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                       const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                       const void* vy, const LongType* yShapeInfo, void* vz,
                                       const LongType* zShapeInfo, const LongType numOfSpatialDims) {
  batchToSpaceNDCuda<X, Y><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vy, yShapeInfo, vz,
                                                                                   zShapeInfo, numOfSpatialDims);
  if (!sd::DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t *>(stream))) {
    sd::DebugHelper::checkGlobalErrorCode("batchToSpaceNDCuda failed");
  }

}
BUILD_DOUBLE_TEMPLATE( void batchToSpaceNDCudaLauncher,
                      (const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                       const cudaStream_t* stream, const void* vx, const sd::LongType* xShapeInfo, const void* vy,
                       const sd::LongType* yShapeInfo, void* vz, const sd::LongType* zShapeInfo,
                       const sd::LongType numOfSpatialDims),
                      SD_COMMON_TYPES, SD_INTEGER_TYPES);

//////////////////////////////////////////////////////////////////////////
void batchToSpaceND(sd::LaunchContext* context, NDArray& input, NDArray& blockShape, NDArray& crop,
                    NDArray& output) {
  // 4D example, numOfSpatialDims = 2 - two spatial dimensions
  // [bS*blockShape[0]*blockShape[1], iH, iW, iC] is rearranged/permuted to [bS, iH*blockShape[0] - cropTop  -
  // cropBottom, iW*blockShape[1] - cropLeft - cropRight, iC]

  const LongType rank = input.rankOf();
  const LongType numOfSpatialDims = blockShape.sizeAt(0);

  //*** construct reshaping std::vector for first reshape of input array ***//

  std::vector<LongType> temp(numOfSpatialDims + rank);

  int i;
  for (i = 0; i < numOfSpatialDims; ++i) temp[i] = blockShape.e<LongType>(i);
  temp[i++] = output.sizeAt(0);
  for (int j = 1; j < rank; ++i, ++j) temp[i] = input.sizeAt(j);

  auto inputRearranged0 = input.reshape('c', temp);

  //*** construct permuting std::vector for permutation of input array ***//

  temp[0] = numOfSpatialDims;

  for (i = 1; i <= numOfSpatialDims; ++i) {
    temp[2 * i - 1] = numOfSpatialDims + i;
    temp[2 * i] = i - 1;
  }
  for (i = 2 * numOfSpatialDims + 1; i < temp.size(); ++i) temp[i] = i;

  inputRearranged0->permutei(temp, 0, false);

  if (input.lengthOf() == output.lengthOf()) {
    output.assign(inputRearranged0);
  } else {
    //*** construct reshaping std::vector for second reshape of input array ***//

    temp.resize(rank);

    temp[0] = output.sizeAt(0);

    for (i = 1; i < rank; ++i)
      temp[i] = (i <= numOfSpatialDims) ? input.sizeAt(i) * blockShape.e<LongType>(i - 1) : input.sizeAt(i);

    auto inputRearranged1 = inputRearranged0->reshape('c', temp);

    dim3 launchDims = batchToSpaceNdLaunch(output.lengthOf(),output.rankOf());

    NDArray::prepareSpecialUse({&output}, {inputRearranged1, &crop});
    BUILD_DOUBLE_SELECTOR(
        input.dataType(), crop.dataType(), batchToSpaceNDCudaLauncher,
        (launchDims.y, launchDims.x, launchDims.z, context->getCudaStream(), inputRearranged1->specialBuffer(),
         inputRearranged1->specialShapeInfo(), crop.specialBuffer(), crop.specialShapeInfo(), output.specialBuffer(),
         output.specialShapeInfo(), numOfSpatialDims),
        SD_COMMON_TYPES, SD_INTEGER_TYPES);
    NDArray::registerSpecialUse({&output}, {inputRearranged1, &crop});

    // Device frees of the rearranged arrays are ordered after the kernel (DataBuffer free ordering).
    delete inputRearranged1;
  }
  delete inputRearranged0;
}

///////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL static void spaceToBatchCuda(const void* vx, const LongType* xShapeInfo, void* vz,
                                       const LongType* zShapeInfo, const LongType padBottom,
                                       const LongType padTop, const LongType padLeft,
                                       const LongType padRight) {
  // input [bS, H * blockSize - padBottom - padTop, W * blockSize - padLeft - padRight, iC]
  // output [bs, H * blockSize, W * blockSize, iC]

  // if (padTop = padBottom = padRight = padLeft = 0) shapes are the same
  // else:
  // iH -> [padBottom, oH - padTop]
  // iW -> [padLeft,   oW - padRight]
  // zLen > xLen

  const auto x = reinterpret_cast<const T*>(vx);
  auto z = reinterpret_cast<T*>(vz);

  __shared__ int rank;
  __shared__ LongType zLen, hEnd, wEnd;
  __shared__ bool zDenseC;
  __shared__ LongType shZShape[SD_MAX_RANK];
  __shared__ LongType shZStride[SD_MAX_RANK];
  __shared__ LongType shXStride[SD_MAX_RANK];

  if (threadIdx.x == 0) {
    rank = static_cast<int>(shape::rank(zShapeInfo));
    zLen = shape::length(zShapeInfo);
    const LongType* zShape = shape::shapeOf(zShapeInfo);
    const LongType* zStride = shape::stride(zShapeInfo);
    const LongType* xStride = shape::stride(xShapeInfo);
    for (int d = 0; d < rank; ++d) {
      shZShape[d] = zShape[d];
      shZStride[d] = zStride[d];
      shXStride[d] = xStride[d];
    }
    hEnd = zShapeInfo[2] - padTop;
    wEnd = zShapeInfo[3] - padRight;
    zDenseC = shape::isDenseRowMajor(zShapeInfo);
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  const T zero = static_cast<T>(0.f);

  if (rank == 4) {
    const LongType d1 = shZShape[1], d2 = shZShape[2], d3 = shZShape[3];
    const LongType zs0 = shZStride[0], zs1 = shZStride[1], zs2 = shZStride[2], zs3 = shZStride[3];
    const LongType xs0 = shXStride[0], xs1 = shXStride[1], xs2 = shXStride[2], xs3 = shXStride[3];
    if (zLen <= 0xFFFFFFFFLL) {
      const uint32_t ud1 = static_cast<uint32_t>(d1);
      const uint32_t ud2 = static_cast<uint32_t>(d2);
      const uint32_t ud3 = static_cast<uint32_t>(d3);
      for (LongType i = tid; i < zLen; i += step) {
        uint32_t rem = static_cast<uint32_t>(i);
        const LongType c3 = static_cast<LongType>(rem % ud3); rem /= ud3;
        const LongType c2 = static_cast<LongType>(rem % ud2); rem /= ud2;
        const LongType c1 = static_cast<LongType>(rem % ud1);
        const LongType c0 = static_cast<LongType>(rem / ud1);
        const LongType zOffset = zDenseC ? i : (c0 * zs0 + c1 * zs1 + c2 * zs2 + c3 * zs3);
        if (c1 >= padBottom && c1 < hEnd && c2 >= padLeft && c2 < wEnd) {
          const LongType xOffset = c0 * xs0 + (c1 - padBottom) * xs1 + (c2 - padLeft) * xs2 + c3 * xs3;
          z[zOffset] = x[xOffset];
        } else {
          z[zOffset] = zero;
        }
      }
    } else {
      for (LongType i = tid; i < zLen; i += step) {
        LongType rem = i;
        const LongType c3 = rem % d3; rem /= d3;
        const LongType c2 = rem % d2; rem /= d2;
        const LongType c1 = rem % d1;
        const LongType c0 = rem / d1;
        const LongType zOffset = zDenseC ? i : (c0 * zs0 + c1 * zs1 + c2 * zs2 + c3 * zs3);
        if (c1 >= padBottom && c1 < hEnd && c2 >= padLeft && c2 < wEnd) {
          const LongType xOffset = c0 * xs0 + (c1 - padBottom) * xs1 + (c2 - padLeft) * xs2 + c3 * xs3;
          z[zOffset] = x[xOffset];
        } else {
          z[zOffset] = zero;
        }
      }
    }
    return;
  }

  for (LongType i = tid; i < zLen; i += step) {
    LongType rem = i;
    LongType zOffset = zDenseC ? i : 0;
    LongType xOffset = 0;
    bool within = true;
    for (int d = rank - 1; d >= 0; --d) {
      const LongType dim = shZShape[d];
      const LongType c = rem % dim;
      rem /= dim;
      if (!zDenseC) zOffset += c * shZStride[d];
      if (d == 1) {
        if (c < padBottom || c >= hEnd) within = false;
        else xOffset += (c - padBottom) * shXStride[d];
      } else if (d == 2) {
        if (c < padLeft || c >= wEnd) within = false;
        else xOffset += (c - padLeft) * shXStride[d];
      } else {
        xOffset += c * shXStride[d];
      }
    }
    z[zOffset] = within ? x[xOffset] : zero;
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
static void spaceToBatchCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                     const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                     void* vz, const LongType* zShapeInfo, const LongType padBottom,
                                     const LongType padTop, const LongType padLeft, const LongType padRight) {
  spaceToBatchCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vz, zShapeInfo, padBottom,
                                                                              padTop, padLeft, padRight);
  if (!sd::DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t *>(stream))) {
    sd::DebugHelper::checkGlobalErrorCode("spaceToBatchCudaLauncher failed");
  }

}
BUILD_SINGLE_TEMPLATE( void spaceToBatchCudaLauncher,
                      (const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                       const cudaStream_t* stream, const void* vx, const sd::LongType* xShapeInfo, void* vz,
                       const sd::LongType* zShapeInfo, const sd::LongType padBottom, const sd::LongType padTop,
                       const sd::LongType padLeft, const sd::LongType padRight),
                      SD_COMMON_TYPES);

///////////////////////////////////////////////////////////////////
void spaceToBatch(LaunchContext* context, NDArray& input, NDArray& output, const LongType padBottom,
                  const LongType padTop, const LongType padLeft, const LongType padRight,
                  const LongType blockSize) {
  // [bS, iH, iW, iC] is rearranged/permuted to [bS*blockSize*blockSize, (iH + padBottom + padTop)/blockSize, (iW +
  // padLeft + padRight)/blockSize, iC]

  std::vector<sd::LongType> outputShape = {blockSize, blockSize, input.sizeAt(0), output.sizeAt(1), output.sizeAt(2), input.sizeAt(3)};
  auto outputRearranged0 = output.reshape('c', outputShape,
      false);
  outputRearranged0->permutei({2, 3, 0, 4, 1, 5}, false, false);

  if (input.lengthOf() == output.lengthOf()) {
    outputRearranged0->assign(&input);
  } else {
    std::vector<sd::LongType> outReArrShape =  {input.sizeAt(0), output.sizeAt(1) * blockSize, output.sizeAt(2) * blockSize, input.sizeAt(3)};
    auto outputRearranged1 = outputRearranged0->reshape('c', outReArrShape, false);


    dim3 launchDims = spaceToBatchLaunch(output.lengthOf(),output.rankOf());

    NDArray::prepareSpecialUse({outputRearranged1}, {&input});
    BUILD_SINGLE_SELECTOR(input.dataType(), spaceToBatchCudaLauncher,
                          (launchDims.y,launchDims.x,launchDims.z, context->getCudaStream(), input.specialBuffer(),
                           input.specialShapeInfo(), outputRearranged1->specialBuffer(),
                           outputRearranged1->specialShapeInfo(), padBottom, padTop, padLeft, padRight),
                          SD_COMMON_TYPES);
    NDArray::registerSpecialUse({outputRearranged1}, {&input});

    if (output.specialBuffer() != outputRearranged1->specialBuffer()) outputRearranged0->assign(outputRearranged1);
    delete outputRearranged1;
  }
  delete outputRearranged0;
}

///////////////////////////////////////////////////////////////////
template <typename X, typename Y>
SD_KERNEL static void spaceToBatchNDCuda(const void* vx, const LongType* xShapeInfo, const void* vy,
                                         const LongType* yShapeInfo, void* vz, const LongType* zShapeInfo,
                                         const LongType numOfSpatialDims) {
  // x - input, y - padding, z - output

  const auto x = reinterpret_cast<const X*>(vx);
  const auto y = reinterpret_cast<const Y*>(vy);
  auto z = reinterpret_cast<X*>(vz);

  __shared__ int rank;
  __shared__ LongType zLen;
  __shared__ bool zDenseC;
  __shared__ LongType shZShape[SD_MAX_RANK];
  __shared__ LongType shZStride[SD_MAX_RANK];
  __shared__ LongType shXStride[SD_MAX_RANK];
  __shared__ LongType shPadLeft[SD_MAX_RANK];
  __shared__ LongType shUpper[SD_MAX_RANK];

  if (threadIdx.x == 0) {
    rank = static_cast<int>(shape::rank(zShapeInfo));
    zLen = shape::length(zShapeInfo);
    const LongType* xStride = shape::stride(xShapeInfo);
    const LongType* zShape = shape::shapeOf(zShapeInfo);
    const LongType* zStride = shape::stride(zShapeInfo);
    const LongType yStride0 = yShapeInfo[3];
    const LongType yStride1 = yShapeInfo[4];
    for (int d = 0; d < rank; ++d) {
      shZShape[d] = zShape[d];
      shZStride[d] = zStride[d];
      shXStride[d] = xStride[d];
      if (d >= 1 && d <= numOfSpatialDims) {
        const LongType yOff = static_cast<LongType>(d - 1) * yStride0;
        const LongType pLeft = static_cast<LongType>(y[yOff]);
        const LongType pRight = static_cast<LongType>(y[yOff + yStride1]);
        shPadLeft[d] = pLeft;
        shUpper[d] = zShape[d] - pRight;
      } else {
        shPadLeft[d] = 0;
        shUpper[d] = zShape[d];
      }
    }
    zDenseC = shape::isDenseRowMajor(zShapeInfo);
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  const X zero = static_cast<X>(0.f);

  if (zLen <= 0xFFFFFFFFLL) {
    for (LongType i = tid; i < zLen; i += step) {
      uint32_t rem = static_cast<uint32_t>(i);
      LongType zOffset = zDenseC ? i : 0;
      LongType xOffset = 0;
      bool within = true;
      for (int d = rank - 1; d >= 0; --d) {
        const uint32_t dim = static_cast<uint32_t>(shZShape[d]);
        const LongType c = static_cast<LongType>(rem % dim);
        rem /= dim;
        if (!zDenseC) zOffset += c * shZStride[d];
        const LongType pLeft = shPadLeft[d];
        if (c < pLeft || c >= shUpper[d]) {
          within = false;
        } else {
          xOffset += (c - pLeft) * shXStride[d];
        }
      }
      z[zOffset] = within ? x[xOffset] : zero;
    }
  } else {
    for (LongType i = tid; i < zLen; i += step) {
      LongType rem = i;
      LongType zOffset = zDenseC ? i : 0;
      LongType xOffset = 0;
      bool within = true;
      for (int d = rank - 1; d >= 0; --d) {
        const LongType dim = shZShape[d];
        const LongType c = rem % dim;
        rem /= dim;
        if (!zDenseC) zOffset += c * shZStride[d];
        const LongType pLeft = shPadLeft[d];
        if (c < pLeft || c >= shUpper[d]) {
          within = false;
        } else {
          xOffset += (c - pLeft) * shXStride[d];
        }
      }
      z[zOffset] = within ? x[xOffset] : zero;
    }
  }
}

///////////////////////////////////////////////////////////////////
template <typename X, typename Y>
static void spaceToBatchNDCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                       const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                       const void* vy, const LongType* yShapeInfo, void* vz,
                                       const LongType* zShapeInfo, const LongType numOfSpatialDims) {
  spaceToBatchNDCuda<X, Y><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vy, yShapeInfo, vz,
                                                                                   zShapeInfo, numOfSpatialDims);
  if (!sd::DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t *>(stream))) {
    sd::DebugHelper::checkGlobalErrorCode("spaceToBatchNDCuda failed");
  }

}
BUILD_DOUBLE_TEMPLATE( void spaceToBatchNDCudaLauncher,
                      (const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                       const cudaStream_t* stream, const void* vx, const sd::LongType* xShapeInfo, const void* vy,
                       const sd::LongType* yShapeInfo, void* vz, const sd::LongType* zShapeInfo,
                       const sd::LongType numOfSpatialDims),
                      SD_COMMON_TYPES, SD_INTEGER_TYPES);

//////////////////////////////////////////////////////////////////////////
void spaceToBatchND(LaunchContext* context, NDArray& input, NDArray& blockShape, NDArray& padding,
                    NDArray& output) {
  // 4D example with two spatial dimensions
  // [bS, iH, iW, iC] is rearranged/permuted to [bS*blockShape[0]*blockShape[1], (iH + padBottom +
  // padTop)/blockShape[0], (iW + padLeft + padRight)/blockShape[1], iC]

  const LongType rank = input.rankOf();

  const LongType numOfSpatialDims = blockShape.sizeAt(0);

  //*** construct reshaping std::vector for first reshape of output array ***//
  std::vector<LongType> temp(numOfSpatialDims + rank);

  int i;
  for (i = 0; i < numOfSpatialDims; ++i) temp[i] = blockShape.e<LongType>(i);
  temp[i++] = input.sizeAt(0);
  for (int j = 1; j < rank; ++i, ++j) temp[i] = output.sizeAt(j);

  auto outputRearranged0 = output.reshape('c', temp, false);

  //*** construct permuting std::vector for permutation of output array ***//

  temp[0] = numOfSpatialDims;

  for (i = 1; i <= numOfSpatialDims; ++i) {
    temp[2 * i - 1] = numOfSpatialDims + i;
    temp[2 * i] = i - 1;
  }
  for (i = 2 * numOfSpatialDims + 1; i < temp.size(); ++i) temp[i] = i;

  outputRearranged0->permutei(temp, false, false);

  // ****** //

  if (input.lengthOf() == output.lengthOf()) {
    outputRearranged0->assign(&input);
  } else {
    //*** construct reshaping std::vector for second reshape of output array ***//
    temp.resize(rank);

    temp[0] = input.sizeAt(0);

    for (i = 1; i < rank; ++i)
      temp[i] = (i <= numOfSpatialDims) ? output.sizeAt(i) * blockShape.e<LongType>(i - 1) : output.sizeAt(i);

    auto outputRearranged1 = outputRearranged0->reshape('c', temp, false);

    dim3 launchDims = spaceToBatchNdLaunch(output.lengthOf(),output.rankOf());

    NDArray::prepareSpecialUse({outputRearranged1}, {&input, &padding});
    BUILD_DOUBLE_SELECTOR(input.dataType(), padding.dataType(), spaceToBatchNDCudaLauncher,
                          (launchDims.y, launchDims.x, launchDims.z, context->getCudaStream(), input.specialBuffer(),
                           input.specialShapeInfo(), padding.specialBuffer(), padding.specialShapeInfo(),
                           outputRearranged1->specialBuffer(), outputRearranged1->specialShapeInfo(), numOfSpatialDims),
                          SD_COMMON_TYPES, SD_INTEGER_TYPES);
    NDArray::registerSpecialUse({outputRearranged1}, {&input, &padding});

    if (output.specialBuffer() != outputRearranged1->specialBuffer()) outputRearranged0->assign(outputRearranged1);
    delete outputRearranged1;
  }
  delete outputRearranged0;
}



}  // namespace helpers
}  // namespace ops
}  // namespace sd
