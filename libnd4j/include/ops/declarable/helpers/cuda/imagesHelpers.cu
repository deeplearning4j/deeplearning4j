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
// @author Yurii Shyrma (iuriish@yahoo.com)
// @author Oleh Semeniv (oleg.semeniv@gmail.com)
//
#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/adjust_hue.h>
#include <ops/declarable/helpers/imagesHelpers.h>
#include <system/op_boilerplate.h>

#include "execution/cuda/LaunchDims.h"
#include "helpers/DebugHelper.h"


namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void rgbToYuvCuda(const void* vx, const LongType* xShapeInfo, const LongType* xTadOffsets, void* vz,
                            const LongType* zShapeInfo, const LongType* zTadOffsets,
                            const LongType numOfTads, const int dimC) {
  const T* x = reinterpret_cast<const T*>(vx);
  T* z = reinterpret_cast<T*>(vz);

  __shared__ int rank;
  __shared__ LongType xDimCstride, zDimCstride;

  if (threadIdx.x == 0) {
    rank = shape::rank(xShapeInfo);
    xDimCstride = shape::stride(xShapeInfo)[dimC];
    zDimCstride = shape::stride(zShapeInfo)[dimC];
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  for (LongType i = tid; i < numOfTads; i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const T* xTad = x + xTadOffsets[i];
    T* zTad = z + zTadOffsets[i];

    rgbYuv<T>(xTad[0], xTad[xDimCstride], xTad[2 * xDimCstride], zTad[0], zTad[zDimCstride], zTad[2 * zDimCstride]);
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
void rgbToYuvCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                          const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                          const LongType* xTadOffsets, void* vz, const LongType* zShapeInfo,
                          const LongType* zTadOffsets, const LongType numOfTads, const int dimC) {
  rgbToYuvCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, xTadOffsets, vz, zShapeInfo,
                                                                          zTadOffsets, numOfTads, dimC);
  sd::DebugHelper::checkErrorCode(const_cast<cudaStream_t *>(stream), "rgbToYuvCudaLauncher failed");

}

///////////////////////////////////////////////////////////////////
void transformRgbYuv(LaunchContext* context, NDArray& input, NDArray& output, const int dimC) {
  auto packX = ConstantTadHelper::getInstance().tadForDimensions(input.shapeInfo(), {dimC});
  auto packZ = ConstantTadHelper::getInstance().tadForDimensions(output.shapeInfo(), {dimC});

  const LongType numOfTads = packX->numberOfTads();

  // Registry key "image_yuv_convert": GRID = cap on the blocks (the
  // kernel grid-strides), BLOCK = threads per block, SHARED = dynamic shared bytes; validated before the bracket opens.
  const dim3 dims = getGridStrideLaunchDims("image_yuv_convert", numOfTads);
  const int threadsPerBlock = static_cast<int>(dims.y);
  const int blocksPerGrid = static_cast<int>(dims.x);

  NDArray::prepareSpecialUse({&output}, {&input});
  BUILD_SINGLE_SELECTOR(input.dataType(), rgbToYuvCudaLauncher,
                        (blocksPerGrid, threadsPerBlock, static_cast<int>(dims.z), context->getCudaStream(),
                         input.specialBuffer(), input.specialShapeInfo(), packX->platformOffsets(),
                         output.specialBuffer(), output.specialShapeInfo(), packZ->platformOffsets(), numOfTads, dimC),
                        SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({&output}, {&input});
}

///////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void yuvToRgbCuda(const void* vx, const LongType* xShapeInfo, const LongType* xTadOffsets, void* vz,
                            const LongType* zShapeInfo, const LongType* zTadOffsets,
                            const LongType numOfTads, const int dimC) {
  const T* x = reinterpret_cast<const T*>(vx);
  T* z = reinterpret_cast<T*>(vz);

  __shared__ int rank;
  __shared__ LongType xDimCstride, zDimCstride;

  if (threadIdx.x == 0) {
    rank = shape::rank(xShapeInfo);
    xDimCstride = shape::stride(xShapeInfo)[dimC];
    zDimCstride = shape::stride(zShapeInfo)[dimC];
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  for (LongType i = tid; i < numOfTads; i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const T* xTad = x + xTadOffsets[i];
    T* zTad = z + zTadOffsets[i];

    yuvRgb<T>(xTad[0], xTad[xDimCstride], xTad[2 * xDimCstride], zTad[0], zTad[zDimCstride], zTad[2 * zDimCstride]);
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
void yuvToRgbCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                          const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                          const LongType* xTadOffsets, void* vz, const LongType* zShapeInfo,
                          const LongType* zTadOffsets, const LongType numOfTads, const int dimC) {
  yuvToRgbCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, xTadOffsets, vz, zShapeInfo,
                                                                          zTadOffsets, numOfTads, dimC);
  sd::DebugHelper::checkErrorCode(const_cast<cudaStream_t *>(stream), "yuvToRgbCuda failed");

}

///////////////////////////////////////////////////////////////////
void transformYuvRgb(LaunchContext* context, NDArray& input, NDArray& output, const int dimC) {
  auto packX = ConstantTadHelper::getInstance().tadForDimensions(input.shapeInfo(), {dimC});
  auto packZ = ConstantTadHelper::getInstance().tadForDimensions(output.shapeInfo(), {dimC});

  const LongType numOfTads = packX->numberOfTads();

  // Registry key "image_yuv_convert" (shared with rgb -> yuv).
  const dim3 dims = getGridStrideLaunchDims("image_yuv_convert", numOfTads);
  const int threadsPerBlock = static_cast<int>(dims.y);
  const int blocksPerGrid = static_cast<int>(dims.x);

  NDArray::prepareSpecialUse({&output}, {&input});
  BUILD_SINGLE_SELECTOR(input.dataType(), yuvToRgbCudaLauncher,
                        (blocksPerGrid, threadsPerBlock, static_cast<int>(dims.z), context->getCudaStream(),
                         input.specialBuffer(), input.specialShapeInfo(), packX->platformOffsets(),
                         output.specialBuffer(), output.specialShapeInfo(), packZ->platformOffsets(), numOfTads, dimC),
                        SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({&output}, {&input});
}

///////////////////////////////////////////////////////////////////
// for example xShapeInfo = {2,3,4}, zShapeInfo = {2,1,4}
template <typename T>
SD_KERNEL void rgbToGrsCuda(const void* vx, const LongType* xShapeInfo, void* vz, const LongType* zShapeInfo,
                            const int dimC) {
  const auto x = reinterpret_cast<const T*>(vx);
  auto z = reinterpret_cast<T*>(vz);

  __shared__ LongType zLen;
  __shared__ LongType rank;
  __shared__ const LongType* xShapePtr;
  __shared__ const LongType* zShapePtr;
  __shared__ const LongType* xStridePtr;
  __shared__ const LongType* zStridePtr;

  if (threadIdx.x == 0) {
    zLen = shape::length(zShapeInfo);
    rank = shape::rank(zShapeInfo);
    xShapePtr = shape::shapeOf(xShapeInfo);
    zShapePtr = shape::shapeOf(zShapeInfo);
    xStridePtr = shape::stride(xShapeInfo);
    zStridePtr = shape::stride(zShapeInfo);
  }
  __syncthreads();

  extern __shared__ unsigned char shmem[];
  auto coords = reinterpret_cast<LongType*>(shmem) + threadIdx.x * rank;

  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < zLen; i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    // Compute coordinates for the current index
    INDEX2COORDS(i, rank, zShapePtr, coords);

    // Compute z offset
    LongType zOffset;
    COORDS2INDEX(rank, zStridePtr, coords, zOffset);

    // Compute x offsets for R, G, B channels
    LongType xOffset0;
    COORDS2INDEX(rank, xStridePtr, coords, xOffset0);
    const auto xOffset1 = xOffset0 + xStridePtr[dimC];
    const auto xOffset2 = xOffset1 + xStridePtr[dimC];

    // Convert RGB to grayscale
    z[zOffset] = 0.2989f * x[xOffset0] + 0.5870f * x[xOffset1] + 0.1140f * x[xOffset2];
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
void rgbToGrsCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                          const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo, void* vz,
                          const LongType* zShapeInfo, const int dimC) {
  rgbToGrsCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vz, zShapeInfo, dimC);
  sd::DebugHelper::checkErrorCode(const_cast<cudaStream_t *>(stream), "rgbToGrsCuda failed");

}

///////////////////////////////////////////////////////////////////
void transformRgbGrs(LaunchContext* context, NDArray& input, NDArray& output, const int dimC) {
  // Registry key "image_rgb_to_grs": GRID = cap on the blocks (the
  // kernel grid-strides over the output), BLOCK = threads per block (each owns rank coordinates in dynamic shared), SHARED = slack
  // added to rank * 8 * BLOCK. Validated before the bracket opens.
  const dim3 dims = getGridStrideLaunchDims("image_rgb_to_grs", input.lengthOf());
  const size_t sharedBytes = static_cast<size_t>(input.rankOf()) * sizeof(LongType) * dims.y + dims.z;
  if (sharedBytes > 48 * 1024) {
    THROW_EXCEPTION("image_rgb_to_grs: rank * 8 * BLOCK_SIZE + SHARED_MEM_SIZE exceeds 48 KiB of dynamic shared memory");
  }
  const int threadsPerBlock = static_cast<int>(dims.y);
  const int blocksPerGrid = static_cast<int>(dims.x);
  const int sharedMem = static_cast<int>(sharedBytes);

  NDArray::prepareSpecialUse({&output}, {&input});
  BUILD_SINGLE_SELECTOR(input.dataType(), rgbToGrsCudaLauncher,
                        (blocksPerGrid, threadsPerBlock, sharedMem, context->getCudaStream(), input.specialBuffer(),
                         input.specialShapeInfo(), output.specialBuffer(), output.specialShapeInfo(), dimC),
                        SD_NUMERIC_TYPES);
  NDArray::registerSpecialUse({&output}, {&input});
}

///////////////////////////////////////////////////////////////////
template <typename T>
static void SD_KERNEL rgbToHsvCuda(const void* vx, const LongType* xShapeInfo, const LongType* xTadOffsets,
                                   void* vz, const LongType* zShapeInfo, const LongType* zTadOffsets,
                                   const LongType numOfTads, const int dimC) {
  const T* x = reinterpret_cast<const T*>(vx);
  T* z = reinterpret_cast<T*>(vz);

  __shared__ int rank;
  __shared__ LongType xDimCstride, zDimCstride;

  if (threadIdx.x == 0) {
    rank = shape::rank(xShapeInfo);
    xDimCstride = shape::stride(xShapeInfo)[dimC];
    zDimCstride = shape::stride(zShapeInfo)[dimC];
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  for (LongType i = tid; i < numOfTads; i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const T* xTad = x + xTadOffsets[i];
    T* zTad = z + zTadOffsets[i];

    rgbToHsv<T>(xTad[0], xTad[xDimCstride], xTad[2 * xDimCstride], zTad[0], zTad[zDimCstride], zTad[2 * zDimCstride]);
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
static void SD_KERNEL hsvToRgbCuda(const void* vx, const LongType* xShapeInfo, const LongType* xTadOffsets,
                                   void* vz, const LongType* zShapeInfo, const LongType* zTadOffsets,
                                   const LongType numOfTads, const int dimC) {
  const T* x = reinterpret_cast<const T*>(vx);
  T* z = reinterpret_cast<T*>(vz);

  __shared__ int rank;
  __shared__ LongType xDimCstride, zDimCstride;

  if (threadIdx.x == 0) {
    rank = shape::rank(xShapeInfo);
    xDimCstride = shape::stride(xShapeInfo)[dimC];
    zDimCstride = shape::stride(zShapeInfo)[dimC];
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  for (LongType i = tid; i < numOfTads; i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const T* xTad = x + xTadOffsets[i];
    T* zTad = z + zTadOffsets[i];

    hsvToRgb<T>(xTad[0], xTad[xDimCstride], xTad[2 * xDimCstride], zTad[0], zTad[zDimCstride], zTad[2 * zDimCstride]);
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
static SD_HOST void hsvToRgbCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                         const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                         const LongType* xTadOffsets, void* vz, const LongType* zShapeInfo,
                                         const LongType* zTadOffsets, const LongType numOfTads,
                                         const int dimC) {
  hsvToRgbCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, xTadOffsets, vz, zShapeInfo,
                                                                    zTadOffsets, numOfTads, dimC);
  sd::DebugHelper::checkErrorCode(const_cast<cudaStream_t *>(stream), "hsvToRgbCuda failed");

}

template <typename T>
static SD_HOST void rgbToHsvCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMemory,
                                         const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                         const LongType* xTadOffsets, void* vz, const LongType* zShapeInfo,
                                         const LongType* zTadOffsets, const LongType numOfTads,
                                         const int dimC) {
  rgbToHsvCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMemory, *stream>>>(vx, xShapeInfo, xTadOffsets, vz, zShapeInfo,
                                                                    zTadOffsets, numOfTads, dimC);
  sd::DebugHelper::checkErrorCode(const_cast<cudaStream_t *>(stream), "rgbToHsvCuda failed");

}

///////////////////////////////////////////////////////////////////
void transformHsvRgb(LaunchContext* context, NDArray* input, NDArray* output, const int dimC) {
  auto packX = ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), {dimC});
  auto packZ = ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), {dimC});

  const LongType numOfTads = packX->numberOfTads();

  dim3 launchDims = imageHelper(numOfTads);

  NDArray::prepareSpecialUse({output}, {input});
  BUILD_SINGLE_SELECTOR(input->dataType(), hsvToRgbCudaLauncher,
                        (launchDims.y, launchDims.x, launchDims.z,context->getCudaStream(), input->specialBuffer(),
                         input->specialShapeInfo(), packX->platformOffsets(), output->specialBuffer(),
                         output->specialShapeInfo(), packZ->platformOffsets(), numOfTads, dimC),
                        SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, {input});
}

///////////////////////////////////////////////////////////////////
void transformRgbHsv(LaunchContext* context, NDArray* input, NDArray* output, const int dimC) {
  auto packX = ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), {dimC});
  auto packZ = ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), {dimC});

  const LongType numOfTads = packX->numberOfTads();

  dim3 launchDims = imageHelper(numOfTads);

  NDArray::prepareSpecialUse({output}, {input});
  BUILD_SINGLE_SELECTOR(input->dataType(), rgbToHsvCudaLauncher,
                        (launchDims.y, launchDims.x,launchDims.z, context->getCudaStream(), input->specialBuffer(),
                         input->specialShapeInfo(), packX->platformOffsets(), output->specialBuffer(),
                         output->specialShapeInfo(), packZ->platformOffsets(), numOfTads, dimC),
                        SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, {input});
}

template <typename T>
static SD_KERNEL void tripleTransformerCuda(const void* vx, const LongType* xShapeInfo,
                                            const LongType* xTadShapeInfo, const LongType* xOffsets, void* vz,
                                            const LongType* zShapeInfo, const LongType* zTadShapeInfo,
                                            const LongType* zOffsets, const int dimC, int mode, uint64_t numTads) {
  const auto x = reinterpret_cast<const T*>(vx);
  auto z = reinterpret_cast<T*>(vz);

  __shared__ LongType zLen, *sharedMem;
  __shared__ int rank;  // xRank == zRank

  // T-typed coefficients and T arithmetic, exactly as the CPU helper (helpers/cpu/imagesHelpers.cpp
  // rgbYiq/yiqRgb) and the central color-space program: a HALF/BFLOAT16 row rounds at every step, and
  // a DOUBLE row keeps double coefficients. FLOAT coefficients made CUDA round HALF/BFLOAT16 once at
  // the store and truncated every DOUBLE coefficient to float.
  T yiqarr[3][3] = {{(T)0.299, (T)0.59590059, (T)0.2115},
                    {(T)0.587, (T)-0.27455667, (T)-0.52273617},
                    {(T)0.114, (T)-0.32134392, (T)0.31119955}};

  T rgbarr[3][3] = {{(T)1, (T)1, (T)1},
                    {(T)0.95598634, (T)-0.27201283, (T)-1.10674021},
                    {(T)0.6208248, (T)-0.64720424, (T)1.70423049}};

  auto tr = mode == 1 ? yiqarr : rgbarr;

  if (threadIdx.x == 0) {
    extern __shared__ unsigned char shmem[];
    sharedMem = reinterpret_cast<LongType*>(shmem);

    zLen = shape::length(zShapeInfo);
    rank = shape::rank(zShapeInfo);
  }
  __syncthreads();

  LongType* coords = sharedMem + threadIdx.x * rank;

  // Check contiguity: C-order with last-dim stride == 1 means contiguous for this pattern
  bool xContiguous = ('c' == shape::order(xShapeInfo) && shape::stride(xShapeInfo)[rank - 1] == 1);
  bool zContiguous = ('c' == shape::order(zShapeInfo) && shape::stride(zShapeInfo)[rank - 1] == 1);
  // Verify full contiguity by checking all strides match C-order pattern
  if (xContiguous) {
    LongType expected = 1;
    for (int d = rank - 1; d >= 0; --d) {
      if (shape::shapeOf(xShapeInfo)[d] == 1) continue;
      if (shape::stride(xShapeInfo)[d] != expected) { xContiguous = false; break; }
      expected *= shape::shapeOf(xShapeInfo)[d];
    }
  }
  if (zContiguous) {
    LongType expected = 1;
    for (int d = rank - 1; d >= 0; --d) {
      if (shape::shapeOf(zShapeInfo)[d] == 1) continue;
      if (shape::stride(zShapeInfo)[d] != expected) { zContiguous = false; break; }
      expected *= shape::shapeOf(zShapeInfo)[d];
    }
  }
  if (dimC == (rank - 1) && xContiguous && zContiguous) {
    for (uint64_t f = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; f < zLen / 3; f += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
      auto i = f * 3;

      auto xi0 = x[i];
      auto xi1 = x[i + 1];
      auto xi2 = x[i + 2];

      for (int e = 0; e < 3; e++) z[i + e] = xi0 * tr[0][e] + xi1 * tr[1][e] + xi2 * tr[2][e];
    }
  } else {
    // TAD based case
    const LongType xDimCstride = shape::stride(xShapeInfo)[dimC];
    const LongType zDimCstride = shape::stride(zShapeInfo)[dimC];

    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numTads; i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
      const T* xTad = x + xOffsets[i];
      T* zTad = z + zOffsets[i];

      auto xi0 = xTad[0];
      auto xi1 = xTad[xDimCstride];
      auto xi2 = xTad[xDimCstride * 2];

      for (int e = 0; e < 3; e++) zTad[zDimCstride * e] = xi0 * tr[0][e] + xi1 * tr[1][e] + xi2 * tr[2][e];
    }
  }
}

template <typename T>
static void rgbYiq(LaunchContext* context, NDArray* input, NDArray* output, const int dimC) {
  auto packX = ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), dimC);
  auto packZ = ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), dimC);

  NDArray::prepareSpecialUse({output}, {input});
  dim3 launchDims = getLaunchDims("image_helpers_triple");
   tripleTransformerCuda<T><<<launchDims.x,launchDims.y, launchDims.z, *context->getCudaStream()>>>(
      input->specialBuffer(), input->specialShapeInfo(), packX->platformShapeInfo(), packX->platformOffsets(),
      output->specialBuffer(), output->specialShapeInfo(), packZ->platformShapeInfo(), packZ->platformOffsets(), dimC, 1,
      packZ->numberOfTads());
  sd::DebugHelper::checkErrorCode(context->getCudaStream(), "tripleTransformerCuda failed");

  NDArray::registerSpecialUse({output}, {input});
}

template <typename T>
SD_INLINE static void yiqRgb(LaunchContext* context, NDArray* input, NDArray* output, const int dimC) {
  auto packX = ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), dimC);
  auto packZ = ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), dimC);

  dim3 launchDims = getLaunchDims("image_helpers_triple");
  NDArray::prepareSpecialUse({output}, {input});
   tripleTransformerCuda<T><<<launchDims.x, launchDims.y,launchDims.z, *context->getCudaStream()>>>(
      input->specialBuffer(), input->specialShapeInfo(), packX->platformShapeInfo(), packX->platformOffsets(),
      output->specialBuffer(), output->specialShapeInfo(), packZ->platformShapeInfo(), packZ->platformOffsets(), dimC, 2,
      packZ->numberOfTads());
  sd::DebugHelper::checkErrorCode(context->getCudaStream(), "tripleTransformerCuda failed");

  NDArray::registerSpecialUse({output}, {input});
}

void transformYiqRgb(LaunchContext* context, NDArray* input, NDArray* output, const int dimC) {
  BUILD_SINGLE_SELECTOR(input->dataType(), yiqRgb, (context, input, output, dimC), SD_FLOAT_TYPES);
}

void transformRgbYiq(LaunchContext* context, NDArray* input, NDArray* output, const int dimC) {
  BUILD_SINGLE_SELECTOR(input->dataType(), rgbYiq, (context, input, output, dimC), SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
