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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 19.04.2018
// @author raver119@gmail.com
//
#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/activations.h>
#include <ops/op_types.h>
#include <ops/ops.h>
#include <system/op_boilerplate.h>

#include <numeric>
#include <type_traits>

#include "execution/cuda/LaunchDims.h"
#include <ops/declarable/helpers/cuda/device_primitives.cuh>


namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////
template <typename X, typename Y>
void SD_KERNEL __launch_bounds__(256, 2) preluCuda(const void *vx, const LongType *xShapeInfo, const void *vy, const LongType *yShapeInfo,
                         void *vz) {
  const auto x = reinterpret_cast<const X *>(vx);
  const auto y = reinterpret_cast<const Y *>(vy);
  auto z = reinterpret_cast<X *>(vz);

  __shared__ LongType xzLen;
  __shared__ int xzRank, yRank;
  __shared__ const LongType *xzShape;
  __shared__ const LongType *xzStride;
  __shared__ const LongType *yShape;
  __shared__ const LongType *yStride;

  if (threadIdx.x == 0) {
    xzLen = shape::length(xShapeInfo);
    xzRank = shape::rank(xShapeInfo);
    yRank = shape::rank(yShapeInfo);
    xzShape = shape::shapeOf(xShapeInfo);
    xzStride = shape::stride(xShapeInfo);
    yShape = shape::shapeOf(yShapeInfo);
    yStride = shape::stride(yShapeInfo);
  }
  __syncthreads();

  const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
  LongType coords[SD_MAX_RANK];

  for (int i = tid; i < xzLen; i += blockDim.x * gridDim.x) {
    INDEX2COORDS(i, xzRank, xzShape, coords);

    LongType xzOffset;
    COORDS2INDEX(xzRank, xzStride, coords, xzOffset);
    const auto xVal = x[xzOffset];

    if (xVal < 0) {
      for (LongType j = 0; j < yRank; ++j)
        if (yShapeInfo[j + 1] == 1) coords[j + 1] = 0;

      LongType yOffset;
      COORDS2INDEX(yRank, yStride, coords + 1, yOffset);
      z[xzOffset] = xVal * y[yOffset];
    } else {
      z[xzOffset] = xVal;
    }
  }
}
///////////////////////////////////////////////////////////////////
template <typename X, typename Y>
void preluCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                       const cudaStream_t *stream, const void *vx, const LongType *xShapeInfo, const void *vy,
                       const LongType *yShapeInfo, void *vz) {
  preluCuda<X, Y><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vy, yShapeInfo, vz);
  sd::DebugHelper::checkGlobalErrorCode("prelu  failed");

}

///////////////////////////////////////////////////////////////////
void prelu(LaunchContext *context, NDArray *input, NDArray *alpha, NDArray *output) {
  dim3 launchDims = getLaunchDims("prelu");
  // Cap at 256: preluCuda kernel uses __launch_bounds__(256, 2)
  if (launchDims.y > 256) launchDims.y = 256;

  const auto xType = input->dataType();
  const auto yType = alpha->dataType();

  NDArray::prepareSpecialUse({output}, {&input, &alpha});
  BUILD_SINGLE_SELECTOR_TWICE(
      xType, preluCudaLauncher,
      (launchDims.x, launchDims.y, launchDims.z, context->getCudaStream(), input->specialBuffer(),
          input->specialShapeInfo(), alpha->specialBuffer(), alpha->specialShapeInfo(), output->specialBuffer()),
      SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, {&input, &alpha});
  // Don't sync - let CUDA operations run asynchronously
}

///////////////////////////////////////////////////////////////////
template <typename X, typename Y>
void SD_KERNEL __launch_bounds__(256, 2) preluBPCuda(const void *vIn, const LongType *inShapeInfo, const void *vAlpha,
                           const LongType *alphaShapeInfo, const void *vdLdO, const LongType *dLdOShapeInfo,
                           void *vdLdI, const LongType *dLdIShapeInfo, void *vdLdA,
                           const LongType *dLdAShapeInfo) {
  const auto in = reinterpret_cast<const X *>(vIn);
  const auto alpha = reinterpret_cast<const Y *>(vAlpha);
  const auto dLdO = reinterpret_cast<const Y *>(vdLdO);
  auto dLdI = reinterpret_cast<Y *>(vdLdI);
  auto dLdA = reinterpret_cast<Y *>(vdLdA);

  __shared__ LongType inLen, totalThreads;
  __shared__ int inRank, alphaRank;
  __shared__ const LongType *inShape;
  __shared__ const LongType *inStride;
  __shared__ const LongType *dLdOStride;
  __shared__ const LongType *dLdIStride;
  __shared__ const LongType *alphaStride;
  __shared__ const LongType *dLdAStride;

  if (threadIdx.x == 0) {
    inLen = shape::length(inShapeInfo);
    totalThreads = gridDim.x * blockDim.x;

    inRank = shape::rank(inShapeInfo);
    alphaRank = shape::rank(alphaShapeInfo);

    // Cache shapes and strides
    inShape = shape::shapeOf(inShapeInfo);
    inStride = shape::stride(inShapeInfo);
    dLdOStride = shape::stride(dLdOShapeInfo);
    dLdIStride = shape::stride(dLdIShapeInfo);
    alphaStride = shape::stride(alphaShapeInfo);
    dLdAStride = shape::stride(dLdAShapeInfo);
  }
  __syncthreads();

  const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
  LongType coords[SD_MAX_RANK];

  for (int i = tid; i < inLen; i += totalThreads) {
    INDEX2COORDS(i, inRank, inShape, coords);

    LongType inOffset, dLdOOffset, dLdIOffset;
    COORDS2INDEX(inRank, inStride, coords, inOffset);
    COORDS2INDEX(inRank, dLdOStride, coords, dLdOOffset);
    COORDS2INDEX(inRank, dLdIStride, coords, dLdIOffset);

    const auto xVal = in[inOffset];
    const auto grO = dLdO[dLdOOffset];

    if (xVal < 0) {
      for (LongType j = 0; j < alphaRank; ++j)
        if (alphaShapeInfo[j + 1] == 1) coords[j + 1] = 0;

      LongType alphaOffset, dLdAOffset;
      COORDS2INDEX(alphaRank, alphaStride, coords + 1, alphaOffset);
      COORDS2INDEX(alphaRank, dLdAStride, coords + 1, dLdAOffset);

      dLdI[dLdIOffset] = grO * alpha[alphaOffset];

      math::atomics::sd_atomicAdd<Y>(&dLdA[dLdAOffset], static_cast<Y>(grO * xVal));
    } else {
      dLdI[dLdIOffset] = grO;
    }
  }
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Y>
void SD_HOST preluBPCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                 const cudaStream_t *stream, const void *vIn, const LongType *inShapeInfo,
                                 const void *vAlpha, const LongType *alphaShapeInfo, const void *vdLdO,
                                 const LongType *dLdOShapeInfo, void *vdLdI, const LongType *dLdIShapeInfo,
                                 void *vdLdA, const LongType *dLdAShapeInfo) {
  preluBPCuda<X, Y><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(
      vIn, inShapeInfo, vAlpha, alphaShapeInfo, vdLdO, dLdOShapeInfo, vdLdI, dLdIShapeInfo, vdLdA, dLdAShapeInfo);
  sd::DebugHelper::checkGlobalErrorCode("prelu bp failed");

}

//////////////////////////////////////////////////////////////////////////
void preluBP(LaunchContext *context, NDArray *input, NDArray *alpha, NDArray *dLdO, NDArray *dLdI,
             NDArray *dLdA) {
  dim3 launchDims = getLaunchDims("prelu");
  // Cap at 256: preluBPCuda kernel uses __launch_bounds__(256, 2)
  if (launchDims.y > 256) launchDims.y = 256;

  const auto xType = input->dataType();
  const auto zType = alpha->dataType();

  // prepareSpecialUse must come before nullify() to allocate the device buffer first;
  // dLdA uses atomicAdd accumulation so it must be zero-initialized on device.
  // nullify() is a no-op on device when special()==nullptr (from Java/JNI side).
  NDArray::prepareSpecialUse({dLdI, dLdA}, {input, alpha, dLdO});
  dLdA->nullify();
  BUILD_SINGLE_SELECTOR_TWICE(
      xType, preluBPCudaLauncher,
      (launchDims.x, launchDims.y, launchDims.z, context->getCudaStream(), input->specialBuffer(),
          input->specialShapeInfo(), alpha->specialBuffer(), alpha->specialShapeInfo(), dLdO->specialBuffer(),
          dLdO->specialShapeInfo(), dLdI->specialBuffer(), dLdI->specialShapeInfo(), dLdA->specialBuffer(),
          dLdA->specialShapeInfo()),
      SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({dLdI, dLdA}, {input, alpha, dLdO});
  // Don't sync - let CUDA operations run asynchronously
}

///////////////////////////////////////////////////////////////////
// Softmax and log-softmax over rank-1 TADs, one block per TAD (grid-stride).
// Every row reduces in one association whatever the row count: thread t folds
// elements t, t+B, t+2B, ... in index order, then blockAllReduce*'s warp
// shuffle tree and cross-warp tree. A [1, N] input and any row of an [R, N]
// input therefore produce the same bits, and the Triton normalization emitter
// replays this order with B from getSoftmaxDims. Both ops are inplaceable: each
// element is read and written by one thread and the reductions' barriers order
// the passes, so the buffers are not __restrict__.
template <typename T, bool LOG>
SD_KERNEL __launch_bounds__(256, 2) static void softMaxCuda(const void *vx, const LongType *xTadShapeInfo, const LongType *xOffsets,
                                  void *vz, const LongType *zTadShapeInfo, const LongType *zOffsets, LongType numTads) {
  const auto x = reinterpret_cast<const T *>(vx);
  auto z = reinterpret_cast<T *>(vz);

  // Accumulate max/exp-sum in AggregateType (float for T=HALF/BF16): summing
  // exps in half saturates the mantissa for long rows and loses ~0.1% per row.
  using AccT = typename simdOps::AggregateType<T>::type;

  // Cross-warp scratch (max 32 warps per block)
  __shared__ AccT warpPartials[32];

  const LongType tadLen = shape::length(xTadShapeInfo);
  const LongType xStride0 = shape::stride(xTadShapeInfo)[0];
  const LongType zStride0 = shape::stride(zTadShapeInfo)[0];

  for (LongType tadIdx = blockIdx.x; tadIdx < numTads; tadIdx += gridDim.x) {
    const T *inBuff = x + xOffsets[tadIdx];
    T *outBuff = z + zOffsets[tadIdx];

    AccT threadMax = -DataTypeUtils::max<AccT>();
    for (LongType j = threadIdx.x; j < tadLen; j += blockDim.x) {
      threadMax = math::sd_max<AccT>(threadMax, static_cast<AccT>(inBuff[j * xStride0]));
    }
    const AccT rowMax = sd::device::blockAllReduceMax<AccT>(threadMax, warpPartials);

    AccT threadSum = static_cast<AccT>(0);
    for (LongType j = threadIdx.x; j < tadLen; j += blockDim.x) {
      const AccT e = math::sd_exp<AccT, AccT>(static_cast<AccT>(inBuff[j * xStride0]) - rowMax);
      if (!LOG) outBuff[j * zStride0] = static_cast<T>(e);
      threadSum += e;
    }
    // Ends with a barrier, so warpPartials is free for the next TAD.
    const AccT rowSum = sd::device::blockAllReduceSum<AccT>(threadSum, warpPartials);

    if (LOG) {
      // (x - max) - log(sum) keeps logits far below the max exact; log(exp(x - max) / sum)
      // would floor them at sd_exp's -88 clamp.
      const AccT logSum = math::sd_log<AccT, AccT>(rowSum);
      for (LongType j = threadIdx.x; j < tadLen; j += blockDim.x) {
        outBuff[j * zStride0] = static_cast<T>((static_cast<AccT>(inBuff[j * xStride0]) - rowMax) - logSum);
      }
    } else {
      for (LongType j = threadIdx.x; j < tadLen; j += blockDim.x) {
        outBuff[j * zStride0] = static_cast<T>(static_cast<AccT>(outBuff[j * zStride0]) / rowSum);
      }
    }
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
static void softMaxCudaLauncher(const bool log, const dim3 &dims, const cudaStream_t *stream, const void *vx,
                                const LongType *xTadShapeInfo, const LongType *xOffsets, void *vz,
                                const LongType *zTadShapeInfo, const LongType *zOffsets, LongType numTads) {
  if (log) {
    softMaxCuda<T, true><<<dims.x, dims.y, dims.z, *stream>>>(vx, xTadShapeInfo, xOffsets, vz, zTadShapeInfo,
                                                              zOffsets, numTads);
    sd::DebugHelper::checkGlobalErrorCode("log_softmax failed");
  } else {
    softMaxCuda<T, false><<<dims.x, dims.y, dims.z, *stream>>>(vx, xTadShapeInfo, xOffsets, vz, zTadShapeInfo,
                                                               zOffsets, numTads);
    sd::DebugHelper::checkGlobalErrorCode("softmax failed");
  }
}

//////////////////////////////////////////////////////////////////////////
// Shared host path of softmax and logSoftmax; vectors take the TAD path too, so
// their rows reduce exactly like the rows of a matrix (see softMaxCuda).
static void softmaxAlongDimension(LaunchContext *context, NDArray *input, NDArray *output, const int dimension,
                                  const bool log) {
  if (input->isEmpty()) return;
  const int rank = input->rankOf();
  // Normalize negative dimension before passing to tadForDimensions.
  // tadForDimensions treats -1 as a sentinel meaning "entire array", not "last dimension".
  const int dim = (dimension < 0) ? (rank + dimension) : dimension;

  // A vector normalized along its unit axis has one element per row.
  if (input->isVector() && rank != 1 && input->sizeAt(dim) == 1) {
    *output = log ? 0. : 1.;
    return;
  }

  auto packX = ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), {(LongType)dim});
  auto packZ = ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), {(LongType)dim});
  if (shape::rank(packX->primaryShapeInfo()) != 1 || shape::rank(packZ->primaryShapeInfo()) != 1)
    THROW_EXCEPTION("softmax (CUDA): single-axis TADs must be rank 1");

  const LongType numTads = packX->numberOfTads();
  // blockAllReduce* shuffles with a full-warp mask.
  const dim3 dims = getSoftmaxDims(numTads, shape::length(packX->primaryShapeInfo()));
  if (dims.x == 0 || dims.y == 0 || dims.y % 32 != 0)
    THROW_EXCEPTION("softmax (CUDA): launch dimensions need at least one block of full warps");

  NDArray::prepareSpecialUse({output}, {input});
  BUILD_SINGLE_SELECTOR(input->dataType(), softMaxCudaLauncher,
                        (log, dims, context->getCudaStream(), input->specialBuffer(), packX->specialShapeInfo(),
                            packX->specialOffsets(), output->specialBuffer(), packZ->specialShapeInfo(),
                            packZ->specialOffsets(), numTads),
                        SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, {input});
}

//////////////////////////////////////////////////////////////////////////
void softmax(LaunchContext *context, NDArray *input, NDArray *output, const int dimension) {
  softmaxAlongDimension(context, input, output, dimension, false);
}

//////////////////////////////////////////////////////////////////////////
void logSoftmax(LaunchContext *context, NDArray *input, NDArray *output, const int dimension) {
  softmaxAlongDimension(context, input, output, dimension, true);
}

///////////////////////////////////////////////////////////////////
template <typename T>
void SD_KERNEL __launch_bounds__(256, 2) softMaxDerivForVectorCuda(const void *vx, const LongType *xzShapeInfo, void *vz) {
  // logic of this kernel is based on assumption gridDim = 1

  const auto x = reinterpret_cast<const T *>(vx);
  auto z = reinterpret_cast<T *>(vz);

  __shared__ LongType len;
  __shared__ int numOfIters;
  __shared__ int xzRank;
  __shared__ const LongType *xzShape;
  __shared__ const LongType *xzStride;
  __shared__ T shmem[SD_CUDA_BLOCK_SIZE];

  if (threadIdx.x == 0) {
    len = shape::length(xzShapeInfo);
    numOfIters = (len + blockDim.x - 1) / blockDim.x;  // ceil (len / blockDim.x)

    // Cache rank, shape and stride information
    xzRank = shape::rank(xzShapeInfo);
    xzShape = shape::shapeOf(xzShapeInfo);
    xzStride = shape::stride(xzShapeInfo);
  }
  __syncthreads();

  T temp = -DataTypeUtils::max<T>();

  // ************ evaluate max element in input array x ************ //
  for (int i = 0; i < numOfIters; ++i) {
    const LongType elemIdx = i * blockDim.x + threadIdx.x;
    if (elemIdx < len) {
      LongType offset;
      sd::LongType coords[SD_MAX_RANK];
      INDEX2COORDS(elemIdx, xzRank, xzShape, coords);
      COORDS2INDEX(xzRank, xzStride, coords, offset);
      shmem[threadIdx.x] = (threadIdx.x != 0) ? x[offset] : math::sd_max<T>(x[offset], temp);  // take into account max element evaluated on previous iteration and stored in temp
    } else {
      shmem[threadIdx.x] = -DataTypeUtils::max<T>();
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
      if (threadIdx.x < s) shmem[threadIdx.x] = math::sd_max<T>(shmem[threadIdx.x], shmem[threadIdx.x + s]);
      __syncthreads();
    }

    temp = shmem[0];  // save max value calculated at current iteration
  }

  const T max = temp;
  temp = 0;

  // ************ evaluate value of exp(x[offset] - max) per each element, store it to shared memory shmem ************
  // at the same evaluate sum of exponents, sum will be stored in shmem[0]
  for (int i = 0; i < numOfIters; ++i) {
    const LongType elemIdx = i * blockDim.x + threadIdx.x;
    if (elemIdx < len) {
      LongType offset;
      sd::LongType coords[SD_MAX_RANK];
      INDEX2COORDS(elemIdx, xzRank, xzShape, coords);
      COORDS2INDEX(xzRank, xzStride, coords, offset);
      z[offset] = math::sd_exp<T, T>(x[offset] - max);
      shmem[threadIdx.x] = (threadIdx.x != 0) ? z[offset] : (z[offset] + temp);  // take into account sum element evaluated on previous iteration and stored in temp
    } else {
      shmem[threadIdx.x] = 0;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
      if (threadIdx.x < s) shmem[threadIdx.x] += shmem[threadIdx.x + s];
      __syncthreads();
    }

    temp = shmem[0];  // save sum calculated at current iteration
  }

  // ************ evaluate (z[offset] / sum) and derivative z[offset] = z[offset] * (1 - z[offset]) ************ //
  for (int i = 0; i < numOfIters; ++i) {
    const LongType elemIdx = i * blockDim.x + threadIdx.x;
    if (elemIdx >= len) continue;

    LongType offset;
    sd::LongType coords[SD_MAX_RANK];
    INDEX2COORDS(elemIdx, xzRank, xzShape, coords);
    COORDS2INDEX(xzRank, xzStride, coords, offset);
    z[offset] /= shmem[0];
    z[offset] *= (1.f - z[offset]);  // derivative
  }
}
///////////////////////////////////////////////////////////////////
template <typename T>
void softMaxDerivForVectorCudaLauncher(const cudaStream_t *stream, const void *vx, const LongType *xzShapeInfo,
                                       void *vz) {
  dim3 launchDims = getLaunchDims("softmax");

  softMaxDerivForVectorCuda<T><<<launchDims.x,launchDims.y, launchDims.z, *stream>>>(vx, xzShapeInfo, vz);
  sd::DebugHelper::checkGlobalErrorCode("softmax derivative  failed");

}

///////////////////////////////////////////////////////////////////
void softmaxDerivative(LaunchContext *context, NDArray *input, NDArray *output, const int dimension) {
  const int rank = input->rankOf();
  LongType temp;

  if (shape::isCommonVector(input->shapeInfo(), temp)) {
    NDArray::prepareSpecialUse({output}, {input});
    BUILD_SINGLE_SELECTOR(
        input->dataType(), softMaxDerivForVectorCudaLauncher,
        (context->getCudaStream(), input->specialBuffer(), input->specialShapeInfo(), output->specialBuffer()),
        SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {input});
  } else {
    // All ops below are high-level NDArray operations that manage their own coherence.
    std::vector<LongType> dim = {static_cast<LongType>(dimension)};
    auto maxAlongDim = const_cast<NDArray *>(input)->reduceAlongDimension(reduce::Max, &dim, true);
    auto inputMinusMax = *input - *maxAlongDim;
    inputMinusMax->applyTransform(transform::Exp, output);  // output contains exponents temporarily
    auto sumAlongDim = output->reduceAlongDimension(reduce::Sum, &dim, true);
    *output /= *sumAlongDim;
    auto oneMinusOutput = 1.f - *output;
    *output *= *oneMinusOutput;  // derivative
    delete maxAlongDim;
    delete inputMinusMax;
    delete sumAlongDim;
    delete oneMinusOutput;
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
