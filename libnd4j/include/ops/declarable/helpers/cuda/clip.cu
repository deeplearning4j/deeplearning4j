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
// @author sgazeos@gmail.com
// @author raver119@gmail.com
//

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/clip_bound_words.h>
#include <ops/declarable/helpers/clip_norm_axes.h>
#include <ops/declarable/helpers/transforms.h>

#include "execution/cuda/LaunchDims.h"

#include <numeric>

namespace sd {
namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL static void clipByNormCuda(const void* vClipNorm, const void* vNorm, const LongType* normShapeInfo,
                                     void* vz, const LongType* zShapeInfo, const LongType* dimensions,
                                     const LongType dimsLen,
                                     const bool useAverage) {
  // The norm, the comparison and the scale run in the DOUBLE_OR_FLOAT32 accumulator over z's storage T
  // (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator cpu/clip.cpp takes. The clip value is z's type.
  using AccT = kernelspec::DoubleOrFloat32AccT<T>;
  const AccT clipNorm = static_cast<AccT>(*reinterpret_cast<const T*>(vClipNorm));
  const T* norm = reinterpret_cast<const T*>(vNorm);
  T* z = reinterpret_cast<T*>(vz);

  __shared__ LongType zLen, tadLen, totalThreads;
  __shared__ int zRank;
  __shared__ LongType shZShape[SD_MAX_RANK], shZStride[SD_MAX_RANK], shDimToNormStride[SD_MAX_RANK];
  __shared__ bool zDenseC, scalarNorm, scalarSkip;
  __shared__ AccT scalarScale;

  if (threadIdx.x == 0) {
    zLen = shape::length(zShapeInfo);
    const LongType normLen = shape::length(normShapeInfo);
    tadLen = zLen / normLen;
    totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;

    zRank = shape::rank(zShapeInfo);
    const int normRank = shape::rank(normShapeInfo);
    const LongType* zShape = shape::shapeOf(zShapeInfo);
    const LongType* zStride = shape::stride(zShapeInfo);
    const LongType* normStride = shape::stride(normShapeInfo);

    LongType expected = 1;
    bool zd = true;
    for (int d = zRank - 1; d >= 0; --d) {
      shZShape[d] = zShape[d];
      shZStride[d] = zStride[d];
      shDimToNormStride[d] = 0;
      if (zShape[d] > 1 && zStride[d] != expected) zd = false;
      expected *= zShape[d];
    }
    zDenseC = zd;

    scalarNorm = (normRank == 0 || dimsLen == 0 || normLen == 1);
    scalarSkip = false;
    scalarScale = static_cast<AccT>(1);
    if (scalarNorm) {
      const AccT plainNorm = static_cast<AccT>(norm[0]);
      const AccT actualNorm = useAverage ? plainNorm / static_cast<AccT>(tadLen) : plainNorm;
      if (actualNorm > clipNorm) {
        scalarScale = clipNorm / actualNorm;
      } else {
        scalarSkip = true;
      }
    } else {
      for (int j = 0; j < static_cast<int>(dimsLen); ++j) {
        const int dimIdx = static_cast<int>(dimensions[j]);
        if (dimIdx >= 0 && dimIdx < zRank && j < normRank) {
          shDimToNormStride[dimIdx] += normStride[j];
        }
      }
    }
  }
  __syncthreads();

  if (scalarNorm && scalarSkip) return;

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool useU32 = (zLen <= 0xFFFFFFFFLL);

  if (scalarNorm) {
    const AccT scale = scalarScale;
    if (zDenseC) {
      for (LongType i = tid; i < zLen; i += totalThreads) {
        z[i] = static_cast<T>(static_cast<AccT>(z[i]) * scale);
      }
      return;
    }
    for (LongType i = tid; i < zLen; i += totalThreads) {
      LongType zOffset = 0;
      if (useU32) {
        uint32_t q = static_cast<uint32_t>(i);
        for (int d = zRank - 1; d >= 0; --d) {
          const uint32_t dim = static_cast<uint32_t>(shZShape[d]);
          const uint32_t next = q / dim;
          zOffset += static_cast<LongType>(q - next * dim) * shZStride[d];
          q = next;
        }
      } else {
        LongType q = i;
        for (int d = zRank - 1; d >= 0; --d) {
          const LongType dim = shZShape[d];
          const LongType next = q / dim;
          zOffset += (q - next * dim) * shZStride[d];
          q = next;
        }
      }
      z[zOffset] = static_cast<T>(static_cast<AccT>(z[zOffset]) * scale);
    }
    return;
  }

  for (LongType i = tid; i < zLen; i += totalThreads) {
    LongType zOffset = zDenseC ? i : 0;
    LongType normOffset = 0;
    if (useU32) {
      uint32_t q = static_cast<uint32_t>(i);
      for (int d = zRank - 1; d >= 0; --d) {
        const uint32_t dim = static_cast<uint32_t>(shZShape[d]);
        const uint32_t next = q / dim;
        const LongType c = static_cast<LongType>(q - next * dim);
        q = next;
        if (!zDenseC) zOffset += c * shZStride[d];
        normOffset += c * shDimToNormStride[d];
      }
    } else {
      LongType q = i;
      for (int d = zRank - 1; d >= 0; --d) {
        const LongType dim = shZShape[d];
        const LongType next = q / dim;
        const LongType c = q - next * dim;
        q = next;
        if (!zDenseC) zOffset += c * shZStride[d];
        normOffset += c * shDimToNormStride[d];
      }
    }

    const AccT plainNorm = static_cast<AccT>(norm[normOffset]);
    const AccT actualNorm = useAverage ? plainNorm / static_cast<AccT>(tadLen) : plainNorm;

    if (actualNorm > clipNorm) z[zOffset] = static_cast<T>(static_cast<AccT>(z[zOffset]) * (clipNorm / actualNorm));
  }
}
//////////////////////////////////////////////////////////////////////////
template <typename T>
SD_HOST static void clipByNormCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                           const cudaStream_t* stream, const void* vClipNorm, const void* vNorm,
                                           const LongType* normShapeInfo, void* vz, const LongType* zShapeInfo,
                                           const LongType* dimensions, const LongType dimsLen, const bool useAverage) {
  clipByNormCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vClipNorm, vNorm, normShapeInfo, vz, zShapeInfo,
                                                                      dimensions, dimsLen, useAverage);
  if (!sd::DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream)))
    sd::DebugHelper::checkGlobalErrorCode("clipByNorm  failed");

}

//////////////////////////////////////////////////////////////////////////
void clipByNorm(LaunchContext* context, NDArray* input, NDArray* output, const std::vector<LongType>& dimensions,
                NDArray* clipNorm, const bool isInplace, const bool useAverage) {
  NDArray* z = nullptr;

  if (isInplace) {
    z = input;
  } else {
    output->assign(input);
    z = output;
  }
  if (z->lengthOf() == 0) return;
  const std::vector<LongType> dims = clipNormAxes(z->rankOf(), dimensions);

  // The norm of every tensor along dims and its comparison with the clip value stay on the device; with no dims (or
  // dims covering every axis) the whole array is one tensor, whose norm is a scalar the kernel reads at offset 0. A
  // host read of the norm forced a synchronization and could not be captured in a CUDA graph. The kernel reads the
  // clip value as z's type: clipbyavgnorm's from a floating point argument is DOUBLE, and an input clip value may be
  // any type.
  NDArray* clipCast = clipNorm->dataType() == z->dataType() ? nullptr : clipNorm->cast(z->dataType());
  NDArray* clip = clipCast != nullptr ? clipCast : clipNorm;
  NDArray* actualNorms = z->reduceAlongDimension(reduce::Norm2, &dims);

  std::vector<LongType>* dimsToExclude = ShapeUtils::evalDimsToExclude(z->rankOf(), dims.size(), dims.data());

  // clipDims gives (blocks, threads, shared memory)
  dim3 launchDims = clipDims(z->lengthOf());
  PointersManager manager(context, "clipByNorm");

  const LongType* deviceDims = reinterpret_cast<const LongType*>(
      manager.replicatePointer(dimsToExclude->data(), dimsToExclude->size() * sizeof(LongType)));

  NDArray::prepareSpecialUse({z}, {z, actualNorms, clip});

  BUILD_SINGLE_SELECTOR(z->dataType(), clipByNormCudaLauncher,
                        (launchDims.x, launchDims.y, launchDims.z, context->getCudaStream(), clip->specialBuffer(),
                         actualNorms->specialBuffer(), actualNorms->specialShapeInfo(), z->specialBuffer(),
                         z->specialShapeInfo(), deviceDims, dimsToExclude->size(), useAverage),
                        SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({z}, {z, actualNorms, clip});

  // `deviceDims` is uploaded via staged replicatePointer and freed stream-ordered at scope
  // exit; the temporaries' frees are GPU-ordered after their uses. No host sync needed.
  delete dimsToExclude;
  delete actualNorms;
  delete clipCast;
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL static void clipByNormBpCuda(const void* vClipNorm, const void* vx, const LongType* xShapeInfo,  // input
                                       const void* vy, const LongType* yShapeInfo,                         // gradO
                                       const void* vNorm, const LongType* normShapeInfo, const void* vSum,
                                       const LongType* sumShapeInfo, void* vz,
                                       const LongType* zShapeInfo,  // gradI
                                       const LongType* dimensions, const LongType dimsLen, const bool useAverage) {
  using AccT = kernelspec::DoubleOrFloat32AccT<T>;
  const T clipNorm = *reinterpret_cast<const T*>(vClipNorm);
  const T* norm = reinterpret_cast<const T*>(vNorm);
  const T* sum = reinterpret_cast<const T*>(vSum);
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);

  __shared__ LongType zLen, tadLen, totalThreads;
  __shared__ bool sameOffsets;
  __shared__ int zRank, yRank, normRank, sumRank, xRank;
  __shared__ const LongType *zShape;
  __shared__ const LongType *zStride;
  __shared__ const LongType *yStride;
  __shared__ const LongType *normStride;
  __shared__ const LongType *sumStride;
  __shared__ const LongType *xStride;

  if (threadIdx.x == 0) {
    zLen = shape::length(zShapeInfo);
    tadLen = zLen / shape::length(normShapeInfo);
    totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;

    sameOffsets = shape::haveSameShapeAndStrides(xShapeInfo, yShapeInfo, zShapeInfo);

    // Cache ranks
    zRank = shape::rank(zShapeInfo);
    yRank = shape::rank(yShapeInfo);
    normRank = shape::rank(normShapeInfo);
    sumRank = shape::rank(sumShapeInfo);
    xRank = shape::rank(xShapeInfo);

    // Cache shapes and strides
    zShape = shape::shapeOf(zShapeInfo);
    zStride = shape::stride(zShapeInfo);
    yStride = shape::stride(yShapeInfo);
    normStride = shape::stride(normShapeInfo);
    sumStride = shape::stride(sumShapeInfo);
    xStride = shape::stride(xShapeInfo);
  }

  __syncthreads();

  LongType zCoords[SD_MAX_RANK], normCoords[SD_MAX_RANK];

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  for (LongType i = tid; i < zLen; i += totalThreads) {
    INDEX2COORDS(i, zRank, zShape, zCoords);

    LongType zOffset, yOffset;
    COORDS2INDEX(zRank, zStride, zCoords, zOffset);
    if(sameOffsets) {
      yOffset = zOffset;
    } else {
      COORDS2INDEX(yRank, yStride, zCoords, yOffset);
    }

    // deduce norm coords
    for (int j = 0; j < dimsLen; ++j) normCoords[j] = zCoords[dimensions[j]];

    LongType normOffset;
    COORDS2INDEX(normRank, normStride, normCoords, normOffset);

    // The average norm is the plain norm divided in the accumulator and rounded to T once, as in cpu/clip.cpp.
    const T plainNorm = norm[normOffset];
    const T actualNorm =
        useAverage ? static_cast<T>(static_cast<AccT>(plainNorm) / static_cast<AccT>(tadLen)) : plainNorm;

    if (actualNorm > clipNorm) {
      LongType sumOffset, xOffset;
      COORDS2INDEX(sumRank, sumStride, normCoords, sumOffset);
      if(sameOffsets) {
        xOffset = zOffset;
      } else {
        COORDS2INDEX(xRank, xStride, zCoords, xOffset);
      }

      // dL/dx = (clip / a) * (gradO - x * dot(gradO, x) / |x|^2), the dot product taken over the whole tensor and
      // a the norm compared with clip (|x|, or |x| / n for the average norm). `sum` holds that dot product per tensor.
      const T dotVal = sum[sumOffset];
      z[zOffset] = (clipNorm / actualNorm) * (y[yOffset] - (x[xOffset] * dotVal) / (plainNorm * plainNorm));
    } else {
      z[zOffset] = y[yOffset];
    }
  }
}
//////////////////////////////////////////////////////////////////////////
template <typename T>
void clipByNormBp_(LaunchContext* context, NDArray* input, NDArray* gradO, NDArray* gradI,
                   const std::vector<LongType>& dims, NDArray* clipNorm, const bool useAverage) {
  if (gradI->lengthOf() == 0) return;
  // The norm and dot(gradO, input) of every tensor, the comparison with clipNorm and the gradient all stay on the
  // device; the whole array is one tensor when the dimensions cover every axis (its norm and dot product are scalars,
  // which the kernel reads at offset 0). A host read of the norm here forced a synchronization and could not be
  // captured in a CUDA graph.
  NDArray* norms = input->reduceAlongDimension(reduce::Norm2, &dims);
  // dot(gradO, input) of every tensor: the gradient's component along the input. A sum of the input alone only
  // equals it where gradO is the same everywhere in the tensor.
  NDArray* weighted = (*input) * (*gradO);
  NDArray* sums = weighted->reduceAlongDimension(reduce::Sum, &dims);

  std::vector<LongType>* dimsToExclude = ShapeUtils::evalDimsToExclude(gradI->rankOf(), dims.size(), dims.data());

  // clipDims gives (blocks, threads, shared memory); launching it as (threads, blocks) ran ceil(length / 512) threads
  // per block, past the 1024 limit for arrays of more than 512 * 1024 elements.
  dim3 launchDims = clipDims(gradI->lengthOf());
  PointersManager manager(context, "clipByNormBp");

  const LongType* dimensions = reinterpret_cast<const LongType*>(
      manager.replicatePointer(dimsToExclude->data(), dimsToExclude->size() * sizeof(LongType)));

  NDArray::prepareSpecialUse({gradI}, {norms, sums, clipNorm, input, gradO});
  clipByNormBpCuda<T><<<launchDims.x, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
      clipNorm->specialBuffer(), input->specialBuffer(), input->specialShapeInfo(), gradO->specialBuffer(),
      gradO->specialShapeInfo(), norms->specialBuffer(), norms->specialShapeInfo(), sums->specialBuffer(),
      sums->specialShapeInfo(), gradI->specialBuffer(), gradI->specialShapeInfo(), dimensions,
      (LongType)dimsToExclude->size(), useAverage);
  if (!sd::DebugHelper::streamIsBeingCaptured(context->getCudaStream()))
    sd::DebugHelper::checkGlobalErrorCode("clipByNorm  failed");

  NDArray::registerSpecialUse({gradI}, {norms, sums, clipNorm, input, gradO});

  // Staged replicatePointer + stream-ordered temp/array frees: no host sync needed.
  delete dimsToExclude;
  delete norms;
  delete weighted;
  delete sums;
}
BUILD_SINGLE_TEMPLATE( void clipByNormBp_,
                      (sd::LaunchContext * context, NDArray* input, NDArray* gradO, NDArray* gradI,
                          const std::vector<sd::LongType>& dimensions, NDArray* clipNorm, const bool useAverage),
                      SD_FLOAT_TYPES);

//////////////////////////////////////////////////////////////////////////
void clipByNormBp(LaunchContext* context, NDArray* input, NDArray* gradO, NDArray* gradI,
                  const std::vector<LongType>& dimensions, NDArray* clipNorm, const bool useAverage) {
  // The gradient is computed in the type-promotion join (ADR-0166, DataTypeUtils::resultType) of the input's, the
  // gradient's and gradI's types, so no operand is narrowed, and is rounded into gradI's type once, at the store, as
  // in cpu/clip.cpp. When the three agree that is gradI's own type and nothing is converted. The kernel reads every
  // operand, the clip value too, as the join's type: an operand of another type (input 0 may have any) is converted up
  // to it, never reinterpreted.
  const DataType computeType =
      DataTypeUtils::resultType(DataTypeUtils::resultType(gradI->dataType(), gradO->dataType()), input->dataType());
  NDArray* inputCast = input->dataType() == computeType ? nullptr : input->cast(computeType);
  NDArray* gradOCast = gradO->dataType() == computeType ? nullptr : gradO->cast(computeType);
  NDArray* gradIWide = gradI->dataType() == computeType ? nullptr : gradI->cast(computeType);
  NDArray* x = inputCast != nullptr ? inputCast : input;
  NDArray* y = gradOCast != nullptr ? gradOCast : gradO;
  NDArray* z = gradIWide != nullptr ? gradIWide : gradI;
  NDArray* casted = clipNorm->cast(computeType);

  const std::vector<LongType> axes = clipNormAxes(z->rankOf(), dimensions);
  BUILD_SINGLE_SELECTOR(computeType, clipByNormBp_, (context, x, y, z, axes, casted, useAverage), SD_FLOAT_TYPES);
  if (gradIWide != nullptr) gradI->assign(gradIWide);
  delete casted;
  delete inputCast;
  delete gradOCast;
  delete gradIWide;
}

// Each array is clipped in its own output's floating type (the op's shape function), so the arrays need not share
// one. The global norm is accumulated in double, the widest type any of them can have: no array's type decides how
// another's norm is read.
void clipByGlobalNorm(LaunchContext* context, std::vector<NDArray*>& inputs, double clipNorm,
                      memory::Workspace* workspace, std::vector<NDArray*>& outputs, bool isInplace) {
  double sumOfSquares = 0.0;
  for (size_t e = 0; e < inputs.size(); e++) {
    auto output = outputs[e];
    // the copy converts a non-floating input; its norm is taken from the floating copy
    if (output != inputs[e]) output->assign(inputs[e]);
    auto* l2norm = output->reduceNumber(reduce::Norm2);
    const double norm = l2norm->e<double>(0);
    sumOfSquares += norm * norm;
    delete l2norm;
  }

  const double globalNorm = math::sd_sqrt<double, double>(sumOfSquares);
  outputs[inputs.size()]->p(0, globalNorm);
  if (globalNorm <= clipNorm) return;

  const double factor = clipNorm / globalNorm;
  for (size_t e = 0; e < inputs.size(); e++) {
    outputs[e]->applyScalar(scalar::Multiply, factor, outputs[e]);
  }
}

template <typename T>
static void SD_KERNEL clipByValueKernel(void* input, const LongType* inputShape, void* output,
                                        const LongType* outputShape, T valueLow, T valueHigh, T compareLow,
                                        T compareHigh) {
  __shared__ T* outputBuf;
  __shared__ T* inputBuf;
  __shared__ LongType length;
  __shared__ LongType inputRank;
  __shared__ LongType outputRank;
  __shared__ LongType* inputShapePtr;
  __shared__ LongType* outputShapePtr;
  __shared__ LongType* inputStridePtr;
  __shared__ LongType* outputStridePtr;

  if (threadIdx.x == 0) {
    outputBuf = reinterpret_cast<T*>(output);
    inputBuf = reinterpret_cast<T*>(input);
    length = shape::length(inputShape);

    // Cache shape information
    inputRank = shape::rank(inputShape);
    outputRank = shape::rank(outputShape);
    inputShapePtr = shape::shapeOf(inputShape);
    outputShapePtr = shape::shapeOf(outputShape);
    inputStridePtr = shape::stride(inputShape);
    outputStridePtr = shape::stride(outputShape);
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  for (LongType e = tid; e < length; e += step) {
    LongType inputCoords[SD_MAX_RANK];
    LongType outputCoords[SD_MAX_RANK];
    LongType inputOffset;
    LongType outputOffset;

    INDEX2COORDS(e, inputRank, inputShapePtr, inputCoords);
    COORDS2INDEX(inputRank, inputStridePtr, inputCoords, inputOffset);
    INDEX2COORDS(e, outputRank, outputShapePtr, outputCoords);
    COORDS2INDEX(outputRank, outputStridePtr, outputCoords, outputOffset);

    // clip_bound_words.h: the compare is exact in T, high bound first.
    outputBuf[outputOffset] =
        clipWithBoundWords<T>(inputBuf[inputOffset], valueLow, valueHigh, compareLow, compareHigh);
  }
}

template <typename T>
static void clipWithBoundWords_(LaunchContext* context, NDArray* input, const ClipBoundWords<T>& words,
                                NDArray* output) {
  auto stream = context->getCudaStream();
  // prepareSpecialUse makes the input's device side current on this stream.
  NDArray::prepareSpecialUse({output}, {input});
  dim3 launchDims = getLaunchDims("clip");
  clipByValueKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      input->specialBuffer(), input->specialShapeInfo(), output->specialBuffer(), output->specialShapeInfo(),
      words.valueLow, words.valueHigh, words.compareLow, words.compareHigh);
  if (!sd::DebugHelper::streamIsBeingCaptured(stream)) sd::DebugHelper::checkGlobalErrorCode("clipByValue failed");

  NDArray::registerSpecialUse({output}, {input});
}

template <typename T>
static void clipByValue_(LaunchContext* context, NDArray* input, double leftBound, double rightBound,
                         NDArray* output) {
  clipWithBoundWords_<T>(context, input, clipBoundWordsFromDoubles<T>(leftBound, rightBound), output);
}

template <typename T>
static void clipByValueTensors_(LaunchContext* context, NDArray* input, NDArray* leftBound, NDArray* rightBound,
                                NDArray* output) {
  clipWithBoundWords_<T>(context, input, clipBoundWordsFromTensors<T>(leftBound, rightBound), output);
}

void clipByValue(LaunchContext* context, NDArray* input, double leftBound, double rightBound, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), clipByValue_, (context, input, leftBound, rightBound, output),
                        SD_COMMON_TYPES);
}

void clipByValue(LaunchContext* context, NDArray* input, NDArray* leftBound, NDArray* rightBound, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), clipByValueTensors_, (context, input, leftBound, rightBound, output),
                        SD_COMMON_TYPES);
}

BUILD_SINGLE_TEMPLATE( void clipByValue_, (sd::LaunchContext * context, NDArray* input, double leftBound,
    double rightBound, NDArray* output);
, SD_COMMON_TYPES);
BUILD_SINGLE_TEMPLATE( void clipByValueTensors_, (sd::LaunchContext * context, NDArray* input, NDArray* leftBound,
    NDArray* rightBound, NDArray* output);
, SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
