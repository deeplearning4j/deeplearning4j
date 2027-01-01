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
/* Copyright 2016 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

//
//  @author George A. Shulinok <sgazeos@gmail.com>
//
#include <array/NDArrayFactory.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/image_resize.h>

#include "execution/cuda/LaunchDims.h"
#include <system/selective_rendering.h>

#include <memory>
#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// The images are [batch, height, width, channels] arrays. Every kernel below reads the input and writes the output
// through the strides of its array, from the buffer pointer of the array (which already includes the offset of a
// view), so views and arrays of any order work; the kernels that need a dense output (area) get a dense copy for
// other layouts. The temporary device arrays come from the PointersManager, which is safe in a CUDA graph capture
// (and frees them stream-ordered behind the kernels), and the kernels run on the context's stream with no
// synchronization of their own (the one barrier is documented in resizeAreaFunctor_).

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// launch errors of an asynchronous launch; inside a CUDA graph capture nothing has run yet
static SD_INLINE void checkLaunch(cudaStream_t* stream, const char* message) {
  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode(message);
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// blocks and threads of a launch with one thread per output pixel: the named launch dimensions (x = blocks,
// y = threads) give the thread count and cap the grid, the kernels stride over the pixels the grid does not cover
static void pixelLaunch(const dim3& named, LongType pixels, unsigned int& blocks, unsigned int& threads) {
  threads = named.y > 0 ? named.y : 1;
  if (threads > SD_MAX_NUM_THREADS) threads = SD_MAX_NUM_THREADS;
  const LongType needed = math::sd_max<LongType>(1, (pixels + threads - 1) / threads);
  const LongType cap = math::sd_max<LongType>(1, named.x);
  blocks = static_cast<unsigned int>(math::sd_min<LongType>(needed, cap));
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// true when the elements of the array lie as in a dense C-order array (axes of size one may have any stride): its
// buffer pointer plus the linear logical index addresses them
static bool isDenseCOrder(NDArray* array) {
  LongType expected = 1;
  for (int d = array->rankOf() - 1; d >= 0; d--) {
    const LongType extent = array->sizeAt(d);
    if (extent != 1 && array->strideAt(d) != expected) return false;
    expected *= extent;
  }
  return true;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// computeInterpolationWeights kernel: one thread per entry
//      outSize - output length
//      inSize - input size
//      scale - input scale
//      indexStride - the entries' source indices are multiplied by it (the input's stride along the axis) so that
//                    they are offsets into the input
//      interporationData - result (outSize + 1 entries; the last one is a sentinel that holds zeros, as on the CPU)
//
template <class Scaler, typename C>
static SD_KERNEL void computeInterpolationWeights(LongType outSize, LongType inSize, C scale,
                                                  LongType indexStride, BilinearInterpolationData* interpolationData) {
  const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  if (start == 0) {
    interpolationData[outSize].bottomIndex = 0;
    interpolationData[outSize].topIndex = 0;
  }
  for (LongType i = start; i < outSize; i += step) {
    LongType bottomIndex, topIndex;
    C interpolarValue;
    computeBilinearAxisTap<Scaler>(i, scale, inSize, bottomIndex, topIndex, interpolarValue);
    interpolationData[i].bottomIndex = bottomIndex * indexStride;
    interpolationData[i].topIndex = topIndex * indexStride;
    interpolationData[i].interpolarValue = interpolarValue;
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// resize image with bilinear interpolation algorithm kernel: one thread per output pixel (grid-stride over batch *
// outHeight * outWidth), the channels of the pixel in a loop. The weights xs_ hold offsets along the input's width
// axis, the weights ys_ plain row indices. Bilinear arithmetic is DOUBLE for every storage type on every artifact
// (ADR-0134) and rounds once into Z.
//
template <typename T, typename Z, typename C = double>
static SD_KERNEL void resizeImageKernel(T const* input, Z* output, LongType batchSize, LongType outHeight,
                                        LongType outWidth, LongType channels, LongType inBatchStride,
                                        LongType inRowStride, LongType inChannelStride, LongType outBatchStride,
                                        LongType outRowStride, LongType outColumnStride, LongType outChannelStride,
                                        BilinearInterpolationData const* xs_, BilinearInterpolationData const* ys_) {
  const LongType pixels = batchSize * outHeight * outWidth;
  const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType pixel = start; pixel < pixels; pixel += step) {
    const LongType x = pixel % outWidth;
    const LongType y = (pixel / outWidth) % outHeight;
    const LongType batch = pixel / (outWidth * outHeight);

    const T* pX = input + batch * inBatchStride;
    const T* ys_input_lower_ptr = pX + ys_[y].bottomIndex * inRowStride;
    const T* ys_input_upper_ptr = pX + ys_[y].topIndex * inRowStride;
    const C yVal = ys_[y].interpolarValue;
    const LongType xsBottom = xs_[x].bottomIndex;
    const LongType xsTop = xs_[x].topIndex;
    const C xVal = xs_[x].interpolarValue;
    Z* pZ = output + batch * outBatchStride + y * outRowStride + x * outColumnStride;
    // process interpolation for all channels
    for (LongType c = 0; c < channels; c++) {
      const LongType channelOffset = c * inChannelStride;
      const C topLeft = static_cast<C>(ys_input_lower_ptr[xsBottom + channelOffset]);
      const C topRight = static_cast<C>(ys_input_lower_ptr[xsTop + channelOffset]);
      const C bottomLeft = static_cast<C>(ys_input_upper_ptr[xsBottom + channelOffset]);
      const C bottomRight = static_cast<C>(ys_input_upper_ptr[xsTop + channelOffset]);
      const C top = imageResizeLerp<C>(topLeft, topRight, xVal);
      const C bottom = imageResizeLerp<C>(bottomLeft, bottomRight, xVal);
      pZ[c * outChannelStride] = static_cast<Z>(imageResizeLerp<C>(top, bottom, yVal));
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Bilinear's scales, positions, weights and cascade are DOUBLE for every storage type (ADR-0134).
template <typename T, typename F, typename C = double>
static Status resizeBilinearFunctor_(LaunchContext* context, NDArray * images, int const width,
                                         int const height, bool const alignCorners, bool const halfPixelCenter,
                                         NDArray* output) {
  const LongType batchSize = images->sizeAt(0);
  const LongType inHeight = images->sizeAt(1);
  const LongType inWidth = images->sizeAt(2);
  const LongType channels = images->sizeAt(3);

  const LongType outHeight = output->sizeAt(1);
  const LongType outWidth = output->sizeAt(2);

  // Handle no-op resizes efficiently.
  if (outHeight == inHeight && outWidth == inWidth) {
    output->assign(images);
    return Status::OK;
  }
  if (output->lengthOf() == 0) return Status::OK;

  C heightScale = ImageResizerStateT<C>::calculateResizeScale(inHeight, outHeight, alignCorners);
  C widthScale = ImageResizerStateT<C>::calculateResizeScale(inWidth, outWidth, alignCorners);

  auto stream = context->getCudaStream();
  PointersManager pm(context, "resizeBilinear");
  auto xs_ = reinterpret_cast<BilinearInterpolationData*>(
      pm.allocateDevMem(sizeof(BilinearInterpolationData) * (outWidth + 1)));
  auto ys_ = reinterpret_cast<BilinearInterpolationData*>(
      pm.allocateDevMem(sizeof(BilinearInterpolationData) * (outHeight + 1)));

  NDArray::prepareSpecialUse({output}, {images});

  // Compute the cached interpolation weights on the x and y dimensions: the x weights as offsets along the input's
  // width axis, the y weights as row indices.
  const dim3 weightDims = getLaunchDims("image_resize_interp_weights");
  const LongType inColumnStride = images->strideAt(2);
  if (halfPixelCenter) {
    computeInterpolationWeights<HalfPixelScaler><<<weightDims.x, weightDims.y, 0, *stream>>>(outHeight, inHeight, heightScale, 1, ys_);
    computeInterpolationWeights<HalfPixelScaler>
        <<<weightDims.x, weightDims.y, 0, *stream>>>(outWidth, inWidth, widthScale, inColumnStride, xs_);
  } else {
    computeInterpolationWeights<LegacyScaler><<<weightDims.x, weightDims.y, 0, *stream>>>(outHeight, inHeight, heightScale, 1, ys_);
    computeInterpolationWeights<LegacyScaler><<<weightDims.x, weightDims.y, 0, *stream>>>(outWidth, inWidth, widthScale, inColumnStride, xs_);
  }
  checkLaunch(stream, "computeInterpolationWeights failed: ");

  unsigned int blocks, threads;
  pixelLaunch(getLaunchDims("image_resize"), batchSize * outHeight * outWidth, blocks, threads);
  resizeImageKernel<T, F, C><<<blocks, threads, 0, *stream>>>(
      reinterpret_cast<T const*>(images->specialBuffer()), reinterpret_cast<F*>(output->specialBuffer()), batchSize,
      outHeight, outWidth, channels, images->strideAt(0), images->strideAt(1), images->strideAt(3),
      output->strideAt(0), output->strideAt(1), output->strideAt(2), output->strideAt(3), xs_, ys_);
  checkLaunch(stream, "resizeImageKernel failed: ");

  NDArray::registerSpecialUse({output}, {images});

  return Status::OK;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
Status resizeBilinearFunctor(LaunchContext* context, NDArray * images, int width, int height,
                                 bool const alignCorners, bool const halfPixelCenter, NDArray* output) {
  if (!imageResizeTypesValid(images, output))
    return Logger::logStatusMsg(Status::BAD_INPUT, "resize_bilinear: invalid input/output dtype pair");
  BUILD_DOUBLE_SELECTOR(images->dataType(), output->dataType(), return resizeBilinearFunctor_,
                        (context, images, width, height, alignCorners, halfPixelCenter, output), SD_NUMERIC_TYPES,
                        SD_FLOAT_TYPES);
  // reached only for a type the selector rejected (its default throws where exceptions are enabled)
  return Logger::logStatusMsg(Status::VALIDATION, "helpers::resizeBilinear: unsupported data type.");
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// resize by interpolation nearest neighbor algorithm kernel: one thread per output pixel (grid-stride over
// batch * outHeight * outWidth), so any batch size and output size is covered by a capped grid; the channels of the
// pixel are copied in a loop. Input and output are read and written through their strides.
//
template <typename T, typename Z, typename Scaler, typename C = ResizeWorkType<Z>>
static SD_KERNEL void resizeNeighborKernel(T const* input, LongType const* inputShape, Z* output,
                                           LongType const* outputShape, LongType batchSize, LongType inWidth,
                                           LongType inHeight, LongType outWidth, LongType outHeight, LongType channels,
                                           C widthScale, C heightScale, NearestMode nearestMode) {
  const LongType* inStride = shape::stride(inputShape);
  const LongType* outStride = shape::stride(outputShape);
  const LongType pixels = batchSize * outHeight * outWidth;
  const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  for (LongType pixel = start; pixel < pixels; pixel += step) {
    const LongType x = pixel % outWidth;
    const LongType y = (pixel / outWidth) % outHeight;
    const LongType b = pixel / (outWidth * outHeight);

    const LongType inY = resizeNearestAxisIndex<Scaler>(y, static_cast<C>(heightScale), nearestMode, inHeight, outHeight);
    const LongType inX = resizeNearestAxisIndex<Scaler>(x, static_cast<C>(widthScale), nearestMode, inWidth, outWidth);

    const T* source = input + b * inStride[0] + inY * inStride[1] + inX * inStride[2];
    Z* target = output + b * outStride[0] + y * outStride[1] + x * outStride[2];
    for (LongType c = 0; c < channels; c++) {
      target[c * outStride[3]] = static_cast<Z>(source[c * inStride[3]]);
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// resizeNeighborFunctor - main algorithm by nearest neighbor
//
template <typename T, typename Z, typename C = ResizeWorkType<Z>>
Status resizeNeighborFunctor_(LaunchContext* context, NDArray * images, int const width, int const height,
                                  CoordinateTransformationMode coorMode, NearestMode nearestMode, bool alignCorner,
                                  NDArray* output, double explicitHeightScale = 0.0, double explicitWidthScale = 0.0) {
  const LongType batchSize = images->sizeAt(0);
  const LongType inHeight = images->sizeAt(1);
  const LongType inWidth = images->sizeAt(2);
  const LongType channels = images->sizeAt(3);

  const LongType outHeight = output->sizeAt(1);
  const LongType outWidth = output->sizeAt(2);

  // Handle no-op resizes efficiently when no non-unit explicit scale overrides coordinates.
  const bool explicitNonUnitScale =
      (explicitHeightScale > 0.0 && explicitHeightScale != 1.0) ||
      (explicitWidthScale > 0.0 && explicitWidthScale != 1.0);
  if (!explicitNonUnitScale && outHeight == inHeight && outWidth == inWidth) {
    output->assign(images);
    return Status::OK;
  }
  if (output->lengthOf() == 0) return Status::OK;

  C heightScale = ImageResizerStateT<C>::calculateResizeScale(inHeight, outHeight, alignCorner, explicitHeightScale);
  C widthScale = ImageResizerStateT<C>::calculateResizeScale(inWidth, outWidth, alignCorner, explicitWidthScale);

  auto stream = context->getCudaStream();
  NDArray::prepareSpecialUse({output}, {images});

  const T* imagesBuffer = reinterpret_cast<const T*>(images->specialBuffer());
  Z* outputBuffer = reinterpret_cast<Z*>(output->specialBuffer());
  const LongType* imagesShapeInfo = images->specialShapeInfo();
  const LongType* outputShapeInfo = output->specialShapeInfo();

  dim3 neightborDims = resizeNeighborDims(batchSize, outHeight, outWidth);
  switch (coorMode) {
    case ASYMMETRIC:
      resizeNeighborKernel<T, Z, LegacyScaler><<<neightborDims.x, neightborDims.y, neightborDims.z, *stream>>>(
          imagesBuffer, imagesShapeInfo, outputBuffer, outputShapeInfo, batchSize, inWidth, inHeight, outWidth,
          outHeight, channels, widthScale, heightScale, nearestMode);
      break;
    case HALF_PIXEL:
      resizeNeighborKernel<T, Z, HalfPixelScaler><<<neightborDims.x, neightborDims.y, neightborDims.z, *stream>>>(
          imagesBuffer, imagesShapeInfo, outputBuffer, outputShapeInfo, batchSize, inWidth, inHeight, outWidth,
          outHeight, channels, widthScale, heightScale, nearestMode);
      break;
    case HALF_PIXEL_NN:
      resizeNeighborKernel<T, Z, HalfPixelScalerNN><<<neightborDims.x, neightborDims.y, neightborDims.z, *stream>>>(
          imagesBuffer, imagesShapeInfo, outputBuffer, outputShapeInfo, batchSize, inWidth, inHeight, outWidth,
          outHeight, channels, widthScale, heightScale, nearestMode);
      break;
    case PYTORCH_HALF_PIXEL:
      resizeNeighborKernel<T, Z, PyTorchHalfPixelScaler><<<neightborDims.x, neightborDims.y, neightborDims.z, *stream>>>(
          imagesBuffer, imagesShapeInfo, outputBuffer, outputShapeInfo, batchSize, inWidth, inHeight, outWidth,
          outHeight, channels, widthScale, heightScale, nearestMode);
      break;
    default:
      resizeNeighborKernel<T, Z, HalfPixelScaler><<<neightborDims.x, neightborDims.y, neightborDims.z, *stream>>>(
          imagesBuffer, imagesShapeInfo, outputBuffer, outputShapeInfo, batchSize, inWidth, inHeight, outWidth,
          outHeight, channels, widthScale, heightScale, nearestMode);
      break;
  };
  checkLaunch(stream, "resizeNeighborKernel failed: ");

  NDArray::registerSpecialUse({output}, {images});

  return Status::OK;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
Status resizeNeighborFunctor(LaunchContext* context, NDArray * images, int const width, int const height,
                                 CoordinateTransformationMode coorMode, NearestMode nearestMode, bool alignCorner,
                                 NDArray* output, double explicitHeightScale, double explicitWidthScale) {
  if (!imageResizeTypesValid(images, output, true))
    return Logger::logStatusMsg(Status::BAD_INPUT, "resize_nearest_neighbor: invalid input/output dtype pair");
  // Nearest-neighbor resize copies pixels with zero arithmetic; pre-cast mixed-dtype inputs once
  // to output->dataType() (zero-copy when same type) so we instantiate 12x3 instead of 112x3 kernels.
  std::unique_ptr<NDArray> castedImages;
  NDArray* src = images;
  if (images->dataType() != output->dataType()) {
    castedImages.reset(images->cast(output->dataType()));
    src = castedImages.get();
  }
  if (output->isZ()) {
    BUILD_SINGLE_SELECTOR_TWICE(output->dataType(), return resizeNeighborFunctor_,
                                (context, src, width, height, coorMode, nearestMode, alignCorner, output,
                                 explicitHeightScale, explicitWidthScale),
                                SD_INTEGER_TYPES);
  } else {
    BUILD_SINGLE_SELECTOR_TWICE(output->dataType(), return resizeNeighborFunctor_,
                                (context, src, width, height, coorMode, nearestMode, alignCorner, output,
                                 explicitHeightScale, explicitWidthScale),
                                SD_FLOAT_TYPES);
  }
  return Logger::logStatusMsg(Status::VALIDATION, "helpers::resizeNeighbor: unsupported data type.");
}


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Bicubic interpolation
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// weights and source indices of the output columns (or rows) for the bicubic resize: one thread per entry. The
// indices are multiplied by indexStride (the input's stride along the axis), so they are offsets into the input.
template <typename Scaler, typename C>
static SD_KERNEL void computeBicubicWeightsKernel(C const* coeffsTable, C scale, LongType count,
                                                  LongType limit, bool excludeOutside, LongType indexStride,
                                                  WeightsAndIndicesT<C>* weights) {
  const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType i = start; i < count; i += step) {
    WeightsAndIndicesT<C>* wai = weights + i;
    getWeightsAndIndices<Scaler>(coeffsTable, scale, i, limit, wai, excludeOutside, count);
    wai->_index0 *= indexStride;
    wai->_index1 *= indexStride;
    wai->_index2 *= indexStride;
    wai->_index3 *= indexStride;
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// bicubic interpolation: one thread per output pixel (grid-stride over batch * outHeight * outWidth), the channels of
// the pixel in a loop. Each of the four columns the pixel reads is interpolated along y first and the four results
// along x, as the CPU does (which caches the columns it shares with the previous pixel: the values are the same). The
// Interpolation uses the resolved work type and rounds once to floating output storage Z.
template <typename T, typename Z, typename C = ResizeWorkType<Z>>
static SD_KERNEL void bicubicInterpolateKernel(T const* inputPtr, Z* outputPtr, LongType batchSize,
                                               LongType outHeight, LongType outWidth, LongType channels,
                                               LongType inBatchStride, LongType inChannelStride,
                                               LongType outBatchStride, LongType outRowStride,
                                               LongType outColumnStride, LongType outChannelStride,
                                               WeightsAndIndicesT<C> const* yWais, WeightsAndIndicesT<C> const* xWais) {
  const LongType pixels = batchSize * outHeight * outWidth;
  const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType pixel = start; pixel < pixels; pixel += step) {
    const LongType x = pixel % outWidth;
    const LongType y = (pixel / outWidth) % outHeight;
    const LongType batch = pixel / (outWidth * outHeight);

    const WeightsAndIndicesT<C>& yWai = yWais[y];
    const WeightsAndIndicesT<C>& xWai = xWais[x];
    const T* pInput = inputPtr + batch * inBatchStride;
    // the row indices of yWai are offsets into the input
    const T* y_ptr_0 = pInput + yWai._index0;
    const T* y_ptr_1 = pInput + yWai._index1;
    const T* y_ptr_2 = pInput + yWai._index2;
    const T* y_ptr_3 = pInput + yWai._index3;
    Z* pOutput = outputPtr + batch * outBatchStride + y * outRowStride + x * outColumnStride;

    for (LongType c = 0; c < channels; ++c) {
      C cachedValue[4];
      for (int i = 0; i < 4; ++i) {
        cachedValue[i] = computeYInterpolation(i, c * inChannelStride, yWai, y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, xWai);
      }
      pOutput[c * outChannelStride] =
          static_cast<Z>(compute(cachedValue, xWai._weight0, xWai._weight1, xWai._weight2, xWai._weight3));
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T, typename Z, typename Scaler, typename C = ResizeWorkType<Z>>
static void bicubicInterpolateWithCaching(LaunchContext* context, NDArray * image,
                                          const ImageResizerStateT<C>& resizerState, const double coefficient,
                                          bool exclude_outside, NDArray* output) {
  const LongType batchSize = resizerState.batchSize;
  const LongType outHeight = resizerState.outHeight;
  const LongType outWidth = resizerState.outWidth;
  const LongType channels = resizerState.channels;
  if (output->lengthOf() == 0) return;

  auto stream = context->getCudaStream();
  PointersManager pm(context, "resizeBicubic");

  // Coefficients table in the resolved work type (2 * 1025 entries), computed on the host:
  // https://en.wikipedia.org/wiki/Bicubic_interpolation
  std::vector<C> table((kTableSize + 1) * 2);
  KeysCubicKernelFunc<C> kernel(static_cast<C>(coefficient));
  for (LongType i = 0; i <= kTableSize; ++i) {
    C x = static_cast<C>(i) / static_cast<C>(kTableSize);
    table[i * 2] = kernel.calc_less1pt0(x);
    x += C(1);
    table[i * 2 + 1] = kernel.calc_less2pt0(x);
  }
  auto coeffsTable = reinterpret_cast<C*>(pm.replicatePointer(table.data(), table.size() * sizeof(C)));
  auto xWais = reinterpret_cast<WeightsAndIndicesT<C>*>(pm.allocateDevMem(sizeof(WeightsAndIndicesT<C>) * outWidth));
  auto yWais = reinterpret_cast<WeightsAndIndicesT<C>*>(pm.allocateDevMem(sizeof(WeightsAndIndicesT<C>) * outHeight));

  const dim3 weightDims = getLaunchDims("image_resize_interp_weights");
  computeBicubicWeightsKernel<Scaler><<<weightDims.x, weightDims.y, 0, *stream>>>(
      coeffsTable, resizerState.widthScale, outWidth, resizerState.inWidth, exclude_outside, resizerState.wStride,
      xWais);
  computeBicubicWeightsKernel<Scaler><<<weightDims.x, weightDims.y, 0, *stream>>>(
      coeffsTable, resizerState.heightScale, outHeight, resizerState.inHeight, exclude_outside,
      resizerState.hStride, yWais);
  checkLaunch(stream, "computeBicubicWeightsKernel failed: ");

  unsigned int blocks, threads;
  pixelLaunch(getLaunchDims("image_resize"), batchSize * outHeight * outWidth, blocks, threads);
  bicubicInterpolateKernel<T, Z><<<blocks, threads, 0, *stream>>>(
      reinterpret_cast<T const*>(image->specialBuffer()), reinterpret_cast<Z*>(output->specialBuffer()),
      batchSize, outHeight, outWidth, channels, resizerState.bStride, resizerState.cStride, output->strideAt(0),
      output->strideAt(1), output->strideAt(2), output->strideAt(3), yWais, xWais);
  checkLaunch(stream, "bicubicInterpolateKernel failed: ");
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// The legacy bicubic resize of resize_images: the coordinates of the ASYMMETRIC mode, the border pixels repeated and
// the ordinary (OpenCV) coefficient, as resize_bicubic does without half pixel centers. (The two flags are the
// resize_images arguments: align corners, and antialias, which does not apply to this resize.)
Status resizeBicubicFunctor(LaunchContext* context, NDArray * image, int width, int height,
                                bool alignCorners, bool antialias, NDArray* output) {
  return resizeBicubicFunctorA(context, image, width, height, alignCorners, ASYMMETRIC, false,
                               KeysCubicKernelFunc<float>::ORDINARY_COEF, output);
}
// ------------------------------------------------------------------------------------------------------------------ //

template <typename C>
static SD_KERNEL void fillInterpolationCache(CachedInterpolationT<C, LongType>* xCached, LongType cacheLen, LongType inWidth,
                                             C widthScale) {
  const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType increment = static_cast<LongType>(gridDim.x) * blockDim.x;

  for (LongType x = start; x < cacheLen; x += increment) {
    xCached[x] = resizeAreaAxisCache(x, widthScale, inWidth);
  }
}

// ------------------------------------------------------------------------------------------------------------------ //

// resizeAreaKernel: one thread per output row of every image. The input rows that contribute to an output row (at
// most cacheStride of them) are cached in the thread's slice of cachePool, a [batch, outHeight, cacheStride] array.
template <typename T, typename Z, typename C = ResizeWorkType<Z>>
static SD_KERNEL void resizeAreaKernel(ImageResizerStateT<C> const* pSt, CachedInterpolationT<C, LongType> const* caches, C scale,
                                       T const* inputPtr, Z* outputPtr, ScaleCache<T, C>* cachePool,
                                       LongType cacheStride) {
  for (LongType batch = blockIdx.x; batch < pSt->batchSize; batch += gridDim.x) {
    for (LongType y = threadIdx.x; y < pSt->outHeight; y += blockDim.x) {
      const C inY = y * pSt->heightScale;
      const C inY1 = (y + 1) * pSt->heightScale;
      // The start and end height indices of all the cells that could
      // contribute to the target cell.
      LongType yStart, yEnd;
      resizeAreaAxisSpan(y, pSt->heightScale, yStart, yEnd);
      auto scalesDim = yEnd - yStart;
      auto yScaleCache = cachePool + (batch * pSt->outHeight + y) * cacheStride;

      Z* output = outputPtr + (batch * pSt->outHeight + y) * pSt->channels * pSt->outWidth;
      for (LongType i = yStart, k = 0; i < yEnd; ++i, ++k) {
        yScaleCache[k].yScale = resizeAreaSpanWeight(i, pSt->heightScale, inY, inY1);
        yScaleCache[k].yPtr = inputPtr + (batch * pSt->bStride + bound(i, pSt->inHeight) * pSt->hStride);
      }

      if (pSt->channels == 3) {
        for (LongType x = 0; x < pSt->outWidth; ++x) {
          const CachedInterpolationT<C, LongType>& xCache = caches[x];
          computePatchSumOf3Channels<T>(scale, *pSt, yScaleCache, scalesDim, xCache, output);
          output += pSt->channels;
        }
      } else {
        for (LongType x = 0; x < pSt->outWidth; ++x) {
          const CachedInterpolationT<C, LongType>& xCache = caches[x];
          computePatchSum<T>(scale, *pSt, yScaleCache, scalesDim, xCache, output);
          output += pSt->channels;
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Area accumulates in the resolved work type and stores into dense C-order output storage Z.
template <typename T, typename Z, typename C = ResizeWorkType<Z>>
static void resizeArea(LaunchContext* context, PointersManager& pm, ImageResizerStateT<C> const& st,
                       CachedInterpolationT<C, LongType>* cache, NDArray * input, Z* outputPtr) {
  auto stream = context->getCudaStream();
  T const* inputPtr = reinterpret_cast<T const*>(input->specialBuffer());
  C scale = 1.f / (st.heightScale * st.widthScale);

  // the resize state on the device (the manager stages the host copy so that it survives a CUDA graph capture)
  auto pSt = reinterpret_cast<ImageResizerStateT<C>*>(pm.replicatePointer(&st, sizeof(ImageResizerStateT<C>)));

  // An output row reads at most ceil(heightScale) + 1 input rows (+ 1 for coordinate rounding).
  const LongType cacheStride = static_cast<LongType>(math::sd_ceil<C, LongType>(st.heightScale)) + 2;
  auto cachePool = reinterpret_cast<ScaleCache<T, C>*>(
      pm.allocateDevMem(sizeof(ScaleCache<T, C>) * st.batchSize * st.outHeight * cacheStride));

  const dim3 launchDims = getLaunchDims("image_resize");
  resizeAreaKernel<T, Z><<<launchDims.x, launchDims.y, 0, *stream>>>(pSt, cache, scale, inputPtr, outputPtr, cachePool,
                                                                   cacheStride);
  checkLaunch(stream, "resizeAreaKernel failed: ");
}
// ------------------------------------------------------------------------------------------------------------------ //
template <typename T, typename Z, typename C = ResizeWorkType<Z>>
Status resizeAreaFunctor_(LaunchContext* context, NDArray * image, int const width, int const height,
                          bool const alignCorners, NDArray* output) {
  ImageResizerStateT<C> st(alignCorners, false);  // Create resize info
  auto res = st.validateAndCalculateOutputSize(image, width, height);
  if (Status::OK != res) return res;
  if (output->lengthOf() == 0) return Status::OK;

  // the kernel writes the output as a dense C-order array: other layouts go through a dense copy
  NDArray* target = output;
  NDArray* staged = nullptr;
  if (!isDenseCOrder(output)) {
    staged = NDArrayFactory::create('c', {output->sizeAt(0), output->sizeAt(1), output->sizeAt(2), output->sizeAt(3)},
                                    output->dataType(), context);
    target = staged;
  }

  auto stream = context->getCudaStream();
  PointersManager pm(context, "resizeArea");
  auto xCached = reinterpret_cast<CachedInterpolationT<C, LongType>*>(pm.allocateDevMem(sizeof(CachedInterpolationT<C, LongType>) * st.outWidth));
  NDArray::prepareSpecialUse({target}, {image});

  const dim3 cacheDims = getLaunchDims("image_resize_fill_interp");
  fillInterpolationCache<<<cacheDims.x, cacheDims.y, 0, *stream>>>(xCached, st.outWidth, st.inWidth, st.widthScale);
  checkLaunch(stream, "fillInterpolationCache failed: ");
  resizeArea<T, Z>(context, pm, st, xCached, image, reinterpret_cast<Z*>(target->specialBuffer()));

  NDArray::registerSpecialUse({target}, {image});

  if (staged != nullptr) {
    // No host barrier. The kernels above and the copy into the output run on the same stream (every LaunchContext of a
    // thread resolves getCudaStream() to the thread's exec stream, or to the DSP gap stream), so the copy is
    // stream-ordered after them. staged is released by DataBuffer::deleteSpecial, which frees it on a stream ordered
    // after its write event and every recorded use; the temporaries of pm are released stream-ordered on this
    // stream by ~PointersManager (CudaMemoryPool::free).
    output->assign(staged);
    delete staged;
  }
  return res;
}
Status resizeAreaFunctor(LaunchContext* context, NDArray * image, int const width, int const height,
                             bool const alignCorners, NDArray* output) {
  if (!imageResizeTypesValid(image, output))
    return Logger::logStatusMsg(Status::BAD_INPUT, "resize_area: invalid input/output dtype pair");
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeAreaFunctor_,
                        (context, image, width, height, alignCorners, output), SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION, "helpers::resizeArea: unsupported data type.");
}

// ------------------------------------------------------------------------------------------------------------------ //
// simplified bicubic resize without antialiasing, into an output of type Z
//
template <typename T, typename Z, typename C = ResizeWorkType<Z>>
static Status resizeBicubicByMode(LaunchContext* context, NDArray * image, const ImageResizerStateT<C>& st,
                                  CoordinateTransformationMode coorMode, bool exclude_outside, double coefficient,
                                  NDArray* output) {
  switch (coorMode) {
    case ASYMMETRIC:
      bicubicInterpolateWithCaching<T, Z, LegacyScaler>(context, image, st, coefficient, exclude_outside, output);
      return Status::OK;
    case HALF_PIXEL:
      bicubicInterpolateWithCaching<T, Z, HalfPixelScaler>(context, image, st, coefficient, exclude_outside, output);
      return Status::OK;
    case HALF_PIXEL_NN:
      bicubicInterpolateWithCaching<T, Z, HalfPixelScalerNN>(context, image, st, coefficient, exclude_outside, output);
      return Status::OK;
    case PYTORCH_HALF_PIXEL:
      bicubicInterpolateWithCaching<T, Z, PyTorchHalfPixelScaler>(context, image, st, coefficient, exclude_outside, output);
      return Status::OK;
  }
  return Logger::logStatusMsg(Status::BAD_INPUT, "resize_bicubic: Wrong coordinate transformation mode");
}

template <typename T, typename Z, typename C = ResizeWorkType<Z>>
Status resizeBicubicFunctorA_(LaunchContext* context, NDArray * image, int const width, int const height,
                              bool const alignCorners, CoordinateTransformationMode coorMode, bool exclude_outside,
                              double coefficient, NDArray* output,
                              double explicitHeightScale = 0.0, double explicitWidthScale = 0.0) {
  ImageResizerStateT<C> st(alignCorners, coorMode == HALF_PIXEL || coorMode == PYTORCH_HALF_PIXEL,
                       context->getCudaStream());  // align_corners, half_pixel_align
  NDArray::prepareSpecialUse({output}, {image});
  Status res = st.validateAndCreateOutput(image, width, height, explicitHeightScale, explicitWidthScale);
  if (res == Status::OK) {
    res = resizeBicubicByMode<T, Z>(context, image, st, coorMode, exclude_outside, coefficient, output);
  }
  NDArray::registerSpecialUse({output}, {image});
  return res;
}
Status resizeBicubicFunctorA(LaunchContext* context, NDArray * image, int const width, int const height,
                                 bool const alignCorners, CoordinateTransformationMode coorMode, bool exclude_outside,
                                 double coefficient, NDArray* output,
                                 double explicitHeightScale, double explicitWidthScale) {
  if (!imageResizeTypesValid(image, output))
    return Logger::logStatusMsg(Status::BAD_INPUT, "resize_bicubic: invalid input/output dtype pair");
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeBicubicFunctorA_,
                        (context, image, width, height, alignCorners, coorMode, exclude_outside, coefficient, output,
                         explicitHeightScale, explicitWidthScale),
                        SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION, "helpers::resizeBicubic: unsupported data type.");
}
// ------------------------------------------------------------------------------------------------------------------ //
Status resizeImagesFunctor(LaunchContext* context, NDArray * image, int const width, int const height,
                               ImageResizeMethods method, bool alignCorners, NDArray* output) {
  switch (method) {
    case kResizeBilinear:
      return resizeBilinearFunctor(context, image, width, height, alignCorners, false, output);
    case kResizeNearest:
      return resizeNeighborFunctor(context, image, width, height, ASYMMETRIC,
                                   alignCorners ? ROUND_PREFER_CEIL : FLOOR, alignCorners,
                                   output);
    case kResizeBicubic:
      return resizeBicubicFunctor(context, image, width, height, alignCorners, false, output);
    case kResizeArea:
      return resizeAreaFunctor(context, image, width, height, alignCorners, output);
    default:
      return Logger::logStatusMsg(Status::BAD_INPUT, "helper::resizeImagesFunctor: Wrong resize method");
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// --------------------------------------------------------------------------------------------------------------- //
// Crop and Resize helper implementation
// -------------------------------------------------------------------------------------------------------------- //
// cropAndResize kernel: a block per box (grid-stride over the boxes), its threads stride over the pixels of the box's
// crop, and a thread computes all the channels of its pixel. The images, the boxes, the indices and the crops are read
// and written through their strides, from their buffer pointers (which include the offset of a view). Type of
// input(images) and output should be the same.
//
// The sample positions and the interpolation are computed in double when the images or the boxes are DOUBLE, in float
// otherwise, as on the CPU. The crop of a box that names no image of the batch, and every sample position outside the
// image, is the extrapolation value.
template <typename T, typename Z, typename I>
static SD_KERNEL void cropAndResizeKernel(T const* images, LongType const* imagesShape, Z const* boxes,
                                          LongType const* boxesShape, I const* indices, LongType const* indexShape,
                                          int method, double extrapolationVal, T* output, LongType const* outputShape,
                                          LongType numBoxes, LongType cropHeight, LongType cropWidth,
                                          LongType batchSize, LongType imageHeight, LongType imageWidth,
                                          LongType depth) {
  using PosT =
      typename std::conditional<std::is_same<T, double>::value || std::is_same<Z, double>::value, double, float>::type;
  const LongType* imageStride = shape::stride(imagesShape);
  const LongType* boxStride = shape::stride(boxesShape);
  const LongType* outStride = shape::stride(outputShape);
  const LongType iRank = shape::rank(indexShape);
  const LongType* iShape = shape::shapeOf(indexShape);
  const LongType* iStride = shape::stride(indexShape);
  const LongType cropPixels = cropHeight * cropWidth;

  for (LongType b = blockIdx.x; b < numBoxes; b += gridDim.x) {
    const Z* box = boxes + b * boxStride[0];
    const PosT y1 = static_cast<PosT>(box[0]);
    const PosT x1 = static_cast<PosT>(box[boxStride[1]]);
    const PosT y2 = static_cast<PosT>(box[2 * boxStride[1]]);
    const PosT x2 = static_cast<PosT>(box[3 * boxStride[1]]);

    // the box's image, read through the strides of the indices
    LongType iCoords[SD_MAX_RANK];
    LongType iOffset;
    INDEX2COORDS(b, iRank, iShape, iCoords);
    COORDS2INDEX(iRank, iStride, iCoords, iOffset);
    const LongType bIn = static_cast<LongType>(indices[iOffset]);
    const bool inBatch = bIn >= 0 && bIn < batchSize;
    const T* image = inBatch ? images + bIn * imageStride[0] : images;

    const PosT heightScale = cropResizeScale<PosT>(y1, y2, imageHeight, cropHeight);
    const PosT widthScale = cropResizeScale<PosT>(x1, x2, imageWidth, cropWidth);

    for (LongType pixel = threadIdx.x; pixel < cropPixels; pixel += blockDim.x) {
      const LongType y = pixel / cropWidth;
      const LongType x = pixel % cropWidth;
      T* crop = output + b * outStride[0] + y * outStride[1] + x * outStride[2];

      const PosT inY = cropResizeCoordinate<PosT>(y1, y2, imageHeight, cropHeight, y, heightScale);
      const PosT inX = cropResizeCoordinate<PosT>(x1, x2, imageWidth, cropWidth, x, widthScale);

      // outside the image (a position that is not a number is outside too, so it never addresses the images)
      if (!inBatch || !(inY >= 0 && inY <= imageHeight - 1 && inX >= 0 && inX <= imageWidth - 1)) {
        for (LongType d = 0; d < depth; d++) {
          crop[d * outStride[3]] = static_cast<T>(extrapolationVal);
        }
        continue;
      }

      if (method == 0 /* bilinear */) {
        const LongType topYIndex = sd::sd_cast<PosT, LongType>(math::p_floor<PosT>(inY));
        const LongType bottomYIndex = sd::sd_cast<PosT, LongType>(math::p_ceil<PosT>(inY));
        const PosT yLerp = inY - topYIndex;
        const LongType leftXIndex = sd::sd_cast<PosT, LongType>(math::p_floor<PosT>(inX));
        const LongType rightXIndex = sd::sd_cast<PosT, LongType>(math::p_ceil<PosT>(inX));
        const PosT xLerp = inX - leftXIndex;

        const T* topRow = image + topYIndex * imageStride[1];
        const T* bottomRow = image + bottomYIndex * imageStride[1];
        const LongType leftOffset = leftXIndex * imageStride[2];
        const LongType rightOffset = rightXIndex * imageStride[2];
        for (LongType d = 0; d < depth; d++) {
          const LongType channelOffset = d * imageStride[3];
          const PosT topLeft = static_cast<PosT>(topRow[leftOffset + channelOffset]);
          const PosT topRight = static_cast<PosT>(topRow[rightOffset + channelOffset]);
          const PosT bottomLeft = static_cast<PosT>(bottomRow[leftOffset + channelOffset]);
          const PosT bottomRight = static_cast<PosT>(bottomRow[rightOffset + channelOffset]);
          const PosT top = imageResizeLerp<PosT>(topLeft, topRight, xLerp);
          const PosT bottom = imageResizeLerp<PosT>(bottomLeft, bottomRight, xLerp);
          crop[d * outStride[3]] = static_cast<T>(imageResizeLerp<PosT>(top, bottom, yLerp));
        }
      } else {  // method is "nearest neighbor"
        const LongType closestXIndex = sd::sd_cast<PosT, LongType>(math::p_round<PosT>(inX));
        const LongType closestYIndex = sd::sd_cast<PosT, LongType>(math::p_round<PosT>(inY));
        const T* source = image + closestYIndex * imageStride[1] + closestXIndex * imageStride[2];
        for (LongType d = 0; d < depth; d++) {
          crop[d * outStride[3]] = source[d * imageStride[3]];
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// cropAndResizeFunctor main algorithm
//      context - launch context
//      images - batch of images (4D tensor - [batch, width, height, pixels])
//      boxes - 2D tensor with boxes for crop
//      indices - 2D int tensor with indices of boxes to crop
//      cropSize - 2D int tensor with crop box sizes
//      method - (one of 0 - bilinear, 1 - nearest)
//      extrapolationVal - double value of extrapolation
//      crops - output (4D tensor - [batch, outWidth, outHeight, pixels])
//
template <typename T, typename Z, typename I>
void cropAndResizeFunctor_(LaunchContext* context, NDArray * images, NDArray * boxes,
                           NDArray * indices, NDArray * cropSize, int method, double extrapolationVal,
                           NDArray* crops) {
  const LongType batchSize = images->sizeAt(0);
  const LongType imageHeight = images->sizeAt(1);
  const LongType imageWidth = images->sizeAt(2);

  const LongType numBoxes = crops->sizeAt(0);
  const LongType cropHeight = crops->sizeAt(1);
  const LongType cropWidth = crops->sizeAt(2);
  const LongType depth = crops->sizeAt(3);
  if (crops->lengthOf() == 0) return;
  auto stream = context->getCudaStream();

  // a block per box, its threads stride over the pixels of the crop
  dim3 cropAndResizeDims = cropAndResize(numBoxes, static_cast<int>(imageHeight),
                                         static_cast<int>(imageWidth), static_cast<int>(cropHeight),
                                         static_cast<int>(cropWidth));
  NDArray::prepareSpecialUse({crops}, {images, boxes, indices});
  T const* imagesBuf = reinterpret_cast<T const*>(images->specialBuffer());
  Z const* boxesBuf = reinterpret_cast<Z const*>(boxes->specialBuffer());
  I const* indexBuf = reinterpret_cast<I const*>(indices->specialBuffer());
  T* outBuf = reinterpret_cast<T*>(crops->specialBuffer());
  cropAndResizeKernel<T, Z, I><<<cropAndResizeDims.y, cropAndResizeDims.x, 0, *stream>>>(
      imagesBuf, images->specialShapeInfo(), boxesBuf, boxes->specialShapeInfo(), indexBuf, indices->specialShapeInfo(),
      method, extrapolationVal, outBuf, crops->specialShapeInfo(), numBoxes, cropHeight, cropWidth, batchSize,
      imageHeight, imageWidth, depth);
  checkLaunch(stream, "cropAndResizeKernel failed: ");
  NDArray::registerSpecialUse({crops}, {images, boxes, indices});
}

template <typename T>
static void cropAndResizeFloatBoxes_(LaunchContext* context, NDArray* images, NDArray* boxes,
                                     NDArray* indices, NDArray* cropSize, int method, double extrapolationVal,
                                     NDArray* crops) {
  cropAndResizeFunctor_<T, float, LongType>(context, images, boxes, indices, cropSize, method, extrapolationVal, crops);
}

template <typename T>
static void cropAndResizeDoubleBoxes_(LaunchContext* context, NDArray* images, NDArray* boxes,
                                      NDArray* indices, NDArray* cropSize, int method, double extrapolationVal,
                                      NDArray* crops) {
  cropAndResizeFunctor_<T, double, LongType>(context, images, boxes, indices, cropSize, method, extrapolationVal, crops);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
void cropAndResizeFunctor(LaunchContext* context, NDArray * images, NDArray * boxes,
                          NDArray * indices, NDArray * cropSize, int method, double extrapolationVal,
                          NDArray* crops) {
  // Normalize the small [numBoxes] integer index array to INT64 (lossless for all SD_INTEGER_TYPES)
  // and [numBoxes, 4] box coords to FLOAT32 unless DOUBLE (preserving PosT bit-for-bit across all
  // SD_FLOAT_TYPES). Reduces 12 x 4 x 8 = 384 triple-template instantiations to 24 (16x smaller),
  // eliminating MSVC fatal error C1060 on 16 GiB Windows CUDA runners.
  std::unique_ptr<NDArray> idx64;
  NDArray* idxSrc = indices;
  if (indices->dataType() != DataType::INT64) {
    idx64.reset(indices->cast(DataType::INT64));
    idxSrc = idx64.get();
  }

  if (boxes->dataType() == DataType::DOUBLE) {
    BUILD_SINGLE_SELECTOR(images->dataType(), cropAndResizeDoubleBoxes_,
                          (context, images, boxes, idxSrc, cropSize, method, extrapolationVal, crops),
                          SD_NUMERIC_TYPES);
  } else {
    std::unique_ptr<NDArray> boxesF32;
    NDArray* boxSrc = boxes;
    if (boxes->dataType() != DataType::FLOAT32) {
      boxesF32.reset(boxes->cast(DataType::FLOAT32));
      boxSrc = boxesF32.get();
    }
    BUILD_SINGLE_SELECTOR(images->dataType(), cropAndResizeFloatBoxes_,
                          (context, images, boxSrc, idxSrc, cropSize, method, extrapolationVal, crops),
                          SD_NUMERIC_TYPES);
  }
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
