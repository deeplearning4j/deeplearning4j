#include <array/NDArrayFactory.h>
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/image_resize.h>

#include "execution/cuda/LaunchDims.h"
#include "helpers/DebugHelper.h"


namespace sd {
namespace ops {
namespace helpers {

static SD_INLINE SD_HOST_DEVICE LongType boundsAmp(LongType const low, LongType const high, LongType const value) {
  if (high < value) return high;
  if (value < low) return low;
  return value;
}

template <typename C>
static SD_DEVICE SD_INLINE C evalResizeKernel(ImageResizeMethods method, C param, C x) {
  switch (method) {
    case kResizeBilinear: {
      C ax = math::sd_abs<C, C>(x);
      return ax < C(1) ? C(1) - ax : C(0);
    }
    case kResizeBicubic: {
      KeysCubicKernelFunc<C> fn(param);
      return fn(x);
    }
    case kResizeLanczos3:
    case kResizeLanczos5: {
      C const kPI = static_cast<C>(3.141592653589793);
      C ax = math::sd_abs<C, C>(x);
      if (ax > param) return C(0);
      if (ax <= C(1.e-3)) return C(1);
      return param * math::sd_sin<C, C>(kPI * ax) * math::sd_sin<C, C>(kPI * ax / param) /
             (kPI * kPI * ax * ax);
    }
    case kResizeGaussian: {
      C ax = math::sd_abs<C, C>(x);
      if (ax >= param) return C(0);
      C sigma = param / C(3.0);
      return math::sd_exp<C, C>(-ax * ax / (C(2) * sigma * sigma));
    }
    case kResizeMitchellcubic: {
      MitchellCubicKernelFunc<C> fn;
      return fn(x);
    }
    default:
      return C(0);
  }
}

template <typename C>
static SD_KERNEL void computeSpansKernel(ImageResizeMethods method, C param, LongType outSize, LongType inSize,
                                         C invScale, C invTranslate, C kernelScale, C kernelRadius, int maxSpanSize,
                                         CoordinateTransformationMode coorMode, int* startsVec, C* weightsVector) {
  const C invKernelScale = C(1.0) / kernelScale;
  const C weightThreshold = static_cast<C>(1000.0) * DataTypeUtils::min<C>();
  for (LongType x = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; x < outSize;
       x += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const LongType outIndex = static_cast<LongType>(maxSpanSize) * x;
    for (int j = 0; j < maxSpanSize; ++j) {
      weightsVector[outIndex + j] = C(0);
    }
    C sampleFloat;
    if (coorMode == PYTORCH_HALF_PIXEL && outSize <= 1) {
      sampleFloat = static_cast<C>(0.5f);
    } else if (coorMode == ASYMMETRIC) {
      C xOrig = static_cast<C>(x) * invScale;
      if (xOrig < C(0)) xOrig = C(0);
      if (xOrig > static_cast<C>(inSize - 1)) xOrig = static_cast<C>(inSize - 1);
      sampleFloat = xOrig + static_cast<C>(0.5f);
    } else {
      const C columnFloat = static_cast<C>(x) + static_cast<C>(0.5f);
      sampleFloat = columnFloat * invScale + invTranslate;
    }

    // Don't sample when the sampling location is outside the source image.
    if (sampleFloat < C(0) || sampleFloat > static_cast<C>(inSize)) {
      startsVec[x] = 0;
      continue;
    }
    LongType spanStart = math::sd_ceil<C, C>(sampleFloat - kernelRadius * kernelScale - static_cast<C>(0.5f));
    LongType spanEnd = math::sd_floor<C, C>(sampleFloat + kernelRadius * kernelScale - static_cast<C>(0.5f));
    spanStart = boundsAmp(0LL, inSize - 1, spanStart);
    spanEnd = boundsAmp(0LL, inSize - 1, spanEnd) + 1;
    int spanSize = static_cast<int>(spanEnd - spanStart);
    if (spanSize > maxSpanSize) {
      spanSize = maxSpanSize;
      spanEnd = spanStart + spanSize;
    }

    C totalWeightSum = C(0);
    for (int w = 0; w < spanSize; ++w) {
      C kernelPos = static_cast<C>(spanStart + w) + static_cast<C>(0.5f) - sampleFloat;
      C weight = evalResizeKernel<C>(method, param, kernelPos * invKernelScale);
      totalWeightSum += weight;
      weightsVector[outIndex + w] = weight;
    }
    if (math::sd_abs<C, C>(totalWeightSum) >= weightThreshold) {
      C totalWeightSumInverted = C(1.0) / totalWeightSum;
      for (int w = 0; w < spanSize; ++w) {
        weightsVector[outIndex + w] *= totalWeightSumInverted;
      }
    } else {
      for (int w = 0; w < spanSize; ++w) {
        weightsVector[outIndex + w] = C(0);
      }
    }
    startsVec[x] = static_cast<int>(spanStart);
  }
}

template <typename C>
static Status computeSpans(LaunchContext* context, ImageResizeMethods method, C param, C kernelRadius,
                           LongType const outSize, LongType const inSize, C const scale, C const translate,
                           bool const antialias, CoordinateTransformationMode coorMode, Spans& spans) {
  // When sampling, we need the inverse scale and translation, to map from an
  // output to an input pixel.
  C const invScale = C(1.0) / scale;
  C const invTranslate = -invScale * translate;
  // When downsampling the kernel should be scaled since we want to low pass
  // filter and interpolate, but when upsampling it should not be since we only
  // want to interpolate.
  C const kernelScale = antialias ? math::sd_max(invScale, C(1.0)) : C(1.0);
  spans._spanSize =
      math::sd_min(2 * sd::sd_cast<C, int>(std::ceil(kernelRadius * kernelScale)) + 1, static_cast<int>(inSize));
  spans._starts = NDArrayFactory::create<int>('c', {outSize}, context);
  spans._weights = NDArrayFactory::create<C>('c', {outSize, spans._spanSize}, context);

  // Compute spans directly on the device so image_resize never touches host memory or
  // calls syncToHost/syncToDevice (which segfault or fail during CUDA graph capture when
  // CaptureWorkspace provides device-only buffers).
  NDArray::prepareSpecialUse({spans._starts, spans._weights}, {});
  auto* stream = context->getCudaStream();
  auto* startsDev = reinterpret_cast<int*>(spans._starts->specialBuffer());
  auto* weightsDev = reinterpret_cast<C*>(spans._weights->specialBuffer());
  if (outSize > 0) {
    int threads = 256;
    int blocks = static_cast<int>((outSize + threads - 1) / threads);
    if (blocks > 1024) blocks = 1024;
    computeSpansKernel<C><<<blocks, threads, 0, *stream>>>(method, param, outSize, inSize, invScale, invTranslate,
                                                           kernelScale, kernelRadius, spans._spanSize, coorMode,
                                                           startsDev, weightsDev);
    if (!DebugHelper::streamIsBeingCaptured(stream))
      DebugHelper::checkGlobalErrorCode("computeSpansKernel failed");
  }
  NDArray::registerSpecialUse({spans._starts, spans._weights}, {});
  return Status::OK;
}


// batchedGatherSpan used to launch one thread per image (tid over [0, batchSize)) and have that
// single thread serially walk every output row/column/channel of its own image through the
// SD_HOST_DEVICE gatherRows/gatherColumns helpers below -- real parallelism was capped at
// batchSize (often a handful of images, sometimes exactly one), leaving the GPU's remaining
// threads idle while one thread did the entire per-image gather.
//
// Every output element each helper produces is independent: gatherRows writes one weighted sum
// per (batch, outputRow, inputCol, channel), and gatherColumns writes one weighted sum per
// (batch, outputRow, outputCol, channel). Within one output element the only accumulation is the
// ascending weightPtr/span loop, so parallelizing across output elements instead of across images
// changes nothing about summation order and reproduces the CPU/gatherRows/gatherColumns result
// bit-for-bit, while scaling with the actual output size instead of the batch size.
template <typename X, typename Z, typename C = ResizeWorkType<Z>>
static SD_KERNEL void gatherRowsKernel(int const spanSize, int const* starts, C const* weights, X const* pImages,
                                       const LongType* imageSpecialShapeInfo, LongType outputHeight,
                                       C* pIntermediate) {
  auto batchSize = shape::sizeAt(imageSpecialShapeInfo, 0);
  auto inputHeight = shape::sizeAt(imageSpecialShapeInfo, 1);
  auto inputWidth = shape::sizeAt(imageSpecialShapeInfo, 2);
  auto channels = shape::sizeAt(imageSpecialShapeInfo, 3);
  auto inputPixPerBatch = shape::strideAt(imageSpecialShapeInfo, 0);
  auto inRowStride = shape::strideAt(imageSpecialShapeInfo, 1);
  auto wStride = shape::strideAt(imageSpecialShapeInfo, 2);
  auto cStride = shape::strideAt(imageSpecialShapeInfo, 3);
  auto intermediatePixPerBatch = inputWidth * outputHeight * channels;
  auto rowElems = inputWidth * channels;

  const LongType total = static_cast<LongType>(batchSize) * outputHeight * rowElems;
  for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linear < total;
       linear += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType rem = linear;
    const LongType ic = rem % rowElems;
    rem /= rowElems;
    const LongType y = rem % outputHeight;
    rem /= outputHeight;
    const LongType b = rem;
    const LongType i = ic / channels;
    const LongType c = ic % channels;

    X const* imagePtr = pImages + b * inputPixPerBatch;
    C* intermediatePtr = pIntermediate + b * intermediatePixPerBatch;

    int inRow = starts[y];
    auto weightsStart = weights + y * spanSize;
    auto realSpanSize = math::sd_min(starts[y] + spanSize, static_cast<int>(inputHeight)) - starts[y];
    auto inPixel = imagePtr + inRowStride * inRow + i * wStride + c * cStride;

    C acc = 0.0;
    for (int w = 0; w < realSpanSize; ++w) {
      acc += weightsStart[w] * static_cast<C>(*inPixel);
      inPixel += inRowStride;
    }
    intermediatePtr[rowElems * y + ic] = acc;
  }
}

template <typename Z, typename C = ResizeWorkType<Z>>
static SD_KERNEL void gatherColumnsKernel(int const spanSize, int const* starts, C const* weights,
                                          C const* pIntermediate, LongType batchSize, LongType inputWidth,
                                          LongType outputHeight, LongType outputWidth, LongType channels, Z* pOutput,
                                          LongType intermediatePixPerBatch, LongType outputPixPerBatch,
                                          LongType outRowStride, LongType outColumnStride, LongType outChannelStride) {
  auto inRowSize = inputWidth * channels;
  auto outRowSize = outputWidth * channels;

  const LongType total = static_cast<LongType>(batchSize) * outputHeight * outRowSize;
  for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linear < total;
       linear += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType rem = linear;
    const LongType xc = rem % outRowSize;
    rem /= outRowSize;
    const LongType y = rem % outputHeight;
    rem /= outputHeight;
    const LongType b = rem;
    const LongType x = xc / channels;
    const LongType c = xc % channels;

    C const* intermediatePtr = pIntermediate + b * intermediatePixPerBatch;
    Z* outputPtr = pOutput + b * outputPixPerBatch;

    auto weightsStart = weights + x * spanSize;
    auto realSpanSize = math::sd_min(starts[x] + spanSize, static_cast<int>(inputWidth)) - starts[x];
    auto inPixel = intermediatePtr + inRowSize * y + starts[x] * channels + c;

    C acc = 0.0;
    for (int w = 0; w < realSpanSize; ++w) {
      acc += weightsStart[w] * (*inPixel);
      inPixel += channels;
    }
    outputPtr[y * outRowStride + x * outColumnStride + c * outChannelStride] = static_cast<Z>(acc);
  }
}

template <typename X, typename Z, typename C = ResizeWorkType<Z>>
static void gatherSpans(LaunchContext* context, int const rowSpanSize, NDArray& rowStarts,
                        NDArray& rowWeights, int const colSpanSize, NDArray& columnStarts,
                        NDArray& columnWeights, NDArray * images, NDArray& intermediate, NDArray* output) {
  const auto imageSpecialShapeInfo = images->specialShapeInfo();
  auto batchSize = images->sizeAt(0);
  auto inputWidth = images->sizeAt(2);
  auto outputHeight = output->sizeAt(1);
  auto outputWidth = output->sizeAt(2);
  auto channels = images->sizeAt(3);
  auto outputPixPerBatch = output->strideAt(0);
  auto intermediatePixPerBatch = inputWidth * outputHeight * channels;
  auto intermediatePtr = reinterpret_cast<C*>(intermediate.specialBuffer());

  auto imagePtr = reinterpret_cast<X const*>(images->specialBuffer());
  auto outputPtr = reinterpret_cast<Z*>(output->specialBuffer());
  auto stream = context->getCudaStream();
  auto rowStartsBuf = reinterpret_cast<int const*>(rowStarts.specialBuffer());
  auto rowWeightBuf = reinterpret_cast<C const*>(rowWeights.specialBuffer());
  auto columnStartsBuf = reinterpret_cast<int const*>(columnStarts.specialBuffer());
  auto columnWeightBuf = reinterpret_cast<C const*>(columnWeights.specialBuffer());
  dim3 launchDims = getLaunchDims("image_resize_v2_gather");

  // Row pass must fully complete before the column pass reads the intermediate buffer; both
  // kernels run on the same stream, so CUDA's in-order stream semantics provide that barrier
  // without any explicit synchronization call.
  gatherRowsKernel<X, Z><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      rowSpanSize, rowStartsBuf, rowWeightBuf, imagePtr, imageSpecialShapeInfo, outputHeight, intermediatePtr);
  if (!DebugHelper::streamIsBeingCaptured(stream))
    DebugHelper::checkGlobalErrorCode("gatherRowsKernel failed");

  gatherColumnsKernel<Z><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      colSpanSize, columnStartsBuf, columnWeightBuf, intermediatePtr, batchSize, inputWidth, outputHeight,
      outputWidth, channels, outputPtr, intermediatePixPerBatch, outputPixPerBatch,
      output->strideAt(1), output->strideAt(2), output->strideAt(3));
  if (!DebugHelper::streamIsBeingCaptured(stream))
    DebugHelper::checkGlobalErrorCode("gatherColumnsKernel failed");
}

template <typename X, typename Z, typename C = ResizeWorkType<Z>>
static Status resizeKernel(LaunchContext* context, ImageResizeMethods method, NDArray * input, LongType outWidth,
                           LongType outHeight, bool antialias, double coefficient,
                           CoordinateTransformationMode coorMode, double explicitHeightScale, double explicitWidthScale,
                           NDArray* output) {
  LongType const batchSize = input->sizeAt(0);
  LongType const inputHeight = input->sizeAt(1);
  LongType const inputWidth = input->sizeAt(2);
  LongType const channels = input->sizeAt(3);
  NDArray::prepareSpecialUse({output}, {input});
  C rowScale = explicitHeightScale > 0.0 ? static_cast<C>(explicitHeightScale)
                                         : static_cast<C>(outHeight) / inputHeight;
  C columnScale = explicitWidthScale > 0.0 ? static_cast<C>(explicitWidthScale)
                                           : static_cast<C>(outWidth) / inputWidth;

  // Return if the output is empty.
  if (output->lengthOf() == 0) return Status::OK;

  Spans colSpans;
  Spans rowSpans;
  auto res = Status::OK;
  switch (method) {
    case kResizeBilinear: {
      res = computeSpans<C>(context, method, C(0), C(1), outWidth, inputWidth, columnScale, C(0), antialias, coorMode,
                            colSpans);
      if (res != Status::OK) return res;
      res = computeSpans<C>(context, method, C(0), C(1), outHeight, inputHeight, rowScale, C(0), antialias, coorMode,
                            rowSpans);
    } break;
    case kResizeBicubic: {
      C coef = static_cast<C>(coefficient);
      res = computeSpans<C>(context, method, coef, C(2), outWidth, inputWidth, columnScale, C(0), antialias, coorMode,
                            colSpans);
      if (res != Status::OK) return res;
      res = computeSpans<C>(context, method, coef, C(2), outHeight, inputHeight, rowScale, C(0), antialias, coorMode,
                            rowSpans);
    } break;
    case kResizeLanczos3: {
      res = computeSpans<C>(context, method, C(3), C(3), outWidth, inputWidth, columnScale, C(0), antialias, coorMode,
                            colSpans);
      if (res != Status::OK) return res;
      res = computeSpans<C>(context, method, C(3), C(3), outHeight, inputHeight, rowScale, C(0), antialias, coorMode,
                            rowSpans);
    } break;
    case kResizeLanczos5: {
      res = computeSpans<C>(context, method, C(5), C(5), outWidth, inputWidth, columnScale, C(0), antialias, coorMode,
                            colSpans);
      if (res != Status::OK) return res;
      res = computeSpans<C>(context, method, C(5), C(5), outHeight, inputHeight, rowScale, C(0), antialias, coorMode,
                            rowSpans);
    } break;
    case kResizeGaussian: {
      res = computeSpans<C>(context, method, C(1.5), C(1.5), outWidth, inputWidth, columnScale, C(0), antialias,
                            coorMode, colSpans);
      if (res != Status::OK) return res;
      res = computeSpans<C>(context, method, C(1.5), C(1.5), outHeight, inputHeight, rowScale, C(0), antialias,
                            coorMode, rowSpans);
    } break;
    case kResizeMitchellcubic: {
      res = computeSpans<C>(context, method, C(0), C(2), outWidth, inputWidth, columnScale, C(0), antialias, coorMode,
                            colSpans);
      if (res != Status::OK) return res;
      res = computeSpans<C>(context, method, C(0), C(2), outHeight, inputHeight, rowScale, C(0), antialias, coorMode,
                            rowSpans);
    } break;
  };

  if (res != Status::OK) return res;
  NDArray* intermediate = NDArrayFactory::create<C>('c', {batchSize, outHeight, inputWidth, channels}, context);

  // const functor::Spans& const_row_spans = row_spans;
  // typename TTypes<int32, 1>::ConstTensor row_starts(
  // const_row_spans.starts.tensor<int32, 1>());

  gatherSpans<X, Z>(context, rowSpans._spanSize, *rowSpans._starts, *rowSpans._weights, colSpans._spanSize, *colSpans._starts, *colSpans._weights,
                    input, *intermediate, output);
  delete intermediate;

  NDArray::registerSpecialUse({output}, {input});
  return res;
}


static Status resizeTriangle(LaunchContext* context, NDArray * image, int const width, int const height,
                                 bool const antialias, CoordinateTransformationMode coorMode,
                                 double explicitHeightScale, double explicitWidthScale, NDArray* output) {
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (context, kResizeBilinear, image, width, height, antialias, 0, coorMode, explicitHeightScale,
                         explicitWidthScale, output),
                        SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION,
                              "helpers::resizeTriangle: unsupported input/output data type pair");
}

static Status resizeLanczos3(LaunchContext* context, NDArray * image, int const width, int const height,
                                 bool const antialias, CoordinateTransformationMode coorMode,
                                 double explicitHeightScale, double explicitWidthScale, NDArray* output) {
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (context, kResizeLanczos3, image, width, height, antialias, 0, coorMode, explicitHeightScale,
                         explicitWidthScale, output),
                        SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION,
                              "helpers::resizeLanczos3: unsupported input/output data type pair");
}

static Status resizeLanczos5(LaunchContext* context, NDArray * image, int const width, int const height,
                                 bool const antialias, CoordinateTransformationMode coorMode,
                                 double explicitHeightScale, double explicitWidthScale, NDArray* output) {
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (context, kResizeLanczos5, image, width, height, antialias, 0, coorMode, explicitHeightScale,
                         explicitWidthScale, output),
                        SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION,
                              "helpers::resizeLanczos5: unsupported input/output data type pair");
}

static Status resizeGaussian(LaunchContext* context, NDArray * image, int const width, int const height,
                                 bool const antialias, CoordinateTransformationMode coorMode,
                                 double explicitHeightScale, double explicitWidthScale, NDArray* output) {
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (context, kResizeGaussian, image, width, height, antialias, 0, coorMode, explicitHeightScale,
                         explicitWidthScale, output),
                        SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION,
                              "helpers::resizeGaussian: unsupported input/output data type pair");
}
static Status resizeMitchellcubic(LaunchContext* context, NDArray * image, int const width,
                                      int const height, bool const antialias, CoordinateTransformationMode coorMode,
                                      double explicitHeightScale, double explicitWidthScale, NDArray* output) {
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (context, kResizeMitchellcubic, image, width, height, antialias, 0, coorMode,
                         explicitHeightScale, explicitWidthScale, output),
                        SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION,
                              "helpers::ResizeMitchellcubic: unsupported input/output data type pair");
}

static Status resizeBicubicA(LaunchContext* context, NDArray * image, int const width, int const height,
                                 CoordinateTransformationMode coorMode, bool exclude_outside, double coefficient,
                                 double explicitHeightScale, double explicitWidthScale, NDArray* output) {
  constexpr bool alignCorners = false;
  return resizeBicubicFunctorA(context, image, width, height, alignCorners, coorMode, exclude_outside, coefficient,
                               output, explicitHeightScale, explicitWidthScale);
}

static Status resizeBicubicAntialias(LaunchContext* context, NDArray * image, int const width,
                                         int const height, bool const antialias, double coefficient,
                                         CoordinateTransformationMode coorMode, double explicitHeightScale,
                                         double explicitWidthScale, NDArray* output) {
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (context, kResizeBicubic, image, width, height, antialias, coefficient, coorMode,
                         explicitHeightScale, explicitWidthScale, output),
                        SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION,
                              "helpers::ResizeMitchellcubic: unsupported input/output data type pair");
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
Status resizeFunctor(LaunchContext* context, NDArray * image, int const width, int const height,
                         ImageResizeMethods method, CoordinateTransformationMode coorMode, bool exclude_outside,
                         NearestMode nearestMode, double coefficient, bool antialias, NDArray* output,
                         double explicitHeightScale, double explicitWidthScale) {
  if (!imageResizeTypesValid(image, output, method == kResizeNearest))
    return Logger::logStatusMsg(Status::BAD_INPUT, "image_resize: invalid input/output dtype pair");
  switch (method) {
    case kResizeNearest:
      return resizeNeighborFunctor(context, image, width, height, coorMode, nearestMode, false, output,
                                   explicitHeightScale, explicitWidthScale);
    case kResizeArea:
      return resizeAreaFunctor(context, image, width, height, false, output);

    case kResizeBilinear:
      return resizeTriangle(context, image, width, height, antialias, coorMode, explicitHeightScale,
                            explicitWidthScale, output);
    case kResizeLanczos3:
      return resizeLanczos3(context, image, width, height, antialias, coorMode, explicitHeightScale,
                            explicitWidthScale, output);
    case kResizeLanczos5:
      return resizeLanczos5(context, image, width, height, antialias, coorMode, explicitHeightScale,
                            explicitWidthScale, output);
    case kResizeGaussian:
      return resizeGaussian(context, image, width, height, antialias, coorMode, explicitHeightScale,
                            explicitWidthScale, output);
    case kResizeMitchellcubic:
      return resizeMitchellcubic(context, image, width, height, antialias, coorMode, explicitHeightScale,
                                 explicitWidthScale, output);
    case kResizeBicubic: {
      // if antialias then coorMode is HALF_PIXEL/PYTORCH_HALF_PIXEL and exclude_outside is true
      if (antialias) {
        return resizeBicubicAntialias(context, image, width, height, antialias, coefficient, coorMode,
                                      explicitHeightScale, explicitWidthScale, output);
      } else {
        // use modified v1
        return resizeBicubicA(context, image, width, height, coorMode, exclude_outside, coefficient,
                              explicitHeightScale, explicitWidthScale, output);
      }
    }
    default:
      return Logger::logStatusMsg(Status::BAD_INPUT, "helper::resizeFunctor: Wrong resize method");
  }
  return Status::OK;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
