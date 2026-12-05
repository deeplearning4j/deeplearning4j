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

// NOTE: computeSpansKernel (a device-side span computation) used to live here. It was never
// launched (computeSpans below performs the equivalent work on the host) and its only bounds
// check, `if (spanSize > spanSize)`, compared the locally shadowed `spanSize` against itself,
// so it was both dead and permanently false. Removed rather than fixed in place: reviving it
// would duplicate computeSpans' host logic without a caller.

template <typename TKernelFunc, typename C>
static Status computeSpans(LaunchContext* context, TKernelFunc& kernel, LongType const outSize, LongType const inSize, C const scale, C const translate,
                               bool const antialias, Spans& spans) {
  // When sampling, we need the inverse scale and translation, to map from an
  // output to an input pixel.
  C const invScale = 1.f / scale;
  C const invTranslate = -invScale * translate;
  // When downsampling the kernel should be scaled since we want to low pass
  // filter and interpolate, but when upsampling it should not be since we only
  // want to interpolate.
  C const kernelScale = antialias ? math::sd_max(invScale, 1.f) : 1.f;
  spans._spanSize =
      math::sd_min(2 * sd::sd_cast<C, int>(std::ceil(kernel.radius() * kernelScale)) + 1, static_cast<int>(inSize));
  spans._starts = NDArrayFactory::create<int>('c', {outSize});
  spans._starts->syncToHost();
  spans._weights = NDArrayFactory::create<C>('c', {outSize, spans._spanSize});
  spans._weights->syncToHost();

  auto startsVec = reinterpret_cast<int*>(spans._starts->buffer());
  auto weightsVector = reinterpret_cast<C*>(spans._weights->buffer());
  spans._weights->nullify();

  const C invKernelScale = 1.f / kernelScale;
  auto stream = context->getCudaStream();
  auto maxSpanSize = 0;
  std::vector<C> tempWeights;
  for (auto x = 0; x < outSize; x++) {
    const C columnFloat = x + 0.5f;
    const C sampleFloat = columnFloat * invScale + invTranslate;

    // Don't sample when the sampling location is outside the source image.
    if (sampleFloat < 0 || sampleFloat > inSize) {
      // Add an empty span.
      startsVec[x] = 0;
      continue;
    }
    LongType spanStart = math::sd_ceil<C, C>(sampleFloat - kernel.radius() * kernelScale - 0.5f);
    LongType spanEnd = math::sd_floor<C, C>(sampleFloat + kernel.radius() * kernelScale - 0.5f);
    spanStart = boundsAmp(0LL, inSize - 1, spanStart);
    spanEnd = boundsAmp(0LL, inSize - 1, spanEnd) + 1;
    int const spanSize = spanEnd - spanStart;
    if (spanSize > spans._spanSize) {
      return Logger::logStatusMsg(
          Status::BAD_INPUT,
          "Span is too large: ");  // + spanSize + " vs " + spans._spanSize);//, spanSize, spans._spanSize));
    }
    C totalWeightSum = 0.f;
    tempWeights.clear();

    for (int source = spanStart; source < spanEnd; ++source) {
      C kernelPos = static_cast<C>(source) + 0.5f - sampleFloat;
      C weight = kernel(kernelPos * invKernelScale);
      totalWeightSum += weight;
      tempWeights.push_back(weight);
    }
    maxSpanSize = math::sd_max(maxSpanSize, spanSize);
    if (math::sd_abs<C,C>(totalWeightSum) >= 1000.f * DataTypeUtils::min<C>()) {  //
      auto totalWeightSumInverted = 1.0f / totalWeightSum;
      auto outIndex = spans._spanSize * x;
      for (auto weightIndex = 0; weightIndex < tempWeights.size(); ++weightIndex) {
        weightsVector[outIndex++] = tempWeights[weightIndex] * totalWeightSumInverted;
      }
    }
    startsVec[x] = spanStart;
  }
  spans._starts->tickWriteHost();
  spans._weights->tickWriteHost();
  spans._starts->syncToDevice();
  spans._weights->syncToDevice();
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
                               NDArray* output) {
  LongType const batchSize = input->sizeAt(0);
  LongType const inputHeight = input->sizeAt(1);
  LongType const inputWidth = input->sizeAt(2);
  LongType const channels = input->sizeAt(3);
  NDArray::prepareSpecialUse({output}, {input});
  C rowScale = static_cast<C>(outHeight) / inputHeight;
  C columnScale = static_cast<C>(outWidth) / inputWidth;

  // Return if the output is empty.
  if (output->lengthOf() == 0) return Status::OK;

  Spans colSpans;
  Spans rowSpans;
  auto res = Status::OK;
  switch (method) {
    case kResizeBilinear: {
      TriangleKernelFunc<C> kernel;
      res = computeSpans(context, kernel, outWidth, inputWidth, columnScale, C(0), antialias, colSpans);
      if (res != Status::OK) return res;
      res = computeSpans(context, kernel, outHeight, inputHeight, rowScale, C(0), antialias, rowSpans);

    } break;
    case kResizeBicubic: {
      KeysCubicKernelFunc<C> kernel(static_cast<C>(coefficient));
      res = computeSpans(context, kernel, outWidth, inputWidth, columnScale, C(0), antialias, colSpans);
      if (res != Status::OK) return res;
      res = computeSpans(context, kernel, outHeight, inputHeight, rowScale, C(0), antialias, rowSpans);
    } break;
    case kResizeLanczos3: {
      LanczosKernelFunc<C> kernel(3.f);
      res = computeSpans(context, kernel, outWidth, inputWidth, columnScale, C(0), antialias, colSpans);
      if (res != Status::OK) return res;
      res = computeSpans(context, kernel, outHeight, inputHeight, rowScale, C(0), antialias, rowSpans);

    } break;

    case kResizeLanczos5: {
      LanczosKernelFunc<C> kernel(5.f);
      res = computeSpans(context, kernel, outWidth, inputWidth, columnScale, C(0), antialias, colSpans);
      if (res != Status::OK) return res;
      res = computeSpans(context, kernel, outHeight, inputHeight, rowScale, C(0), antialias, rowSpans);

    } break;
    case kResizeGaussian: {
      GaussianKernelFunc<C> kernel;
      res = computeSpans(context, kernel, outWidth, inputWidth, columnScale, C(0), antialias, colSpans);
      if (res != Status::OK) return res;
      res = computeSpans(context, kernel, outHeight, inputHeight, rowScale, C(0), antialias, rowSpans);

    } break;
    case kResizeMitchellcubic: {
      MitchellCubicKernelFunc<C> kernel;
      res = computeSpans(context, kernel, outWidth, inputWidth, columnScale, C(0), antialias, colSpans);
      if (res != Status::OK) return res;
      res = computeSpans(context, kernel, outHeight, inputHeight, rowScale, C(0), antialias, rowSpans);

    } break;
  };

  if (res != Status::OK) return res;
  NDArray* intermediate = NDArrayFactory::create<C>('c', {batchSize, outHeight, inputWidth, channels});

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
                                 bool const antialias, NDArray* output) {
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (context, kResizeBilinear, image, width, height, antialias, 0, output), SD_NUMERIC_TYPES,
                        SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION,
                              "helpers::resizeTriangle: unsupported input/output data type pair");
}

static Status resizeLanczos3(LaunchContext* context, NDArray * image, int const width, int const height,
                                 bool const antialias, NDArray* output) {
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (context, kResizeLanczos3, image, width, height, antialias, 0, output), SD_NUMERIC_TYPES,
                        SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION,
                              "helpers::resizeLanczos3: unsupported input/output data type pair");
}

static Status resizeLanczos5(LaunchContext* context, NDArray * image, int const width, int const height,
                                 bool const antialias, NDArray* output) {
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (context, kResizeLanczos5, image, width, height, antialias, 0, output), SD_NUMERIC_TYPES,
                        SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION,
                              "helpers::resizeLanczos5: unsupported input/output data type pair");
}

static Status resizeGaussian(LaunchContext* context, NDArray * image, int const width, int const height,
                                 bool const antialias, NDArray* output) {
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (context, kResizeGaussian, image, width, height, antialias, 0, output), SD_NUMERIC_TYPES,
                        SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION,
                              "helpers::resizeGaussian: unsupported input/output data type pair");
}
static Status resizeMitchellcubic(LaunchContext* context, NDArray * image, int const width,
                                      int const height, bool const antialias, NDArray* output) {
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (context, kResizeMitchellcubic, image, width, height, antialias, 0, output), SD_NUMERIC_TYPES,
                        SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION,
                              "helpers::ResizeMitchellcubic: unsupported input/output data type pair");
}

static Status resizeBicubicA(LaunchContext* context, NDArray * image, int const width, int const height,
                                 CoordinateTransformationMode coorMode, bool exclude_outside, double coefficient,
                                 NDArray* output) {
  constexpr bool alignCorners = false;
  return resizeBicubicFunctorA(context, image, width, height, alignCorners, coorMode, exclude_outside, coefficient,
                               output);
}

static Status resizeBicubicAntialias(LaunchContext* context, NDArray * image, int const width,
                                         int const height, bool const antialias, double coefficient, NDArray* output) {
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (context, kResizeBicubic, image, width, height, antialias, coefficient, output),
                        SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION,
                              "helpers::ResizeMitchellcubic: unsupported input/output data type pair");
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
Status resizeFunctor(LaunchContext* context, NDArray * image, int const width, int const height,
                         ImageResizeMethods method, CoordinateTransformationMode coorMode, bool exclude_outside,
                         NearestMode nearestMode, double coefficient, bool antialias, NDArray* output) {
  if (!imageResizeTypesValid(image, output, method == kResizeNearest))
    return Logger::logStatusMsg(Status::BAD_INPUT, "image_resize: invalid input/output dtype pair");
  switch (method) {
    case kResizeNearest:
      return resizeNeighborFunctor(context, image, width, height, coorMode, nearestMode, false, output);
    case kResizeArea:
      return resizeAreaFunctor(context, image, width, height, false, output);

    case kResizeBilinear:
      return resizeTriangle(context, image, width, height, antialias, output);
    case kResizeLanczos3:
      return resizeLanczos3(context, image, width, height, antialias, output);
    case kResizeLanczos5:
      return resizeLanczos5(context, image, width, height, antialias, output);
    case kResizeGaussian:
      return resizeGaussian(context, image, width, height, antialias, output);
    case kResizeMitchellcubic:
      return resizeMitchellcubic(context, image, width, height, antialias, output);
    case kResizeBicubic: {
      // if antialias then coorMode is HALF_PIXEL and exlude_outside is true
      if (antialias) {
        return resizeBicubicAntialias(context, image, width, height, antialias, coefficient, output);
      } else {
        // use modified v1
        return resizeBicubicA(context, image, width, height, coorMode, exclude_outside, coefficient, output);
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
