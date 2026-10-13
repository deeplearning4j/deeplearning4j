/*******************************************************************************
 *
 * Copyright (c) 2021 Konduit K.K.
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
//
// @author AbdelRauf
//
// cuDNN CTC loss on the cuDNN 8+ device-memory API (cudnnSetCTCLossDescriptor_v8/_v9,
// cudnnGetCTCLossWorkspaceSize_v8, cudnnCTCLoss_v8). Nothing is read on the host: labels, label lengths and input
// lengths are packed on the device into the layout cudnnCTCLoss_v8 documents ("labels list, in GPU memory";
// "lengths list in GPU memory, to walk the above labels list" -> one concatenated int32 list, row b contributing
// labelLengths[b] entries), and the caller's arrays are never mutated: the [batch, time, classes] logits and
// gradients are described to cuDNN as [time, batch, classes] through swapped strides.
//
// Semantics vs native ctc_loss / ctc_loss_grad (helpers/cuda/ctcLoss.cu):
//  - native takes log-softmax-normalised logits and runs the forward-backward recursion on them directly; the
//    gradient it writes is softmax(x) - (sum alpha*beta) / (p * y), i.e. w.r.t. the pre-normalisation activations.
//    cuDNN CUDNN_LOSS_NORMALIZATION_SOFTMAX applies softmax to its input first; softmax of normalised log-probs is
//    the identity on the probabilities, so loss and gradient are the same quantities.
//  - effective lengths are derived exactly as the native kernel does: input length clamped to the frame count,
//    label length clamped to the label width and then to the input length.
#include <array/NDArrayFactory.h>
#include <execution/cuda/LaunchDims.h>

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "cudnnUtils.h"

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {

#if CUDNN_VERSION >= CUDNN_CTC_DEVICE_API_VERSION
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// cudnnGetCTCLossWorkspaceSize_v8: CUDNN_STATUS_NOT_SUPPORTED "for the deterministic CTC loss algorithm, the
// maxLabelLength in ctcLossDesc is greater than or equal to 256".
static constexpr LongType kCudnnCtcMaxLabelLength = 255;

template <typename I>
static SD_DEVICE LongType cudnnCtcInputLength(const I* inputLengths, LongType inputLengthStride, LongType b,
                                              LongType maxTime) {
  const LongType t = static_cast<LongType>(inputLengths[b * inputLengthStride]);
  return t < 0 ? 0 : (t > maxTime ? maxTime : t);
}

template <typename I>
static SD_DEVICE LongType cudnnCtcLabelLength(const I* labelLengths, LongType labelLengthStride, const I* inputLengths,
                                              LongType inputLengthStride, LongType b, LongType maxLabelLen,
                                              LongType maxTime) {
  LongType s = static_cast<LongType>(labelLengths[b * labelLengthStride]);
  s = s < 0 ? 0 : (s > maxLabelLen ? maxLabelLen : s);
  const LongType t = cudnnCtcInputLength<I>(inputLengths, inputLengthStride, b, maxTime);
  return s > t ? t : s;
}

// One block per batch row (grid-stride): thread 0 sums the effective label lengths of the earlier rows to get the
// row's offset in the packed list and writes the row's int32 lengths; the block then copies the row's labels.
template <typename I>
static SD_KERNEL void cudnnCtcPackKernel(const I* labels, LongType labelBatchStride, LongType labelStride,
                                         const I* labelLengths, LongType labelLengthStride, const I* inputLengths,
                                         LongType inputLengthStride, LongType batch, LongType maxTime,
                                         LongType maxLabelLen, int32_t* packedLabels, int32_t* packedLabelLengths,
                                         int32_t* packedInputLengths) {
  extern __shared__ unsigned char cudnnCtcPackShared[];
  auto rowOffset = reinterpret_cast<LongType*>(cudnnCtcPackShared);

  for (LongType b = blockIdx.x; b < batch; b += gridDim.x) {
    if (threadIdx.x == 0) {
      LongType offset = 0;
      for (LongType i = 0; i < b; ++i)
        offset += cudnnCtcLabelLength<I>(labelLengths, labelLengthStride, inputLengths, inputLengthStride, i,
                                         maxLabelLen, maxTime);
      *rowOffset = offset;
      packedLabelLengths[b] = static_cast<int32_t>(cudnnCtcLabelLength<I>(
          labelLengths, labelLengthStride, inputLengths, inputLengthStride, b, maxLabelLen, maxTime));
      packedInputLengths[b] =
          static_cast<int32_t>(cudnnCtcInputLength<I>(inputLengths, inputLengthStride, b, maxTime));
    }
    __syncthreads();
    const LongType offset = *rowOffset;
    const LongType len = cudnnCtcLabelLength<I>(labelLengths, labelLengthStride, inputLengths, inputLengthStride, b,
                                                maxLabelLen, maxTime);
    for (LongType k = threadIdx.x; k < len; k += blockDim.x)
      packedLabels[offset + k] = static_cast<int32_t>(labels[b * labelBatchStride + k * labelStride]);
    __syncthreads();
  }
}

template <typename I>
static void launchCudnnCtcPack(cudaStream_t stream, const dim3& dims, NDArray* targetLabels,
                               NDArray* targetLabelLengths, NDArray* logitLengths, LongType batch, LongType maxTime,
                               LongType maxLabelLen, int32_t* packedLabels, int32_t* packedLabelLengths,
                               int32_t* packedInputLengths) {
  cudnnCtcPackKernel<I><<<dims.x, dims.y, dims.z, stream>>>(
      reinterpret_cast<const I*>(targetLabels->specialBuffer()), targetLabels->strideAt(0), targetLabels->strideAt(1),
      reinterpret_cast<const I*>(targetLabelLengths->specialBuffer()), targetLabelLengths->strideAt(0),
      reinterpret_cast<const I*>(logitLengths->specialBuffer()), logitLengths->strideAt(0), batch, maxTime,
      maxLabelLen, packedLabels, packedLabelLengths, packedInputLengths);
  const auto err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::string msg = std::string("cudnnCtcPackKernel launch failed: ") + cudaGetErrorString(err);
    THROW_EXCEPTION(msg.c_str());
  }
}

// [batch, time, classes] array described as cuDNN's 3-D [time, batch, classes] (axes 0 and 1 swapped, real strides).
// A unit axis may carry any stride (NDArray can store 0); it gets the extent of the whole view instead, which is
// positive and never aliases an element (same rule as setCudnnTensorFromArray, which always pads to 4-D).
static void setCtcTimeMajorTensor(CudnnTensor& desc, NDArray* array) {
  LongType extent = 1;
  for (int i = 0; i < 3; ++i)
    if (array->sizeAt(i) != 1) extent = std::max<LongType>(extent, array->sizeAt(i) * array->strideAt(i));
  const int axes[] = {1, 0, 2};
  int dims[3], strides[3];
  for (int d = 0; d < 3; ++d) {
    const LongType size = array->sizeAt(axes[d]);
    dims[d] = static_cast<int>(size);
    strides[d] = static_cast<int>(size == 1 ? extent : array->strideAt(axes[d]));
  }
  desc.set(CUDNN_DATA_FLOAT, 3, dims, strides);
}

// setCtcTimeMajorTensor can describe the array: int-sized extents/strides, including the substituted unit-axis stride.
static bool cudnnCtcTensorDescribable(NDArray* array) {
  if (array->rankOf() != 3 || !cudnnStridesRepresentable(array)) return false;
  LongType extent = 1;
  for (int i = 0; i < 3; ++i)
    if (array->sizeAt(i) != 1) extent = std::max<LongType>(extent, array->sizeAt(i) * array->strideAt(i));
  return extent <= static_cast<LongType>(std::numeric_limits<int>::max());
}

// losses: FLOAT32 [batch], dense. gradients: nullptr (loss only) or FLOAT32 with the logits' shape.
static void cudnnCtcLossV8(LaunchContext* context, NDArray* targetLabels, NDArray* logits, NDArray* targetLabelLengths,
                           NDArray* logitLengths, NDArray* losses, NDArray* gradients) {
  const LongType batch = logits->sizeAt(0);
  const LongType maxTime = logits->sizeAt(1);
  const LongType maxLabelLen = targetLabels->sizeAt(1);

  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  CudnnTensor probsDesc, gradsDesc(nullptr);
  setCtcTimeMajorTensor(probsDesc, logits);
  if (gradients != nullptr) {
    gradsDesc.create();
    setCtcTimeMajorTensor(gradsDesc, gradients);
  }

  CTCLossDesc ctcLossDesc;
  ctcLossDesc.setDeviceApi(CUDNN_LOSS_NORMALIZATION_SOFTMAX, static_cast<int>(maxLabelLen));

  size_t workspaceSize = 0;
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetCTCLossWorkspaceSize_v8),
                          cudnnGetCTCLossWorkspaceSize_v8(*handle, CUDNN_CTC_LOSS_ALGO_DETERMINISTIC, ctcLossDesc,
                                                          probsDesc, gradsDesc, &workspaceSize));

  // packed int32 scratch: [labels: batch * maxLabelLen (upper bound)] [labelLengths: batch] [inputLengths: batch]
  PointersManager manager(context, "cudnnCtcLossV8");
  auto packed = reinterpret_cast<int32_t*>(
      manager.allocateDevMem(static_cast<size_t>(batch * maxLabelLen + 2 * batch) * sizeof(int32_t)));
  int32_t* packedLabels = packed;
  int32_t* packedLabelLengths = packed + batch * maxLabelLen;
  int32_t* packedInputLengths = packedLabelLengths + batch;
  void* workspace = workspaceSize > 0 ? manager.allocateDevMem(workspaceSize) : nullptr;

  NDArray::prepareSpecialUse({losses, gradients}, {logits, targetLabels, targetLabelLengths, logitLengths});

  const dim3 packDims = cudnnCtcPackDims(batch, maxLabelLen);
  if (targetLabels->dataType() == INT32)
    launchCudnnCtcPack<int32_t>(stream, packDims, targetLabels, targetLabelLengths, logitLengths, batch, maxTime,
                                maxLabelLen, packedLabels, packedLabelLengths, packedInputLengths);
  else
    launchCudnnCtcPack<LongType>(stream, packDims, targetLabels, targetLabelLengths, logitLengths, batch, maxTime,
                                 maxLabelLen, packedLabels, packedLabelLengths, packedInputLengths);

  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnCTCLoss_v8),
      cudnnCTCLoss_v8(*handle, CUDNN_CTC_LOSS_ALGO_DETERMINISTIC, ctcLossDesc, probsDesc, logits->specialBuffer(),
                      packedLabels, packedLabelLengths, packedInputLengths, losses->specialBuffer(), gradsDesc,
                      gradients != nullptr ? gradients->specialBuffer() : nullptr, workspaceSize, workspace));

  NDArray::registerSpecialUse({losses, gradients}, {logits, targetLabels, targetLabelLengths, logitLengths});
}

// Shape/dtype/layout-only admission shared by ctc_loss and ctc_loss_grad. Never reads array contents.
static bool cudnnCtcOperandsUsable(sd::graph::Context& block, NDArray* targetLabels, NDArray* logits,
                                   NDArray* targetLabelLengths, NDArray* logitLengths) {
  if (block.getIArguments()->size() < 1 || block.getIArguments()->at(0) != 0) return false;  // cuDNN blank is 0
  if (logits->rankOf() != 3 || targetLabels->rankOf() != 2 || targetLabelLengths->rankOf() != 1 ||
      logitLengths->rankOf() != 1)
    return false;
  if (logits->isEmpty() || targetLabels->isEmpty() || targetLabelLengths->isEmpty() || logitLengths->isEmpty())
    return false;
  // cudnnCTCLoss_v8: "A compute or data type other than FLOAT was chosen" -> NOT_SUPPORTED
  if (logits->dataType() != FLOAT32) return false;
  // the packing kernel reads labels and both length arrays with one index type, as the native kernel does
  const auto indexType = targetLabels->dataType();
  if ((indexType != INT32 && indexType != INT64) || targetLabelLengths->dataType() != indexType ||
      logitLengths->dataType() != indexType)
    return false;
  const LongType batch = logits->sizeAt(0);
  const LongType maxLabelLen = targetLabels->sizeAt(1);
  const LongType intMax = static_cast<LongType>(std::numeric_limits<int>::max());
  return targetLabels->sizeAt(0) == batch && targetLabelLengths->lengthOf() == batch &&
         logitLengths->lengthOf() == batch && maxLabelLen >= 1 && maxLabelLen <= kCudnnCtcMaxLabelLength &&
         batch * maxLabelLen + 2 * batch <= intMax && cudnnCtcTensorDescribable(logits);
}

// Op macros below open SD_NS themselves (platform_boilerplate.h) — the
// file-level wrap must end before them or SD_NS nests inside itself.
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

PLATFORM_IMPL(ctc_loss, ENGINE_CUDA) {
  auto targetLabels = INPUT_VARIABLE(0);
  auto logitInput = INPUT_VARIABLE(1);
  auto targetLabelLengths = INPUT_VARIABLE(2);
  auto logitInputLengths = INPUT_VARIABLE(3);
  auto outputLosses = OUTPUT_VARIABLE(0);

  cudnnCtcLossV8(block.launchContext(), targetLabels, logitInput, targetLabelLengths, logitInputLengths, outputLosses,
                 nullptr);
  return Status::OK;
}

PLATFORM_CHECK(ctc_loss, ENGINE_CUDA) {
  auto targetLabels = INPUT_VARIABLE(0);
  auto logitInput = INPUT_VARIABLE(1);
  auto targetLabelLengths = INPUT_VARIABLE(2);
  auto logitInputLengths = INPUT_VARIABLE(3);
  auto outputLosses = OUTPUT_VARIABLE(0);

  Requirements req("CUDNN CTC_LOSS OP");
  req.expectTrue(makeInfoVariable(cudnnCtcOperandsUsable(block, targetLabels, logitInput, targetLabelLengths,
                                                         logitInputLengths),
                                  "CTC_OPERANDS"),
                 "blank 0; FLOAT32 logits [b,t,c]; INT32/INT64 labels [b,l<=255] and lengths [b]; int-sized") &&
      req.expectEq(makeInfoVariable(outputLosses->dataType(), TYPE_MSG_OUTPUT0), FLOAT32) &&
      req.expectEq(makeInfoVariable(outputLosses->lengthOf(), "OUTPUT0_LENGTH"),
                   makeInfoVariable(logitInput->sizeAt(0), "batch")) &&
      // cuDNN writes costs[batch] contiguously
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(outputLosses), "DENSE_C_OUTPUT0"));
  req.logTheSuccess();
  return req;
}

PLATFORM_IMPL(ctc_loss_grad, ENGINE_CUDA) {
  auto targetLabels = INPUT_VARIABLE(0);
  auto logitInput = INPUT_VARIABLE(1);
  auto targetLabelLengths = INPUT_VARIABLE(2);
  auto logitInputLengths = INPUT_VARIABLE(3);
  auto outputGradients = OUTPUT_VARIABLE(0);
  REQUIRE_TRUE(outputGradients->isSameShape(logitInput), 0,
               "CtcLoss Gradient: wrong shape of output array, expected is %s but got %s instead !",
               ShapeUtils::shapeAsString(logitInput).c_str(), ShapeUtils::shapeAsString(outputGradients).c_str());

  // cudnnCTCLoss_v8 always produces costs; they land in a stream-ordered scratch the op does not return
  std::vector<LongType> lossShape = {logitInput->sizeAt(0)};
  NDArray losses('c', lossShape, FLOAT32, block.launchContext());
  cudnnCtcLossV8(block.launchContext(), targetLabels, logitInput, targetLabelLengths, logitInputLengths, &losses,
                 outputGradients);
  return Status::OK;
}

PLATFORM_CHECK(ctc_loss_grad, ENGINE_CUDA) {
  auto targetLabels = INPUT_VARIABLE(0);
  auto logitInput = INPUT_VARIABLE(1);
  auto targetLabelLengths = INPUT_VARIABLE(2);
  auto logitInputLengths = INPUT_VARIABLE(3);
  auto outputGrads = OUTPUT_VARIABLE(0);

  Requirements req("CUDNN CTC_LOSS_GRAD OP");
  req.expectTrue(makeInfoVariable(cudnnCtcOperandsUsable(block, targetLabels, logitInput, targetLabelLengths,
                                                         logitInputLengths),
                                  "CTC_OPERANDS"),
                 "blank 0; FLOAT32 logits [b,t,c]; INT32/INT64 labels [b,l<=255] and lengths [b]; int-sized") &&
      req.expectEq(makeInfoVariable(outputGrads->dataType(), TYPE_MSG_OUTPUT0), FLOAT32) &&
      req.expectTrue(makeInfoVariable(outputGrads->isSameShape(logitInput), SHAPE_MSG_OUTPUT_ "#0")) &&
      req.expectTrue(makeInfoVariable(cudnnCtcTensorDescribable(outputGrads), "OUTPUT0_STRIDES"));
  req.logTheSuccess();
  return req;
}

#endif  // CUDNN_VERSION >= CUDNN_CTC_DEVICE_API_VERSION

}  // namespace platforms
}  // namespace ops
}  // namespace sd
