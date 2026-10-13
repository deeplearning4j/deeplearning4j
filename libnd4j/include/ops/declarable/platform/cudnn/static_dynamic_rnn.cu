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
// @author Adam Gibson
//
// cuDNN platform helpers for the Elman (tanh) RNN ops static_rnn and dynamic_rnn.
//
// Native reference: ops/declarable/helpers/impl/rnn.cpp (rnnCell / rnnTimeLoop)
//   h_t = tanh(x_t * Wx + b[0:nU] + h_{t-1} * Wh + b[nU:2nU]),  h_{-1} = h0 or zeros
//   hFinal = h_{time-1} when no maxTimeStep input is present.
// cuDNN CUDNN_RNN_TANH with CUDNN_RNN_DOUBLE_BIAS computes the same cell:
//   h_t = tanh(W x_t + bW + R h_{t-1} + bR), so W = Wx^T, R = Wh^T, bW = b[0:nU], bR = b[nU:2nU].
//

#include <array/NDArrayFactory.h>
#include <ops/declarable/OpRegistrator.h>

#include <limits>
#include <vector>

#include "cudnnUtils.h"

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// static_rnn / dynamic_rnn are single-layer, unidirectional tanh cells.
constexpr int kElmanNumLayers = 1;

// true when the IMPL will run the cuDNN 8.0.1+ RNN API (the only path that supports batch-major data)
static bool elmanRnnUsesV8Api() {
#if CUDNN_VERSION < CUDNN_NEW_RNN_API_VER
  return false;
#elif CUDNN_VERSION < 9000
  return cudnnGetVersion() >= CUDNN_NEW_RNN_API_VER;
#else
  return true;
#endif
}

// Wx [nIn, nU] -> W [nU, nIn] and Wh [nU, nU] -> R [nU, nU], both dense c-order (cuDNN computes W x)
static NDArray elmanTransposedC(NDArray *weights) {
  auto *tPtr = weights->transpose();
  auto *dPtr = tPtr->dup('c');
  NDArray result = std::move(*dPtr);
  delete dPtr;
  delete tPtr;
  return result;
}

#if CUDNN_VERSION < 9000
// Old RNN API (cuDNN < 9.0) — sequence-major data only.
static void cudnn_elman_rnn_old(LaunchContext *contextPtr, NDArray *input, NDArray *inputWeights,
                                NDArray *recurrentWeights, NDArray *biases, NDArray *initialState, NDArray *output,
                                NDArray *finalState, int maxSeqLength, int batchSize, int inputSize, int hiddenSize) {
  sd_debug("cudnn static/dynamic rnn api %s \n", "v6");

  cudnnHandle_t handle = *(reinterpret_cast<cudnnHandle_t *>(contextPtr->getCuDnnHandle()));
  auto stream = cudnnCaptureAwareStream(contextPtr->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(handle, stream));

  const auto cudnnType = cudnnDataType(input->dataType());
  const auto dataTypeSize = input->sizeOfT();
  // HALF data runs with FLOAT math precision (cuDNN pseudo-half configuration)
  const auto mathPrec = input->dataType() == HALF ? CUDNN_DATA_FLOAT : cudnnType;

  constexpr int rankOf = 3;
  const int dimsX[rankOf] = {batchSize, inputSize, 1};
  const int stridesX[rankOf] = {inputSize, 1, 1};
  const int dimsY[rankOf] = {batchSize, hiddenSize, 1};
  const int stridesY[rankOf] = {hiddenSize, 1, 1};
  const int dimH[rankOf] = {kElmanNumLayers, batchSize, hiddenSize};
  const int strideH[rankOf] = {batchSize * hiddenSize, hiddenSize, 1};

  CudnnTensorList xDescList(maxSeqLength);
  CudnnTensorList yDescList(maxSeqLength);
  for (int i = 0; i < maxSeqLength; i++) {
    xDescList.set(i, cudnnType, rankOf, dimsX, stridesX);
    yDescList.set(i, cudnnType, rankOf, dimsY, stridesY);
  }

  CudnnTensor hxDesc, hyDesc;
  hxDesc.set(cudnnType, rankOf, dimH, strideH);
  hyDesc.set(cudnnType, rankOf, dimH, strideH);

  PointersManager manager(contextPtr, __func__);

  DropoutDesc dropoutDesc(nullptr);
  RnnDesc rnnDesc;
  rnnDesc.setUsingOldAPI(handle, CUDNN_LINEAR_INPUT, CUDNN_UNIDIRECTIONAL, CUDNN_RNN_TANH, CUDNN_RNN_ALGO_STANDARD,
                         mathPrec, hiddenSize, kElmanNumLayers, dropoutDesc);

  size_t weightsSize = 0;
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetRNNParamsSize),
                          cudnnGetRNNParamsSize(handle, rnnDesc, xDescList.get(0), &weightsSize, cudnnType));

  FilterDesc wDesc;
  int dimW[] = {static_cast<int>(weightsSize / dataTypeSize), 1, 1};
  wDesc.set(cudnnType, CUDNN_TENSOR_NCHW, 3, dimW);
  void *weightsSpace = manager.allocateDevMem(weightsSize);

  size_t workSpaceSizeInBytes = 0;
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnGetRNNWorkspaceSize),
      cudnnGetRNNWorkspaceSize(handle, rnnDesc, maxSeqLength, xDescList.getDescriptors(), &workSpaceSizeInBytes));
  void *workSpace = manager.allocateDevMem(workSpaceSizeInBytes);

  NDArray::prepareSpecialUse({output, finalState}, {input, inputWeights, recurrentWeights, biases, initialState});

  NDArray inputWeightsT = elmanTransposedC(inputWeights);
  NDArray recurrentWeightsT = elmanTransposedC(recurrentWeights);

  // parameters go to the locations cudnnGetRNNLinLayerMatrixParams / cudnnGetRNNLinLayerBiasParams report
  const LongType elementSize = dataTypeSize;
  const auto *biasesData = reinterpret_cast<const uint8_t *>(biases->specialBuffer());
  // linLayerID 0: input matrix W with bias bW = b[0:nU]
  copyRnnLinLayerLegacy(handle, rnnDesc, 0, xDescList.get(0), wDesc, weightsSpace, 0, inputWeightsT.specialBuffer(),
                        static_cast<LongType>(hiddenSize) * inputSize, biasesData, hiddenSize, elementSize, stream);
  // linLayerID 1: recurrent matrix R with bias bR = b[nU:2nU]
  copyRnnLinLayerLegacy(handle, rnnDesc, 0, xDescList.get(0), wDesc, weightsSpace, 1,
                        recurrentWeightsT.specialBuffer(), static_cast<LongType>(hiddenSize) * hiddenSize,
                        biasesData + static_cast<LongType>(hiddenSize) * elementSize, hiddenSize, elementSize,
                        stream);

  // hx == nullptr is cuDNN's zero initial state, which matches the native op without h0
  const void *hxData = initialState ? initialState->specialBuffer() : nullptr;

  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnRNNForwardInference),
      cudnnRNNForwardInference(handle, rnnDesc, maxSeqLength, xDescList.getDescriptors(), input->specialBuffer(),
                               hxDesc, hxData, nullptr, nullptr, wDesc, weightsSpace, yDescList.getDescriptors(),
                               output->specialBuffer(), hyDesc, finalState->specialBuffer(), nullptr, nullptr,
                               workSpace, workSpaceSizeInBytes));

  NDArray::registerSpecialUse({output, finalState},
                              {input, inputWeights, recurrentWeights, biases, initialState, &inputWeightsT,
                               &recurrentWeightsT});
}
#endif  // CUDNN_VERSION < 9000

#if CUDNN_VERSION >= CUDNN_NEW_RNN_API_VER
// New RNN API (cuDNN 8.0.1+). layout selects [time, bS, n] (SEQ_MAJOR) or [bS, time, n] (BATCH_MAJOR).
static void cudnn_elman_rnn_v8(LaunchContext *contextPtr, cudnnRNNDataLayout_t layout, NDArray *input,
                               NDArray *inputWeights, NDArray *recurrentWeights, NDArray *biases,
                               NDArray *initialState, NDArray *output, NDArray *finalState, int maxSeqLength,
                               int batchSize, int inputSize, int hiddenSize) {
  sd_debug("cudnn static/dynamic rnn api %s \n", "v8");

  cudnnHandle_t handle = *(reinterpret_cast<cudnnHandle_t *>(contextPtr->getCuDnnHandle()));
  auto stream = cudnnCaptureAwareStream(contextPtr->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(handle, stream));

  const auto cudnnType = cudnnDataType(input->dataType());
  const auto dataTypeSize = input->sizeOfT();
  // HALF data runs with FLOAT math precision (cuDNN pseudo-half configuration)
  const auto mathPrec = input->dataType() == HALF ? CUDNN_DATA_FLOAT : cudnnType;

  // Every sample runs the full sequence. The host copy of the lengths is built here instead of reading the
  // device array back (no host sync); the device copy is what cudnnRNNForward consumes asynchronously.
  std::vector<int> hostSeqLengths(static_cast<size_t>(batchSize), maxSeqLength);
  std::vector<LongType> seqShape{static_cast<LongType>(batchSize)};
  NDArray devSeqLengths('c', seqShape, INT32, contextPtr);
  devSeqLengths.assign(maxSeqLength);

  PointersManager manager(contextPtr, __func__);

  constexpr int rankOf = 3;
  const int dimH[rankOf] = {kElmanNumLayers, batchSize, hiddenSize};
  const int strideH[rankOf] = {batchSize * hiddenSize, hiddenSize, 1};
  CudnnTensor hDesc;
  hDesc.set(cudnnType, rankOf, dimH, strideH);

  DropoutDesc dropoutDesc(nullptr);
  RnnDesc rnnDesc;
  rnnDesc.set(CUDNN_RNN_ALGO_STANDARD, CUDNN_RNN_TANH, CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL,
              CUDNN_LINEAR_INPUT, cudnnType, mathPrec, CUDNN_FMA_MATH, inputSize, hiddenSize, hiddenSize,
              kElmanNumLayers, dropoutDesc, CUDNN_RNN_PADDED_IO_ENABLED);

  RnnDataDesc xDataDesc, yDataDesc;
  float paddingFill = 0.0f;
  xDataDesc.set(cudnnType, layout, maxSeqLength, batchSize, inputSize, hostSeqLengths.data(),
                reinterpret_cast<void *>(&paddingFill));
  yDataDesc.set(cudnnType, layout, maxSeqLength, batchSize, hiddenSize, hostSeqLengths.data(),
                reinterpret_cast<void *>(&paddingFill));

  size_t weightsSize = 0;
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetRNNWeightSpaceSize),
                          cudnnGetRNNWeightSpaceSize(handle, rnnDesc, &weightsSize));
  void *weightsSpace = manager.allocateDevMem(weightsSize);

  size_t workSpaceSizeInBytes = 0;
  size_t reserveSpaceSizeInBytes = 0;
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetRNNTempSpaceSizes),
                          cudnnGetRNNTempSpaceSizes(handle, rnnDesc, CUDNN_FWD_MODE_INFERENCE, xDataDesc,
                                                    &workSpaceSizeInBytes, &reserveSpaceSizeInBytes));
  void *workSpace = manager.allocateDevMem(workSpaceSizeInBytes);

  NDArray::prepareSpecialUse({output, finalState},
                             {input, inputWeights, recurrentWeights, biases, initialState, &devSeqLengths});

  NDArray inputWeightsT = elmanTransposedC(inputWeights);
  NDArray recurrentWeightsT = elmanTransposedC(recurrentWeights);

  // parameters go to the locations cudnnGetRNNWeightParams reports
  const LongType elementSize = dataTypeSize;
  const auto *biasesData = reinterpret_cast<const uint8_t *>(biases->specialBuffer());
  // linLayerID 0: input matrix W with bias bW = b[0:nU]
  copyRnnLinLayerV8(handle, rnnDesc, 0, weightsSize, weightsSpace, 0, inputWeightsT.specialBuffer(),
                    static_cast<LongType>(hiddenSize) * inputSize, biasesData, hiddenSize, elementSize, stream);
  // linLayerID 1: recurrent matrix R with bias bR = b[nU:2nU]
  copyRnnLinLayerV8(handle, rnnDesc, 0, weightsSize, weightsSpace, 1, recurrentWeightsT.specialBuffer(),
                    static_cast<LongType>(hiddenSize) * hiddenSize,
                    biasesData + static_cast<LongType>(hiddenSize) * elementSize, hiddenSize, elementSize, stream);

  // hx == nullptr is cuDNN's zero initial state, which matches the native op without h0
  const void *hxData = initialState ? initialState->specialBuffer() : nullptr;

  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnRNNForward),
      cudnnRNNForward(handle, rnnDesc, CUDNN_FWD_MODE_INFERENCE,
                      reinterpret_cast<const int32_t *>(devSeqLengths.specialBuffer()), xDataDesc,
                      input->specialBuffer(), yDataDesc, output->specialBuffer(), hDesc, hxData,
                      finalState->specialBuffer(), nullptr, nullptr, nullptr, weightsSize, weightsSpace,
                      workSpaceSizeInBytes, workSpace, 0, nullptr));

  NDArray::registerSpecialUse({output, finalState},
                              {input, inputWeights, recurrentWeights, biases, initialState, &devSeqLengths,
                               &inputWeightsT, &recurrentWeightsT});
}
#endif  // CUDNN_VERSION >= CUDNN_NEW_RNN_API_VER

// Shared CHECK for static_rnn (always time-major) and dynamic_rnn (time-major per IArg 0).
// Admits only the inputs the IMPL reproduces exactly:
//   * width 4 (x, Wx, Wh, b) or width 5 whose input #4 is the rank-2 h0. Any maxTimeStep input (rank-1 input #4,
//     or width 6) stays native: it needs per-sample lengths on the host plus the native zero-fill of h for
//     t >= maxTimeStep and hFinal = h[maxTimeStep - 1].
//   * every array in the x dtype, x in {HALF, FLOAT32, DOUBLE}; the native op's shape contract including
//     Wx[0] == nIn (the native op relies on mmul to reject it); h and hFinal shaped as the native shape function
//     produces them; dims within int (cuDNN descriptors are int).
//   * x, h, hFinal, h0 and b dense row-major (their buffers go to cuDNN as-is). Wx and Wh are transposed into
//     fresh c-order copies, so any layout is accepted for them.
//   * batch-major data only when the cuDNN 8.0.1+ RNN API runs; the old API is sequence-major only.
static bool checkElmanRnnCommon(graph::Context &block, NDArray *h, NDArray *hFinal, const char *prefix,
                                bool timeMajor) {
  Requirements req(prefix);
  const auto width = block.width();
  if (!req.expectTrue(makeInfoVariable(width == 4 || width == 5, "INPUT_COUNT_IS_4_OR_5"),
                      "maxTimeStep (width 6) keeps the native time loop"))
    return false;
  NDArray *h0 = width == 5 ? INPUT_VARIABLE(4) : nullptr;
  if (!req.expectTrue(makeInfoVariable(h0 == nullptr || h0->rankOf() == 2, "INPUT#4_IS_RANK2_H0"),
                      "a rank-1 input #4 is maxTimeStep, which keeps the native time loop"))
    return false;

  auto x = INPUT_VARIABLE(0);   // [time, bS, nIn] or [bS, time, nIn]
  auto Wx = INPUT_VARIABLE(1);  // [nIn, nU]
  auto Wh = INPUT_VARIABLE(2);  // [nU, nU]
  auto b = INPUT_VARIABLE(3);   // [2*nU]

  if (!(req.expectFalse(makeInfoVariable(x->isEmpty(), IS_EMPTY_MSG_INPUT0), EXPECTED_FALSE) &&
        req.expectEq(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT0), 3) &&
        req.expectEq(makeInfoVariable(Wx->rankOf(), RANK_MSG_INPUT1), 2) && h != nullptr && hFinal != nullptr))
    return false;

  const LongType time = timeMajor ? x->sizeAt(0) : x->sizeAt(1);
  const LongType bS = timeMajor ? x->sizeAt(1) : x->sizeAt(0);
  const LongType nIn = x->sizeAt(2);
  const LongType nU = Wx->sizeAt(1);
  const LongType intMax = static_cast<LongType>(std::numeric_limits<int>::max());

  std::vector<LongType> expectedHShape;
  if (timeMajor)
    expectedHShape = {time, bS, nU};
  else
    expectedHShape = {bS, time, nU};
  const std::vector<LongType> expectedWhShape = {nU, nU};
  const std::vector<LongType> expectedBShape = {2 * nU};
  const std::vector<LongType> expectedStateShape = {bS, nU};

  const DataType xType = x->dataType();

  req.expectIn(makeInfoVariable(xType, TYPE_MSG_INPUT0), {HALF, FLOAT32, DOUBLE}) &&
      req.expectEq(makeInfoVariable(Wx->dataType(), TYPE_MSG_INPUT1), makeInfoVariable(xType, TYPE_MSG_INPUT0)) &&
      req.expectEq(makeInfoVariable(Wh->dataType(), TYPE_MSG_INPUT2), makeInfoVariable(xType, TYPE_MSG_INPUT0)) &&
      req.expectEq(makeInfoVariable(b->dataType(), TYPE_MSG_INPUT3), makeInfoVariable(xType, TYPE_MSG_INPUT0)) &&
      req.expectEq(makeInfoVariable(h->dataType(), TYPE_MSG_OUTPUT0), makeInfoVariable(xType, TYPE_MSG_INPUT0)) &&
      req.expectEq(makeInfoVariable(hFinal->dataType(), TYPE_MSG_OUTPUT1),
                   makeInfoVariable(xType, TYPE_MSG_INPUT0)) &&
      req.expectTrue(makeInfoVariable(h0 == nullptr || h0->dataType() == xType, TYPE_MSG_INPUT_ "#4"),
                     "h0 must share the input type") &&
      req.expectTrue(makeInfoVariable(nU >= 1, "NUM_UNITS_POSITIVE")) &&
      req.expectEq(makeInfoVariable(Wx->sizeAt(0), SHAPE_MSG_INPUT1), makeInfoVariable(nIn, SHAPE_MSG_INPUT0)) &&
      req.expectTrue(makeInfoVariable(Wh->isSameShape(expectedWhShape), SHAPE_MSG_INPUT2)) &&
      req.expectTrue(makeInfoVariable(b->isSameShape(expectedBShape), SHAPE_MSG_INPUT3)) &&
      req.expectTrue(makeInfoVariable(h0 == nullptr || h0->isSameShape(expectedStateShape), SHAPE_MSG_INPUT_ "#4")) &&
      req.expectTrue(makeInfoVariable(h->isSameShape(expectedHShape), SHAPE_MSG_OUTPUT0)) &&
      req.expectTrue(makeInfoVariable(hFinal->isSameShape(expectedStateShape), SHAPE_MSG_OUTPUT1)) &&
      req.expectTrue(makeInfoVariable(time <= intMax && bS <= intMax && nIn <= intMax && nU <= intMax &&
                                          bS * nU <= intMax,
                                      "DIMS_FIT_INT")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(x), "DENSE_C_INPUT0")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(b), "DENSE_C_INPUT3")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(h0), "DENSE_C_INPUT4")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(h), "DENSE_C_OUTPUT0")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(hFinal), "DENSE_C_OUTPUT1")) &&
      req.expectTrue(makeInfoVariable(timeMajor || elmanRnnUsesV8Api(), "BATCH_MAJOR_NEEDS_CUDNN_V8_RNN_API"));

  req.logTheSuccess();
  return req;
}

// Shared IMPL. The CHECK above guarantees: width 4 or 5 (input #4 = h0), dense c-order buffers, matching dtypes
// and shapes, and batch-major only with the v8 API.
static Status invokeElmanRnn(graph::Context &block, NDArray *h, NDArray *hFinal, bool timeMajor) {
  auto x = INPUT_VARIABLE(0);
  auto Wx = INPUT_VARIABLE(1);
  auto Wh = INPUT_VARIABLE(2);
  auto b = INPUT_VARIABLE(3);
  NDArray *h0 = block.width() == 5 ? INPUT_VARIABLE(4) : nullptr;

  const int time = static_cast<int>(timeMajor ? x->sizeAt(0) : x->sizeAt(1));
  const int bS = static_cast<int>(timeMajor ? x->sizeAt(1) : x->sizeAt(0));
  const int nIn = static_cast<int>(x->sizeAt(2));
  const int nU = static_cast<int>(Wx->sizeAt(1));

  auto contextPtr = block.launchContext();

#if CUDNN_VERSION >= CUDNN_NEW_RNN_API_VER
  const cudnnRNNDataLayout_t layout =
      timeMajor ? CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED : CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED;
#endif

#if CUDNN_VERSION < CUDNN_NEW_RNN_API_VER
  if (!timeMajor) THROW_EXCEPTION("cuDNN dynamic_rnn: batch-major data requires the cuDNN 8.0.1+ RNN API");
  cudnn_elman_rnn_old(contextPtr, x, Wx, Wh, b, h0, h, hFinal, time, bS, nIn, nU);
#elif CUDNN_VERSION < 9000
  if (cudnnGetVersion() >= CUDNN_NEW_RNN_API_VER) {
    cudnn_elman_rnn_v8(contextPtr, layout, x, Wx, Wh, b, h0, h, hFinal, time, bS, nIn, nU);
  } else {
    if (!timeMajor) THROW_EXCEPTION("cuDNN dynamic_rnn: batch-major data requires the cuDNN 8.0.1+ RNN API");
    cudnn_elman_rnn_old(contextPtr, x, Wx, Wh, b, h0, h, hFinal, time, bS, nIn, nU);
  }
#else
  // cuDNN 9.0+ — old RNN API removed, always use v8
  cudnn_elman_rnn_v8(contextPtr, layout, x, Wx, Wh, b, h0, h, hFinal, time, bS, nIn, nU);
#endif

  return Status::OK;
}

// dynamic_rnn: IArg 0 != 0 means [time, bS, ...], otherwise [bS, time, ...] (generic/nn/recurrent/dynamicRNN.cpp)
static bool dynamicRnnTimeMajor(graph::Context &block) {
  return block.getIArguments()->size() > 0 && INT_ARG(0) != 0;
}

// Op macros below open SD_NS themselves (platform_boilerplate.h) — the
// file-level wrap must end before them or SD_NS nests inside itself.
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(static_rnn, ENGINE_CUDA) {
  return invokeElmanRnn(block, OUTPUT_VARIABLE(0), OUTPUT_VARIABLE(1), true);
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(static_rnn, ENGINE_CUDA) {
  return checkElmanRnnCommon(block, OUTPUT_VARIABLE(0), OUTPUT_VARIABLE(1), "CUDNN STATIC_RNN OP", true);
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(dynamic_rnn, ENGINE_CUDA) {
  return invokeElmanRnn(block, OUTPUT_VARIABLE(0), OUTPUT_VARIABLE(1), dynamicRnnTimeMajor(block));
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(dynamic_rnn, ENGINE_CUDA) {
  return checkElmanRnnCommon(block, OUTPUT_VARIABLE(0), OUTPUT_VARIABLE(1), "CUDNN DYNAMIC_RNN OP",
                             dynamicRnnTimeMajor(block));
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
