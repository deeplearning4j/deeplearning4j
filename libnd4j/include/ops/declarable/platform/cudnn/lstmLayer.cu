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
// @author AbdelRauf
//
// cuDNN platform helper for the lstmLayer op.
//
// Native reference: ops/declarable/helpers/impl/lstmLayer.cpp (lstmLayerCell / lstmLayerTimeLoop), gate order
// i, f, g (c'), o:
//   z = x Wx + hI Wr + b,  i = act(z_i), f = act(z_f), g = actC(z_g), o = act(z_o)
//   c = clip(f * cI + i * g),  h = o * actH(c)
// With act = sigmoid (id 2), actC = actH = tanh (id 0), no peepholes, this is cuDNN CUDNN_LSTM with
// CUDNN_RNN_DOUBLE_BIAS: linear layers 0..3 are W_i/W_f/W_g/W_o = Wx^T gate blocks with bW = b gate blocks,
// linear layers 4..7 are R_i/R_f/R_g/R_o = Wr^T gate blocks with bR = 0, and cuDNN MINMAX clipping is the native
// LstmClip of the cell state. Bidirectional concat (directionMode 3) is cuDNN CUDNN_BIDIRECTIONAL: pseudo layer 0
// is the forward direction, 1 the backward one, y = [fwd | bwd] along the last axis, hy/cy = [2, bS, nOut].
// With sequence lengths, native and cuDNN both run each sample over [0, len) (the backward direction from len-1),
// zero the padded outputs, and native zeroes hL/cL of zero-length samples, which the helper reproduces.
//

#include <array/NDArrayFactory.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <ops/declarable/OpRegistrator.h>

#include <limits>
#include <string>
#include <vector>

#include "cudnnUtils.h"

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// the lstmLayer op is a single physical layer with 4 gates
constexpr int kLstmNumLayers = 1;
constexpr int kLstmGates = 4;

// true when the IMPL will run the cuDNN 8.0.1+ RNN API (the only path with batch-major data and sequence lengths)
static bool lstmUsesV8Api() {
#if CUDNN_VERSION < CUDNN_NEW_RNN_API_VER
  return false;
#elif CUDNN_VERSION < 9000
  return cudnnGetVersion() >= CUDNN_NEW_RNN_API_VER;
#else
  return true;
#endif
}

// true when the old RNN API can apply cell clipping (cudnnRNNSetClip, cuDNN 7.2.1+)
static bool lstmOldApiCanClip() {
#if CUDNN_VERSION >= CUDNN_CLIPPING_API_VER
  return cudnnGetVersion() >= CUDNN_CLIPPING_API_VER;
#else
  return false;
#endif
}

// HALF data runs with FLOAT math precision (cuDNN pseudo-half configuration)
static cudnnDataType_t lstmMathPrecision(DataType dataType) {
  return dataType == HALF ? CUDNN_DATA_FLOAT : cudnnDataType(dataType);
}

// Wx [nIn, 4nOut] / [2, nIn, 4nOut] -> [4nOut, nIn] / [2, 4nOut, nIn] (same for Wr), dense c-order: gate g of
// pseudo layer p is then the contiguous row block starting at (p * 4 + g) * nOut rows
static NDArray lstmTransposedC(NDArray *weights) {
  NDArray *pPtr;
  if (weights->rankOf() == 3) {
    std::vector<LongType> dims = {0, 2, 1};
    pPtr = weights->permute(dims, false, false);
  } else {
    pPtr = weights->transpose();
  }
  auto *dPtr = pPtr->dup('c');
  NDArray result = std::move(*dPtr);
  delete dPtr;
  delete pPtr;
  return result;
}

static void lstmRequireCuda(cudaError_t status, const char *what) {
  if (status != cudaSuccess) {
    std::string message = std::string("cuDNN lstmLayer: ") + what + " failed: " + cudaGetErrorString(status);
    THROW_EXCEPTION(message.c_str());
  }
}

// Places every linear layer at the location the RNN API reports for it. place(p, linLayer, matrix, matrixElements,
// bias, biasElements) is the API-specific placement call.
template <typename Place>
static void placeLstmWeights(Place &&place, NDArray &WxT, NDArray &WrT, NDArray *b, int numDirections, int nIn,
                             int nOut, LongType elementSize) {
  const auto *wxData = reinterpret_cast<const uint8_t *>(WxT.specialBuffer());
  const auto *wrData = reinterpret_cast<const uint8_t *>(WrT.specialBuffer());
  const auto *bData = b != nullptr ? reinterpret_cast<const uint8_t *>(b->specialBuffer()) : nullptr;
  const LongType wBlock = static_cast<LongType>(nOut) * nIn;
  const LongType rBlock = static_cast<LongType>(nOut) * nOut;
  for (int p = 0; p < numDirections; ++p) {
    for (int g = 0; g < kLstmGates; ++g) {
      const LongType gateRow = static_cast<LongType>(p) * kLstmGates + g;
      // linear layer g: W gate block, bias bW = b[p, g*nOut : (g+1)*nOut] (zeros without biases)
      place(p, g, wxData + gateRow * wBlock * elementSize, wBlock,
            bData != nullptr ? bData + gateRow * nOut * elementSize : nullptr, static_cast<LongType>(nOut));
      // linear layer 4 + g: R gate block, bias bR = 0
      place(p, kLstmGates + g, wrData + gateRow * rBlock * elementSize, rBlock, nullptr,
            static_cast<LongType>(nOut));
    }
  }
}

#if CUDNN_VERSION < 9000
// Old RNN API (cuDNN < 9.0) — removed APIs in cuDNN 9.0. Sequence-major data and full-length sequences only
// (the CHECK keeps sequence lengths on the v8 path); dataFormat 1 is permuted to sequence-major and back.
static void cudnn_lstm_old(LaunchContext *contextPtr, int dataFormat, NDArray *x, NDArray *Wx, NDArray *Wr,
                           NDArray *b, NDArray *hI, NDArray *cI, NDArray *h, NDArray *hL, NDArray *cL, int sL, int bS,
                           int nIn, int nOut, double cellClip, bool isBidirectional) {
  sd_debug("cudnn lstmLayer api %s \n", "v6");

  cudnnHandle_t handle = *(reinterpret_cast<cudnnHandle_t *>(contextPtr->getCuDnnHandle()));
  auto stream = cudnnCaptureAwareStream(contextPtr->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(handle, stream));

  const auto cudnnType = cudnnDataType(x->dataType());
  const LongType dataTypeSize = x->sizeOfT();
  const int numDirections = isBidirectional ? 2 : 1;

  constexpr int rankOf = 3;
  const int dimsX[rankOf] = {bS, nIn, 1};
  const int stridesX[rankOf] = {nIn, 1, 1};
  const int dimsY[rankOf] = {bS, nOut * numDirections, 1};
  const int stridesY[rankOf] = {nOut * numDirections, 1, 1};
  const int dimC[rankOf] = {kLstmNumLayers * numDirections, bS, nOut};
  const int strideC[rankOf] = {bS * nOut, nOut, 1};

  CudnnTensorList xDescList(sL);
  CudnnTensorList yDescList(sL);
  for (int i = 0; i < sL; i++) {
    xDescList.set(i, cudnnType, rankOf, dimsX, stridesX);
    yDescList.set(i, cudnnType, rankOf, dimsY, stridesY);
  }
  CudnnTensor stateDesc;
  stateDesc.set(cudnnType, rankOf, dimC, strideC);

  PointersManager manager(contextPtr, __func__);

  DropoutDesc dropoutDesc(nullptr);
  RnnDesc rnnDesc;
  rnnDesc.setUsingOldAPI(handle, CUDNN_LINEAR_INPUT, isBidirectional ? CUDNN_BIDIRECTIONAL : CUDNN_UNIDIRECTIONAL,
                         CUDNN_LSTM, CUDNN_RNN_ALGO_STANDARD, lstmMathPrecision(x->dataType()), nOut, kLstmNumLayers,
                         dropoutDesc);
  if (cellClip > 0) {
#if CUDNN_VERSION >= CUDNN_CLIPPING_API_VER
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnRNNSetClip), cudnnRNNSetClip(handle, rnnDesc, CUDNN_RNN_CLIP_MINMAX,
                                                                        CUDNN_PROPAGATE_NAN, -cellClip, cellClip));
#else
    THROW_EXCEPTION("cuDNN lstmLayer: cell clipping needs cuDNN 7.2.1+");
#endif
  }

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
      cudnnGetRNNWorkspaceSize(handle, rnnDesc, sL, xDescList.getDescriptors(), &workSpaceSizeInBytes));
  void *workSpace = manager.allocateDevMem(workSpaceSizeInBytes);

  NDArray::prepareSpecialUse({h, hL, cL}, {x, Wx, Wr, b, hI, cI});

  NDArray WxT = lstmTransposedC(Wx);
  NDArray WrT = lstmTransposedC(Wr);
  placeLstmWeights(
      [&](int pseudoLayer, int linLayer, const void *matrix, LongType matrixElements, const void *bias,
          LongType biasElements) {
        copyRnnLinLayerLegacy(handle, rnnDesc, pseudoLayer, xDescList.get(0), wDesc, weightsSpace, linLayer, matrix,
                              matrixElements, bias, biasElements, dataTypeSize, stream);
      },
      WxT, WrT, b, numDirections, nIn, nOut, dataTypeSize);

  // the old API is sequence-major only: dataFormat 1 [bS, sL, nIn] runs on a permuted copy, and y always needs a
  // [sL, bS, numDirections*nOut] buffer (cuDNN requires y even when the op does not return h)
  NDArray xSeqMajor;
  NDArray *argX = x;
  if (dataFormat == 1) {
    std::vector<LongType> dims = {1, 0, 2};
    auto *pPtr = x->permute(dims, false, false);
    auto *dPtr = pPtr->dup('c');
    xSeqMajor = std::move(*dPtr);
    delete dPtr;
    delete pPtr;
    argX = &xSeqMajor;
  }
  NDArray ySeqMajor;
  NDArray *argY = h;
  if (h == nullptr || dataFormat == 1) {
    std::vector<LongType> yShape = {sL, bS, static_cast<LongType>(numDirections) * nOut};
    ySeqMajor = NDArray('c', yShape, x->dataType(), contextPtr);
    argY = &ySeqMajor;
  }

  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnRNNForwardInference),
      cudnnRNNForwardInference(handle, rnnDesc, sL, xDescList.getDescriptors(), argX->specialBuffer(), stateDesc,
                               hI ? hI->specialBuffer() : nullptr, stateDesc, cI ? cI->specialBuffer() : nullptr,
                               wDesc, weightsSpace, yDescList.getDescriptors(), argY->specialBuffer(), stateDesc,
                               hL ? hL->specialBuffer() : nullptr, stateDesc, cL ? cL->specialBuffer() : nullptr,
                               workSpace, workSpaceSizeInBytes));

  if (h != nullptr && argY != h) {
    std::vector<LongType> dims = {1, 0, 2};
    NDArray *batchMajor = argY->permute(dims, false, false);
    h->assign(batchMajor);
    delete batchMajor;
  }

  NDArray::registerSpecialUse({h, hL, cL}, {x, Wx, Wr, b, hI, cI, &WxT, &WrT});
}
#endif  // CUDNN_VERSION < 9000

#if CUDNN_VERSION >= CUDNN_NEW_RNN_API_VER
// New RNN API (cuDNN 8.0.1+). dataFormat 0 = [sL, bS, n] (SEQ_MAJOR), 1 = [bS, sL, n] (BATCH_MAJOR).
static void cudnn_lstm_v8(LaunchContext *contextPtr, int dataFormat, NDArray *x, NDArray *seqLen, NDArray *Wx,
                          NDArray *Wr, NDArray *b, NDArray *hI, NDArray *cI, NDArray *h, NDArray *hL, NDArray *cL,
                          int sL, int bS, int nIn, int nOut, double cellClip, bool isBidirectional) {
  sd_debug("cudnn lstmLayer api %s \n", "v8");

  cudnnHandle_t handle = *(reinterpret_cast<cudnnHandle_t *>(contextPtr->getCuDnnHandle()));
  auto stream = cudnnCaptureAwareStream(contextPtr->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(handle, stream));

  const auto cudnnType = cudnnDataType(x->dataType());
  const LongType dataTypeSize = x->sizeOfT();
  const int numDirections = isBidirectional ? 2 : 1;

  // Sequence lengths: cudnnRNNForward reads a dense INT32 device copy, cudnnSetRNNDataDescriptor a host copy.
  NDArray seqLenInt;
  NDArray *devSeqLengths = nullptr;
  std::vector<int> hostSeqLengths;
  if (seqLen != nullptr) {
    if (seqLen->dataType() == INT32 && cudnnIsDenseC(seqLen)) {
      devSeqLengths = seqLen;
    } else {
      NDArray *converted = seqLen->dataType() == INT32 ? seqLen->dup('c') : seqLen->cast(INT32);
      if (!cudnnIsDenseC(converted)) {
        NDArray *dense = converted->dup('c');
        delete converted;
        converted = dense;
      }
      seqLenInt = std::move(*converted);
      delete converted;
      devSeqLengths = &seqLenInt;
    }
    // Genuine host read: cudnnSetRNNDataDescriptor takes the per-sample lengths as a host array.
    const int *lengths = bufferInHost<int>(*devSeqLengths);
    hostSeqLengths.assign(lengths, lengths + bS);
  } else {
    // every sample runs the full sequence: the host lengths are built here, so nothing is read back
    hostSeqLengths.assign(static_cast<size_t>(bS), sL);
    std::vector<LongType> seqShape{static_cast<LongType>(bS)};
    seqLenInt = NDArray('c', seqShape, INT32, contextPtr);
    seqLenInt.assign(sL);
    devSeqLengths = &seqLenInt;
  }

  PointersManager manager(contextPtr, __func__);

  constexpr int rankOf = 3;
  const int dimC[rankOf] = {kLstmNumLayers * numDirections, bS, nOut};
  const int strideC[rankOf] = {bS * nOut, nOut, 1};
  CudnnTensor hDesc, cDesc;
  hDesc.set(cudnnType, rankOf, dimC, strideC);
  cDesc.set(cudnnType, rankOf, dimC, strideC);

  DropoutDesc dropoutDesc(nullptr);
  RnnDesc rnnDesc;
  rnnDesc.set(CUDNN_RNN_ALGO_STANDARD, CUDNN_LSTM, CUDNN_RNN_DOUBLE_BIAS,
              isBidirectional ? CUDNN_BIDIRECTIONAL : CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT, cudnnType,
              lstmMathPrecision(x->dataType()), CUDNN_FMA_MATH, nIn, nOut, nOut, kLstmNumLayers, dropoutDesc,
              CUDNN_RNN_PADDED_IO_ENABLED);
  if (cellClip > 0) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnRNNSetClip_v8),
                            cudnnRNNSetClip_v8(rnnDesc, CUDNN_RNN_CLIP_MINMAX, CUDNN_PROPAGATE_NAN, -cellClip,
                                               cellClip));
  }

  RnnDataDesc xDataDesc, yDataDesc;
  float paddingFill = 0.0f;
  const cudnnRNNDataLayout_t layout =
      dataFormat == 0 ? CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED : CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED;
  xDataDesc.set(cudnnType, layout, sL, bS, nIn, hostSeqLengths.data(), reinterpret_cast<void *>(&paddingFill));
  yDataDesc.set(cudnnType, layout, sL, bS, nOut * numDirections, hostSeqLengths.data(),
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

  // cuDNN requires y even when the op does not return h
  void *yData = h != nullptr ? h->specialBuffer()
                             : manager.allocateDevMem(static_cast<size_t>(sL) * bS * numDirections * nOut *
                                                      static_cast<size_t>(dataTypeSize));

  NDArray::prepareSpecialUse({h, hL, cL}, {x, Wx, Wr, b, hI, cI, devSeqLengths});

  NDArray WxT = lstmTransposedC(Wx);
  NDArray WrT = lstmTransposedC(Wr);
  placeLstmWeights(
      [&](int pseudoLayer, int linLayer, const void *matrix, LongType matrixElements, const void *bias,
          LongType biasElements) {
        copyRnnLinLayerV8(handle, rnnDesc, pseudoLayer, weightsSize, weightsSpace, linLayer, matrix, matrixElements,
                          bias, biasElements, dataTypeSize, stream);
      },
      WxT, WrT, b, numDirections, nIn, nOut, dataTypeSize);

  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnRNNForward),
      cudnnRNNForward(handle, rnnDesc, CUDNN_FWD_MODE_INFERENCE,
                      reinterpret_cast<const int32_t *>(devSeqLengths->specialBuffer()), xDataDesc, x->specialBuffer(),
                      yDataDesc, yData, hDesc, hI ? hI->specialBuffer() : nullptr,
                      hL ? hL->specialBuffer() : nullptr, cDesc, cI ? cI->specialBuffer() : nullptr,
                      cL ? cL->specialBuffer() : nullptr, weightsSize, weightsSpace, workSpaceSizeInBytes, workSpace,
                      0, nullptr));

  // native zeroes hL/cL of zero-length samples (y padding is already cuDNN's zero fill); the rows are contiguous
  // nOut-element runs of the dense [numDirections, bS, nOut] states
  if (seqLen != nullptr && (hL != nullptr || cL != nullptr)) {
    const size_t rowBytes = static_cast<size_t>(nOut) * static_cast<size_t>(dataTypeSize);
    for (int e = 0; e < bS; ++e) {
      if (hostSeqLengths[e] != 0) continue;
      for (int d = 0; d < numDirections; ++d) {
        const size_t offset = (static_cast<size_t>(d) * bS + e) * rowBytes;
        if (hL != nullptr)
          lstmRequireCuda(sd::memory::CudaMemoryPool::memsetAsync(
                              reinterpret_cast<uint8_t *>(hL->specialBuffer()) + offset, 0, rowBytes, stream),
                          "zero-length hL row clear");
        if (cL != nullptr)
          lstmRequireCuda(sd::memory::CudaMemoryPool::memsetAsync(
                              reinterpret_cast<uint8_t *>(cL->specialBuffer()) + offset, 0, rowBytes, stream),
                          "zero-length cL row clear");
      }
    }
  }

  NDArray::registerSpecialUse({h, hL, cL}, {x, Wx, Wr, b, hI, cI, devSeqLengths, &WxT, &WrT});
}
#endif  // CUDNN_VERSION >= CUDNN_NEW_RNN_API_VER

// Op macros below open SD_NS themselves (platform_boilerplate.h) — the
// file-level wrap must end before them or SD_NS nests inside itself.
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

//////////////////////////////////////////////////////////////////////////
// The CHECK below guarantees every precondition used here (argument counts, shapes, dtypes, dense buffers,
// dataFormat 0/1, directionMode 0/3, sequence lengths and batch-major data only on the v8 API).
PLATFORM_IMPL(lstmLayer, ENGINE_CUDA) {
  const auto dataFormat = INT_ARG(0);     // 0 = [sL, bS, nIn], 1 = [bS, sL, nIn]
  const auto directionMode = INT_ARG(1);  // 0 = fwd, 3 = bidirectional concat

  const auto hasBiases = B_ARG(0);
  const auto hasSeqLenArray = B_ARG(1);
  const auto hasInitH = B_ARG(2);
  const auto hasInitC = B_ARG(3);
  const auto retFullSeq = B_ARG(5);
  const auto retLastH = B_ARG(6);
  const auto retLastC = B_ARG(7);

  const double cellClip = T_ARG(0);  // 0 = no clipping

  auto x = INPUT_VARIABLE(0);
  auto Wx = INPUT_VARIABLE(1);
  auto Wr = INPUT_VARIABLE(2);

  int count = 3;
  auto b = hasBiases ? INPUT_VARIABLE(count++) : nullptr;
  auto seqLen = hasSeqLenArray ? INPUT_VARIABLE(count++) : nullptr;
  auto hI = hasInitH ? INPUT_VARIABLE(count++) : nullptr;
  auto cI = hasInitC ? INPUT_VARIABLE(count++) : nullptr;

  count = 0;
  auto h = retFullSeq ? OUTPUT_VARIABLE(count++) : nullptr;
  auto hL = retLastH ? OUTPUT_VARIABLE(count++) : nullptr;
  auto cL = retLastC ? OUTPUT_VARIABLE(count++) : nullptr;

  const int sL = static_cast<int>(x->sizeAt(dataFormat));
  const int bS = static_cast<int>(dataFormat == 1 ? x->sizeAt(0) : x->sizeAt(1));
  const int nIn = static_cast<int>(x->sizeAt(2));
  const int nOut = static_cast<int>(Wx->sizeAt(-1) / 4);
  const bool isBidirectional = directionMode == 3;

  auto contextPtr = block.launchContext();

#if CUDNN_VERSION < CUDNN_NEW_RNN_API_VER
  cudnn_lstm_old(contextPtr, dataFormat, x, Wx, Wr, b, hI, cI, h, hL, cL, sL, bS, nIn, nOut, cellClip,
                 isBidirectional);
#elif CUDNN_VERSION < 9000
  if (cudnnGetVersion() >= CUDNN_NEW_RNN_API_VER) {
    cudnn_lstm_v8(contextPtr, dataFormat, x, seqLen, Wx, Wr, b, hI, cI, h, hL, cL, sL, bS, nIn, nOut, cellClip,
                  isBidirectional);
  } else {
    cudnn_lstm_old(contextPtr, dataFormat, x, Wx, Wr, b, hI, cI, h, hL, cL, sL, bS, nIn, nOut, cellClip,
                   isBidirectional);
  }
#else
  // cuDNN 9.0+ — old RNN API removed, always use v8
  cudnn_lstm_v8(contextPtr, dataFormat, x, seqLen, Wx, Wr, b, hI, cI, h, hL, cL, sL, bS, nIn, nOut, cellClip,
                isBidirectional);
#endif

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// Admits only what the IMPL computes exactly like the native lstmLayer:
//   * the argument counts native reads (5 iArgs, 8 bArgs, 1 tArg) and the inputs the bArgs announce, in native
//     order x, Wx, Wr, [b], [seqLen], [hI], [cI]; at least one output requested;
//   * gate activation sigmoid (2), cell and output activations tanh (0) (the only cell cuDNN computes), no
//     peepholes, cellClip >= 0 (clipping needs cudnnRNNSetClip_v8, or cuDNN 7.2.1+ on the old API);
//   * dataFormat 0 or 1, directionMode 0 (forward) or 3 (bidirectional concat); batch-major data and sequence
//     lengths only on the cuDNN 8.0.1+ RNN API (the old API has neither);
//   * the native shape contract for every array, Wx's last axis exactly 4*nOut, seqLen an integer [bS] vector;
//   * one dtype for x, weights, biases, states and outputs, in {HALF, FLOAT32, DOUBLE};
//   * x, h, hI, cI, hL, cL dense row-major (cudnnSetRNNDataDescriptor and the hx/cx/hy/cy descriptors are packed)
//     and b dense (addressed by gate offsets); Wx/Wr are transposed into fresh c-order copies, so any layout works;
//   * every dimension within int (cuDNN descriptors are int).
PLATFORM_CHECK(lstmLayer, ENGINE_CUDA) {
  Requirements req("CUDNN LSTMLAYER OP");
  if (!req.expectTrue(makeInfoVariable(block.numI() >= 5 && block.numB() >= 8 && block.numT() >= 1,
                                       "ARGUMENT_COUNTS"),
                      "lstmLayer needs 5 iArgs, 8 bArgs and 1 tArg"))
    return false;

  const auto dataFormat = INT_ARG(0);
  const auto directionMode = INT_ARG(1);
  // activation ids: 0=tanh, 1=relu, 2=sigmoid, 3=affine, 4=leaky relu, 5=thresholded relu, 6=scaled tanh,
  // 7=hard sigmoid, 8=ELU, 9=softsign, 10=softplus
  const auto gateAct = INT_ARG(2);
  const auto cellAct = INT_ARG(3);
  const auto outAct = INT_ARG(4);

  const bool hasBiases = B_ARG(0);
  const bool hasSeqLenArray = B_ARG(1);
  const bool hasInitH = B_ARG(2);
  const bool hasInitC = B_ARG(3);
  const bool hasPH = B_ARG(4);
  const bool retFullSeq = B_ARG(5);
  const bool retLastH = B_ARG(6);
  const bool retLastC = B_ARG(7);

  const double cellClip = T_ARG(0);

  const size_t inputsNeeded = 3 + (hasBiases ? 1 : 0) + (hasSeqLenArray ? 1 : 0) + (hasInitH ? 1 : 0) +
                              (hasInitC ? 1 : 0);

  if (!(req.expectEq(makeInfoVariable(gateAct, "gate activation"), makeInfoVariable(2, "sigmoid")) &&
        req.expectEq(makeInfoVariable(cellAct, "cell activation"), makeInfoVariable(0, "tanh")) &&
        req.expectEq(makeInfoVariable(outAct, "output activation"), makeInfoVariable(0, "tanh")) &&
        req.expectFalse(makeInfoVariable(hasPH, HAVE_PEEPHOLE), EXPECTED_NOT_SUPPORTED) &&
        req.expectIn(makeInfoVariable(directionMode, "directionMode"), {0, 3}) &&
        req.expectIn(makeInfoVariable(dataFormat, "data Format"), {0, 1}) &&
        req.expectTrue(makeInfoVariable(retFullSeq || retLastH || retLastC, "OUTPUT_REQUESTED")) &&
        req.expectTrue(makeInfoVariable(cellClip >= 0, MSG_CELL_CLIPPING)) &&
        req.expectTrue(makeInfoVariable(cellClip == 0 || lstmUsesV8Api() || lstmOldApiCanClip(), MSG_CELL_CLIPPING),
                       "cell clipping needs cudnnRNNSetClip_v8 or cuDNN 7.2.1+") &&
        req.expectTrue(makeInfoVariable(!hasSeqLenArray || lstmUsesV8Api(), HAVE_SEQLENARR),
                       "sequence lengths need the cuDNN 8.0.1+ RNN API") &&
        req.expectTrue(makeInfoVariable(dataFormat == 0 || lstmUsesV8Api(), "BATCH_MAJOR_NEEDS_CUDNN_V8_RNN_API")) &&
        req.expectTrue(makeInfoVariable(block.width() >= inputsNeeded, "INPUT_COUNT"))))
    return false;

  auto x = INPUT_VARIABLE(0);
  auto Wx = INPUT_VARIABLE(1);
  auto Wr = INPUT_VARIABLE(2);
  int count = 3;
  auto b = hasBiases ? INPUT_VARIABLE(count++) : nullptr;
  auto seqLen = hasSeqLenArray ? INPUT_VARIABLE(count++) : nullptr;
  auto hI = hasInitH ? INPUT_VARIABLE(count++) : nullptr;
  auto cI = hasInitC ? INPUT_VARIABLE(count++) : nullptr;
  count = 0;
  auto h = retFullSeq ? OUTPUT_VARIABLE(count++) : nullptr;
  auto hL = retLastH ? OUTPUT_VARIABLE(count++) : nullptr;
  auto cL = retLastC ? OUTPUT_VARIABLE(count++) : nullptr;

  if (!(req.expectFalse(makeInfoVariable(x->isEmpty(), IS_EMPTY_MSG_INPUT0), EXPECTED_FALSE) &&
        req.expectEq(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT0), 3) &&
        req.expectTrue(makeInfoVariable(Wx->rankOf() >= 1, RANK_MSG_INPUT1))))
    return false;

  const bool isBidirectional = directionMode == 3;
  const LongType numDirections = isBidirectional ? 2 : 1;
  const LongType sL = x->sizeAt(dataFormat);
  const LongType bS = dataFormat == 1 ? x->sizeAt(0) : x->sizeAt(1);
  const LongType nIn = x->sizeAt(2);
  const LongType nOut = Wx->sizeAt(-1) / 4;
  const LongType intMax = static_cast<LongType>(std::numeric_limits<int>::max());

  std::vector<LongType> wxShape, wrShape, bShape, stateShape, hShape;
  if (isBidirectional) {
    wxShape = {2, nIn, 4 * nOut};
    wrShape = {2, nOut, 4 * nOut};
    bShape = {2, 4 * nOut};
    stateShape = {2, bS, nOut};
  } else {
    wxShape = {nIn, 4 * nOut};
    wrShape = {nOut, 4 * nOut};
    bShape = {4 * nOut};
    stateShape = {bS, nOut};
  }
  if (dataFormat == 0)
    hShape = {sL, bS, numDirections * nOut};
  else
    hShape = {bS, sL, numDirections * nOut};
  const std::vector<LongType> seqLenShape = {bS};

  const DataType xType = x->dataType();
  auto sameType = [xType](NDArray *a) { return a == nullptr || a->dataType() == xType; };
  auto shapeIs = [](NDArray *a, const std::vector<LongType> &shape) { return a == nullptr || a->isSameShape(shape); };

  req.expectIn(makeInfoVariable(xType, TYPE_MSG_INPUT0), {HALF, FLOAT32, DOUBLE}) &&
      req.expectTrue(makeInfoVariable(sameType(Wx) && sameType(Wr), TYPE_MSG_INPUT_ "#weights"),
                     "weights must share the input type") &&
      req.expectTrue(makeInfoVariable(sameType(b) && sameType(hI) && sameType(cI), TYPE_MSG_INPUT_ "#b/hI/cI"),
                     "biases and initial states must share the input type") &&
      req.expectTrue(makeInfoVariable(sameType(h) && sameType(hL) && sameType(cL), TYPE_MSG_OUTPUT_ "#h/hL/cL"),
                     "outputs must share the input type") &&
      req.expectTrue(makeInfoVariable(seqLen == nullptr || DataTypeUtils::isZ(seqLen->dataType()),
                                      TYPE_MSG_INPUT_ "#seqLen"),
                     "sequence lengths must be integers") &&
      req.expectTrue(makeInfoVariable(nOut >= 1 && Wx->sizeAt(-1) == 4 * nOut, "WX_LAST_AXIS_IS_4_NOUT")) &&
      req.expectTrue(makeInfoVariable(Wx->isSameShape(wxShape), SHAPE_MSG_INPUT1)) &&
      req.expectTrue(makeInfoVariable(Wr->isSameShape(wrShape), SHAPE_MSG_INPUT2)) &&
      req.expectTrue(makeInfoVariable(shapeIs(b, bShape), SHAPE_MSG_INPUT_ "#b")) &&
      req.expectTrue(makeInfoVariable(shapeIs(seqLen, seqLenShape), SHAPE_MSG_INPUT_ "#seqLen")) &&
      req.expectTrue(makeInfoVariable(shapeIs(hI, stateShape), SHAPE_MSG_INPUT_ "#hI")) &&
      req.expectTrue(makeInfoVariable(shapeIs(cI, stateShape), SHAPE_MSG_INPUT_ "#cI")) &&
      req.expectTrue(makeInfoVariable(shapeIs(h, hShape), SHAPE_MSG_OUTPUT_ "#h")) &&
      req.expectTrue(makeInfoVariable(shapeIs(hL, stateShape), SHAPE_MSG_OUTPUT_ "#hL")) &&
      req.expectTrue(makeInfoVariable(shapeIs(cL, stateShape), SHAPE_MSG_OUTPUT_ "#cL")) &&
      req.expectTrue(makeInfoVariable(sL <= intMax && bS <= intMax && nIn <= intMax && 4 * nOut <= intMax &&
                                          bS * nIn <= intMax && numDirections * bS * nOut <= intMax,
                                      "DIMS_FIT_INT")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(x), "DENSE_C_INPUT0")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(b), "DENSE_C_BIAS")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(hI), "DENSE_C_HI")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(cI), "DENSE_C_CI")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(h), "DENSE_C_OUTPUT_H")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(hL), "DENSE_C_OUTPUT_HL")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(cL), "DENSE_C_OUTPUT_CL"));

  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
