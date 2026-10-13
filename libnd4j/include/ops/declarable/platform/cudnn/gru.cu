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
// cuDNN platform helper for the gru op.
//
// Native reference: ops/declarable/helpers/impl/gru.cpp (gruCell / gruTimeLoop), gate order r, u, c. With
// linearBeforeReset = true (B_ARG(0), also the default when no B arg is given) native computes
//   r = sigmoid(x Wx_r + hI Wh_r + b_r)
//   u = sigmoid(x Wx_u + hI Wh_u + b_u)
//   c = tanh(x Wx_c + b_c + r * (hI Wh_c + bRc))      bRc = optional input 5, zero when absent
//   h = (1 - u) * c + u * hI
// cuDNN CUDNN_GRU with CUDNN_RNN_DOUBLE_BIAS computes
//   r = sigmoid(W_r x + bW_r + R_r h + bR_r)
//   i = sigmoid(W_i x + bW_i + R_i h + bR_i)
//   h' = tanh(W_h x + bW_h + r * (R_h h + bR_h))
//   h = (1 - i) * h' + i * h
// so linear layers 0/1/2 are W_r/W_i/W_h = Wx^T gate blocks with bW = b gate blocks, linear layers 3/4/5 are
// R_r/R_i/R_h = Wh^T gate blocks with bR_r = bR_i = 0 and bR_h = bRc (0 when bRc is absent).
// cuDNN has no reset-before-linear GRU (native linearBeforeReset = false: c = tanh(x Wx_c + b_c + (r * hI) Wh_c +
// bRc)), so the CHECK rejects linearBeforeReset = false and native runs it.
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

// the gru op is a single-layer, unidirectional cell with 3 gates
constexpr int kGruNumLayers = 1;
constexpr int kGruGates = 3;

// Wx [nIn, 3*nOut] -> [3*nOut, nIn] and Wh [nOut, 3*nOut] -> [3*nOut, nOut], dense c-order: gate g of cuDNN's
// W/R matrix is then the contiguous row block [g*nOut, (g+1)*nOut)
static NDArray gruTransposedC(NDArray *weights) {
  auto *tPtr = weights->transpose();
  auto *dPtr = tPtr->dup('c');
  NDArray result = std::move(*dPtr);
  delete dPtr;
  delete tPtr;
  return result;
}

// HALF data runs with FLOAT math precision (cuDNN pseudo-half configuration)
static cudnnDataType_t gruMathPrecision(DataType dataType) {
  return dataType == HALF ? CUDNN_DATA_FLOAT : cudnnDataType(dataType);
}

#if CUDNN_VERSION < 9000
// Old RNN API (cuDNN < 9.0) — removed APIs in cuDNN 9.0
static void cudnn_gru_old(LaunchContext *contextPtr, NDArray *x, NDArray *Wx, NDArray *Wh, NDArray *b, NDArray *bRc,
                          NDArray *hI, NDArray *h, int time, int bS, int nIn, int nOut) {
  sd_debug("cudnn gru api %s \n", "v6");

  cudnnHandle_t handle = *(reinterpret_cast<cudnnHandle_t *>(contextPtr->getCuDnnHandle()));
  auto stream = cudnnCaptureAwareStream(contextPtr->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(handle, stream));

  const auto cudnnType = cudnnDataType(x->dataType());
  const LongType dataTypeSize = x->sizeOfT();

  constexpr int rankOf = 3;
  const int dimsX[rankOf] = {bS, nIn, 1};
  const int stridesX[rankOf] = {nIn, 1, 1};
  const int dimsY[rankOf] = {bS, nOut, 1};
  const int stridesY[rankOf] = {nOut, 1, 1};
  const int dimH[rankOf] = {kGruNumLayers, bS, nOut};
  const int strideH[rankOf] = {bS * nOut, nOut, 1};

  CudnnTensorList xDescList(time);
  CudnnTensorList yDescList(time);
  for (int i = 0; i < time; i++) {
    xDescList.set(i, cudnnType, rankOf, dimsX, stridesX);
    yDescList.set(i, cudnnType, rankOf, dimsY, stridesY);
  }
  CudnnTensor hDesc;
  hDesc.set(cudnnType, rankOf, dimH, strideH);

  PointersManager manager(contextPtr, __func__);

  DropoutDesc dropoutDesc(nullptr);
  RnnDesc rnnDesc;
  rnnDesc.setUsingOldAPI(handle, CUDNN_LINEAR_INPUT, CUDNN_UNIDIRECTIONAL, CUDNN_GRU, CUDNN_RNN_ALGO_STANDARD,
                         gruMathPrecision(x->dataType()), nOut, kGruNumLayers, dropoutDesc);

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
      cudnnGetRNNWorkspaceSize(handle, rnnDesc, time, xDescList.getDescriptors(), &workSpaceSizeInBytes));
  void *workSpace = manager.allocateDevMem(workSpaceSizeInBytes);

  NDArray::prepareSpecialUse({h}, {x, Wx, Wh, b, bRc, hI});

  NDArray WxT = gruTransposedC(Wx);
  NDArray WhT = gruTransposedC(Wh);
  const auto *wxData = reinterpret_cast<const uint8_t *>(WxT.specialBuffer());
  const auto *whData = reinterpret_cast<const uint8_t *>(WhT.specialBuffer());
  const auto *bData = reinterpret_cast<const uint8_t *>(b->specialBuffer());
  const void *bRcData = bRc != nullptr ? bRc->specialBuffer() : nullptr;
  const LongType wBlock = static_cast<LongType>(nOut) * nIn;
  const LongType rBlock = static_cast<LongType>(nOut) * nOut;
  for (int g = 0; g < kGruGates; ++g) {
    // linear layer g: W gate block with bias bW = b[g*nOut : (g+1)*nOut]
    copyRnnLinLayerLegacy(handle, rnnDesc, 0, xDescList.get(0), wDesc, weightsSpace, g,
                          wxData + g * wBlock * dataTypeSize, wBlock, bData + g * nOut * dataTypeSize, nOut,
                          dataTypeSize, stream);
    // linear layer 3 + g: R gate block; bR_r = bR_i = 0, bR_h = bRc (null writes zeros)
    copyRnnLinLayerLegacy(handle, rnnDesc, 0, xDescList.get(0), wDesc, weightsSpace, kGruGates + g,
                          whData + g * rBlock * dataTypeSize, rBlock, g == kGruGates - 1 ? bRcData : nullptr, nOut,
                          dataTypeSize, stream);
  }

  // hy is not requested (nullptr): the gru op only outputs the full sequence
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnRNNForwardInference),
      cudnnRNNForwardInference(handle, rnnDesc, time, xDescList.getDescriptors(), x->specialBuffer(), hDesc,
                               hI->specialBuffer(), nullptr, nullptr, wDesc, weightsSpace,
                               yDescList.getDescriptors(), h->specialBuffer(), hDesc, nullptr, nullptr, nullptr,
                               workSpace, workSpaceSizeInBytes));

  NDArray::registerSpecialUse({h}, {x, Wx, Wh, b, bRc, hI, &WxT, &WhT});
}
#endif  // CUDNN_VERSION < 9000

#if CUDNN_VERSION >= CUDNN_NEW_RNN_API_VER
// New RNN API (cuDNN 8.0.1+), sequence-major [time, bS, n] data
static void cudnn_gru_v8(LaunchContext *contextPtr, NDArray *x, NDArray *Wx, NDArray *Wh, NDArray *b, NDArray *bRc,
                         NDArray *hI, NDArray *h, int time, int bS, int nIn, int nOut) {
  sd_debug("cudnn gru api %s \n", "v8");

  cudnnHandle_t handle = *(reinterpret_cast<cudnnHandle_t *>(contextPtr->getCuDnnHandle()));
  auto stream = cudnnCaptureAwareStream(contextPtr->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(handle, stream));

  const auto cudnnType = cudnnDataType(x->dataType());
  const LongType dataTypeSize = x->sizeOfT();

  // Every sample runs the full sequence (the gru op has no sequence lengths). The host lengths the data descriptor
  // needs are built here; the device copy is what cudnnRNNForward consumes asynchronously (no host sync).
  std::vector<int> hostSeqLengths(static_cast<size_t>(bS), time);
  std::vector<LongType> seqShape{static_cast<LongType>(bS)};
  NDArray devSeqLengths('c', seqShape, INT32, contextPtr);
  devSeqLengths.assign(time);

  PointersManager manager(contextPtr, __func__);

  constexpr int rankOf = 3;
  const int dimH[rankOf] = {kGruNumLayers, bS, nOut};
  const int strideH[rankOf] = {bS * nOut, nOut, 1};
  CudnnTensor hDesc;
  hDesc.set(cudnnType, rankOf, dimH, strideH);

  DropoutDesc dropoutDesc(nullptr);
  RnnDesc rnnDesc;
  rnnDesc.set(CUDNN_RNN_ALGO_STANDARD, CUDNN_GRU, CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
              cudnnType, gruMathPrecision(x->dataType()), CUDNN_FMA_MATH, nIn, nOut, nOut, kGruNumLayers,
              dropoutDesc, CUDNN_RNN_PADDED_IO_ENABLED);

  RnnDataDesc xDataDesc, yDataDesc;
  float paddingFill = 0.0f;
  const cudnnRNNDataLayout_t layout = CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED;
  xDataDesc.set(cudnnType, layout, time, bS, nIn, hostSeqLengths.data(), reinterpret_cast<void *>(&paddingFill));
  yDataDesc.set(cudnnType, layout, time, bS, nOut, hostSeqLengths.data(), reinterpret_cast<void *>(&paddingFill));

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

  NDArray::prepareSpecialUse({h}, {x, Wx, Wh, b, bRc, hI, &devSeqLengths});

  NDArray WxT = gruTransposedC(Wx);
  NDArray WhT = gruTransposedC(Wh);
  const auto *wxData = reinterpret_cast<const uint8_t *>(WxT.specialBuffer());
  const auto *whData = reinterpret_cast<const uint8_t *>(WhT.specialBuffer());
  const auto *bData = reinterpret_cast<const uint8_t *>(b->specialBuffer());
  const void *bRcData = bRc != nullptr ? bRc->specialBuffer() : nullptr;
  const LongType wBlock = static_cast<LongType>(nOut) * nIn;
  const LongType rBlock = static_cast<LongType>(nOut) * nOut;
  for (int g = 0; g < kGruGates; ++g) {
    // linear layer g: W gate block with bias bW = b[g*nOut : (g+1)*nOut]
    copyRnnLinLayerV8(handle, rnnDesc, 0, weightsSize, weightsSpace, g, wxData + g * wBlock * dataTypeSize, wBlock,
                      bData + g * nOut * dataTypeSize, nOut, dataTypeSize, stream);
    // linear layer 3 + g: R gate block; bR_r = bR_i = 0, bR_h = bRc (null writes zeros)
    copyRnnLinLayerV8(handle, rnnDesc, 0, weightsSize, weightsSpace, kGruGates + g, whData + g * rBlock * dataTypeSize,
                      rBlock, g == kGruGates - 1 ? bRcData : nullptr, nOut, dataTypeSize, stream);
  }

  // hy is not requested (nullptr): the gru op only outputs the full sequence
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnRNNForward),
      cudnnRNNForward(handle, rnnDesc, CUDNN_FWD_MODE_INFERENCE,
                      reinterpret_cast<const int32_t *>(devSeqLengths.specialBuffer()), xDataDesc, x->specialBuffer(),
                      yDataDesc, h->specialBuffer(), hDesc, hI->specialBuffer(), nullptr, nullptr, nullptr, nullptr,
                      weightsSize, weightsSpace, workSpaceSizeInBytes, workSpace, 0, nullptr));

  NDArray::registerSpecialUse({h}, {x, Wx, Wh, b, bRc, hI, &devSeqLengths, &WxT, &WhT});
}
#endif  // CUDNN_VERSION >= CUDNN_NEW_RNN_API_VER

// Op macros below open SD_NS themselves (platform_boilerplate.h) — the
// file-level wrap must end before them or SD_NS nests inside itself.
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(gru, ENGINE_CUDA) {
  auto x = INPUT_VARIABLE(0);   // input [time, bS, nIn]
  auto hI = INPUT_VARIABLE(1);  // initial cell output (at time step = 0) [bS, nOut]
  auto Wx = INPUT_VARIABLE(2);  // input-to-hidden weights, [nIn, 3*nOut]
  auto Wh = INPUT_VARIABLE(3);  // hidden-to-hidden weights, [nOut, 3*nOut]
  auto b = INPUT_VARIABLE(4);   // biases, [3*nOut]
  auto bRc = block.width() > 5 ? INPUT_VARIABLE(5) : nullptr;  // optional recurrent cell bias, [nOut]

  auto h = OUTPUT_VARIABLE(0);  // cell outputs [time, bS, nOut]

  const int time = static_cast<int>(x->sizeAt(0));
  const int bS = static_cast<int>(x->sizeAt(1));
  const int nIn = static_cast<int>(x->sizeAt(2));
  const int nOut = static_cast<int>(hI->sizeAt(1));

  auto contextPtr = block.launchContext();

#if CUDNN_VERSION < CUDNN_NEW_RNN_API_VER
  cudnn_gru_old(contextPtr, x, Wx, Wh, b, bRc, hI, h, time, bS, nIn, nOut);
#elif CUDNN_VERSION < 9000
  if (cudnnGetVersion() >= CUDNN_NEW_RNN_API_VER) {
    cudnn_gru_v8(contextPtr, x, Wx, Wh, b, bRc, hI, h, time, bS, nIn, nOut);
  } else {
    cudnn_gru_old(contextPtr, x, Wx, Wh, b, bRc, hI, h, time, bS, nIn, nOut);
  }
#else
  // cuDNN 9.0+ — old RNN API removed, always use v8
  cudnn_gru_v8(contextPtr, x, Wx, Wh, b, bRc, hI, h, time, bS, nIn, nOut);
#endif

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// Admits only what the IMPL computes exactly like native gruTimeLoop:
//   * 5 inputs, or 6 with the recurrent cell bias bRc;
//   * linearBeforeReset true (no B arg, or B_ARG(0) true): cuDNN CUDNN_GRU is linear-before-reset only, so
//     reset-before-linear (B_ARG(0) false) is rejected and runs natively;
//   * the native shape contract (hI [bS, nOut], Wx [nIn, 3nOut], Wh [nOut, 3nOut], b [3nOut], bRc [nOut],
//     h [time, bS, nOut]);
//   * one dtype for every array, in {HALF, FLOAT32, DOUBLE};
//   * x, hI, b, bRc and h dense row-major: x/h go through cudnnSetRNNDataDescriptor / per-step packed descriptors,
//     hI through the packed hx descriptor, b is addressed by gate offsets and bRc is copied whole as the layer-5
//     recurrent bias. Wx and Wh are transposed into fresh c-order copies, so any layout is accepted for them;
//   * every dimension within int (cuDNN descriptors are int).
PLATFORM_CHECK(gru, ENGINE_CUDA) {
  Requirements req("CUDNN GRU OP");
  // Admission only: configurable/native GRU semantics are not implemented by cuDNN.
  if (block.numI() != 0 || block.numT() != 0 || (block.numB() > 1 && B_ARG(1))) return false;
  if (!req.expectTrue(makeInfoVariable(block.width() == 5 || block.width() == 6, "INPUT_COUNT_IS_5_OR_6")))
    return false;
  const bool linearBeforeReset = block.numB() > 0 ? B_ARG(0) : true;
  if (!req.expectTrue(makeInfoVariable(linearBeforeReset, "LINEAR_BEFORE_RESET"),
                      "cuDNN has no reset-before-linear GRU"))
    return false;
  auto bRc = block.width() > 5 ? INPUT_VARIABLE(5) : nullptr;  // optional recurrent cell bias [nOut]

  auto x = INPUT_VARIABLE(0);   // input [time, bS, nIn]
  auto hI = INPUT_VARIABLE(1);  // initial cell output [bS, nOut]
  auto Wx = INPUT_VARIABLE(2);  // input-to-hidden weights [nIn, 3*nOut]
  auto Wh = INPUT_VARIABLE(3);  // hidden-to-hidden weights [nOut, 3*nOut]
  auto b = INPUT_VARIABLE(4);   // biases [3*nOut]
  auto h = OUTPUT_VARIABLE(0);  // output [time, bS, nOut]

  if (!(req.expectFalse(makeInfoVariable(x->isEmpty(), IS_EMPTY_MSG_INPUT0), EXPECTED_FALSE) &&
        req.expectFalse(makeInfoVariable(hI->isEmpty(), IS_EMPTY_MSG_INPUT1), EXPECTED_FALSE) &&
        req.expectEq(makeInfoVariable(x->rankOf(), RANK_MSG_INPUT0), 3) &&
        req.expectEq(makeInfoVariable(hI->rankOf(), RANK_MSG_INPUT1), 2) && h != nullptr))
    return false;

  const LongType time = x->sizeAt(0);
  const LongType bS = x->sizeAt(1);
  const LongType nIn = x->sizeAt(2);
  const LongType nOut = hI->sizeAt(1);
  const LongType intMax = static_cast<LongType>(std::numeric_limits<int>::max());

  const std::vector<LongType> hIShape = {bS, nOut};
  const std::vector<LongType> wxShape = {nIn, 3 * nOut};
  const std::vector<LongType> whShape = {nOut, 3 * nOut};
  const std::vector<LongType> bShape = {3 * nOut};
  const std::vector<LongType> bRcShape = {nOut};
  const std::vector<LongType> hShape = {time, bS, nOut};

  const DataType xType = x->dataType();

  req.expectIn(makeInfoVariable(xType, TYPE_MSG_INPUT0), {HALF, FLOAT32, DOUBLE}) &&
      req.expectEq(makeInfoVariable(hI->dataType(), TYPE_MSG_INPUT1), makeInfoVariable(xType, TYPE_MSG_INPUT0)) &&
      req.expectEq(makeInfoVariable(Wx->dataType(), TYPE_MSG_INPUT2), makeInfoVariable(xType, TYPE_MSG_INPUT0)) &&
      req.expectEq(makeInfoVariable(Wh->dataType(), TYPE_MSG_INPUT3), makeInfoVariable(xType, TYPE_MSG_INPUT0)) &&
      req.expectEq(makeInfoVariable(b->dataType(), TYPE_MSG_INPUT_ "#4"), makeInfoVariable(xType, TYPE_MSG_INPUT0)) &&
      req.expectEq(makeInfoVariable(h->dataType(), TYPE_MSG_OUTPUT0), makeInfoVariable(xType, TYPE_MSG_INPUT0)) &&
      req.expectTrue(makeInfoVariable(hI->isSameShape(hIShape), SHAPE_MSG_INPUT1)) &&
      req.expectTrue(makeInfoVariable(Wx->isSameShape(wxShape), SHAPE_MSG_INPUT2)) &&
      req.expectTrue(makeInfoVariable(Wh->isSameShape(whShape), SHAPE_MSG_INPUT3)) &&
      req.expectTrue(makeInfoVariable(b->isSameShape(bShape), SHAPE_MSG_INPUT_ "#4")) &&
      req.expectTrue(makeInfoVariable(h->isSameShape(hShape), SHAPE_MSG_OUTPUT0)) &&
      req.expectTrue(makeInfoVariable(time <= intMax && bS <= intMax && nIn <= intMax && 3 * nOut <= intMax &&
                                          bS * nIn <= intMax && bS * nOut <= intMax,
                                      "DIMS_FIT_INT")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(x), "DENSE_C_INPUT0")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(hI), "DENSE_C_INPUT1")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(b), "DENSE_C_INPUT4")) &&
      req.expectTrue(makeInfoVariable(cudnnIsDenseC(h), "DENSE_C_OUTPUT0")) &&
      (bRc == nullptr ||
       (req.expectEq(makeInfoVariable(bRc->dataType(), TYPE_MSG_INPUT_ "#5"),
                     makeInfoVariable(xType, TYPE_MSG_INPUT0)) &&
        req.expectTrue(makeInfoVariable(bRc->isSameShape(bRcShape), SHAPE_MSG_INPUT_ "#5")) &&
        req.expectTrue(makeInfoVariable(cudnnIsDenseC(bRc), "DENSE_C_INPUT5"))));

  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
