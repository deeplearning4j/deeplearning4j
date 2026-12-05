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
// zero the padded outputs; native also zeroes hL/cL of a zero-length sample, which cuDNN does not write, so
// capability() declines a zero-length sample whenever hL or cL is requested.
//

#include <array/NDArrayFactory.h>
#include <graph/dispatch/ConstantSourceInput.h>
#include <graph/dispatch/DelegationBackend.h>
#include <graph/kernelspec/DenseRecurrenceRegionMapping.h>
#include <graph/kernelspec/RecurrentActivationIds.h>
#include <helpers/DebugHelper.h>
#include <memory/cuda/CudaMemoryPool.h>

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "cudnnDenseRecurrencePrimitives.h"
#include "cudnnUtils.h"
#include "cudnnVendorPrimitive.h"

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

// cuDNN's LSTM gate order i, f, g, o is native's. kernelspec::packDenseRecurrenceWeights turns Wx [nIn, 4nOut] /
// [2, nIn, 4nOut] into [4nOut, nIn] / [2, 4nOut, nIn] (same for Wr): gate g of pseudo layer p is the contiguous
// row block starting at (p * 4 + g) * nOut rows. The DOUBLE bias holds bW in blocks 0..3 and bR = 0 in blocks 4..7
// of each pseudo layer.
static const kernelspec::DenseRecurrenceGateLayout &cudnnLstmGateLayout() {
  static const kernelspec::DenseRecurrenceGateLayout layout{{0, 1, 2, 3},
                                                            kernelspec::DenseRecurrenceMatrixOrientation::GATE_ROWS,
                                                            kernelspec::DenseRecurrenceBiasLayout::DOUBLE};
  return layout;
}

static NDArray *cudnnLstmPackedBias(NDArray *b, NDArray *Wx) {
  return kernelspec::packDenseRecurrenceBias(
      b, nullptr, Wx, kernelspec::denseRecurrenceNativeGates(kernelspec::DenseRecurrenceOpKind::LSTM_LAYER, false),
      cudnnLstmGateLayout());
}

// Places every linear layer at the location the RNN API reports for it. place(p, linLayer, matrix, matrixElements,
// bias, biasElements) is the API-specific placement call.
template <typename Place>
static void placeLstmWeights(Place &&place, NDArray *WxP, NDArray *WrP, NDArray *biasP, int numDirections, int nIn,
                             int nOut, LongType elementSize) {
  const auto *wxData = reinterpret_cast<const uint8_t *>(WxP->specialBuffer());
  const auto *wrData = reinterpret_cast<const uint8_t *>(WrP->specialBuffer());
  const auto *biasData = reinterpret_cast<const uint8_t *>(biasP->specialBuffer());
  const LongType wBlock = static_cast<LongType>(nOut) * nIn;
  const LongType rBlock = static_cast<LongType>(nOut) * nOut;
  for (int p = 0; p < numDirections; ++p) {
    for (int g = 0; g < kLstmGates; ++g) {
      const LongType gateRow = static_cast<LongType>(p) * kLstmGates + g;
      const LongType biasRow = static_cast<LongType>(p) * 2 * kLstmGates + g;
      // linear layer g: W gate block, bias bW (packed block g of pseudo layer p; zeros without biases)
      place(p, g, wxData + gateRow * wBlock * elementSize, wBlock, biasData + biasRow * nOut * elementSize,
            static_cast<LongType>(nOut));
      // linear layer 4 + g: R gate block, bias bR = 0 (packed block 4 + g)
      place(p, kLstmGates + g, wrData + gateRow * rBlock * elementSize, rBlock,
            biasData + (biasRow + kLstmGates) * nOut * elementSize, static_cast<LongType>(nOut));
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
  auto stream = vendorOpStream(contextPtr);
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
                         CUDNN_LSTM, CUDNN_RNN_ALGO_STANDARD, cudnnComputeType(x->dataType()), nOut, kLstmNumLayers,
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

  NDArray *WxP = kernelspec::packDenseRecurrenceWeights(Wx, cudnnLstmGateLayout());
  NDArray *WrP = kernelspec::packDenseRecurrenceWeights(Wr, cudnnLstmGateLayout());
  NDArray *biasP = cudnnLstmPackedBias(b, Wx);
  placeLstmWeights(
      [&](int pseudoLayer, int linLayer, const void *matrix, LongType matrixElements, const void *bias,
          LongType biasElements) {
        copyRnnLinLayerLegacy(handle, rnnDesc, pseudoLayer, xDescList.get(0), wDesc, weightsSpace, linLayer, matrix,
                              matrixElements, bias, biasElements, dataTypeSize, stream);
      },
      WxP, WrP, biasP, numDirections, nIn, nOut, dataTypeSize);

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

  NDArray::registerSpecialUse({h, hL, cL}, {x, Wx, Wr, b, hI, cI, WxP, WrP, biasP});
  delete WxP;
  delete WrP;
  delete biasP;
}
#endif  // CUDNN_VERSION < 9000

#if CUDNN_VERSION >= CUDNN_NEW_RNN_API_VER
// New RNN API (cuDNN 8.0.1+). dataFormat 0 = [sL, bS, n] (SEQ_MAJOR), 1 = [bS, sL, n] (BATCH_MAJOR).
// `seqLengths` holds seqLen's values, read on the host without a transfer (cudnnRnnHostSeqLengths); unused without seqLen.
static void cudnn_lstm_v8(LaunchContext *contextPtr, int dataFormat, NDArray *x, NDArray *seqLen,
                          const std::vector<int> &seqLengths, NDArray *Wx, NDArray *Wr, NDArray *b, NDArray *hI,
                          NDArray *cI, NDArray *h, NDArray *hL, NDArray *cL, int sL, int bS, int nIn, int nOut,
                          double cellClip, bool isBidirectional) {
  sd_debug("cudnn lstmLayer api %s \n", "v8");

  cudnnHandle_t handle = *(reinterpret_cast<cudnnHandle_t *>(contextPtr->getCuDnnHandle()));
  auto stream = vendorOpStream(contextPtr);
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(handle, stream));

  const auto cudnnType = cudnnDataType(x->dataType());
  const LongType dataTypeSize = x->sizeOfT();
  const int numDirections = isBidirectional ? 2 : 1;

  // Sequence lengths: cudnnRNNForward reads a dense INT32 device copy, cudnnSetRNNDataDescriptor a host copy (the
  // caller's seqLengths, read without a transfer; nothing is ever read back from the device here).
  NDArray seqLenInt;
  NDArray *devSeqLengths = nullptr;
  std::vector<int> hostSeqLengths;
  if (seqLen != nullptr) {
    if (seqLengths.size() != static_cast<size_t>(bS))
      THROW_EXCEPTION("cuDNN lstmLayer: the host sequence lengths do not hold one length per sample");
    hostSeqLengths = seqLengths;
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
              cudnnComputeType(x->dataType()), cudnnStrictMathType(), nIn, nOut, nOut, kLstmNumLayers, dropoutDesc,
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

  NDArray *WxP = kernelspec::packDenseRecurrenceWeights(Wx, cudnnLstmGateLayout());
  NDArray *WrP = kernelspec::packDenseRecurrenceWeights(Wr, cudnnLstmGateLayout());
  NDArray *biasP = cudnnLstmPackedBias(b, Wx);
  placeLstmWeights(
      [&](int pseudoLayer, int linLayer, const void *matrix, LongType matrixElements, const void *bias,
          LongType biasElements) {
        copyRnnLinLayerV8(handle, rnnDesc, pseudoLayer, weightsSize, weightsSpace, linLayer, matrix, matrixElements,
                          bias, biasElements, dataTypeSize, stream);
      },
      WxP, WrP, biasP, numDirections, nIn, nOut, dataTypeSize);

  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnRNNForward),
      cudnnRNNForward(handle, rnnDesc, CUDNN_FWD_MODE_INFERENCE,
                      reinterpret_cast<const int32_t *>(devSeqLengths->specialBuffer()), xDataDesc, x->specialBuffer(),
                      yDataDesc, yData, hDesc, hI ? hI->specialBuffer() : nullptr,
                      hL ? hL->specialBuffer() : nullptr, cDesc, cI ? cI->specialBuffer() : nullptr,
                      cL ? cL->specialBuffer() : nullptr, weightsSize, weightsSpace, workSpaceSizeInBytes, workSpace,
                      0, nullptr));

  NDArray::registerSpecialUse({h, hL, cL}, {x, Wx, Wr, b, hI, cI, devSeqLengths, WxP, WrP, biasP});
  delete WxP;
  delete WrP;
  delete biasP;
}
#endif  // CUDNN_VERSION >= CUDNN_NEW_RNN_API_VER

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

//////////////////////////////////////////////////////////////////////////
// ADR-0159 item E: derived delegation. The vendor-call bodies above (cudnn_lstm_old,
// cudnn_lstm_v8, placeLstmWeights and the CUDNN_VERSION branching in run()) are unchanged; only the
// parameter glue is new. Operand/output roles, activations, cellClip, directionMode and dataFormat come from
// kernelspec::decodeDenseRecurrenceRegion(call) -- never from an INT_ARG/T_ARG/B_ARG decode or a graph::Context --
// and seqLen's host values through the central value-baked gates (cudnnRnnHostSeqLengths below). capability() is the
// deleted PLATFORM_CHECK(lstmLayer, ENGINE_CUDA), decline-for-decline; run() is the deleted PLATFORM_IMPL.
namespace {

// The call's operands by DENSE_RECURRENCE/1 role (nullptr: the role is absent for this call).
struct CudnnLstmOperands {
  NDArray *x = nullptr, *Wx = nullptr, *Wr = nullptr, *b = nullptr, *seqLen = nullptr, *hI = nullptr,
          *cI = nullptr, *Wp = nullptr;
  NDArray *h = nullptr, *hL = nullptr, *cL = nullptr;
};

std::string cudnnLstmOperands(const kernelspec::DenseRecurrenceRegion &region, const std::vector<NDArray *> &inputs,
                              const std::vector<NDArray *> &outputs, CudnnLstmOperands &o) {
  const auto bind = [](const std::vector<NDArray *> &arrays, int role, NDArray *&slot) {
    if (role < 0) return true;
    if (static_cast<size_t>(role) >= arrays.size() || arrays[static_cast<size_t>(role)] == nullptr) return false;
    slot = arrays[static_cast<size_t>(role)];
    return true;
  };
  if (region.xInput < 0 || region.wxInput < 0 || region.whInput < 0)
    return "the lstmLayer region names no x / Wx / Wr operand";
  if (!bind(inputs, region.xInput, o.x) || !bind(inputs, region.wxInput, o.Wx) ||
      !bind(inputs, region.whInput, o.Wr) || !bind(inputs, region.bInput, o.b) ||
      !bind(inputs, region.seqLenInput, o.seqLen) || !bind(inputs, region.hIInput, o.hI) ||
      !bind(inputs, region.cIInput, o.cI) || !bind(inputs, region.wpInput, o.Wp) ||
      !bind(outputs, region.hOutput, o.h) || !bind(outputs, region.hLOutput, o.hL) ||
      !bind(outputs, region.cLOutput, o.cL))
    return "an lstmLayer operand role lies outside the call";
  return "";
}

// The DENSE_RECURRENCE/1 region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::DenseRecurrenceRegion &lstmLayerRegion(const kernelspec::ResolvedProgramCall &call,
                                                         kernelspec::DelegationCallState &state) {
  return state.region<kernelspec::DenseRecurrenceRegion>(
      call, [](const kernelspec::ResolvedProgramCall &c) { return kernelspec::decodeDenseRecurrenceRegion(c); });
}

class CudnnLstmLayerPrimitive final : public CudnnStatefulVendorPrimitive {
 public:
  const char *name() const override { return "cudnn.lstm_layer"; }
  std::vector<const char *> attributeReads(const kernelspec::ProgramApiMapping &) const override {
    return kernelspec::denseRecurrenceAttributeReads();
  }

  // Admits only what run() computes exactly like the native lstmLayer:
  //   * gate activation sigmoid, cell and output activations tanh (the only cell cuDNN computes), no peepholes,
  //     cellClip >= 0 (clipping needs cudnnRNNSetClip_v8, or cuDNN 7.2.1+ on the old API);
  //   * dataFormat 0 or 1, directionMode 0 (forward) or 3 (bidirectional concat); batch-major data and sequence
  //     lengths only on the cuDNN 8.0.1+ RNN API (the old API has neither); at least one output requested;
  //   * the native shape contract for every array, Wx's last axis exactly 4*nOut, seqLen an integer [bS] vector
  //     whose host values lie in [0, sL];
  //   * one dtype for x, weights, biases, states and outputs, in cudnnFamilyStorage(CudnnFamily::DENSE_RECURRENCE);
  //   * x, h, hI, cI, hL, cL dense row-major (cudnnSetRNNDataDescriptor and the hx/cx/hy/cy descriptors are packed)
  //     and b dense (addressed by gate offsets); Wx/Wr are transposed into fresh c-order copies, so any layout works;
  //   * every dimension within int (cuDNN descriptors are int).
  std::string capability(const kernelspec::ResolvedProgramCall &call, const std::vector<NDArray *> &inputs,
                         const std::vector<NDArray *> &outputs, kernelspec::DelegationCallState &state) const override {
    const kernelspec::DenseRecurrenceRegion &region = lstmLayerRegion(call, state);
    if (!region.ok()) return region.reason;
    if (region.op != kernelspec::DenseRecurrenceOpKind::LSTM_LAYER) return "not an lstmLayer region";
    CudnnLstmOperands o;
    std::string reason = cudnnLstmOperands(region, inputs, outputs, o);
    if (!reason.empty()) return reason;

    const int dataFormat = static_cast<int>(region.dataFormat);
    const int directionMode = static_cast<int>(region.direction);
    const double cellClip = region.clipValue;
    constexpr int sigmoidAct = kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::SIGMOID);
    constexpr int tanhAct = kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::TANH);
    if (region.gateAct != sigmoidAct || region.cellAct != tanhAct || region.outAct != tanhAct)
      return "cuDNN LSTM requires a sigmoid gate activation and tanh cell/output activations";
    if (o.Wp != nullptr) return "cuDNN LSTM has no peephole connections";
    if (directionMode != 0 && directionMode != 3) return "cuDNN LSTM admits directionMode 0 or 3 only";
    if (dataFormat != 0 && dataFormat != 1) return "cuDNN LSTM admits dataFormat 0 or 1 only";
    if (o.h == nullptr && o.hL == nullptr && o.cL == nullptr) return "the call requests no output";
    if (!(cellClip >= 0)) return "cell clipping must be >= 0";
    if (!(cellClip == 0 || lstmUsesV8Api() || lstmOldApiCanClip()))
      return "cell clipping needs cudnnRNNSetClip_v8 or cuDNN 7.2.1+";
    if (o.seqLen != nullptr && !lstmUsesV8Api()) return "sequence lengths need the cuDNN 8.0.1+ RNN API";
    if (dataFormat != 0 && !lstmUsesV8Api()) return "batch-major data needs the cuDNN 8.0.1+ RNN API";

    NDArray *x = o.x, *Wx = o.Wx, *Wr = o.Wr, *b = o.b, *seqLen = o.seqLen, *hI = o.hI, *cI = o.cI;
    NDArray *h = o.h, *hL = o.hL, *cL = o.cL;
    if (x->isEmpty()) return "x is empty";
    if (x->rankOf() != 3) return "x must be rank 3";
    if (Wx->rankOf() < 1) return "Wx must have rank >= 1";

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
    const auto shapeIs = [](NDArray *a, const std::vector<LongType> &shape) {
      return a == nullptr || a->isSameShape(shape);
    };

    // Central cuDNN operand admission over every operand that must share x's dtype. Wx and Wr are always present;
    // b, hI, cI, h, hL and cL are legitimately optional (absent entries are filtered out, not rejected).
    std::vector<NDArray *> typedOperands = {x, Wx, Wr};
    for (NDArray *optional : {b, hI, cI, h, hL, cL})
      if (optional != nullptr) typedOperands.push_back(optional);
    reason = cudnnOperandRejection("cuDNN lstmLayer", typedOperands, CudnnFamily::DENSE_RECURRENCE);
    if (!reason.empty()) return reason;
    if (seqLen != nullptr && !DataTypeUtils::isZ(seqLen->dataType())) return "sequence lengths must be integers";
    if (!(nOut >= 1 && Wx->sizeAt(-1) == 4 * nOut)) return "Wx's last axis must be 4*nOut";
    if (!Wx->isSameShape(wxShape)) return "Wx has the wrong shape";
    if (!Wr->isSameShape(wrShape)) return "Wr has the wrong shape";
    if (!shapeIs(b, bShape)) return "b has the wrong shape";
    if (!shapeIs(seqLen, seqLenShape)) return "seqLen has the wrong shape";
    if (!shapeIs(hI, stateShape)) return "hI has the wrong shape";
    if (!shapeIs(cI, stateShape)) return "cI has the wrong shape";
    if (!shapeIs(h, hShape)) return "h has the wrong shape";
    if (!shapeIs(hL, stateShape)) return "hL has the wrong shape";
    if (!shapeIs(cL, stateShape)) return "cL has the wrong shape";
    if (!(sL <= intMax && bS <= intMax && nIn <= intMax && 4 * nOut <= intMax && bS * nIn <= intMax &&
          numDirections * bS * nOut <= intMax))
      return "a dimension does not fit a cuDNN int";
    if (!cudnnIsDenseC(x)) return "x is not dense row-major";
    if (!cudnnIsDenseC(b)) return "b is not dense row-major";
    if (!cudnnIsDenseC(hI)) return "hI is not dense row-major";
    if (!cudnnIsDenseC(cI)) return "cI is not dense row-major";
    if (!cudnnIsDenseC(h)) return "h is not dense row-major";
    if (!cudnnIsDenseC(hL)) return "hL is not dense row-major";
    if (!cudnnIsDenseC(cL)) return "cL is not dense row-major";

    // cudnnSetRNNDataDescriptor takes the lengths as a host array: admitted only through the central value-baked
    // gates and within [0, sL] (cudnnRnnHostSeqLengths).
    if (seqLen != nullptr) {
      std::vector<int> lengths;
      reason = cudnnRnnHostSeqLengths(call, region.seqLenInput, seqLen, static_cast<int>(sL), static_cast<int>(bS),
                                      lengths);
      if (!reason.empty()) return reason;
      // Native zeroes hL/cL of a zero-length sample; cuDNN does not write those rows, and clearing them after the
      // vendor call would edit the vendor's result.
      if ((hL != nullptr || cL != nullptr) && std::find(lengths.begin(), lengths.end(), 0) != lengths.end())
        return "cuDNN LSTM does not write hL/cL of a zero-length sample, where native zeroes them";
    }
    return "";
  }

  // capability() guarantees every precondition used here (shapes, dtypes, dense buffers, dataFormat 0/1,
  // directionMode 0/3, sequence lengths and batch-major data only on the v8 API).
  Status run(const kernelspec::ResolvedProgramCall &call, const std::vector<NDArray *> &inputs,
             const std::vector<NDArray *> &outputs, kernelspec::DelegationCallState &state) override {
    // The region capability() decoded for this call.
    const kernelspec::DenseRecurrenceRegion &region = lstmLayerRegion(call, state);
    if (!region.ok()) THROW_EXCEPTION(("cuDNN lstmLayer: " + region.reason).c_str());
    CudnnLstmOperands o;
    const std::string bound = cudnnLstmOperands(region, inputs, outputs, o);
    if (!bound.empty()) THROW_EXCEPTION(("cuDNN lstmLayer: " + bound).c_str());

    const int dataFormat = static_cast<int>(region.dataFormat);   // 0 = [sL, bS, nIn], 1 = [bS, sL, nIn]
    const int directionMode = static_cast<int>(region.direction);  // 0 = fwd, 3 = bidirectional concat
    const double cellClip = region.clipValue;                      // 0 = no clipping

    NDArray *x = o.x;
    NDArray *Wx = o.Wx;
    NDArray *Wr = o.Wr;
    NDArray *b = o.b;
    NDArray *seqLen = o.seqLen;
    NDArray *hI = o.hI;
    NDArray *cI = o.cI;

    NDArray *h = o.h;
    NDArray *hL = o.hL;
    NDArray *cL = o.cL;

    const int sL = static_cast<int>(x->sizeAt(dataFormat));
    const int bS = static_cast<int>(dataFormat == 1 ? x->sizeAt(0) : x->sizeAt(1));
    const int nIn = static_cast<int>(x->sizeAt(2));
    const int nOut = static_cast<int>(Wx->sizeAt(-1) / 4);
    const bool isBidirectional = directionMode == 3;

    auto contextPtr = x->getContext();

    // capability() admitted sequence lengths only through the central value-baked gates
    std::vector<int> seqLengths;
    if (seqLen != nullptr) {
      const std::string why = cudnnRnnHostSeqLengths(call, region.seqLenInput, seqLen, sL, bS, seqLengths);
      if (!why.empty()) THROW_EXCEPTION(("cuDNN lstmLayer: " + why).c_str());
    }

#if CUDNN_VERSION < CUDNN_NEW_RNN_API_VER
  cudnn_lstm_old(contextPtr, dataFormat, x, Wx, Wr, b, hI, cI, h, hL, cL, sL, bS, nIn, nOut, cellClip,
                 isBidirectional);
#elif CUDNN_VERSION < 9000
  if (cudnnGetVersion() >= CUDNN_NEW_RNN_API_VER) {
    cudnn_lstm_v8(contextPtr, dataFormat, x, seqLen, seqLengths, Wx, Wr, b, hI, cI, h, hL, cL, sL, bS, nIn, nOut,
                  cellClip, isBidirectional);
  } else {
    cudnn_lstm_old(contextPtr, dataFormat, x, Wx, Wr, b, hI, cI, h, hL, cL, sL, bS, nIn, nOut, cellClip,
                   isBidirectional);
  }
#else
  // cuDNN 9.0+ — old RNN API removed, always use v8
  cudnn_lstm_v8(contextPtr, dataFormat, x, seqLen, seqLengths, Wx, Wr, b, hI, cI, h, hL, cL, sL, bS, nIn, nOut,
                cellClip, isBidirectional);
#endif

    return Status::OK;
  }
};

}  // namespace

// The per-sample sequence lengths as the host array cudnnSetRNNDataDescriptor takes, read without any transfer.
// The DENSE_RECURRENCE/1 call names the length operand a value-baked input (kernelspec::isValueBakedInput, the
// core's "value_baked_inputs" fact), and the central admission gates already ran on it before capability() is
// reached: its host copy is current (valueBakedDeviceResidentRejection -- lengths produced on the device decline and
// the native op reads them, so no device -> host sync is ever issued), and when this call is being recorded into a
// CUDA graph whose replay never re-runs this host code (CudnnVendorPrimitive::replaysWithoutHostRerun) the plan
// proved the lengths stable ("value_stable_inputs", valueBakedReplayRejection). hostCurrentValues is re-asked here so
// this reader can never read stale host bits even if reached on its own. Every length must lie in [0, sL]
// (cudnnSetRNNDataDescriptor's range; native indexes [0, length)). Shared by lstmLayer (seqLen) and the Elman
// static_rnn / dynamic_rnn primitive (maxTimeStep, static_dynamic_rnn.cu).
std::string cudnnRnnHostSeqLengths(const kernelspec::ResolvedProgramCall &call, int seqLenInput, NDArray *seqLen,
                                   int sL, int bS, std::vector<int> &lengths) {
  lengths.clear();
  if (seqLen == nullptr || seqLenInput < 0) return "the call has no sequence-length operand";
  if (!kernelspec::isValueBakedInput(call, seqLenInput))
    return "the sequence-length operand is not a value-baked input of the resolved call";
  if (!kernelspec::hostCurrentValues(seqLen))
    return "the sequence lengths are not readable on the host without a device sync";
  if (seqLen->lengthOf() != bS) return "the sequence lengths must hold one length per sample";
  lengths.resize(static_cast<size_t>(bS));
  for (int e = 0; e < bS; ++e) {
    const LongType length = seqLen->e<LongType>(e);
    if (length < 0 || length > sL) {
      lengths.clear();
      return "sequence length " + std::to_string(length) + " of sample " + std::to_string(e) + " is outside [0, " +
             std::to_string(sL) + "]";
    }
    lengths[static_cast<size_t>(e)] = static_cast<int>(length);
  }
  return "";
}

kernelspec::VendorPrimitive &cudnnLstmLayerPrimitive() {
  static CudnnLstmLayerPrimitive primitive;
  return primitive;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
