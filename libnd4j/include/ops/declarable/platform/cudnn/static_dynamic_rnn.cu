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
// cuDNN vendor primitive for the Elman (tanh) RNN ops static_rnn and dynamic_rnn (DENSE_RECURRENCE/1 ELMAN_RNN,
// registered by cudnnOps.cu cudnnDenseRecurrenceRows; no hand PLATFORM_IMPL/CHECK).
//
// Native reference: ops/declarable/helpers/impl/rnn.cpp (rnnCell / rnnTimeLoop)
//   h_t = tanh(x_t * Wx + b[0:nU] + h_{t-1} * Wh + b[nU:2nU]),  h_{-1} = h0 or zeros
//   with maxTimeStep: h_t = 0 for t >= maxTimeStep[e], hFinal = h[maxTimeStep[e] - 1] (h0 or zero for 0 steps);
//   without it hFinal = h_{time-1}.
// cuDNN CUDNN_RNN_TANH with CUDNN_RNN_DOUBLE_BIAS computes the same cell:
//   h_t = tanh(W x_t + bW + R h_{t-1} + bR), so W = Wx^T, R = Wh^T, bW = b[0:nU], bR = b[nU:2nU]; per-sample
//   sequence lengths with a zero padding fill give the maxTimeStep semantics (cudnn_elman_rnn_v8). A zero-length
//   sample is declined by capability(): native keeps its hFinal row at h0 (or zero), which cuDNN does not write.
//

#include <array/NDArrayFactory.h>
#include <graph/dispatch/DelegationBackend.h>
#include <graph/kernelspec/DenseRecurrenceRegionMapping.h>
#include <graph/kernelspec/RecurrentActivationIds.h>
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

// One gate: kernelspec::packDenseRecurrenceWeights turns Wx [nIn, nU] into W [nU, nIn] and Wh [nU, nU] into
// R [nU, nU], both dense c-order (cuDNN computes W x). The DOUBLE bias of the split [2*nU] native b is bW in block 0
// and bR in block 1.
static const kernelspec::DenseRecurrenceGateLayout &cudnnElmanGateLayout() {
  static const kernelspec::DenseRecurrenceGateLayout layout{
      {0}, kernelspec::DenseRecurrenceMatrixOrientation::GATE_ROWS, kernelspec::DenseRecurrenceBiasLayout::DOUBLE};
  return layout;
}

static NDArray *cudnnElmanPackedBias(NDArray *biases, NDArray *inputWeights) {
  return kernelspec::packDenseRecurrenceBias(
      biases, nullptr, inputWeights,
      kernelspec::denseRecurrenceNativeGates(kernelspec::DenseRecurrenceOpKind::ELMAN_RNN, true),
      cudnnElmanGateLayout());
}

#if CUDNN_VERSION < 9000
// Old RNN API (cuDNN < 9.0) — sequence-major data only.
static void cudnn_elman_rnn_old(LaunchContext *contextPtr, NDArray *input, NDArray *inputWeights,
                                NDArray *recurrentWeights, NDArray *biases, NDArray *initialState, NDArray *output,
                                NDArray *finalState, int maxSeqLength, int batchSize, int inputSize, int hiddenSize) {
  sd_debug("cudnn static/dynamic rnn api %s \n", "v6");

  cudnnHandle_t handle = *(reinterpret_cast<cudnnHandle_t *>(contextPtr->getCuDnnHandle()));
  auto stream = vendorOpStream(contextPtr);
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(handle, stream));

  const auto cudnnType = cudnnDataType(input->dataType());
  const auto dataTypeSize = input->sizeOfT();
  // The RNN math precision is the cuDNN compute type (HALF data runs with FLOAT math: the pseudo-half configuration)
  const auto mathPrec = cudnnComputeType(input->dataType());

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

  NDArray *inputWeightsP = kernelspec::packDenseRecurrenceWeights(inputWeights, cudnnElmanGateLayout());
  NDArray *recurrentWeightsP = kernelspec::packDenseRecurrenceWeights(recurrentWeights, cudnnElmanGateLayout());
  NDArray *biasesP = cudnnElmanPackedBias(biases, inputWeights);

  // parameters go to the locations cudnnGetRNNLinLayerMatrixParams / cudnnGetRNNLinLayerBiasParams report
  const LongType elementSize = dataTypeSize;
  const auto *biasesData = reinterpret_cast<const uint8_t *>(biasesP->specialBuffer());
  // linLayerID 0: input matrix W with bias bW (packed block 0 = b[0:nU])
  copyRnnLinLayerLegacy(handle, rnnDesc, 0, xDescList.get(0), wDesc, weightsSpace, 0, inputWeightsP->specialBuffer(),
                        static_cast<LongType>(hiddenSize) * inputSize, biasesData, hiddenSize, elementSize, stream);
  // linLayerID 1: recurrent matrix R with bias bR (packed block 1 = b[nU:2nU])
  copyRnnLinLayerLegacy(handle, rnnDesc, 0, xDescList.get(0), wDesc, weightsSpace, 1,
                        recurrentWeightsP->specialBuffer(), static_cast<LongType>(hiddenSize) * hiddenSize,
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
                              {input, inputWeights, recurrentWeights, biases, initialState, inputWeightsP,
                               recurrentWeightsP, biasesP});
  delete inputWeightsP;
  delete recurrentWeightsP;
  delete biasesP;
}
#endif  // CUDNN_VERSION < 9000

#if CUDNN_VERSION >= CUDNN_NEW_RNN_API_VER
// New RNN API (cuDNN 8.0.1+). layout selects [time, bS, n] (SEQ_MAJOR) or [bS, time, n] (BATCH_MAJOR).
// `maxTimeStep` (optional, [bS]) is the native op's per-sample step count; `seqLengths` holds its values, read on
// the host without a transfer (cudnnRnnHostSeqLengths), unused without maxTimeStep.
static void cudnn_elman_rnn_v8(LaunchContext *contextPtr, cudnnRNNDataLayout_t layout, NDArray *input,
                               NDArray *inputWeights, NDArray *recurrentWeights, NDArray *biases,
                               NDArray *initialState, NDArray *maxTimeStep, const std::vector<int> &seqLengths,
                               NDArray *output, NDArray *finalState, int maxSeqLength, int batchSize, int inputSize,
                               int hiddenSize) {
  sd_debug("cudnn static/dynamic rnn api %s \n", "v8");

  cudnnHandle_t handle = *(reinterpret_cast<cudnnHandle_t *>(contextPtr->getCuDnnHandle()));
  auto stream = vendorOpStream(contextPtr);
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(handle, stream));

  const auto cudnnType = cudnnDataType(input->dataType());
  const auto dataTypeSize = input->sizeOfT();
  // The RNN math precision is the cuDNN compute type (HALF data runs with FLOAT math: the pseudo-half configuration)
  const auto mathPrec = cudnnComputeType(input->dataType());

  // Sequence lengths: cudnnRNNForward reads a dense INT32 device copy, cudnnSetRNNDataDescriptor a host copy (the
  // caller's seqLengths, read without a transfer; nothing is ever read back from the device here). Without
  // maxTimeStep every sample runs the full sequence and the host lengths are built here.
  std::vector<int> hostSeqLengths;
  NDArray seqLenInt;
  NDArray *devSeqLengths = nullptr;
  if (maxTimeStep != nullptr) {
    if (seqLengths.size() != static_cast<size_t>(batchSize))
      THROW_EXCEPTION("cuDNN elman rnn: the host sequence lengths do not hold one length per sample");
    hostSeqLengths = seqLengths;
    if (maxTimeStep->dataType() == INT32 && cudnnIsDenseC(maxTimeStep)) {
      devSeqLengths = maxTimeStep;
    } else {
      NDArray *converted = maxTimeStep->dataType() == INT32 ? maxTimeStep->dup('c') : maxTimeStep->cast(INT32);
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
    hostSeqLengths.assign(static_cast<size_t>(batchSize), maxSeqLength);
    std::vector<LongType> seqShape{static_cast<LongType>(batchSize)};
    seqLenInt = NDArray('c', seqShape, INT32, contextPtr);
    seqLenInt.assign(maxSeqLength);
    devSeqLengths = &seqLenInt;
  }

  PointersManager manager(contextPtr, __func__);

  constexpr int rankOf = 3;
  const int dimH[rankOf] = {kElmanNumLayers, batchSize, hiddenSize};
  const int strideH[rankOf] = {batchSize * hiddenSize, hiddenSize, 1};
  CudnnTensor hDesc;
  hDesc.set(cudnnType, rankOf, dimH, strideH);

  DropoutDesc dropoutDesc(nullptr);
  RnnDesc rnnDesc;
  rnnDesc.set(CUDNN_RNN_ALGO_STANDARD, CUDNN_RNN_TANH, CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL,
              CUDNN_LINEAR_INPUT, cudnnType, mathPrec, cudnnStrictMathType(), inputSize, hiddenSize, hiddenSize,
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
                             {input, inputWeights, recurrentWeights, biases, initialState, devSeqLengths});

  NDArray *inputWeightsP = kernelspec::packDenseRecurrenceWeights(inputWeights, cudnnElmanGateLayout());
  NDArray *recurrentWeightsP = kernelspec::packDenseRecurrenceWeights(recurrentWeights, cudnnElmanGateLayout());
  NDArray *biasesP = cudnnElmanPackedBias(biases, inputWeights);

  // parameters go to the locations cudnnGetRNNWeightParams reports
  const LongType elementSize = dataTypeSize;
  const auto *biasesData = reinterpret_cast<const uint8_t *>(biasesP->specialBuffer());
  // linLayerID 0: input matrix W with bias bW (packed block 0 = b[0:nU])
  copyRnnLinLayerV8(handle, rnnDesc, 0, weightsSize, weightsSpace, 0, inputWeightsP->specialBuffer(),
                    static_cast<LongType>(hiddenSize) * inputSize, biasesData, hiddenSize, elementSize, stream);
  // linLayerID 1: recurrent matrix R with bias bR (packed block 1 = b[nU:2nU])
  copyRnnLinLayerV8(handle, rnnDesc, 0, weightsSize, weightsSpace, 1, recurrentWeightsP->specialBuffer(),
                    static_cast<LongType>(hiddenSize) * hiddenSize,
                    biasesData + static_cast<LongType>(hiddenSize) * elementSize, hiddenSize, elementSize, stream);

  // hx == nullptr is cuDNN's zero initial state, which matches the native op without h0
  const void *hxData = initialState ? initialState->specialBuffer() : nullptr;

  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnRNNForward),
      cudnnRNNForward(handle, rnnDesc, CUDNN_FWD_MODE_INFERENCE,
                      reinterpret_cast<const int32_t *>(devSeqLengths->specialBuffer()), xDataDesc,
                      input->specialBuffer(), yDataDesc, output->specialBuffer(), hDesc, hxData,
                      finalState->specialBuffer(), nullptr, nullptr, nullptr, weightsSize, weightsSpace,
                      workSpaceSizeInBytes, workSpace, 0, nullptr));

  NDArray::registerSpecialUse({output, finalState},
                              {input, inputWeights, recurrentWeights, biases, initialState, devSeqLengths,
                               inputWeightsP, recurrentWeightsP, biasesP});
  delete inputWeightsP;
  delete recurrentWeightsP;
  delete biasesP;
}
#endif  // CUDNN_VERSION >= CUDNN_NEW_RNN_API_VER

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

//////////////////////////////////////////////////////////////////////////
// ADR-0159 item E: derived delegation. static_rnn / dynamic_rnn reach cuDNN through the common core's
// DENSE_RECURRENCE/1 ELMAN_RNN projection (DenseRecurrenceContract.cpp describeElmanRnn): operand and output roles,
// the tanh cell, the split bias, the direction and the time-major layout come from
// kernelspec::decodeDenseRecurrenceRegion(call) -- never from an INT_ARG / width decode or a graph::Context -- and
// maxTimeStep's host values through the central value-baked gates (cudnnRnnHostSeqLengths).
namespace {

// The call's operands by DENSE_RECURRENCE/1 role (nullptr: the role is absent for this call).
struct CudnnElmanOperands {
  NDArray *x = nullptr, *Wx = nullptr, *Wh = nullptr, *b = nullptr, *h0 = nullptr, *maxTimeStep = nullptr;
  NDArray *h = nullptr, *hFinal = nullptr;
};

std::string cudnnElmanOperands(const kernelspec::DenseRecurrenceRegion &region, const std::vector<NDArray *> &inputs,
                               const std::vector<NDArray *> &outputs, CudnnElmanOperands &o) {
  const auto bind = [](const std::vector<NDArray *> &arrays, int role, NDArray *&slot) {
    if (role < 0) return true;
    if (static_cast<size_t>(role) >= arrays.size() || arrays[static_cast<size_t>(role)] == nullptr) return false;
    slot = arrays[static_cast<size_t>(role)];
    return true;
  };
  if (region.xInput < 0 || region.wxInput < 0 || region.whInput < 0 || region.bInput < 0)
    return "the Elman rnn region names no x / Wx / Wh / b operand";
  if (region.hOutput < 0 || region.hLOutput < 0) return "the Elman rnn region names no h / hFinal output";
  if (region.cIInput >= 0 || region.bRcInput >= 0 || region.wpInput >= 0 || region.cLOutput >= 0)
    return "the Elman rnn region carries an LSTM/GRU-only role";
  if (!bind(inputs, region.xInput, o.x) || !bind(inputs, region.wxInput, o.Wx) ||
      !bind(inputs, region.whInput, o.Wh) || !bind(inputs, region.bInput, o.b) ||
      !bind(inputs, region.hIInput, o.h0) || !bind(inputs, region.seqLenInput, o.maxTimeStep) ||
      !bind(outputs, region.hOutput, o.h) || !bind(outputs, region.hLOutput, o.hFinal))
    return "an Elman rnn operand role lies outside the call";
  return "";
}

// The DENSE_RECURRENCE/1 region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::DenseRecurrenceRegion &elmanRnnRegion(const kernelspec::ResolvedProgramCall &call,
                                                        kernelspec::DelegationCallState &state) {
  return state.region<kernelspec::DenseRecurrenceRegion>(
      call, [](const kernelspec::ResolvedProgramCall &c) { return kernelspec::decodeDenseRecurrenceRegion(c); });
}

class CudnnElmanRnnPrimitive final : public CudnnStatefulVendorPrimitive {
 public:
  const char *name() const override { return "cudnn.elman_rnn"; }
  std::vector<const char *> attributeReads(const kernelspec::ProgramApiMapping &) const override {
    return kernelspec::denseRecurrenceAttributeReads();
  }

  // Admits only what run() computes exactly like the native rnnTimeLoop:
  //   * the ELMAN_RNN region: one tanh cell, forward, the split [2*nU] bias (CUDNN_RNN_DOUBLE_BIAS: bW = b[0:nU],
  //     bR = b[nU:2nU]), dataFormat TNS ([time, bS, nIn]) or NTS ([bS, time, nIn]);
  //   * batch-major data and maxTimeStep only on the cuDNN 8.0.1+ RNN API (the old API has neither);
  //   * the native shape contract for every array, including Wx[0] == nIn (the native op relies on mmul to reject
  //     it); maxTimeStep a [bS] integer or float vector (the native op reads e<int>) whose host values lie in
  //     [0, time];
  //   * one dtype for x, weights, bias, h0, h and hFinal, in cudnnFamilyStorage(CudnnFamily::DENSE_RECURRENCE);
  //   * x, b, h0, h and hFinal dense row-major (their buffers go to cuDNN as-is); Wx and Wh are transposed into
  //     fresh c-order copies, so any layout works for them;
  //   * every dimension within int (cuDNN descriptors are int).
  std::string capability(const kernelspec::ResolvedProgramCall &call, const std::vector<NDArray *> &inputs,
                         const std::vector<NDArray *> &outputs, kernelspec::DelegationCallState &state) const override {
    const kernelspec::DenseRecurrenceRegion &region = elmanRnnRegion(call, state);
    if (!region.ok()) return region.reason;
    if (region.op != kernelspec::DenseRecurrenceOpKind::ELMAN_RNN) return "not an Elman rnn region";
    if (!region.splitBias) return "cuDNN CUDNN_RNN_DOUBLE_BIAS needs the split [2*nU] Elman bias";
    constexpr int tanhAct = kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::TANH);
    if (region.cellAct != tanhAct) return "cuDNN CUDNN_RNN_TANH requires the tanh cell";
    if (region.direction != kernelspec::DenseRecurrenceDirection::FORWARD)
      return "cuDNN Elman rnn admits the forward direction only";
    const bool timeMajor = region.dataFormat == kernelspec::DenseRecurrenceDataFormat::TNS;
    if (!timeMajor && region.dataFormat != kernelspec::DenseRecurrenceDataFormat::NTS)
      return "cuDNN Elman rnn admits the TNS or NTS layout only";
    CudnnElmanOperands o;
    std::string reason = cudnnElmanOperands(region, inputs, outputs, o);
    if (!reason.empty()) return reason;
    if (!timeMajor && !elmanRnnUsesV8Api()) return "batch-major data needs the cuDNN 8.0.1+ RNN API";
    if (o.maxTimeStep != nullptr && !elmanRnnUsesV8Api()) return "maxTimeStep needs the cuDNN 8.0.1+ RNN API";

    NDArray *x = o.x, *Wx = o.Wx, *Wh = o.Wh, *b = o.b, *h0 = o.h0, *maxTimeStep = o.maxTimeStep;
    NDArray *h = o.h, *hFinal = o.hFinal;
    if (x->isEmpty()) return "x is empty";
    if (x->rankOf() != 3) return "x must be rank 3";
    if (Wx->rankOf() != 2) return "Wx must be rank 2";

    const LongType time = timeMajor ? x->sizeAt(0) : x->sizeAt(1);
    const LongType bS = timeMajor ? x->sizeAt(1) : x->sizeAt(0);
    const LongType nIn = x->sizeAt(2);
    const LongType nU = Wx->sizeAt(1);
    const LongType intMax = static_cast<LongType>(std::numeric_limits<int>::max());

    const std::vector<LongType> hShape =
        timeMajor ? std::vector<LongType>{time, bS, nU} : std::vector<LongType>{bS, time, nU};
    const std::vector<LongType> whShape = {nU, nU};
    const std::vector<LongType> bShape = {2 * nU};
    const std::vector<LongType> stateShape = {bS, nU};
    const std::vector<LongType> maxTimeStepShape = {bS};

    // Central cuDNN operand admission over every operand that must share x's dtype (h0 is the only optional one).
    std::vector<NDArray *> typedOperands = {x, Wx, Wh, b, h, hFinal};
    if (h0 != nullptr) typedOperands.push_back(h0);
    reason = cudnnOperandRejection("cuDNN elman_rnn", typedOperands, CudnnFamily::DENSE_RECURRENCE);
    if (!reason.empty()) return reason;
    if (nU < 1) return "the number of units must be positive";
    if (Wx->sizeAt(0) != nIn) return "Wx's first axis must be nIn";
    if (!Wh->isSameShape(whShape)) return "Wh has the wrong shape";
    if (!b->isSameShape(bShape)) return "b has the wrong shape";
    if (h0 != nullptr && !h0->isSameShape(stateShape)) return "h0 has the wrong shape";
    if (!h->isSameShape(hShape)) return "h has the wrong shape";
    if (!hFinal->isSameShape(stateShape)) return "hFinal has the wrong shape";
    if (!(time <= intMax && bS <= intMax && nIn <= intMax && nU <= intMax && bS * nU <= intMax))
      return "a dimension does not fit a cuDNN int";
    if (!cudnnIsDenseC(x)) return "x is not dense row-major";
    if (!cudnnIsDenseC(b)) return "b is not dense row-major";
    if (!cudnnIsDenseC(h0)) return "h0 is not dense row-major";
    if (!cudnnIsDenseC(h)) return "h is not dense row-major";
    if (!cudnnIsDenseC(hFinal)) return "hFinal is not dense row-major";

    // cudnnSetRNNDataDescriptor takes the lengths as a host array: admitted only through the central value-baked
    // gates and within [0, time] (cudnnRnnHostSeqLengths).
    if (maxTimeStep != nullptr) {
      const DataType lengthType = maxTimeStep->dataType();
      if (!(DataTypeUtils::isZ(lengthType) || DataTypeUtils::isR(lengthType)))
        return "maxTimeStep must be an integer or float vector";
      if (!maxTimeStep->isSameShape(maxTimeStepShape)) return "maxTimeStep has the wrong shape";
      std::vector<int> lengths;
      reason = cudnnRnnHostSeqLengths(call, region.seqLenInput, maxTimeStep, static_cast<int>(time),
                                      static_cast<int>(bS), lengths);
      if (!reason.empty()) return reason;
      // Native leaves hFinal of a zero-length sample at its initial state (h0's row, or zero); cuDNN does not
      // write that row, and restoring it after the vendor call would edit the vendor's result.
      if (std::find(lengths.begin(), lengths.end(), 0) != lengths.end())
        return "cuDNN Elman RNN does not write hFinal of a zero-length sample, where native keeps its initial state";
    }
    return "";
  }

  // capability() guarantees every precondition used here (roles, shapes, dtypes, dense buffers, the layout, and
  // batch-major data / maxTimeStep only on the v8 API).
  Status run(const kernelspec::ResolvedProgramCall &call, const std::vector<NDArray *> &inputs,
             const std::vector<NDArray *> &outputs, kernelspec::DelegationCallState &state) override {
    // The region capability() decoded for this call.
    const kernelspec::DenseRecurrenceRegion &region = elmanRnnRegion(call, state);
    if (!region.ok()) THROW_EXCEPTION(("cuDNN elman rnn: " + region.reason).c_str());
    CudnnElmanOperands o;
    const std::string bound = cudnnElmanOperands(region, inputs, outputs, o);
    if (!bound.empty()) THROW_EXCEPTION(("cuDNN elman rnn: " + bound).c_str());

    const bool timeMajor = region.dataFormat == kernelspec::DenseRecurrenceDataFormat::TNS;
    NDArray *x = o.x;
    const int time = static_cast<int>(timeMajor ? x->sizeAt(0) : x->sizeAt(1));
    const int bS = static_cast<int>(timeMajor ? x->sizeAt(1) : x->sizeAt(0));
    const int nIn = static_cast<int>(x->sizeAt(2));
    const int nU = static_cast<int>(o.Wx->sizeAt(1));
    auto contextPtr = x->getContext();

    // capability() admitted maxTimeStep only through the central value-baked gates
    std::vector<int> seqLengths;
    if (o.maxTimeStep != nullptr) {
      const std::string why = cudnnRnnHostSeqLengths(call, region.seqLenInput, o.maxTimeStep, time, bS, seqLengths);
      if (!why.empty()) THROW_EXCEPTION(("cuDNN elman rnn: " + why).c_str());
    }

#if CUDNN_VERSION >= CUDNN_NEW_RNN_API_VER
    const cudnnRNNDataLayout_t layout =
        timeMajor ? CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED : CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED;
#endif

#if CUDNN_VERSION < CUDNN_NEW_RNN_API_VER
    cudnn_elman_rnn_old(contextPtr, x, o.Wx, o.Wh, o.b, o.h0, o.h, o.hFinal, time, bS, nIn, nU);
#elif CUDNN_VERSION < 9000
    if (cudnnGetVersion() >= CUDNN_NEW_RNN_API_VER) {
      cudnn_elman_rnn_v8(contextPtr, layout, x, o.Wx, o.Wh, o.b, o.h0, o.maxTimeStep, seqLengths, o.h, o.hFinal,
                         time, bS, nIn, nU);
    } else {
      cudnn_elman_rnn_old(contextPtr, x, o.Wx, o.Wh, o.b, o.h0, o.h, o.hFinal, time, bS, nIn, nU);
    }
#else
    // cuDNN 9.0+ — old RNN API removed, always use v8
    cudnn_elman_rnn_v8(contextPtr, layout, x, o.Wx, o.Wh, o.b, o.h0, o.maxTimeStep, seqLengths, o.h, o.hFinal, time,
                       bS, nIn, nU);
#endif
    return Status::OK;
  }
};

}  // namespace

kernelspec::VendorPrimitive &cudnnElmanRnnPrimitive() {
  static CudnnElmanRnnPrimitive primitive;
  return primitive;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
