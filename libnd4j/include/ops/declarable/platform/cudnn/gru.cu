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
#include <graph/dispatch/DelegationBackend.h>
#include <graph/kernelspec/DenseRecurrenceRegionMapping.h>
#include <graph/kernelspec/RecurrentActivationIds.h>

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

// the gru op is a single-layer, unidirectional cell with 3 gates
constexpr int kGruNumLayers = 1;
constexpr int kGruGates = 3;

// cuDNN's GRU gate order r, i, h is native's r, u, c. Linear layer s is the row block s of Wx^T ([3*nOut, nIn]),
// linear layer 3 + s the row block s of Wh^T ([3*nOut, nOut]); the DOUBLE bias holds bW in blocks 0..2 and bR in
// blocks 3..5 (bR_r = bR_i = 0, bR_h = bRc). kernelspec::packDenseRecurrence* build both buffers.
static const kernelspec::DenseRecurrenceGateLayout &cudnnGruGateLayout() {
  static const kernelspec::DenseRecurrenceGateLayout layout{
      {0, 1, 2}, kernelspec::DenseRecurrenceMatrixOrientation::GATE_ROWS, kernelspec::DenseRecurrenceBiasLayout::DOUBLE};
  return layout;
}

static NDArray *cudnnGruPackedBias(NDArray *b, NDArray *bRc, NDArray *Wx) {
  return kernelspec::packDenseRecurrenceBias(
      b, bRc, Wx, kernelspec::denseRecurrenceNativeGates(kernelspec::DenseRecurrenceOpKind::GRU, false),
      cudnnGruGateLayout());
}

#if CUDNN_VERSION < 9000
// Old RNN API (cuDNN < 9.0) — removed APIs in cuDNN 9.0
static void cudnn_gru_old(LaunchContext *contextPtr, NDArray *x, NDArray *Wx, NDArray *Wh, NDArray *b, NDArray *bRc,
                          NDArray *hI, NDArray *h, int time, int bS, int nIn, int nOut) {
  sd_debug("cudnn gru api %s \n", "v6");

  cudnnHandle_t handle = *(reinterpret_cast<cudnnHandle_t *>(contextPtr->getCuDnnHandle()));
  auto stream = vendorOpStream(contextPtr);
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
                         cudnnComputeType(x->dataType()), nOut, kGruNumLayers, dropoutDesc);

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

  NDArray *WxP = kernelspec::packDenseRecurrenceWeights(Wx, cudnnGruGateLayout());
  NDArray *WhP = kernelspec::packDenseRecurrenceWeights(Wh, cudnnGruGateLayout());
  NDArray *biasP = cudnnGruPackedBias(b, bRc, Wx);
  const auto *wxData = reinterpret_cast<const uint8_t *>(WxP->specialBuffer());
  const auto *whData = reinterpret_cast<const uint8_t *>(WhP->specialBuffer());
  const auto *biasData = reinterpret_cast<const uint8_t *>(biasP->specialBuffer());
  const LongType wBlock = static_cast<LongType>(nOut) * nIn;
  const LongType rBlock = static_cast<LongType>(nOut) * nOut;
  for (int s = 0; s < kGruGates; ++s) {
    // linear layer s: W gate block with bias bW (packed block s)
    copyRnnLinLayerLegacy(handle, rnnDesc, 0, xDescList.get(0), wDesc, weightsSpace, s,
                          wxData + s * wBlock * dataTypeSize, wBlock, biasData + s * nOut * dataTypeSize, nOut,
                          dataTypeSize, stream);
    // linear layer 3 + s: R gate block with bias bR (packed block 3 + s)
    copyRnnLinLayerLegacy(handle, rnnDesc, 0, xDescList.get(0), wDesc, weightsSpace, kGruGates + s,
                          whData + s * rBlock * dataTypeSize, rBlock,
                          biasData + (kGruGates + s) * nOut * dataTypeSize, nOut, dataTypeSize, stream);
  }

  // hy is not requested (nullptr): the gru op only outputs the full sequence
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnRNNForwardInference),
      cudnnRNNForwardInference(handle, rnnDesc, time, xDescList.getDescriptors(), x->specialBuffer(), hDesc,
                               hI->specialBuffer(), nullptr, nullptr, wDesc, weightsSpace,
                               yDescList.getDescriptors(), h->specialBuffer(), hDesc, nullptr, nullptr, nullptr,
                               workSpace, workSpaceSizeInBytes));

  NDArray::registerSpecialUse({h}, {x, Wx, Wh, b, bRc, hI, WxP, WhP, biasP});
  delete WxP;
  delete WhP;
  delete biasP;
}
#endif  // CUDNN_VERSION < 9000

#if CUDNN_VERSION >= CUDNN_NEW_RNN_API_VER
// New RNN API (cuDNN 8.0.1+), sequence-major [time, bS, n] data
static void cudnn_gru_v8(LaunchContext *contextPtr, NDArray *x, NDArray *Wx, NDArray *Wh, NDArray *b, NDArray *bRc,
                         NDArray *hI, NDArray *h, int time, int bS, int nIn, int nOut) {
  sd_debug("cudnn gru api %s \n", "v8");

  cudnnHandle_t handle = *(reinterpret_cast<cudnnHandle_t *>(contextPtr->getCuDnnHandle()));
  auto stream = vendorOpStream(contextPtr);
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
              cudnnType, cudnnComputeType(x->dataType()), cudnnStrictMathType(), nIn, nOut, nOut, kGruNumLayers,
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

  NDArray *WxP = kernelspec::packDenseRecurrenceWeights(Wx, cudnnGruGateLayout());
  NDArray *WhP = kernelspec::packDenseRecurrenceWeights(Wh, cudnnGruGateLayout());
  NDArray *biasP = cudnnGruPackedBias(b, bRc, Wx);
  const auto *wxData = reinterpret_cast<const uint8_t *>(WxP->specialBuffer());
  const auto *whData = reinterpret_cast<const uint8_t *>(WhP->specialBuffer());
  const auto *biasData = reinterpret_cast<const uint8_t *>(biasP->specialBuffer());
  const LongType wBlock = static_cast<LongType>(nOut) * nIn;
  const LongType rBlock = static_cast<LongType>(nOut) * nOut;
  for (int s = 0; s < kGruGates; ++s) {
    // linear layer s: W gate block with bias bW (packed block s)
    copyRnnLinLayerV8(handle, rnnDesc, 0, weightsSize, weightsSpace, s, wxData + s * wBlock * dataTypeSize, wBlock,
                      biasData + s * nOut * dataTypeSize, nOut, dataTypeSize, stream);
    // linear layer 3 + s: R gate block with bias bR (packed block 3 + s)
    copyRnnLinLayerV8(handle, rnnDesc, 0, weightsSize, weightsSpace, kGruGates + s, whData + s * rBlock * dataTypeSize,
                      rBlock, biasData + (kGruGates + s) * nOut * dataTypeSize, nOut, dataTypeSize, stream);
  }

  // hy is not requested (nullptr): the gru op only outputs the full sequence
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnRNNForward),
      cudnnRNNForward(handle, rnnDesc, CUDNN_FWD_MODE_INFERENCE,
                      reinterpret_cast<const int32_t *>(devSeqLengths.specialBuffer()), xDataDesc, x->specialBuffer(),
                      yDataDesc, h->specialBuffer(), hDesc, hI->specialBuffer(), nullptr, nullptr, nullptr, nullptr,
                      weightsSize, weightsSpace, workSpaceSizeInBytes, workSpace, 0, nullptr));

  NDArray::registerSpecialUse({h}, {x, Wx, Wh, b, bRc, hI, &devSeqLengths, WxP, WhP, biasP});
  delete WxP;
  delete WhP;
  delete biasP;
}
#endif  // CUDNN_VERSION >= CUDNN_NEW_RNN_API_VER

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

//////////////////////////////////////////////////////////////////////////
// ADR-0159 item E: derived delegation. The vendor-call bodies above (cudnn_gru_old, cudnn_gru_v8 and
// the CUDNN_VERSION branching in run()) are unchanged; only the parameter glue is new. Operand roles, activations,
// clip and linearBeforeReset come from kernelspec::decodeDenseRecurrenceRegion(call), never from a B_ARG / width
// decode or a graph::Context. capability() is the deleted PLATFORM_CHECK(gru, ENGINE_CUDA); run() the deleted
// PLATFORM_IMPL.
namespace {

struct CudnnGruOperands {
  NDArray *x = nullptr, *hI = nullptr, *Wx = nullptr, *Wh = nullptr, *b = nullptr, *bRc = nullptr, *h = nullptr;
};

std::string cudnnGruOperands(const kernelspec::DenseRecurrenceRegion &region, const std::vector<NDArray *> &inputs,
                             const std::vector<NDArray *> &outputs, CudnnGruOperands &o) {
  const auto bind = [](const std::vector<NDArray *> &arrays, int role, NDArray *&slot) {
    if (role < 0) return true;
    if (static_cast<size_t>(role) >= arrays.size() || arrays[static_cast<size_t>(role)] == nullptr) return false;
    slot = arrays[static_cast<size_t>(role)];
    return true;
  };
  if (region.xInput < 0 || region.hIInput < 0 || region.wxInput < 0 || region.whInput < 0 || region.bInput < 0 ||
      region.hOutput < 0)
    return "the gru region names no x / hI / Wx / Wh / b operand or no h output";
  if (!bind(inputs, region.xInput, o.x) || !bind(inputs, region.hIInput, o.hI) || !bind(inputs, region.wxInput, o.Wx) ||
      !bind(inputs, region.whInput, o.Wh) || !bind(inputs, region.bInput, o.b) ||
      !bind(inputs, region.bRcInput, o.bRc) || !bind(outputs, region.hOutput, o.h))
    return "a gru operand role lies outside the call";
  return "";
}

// The DENSE_RECURRENCE/1 region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::DenseRecurrenceRegion &gruRegion(const kernelspec::ResolvedProgramCall &call,
                                                   kernelspec::DelegationCallState &state) {
  return state.region<kernelspec::DenseRecurrenceRegion>(
      call, [](const kernelspec::ResolvedProgramCall &c) { return kernelspec::decodeDenseRecurrenceRegion(c); });
}

class CudnnGruPrimitive final : public CudnnStatefulVendorPrimitive {
 public:
  const char *name() const override { return "cudnn.gru"; }
  std::vector<const char *> attributeReads(const kernelspec::ProgramApiMapping &) const override {
    return kernelspec::denseRecurrenceAttributeReads();
  }

  // Admits only what run() computes exactly like native gruTimeLoop:
  //   * x, hI, Wx, Wh, b, and optionally the recurrent cell bias bRc; no sequence lengths (cuDNN's GRU here always
  //     runs the full sequence) and the default activations -- sigmoid gates, tanh candidate, no clip (gru's clip
  //     sentinel is < 0 for absent);
  //   * linearBeforeReset true: cuDNN CUDNN_GRU is linear-before-reset only, so reset-before-linear runs natively;
  //   * the native shape contract (hI [bS, nOut], Wx [nIn, 3nOut], Wh [nOut, 3nOut], b [3nOut], bRc [nOut],
  //     h [time, bS, nOut]);
  //   * one dtype for every array, in cudnnFamilyStorage(CudnnFamily::DENSE_RECURRENCE);
  //   * x, hI, b, bRc and h dense row-major: x/h go through cudnnSetRNNDataDescriptor / per-step packed descriptors,
  //     hI through the packed hx descriptor, b is addressed by gate offsets and bRc is copied whole as the layer-5
  //     recurrent bias. Wx and Wh are transposed into fresh c-order copies, so any layout is accepted for them;
  //   * every dimension within int (cuDNN descriptors are int).
  std::string capability(const kernelspec::ResolvedProgramCall &call, const std::vector<NDArray *> &inputs,
                         const std::vector<NDArray *> &outputs, kernelspec::DelegationCallState &state) const override {
    const kernelspec::DenseRecurrenceRegion &region = gruRegion(call, state);
    if (!region.ok()) return region.reason;
    if (region.op != kernelspec::DenseRecurrenceOpKind::GRU) return "not a gru region";
    if (region.seqLenInput >= 0) return "cuDNN GRU does not implement native gru's sequence lengths";
    constexpr int sigmoidAct = kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::SIGMOID);
    constexpr int tanhAct = kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::TANH);
    if (region.gateAct != sigmoidAct || region.cellAct != tanhAct)
      return "cuDNN GRU requires sigmoid gate and tanh candidate activations";
    if (region.clipValue >= 0.0) return "cuDNN GRU has no clip parameter";
    if (!region.linearBeforeReset) return "cuDNN has no reset-before-linear GRU";
    CudnnGruOperands o;
    std::string reason = cudnnGruOperands(region, inputs, outputs, o);
    if (!reason.empty()) return reason;

    NDArray *x = o.x, *hI = o.hI, *Wx = o.Wx, *Wh = o.Wh, *b = o.b, *bRc = o.bRc, *h = o.h;
    if (x->isEmpty()) return "x is empty";
    if (hI->isEmpty()) return "hI is empty";
    if (x->rankOf() != 3) return "x must be rank 3";
    if (hI->rankOf() != 2) return "hI must be rank 2";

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

    // Central cuDNN operand admission over every operand that must share x's dtype (bRc is the only optional one;
    // an absent entry is not a rejection, so it is filtered out before admission).
    std::vector<NDArray *> typedOperands = {x, hI, Wx, Wh, b, h};
    if (bRc != nullptr) typedOperands.push_back(bRc);
    reason = cudnnOperandRejection("cuDNN gru", typedOperands, CudnnFamily::DENSE_RECURRENCE);
    if (!reason.empty()) return reason;
    if (!hI->isSameShape(hIShape)) return "hI has the wrong shape";
    if (!Wx->isSameShape(wxShape)) return "Wx has the wrong shape";
    if (!Wh->isSameShape(whShape)) return "Wh has the wrong shape";
    if (!b->isSameShape(bShape)) return "b has the wrong shape";
    if (!h->isSameShape(hShape)) return "h has the wrong shape";
    if (!(time <= intMax && bS <= intMax && nIn <= intMax && 3 * nOut <= intMax && bS * nIn <= intMax &&
          bS * nOut <= intMax))
      return "a dimension does not fit a cuDNN int";
    if (!cudnnIsDenseC(x)) return "x is not dense row-major";
    if (!cudnnIsDenseC(hI)) return "hI is not dense row-major";
    if (!cudnnIsDenseC(b)) return "b is not dense row-major";
    if (!cudnnIsDenseC(h)) return "h is not dense row-major";
    if (bRc != nullptr && !bRc->isSameShape(bRcShape)) return "bRc has the wrong shape";
    if (bRc != nullptr && !cudnnIsDenseC(bRc)) return "bRc is not dense row-major";
    return "";
  }

  // capability() guarantees every precondition used here.
  Status run(const kernelspec::ResolvedProgramCall &call, const std::vector<NDArray *> &inputs,
             const std::vector<NDArray *> &outputs, kernelspec::DelegationCallState &state) override {
    // The region capability() decoded for this call.
    const kernelspec::DenseRecurrenceRegion &region = gruRegion(call, state);
    if (!region.ok()) THROW_EXCEPTION(("cuDNN gru: " + region.reason).c_str());
    CudnnGruOperands o;
    const std::string bound = cudnnGruOperands(region, inputs, outputs, o);
    if (!bound.empty()) THROW_EXCEPTION(("cuDNN gru: " + bound).c_str());

    NDArray *x = o.x;      // input [time, bS, nIn]
    NDArray *hI = o.hI;    // initial cell output (at time step = 0) [bS, nOut]
    NDArray *Wx = o.Wx;    // input-to-hidden weights, [nIn, 3*nOut]
    NDArray *Wh = o.Wh;    // hidden-to-hidden weights, [nOut, 3*nOut]
    NDArray *b = o.b;      // biases, [3*nOut]
    NDArray *bRc = o.bRc;  // optional recurrent cell bias, [nOut]

    auto h = o.h;  // cell outputs [time, bS, nOut]

    const int time = static_cast<int>(x->sizeAt(0));
    const int bS = static_cast<int>(x->sizeAt(1));
    const int nIn = static_cast<int>(x->sizeAt(2));
    const int nOut = static_cast<int>(hI->sizeAt(1));

    auto contextPtr = x->getContext();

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
};

}  // namespace

kernelspec::VendorPrimitive &cudnnGruPrimitive() {
  static CudnnGruPrimitive primitive;
  return primitive;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
