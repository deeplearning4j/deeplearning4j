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
// cuDNN lrn_bp as the NORM/1 LOCAL_RESPONSE_BP delegation rows (ADR-0159): cudnnOps.cu registers
// cudnnLrnBackwardRows(). There is no hand helper here. Forward lrn is CudnnLrnPrimitive's LOCAL_RESPONSE row
// (cudnnPrimitives.cu); both rows declare approximateTranscendental (cuDNN's pow is a few ulp from native's
// libm), which the derived delegation helper enforces centrally.
//
// Native lrn normalises the LAST axis: z_i = x_i / (bias + alpha * sum_{|s-i|<=depth} x_s^2)^beta. cuDNN
// CROSS_CHANNEL_DIM1 computes y_i = x_i / (k + (alpha_cudnn / n) * sum x_s^2)^beta over the same window when
// n = 2*depth+1, so the last axis goes to descriptor slot 1 (setCudnnSoftmaxTensors) and alpha_cudnn is the
// region's central lrn_alpha_times_window (alpha * n).
//

#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/NormRegion.h>
#include <ops/declarable/helpers/lrn.h>

#include <string>
#include <vector>

#include "cudnnLrnPrimitives.h"
#include "cudnnUtils.h"
#include "cudnnVendorPrimitive.h"

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// LRN descriptor RAII wrapper
struct LRNDesc {
  MOVEONLY_DESC_FULL_IMPL(LRNDesc, LRNDescriptor)

  template <typename... Args>
  void set(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetLRNDescriptor),
                            cudnnSetLRNDescriptor(desc, std::forward<Args>(args)...));
  }
};

//////////////////////////////////////////////////////////////////////////
// cudnnLRNCrossChannelBackward needs the forward output y; it is computed into a dense scratch on the same
// vendor stream (no host sync) right before the backward call.
static void lrnBpCUDNN(LaunchContext* context, NDArray* input, NDArray* gradO, NDArray* gradI,
                       const unsigned int window, const double alphaTimesWindow, const double beta,
                       const double bias) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = vendorOpStream(context);
  CHECK_CUDNN_FAILURE(cudnnSetStream(*handle, stream));

  std::vector<LongType> outShape(static_cast<size_t>(input->rankOf()));
  for (int i = 0; i < input->rankOf(); ++i) outShape[i] = input->sizeAt(i);
  NDArray lrnOutput('c', outShape, input->dataType(), context);

  CudnnTensor x, y, dy, dx;
  setCudnnSoftmaxTensors({input, &lrnOutput, gradO, gradI}, {&x, &y, &dy, &dx}, input->rankOf() - 1);

  LRNDesc lrnDesc;
  lrnDesc.set(window, alphaTimesWindow, beta, bias);

  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;
  const void* ptrAlpha = cudnnScalingFactor(gradI->dataType(), alpha32, alpha64);
  const void* ptrBeta = cudnnScalingFactor(gradI->dataType(), beta32, beta64);

  NDArray::prepareSpecialUse({&lrnOutput}, {input});
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnLRNCrossChannelForward),
                          cudnnLRNCrossChannelForward(*handle, lrnDesc, CUDNN_LRN_CROSS_CHANNEL_DIM1, ptrAlpha, x,
                                                      input->specialBuffer(), ptrBeta, y,
                                                      lrnOutput.specialBuffer()));
  NDArray::registerSpecialUse({&lrnOutput}, {input});

  NDArray::prepareSpecialUse({gradI}, {input, gradO, &lrnOutput});
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnLRNCrossChannelBackward),
                          cudnnLRNCrossChannelBackward(*handle, lrnDesc, CUDNN_LRN_CROSS_CHANNEL_DIM1, ptrAlpha, y,
                                                       lrnOutput.specialBuffer(), dy, gradO->specialBuffer(), x,
                                                       input->specialBuffer(), ptrBeta, dx,
                                                       gradI->specialBuffer()));
  NDArray::registerSpecialUse({gradI}, {input, gradO, &lrnOutput});
}

// cudnnSetLRNDescriptor limits (cudnn_ops.h): CUDNN_LRN_MIN_N 1 <= n <= CUDNN_LRN_MAX_N 16,
// k >= CUDNN_LRN_MIN_K 1e-5, beta >= CUDNN_LRN_MIN_BETA 0.01. Anything else stays native.
static bool lrnBpCudnnParamsUsable(LongType window, double bias, double beta) {
  return window >= 1 && window <= 16 && bias >= 1e-5 && beta >= 0.01;
}

// The NORM/1 region of `call`, decoded once per call through its DelegationCallState.
static const kernelspec::NormRegion& lrnBackwardRegion(const kernelspec::ResolvedProgramCall& call,
                                                       kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::NormRegion>(
      call, [](const kernelspec::ResolvedProgramCall& r) { return kernelspec::decodeNormRegion(r); });
}

// NORM/1 LOCAL_RESPONSE_BP: inputs {x, gradO}, output {gradI}.
class CudnnLrnBackwardPrimitive final : public CudnnStatefulVendorPrimitive {
 public:
  const char* name() const override { return "cudnn.lrn_bp"; }

  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::NormRegion& region = lrnBackwardRegion(call, state);
    if (!region.ok()) return region.reason;
    return rejection(region, inputs, outputs);
  }

  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
             const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const kernelspec::NormRegion& region = lrnBackwardRegion(call, state);
    if (!region.ok()) THROW_EXCEPTION(("cuDNN lrn_bp run: " + region.reason).c_str());
    const std::string rejected = rejection(region, inputs, outputs);
    if (!rejected.empty()) THROW_EXCEPTION(("cuDNN lrn_bp run: " + rejected).c_str());
    NDArray* gradI = outputs[0];
    const LongType window = region.lrnDepthBefore + region.lrnDepthAfter + 1;
    lrnBpCUDNN(gradI->getContext(), inputs[0], inputs[1], gradI, static_cast<unsigned int>(window),
               region.lrnAlphaTimesWindow, region.lrnBeta, region.lrnBias);
    return Status::OK;
  }

 private:
  static std::string rejection(const kernelspec::NormRegion& region, const std::vector<NDArray*>& inputs,
                               const std::vector<NDArray*>& outputs) {
    if (region.kind != kernelspec::NormRegionKind::LOCAL_RESPONSE_BP)
      return "cuDNN lrn_bp has no entry for this norm_kind";
    if (inputs.size() != 2 || outputs.size() != 1) return "cuDNN lrn_bp needs x, gradO and one gradI";
    NDArray* x = inputs[0];
    NDArray* gradO = inputs[1];
    NDArray* gradI = outputs[0];
    if (x == nullptr || gradO == nullptr || gradI == nullptr) return "cuDNN lrn_bp: an operand is not bound";
    if (x->rankOf() != 4) return "cuDNN lrn_bp needs rank 4";
    if (!x->isSameShape(gradO) || !x->isSameShape(gradI)) return "cuDNN lrn_bp: x, gradO and gradI share one shape";
    // cudnnLRNCrossChannelBackward documents no in-place mode; a gradI that shares storage with x (lrn_bp is
    // inplaceable) or gradO stays on native, which handles the exact alias.
    if (helpers::lrnSharesStorage(*gradI, *x) || helpers::lrnSharesStorage(*gradI, *gradO))
      return "cuDNN lrn_bp needs a gradI distinct from x and gradO";
    // cuDNN's window is the centred n = 2*depth+1: an asymmetric native window (an even ONNX LRN size) has no
    // cuDNN form.
    if (region.lrnDepthBefore != region.lrnDepthAfter)
      return "cuDNN LRN has no asymmetric window (depthAfter != depthBefore)";
    const LongType window = region.lrnDepthBefore + region.lrnDepthAfter + 1;
    if (!lrnBpCudnnParamsUsable(window, region.lrnBias, region.lrnBeta))
      return "cuDNN LRN window/bias/beta outside cudnnSetLRNDescriptor's documented range";
    const std::string operands =
        cudnnOperandRejection("cuDNN lrn_bp", {x, gradO, gradI}, CudnnFamily::LRN_BACKWARD);
    if (!operands.empty()) return operands;
    return cudnnSoftmaxDescribable({x, gradO, gradI}, x->rankOf() - 1)
               ? std::string()
               : "cuDNN lrn_bp operands are not describable by one strided cuDNN tensor descriptor";
  }
};

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

namespace {
CudnnLrnBackwardPrimitive& cudnnLrnBackwardPrimitive() {
  static CudnnLrnBackwardPrimitive primitive;
  return primitive;
}
}  // namespace

// One row per CudnnFamily::LRN_BACKWARD storage type; the accumulator is NormContract's (the central
// DOUBLE_OR_FLOAT32 policy: HALF computes in FLOAT32, matching cuDNN's float scaling factors).
std::vector<kernelspec::DelegatedOp> cudnnLrnBackwardRows() {
  using kernelspec::delegate;
  using kernelspec::lrnBackwardRegionMapping;
  auto& primitive = cudnnLrnBackwardPrimitive();
  std::vector<kernelspec::DelegatedOp> rows;
  for (DataType storage : cudnnFamilyStorage(CudnnFamily::LRN_BACKWARD))
    rows.push_back(delegate(
        lrnBackwardRegionMapping("cudnn.lrn", "cudnn_lrn_bp", 1, storage,
                                 kernelspec::floatAccumulatorOf(storage, kernelspec::FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32)),
        primitive));
  return rows;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
