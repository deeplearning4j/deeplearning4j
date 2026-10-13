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

#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/helpers/lrn.h>
#include <system/platform_boilerplate.h>

#include "cudnnUtils.h"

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
static void lrnCUDNN(const LaunchContext* context, NDArray* input, NDArray* output,
                     const int depth, const double bias, const double alpha, const double beta) {
  // Native lrn (helpers/cuda/lrn.cu) normalises along the LAST axis (NHWC channels):
  //   z_i = x_i / (bias + alpha * sum_{|s-i|<=depth} x_s^2)^beta
  // cuDNN CROSS_CHANNEL_DIM1 normalises along descriptor slot 1 and computes
  //   y_i = x_i / (k + (alpha_cudnn / n) * sum x_s^2)^beta  over the same window when n = 2*depth+1 (odd).
  // So the last axis goes to slot 1 and alpha_cudnn = alpha * n.

  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE(cudnnSetStream(*handle, stream));

  const unsigned int lrnN = 2 * depth + 1;
  const double lrnAlpha = alpha * static_cast<double>(lrnN);
  const double lrnBeta = beta;
  const double lrnK = bias;

  // normalised axis (rank-1) in slot C; dense arrays collapse, others keep their real strides
  CudnnTensor x, y;
  setCudnnSoftmaxTensors({input, output}, {&x, &y}, input->rankOf() - 1);

  // Set up LRN descriptor
  LRNDesc lrnDesc;
  lrnDesc.set(lrnN, lrnAlpha, lrnBeta, lrnK);

  // Scaling factors
  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;
  const void* ptrAlpha = output->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&alpha32) : reinterpret_cast<const void*>(&alpha64);
  const void* ptrBeta = output->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&beta32) : reinterpret_cast<const void*>(&beta64);

  NDArray::prepareSpecialUse({output}, {input});

  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnLRNCrossChannelForward),
      cudnnLRNCrossChannelForward(*handle, lrnDesc, CUDNN_LRN_CROSS_CHANNEL_DIM1,
                                  ptrAlpha, x, input->specialBuffer(),
                                  ptrBeta, y, output->specialBuffer()));


  NDArray::registerSpecialUse({output}, {input});
}

//////////////////////////////////////////////////////////////////////////
static void lrnBpCUDNN(const LaunchContext* context, NDArray* input, NDArray* gradO,
                       NDArray* gradI, const int depth, const double bias,
                       const double alpha, const double beta) {
  // cuDNN LRN backward

  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE(cudnnSetStream(*handle, stream));

  // same axis mapping and alpha scaling as lrnCUDNN
  const unsigned int lrnN = 2 * depth + 1;
  const double lrnAlpha = alpha * static_cast<double>(lrnN);
  const double lrnBeta = beta;
  const double lrnK = bias;

  // cuDNN backward needs the forward output y; computed into a dense scratch on the same stream (no host sync)
  std::vector<LongType> outShape(static_cast<size_t>(input->rankOf()));
  for (int i = 0; i < input->rankOf(); ++i) outShape[i] = input->sizeAt(i);
  NDArray lrnOutput('c', outShape, input->dataType(), const_cast<LaunchContext*>(context));

  CudnnTensor x, y, dy, dx;
  setCudnnSoftmaxTensors({input, &lrnOutput, gradO, gradI}, {&x, &y, &dy, &dx}, input->rankOf() - 1);

  // Set up LRN descriptor
  LRNDesc lrnDesc;
  lrnDesc.set(lrnN, lrnAlpha, lrnBeta, lrnK);

  // Scaling factors
  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;
  const void* ptrAlpha = gradI->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&alpha32) : reinterpret_cast<const void*>(&alpha64);
  const void* ptrBeta = gradI->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&beta32) : reinterpret_cast<const void*>(&beta64);

  NDArray::prepareSpecialUse({&lrnOutput}, {input});

  // First, run forward pass to get output (needed for backward)
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnLRNCrossChannelForward),
      cudnnLRNCrossChannelForward(*handle, lrnDesc, CUDNN_LRN_CROSS_CHANNEL_DIM1,
                                  ptrAlpha, x, input->specialBuffer(),
                                  ptrBeta, y, lrnOutput.specialBuffer()));

  NDArray::registerSpecialUse({&lrnOutput}, {input});

  NDArray::prepareSpecialUse({gradI}, {input, gradO, &lrnOutput});

  // Now run backward pass
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnLRNCrossChannelBackward),
      cudnnLRNCrossChannelBackward(*handle, lrnDesc, CUDNN_LRN_CROSS_CHANNEL_DIM1,
                                   ptrAlpha, y, lrnOutput.specialBuffer(),
                                   dy, gradO->specialBuffer(),
                                   x, input->specialBuffer(),
                                   ptrBeta, dx, gradI->specialBuffer()));


  NDArray::registerSpecialUse({gradI}, {input, gradO, &lrnOutput});
}

// cudnnSetLRNDescriptor limits (cudnn_ops.h): CUDNN_LRN_MIN_N 1 <= n <= CUDNN_LRN_MAX_N 16,
// k >= CUDNN_LRN_MIN_K 1e-5, beta >= CUDNN_LRN_MIN_BETA 0.01. Anything else stays native.
// cuDNN's window is the centred n = 2 * depth + 1; the asymmetric native window (INT_ARG(1) depthAfter !=
// INT_ARG(0) depthBefore, e.g. an even ONNX LRN size) has no cuDNN form and is rejected by the CHECKs below.
static bool lrnCudnnParamsUsable(sd::graph::Context& block) {
  if (block.getTArguments()->size() < 3 || block.getIArguments()->size() < 1) return false;
  if (block.getIArguments()->size() > 2) return false;
  const LongType depth = block.getIArguments()->at(0);
  const double bias = block.getTArguments()->at(0);
  const double beta = block.getTArguments()->at(2);
  return depth >= 0 && 2 * depth + 1 <= 16 && bias >= 1e-5 && beta >= 0.01;
}

// Op macros below open SD_NS themselves (platform_boilerplate.h) — the
// file-level wrap must end before them or SD_NS nests inside itself.
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(lrn, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() == 4, 0,
               "LRN CUDNN OP: Input rank of 4 expected, but got %i instead", input->rankOf());

  const double bias = T_ARG(0);
  const double alpha = T_ARG(1);
  const double beta = T_ARG(2);
  const int depth = INT_ARG(0);

  lrnCUDNN(block.launchContext(), input, output, depth, bias, alpha, beta);

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(lrn, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  // cudnnLRNCrossChannelForward documents no in-place mode, so an output sharing storage with the input (lrn is
  // inplaceable, and views can overlap) stays on native, which handles both the exact alias and overlap.
  Requirements req("CUDNN LRN OP");
  req.expectTrue(makeInfoVariable(helpers::lrnWindowIsSymmetric(block), "LRN_SYMMETRIC_WINDOW"),
                 "cuDNN LRN has no asymmetric window (depthAfter != depthBefore)") &&
      req.expectTrue(makeInfoVariable(!helpers::lrnSharesStorage(*output, *input), "LRN_OUTPUT_DISTINCT"),
                     "output does not share storage with input") &&
      req.expectEq(makeInfoVariable(lrnCudnnParamsUsable(block), "LRN_PARAMS"), true) &&
      req.expectIn(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT0), {HALF, FLOAT32, DOUBLE}) &&
      req.expectEq(makeInfoVariable(output->dataType(), TYPE_MSG_OUTPUT0),
                   makeInfoVariable(input->dataType(), TYPE_MSG_INPUT0)) &&
      req.expectEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), 4) &&
      req.expectTrue(makeInfoVariable(cudnnSoftmaxDescribable({input, output}, input->rankOf() - 1), "LRN_LAYOUT"),
                     "same shape, representable strides");

  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(lrn_bp, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto gradO = INPUT_VARIABLE(1);
  auto gradI = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() == 4, 0,
               "LRN_BP CUDNN OP: Input rank of 4 expected, but got %i instead", input->rankOf());
  REQUIRE_TRUE(input->isSameShape(gradO), 0,
               "LRN_BP CUDNN OP: Both input and grad_output should have the same shape!");

  const double bias = T_ARG(0);
  const double alpha = T_ARG(1);
  const double beta = T_ARG(2);
  const int depth = INT_ARG(0);

  lrnBpCUDNN(block.launchContext(), input, gradO, gradI, depth, bias, alpha, beta);

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(lrn_bp, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto gradO = INPUT_VARIABLE(1);
  auto gradI = OUTPUT_VARIABLE(0);

  // cudnnLRNCrossChannelBackward computes the true vector-Jacobian product, which is what native lrn_bp
  // (helpers/cpu/lrn.cpp, helpers/cuda/lrn.cu) computes. It documents no in-place mode, so a gradI that shares
  // storage with input (lrn_bp is inplaceable) or gradO stays on native, which handles the exact alias.
  const bool gradIDistinct = !helpers::lrnSharesStorage(*gradI, *input) && !helpers::lrnSharesStorage(*gradI, *gradO);

  Requirements req("CUDNN LRN_BP OP");
  req.expectTrue(makeInfoVariable(helpers::lrnWindowIsSymmetric(block), "LRN_SYMMETRIC_WINDOW"),
                 "cuDNN LRN has no asymmetric window (depthAfter != depthBefore)") &&
      req.expectTrue(makeInfoVariable(gradIDistinct, "GRADI_DISTINCT"), "gradI shares no storage with input or gradO") &&
      req.expectEq(makeInfoVariable(lrnCudnnParamsUsable(block), "LRN_PARAMS"), true) &&
      req.expectIn(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT0), {HALF, FLOAT32, DOUBLE}) &&
      req.expectEq(makeInfoVariable(gradO->dataType(), TYPE_MSG_INPUT1),
                   makeInfoVariable(input->dataType(), TYPE_MSG_INPUT0)) &&
      req.expectEq(makeInfoVariable(gradI->dataType(), TYPE_MSG_OUTPUT0),
                   makeInfoVariable(input->dataType(), TYPE_MSG_INPUT0)) &&
      req.expectEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), 4) &&
      req.expectTrue(
          makeInfoVariable(cudnnSoftmaxDescribable({input, gradO, gradI}, input->rankOf() - 1), "LRN_LAYOUT"),
          "same shape, representable strides");

  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
