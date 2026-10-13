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
// cuDNN activation helpers. Each CHECK admits only what cudnnActivationForward/Backward computes exactly as the native
// op: one floating dtype for every operand, layouts a cuDNN tensor descriptor can describe (cudnnElementwiseUsable),
// and the native op's own parameters mapped onto the cuDNN mode (relu threshold 0; elu_bp with alpha 1). NaN inputs
// agree: native relu (x < 0 ? 0 : x), sigmoid, tanh and the elu derivative all return NaN for NaN, as
// CUDNN_PROPAGATE_NAN does.
//
// No elu forward helper: native elu is x >= 0 ? x : alpha * sd_expm1(x) with the TRUE expm1 (relative-accurate at
// tiny |x|). cuDNN documents CUDNN_ACTIVATION_ELU only as alpha * (exp(x) - 1) and neither its formula's rounding
// nor its accuracy near 0, where the naive form loses relative accuracy (1.19e-7 / |x| in float, i.e. > 1e-6
// below |x| ~ 0.1 and wrong outright below 2^-25); there is no device fix-up without a second kernel, and the
// native op is already one memory-bound elementwise kernel, so a helper could neither match nor beat it. elu_bp
// stays: its derivative alpha * e^x (= y + alpha for x < 0) is ~alpha near 0 and has no cancellation.
//
// No relu6 helper: native relu6 is RELU6 = (relu < 6 ? relu : 6), so relu6(NaN) == 6, while
// CUDNN_ACTIVATION_CLIPPED_RELU returns NaN under CUDNN_PROPAGATE_NAN and documents no NaN result for
// CUDNN_NOT_PROPAGATE_NAN; a CHECK cannot see the data, and the native op is already one scalar kernel.
//
// No relu_bp / relu6_bp helpers: native selects (relu_bp: x > 0 ? gradO : 0; relu6_bp: 0 < x < 6 ? gradO : 0, so
// 0 at both kinks and +0 -- never NaN -- for a non-finite gradO where x is gated off). cudnnActivationBackward
// documents neither the kink values nor whether it selects or multiplies, and a CHECK cannot see the data, so
// neither op can be admitted.
//

#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/platform_boilerplate.h>

#include "cudnnUtils.h"

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// Activation descriptor RAII wrapper
struct ActivationDesc {
  MOVEONLY_DESC_FULL_IMPL(ActivationDesc, ActivationDescriptor)

  template <typename... Args>
  void set(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetActivationDescriptor),
                            cudnnSetActivationDescriptor(desc, std::forward<Args>(args)...));
  }
};

//////////////////////////////////////////////////////////////////////////
static bool activationTypeSupported(DataType type) { return type == HALF || type == FLOAT32 || type == DOUBLE; }

// one floating dtype for every operand (cuDNN activation requires x and y, dy and dx to share it) and layouts
// describable by an elementwise cuDNN tensor descriptor
static bool activationOperandsUsable(Requirements& req, const std::vector<NDArray*>& arrays) {
  const DataType type = arrays[0]->dataType();
  bool sameType = true;
  for (auto array : arrays) sameType = sameType && array->dataType() == type;
  return req.expectTrue(makeInfoVariable(activationTypeSupported(type), TYPE_MSG_INPUT0), "HALF, FLOAT32 or DOUBLE") &&
         req.expectTrue(makeInfoVariable(sameType, "SAME_DTYPE"), "every operand has the input's dtype") &&
         req.expectTrue(makeInfoVariable(cudnnElementwiseUsable(arrays), "ELEMENTWISE_LAYOUT"),
                        "operands share one shape and are dense row-major or describable by strides (rank <= 5)");
}

static const void* activationScale(NDArray* array, const float& v32, const double& v64) {
  return array->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&v32) : reinterpret_cast<const void*>(&v64);
}

//////////////////////////////////////////////////////////////////////////
static void activationCUDNN(const LaunchContext* context, NDArray* input, NDArray* output,
                            cudnnActivationMode_t mode, double coef = 0.0) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE(cudnnSetStream(*handle, stream));

  CudnnTensor x, z;
  setCudnnElementwiseTensors({input, output}, {&x, &z});

  ActivationDesc actDesc;
  actDesc.set(mode, CUDNN_PROPAGATE_NAN, coef);

  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;

  NDArray::prepareSpecialUse({output}, {input});
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnActivationForward),
      cudnnActivationForward(*handle, actDesc, activationScale(output, alpha32, alpha64), x, input->specialBuffer(),
                             activationScale(output, beta32, beta64), z, output->specialBuffer()));
  // enqueued on the context (or capture) stream; registerSpecialUse orders later work and host reads sync themselves
  NDArray::registerSpecialUse({output}, {input});
}

//////////////////////////////////////////////////////////////////////////
// gradI = d activation(input) * gradO. cuDNN's backward reads the forward output y, recomputed here into a dense
// buffer of the input's shape.
static void activationBpCUDNN(const LaunchContext* context, NDArray* input, NDArray* gradO, NDArray* gradI,
                              cudnnActivationMode_t mode, double coef = 0.0) {
  std::vector<LongType> yShape;
  for (int i = 0; i < input->rankOf(); ++i) yShape.push_back(input->sizeAt(i));
  NDArray y('c', yShape, input->dataType(), input->getContext());
  activationCUDNN(context, input, &y, mode, coef);

  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE(cudnnSetStream(*handle, stream));

  CudnnTensor xDesc, yDesc, dyDesc, dxDesc;
  setCudnnElementwiseTensors({input, &y, gradO, gradI}, {&xDesc, &yDesc, &dyDesc, &dxDesc});

  ActivationDesc actDesc;
  actDesc.set(mode, CUDNN_PROPAGATE_NAN, coef);

  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;

  NDArray::prepareSpecialUse({gradI}, {input, &y, gradO});
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnActivationBackward),
      cudnnActivationBackward(*handle, actDesc, activationScale(gradI, alpha32, alpha64), yDesc, y.specialBuffer(),
                              dyDesc, gradO->specialBuffer(), xDesc, input->specialBuffer(),
                              activationScale(gradI, beta32, beta64), dxDesc, gradI->specialBuffer()));
  NDArray::registerSpecialUse({gradI}, {input, &y, gradO});
}

// Op macros below open SD_NS themselves (platform_boilerplate.h) — the
// file-level wrap must end before them or SD_NS nests inside itself.
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

//////////////////////////////////////////////////////////////////////////
// RELU: native output = max(x, threshold), threshold = T_ARG(0) (0 when absent); CUDNN_ACTIVATION_RELU is max(x, 0)
//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(relu, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  activationCUDNN(block.launchContext(), input, output, CUDNN_ACTIVATION_RELU);

  return Status::OK;
}

PLATFORM_CHECK(relu, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);
  const double threshold = block.numT() > 0 ? T_ARG(0) : 0.0;

  Requirements req("CUDNN RELU OP");
  req.expectTrue(makeInfoVariable(threshold == 0.0, "THRESHOLD_IS_0"), "cuDNN ReLU clamps at 0 only") &&
      activationOperandsUsable(req, {input, output});

  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
// SIGMOID
//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(sigmoid, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  activationCUDNN(block.launchContext(), input, output, CUDNN_ACTIVATION_SIGMOID);

  return Status::OK;
}

PLATFORM_CHECK(sigmoid, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  Requirements req("CUDNN SIGMOID OP");
  activationOperandsUsable(req, {input, output});

  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
// TANH
//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(tanh, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  activationCUDNN(block.launchContext(), input, output, CUDNN_ACTIVATION_TANH);

  return Status::OK;
}

PLATFORM_CHECK(tanh, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  Requirements req("CUDNN TANH OP");
  activationOperandsUsable(req, {input, output});

  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
// SIGMOID_BP: native gradI = sigmoid(x) * (1 - sigmoid(x)) * gradO
//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(sigmoid_bp, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto gradO = INPUT_VARIABLE(1);
  auto gradI = OUTPUT_VARIABLE(0);

  activationBpCUDNN(block.launchContext(), input, gradO, gradI, CUDNN_ACTIVATION_SIGMOID);

  return Status::OK;
}

PLATFORM_CHECK(sigmoid_bp, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto gradO = INPUT_VARIABLE(1);
  auto gradI = OUTPUT_VARIABLE(0);

  Requirements req("CUDNN SIGMOID_BP OP");
  activationOperandsUsable(req, {input, gradO, gradI});

  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
// TANH_BP: native gradI = (1 - tanh(x)^2) * gradO
//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(tanh_bp, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto gradO = INPUT_VARIABLE(1);
  auto gradI = OUTPUT_VARIABLE(0);

  activationBpCUDNN(block.launchContext(), input, gradO, gradI, CUDNN_ACTIVATION_TANH);

  return Status::OK;
}

PLATFORM_CHECK(tanh_bp, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto gradO = INPUT_VARIABLE(1);
  auto gradI = OUTPUT_VARIABLE(0);

  Requirements req("CUDNN TANH_BP OP");
  activationOperandsUsable(req, {input, gradO, gradI});

  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
// ELU_BP: native gradI = sd_eluderivative(x, alpha) * gradO, derivative = x >= 0 ? 1 : alpha * exp(x). cuDNN's
// value at x == 0 (the kink) is undocumented; with alpha == 1 both one-sided derivatives are 1, so every convention
// agrees with native there.
//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(elu_bp, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto gradO = INPUT_VARIABLE(1);
  auto gradI = OUTPUT_VARIABLE(0);

  activationBpCUDNN(block.launchContext(), input, gradO, gradI, CUDNN_ACTIVATION_ELU, 1.0);

  return Status::OK;
}

PLATFORM_CHECK(elu_bp, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto gradO = INPUT_VARIABLE(1);
  auto gradI = OUTPUT_VARIABLE(0);
  const double alpha = block.numT() > 0 ? T_ARG(0) : 1.0;

  Requirements req("CUDNN ELU_BP OP");
  req.expectTrue(makeInfoVariable(alpha == 1.0, "ALPHA_IS_1"), "derivative at x == 0 matches native only for alpha 1") &&
      activationOperandsUsable(req, {input, gradO, gradI});

  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
