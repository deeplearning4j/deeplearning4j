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
// cuDNN-based tensor transformation operations
// Includes: identity/copy, silu
//
// No selu helper: native selu is x > 0 ? L * x : L * (A * sd_expm1(x)) with the TRUE expm1, relative-accurate at
// tiny |x|. cuDNN has no SELU mode; the former body ran CUDNN_ACTIVATION_ELU (documented as the naive
// alpha * (exp(x) - 1), which loses relative accuracy near 0: 1.19e-7 / |x| in float, wrong outright below 2^-25)
// and then cudnnScaleTensor -- two passes against the native single elementwise kernel, plus host descriptor setup,
// with no device fix-up short of a third kernel. It could neither match nor beat native and was removed.
//
// No legacy Neg helper: cudnnTransformTensor with alpha = -1 moves exactly the bytes the native
// transform kernel moves (one read, one write per element) and adds per-call descriptor setup on
// the host, so it can never beat the native kernel it would preempt.
//

#include <helpers/PointersManager.h>

#include "cudnnUtils.h"

#include <system/BackendNamespace.h>

#include <limits>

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
// Every helper here pairs input and output elements by coordinates: admit one floating dtype for both and layouts an
// elementwise cuDNN descriptor describes (dense row-major, or real strides up to rank 5).
static bool cudnnTransformOperandsUsable(Requirements& req, NDArray* input, NDArray* output) {
  const DataType type = input->dataType();
  return req.expectIn(makeInfoVariable(type, TYPE_MSG_INPUT0), {HALF, FLOAT32, DOUBLE}) &&
         req.expectEq(makeInfoVariable(type, TYPE_MSG_INPUT0), makeInfoVariable(output->dataType(), TYPE_MSG_OUTPUT0)) &&
         req.expectTrue(makeInfoVariable(cudnnElementwiseUsable({input, output}), "ELEMENTWISE_LAYOUT"),
                        "input and output share one shape and are dense row-major or describable by strides (rank <= 5)");
}

//////////////////////////////////////////////////////////////////////////
// Transform tensor: output = alpha * input + beta * output (with possible layout change)
static void transformTensorCUDNN(const LaunchContext* context, NDArray* input, NDArray* output,
                                  double alpha = 1.0, double beta = 0.0) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  CudnnTensor xDesc, yDesc;
  setCudnnElementwiseTensors({input, output}, {&xDesc, &yDesc});

  // Scaling parameters
  const float alpha32 = static_cast<float>(alpha), beta32 = static_cast<float>(beta);
  const double alpha64 = alpha, beta64 = beta;
  const void* pAlpha = input->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&alpha32) : reinterpret_cast<const void*>(&alpha64);
  const void* pBeta = input->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&beta32) : reinterpret_cast<const void*>(&beta64);

  NDArray::prepareSpecialUse({output}, {input});

  // Transform: y = alpha * x + beta * y
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnTransformTensor),
      cudnnTransformTensor(*handle, pAlpha, xDesc, input->specialBuffer(),
                           pBeta, yDesc, output->specialBuffer()));

  // Enqueued on the context (or capture) stream: registerSpecialUse orders
  // later device work, and every host read synchronizes that stream itself.
  NDArray::registerSpecialUse({output}, {input});
}

// Op macros below open SD_NS themselves (platform_boilerplate.h) — the
// file-level wrap must end before them or SD_NS nests inside itself.
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

//////////////////////////////////////////////////////////////////////////
// identity operation: output = input (copy)
PLATFORM_IMPL(identity, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  if (input->specialBuffer() == output->specialBuffer()) {
    return Status::OK;  // In-place, nothing to do
  }

  transformTensorCUDNN(block.launchContext(), input, output, 1.0, 0.0);

  return Status::OK;
}

PLATFORM_CHECK(identity, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  Requirements req("CUDNN IDENTITY OP");
  cudnnTransformOperandsUsable(req, input, output);

  req.logTheSuccess();
  return req;
}

// No abs or lrelu helpers: cuDNN has no native op for either, and the former lrelu entry was a
// copy placeholder behind an always-false CHECK.

//////////////////////////////////////////////////////////////////////////
// Swish activation: x * sigmoid(x) - cuDNN 8+ has this as CUDNN_ACTIVATION_SWISH
#if CUDNN_VERSION >= 8000
PLATFORM_IMPL(silu, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  auto handle = reinterpret_cast<cudnnHandle_t*>(block.launchContext()->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(block.launchContext()->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  CudnnTensor xDesc, yDesc;
  setCudnnElementwiseTensors({input, output}, {&xDesc, &yDesc});

  // silu(x) = x * sigmoid(x): swish with beta 1, set explicitly instead of relying on the descriptor default
  ActivationDesc actDesc;
  actDesc.set(CUDNN_ACTIVATION_SWISH, CUDNN_PROPAGATE_NAN, 1.0);
#if CUDNN_VERSION >= 8200
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetActivationDescriptorSwishBeta),
                          cudnnSetActivationDescriptorSwishBeta(actDesc, 1.0));
#endif

  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;
  const void* alpha = input->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&alpha32) : reinterpret_cast<const void*>(&alpha64);
  const void* beta = input->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&beta32) : reinterpret_cast<const void*>(&beta64);

  NDArray::prepareSpecialUse({output}, {input});

  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnActivationForward),
      cudnnActivationForward(*handle, actDesc, alpha, xDesc, input->specialBuffer(),
                             beta, yDesc, output->specialBuffer()));

  // Enqueued on the context (or capture) stream; registerSpecialUse orders later work.
  NDArray::registerSpecialUse({output}, {input});

  return Status::OK;
}

PLATFORM_CHECK(silu, ENGINE_CUDA) {
  if (block.width() != 1) return false;
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  Requirements req("CUDNN SWISH OP");
  cudnnTransformOperandsUsable(req, input, output);

  req.logTheSuccess();
  return req;
}
#endif

}  // namespace platforms
}  // namespace ops
}  // namespace sd
