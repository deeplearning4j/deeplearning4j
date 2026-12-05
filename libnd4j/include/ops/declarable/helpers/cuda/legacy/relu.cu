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
//  @author GS <sgazeos@gmail.com>
//
#include <array/NDArrayFactory.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <ops/declarable/helpers/activation_gradients.h>
#include <ops/declarable/helpers/activations.h>
#include <ops/declarable/helpers/cuda/elementwise_grad.cuh>
#include <ops/declarable/helpers/legacy_helpers.h>
#include <ops/ops.h>
#include <system/op_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

////////////////////////////////////////////////////////////////////////
template <typename T>
static SD_KERNEL void thresholdReluCuda(const T* x, const LongType* xShapeInfo, T* z, const LongType* zShapeInfo,
                                        T theta) {
  const auto rank = shape::rank(xShapeInfo);
  const auto xShape = shape::shapeOf(xShapeInfo);
  const auto xStride = shape::stride(xShapeInfo);
  const auto zStride = shape::stride(zShapeInfo);
  const auto length = shape::length(xShapeInfo);
  const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType linearIndex = start; linearIndex < length; linearIndex += step) {
    LongType coords[SD_MAX_RANK], xOffset, zOffset;
    INDEX2COORDS(linearIndex, rank, xShape, coords);
    COORDS2INDEX(rank, xStride, coords, xOffset);
    COORDS2INDEX(rank, zStride, coords, zOffset);
    // Shifted view buffers; no restrict qualifiers because x and z may alias.
    // Reuse the existing conditional, not Step(x, theta) * x (NaN/Inf/-0 differ).
    z[zOffset] = simdOps::ThresholdedReLU<T>::op(x[xOffset], &theta);
  }
}

template <typename T>
static void thresholdRelu_(LaunchContext* context, NDArray* input, double threshold, NDArray* output, dim3 dims) {
  auto stream = context->getCudaStream();
  thresholdReluCuda<T><<<dims.x, dims.y, dims.z, *stream>>>(
      static_cast<const T*>(input->specialBuffer()), input->specialShapeInfo(), static_cast<T*>(output->specialBuffer()),
      output->specialShapeInfo(), static_cast<T>(threshold));
  DebugHelper::checkErrorCode(stream, "thresholdedrelu failed");
}

void thresholdRelu(LaunchContext* context, NDArray* input, double threshold, NDArray* output) {
  if (input->lengthOf() == 0) return;
  // ThresholdedReLU's exact scalar functor has no legacy transform/scalar op number.
  // This launcher supplies only device iteration; the scalar math remains shared.
  const auto dims = validatedLaunchDims(context, "thresholded_relu", "thresholdedrelu");
  NDArray::prepareSpecialUse({output}, {input});
  BUILD_SINGLE_SELECTOR(input->dataType(), thresholdRelu_, (context, input, threshold, output, dims), SD_COMMON_TYPES);
  NDArray::registerSpecialUse({output}, {input});
}

////////////////////////////////////////////////////////////////////////
// Relu-family gradients as the CPU helpers define them (cpu/legacy_helper.cpp, cpu/activations.cpp):
// selects, not mask * dLdz. A product turns a NaN or inf dLdz at a gated-off x into NaN, and a
// negative dLdz there into -0; it also maps NaN x to the gated-off branch only by accident of the mask
// op. Each functor compares in B (relu/relu6's B=T, an ordinary T-vs-T compare; thresholdedrelu's
// B=double, so the cast below -- not T's own operator> overloads -- forces the compare to double), so
// half/bfloat16 compare exactly as on CPU (activations.cpp's thresholdReluDerivative_ casts _x to double
// for the same reason: T's operator>(T, double) would otherwise convert both sides to float first).

// dLdx = lower < x (< upper when capped) ? dLdz : 0 -- relu, relu6, thresholdedrelu.
template <typename T, typename B>
struct GateGrad {
  B lower;
  bool capped;
  B upper;
  SD_DEVICE SD_INLINE T operator()(T x, T dLdz) const {
    const B xb = static_cast<B>(x);
    return xb > lower && (!capped || xb < upper) ? dLdz : static_cast<T>(0.f);
  }
};

// dLdx = x < 0 ? alpha * dLdz : dLdz -- lrelu (NaN x passes dLdz through, as on CPU).
template <typename T>
struct LeakyGrad {
  T alpha;
  SD_DEVICE SD_INLINE T operator()(T x, T dLdz) const {
    return x < static_cast<T>(0.f) ? alpha * dLdz : dLdz;
  }
};

// The elu and selu gradients are the expressions the CPU helper computes (activation_gradients.h): the exponential
// branch divides first, (dLdz / e^-x) * scale.
template <typename T>
struct EluGrad {
  T alpha;
  SD_DEVICE SD_INLINE T operator()(T x, T dLdz) const { return activation_gradient::elu<T>(x, dLdz, alpha); }
};

template <typename T>
struct SeluGrad {
  SD_DEVICE SD_INLINE T operator()(T x, T dLdz) const { return activation_gradient::selu<T>(x, dLdz); }
};

template <typename T>
static void reluDerivative_(LaunchContext* context, NDArray* input, NDArray* epsilon, NDArray* output) {
  elementwiseGrad<T>(context, input, epsilon, output,
                     GateGrad<T, T>{static_cast<T>(0.f), false, static_cast<T>(0.f)}, "relu_bp");
}

// In-place overload: dLdx overwrites theFirst.
void reluDerivative(LaunchContext* context, NDArray* theFirst, NDArray* theSecond) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), reluDerivative_, (context, theFirst, theSecond, theFirst), SD_FLOAT_TYPES);
}

void reluDerivative(LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), reluDerivative_, (context, theFirst, theSecond, theOutput),
                        SD_FLOAT_TYPES);
}

// 1 on the open interval (0, 6): x == 6 is gated off, as on CPU.
template <typename T>
static void relu6Derivative_(LaunchContext* context, NDArray* input, NDArray* epsilon, NDArray* output) {
  elementwiseGrad<T>(context, input, epsilon, output,
                     GateGrad<T, T>{static_cast<T>(0.f), true, static_cast<T>(6.f)}, "relu6_bp");
}

void relu6Derivative(LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), relu6Derivative_, (context, theFirst, theSecond, theOutput),
                        SD_FLOAT_TYPES);
}

template <typename T>
static void thresholdReluDerivative_(LaunchContext* context, NDArray* input, double theta, NDArray* dLdO,
                                     NDArray* output) {
  elementwiseGrad<T>(context, input, dLdO, output, GateGrad<T, double>{theta, false, 0.0}, "thresholdedrelu_bp");
}

void thresholdReluDerivative(LaunchContext* context, NDArray* input, double threshold, NDArray* dLdO,
                             NDArray* output) {
  // Same contract as CPU: x is declared ANY but the helper computes in a float type. When x is
  // not float, casting dLdO down to x's dtype would truncate the real gradient to an
  // integer/bool, so cast x up to dLdO's float dtype instead (the comparison against theta
  // stays exact for any magnitude, same as a native-float x). When x is already float, keep
  // the existing float-to-float bridge (cast dLdO down to x's own precision when they differ).
  NDArray* inputToUse = input;
  NDArray* inputCast = nullptr;
  NDArray* dLdOToUse = dLdO;
  NDArray* dLdOCast = nullptr;
  if (!DataTypeUtils::isR(input->dataType())) {
    inputCast = input->cast(dLdO->dataType());
    inputToUse = inputCast;
  } else if (dLdO->dataType() != input->dataType()) {
    dLdOCast = dLdO->cast(input->dataType());
    dLdOToUse = dLdOCast;
  }
  BUILD_SINGLE_SELECTOR(inputToUse->dataType(), thresholdReluDerivative_,
                        (context, inputToUse, threshold, dLdOToUse, output), SD_FLOAT_TYPES);
  if (inputCast != nullptr) delete inputCast;
  if (dLdOCast != nullptr) delete dLdOCast;
}

template <typename T>
static void leakyReluDerivative_(LaunchContext* context, NDArray* input, NDArray* epsilon, NDArray* output,
                                 const double alpha) {
  elementwiseGrad<T>(context, input, epsilon, output, LeakyGrad<T>{static_cast<T>(alpha)}, "lrelu_bp");
}

void leakyReluDerivative(LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput,
                         const double alpha) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), leakyReluDerivative_, (context, theFirst, theSecond, theOutput, alpha),
                        SD_FLOAT_TYPES);
}

template <typename T>
static void eluDerivative_(LaunchContext* context, NDArray* input, NDArray* epsilon, NDArray* output,
                           const double alpha) {
  elementwiseGrad<T>(context, input, epsilon, output, EluGrad<T>{static_cast<T>(alpha)}, "elu_bp");
}

void eluDerivative(LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput,
                   const double alpha) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), eluDerivative_, (context, theFirst, theSecond, theOutput, alpha),
                        SD_FLOAT_TYPES);
}

template <typename T>
static void seluDerivative_(LaunchContext* context, NDArray* input, NDArray* epsilon, NDArray* output) {
  elementwiseGrad<T>(context, input, epsilon, output, SeluGrad<T>{}, "selu_bp");
}

void seluDerivative(LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), seluDerivative_, (context, theFirst, theSecond, theOutput),
                        SD_FLOAT_TYPES);
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
