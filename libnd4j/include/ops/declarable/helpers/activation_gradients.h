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
// dL/dx of one element for the activation backprops whose derivative holds an exponential.
//
// Each function is the op's KernelSpec row body (graph/kernelspec/impl/KernelSpecOpTable.cpp), shared by the CPU
// helper (helpers/cpu/legacy_helper.cpp, helpers/cpu/fused_llm_ops.cpp), the CUDA helper
// (helpers/cuda/legacy_helper.cu, helpers/cuda/legacy/relu.cu, helpers/cuda/fused_llm_ops.cu) and the oneDNN edge
// fix-ups (platform/mkldnn/onednnPrimitives.cpp), so the native backends and every lane generated from the row
// compute the same value.
//
// The forms divide dL/dz by an exponential, or a sum of them, instead of multiplying it by a stored derivative.
// sd_exp clamps its argument to [-88, 88], so every divisor here is a normal, finite, non-zero number: nothing is
// left for a device that flushes subnormal results to zero, and an infinite dL/dz stays an infinity of the right
// sign. The arithmetic runs in the type's aggregate type (float for float16 / bfloat16), where e^88 is finite, and
// is rounded to T once.
//

#ifndef LIBND4J_ACTIVATION_GRADIENTS_H
#define LIBND4J_ACTIVATION_GRADIENTS_H

#include <math/KernelMathConstants.h>
#include <math/templatemath.h>
#include <ops/op_types.h>
#include <system/common.h>

namespace sd {
namespace ops {
namespace helpers {
namespace activation_gradient {

// sigmoid_bp: s * (1 - s) == 1 / (2 + e^x + e^-x). The product form is 0 wherever 1 - s cancels (every float x
// above about 17) and turns an infinite dL/dz there into NaN.
template <typename T>
SD_HOST_DEVICE SD_INLINE T sigmoid(const T x, const T dLdz) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const AccT ax = static_cast<AccT>(x);
  const AccT divisor =
      (static_cast<AccT>(2) + sd::math::sd_exp<AccT, AccT>(ax)) + sd::math::sd_exp<AccT, AccT>(-ax);
  return static_cast<T>(static_cast<AccT>(dLdz) / divisor);
}

// tanh_bp: dL/dz * (1 - th * th) with th = sd_tanh(x), every step in T (the arithmetic the CPU and CUDA helpers
// always used). The one element function the CPU helper (cpu/legacy_helper.cpp), the CUDA helper
// (cuda/legacy/tanh.cu) and the device vendor fix-up (cuda/clamp_vendor_fixup.cu) call, so a change to native tanh
// (sd_tanh) reaches all three.
template <typename T>
SD_HOST_DEVICE SD_INLINE T tanh(const T x, const T dLdz) {
  const T th = sd::math::sd_tanh<T, T>(x);
  return dLdz * (static_cast<T>(1.0f) - (th * th));
}

// softplus_bp: softplus'(x) == sigmoid(x) == 1 / (1 + e^-x).
template <typename T>
SD_HOST_DEVICE SD_INLINE T softPlus(const T x, const T dLdz) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const AccT divisor = static_cast<AccT>(1) + sd::math::sd_exp<AccT, AccT>(-static_cast<AccT>(x));
  return static_cast<T>(static_cast<AccT>(dLdz) / divisor);
}

// fused_gelu_bp, in the aggregate type (the caller rounds): with y = 1.702 * x and s = sigmoid(y),
// d/dx[x * s] = s + y * s * (1 - s) = s + y / (2 + e^y + e^-y).
template <typename AccT>
SD_HOST_DEVICE SD_INLINE AccT fastGelu(const AccT x, const AccT dLdz) {
  const AccT y = x * static_cast<AccT>(sd::math::kernel::kFastGeluScale);
  const AccT grow = sd::math::sd_exp<AccT, AccT>(y);
  const AccT decay = sd::math::sd_exp<AccT, AccT>(-y);
  const AccT sig = static_cast<AccT>(1) / (static_cast<AccT>(1) + decay);
  return dLdz * (sig + y / ((static_cast<AccT>(2) + grow) + decay));
}

// silu_bp's derivative, in the aggregate type (the caller rounds it to T, then multiplies by dL/dz in T as silu_bp
// does): with s = sigmoid(x) (sd_sigmoid's own 1 / (1 + e^-x)), d/dx[x * s] = s + x * s * (1 - s)
// = s + x / (2 + e^x + e^-x).
template <typename AccT>
SD_HOST_DEVICE SD_INLINE AccT siluDerivative(const AccT x) {
  const AccT grow = sd::math::sd_exp<AccT, AccT>(x);
  const AccT decay = sd::math::sd_exp<AccT, AccT>(-x);
  const AccT sig = static_cast<AccT>(1) / (static_cast<AccT>(1) + decay);
  return sig + x / ((static_cast<AccT>(2) + grow) + decay);
}

// elu_bp: x >= 0 ? dL/dz : (dL/dz / e^-x) * alpha, alpha already a T. alpha * e^x == alpha / e^-x; on this branch
// -x is positive, so the divisor is in [1, e^88]. dL/dz is divided first: the quotient is no larger than dL/dz, so
// the only overflow left is the gradient's own (dL/dz * alpha formed first overflowed the aggregate type wherever
// |dL/dz * alpha| passed its largest value, though the gradient was finite), and no factor apart from dL/dz is
// formed that could round to a subnormal. NaN x takes the quotient and stays NaN.
template <typename T>
SD_HOST_DEVICE SD_INLINE T elu(const T x, const T dLdz, const T alpha) {
  using AccT = typename simdOps::AggregateType<T>::type;
  if (x >= static_cast<T>(0.0f)) return dLdz;
  return static_cast<T>((static_cast<AccT>(dLdz) / sd::math::sd_exp<AccT, AccT>(-static_cast<AccT>(x))) *
                        static_cast<AccT>(alpha));
}

// selu_bp: x > 0 ? dL/dz * lambda : (dL/dz / e^-x) * (alpha * lambda), divided first for the reason elu_bp is
// (alpha * lambda is 1.7581). lambda, alpha and their product are each a T, as in SELUDerivative; both zeros and NaN
// x take the quotient.
template <typename T>
SD_HOST_DEVICE SD_INLINE T selu(const T x, const T dLdz) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const AccT lambda = static_cast<AccT>(static_cast<T>(sd::math::kernel::kSeluLambda));
  if (x > static_cast<T>(0.0f)) return static_cast<T>(static_cast<AccT>(dLdz) * lambda);
  const AccT alpha = static_cast<AccT>(static_cast<T>(sd::math::kernel::kSeluAlpha));
  const AccT alphaLambda = static_cast<AccT>(static_cast<T>(alpha * lambda));
  return static_cast<T>((static_cast<AccT>(dLdz) / sd::math::sd_exp<AccT, AccT>(-static_cast<AccT>(x))) * alphaLambda);
}

}  // namespace activation_gradient
}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_ACTIVATION_GRADIENTS_H
