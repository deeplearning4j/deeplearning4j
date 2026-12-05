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
#include <ops/declarable/helpers/activation_gradients.h>
#include <ops/declarable/helpers/cuda/elementwise_grad.cuh>
#include <ops/declarable/helpers/legacy_helpers.h>
#include <ops/ops.h>
#include <system/op_boilerplate.h>


namespace sd {
namespace ops {
namespace helpers {
////////////////////////////////////////////////////////////////////////
// Each functor is the CPU lambda body of cpu/legacy_helper.cpp, evaluated in one device pass.

template <typename T>
struct TanhGrad {
  SD_DEVICE SD_INLINE T operator()(T x, T dLdz) const { return activation_gradient::tanh<T>(x, dLdz); }
};

// A select, not a product: an out-of-range x (or NaN) gives +0 whatever dLdz holds.
template <typename T>
struct HardTanhGrad {
  SD_DEVICE SD_INLINE T operator()(T x, T dLdz) const {
    return x >= (T)-1.0f && x <= (T)1.0f ? dLdz : (T)0.0f;
  }
};

template <typename T>
struct RationalTanhGrad {
  SD_DEVICE SD_INLINE T operator()(T x, T dLdz) const {
    return dLdz * simdOps::RationalTanhDerivative<T>::op(x, nullptr);
  }
};

// A select, not a product: x <= 0 (or NaN) gives +0 whatever dLdz holds.
template <typename T>
struct RectifiedTanhGrad {
  SD_DEVICE SD_INLINE T operator()(T x, T dLdz) const {
    return x > (T)0.0f ? dLdz * (sd::math::sd_tanhderivative<T, T>(x)) : (T)0.0f;
  }
};

template <typename T>
static void tanhDerivative_(LaunchContext* context, NDArray* input, NDArray* epsilon, NDArray* output) {
  elementwiseGrad<T>(context, input, epsilon, output, TanhGrad<T>{}, "tanh_bp");
}

void tanhDerivative(LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), tanhDerivative_, (context, theFirst, theSecond, theOutput),
                        SD_FLOAT_TYPES);
}

template <typename T>
static void hardTanhDerivative_(LaunchContext* context, NDArray* input, NDArray* epsilon, NDArray* output) {
  elementwiseGrad<T>(context, input, epsilon, output, HardTanhGrad<T>{}, "hardtanh_bp");
}

void hardTanhDerivative(LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), hardTanhDerivative_, (context, theFirst, theSecond, theOutput),
                        SD_FLOAT_TYPES);
}

template <typename T>
static void rationalTanhDerivative_(LaunchContext* context, NDArray* input, NDArray* epsilon, NDArray* output) {
  elementwiseGrad<T>(context, input, epsilon, output, RationalTanhGrad<T>{}, "rationaltanh_bp");
}

void rationalTanhDerivative(LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), rationalTanhDerivative_, (context, theFirst, theSecond, theOutput),
                        SD_FLOAT_TYPES);
}

template <typename T>
static void rectifiedTanhDerivative_(LaunchContext* context, NDArray* input, NDArray* epsilon, NDArray* output) {
  elementwiseGrad<T>(context, input, epsilon, output, RectifiedTanhGrad<T>{}, "rectifiedtanh_bp");
}

void rectifiedTanhDerivative(LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), rectifiedTanhDerivative_, (context, theFirst, theSecond, theOutput),
                        SD_FLOAT_TYPES);
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
