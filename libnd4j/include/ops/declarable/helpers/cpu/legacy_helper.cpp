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
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/activation_gradients.h>
#include <ops/declarable/helpers/legacy_helpers.h>
#include <ops/ops.h>

namespace sd {
namespace ops {
namespace helpers {
template <typename T>
static void reluDerivative__(NDArray* theFirst, NDArray* theSecond) {
  auto functor = LAMBDA_TT(x, y) { return x > (T)0.f ? y : T(0.f); });

  theFirst->applyPairwiseLambda<T>(theSecond, functor, theFirst);
}

void reluDerivative(sd::LaunchContext* context, NDArray* theFirst, NDArray* theSecond) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), reluDerivative__, (theFirst, theSecond), SD_FLOAT_TYPES);
}

template <typename T>
static void reluDerivative_(NDArray* input, NDArray* epsilon, NDArray* output) {
  T zero = (T)0.f;
  auto functor = LAMBDA_TT(x, y, zero) { return x > zero ? y : zero; });

  input->applyPairwiseLambda<T>(epsilon, functor, output);

}

void reluDerivative(sd::LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), reluDerivative_, (theFirst, theSecond, theOutput), SD_FLOAT_TYPES);
}

template <typename T>
static void relu6Derivative_(NDArray* input, NDArray* epsilon, NDArray* output) {
  auto functor = LAMBDA_TT(x, y) { return x > (T)0.f && x < (T)6.f ? y : T(0.f); });

  input->applyPairwiseLambda<T>(epsilon, functor, output);
}

void relu6Derivative(sd::LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), relu6Derivative_, (theFirst, theSecond, theOutput), SD_FLOAT_TYPES);
}

template <typename T>
static void leakyReluDerivative_(NDArray* input, NDArray* epsilon, NDArray* output, const double alpha) {
  const T alphaT = static_cast<T>(alpha);

  auto functor = LAMBDA_TT(x, y, alphaT) { return x < 0 ? alphaT * y : y; });

  input->applyPairwiseLambda<T>(epsilon, functor, output);
}

void leakyReluDerivative(sd::LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput,
                         const double alpha) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), leakyReluDerivative_, (theFirst, theSecond, theOutput, alpha),
                        SD_FLOAT_TYPES);
}

template <typename T>
static void eluDerivative_(NDArray* input, NDArray* epsilon, NDArray* output, const double alpha) {
  const T alphaT = static_cast<T>(alpha);

  auto functor = LAMBDA_TT(x, y, alphaT) { return activation_gradient::elu<T>(x, y, alphaT); });

  input->applyPairwiseLambda<T>(epsilon, functor, output);
}

void eluDerivative(sd::LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput,
                   const double alpha) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), eluDerivative_, (theFirst, theSecond, theOutput, alpha), SD_FLOAT_TYPES);
}

template <typename T>
static void seluDerivative_(NDArray* input, NDArray* epsilon, NDArray* output) {
  auto functor = LAMBDA_TT(x, y) { return activation_gradient::selu<T>(x, y); });

  input->applyPairwiseLambda<T>(epsilon, functor, output);
}

void seluDerivative(sd::LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), seluDerivative_, (theFirst, theSecond, theOutput), SD_FLOAT_TYPES);
}

template <typename T>
static void cubeDerivative_(NDArray* input, NDArray* epsilon, NDArray* output) {
  auto functor = LAMBDA_TT(x, y) { return y * (3 * x * x); });

  input->applyPairwiseLambda<T>(epsilon, functor, output);
}

void cubeDerivative(sd::LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), cubeDerivative_, (theFirst, theSecond, theOutput), SD_FLOAT_TYPES);
}

// return (x >= X(0.f) ? y: -y);
template <typename T>
static void reduceNorm1_(NDArray* input, NDArray* epsilon, NDArray* output) {
  auto functor = LAMBDA_TT(x, y) { return x > T(0.f) ? y : -y; });

  input->applyPairwiseLambda<T>(epsilon, functor, output);
}

void reduceNorm1(sd::LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), reduceNorm1_, (theFirst, theSecond, theOutput), SD_FLOAT_TYPES);
}

////////////////////////////////////////////////////////////////////////
template <typename T>
static void sigmCrossEntropy_(NDArray* logits, NDArray* labels, NDArray* output) {
  auto functor = LAMBDA_TT(x, y) {
    return sd::math::sd_max(x, (T)0.f) - x * y +
           sd::math::sd_log1p<T, T>(sd::math::sd_exp<T, T>(-sd::math::sd_abs<T,T>(x)));
  });

  logits->applyPairwiseLambda<T>(labels, functor, output);
}

void sigmCrossEntropy(sd::LaunchContext* context, NDArray* logits, NDArray* labels, NDArray* output) {
  BUILD_SINGLE_SELECTOR(logits->dataType(), sigmCrossEntropy_, (logits, labels, output), SD_FLOAT_TYPES);
}

////////////////////////////////////////////////////////////////////////
template <typename T>
static void sigmCrossEntropyGrad_(NDArray* logits, NDArray* labels, NDArray* output) {
  // 1 - labels - 1 / (1 + exp(logits))
  auto functor = LAMBDA_TT(x, y) {
    if (x <= 0) return static_cast<T>(1.) - y - static_cast<T>(1.) / (static_cast<T>(1.) + sd::math::sd_exp<T, T>(x));
    auto e = sd::math::sd_exp<T, T>(-x);
    return static_cast<T>(1.) - y - e / (static_cast<T>(1.) + e);
  });

  logits->applyPairwiseLambda<T>(labels, functor, output);
}

void sigmCrossEntropyGrad(sd::LaunchContext* context, NDArray* logits, NDArray* labels, NDArray* output) {
  BUILD_SINGLE_SELECTOR(logits->dataType(), sigmCrossEntropyGrad_, (logits, labels, output), SD_FLOAT_TYPES);
}

////////////////////////////////////////////////////////////////////////
template <typename T>
static void tanhDerivative_(NDArray* input, NDArray* epsilon, NDArray* output) {
  auto functor = LAMBDA_TT(x, y) { return activation_gradient::tanh<T>(x, y); });

  input->applyPairwiseLambda<T>(epsilon, functor, output);
}

void tanhDerivative(sd::LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), tanhDerivative_, (theFirst, theSecond, theOutput), SD_FLOAT_TYPES);
}

template <typename T>
static void hardTanhDerivative_(NDArray* input, NDArray* epsilon, NDArray* output) {
  // A select, not a product: an out-of-range x (or NaN) gives +0 whatever dLdz holds.
  auto functor = LAMBDA_TT(x, y) {
    return x >= static_cast<T>(-1.f) && x <= static_cast<T>(1.f) ? y : static_cast<T>(0.f);
  });

  input->applyPairwiseLambda<T>(epsilon, functor,output);
}

void hardTanhDerivative(sd::LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), hardTanhDerivative_, (theFirst, theSecond, theOutput), SD_FLOAT_TYPES);
}

template <typename T>
static void rationalTanhDerivative_(NDArray* input, NDArray* epsilon, NDArray* output) {
  auto functor = LAMBDA_TT(x, y) { return y * simdOps::RationalTanhDerivative<T>::op(x, nullptr); });

  input->applyPairwiseLambda<T>(epsilon, functor, output);
}

void rationalTanhDerivative(sd::LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), rationalTanhDerivative_, (theFirst, theSecond, theOutput),
                        SD_FLOAT_TYPES);
}

template <typename T>
static void rectifiedTanhDerivative_(NDArray* input, NDArray* epsilon, NDArray* output) {
  auto functor = LAMBDA_TT(x, y) { return x > (T)0.0f ? y * (sd::math::sd_tanhderivative<T, T>(x)) : (T)0.0f; });

  input->applyPairwiseLambda<T>(epsilon, functor, output);
}

void rectifiedTanhDerivative(sd::LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), rectifiedTanhDerivative_, (theFirst, theSecond, theOutput),
                        SD_FLOAT_TYPES);
}



template <typename T>
static void softSignDerivative_(NDArray* input, NDArray* epsilon, NDArray* output) {
  auto functor = LAMBDA_TT(x, y) {
    T ss = (T)1.f + sd::math::sd_abs<T,T>(x);
    return y * ((T)1.0f / (ss * ss));
  });

  input->applyPairwiseLambda<T>(epsilon, functor, output);
}

void softSignDerivative(sd::LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), softSignDerivative_, (theFirst, theSecond, theOutput), SD_FLOAT_TYPES);
}

template <typename T>
static void softPlusDerivative_(NDArray* input, NDArray* epsilon, NDArray* output) {
  // softplus'(x) = sigmoid(x) = 1 / (1 + e^-x): dL/dz divided once by the bounded sum (activation_gradients.h)
  auto functor = LAMBDA_TT(x, y) { return activation_gradient::softPlus<T>(x, y); });

  input->applyPairwiseLambda<T>(epsilon, functor, output);
}

void softPlusDerivative(sd::LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), softPlusDerivative_, (theFirst, theSecond, theOutput), SD_FLOAT_TYPES);
}
///
/// \param theFirst
/// \param theSecond
/// \param theOutput
template <typename T>
static void sigmoidDerivative_(NDArray* input, NDArray* epsilon, NDArray* output) {
  // s * (1 - s) = 1 / (2 + e^x + e^-x): dL/dz divided once by the bounded sum (activation_gradients.h)
  auto functor = LAMBDA_TT(x, y) { return activation_gradient::sigmoid<T>(x, y); });

  input->applyPairwiseLambda<T>(epsilon, functor, output);
}

void sigmoidDerivative(sd::LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), sigmoidDerivative_, (theFirst, theSecond, theOutput), SD_FLOAT_TYPES);
}

template <typename T>
static void hardSigmoidDerivative_(NDArray* input, NDArray* epsilon, NDArray* output) {
  auto functor = LAMBDA_TT(x, y) { return y * simdOps::HardSigmoidDerivative<T>::op(x, nullptr); });

  input->applyPairwiseLambda<T>(epsilon, functor, output);
}

void hardSigmoidDerivative(sd::LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), hardSigmoidDerivative_, (theFirst, theSecond, theOutput), SD_FLOAT_TYPES);
}

template <typename T>
static void logSumExp_(NDArray* input, NDArray* axis, NDArray* output) {
  // reduce along axis with
  NDArray *tempInput = input->dup();
  input->applyTransform(transform::Exp, tempInput);
  std::vector<sd::LongType> axisVector;
  if (axis != nullptr) {
    axisVector.resize(axis->lengthOf());
    for (size_t i = 0; i < axisVector.size(); ++i) axisVector[i] = axis->e<sd::LongType>(i);
  }
  tempInput->reduceAlongDimension(reduce::Sum, output, &axisVector);
  output->applyTransform(transform::Log, output);
  delete tempInput;
}

template <typename T>
static void logSumExp_(NDArray* input, NDArray* subtrah, NDArray* axis, NDArray* output) {
  // reduce along axis with
  NDArray *tempInput = input->dup();
  input->applyPairwiseTransform(pairwise::Subtract, subtrah, tempInput);
  tempInput->applyTransform(transform::Exp, tempInput);

  std::vector<sd::LongType> axisVector;
  if (axis != nullptr) {
    axisVector.resize(axis->lengthOf());
    for (size_t i = 0; i < axisVector.size(); ++i) axisVector[i] = axis->e<sd::LongType>(i);
  }
  tempInput->reduceAlongDimension(reduce::Sum, output, &axisVector);
  output->applyTransform(transform::Log, output);
  delete tempInput;
}

void logSumExp(sd::LaunchContext* context, NDArray* input, NDArray* axis, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), logSumExp_, (input, axis, output), SD_FLOAT_TYPES);
}

void logSumExp(sd::LaunchContext* context, NDArray* input, NDArray* subtrah, NDArray* axis, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), logSumExp_, (input, subtrah, axis, output), SD_FLOAT_TYPES);
}

//////////////////////////////////////////////////////////////////////////
// out = (1 - z) * x + (1 + (q - 1) * z) * (log1p(exp(-|x|)) + max(-x, 0)) for logits x, targets z and the
// positive-class weight q: one scalar, or one value per position along the last dimension of the targets.
// Every operand is read before the output element is written, so the op may run in place on the targets or
// the logits; no input is modified.
template <typename T>
static void weightedCrossEntropyWithLogitsFunctor_(NDArray * targets, NDArray * input, NDArray * weights,
                                                   NDArray* output) {
  const T* z = targets->bufferAsT<T>();
  const T* x = input->bufferAsT<T>();
  const T* w = weights->bufferAsT<T>();
  T* out = output->bufferAsT<T>();

  const auto rank = targets->rankOf();
  const auto targetsShape = targets->shapeOf();
  const auto targetsStrides = targets->stridesOf();
  const auto inputStrides = input->stridesOf();
  const auto outputStrides = output->stridesOf();
  const auto weightsRank = weights->rankOf();
  const auto weightsShape = weights->shapeOf();
  const auto weightsStrides = weights->stridesOf();
  const bool weightPerClass = weights->lengthOf() > 1;

  auto func = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; ++i) {
      sd::LongType coords[SD_MAX_RANK] = {};
      sd::LongType zOffset = 0, xOffset = 0, outOffset = 0, qOffset = 0;
      INDEX2COORDS(i, rank, targetsShape, coords);
      COORDS2INDEX(rank, targetsStrides, coords, zOffset);
      COORDS2INDEX(rank, inputStrides, coords, xOffset);
      COORDS2INDEX(rank, outputStrides, coords, outOffset);
      if (weightPerClass) {
        const sd::LongType weightIndex = coords[rank - 1];
        sd::LongType weightCoords[SD_MAX_RANK] = {};
        INDEX2COORDS(weightIndex, weightsRank, weightsShape, weightCoords);
        COORDS2INDEX(weightsRank, weightsStrides, weightCoords, qOffset);
      }
      const T xv = x[xOffset];
      const T zv = z[zOffset];
      const T q = w[qOffset];
      const T targetWeight = (T)1.f + (q - (T)1.f) * zv;
      // Two products meet in the outer sum: it is stated materialized (MaterializedArithmetic.h), the boundary the
      // KernelSpec row's materializedSum authors.
      out[outOffset] = sd::math::sd_add_materialized(
          ((T)1.f - zv) * xv,
          targetWeight * (sd::math::sd_log1p<T, T>(sd::math::sd_exp<T, T>(-sd::math::sd_abs<T, T>(xv))) +
                          sd::math::sd_max<T>(-xv, (T)0.f)));
    }
  };

  samediff::Threads::parallel_for(func, 0, targets->lengthOf());
}

void weightedCrossEntropyWithLogitsFunctor(sd::LaunchContext* context, NDArray * targets, NDArray * input,
                                           NDArray * weights, NDArray* output) {
  // The op admits any input type and a floating output: every operand is taken in the output's type.
  const auto dataType = output->dataType();
  if (!targets->isSameShape(output) || !input->isSameShape(output)) {
    THROW_EXCEPTION("weighted_cross_entropy_with_logits: targets, logits and output must have the same shape");
  }
  if (weights->lengthOf() != 1 && (output->rankOf() == 0 || weights->lengthOf() != output->sizeAt(-1))) {
    THROW_EXCEPTION("weighted_cross_entropy_with_logits: weights must be a scalar or one value per last-dimension position");
  }
  if (output->lengthOf() == 0) return;
  NDArray* targetsCast = targets->dataType() == dataType ? nullptr : targets->cast(dataType);
  NDArray* inputCast = input->dataType() == dataType ? nullptr : input->cast(dataType);
  NDArray* weightsCast = weights->dataType() == dataType ? nullptr : weights->cast(dataType);
  NDArray* targetsToUse = targetsCast != nullptr ? targetsCast : targets;
  NDArray* inputToUse = inputCast != nullptr ? inputCast : input;
  NDArray* weightsToUse = weightsCast != nullptr ? weightsCast : weights;
  NDArray::preparePrimaryUse({output}, {targetsToUse, inputToUse, weightsToUse});
  BUILD_SINGLE_SELECTOR(dataType, weightedCrossEntropyWithLogitsFunctor_,
                        (targetsToUse, inputToUse, weightsToUse, output), SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({output}, {targetsToUse, inputToUse, weightsToUse});
  if (targetsCast != nullptr) delete targetsCast;
  if (inputCast != nullptr) delete inputCast;
  if (weightsCast != nullptr) delete weightsCast;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
