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

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Each functor is the CPU lambda body of cpu/legacy_helper.cpp, evaluated in one device pass by elementwiseGrad.

template <typename T>
struct CubeGrad {
  SD_DEVICE SD_INLINE T operator()(T x, T dLdz) const { return dLdz * (3 * x * x); }
};

// x > 0 ? y : -y
template <typename T>
struct Norm1Grad {
  SD_DEVICE SD_INLINE T operator()(T x, T y) const { return x > T(0.f) ? y : -y; }
};

// max(x, 0) - x * y + log1p(exp(-|x|)) for logits x and labels y.
template <typename T>
struct SigmoidCrossEntropy {
  SD_DEVICE SD_INLINE T operator()(T x, T y) const {
    return sd::math::sd_max<T>(x, (T)0.f) - x * y +
           sd::math::sd_log1p<T, T>(sd::math::sd_exp<T, T>(-sd::math::sd_abs<T, T>(x)));
  }
};

// 1 - labels - 1 / (1 + exp(logits)), written so that exp never sees a positive argument.
template <typename T>
struct SigmoidCrossEntropyGrad {
  SD_DEVICE SD_INLINE T operator()(T x, T y) const {
    if (x <= 0) return static_cast<T>(1.) - y - static_cast<T>(1.) / (static_cast<T>(1.) + sd::math::sd_exp<T, T>(x));
    auto e = sd::math::sd_exp<T, T>(-x);
    return static_cast<T>(1.) - y - e / (static_cast<T>(1.) + e);
  }
};

template <typename T>
struct SoftSignGrad {
  SD_DEVICE SD_INLINE T operator()(T x, T dLdz) const {
    T ss = (T)1.f + sd::math::sd_abs<T, T>(x);
    return dLdz * ((T)1.0f / (ss * ss));
  }
};

// softplus'(x) = sigmoid(x) = 1 / (1 + e^-x): the shared element function of activation_gradients.h.
template <typename T>
struct SoftPlusGrad {
  SD_DEVICE SD_INLINE T operator()(T x, T dLdz) const { return activation_gradient::softPlus<T>(x, dLdz); }
};

// s * (1 - s) = 1 / (2 + e^x + e^-x): the shared element function of activation_gradients.h.
template <typename T>
struct SigmoidGrad {
  SD_DEVICE SD_INLINE T operator()(T x, T dLdz) const { return activation_gradient::sigmoid<T>(x, dLdz); }
};

template <typename T>
struct HardSigmoidGrad {
  SD_DEVICE SD_INLINE T operator()(T x, T dLdz) const {
    return dLdz * simdOps::HardSigmoidDerivative<T>::op(x, nullptr);
  }
};

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
static void cubeDerivative_(LaunchContext* context, NDArray* input, NDArray* epsilon, NDArray* output) {
  elementwiseGrad<T>(context, input, epsilon, output, CubeGrad<T>{}, "cube_bp");
}

void cubeDerivative(LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), cubeDerivative_, (context, theFirst, theSecond, theOutput),
                        SD_FLOAT_TYPES);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
static void reduceNorm1_(LaunchContext* context, NDArray* input, NDArray* epsilon, NDArray* output) {
  elementwiseGrad<T>(context, input, epsilon, output, Norm1Grad<T>{}, "reduce_norm1_bp");
}

void reduceNorm1(LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), reduceNorm1_, (context, theFirst, theSecond, theOutput), SD_FLOAT_TYPES);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
static void sigmCrossEntropy_(LaunchContext* context, NDArray* logits, NDArray* labels, NDArray* output) {
  elementwiseGrad<T>(context, logits, labels, output, SigmoidCrossEntropy<T>{}, "sigm_cross_entropy");
}

void sigmCrossEntropy(LaunchContext* context, NDArray* logits, NDArray* labels, NDArray* output) {
  BUILD_SINGLE_SELECTOR(logits->dataType(), sigmCrossEntropy_, (context, logits, labels, output), SD_FLOAT_TYPES);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
static void sigmCrossEntropyGrad_(LaunchContext* context, NDArray* logits, NDArray* labels, NDArray* output) {
  elementwiseGrad<T>(context, logits, labels, output, SigmoidCrossEntropyGrad<T>{}, "sigm_cross_entropy_grad");
}

void sigmCrossEntropyGrad(LaunchContext* context, NDArray* logits, NDArray* labels, NDArray* output) {
  BUILD_SINGLE_SELECTOR(logits->dataType(), sigmCrossEntropyGrad_, (context, logits, labels, output),
                        SD_FLOAT_TYPES);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
static void softSignDerivative_(LaunchContext* context, NDArray* input, NDArray* epsilon, NDArray* output) {
  elementwiseGrad<T>(context, input, epsilon, output, SoftSignGrad<T>{}, "softsign_bp");
}

void softSignDerivative(LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), softSignDerivative_, (context, theFirst, theSecond, theOutput),
                        SD_FLOAT_TYPES);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
static void softPlusDerivative_(LaunchContext* context, NDArray* input, NDArray* epsilon, NDArray* output) {
  elementwiseGrad<T>(context, input, epsilon, output, SoftPlusGrad<T>{}, "softplus_bp");
}

void softPlusDerivative(LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), softPlusDerivative_, (context, theFirst, theSecond, theOutput),
                        SD_FLOAT_TYPES);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
static void sigmoidDerivative_(LaunchContext* context, NDArray* input, NDArray* epsilon, NDArray* output) {
  elementwiseGrad<T>(context, input, epsilon, output, SigmoidGrad<T>{}, "sigmoid_bp");
}

void sigmoidDerivative(LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), sigmoidDerivative_, (context, theFirst, theSecond, theOutput),
                        SD_FLOAT_TYPES);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
static void hardSigmoidDerivative_(LaunchContext* context, NDArray* input, NDArray* epsilon, NDArray* output) {
  elementwiseGrad<T>(context, input, epsilon, output, HardSigmoidGrad<T>{}, "hardsigmoid_bp");
}

void hardSigmoidDerivative(LaunchContext* context, NDArray* theFirst, NDArray* theSecond, NDArray* theOutput) {
  BUILD_SINGLE_SELECTOR(theFirst->dataType(), hardSigmoidDerivative_, (context, theFirst, theSecond, theOutput),
                        SD_FLOAT_TYPES);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
void logSumExp_(NDArray* input, NDArray* axis, NDArray* output) {
  // reduce along axis with
  NDArray *tempInput = input->dup();
  input->applyTransform(transform::Exp, tempInput);
  std::vector<LongType> axisVector;
  if (axis != nullptr) {
    axisVector.resize(axis->lengthOf());
    for (size_t i = 0; i < axisVector.size(); ++i) axisVector[i] = axis->e<int>(i);
  }
  tempInput->reduceAlongDimension(reduce::Sum, output, &axisVector);
  output->applyTransform(transform::Log, output);
  delete tempInput;
}

template <typename T>
void logSumExp_(NDArray* input, NDArray* subtrah, NDArray* axis, NDArray* output) {
  // reduce along axis with
  NDArray *tempInput = input->dup();
  input->applyPairwiseTransform(pairwise::Subtract, subtrah, tempInput);
  tempInput->applyTransform(transform::Exp, tempInput);

  std::vector<LongType> axisVector;
  if (axis != nullptr) {
    axisVector.resize(axis->lengthOf());
    for (size_t i = 0; i < axisVector.size(); ++i) axisVector[i] = axis->e<int>(i);
  }
  tempInput->reduceAlongDimension(reduce::Sum, output, &axisVector);
  output->applyTransform(transform::Log, output);
  delete tempInput;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
void logSumExp(LaunchContext* context, NDArray* input, NDArray* axis, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), logSumExp_, (input, axis, output), SD_FLOAT_TYPES);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
void logSumExp(LaunchContext* context, NDArray* input, NDArray* subtrah, NDArray* axis, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), logSumExp_, (input, subtrah, axis, output), SD_FLOAT_TYPES);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// out = (1 - z) * x + (1 + (q - 1) * z) * (log1p(exp(-|x|)) + max(-x, 0)) for logits x, targets z and the
// positive-class weight q: one scalar, or one value per position along the last dimension of the targets.
// Same expression as the CPU helper. Every operand is read before the output element is written, so the op
// may run in place on the targets or the logits.
template <typename T>
static SD_KERNEL void weightedCrossEntropyWithLogitsCuda(const T* targets, const LongType* targetsShapeInfo,
                                                         const T* logits, const LongType* logitsShapeInfo,
                                                         const T* weights, const LongType* weightsShapeInfo,
                                                         T* output, const LongType* outputShapeInfo) {
  const auto rank = shape::rank(targetsShapeInfo);
  const auto targetsShape = shape::shapeOf(targetsShapeInfo);
  const auto targetsStride = shape::stride(targetsShapeInfo);
  const auto logitsStride = shape::stride(logitsShapeInfo);
  const auto outputStride = shape::stride(outputShapeInfo);
  const auto weightsRank = shape::rank(weightsShapeInfo);
  const auto weightsShape = shape::shapeOf(weightsShapeInfo);
  const auto weightsStride = shape::stride(weightsShapeInfo);
  const bool weightPerClass = shape::length(weightsShapeInfo) > 1;
  const auto length = shape::length(targetsShapeInfo);
  const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType linearIndex = start; linearIndex < length; linearIndex += step) {
    LongType coords[SD_MAX_RANK], zOffset, xOffset, outOffset, qOffset = 0;
    INDEX2COORDS(linearIndex, rank, targetsShape, coords);
    COORDS2INDEX(rank, targetsStride, coords, zOffset);
    COORDS2INDEX(rank, logitsStride, coords, xOffset);
    COORDS2INDEX(rank, outputStride, coords, outOffset);
    if (weightPerClass) {
      const LongType weightIndex = coords[rank - 1];
      LongType weightCoords[SD_MAX_RANK];
      INDEX2COORDS(weightIndex, weightsRank, weightsShape, weightCoords);
      COORDS2INDEX(weightsRank, weightsStride, weightCoords, qOffset);
    }
    const T x = logits[xOffset];
    const T z = targets[zOffset];
    const T q = weights[qOffset];
    const T targetWeight = (T)1.f + (q - (T)1.f) * z;
    // Two products meet in the outer sum: it is stated materialized (MaterializedArithmetic.h), the boundary the
    // KernelSpec row's materializedSum authors.
    output[outOffset] = sd::math::sd_add_materialized(
        ((T)1.f - z) * x,
        targetWeight * (sd::math::sd_log1p<T, T>(sd::math::sd_exp<T, T>(-sd::math::sd_abs<T, T>(x))) +
                        sd::math::sd_max<T>(-x, (T)0.f)));
  }
}

template <typename T>
static void weightedCrossEntropyWithLogitsFunctor_(LaunchContext* context, NDArray* targets, NDArray* input,
                                                   NDArray* weights, NDArray* output) {
  const auto dims = validatedLaunchDims(context, "pairwiseTransforms", "weighted_cross_entropy_with_logits");
  auto stream = context->getCudaStream();
  NDArray::prepareSpecialUse({output}, {targets, input, weights});
  weightedCrossEntropyWithLogitsCuda<T><<<dims.x, dims.y, dims.z, *stream>>>(
      static_cast<const T*>(targets->specialBuffer()), targets->specialShapeInfo(),
      static_cast<const T*>(input->specialBuffer()), input->specialShapeInfo(),
      static_cast<const T*>(weights->specialBuffer()), weights->specialShapeInfo(),
      static_cast<T*>(output->specialBuffer()), output->specialShapeInfo());
  DebugHelper::checkErrorCode(stream, "weighted_cross_entropy_with_logits");
  NDArray::registerSpecialUse({output}, {targets, input, weights});
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
void weightedCrossEntropyWithLogitsFunctor(LaunchContext* context, NDArray * targets, NDArray * input,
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
  BUILD_SINGLE_SELECTOR(dataType, weightedCrossEntropyWithLogitsFunctor_,
                        (context, targetsCast != nullptr ? targetsCast : targets,
                         inputCast != nullptr ? inputCast : input, weightsCast != nullptr ? weightsCast : weights,
                         output),
                        SD_FLOAT_TYPES);
  if (targetsCast != nullptr) delete targetsCast;
  if (inputCast != nullptr) delete inputCast;
  if (weightsCast != nullptr) delete weightsCast;
}



}  // namespace helpers
}  // namespace ops
}  // namespace sd
