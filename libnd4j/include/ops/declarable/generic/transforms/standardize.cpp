/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Paul Dubs
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_standardize)

#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/reverse.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

namespace sd {
namespace ops {

CONFIGURABLE_OP_IMPL(standardize, 1, 1, true, 0, -2) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  // Handle empty input gracefully - nothing to standardize
  if (input->isEmpty() || input->lengthOf() == 0) {
    return sd::Status::OK;
  }

  output->nullify();
  std::vector<sd::LongType> axis;

  if (block.width() > 1)
    axis = INPUT_VARIABLE(1)->template asVectorT<sd::LongType>();
  else if (block.numI() > 0)
    axis = *block.getIArguments();

  REQUIRE_TRUE(!axis.empty(), 0, "STANDARDIZE OP: axis has to be non-empty")

  shape::checkDimensions(input->rankOf(), &axis);

  // Pre-compute shape for mean/stdev with keepDims=true to avoid heap allocations
  // This creates the shape [1, ..., 1, dim, 1, ..., 1] where reduced dims are 1
  auto reducedShapeInfo = ShapeUtils::evalReduceShapeInfo('c', &axis, input->shapeInfo(), true, false, block.getWorkspace());

  // Create mean and stdev arrays on stack with pre-computed shape
  NDArray means(reducedShapeInfo, true, block.launchContext());
  NDArray stdev(reducedShapeInfo, true, block.launchContext());

  // Compute mean directly into pre-allocated array
  input->reduceAlongDimension(reduce::Mean, &means, &axis, true, false);

  // Compute standard deviation directly into stdev array
  // Using SummaryStatsStandardDeviation to get std = sqrt(variance)
  // For plain standardization, we do NOT add epsilon (unlike layer_norm)
  input->varianceAlongDimension(variance::SummaryStatsStandardDeviation, stdev, false, &axis);

  // When stdev == 0 (all values in the group are identical), replace 0 with 1
  // so the result is (x - mean) / 1 = 0 (since x == mean when stdev == 0).
  // CompareAndSetTransform params: [compare_value, set_value, eps, mode]
  // mode=0 means "equals": if |elem - compare| <= eps, replace with set_value
  ExtraArguments stdevArgs({0.0, 1.0, 1e-6, 0.0});
  stdev.applyTransform(transform::SameOps::CompareAndSetTransform, &stdev, &stdevArgs);

  // output = (input - mean) / stdev
  input->applyTrueBroadcast(sd::BroadcastOpsTuple::Subtract(), &means, output, false);
  output->applyTrueBroadcast(sd::BroadcastOpsTuple::Divide(), &stdev, output, false);

  // No host wait before the stack NDArrays (means, stdev) are freed: DataBuffer::
  // prepareSpecialFree orders the free stream (including the DSP free stream during a gap
  // op) after the buffer's write event, its recorded use streams, this thread's exec stream
  // and the DSP gap stream, so the memory is reclaimed only after the kernels above finish.
  return sd::Status::OK;
}

DECLARE_TYPES(standardize) {
  getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS});
  getOpDescriptor()->setAllowedInputTypes(1, {DataType::INT32, DataType::INT64});
  getOpDescriptor()->setAllowedOutputTypes(0, DataType::INHERIT);
  getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING);
}

CUSTOM_OP_IMPL(standardize_bp, 2, 1, false, 0, -2) {
  // The value operands are the input and dL/dz (an axis input is not one). A call whose gradient keeps the input's
  // type computes on them as given; one that widens (an integer or boolean input) computes with each non-floating one
  // converted to the joined floating type the gradient has (widened_gradient_operands.h), so the means, deviations and
  // the inner reduce_mean_bp/reduce_stdev_bp run in a floating type.
  const std::vector<NDArray*> given = {INPUT_VARIABLE(0), block.width() == 3 ? INPUT_VARIABLE(2) : INPUT_VARIABLE(1)};
  helpers::WidenedGradientOperands operands(*this->getOpDescriptor(), given,
                                            helpers::rejectsAGradientOperandType(given, 1), block.launchContext());
  auto input = operands[0];
  auto eps = operands[1];

  auto output = OUTPUT_VARIABLE(0);

  // Handle empty input gracefully - nothing to backpropagate
  if (input->isEmpty() || input->lengthOf() == 0) {
    return sd::Status::OK;
  }

  std::vector<sd::LongType> axis;

  if (block.width() == 3)
    axis = INPUT_VARIABLE(1)->template asVectorT<sd::LongType>();
  else if (block.numI() > 0)
    axis = *block.getIArguments();

  REQUIRE_TRUE(!axis.empty(), 0, "STANDARDIZE OP: axis has to be non-empty")

  shape::checkDimensions(input->rankOf(), &axis);
  auto longAxis = ArrayUtils::toLongVector(axis);

  auto means = input->reduceAlongDimension(reduce::Mean, &axis, true);
  REQUIRE_TRUE(means != nullptr, 0, "STANDARDIZE_BP OP: failed to compute mean along dimension");

  auto stdevRaw = input->varianceAlongDimension(variance::SummaryStatsStandardDeviation, false, &axis);
  REQUIRE_TRUE(stdevRaw != nullptr, 0, "STANDARDIZE_BP OP: failed to compute standard deviation along dimension");

  // Reshape stdev to match means shape for broadcasting (use reshape instead of reshapei)
  auto meansShape = means->getShapeAsVector();
  auto stdev = stdevRaw->reshape(stdevRaw->ordering(), *meansShape);
  delete meansShape;
  delete stdevRaw;

  // When stdev == 0, replace with 1 to match the forward pass zero-stdev handling.
  // This prevents Inf in the backward pass when dividing by zero stdev.
  ExtraArguments zeroStdevBpArgs({0.0, 1.0, 1e-6, 0.0});
  stdev->applyTransform(transform::SameOps::CompareAndSetTransform, stdev, &zeroStdevBpArgs);

  eps->applyTrueBroadcast(sd::BroadcastOpsTuple::Divide(), stdev, output, false);

  auto sum = output->reduceAlongDimension(reduce::Sum, &axis, true);
  REQUIRE_TRUE(sum != nullptr, 0, "STANDARDIZE_BP OP: failed to compute sum along dimension");

  NDArray dldu_sum = -(*sum);

  NDArray dldx_u(input->shapeInfo(), false, block.launchContext());
  std::vector<NDArray *> meanBpArgs = {input, &dldu_sum};
  std::vector<NDArray *> meanBpOutput = {&dldx_u};
  std::vector<double> meanBpTArgs = {};
  std::vector<bool> meanBpBArgs = {};

  sd::ops::reduce_mean_bp meanBp;
  meanBp.execute(meanBpArgs, meanBpOutput, meanBpTArgs, longAxis, meanBpBArgs);
  *output += dldx_u;

  // (eps * (means - input) / (stdev * stdev))
  NDArray tmp(eps->shapeInfo(), false, block.launchContext());
  means->applyTrueBroadcast(sd::BroadcastOpsTuple::Subtract(), input, &tmp, false);
  tmp.applyPairwiseTransform(sd::pairwise::Multiply, eps, &tmp);
  stdev->applyPairwiseTransform(sd::pairwise::Multiply, stdev, stdev);
  tmp.applyTrueBroadcast(sd::BroadcastOpsTuple::Divide(), stdev, &tmp, false);

  auto dlds_sum = tmp.reduceAlongDimension(reduce::Sum, &axis, true);
  REQUIRE_TRUE(dlds_sum != nullptr, 0, "STANDARDIZE_BP OP: failed to compute dlds_sum along dimension");

  NDArray dldx_s(input->shapeInfo(), false, block.launchContext());
  std::vector<NDArray *> stdevBpArgs = {input, dlds_sum};
  std::vector<NDArray *> stdevBpOutput = {&dldx_s};
  std::vector<double> stdevBpTArgs = {};
  std::vector<bool> stdevBpBArgs = {};
  sd::ops::reduce_stdev_bp stdevBp;
  stdevBp.execute(stdevBpArgs, stdevBpOutput, stdevBpTArgs, longAxis, stdevBpBArgs);
  *output += dldx_s;

  output->applyScalar(sd::scalar::ReplaceNans, 0, output);

  // No host wait before these frees: DataBuffer::prepareSpecialFree orders the free stream
  // (including the DSP free stream during a gap op) after each buffer's write event, its
  // recorded use streams, this thread's exec stream and the DSP gap stream, so
  // sum/means/stdev/dlds_sum are reclaimed only after the kernels above finish reading them.

  delete sum;
  delete means;
  delete stdev;
  delete dlds_sum;

  return sd::Status::OK;
}

DECLARE_TYPES(standardize_bp) {
  // The axes of the three-input form (x, axes, dL/dz) are read as numbers; in the two-input form input 1 is dL/dz.
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {1}, 3, 3);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  // The gradient of a normalization, written whole (an empty input's gradient is empty), as layer_norm_bp and
  // batchnorm_bp state.
  getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

DECLARE_SHAPE_FN(standardize_bp) {
  auto in = inputShape->at(0);
  // dL/dx has the input's shape. It keeps the input's type whenever that type is floating; an integer or boolean
  // input's gradient takes the joined floating type of the input and dL/dz (widened_gradient_operands.h), which the
  // floating-only output admits.
  const DataType own = ArrayOptions::dataType(in);
  const DataType gradientType = helpers::widenedGradientType(
      own, joinedFloatingOutputType(*this->getOpDescriptor(),
                                    std::vector<DataType>{own, ArrayOptions::dataType(inputShape->at(
                                                                   block.width() == 3 ? 2 : 1))}));
  sd::LongType *out;
  COPY_SHAPE(in, out);
  if (gradientType != own) ArrayOptions::setDataType(out, gradientType);
  auto result = CONSTANT(out);
  delete[] out;

  return SHAPELIST(result);
}

}  // namespace ops
}  // namespace sd

#endif
