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
//  @author raver119@gmail.com
//

#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
#if NOT_EXCLUDED(OP_clipbynorm)

#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/transforms.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

namespace sd {
namespace ops {

// The clip value is the floating-point argument or, without one, an operand (x, clip[, axes]): the form
// NDBase.clipByNorm(x, clipValue, dimensions) and ClipByNorm(x, clip, dims) pass. The T argument count is therefore
// optional (-2), never a required 1: validateArguments would refuse every operand-form call before the body read it.
CONFIGURABLE_OP_IMPL(clipbynorm, 1, 1, false, -2, 0) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);
  // The axes are the integer arguments or, without any, an axes operand at input 2 (x, clip, axes: the form
  // NDBase.clipByNorm(x, clipValue, dimensions) passes); none means every axis.
  std::vector<LongType> dims = *block.getIArguments();
  if (dims.empty() && block.width() > 2) dims = INPUT_VARIABLE(2)->asVectorT<LongType>();
  const bool isInplace = block.isInplace();
  if (block.numT() > 0) {
    auto clipNorm = NDArrayFactory::create(output->dataType(), T_ARG(0), block.launchContext());
    helpers::clipByNorm(block.launchContext(), input, output, dims, clipNorm, isInplace, false);
    delete clipNorm;
  } else {
    REQUIRE_TRUE(block.width() > 1, 0,
                 "clipbynorm: the clip value is the floating point argument or input 1 (x, clip), but neither was "
                 "given");
    auto clipNorm = INPUT_VARIABLE(1);
    helpers::clipByNorm(block.launchContext(), input, output, dims, clipNorm, isInplace, false);
  }

  return Status::OK;
}

// As the forward: the clip value is the floating-point argument or input 2, so the T argument count is optional (-2).
CUSTOM_OP_IMPL(clipbynorm_bp, 2, 1, false, -2, 0) {
  auto input = INPUT_VARIABLE(0);
  auto gradO = INPUT_VARIABLE(1);

  auto gradI = OUTPUT_VARIABLE(0);
  // The axes are the integer arguments or, without any, an axes operand at input 3 (x, gradO, clip, axes), as the
  // forward takes them from its input 2; none means every axis.
  std::vector<LongType> dims = *block.getIArguments();
  if (dims.empty() && block.width() > 3) dims = INPUT_VARIABLE(3)->asVectorT<LongType>();
  if (block.numT() > 0) {
    auto clipNorm = NDArrayFactory::create(gradI->dataType(), T_ARG(0), block.launchContext());
    helpers::clipByNormBp(block.launchContext(), input, gradO, gradI, dims, clipNorm, false);
    delete clipNorm;
  } else {
    // An operand clip value is input 2 (x, gradO, clip), as clipbyavgnorm_bp reads it; input 1 is the gradient.
    REQUIRE_TRUE(block.width() > 2, 0,
                 "clipbynorm_bp: the clip value is the floating point argument or input 2 (x, gradO, clip), but "
                 "neither was given");
    const auto clipNorm = INPUT_VARIABLE(2);
    helpers::clipByNormBp(block.launchContext(), input, gradO, gradI, dims, clipNorm, false);
  }

  return Status::OK;
}

DECLARE_SHAPE_FN(clipbynorm_bp) {
  // dL/dx has gradO's shape and type: the gradient is computed in the join of x's, gradO's and its own type and rounded
  // into it (helpers clipByNormBp). Widen only: a non-floating gradO, whose type the floating-only output rejects, gives
  // the joined floating type of x and gradO (widened_gradient_operands.h).
  auto gradO = inputShape->at(1);
  const DataType own = ArrayOptions::dataType(gradO);
  const DataType type = helpers::widenedGradientType(
      own, joinedFloatingOutputType(*this->getOpDescriptor(),
                                    std::vector<DataType>{ArrayOptions::dataType(inputShape->at(0)), own}));
  if (type == own) return SHAPELIST(CONSTANT(gradO));
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(type, gradO));
}

DECLARE_TYPES(clipbynorm) {
  // The axes operand (input 2 of x, clip, axes) is read as numbers (ADR-0166 "Input roles").
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {2}, 3);
  // FP8 (ADR-0166): no FP8 kernel and x is no VALUE input; an FP8 x converts exactly to FLOAT32.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_TYPES(clipbynorm_bp) {
  // The axes operand (input 3 of x, gradO, clip, axes) is read as numbers (ADR-0166 "Input roles").
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {3}, 4);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      // Any gradO: clipByNormBp converts every operand up to the join, and the shape function widens a non-floating
      // gradO's gradient to a floating type.
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, {ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_BACKWARD);
}
}  // namespace ops
}  // namespace sd

#endif
