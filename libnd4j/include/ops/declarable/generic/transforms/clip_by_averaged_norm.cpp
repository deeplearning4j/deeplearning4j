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
// @author raver119@gmail.com
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
#if NOT_EXCLUDED(OP_clipbyavgnorm)

#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/transforms.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CONFIGURABLE_OP_IMPL(clipbyavgnorm, -1, 1, false, -2, 0) {
  // block.width() counts the inputs of either execution path; block.inputs() holds only a graph's input references,
  // and is empty when the op runs from given arrays (Java's exec), which then read a clip argument it did not have
  if (block.width() > 1) {
    auto input = INPUT_VARIABLE(0);
    auto clipNorm = INPUT_VARIABLE(1);
    auto output = OUTPUT_VARIABLE(0);
    const bool isInplace = block.isInplace();
    helpers::clipByNorm(block.launchContext(), input, output, *block.getIArguments(), clipNorm, isInplace, true);
  } else {
    REQUIRE_TRUE(block.numT() > 0, 0,
                 "clipbyavgnorm: the clip value is the floating point argument or input 1 (x, clip), but neither was "
                 "given");
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    const bool isInplace = block.isInplace();
    // In the output's type, as clipbynorm and both backward ops create theirs
    auto clipNorm = NDArrayFactory::create(output->dataType(), T_ARG(0), block.launchContext());

    helpers::clipByNorm(block.launchContext(), input, output, *block.getIArguments(), clipNorm, isInplace, true);
    delete clipNorm;
  }

  return sd::Status::OK;
}

DECLARE_TYPES(clipbyavgnorm) {
  // FP8 (ADR-0166): no FP8 kernel and x is no VALUE input; an FP8 x converts exactly to FLOAT32.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
}

//////////////////////////////////////////////////////////////////////////
// The clip value is the floating-point argument or input 2 (x, gradO, clip), so the T argument count is optional (-2):
// -1 (at least one) refused every operand-form call before the body read input 2.
CUSTOM_OP_IMPL(clipbyavgnorm_bp, -2, 1, false, -2, 0) {
  auto input = INPUT_VARIABLE(0);
  auto gradO = INPUT_VARIABLE(1);

  auto gradI = OUTPUT_VARIABLE(0);
  // block.width(), as in the forward op: block.inputs() is empty for an op run from given arrays
  if (block.width() > 2) {
    const auto clipNorm = INPUT_VARIABLE(2);
    helpers::clipByNormBp(block.launchContext(), input, gradO, gradI, *block.getIArguments(), clipNorm, true);
  } else {
    REQUIRE_TRUE(block.numT() > 0, 0,
                 "clipbyavgnorm_bp: the clip value is the floating point argument or input 2 (x, gradO, clip), but "
                 "neither was given");
    auto clipNorm = NDArrayFactory::create(gradI->dataType(), T_ARG(0), block.launchContext());
    helpers::clipByNormBp(block.launchContext(), input, gradO, gradI, *block.getIArguments(), clipNorm, true);
    delete clipNorm;
  }

  return sd::Status::OK;
}

//////////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(clipbyavgnorm_bp) {
  // As clipbynorm_bp: gradO's shape and type, a non-floating gradO's gradient widened to the joined floating type of x
  // and gradO (widened_gradient_operands.h).
  auto gradO = inputShape->at(1);
  const DataType own = ArrayOptions::dataType(gradO);
  const DataType type = helpers::widenedGradientType(
      own, joinedFloatingOutputType(*this->getOpDescriptor(),
                                    std::vector<DataType>{ArrayOptions::dataType(inputShape->at(0)), own}));
  if (type == own) return SHAPELIST(CONSTANT(gradO));
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(type, gradO));
}

DECLARE_TYPES(clipbyavgnorm_bp) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      // Any gradO, as clipbynorm_bp.
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, {ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_BACKWARD);
}

}  // namespace ops
}  // namespace sd

#endif
