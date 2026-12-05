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
#if NOT_EXCLUDED(OP_tile_to_shape)

#include <ops/declarable/headers/shape.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(tile_to_shape, 1, 1, false, 0, -1) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  std::vector<LongType> outShape(block.getIArguments()->begin(), block.getIArguments()->end());

  if (block.isInplace()) {
    input->tileToShape(outShape, *input);
  } else {
    input->tileToShape(outShape, *output);
  }

  return Status::OK;
}

DECLARE_SHAPE_FN(tile_to_shape) {
  auto in = inputShape->at(0);

  // output shape always equals to arguments

  auto conv = ArrayUtils::toLongVector(*block.getIArguments());

  auto newShape =
      ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(in), shape::order(in), conv);

  return SHAPELIST(newShape);
}

DECLARE_TYPES(tile_to_shape) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // An FP8 call tiles without reading values: a bit-exact storage copy (OpDescriptor.h Fp8Legalization).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::STORAGE_COPY);
  getOpDescriptor()->setAllowedInputTypes(ANY)->setSameMode(true);
  // Shape fn reads only iArgs (the target shape is baked in, never a tensor value).
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setShapeValueInputs({});
}

DECLARE_TYPES(tile_to_shape_bp) {

  getOpDescriptor()->setAllowedInputTypes(ANY)->setAllowedOutputTypes({ALL_FLOATS});
  // Shape fn copies input(0)'s shapeInfo unchanged; no tensor values are read.
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  getOpDescriptor()->setShapeValueInputs({});
}

CUSTOM_OP_IMPL(tile_to_shape_bp, 2, 1, true, 0, -1) {
  auto input = INPUT_VARIABLE(0);
  auto epsNext = INPUT_VARIABLE(1);

  auto gradX = OUTPUT_VARIABLE(0);

  auto axisX = ShapeUtils::evalBroadcastBackwardAxis(input->shapeInfo(), epsNext->shapeInfo());
  // FIX ME: reduceAlongDimension should have a signature with result pass to avoid assigning twice
  if (!axisX.empty()) {
    auto tempRes = epsNext->reduceAlongDimension(reduce::Sum, &axisX);
    gradX->assign(tempRes);
    delete tempRes;
  } else
    gradX->assign(epsNext);

  STORE_RESULT(gradX);

  return Status::OK;
}

DECLARE_SHAPE_FN(tile_to_shape_bp) {
  auto in = inputShape->at(0);

  // dL/dx is the sum of dL/dz over the tiled axes, the only value input (no input value is read). It keeps x's type
  // whenever that type is floating; an integer or boolean x's gradient takes dL/dz's joined floating type
  // (widened_gradient_operands.h), which the floating-only output admits.
  const DataType own = ArrayOptions::dataType(in);
  const DataType gradientType = helpers::widenedGradientType(
      own, joinedFloatingOutputType(*this->getOpDescriptor(),
                                    std::vector<DataType>{ArrayOptions::dataType(inputShape->at(1))}));
  if (gradientType == own) return SHAPELIST(CONSTANT(in));
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(gradientType, in));
}
}  // namespace ops
}  // namespace sd

#endif
