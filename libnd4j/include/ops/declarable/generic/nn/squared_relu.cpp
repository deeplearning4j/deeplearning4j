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
// Squared ReLU op definition
// Forward:  out = max(0, x)^2
// Backward: dIn = dOut * 2 * x * (x > 0)
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_squared_relu)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/squared_relu.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(squared_relu, 1, 1, true, 0, 0) {
  auto input  = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  helpers::squaredRelu(block.launchContext(), input, output);

  return sd::Status::OK;
}

DECLARE_TYPES(squared_relu) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
  getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION);
}

DECLARE_SHAPE_FN(squared_relu) {
  auto inShape = inputShape->at(0);
  auto outShape = ConstantShapeHelper::getInstance().createShapeInfo(
      ArrayOptions::dataType(inShape),
      shape::order(inShape),
      shape::rank(inShape),
      shape::shapeOf(inShape));
  return SHAPELIST(outShape);
}

CUSTOM_OP_IMPL(squared_relu_bp, 2, 1, true, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto dLdO  = INPUT_VARIABLE(1);
  auto dLdI  = OUTPUT_VARIABLE(0);

  // The helpers take dLdO in the input's type, as lrelu_bp and thresholdedrelu_bp do.
  if (dLdO->dataType() != input->dataType()) {
    auto dLdOCast = dLdO->cast(input->dataType());
    helpers::squaredReluBp(block.launchContext(), input, dLdOCast, dLdI);
    // The helper's kernel reads the cast copy asynchronously on the op's stream: retire it on that stream instead of
    // returning its storage to the pool with a plain delete.
    MmulHelper::deleteTemporary(dLdOCast);
  } else {
    helpers::squaredReluBp(block.launchContext(), input, dLdO, dLdI);
  }

  return sd::Status::OK;
}

DECLARE_TYPES(squared_relu_bp) {
  // x and dL/dz both arrive in the output's type (ADR-0131): x's own floating type, or dL/dz's when x is not
  // floating (the shape function below), so neither is narrowed.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL});
  getOpDescriptor()->setValueInputs({0, 1});
  getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION |
                               OP_TRAIT_BACKWARD | OP_TRAIT_SCALAR_OR_LENGTH_OPERANDS);
}

DECLARE_SHAPE_FN(squared_relu_bp) {
  auto inShape = inputShape->at(0);
  std::vector<DataType> inputTypes;
  for (int i = 0; i < inputShape->size(); i++) inputTypes.push_back(ArrayOptions::dataType(inputShape->at(i)));
  auto outShape = ConstantShapeHelper::getInstance().createShapeInfo(
      pickOutputDataType(*getOpDescriptor(), 0, ArrayOptions::dataType(inShape), inputTypes, *block.getBArguments()),
      shape::order(inShape),
      shape::rank(inShape),
      shape::shapeOf(inShape));
  return SHAPELIST(outShape);
}

}  // namespace ops
}  // namespace sd

#endif
