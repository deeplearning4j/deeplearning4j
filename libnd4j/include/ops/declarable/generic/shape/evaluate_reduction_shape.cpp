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
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_evaluate_reduction_shape)

#include <ops/declarable/headers/shape.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(evaluate_reduction_shape, 2, 1, false, 0, 0) {
  auto inputShape = INPUT_VARIABLE(0);
  auto axis = INPUT_VARIABLE(1)->asVectorT<LongType>();
  auto keepDims = block.numB() > 0 ? B_ARG(0) : false;
  auto oldFormat = block.numB() > 1 ? B_ARG(1) : false;
  auto output = OUTPUT_VARIABLE(0);

  auto shape = inputShape->asVectorT<LongType>();

  auto tempShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(INT64, 'c', shape);
  auto tempReductionShapeInfo =
      ShapeUtils::evalReduceShapeInfo('c', &axis, tempShapeInfo, keepDims, oldFormat, block.workspace());

  REQUIRE_TRUE(output->lengthOf() == shape::rank(tempReductionShapeInfo), 0,
               "evaluate_reduction_shape: output length should be %i, but got %i instead",
               shape::rank(tempReductionShapeInfo), output->lengthOf());

  for (int e = 0; e < shape::rank(tempReductionShapeInfo); e++) output->p(e, tempReductionShapeInfo[e + 1]);

  return Status::OK;
}

DECLARE_TYPES(evaluate_reduction_shape) {

  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setAllowedOutputTypes(0, INT64);
  // Both shape and axis VALUES are read on the host, not just tensor shape info.
  // Their contents can change while the output vector retains the same length.
  getOpDescriptor()->addTraits(OP_TRAIT_SHAPE_ONLY_OUTPUT | OP_TRAIT_CONSTANT_GENERATION |
                               OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_HOST_READBACK);
}

DECLARE_SHAPE_FN(evaluate_reduction_shape) {
  auto axis = INPUT_VARIABLE(1)->asVectorT<int>();

  auto keepDims = block.numB() > 0 ? B_ARG(0) : false;
  auto oldFormat = block.numB() > 1 ? B_ARG(1) : false;

  LongType length = shape::length(inputShape->at(0));

  if (keepDims) {
    if (oldFormat) {
      // for oldFormat we can't go below rank 2
      length = sd::math::sd_max(2, length);
    }
  } else {
    length -= axis.size();
    if (oldFormat) {
      length = sd::math::sd_max(2, length);
    }
  }

  return SHAPELIST(ConstantShapeHelper::getInstance().vectorShapeInfo(length, sd::DataType::INT64));
}
}  // namespace ops
}  // namespace sd
#endif
