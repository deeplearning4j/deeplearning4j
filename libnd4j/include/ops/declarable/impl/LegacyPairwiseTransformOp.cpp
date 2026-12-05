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
// Created by raver119 on 16.10.2017.
//
#include <helpers/ShapeUtils.h>
#include <ops/declarable/LegacyPairwiseTransformOp.h>
#include <graph/LegacyOpTypeCodes.h>
#include <ops/declarable/OpRegistrator.h>
#include <legacy/NativeOpExecutioner.h>
namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
LegacyPairwiseTransformOp::LegacyPairwiseTransformOp() : LegacyOp(2) {
  this->getOpDescriptor()->allowInplace(true);
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_SCALAR_OR_SAME_SHAPE_OPERANDS);
  // Shape fn copies input(0)'s shapeInfo; no tensor value is ever read for the shape.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyPairwiseTransformOp::LegacyPairwiseTransformOp(int opNum) : LegacyOp(2, opNum) {
  this->getOpDescriptor()->allowInplace(true);
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_SCALAR_OR_SAME_SHAPE_OPERANDS);
  // Shape fn copies input(0)'s shapeInfo; no tensor value is ever read for the shape.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyOp *LegacyPairwiseTransformOp::clone() { return new LegacyPairwiseTransformOp(this->_opNum); }

Status LegacyPairwiseTransformOp::validateAndExecute(Context &block) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  NDArray::prepareSpecialUse({z}, {x, y});

  if (!x->isSameShape(y))
    REQUIRE_TRUE(x->isSameShape(y) || y->isScalar(), 0,
                 "Node_%i: For Pairwise transforms shapes of both operands should be equal but got %s vs %s",
                 block.getNodeId(), ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str());

  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();

  const auto* tArgs = block.getTArguments();
  const int requiredParams = graph::legacyRequiredParamCount(graph::LEGACY_PAIRWISE_TRANSFORM, opNum);
  REQUIRE_TRUE(static_cast<int>(tArgs->size()) >= requiredParams, 0,
               "LegacyPairwiseTransformOp: opNum %d reads %d extraParams, got %d", opNum, requiredParams,
               static_cast<int>(tArgs->size()));

  if (tArgs->empty()) {
    NativeOpExecutioner::execPairwiseTransform(
        block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x), sd::LegacyTensorArg::fromArray(y),
        sd::LegacyTensorArg::fromArray(z), nullptr);
  } else {
    ExtraArguments extras(*tArgs);
    NativeOpExecutioner::execPairwiseTransform(
        block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x), sd::LegacyTensorArg::fromArray(y),
        sd::LegacyTensorArg::fromArray(z),
        extras.argumentsAsT(graph::legacyParamStorage(graph::LEGACY_PAIRWISE_TRANSFORM, opNum, z->dataType())));
  }

  NDArray::registerSpecialUse({z}, {x, y});
  STORE_RESULT(*z);

  return Status::OK;
}

/**
 *   Output shape of PWT operations always the same as input[0] shape, no exclusions.
 */
ShapeList *LegacyPairwiseTransformOp::calculateOutputShape(ShapeList *inputShape, Context &block) {
  auto inShape = inputShape->at(0);

  LongType *newShape;
  COPY_SHAPE(inShape, newShape);

  auto result = CONSTANT(newShape);
  delete[] newShape;
  return SHAPELIST(result);
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
