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
#include <ops/declarable/LegacyPairwiseTransformBoolOp.h>
#include <graph/LegacyOpTypeCodes.h>
#include <ops/declarable/OpRegistrator.h>
#include <legacy/NativeOpExecutioner.h>
#include <system/op_enums.h>
namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
LegacyPairwiseTransformBoolOp::LegacyPairwiseTransformBoolOp() : LegacyOp(2) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_COMPARISON |
      OP_TRAIT_FULLY_WRITING | OP_TRAIT_SCALAR_OR_SAME_SHAPE_OPERANDS);
  // Shape fn casts input(0)'s shapeInfo to BOOL; no tensor value is ever read for the shape.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyPairwiseTransformBoolOp::LegacyPairwiseTransformBoolOp(int opNum) : LegacyOp(2, opNum) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_COMPARISON |
      OP_TRAIT_FULLY_WRITING | OP_TRAIT_SCALAR_OR_SAME_SHAPE_OPERANDS);
  // Shape fn casts input(0)'s shapeInfo to BOOL; no tensor value is ever read for the shape.
  this->getOpDescriptor()->setShapeValueInputs({});
  // And/Or/Xor are logical connectives, the same equations as the declarable
  // boolean_and/boolean_or/boolean_xor; the op table aliases these tuples to
  // those LOGICAL rows.
  if (opNum == static_cast<int>(sd::pairwise::And) || opNum == static_cast<int>(sd::pairwise::Or) ||
      opNum == static_cast<int>(sd::pairwise::Xor))
    this->getOpDescriptor()->addTraits(OP_TRAIT_LOGICAL);
}

LegacyOp *LegacyPairwiseTransformBoolOp::clone() { return new LegacyPairwiseTransformBoolOp(this->_opNum); }

void LegacyPairwiseTransformBoolOp::registerTypes() {
  // Pairwise-bool ops produce BOOL output regardless of input type.
  this->getOpDescriptor()->setSameMode(false);
  this->getOpDescriptor()->setAllowedOutputTypes({BOOL});
  this->getOpDescriptor()->setAllowedInputTypes(ANY);
}

Status LegacyPairwiseTransformBoolOp::validateAndExecute(Context &block) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  NDArray::prepareSpecialUse({z}, {x, y});

  if (!x->isSameShape(y))
    REQUIRE_TRUE(x->isSameShape(y) || y->isScalar() || x->lengthOf() == y->lengthOf(), 0,
                 "Node_%i: For Pairwise transforms shapes or lengths of both operands should be equal but got %s vs %s",
                 block.getNodeId(), ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str());

  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();

  const auto* tArgs = block.getTArguments();
  if (tArgs->empty()) {
    NativeOpExecutioner::execPairwiseBoolTransform(
        block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x), sd::LegacyTensorArg::fromArray(y),
        sd::LegacyTensorArg::fromArray(z), nullptr);
  } else {
    ExtraArguments extras(*tArgs);
    NativeOpExecutioner::execPairwiseBoolTransform(
        block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x), sd::LegacyTensorArg::fromArray(y),
        sd::LegacyTensorArg::fromArray(z),
        extras.argumentsAsT(graph::legacyParamStorage(graph::LEGACY_PAIRWISE_BOOL, opNum, x->dataType())));
  }

  NDArray::registerSpecialUse({z}, {x, y});
  STORE_RESULT(*z);
  traceExecIfNeeded(block);

  return Status::OK;
}

/**
 *   Output shape of PWT operations always the same as input[0] shape, no exclusions.
 */
ShapeList *LegacyPairwiseTransformBoolOp::calculateOutputShape(ShapeList *inputShape, Context &block) {
  auto inShape = inputShape->at(0);
  auto ret = SHAPELIST(ConstantShapeHelper::getInstance().castToDataType(inShape, BOOL));
  return ret;
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
