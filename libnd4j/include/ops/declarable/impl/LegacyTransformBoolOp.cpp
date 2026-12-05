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
#include <legacy/NativeOpExecutioner.h>
#include <ops/declarable/LegacyTransformBoolOp.h>
#include <graph/LegacyOpTypeCodes.h>

#include <ops/declarable/OpRegistrator.h>
#include <system/op_enums.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
LegacyTransformBoolOp::LegacyTransformBoolOp() : LegacyOp(1) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  // Shape fn casts input(0)'s shapeInfo to BOOL; no tensor value is ever read for the shape.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyTransformBoolOp::LegacyTransformBoolOp(int opNum) : LegacyOp(1, opNum) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  // Shape fn casts input(0)'s shapeInfo to BOOL; no tensor value is ever read for the shape.
  this->getOpDescriptor()->setShapeValueInputs({});
  // Not is logical negation, the same equation as the declarable boolean_not
  // (sd.not() records this legacy tuple). The op table aliases it to that row.
  if (opNum == static_cast<int>(sd::transform::Not))
    this->getOpDescriptor()->addTraits(OP_TRAIT_LOGICAL);
}

LegacyOp *LegacyTransformBoolOp::clone() { return new LegacyTransformBoolOp(this->_opNum); }

void LegacyTransformBoolOp::registerTypes() {
  // Transform-bool ops (isnan, isinf, isfinite, etc.) produce BOOL output regardless of input type.
  this->getOpDescriptor()->setSameMode(false);
  this->getOpDescriptor()->setAllowedOutputTypes({BOOL});
  this->getOpDescriptor()->setAllowedInputTypes(ANY);
}

Status LegacyTransformBoolOp::validateAndExecute(Context &block) {
  auto input = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  NDArray::prepareSpecialUse({z}, {input});

  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();

  const auto* tArgs = block.getTArguments();
  if (tArgs->empty()) {
    NativeOpExecutioner::execTransformBool(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(input),
                                           sd::LegacyTensorArg::fromArray(z), nullptr);
  } else {
    ExtraArguments extras(*tArgs);
    NativeOpExecutioner::execTransformBool(
        block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(input),
        sd::LegacyTensorArg::fromArray(z),
        extras.argumentsAsT(graph::legacyParamStorage(graph::LEGACY_TRANSFORM_BOOL, opNum, input->dataType())));
  }

  NDArray::registerSpecialUse({z}, {input});
  STORE_RESULT(*z);
  traceExecIfNeeded(block);

  return Status::OK;
}

/**
 * For transform operations, output shape always equals to input shape. With just a few exclusions, like im2col and
 * col2im. But these ops already have CustomOp implementations.
 *
 */
ShapeList *LegacyTransformBoolOp::calculateOutputShape(ShapeList *inputShape, Context &block) {
  auto inShape = inputShape->at(0);
  auto ret = SHAPELIST(ConstantShapeHelper::getInstance().castToDataType(inShape, BOOL));
  return ret;
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
