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
#include <ops/declarable/LegacyTransformAnyOp.h>

#include <ops/declarable/OpRegistrator.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
LegacyTransformAnyOp::LegacyTransformAnyOp() : LegacyOp(1) {
  this->getOpDescriptor()->allowInplace(true);
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_IDENTITY | OP_TRAIT_UNARY_ELEMENTWISE |
      OP_TRAIT_FULLY_WRITING | OP_TRAIT_STRUCTURAL_MOVE);
  // Shape fn copies input(0)'s shapeInfo; no tensor value is ever read for the shape.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyTransformAnyOp::LegacyTransformAnyOp(int opNum) : LegacyOp(1, opNum) {
  this->getOpDescriptor()->allowInplace(true);
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_IDENTITY | OP_TRAIT_UNARY_ELEMENTWISE |
      OP_TRAIT_FULLY_WRITING | OP_TRAIT_STRUCTURAL_MOVE);
  // Shape fn copies input(0)'s shapeInfo; no tensor value is ever read for the shape.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyOp *LegacyTransformAnyOp::clone() { return new LegacyTransformAnyOp(this->_opNum); }

void LegacyTransformAnyOp::registerTypes() {
  // Transform-any ops (Assign / cross-dtype copy) convert any input type into
  // any output type. Set here, not in the constructor: initializeDescriptor()
  // runs registerTypes() after construction and the DeclarableOp default would
  // restore same mode.
  this->getOpDescriptor()->setSameMode(false);
  this->getOpDescriptor()->setAllowedInputTypes(ANY);
  this->getOpDescriptor()->setAllowedOutputTypes(ANY);
}

Status LegacyTransformAnyOp::validateAndExecute(Context &block) {
  auto input = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  NDArray::prepareSpecialUse({z}, {input});

  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();

  const auto* tArgs = block.getTArguments();
  if (tArgs->empty()) {
    NativeOpExecutioner::execTransformAny(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(input),
                                          sd::LegacyTensorArg::fromArray(z), nullptr, false);
  } else {
    ExtraArguments extras(*tArgs);
    NativeOpExecutioner::execTransformAny(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(input),
                                          sd::LegacyTensorArg::fromArray(z), extras.argumentsAsT(z->dataType()), false);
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
ShapeList *LegacyTransformAnyOp::calculateOutputShape(ShapeList *inputShape, Context &block) {
  auto inShape = inputShape->at(0);
  return SHAPELIST(CONSTANT(inShape));
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
