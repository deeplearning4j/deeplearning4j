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
#include <array/DataTypeUtils.h>
#include <ops/declarable/LegacyTransformFloatOp.h>
#include <ops/declarable/OpRegistrator.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
LegacyTransformFloatOp::LegacyTransformFloatOp() : LegacyOp(1) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  // Shape fn re-types input(0)'s shapeInfo to a floating type; no tensor value is ever read for the shape.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyTransformFloatOp::LegacyTransformFloatOp(int opNum) : LegacyOp(1, opNum) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  // Shape fn re-types input(0)'s shapeInfo to a floating type; no tensor value is ever read for the shape.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyOp *LegacyTransformFloatOp::clone() { return new LegacyTransformFloatOp(this->_opNum); }

void LegacyTransformFloatOp::registerTypes() {
  // Transform-float ops produce a floating result for any input, as
  // calculateOutputShape allocates (pickFloatingType). Set here, not in the
  // constructor: initializeDescriptor() runs registerTypes() after construction
  // and the DeclarableOp default would restore same mode.
  this->getOpDescriptor()->setSameMode(false);
  this->getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
  this->getOpDescriptor()->setAllowedInputTypes(ANY);
}

Status LegacyTransformFloatOp::validateAndExecute(Context &block) {
  platforms::LegacyHelperScope helperPolicy(block);
  auto input = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  NDArray::prepareSpecialUse({z}, {input});

  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();

  // The op's arguments are values here; the executioner's hook sees them only as an extraParams
  // buffer, device memory on a device engine (LegacyTransformStrictOp::validateAndExecute).
  if (!block.getTArguments()->empty() &&
      OpRegistrator::getInstance().tryInvokeHelperLegacy(
          platforms::LegacyOpFamily::TRANSFORM_FLOAT, opNum, block.launchContext(), input->buffer(),
          input->shapeInfo(), input->specialBuffer(), z->buffer(), z->shapeInfo(), z->specialBuffer(),
          /*extraParams=*/nullptr, block.getTArguments())) {
    NDArray::registerSpecialUse({z}, {input});
    STORE_RESULT(*z);
    traceExecIfNeeded(block);
    return Status::OK;
  }

  const auto* tArgs = block.getTArguments();
  if (tArgs->empty()) {
    NativeOpExecutioner::execTransformFloat(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(input),
                                            sd::LegacyTensorArg::fromArray(z), nullptr);
  } else {
    ExtraArguments extras(*tArgs);
    NativeOpExecutioner::execTransformFloat(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(input),
                                            sd::LegacyTensorArg::fromArray(z), extras.argumentsAsT(z->dataType()));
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
ShapeList *LegacyTransformFloatOp::calculateOutputShape(ShapeList *inputShape, Context &block) {
  auto inShape = inputShape->at(0);
  const auto outputType = DataTypeUtils::pickFloatingType(ArrayOptions::dataType(inShape));
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outputType, inShape));
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
