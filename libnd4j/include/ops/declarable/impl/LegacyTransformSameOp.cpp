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
#include <ops/declarable/LegacyTransformSameOp.h>
#include <graph/LegacyOpTypeCodes.h>
#include <ops/declarable/OpRegistrator.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
LegacyTransformSameOp::LegacyTransformSameOp() : LegacyOp(1) {
  this->getOpDescriptor()->allowInplace(true);
  this->getOpDescriptor()->setSameMode(true);
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  // Shape fn copies input(0)'s shapeInfo; no tensor value is ever read for the shape.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyTransformSameOp::LegacyTransformSameOp(int opNum) : LegacyOp(1, opNum) {
  this->getOpDescriptor()->allowInplace(true);
  this->getOpDescriptor()->setSameMode(true);
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  // Shape fn copies input(0)'s shapeInfo; no tensor value is ever read for the shape.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyOp *LegacyTransformSameOp::clone() { return new LegacyTransformSameOp(this->_opNum); }

Status LegacyTransformSameOp::validateAndExecute(Context &block) {
  platforms::LegacyHelperScope helperPolicy(block);
  auto input = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();

  const auto* tArgs = block.getTArguments();
  const int requiredParams = graph::legacyRequiredParamCount(graph::LEGACY_TRANSFORM_SAME, opNum);
  REQUIRE_TRUE(static_cast<int>(tArgs->size()) >= requiredParams, 0,
               "LegacyTransformSameOp: opNum %d reads %d extraParams, got %d", opNum, requiredParams,
               static_cast<int>(tArgs->size()));

  NDArray::prepareSpecialUse({z}, {input});

  // The op's arguments are values here; the executioner's hook sees them only as an extraParams
  // buffer, device memory on a device engine (LegacyTransformStrictOp::validateAndExecute).
  if (!tArgs->empty() &&
      OpRegistrator::getInstance().tryInvokeHelperLegacy(
          platforms::LegacyOpFamily::TRANSFORM_SAME, opNum, block.launchContext(), input->buffer(),
          input->shapeInfo(), input->specialBuffer(), z->buffer(), z->shapeInfo(), z->specialBuffer(),
          /*extraParams=*/nullptr, tArgs)) {
    NDArray::registerSpecialUse({z}, {input});
    STORE_RESULT(*z);
    traceExecIfNeeded(block);
    return Status::OK;
  }

  if (tArgs->empty()) {
    NativeOpExecutioner::execTransformSame(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(input),
                                           sd::LegacyTensorArg::fromArray(z), nullptr, nullptr, nullptr);
  } else {
    ExtraArguments extras(*tArgs);
    NativeOpExecutioner::execTransformSame(
        block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(input),
        sd::LegacyTensorArg::fromArray(z),
        extras.argumentsAsT(graph::legacyParamStorage(graph::LEGACY_TRANSFORM_SAME, opNum, z->dataType())),
        nullptr, nullptr);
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
ShapeList *LegacyTransformSameOp::calculateOutputShape(ShapeList *inputShape, Context &block) {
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
