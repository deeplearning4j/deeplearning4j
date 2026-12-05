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
// Created by raver119 on 17.10.2017.
//
#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <array/ExtraArguments.h>
#include <graph/LegacyOpTypeCodes.h>
#include <system/env_functions.h>

#include <ops/declarable/LegacyBroadcastBoolOp.h>
#include <ops/declarable/OpRegistrator.h>
#include <legacy/NativeOpExecutioner.h>
#include <system/op_enums.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
Status LegacyBroadcastBoolOp::validateAndExecute(Context &block) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);

  auto z = OUTPUT_VARIABLE(0);

  std::vector<LongType> dims(*block.getIArguments());
  if (dims.size() > 0) std::sort(dims.begin(), dims.end());

  NDArray::prepareSpecialUse({z}, {x, y});

  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();

  // T-args are the functor's extraParams (MatchCondition eps/mode, And/Or/Xor comparator),
  // carried as X -- FLOAT32 for condition params over BOOL storage.
  ExtraArguments extras(*block.getTArguments());
  void *extraParams = extras.argumentsAsT(graph::legacyParamStorage(graph::LEGACY_BROADCAST_BOOL, opNum, x->dataType()));

  auto packX = ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(), &dims);

  PointersManager manager(block.launchContext(), "LegacyBroadcastBoolOp");
  auto pTadShape = sd::env_isCPU()
                   ? packX->primaryShapeInfo()
                   : packX->specialShapeInfo();
  auto pTadOffsets = sd::env_isCPU()
                     ? packX->primaryOffsets()
                     : packX->specialOffsets();

  REQUIRE_TRUE(shape::length(packX->primaryShapeInfo()) == y->lengthOf(), 0,
               "Length of broadcast TAD should be equal to length of Y operand, but got [%i] vs [%i]",
               (int)shape::length(packX->primaryShapeInfo()), (int)y->lengthOf());

  if (x == z)
    NativeOpExecutioner::execBroadcastBool(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x),
                                       sd::LegacyTensorArg::fromArray(y), sd::LegacyTensorArg::fromArray(z), extraParams,
                                       dims.data(), dims.size(), pTadShape, pTadOffsets,
                                       pTadShape, pTadOffsets);
  else {
    // this is rare, but possible use case - X and Z might have different shapes/strides/orders. In this case we prepare
    // and pass separate TAD info

    auto packZ = ConstantTadHelper::getInstance().tadForDimensions(z->shapeInfo(), &dims);

    auto zTadShape = sd::env_isCPU()
                     ? packZ->primaryShapeInfo()
                     : packZ->specialShapeInfo();
    auto zTadOffsets = sd::env_isCPU()
                       ? packZ->primaryOffsets()
                       : packZ->specialOffsets();  //(sd::LongType *) manager.replicatePointer(tadZ.tadOffsets,

    NativeOpExecutioner::execBroadcastBool(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x),
                                       sd::LegacyTensorArg::fromArray(y), sd::LegacyTensorArg::fromArray(z), extraParams,
                                       dims.data(), dims.size(), pTadShape, pTadOffsets,
                                       zTadShape, zTadOffsets);
  }

  NDArray::registerSpecialUse({z}, {x, y});
  STORE_RESULT(*z);
  traceExecIfNeeded(block);

  return Status::OK;
}

LegacyBroadcastBoolOp::LegacyBroadcastBoolOp() : LegacyOp(2) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_COMPARISON |
      OP_TRAIT_FULLY_WRITING | OP_TRAIT_AXIS_TAD_OPERANDS);
  // Shape fn casts input(0)'s shapeInfo to BOOL; broadcast axes are arguments, never a shape-defining tensor value.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyBroadcastBoolOp::LegacyBroadcastBoolOp(int opNum) : LegacyOp(2, opNum) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_COMPARISON |
      OP_TRAIT_FULLY_WRITING | OP_TRAIT_AXIS_TAD_OPERANDS);
  // Shape fn casts input(0)'s shapeInfo to BOOL; broadcast axes are arguments, never a shape-defining tensor value.
  this->getOpDescriptor()->setShapeValueInputs({});
  // And/Or/Xor are logical connectives, the same equations as the declarable
  // boolean_and/boolean_or/boolean_xor; the op table aliases these tuples to
  // those LOGICAL rows.
  if (opNum == static_cast<int>(sd::broadcast::And) || opNum == static_cast<int>(sd::broadcast::Or) ||
      opNum == static_cast<int>(sd::broadcast::Xor))
    this->getOpDescriptor()->addTraits(OP_TRAIT_LOGICAL);
}

LegacyOp *LegacyBroadcastBoolOp::clone() { return new LegacyBroadcastBoolOp(this->_opNum); }

void LegacyBroadcastBoolOp::registerTypes() {
  // Broadcast-bool ops (greater, less, equals, etc.) produce BOOL output regardless of input type.
  this->getOpDescriptor()->setSameMode(false);
  this->getOpDescriptor()->setAllowedOutputTypes({BOOL});
  this->getOpDescriptor()->setAllowedInputTypes(ANY);
}

/**
 *   If external NDArray wasn't specified - the same shape is returned by all broadcast ops.
 */
ShapeList *LegacyBroadcastBoolOp::calculateOutputShape(ShapeList *inputShape, Context &block) {
  auto inShape = inputShape->at(0);
  auto ret = SHAPELIST(ConstantShapeHelper::getInstance().castToDataType(inShape, BOOL));
  return ret;
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
