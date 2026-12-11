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
#include <helpers/ShapeUtils.h>
#include <system/env_functions.h>

#include <ops/declarable/LegacyBroadcastOp.h>
#include <ops/declarable/helpers/axis.h>
#include <ops/declarable/OpRegistrator.h>
#include <legacy/NativeOpExecutioner.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
Status LegacyBroadcastOp::validateAndExecute(Context &block) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);

  auto z = OUTPUT_VARIABLE(0);

  NDArray::prepareSpecialUse({z}, {x, y});

  std::vector<LongType> dims(*block.getAxis());
  if (dims.size() == 0 && block.width() > 2) {
    auto axis = INPUT_VARIABLE(2);
    helpers::adjustAxis(x->rankOf(), axis, dims);
  } else if (!dims.empty()) {
    helpers::adjustAxis(x->rankOf(), dims);
  }
  if (dims.size() > 0) std::sort(dims.begin(), dims.end());

  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();

  auto packX = ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(), &dims);

  auto tadLen = shape::length(packX->primaryShapeInfo());
  REQUIRE_TRUE(tadLen == y->lengthOf(), 0,
               "Length of broadcast TAD should be equal to length of Y operand, but got [%i] vs [%i]", tadLen,
               (int)y->lengthOf());

  PointersManager manager(block.launchContext(), "LegacyBroadcastOp");
  auto pTadShape = sd::env_isCPU()
                       ? packX->primaryShapeInfo()
                       : packX->specialShapeInfo();
  auto pTadOffsets = sd::env_isCPU()
                         ? packX->primaryOffsets()
                         : packX->specialOffsets();

  if (x == z)
    NativeOpExecutioner::execBroadcast(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x),
                                       sd::LegacyTensorArg::fromArray(y), sd::LegacyTensorArg::fromArray(z),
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
                           : packZ->specialOffsets();

    NativeOpExecutioner::execBroadcast(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x),
                                       sd::LegacyTensorArg::fromArray(y), sd::LegacyTensorArg::fromArray(z),
                                       dims.data(), dims.size(), pTadShape, pTadOffsets,
                                       zTadShape, zTadOffsets);
  }

  NDArray::registerSpecialUse({z}, {x, y});

  traceExecIfNeeded(block);

  STORE_RESULT(*z);

  return Status::OK;
}

LegacyBroadcastOp::LegacyBroadcastOp() : LegacyOp(2) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_AXIS_TAD_OPERANDS);
  // Shape fn copies input(0)'s shapeInfo; broadcast axes are arguments, never a shape-defining tensor value.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyBroadcastOp::LegacyBroadcastOp(int opNum) : LegacyOp(2, opNum) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_AXIS_TAD_OPERANDS);
  // Shape fn copies input(0)'s shapeInfo; broadcast axes are arguments, never a shape-defining tensor value.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyOp *LegacyBroadcastOp::clone() { return new LegacyBroadcastOp(this->_opNum); }

/**
 *   If external NDArray wasn't specified - the same shape is returned by all broadcast ops.
 */
ShapeList *LegacyBroadcastOp::calculateOutputShape(ShapeList *inputShape, Context &block) {
  // the constant cache copies the shape; an ALLOCATE'd copy handed to CONSTANT was never released
  return SHAPELIST(CONSTANT(inputShape->at(0)));
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
