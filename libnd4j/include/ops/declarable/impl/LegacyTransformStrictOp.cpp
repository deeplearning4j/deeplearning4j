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
#include <ops/declarable/LegacyTransformStrictOp.h>
#include <ops/declarable/OpRegistrator.h>
#include <system/op_enums.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
namespace {
// Every legacy wrapper shares the "LegacyOp" descriptor, so a plan slot that
// resolves to one (DSP legacy-first resolution) only sees the activation trait
// the matching declarable op carries if the opNum supplies it.
bool isActivationStrictOp(int opNum) {
  switch (opNum) {
    case transform::Sigmoid:
    case transform::SoftPlus:
    case transform::Tanh:
    case transform::HardTanh:
    case transform::SoftSign:
    case transform::HardSigmoid:
    case transform::RationalTanh:
    case transform::RectifiedTanh:
    case transform::SELU:
    case transform::Swish:
    case transform::LogSigmoid:
    case transform::GELU:
    case transform::PreciseGELU:
    case transform::Mish:
      return true;
    default:
      return false;
  }
}
}  // namespace

LegacyTransformStrictOp::LegacyTransformStrictOp() : LegacyOp(1) {
  this->getOpDescriptor()->allowInplace(true);
  this->getOpDescriptor()->setSameMode(true);
  this->getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
  this->getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
}

LegacyTransformStrictOp::LegacyTransformStrictOp(int opNum) : LegacyOp(1, opNum) {
  this->getOpDescriptor()->allowInplace(true);
  this->getOpDescriptor()->setSameMode(true);
  this->getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
  this->getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  if (isActivationStrictOp(opNum)) this->getOpDescriptor()->addTraits(OP_TRAIT_ACTIVATION);
}

LegacyOp *LegacyTransformStrictOp::clone() { return new LegacyTransformStrictOp(this->_opNum); }

Status LegacyTransformStrictOp::validateAndExecute(Context &block) {
  platforms::LegacyHelperScope helperPolicy(block);
  auto input = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  NDArray::prepareSpecialUse({z}, {input});

  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();

  ExtraArguments extras(*block.getTArguments());
  PointersManager manager(block.launchContext(), "LegacyTransformStrictOp");

  NativeOpExecutioner::execTransformStrict(block.launchContext(), opNum, input->buffer(), input->shapeInfo(),
                                           input->specialBuffer(), input->specialShapeInfo(), z->buffer(),
                                           z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                           extras.argumentsAsT(z->dataType()));

  NDArray::registerSpecialUse({z}, {input});
  manager.synchronize();
  STORE_RESULT(*z);
  traceExecIfNeeded(block);

  return Status::OK;
}

/**
 * For transform operations, output shape always equals to input shape. With just a few exclusions, like im2col and
 * col2im. But these ops already have CustomOp implementations.
 *
 */
ShapeList *LegacyTransformStrictOp::calculateOutputShape(ShapeList *inputShape, Context &block) {
  auto inShape = inputShape->at(0);
  return SHAPELIST(CONSTANT(inShape));
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
