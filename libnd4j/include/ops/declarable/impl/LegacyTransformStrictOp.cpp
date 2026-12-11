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

// A strict transform computes in one floating type. A floating input keeps its
// type; any other input is its value in the floating type calculateOutputShape
// allocates (pickFloatingType), the contract the declarable twins state (tanh,
// Log1p: ANY in, ALL_FLOATS out, input 0 a VALUE input) and the eager
// executioner applies (x.castTo(z.dataType()) before execTransformStrict).
// DeclarableOp::execute's ValueInputDtypeGuard converts the input to z's type
// for the call.
void declareStrictTransformTypes(OpDescriptor *descriptor) {
  descriptor->setSameMode(false);
  descriptor->setAllowedInputTypes(ANY);
  descriptor->setAllowedOutputTypes({ALL_FLOATS});
  descriptor->setValueInputs({0});
  descriptor->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
}
}  // namespace

// The types are complete at construction: _registered keeps
// initializeDescriptor() from running the DeclarableOp default registerTypes(),
// which would restore same mode.
LegacyTransformStrictOp::LegacyTransformStrictOp() : LegacyOp(1) {
  this->getOpDescriptor()->allowInplace(true);
  declareStrictTransformTypes(this->getOpDescriptor());
  _registered = true;
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  // Shape fn re-types input(0)'s shapeInfo to a floating type; no tensor value is ever read for the shape.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyTransformStrictOp::LegacyTransformStrictOp(int opNum) : LegacyOp(1, opNum) {
  this->getOpDescriptor()->allowInplace(true);
  declareStrictTransformTypes(this->getOpDescriptor());
  _registered = true;
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  // Shape fn re-types input(0)'s shapeInfo to a floating type; no tensor value is ever read for the shape.
  this->getOpDescriptor()->setShapeValueInputs({});
  if (isActivationStrictOp(opNum)) this->getOpDescriptor()->addTraits(OP_TRAIT_ACTIVATION);
}

LegacyOp *LegacyTransformStrictOp::clone() { return new LegacyTransformStrictOp(this->_opNum); }

Status LegacyTransformStrictOp::validateAndExecute(Context &block) {
  platforms::LegacyHelperScope helperPolicy(block);
  auto input = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  NDArray::prepareSpecialUse({z}, {input});

  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();

  // The op's arguments are values here and reach the executioner only as an extraParams buffer,
  // device memory on a device engine, which its helper hook cannot read: ask the hook here, with
  // them (OpRegistrator::tryInvokeHelperLegacy's hostTArgs).
  if (!block.getTArguments()->empty() &&
      OpRegistrator::getInstance().tryInvokeHelperLegacy(
          platforms::LegacyOpFamily::TRANSFORM_STRICT, opNum, block.launchContext(), input->buffer(),
          input->shapeInfo(), input->specialBuffer(), z->buffer(), z->shapeInfo(), z->specialBuffer(),
          /*extraParams=*/nullptr, block.getTArguments())) {
    NDArray::registerSpecialUse({z}, {input});
    STORE_RESULT(*z);
    traceExecIfNeeded(block);
    return Status::OK;
  }

  const auto* tArgs = block.getTArguments();
  if (tArgs->empty()) {
    NativeOpExecutioner::execTransformStrict(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(input),
                                             sd::LegacyTensorArg::fromArray(z), nullptr);
  } else {
    ExtraArguments extras(*tArgs);
    NativeOpExecutioner::execTransformStrict(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(input),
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
ShapeList *LegacyTransformStrictOp::calculateOutputShape(ShapeList *inputShape, Context &block) {
  auto inShape = inputShape->at(0);
  const auto outputType = DataTypeUtils::pickFloatingType(ArrayOptions::dataType(inShape));
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outputType, inShape));
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
