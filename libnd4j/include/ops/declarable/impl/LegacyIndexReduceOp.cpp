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
#include <graph/LegacyOpTypeCodes.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ShapeUtils.h>
#include <system/env_functions.h>

#include <ops/declarable/LegacyIndexReduceOp.h>
#include <ops/declarable/OpRegistrator.h>
#include <legacy/NativeOpExecutioner.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
LegacyIndexReduceOp::LegacyIndexReduceOp() : LegacyOp(1) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(1) (axes) values when wired (block.width() > 1);
  // natural numInputs gating excludes it for the width==1 (iArgs-only) invocation.
  this->getOpDescriptor()->setShapeValueInputs({1});
}

LegacyIndexReduceOp::LegacyIndexReduceOp(int opNum) : LegacyOp(1, opNum) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(1) (axes) values when wired (block.width() > 1);
  // natural numInputs gating excludes it for the width==1 (iArgs-only) invocation.
  this->getOpDescriptor()->setShapeValueInputs({1});
}

LegacyOp *LegacyIndexReduceOp::clone() { return new LegacyIndexReduceOp(this->_opNum); }

void LegacyIndexReduceOp::registerTypes() {
  // Index-reduce ops (argmax, argmin, firstindex, lastindex) produce INT64 output regardless of input type.
  this->getOpDescriptor()->setSameMode(false);
  this->getOpDescriptor()->setAllowedOutputTypes({INT64});
  this->getOpDescriptor()->setAllowedInputTypes(ANY);
}

ShapeList *LegacyIndexReduceOp::calculateOutputShape(ShapeList *inputShape, Context &block) {
  auto inShape = inputShape->at(0);
  auto keepDims = block.numB() > 0 ? B_ARG(0) : false;

  if (block.getAxis()->size() == 0 && block.width() == 1) {
    // scalar: reduce all dimensions
    return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(INT64));
  } else if (block.getAxis()->size()) {
    auto newShape =
        ShapeUtils::evalReduceShapeInfo('c', block.getAxis(), inShape, INT64, keepDims, false, block.workspace());
    return SHAPELIST(newShape);
  } else {
    bool allAxes = false;
    auto indices = INPUT_VARIABLE(1);
    LongType rank = shape::rank(inShape);
    if (indices->lengthOf() == rank) allAxes = true;

    std::vector<LongType> axis(indices->lengthOf());
    for (int e = 0; e < indices->lengthOf(); e++) {
      int f = indices->e<int>(e);
      axis[e] = f >= 0 ? f : f += rank;
    }
    if (allAxes) {
      return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(INT64));
    } else {
      return SHAPELIST(
          ShapeUtils::evalReduceShapeInfo('c', &axis, inShape, DataType::INT64, keepDims, false, block.workspace()));
    }
  }
}

/**
 *   For all reductions rules are simple: either you return scalar, or you return reduced NDArray.
 *   It solely depends on input shape, and requested dimensions
 */
Status LegacyIndexReduceOp::validateAndExecute(Context &block) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  NDArray::prepareSpecialUse({z}, {x});

  if (z->dataType() != INT64) {
    THROW_EXCEPTION("IndexReduce operations require output to be INT64");
  }

  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();

  bool allAxes = false;

  ExtraArguments extras(*block.getTArguments());
  // FirstIndex / LastIndex's condition group over BOOL x is FLOAT32 (MatchConditionBool reads it
  // through ops.h conditionParam); every other op and storage keeps x's type.
  const DataType paramStorage = graph::legacyParamStorage(graph::LEGACY_INDEX_REDUCE, opNum, x->dataType());
  PointersManager manager(block.launchContext(), "LegacyIndexReduceOp");

  if (block.width() == 1) {
    if (block.getAxis()->size() == 0) {
      // scalar
      NativeOpExecutioner::execIndexReduceScalar(
          block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x),
          extras.argumentsAsT(paramStorage), sd::LegacyTensorArg::fromArray(z));
    } else {
      // TAD
      std::vector<LongType> dims(block.getAxis()->size());
      for (size_t e = 0; e < dims.size(); e++) {
        auto axe = block.getAxis()->at(e);
        dims[e] = axe < 0 ? axe + x->rankOf() : axe;
      }
      if (dims.size() > 1) std::sort(dims.begin(), dims.end());

      // Empty x folds nothing: skip TAD creation (which throws on empty arrays)
      // and let NativeOpExecutioner::execIndexReduce write each z slot's starting index (-1/0).
      auto tadPack = x->isEmpty() ? nullptr : ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(), &dims);
      const LongType* tadShapeInfo =
          tadPack == nullptr ? nullptr : (sd::env_isCPU() ? tadPack->primaryShapeInfo() : tadPack->specialShapeInfo());
      const LongType* tadOffsets =
          tadPack == nullptr ? nullptr : (sd::env_isCPU() ? tadPack->primaryOffsets() : tadPack->specialOffsets());

      NativeOpExecutioner::execIndexReduce(
          block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x),
          extras.argumentsAsT(paramStorage), sd::LegacyTensorArg::fromArray(z), dims.data(), (int)dims.size(),
          tadShapeInfo, tadOffsets);
    }
  } else {
    // TF mode
    auto indices = INPUT_VARIABLE(1);
    if (indices->lengthOf() == x->rankOf()) allAxes = true;

    std::vector<LongType> axis(indices->lengthOf());
    for (LongType e = 0; e < indices->lengthOf(); e++) {
      LongType f = indices->e<LongType>(e);
      axis[e] = f >= 0 ? f : f += x->rankOf();
    }

    if (allAxes) {
      NativeOpExecutioner::execIndexReduceScalar(
          block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x),
          extras.argumentsAsT(paramStorage), sd::LegacyTensorArg::fromArray(z));

    } else {
      if (indices->lengthOf() > 1) std::sort(axis.begin(), axis.end());

      REQUIRE_TRUE(axis.size() > 0, 0, "Some dimensions required for reduction!");

      auto tadPack = x->isEmpty() ? nullptr : ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(), &axis);
      const LongType* tadShapeInfo =
          tadPack == nullptr ? nullptr : (sd::env_isCPU() ? tadPack->primaryShapeInfo() : tadPack->specialShapeInfo());
      const LongType* tadOffsets =
          tadPack == nullptr ? nullptr : (sd::env_isCPU() ? tadPack->primaryOffsets() : tadPack->specialOffsets());

      NativeOpExecutioner::execIndexReduce(
          block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x),
          extras.argumentsAsT(paramStorage), sd::LegacyTensorArg::fromArray(z), axis.data(), (int)axis.size(),
          tadShapeInfo, tadOffsets);
    }
  }

  NDArray::registerSpecialUse({z}, {x});
  STORE_RESULT(*z);
  traceExecIfNeeded(block);


  return Status::OK;
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
