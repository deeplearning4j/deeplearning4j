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
#include <array/ArrayOptions.h>
#include <array/DataTypeUtils.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ShapeUtils.h>
#include <system/Environment.h>
#include <limits>

#include <ops/declarable/LegacyStatsOp.h>
#include <ops/declarable/OpRegistrator.h>
#include <legacy/NativeOpExecutioner.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
Status LegacyStatsOp::validateAndExecute(Context &block) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  NDArray::prepareSpecialUse({z}, {x});

  // we assume that opNuk is either stored in block, or was provided via op constructor
  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();

  // bias goes as first argument, unlike all other reductions
  bool biasCorrected = false;
  if (block.getIArguments()->size() > 0) biasCorrected = INT_ARG(0) > 0;

  ExtraArguments extras(*block.getTArguments());
  PointersManager manager(block.launchContext(), "LegacyStatsOp");

  if (block.getIArguments()->empty() || block.getIArguments()->size() == 1 ||
      (block.getIArguments()->size() == 2 && INT_ARG(1) == DataTypeUtils::max<int>())) {
    // scalar
    NativeOpExecutioner::execSummaryStatsScalar(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x),
                                                extras.argumentsAsT(z->dataType()), sd::LegacyTensorArg::fromArray(z),
                                                biasCorrected);
  } else {
    // dimensions for TAD
    // skip iArgs[0] because it's biasCorrected, not a dim
    std::vector<LongType> dims(block.getIArguments()->begin() + 1, block.getIArguments()->end());
    for (size_t e = 0; e < dims.size(); e++)
      if (dims[e] < 0) dims[e] += x->rankOf();

    REQUIRE_TRUE(dims.size() > 0, 0, "Some dimensions requuired for reduction!");

    if (x->isEmpty()) {
      // ConstantTadHelper::tadForDimensions throws "Cannot create TADs for empty array"
      // unconditionally -- that guard must stay intact. The n==0 identity for both
      // variance and standard deviation is NaN regardless of biasCorrected (see
      // SummaryStatsData::variance/varianceBiasCorrected), so write it directly to every
      // output element instead of ever building a TAD pack. This covers both legacy
      // Java StandardDeviation and Variance op classes (both backends dispatch through
      // this shared, backend-agnostic op body).
      double nanValue = std::numeric_limits<double>::quiet_NaN();
      z->assign(nanValue);
    } else {
      auto packX = ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(), &dims);

      auto pTadShape = Environment::getInstance().isCPU()
                           ? packX->primaryShapeInfo()
                           : packX->specialShapeInfo();

      auto pTadOffsets = Environment::getInstance().isCPU()
                             ? packX->primaryOffsets()
                             : packX->specialOffsets();

      // Matches the LegacyTensorArg convention the scalar branch above already uses
      // (execSummaryStatsScalar) and the SD_LEGACY_ADAPTER(execSummaryStats, ...) overload
      // declared in NativeOpExecutioner.h -- the explicit 9-pointer form this replaced is the
      // same adapter's older call style, now superseded throughout this file.
      NativeOpExecutioner::execSummaryStats(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x),
                                            extras.argumentsAsT(z->dataType()), sd::LegacyTensorArg::fromArray(z), dims.data(),
                                            (int)dims.size(), pTadShape, pTadOffsets, biasCorrected);
    }
  }

  NDArray::registerSpecialUse({z}, {x});
  STORE_RESULT(*z);
  traceExecIfNeeded(block);

  return Status::OK;
}

LegacyStatsOp::LegacyStatsOp() : LegacyOp(1) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
  // Shape fn reads only input(0)'s shapeInfo, the reduction iArgs and keepDims; never a tensor value.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyStatsOp::LegacyStatsOp(int opNum) : LegacyOp(1, opNum) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
  // Shape fn reads only input(0)'s shapeInfo, the reduction iArgs and keepDims; never a tensor value.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyOp *LegacyStatsOp::clone() { return new LegacyStatsOp(this->_opNum); }

void LegacyStatsOp::registerTypes() {
  // Summary-stats ops (variance, stdev) produce a floating result for any input,
  // as execSummaryStats dispatches (SD_COMMON_TYPES -> SD_FLOAT_TYPES) and
  // calculateOutputShape allocates -- NOT same mode.
  this->getOpDescriptor()->setSameMode(false);
  this->getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
  this->getOpDescriptor()->setAllowedInputTypes(ANY);
}

/**
 *   For all reductions rules are simple: either you return scalar, or you return reduced NDArray.
 *   It solely depends on input shape, and requested dimensions
 */
ShapeList *LegacyStatsOp::calculateOutputShape(ShapeList *inputShape, Context &block) {
  auto inShape = inputShape->at(0);

  // Summary-stats (variance, stdev) always produce a floating-point result.
  // Preserve input FP dtype; promote non-FP inputs to the default FP type.
  DataType inDtype = ArrayOptions::dataType(inShape);
  DataType outDtype = DataTypeUtils::isR(inDtype) ? inDtype : Environment::getInstance().defaultFloatDataType();

  // iArgs[0] = biasCorrected, iArgs[1..] = reduction dimensions (matches validateAndExecute).
  // Scalar reduction: no iArgs, just biasCorrected, or biasCorrected + MAX sentinel.
  const auto nIArgs = block.getIArguments()->size();
  if (nIArgs == 0 || nIArgs == 1 ||
      (nIArgs == 2 && INT_ARG(1) == DataTypeUtils::max<int>())) {
    return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(outDtype));
  }

  // TAD reduction: skip iArgs[0] (biasCorrected) when gathering dimensions.
  std::vector<sd::LongType> dims(block.getIArguments()->begin() + 1, block.getIArguments()->end());
  auto keepDims = block.numB() > 0 ? B_ARG(0) : false;
  sd::LongType *xShape2 = ShapeUtils::evalReduceShapeInfo('c', &dims, inShape, outDtype, keepDims, false);
  return SHAPELIST(xShape2);
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
