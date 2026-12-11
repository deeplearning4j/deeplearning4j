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
#include <system/env_functions.h>

#include <ops/declarable/LegacyReduce3Op.h>
#include <ops/declarable/OpRegistrator.h>
#include <legacy/NativeOpExecutioner.h>

#include <algorithm>
#include <vector>
namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
Status LegacyReduce3Op::validateAndExecute(Context &block) {
  // The full-reduction path reaches LegacyOpFamily::REDUCE3 helpers through
  // execReduce3Scalar: carry this Context's helper policy (helpersAllowed and the
  // ONEDNN/MPS/Accelerate flags) into that raw entry, as the legacy transforms do.
  platforms::LegacyHelperScope helperPolicy(block);
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  NDArray::prepareSpecialUse({z}, {x, y});

  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();

  sd_debug("Executing LegacyReduce3Op: [%i]\n", opNum);

  ExtraArguments extras(*block.getTArguments());
  PointersManager manager(block.launchContext(), "LegacyReduce3Op");

  // Detect "all dims" reduction: either no iArgs (empty reduce = reduce all),
  // sentinel iArg[0]=INT_MAX (explicit reduce-all), OR iArgs covering every rank
  // of x (DSP-packed dims [0..rank-1]). In any of these cases we must take the
  // scalar fast path — the TAD path below will try to TAD the output with dims
  // that exceed the output's rank (scalar is rank 2 [1,1]).
  bool allDimsReduction = (block.getIArguments()->size() == 0) ||
                          (block.getIArguments()->size() == 1 &&
                           INT_ARG(0) == DataTypeUtils::max<int>()) ||
                          (static_cast<LongType>(block.getIArguments()->size()) ==
                           x->rankOf());
  // All pairs (execReduce3All, bArg 1): z[i, j] = reduce3(TAD i of x, TAD j of y) over the axis dimensions.
  const bool allPairs = block.numB() > 1 && B_ARG(1);
  if (allPairs) {
    std::vector<LongType> dims(*block.getAxis());
    for (size_t e = 0; e < dims.size(); e++)
      if (dims[e] < 0) dims[e] += x->rankOf();
    REQUIRE_TRUE(!dims.empty(), 0, "LegacyReduce3Op: an all-pairs reduction requires the dimensions of its TADs");

    auto packX = ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(), &dims);
    auto packY = ConstantTadHelper::getInstance().tadForDimensions(y->shapeInfo(), &dims);
    const bool host = sd::env_isCPU();
    NativeOpExecutioner::execReduce3All(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x),
                                        extras.argumentsAsT(z->dataType()), sd::LegacyTensorArg::fromArray(y),
                                        sd::LegacyTensorArg::fromArray(z), dims.data(), dims.size(),
                                        host ? packX->primaryShapeInfo() : packX->specialShapeInfo(),
                                        host ? packX->primaryOffsets() : packX->specialOffsets(),
                                        host ? packY->primaryShapeInfo() : packY->specialShapeInfo(),
                                        host ? packY->primaryOffsets() : packY->specialOffsets());
  } else if ((x->isSameShape(y) || x->lengthOf() == y->lengthOf()) && allDimsReduction) {
    // reduce3 to scalar (also covers equal-length vectors of different rank, e.g. [1, N] vs [N])
    NativeOpExecutioner::execReduce3Scalar(
        block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x),
        extras.argumentsAsT(z->dataType()), sd::LegacyTensorArg::fromArray(y), sd::LegacyTensorArg::fromArray(z));
  } else {
    std::vector<LongType> dims(*block.getAxis());
    for (size_t e = 0; e < dims.size(); e++)
      if (dims[e] < 0) dims[e] += x->rankOf();

    REQUIRE_TRUE(dims.size() > 0, 0, "Some dimensions requuired for reduction!");

    auto packX = ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(), &dims);
    // y has TADs over the dimensions only when every one lies inside y's rank. Otherwise y is a single TAD
    // (each TAD of x against the whole y: x [3, 5] over {1} against y [5]) and has no pack: the executors
    // read y itself on null y TAD pointers (CPU Reduce3::exec; the CUDA kernel's yShapeInfo fallback),
    // the rule NativeOps' execReduce3Tad applies (NativeOps_reduce3.cu).
    bool yHasTads = true;
    for (const LongType d : dims)
      if (d < 0 || d >= y->rankOf()) yHasTads = false;
    auto packY = yHasTads ? ConstantTadHelper::getInstance().tadForDimensions(y->shapeInfo(), &dims)
                          : decltype(packX)();
    REQUIRE_TRUE(yHasTads || y->lengthOf() == shape::length(packX->primaryShapeInfo()), 0,
                 "LegacyReduce3Op: y of shape %s has no TADs over the reduced dimensions, so it must be one TAD of x "
                 "(%lld elements), got %lld elements",
                 ShapeUtils::shapeAsString(y->shapeInfo()).c_str(),
                 (long long)shape::length(packX->primaryShapeInfo()), (long long)y->lengthOf());

    auto xTadShape = sd::env_isCPU()
                         ? packX->primaryShapeInfo()
                         : packX->specialShapeInfo();
    auto xTadOffsets = sd::env_isCPU()
                           ? packX->primaryOffsets()
                           : packX->specialOffsets();

    const LongType *yTadShape =
        packY == nullptr ? nullptr : sd::env_isCPU() ? packY->primaryShapeInfo() : packY->specialShapeInfo();
    const LongType *yTadOffsets =
        packY == nullptr ? nullptr : sd::env_isCPU() ? packY->primaryOffsets() : packY->specialOffsets();

    NativeOpExecutioner::execReduce3(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x),
                                     extras.argumentsAsT(z->dataType()), sd::LegacyTensorArg::fromArray(y),
                                     sd::LegacyTensorArg::fromArray(z), dims.data(),
                                     dims.size(), xTadShape, xTadOffsets, yTadShape, yTadOffsets);
  }

  NDArray::registerSpecialUse({z}, {x, y});
  STORE_RESULT(*z);
  traceExecIfNeeded(block);
  return Status::OK;
}


LegacyReduce3Op::LegacyReduce3Op() : LegacyOp(2) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
  // Shape fn reads only input(0)'s shapeInfo, the reduction iArgs and keepDims; never a tensor value.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyReduce3Op::LegacyReduce3Op(int opNum) : LegacyOp(2, opNum) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
  // Shape fn reads only input(0)'s shapeInfo, the reduction iArgs and keepDims; never a tensor value.
  this->getOpDescriptor()->setShapeValueInputs({});
}

void LegacyReduce3Op::registerTypes() {
  // Reduce3 ops (dot, cosine/euclidean/hamming distance, ...) produce a floating
  // result for any input, as execReduce3* dispatch (SD_COMMON_TYPES ->
  // SD_FLOAT_TYPES) and BaseReduce3Op.calculateOutputDataTypes declares -- NOT
  // same mode.
  this->getOpDescriptor()->setSameMode(false);
  this->getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
  this->getOpDescriptor()->setAllowedInputTypes(ANY);
}

LegacyOp *LegacyReduce3Op::clone() { return new LegacyReduce3Op(this->_opNum); }

/**
 *   For all reductions rules are simple: either you return scalar, or you return reduced NDArray.
 *   It solely depends on input shape, and requested dimensions
 */
ShapeList *LegacyReduce3Op::calculateOutputShape(ShapeList *inputShape, Context &block) {
  auto xShape = inputShape->at(0);

  // All pairs (bArg 1): one value per (TAD of x, TAD of y) over the iArg dimensions.
  if (block.numB() > 1 && B_ARG(1)) {
    auto yShape = inputShape->at(1);
    std::vector<LongType> dims(block.getIArguments()->begin(), block.getIArguments()->end());
    const LongType rank = shape::rank(xShape);
    for (size_t e = 0; e < dims.size(); e++)
      if (dims[e] < 0) dims[e] += rank;
    auto tadsOf = [&dims](const LongType *shapeInfo) {
      LongType count = 1;
      for (LongType d = 0; d < shape::rank(shapeInfo); d++)
        if (std::find(dims.begin(), dims.end(), d) == dims.end()) count *= shape::sizeAt(shapeInfo, d);
      return count;
    };
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        DataTypeUtils::pickFloatingType(ArrayOptions::dataType(xShape)), 'c',
        std::vector<LongType>{tadsOf(xShape), tadsOf(yShape)}));
  }

  // evalReduceShapeInfo handles all cases correctly: empty iArgs (reduce all),
  // INT_MAX sentinel, full-rank dims list, and partial reductions. The result
  // is floating: x's dtype when floating, else the default float type -- the
  // only z types execReduce3* dispatch (SD_FLOAT_TYPES) and what
  // BaseReduce3Op.calculateOutputDataTypes declares.
  auto keepDims = block.numB() > 0 ? B_ARG(0) : false;
  sd::LongType *xShape2 = ShapeUtils::evalReduceShapeInfo(
      'c', block.getIArguments(), xShape, DataTypeUtils::pickFloatingType(ArrayOptions::dataType(xShape)), keepDims,
      false);
  return SHAPELIST(xShape2);
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
