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
// Created by george@skymind.io on 6/1/2018.
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <helpers/ShapeUtils.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/axis.h>
#include <ops/declarable/helpers/transforms.h>

#include <numeric>

#if NOT_EXCLUDED(OP_reduce_max)

namespace sd {
namespace ops {


//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(reduce_max, -1, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);
  // Do NOT special-case input->lengthOf() == 0 here: unlike reduce_prod (identity 1),
  // reduce_max's identity is -infinity/minimum-representable-value (see Max's
  // startingValue() in ops.h: DECLARE_REDUCE_OP(Max, MAX, -DataTypeUtils::infinityOrMax<X>(), ...)).
  // reduceAlongDimension() -> the generic CPU/CUDA reduce loop already fills exactly that
  // identity into every output slot when the (possibly zero-extent) reduced axis is empty
  // -- see reduce_same.hpp's OpType::startingValue() handling. reduce_min has no analogous
  // shortcut and relies on the same generic path; reduce_max must do likewise.
  std::vector<sd::LongType> dimensions = *block.getIArguments();

  if (block.width() > 1) {
    auto axesVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(input->rankOf(), axesVector, dimensions);
  }

  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(input->rankOf()), 0,
      "REDUCE_MAX OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto& item : dimensions)
    REQUIRE_TRUE(item >= -input->shapeInfo()[0] && item < input->shapeInfo()[0], 0,
                 "REDUCE_MAX OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
                 input->rankOf(), input->rankOf(), item);

  bool keepDims = false;  //: false;
  if (block.getBArguments()->size() > 0)
    keepDims = B_ARG(0);
  else if (block.getTArguments()->size() > 0)
    keepDims = (bool)T_ARG(0);

  input->reduceAlongDimension(reduce::Max, output, &dimensions, keepDims);

  return sd::Status::OK;
}

DECLARE_SHAPE_FN(reduce_max) {
  bool keepDims = false;  //: false;

  if (block.getBArguments()->size() > 0)
    keepDims = B_ARG(0);
  else if (block.getTArguments()->size() > 0)
    keepDims = (bool)T_ARG(0);

  auto dimensions = *block.getIArguments();
  if (block.width() > 1) {
    auto axesVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(shape::rank(inputShape->at(0)), axesVector, dimensions);
  }

  // Empty dimensions (no axes specified, from either iArgs or an empty axis tensor)
  // means "reduce all dimensions" at the native level -- matches evalReduceShapeInfo's
  // dimsToExclude->size()==0 convention. TF's "explicit empty axis tensor means noop"
  // semantic is resolved at the import layer (TensorflowReduceOps.kt's TFReduceMax),
  // which emits sd.identity() instead of ever calling this op with an empty axis tensor.

  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(inputShape->at(0)[0]), 0,
      "REDUCE_MAX OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto& item : dimensions)
    REQUIRE_TRUE(item >= -inputShape->at(0)[0] && item < inputShape->at(0)[0], 0,
                 "REDUCE_MAX OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
                 inputShape->at(0)[0], inputShape->at(0)[0], item);

  auto outShapeInfo = ShapeUtils::evalReduceShapeInfo(shape::order(inputShape->at(0)), &dimensions, inputShape->at(0),
                                                      keepDims, false, block.getWorkspace());

  return SHAPELIST(outShapeInfo);
}

DECLARE_TYPES(reduce_max) {
  // An FP8 call reduces in FLOAT32 and rounds the result once (OpDescriptor.h Fp8Legalization).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setSameMode(true)->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(1) (axes) values via adjustAxis when wired (block.width() > 1);
  // natural numInputs gating excludes it for the width==1 (iArgs-only) invocation.
  getOpDescriptor()->setShapeValueInputs({1});
}


//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(reduce_max_bp, -1, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto gradO = INPUT_VARIABLE(1);
  auto gradI = OUTPUT_VARIABLE(0);

  std::vector<sd::LongType> dimensions = *block.getIArguments();

  if (block.width() > 2) {
    auto axesVector = INPUT_VARIABLE(2);
    helpers::adjustAxis(input->rankOf(), axesVector, dimensions);
  }

  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(input->rankOf()), 0,
      "REDUCE_MAX_BP OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto& item : dimensions)
    REQUIRE_TRUE(
        item >= -input->shapeInfo()[0] && item < input->shapeInfo()[0], 0,
        "REDUCE_MAX_BP OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
        input->rankOf(), input->rankOf(), item);

  // *** calculations *** //

  // The gradient goes to the one element IndexMax selects in every tensor along the reduced axes (the first NaN,
  // else the first index of the maximum) and to no other. Every step runs where the arrays live -- the zero fill,
  // the index reduction and the scatter (helpers::scatterSimple) -- with no host read, host write or
  // synchronization, so the op is captured and replayed like any other.
  if (gradI->lengthOf() == 0) return sd::Status::OK;
  if (input->rankOf() == 0) {
    // a scalar is its own maximum
    gradI->assign(gradO);
    return sd::Status::OK;
  }

  *gradI = 0;
  // No axes reduces every axis: the whole array is one tensor (the scalar index reduction).
  std::vector<sd::LongType> tadDimensions = dimensions;
  if (tadDimensions.empty()) {
    tadDimensions.resize(input->rankOf());
    std::iota(tadDimensions.begin(), tadDimensions.end(), 0);
  }
  auto indicesArr = input->applyIndexReduce(sd::indexreduce::IndexMax, &tadDimensions);
  helpers::scatterSimple(block.launchContext(), 6, *gradI, *gradO, *indicesArr,
                         tadDimensions);  // 6 is the copy operation; the tensors are along the reduced axes
  delete indicesArr;

  return sd::Status::OK;
}

DECLARE_SHAPE_FN(reduce_max_bp) {
  std::vector<sd::LongType> dimensions = *block.getIArguments();

  if (block.width() > 2) {
    auto axesVector = INPUT_VARIABLE(2);
    helpers::adjustAxis(shape::rank(inputShape->at(0)), axesVector, dimensions);
  }

  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(inputShape->at(0)[0]), 0,
      "REDUCE_MAX_BP OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto& item : dimensions)
    REQUIRE_TRUE(
        item >= -inputShape->at(0)[0] && item < inputShape->at(0)[0], 0,
        "REDUCE_MAX_BP OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
        inputShape->at(0)[0], inputShape->at(0)[0], item);
  const auto gradType =
      inputShape->size() > 1 ? ArrayOptions::dataType(inputShape->at(1)) : ArrayOptions::dataType(inputShape->at(0));
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(gradType, inputShape->at(0)));
}

DECLARE_TYPES(reduce_max_bp) {
  // The axes (input 2 of the three-input form) are read as numbers (ADR-0166 "Input roles").
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {2}, 3);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}


}  // namespace ops
}  // namespace sd

#endif
