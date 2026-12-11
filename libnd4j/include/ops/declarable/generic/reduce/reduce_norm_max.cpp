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
// Created by george@skymind.io on 6/4/2018.
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <array/DataTypeUtils.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/axis.h>
#include <ops/declarable/helpers/transforms.h>

#include <numeric>

#if NOT_EXCLUDED(OP_reduce_norm_max)

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(reduce_norm_max, -1, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  std::vector<sd::LongType> dimensions;
  if (block.width() > 1) {
    auto axesVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(input->rankOf(), axesVector, dimensions);
  } else if (block.getIArguments()->size())
    dimensions = *block.getIArguments();

  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(input->rankOf()), 0,
      "REDUCE_NORM_MAX OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto& item : dimensions)
    REQUIRE_TRUE(
        item >= -input->shapeInfo()[0] && item < input->shapeInfo()[0], 0,
        "REDUCE_NORM_MAX OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
        input->rankOf(), input->rankOf(), item);

  bool keepDims = false;
  if (block.getBArguments()->size())
    keepDims = B_ARG(0);
  else if (block.getTArguments()->size())
    keepDims = (bool)T_ARG(0);

  input->reduceAlongDimension(reduce::NormMax, output, &dimensions, keepDims);

  return sd::Status::OK;
}

DECLARE_SHAPE_FN(reduce_norm_max) {
  auto in = inputShape->at(0);
  bool keepDims = false;
  if (block.getBArguments()->size())
    keepDims = B_ARG(0);
  else if (block.getTArguments()->size())
    keepDims = (bool)T_ARG(0);

  std::vector<sd::LongType> dimensions;
  if (block.width() > 1) {
    auto axesVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(shape::rank(inputShape->at(0)), axesVector, dimensions);
  } else if (block.getIArguments()->size())
    dimensions = *block.getIArguments();

  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(inputShape->at(0)[0]), 0,
      "REDUCE_NORM_MAX OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto& item : dimensions)
    REQUIRE_TRUE(
        item >= -inputShape->at(0)[0] && item < inputShape->at(0)[0], 0,
        "REDUCE_NORM_MAX OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
        inputShape->at(0)[0], inputShape->at(0)[0], item);

  return SHAPELIST(ShapeUtils::evalReduceShapeInfo(shape::order(in), &dimensions, in,
                                                   DataTypeUtils::pickFloatingType(ArrayOptions::dataType(in)),
                                                   keepDims, false, block.getWorkspace()));
}

DECLARE_TYPES(reduce_norm_max) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(1) (axes) values via adjustAxis when wired (block.width() > 1);
  // natural numInputs gating excludes it for the width==1 (iArgs-only) invocation.
  getOpDescriptor()->setShapeValueInputs({1});
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(reduce_norm_max_bp, -1, 1, false, 0, 0) {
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
      "REDUCE_NORM_MAX_BP OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto& item : dimensions)
    REQUIRE_TRUE(
        item >= -input->shapeInfo()[0] && item < input->shapeInfo()[0], 0,
        "REDUCE_NORM_MAX_BP OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
        input->rankOf(), input->rankOf(), item);

  // *** calculations *** //

  // d|x|/dx = Sign(x) at the element IndexAbsoluteMax selects in each tensor along the reduced axes (NaN-first,
  // first index), times that tensor's gradO; every other element gets exactly +0. The whole fold runs on the
  // device: no host read of the index or the gradient, no host write.
  if (gradI->lengthOf() == 0) return sd::Status::OK;
  *gradI = 0.0;
  if (gradO->lengthOf() == 0) return sd::Status::OK;

  // Sign(x) holds -1, 0, +1 or NaN (when x is NaN), which every gradI dtype represents exactly.
  // transform::Sign maps NaN to 0 ((x > 0) - (x < 0)), so restore NaN on-device via CompareAndSet
  // mode 9 (is_nan: sign = is_nan(input) ? input : sign) for floating inputs.
  NDArray* sign = input->transform(sd::transform::Sign);
  if (sign->dataType() != gradI->dataType()) {
    NDArray* cast = sign->cast(gradI->dataType());
    delete sign;
    sign = cast;
  }
  if (input->isR()) {
    ExtraArguments isNan({0.0, 0.0, 0.0, 9.0});
    if (input->dataType() == gradI->dataType()) {
      sign->applyPairwiseTransform(sd::pairwise::CompareAndSet, input, sign, &isNan);
    } else {
      NDArray* inputCast = input->cast(gradI->dataType());
      sign->applyPairwiseTransform(sd::pairwise::CompareAndSet, inputCast, sign, &isNan);
      delete inputCast;
    }
  }

  if (input->rankOf() == 0) {
    gradI->assign(gradO);
    gradI->applyPairwiseTransform(sd::pairwise::Multiply, sign, gradI);
    delete sign;
    return sd::Status::OK;
  }

  // A full reduction is one tensor over every axis; applyIndexReduce canonicalizes negative axes in place, and
  // the scatters below read the same canonical axes.
  std::vector<sd::LongType> tadDimensions = dimensions;
  if (tadDimensions.empty()) {
    tadDimensions.resize(input->rankOf());
    std::iota(tadDimensions.begin(), tadDimensions.end(), 0);
  }
  auto indicesArr = input->applyIndexReduce(sd::indexreduce::IndexAbsoluteMax, &tadDimensions);

  // G: gradO at the selected element of each tensor, +0 elsewhere (6 = copy).
  helpers::scatterSimple(block.launchContext(), 6, *gradI, *gradO, *indicesArr, tadDimensions);

  // M: 1 at the selected element of each tensor, +0 elsewhere.
  NDArray mask(gradI->shapeInfo(), gradI->dataType(), false, block.launchContext(), true);
  NDArray ones(gradO->shapeInfo(), gradI->dataType(), false, block.launchContext(), false);
  double one = 1.0;  // NDArray::assign(T&) binds an lvalue only
  ones.assign(one);
  helpers::scatterSimple(block.launchContext(), 6, mask, ones, *indicesArr, tadDimensions);
  delete indicesArr;

  // S = M != 0 ? Sign(x) : M -- Sign(x) at the selection only (CompareAndReplace: compare 0, eps 0, mode 11 "!=").
  // A NaN or negative element that is not selected never reaches the product, so it stays +0.
  NDArray selectedSign(gradI->shapeInfo(), gradI->dataType(), false, block.launchContext(), false);
  ExtraArguments notZero({0.0, 0.0, 0.0, 11.0});
  mask.applyPairwiseTransform(sd::pairwise::CompareAndReplace, sign, &selectedSign, &notZero);
  delete sign;

  // gradI = G * S: one non-zero factor per tensor, so the product is exact.
  gradI->applyPairwiseTransform(sd::pairwise::Multiply, &selectedSign, gradI);

  return sd::Status::OK;
}

DECLARE_SHAPE_FN(reduce_norm_max_bp) {
  auto dimensions = *block.getIArguments();
  if (block.width() > 2) {
    auto axesVector = INPUT_VARIABLE(2);
    helpers::adjustAxis(shape::rank(inputShape->at(0)), axesVector, dimensions);
  }

  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(inputShape->at(0)[0]), 0,
      "REDUCE_NORM_MAX_BP OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto& item : dimensions)
    REQUIRE_TRUE(
        item >= -inputShape->at(0)[0] && item < inputShape->at(0)[0], 0,
        "REDUCE_NORM_MAX_BP OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
        inputShape->at(0)[0], inputShape->at(0)[0], item);


  return SHAPELIST(CONSTANT(inputShape->at(0)));
}

DECLARE_TYPES(reduce_norm_max_bp) {
  // The axes (input 2 of the three-input form) are read as numbers (ADR-0166 "Input roles").
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {2}, 3);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

}  // namespace ops
}  // namespace sd

#endif
