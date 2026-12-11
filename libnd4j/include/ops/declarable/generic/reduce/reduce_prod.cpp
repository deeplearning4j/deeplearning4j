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

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/axis.h>
#include <ops/declarable/helpers/prefix.h>

#if NOT_EXCLUDED(OP_reduce_prod)
namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(reduce_prod, -1, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  //numpy compat: default is 1 for 0 length arrays https://stackoverflow.com/questions/66746566/numpy-explanation-of-numpy-prod
  if(input->lengthOf() == 0) {
    int one = 1;
    output->assign(one);
    return sd::Status::OK;
  }
  std::vector<sd::LongType> dimensions;
  if (block.width() > 1) {
    auto axesVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(input->rankOf(), axesVector, dimensions);
  } else if (block.getIArguments()->size())
    dimensions = *block.getIArguments();

  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(input->rankOf()), 0,
      "REDUCE_PROD OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto& item : dimensions)
  REQUIRE_TRUE(item >= -input->shapeInfo()[0] && item < input->shapeInfo()[0], 0,
               "REDUCE_PROD OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
               input->rankOf(), input->rankOf(), item);

  bool keepDims = false;
  if (block.getBArguments()->size())
    keepDims = B_ARG(0);
  else if (block.getTArguments()->size())
    keepDims = (bool)T_ARG(0);

  input->reduceAlongDimension(reduce::Prod, output, &dimensions, keepDims);

  return sd::Status::OK;
}

DECLARE_SHAPE_FN(reduce_prod) {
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

  // Empty dimensions means "reduce all dimensions" at the native level -- see
  // reduce_max.cpp's analogous comment. TF's noop-on-empty-axis-tensor semantic is
  // resolved at the import layer (TensorflowReduceOps.kt's TFReduceProd).

  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(inputShape->at(0)[0]), 0,
      "REDUCE_PROD OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto& item : dimensions)
  REQUIRE_TRUE(item >= -inputShape->at(0)[0] && item < inputShape->at(0)[0], 0,
               "REDUCE_PROD OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
               inputShape->at(0)[0], inputShape->at(0)[0], item);

  return SHAPELIST(ShapeUtils::evalReduceShapeInfo(shape::order(inputShape->at(0)), &dimensions, inputShape->at(0),
                                                   keepDims, false, block.getWorkspace()));
}

// Prod is a SAME reduction (see reduce::Prod in REDUCE_SAME_OPS, legacy_ops.h): the shape
// function (evalReduceShapeInfo with no explicit dtype, above) returns the input's own dtype,
// so the declared types must say the same via setSameMode(true) -- matching reduce_max/
// reduce_min/reduce_sum in this directory -- instead of restricting outputs to ALL_FLOATS,
// which previously made integer reduce_prod throw despite being a well-defined operation.
DECLARE_TYPES(reduce_prod) {
  // An FP8 call reduces in FLOAT32 and rounds the result once (OpDescriptor.h Fp8Legalization).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setSameMode(true)->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(1) (axes) values via adjustAxis when wired (block.width() > 1);
  // natural numInputs gating excludes it for the width==1 (iArgs-only) invocation.
  getOpDescriptor()->setShapeValueInputs({1});
}


//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(reduce_prod_bp, -1, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto gradO = INPUT_VARIABLE(1);
  auto gradI = OUTPUT_VARIABLE(0);

  if (gradO->lengthOf() == 1) {
    // dL/dx_k = gradO * (product of every OTHER element of the whole array), computed
    // without ever dividing by x_k: an exclusive forward prefix product times an exclusive
    // reverse suffix product. Neither factor reads x_k to produce gradI[k], so a zero
    // anywhere in the array gives the exact answer (0 at every other position, and the
    // true product-of-the-rest at a lone zero's own position) instead of the old prod/x's
    // 0/0 or x/0.
    // The scans and multiplies run in gradI's type: DECLARE_TYPES admits ANY input with a float gradI, and
    // compoundAssignArray / execBroadcast take one dtype (they throw on a mixed pair), so an input or gradO of another
    // type converts first, as reduce_sum_bp converts gradO.
    NDArray* castInput = input->dataType() == gradI->dataType() ? nullptr : input->cast(gradI->dataType());
    NDArray* castGradO = gradO->dataType() == gradI->dataType() ? nullptr : gradO->cast(gradI->dataType());
    if (castInput != nullptr) input = castInput;
    if (castGradO != nullptr) gradO = castGradO;
    NDArray* prefixProd = input->dup();
    NDArray* suffixProd = input->dup();
    helpers::prefix(block.launchContext(), scalar::Multiply, input, prefixProd, true, false);
    helpers::prefix(block.launchContext(), scalar::Multiply, input, suffixProd, true, true);
    gradI->applyTrueBroadcast(sd::BroadcastOpsTuple::Assign(), prefixProd, gradI);
    *gradI *= *suffixProd;
    *gradI *= gradO->e(0);
    delete prefixProd;
    delete suffixProd;
    delete castInput;
    delete castGradO;
  } else {
    bool keepDims = false;
    auto dimensions = *block.getIArguments();

    if (block.width() > 2) {
      auto axesVector = INPUT_VARIABLE(2);
      helpers::adjustAxis(input->rankOf(), axesVector, dimensions);
    }

    if (block.getBArguments()->size())
      keepDims = B_ARG(0);
    else if (block.getTArguments()->size())
      keepDims = (bool)T_ARG(0);

    REQUIRE_TRUE(
        dimensions.size() <= static_cast<size_t>(input->rankOf()), 0,
        "REDUCE_NORM1_BP OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
        dimensions.size());

    for (const auto& item : dimensions)
    REQUIRE_TRUE(
        item >= -input->rankOf() && item < input->rankOf(), 0,
        "REDUCE_NORM1_BP OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
        input->rankOf(), input->rankOf(), item);

    // *** calculations *** //

    // dL/dx_k = gradO * (product of every OTHER element in x_k's reduction group), computed
    // without ever dividing by x_k: an exclusive forward prefix product times an exclusive
    // reverse suffix product, each scanned per-TAD along `dimensions` (see the lengthOf()==1
    // branch above for the whole-array form; same reasoning, same reason it is exact at zero).
    // allTensorsAlongDimension expects normalized (non-negative) axes, same as cumprod_bp's
    // own dims normalization before its prefix() calls (cumprod.cpp) -- `dimensions` itself is
    // left untouched since evalReduceShapeInfo below still consumes its original, REQUIRE_TRUE-
    // validated (possibly negative) form.
    std::vector<sd::LongType> normalizedDims(dimensions);
    for (auto& d : normalizedDims)
      if (d < 0) d += input->rankOf();

    // In gradI's type, as the lengthOf() == 1 branch above: an input or gradO of another type converts first.
    NDArray* castInput = input->dataType() == gradI->dataType() ? nullptr : input->cast(gradI->dataType());
    NDArray* castGradO = gradO->dataType() == gradI->dataType() ? nullptr : gradO->cast(gradI->dataType());
    if (castInput != nullptr) input = castInput;
    if (castGradO != nullptr) gradO = castGradO;

    NDArray* prefixProd = input->dup();
    NDArray* suffixProd = input->dup();
    helpers::prefix(block.launchContext(), scalar::Multiply, input, prefixProd, normalizedDims, true, false);
    helpers::prefix(block.launchContext(), scalar::Multiply, input, suffixProd, normalizedDims, true, true);
    gradI->applyTrueBroadcast(sd::BroadcastOpsTuple::Assign(), prefixProd, gradI);
    *gradI *= *suffixProd;
    delete prefixProd;
    delete suffixProd;

    if (!keepDims) {
      auto gradOShapeKeepDims =
          ShapeUtils::evalReduceShapeInfo(gradO->ordering(), &dimensions, *input, true, false, block.getWorkspace());
      std::vector<sd::LongType> shape =  ShapeUtils::pullShapeFromShapeInfo(
          gradOShapeKeepDims);
      auto* reshaped = gradO->reshape(gradO->ordering(), shape);
      gradI->applyTrueBroadcast(sd::BroadcastOpsTuple::Multiply(), reshaped, gradI);
      // reshape always returns a new array; isView() reflects gradO's flags, not ownership.
      delete reshaped;
    } else
      gradI->applyTrueBroadcast(sd::BroadcastOpsTuple::Multiply(), gradO, gradI);
    delete castInput;
    delete castGradO;
  }

  return sd::Status::OK;
}

DECLARE_SHAPE_FN(reduce_prod_bp) {
  auto dimensions = *block.getIArguments();
  if (block.width() > 2) {
    auto axesVector = INPUT_VARIABLE(2);
    helpers::adjustAxis(shape::rank(inputShape->at(0)), axesVector, dimensions);
  }

  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(inputShape->at(0)[0]), 0,
      "REDUCE_PROD_BP OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto& item : dimensions)
  REQUIRE_TRUE(
      item >= -inputShape->at(0)[0] && item < inputShape->at(0)[0], 0,
      "REDUCE_PROD_BP OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
      inputShape->at(0)[0], inputShape->at(0)[0], item);

  const auto gradType =
      inputShape->size() > 1 ? ArrayOptions::dataType(inputShape->at(1)) : ArrayOptions::dataType(inputShape->at(0));
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(gradType, inputShape->at(0)));
}

DECLARE_TYPES(reduce_prod_bp) {
  // The axes (input 2 of the three-input form) are read as numbers (ADR-0166 "Input roles").
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {2}, 3);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}


}  // namespace ops
}  // namespace sd

#endif
