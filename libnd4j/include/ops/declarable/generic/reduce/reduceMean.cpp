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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 01.06.2018
//
#include <array/DataTypeUtils.h>
#include <ops/declarable/headers/parity_ops.h>
#include <system/op_boilerplate.h>
#include <helpers/ConstantShapeHelper.h>
#include <string>

#if NOT_EXCLUDED(OP_reduce_mean)
#include <ops/declarable/helpers/axis.h>
namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(reduce_mean, -1, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);
  auto dimensions = *block.getIArguments();

  if (block.width() > 1) {
    auto axesVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(input->rankOf(), axesVector, dimensions);
    // TF semantics: empty axis input means no reduction (return input unchanged)
    if (dimensions.empty()) {
      output->assign(input);
      return sd::Status::OK;
    }
  }

  bool keepDims = false;
  if (block.getBArguments()->size())
    keepDims = B_ARG(0);
  else if (block.getTArguments()->size())
    keepDims = (bool)T_ARG(0);

  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(input->rankOf()), 0,
      "REDUCE_MEAN OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto &item : dimensions) {
    REQUIRE_TRUE(item >= -input->rankOf() && item < input->rankOf(), 0,
                 "REDUCE_MEAN OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
                 input->rankOf(), input->rankOf(), item);
  }

  input->reduceAlongDimension(reduce::Mean, output, &dimensions, keepDims);
  return sd::Status::OK;
}

DECLARE_SHAPE_FN(reduce_mean) {
  auto dimensions = *block.getIArguments();
  auto in = inputShape->at(0);
  if (block.width() > 1) {
    auto axesVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(shape::rank(in), axesVector, dimensions);
    // TF semantics: empty axis input means no reduction (return input shape unchanged)
    if (dimensions.empty()) {
      return SHAPELIST(CONSTANT(inputShape->at(0)));
    }
  }

  bool keepDims = false;
  if (block.getBArguments()->size())
    keepDims = B_ARG(0);
  else if (block.getTArguments()->size())
    keepDims = (bool)T_ARG(0);

  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(in[0]), 0,
      "REDUCE_MEAN OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto &item : dimensions)
  REQUIRE_TRUE(item >= -inputShape->at(0)[0] && item < inputShape->at(0)[0], 0,
               "REDUCE_MEAN OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
               inputShape->at(0)[0], inputShape->at(0)[0], item);

  auto outShapeInfo = ShapeUtils::evalReduceShapeInfo(shape::order(in), &dimensions, in,
                                                      DataTypeUtils::pickFloatingType(ArrayOptions::dataType(in)),
                                                      keepDims, false, block.getWorkspace());

  return SHAPELIST(outShapeInfo);
}

DECLARE_TYPES(reduce_mean) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS})->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(1) (axes) values via adjustAxis when wired (block.width() > 1);
  // natural numInputs gating excludes it for the width==1 (iArgs-only) invocation.
  getOpDescriptor()->setShapeValueInputs({1});
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(reduce_mean_bp, -2, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto gradO = INPUT_VARIABLE(1);
  auto gradI = OUTPUT_VARIABLE(0);

  auto dimensions = *block.getIArguments();
  if (block.width() > 2) {
    auto axesVector = INPUT_VARIABLE(2);
    helpers::adjustAxis(input->rankOf(), axesVector, dimensions);
  }

  bool keepDims = false;
  if (block.getBArguments()->size())
    keepDims = B_ARG(0);
  else if (block.getTArguments()->size())
    keepDims = (bool)T_ARG(0);
  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(input->rankOf()), 0,
      "REDUCE_MEAN_BP OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto &item : dimensions)
    REQUIRE_TRUE(
        item >= -input->rankOf() && item < input->rankOf(), 0,
        "REDUCE_MEAN_BP OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
        input->rankOf(), input->rankOf(), item);

  // One formula for every gradO, a one-element one included: gradI is
  // 1/N = gradO.length / input.length stored in gradI's type, times gradO
  // (the reduce_mean_bp KernelSpec row every compiled lane runs). N counts
  // each reduced axis once, however often the list repeats it.
  double val = static_cast<double>(gradO->lengthOf() < 1 ? 1 : gradO->lengthOf()) /
               static_cast<double>(input->lengthOf() < 1 ? 1 : input->lengthOf());
  // The broadcast reads gradO in gradI's type, so another type converts first.
  NDArray* castGradO = gradO->dataType() == gradI->dataType() ? nullptr : gradO->cast(gradI->dataType());
  if (castGradO != nullptr) gradO = castGradO;
  gradI->assign(val);
  if (!keepDims && gradO->lengthOf() > 1) {
    auto gradOShapeKeepDims =
        ShapeUtils::evalReduceShapeInfo(gradO->ordering(), &dimensions, *input, true, false, block.getWorkspace());

    std::vector<sd::LongType> shape =  ShapeUtils::pullShapeFromShapeInfo(
        gradOShapeKeepDims);
    NDArray *reshapedGradO = gradO->reshape(gradO->ordering(), shape);
    gradI->applyTrueBroadcast(sd::BroadcastOpsTuple::Multiply(), reshapedGradO, gradI);
    // reshape always returns a new array; isView() reflects gradO's flags, not ownership.
    delete reshapedGradO;
  } else {
    gradI->applyTrueBroadcast(sd::BroadcastOpsTuple::Multiply(), gradO, gradI);
  }

  delete castGradO;
  return sd::Status::OK;
}

DECLARE_SHAPE_FN(reduce_mean_bp) {
  auto in = inputShape->at(0);
  auto dimensions = *block.getIArguments();
  auto rank = shape::rank(in);

  if (block.width() > 2) {
    // Guard: INPUT_VARIABLE(2) can be null during the DSP shape pre-pass when
    // _fastpath_in is null-padded to slot.wiring.numInputs. Passing null to
    // adjustAxis causes SIGSEGV (NDArray::shapeInfo with this=0x0, si_addr=0x10).
    // adjustAxis already handles null (cpu/axis.cpp), but guard here too for clarity.
    auto axesVector = INPUT_VARIABLE(2);
    if (axesVector != nullptr) {
      helpers::adjustAxis(rank, axesVector, dimensions);
    }
  }
  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(rank), 0,
      "REDUCE_MEAN_BP OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto &item : dimensions)
  REQUIRE_TRUE(
      item >= -rank || item < rank, 0,
      "REDUCE_MEAN_BP OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !", rank,
      rank, item);

  // Use ConstantShapeHelper to create a persistent copy of the shape
  auto outShapeInfo = ConstantShapeHelper::getInstance().createFromExisting(in);
  return SHAPELIST(outShapeInfo);
}

DECLARE_TYPES(reduce_mean_bp) {
  // The axes (input 2 of the three-input form) are read as numbers (ADR-0166 "Input roles")
  // and validated by DECLARE_SHAPE_FN, so 3-input calls key plans by the axes values.
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {2}, 3);
  getOpDescriptor()->addShapeValueInputs({2}, 3);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD |
                               OP_TRAIT_VALUE_DEPENDENT_SHAPE);
}

}  // namespace ops
}  // namespace sd
#endif
