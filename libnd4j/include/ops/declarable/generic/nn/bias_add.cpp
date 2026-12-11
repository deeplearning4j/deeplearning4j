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
// @author raver119@gmail.com
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_biasadd)

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/addBias.h>

namespace sd {
namespace ops {

////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(biasadd, 2, 1, true, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto bias = INPUT_VARIABLE(1);

  auto output = OUTPUT_VARIABLE(0);

  const bool isNCHW = !block.getBArguments()->empty() ? B_ARG(0) : false;
  const sd::LongType channelDim = isNCHW ? 1 : input->rankOf() - 1;  // second or last

  REQUIRE_TRUE(bias->rankOf() == 1, 0, "BIASADD CUSTOM_OP: bias array should have rank = 1, but got %i instead !",
               bias->rankOf());

  REQUIRE_TRUE(bias->sizeAt(0) == input->sizeAt(channelDim), 0,
               "BIASADD CUSTOM_OP: shapes of bias %s and input %s arrays are not suitable for broadcast operation "
               "along channel dimension %i !",
               ShapeUtils::shapeAsString(bias).c_str(), ShapeUtils::shapeAsString(input).c_str(), channelDim);

  REQUIRE_TRUE(output->isSameShape(input), 0,
               "BIASADD CUSTOM_OP: wrong shape of output array, expected is %s but got %s instead !",
               ShapeUtils::shapeAsString(input).c_str(), ShapeUtils::shapeAsString(output).c_str());

  // The bias is rounded to the input's type and added in it; the sum is stored in that same type.
  REQUIRE_TRUE(output->dataType() == input->dataType(), 0,
               "BIASADD CUSTOM_OP: output type %s must match the input type %s !",
               DataTypeUtils::asString(output->dataType()).c_str(), DataTypeUtils::asString(input->dataType()).c_str());

  helpers::addBias(block, *input, *bias, *output, isNCHW);

  return sd::Status::OK;
}
DECLARE_SYN(bias_add, biasadd);

////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(biasadd) {
  // The output takes the input's shape and type; the bias only contributes its values.
  return SHAPELIST(CONSTANT(inputShape->at(0)));
}

DECLARE_TYPES(biasadd) {
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  // helpers::addBias runs every numeric input x bias pair (SD_NUMERIC_TYPES on CPU and CUDA): an integer
  // product (conv2d, pointwise_conv2d, deconv2d of integer operands) takes its bias in its own type.
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS})
      ->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS});
}

////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(biasadd_bp, 3, 2, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto bias = INPUT_VARIABLE(1);
  auto gradO = INPUT_VARIABLE(2);

  auto gradI = OUTPUT_VARIABLE(0);
  auto gradB = OUTPUT_VARIABLE(1);

  const bool isNCHW = !block.getBArguments()->empty() ? B_ARG(0) : false;
  const int channelDim = isNCHW ? 1 : input->rankOf() - 1;  // second or last

  gradI->assign(gradO);

  std::vector<sd::LongType> channel;
  channel.push_back(channelDim);
  auto dims = ShapeUtils::evalDimsToExclude(gradO->rankOf(), 1, channel.data());
  if (dims->empty()) {
    gradB->assign(gradO);
  } else {
    gradO->reduceAlongDimension(sd::reduce::Sum, gradB, dims);
  }
  delete dims;
  return sd::Status::OK;
}
DECLARE_SYN(BiasAddGrad, biasadd_bp);

////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(biasadd_bp) {
  auto input = inputShape->at(0);
  auto bias = inputShape->at(1);
  return SHAPELIST(CONSTANT(input), CONSTANT(bias));
}

DECLARE_TYPES(biasadd_bp) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): gradB's reduce Sum selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  // gradI = assign(gradO) and gradB = reduce Sum(gradO) are both type-generic, and the shape function
  // types the two gradients from input and bias, so integer gradients are as valid as floating ones.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS});
}

}  // namespace ops
}  // namespace sd

#endif
