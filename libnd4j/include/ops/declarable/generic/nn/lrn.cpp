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
// @author raver119 on 29/10/17
// @author GS <sgazeos@gmail.com> 2/16/18
// @author Yurii Shyrma (iuriish@yahoo.com) -> back prop author
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_lrn)

#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/lrn.h>

#include <limits>

namespace sd {
namespace ops {

DECLARE_TYPES(lrn) {
  getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING);
   getOpDescriptor()->setAllowedInputTypes(sd::DataType::ANY)->setAllowedOutputTypes({ALL_FLOATS}); }

// INT_ARG(0): depthBefore, the half window before the centre (the symmetric half-width `depth` when INT_ARG(1) is
// absent). Optional INT_ARG(1): depthAfter, the half window after the centre; defaults to INT_ARG(0).
static void lrnValidateWindow(sd::graph::Context& block, const char* opName) {
  REQUIRE_TRUE(block.numI() == 1 || block.numI() == 2, 0,
               "%s: expected 1 INT arg (depth) or 2 INT args (depthBefore, depthAfter), but got %i", opName,
               static_cast<int>(block.numI()));
  const LongType depthBefore = helpers::lrnDepthBefore(block);
  const LongType depthAfter = helpers::lrnDepthAfter(block);
  REQUIRE_TRUE(depthBefore >= 0 && depthAfter >= 0, 0,
               "%s: depthBefore and depthAfter (half windows) must be >= 0, but got %lld and %lld", opName,
               static_cast<long long>(depthBefore), static_cast<long long>(depthAfter));
  REQUIRE_TRUE(depthBefore <= std::numeric_limits<int>::max() && depthAfter <= std::numeric_limits<int>::max(), 0,
               "%s: depthBefore and depthAfter must fit in int, but got %lld and %lld", opName,
               static_cast<long long>(depthBefore), static_cast<long long>(depthAfter));
}

CONFIGURABLE_OP_IMPL(lrn, 1, 1, true, 3, 1) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() == 4, 0, "lrn: Input rank of 4 expected, but got %i instead", input->rankOf());
  // the helpers write the output in the input's dtype (the dtype this op's shape function gives the output)
  REQUIRE_TRUE(output->dataType() == input->dataType(), 0, "lrn: output dtype %s must match the input dtype %s",
               DataTypeUtils::asString(output->dataType()).c_str(), DataTypeUtils::asString(input->dataType()).c_str());

  double alpha = T_ARG(1);
  double beta = T_ARG(2);
  double bias = T_ARG(0);
  lrnValidateWindow(block, "lrn");
  const int depthBefore = static_cast<int>(helpers::lrnDepthBefore(block));
  const int depthAfter = static_cast<int>(helpers::lrnDepthAfter(block));

  return helpers::lrnFunctor(block, input, output, depthBefore, depthAfter, bias, alpha, beta);
}

DECLARE_TYPES(lrn_bp) {
  getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  getOpDescriptor()->setAllowedInputTypes(sd::DataType::ANY)->setAllowedOutputTypes({ALL_FLOATS});
}

CONFIGURABLE_OP_IMPL(lrn_bp, 2, 1, true, 3, 1) {
  auto input = INPUT_VARIABLE(0);
  auto gradO = INPUT_VARIABLE(1);
  auto gradI = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() == 4, 0, "lrn_bp: Input rank of 4 expected, but got %i instead", input->rankOf());
  REQUIRE_TRUE(input->isSameShape(gradO), 0,
               "lrn_bp: Both input and grad_output should have the same shape, but got %s and %s correspondingly !",
               ShapeUtils::shapeAsString(input).c_str(), ShapeUtils::shapeAsString(gradO).c_str());

  float bias = T_ARG(0);
  float alpha = T_ARG(1);
  float beta = T_ARG(2);
  lrnValidateWindow(block, "lrn_bp");
  const int depthBefore = static_cast<int>(helpers::lrnDepthBefore(block));
  const int depthAfter = static_cast<int>(helpers::lrnDepthAfter(block));
  REQUIRE_TRUE(gradI->isSameShape(input), 0, "lrn_bp: gradI must have the input shape %s, but got %s",
               ShapeUtils::shapeAsString(input).c_str(), ShapeUtils::shapeAsString(gradI).c_str());
  // the helpers write gradI in the input's dtype (the dtype this op's shape function gives gradI)
  REQUIRE_TRUE(gradI->dataType() == input->dataType(), 0, "lrn_bp: gradI dtype %s must match the input dtype %s",
               DataTypeUtils::asString(gradI->dataType()).c_str(), DataTypeUtils::asString(input->dataType()).c_str());

  // the bp helpers sum over the mirrored window [j - depthAfter, j + depthBefore] (see helpers/lrn.h)
  helpers::lrnBP(block, *input, *gradO, *gradI, depthBefore, depthAfter, bias, alpha, beta);

  return sd::Status::OK;
}
DECLARE_SYN(local_response_normalization, lrn);

}  // namespace ops
}  // namespace sd

#endif
