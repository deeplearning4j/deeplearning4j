/*
*  ******************************************************************************
*  *
*  *
*  * This program and the accompanying materials are made available under the
*  * terms of the Apache License, Version 2.0 which is available at
*  * https://www.apache.org/licenses/LICENSE-2.0.
*  *
*  * See the NOTICE file distributed with this work for additional
*  * information regarding copyright ownership.
*  * Unless required by applicable law or agreed to in writing, software
*  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
*  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
*  * License for the specific language governing permissions and limitations
*  * under the License.
*  *
*  * SPDX-License-Identifier: Apache-2.0
*  *****************************************************************************
*/

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_center_and_sharpen)

#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/center_and_sharpen.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(center_and_sharpen, 2, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto center = INPUT_VARIABLE(1);
  auto output = OUTPUT_VARIABLE(0);

  double temperature = block.getTArguments()->size() > 0 ? T_ARG(0) : 0.07;

  LongType nonUnit = -1;
  REQUIRE_TRUE(input->rankOf() == 2, 0, "CENTER_AND_SHARPEN op: input must be [batch, dim], but got rank %i",
               input->rankOf());
  REQUIRE_TRUE(center->lengthOf() == input->sizeAt(1) && shape::isCommonVector(center->shapeInfo(), nonUnit), 0,
               "CENTER_AND_SHARPEN op: center must be a vector of the input's %lld columns, but got %s",
               (long long)input->sizeAt(1), ShapeUtils::shapeAsString(center).c_str());
  REQUIRE_TRUE(center->dataType() == input->dataType() && output->dataType() == input->dataType(), 0,
               "CENTER_AND_SHARPEN op: input, center and output must share one data type");
  REQUIRE_TRUE(temperature != 0.0, 0, "CENTER_AND_SHARPEN op: temperature must be non-zero");

  helpers::centerAndSharpen(input, center, output, temperature, block.launchContext());

  return sd::Status::OK;
}

DECLARE_TYPES(center_and_sharpen) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
  getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
  // A row softmax of (input - center) / temperature, like softmax: not elementwise. As an
  // elementwise chain tail FusionPass would alias the [batch, dim] output onto the input the
  // chain feeds, the [dim] center included.
  getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(center_and_sharpen) {
  return SHAPELIST(CONSTANT(inputShape->at(0)));
}

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_center_and_sharpen)

// The backward op has its own selective-rendering guard: a build that keeps
// center_and_sharpen_bp without the forward op (or the reverse) must still
// register the one it kept.
#if NOT_EXCLUDED(OP_center_and_sharpen_bp)

#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/center_and_sharpen.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////

CUSTOM_OP_IMPL(center_and_sharpen_bp, 3, 2, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto center = INPUT_VARIABLE(1);
  auto gradOutput = INPUT_VARIABLE(2);

  auto dLdInput = OUTPUT_VARIABLE(0);
  auto dLdCenter = OUTPUT_VARIABLE(1);

  double temperature = block.getTArguments()->size() > 0 ? T_ARG(0) : 0.07;

  LongType nonUnit = -1;
  REQUIRE_TRUE(input->rankOf() == 2 && gradOutput->isSameShape(input), 0,
               "CENTER_AND_SHARPEN_BP op: input and gradOutput must be one [batch, dim] shape, but got %s and %s",
               ShapeUtils::shapeAsString(input).c_str(), ShapeUtils::shapeAsString(gradOutput).c_str());
  REQUIRE_TRUE(center->lengthOf() == input->sizeAt(1) && shape::isCommonVector(center->shapeInfo(), nonUnit), 0,
               "CENTER_AND_SHARPEN_BP op: center must be a vector of the input's %lld columns, but got %s",
               (long long)input->sizeAt(1), ShapeUtils::shapeAsString(center).c_str());
  REQUIRE_TRUE(center->dataType() == input->dataType() && gradOutput->dataType() == input->dataType() &&
                   dLdInput->dataType() == input->dataType() && dLdCenter->dataType() == input->dataType(),
               0, "CENTER_AND_SHARPEN_BP op: every input and output must share one data type");
  REQUIRE_TRUE(dLdCenter->lengthOf() == center->lengthOf() && shape::isCommonVector(dLdCenter->shapeInfo(), nonUnit),
               0, "CENTER_AND_SHARPEN_BP op: dLdCenter must be a vector of the center's length");
  REQUIRE_TRUE(temperature != 0.0, 0, "CENTER_AND_SHARPEN_BP op: temperature must be non-zero");

  helpers::centerAndSharpenBp(input, center, gradOutput, dLdInput, dLdCenter, temperature, block.launchContext());

  return sd::Status::OK;
}

DECLARE_TYPES(center_and_sharpen_bp) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
  getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

DECLARE_SHAPE_FN(center_and_sharpen_bp) {
  return SHAPELIST(CONSTANT(inputShape->at(0)), CONSTANT(inputShape->at(1)));
}

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_center_and_sharpen_bp)
