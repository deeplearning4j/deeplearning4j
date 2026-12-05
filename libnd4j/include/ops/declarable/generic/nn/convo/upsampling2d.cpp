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
// @author raver119, created on 29/10/17.
// @author Yurii Shyrma (iuriish@yahoo.com), changed on 03.05.2018
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_upsampling2d)

#include <ops/declarable/headers/convo.h>
#include <ops/declarable/helpers/convolutions.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(upsampling2d, 1, 1, false, 0, 2) {
  auto input = INPUT_VARIABLE(0);  // [bS, iC, iH, iW] (NCHW) or [bS, iH, iW, iC] (NHWC)
  auto output =
      OUTPUT_NULLIFIED(0);  // [bS, iC, factorH*iH, factorW*iW ] (NCHW) or [bS, factorH*iH, factorW*iW, iC] (NHWC)

  const int factorH = INT_ARG(0);
  const int factorW = INT_ARG(1);
  const int isNCHW = block.getIArguments()->size() > 2 ? INT_ARG(2) : 0;  // INT_ARG(2) is isNCHW: 1-NCHW, 0-NHWC (default 0 = NHWC)

  REQUIRE_TRUE(input->rankOf() == 4, 0, "UPSAMPLING2D op: input should be 4D, but got %i instead!", input->rankOf());
  REQUIRE_TRUE(output->rankOf() == 4, 0, "UPSAMPLING2D op: output should be 4D, but got %i instead!", output->rankOf());

  ConvolutionUtils::upsampling2d(block, *input, *output, factorH, factorW, (bool)isNCHW);

  return sd::Status::OK;
}
DECLARE_SYN(upsampling, upsampling2d);

DECLARE_TYPES(upsampling2d) {
  // An FP8 call repeats elements without reading values: a bit-exact storage copy (OpDescriptor.h Fp8Legalization).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::STORAGE_COPY);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
  // Nearest-neighbour upsampling repeats input values without computing on them: the output has
  // the input's type, whatever it is.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setSameMode(true);
}

DECLARE_SHAPE_FN(upsampling2d) {
  auto inputShapeInfo = inputShape->at(0);

  REQUIRE_TRUE(inputShapeInfo[0] == 4, 0, "UPSAMPLING2D op: input should be 4D, but got %i instead!",
               inputShapeInfo[0]);

  const LongType factorH = INT_ARG(0);
  const LongType factorW = INT_ARG(1);
  const int isNCHW = block.getIArguments()->size() > 2 ? INT_ARG(2) : 0;  // INT_ARG(2) is isNCHW: 1-NCHW, 0-NHWC (default 0 = NHWC)

  sd::LongType *outputShapeInfo = nullptr;
  ALLOCATE(outputShapeInfo, block.getWorkspace(), shape::shapeInfoLength(inputShapeInfo[0]), sd::LongType);

  outputShapeInfo[0] = inputShapeInfo[0];
  outputShapeInfo[1] = inputShapeInfo[1];

  if (isNCHW) {
    outputShapeInfo[2] = inputShapeInfo[2];
    outputShapeInfo[3] = inputShapeInfo[3] * factorH;
    outputShapeInfo[4] = inputShapeInfo[4] * factorW;
  } else {
    outputShapeInfo[2] = inputShapeInfo[2] * factorH;
    outputShapeInfo[3] = inputShapeInfo[3] * factorW;
    outputShapeInfo[4] = inputShapeInfo[4];
  }

  ShapeUtils::updateStridesAndType(outputShapeInfo, inputShapeInfo, shape::order(inputShapeInfo));

  auto outputShapeInfoConstant = CONSTANT(outputShapeInfo);
  RELEASE(outputShapeInfo, block.getWorkspace());
  return SHAPELIST(outputShapeInfoConstant);
}

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_upsampling2d)

// The backward op has its own selective-rendering guard: a build that keeps upsampling2d_bp without the forward op (or
// the reverse) must still render the one it kept.
#if NOT_EXCLUDED(OP_upsampling2d_bp)

#include <ops/declarable/headers/convo.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

namespace sd {
namespace ops {

DECLARE_TYPES(upsampling2d_bp) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  // gradI is the sum of gradO over each factor window: a reduction (its KernelSpec row is REDUCTION).
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_BACKWARD | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
}

//////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(upsampling2d_bp, 2, 1, false, 0, 0) {
  // NDArray<T>* input = INPUT_VARIABLE(0);             // [bS, iC, iH, iW] (NCHW) or [bS, iH, iW, iC] (NHWC)
  auto gradO =
      INPUT_VARIABLE(1);  // [bS, iC, factorH*iH, factorW*iW ] (NCHW) or [bS, factorH*iH, factorW*iW, iC] (NHWC)
  auto gradI = OUTPUT_NULLIFIED(0);  // [bS, iC, iH, iW] (NCHW) or [bS, iH, iW, iC] (NHWC)

  const int isNCHW = block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;  // INT_ARG(0) is isNCHW: 1-NCHW, 0-NHWC (default 0 = NHWC)

  REQUIRE_TRUE(gradO->rankOf() == 4, 0, "UPSAMPLING2D_BP op: output's gradient array must be 4D, but got %i instead!",
               gradO->rankOf());
  REQUIRE_TRUE(gradI->rankOf() == 4, 0, "UPSAMPLING2D_BP op: input's gradient array must be 4D, but got %i instead!",
               gradI->rankOf());

  ConvolutionUtils::upsampling2dBP(block, *gradO, *gradI, (bool)isNCHW);

  return sd::Status::OK;
}
DECLARE_SYN(upsampling_bp, upsampling2d_bp);

DECLARE_SHAPE_FN(upsampling2d_bp) {
  REQUIRE_TRUE(inputShape->at(0)[0] == 4, 0, "UPSAMPLING2D_BP op: input array must be 4D, but got %i instead!",
               inputShape->at(0)[0]);
  REQUIRE_TRUE(inputShape->at(1)[0] == 4, 0,
               "UPSAMPLING2D_BP op: output's gradient array must be 4D, but got %i instead!", inputShape->at(1)[0]);

  // Widen only (widened_gradient_operands.h): gradI has gradO's type, as before, when it is floating, and for an
  // integer or bool gradO the joined floating type of the data and gradO. The helper reads gradO in its own type and
  // writes gradI in its own (SD_COMMON_TYPES x SD_FLOAT_TYPES), so an integer gradO needs no conversion.
  const DataType gradientType = helpers::widenedGradientType(
      ArrayOptions::dataType(inputShape->at(1)), joinedFloatingOutputType(*this->getOpDescriptor(), *inputShape));
  auto gradIShapeInfo =
      ShapeBuilders::copyShapeInfoAndType(inputShape->at(0), gradientType, false, block.getWorkspace());

  auto result = CONSTANT(gradIShapeInfo);
  delete[] gradIShapeInfo;
  return SHAPELIST(result);
}

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_upsampling2d_bp)
