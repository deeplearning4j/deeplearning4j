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
// @author raver119@gmail.com, created on 29/10/17.
// @author Yurii Shyrma (iuriish@yahoo.com), changed on 14.05.2018
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_pnormpool2d)

#include <ops/declarable/headers/convo.h>
#include <ops/declarable/helpers/convolutions.h>
#include <limits>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(pnormpool2d, 1, 1, false, 0, 10) {
  REQUIRE_OK(this->validateInputLengthMatch(block));
  REQUIRE_OK(this->validateInputDimensionsMatch(block));
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_NULLIFIED(0);

  REQUIRE_TRUE(input->rankOf() == 4, 0, "PNORMPOOL2D op: input should have rank of 4, but got %i instead",
               input->rankOf());

  LongType kY = INT_ARG(0);
  LongType kX = INT_ARG(1);
  LongType sY = INT_ARG(2);
  LongType sX = INT_ARG(3);
  LongType pY = INT_ARG(4);
  LongType pX = INT_ARG(5);
  LongType dY = INT_ARG(6);
  LongType dX = INT_ARG(7);
  bool isSameMode = static_cast<bool>(INT_ARG(8));
  auto extraParam0 = INT_ARG(9);
  REQUIRE_TRUE(extraParam0 > 0, 0, "PNORMPOOL2D op: p-norm must be a positive integer");

  REQUIRE_TRUE(dY != 0 && dX != 0, 0, "PNORMPOOL2D op: dilation must not be zero, but got instead {%i, %i}", dY, dX);

  LongType oY = 0;
  LongType oX = 0;

  int isNCHW = block.getIArguments()->size() > 10 ? !INT_ARG(10) : 1;  // 1-NHWC, 0-NCHW

  if (!isNCHW) {
    std::vector<sd::LongType> perm = {0, 3, 1, 2};
    input = input->permute(perm, false, false);    // [bS, iH, iW, iC] -> [bS, iC, iH, iW]
    output = output->permute(perm, false, false);  // [bS, oH, oW, iC] -> [bS, iC, oH, oW]
  }

  const LongType inY = static_cast<LongType>(input->sizeAt(2));
  const LongType inX = static_cast<LongType>(input->sizeAt(3));

  ConvolutionUtils::calcOutSizePool2D(oY, oX, kY, kX, sY, sX, pY, pX, dY, dX, inY, inX, isSameMode);

  if (isSameMode) ConvolutionUtils::calcPadding2D(pY, pX, oY, oX, inY, inX, kY, kX, sY, sX, dY, dX);

  // 0,1 - kernel Height/Width; 2,3 - stride Height/Width; 4,5 - pad Height/Width; 6,7 - dilation Height/Width; 8 -
  // poolingMode; 9 - divisor;
  ConvolutionUtils::pooling2d(block, *input, *output, kY, kX, sY, sX, pY, pX, dY, dX, PNORM_POOL,
                              extraParam0);

  if (!isNCHW) {
    delete input;
    delete output;
  }

  return Status::OK;
}
DECLARE_SYN(PnormPool2D, pnormpool2d);
DECLARE_SYN(PnormPool, pnormpool2d);
DECLARE_SYN(pnormpool, pnormpool2d);

DECLARE_TYPES(pnormpool2d) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
  // A p-norm is floating: an integer or bool input converts to the floating output before the body (VALUE input,
  // ADR-0131). Pooled in its own integer AggregateType, 1/p truncated to 0 and every window gave pow(sum, 0) == 1.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->setValueInputs({0});
}

DECLARE_SHAPE_FN(pnormpool2d) {
  auto inShape = inputShape->at(0);
  auto shapeOf = shape::shapeOf(inShape);

  // 0,1 - kernel Height/Width; 2,3 - stride Height/Width; 4,5 - pad Height/Width; 6,7 - dilation Height/Width; 8 - same
  // mode;
  std::vector<LongType> argI = *(block.getIArguments());
  LongType kH = INT_ARG(0);
  LongType kW = INT_ARG(1);
  LongType sH = INT_ARG(2);
  LongType sW = INT_ARG(3);
  LongType pH = INT_ARG(4);
  LongType pW = INT_ARG(5);
  LongType dH = INT_ARG(6);
  LongType dW = INT_ARG(7);
  // Pooling's same-mode iArg is a bool, decoded exactly as the op body does
  // (`static_cast<bool>(INT_ARG(8))`): any nonzero value is SAME. Pooling has no CAUSAL mode, so the raw value must
  // never reach calcOutSizePool2D.
  const bool isSameMode = static_cast<bool>(INT_ARG(8));
  int isNCHW = block.getIArguments()->size() > 10 ? !INT_ARG(10) : 1;  // 1-NHWC, 0-NCHW

  REQUIRE_TRUE(dH != 0 && dW != 0, 0, "PNORMPOOL2D op: dilation must not be zero, but got instead {%i, %i}", dH, dW);

  LongType bS = shapeOf[0];
  LongType iC = isNCHW ? shapeOf[1] : shapeOf[3];
  LongType iH = isNCHW ? shapeOf[2] : shapeOf[1];
  LongType iW = isNCHW ? shapeOf[3] : shapeOf[2];
  char order = shape::order(inShape);  // output order must be equal to input order

  // calculate output Height/Width
  LongType oH, oW;
  ConvolutionUtils::calcOutSizePool2D(oH, oW, kH, kW, sH, sW, pH, pW, dH, dW, iH, iW, isSameMode);
  // allocate memory for new shape
  LongType newShape[4];

  newShape[0] = bS;
  if (isNCHW) {
    newShape[1] = iC;
    newShape[2] = oH;
    newShape[3] = oW;
  } else {
    newShape[1] = oH;
    newShape[2] = oW;
    newShape[3] = iC;
  }

  auto ret = SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(
                                                                             DataTypeUtils::pickFloatingType(ArrayOptions::dataType(inShape)),
                                                                             order,
                                                                             4,
                                                                             newShape)->primary());
  return ret;
}

DECLARE_TYPES(pnormpool2d_bp) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_BACKWARD);
  // input (0) and gradO (1) are VALUE inputs: both convert to gradI's floating type before the body (ADR-0131).
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->setValueInputs({0, 1});
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(pnormpool2d_bp, 2, 1, false, 1, 10) {
  auto input = INPUT_VARIABLE(0);    // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  auto gradO = INPUT_VARIABLE(1);    // [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCHW), epsilon_next
  auto gradI = OUTPUT_NULLIFIED(0);  // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW), epsilon

  LongType kH = INT_ARG(0);          // filter(kernel) height
  LongType kW = INT_ARG(1);          // filter(kernel) width
  LongType sH = INT_ARG(2);          // strides height
  LongType sW = INT_ARG(3);          // strides width
  LongType pH = INT_ARG(4);          // paddings height
  LongType pW = INT_ARG(5);          // paddings width
  LongType dH = INT_ARG(6);          // dilations height
  LongType dW = INT_ARG(7);          // dilations width
  int isSameMode = INT_ARG(8);  // 0-VALID, 1-SAME
  int pnorm = INT_ARG(9);
  int isNCHW = block.getIArguments()->size() > 10 ? !INT_ARG(10) : 1;  // 1-NHWC, 0-NCHW

  const double eps = T_ARG(0);
  REQUIRE_TRUE(pnorm > 0, 0, "PNORMPOOL2D_BP op: p-norm must be a positive integer");
  REQUIRE_TRUE(eps >= 0 && eps < std::numeric_limits<double>::infinity(), 0,
               "PNORMPOOL2D_BP op: epsilon must be finite and nonnegative");

  REQUIRE_TRUE(input->rankOf() == 4, 0, "PNORMPOOL2D_BP op: input should have rank of 4, but got %i instead",
               input->rankOf());
  REQUIRE_TRUE(dH != 0 && dW != 0, 0, "PNORMPOOL2D_BP op: dilation must not be zero, but got instead {%i, %i}", dH, dW);

  LongType bS, iC, iH, iW, oC, oH,
      oW;  // batch size, input channels, input height/width, output channels, output height/width;
  LongType indIOioC, indIiH, indWoC, indWiC, indWkH, indOoH;  // corresponding indexes
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, 0, *input, *gradO, bS, iC, iH, iW, oC, oH, oW, indIOioC, indIiH,
                                             indWiC, indWoC, indWkH, indOoH);

  std::vector<LongType> expectedGradOShape =
      ShapeUtils::composeShapeUsingDimsAndIdx({bS, iC, oH, oW, 0, indIOioC, indIiH, indIiH + 1});
  std::vector<LongType> expectedGradIShape =
      ShapeUtils::composeShapeUsingDimsAndIdx({bS, iC, iH, iW, 0, indIOioC, indIiH, indIiH + 1});
  REQUIRE_TRUE(
      gradO->isSameShape(expectedGradOShape), 0,
      "PNORMPOOL2D_BP op: wrong shape of output's gradients array (next epsilon), expected is %s, but got %s instead !",
      ShapeUtils::shapeAsString(expectedGradOShape).c_str(), ShapeUtils::shapeAsString(gradO).c_str());
  REQUIRE_TRUE(
      gradI->isSameShape(expectedGradIShape), 0,
      "PNORMPOOL2D_BP op: wrong shape of input's gradients array (epsilon), expected is %s, but got %s instead !",
      ShapeUtils::shapeAsString(expectedGradIShape).c_str(), ShapeUtils::shapeAsString(gradI).c_str());

  if (!isNCHW) {
    std::vector<sd::LongType> perm2 = {0, 3, 1, 2};
    input = input->permute(perm2, false, false);  // [bS, iH, iW, iC] -> [bS, iC, iH, iW]
    gradI = gradI->permute(perm2, false, false);  // [bS, iH, iW, iC] -> [bS, iC, iH, iW]
    gradO = gradO->permute(perm2, false, false);  // [bS, oH, oW, iC] -> [bS, iC, oH, oW]
  }

  // The forward pass pools over SAME padding resolved against the output extent (pnormpool2d above); the gradient
  // must scatter through the same windows, exactly as maxpool2d_bp/avgpool2d_bp do. Nonzero is SAME (bool iArg).
  if (isSameMode) ConvolutionUtils::calcPadding2D(pH, pW, oH, oW, iH, iW, kH, kW, sH, sW, dH, dW);

  ConvolutionUtils::pooling2dBP(block, *input, *gradO, *gradI, kH, kW, sH, sW, pH, pW, dH, dW, 2, pnorm, eps);

  if (!isNCHW) {
    delete input;
    delete gradI;
    delete gradO;
  }

  return Status::OK;
}

DECLARE_SHAPE_FN(pnormpool2d_bp) {
  REQUIRE_TRUE(inputShape->at(0)[0] == 4, 0, "PNORMPOOL2D_BP op: input array must be 4D, but got %i instead!",
               inputShape->at(0)[0]);
  REQUIRE_TRUE(inputShape->at(1)[0] == 4, 0,
               "PNORMPOOL2D_BP op: output's gradient array (next epsilon) must be 4D, but got %i instead!",
               inputShape->at(1)[0]);

  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
      DataTypeUtils::pickFloatingType(ArrayOptions::dataType(inputShape->at(1))), inputShape->at(0)));
}

}  // namespace ops
}  // namespace sd

#endif
