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
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_depthwise_conv2d)

#include <graph/kernelspec/ConvolutionWeightAxes.h>
#include <graph/kernelspec/QuantizedConvolutionContract.h>
#include <ops/declarable/headers/convo.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/convolution_output_type.h>
#include <ops/declarable/helpers/convolutions_quantized.h>
#include <ops/declarable/helpers/matmul.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>
#include <system/op_boilerplate.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(depthwise_conv2d, 2, 1, false, 0, 9) {
  auto input = INPUT_VARIABLE(0);                               // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  auto weights = INPUT_VARIABLE(1);                             // [kH, kW, iC, mC], [mC, iC, kH, kW], [mC, kH, kW, iC]
  auto bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;  // [oC] = iC*mC

  auto output = OUTPUT_NULLIFIED(0);  // [bS, oH, oW, iC*mC] (NHWC) or [bS, iC*mC, oH, oW] (NCHW)

  REQUIRE_TRUE(input->rankOf() == 4, 0,
               "CUSTOM DEPTHWISECONV2D OP: rank of input array must be equal to 4, but got %i instead !",
               input->rankOf());
  REQUIRE_TRUE(weights->rankOf() == 4, 0,
               "CUSTOM DEPTHWISECONV2D OP: rank of weights array must be equal to 4, but got %i instead !",
               weights->rankOf());

  LongType kH = INT_ARG(0);  // filter(kernel) height; non-positive is resolved from the weights below
  LongType kW = INT_ARG(1);  // filter(kernel) width; non-positive is resolved from the weights below
  LongType sH = INT_ARG(2);                                                          // strides height
  LongType sW = INT_ARG(3);                                                          // strides width
  LongType pH = INT_ARG(4);                                                          // paddings height
  LongType pW = INT_ARG(5);                                                          // paddings width
  LongType dH = INT_ARG(6);                                                          // dilations height
  LongType dW = INT_ARG(7);                                                          // dilations width
  int isSameMode = INT_ARG(8);                                                  // 0-VALID, 1-SAME
  int isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : 1;             // INT_ARG(9): 0-NCHW,  1-NHWC
  int wFormat = block.getIArguments()->size() > 10
                    ? INT_ARG(10)
                    : 0;  // 0 - [kH, kW, iC, mC], 1 - [mC, iC, kH, kW], 2 - [mC, kH, kW, iC]
  // Non-positive kernel iArg -> the weights' kernel axis in wFormat order (kernelspec::convolutionWeightKernelAxis,
  // shared with every conv op and the central contract).
  if (kH <= 0) kH = weights->sizeAt(kernelspec::convolutionWeightKernelAxis(wFormat, 0));
  if (kW <= 0) kW = weights->sizeAt(kernelspec::convolutionWeightKernelAxis(wFormat, 1));

  LongType bS, iC, iH, iW, mC, oC, oH, oW;  // batch size, input channels, input height/width, channels multiplier(oC =
                                       // iC*mC), output channels, output height/width
  LongType indIOioC, indIiH, indWmC, indWiC, indWkH, indOoH;  // corresponding indexes
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, wFormat, *input, *output, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                             indIiH, indWiC, indWmC, indWkH, indOoH);
  mC = weights->sizeAt(indWmC);  // channels multiplier

  std::vector<sd::LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, iC, mC);
  REQUIRE_TRUE(weights->isSameShape(expectedWeightsShape), 0,
               "CUSTOM DEPTHWISECONV2D OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(), ShapeUtils::shapeAsString(weights).c_str());
  REQUIRE_TRUE(
      output->sizeAt(indIOioC) == iC * mC, 0,
      "CUSTOM DEPTHWISECONV2D OP: the output_channels must be equal to input_channels * channels_multiplier = %i !",
      iC * mC);
  if (bias)
    REQUIRE_TRUE(bias->rankOf() <= 2 && oC == bias->lengthOf(), 0,
                 "CUSTOM DEPTHWISECONV2D OP: wrong shape of array with biases, expected rank, length: <=2, %i, but got "
                 "%i, %i instead !",
                 oC, bias->rankOf(), bias->lengthOf());

  // UINT8/INT8 data x INT8 weights: the quantized contract (int32 accumulation, FLOAT32 output) oneDNN's int8
  // depthwise primitive implements; the floating im2col + GEMM path below has no integer kernel.
  if (helpers::isQuantizedConvolutionInput(input->dataType(), weights->dataType())) {
    const helpers::QuantizedConvGeometry geometry = helpers::groupedConv2dQuantizedGeometry(
        "depthwise_conv2d", helpers::QuantizedConvKind::DEPTHWISE, input, weights, bias, nullptr, output, kH, kW, sH,
        sW, pH, pW, dH, dW, isSameMode, isNCHW, wFormat);
    helpers::groupedConv2dQuantized(block.launchContext(), input, weights, bias, output, geometry);
    return sd::Status::OK;
  }

  ConvolutionUtils::depthwiseConv2d(block, input, weights, bias, output, kH, kW, sH, sW, pH, pW, dH, dW, isSameMode,
                                    isNCHW, wFormat);

  return sd::Status::OK;
}

DECLARE_TYPES(depthwise_conv2d) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
  // The output has helpers::matmulOutputType(input, weights) (the shape function), conv2d's rule: floating, or one
  // integer type for an integer pair. ConvolutionUtils::depthwiseConv2d dispatches SD_COMMON_TYPES through im2col,
  // MmulHelper::tensorDot and addBias, each with its integer instantiations, as conv2d's integer path does.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS});
}
DECLARE_SHAPE_FN(depthwise_conv2d) {
  auto inputShapeInfo = inputShape->at(0);    // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  auto weightsShapeInfo = inputShape->at(1);  // [kH, kW, iC, mC], [mC, iC, kH, kW], [mC, kH, kW, iC]
  auto biasShapeInfo = block.width() > 2 ? inputShape->at(2) : nullptr;  // [oC] = iC*mC

  const int rank = 4;
  REQUIRE_TRUE(shape::rank(inputShapeInfo) == rank, 0,
               "CUSTOM DEPTHWISECONV2D OP: rank of input array must be equal to %i, but got %i instead !", rank,
               inputShapeInfo[0]);
  REQUIRE_TRUE(shape::rank(weightsShapeInfo) == rank, 0,
               "CUSTOM DEPTHWISECONV2D OP: rank of weights array must be equal to %i, but got %i instead !", rank,
               weightsShapeInfo[0]);

  LongType sH = INT_ARG(2);                                                                          // strides height
  LongType sW = INT_ARG(3);                                                                          // strides width
  LongType pH = INT_ARG(4);                                                                          // paddings height
  LongType pW = INT_ARG(5);                                                                          // paddings width
  LongType dH = INT_ARG(6);                                                                          // dilations height
  LongType dW = INT_ARG(7);                                                                          // dilations width
  int isSameMode = INT_ARG(8);                                                                  // 0-VALID, 1-SAME
  int isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : 1;  // INT_ARG(9): 1-NHWC, 0-NCHW
  int wFormat = block.getIArguments()->size() > 10
                    ? INT_ARG(10)
                    : 0;  // 0 - [kH, kW, iC, mC], 1 - [mC, iC, kH, kW], 2 - [mC, kH, kW, iC]
  // Same kernel resolution as the op body: non-positive iArg -> the weights' kernel axis in wFormat order.
  LongType kH = INT_ARG(0) > 0 ? INT_ARG(0)
                               : shape::sizeAt(weightsShapeInfo, static_cast<sd::LongType>(
                                                                     kernelspec::convolutionWeightKernelAxis(wFormat, 0)));
  LongType kW = INT_ARG(1) > 0 ? INT_ARG(1)
                               : shape::sizeAt(weightsShapeInfo, static_cast<sd::LongType>(
                                                                     kernelspec::convolutionWeightKernelAxis(wFormat, 1)));

  int indIOioC, indIiH, indWmC(0 == wFormat ? 3 : 0);
  if (!isNCHW) {
    indIOioC = 3;
    indIiH = 1;
  } else {
    indIOioC = 1;
    indIiH = 2;
  }

  const LongType bS = shape::sizeAt(inputShapeInfo, static_cast<sd::LongType>(0));           // batch size
  const LongType iH = shape::sizeAt(inputShapeInfo, static_cast<sd::LongType>(indIiH));      // input height
  const LongType iW = shape::sizeAt(inputShapeInfo, static_cast<sd::LongType>(indIiH + 1));  // input width
  const LongType iC = shape::sizeAt(inputShapeInfo, static_cast<sd::LongType>(indIOioC));    // input channels
  const LongType mC = shape::sizeAt(weightsShapeInfo, static_cast<sd::LongType>(indWmC));    // channels multiplier(oC = iC*mC)
  const LongType oC = iC * mC;                                    // output channels

  std::vector<sd::LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, iC, mC);
  REQUIRE_TRUE(shape::shapeEquals(4, expectedWeightsShape.data(), shape::rank(weightsShapeInfo),
                                  shape::shapeOf(weightsShapeInfo)),
               0, "DEPTHWISECONV2D OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(),
               ShapeUtils::shapeAsString(weightsShapeInfo).c_str());
  if (biasShapeInfo)
    REQUIRE_TRUE(shape::rank(biasShapeInfo) <= 2 && oC == shape::length(biasShapeInfo), 0,
                 "DEPTHWISECONV2D OP: wrong shape of array with biases, expected rank, length: <=2, %i, but got %i, %i "
                 "instead !",
                 oC, shape::rank(biasShapeInfo), shape::length(biasShapeInfo));

  LongType oH, oW;  // output height, width
  ConvolutionUtils::calcOutSizePool2D(oH, oW, kH, kW, sH, sW, pH, pW, dH, dW, iH, iW, isSameMode);

  sd::LongType* outputShapeInfo = nullptr;
  ALLOCATE(outputShapeInfo, block.getWorkspace(), shape::shapeInfoLength(inputShapeInfo), sd::LongType);

  outputShapeInfo[0] = rank;
  outputShapeInfo[1] = bS;

  if (isNCHW) {
    outputShapeInfo[2] = oC;
    outputShapeInfo[3] = oH;
    outputShapeInfo[4] = oW;
  } else {
    outputShapeInfo[2] = oH;
    outputShapeInfo[3] = oW;
    outputShapeInfo[4] = oC;
  }

  // A quantized (UINT8/INT8 x INT8) call dequantizes its int32 accumulator into FLOAT32. Every other
  // call keeps helpers::matmulOutputType(input, weights) (helpers/matmul.h) -- the same authority
  // MmulHelper uses for its own output allocation -- rather than hardcoding the weights' type, so a
  // FLOAT input paired with HALF/BFLOAT16 weights is widened, not narrowed.
  // A floating product is the output type; a non-floating one joins the bias (convolution_output_type.h). A bias wider
  // than a floating output is added at its own precision and rounded into it once (convolution_compute_target.h).
  ShapeUtils::updateStridesAndType(outputShapeInfo, helpers::convolutionOutputType(*inputShape, true),
                                   shape::order(inputShapeInfo));

  auto outputShapeInfoConstant = CONSTANT(outputShapeInfo);
  RELEASE(outputShapeInfo, block.getWorkspace());
  return SHAPELIST(outputShapeInfoConstant);
}

DECLARE_TYPES(depthwise_conv2d_bp) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | (OP_TRAIT_BACKWARD));
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(depthwise_conv2d_bp, 3, 2, false, 0, 9) {
  auto input = INPUT_VARIABLE(0);                               // [bS, iH, iW, iC] (NDHWC) or [bS, iC, iH, iW] (NCDHW)
  auto weights = INPUT_VARIABLE(1);                             // [kH, kW, iC, mC], [mC, iC, kH, kW], [mC, kH, kW, iC]
  auto bias = block.width() > 3 ? INPUT_VARIABLE(2) : nullptr;  // [oC] = [iC*mC]
  auto gradO = block.width() > 3
                   ? INPUT_VARIABLE(3)
                   : INPUT_VARIABLE(2);  // [bS, oH, oW, oC] (NDHWC) or [bS, oC, oH, oW] (NCDHW), epsilon_next
  // Widen only (widened_gradient_operands.h): a floating gradO types every gradient and the call computes on its
  // operands as given, as before; an integer or bool gradO gives every gradient the operands' joined floating type,
  // and each non-floating operand is converted to it.
  helpers::WidenedGradientOperands operands(*this->getOpDescriptor(), {input, weights, bias, gradO}, !gradO->isR(),
                                            block.launchContext());
  input = operands[0];
  weights = operands[1];
  bias = operands[2];
  gradO = operands[3];

  auto gradI = OUTPUT_NULLIFIED(0);  // [bS, iH, iW, iC] (NDHWC) or [bS, iC, iH, iW] (NCDHW), epsilon
  auto gradW = OUTPUT_NULLIFIED(1);  // [kH, kW, iC, mC], [mC, iC, kH, kW], [mC, kH, kW, iC]
  auto gradB = block.width() > 3 ? OUTPUT_NULLIFIED(2) : nullptr;  // [oC]

  REQUIRE_TRUE(input->rankOf() == 4, 0,
               "CUSTOM DEPTHWISECONV2D_BP OP: rank of input array must be equal to 4, but got %i instead !",
               input->rankOf());
  REQUIRE_TRUE(weights->rankOf() == 4, 0,
               "CUSTOM DEPTHWISECONV2D_BP OP: rank of weights array must be equal to 4, but got %i instead !",
               weights->rankOf());
  REQUIRE_TRUE(gradO->rankOf() == 4, 0,
               "CUSTOM DEPTHWISECONV2D_BP OP: rank of output gradients (next epsilon) array must be equal to 4, but "
               "got %i instead !",
               gradO->rankOf());

  LongType kH = INT_ARG(0);  // filter(kernel) height; non-positive is resolved from the weights below
  LongType kW = INT_ARG(1);  // filter(kernel) width; non-positive is resolved from the weights below
  LongType sH = INT_ARG(2);                                                          // strides height
  LongType sW = INT_ARG(3);                                                          // strides width
  LongType pH = INT_ARG(4);                                                          // paddings height
  LongType pW = INT_ARG(5);                                                          // paddings width
  LongType dH = INT_ARG(6);                                                          // dilations height
  LongType dW = INT_ARG(7);                                                          // dilations width
  int isSameMode = INT_ARG(8);                                                  // 0-VALID, 1-SAME
  int isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : 1;             // INT_ARG(9): 1-NHWC, 0-NCHW
  int wFormat = block.getIArguments()->size() > 10
                    ? INT_ARG(10)
                    : 0;  // 0 - [kH, kW, iC, mC], 1 - [mC, iC, kH, kW], 2 - [mC, kH, kW, iC]
  // Non-positive kernel iArg -> the weights' kernel axis in wFormat order (kernelspec::convolutionWeightKernelAxis).
  if (kH <= 0) kH = weights->sizeAt(kernelspec::convolutionWeightKernelAxis(wFormat, 0));
  if (kW <= 0) kW = weights->sizeAt(kernelspec::convolutionWeightKernelAxis(wFormat, 1));

  LongType bS, iC, iH, iW, mC, oC, oH, oW;  // batch size, input channels, input height/width, channels multiplier(oC =
                                       // iC*mC), output channels, output height/width
  LongType indIOioC, indIiH, indWmC, indWiC, indWkH, indOoH;  // corresponding indexes
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, wFormat, *input, *gradO, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                             indIiH, indWiC, indWmC, indWkH, indOoH);
  mC = weights->sizeAt(indWmC);  // channels multiplier

  LongType trueoH, trueoW;  // correct output height, width
  ConvolutionUtils::calcOutSizePool2D(trueoH, trueoW, kH, kW, sH, sW, pH, pW, dH, dW, iH, iW, isSameMode);

  std::vector<sd::LongType> expectedGradOShape =
      ShapeUtils::composeShapeUsingDimsAndIdx({bS, oC, trueoH, trueoW, 0, indIOioC, indOoH, indOoH + 1});
  std::vector<sd::LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, iC, mC);
  REQUIRE_TRUE(gradO->isSameShape(expectedGradOShape), 0,
               "CUSTOM DEPTHWISECONV2D_BP OP: wrong shape of output gradients (next epsilon) array, expected is %s, "
               "but got %s instead !",
               ShapeUtils::shapeAsString(expectedGradOShape).c_str(), ShapeUtils::shapeAsString(gradO).c_str());
  REQUIRE_TRUE(weights->isSameShape(expectedWeightsShape), 0,
               "CUSTOM DEPTHWISECONV2D_BP OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(), ShapeUtils::shapeAsString(weights).c_str());
  if (bias)
    REQUIRE_TRUE(bias->rankOf() <= 2 && oC == bias->lengthOf(), 0,
                 "CUSTOM DEPTHWISECONV2D_BP OP: wrong shape of array with biases, expected rank, length: <=2, %i, but "
                 "got %i, %i instead !",
                 oC, bias->rankOf(), bias->lengthOf());

  ConvolutionUtils::depthwiseConv2dBP(block, input, weights, bias, gradO, gradI, gradW, gradB, kH, kW, sH, sW, pH, pW,
                                      dH, dW, isSameMode, isNCHW, wFormat);

  return sd::Status::OK;
}

//////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(depthwise_conv2d_bp) {
  auto inputShapeInfo = inputShape->at(0);
  auto weightsShapeInfo = inputShape->at(1);
  auto biasShapeInfo = block.width() > 3 ? inputShape->at(2) : nullptr;
  auto gradOShapeInfo = block.width() > 3 ? inputShape->at(3) : inputShape->at(2);
  // Widen only (widened_gradient_operands.h): every gradient has gradO's type, as before, when it is floating, and the
  // operands' joined floating type for an integer or bool gradO (the body then converts the non-floating operands).
  const DataType gradientType = helpers::widenedGradientType(
      ArrayOptions::dataType(gradOShapeInfo), joinedFloatingOutputType(*this->getOpDescriptor(), *inputShape));

  const LongType rank = 4;
  REQUIRE_TRUE(shape::rank(inputShapeInfo) == rank, 0,
               "CUSTOM DEPTHWISECONV2D_BP OP: rank of input array must be equal to %i, but got %i instead !", rank,
               shape::rank(inputShapeInfo));
  REQUIRE_TRUE(shape::rank(weightsShapeInfo) == rank, 0,
               "CUSTOM DEPTHWISECONV2D_BP OP: rank of weights array must be equal to %i, but got %i instead !", rank,
               shape::rank(weightsShapeInfo));
  REQUIRE_TRUE(shape::rank(gradOShapeInfo) == rank, 0,
               "CUSTOM DEPTHWISECONV2D_BP OP: rank of output gradients (next epsilon) array must be equal to %i, but "
               "got %i instead !",
               rank, shape::rank(gradOShapeInfo));

  LongType sH = INT_ARG(2);                                                                          // strides height
  LongType sW = INT_ARG(3);                                                                          // strides width
  LongType pH = INT_ARG(4);                                                                          // paddings height
  LongType pW = INT_ARG(5);                                                                          // paddings width
  LongType dH = INT_ARG(6);                                                                          // dilations height
  LongType dW = INT_ARG(7);                                                                          // dilations width
  int isSameMode = INT_ARG(8);                                                                  // 0-VALID, 1-SAME
  int isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : 1;  // INT_ARG(9): 1-NHWC, 0-NCHW
  int wFormat = block.getIArguments()->size() > 10
                    ? INT_ARG(10)
                    : 0;  // 0 - [kH, kW, iC, mC], 1 - [mC, iC, kH, kW], 2 - [mC, kH, kW, iC]
  // Same kernel resolution as the op body: non-positive iArg -> the weights' kernel axis in wFormat order.
  LongType kH = INT_ARG(0) > 0 ? INT_ARG(0)
                               : shape::sizeAt(weightsShapeInfo, static_cast<sd::LongType>(
                                                                     kernelspec::convolutionWeightKernelAxis(wFormat, 0)));
  LongType kW = INT_ARG(1) > 0 ? INT_ARG(1)
                               : shape::sizeAt(weightsShapeInfo, static_cast<sd::LongType>(
                                                                     kernelspec::convolutionWeightKernelAxis(wFormat, 1)));

  int indIOioC, indIiH, indWmC(0 == wFormat ? 3 : 0);
  if (!isNCHW) {
    indIOioC = 3;
    indIiH = 1;
  } else {
    indIOioC = 1;
    indIiH = 2;
  }

  const LongType bS = shape::sizeAt(inputShapeInfo, static_cast<sd::LongType>(0));           // batch size
  const LongType iH = shape::sizeAt(inputShapeInfo, static_cast<sd::LongType>(indIiH));      // input height
  const LongType iW = shape::sizeAt(inputShapeInfo, static_cast<sd::LongType>(indIiH + 1));  // input width
  const LongType iC = shape::sizeAt(inputShapeInfo, static_cast<sd::LongType>(indIOioC));    // input channels
  const LongType mC = shape::sizeAt(weightsShapeInfo, static_cast<sd::LongType>(indWmC));    // channels multiplier(oC = iC*mC)
  const LongType oC = iC * mC;                                    // output channels

  LongType trueoH, trueoW;  // correct output height, width
  ConvolutionUtils::calcOutSizePool2D(trueoH, trueoW, kH, kW, sH, sW, pH, pW, dH, dW, iH, iW, isSameMode);

  std::vector<sd::LongType> expectedGradOShape =
      ShapeUtils::composeShapeUsingDimsAndIdx({bS, oC, trueoH, trueoW, 0, indIOioC, indIiH, indIiH + 1});
  std::vector<sd::LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, iC, mC);
  REQUIRE_TRUE(
      shape::shapeEquals(4, expectedGradOShape.data(), shape::rank(gradOShapeInfo), shape::shapeOf(gradOShapeInfo)), 0,
      "CUSTOM DEPTHWISECONV2D_BP OP: wrong shape of output gradients (next epsilon) array, expected is %s, but got %s "
      "instead !",
      ShapeUtils::shapeAsString(expectedGradOShape).c_str(), ShapeUtils::shapeAsString(gradOShapeInfo).c_str());
  REQUIRE_TRUE(shape::shapeEquals(4, expectedWeightsShape.data(), shape::rank(weightsShapeInfo),
                                  shape::shapeOf(weightsShapeInfo)),
               0, "CUSTOM DEPTHWISECONV2D_BP OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(),
               ShapeUtils::shapeAsString(weightsShapeInfo).c_str());
  if (biasShapeInfo)
    REQUIRE_TRUE(shape::rank(biasShapeInfo) <= 2 && oC == shape::length(biasShapeInfo), 0,
                 "CUSTOM DEPTHWISECONV2D_BP OP: wrong shape of array with biases, expected rank, length: <=2, %i, but "
                 "got %i, %i instead !",
                 oC, shape::rank(biasShapeInfo), shape::length(biasShapeInfo));

  auto gradIshapeInfo =
      ShapeBuilders::copyShapeInfoAndType(inputShapeInfo, gradientType, false, block.getWorkspace());
  auto gradWshapeInfo =
      ShapeBuilders::copyShapeInfoAndType(weightsShapeInfo, gradientType, false, block.getWorkspace());

  auto gradIResult = CONSTANT(gradIshapeInfo);
  auto gradWResult = CONSTANT(gradWshapeInfo);
  delete[] gradIshapeInfo;
  delete[] gradWshapeInfo;

  if (biasShapeInfo) {
    sd::LongType* gradBshapeInfo =
        ShapeBuilders::copyShapeInfoAndType(biasShapeInfo, gradientType, false, block.getWorkspace());
    auto gradBResult = CONSTANT(gradBshapeInfo);
    delete[] gradBshapeInfo;
    return SHAPELIST(gradIResult, gradWResult, gradBResult);
  }

  return SHAPELIST(gradIResult, gradWResult);
}

}  // namespace ops
}  // namespace sd
#endif
