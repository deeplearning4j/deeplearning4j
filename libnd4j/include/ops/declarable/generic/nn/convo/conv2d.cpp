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
// @author Yurii Shyrma, created on 06.03.2018
//

#ifndef LIBND4J_CONVO_OPS_H
#define LIBND4J_CONVO_OPS_H

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_conv2d)

#include <ops/declarable/headers/convo.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/convolution_output_type.h>
#include <ops/declarable/helpers/convolutions_quantized.h>
#include <graph/kernelspec/QuantizedConvolutionContract.h>
#include <ops/declarable/helpers/matmul.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>
#include <system/op_boilerplate.h>

#include <memory>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(conv2d, 2, 1, false, 0, 9) {
  auto input = INPUT_VARIABLE(0);                               // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  auto weights = INPUT_VARIABLE(1);                             // [kH, kW, iC, oC], [oC, iC, kH, kW], [oC, kH, kW, iC]
  auto bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;  // [oC]

  auto output = OUTPUT_NULLIFIED(0);  // [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCHW)

  LongType sH = INT_ARG(2);                                               // strides height
  LongType sW = INT_ARG(3);                                               // strides width
  LongType pH = INT_ARG(4);                                               // paddings height
  LongType pW = INT_ARG(5);                                               // paddings width
  LongType dH = INT_ARG(6);                                               // dilations height
  LongType dW = INT_ARG(7);                                               // dilations width
  int isSameMode = INT_ARG(8);                                       // 0-VALID, 1-SAME
  int isNCHW = block.getIArguments()->size() > 9 ? INT_ARG(9) : 0;  // INT_ARG(9): 0-NCHW,  1-NHWC
  int wFormat = block.getIArguments()->size() > 10
                ? INT_ARG(10)
                : 0;  // 0 - [kH, kW, iC, oC], 1 - [oC, iC, kH, kW], 2 - [oC, kH, kW, iC]

  //normally nchw is 0 and 1 being passed in, we're using it as a boolean here
  //so we want it to be whether nchw is 0 or not.
  isNCHW = isNCHW == 0;
  LongType kH = INT_ARG(0) > 0 ? INT_ARG(0) : ConvolutionUtils::sizeOfKh(weights->shapeInfo(), wFormat);  // filter(kernel) height
  LongType kW = INT_ARG(1) > 0 ? INT_ARG(1) : ConvolutionUtils::sizeOfKw(weights->shapeInfo(), wFormat);  // filter(kernel) width

  // UINT8/INT8 data x INT8 weights into a floating output: the integer-accumulation contract (int32 accumulator,
  // FLOAT32 output) oneDNN's int8 convolution implements -- the shared grouped routine depthwise_conv2d runs too, at
  // groups == 1. The same pair into an integer output is the one-integer-type product below: im2col +
  // MmulHelper::matmul in that type, accumulated in AggregateType<T>'s wrapping twin and narrowed once
  // (MmulHelper.cpp usualGemm), exactly as pointwise_conv2d runs it.
  if (helpers::isQuantizedConvolutionInput(input->dataType(), weights->dataType()) &&
      DataTypeUtils::isR(output->dataType())) {
    const helpers::QuantizedConvGeometry geometry = helpers::groupedConv2dQuantizedGeometry(
        "conv2d", helpers::QuantizedConvKind::CONV2D, input, weights, bias, nullptr, output, kH, kW, sH, sW, pH, pW,
        dH, dW, isSameMode, isNCHW, wFormat);
    helpers::groupedConv2dQuantized(block.launchContext(), input, weights, bias, output, geometry);
    return Status::OK;
  }

  ConvolutionUtils::conv2d(block, input, weights, bias, output, kH, kW, sH, sW, pH, pW, dH, dW, isSameMode, isNCHW,
                           wFormat);

  return Status::OK;
}

DECLARE_SHAPE_FN(conv2d) {
  auto inputShapeInfo = inputShape->at(0);    // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  auto weightsShapeInfo = inputShape->at(1);  // [kH, kW, iC, oC], [oC, iC, kH, kW], [oC, kH, kW, iC]
  auto biasShapeInfo = block.width() > 2 ? inputShape->at(2) : nullptr;  // [oC]

  // output [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCHW)

  LongType sH = INT_ARG(2);                                               // strides height
  LongType sW = INT_ARG(3);                                               // strides width
  LongType pH = INT_ARG(4);                                               // paddings height
  LongType pW = INT_ARG(5);                                               // paddings width
  LongType dH = INT_ARG(6);                                               // dilations height
  LongType dW = INT_ARG(7);                                               // dilations width
  int paddingMode = INT_ARG(8);                                       // 0-VALID, 1-SAME
  int isNCHW = block.getIArguments()->size() > 9 ? INT_ARG(9) : 0;  // INT_ARG(9): 0-NCHW, 1-NHWC
  LongType wFormat = block.getIArguments()->size() > 10
                     ? INT_ARG(10)
                     : 0;  // 0 - [kH, kW, iC, oC], 1 - [oC, iC, kH, kW], 2 - [oC, kH, kW, iC]
  //normally nchw is 0 and 1 being passed in, we're using it as a boolean here
  //so we want it to be whether nchw is 0 or not.
  isNCHW = isNCHW == 0;

  LongType kH = INT_ARG(0) > 0 ? INT_ARG(0) : static_cast<LongType>(ConvolutionUtils::sizeOfKh(weightsShapeInfo,wFormat));  // filter(kernel) height
  LongType kW = INT_ARG(1) > 0 ? INT_ARG(1) : static_cast<LongType>(ConvolutionUtils::sizeOfKw(weightsShapeInfo,wFormat));  // filter(kernel) width
  const int rank = 4;  // 4

  REQUIRE_TRUE(inputShapeInfo[0] == rank, 0,
               "CUSTOM CONV2D OP: rank of input array must be equal to %i, but got %i instead !", rank,
               inputShapeInfo[0]);
  REQUIRE_TRUE(weightsShapeInfo[0] == rank, 0,
               "CUSTOM CONV2D OP: rank of weights array must be equal to %i, but got %i instead !", rank,
               weightsShapeInfo[0]);



  LongType bS = shape::sizeAt(inputShapeInfo, 0);             // batch size
  LongType   iC = ConvolutionUtils::inChannels(weightsShapeInfo, wFormat);
  LongType   iH = ConvolutionUtils::inputHeight(inputShapeInfo, isNCHW);
  LongType    iW = ConvolutionUtils::inputWidth(inputShapeInfo, isNCHW);
  LongType    oC = ConvolutionUtils::outChannels(weightsShapeInfo, wFormat);
  std::vector<LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, iC, oC);
  if(!ShapeUtils::areShapesEqual(weightsShapeInfo, expectedWeightsShape)) {
    std::string errorMessage;
    errorMessage += "CUSTOM CONV2D OP: wrong shape of weights array, expected is ";
    errorMessage += ShapeUtils::shapeAsString(expectedWeightsShape);
    errorMessage += ", but got ";
    errorMessage += ShapeUtils::shapeAsString(weightsShapeInfo);
    errorMessage += " instead !";
    THROW_EXCEPTION(errorMessage.c_str());
  }


  if (biasShapeInfo) {
    if(biasShapeInfo[0] > 2 || oC != shape::length(biasShapeInfo)) {
      std::string errorMessage;
      errorMessage += "CUSTOM CONV2D OP: wrong shape of array with biases, expected rank, length: <=2, ";
      errorMessage += std::to_string(oC);
      errorMessage += ", but got ";
      errorMessage += std::to_string(biasShapeInfo[0]);
      errorMessage += ", ";
      errorMessage += std::to_string(shape::length(biasShapeInfo));
      errorMessage += " instead !";
      THROW_EXCEPTION(errorMessage.c_str());
    }

  }

  LongType* outputShapeInfo = new LongType[shape::shapeInfoLength(rank) + SD_SHAPE_ALLOC_PADDING];
  memset(outputShapeInfo, 0, shape::shapeInfoLength(rank) * sizeof(LongType));

  LongType oH = ConvolutionUtils::calcOutDimConv(iH, kH, sH, pH, dH, paddingMode);
  LongType oW = ConvolutionUtils::calcOutDimConv(iW, kW, sW, pW, dW, paddingMode);

  // Dense in the input's order, like conv3d and depthwise_conv2d: the helpers
  // assign their result into whatever layout the output has.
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
  // The quantized pair (UINT8/INT8 data x INT8 weights) writes FLOAT32. Every other pair goes through
  // the im2col+GEMM path below, whose MmulHelper::matmul call allocates its own output in
  // helpers::matmulOutputType(input, weights) whenever it is not caller-supplied (helpers/matmul.h) --
  // the float type on an int/float pair, the wider of the two on a float/float pair. Using that same
  // authority here (instead of hardcoding the weights' type) widens, rather than narrows, a FLOAT input
  // paired with HALF/BFLOAT16 weights.
  // A floating product is the output type; a non-floating one joins the bias (convolution_output_type.h). A bias wider
  // than a floating output is added at its own precision and rounded into it once (convolution_compute_target.h).
  ShapeUtils::updateStridesAndType(outputShapeInfo, helpers::convolutionOutputType(*inputShape, true),
                                   shape::order(inputShapeInfo));

  auto ret = ConstantShapeHelper::getInstance().createFromExisting(outputShapeInfo);
  delete[] outputShapeInfo;
  return SHAPELIST(ret);
}


DECLARE_TYPES(conv2d) {
  // An FP8 data input (input 0 admits ANY; weights, bias and outputs admit no FP8) converts exactly to FLOAT32 and runs
  // the FLOAT32-input path: ConvolutionUtils::conv2d selects over SD_COMMON_TYPES, which has no FP8.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
  // Weights, bias and output: floating; or the quantized pair (UINT8/INT8 data x INT8 weights, FLOAT32 output); or one
  // integer type throughout, which ConvolutionUtils::conv2d (SD_COMMON_TYPES) contracts in that type through
  // MmulHelper's usualGemm<T, T, T> and addBias (SD_NUMERIC_TYPES) biases in it.
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS})
      ->setAllowedInputTypes(2, {ALL_FLOATS, ALL_INTS})
      ->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS})
      ->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_TYPES(conv2d_bp) {
  // conv2d's rule: an FP8 operand converts exactly to FLOAT32 (conv2dBP_ selects over SD_COMMON_TYPES).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(conv2d_bp, 3, 2, false, 0, 9) {
  auto input = INPUT_VARIABLE(0);                               // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  auto weights = INPUT_VARIABLE(1);                             // [kH, kW, iC, oC], [oC, iC, kH, kW], [oC, kH, kW, iC]
  auto bias = block.width() > 3 ? INPUT_VARIABLE(2) : nullptr;  // [oC]
  auto gradO = block.width() > 3
               ? INPUT_VARIABLE(3)
               : INPUT_VARIABLE(2);  // [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCHW), epsilon_next
  // Widen only (widened_gradient_operands.h): a floating gradO types every gradient and the call computes on its
  // operands as given, as before; an integer or bool gradO gives every gradient the operands' joined floating type,
  // and each non-floating operand is converted to it.
  helpers::WidenedGradientOperands operands(*this->getOpDescriptor(), {input, weights, bias, gradO}, !gradO->isR(),
                                            block.launchContext());
  input = operands[0];
  weights = operands[1];
  bias = operands[2];
  gradO = operands[3];

  auto gradI = OUTPUT_VARIABLE(0);  // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW), epsilon
  auto gradW = OUTPUT_VARIABLE(1);  // [kH, kW, iC, oC], [oC, iC, kH, kW], [oC, kH, kW, iC]
  auto gradB = block.width() > 3 ? OUTPUT_VARIABLE(2) : nullptr;  // [oC]

  LongType sH = INT_ARG(2);                                               // strides height
  LongType sW = INT_ARG(3);                                               // strides width
  LongType pH = INT_ARG(4);                                               // paddings height
  LongType pW = INT_ARG(5);                                               // paddings width
  LongType dH = INT_ARG(6);                                               // dilations height
  LongType dW = INT_ARG(7);                                               // dilations width
  int isSameMode = INT_ARG(8);                                       // 0-VALID, 1-SAME
  int isNCHW = block.getIArguments()->size() > 9 ? INT_ARG(9) : 0;  // INT_ARG(9): 0-NCHW, 1-NHWC
  int wFormat = block.getIArguments()->size() > 10
                ? INT_ARG(10)
                : 0;  // 0 - [kH, kW, iC, oC], 1 - [oC, iC, kH, kW], 2 - [oC, kH, kW, iC]

  isNCHW = isNCHW == 0;
  LongType kH = INT_ARG(0) > 0 ? INT_ARG(0) : ConvolutionUtils::sizeOfKh(weights->shapeInfo(), wFormat);  // filter(kernel) height
  LongType kW = INT_ARG(1) > 0 ? INT_ARG(1) : ConvolutionUtils::sizeOfKw(weights->shapeInfo(), wFormat);  // filter(kernel) width
  REQUIRE_TRUE(input->rankOf() == 4, 0,
               "CUSTOM CONV2D_BP OP: rank of input array must be equal to 4, but got %i instead !", input->rankOf());
  REQUIRE_TRUE(weights->rankOf() == 4, 0,
               "CUSTOM CONV2D_BP OP: rank of weights array must be equal to 4, but got %i instead !",
               weights->rankOf());
  REQUIRE_TRUE(
      gradO->rankOf() == 4, 0,
      "CUSTOM CONV2D_BP OP: rank of output's gradients (next epsilon) array must be equal to 4, but got %i instead !",
      gradO->rankOf());
  int paddingMode = INT_ARG(8);                                       // 0-VALID, 1-SAME


  ConvolutionUtils::conv2dBP(block, input, weights, bias, gradO, gradI, gradW, gradB, kH, kW, sH, sW, pH, pW, dH, dW,
                             isSameMode, isNCHW, wFormat);

  return Status::OK;
}

DECLARE_SHAPE_FN(conv2d_bp) {
  auto inputShapeInfo = inputShape->at(0);    // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  auto weightsShapeInfo = inputShape->at(1);  // [kH, kW, iC, oC], [oC, iC, kH, kW], [oC, kH, kW, iC]
  auto biasShapeInfo = block.width() > 3 ? inputShape->at(2) : nullptr;  // [oC]
  auto gradOShapeInfo = block.width() > 3
                        ? inputShape->at(3)
                        : inputShape->at(2);  // [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCHW), epsilon_next
  // Widen only (widened_gradient_operands.h): every gradient has gradO's type, as before, when it is floating, and the
  // operands' joined floating type for an integer or bool gradO (the body then converts the non-floating operands).
  const DataType gradientType = helpers::widenedGradientType(
      ArrayOptions::dataType(gradOShapeInfo), joinedFloatingOutputType(*this->getOpDescriptor(), *inputShape));

  LongType sH = INT_ARG(2);                                               // strides height
  LongType sW = INT_ARG(3);                                               // strides width
  LongType pH = INT_ARG(4);                                               // paddings height
  LongType pW = INT_ARG(5);                                               // paddings width
  LongType dH = INT_ARG(6);                                               // dilations height
  LongType dW = INT_ARG(7);                                               // dilations width
  int paddingMode = INT_ARG(8);                                       // 0-VALID, 1-SAME
  int isNCHW = block.getIArguments()->size() > 9 ? INT_ARG(9) : 0;  // INT_ARG(9): 0-NCHW, 1-NHWC
  LongType wFormat = block.getIArguments()->size() > 10
                     ? INT_ARG(10)
                     : 0;  // 0 - [kH, kW, iC, oC], 1 - [oC, iC, kH, kW], 2 - [oC, kH, kW, iC]
  //normally nchw is 0 and 1 being passed in, we're using it as a boolean here
  //so we want it to be whether nchw is 0 or not.
  isNCHW = isNCHW == 0;
  // output [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCHW)
  LongType kH = INT_ARG(0) > 0 ? INT_ARG(0) : static_cast<LongType>(ConvolutionUtils::sizeOfKh(weightsShapeInfo,wFormat));  // filter(kernel) height
  LongType kW = INT_ARG(1) > 0 ? INT_ARG(1) : static_cast<LongType>(ConvolutionUtils::sizeOfKw(weightsShapeInfo,wFormat));  // filter(kernel) width

  const LongType rank = 4;

  LongType bS = shape::sizeAt(inputShapeInfo, 0);             // batch size
  LongType   iC = ConvolutionUtils::inChannels(weightsShapeInfo, wFormat);
  LongType   iH = ConvolutionUtils::inputHeight(inputShapeInfo, isNCHW);
  LongType    iW = ConvolutionUtils::inputWidth(inputShapeInfo, isNCHW);
  LongType    oC = ConvolutionUtils::outChannels(weightsShapeInfo, wFormat);
  std::vector<LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, iC, oC);
  if(!ShapeUtils::areShapesEqual(weightsShapeInfo, expectedWeightsShape)) {
    std::string errorMessage;
    errorMessage += "CUSTOM CONV2D OP: wrong shape of weights array, expected is ";
    errorMessage += ShapeUtils::shapeAsString(expectedWeightsShape);
    errorMessage += ", but got ";
    errorMessage += ShapeUtils::shapeAsString(weightsShapeInfo);
    errorMessage += " instead !";
    THROW_EXCEPTION(errorMessage.c_str());
  }


  if (biasShapeInfo) {
    if(biasShapeInfo[0] > 2 || oC != shape::length(biasShapeInfo)) {
      std::string errorMessage;
      errorMessage += "CUSTOM CONV2D OP: wrong shape of array with biases, expected rank, length: <=2, ";
      errorMessage += std::to_string(oC);
      errorMessage += ", but got ";
      errorMessage += std::to_string(biasShapeInfo[0]);
      errorMessage += ", ";
      errorMessage += std::to_string(shape::length(biasShapeInfo));
      errorMessage += " instead !";
      THROW_EXCEPTION(errorMessage.c_str());
    }

  }

  sd::LongType * strideCalcShapeGradI = new sd::LongType[shape::rank(inputShapeInfo) + SD_SHAPE_ALLOC_PADDING];
  strideCalcShapeGradI[0] = iC;
  strideCalcShapeGradI[1] = bS;
  strideCalcShapeGradI[2] = iH;
  strideCalcShapeGradI[3] = iW;

  sd::LongType *strides = new sd::LongType[4 + SD_SHAPE_ALLOC_PADDING];
  sd::LongType *permute = new sd::LongType[4 + SD_SHAPE_ALLOC_PADDING];
  permute[0] = 1;
  permute[1] = isNCHW ? 0 : 2;
  permute[2] = isNCHW ? 2 : 3;
  permute[3] = isNCHW ? 3 : 0;
  shape::calcStrides(strideCalcShapeGradI,shape::rank(inputShapeInfo),strides);
  shape::doPermuteSwap(4, strideCalcShapeGradI, permute);
  shape::doPermuteSwap(4, strides, permute);
  // gradI is weights x gradO: a gradient, in gradientType like gradW and gradB below. The data's own type does not
  // pass to its gradient: an integer or bool input has a floating gradient.
  auto shapeDesc = ShapeBuilders::createShapeInfo(gradientType,
                                                  'c',
                                                  4,
                                                  strideCalcShapeGradI,
                                                  block.getWorkspace(),
                                                  false);
  shape::setStride(shapeDesc,strides);
  auto gradIshapeInfo = ConstantShapeHelper::getInstance().createFromExisting(shapeDesc);
  delete[] shapeDesc;
  delete[] strides;
  delete[] strideCalcShapeGradI;
  delete[] permute;
  auto gradWshapeInfoRaw =
      ShapeBuilders::copyShapeInfoAndType(weightsShapeInfo, gradientType, false, block.getWorkspace());
  auto gradWshapeInfo = CONSTANT(gradWshapeInfoRaw);
  delete[] gradWshapeInfoRaw;
  if (biasShapeInfo) {
    auto gradBshapeInfoRaw =
        ShapeBuilders::copyShapeInfoAndType(biasShapeInfo, gradientType, false, block.getWorkspace());
    auto gradBshapeInfo = CONSTANT(gradBshapeInfoRaw);
    delete[] gradBshapeInfoRaw;
    return SHAPELIST(gradIshapeInfo, gradWshapeInfo, gradBshapeInfo);
  }

  return SHAPELIST(gradIshapeInfo, gradWshapeInfo);
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(conv2d_input_bp, 3, 1, false, 0, 9) {
  auto gradIShape = INPUT_VARIABLE(0);  // [4]
  auto weights = INPUT_VARIABLE(1);     // [kH, kW, iC, oC], [oC, iC, kH, kW], [oC, kH, kW, iC]
  auto gradO = INPUT_VARIABLE(2);       // [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCHW), epsilon_next
  // Widen only (widened_gradient_operands.h): a floating gradO types gradI and the call computes on its operands as
  // given, as before; for an integer or bool gradO, gradI has the joined floating type of the weights and gradO and each
  // non-floating one is converted to it. The shape vector is not a value.
  helpers::WidenedGradientOperands operands(*this->getOpDescriptor(), {weights, gradO}, !gradO->isR(),
                                            block.launchContext());
  weights = operands[0];
  gradO = operands[1];

  auto gradI = OUTPUT_NULLIFIED(0);  // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW), epsilon

  LongType kH = INT_ARG(0);                                               // filter(kernel) height
  LongType kW = INT_ARG(1);                                               // filter(kernel) width
  LongType sH = INT_ARG(2);                                               // strides height
  LongType sW = INT_ARG(3);                                               // strides width
  LongType pH = INT_ARG(4);                                               // paddings height
  LongType pW = INT_ARG(5);                                               // paddings width
  LongType dH = INT_ARG(6);                                               // dilations height
  LongType dW = INT_ARG(7);                                               // dilations width
  int isSameMode = INT_ARG(8);                                       // 0-VALID, 1-SAME
  int isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : 1;  // INT_ARG(9): 0-NCHW, 1-NHWC
  int wFormat = block.getIArguments()->size() > 10
                ? INT_ARG(10)
                : 0;  // 0 - [kH, kW, iC, oC], 1 - [oC, iC, kH, kW], 2 - [oC, kH, kW, iC]

  const int rank = gradO->rankOf();

  REQUIRE_TRUE(weights->rankOf() == rank, 0,
               "CUSTOM CONV2D_INPUT_BP OP: rank of weights array must be equal to 4, but got %i instead !",
               weights->rankOf());
  // A non-positive kernel iArg is read from the weights' own kernel axes in wFormat order, exactly as conv2d and
  // conv2d_bp resolve it (ConvolutionUtils::sizeOfKh/sizeOfKw) and as the central contract does.
  if (kH <= 0) kH = ConvolutionUtils::sizeOfKh(weights->shapeInfo(), wFormat);
  if (kW <= 0) kW = ConvolutionUtils::sizeOfKw(weights->shapeInfo(), wFormat);
  REQUIRE_TRUE(gradIShape->rankOf() == 1, 0,
               "CUSTOM CONV2D_INPUT_BP OP: rank of array with output shape must be equal to 1, but got %i instead !",
               gradIShape->rankOf());
  REQUIRE_TRUE(gradIShape->lengthOf() == rank, 0,
               "CUSTOM CONV2D_INPUT_BP OP: length of array with output shape must be equal to 4, but got %i instead !",
               gradIShape->lengthOf());

  // create empty conv2d input array
  std::vector<LongType> gradIShapeAsVector(rank);
  for (int i = 0; i < rank; ++i) gradIShapeAsVector[i] = gradIShape->e<LongType>(i);
  NDArray input(gradO->ordering(), gradIShapeAsVector, gradO->dataType(), block.launchContext());

  LongType bS, iC, iH, iW, oC, oH,
      oW;  // batch size, input channels, input height/width, output channels, output height/width;
  LongType indIOioC, indIiH, indWoC, indWiC, indWkH, indOoH;  // corresponding indexes
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, wFormat, input, *gradO, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                             indIiH, indWiC, indWoC, indWkH, indOoH);

  LongType trueoH, trueoW;  // true output height, width
  ConvolutionUtils::calcOutSizePool2D(trueoH, trueoW, kH, kW, sH, sW, pH, pW, dH, dW, iH, iW, isSameMode);

  std::vector<LongType> expectedGradOShape =
      ShapeUtils::composeShapeUsingDimsAndIdx({bS, oC, trueoH, trueoW, 0, indIOioC, indOoH, indOoH + 1});
  std::vector<LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, iC, oC);
  REQUIRE_TRUE(gradO->isSameShape(expectedGradOShape), 0,
               "CUSTOM CONV2D_INPUT_BP OP: wrong shape of output gradients (next epsilon) array, expected is %s, but "
               "got %s instead !",
               ShapeUtils::shapeAsString(expectedGradOShape).c_str(), ShapeUtils::shapeAsString(gradO).c_str());
  REQUIRE_TRUE(weights->isSameShape(expectedWeightsShape), 0,
               "CUSTOM CONV2D_INPUT_BP OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(), ShapeUtils::shapeAsString(weights).c_str());

  ConvolutionUtils::conv2dBP(block, &input, weights, nullptr, gradO, gradI, nullptr, nullptr, kH, kW, sH, sW, pH, pW,
                             dH, dW, isSameMode, isNCHW, wFormat);

  return Status::OK;
}

DECLARE_TYPES(conv2d_input_bp) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  // VALUE_DEPENDENT_SHAPE: the shape fn reads INPUT_VARIABLE(0) ("gradIShape")'s own values directly as gradI's
  // output dims -- a small, rank-bounded ([4]) control, never the weights/gradO payloads. Same contract as
  // deconv2d_tf (the identical op under its TF name). Not DYNAMIC_OUTPUT_SIZE: fixed length 4.
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD | OP_TRAIT_DATA_DEPENDENT |
                               OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(0) ("gradIShape") values as gradI's output shape.
  getOpDescriptor()->setShapeValueInputs({0});
}

DECLARE_SHAPE_FN(conv2d_input_bp) {
  auto gradIShapeShapeInfo = inputShape->at(0);  // [4]
  auto weightsShapeInfo = inputShape->at(1);     // [kH, kW, iC, oC], [oC, iC, kH, kW], [oC, kH, kW, iC]
  auto gradOShapeInfo = inputShape->at(2);       // [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCHW), epsilon_next

  const LongType rank = 4;

  REQUIRE_TRUE(gradIShapeShapeInfo[0] == 1, 0,
               "CUSTOM CONV2D_INPUT_BP OP: rank of array with output shape must be equal to %i, but got %i instead !",
               1, gradIShapeShapeInfo[0]);
  REQUIRE_TRUE(weightsShapeInfo[0] == rank, 0,
               "CUSTOM CONV2D_INPUT_BP OP: rank of weights array must be equal to %i, but got %i instead !", rank,
               weightsShapeInfo[0]);
  REQUIRE_TRUE(gradOShapeInfo[0] == rank, 0,
               "CUSTOM CONV2D_INPUT_BP OP: rank of output gradients (next epsilon) array must be equal to %i, but got "
               "%i instead !",
               rank, gradOShapeInfo[0]);

  const LongType sH = INT_ARG(2);                                               // strides height
  const LongType sW = INT_ARG(3);                                               // strides width
  const LongType pH = INT_ARG(4);                                               // paddings height
  const LongType pW = INT_ARG(5);                                               // paddings width
  const LongType dH = INT_ARG(6);                                               // dilations height
  const LongType dW = INT_ARG(7);                                               // dilations width
  const int isSameMode = INT_ARG(8);                                       // 0-VALID, 1-SAME
  const int isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : 1;  // INT_ARG(9): 0-NCHW, 1-NHWC
  const int wFormat = block.getIArguments()->size() > 10
                      ? INT_ARG(10)
                      : 0;  // 0 - [kH, kW, iC, oC], 1 - [oC, iC, kH, kW], 2 - [oC, kH, kW, iC]
  // Same kernel resolution as the op body: non-positive iArg -> the weights' kernel axis in wFormat order.
  const LongType kH = INT_ARG(0) > 0 ? INT_ARG(0) : ConvolutionUtils::sizeOfKh(weightsShapeInfo, wFormat);  // kernel height
  const LongType kW = INT_ARG(1) > 0 ? INT_ARG(1) : ConvolutionUtils::sizeOfKw(weightsShapeInfo, wFormat);  // kernel width

  int indIOioC, indIiH, indWoC(0 == wFormat ? 3 : 0), indOoH;
  if (!isNCHW) {
    indIOioC = 3;
    indIiH = 1;
    indOoH = 1;
  } else {
    indIOioC = 1;
    indIiH = 2;
    indOoH = 2;
  }

  std::vector<LongType> gradIShape = INPUT_VARIABLE(0)->template asVectorT<LongType>();
  REQUIRE_TRUE(gradIShape.size() == static_cast<size_t>(rank), 0,
               "CUSTOM CONV2D_INPUT_BP OP: length of array with output shape must be equal to %i, but got %i instead !",
               static_cast<int>(rank), static_cast<int>(gradIShape.size()));

  const LongType bS = gradIShape[0];                 // batch size
  const LongType iH = gradIShape[indIiH];            // input height
  const LongType iW = gradIShape[indIiH + 1];        // input width
  const LongType iC = gradIShape[indIOioC];          // input channels
  const LongType oC = weightsShapeInfo[indWoC + 1];  // output channels

  LongType trueoH, trueoW;  // true output height, width
  ConvolutionUtils::calcOutSizePool2D(trueoH, trueoW, kH, kW, sH, sW, pH, pW, dH, dW, iH, iW, isSameMode);

  std::vector<LongType> expectedGradOShape =
      ShapeUtils::composeShapeUsingDimsAndIdx({bS, oC, trueoH, trueoW, 0, indIOioC, indOoH, indOoH + 1});
  std::vector<LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, iC, oC);
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(gradOShapeInfo, expectedGradOShape), 0,
               "CUSTOM CONV2D_INPUT_BP OP: wrong shape of output gradients (next epsilon) array, expected is %s, but "
               "got %s instead !",
               ShapeUtils::shapeAsString(expectedGradOShape).c_str(),
               ShapeUtils::shapeAsString(gradOShapeInfo).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(weightsShapeInfo, expectedWeightsShape), 0,
               "CUSTOM CONV2D_INPUT_BP OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(),
               ShapeUtils::shapeAsString(weightsShapeInfo).c_str());

  LongType* gradIshapeInfo(nullptr);
  ALLOCATE(gradIshapeInfo, block.getWorkspace(), shape::shapeInfoLength(rank), sd::LongType);

  gradIshapeInfo[0] = rank;
  gradIshapeInfo[1] = bS;

  if (isNCHW) {
    gradIshapeInfo[2] = iC;
    gradIshapeInfo[3] = iH;
    gradIshapeInfo[4] = iW;
  } else {
    gradIshapeInfo[2] = iH;
    gradIshapeInfo[3] = iW;
    gradIshapeInfo[4] = iC;
  }

  // Widen only (widened_gradient_operands.h): gradI has gradO's type, as before, when it is floating, and for an
  // integer or bool gradO the joined floating type of the value operands, the weights and gradO (not the shape vector).
  const DataType gradientType = helpers::widenedGradientType(
      ArrayOptions::dataType(gradOShapeInfo),
      joinedFloatingOutputType(*this->getOpDescriptor(),
                               {ArrayOptions::dataType(weightsShapeInfo), ArrayOptions::dataType(gradOShapeInfo)}));
  ShapeUtils::updateStridesAndType(gradIshapeInfo, gradientType, shape::order(gradOShapeInfo));

  auto gradIshapeInfoConstant = CONSTANT(gradIshapeInfo);
  RELEASE(gradIshapeInfo, block.getWorkspace());
  return SHAPELIST(gradIshapeInfoConstant);
}

}  // namespace ops
}  // namespace sd

#endif

#endif  // LIBND4J_CONVO_OPS_H
