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
// @author Yurii Shyrma
//

#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
#include <graph/kernelspec/ConvolutionWeightAxes.h>
#if NOT_EXCLUDED(OP_deconv2d)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/convo.h>
#include <ops/declarable/helpers/addBias.h>
#include <ops/declarable/helpers/col2im.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/convolution_compute_target.h>
#include <ops/declarable/helpers/convolution_output_type.h>
#include <ops/declarable/helpers/convolutions_quantized.h>
#include <graph/kernelspec/QuantizedConvolutionContract.h>
#include <ops/declarable/helpers/im2col.h>
#include <ops/declarable/helpers/matmul.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

#include <algorithm>
#include <utility>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(deconv2d, 2, 1, false, 0, 9) {
  auto input = INPUT_VARIABLE(0);                               // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  auto weights = INPUT_VARIABLE(1);                             // [kH, kW, oC, iC], [iC, oC, kH, kW], [iC, kH, kW, oC]
  auto bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;  // [oC]

  auto output = OUTPUT_NULLIFIED(0);  // [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCHW)

  REQUIRE_TRUE(input->rankOf() == 4, 0,
               "CUSTOM DECONV2D OP: rank of input array must be equal to 4, but got %i instead !", input->rankOf());
  REQUIRE_TRUE(weights->rankOf() == 4, 0,
               "CUSTOM DECONV2D OP: rank of weights array must be equal to 4, but got %i instead !", weights->rankOf());

  LongType sH = INT_ARG(2);                                                          // strides height
  LongType sW = INT_ARG(3);                                                          // strides width
  sd::LongType pH = INT_ARG(4);                                                          // paddings height
  sd::LongType  pW = INT_ARG(5);                                                          // paddings width
  LongType dH = INT_ARG(6);                                                          // dilations height
  LongType dW = INT_ARG(7);                                                          // dilations width
  int isSameMode = INT_ARG(8);                                                  // 0-VALID, 1-SAME
  int isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : 1;             // INT_ARG(9): 0-NCHW,  1-NHWC
  int wFormat = block.getIArguments()->size() > 10
                ? INT_ARG(10)
                : 0;  // 0 - [kH, kW, oC, iC], 1 - [iC, oC, kH, kW], 2 - [iC, kH, kW, oC]
  // A non-positive kernel iArg is read from the weights' own kernel axes in wFormat order
  // (kernelspec::convolutionWeightKernelAxis, shared with every conv op and the central contract).
  LongType kH = INT_ARG(0) > 0 ? INT_ARG(0)
                               : weights->sizeAt(kernelspec::convolutionWeightKernelAxis(wFormat, 0));  // kernel height
  LongType kW = INT_ARG(1) > 0 ? INT_ARG(1)
                               : weights->sizeAt(kernelspec::convolutionWeightKernelAxis(wFormat, 1));  // kernel width

  LongType bS, iC, iH, iW, oC, oH,
      oW;  // batch size, input channels, input height/width, output channels, output height/width;
  LongType indIOioC, indIiH, indWoC, indWiC, indWkH, indOoH;  // corresponding indexes
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, wFormat, *input, *output, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                             indIiH, indWoC, indWiC, indWkH, indOoH);

  std::vector<sd::LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, oC, iC);
  REQUIRE_TRUE(weights->isSameShape(expectedWeightsShape), 0,
               "CUSTOM DECONV2D OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(), ShapeUtils::shapeAsString(weights).c_str());
  if (bias)
  REQUIRE_TRUE(bias->rankOf() <= 2 && oC == bias->lengthOf(), 0,
               "CUSTOM DECONV2D OP: wrong shape of array with biases, expected rank, length: <=2, %i, but got %i, %i "
               "instead !",
               oC, bias->rankOf(), bias->lengthOf());

  std::vector<LongType> outputPermute = {0,3,1,2};
  if (!isNCHW) output = output->permute(outputPermute, false, false);  // [bS, oH, oW, oC] -> [bS, oC, oH, oW]

  if (isSameMode)  // Use deconv-specific padding calculation for SAME mode
    ConvolutionUtils::calcPaddingDeconv2D(pH, pW, oH, oW, iH, iW, kH, kW, sH, sW, dH, dW);

  // UINT8/INT8 data x INT8 weights: the quantized contract (int32 accumulation, FLOAT32 output) oneDNN's int8
  // deconvolution implements; the floating tensorDot + col2im path below has no integer kernel. `output` is the
  // [bS, oC, oH, oW] view here (permuted above for NHWC).
  if (helpers::isQuantizedConvolutionInput(input->dataType(), weights->dataType())) {
    const helpers::QuantizedConvGeometry geometry = helpers::deconv2dQuantizedGeometry(
        input, weights, bias, output, kH, kW, sH, sW, pH, pW, dH, dW, isNCHW, wFormat);
    helpers::deconv2dQuantized(block.launchContext(), input, weights, bias, output, geometry);
    if (!isNCHW) delete output;
    return sd::Status::OK;
  }

  std::vector<sd::LongType> colShape = {bS, oC, kH, kW, iH, iW};
  // MmulHelper::tensorDot below contracts weights against input and assigns the product into columns,
  // which is caller-supplied (not re-allocated by tensorDot/mmul), so columns' own dtype is what the
  // product is finally stored as. col2im reads columns and writes its image in one type, so both have the compute
  // type (convolution_compute_target.h): the output's type (helpers::convolutionOutputType, this op's DECLARE_SHAPE_FN)
  // joined with the data, the weights and the bias. A FLOAT input paired with HALF/BFLOAT16 weights keeps its FLOAT
  // precision through columns, a bias wider than the output is added at its own precision, and the result is rounded
  // into `output` once.
  helpers::ConvolutionComputeTarget target(
      output, helpers::convolutionComputeType(output->dataType(), {input, weights, bias}));
  NDArray columns(input->ordering(), colShape, target.get()->dataType(), block.launchContext());

  //----- calculation of output -----//
  // Contract weights[indWiC] with input[indIOioC]. MmulHelper::tensorDot produces
  // [non-contracted weight axes in their own ascending original-axis order..., non-contracted input
  // axes...]; the weights' two non-contracted roles are its channel axis (indWoC) and its two kernel
  // axes (indWkH, indWkH + 1 -- kernelspec::convolutionWeightKernelAxis always keeps them adjacent),
  // wherever wFormat places them. `columns` is laid out as [bS, oC, kH, kW, iH, iW], so permuting it
  // into that same ascending-axis order and letting tensorDot write straight through the permuted
  // view (permutForC) gives the right result for every wFormat -- the identical pattern deconv2d_bp
  // already uses for gradW (see gradWAxes below), generalized here instead of hardcoding the
  // wFormat=0 axis order ([kH,kW,oC,...]) that silently mismatches wFormat=1's true order
  // ([oC,kH,kW,...]).
  std::vector<LongType> axes_a = {indWiC};
  std::vector<LongType> axes_b = {indIOioC};
  std::vector<std::pair<LongType, LongType>> freeWeightAxes = {
      {indWkH, 2},      // kH lives at columns axis 2
      {indWkH + 1, 3},  // kW lives at columns axis 3
      {indWoC, 1}};     // the weights' channel axis lives at columns axis 1 (oC)
  std::sort(freeWeightAxes.begin(), freeWeightAxes.end());
  std::vector<LongType> permutForC = {freeWeightAxes[0].second, freeWeightAxes[1].second,
                                      freeWeightAxes[2].second, 0, 4, 5};

  sd::MmulHelper::tensorDot(weights, input, &columns, axes_a, axes_b, permutForC);

  LaunchContext* ctx = block.launchContext();
  helpers::col2im(*ctx, &columns, target.get(), sH, sW, pH, pW, oH, oW, dH,
                  dW);  // [bS, oC, kH, kW, iH, iW] is de-convoluted to [bS, oC, oH, oW]

  //----- add biases if required, in the compute type, then the one rounding into output -----//
  helpers::addConvolutionBias(block, *target.get(), bias, true);
  target.roundIntoOutput();

  if (!isNCHW) {
    delete output;
  }

  return sd::Status::OK;
}
DECLARE_TYPES(deconv2d) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  // The output has helpers::matmulOutputType(input, weights) (the shape function), conv2d's rule: floating, or one
  // integer type for an integer pair. The body's MmulHelper::tensorDot, col2im (SD_COMMON_TYPES) and addBias each have
  // their integer instantiations, so an integer pair runs in that type, as conv2d's integer path does.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS});
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(deconv2d) {
  auto inputShapeInfo = inputShape->at(0);    // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  auto weightsShapeInfo = inputShape->at(1);  // [kH, kW, oC, iC], [iC, oC, kH, kW], [iC, kH, kW, oC]
  auto biasShapeInfo = block.width() > 2 ? inputShape->at(2) : nullptr;  // [oC]

  const int rank = 4;
  REQUIRE_TRUE(shape::rank(inputShapeInfo) == rank, 0,
               "CUSTOM DECONV2D OP: rank of input array must be equal to %i, but got %i instead !", rank,
               shape::rank(inputShapeInfo));
  REQUIRE_TRUE(shape::rank(weightsShapeInfo) == rank, 0,
               "CUSTOM DECONV2D OP: rank of weights array must be equal to %i, but got %i instead !", rank,
               shape::rank(weightsShapeInfo));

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
                : 0;  // 0 - [kH, kW, oC, iC], 1 - [iC, oC, kH, kW], 2 - [iC, kH, kW, oC]
  // Same kernel resolution as the op body: non-positive iArg -> the weights' kernel axis in wFormat order.
  LongType kH = INT_ARG(0) > 0 ? INT_ARG(0)
                               : shape::sizeAt(weightsShapeInfo, static_cast<sd::LongType>(
                                                                     kernelspec::convolutionWeightKernelAxis(wFormat, 0)));
  LongType kW = INT_ARG(1) > 0 ? INT_ARG(1)
                               : shape::sizeAt(weightsShapeInfo, static_cast<sd::LongType>(
                                                                     kernelspec::convolutionWeightKernelAxis(wFormat, 1)));

  LongType indIOioC, indIiH, indWoC(0 == wFormat ? 2 : (1 == wFormat ? 1 : 3));
  if (!isNCHW) {
    indIOioC = 3;
    indIiH = 1;
  } else {
    indIOioC = 1;
    indIiH = 2;
  }

  const LongType bS = inputShapeInfo[1];             // batch size
  const LongType iH = inputShapeInfo[indIiH + 1];    // input height
  const LongType iW = inputShapeInfo[indIiH + 2];    // input width
  const LongType iC = inputShapeInfo[indIOioC + 1];  // input channels
  const LongType oC = weightsShapeInfo[indWoC + 1];  // output channels

  std::vector<sd::LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, oC, iC);
  REQUIRE_TRUE(shape::shapeEquals(4, expectedWeightsShape.data(), shape::rank(weightsShapeInfo),
                                  shape::shapeOf(weightsShapeInfo)),
               0, "CUSTOM DECONV2D OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(),
               ShapeUtils::shapeAsString(weightsShapeInfo).c_str());
  if (biasShapeInfo)
  REQUIRE_TRUE(shape::rank(biasShapeInfo) <= 2 && oC == shape::length(biasShapeInfo), 0,
               "CUSTOM DECONV2D OP: wrong shape of array with biases, expected rank, length: <=2, %i, but got %i, %i "
               "instead !",
               oC, biasShapeInfo[0], shape::length(biasShapeInfo));

  LongType oH, oW;  // output height, width
  ConvolutionUtils::calcOutSizeDeconv2D(oH, oW, kH, kW, sH, sW, pH, pW, dH, dW, iH, iW, isSameMode);

  sd::LongType outputShape[4];

  outputShape[0] = bS;
  if (isNCHW) {
    outputShape[1] = oC;
    outputShape[2] = oH;
    outputShape[3] = oW;
  } else {
    outputShape[1] = oH;
    outputShape[2] = oW;
    outputShape[3] = oC;
  }

  // A quantized (UINT8/INT8 x INT8) call dequantizes its int32 accumulator into FLOAT32. Every other
  // call keeps helpers::matmulOutputType(input, weights) (helpers/matmul.h) -- the same authority
  // MmulHelper uses for its own output allocation -- rather than hardcoding the weights' type, so a
  // FLOAT input paired with HALF/BFLOAT16 weights is widened, not narrowed.
  // A floating product is the output type; a non-floating one joins the bias (convolution_output_type.h). A bias wider
  // than a floating output is added at its own precision and rounded into it once (convolution_compute_target.h).
  const DataType outputType = helpers::convolutionOutputType(*inputShape, true);
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outputType, shape::order(inputShapeInfo), 4, outputShape));
}

DECLARE_TYPES(deconv2d_bp) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(deconv2d_bp, 3, 2, false, 0, 9) {
  auto input = INPUT_VARIABLE(0);                               // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCDHW)
  auto weights = INPUT_VARIABLE(1);                             // [kH, kW, oC, iC], [iC, oC, kH, kW], [iC, kH, kW, oC]
  auto bias = block.width() > 3 ? INPUT_VARIABLE(2) : nullptr;  // [oC]
  auto gradO = block.width() > 3
               ? INPUT_VARIABLE(3)
               : INPUT_VARIABLE(2);  // [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCDHW), epsilon_next
  // Widen only (widened_gradient_operands.h): a floating gradO types every gradient and the call computes on its
  // operands as given, as before; an integer or bool gradO gives every gradient the operands' joined floating type,
  // and each non-floating operand is converted to it.
  helpers::WidenedGradientOperands operands(*this->getOpDescriptor(), {input, weights, bias, gradO}, !gradO->isR(),
                                            block.launchContext());
  input = operands[0];
  weights = operands[1];
  bias = operands[2];
  gradO = operands[3];

  auto gradI = OUTPUT_VARIABLE(0);  // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCDHW), gradI
  auto gradW = OUTPUT_VARIABLE(1);  // [kH, kW, oC, iC], [iC, oC, kH, kW], [iC, kH, kW, oC]
  auto gradB = block.width() > 3 ? OUTPUT_VARIABLE(2) : nullptr;  // [oC]

  REQUIRE_TRUE(input->rankOf() == 4, 0,
               "CUSTOM DECONV2D_BP OP: rank of input array must be equal to 4, but got %i instead !", input->rankOf());
  REQUIRE_TRUE(weights->rankOf() == 4, 0,
               "CUSTOM DECONV2D_BP OP: rank of weights array must be equal to 4 , but got %i instead !",
               weights->rankOf());
  REQUIRE_TRUE(
      gradO->rankOf() == 4, 0,
      "CUSTOM DECONV2D_BP OP: rank of output gradients (next epsilon) array must be equal to 4, but got %i instead !",
      gradO->rankOf());

  LongType sH = INT_ARG(2);                                                          // strides height
  LongType sW = INT_ARG(3);                                                          // strides width
  sd::LongType pH = INT_ARG(4);                                                          // paddings height
  sd::LongType pW = INT_ARG(5);                                                          // paddings width
  LongType dH = INT_ARG(6);                                                          // dilations height
  LongType dW = INT_ARG(7);                                                          // dilations width
  int isSameMode = INT_ARG(8);                                                  // 0-VALID, 1-SAME
  int isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : 1;             // INT_ARG(9): 1-NHWC, 0-NCHW
  int wFormat = block.getIArguments()->size() > 10
                ? INT_ARG(10)
                : 0;  // 0 - [kH, kW, oC, iC], 1 - [iC, oC, kH, kW], 2 - [iC, kH, kW, oC]
  // Non-positive kernel iArg -> the weights' kernel axis in wFormat order (kernelspec::convolutionWeightKernelAxis).
  LongType kH = INT_ARG(0) > 0 ? INT_ARG(0)
                               : weights->sizeAt(kernelspec::convolutionWeightKernelAxis(wFormat, 0));  // kernel height
  LongType kW = INT_ARG(1) > 0 ? INT_ARG(1)
                               : weights->sizeAt(kernelspec::convolutionWeightKernelAxis(wFormat, 1));  // kernel width

  LongType bS, iC, iH, iW, oC, oH,
      oW;  // batch size, input channels, input height/width, output channels, output height/width;
  LongType indIOioC, indIiH, indWoC, indWiC, indWkH, indOoH;  // corresponding indexes
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, wFormat, *input, *gradO, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                             indIiH, indWoC, indWiC, indWkH, indOoH);

  LongType trueoH, trueoW;  // true output height, width
  ConvolutionUtils::calcOutSizeDeconv2D(trueoH, trueoW, kH, kW, sH, sW, pH, pW, dH, dW, iH, iW, isSameMode);

  std::vector<sd::LongType> expectedGradOShape =
      ShapeUtils::composeShapeUsingDimsAndIdx({bS, oC, trueoH, trueoW, 0, indIOioC, indOoH, indOoH + 1});
  std::vector<sd::LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, oC, iC);
  REQUIRE_TRUE(gradO->isSameShape(expectedGradOShape), 0,
               "CUSTOM DECONV2D_BP OP: wrong shape of output gradients (next epsilon) array, expected is %s, but got "
               "%s instead !",
               ShapeUtils::shapeAsString(expectedGradOShape).c_str(), ShapeUtils::shapeAsString(gradO).c_str());
  REQUIRE_TRUE(weights->isSameShape(expectedWeightsShape), 0,
               "CUSTOM DECONV2D_BP OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(), ShapeUtils::shapeAsString(weights).c_str());
  if (bias)
  REQUIRE_TRUE(bias->rankOf() <= 2 && oC == bias->lengthOf(), 0,
               "CUSTOM DECONV2D_BP OP: wrong shape of array with biases, expected rank, length: <=2, %i, but got %i, "
               "%i instead !",
               oC, bias->rankOf(), bias->lengthOf());

  if (isSameMode) {  // SAME - use deconv-specific padding calculation
    ConvolutionUtils::calcPaddingDeconv2D(pH, pW, oH, oW, iH, iW, kH, kW, sH, sW, dH, dW);
  }

  // ----- calculation of gradI -> pass it through conv2d_ff ----- //
  sd::ops::conv2d conv2d;

  const sd::Status status =
      conv2d.execute({gradO, weights}, {gradI}, {}, {kH, kW, sH, sW, pH, pW, dH, dW, isSameMode, !isNCHW, wFormat}, {});
  if (status != sd::Status::OK) return status;

  // -----prepare permutation arrays and axes for dot product ----- //
  std::vector<LongType> inputAxes;

  if (!isNCHW) {
    std::vector<LongType> permuteDims = {0,3,1,2};
    gradO = gradO->permute(permuteDims, false, false);  // [bS, oH, oW, oC] -> [bS, oC, oH, oW]
    inputAxes = {0, 1, 2};                              // bS, iH, iW
  } else
    inputAxes = {0, 2, 3};  // bS, iH, iW

  std::vector<LongType> gradWAxes;  // empty for wFormat = 1
  if (0 == wFormat)
    gradWAxes = {3, 2, 0, 1};
  else if (2 == wFormat)
    gradWAxes = {0, 3, 1, 2};
  std::vector<sd::LongType> colShape = {bS, oC, kH, kW, iH, iW};

  // ----- calculation of gradW ----- //
  // The columns are gradO's own (im2col reads and writes one type), so they take gradO's type. The data's type is
  // the data's alone: an integer or bool input does not share it with its gradient.
  NDArray columns(input->ordering(), colShape, gradO->dataType(), block.launchContext());

  LaunchContext* ctx = block.launchContext();
  NDArray *zero = NDArrayFactory::create(0.f, input->getContext());
  helpers::im2col(
      *ctx, *gradO, columns, kH, kW, sH, sW, pH, pW, dH, dW,
     *zero );  // [bS, oC, oH, oW] is convoluted to [bS, oC, kH, kW, iH, iW]
  std::vector<LongType> mulDims = {0,4,5};
  MmulHelper::tensorDot(input, &columns, gradW, inputAxes, mulDims,
                        gradWAxes);  // [bS, iC, iH, iW]/[bS, iH, iW, iC] x [bS, oC, kH, kW, iH, iW] = [iC, oC, kH, kW]

  // ----- calculation of gradB ----- //
  if (gradB) {
    std::vector<LongType> bShape = {gradB->lengthOf()};
    if (gradB->rankOf() == 2) gradB = gradB->reshape(gradB->ordering(), bShape, false);
    std::vector<sd::LongType> axesForReduction = {0, 2, 3};  // bS, oH, oW
    gradO->reduceAlongDimension(reduce::Sum, gradB, &axesForReduction);  // sum over bS, oH, oW
    if (gradB != OUTPUT_VARIABLE(2)) delete gradB;
  }

  if (!isNCHW) delete gradO;

  delete zero;
  return sd::Status::OK;
}

DECLARE_SHAPE_FN(deconv2d_bp) {
  auto inputShapeInfo = inputShape->at(0);    // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCDHW)
  auto weightsShapeInfo = inputShape->at(1);  // [kH, kW, oC, iC], [iC, oC, kH, kW], [iC, kH, kW, oC]
  sd::LongType const* biasShapeInfo = block.width() > 3 ? inputShape->at(2) : nullptr;  // [oC]
  auto gradOShapeInfo = block.width() > 3
                        ? inputShape->at(3)
                        : inputShape->at(2);  // [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCDHW), epsilon_next
  // Widen only (widened_gradient_operands.h): every gradient has gradO's type, as before, when it is floating, and the
  // operands' joined floating type for an integer or bool gradO (the body then converts the non-floating operands).
  const DataType gradientType = helpers::widenedGradientType(
      ArrayOptions::dataType(gradOShapeInfo), joinedFloatingOutputType(*this->getOpDescriptor(), *inputShape));

  const int rank = 4;
  REQUIRE_TRUE(shape::rank(inputShapeInfo) == rank, 0,
               "CUSTOM DECONV2D_BP OP: rank of input array must be equal to %i, but got %i instead !", rank,
               shape::rank(inputShapeInfo));
  REQUIRE_TRUE(shape::rank(weightsShapeInfo) == rank, 0,
               "CUSTOM DECONV2D_BP OP: rank of weights array must be equal to %i , but got %i instead !", rank,
               shape::rank(weightsShapeInfo));
  REQUIRE_TRUE(
      shape::rank(gradOShapeInfo) == rank, 0,
      "CUSTOM DECONV2D_BP OP: rank of output gradients (next epsilon) array must be equal to %i, but got %i instead !",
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
                : 0;  // 0 - [kH, kW, oC, iC], 1 - [iC, oC, kH, kW], 2 - [iC, kH, kW, oC]
  // Same kernel resolution as the op body: non-positive iArg -> the weights' kernel axis in wFormat order.
  LongType kH = INT_ARG(0) > 0 ? INT_ARG(0)
                               : shape::sizeAt(weightsShapeInfo, static_cast<sd::LongType>(
                                                                     kernelspec::convolutionWeightKernelAxis(wFormat, 0)));
  LongType kW = INT_ARG(1) > 0 ? INT_ARG(1)
                               : shape::sizeAt(weightsShapeInfo, static_cast<sd::LongType>(
                                                                     kernelspec::convolutionWeightKernelAxis(wFormat, 1)));

  LongType indIOioC, indIiH, indOoH, indWoC(0 == wFormat ? 2 : (1 == wFormat ? 1 : 3));
  if (!isNCHW) {
    indIOioC = 3;
    indIiH = 1;
    indOoH = 1;
  } else {
    indIOioC = 1;
    indIiH = 2;
    indOoH = 2;
  }

  const LongType bS = inputShapeInfo[1];             // batch size
  const LongType iH = inputShapeInfo[indIiH + 1];    // input height
  const LongType iW = inputShapeInfo[indIiH + 2];    // input width
  const LongType iC = inputShapeInfo[indIOioC + 1];  // input channels
  const LongType oC = weightsShapeInfo[indWoC + 1];  // output channels

  LongType trueoH, trueoW;  // true output height, width
  ConvolutionUtils::calcOutSizeDeconv2D(trueoH, trueoW, kH, kW, sH, sW, pH, pW, dH, dW, iH, iW, isSameMode);

  std::vector<sd::LongType> expectedGradOShape =
      ShapeUtils::composeShapeUsingDimsAndIdx({bS, oC, trueoH, trueoW, 0, indIOioC, indOoH, indOoH + 1});
  std::vector<sd::LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, oC, iC);
  REQUIRE_TRUE(
      shape::shapeEquals(4, expectedGradOShape.data(), shape::rank(gradOShapeInfo), shape::shapeOf(gradOShapeInfo)), 0,
      "CUSTOM DECONV2D_BP OP: wrong shape of output gradients next epsilon) array, expected is %s, but got %s instead "
      "!",
      ShapeUtils::shapeAsString(expectedGradOShape).c_str(), ShapeUtils::shapeAsString(gradOShapeInfo).c_str());
  REQUIRE_TRUE(shape::shapeEquals(4, expectedWeightsShape.data(), shape::rank(weightsShapeInfo),
                                  shape::shapeOf(weightsShapeInfo)),
               0, "CUSTOM DECONV2D_BP OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(),
               ShapeUtils::shapeAsString(weightsShapeInfo).c_str());
  if (biasShapeInfo)
  REQUIRE_TRUE(biasShapeInfo[0] <= 2 && oC == shape::length(biasShapeInfo), 0,
               "CUSTOM DECONV2D_BP OP: wrong shape of array with biases, expected rank, length: <=2, %i, but got %i, "
               "%i instead !",
               oC, biasShapeInfo[0], shape::length(biasShapeInfo));

  auto gradIShapeInfo =
      ShapeBuilders::copyShapeInfoAndType(inputShapeInfo, gradientType, false, block.getWorkspace());
  auto gradWShapeInfo =
      ShapeBuilders::copyShapeInfoAndType(weightsShapeInfo, gradientType, false, block.getWorkspace());

  auto gradIResult = CONSTANT(gradIShapeInfo);
  auto gradWResult = CONSTANT(gradWShapeInfo);
  delete[] gradIShapeInfo;
  delete[] gradWShapeInfo;

  auto shapes = SHAPELIST(gradIResult, gradWResult);

  if (biasShapeInfo != nullptr) {
    auto gradBShapeInfo =
        ShapeBuilders::copyShapeInfoAndType(biasShapeInfo, gradientType, false, block.getWorkspace());
    auto gradBResult = CONSTANT(gradBShapeInfo);
    delete[] gradBShapeInfo;
    shapes->push_back(gradBResult);
  }

  return shapes;
}

}  // namespace ops
}  // namespace sd

#endif
