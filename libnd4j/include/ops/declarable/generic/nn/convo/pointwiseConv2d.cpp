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
// @author Yurii Shyrma, created on 20.03.2018
//

#include <ops/declarable/headers/convo.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/convolution_output_type.h>
#include <ops/declarable/helpers/matmul.h>

#if NOT_EXCLUDED(OP_pointwise_conv2d)
namespace sd {
namespace ops {

CUSTOM_OP_IMPL(pointwise_conv2d, 2, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);                               // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  auto weights = INPUT_VARIABLE(1);                             // [1, 1, iC, oC], [oC, iC, 1, 1], [oC, 1, 1, iC]
  auto bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;  // [oC]

  auto output = OUTPUT_VARIABLE(0);  // [bS, iH, iW, oC] (NHWC) or [bS, oC, iH, iW] (NCHW)

  REQUIRE_TRUE(input->rankOf() == 4, 0,
               "CUSTOM POINTWISECONV2D OP: rank of input array must be equal to 4, but got %i instead !",
               input->rankOf());
  REQUIRE_TRUE(weights->rankOf() == 4, 0,
               "CUSTOM POINTWISECONV2D OP: rank of weights array must be equal to 4, but got %i instead !",
               weights->rankOf());
  if (bias)
    REQUIRE_TRUE(bias->rankOf() <= 2, 0,
                 "CUSTOM POINTWISECONV2D OP: rank of biases array must be equal <= 2, but got %i instead !",
                 bias->rankOf());

  LongType kH = 1;                                                        // filter(kernel) height
  LongType kW = 1;                                                        // filter(kernel) width
  LongType sH = 1;                                                        // strides height
  LongType sW = 1;                                                        // strides width
  LongType pH = 0;                                                        // paddings height
  LongType pW = 0;                                                        // paddings width
  LongType dH = 1;                                                        // dilations height
  LongType dW = 1;                                                        // dilations width
  int isNCHW = block.getIArguments()->size() > 0 ? !INT_ARG(0) : 1;  // INT_ARG(0): 0-NCHW, 1-NHWC
  int wFormat =
      block.getIArguments()->size() > 1 ? INT_ARG(1) : 0;  // 0 - [1, 1, iC, oC], 1 - [oC, iC, 1, 1], 2 - [oC, 1, 1, iC]

  LongType bS, iC, iH, iW, oC, oH,
      oW;  // batch size, input channels, input height/width, output channels, output height/width;
  LongType indIOioC, indIiH, indWoC, indWiC, indWkH, indOoH;  // corresponding indexes
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, wFormat, *input, *output, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                             indIiH, indWiC, indWoC, indWkH, indOoH);

  std::vector<sd::LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, 1, 1, iC, oC);
  REQUIRE_TRUE(weights->isSameShape(expectedWeightsShape), 0,
               "CUSTOM POINTWISECONV2D OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(), ShapeUtils::shapeAsString(weights).c_str());
  if (bias)
    REQUIRE_TRUE(bias->rankOf() <= 2 && oC == bias->lengthOf(), 0,
                 "CUSTOM POINTWISECONV2D OP: wrong shape of array with biases, expected rank, length: <=2, %i, but got "
                 "%i, %i instead !",
                 oC, bias->rankOf(), bias->lengthOf());

  ConvolutionUtils::conv2d(block, input, weights, bias, output, kH, kW, sH, sW, pH, pW, dH, dW, 1 /*isSameMode*/,
                           isNCHW, wFormat);

  return sd::Status::OK;
}

DECLARE_TYPES(pointwise_conv2d) {
  // FP8 outputs compute in FLOAT32 and round once (ADR-0166); the VALUE inputs then convert to that FLOAT32 output.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
  // The product of an integer input and integer weights is exact in their joined integer type, so the output is
  // floating or integer.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS});
  // The input and the weights are the values of the product: each is converted to the output type before the body
  // runs (ADR-0131). The bias is not: converting it to a floating output narrowed a wider bias. conv2d's body adds it
  // at its own precision and rounds into the output once (convolution_compute_target.h), converting a BOOL bias
  // exactly; an FP8 bias converts to FLOAT32 (WIDEN_COMPUTE), as every non-value FP8 operand does.
  getOpDescriptor()->setValueInputs({0, 1});
}

DECLARE_SHAPE_FN(pointwise_conv2d) {
  auto inputShapeInfo = inputShape->at(0);    // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  auto weightsShapeInfo = inputShape->at(1);  // [1, 1, iC, oC], [oC, iC, 1, 1], [oC, 1, 1, iC]
  auto biasShapeInfo = block.width() > 2 ? inputShape->at(2) : nullptr;  // [oC]

  const int rank = 4;
  REQUIRE_TRUE(inputShapeInfo[0] == rank, 0,
               "CUSTOM POINTWISECONV2D OP: rank of input array must be equal to %i, but got %i instead !", rank,
               inputShapeInfo[0]);
  REQUIRE_TRUE(weightsShapeInfo[0] == rank, 0,
               "CUSTOM POINTWISECONV2D OP: rank of weights array must be equal to %i, but got %i instead !", rank,
               weightsShapeInfo[0]);

  int isNCHW = block.getIArguments()->size() > 0 ? !INT_ARG(0) : 1;  // INT_ARG(0): 0-NCHW, 1-NHWC
  int wFormat =
      block.getIArguments()->size() > 1 ? INT_ARG(1) : 0;  // 0 - [1, 1, iC, oC], 1 - [oC, iC, 1, 1], 2 - [oC, 1, 1, iC]

  LongType indIOioC, indWoC(0 == wFormat ? 3 : 0);
  if (!isNCHW)
    indIOioC = 3;
  else
    indIOioC = 1;

  const LongType bS = inputShapeInfo[1];             // batch size
  const LongType iC = inputShapeInfo[indIOioC + 1];  // input channels
  const LongType oC = weightsShapeInfo[indWoC + 1];  // output channels

  std::vector<sd::LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, 1, 1, iC, oC);
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(weightsShapeInfo, expectedWeightsShape), 0,
               "POINTWISECONV2D OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(),
               ShapeUtils::shapeAsString(weightsShapeInfo).c_str());
  if (biasShapeInfo)
    REQUIRE_TRUE(biasShapeInfo[0] <= 2 && oC == shape::length(biasShapeInfo), 0,
                 "POINTWISECONV2D OP: wrong shape of array with biases, expected rank, length: <=2, %i, but got %i, %i "
                 "instead !",
                 oC, biasShapeInfo[0], shape::length(biasShapeInfo));

  // conv2d with a 1x1 kernel, so conv2d's type: helpers::convolutionOutputType (a floating product of the input and
  // the weights, or a non-floating one joined with the bias), then the central output rule (DataTypeAdmission.h): a
  // type the output mask does not admit (BOOL) gives the rule's floating type. The input and the weights are converted
  // to it before the body runs; the bias keeps its own type (DECLARE_TYPES above).
  const sd::DataType outputType =
      sd::ops::pickOutputDataType(*this->getOpDescriptor(), 0, helpers::convolutionOutputType(*inputShape, false));
  auto outputShapeInfo = ShapeBuilders::copyShapeInfoAndType(inputShapeInfo, outputType, true, block.getWorkspace());

  // do not forget to put oC instead of iC in outputShapeInfo
  outputShapeInfo[indIOioC + 1] = oC;

  shape::updateStrides(outputShapeInfo, shape::order(inputShapeInfo), false);

  auto result = CONSTANT(outputShapeInfo);
  delete[] outputShapeInfo;
  return SHAPELIST(result);
}

}  // namespace ops
}  // namespace sd

#endif
