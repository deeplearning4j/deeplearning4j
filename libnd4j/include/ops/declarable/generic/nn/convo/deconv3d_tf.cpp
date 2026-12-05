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
#if NOT_EXCLUDED(OP_deconv3d)

#include <graph/kernelspec/ConvolutionWeightAxes.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/convo.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/matmul.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
// deconv3d_tf computes gradI = d(conv3d)/d(input): the same transposed-convolution deconv3d's own
// forward pass computes (tensorDot(weights, smallTensor) -> columns -> col2vol), the only difference
// being that the target (large) shape is supplied explicitly via gradIShape instead of derived from
// SAME/VALID + a computed output size -- see deconv2d_tf.cpp for the 2D sibling this mirrors. There is
// no conv3dBP (unlike conv2dBP, which deconv2d_tf delegates to directly), so this composes the same
// vol2col-family primitives deconv3d.cpp itself already uses, with the identical swapped-argument
// convention deconv3d.cpp uses for getSizesAndIndexesConv3d/calcPadding3D (deconv's i/o roles are swapped
// relative to a "normal" forward conv). The weights are conv3d's own, in conv3d's layout -- the same array
// deconv3d names [kD, kH, kW, oC, iC] after its own input and output. No new per-backend
// kernel: every primitive below (tensorDot, col2vol, calcPadding3D, calcOutSizePool3D,
// getSizesAndIndexesConv3d, expectWeightsShape) already exists and is already exercised by
// deconv3d/deconv3d_bp/deconv2d_tf.
CUSTOM_OP_IMPL(deconv3d_tf, 3, 1, false, 0, 13) {
  auto gradO = INPUT_VARIABLE(2);       // [bS, oD, oH, oW, oC] (NDHWC) or [bS, oC, oD, oH, oW] (NCDHW), epsilon_next
  // The weights are conv3d's own (the op is conv3d's input gradient, TensorFlow Conv3DBackpropInput): iC is the
  // channel count of conv3d's input (gradI) and oC that of its output (gradO).
  auto weights = INPUT_VARIABLE(1);     // [kD, kH, kW, iC, oC], [oC, iC, kD, kH, kW], [oC, kD, kH, kW, iC]
  auto gradIShape = INPUT_VARIABLE(0);  // [5] - shape of input of conv3d (that is shape of gradI)

  auto gradI = OUTPUT_NULLIFIED(0);  // [bS, iD, iH, iW, iC] (NDHWC) or [bS, iC, iD, iH, iW] (NCDHW), epsilon

  int wFormat = block.getIArguments()->size() > 14
                    ? INT_ARG(14)
                    : 0;  // 0 - [kD, kH, kW, iC, oC], 1 - [oC, iC, kD, kH, kW], 2 - [oC, kD, kH, kW, iC]
  // Non-positive kernel iArg -> the weights' kernel axis in wFormat order (same as deconv3d/deconv2d_tf).
  LongType kD = INT_ARG(0) > 0 ? INT_ARG(0)
                               : weights->sizeAt(kernelspec::convolutionWeightKernelAxis(wFormat, 0));  // kernel depth
  LongType kH = INT_ARG(1) > 0 ? INT_ARG(1)
                               : weights->sizeAt(kernelspec::convolutionWeightKernelAxis(wFormat, 1));  // kernel height
  LongType kW = INT_ARG(2) > 0 ? INT_ARG(2)
                               : weights->sizeAt(kernelspec::convolutionWeightKernelAxis(wFormat, 2));  // kernel width
  LongType sD = INT_ARG(3);                                                          // strides depth
  LongType sH = INT_ARG(4);                                                          // strides height
  LongType sW = INT_ARG(5);                                                          // strides width
  LongType pD = INT_ARG(6);                                                          // paddings depth
  LongType pH = INT_ARG(7);                                                          // paddings height
  LongType pW = INT_ARG(8);                                                          // paddings width
  LongType dD = INT_ARG(9);                                                          // dilations depth
  LongType dH = INT_ARG(10);                                                         // dilations height
  LongType dW = INT_ARG(11);                                                         // dilations width
  int isSameMode = INT_ARG(12);                                                 // 0-SAME, 1-VALID
  int isNCDHW = block.getIArguments()->size() > 13 ? !INT_ARG(13) : 1;         // INT_ARG(13): 1-NDHWC, 0-NCDHW

  const LongType rank = gradO->rankOf();

  REQUIRE_TRUE(rank == 5, 0,
               "CUSTOM DECONV3D_TF OP: rank of gradO array must be equal to 5, but got %i instead !", rank);
  REQUIRE_TRUE(weights->rankOf() == rank, 0,
               "CUSTOM DECONV3D_TF OP: rank of weights array must be equal to 5, but got %i instead !",
               weights->rankOf());
  REQUIRE_TRUE(gradIShape->rankOf() == 1, 0,
               "CUSTOM DECONV3D_TF OP: rank of array with output shape must be equal to 1, but got %i instead !",
               gradIShape->rankOf());
  REQUIRE_TRUE(gradIShape->lengthOf() == rank, 0,
               "CUSTOM DECONV3D_TF OP: length of array with output shape must be equal to 5, but got %i instead !",
               gradIShape->lengthOf());

  auto nonConst = const_cast<NDArray *>(gradIShape);
  std::vector<sd::LongType> gradIShapeVector = nonConst->template asVectorT<sd::LongType>();

  // ----- validate gradO's shape against what a forward conv3d of a *real* input of this exact shape
  // would produce, exactly as deconv2d_tf validates (never invert through calcOutSizeDeconv3D: conv3d's
  // forward output extent is not injective in the input extent under SAME padding, e.g. SAME stride 2
  // maps iD 5 and 6 both to oD 3, so the inverse would reject valid requests the body accepts) -----//
  LongType indIOioC, indIiD;
  if (!isNCDHW) {
    indIOioC = 4;
    indIiD = 1;
  } else {
    indIOioC = 1;
    indIiD = 2;
  }
  const LongType bS = gradIShapeVector[0];
  const LongType giD = gradIShapeVector[indIiD];
  const LongType giH = gradIShapeVector[indIiD + 1];
  const LongType giW = gradIShapeVector[indIiD + 2];
  const LongType iC = gradIShapeVector[indIOioC];
  // The weights axis the body contracts with gradO's channels (getSizesAndIndexesConv3d's indWoC).
  LongType indWoC = 0 == wFormat ? 4 : 0;
  const LongType oC = weights->sizeAt(indWoC);

  LongType trueoD, trueoH, trueoW;
  ConvolutionUtils::calcOutSizePool3D(trueoD, trueoH, trueoW, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW, giD,
                                      giH, giW, isSameMode);

  std::vector<sd::LongType> expectedGradOShape =
      ShapeUtils::composeShapeUsingDimsAndIdx(
          {bS, oC, trueoD, trueoH, trueoW, 0, indIOioC, indIiD, indIiD + 1, indIiD + 2});
  std::vector<sd::LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kD, kH, kW, iC, oC);
  REQUIRE_TRUE(gradO->isSameShape(expectedGradOShape), 0,
               "CUSTOM DECONV3D_TF OP: wrong shape of gradO array, basing on array with output shape expected is "
               "%s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedGradOShape).c_str(), ShapeUtils::shapeAsString(gradO).c_str());
  REQUIRE_TRUE(weights->isSameShape(expectedWeightsShape), 0,
               "CUSTOM DECONV3D_TF OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(), ShapeUtils::shapeAsString(weights).c_str());

  // ----- compute gradI = transposed-conv(gradO, weights): identical structure to deconv3d's own
  // forward body (tensorDot(weights, SMALL) -> columns -> col2vol(columns) -> LARGE), with gradO
  // standing in for deconv3d's own "input" (small) and gradI standing in for deconv3d's own "output"
  // (large) -- the exact same substitution deconv2d_tf makes relative to deconv2d, generalized to 3D
  // since no conv3dBP exists to delegate to directly -----//
  std::vector<LongType> outputPerm = {0, 4, 1, 2, 3};
  auto gradIForVol = (!isNCDHW) ? gradI->permute(outputPerm, false, false) : gradI;  // -> [bS, iC, iD, iH, iW]

  // Sizes are read from gradI in its own data format (as deconv3d reads its output before permuting it): the
  // permuted view's axis iIndIOioC is a spatial extent for NDHWC, not the channel count.
  LongType ibS, iiC, iiD, iiH, iiW, ioC, ioD, ioH, ioW;
  LongType iIndIOioC, iIndIOioD, iIndWiC, iIndWoC, iIndWkD;
  ConvolutionUtils::getSizesAndIndexesConv3d(isNCDHW, wFormat, *gradO, *gradI, ibS, iiC, iiD, iiH, iiW, ioC,
                                             ioD, ioH, ioW, iIndIOioC, iIndIOioD, iIndWoC, iIndWiC, iIndWkD);

  std::vector<LongType> colPermut;
  if (1 == wFormat)
    colPermut = {1, 2, 3, 4, 0, 5, 6, 7};
  else
    colPermut = {2, 3, 4, 1, 0, 5, 6, 7};

  // Intentionally swapping iH/oH (same reasoning as deconv3d.cpp): calcPadding3D's own iD/iH/iW,
  // oD/oH/oW params are named for a *forward* conv (input=large, output=small); gradO (small) must
  // occupy its "output" slot and gradI (large) its "input" slot.
  if (isSameMode)
    ConvolutionUtils::calcPadding3D(pD, pH, pW, iiD, iiH, iiW, ioD, ioH, ioW, kD, kH, kW, sD, sH, sW, dD, dH, dW);

  std::vector<sd::LongType> columnsShape = {ibS, ioC, kD, kH, kW, iiD, iiH, iiW};
  NDArray columns(gradO->ordering(), columnsShape, gradO->dataType(), block.launchContext());

  // [kD, kH, kW, iC, oC] x [bS, oD, oH, oW, oC] = [kD, kH, kW, iC, bS, oD, oH, oW]  (and analogs for the
  // other two wFormats) -- identical tensorDot deconv3d.cpp performs, gradO standing in for "input": the
  // weights' oC axis (iIndWiC here, getSizesAndIndexesConv3d's indWoC) is contracted with gradO's channels.
  std::vector<LongType> indWiCShape = {iIndWiC};
  std::vector<LongType> indIOioCShape = {iIndIOioC};
  sd::MmulHelper::tensorDot(weights, gradO, &columns, indWiCShape, indIOioCShape, colPermut);

  ConvolutionUtils::col2vol(block, columns, *gradIForVol, sD, sH, sW, pD, pH, pW, dD, dH, dW);

  if (!isNCDHW) {
    delete gradIForVol;
  }

  return sd::Status::OK;
}

DECLARE_TYPES(deconv3d_tf) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  // VALUE_DEPENDENT_SHAPE: the shape fn reads INPUT_VARIABLE(0) ("gradIShape")'s own values directly as
  // gradI's output dims -- a small, rank-bounded ([5]) control (never the gradO/weights payloads), the
  // same pattern deconv2d_tf/fill/eye/create_view use. Not DYNAMIC_OUTPUT_SIZE: fixed length 5.
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // The product of integer weights and an integer gradO is exact in their joined integer type, so the output is
  // floating or integer.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS});
  // Shape fn reads INPUT_VARIABLE(0) ("gradIShape") values as gradI's output shape.
  getOpDescriptor()->setShapeValueInputs({0});
  // The weights and gradO are the values of the product: each is converted to the output type before the body runs
  // (ADR-0131), so the columns, the product and col2vol share that one type.
  getOpDescriptor()->setValueInputs({1, 2});
}

DECLARE_SHAPE_FN(deconv3d_tf) {
  auto gradOShapeInfo = inputShape->at(2);       // [bS, oD, oH, oW, oC] (NDHWC) or [bS, oC, oD, oH, oW] (NCDHW)
  auto weightsShapeInfo = inputShape->at(1);     // [kD, kH, kW, iC, oC], [oC, iC, kD, kH, kW], [oC, kD, kH, kW, iC]
  auto gradIShapeShapeInfo = inputShape->at(0);  // [5]

  const int rank = 5;

  REQUIRE_TRUE(shape::rank(weightsShapeInfo) == rank, 0,
               "CUSTOM DECONV3D_TF OP: rank of weights array must be equal to %i, but got %i instead !", rank,
               shape::rank(weightsShapeInfo));
  REQUIRE_TRUE(shape::rank(gradOShapeInfo) == rank, 0,
               "CUSTOM DECONV3D_TF OP: rank of gradO array must be equal to %i, but got %i instead !", rank,
               shape::rank(gradOShapeInfo));
  REQUIRE_TRUE(shape::rank(gradIShapeShapeInfo) == 1, 0,
               "CUSTOM DECONV3D_TF OP: rank of array with output shape must be equal to %i, but got %i instead !", 1,
               shape::rank(gradIShapeShapeInfo));

  const int wFormat = block.getIArguments()->size() > 14
                          ? INT_ARG(14)
                          : 0;  // 0 - [kD, kH, kW, iC, oC], 1 - [oC, iC, kD, kH, kW], 2 - [oC, kD, kH, kW, iC]
  // Same kernel resolution as the op body: non-positive iArg -> the weights' kernel axis in wFormat order.
  const LongType kD = INT_ARG(0) > 0
                          ? INT_ARG(0)
                          : shape::sizeAt(weightsShapeInfo, static_cast<sd::LongType>(
                                                                 kernelspec::convolutionWeightKernelAxis(wFormat, 0)));
  const LongType kH = INT_ARG(1) > 0
                          ? INT_ARG(1)
                          : shape::sizeAt(weightsShapeInfo, static_cast<sd::LongType>(
                                                                 kernelspec::convolutionWeightKernelAxis(wFormat, 1)));
  const LongType kW = INT_ARG(2) > 0
                          ? INT_ARG(2)
                          : shape::sizeAt(weightsShapeInfo, static_cast<sd::LongType>(
                                                                 kernelspec::convolutionWeightKernelAxis(wFormat, 2)));
  const LongType sD = INT_ARG(3);                                                                // strides depth
  const LongType sH = INT_ARG(4);                                                                // strides height
  const LongType sW = INT_ARG(5);                                                                // strides width
  const LongType pD = INT_ARG(6);                                                                // paddings depth
  const LongType pH = INT_ARG(7);                                                                // paddings height
  const LongType pW = INT_ARG(8);                                                                // paddings width
  const LongType dD = INT_ARG(9);                                                                // dilations depth
  const LongType dH = INT_ARG(10);                                                               // dilations height
  const LongType dW = INT_ARG(11);                                                               // dilations width
  const int isSameMode = INT_ARG(12);                                                       // 0-SAME, 1-VALID
  const int isNCDHW = block.getIArguments()->size() > 13 ? !INT_ARG(13) : 1;  // INT_ARG(13): 1-NDHWC, 0-NCDHW

  LongType indIOioC, indIiD, indWoC(0 == wFormat ? 4 : 0);
  if (!isNCDHW) {
    indIOioC = 4;
    indIiD = 1;
  } else {
    indIOioC = 1;
    indIiD = 2;
  }

  std::vector<sd::LongType> gradIShape = INPUT_VARIABLE(0)->template asVectorT<sd::LongType>();
  REQUIRE_TRUE(gradIShape.size() == static_cast<size_t>(rank), 0,
               "CUSTOM DECONV3D_TF OP: length of array with output shape must be equal to %i, but got %i instead !",
               rank, static_cast<int>(gradIShape.size()));

  const LongType bS = gradIShape[0];                 // batch size
  const LongType iD = gradIShape[indIiD];            // input depth
  const LongType iH = gradIShape[indIiD + 1];        // input height
  const LongType iW = gradIShape[indIiD + 2];        // input width
  const LongType iC = gradIShape[indIOioC];          // input channels
  const LongType oC = weightsShapeInfo[indWoC + 1];  // output channels

  // Validate in the forward direction, exactly as the op body does and exactly as deconv2d_tf's shape
  // fn does: gradO must be the conv3d output of an input of the requested shape.
  LongType trueoD, trueoH, trueoW;
  ConvolutionUtils::calcOutSizePool3D(trueoD, trueoH, trueoW, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW, iD, iH,
                                      iW, isSameMode);

  std::vector<sd::LongType> expectedGradOShape =
      ShapeUtils::composeShapeUsingDimsAndIdx(
          {bS, oC, trueoD, trueoH, trueoW, 0, indIOioC, indIiD, indIiD + 1, indIiD + 2});
  std::vector<sd::LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kD, kH, kW, iC, oC);
  REQUIRE_TRUE(shape::shapeEquals(5, expectedGradOShape.data(), shape::rank(gradOShapeInfo),
                                  shape::shapeOf(gradOShapeInfo)),
               0,
               "CUSTOM DECONV3D_TF OP: wrong shape of gradO array, basing on array with output shape expected is "
               "%s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedGradOShape).c_str(), ShapeUtils::shapeAsString(gradOShapeInfo).c_str());
  REQUIRE_TRUE(shape::shapeEquals(5, expectedWeightsShape.data(), shape::rank(weightsShapeInfo),
                                  shape::shapeOf(weightsShapeInfo)),
               0, "CUSTOM DECONV3D_TF OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(),
               ShapeUtils::shapeAsString(weightsShapeInfo).c_str());

  sd::LongType shape[5];
  shape[0] = bS;

  if (isNCDHW) {
    shape[1] = iC;
    shape[2] = iD;
    shape[3] = iH;
    shape[4] = iW;
  } else {
    shape[1] = iD;
    shape[2] = iH;
    shape[3] = iW;
    shape[4] = iC;
  }
  // The type of the product of the weights and gradO (helpers::matmulOutputType, the join every conv shape function
  // uses), then the central output rule (DataTypeAdmission.h): a join the output mask does not admit (BOOL) gives the
  // rule's floating type. Both are converted to it before the body runs; gradIShape only carries the output's shape.
  const sd::DataType outputType = sd::ops::pickOutputDataType(
      *this->getOpDescriptor(), 0,
      helpers::matmulOutputType(ArrayOptions::dataType(weightsShapeInfo), ArrayOptions::dataType(gradOShapeInfo)));
  auto ret = ConstantShapeHelper::getInstance().createShapeInfo(outputType, shape::order(gradOShapeInfo), 5, shape, 0);
  return SHAPELIST(ret);
}

}  // namespace ops
}  // namespace sd

#endif
