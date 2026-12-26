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
//  @author raver119@gmail.com
//  @author Yurii Shyrma

#include <config.h>
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_conv1d)

#include <graph/kernelspec/ConvolutionWeightAxes.h>
#include <ops/declarable/headers/convo.h>
#include <ops/declarable/DeclarableOp.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/convolution_output_type.h>
#include <ops/declarable/helpers/matmul.h>
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU) && \
    defined(__aarch64__) && !(defined(HAVE_ONEDNN) && HAVE_ONEDNN)
#include <ops/declarable/platform/mkldnn/OneDnnFastConv1d.h>
#endif

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(conv1d, 2, 1, false, 0, 5) {
  auto input = INPUT_VARIABLE(0);                               // [bS, iW, iC] (NWC) or [bS, iC, iW] (NCW)
  auto weights = INPUT_VARIABLE(1);                             // [kW, iC, oC], [oC, iC, kW], [oC, kW, iC]
  auto bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;  // [oC]

  auto output = OUTPUT_NULLIFIED(0);  // [bS, oW, oC] (NWC) or [bS, oC, oW] (NCW)sa


  LongType kW = INT_ARG(0);  // filter(kernel) width; non-positive is resolved from the weights below
  LongType sW = INT_ARG(1);                                                                          // strides width
  LongType pW = INT_ARG(2);                                                                          // paddings width
  LongType dW = INT_ARG(3);                                                                          // dilations width
  LongType paddingMode = INT_ARG(4);                                                                 // 0-VALID, 1-SAME
  /**
   * TODO: fix java -> c++ NCW/NWC conversion.
   */
  LongType isNCW = block.getIArguments()->size() > 5 ? INT_ARG(5) : 1;  // INT_ARG(4): 1-NWC, 0-NCW
  LongType originalNCW = isNCW;
  //normally nchw is 0 and 1 being passed in, we're using it as a boolean here
  //so we want it to be whether nchw is 0 or not.
  isNCW = isNCW == 0;


    LongType wFormat =
        block.getIArguments()->size() > 6 ? INT_ARG(6) : 0;  // 0 - [kW, iC, oC], 1 - [oC, iC, kW], 2 - [oC, kW, iC]
  // Non-positive kernel iArg -> the weights' kernel axis in wFormat order (kernelspec::convolutionWeightKernelAxis,
  // shared with every conv op and the central contract).
  if (kW <= 0) kW = weights->sizeAt(kernelspec::convolutionWeightKernelAxis(static_cast<int>(wFormat), 0));


  LongType bS = input->sizeAt(0);             // batch size
  LongType   iC = ConvolutionUtils::inChannels(weights->shapeInfo(), wFormat);
  LongType    iW = ConvolutionUtils::inputWidth(input->shapeInfo(), isNCW);
  LongType    oC = ConvolutionUtils::outChannels(weights->shapeInfo(), wFormat);
  
  // Calculate output width
  LongType oW;
  if (paddingMode == 1) {
    // SAME padding: output = ceil(input / stride)
    oW = (iW + sW - 1) / sW;
  } else {
    oW = ConvolutionUtils::calcOutDimConv(iW,kW,sW,pW,dW,paddingMode);
  }

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU) && \
    defined(__aarch64__) && !(defined(HAVE_ONEDNN) && HAVE_ONEDNN)
  // Wave 145: Direct ARM64 NEON 1D convolution fast path in non-oneDNN CPU builds
  // (linux-arm64-compile, linux-arm64, macosx-arm64): bypasses 4D reshape + OpenBLAS im2col+GEMM.
  if (isNCW && (paddingMode == 0 || paddingMode == 1) && wFormat >= 0 && wFormat <= 2 &&
      input->rankOf() == 3 && weights->rankOf() == 3 && output->rankOf() == 3 &&
      input->dataType() == DataType::FLOAT32 && weights->dataType() == DataType::FLOAT32 &&
      output->dataType() == DataType::FLOAT32 &&
      (bias == nullptr || bias->dataType() == DataType::FLOAT32) &&
      input->dataBuffer() != output->dataBuffer() && weights->dataBuffer() != output->dataBuffer() &&
      (bias == nullptr || bias->dataBuffer() != output->dataBuffer()) &&
      kW > 0 && sW >= 1 && dW >= 1 && bS >= 1 && iC >= 1 && iW >= 1 && oC >= 1 && oW >= 1) {
    const LongType kEff = (kW - 1) * dW + 1;
    LongType pWEff = pW;
    bool padOk = false;
    if (paddingMode == 0) {
      padOk = (pWEff >= 0 && iW + 2 * pWEff >= kEff);
    } else {
      const LongType totalPad = std::max<LongType>(0, (oW - 1) * sW + kEff - iW);
      if ((totalPad & 1) == 0) {
        pWEff = totalPad / 2;
        padOk = true;
      }
    }
    if (padOk) {
      if (bias != nullptr) {
        NDArray::preparePrimaryUse({output}, {input, weights, bias});
      } else {
        NDArray::preparePrimaryUse({output}, {input, weights});
      }
      if (sd::ops::platforms::tryRunOneDnnFast1dConvWithEpilogueF32(
              input, weights, bias, /*residual=*/nullptr, output, kW, sW, pWEff, dW,
              /*channelsFirst=*/true, static_cast<int>(wFormat),
              /*applyLeakyRelu=*/false, 0.0f, /*applyInputLeakyRelu=*/false, 0.0f)) {
        if (bias != nullptr) {
          NDArray::registerPrimaryUse({output}, {input, weights, bias});
        } else {
          NDArray::registerPrimaryUse({output}, {input, weights});
        }
        return Status::OK;
      }
    }
  }
#endif


  std::vector<LongType> reshapeForInput, reshapeForOutput;
  if (!isNCW) {
    reshapeForInput = {bS, 1, iW, iC};      // [bS, iW, iC] -> [bS, 1, iW, iC]
    reshapeForOutput = {bS, 1, oW, oC};  // [bS, oW, oC] -> [bS, 1, oW, oC]
  } else {
    reshapeForInput = {bS, iC, 1, iW};      // [bS, iC, iW] -> [bS, iC, 1, iW]
    reshapeForOutput = {bS,oC, 1, oW};  // [bS, oC, oW] -> [bS, oC, 1, oW]
  }

  auto inputReshaped = input->reshape(input->ordering(), reshapeForInput,false);
  auto outputReshaped = output->reshape(output->ordering(), reshapeForOutput, false);
  // The synthetic kH=1 axis must land at the slot wFormat's own convention puts the kernel
  // dims at (ConvolutionUtils::expectWeightsShape, shared with conv2d/conv3d/deconv2d), not
  // always prepended: for wFormat 1/2 the channel slots lead the weights shape, so blindly
  // prepending 1 relabels oC/iC as kH/kW once conv2d below reads them back out, which either
  // reads past the reshaped tensor's real extent (oC via the wFormat-0 axis convention when
  // oC > kW) or silently uses the wrong axis. wFormat is forwarded to conv2d.execute below so
  // it reads the SAME shape convention this reshape just built, for every wFormat.
  std::vector<LongType> weightsShape = ConvolutionUtils::expectWeightsShape(static_cast<int>(wFormat), 1, kW, iC, oC);
  auto weightsReshaped = weights->reshape(
      weights->ordering(),
      weightsShape,false);



  conv2d conv2d;
  Status ret = Status::OK;
  if(bias == nullptr) {
    //note this might look strange but we get a segfault otherwise.
    //this problem was actually the source of a very strange JVM hang.
    ret = conv2d.execute({inputReshaped, weightsReshaped}, {outputReshaped}, {},
                         {1, kW, 1, sW, 0, pW, 1, dW, paddingMode, originalNCW, wFormat}, {});
  } else {
    ret = conv2d.execute({inputReshaped, weightsReshaped, bias}, {outputReshaped}, {},
                         {1, kW, 1, sW, 0, pW, 1, dW, paddingMode, originalNCW, wFormat}, {});
  }

  // Only a reshape that had to copy (own DataBuffer) needs writing back; a view already wrote output.
  if (outputReshaped->getDataBuffer() != output->getDataBuffer()) output->assign(outputReshaped);

  // Every reshape wrapper is deleted: a view never frees the storage it shares, a copy owns its buffer.
  delete inputReshaped;
  delete outputReshaped;
  delete weightsReshaped;

  return ret;
}

DECLARE_SHAPE_FN(conv1d) {
  auto inputShapeInfo = inputShape->at(0);    // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  auto weightsShapeInfo = inputShape->at(1);  // [kH, kW, iC, oC], [oC, iC, kH, kW], [oC, kH, kW, iC]
  auto biasShapeInfo = block.width() > 2 ? inputShape->at(2) : nullptr;  // [oC]

  LongType wFormat =
      block.getIArguments()->size() > 6 ? INT_ARG(6) : 0;  // 0 - [kW, iC, oC], 1 - [oC, iC, kW], 2 - [oC, kW, iC]


  // Same kernel resolution as the op body: non-positive iArg -> the weights' kernel axis in wFormat order.
  LongType kW = INT_ARG(0) > 0 ? INT_ARG(0)
                               : shape::sizeAt(weightsShapeInfo, static_cast<LongType>(kernelspec::convolutionWeightKernelAxis(
                                                                     static_cast<int>(wFormat), 0)));  // kernel width
  LongType sW = INT_ARG(1);                                                                          // strides width
  LongType pW = INT_ARG(2);                                                                          // paddings width
  LongType dW = INT_ARG(3);                                                                          // dilations width
  LongType paddingMode = INT_ARG(4);                                                                 // 0-VALID, 1-SAME
  LongType isNCW = block.getIArguments()->size() > 5 ? INT_ARG(5) : 1;  // INT_ARG(4): 1-NWC, 0-NCW

  //normally nchw is 0 and 1 being passed in, we're using it as a boolean here
  //so we want it to be whether nchw is 0 or not.
  isNCW = isNCW == 0;

  const LongType rank = 3;  // 4

  LongType bS = shape::sizeAt(inputShapeInfo, 0);             // batch size
  LongType   iC = ConvolutionUtils::inChannels(weightsShapeInfo, wFormat);
  LongType    iW = ConvolutionUtils::inputWidth(inputShapeInfo, isNCW);
  LongType    oC = ConvolutionUtils::outChannels(weightsShapeInfo, wFormat);
  
  // For SAME padding, calculate output directly
  LongType oW;
  if (paddingMode == 1) {
    oW = (iW + sW - 1) / sW;
  } else {
    oW = ConvolutionUtils::calcOutDimConv(iW,kW,sW,pW,dW,paddingMode);
  }
  LongType* outputShapeInfo = nullptr;
  ALLOCATE(outputShapeInfo, block.getWorkspace(), shape::shapeInfoLength(rank), sd::LongType);

  outputShapeInfo[0] = 3;
  outputShapeInfo[1] = bS;
  if (isNCW) {
    outputShapeInfo[2] = oC;
    outputShapeInfo[3] = oW;
  } else {
    outputShapeInfo[2] = oW;
    outputShapeInfo[3] = oC;
  }

  sd::LongType * second = shape::calcStrides(shape::shapeOf(outputShapeInfo), shape::rank(outputShapeInfo));
  shape::setStride(outputShapeInfo, second);
  outputShapeInfo[2 * rank + 1] = 0;  // zero extra flags before setDataType reads it
  outputShapeInfo[2 * rank + 2] = 1;  // EWS = 1 for contiguous C-order
  shape::setOrder(outputShapeInfo, 'c');
  // conv1d reshapes and delegates to conv2d, whose im2col+GEMM path allocates its own output in
  // helpers::matmulOutputType(input, weights) (helpers/matmul.h) when the destination isn't
  // caller-supplied: the float type on an int/float pair, the wider of the two on a float/float pair.
  // Using that authority (rather than hardcoding the weights' type) widens, rather than narrows, a
  // FLOAT input paired with HALF/BFLOAT16 weights. conv1d's own DECLARE_TYPES restricts weights to
  // ALL_FLOATS, so there is no UINT8/INT8-vs-INT8 quantized pair to special-case here, and the product is floating:
  // it is the output type (convolution_output_type.h). A bias wider than it is added at its own precision by the
  // conv2d body this op runs, which rounds into the output once (convolution_compute_target.h).
  ArrayOptions::setDataType(outputShapeInfo, helpers::convolutionOutputType(*inputShape, false));
  delete[] second;
  auto outputShapeInfoConstant = CONSTANT(outputShapeInfo);
  RELEASE(outputShapeInfo, block.getWorkspace());
  return SHAPELIST(outputShapeInfoConstant);

}

DECLARE_TYPES(conv1d) {
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL, QINT8, QINT16})
      ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedInputTypes(2, {ALL_FLOATS})
      ->setAllowedOutputTypes(0, {ALL_FLOATS});
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(conv1d_bp, 3, 2, false, 0, 5) {
  auto input = INPUT_VARIABLE(0);                               // [bS, iW, iC] (NWC) or [bS, iC, iW] (NCW)
  auto weights = INPUT_VARIABLE(1);                             // [kW, iC, oC], [oC, iC, kW], [oC, kW, iC]
  auto bias = block.width() > 3 ? INPUT_VARIABLE(2) : nullptr;  // [oC]
  auto gradO = block.width() > 3 ? INPUT_VARIABLE(3)
                                 : INPUT_VARIABLE(2);  // [bS, oW, oC] (NWC) or [bS, oC, oW] (NCW), epsilon_next

  auto gradI = OUTPUT_NULLIFIED(0);                                // [bS, iW, iC] (NWC) or [bS, iC, iW] (NCW), epsilon
  auto gradW = OUTPUT_NULLIFIED(1);                                // [kW, iC, oC], [oC, iC, kW], [oC, kW, iC]
  auto gradB = block.width() > 3 ? OUTPUT_NULLIFIED(2) : nullptr;  // [oC]

  LongType sW = INT_ARG(1);                                                          // strides width
  LongType pW = INT_ARG(2);                                                          // paddings width
  LongType dW = INT_ARG(3);                                                          // dilations width
  LongType paddingMode = INT_ARG(4);                                                 // 0-VALID, 1-SAME, 2-CAUSAL
  // INT_ARG(5): 1-NWC, 0-NCW; absent means NWC, as conv1d reads it.
  LongType isNCW = block.getIArguments()->size() > 5 ? !INT_ARG(5) : 0;
  LongType wFormat =
      block.getIArguments()->size() > 6 ? INT_ARG(6) : 0;  // 0 - [kW, iC, oC], 1 - [oC, iC, kW], 2 - [oC, kW, iC]
  // Non-positive kernel iArg -> the weights' kernel axis in wFormat order (kernelspec::convolutionWeightKernelAxis).
  LongType kW = INT_ARG(0) > 0 ? INT_ARG(0)
                               : weights->sizeAt(kernelspec::convolutionWeightKernelAxis(static_cast<int>(wFormat), 0));

  const LongType rank = 3;
  REQUIRE_TRUE(input->rankOf() == rank, 0,
               "CUSTOM CONV1D_BP OP: rank of input array must be equal to %i, but got %i instead !", rank,
               input->rankOf());
  REQUIRE_TRUE(weights->rankOf() == rank, 0,
               "CUSTOM CONV1D_BP OP: rank of weights array must be equal to %i, but got %i instead !", rank,
               weights->rankOf());

  LongType indIOioC, indIiW, indWoC(0 == wFormat ? 2 : 0);
  if (!isNCW) {
    indIOioC = 2;
    indIiW = 1;
  } else {
    indIOioC = 1;
    indIiW = 2;
  }

  const LongType bS = input->sizeAt(0);         // batch size
  const LongType iW = input->sizeAt(indIiW);    // input width
  const LongType iC = input->sizeAt(indIOioC);  // input channels
  const LongType oC = weights->sizeAt(indWoC);  // output channels

  LongType trueoH, trueoW;  // true output height, width
  ConvolutionUtils::calcOutSizePool2D(trueoH, trueoW, 1, kW, 1, sW, 0, pW, 1, dW, 1, iW, paddingMode);
  std::vector<LongType> expectedGradOShape =
      ShapeUtils::composeShapeUsingDimsAndIdx({bS, oC, trueoW, 0, indIOioC, indIiW});
  std::vector<LongType> expectedWeightsShape =
      0 == wFormat ? std::vector<LongType>({kW, iC, oC})
                   : (1 == wFormat ? std::vector<LongType>({oC, iC, kW}) : std::vector<LongType>({oC, kW, iC}));
  REQUIRE_TRUE(weights->isSameShape(expectedWeightsShape), 0,
               "CUSTOM CONV1D_BP OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(), ShapeUtils::shapeAsString(weights).c_str());
  if (bias)
  REQUIRE_TRUE(bias->rankOf() <= 2 && oC == bias->lengthOf(), 0,
               "CUSTOM CONV1D_BP OP: wrong shape of array with biases, expected rank, length: <=2, %i, but got %i, "
               "%i instead !",
               oC, bias->rankOf(), bias->lengthOf());


  std::vector<LongType> reshapeForInput, reshapeForGradO;
  if (!isNCW) {
    if(!gradO->isScalar()) {
      reshapeForGradO = {gradO->sizeAt(0), 1, gradO->sizeAt(1), gradO->sizeAt(2)};  // [bS, oW, oC] -> [bS, 1, oW, oC]
      reshapeForInput = {input->sizeAt(0), 1, input->sizeAt(1), input->sizeAt(2)};  // [bS, iW, iC] -> [bS, 1, iW, iC]
    } else {
      reshapeForGradO = {input->sizeAt(0),  input->sizeAt(1), input->sizeAt(2),1};  // [bS, oW, oC] -> [bS, 1, oW, oC]
      reshapeForInput = {input->sizeAt(0),  input->sizeAt(1), input->sizeAt(2),1};  // [bS, iW, iC] -> [bS, 1, iW, iC]

    }
  } else {
    if (!gradO->isScalar()) {
      reshapeForGradO = {gradO->sizeAt(0), gradO->sizeAt(1), 1, gradO->sizeAt(2)};  // [bS, oC, oW] -> [bS, oC, 1, oW]
      reshapeForInput = {input->sizeAt(0), input->sizeAt(1), 1, input->sizeAt(2)};  // [bS, iC, iW] -> [bS, iC, 1, iW]
    } else {
      reshapeForGradO = {input->sizeAt(0), 1, input->sizeAt(1), input->sizeAt(2)};  // [bS, oW, oC] -> [bS, 1, oW, oC]
      reshapeForInput = {input->sizeAt(0), 1, input->sizeAt(1), input->sizeAt(2)};  // [bS, iW, iC] -> [bS, 1, iW, iC]
    }
  }

  auto inputReshaped = input->reshape(input->ordering(), reshapeForInput,false);
  auto gradIReshaped = !gradO->isScalar() ? gradI->reshape(gradI->ordering(), reshapeForInput, false) : gradI;
  auto gradOReshaped = !gradO->isScalar() ?gradO->reshape(gradO->ordering(), reshapeForGradO,false) : gradO;
  // Same per-wFormat kH=1 insertion as conv1d's forward reshape above (ConvolutionUtils::
  // expectWeightsShape): conv2dBP.execute below is already given the real wFormat (unlike
  // the forward call before this fix), so the reshaped weights/gradW must actually be in
  // that convention, not always [1, dim0, dim1, dim2].
  std::vector<LongType> weightsShape = ConvolutionUtils::expectWeightsShape(static_cast<int>(wFormat), 1, kW, iC, oC);

  auto weightsReshaped = weights->reshape(
      weights->ordering(),
      weightsShape,false);
  auto gradWReshaped =
      !gradO->isScalar() ?gradW->reshape(gradW->ordering(), weightsShape,
                                                      false) : gradW;
  Status ret = Status::OK;

  conv2d_bp conv2dBP;
  if(bias == nullptr) {
    if(gradO->isScalar()) {
      gradIReshaped->assign(gradO);
      gradWReshaped->assign(gradO);
    } else {
      std::vector<NDArray *> inputs = {inputReshaped, weightsReshaped, gradOReshaped};
      std::vector<NDArray *> outputs = {gradIReshaped, gradWReshaped};
      //note this might look strange but we get a segfault otherwise.
      //this problem was actually the source of a very strange JVM hang.
      ret = conv2dBP.execute(inputs,
                             outputs, {},
                             {1, kW, 1, sW, 0, pW, 1, dW, paddingMode, !isNCW, wFormat}, {});

    }


  } else {
    if(gradO->isScalar()) {
      gradIReshaped->assign(gradO);
      gradWReshaped->assign(gradO);
      gradB->assign(gradO);
    } else {
      std::vector<NDArray *> inputs = {inputReshaped, weightsReshaped,bias, gradOReshaped};
      std::vector<NDArray *> outputs = {gradIReshaped, gradWReshaped, gradB};

      ret = conv2dBP.execute(inputs,
                             outputs, {},
                             {1, kW, 1, sW, 0, pW, 1, dW, paddingMode, !isNCW, wFormat}, {});
    }

  }

  // A reshape that could not be a view is a dense copy with its own DataBuffer; write it back. Tell
  // them apart by DataBuffer identity, never by buffer(): on CUDA it is null for device-only arrays
  // during graph execution (a copy would compare equal and the gradient would be dropped) and
  // otherwise allocates and syncs a host copy.
  if (gradIReshaped->getDataBuffer() != gradI->getDataBuffer()) gradI->assign(gradIReshaped);
  if (gradWReshaped->getDataBuffer() != gradW->getDataBuffer()) gradW->assign(gradWReshaped);

  // Every reshape wrapper is deleted: a view never frees the storage it shares, a copy owns its buffer.
  delete inputReshaped;
  delete weightsReshaped;
  if (gradIReshaped != gradI) delete gradIReshaped;
  if (gradOReshaped != gradO) delete gradOReshaped;
  if (gradWReshaped != gradW) delete gradWReshaped;

  return ret;
}

DECLARE_SHAPE_FN(conv1d_bp) {
  auto inputShapeInfo = inputShape->at(0);    // [bS, iW, iC] (NWC) or [bS, iC, iW] (NCW)
  auto weightsShapeInfo = inputShape->at(1);  // [kW, iC, oC], [oC, iC, kW], [oC, kW, iC]
  LongType const* biasShapeInfo = block.width() > 3 ? inputShape->at(2) : nullptr;  // [oC]
  LongType const* gradOShapeInfo =
      block.width() > 3 ? inputShape->at(3)
                        : inputShape->at(2);  // [bS, oW, oC] (NWC) or [bS, oC, oW] (NCW), epsilon_next

  const LongType rank = 3;
  REQUIRE_TRUE(inputShapeInfo[0] == rank, 0,
               "CUSTOM CONV1D_BP OP: rank of input array must be equal to %i, but got %i instead !", rank,
               inputShapeInfo[0]);
  REQUIRE_TRUE(weightsShapeInfo[0] == rank, 0,
               "CUSTOM CONV1D_BP OP: rank of weights array must be equal to %i, but got %i instead !", rank,
               weightsShapeInfo[0]);

  LongType sW = INT_ARG(1);                                                                          // strides width
  LongType pW = INT_ARG(2);                                                                          // paddings width
  LongType dW = INT_ARG(3);                                                                          // dilations width
  LongType paddingMode = INT_ARG(4);                                                                 // 0-VALID, 1-SAME
  // INT_ARG(5): 1-NWC, 0-NCW; absent means NWC, as conv1d reads it.
  LongType isNCW = block.getIArguments()->size() > 5 ? !INT_ARG(5) : 0;
  LongType wFormat =
      block.getIArguments()->size() > 6 ? INT_ARG(6) : 0;  // 0 - [kW, iC, oC], 1 - [oC, iC, kW], 2 - [oC, kW, iC]
  // Same kernel resolution as the op body: non-positive iArg -> the weights' kernel axis in wFormat order.
  LongType kW = INT_ARG(0) > 0 ? INT_ARG(0)
                               : shape::sizeAt(weightsShapeInfo, static_cast<LongType>(kernelspec::convolutionWeightKernelAxis(
                                                                     static_cast<int>(wFormat), 0)));  // kernel width

  LongType indIOioC, indIiW, indWoC(0 == wFormat ? 2 : 0);
  if (!isNCW) {
    indIOioC = 2;
    indIiW = 1;
  } else {
    indIOioC = 1;
    indIiW = 2;
  }

  const LongType bS = inputShapeInfo[1];             // batch size
  const LongType iW = inputShapeInfo[indIiW + 1];    // input width
  const LongType iC = inputShapeInfo[indIOioC + 1];  // input channels
  const LongType oC = weightsShapeInfo[indWoC + 1];  // output channels

  LongType trueoH, trueoW;  // true output height, width
  ConvolutionUtils::calcOutSizePool2D(trueoH, trueoW, 1, kW, 1, sW, 0, pW, 1, dW, 1, iW, paddingMode);

  std::vector<LongType> expectedGradOShape =
      ShapeUtils::composeShapeUsingDimsAndIdx({bS, oC, trueoW, 0, indIOioC, indIiW});
  std::vector<LongType> expectedWeightsShape =
      0 == wFormat ? std::vector<LongType>({kW, iC, oC})
                   : (1 == wFormat ? std::vector<LongType>({oC, iC, kW}) : std::vector<LongType>({oC, kW, iC}));
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(weightsShapeInfo, expectedWeightsShape), 0,
               "CUSTOM CONV1D_BP OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(),
               ShapeUtils::shapeAsString(weightsShapeInfo).c_str());
  if (biasShapeInfo)
  REQUIRE_TRUE(biasShapeInfo[0] <= 2 && oC == shape::length(biasShapeInfo), 0,
               "CUSTOM CONV1D_BP OP: wrong shape of array with biases, expected rank, length: <=2, %i, but got %i, "
               "%i instead !",
               oC, biasShapeInfo[0], shape::length(biasShapeInfo));

  auto gradIshapeInfo = ShapeBuilders::copyShapeInfoAndType(inputShapeInfo, gradOShapeInfo, false, block.getWorkspace());
  auto gradWshapeInfo =
      ShapeBuilders::copyShapeInfoAndType(weightsShapeInfo, gradOShapeInfo, false, block.getWorkspace());

  auto gradIResult = CONSTANT(gradIshapeInfo);
  auto gradWResult = CONSTANT(gradWshapeInfo);
  delete[] gradIshapeInfo;
  delete[] gradWshapeInfo;

  if (biasShapeInfo) {
    auto gradBshapeInfo =
        ShapeBuilders::copyShapeInfoAndType(biasShapeInfo, gradOShapeInfo, false, block.getWorkspace());
    auto gradBResult = CONSTANT(gradBshapeInfo);
    delete[] gradBshapeInfo;
    return SHAPELIST(gradIResult, gradWResult, gradBResult);
  }

  return SHAPELIST(gradIResult, gradWResult);
}

DECLARE_TYPES(conv1d_bp) {
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | (OP_TRAIT_BACKWARD));
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL, QINT8, QINT16})
      ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedInputTypes(2, {ALL_FLOATS})
      ->setAllowedInputTypes(3, {ALL_FLOATS})
      ->setAllowedOutputTypes(0, {ALL_FLOATS})
      ->setAllowedOutputTypes(1, {ALL_FLOATS});
}

}  // namespace ops
}  // namespace sd

#endif
