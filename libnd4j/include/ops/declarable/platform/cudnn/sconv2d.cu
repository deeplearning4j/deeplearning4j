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
// @author Adam Gibson
//
// cuDNN separable convolution forward: depthwise stage (groupCount = iC, mC = 1) then, when weightsPoint is given, a
// 1x1 pointwise stage; bias is added after the last stage, exactly like native ConvolutionUtils::sconv2d.
//
// No sconv2d_bp helper: the former IMPL was the native sconv2d_bp body (ConvolutionUtils::sconv2d + conv2dBP +
// depthwiseConv2dBP) with no cuDNN call, so it could never be faster than native - and it missed the native
// gradIDepth->nullify() before conv2dBP's accumulating col2im.
//

#include <ops/declarable/helpers/convolutions.h>

#include "cudnnUtils.h"

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////////
// One cuDNN convolution stage: output = conv(input, weights) [+ bias].
// input/output keep their real strides; weights is a 'c' {oC, iC / groupCount, kH, kW} buffer built by the IMPL;
// bias (dense, CHECK) is broadcast through a {1, oC, 1, 1} descriptor.
static void sconv2dStageCUDNN(const LaunchContext* context, NDArray* input, NDArray* weights, NDArray* bias,
                              NDArray* output, const int groupCount, const LongType sH, const LongType sW,
                              const LongType pH, const LongType pW, const LongType dH, const LongType dW,
                              const bool isNCHW) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  // input / output descriptors: real strides, cuDNN dimension order N, C, H, W
  const std::vector<int> dataAxes = cudnnChannelFirstAxes(4, isNCHW);
  CudnnTensor x, z;
  setCudnnTensorFromArray(x, cudnnDataType(input->dataType()), *input, dataAxes);
  setCudnnTensorFromArray(z, cudnnDataType(output->dataType()), *output, dataAxes);

  FilterDesc w;
  w.set4D(cudnnDataType(weights->dataType()), CUDNN_TENSOR_NCHW, weights->sizeAt(0), weights->sizeAt(1),
          weights->sizeAt(2), weights->sizeAt(3));

  ConvolutionDesc conv;
  conv.set2D(pH, pW, sH, sW, dH, dW, CUDNN_CROSS_CORRELATION, cudnnConvComputeType(output->dataType()));
  setCudnnConvMathType(conv);
  if (groupCount > 1)
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetConvolutionGroupCount),
                            cudnnSetConvolutionGroupCount(conv, groupCount));

  const cudnnConvolutionFwdAlgo_t algo = cudnnConvForwardAlgo(*handle, x, w, conv, z);

  PointersManager manager(context, __func__);
  size_t wsSize;
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetConvolutionForwardWorkspaceSize),
                          cudnnGetConvolutionForwardWorkspaceSize(*handle, x, w, conv, z, algo, &wsSize));
  void* wsData = manager.allocateDevMem(wsSize);

  // float scaling factors for HALF/FLOAT data, double for DOUBLE data
  static const float alpha32(1), beta32(0);
  static const double alpha64(1), beta64(0);
  const void* alpha =
      output->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&alpha32) : reinterpret_cast<const void*>(&alpha64);
  const void* beta =
      output->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&beta32) : reinterpret_cast<const void*>(&beta64);

  NDArray::prepareSpecialUse({output}, {input, weights, bias});

  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnConvolutionForward),
      cudnnConvolutionForward(*handle, alpha, x, input->specialBuffer(), w, weights->specialBuffer(), conv, algo,
                              wsData, wsSize, beta, z, output->specialBuffer()));

  if (bias != nullptr) {
    CudnnTensor b;
    b.set4D(CUDNN_TENSOR_NCHW, cudnnDataType(bias->dataType()), 1, bias->lengthOf(), 1, 1);
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnAddTensor), cudnnAddTensor(*handle, alpha, b, bias->specialBuffer(), alpha,
                                                                      z, output->specialBuffer()));
  }

  NDArray::registerSpecialUse({output}, {input, weights, bias});
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(sconv2d, ENGINE_CUDA) {
  NDArray* input = INPUT_VARIABLE(0);         // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  NDArray* weightsDepth = INPUT_VARIABLE(1);  // [kH, kW, iC, mC], [mC, iC, kH, kW], [mC, kH, kW, iC]
  NDArray* weightsPoint = nullptr;            // [1, 1, iC*mC, oC], [oC, iC*mC, 1, 1], [oC, 1, 1, iC*mC]
  NDArray* bias = nullptr;                    // [oC], if weightsPoint=nullptr then oC = iC*mC

  NDArray* output = OUTPUT_VARIABLE(0);  // [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCHW)

  if (block.width() == 3) {
    if ((INPUT_VARIABLE(2))->rankOf() == 4)
      weightsPoint = INPUT_VARIABLE(2);
    else
      bias = INPUT_VARIABLE(2);
  } else if (block.width() == 4) {
    weightsPoint = INPUT_VARIABLE(2);
    bias = INPUT_VARIABLE(3);
  }

  LongType kH = INT_ARG(0);
  LongType kW = INT_ARG(1);
  LongType sH = INT_ARG(2);
  LongType sW = INT_ARG(3);
  LongType pH = INT_ARG(4);
  LongType pW = INT_ARG(5);
  LongType dH = INT_ARG(6);
  LongType dW = INT_ARG(7);
  int isSameMode = INT_ARG(8);
  int isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : 1;
  int wFormat = block.getIArguments()->size() > 10 ? INT_ARG(10) : 0;

  LongType bS, iC, iH, iW, mC, oC, oH, oW;
  LongType indIOioC, indIiH, indWmC, indWiC, indWkH, indOoH;
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, wFormat, *input, *output, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                             indIiH, indWiC, indWmC, indWkH, indOoH);
  mC = weightsDepth->sizeAt(indWmC);

  std::vector<LongType> expectedWeightsDShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, iC, mC);
  REQUIRE_TRUE(weightsDepth->isSameShape(expectedWeightsDShape), 0,
               "SCONV2D CUDNN OP: wrong shape of weightsDepth array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsDShape).c_str(),
               ShapeUtils::shapeAsString(weightsDepth).c_str());
  if (weightsPoint) {
    std::vector<LongType> expectedWeightsPShape = ConvolutionUtils::expectWeightsShape(wFormat, 1, 1, iC * mC, oC);
    REQUIRE_TRUE(weightsPoint->isSameShape(expectedWeightsPShape), 0,
                 "SCONV2D CUDNN OP: wrong shape of weightsPoint array, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString(expectedWeightsPShape).c_str(),
                 ShapeUtils::shapeAsString(weightsPoint).c_str());
  }
  if (bias)
    REQUIRE_TRUE(oC == bias->lengthOf(), 0,
                 "SCONV2D CUDNN OP: length of bias array must be equal to outChannels, but got %i instead",
                 bias->lengthOf());

  ConvolutionUtils::calcPadding2D(pH, pW, oH, oW, iH, iW, kH, kW, sH, sW, dH, dW, isSameMode);

  // depthwise filter for groupCount = iC: 'c' {iC*mC, 1, kH, kW} == {iC, mC, kH, kW} since mC == 1 (CHECK)
  std::vector<LongType> wDPermut;
  if (0 == wFormat)
    wDPermut = {2, 3, 0, 1};  // [kH, kW, iC, mC] -> [iC, mC, kH, kW]
  else if (1 == wFormat)
    wDPermut = {1, 0, 2, 3};  // [mC, iC, kH, kW] -> [iC, mC, kH, kW]
  else
    wDPermut = {3, 0, 1, 2};  // [mC, kH, kW, iC] -> [iC, mC, kH, kW]
  std::vector<LongType> wDShape = {iC, mC, kH, kW};
  NDArray newWeightsDepth('c', wDShape, weightsDepth->dataType(), weightsDepth->getContext());
  {
    NDArray* permuted = weightsDepth->permute(wDPermut, false, false);
    newWeightsDepth.assign(permuted);
    delete permuted;
  }

  // in SAME mode cuDNN has no asymmetric (larger bottom/right) padding: pad the input explicitly when native would
  std::unique_ptr<NDArray> tmpInput = {};
  NDArray* depthInput = input;
  if (isSameMode == 1) {
    auto ret = checkConv2dCUDNNPadAsymmetric(input, nullptr, iH, iW, oH, oW, kH, kW, sH, sW, pH, pW, dH, dW, isNCHW);
    tmpInput = std::move(std::get<0>(ret));
    if (tmpInput) depthInput = tmpInput.get();
  }

  auto* context = block.launchContext();
  if (weightsPoint == nullptr) {
    // depthwise only: oC = iC*mC, bias added to the depthwise output (native: depthwiseConv2d with bias)
    sconv2dStageCUDNN(context, depthInput, &newWeightsDepth, bias, output, static_cast<int>(iC), sH, sW, pH, pW, dH,
                      dW, isNCHW);
  } else {
    std::vector<LongType> depthShape = isNCHW ? std::vector<LongType>({bS, iC * mC, oH, oW})
                                              : std::vector<LongType>({bS, oH, oW, iC * mC});
    NDArray depthOut('c', depthShape, output->dataType(), context);
    sconv2dStageCUDNN(context, depthInput, &newWeightsDepth, nullptr, &depthOut, static_cast<int>(iC), sH, sW, pH,
                      pW, dH, dW, isNCHW);

    // pointwise filter: 'c' {oC, iC*mC, 1, 1}
    std::vector<LongType> wPPermut;
    if (0 == wFormat)
      wPPermut = {3, 2, 0, 1};  // [1, 1, iC*mC, oC] -> [oC, iC*mC, 1, 1]
    else if (1 == wFormat)
      wPPermut = {0, 1, 2, 3};  // [oC, iC*mC, 1, 1]
    else
      wPPermut = {0, 3, 1, 2};  // [oC, 1, 1, iC*mC] -> [oC, iC*mC, 1, 1]
    std::vector<LongType> wPShape = {oC, iC * mC, 1, 1};
    NDArray newWeightsPoint('c', wPShape, weightsPoint->dataType(), weightsPoint->getContext());
    {
      NDArray* permuted = weightsPoint->permute(wPPermut, false, false);
      newWeightsPoint.assign(permuted);
      delete permuted;
    }

    // 1x1, stride 1, no padding: oH = iH, oW = iW of this stage
    sconv2dStageCUDNN(context, &depthOut, &newWeightsPoint, bias, output, 1, 1, 1, 0, 0, 1, 1, isNCHW);
  }

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// Admitted: rank-4 input/weights, paddingMode VALID or SAME, mC == 1 (cuDNN grouped conv with groupCount == iC),
// iC > 1 (native routes iC == 1 to plain conv2d, which the conv2d helper serves), one dtype in {HALF, FLOAT32, DOUBLE}
// across input/output/weights/bias, representable strides on input/output, dense bias ({1, oC, 1, 1} descriptor).
PLATFORM_CHECK(sconv2d, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto weightsDepth = INPUT_VARIABLE(1);
  NDArray* weightsPoint = nullptr;
  NDArray* bias = nullptr;

  if (block.width() == 3) {
    if ((INPUT_VARIABLE(2))->rankOf() == 4)
      weightsPoint = INPUT_VARIABLE(2);
    else
      bias = INPUT_VARIABLE(2);
  } else if (block.width() == 4) {
    weightsPoint = INPUT_VARIABLE(2);
    bias = INPUT_VARIABLE(3);
  }

  auto output = OUTPUT_VARIABLE(0);

  const int paddingMode = INT_ARG(8);  // 0-VALID, 1-SAME, 2-CAUSAL
  const int isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : 1;
  const int wFormat = block.getIArguments()->size() > 10 ? INT_ARG(10) : 0;

  const bool ranksOk = input->rankOf() == 4 && weightsDepth->rankOf() == 4 &&
                       (weightsPoint == nullptr || weightsPoint->rankOf() == 4) && output->rankOf() == 4;
  const LongType iC = ranksOk ? input->sizeAt(isNCHW ? 1 : 3) : 0;
  const LongType mC = ranksOk ? weightsDepth->sizeAt(wFormat == 0 ? 3 : 0) : 0;

  Requirements req("CUDNN SCONV2D OP");
  req.expectNotEq(makeInfoVariable(paddingMode, "paddingMode"), 2) &&
      req.expectTrue(makeInfoVariable(ranksOk, "RANK_4_INPUT_WEIGHTS_OUTPUT")) &&
      req.expectEq(makeInfoVariable(mC, "channel multiplier (mC)"), 1) &&
      req.expectNotEq(makeInfoVariable(iC, "input channels (iC)"), 1) &&
      req.expectTrue(makeInfoVariable(convCudnnOperandsUsable({input, output, weightsDepth, weightsPoint}, {bias}),
                                      "CUDNN_OPERANDS"),
                     "one dtype in {HALF, FLOAT32, DOUBLE}, non-empty, representable strides, dense bias");

  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
