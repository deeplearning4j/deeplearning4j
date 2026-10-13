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
// cuDNN deconv2d (transposed convolution). The deconv is the backward-data pass of the forward cross-correlation whose
// input is the deconv output (oC channels) and whose output is the deconv input (iC channels), filter {K = iC, C = oC,
// kH, kW}. deconv2d_bp: gradI = forward conv of gradO, gradW = backward-filter with x = gradO and dy = input,
// gradB = backward-bias over gradO - the same decomposition native deconv2d_bp uses (conv2d + im2col/tensorDot).
//

#include <ops/declarable/helpers/convolutions.h>

#include "cudnnUtils.h"

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////////
static void deconv2dCUDNN(const LaunchContext* context, NDArray* input, NDArray* weights, NDArray* bias,
                          NDArray* output, const LongType kH, const LongType kW, const LongType sH, const LongType sW,
                          const LongType pH, const LongType pW, const LongType dH, const LongType dW,
                          const bool isNCHW, const int wFormat) {
  // input  [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  // weights: dense {iC, oC, kH, kW} (NCHW filter) or {iC, kH, kW, oC} (NHWC filter), see the IMPL
  // output [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCHW)

  LongType bS, iC, iH, iW, oC, oH, oW;
  LongType indIOioC, indIiH, indWoC, indWiC, indWkH, indOoH;
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, wFormat, *input, *output, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                             indIiH, indWoC, indWiC, indWkH, indOoH);

  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const cudnnTensorFormat_t format = isNCHW ? CUDNN_TENSOR_NCHW : CUDNN_TENSOR_NHWC;
  const cudnnTensorFormat_t formatW = 0 == wFormat ? format : (1 == wFormat ? CUDNN_TENSOR_NCHW : CUDNN_TENSOR_NHWC);

  // input plays dy, output plays dx: real strides, cuDNN dimension order N, C, H, W
  const std::vector<int> dataAxes = cudnnChannelFirstAxes(4, isNCHW);
  CudnnTensor x, z;
  setCudnnTensorFromArray(x, cudnnDataType(input->dataType()), *input, dataAxes);
  setCudnnTensorFromArray(z, cudnnDataType(output->dataType()), *output, dataAxes);

  FilterDesc w;
  w.set4D(cudnnDataType(weights->dataType()), formatW, iC, oC, kH, kW);

  ConvolutionDesc conv;
  conv.set2D(pH, pW, sH, sW, dH, dW, CUDNN_CROSS_CORRELATION, cudnnConvComputeType(output->dataType()));
  setCudnnConvMathType(conv);

  const cudnnConvolutionBwdDataAlgo_t algo = cudnnConvBackwardDataAlgo(*handle, w, x, conv, z);

  PointersManager manager(context, __func__);
  size_t wsSize;
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetConvolutionBackwardDataWorkspaceSize),
                          cudnnGetConvolutionBackwardDataWorkspaceSize(*handle, w, x, conv, z, algo, &wsSize));
  void* wsData = manager.allocateDevMem(wsSize);

  // float scaling factors for HALF/FLOAT data, double for DOUBLE data
  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;
  const void* alpha =
      output->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&alpha32) : reinterpret_cast<const void*>(&alpha64);
  const void* beta =
      output->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&beta32) : reinterpret_cast<const void*>(&beta64);

  NDArray::prepareSpecialUse({output}, {input, weights, bias});

  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnConvolutionBackwardData),
                          cudnnConvolutionBackwardData(*handle, alpha, w, weights->specialBuffer(), x,
                                                       input->specialBuffer(), conv, algo, wsData, wsSize, beta, z,
                                                       output->specialBuffer()));

  if (bias != nullptr) {
    CudnnTensor b;
    b.set4D(CUDNN_TENSOR_NCHW, cudnnDataType(bias->dataType()), 1, oC, 1, 1);
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnAddTensor),
                            cudnnAddTensor(*handle, alpha, b, bias->specialBuffer(), alpha, z,
                                           output->specialBuffer()));
  }

  NDArray::registerSpecialUse({output}, {input, weights, bias});
}

//////////////////////////////////////////////////////////////////////////
static void deconv2dBpCUDNN(const LaunchContext* context, NDArray* input, NDArray* weights, NDArray* gradO,
                            NDArray* gradI, NDArray* gradW, NDArray* gradB, const LongType kH, const LongType kW,
                            const LongType sH, const LongType sW, const LongType pH, const LongType pW,
                            const LongType dH, const LongType dW, const bool isNCHW, const int wFormat) {
  LongType bS, iC, iH, iW, oC, oH, oW;
  LongType indIOioC, indIiH, indWoC, indWiC, indWkH, indOoH;
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, wFormat, *input, *gradO, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                             indIiH, indWoC, indWiC, indWkH, indOoH);

  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const cudnnTensorFormat_t format = isNCHW ? CUDNN_TENSOR_NCHW : CUDNN_TENSOR_NHWC;
  const cudnnTensorFormat_t formatW = 0 == wFormat ? format : (1 == wFormat ? CUDNN_TENSOR_NCHW : CUDNN_TENSOR_NHWC);

  PointersManager manager(context, __func__);

  // input, gradO and gradI descriptors: real strides, cuDNN dimension order N, C, H, W
  const std::vector<int> dataAxes = cudnnChannelFirstAxes(4, isNCHW);
  CudnnTensor x, dz, dx;
  setCudnnTensorFromArray(x, cudnnDataType(input->dataType()), *input, dataAxes);
  setCudnnTensorFromArray(dz, cudnnDataType(gradO->dataType()), *gradO, dataAxes);
  setCudnnTensorFromArray(dx, cudnnDataType(gradI->dataType()), *gradI, dataAxes);

  FilterDesc w, dw;
  w.set4D(cudnnDataType(weights->dataType()), formatW, iC, oC, kH, kW);
  dw.set4D(cudnnDataType(gradW->dataType()), formatW, iC, oC, kH, kW);

  ConvolutionDesc conv;
  conv.set2D(pH, pW, sH, sW, dH, dW, CUDNN_CROSS_CORRELATION, cudnnConvComputeType(gradO->dataType()));
  setCudnnConvMathType(conv);

  // gradI = forward conv of gradO (x = dz, y = dx); gradW = backward filter with x = dz, dy = input
  const cudnnConvolutionFwdAlgo_t algoFwd = cudnnConvForwardAlgo(*handle, dz, w, conv, dx);
  const cudnnConvolutionBwdFilterAlgo_t algoFilter = cudnnConvBackwardFilterAlgo(*handle, dz, x, conv, dw);

  size_t wsFwdSize;
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetConvolutionForwardWorkspaceSize),
                          cudnnGetConvolutionForwardWorkspaceSize(*handle, dz, w, conv, dx, algoFwd, &wsFwdSize));
  void* wsFwdData = manager.allocateDevMem(wsFwdSize);

  size_t wsFilterSize;
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnGetConvolutionBackwardFilterWorkspaceSize),
      cudnnGetConvolutionBackwardFilterWorkspaceSize(*handle, dz, x, conv, dw, algoFilter, &wsFilterSize));
  void* wsFilterData = manager.allocateDevMem(wsFilterSize);

  // float scaling factors for HALF/FLOAT data, double for DOUBLE data
  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;
  const void* alpha =
      gradO->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&alpha32) : reinterpret_cast<const void*>(&alpha64);
  const void* beta =
      gradO->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&beta32) : reinterpret_cast<const void*>(&beta64);

  NDArray::prepareSpecialUse({gradI, gradW, gradB}, {input, weights, gradO});

  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnConvolutionForward),
                          cudnnConvolutionForward(*handle, alpha, dz, gradO->specialBuffer(), w,
                                                  weights->specialBuffer(), conv, algoFwd, wsFwdData, wsFwdSize, beta,
                                                  dx, gradI->specialBuffer()));

  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnConvolutionBackwardFilter),
                          cudnnConvolutionBackwardFilter(*handle, alpha, dz, gradO->specialBuffer(), x,
                                                         input->specialBuffer(), conv, algoFilter, wsFilterData,
                                                         wsFilterSize, beta, dw, gradW->specialBuffer()));

  if (gradB != nullptr) {
    CudnnTensor db;
    db.set4D(CUDNN_TENSOR_NCHW, cudnnDataType(gradB->dataType()), 1, oC, 1, 1);
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnConvolutionBackwardBias),
        cudnnConvolutionBackwardBias(*handle, alpha, dz, gradO->specialBuffer(), beta, db, gradB->specialBuffer()));
  }

  NDArray::registerSpecialUse({gradI, gradW, gradB}, {input, weights, gradO});
}

//////////////////////////////////////////////////////////////////////////
// Shared CHECK body for deconv2d / deconv2d_bp. `outSpatial` is the deconv output (output or gradO).
// Admitted: rank-4 operands; VALID or SAME; wFormat 0 (repacked) or a wFormat whose filter layout matches the data
// layout; one dtype; strided data operands; dense filters and bias/gradB; and padding such that the forward conv
// with symmetric padding maps the deconv output extent exactly back to the deconv input extent (cudnnDeconvExtentMatches).
static bool deconv2dCudnnShapeOk(sd::graph::Context& block, NDArray* input, NDArray* weights, NDArray* outSpatial,
                                 const bool isNCHW, const int paddingMode) {
  if (input->rankOf() != 4 || weights->rankOf() != 4 || outSpatial->rankOf() != 4) return false;
  const LongType kH = INT_ARG(0) > 0 ? INT_ARG(0) : static_cast<LongType>(weights->sizeAt(0));
  const LongType kW = INT_ARG(1) > 0 ? INT_ARG(1) : static_cast<LongType>(weights->sizeAt(1));
  const LongType sH = INT_ARG(2), sW = INT_ARG(3);
  LongType pH = INT_ARG(4), pW = INT_ARG(5);
  const LongType dH = INT_ARG(6), dW = INT_ARG(7);
  const int indH = isNCHW ? 2 : 1;
  const LongType iH = input->sizeAt(indH), iW = input->sizeAt(indH + 1);
  const LongType oH = outSpatial->sizeAt(indH), oW = outSpatial->sizeAt(indH + 1);
  if (paddingMode) ConvolutionUtils::calcPaddingDeconv2D(pH, pW, oH, oW, iH, iW, kH, kW, sH, sW, dH, dW);
  return cudnnDeconvExtentMatches(iH, oH, kH, sH, pH, dH) && cudnnDeconvExtentMatches(iW, oW, kW, sW, pW, dW);
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(deconv2d, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
  auto output = OUTPUT_VARIABLE(0);

  LongType kH = INT_ARG(0) > 0 ? INT_ARG(0) : static_cast<LongType>(weights->sizeAt(0));
  LongType kW = INT_ARG(1) > 0 ? INT_ARG(1) : static_cast<LongType>(weights->sizeAt(1));
  LongType sH = INT_ARG(2);
  LongType sW = INT_ARG(3);
  LongType pH = INT_ARG(4);
  LongType pW = INT_ARG(5);
  LongType dH = INT_ARG(6);
  LongType dW = INT_ARG(7);
  int paddingMode = INT_ARG(8);
  int isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : 1;
  int wFormat = block.getIArguments()->size() > 10 ? INT_ARG(10) : 0;

  LongType bS, iC, iH, iW, oC, oH, oW;
  LongType indIOioC, indIiH, indWoC, indWiC, indWkH, indOoH;
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, wFormat, *input, *output, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                             indIiH, indWoC, indWiC, indWkH, indOoH);

  std::vector<LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, oC, iC);
  REQUIRE_TRUE(weights->isSameShape(expectedWeightsShape), 0,
               "DECONV2D CUDNN OP: wrong shape of weights array, expected is %s, but got %s instead!",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(), ShapeUtils::shapeAsString(weights).c_str());
  if (bias)
    REQUIRE_TRUE(bias->rankOf() <= 2 && oC == bias->lengthOf(), 0,
                 "DECONV2D CUDNN OP: wrong shape of array with biases, expected rank, length: <=2, %i, but got %i, %i "
                 "instead !",
                 oC, bias->rankOf(), bias->lengthOf());

  // same padding as native deconv2d
  if (paddingMode) ConvolutionUtils::calcPaddingDeconv2D(pH, pW, oH, oW, iH, iW, kH, kW, sH, sW, dH, dW);

  std::unique_ptr<NDArray> tmpWeights;
  NDArray* newWeights = weights;
  if (0 == wFormat) {
    // [kH, kW, oC, iC] -> dense 'c' {iC, oC, kH, kW} (NCHW filter) or {iC, kH, kW, oC} (NHWC filter)
    std::vector<LongType> newShape =
        isNCHW ? std::vector<LongType>({iC, oC, kH, kW}) : std::vector<LongType>({iC, kH, kW, oC});
    tmpWeights.reset(new NDArray('c', newShape, weights->dataType(), weights->getContext()));
    newWeights = tmpWeights.get();
    std::vector<LongType> permDims =
        isNCHW ? std::vector<LongType>({3, 2, 0, 1}) : std::vector<LongType>({3, 0, 1, 2});
    NDArray* permuted = weights->permute(permDims, false, false);
    newWeights->assign(permuted);
    delete permuted;
  }

  deconv2dCUDNN(block.launchContext(), input, newWeights, bias, output, kH, kW, sH, sW, pH, pW, dH, dW, isNCHW,
                wFormat);

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(deconv2d, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
  auto output = OUTPUT_VARIABLE(0);

  const int paddingMode = INT_ARG(8);
  const bool isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : true;
  const int wFormat = block.getIArguments()->size() > 10 ? INT_ARG(10) : 0;
  // wFormat 0 is repacked into a dense buffer in the data layout; wFormat 1 ([iC, oC, kH, kW]) / 2 ([iC, kH, kW, oC])
  // are handed to cuDNN in place as an NCHW / NHWC filter, so they must be dense and match the data layout
  const bool filterLayoutMatches = wFormat == 0 || (wFormat == 1 && isNCHW) || (wFormat == 2 && !isNCHW);

  Requirements req("CUDNN DECONV2D OP");
  req.expectNotEq(makeInfoVariable(paddingMode, "paddingMode"), 2) &&
      req.expectTrue(makeInfoVariable(filterLayoutMatches, "FILTER_LAYOUT_MATCHES_DATA")) &&
      req.expectTrue(makeInfoVariable(deconv2dCudnnShapeOk(block, input, weights, output, isNCHW, paddingMode),
                                      "RANK4_AND_SYMMETRIC_PADDING_EXTENT"),
                     "the forward conv with symmetric padding must map the output extent back to the input extent") &&
      req.expectTrue(makeInfoVariable(convCudnnOperandsUsable({input, output, wFormat == 0 ? weights : nullptr},
                                                              {wFormat == 0 ? nullptr : weights, bias}),
                                      "CONV_OPERANDS"),
                     "one HALF/FLOAT32/DOUBLE dtype; strided input/output; dense filter and bias");

  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(deconv2d_bp, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto bias = block.width() > 3 ? INPUT_VARIABLE(2) : nullptr;
  auto gradO = block.width() > 3 ? INPUT_VARIABLE(3) : INPUT_VARIABLE(2);

  auto gradI = OUTPUT_VARIABLE(0);
  auto gradW = OUTPUT_VARIABLE(1);
  auto gradB = block.width() > 3 ? OUTPUT_VARIABLE(2) : nullptr;

  LongType kH = INT_ARG(0) > 0 ? INT_ARG(0) : static_cast<LongType>(weights->sizeAt(0));
  LongType kW = INT_ARG(1) > 0 ? INT_ARG(1) : static_cast<LongType>(weights->sizeAt(1));
  LongType sH = INT_ARG(2);
  LongType sW = INT_ARG(3);
  LongType pH = INT_ARG(4);
  LongType pW = INT_ARG(5);
  LongType dH = INT_ARG(6);
  LongType dW = INT_ARG(7);
  int paddingMode = INT_ARG(8);
  int isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : 1;
  int wFormat = block.getIArguments()->size() > 10 ? INT_ARG(10) : 0;

  LongType bS, iC, iH, iW, oC, oH, oW;
  LongType indIOioC, indIiH, indWoC, indWiC, indWkH, indOoH;
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, wFormat, *input, *gradO, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                             indIiH, indWoC, indWiC, indWkH, indOoH);

  std::vector<LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, oC, iC);
  REQUIRE_TRUE(weights->isSameShape(expectedWeightsShape), 0,
               "DECONV2D_BP CUDNN OP: wrong shape of weights array, expected is %s, but got %s instead!",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(), ShapeUtils::shapeAsString(weights).c_str());
  if (bias)
    REQUIRE_TRUE(bias->rankOf() <= 2 && oC == bias->lengthOf(), 0,
                 "DECONV2D_BP CUDNN OP: wrong shape of array with biases, expected rank, length: <=2, %i, but got "
                 "%i, %i instead !",
                 oC, bias->rankOf(), bias->lengthOf());

  // same padding as native deconv2d_bp
  if (paddingMode) ConvolutionUtils::calcPaddingDeconv2D(pH, pW, oH, oW, iH, iW, kH, kW, sH, sW, dH, dW);

  std::unique_ptr<NDArray> tmpWeights, tmpGradW;
  NDArray *newWeights = weights, *newGradW = gradW;

  if (0 == wFormat) {
    // dense 'c' repack buffers: the filter descriptors are packed
    std::vector<LongType> newShape =
        isNCHW ? std::vector<LongType>({iC, oC, kH, kW}) : std::vector<LongType>({iC, kH, kW, oC});
    tmpWeights.reset(new NDArray('c', newShape, weights->dataType(), weights->getContext()));
    tmpGradW.reset(new NDArray('c', newShape, gradW->dataType(), gradW->getContext()));
    newWeights = tmpWeights.get();
    newGradW = tmpGradW.get();
    std::vector<LongType> permDims =
        isNCHW ? std::vector<LongType>({3, 2, 0, 1}) : std::vector<LongType>({3, 0, 1, 2});
    NDArray* permuted = weights->permute(permDims, false, false);
    newWeights->assign(permuted);
    delete permuted;
  }

  deconv2dBpCUDNN(block.launchContext(), input, newWeights, gradO, gradI, newGradW, gradB, kH, kW, sH, sW, pH, pW,
                  dH, dW, isNCHW, wFormat);

  if (0 == wFormat) {
    std::vector<LongType> permDims =
        isNCHW ? std::vector<LongType>({2, 3, 1, 0}) : std::vector<LongType>({1, 2, 3, 0});
    newGradW->permutei(permDims, false, false);
    gradW->assign(newGradW);
  }

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(deconv2d_bp, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto bias = block.width() > 3 ? INPUT_VARIABLE(2) : nullptr;
  auto gradO = block.width() > 3 ? INPUT_VARIABLE(3) : INPUT_VARIABLE(2);

  auto gradI = OUTPUT_VARIABLE(0);
  auto gradW = OUTPUT_VARIABLE(1);
  auto gradB = block.width() > 3 ? OUTPUT_VARIABLE(2) : nullptr;

  const int paddingMode = INT_ARG(8);
  const bool isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : true;
  const int wFormat = block.getIArguments()->size() > 10 ? INT_ARG(10) : 0;
  const bool filterLayoutMatches = wFormat == 0 || (wFormat == 1 && isNCHW) || (wFormat == 2 && !isNCHW);

  Requirements req("CUDNN DECONV2D_BP OP");
  req.expectNotEq(makeInfoVariable(paddingMode, "paddingMode"), 2) &&
      req.expectTrue(makeInfoVariable(filterLayoutMatches, "FILTER_LAYOUT_MATCHES_DATA")) &&
      req.expectTrue(makeInfoVariable(deconv2dCudnnShapeOk(block, input, weights, gradO, isNCHW, paddingMode),
                                      "RANK4_AND_SYMMETRIC_PADDING_EXTENT"),
                     "the forward conv with symmetric padding must map the gradO extent back to the input extent") &&
      req.expectTrue(
          makeInfoVariable(convCudnnOperandsUsable({input, gradO, gradI, wFormat == 0 ? weights : nullptr,
                                                    wFormat == 0 ? gradW : nullptr, bias},
                                                   {wFormat == 0 ? nullptr : weights, wFormat == 0 ? nullptr : gradW,
                                                    gradB}),
                           "CONV_OPERANDS"),
          "one HALF/FLOAT32/DOUBLE dtype; strided input/gradO/gradI; dense filters and gradB");

  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
