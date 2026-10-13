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
// cuDNN deconv3d (transposed convolution): backward-data of the forward cross-correlation whose input is the deconv
// output (oC channels) and whose output is the deconv input (iC channels), filter {K = iC, C = oC, kD, kH, kW}.
// deconv3d_bp: gradI = forward conv of gradO, gradW = backward-filter with x = gradO and dy = input, gradB =
// backward-bias over gradO.
//

#include <ops/declarable/helpers/convolutions.h>

#include "cudnnUtils.h"

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////////
// Filter / convolution descriptors shared by forward and backward. The filter is a dense buffer in the data layout:
// {iC, oC, kD, kH, kW} (NCDHW filter) or {iC, kD, kH, kW, oC} (NDHWC filter); dims are given in logical K, C, D, H, W
// order either way.
static void setDeconv3dFilterAndConv(FilterDesc& w, NDArray* weights, ConvolutionDesc& conv, const LongType iC,
                                     const LongType oC, const LongType kD, const LongType kH, const LongType kW,
                                     const LongType sD, const LongType sH, const LongType sW, const LongType pD,
                                     const LongType pH, const LongType pW, const LongType dD, const LongType dH,
                                     const LongType dW, const bool isNCDHW, const DataType computeFrom) {
  const int numDims = 5;
  const std::vector<int> wShape = {static_cast<int>(iC), static_cast<int>(oC), static_cast<int>(kD),
                                   static_cast<int>(kH), static_cast<int>(kW)};
  w.set(cudnnDataType(weights->dataType()), isNCDHW ? CUDNN_TENSOR_NCHW : CUDNN_TENSOR_NHWC, numDims, wShape.data());

  const std::vector<int> pads = {static_cast<int>(pD), static_cast<int>(pH), static_cast<int>(pW)};
  const std::vector<int> filtStrides = {static_cast<int>(sD), static_cast<int>(sH), static_cast<int>(sW)};
  const std::vector<int> dilations = {static_cast<int>(dD), static_cast<int>(dH), static_cast<int>(dW)};
  conv.set(numDims - 2, pads.data(), filtStrides.data(), dilations.data(), CUDNN_CROSS_CORRELATION,
           cudnnConvComputeType(computeFrom));
  setCudnnConvMathType(conv);
}

//////////////////////////////////////////////////////////////////////////
static void deconv3dCUDNN(const LaunchContext* context, NDArray* input, NDArray* weights, NDArray* bias,
                          NDArray* output, const LongType kD, const LongType kH, const LongType kW,
                          const LongType sD, const LongType sH, const LongType sW, const LongType pD,
                          const LongType pH, const LongType pW, const LongType dD, const LongType dH,
                          const LongType dW, const bool isNCDHW, const int wFormat) {
  // input  [bS, iD, iH, iW, iC] (NDHWC) or [bS, iC, iD, iH, iW] (NCDHW)
  // output [bS, oD, oH, oW, oC] (NDHWC) or [bS, oC, oD, oH, oW] (NCDHW)
  const int numDims = 5;

  LongType bS, iC, iD, iH, iW, oC, oD, oH, oW;
  LongType indIOioC, indIOioD, indWoC, indWiC, indWkD;
  ConvolutionUtils::getSizesAndIndexesConv3d(isNCDHW, wFormat, *input, *output, bS, iC, iD, iH, iW, oC, oD, oH, oW,
                                             indIOioC, indIOioD, indWoC, indWiC, indWkD);

  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  // input plays dy, output plays dx: real strides, cuDNN dimension order N, C, D, H, W
  const std::vector<int> dataAxes = cudnnChannelFirstAxes(numDims, isNCDHW);
  CudnnTensor x, z;
  setCudnnTensorFromArray(x, cudnnDataType(input->dataType()), *input, dataAxes);
  setCudnnTensorFromArray(z, cudnnDataType(output->dataType()), *output, dataAxes);

  FilterDesc w;
  ConvolutionDesc conv;
  setDeconv3dFilterAndConv(w, weights, conv, iC, oC, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW, isNCDHW,
                           output->dataType());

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
    // packed {1, oC, 1, 1, 1} (the CHECK admits a dense bias only)
    const std::vector<int> bShape = {1, static_cast<int>(oC), 1, 1, 1};
    CudnnTensor b;
    b.setEx(CUDNN_TENSOR_NCHW, cudnnDataType(bias->dataType()), numDims, bShape.data());
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnAddTensor),
                            cudnnAddTensor(*handle, alpha, b, bias->specialBuffer(), alpha, z,
                                           output->specialBuffer()));
  }

  NDArray::registerSpecialUse({output}, {input, weights, bias});
}

//////////////////////////////////////////////////////////////////////////
static void deconv3dBpCUDNN(const LaunchContext* context, NDArray* input, NDArray* weights, NDArray* gradO,
                            NDArray* gradI, NDArray* gradW, NDArray* gradB, const LongType kD, const LongType kH,
                            const LongType kW, const LongType sD, const LongType sH, const LongType sW,
                            const LongType pD, const LongType pH, const LongType pW, const LongType dD,
                            const LongType dH, const LongType dW, const bool isNCDHW, const int wFormat) {
  const int numDims = 5;

  LongType bS, iC, iD, iH, iW, oC, oD, oH, oW;
  LongType indIOioC, indIOioD, indWoC, indWiC, indWkD;
  ConvolutionUtils::getSizesAndIndexesConv3d(isNCDHW, wFormat, *input, *gradO, bS, iC, iD, iH, iW, oC, oD, oH, oW,
                                             indIOioC, indIOioD, indWoC, indWiC, indWkD);

  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  // input, gradO and gradI descriptors: real strides, cuDNN dimension order N, C, D, H, W
  const std::vector<int> dataAxes = cudnnChannelFirstAxes(numDims, isNCDHW);
  CudnnTensor x, dz, dx;
  setCudnnTensorFromArray(x, cudnnDataType(input->dataType()), *input, dataAxes);
  setCudnnTensorFromArray(dz, cudnnDataType(gradO->dataType()), *gradO, dataAxes);
  setCudnnTensorFromArray(dx, cudnnDataType(gradI->dataType()), *gradI, dataAxes);

  FilterDesc w, dw;
  ConvolutionDesc conv;
  setDeconv3dFilterAndConv(w, weights, conv, iC, oC, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW, isNCDHW,
                           gradO->dataType());
  const std::vector<int> wShape = {static_cast<int>(iC), static_cast<int>(oC), static_cast<int>(kD),
                                   static_cast<int>(kH), static_cast<int>(kW)};
  dw.set(cudnnDataType(gradW->dataType()), isNCDHW ? CUDNN_TENSOR_NCHW : CUDNN_TENSOR_NHWC, numDims, wShape.data());

  // gradI = forward conv of gradO (x = dz, y = dx); gradW = backward filter with x = dz, dy = input
  const cudnnConvolutionFwdAlgo_t algoFwd = cudnnConvForwardAlgo(*handle, dz, w, conv, dx);
  const cudnnConvolutionBwdFilterAlgo_t algoFilter = cudnnConvBackwardFilterAlgo(*handle, dz, x, conv, dw);

  PointersManager manager(context, __func__);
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
    // packed {1, oC, 1, 1, 1} (the CHECK admits a dense gradB only)
    const std::vector<int> dbShape = {1, static_cast<int>(oC), 1, 1, 1};
    CudnnTensor db;
    db.setEx(CUDNN_TENSOR_NCHW, cudnnDataType(gradB->dataType()), numDims, dbShape.data());
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnConvolutionBackwardBias),
        cudnnConvolutionBackwardBias(*handle, alpha, dz, gradO->specialBuffer(), beta, db, gradB->specialBuffer()));
  }

  NDArray::registerSpecialUse({gradI, gradW, gradB}, {input, weights, gradO});
}

//////////////////////////////////////////////////////////////////////////
// Native deconv3d / deconv3d_bp SAME padding: calcPadding3D with the input and output extents swapped (the forward
// conv view), including its odd-padding adjustment. Used by both IMPLs and the CHECK so all three agree.
static void deconv3dSamePadding(LongType& pD, LongType& pH, LongType& pW, const LongType iD, const LongType iH,
                                const LongType iW, const LongType oD, const LongType oH, const LongType oW,
                                const LongType kD, const LongType kH, const LongType kW, const LongType sD,
                                const LongType sH, const LongType sW, const LongType dD, const LongType dH,
                                const LongType dW) {
  ConvolutionUtils::calcPadding3D(pD, pH, pW, iD, iH, iW, oD, oH, oW, kD, kH, kW, sD, sH, sW, dD, dH, dW);
}

//////////////////////////////////////////////////////////////////////////
// Shared CHECK body: rank-5 operands, and padding such that the forward conv with symmetric padding maps the deconv
// output extent (output or gradO) exactly back to the deconv input extent on every spatial axis.
static bool deconv3dCudnnShapeOk(sd::graph::Context& block, NDArray* input, NDArray* weights, NDArray* outSpatial,
                                 const bool isNCDHW, const int paddingMode) {
  if (input->rankOf() != 5 || weights->rankOf() != 5 || outSpatial->rankOf() != 5) return false;
  const LongType kD = INT_ARG(0) > 0 ? INT_ARG(0) : static_cast<LongType>(weights->sizeAt(0));
  const LongType kH = INT_ARG(1) > 0 ? INT_ARG(1) : static_cast<LongType>(weights->sizeAt(1));
  const LongType kW = INT_ARG(2) > 0 ? INT_ARG(2) : static_cast<LongType>(weights->sizeAt(2));
  const LongType sD = INT_ARG(3), sH = INT_ARG(4), sW = INT_ARG(5);
  LongType pD = INT_ARG(6), pH = INT_ARG(7), pW = INT_ARG(8);
  const LongType dD = INT_ARG(9), dH = INT_ARG(10), dW = INT_ARG(11);
  const int indD = isNCDHW ? 2 : 1;
  const LongType iD = input->sizeAt(indD), iH = input->sizeAt(indD + 1), iW = input->sizeAt(indD + 2);
  const LongType oD = outSpatial->sizeAt(indD), oH = outSpatial->sizeAt(indD + 1), oW = outSpatial->sizeAt(indD + 2);
  if (paddingMode) deconv3dSamePadding(pD, pH, pW, iD, iH, iW, oD, oH, oW, kD, kH, kW, sD, sH, sW, dD, dH, dW);
  return cudnnDeconvExtentMatches(iD, oD, kD, sD, pD, dD) && cudnnDeconvExtentMatches(iH, oH, kH, sH, pH, dH) &&
         cudnnDeconvExtentMatches(iW, oW, kW, sW, pW, dW);
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(deconv3d, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
  auto output = OUTPUT_VARIABLE(0);

  LongType kD = INT_ARG(0) > 0 ? INT_ARG(0) : static_cast<LongType>(weights->sizeAt(0));
  LongType kH = INT_ARG(1) > 0 ? INT_ARG(1) : static_cast<LongType>(weights->sizeAt(1));
  LongType kW = INT_ARG(2) > 0 ? INT_ARG(2) : static_cast<LongType>(weights->sizeAt(2));
  LongType sD = INT_ARG(3);
  LongType sH = INT_ARG(4);
  LongType sW = INT_ARG(5);
  LongType pD = INT_ARG(6);
  LongType pH = INT_ARG(7);
  LongType pW = INT_ARG(8);
  LongType dD = INT_ARG(9);
  LongType dH = INT_ARG(10);
  LongType dW = INT_ARG(11);
  int paddingMode = INT_ARG(12);
  int isNCDHW = block.getIArguments()->size() > 13 ? !INT_ARG(13) : 1;
  int wFormat = block.getIArguments()->size() > 14 ? INT_ARG(14) : 0;

  LongType bS, iC, iD, iH, iW, oC, oD, oH, oW;
  LongType indIOioC, indIOioD, indWoC, indWiC, indWkD;
  ConvolutionUtils::getSizesAndIndexesConv3d(isNCDHW, wFormat, *input, *output, bS, iC, iD, iH, iW, oC, oD, oH, oW,
                                             indIOioC, indIOioD, indWoC, indWiC, indWkD);

  std::vector<LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kD, kH, kW, oC, iC);
  REQUIRE_TRUE(weights->isSameShape(expectedWeightsShape), 0,
               "DECONV3D CUDNN OP: wrong shape of weights array, expected is %s, but got %s instead!",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(), ShapeUtils::shapeAsString(weights).c_str());
  if (bias)
    REQUIRE_TRUE(bias->rankOf() <= 2 && oC == bias->lengthOf(), 0,
                 "DECONV3D CUDNN OP: wrong shape of array with biases, expected rank, length: <=2, %i, but got %i, %i "
                 "instead !",
                 oC, bias->rankOf(), bias->lengthOf());

  if (paddingMode) deconv3dSamePadding(pD, pH, pW, iD, iH, iW, oD, oH, oW, kD, kH, kW, sD, sH, sW, dD, dH, dW);

  std::unique_ptr<NDArray> tmpWeights;
  NDArray* newWeights = weights;
  if (0 == wFormat) {
    // [kD, kH, kW, oC, iC] -> dense 'c' {iC, oC, kD, kH, kW} (NCDHW) or {iC, kD, kH, kW, oC} (NDHWC)
    std::vector<LongType> newShape = isNCDHW ? std::vector<LongType>({iC, oC, kD, kH, kW})
                                             : std::vector<LongType>({iC, kD, kH, kW, oC});
    tmpWeights.reset(new NDArray('c', newShape, weights->dataType(), weights->getContext()));
    newWeights = tmpWeights.get();
    std::vector<LongType> permDims =
        isNCDHW ? std::vector<LongType>({4, 3, 0, 1, 2}) : std::vector<LongType>({4, 0, 1, 2, 3});
    NDArray* permuted = weights->permute(permDims, false, false);
    newWeights->assign(permuted);
    delete permuted;
  }

  deconv3dCUDNN(block.launchContext(), input, newWeights, bias, output, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW,
                isNCDHW, wFormat);

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(deconv3d, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
  auto output = OUTPUT_VARIABLE(0);

  const int paddingMode = INT_ARG(12);
  const bool isNCDHW = block.getIArguments()->size() > 13 ? !INT_ARG(13) : true;
  const int wFormat = block.getIArguments()->size() > 14 ? INT_ARG(14) : 0;
  // wFormat 0 is repacked into a dense buffer in the data layout; wFormat 1 ([iC, oC, kD, kH, kW]) / 2
  // ([iC, kD, kH, kW, oC]) are handed to cuDNN in place as an NCDHW / NDHWC filter, so they must be dense and match
  // the data layout
  const bool filterLayoutMatches = wFormat == 0 || (wFormat == 1 && isNCDHW) || (wFormat == 2 && !isNCDHW);

  Requirements req("CUDNN DECONV3D OP");
  req.expectNotEq(makeInfoVariable(paddingMode, "paddingMode"), 2) &&
      req.expectTrue(makeInfoVariable(filterLayoutMatches, "FILTER_LAYOUT_MATCHES_DATA")) &&
      req.expectTrue(makeInfoVariable(deconv3dCudnnShapeOk(block, input, weights, output, isNCDHW, paddingMode),
                                      "RANK5_AND_SYMMETRIC_PADDING_EXTENT"),
                     "the forward conv with symmetric padding must map the output extent back to the input extent") &&
      req.expectTrue(makeInfoVariable(convCudnnOperandsUsable({input, output, wFormat == 0 ? weights : nullptr},
                                                              {wFormat == 0 ? nullptr : weights, bias}),
                                      "CONV_OPERANDS"),
                     "one HALF/FLOAT32/DOUBLE dtype; strided input/output; dense filter and bias");

  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(deconv3d_bp, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto bias = block.width() > 3 ? INPUT_VARIABLE(2) : nullptr;
  auto gradO = block.width() > 3 ? INPUT_VARIABLE(3) : INPUT_VARIABLE(2);

  auto gradI = OUTPUT_VARIABLE(0);
  auto gradW = OUTPUT_VARIABLE(1);
  auto gradB = block.width() > 3 ? OUTPUT_VARIABLE(2) : nullptr;

  LongType kD = INT_ARG(0) > 0 ? INT_ARG(0) : static_cast<LongType>(weights->sizeAt(0));
  LongType kH = INT_ARG(1) > 0 ? INT_ARG(1) : static_cast<LongType>(weights->sizeAt(1));
  LongType kW = INT_ARG(2) > 0 ? INT_ARG(2) : static_cast<LongType>(weights->sizeAt(2));
  LongType sD = INT_ARG(3);
  LongType sH = INT_ARG(4);
  LongType sW = INT_ARG(5);
  LongType pD = INT_ARG(6);
  LongType pH = INT_ARG(7);
  LongType pW = INT_ARG(8);
  LongType dD = INT_ARG(9);
  LongType dH = INT_ARG(10);
  LongType dW = INT_ARG(11);
  int paddingMode = INT_ARG(12);
  int isNCDHW = block.getIArguments()->size() > 13 ? !INT_ARG(13) : 1;
  int wFormat = block.getIArguments()->size() > 14 ? INT_ARG(14) : 0;

  LongType bS, iC, iD, iH, iW, oC, oD, oH, oW;
  LongType indIOioC, indIOioD, indWoC, indWiC, indWkD;
  ConvolutionUtils::getSizesAndIndexesConv3d(isNCDHW, wFormat, *input, *gradO, bS, iC, iD, iH, iW, oC, oD, oH, oW,
                                             indIOioC, indIOioD, indWoC, indWiC, indWkD);

  std::vector<LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kD, kH, kW, oC, iC);
  REQUIRE_TRUE(weights->isSameShape(expectedWeightsShape), 0,
               "DECONV3D_BP CUDNN OP: wrong shape of weights array, expected is %s, but got %s instead!",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(), ShapeUtils::shapeAsString(weights).c_str());

  if (paddingMode) deconv3dSamePadding(pD, pH, pW, iD, iH, iW, oD, oH, oW, kD, kH, kW, sD, sH, sW, dD, dH, dW);

  std::unique_ptr<NDArray> tmpWeights, tmpGradW;
  NDArray *newWeights = weights, *newGradW = gradW;

  if (0 == wFormat) {
    // dense 'c' repack buffers: the filter descriptors are packed
    std::vector<LongType> newShape = isNCDHW ? std::vector<LongType>({iC, oC, kD, kH, kW})
                                             : std::vector<LongType>({iC, kD, kH, kW, oC});
    tmpWeights.reset(new NDArray('c', newShape, weights->dataType(), weights->getContext()));
    tmpGradW.reset(new NDArray('c', newShape, gradW->dataType(), gradW->getContext()));
    newWeights = tmpWeights.get();
    newGradW = tmpGradW.get();
    std::vector<LongType> permDims =
        isNCDHW ? std::vector<LongType>({4, 3, 0, 1, 2}) : std::vector<LongType>({4, 0, 1, 2, 3});
    NDArray* permuted = weights->permute(permDims, false, false);
    newWeights->assign(permuted);
    delete permuted;
  }

  deconv3dBpCUDNN(block.launchContext(), input, newWeights, gradO, gradI, newGradW, gradB, kD, kH, kW, sD, sH, sW, pD,
                  pH, pW, dD, dH, dW, isNCDHW, wFormat);

  if (0 == wFormat) {
    // {iC, oC, kD, kH, kW} or {iC, kD, kH, kW, oC} -> [kD, kH, kW, oC, iC]
    std::vector<LongType> permDims =
        isNCDHW ? std::vector<LongType>({2, 3, 4, 1, 0}) : std::vector<LongType>({1, 2, 3, 4, 0});
    newGradW->permutei(permDims, false, false);
    gradW->assign(newGradW);
  }

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(deconv3d_bp, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);
  auto bias = block.width() > 3 ? INPUT_VARIABLE(2) : nullptr;
  auto gradO = block.width() > 3 ? INPUT_VARIABLE(3) : INPUT_VARIABLE(2);

  auto gradI = OUTPUT_VARIABLE(0);
  auto gradW = OUTPUT_VARIABLE(1);
  auto gradB = block.width() > 3 ? OUTPUT_VARIABLE(2) : nullptr;

  const int paddingMode = INT_ARG(12);
  const bool isNCDHW = block.getIArguments()->size() > 13 ? !INT_ARG(13) : true;
  const int wFormat = block.getIArguments()->size() > 14 ? INT_ARG(14) : 0;
  const bool filterLayoutMatches = wFormat == 0 || (wFormat == 1 && isNCDHW) || (wFormat == 2 && !isNCDHW);

  Requirements req("CUDNN DECONV3D_BP OP");
  req.expectNotEq(makeInfoVariable(paddingMode, "paddingMode"), 2) &&
      req.expectTrue(makeInfoVariable(filterLayoutMatches, "FILTER_LAYOUT_MATCHES_DATA")) &&
      req.expectTrue(makeInfoVariable(deconv3dCudnnShapeOk(block, input, weights, gradO, isNCDHW, paddingMode),
                                      "RANK5_AND_SYMMETRIC_PADDING_EXTENT"),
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
