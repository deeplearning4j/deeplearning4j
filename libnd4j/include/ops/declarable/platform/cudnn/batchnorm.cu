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

#include <ops/declarable/helpers/convolutions.h>

#include "cudnnUtils.h"

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////////
static void batchnormCUDNN(const LaunchContext* context, NDArray* input, NDArray* mean,
                           NDArray* variance, NDArray* gamma, NDArray* beta, NDArray* output,
                           const double epsilon, const bool isSpatialMode) {
  // input, output -> 4D:nchw, 5D:ncdhw
  // mean, variance, gamma, beta -> 1xCx1x1 for 4D and 1xCx1x1x1 for 5D for BATCHNORM_MODE_SPATIAL mode
  //                             -> 1xCxHxW for 4D and 1xCxDxHxW for 5D for BATCHNORM_MODE_PER_ACTIVATION mode

  const cudnnDataType_t dataType = cudnnDataType(input->dataType());

  const LongType xRank = input->rankOf();

  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE(cudnnSetStream(*handle, stream));

  auto* xShapePtr = input->getShapeAsVectorInt();
  const std::vector<int> xShape = *xShapePtr;  // input and output have same shapes
  delete xShapePtr;

  std::vector<int> paramsShape, paramsStrides;  // mean, variance, gamma and beta have same shapes
  if (isSpatialMode) {                          // 1xCx1x1
    const int iC = static_cast<int>(mean->lengthOf());
    const int stride0 = static_cast<int>(mean->strideAt(0));
    paramsShape = xRank == 4 ? std::vector<int>({1, iC, 1, 1}) : std::vector<int>({1, iC, 1, 1, 1});
    paramsStrides = xRank == 4 ? std::vector<int>({iC * stride0, stride0, 1, 1})
                               : std::vector<int>({iC * stride0, stride0, 1, 1, 1});
  } else {
    auto* meanShapePtr = mean->getShapeAsVector();
    paramsShape = std::vector<int>(meanShapePtr->begin(), meanShapePtr->end());
    delete meanShapePtr;
    paramsStrides = xRank == 4
                    ? std::vector<int>({static_cast<int>(mean->strideAt(0)), static_cast<int>(mean->strideAt(1)), static_cast<int>(mean->strideAt(2)),
                                        static_cast<int>(mean->strideAt(3))})
                    : std::vector<int>({static_cast<int>(mean->strideAt(0)), static_cast<int>(mean->strideAt(1)), static_cast<int>(mean->strideAt(2)),
                                        static_cast<int>(mean->strideAt(3)), static_cast<int>(mean->strideAt(4))});
  }

  std::vector<int> xStrides = {static_cast<int>(input->strideAt(0)), static_cast<int>(input->strideAt(1)), static_cast<int>(input->strideAt(2)),
                               static_cast<int>(input->strideAt(3))};
  std::vector<int> zStrides = {static_cast<int>(output->strideAt(0)), static_cast<int>(output->strideAt(1)), static_cast<int>(output->strideAt(2)),
                               static_cast<int>(output->strideAt(3))};
  if (xRank > 4) {  // 5D
    xStrides.push_back((LongType)input->strideAt(4));
    zStrides.push_back((LongType)output->strideAt(4));
  }

  cudnnTensorFormat_t format = CUDNN_TENSOR_NCHW;

  // input descriptor
  CudnnTensor x;
    x.set(dataType, xRank, xShape.data(), xStrides.data());

  // output descriptor
  CudnnTensor z;
    z.set(dataType, xRank, xShape.data(), zStrides.data());

  // mean, variance, gamma and beta descriptor, the same descriptor for all of them
  CudnnTensor params;
    params.set(dataType, xRank, paramsShape.data(), paramsStrides.data());

  // provide scaling parameters
  static const float alpha32(1), beta32(0);
  static const double alpha64(1), beta64(0);
  const void* ptrAlpha =
      output->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&alpha32) : reinterpret_cast<const void*>(&alpha64);
  const void* ptrBeta =
      output->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&beta32) : reinterpret_cast<const void*>(&beta64);

  NDArray::prepareSpecialUse({output}, {input, mean, variance, gamma, beta});

  // calculations
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnBatchNormalizationForwardInference),
      cudnnBatchNormalizationForwardInference(
          *handle, isSpatialMode ? CUDNN_BATCHNORM_SPATIAL : CUDNN_BATCHNORM_PER_ACTIVATION, ptrAlpha, ptrBeta, x,
          input->specialBuffer(), z, output->specialBuffer(), params, gamma->specialBuffer(), beta->specialBuffer(),
          mean->specialBuffer(), variance->specialBuffer(), epsilon));


  NDArray::registerSpecialUse({output}, {input, mean, variance, gamma, beta});
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(batchnorm, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto mean = INPUT_VARIABLE(1);
  auto variance = INPUT_VARIABLE(2);

  NDArray* gamma = nullptr;
  NDArray* beta = nullptr;

  auto output = OUTPUT_VARIABLE(0);

  const bool applyScale = (bool)INT_ARG(0);
  const bool applyOffset = (bool)INT_ARG(1);
  const double epsilon = T_ARG(0);

  if (applyScale) gamma = INPUT_VARIABLE(3);
  if (applyOffset) beta = INPUT_VARIABLE(3 + (int)applyScale);

  const int numOfIntArgs = block.getIArguments()->size();
  const int inRank = input->rankOf();

  // get axes args to normalize input array over
  std::vector<int> axes;
  if (numOfIntArgs > 2)
    for (int i = 2; i < numOfIntArgs; ++i) axes.push_back(INT_ARG(i));
  else
    axes.push_back(inRank - 1);  // default dimension to reduce along is last dimension

  const int numOfAxes = axes.size();
  REQUIRE_TRUE(numOfAxes <= inRank, 0,
               "BATCHNORM CUDNN op: too big number of input axes to normalize over, expected number should be less or "
               "equal to rank of input array, but got %i and %i correspondingly !",
               numOfAxes, inRank);

  // evaluate expected shape for mean, variance and gamma. These 3 arrays should have identical shapes
  // for example if input shape is {2,3,4,5,6} and axes = {1,3}, then expected shape would be {1,3,1,5,1}, and if axes =
  // {3}, then expected shape would be {5}
  std::vector<LongType> expShape;
  if (numOfAxes == 1)
    expShape.push_back(input->sizeAt(axes[0]));
  else {  // get, for example, something like {1, inputDim1, 1, inputDim3, 1} if axes = {1, 3}
    expShape = std::vector<LongType>(inRank, 1);
    for (LongType i = 0; i < numOfAxes; ++i) expShape[axes[i]] = input->sizeAt(axes[i]);
  }

  REQUIRE_TRUE(mean->isSameShape(expShape), 0,
               "BATCHNORM CUDNN op: wrong shape of mean array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expShape).c_str(), ShapeUtils::shapeAsString(mean).c_str());
  REQUIRE_TRUE(variance->isSameShape(expShape), 0,
               "BATCHNORM CUDNN op: wrong shape of variance array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expShape).c_str(), ShapeUtils::shapeAsString(variance).c_str());
  if (gamma)
  REQUIRE_TRUE(gamma->isSameShape(expShape), 0,
               "BATCHNORM CUDNN op: wrong shape of gamma array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expShape).c_str(), ShapeUtils::shapeAsString(gamma).c_str());
  if (beta)
  REQUIRE_TRUE(beta->isSameShape(expShape), 0,
               "BATCHNORM CUDNN op: wrong shape of beta array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expShape).c_str(), ShapeUtils::shapeAsString(beta).c_str());

  // types of all input arrays should be the same
  for (int i = 1; i < block.width(); ++i)
  REQUIRE_TRUE(INPUT_VARIABLE(0)->dataType() == INPUT_VARIABLE(i)->dataType(), 0,
               "BATCHNORM CUDNN op: types of all input arrays should be the same !");

  // cuDNN describes the channel as axis 1; a channels-last request (single axis rank-1, admitted by the CHECK) is
  // handed over as a permuted view of the same buffers, so no data moves. Decided from the axis, not from the
  // extents: a [N,C,H,C] input normalized over axis 1 must not be permuted.
  const bool needPermut = numOfAxes == 1 && axes[0] == inRank - 1;

  std::unique_ptr<NDArray> tmpGamma = {}, tmpBeta = {}, tmpInput = {}, tmpOutput = {};
  if (needPermut) {  // if NHWC
    std::vector<LongType> perm =
        inRank == 4 ? std::vector<LongType>({0, 3, 1, 2}) : std::vector<LongType>({0, 4, 1, 2, 3});  // NHWC -> NCHW
    tmpInput.reset(input->permute(perm, false, false));
    tmpOutput.reset(output->permute(perm, false, false));
    input = tmpInput.get();
    output = tmpOutput.get();
  }

  // cudnn requires gamma and beta to be non-nullptr
  if (!applyScale) {
    tmpGamma.reset(new NDArray(mean));
    gamma = tmpGamma.get();
    *gamma = 1;
  }
  if (!applyOffset) {
    tmpBeta.reset(new NDArray(mean));
    beta = tmpBeta.get();
    *beta = 0;
  }

  // calculations
  batchnormCUDNN(block.launchContext(), input, mean, variance, gamma, beta, output, epsilon, axes.size() == 1);

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// cudnnBatchNormalizationForwardInference computes gamma * (x - mean) / sqrt(variance + eps) + beta, the native
// batchnorm formula, for the two parameter layouts it can describe:
//  - SPATIAL: one channel axis. Axis 1 is NC...; axis rank-1 is N...C and reaches cuDNN as a permuted view.
//    Native expects params of shape [C] for a single axis.
//  - PER_ACTIVATION: every non-batch axis. Native expects params of shape [1, d1, ..., dn].
// Any other axis set (for example {2} or {1, 3}) has no cuDNN mode and stays on native.
static bool batchnormCudnnAxesUsable(NDArray* input, NDArray* mean, const std::vector<int>& axes) {
  const int xRank = input->rankOf();
  if (axes.size() == 1) {
    const int axis = axes[0];
    return (axis == 1 || axis == xRank - 1) && mean->rankOf() == 1 && mean->lengthOf() == input->sizeAt(axis);
  }
  if (static_cast<int>(axes.size()) != xRank - 1 || mean->rankOf() != xRank || mean->sizeAt(0) != 1) return false;
  std::vector<bool> seen(xRank, false);
  for (const int axis : axes) {
    if (axis < 1 || axis >= xRank || seen[axis]) return false;
    seen[axis] = true;
  }
  for (int i = 1; i < xRank; ++i)
    if (mean->sizeAt(i) != input->sizeAt(i)) return false;
  return true;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(batchnorm, ENGINE_CUDA) {
  const bool applyScale = (bool)INT_ARG(0);
  const bool applyOffset = (bool)INT_ARG(1);

  NDArray* input = INPUT_VARIABLE(0);
  NDArray* mean = INPUT_VARIABLE(1);
  NDArray* variance = INPUT_VARIABLE(2);
  NDArray* gamma = applyScale ? INPUT_VARIABLE(3) : nullptr;
  NDArray* beta = applyOffset ? INPUT_VARIABLE(3 + (int)applyScale) : nullptr;
  NDArray* output = OUTPUT_VARIABLE(0);

  const int numOfIntArgs = block.getIArguments()->size();
  const int xRank = input->rankOf();

  // *********************************** //
  // get axes args to normalize input array over
  std::vector<int> axes;
  if (numOfIntArgs > 2)
    for (int i = 2; i < numOfIntArgs; ++i) axes.push_back(INT_ARG(i));
  else
    axes.push_back(xRank - 1);  // default dimension to reduce along is last dimension

  // Native normalizes every input with the same dtype as x (generic/nn/batchnorm.cpp). cuDNN wants FLOAT
  // scale/bias/mean/variance for HALF x, so HALF is left to native rather than failing inside the IMPL.
  bool sameTypes = output->dataType() == input->dataType();
  for (int i = 1; i < static_cast<int>(block.width()); ++i)
    sameTypes = sameTypes && INPUT_VARIABLE(i)->dataType() == input->dataType();

  Requirements req("CUDNN BATCHNORM OP");
  req.expectIn(makeInfoVariable(xRank, RANK_MSG_INPUT0), {4, 5}) &&
  req.expectIn(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT0), {FLOAT32, DOUBLE}) &&
  req.expectTrue(makeInfoVariable(sameTypes, "SAME_TYPES"), "inputs and output share the input dtype") &&
  req.expectTrue(makeInfoVariable(output->isSameShape(input), SHAPE_MSG_OUTPUT_ "#0"), "output shaped like input") &&
  req.expectTrue(makeInfoVariable(block.numT() > 0 && T_ARG(0) >= CUDNN_BN_MIN_EPSILON, "EPSILON"),
                 "epsilon >= CUDNN_BN_MIN_EPSILON") &&
  req.expectTrue(makeInfoVariable(batchnormCudnnAxesUsable(input, mean, axes), "BATCHNORM_AXES"),
                 "one channel axis (1 or rank-1) with params [C], or every non-batch axis with params [1, d1, ...]") &&
  // One params descriptor, built from mean, describes mean, variance, gamma and beta (and the default gamma/beta
  // the IMPL allocates in C order), so mean must be dense C and the others must share its shape and strides.
  req.expectTrue(makeInfoVariable(cudnnIsDenseC(mean), SHAPE_MSG_INPUT1), "mean dense C") &&
  req.expect(
      makeShapeInfoVariable(mean, SHAPE_MSG_INPUT1), makeShapeInfoVariable(variance, SHAPE_MSG_INPUT2),
      [](const decltype(mean)& l, const decltype(variance)& r) {
        return shape::haveSameShapeAndStrides(l->shapeInfo(), r->shapeInfo());
      },
      EXPECTED_EQ_MSG) &&
  req.expect(
      makeShapeInfoVariable(gamma != nullptr ? gamma : mean, SHAPE_MSG_INPUT_ "#gamma"),
      makeShapeInfoVariable(mean, SHAPE_MSG_INPUT1),
      [](const decltype(gamma)& l, const decltype(mean)& r) {
        return shape::haveSameShapeAndStrides(l->shapeInfo(), r->shapeInfo());
      },
      EXPECTED_EQ_MSG) &&
  req.expect(
      makeShapeInfoVariable(beta != nullptr ? beta : mean, SHAPE_MSG_INPUT_ "#beta"),
      makeShapeInfoVariable(mean, SHAPE_MSG_INPUT1),
      [](const decltype(beta)& l, const decltype(mean)& r) {
        return shape::haveSameShapeAndStrides(l->shapeInfo(), r->shapeInfo());
      },
      EXPECTED_EQ_MSG) &&
  // x and z keep their own strides (a channels-last request becomes a permuted view); they only need to fit int.
  req.expectTrue(makeInfoVariable(cudnnStridesRepresentable(input), SHAPE_MSG_INPUT0), "input extents and strides within int") &&
  req.expectTrue(makeInfoVariable(cudnnStridesRepresentable(output), SHAPE_MSG_OUTPUT_ "#0"),
                 "output extents and strides within int");
  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
