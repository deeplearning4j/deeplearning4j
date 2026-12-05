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
// Created by raver119 on 29/10/17.
//

#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
#if NOT_EXCLUDED(OP_fused_batch_norm)

#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/joined_floating_output_type.h>

namespace sd {
namespace ops {

DECLARE_TYPES(fused_batch_norm) {
  // FP8 outputs compute in FLOAT32 and round once (ADR-0166); the VALUE inputs then convert to that FLOAT32 output.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  // The three outputs share one floating type: the join of the floating input types (the shape function below), so
  // neither x nor the statistics are narrowed. Each input is converted to it before the body runs (ADR-0131).
  getOpDescriptor()->setValueInputs({0, 1, 2, 3, 4});
}

CUSTOM_OP_IMPL(fused_batch_norm, 3, 3, false, 0, 2) {
  auto x = INPUT_VARIABLE(0);       // [bS,iH,iW,iD] (NHWC) or [bS,iD,iH,iW] (NCHW)
  auto scale = INPUT_VARIABLE(1);   // [iD]
  auto offset = INPUT_VARIABLE(2);  // [iD]

  auto y = OUTPUT_VARIABLE(0);          // [bS,iH,iW,iD] (NHWC) or [bS,iD,iH,iW] (NCHW)
  auto batchMean = OUTPUT_VARIABLE(1);  // [iD]
  auto batchVar = OUTPUT_VARIABLE(2);   // [iD]

  const bool dataFormat = (bool)INT_ARG(0);  // 0->NHWC, 1->NCHW
  const bool isTraining = (bool)INT_ARG(1);
  sd_debug("CUSTOM_OP fused_batch_norm: data format, is NCHW: %d, isTraining: %d\n", dataFormat, isTraining);

  REQUIRE_TRUE(x->rankOf() == 4, 0,
               "CUSTOM_OP fused_batch_norm: the rank of input x array must be equal to 4, but got %i instead !",
               x->rankOf());

  int  iD;         // input height, input width, input depth(number of channels)
  if (dataFormat) {
    iD = x->sizeAt(1);
  } else {
    iD = x->sizeAt(3);
  }

  // x with the channels on the last axis: x itself for NHWC, a permuted view of it for NCHW. x already has the
  // outputs' type, so the statistics are taken from its own values.
  NDArray* xChannelsLast = x;
  if (dataFormat) {
    std::vector<LongType> permute = {0, 2, 3, 1};
    xChannelsLast = x->permute(permute, false, false);
  }
  REQUIRE_TRUE(scale->rankOf() == 1 && scale->sizeAt(0) == iD, 0,
               "CUSTOM_OP fused_batch_norm: wrong shape of input scale array, expected is [%i], but got %s instead", iD,
               ShapeUtils::shapeAsString(scale).c_str());
  REQUIRE_TRUE(offset->rankOf() == 1 && offset->sizeAt(0) == iD, 0,
               "CUSTOM_OP fused_batch_norm: wrong shape of input offset array, expected is [%i], but got %s instead",
               iD, ShapeUtils::shapeAsString(offset).c_str());

  NDArray *mean(nullptr), *variance(nullptr);
  if (!isTraining) {
    mean = INPUT_VARIABLE(3);
    variance = INPUT_VARIABLE(4);
    REQUIRE_TRUE(mean->rankOf() == 1 && mean->sizeAt(0) == iD, 0,
                 "CUSTOM_OP fused_batch_norm: wrong shape of input mean array, expected is [%i], but got %s instead",
                 iD, ShapeUtils::shapeAsString(mean).c_str());
    REQUIRE_TRUE(
        variance->rankOf() == 1 && variance->sizeAt(0) == iD, 0,
        "CUSTOM_OP fused_batch_norm: wrong shape of input variance array, expected is [%i], but got %s instead", iD,
        ShapeUtils::shapeAsString(variance).c_str());
  } else {
    // REQUIRE_TRUE(block.width() == 3, 0, "CUSTOM_OP fused_batch_norm: when isTraining=true then number of input arrays
    // must be equal to 3, but got %i instead !", block.width());
    std::vector<sd::LongType> shape = {iD};
    mean = NDArrayFactory::create_(scale->ordering(), shape, y->dataType(), block.launchContext());
    variance = NDArrayFactory::create_(scale->ordering(), shape, y->dataType(), block.launchContext());
  }

  double epsilon;
  if (block.getTArguments()->size() > 0) {
    epsilon = (double)(T_ARG(0) > 1.001e-5 ? T_ARG(0) : 1.001e-5);
  } else {
    epsilon = 0.001;
  }

  const int restSize = x->lengthOf() / iD;

  auto* xAffected = NDArrayFactory::create(x->ordering(), {restSize, iD}, y->dataType(), block.launchContext());
  xAffected->assign(xChannelsLast);

  // double, so the factors add no rounding of their own to a DOUBLE statistic
  const int restSizeMinusOne = (restSize > 1) ? (restSize - 1) : 1;
  const double restSizeInv = 1.0 / restSize;
  const double restSizeAdjust = static_cast<double>(restSize) / restSizeMinusOne;

  if (isTraining) {
    std::vector<sd::LongType > dim = {0};
    auto* sum = xAffected->reduceAlongDimension(reduce::Sum, &dim);
    *sum *= restSizeInv;
    mean->assign(sum);
    delete sum;
    *batchMean = *mean;
  } else
    *batchMean = 0.;

  auto* xCentered = (*xAffected) - (*mean);
  *xAffected -= *mean;

  if (isTraining) {
    int power = 2;
    xAffected->applyScalar(scalar::Pow, power, xAffected);
    std::vector<sd::LongType > dim = {0};

    auto* sum = xAffected->reduceAlongDimension(reduce::Sum, &dim);
    *sum *= restSizeInv;
    variance->assign(sum);
    delete sum;
    auto* varOutput = (*variance) * restSizeAdjust;
    batchVar->assign(varOutput);
    delete varOutput;
  } else
    *batchVar = 0.;

  // (*variance + epsilon).transform(transform::RSqrt) * (*scale), every operand in the outputs' type
  auto* variancePlusEps = (*variance) + epsilon;
  variancePlusEps->applyTransform(transform::RSqrt, variancePlusEps);
  auto* scaledVariance = (*variancePlusEps) * (*scale);
  delete variancePlusEps;

  auto* xScaled1 = (*xCentered) * (*scaledVariance);
  delete xCentered;
  delete scaledVariance;


  auto* xShifted1 = (*xScaled1) + (*offset);
  delete xScaled1;
  
  if (dataFormat) {
    // need to reshape from matrix to 4d then permute the ordering due to NWHC ordering
    auto* newShapePtr = xChannelsLast->getShapeAsVector();
    std::vector<LongType> newShape = *newShapePtr;
    delete newShapePtr;
    auto* reshaped = xShifted1->reshape(xChannelsLast->ordering(), newShape, true);  // use copy=true
    delete xShifted1;
    reshaped->permutei({0, 3, 1, 2}, 0, false);
    y->assign(reshaped);
    delete reshaped;

  } else {  // NHWC case
    // Reshape from 2D {restSize, iD} back to original 4D shape {bS, iH, iW, iD}
    auto* newShapePtr = x->getShapeAsVector();
    std::vector<LongType> newShape = *newShapePtr;
    delete newShapePtr;
    auto* reshaped = xShifted1->reshape(x->ordering(), newShape, true);  // use copy=true
    delete xShifted1;
    y->assign(reshaped);
    delete reshaped;
  }

  if (isTraining) {
    delete mean;
    delete variance;
  }

  if (xChannelsLast != x) {
    delete xChannelsLast;
  }
  delete xAffected;

  return sd::Status::OK;
}

DECLARE_SHAPE_FN(fused_batch_norm) {
  auto xShapeInfo = inputShape->at(0);
  auto scaleShapeInfo = inputShape->at(1);

  const bool dataFormat = (bool)INT_ARG(0);  // 0->NHWC, 1->NCHW
  const int iD = dataFormat ? xShapeInfo[2] : xShapeInfo[4];

  REQUIRE_TRUE(scaleShapeInfo[0] == 1 && scaleShapeInfo[1] == iD, 0,
               "CUSTOM_OP fused_batch_norm: wrong shape of input scale array, expected is [%i], but got %s instead", iD,
               ShapeUtils::shapeAsString(scaleShapeInfo).c_str());
  // y, the batch mean and the batch variance in one type: the join of the floating input types, or the central
  // output rule's floating type when no input is floating (joined_floating_output_type.h).
  const DataType outType = joinedFloatingOutputType(*getOpDescriptor(), *inputShape);
  auto yShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(outType, xShapeInfo);
  auto statisticShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(outType, scaleShapeInfo);
  return SHAPELIST(yShapeInfo, statisticShapeInfo, statisticShapeInfo);
}

}  // namespace ops
}  // namespace sd

#endif
