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
// Created by GS <sgazeos@gmail.com> at 2/20/18
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_max_pool_with_argmax)

#include <ops/declarable/headers/convo.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/max_pooling.h>

namespace sd {
namespace ops {

// 0,1 - kernel Height/Width; 2,3 - stride Height/Width; 4,5 - pad Height/Width; 6,7 - dilation Height/Width; 8 - same
// mode; 9 - extraParam0 (unused by MAX, reserved so isNCHW keeps the same slot every pooling op uses); 10 - isNCHW
// (optional, 1-NCHW/0-NHWC, defaults to NCHW). bArg(0) - includeBatchInIndex (optional, defaults to false), matching
// the TensorFlow MaxPoolWithArgmax contract.
CUSTOM_OP_IMPL(max_pool_with_argmax, 1, 2, false, 0, 9) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_NULLIFIED(0);
  auto indices = OUTPUT_NULLIFIED(1);

  REQUIRE_TRUE(x->rankOf() == 4, 0, "max_pool_with_argmax: Input should have rank of 4, but got %i instead",
               x->rankOf());

  const LongType dH = INT_ARG(6);
  const LongType dW = INT_ARG(7);
  REQUIRE_TRUE(dH != 0 && dW != 0, 0, "max_pool_with_argmax: dilation must not be zero, but got instead {%i, %i}",
               dH, dW);

  auto argI = *(block.getIArguments());

  int isNCHW = block.getIArguments()->size() > 10 ? !INT_ARG(10) : 1;  // INT_ARG(10): 1-NHWC, 0-NCHW
  bool includeBatchInIndex = block.numB() > 0 ? B_ARG(0) : false;

  if (!isNCHW) {
    std::vector<sd::LongType> perm = {0, 3, 1, 2};
    x = x->permute(perm, false, false);              // [bS, iH, iW, iC] -> [bS, iC, iH, iW]
    z = z->permute(perm, false, false);               // [bS, oH, oW, iC] -> [bS, iC, oH, oW]
    indices = indices->permute(perm, false, false);   // same layout as z
  }

  helpers::maxPoolingFunctor(block.launchContext(), block, x, z, argI, indices, includeBatchInIndex);

  if (!isNCHW) {
    delete x;
    delete z;
    delete indices;
  }

  return Status::OK;
}

DECLARE_TYPES(max_pool_with_argmax) {
  // FP8 values compute in FLOAT32 and round once (ADR-0166); maxpool2d's reason for not copying bytes.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
  // maxPoolingFunctor_ (helpers/cpu/max_pooling.cpp) instantiates its values/input template over
  // SD_COMMON_TYPES, which includes BOOL: WindowMaxFold<bool> (the first tap seeds the fold, the
  // first NaN wins, a strictly greater tap replaces it) is a correct max-fold (logical OR) over a
  // bool window, same as dilation2d/max_pool_with_argmax's sibling pooling ops. Widen output0
  // (the pooled values, same dtype as the input) to match.
  getOpDescriptor()
      ->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, {ALL_FLOATS, ALL_INTS, sd::DataType::BOOL})
      ->setAllowedOutputTypes(1, {ALL_INDICES});
}

DECLARE_SHAPE_FN(max_pool_with_argmax) {
  auto inShape = inputShape->at(0);
  auto shapeOf = shape::shapeOf(inShape);

  const LongType kH = INT_ARG(0);
  const LongType kW = INT_ARG(1);
  const LongType sH = INT_ARG(2);
  const LongType sW = INT_ARG(3);
  LongType pH = INT_ARG(4);
  LongType pW = INT_ARG(5);
  const LongType dH = INT_ARG(6);
  const LongType dW = INT_ARG(7);
  const bool isSameMode = INT_ARG(8);

  REQUIRE_TRUE(dH != 0 && dW != 0, 0, "max_pool_with_argmax: dilation must not be zero, but got instead {%i, %i}",
               dH, dW);

  int isNCHW = block.getIArguments()->size() > 10 ? !INT_ARG(10) : 1;  // INT_ARG(10): 1-NHWC, 0-NCHW

  LongType bS = shapeOf[0];
  LongType iC = isNCHW ? shapeOf[1] : shapeOf[3];
  LongType iH = isNCHW ? shapeOf[2] : shapeOf[1];
  LongType iW = isNCHW ? shapeOf[3] : shapeOf[2];

  char order = shape::order(inShape);  // output order must be equal to input order

  // calculate output Height/Width
  LongType oH, oW;
  ConvolutionUtils::calcOutSizePool2D(oH, oW, kH, kW, sH, sW, pH, pW, dH, dW, iH, iW, isSameMode);

  LongType newShape[4];
  newShape[0] = bS;
  if (isNCHW) {
    newShape[1] = iC;
    newShape[2] = oH;
    newShape[3] = oW;
  } else {
    newShape[1] = oH;
    newShape[2] = oW;
    newShape[3] = iC;
  }

  // First shape info uses original data type from 'in'
  auto valuesShape = ConstantShapeHelper::getInstance()
                          .bufferForShapeInfo(ArrayOptions::dataType(inShape), order, 4, newShape)
                          ->primary();
  // Second one needs to be cast to dtype, same pooled shape as the values output
  auto dtype = block.numD() ? D_ARG(0) : INT64;
  auto indicesShape = ConstantShapeHelper::getInstance().castToDataType(valuesShape, dtype);

  return SHAPELIST(valuesShape, indicesShape);
}
}  // namespace ops
}  // namespace sd

#endif
