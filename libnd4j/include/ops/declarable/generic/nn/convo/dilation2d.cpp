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
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_dilation2d)

#include <ops/declarable/headers/convo.h>
#include <ops/declarable/helpers/dilation2d.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(dilation2d, 2, 1, false, 0, 1) {
  auto input = INPUT_VARIABLE(0);
  auto weights = INPUT_VARIABLE(1);

  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() == 4, 0, "Dilation2D: input should be 4D");
  REQUIRE_TRUE(weights->rankOf() == 3, 0, "Dilation2D: weights should be 3D");
  // the helpers read the weights and write the output as the type of the input
  REQUIRE_TRUE(weights->dataType() == input->dataType() && output->dataType() == input->dataType(), 0,
               "Dilation2D: the weights and the output must have the data type of the input, %s, but got %s and %s",
               DataTypeUtils::asString(input->dataType()).c_str(), DataTypeUtils::asString(weights->dataType()).c_str(),
               DataTypeUtils::asString(output->dataType()).c_str());

  const LongType bS = input->sizeAt(0);
  const LongType iC = input->sizeAt(3);
  const bool isSameShape = INT_ARG(0) == 1;

  REQUIRE_TRUE(input->sizeAt(3) == weights->sizeAt(2), 0,
               "Dilation2D: number of input channels doesn't match number of channels in weights: %i vs %i",
               input->sizeAt(3), weights->sizeAt(2));

  std::vector<sd::LongType> strides(4);
  std::vector<sd::LongType> rates(4);

  if (block.width() > 2) {
    REQUIRE_TRUE(block.width() >= 4, 0, "Dilation2D: number of input arrays should be 4 at least");

    auto r = INPUT_VARIABLE(2);
    auto s = INPUT_VARIABLE(3);

    strides = s->template asVectorT<sd::LongType>();
    rates = r->template asVectorT<sd::LongType>();
  } else {
    REQUIRE_TRUE(block.numI() >= 9, 0, "Dilation2D: number of Int arguments should be 9 at least");

    int e = 1;
    for (int cnt = 0; cnt < 4; cnt++) rates[cnt] = INT_ARG(e++);

    for (int cnt = 0; cnt < 4; cnt++) strides[cnt] = INT_ARG(e++);
  }

  sd::LongType sH = 0, sW = 0;
  sd::LongType dH = 0, dW = 0;
  sd::LongType pH = 0, pW = 0;
  sd::LongType oH = 0, oW = 0;

  helpers::dilation_hw(block.launchContext(), input->shapeInfo(), weights->shapeInfo(), strides, rates, isSameShape,
                       &sH, &sW, &pH, &pW, &dH, &dW, &oH, &oW);

  REQUIRE_TRUE(oH > 0 && oW > 0, 0, "Dilation2D: outY and outX should have positive values, but got [%i, %i] instead",
               oH, oW);

  helpers::dilation2d(block.launchContext(), input, weights, output, sH, sW, pH, pW, dH, dW);

  return sd::Status::OK;
}

DECLARE_TYPES(dilation2d) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the max-plus fold of FP8 values is exact in FLOAT32,
  // and the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
  // The output's dtype is forced to the input's dtype (DECLARE_SHAPE_FN + the REQUIRE_TRUE
  // above), and the CPU/CUDA kernels now instantiate every SD_COMMON_TYPES dtype (max-fold over
  // input+weight is exact native arithmetic for every integer width and BOOL, not just floats;
  // see helpers/cpu/dilation2d.cpp and helpers/max_fold_seed.h), so the descriptor must admit the
  // same set rather than rejecting a correctly computed non-float output.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes(
      {ALL_FLOATS, ALL_INTS, sd::DataType::BOOL});
  // The shape function reads the rates and the strides, inputs 2 and 3 of the four-input form.
  getOpDescriptor()->setShapeValueInputs({2, 3});
}

DECLARE_SHAPE_FN(dilation2d) {
  auto input = inputShape->at(0);
  auto weights = inputShape->at(1);

  // the sizes below are read at dims 0..3 of the input and 0..2 of the weights
  REQUIRE_TRUE(shape::rank(input) == 4, 0, "Dilation2D: input should be 4D");
  REQUIRE_TRUE(shape::rank(weights) == 3, 0, "Dilation2D: weights should be 3D");

  // the output has the data type of the input, which the weights share
  REQUIRE_TRUE(ArrayOptions::dataType(weights) == ArrayOptions::dataType(input), 0,
               "Dilation2D: the weights must have the data type of the input, %s, but got %s",
               DataTypeUtils::asString(ArrayOptions::dataType(input)).c_str(),
               DataTypeUtils::asString(ArrayOptions::dataType(weights)).c_str());

  const sd::LongType bS = shape::sizeAt(input, static_cast<sd::LongType>(0));
  const sd::LongType iC = shape::sizeAt(input, static_cast<sd::LongType>(3));
  const bool isSameShape = INT_ARG(0) == 1;

  REQUIRE_TRUE(iC == shape::sizeAt(weights, static_cast<sd::LongType>(2)), 0,
               "Dilation2D: number of input channels doesn't match number of channels in weights: %lld vs %lld",
               (long long)iC, (long long)shape::sizeAt(weights, static_cast<sd::LongType>(2)));

  std::vector<sd::LongType> strides(4);
  std::vector<sd::LongType> rates(4);

  if (block.width() > 2) {
    // the same contract as the op body: the rates and the strides are the 3rd and 4th inputs
    REQUIRE_TRUE(block.width() >= 4, 0, "Dilation2D: number of input arrays should be 4 at least");

    auto r = INPUT_VARIABLE(2);
    auto s = INPUT_VARIABLE(3);

    strides = s->template asVectorT<sd::LongType>();
    rates = r->template asVectorT<sd::LongType>();
  } else {
    // the op body fails without them, a scalar placeholder shape here would only hide that
    REQUIRE_TRUE(block.numI() >= 9, 0, "Dilation2D: number of Int arguments should be 9 at least");

    int e = 1;
    for (int cnt = 0; cnt < 4; cnt++) rates[cnt] = INT_ARG(e++);

    for (int cnt = 0; cnt < 4; cnt++) strides[cnt] = INT_ARG(e++);
  }

  sd::LongType sH = 0, sW = 0;
  sd::LongType dH = 0, dW = 0;
  sd::LongType pH = 0, pW = 0;
  sd::LongType oH = 0, oW = 0;

  helpers::dilation_hw(block.launchContext(), input, weights, strides, rates, isSameShape, &sH, &sW, &pH, &pW, &dH, &dW,
                       &oH, &oW);

  // the op body rejects the same cases (dilation_hw leaves oH / oW at 0 when it fails)
  REQUIRE_TRUE(oH > 0 && oW > 0, 0, "Dilation2D: outY and outX should have positive values, but got [%lld, %lld] instead",
               (long long)oH, (long long)oW);

  std::array<sd::LongType, 4> shape = {{bS, oH, oW, iC}};
  auto newShape =
      ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(input), 'c', 4, shape.data(),0);
  return SHAPELIST(newShape);
}
}  // namespace ops
}  // namespace sd

#endif
