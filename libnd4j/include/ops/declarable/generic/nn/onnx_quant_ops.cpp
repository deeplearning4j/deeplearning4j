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

#include <system/op_boilerplate.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/onnx_quant.h>

#include <algorithm>
#include <vector>

namespace sd {
namespace ops {

// ============================================================================
// 1. dynamic_quantize_linear
// ============================================================================
#if NOT_EXCLUDED(OP_dynamic_quantize_linear)
CUSTOM_OP_IMPL(dynamic_quantize_linear, 1, 3, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = OUTPUT_VARIABLE(0);
  auto yScale = OUTPUT_VARIABLE(1);
  auto yZeroPoint = OUTPUT_VARIABLE(2);

  helpers::dynamicQuantizeLinear(block.launchContext(), x, y, yScale, yZeroPoint);
  return Status::OK;
}

DECLARE_SHAPE_FN(dynamic_quantize_linear) {
  auto xShape = inputShape->at(0);
  const auto xType = ArrayOptions::dataType(xShape);
  const auto scaleType = DataTypeUtils::isR(xType) ? xType : DataType::FLOAT32;

  std::vector<LongType> yDims(shape::rank(xShape));
  for (int i = 0; i < shape::rank(xShape); ++i) {
    yDims[i] = shape::sizeAt(xShape, i);
  }
  auto yShape = ConstantShapeHelper::getInstance().createShapeInfo(DataType::UINT8, 'c', yDims);
  auto scaleShape = ConstantShapeHelper::getInstance().scalarShapeInfo(scaleType);
  auto zpShape = ConstantShapeHelper::getInstance().scalarShapeInfo(DataType::UINT8);
  return SHAPELIST(yShape, scaleShape, zpShape);
}

DECLARE_TYPES(dynamic_quantize_linear) {
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS})
      ->setAllowedOutputTypes(0, {DataType::UINT8})
      ->setAllowedOutputTypes(1, {ALL_FLOATS})
      ->setAllowedOutputTypes(2, {DataType::UINT8});
}
#endif

// ============================================================================
// 2. matmul_integer
// ============================================================================
#if NOT_EXCLUDED(OP_matmul_integer)
CUSTOM_OP_IMPL(matmul_integer, 2, 1, false, 0, 0) {
  REQUIRE_TRUE(block.width() >= 2 && block.width() <= 7, 0,
               "matmul_integer: expected 2..7 inputs, got %i", block.width());
  auto a = INPUT_VARIABLE(0);
  auto b = INPUT_VARIABLE(1);
  auto aZp = (block.width() > 2 && !INPUT_VARIABLE(2)->isEmpty()) ? INPUT_VARIABLE(2) : nullptr;
  auto bZp = (block.width() > 3 && !INPUT_VARIABLE(3)->isEmpty()) ? INPUT_VARIABLE(3) : nullptr;
  auto aScale = (block.width() >= 6 && !INPUT_VARIABLE(4)->isEmpty()) ? INPUT_VARIABLE(4) : nullptr;
  auto bScale = (block.width() >= 6 && !INPUT_VARIABLE(5)->isEmpty()) ? INPUT_VARIABLE(5) : nullptr;
  auto bias = (block.width() >= 7 && !INPUT_VARIABLE(6)->isEmpty()) ? INPUT_VARIABLE(6) : nullptr;
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(a->rankOf() >= 1 && b->rankOf() >= 1, 0,
               "matmul_integer: A and B must have rank >= 1");

  helpers::matmulInteger(block.launchContext(), a, b, aZp, bZp, aScale, bScale, bias, output);
  return Status::OK;
}

DECLARE_SHAPE_FN(matmul_integer) {
  auto aShape = inputShape->at(0);
  auto bShape = inputShape->at(1);
  auto outDims = ShapeUtils::evalShapeForMatmul(aShape, bShape, false, false);
  const bool fusedFloat = (inputShape->size() >= 6);
  DataType outType = DataType::INT32;
  if (fusedFloat) {
    const auto scType = ArrayOptions::dataType(inputShape->at(4));
    outType = DataTypeUtils::isR(scType) ? scType : DataType::FLOAT32;
  }
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outType, 'c', outDims));
}

DECLARE_TYPES(matmul_integer) {
  getOpDescriptor()->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setAllowedInputTypes(2, {ALL_INTS, ALL_FLOATS})
      ->setAllowedInputTypes(3, {ALL_INTS, ALL_FLOATS})
      ->setAllowedInputTypes(4, {ALL_FLOATS})
      ->setAllowedInputTypes(5, {ALL_FLOATS})
      ->setAllowedInputTypes(6, {ALL_FLOATS})
      ->setAllowedOutputTypes(0, {DataType::INT32, ALL_FLOATS});
}
#endif

// ============================================================================
// 3. conv_integer
// ============================================================================
#if NOT_EXCLUDED(OP_conv_integer)
namespace {
static void resolveAutoPad1D(LongType inLen, LongType k, LongType s, LongType d,
                             int autoPadMode, LongType& pLeft, LongType& pRight, LongType& outLen) {
  const LongType effK = (k - 1) * d + 1;
  if (autoPadMode == 1 || autoPadMode == 2) {
    outLen = (inLen + s - 1) / s;
    const LongType totalPad = std::max<LongType>(0, (outLen - 1) * s + effK - inLen);
    if (autoPadMode == 1) {
      // SAME_UPPER: extra padding at end (pRight)
      pLeft = totalPad / 2;
      pRight = totalPad - pLeft;
    } else {
      // SAME_LOWER: extra padding at start (pLeft)
      pRight = totalPad / 2;
      pLeft = totalPad - pRight;
    }
  } else {
    outLen = (inLen + pLeft + pRight - effK) / s + 1;
  }
}
}  // namespace

CUSTOM_OP_IMPL(conv_integer, 2, 1, false, 0, 5) {
  REQUIRE_TRUE(block.width() >= 2 && block.width() <= 7, 0,
               "conv_integer: expected 2..7 inputs, got %i", block.width());
  auto x = INPUT_VARIABLE(0);
  auto w = INPUT_VARIABLE(1);
  auto xZp = (block.width() > 2 && !INPUT_VARIABLE(2)->isEmpty()) ? INPUT_VARIABLE(2) : nullptr;
  auto wZp = (block.width() > 3 && !INPUT_VARIABLE(3)->isEmpty()) ? INPUT_VARIABLE(3) : nullptr;
  auto xScale = (block.width() >= 6 && !INPUT_VARIABLE(4)->isEmpty()) ? INPUT_VARIABLE(4) : nullptr;
  auto wScale = (block.width() >= 6 && !INPUT_VARIABLE(5)->isEmpty()) ? INPUT_VARIABLE(5) : nullptr;
  auto bias = (block.width() >= 7 && !INPUT_VARIABLE(6)->isEmpty()) ? INPUT_VARIABLE(6) : nullptr;
  auto output = OUTPUT_VARIABLE(0);

  const int spatialDims = x->rankOf() - 2;
  REQUIRE_TRUE(spatialDims == 1 || spatialDims == 2, 0,
               "conv_integer: expected 3D (NCW) or 4D (NCHW) input, got rank %i", x->rankOf());

  LongType kH = 1, kW = 1, sH = 1, sW = 1, pTop = 0, pLeft = 0, pBottom = 0, pRight = 0, dH = 1, dW = 1, group = 1;
  int autoPadMode = 0;
  if (spatialDims == 1) {
    kW = INT_ARG_OR(0, w->sizeAt(2));
    sW = INT_ARG_OR(1, 1);
    pLeft = INT_ARG_OR(2, 0);
    pRight = INT_ARG_OR(3, pLeft);
    dW = INT_ARG_OR(4, 1);
    group = INT_ARG_OR(5, 1);
    autoPadMode = static_cast<int>(INT_ARG_OR(6, 0));
    LongType outW = 0;
    resolveAutoPad1D(x->sizeAt(2), kW, sW, dW, autoPadMode, pLeft, pRight, outW);
  } else {
    kH = INT_ARG_OR(0, w->sizeAt(2));
    kW = INT_ARG_OR(1, w->sizeAt(3));
    sH = INT_ARG_OR(2, 1);
    sW = INT_ARG_OR(3, 1);
    pTop = INT_ARG_OR(4, 0);
    pLeft = INT_ARG_OR(5, 0);
    pBottom = INT_ARG_OR(6, pTop);
    pRight = INT_ARG_OR(7, pLeft);
    dH = INT_ARG_OR(8, 1);
    dW = INT_ARG_OR(9, 1);
    group = INT_ARG_OR(10, 1);
    autoPadMode = static_cast<int>(INT_ARG_OR(11, 0));
    LongType outH = 0, outW = 0;
    resolveAutoPad1D(x->sizeAt(2), kH, sH, dH, autoPadMode, pTop, pBottom, outH);
    resolveAutoPad1D(x->sizeAt(3), kW, sW, dW, autoPadMode, pLeft, pRight, outW);
  }

  helpers::convInteger(block.launchContext(), x, w, xZp, wZp, xScale, wScale, bias, output,
                       spatialDims, kH, kW, sH, sW, pTop, pLeft, pBottom, pRight, dH, dW, group);
  return Status::OK;
}

DECLARE_SHAPE_FN(conv_integer) {
  auto xShape = inputShape->at(0);
  auto wShape = inputShape->at(1);
  const int rank = shape::rank(xShape);
  const int spatialDims = rank - 2;
  const LongType batch = shape::sizeAt(xShape, 0);
  const LongType cOut = shape::sizeAt(wShape, 0);

  const bool fusedFloat = (inputShape->size() >= 6);
  DataType outType = DataType::INT32;
  if (fusedFloat) {
    const auto scType = ArrayOptions::dataType(inputShape->at(4));
    outType = DataTypeUtils::isR(scType) ? scType : DataType::FLOAT32;
  }

  if (spatialDims == 1) {
    const LongType kW = INT_ARG_OR(0, shape::sizeAt(wShape, 2));
    const LongType sW = INT_ARG_OR(1, 1);
    LongType pLeft = INT_ARG_OR(2, 0);
    LongType pRight = INT_ARG_OR(3, pLeft);
    const LongType dW = INT_ARG_OR(4, 1);
    const int autoPadMode = static_cast<int>(INT_ARG_OR(6, 0));
    LongType outW = 0;
    resolveAutoPad1D(shape::sizeAt(xShape, 2), kW, sW, dW, autoPadMode, pLeft, pRight, outW);
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outType, 'c', {batch, cOut, outW}));
  } else {
    const LongType kH = INT_ARG_OR(0, shape::sizeAt(wShape, 2));
    const LongType kW = INT_ARG_OR(1, shape::sizeAt(wShape, 3));
    const LongType sH = INT_ARG_OR(2, 1);
    const LongType sW = INT_ARG_OR(3, 1);
    LongType pTop = INT_ARG_OR(4, 0);
    LongType pLeft = INT_ARG_OR(5, 0);
    LongType pBottom = INT_ARG_OR(6, pTop);
    LongType pRight = INT_ARG_OR(7, pLeft);
    const LongType dH = INT_ARG_OR(8, 1);
    const LongType dW = INT_ARG_OR(9, 1);
    const int autoPadMode = static_cast<int>(INT_ARG_OR(11, 0));
    LongType outH = 0, outW = 0;
    resolveAutoPad1D(shape::sizeAt(xShape, 2), kH, sH, dH, autoPadMode, pTop, pBottom, outH);
    resolveAutoPad1D(shape::sizeAt(xShape, 3), kW, sW, dW, autoPadMode, pLeft, pRight, outW);
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outType, 'c', {batch, cOut, outH, outW}));
  }
}

DECLARE_TYPES(conv_integer) {
  getOpDescriptor()->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setAllowedInputTypes(2, {ALL_INTS, ALL_FLOATS})
      ->setAllowedInputTypes(3, {ALL_INTS, ALL_FLOATS})
      ->setAllowedInputTypes(4, {ALL_FLOATS})
      ->setAllowedInputTypes(5, {ALL_FLOATS})
      ->setAllowedInputTypes(6, {ALL_FLOATS})
      ->setAllowedOutputTypes(0, {DataType::INT32, ALL_FLOATS});
}
#endif

}  // namespace ops
}  // namespace sd
