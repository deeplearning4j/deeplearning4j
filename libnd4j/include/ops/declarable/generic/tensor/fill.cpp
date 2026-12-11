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
#if NOT_EXCLUDED(OP_fill)

#include <ops/declarable/headers/parity_ops.h>
#include <system/env_functions.h>

namespace sd {
namespace ops {

// Helper template function to handle scalar fill value
template <typename T>
static void fillWithScalar(NDArray* output, NDArray* fillValue) {
  auto scalar = fillValue->e<T>(0);
  output->assign(scalar);
}

CUSTOM_OP_IMPL(fill, 1, 1, false, -2, 0) {
  auto shapeArray = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  auto w = block.width();
  auto i = block.numI();
  auto t = block.numT();
  auto b = block.numB();

  REQUIRE_TRUE(w > 1 || t > 0 || i > 0 || b > 0, 0,
               "Fill: either additional variable should exist, or scalar value should be present");

  if (output->isEmpty()) {
    // Empty output array - no-op
    return Status::OK;
  }

  if (w > 1) {
    auto fillValue = INPUT_VARIABLE(1);
    // If fill value is a scalar, use scalar broadcast assign
    if (fillValue->isScalar()) {
      BUILD_SINGLE_SELECTOR(output->dataType(), fillWithScalar, (output, fillValue), SD_COMMON_TYPES);
    } else {
      // A non-scalar value broadcasts into the output, trailing dimensions aligned, each
      // value dimension 1 or equal to the output's: the shared LayoutContract's BROADCAST
      // fill convention. assign() only reshapes equal lengths, so the broadcast Assign
      // kernels copy it; they take one dtype, so another value dtype converts first, as
      // the assign op does.
      const int lead = output->rankOf() - fillValue->rankOf();
      bool broadcasts = lead >= 0;
      for (int d = 0; broadcasts && d < fillValue->rankOf(); ++d)
        broadcasts = fillValue->sizeAt(d) == 1 || fillValue->sizeAt(d) == output->sizeAt(lead + d);
      REQUIRE_TRUE(broadcasts, 0, "Fill: value of shape %s does not broadcast into the output shape %s",
                   ShapeUtils::shapeAsString(fillValue).c_str(), ShapeUtils::shapeAsString(output).c_str());
      NDArray* source = fillValue->dataType() == output->dataType() ? fillValue : fillValue->cast(output->dataType());
      output->applyTrueBroadcast(BroadcastOpsTuple::Assign(), source, output);
      if (source != fillValue) delete source;
    }
  } else {
    if (t > 0) {
      output->assign(T_ARG(0));
    } else if (i > 0) {
      output->assign(INT_ARG(0));
    } else if (b > 0) {
      // The shape fn types a B-arg fill BOOL, so the value is the B-arg itself.
      bool value = B_ARG(0);
      output->assign(value);
    }
  }

  STORE_RESULT(output);

  return Status::OK;
};

DECLARE_TYPES(fill) {
  // ADR-0203 section 2: every output element is the constant fill.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);

  // TF Fill and ONNX ConstantOfShape fill any type, bool included; the scalar path dispatches
  // SD_COMMON_TYPES and the shape fn already types a B-arg fill BOOL.
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_INTS, ALL_FLOATS, BOOL})
      ->setAllowedOutputTypes({ALL_INTS, ALL_FLOATS, BOOL});
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE | OP_TRAIT_DATA_DEPENDENT);
  // Shape fn reads INPUT_VARIABLE(0) values as the target shape.
  getOpDescriptor()->setShapeValueInputs({0});
}

DECLARE_SHAPE_FN(fill) {
  auto shapeArray = INPUT_VARIABLE(0);

  // Determine data type first - check D_ARG (explicit dtype), then infer from value.
  // Must run before the empty-shapeArray scalar branch so Fill(dims=[], value=T)
  // produces a scalar of value's dtype rather than dims' integer dtype.
  DataType dataType;
  if (block.numD() > 0) {
    // Explicit dtype provided via DArgument - use it
    dataType = D_ARG(0);
  } else if (block.width() > 1) {
    dataType = ArrayOptions::dataType(inputShape->at(1));
  } else if (block.numT() > 0) {
    dataType = static_cast<sd::DataType>(sd::env_defaultFloatDataType());
  } else if (block.numI() > 0) {
    // Mirror range.cpp: widen to INT64 whenever the integer fill value exceeds INT32 range
    // so 64-bit iArgs (e.g. ctc_loss blank > INT32_MAX) are never silently truncated.
    const LongType fillVal = INT_ARG(0);
    dataType = (fillVal < DataTypeUtils::min<int>() || fillVal > DataTypeUtils::max<int>()) ? INT64 : INT32;
  } else if (block.numB() > 0) {
    dataType = BOOL;
  } else
    THROW_EXCEPTION("Fill: missing value to fill output array with");

  const LongType len = shape::length(inputShape->at(0));
  if (shape::isEmpty(inputShape->at(0))) {
    return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(dataType));
  }
  LongType *newShape = nullptr;
  ALLOCATE(newShape, block.getWorkspace(), shape::shapeInfoLength(len), sd::LongType);

  newShape[0] = len;
  bool hasZeros = false;
  LongType totalLen = 1;
  for (int e = 0; e < (int)len; e++) {
    newShape[e + 1] = shapeArray->e<LongType>(e);
    if(newShape[e + 1] == 0)
      hasZeros = true;
    totalLen *= newShape[e + 1];
  }

  // Handle empty arrays (shape with zeros) - use the correct data type from value
  // FIX: Always use the shape from shapeArray, even if totalLen is 0.
  // The ARRAY_EMPTY flag indicates the array has zero elements, but the shape
  // dimensions should still be preserved.
  if (hasZeros || totalLen < 1) {
    RELEASE(newShape, block.getWorkspace());
    std::vector<LongType> shapeOnly = shapeArray->asVectorT<LongType>();
    return SHAPELIST(ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(dataType, shapeOnly));
  }

  ShapeUtils::updateStridesAndType(newShape, dataType, 'c');

  auto result = CONSTANT(newShape);
  RELEASE(newShape, block.getWorkspace());
  return SHAPELIST(result);
};
}  // namespace ops
}  // namespace sd

#endif
