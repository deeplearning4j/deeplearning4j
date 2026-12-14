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
// Created by GS <sgazeos@gmail.com> at 3/30/2018
//

#include <helpers/ConstantShapeHelper.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/image_suppression.h>

#include <algorithm>
#include <limits>

namespace sd {
namespace ops {
#if NOT_EXCLUDED(OP_non_max_suppression) || NOT_EXCLUDED(OP_non_max_suppression_v3) || \
    NOT_EXCLUDED(OP_non_max_suppression_overlaps)
namespace helpers {

// Argument and input names are the op-def descriptor names (libnd4j-gen reads them through these helpers), which
// the TensorFlow and ONNX import rules map: maxOutputSize, scales (the scores input), overlapThreshold, scoreThreshold.
static LongType nonMaxSuppressionMaxOut(graph::Context& block, const char* opName) {
  LongType maxOutputSize = 0;
  if (block.width() > 2)
    maxOutputSize = INPUT_VARIABLE(2)->e<LongType>(0);
  else if (!block.getIArguments()->empty())
    maxOutputSize = INT_ARG(0);
  else
    REQUIRE_TRUE(false, 0, "%s: the max output size is neither input 2 nor an integer argument", opName);
  REQUIRE_TRUE(maxOutputSize >= 0, 0, "%s: the max output size must be non-negative, but %lld was given", opName,
               static_cast<long long>(maxOutputSize));
  return maxOutputSize;
}

static LongType nonMaxSuppressionCapacity(LongType maxOut, LongType numBoxes) {
  return maxOut < numBoxes ? maxOut : numBoxes;
}

Status nonMaxSuppressionOp(graph::Context& block, NmsVariant variant, NDArray* output, const char* opName) {
  auto boxes = INPUT_VARIABLE(0);
  auto scales = INPUT_VARIABLE(1);
  const LongType maxOutputSize = nonMaxSuppressionMaxOut(block, opName);

  double overlapThreshold = 0.5;
  double scoreThreshold = -std::numeric_limits<double>::infinity();
  if (block.width() > 3)
    overlapThreshold = INPUT_VARIABLE(3)->e<double>(0);
  else if (!block.getTArguments()->empty())
    overlapThreshold = T_ARG(0);
  if (block.width() > 4)
    scoreThreshold = INPUT_VARIABLE(4)->e<double>(0);
  else if (block.getTArguments()->size() > 1)
    scoreThreshold = T_ARG(1);

  REQUIRE_TRUE(boxes->rankOf() == 2, 0, "%s: boxes must be rank 2, but rank %i was given", opName, boxes->rankOf());
  const LongType numBoxes = boxes->sizeAt(0);
  if (variant == NmsVariant::OVERLAPS) {
    REQUIRE_TRUE(boxes->sizeAt(1) == numBoxes, 0, "%s: the overlaps matrix must be square, but {%lld, %lld} was given",
                 opName, static_cast<long long>(numBoxes), static_cast<long long>(boxes->sizeAt(1)));
  } else {
    REQUIRE_TRUE(boxes->sizeAt(1) == 4, 0, "%s: boxes must have 4 coordinates per row, but %lld were given", opName,
                 static_cast<long long>(boxes->sizeAt(1)));
    REQUIRE_TRUE(overlapThreshold >= 0. && overlapThreshold <= 1., 0,
                 "%s: the IoU threshold must be in [0, 1], but %f was given", opName, overlapThreshold);
  }
  REQUIRE_TRUE(scales->rankOf() == 1 && scales->lengthOf() == numBoxes, 0,
               "%s: scores must be a vector of %lld elements, but a rank %i array of %lld elements was given", opName,
               static_cast<long long>(numBoxes), scales->rankOf(), static_cast<long long>(scales->lengthOf()));
  REQUIRE_TRUE(boxes->dataType() == scales->dataType(), 0,
               "%s: boxes and scores must have the same data type, but %s and %s were given", opName,
               DataTypeUtils::asString(boxes->dataType()).c_str(), DataTypeUtils::asString(scales->dataType()).c_str());
  REQUIRE_TRUE(DataTypeUtils::isR(boxes->dataType()), 0, "%s: boxes and scores must be floating point, but %s was given",
               opName, DataTypeUtils::asString(boxes->dataType()).c_str());
  REQUIRE_TRUE(numBoxes <= static_cast<LongType>(std::numeric_limits<int>::max()), 0,
               "%s: %lld boxes exceed the INT32 range of the selected indices", opName,
               static_cast<long long>(numBoxes));

  const LongType capacity = nonMaxSuppressionCapacity(maxOutputSize, numBoxes);
  REQUIRE_TRUE(output->dataType() == INT32, 0, "%s: the selected indices are INT32, but the output is %s", opName,
               DataTypeUtils::asString(output->dataType()).c_str());
  REQUIRE_TRUE(output->lengthOf() == capacity && (capacity == 0 || output->rankOf() == 1), 0,
               "%s: the output must be the capacity vector [min(maxOut, N)] = [%lld], but a rank %i array of %lld "
               "elements was given",
               opName, static_cast<long long>(capacity), output->rankOf(), static_cast<long long>(output->lengthOf()));
  if (capacity == 0) return Status::OK;
  REQUIRE_TRUE(capacity == 1 || output->strideAt(0) == 1, 0,
               "%s: the output vector must have unit stride, but stride %lld was given", opName,
               static_cast<long long>(output->strideAt(0)));

  NDArray count(INT64, block.launchContext());
  nonMaxSuppression(block.launchContext(), variant, boxes, scales, overlapThreshold, scoreThreshold, output, &count);

  // Stage 1 of runtime-sized outputs: the host reads the device-written count once and
  // narrows the output view. The backend rejects CUDA graph capture before launching.
  const LongType selected = count.e<LongType>(0);
  REQUIRE_TRUE(selected >= 0 && selected <= capacity, 0,
               "%s: the backend reported %lld selected boxes for a capacity of %lld", opName,
               static_cast<long long>(selected), static_cast<long long>(capacity));
  if (selected < capacity) {
    std::vector<LongType> emptyShape = {0};
    output->setShapeInfo(selected == 0
                             ? ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(INT32, emptyShape)
                             : ConstantShapeHelper::getInstance().vectorShapeInfo(selected, INT32));
  }
  return Status::OK;
}

ShapeList* nonMaxSuppressionShape(ShapeList* inputShape, graph::Context& block, const char* opName) {
  auto in = inputShape->at(0);
  REQUIRE_TRUE(shape::rank(in) == 2, 0, "%s: boxes must be rank 2, but rank %i was given", opName, shape::rank(in));
  const LongType capacity = nonMaxSuppressionCapacity(nonMaxSuppressionMaxOut(block, opName), shape::sizeAt(in, 0));
  if (capacity == 0) {
    std::vector<LongType> emptyShape = {0};
    return SHAPELIST(ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(INT32, emptyShape));
  }
  return SHAPELIST(ConstantShapeHelper::getInstance().vectorShapeInfo(capacity, INT32));
}

}  // namespace helpers
#endif

#if NOT_EXCLUDED(OP_non_max_suppression)
CUSTOM_OP_IMPL(non_max_suppression, 2, 1, false, 0, 0) {
  return helpers::nonMaxSuppressionOp(block, helpers::NmsVariant::V2, OUTPUT_VARIABLE(0), "non_max_suppression");
}

DECLARE_SHAPE_FN(non_max_suppression) {
  return helpers::nonMaxSuppressionShape(inputShape, block, "non_max_suppression");
}

DECLARE_TYPES(non_max_suppression) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})
      ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedInputTypes(2, {ALL_INTS})
      ->setAllowedInputTypes(3, {ALL_FLOATS})
      ->setAllowedInputTypes(4, {ALL_FLOATS})
      ->setAllowedOutputTypes({INT32});
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_DYNAMIC_OUTPUT_SIZE);
}
#endif

#if NOT_EXCLUDED(OP_non_max_suppression_v3)
CUSTOM_OP_IMPL(non_max_suppression_v3, 2, 1, false, 0, 0) {
  return helpers::nonMaxSuppressionOp(block, helpers::NmsVariant::V3, OUTPUT_VARIABLE(0), "non_max_suppression_v3");
}

DECLARE_SHAPE_FN(non_max_suppression_v3) {
  return helpers::nonMaxSuppressionShape(inputShape, block, "non_max_suppression_v3");
}

DECLARE_TYPES(non_max_suppression_v3) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})
      ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedInputTypes(2, {ALL_INTS})
      ->setAllowedInputTypes(3, {ALL_FLOATS})
      ->setAllowedInputTypes(4, {ALL_FLOATS})
      ->setAllowedOutputTypes({INT32});
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_DYNAMIC_OUTPUT_SIZE);
}
#endif

}  // namespace ops
}  // namespace sd
