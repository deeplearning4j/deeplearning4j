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
// Created by george@skymind.io on 9/6/2018.
//

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/segment.h>
#if NOT_EXCLUDED(OP_unsorted_segment_sqrt_n)
namespace sd {
namespace ops {
CUSTOM_OP_IMPL(unsorted_segment_sqrt_n, 2, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto idxSegments = INPUT_VARIABLE(1);
  auto segmentedOutput = OUTPUT_VARIABLE(0);
  LongType numOfClasses = block.width() == 3 ? INPUT_VARIABLE(2)->e<LongType>(0) : INT_ARG(0);
  REQUIRE_TRUE(input->rankOf() >= 1, 0, "unsorted_segment_sqrt_n: the input should have rank >= 1, but it is a scalar.");
  REQUIRE_TRUE(idxSegments->rankOf() >= 1 && idxSegments->lengthOf() >= 1, 0,
               "unsorted_segment_sqrt_n: segment indexes array should be a non-empty array, but it has rank %i.",
               idxSegments->rankOf());
  REQUIRE_TRUE(numOfClasses >= 0, 0, "unsorted_segment_sqrt_n: the number of segments should not be negative, but it is %lld.",
               static_cast<long long>(numOfClasses));
  REQUIRE_TRUE(idxSegments->lengthOf() == input->sizeAt(0), 0,
               "unsorted_segment_sqrt_n: segment indexes array length should be equal to the input first dimension, but "
               "%ld != %ld.",
               idxSegments->lengthOf(), input->sizeAt(0));
  REQUIRE_TRUE(segmentedOutput->isR(), 0,
               "unsorted_segment_sqrt_n: the output type (%s) should be a floating point type.",
               DataTypeUtils::asString(segmentedOutput->dataType()).c_str());

  LongType wrong;
  REQUIRE_TRUE(helpers::unsortedSegmentIndicesValidate(block.launchContext(), idxSegments, numOfClasses, wrong), 0,
               "unsorted_segment_sqrt_n: segment indices should be in range [0, %lld), but the id %lld is not.",
               static_cast<long long>(numOfClasses), static_cast<long long>(wrong));
  helpers::unsortedSegmentSqrtNFunctor(block.launchContext(), input, idxSegments, numOfClasses, segmentedOutput);
  return Status::OK;
}

DECLARE_SHAPE_FN(unsorted_segment_sqrt_n) {
  auto in = inputShape->at(0);
  int outRank = shape::rank(in);
  LongType* outputShape = nullptr;
  LongType numOfClasses = block.width() == 3 ? INPUT_VARIABLE(2)->e<LongType>(0) : INT_ARG(0);
  if (numOfClasses < 0) numOfClasses = 0;

  if (shape::rank(in) >= 2) {
    ALLOCATE(outputShape, block.getWorkspace(), shape::shapeInfoLength(outRank), sd::LongType);
    outputShape[0] = outRank;
    outputShape[1] = numOfClasses;
    for (LongType i = 1; i < outRank; i++) outputShape[i + 1] = shape::sizeAt(in, i);

    ShapeUtils::updateStridesAndType(outputShape, DataTypeUtils::pickFloatingType(ArrayOptions::dataType(in)),
                                     shape::order(in));

  } else {
    ALLOCATE(outputShape, block.getWorkspace(), shape::shapeInfoLength(1), sd::LongType);
    outputShape[0] = 1;
    outputShape[1] = numOfClasses;
    ShapeUtils::updateStridesAndType(outputShape, DataTypeUtils::pickFloatingType(ArrayOptions::dataType(in)),
                                     shape::order(in));
  }

  auto outputShapeInfo = CONSTANT(outputShape);
  RELEASE(outputShape, block.getWorkspace());
  return SHAPELIST(outputShapeInfo);
}
DECLARE_TYPES(unsorted_segment_sqrt_n) {
  // The segment ids (input 1) are an INDEX input (ADR-0166 "Input roles"); input 2 stays SHAPE (numSegments).
  getOpDescriptor()->addInputRole(InputRole::INDEX, {1}, 2);
  // HOST_READBACK: the 3-input form reads its class-count input on the host (e<>). The id check itself never waits:
  // device ids record a violation in the device's KernelStatusRecord (helpers/cuda/segment.cu).
  // VALUE_DEPENDENT_SHAPE: unlike segment_sum's idxVector (a full, data-sized scan -- genuinely
  // DYNAMIC_OUTPUT_SIZE, never a tiny control), numOfClasses here is an explicit, single-element
  // count input (the 3-input form's INPUT_VARIABLE(2), read by both the op and its shape fn to
  // size output dim 0) -- a tiny shape-value control exactly like top_k's k, not a runtime scan.
  // DATA_MOVEMENT: the ids address the output rows the data rows fold into (an INDIRECT SCATTER row).
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT |
                               OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_HOST_READBACK | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  getOpDescriptor()
      ->setAllowedOutputTypes({ALL_FLOATS})
      // ADR 0132: integer data sums in DOUBLE (AccFloat) into a floating output, as for
      // unsorted_segment_mean; the helpers dispatch every numeric input type.
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setSameMode(false)
      ->setShapeValueInputs({2});
}

CUSTOM_OP_IMPL(unsorted_segment_sqrt_n_bp, 3, 2, false, 0, 1) {
  auto input = INPUT_VARIABLE(0);
  auto indices = INPUT_VARIABLE(1);
  auto gradOut = INPUT_VARIABLE(2);
  auto output = OUTPUT_VARIABLE(0);
  auto outIndices = OUTPUT_VARIABLE(1);
  const LongType numOfClasses = INT_ARG(0);
  REQUIRE_TRUE(input->rankOf() >= 1, 0, "unsorted_segment_sqrt_n_bp: the input should have rank >= 1, but it is a scalar.");
  REQUIRE_TRUE(indices->lengthOf() == input->sizeAt(0), 0,
               "unsorted_segment_sqrt_n_bp: segment indexes array length should be equal to the input first dimension, but "
               "%lld != %lld.",
               static_cast<long long>(indices->lengthOf()), static_cast<long long>(input->sizeAt(0)));
  REQUIRE_TRUE(gradOut->rankOf() == input->rankOf(), 0,
               "unsorted_segment_sqrt_n_bp: the gradient should have the rank of the input, but %i != %i.",
               gradOut->rankOf(), input->rankOf());
  for (LongType d = 1; d < input->rankOf(); ++d) {
    REQUIRE_TRUE(gradOut->sizeAt(d) == input->sizeAt(d), 0,
                 "unsorted_segment_sqrt_n_bp: the gradient and the input should have equal dimensions after the first, but "
                 "dimension %lld is %lld != %lld.",
                 static_cast<long long>(d), static_cast<long long>(gradOut->sizeAt(d)),
                 static_cast<long long>(input->sizeAt(d)));
  }
  // the gradient reads gradOut in the output's type; the input only lends its shape (ADR-0132)
  const helpers::SegmentOperandInType gradAsOut(gradOut, output->dataType());
  outIndices->assign(indices);
  return helpers::unsortedSegmentSqrtNFunctorBP(block.launchContext(), input, indices, gradAsOut.get(), numOfClasses,
                                                output);
}
DECLARE_TYPES(unsorted_segment_sqrt_n_bp) {
  // The segment ids (input 1) are an INDEX input (ADR-0166 "Input roles").
  getOpDescriptor()->addInputRole(InputRole::INDEX, {1}, 3);
  // DATA_MOVEMENT: the ids address the gradient row each data row reads (an INDIRECT SCATTER row).
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD | OP_TRAIT_DATA_DEPENDENT |
                               OP_TRAIT_DATA_MOVEMENT);
  // The shape function reads the input's and the ids' shapes, never a value.
  getOpDescriptor()->setShapeValueInputs({});
  getOpDescriptor()
      ->setAllowedOutputTypes(0, {ALL_FLOATS})
      ->setAllowedOutputTypes(1, {ALL_INTS})
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setAllowedInputTypes(2, {ALL_FLOATS, ALL_INTS})
      ->setSameMode(false);
}

DECLARE_SHAPE_FN(unsorted_segment_sqrt_n_bp) {
  auto in = inputShape->at(0);
  auto inIdx = inputShape->at(1);
  // ADR 0132: the gradient of the input has the input's shape and the gradient's type. The forward
  // sqrt_n of an integer input is floating, and the gradient never reads the input's values.
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(inputShape->at(2)), in),
                   CONSTANT(inIdx));
}

}  // namespace ops
}  // namespace sd

#endif
