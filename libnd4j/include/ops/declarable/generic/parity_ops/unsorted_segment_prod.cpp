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
#if NOT_EXCLUDED(OP_unsorted_segment_prod)
namespace sd {
namespace ops {
CUSTOM_OP_IMPL(unsorted_segment_prod, 2, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto idxSegments = INPUT_VARIABLE(1);
  auto segmentedOutput = OUTPUT_VARIABLE(0);
  LongType numOfClasses = block.width() == 3 ? INPUT_VARIABLE(2)->e<LongType>(0) : INT_ARG(0);
  REQUIRE_TRUE(input->rankOf() >= 1, 0, "unsorted_segment_prod: the input should have rank >= 1, but it is a scalar.");
  REQUIRE_TRUE(idxSegments->rankOf() >= 1 && idxSegments->lengthOf() >= 1, 0,
               "unsorted_segment_prod: segment indexes array should be a non-empty array, but it has rank %i.",
               idxSegments->rankOf());
  REQUIRE_TRUE(numOfClasses >= 0, 0, "unsorted_segment_prod: the number of segments should not be negative, but it is %lld.",
               static_cast<long long>(numOfClasses));
  REQUIRE_TRUE(idxSegments->lengthOf() == input->sizeAt(0), 0,
               "unsorted_segment_prod: segment indexes array length should be equal to the input first dimension, but "
               "%ld != %ld.",
               idxSegments->lengthOf(), input->sizeAt(0));
  REQUIRE_TRUE(segmentedOutput->dataType() == input->dataType(), 0,
               "unsorted_segment_prod: the output type (%s) should be the input type (%s).",
               DataTypeUtils::asString(segmentedOutput->dataType()).c_str(),
               DataTypeUtils::asString(input->dataType()).c_str());

  LongType wrong;
  REQUIRE_TRUE(helpers::unsortedSegmentIndicesValidate(block.launchContext(), idxSegments, numOfClasses, wrong), 0,
               "unsorted_segment_prod: segment indices should be in range [0, %lld), but the id %lld is not.",
               static_cast<long long>(numOfClasses), static_cast<long long>(wrong));
  helpers::unsortedSegmentProdFunctor(block.launchContext(), input, idxSegments, numOfClasses, segmentedOutput);
  return Status::OK;
}

DECLARE_SHAPE_FN(unsorted_segment_prod) {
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

    ShapeUtils::updateStridesAndType(outputShape, in, shape::order(in));

  } else {
    ALLOCATE(outputShape, block.getWorkspace(), shape::shapeInfoLength(1), sd::LongType);
    outputShape[0] = 1;
    outputShape[1] = numOfClasses;
    ShapeUtils::updateStridesAndType(outputShape, in, shape::order(in));
  }

  auto outputShapeInfo = CONSTANT(outputShape);
  RELEASE(outputShape, block.getWorkspace());
  return SHAPELIST(outputShapeInfo);
}
DECLARE_TYPES(unsorted_segment_prod) {
  // The segment ids (input 1) are an INDEX input (ADR-0166 "Input roles"); input 2 stays SHAPE (numSegments).
  getOpDescriptor()->addInputRole(InputRole::INDEX, {1}, 2);
  // HOST_READBACK: the 3-input form reads its class-count input on the host (e<>). The id check itself never waits:
  // device ids record a violation in the device's KernelStatusRecord (helpers/cuda/segment.cu).
  // VALUE_DEPENDENT_SHAPE: unlike segment_prod's idxVector (a full, data-sized scan -- genuinely
  // DYNAMIC_OUTPUT_SIZE, never a tiny control), numOfClasses here is an explicit, single-element
  // count input (the 3-input form's INPUT_VARIABLE(2), read by both the op and its shape fn to
  // size output dim 0) -- a tiny shape-value control exactly like top_k's k, not a runtime scan.
  // DATA_MOVEMENT: the ids address the output rows the data rows fold into (an INDIRECT SCATTER row).
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT |
                               OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_HOST_READBACK | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  getOpDescriptor()
      ->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS})
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_INDICES})
      ->setSameMode(false)
      ->setShapeValueInputs({2});
}

CUSTOM_OP_IMPL(unsorted_segment_prod_bp, 3, 2, false, 0, 1) {
  auto input = INPUT_VARIABLE(0);
  auto indices = INPUT_VARIABLE(1);
  auto gradOut = INPUT_VARIABLE(2);
  auto output = OUTPUT_VARIABLE(0);
  auto outIndices = OUTPUT_VARIABLE(1);
  const LongType numOfClasses = block.width() == 4 ? INPUT_VARIABLE(3)->e<LongType>(0) : INT_ARG(0);
  REQUIRE_TRUE(input->rankOf() >= 1, 0, "unsorted_segment_prod_bp: the input should have rank >= 1, but it is a scalar.");
  REQUIRE_TRUE(indices->lengthOf() == input->sizeAt(0), 0,
               "unsorted_segment_prod_bp: segment indexes array length should be equal to the input first dimension, but "
               "%lld != %lld.",
               static_cast<long long>(indices->lengthOf()), static_cast<long long>(input->sizeAt(0)));
  REQUIRE_TRUE(gradOut->rankOf() == input->rankOf(), 0,
               "unsorted_segment_prod_bp: the gradient should have the rank of the input, but %i != %i.",
               gradOut->rankOf(), input->rankOf());
  for (LongType d = 1; d < input->rankOf(); ++d) {
    REQUIRE_TRUE(gradOut->sizeAt(d) == input->sizeAt(d), 0,
                 "unsorted_segment_prod_bp: the gradient and the input should have equal dimensions after the first, but "
                 "dimension %lld is %lld != %lld.",
                 static_cast<long long>(d), static_cast<long long>(gradOut->sizeAt(d)),
                 static_cast<long long>(input->sizeAt(d)));
  }
  LongType wrong = numOfClasses;
  REQUIRE_TRUE(helpers::unsortedSegmentIndicesValidate(block.launchContext(), indices, numOfClasses, wrong), 0,
               "unsorted_segment_prod_bp: segment indices should be in range [0, %lld), but the id %lld is not.",
               static_cast<long long>(numOfClasses), static_cast<long long>(wrong));
  // the gradient reads gradOut and the input in the output's type (ADR-0132)
  const helpers::SegmentOperandInType inputAsOut(input, output->dataType());
  const helpers::SegmentOperandInType gradAsOut(gradOut, output->dataType());
  outIndices->assign(indices);
  return helpers::unsortedSegmentProdFunctorBP(block.launchContext(), inputAsOut.get(), indices, gradAsOut.get(),
                                               numOfClasses, output);
}
DECLARE_TYPES(unsorted_segment_prod_bp) {
  // The segment ids (input 1) are an INDEX input (ADR-0166 "Input roles").
  getOpDescriptor()->addInputRole(InputRole::INDEX, {1}, 3);
  // The class count of the four-input form (input 3) is read as a number.
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {3}, 4, 4);
  // HOST_READBACK: the 4-input form reads its class-count input on the host (e<>). The id check itself never waits:
  // device ids record a violation in the device's KernelStatusRecord (helpers/cuda/segment.cu).
  // DATA_MOVEMENT: the ids address the gradient row each data row reads (an INDIRECT SCATTER row).
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD | OP_TRAIT_DATA_DEPENDENT |
                               OP_TRAIT_HOST_READBACK | OP_TRAIT_DATA_MOVEMENT);
  // The shape function reads the input's and the ids' shapes, never a value (numSegments only validates).
  getOpDescriptor()->setShapeValueInputs({});
  getOpDescriptor()
      ->setAllowedOutputTypes(0, {ALL_FLOATS})
      ->setAllowedOutputTypes(1, {ALL_INDICES})
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_INDICES})
      ->setAllowedInputTypes(2, {ALL_FLOATS, ALL_INTS})
      ->setSameMode(false);
}

DECLARE_SHAPE_FN(unsorted_segment_prod_bp) {
  auto in = inputShape->at(0);
  auto inIdx = inputShape->at(1);
  return SHAPELIST(CONSTANT(in), CONSTANT(inIdx));
}

}  // namespace ops

}  // namespace sd
#endif
