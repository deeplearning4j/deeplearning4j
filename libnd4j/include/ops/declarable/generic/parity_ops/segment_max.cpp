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
// Created by george@skymind.io on 2/21/2018.
//

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/segment.h>
#if NOT_EXCLUDED(OP_segment_max)
#include <array/NDArrayFactory.h>
namespace sd {
namespace ops {
CUSTOM_OP_IMPL(segment_max, 2, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto idxSegments = INPUT_VARIABLE(1);
  auto segmentedOutput = OUTPUT_VARIABLE(0);
  REQUIRE_TRUE(idxSegments->isVector(), 0, "segment_max: segment indexes array should be a vector, but it rank is %i.",
               idxSegments->rankOf());
  REQUIRE_TRUE(idxSegments->lengthOf() == input->sizeAt(0), 0,
               "segment_max: segment indexes array length should be equal to the input first dimension, but %i != %i.",
               idxSegments->lengthOf(), input->sizeAt(0));

  auto expected = NDArrayFactory::create(input->dataType(), 0.f, block.launchContext());
  auto wrong = NDArrayFactory::create(input->dataType(), 0.f, block.launchContext());

  // Read the offending pair only on failure, and free both scalars before REQUIRE_TRUE can throw.
  const bool arranged = helpers::segmentIndicesValidate(block.launchContext(), idxSegments, *expected, *wrong);
  float expectedValue = 0.f, wrongValue = 0.f;
  if (!arranged) {
    expectedValue = expected->e<float>(0);
    wrongValue = wrong->e<float>(0);
  }
  delete wrong;
  delete expected;
  REQUIRE_TRUE(arranged, 0, "segment_max: segment indices should be arranged, but %2.1f > %2.1f", expectedValue, wrongValue);

  segmentedOutput->nullify();
  helpers::segmentMaxFunctor(block.launchContext(), input, idxSegments, segmentedOutput);

  return Status::OK;
}

DECLARE_SHAPE_FN(segment_max) {
  auto idxVector = INPUT_VARIABLE(1);

  auto in = inputShape->at(0);
  int outRank = shape::rank(in);
  LongType* outputShape = nullptr;
  idxVector->syncToHost();
  int val = (*idxVector).e<LongType>(shape::length(inputShape->at(1)) - 1);

  int numOfClasses = val + 1;

  ALLOCATE(outputShape, block.getWorkspace(), shape::shapeInfoLength(outRank), sd::LongType);

  outputShape[0] = outRank;
  outputShape[1] = numOfClasses;
  for (LongType i = 1; i < outRank; ++i) outputShape[i + 1] = shape::sizeAt(in, i);

  ShapeUtils::updateStridesAndType(outputShape, in, shape::order(in));

  return SHAPELIST(CONSTANT(outputShape));
}

DECLARE_TYPES(segment_max) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS, ALL_FLOATS})
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS})
      ->setSameMode(false);
}
CUSTOM_OP_IMPL(segment_max_bp, 3, 2, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto indices = INPUT_VARIABLE(1);
  auto gradOut = INPUT_VARIABLE(2);
  auto output = OUTPUT_NULLIFIED(0);
  auto outIndices = OUTPUT_NULLIFIED(1);
  outIndices->assign(indices);
  return helpers::segmentMaxFunctorBP(block.launchContext(), input, indices, gradOut, output);
}
DECLARE_SHAPE_FN(segment_max_bp) {
  auto in = inputShape->at(0);
  auto inIdx = inputShape->at(1);
  return SHAPELIST(CONSTANT(in), CONSTANT(inIdx));
}
DECLARE_TYPES(segment_max_bp) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD | OP_TRAIT_DATA_DEPENDENT);
  getOpDescriptor()
      ->setAllowedInputTypes(ANY)
      ->setAllowedOutputTypes(0, {ALL_FLOATS})
      ->setAllowedOutputTypes(1, {ALL_INTS})
      ->setSameMode(true);
}

}  // namespace ops

#include <array/NDArrayFactory.h>
}  // namespace sd
#endif
