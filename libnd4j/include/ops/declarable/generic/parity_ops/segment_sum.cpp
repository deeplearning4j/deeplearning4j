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
#include <ops/declarable/helpers/value_input_stage.h>
#if NOT_EXCLUDED(OP_segment_sum)
#include <array/NDArrayFactory.h>
namespace sd {
namespace ops {
CUSTOM_OP_IMPL(segment_sum, 2, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto idxSegments = INPUT_VARIABLE(1);
  auto segmentedOutput = OUTPUT_VARIABLE(0);
  REQUIRE_TRUE(input->rankOf() >= 1, 0, "segment_sum: the input should have rank >= 1, but it is a scalar.");
  REQUIRE_TRUE(idxSegments->isVector(), 0, "segment_sum: segment indexes array should be a vector, but it rank is %i.",
               idxSegments->rankOf());
  REQUIRE_TRUE(idxSegments->lengthOf() == input->sizeAt(0), 0,
               "segment_sum: segment indexes array length should be equal to the input first dimension, but %i != %i.",
               idxSegments->lengthOf(), input->sizeAt(0));
  REQUIRE_TRUE(segmentedOutput->dataType() == input->dataType(), 0,
               "segment_sum: the output type (%s) should be the input type (%s).",
               DataTypeUtils::asString(segmentedOutput->dataType()).c_str(),
               DataTypeUtils::asString(input->dataType()).c_str());

  LongType previous = 0;
  LongType offending = 0;
  REQUIRE_TRUE(helpers::segmentIndicesValidate(block.launchContext(), idxSegments, previous, offending), 0,
               "segment_sum: segment indices should be non-negative and arranged in ascending order, but the id %lld "
               "follows the id %lld.",
               static_cast<long long>(offending), static_cast<long long>(previous));

  // The sum kernels select over SD_NUMERIC_TYPES, which has no BOOL. A BOOL segment sums in INT64 (the count of true
  // rows in each segment, exact), and that count is stored into the same-mode BOOL output once (convert-at-store:
  // nonzero is true, numpy's add over bool). Every other type sums as given.
  const DataType computeType = input->dataType() == DataType::BOOL ? DataType::INT64 : input->dataType();
  helpers::ValueInputStage stage(computeType, block.launchContext());
  helpers::segmentSumFunctor(block.launchContext(), stage.input(input), idxSegments, stage.output(segmentedOutput));
  stage.commit();
  return Status::OK;
}

DECLARE_SHAPE_FN(segment_sum) {
  auto idxVector = INPUT_VARIABLE(1);

  auto in = inputShape->at(0);
  const LongType inRank = shape::rank(in);
  const LongType outRank = inRank < 1 ? 1 : inRank;
  LongType* outputShape = nullptr;
  // the classes are 0 .. last id (the ids are sorted); no ids, no classes.
  // When the caller already supplied a sized output and the ids live on the device, honor the
  // caller's class count without syncing ids back to the host (so device validation records violations).
  LongType numOfClasses = 0;
  const LongType idsLength = shape::length(inputShape->at(1));
  if (block.isFastPath() && !block.fastpath_out().empty() && block.fastpath_out()[0] != nullptr &&
      !idxVector->isActualOnHostSide() && block.fastpath_out()[0]->rankOf() >= 1) {
    numOfClasses = block.fastpath_out()[0]->sizeAt(0);
  } else if (idsLength > 0) {
    numOfClasses = idxVector->e<LongType>(idsLength - 1) + 1;
  }
  if (numOfClasses < 0) numOfClasses = 0;

  ALLOCATE(outputShape, block.getWorkspace(), shape::shapeInfoLength(outRank), sd::LongType);

  outputShape[0] = outRank;
  outputShape[1] = numOfClasses;
  for (LongType i = 1; i < inRank; ++i) outputShape[i + 1] = shape::sizeAt(in, i);

  ShapeUtils::updateStridesAndType(outputShape, in, shape::order(in));

  auto outputShapeInfo = CONSTANT(outputShape);
  RELEASE(outputShape, block.getWorkspace());
  return SHAPELIST(outputShapeInfo);
}

CUSTOM_OP_IMPL(segment_sum_bp, 3, 2, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto indices = INPUT_VARIABLE(1);
  auto gradOut = INPUT_VARIABLE(2);
  auto output = OUTPUT_VARIABLE(0);
  auto outIndices = OUTPUT_VARIABLE(1);
  REQUIRE_TRUE(input->rankOf() >= 1, 0, "segment_sum_bp: the input should have rank >= 1, but it is a scalar.");
  REQUIRE_TRUE(indices->lengthOf() == input->sizeAt(0), 0,
               "segment_sum_bp: segment indexes array length should be equal to the input first dimension, but %i != %i.",
               indices->lengthOf(), input->sizeAt(0));
  REQUIRE_TRUE(gradOut->rankOf() == input->rankOf(), 0,
               "segment_sum_bp: the gradient should have the rank of the input, but %i != %i.", gradOut->rankOf(),
               input->rankOf());
  for (LongType d = 1; d < input->rankOf(); ++d) {
    REQUIRE_TRUE(gradOut->sizeAt(d) == input->sizeAt(d), 0,
                 "segment_sum_bp: the gradient and the input should have equal dimensions after the first, but "
                 "dimension %lld is %lld != %lld.",
                 static_cast<long long>(d), static_cast<long long>(gradOut->sizeAt(d)),
                 static_cast<long long>(input->sizeAt(d)));
  }
  // the gradient reads gradOut in the output's type; the input only lends its shape (ADR-0132)
  const helpers::SegmentOperandInType gradAsOut(gradOut, output->dataType());
  outIndices->assign(indices);
  return helpers::segmentSumFunctorBP(block.launchContext(), input, indices, gradAsOut.get(), output);
}
DECLARE_SHAPE_FN(segment_sum_bp) {
  auto in = inputShape->at(0);
  auto inIdx = inputShape->at(1);
  return SHAPELIST(CONSTANT(in), CONSTANT(inIdx));
}

DECLARE_TYPES(segment_sum) {
  // FP8 (ADR-0166): no FP8 kernel; FP8 data converts exactly to FLOAT32, each segment sums there and rounds once.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  // HOST_READBACK: the shape fn reads the last id on the host (the class count). The id check itself never waits:
  // device ids record a violation in the device's KernelStatusRecord (helpers/cuda/segment.cu).
  // DYNAMIC_OUTPUT_SIZE: the shape fn reads idxSegments' own LAST element (numOfClasses = max id + 1).
  // idxSegments is sized like the main input (not a tiny control), so this is genuine runtime-data
  // sizing, not a small shape-value control -- never shape-cacheable, never CUDA-graph capturable.
  // DATA_MOVEMENT: the ids address the output rows the data rows fold into (an INDIRECT SCATTER row).
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT |
                               OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_HOST_READBACK | OP_TRAIT_DYNAMIC_OUTPUT_SIZE);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setSameMode(true);
  // The segment ids (input 1) are an INDEX input (ADR-0166 "Input roles"), mirrored by the row's IndexMovement.
  getOpDescriptor()->addInputRole(InputRole::INDEX, {1}, 2);
}
DECLARE_TYPES(segment_sum_bp) {
  // The segment ids (input 1) are an INDEX input (ADR-0166 "Input roles").
  getOpDescriptor()->addInputRole(InputRole::INDEX, {1}, 3);
  // DATA_MOVEMENT: the ids address the gradient row each data row reads (an INDIRECT SCATTER row).
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT);
  // The shape function reads the input's and the ids' shapes, never a value.
  getOpDescriptor()->setShapeValueInputs({});
  getOpDescriptor()
      ->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, {ALL_FLOATS, ALL_INTS})
      ->setAllowedOutputTypes(1, {ALL_INTS})
      ->setSameMode(false);
}
}  // namespace ops

#include <array/NDArrayFactory.h>
}  // namespace sd
#endif
