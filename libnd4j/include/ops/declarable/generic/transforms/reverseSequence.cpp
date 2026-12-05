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
//  Created by Yurii Shyrma on 25.01.2018
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_reverse_sequence)

#include <ops/declarable/headers/transforms.h>
#include <helpers/ShapeUtils.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/helpers/reverse.h>

namespace sd {
namespace ops {

// seqDim (INT_ARG(0)) is required; batchDim defaults to 0 below: 1, never 2.
CUSTOM_OP_IMPL(reverse_sequence, 2, 1, false, 0, 1) {
  auto input = INPUT_VARIABLE(0);
  auto seqLengths = INPUT_VARIABLE(1);
  auto output = OUTPUT_VARIABLE(0);

  LongType seqDim = INT_ARG(0);
  LongType batchDim = block.numI() > 1 ? INT_ARG(1) : 0;

  REQUIRE_TRUE(input->rankOf() > 1, 0,
               "REVERSE_SEQUENSE operation: input array must have rank > 1, but got %i instead !", input->rankOf());
  REQUIRE_TRUE(seqDim >= -input->rankOf() && seqDim < input->rankOf(), 0,
               "REVERSE_SEQUENCE operation: seqDim %lld is outside the input rank %i !", seqDim, input->rankOf());
  REQUIRE_TRUE(batchDim >= -input->rankOf() && batchDim < input->rankOf(), 0,
               "REVERSE_SEQUENCE operation: batchDim %lld is outside the input rank %i !", batchDim, input->rankOf());
  if (seqDim < 0) seqDim += input->rankOf();
  if (batchDim < 0) batchDim += input->rankOf();
  REQUIRE_TRUE(seqLengths->rankOf() == 1, 0,
               "REVERSE_SEQUENSE operation: input array seqLengths must be 1D vector, that is it must have rank == 1, "
               "but got %i instead !",
               seqLengths->rankOf());
  REQUIRE_TRUE(seqLengths->lengthOf() == input->sizeAt(batchDim), 0,
               "REVERSE_SEQUENSE custom operation: the length of array seqLengths must be equal to the value of "
               "batchDim dimension of input array, but got %i and %i correspondingly !",
               seqLengths->lengthOf(), input->sizeAt(batchDim));
  REQUIRE_TRUE(seqDim != batchDim, 0,
               "REVERSE_SEQUENSE operation: input integer parameters seqDim and batchDim must be different, but they "
               "both are equal to %lld !",
               batchDim);
  auto maxElem = seqLengths->reduceNumber(reduce::Max);
  auto minElem = seqLengths->reduceNumber(reduce::Min);
  const LongType maximum = maxElem->e<LongType>(0);
  const LongType minimum = minElem->e<LongType>(0);
  delete maxElem;
  delete minElem;
  REQUIRE_TRUE(minimum >= 0, 0, "REVERSE_SEQUENCE operation: sequence lengths must be nonnegative !");
  REQUIRE_TRUE(maximum <= input->sizeAt(seqDim), 0,
               "REVERSE_SEQUENSE operation: max element in seqLengths array must be not greater than value of seqDim "
               "dimension of input array !");

  if (input->isS() || output->isS()) {
    // Strings move element by element (helpers/StringMovement.h), as helpers::reverseSequence moves numbers: in batch
    // b the first seqLengths[b] positions along seqDim are reversed and the rest keep their place. In place, the
    // input is read from a snapshot.
    REQUIRE_TRUE(output->isSameShape(input), 0,
                 "REVERSE_SEQUENCE operation: the output %s must have the input's shape %s !",
                 ShapeUtils::shapeAsString(output).c_str(), ShapeUtils::shapeAsString(input).c_str());
    const int rank = input->rankOf();
    const LongType* extents = shape::shapeOf(input->shapeInfo());
    NDArray::preparePrimaryUse({}, {seqLengths});
    std::vector<LongType> lengths(static_cast<size_t>(seqLengths->lengthOf()));
    for (LongType b = 0; b < seqLengths->lengthOf(); ++b) lengths[static_cast<size_t>(b)] = seqLengths->e<LongType>(b);
    NDArray::registerPrimaryUse({}, {seqLengths});
    const LongType count = output->lengthOf();
    std::vector<LongType> map(static_cast<size_t>(count));
    LongType coords[SD_MAX_RANK];
    for (LongType o = 0; o < count; ++o) {
      strings::cCoordsOf(o, rank, extents, coords);
      const LongType length = lengths[static_cast<size_t>(coords[batchDim])];
      if (coords[seqDim] < length) coords[seqDim] = length - 1 - coords[seqDim];
      map[static_cast<size_t>(o)] = strings::cIndexOf(rank, extents, coords);
    }
    if (count > 0) strings::writeMapped("reverse_sequence (strings)", *input, *output, map);
    return sd::Status::OK;
  }

  // helpers::reverseSequence moves one element type: it dispatches on the input's dtype and writes that type through
  // the output's buffer, so an output of another dtype (the INHERIT output typed like seqLengths) received the input's
  // bytes. That output is reversed in the input's dtype and converted once at the store; equal dtypes keep the direct
  // path.
  if (output->dataType() == input->dataType()) {
    helpers::reverseSequence(block.launchContext(), input, seqLengths, output, static_cast<int>(seqDim),
                             static_cast<int>(batchDim));
    return sd::Status::OK;
  }
  std::vector<LongType> shape;
  shape.reserve(static_cast<size_t>(input->rankOf()));
  for (int d = 0; d < input->rankOf(); d++) shape.push_back(input->sizeAt(d));
  NDArray reversed(input->ordering(), shape, input->dataType(), block.launchContext());
  helpers::reverseSequence(block.launchContext(), input, seqLengths, &reversed, static_cast<int>(seqDim),
                           static_cast<int>(batchDim));
  output->assign(&reversed);
  return sd::Status::OK;
}

DECLARE_TYPES(reverse_sequence) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // A pure permutation of elements: helpers::reverseSequence dispatches over SD_COMMON_TYPES (BOOL included) on
  // CPU and CUDA, and strings reverse through strings::writeMapped (op body).
  getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL, ALL_STRINGS});
  getOpDescriptor()->setAllowedInputTypes(1, {DataType::INT32, DataType::INT64});
  getOpDescriptor()->setAllowedOutputTypes(0, DataType::INHERIT);
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
  // seqLengths (input 1) are a CONTROL input (ADR-0166 "Input roles"): read as numbers, never moved.
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {1}, 2, 2);
}

DECLARE_SHAPE_FN(reverse_sequence) {
  auto inShapeInfo = inputShape->at(0);
  auto seqLenShapeInfo = inputShape->at(1);

  LongType seqDim = INT_ARG(0);
  LongType batchDim = block.numI() > 1 ? INT_ARG(1) : 0;

  REQUIRE_TRUE(inShapeInfo[0] > 1, 0,
               "REVERSE_SEQUENSE operation: input array must have rank > 1, but got %i instead !", inShapeInfo[0]);
  REQUIRE_TRUE(seqDim >= -inShapeInfo[0] && seqDim < inShapeInfo[0], 0,
               "REVERSE_SEQUENCE operation: seqDim %lld is outside the input rank %i !", seqDim, inShapeInfo[0]);
  REQUIRE_TRUE(batchDim >= -inShapeInfo[0] && batchDim < inShapeInfo[0], 0,
               "REVERSE_SEQUENCE operation: batchDim %lld is outside the input rank %i !", batchDim, inShapeInfo[0]);
  if (seqDim < 0) seqDim += inShapeInfo[0];
  if (batchDim < 0) batchDim += inShapeInfo[0];
  REQUIRE_TRUE(seqDim != batchDim, 0,
               "REVERSE_SEQUENCE operation: seqDim and batchDim must be different !");
  REQUIRE_TRUE(seqLenShapeInfo[0] == 1, 0,
               "REVERSE_SEQUENSE operation: input array seqLengths must be 1D vector, that is it must have rank == 1, "
               "but got %i instead !",
               seqLenShapeInfo[0]);
  REQUIRE_TRUE(seqLenShapeInfo[1] == inShapeInfo[batchDim + 1], 0,
               "REVERSE_SEQUENSE custom operation: the length of array seqLengths must be equal to the value of "
               "batchDim dimension of input array, but got %i and %i correspondingly !",
               seqLenShapeInfo[1], inShapeInfo[batchDim + 1]);

  return SHAPELIST(CONSTANT(inShapeInfo));
}

}  // namespace ops
}  // namespace sd

#endif
