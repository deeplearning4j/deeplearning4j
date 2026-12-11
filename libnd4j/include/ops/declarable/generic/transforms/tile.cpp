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
// @author raver119@gmail.com
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_tile)

#include <ops/declarable/headers/transforms.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/helpers/transforms.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(tile, 1, 1, false, 0, -2) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  const int inRank = input->rankOf();
  std::vector<sd::LongType> reps;

  if (block.getIArguments()->size() == static_cast<size_t>(inRank)) {
    reps = ArrayUtils::toLongVector(*(block.getIArguments()));
  } else if (block.width() > 1) {
    auto reps_vector = INPUT_VARIABLE(1);
    REQUIRE_TRUE(reps_vector->lengthOf() == inRank, 0,
                 "TILE op: repeats vector length should be equal to input rank, but got %lld and %i correspondingly !",
                 reps_vector->lengthOf(), inRank);

    reps = reps_vector->template asVectorT<sd::LongType>();
  } else {
    REQUIRE_TRUE(false, 0,
                 "TILE op: this op requires repeats vector, either as IArgs or second array with length equal to rank "
                 "of input array to be tiled !");
  }

  auto repProd = shape::prodLong(reps.data(), reps.size());
  REQUIRE_TRUE(repProd > 0, 0, "TILE op: reps can't contain 0s");

  if (input->isS() || output->isS()) {
    // Strings move element by element (helpers/StringMovement.h): output coordinate d reads input coordinate
    // c_d mod extent_d.
    REQUIRE_TRUE(output->rankOf() == inRank, 0, "TILE op: a rank-%i input tiles into a rank-%i output, got rank %i",
                 inRank, inRank, output->rankOf());
    const LongType count = output->lengthOf();
    std::vector<LongType> map(static_cast<size_t>(count));
    LongType coords[SD_MAX_RANK];
    for (LongType o = 0; o < count; ++o) {
      strings::cCoordsOf(o, inRank, shape::shapeOf(output->shapeInfo()), coords);
      for (int d = 0; d < inRank; ++d) coords[d] %= input->sizeAt(d);
      map[static_cast<size_t>(o)] = strings::cIndexOf(inRank, shape::shapeOf(input->shapeInfo()), coords);
    }
    strings::writeMapped("tile (strings)", *input, *output, map);
    return sd::Status::OK;
  }

  input->tile(reps, *output);

  return sd::Status::OK;
}

DECLARE_TYPES(tile) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // An FP8 call tiles without reading values: a bit-exact storage copy (OpDescriptor.h Fp8Legalization).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::STORAGE_COPY);
  getOpDescriptor()
      ->setAllowedInputTypes(0, sd::DataType::ANY)
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setAllowedOutputTypes(sd::DataType::ANY);
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE | OP_TRAIT_TILE);
  // Shape fn reads reps from INPUT_VARIABLE(1) when iArgs don't already encode them.
  getOpDescriptor()->setShapeValueInputs({1});
}

DECLARE_SHAPE_FN(tile) {
  auto inShape = inputShape->at(0);
  const int inRank = inShape[0];
  std::vector<sd::LongType> reps;

  if (block.getIArguments()->size() == static_cast<size_t>(inRank)) {
    reps = ArrayUtils::toLongVector(*(block.getIArguments()));
  } else if (block.width() > 1) {
    auto reps_vector = INPUT_VARIABLE(1);
    REQUIRE_TRUE(shape::length(inputShape->at(1)) == inRank, 0,
                 "TILE op: repeats vector length should be equal to input rank, but got %lld and %i correspondingly !",
                 shape::length(inputShape->at(1)), inRank);

    reps = reps_vector->template asVectorT<sd::LongType>();
  } else {
    REQUIRE_TRUE(false, 0,
                 "TILE op: this op requires repeats vector, either as IArgs or second array with length equal to rank "
                 "of input array to be tiled !");
  }

  auto repProd = shape::prodLong(reps.data(), reps.size());
  REQUIRE_TRUE(repProd > 0, 0, "TILE op: reps can't contain 0s");

  std::vector<sd::LongType> shape(inRank);
  for (sd::LongType e = 0; e < shape::rank(inShape); e++) shape[e] = shape::sizeAt(inShape, e) * reps[e];

  auto newShape =
      ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(inShape), shape::order(inShape), shape);
  return SHAPELIST(newShape);
}

////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(tile_bp, 2, 1, false, 0, -2) {
  auto input = INPUT_VARIABLE(0);
  auto gradO = INPUT_VARIABLE(1);
  auto gradI = OUTPUT_VARIABLE(0);

  const int inRank = input->rankOf();

  std::vector<sd::LongType> reps;

  if (block.getIArguments()->size() == static_cast<size_t>(inRank)) {
    reps = ArrayUtils::toLongVector(*(block.getIArguments()));
  } else if (block.width() > 2) {
    auto reps_vector = INPUT_VARIABLE(1);
    REQUIRE_TRUE(reps_vector->lengthOf() == inRank, 0,
                 "TILE_BP op: repeats vector length should be equal to input rank, but got %i and %i correspondingly !",
                 reps_vector->lengthOf(), inRank);

    reps = reps_vector->template asVectorT<sd::LongType>();
    gradO = INPUT_VARIABLE(2);
  } else {
    REQUIRE_TRUE(false, 0,
                 "TILE_BP op: this op requires repeats vector, either as IArgs or second array with length equal to "
                 "rank of input array to be tiled !");
  }

  REQUIRE_TRUE(inRank == gradO->rankOf(), 0,
               "TILE_BP op: the ranks of input array and output's gradients array (next epsilon) must be equal, but "
               "got %i and %i correspondingly !",
               inRank, gradO->rankOf());

  for (int i = 0; i < inRank; ++i)
    REQUIRE_TRUE(gradO->sizeAt(i) == gradI->sizeAt(i) * reps[i], 0,
                 "TILE_BP op: shapes of input array and output's gradients array (next epsilon) are inconsistent !");

  // helpers::tileBP reads gradO and writes gradI as ONE type (gradI's, bufferAsT<T> of both buffers). A gradO of
  // another type -- a FLOAT one beside a HALF x's gradient, or an integer one -- is staged into the join of the two
  // types, summed there, and stored once into gradI. A same-type call runs as before.
  // The conversion and the staged result go through ValueInputStage, which retires them behind their last reader on
  // the stream; tileBP writes every entry of gradI, so the staged output needs no zeroing.
  const DataType computeType = DataTypeUtils::resultType(gradI->dataType(), gradO->dataType());
  helpers::ValueInputStage stage(computeType, block.launchContext());
  helpers::tileBP(block.launchContext(), *stage.input(gradO), *stage.output(gradI), reps);
  stage.commit();

  return sd::Status::OK;
}

DECLARE_TYPES(tile_bp) {
  // x is read only for its shape: any type, as the forward tile's. gradO is input 1 (reps as integer arguments) or
  // input 2 (reps as input 1): any numeric type in either place, converted to the join by the body.
  getOpDescriptor()->setAllowedInputTypes(0, sd::DataType::ANY);
  getOpDescriptor()->setAllowedInputTypes(1, {ALL_INTS, ALL_FLOATS});
  getOpDescriptor()->setAllowedInputTypes(2, {ALL_FLOATS, ALL_INTS});

  getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING |
                               OP_TRAIT_VALUE_DEPENDENT_SHAPE | OP_TRAIT_TILE | OP_TRAIT_BACKWARD);
  // Shape fn reads reps from INPUT_VARIABLE(1) when iArgs don't already encode them (matching tile).
  getOpDescriptor()->setShapeValueInputs({1});
}

DECLARE_SHAPE_FN(tile_bp) {
  auto inShape = inputShape->at(0);
  auto gradOShape = inputShape->at(1);
  const int inRank = inShape[0];

  std::vector<sd::LongType> reps;

  if (block.getIArguments()->size() == static_cast<size_t>(inRank)) {
    reps = ArrayUtils::toLongVector(*(block.getIArguments()));
  } else if (block.width() > 2) {
    auto reps_vector = INPUT_VARIABLE(1);
    REQUIRE_TRUE(shape::length(inputShape->at(1)) == inRank, 0,
                 "TILE_BP op: repeats vector length should be equal to input rank, but got %i and %i correspondingly !",
                 shape::length(inputShape->at(1)), inRank);
    reps = reps_vector->template asVectorT<sd::LongType>();
    gradOShape = inputShape->at(2);
  } else {
    REQUIRE_TRUE(false, 0,
                 "TILE_BP op: this op requires repeats vector, either as IArgs or second array with length equal to "
                 "rank of input array to be tiled !");
  }

  REQUIRE_TRUE(inRank == gradOShape[0], 0,
               "TILE_BP op: the ranks of input array and output's gradients array (next epsilon) must be equal, but "
               "got %i and %i correspondingly !",
               inRank, gradOShape[0]);

  for (sd::LongType i = 0; i < inRank; ++i)
    REQUIRE_TRUE(shape::sizeAt(gradOShape, i) == shape::sizeAt(inShape, i) * reps[i], 0,
                 "TILE_BP op: shapes of input array and output's gradients array (next epsilon) are inconsistent !");

  // dL/dx is the sum of gradO over the tiles. It keeps x's type whenever that type is floating; a non-floating x's
  // gradient takes gradO's joined floating type (widened_gradient_operands.h, as tile_to_shape_bp), which the
  // floating-only output admits.
  const DataType own = ArrayOptions::dataType(inShape);
  const DataType gradientType = helpers::widenedGradientType(
      own, joinedFloatingOutputType(*this->getOpDescriptor(), std::vector<DataType>{ArrayOptions::dataType(gradOShape)}));
  if (gradientType == own) return SHAPELIST(CONSTANT(inShape));
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(gradientType, inShape));
}

}  // namespace ops
}  // namespace sd

#endif
