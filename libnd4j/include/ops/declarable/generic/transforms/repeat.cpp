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
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_repeat)

#include <helpers/StringMovement.h>
#include <ops/declarable/headers/transforms.h>

namespace sd {
namespace ops {

// The tensor form has just an axis iArg. The legacy form has counts followed by axis.
static std::vector<LongType> repeatCounts(NDArray* input, NDArray* counts,
                                         const std::vector<LongType>& iArgs, int& axis) {
  REQUIRE_TRUE(counts ? iArgs.size() == 1 : iArgs.size() >= 2, 0,
               "REPEAT: tensor counts require one axis iArg; legacy counts require counts followed by axis");
  LongType normalizedAxis = iArgs.back();
  if (normalizedAxis < 0) normalizedAxis += input->rankOf();
  REQUIRE_TRUE(normalizedAxis >= 0 && normalizedAxis < input->rankOf(), 0,
               "REPEAT: axis is outside the input rank");
  axis = static_cast<int>(normalizedAxis);
  std::vector<LongType> repeats;
  if (counts) {
    REQUIRE_TRUE(counts->isZ() && counts->rankOf() <= 1, 0,
                 "REPEAT: counts must be an integer scalar or vector");
    repeats = counts->asVectorT<LongType>();
  } else {
    repeats.assign(iArgs.begin(), iArgs.end() - 1);
  }
  REQUIRE_TRUE(!repeats.empty(), 0, "REPEAT: at least one count is required");
  REQUIRE_TRUE(repeats.size() == 1 || repeats.size() == static_cast<size_t>(input->sizeAt(axis)), 0,
               "REPEAT: counts length must be one or the input extent along axis");
  for (LongType count : repeats)
    REQUIRE_TRUE(count >= 0, 0, "REPEAT: counts must be nonnegative");
  return repeats;
}

CUSTOM_OP_IMPL(repeat, 1, 1, true, 0, -1) {
  REQUIRE_TRUE(block.width() == 1 || block.width() == 2, 0, "REPEAT: expected one or two inputs");
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);
  int axis;
  const auto repeats = repeatCounts(input, block.width() == 2 ? INPUT_VARIABLE(1) : nullptr,
                                    *block.getIArguments(), axis);
  if (input->isS() || output->isS()) {
    if (output->isEmpty()) return Status::OK;
    // Strings move element by element (helpers/StringMovement.h): along the axis, input position i takes repeats[i]
    // (or the single count) consecutive output positions; every other axis maps to itself.
    const int rank = input->rankOf();
    REQUIRE_TRUE(output->rankOf() == rank, 0, "REPEAT: a rank-%i input repeats into a rank-%i output, got rank %i",
                 rank, rank, output->rankOf());
    std::vector<LongType> sourceAlong;
    for (LongType i = 0; i < input->sizeAt(axis); ++i) {
      const LongType times = repeats.size() == 1 ? repeats[0] : repeats[static_cast<size_t>(i)];
      for (LongType r = 0; r < times; ++r) sourceAlong.push_back(i);
    }
    REQUIRE_TRUE(static_cast<LongType>(sourceAlong.size()) == output->sizeAt(axis), 0,
                 "REPEAT: the counts make %lld positions along axis %i, but the output holds %lld",
                 static_cast<long long>(sourceAlong.size()), axis, static_cast<long long>(output->sizeAt(axis)));
    const LongType count = output->lengthOf();
    std::vector<LongType> map(static_cast<size_t>(count));
    LongType coords[SD_MAX_RANK];
    for (LongType o = 0; o < count; ++o) {
      strings::cCoordsOf(o, rank, shape::shapeOf(output->shapeInfo()), coords);
      coords[axis] = sourceAlong[static_cast<size_t>(coords[axis])];
      map[static_cast<size_t>(o)] = strings::cIndexOf(rank, shape::shapeOf(input->shapeInfo()), coords);
    }
    strings::writeMapped("repeat (strings)", *input, *output, map);
    return Status::OK;
  }
  if (!output->isEmpty()) input->repeat(axis, repeats, *output);
  return Status::OK;
}

DECLARE_TYPES(repeat) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // An FP8 call repeats without reading values: a bit-exact storage copy (OpDescriptor.h Fp8Legalization).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::STORAGE_COPY);
  getOpDescriptor()->setAllowedInputTypes(0, ANY)->setAllowedInputTypes(1, {ALL_INTS})
      ->setSameMode(true);
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  getOpDescriptor()->setShapeValueInputs({1});
}

DECLARE_SHAPE_FN(repeat) {
  REQUIRE_TRUE(block.width() == 1 || block.width() == 2, 0, "REPEAT: expected one or two inputs");
  auto input = INPUT_VARIABLE(0);
  int axis;
  const auto repeats = repeatCounts(input, block.width() == 2 ? INPUT_VARIABLE(1) : nullptr,
                                    *block.getIArguments(), axis);
  auto outShape = ShapeUtils::evalRepeatShape(axis, repeats, *input);

  auto ret = SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(input->dataType(),
                                                                             input->ordering(),
                                                                             outShape)->primary());
  return ret;
}
}  // namespace ops
}  // namespace sd

#endif
