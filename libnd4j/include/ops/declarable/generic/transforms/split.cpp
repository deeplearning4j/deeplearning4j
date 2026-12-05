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
#if NOT_EXCLUDED(OP_split)

#include <ops/declarable/headers/parity_ops.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/helpers/transforms.h>

#include <array>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(split, 1, -1, false, 0, 1) {
  NDArray *input = nullptr;
  REQUIRE_TRUE(block.numI() > 0, 0, "Split: num_splits is required as IArg(0) but was not provided");
  int num_splits = INT_ARG(0);

  // axis is 0 by default
  sd::LongType axis = 0;

  if (block.width() == 1) {
    input = INPUT_VARIABLE(0);
  } else {
    auto a = INPUT_VARIABLE(0);
    auto b = INPUT_VARIABLE(1);

    // The scalar of the two inputs is the axis, which depends on the inputs' shapes, so admission keeps split's
    // strings at both positions (ADR-0166 "Inputs read as numbers"). A string axis is refused here, before any read:
    // strings do not convert to numbers.
    NDArray *axisInput = a->isScalar() ? a : (b->isScalar() ? b : nullptr);
    REQUIRE_TRUE(axisInput == nullptr || block.numI() == 2 || !axisInput->isS(), 0,
                 "Split: STRING_READ_AS_NUMBER: the axis input [%i] is a string, and strings do not convert to numbers",
                 axisInput == a ? 0 : 1);

    if (a->isScalar()) {
      // axis goes first
      if (block.numI() != 2) axis = a->e<sd::LongType>(0);
      input = b;
    } else if (b->isScalar()) {
      if (block.numI() != 2) axis = b->e<sd::LongType>(0);
      input = a;
    }
  }

  // Edge case: splitting empty array (mainly for TF import compatibility) -> return N empty arrays
  if (input->isEmpty()) {
    for (int i = 0; i < num_splits; i++) {
      REQUIRE_TRUE(OUTPUT_VARIABLE(i)->isEmpty(), 0,
                   "Split: When input array is empty, all output arrays must be empty");
    }
    // No op
    return sd::Status::OK;
  }

  if (block.numI() == 2) axis = INT_ARG(1);

  if (axis < 0) axis += input->rankOf();

  REQUIRE_TRUE(input->sizeAt(axis) % num_splits == 0, 0,
               "Split: num_splits has wrong value, remainder of division should be 0, but it's %i",
               input->sizeAt(axis) % num_splits);

  std::vector<NDArray *> outArrs(num_splits);
  for (int e = 0; e < num_splits; e++) {
    outArrs[e] = OUTPUT_VARIABLE(e);
  }

  if (input->isS() || outArrs[0]->isS()) {
    // Strings move element by element (helpers/StringMovement.h): part e's element at coordinates c is the input's at
    // c shifted by e * (extent / num_splits) along the axis.
    const int rank = input->rankOf();
    const sd::LongType* inShape = shape::shapeOf(input->shapeInfo());
    std::vector<sd::LongType> extents(inShape, inShape + rank);
    const sd::LongType chunk = extents[axis] / num_splits;
    extents[axis] = chunk;
    sd::LongType count = 1;
    for (int d = 0; d < rank; ++d) count *= extents[d];
    sd::LongType coords[SD_MAX_RANK];
    for (int e = 0; e < num_splits; ++e) {
      REQUIRE_TRUE(outArrs[e]->lengthOf() == count, 0, "Split: part %i holds %lld strings, but its output %lld", e,
                   static_cast<long long>(count), static_cast<long long>(outArrs[e]->lengthOf()));
      std::vector<sd::LongType> map(static_cast<size_t>(count));
      for (sd::LongType o = 0; o < count; ++o) {
        strings::cCoordsOf(o, rank, extents.data(), coords);
        coords[axis] += e * chunk;
        map[static_cast<size_t>(o)] = strings::cIndexOf(rank, inShape, coords);
      }
      strings::writeMapped("split (strings)", *input, *outArrs[e], map);
    }
    return sd::Status::OK;
  }

  helpers::split(block.launchContext(), *input, outArrs, axis);

  return sd::Status::OK;
}

DECLARE_TYPES(split) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // helpers::split dispatches over SD_COMMON_TYPES on CPU and CUDA: a pure copy, so BOOL splits like any other type
  // Strings split through strings::writeMapped (op body).
  getOpDescriptor()
      ->setAllowedInputTypes({ALL_INTS, ALL_FLOATS, BOOL, ALL_STRINGS})
      ->setAllowedOutputTypes({ALL_INTS, ALL_FLOATS, BOOL, ALL_STRINGS});
  getOpDescriptor()
      ->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_SPLIT |
                  OP_TRAIT_VALUE_DEPENDENT_SHAPE)
      // The scalar axis may be input 0 (TF) or input 1. Counts-only queries
      // conservatively name both candidates; the one-input default-axis form
      // reads no values, and the second iArg replaces either tensor axis.
      ->addShapeValueInputs({0, 1}, 2, 2)
      ->setNumberOfStructuralIArgs(1);
}

DECLARE_SHAPE_FN(split) {
  REQUIRE_TRUE(block.numI() > 0, 0, "Split: num_splits is required as IArg(0) but was not provided");
  int num_splits = INT_ARG(0);
  auto input = inputShape->at(0);
  sd::DataType dataType = ArrayOptions::dataType(input);

  // axis is 0 by default
  int axis = 0;

  int inputVar = 0;
  if (inputShape->size() != 1) {
    auto shape0 = inputShape->at(0);
    auto shape1 = inputShape->at(1);

    if (shape::isScalar(shape0)) {
      input = shape1;
      auto _a = INPUT_VARIABLE(0);
      if (block.numI() != 2) {
        REQUIRE_TRUE(!_a->isS(), 0,
                     "Split: STRING_READ_AS_NUMBER: the axis input [%i] is a string, and strings do not convert to numbers",
                     0);
        axis = _a->e<sd::LongType>(0);
      }
      dataType = ArrayOptions::dataType(shape1);
      inputVar = 1;
    } else if (shape::isScalar(shape1)) {
      input = shape0;
      auto _a = INPUT_VARIABLE(1);
      if (block.numI() != 2) {
        REQUIRE_TRUE(!_a->isS(), 0,
                     "Split: STRING_READ_AS_NUMBER: the axis input [%i] is a string, and strings do not convert to numbers",
                     1);
        axis = _a->e<sd::LongType>(0);
      }
      dataType = ArrayOptions::dataType(shape0);
      inputVar = 0;
    }
  }

  auto shapes = SHAPELIST();

  if (block.numI() == 2) axis = INT_ARG(1);

  if (axis < 0) axis += shape::rank(input);

  std::vector<sd::LongType> shape(shape::rank(input));

  for (sd::LongType e = 0; e < shape::rank(input); e++)
    if (e == axis)
      shape[e] = shape::sizeAt(input, e) / num_splits;
    else
      shape[e] = shape::sizeAt(input, e);

  // Handle both empty and non-empty arrays with proper shapes
  // For empty arrays, this will create properly-shaped empty array info
  for (int e = 0; e < num_splits; e++) {
    auto newShape = ConstantShapeHelper::getInstance().createShapeInfo(dataType, shape::order(input), shape);
    shapes->push_back(newShape);
  }

  return shapes;
}
}  // namespace ops
}  // namespace sd

#endif
