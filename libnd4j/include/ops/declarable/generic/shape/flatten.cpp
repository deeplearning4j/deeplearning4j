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
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_flatten)

#include <ops/declarable/headers/transforms.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/helpers/flatten.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(flatten, -1, 1, false, 0, 1) {
  auto output = OUTPUT_VARIABLE(0);
  auto zType = output->dataType();
  auto xType = INPUT_VARIABLE(0)->dataType();
  // String inputs of different string dtypes are re-encoded into the output's (strings::writeMapped).
  REQUIRE_TRUE(xType == zType || (DataTypeUtils::isS(xType) && DataTypeUtils::isS(zType)), 0,
               "Flatten: output array must have same data type as input arrays");
  std::vector<NDArray*> arrays(block.width());
  for (size_t e = 0; e < block.width(); e++) {
    auto input = INPUT_VARIABLE(e);

    REQUIRE_TRUE(xType == input->dataType() || (DataTypeUtils::isS(xType) && input->isS()), 0,
                 "Flatten: all input arrays must have the same data type");

    arrays[e] = input;
  }

  char order = (char)INT_ARG(0);
  if (output->isS() || DataTypeUtils::isS(xType)) {
    // Strings move element by element (helpers/StringMovement.h), as helpers::flatten moves numbers: the inputs are
    // laid end to end, each read in `order` ('f': its first dimension fastest).
    const LongType count = output->lengthOf();
    LongType total = 0;
    for (auto array : arrays) total += array->lengthOf();
    REQUIRE_TRUE(total == count, 0, "Flatten: the inputs hold %lld strings, but the output %lld",
                 static_cast<long long>(total), static_cast<long long>(count));
    std::vector<strings::SourceElement> map(static_cast<size_t>(count));
    LongType at = 0;
    LongType coords[SD_MAX_RANK];
    for (size_t k = 0; k < arrays.size(); ++k) {
      const int rank = arrays[k]->rankOf();
      const LongType* extents = shape::shapeOf(arrays[k]->shapeInfo());
      for (LongType j = 0; j < arrays[k]->lengthOf(); ++j) {
        if (order == 'f') {
          LongType rest = j;
          for (int d = 0; d < rank; ++d) {
            coords[d] = rest % extents[d];
            rest /= extents[d];
          }
        } else {
          strings::cCoordsOf(j, rank, extents, coords);
        }
        map[static_cast<size_t>(at)].source = static_cast<int>(k);
        map[static_cast<size_t>(at)].index = strings::cIndexOf(rank, extents, coords);
        ++at;
      }
    }
    if (count > 0) strings::writeMapped("flatten (strings)", arrays, *output, map);
    return Status::OK;
  }
  helpers::flatten(block.launchContext(), arrays, output, order);

  return Status::OK;
}

DECLARE_TYPES(flatten) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // Strings flatten through strings::writeMapped (op body).
  getOpDescriptor()->setAllowedInputTypes({ALL_INTS, ALL_FLOATS, BOOL, ALL_STRINGS});
  getOpDescriptor()->setAllowedOutputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL, ALL_STRINGS});
  getOpDescriptor()->addTraits(
      OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_CONCAT | OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(flatten) {
  LongType length = 0;
  DataType dtype = ArrayOptions::dataType(inputShape->at(0));
  for (size_t e = 0; e < block.width(); e++) {
    length += shape::length(inputShape->at(e));
    const DataType inputType = ArrayOptions::dataType(inputShape->at(e));
    // Strings of different string dtypes flatten into input 0's dtype: the op body re-encodes them
    // (strings::writeMapped), and Flatten.calculateOutputDataTypes types the output as input 0's.
    REQUIRE_TRUE(dtype == inputType || (DataTypeUtils::isS(dtype) && DataTypeUtils::isS(inputType)), 0,
                 "Flatten: all input arrays must have the same datatype, or all be strings: input %i is %s, input 0 is %s",
                 static_cast<int>(e), DataTypeUtils::asString(inputType).c_str(), DataTypeUtils::asString(dtype).c_str());
  }

  return SHAPELIST(ConstantShapeHelper::getInstance().vectorShapeInfo(length, dtype));
}
}  // namespace ops
}  // namespace sd

#endif
