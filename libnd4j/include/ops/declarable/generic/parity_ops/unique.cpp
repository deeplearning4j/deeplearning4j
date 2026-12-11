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
#if NOT_EXCLUDED(OP_unique)

#include <array/NDArrayFactory.h>
#include <helpers/StringMovement.h>
#include <helpers/StringStorage.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/unique.h>

#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace ops {
namespace {
// Strings are made unique here, in the generic op, for every chip (the numeric helpers are per backend). Order is
// first occurrence over the input's C-order elements, as the numeric helpers order them. Two strings are equal when
// their stored code units are: the values take the input's string dtype, so no re-encoding decides equality, and for
// valid text equal code units are equal code points.
struct StringUniques {
  std::vector<LongType> firstAt;  // each distinct string's first C index, in first-occurrence order
  std::vector<LongType> slotOf;   // per input element, its distinct string's position in firstAt
  std::vector<LongType> counts;   // per distinct string, its number of occurrences
};

StringUniques stringUniques(NDArray& input) {
  StringUniques uniques;
  if (input.lengthOf() == 0) return uniques;
  NDArray::preparePrimaryUse({}, {&input});
  const strings::StoredStrings stored = strings::storedStrings(input);
  std::unordered_map<std::string, LongType> slotByText;
  uniques.slotOf.resize(static_cast<size_t>(stored.count));
  for (LongType e = 0; e < stored.count; ++e) {
    std::string text(reinterpret_cast<const char*>(stored.at(e)), static_cast<size_t>(stored.bytes(e)));
    auto found = slotByText.find(text);
    LongType slot;
    if (found == slotByText.end()) {
      slot = static_cast<LongType>(uniques.firstAt.size());
      slotByText.emplace(std::move(text), slot);
      uniques.firstAt.push_back(e);
      uniques.counts.push_back(1);
    } else {
      slot = found->second;
      ++uniques.counts[static_cast<size_t>(slot)];
    }
    uniques.slotOf[static_cast<size_t>(e)] = slot;
  }
  NDArray::registerPrimaryUse({}, {&input});
  return uniques;
}

// INT64 host values into an integer output of any width, through assign (which converts and keeps it coherent).
void assignLongs(NDArray& target, const std::vector<LongType>& values, LaunchContext* context) {
  if (values.empty()) return;
  NDArray* source =
      NDArrayFactory::create<LongType>(values, context != nullptr ? context : LaunchContext::defaultContext());
  target.assign(source);
  delete source;
}

Status uniqueStrings(const char* op, LaunchContext* context, NDArray* input, NDArray* values, NDArray* indices,
                     NDArray* counts) {
  const StringUniques uniques = stringUniques(*input);
  if (values->lengthOf() != static_cast<LongType>(uniques.firstAt.size()) ||
      indices->lengthOf() != static_cast<LongType>(uniques.slotOf.size())) {
    const std::string message = std::string(op) + ": " + std::to_string(uniques.firstAt.size()) +
                                " distinct strings in " + std::to_string(uniques.slotOf.size()) +
                                ", but the outputs hold " + std::to_string(values->lengthOf()) + " values and " +
                                std::to_string(indices->lengthOf()) + " indices";
    THROW_EXCEPTION(message.c_str());
  }
  if (!uniques.firstAt.empty()) strings::writeMapped(op, *input, *values, uniques.firstAt);
  assignLongs(*indices, uniques.slotOf, context);
  if (counts != nullptr) assignLongs(*counts, uniques.counts, context);
  return Status::OK;
}
}  // namespace

CUSTOM_OP_IMPL(unique, 1, 2, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto values = OUTPUT_VARIABLE(0);
  auto indices = OUTPUT_VARIABLE(1);

  REQUIRE_TRUE(x->dataType() == values->dataType(), 0, "Unique: input and output data types must be the same");

  if (x->isS()) return uniqueStrings("unique (strings)", block.launchContext(), x, values, indices, nullptr);
  return helpers::uniqueFunctor(block.launchContext(), x, values, indices, (NDArray*)nullptr);
}

DECLARE_SHAPE_FN(unique) {
  auto in = inputShape->at(0);
  auto source = INPUT_VARIABLE(0);
   LongType* valuesShape;
   LongType* indicesShape;

  NDArray* sourceFp32 = nullptr;
#ifdef HAS_FLOAT8
  if (source->dataType() == DataType::FLOAT8 || source->dataType() == DataType::FLOAT8_E5M2) {
    sourceFp32 = source->cast(DataType::FLOAT32);
  }
#endif
  NDArray* countSource = sourceFp32 != nullptr ? sourceFp32 : source;
  LongType uniqueCount = source->isS() ? static_cast<LongType>(stringUniques(*source).firstAt.size())
                                       : helpers::uniqueCount(block.launchContext(), countSource);
  delete sourceFp32;

  if (uniqueCount == 0) {  // empty value Shape
    valuesShape = ConstantShapeHelper::getInstance().emptyShapeInfo(source->dataType());
  } else {
    // all output shapes are 1D arrays (vectors)
    valuesShape = ConstantShapeHelper::getInstance().vectorShapeInfo(uniqueCount, ArrayOptions::dataType(in));
  }
  // second output is always LONG
  indicesShape = ConstantShapeHelper::getInstance().vectorShapeInfo(shape::length(in), INT64);


  return SHAPELIST(valuesShape, indicesShape);
}

CUSTOM_OP_IMPL(unique_with_counts, 1, 3, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto values = OUTPUT_VARIABLE(0);
  auto indices = OUTPUT_VARIABLE(1);
  auto counts = OUTPUT_VARIABLE(2);

  if (input->isS())
    return uniqueStrings("unique_with_counts (strings)", block.launchContext(), input, values, indices, counts);
  return helpers::uniqueFunctor(block.launchContext(), input, values, indices, counts);
}

DECLARE_SHAPE_FN(unique_with_counts) {
  auto in = inputShape->at(0);
  auto source = INPUT_VARIABLE(0);

  NDArray* sourceFp32 = nullptr;
#ifdef HAS_FLOAT8
  if (source->dataType() == DataType::FLOAT8 || source->dataType() == DataType::FLOAT8_E5M2) {
    sourceFp32 = source->cast(DataType::FLOAT32);
  }
#endif
  NDArray* countSource = sourceFp32 != nullptr ? sourceFp32 : source;
  LongType uniqueCount = source->isS() ? static_cast<LongType>(stringUniques(*source).firstAt.size())
                                       : helpers::uniqueCount(block.launchContext(), countSource);
  delete sourceFp32;
  // all output shapes are 1D arrays (vectors)
  auto valuesShape = ConstantShapeHelper::getInstance().vectorShapeInfo(uniqueCount, source->dataType());

  // second output is always LONG
  auto indicesShape = ConstantShapeHelper::getInstance().vectorShapeInfo(source->lengthOf(), INT64);

  // third one as well
  auto countsShape = ConstantShapeHelper::getInstance().vectorShapeInfo(uniqueCount, INT64);

  return SHAPELIST(valuesShape, indicesShape, countsShape);
}

DECLARE_TYPES(unique) {
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_DYNAMIC_OUTPUT_SIZE);
  // DECLARE_SHAPE_FN(unique) gives output 0 input 0's own dtype (ArrayOptions::dataType(in)),
  // and REQUIRE_TRUE above enforces x->dataType() == values->dataType(), so output 0 admits
  // every type input 0 does. helpers::uniqueFunctor/uniqueCount select over SD_COMMON_TYPES,
  // BOOL included. Strings are made unique in the op body (stringUniques).
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS, ALL_FLOATS, BOOL, ALL_STRINGS})
      ->setAllowedOutputTypes(0, {ALL_INTS, ALL_FLOATS, BOOL, ALL_STRINGS})
      ->setAllowedOutputTypes(1, {ALL_INTS});
}

DECLARE_TYPES(unique_with_counts) {
  // Same value-dependent gather as unique, plus a per-value count output.
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_DYNAMIC_OUTPUT_SIZE);
  getOpDescriptor()
      ->setAllowedInputTypes({ALL_INTS, ALL_FLOATS, BOOL, ALL_STRINGS})
      ->setAllowedOutputTypes(0, {ALL_INTS, ALL_FLOATS, BOOL, ALL_STRINGS})
      ->setAllowedOutputTypes(1, {ALL_INTS})
      ->setAllowedOutputTypes(2, {ALL_INTS});
}

}  // namespace ops
}  // namespace sd

#endif
