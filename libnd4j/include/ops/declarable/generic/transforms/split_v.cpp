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
#if NOT_EXCLUDED(OP_split_v)

#include <helpers/StringMovement.h>
#include <helpers/shape.h>
#include <ops/declarable/headers/parity_ops.h>

#include <cstring>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(split_v, 2, -1, false, 0, -2) {
  auto input = INPUT_VARIABLE(0);
  auto sizes = INPUT_VARIABLE(1);

  int axis = 0;

  if (block.getIArguments()->size() > 0) {
    axis = INT_ARG(0);
  } else if (block.width() > 2) {
    auto _a = INPUT_VARIABLE(2);
    axis = _a->e<int>(0);
  }

  if (axis < 0) axis += input->rankOf();

  // Handle empty input arrays — outputs are already empty from shape function
  if (input->isEmpty()) {
    return sd::Status::OK;
  }

  // Shape-fn UB audit: this op has no "-1 means infer the remainder" sentinel --
  // every size is taken at face value and chunk indices are advanced by it unconditionally. A
  // sizes vector that does not sum to the full axis extent used to walk `pos`/`indices` past the
  // input's own axis bound with no check, producing an out-of-range sub-array view. Required the
  // real contract explicitly instead of trusting caller-supplied sizes.
  {
    sd::LongType sizesSum = 0;
    for (sd::LongType e = 0; e < sizes->lengthOf(); e++) sizesSum += sizes->e<sd::LongType>(e);
    REQUIRE_TRUE(sizesSum == input->sizeAt(axis), 0,
                 "SplitV: sizes must sum to the full extent of axis %i (%i), but got sum %i instead",
                 axis, input->sizeAt(axis), sizesSum);
  }

  if (input->isS() || OUTPUT_VARIABLE(0)->isS()) {
    // Strings move element by element (helpers/StringMovement.h): part e's element at coordinates c is the input's at
    // c shifted along the axis by the sizes before e.
    const int rank = input->rankOf();
    const sd::LongType* inShape = shape::shapeOf(input->shapeInfo());
    std::vector<sd::LongType> extents(inShape, inShape + rank);
    NDArray::preparePrimaryUse({}, {sizes});
    std::vector<sd::LongType> partSizes(static_cast<size_t>(sizes->lengthOf()));
    for (sd::LongType e = 0; e < sizes->lengthOf(); e++) partSizes[static_cast<size_t>(e)] = sizes->e<sd::LongType>(e);
    NDArray::registerPrimaryUse({}, {sizes});
    sd::LongType start = 0;
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType e = 0; e < static_cast<sd::LongType>(partSizes.size()); e++) {
      extents[axis] = partSizes[static_cast<size_t>(e)];
      auto output = OUTPUT_VARIABLE(e);
      sd::LongType count = 1;
      for (int d = 0; d < rank; ++d) count *= extents[d];
      REQUIRE_TRUE(output->lengthOf() == count, 0, "SplitV: part %lld holds %lld strings, but its output %lld",
                   static_cast<long long>(e), static_cast<long long>(count), static_cast<long long>(output->lengthOf()));
      if (count > 0) {
        std::vector<sd::LongType> map(static_cast<size_t>(count));
        for (sd::LongType o = 0; o < count; ++o) {
          strings::cCoordsOf(o, rank, extents.data(), coords);
          coords[axis] += start;
          map[static_cast<size_t>(o)] = strings::cIndexOf(rank, inShape, coords);
        }
        strings::writeMapped("split_v (strings)", *input, *output, map);
      }
      start += partSizes[static_cast<size_t>(e)];
    }
    return sd::Status::OK;
  }

  const sd::LongType numChunks = sizes->lengthOf();
  std::vector<sd::LongType> chunkSizes(static_cast<size_t>(numChunks));
  for (sd::LongType e = 0; e < numChunks; e++) chunkSizes[static_cast<size_t>(e)] = sizes->e<sd::LongType>(e);

#if !defined(SD_CUDA) && !defined(SD_VULKAN)
  // Fast path: dense C-order raw-byte split directly into dense C-order outputs.
  // Eliminates per-chunk sub-array heap allocation, shapeInfo construction, and generic assign.
  const bool inDenseC = shape::strideDescendingCAscendingF(input->shapeInfo()) &&
                        (input->rankOf() <= 1 || input->ordering() == 'c');
  if (inDenseC && input->buffer() != nullptr && numChunks > 0) {
    bool allOutputsFast = true;
    std::vector<NDArray*> inList = {input};
    std::vector<NDArray*> outList;
    outList.reserve(static_cast<size_t>(numChunks));
    for (sd::LongType e = 0; e < numChunks; ++e) {
      auto output = OUTPUT_VARIABLE(e);
      REQUIRE_TRUE(output->dataType() == input->dataType(), 0,
                   "SplitV: all outputs must have same data type as input");
      if (chunkSizes[static_cast<size_t>(e)] == 0 || output->isEmpty() || output->lengthOf() == 0) continue;
      const bool outDenseC = shape::strideDescendingCAscendingF(output->shapeInfo()) &&
                             (output->rankOf() <= 1 || output->ordering() == 'c');
      if (!outDenseC || output->buffer() == nullptr || output->dataBuffer() == input->dataBuffer()) {
        allOutputsFast = false;
        break;
      }
      outList.push_back(output);
    }
    if (allOutputsFast) {
      if (outList.empty()) return sd::Status::OK;
      sd::LongType outer = 1;
      for (int d = 0; d < axis; ++d) outer *= input->sizeAt(d);
      const sd::LongType axisLen = input->sizeAt(axis);
      sd::LongType inner = 1;
      for (int d = axis + 1; d < input->rankOf(); ++d) inner *= input->sizeAt(d);
      const size_t elemBytes = input->sizeOfT();
      const size_t innerBytes = static_cast<size_t>(inner) * elemBytes;
      const size_t inOuterBytes = static_cast<size_t>(axisLen) * innerBytes;

      NDArray::preparePrimaryUse(outList, inList);
      const auto* inBase = static_cast<const uint8_t*>(input->bufferWithOffset(0));
      if (outer == 1) {
        sd::LongType pos = 0;
        for (sd::LongType e = 0; e < numChunks; ++e) {
          const sd::LongType c_size = chunkSizes[static_cast<size_t>(e)];
          if (c_size > 0) {
            auto output = OUTPUT_VARIABLE(e);
            auto* outBase = static_cast<uint8_t*>(output->bufferWithOffset(0));
            std::memcpy(outBase, inBase + static_cast<size_t>(pos) * innerBytes,
                        static_cast<size_t>(c_size) * innerBytes);
          }
          pos += c_size;
        }
      } else {
        sd::LongType pos = 0;
        for (sd::LongType e = 0; e < numChunks; ++e) {
          const sd::LongType c_size = chunkSizes[static_cast<size_t>(e)];
          if (c_size > 0) {
            auto output = OUTPUT_VARIABLE(e);
            auto* outBase = static_cast<uint8_t*>(output->bufferWithOffset(0));
            const size_t chunkBytes = static_cast<size_t>(c_size) * innerBytes;
            const size_t posBytes = static_cast<size_t>(pos) * innerBytes;
            for (sd::LongType o = 0; o < outer; ++o) {
              std::memcpy(outBase + static_cast<size_t>(o) * chunkBytes,
                          inBase + static_cast<size_t>(o) * inOuterBytes + posBytes, chunkBytes);
            }
          }
          pos += c_size;
        }
      }
      NDArray::registerPrimaryUse(outList, inList);
      return sd::Status::OK;
    }
  }
#endif

  std::vector<sd::LongType> axisVec = {axis};

  sd::LongType pos = 0;
  std::vector<sd::LongType> indices(2 * input->rankOf());

  for (sd::LongType e = 0; e < numChunks; e++) {
    sd::LongType c_size = chunkSizes[static_cast<size_t>(e)];

    for (int d = 0; d < input->rankOf(); d++) {
      if (d == axis)
        indices[2 * d + 1] = (indices[2 * d] = pos) + c_size;
      else
        indices[2 * d] = indices[2 * d + 1] = 0;
    }

    auto output = OUTPUT_VARIABLE(e);
    REQUIRE_TRUE(output->dataType() == input->dataType(), 0, "SplitV: all outputs must have same data type as input");

    auto sub = (*input)(indices);

    output->assign(sub);

    delete sub;
    pos += c_size;
  }

  return sd::Status::OK;
}

DECLARE_TYPES(split_v) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  getOpDescriptor()
      // Each chunk is a same-type assign, so BOOL splits like any other storage type
      ->setAllowedInputTypes(0, {ALL_INTS, ALL_FLOATS, BOOL, ALL_STRINGS})
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setAllowedInputTypes(2, {ALL_INTS})
      ->setAllowedOutputTypes({ALL_INTS, ALL_FLOATS, BOOL, ALL_STRINGS});
  getOpDescriptor()
      ->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_SPLIT_V |
                  OP_TRAIT_VALUE_DEPENDENT_SHAPE)
      // Sizes are always tensor-valued. An axis iArg replaces input 2 ONLY,
      // never the sizes at input 1 (both the body and shape function do this).
      ->setShapeValueInputs({1})
      ->addShapeValueInputs({2}, 3, 1)
      ->setNumberOfStructuralIArgs(1);
}

DECLARE_SHAPE_FN(split_v) {
  auto input = inputShape->at(0);
  // auto sizes = inputShape->at(1);

  auto shapeList = SHAPELIST();
  int rank = shape::rank(input);

  // 0 is just default axis
  int axis = 0;

  if (block.getIArguments()->size() > 0)
    axis = INT_ARG(0);
  else if (block.width() > 2) {
    auto _a = INPUT_VARIABLE(2);
    axis = _a->e<int>(0);
  }

  if (axis < 0) axis += shape::rank(input);

  // this op assumes we have sizes defined
  auto sizes = INPUT_VARIABLE(1);

  auto length = shape::length(inputShape->at(1));

  // Shape-fn UB audit: same sizesSum contract as the op body above, checked here too
  // so a bad sizes vector fails at shape-inference time with a clear message instead of
  // producing shapes the op body will then walk out of bounds on.
  {
    sd::LongType sizesSum = 0;
    for (sd::LongType e = 0; e < length; e++) sizesSum += sizes->e<sd::LongType>(e);
    REQUIRE_TRUE(sizesSum == shape::sizeAt(input, axis), 0,
                 "SplitV: sizes must sum to the full extent of axis %i (%i), but got sum %i instead",
                 axis, shape::sizeAt(input, axis), sizesSum);
  }

  for (sd::LongType e = 0; e < length; e++) {
    sd::LongType c_size = sizes->e<sd::LongType>(e);

    std::vector<sd::LongType> shape(rank);

    for (sd::LongType d = 0; d < rank; d++) {
      if (d != axis)
        shape[d] = shape::sizeAt(input, d);
      else
        shape[d] = c_size;
    }

    auto newShape =
        ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(input), shape::order(input), shape);
    shapeList->push_back(newShape);
  }

  return shapeList;
}
}  // namespace ops
}  // namespace sd

#endif
