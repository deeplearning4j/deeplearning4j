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
// @author George A. Shulinok <sgazeos@gmail.com>
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_bitcast)

#include <array/DataTypeUtils.h>
#include <helpers/ConstantShapeHelper.h>
#include <ops/declarable/headers/datatypes.h>

namespace sd {
namespace ops {

// The integer type of a storage element `width` bytes wide; UNKNOWN for a width
// with no fixed-width storage (strings).
static DataType bitcastStorageType(LongType width) {
  switch (width) {
    case 1: return DataType::INT8;
    case 2: return DataType::INT16;
    case 4: return DataType::INT32;
    case 8: return DataType::INT64;
    default: return DataType::UNKNOWN;
  }
}

// `array` re-read as integers of its own element width: the same DataBuffer,
// strides and offset, so every logical element keeps its bytes. Copies between
// such views never pass through a float or bool register, which could quiet a
// signalling NaN or normalize a BOOL byte other than 0/1.
static NDArray bitcastStorageView(NDArray* array, DataType storageType) {
  LongType* shapeInfo = ConstantShapeHelper::getInstance().castToDataType(array->shapeInfo(), storageType);
  return NDArray(array->dataBuffer(), shapeInfo, array->getContext(), array->offset());
}

static std::vector<LongType> bitcastShapeOf(NDArray* array) {
  std::vector<LongType>* owned = array->getShapeAsVector();
  std::vector<LongType> shape = *owned;
  delete owned;
  return shape;
}

CUSTOM_OP_IMPL(bitcast, 1, 1, false, 0, 1) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);
  // when empty - nothing to do
  DataType newType = DataTypeUtils::fromInt(INT_ARG(0));
  DataType oldType = input->dataType();
  // correct output shape to conform with output data type
  auto inputSize = DataTypeUtils::sizeOf(oldType);
  auto outputSize = DataTypeUtils::sizeOf(newType);
  auto lastSize = outputSize / inputSize;
  if (inputSize < outputSize) {
    REQUIRE_TRUE(static_cast<size_t>(input->sizeAt(-1)) == lastSize, 0,
                 "BITCAST: %llu > %llu. So last dimension should be %i, but %i given.", inputSize, outputSize, lastSize,
                 input->sizeAt(-1));
  }
  if (input->isEmpty()) {
    REQUIRE_TRUE(output->isEmpty(), 0, "BITCAST: If input is empty, output array must also be empty.");
    return sd::Status::OK;
  }

  const DataType inputStorage = bitcastStorageType(inputSize);
  const DataType outputStorage = bitcastStorageType(outputSize);
  REQUIRE_TRUE(inputStorage != DataType::UNKNOWN && outputStorage != DataType::UNKNOWN, 0,
               "BITCAST: %s -> %s has no fixed-width element storage to reinterpret",
               DataTypeUtils::asString(oldType).c_str(), DataTypeUtils::asString(newType).c_str());

  // The result holds the input's bytes in LOGICAL element order: logical element
  // i of the input supplies the bytes of output element i (equal width), of the
  // output's trailing-axis row i (narrowing) or comes from the input's trailing-
  // axis row i (widening). Both arrays may be views of any order, stride or
  // offset, so bytes are never copied from the start of either DataBuffer.
  NDArray inputBits = bitcastStorageView(input, inputStorage);
  NDArray outputBits = bitcastStorageView(output, outputStorage);
  if (inputSize == outputSize) {
    outputBits.assign(&inputBits);
    return sd::Status::OK;
  }
  // Different widths: pack the input densely in its own storage type, take the
  // packed bytes as a dense row-major array of the output's storage type and
  // shape (the bytes of one wide element are its trailing-axis row of narrow
  // elements in row-major order), then place that into the output's layout.
  std::vector<LongType> inputShape = bitcastShapeOf(input);
  std::vector<LongType> outputShape = bitcastShapeOf(output);
  NDArray packed('c', inputShape, inputStorage, input->getContext());
  packed.assign(&inputBits);
  NDArray reread('c', outputShape, outputStorage, output->getContext());
  REQUIRE_TRUE(packed.lengthOf() * inputSize == reread.lengthOf() * outputSize, 0,
               "BITCAST: input holds %lld bytes but output %lld",
               static_cast<long long>(packed.lengthOf() * inputSize),
               static_cast<long long>(reread.lengthOf() * outputSize));
  DataBuffer::memcpy(reread.dataBuffer(), packed.dataBuffer(), 0, 0, packed.lengthOf());
  outputBits.assign(&reread);

  return sd::Status::OK;
}
DECLARE_SYN(BitCast, bitcast);

DECLARE_SHAPE_FN(bitcast) {
  auto inShape = inputShape->at(0);
  auto inputRank = shape::rank(inShape);
  auto it = INT_ARG(0);
  DataType newType = DataTypeUtils::fromInt(it);
  DataType oldType = ArrayOptions::dataType(inShape);
  // correct output shape to conform with output data type
  auto inputSize = DataTypeUtils::sizeOf(oldType);
  auto outputSize = DataTypeUtils::sizeOf(newType);

  if (shape::length(inShape) == 0) {
    auto ret = SHAPELIST(ConstantShapeHelper::getInstance().castToDataType(inShape, newType));
    return ret;
  }
  if (inputSize == outputSize) {
    // only type should be changed
    auto ret = SHAPELIST(ConstantShapeHelper::getInstance().castToDataType(inShape, newType));
    return ret;
  } else if (inputSize > outputSize) {
    // range of output increased by 1 with inputSize / outputSize as last dimension
    std::vector<sd::LongType> shapeOf(inputRank + 1);
    int i;
    for (i = 0; i < inputRank; ++i) {
      shapeOf[i] = inShape[i + 1];
    }
    shapeOf[i] = inputSize / outputSize;
    auto outputShape = ConstantShapeHelper::getInstance().bufferForShapeInfo(newType, shape::order(inShape), shapeOf)->primary();
    return SHAPELIST(outputShape);
  }
  REQUIRE_TRUE(shape::sizeAt(inShape, static_cast<size_t>(static_cast<sd::LongType>(-1))) ==
                   static_cast<sd::LongType>(outputSize / inputSize), 0,
               "BITCAST: %llu > %llu. So last dimension should be %i, but %i given.", inputSize, outputSize,
               outputSize / inputSize, shape::sizeAt(inShape, static_cast<sd::LongType>(-1)));
  std::vector<sd::LongType> shapeOf(inputRank - 1);

  for (size_t i = 0; i < shapeOf.size(); ++i) {
    shapeOf[i] = inShape[i + 1];
  }

  auto outputShape = ConstantShapeHelper::getInstance().createShapeInfo(newType, shape::order(inShape), shapeOf);
  return SHAPELIST(outputShape);
}

DECLARE_TYPES(bitcast) {

  getOpDescriptor()->setAllowedInputTypes(sd::DataType::ANY)->setAllowedOutputTypes(sd::DataType::ANY);
  // Not OP_TRAIT_UNARY_ELEMENTWISE: that trait is a same-position map of one input into an output of its shape
  // (FusionPass's isElementwiseSlot and the chain consumers read it so). Only an equal-width bitcast keeps the shape;
  // a narrowing one appends a trailing axis and a widening one folds the trailing axis away (DECLARE_SHAPE_FN above), an
  // output element then being made of a whole row of input elements. CAST stays: the dtype changes.
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_CAST);
}
}  // namespace ops
}  // namespace sd

#endif
