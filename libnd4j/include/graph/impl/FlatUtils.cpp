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
// Created by raver119 on 22.11.2017.
//
#include <array/ByteOrder.h>
#include <array/ByteOrderUtils.h>
#include <array/DataTypeConversions.h>
#include <array/DataTypeUtils.h>
#include <array/NDArrayFactory.h>
#include <graph/FlatStringStorage.h>
#include <graph/FlatUtils.h>
#include <helpers/BitwiseUtils.h>

namespace sd {
namespace graph {
std::pair<int, int> FlatUtils::fromIntPair(::graph::IntPair *pair) { return std::pair<int, int>(pair->first(), pair->second()); }

std::pair<LongType, LongType> FlatUtils::fromLongPair(::graph::LongPair *pair) {
  return std::pair<LongType, LongType>(pair->first(), pair->second());
}

NDArray *FlatUtils::fromFlatArray(const ::graph::FlatArray *flatArray) {
  auto rank = static_cast<int>(flatArray->shape()->Get(0));
  auto newShape = new LongType[shape::shapeInfoLength(rank) + SD_SHAPE_ALLOC_PADDING];
  memcpy(newShape, flatArray->shape()->data(), shape::shapeInfoByteLength(rank));

  auto length = shape::length(newShape);
  auto dtype = DataTypeUtils::fromFlatDataType(flatArray->dtype());

  // empty arrays is special case, nothing to restore here
  if (shape::isEmptyConst(newShape)) {
    delete[] newShape;
    return NDArrayFactory::empty_(dtype, nullptr);
  }
  // String arrays are rebuilt element by element in their own encoding (string order is always 'c'); the
  // fixed-width copy below has no meaning for their offset header + payload layout. The branch tests the string
  // enumerators, not DataTypeUtils::isS, so a string type this build leaves out is rejected by restore() instead of
  // being read as fixed-width elements.
  if (flat_string_storage::isStringType(dtype)) {
    std::vector<LongType> shapeVector(newShape + 1, newShape + 1 + rank);
    delete[] newShape;
    const auto *raw = flatArray->buffer();
    return flat_string_storage::restore(raw == nullptr ? nullptr : reinterpret_cast<const int8_t *>(raw->data()),
                                        raw == nullptr ? 0 : static_cast<size_t>(raw->size()), shapeVector, length,
                                        dtype, flatArray->byteOrder(), "FlatUtils::fromFlatArray");
  }

  auto newBuffer = new int8_t[length * DataTypeUtils::sizeOf(dtype)];

  BUILD_SINGLE_SELECTOR(dtype, DataTypeConversions,
                        ::convertType(newBuffer, (void *)flatArray->buffer()->data(), dtype,
                                      ByteOrderUtils::fromFlatByteOrder(flatArray->byteOrder()), length),
                        SD_COMMON_TYPES);

  auto array = new NDArray(newBuffer, newShape, LaunchContext::defaultContext(), true, 0);

  delete[] newShape;
  return array;
}

flatbuffers::Offset<::graph::FlatArray> FlatUtils::toFlatArray(flatbuffers::FlatBufferBuilder &builder, NDArray &array) {
  auto byteVector = array.asByteVector();

  auto fBuffer = builder.CreateVector(byteVector);
  auto vec = array.getShapeInfoAsFlatVector();
  auto fShape = builder.CreateVector(*vec);
  delete vec;
  auto bo = static_cast<::graph::ByteOrder>(BitwiseUtils::asByteOrder());

  return CreateFlatArray(builder, fShape, fBuffer, static_cast<::graph::DType>(array.dataType()), bo);
}
}  // namespace graph
}  // namespace sd
