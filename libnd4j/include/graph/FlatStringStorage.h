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

// The one decoder of serialized string storage, shared by FlatUtils::fromFlatArray and SdnbReader::loadFlatArray.
// Included only by those two translation units.

#ifndef LIBND4J_FLATSTRINGSTORAGE_H
#define LIBND4J_FLATSTRINGSTORAGE_H

#include <array/ByteOrder.h>
#include <array/ByteOrderUtils.h>
#include <array/DataTypeUtils.h>
#include <array/NDArrayFactory.h>
#include <graph/generated/array_generated.h>
#include <helpers/BitwiseUtils.h>

#include <cstring>
#include <string>
#include <vector>

namespace sd {
namespace graph {
namespace flat_string_storage {

// Whether dtype is a string enumerator, whether or not this build renders it. Callers branch on this rather than on
// DataTypeUtils::isS (false for a string type a selective build left out), so string storage never reaches a
// fixed-width copy: restore() rejects a string type this build does not render.
inline bool isStringType(DataType dtype) { return dtype == UTF8 || dtype == UTF16 || dtype == UTF32; }

// The elements of serialized string storage in its own encoding (CharT = char for UTF8, char16_t for UTF16, char32_t
// for UTF32). The bytes are a string NDArray's own storage (NDArray::asByteVector): (length + 1) LongType BYTE offsets,
// then the payload of code units. swapBytes means the storage was written on a host of the other byte order: the
// offsets and the multi-byte units are swapped back (UTF8's one-byte units need none). Each element is copied by its
// byte length, so an embedded U+0000 stays in the string.
template <typename CharT>
std::vector<std::basic_string<CharT>> elements(const int8_t *bytes, size_t size, LongType length, bool swapBytes,
                                               const char *caller) {
  const size_t headerBytes = static_cast<size_t>(length + 1) * sizeof(LongType);
  if (length < 0 || bytes == nullptr || size < headerBytes) {
    std::string message(caller);
    message += ": string storage is shorter than its offset header";
    THROW_EXCEPTION(message.c_str());
  }

  std::vector<LongType> offsets(static_cast<size_t>(length) + 1);
  memcpy(offsets.data(), bytes, headerBytes);
  if (swapBytes)
    for (auto &offset : offsets) offset = BitwiseUtils::swap_bytes<LongType>(offset);

  const size_t payloadBytes = size - headerBytes;
  const int8_t *payload = bytes + headerBytes;
  std::vector<std::basic_string<CharT>> strings(static_cast<size_t>(length));
  for (LongType e = 0; e < length; e++) {
    const LongType start = offsets[e];
    const LongType end = offsets[e + 1];
    if (start < 0 || end < start || static_cast<size_t>(end) > payloadBytes ||
        (end - start) % static_cast<LongType>(sizeof(CharT)) != 0) {
      std::string message(caller);
      message += ": string storage offsets do not describe its payload";
      THROW_EXCEPTION(message.c_str());
    }
    auto &element = strings[e];
    element.resize(static_cast<size_t>(end - start) / sizeof(CharT));
    if (!element.empty()) memcpy(&element[0], payload + start, static_cast<size_t>(end - start));
    if (swapBytes && sizeof(CharT) > 1)
      for (auto &unit : element) unit = BitwiseUtils::swap_bytes<CharT>(unit);
  }
  return strings;
}

// A string NDArray of `shape` (order 'c', as every string array is) with `length` elements, rebuilt from serialized
// string storage written in serializedOrder.
inline NDArray *restore(const int8_t *bytes, size_t size, std::vector<LongType> &shape, LongType length,
                        DataType dtype, ::graph::ByteOrder serializedOrder, const char *caller) {
  const bool hostIsBE = BitwiseUtils::isBE();
  const sd::ByteOrder order = ByteOrderUtils::fromFlatByteOrder(serializedOrder);
  const bool swapBytes = hostIsBE ? order != sd::BE : order != sd::LE;
  switch (dtype) {
#if defined(HAS_UTF8)
    case UTF8:
      return NDArrayFactory::string_(shape, elements<char>(bytes, size, length, swapBytes, caller), UTF8);
#endif
#if defined(HAS_UTF16)
    case UTF16:
      return NDArrayFactory::string_(shape, elements<char16_t>(bytes, size, length, swapBytes, caller), UTF16);
#endif
#if defined(HAS_UTF32)
    case UTF32:
      return NDArrayFactory::string_(shape, elements<char32_t>(bytes, size, length, swapBytes, caller), UTF32);
#endif
    default: {
      std::string message(caller);
      message += ": this build does not render the string data type ";
      message += DataTypeUtils::asString(dtype);
      THROW_EXCEPTION(message.c_str());
    }
  }
}

}  // namespace flat_string_storage
}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_FLATSTRINGSTORAGE_H
