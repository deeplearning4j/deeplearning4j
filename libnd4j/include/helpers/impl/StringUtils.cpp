/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// Created by raver119 on 20/04/18.
// @author Oleg Semeniv <oleg.semeniv@gmail.com>
//
#include <helpers/BitwiseUtils.h>
#include <helpers/StringMovement.h>
#include <helpers/StringStorage.h>
#include <helpers/StringUtils.h>

#include <bitset>

#include "execution/Threads.h"
#include "helpers/ShapeUtils.h"

namespace sd {

namespace strings {

StoredStrings storedStrings(NDArray& array) {
  StoredStrings stored;
  stored.count = array.lengthOf();
  // buffer() of a string dtype is the allocation base (string storage has offset 0).
  auto* base = reinterpret_cast<const int8_t*>(array.buffer());
  stored.offsets = reinterpret_cast<const LongType*>(base);
  stored.payload = base + ShapeUtils::stringBufferHeaderRequirements(stored.count);
  return stored;
}

namespace {
// Whether `array` and `output` hold one storage: the same array, buffer object or host allocation (an in-place call, or
// a second array over the output's allocation). writeStrings reallocates that storage, so such an operand is read from
// a copy taken before the write.
bool sharesStorage(NDArray& array, NDArray& output) {
  if (&array == &output) return true;
  DataBuffer* arrayBuffer = array.dataBuffer();
  DataBuffer* outputBuffer = output.dataBuffer();
  if (arrayBuffer == nullptr || outputBuffer == nullptr) return false;
  return arrayBuffer == outputBuffer ||
         (arrayBuffer->primary() != nullptr && arrayBuffer->primary() == outputBuffer->primary());
}

template <typename Text>
void appendEncoded(TranscodedStrings& out, const Text& text) {
  const auto* bytes = reinterpret_cast<const int8_t*>(text.data());
  out.payload.insert(out.payload.end(), bytes, bytes + text.size() * sizeof(typename Text::value_type));
  out.offsets.push_back(static_cast<LongType>(out.payload.size()));
}
}  // namespace

void transcode(const char* op, NDArray& array, DataType type, TranscodedStrings& out) {
  const LongType count = array.lengthOf();
  out.offsets.assign(1, 0);
  out.offsets.reserve(static_cast<size_t>(count) + 1);
  out.payload.clear();
  for (LongType i = 0; i < count; ++i) {
    switch (type) {
#ifdef HAS_UTF8
      case DataType::UTF8:
        appendEncoded(out, array.e<std::string>(i));
        break;
#endif
#ifdef HAS_UTF16
      case DataType::UTF16:
        appendEncoded(out, array.e<std::u16string>(i));
        break;
#endif
#ifdef HAS_UTF32
      case DataType::UTF32:
        appendEncoded(out, array.e<std::u32string>(i));
        break;
#endif
      default: {
        const std::string message = std::string(op) + ": this build holds no " + DataTypeUtils::asString(type) +
                                    " string encoding to transcode " + DataTypeUtils::asString(array.dataType()) +
                                    " into";
        THROW_EXCEPTION(message.c_str());
      }
    }
  }
}

StoredStrings stringsFor(const char* op, NDArray& array, NDArray& output, TranscodedStrings& holder) {
  if (!array.isS()) {
    const std::string message = std::string(op) + ": reads strings into a " + DataTypeUtils::asString(output.dataType()) +
                                " output, but an operand is " + DataTypeUtils::asString(array.dataType()) +
                                " (strings and numbers do not convert into each other)";
    THROW_EXCEPTION(message.c_str());
  }
  if (array.dataType() == output.dataType() && !sharesStorage(array, output)) {
    return storedStrings(array);
  }
  transcode(op, array, output.dataType(), holder);
  return holder.view();
}

}  // namespace strings

// z = x broadcast to z's shape, each string re-encoded in z's string dtype. Aligned from the last axis, every axis of x
// is z's extent or 1 and x has no more axes than z; z's C-order element o is x's element at o's coordinates with x's
// unit axes held at 0. z's storage is rewritten once (header, then payloads); x is read in place when it has z's dtype
// and its own storage, otherwise from a transcoded copy (a copy too when x shares z's buffer, which the write
// reallocates).
void StringUtils::broadcastStringAssign(NDArray* x, NDArray* z) {
  const char* op = "assign (strings)";
  if (x == nullptr || z == nullptr || !x->isS() || !z->isS()) {
    const std::string message =
        std::string(op) + ": copies a string array into a string array, got " +
        (x == nullptr ? std::string("null") : DataTypeUtils::asString(x->dataType())) + " into " +
        (z == nullptr ? std::string("null") : DataTypeUtils::asString(z->dataType()));
    THROW_EXCEPTION(message.c_str());
  }
  const int xRank = x->rankOf();
  const int zRank = z->rankOf();
  bool fits = xRank <= zRank;
  for (int d = 0; fits && d < xRank; ++d) {
    const LongType extent = x->sizeAt(d);
    fits = extent == z->sizeAt(zRank - xRank + d) || extent == 1;
  }
  if (!fits || (x->lengthOf() == 0 && z->lengthOf() != 0)) {
    const std::string message = std::string(op) + ": a string array of shape " + ShapeUtils::shapeAsString(x) +
                                " does not broadcast into the output shape " + ShapeUtils::shapeAsString(z);
    THROW_EXCEPTION(message.c_str());
  }
  const LongType count = z->lengthOf();
  if (count == 0) return;

  // x's C-order extent strides; a unit axis of x repeats along z's axis.
  std::vector<LongType> xStride(static_cast<size_t>(xRank), 1);
  for (int d = xRank - 2; d >= 0; --d) xStride[d] = xStride[d + 1] * x->sizeAt(d + 1);
  std::vector<LongType> sourceOf(static_cast<size_t>(count), 0);
  if (x->lengthOf() != 1) {
    for (LongType o = 0; o < count; ++o) {
      LongType rest = o;
      LongType source = 0;
      for (int d = zRank - 1; d >= 0; --d) {
        const LongType extent = z->sizeAt(d);
        const LongType coordinate = rest % extent;
        rest /= extent;
        const int xd = d - (zRank - xRank);
        if (xd >= 0 && x->sizeAt(xd) != 1) source += coordinate * xStride[xd];
      }
      sourceOf[o] = source;
    }
  }

  strings::writeMapped(op, *x, *z, sourceOf);
}

template <typename T>
void StringUtils::convertStringsForDifferentDataType(NDArray* sourceArray, NDArray* targetArray) {
  if (!sourceArray->isS() || !targetArray->isS()) THROW_EXCEPTION("Source or target array is not a string array!");

  int numStrings = sourceArray->isScalar() ? 1 : sourceArray->lengthOf();

  auto inData = sourceArray->bufferAsT<int8_t>() + ShapeUtils::stringBufferHeaderRequirements(sourceArray->lengthOf());
  auto outData = targetArray->bufferAsT<int8_t>() + ShapeUtils::stringBufferHeaderRequirements(targetArray->lengthOf());

  const auto nInputoffsets = sourceArray->bufferAsT<LongType>();
  const auto nOutputoffsets = targetArray->bufferAsT<LongType>();

  for (int e = 0; e < numStrings; e++) {
    auto idata = inData + nInputoffsets[e];
    auto cdata = outData + nOutputoffsets[e];

    // Element e's own stored length: the unicode converters take the input's size (UTF-8 bytes, or UTF-16 / UTF-32
    // code units), never the element's absolute end offset in the payload.
    const LongType bytes = nInputoffsets[e + 1] - nInputoffsets[e];

    // Convert based on target type (using UTF conversions)
    if (DataTypeUtils::fromT<T>() == UTF16) {
      if (sourceArray->dataType() == UTF8) {
        unicode::utf8to16(idata, cdata, bytes);
      } else if(sourceArray->dataType() == UTF32) {
        unicode::utf32to16(idata, cdata, (bytes / sizeof(char32_t)));
      }
    } else if (DataTypeUtils::fromT<T>() == UTF32) {
      if (sourceArray->dataType() == UTF8) {
        unicode::utf8to32(idata, cdata, bytes);
      } else if(sourceArray->dataType() == UTF16) {
        unicode::utf16to32(idata, cdata, (bytes / sizeof(char16_t)));
      }
    } else {
      if (sourceArray->dataType() == UTF16) {
        unicode::utf16to8(idata, cdata, (bytes / sizeof(char16_t)));
      } else if(sourceArray->dataType() == UTF32) {
        unicode::utf32to8(idata, cdata, (bytes / sizeof(char32_t)));
      }
    }
  }
}

#define DEFINE_CONVERT(T) template void StringUtils::convertStringsForDifferentDataType<GET_SECOND(T)>(NDArray* sourceArray, NDArray* targetArray);
ITERATE_LIST((SD_STRING_TYPES),DEFINE_CONVERT)


template <typename T>
std::vector<LongType> StringUtils::calculateOffsetsForTargetDataType(NDArray* sourceArray) {
  if (!sourceArray->isS()) THROW_EXCEPTION("Source array is not a string array!");

  LongType offsetsLength = ShapeUtils::stringBufferHeaderRequirements(sourceArray->lengthOf());

  std::vector<LongType> offsets(sourceArray->lengthOf() + 1);

  const auto nInputoffsets = sourceArray->bufferAsT<LongType>();

  LongType start = 0, stop = 0;
  LongType dataLength = 0;

  int numStrings = sourceArray->isScalar() ? 1 : sourceArray->lengthOf();
  auto data = sourceArray->bufferAsT<int8_t>() + offsetsLength;
  for (LongType e = 0; e < numStrings; e++) {
    offsets[e] = dataLength;
    start = nInputoffsets[e];
    stop = nInputoffsets[e + 1];
    // Element e's own stored length (UTF-8 bytes, or UTF-16 / UTF-32 code units below), never its absolute end.
    const LongType bytes = stop - start;

    // Determine size difference based on the target type (using UTF conversions)
    if (sourceArray->dataType() == UTF8) {
      dataLength += (DataTypeUtils::fromT<T>() == UTF16)
                        ? unicode::offsetUtf8StringInUtf16(data + start, bytes)
                        : unicode::offsetUtf8StringInUtf32(data + start, bytes);
    } else if (sourceArray->dataType() == UTF16) {
      dataLength += (DataTypeUtils::fromT<T>() == UTF32)
                        ? unicode::offsetUtf16StringInUtf32(data + start, (bytes / sizeof(char16_t)))
                        : unicode::offsetUtf16StringInUtf8(data + start, (bytes / sizeof(char16_t)));
    } else if (sourceArray->dataType() == UTF32) {
      dataLength += (DataTypeUtils::fromT<T>() == UTF16)
                        ? unicode::offsetUtf32StringInUtf16(data + start, (bytes / sizeof(char32_t)))
                        : unicode::offsetUtf32StringInUtf8(data + start, (bytes / sizeof(char32_t)));
    }
  }

  offsets[numStrings] = dataLength;

  return offsets;
}
#define DEFINE_OFFSET(T) template std::vector<LongType> StringUtils::calculateOffsetsForTargetDataType<GET_SECOND(T)>(NDArray* sourceArray);
ITERATE_LIST((SD_STRING_TYPES),DEFINE_OFFSET)

template <typename T>
std::string StringUtils::bitsToString(T value) {
  return std::bitset<sizeof(T) * 8>(value).to_string();
}

template std::string StringUtils::bitsToString(int value);
template std::string StringUtils::bitsToString(uint32_t value);
template std::string StringUtils::bitsToString(LongType value);
template std::string StringUtils::bitsToString(uint64_t value);

LongType StringUtils::byteLength(NDArray& array) {
  if (!array.isS()) {
    std::string __dt_msg = std::string("StringUtils::byteLength expects one of String types;") +
        "; Actual: [" + DataTypeUtils::asString(array.dataType()) + "]";
    THROW_EXCEPTION(__dt_msg.c_str());
  }

  auto buffer = array.bufferAsT<LongType>();
  return buffer[array.lengthOf()];
}

std::vector<std::string> StringUtils::split(const std::string& haystack, const std::string& delimiter) {
  std::vector<std::string> output;

  std::string::size_type prev_pos = 0, pos = 0;

  // iterating through the haystack till the end
  while ((pos = haystack.find(delimiter, pos)) != std::string::npos) {
    output.emplace_back(haystack.substr(prev_pos, pos - prev_pos));
    prev_pos = ++pos;
  }

  output.emplace_back(haystack.substr(prev_pos, pos - prev_pos));  // Last word

  return output;
}

bool StringUtils::u8StringToU16String(const std::string& u8, std::u16string& u16) {
  if (u8.empty()) return false;

  u16.resize(unicode::offsetUtf8StringInUtf16(u8.data(), u8.size()) / sizeof(char16_t));
  if (u8.size() == u16.size())
    u16.assign(u8.begin(), u8.end());
  else
    return unicode::utf8to16(u8.data(), &u16[0], u8.size());

  return true;
}

bool StringUtils::u8StringToU32String(const std::string& u8, std::u32string& u32) {
  if (u8.empty()) return false;

  u32.resize(unicode::offsetUtf8StringInUtf32(u8.data(), u8.size()) / sizeof(char32_t));
  if (u8.size() == u32.size())
    u32.assign(u8.begin(), u8.end());
  else
    return unicode::utf8to32(u8.data(), &u32[0], u8.size());

  return true;
}

bool StringUtils::u16StringToU32String(const std::u16string& u16, std::u32string& u32) {
  if (u16.empty()) return false;

  u32.resize(unicode::offsetUtf16StringInUtf32(u16.data(), u16.size()) / sizeof(char32_t));
  if (u16.size() == u32.size())
    u32.assign(u16.begin(), u16.end());
  else
    return unicode::utf16to32(u16.data(), &u32[0], u16.size());

  return true;
}

bool StringUtils::u16StringToU8String(const std::u16string& u16, std::string& u8) {
  if (u16.empty()) return false;

  u8.resize(unicode::offsetUtf16StringInUtf8(u16.data(), u16.size()));
  if (u16.size() == u8.size())
    u8.assign(u16.begin(), u16.end());
  else
    return unicode::utf16to8(u16.data(), &u8[0], u16.size());

  return true;
}

bool StringUtils::u32StringToU16String(const std::u32string& u32, std::u16string& u16) {
  if (u32.empty()) return false;

  u16.resize(unicode::offsetUtf32StringInUtf16(u32.data(), u32.size()) / sizeof(char16_t));
  if (u32.size() == u16.size())
    u16.assign(u32.begin(), u32.end());
  else
    return unicode::utf32to16(u32.data(), &u16[0], u32.size());

  return true;
}

bool StringUtils::u32StringToU8String(const std::u32string& u32, std::string& u8) {
  if (u32.empty()) return false;

  u8.resize(unicode::offsetUtf32StringInUtf8(u32.data(), u32.size()));
  if (u32.size() == u8.size())
    u8.assign(u32.begin(), u32.end());
  else
    return unicode::utf32to8(u32.data(), &u8[0], u32.size());

  return true;
}

template <typename T>
std::string StringUtils::vectorToString(const std::vector<T>& vec) {
  std::string result;
  for (auto v : vec) result += valueToString<T>(v);

  return result;
}

template std::string StringUtils::vectorToString(const std::vector<int>& vec);
template std::string StringUtils::vectorToString(const std::vector<LongType>& vec);
template std::string StringUtils::vectorToString(const std::vector<int16_t>& vec);
template std::string StringUtils::vectorToString(const std::vector<uint32_t>& vec);
}  // namespace sd
