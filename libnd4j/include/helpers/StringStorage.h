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

#ifndef LIBND4J_STRINGSTORAGE_H
#define LIBND4J_STRINGSTORAGE_H

#include <array/NDArray.h>
#include <helpers/ShapeUtils.h>

#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace strings {

// Host primitives over string array storage (UTF8, UTF16, UTF32). A string array stores an offset header of
// length + 1 LongType entries followed by the payload, dense at offset 0: header slot i holds the element at C-order
// logical index i (ShapeUtils' string layout contract), its bytes [offsets[i], offsets[i + 1]) of the payload. Every
// chip keeps string arrays on the host, so ops that move strings re-encode the output storage here. Callers hold
// NDArray::preparePrimaryUse / registerPrimaryUse around the read and the write.

// One string array's elements as stored, or a transcoded copy of them.
struct StoredStrings {
  const LongType* offsets = nullptr;
  const int8_t* payload = nullptr;
  LongType count = 0;

  LongType bytes(LongType i) const { return offsets[i + 1] - offsets[i]; }
  const int8_t* at(LongType i) const { return payload + offsets[i]; }
};

// A string array's elements encoded in a string dtype, held by this record.
struct TranscodedStrings {
  std::vector<LongType> offsets;
  std::vector<int8_t> payload;

  StoredStrings view() const {
    StoredStrings stored;
    stored.offsets = offsets.data();
    stored.payload = payload.data();
    stored.count = static_cast<LongType>(offsets.size()) - 1;
    return stored;
  }
};

// `array`'s storage read in place.
SD_LIB_HIDDEN StoredStrings storedStrings(NDArray& array);

// `array`'s elements encoded in string dtype `type` into `out`, one element at a time through NDArray::e's own UTF
// conversions (a copy when `type` is `array`'s own dtype). `op` names the caller in errors.
SD_LIB_HIDDEN void transcode(const char* op, NDArray& array, DataType type, TranscodedStrings& out);

// `array`'s elements as `output`'s string dtype holds them: `array`'s own storage when it has that dtype and does not
// share `output`'s buffer (which writeStrings reallocates), otherwise a transcoded copy held by `holder`. A non-string
// `array` THROWs: strings and numbers do not convert into each other.
SD_LIB_HIDDEN StoredStrings stringsFor(const char* op, NDArray& array, NDArray& output, TranscodedStrings& holder);

// Writes `count` strings into `output`'s storage: element o of `output` is element(o), a (bytes, byte length) pair
// whose bytes stay valid while this runs (they must not point into `output`'s own storage, which this reallocates).
// The header is sized and written first, then every payload in C order.
template <typename Element>
void writeStrings(const char* op, NDArray& output, LongType count, const Element& element) {
  if (output.lengthOf() != count) {
    const std::string message = std::string(op) + ": the string output holds " + std::to_string(output.lengthOf()) +
                                " elements where the call moves " + std::to_string(count);
    THROW_EXCEPTION(message.c_str());
  }
  const LongType header = ShapeUtils::stringBufferHeaderRequirements(count);
  LongType payloadBytes = 0;
  for (LongType o = 0; o < count; ++o) {
    const LongType bytes = element(o).second;
    if (bytes > std::numeric_limits<LongType>::max() - header - payloadBytes) {
      const std::string message = std::string(op) + ": the string output's storage overflows a 64-bit byte count";
      THROW_EXCEPTION(message.c_str());
    }
    payloadBytes += bytes;
  }
  output.dataBuffer()->expand(static_cast<uint64_t>(header + payloadBytes));
  auto* base = reinterpret_cast<int8_t*>(output.buffer());
  auto* offsets = reinterpret_cast<LongType*>(base);
  int8_t* payload = base + header;
  LongType at = 0;
  for (LongType o = 0; o < count; ++o) {
    const auto stored = element(o);
    offsets[o] = at;
    if (stored.second > 0) std::memcpy(payload + at, stored.first, static_cast<size_t>(stored.second));
    at += stored.second;
  }
  offsets[count] = at;
}

}  // namespace strings
}  // namespace sd

#endif  // LIBND4J_STRINGSTORAGE_H
