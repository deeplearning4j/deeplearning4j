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

#include <array/DataTypeUtils.h>
#include <helpers/StringMovement.h>
#include <helpers/StringStorage.h>

#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace strings {

void writeMapped(const char* op, const std::vector<NDArray*>& sources, NDArray& output,
                 const std::vector<SourceElement>& map, NDArray* fill) {
  if (!output.isS()) {
    const std::string message = std::string(op) + ": moves strings into a string output, but the output is " +
                                DataTypeUtils::asString(output.dataType()) +
                                " (strings and numbers do not convert into each other)";
    THROW_EXCEPTION(message.c_str());
  }
  const LongType count = output.lengthOf();
  if (static_cast<LongType>(map.size()) != count) {
    const std::string message = std::string(op) + ": the map names " + std::to_string(map.size()) +
                                " sources for the " + std::to_string(count) + " strings of the output";
    THROW_EXCEPTION(message.c_str());
  }
  for (size_t k = 0; k < sources.size(); ++k) {
    if (sources[k] == nullptr) {
      const std::string message = std::string(op) + ": source " + std::to_string(k) + " is null";
      THROW_EXCEPTION(message.c_str());
    }
  }
  std::vector<NDArray*> reads(sources.begin(), sources.end());
  if (fill != nullptr) reads.push_back(fill);
  NDArray::preparePrimaryUse({&output}, reads);

  // Every source as the output's string dtype holds it (stringsFor): read in place when it has that dtype and its own
  // storage, otherwise from a copy -- a transcoded one, or a snapshot of a source sharing the output's storage, which
  // writeStrings reallocates before it reads any payload. An empty source holds nothing a map entry can name.
  std::vector<TranscodedStrings> held(sources.size());
  std::vector<StoredStrings> stored(sources.size());
  for (size_t k = 0; k < sources.size(); ++k) {
    if (sources[k]->lengthOf() == 0) continue;
    stored[k] = stringsFor(op, *sources[k], output, held[k]);
  }
  const int8_t* fillBytes = nullptr;
  LongType fillLength = 0;
  TranscodedStrings heldFill;
  if (fill != nullptr) {
    const StoredStrings fillStrings = stringsFor(op, *fill, output, heldFill);
    if (fillStrings.count < 1) {
      const std::string message = std::string(op) + ": the fill value holds no string";
      THROW_EXCEPTION(message.c_str());
    }
    fillBytes = fillStrings.at(0);
    fillLength = fillStrings.bytes(0);
  }

  // Checked before the output is rewritten, so a bad entry leaves it untouched.
  const int numSources = static_cast<int>(sources.size());
  for (LongType o = 0; o < count; ++o) {
    const SourceElement& entry = map[static_cast<size_t>(o)];
    if (entry.source < 0) continue;
    if (entry.source >= numSources || entry.index < 0 ||
        entry.index >= stored[static_cast<size_t>(entry.source)].count) {
      const std::string message =
          std::string(op) + ": output element " + std::to_string(o) + " names element " +
          std::to_string(entry.index) + " of source " + std::to_string(entry.source) + ", which " +
          (entry.source >= numSources ? std::string("does not exist")
                                      : "holds " + std::to_string(stored[static_cast<size_t>(entry.source)].count) +
                                            " strings");
      THROW_EXCEPTION(message.c_str());
    }
  }
  writeStrings(op, output, count, [&](LongType o) -> std::pair<const int8_t*, LongType> {
    const SourceElement& entry = map[static_cast<size_t>(o)];
    if (entry.source < 0) return {fillBytes, fillLength};
    const StoredStrings& source = stored[static_cast<size_t>(entry.source)];
    return {source.at(entry.index), source.bytes(entry.index)};
  });
  NDArray::registerPrimaryUse({&output}, reads);
}

void writeMapped(const char* op, NDArray& source, NDArray& output, const std::vector<LongType>& map) {
  std::vector<SourceElement> entries(map.size());
  for (size_t o = 0; o < map.size(); ++o) {
    entries[o].source = 0;
    entries[o].index = map[o];
  }
  writeMapped(op, std::vector<NDArray*>{&source}, output, entries);
}

void cCoordsOf(LongType index, int rank, const LongType* shape, LongType* coords) {
  for (int d = rank - 1; d >= 0; --d) {
    const LongType extent = shape[d];
    coords[d] = extent > 0 ? index % extent : 0;
    index = extent > 0 ? index / extent : 0;
  }
}

LongType cIndexOf(int rank, const LongType* shape, const LongType* coords) {
  LongType index = 0;
  for (int d = 0; d < rank; ++d) index = index * shape[d] + coords[d];
  return index;
}

}  // namespace strings
}  // namespace sd
