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

// ADR-0194 R4: the one identity projection (see CanonicalBindingLayout.h).

#include <graph/CanonicalBindingLayout.h>
#include <helpers/shape.h>

#include <algorithm>

namespace sd {
namespace graph {

namespace {

constexpr const char* kEveryText = "every";
constexpr const char* kRowsPrefix = "rows=";
// A row count longer than this is not a record any artifact wrote (and would overflow the parse).
constexpr size_t kMaxRowCountDigits = 9;

}  // namespace

std::vector<LongType> canonicalBindingLayout(const LongType* shapeInfo, const BakedExtentDeclaration& baked,
                                             size_t row) {
  const LongType rank = shapeInfo[0];
  const LongType length = shape::shapeInfoLength(rank);
  std::vector<LongType> words(shapeInfo, shapeInfo + length);
  // [rank, extents x rank, strides x rank, extra, ews, order]
  // INC-8937b0e9d3c2: the element-wise-stride word is never identity, under every declaration including every(). No
  // emitter reads it, and it is not a function of the extents and strides: one layout carries 1 or -1 depending on how
  // its array was built (proc-505: equal shape, strides, order and extra word, ews 1 vs -1).
  words[length - 2] = kCanonicalUnbakedEws;
  // A rank-0 argument has no axis to leave unbaked: its other words always stay themselves.
  if (baked.everyExtent || rank == 0) return words;
  for (LongType d = 0; d < rank; ++d) {
    const size_t axis = static_cast<size_t>(d);
    words[1 + d] = canonicalExtent(words[1 + d], baked.bakes(row, axis));
    words[1 + rank + d] = canonicalStride(words[1 + rank + d], baked.bakesStride(row, axis));
  }
  return words;
}

bool sameCanonicalBindingLayout(const LongType* compiled, const LongType* live, const BakedExtentDeclaration& baked,
                                size_t row) {
  if (compiled == nullptr || live == nullptr) return compiled == live;
  if (compiled[0] != live[0]) return false;
  if (baked.everyExtent) {
    // Every word but the element-wise stride at length - 2 (INC-8937b0e9d3c2), without allocating.
    const LongType length = shape::shapeInfoLength(compiled[0]);
    return std::equal(compiled, compiled + length - 2, live) && compiled[length - 1] == live[length - 1];
  }
  return canonicalBindingLayout(compiled, baked, row) == canonicalBindingLayout(live, baked, row);
}

bool sameCanonicalExtents(const std::vector<LongType>& compiled, const std::vector<LongType>& live,
                          const BakedExtentDeclaration& baked, size_t row) {
  if (compiled.size() != live.size()) return false;
  if (baked.everyExtent) return compiled == live;
  for (size_t axis = 0; axis < compiled.size(); ++axis) {
    const bool bakedAxis = baked.bakes(row, axis);
    if (canonicalExtent(compiled[axis], bakedAxis) != canonicalExtent(live[axis], bakedAxis)) return false;
  }
  return true;
}

bool bindingBakes(const BakedExtentDeclaration& baked, const std::vector<int>& rowBindings, int binding, size_t axis,
                  uint8_t bits) {
  if (baked.everyExtent) return true;
  bool named = false;
  for (size_t row = 0; row < rowBindings.size(); ++row) {
    if (binding == kNoPlanBinding || rowBindings[row] != binding) continue;
    named = true;
    if (row < baked.baked.size() && axis < baked.baked[row].size()) {
      if ((baked.baked[row][axis] & bits) == bits) return true;
    } else if (baked.unrecordedBaked) {
      // An entry the record omits counts as baked in a real record (GraphBackend.h); none() bakes nothing.
      return true;
    }
  }
  // A binding no row of the record names: baked in a real record (nothing proves the artifact reads it at run
  // time), not baked under none() (no artifact).
  return named ? false : baked.unrecordedBaked;
}

BakedExtentDeclaration bakedExtentsOnto(const BakedExtentDeclaration& baked, const std::vector<int>& rowBindings,
                                        const std::vector<int>& targets) {
  if (baked.everyExtent) return BakedExtentDeclaration::every();
  // none() (no artifact) stays none(): it bakes nothing on any target.
  if (!baked.unrecordedBaked && baked.baked.empty()) return BakedExtentDeclaration::none();
  // A real record over `targets`, every axis up to SD_MAX_RANK recorded; anything past that counts as baked.
  BakedExtentDeclaration onto;
  onto.everyExtent = false;
  onto.unrecordedBaked = baked.unrecordedBaked;
  onto.baked.resize(targets.size());
  for (size_t target = 0; target < targets.size(); ++target) {
    std::vector<uint8_t>& axes = onto.baked[target];
    axes.assign(static_cast<size_t>(SD_MAX_RANK), 0);
    for (size_t axis = 0; axis < axes.size(); ++axis) {
      if (bindingBakes(baked, rowBindings, targets[target], axis, BakedExtentDeclaration::kExtent))
        axes[axis] |= BakedExtentDeclaration::kExtent;
      if (bindingBakes(baked, rowBindings, targets[target], axis, BakedExtentDeclaration::kStride))
        axes[axis] |= BakedExtentDeclaration::kStride;
    }
  }
  return onto;
}

BakedExtentDeclaration unionBakedExtents(const BakedExtentDeclaration& a, const BakedExtentDeclaration& b) {
  if (a.everyExtent || b.everyExtent) return BakedExtentDeclaration::every();
  constexpr uint8_t kWholeAxis = BakedExtentDeclaration::kExtent | BakedExtentDeclaration::kStride;
  BakedExtentDeclaration both;
  both.everyExtent = false;
  // An entry either side omits is baked when that side says so (a real record); union(none(), X) keeps X's rule.
  both.unrecordedBaked = a.unrecordedBaked || b.unrecordedBaked;
  const uint8_t aOmitted = a.unrecordedBaked ? kWholeAxis : 0;
  const uint8_t bOmitted = b.unrecordedBaked ? kWholeAxis : 0;
  both.baked.resize(std::max(a.baked.size(), b.baked.size()));
  for (size_t row = 0; row < both.baked.size(); ++row) {
    const std::vector<uint8_t> empty;
    const std::vector<uint8_t>& lhs = row < a.baked.size() ? a.baked[row] : empty;
    const std::vector<uint8_t>& rhs = row < b.baked.size() ? b.baked[row] : empty;
    both.baked[row].assign(std::max(lhs.size(), rhs.size()), 0);
    for (size_t axis = 0; axis < both.baked[row].size(); ++axis) {
      const uint8_t left = axis < lhs.size() ? lhs[axis] : aOmitted;
      const uint8_t right = axis < rhs.size() ? rhs[axis] : bOmitted;
      both.baked[row][axis] = static_cast<uint8_t>(left | right);
    }
  }
  return both;
}

std::string encodeBakedExtents(const BakedExtentDeclaration& baked) {
  if (baked.everyExtent) return kEveryText;
  std::string text = std::string(kRowsPrefix) + std::to_string(baked.baked.size()) + ":";
  for (size_t row = 0; row < baked.baked.size(); ++row) {
    if (row > 0) text += ';';
    for (const uint8_t mask : baked.baked[row]) text += static_cast<char>('0' + (mask & 0x3));
  }
  return text;
}

std::string decodeBakedExtents(const std::string& text, BakedExtentDeclaration* baked) {
  if (text == kEveryText) {
    *baked = BakedExtentDeclaration::every();
    return "";
  }
  const std::string prefix = kRowsPrefix;
  if (text.compare(0, prefix.size(), prefix) != 0)
    return "'" + text + "' is neither '" + kEveryText + "' nor '" + prefix + "<rows>:<masks>'";
  const size_t colon = text.find(':', prefix.size());
  if (colon == std::string::npos) return "'" + text + "' has no ':' after its row count";
  const std::string count = text.substr(prefix.size(), colon - prefix.size());
  if (count.empty() || count.size() > kMaxRowCountDigits || count.find_first_not_of("0123456789") != std::string::npos)
    return "'" + text + "' has row count '" + count + "', not a decimal of at most " +
           std::to_string(kMaxRowCountDigits) + " digits";
  const size_t rows = static_cast<size_t>(std::stoull(count));
  // An artifact's record is a real record, never none(): whatever it omits counts as baked.
  BakedExtentDeclaration decoded;
  decoded.everyExtent = false;
  decoded.unrecordedBaked = true;
  decoded.baked.resize(rows);
  const std::string body = text.substr(colon + 1);
  size_t row = 0;
  for (size_t at = 0; at < body.size(); ++at) {
    const char c = body[at];
    if (c == ';') {
      ++row;
      if (row >= rows) return "'" + text + "' holds more than its " + std::to_string(rows) + " rows";
      continue;
    }
    if (rows == 0) return "'" + text + "' records 0 rows but holds masks";
    if (c < '0' || c > '3') return "'" + text + "' holds mask '" + std::string(1, c) + "', not 0-3";
    decoded.baked[row].push_back(static_cast<uint8_t>(c - '0'));
  }
  // n rows are written with n - 1 separators; a missing separator is a truncated record.
  if (rows > 0 && row + 1 != rows)
    return "'" + text + "' holds " + std::to_string(row + 1) + " rows, not " + std::to_string(rows);
  *baked = std::move(decoded);
  return "";
}

std::string recordedBakedExtents(const std::map<std::string, std::string>& record, size_t rows,
                                 BakedExtentDeclaration* baked) {
  const auto field = record.find(kBakedExtentsRecordField);
  if (field == record.end()) {
    *baked = BakedExtentDeclaration::every();
    return "";
  }
  BakedExtentDeclaration decoded;
  const std::string unreadable = decodeBakedExtents(field->second, &decoded);
  if (!unreadable.empty())
    return std::string("the artifact's ") + kBakedExtentsRecordField + " record is unreadable: " + unreadable;
  if (!decoded.everyExtent && decoded.baked.size() != rows)
    return std::string("the artifact's ") + kBakedExtentsRecordField + " record holds " +
           std::to_string(decoded.baked.size()) + " rows for " + std::to_string(rows) + " kernel arguments";
  *baked = std::move(decoded);
  return "";
}

}  // namespace graph
}  // namespace sd
