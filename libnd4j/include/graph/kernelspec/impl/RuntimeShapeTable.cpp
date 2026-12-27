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

// ADR-0194 section 2: the runtime shape table's layout, fill and width class.
// See RuntimeShapeTable.h.

#include <graph/kernelspec/IndexWidth.h>
#include <graph/kernelspec/RuntimeShapeTable.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <helpers/ShapeUtils.h>
#include <helpers/shape.h>

#include <limits>

namespace sd {
namespace kernelspec {

const char* indexWidthClassName(IndexWidthClass width) {
  switch (width) {
    case IndexWidthClass::NARROW: return "narrow";
    case IndexWidthClass::WIDE: return "wide";
  }
  return "unknown";
}

namespace {

// Words of one record of an operand of `rank` axes: offset, extents, strides.
int64_t recordWords(int rank) { return 1 + 2 * static_cast<int64_t>(rank); }

int32_t checkedWordCount(int64_t words) {
  if (words > static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
    THROW_EXCEPTION("RuntimeShapeTableLayout: the table exceeds 2^31 - 1 words");
  return static_cast<int32_t>(words);
}

const char* kindName(ShapeTableOperandKind kind) {
  return kind == ShapeTableOperandKind::INPUT ? "input" : "output";
}

std::string ranksText(const std::vector<int>& ranks) {
  std::string text = "[";
  for (size_t i = 0; i < ranks.size(); ++i) text += (i > 0 ? "," : "") + std::to_string(ranks[i]);
  return text + "]";
}

int32_t resolvedAxis(int32_t axis, int rank, ShapeTableOperandKind kind) {
  const int64_t resolved = axis < 0 ? static_cast<int64_t>(rank) + axis : static_cast<int64_t>(axis);
  if (resolved < 0 || resolved >= rank)
    THROW_EXCEPTION(("RuntimeShapeTableLayout: axis " + std::to_string(axis) + " is outside the " +
                     std::string(kindName(kind)) + "'s rank " + std::to_string(rank))
                        .c_str());
  return static_cast<int32_t>(resolved);
}

}  // namespace

RuntimeShapeTableLayout::RuntimeShapeTableLayout(std::vector<int> inputRanks, std::vector<int> outputRanks,
                                                 size_t arguments)
    : inputRanks_(std::move(inputRanks)), outputRanks_(std::move(outputRanks)), arguments_(arguments) {
  int64_t word = 0;
  auto append = [&](int rank) {
    if (rank < 0) THROW_EXCEPTION("RuntimeShapeTableLayout: an operand has a negative rank");
    recordStarts_.push_back(checkedWordCount(word));
    word += recordWords(rank);
  };
  for (const int rank : inputRanks_) append(rank);
  for (const int rank : outputRanks_) append(rank);
  argumentStart_ = checkedWordCount(word);
  words_ = checkedWordCount(word + static_cast<int64_t>(arguments_));
}

int32_t RuntimeShapeTableLayout::argumentWord(size_t argument) const {
  if (argument >= arguments_)
    THROW_EXCEPTION(("RuntimeShapeTableLayout: size argument " + std::to_string(argument) + " is outside the layout (" +
                     std::to_string(arguments_) + " held)")
                        .c_str());
  return argumentStart_ + static_cast<int32_t>(argument);
}

RuntimeShapeTableLayout RuntimeShapeTableLayout::of(const SlotDescriptor& slot, size_t arguments) {
  std::vector<int> inputRanks;
  inputRanks.reserve(slot.inputs.size());
  for (const SlotOperand& operand : slot.inputs) inputRanks.push_back(static_cast<int>(operand.shape.size()));
  std::vector<int> outputRanks;
  outputRanks.reserve(slot.outputs.size());
  for (const SlotOperand& operand : slot.outputs) outputRanks.push_back(static_cast<int>(operand.shape.size()));
  return RuntimeShapeTableLayout(std::move(inputRanks), std::move(outputRanks), arguments);
}

int32_t RuntimeShapeTableLayout::recordStart(const ShapeTableOperandRef& ref) const {
  const bool input = ref.kind == ShapeTableOperandKind::INPUT;
  const size_t count = input ? inputRanks_.size() : outputRanks_.size();
  if (ref.ordinal < 0 || static_cast<size_t>(ref.ordinal) >= count)
    THROW_EXCEPTION(("RuntimeShapeTableLayout: " + std::string(kindName(ref.kind)) + " " +
                     std::to_string(ref.ordinal) + " is outside the layout (" + std::to_string(count) + " held)")
                        .c_str());
  return recordStarts_[(input ? 0 : inputRanks_.size()) + static_cast<size_t>(ref.ordinal)];
}

int RuntimeShapeTableLayout::rank(const ShapeTableOperandRef& ref) const {
  recordStart(ref);  // validates the reference
  const auto ordinal = static_cast<size_t>(ref.ordinal);
  return ref.kind == ShapeTableOperandKind::INPUT ? inputRanks_[ordinal] : outputRanks_[ordinal];
}

int32_t RuntimeShapeTableLayout::offsetWord(const ShapeTableOperandRef& ref) const { return recordStart(ref); }

int32_t RuntimeShapeTableLayout::extentWord(const ShapeTableOperandRef& ref, int32_t axis) const {
  const int r = rank(ref);
  return recordStart(ref) + 1 + resolvedAxis(axis, r, ref.kind);
}

int32_t RuntimeShapeTableLayout::strideWord(const ShapeTableOperandRef& ref, int32_t axis) const {
  const int r = rank(ref);
  return recordStart(ref) + 1 + r + resolvedAxis(axis, r, ref.kind);
}

std::string RuntimeShapeTableLayout::identityText() const {
  return "i" + ranksText(inputRanks_) + "o" + ranksText(outputRanks_) + "a" + std::to_string(arguments_);
}

bool RuntimeShapeTableLayout::operator==(const RuntimeShapeTableLayout& other) const {
  return inputRanks_ == other.inputRanks_ && outputRanks_ == other.outputRanks_ && arguments_ == other.arguments_;
}

namespace {

void requireOperandCounts(const RuntimeShapeTableLayout& layout, size_t inputs, size_t outputs) {
  if (inputs != layout.inputs() || outputs != layout.outputs())
    THROW_EXCEPTION(("writeRuntimeShapeTable: " + std::to_string(inputs) + " inputs and " + std::to_string(outputs) +
                     " outputs bound to the layout " + layout.identityText())
                        .c_str());
}

void writeRecord(const RuntimeShapeTableLayout& layout, const ShapeTableOperandRef& ref, int rank,
                 const LongType* extents, const LongType* strides, LongType offset, std::vector<int64_t>& words) {
  if (rank != layout.rank(ref))
    THROW_EXCEPTION(("writeRuntimeShapeTable: " + std::string(kindName(ref.kind)) + " " +
                     std::to_string(ref.ordinal) + " has rank " + std::to_string(rank) +
                     ", the artifact was compiled for rank " + std::to_string(layout.rank(ref)))
                        .c_str());
  words[static_cast<size_t>(layout.offsetWord(ref))] = static_cast<int64_t>(offset);
  for (int axis = 0; axis < rank; ++axis) {
    words[static_cast<size_t>(layout.extentWord(ref, axis))] = static_cast<int64_t>(extents[axis]);
    words[static_cast<size_t>(layout.strideWord(ref, axis))] = static_cast<int64_t>(strides[axis]);
  }
}

}  // namespace

void writeRuntimeShapeTable(const RuntimeShapeTableLayout& layout, const std::vector<ShapeTableOperandValues>& inputs,
                            const std::vector<ShapeTableOperandValues>& outputs,
                            const std::vector<LongType>& arguments, std::vector<int64_t>& words) {
  requireOperandCounts(layout, inputs.size(), outputs.size());
  if (arguments.size() != layout.arguments())
    THROW_EXCEPTION("writeRuntimeShapeTable: the size arguments do not match the layout");
  words.assign(static_cast<size_t>(layout.words()), 0);
  for (size_t a = 0; a < arguments.size(); ++a)
    words[static_cast<size_t>(layout.argumentWord(a))] = static_cast<int64_t>(arguments[a]);
  auto record = [&](ShapeTableOperandKind kind, size_t ordinal, const ShapeTableOperandValues& values) {
    const ShapeTableOperandRef ref{kind, static_cast<int32_t>(ordinal)};
    if (values.shapeInfo == nullptr)
      THROW_EXCEPTION(("writeRuntimeShapeTable: " + std::string(kindName(kind)) + " " + std::to_string(ordinal) +
                       " has no shapeInfo")
                          .c_str());
    writeRecord(layout, ref, shape::rank(values.shapeInfo), shape::shapeOf(values.shapeInfo),
                shape::stride(values.shapeInfo), values.elementOffset, words);
  };
  for (size_t i = 0; i < inputs.size(); ++i) record(ShapeTableOperandKind::INPUT, i, inputs[i]);
  for (size_t k = 0; k < outputs.size(); ++k) record(ShapeTableOperandKind::OUTPUT, k, outputs[k]);
}

void writeRuntimeShapeTable(const RuntimeShapeTableLayout& layout, const SlotDescriptor& slot,
                            const std::vector<int>& argumentIArgs, const std::vector<LongType>& iArgs,
                            const std::vector<LongType>& trailingArguments, std::vector<int64_t>& words) {
  requireOperandCounts(layout, slot.inputs.size(), slot.outputs.size());
  if (argumentIArgs.size() + trailingArguments.size() != layout.arguments())
    THROW_EXCEPTION("writeRuntimeShapeTable: the size-argument ordinals and trailing words do not match the layout");
  words.assign(static_cast<size_t>(layout.words()), 0);
  for (size_t a = 0; a < argumentIArgs.size(); ++a) {
    const int ordinal = argumentIArgs[a];
    if (ordinal < 0 || static_cast<size_t>(ordinal) >= iArgs.size())
      THROW_EXCEPTION(("writeRuntimeShapeTable: size argument " + std::to_string(a) + " names iArg " +
                       std::to_string(ordinal) + ", which the execution does not carry")
                          .c_str());
    words[static_cast<size_t>(layout.argumentWord(a))] = static_cast<int64_t>(iArgs[static_cast<size_t>(ordinal)]);
  }
  for (size_t t = 0; t < trailingArguments.size(); ++t)
    words[static_cast<size_t>(layout.argumentWord(argumentIArgs.size() + t))] =
        static_cast<int64_t>(trailingArguments[t]);
  auto record = [&](ShapeTableOperandKind kind, size_t ordinal, const SlotOperand& operand) {
    const ShapeTableOperandRef ref{kind, static_cast<int32_t>(ordinal)};
    if (operand.strides.size() != operand.shape.size())
      THROW_EXCEPTION(("writeRuntimeShapeTable: " + std::string(kindName(kind)) + " " + std::to_string(ordinal) +
                       " is described with " + std::to_string(operand.shape.size()) + " extents and " +
                       std::to_string(operand.strides.size()) + " strides")
                          .c_str());
    writeRecord(layout, ref, static_cast<int>(operand.shape.size()), operand.shape.data(), operand.strides.data(), 0,
                words);
  };
  for (size_t i = 0; i < slot.inputs.size(); ++i) record(ShapeTableOperandKind::INPUT, i, slot.inputs[i]);
  for (size_t k = 0; k < slot.outputs.size(); ++k) record(ShapeTableOperandKind::OUTPUT, k, slot.outputs[k]);
}

DataType runtimeShapeTableType(IndexWidthClass width) {
  return width == IndexWidthClass::NARROW ? DataType::INT32 : DataType::INT64;
}

std::vector<uint8_t> runtimeShapeTableBytes(const std::vector<int64_t>& words, IndexWidthClass width) {
  const size_t wordBytes = width == IndexWidthClass::NARROW ? 4 : 8;
  std::vector<uint8_t> bytes(words.size() * wordBytes);
  for (size_t w = 0; w < words.size(); ++w) {
    const int64_t value = words[w];
    if (wordBytes == 4 && (value > std::numeric_limits<int32_t>::max() || value < std::numeric_limits<int32_t>::min()))
      THROW_EXCEPTION(("runtimeShapeTableBytes: word " + std::to_string(w) + " (" + std::to_string(value) +
                       ") does not fit the narrow table the width class chose")
                          .c_str());
    const uint64_t bits = static_cast<uint64_t>(value);
    for (size_t b = 0; b < wordBytes; ++b) bytes[w * wordBytes + b] = static_cast<uint8_t>(bits >> (b * 8));
  }
  return bytes;
}

IndexWidthClass runtimeShapeTableIndexWidth(const RuntimeShapeTableLayout& layout, const std::vector<int64_t>& words,
                                            const std::vector<LongType>& derivedCounts, std::string& unrepresentable) {
  if (words.size() != static_cast<size_t>(layout.words()))
    THROW_EXCEPTION("runtimeShapeTableIndexWidth: the table does not match its layout");
  // ADR-0194 section 4: the table holds each of its words (every extent, stride, offset and size argument) in its own
  // element type (runtimeShapeTableType). An operand with a zero extent addresses nothing, so the reach test below
  // returns at the zero (stridedLayoutNeeds64BitIndex) and says nothing about that operand's other words. Those may
  // still lie past the narrow range: the extent of an empty [0, 3000000000], or the C stride 2^32 of an empty
  // [0, 65536, 65536]. Any word outside the narrow range makes the table WIDE, so a legal call runs. Its words are
  // never truncated, and runtimeShapeTableBytes never refuses them.
  bool wide = false;
  for (const int64_t word : words) wide = wide || indexValueNeeds64Bit(static_cast<LongType>(word));
  auto operand = [&](const ShapeTableOperandRef& ref) {
    const int rank = layout.rank(ref);
    constexpr int kInlineRank = 16;
    LongType inlineExtents[kInlineRank];
    LongType inlineStrides[kInlineRank];
    std::vector<LongType> heapExtents;
    std::vector<LongType> heapStrides;
    LongType* extPtr = inlineExtents;
    LongType* strPtr = inlineStrides;
    if (rank > kInlineRank) {
      heapExtents.resize(static_cast<size_t>(rank));
      heapStrides.resize(static_cast<size_t>(rank));
      extPtr = heapExtents.data();
      strPtr = heapStrides.data();
    }
    for (int axis = 0; axis < rank; ++axis) {
      extPtr[axis] = static_cast<LongType>(words[static_cast<size_t>(layout.extentWord(ref, axis))]);
      strPtr[axis] = static_cast<LongType>(words[static_cast<size_t>(layout.strideWord(ref, axis))]);
    }
    const LongType offset = static_cast<LongType>(words[static_cast<size_t>(layout.offsetWord(ref))]);
    // Single stridedReach pass (replaces separate stridedSpanOf + stridedLayoutNeeds64BitIndex
    // calls that previously heap-allocated two vectors and computed stridedReach twice).
    LongType low = 0;
    LongType high = 0;
    const bool valid = (rank == 0) || ShapeUtils::stridedReach(rank, extPtr, strPtr, low, high);
    if (!valid) {
      if (unrepresentable.empty())
        unrepresentable = "an operand's strided reach overflows a 64-bit index, so no index width addresses it";
      wide = true;
      return;
    }
    if (!wide) {
      bool empty = false;
      LongType count = 1;
      for (int axis = 0; axis < rank; ++axis) {
        const LongType extent = extPtr[axis];
        if (extent == 0) {
          empty = true;
          break;
        }
        if (extent < 0 || count > kNarrowIndexLimit / extent) {
          wide = true;
          break;
        }
        count *= extent;
      }
      if (!empty && !wide) {
        const LongType top = std::max<LongType>(0, offset);
        const LongType bottom = std::min<LongType>(0, offset);
        wide = high > kNarrowIndexLimit - top || low < -kNarrowIndexLimit - bottom;
      }
    }
  };
  for (size_t i = 0; i < layout.inputs(); ++i)
    operand(ShapeTableOperandRef{ShapeTableOperandKind::INPUT, static_cast<int32_t>(i)});
  for (size_t k = 0; k < layout.outputs(); ++k)
    operand(ShapeTableOperandRef{ShapeTableOperandKind::OUTPUT, static_cast<int32_t>(k)});
  // The size arguments are words of the table, so the word test above already classified them.
  for (const LongType count : derivedCounts) wide = wide || indexCountNeeds64Bit(count);
  return wide ? IndexWidthClass::WIDE : IndexWidthClass::NARROW;
}

const char* shapeWordRuleName(ShapeWordRule rule) {
  switch (rule) {
    case ShapeWordRule::EXTENT: return "EXTENT";
    case ShapeWordRule::NEXT_POW2: return "NEXT_POW2";
    case ShapeWordRule::BITONIC_ROUNDS: return "BITONIC_ROUNDS";
  }
  return "UNKNOWN";
}

LongType derivedShapeWord(ShapeWordRule rule, LongType extent) {
  if (extent < 0) THROW_EXCEPTION("derivedShapeWord: a negative extent derives no word");
  switch (rule) {
    case ShapeWordRule::EXTENT:
      return extent;
    case ShapeWordRule::NEXT_POW2: {
      LongType width = 1;
      while (width < extent) {
        if (width > std::numeric_limits<LongType>::max() / 2)
          THROW_EXCEPTION("derivedShapeWord: NEXT_POW2 of the extent leaves INT64");
        width <<= 1;
      }
      return width;
    }
    case ShapeWordRule::BITONIC_ROUNDS: {
      LongType levels = 0;
      for (LongType w = derivedShapeWord(ShapeWordRule::NEXT_POW2, extent); w > 1; w >>= 1) ++levels;
      return levels * (levels + 1) / 2;
    }
  }
  THROW_EXCEPTION("derivedShapeWord: unknown ShapeWordRule");
}

}  // namespace kernelspec
}  // namespace sd
