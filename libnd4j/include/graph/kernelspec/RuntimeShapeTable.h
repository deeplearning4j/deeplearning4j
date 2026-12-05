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

// The runtime shape table (ADR-0194 section 2): what a native kernel receives
// in its operands' shapeInfos -- each operand's extents, element strides and
// element offset -- in the one layout every compiled lane reads. A compiled
// artifact never holds those values as constants of its text; it reads them
// from this table at run time, so one artifact serves every size of the same
// program, dtypes and ranks. Values derived from extents (a stage's row
// count, a scratch length, a TAD count) are computed from the table's words
// by the program itself, exactly as a native kernel derives them from its
// shapeInfo, so the table stays independent of how a lane stages the program.
//
// The table reaches a kernel as a RUNTIME_STATE operand
// (RuntimeStateContent::SHAPE_TABLE, SlotDescriptor.h): every lane already
// binds such operands as kernel arguments, and the plan refreshes them before
// every replay without baking them into a graph or a plan-cache key. A
// template reads a word as it reads any runtime scalar (a runtime Value).
//
// Layout: one table of little-endian words per dispatch, INT32 under the
// narrow index-width class and INT64 under the wide one. One record per
// tensor operand: the slot's inputs (slot order), then its outputs (slot
// order). A record of an operand of rank r is
//   [offset, extent_0 .. extent_{r-1}, stride_0 .. stride_{r-1}]
// (2r + 1 words). Then one word per size argument: an iArg the row's program
// reads as a size (segment_softmax's segment count K), in the order the
// dispatch lists them (RowDispatch::shapeTableIArgs). Its value is never part
// of artifact identity (compilationSlotDescriptor canonicalizes it). Every
// word position is a function of the operand ranks and the argument count
// only, never of an extent, so a template addresses the table with constant
// word indices and the artifact's identity names the ranks, not the sizes.
//
// The values come from the described operands (a plan's extents are fixed for
// that plan, so its table is too) or from live shapeInfos; several plans share
// one artifact, each binding its own table.

#ifndef LIBND4J_KERNELSPEC_RUNTIME_SHAPE_TABLE_H
#define LIBND4J_KERNELSPEC_RUNTIME_SHAPE_TABLE_H

#include <array/DataType.h>
#include <system/common.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

struct SlotDescriptor;

// Which operand a table record describes.
enum class ShapeTableOperandKind : uint8_t { INPUT = 0, OUTPUT = 1 };

struct ShapeTableOperandRef {
  ShapeTableOperandKind kind = ShapeTableOperandKind::INPUT;
  int32_t ordinal = -1;
};

// The index-width class an artifact is compiled for (ADR-0194 section 4):
// NARROW holds every count and address in a signed 32-bit integer, WIDE in a
// signed 64-bit one. Part of artifact identity; chosen at launch from the live
// table by runtimeShapeTableIndexWidth. The table's own element type follows
// it (runtimeShapeTableType).
enum class IndexWidthClass : uint8_t { NARROW = 0, WIDE = 1 };

const char* indexWidthClassName(IndexWidthClass width);

class RuntimeShapeTableLayout {
 public:
  RuntimeShapeTableLayout() = default;
  // From operand ranks and the size-argument count. Throws on a negative rank.
  RuntimeShapeTableLayout(std::vector<int> inputRanks, std::vector<int> outputRanks, size_t arguments = 0);

  // The layout of a slot: its operands' ranks (SlotOperand::shape sizes; only
  // the rank is read) and `arguments` size-argument words.
  static RuntimeShapeTableLayout of(const SlotDescriptor& slot, size_t arguments = 0);

  size_t inputs() const { return inputRanks_.size(); }
  size_t outputs() const { return outputRanks_.size(); }
  size_t arguments() const { return arguments_; }

  // The word of size argument `argument`. Throws outside the layout.
  int32_t argumentWord(size_t argument) const;

  // The rank the layout holds for `ref`. Throws for an operand outside it.
  int rank(const ShapeTableOperandRef& ref) const;

  // Word positions. `axis` is 0-based, or counted from the end when negative
  // (-1 the last axis: exprOutputCoordAxis's convention). Each throws for an
  // operand outside the layout or an axis outside the operand's rank; a
  // position is never clamped.
  int32_t offsetWord(const ShapeTableOperandRef& ref) const;
  int32_t extentWord(const ShapeTableOperandRef& ref, int32_t axis) const;
  int32_t strideWord(const ShapeTableOperandRef& ref, int32_t axis) const;

  // The table's length in words.
  int32_t words() const { return words_; }

  // The layout's identity: the operand ranks, which is exactly what the word
  // positions depend on ("i[2,3]o[2]"). Part of an artifact's identity; holds
  // no extent.
  std::string identityText() const;

  bool operator==(const RuntimeShapeTableLayout& other) const;
  bool operator!=(const RuntimeShapeTableLayout& other) const { return !(*this == other); }

 private:
  int32_t recordStart(const ShapeTableOperandRef& ref) const;

  std::vector<int> inputRanks_;
  std::vector<int> outputRanks_;
  // Record start word per operand, inputs then outputs.
  std::vector<int32_t> recordStarts_;
  size_t arguments_ = 0;
  int32_t argumentStart_ = 0;
  int32_t words_ = 0;
};

// One tensor operand's live values: its shapeInfo (rank, extents and strides
// are read from it) and its element offset from the pointer the lane binds
// (0 for a lane that binds view-shifted pointers).
struct ShapeTableOperandValues {
  const LongType* shapeInfo = nullptr;
  LongType elementOffset = 0;
};

// Writes every word of `layout` into `words` (resized to layout.words()) from
// the live shapeInfos. Throws when an operand's live rank differs from the
// layout's (the artifact was compiled for another rank: a contract violation,
// never adapted) or an operand is missing.
void writeRuntimeShapeTable(const RuntimeShapeTableLayout& layout, const std::vector<ShapeTableOperandValues>& inputs,
                            const std::vector<ShapeTableOperandValues>& outputs,
                            const std::vector<LongType>& arguments, std::vector<int64_t>& words);

// The same table from described operands: each record from its SlotOperand
// shape and strides, offset 0 (the lane binds view-shifted pointers), each
// size argument from `iArgs` (the execution's live iArgs, never a compilation
// descriptor's canonical ones) at the ordinal `argumentIArgs` lists, then the
// `trailingArguments` words as they are (the runtime integral scalars of the
// call, RowDispatch::integralScalarSources). Throws on a rank or count mismatch
// with `layout` or an ordinal outside `iArgs`.
void writeRuntimeShapeTable(const RuntimeShapeTableLayout& layout, const SlotDescriptor& slot,
                            const std::vector<int>& argumentIArgs, const std::vector<LongType>& iArgs,
                            const std::vector<LongType>& trailingArguments, std::vector<int64_t>& words);

// The element type of a table under `width`: INT32 (NARROW) or INT64 (WIDE).
DataType runtimeShapeTableType(IndexWidthClass width);

// `words` as the little-endian bytes of runtimeShapeTableType(width). Throws
// when a word does not fit a NARROW table (the width class was chosen for
// other values: a contract violation, never truncated).
std::vector<uint8_t> runtimeShapeTableBytes(const std::vector<int64_t>& words, IndexWidthClass width);

// The index-width class the table and the program's derived counts need
// (IndexWidth.h's one rule, ADR-0194 section 4): WIDE when any word of the
// table (every extent, stride, offset and size argument, including the words
// of an operand with a zero extent, whose reach test stops at the zero), any
// operand's element count or strided reach from its offset, or any of
// `derivedCounts` (launched positions, stage row counts, scratch lengths the
// program forms from the extents) leaves the narrow range. A table this
// classifies is never refused by runtimeShapeTableBytes and its words are
// never truncated. Sets `unrepresentable` (and answers WIDE) when an operand's
// reach overflows a 64-bit index, which no width addresses.
IndexWidthClass runtimeShapeTableIndexWidth(const RuntimeShapeTableLayout& layout, const std::vector<int64_t>& words,
                                            const std::vector<LongType>& derivedCounts, std::string& unrepresentable);

// How a word is derived from one extent (ADR-0194; ruling 2babb1eb (i)): the one rule set every
// host-derived table word, plan trip count and scratch size uses, so a plan's value and the word a
// kernel reads at run time are the same function of the same extent.
//   EXTENT          the extent itself;
//   NEXT_POW2       the smallest power of two >= the extent (1 for 0 and 1): a bitonic network's width;
//   BITONIC_ROUNDS  the compare-exchange rounds of the network over NEXT_POW2(extent) = 2^L entries,
//                   L(L+1)/2.
enum class ShapeWordRule : uint8_t { EXTENT = 0, NEXT_POW2 = 1, BITONIC_ROUNDS = 2 };

const char* shapeWordRuleName(ShapeWordRule rule);

// The word `rule` derives from `extent`. Throws on a negative extent, on a NEXT_POW2 that leaves
// INT64, and on an unknown rule; a caller adds any addend (a frame loop's T - 1) itself.
LongType derivedShapeWord(ShapeWordRule rule, LongType extent);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_RUNTIME_SHAPE_TABLE_H
