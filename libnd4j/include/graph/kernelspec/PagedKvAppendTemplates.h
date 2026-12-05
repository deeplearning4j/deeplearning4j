/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_PAGEDKVAPPENDTEMPLATES_H
#define LIBND4J_KERNELSPEC_PAGEDKVAPPENDTEMPLATES_H

#include <graph/kernelspec/PagedKvAppendContract.h>
#include <graph/kernelspec/RowDispatch.h>

namespace sd {
namespace kernelspec {
namespace paged_kv_append_templates {

// The program's stages, named by what each runs. PagedKvAppendStageHooks.h's
// familyStages fixes their launch order (the carry, then the key scatter, then
// the value scatter), and a lane runs them in that order, each complete before
// the next starts.
//   kKeyPart    scatters the new keys over output 0.
//   kValuePart  scatters the new values over the value-pool input.
//   kCarryPart  copies the key pool into output 0, element for element. The
//               plan allocates output 0 as a new dense array (a framework-
//               allocated output is never a view of input 0) and the op is
//               OP_TRAIT_FULLY_WRITING, so nothing else fills it; native does
//               this with `output->assign(keyBlockPool)`.
inline constexpr int kKeyPart = 0;
inline constexpr int kValuePart = 1;
inline constexpr int kCarryPart = 2;

// One shared source-element program for every lane: decode the C-order entry
// index, read the live context/page metadata, and issue the native two-sink
// update. An entry native skips (negative position, page-table miss, physical
// block outside the pool) is addressed at block coordinate numBlocks, one past
// the last block: coordinatesInside (RowDispatchTemplates.h) bounds each
// coordinate from above only, as contract (g) (RowDispatch.h) keeps every
// coordinate nonnegative, so numBlocks is the out-of-range value every
// streamed lane's store guard rejects. Both pools share numBlocks.
template <typename Lane>
void emitEntry(DispatchIO<Lane>& io, const PagedKvAppendProgram& program, typename Lane::Index row,
               kernel_templates::Emitter<Lane>& emitter, int part) {
  using Index = typename Lane::Index;
  using Value = typename Lane::Value;

  if (part != kKeyPart && part != kValuePart)
    THROW_EXCEPTION("paged_kv_append: a scatter stage names neither the key nor the value part");
  if (program.elements == 0 || program.numBlocks == 0 || program.maxBlocksPerSequence == 0 ||
      program.newSteps == 0 || program.heads == 0 || program.headDim == 0) return;

  const Index zero = io.constant(0);
  const Index heads = io.constant(program.heads);
  const Index headDim = io.constant(program.headDim);
  const Index newSteps = io.constant(program.newSteps);
  const Index blockSize = io.constant(program.blockSize);

  const Index dim = io.remainder(row, headDim);
  const Index head = io.remainder(io.divide(row, headDim), heads);
  const Index token = io.remainder(io.divide(row, io.multiply(heads, headDim)), newSteps);
  const Index batch = io.divide(row, io.multiply(newSteps, io.multiply(heads, headDim)));

  const Value contextValue = io.read(5, {batch});
  const Index start = LaneIndexBridge<Lane>::index(io.lane, contextValue);
  const Index position = io.add(start, token);
  // Integer-valued positions are nonnegative iff -1 < position.
  const Index nonnegative = io.less(io.constant(-1), position);
  const Index logicalBlock = io.divide(position, blockSize);
  const Index inPageTable = io.less(logicalBlock, io.constant(program.maxBlocksPerSequence));
  const Index hasPageEntry = io.multiply(nonnegative, inPageTable);
  const Index safeLogicalBlock = io.select(hasPageEntry, logicalBlock, zero);
  const Value physicalValue = io.read(4, {batch, safeLogicalBlock});
  const Index physicalBlock = LaneIndexBridge<Lane>::index(io.lane, physicalValue);
  const Index physicalNonnegative = io.less(io.constant(-1), physicalBlock);
  const Index physicalInPool = io.less(physicalBlock, io.constant(program.numBlocks));
  const Index valid = io.multiply(hasPageEntry, io.multiply(physicalNonnegative, physicalInPool));

  const Index targetBlock = io.select(valid, physicalBlock, io.constant(program.numBlocks));
  const Index offset = io.remainder(position, blockSize);
  const std::vector<Index> target{targetBlock, offset, head, dim};
  const std::vector<Index> source{batch, token, head, dim};
  const bool key = part == kKeyPart;
  const int input = key ? 2 : 3;
  const DataType sourceType = key ? program.newKeysType : program.newValuesType;
  const DataType targetType = key ? program.keyPoolType : program.valuePoolType;
  Value value = io.read(input, source);
  if (sourceType != targetType) value = emitter.narrow(value, targetType, sourceType);
  // The two scatter stages have independently bound target storage. The key
  // stage overwrites the appended entries of output 0 (the carry stage wrote
  // every other element); the value stage is the marked value-pool input write.
  if (key) io.write(0, target, value);
  else io.writeInput(1, target, value);
}

template <typename Lane>
void emit(const PagedKvAppendProgram& program, DispatchIO<Lane>& io,
          kernel_templates::Emitter<Lane>& emitter, int part) {
  if constexpr (LaneWholeSpace<Lane>::value) {
    THROW_EXCEPTION("paged_kv_append requires per-element indexed stores");
  } else {
    emitEntry(io, program, io.row(), emitter, part);
  }
}

// Output 0 starts as the key pool, element for element: one invocation per pool
// element, reading input 0 and storing output 0, each through its own strides
// at the pool's own storage type (output 0 keeps the key pool's type), so the
// copy is bit-exact. It runs before either scatter (familyStages' launch order):
// an appended entry then overwrites the copied element, and every other element
// keeps the key pool's value, as native's `output->assign(keyBlockPool)` leaves
// it.
template <typename Lane>
void emitCarry(const PagedKvAppendProgram& program, DispatchIO<Lane>& io) {
  if constexpr (LaneWholeSpace<Lane>::value) {
    THROW_EXCEPTION("paged_kv_append requires per-element indexed stores");
  } else {
    const std::vector<LongType> pool{program.numBlocks, program.blockSize, program.heads, program.headDim};
    const auto coordinates = row_dispatch::coordinatesOf(pool, io.row(), 'c', io);
    io.write(0, coordinates, io.read(0, coordinates));
  }
}

}  // namespace paged_kv_append_templates
}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_PAGEDKVAPPENDTEMPLATES_H
