/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_LAYOUT_STAGE_TEMPLATES_H
#define LIBND4J_KERNELSPEC_LAYOUT_STAGE_TEMPLATES_H
#include <graph/kernelspec/LayoutIndexTemplates.h>
#include <functional>

namespace sd { namespace kernelspec {

// One output position of any LOGICAL layout program. IO supplies only index
// primitives, storage-bit READ/STORE, literal encoding, and structured control
// flow. In particular, a conditional source is never speculatively loaded:
// PAD borders and CONCAT's other inputs may have out-of-range coordinates.
template <typename IO, typename Index>
void emitLayoutPosition(const LayoutContract& contract, size_t output,
                        const std::vector<LongType>& outputShape, Index linear, IO& io) {
  const auto coords = layoutDecomposeLinear(outputShape, linear, false, io);
  const auto reads = layoutSourceReads(contract, output, coords, io, [&](int input, LongType element) {
    return io.readIndex(input, layoutDecomposeLinear(contract.inputShapes.at(input),
                                                     io.constant(element), false, io));
  });
  const auto fill = layoutFill(contract);
  using Value = decltype(io.read(size_t{0}, coords));
  std::function<Value(size_t)> pick = [&](size_t k) -> Value {
    if (k == reads.size()) {
      if (fill.kind == LayoutFill::Kind::OPERAND) {
        const auto origin = layoutDecomposeLinear(contract.inputShapes.at(fill.input), io.constant(0), false, io);
        return io.read(fill.input, origin);
      }
      if (fill.kind != LayoutFill::Kind::CONSTANT)
        THROW_EXCEPTION("layout position has neither an owning source nor a fill");
      return io.literal(output, fill);
    }
    const auto& read = reads[k];
    auto load = [&]() { return io.read(read.input, read.coordinates); };
    // Without a fill the source ranges partition this output. The final
    // range is the default, so no uninitialized/zero substitute is emitted.
    if (read.unconditional || (k + 1 == reads.size() && fill.kind == LayoutFill::Kind::NONE)) return load();
    return io.choose(read.owns, load, [&]() { return pick(k + 1); });
  };
  io.write(output, coords, pick(0));
}

} }
#endif
