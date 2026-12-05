/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_TENSORIZED_PERMUTATION_REGION_H
#define LIBND4J_KERNELSPEC_TENSORIZED_PERMUTATION_REGION_H

#include <graph/kernelspec/TensorizedCarriedRegion.h>

#include <utility>
#include <vector>

// The row permutation of the random-generation PERMUTATION program (RandomStageHooks.h) as a whole-space lane
// carries it: one [rows] INT64 tensor, threaded through the program's loops as a loop-carried Value. A whole-space
// lane holds no scratch it could write at a calculated address, so the program's swap is functional: the two slots a
// swap exchanges are read with gather, and the permutation is rebuilt with scatterUnique at those two slots.
//
// The units of one level run together, as the tensors of one [units] domain: unit u names its own slot and its own
// partner, and the slot ranges of two units are disjoint, so the slots one scatter names are pairwise distinct and in
// range, which is the precondition TensorizedCarriedRegion::scatterUnique puts on its caller. The program, not this
// region, owns every equation, every loop bound and the draws; this region owns the typed access to the
// permutation and to the generator-state operand through the provider's own primitives.
//
// The loops of a level are cut into slices of at most the provider's trace extent (TensorizedTraceRounds): the
// permutation and the merge state a slice leaves cross to the next slice as the tensors `realize` returns.

namespace sd {
namespace kernelspec {

template <typename Lane>
class TensorizedPermutationRegion {
 public:
  using Value = typename Lane::Value;

  TensorizedPermutationRegion(Lane& lane, LongType rows) : indexed_(lane), shape_{rows} {}

  // permutation[at[u]] for every unit u of `domain`.
  Value gather(const Value& permutation, const Value& at, const std::vector<LongType>& domain) const {
    return indexed_.gather(permutation, shape_, DataType::INT64, {at}, domain);
  }

  // `permutation` with permutation[at[u]] = values[u] for every unit u of `domain`. The slots `at` names are in
  // range and pairwise distinct: the units of a level own disjoint slot ranges, and a unit that does not run names
  // its own first slot and writes back what it read there.
  Value scatter(const Value& permutation, const Value& at, const Value& values,
                const std::vector<LongType>& domain) const {
    return indexed_.scatterUnique(permutation, shape_, DataType::INT64, {at}, domain, values);
  }

  // Element `at` of the rank-1 operand `operand` (of `shape` and `type`) as a rank-0 tensor.
  Value element(const Value& operand, const std::vector<LongType>& shape, DataType type, LongType at) const {
    return indexed_.gather(operand, shape, type, {indexed_.indexConstant({}, at)}, {});
  }

  // The tensors that cross from one slice to the next (the permutation and the merge state), realized by the
  // provider (TensorizedCarriedRegion::realize); returned in the order given.
  std::vector<Value> realize(std::vector<Value> crossing) const { return indexed_.realize(std::move(crossing)); }

 private:
  TensorizedCarriedRegion<Lane> indexed_;
  std::vector<LongType> shape_;  // the permutation's: [rows]
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_TENSORIZED_PERMUTATION_REGION_H
