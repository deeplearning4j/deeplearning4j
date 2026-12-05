/* SPDX-License-Identifier: Apache-2.0 */
#include <array/NDArrayFactory.h>
#include <execution/Threads.h>
#include <graph/kernelspec/PermutationTemplates.h>
#include <ops/declarable/helpers/gather.h>
#include <ops/declarable/helpers/transforms.h>

#if NOT_EXCLUDED(OP_random_shuffle)
namespace sd {
namespace ops {
namespace helpers {

void randomShuffle(LaunchContext* context, NDArray& input, NDArray& output,
                   graph::RandomGenerator& rng, const bool isInplace) {
  const LongType rows = input.rankOf() == 0 ? 1 : input.sizeAt(0);
  if (input.isEmpty() || rows < 2) {
    if (!isInplace) output.assign(&input);
    return;
  }
  const kernelspec::PermutationPlan plan(rows);
  std::vector<LongType> indexShape{rows};
  NDArray indices('c', indexShape, INT64, context);
  auto* permutation = indices.bufferAsT<LongType>();
  // Allocate the alias snapshot before drawing. All dtypes share one index
  // program; gather owns typed, view-safe row movement (including F order).
  NDArray* snapshot = input.dataBuffer() == output.dataBuffer() ? input.dup('c') : nullptr;
  try {
    auto initialize = PRAGMA_THREADS_FOR {
      for (LongType i = start; i < stop; i += increment) permutation[i] = i;
    };
    samediff::Threads::parallel_for(initialize, 0, rows);
    kernelspec::NativePermutationLane lane{rng, permutation};
    for (int level = 0; level <= plan.power; ++level) {
      auto pass = PRAGMA_THREADS_FOR {
        for (LongType unit = start; unit < stop; unit += increment)
          kernelspec::emitPermutationUnit(lane, plan, lane.constant(level), unit);
      };
      samediff::Threads::parallel_for(pass, 0, plan.units(level));
    }
    indices.tickWriteHost();
    gather(context, snapshot ? snapshot : &input, &indices, &output, std::vector<LongType>{0});
    rng.rewindH(plan.steps());
  } catch (...) {
    delete snapshot;
    throw;
  }
  delete snapshot;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
