/* SPDX-License-Identifier: Apache-2.0 */
#include <array/NDArrayFactory.h>
#include <execution/Threads.h>
#include <graph/kernelspec/PermutationTemplates.h>
#include <ops/declarable/helpers/gather.h>
#include <ops/declarable/helpers/transforms.h>
#include <system/Environment.h>

#include <algorithm>

#if NOT_EXCLUDED(OP_random_shuffle)
namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail

namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void shuffleRunSpinOrParallel_(LongType totalItems, Fn&& runRange) {
  if (totalItems <= 0) return;
  const int maxMaster = std::max(1, static_cast<int>(sd::Environment::getInstance().maxMasterThreads()));
  if (totalItems < 4096 || maxMaster <= 1) {
    runRange(0, totalItems);
    return;
  }
  const bool useWide = (totalItems >= 32768);
  const int poolMax = useWide ? sd::detail::cpuWideSpinPoolMaxThreads() : 8;
  const int nW = static_cast<int>(std::min<LongType>(
      (totalItems + 1023) / 1024,
      std::min<LongType>(maxMaster, std::min<int>(useWide ? 16 : 8, std::max(1, poolMax)))));
  if (nW >= 2) {
    using FnT = typename std::remove_reference<Fn>::type;
    struct SpinCtx {
      FnT* fn;
      LongType total;
      int workers;
    } ctx{&runRange, totalItems, nW};
    auto spinFn = +[](int tid, void* raw) {
      auto* c = static_cast<SpinCtx*>(raw);
      const LongType s0 = (static_cast<LongType>(tid) * c->total) / c->workers;
      const LongType s1 = (static_cast<LongType>(tid + 1) * c->total) / c->workers;
      if (s0 < s1) (*c->fn)(s0, s1);
    };
    const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                             : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
    if (ran) return;
  }
  auto func = PRAGMA_THREADS_FOR { runRange(static_cast<LongType>(start), static_cast<LongType>(stop)); };
  samediff::Threads::parallel_for(func, 0, totalItems);
}
}  // namespace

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
    shuffleRunSpinOrParallel_(rows, [&](LongType start, LongType stop) {
      for (LongType i = start; i < stop; ++i) permutation[i] = i;
    });
    kernelspec::NativePermutationLane lane{rng, permutation};
    for (int level = 0; level <= plan.power; ++level) {
      const LongType units = plan.units(level);
      shuffleRunSpinOrParallel_(units, [&](LongType start, LongType stop) {
        for (LongType unit = start; unit < stop; ++unit)
          kernelspec::emitPermutationUnit(lane, plan, lane.constant(level), unit);
      });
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
