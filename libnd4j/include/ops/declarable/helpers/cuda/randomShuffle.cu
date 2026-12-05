/* SPDX-License-Identifier: Apache-2.0 */
#include <array/NDArrayFactory.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <graph/kernelspec/PermutationTemplates.h>
#include <helpers/DebugHelper.h>
#include <ops/declarable/helpers/gather.h>
#include <ops/declarable/helpers/transforms.h>

#if NOT_EXCLUDED(OP_random_shuffle)
namespace sd {
namespace ops {
namespace helpers {

static SD_KERNEL void permutationIota(LongType* indices, LongType length) {
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < length; i += static_cast<LongType>(gridDim.x) * blockDim.x) indices[i] = i;
}

static SD_KERNEL void permutationPass(graph::RandomGenerator* rng, LongType* indices,
                                      kernelspec::PermutationPlan plan, int level) {
  kernelspec::NativePermutationLane lane{*rng, indices};
  for (LongType unit = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
       unit < plan.units(level); unit += static_cast<LongType>(gridDim.x) * blockDim.x)
    kernelspec::emitPermutationUnit(lane, plan, lane.constant(level), unit);
}

void randomShuffle(LaunchContext* context, NDArray& input, NDArray& output,
                   graph::RandomGenerator& rng, const bool isInplace) {
  const LongType rows = input.rankOf() == 0 ? 1 : input.sizeAt(0);
  if (input.isEmpty() || rows < 2) {
    if (!isInplace) output.assign(&input);
    return;
  }
  const kernelspec::PermutationPlan plan(rows);
  const auto dims = getLaunchDims("randomShufflePermutation");
  // getLaunchDims checks configured dimensions; this program uses no shared memory.
  if (dims.x == 0 || dims.y == 0 || dims.y > SD_MAX_NUM_THREADS || dims.z != 0)
    THROW_EXCEPTION("random_shuffle: invalid permutation launch dimensions");
  std::vector<LongType> indexShape{rows};
  NDArray indices('c', indexShape, INT64, context);
  NDArray* snapshot = input.dataBuffer() == output.dataBuffer() ? input.dup('c') : nullptr;
  const auto stream = context->getCudaStream();
  graph::RandomStateLease lease;
  bool acquired = false;
  try {
    NDArray::prepareSpecialUse({&indices}, {});
    permutationIota<<<dims.x, dims.y, 0, *stream>>>(static_cast<LongType*>(indices.specialBuffer()), rows);
    lease = graph::randomStateAcquire(&rng, *stream);
    acquired = true;
    for (int level = 0; level <= plan.power; ++level) {
      permutationPass<<<dims.x, dims.y, 0, *stream>>>(lease.device, static_cast<LongType*>(indices.specialBuffer()), plan, level);
    }
    NDArray::registerSpecialUse({&indices}, {});
    // Shared gather consumes device indices, handles every SD_COMMON_TYPES
    // storage type and each operand's strides, and never reads draws on host.
    gather(context, snapshot ? snapshot : &input, &indices, &output, std::vector<LongType>{0});
    DebugHelper::checkErrorCode(stream, "random_shuffle permutation/gather failed");
    graph::randomStateAdvance(&rng, lease, *stream, static_cast<uint64_t>(plan.steps()), 1);
    acquired = false;
  } catch (...) {
    // repeats=0 releases a scratch lease without even rewindH(0), which is
    // NOT an identity. Rejected calls must leave the generator untouched.
    if (acquired) graph::randomStateAdvance(&rng, lease, *stream, 0, 0);
    delete snapshot;
    throw;
  }
  delete snapshot;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
