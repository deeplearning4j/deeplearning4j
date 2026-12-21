/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_CPU_SOFTMAX_NUMERICS_H
#define LIBND4J_CPU_SOFTMAX_NUMERICS_H

#include <execution/Threads.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <graph/kernelspec/RowSoftmaxTemplates.h>
#include <helpers/ConstantTadHelper.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/cpu/RowBlockFold.h>
#include <ops/op_types.h>
#include <system/Environment.h>
#include <system/openmp_pragmas.h>
#include <algorithm>
#include <cmath>
#include <type_traits>

namespace sd {
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
#endif
namespace ops {
namespace helpers {
namespace softmaxnumerics {

// One CPU row: kernelspec/RowSoftmaxTemplates.h's softmax / log_softmax in the
// framework accumulator type, cast at the final output store -- the math the
// KernelSpec SOFTMAX / LOG_SOFTMAX programs (NormContract.cpp) and the CUDA
// kernel instantiate too. Only the strided element walk is lane-local, and the
// staging: when T is AccT the softmax exponentials park in the output between
// passes, otherwise narrow storage never holds an unnormalized exponential.
// Both the row max and the exp-sum fold through the row's declared block
// (softmaxRowBlock(), ReduceBlock.h / ADR-0141), the same shared
// rowBlockFold/rowBlockTreeMerge primitive (RowBlockFold.h) rms_norm.cpp and
// layer_norm.cpp use, so native CPU agrees with native CUDA's
// blockReduceMax/blockReduceSum (device_primitives.cuh, helpers/cuda/
// activations.cu) bit-for-bit instead of a plain sequential fold.
template <typename T>
SD_INLINE void boundedRow(const T* input, LongType inputStride, T* output, LongType outputStride,
                LongType length, bool logarithmic) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const kernelspec::ScalarRowSoftmaxLane<AccT> lane{};
  const kernelspec::ReduceBlock block = kernelspec::resolveReduceBlock(kernelspec::softmaxRowBlock(), length);
  // max is its own merge: a plain max is associative/commutative, so the same
  // combine both accumulates one lane's strided elements and merges lanes in
  // the tree, exactly as native CUDA's blockReduceMax reuses one combine for
  // both.
  auto maxCombine = [&](AccT a, AccT b) { return kernelspec::rowSoftmaxMaxCombine(lane, a, b); };
  const AccT folded = rowBlockFold<AccT>(
      length, block, lane.negativeInfinity(),
      [&](LongType j) {
        const AccT value = static_cast<AccT>(input[j * inputStride]);
        return logarithmic ? value : kernelspec::rowSoftmaxMaxCandidate(lane, value);
      },
      maxCombine, maxCombine);
  const AccT maximum =
      logarithmic ? kernelspec::logSoftmaxMax(lane, folded) : kernelspec::rowSoftmaxMax(lane, folded);

  auto exponentialOf = [&](LongType j) -> AccT {
    const AccT value = static_cast<AccT>(input[j * inputStride]);
    // Exact short-circuit matching kernelspec::softmaxWeightRule (OnlineSoftmaxTemplates.h):
    // avoids calling sd_exp on masked (-inf / -1e4) keys and on value == maximum while
    // preserving NaN payloads and bit-exact IEEE-754 results for every finite/non-finite input.
    if (value == lane.negativeInfinity()) return static_cast<AccT>(0);
    const AccT shift = value - maximum;
    if (shift < static_cast<AccT>(-kernelspec::kSoftmaxExpDomain)) return static_cast<AccT>(0);
    if (value == maximum) return static_cast<AccT>(1);
    return logarithmic ? kernelspec::logSoftmaxExponential(lane, value, maximum)
                       : kernelspec::rowSoftmaxExponential(lane, value, maximum);
  };
  auto add = [](AccT a, AccT b) { return a + b; };
  AccT sum = rowBlockFold<AccT>(
      length, block, static_cast<AccT>(0),
      [&](LongType j) {
        const AccT exponential = exponentialOf(j);
        if constexpr (std::is_same<T, AccT>::value) {
          if (!logarithmic) output[j * outputStride] = exponential;
        }
        return exponential;
      },
      add, add);

  if (logarithmic) {
    const AccT logSum = kernelspec::logSoftmaxLogSum(lane, sum);
    for (LongType j = 0; j < length; ++j)
      output[j * outputStride] = static_cast<T>(
          kernelspec::logSoftmaxOutput(lane, static_cast<AccT>(input[j * inputStride]), maximum, logSum));
  } else {
    sum = kernelspec::rowSoftmaxSumFloor(lane, sum);
    if constexpr (std::is_same<T, AccT>::value) {
      if (outputStride == 1) {
        PRAGMA_OMP_SIMD
        for (LongType j = 0; j < length; ++j) {
          output[j] = output[j] / sum;
        }
        return;
      }
    }
    for (LongType j = 0; j < length; ++j) {
      AccT exponential;
      if constexpr (std::is_same<T, AccT>::value)
        exponential = output[j * outputStride];
      else
        exponential = exponentialOf(j);
      output[j * outputStride] = static_cast<T>(kernelspec::rowSoftmaxProbability(lane, exponential, sum));
    }
  }
}

// Whether a conventional vendor softmax can differ from the policy on this input row
// (kernelspec::rowSoftmaxExponentialIsBounded): a non-finite element, or a finite one whose shift
// falls below sd_exp's domain edge, where the policy's weight is 0 and a vendor exp may hold a
// subnormal. The finite max and min are folded in AccT; the min stands for every finite element
// because the shift rounds monotonically. Parity tests use it to name the rows a vendor softmax
// is compared on under tolerance; it is never an admission input.
template <typename T>
SD_INLINE bool rowHasBoundedExponential(const T* values, const LongType length, const LongType stride) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const kernelspec::ScalarRowSoftmaxLane<AccT> lane{};
  AccT finiteMax = lane.negativeInfinity();
  AccT finiteMin = lane.positiveInfinity();
  for (LongType j = 0; j < length; ++j) {
    const AccT value = static_cast<AccT>(values[j * stride]);
    if (!kernelspec::rowSoftmaxIsFinite(lane, value)) return true;
    if (value > finiteMax) finiteMax = value;
    if (value < finiteMin) finiteMin = value;
  }
  if (length == 0) return false;
  return kernelspec::rowSoftmaxExponentialIsBounded(lane, finiteMin, kernelspec::rowSoftmaxMax(lane, finiteMax));
}

// The native CPU softmax / log_softmax: boundedRow over every row along `axis`.
template <typename T>
SD_INLINE void rows(NDArray* input, NDArray* output, int axis, bool logarithmic) {
  if (input->isEmpty()) return;
  if (axis < 0) axis += input->rankOf();
  NDArray::preparePrimaryUse({output}, {input}, true);
  auto inputPack = ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), static_cast<LongType>(axis));
  auto outputPack = ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), static_cast<LongType>(axis));
  const auto* inputOffsets = inputPack->primaryOffsets();
  const auto* outputOffsets = outputPack->primaryOffsets();
  const LongType count = inputPack->numberOfTads();
  const LongType length = input->sizeAt(axis);
  const LongType inputStride = input->strideAt(axis);
  const LongType outputStride = output->strideAt(axis);
  const T* x = input->bufferAsT<T>();
  T* z = output->bufferAsT<T>();
  const LongType totalElems = count * length;
  if (count <= 1 || totalElems <= 2048) {
    for (LongType i = 0; i < count; ++i)
      boundedRow(x + inputOffsets[i], inputStride, z + outputOffsets[i], outputStride, length, logarithmic);
  } else {
    auto runRange = [&](LongType start, LongType stop) {
      for (LongType i = start; i < stop; ++i)
        boundedRow(x + inputOffsets[i], inputStride, z + outputOffsets[i], outputStride, length, logarithmic);
    };
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
    struct SoftmaxSpinCtx {
      decltype(&runRange) fn;
      LongType count;
      int workers;
    };
    auto spinFn = +[](int taskId, void* raw) {
      const auto* c = static_cast<const SoftmaxSpinCtx*>(raw);
      const LongType base = c->count / c->workers;
      const LongType rem = c->count % c->workers;
      const LongType st = taskId * base + (taskId < rem ? taskId : rem);
      const LongType en = st + base + (taskId < rem ? 1 : 0);
      if (st < en) (*c->fn)(st, en);
    };
    const LongType envMax =
        std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
    const LongType physMax = std::min<LongType>(16, envMax);
    const LongType cap = (totalElems <= 65536) ? std::min<LongType>(8, physMax) : physMax;
    const int workers = static_cast<int>(std::min<LongType>({count, cap, std::max<LongType>(2, totalElems / 2048)}));
    bool ranSpin = false;
    if (workers > 1) {
      SoftmaxSpinCtx ctx{&runRange, count, workers};
      ranSpin = (totalElems <= 65536) ? sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)
                                      : sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx);
    }
    if (!ranSpin) {
      auto body = PRAGMA_THREADS_FOR { runRange(start, stop); };
      samediff::Threads::parallel_tad(body, 0, count, 1, std::min<LongType>(count, physMax));
    }
#else
    auto body = PRAGMA_THREADS_FOR { runRange(start, stop); };
    samediff::Threads::parallel_tad(body, 0, count);
#endif
  }
  NDArray::registerPrimaryUse({output}, {input});
}

}  // namespace softmaxnumerics
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
