/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_CPU_SOFTMAX_NUMERICS_H
#define LIBND4J_CPU_SOFTMAX_NUMERICS_H

#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>
#include <math/templatemath.h>
#include <ops/op_types.h>
#include <cmath>
#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {
namespace softmaxnumerics {

template <typename AccT>
SD_INLINE AccT rowExponential(AccT value, const AccT maximum, const bool logarithmic) {
  const AccT lower = static_cast<AccT>(-88);
  const AccT upper = static_cast<AccT>(88);
  if (!logarithmic && !std::isfinite(value))
    value = ((value > 0 || std::isnan(value)) ? upper : lower) + maximum;
  AccT delta = value - maximum;
  if (!logarithmic) delta = math::sd_max(lower, math::sd_min(upper, delta));
  return math::sd_exp<AccT, AccT>(delta);
}

// One CPU row contract. Narrow storage never holds an unnormalized exponential:
// normalize in the framework accumulator type, then cast at the final output store.
template <typename T>
SD_INLINE void boundedRow(const T* input, LongType inputStride, T* output, LongType outputStride,
                LongType length, bool logarithmic) {
  using AccT = typename simdOps::AggregateType<T>::type;
  AccT maximum = -DataTypeUtils::max<AccT>();
  for (LongType j = 0; j < length; ++j) {
    const AccT value = static_cast<AccT>(input[j * inputStride]);
    if (logarithmic || std::isfinite(value)) maximum = math::sd_max(maximum, value);
  }
  if (!logarithmic && maximum == -DataTypeUtils::max<AccT>()) maximum = static_cast<AccT>(0);

  AccT sum = static_cast<AccT>(0);
  for (LongType j = 0; j < length; ++j) {
    const AccT exponential = rowExponential(static_cast<AccT>(input[j * inputStride]), maximum, logarithmic);
    sum += exponential;
    if constexpr (std::is_same<T, AccT>::value) {
      if (!logarithmic) output[j * outputStride] = exponential;
    }
  }

  if (logarithmic) {
    const AccT logSum = math::sd_log<AccT, AccT>(sum);
    for (LongType j = 0; j < length; ++j)
      output[j * outputStride] = static_cast<T>((static_cast<AccT>(input[j * inputStride]) - maximum) - logSum);
  } else {
    sum = math::sd_max(sum, static_cast<AccT>(1.e-6f));
    for (LongType j = 0; j < length; ++j) {
      AccT exponential;
      if constexpr (std::is_same<T, AccT>::value)
        exponential = output[j * outputStride];
      else
        exponential = rowExponential(static_cast<AccT>(input[j * inputStride]), maximum, false);
      output[j * outputStride] = static_cast<T>(exponential / sum);
    }
  }
}

template <typename T>
SD_INLINE bool rowHasNonFinite(const T* values, const LongType length, const LongType stride) {
  using AccT = typename simdOps::AggregateType<T>::type;
  int nonFinite = 0; // Predicate reduction, independent of tensor storage/computation dtype.
  if (stride == 1) {
    PRAGMA_OMP_SIMD_ARGS(reduction(| : nonFinite))
    for (LongType j = 0; j < length; ++j)
      nonFinite |= !std::isfinite(static_cast<AccT>(values[j]));
  } else {
    for (LongType j = 0; j < length; ++j)
      nonFinite |= !std::isfinite(static_cast<AccT>(values[j * stride]));
  }
  return nonFinite != 0;
}

// Complete the bounded-exp numerical policy that the vendor's conventional softmax does not
// implement. Finite vendor rows are retained; a row with exceptional results is completed by
// the same scalar body used by native CPU execution. No engine redispatch or input rejection.
template <typename T>
SD_INLINE void rows(NDArray* input, NDArray* output, int axis, bool logarithmic, bool exceptionalOnly) {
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
  auto body = PRAGMA_THREADS_FOR {
    for (LongType i = start; i < stop; i += increment) {
      const T* rowInput = x + inputOffsets[i];
      T* rowOutput = z + outputOffsets[i];
      const bool complete = !exceptionalOnly || rowHasNonFinite(rowOutput, length, outputStride);
      if (complete) boundedRow(rowInput, inputStride, rowOutput, outputStride, length, logarithmic);
    }
  };
  samediff::Threads::parallel_tad(body, 0, count);
  NDArray::registerPrimaryUse({output}, {input});
}

// Vendor output may alias its input. Retain readable logits until numerical completion, without
// forbidding inplace calls. Non-aliased normal calls allocate no staging tensor.
template <typename F>
SD_INLINE void withReadableInput(NDArray* input, NDArray* output, F body) {
  NDArray* snapshot = input->dataBuffer() == output->dataBuffer() ? input->dup(input->ordering()) : nullptr;
  try {
    body(snapshot == nullptr ? input : snapshot);
  } catch (...) {
    delete snapshot;
    throw;
  }
  delete snapshot;
}

}  // namespace softmaxnumerics
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
