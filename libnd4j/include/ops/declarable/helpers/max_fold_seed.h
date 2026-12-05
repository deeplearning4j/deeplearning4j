/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Eclipse Deeplearning4j
//
// Shared seed value for a running-max fold over T-typed data (max pooling,
// max-pooling backprop argmax search, dilation2d, and any other kernel that
// initializes an accumulator to "lower than every possible element" before
// scanning a window with `if (val > acc) acc = val;`). One definition,
// included by both the CPU and CUDA translation units of every such kernel,
// so the seed can never drift between dtypes or between backends.
//

#ifndef LIBND4J_HELPERS_MAX_FOLD_SEED_H
#define LIBND4J_HELPERS_MAX_FOLD_SEED_H

#include <array/DataTypeUtils.h>
#include <math/templatemath.h>
#include <system/op_boilerplate.h>

#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {

/**
 * The seed value for a running MAX fold over T-typed data: a value no real element of T
 * can exceed, i.e. the dtype's own lowest representable value.
 *
 * For an integral T (every signed and unsigned integer type, and BOOL), that is DataTypeUtils::min<T>(), which
 * for every integer specialization is the numeric lowest value of the type (0 for the unsigned
 * types, the negative extreme for the signed ones) -- NOT -DataTypeUtils::max<T>(). The former
 * seed wrapped: UINT8/16/32/64 wrapped to 1 (a window of zeros pooled to 1 instead of 0), INT8
 * gave -127 (a window holding -128 pooled to -127), INT16 -32767, INT32 -2147483647, INT64
 * -(2^63-1).
 *
 * For a floating-point T (FLOAT16, BFLOAT16, FLOAT32, DOUBLE), that is -DataTypeUtils::max<T>():
 * DataTypeUtils::max<T>() is the type's largest finite value, so its negation is the smallest
 * finite value. DataTypeUtils::min<T>() must NOT be used for floats here -- for every float
 * specialization it returns the smallest POSITIVE normal value, not the lowest value.
 *
 * float16/bfloat16 are class types, so std::is_integral is false for them and they correctly
 * take the floating-point branch below.
 */
template <typename T>
SD_INLINE SD_HOST_DEVICE T maxFoldSeed() {
  if constexpr (std::is_integral<T>::value) {
    return sd::DataTypeUtils::min<T>();
  } else {
    return -sd::DataTypeUtils::max<T>();
  }
}

// Pooling ADR 0181 rules 1 and 5. The NaN/tie rule is ADR 0182's sd::math::sd_nanFirstMaxReplaces
// (templatemath.h), never restated here.
//
// In-range taps of one clamped window dimension: the clamp leaves start/end on the dilation grid, so
// `for (k = start; k < end; k += dil)` visits exactly this many taps; 0 when the window lies in the padding.
// The ONE count every pooling site divides by and tests emptiness with (rule 1).
SD_INLINE SD_HOST_DEVICE sd::LongType poolWindowTaps(sd::LongType start, sd::LongType end, sd::LongType dil) {
  return end > start ? (end - start + dil - 1) / dil : 0;
}

// The pooling max fold: one thread, ascending taps, so no merge is needed. The first tap offered seeds the
// fold (never a sentinel, so a window of only -inf pools to -inf); afterwards the first NaN wins and keeps its
// exact bits, otherwise a strictly greater tap replaces the current one (first index on ties, which also
// settles -0 / +0 by position). `index` is the caller's tap identifier (the winner's position).
// `empty()`: no tap was offered (an all-padding window, rule 1): the forward writes +0 and the backward
// contributes no gradient. Integers and bool have no NaN, so only the seed and the tie rule apply.
template <typename T>
struct WindowMaxFold {
  T value{};
  sd::LongType index = -1;
  SD_INLINE SD_HOST_DEVICE void offer(T v, sd::LongType i) {
    if (index < 0 || sd::math::sd_nanFirstMaxReplaces<T>(value, v)) {
      value = v;
      index = i;
    }
  }
  SD_INLINE SD_HOST_DEVICE bool empty() const { return index < 0; }
};

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_MAX_FOLD_SEED_H
