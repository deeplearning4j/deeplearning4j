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

//
// The float that a double or a wide integer narrows through on its way to the framework's 16- and 8-bit float
// types (float16, bfloat16, float8), which convert from float only.
//
// Rounding such a value to the nearest float first can land it exactly on a midpoint of the narrow type, which then
// rounds to even, the wrong way: the double 1 + 2^-11 + 2^-40 is above float16's midpoint 1 + 2^-11 and rounds up to
// 1 + 2^-10, but its nearest float is the midpoint itself and that rounds down to 1. Rounded to odd instead (truncated
// toward zero, the lowest significand bit set when the truncation was inexact), the float keeps which side of every
// narrow midpoint the value lies on, so rounding it to nearest into any type of at most 22 significant bits is the
// value's own rounding (Boldo and Melquiond, "Emulation of FMA and correctly rounded sums: proved algorithms using
// rounding to odd", 2008). A finite value beyond float's range becomes +-FLT_MAX, so it stays finite: an E4M3
// conversion saturates it instead of turning an infinity into NaN.
//

#ifndef LIBND4J_ROUND_TO_ODD_H
#define LIBND4J_ROUND_TO_ODD_H

#include <system/common.h>

#include <cstdint>
#include <type_traits>

namespace sd {

SD_INLINE SD_HOST_DEVICE float floatRoundedToOdd(double value) {
  const float nearest = static_cast<float>(value);
  if (static_cast<double>(nearest) == value || value != value) return nearest;
  union {
    float f;
    uint32_t i;
  } bits;
  bits.f = nearest;
  // rounding to nearest went past the value, away from zero: one step back toward zero is the truncation
  // (the encoding is sign-magnitude, so decrementing it shrinks the magnitude; an infinity becomes FLT_MAX)
  if (value > 0 ? nearest > value : nearest < value) bits.i -= 1;
  bits.i |= 1u;
  return bits.f;
}

// Below 2^53 the integer is exact as a double. Above it, the 11 bits a double would round away fold into a sticky
// low bit first: that double is the integer rounded to odd at 43 or more bits, and rounding to odd at 43 bits and then
// at 24 is rounding to odd at 24.
SD_INLINE SD_HOST_DEVICE float floatRoundedToOdd(unsigned long long value) {
  if (value < (1ull << 53)) return floatRoundedToOdd(static_cast<double>(value));
  const unsigned long long kept = (value >> 11) | ((value & 0x7FFull) != 0 ? 1ull : 0ull);
  return floatRoundedToOdd(static_cast<double>(kept) * 2048.0);
}

SD_INLINE SD_HOST_DEVICE float floatRoundedToOdd(long long value) {
  // the magnitude in unsigned arithmetic: the magnitude of LLONG_MIN does not fit a long long
  const unsigned long long magnitude =
      value < 0 ? 0ull - static_cast<unsigned long long>(value) : static_cast<unsigned long long>(value);
  const float rounded = floatRoundedToOdd(magnitude);
  return value < 0 ? -rounded : rounded;
}

// The float any value narrows through: doubles and integers of 32 bits or more round to odd; every other type
// (float, the narrow integers, the framework's own float types) is a float or exact in one.
template <typename S>
SD_INLINE SD_HOST_DEVICE float floatForNarrowing(const S& value) {
  if constexpr (std::is_same<S, double>::value) {
    return floatRoundedToOdd(value);
  } else if constexpr (std::is_integral<S>::value && sizeof(S) >= 4) {
    if constexpr (std::is_signed<S>::value)
      return floatRoundedToOdd(static_cast<long long>(value));
    else
      return floatRoundedToOdd(static_cast<unsigned long long>(value));
  } else {
    return static_cast<float>(value);
  }
}

}  // namespace sd

#endif  // LIBND4J_ROUND_TO_ODD_H
