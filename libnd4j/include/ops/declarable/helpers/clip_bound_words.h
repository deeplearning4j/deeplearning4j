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
// clip_by_value's four words in the element type T (ADR-0194 BOUND_WORDS).
//
// clip_by_value returns x > c_hi ? v_hi : x < c_lo ? v_lo : x, compared in T,
// high bound first. The values v are what the op returns; the compares c are
// the T values that make the T compare exact against the op's real bounds:
//
//   float T    v = static_cast<T>(b), c_hi = floor_T(b_hi), c_lo = ceil_T(b_lo)
//              (DOUBLE: c = b). x > b <=> x > floor_T(b) and x < b <=>
//              x < ceil_T(b) for every x in T, so the T compare is the exact
//              compare of x against the double bound.
//   integer T  c_hi = sat(floor(b_hi)), c_lo = sat(ceil(b_lo)),
//              v = sat(trunc(b)): an exact integer compare (never through
//              double, which narrows a 64-bit element past 2^53) and a
//              saturated value (never static_cast UB). Where a saturated c
//              misclassifies the extreme element, that element equals the
//              saturated v, so the result is the same.
//   bool T     the integer rule over {0, 1} (no SD_COMMON_TYPES bool clip is
//              reachable: z is never BOOL, ValueInputDtypeGuard converts x).
//
// The native helpers (helpers/cpu/clip.cpp, helpers/cuda/clip.cu) and every
// compiled lane (kernelspec::scalarBoundWordBits -> the dispatch's BOUND_WORDS
// runtime operands) read these words; nothing else defines them.
//
#ifndef LIBND4J_HELPERS_CLIP_BOUND_WORDS_H
#define LIBND4J_HELPERS_CLIP_BOUND_WORDS_H

#include <array/DataTypeUtils.h>
#include <system/common.h>
#include <types/bfloat16.h>
#include <types/float16.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {

template <typename T>
struct ClipBoundWords {
  T valueLow;
  T valueHigh;
  T compareLow;
  T compareHigh;
};

namespace clip_bound_words {

// Bit pattern of the adjacent representable value, strictly toward +infinity
// (up) or -infinity, in a 16-bit format laid out as HALF and BFLOAT16 both are
// (sign at 0x8000, magnitude in the low 15 bits): the bit-level analog of
// std::nextafter, which neither type overloads. Called only after a strict
// double compare against the original value held, never for NaN.
inline uint16_t next16Bits(uint16_t bits, bool up) {
  const bool negative = (bits & 0x8000u) != 0;
  const uint16_t magnitude = bits & 0x7FFFu;
  if (up) {
    if (!negative) return static_cast<uint16_t>(bits + 1);
    if (magnitude == 0) return static_cast<uint16_t>(0x0001u);
    return static_cast<uint16_t>(bits - 1);
  }
  if (negative) return static_cast<uint16_t>(bits + 1);
  if (magnitude == 0) return static_cast<uint16_t>(0x8001u);
  return static_cast<uint16_t>(bits - 1);
}

template <typename T>
struct IsFloatElement
    : std::integral_constant<bool, std::is_floating_point<T>::value || std::is_same<T, float16>::value ||
                                       std::is_same<T, bfloat16>::value> {};

inline double asDouble(float16 v) { return static_cast<double>(static_cast<float>(v)); }
inline double asDouble(bfloat16 v) { return static_cast<double>(static_cast<float>(v)); }
inline double asDouble(float v) { return static_cast<double>(v); }
inline double asDouble(double v) { return v; }

inline float16 step(float16 v, bool up) { return float16::fromBits(next16Bits(v.data.getX(), up)); }
inline bfloat16 step(bfloat16 v, bool up) { return bfloat16::fromBits(next16Bits(v._data, up)); }
inline float step(float v, bool up) {
  return std::nextafter(v, up ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity());
}
inline double step(double v, bool up) {
  return std::nextafter(v, up ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity());
}

// The greatest T value <= value (floor) or least >= value (ceil): the nearest
// T value, stepped once if it overshot. NaN stays NaN (no compare holds);
// +-infinity steps to the adjacent finite value exactly when `value` itself is
// finite (floor of 1e10 in HALF is 65504, its ceil +inf).
template <typename T>
T floorToFloat(double value) {
  T nearest = static_cast<T>(value);
  if (asDouble(nearest) > value) nearest = step(nearest, false);
  return nearest;
}
template <typename T>
T ceilToFloat(double value) {
  T nearest = static_cast<T>(value);
  if (asDouble(nearest) < value) nearest = step(nearest, true);
  return nearest;
}

// An integral-valued double (or +-infinity) saturated into the integer type I.
// (double)max + 1 is the exclusive upper limit for every width: exact below 64
// bits, and 2^63 / 2^64 (the rounded (double)max) at 64 bits.
template <typename I>
I saturateIntegral(double integral) {
  const double lowest = static_cast<double>(std::numeric_limits<I>::min());
  const double past = static_cast<double>(std::numeric_limits<I>::max()) + 1.0;
  if (std::isnan(integral)) return static_cast<I>(0);
  if (integral <= lowest) return std::numeric_limits<I>::min();
  if (integral >= past) return std::numeric_limits<I>::max();
  return static_cast<I>(integral);
}

// An exact signed / unsigned 64-bit integer saturated into the integer type I.
template <typename I>
I saturateSigned(int64_t value) {
  if (std::is_signed<I>::value) {
    if (value < static_cast<int64_t>(std::numeric_limits<I>::min())) return std::numeric_limits<I>::min();
    if (value > static_cast<int64_t>(std::numeric_limits<I>::max())) return std::numeric_limits<I>::max();
    return static_cast<I>(value);
  }
  if (value < 0) return static_cast<I>(0);
  if (static_cast<uint64_t>(value) > static_cast<uint64_t>(std::numeric_limits<I>::max()))
    return std::numeric_limits<I>::max();
  return static_cast<I>(value);
}
template <typename I>
I saturateUnsigned(uint64_t value) {
  if (std::is_signed<I>::value) {
    if (value > static_cast<uint64_t>(std::numeric_limits<I>::max())) return std::numeric_limits<I>::max();
    return static_cast<I>(value);
  }
  if (value > static_cast<uint64_t>(std::numeric_limits<I>::max())) return std::numeric_limits<I>::max();
  return static_cast<I>(value);
}

}  // namespace clip_bound_words

// The words of a clip to the real bounds [low, high] (the tArg form, or a
// bound tensor whose type is neither T nor an integer read exactly).
template <typename T>
ClipBoundWords<T> clipBoundWordsFromDoubles(double low, double high) {
  using namespace clip_bound_words;
  ClipBoundWords<T> words;
  if constexpr (std::is_same<T, bool>::value) {
    // The integer rule over {0, 1}.
    const auto unit = [](double integral) { return !std::isnan(integral) && integral >= 1.0; };
    words.valueLow = unit(std::trunc(low));
    words.valueHigh = unit(std::trunc(high));
    words.compareLow = unit(std::ceil(low));
    words.compareHigh = unit(std::floor(high));
  } else if constexpr (IsFloatElement<T>::value) {
    words.valueLow = static_cast<T>(low);
    words.valueHigh = static_cast<T>(high);
    words.compareLow = ceilToFloat<T>(low);
    words.compareHigh = floorToFloat<T>(high);
  } else {
    words.valueLow = saturateIntegral<T>(std::trunc(low));
    words.valueHigh = saturateIntegral<T>(std::trunc(high));
    words.compareLow = saturateIntegral<T>(std::ceil(low));
    words.compareHigh = saturateIntegral<T>(std::floor(high));
  }
  return words;
}

// The words of a clip whose bounds are already T values: compare and value
// are the bound itself.
template <typename T>
ClipBoundWords<T> clipBoundWordsFromValues(T low, T high) {
  return ClipBoundWords<T>{low, high, low, high};
}

// The words of clip_by_value's tensor-bound form (element 0 of each bound):
//   a bound held in T is read as T (compare = value = the bound, exact);
//   an integer T with an integer bound of another type reads the bound
//   exactly (as int64 / uint64) and saturates it into T;
//   a float T reads the bound as T (e<T>(0): rounded to T, compared and
//   returned as T);
//   every other mix (an integer T with a float bound) reads the bound's exact
//   double value through the real-bound rule above: c_hi = sat(floor b),
//   c_lo = sat(ceil b), v = sat(trunc b), compared in T -- x is never
//   converted to double.
// `Array` is NDArray (a template parameter so this header stays free of it).
template <typename T, typename Array>
ClipBoundWords<T> clipBoundWordsFromTensors(Array* left, Array* right) {
  using namespace clip_bound_words;
  const DataType type = DataTypeUtils::fromT<T>();
  if (left->dataType() == type && right->dataType() == type)
    return clipBoundWordsFromValues<T>(left->template e<T>(0), right->template e<T>(0));
  if constexpr (IsFloatElement<T>::value) {
    return clipBoundWordsFromValues<T>(left->template e<T>(0), right->template e<T>(0));
  } else if constexpr (!std::is_same<T, bool>::value) {
    const auto integer = [](DataType t) { return DataTypeUtils::isZ(t) && !DataTypeUtils::isB(t); };
    if (integer(left->dataType()) && integer(right->dataType())) {
      const auto exact = [](Array* bound) -> T {
        return DataTypeUtils::isU(bound->dataType())
                   ? saturateUnsigned<T>(bound->template e<uint64_t>(0))
                   : saturateSigned<T>(static_cast<int64_t>(bound->template e<LongType>(0)));
      };
      return clipBoundWordsFromValues<T>(exact(left), exact(right));
    }
  }
  return clipBoundWordsFromDoubles<T>(left->template e<double>(0), right->template e<double>(0));
}

// One element: native's order, high bound first, NaN and ties keep x.
template <typename T>
SD_INLINE SD_HOST_DEVICE T clipWithBoundWords(T x, T valueLow, T valueHigh, T compareLow, T compareHigh) {
  if (x > compareHigh) return valueHigh;
  if (x < compareLow) return valueLow;
  return x;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_CLIP_BOUND_WORDS_H
