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
// Saturating float -> integer conversion, shared by every native lane (CPU, CUDA, Vulkan,
// CPU-MLIR/Hexagon, ...).
//
// For floating X (float/double; the narrow float storage classes float16, bfloat16, float8_e4m3
// and float8_e5m2 widen to float first, which is always exact) and integer Z: NaN -> 0;
// otherwise truncate toward zero and clamp to [min(Z), max(Z)]; +-inf saturate. For FP8 that
// means an e5m2 +-inf saturates, and so does any magnitude past the target (e4m3's 448 into
// INT8, e5m2's 57344 into INT16). Every other dtype pair (int<->int, int<->float, float<->float
// narrowing, anything into FP8) is unaffected and keeps a plain static_cast. Call sd_cast (or
// saturatingFloatToInt directly) instead of a raw static_cast at any site converting a float
// buffer of any width into an integer buffer.
//

#ifndef LIBND4J_SATURATING_CAST_H
#define LIBND4J_SATURATING_CAST_H

#include <system/common.h>

#include <cfloat>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <types/bfloat16.h>
#include <types/float16.h>

namespace sd {

// Per-Z bounds, the single source of truth every lane reads instead of re-deriving its own
// constants.
//
// `upperExclusive` (the smallest float value NOT representable in Z) is compared against
// instead of max(Z) itself, because max(Z) is not exactly representable in a 32-bit float for
// INT32/UINT32/INT64/UINT64 (e.g. INT32_MAX rounds up to 2^31) -- a "t > max(Z)" compare would
// wrongly accept values that must saturate.
//
// `minInt`/`maxInt` are plain constants rather than std::numeric_limits<IntZ>::lowest()/max()
// because that is a __host__-only constexpr call: nvcc requires --expt-relaxed-constexpr to use
// it from __device__ code, and libnd4j's CUDA build does not pass that flag.
// Parameterized by (byte width, signedness) rather than fixed-width typedefs so every
// fundamental integer type (including `long`/`unsigned long` on macOS Darwin LP64 where
// int64_t/uint64_t are `long long`/`unsigned long long`, and `long`/`unsigned long` on
// Windows LLP64) resolves without duplicate or missing template specializations.
template <size_t Bytes, bool Signed>
struct SaturatingIntBoundsBySize;

#define SD_DEFINE_SATURATING_INT_BOUNDS_BY_SIZE(BYTES, SIGNED, TYPE, LO, HI, MIN_INT, MAX_INT) \
  template <>                                                                                  \
  struct SaturatingIntBoundsBySize<(BYTES), (SIGNED)> {                                        \
    static constexpr double lower = (LO);                                                      \
    static constexpr double upperExclusive = (HI);                                             \
    static constexpr TYPE minInt = (MIN_INT);                                                  \
    static constexpr TYPE maxInt = (MAX_INT);                                                  \
  };

SD_DEFINE_SATURATING_INT_BOUNDS_BY_SIZE(1, true, int8_t, -128.0, 128.0, -128, 127)
SD_DEFINE_SATURATING_INT_BOUNDS_BY_SIZE(1, false, uint8_t, 0.0, 256.0, 0, 255)
SD_DEFINE_SATURATING_INT_BOUNDS_BY_SIZE(2, true, int16_t, -32768.0, 32768.0, -32768, 32767)
SD_DEFINE_SATURATING_INT_BOUNDS_BY_SIZE(2, false, uint16_t, 0.0, 65536.0, 0, 65535)
SD_DEFINE_SATURATING_INT_BOUNDS_BY_SIZE(4, true, int32_t, -2147483648.0, 2147483648.0,
                                        (-2147483647 - 1), 2147483647)
SD_DEFINE_SATURATING_INT_BOUNDS_BY_SIZE(4, false, uint32_t, 0.0, 4294967296.0, 0, 4294967295U)
SD_DEFINE_SATURATING_INT_BOUNDS_BY_SIZE(8, true, int64_t, -9223372036854775808.0,
                                        9223372036854775808.0, (-9223372036854775807LL - 1),
                                        9223372036854775807LL)
SD_DEFINE_SATURATING_INT_BOUNDS_BY_SIZE(8, false, uint64_t, 0.0, 18446744073709551616.0, 0,
                                        18446744073709551615ULL)

#undef SD_DEFINE_SATURATING_INT_BOUNDS_BY_SIZE

template <typename IntZ>
struct SaturatingIntBounds {
  using Impl = SaturatingIntBoundsBySize<sizeof(IntZ), std::is_signed<IntZ>::value>;
  static constexpr double lower = Impl::lower;
  static constexpr double upperExclusive = Impl::upperExclusive;
  static constexpr IntZ minInt = static_cast<IntZ>(Impl::minInt);
  static constexpr IntZ maxInt = static_cast<IntZ>(Impl::maxInt);
};

// Host/CPU fallback (and the CUDA device path for 8/16-bit destinations, which have no native
// saturating convert): branch-free, with every compare/select kept in the FloatX domain at a
// single width -- a mixed-width clamp (float mask selecting a narrow-int value) does not
// vectorize. The clamp happens before the cast so the cast itself never sees NaN or an
// out-of-range value (otherwise undefined in C++), the same clamp-then-convert idiom LLVM uses
// to lower fptosi.sat/fptoui.sat on targets without a native saturating instruction.
//
// CUDA 32/64-bit destinations use the round-to-zero intrinsics instead of a raw static_cast,
// since nvcc's cvt.rzi already saturates those widths and a static_cast of an out-of-range
// value is undefined behavior in C++ (NVVM may constant-fold it to poison).
template <typename FloatX, typename IntZ>
SD_HOST_DEVICE SD_INLINE IntZ saturatingFloatToInt(FloatX x) {
  const bool isNan = !(x == x);
#if defined(__CUDA_ARCH__)
  if constexpr (sizeof(IntZ) >= 4) {
    IntZ raw;
    if constexpr (std::is_same_v<FloatX, float>) {
      if constexpr (sizeof(IntZ) == 4) {
        if constexpr (std::is_unsigned_v<IntZ>) raw = static_cast<IntZ>(__float2uint_rz(x));
        else raw = static_cast<IntZ>(__float2int_rz(x));
      } else {
        if constexpr (std::is_unsigned_v<IntZ>) raw = static_cast<IntZ>(__float2ull_rz(x));
        else raw = static_cast<IntZ>(__float2ll_rz(x));
      }
    } else {
      if constexpr (sizeof(IntZ) == 4) {
        if constexpr (std::is_unsigned_v<IntZ>) raw = static_cast<IntZ>(__double2uint_rz(x));
        else raw = static_cast<IntZ>(__double2int_rz(x));
      } else {
        if constexpr (std::is_unsigned_v<IntZ>) raw = static_cast<IntZ>(__double2ull_rz(x));
        else raw = static_cast<IntZ>(__double2ll_rz(x));
      }
    }
    return isNan ? IntZ{0} : raw;
  }
#endif
  using Bounds = SaturatingIntBounds<IntZ>;
  const FloatX lo = static_cast<FloatX>(Bounds::lower);
  const FloatX s = isNan ? FloatX{0} : x;
  if constexpr (sizeof(IntZ) < 4) {
    // max(Z) is exactly representable in FloatX at this width, so clamp directly to it: one
    // compare per lane, same width as x throughout, no mixed float/narrow-int select (that does
    // not vectorize). Route the truncation through int32_t, matching the native
    // convert-to-32-bit-then-pack instruction sequence.
    const FloatX maxF = static_cast<FloatX>(Bounds::maxInt);
    FloatX clamped = s < lo ? lo : s;
    clamped = clamped > maxF ? maxF : clamped;
    return static_cast<IntZ>(static_cast<int32_t>(clamped));
  } else {
    // upperExclusive is a power of two, so the largest FloatX strictly below it (hiBelow) is
    // exact; max(Z) itself is not. Clamp to hiBelow (cheap, same-width compare/select) and patch
    // in the exact max(Z) only where the original value actually saturates.
    const FloatX hi = static_cast<FloatX>(Bounds::upperExclusive);
    const FloatX eps = std::is_same_v<FloatX, float> ? static_cast<FloatX>(FLT_EPSILON)
                                                       : static_cast<FloatX>(DBL_EPSILON);
    const FloatX hiBelow = hi - hi * (eps * FloatX{0.5});
    FloatX clamped = s < lo ? lo : s;
    clamped = clamped > hiBelow ? hiBelow : clamped;
    IntZ t = static_cast<IntZ>(clamped);
    t = (x >= hi) ? Bounds::maxInt : t;
    return isNan ? IntZ{0} : t;
  }
}

// Destination-side trait: is Z one of the rule's 8 integer destinations? (integral, not bool).
template <typename Z>
struct IsRuleIntDestination
    : std::integral_constant<bool, std::is_integral<Z>::value && !std::is_same<Z, bool>::value> {};

// Source-side trait: a framework narrow float storage class (float16, bfloat16, float8_e4m3,
// float8_e5m2), each of which converts to float exactly. Detected by its traits, not its name:
// the FP8 types live in types/float8.h, which includes system/op_boilerplate.h, and this header
// is reached from NDArray.h and math/platformmath.h, so naming them here would need that include
// (a cycle). std::is_class, not !std::is_arithmetic: float16 and bfloat16 specialize
// std::is_arithmetic (loops/type_conversions.h).
template <typename X>
struct IsNarrowFloatStorage
    : std::integral_constant<bool, std::is_class<X>::value && std::is_convertible<X, float>::value &&
                                       sizeof(X) <= 2> {};

// The one entry point every conversion site should call instead of a raw static_cast when
// converting an NDArray-storage element from X to Z. Equivalent to static_cast<Z>(x) for every
// pair outside the rule's scope (int->int, int->float, float->float, and anything into FP8, whose
// constructors are the rule there).
template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_cast(X x) {
  if constexpr (IsRuleIntDestination<Z>::value) {
    if constexpr (std::is_same<X, float>::value || std::is_same<X, double>::value) {
      return saturatingFloatToInt<X, Z>(x);
    } else if constexpr (IsNarrowFloatStorage<X>::value) {
      // Widening a half / bfloat16 / FP8 value to float is always exact (float holds every value
      // of each format, NaN and +-inf included), so the rule is float's: NaN -> 0, truncate, and
      // +-inf or any magnitude past Z saturates.
      return saturatingFloatToInt<float, Z>(static_cast<float>(x));
    } else {
      return static_cast<Z>(x);
    }
  } else {
    return static_cast<Z>(x);
  }
}

}  // namespace sd

#endif  // LIBND4J_SATURATING_CAST_H
