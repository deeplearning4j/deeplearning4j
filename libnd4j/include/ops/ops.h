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

#pragma once
#ifndef OPS_H_
#define OPS_H_

#include <array/DataTypeUtils.h>
#include <helpers/shape.h>
#include <loops/ReduceType.h>
#include <loops/summarystatsreduce.h>
#include <math/KernelMathConstants.h>
#include <math/templatemath.h>
#include <math/MaterializedArithmetic.h>
#include <math/WrappingArithmetic.h>
#include <system/common.h>
#include <system/op_boilerplate.h>

#include <codecvt>
#include <vector>

#include "helpers/unicode.h"
#include "op_macros_meta.h"

// =============================================================================
// CONSTANTS
// =============================================================================

#define SELU_ALPHA sd::math::kernel::kSeluAlpha
#define SELU_LAMBDA sd::math::kernel::kSeluLambda
#define SD_STRING_ASSIGN_TEMP_BUFFER_BYTES 256




namespace simdOps {

// The one compute type of a binary functor that chains several operations:
// every step runs in AggregateType(promote_type3(X, Y, Z)) -- FLOAT32 for
// HALF/BFLOAT16 -- and the result narrows to Z once. A single-operation functor
// rounds once either way and needs none. The accumulation macros already keep
// their map, merge and POST_PROCESS in InterType and narrow once in
// postProcess_logic (op_macros_reduce.h); this is the binary-functor match.
template <typename X, typename Y, typename Z>
using BinaryComputeType = typename AggregateType<typename sd::math::promote_type3<X, Y, Z>::type>::type;

// Threshold tests of CompareAndSet / CompareAndSetTransform at integral (non-bool) storage, exact over the whole
// type. "a within eps of b" measures |a - b| in the unsigned type of the same width: a - b in the storage type
// wrapped (INT8 127 vs -1 is 128 apart, which stored as -128 passed |.| <= 0) and could overflow at INT32/INT64; for
// unsigned storage the wrap made 3 and 5 254 apart. A negative tolerance holds nothing. The magnitude tests read
// sd_magnitude, so |MIN| is the largest magnitude rather than MIN; a negative threshold decides them outright.
template <typename T>
SD_HOST_DEVICE SD_INLINE constexpr bool storageExactThresholds() {
  return std::is_integral<T>::value && !std::is_same<T, bool>::value;
}

template <typename T>
SD_HOST_DEVICE SD_INLINE bool integerWithinTolerance(T a, T b, T eps) {
  using U = typename std::make_unsigned<T>::type;
  if constexpr (sd::math::sd_is_signed_integer<T>::value) {
    if (eps < static_cast<T>(0)) return false;
  }
  const U distance = a > b ? static_cast<U>(static_cast<U>(a) - static_cast<U>(b))
                           : static_cast<U>(static_cast<U>(b) - static_cast<U>(a));
  return distance <= static_cast<U>(eps);
}

// -1: |value| < threshold, 0: equal, 1: greater.
template <typename T>
SD_HOST_DEVICE SD_INLINE int integerMagnitudeOrder(T value, T threshold) {
  if constexpr (sd::math::sd_is_signed_integer<T>::value) {
    if (threshold < static_cast<T>(0)) return 1;
  }
  using U = typename std::make_unsigned<T>::type;
  const U magnitude = static_cast<U>(sd::math::sd_magnitude<T>(value));
  const U bound = static_cast<U>(threshold);
  return magnitude < bound ? -1 : (magnitude == bound ? 0 : 1);
}

// The modes of Conditions.ConditionMode, evaluated in one place for every functor that takes one: CompareAndSet,
// CompareAndSetTransform, CompareAndReplace, MatchConditionBool and MatchCondition. Each used to carry its own copy of
// this switch and the copies disagreed: CompareAndSet tested x instead of y at 12/13/14, NOT_FINITE (15) was "is
// infinite" in two of them and absent from CompareAndSetTransform, whose IS_FINITE (14) returned the comparand instead
// of the set value. 8/9/14/15 classify the value itself and follow IEEE (NaN is not finite), as MatchCondition already
// did; callers pass the value in its source type so an infinity is still seen when the destination storage is integral.
// Integral non-bool storage decides the tolerance and magnitude modes exactly. 10 is exact equality (listdiff relies on
// it, and it pairs with 11); 16 is |v| == compare, which Java's ABS_EQUALS used to send as 10 and so got plain equality.
// An unknown mode holds nowhere.
SD_HOST_DEVICE SD_INLINE constexpr bool isValueClassCondition(int mode) {
  return mode == 8 || mode == 9 || mode == 14 || mode == 15;
}

template <typename T>
SD_HOST_DEVICE SD_INLINE bool valueClassHolds(T value, int mode) {
  if constexpr (!std::is_arithmetic<T>::value) {
    return false;
  } else {
    const bool infinite = sd::math::sd_isinf<T>(value);
    const bool nan = sd::math::sd_isnan<T>(value);
    switch (mode) {
      case 8: return infinite;                 // is_infinite
      case 9: return nan;                      // is_nan
      case 14: return !(infinite || nan);      // is_finite
      case 15: return infinite || nan;         // not_finite
      default: return false;
    }
  }
}

template <typename T>
SD_HOST_DEVICE SD_INLINE bool conditionHolds(T value, T compare, T eps, int mode) {
  if (isValueClassCondition(mode)) return valueClassHolds<T>(value, mode);
  if constexpr (storageExactThresholds<T>()) {
    switch (mode) {
      case 0: return integerWithinTolerance<T>(value, compare, eps);       // epsilon_equals
      case 1: return !integerWithinTolerance<T>(value, compare, eps);      // epsilon_not_equals
      case 6: return integerMagnitudeOrder<T>(value, compare) < 0;         // abs_less_than
      case 7: return integerMagnitudeOrder<T>(value, compare) > 0;         // abs_greater_than
      case 12: return integerMagnitudeOrder<T>(value, compare) >= 0;       // abs_greater_or_equal
      case 13: return integerMagnitudeOrder<T>(value, compare) <= 0;       // abs_less_than_or_equal
      case 16: return integerMagnitudeOrder<T>(value, compare) == 0;       // abs_equals
      default: break;
    }
  }
  switch (mode) {
    case 0: return sd::math::sd_abs<T, T>(value - compare) <= eps;
    case 1: return sd::math::sd_abs<T, T>(value - compare) > eps;
    case 2: return value < compare;
    case 3: return value > compare;
    case 4: return value <= compare;
    case 5: return value >= compare;
    case 6: return sd::math::sd_abs<T, T>(value) < compare;
    case 7: return sd::math::sd_abs<T, T>(value) > compare;
    case 10: return value == compare;
    case 11: return value != compare;
    case 12: return sd::math::sd_abs<T, T>(value) >= compare;
    case 13: return sd::math::sd_abs<T, T>(value) <= compare;
    case 16: return sd::math::sd_abs<T, T>(value) == compare;
    default: return false;
  }
}

// A condition op's parameter (compare, eps, mode, CompareAndSetTransform's set) as read from its params buffer.
// BOOL storage holds no condition -- mode 3 read back as 1, compare 0.5 as true -- so a BOOL-typed buffer carries
// FLOAT32 (graph::legacyParamStorage, which every producer of a condition op's params reads) and the condition is
// decided at FLOAT32 over the value's 0 / 1 (ADR-0174). Every other storage holds its parameters in itself.
template <typename T>
using ConditionParamT = typename std::conditional<std::is_same<T, bool>::value, float, T>::type;

template <typename T>
SD_HOST_DEVICE SD_INLINE ConditionParamT<T> conditionParam(const T* params, int index) {
  if constexpr (std::is_same<T, bool>::value) {
    return reinterpret_cast<const float*>(params)[index];
  } else {
    return params[index];
  }
}

template <typename T>
SD_HOST_DEVICE SD_INLINE bool conditionHoldsAt(T value, ConditionParamT<T> compare, ConditionParamT<T> eps,
                                               int mode) {
  return conditionHolds<ConditionParamT<T>>(static_cast<ConditionParamT<T>>(value), compare, eps, mode);
}

// |a| > |b| over the whole type. sd_abs(MIN) is MIN at signed integer storage, so the largest magnitude compared as
// the smallest and AMax/AMin pairwise picked the other operand.
template <typename T>
SD_HOST_DEVICE SD_INLINE bool magnitudeGreater(T a, T b) {
  if constexpr (sd::math::sd_is_signed_integer<T>::value) {
    return sd::math::sd_magnitude<T>(a) > sd::math::sd_magnitude<T>(b);
  } else {
    return sd::math::sd_abs<T, T>(a) > sd::math::sd_abs<T, T>(b);
  }
}

// A magnitude kept in T, for AMax / AMin: |MIN| of a signed integer does not fit and is stored as MIN's bit pattern,
// which sd_magnitude reads back as |MIN| (IndexAbsoluteMax keeps its running magnitude the same way), so INT32 and
// INT64 -- which accumulate in their own type -- order |MIN| as the largest magnitude, as INT8/INT16 (int32
// accumulator) already did. Floating types order the bit-cleared magnitude sd_abs under ADR-0182's NaN-first rule.
template <typename T>
SD_HOST_DEVICE SD_INLINE T storedMagnitude(T value) {
  if constexpr (sd::math::sd_is_signed_integer<T>::value) {
    return static_cast<T>(sd::math::sd_magnitude<T>(value));
  } else {
    return sd::math::sd_abs<T, T>(value);
  }
}

// ADR-0182 positional reduce keys (DECLARE_POSITIONAL_EXTREMUM_REDUCE_OP / _FLOAT_OP, op_macros_reduce.h). A partial is an
// IndexValue<T>: the stored value and the LOGICAL C-order position it came from. The order is IndexMax / IndexMin's: the first
// NaN, then the strictly better key, then the lowest position (sd_nanFirstMax/MinIndexReplaces, one comparator for the fold and the
// merge), so reduce_max returns the element IndexMax points at, on every backend and for every fold order. The key of Max / Min is
// the stored value; the key of AMax / AMin / NormMax is its magnitude: a sign-bit clear for floating types (sd_abs), the unsigned
// magnitude for signed integers (sd_magnitude: |MIN| fits the unsigned type). An integral T has no NaN, so the NaN arms compile away.
// T is the op's accumulator type (AggregateType<X>; Z for NormMax), so a half / bfloat16 / fp8 element has already been widened.
template <typename T>
SD_HOST_DEVICE SD_INLINE T positionalStoreValue(T value) {
  return value;
}

template <typename T>
SD_HOST_DEVICE SD_INLINE bool positionalMaxReplaces(const functions::indexreduce::IndexValue<T>& cur,
                                                    const functions::indexreduce::IndexValue<T>& cand) {
  return sd::math::sd_nanFirstMaxIndexReplaces(cur.value, cur.index, cand.value, cand.index);
}

template <typename T>
SD_HOST_DEVICE SD_INLINE bool positionalMinReplaces(const functions::indexreduce::IndexValue<T>& cur,
                                                    const functions::indexreduce::IndexValue<T>& cand) {
  return sd::math::sd_nanFirstMinIndexReplaces(cur.value, cur.index, cand.value, cand.index);
}

template <typename T>
SD_HOST_DEVICE SD_INLINE bool positionalMagnitudeMaxReplaces(const functions::indexreduce::IndexValue<T>& cur,
                                                             const functions::indexreduce::IndexValue<T>& cand) {
  return sd::math::sd_nanFirstMaxIndexReplaces(sd::math::sd_magnitude<T>(cur.value), cur.index,
                                                sd::math::sd_magnitude<T>(cand.value), cand.index);
}

template <typename T>
SD_HOST_DEVICE SD_INLINE bool positionalMagnitudeMinReplaces(const functions::indexreduce::IndexValue<T>& cur,
                                                             const functions::indexreduce::IndexValue<T>& cand) {
  return sd::math::sd_nanFirstMinIndexReplaces(sd::math::sd_magnitude<T>(cur.value), cur.index,
                                                sd::math::sd_magnitude<T>(cand.value), cand.index);
}

// NormMax's result: the winner's |x| in Z, converted once with abs after the conversion exactly as the fold did before
// (sd_abs<Z, Z>(static_cast<Z>(x))), so |INT_MIN| is exact in a floating Z and integer inputs are bit-identical to today. The
// partial already holds Z (REV-A), so the order ran on |x| in Z and the NaN test never sees a second conversion.
template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z positionalNormMaxValue(X stored) {
  return sd::math::sd_abs<Z, Z>(static_cast<Z>(stored));
}


// =============================================================================
// BINARY ARITHMETIC OPERATIONS
// =============================================================================

DECLARE_BINARY_MATH_OP(Add, sd_add)
DECLARE_BINARY_MATH_OP(Subtract, sd_subtract)
DECLARE_BINARY_MATH_OP(Multiply, sd_multiply)
DECLARE_BINARY_MATH_OP(Divide, sd_divide)


// Reverse operations
DECLARE_REVERSE_BINARY_MATH_OP(ReverseSubtract, sd_subtract, 0.f)
DECLARE_REVERSE_BINARY_MATH_OP(ReverseDivide, sd_divide, 1)

// HardTanh - uses complex conditional macro
DECLARE_UNARY_COMPLEX_CONDITIONAL_OP(HardTanh,
                                     d1 < static_cast<X>(-1), static_cast<X>(-1),
                                     d1 > static_cast<X>(1), static_cast<X>(1),
                                     d1)

DECLARE_UNARY_CONDITIONAL_OP(RectifiedTanhDerivative,
                             d1 > static_cast<X>(0.f),
                             sd::math::sd_tanhderivative<X COMMA X>(d1),
                             static_cast<X>(0.f))



DECLARE_BINARY_MATH_OP_XZ(Atan2, sd_atan2)


// n * x^(n - 1). At integer storage n - 1 overflows at n = MIN and the product at any large power (p_pow saturates):
// both wrap (sd_wrapping_*); at float storage they are the plain operations.
DECLARE_BINARY_MATH_OP_WITH_STARTING(PowDerivative,
                                     sd::math::sd_wrapping_mul(static_cast<Z>(d2) COMMA sd::math::sd_pow<X COMMA Z COMMA Z>(d1 COMMA sd::math::sd_wrapping_sub(static_cast<Z>(d2) COMMA static_cast<Z>(1.f)))),
                                     static_cast<Z>(d1),
                                     sd::math::sd_wrapping_mul(params[0] COMMA sd::math::sd_pow<X COMMA Z COMMA Z>(d1 COMMA sd::math::sd_wrapping_sub(static_cast<Z>(params[0]) COMMA static_cast<Z>(1.f)))),
                                     static_cast<X>(0)
)

DECLARE_BINARY_COPY_OP(AMaxPairwise,
                       magnitudeGreater<Z>(static_cast<Z>(d1) COMMA static_cast<Z>(d2)) ? static_cast<Z>(d1) : static_cast<Z>(d2),
                       magnitudeGreater<Z>(static_cast<Z>(d1) COMMA static_cast<Z>(d2)) ? static_cast<Z>(d1) : static_cast<Z>(d2),
                       static_cast<Z>(d1)
)

DECLARE_BINARY_COPY_OP(AMinPairwise,
                       magnitudeGreater<Z>(static_cast<Z>(d2) COMMA static_cast<Z>(d1)) ? static_cast<Z>(d1) : static_cast<Z>(d2),
                       magnitudeGreater<Z>(static_cast<Z>(d2) COMMA static_cast<Z>(d1)) ? static_cast<Z>(d1) : static_cast<Z>(d2),
                       static_cast<Z>(d1)
)

DECLARE_BINARY_COPY_OP(MaxPairwise,
                       sd::math::sd_max<Z>(static_cast<Z>(d1) COMMA static_cast<Z>(d2)),
                       sd::math::sd_max<Z>(static_cast<Z>(d1) COMMA static_cast<Z>(d2)),
                       static_cast<Z>(d1)
)

DECLARE_BINARY_COPY_OP(MinPairwise,
                       sd::math::sd_min<X COMMA Y COMMA Z>(d1 COMMA d2),
                       sd::math::sd_min<X COMMA Y COMMA Z>(d1 COMMA d2),
                       static_cast<Z>(d1)
)

DECLARE_REDUCE3_OP_WITH_BOOL_SUPPORT(CosineSimilarity,
// Bool logic (for boolean input types)
                                     extraParamsRef[0] += static_cast<InterType>(static_cast<int>(d1) * static_cast<int>(d1)); \
                                     extraParamsRef[1] += static_cast<InterType>(static_cast<int>(d2) * static_cast<int>(d2)); \
                                     return static_cast<InterType>(static_cast<int>(d1) * static_cast<int>(d2));,

// Normal logic (for non-boolean types): each product is formed in InterType,
// so a HALF/BFLOAT16 product is never rounded to storage before it accumulates.
                                     extraParamsRef[0] += static_cast<InterType>(d1) * static_cast<InterType>(d1); \
                                     extraParamsRef[1] += static_cast<InterType>(d2) * static_cast<InterType>(d2); \
                                     return static_cast<InterType>(d1) * static_cast<InterType>(d2);,

                                     2,  // extraParamsLen
                                     0.0f,  // starting value

// Post process - calculate cosine similarity from dot product and norms
                                     reduction / (sd::math::sd_sqrt<InterType COMMA InterType>(extraParamsRef[0]) * sd::math::sd_sqrt<InterType COMMA InterType>(extraParamsRef[1]))
)



DECLARE_BINARY_MATH_OP(IGamma, sd_igamma)


DECLARE_BINARY_MATH_OP(IGammac, sd_igammac)



// Both logarithms and the quotient in BinaryComputeType, narrowed to Z once. Over an integer
// or bool compute type each logarithm truncates (ln 2 is 0, and bool's is always 0), so the
// quotient is sd_quotient -- x / 0 = 0 -- where a raw '/' is an integer division by zero. Over
// a float compute type sd_quotient is a / b.
DECLARE_BINARY_COPY_OP(LogX,
                       static_cast<Z>(sd::math::sd_quotient<BinaryComputeType<X COMMA Y COMMA Z>>(
                           sd::math::sd_log<X COMMA BinaryComputeType<X COMMA Y COMMA Z>>(d1) COMMA
                           sd::math::sd_log<Y COMMA BinaryComputeType<X COMMA Y COMMA Z>>(d2))),
                       static_cast<Z>(sd::math::sd_quotient<BinaryComputeType<X COMMA Y COMMA Z>>(
                           sd::math::sd_log<X COMMA BinaryComputeType<X COMMA Y COMMA Z>>(d1) COMMA
                           sd::math::sd_log<Y COMMA BinaryComputeType<X COMMA Y COMMA Z>>(d2))),
                       static_cast<Z>(d1)
)




// A square in these functors is one product, v * v. GCC and LLVM fold pow(v, 2) to it anyway,
// and powf itself is not correctly rounded, so the product is the result on every compiler.
// ASinhDerivative - uses complex math expression macro
DECLARE_UNARY_COMPLEX_MATH_OP(ASinhDerivative,
                              static_cast<X>(1.f) / (sd::math::sd_sqrt<X, X>(d1 * d1 + static_cast<X>(1.f))))

// ACoshDerivative - uses complex math expression macro
DECLARE_UNARY_COMPLEX_MATH_OP(ACoshDerivative,
                              static_cast<X>(1.f) / (sd::math::sd_sqrt<X, X>(d1 - static_cast<X>(1.f)) * sd::math::sd_sqrt<X, X>(d1 + static_cast<X>(1.f))))

// Power operations


DECLARE_POWER_OP(Pow, sd_pow)
DECLARE_REVERSE_BINARY_MATH_OP(ReversePow, sd_pow, 1)


template <typename X>
SD_HOST_DEVICE SD_INLINE X tanDerivative(X x) {
  const X c = sd::math::sd_cos<X, X>(x);
  return sd::math::sd_quotient<X>(static_cast<X>(1.f), static_cast<X>(c * c));
}

DECLARE_UNARY_SIMPLE_OP(TanDerivative, tanDerivative<X>(d1))




DECLARE_SQUARED_SUBTRACT_OP(SquaredSubtract, sd_subtract)
DECLARE_SQUARED_REVERSE_SUBTRACT_OP(SquaredReverseSubtract, sd_subtract)

// =============================================================================
// COMPARISON OPERATIONS
// =============================================================================

DECLARE_COMPARISON_OP(EqualTo, ==)
DECLARE_COMPARISON_OP(NotEqualTo, !=)
DECLARE_COMPARISON_OP(GreaterThan, >)
DECLARE_COMPARISON_OP(GreaterThanOrEqual, >=)
DECLARE_COMPARISON_OP(LessThan, <)
DECLARE_COMPARISON_OP(LessThanOrEqual, <=)

// =============================================================================
// UNARY MATH OPERATIONS
// =============================================================================

DECLARE_UNARY_MATH_OP(Abs, sd_abs)
DECLARE_UNARY_MATH_OP(Ceiling, sd_ceil)
DECLARE_UNARY_MATH_OP(Cosine, sd_cos)
DECLARE_UNARY_MATH_OP(Exp, sd_exp)
DECLARE_UNARY_MATH_OP(Floor, sd_floor)
DECLARE_UNARY_MATH_OP(Log, sd_log)
DECLARE_UNARY_MATH_OP(Sin, sd_sin)
DECLARE_UNARY_MATH_OP(Tanh, sd_tanh)
DECLARE_UNARY_MATH_OP(Sigmoid, sd_sigmoid)

// Integer storage wraps modulo 2^w in the type each expression computes in (sd_wrapping_*): -MIN, a 32/64-bit
// square or cube, an int16 cube and a uint16 square (both computed in signed int) all overflow. Float storage is the
// plain expression.
DECLARE_UNARY_SIMPLE_OP(Neg, sd::math::sd_wrapping_neg(d1))
DECLARE_UNARY_SIMPLE_OP(Square, sd::math::sd_wrapping_mul(d1 COMMA d1))
DECLARE_UNARY_SIMPLE_OP(Cube, sd::math::sd_wrapping_mul(sd::math::sd_wrapping_mul(d1 COMMA d1) COMMA d1))
DECLARE_UNARY_SIMPLE_OP(Identity, d1)
DECLARE_UNARY_SIMPLE_OP(OneMinus, sd::math::sd_wrapping_sub(static_cast<X>(1) COMMA d1))
DECLARE_UNARY_SIMPLE_OP(Reciprocal, sd::math::sd_quotient<X>(static_cast<X>(1), d1))




// =============================================================================
// CONDITIONAL OPERATIONS
// =============================================================================


DECLARE_UNARY_SIMPLE_OP(Sign, (d1 > static_cast<X>(0)) - (d1 < static_cast<X>(0)))


DECLARE_UNARY_CONDITIONAL_OP(HardTanhDerivative,
                             d1 >= static_cast<X>(-1.f) && d1 <= static_cast<X>(1.f),
                             static_cast<X>(1.f),
                             static_cast<X>(0.f))

DECLARE_UNARY_CONDITIONAL_OP(HardSigmoidDerivative,
                             d1 >= static_cast<X>(-2.5f) && d1 <= static_cast<X>(2.5f),
                             static_cast<X>(0.2f),
                             static_cast<X>(0.f))

DECLARE_BINARY_MATH_OP(Remainder, sd_remainder)
DECLARE_BINARY_MATH_OP(FMod, sd_fmod)


DECLARE_SAFE_DIVISION_OP(DivideNoNan, d2 == static_cast<Y>(0))
DECLARE_SAFE_DIVISION_OP(SafeDivide, d2 == static_cast<Y>(0))

// Xdivy: returns 0 where x == 0, otherwise x / y (TensorFlow compatible)
DECLARE_SAFE_DIVISION_OP(Xdivy, d1 == static_cast<X>(0))

// Xlogy: returns 0 where x == 0, otherwise x * log(y)
template <typename X, typename Y, typename Z>
class Xlogy {
 public:
  no_op_exec_special no_op_exec_special_cuda;
  SD_OP_DEF static SD_HOST_DEVICE Z op(X d1, Y d2) {
    return d1 == static_cast<X>(0) ? static_cast<Z>(0) : static_cast<Z>(d1) * sd::math::sd_log<Y, Z>(d2);
  }
  SD_OP_DEF static SD_HOST_DEVICE Z op(X d1, Y d2, Z *params) {
    return op(d1, d2);
  }
  SD_OP_DEF static SD_HOST_DEVICE Z op(X d1) { return static_cast<Z>(d1); }
  SD_OP_DEF static SD_HOST_DEVICE Z op(X d1, Y *params) {
    return d1 == static_cast<X>(0) ? static_cast<Z>(0) : static_cast<Z>(d1) * sd::math::sd_log<Y, Z>(params[0]);
  }
  SD_OP_DEF static SD_HOST_DEVICE X startingValue() { return static_cast<X>(0); }
};

// Xlog1py: returns 0 where x == 0, otherwise x * log1p(y)
template <typename X, typename Y, typename Z>
class Xlog1py {
 public:
  no_op_exec_special no_op_exec_special_cuda;
  SD_OP_DEF static SD_HOST_DEVICE Z op(X d1, Y d2) {
    return d1 == static_cast<X>(0) ? static_cast<Z>(0) : static_cast<Z>(d1) * sd::math::sd_log1p<Y, Z>(d2);
  }
  SD_OP_DEF static SD_HOST_DEVICE Z op(X d1, Y d2, Z *params) {
    return op(d1, d2);
  }
  SD_OP_DEF static SD_HOST_DEVICE Z op(X d1) { return static_cast<Z>(d1); }
  SD_OP_DEF static SD_HOST_DEVICE Z op(X d1, Y *params) {
    return d1 == static_cast<X>(0) ? static_cast<Z>(0) : static_cast<Z>(d1) * sd::math::sd_log1p<Y, Z>(params[0]);
  }
  SD_OP_DEF static SD_HOST_DEVICE X startingValue() { return static_cast<X>(0); }
};

// Floor division:
DECLARE_FLOOR_DIVISION_OP(FloorDiv, sd_floor)



// TruncateDiv, TruncateMod and ReverseMod are C's / and % of the operands, computed at the
// operands' own promoted integral width (sd::math::promote_type3<X,Y,Z>, the same calc_type
// Divide/sd_divide uses -- never narrowed to int32, which would silently truncate INT64/UINT32/
// UINT64 values). A float operand converts only inside int's range, and int / and % trap on a
// divisor that truncates to 0 (every |y| < 1) and on INT_MIN / -1, so float operands are
// truncated and divided in double instead (KernelSpecOpTable truncateDivEquation /
// truncateModEquation). Wherever the int form is defined the double form equals it: a quotient
// of two integers below 2^53 rounds without crossing an integer, and the remainder's product and
// difference are exact. Elsewhere it is the IEEE value of the same expression: +-inf or NaN for
// a zero divisor. Adding +0 gives a zero quotient int's sign; the difference is already +0.
template <typename X, typename Y, typename Z>
SD_HOST_DEVICE SD_INLINE Z truncateDivide(X a, Y b) {
  if constexpr (std::is_floating_point<X>::value || std::is_floating_point<Y>::value) {
    return sd::sd_cast<double, Z>(trunc(trunc(static_cast<double>(a)) / trunc(static_cast<double>(b))) + 0.0);
  } else {
    // sd_divide<X,Y,Z> promotes to sd::math::promote_type3<X,Y,Z>::type internally (exactly
    // Divide's own calc_type) and computes sd_quotient<calc_type>: x/0=0, MIN/-1=MIN, at full
    // storage width -- no int32 narrowing.
    return sd::math::sd_divide<X, Y, Z>(a, b);
  }
}

template <typename X, typename Y, typename Z>
SD_HOST_DEVICE SD_INLINE Z truncateRemainder(X a, Y b) {
  if constexpr (std::is_floating_point<X>::value || std::is_floating_point<Y>::value) {
    const double ta = trunc(static_cast<double>(a));
    const double tb = trunc(static_cast<double>(b));
    // tb == 0 makes ta / tb +-inf (or NaN if ta == 0 too), which trunc()
    // leaves as +-inf/NaN; a raw static_cast of that into an integer Z is
    // undefined behaviour in C++ (truncateDivide just above already narrows
    // through sd_cast for the same reason -- this sibling had not).
    return sd::sd_cast<double, Z>(ta - trunc(ta / tb) * tb);
  } else {
    // a - (a / b) * b under sd_quotient's x / 0 = 0 and MIN / -1 = MIN: x % 0 = x, x % -1 = 0 --
    // exactly p_fmod<T>'s own documented contract. Computed at the same promoted integral
    // calc_type as truncateDivide above, never narrowed to int32.
    using CalcT = typename sd::math::promote_type3<X, Y, Z>::type;
    return static_cast<Z>(sd::math::p_fmod<CalcT>(static_cast<CalcT>(a), static_cast<CalcT>(b)));
  }
}

DECLARE_BINARY_MATH_OP_WITH_STARTING(TruncateDiv,
                                     (truncateDivide<X, Y, Z>(d1, d2)),
                                     static_cast<Z>(d1),
                                     (truncateDivide<X, Y, Z>(d1, params[0])),
                                     static_cast<X>(1)
)

DECLARE_BINARY_MATH_OP_WITH_STARTING(TruncateMod,
                                     (truncateRemainder<X, Y, Z>(d1, d2)),
                                     static_cast<Z>(d1),
                                     (truncateRemainder<X, Y, Z>(d1, params[0])),
                                     static_cast<X>(0)
)




DECLARE_UNARY_IDENTITY_OP(Copy)

template <typename X, typename Y, typename Z>
class FloorMod {
 private:
  // d2/params[0] (type Y) narrow to Z here directly, outside sd_fmod's own
  // (now sd_cast-guarded) operand casts: a raw static_cast is undefined
  // behaviour when Y is floating point, Z is integral (INHERIT makes Z == X,
  // which can differ from Y), and the value is NaN/+-inf/out of Z's range.
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1, Y d2) {
    Z m = sd::math::sd_fmod<X,Y,Z>(d1, d2);
    return (d1 < static_cast<X>(0)) == (d2 < static_cast<Y>(0))
           ? m
           : sd::math::sd_fmod<Z,Y,Z>(m + sd::sd_cast<Y,Z>(d2), d2);
  }
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1, Y d2, Z *params) { return op_logic(d1, d2); }
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1) { return static_cast<Z>(d1); }
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1, Y *params) {
    Z m = sd::math::sd_fmod<X,Y,Z>(d1, params[0]);
    return (d1 < static_cast<X>(0)) == (params[0] < static_cast<Y>(0))
           ? m
           : sd::math::sd_fmod<Z,Y,Z>(m + sd::sd_cast<Y,Z>(params[0]), params[0]);
  }
  static SD_HOST_DEVICE SD_INLINE Z op_simd(X d1, Y d2) { return op_logic(d1, d2); }
  static SD_HOST_DEVICE SD_INLINE Z op_simd(X d1, Y d2, Z *params) { return op_logic(d1, d2, params); }
  static SD_HOST_DEVICE SD_INLINE Z op_simd(X d1) { return op_logic(d1); }
  static SD_HOST_DEVICE SD_INLINE Z op_simd(X d1, Y *params) { return op_logic(d1, params); }

 public:
  static SD_HOST_DEVICE SD_INLINE Z op(X d1, Y d2) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value ||
                  simdOps::is_simd_unsupported_argument_type<Y>::value)
      return op_logic(d1, d2);
    else return op_simd(d1, d2);
  }
  static SD_HOST_DEVICE SD_INLINE Z op(X d1, Y d2, Z *params) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value ||
                  simdOps::is_simd_unsupported_argument_type<Y>::value)
      return op_logic(d1, d2, params);
    else return op_simd(d1, d2, params);
  }
  static SD_HOST_DEVICE SD_INLINE Z op(X d1) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value)
      return op_logic(d1);
    else return op_simd(d1);
  }
  static SD_HOST_DEVICE SD_INLINE Z op(X d1, Y *params) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value ||
                  simdOps::is_simd_unsupported_argument_type<Y>::value)
      return op_logic(d1, params);
    else return op_simd(d1, params);
  }
  SD_HOST_DEVICE SD_INLINE static X startingValue() { return static_cast<X>(0); }
};

DECLARE_BINARY_COPY_OP(CopyPws,
                       static_cast<Z>(d2),
                       static_cast<Z>(d2),
                       static_cast<Z>(d1)
)

DECLARE_BINARY_COPY_OP(Copy2,
                       static_cast<Z>(d2),
                       static_cast<Z>(d2),
                       static_cast<Z>(d1)
)



// BINARY_PARAM_OP evaluates params[0]*d1+d2 in the promoted/aggregate compute type (float for
// HALF/BFLOAT16 operands) rather than rounding the multiply through storage-width Z before the
// add; BINARY_OP/UNARY_OP are single-value casts with nothing to chain, so they stay bit-exact
// in Z.
// Integer storage wraps the sum and the product modulo 2^w (sd_wrapping_*); the float chain is unchanged.
DECLARE_BINARY_COPY_OP(Axpy,
                       static_cast<Z>(sd::math::sd_wrapping_add(d2 COMMA d1)),
                       [&]() {
                         using ComputeT = BinaryComputeType<X COMMA Y COMMA Z>;
                         if constexpr (std::is_integral<ComputeT>::value) {
                           return static_cast<Z>(sd::math::sd_wrapping_add(
                               sd::math::sd_wrapping_mul(static_cast<ComputeT>(params[0]) COMMA static_cast<ComputeT>(d1)) COMMA
                               static_cast<ComputeT>(d2)));
                         } else {
                           return static_cast<Z>(static_cast<ComputeT>(params[0]) * static_cast<ComputeT>(d1) + static_cast<ComputeT>(d2));
                         }
                       }(),
                       static_cast<Z>(d1)
)



DECLARE_BINARY_PARAM_OP(LstmClip,
                        [&]() {
                          X _v = static_cast<X>(d2);
                          // -_v wraps at an integer MIN (sd_wrapping_neg); a float bound negates as before.
                          if (d1 > _v) return static_cast<Z>(_v);
                          else if (d1 < sd::math::sd_wrapping_neg(_v)) return static_cast<Z>(sd::math::sd_wrapping_neg(_v));
                          else return static_cast<Z>(d1);
                        }(),
                        no_op_exec_special no_op_exec_special_cuda
)

DECLARE_BINARY_PARAM_OP(Step,
                        (d1 > static_cast<X>(d2) ? static_cast<Z>(1) : static_cast<Z>(0)),
                        no_op_exec_special_same no_op_exec_special_same_cuda
)

// d1 * (1 - d2) wraps at integer storage (sd_wrapping_*), as does the materialized sum; the float form is unchanged.
DECLARE_BINARY_PARAM_OP(SXELogitsSmoother,
                        static_cast<Z>(sd::math::sd_add_materialized(sd::math::sd_wrapping_mul(d1 COMMA sd::math::sd_wrapping_sub(static_cast<X>(1.f) COMMA static_cast<X>(d2))) COMMA static_cast<X>(0.5f) * static_cast<X>(d2))),
// no special boilerplate needed
)



DECLARE_UNARY_MATH_OP(Round, sd_round)
DECLARE_UNARY_MATH_OP(Rint, sd_rint)
DECLARE_UNARY_MATH_OP(Erf, sd_erf)
DECLARE_UNARY_MATH_OP(Erfc, sd_erfc)
DECLARE_UNARY_MATH_OP(ASin, sd_asin)
DECLARE_UNARY_MATH_OP(ACos, sd_acos)
DECLARE_UNARY_MATH_OP(ATan, sd_atan)
DECLARE_UNARY_MATH_OP(ATanh, sd_atanh)
DECLARE_UNARY_MATH_OP(ASinh, sd_asinh)
DECLARE_UNARY_MATH_OP(ACosh, sd_acosh)
DECLARE_UNARY_MATH_OP(Sinh, sd_sinh)
DECLARE_UNARY_MATH_OP(Cosh, sd_cosh)
DECLARE_UNARY_MATH_OP(Tan, sd_tan)
DECLARE_UNARY_MATH_OP(SoftSign, sd_softsign)

// Log1p - true log1p (sd_log1p: no cancellation near 0; sd_log's epsilon at x == -1)
DECLARE_UNARY_SIMPLE_OP(Log1p, sd::math::sd_log1p<X COMMA X>(d1))

// Expm1 - true expm1 (sd_expm1: no cancellation near 0; sd_exp's [-88, 88] clamp)
DECLARE_UNARY_SIMPLE_OP(Expm1, sd::math::sd_expm1<X COMMA X>(d1))

// StabilizeFP16 - conditional operation
DECLARE_UNARY_CONDITIONAL_OP(StabilizeFP16,
                             d1 <= static_cast<X>(0),
                             static_cast<X>(sd::DataTypeUtils::min<float16>()),
                             d1)
// StabilizeX - conditional operation
DECLARE_UNARY_CONDITIONAL_OP(StabilizeX,
                             d1 <= static_cast<X>(0),
                             sd::DataTypeUtils::min<X>(),
                             d1)

// SoftPlus - simple math function
DECLARE_UNARY_MATH_OP(SoftPlus, sd_softplus)

// SoftMax - complex math expression using params
DECLARE_UNARY_COMPLEX_MATH_OP(SoftMax,
                              sd::math::sd_exp<X COMMA X>(d1 - params[0]) / params[1])

// LogSoftMax - simple math expression using params
DECLARE_UNARY_SIMPLE_OP(LogSoftMax, (d1 - params[0]) - params[1])

// Sech - simple math expression (reciprocal of cosh)
DECLARE_UNARY_SIMPLE_OP(Sech, sd::math::sd_quotient<X>(static_cast<X>(1), sd::math::sd_cosh<X COMMA X>(d1)))

// Csch - simple math expression (reciprocal of sinh)
DECLARE_UNARY_SIMPLE_OP(Csch, sd::math::sd_quotient<X>(static_cast<X>(1), sd::math::sd_sinh<X COMMA X>(d1)))

// Coth - simple math expression (cosh/sinh)
DECLARE_UNARY_SIMPLE_OP(Coth, sd::math::sd_quotient<X>(sd::math::sd_cosh<X COMMA X>(d1), sd::math::sd_sinh<X COMMA X>(d1)))



DECLARE_UNARY_COMPLEX_CONDITIONAL_OP(ClipByValue,
                                     d1 > params[1], params[1],
                                     d1 < params[0], params[0],
                                     d1)
template <typename X>
class LGamma {
 public:
  no_op_exec_special_same no_op_exec_special_same_cuda
      SD_HOST_DEVICE SD_INLINE static X op(X d1, X *params) {
    return sd::math::sd_lgamma<X, X>(d1);
  }
};



template <typename X>
class SetRange {
 private:
  static SD_HOST_DEVICE SD_INLINE X op_logic(X d1, X *params) {
    auto min = params[0];
    auto max = params[1];
    if (static_cast<X>(d1) >= min && static_cast<X>(d1) <= max) return d1;
    if (min == static_cast<X>(0) && max == static_cast<X>(1)) {
      auto val = static_cast<X>(1) / (static_cast<X>(1) + sd::math::sd_exp<X, X>(-d1));
      return (sd::math::sd_floor<X, X>(val * (max - min)) + min);
    }
    return (sd::math::sd_floor<X, X>(d1 * (max - min)) + min);
  }
  static SD_HOST_DEVICE SD_INLINE X op_simd(X d1, X *params) { return op_logic(d1, params); }

 public:
  no_op_exec_special_same no_op_exec_special_same_cuda;
  static SD_HOST_DEVICE SD_INLINE X op(X d1, X *params) {
    if constexpr (simdOps::is_simd_unsupported_return_type<X>::value)
      return op_logic(d1, params);
    else
      return op_simd(d1, params);
  }
};


DECLARE_UNARY_SIMPLE_OP(Affine, params[0] * d1 + params[1])




template <typename X>
class Stabilize {
 private:
  static SD_HOST_DEVICE SD_INLINE X op_logic(X d1, X *params) {
    X k = params[0];
    if (d1 * k > static_cast<X>(SD_MAX_CUTFOFF))
      return static_cast<X>(SD_MAX_CUTFOFF) / k;
    else if (d1 * k < static_cast<X>(SD_MIN_CUTFOFF))
      return static_cast<X>(SD_MIN_CUTFOFF) / k;
    return d1;
  }
  static SD_HOST_DEVICE X op_simd(X d1, X *params) { return op_logic(d1, params); }

 public:
  no_op_exec_special_same no_op_exec_special_same_cuda;
  static SD_HOST_DEVICE SD_INLINE X op(X d1, X *params) {
    if constexpr (simdOps::is_simd_unsupported_return_type<X>::value)
      return op_logic(d1, params);
    else
      return op_simd(d1, params);
  }
};

DECLARE_UNARY_SIMPLE_OP(Ones, static_cast<X>(1.0f))



DECLARE_REDUCE3_OP_WITH_BOOL_SUPPORT(JaccardDistance,
                                     InterType num_val = static_cast<InterType>(static_cast<int>(d1) & static_cast<int>(d2)); \
                                     InterType denom_val = static_cast<InterType>(static_cast<int>(d1) | static_cast<int>(d2)); \
                                     extraParamsRef[0] += num_val; \
                                     extraParamsRef[1] += denom_val; \
                                     return static_cast<InterType>(0.0f);,
                                     InterType num_val = static_cast<InterType>(sd::math::sd_min<X>(d1 COMMA d2)); \
                                     InterType denom_val = static_cast<InterType>(sd::math::sd_max<X>(d1 COMMA d2)); \
                                     extraParamsRef[0] += num_val; \
                                     extraParamsRef[1] += denom_val; \
                                     return static_cast<InterType>(0.0f);,
                                     2,
                                     0.0f,
                                     (static_cast<InterType>(1.0f)) - (extraParamsRef[0] / extraParamsRef[1])
)


DECLARE_HAMMING_DISTANCE_OP_WITH_BOOL_SUPPORT(SimpleHammingDistance,
                                              (static_cast<int>(d1) == static_cast<int>(d2)) ? 0.0f : 1.0f,
                                              (d1 == d2) ? 0.0f : 1.0f,
                                              0.0f
)


DECLARE_REDUCE3_OP_WITH_BOOL_SUPPORT(CosineDistance,
                                     extraParamsRef[0] += static_cast<InterType>(static_cast<int>(d1) * static_cast<int>(d1)); \
                                     extraParamsRef[1] += static_cast<InterType>(static_cast<int>(d2) * static_cast<int>(d2)); \
                                     return static_cast<InterType>(static_cast<int>(d1) * static_cast<int>(d2));,
                                     extraParamsRef[0] += sd::math::sd_abs<InterType COMMA InterType>(static_cast<InterType>(d1)) * sd::math::sd_abs<InterType COMMA InterType>(static_cast<InterType>(d1)); \
                                     extraParamsRef[1] += sd::math::sd_abs<InterType COMMA InterType>(static_cast<InterType>(d2)) * sd::math::sd_abs<InterType COMMA InterType>(static_cast<InterType>(d2)); \
                                     return static_cast<InterType>(d1) * static_cast<InterType>(d2);,
                                     2,
                                     0.0f,
                                     (static_cast<InterType>(1.0f)) - (reduction / (sd::math::sd_sqrt<InterType COMMA InterType>(extraParamsRef[0]) * sd::math::sd_sqrt<InterType COMMA InterType>(extraParamsRef[1])))
)

DECLARE_DISTANCE_OP_WITH_BOOL_SUPPORT(Dot,
                                      static_cast<int>(d1) * static_cast<int>(d2),
                                      static_cast<InterType>(d1) * static_cast<InterType>(d2),
                                      0.0f,
                                      reduction
)
DECLARE_BOOLEAN_OP_WITH_TYPE_SAFETY(EqualsWithEps,
                                    sd::math::sd_eq<OperandType COMMA OperandType>(static_cast<OperandType>(d1) COMMA
                                                                                   static_cast<OperandType>(d2) COMMA eps),
                                    1.0f
)

// postProcess applies sqrt generically for every instantiation (the macro threads POST_PROCESS
// through both the plain Y-typed path and the InterType-widened path), so no hand specialization
// is needed for float/double/float16 -- every X/Y pairing, including BFLOAT16 and mixed int-in/
// float-out tuples, now gets a correctly-rooted Euclidean distance instead of the squared sum.
DECLARE_DISTANCE_OP_WITH_BOOL_SUPPORT(EuclideanDistance,
                                      static_cast<int>(d1) != static_cast<int>(d2) ? 1 : 0,
                                      (static_cast<OperandType>(d1) - static_cast<OperandType>(d2)) *
                                          (static_cast<OperandType>(d1) - static_cast<OperandType>(d2)),
                                      0.0f,
                                      sd::math::sd_sqrt<InterType COMMA InterType>(reduction)
)

DECLARE_DISTANCE_OP_WITH_BOOL_SUPPORT(ManhattanDistance,
                                      static_cast<int>(d1) != static_cast<int>(d2) ? 1 : 0,
                                      sd::math::sd_abs<OperandType COMMA OperandType>(static_cast<OperandType>(d1) -
                                                                                      static_cast<OperandType>(d2)),
                                      0.0f,
                                      reduction
)

template <typename X>
class DropOut {
 public:
  no_op_exec_special_same no_op_exec_special_same_cuda
      SD_HOST_DEVICE SD_INLINE static X op(X d1, X *params) {
    X prob = params[0];
#ifdef __CUDACC__
    X length = params[1];
   X tid = blockIdx.x * blockDim.x + threadIdx.x;
   X rnd = sd::math::sd_abs<X,X>(sd::math::sd_cos<X, X>( static_cast<X>(tid) +
                                                      static_cast<X>(length) * static_cast<X>(tid)));
#else
    X rnd = static_cast<X>(rand() / RAND_MAX);
#endif
    return rnd >= prob ? static_cast<X>(0.0f) : d1;
  }
};

template <typename X, typename Y, typename Z>
class DropOutInverted {
 public:
  no_op_exec_special no_op_exec_special_cuda
#ifdef __CUDACC__
  SD_DEVICE
#endif
          SD_HOST_DEVICE SD_INLINE Z op(X d1, Y d2, Z *params) {
    Y prob = d2;
#ifdef __CUDACC__
    X length = params[1];
   X tid = blockIdx.x * blockDim.x + threadIdx.x;
   X rnd = sd::math::sd_abs<X,X>(sd::math::sd_cos<X, X>( static_cast<X>(tid) +
                                                      static_cast<X>(length) * static_cast<X>(tid)));
#else
    X rnd = static_cast<X>(rand() / RAND_MAX);
#endif
    return rnd >= static_cast<X>(prob) ? static_cast<Z>(0.0f) : reinterpret_cast<Z>(d1 / static_cast<X>(prob));
  }
};

DECLARE_BINARY_COPY_OP(ReplaceNans,
                       sd::math::sd_isnan(d1) ? static_cast<Z>(d2) : static_cast<Z>(d1),
                       sd::math::sd_isnan(d1) ? static_cast<Z>(d2) : static_cast<Z>(d1),
                       static_cast<Z>(d1)
)




template <typename X, typename Y, typename Z>
class CompareAndReplace {
 private:
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1, Y d2, Z *params) {
    // Type guard for non-arithmetic types
    if constexpr (any_my_string_v<X, Y, Z>) {
      return static_cast<Z>(d1);  // For non-arithmetic types, just return cast of first value
    } else {
      // All the arithmetic logic is now inside the else block
      // This code is only compiled when none of X, Y, Z are string types
      // z = cond(x) ? y : x; the value-class modes read x in its source type.
      auto zd1 = static_cast<Z>(d1);
      auto zd2 = static_cast<Z>(d2);
      const int mode = static_cast<int>(conditionParam(params, 3));
      const bool holds = isValueClassCondition(mode)
                             ? valueClassHolds<X>(d1, mode)
                             : conditionHoldsAt<Z>(zd1, conditionParam(params, 0), conditionParam(params, 2), mode);
      return holds ? zd2 : zd1;
    }
  }
  
  static SD_HOST_DEVICE SD_INLINE Z op_simd(X d1, Y d2, Z *params) { 
    return op_logic(d1, d2, params); 
  }

 public:
  static SD_HOST_DEVICE SD_INLINE Z op(X d1, Y d2, Z *params) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value ||
                  simdOps::is_simd_unsupported_argument_type<Y>::value)
      return op_logic(d1, d2, params);
    else
      return op_simd(d1, d2, params);
  }
};

template <typename X, typename Y, typename Z>
class CompareAndSet {
 private:
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X dX, Y dY, Z *params) {
    // Type guard for non-arithmetic types - early return
    if constexpr (any_my_string_v<X, Y, Z>) {
      return static_cast<Z>(dX);  // For non-arithmetic types, just return cast of first value
    } else {
      // All arithmetic logic inside else block - only compiled for non-string types
      // z = cond(y) ? y : x for every mode; the value-class modes read y in its source type.
      auto d1 = static_cast<Z>(dX);
      auto d2 = static_cast<Z>(dY);
      const int mode = static_cast<int>(conditionParam(params, 3));
      const bool holds = isValueClassCondition(mode)
                             ? valueClassHolds<Y>(dY, mode)
                             : conditionHoldsAt<Z>(d2, conditionParam(params, 0), conditionParam(params, 2), mode);
      return holds ? d2 : d1;
    }
  }
  
  static SD_HOST_DEVICE SD_INLINE Z op_simd(X dX, Y dY, Z *params) { 
    return op_logic(dX, dY, params); 
  }

 public:
  static SD_HOST_DEVICE SD_INLINE Z op(X dX, Y dY, Z *params) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value ||
                  simdOps::is_simd_unsupported_argument_type<Y>::value)
      return op_logic(dX, dY, params);
    else
      return op_simd(dX, dY, params);
  }
};

template <typename X>
class CompareAndSetTransform {
 private:
  static SD_HOST_DEVICE SD_INLINE X op_logic(X d1, X *params) {
    // Type guard for non-arithmetic types - early return
    if constexpr (!std::is_arithmetic<X>::value) {
      return d1;  // For non-arithmetic types, just return the input value
    } else {
      // All arithmetic logic inside else block - only compiled for arithmetic types
      // z = cond(x) ? set : x.
      const int mode = static_cast<int>(conditionParam(params, 3));
      return conditionHoldsAt<X>(d1, conditionParam(params, 0), conditionParam(params, 2), mode)
                 ? static_cast<X>(conditionParam(params, 1))
                 : d1;
    }
  }
  
  static SD_HOST_DEVICE SD_INLINE X op_simd(X d1, X *params) { 
    return op_logic(d1, params); 
  }

 public:
  no_op_exec_special_same no_op_exec_special_same_cuda;
  
  static SD_HOST_DEVICE SD_INLINE X op(X d1, X *params) {
    if constexpr (simdOps::is_simd_unsupported_return_type<X>::value)
      return op_logic(d1, params);
    else
      return op_simd(d1, params);
  }
};












DECLARE_UNARY_SIMD_SAFE_OP(SELUDerivative,
                           return d1 > static_cast<X>(0.f)
                                  ? static_cast<X>(SELU_LAMBDA)
                                  : static_cast<X>(SELU_ALPHA) * static_cast<X>(SELU_LAMBDA) * sd::math::sd_exp<X COMMA X>(d1);
)


DECLARE_UNARY_SIMD_SAFE_OP(HardSigmoid,
                           return sd::math::sd_min<X>(
                               static_cast<X>(1) COMMA sd::math::sd_max<X>(static_cast<X>(0) COMMA (static_cast<X>(0.2f)) * d1 + static_cast<X>(0.5f)));
)

DECLARE_UNARY_SIMD_SAFE_OP(SELU,
                           return d1 > static_cast<X>(0.0f)
                                  ? static_cast<X>(SELU_LAMBDA) * static_cast<X>(d1)
                                  : static_cast<X>(SELU_LAMBDA) * (static_cast<X>(SELU_ALPHA) * sd::math::sd_expm1<X COMMA X>(d1));
)





DECLARE_UNARY_SIMD_SAFE_OP(Swish,
                           using AccT = typename AggregateType<X>::type;
                           const AccT x = static_cast<AccT>(d1);
                           // beta defaults to 1 (every existing caller passes params == nullptr,
                           // reproducing the old hardcoded-beta=1 SiLU shape exactly); a genuine
                           // beta arrives as params[0] (KernelSpecFusedMembers.cpp's "swish" tArg).
                           const AccT beta = params != nullptr ? static_cast<AccT>(params[0]) : static_cast<AccT>(1);
                           // beta=1 (SiLU) has one storage boundary, not a stored sigmoid intermediate.
                           return static_cast<X>(x * sd::math::sd_sigmoid<AccT COMMA AccT>(beta * x));
)


DECLARE_UNARY_SIMD_SAFE_OP(SwishDerivative,
                           X ex = sd::math::sd_pow<X COMMA X COMMA X>(static_cast<X>(M_E) COMMA d1);
                               X exPlusOne = ex + static_cast<X>(1.f);
                               return (ex * (d1 + ex + static_cast<X>(1.f))) / (exPlusOne * exPlusOne);
)


DECLARE_UNARY_SIMD_SAFE_OP(Mish,
                           return d1 * sd::math::sd_tanh<X COMMA X>(sd::math::sd_softplus<X COMMA X>(d1));
)

DECLARE_UNARY_SIMD_SAFE_OP(MishDerivative,
                           auto ex = sd::math::sd_exp<X COMMA X>(d1);
                               auto e2x = ex * ex;
                               auto e3x = ex * ex * ex;
                               auto base = sd::math::sd_add_materialized(2 * ex COMMA e2x) + 2;
                               return (ex * (sd::math::sd_add_materialized(4 * (d1 + 1) COMMA 4 * e2x) + e3x + ex * (4 * d1 + 6))) / (base * base);
)

DECLARE_UNARY_SIMD_SAFE_OP(GELU,
                           return d1 * sd::math::sd_sigmoid<X COMMA X>(static_cast<X>(sd::math::kernel::kFastGeluScaleF32) * d1);
)


DECLARE_UNARY_SIMD_SAFE_OP(PreciseGELU,
                           auto sp = sd::math::sd_sqrt<X COMMA X>(static_cast<X>(2) / static_cast<X>(sd::math::kernel::kPi));
                               auto xp = d1 + static_cast<X>(sd::math::kernel::kTanhGeluCubic) * sd::math::sd_pow<X COMMA X COMMA X>(d1 COMMA static_cast<X>(3));
                               return (d1 / static_cast<X>(2)) * (static_cast<X>(1) + sd::math::sd_tanh<X COMMA X>(sp * xp));
)
DECLARE_UNARY_SIMD_SAFE_OP(GELUDerivative,
                           auto x17 = static_cast<X>(sd::math::kernel::kFastGeluScaleF32) * d1;
                               auto ep = sd::math::sd_exp<X COMMA X>(x17);
                               auto one_plus_ep = static_cast<X>(1.f) + ep;
                               return (ep * (one_plus_ep + x17)) / (one_plus_ep * one_plus_ep);

)
DECLARE_UNARY_SIMD_SAFE_OP(PreciseGELUDerivative,
                           auto x79 = static_cast<X>(0.797885) * d1;
                               auto x03 = static_cast<X>(0.0356774) * d1 * d1 * d1;  // 0.0356774 * x^3 (argument cubic term)
                               auto x39 = static_cast<X>(0.398942) * d1;
                               auto x05 = static_cast<X>(0.0535161) * d1 * d1 * d1;  // 0.0535161 * x^3 (derivative cubic term)
                               auto u = sd::math::sd_add_materialized(x79 COMMA x03);
                               auto scz = sd::math::sd_sech<X COMMA X>(u);
                               return static_cast<X>(0.5) + sd::math::sd_add_materialized(x39 COMMA x05) * (scz * scz) + static_cast<X>(0.5) * sd::math::sd_tanh<X COMMA X>(u);
)

// log(sigmoid(x)) = -log1p(e^-x): log1p keeps the -e^-x tail for x > 0 that
// log(1 / (1 + e^-x)) rounded to 0, and sd_exp's clamp keeps the x < -88
// saturation. HALF/BFLOAT16 evaluate in float with one storage rounding.
DECLARE_UNARY_SIMD_SAFE_OP(LogSigmoid,
                           using AccT = typename AggregateType<X>::type;
                           const AccT x = static_cast<AccT>(d1);
                           return static_cast<X>(-sd::math::sd_log1p<AccT COMMA AccT>(sd::math::sd_exp<AccT COMMA AccT>(-x)));
)

DECLARE_UNARY_SIMD_SAFE_OP(LogSigmoidDerivative,
                           X ex = sd::math::sd_exp<X COMMA X>(d1);
                               return static_cast<X>(1.f) / (ex + static_cast<X>(1.f));
)
DECLARE_UNARY_MATH_OP(SigmoidDerivative, sd_sigmoidderivative)
DECLARE_UNARY_MATH_OP(TanhDerivative, sd_tanhderivative)
DECLARE_UNARY_MATH_OP(SinhDerivative, sd_cosh)  // sinh derivative is cosh
DECLARE_UNARY_MATH_OP(SoftSignDerivative, sd_softsignderivative)

DECLARE_MULTI_OP_SIMD_SAFE(And,
                           return d2 + d1;,
                           if (params != nullptr) {
                             auto comp = params[0];
                             return d1 != comp && d2 != comp ? static_cast<Z>(1) : static_cast<Z>(0);
                           } else {
                             auto b1 = static_cast<bool>(d1);
                             auto b2 = static_cast<bool>(d2);
                             return (b1 && b2) ? static_cast<Z>(1) : static_cast<Z>(0);
                           },
                           return d1;,
                           return static_cast<Z>(119);
)

DECLARE_UNARY_SIMD_SAFE_OP(RationalTanh,
                           auto dis = (static_cast<X>(2) / static_cast<X>(3)) * d1;
                               auto tanh = sd::math::sd_sgn<X COMMA X>(dis) *
                                           (static_cast<X>(1) -
                                            (static_cast<X>(1) / (static_cast<X>(1) + static_cast<X>(sd::math::sd_abs<X COMMA X>(dis)) +
                               dis * dis +
                               static_cast<X>(1.41645f) * sd::math::sd_pow<X COMMA X COMMA X>(dis COMMA static_cast<X>(4)))));
                               return static_cast<X>(1.7159f) * tanh;
)


DECLARE_UNARY_SIMD_SAFE_OP(RationalTanhDerivative,
                           auto dis = (static_cast<X>(2.f) / static_cast<X>(3.f)) * d1;
                               auto a = static_cast<X>(1.f) + sd::math::sd_abs<X COMMA X>(dis) + dis * dis +
                               static_cast<X>(1.41645f) * sd::math::sd_pow<X COMMA X COMMA X>(dis COMMA static_cast<X>(4));
                               auto tDeriv =
                           (static_cast<X>(1.f) + sd::math::sd_sign<X COMMA X>(dis) * sd::math::sd_add_materialized(static_cast<X>(2.f) * dis COMMA
                               static_cast<X>(4.f) * static_cast<X>(1.41645f) *
                               sd::math::sd_pow<X COMMA X COMMA X>(dis COMMA static_cast<X>(3)))) /
                           (a * a);
                               return static_cast<X>(1.7159f) * (static_cast<X>(2.f) / static_cast<X>(3.f)) * tDeriv;
)

DECLARE_UNARY_SIMD_SAFE_OP(ScaledTanh,
                           return params[0] * sd::math::sd_tanh<X COMMA X>(params[1] * d1);
)

// RectifiedTanh operation
DECLARE_UNARY_SIMD_SAFE_OP(RectifiedTanh,
                           return sd::math::sd_max<X>(static_cast<X>(0) COMMA sd::math::sd_tanh<X COMMA X>(d1));
)

// ELU operation
DECLARE_BINARY_SIMD_SAFE_OP(ELU,
                            return sd::math::sd_elu<X COMMA Z>(d1 COMMA static_cast<X>(d2));
)

// ELUDerivative operation
DECLARE_BINARY_SIMD_SAFE_OP(ELUDerivative,
                            return sd::math::sd_eluderivative<X COMMA Z>(d1 COMMA static_cast<X>(d2));
)

// RELU operation
DECLARE_BINARY_SIMD_SAFE_OP(RELU,
                            auto xt = static_cast<Z>(d1);
                                auto xf = static_cast<Z>(d2);
                                return xt < xf ? xf : xt;
)

// RELUDerivative operation
DECLARE_BINARY_SIMD_SAFE_OP(RELUDerivative,
                            auto xt = static_cast<Z>(d1);
                                auto xf = static_cast<Z>(d2);
                                return xt > xf ? static_cast<Z>(1.f) : static_cast<Z>(0.f);
)


DECLARE_BINARY_SIMD_SAFE_OP(RELU6,
                            auto relu = RELU<X COMMA Y COMMA Z>::op(d1 COMMA d2 COMMA params);
                                return relu < static_cast<Z>(6) ? relu : static_cast<Z>(6);
)

// alpha * val wraps at integer storage (sd_wrapping_mul); a float product is plain.
DECLARE_BINARY_SIMD_SAFE_OP(LeakyRELU,
                            auto val = static_cast<Z>(d1);
                                auto alpha = static_cast<Z>(d2);
                                return val < 0.0f ? sd::math::sd_wrapping_mul(alpha COMMA val) : val;
)

DECLARE_BINARY_SIMD_SAFE_OP(LeakyRELUDerivative,
                            if (d1 >= static_cast<X>(0))
                              return static_cast<Z>(1);
                            else
                              return static_cast<Z>(d2);
)

DECLARE_REDUCE_SIMD_SAFE_OP(IsNan,
                            return sd::math::sd_isnan<X>(d1) ? static_cast<Z>(1) : static_cast<Z>(0);
)
DECLARE_REDUCE_SIMD_SAFE_OP(IsPositive,
                            return d1 > (X)0.f;
)

DECLARE_REDUCE_SIMD_SAFE_OP(IsNegative,
                            return d1 < (X)0.f;
)

DECLARE_REDUCE_SIMD_SAFE_OP(IsInf,
                            return sd::math::sd_isinf<X>(d1) ? static_cast<Z>(1) : static_cast<Z>(0);
)

// IsInfOrNan operation
DECLARE_REDUCE_SIMD_SAFE_OP(IsFinite,
                            return sd::math::sd_isfin<X>(d1) ? static_cast<Z>(1) : static_cast<Z>(0);
)

DECLARE_REDUCE_SIMD_SAFE_OP(IsInfOrNan,
                            return sd::math::sd_isfin<X>(d1) ? static_cast<Z>(0) : static_cast<Z>(1);
)


DECLARE_UNARY_SIMPLE_OP(TimesOneMinus, sd::math::sd_wrapping_mul(d1 COMMA sd::math::sd_wrapping_sub(static_cast<X>(1) COMMA d1)))
DECLARE_UNARY_SIMPLE_OP(CubeDerivative, static_cast<X>(3) * d1 * d1)
DECLARE_UNARY_SIMPLE_OP(SpecialDerivative, d1 * (static_cast<X>(1.f) - d1))


// |a| + |b| for ASum, in AccT. A signed integer's |MIN| does not fit its type and a signed sum may overflow, both
// undefined: the magnitudes come from sd_magnitude (the unsigned form) and the sum runs in AccT's wrapping arithmetic
// (math/WrappingArithmetic.h), narrowing back to AccT once. That is today's two's-complement result bit for bit
// (|MIN| reads back as MIN, the sum wraps modulo 2^w). For float AccT, sd_magnitude is sd_abs and the sum is the plain
// float sum, as before. AccT is an aggregate type or a float type, never a sub-32-bit integer.
template <typename AccT, typename T>
SD_HOST_DEVICE SD_INLINE AccT asumMagnitudeSum(T a, T b) {
  using Wrapping = sd::WrappingArithmeticOf<AccT>;
  return static_cast<AccT>(static_cast<Wrapping>(sd::math::sd_magnitude(static_cast<AccT>(a))) +
                           static_cast<Wrapping>(sd::math::sd_magnitude(static_cast<AccT>(b))));
}

// ASum: the element op is |x| through sd_magnitude (|MIN| reads back as MIN); the X-typed binary forms fold in
// InterType for an integral X and in X for a float X (the arithmetic each used before); merge / update / postProcess
// fold in InterType through asumMagnitudeSum.
DECLARE_COMPLEX_ACCUMULATION_SIMD_SAFE_OP(ASum,
                                          return static_cast<X>(sd::math::sd_magnitude(d1));,
                                          return static_cast<X>(asumMagnitudeSum<std::conditional_t<std::is_integral<X>::value COMMA InterType COMMA X>>(d1 COMMA d2));,
                                          return static_cast<X>(asumMagnitudeSum<std::conditional_t<std::is_integral<X>::value COMMA InterType COMMA X>>(d1 COMMA d2));,
                                          ASUM, static_cast<X>(0),
                                          asumMagnitudeSum<InterType>(opOutput COMMA old),
                                          asumMagnitudeSum<InterType>(opOutput COMMA old),
                                          static_cast<InterType>(sd::math::sd_magnitude(static_cast<InterType>(reduction)))
)

DECLARE_SIMPLE_REDUCTION_OP(
    CountNonZero,
    ASUM,
    static_cast<Z>(0),
    (d1 == static_cast<X>(0.0f) ? static_cast<InterType>(0.0f) : static_cast<InterType>(1.0f)),
    (opOutput + old),
    (opOutput + old),
    static_cast<Z>(reduction)
)

DECLARE_SIMPLE_REDUCTION_OP(
    CountZero,
    SUM,
    static_cast<Z>(0.0f),
    (d1 == static_cast<X>(0) ? static_cast<InterType>(1) : static_cast<InterType>(0)),
    (opOutput + old),
    (opOutput + old),
    static_cast<Z>(reduction)
)

DECLARE_MIXED_ACCUMULATION_SIMD_SAFE_OP(Any,
                                        return d1;,
                                        SUM, static_cast<X>(0.0f),
                                        opOutput + old,
                                        opOutput + old,
                                        reduction > static_cast<Z>(0) ? static_cast<Z>(1) : static_cast<Z>(0)
)

DECLARE_MIXED_ACCUMULATION_SIMD_SAFE_OP(All,
                                        return d1;,
                                        SUM, static_cast<X>(1),
                                        static_cast<Z>(static_cast<bool>(opOutput) && static_cast<bool>(old) ? 1 : 0),
                                        static_cast<Z>(static_cast<bool>(opOutput) && static_cast<bool>(old) ? 1 : 0),
                                        reduction > static_cast<Z>(0) ? static_cast<Z>(1) : static_cast<Z>(0)
)

// AMean operation. |x| is taken after the widening cast: an integer input's |MIN| does not fit
// its own type (abs would wrap back to MIN), and the cast is exact before abs for float inputs.
DECLARE_ACCUMULATION_SIMD_SAFE_OP(AMean,
                                  return sd::math::sd_abs<InterType COMMA InterType>(static_cast<InterType>(d1));,
                                  ASUM, static_cast<X>(0),
                                  sd::math::sd_abs<InterType COMMA InterType>(opOutput) + sd::math::sd_abs<InterType COMMA InterType>(old),
                                  opOutput + old,
                                  static_cast<InterType>(reduction / static_cast<InterType>(n))
)

// AMax / AMin, ADR-0182. The partial keeps storedMagnitude(x) -- |x| with the sign cleared and the payload kept (for a signed integer
// the magnitude's bit pattern, |MIN| stored as MIN, which sd_magnitude reads back) -- and the element's logical position. The first
// NaN magnitude wins with its payload, then the strictly larger (AMin: smaller) magnitude, then the lowest position. Identity 0 for
// AMax (|x| >= 0); for AMin the largest magnitude: +inf for floating types, MIN (|MIN|) for signed integers, max for unsigned. Every
// real element beats the empty partial, and the empty slice still returns the identity.
DECLARE_POSITIONAL_EXTREMUM_REDUCE_OP(AMax, AMAX, static_cast<X>(0), storedMagnitude, positionalMagnitudeMaxReplaces)

DECLARE_POSITIONAL_EXTREMUM_REDUCE_OP(AMin, AMIN,
                                      (sd::math::sd_is_signed_integer<X>::value ? sd::DataTypeUtils::min<X>()
                                                                                : sd::DataTypeUtils::infinityOrMax<X>()),
                                      storedMagnitude, positionalMagnitudeMinReplaces)

// Norm1 / NormFrobenius / NormP: abs after the widening cast, as AMean.
DECLARE_ACCUMULATION_SIMD_SAFE_OP(Norm1,
                                  return sd::math::sd_abs<InterType COMMA InterType>(static_cast<InterType>(d1));,
                                  SUM, static_cast<X>(0),
                                  opOutput + old,
                                  opOutput + old,
                                  reduction
)

// A POST_PROCESS stays in InterType: postProcess_logic (op_macros_reduce.h)
// narrows its result to Z once. sd_f<InterType, Z>(reduction) would cast the
// accumulator to Z BEFORE f -- a HALF/BFLOAT16 sum rounded to storage, then f's
// result rounded again (Norm2's root was 1 ULP off the correctly rounded norm).
DECLARE_ACCUMULATION_SIMD_SAFE_OP(Norm2,
                                  auto v = static_cast<InterType>(d1);
                                  return v * v;,
                                               SUM, static_cast<X>(0),
                                               opOutput + old,
                                               opOutput + old,
                                               sd::math::sd_sqrt<InterType COMMA InterType>(reduction)
)

DECLARE_ACCUMULATION_SIMD_SAFE_OP(SquaredNorm,
                                  auto v = static_cast<InterType>(d1);
                                  return v * v;,
                                               SUM, static_cast<X>(0),
                                               opOutput + old,
                                               opOutput + old,
                                               reduction
)

DECLARE_ACCUMULATION_SIMD_SAFE_OP(NormFrobenius,
                                  auto v = sd::math::sd_abs<InterType COMMA InterType>(static_cast<InterType>(d1));
                                  return v * v;,
                                               SUM, static_cast<X>(0),
                                               opOutput + old,
                                               opOutput + old,
                                               sd::math::sd_sqrt<InterType COMMA InterType>(reduction)
)

// Integer powers need more range than the floating output: LONG_MIN cubed
// overflows float even though its p-norm fits. Keep the power, partial sums and
// final root in InterType; sd_pow computes in its result type, not its input type.
template <typename X, typename Z>
class NormP {
 public:
  using InterType = std::conditional_t<std::is_integral<X>::value, double, typename AggregateType<Z>::type>;
  no_op_exec_special_accumulation no_op_exec_special_accumulation_cuda
  static constexpr bool requiresSpecial = false;
  static constexpr functions::ReduceType reduceType = functions::ReduceType::SUM;

  static SD_HOST_DEVICE SD_INLINE InterType startingValue(const X* input) { return static_cast<InterType>(0); }

  static SD_HOST_DEVICE SD_INLINE InterType op(X d1, Z* params) {
    const auto magnitude = sd::math::sd_abs<InterType, InterType>(static_cast<InterType>(d1));
    return sd::math::sd_pow<InterType, InterType, InterType>(magnitude, static_cast<InterType>(params[0]));
  }

  static SD_HOST_DEVICE SD_INLINE InterType merge(InterType old, InterType opOutput, Z* extraParams) {
    return old + opOutput;
  }

  static SD_HOST_DEVICE SD_INLINE InterType update(InterType old, InterType opOutput, Z* extraParams) {
    return old + opOutput;
  }

  static SD_HOST_DEVICE SD_INLINE Z postProcess(InterType reduction, sd::LongType n, Z* extraParams) {
    return static_cast<Z>(sd::math::sd_pow<InterType, InterType, InterType>(
        reduction, static_cast<InterType>(1) / static_cast<InterType>(extraParams[0])));
  }
};




// max(|x|), ADR-0182: the first NaN wins (NaN-first, not NaN-skip), otherwise the largest |x|, the lowest position on a tie. The
// partial keeps the element converted to Z (today's InterType) with its logical position; the NaN test and the order run on |x| in Z,
// exactly where the old opInter converted, and postProcessInter returns the winner's |x| once. Identity 0, as before. The guarantee for a
// NaN is a sign-cleared NaN whose payload follows the X -> Z conversion (FLOAT32/FLOAT64 keep it; a half / bfloat16 / fp8 NaN is
// already the canonical NaN, ADR-0154).
DECLARE_POSITIONAL_EXTREMUM_REDUCE_FLOAT_OP(NormMax, MAX, static_cast<X>(0), positionalStoreValue,
                                            positionalMagnitudeMaxReplaces, positionalNormMaxValue)

// --- Generic Assign Template ---
template <typename X, typename Z>
class Assign {
 private:
  static SD_HOST_DEVICE SD_INLINE  Z op_logic(X d1, X *params) {
    if constexpr (std::is_same_v<X, Z>) {
      return d1; // No conversion needed
    } else if constexpr (std::is_convertible_v<X, Z>) {
      // The ADR-0154 native conversion rule: float -> integer saturates (NaN -> 0, truncate,
      // clamp); every other pair is a plain static_cast inside sd_cast. NDArray::assign/cast
      // reach this op, so a raw static_cast here made them disagree with helpers::assign and
      // every KernelSpec lane (and is undefined behaviour out of range).
      return sd::sd_cast<X, Z>(d1);
    } else {
      // This will trigger a compile error for unsupported types,
      // requiring a specialization like the ones below.
      return static_cast<Z>(d1);
    }
  }

  static SD_HOST_DEVICE SD_INLINE Z op_simd(X d1, X *params) { return op_logic(d1, params); }

 public:
  static SD_HOST_DEVICE SD_INLINE Z op(X d1, X *params) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value)
      return op_logic(d1, params);
    else
      return op_simd(d1, params);
  }
};

// --- Specialization: std::basic_string<char16_t> (UTF-16) -> std::basic_string<char> (UTF-8) ---
template <>
class Assign<std::basic_string<char16_t>, std::basic_string<char>> {
 public:
  static const bool requiresSpecial = false;
  static void execSpecial(const std::basic_string<char16_t> *dx, const sd::LongType *xShapeBuffer,
                          std::basic_string<char> *result, const sd::LongType *resultShapeBuffer,
                          std::basic_string<char16_t> *extraParams, const sd::LongType *tadShapeInfo,
                          const sd::LongType *tadOffsets) {}
#ifdef __CUDACC__
  static SD_DEVICE void execSpecialCuda(const std::basic_string<char16_t> *dx, const sd::LongType *xShapeBuffer,
                                        std::basic_string<char> *result, const sd::LongType *resultShapeBuffer,
                                        std::basic_string<char16_t> *extraParams,
                                        sd::LongType *allocationPointer,
                                        std::basic_string<char> *reductionPointer,
                                        const sd::LongType *tadShapeInfo, const sd::LongType *tadOffsets) {}
#endif

  SD_HOST_DEVICE static std::basic_string<char>
  op(const std::basic_string<char16_t>& d1, std::basic_string<char16_t> * /*params*/) {
    char temp_output_buffer[SD_STRING_ASSIGN_TEMP_BUFFER_BYTES];
    const char16_t* input_data = d1.data();
    const uint32_t input_length_char16_units = static_cast<uint32_t>(d1.length());
    sd::LongType required_bytes = sd::unicode::offsetUtf16StringInUtf8(input_data, input_length_char16_units);

    if (required_bytes > 0 && static_cast<size_t>(required_bytes) <= SD_STRING_ASSIGN_TEMP_BUFFER_BYTES) {
      void* end_ptr = sd::unicode::utf16to8Ptr(input_data, input_data + input_length_char16_units, temp_output_buffer);
      size_t bytes_written = static_cast<char*>(end_ptr) - temp_output_buffer;
      if (bytes_written == static_cast<size_t>(required_bytes)) {
        return std::basic_string<char>(temp_output_buffer, bytes_written);
      }
    }
    return std::basic_string<char>();
  }
};

// --- Specialization: std::basic_string<char> (UTF-8) -> std::basic_string<char16_t> (UTF-16) ---
template <>
class Assign<std::basic_string<char>, std::basic_string<char16_t>> {
 public:
  static const bool requiresSpecial = false;
  static void execSpecial(const std::basic_string<char> *dx, const sd::LongType *xShapeBuffer,
                          std::basic_string<char16_t> *result, const sd::LongType *resultShapeBuffer,
                          std::basic_string<char> *extraParams, const sd::LongType *tadShapeInfo,
                          const sd::LongType *tadOffsets) {}
#ifdef __CUDACC__
  static SD_DEVICE void execSpecialCuda(const std::basic_string<char> *dx, const sd::LongType *xShapeBuffer,
                                        std::basic_string<char16_t> *result, const sd::LongType *resultShapeBuffer,
                                        std::basic_string<char> *extraParams,
                                        sd::LongType *allocationPointer,
                                        std::basic_string<char16_t> *reductionPointer,
                                        const sd::LongType *tadShapeInfo, const sd::LongType *tadOffsets) {}
#endif

  SD_HOST_DEVICE static std::basic_string<char16_t>
  op(const std::basic_string<char>& d1, std::basic_string<char> * /*params*/) {
    char16_t temp_output_buffer[SD_STRING_ASSIGN_TEMP_BUFFER_BYTES / sizeof(char16_t) + 1];
    const char* input_data = d1.data();
    const uint32_t input_length_bytes = static_cast<uint32_t>(d1.length());
    sd::LongType required_bytes_for_utf16 = sd::unicode::offsetUtf8StringInUtf16(input_data, input_length_bytes);

    if (required_bytes_for_utf16 > 0 && static_cast<size_t>(required_bytes_for_utf16) < sizeof(temp_output_buffer) ) {
      void* end_ptr = sd::unicode::utf8to16Ptr(input_data, input_data + input_length_bytes, temp_output_buffer);
      size_t char16_units_written = static_cast<char16_t*>(end_ptr) - temp_output_buffer;
      if (char16_units_written * sizeof(char16_t) == static_cast<size_t>(required_bytes_for_utf16)) {
        return std::basic_string<char16_t>(temp_output_buffer, char16_units_written);
      }
    }
    return std::basic_string<char16_t>();
  }
};

// --- Specialization: std::basic_string<char32_t> (UTF-32) -> std::basic_string<char> (UTF-8) ---
template <>
class Assign<std::basic_string<char32_t>, std::basic_string<char>> {
 public:
  static const bool requiresSpecial = false;
  static void execSpecial(const std::basic_string<char32_t> *dx, const sd::LongType *xShapeBuffer,
                          std::basic_string<char> *result, const sd::LongType *resultShapeBuffer,
                          std::basic_string<char32_t> *extraParams, const sd::LongType *tadShapeInfo,
                          const sd::LongType *tadOffsets) {}
#ifdef __CUDACC__
  static SD_DEVICE void execSpecialCuda(const std::basic_string<char32_t> *dx, const sd::LongType *xShapeBuffer,
                                        std::basic_string<char> *result, const sd::LongType *resultShapeBuffer,
                                        std::basic_string<char32_t> *extraParams,
                                        sd::LongType *allocationPointer,
                                        std::basic_string<char> *reductionPointer, // Z is std::basic_string<char>
                                        const sd::LongType *tadShapeInfo, const sd::LongType *tadOffsets) {}
#endif

  SD_HOST_DEVICE static std::basic_string<char>
  op(const std::basic_string<char32_t>& d1, std::basic_string<char32_t> * /*params*/) {
    char temp_output_buffer[SD_STRING_ASSIGN_TEMP_BUFFER_BYTES];
    const char32_t* input_data = d1.data();
    const uint32_t input_length_char32_units = static_cast<uint32_t>(d1.length());
    sd::LongType required_bytes = sd::unicode::offsetUtf32StringInUtf8(input_data, input_length_char32_units);

    if (required_bytes > 0 && static_cast<size_t>(required_bytes) <= SD_STRING_ASSIGN_TEMP_BUFFER_BYTES) {
      void* end_ptr = sd::unicode::utf32to8Ptr(input_data, input_data + input_length_char32_units, temp_output_buffer);
      size_t bytes_written = static_cast<char*>(end_ptr) - temp_output_buffer;
      if (bytes_written == static_cast<size_t>(required_bytes)) {
        return std::basic_string<char>(temp_output_buffer, bytes_written);
      }
    }
    return std::basic_string<char>();
  }
};

// --- Specialization: std::basic_string<char> (UTF-8) -> std::basic_string<char32_t> (UTF-32) ---
template <>
class Assign<std::basic_string<char>, std::basic_string<char32_t>> {
 public:
  static const bool requiresSpecial = false;
  static void execSpecial(const std::basic_string<char> *dx, const sd::LongType *xShapeBuffer,
                          std::basic_string<char32_t> *result, const sd::LongType *resultShapeBuffer,
                          std::basic_string<char> *extraParams, const sd::LongType *tadShapeInfo,
                          const sd::LongType *tadOffsets) {}
#ifdef __CUDACC__
  static SD_DEVICE void execSpecialCuda(const std::basic_string<char> *dx, const sd::LongType *xShapeBuffer,
                                        std::basic_string<char32_t> *result, const sd::LongType *resultShapeBuffer,
                                        std::basic_string<char> *extraParams,
                                        sd::LongType *allocationPointer,
                                        std::basic_string<char32_t> *reductionPointer,
                                        const sd::LongType *tadShapeInfo, const sd::LongType *tadOffsets) {}
#endif

  SD_HOST_DEVICE static std::basic_string<char32_t>
  op(const std::basic_string<char>& d1, std::basic_string<char> * /*params*/) {
    char32_t temp_output_buffer[SD_STRING_ASSIGN_TEMP_BUFFER_BYTES / sizeof(char32_t) + 1];
    const char* input_data = d1.data();
    const uint32_t input_length_bytes = static_cast<uint32_t>(d1.length());
    sd::LongType required_bytes_for_utf32_data = sd::unicode::offsetUtf8StringInUtf32(input_data, input_length_bytes);

    if (required_bytes_for_utf32_data > 0 && static_cast<size_t>(required_bytes_for_utf32_data) < sizeof(temp_output_buffer) ) {
      void* end_ptr = sd::unicode::utf8to32Ptr(input_data, input_data + input_length_bytes, temp_output_buffer);
      size_t char32_units_written = static_cast<char32_t*>(end_ptr) - temp_output_buffer;
      if (char32_units_written * sizeof(char32_t) == static_cast<size_t>(required_bytes_for_utf32_data)) {
        return std::basic_string<char32_t>(temp_output_buffer, char32_units_written);
      }
    }
    return std::basic_string<char32_t>();
  }
};

// --- Identity Specializations ---
template <>
class Assign<std::basic_string<char>, std::basic_string<char>> {
 public:
  static const bool requiresSpecial = false;
  static void execSpecial(const std::basic_string<char> *dx, const sd::LongType *xShapeBuffer,
                          std::basic_string<char> *result, const sd::LongType *resultShapeBuffer,
                          std::basic_string<char> *extraParams, const sd::LongType *tadShapeInfo,
                          const sd::LongType *tadOffsets) {}
#ifdef __CUDACC__
  static SD_DEVICE void execSpecialCuda(const std::basic_string<char> *dx, const sd::LongType *xShapeBuffer,
                                        std::basic_string<char> *result, const sd::LongType *resultShapeBuffer,
                                        std::basic_string<char> *extraParams,
                                        sd::LongType *allocationPointer,
                                        std::basic_string<char> *reductionPointer,
                                        const sd::LongType *tadShapeInfo, const sd::LongType *tadOffsets) {}
#endif
  SD_HOST_DEVICE static std::basic_string<char>
  op(const std::basic_string<char>& d1, std::basic_string<char> * /*params*/) {
    return d1;
  }
};

template <typename X, typename Y, typename Z>
class LogPoissonLossFull {
 private:
  // HALF/BFLOAT16 operands compute the Stirling term and exp/multiply chain below in
  // AggregateType(promote_type3(X,Y,Z)) -- float for HALF/BFLOAT16 -- narrowing to Z (or X,
  // for the params-only overload) once at each op_logic's own return, instead of rounding
  // through storage-width Z/X between the multiply, exp, and log sub-expressions.
  using ComputeT = BinaryComputeType<X, Y, Z>;
  // Stirling term z*log(z) - z + 0.5*log(2*pi*z) of the full Poisson loss. It applies only for
  // z > 1, as in TensorFlow's log_poisson_loss(compute_full_loss=True), and is 0 for z <= 1, which
  // keeps the common z = 0 target finite instead of 0*log(0).
  // An integer ComputeT (integer storage) wraps every product, sum and difference modulo 2^w (sd_wrapping_*; the
  // logarithms truncate): z * log z, 6 * z and z * c overflow for large z. A float ComputeT is the formula as written.
  static SD_HOST_DEVICE SD_INLINE ComputeT stirling(ComputeT zz) {
    if (!(zz > static_cast<ComputeT>(1.f))) return static_cast<ComputeT>(0.f);
    if constexpr (std::is_integral<ComputeT>::value) {
      return static_cast<ComputeT>(sd::math::sd_wrapping_add(
          sd::math::sd_wrapping_sub(sd::math::sd_wrapping_mul(zz, sd::math::sd_log<ComputeT, ComputeT>(zz)), zz),
          sd::math::sd_wrapping_mul(static_cast<ComputeT>(0.5f),
                                    sd::math::sd_log<ComputeT, ComputeT>(sd::math::sd_wrapping_mul(
                                        static_cast<ComputeT>(2.0 * sd::math::kernel::kPi), zz)))));
    } else {
      return zz * sd::math::sd_log<ComputeT, ComputeT>(zz) - zz +
             static_cast<ComputeT>(0.5f) *
                 sd::math::sd_log<ComputeT, ComputeT>(static_cast<ComputeT>(2.0 * sd::math::kernel::kPi) * zz);
    }
  }
  // exp(c) - z * c + stirling(z) in ComputeT.
  static SD_HOST_DEVICE SD_INLINE auto fullLoss(ComputeT zz, ComputeT zc) {
    if constexpr (std::is_integral<ComputeT>::value) {
      return sd::math::sd_wrapping_add(
          sd::math::sd_wrapping_sub(sd::math::sd_exp<ComputeT, ComputeT>(zc), sd::math::sd_wrapping_mul(zz, zc)),
          stirling(zz));
    } else {
      return sd::math::sd_exp<ComputeT, ComputeT>(zc) - zz * zc + stirling(zz);
    }
  }
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X z, Y c) {
    return static_cast<Z>(fullLoss(static_cast<ComputeT>(z), static_cast<ComputeT>(c)));
  }
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X z, Y c, Z *params) { return op_logic(z, c); }
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X z) { return static_cast<Z>(stirling(static_cast<ComputeT>(z))); }
  static SD_HOST_DEVICE SD_INLINE X op_logic(X z, Y *params) {
    return static_cast<X>(fullLoss(static_cast<ComputeT>(z), static_cast<ComputeT>(params[0])));
  }
  static SD_HOST_DEVICE Z op_simd(X z, Y c) { return op_logic(z, c); }
  static SD_HOST_DEVICE Z op_simd(X z, Y c, Z *params) { return op_logic(z, c, params); }
  static SD_HOST_DEVICE Z op_simd(X z) { return op_logic(z); }
  static SD_HOST_DEVICE X op_simd(X z, Y *params) { return op_logic(z, params); }

 public:
  static SD_HOST_DEVICE Z op(X z, Y c) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value ||
                  simdOps::is_simd_unsupported_argument_type<Y>::value)
      return op_logic(z, c);
    else return op_simd(z, c);
  }
  static SD_HOST_DEVICE Z op(X z, Y c, Z *params) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value ||
                  simdOps::is_simd_unsupported_argument_type<Y>::value)
      return op_logic(z, c, params);
    else return op_simd(z, c, params);
  }
  static SD_HOST_DEVICE Z op(X z) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value)
      return op_logic(z);
    else return op_simd(z);
  }
  static SD_HOST_DEVICE X op(X z, Y *params) {
    if constexpr (simdOps::is_simd_unsupported_return_type<X>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value ||
                  simdOps::is_simd_unsupported_argument_type<Y>::value)
      return op_logic(z, params);
    else return op_simd(z, params);
  }
};



template <typename X>
class Celu {
 private:
  static SD_HOST_DEVICE SD_INLINE X op_logic(X d1, X *params) {
    X alpha = params[0];
    return sd::math::sd_max<X>(static_cast<X>(0), d1) +
           sd::math::sd_min<X>(static_cast<X>(0), alpha * sd::math::sd_expm1<X, X>(d1/alpha));
  }
  static SD_HOST_DEVICE X op_simd(X d1, X *params) { return op_logic(d1, params); }

 public:
  no_op_exec_special_same no_op_exec_special_same_cuda;
  static SD_HOST_DEVICE X op(X d1, X *params) {
    if constexpr (simdOps::is_simd_unsupported_return_type<X>::value)
      return op_logic(d1, params);
    else
      return op_simd(d1, params);
  }
};




// ELUAlpha - simple conditional with parameter
DECLARE_UNARY_CLIPPING_OP(ELUAlpha,
                          X alpha = params[0];
                              return d1 > static_cast<X>(0) ? d1 : alpha * sd::math::sd_expm1<X COMMA X>(d1);
)

// PReLU - simple conditional with parameter
DECLARE_UNARY_CLIPPING_OP(PReLU,
                          X alpha = params[0];
                              return d1 > static_cast<X>(0) ? d1 : alpha * d1;
)

// ThresholdedReLU - simple threshold operation
DECLARE_UNARY_CLIPPING_OP(ThresholdedReLU,
                          X theta = params[0];
                              return d1 > theta ? d1 : static_cast<X>(0);
)

#define DECLARE_INTEGER_ONLY_BINARY_OP(OP_NAME, OPERATION)                                                \
  template <typename X>                                                                                    \
  class OP_NAME {                                                                                         \
   private:                                                                                               \
    static SD_HOST_DEVICE SD_INLINE X op_logic(X d1, X d2) {                                             \
      if constexpr (std::is_integral<X>::value) {                                                        \
        return OPERATION;                                                                                \
      } else {                                                                                           \
        /* For floating point, interpret bits as integer */                                              \
        using IntType = typename std::conditional<sizeof(X) == 4, uint32_t,                              \
                        typename std::conditional<sizeof(X) == 8, uint64_t,                              \
                        typename std::conditional<sizeof(X) == 2, uint16_t, uint8_t>::type>::type>::type;\
        IntType i1, i2, iresult;                                                                         \
        std::memcpy(&i1, &d1, sizeof(X));                                                                \
        std::memcpy(&i2, &d2, sizeof(X));                                                                \
        /* Create a lambda to evaluate OPERATION with integer values */                                  \
        iresult = [&]() {                                                                                \
          auto d1 = i1;                                                                                  \
          auto d2 = i2;                                                                                  \
          return OPERATION;                                                                             \
        }();                                                                                             \
        X result;                                                                                        \
        std::memcpy(&result, &iresult, sizeof(X));                                                       \
        return result;                                                                                   \
      }                                                                                                  \
    }                                                                                                     \
    static SD_HOST_DEVICE SD_INLINE X op_logic(X d1, X d2, X *params) { return op_logic(d1, d2); }        \
    static SD_INLINE SD_HOST_DEVICE X op_simd(X d1, X d2) { return op_logic(d1, d2); }                    \
    static SD_INLINE SD_HOST_DEVICE X op_simd(X d1, X d2, X *params) { return op_logic(d1, d2, params); } \
                                                                                                          \
   public:                                                                                                \
    static SD_INLINE SD_HOST_DEVICE X op(X d1, X d2) {                                                    \
      if constexpr (simdOps::is_simd_unsupported_return_type<X>::value)                                   \
        return op_logic(d1, d2);                                                                          \
      else                                                                                                \
        return op_simd(d1, d2);                                                                           \
    }                                                                                                     \
    static SD_INLINE SD_HOST_DEVICE X op(X d1, X d2, X *params) {                                         \
      if constexpr (simdOps::is_simd_unsupported_return_type<X>::value)                                   \
        return op_logic(d1, d2, params);                                                                  \
      else                                                                                                \
        return op_simd(d1, d2, params);                                                                   \
    }                                                                                                     \
  };

// Shift semantics shared by every backend and by the KernelSpec shift_bits / rshift_bits rows
// (kspecIntegerShift): the count is read as an unsigned value of the operand's own width, so a
// negative count is a count of bits(T) or more. Such a count saturates: a left shift gives 0, and
// a right shift gives the sign fill (all ones for a negative signed value, otherwise 0). C++
// leaves those counts undefined -- x86 masks the count, PTX clamps it -- so they never reach the
// shift itself. A left shift runs in the unsigned type so that shifting into the sign bit is
// defined. BOOL operands keep the plain promoted shift.
template <typename T>
SD_HOST_DEVICE SD_INLINE T sdShiftLeft(T value, T count) {
  if constexpr (std::is_same<T, bool>::value) {
    return static_cast<T>(value << count);
  } else {
    using U = typename std::make_unsigned<T>::type;
    const U n = static_cast<U>(count);
    if (n >= static_cast<U>(sizeof(T) * 8)) return static_cast<T>(0);
    return static_cast<T>(static_cast<U>(static_cast<U>(value) << n));
  }
}

template <typename T>
SD_HOST_DEVICE SD_INLINE T sdShiftRight(T value, T count) {
  if constexpr (std::is_same<T, bool>::value) {
    return static_cast<T>(value >> count);
  } else {
    using U = typename std::make_unsigned<T>::type;
    const U n = static_cast<U>(count);
    if (n >= static_cast<U>(sizeof(T) * 8)) {
      if constexpr (std::is_signed<T>::value) return value < static_cast<T>(0) ? static_cast<T>(-1) : static_cast<T>(0);
      return static_cast<T>(0);
    }
    return static_cast<T>(value >> n);
  }
}

DECLARE_INTEGER_ONLY_BINARY_OP(ShiftLeft, sdShiftLeft(d1, d2))
DECLARE_INTEGER_ONLY_BINARY_OP(ShiftRight, sdShiftRight(d1, d2))
DECLARE_INTEGER_ONLY_BINARY_OP(IntOr, d2 | d1)
DECLARE_INTEGER_ONLY_BINARY_OP(IntAnd, d2 & d1)
DECLARE_INTEGER_ONLY_BINARY_OP(IntXor, d2 ^ d1)

#define DECLARE_INTEGER_ONLY_BINARY_TEMPLATE_OP(OP_NAME, OPERATION)                                       \
  template <typename X>                                                                                   \
  class OP_NAME {                                                                                         \
   private:                                                                                               \
    static SD_HOST_DEVICE SD_INLINE X op_logic(X d1, X d2) {                                             \
      if constexpr (std::is_integral<X>::value) {                                                        \
        return OPERATION;                                                                                \
      } else {                                                                                           \
        /* For floating point types, the template operation might not be valid */                        \
        /* This requires special handling based on the specific operation */                             \
        return static_cast<X>(0); /* Default fallback - you may need to specialize per operation */     \
      }                                                                                                  \
    }                                                                                                     \
    static SD_HOST_DEVICE SD_INLINE X op_logic(X d1, X d2, X *params) { return op_logic(d1, d2); }        \
    static SD_HOST_DEVICE SD_INLINE X op_simd(X d1, X d2) { return op_logic(d1, d2); }                    \
    static SD_HOST_DEVICE SD_INLINE X op_simd(X d1, X d2, X *params) { return op_logic(d1, d2, params); } \
                                                                                                          \
   public:                                                                                                \
    static SD_HOST_DEVICE SD_INLINE X op(X d1, X d2) {                                                    \
      if constexpr (simdOps::is_simd_unsupported_return_type<X>::value)                                   \
        return op_logic(d1, d2);                                                                          \
      else                                                                                                \
        return op_simd(d1, d2);                                                                           \
    }                                                                                                     \
    static SD_HOST_DEVICE SD_INLINE X op(X d1, X d2, X *params) {                                         \
      if constexpr (simdOps::is_simd_unsupported_return_type<X>::value)                                   \
        return op_logic(d1, d2, params);                                                                  \
      else                                                                                                \
        return op_simd(d1, d2, params);                                                                   \
    }                                                                                                     \
  };

// Then use it for cyclic shift operations:
DECLARE_INTEGER_ONLY_BINARY_TEMPLATE_OP(CyclicShiftLeft, sd::math::sd_rotl<X>(d1, d2))
DECLARE_INTEGER_ONLY_BINARY_TEMPLATE_OP(CyclicShiftRight, sd::math::sd_rotr<X>(d1, d2))


// Undefine before redefining with improved SFINAE-based constraint
#undef DECLARE_INTEGER_ONLY_BINARY_TEMPLATE_OP

#define DECLARE_INTEGER_ONLY_BINARY_TEMPLATE_OP(OP_NAME, OPERATION)                                       \
  template <typename X, typename = typename std::enable_if<std::is_integral<X>::value>::type>             \
  class OP_NAME {                                                                                         \
   private:                                                                                               \
    static SD_HOST_DEVICE SD_INLINE X op_logic(X d1, X d2) { return OPERATION; }                          \
    static SD_HOST_DEVICE SD_INLINE X op_logic(X d1, X d2, X *params) { return op_logic(d1, d2); }        \
    static SD_HOST_DEVICE SD_INLINE X op_simd(X d1, X d2) { return op_logic(d1, d2); }                    \
    static SD_HOST_DEVICE SD_INLINE X op_simd(X d1, X d2, X *params) { return op_logic(d1, d2, params); } \
                                                                                                          \
   public:                                                                                                \
    static SD_HOST_DEVICE SD_INLINE X op(X d1, X d2) {                                                    \
      if constexpr (simdOps::is_simd_unsupported_return_type<X>::value)                                   \
        return op_logic(d1, d2);                                                                          \
      else                                                                                                \
        return op_simd(d1, d2);                                                                           \
    }                                                                                                     \
    static SD_HOST_DEVICE SD_INLINE X op(X d1, X d2, X *params) {                                         \
      if constexpr (simdOps::is_simd_unsupported_return_type<X>::value)                                   \
        return op_logic(d1, d2, params);                                                                  \
      else                                                                                                \
        return op_simd(d1, d2, params);                                                                   \
    }                                                                                                     \
  };


template <typename X, typename Y, typename Z>
class Mod {
 private:
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1, Y d2) {
    // d2 (type Y) narrows to X here: a raw static_cast would be undefined
    // behaviour when Y is floating point, X is integral, and the value is
    // NaN/+-inf/out of X's range; sd_cast (types/saturating_cast.h) saturates
    // instead and is the identity for every other X/Y pairing.
    auto dx = sd::sd_cast<Y, X>(d2);
    // sd_quotient defines integer x / 0 = 0 (so x mod 0 = x) and MIN / -1 = MIN; every x mod -1
    // is 0, returned directly since MIN * -1 would overflow.
    if constexpr (std::is_integral<X>::value) {
      if constexpr (std::is_signed<X>::value) {
        if (dx == static_cast<X>(-1)) return static_cast<Z>(0);
      }
    }
    auto quotient = sd::math::sd_quotient<X>(d1, dx);
    auto f = quotient < static_cast<X>(0) ? sd::math::sd_ceil<X, X>(quotient)
                                         : sd::math::sd_floor<X, X>(quotient);
    auto r = f * dx;
    return static_cast<Z>(d1 - r);
  }
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1, Y d2, Z *params) { return op_logic(d1, d2); }
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1, Y *params) { return op_logic(d1, params[0]); }
  static SD_HOST_DEVICE Z op_simd(X d1, Y d2) { return op_logic(d1, d2); }
  static SD_HOST_DEVICE Z op_simd(X d1, Y d2, Z *params) { return op_logic(d1, d2, params); }
  static SD_HOST_DEVICE Z op_simd(X d1, Y *params) { return op_logic(d1, params); }

 public:
  static SD_HOST_DEVICE Z op(X d1, Y d2) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value ||
                  simdOps::is_simd_unsupported_argument_type<Y>::value)
      return op_logic(d1, d2);
    else return op_simd(d1, d2);
  }
  static SD_HOST_DEVICE Z op(X d1, Y d2, Z *params) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value ||
                  simdOps::is_simd_unsupported_argument_type<Y>::value)
      return op_logic(d1, d2, params);
    else return op_simd(d1, d2, params);
  }
  static SD_HOST_DEVICE Z op(X d1, Y *params) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value ||
                  simdOps::is_simd_unsupported_argument_type<Y>::value)
      return op_logic(d1, params);
    else return op_simd(d1, params);
  }
};


// TruncateMod with the operands swapped; float operands as truncateRemainder.
DECLARE_BINARY_COPY_OP(ReverseMod,
                       (truncateRemainder<Y, X, Z>(d2, d1)),
                       (truncateRemainder<Y, X, Z>(d2, d1)),
                       static_cast<Z>(d1)
)

template <typename X, typename Z>
class Epsilon {
 private:
  // |d1 - d2| over an integer X, as a value of X's unsigned type, which holds the distance
  // between any two X values. d1 - d2 in X itself does not: INT8 127 - (-1) wraps to -128,
  // whose sd_abs is -128 again and passes every tolerance; INT32/INT64 overflow; and an
  // unsigned X gives 2^n - distance whenever d1 < d2.
  template <typename T>
  static SD_HOST_DEVICE SD_INLINE typename std::make_unsigned<T>::type integerDistance(T d1, T d2) {
    using U = typename std::make_unsigned<T>::type;
    return d1 > d2 ? static_cast<U>(static_cast<U>(d1) - static_cast<U>(d2))
                   : static_cast<U>(static_cast<U>(d2) - static_cast<U>(d1));
  }
  // The integer form of both overloads below. The functors' own tolerances (SD_MIN_V, 1e-5)
  // are 0 as an integer, so without an eps only equal operands pass; a negative eps admits
  // nothing more.
  template <typename T>
  static SD_HOST_DEVICE SD_INLINE Z integerWithin(T d1, T d2, T *params) {
    if (d1 == d2) return static_cast<Z>(1);
    if (params == nullptr) return static_cast<Z>(0);
    if constexpr (std::is_signed<T>::value) {
      if (params[0] < static_cast<T>(0)) return static_cast<Z>(0);
    }
    return static_cast<Z>(integerDistance(d1, d2) <= static_cast<typename std::make_unsigned<T>::type>(params[0]));
  }
  static SD_HOST_DEVICE SD_INLINE  Z op_logic(X d1, X d2) {
    if constexpr (std::is_integral<X>::value && !std::is_same<X, bool>::value) {
      return integerWithin<X>(d1, d2, nullptr);
    } else {
      X diff = d1 - d2;
      X absDiff = sd::math::sd_abs<X,X>(diff);
      if (absDiff <= static_cast<X>(SD_MIN_V)) return static_cast<Z>(1);
      return static_cast<Z>(0);
    }
  }
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1, X d2, X *params) {
    if constexpr (std::is_integral<X>::value && !std::is_same<X, bool>::value) {
      return integerWithin<X>(d1, d2, params);
    }
    X diff = d1 - d2;
    X absDiff = sd::math::sd_abs<X,X>(diff);
    if(params != nullptr && absDiff <= static_cast<X>(params[0])) {
      return static_cast<Z>(1);
    } else if(absDiff <= static_cast<X>(1e-5)) {
      return static_cast<Z>(1);
    }
    return static_cast<Z>(0);
  }
  static SD_HOST_DEVICE SD_INLINE  Z op_logic(X d1, X *params) { return static_cast<Z>(d1); }
  static SD_HOST_DEVICE SD_INLINE  Z op_simd(X d1, X d2) { return op_logic(d1, d2); }
  static SD_HOST_DEVICE SD_INLINE  Z op_simd(X d1, X d2, X *params) { return op_logic(d1, d2, params); }
  static SD_HOST_DEVICE SD_INLINE  Z op_simd(X d1, X *params) { return op_logic(d1, params); }

 public:
  static SD_HOST_DEVICE SD_INLINE  Z op(X d1, X d2) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value)
      return op_logic(d1, d2);
    else return op_simd(d1, d2);
  }
  static SD_HOST_DEVICE SD_INLINE  Z op(X d1, X d2, X *params) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value)
      return op_logic(d1, d2, params);
    else return op_simd(d1, d2, params);
  }
  static SD_HOST_DEVICE SD_INLINE  Z op(X d1, X *params) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value)
      return op_logic(d1, params);
    else return op_simd(d1, params);
  }
};

template <typename X, typename Z>
class MatchConditionBool {
 private:
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1, X *extraParams) {
    // Null check to prevent SIGSEGV - return false (0) if extraParams is null
    if (extraParams == nullptr) {
      return static_cast<Z>(0);
    }
    const ConditionParamT<X> compare = conditionParam(extraParams, 0);
    const ConditionParamT<X> eps = conditionParam(extraParams, 1);
    auto mode = static_cast<int>(conditionParam(extraParams, 2));

    return conditionHoldsAt<X>(d1, compare, eps, mode) ? static_cast<Z>(1) : static_cast<Z>(0);
  }

  // SD_HOST_DEVICE required for NVCC to generate correct device code
  static SD_HOST_DEVICE SD_INLINE Z op_simd(X d1, X *extraParams) { return op_logic(d1, extraParams); }

 public:
  // Fix: Use explicit declarations instead of problematic macros
  no_op_exec_special no_op_exec_special_cuda;

  // Special handling for bool operations with type compatibility
  static const bool requiresSpecialAccumulation = false;

  // Primary execSpecial function with Z_TYPE* extraParams (for boolean case)
  static void execSpecial(const X *x, const sd::LongType *xShapeInfo, Z *extraParams, Z *result,
                          const sd::LongType *resultShapeInfoBuffer, sd::LongType *dimension, sd::LongType dimensionLength,
                          const sd::LongType *tadShapeInfo, const sd::LongType *tadOffset) {}

  // Template overload to handle type conversions (for cases where extraParams is sd::LongType*)
  template<typename ExtraParamsType>
  static void execSpecial(const X *x, const sd::LongType *xShapeInfo, ExtraParamsType *extraParams, Z *result,
                          const sd::LongType *resultShapeInfoBuffer, sd::LongType *dimension, sd::LongType dimensionLength,
                          const sd::LongType *tadShapeInfo, const sd::LongType *tadOffset) {
    // Handle type conversion if needed - this handles the sd::LongType* to Z* conversion
    // For most cases, this will be empty since we don't actually implement special accumulation
  }

#ifdef __CUDACC__
  static SD_INLINE SD_DEVICE void execSpecialCuda(
      const X *dx, const sd::LongType *xShapeInfo, Z *extraParams, Z *result,
      const sd::LongType *resultShapeInfo, sd::LongType *dimension, sd::LongType dimensionLength,
      Z *reductionBuffer, const sd::LongType *tadOnlyShapeInfo, const sd::LongType *tadOffsets) {}

  template<typename ExtraParamsType>
  static SD_INLINE SD_DEVICE void execSpecialCuda(
      const X *dx, const sd::LongType *xShapeInfo, ExtraParamsType *extraParams, Z *result,
      const sd::LongType *resultShapeInfo, sd::LongType *dimension, sd::LongType dimensionLength,
      Z *reductionBuffer, const sd::LongType *tadOnlyShapeInfo, const sd::LongType *tadOffsets) {}
#endif

  static SD_HOST_DEVICE SD_INLINE Z op(X d1, X *extraParams) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value)
      return op_logic(d1, extraParams);
    else
      return op_simd(d1, extraParams);
  }
};


DECLARE_MULTI_OP_SIMD_SAFE(Or,
                           return d2 + d1;,
                           if (params != nullptr) {
                             auto comp = params[0];
                             return d1 != comp || d2 != comp ? static_cast<Z>(1) : static_cast<Z>(0);
                           } else {
                             auto b1 = static_cast<bool>(d1);
                             auto b2 = static_cast<bool>(d2);
                             return b1 || b2 ? static_cast<Z>(1) : static_cast<Z>(0);
                           },
                           return d1;,
                           return static_cast<Z>(119);
)


DECLARE_XOR_SIMD_SAFE(Xor,
                      return d2 + d1;,
                      if (params != nullptr) {
                        auto comp = params[0];
                        return ((d1 == comp && d2 != comp) || (d1 != comp && d2 == comp)) ? static_cast<Z>(1) : static_cast<Z>(0);
                      } else {
                        auto b1 = static_cast<bool>(d1);
                        auto b2 = static_cast<bool>(d2);
                        return (!b1 && b2) || (b1 && !b2) ? static_cast<Z>(1) : static_cast<Z>(0);
                      },
                      return d1;
)




DECLARE_NOT_SIMD_SAFE(Not,
                      return static_cast<Z>(0);,
                      return d1 != d2 ? static_cast<Z>(1) : static_cast<Z>(0);,
                      auto b1 = static_cast<bool>(d1);
                          return !b1;
)


DECLARE_ACCUMULATION_SIMD_SAFE_OP(Variance,
                                  InterType mean = static_cast<InterType>(params[0]);
                                      InterType ret = d1 - mean;
                                      return ret * ret;,
                                  SUM, static_cast<X>(0.0f),
                                  old + opOutput,
                                  old + opOutput,
                                  static_cast<Z>(reduction / static_cast<InterType>(n - 1))
)

DECLARE_ACCUMULATION_SIMD_SAFE_OP(StandardDeviation,
                                  InterType mean = static_cast<InterType>(params[0]);
                                      InterType ret = d1 - mean;
                                      return ret * ret;,
                                  SUM, static_cast<X>(0.0f),
                                  old + opOutput,
                                  old + opOutput,
                                  sd::math::sd_sqrt<InterType COMMA InterType>(reduction / static_cast<InterType>(n - 1))
)


DECLARE_ACCUMULATION_SIMD_SAFE_OP(ShannonEntropy,
                                  return static_cast<InterType>(d1) * sd::math::sd_log2<X COMMA InterType>(d1);,
                                  SUM, static_cast<X>(0),
                                  opOutput + old,
                                  opOutput + old,
                                  -reduction
)


DECLARE_ACCUMULATION_SIMD_SAFE_OP(LogEntropy,
                                  return static_cast<InterType>(d1) * sd::math::sd_log<X COMMA InterType>(d1);,
                                  SUM, static_cast<X>(0),
                                  opOutput + old,
                                  opOutput + old,
                                  sd::math::sd_log<InterType COMMA InterType>(-reduction)
)



template <typename X, typename Z>
class IndexAbsoluteMax {
 public:
  static SD_HOST_DEVICE SD_INLINE  functions::indexreduce::IndexValue<X> op(functions::indexreduce::IndexValue<X> val,
                                                                        X *extraParams) {
    return sd::math::sd_abs<X,X>(val);
  }
  static SD_HOST_DEVICE SD_INLINE   functions::indexreduce::IndexValue<X> update(
      functions::indexreduce::IndexValue<X> &old, functions::indexreduce::IndexValue<X> &opOutput, X *extraParams) {
    // Magnitudes order in sd_magnitude's type: for signed integer storage |MIN| does not fit X, and sd_abs<X, X>
    // returned MIN there, so the largest magnitude lost every comparison. Each value keeps its magnitude's bit
    // pattern, which sd_magnitude reads back unchanged when a partial is folded again.
    const auto candidate = sd::math::sd_magnitude<X>(opOutput.value);
    const auto held = sd::math::sd_magnitude<X>(old.value);
    opOutput.value = static_cast<X>(candidate);
    old.value = static_cast<X>(held);
    // ADR-0182: the first NaN magnitude wins, then the strictly larger magnitude, then the lowest index -- the same
    // rule on CPU and CUDA and for every fold order (the CUDA-only tie arm is the rule's last clause).
    if (sd::math::sd_nanFirstMaxIndexReplaces(held, old.index, candidate, opOutput.index)) return opOutput;
    return old;
  }
  static SD_HOST_DEVICE SD_INLINE  functions::indexreduce::IndexValue<X> merge(functions::indexreduce::IndexValue<X> f1,
                                                                           functions::indexreduce::IndexValue<X> f2,
                                                                           X *extraParams) {
    if (sd::math::sd_nanFirstMaxIndexReplaces(sd::math::sd_magnitude<X>(f1.value), f1.index,
                                              sd::math::sd_magnitude<X>(f2.value), f2.index))
      return f2;
    return f1;
  }
  static SD_HOST_DEVICE SD_INLINE  functions::indexreduce::IndexValue<X> postProcess(
      functions::indexreduce::IndexValue<X> reduction, int n, int xOffset, X *dx, int incx, X *extraParams, X *result) {
    return reduction;
  }
  static SD_HOST_DEVICE SD_INLINE  X startingValue(const X *input) { return static_cast<X>(0); }
  static SD_HOST_DEVICE SD_INLINE  functions::indexreduce::IndexValue<X> startingIndexValue(const X *input) {
    functions::indexreduce::IndexValue<X> local;
    local.value = startingValue(input);
    local.index = 0;
    return local;
  }
  static SD_HOST_DEVICE SD_INLINE  functions::indexreduce::IndexValue<X> op(functions::indexreduce::IndexValue<X> d1,
                                                                        functions::indexreduce::IndexValue<X> d2,
                                                                        X *extraParams) {
    return d1;
  }
};

template <typename X, typename Z>
class IndexAbsoluteMin {
 public:
  static SD_HOST_DEVICE SD_INLINE  functions::indexreduce::IndexValue<X> op(functions::indexreduce::IndexValue<X> val,
                                                                        X *extraParams) {
    return val;
  }
  // The identity is the largest magnitude the storage holds. For a signed integer that is |MIN|, carried as MIN's own
  // bit pattern (see update); infinityOrMax<X>() is MAX there, one below it, so a vector of MIN and MAX kept index 0.
  static SD_HOST_DEVICE SD_INLINE  X startingValue(const X *input) {
    if constexpr (sd::math::sd_is_signed_integer<X>::value) {
      return sd::DataTypeUtils::min<X>();
    } else {
      return sd::DataTypeUtils::infinityOrMax<X>();
    }
  }
  static SD_HOST_DEVICE SD_INLINE  functions::indexreduce::IndexValue<X> startingIndexValue(const X *input) {
    functions::indexreduce::IndexValue<X> local;
    local.value = startingValue(input);
    local.index = 0;
    return local;
  }
  static SD_HOST_DEVICE SD_INLINE  functions::indexreduce::IndexValue<X> update(
      functions::indexreduce::IndexValue<X> &old, functions::indexreduce::IndexValue<X> &opOutput, X *extraParams) {
    // Same magnitude ordering as IndexAbsoluteMax::update: sd_abs<X, X>(MIN) is MIN, which made the largest
    // magnitude win every "smallest magnitude" comparison at signed integer storage.
    const auto candidate = sd::math::sd_magnitude<X>(opOutput.value);
    const auto held = sd::math::sd_magnitude<X>(old.value);
    opOutput.value = static_cast<X>(candidate);
    old.value = static_cast<X>(held);
    // ADR-0182: the first NaN magnitude wins, then the strictly smaller magnitude, then the lowest index.
    if (sd::math::sd_nanFirstMinIndexReplaces(held, old.index, candidate, opOutput.index)) return opOutput;
    return old;
  }
  static SD_HOST_DEVICE SD_INLINE  functions::indexreduce::IndexValue<X> merge(functions::indexreduce::IndexValue<X> f1,
                                                                           functions::indexreduce::IndexValue<X> f2,
                                                                           X *extraParams) {
    if (sd::math::sd_nanFirstMinIndexReplaces(sd::math::sd_magnitude<X>(f1.value), f1.index,
                                              sd::math::sd_magnitude<X>(f2.value), f2.index))
      return f2;
    return f1;
  }
  static SD_HOST_DEVICE SD_INLINE  functions::indexreduce::IndexValue<X> postProcess(
      functions::indexreduce::IndexValue<X> reduction, int n, int xOffset, X *dx, int incx, X *extraParams, X *result) {
    return reduction;
  }
  static  SD_HOST_DEVICE SD_INLINE  functions::indexreduce::IndexValue<X> op(functions::indexreduce::IndexValue<X> d1,
                                                                        functions::indexreduce::IndexValue<X> d2,
                                                                        X *extraParams) {
    return d1;
  }
};

template <typename X, typename Z>
class FirstIndex {
 public:
  static SD_HOST_DEVICE SD_INLINE  functions::indexreduce::IndexValue<X> op(functions::indexreduce::IndexValue<X> val,
                                                                        X *extraParams) {
    return val;
  }
  static SD_HOST_DEVICE SD_INLINE  functions::indexreduce::IndexValue<X> update(functions::indexreduce::IndexValue<X> &old,
                                                                     functions::indexreduce::IndexValue<X> &opOutput,
                                                                     X *extraParams) {
#ifdef __CUDACC__
    if (opOutput.index < 0) return old;
#endif
    auto res = MatchConditionBool<X, X>::op(opOutput.value, extraParams);
    if (res == static_cast<X>(0)) return old;
    if (old.index < 0) return opOutput;
    if (old.index > opOutput.index) return opOutput;
    return old;
  }
  static SD_HOST_DEVICE SD_INLINE  X startingValue(const X *input) { return -sd::DataTypeUtils::infinityOrMax<X>(); }
  static SD_HOST_DEVICE SD_INLINE  functions::indexreduce::IndexValue<X> startingIndexValue(const X *input) {
    functions::indexreduce::IndexValue<X> local;
    local.value = startingValue(input);
    local.index = -1;
    return local;
  }
  static SD_HOST_DEVICE SD_INLINE  functions::indexreduce::IndexValue<X> op(functions::indexreduce::IndexValue<X> d1,
                                                                        functions::indexreduce::IndexValue<X> d2,
                                                                        X *extraParams) {
    return d1;
  }
  static SD_HOST_DEVICE SD_INLINE  functions::indexreduce::IndexValue<X> merge(functions::indexreduce::IndexValue<X> f1,
                                                                           functions::indexreduce::IndexValue<X> f2,
                                                                           X *extraParams) {
    if (f1.index > f2.index) return f2;
    return f1;
  }
  static SD_HOST_DEVICE SD_INLINE functions::indexreduce::IndexValue<X> postProcess(
      functions::indexreduce::IndexValue<X> reduction, int n, int xOffset, X *dx, int incx, X *extraParams, X *result) {
    return reduction;
  }
};


template <typename X, typename Z>
class LastIndex {
 public:
  static SD_HOST_DEVICE SD_INLINE functions::indexreduce::IndexValue<X> op(functions::indexreduce::IndexValue<X> val,
                                                                        X *extraParams) {
    return val;
  }
  static SD_HOST_DEVICE SD_INLINE  functions::indexreduce::IndexValue<X> update(functions::indexreduce::IndexValue<X> &old,
                                                                     functions::indexreduce::IndexValue<X> &opOutput,
                                                                     X *extraParams) {
#ifdef __CUDACC__
    if (opOutput.index < 0) return old;
#endif
    auto res = MatchConditionBool<X, X>::op(opOutput.value, extraParams);
    if (res == static_cast<X>(0)) return old;
    if (old.index < 0) return opOutput;
    if (old.index < opOutput.index) return opOutput;
    return old;
  }
  static SD_HOST_DEVICE SD_INLINE X startingValue(const X *input) { return -sd::DataTypeUtils::infinityOrMax<X>(); }
  static SD_HOST_DEVICE SD_INLINE functions::indexreduce::IndexValue<X> startingIndexValue(const X *input) {
    functions::indexreduce::IndexValue<X> local;
    local.value = startingValue(input);
    local.index = -1;
    return local;
  }
  static SD_HOST_DEVICE SD_INLINE functions::indexreduce::IndexValue<X> op(functions::indexreduce::IndexValue<X> d1,
                                                                        functions::indexreduce::IndexValue<X> d2,
                                                                        X *extraParams) {
    return d1;
  }
  static SD_HOST_DEVICE SD_INLINE functions::indexreduce::IndexValue<X> merge(functions::indexreduce::IndexValue<X> f1,
                                                                           functions::indexreduce::IndexValue<X> f2,
                                                                           X *extraParams) {
    if (f1.index < f2.index) return f2;
    return f1;
  }
  static SD_HOST_DEVICE SD_INLINE functions::indexreduce::IndexValue<X> postProcess(
      functions::indexreduce::IndexValue<X> reduction, int n, int xOffset, X *dx, int incx, X *extraParams, X *result) {
    return reduction;
  }
};

DECLARE_ACCUMULATION_SIMD_SAFE_OP(Entropy,
                                  return static_cast<InterType>(d1) * sd::math::sd_log<X COMMA InterType>(d1);,
                                  SUM, static_cast<X>(0),
                                  opOutput + old,
                                  opOutput + old,
                                  static_cast<Z>(-reduction)
)


template <typename X, typename Z>
class SummaryStatsVariance {
 public:
  static SD_HOST_DEVICE SD_INLINE Z getValue(const bool biasCorrected, functions::summarystats::SummaryStatsData<X> val) {
    if (biasCorrected) {
      Z ret = static_cast<Z>(val.varianceBiasCorrected());
      if (ret < static_cast<Z>(0.0f)) return static_cast<Z>(val.variance());
      return ret;
    }
    return static_cast<Z>(val.variance());
  }
  static SD_HOST_DEVICE SD_INLINE functions::summarystats::SummaryStatsData<X> op(
      functions::summarystats::SummaryStatsData<X> d1, Z *extraParams) {
    return d1;
  }
};

template <typename X, typename Z>
class SummaryStatsStandardDeviation {
 public:
  static SD_HOST_DEVICE SD_INLINE Z getValue(const bool biasCorrected, functions::summarystats::SummaryStatsData<X> val) {
    if (biasCorrected) {
      auto ret = static_cast<Z>(val.varianceBiasCorrected());
      if (ret < static_cast<Z>(0.0f))
        return sd::math::sd_sqrt<double, Z>(val.variance());
      else
        return sd::math::sd_sqrt<double, Z>(ret);
    }
    return sd::math::sd_sqrt<double, Z>(val.variance());
  }
  static SD_HOST_DEVICE SD_INLINE functions::summarystats::SummaryStatsData<X> op(
      functions::summarystats::SummaryStatsData<X> d1, Z *extraParams) {
    return d1;
  }
};

// =============================================================================
// MISSING ADDITIONAL UNARY OPERATIONS
// =============================================================================

DECLARE_UNARY_SIMD_SAFE_OP(Sqr,
                           return sd::math::sd_pow<X COMMA X COMMA X>(d1 COMMA static_cast<X>(2));
)

DECLARE_UNARY_MATH_OP_XZ(Sqrt, sd_sqrt)

// For RSqrt, use the complex math version:
DECLARE_UNARY_COMPLEX_MATH_OP_XZ(RSqrt,
                                 static_cast<Z>(1.0) / static_cast<Z>(sd::math::sd_sqrt<X, Z>(d1)))



DECLARE_BINARY_COPY_OP(RelativeError,
                       static_cast<Z>(sd::math::sd_re<X>(d1, static_cast<X>(d2))),
                       static_cast<Z>(sd::math::sd_re<X>(d1, static_cast<X>(d2))),
                       static_cast<Z>(0)
)



template <typename X, typename Y, typename Z>
class BinaryRelativeError {
 private:
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1, Y d2, Z *params) {
    // Type guard for non-arithmetic types
    if constexpr (any_my_string_v<X, Y, Z>) {
      return static_cast<Z>(d1);  // For non-arithmetic types, just return cast of first value
    } else {
      // All arithmetic operations inside else block
      X threshold = static_cast<X>(params[0]);
      return sd::math::sd_re<X>(d1, static_cast<X>(d2)) > threshold ? static_cast<Z>(1) : static_cast<Z>(0);
    }
  }
  
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1) { 
    // Type guard for non-arithmetic types
    if constexpr (any_my_string_v<X, Z>) {
      return static_cast<Z>(d1);  // For non-arithmetic types, just return cast of first value
    } else {
      return static_cast<Z>(0);
    }
  }
  
  SD_HOST_DEVICE SD_INLINE static Z op_simd(X d1, Y d2, Z *params) { 
    return op_logic(d1, d2, params); 
  }
  
  SD_HOST_DEVICE SD_INLINE static Z op_simd(X d1) { 
    return op_logic(d1); 
  }

 public:
  no_op_exec_special no_op_exec_special_cuda
  
  static SD_HOST_DEVICE Z op(X d1, Y d2, Z *params) {
    if constexpr (any_my_string_v<X, Y, Z> ||
                  simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value ||
                  simdOps::is_simd_unsupported_argument_type<Y>::value)
      return op_logic(d1, d2, params);
    else 
      return op_simd(d1, d2, params);
  }
  
  static SD_HOST_DEVICE Z op(X d1) {
    if constexpr (any_my_string_v<X, Z> ||
                  simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value)
      return op_logic(d1);
    else 
      return op_simd(d1);
  }
};


// BinaryRelativeError - Custom conditional logic, manual implementation needed
template <typename X, typename Y, typename Z>
class BinaryMinimumAbsoluteRelativeError {
 private:
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1, X *params) {
    // Type guard for non-arithmetic types
    if constexpr (any_my_string_v<X, Z>) {
      return static_cast<Z>(d1);  // For non-arithmetic types, just return cast of first value
    } else {
      // All arithmetic operations inside else block
      X d2 = params[0];
      X thresholdRelative = params[1];
      X thresholdAbsolute = params[2];
      return sd::math::sd_re<X>(d1, d2) > thresholdRelative
             ? (sd::math::sd_abs<X,X>(sd::math::sd_wrapping_sub(d1, static_cast<X>(d2))) < thresholdAbsolute ? static_cast<Z>(0)
                                                                                   : static_cast<Z>(1))
             : static_cast<Z>(0);
    }
  }
  
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1, Y d2, Z *params) {
    // Type guard for non-arithmetic types
    if constexpr (any_my_string_v<X, Y, Z>) {
      return static_cast<Z>(d1);  // For non-arithmetic types, just return cast of first value
    } else {
      // All arithmetic operations inside else block
      X thresholdRelative = static_cast<X>(params[0]);
      X thresholdAbsolute = static_cast<X>(params[1]);
      return sd::math::sd_re<X>(d1, static_cast<X>(d2)) > thresholdRelative
             ? (sd::math::sd_abs<X,X>(sd::math::sd_wrapping_sub(d1, static_cast<X>(d2))) < thresholdAbsolute ? static_cast<Z>(0)
                                                                                   : static_cast<Z>(1))
             : static_cast<Z>(0);
    }
  }
  
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1) { 
    // Type guard for non-arithmetic types
    if constexpr (any_my_string_v<X, Z>) {
      return static_cast<Z>(d1);  // For non-arithmetic types, just return cast of first value
    } else {
      return static_cast<Z>(0);
    }
  }
  
  SD_HOST_DEVICE SD_INLINE static Z op_simd(X d1, X *params) { 
    return op_logic(d1, params); 
  }
  
  SD_HOST_DEVICE SD_INLINE static Z op_simd(X d1, Y d2, Z *params) { 
    return op_logic(d1, d2, params); 
  }
  
  SD_HOST_DEVICE SD_INLINE static Z op_simd(X d1) { 
    return op_logic(d1); 
  }
  
 public:
  no_op_exec_special no_op_exec_special_cuda
  
  static SD_HOST_DEVICE SD_INLINE Z op(X d1, X *params) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value)
      return op_logic(d1, params);
    else 
      return op_simd(d1, params);
  }
  
  static SD_HOST_DEVICE SD_INLINE Z op(X d1, Y d2, Z *params) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value ||
                  simdOps::is_simd_unsupported_argument_type<Y>::value)
      return op_logic(d1, d2, params);
    else 
      return op_simd(d1, d2, params);
  }
  
  static SD_HOST_DEVICE SD_INLINE Z op(X d1) {
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||
                  simdOps::is_simd_unsupported_argument_type<X>::value)
      return op_logic(d1);
    else 
      return op_simd(d1);
  }
};



// =============================================================================
// REDUCE OPERATIONS
// =============================================================================

DECLARE_REDUCE_OP(Sum, SUM, static_cast<X>(0.0f), opOutput + old, opOutput + old, reduction)
DECLARE_REDUCE_OP(Prod, PRODUCT, static_cast<X>(1), opOutput * old, opOutput * old, reduction)
// infinityOrMax: a float16/bfloat16 identity of -max would beat a -inf element; for float/double
// infinityOrMax resolves to true infinity, so -infinityOrMax<X>() is -inf there too. For integer
// X, infinityOrMax<X>() falls back to max<X>(): negating it wraps for unsigned X (uint8: -255 ->
// 1) and is off-by-one for signed X (-max == min+1). Use the true lowest representable value,
// DataTypeUtils::min<X>(), for every integer X instead.
// Max / Min, ADR-0182 (NaN-first). Each partial is (value in AggregateType<X>, logical position); the fold keeps the first NaN with
// its exact bits (FLOAT32/FLOAT64; a half / bfloat16 / fp8 NaN is the type's canonical NaN, ADR-0154), otherwise the strictly better
// value, and on a tie (-0 vs +0 included) the lowest position, so the result is the element IndexMax / IndexMin points at,
// independent of thread, chunk and block (op_macros_reduce.h). The empty slice still returns the identity above.
DECLARE_POSITIONAL_EXTREMUM_REDUCE_OP(Max, MAX,
                                      (std::is_integral<X>::value ? sd::DataTypeUtils::min<X>()
                                                                   : -sd::DataTypeUtils::infinityOrMax<X>()),
                                      positionalStoreValue, positionalMaxReplaces)
DECLARE_POSITIONAL_EXTREMUM_REDUCE_OP(Min, MIN, sd::DataTypeUtils::infinityOrMax<X>(),
                                      positionalStoreValue, positionalMinReplaces)

DECLARE_ACCUMULATION_SIMD_SAFE_OP(Mean,
                                  return static_cast<InterType>(d1);,
                                  SUM,
                                  static_cast<X>(0),
                                  old + opOutput,
                                  old + opOutput,
                                  reduction / static_cast<InterType>(n)
)

// =============================================================================
// INDEX REDUCE OPERATIONS
// =============================================================================

// Test the value domain without std::is_unsigned: custom floating types need not have constexpr constructors.
// Same off-by-one concern as Max above: for a signed integer X, -infinityOrMax<X>() is
// min<X>()+1, not the true lowest value. Fall through to DataTypeUtils::min<X>() for signed
// integers; the unsigned case is already handled by the static_cast<X>(-1) > static_cast<X>(0)
// branch above, and the floating-point case keeps the existing -infinityOrMax<X>() (true -inf,
// including on float16/bfloat16 -- see DataTypeUtils::infinityOrMax) identity.
// ADR-0182: the first NaN wins, then the strictly larger (Min: smaller) value, then the lowest index; one comparator
// for the update and the merge, so no fold order matters. The seeds are phantom elements at index 0 that no real
// element loses to (a NaN or a better value replaces them, an equal value keeps index 0).
DECLARE_INDEX_REDUCE_OP(IndexMax,
                        (static_cast<X>(-1) > static_cast<X>(0)
                             ? static_cast<X>(0)
                             : (std::is_integral<X>::value ? sd::DataTypeUtils::min<X>()
                                                            : -sd::DataTypeUtils::infinityOrMax<X>())),
                        sd::math::sd_nanFirstMaxIndexReplaces(old.value, old.index, opOutput.value, opOutput.index),
                        sd::math::sd_nanFirstMaxIndexReplaces(f1.value, f1.index, f2.value, f2.index))
DECLARE_INDEX_REDUCE_OP(IndexMin, sd::DataTypeUtils::infinityOrMax<X>(),
                        sd::math::sd_nanFirstMinIndexReplaces(old.value, old.index, opOutput.value, opOutput.index),
                        sd::math::sd_nanFirstMinIndexReplaces(f1.value, f1.index, f2.value, f2.index))


// exp(c) - z * c in ComputeT (BinaryComputeType). An integer ComputeT (integer storage) wraps the product and the
// difference modulo 2^w (sd_wrapping_*); a float ComputeT is the expression as written.
template <typename ComputeT, typename Y>
SD_HOST_DEVICE SD_INLINE auto logPoissonLossValue(ComputeT z, Y c) {
  if constexpr (std::is_integral<ComputeT>::value) {
    return sd::math::sd_wrapping_sub(sd::math::sd_exp<Y, ComputeT>(c),
                                     sd::math::sd_wrapping_mul(z, static_cast<ComputeT>(c)));
  } else {
    return sd::math::sd_exp<Y, ComputeT>(c) - z * static_cast<ComputeT>(c);
  }
}

// exp(c) - z * c in BinaryComputeType, narrowed to Z once, as LogPoissonLossFull.
DECLARE_BINARY_COPY_OP(LogPoissonLoss,
                       static_cast<Z>(logPoissonLossValue<BinaryComputeType<X COMMA Y COMMA Z> COMMA Y>(
                           static_cast<BinaryComputeType<X COMMA Y COMMA Z>>(d1) COMMA d2)),
                       static_cast<Z>(logPoissonLossValue<BinaryComputeType<X COMMA Y COMMA Z> COMMA Y>(
                           static_cast<BinaryComputeType<X COMMA Y COMMA Z>>(d1) COMMA d2)),
                       static_cast<Z>(d1)
)



// LogicalNot is !(x && y) on the operands' integer values. An integer operand is tested in
// its own type: (int)x cuts a 64-bit operand to its low 32 bits, so 2^32 read as zero. A float
// operand converts to int only inside int's range, so it is truncated in double instead, as
// truncateDivide: trunc(x) != 0 is (int)x != 0 wherever the conversion is defined, and
// elsewhere the IEEE value of the same test, so NaN and the infinities are nonzero.
template <typename X>
SD_HOST_DEVICE SD_INLINE bool truncatesNonZero(X x) {
  if constexpr (std::is_floating_point<X>::value) {
    return trunc(static_cast<double>(x)) != 0.0;
  } else if constexpr (std::is_integral<X>::value) {
    return x != static_cast<X>(0);
  } else {
    return static_cast<int>(x) != 0;
  }
}

DECLARE_BINARY_COPY_OP(LogicalNot,
                       static_cast<Z>(!(truncatesNonZero(d1) && truncatesNonZero(d2))),
                       static_cast<Z>(!(truncatesNonZero(d1) && truncatesNonZero(d2))),
                       static_cast<Z>(d1)
)

// LogicalXor / LogicalAnd / LogicalOr are bitwise ops on (int)x, which has no float form, so a
// float operand converts as CUDA's and ARM's conversions do: truncated, saturated to int's
// range, and NaN as 0.
template <typename X>
SD_HOST_DEVICE SD_INLINE int saturatedInt(X x) {
  if constexpr (std::is_floating_point<X>::value) {
    const double v = static_cast<double>(x);
    if (v != v) return 0;
    if (v <= -2147483648.0) return -2147483647 - 1;
    if (v >= 2147483647.0) return 2147483647;
    return static_cast<int>(v);
  } else {
    return static_cast<int>(x);
  }
}

// The operand of a bitwise Logical op. An integer operand is itself: the usual promotions give
// an 8/16-bit or bool operand int's width and leave a 32- or 64-bit one whole, where (int)x cut
// a 64-bit operand to its low 32 bits and sign-extended the result (INT64 2^31 & 2^31 came out
// as -2^31). Every other operand is saturatedInt, as before.
template <typename X>
SD_HOST_DEVICE SD_INLINE auto bitwiseOperand(X x) {
  if constexpr (std::is_integral<X>::value) {
    return x;
  } else {
    return saturatedInt(x);
  }
}

// LogicalXor - bitwise XOR logic
DECLARE_BINARY_COPY_OP(LogicalXor,
                       static_cast<Z>((bitwiseOperand(d1) | bitwiseOperand(d2)) & ~(bitwiseOperand(d1) & bitwiseOperand(d2))),
                       static_cast<Z>((bitwiseOperand(d1) | bitwiseOperand(d2)) & ~(bitwiseOperand(d1) & bitwiseOperand(d2))),
                       static_cast<Z>(d1)
)

// LogicalAnd - bitwise AND logic
DECLARE_BINARY_COPY_OP(LogicalAnd,
                       static_cast<Z>(bitwiseOperand(d1) & bitwiseOperand(d2)),
                       static_cast<Z>(bitwiseOperand(d1) & bitwiseOperand(d2)),
                       static_cast<Z>(d1)
)

// LogicalOr - bitwise OR logic
DECLARE_BINARY_COPY_OP(LogicalOr,
                       static_cast<Z>(bitwiseOperand(d1) | bitwiseOperand(d2)),
                       static_cast<Z>(bitwiseOperand(d1) | bitwiseOperand(d2)),
                       static_cast<Z>(d1)
)
template <typename X, typename Z>
class MatchCondition {
 private:
  // compare / eps at ConditionParamT<X>: FLOAT32 over BOOL storage (conditionParam), X otherwise.
  static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1, ConditionParamT<X> compare, ConditionParamT<X> eps, int mode) {
    return static_cast<Z>(conditionHoldsAt<X>(d1, compare, eps, mode) ? 1 : 0);
  }

 public:
  static const bool requiresSpecialAccumulation = false;

  using InterType = typename AggregateType<Z>::type;

  // execSpecial signatures - matches what reduce_long.hpp expects
  static void execSpecial(const X *x, const sd::LongType *xShapeInfo, sd::LongType *extraParams, Z *result,
                          const sd::LongType *resultShapeInfoBuffer, sd::LongType *dimension, sd::LongType dimensionLength,
                          const sd::LongType *tadShapeInfo, const sd::LongType *tadOffset) {}

#ifdef __CUDACC__
  static SD_INLINE SD_DEVICE void execSpecialCuda(
      const X *dx, const sd::LongType *xShapeInfo, sd::LongType *extraParams, Z *result,
      const sd::LongType *resultShapeInfo, sd::LongType *dimension, sd::LongType dimensionLength,
      Z *reductionBuffer, const sd::LongType *tadOnlyShapeInfo, const sd::LongType *tadOffsets) {}
#endif

  // Core reduction operation methods - these use X* parameters for reduce_long
  SD_HOST_DEVICE SD_INLINE static Z startingValue(const X* input) { return static_cast<Z>(0); }
  SD_HOST_DEVICE SD_INLINE static InterType merge(InterType old, InterType opOutput, X* extraParams) { return old + opOutput; }
  SD_HOST_DEVICE SD_INLINE static InterType update(InterType old, InterType opOutput, X* extraParams) { return old + opOutput; }
  SD_HOST_DEVICE SD_INLINE static Z postProcess(InterType reduction, sd::LongType n, X* extraParams) { return static_cast<Z>(reduction); }

  // Core op methods - these use X* parameters for reduce_long to preserve comparison value types
  static SD_HOST_DEVICE SD_INLINE InterType op(X d1, X* extraParams) {
    if (extraParams == nullptr) return static_cast<InterType>(0);
    const ConditionParamT<X> compare = conditionParam(extraParams, 0);
    const ConditionParamT<X> eps = conditionParam(extraParams, 1);
    auto mode = static_cast<int>(conditionParam(extraParams, 2));
    return static_cast<InterType>(op_logic(d1, compare, eps, mode));
  }

  static SD_HOST_DEVICE SD_INLINE InterType op(X d1, X d2, X* extraParams) {
    if (extraParams == nullptr) {
      // If no extraParams, use d2 as compare value, default eps=0, mode=0 (equals)
      return static_cast<InterType>(op_logic(d1, d2, static_cast<X>(0), 0));
    }

    // Use d2 as comparison value, extraParams for eps and mode
    const ConditionParamT<X> compare = static_cast<ConditionParamT<X>>(d2);
    const ConditionParamT<X> eps = conditionParam(extraParams, 0);
    auto mode = static_cast<int>(conditionParam(extraParams, 1));
    return static_cast<InterType>(op_logic(d1, compare, eps, mode));
  }

  static SD_HOST_DEVICE SD_INLINE InterType op(X d1, X d2) {
    // Default: compare d1 to d2 with eps=0 and mode=0 (equals)
    return static_cast<InterType>(op_logic(d1, d2, static_cast<X>(0), 0));
  }

  // *** TEMPLATE OVERLOADS FOR DIFFERENT PARAMETER TYPES ***

  // Template overloads for X* parameters - only when X != Z
  template<typename ParamType>
  static SD_HOST_DEVICE SD_INLINE
      typename std::enable_if<std::is_same_v<ParamType, X> && !std::is_same_v<X, Z>, InterType>::type
      op(X d1, ParamType* extraParams) {
    if (extraParams == nullptr) return static_cast<InterType>(0);
    const ConditionParamT<X> compare = conditionParam(extraParams, 0);
    const ConditionParamT<X> eps = conditionParam(extraParams, 1);
    auto mode = static_cast<int>(conditionParam(extraParams, 2));
    return static_cast<InterType>(op_logic(d1, compare, eps, mode));
  }

  template<typename ParamType>
  static SD_HOST_DEVICE SD_INLINE
      typename std::enable_if<std::is_same_v<ParamType, X> && !std::is_same_v<ParamType, Z>, InterType>::type
      op(X d1, X d2, ParamType* extraParams) {
    if (extraParams == nullptr) {
      return static_cast<InterType>(op_logic(d1, d2, static_cast<X>(0), 0));
    }
    const ConditionParamT<X> compare = static_cast<ConditionParamT<X>>(d2);
    const ConditionParamT<X> eps = conditionParam(extraParams, 0);
    auto mode = static_cast<int>(conditionParam(extraParams, 1));
    return static_cast<InterType>(op_logic(d1, compare, eps, mode));
  }

  template<typename ParamType>
  static SD_HOST_DEVICE SD_INLINE
      typename std::enable_if<std::is_same_v<ParamType, X> && !std::is_same_v<ParamType, Z>, InterType>::type
      merge(InterType old, InterType opOutput, ParamType* extraParams) {
    return old + opOutput;
  }

  template<typename ParamType>
  static SD_HOST_DEVICE SD_INLINE
      typename std::enable_if<std::is_same_v<ParamType, X> && !std::is_same_v<ParamType, Z>, InterType>::type
      update(InterType old, InterType opOutput, ParamType* extraParams) {
    return old + opOutput;
  }

  template<typename ParamType>
  static SD_HOST_DEVICE SD_INLINE
      typename std::enable_if<std::is_same_v<ParamType, X> && !std::is_same_v<ParamType, Z>, Z>::type
      postProcess(InterType reduction, sd::LongType n, ParamType* extraParams) {
    return static_cast<Z>(reduction);
  }

  // Template overloads for sd::LongType* parameters
  template<typename ParamType>
  static SD_HOST_DEVICE SD_INLINE
      typename std::enable_if<std::is_same_v<ParamType, sd::LongType> && !std::is_same_v<ParamType, X> && !std::is_same_v<ParamType, Z>, InterType>::type
      op(X d1, ParamType* extraParams) {
    if (extraParams == nullptr) return static_cast<InterType>(0);
    const ConditionParamT<X> compare = static_cast<ConditionParamT<X>>(extraParams[0]);
    const ConditionParamT<X> eps = static_cast<ConditionParamT<X>>(extraParams[1]);
    auto mode = static_cast<int>(extraParams[2]);
    return static_cast<InterType>(op_logic(d1, compare, eps, mode));
  }

  template<typename ParamType>
  static SD_HOST_DEVICE SD_INLINE
      typename std::enable_if<std::is_same_v<ParamType, sd::LongType> && !std::is_same_v<ParamType, X> && !std::is_same_v<ParamType, Z>, InterType>::type
      op(X d1, X d2, ParamType* extraParams) {
    if (extraParams == nullptr) {
      return static_cast<InterType>(op_logic(d1, d2, static_cast<X>(0), 0));
    }
    const ConditionParamT<X> compare = static_cast<ConditionParamT<X>>(d2);
    const ConditionParamT<X> eps = static_cast<ConditionParamT<X>>(extraParams[0]);
    auto mode = static_cast<int>(extraParams[1]);
    return static_cast<InterType>(op_logic(d1, compare, eps, mode));
  }

  template<typename ParamType>
  static SD_HOST_DEVICE SD_INLINE
      typename std::enable_if<std::is_same_v<ParamType, sd::LongType> && !std::is_same_v<ParamType, X> && !std::is_same_v<ParamType, Z>, InterType>::type
      merge(InterType old, InterType opOutput, ParamType* extraParams) {
    return old + opOutput;
  }

  template<typename ParamType>
  static SD_HOST_DEVICE SD_INLINE
      typename std::enable_if<std::is_same_v<ParamType, sd::LongType> && !std::is_same_v<ParamType, X> && !std::is_same_v<ParamType, Z>, InterType>::type
      update(InterType old, InterType opOutput, ParamType* extraParams) {
    return old + opOutput;
  }

  template<typename ParamType>
  static SD_HOST_DEVICE SD_INLINE
      typename std::enable_if<std::is_same_v<ParamType, sd::LongType> && !std::is_same_v<ParamType, X> && !std::is_same_v<ParamType, Z>, Z>::type
      postProcess(InterType reduction, sd::LongType n, ParamType* extraParams) {
    return static_cast<Z>(reduction);
  }

  // Template overloads for float* parameters (for cases like bfloat16/bfloat16 with float* extraParams)
  template<typename ParamType>
  static SD_HOST_DEVICE SD_INLINE
      typename std::enable_if<std::is_floating_point_v<ParamType> && !std::is_same_v<ParamType, X> && !std::is_same_v<ParamType, Z>, InterType>::type
      op(X d1, ParamType* extraParams) {
    if (extraParams == nullptr) return static_cast<InterType>(0);
    const ConditionParamT<X> compare = static_cast<ConditionParamT<X>>(extraParams[0]);
    const ConditionParamT<X> eps = static_cast<ConditionParamT<X>>(extraParams[1]);
    auto mode = static_cast<int>(extraParams[2]);
    return static_cast<InterType>(op_logic(d1, compare, eps, mode));
  }

  template<typename ParamType>
  static SD_HOST_DEVICE SD_INLINE
      typename std::enable_if<std::is_floating_point_v<ParamType> && !std::is_same_v<ParamType, X> && !std::is_same_v<ParamType, Z>, InterType>::type
      op(X d1, X d2, ParamType* extraParams) {
    if (extraParams == nullptr) {
      return static_cast<InterType>(op_logic(d1, d2, static_cast<X>(0), 0));
    }
    const ConditionParamT<X> compare = static_cast<ConditionParamT<X>>(d2);
    const ConditionParamT<X> eps = static_cast<ConditionParamT<X>>(extraParams[0]);
    auto mode = static_cast<int>(extraParams[1]);
    return static_cast<InterType>(op_logic(d1, compare, eps, mode));
  }

  template<typename ParamType>
  static SD_HOST_DEVICE SD_INLINE
      typename std::enable_if<std::is_floating_point_v<ParamType> && !std::is_same_v<ParamType, X> && !std::is_same_v<ParamType, Z>, InterType>::type
      merge(InterType old, InterType opOutput, ParamType* extraParams) {
    return old + opOutput;
  }

  template<typename ParamType>
  static SD_HOST_DEVICE SD_INLINE
      typename std::enable_if<std::is_floating_point_v<ParamType> && !std::is_same_v<ParamType, X> && !std::is_same_v<ParamType, Z>, InterType>::type
      update(InterType old, InterType opOutput, ParamType* extraParams) {
    return old + opOutput;
  }

  template<typename ParamType>
  static SD_HOST_DEVICE SD_INLINE
      typename std::enable_if<std::is_floating_point_v<ParamType> && !std::is_same_v<ParamType, X> && !std::is_same_v<ParamType, Z>, Z>::type
      postProcess(InterType reduction, sd::LongType n, ParamType* extraParams) {
    return static_cast<Z>(reduction);
  }
};


// --- Specialization: std::basic_string<char32_t> (UTF-32) -> std::basic_string<char16_t> (UTF-16) ---
template <>
class Assign<std::basic_string<char32_t>, std::basic_string<char16_t>> {
 public:
  static const bool requiresSpecial = false;
  static SD_HOST_DEVICE void execSpecial(const std::basic_string<char32_t> *dx, const sd::LongType *xShapeBuffer,
                          std::basic_string<char16_t> *result, const sd::LongType *resultShapeBuffer,
                          std::basic_string<char32_t> *extraParams, const sd::LongType *tadShapeInfo,
                          const sd::LongType *tadOffsets) {}
#ifdef __CUDACC__
  static SD_DEVICE void execSpecialCuda(const std::basic_string<char32_t> *dx, const sd::LongType *xShapeBuffer,
                                        std::basic_string<char16_t> *result, const sd::LongType *resultShapeBuffer,
                                        std::basic_string<char32_t> *extraParams,
                                        sd::LongType *allocationPointer,
                                        std::basic_string<char16_t> *reductionPointer, // Z is std::basic_string<char16_t>
                                        const sd::LongType *tadShapeInfo, const sd::LongType *tadOffsets) {}
#endif

  SD_HOST_DEVICE SD_INLINE  static std::basic_string<char16_t>
  op(const std::basic_string<char32_t>& d1, std::basic_string<char32_t> * /*params*/) {
    char16_t temp_output_buffer[SD_STRING_ASSIGN_TEMP_BUFFER_BYTES / sizeof(char16_t) + 1];
    const char32_t* input_data = d1.data();
    const uint32_t input_length_char32_units = static_cast<uint32_t>(d1.length());

    sd::LongType required_bytes_for_utf16 = sd::unicode::offsetUtf32StringInUtf16(input_data, input_length_char32_units);

    if (required_bytes_for_utf16 > 0 && static_cast<size_t>(required_bytes_for_utf16) < sizeof(temp_output_buffer)) {
      void* end_ptr = sd::unicode::utf32to16Ptr(input_data, input_data + input_length_char32_units, temp_output_buffer);
      size_t char16_units_written = static_cast<char16_t*>(end_ptr) - temp_output_buffer;
      if (char16_units_written * sizeof(char16_t) == static_cast<size_t>(required_bytes_for_utf16)) {
        return std::basic_string<char16_t>(temp_output_buffer, char16_units_written);
      }
    }
    return std::basic_string<char16_t>();
  }
};

// --- Specialization: std::basic_string<char16_t> (UTF-16) -> std::basic_string<char32_t> (UTF-32) ---
template <>
class Assign<std::basic_string<char16_t>, std::basic_string<char32_t>> {
 public:
  static const bool requiresSpecial = false;
  static SD_HOST_DEVICE SD_INLINE  void execSpecial(const std::basic_string<char16_t> *dx, const sd::LongType *xShapeBuffer,
                          std::basic_string<char32_t> *result, const sd::LongType *resultShapeBuffer,
                          std::basic_string<char16_t> *extraParams, const sd::LongType *tadShapeInfo,
                          const sd::LongType *tadOffsets) {}
#ifdef __CUDACC__
  static SD_DEVICE void execSpecialCuda(const std::basic_string<char16_t> *dx, const sd::LongType *xShapeBuffer,
                                        std::basic_string<char32_t> *result, const sd::LongType *resultShapeBuffer,
                                        std::basic_string<char16_t> *extraParams,
                                        sd::LongType *allocationPointer,
                                        std::basic_string<char32_t> *reductionPointer, // Z is std::basic_string<char32_t>
                                        const sd::LongType *tadShapeInfo, const sd::LongType *tadOffsets) {}
#endif

  SD_HOST_DEVICE SD_INLINE  static std::basic_string<char32_t>
  op(const std::basic_string<char16_t>& d1, std::basic_string<char16_t> * /*params*/) {
    char32_t temp_output_buffer[SD_STRING_ASSIGN_TEMP_BUFFER_BYTES / sizeof(char32_t) + 1];
    const char16_t* input_data = d1.data();
    const uint32_t input_length_char16_units = static_cast<uint32_t>(d1.length());

    sd::LongType required_bytes_for_utf32_data = sd::unicode::offsetUtf16StringInUtf32(input_data, input_length_char16_units);

    if (required_bytes_for_utf32_data > 0 && static_cast<size_t>(required_bytes_for_utf32_data) < sizeof(temp_output_buffer)) {
      void* end_ptr = sd::unicode::utf16to32Ptr(input_data, input_data + input_length_char16_units, temp_output_buffer);
      size_t char32_units_written = static_cast<char32_t*>(end_ptr) - temp_output_buffer;
      if (char32_units_written * sizeof(char32_t) == static_cast<size_t>(required_bytes_for_utf32_data)) {
        return std::basic_string<char32_t>(temp_output_buffer, char32_units_written);
      }
    }
    return std::basic_string<char32_t>();
  }
};


// --- Identity Specializations (Redundant in modernized version but included for completeness) ---
template <>
class Assign<std::basic_string<char16_t>, std::basic_string<char16_t>> {
 public:
  static const bool requiresSpecial = false;
  static SD_HOST_DEVICE SD_INLINE  void execSpecial(const std::basic_string<char16_t> *dx, const sd::LongType *xShapeBuffer,
                          std::basic_string<char16_t> *result, const sd::LongType *resultShapeBuffer,
                          std::basic_string<char16_t> *extraParams, const sd::LongType *tadShapeInfo,
                          const sd::LongType *tadOffsets) {}
#ifdef __CUDACC__
  static SD_DEVICE void execSpecialCuda(const std::basic_string<char16_t> *dx, const sd::LongType *xShapeBuffer,
                                        std::basic_string<char16_t> *result, const sd::LongType *resultShapeBuffer,
                                        std::basic_string<char16_t> *extraParams,
                                        sd::LongType *allocationPointer,
                                        std::basic_string<char16_t> *reductionPointer,
                                        const sd::LongType *tadShapeInfo, const sd::LongType *tadOffsets) {}
#endif
  SD_HOST_DEVICE SD_INLINE   static std::basic_string<char16_t>
  op(const std::basic_string<char16_t>& d1, std::basic_string<char16_t> * /*params*/) {
    return d1;
  }
};

template <>
class Assign<std::basic_string<char32_t>, std::basic_string<char32_t>> {
 public:
  static const bool requiresSpecial = false;
  static  SD_HOST_DEVICE SD_INLINE  void execSpecial(const std::basic_string<char32_t> *dx, const sd::LongType *xShapeBuffer,
                          std::basic_string<char32_t> *result, const sd::LongType *resultShapeBuffer,
                          std::basic_string<char32_t> *extraParams, const sd::LongType *tadShapeInfo,
                          const sd::LongType *tadOffsets) {}
#ifdef __CUDACC__
  static SD_DEVICE void execSpecialCuda(const std::basic_string<char32_t> *dx, const sd::LongType *xShapeBuffer,
                                        std::basic_string<char32_t> *result, const sd::LongType *resultShapeBuffer,
                                        std::basic_string<char32_t> *extraParams,
                                        sd::LongType *allocationPointer,
                                        std::basic_string<char32_t> *reductionPointer,
                                        const sd::LongType *tadShapeInfo, const sd::LongType *tadOffsets) {}
#endif
  SD_HOST_DEVICE SD_INLINE  static std::basic_string<char32_t>
  op(const std::basic_string<char32_t>& d1, std::basic_string<char32_t> * /*params*/) {
    return d1;
  }
};

}  // namespace simdOps

#endif
