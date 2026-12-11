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

/*
* templatemath.h
*
*  Created on: Jan 1, 2016
*      Author: agibsonccc
*/

#ifndef TEMPLATEMATH_H_
#define TEMPLATEMATH_H_

#include <array/DataTypeUtils.h>
#include <math/KernelMathConstants.h>
#include <math/MaterializedArithmetic.h>
#include <math/WrappingArithmetic.h>
#include <math/platformmath.h>
#include <system/common.h>

#include "platformmath.h"

#include <type_traits>
#include <types/float16.h>
#include <types/bfloat16.h>
#include <types/type_promote.h>

#define FLOAT_MAX_VALUE sd::math::kernel::kFloatMaxApprox
#define DOUBLE_MAX_VALUE 1.7976931348623157E308
#define SD_FLOAT_MIN_NORMAL 1.17549435e-38

#ifndef M_E
#define M_E 2.718281828459
#endif

#ifndef M_PI
#define M_PI sd::math::kernel::kPi
#endif

namespace sd {

namespace math {

// The type a unary math primitive sd_<fn><X, Z> evaluates in: the wider of its
// argument and result types, so a call never rounds its argument (Z narrower
// than X) or its value (X narrower than Z) before the one cast to Z. float16 and
// bfloat16 share a rank but neither holds the other, so a mixed pair evaluates
// in float -- promote_type's own ADR-0166 join (type_promote.h) now produces that
// answer directly for both orderings, so no special case is needed here any more
// (previously hand-rolled here specifically because promote_type's old rank-max
// comparison broke the tie by argument position instead; see type_promote.h's
// static_asserts for the exhaustive proof that this is no longer necessary). A
// type without a promotion rank (the float8 formats) never decides: the ranked
// side does, else Z. X == Z evaluates in X.
template <typename X, typename Z>
using math_eval_t = typename std::conditional<
    !has_type_rank<X>::value, Z,
    typename std::conditional<!has_type_rank<Z>::value, X, typename promote_type<X, Z>::type>::type>::type;

/*
*
*
* SD_PROMOTE_FUNC(FUNC_NAME, BODY): This macro takes two parameters: FUNC_NAME (the name of the function to be defined) and BODY (the body of the function).
Template Function:
The macro defines a template function with three template parameters: T, U (defaulting to T), and Z (defaulting to T).
The function returns a value of type Z and takes two parameters: val1 of type T and val2 of type U.
Type Promotion:
Inside the function, a type alias calc_type is defined using promote_type3<T, U, Z>::type, which determines the promoted type among T, U, and Z.
The input values val1 and val2 are cast to calc_type.
Function Body:
The BODY parameter is evaluated to compute the result, which is then cast to type Z before being returned.
* */
// Macro to define functions with advanced type promotion and debugging
// Updated SD_PROMOTE_FUNC macro
// Note: NVCC+MSVC has issues with SFINAE enable_if on non-type template params,
// so we skip the is_arithmetic check on that combination. The static_assert inside
// the function body catches any misuse at compile time.
#if defined(_MSC_VER)
#define SD_PROMOTE_FUNC(FUNC_NAME, BODY)                                \
template<typename T, typename U = T, typename Z = T>                    \
SD_HOST_DEVICE SD_INLINE Z FUNC_NAME(T val1, U val2) {                  \
   using calc_type = typename promote_type3<T, U, Z>::type;            \
   calc_type promoted_val1 = static_cast<calc_type>(val1);             \
   calc_type promoted_val2 = static_cast<calc_type>(val2);             \
   calc_type result = BODY;                                            \
   SD_PRINT_MATH_FUNC2(#FUNC_NAME, promoted_val1, promoted_val2, result,Z); \
   return static_cast<Z>(result);                                      \
}
#else
#define SD_PROMOTE_FUNC(FUNC_NAME, BODY)                                \
template<typename T, typename U = T, typename Z = T,                    \
         typename std::enable_if<                                       \
             std::is_arithmetic<T>::value &&                            \
             std::is_arithmetic<U>::value &&                            \
             std::is_arithmetic<Z>::value, int>::type = 0>              \
SD_HOST_DEVICE SD_INLINE Z FUNC_NAME(T val1, U val2) {                  \
   using calc_type = typename promote_type3<T, U, Z>::type;            \
   calc_type promoted_val1 = static_cast<calc_type>(val1);             \
   calc_type promoted_val2 = static_cast<calc_type>(val2);             \
   calc_type result = BODY;                                            \
   SD_PRINT_MATH_FUNC2(#FUNC_NAME, promoted_val1, promoted_val2, result,Z); \
   return static_cast<Z>(result);                                      \
}
#endif

#if defined(_MSC_VER)
#define SD_PROMOTE_FUNC3(FUNC_NAME, BODY)                                \
template<typename T, typename U = T, typename V = T, typename Z = T>     \
SD_HOST_DEVICE SD_INLINE Z FUNC_NAME(T val1, U val2, V eps) {            \
   using calc_type = typename promote_type3<T, U, Z>::type;             \
   calc_type promoted_val1 = static_cast<calc_type>(val1);              \
   calc_type promoted_val2 = static_cast<calc_type>(val2);              \
   calc_type promoted_eps = static_cast<calc_type>(eps);                \
   calc_type result; \
   if constexpr (std::is_same_v<calc_type COMMA_MATH bool> || std::is_same_v<calc_type COMMA_MATH bfloat16> || std::is_same_v<calc_type COMMA_MATH float16>) { \
     bool bool_result = BODY; \
     result = static_cast<calc_type>(bool_result ? 1 : 0); \
   } else { \
     result = BODY; \
   } \
   SD_PRINT_MATH_FUNC2(#FUNC_NAME, promoted_val1, promoted_val2, result,Z); \
   return static_cast<Z>(result);                                       \
}
#else
#define SD_PROMOTE_FUNC3(FUNC_NAME, BODY)                                \
template<typename T, typename U = T, typename V = T, typename Z = T,     \
         typename std::enable_if<                                        \
             std::is_arithmetic<T>::value &&                             \
             std::is_arithmetic<U>::value &&                             \
             std::is_arithmetic<V>::value &&                             \
             std::is_arithmetic<Z>::value, int>::type = 0>               \
SD_HOST_DEVICE SD_INLINE Z FUNC_NAME(T val1, U val2, V eps) {            \
   using calc_type = typename promote_type3<T, U, Z>::type;             \
   calc_type promoted_val1 = static_cast<calc_type>(val1);              \
   calc_type promoted_val2 = static_cast<calc_type>(val2);              \
   calc_type promoted_eps = static_cast<calc_type>(eps);                \
   calc_type result; \
   if constexpr (std::is_same_v<calc_type COMMA_MATH bool> || std::is_same_v<calc_type COMMA_MATH bfloat16> || std::is_same_v<calc_type COMMA_MATH float16>) { \
     bool bool_result = BODY; \
     result = static_cast<calc_type>(bool_result ? 1 : 0); \
   } else { \
     result = BODY; \
   } \
   SD_PRINT_MATH_FUNC2(#FUNC_NAME, promoted_val1, promoted_val2, result,Z); \
   return static_cast<Z>(result);                                       \
}
#endif
template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_abs(T value);

SD_PROMOTE_FUNC3(sd_eq, (sd_abs<calc_type, calc_type>(promoted_val1 - promoted_val2) <= promoted_eps))

template <typename T>
SD_HOST_DEVICE SD_INLINE  void  sd_swap(T& val1, T& val2);

SD_PROMOTE_FUNC(sd_max, (promoted_val1 > promoted_val2 ? promoted_val1 : promoted_val2))

SD_PROMOTE_FUNC(sd_min, (promoted_val1 < promoted_val2 ? promoted_val1 : promoted_val2))
// Integer +, - and * wrap modulo 2^w in calc_type's own arithmetic (MaterializedArithmetic.h's sd_wrapping_*): a
// signed overflow is otherwise undefined, and so is a 16-bit product promoted to signed int. Floating calc_type is
// the plain operation. Add, Subtract, Multiply, ReverseSubtract, SquaredSubtract and SquaredReverseSubtract reach
// these in every pairwise, scalar and broadcast form.
SD_PROMOTE_FUNC(sd_add, (sd_wrapping_add(promoted_val1, promoted_val2)))
SD_PROMOTE_FUNC(sd_subtract, (sd_wrapping_sub(promoted_val1, promoted_val2)))
SD_PROMOTE_FUNC(sd_multiply, (sd_wrapping_mul(promoted_val1, promoted_val2)))

// a / b, with integer division defined at the two points C leaves undefined,
// as every compiled lane defines them (KernelExpr.h's INTEGRAL contract):
// x / 0 = 0, and for a signed type MIN / -1 = MIN (the negation wraps).
// Without this x86 traps (SIGFPE) and CUDA returns an unspecified value.
template <typename T>
SD_HOST_DEVICE SD_INLINE T sd_quotient(T a, T b) {
  if constexpr (std::is_integral<T>::value) {
    if (b == static_cast<T>(0)) return static_cast<T>(0);
    if constexpr (std::is_signed<T>::value) {
      using Unsigned = typename std::make_unsigned<T>::type;
      if (b == static_cast<T>(-1)) return static_cast<T>(static_cast<Unsigned>(0) - static_cast<Unsigned>(a));
    }
  }
  return a / b;
}

SD_PROMOTE_FUNC(sd_divide, (sd_quotient<calc_type>(promoted_val1, promoted_val2)))



template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_re(T val1, T val2);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_rint(T val1);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_copysign(T val1, T val2);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_softplus(T val);

template <typename T>
SD_HOST_DEVICE SD_INLINE T sd_rotl(T val, T shift);

template <typename T>
SD_HOST_DEVICE SD_INLINE T sd_rotr(T val, T shift);

template <typename X, typename Y, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_dot(X* x, Y* y, int length);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_ceil(T val1);

template <typename T>
SD_HOST_DEVICE SD_INLINE bool sd_isnan(T val1);

template <typename T>
SD_HOST_DEVICE SD_INLINE bool sd_isinf(T val1);

template <typename T>
SD_HOST_DEVICE SD_INLINE bool sd_isfin(T val1);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_cos(T val);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_cosh(T val);

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_exp(X val);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_floor(T val);

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_log(X val);

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_expm1(X val);

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_log1p(X val);

template <typename X, typename Y, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_pow(X val, Y val2);

template <typename X, typename Y, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_floordiv(X val, Y val2);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_round(T val);

template <typename X, typename Y, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_remainder(X num, Y denom);

template <typename X, typename Y, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_fmod(X num, Y denom);

// a * b + c with a single rounding in Z (fused multiply-add).
template <typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_fma(Z a, Z b, Z c);

// value rounded to the floating-point type Z, saturating: finite values beyond
// Z's finite range and infinities become Z's largest finite value of that sign.
// NaN stays NaN.
template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_saturate(X value);

// out[i] = sd_saturate<X, Z>(in[i]) for N consecutive elements, which some type
// pairs convert together (packed hardware conversions).
template <typename X, typename Z, int N>
SD_HOST_DEVICE SD_INLINE void sd_saturate_n(const X* in, Z* out);

// out[i] = static_cast<Z>(in[i]) for N consecutive elements, which some type
// pairs convert together (packed hardware conversions).
template <typename X, typename Z, int N>
SD_HOST_DEVICE SD_INLINE void sd_convert_n(const X* in, Z* out);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_erf(T num);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_erfc(T num);

SD_HOST_DEVICE SD_INLINE int32_t floatToRawIntBits(float d) {
 union {
   float f;
   int32_t i;
 } tmp;
 tmp.f = d;
 return tmp.i;
}

SD_HOST_DEVICE SD_INLINE float intBitsToFloat(int32_t i) {
 union {
   float f;
   int32_t i;
 } tmp;
 tmp.i = i;
 return tmp.f;
}

SD_HOST_DEVICE SD_INLINE float mulsignf(float x, float y) {
 return intBitsToFloat(floatToRawIntBits(x) ^ (floatToRawIntBits(y) & (1 << 31)));
}

SD_HOST_DEVICE SD_INLINE float copysignfk(float x, float y) {
 return intBitsToFloat((floatToRawIntBits(x) & ~(1 << 31)) ^ (floatToRawIntBits(y) & (1 << 31)));
}

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_sigmoid(T val) {
 // HALF/BFLOAT16 are storage types, not intermediate arithmetic types.
 // Keep exp, addition and division in FLOAT and narrow only once, matching
 // compiled elementwise sigmoid and avoiding lifecycle-dependent rounding.
 using ComputeT = typename std::conditional<
     std::is_same<Z, float16>::value || std::is_same<Z, bfloat16>::value, float, Z>::type;
 const ComputeT x = static_cast<ComputeT>(val);
 Z result = static_cast<Z>(ComputeT(1) / (ComputeT(1) + sd_exp<ComputeT, ComputeT>(-x)));
 SD_PRINT_MATH_FUNC("sd_sigmoid", val, result,Z);
 return result;
}

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_elu(T val, T alpha) {
 Z result;
 if (val >= (T)0.f)
   result = static_cast<Z>(val);
 else
   // An integer Z's expm1 truncates to -1 for a large negative val, and alpha * -1 overflows at alpha = MIN: the
   // product wraps (sd_wrapping_mul); a float Z is the plain product.
   result = sd_wrapping_mul(static_cast<Z>(alpha), sd_expm1<T, Z>(val));
 SD_PRINT_MATH_FUNC2("sd_elu", val, alpha, result,Z);
 return result;
}

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_leakyrelu(T val, T alpha) {
 Z result;
 if (val < (T)0.0f)
   result = static_cast<Z>(sd_wrapping_mul(alpha, val));  // an integer product wraps; a float one is plain
 else
   result = static_cast<Z>(val);
 SD_PRINT_MATH_FUNC2("sd_leakyrelu", val, alpha, result,Z);
 return result;
}

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_eluderivative(T val, T alpha) {
 Z result;
 if (val >= static_cast<T>(0.0f))
   result = static_cast<Z>(1.0f);
 else
   result = sd_wrapping_mul(static_cast<Z>(alpha), sd_exp<T, Z>(val));  // an integer product wraps, as sd_elu
 SD_PRINT_MATH_FUNC2("sd_eluderivative", val, alpha, result,Z);
 return result;
}

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_sin(T val);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_sinh(T val);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_softplus(T val) {
 // Numerically stable softplus: max(0,x) + log1p(exp(-|x|))
 // Avoids exp(x) overflow for large positive x; log1p keeps the e^x tail for
 // x < 0 that log(1 + e^x) rounded away (softplus(-20) = 2.06e-9, not 0).
 Z x = static_cast<Z>(val);
 Z absX = x < static_cast<Z>(0) ? -x : x;
 Z maxVal = x > static_cast<Z>(0) ? x : static_cast<Z>(0);
 Z result = maxVal + sd_log1p<Z, Z>(sd_exp<Z, Z>(-absX));
 SD_PRINT_MATH_FUNC("sd_softplus", val, result,Z);
 return result;
}


template <typename X, typename Z>
SD_HOST_DEVICE inline Z sd_floor(X val) {
  Z result = static_cast<Z>(p_floor<X>(val));
  SD_PRINT_MATH_FUNC("sd_floor", val, result,Z);
  return result;
}


template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_log(X val) {
  Z result = static_cast<Z>(p_log<math_eval_t<X, Z>>(static_cast<math_eval_t<X, Z>>(val)));
  SD_PRINT_MATH_FUNC("sd_log", static_cast<Z>(val), static_cast<Z>(result),Z);
  return result;
}

// sd_log2 / sd_log10: the project's own log2 / log10 (ADR-0196; p_log2 / p_log10 in platformmath.h, over
// math/LogarithmCompositions.h), evaluated in math_eval_t<X, Z> like sd_log. The raw leaves without the
// zero substitute are sd_log2_raw / sd_log10_raw.
template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_log2(X val) {
  Z result = static_cast<Z>(p_log2<math_eval_t<X, Z>>(static_cast<math_eval_t<X, Z>>(val)));
  SD_PRINT_MATH_FUNC("sd_log2", static_cast<Z>(val), static_cast<Z>(result),Z);
  return result;
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_log10(X val) {
  Z result = static_cast<Z>(p_log10<math_eval_t<X, Z>>(static_cast<math_eval_t<X, Z>>(val)));
  SD_PRINT_MATH_FUNC("sd_log10", static_cast<Z>(val), static_cast<Z>(result),Z);
  return result;
}

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_softsign(T val) {
 Z result = static_cast<Z>(val) / (static_cast<Z>(1.0f) + sd::math::sd_abs<T, Z>(val));
 SD_PRINT_MATH_FUNC("sd_softsign", val, result,Z);
 return result;
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_sqrt(X val);

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_tanh(X val);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_tan(T val);

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_atan2(X val1, X val2);

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_atan2(X val1, X val2) {
 Z result = p_atan2<Z>(static_cast<Z>(val1), static_cast<Z>(val2));
 SD_PRINT_MATH_FUNC2("sd_atan2", val1, val2, result,Z);
 return result;
}

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_tan(T value) {
 Z result = p_tan<Z>(static_cast<Z>(value));
 SD_PRINT_MATH_FUNC("sd_tan", value, result,Z);
 return result;
}

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_tanhderivative(T val) {
 Z tanh_val = sd_tanh<T, Z>(val);
 Z result = (Z)1.0f - tanh_val * tanh_val;
 SD_PRINT_MATH_FUNC("sd_tanhderivative", val, result,Z);
 return result;
}

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE T sd_sigmoidderivative(T val) {
 Z sigmoid = sd_sigmoid<T, Z>(val);
 T result = static_cast<T>(sigmoid * (static_cast<Z>(1.0f) - sigmoid));
 SD_PRINT_MATH_FUNC("sd_sigmoidderivative", val, result,Z);
 return result;
}

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE T sd_softsignderivative(T val) {
 T y = static_cast<T>(1.0f) + sd_abs<T, T>(val);
 T result = static_cast<T>(static_cast<Z>(1.0f) / (y * y));
 SD_PRINT_MATH_FUNC("sd_softsignderivative", val, result,Z);
 return result;
}

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE T sd_sgn(T val) {
 T result = val < static_cast<T>(0.0f) ? static_cast<T>(-1.0f) : val > static_cast<T>(0.0f) ? static_cast<T>(1.0f) : static_cast<T>(0.0f);
 SD_PRINT_MATH_FUNC("sd_sgn", val, result,Z);
 return result;
}

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_sign(T val) {
 Z result = sd_sgn<T, Z>(val);
 SD_PRINT_MATH_FUNC("sd_sign", val, result,Z);
 return result;
}

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_signum(T val) {
 Z result = sd_sgn<T, Z>(val);
 SD_PRINT_MATH_FUNC("sd_signum", val, result,Z);
 return result;
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_gamma(X a);

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_lgamma(X x);

template <typename X, typename Y, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_dot(X* x, Y* y, int length) {
 Z dot = (Z)0.0f;
 for (int e = 0; e < length; e++) {
   dot += static_cast<Z>(x[e]) * static_cast<Z>(y[e]);
 }
 SD_PRINT_MATH_FUNC("sd_dot", length, dot,Z);
 return dot;
}

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_acos(T val);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_sech(T val);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_acosh(T val);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_asin(T val);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_asinh(T val);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_asinh(T val) {
 // log(x + sqrt(x^2 + 1)) cancels to log(0) for large negative x, returns 0
 // for tiny |x|, and overflows x^2; the C math library evaluates asinh stably
 // (same libm route as the other inverse-hyperbolic ops: p_acosh, p_atanh).
 Z result;
 if constexpr (std::is_same<Z, double>::value) {
   result = asinh(static_cast<double>(val));
 } else {
   result = sd::sd_cast<float, Z>(asinhf(static_cast<float>(val)));
 }
 SD_PRINT_MATH_FUNC("sd_asinh", val, result,Z);
 return result;
}

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_atan(T val);

template <typename T, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_atanh(T val);

// ============================================================================
// CONDITIONAL SPECIALIZATIONS BASED ON HAS_* MACROS
// ============================================================================

#ifdef HAS_FLOAT16
template <>
SD_HOST_DEVICE SD_INLINE float16 sd_abs<float16, float16>(float16 value) {
#ifdef SD_NATIVE_HALFS
 float16 result;
 if (value < (float16)0.f) {
   result = float16(__hneg(value.data));
 } else {
   result = value;
 }
#else
 float16 result = (float16)fabsf((float)value);
#endif
 SD_PRINT_MATH_FUNC("sd_abs<float16>", value, result,float16);
 return result;
}
#endif // HAS_FLOAT16

#ifdef HAS_BFLOAT16
template <>
SD_HOST_DEVICE SD_INLINE bfloat16 sd_abs<bfloat16, bfloat16>(bfloat16 value) {
 bfloat16 result = (bfloat16)fabsf((float)value);
 SD_PRINT_MATH_FUNC("sd_abs<bfloat16>", value, result,bfloat16);
 return result;
}
#endif // HAS_BFLOAT16

#ifdef HAS_FLOAT32
template <>
SD_HOST_DEVICE SD_INLINE float sd_abs<float, float>(float value) {
 float result = fabsf(value);
 SD_PRINT_MATH_FUNC("sd_abs<float>", value, result,float);
 return result;
}
#endif // HAS_FLOAT32

// Not under HAS_DOUBLE: that selects the storage types a build renders, while igamma_detail and the lgamma
// path below compute in double in every build, so this compute helper exists whatever is rendered.
template <>
SD_HOST_DEVICE SD_INLINE double sd_abs<double, double>(double value) {
 double result = fabs(value);
 SD_PRINT_MATH_FUNC("sd_abs<double>", value, result,double);
 return result;
}

#ifdef HAS_INT32
template <>
SD_HOST_DEVICE SD_INLINE int sd_abs<int, int>(int value) {
 // abs(INT_MIN) is undefined: the negation wraps (sd_wrapping_neg), so |MIN| reads back as MIN, as int8/int16's
 // promoted negation already does. sd_magnitude is the form that orders |MIN| as the largest magnitude.
 int result = value < 0 ? sd_wrapping_neg(value) : value;
 SD_PRINT_MATH_FUNC("sd_abs<int>", value, result,int);
 return result;
}
#endif // HAS_INT32

#ifdef HAS_LONG
template <>
SD_HOST_DEVICE SD_INLINE sd::LongType sd_abs<sd::LongType, sd::LongType>(sd::LongType value) {
 // llabs(INT64_MIN) is undefined: the negation wraps, as sd_abs<int>.
 sd::LongType result = value < 0 ? sd_wrapping_neg(value) : value;
 SD_PRINT_MATH_FUNC("sd_abs<sd::LongType>", value, result,sd::LongType);
 return result;
}
#endif // HAS_LONG

#ifdef HAS_BOOL
template <>
SD_HOST_DEVICE SD_INLINE bool sd_abs<bool>(bool value) {
 SD_PRINT_MATH_FUNC("sd_abs<bool>", value, value,bool);
 return value;
}
#endif // HAS_BOOL

#ifdef HAS_UINT8
template <>
SD_HOST_DEVICE SD_INLINE uint8_t sd_abs<uint8_t>(uint8_t value) {
 SD_PRINT_MATH_FUNC("sd_abs<uint8_t>", value, value,uint8_t);
 return value;
}
#endif // HAS_UINT8

#ifdef HAS_UINT16
template <>
SD_HOST_DEVICE SD_INLINE uint16_t sd_abs<uint16_t>(uint16_t value) {
 SD_PRINT_MATH_FUNC("sd_abs<uint16_t>", value, value,uint16_t);
 return value;
}
#endif // HAS_UINT16

#ifdef HAS_UINT32
template <>
SD_HOST_DEVICE SD_INLINE uint32_t sd_abs<uint32_t>(uint32_t value) {
 SD_PRINT_MATH_FUNC("sd_abs<uint32_t>", value, value,uint32_t);
 return value;
}
#endif // HAS_UINT32

#ifdef HAS_UINT64
template <>
SD_HOST_DEVICE SD_INLINE sd::UnsignedLong sd_abs<sd::UnsignedLong>(sd::UnsignedLong value) {
 SD_PRINT_MATH_FUNC("sd_abs<sd::UnsignedLong>", value, value, sd::UnsignedLong);
 return value;
}


#endif

#ifdef HAS_INT8
template <>
SD_HOST_DEVICE SD_INLINE int8_t sd_abs<int8_t>(int8_t value) {
 int8_t result = value < 0 ? -value : value;
 SD_PRINT_MATH_FUNC("sd_abs<int8_t>", value, result,int8_t);
 return result;
}

template <>
SD_HOST_DEVICE SD_INLINE char sd_abs<char>(char value) {
    char result = (value < 0) ? static_cast<char>(-value) : value;
    SD_PRINT_MATH_FUNC("sd_abs<char>", value, result, char);
    return result;
}
#endif // HAS_INT8

#ifdef HAS_INT16
template <>
SD_HOST_DEVICE SD_INLINE int16_t sd_abs<int16_t>(int16_t value) {
 int16_t result = value < 0 ? -value : value;
 SD_PRINT_MATH_FUNC("sd_abs<int16_t>", value, result,int16_t);
 return result;
}
#endif // HAS_INT16

// |value| for ordering. The magnitude of a signed integer type's minimum does not fit the type: sd_abs<T, T> returns
// the minimum itself there, which orders below every other magnitude. A signed integer's magnitude is therefore
// returned in the unsigned type of the same width; every other type returns sd_abs<T, T>. A magnitude cast back to T
// reads back unchanged through sd_magnitude, so an accumulator of type T may hold one between folds.
//
// sd_is_signed_integer names the types that take the unsigned form. std::is_signed must not be instantiated for the
// half and bfloat16 classes (they are registered as arithmetic and their operator< is not constexpr); the
// conjunction stops at is_integral, which a plain && of the two ::value members does not.
template <typename T>
struct sd_is_signed_integer : std::conjunction<std::is_integral<T>, std::is_signed<T>> {};

template <typename T>
SD_HOST_DEVICE SD_INLINE auto sd_magnitude(T value) {
  if constexpr (sd_is_signed_integer<T>::value) {
    using Unsigned = typename std::make_unsigned<T>::type;
    return value < 0 ? static_cast<Unsigned>(static_cast<Unsigned>(0) - static_cast<Unsigned>(value))
                     : static_cast<Unsigned>(value);
  } else {
    return sd_abs<T, T>(value);
  }
}


// The half and bfloat16 classifications test the bits: every NaN encoding
// (any sign, any non-zero mantissa) is NaN, and only the all-ones exponent with
// a zero mantissa is infinite.
#ifdef HAS_FLOAT16
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isnan<float16>(float16 value) {
  bool result = ishnan_(*(value.data.getXP())) != 0;
  SD_PRINT_MATH_FUNC("sd_isnan<float16>", value, result,bool);
  return result;
}
#endif // HAS_FLOAT16

#ifdef HAS_BFLOAT16
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isnan<bfloat16>(bfloat16 value) {
  bool result = (value._data & 0x7F80) == 0x7F80 && (value._data & 0x007F) != 0;
  SD_PRINT_MATH_FUNC("sd_isnan<bfloat16>", value, result,bool);
  return result;
}
#endif // HAS_BFLOAT16

// FP8 on the raw byte (float8.h keeps it in data.x): e4m3 has the single NaN magnitude 0x7F (either sign) and
// no infinity; e5m2 is NaN on an all-ones exponent (0x7C) with a non-zero mantissa. Not HAS_*-guarded, as the
// FP8 sd_saturate specializations below are not: templatemath.h names both FP8 types unconditionally.
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isnan<float8_e4m3>(float8_e4m3 value) {
  bool result = (value.data.x & 0x7F) == 0x7F;
  SD_PRINT_MATH_FUNC("sd_isnan<float8_e4m3>", value, result, bool);
  return result;
}

template <>
SD_HOST_DEVICE SD_INLINE bool sd_isnan<float8_e5m2>(float8_e5m2 value) {
  bool result = (value.data.x & 0x7C) == 0x7C && (value.data.x & 0x03) != 0;
  SD_PRINT_MATH_FUNC("sd_isnan<float8_e5m2>", value, result, bool);
  return result;
}

#ifdef HAS_FLOAT32
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isnan<float>(float value) {
  bool result = value != value;
  SD_PRINT_MATH_FUNC("sd_isnan<float>", value, result,bool);
  return result;
}
#endif // HAS_FLOAT32

// Not under HAS_DOUBLE, as sd_abs<double, double> above: double compute exists in every build.
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isnan<double>(double value) {
  bool result = value != value;
  SD_PRINT_MATH_FUNC("sd_isnan<double>", value, result,double);
  return result;
}

#ifdef HAS_INT32
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isnan<int>(int value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isnan<int>", value, result,int);
  return result;
}
#endif // HAS_INT32

#ifdef HAS_UINT32
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isnan<uint32_t>(uint32_t value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isnan<uint32_t>", value, result,uint32_t);
  return result;
}
#endif // HAS_UINT32

#ifdef HAS_UINT16
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isnan<uint16_t>(uint16_t value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isnan<uint16_t>", value, result,uint16_t);
  return result;
}
#endif // HAS_UINT16

#ifdef HAS_UINT8
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isnan<uint8_t>(uint8_t value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isnan<uint8_t>", value, result,uint8_t);
  return result;
}
#endif // HAS_UINT8

#ifdef HAS_INT16
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isnan<int16_t>(int16_t value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isnan<int16_t>", value, result,int16_t);
  return result;
}
#endif // HAS_INT16

#ifdef HAS_INT8
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isnan<int8_t>(int8_t value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isnan<int8_t>", value, result,int8_t);
  return result;
}

template <>
SD_HOST_DEVICE SD_INLINE bool sd_isnan<char>(char value) {
    bool result = false;
    SD_PRINT_MATH_FUNC("sd_isnan<char>", value, result, char);
    return result;
}

#endif // HAS_INT8

#ifdef HAS_BOOL
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isnan<bool>(bool value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isnan<bool>", value, result,bool);
  return result;
}
#endif // HAS_BOOL

#ifdef HAS_LONG
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isnan<sd::LongType>(sd::LongType value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isnan<sd::LongType>", value, result,sd::LongType);
  return result;
}

#endif // HAS_LONG

#ifdef HAS_UINT64
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isnan<sd::UnsignedLong>(sd::UnsignedLong value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isnan<sd::UnsignedLong>", value, result, sd::UnsignedLong);
  return result;
}


#endif // HAS_UINT64

// ADR-0182 max/min NaN policy (user ruling 2026-11-17: NaN-FIRST everywhere). Over elements in logical
// C order: the first NaN wins and keeps its exact bits (payload and sign, never canonicalized); otherwise
// strict compare; a tie keeps the earlier element (so -0 vs +0 follows the earlier one). Integers and bool
// have no NaN: the NaN arms compile away and the forms are today's strict compare, earlier kept on ties.
//
// Value form, ascending scan: true when the LATER candidate `cand` displaces the running `cur`.
template <typename T>
SD_HOST_DEVICE SD_INLINE bool sd_nanFirstMaxReplaces(T cur, T cand) {
  if constexpr (!std::is_integral<T>::value) {
    if (sd_isnan<T>(cur)) return false;
    if (sd_isnan<T>(cand)) return true;
  }
  return cand > cur;
}
template <typename T>
SD_HOST_DEVICE SD_INLINE bool sd_nanFirstMinReplaces(T cur, T cand) {
  if constexpr (!std::is_integral<T>::value) {
    if (sd_isnan<T>(cur)) return false;
    if (sd_isnan<T>(cand)) return true;
  }
  return cand < cur;
}
// Ordered combine of two partials, `left` covering the EARLIER index range. Associative, NOT commutative,
// carries no position: use ONLY at a merge site proven ORDERED (CPU chunk-order merges, CUDA trees pairing
// (lower, higher) halves). An UNORDERED site (atomics, unordered shuffles, multi-block / last-block-done,
// any arrival-order merge) carries the element index or chunk ordinal and uses the index form below.
template <typename T>
SD_HOST_DEVICE SD_INLINE T sd_nanFirstMaxCombine(T left, T right) {
  return sd_nanFirstMaxReplaces<T>(left, right) ? right : left;
}
template <typename T>
SD_HOST_DEVICE SD_INLINE T sd_nanFirstMinCombine(T left, T right) {
  return sd_nanFirstMinReplaces<T>(left, right) ? right : left;
}
// Index form: (value, index) pairs; NaN vs NaN and value ties go to the LOWER index, independent of argument
// order. Commutative and associative, so exact under any merge order; called in index order it equals the
// value form.
template <typename T, typename I>
SD_HOST_DEVICE SD_INLINE bool sd_nanFirstMaxIndexReplaces(T curV, I curI, T candV, I candI) {
  if constexpr (!std::is_integral<T>::value) {
    const bool curNan = sd_isnan<T>(curV), candNan = sd_isnan<T>(candV);
    if (curNan != candNan) return candNan;
    if (curNan) return candI < curI;
  }
  if (candV > curV) return true;
  if (curV > candV) return false;
  return candI < curI;  // tie, including -0 vs +0
}
template <typename T, typename I>
SD_HOST_DEVICE SD_INLINE bool sd_nanFirstMinIndexReplaces(T curV, I curI, T candV, I candI) {
  if constexpr (!std::is_integral<T>::value) {
    const bool curNan = sd_isnan<T>(curV), candNan = sd_isnan<T>(candV);
    if (curNan != candNan) return candNan;
    if (curNan) return candI < curI;
  }
  if (candV < curV) return true;
  if (curV < candV) return false;
  return candI < curI;
}

// Running-max fold step shared by every mergemax / mergemaxindex / mergemaxbp consumer (helpers/cpu/merge.cpp,
// helpers/cuda/merge.cu) and mirrored by KernelSpecOpTable.cpp's mergemax / mergemaxindex rows
// (`!ne(acc, acc) && (ne(operand, operand) || operand > acc)`). ADR-0182: `operand` (a later input) displaces
// `acc` under the NaN-first rule. One definition; do not re-inline it at a call site.
template <typename T>
SD_HOST_DEVICE SD_INLINE bool sd_mergeMaxWins(T operand, T acc) {
  return sd_nanFirstMaxReplaces<T>(acc, operand);
}

// sd_isinf specializations with HAS_* guards

#ifdef HAS_FLOAT16
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isinf<float16>(float16 value) {
  bool result = ishinf_(*(value.data.getXP())) != 0;
  SD_PRINT_MATH_FUNC("sd_isinf<float16>", value, result, bool);
  return result;
}
#endif // HAS_FLOAT16

#ifdef HAS_BFLOAT16
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isinf<bfloat16>(bfloat16 value) {
  bool result = (value._data & 0x7FFF) == 0x7F80;
  SD_PRINT_MATH_FUNC("sd_isinf<bfloat16>", value, result, bool);
  return result;
}
#endif // HAS_BFLOAT16

// FP8 on the raw byte (float8.h keeps it in data.x): e4m3 has no infinity; e5m2 has the binary16 layout in
// 8 bits, so only the all-ones exponent with a zero mantissa is infinite. (Like sd_saturate below, these are
// not HAS_*-guarded: templatemath.h already names both FP8 types unconditionally.)
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isinf<float8_e4m3>(float8_e4m3 value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isinf<float8_e4m3>", value, result, bool);
  return result;
}

template <>
SD_HOST_DEVICE SD_INLINE bool sd_isinf<float8_e5m2>(float8_e5m2 value) {
  bool result = (value.data.x & 0x7F) == 0x7C;
  SD_PRINT_MATH_FUNC("sd_isinf<float8_e5m2>", value, result, bool);
  return result;
}

#ifdef HAS_FLOAT32
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isinf<float>(float value) {
#ifdef __CUDACC__
  bool result = isinf(value);
#else
  bool result = std::isinf(value);
#endif
  SD_PRINT_MATH_FUNC("sd_isinf<float>", value, result,float);
  return result;
}
#endif // HAS_FLOAT32

// Not under HAS_DOUBLE, as sd_abs<double, double> above: double compute exists in every build.
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isinf<double>(double value) {
#ifdef __CUDACC__
  bool result = isinf(value);
#else
  bool result = std::isinf(value);
#endif
  SD_PRINT_MATH_FUNC("sd_isinf<double>", value, result,double);
  return result;
}

#ifdef HAS_INT32
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isinf<int>(int value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isinf<int>", value, result,int);
  return result;
}
#endif // HAS_INT32

#ifdef HAS_UINT32
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isinf<uint32_t>(uint32_t value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isinf<uint32_t>", value, result,uint32_t);
  return result;
}
#endif // HAS_UINT32

#ifdef HAS_UINT16
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isinf<uint16_t>(uint16_t value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isinf<uint16_t>", value, result,uint16_t);
  return result;
}
#endif // HAS_UINT16

#ifdef HAS_UINT8
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isinf<uint8_t>(uint8_t value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isinf<uint8_t>", value, result,uint8_t);
  return result;
}
#endif // HAS_UINT8

#ifdef HAS_INT16
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isinf<int16_t>(int16_t value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isinf<int16_t>", value, result,int16_t);
  return result;
}
#endif // HAS_INT16

#ifdef HAS_INT8
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isinf<int8_t>(int8_t value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isinf<int8_t>", value, result,int8_t);
  return result;
}

template <>
SD_HOST_DEVICE SD_INLINE bool sd_isinf<char>(char value) {
    bool result = false;
    SD_PRINT_MATH_FUNC("sd_isinf<char>", value, result, char);
    return result;
}
#endif // HAS_INT8

#ifdef HAS_BOOL
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isinf<bool>(bool value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isinf<bool>", value, result,bool);
  return result;
}
#endif // HAS_BOOL

#ifdef HAS_LONG
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isinf<sd::LongType>(sd::LongType value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isinf<sd::LongType>", value, result,sd::LongType);
  return result;
}

#endif // HAS_LONG

#ifdef HAS_UINT64
template <>
SD_HOST_DEVICE SD_INLINE bool sd_isinf<sd::UnsignedLong>(sd::UnsignedLong value) {
  bool result = false;
  SD_PRINT_MATH_FUNC("sd_isinf<sd::UnsignedLong>", value, result, sd::UnsignedLong);
  return result;
}


#endif // HAS_UINT64

template <typename T>
SD_HOST_DEVICE SD_INLINE bool sd_isfin(T value) {
  bool result = !sd_isnan<T>(value) && !sd_isinf<T>(value);
  SD_PRINT_MATH_FUNC("sd_isfin", value, result, bool);
  return result;
}

// sd_copysign specializations with HAS_* guards

#ifdef HAS_FLOAT16
template <>
SD_HOST_DEVICE SD_INLINE float16 sd_copysign<float16>(float16 val1, float16 val2) {
  float16 result = (float16)copysignf((float)val1, (float)val2);
  SD_PRINT_MATH_FUNC2("sd_copysign<float16>", val1, val2, result,float16);
  return result;
}
#endif // HAS_FLOAT16

#ifdef HAS_FLOAT32
template <>
SD_HOST_DEVICE SD_INLINE float sd_copysign<float>(float val1, float val2) {
  float result = copysignf(val1, val2);
  SD_PRINT_MATH_FUNC2("sd_copysign<float>", val1, val2, result,float);
  return result;
}
#endif // HAS_FLOAT32

#ifdef HAS_DOUBLE
template <>
SD_HOST_DEVICE SD_INLINE double sd_copysign<double>(double val1, double val2) {
  double result = copysign(val1, val2);
  SD_PRINT_MATH_FUNC2("sd_copysign<double>", val1, val2, result,double);
  return result;
}
#endif // HAS_DOUBLE

#ifdef HAS_INT32
template <>
SD_HOST_DEVICE SD_INLINE int sd_copysign<int>(int val1, int val2) {
  int result = (val2 < 0) ? -(sd_abs<int,int>(val1)) : sd_abs<int,int>(val1);
  SD_PRINT_MATH_FUNC2("sd_copysign<int>", val1, val2, result,int);
  return result;
}
#endif // HAS_INT32

#ifdef HAS_LONG
template <>
SD_HOST_DEVICE SD_INLINE sd::LongType sd_copysign<sd::LongType>(sd::LongType val1, sd::LongType val2) {
  sd::LongType result = (val2 < 0) ? -(sd_abs<sd::LongType,sd::LongType>(val1)) : sd_abs<sd::LongType,sd::LongType>(val1);
  SD_PRINT_MATH_FUNC2("sd_copysign<sd::LongType>", val1, val2, result,sd::LongType);
  return result;
}
#endif // HAS_LONG

// The regularized incomplete gamma functions P(a, x) (sd_igamma) and Q(a, x) = 1 - P(a, x)
// (sd_igammac), as Eigen computes TensorFlow's Igamma and Igammac (after Cephes igam and igamc), in
// double: P by its power series where x <= 1 or x <= a, Q by Legendre's continued fraction elsewhere,
// and each as one minus the other on the opposite side, so neither is a difference that cancels. Both
// scale by x^a e^-x / Gamma through its logarithm, which neither overflows nor underflows early.
// a <= 0 or x < 0 is a domain error (NaN) and NaN propagates; P(a, 0) = 0 and Q(a, 0) = 1 exactly.
// The series used to stop once a (a + 1) ... (a + i) passed 1e12 however large x^i still was, which
// truncated P past x of about 10; its x^a / (e^x Gamma(a)) overflowed, with e^x clamped at x = 88; Q
// was 1 - P, which cancels to 0 where Q is small; and a below 1e-6 gave P = 0 rather than about 1.
namespace igamma_detail {

// x^a e^-x / Gamma(g), given logGamma = log Gamma(g), or 0 where it underflows; x > 0 (platformmath's
// log answers log(0) with log(1e-5), so x = 0 never reaches here).
SD_HOST_DEVICE SD_INLINE double prefactor(double a, double x, double logGamma) {
  const double logTerm = a * p_log<double>(x) - x - logGamma;
  if (logTerm < -709.782712893384 || sd_isnan<double>(logTerm)) return 0.0;
  return p_exp<double>(logTerm);
}

// P(a, x) by its power series; a > 0, x > 0. The series is scaled by x^a e^-x / Gamma(a + 1), as Eigen
// does: Gamma(a + 1) stays near 1 for small a, where log Gamma(a), about -log a, would round away P's
// low digits (and those of Q = 1 - P).
SD_HOST_DEVICE SD_INLINE double series(double a, double x) {
  const double scale = prefactor(a, x, sd_lgamma<double, double>(a + 1.0));
  if (scale == 0.0) return 0.0;
  const double epsilon = 2.220446049250313e-16;
  double r = a;
  double term = 1.0;
  double sum = 1.0;
  for (int i = 0; i < 2000; i++) {
    r += 1.0;
    term *= x / r;
    sum += term;
    if (term <= epsilon * sum) break;
  }
  return sum * scale;
}

// Q(a, x) by its continued fraction; a > 0, x > 1.
SD_HOST_DEVICE SD_INLINE double continuedFraction(double a, double x) {
  if (sd_isinf<double>(x)) return 0.0;
  const double scale = prefactor(a, x, sd_lgamma<double, double>(a));
  if (scale == 0.0) return 0.0;
  const double epsilon = 2.220446049250313e-16;
  const double big = 4.503599627370496e15;
  const double bigInverse = 2.22044604925031308085e-16;
  double y = 1.0 - a;
  double z = x + y + 1.0;
  double c = 0.0;
  double pkm2 = 1.0;
  double qkm2 = x;
  double pkm1 = x + 1.0;
  double qkm1 = z * x;
  double fraction = pkm1 / qkm1;
  for (int i = 0; i < 2000; i++) {
    c += 1.0;
    y += 1.0;
    z += 2.0;
    const double yc = y * c;
    // Each of pk/qk is a sum of two independent products (pkm1*z, pkm2*yc;
    // qkm1*z, qkm2*yc): sd_add_materialized (math/MaterializedArithmetic.h)
    // is the same explicit, non-contracting rounding boundary cross's native
    // helpers (helpers/cross.h, helpers/cuda/cross.cu) use at their own
    // two-product sums, and KernelExprMath.cpp's composeIgammaContinuedFraction
    // now states the identical boundary via kernelspec::materializedSum --
    // plain `a*b - c*d` would be ambiguous under a contracting compiler
    // (which product gets absorbed into the subtract is a DAG choice, not a
    // native-stated contract). Every artifact now compiles with contraction off
    // (nvcc --fmad=false, host -ffp-contract=off), so this states the
    // separately rounded order explicitly rather than leave it to the
    // compiler flag; it stays correct and harmless.
    // a - b == a + (-b) bit-for-bit under IEEE 754 (signed zero
    // included), so this is not a behavior change from the plain subtraction.
    const double pk = sd_add_materialized(pkm1 * z, -(pkm2 * yc));
    const double qk = sd_add_materialized(qkm1 * z, -(qkm2 * yc));
    if (qk != 0.0) {
      const double previous = fraction;
      fraction = pk / qk;
      if (sd_abs<double, double>(fraction - previous) <= epsilon * sd_abs<double, double>(fraction)) break;
    }
    pkm2 = pkm1;
    pkm1 = pk;
    qkm2 = qkm1;
    qkm1 = qk;
    if (sd_abs<double, double>(pk) > big) {
      pkm2 *= bigInverse;
      pkm1 *= bigInverse;
      qkm2 *= bigInverse;
      qkm1 *= bigInverse;
    }
  }
  return fraction * scale;
}

SD_HOST_DEVICE SD_INLINE double lower(double a, double x) {
  if (x == 0.0) return 0.0;
  if (x < 0.0 || a <= 0.0 || sd_isnan<double>(a) || sd_isnan<double>(x)) return DataTypeUtils::nanOrZero<double>();
  if (x > 1.0 && x > a) return 1.0 - continuedFraction(a, x);
  return series(a, x);
}

SD_HOST_DEVICE SD_INLINE double upper(double a, double x) {
  if (x < 0.0 || a <= 0.0 || sd_isnan<double>(a) || sd_isnan<double>(x)) return DataTypeUtils::nanOrZero<double>();
  if (x == 0.0) return 1.0;
  if (x < 1.0 || x < a) return 1.0 - series(a, x);
  return continuedFraction(a, x);
}

}  // namespace igamma_detail

// Each input widens to double on its own: converting through the other input's storage type can lose
// values in mixed-type instantiations.
template <typename X, typename Y, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_igamma(X a, Y x) {
  Z result = sd::sd_cast<double, Z>(igamma_detail::lower(static_cast<double>(a), static_cast<double>(x)));
  SD_PRINT_MATH_FUNC2("sd_igamma", a, x, result, Z);
  return result;
}

template <typename X, typename Y, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_igammac(X a, Y x) {
  Z result = sd::sd_cast<double, Z>(igamma_detail::upper(static_cast<double>(a), static_cast<double>(x)));
  SD_PRINT_MATH_FUNC2("sd_igammac", a, x, result, Z);
  return result;
}

#ifdef HAS_FLOAT16
// Deduced low-precision calls use the same double implementation as explicit template dispatch.
SD_HOST_DEVICE SD_INLINE float16 sd_igamma(float16 a, float16 x) {
  return sd_igamma<float16, float16, float16>(a, x);
}

SD_HOST_DEVICE SD_INLINE float16 sd_igammac(float16 a, float16 x) {
  return sd_igammac<float16, float16, float16>(a, x);
}
#endif // HAS_FLOAT16

#ifdef HAS_BFLOAT16
SD_HOST_DEVICE SD_INLINE bfloat16 sd_igamma(bfloat16 a, bfloat16 x) {
  return sd_igamma<bfloat16, bfloat16, bfloat16>(a, x);
}

SD_HOST_DEVICE SD_INLINE bfloat16 sd_igammac(bfloat16 a, bfloat16 x) {
  return sd_igammac<bfloat16, bfloat16, bfloat16>(a, x);
}
#endif // HAS_BFLOAT16

/**
* This func is special case - it must return floating point value, and optionally Y arg can be floating point argument
* @tparam X
* @tparam Y
* @tparam Z
* @param val
* @param val2
* @return
 */

#ifdef HAS_FLOAT32
template <>
SD_HOST_DEVICE SD_INLINE float sd_pow(float val, float val2) {
  float result = p_pow<float>(val, val2);
  SD_PRINT_MATH_FUNC2("sd_pow float", val, val2, result,float);
  return result;
}
#endif // HAS_FLOAT32

#ifdef HAS_BFLOAT16
template <>
SD_HOST_DEVICE SD_INLINE bfloat16 sd_pow<bfloat16, bfloat16, bfloat16>(bfloat16 val, bfloat16 val2) {
  bfloat16 result = (bfloat16)p_pow<float>((float)val, (float)val2);
  SD_PRINT_MATH_FUNC2("sd_pow<bfloat16>", val, val2, result, bfloat16);
  return result;
}
#endif // HAS_BFLOAT16

template <typename X, typename Y, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_pow(X val, Y val2) {
  Z result = p_pow<Z>(static_cast<Z>(val), static_cast<Z>(val2));
  SD_PRINT_MATH_FUNC2("sd_pow", static_cast<Z>(val), static_cast<Z>(val2), result,Z);
  return result;
}

template <typename X, typename Y, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_floordiv(X val, Y val2) {
  Z result = sd::sd_cast<double, Z>(std::floor(static_cast<double>(val) / static_cast<double>(val2)));
  SD_PRINT_MATH_FUNC2("sd_floordiv", val, val2, result,Z);
  return result;
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_ceil(X val) {
  return static_cast<Z>(p_ceil<X>(val));
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_round(X val) {
  return static_cast<Z>(p_round<X>(val));
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_asin(X val) {
  return static_cast<Z>(p_asin<math_eval_t<X, Z>>(static_cast<math_eval_t<X, Z>>(val)));
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_atan(X val) {
  return static_cast<Z>(p_atan<math_eval_t<X, Z>>(static_cast<math_eval_t<X, Z>>(val)));
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_atanh(X val) {
  return static_cast<Z>(p_atanh<math_eval_t<X, Z>>(static_cast<math_eval_t<X, Z>>(val)));
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_cosh(X val) {
  return static_cast<Z>(p_cosh<math_eval_t<X, Z>>(static_cast<math_eval_t<X, Z>>(val)));
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_rint(X val) {
  return p_rint<X>(val);
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_sinh(X val) {
  return static_cast<Z>(p_sinh<math_eval_t<X, Z>>(static_cast<math_eval_t<X, Z>>(val)));
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_acos(X val) {
  return static_cast<Z>(p_acos<math_eval_t<X, Z>>(static_cast<math_eval_t<X, Z>>(val)));
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_sech(X val) {
  return static_cast<Z>(1) / sd_cosh<X, Z>(val);
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_acosh(X val) {
  return static_cast<Z>(p_acosh<math_eval_t<X, Z>>(static_cast<math_eval_t<X, Z>>(val)));
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_cos(X val) {
  return static_cast<Z>(p_cos<math_eval_t<X, Z>>(static_cast<math_eval_t<X, Z>>(val)));
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_exp(X val) {
  // Clamp input to prevent overflow - exp(88) ≈ 1.6e38 (near float32 max)
  // exp(89) overflows to Inf, which then propagates as NaN through the network
  // This is critical for numerical stability in deep networks like BERT/transformers
  using E = math_eval_t<X, Z>;
  const E maxExp = static_cast<E>(88.0f);
  const E minExp = static_cast<E>(-88.0f);
  E clampedVal = static_cast<E>(val);
  if (clampedVal > maxExp) clampedVal = maxExp;
  if (clampedVal < minExp) clampedVal = minExp;
  return static_cast<Z>(p_exp<E>(clampedVal));
}

// Unclamped exp for cases where the caller handles bounds checking
template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_exp_unclamped(X val) {
  return static_cast<Z>(p_exp<math_eval_t<X, Z>>(static_cast<math_eval_t<X, Z>>(val)));
}

#ifdef HAS_BFLOAT16
template <>
SD_HOST_DEVICE SD_INLINE bfloat16 sd_exp<bfloat16, bfloat16>(bfloat16 val) {
  // Clamp input to prevent overflow
  float fval = (float)val;
  if (fval > 88.0f) fval = 88.0f;
  if (fval < -88.0f) fval = -88.0f;
  bfloat16 result = (bfloat16)p_exp<float>(fval);
  SD_PRINT_MATH_FUNC("sd_exp<bfloat16>", val, result, bfloat16);
  return result;
}
#endif // HAS_BFLOAT16

#ifdef HAS_FLOAT16
template <>
SD_HOST_DEVICE SD_INLINE float16 sd_exp<float16, float16>(float16 val) {
  // Clamp input to prevent overflow
  float fval = (float)val;
  if (fval > 88.0f) fval = 88.0f;
  if (fval < -88.0f) fval = -88.0f;
  float result_f32 = p_exp<float>(fval);
  // Clamp to float16 max to prevent overflow on cast (exp(11.09) ≈ 65504 = float16 max)
  if (result_f32 > static_cast<float>(kernel::kHalfMax)) result_f32 = static_cast<float>(kernel::kHalfMax);
  float16 result = (float16)result_f32;
  SD_PRINT_MATH_FUNC("sd_exp<float16>", val, result, float16);
  return result;
}
#endif // HAS_FLOAT16

// e^x - 1 without the cancellation of sd_exp(x) - 1 near 0 (which returned 0
// for |x| < 2^-25 in float and lost every digit below ulp(1)). The edge
// policy is sd_exp's: the input is clamped to [-88, 88], so wherever
// sd_exp(x) - 1 is exact (x >= ~0.5, and x <= -88 where it is -1) the two
// agree, and +-inf give expm1(+-88). NaN passes through. Computed through
// math_eval_t like sd_exp; float16/bfloat16 evaluate in float and round once.
template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_expm1(X val) {
  using E = math_eval_t<X, Z>;
  const E maxExp = static_cast<E>(88.0f);
  const E minExp = static_cast<E>(-88.0f);
  E clampedVal = static_cast<E>(val);
  if (clampedVal > maxExp) clampedVal = maxExp;
  if (clampedVal < minExp) clampedVal = minExp;
  Z result = static_cast<Z>(p_expm1<E>(clampedVal));
  SD_PRINT_MATH_FUNC("sd_expm1", static_cast<Z>(val), result, Z);
  return result;
}

#ifdef HAS_FLOAT16
template <>
SD_HOST_DEVICE SD_INLINE float16 sd_expm1<float16, float16>(float16 val) {
  // sd_exp<float16>'s clamps: input to [-88, 88], result to the float16 max.
  float fval = (float)val;
  if (fval > 88.0f) fval = 88.0f;
  if (fval < -88.0f) fval = -88.0f;
  float result_f32 = p_expm1<float>(fval);
  if (result_f32 > static_cast<float>(kernel::kHalfMax)) result_f32 = static_cast<float>(kernel::kHalfMax);
  float16 result = (float16)result_f32;
  SD_PRINT_MATH_FUNC("sd_expm1<float16>", val, result, float16);
  return result;
}
#endif // HAS_FLOAT16

// log(1 + x) without the cancellation of sd_log(1 + x) near 0 (which returned
// 0 for |x| < 2^-25 in float). The edge policy is sd_log's: at the pole
// x == -1 it returns sd_log(0), i.e. p_log's log(SD_EPSILON); x < -1 is NaN,
// +inf is +inf and NaN passes through. Computed through math_eval_t like
// sd_log; float16/bfloat16 evaluate in float and round once.
//
// Only a type that holds -1 can be at the pole: for bool and the unsigned integers static_cast<X>(-1.0f) is not a
// value of X (undefined for unsigned; true for bool, which sent log1p(true) to log(SD_EPSILON) instead of ln 2).
template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_log1p(X val) {
  using E = math_eval_t<X, Z>;
  bool atPole = false;
  if constexpr (!std::is_integral<X>::value || sd_is_signed_integer<X>::value) {
    atPole = val == static_cast<X>(-1.0f);
  }
  Z result = atPole ? static_cast<Z>(p_log<E>(static_cast<E>(0.0f)))
                    : static_cast<Z>(p_log1p<E>(static_cast<E>(val)));
  SD_PRINT_MATH_FUNC("sd_log1p", static_cast<Z>(val), result, Z);
  return result;
}

// sin(pi x), from the half-integer n / 2 nearest x and the exact remainder r = x - n / 2, |r| <= 1/4: by n mod 4 it is
// sin(pi r), cos(pi r), -sin(pi r) or -cos(pi r). pi x keeps x's fraction near every integer and half-integer (a
// reduction by x - 2 floor(x / 2) turned -1e-300 into 2.0 and lost it), and it is exactly 0 at the integers, which is
// every double from 2^52 on.
SD_HOST_DEVICE SD_INLINE double sinPiReduced(double x) {
  // From 2^52 on x is an integer: 0. x - x is that 0, and NaN for an infinite or NaN x.
  if (!(sd_abs<double, double>(x) < 4503599627370496.0)) return x - x;
  const double n = rint(2.0 * x);
  const double r = x - 0.5 * n;
  const int quadrant = sd::sd_cast<double, int>(n - 4.0 * floor(0.25 * n));
  const double angle = kernel::kPi * r;
  switch (quadrant) {
    case 0:
      return sd_sin<double, double>(angle);
    case 1:
      return sd_cos<double, double>(angle);
    case 2:
      return -sd_sin<double, double>(angle);
    default:
      return -sd_cos<double, double>(angle);
  }
}

// lgamma of a finite x > 0, in double: fdlibm 5.3's e_lgamma_r.c 1.3 (__ieee754_lgamma_r's x > 0 branches; notice
// and tables in KernelMathConstants.h). Below 2 it is one of three bodies about 1, the minimum tc of Gamma, and 2,
// plus -log(x) below 0.9; [2, 8) is the [2, 3) rational plus the log of the product recurrence; [8, 2^58) the
// asymptotic series; beyond that x (log x - 1). Exactly 0 at 1 and 2. On the host this is glibc's lgamma bit for bit
// for x > 0 (glibc's dbl-64 e_lgamma_r.c is the same fdlibm source over the same log); device parity is the CUDA
// round's claim. Body 0's y p1 + p2, the one sum of two products, is materialized so no artifact contracts it.
SD_HOST_DEVICE SD_INLINE double lgammaPositiveCore(double x) {
  if (x < kernel::kLgammaTiny) return -sd_log<double, double>(x);
  if (x == 1.0 || x == 2.0) return 0.0;
  if (x < 2.0) {
    double r;
    double y;
    int body;
    if (x < kernel::kLgammaBelowOneSplit) {
      r = -sd_log<double, double>(x);
      if (x >= kernel::kLgammaBelowOneUpper) {
        y = 1.0 - x;
        body = 0;
      } else if (x >= kernel::kLgammaBelowOneLower) {
        y = x - (kernel::kLgammaTc - 1.0);
        body = 1;
      } else {
        y = x;
        body = 2;
      }
    } else {
      r = 0.0;
      if (x >= kernel::kLgammaBelowTwoUpper) {
        y = 2.0 - x;
        body = 0;
      } else if (x >= kernel::kLgammaBelowTwoLower) {
        y = x - kernel::kLgammaTc;
        body = 1;
      } else {
        y = x - 1.0;
        body = 2;
      }
    }
    if (body == 0) {
      constexpr auto a = kernel::kLgammaFdlibmA;
      const double z = y * y;
      const double p1 = a[0] + z * (a[2] + z * (a[4] + z * (a[6] + z * (a[8] + z * a[10]))));
      const double p2 = z * (a[1] + z * (a[3] + z * (a[5] + z * (a[7] + z * (a[9] + z * a[11])))));
      r += sd_add_materialized(y * p1, p2) - 0.5 * y;
    } else if (body == 1) {
      constexpr auto t = kernel::kLgammaFdlibmT;
      const double z = y * y;
      const double w = z * y;
      const double p1 = t[0] + w * (t[3] + w * (t[6] + w * (t[9] + w * t[12])));
      const double p2 = t[1] + w * (t[4] + w * (t[7] + w * (t[10] + w * t[13])));
      const double p3 = t[2] + w * (t[5] + w * (t[8] + w * (t[11] + w * t[14])));
      r += kernel::kLgammaTf + (z * p1 - (kernel::kLgammaTt - w * (p2 + y * p3)));
    } else {
      constexpr auto u = kernel::kLgammaFdlibmU;
      constexpr auto v = kernel::kLgammaFdlibmV;
      const double p1 = y * (u[0] + y * (u[1] + y * (u[2] + y * (u[3] + y * (u[4] + y * u[5])))));
      const double p2 = 1.0 + y * (v[0] + y * (v[1] + y * (v[2] + y * (v[3] + y * v[4]))));
      r += -0.5 * y + p1 / p2;
    }
    return r;
  }
  if (x < kernel::kLgammaRecurrenceEnd) {
    constexpr auto s = kernel::kLgammaFdlibmS;
    constexpr auto q = kernel::kLgammaFdlibmR;
    const double n = floor(x);
    const double y = x - n;
    const double p = y * (s[0] + y * (s[1] + y * (s[2] + y * (s[3] + y * (s[4] + y * (s[5] + y * s[6]))))));
    const double den = 1.0 + y * (q[0] + y * (q[1] + y * (q[2] + y * (q[3] + y * (q[4] + y * q[5])))));
    double r = 0.5 * y + p / den;
    // lgamma(1 + s) = log(s) + lgamma(s): fdlibm's fall-through switch on (int) x, largest factor first.
    double z = 1.0;
    if (n >= 7.0) z *= y + 6.0;
    if (n >= 6.0) z *= y + 5.0;
    if (n >= 5.0) z *= y + 4.0;
    if (n >= 4.0) z *= y + 3.0;
    if (n >= 3.0) {
      z *= y + 2.0;
      r += sd_log<double, double>(z);
    }
    return r;
  }
  const double logX = sd_log<double, double>(x);
  if (x < kernel::kLgammaAsymptoticEnd) {
    constexpr auto w = kernel::kLgammaFdlibmW;
    const double z = 1.0 / x;
    const double y = z * z;
    const double series = w[0] + z * (w[1] + y * (w[2] + y * (w[3] + y * (w[4] + y * (w[5] + y * w[6])))));
    return (x - 0.5) * (logX - 1.0) + series;
  }
  return x * (logX - 1.0);
}

// lgamma at an x inside negative piece Index (KernelMathConstants.h, kLgammaNegativePieces): the piece's mpmath
// expansion in d = (x - centreHi) - centreLo, less the pole term for a piece that splits its pole -- log1p(d /
// poleOffset) near the centre, log((x - pole) / poleOffset) through the exact x - pole near the pole -- plus the
// piece's lgamma(centre) = valueHi + valueLo. The piece is a compile-time copy, the CoefficientTable pattern, so
// device code never indexes the namespace table at run time.
template <int Index>
SD_HOST_DEVICE SD_INLINE double lgammaNegativePieceValue(double x) {
  constexpr kernel::LgammaNegativePiece piece = kernel::kLgammaNegativePieces[Index];
  const double d = (x - piece.centreHi) - piece.centreLo;
  double sum = piece.coefficients[piece.degree - 1];
  for (int j = piece.degree - 2; j >= 0; --j) sum = sum * d + piece.coefficients[j];
  sum = sum * d;
  if constexpr (piece.splitsPole) {
    const double q = d / piece.poleOffset;
    const double term = sd_abs<double, double>(q) <= kernel::kLgammaNegativePoleNear
                            ? sd_log1p<double, double>(q)
                            : sd_log<double, double>((x - piece.pole) / piece.poleOffset);
    sum = -term + sum;
  }
  return piece.valueHi + (piece.valueLo + sum);
}

// Binary search of the ascending, disjoint pieces [Low, High): true with `value` set when x lies in one of them.
template <int Low, int High>
SD_HOST_DEVICE SD_INLINE bool lgammaNegativePiece(double x, double& value) {
  if constexpr (High - Low == 1) {
    constexpr kernel::LgammaNegativePiece piece = kernel::kLgammaNegativePieces[Low];
    if (!(x >= piece.low && x <= piece.high)) return false;
    value = lgammaNegativePieceValue<Low>(x);
    return true;
  } else {
    constexpr int middle = (Low + High) / 2;
    constexpr kernel::LgammaNegativePiece split = kernel::kLgammaNegativePieces[middle];
    if (x < split.low) return lgammaNegativePiece<Low, middle>(x, value);
    return lgammaNegativePiece<middle, High>(x, value);
  }
}

// log |Gamma(x)|, evaluated in double and rounded once, to Z, on return -- for every X and Z, so a
// half/bfloat16/float result is the correctly rounded double one and no branch rounds to Z mid-series.
//   x > 0: fdlibm's e_lgamma_r (lgammaPositiveCore).
//   x < 0: the negative integers are poles, +infinity, and so is -infinity (C99 Annex F; every double from -2^52
//   down is a negative integer). Below 2^-70 in magnitude it is -log(-x). Inside a negative piece (the zeros of
//   lgamma between -22 and -2 and the stretches next to them, KernelMathConstants.h) it is the piece's own
//   expansion. Elsewhere it is the reflection log(pi / |x sin(pi x)|) - lgamma(-x), sinPiReduced's exactly reduced
//   sin(pi x).
//   0 and -0 are the pole's +infinity; +infinity and NaN return as is.
// The shared KernelExpr composition (KernelExprMath.cpp, composeLgammaCore) is the same algorithm, declared
// double on every node.
template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_lgamma(X x) {
  const double v = static_cast<double>(x);
  double result = 0.0;
  if (v < 0.0) {
    if (v == floor(v)) {
      result = kernel::infinityF64();
    } else if (-v < kernel::kLgammaTiny) {
      result = -sd_log<double, double>(-v);
    } else if (!lgammaNegativePiece<0, kernel::kLgammaNegativePieceCount>(v, result)) {
      result = sd_log<double, double>(kernel::kPi / sd_abs<double, double>(v * sinPiReduced(v))) -
               lgammaPositiveCore(-v);
    }
  } else if (v == 0.0) {
    result = kernel::infinityF64();
  } else if (!sd_isfin<double>(v)) {
    result = v;
  } else {
    result = lgammaPositiveCore(v);
  }
  SD_PRINT_MATH_FUNC("sd_lgamma", x, Z(result), Z);
  return Z(result);
}

template <typename T>
SD_HOST_DEVICE SD_INLINE T sd_re(T val1, T val2) {
  T result;
  if (val1 == (T)0.0f && val2 == (T)0.0f) {
    result = (T)0.0f;
  } else if constexpr (std::is_integral<T>::value) {
    // Integer storage: |a - b| / (|a| + |b|) with each step wrapping modulo 2^w as two's complement does (|MIN| reads
    // back as MIN), in the type the expression computes in. The wrapped denominator can be 0 (|MIN| + |MIN|), which
    // divides as sd_quotient defines it (x / 0 = 0) instead of trapping.
    using Promoted = decltype(val1 + val2);
    result = static_cast<T>(sd_quotient<Promoted>(sd_abs<T, T>(sd_wrapping_sub(val1, val2)),
                                                  sd_wrapping_add(sd_abs<T, T>(val1), sd_abs<T, T>(val2))));
  } else {
    result = sd_abs<T,T>(val1 - val2) / (sd_abs<T,T>(val1) + sd_abs<T,T>(val2));
  }
  SD_PRINT_MATH_FUNC2("sd_re", val1, val2, result,T);
  return result;
}

// val/val2 narrow to Z before p_remainder<Z> ever runs. A raw static_cast
// would be undefined behaviour when X or Y is floating point, Z is integral,
// and the stored value is NaN/+-inf/out of Z's range (e.g. FloorMod/Remainder
// called with a float operand and an integer output via INHERIT); sd_cast is
// the project's saturating float/double -> integer conversion
// (types/saturating_cast.h) and is the identity for every other pairing.
template <typename X, typename Y, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_remainder(X val, Y val2) {
  Z result = p_remainder<Z>(sd::sd_cast<X, Z>(val), sd::sd_cast<Y, Z>(val2));
  SD_PRINT_MATH_FUNC2("sd_remainder", val, val2, result,Z);
  return result;
}

template <typename X, typename Y, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_fmod(X val, Y val2) {
  Z result = p_fmod<Z>(sd::sd_cast<X, Z>(val), sd::sd_cast<Y, Z>(val2));
  SD_PRINT_MATH_FUNC2("sd_fmod", val, val2, result,Z);
  return result;
}

template <typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_fma(Z a, Z b, Z c) {
  Z result = p_fma<Z>(a, b, c);
  SD_PRINT_MATH_FUNC2("sd_fma", a, b, result,Z);
  return result;
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_saturate(X value) {
  static_assert(!std::is_integral<Z>::value, "sd_saturate rounds to a floating-point type");
  // Clamping first is exact: rounding to nearest keeps the clamped limit, and
  // the comparisons pass NaN through.
  const X limit = static_cast<X>(DataTypeUtils::max<Z>());
  const X clamped = value > limit ? limit : (value < -limit ? -limit : value);
  Z result = static_cast<Z>(clamped);
  SD_PRINT_MATH_FUNC("sd_saturate", static_cast<Z>(value), result, Z);
  return result;
}

// The FP8 types saturate in the conversion itself (cvt.rn.satfinite on sm_89+).
template <>
SD_HOST_DEVICE SD_INLINE float8_e4m3 sd_saturate<float, float8_e4m3>(float value) {
  float8_e4m3 result = float8_e4m3::from_float_satfinite(value);
  SD_PRINT_MATH_FUNC("sd_saturate", static_cast<float8_e4m3>(value), result, float8_e4m3);
  return result;
}

template <>
SD_HOST_DEVICE SD_INLINE float8_e5m2 sd_saturate<float, float8_e5m2>(float value) {
  float8_e5m2 result = float8_e5m2::from_float_satfinite(value);
  SD_PRINT_MATH_FUNC("sd_saturate", static_cast<float8_e5m2>(value), result, float8_e5m2);
  return result;
}

template <typename X, typename Z, int N>
SD_HOST_DEVICE SD_INLINE void sd_saturate_n(const X* in, Z* out) {
  for (int i = 0; i < N; i++) out[i] = sd_saturate<X, Z>(in[i]);
}

template <>
SD_HOST_DEVICE SD_INLINE void sd_saturate_n<float, float8_e4m3, 2>(const float* in, float8_e4m3* out) {
  float8_e4m3::from_float2_satfinite(in, out);
}

template <>
SD_HOST_DEVICE SD_INLINE void sd_saturate_n<float, float8_e5m2, 2>(const float* in, float8_e5m2* out) {
  float8_e5m2::from_float2_satfinite(in, out);
}

template <typename X, typename Z, int N>
SD_HOST_DEVICE SD_INLINE void sd_convert_n(const X* in, Z* out) {
  for (int i = 0; i < N; i++) out[i] = static_cast<Z>(in[i]);
}

template <>
SD_HOST_DEVICE SD_INLINE void sd_convert_n<float8_e4m3, float, 2>(const float8_e4m3* in, float* out) {
  float8_e4m3::to_float2(in, out);
}

template <>
SD_HOST_DEVICE SD_INLINE void sd_convert_n<float8_e5m2, float, 2>(const float8_e5m2* in, float* out) {
  float8_e5m2::to_float2(in, out);
}

template <>
SD_HOST_DEVICE SD_INLINE void sd_convert_n<float8_e4m3, float16, 2>(const float8_e4m3* in, float16* out) {
  float8_e4m3::to_half2(in, out);
}

template <>
SD_HOST_DEVICE SD_INLINE void sd_convert_n<float8_e5m2, float16, 2>(const float8_e5m2* in, float16* out) {
  float8_e5m2::to_half2(in, out);
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_sin(X val) {
  Z result = static_cast<Z>(p_sin<math_eval_t<X, Z>>(static_cast<math_eval_t<X, Z>>(val)));
  SD_PRINT_MATH_FUNC("sd_sin", val, result,Z);
  return result;
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_sqrt(X val) {
  Z result = static_cast<Z>(p_sqrt<math_eval_t<X, Z>>(static_cast<math_eval_t<X, Z>>(val)));
  SD_PRINT_MATH_FUNC("sd_sqrt", static_cast<Z>(val), result,Z);
  return result;
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_tanh(X val) {
  Z result = static_cast<Z>(p_tanh<math_eval_t<X, Z>>(static_cast<math_eval_t<X, Z>>(val)));
  SD_PRINT_MATH_FUNC("sd_tanh", val, result,Z);
  return result;
}

template <typename T>
SD_HOST_DEVICE SD_INLINE T sd_rotl(T val, T shift) {
  T result = p_rotl<T>(val, shift);
  SD_PRINT_MATH_FUNC2("sd_rotl", val, shift, result,T);
  return result;
}

template <typename T>
SD_HOST_DEVICE SD_INLINE T sd_rotr(T val, T shift) {
  T result = p_rotr<T>(val, shift);
  SD_PRINT_MATH_FUNC2("sd_rotr", val, shift, result,T);
  return result;
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_erf(X val) {
  Z result = static_cast<Z>(p_erf<math_eval_t<X, Z>>(static_cast<math_eval_t<X, Z>>(val)));
  SD_PRINT_MATH_FUNC("sd_erf", val, result,Z);
  return result;
}

template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_erfc(X val) {
  Z result = static_cast<Z>(p_erfc<math_eval_t<X, Z>>(static_cast<math_eval_t<X, Z>>(val)));
  SD_PRINT_MATH_FUNC("sd_erfc", val, result,Z);
  return result;
}

template <typename T>
SD_HOST_DEVICE SD_INLINE  void  sd_swap(T& val1, T& val2) {
  T temp = val1;
  val1 = val2;
  val2 = temp;
};

// Gamma(a): Cody's rational approximation of Gamma(1 + z) on z in [0, 1), the recurrence up to 12,
// exp(lgamma) beyond, and the reflection Gamma(a) = pi / (sin(pi a) Gamma(1 - a)) below 0. Below 1 the
// result is Gamma(1 + a) / a with z = a itself: forming 1 + a and subtracting 1 again drops a's low bits
// (all of them below 1e-16), and the old 1 / (a (1 + gamma a)) for a below 0.001 erred by up to 6.6e-7.
template <typename X, typename Z>
SD_HOST_DEVICE SD_INLINE Z sd_gamma(X a) {
  Z result;
  if (a < X(0.0)) {
    const double x = static_cast<double>(a);
    result = Z(kernel::kPi / (sinPiReduced(x) * sd_gamma<double, double>(1.0 - x)));
  } else if (a < X(12.0)) {
    const double x = static_cast<double>(a);
    double y = x;
    int n = 0;
    bool argWasLessThanOne = y < 1.0;

    if (!argWasLessThanOne) {
      n = sd::sd_cast<double, int>(floor(y)) - 1;
      y -= n;
    }

    constexpr auto p = kernel::kGammaNumerator;
    constexpr auto q = kernel::kGammaDenominator;

    double num = 0.0;
    double den = 1.0;

    const double z = argWasLessThanOne ? x : y - 1;
    for (auto i = 0; i < 8; i++) {
      num = (num + p[i]) * z;
      den = den * z + q[i];
    }
    double result_temp = num / den + 1.0;

    if (argWasLessThanOne) {
      result_temp /= x;
    } else {
      for (auto i = 0; i < n; i++) result_temp *= y++;
    }
    result = Z(result_temp);
  } else {
    if (a > 171.624) {
      result = Z(DOUBLE_MAX_VALUE);
    } else {
      result = sd::math::sd_exp<Z, Z>(sd::math::sd_lgamma<X, Z>(a));
    }
  }
  SD_PRINT_MATH_FUNC("sd_gamma", a, result,Z);
  return result;
}

// CUDA-specific atomics section (continued in next part due to length)
#if defined(__CUDACC__)
namespace atomics {

SD_DEVICE SD_INLINE int atomicCAS(int* address, int compare, int val);
SD_DEVICE SD_INLINE unsigned int atomicCAS(unsigned int* address, unsigned int compare, unsigned int val);

// Type conversion functions
SD_DEVICE SD_INLINE int __float_as_int(float val) {
  return *reinterpret_cast<int*>(&val);
}

SD_DEVICE SD_INLINE float __int_as_float(int val) {
  return *reinterpret_cast<float*>(&val);
}

SD_DEVICE SD_INLINE long long int __double_as_longlong(double val) {
  return *reinterpret_cast<long long int*>(&val);
}

SD_DEVICE SD_INLINE double __longlong_as_double(long long int val) {
  return *reinterpret_cast<double*>(&val);
}

SD_DEVICE SD_INLINE unsigned short atomicCAS(unsigned short* address, unsigned short compare, unsigned short val) {
  unsigned int* base_address = (unsigned int*)((size_t)address & ~2);
  unsigned int long_compare = compare;
  unsigned int long_val = val;

  unsigned int shift = ((size_t)address & 2) * 8;
  unsigned int mask = 0xffff << shift;

  long_compare = long_compare << shift;
  long_val = long_val << shift;

  unsigned int old = *base_address, assumed;

  do {
    assumed = old;
    old = atomicCAS(base_address, assumed,
                    (assumed & ~mask) | (long_val & mask));
  } while (assumed != old);

  return (unsigned short)((old & mask) >> shift);
}

template <typename T>
SD_DEVICE SD_INLINE T __sync_val_compare_and_swap_custom(T* address, T compare, T val) {
  T old;
  bool success;
  do {
    old = *address;
    if (old != compare) {
      return old;
    }
    __threadfence();
    success = (compare == __ldcg(address));  // Volatile load
    if (success) {
      *address = val;
    }
    __threadfence();
  } while (!success);
  return old;
}

// Specializations for common types
SD_DEVICE SD_INLINE int __sync_val_compare_and_swap_custom(int* address, int compare, int val) {
  return __sync_val_compare_and_swap_custom<int>(address, compare, val);
}

SD_DEVICE SD_INLINE unsigned int __sync_val_compare_and_swap_custom(unsigned int* address, unsigned int compare, unsigned int val) {
  return __sync_val_compare_and_swap_custom<unsigned int>(address, compare, val);
}

SD_DEVICE SD_INLINE unsigned long long __sync_val_compare_and_swap_custom(unsigned long long* address, unsigned long long compare, unsigned long long val) {
  return __sync_val_compare_and_swap_custom<unsigned long long>(address, compare, val);
}

SD_DEVICE SD_INLINE float __sync_val_compare_and_swap_custom(float* address, float compare, float val) {
  return __sync_val_compare_and_swap_custom<float>(address, compare, val);
}

SD_DEVICE SD_INLINE double __sync_val_compare_and_swap_custom(double* address, double compare, double val) {
  return __sync_val_compare_and_swap_custom<double>(address, compare, val);
}

// SD_INLINE atomicCAS implementations for integer types: delegate to CUDA hardware ::atomicCAS
// so every CAS-based 8/16/32/64-bit atomic inside sd::math::atomics is genuinely atomic across threads.
SD_DEVICE SD_INLINE int atomicCAS(int* address, int compare, int val) {
  return ::atomicCAS(address, compare, val);
}

SD_DEVICE SD_INLINE unsigned int atomicCAS(unsigned int* address, unsigned int compare, unsigned int val) {
  return ::atomicCAS(address, compare, val);
}

SD_DEVICE SD_INLINE unsigned long long int atomicCAS(unsigned long long int* address,
                                                     unsigned long long int compare,
                                                     unsigned long long int val) {
  return ::atomicCAS(address, compare, val);
}

SD_DEVICE SD_INLINE unsigned long atomicCAS(unsigned long* address,
                                            unsigned long compare,
                                            unsigned long val) {
  if constexpr (sizeof(unsigned long) == sizeof(unsigned long long int)) {
    return static_cast<unsigned long>(::atomicCAS(reinterpret_cast<unsigned long long int*>(address),
                                                  static_cast<unsigned long long int>(compare),
                                                  static_cast<unsigned long long int>(val)));
  } else {
    return static_cast<unsigned long>(::atomicCAS(reinterpret_cast<unsigned int*>(address),
                                                  static_cast<unsigned int>(compare),
                                                  static_cast<unsigned int>(val)));
  }
}

template <typename T>
SD_INLINE SD_DEVICE T sd_atomicAdd(T* address, T val);

template <typename T>
SD_INLINE SD_DEVICE T sd_atomicSub(T* address, T val);
template <typename T>
SD_INLINE SD_DEVICE T sd_atomicMul(T* address, T val);
template <typename T>
SD_INLINE SD_DEVICE T sd_atomicDiv(T* address, T val);

template <typename T>
SD_INLINE SD_DEVICE T sd_atomicMin(T* address, T val);
template <typename T>
SD_INLINE SD_DEVICE T sd_atomicMax(T* address, T val);

template <typename T>
SD_INLINE SD_DEVICE T sd_atomicCAS(T* address, T compare, T val);

SD_DEVICE SD_INLINE uint16_t sd_bits16(float16 value) { return value.data.getX(); }
SD_DEVICE SD_INLINE uint16_t sd_bits16(bfloat16 value) { return value._data; }

// One 32-bit CAS loop atomically replaces the 16-bit float element at address with update(current) and returns the
// element's previous value. The element is the upper half of its aligned word when address & 2 (little-endian); the
// other half is carried through unchanged. Elements move as bits (fromBits / sd_bits16), never as converted values.
template <typename T, typename Update>
SD_DEVICE SD_INLINE T sd_atomicUpdate16(T* address, Update update) {
  static_assert(sizeof(T) == 2, "sd_atomicUpdate16 updates a 16-bit element");
  const unsigned int shift = (reinterpret_cast<size_t>(address) & 2) ? 16u : 0u;
  unsigned int* word = reinterpret_cast<unsigned int*>(reinterpret_cast<char*>(address) - shift / 8u);
  unsigned int old = *word, assumed;
  do {
    assumed = old;
    const T current = T::fromBits(static_cast<uint16_t>(assumed >> shift));
    const unsigned int fresh =
        (assumed & ~(0xFFFFu << shift)) | (static_cast<unsigned int>(sd_bits16(update(current))) << shift);
    old = ::atomicCAS(word, assumed, fresh);
  } while (assumed != old);
  return T::fromBits(static_cast<uint16_t>(old >> shift));
}

#ifdef HAS_INT32
template <>
SD_INLINE SD_DEVICE int32_t sd_atomicCAS<int32_t>(int32_t* address,int32_t compare, int32_t val) {
  return atomicCAS((int *) address, (int )compare,(int) val);
}
#endif // HAS_INT32

#ifdef HAS_UINT32
template <>
SD_INLINE SD_DEVICE uint32_t sd_atomicCAS<uint32_t>(uint32_t* address, uint32_t compare,uint32_t val) {
  return atomicCAS((int *)address, (int) compare,(int) val);
}
#endif // HAS_UINT32

SD_DEVICE SD_INLINE int atomicMin(int* address, int val) {
  int old = *address, assumed;
  do {
    assumed = old;
    old = atomicCAS(address, assumed, (val < assumed) ? val : assumed);
  } while (assumed != old);
  return old;
}

SD_DEVICE SD_INLINE unsigned int atomicMin(unsigned int* address, unsigned int val) {
  unsigned int old = *address, assumed;
  do {
    assumed = old;
    old = atomicCAS(address, assumed, (val < assumed) ? val : assumed);
  } while (assumed != old);
  return old;
}

SD_DEVICE SD_INLINE unsigned long long int atomicMin(unsigned long long int* address, unsigned long long int val) {
  unsigned long long int old = *address, assumed;
  do {
    assumed = old;
    old = atomicCAS(address, assumed, (val < assumed) ? val : assumed);
  } while (assumed != old);
  return old;
}

#ifdef HAS_INT32
template <>
inline SD_DEVICE int32_t sd_atomicMin<int32_t>(int32_t* address, int32_t val) {
  return atomicMin(address, val);
}
#endif // HAS_INT32

#ifdef HAS_UINT32
template <>
inline SD_DEVICE uint32_t sd_atomicMin<uint32_t>(uint32_t* address, uint32_t val) {
  return atomicMin(address, val);
}
#endif // HAS_UINT32

// Generic wrapper for atomicCAS
template <typename T>
inline SD_DEVICE T sd_atomicCAS(T* address, T compare, T val) {
  // Default implementation using atomicCAS directly
  return atomicCAS(address, compare, val);
}

#ifdef HAS_UINT8
template <>
inline SD_DEVICE uint8_t sd_atomicCAS<uint8_t>(uint8_t* address, uint8_t compare, uint8_t val) {
  unsigned int* address_as_uint = reinterpret_cast<unsigned int*>(reinterpret_cast<char*>(address) - (reinterpret_cast<size_t>(address) & 3));
  unsigned int old, assumed, fresh;
  int shift = (reinterpret_cast<size_t>(address) & 3) * 8;

  old = *address_as_uint;
  do {
    fresh = old;
    if ((static_cast<unsigned int>(compare) == ((old >> shift) & 0xFF))) {
      fresh = (old & ~(0xFF << shift)) | (static_cast<unsigned int>(val) << shift);
    }

    assumed = old;
    old = atomicCAS(address_as_uint, assumed, fresh);
  } while (assumed != old);

  return (old >> shift) & 0xFF;
}
#endif // HAS_UINT8

// Specialization for float
#ifdef HAS_FLOAT32
template <>
inline SD_DEVICE float sd_atomicCAS<float>(float* address, float compare, float val) {
  int* address_as_int = reinterpret_cast<int*>(address);
  int old = *address_as_int, assumed;
  int compare_as_int = __float_as_int(compare);
  int val_as_int = __float_as_int(val);

  do {
    assumed = old;
    old = atomicCAS(address_as_int, assumed, (assumed == compare_as_int) ? val_as_int : assumed);
  } while (assumed != old);

  return __int_as_float(old);
}
#endif // HAS_FLOAT32

#ifdef HAS_UINT64
template <>
inline SD_DEVICE uint64_t sd_atomicCAS<uint64_t>(uint64_t* address, uint64_t compare, uint64_t val) {
  unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
  return atomicCAS(address_as_ull, static_cast<unsigned long long int>(compare), static_cast<unsigned long long int>(val));
}
#endif // HAS_UINT64

#ifdef HAS_UINT16
template <>
inline SD_DEVICE uint16_t sd_atomicCAS<uint16_t>(uint16_t* address, uint16_t compare, uint16_t val) {
  unsigned int* address_as_uint = reinterpret_cast<unsigned int*>(reinterpret_cast<char*>(address) - (reinterpret_cast<size_t>(address) & 2));
  unsigned int old, assumed, fresh;

  old = *address_as_uint;
  do {
    if (reinterpret_cast<size_t>(address) & 2) {
      fresh = (old & 0xFFFF) | ((static_cast<unsigned int>(compare) == (old >> 16)) ? (static_cast<unsigned int>(val) << 16) : (old & 0xFFFF0000));
    } else {
      fresh = (old & 0xFFFF0000) | ((static_cast<unsigned int>(compare) == (old & 0xFFFF)) ? static_cast<unsigned int>(val) : (old & 0xFFFF));
    }

    assumed = old;
    old = atomicCAS(address_as_uint, assumed, fresh);
  } while (assumed != old);

  return (reinterpret_cast<size_t>(address) & 2) ? (old >> 16) : (old & 0xFFFF);
}
#endif // HAS_UINT16

#ifdef HAS_INT16
template <>
inline SD_DEVICE int16_t sd_atomicCAS<int16_t>(int16_t* address, int16_t compare, int16_t val) {
  int* address_as_uint = reinterpret_cast<int*>(reinterpret_cast<char*>(address) - (reinterpret_cast<size_t>(address) & 2));
  int old, assumed, fresh;

  old = *address_as_uint;
  do {
    if (reinterpret_cast<size_t>(address) & 2) {
      fresh = (old & 0xFFFF) | ((static_cast<unsigned int>(compare) == (old >> 16)) ? (static_cast<unsigned int>(val) << 16) : (old & 0xFFFF0000));
    } else {
      fresh = (old & 0xFFFF0000) | ((static_cast<unsigned int>(compare) == (old & 0xFFFF)) ? static_cast<unsigned int>(val) : (old & 0xFFFF));
    }

    assumed = old;
    old = atomicCAS(address_as_uint, assumed, fresh);
  } while (assumed != old);

  return (reinterpret_cast<size_t>(address) & 2) ? (old >> 16) : (old & 0xFFFF);
}
#endif // HAS_INT16

#ifdef HAS_LONG
template <>
inline SD_DEVICE sd::LongType sd_atomicCAS<sd::LongType>(sd::LongType* address, sd::LongType compare, sd::LongType val) {
  unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
  unsigned long long int compare_as_ull = static_cast<unsigned long long int>(compare);
  unsigned long long int val_as_ull = static_cast<unsigned long long int>(val);

  unsigned long long int old_as_ull = atomicCAS(address_as_ull, compare_as_ull, val_as_ull);

  return static_cast<sd::LongType>(old_as_ull);
}
#endif // HAS_LONG

#ifdef HAS_DOUBLE
template <>
inline SD_DEVICE double sd_atomicCAS<double>(double* address, double compare, double val) {
  // Use reinterpret_cast to preserve address space qualifiers for both global and shared memory
  unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
  unsigned long long int compare_as_ull = __double_as_longlong(compare);
  unsigned long long int val_as_ull = __double_as_longlong(val);

  unsigned long long int old_as_ull = ::atomicCAS(address_as_ull, compare_as_ull, val_as_ull);

  return __longlong_as_double(old_as_ull);
}
#endif // HAS_DOUBLE

#ifdef HAS_INT8
template <>
inline SD_DEVICE int8_t sd_atomicCAS<int8_t>(int8_t* address, int8_t compare, int8_t val) {
  int* address_as_int = reinterpret_cast<int*>(reinterpret_cast<char*>(address) - (reinterpret_cast<size_t>(address) & 3));
  int old, assumed, fresh;
  int shift = (reinterpret_cast<size_t>(address) & 3) * 8;

  old = *address_as_int;
  do {
    fresh = old;
    if ((static_cast<int>(compare) == ((old >> shift) & 0xFF))) {
      fresh = (old & ~(0xFF << shift)) | (static_cast<int>(val) << shift);
    }

    assumed = old;
    old = atomicCAS(address_as_int, assumed, fresh);
  } while (assumed != old);

  return (old >> shift) & 0xFF;
}
#endif // HAS_INT8

#ifdef HAS_FLOAT16
template <>
inline __device__ float16 sd_atomicCAS<float16>(float16* address, float16 compare, float16 val) {
  // atomicCAS compares bit patterns.
  const uint16_t expected = sd_bits16(compare);
  return sd_atomicUpdate16(address, [=](float16 current) -> float16 { return sd_bits16(current) == expected ? val : current; });
}
#endif // HAS_FLOAT16

#ifdef HAS_BFLOAT16
template <>
inline SD_DEVICE bfloat16 sd_atomicCAS<bfloat16>(bfloat16* address, bfloat16 compare, bfloat16 val) {
  // atomicCAS compares bit patterns.
  const uint16_t expected = sd_bits16(compare);
  return sd_atomicUpdate16(address, [=](bfloat16 current) -> bfloat16 { return sd_bits16(current) == expected ? val : current; });
}
#endif // HAS_BFLOAT16

// Fallback implementation for __half_as_ushort
#ifdef HAS_FLOAT16
SD_DEVICE SD_INLINE unsigned short __half_as_ushort(float16 h) {
  return *reinterpret_cast<unsigned short*>(&h);
}

// Fallback implementation for __ushort_as_half
SD_DEVICE SD_INLINE float16 __ushort_as_half(unsigned short u) {
  return *reinterpret_cast<float16*>(&u);
}
#endif // HAS_FLOAT16

#ifdef HAS_FLOAT32
template <>
inline SD_DEVICE float sd_atomicMin<float>(float* address, float val) {
  // Use reinterpret_cast to preserve address space qualifiers for both global and shared memory
  int* address_as_int = reinterpret_cast<int*>(address);
  int old = __float_as_int(val), assumed;
  do {
    assumed = old;
    old = ::atomicCAS(address_as_int, assumed, __float_as_int(math::sd_min(val, __int_as_float(assumed))));
  } while (assumed != old);
  return __int_as_float(old);
}
#endif // HAS_FLOAT32

#ifdef HAS_DOUBLE
template <>
inline SD_DEVICE double sd_atomicMin<double>(double* address, double val) {
  // Use reinterpret_cast to preserve address space qualifiers for both global and shared memory
  unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
  unsigned long long int old = __double_as_longlong(val), assumed;
  do {
    assumed = old;
    old = ::atomicCAS(address_as_ull, assumed,
                      __double_as_longlong(math::sd_min(val, __longlong_as_double(assumed))));
  } while (assumed != old);
  return __longlong_as_double(old);
}
#endif // HAS_DOUBLE

#ifdef HAS_UINT64
template <>
inline SD_DEVICE uint64_t sd_atomicMin<uint64_t>(uint64_t* address, uint64_t val) {
#if __CUDA_ARCH__ >= 350
  // Use reinterpret_cast to preserve address space qualifiers
  return ::atomicMin(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(val));
#else
  // Fallback for older architectures
  unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
  unsigned long long int old = static_cast<unsigned long long>(val), assumed;
  do {
    assumed = old;
    old = ::atomicCAS(address_as_ull, assumed, math::sd_min(static_cast<unsigned long long>(val), assumed));
  } while (assumed != old);
  return old;
#endif
}
#endif // HAS_UINT64

#ifdef HAS_LONG
template <>
inline SD_DEVICE sd::LongType sd_atomicMin<sd::LongType>(sd::LongType* address, sd::LongType val) {
#if __CUDA_ARCH__ >= 350
  // Use reinterpret_cast to preserve address space qualifiers
  return static_cast<sd::LongType>(::atomicMin(reinterpret_cast<unsigned long long*>(address),
                                                static_cast<unsigned long long>(val)));
#else
  // Fallback for older architectures
  unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
  unsigned long long int old = static_cast<unsigned long long>(val), assumed;
  do {
    assumed = old;
    old = ::atomicCAS(address_as_ull, assumed,
                      static_cast<unsigned long long>(math::sd_min(val, static_cast<sd::LongType>(assumed))));
  } while (assumed != old);
  return static_cast<sd::LongType>(old);
#endif
}
#endif // HAS_LONG

#ifdef HAS_INT16
template <>
inline SD_DEVICE int16_t sd_atomicMin<int16_t>(int16_t* address, int16_t val) {
  int32_t temp = *address;
  *address = atomicMin(&temp, (int)val);
  return *address;
}
#endif // HAS_INT16

#ifdef HAS_FLOAT16
template <>
inline SD_DEVICE float16 sd_atomicMin<float16>(float16* address, float16 val) {
  return sd_atomicUpdate16(address, [=](float16 current) -> float16 { return sd::math::sd_min<float16>(current, val); });
}
#endif // HAS_FLOAT16

// Custom max functions
SD_DEVICE SD_INLINE int32_t sd_max(int32_t a, int32_t b) {
  return a > b ? a : b;
}

SD_DEVICE SD_INLINE uint32_t sd_max(uint32_t a, uint32_t b) {
  return a > b ? a : b;
}

#ifdef HAS_INT32
template <>
inline SD_DEVICE int32_t sd_atomicMax<int32_t>(int32_t* address, int32_t val) {
  int32_t old = *address, assumed;
  do {
    assumed = old;
    old = atomicCAS(address, assumed, sd_max(val, assumed));
  } while (assumed != old);
  return old;
}
#endif // HAS_INT32

#ifdef HAS_UINT32
template <>
SD_DEVICE SD_INLINE  uint32_t sd_atomicMax<uint32_t>(uint32_t* address, uint32_t val) {
  uint32_t old = *address, assumed;
  do {
    assumed = old;
    old = atomicCAS(address, assumed, sd_max(val, assumed));
  } while (assumed != old);
  return old;
}
#endif // HAS_UINT32

#ifdef HAS_UINT64
template <>
SD_DEVICE SD_INLINE  unsigned long sd_atomicMax<unsigned long>(unsigned long* address, unsigned long val) {
  uint32_t old = *address, assumed;
  do {
    assumed = old;
    old = atomicCAS(address, assumed, sd_max(val, assumed));
  } while (assumed != old);
  return old;
}
#endif // HAS_UINT64

#ifdef HAS_DOUBLE
template <>
SD_DEVICE SD_INLINE  double sd_atomicMax<double>(double* address, double val) {
  // Use reinterpret_cast to preserve address space qualifiers for both global and shared memory
  unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
  unsigned long long int old = __double_as_longlong(val), assumed;
  do {
    assumed = old;
    old = ::atomicCAS(address_as_ull, assumed,
                      __double_as_longlong(math::sd_max(val, __longlong_as_double(assumed))));
  } while (assumed != old);
  return __longlong_as_double(old);
}
#endif // HAS_DOUBLE

#ifdef HAS_FLOAT32
template <>
SD_DEVICE SD_INLINE  float sd_atomicMax<float>(float* address, float val) {
  // Use reinterpret_cast to preserve address space qualifiers for both global and shared memory
  int* address_as_int = reinterpret_cast<int*>(address);
  int old = __float_as_int(val), assumed;
  do {
    assumed = old;
    old = ::atomicCAS(address_as_int, assumed, __float_as_int(math::sd_max(val, __int_as_float(assumed))));
  } while (assumed != old);
  return __int_as_float(old);
}
#endif // HAS_FLOAT32

#ifdef HAS_UINT8
template <>
SD_DEVICE SD_INLINE  uint8_t sd_atomicMin<uint8_t>(uint8_t* address, uint8_t val) {
  uint32_t temp = *address;
  *address = atomicMin(&temp, (uint32_t)val);
  return *address;
}
#endif // HAS_UINT8

#ifdef HAS_INT8
template <>
SD_DEVICE SD_INLINE  int8_t sd_atomicMin<int8_t>(int8_t* address, int8_t val) {
  int32_t temp = *address;
  *address = atomicMin(&temp, (int)val);
  return *address;
}
#endif // HAS_INT8

#ifdef HAS_UINT16
template <>
SD_DEVICE SD_INLINE uint16_t sd_atomicMin<uint16_t>(uint16_t* address, uint16_t val) {
  uint32_t temp = *address;
  *address = atomicMin(&temp, (uint32_t)val);
  return *address;
}
#endif // HAS_UINT16

#ifdef HAS_BFLOAT16
template <>
inline SD_DEVICE bfloat16 sd_atomicMin<bfloat16>(bfloat16* address, bfloat16 val) {
  return sd_atomicUpdate16(address, [=](bfloat16 current) -> bfloat16 { return sd::math::sd_min<bfloat16>(current, val); });
}
#endif // HAS_BFLOAT16

// Custom max functions
SD_DEVICE SD_INLINE  uint8_t sd_max(uint8_t a, uint8_t b) {
  return a > b ? a : b;
}

SD_DEVICE SD_INLINE int8_t sd_max(int8_t a, int8_t b) {
  return a > b ? a : b;
}

// Simplified __byte_perm for uint8_t operations
SD_DEVICE SD_INLINE unsigned int __byte_perm_uint8(unsigned int a, unsigned int b, unsigned int selector) {
  unsigned int result;
  unsigned int byte_index = selector & 0x3;

  if (selector & 0x4) {
    // Extract byte from b
    result = (b >> (byte_index * 8)) & 0xFF;
  } else {
    // Extract byte from a
    result = (a >> (byte_index * 8)) & 0xFF;
  }

  return result;
}

#ifdef HAS_UINT8
template <>
inline SD_DEVICE uint8_t sd_atomicMax<uint8_t>(uint8_t* address, uint8_t val) {
  unsigned int* base_address = (unsigned int*)((size_t)address & ~3);
  unsigned int selectors[] = {0x3214, 0x3240, 0x3410, 0x4210};
  unsigned int sel = selectors[(size_t)address & 3];
  unsigned int old, assumed, max_, new_;

  old = *base_address;
  do {
    assumed = old;
    max_ = sd_max((uint8_t)(__byte_perm_uint8(old, 0, ((size_t)address & 3) | 0x4440)), val);
    new_ = __byte_perm_uint8(old, max_, sel);
    old = atomicCAS(base_address, assumed, new_);
  } while (assumed != old);

  return (uint8_t)(__byte_perm_uint8(old, 0, ((size_t)address & 3) | 0x4440));
}
#endif // HAS_UINT8

// Custom implementation of __byte_perm
SD_DEVICE SD_INLINE unsigned int __byte_perm(unsigned int a, unsigned int b, unsigned int selector) {
  unsigned int result = 0;
  for (int i = 0; i < 4; ++i) {
    unsigned int byteSel = (selector >> (i * 4)) & 0xF;
    unsigned int byte;
    if (byteSel < 4)
      byte = (a >> (byteSel * 8)) & 0xFF;
    else if (byteSel < 8)
      byte = (b >> ((byteSel - 4) * 8)) & 0xFF;
    else
      byte = 0;
    result |= byte << (i * 8);
  }
  return result;
}

#ifdef HAS_INT8
template <>
inline SD_DEVICE int8_t sd_atomicMax<int8_t>(int8_t* address, int8_t val) {
  unsigned int* base_address = (unsigned int*)((size_t)address & ~3);
  unsigned int selectors[] = {0x3214, 0x3240, 0x3410, 0x4210};
  unsigned int sel = selectors[(size_t)address & 3];
  unsigned int old, assumed, max_, new_;

  old = *base_address;
  do {
    assumed = old;
    max_ = sd_max((int8_t)(__byte_perm(old, 0, ((size_t)address & 3) | 0x4440)), val);
    new_ = __byte_perm(old, max_, sel);
    old = atomicCAS(base_address, assumed, new_);
  } while (assumed != old);

  return (int8_t)(__byte_perm(old, 0, ((size_t)address & 3) | 0x4440));
}
#endif // HAS_INT8

// AtomicMax signatures
SD_DEVICE SD_INLINE int atomicMax(int* address, int val);
SD_DEVICE SD_INLINE unsigned int atomicMax(unsigned int* address, unsigned int val);
SD_DEVICE SD_INLINE unsigned long long int atomicMax(unsigned long long int* address, unsigned long long int val);

// Custom atomicMax for 16-bit types
SD_DEVICE SD_INLINE uint16_t atomicMax(uint16_t* address, uint16_t val) {
  unsigned int* base_address = (unsigned int*)((size_t)address & ~2);
  unsigned int offset = ((size_t)address & 2) << 3;
  unsigned int mask = 0xFFFF << offset;
  unsigned int old = *base_address, assumed;

  do {
    assumed = old;
    uint16_t current = (old & mask) >> offset;
    uint16_t maximum = current > val ? current : val;
    unsigned int new_val = (old & ~mask) | (maximum << offset);
    old = atomicCAS(base_address, assumed, new_val);
  } while (assumed != old);

  return (old & mask) >> offset;
}

SD_DEVICE SD_INLINE int16_t atomicMax(int16_t* address, int16_t val) {
  unsigned int* base_address = (unsigned int*)((size_t)address & ~2);
  unsigned int offset = ((size_t)address & 2) << 3;
  unsigned int mask = 0xFFFF << offset;
  unsigned int old = *base_address, assumed;

  do {
    assumed = old;
    int16_t current = (old & mask) >> offset;
    int16_t maximum = current > val ? current : val;
    unsigned int new_val = (old & ~mask) | ((unsigned short)maximum << offset);
    old = atomicCAS(base_address, assumed, new_val);
  } while (assumed != old);

  return (int16_t)((old & mask) >> offset);
}

#ifdef HAS_UINT16
// Updated sd_atomicMax implementations
template <>
inline SD_DEVICE uint16_t sd_atomicMax<uint16_t>(uint16_t* address, uint16_t val) {
  return atomicMax(address, val);
}
#endif // HAS_UINT16

#ifdef HAS_INT16
template <>
inline SD_DEVICE int16_t sd_atomicMax<int16_t>(int16_t* address, int16_t val) {
  return atomicMax(address, val);
}
#endif // HAS_INT16

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_DEVICE float16 sd_atomicMax<float16>(float16* address, float16 val) {
  return sd_atomicUpdate16(address, [=](float16 current) -> float16 { return sd::math::sd_max<float16>(current, val); });
}
#endif // HAS_FLOAT16

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_DEVICE bfloat16 sd_atomicMax<bfloat16>(bfloat16* address, bfloat16 val) {
  return sd_atomicUpdate16(address, [=](bfloat16 current) -> bfloat16 { return sd::math::sd_max<bfloat16>(current, val); });
}
#endif // HAS_BFLOAT16

#ifdef HAS_LONG
template <>
inline SD_DEVICE sd::LongType sd_atomicMax<sd::LongType>(sd::LongType* address, sd::LongType val) {
  // Use reinterpret_cast to preserve address space qualifiers for both global and shared memory
  unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);

  unsigned long long int old = *address_as_ull, assumed;
  do {
    assumed = old;
    old = ::atomicCAS(address_as_ull, assumed,
                      static_cast<unsigned long long>(sd::math::sd_max<LongType>(val, static_cast<sd::LongType>(assumed))));
  } while (assumed != old);
  return static_cast<sd::LongType>(old);
}
#endif // HAS_LONG

// On Linux x86_64, uint64_t == unsigned long, so the unsigned long specialization
// above (line ~1830) already covers uint64_t. Only compile this when they differ
// (e.g., Windows where uint64_t = unsigned long long).
#if defined(HAS_UINT64) && !defined(__linux__)
template <>
inline SD_DEVICE uint64_t sd_atomicMax<uint64_t>(uint64_t* address, uint64_t val) {
  unsigned long long* address_as_ull = reinterpret_cast<unsigned long long*>(address);
  unsigned long long old = *address_as_ull, assumed;
  do {
    assumed = old;
    old = ::atomicCAS(address_as_ull, assumed,
                      static_cast<unsigned long long>(math::sd_max<uint64_t>(val, static_cast<uint64_t>(assumed))));
  } while (assumed != old);
  return static_cast<uint64_t>(old);
}
#endif // HAS_UINT64

#ifdef HAS_DOUBLE
template <>
inline SD_DEVICE double sd_atomicAdd<double>(double* address, double val) {
#if __CUDA_ARCH__ >= 600
  // Use native atomicAdd for double on compute capability 6.0+
  // This properly handles both global and shared memory address spaces
  return ::atomicAdd(address, val);
#else
  // Fallback for older architectures using CAS loop
  // Use reinterpret_cast to preserve address space qualifiers
  unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
  unsigned long long int old = *address_as_ull, assumed;
  do {
    assumed = old;
    old = ::atomicCAS(address_as_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
  return __longlong_as_double(old);
#endif
}
#endif // HAS_DOUBLE

#ifdef HAS_LONG
// Use CUDA's native atomicAdd for LongType (int64_t / unsigned long long) - available on all compute capabilities
template <>
inline SD_DEVICE sd::LongType sd_atomicAdd<sd::LongType>(sd::LongType* address, sd::LongType val) {
  // Use reinterpret_cast to preserve address space qualifiers for both global and shared memory
  // CUDA native atomicAdd for unsigned long long handles both global and shared memory
  return static_cast<sd::LongType>(::atomicAdd(
      reinterpret_cast<unsigned long long int*>(address),
      static_cast<unsigned long long int>(val)));
}

// Only define sd_atomicAdd<long> when long is 32-bit (different from sd::LongType which is int64_t)
// On 64-bit Linux, long is 64-bit and equals int64_t, causing duplicate definition
#if LONG_MAX == 2147483647L
template <>
inline SD_DEVICE long sd_atomicAdd<long>(long* address, long val) {
  // For 32-bit long, use CUDA's native atomicAdd for int
  return static_cast<long>(::atomicAdd(
      reinterpret_cast<int*>(address),
      static_cast<int>(val)));
}
#endif // LONG_MAX == 2147483647L

#endif // HAS_LONG

// Use CUDA's native atomicAdd for uint32_t (available on all compute capabilities)
// Native atomicAdd properly handles address space qualifiers for both global and shared memory
SD_DEVICE SD_INLINE uint32_t sd_native_atomicAdd(uint32_t* address, uint32_t val) {
  return atomicAdd(reinterpret_cast<unsigned int*>(address), static_cast<unsigned int>(val));
}

// Use CUDA's native atomicAdd for uint64_t (available on all compute capabilities for unsigned long long)
// Native atomicAdd properly handles address space qualifiers for both global and shared memory
SD_DEVICE SD_INLINE uint64_t sd_native_atomicAdd(uint64_t* address, uint64_t val) {
  return atomicAdd(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(val));
}

#ifdef HAS_UINT32
// Use CUDA's native atomicAdd for uint32_t (unsigned int) - available on all compute capabilities
template <>
inline SD_DEVICE uint32_t sd_atomicAdd<uint32_t>(uint32_t* address, uint32_t val) {
  // CUDA native atomicAdd for unsigned int handles both global and shared memory
  return ::atomicAdd(reinterpret_cast<unsigned int*>(address), static_cast<unsigned int>(val));
}
#endif // HAS_UINT32

#ifdef HAS_UINT64
// Use CUDA's native atomicAdd for uint64_t (unsigned long long) - available on all compute capabilities
template <>
inline SD_DEVICE uint64_t sd_atomicAdd<uint64_t>(uint64_t* address, uint64_t val) {
  // CUDA native atomicAdd for unsigned long long handles both global and shared memory
  return ::atomicAdd(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(val));
}
#endif // HAS_UINT64

#ifdef HAS_FLOAT16
template <>
inline SD_DEVICE float16 sd_atomicAdd<float16>(float16* address, float16 val) {
#if __CUDA_ARCH__ >= 700 && CUDA_VERSION_MAJOR >= 10
  // Native atomicAdd for __half on compute capability 7.0+.
  return float16(::atomicAdd(reinterpret_cast<__half*>(address), val.data));
#else
  return sd_atomicUpdate16(address, [=](float16 current) -> float16 { return current + val; });
#endif
}
#endif // HAS_FLOAT16

#ifdef HAS_BFLOAT16
template <>
inline SD_DEVICE bfloat16 sd_atomicAdd<bfloat16>(bfloat16* address, bfloat16 val) {
  return sd_atomicUpdate16(address, [=](bfloat16 current) -> bfloat16 { return current + val; });
}
#endif // HAS_BFLOAT16

template <typename T>
static SD_INLINE SD_DEVICE T internal_16bit_atomicAdd(T* address, T val) {
  size_t shift = ((size_t)address & 2);
  int* base_address = (int*)((char*)address - shift);

  union I16PAIR {
    struct {
      T H;
      T L;
    } B;
    int W;

    SD_HOST_DEVICE
    I16PAIR(){};

    SD_HOST_DEVICE
    ~I16PAIR(){};
  };

  I16PAIR pairNew, pairOld, pairAssumed;

  // Seed the CAS with the word in memory: the first iteration copies the neighbour half from pairOld, and a union
  // member that was never written is indeterminate.
  pairOld.W = *base_address;
  if (reinterpret_cast<int*>(address) == base_address) {
    do {
      pairNew.B.L = pairOld.B.L;
      pairNew.B.H = pairOld.B.H + val;
      pairAssumed.W = pairOld.W;

      pairOld.W = atomicCAS(base_address, pairAssumed.W, pairNew.W);
    } while (pairAssumed.W != pairOld.W);

    return (T)pairOld.B.H;
  } else {
    do {
      pairNew.B.H = pairOld.B.H;
      pairNew.B.L = pairOld.B.L + val;
      pairAssumed.W = pairOld.W;
      pairOld.W = atomicCAS(base_address, pairAssumed.W, pairNew.W);

    } while (pairAssumed.W != pairOld.W);

    return (T)pairOld.B.L;
  }
}

#ifdef HAS_INT16
template <>
inline SD_DEVICE int16_t sd_atomicAdd<int16_t>(int16_t* address, int16_t val) {
  return internal_16bit_atomicAdd<int16_t>(address, val);
}
#endif // HAS_INT16

#ifdef HAS_UINT16
template <>
inline SD_DEVICE uint16_t sd_atomicAdd<uint16_t>(uint16_t* address, uint16_t val) {
  return internal_16bit_atomicAdd<uint16_t>(address, val);
}
#endif // HAS_UINT16

// Custom atomicAdd for int8_t
SD_DEVICE SD_INLINE int8_t atomicAdd(int8_t* address, int8_t val) {
  unsigned int* base_address = (unsigned int*)((size_t)address & ~3);
  unsigned int shift = ((size_t)address & 3) * 8;
  unsigned int mask = 0xFF << shift;

  unsigned int assumed, old, sum;
  old = *base_address;

  do {
    assumed = old;
    // val's byte, shifted as unsigned: a negative int shifted left is undefined in C++17. The mask keeps bits
    // [shift, shift + 8), where both forms agree modulo 2^32.
    sum = (assumed & mask) + (static_cast<unsigned int>(static_cast<uint8_t>(val)) << shift);
    sum = (sum & mask) | (assumed & ~mask);
    old = atomicCAS(base_address, assumed, sum);
  } while (assumed != old);

  return (int8_t)((old & mask) >> shift);
}

// Custom atomicAdd for uint8_t
SD_DEVICE SD_INLINE uint8_t atomicAdd(uint8_t* address, uint8_t val) {
  unsigned int* base_address = (unsigned int*)((size_t)address & ~3);
  unsigned int shift = ((size_t)address & 3) * 8;
  unsigned int mask = 0xFF << shift;

  unsigned int assumed, old, sum;
  old = *base_address;

  do {
    assumed = old;
    sum = (assumed & mask) + (val << shift);
    sum = (sum & mask) | (assumed & ~mask);
    old = atomicCAS(base_address, assumed, sum);
  } while (assumed != old);

  return (uint8_t)((old & mask) >> shift);
}

#ifdef HAS_INT8
// Updated sd_atomicAdd implementation for int8_t
template <>
inline SD_DEVICE int8_t sd_atomicAdd<int8_t>(int8_t* address, int8_t val) {
  return atomicAdd(address, val);
}
#endif // HAS_INT8

#ifdef HAS_UINT8
// Updated sd_atomicAdd implementation for uint8_t
template <>
inline SD_DEVICE uint8_t sd_atomicAdd<uint8_t>(uint8_t* address, uint8_t val) {
  return atomicAdd(address, val);
}
#endif // HAS_UINT8

#ifdef HAS_BOOL
// bool += is a saturating OR. A plain read-modify-write races under contention (undefined), so the byte is set through a
// CAS on its aligned 32-bit word, as the int8 atomicAdd does. Returns the updated value, as before.
template <>
inline SD_DEVICE bool sd_atomicAdd<bool>(bool* address, bool val) {
  unsigned int* base_address = (unsigned int*)((size_t)address & ~3);
  const unsigned int shift = ((size_t)address & 3) * 8;
  const unsigned int mask = 0xFFu << shift;
  unsigned int old = *base_address;
  if (val) {
    unsigned int assumed;
    do {
      assumed = old;
      const unsigned int updated = (assumed & ~mask) | (1u << shift);
      if (updated == assumed) break;
      old = atomicCAS(base_address, assumed, updated);
    } while (assumed != old);
  }
  return val || ((old & mask) != 0);
}
#endif // HAS_BOOL

#ifdef HAS_DOUBLE
template <>
inline SD_DEVICE double sd_atomicSub<double>(double* address, double val) {
  return sd_atomicAdd<double>(address, -val);
}

template <>
inline SD_DEVICE double sd_atomicMul<double>(double* address, double val) {
  // Use reinterpret_cast to preserve address space qualifiers for both global and shared memory
  unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
  unsigned long long int old = *address_as_ull, assumed;
  do {
    assumed = old;
    old = ::atomicCAS(address_as_ull, assumed, __double_as_longlong(val * __longlong_as_double(assumed)));
  } while (assumed != old);
  return __longlong_as_double(old);
}

template <>
inline SD_DEVICE double sd_atomicDiv<double>(double* address, double val) {
  return sd_atomicMul<double>(address, 1. / val);
}
#endif // HAS_DOUBLE

// CUDA provides native atomicAdd for float and int on all compute capabilities
// DO NOT define custom atomicAdd for these types - it would shadow CUDA's native implementation
// and cause address space qualifier issues with shared memory

#ifdef HAS_FLOAT32
// Use CUDA's native atomicAdd for float (available on all compute capabilities)
// Native atomicAdd properly handles address space qualifiers for both global and shared memory
template <>
inline SD_DEVICE float sd_atomicAdd<float>(float* address, float val) {
  return ::atomicAdd(address, val);  // Use global namespace to ensure CUDA's native atomicAdd
}

template <>
inline SD_DEVICE float sd_atomicSub<float>(float* address, float val) {
  return sd_atomicAdd<float>(address, -val);
}

template <>
inline SD_DEVICE float sd_atomicMul<float>(float* address, float val) {
  // Use reinterpret_cast to preserve address space qualifiers for both global and shared memory
  int* address_as_int = reinterpret_cast<int*>(address);
  int old = *address_as_int, assumed;
  do {
    assumed = old;
    old = ::atomicCAS(address_as_int, assumed, __float_as_int(val * __int_as_float(assumed)));
  } while (assumed != old);
  return __int_as_float(old);
}

template <>
inline SD_DEVICE float sd_atomicDiv<float>(float* address, float val) {
  return sd_atomicMul<float>(address, 1.f / val);
}
#endif // HAS_FLOAT32

#ifdef HAS_INT32
// Use CUDA's native atomicAdd for int32_t (int) - available on all compute capabilities
template <>
inline SD_DEVICE int32_t sd_atomicAdd<int32_t>(int32_t* address, int32_t val) {
  // CUDA native atomicAdd for int handles both global and shared memory
  return ::atomicAdd(reinterpret_cast<int*>(address), static_cast<int>(val));
}
#endif // HAS_INT32

// Forward declaration for internal_16bit_atomicMul
template <typename T>
static SD_INLINE SD_DEVICE T internal_16bit_atomicMul(T* address, T val);

#ifdef HAS_FLOAT16
template <>
inline SD_DEVICE float16 sd_atomicSub<float16>(float16* address, float16 val) {
  return sd_atomicAdd<float16>(address, -val);
}

template <>
inline SD_DEVICE float16 sd_atomicDiv<float16>(float16* address, float16 val) {
  return internal_16bit_atomicMul<float16>(address, (float16)1.f / val);
}
#endif // HAS_FLOAT16

#ifdef HAS_BFLOAT16
template <>
inline SD_DEVICE bfloat16 sd_atomicSub<bfloat16>(bfloat16* address, bfloat16 val) {
  return sd_atomicAdd<bfloat16>(address, -val);
}

template <>
inline SD_DEVICE bfloat16 sd_atomicMul<bfloat16>(bfloat16* address, bfloat16 val) {
  return internal_16bit_atomicMul<bfloat16>(address, val);
}

template <>
inline SD_DEVICE bfloat16 sd_atomicDiv<bfloat16>(bfloat16* address, bfloat16 val) {
  return internal_16bit_atomicMul<bfloat16>(address, (bfloat16)1 / val);
}
#endif // HAS_BFLOAT16

#ifdef HAS_INT8
template <>
inline SD_DEVICE int8_t sd_atomicMul<int8_t>(int8_t* address, int8_t val) {
  unsigned int* base_address = (unsigned int*)((size_t)address & ~3);
  unsigned int selectors[] = {0x3214, 0x3240, 0x3410, 0x4210};
  unsigned int sel = selectors[(size_t)address & 3];
  unsigned int old, assumed, mul, new_;

  old = *base_address;

  do {
    assumed = old;
    mul = val * (int8_t)__byte_perm(old, 0, ((size_t)address & 3) | 0x4440);
    new_ = __byte_perm(old, mul, sel);

    if (new_ == old) break;

    old = atomicCAS(base_address, assumed, new_);
  } while (assumed != old);
  return (int8_t)old;
}
#endif // HAS_INT8

#ifdef HAS_UINT8
template <>
inline SD_DEVICE unsigned char sd_atomicMul<unsigned char>(unsigned char* address, unsigned char val) {
  unsigned int* base_address = (unsigned int*)((size_t)address & ~3);
  unsigned int selectors[] = {0x3214, 0x3240, 0x3410, 0x4210};
  unsigned int sel = selectors[(size_t)address & 3];
  unsigned int old, assumed, mul, new_;

  old = *base_address;

  do {
    assumed = old;
    mul = val * (uint8_t)__byte_perm(old, 0, ((size_t)address & 3) | 0x4440);
    new_ = __byte_perm(old, mul, sel);

    if (new_ == old) break;

    old = atomicCAS(base_address, assumed, new_);
  } while (assumed != old);
  return (uint8_t)old;
}
#endif // HAS_UINT8

// One 16-bit lane's product for internal_16bit_atomicMul. An integral T promotes to int, where uint16_t * uint16_t (up
// to 65535^2) overflows: the product runs in int's wrapping arithmetic (math/WrappingArithmetic.h) and narrows to T
// once, the same low 16 bits, defined. float16 and bfloat16 multiply through their own operator, as before.
template <typename T>
static SD_INLINE SD_DEVICE T internal_16bit_product(T a, T b) {
  if constexpr (std::is_integral<T>::value) {
    using Wrapping = sd::WrappingArithmeticOf<int>;
    return static_cast<T>(static_cast<Wrapping>(a) * static_cast<Wrapping>(b));
  } else {
    return a * b;
  }
}

template <typename T>
static SD_INLINE SD_DEVICE T internal_16bit_atomicMul(T* address, T val) {
  size_t shift = ((size_t)address & 2);
  int* base_address = (int*)((char*)address - shift);

  union I16PAIR {
    struct {
      T H;
      T L;
    } B;
    int W;

    SD_HOST_DEVICE
    I16PAIR(){};

    SD_HOST_DEVICE
    ~I16PAIR(){};
  };

  I16PAIR pairNew, pairOld, pairAssumed;

  // Seed the CAS with the word in memory (see internal_16bit_atomicAdd).
  pairOld.W = *base_address;
  if (reinterpret_cast<int*>(address) == base_address) {
    do {
      pairNew.B.L = pairOld.B.L;
      pairNew.B.H = internal_16bit_product<T>(pairOld.B.H, val);
      pairAssumed.W = pairOld.W;

      pairOld.W = atomicCAS(base_address, pairAssumed.W, pairNew.W);
    } while (pairAssumed.W != pairOld.W);

    return (T)pairOld.B.H;
  } else {
    do {
      pairNew.B.H = pairOld.B.H;
      pairNew.B.L = internal_16bit_product<T>(pairOld.B.L, val);
      pairAssumed.W = pairOld.W;
      pairOld.W = atomicCAS(base_address, pairAssumed.W, pairNew.W);

    } while (pairAssumed.W != pairOld.W);

    return (T)pairOld.B.L;
  }
}

#ifdef HAS_INT16
template <>
inline SD_DEVICE int16_t sd_atomicMul<int16_t>(int16_t* address, int16_t val) {
  return internal_16bit_atomicMul<int16_t>(address, val);
}
#endif // HAS_INT16

#ifdef HAS_UINT16
template <>
inline SD_DEVICE uint16_t sd_atomicMul<uint16_t>(uint16_t* address, uint16_t val) {
  return internal_16bit_atomicMul<uint16_t>(address, val);
}
#endif // HAS_UINT16

#ifdef HAS_INT32
template <>
inline SD_DEVICE int sd_atomicMul<int>(int* address, int val) {
  int* res_address = address;
  int old = *res_address, assumed;
  // The product wraps in int's unsigned twin (math/WrappingArithmetic.h): a signed int product may overflow.
  using Wrapping = sd::WrappingArithmeticOf<int>;
  do {
    assumed = old;
    old = atomicCAS(res_address, assumed,
                    static_cast<int>(static_cast<Wrapping>(val) * static_cast<Wrapping>(assumed)));
  } while (assumed != old);
  return old;
}
#endif // HAS_INT32

#ifdef HAS_UINT32
template <>
inline SD_DEVICE unsigned int sd_atomicMul<unsigned int>(unsigned int* address, unsigned int val) {
  unsigned int old = *address, assumed;
  do {
    assumed = old;
    old = ::atomicCAS(address, assumed, val * assumed);
  } while (assumed != old);
  return old;
}
#endif // HAS_UINT32

#ifdef HAS_LONG
template <>
inline SD_DEVICE int64_t sd_atomicMul<int64_t>(int64_t* address, int64_t val) {
  // Use reinterpret_cast to preserve address space qualifiers for both global and shared memory
  unsigned long long int* res_address = reinterpret_cast<unsigned long long int*>(address);
  unsigned long long int old = *res_address, assumed;
  do {
    assumed = old;
    old = ::atomicCAS(res_address, assumed, static_cast<unsigned long long>(val) * assumed);
  } while (assumed != old);
  return static_cast<int64_t>(old);
}
#endif // HAS_LONG

#ifdef HAS_UINT64
template <>
inline SD_DEVICE uint64_t sd_atomicMul<uint64_t>(uint64_t* address, uint64_t val) {
  // Use reinterpret_cast to preserve address space qualifiers for both global and shared memory
  unsigned long long int* res_address = reinterpret_cast<unsigned long long int*>(address);
  unsigned long long int old = *res_address, assumed;
  do {
    assumed = old;
    old = ::atomicCAS(res_address, assumed, static_cast<unsigned long long>(val) * assumed);
  } while (assumed != old);
  return static_cast<uint64_t>(old);
}
#endif // HAS_UINT64

// Note: sd_atomicMul<sd::LongType> is not needed separately because sd::LongType is int64_t,
// and the sd_atomicMul<int64_t> specialization above handles it.

#ifdef HAS_FLOAT16
template <>
inline SD_DEVICE float16 sd_atomicMul<float16>(float16* address, float16 val) {
  return internal_16bit_atomicMul<float16>(address, val);
}
#endif // HAS_FLOAT16

}  // namespace atomics
#endif // __CUDACC__

}  // namespace math
}  // namespace sd

#endif /* TEMPLATEMATH_H_ */