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
//

#ifndef LIBND4J_PLATFORM_MATH_H
#define LIBND4J_PLATFORM_MATH_H
#include <math.h>
#include <math/LogarithmCompositions.h>
#include <system/op_boilerplate.h>
#include <types/saturating_cast.h>
#include <types/types.h>

#include <cmath>
#include <type_traits>

#ifdef __CUDACC__
#ifdef HAS_BFLOAT16
#include <types/bfloat16.h>
#endif
#ifdef HAS_FLOAT16
#include <types/float16.h>
#endif

#ifdef HAS_BFLOAT16
union BPAIR {
 struct {
   bfloat16 H;
   bfloat16 L;
 } B;
 int W;

 SD_HOST_DEVICE
 BPAIR(){};

 SD_HOST_DEVICE
 ~BPAIR(){};
};
#endif

#if CUDA_VERSION_MAJOR == 8
typedef union {
 struct {
   half H;
   half L;
 } B;
 int W;
} PAIR;
#else
struct HALFS {
 half H;
 half L;

 SD_HOST_DEVICE
 HALFS(){};

 SD_HOST_DEVICE
 ~HALFS(){};
};
union PAIR {
 HALFS B;
 int W;

 SD_HOST_DEVICE
 PAIR(){};

 SD_HOST_DEVICE
 ~PAIR() {}
};
#endif  // cuda_9

#else
#ifdef HAS_FLOAT16
#include <types/float16.h>
#endif

#endif


// Include SD_PRINT_MATH_FUNC and SD_PRINT_MATH_FUNC2 macros
#ifdef SD_PRINT_MATH
#include <cstdio>
#include <cstdint>  // Include for fixed-width integer types
// New sd_print_math2 functions for functions with two inputs

#define PRINT_IF_NECESSARY(funcName) \
  const char* envFuncName = std::getenv("PRINT_MATH_FUNCTION_NAME"); \
  if (envFuncName != nullptr && std::string(envFuncName) != "" && (funcName != nullptr && std::string(funcName) != "") && std::string(envFuncName) == (funcName)) { \
    StackTrace st; \
    st.load_here(); \
    Printer p; \
    p.print(st); \
  }

template <typename T>
SD_INLINE SD_HOST void sd_print_math2(const char* func_name, T input1, T input2, T output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<T>: input1 = %f, input2 = %f, output = %f\n",
         func_name, static_cast<double>(input1), static_cast<double>(input2), static_cast<double>(output));
  fflush(stdout);
}

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST void sd_print_math2(const char* func_name, double input1, double input2, double output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<double>: input1 = %f, input2 = %f, output = %f\n",
         func_name, static_cast<double>(input1), static_cast<double>(input2), static_cast<double>(output));
  fflush(stdout);
}
#endif

#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST void sd_print_math2(const char* func_name, float input1, float input2, float output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<float>: input1 = %f, input2 = %f, output = %f\n",
         func_name, static_cast<double>(input1), static_cast<double>(input2), static_cast<double>(output));
  fflush(stdout);
}
#endif

#ifdef HAS_UINT16
template <>
SD_INLINE SD_HOST void sd_print_math2<uint16_t>(const char* func_name, uint16_t input1, uint16_t input2, uint16_t output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<uint16_t>: input1 = %d, input2 = %d, output = %d\n", func_name, input1, input2, output);
  fflush(stdout);
}
#endif

// Specializations for integer types
#ifdef HAS_INT32
template <>
SD_INLINE SD_HOST void sd_print_math2<int>(const char* func_name, int input1, int input2, int output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<int>: input1 = %d, input2 = %d, output = %d\n", func_name, input1, input2, output);
  fflush(stdout);
}
#endif

#ifdef HAS_UINT32
template <>
SD_INLINE SD_HOST void sd_print_math2<uint32_t>(const char* func_name, uint32_t input1, uint32_t input2, uint32_t output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<uint32_t>: input1 = %d, input2 = %d, output = %d\n", func_name, input1, input2, output);
  fflush(stdout);
}
#endif

#ifdef HAS_FLOAT16
SD_INLINE SD_HOST void sd_print_math(const char* func_name, float16 input, float16 output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<float16>: input = %f, output = %f\n",
         func_name,
         static_cast<double>(input), static_cast<double>(output));
  fflush(stdout);
}
#endif

#ifdef HAS_BFLOAT16
SD_INLINE SD_HOST void sd_print_math(const char* func_name, bfloat16 input, bfloat16 output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<bfloat16>: input = %f, output = %f\n",
         func_name,
         static_cast<double>(input), static_cast<double>(output));
  fflush(stdout);
}
#endif

template <typename T>
SD_INLINE SD_HOST void sd_print_math(const char* func_name, T input, T output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<T>: input = %f, output = %f\n",
         func_name,
         static_cast<double>(input), static_cast<double>(output));
  fflush(stdout);
}

// Specializations for integer types
#ifdef HAS_INT32
template <>
SD_INLINE SD_HOST void sd_print_math<int>(const char* func_name, int input, int output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<int>: input = %d, output = %d\n", func_name, input, output);
  fflush(stdout);
}
#endif

#ifdef HAS_LONG
template <>
SD_INLINE SD_HOST void sd_print_math<long>(const char* func_name, long input, long output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<long>: input = %ld, output = %ld\n", func_name, input, output);
  fflush(stdout);
}
#endif

#ifdef HAS_UINT64
template <>
SD_INLINE SD_HOST void sd_print_math<unsigned long>(const char* func_name, unsigned long input, unsigned long output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<unsigned long>: input = %lu, output = %lu\n", func_name, input, output);
  fflush(stdout);
}

template <>
SD_INLINE SD_HOST void sd_print_math<long long>(const char* func_name, long long input, long long output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<long long>: input = %lld, output = %lld\n", func_name, input, output);
  fflush(stdout);
}

template <>
SD_INLINE SD_HOST void sd_print_math<unsigned long long>(const char* func_name, unsigned long long input, unsigned long long output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<unsigned long long>: input = %llu, output = %llu\n", func_name, input, output);
  fflush(stdout);
}
#endif

#ifdef HAS_INT16
template <>
SD_INLINE SD_HOST void sd_print_math<int16_t>(const char* func_name, int16_t input, int16_t output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<int16_t>: input = %d, output = %d\n", func_name, input, output);
  fflush(stdout);
}
#endif

#ifdef HAS_UINT16
template <>
SD_INLINE SD_HOST void sd_print_math<uint16_t>(const char* func_name, uint16_t input, uint16_t output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<uint16_t>: input = %u, output = %u\n", func_name, input, output);
  fflush(stdout);
}
#endif

#ifdef HAS_INT8
template <>
SD_INLINE SD_HOST void sd_print_math<int8_t>(const char* func_name, int8_t input, int8_t output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<int8_t>: input = %d, output = %d\n", func_name, input, output);
  fflush(stdout);
}
#endif

#ifdef HAS_UINT8
template <>
SD_INLINE SD_HOST void sd_print_math<uint8_t>(const char* func_name, uint8_t input, uint8_t output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<uint8_t>: input = %u, output = %u\n", func_name, input, output);
  fflush(stdout);
}
#endif

#ifdef HAS_UINT32
template <>
SD_INLINE SD_HOST void sd_print_math<uint32_t>(const char* func_name, uint32_t input, uint32_t output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<uint32_t>: input = %u, output = %u\n", func_name, input, output);
  fflush(stdout);
}
#endif

// Specializations for float16
#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST void sd_print_math(const char* func_name, float16 input, float16 output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<float16>: input = %f, output = %f\n", func_name, static_cast<float>(input), static_cast<float>(output));
  fflush(stdout);
}
#endif

// Specializations for bfloat16
#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST void sd_print_math<bfloat16>(const char* func_name, bfloat16 input, bfloat16 output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<bfloat16>: input = %f, output = %f\n", func_name, static_cast<float>(input), static_cast<float>(output));
  fflush(stdout);
}
#endif

// Specialization for bool
#ifdef HAS_BOOL
template <>
SD_INLINE SD_HOST void sd_print_math<bool>(const char* func_name, bool input, bool output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<bool>: input = %s, output = %s\n", func_name, input ? "true" : "false", output ? "true" : "false");
  fflush(stdout);
}
#endif

#ifdef HAS_UINT64
template <>
SD_INLINE SD_HOST void sd_print_math2<uint64_t>(const char* func_name, uint64_t input1, uint64_t input2, uint64_t output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<uint64_t>: input1 = %ld, input2 = %ld, output = %ld\n", func_name, input1, input2, output);
  fflush(stdout);
}
#endif

#ifdef HAS_LONG
template <>
SD_INLINE SD_HOST void sd_print_math2<long>(const char* func_name, long input1, long input2, long output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<long>: input1 = %ld, input2 = %ld, output = %ld\n", func_name, input1, input2, output);
  fflush(stdout);
}

template <>
SD_INLINE SD_HOST void sd_print_math2<long long>(const char* func_name, long long input1, long long input2, long long output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<long long>: input1 = %lld, input2 = %lld, output = %lld\n", func_name, input1, input2, output);
  fflush(stdout);
}
#endif

#ifdef HAS_UINT64
template <>
SD_INLINE SD_HOST void sd_print_math2<unsigned long long>(const char* func_name, unsigned long long input1, unsigned long long input2, unsigned long long output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<unsigned long long>: input1 = %llu, input2 = %llu, output = %llu\n", func_name, input1, input2, output);
  fflush(stdout);
}
#endif

#ifdef HAS_INT16
template <>
SD_INLINE SD_HOST void sd_print_math2<int16_t>(const char* func_name, int16_t input1, int16_t input2, int16_t output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<int16_t>: input1 = %d, input2 = %d, output = %d\n", func_name, input1, input2, output);
  fflush(stdout);
}
#endif

#ifdef HAS_INT8
template <>
SD_INLINE SD_HOST void sd_print_math2<int8_t>(const char* func_name, int8_t input1, int8_t input2, int8_t output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<int8_t>: input1 = %d, input2 = %d, output = %d\n", func_name, input1, input2, output);
  fflush(stdout);
}
#endif

#ifdef HAS_UINT8
template <>
SD_INLINE SD_HOST void sd_print_math2<uint8_t>(const char* func_name, uint8_t input1, uint8_t input2, uint8_t output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<uint8_t>: input1 = %u, input2 = %u, output = %u\n", func_name, input1, input2, output);
  fflush(stdout);
}
#endif

// Specializations for float16
#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST void sd_print_math2<float16>(const char* func_name, float16 input1, float16 input2, float16 output) {
#if defined(SD_GCC_FUNCTRACE)
  PRINT_IF_NECESSARY(func_name);
#endif
  printf("%s<float16>: input1 = %f, input2 = %f, output = %f\n",
         func_name, static_cast<float>(input1), static_cast<float>(input2), static_cast<float>(output));
  fflush(stdout);
}
#endif



#define SD_PRINT_MATH_FUNC(func_name, input, output,type) \
sd_print_math<type>(func_name, input, output);
#define SD_PRINT_MATH_FUNC2(func_name, input1, input2, output,type) \
sd_print_math2<type>(func_name, input1,input2, output);

#else
#define SD_PRINT_MATH_FUNC(func_name, input, output,type)
#define SD_PRINT_MATH_FUNC2(func_name, input1, input2, output,type)
#endif









namespace sd {
namespace math {
template <typename T>
SD_INLINE SD_HOST_DEVICE T p_exp(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_log(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_log2(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_log10(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_expm1(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_log1p(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_floor(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_ceil(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_round(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_round_prefer_ceil(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_round_prefer_floor(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_cos(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_cosh(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_acos(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_acosh(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_sin(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_sinh(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_asin(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_sqrt(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_tanh(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_erf(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_erfc(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_atan(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_tan(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_atanh(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_rint(T value);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_rotl(T value, T shift);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_rotr(T value, T shift);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_remainder(T val1, T val2);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_fmod(T val1, T val2);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_pow(T value, T power);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_fma(T a, T b, T c);

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_atan2(T val1, T val2);

// Function implementations with SD_PRINT_MATH_FUNC added

// p_exp (ADR-0196: float / float16 / bfloat16 use sd_expf_raw so native CPU, native CUDA,
// and every compiled / SIMD lane share one non-FMA bit-identical binary32 exp).
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_exp(float value) {
 float result = sd_expf_raw(value);
 SD_PRINT_MATH_FUNC("p_exp<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_exp(float16 val) {
#ifdef SD_NATIVE_HALFS
 float16 result = hexp(val.data);
#else
 float16 result = static_cast<float16>(sd_expf_raw((float)val));
#endif
 SD_PRINT_MATH_FUNC("p_exp<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_exp(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(sd_expf_raw((float)val));
 SD_PRINT_MATH_FUNC("p_exp<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_exp(double value) {
 double result = exp(value);
 SD_PRINT_MATH_FUNC("p_exp<double>", value, result,double);
 return result;
}
#endif

// The generic integer / bool / other non-float T forms below evaluate in double, never float:
// float's 24-bit significand rounds integer operands above 2^24 (sqrt of 2^30 - 1 would read
// 2^30 and truncate to 32768, not 32767), and double agrees with the double specialization.
// INT64/UINT64 operands above 2^53 still round in double.
template <typename T>
SD_INLINE SD_HOST_DEVICE T p_exp(T value) {
 T result = sd::sd_cast<double, T>(exp(static_cast<double>(value)));
 SD_PRINT_MATH_FUNC("p_exp<T>", value, result,T);
 return result;
}

// p_pow
#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_pow(float16 value, float16 power) {
 float16 result = static_cast<float16>(powf(static_cast<float>(value), static_cast<float>(power)));
 SD_PRINT_MATH_FUNC("p_pow<float16>", value, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_pow(bfloat16 value, bfloat16 power) {
 bfloat16 result = static_cast<bfloat16>(powf(static_cast<float>(value), static_cast<float>(power)));
 SD_PRINT_MATH_FUNC("p_pow<bfloat16>", value, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_pow(float value, float power) {
 float result = powf(value, power);
 SD_PRINT_MATH_FUNC("p_pow<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_pow(double value, double power) {
 double result = pow(value, power);
 SD_PRINT_MATH_FUNC("p_pow<double>", value, result,double);
 return result;
}
#endif

// Integer (non-bool) T: the exact integer power, computed in the integer domain and returned
// exactly whenever it fits in T -- never through a float pow, whose truncation is only as exact
// as that libm (CUDA libdevice pow is not correctly rounded: 3^1 read 2.999.. and truncated to 2),
// and never rounded through double (INT64 3^39 needs 62 bits). Deliberate saturation contract:
// a power beyond T's range is max(T), or min(T) for a negative result, identically on host and
// device -- the value sd_cast of the overflowing +-inf/huge float gave before. A negative
// exponent (signed T only): 0 -> max(T) (pow(0, -n) = +inf, saturated), |x| = 1 -> +-1 (-1 for
// x = -1 with odd n), otherwise 0 (|x^n| < 1 truncates toward zero). Every other T keeps the
// double evaluation the comment above p_exp<T> describes.
template <typename T>
SD_INLINE SD_HOST_DEVICE T p_pow(T value, T power) {
 if constexpr (std::is_integral<T>::value && !std::is_same<T, bool>::value) {
   using Wide = unsigned long long;
   using Unsigned = typename std::make_unsigned<T>::type;
   // max(T) as an unsigned magnitude; min(T)'s magnitude is one more for a signed T.
   constexpr Wide kMaxMagnitude = std::is_signed<T>::value ? static_cast<Wide>(static_cast<Unsigned>(~Unsigned{0}) >> 1)
                                                           : static_cast<Wide>(static_cast<Unsigned>(~Unsigned{0}));
   const T maxValue = static_cast<T>(kMaxMagnitude);
   bool negativeBase = false;
   Wide magnitude = 0;
   if constexpr (std::is_signed<T>::value) {
     negativeBase = value < 0;
     // |value| for every value, min(T) included: 2^(bits-1) is representable in Wide.
     magnitude = negativeBase ? Wide{0} - static_cast<Wide>(static_cast<long long>(value))
                              : static_cast<Wide>(value);
     if (power < 0) {
       T result;
       if (magnitude == 0) result = maxValue;
       else if (magnitude == 1) result = (negativeBase && (power & 1)) ? static_cast<T>(-1) : static_cast<T>(1);
       else result = static_cast<T>(0);
       SD_PRINT_MATH_FUNC("p_pow<T>", value, result, T);
       return result;
     }
   } else {
     magnitude = static_cast<Wide>(value);
   }
   T result;
   if (power == 0) {
     result = static_cast<T>(1);
   } else {
     const bool negativeResult = negativeBase && (power & 1);
     const Wide limit = negativeResult ? kMaxMagnitude + 1 : kMaxMagnitude;
     Wide exact = magnitude;  // 0^n = 0 and 1^n = 1 for n > 0
     bool overflow = false;
     if (magnitude > 1) {
       // Square-and-multiply on the magnitude. Once base^2 exceeds the limit with exponent bits
       // left, the next multiply (by base^2 or a higher square) must overflow; at most 64 rounds.
       Wide base = magnitude;
       Wide exponent = static_cast<Wide>(power);
       exact = 1;
       while (exponent != 0) {
         if (exponent & 1) {
           if (exact > limit / base) {
             overflow = true;
             break;
           }
           exact *= base;
         }
         exponent >>= 1;
         if (exponent == 0) break;
         if (base > limit / base) {
           overflow = true;
           break;
         }
         base *= base;
       }
     }
     if (overflow) {
       result = negativeResult ? static_cast<T>(static_cast<long long>(Wide{0} - (kMaxMagnitude + 1))) : maxValue;
     } else if (negativeResult) {
       result = static_cast<T>(static_cast<long long>(Wide{0} - exact));
     } else {
       result = static_cast<T>(exact);
     }
   }
   SD_PRINT_MATH_FUNC("p_pow<T>", value, result, T);
   return result;
 } else {
   T result = sd::sd_cast<double, T>(pow(static_cast<double>(value), static_cast<double>(power)));
   SD_PRINT_MATH_FUNC("p_pow<T>", value, result,T);
   return result;
 }
}

// p_fmod
#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_fmod(float16 value, float16 power) {
 float16 result = static_cast<float16>(fmodf(static_cast<float>(value), static_cast<float>(power)));
 SD_PRINT_MATH_FUNC("p_fmod<float16>", value, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_fmod(bfloat16 value, bfloat16 power) {
 bfloat16 result = static_cast<bfloat16>(fmodf(static_cast<float>(value), static_cast<float>(power)));
 SD_PRINT_MATH_FUNC("p_fmod<bfloat16>", value, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_fmod(float value, float power) {
 float result = fmodf(value, power);
 SD_PRINT_MATH_FUNC("p_fmod<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_fmod(double value, double power) {
 double result = fmod(value, power);
 SD_PRINT_MATH_FUNC("p_fmod<double>", value, result,double);
 return result;
}
#endif

// Integer T: exact in T, C's truncated %, with the points % leaves undefined
// following sd_quotient's x / 0 = 0 and MIN / -1 = MIN: x mod 0 = x and
// x mod -1 = 0. Neither divisor reaches %. Through float, operands above 2^24
// would round.
template <typename T>
SD_INLINE SD_HOST_DEVICE T p_fmod(T value, T power) {
 T result;
 if constexpr (std::is_integral<T>::value) {
   bool minusOne = false;
   if constexpr (std::is_signed<T>::value) minusOne = power == static_cast<T>(-1);
   result = power == static_cast<T>(0) ? value
            : minusOne                ? static_cast<T>(0)
                                      : static_cast<T>(value % power);
 } else {
   result = sd::sd_cast<double, T>(fmod(static_cast<double>(value), static_cast<double>(power)));
 }
 SD_PRINT_MATH_FUNC("p_fmod<T>", value, result,T);
 return result;
}

// p_fma: a * b + c with a single rounding (IEEE fused multiply-add). The
// fusion is explicit, so it holds independently of compiler contraction flags.
#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_fma(float16 a, float16 b, float16 c) {
 float16 result = static_cast<float16>(fmaf(static_cast<float>(a), static_cast<float>(b), static_cast<float>(c)));
 SD_PRINT_MATH_FUNC("p_fma<float16>", a, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_fma(bfloat16 a, bfloat16 b, bfloat16 c) {
 bfloat16 result = static_cast<bfloat16>(fmaf(static_cast<float>(a), static_cast<float>(b), static_cast<float>(c)));
 SD_PRINT_MATH_FUNC("p_fma<bfloat16>", a, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_fma(float a, float b, float c) {
 float result = fmaf(a, b, c);
 SD_PRINT_MATH_FUNC("p_fma<float>", a, result,float);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_fma(double a, double b, double c) {
 double result = fma(a, b, c);
 SD_PRINT_MATH_FUNC("p_fma<double>", a, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_fma(T a, T b, T c) {
 T result = sd::sd_cast<double, T>(fma(static_cast<double>(a), static_cast<double>(b), static_cast<double>(c)));
 SD_PRINT_MATH_FUNC("p_fma<T>", a, result,T);
 return result;
}

// p_atan2
#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_atan2(float16 value, float16 power) {
 float16 result = static_cast<float16>(atan2f(static_cast<float>(value), static_cast<float>(power)));
 SD_PRINT_MATH_FUNC("p_atan2<float16>", value, result,float16);
 return result;
}
#endif

#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_atan2(float value, float power) {
 float result = atan2f(value, power);
 SD_PRINT_MATH_FUNC("p_atan2<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_atan2(double value, double power) {
 double result = atan2(value, power);
 SD_PRINT_MATH_FUNC("p_atan2<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_atan2(T value, T power) {
 T result = sd::sd_cast<double, T>(atan2(static_cast<double>(value), static_cast<double>(power)));
 SD_PRINT_MATH_FUNC("p_atan2<T>", value, result,T);
 return result;
}

// p_remainder
#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_remainder(float16 value, float16 power) {
 float16 result = static_cast<float16>(remainderf(static_cast<float>(value), static_cast<float>(power)));
 SD_PRINT_MATH_FUNC("p_remainder<float16>", value, result,float16);
 return result;
}
#endif

#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_remainder(float value, float power) {
 float result = remainderf(value, power);
 SD_PRINT_MATH_FUNC("p_remainder<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_remainder(double value, double power) {
 double result = remainder(value, power);
 SD_PRINT_MATH_FUNC("p_remainder<double>", value, result,double);
 return result;
}
#endif

// Integer T: exact in T. x - n * y with n = x / y rounded to nearest, ties to
// even, from the truncated quotient q and remainder r: n = q + sign(r * y)
// once |r| passes |y| / 2, or reaches it with q odd. Then the result is r
// moved by |y| toward zero's other side, whose magnitude |y| - |r| <= |y| / 2
// fits T; the magnitudes are compared unsigned so |MIN| does not overflow.
// Unsigned T has no negative result to move to, so it wraps, as T's own
// x - n * y does. x mod 0 = x and x mod -1 = 0, as p_fmod.
template <typename T>
SD_INLINE SD_HOST_DEVICE T p_remainder(T value, T power) {
 T result;
 if constexpr (std::is_integral<T>::value) {
   bool minusOne = false;
   if constexpr (std::is_signed<T>::value) minusOne = power == static_cast<T>(-1);
   if (power == static_cast<T>(0)) {
     result = value;
   } else if (minusOne) {
     result = static_cast<T>(0);
   } else {
     const T q = static_cast<T>(value / power);
     const T r = static_cast<T>(value % power);
     if constexpr (std::is_signed<T>::value) {
       using U = typename std::make_unsigned<T>::type;
       const U absR = r < 0 ? static_cast<U>(U(0) - static_cast<U>(r)) : static_cast<U>(r);
       const U absY = power < 0 ? static_cast<U>(U(0) - static_cast<U>(power)) : static_cast<U>(power);
       const U rest = static_cast<U>(absY - absR);
       const bool away = absR > rest || (absR == rest && (q & 1) != 0);
       result = !away ? r : r < 0 ? static_cast<T>(rest) : static_cast<T>(U(0) - rest);
     } else {
       const T rest = static_cast<T>(power - r);
       const bool away = r > rest || (r == rest && (q & 1) != 0);
       result = away ? static_cast<T>(r - power) : r;
     }
   }
 } else {
   result = sd::sd_cast<double, T>(remainder(static_cast<double>(value), static_cast<double>(power)));
 }
 SD_PRINT_MATH_FUNC("p_remainder<T>", value, result,T);
 return result;
}

// p_log
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_log(float value) {
 // The float specialization computes in float by design: the zero substitute is SD_EPSILON (a double literal)
 // rounded to float, the same bits the implicit conversion produced.
 if (value == 0.0f)
   value = static_cast<float>(SD_EPSILON);
 float result = logf(value);
 SD_PRINT_MATH_FUNC("p_log<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_log(float16 val) {
#ifdef SD_NATIVE_HALFS
 if ((float)val == 0.0f)
   val = static_cast<float16>(SD_EPSILON);
 float16 result = hlog(val.data);
#else
 if (val == 0.0f)
   val = static_cast<float16>(SD_EPSILON);
 float16 result = static_cast<float16>(logf((float)val));
#endif
 SD_PRINT_MATH_FUNC("p_log<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_log(bfloat16 val) {
 if (val == 0.0f)
   val = static_cast<bfloat16>(SD_EPSILON);
 bfloat16 result = static_cast<bfloat16>(logf((float)val));
 SD_PRINT_MATH_FUNC("p_log<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_log(double value) {
 if (value == 0.0)
   value = SD_EPSILON;
 double result = log(value);
 SD_PRINT_MATH_FUNC("p_log<double>", value, result,double);
 return result;
}
#endif

// The zero-to-SD_EPSILON substitution and the logarithm run in double: in an integer T,
// static_cast<T>(SD_EPSILON) is 0 again, so log(0) became -inf and saturated to the type's
// minimum instead of log(SD_EPSILON), the policy every float specialization applies; and
// float holds only 24 bits, so an integer argument above 2^24 rounded before the logarithm.
// Double is exact for every integer of 32 bits or fewer; INT64/UINT64 values above 2^53
// still round once.
// A bool logarithm is always false (the LogX contract in ops.h): log(true) = 0, and false
// substitutes static_cast<bool>(SD_EPSILON) = true, so it is log(1) = 0 as well, not the
// log(SD_EPSILON) that a plain bool conversion would turn into true.
template <typename T>
SD_INLINE SD_HOST_DEVICE T p_log(T value) {
 T result;
 if constexpr (std::is_same<T, bool>::value) {
   result = false;
 } else {
   double dvalue = static_cast<double>(value);
   if (dvalue == 0.0)
     dvalue = SD_EPSILON;
   result = sd::sd_cast<double, T>(log(dvalue));
 }
 SD_PRINT_MATH_FUNC("p_log<T>", value, result,T);
 return result;
}

// p_log2 / p_log10 (ADR-0196): the project's own log2 / log10 (math/LogarithmCompositions.h's
// composeLogarithmInBase over the scalar lane: sd_log2_raw / sd_log10_raw), so CPU and CUDA native
// and every compiled lane return the same bits; no log2f / log2 / log10f / log10 or libdevice call.
// Faithful (< 1 ulp) at binary32, not correctly rounded (ADR-0196 decision 5). Policy stays here,
// above the leaf, exactly as before: a zero argument takes p_log's per-dtype substitute (float:
// SD_EPSILON rounded to float, the bits the implicit conversion produced; double and the generic
// overload: the double SD_EPSILON), and a bool logarithm is false. float takes the binary32 leaf and
// double the binary64 leaf; every other type (float16, bfloat16, the integers, FLOAT8 / FLOAT8_E5M2)
// widens exactly to double, takes the binary64 leaf and converts once, as it always has. No 16-bit
// type evaluates in binary32: that would narrow its compute (INC-b676396d13bd).
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_log2(float value) {
 if (value == 0.0f)
   value = static_cast<float>(SD_EPSILON);
 float result = sd_log2_raw(value);
 SD_PRINT_MATH_FUNC("p_log2<float>", value, result,float);
 return result;
}

template <>
SD_INLINE SD_HOST_DEVICE float p_log10(float value) {
 if (value == 0.0f)
   value = static_cast<float>(SD_EPSILON);
 float result = sd_log10_raw(value);
 SD_PRINT_MATH_FUNC("p_log10<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_log2(double value) {
 if (value == 0.0)
   value = SD_EPSILON;
 double result = sd_log2_raw(value);
 SD_PRINT_MATH_FUNC("p_log2<double>", value, result,double);
 return result;
}

template <>
SD_INLINE SD_HOST_DEVICE double p_log10(double value) {
 if (value == 0.0)
   value = SD_EPSILON;
 double result = sd_log10_raw(value);
 SD_PRINT_MATH_FUNC("p_log10<double>", value, result,double);
 return result;
}
#endif

// Substitutes and evaluates in double, and keeps a bool logarithm false, for the reasons
// given at p_log.
template <typename T>
SD_INLINE SD_HOST_DEVICE T p_log2(T value) {
 T result;
 if constexpr (std::is_same<T, bool>::value) {
   result = false;
 } else {
   double dvalue = static_cast<double>(value);
   if (dvalue == 0.0)
     dvalue = SD_EPSILON;
   result = sd::sd_cast<double, T>(sd_log2_raw(dvalue));
 }
 SD_PRINT_MATH_FUNC("p_log2<T>", value, result,T);
 return result;
}

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_log10(T value) {
 T result;
 if constexpr (std::is_same<T, bool>::value) {
   result = false;
 } else {
   double dvalue = static_cast<double>(value);
   if (dvalue == 0.0)
     dvalue = SD_EPSILON;
   result = sd::sd_cast<double, T>(sd_log10_raw(dvalue));
 }
 SD_PRINT_MATH_FUNC("p_log10<T>", value, result,T);
 return result;
}

// p_expm1 / p_log1p: the C99 expm1/log1p (std::expm1/std::log1p on the host,
// the CUDA math library's expm1f/expm1/log1pf/log1p on the device), which stay
// accurate near 0 where exp(x) - 1 and log(1 + x) cancel. No clamp and no
// epsilon substitution here: sd_expm1/sd_log1p (templatemath.h) apply the
// sd_exp/sd_log edge policies. float16/bfloat16 (and the generic fallback)
// evaluate in float and round once.
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_expm1(float value) {
 float result = expm1f(value);
 SD_PRINT_MATH_FUNC("p_expm1<float>", value, result,float);
 return result;
}

template <>
SD_INLINE SD_HOST_DEVICE float p_log1p(float value) {
 float result = log1pf(value);
 SD_PRINT_MATH_FUNC("p_log1p<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_expm1(double value) {
 double result = expm1(value);
 SD_PRINT_MATH_FUNC("p_expm1<double>", value, result,double);
 return result;
}

template <>
SD_INLINE SD_HOST_DEVICE double p_log1p(double value) {
 double result = log1p(value);
 SD_PRINT_MATH_FUNC("p_log1p<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_expm1(T value) {
 T result = sd::sd_cast<double, T>(expm1(static_cast<double>(value)));
 SD_PRINT_MATH_FUNC("p_expm1<T>", value, result,T);
 return result;
}

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_log1p(T value) {
 T result = sd::sd_cast<double, T>(log1p(static_cast<double>(value)));
 SD_PRINT_MATH_FUNC("p_log1p<T>", value, result,T);
 return result;
}

// p_floor
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_floor(float value) {
 float result = floorf(value);
 SD_PRINT_MATH_FUNC("p_floor<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_floor(float16 val) {
#ifdef SD_NATIVE_HALFS
 float16 result = hfloor(val.data);
#else
 float16 result = static_cast<float16>(floorf((float)val));
#endif
 SD_PRINT_MATH_FUNC("p_floor<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_floor(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(floorf((float)val));
 SD_PRINT_MATH_FUNC("p_floor<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_floor(double value) {
 double result = floor(value);
 SD_PRINT_MATH_FUNC("p_floor<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_floor(T value) {
 SD_PRINT_MATH_FUNC("p_floor<T>", value, value,T);
 return value;
}

// p_ceil
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_ceil(float value) {
 float result = ceilf(value);
 SD_PRINT_MATH_FUNC("p_ceil<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_ceil(float16 val) {
#ifdef SD_NATIVE_HALFS
 float16 result = hceil(val.data);
#else
 float16 result = static_cast<float16>(ceilf((float)val));
#endif
 SD_PRINT_MATH_FUNC("p_ceil<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_ceil(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(ceilf((float)val));
 SD_PRINT_MATH_FUNC("p_ceil<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_ceil(double value) {
 double result = ceil(value);
 SD_PRINT_MATH_FUNC("p_ceil<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_ceil(T value) {
 SD_PRINT_MATH_FUNC("p_ceil<T>", value, value,T);
 return value;
}

// p_round
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_round(float value) {
 float result = roundf(value);
 SD_PRINT_MATH_FUNC("p_round<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_round(float16 val) {
 float16 result = static_cast<float16>(roundf((float)val));
 SD_PRINT_MATH_FUNC("p_round<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_round(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(roundf((float)val));
 SD_PRINT_MATH_FUNC("p_round<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_round(double value) {
 double result = round(value);
 SD_PRINT_MATH_FUNC("p_round<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_round(T value) {
 SD_PRINT_MATH_FUNC("p_round<T>", value, value,T);
 return value;
}

// p_round_prefer_ceil
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_round_prefer_ceil(float value) {
 float result = roundf(value);
 SD_PRINT_MATH_FUNC("p_round_prefer_ceil<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_round_prefer_ceil(float16 val) {
 float16 result = static_cast<float16>(roundf((float)val));
 SD_PRINT_MATH_FUNC("p_round_prefer_ceil<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_round_prefer_ceil(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(roundf((float)val));
 SD_PRINT_MATH_FUNC("p_round_prefer_ceil<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_round_prefer_ceil(double value) {
 double result = round(value);
 SD_PRINT_MATH_FUNC("p_round_prefer_ceil<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_round_prefer_ceil(T value) {
 SD_PRINT_MATH_FUNC("p_round_prefer_ceil<T>", value, value,T);
 return value;
}

// p_round_prefer_floor
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_round_prefer_floor(float value) {
 float result;
 if (value == static_cast<int64_t>(value) + 0.5f) {
   result = floorf(value);
 } else {
   result = roundf(value);
 }
 SD_PRINT_MATH_FUNC("p_round_prefer_floor<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_round_prefer_floor(float16 val) {
 float float_val = static_cast<float>(val);
 float16 result;
 if (float_val == static_cast<int64_t>(float_val) + 0.5f) {
   result = static_cast<float16>(floorf(float_val));
 } else {
   result = static_cast<float16>(roundf(float_val));
 }
 SD_PRINT_MATH_FUNC("p_round_prefer_floor<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_round_prefer_floor(bfloat16 val) {
 float float_val = static_cast<float>(val);
 bfloat16 result;
 if (float_val == static_cast<int64_t>(float_val) + 0.5f) {
   result = static_cast<bfloat16>(floorf(float_val));
 } else {
   result = static_cast<bfloat16>(roundf(float_val));
 }
 SD_PRINT_MATH_FUNC("p_round_prefer_floor<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_round_prefer_floor(double value) {
 double result;
 if (value == static_cast<int64_t>(value) + 0.5) {
   result = floor(value);
 } else {
   result = round(value);
 }
 SD_PRINT_MATH_FUNC("p_round_prefer_floor<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_round_prefer_floor(T value) {
 SD_PRINT_MATH_FUNC("p_round_prefer_floor<T>", value, value,T);
 return value;
}

// p_rint
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_rint(float value) {
 float result = rintf(value);
 SD_PRINT_MATH_FUNC("p_rint<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_rint(float16 val) {
#ifdef SD_NATIVE_HALFS
 float16 result = hrint(val.data);
#else
 float16 result = static_cast<float16>(rintf((float)val));
#endif
 SD_PRINT_MATH_FUNC("p_rint<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_rint(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(rintf((float)val));
 SD_PRINT_MATH_FUNC("p_rint<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_rint(double value) {
 double result = rint(value);
 SD_PRINT_MATH_FUNC("p_rint<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_rint(T value) {
 SD_PRINT_MATH_FUNC("p_rint<T>", value, value,T);
 return value;
}

// p_cos
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_cos(float value) {
 float result = cosf(value);
 SD_PRINT_MATH_FUNC("p_cos<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_cos(float16 val) {
#ifdef SD_NATIVE_HALFS
 float16 result = hcos(val.data);
#else
 float16 result = static_cast<float16>(cosf((float)val));
#endif
 SD_PRINT_MATH_FUNC("p_cos<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_cos(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(cosf((float)val));
 SD_PRINT_MATH_FUNC("p_cos<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_cos(double value) {
 double result = cos(value);
 SD_PRINT_MATH_FUNC("p_cos<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_cos(T value) {
 T result = sd::sd_cast<double, T>(cos(static_cast<double>(value)));
 SD_PRINT_MATH_FUNC("p_cos<T>", value, result,T);
 return result;
}

// p_sin
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_sin(float value) {
 float result = sinf(value);
 SD_PRINT_MATH_FUNC("p_sin<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_sin(float16 val) {
#ifdef SD_NATIVE_HALFS
 float16 result = hsin(val.data);
#else
 float16 result = static_cast<float16>(sinf((float)val));
#endif
 SD_PRINT_MATH_FUNC("p_sin<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_sin(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(sinf((float)val));
 SD_PRINT_MATH_FUNC("p_sin<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_sin(double value) {
 double result = sin(value);
 SD_PRINT_MATH_FUNC("p_sin<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_sin(T value) {
 T result = sd::sd_cast<double, T>(sin(static_cast<double>(value)));
 SD_PRINT_MATH_FUNC("p_sin<T>", value, result,T);
 return result;
}

// p_sqrt
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_sqrt(float value) {
 float result = sqrtf(value);
 SD_PRINT_MATH_FUNC("p_sqrt<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_sqrt(float16 val) {
#ifdef SD_NATIVE_HALFS
 float16 result = hsqrt(val.data);
#else
 float16 result = static_cast<float16>(sqrtf((float)val));
#endif
 SD_PRINT_MATH_FUNC("p_sqrt<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_sqrt(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(sqrtf((float)val));
 SD_PRINT_MATH_FUNC("p_sqrt<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_sqrt(double value) {
 double result = sqrt(value);
 SD_PRINT_MATH_FUNC("p_sqrt<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_sqrt(T value) {
 T result = sd::sd_cast<double, T>(sqrt(static_cast<double>(value)));
 SD_PRINT_MATH_FUNC("p_sqrt<T>", value, result,T);
 return result;
}

// p_tanh (ADR-0196: float / float16 / bfloat16 use sd_tanhf_raw so native CPU, native CUDA,
// and every compiled / SIMD lane share one non-FMA bit-identical binary32 tanh).
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_tanh(float value) {
 float result = sd_tanhf_raw(value);
 SD_PRINT_MATH_FUNC("p_tanh<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_tanh(float16 val) {
 float16 result = static_cast<float16>(sd_tanhf_raw((float)val));
 SD_PRINT_MATH_FUNC("p_tanh<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_tanh(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(sd_tanhf_raw((float)val));
 SD_PRINT_MATH_FUNC("p_tanh<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_tanh(double value) {
 double result = tanh(value);
 SD_PRINT_MATH_FUNC("p_tanh<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_tanh(T value) {
 T result = sd::sd_cast<double, T>(tanh(static_cast<double>(value)));
 SD_PRINT_MATH_FUNC("p_tanh<T>", value, result,T);
 return result;
}

// p_erf
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_erf(float value) {
 float result = erff(value);
 SD_PRINT_MATH_FUNC("p_erf<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_erf(float16 val) {
 float16 result = static_cast<float16>(erff((float)val));
 SD_PRINT_MATH_FUNC("p_erf<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_erf(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(erff((float)val));
 SD_PRINT_MATH_FUNC("p_erf<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_erf(double value) {
 double result = erf(value);
 SD_PRINT_MATH_FUNC("p_erf<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_erf(T value) {
 T result = sd::sd_cast<double, T>(erf(static_cast<double>(value)));
 SD_PRINT_MATH_FUNC("p_erf<T>", value, result,T);
 return result;
}

// p_erfc
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_erfc(float value) {
 float result = erfcf(value);
 SD_PRINT_MATH_FUNC("p_erfc<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_erfc(float16 val) {
 float16 result = static_cast<float16>(erfcf((float)val));
 SD_PRINT_MATH_FUNC("p_erfc<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_erfc(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(erfcf((float)val));
 SD_PRINT_MATH_FUNC("p_erfc<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_erfc(double value) {
 double result = erfc(value);
 SD_PRINT_MATH_FUNC("p_erfc<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_erfc(T value) {
 T result = sd::sd_cast<double, T>(erfc(static_cast<double>(value)));
 SD_PRINT_MATH_FUNC("p_erfc<T>", value, result,T);
 return result;
}

// p_acos
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_acos(float value) {
 float result = acosf(value);
 SD_PRINT_MATH_FUNC("p_acos<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_acos(float16 val) {
 float16 result = static_cast<float16>(acosf((float)val));
 SD_PRINT_MATH_FUNC("p_acos<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_acos(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(acosf((float)val));
 SD_PRINT_MATH_FUNC("p_acos<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_acos(double value) {
 double result = acos(value);
 SD_PRINT_MATH_FUNC("p_acos<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_acos(T value) {
 T result = sd::sd_cast<double, T>(acos(static_cast<double>(value)));
 SD_PRINT_MATH_FUNC("p_acos<T>", value, result,T);
 return result;
}

// p_cosh
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_cosh(float value) {
 float result = coshf(value);
 SD_PRINT_MATH_FUNC("p_cosh<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_cosh(float16 val) {
 float16 result = static_cast<float16>(coshf((float)val));
 SD_PRINT_MATH_FUNC("p_cosh<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_cosh(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(coshf((float)val));
 SD_PRINT_MATH_FUNC("p_cosh<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_cosh(double value) {
 double result = cosh(value);
 SD_PRINT_MATH_FUNC("p_cosh<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_cosh(T value) {
 T result = sd::sd_cast<double, T>(cosh(static_cast<double>(value)));
 SD_PRINT_MATH_FUNC("p_cosh<T>", value, result,T);
 return result;
}

// p_acosh
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_acosh(float value) {
 float result = acoshf(value);
 SD_PRINT_MATH_FUNC("p_acosh<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_acosh(float16 val) {
 float16 result = static_cast<float16>(acoshf((float)val));
 SD_PRINT_MATH_FUNC("p_acosh<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_acosh(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(acoshf((float)val));
 SD_PRINT_MATH_FUNC("p_acosh<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_acosh(double value) {
 double result = acosh(value);
 SD_PRINT_MATH_FUNC("p_acosh<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_acosh(T value) {
 T result = sd::sd_cast<double, T>(acosh(static_cast<double>(value)));
 SD_PRINT_MATH_FUNC("p_acosh<T>", value, result,T);
 return result;
}

// p_sinh
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_sinh(float value) {
 float result = sinhf(value);
 SD_PRINT_MATH_FUNC("p_sinh<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_sinh(float16 val) {
 float16 result = static_cast<float16>(sinhf((float)val));
 SD_PRINT_MATH_FUNC("p_sinh<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_sinh(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(sinhf((float)val));
 SD_PRINT_MATH_FUNC("p_sinh<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_sinh(double value) {
 double result = sinh(value);
 SD_PRINT_MATH_FUNC("p_sinh<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_sinh(T value) {
 T result = sd::sd_cast<double, T>(sinh(static_cast<double>(value)));
 SD_PRINT_MATH_FUNC("p_sinh<T>", value, result,T);
 return result;
}

// p_asin
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_asin(float value) {
 float result = asinf(value);
 SD_PRINT_MATH_FUNC("p_asin<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_asin(float16 val) {
 float16 result = static_cast<float16>(asinf((float)val));
 SD_PRINT_MATH_FUNC("p_asin<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_asin(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(asinf((float)val));
 SD_PRINT_MATH_FUNC("p_asin<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_asin(double value) {
 double result = asin(value);
 SD_PRINT_MATH_FUNC("p_asin<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_asin(T value) {
 T result = sd::sd_cast<double, T>(asin(static_cast<double>(value)));
 SD_PRINT_MATH_FUNC("p_asin<T>", value, result,T);
 return result;
}

// p_atan
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_atan(float value) {
 float result = atanf(value);
 SD_PRINT_MATH_FUNC("p_atan<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_atan(float16 val) {
 float16 result = static_cast<float16>(atanf((float)val));
 SD_PRINT_MATH_FUNC("p_atan<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_atan(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(atanf((float)val));
 SD_PRINT_MATH_FUNC("p_atan<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_atan(double value) {
 double result = atan(value);
 SD_PRINT_MATH_FUNC("p_atan<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_atan(T value) {
 T result = sd::sd_cast<double, T>(atan(static_cast<double>(value)));
 SD_PRINT_MATH_FUNC("p_atan<T>", value, result,T);
 return result;
}

// p_tan
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_tan(float value) {
 float result = tanf(value);
 SD_PRINT_MATH_FUNC("p_tan<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_tan(float16 val) {
 float16 result = static_cast<float16>(tanf((float)val));
 SD_PRINT_MATH_FUNC("p_tan<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_tan(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(tanf((float)val));
 SD_PRINT_MATH_FUNC("p_tan<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_tan(double value) {
 double result = tan(value);
 SD_PRINT_MATH_FUNC("p_tan<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_tan(T value) {
 T result = sd::sd_cast<double, T>(tan(static_cast<double>(value)));
 SD_PRINT_MATH_FUNC("p_tan<T>", value, result,T);
 return result;
}

// p_atanh
#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float p_atanh(float value) {
 float result = atanhf(value);
 SD_PRINT_MATH_FUNC("p_atanh<float>", value, result,float);
 return result;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 p_atanh(float16 val) {
 float16 result = static_cast<float16>(atanhf((float)val));
 SD_PRINT_MATH_FUNC("p_atanh<float16>", val, result,float16);
 return result;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 p_atanh(bfloat16 val) {
 bfloat16 result = static_cast<bfloat16>(atanhf((float)val));
 SD_PRINT_MATH_FUNC("p_atanh<bfloat16>", val, result,bfloat16);
 return result;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double p_atanh(double value) {
 double result = atanh(value);
 SD_PRINT_MATH_FUNC("p_atanh<double>", value, result,double);
 return result;
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_atanh(T value) {
 T result = sd::sd_cast<double, T>(atanh(static_cast<double>(value)));
 SD_PRINT_MATH_FUNC("p_atanh<T>", value, result,T);
 return result;
}

// Rotational functions
// Rotation of T's bit pattern by count mod bits(T), the count read as an unsigned value of T's
// width (so a count of -1 rotates by bits(T) - 1). Runs in the unsigned type: an arithmetic right
// shift would smear a signed value's sign bit into the rotated-in bits, and a count of 0 would
// otherwise shift by bits(T), which is undefined.
template <typename T>
SD_INLINE SD_HOST_DEVICE T sdRotateBits(T value, T shift, bool left) {
  using U = typename std::make_unsigned<T>::type;
  constexpr unsigned bits = static_cast<unsigned>(sizeof(T) * 8);
  const U v = static_cast<U>(value);
  const unsigned s = static_cast<unsigned>(static_cast<U>(shift) & static_cast<U>(bits - 1));
  if (s == 0) return value;
  const U rotated = left ? static_cast<U>((v << s) | (v >> (bits - s))) : static_cast<U>((v >> s) | (v << (bits - s)));
  return static_cast<T>(rotated);
}

template <typename T>
SD_INLINE SD_HOST_DEVICE T _rotate_left(T value, T shift);

template <typename T>
SD_INLINE SD_HOST_DEVICE T _rotate_right(T value, T shift);

// Bool specializations (rotation of a single bit is a no-op)
#ifdef HAS_BOOL
template <>
SD_INLINE SD_HOST_DEVICE bool _rotate_left(bool value, bool shift) {
  SD_PRINT_MATH_FUNC("_rotate_left<bool>", value, value, bool);
  return value;
}

template <>
SD_INLINE SD_HOST_DEVICE bool _rotate_right(bool value, bool shift) {
  SD_PRINT_MATH_FUNC("_rotate_right<bool>", value, value, bool);
  return value;
}
#endif

#ifdef HAS_INT8
template <>
SD_INLINE SD_HOST_DEVICE int8_t _rotate_left(int8_t value, int8_t shift) {
 int8_t result = sdRotateBits<int8_t>(value, shift, true);
 SD_PRINT_MATH_FUNC("_rotate_left<int8_t>", value, result,int8_t);
 return result;
}

template <>
SD_INLINE SD_HOST_DEVICE int8_t _rotate_right(int8_t value, int8_t shift) {
 int8_t result = sdRotateBits<int8_t>(value, shift, false);
 SD_PRINT_MATH_FUNC("_rotate_right<int8_t>", value, result,int8_t);
 return result;
}



#endif

#ifdef HAS_UINT8
template <>
SD_INLINE SD_HOST_DEVICE uint8_t _rotate_left(uint8_t value, uint8_t shift) {
 uint8_t result = sdRotateBits<uint8_t>(value, shift, true);
 SD_PRINT_MATH_FUNC("_rotate_left<uint8_t>", value, result,uint8_t);
 return result;
}

template <>
SD_INLINE SD_HOST_DEVICE uint8_t _rotate_right(uint8_t value, uint8_t shift) {
 uint8_t result = sdRotateBits<uint8_t>(value, shift, false);
 SD_PRINT_MATH_FUNC("_rotate_right<uint8_t>", value, result,uint8_t);
 return result;
}

#include <climits>  // for CHAR_BIT

// Ensure 8-bit char environment
static_assert(CHAR_BIT == 8, "rotate<char> assumes 8-bit char.");

template <>
SD_INLINE SD_HOST_DEVICE char _rotate_left(char value, char shift) {
    const char result = sdRotateBits<char>(value, shift, true);
    SD_PRINT_MATH_FUNC("_rotate_left<char>", value, result, char);
    return result;
}

template <>
SD_INLINE SD_HOST_DEVICE char _rotate_right(char value, char shift) {
    const char result = sdRotateBits<char>(value, shift, false);
    SD_PRINT_MATH_FUNC("_rotate_right<char>", value, result, char);
    return result;
}

#endif

#ifdef HAS_INT16
template <>
SD_INLINE SD_HOST_DEVICE int16_t _rotate_left(int16_t value, int16_t shift) {
 int16_t result = sdRotateBits<int16_t>(value, shift, true);
 SD_PRINT_MATH_FUNC("_rotate_left<int16_t>", value, result,int16_t);
 return result;
}

template <>
SD_INLINE SD_HOST_DEVICE int16_t _rotate_right(int16_t value, int16_t shift) {
 int16_t result = sdRotateBits<int16_t>(value, shift, false);
 SD_PRINT_MATH_FUNC("_rotate_right<int16_t>", value, result,int16_t);
 return result;
}
#endif

#ifdef HAS_UINT16
template <>
SD_INLINE SD_HOST_DEVICE uint16_t _rotate_left(uint16_t value, uint16_t shift) {
 uint16_t result = sdRotateBits<uint16_t>(value, shift, true);
 SD_PRINT_MATH_FUNC("_rotate_left<uint16_t>", value, result,uint16_t);
 return result;
}

template <>
SD_INLINE SD_HOST_DEVICE uint16_t _rotate_right(uint16_t value, uint16_t shift) {
 uint16_t result = sdRotateBits<uint16_t>(value, shift, false);
 SD_PRINT_MATH_FUNC("_rotate_right<uint16_t>", value, result,uint16_t);
 return result;
}
#endif

#ifdef HAS_INT32
template <>
SD_INLINE SD_HOST_DEVICE int _rotate_left(int value, int shift) {
 int result = sdRotateBits<int>(value, shift, true);
 SD_PRINT_MATH_FUNC("_rotate_left<int>", value, result,int);
 return result;
}

template <>
SD_INLINE SD_HOST_DEVICE int _rotate_right(int value, int shift) {
 int result = sdRotateBits<int>(value, shift, false);
 SD_PRINT_MATH_FUNC("_rotate_right<int>", value, result,int);
 return result;
}
#endif

#ifdef HAS_UINT32
template <>
SD_INLINE SD_HOST_DEVICE uint32_t _rotate_left(uint32_t value, uint32_t shift) {
 uint32_t result = sdRotateBits<uint32_t>(value, shift, true);
 SD_PRINT_MATH_FUNC("_rotate_left<uint32_t>", value, result,uint32_t);
 return result;
}

template <>
SD_INLINE SD_HOST_DEVICE uint32_t _rotate_right(uint32_t value, uint32_t shift) {
 uint32_t result = sdRotateBits<uint32_t>(value, shift, false);
 SD_PRINT_MATH_FUNC("_rotate_right<uint32_t>", value, result,uint32_t);
 return result;
}
#endif

#ifdef HAS_INT64
template <>
SD_INLINE SD_HOST_DEVICE sd::LongType _rotate_left(sd::LongType value, sd::LongType shift) {
 sd::LongType result = sdRotateBits<sd::LongType>(value, shift, true);
 SD_PRINT_MATH_FUNC("_rotate_left<sd::LongType>", value, result,sd::LongType);
 return result;
}

template <>
SD_INLINE SD_HOST_DEVICE sd::LongType _rotate_right(sd::LongType value, sd::LongType shift) {
 sd::LongType result = sdRotateBits<sd::LongType>(value, shift, false);
 SD_PRINT_MATH_FUNC("_rotate_right<sd::LongType>", value, result,sd::LongType);
 return result;
}
#endif

#ifdef HAS_UINT64



// On macOS ARM64, unsigned long != uint64_t (unsigned long long), so we need
// a specialization for unsigned long that doesn't conflict with the template.
// On Linux ARM64/x86_64, unsigned long == uint64_t so this is the uint64_t specialization.
#if (defined(__APPLE__) && defined(__aarch64__)) || defined(_MSC_VER) || defined(__MINGW32__) || defined(__MINGW64__)
// Platforms where unsigned long != uint64_t:
// - macOS ARM64: uint64_t is unsigned long long
// - MSVC (Windows): unsigned long is 32-bit, uint64_t is unsigned long long
// - MinGW (Windows): same as MSVC — unsigned long is 32-bit
template <>
SD_INLINE SD_HOST_DEVICE unsigned long _rotate_left(unsigned long value, unsigned long shift) {
 unsigned long result = sdRotateBits<unsigned long>(value, shift, true);
 SD_PRINT_MATH_FUNC("_rotate_left<unsigned long>", value, result, unsigned long);
 return result;
}

template <>
SD_INLINE SD_HOST_DEVICE unsigned long _rotate_right(unsigned long value, unsigned long shift) {
 unsigned long result = sdRotateBits<unsigned long>(value, shift, false);
 SD_PRINT_MATH_FUNC("_rotate_right<unsigned long>", value, result, unsigned long);
 return result;
}
#else
// Linux/other: unsigned long == uint64_t, this IS the uint64_t specialization
template <>
SD_INLINE SD_HOST_DEVICE uint64_t _rotate_left(unsigned long value, unsigned long shift) {
 uint64_t result = sdRotateBits<unsigned long>(value, shift, true);
 SD_PRINT_MATH_FUNC("_rotate_left<uint64_t>", value, result, unsigned long);
 return result;
}

template <>
SD_INLINE SD_HOST_DEVICE unsigned long _rotate_right(unsigned long value, unsigned long shift) {
 uint64_t result = sdRotateBits<unsigned long>(value, shift, false);
 SD_PRINT_MATH_FUNC("_rotate_right<uint64_t>", value, result, unsigned long);
 return result;
}
#endif

// Add specializations for unsigned long long (sd::UnsignedLong typedef)
template <>
SD_INLINE SD_HOST_DEVICE unsigned long long _rotate_left(unsigned long long value, unsigned long long shift) {
 unsigned long long result = sdRotateBits<unsigned long long>(value, shift, true);
 SD_PRINT_MATH_FUNC("_rotate_left<unsigned long long>", value, result, unsigned long long);
 return result;
}

template <>
SD_INLINE SD_HOST_DEVICE unsigned long long _rotate_right(unsigned long long value, unsigned long long shift) {
 unsigned long long result = sdRotateBits<unsigned long long>(value, shift, false);
 SD_PRINT_MATH_FUNC("_rotate_right<unsigned long long>", value, result, unsigned long long);
 return result;
}

#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_rotl(T value, T shift) {
 T result = _rotate_left<T>(value, shift);
 SD_PRINT_MATH_FUNC("p_rotl<T>", value, result,T);
 return result;
}

template <typename T>
SD_INLINE SD_HOST_DEVICE T p_rotr(T value, T shift) {
 T result = _rotate_right<T>(value, shift);
 SD_PRINT_MATH_FUNC("p_rotr<T>", value, result,T);
 return result;
}

}  // namespace math
}  // namespace sd

#endif  // LIBND4J_PLATFORM_MATH_H