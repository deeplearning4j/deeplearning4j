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

#ifndef LIBND4J_FLOAT16_H
#define LIBND4J_FLOAT16_H
#include <system/common.h>
#include <types/round_to_odd.h>

#include <cfloat>
#include <iosfwd>
#include <iostream>
#include <type_traits>
#include <limits>

#if defined(__INTEL_COMPILER) || defined(SD_F16C)
#include <immintrin.h>
#endif

// Forward declarations to avoid circular dependencies
struct bfloat16;

#if defined(__CUDACC__)
#include <cuda_fp16.h>

#if CUDA_VERSION_MAJOR != 8
// CUDA_9 and above

struct ihalf : public __half {
 public:
  SD_HOST_DEVICE ihalf() : __half() {
    //
  }

  SD_INLINE SD_HOST_DEVICE unsigned short* getXP() { return &this->__x; }

  SD_INLINE SD_HOST_DEVICE unsigned short getX() const { return this->__x; }

  SD_INLINE SD_HOST_DEVICE void assign(const __half f) { this->__x = ((__half_raw*)&f)->x; }
};

#else
struct ihalf : public __half {
 public:
  SD_HOST_DEVICE ihalf() : __half() {
    //
  }

  SD_INLINE SD_HOST_DEVICE unsigned short* getXP() { return &this->x; }

  SD_INLINE SD_HOST_DEVICE unsigned short getX() const { return this->x; }

  SD_INLINE SD_HOST_DEVICE void assign(const __half f) { this->x = ((__half*)&f)->x; }
};
#endif  // CUDA_8

#else
struct alignas(2) __half {
 public:
  unsigned short x;
  inline unsigned short* getXP() { return &this->x; }

  inline unsigned short getX() const { return this->x; }
};

typedef __half half;
typedef __half ihalf;

#endif  // CUDA

static SD_INLINE SD_HOST_DEVICE int ishnan_(unsigned short h) { return (h & 0x7c00U) == 0x7c00U && (h & 0x03ffU) != 0; }

static SD_INLINE SD_HOST_DEVICE int ishinf_(unsigned short h) { return (h & 0x7c00U) == 0x7c00U && (h & 0x03ffU) == 0; }

// IEEE equality, as __hequ and float: NaN equals nothing, and -0 equals +0.
static SD_INLINE SD_HOST_DEVICE int ishequ_(unsigned short x, unsigned short y) {
  return ishnan_(x) == 0 && ishnan_(y) == 0 && (x == y || ((x | y) & 0x7fffU) == 0);
}

static SD_INLINE SD_HOST_DEVICE unsigned short hneg(unsigned short h) {
  h ^= 0x8000U;
  return h;
}

#if defined(__INTEL_COMPILER) || defined(SD_F16C)
//_Pragma("omp declare simd") inline
// F16C's vcvtph2ps keeps a NaN's sign and payload. Every half NaN widens to the
// one canonical 0x7fffffff instead (ADR-0154): CUDA's cvt.f32.f16 and the
// software path below give those bits, so every build and backend agrees.
// Branch-free (a lane mask), like the software path, so element loops vectorize.
SD_INLINE SD_HOST_DEVICE float cpu_ihalf2float(ihalf h) {
  const unsigned bits = h.getX();
  const unsigned isNan = 0u - static_cast<unsigned>(((bits & 0x7c00u) == 0x7c00u) & ((bits & 0x3ffu) != 0u));
  union {
    float f;
    unsigned i;
  } u;
  u.f = _cvtsh_ss(static_cast<unsigned short>(bits));
  u.i = (u.i & ~isNan) | (0x7fffffffu & isNan);
  return u.f;
}
#else
// Branch-free so element loops over half data vectorize: every class is computed and the
// result picked with all-ones lane masks (a ?: chain is not if-converted). Exact for all
// 65536 inputs; NaN widens to the canonical 0x7fffffff.
SD_INLINE SD_HOST_DEVICE float cpu_ihalf2float(ihalf h) {
  const unsigned bits = h.getX();
  const unsigned sign = (bits & 0x8000u) << 16;
  const unsigned exponent = (bits >> 10) & 0x1fu;
  const unsigned mantissa = bits & 0x3ffu;

  /* Normal: rebias the exponent from 15 to 127. */
  const unsigned normal = sign | (((bits & 0x7fffu) << 13) + ((127u - 15u) << 23));
  /* Denorm or zero: mantissa * 2^-24, exact in float. */
  union {
    float f;
    unsigned i;
  } sub;
  sub.f = static_cast<float>(static_cast<int>(mantissa)) * 5.9604644775390625e-8f;
  const unsigned subnormal = sign | sub.i;

  const unsigned isSub = 0u - static_cast<unsigned>(exponent == 0u);
  const unsigned isSpecial = 0u - static_cast<unsigned>(exponent == 0x1fu);
  const unsigned isNan = isSpecial & (0u - static_cast<unsigned>(mantissa != 0u));

  union {
    unsigned i;
    float f;
  } u;
  u.i = (normal & ~(isSub | isSpecial)) | (subnormal & isSub) |
        ((sign | 0x7f800000u) & isSpecial & ~isNan) | (0x7fffffffu & isNan);
  return u.f;
}
#endif

#if defined(__INTEL_COMPILER) || defined(SD_F16C)
//_Pragma("omp declare simd") inline
// F16C's vcvtps2ph keeps a NaN's sign and the top of its payload (quieted). Every
// float NaN narrows to the one canonical 0x7fff instead (ADR-0154): CUDA's
// __float2half_rn and the software path below give those bits, the narrow twin
// of the widen pin above. Every other value is vcvtps2ph's own round to nearest
// even (imm 0, MXCSR not consulted), which the software path matches bit for
// bit. Branch-free (a lane mask), like the widen, so element loops vectorize.
SD_INLINE SD_HOST_DEVICE ihalf cpu_float2ihalf_rn(float f) {
  union {
    float f;
    unsigned i;
  } u;
  u.f = f;
  const unsigned isNan = 0u - static_cast<unsigned>((u.i & 0x7fffffffu) > 0x7f800000u);
  const unsigned narrowed = static_cast<unsigned>(_cvtss_sh(f, 0));
  ihalf ret;
  ret.x = static_cast<unsigned short>((narrowed & ~isNan) | (0x7fffu & isNan));
  return ret;
}

#else
SD_INLINE SD_HOST_DEVICE ihalf cpu_float2ihalf_rn(float f) {
  ihalf ret;

  union {
    float f;
    int i;
  } u;
  u.f = f;
  unsigned x = u.i;
  unsigned u_val = (x & 0x7fffffff), remainder, shift, lsb, lsb_s1, lsb_m1;
  unsigned sign, exponent, mantissa;

  // Get rid of +NaN/-NaN case first.
  if (u_val > 0x7f800000) {
    *ret.getXP() = 0x7fffU;
    return ret;
  }

  sign = ((x >> 16) & 0x8000);

  // Get rid of +Inf/-Inf, +0/-0.
  if (u_val > 0x477fefff) {
    *ret.getXP() = sign | 0x7c00U;
    return ret;
  }
  if (u_val < 0x33000001) {
    *ret.getXP() = (sign | 0x0000);
    return ret;
  }

  exponent = ((u_val >> 23) & 0xff);
  mantissa = (u_val & 0x7fffff);

  if (exponent > 0x70) {
    shift = 13;
    exponent -= 0x70;
  } else {
    shift = 0x7e - exponent;
    exponent = 0;
    mantissa |= 0x800000;
  }
  lsb = (1 << shift);
  lsb_s1 = (lsb >> 1);
  lsb_m1 = (lsb - 1);

  // Round to nearest even.
  remainder = (mantissa & lsb_m1);
  mantissa >>= shift;
  if (remainder > lsb_s1 || (remainder == lsb_s1 && (mantissa & 0x1))) {
    ++mantissa;
    if (!(mantissa & 0x3ff)) {
      ++exponent;
      mantissa = 0;
    }
  }

  *ret.getXP() = (sign | (exponent << 10) | mantissa);

  return ret;
}
#endif

// Mixed-operand promotion for the templated arithmetic/comparison operators below.
// promote_type already ranks float16/bfloat16 (rank 6) below float (7) and double (8),
// exactly like the built-in float/double usual-arithmetic-conversion rule. type_promote.h
// declares sd::math::promote_type itself and must be included at global scope.
#include <types/type_promote.h>

struct alignas(2) float16 {
 private:
  template <typename T>
  struct isNumericType {
    static bool const value = std::is_same<double, T>::value || std::is_same<float, T>::value ||
                              std::is_same<int, T>::value || std::is_same<unsigned int, T>::value ||
                              std::is_same<long long, T>::value || std::is_same<unsigned long long, T>::value ||
                              std::is_same<long int, T>::value || std::is_same<long unsigned int, T>::value ||
                              std::is_same<int8_t, T>::value || std::is_same<uint8_t, T>::value ||
                              std::is_same<int16_t, T>::value || std::is_same<uint16_t, T>::value ||
                              std::is_same<bool, T>::value;
  };

  // P = promote_type<float16, T>::type: the usual-arithmetic-conversion result for a
  // mixed float16/T expression. C is what the operator actually computes in -- float
  // when P collapses back to float16 itself (every T at or narrower than half precision:
  // bool/int8..int64/uint64, unchanged from today), otherwise the wider P (float or
  // double), so e.g. float16 op double now computes and returns double instead of
  // silently narrowing double to float first.
  template <typename T>
  using PromotedT = typename sd::math::promote_type<float16, T>::type;

  template <typename T>
  using ComputeT = typename std::conditional<std::is_same<PromotedT<T>, float16>::value, float,
                                              PromotedT<T>>::type;

 public:
  float16(const float16&) = default;
  float16& operator=(const float16&) = default;

  ihalf data;

  // Default constructor
  SD_INLINE SD_HOST_DEVICE float16() : data{} {
#ifndef __CUDACC__
    *data.getXP() = 0;
#endif
  }

  // A bit pattern. Every numeric constructor and assignment converts a value, 16-bit integers included; raw bits
  // only enter through fromBits().
  SD_INLINE SD_HOST_DEVICE static float16 fromBits(uint16_t bits) {
    float16 result;
    *result.data.getXP() = bits;
    return result;
  }

  // Comprehensive constructors for all numeric types

  // Double constructor: through the float rounded to odd, so the double rounds once (round_to_odd.h). The integer
  // constructors need no such step: an integer float rounds is above 2^24, far beyond float16's range either way.
  SD_INLINE SD_HOST_DEVICE float16(double value) : data{} {
    *this = sd::floatRoundedToOdd(value);
  }

  // Float constructor
  SD_INLINE SD_HOST_DEVICE float16(float value) : data{} {
    *this = value;
  }

  // Integer constructors
  SD_INLINE SD_HOST_DEVICE float16(int value) : data{} {
    *this = static_cast<float>(value);
  }

  SD_INLINE SD_HOST_DEVICE float16(unsigned int value) : data{} {
    *this = static_cast<float>(value);
  }

  SD_INLINE SD_HOST_DEVICE float16(long long value) : data{} {
    *this = static_cast<float>(value);
  }

  SD_INLINE SD_HOST_DEVICE float16(unsigned long long value) : data{} {
    *this = static_cast<float>(value);
  }

  SD_INLINE SD_HOST_DEVICE float16(long int value) : data{} {
    *this = static_cast<float>(value);
  }

  SD_INLINE SD_HOST_DEVICE float16(long unsigned int value) : data{} {
    *this = static_cast<float>(value);
  }

  // Fixed-width integer constructors
  SD_INLINE SD_HOST_DEVICE float16(int8_t value) : data{} {
    *this = static_cast<float>(value);
  }

  SD_INLINE SD_HOST_DEVICE float16(uint8_t value) : data{} {
    *this = static_cast<float>(value);
  }

  SD_INLINE SD_HOST_DEVICE float16(int16_t value) : data{} {
    *this = static_cast<float>(value);
  }

  SD_INLINE SD_HOST_DEVICE float16(uint16_t value) : data{} {
    *this = static_cast<float>(value);
  }

  // Boolean constructor
  SD_INLINE SD_HOST_DEVICE float16(bool value) : data{} {
    *this = value ? 1.0f : 0.0f;
  }

  // bfloat16 constructor - DECLARATION ONLY (defined in types_impl.h)
  SD_INLINE SD_HOST_DEVICE explicit float16(const bfloat16& value);

  SD_INLINE SD_HOST_DEVICE float16(const half& rhs) : data{} {
#ifdef __CUDACC__
    data.assign(rhs);
#endif
  }

  SD_INLINE SD_HOST_DEVICE operator float() const {
#if defined(__CUDA_ARCH__)
    return __half2float(data);
#else
    return cpu_ihalf2float(data);
#endif
  }

  SD_INLINE SD_HOST_DEVICE float16 operator|(int rhs) const {
    float16 result;
    *result.data.getXP() = static_cast<unsigned short>(this->data.getX() | static_cast<unsigned short>(rhs));
    return result;
  }

  SD_INLINE SD_HOST_DEVICE float16 operator|(const float16& rhs) const {
    float16 result;
    *result.data.getXP() = static_cast<unsigned short>(this->data.getX() | rhs.data.getX());
    return result;
  }

  SD_INLINE SD_HOST_DEVICE friend float16 operator|(int lhs, const float16& rhs) {
    float16 result;
    *result.data.getXP() = static_cast<unsigned short>(static_cast<unsigned short>(lhs) | rhs.data.getX());
    return result;
  }

  SD_INLINE SD_HOST_DEVICE explicit operator bool() const { return static_cast<float>(*this) != 0.0f; }

  SD_INLINE SD_HOST_DEVICE explicit operator half() const { return data; }

  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE explicit operator T() const {
    return static_cast<T>(static_cast<float>(*this));
  }

  SD_INLINE SD_HOST_DEVICE float16& operator=(const float& rhs) {
#if defined(__CUDA_ARCH__)
    auto t = __float2half_rn(rhs);
    auto b = *(data.getXP());

#if CUDA_VERSION_MAJOR == 8
    *(data.getXP()) = t;
#else
    data.assign(t);
#endif

#else
    data = cpu_float2ihalf_rn(rhs);
#endif

    return *this;
  }

  SD_INLINE SD_HOST_DEVICE float16 operator&(const float16& rhs) const {
    float16 result;
    *result.data.getXP() = static_cast<unsigned short>(this->data.getX() & rhs.data.getX());
    return result;
  }

  SD_INLINE SD_HOST_DEVICE float16 operator&(int rhs) const {
    float16 result;
    *result.data.getXP() = static_cast<unsigned short>(this->data.getX() & static_cast<unsigned short>(rhs));
    return result;
  }

  SD_INLINE SD_HOST_DEVICE float16& operator=(const bool rhs) {
    *this = rhs ? 1.0f : 0.0f;
    return *this;
  }

// Add these assignment operators to the float16 struct
SD_INLINE SD_HOST_DEVICE float16& operator=(const char rhs) {
  return operator=(static_cast<float>(rhs));
}

SD_INLINE SD_HOST_DEVICE float16& operator=(const unsigned char rhs) {
  return operator=(static_cast<float>(rhs));
}

  SD_INLINE SD_HOST_DEVICE float16& operator=(const ihalf& rhs) {
    *data.getXP() = ((ihalf)rhs).getX();
    return *this;
  }

#if defined(__CUDACC__)
  SD_INLINE SD_HOST_DEVICE float16& operator=(const half& rhs) {
    data.assign(rhs);
    return *this;
  }
#endif

  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value &&
                            !std::is_same<T, float>::value &&
                            !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE float16& operator=(const T& rhs) {
    if constexpr (std::is_same<T, double>::value)
      return operator=(sd::floatRoundedToOdd(rhs));
    else
      return operator=(static_cast<float>(rhs));
  }

#ifdef SD_NATIVE_HALFS
  SD_INLINE SD_HOST_DEVICE friend bool operator==(const float16& a, const float16& b) { return __hequ(a.data, b.data); }
#else
  SD_INLINE SD_HOST_DEVICE friend bool operator==(const float16& a, const float16& b) {
    return ishequ_(((ihalf)a.data).getX(), ((ihalf)b.data).getX());
  }
#endif

#ifdef SD_NATIVE_HALFS
  SD_INLINE SD_HOST_DEVICE friend bool operator!=(const float16& a, const float16& b) {
    return !(__hequ(a.data, b.data));
  }
#else
  SD_INLINE SD_HOST_DEVICE friend bool operator!=(const float16& a, const float16& b) { return !(a == b); }
#endif

#ifdef SD_NATIVE_HALFS
  SD_INLINE SD_HOST_DEVICE friend bool operator<(const float16& a, const float16& b) { return __hlt(a.data, b.data); }
#else
  SD_INLINE SD_HOST_DEVICE friend bool operator<(const float16& a, const float16& b) { return static_cast<float>(a) < static_cast<float>(b); }
#endif

#ifdef SD_NATIVE_HALFS
  SD_INLINE SD_HOST_DEVICE friend bool operator>(const float16& a, const float16& b) { return __hgt(a.data, b.data); }
#else
  SD_INLINE SD_HOST_DEVICE friend bool operator>(const float16& a, const float16& b) { return static_cast<float>(a) > static_cast<float>(b); }
#endif

#ifdef SD_NATIVE_HALFS
  SD_INLINE SD_HOST_DEVICE friend bool operator<=(const float16& a, const float16& b) { return __hle(a.data, b.data); }
#else
  SD_INLINE SD_HOST_DEVICE friend bool operator<=(const float16& a, const float16& b) { return static_cast<float>(a) <= static_cast<float>(b); }
#endif

#ifdef SD_NATIVE_HALFS
  SD_INLINE SD_HOST_DEVICE friend bool operator>=(const float16& a, const float16& b) { return __hge(a.data, b.data); }
#else
  SD_INLINE SD_HOST_DEVICE friend bool operator>=(const float16& a, const float16& b) { return static_cast<float>(a) >= static_cast<float>(b); }
#endif

#ifdef SD_NATIVE_HALFS
  SD_INLINE SD_HOST_DEVICE friend float16 operator+(const float16& a, const float16& b) {
    return __hadd(a.data, b.data);
  }

  SD_INLINE SD_HOST_DEVICE friend float16 operator-(const float16& a, const float16& b) {
    return __hsub(a.data, b.data);
  }

  SD_INLINE SD_HOST_DEVICE friend float16 operator*(const float16& a, const float16& b) {
    return __hmul(a.data, b.data);
  }

  SD_INLINE SD_HOST_DEVICE friend float16 operator/(const float16& a, const float16& b) {
#if CUDA_VERSION_MAJOR == 8
    return hdiv(a.data, b.data);
#else
    return __hdiv(a.data, b.data);
#endif
  }
#else
  SD_INLINE SD_HOST_DEVICE friend float16 operator+(const float16& a, const float16& b) {
    return float16(static_cast<float>(a) + static_cast<float>(b));
  }

  SD_INLINE SD_HOST_DEVICE friend float16 operator-(const float16& a, const float16& b) {
    return float16(static_cast<float>(a) - static_cast<float>(b));
  }

  SD_INLINE SD_HOST_DEVICE friend float16 operator*(const float16& a, const float16& b) {
    return float16(static_cast<float>(a) * static_cast<float>(b));
  }

  SD_INLINE SD_HOST_DEVICE friend float16 operator/(const float16& a, const float16& b) {
    return float16(static_cast<float>(a) / static_cast<float>(b));
  }
#endif

  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend PromotedT<T> operator+(const float16& a, const T& b) {
    return static_cast<PromotedT<T>>(static_cast<ComputeT<T>>(a) + static_cast<ComputeT<T>>(b));
  }
  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend PromotedT<T> operator+(const T& a, const float16& b) {
    return static_cast<PromotedT<T>>(static_cast<ComputeT<T>>(a) + static_cast<ComputeT<T>>(b));
  }

  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend PromotedT<T> operator-(const float16& a, const T& b) {
    return static_cast<PromotedT<T>>(static_cast<ComputeT<T>>(a) - static_cast<ComputeT<T>>(b));
  }
  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend PromotedT<T> operator-(const T& a, const float16& b) {
    return static_cast<PromotedT<T>>(static_cast<ComputeT<T>>(a) - static_cast<ComputeT<T>>(b));
  }

  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend PromotedT<T> operator*(const float16& a, const T& b) {
    return static_cast<PromotedT<T>>(static_cast<ComputeT<T>>(a) * static_cast<ComputeT<T>>(b));
  }
  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend PromotedT<T> operator*(const T& a, const float16& b) {
    return static_cast<PromotedT<T>>(static_cast<ComputeT<T>>(a) * static_cast<ComputeT<T>>(b));
  }

  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend PromotedT<T> operator/(const float16& a, const T& b) {
    return static_cast<PromotedT<T>>(static_cast<ComputeT<T>>(a) / static_cast<ComputeT<T>>(b));
  }
  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend PromotedT<T> operator/(const T& a, const float16& b) {
    return static_cast<PromotedT<T>>(static_cast<ComputeT<T>>(a) / static_cast<ComputeT<T>>(b));
  }

  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator==(const float16& a, const T& b) {
    return static_cast<ComputeT<T>>(a) == static_cast<ComputeT<T>>(b);
  }
  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator==(const T& a, const float16& b) {
    return static_cast<ComputeT<T>>(a) == static_cast<ComputeT<T>>(b);
  }

  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator!=(const float16& a, const T& b) {
    return static_cast<ComputeT<T>>(a) != static_cast<ComputeT<T>>(b);
  }
  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator!=(const T& a, const float16& b) {
    return static_cast<ComputeT<T>>(a) != static_cast<ComputeT<T>>(b);
  }

  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator<(const float16& a, const T& b) {
    return static_cast<ComputeT<T>>(a) < static_cast<ComputeT<T>>(b);
  }
  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator<(const T& a, const float16& b) {
    return static_cast<ComputeT<T>>(a) < static_cast<ComputeT<T>>(b);
  }

  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator>(const float16& a, const T& b) {
    return static_cast<ComputeT<T>>(a) > static_cast<ComputeT<T>>(b);
  }
  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator>(const T& a, const float16& b) {
    return static_cast<ComputeT<T>>(a) > static_cast<ComputeT<T>>(b);
  }

  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator<=(const float16& a, const T& b) {
    return static_cast<ComputeT<T>>(a) <= static_cast<ComputeT<T>>(b);
  }
  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator<=(const T& a, const float16& b) {
    return static_cast<ComputeT<T>>(a) <= static_cast<ComputeT<T>>(b);
  }

  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator>=(const float16& a, const T& b) {
    return static_cast<ComputeT<T>>(a) >= static_cast<ComputeT<T>>(b);
  }
  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator>=(const T& a, const float16& b) {
    return static_cast<ComputeT<T>>(a) >= static_cast<ComputeT<T>>(b);
  }

  // Compound assignment operators
  SD_INLINE SD_HOST_DEVICE float16& operator+=(const float16& rhs) {
    *this = static_cast<float>(*this) + static_cast<float>(rhs);
    return *this;
  }

  SD_INLINE SD_HOST_DEVICE float16& operator-=(const float16& rhs) {
    *this = static_cast<float>(*this) - static_cast<float>(rhs);
    return *this;
  }

  SD_INLINE SD_HOST_DEVICE float16& operator*=(const float16& rhs) {
    *this = static_cast<float>(*this) * static_cast<float>(rhs);
    return *this;
  }

  SD_INLINE SD_HOST_DEVICE float16& operator/=(const float16& rhs) {
    *this = static_cast<float>(*this) / static_cast<float>(rhs);
    return *this;
  }

  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE float16& operator+=(const T& rhs) {
    *this = static_cast<ComputeT<T>>(*this) + static_cast<ComputeT<T>>(rhs);
    return *this;
  }

  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE float16& operator-=(const T& rhs) {
    *this = static_cast<ComputeT<T>>(*this) - static_cast<ComputeT<T>>(rhs);
    return *this;
  }

  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE float16& operator*=(const T& rhs) {
    *this = static_cast<ComputeT<T>>(*this) * static_cast<ComputeT<T>>(rhs);
    return *this;
  }

  template <typename T, typename = typename std::enable_if<
                            isNumericType<T>::value && !std::is_same<T, bfloat16>::value
                            >::type>
  SD_INLINE SD_HOST_DEVICE float16& operator/=(const T& rhs) {
    *this = static_cast<ComputeT<T>>(*this) / static_cast<ComputeT<T>>(rhs);
    return *this;
  }

  SD_INLINE SD_HOST_DEVICE float16& operator++() {
    *this = static_cast<float>(*this) + 1.0f;
    return *this;
  }

  SD_INLINE SD_HOST_DEVICE float16& operator--() {
    *this = static_cast<float>(*this) - 1.0f;
    return *this;
  }

  SD_INLINE SD_HOST_DEVICE float16 operator++(int) {
    float16 tmp = *this;
    *this = static_cast<float>(*this) + 1.0f;
    return tmp;
  }

  SD_INLINE SD_HOST_DEVICE float16 operator--(int) {
    float16 tmp = *this;
    *this = static_cast<float>(*this) - 1.0f;
    return tmp;
  }

  SD_INLINE SD_HOST_DEVICE float16 operator-() const {
    float16 result;
    *result.data.getXP() = data.getX() ^ 0x8000U;
    return result;
  }

  // Static utility methods
  SD_INLINE SD_HOST_DEVICE static float16 min() {
    float16 result;
    *result.data.getXP() = 0x0400;
    return result;
  }

  SD_INLINE SD_HOST_DEVICE static float16 max() {
    float16 result;
    *result.data.getXP() = 0x7BFF;
    return result;
  }

  SD_INLINE SD_HOST_DEVICE static float16 infinity() {
    float16 result;
    *result.data.getXP() = 0x7C00;
    return result;
  }

  SD_INLINE SD_HOST_DEVICE static float16 quiet_NaN() {
    float16 result;
    *result.data.getXP() = 0x7E00;
    return result;
  }

  // Helper methods
  SD_INLINE SD_HOST_DEVICE static float as_float(const float16& f16) {
    return static_cast<float>(f16);
  }

  SD_INLINE SD_HOST_DEVICE static float16 from_float(float f) {
    return float16(f);
  }
};

static_assert(sizeof(float16) == 2, "float16 must be 2 bytes");
static_assert(alignof(float16) >= 2, "float16 must be at least 2-byte aligned");

namespace std {
template<>
struct is_arithmetic<float16> : std::true_type {};

template<>
struct is_floating_point<float16> : std::true_type {};

template<>
struct numeric_limits<float16> {
  static constexpr bool is_specialized = true;
  static constexpr bool is_signed = true;
  static constexpr bool is_integer = false;
  static constexpr bool is_exact = false;
  static constexpr bool has_infinity = true;
  static constexpr bool has_quiet_NaN = true;
  static constexpr bool has_signaling_NaN = false;
  static constexpr float_denorm_style has_denorm = denorm_present;
  static constexpr bool has_denorm_loss = false;
  static constexpr float_round_style round_style = round_to_nearest;
  static constexpr bool is_iec559 = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo = false;
  static constexpr int digits = 11;
  static constexpr int digits10 = 3;
  static constexpr int max_digits10 = 5;
  static constexpr int radix = 2;
  static constexpr int min_exponent = -13;
  static constexpr int min_exponent10 = -4;
  static constexpr int max_exponent = 16;
  static constexpr int max_exponent10 = 4;

  static float16 min() noexcept {
    float16 result;
    *result.data.getXP() = 0x0400;
    return result;
  }

  static float16 lowest() noexcept {
    float16 result;
    *result.data.getXP() = 0xFBFF;
    return result;
  }

  static float16 max() noexcept {
    float16 result;
    *result.data.getXP() = 0x7BFF;
    return result;
  }

  static float16 epsilon() noexcept {
    float16 result;
    *result.data.getXP() = 0x1400;
    return result;
  }

  static float16 round_error() noexcept {
    float16 result;
    *result.data.getXP() = 0x3800;
    return result;
  }

  static float16 infinity() noexcept {
    float16 result;
    *result.data.getXP() = 0x7C00;
    return result;
  }

  static float16 quiet_NaN() noexcept {
    float16 result;
    *result.data.getXP() = 0x7E00;
    return result;
  }
  static float16 signaling_NaN() noexcept {
    float16 result;
    *result.data.getXP() = 0x7D00;
    return result;
  }
  static float16 denorm_min() noexcept {
    float16 result;
    *result.data.getXP() = 0x0001;
    return result;
  }
};
}
#ifdef CUDACC
SD_INLINE SD_HOST_DEVICE int isnan(const float16& h) { return ishnan_(((ihalf)h.data).getX()); }
SD_INLINE SD_HOST_DEVICE int isinf(const float16& h) { return ishinf_(((ihalf)h.data).getX()); }
#endif
#endif