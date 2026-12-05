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

/*

Intel bfloat16 data type, based on
https://software.intel.com/sites/default/files/managed/40/8b/bf16-hardware-numerics-definition-white-paper.pdf

*/

#ifndef __UTIL_TYPES_BFLOAT16__H__
#define __UTIL_TYPES_BFLOAT16__H__

#include <system/common.h>
#include <types/round_to_odd.h>

#include <cfloat>
#include <iosfwd>
#include <iostream>
#include <type_traits>
#include <limits>
#include <cmath>

// Forward declarations to avoid circular dependencies
struct float16;

// Type trait for SIMD safety
template<typename T>
struct is_simd_native {
  static constexpr bool value = std::is_same<T, float>::value ||
                                std::is_same<T, double>::value ||
                                std::is_integral<T>::value;
};

template<typename T>
struct is_bfloat16_type {
  static constexpr bool value = false;
};

template <typename T>
struct isNumericType {
  static bool constexpr value = std::is_same<double, T>::value || std::is_same<float, T>::value ||
                                std::is_same<int, T>::value || std::is_same<unsigned int, T>::value ||
                                std::is_same<long long, T>::value || std::is_same<unsigned long long, T>::value ||
                                std::is_same<long int, T>::value || std::is_same<long unsigned int, T>::value ||
                                std::is_same<int8_t, T>::value || std::is_same<uint8_t, T>::value ||
                                std::is_same<int16_t, T>::value || std::is_same<uint16_t, T>::value ||
                                std::is_same<bool, T>::value ||
                                std::is_same<signed char, T>::value || std::is_same<unsigned char, T>::value ||
                                std::is_same<char, T>::value;
};

// Forward declaration
struct bfloat16;

// Specialization for bfloat16
template<>
struct is_bfloat16_type<bfloat16> {
  static constexpr bool value = true;
};

// Mixed-operand promotion for the templated arithmetic/comparison operators below.
// promote_type already ranks float16/bfloat16 (rank 6) below float (7) and double (8),
// exactly like the built-in float/double usual-arithmetic-conversion rule. type_promote.h
// declares sd::math::promote_type itself and must be included at global scope.
#include <types/type_promote.h>

// P = promote_type<bfloat16, T>::type: the usual-arithmetic-conversion result for a
// mixed bfloat16/T expression. C is what the operator actually computes in -- float
// when P collapses back to bfloat16 itself (every T at or narrower than half precision:
// bool/int8..int64/uint64, unchanged from today), otherwise the wider P (float or
// double), so e.g. bfloat16 op double now computes and returns double instead of
// silently narrowing double to float first.
template <typename T>
using Bfloat16PromoteT = typename sd::math::promote_type<bfloat16, T>::type;

template <typename T>
using Bfloat16ComputeT = typename std::conditional<std::is_same<Bfloat16PromoteT<T>, bfloat16>::value, float,
                                                    Bfloat16PromoteT<T>>::type;

struct alignas(2) bfloat16 {

 public:
  constexpr bfloat16(const bfloat16&) = default;
  constexpr bfloat16& operator=(const bfloat16&) = default;

  uint16_t _data;

  // Default constructor
  SD_INLINE SD_HOST_DEVICE constexpr bfloat16() : _data(0) {}

  // A bit pattern. Every numeric constructor and assignment converts a value, 16-bit integers included; raw bits
  // only enter through fromBits().
  struct Bits {
    uint16_t value;
  };
  SD_INLINE SD_HOST_DEVICE constexpr explicit bfloat16(Bits bits) : _data(bits.value) {}
  SD_INLINE SD_HOST_DEVICE static constexpr bfloat16 fromBits(uint16_t bits) { return bfloat16(Bits{bits}); }

  // Comprehensive constructors for all numeric types

  // Double constructor. A double, and an integer of 32 bits or more, converts through the float rounded to odd so it
  // rounds once (round_to_odd.h): bfloat16 shares float's range, so an integer above 2^24 that float rounds to a
  // bfloat16 midpoint is still in range.
  SD_INLINE SD_HOST_DEVICE bfloat16(double value) : _data(0) {
    *this = sd::floatRoundedToOdd(value);
  }

  // Float constructor
  SD_INLINE SD_HOST_DEVICE bfloat16(float value) : _data(0) {
    *this = value;
  }

  // Integer constructors
  SD_INLINE SD_HOST_DEVICE bfloat16(int value) : _data(0) {
    *this = sd::floatForNarrowing(value);
  }

  SD_INLINE SD_HOST_DEVICE bfloat16(unsigned int value) : _data(0) {
    *this = sd::floatForNarrowing(value);
  }

  SD_INLINE SD_HOST_DEVICE bfloat16(long long value) : _data(0) {
    *this = sd::floatForNarrowing(value);
  }

  SD_INLINE SD_HOST_DEVICE bfloat16(unsigned long long value) : _data(0) {
    *this = sd::floatForNarrowing(value);
  }

  SD_INLINE SD_HOST_DEVICE bfloat16(long int value) : _data(0) {
    *this = sd::floatForNarrowing(value);
  }

  SD_INLINE SD_HOST_DEVICE bfloat16(long unsigned int value) : _data(0) {
    *this = sd::floatForNarrowing(value);
  }

  // Fixed-width integer constructors
  SD_INLINE SD_HOST_DEVICE bfloat16(int8_t value) : _data(0) {
    *this = static_cast<float>(value);
  }

  SD_INLINE SD_HOST_DEVICE bfloat16(uint8_t value) : _data(0) {
    *this = static_cast<float>(value);
  }

  SD_INLINE SD_HOST_DEVICE bfloat16(int16_t value) : _data(0) {
    *this = static_cast<float>(value);
  }

  SD_INLINE SD_HOST_DEVICE bfloat16(uint16_t value) : _data(0) {
    *this = static_cast<float>(value);
  }

  SD_INLINE SD_HOST_DEVICE bfloat16(char value) : _data(0) {
    *this = static_cast<float>(value);
  }

  // Boolean constructor
  SD_INLINE SD_HOST_DEVICE bfloat16(bool value) : _data(0) {
    *this = value ? 1.0f : 0.0f;
  }

  // float16 constructor - DECLARATION ONLY (defined in types_impl.h)
  SD_INLINE SD_HOST_DEVICE explicit bfloat16(const float16& value);

  // Float conversion
  SD_INLINE SD_HOST_DEVICE operator float() const {
    union {
      uint32_t i;
      float f;
    } u;
    u.i = static_cast<uint32_t>(_data) << 16;
    return u.f;
  }

  // x != 0: both zeros are false, NaN is true (the float16 and float rule).
  SD_INLINE SD_HOST_DEVICE explicit operator bool() const { return (this->_data & 0x7FFF) != 0; }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && 
    !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE explicit operator T() const {
    return static_cast<T>(static_cast<float>(*this));
  }

  SD_INLINE SD_HOST_DEVICE bfloat16& operator=(const bool rhs) {
    *this = rhs ? 1.0f : 0.0f;
    return *this;
  }


  // Add these assignment operators to the bfloat16 struct
SD_INLINE SD_HOST_DEVICE bfloat16& operator=(const char rhs) {
  return operator=(static_cast<float>(rhs));
}

SD_INLINE SD_HOST_DEVICE bfloat16& operator=(const unsigned char rhs) {
  return operator=(static_cast<float>(rhs));
}

  SD_INLINE SD_HOST_DEVICE bfloat16& operator=(const float& rhs) {
#if defined(__CUDA_ARCH__)
    if (isnan(rhs)) {
      _data = 0x7FC0;
      return *this;
    }
#else
    if (std::isnan(rhs)) {
      _data = 0x7FC0;
      return *this;
    }
#endif

    union {
      float f;
      uint32_t i;
    } u;
    u.f = rhs;

    uint32_t lsb = (u.i >> 16) & 1;
    uint32_t rounding_bias = 0x7fff + lsb;
    u.i += rounding_bias;
    this->_data = static_cast<uint16_t>(u.i >> 16);
    return *this;
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && 
    !std::is_same<T, float>::value &&
    !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE bfloat16& operator=(const T& rhs) {
    return operator=(sd::floatForNarrowing(rhs));
  }

  // Comparison operators
  SD_INLINE SD_HOST_DEVICE friend bool operator==(const bfloat16& a, const bfloat16& b) {
    if ((a._data & 0x7F80) == 0x7F80 && (a._data & 0x007F) != 0) return false;
    if ((b._data & 0x7F80) == 0x7F80 && (b._data & 0x007F) != 0) return false;
    return static_cast<float>(a) == static_cast<float>(b);
  }

  SD_INLINE SD_HOST_DEVICE friend bool operator!=(const bfloat16& a, const bfloat16& b) {
    return !(a == b);
  }

  SD_INLINE SD_HOST_DEVICE friend bool operator<(const bfloat16& a, const bfloat16& b) {
    return static_cast<float>(a) < static_cast<float>(b);
  }

  SD_INLINE SD_HOST_DEVICE friend bool operator>(const bfloat16& a, const bfloat16& b) {
    return static_cast<float>(a) > static_cast<float>(b);
  }

  SD_INLINE SD_HOST_DEVICE friend bool operator<=(const bfloat16& a, const bfloat16& b) {
    return static_cast<float>(a) <= static_cast<float>(b);
  }

  SD_INLINE SD_HOST_DEVICE friend bool operator>=(const bfloat16& a, const bfloat16& b) {
    return static_cast<float>(a) >= static_cast<float>(b);
  }

  // Arithmetic operators
  SD_INLINE SD_HOST_DEVICE friend bfloat16 operator+(const bfloat16& a, const bfloat16& b) {
    return bfloat16(static_cast<float>(a) + static_cast<float>(b));
  }

  SD_INLINE SD_HOST_DEVICE friend bfloat16 operator-(const bfloat16& a, const bfloat16& b) {
    return bfloat16(static_cast<float>(a) - static_cast<float>(b));
  }

  SD_INLINE SD_HOST_DEVICE friend bfloat16 operator*(const bfloat16& a, const bfloat16& b) {
    return bfloat16(static_cast<float>(a) * static_cast<float>(b));
  }

  SD_INLINE SD_HOST_DEVICE friend bfloat16 operator/(const bfloat16& a, const bfloat16& b) {
    return bfloat16(static_cast<float>(a) / static_cast<float>(b));
  }

  // Mixed type operators
  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend Bfloat16PromoteT<T> operator+(const bfloat16& a, const T& b) {
    return static_cast<Bfloat16PromoteT<T>>(static_cast<Bfloat16ComputeT<T>>(a) + static_cast<Bfloat16ComputeT<T>>(b));
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend Bfloat16PromoteT<T> operator+(const T& a, const bfloat16& b) {
    return static_cast<Bfloat16PromoteT<T>>(static_cast<Bfloat16ComputeT<T>>(a) + static_cast<Bfloat16ComputeT<T>>(b));
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend Bfloat16PromoteT<T> operator-(const bfloat16& a, const T& b) {
    return static_cast<Bfloat16PromoteT<T>>(static_cast<Bfloat16ComputeT<T>>(a) - static_cast<Bfloat16ComputeT<T>>(b));
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend Bfloat16PromoteT<T> operator-(const T& a, const bfloat16& b) {
    return static_cast<Bfloat16PromoteT<T>>(static_cast<Bfloat16ComputeT<T>>(a) - static_cast<Bfloat16ComputeT<T>>(b));
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend Bfloat16PromoteT<T> operator*(const bfloat16& a, const T& b) {
    return static_cast<Bfloat16PromoteT<T>>(static_cast<Bfloat16ComputeT<T>>(a) * static_cast<Bfloat16ComputeT<T>>(b));
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend Bfloat16PromoteT<T> operator*(const T& a, const bfloat16& b) {
    return static_cast<Bfloat16PromoteT<T>>(static_cast<Bfloat16ComputeT<T>>(a) * static_cast<Bfloat16ComputeT<T>>(b));
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend Bfloat16PromoteT<T> operator/(const bfloat16& a, const T& b) {
    return static_cast<Bfloat16PromoteT<T>>(static_cast<Bfloat16ComputeT<T>>(a) / static_cast<Bfloat16ComputeT<T>>(b));
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend Bfloat16PromoteT<T> operator/(const T& a, const bfloat16& b) {
    return static_cast<Bfloat16PromoteT<T>>(static_cast<Bfloat16ComputeT<T>>(a) / static_cast<Bfloat16ComputeT<T>>(b));
  }

  // Mixed type comparison operators
  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator==(const bfloat16& a, const T& b) {
    return static_cast<Bfloat16ComputeT<T>>(a) == static_cast<Bfloat16ComputeT<T>>(b);
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator==(const T& a, const bfloat16& b) {
    return static_cast<Bfloat16ComputeT<T>>(a) == static_cast<Bfloat16ComputeT<T>>(b);
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator!=(const bfloat16& a, const T& b) {
    return static_cast<Bfloat16ComputeT<T>>(a) != static_cast<Bfloat16ComputeT<T>>(b);
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator!=(const T& a, const bfloat16& b) {
    return static_cast<Bfloat16ComputeT<T>>(a) != static_cast<Bfloat16ComputeT<T>>(b);
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator<(const bfloat16& a, const T& b) {
    return static_cast<Bfloat16ComputeT<T>>(a) < static_cast<Bfloat16ComputeT<T>>(b);
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator<(const T& a, const bfloat16& b) {
    return static_cast<Bfloat16ComputeT<T>>(a) < static_cast<Bfloat16ComputeT<T>>(b);
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator>(const bfloat16& a, const T& b) {
    return static_cast<Bfloat16ComputeT<T>>(a) > static_cast<Bfloat16ComputeT<T>>(b);
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator>(const T& a, const bfloat16& b) {
    return static_cast<Bfloat16ComputeT<T>>(a) > static_cast<Bfloat16ComputeT<T>>(b);
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator<=(const bfloat16& a, const T& b) {
    return static_cast<Bfloat16ComputeT<T>>(a) <= static_cast<Bfloat16ComputeT<T>>(b);
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator<=(const T& a, const bfloat16& b) {
    return static_cast<Bfloat16ComputeT<T>>(a) <= static_cast<Bfloat16ComputeT<T>>(b);
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator>=(const bfloat16& a, const T& b) {
    return static_cast<Bfloat16ComputeT<T>>(a) >= static_cast<Bfloat16ComputeT<T>>(b);
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE friend bool operator>=(const T& a, const bfloat16& b) {
    return static_cast<Bfloat16ComputeT<T>>(a) >= static_cast<Bfloat16ComputeT<T>>(b);
  }

  // Compound assignment operators
  SD_INLINE SD_HOST_DEVICE bfloat16& operator+=(const bfloat16& rhs) {
    *this = static_cast<float>(*this) + static_cast<float>(rhs);
    return *this;
  }

  SD_INLINE SD_HOST_DEVICE bfloat16& operator-=(const bfloat16& rhs) {
    *this = static_cast<float>(*this) - static_cast<float>(rhs);
    return *this;
  }

  SD_INLINE SD_HOST_DEVICE bfloat16& operator*=(const bfloat16& rhs) {
    *this = static_cast<float>(*this) * static_cast<float>(rhs);
    return *this;
  }

  SD_INLINE SD_HOST_DEVICE bfloat16& operator/=(const bfloat16& rhs) {
    *this = static_cast<float>(*this) / static_cast<float>(rhs);
    return *this;
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE bfloat16& operator+=(const T& rhs) {
    *this = static_cast<Bfloat16ComputeT<T>>(*this) + static_cast<Bfloat16ComputeT<T>>(rhs);
    return *this;
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE bfloat16& operator-=(const T& rhs) {
    *this = static_cast<Bfloat16ComputeT<T>>(*this) - static_cast<Bfloat16ComputeT<T>>(rhs);
    return *this;
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE bfloat16& operator*=(const T& rhs) {
    *this = static_cast<Bfloat16ComputeT<T>>(*this) * static_cast<Bfloat16ComputeT<T>>(rhs);
    return *this;
  }

  template <typename T, typename = typename std::enable_if<
    isNumericType<T>::value && !std::is_same<T, float16>::value
  >::type>
  SD_INLINE SD_HOST_DEVICE bfloat16& operator/=(const T& rhs) {
    *this = static_cast<Bfloat16ComputeT<T>>(*this) / static_cast<Bfloat16ComputeT<T>>(rhs);
    return *this;
  }

  // Increment/decrement operators
  SD_INLINE SD_HOST_DEVICE bfloat16& operator++() {
    *this = static_cast<float>(*this) + 1.0f;
    return *this;
  }

  SD_INLINE SD_HOST_DEVICE bfloat16& operator--() {
    *this = static_cast<float>(*this) - 1.0f;
    return *this;
  }

  SD_INLINE SD_HOST_DEVICE bfloat16 operator++(int) {
    bfloat16 tmp = *this;
    *this = static_cast<float>(*this) + 1.0f;
    return tmp;
  }

  SD_INLINE SD_HOST_DEVICE bfloat16 operator--(int) {
    bfloat16 tmp = *this;
    *this = static_cast<float>(*this) - 1.0f;
    return tmp;
  }

  SD_INLINE SD_HOST_DEVICE bfloat16 operator-() const {
    bfloat16 result;
    result._data = _data ^ 0x8000;
    return result;
  }

  // Static utility methods
  SD_INLINE SD_HOST_DEVICE static constexpr bfloat16 min() {
    return fromBits(static_cast<uint16_t>(0x0080));
  }

  SD_INLINE SD_HOST_DEVICE static constexpr bfloat16 lowest() {
    return fromBits(static_cast<uint16_t>(0xFF7F));
  }

  SD_INLINE SD_HOST_DEVICE static constexpr bfloat16 max() {
    return fromBits(static_cast<uint16_t>(0x7F7F));
  }

  SD_INLINE SD_HOST_DEVICE static constexpr bfloat16 epsilon() {
    return fromBits(static_cast<uint16_t>(0x3C00));
  }

  SD_INLINE SD_HOST_DEVICE static constexpr bfloat16 round_error() {
    return fromBits(static_cast<uint16_t>(0x3F00));
  }

  SD_INLINE SD_HOST_DEVICE static constexpr bfloat16 infinity() {
    return fromBits(static_cast<uint16_t>(0x7F80));
  }

  SD_INLINE SD_HOST_DEVICE static constexpr bfloat16 quiet_NaN() {
    return fromBits(static_cast<uint16_t>(0x7FC0));
  }

  SD_INLINE SD_HOST_DEVICE static constexpr bfloat16 signaling_NaN() {
    return fromBits(static_cast<uint16_t>(0x7FA0));
  }

  SD_INLINE SD_HOST_DEVICE static constexpr bfloat16 denorm_min() {
    return fromBits(static_cast<uint16_t>(0x0001));
  }

  // Legacy aliases
  SD_INLINE SD_HOST_DEVICE static constexpr bfloat16 eps() {
    return epsilon();
  }

  SD_INLINE SD_HOST_DEVICE static constexpr bfloat16 inf() {
    return infinity();
  }

  SD_INLINE SD_HOST_DEVICE static constexpr bfloat16 nan() {
    return quiet_NaN();
  }

  SD_INLINE SD_HOST_DEVICE static constexpr bfloat16 min_positive() {
    return denorm_min();
  }

  // Helper methods
  SD_INLINE SD_HOST_DEVICE static float as_float(const bfloat16& bf16) {
    return static_cast<float>(bf16);
  }

  SD_INLINE SD_HOST_DEVICE static bfloat16 from_float(float f) {
    return bfloat16(f);
  }
};

// Ensure proper alignment
static_assert(sizeof(bfloat16) == 2, "bfloat16 must be 2 bytes");
static_assert(alignof(bfloat16) >= 2, "bfloat16 must be at least 2-byte aligned");

namespace std {
template<>
struct is_arithmetic<bfloat16> : std::true_type {};

template<>
struct is_floating_point<bfloat16> : std::true_type {};

template<>
struct numeric_limits<bfloat16> {
  static constexpr bool is_specialized = true;
  static constexpr bool is_signed = true;
  static constexpr bool is_integer = false;
  static constexpr bool is_exact = false;
  static constexpr bool has_infinity = true;
  static constexpr bool has_quiet_NaN = true;
  static constexpr bool has_signaling_NaN = true;
  static constexpr float_denorm_style has_denorm = denorm_present;
  static constexpr bool has_denorm_loss = false;
  static constexpr float_round_style round_style = round_to_nearest;
  static constexpr bool is_iec559 = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo = false;
  static constexpr int digits = 8;
  static constexpr int digits10 = 2;
  static constexpr int max_digits10 = 4;
  static constexpr int radix = 2;
  static constexpr int min_exponent = -125;
  static constexpr int min_exponent10 = -37;
  static constexpr int max_exponent = 128;
  static constexpr int max_exponent10 = 38;

  static constexpr bfloat16 min() noexcept { return bfloat16::min(); }
  static constexpr bfloat16 lowest() noexcept { return bfloat16::lowest(); }
  static constexpr bfloat16 max() noexcept { return bfloat16::max(); }
  static constexpr bfloat16 epsilon() noexcept { return bfloat16::epsilon(); }
  static constexpr bfloat16 round_error() noexcept { return bfloat16::round_error(); }
  static constexpr bfloat16 infinity() noexcept { return bfloat16::infinity(); }
  static constexpr bfloat16 quiet_NaN() noexcept { return bfloat16::quiet_NaN(); }
  static constexpr bfloat16 signaling_NaN() noexcept { return bfloat16::signaling_NaN(); }
  static constexpr bfloat16 denorm_min() noexcept { return bfloat16::denorm_min(); }
};

#ifdef __CUDACC__
SD_INLINE SD_HOST_DEVICE bool isnan(const bfloat16& bf) {
  return (bf._data & 0x7F80) == 0x7F80 && (bf._data & 0x007F) != 0;
}

SD_INLINE SD_HOST_DEVICE bool isinf(const bfloat16& bf) {
  return (bf._data & 0x7F80) == 0x7F80 && (bf._data & 0x007F) == 0;
}

SD_INLINE SD_HOST_DEVICE bool isfinite(const bfloat16& bf) {
  return (bf._data & 0x7F80) != 0x7F80;
}
#endif

}

#endif
