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
// @author raver119@gmail.com
//

#ifndef DATATYPEUTILS_H
#define DATATYPEUTILS_H

#include <array/ArrayOptions.h>
#include <array/DataType.h>
#include <graph/generated/array_generated.h>
#include <system/op_boilerplate.h>
#include <types/bfloat16.h>
#include <types/float16.h>
#include <types/float4.h>
#include <types/float8.h>

#include <cfloat>
// <climits>, <cfloat> and <cmath> macros (INT_MIN, FLT_EPSILON, HUGE_VALF, NAN, ...) give the type limits in
// SD_HOST_DEVICE code: std::numeric_limits members are constexpr __host__ functions nvcc does not allow there.
#include <climits>
#include <cmath>

#include <helpers/logger.h>

namespace sd {
class SD_LIB_EXPORT DataTypeUtils {
 public:
  static int asInt(DataType type);
  static DataType fromInt(int dtype);
  static DataType fromFlatDataType(::graph::DType dtype);
  SD_INLINE static std::string asString(DataType dataType);

  template <typename T>
  static SD_INLINE SD_HOST_DEVICE DataType fromT();
  static SD_INLINE SD_HOST_DEVICE size_t sizeOfElement(DataType type);

  // returns the smallest finite value of the given type
  template <typename T>
  SD_INLINE static SD_HOST_DEVICE T min();
  // returns 0 or higher for certain numerical types, used in certain applications where min can't return negative
  template <typename T>
  SD_INLINE static SD_HOST_DEVICE T min_positive();

  // returns the largest finite value of the given type
  template <typename T>
  SD_INLINE static SD_HOST_DEVICE T max();

  // returns the largest finite value of the given data type that a double can hold; throws for
  // data types without a numeric range
  static double max(DataType dataType);

  /**
   * returns inf for float/double/float8_e5m2 and max for everything else (float16/bfloat16
   * included). This is the historical name; it silently gives a FINITE value for float16/
   * bfloat16, which is wrong for a mathematical pole or reduction identity (those need
   * infinityOrMax below) but is exactly the intended behavior for a deliberately finite
   * masking sentinel (see maskSentinelOrMax below, the intention-revealing alias for that use).
   * Do not add new callers of infOrMax directly: pick infinityOrMax (true infinity on every
   * floating type) or maskSentinelOrMax (this same finite-for-half/bfloat16 value, named for
   * what it is used for) depending on which semantics the call site actually needs.
   */
  template <typename T>
  SD_INLINE static SD_HOST_DEVICE T infOrMax();

  // +inf for every floating type with an infinity (float16 and bfloat16 included), max for
  // everything else. Mathematical poles and reduction identities need this: with infOrMax,
  // -max<float16> is not below a -inf element, so a reduce_min/reduce_max over an all-infinity
  // float16/bfloat16 array would silently disagree with the float32/double result.
  template <typename T>
  SD_INLINE static SD_HOST_DEVICE T infinityOrMax();

  // Intention-revealing alias for infOrMax's existing behavior (inf for float/double/
  // float8_e5m2, the finite max<T> for float16/bfloat16), for call sites that deliberately want
  // the finite float16/bfloat16 sentinel -- e.g. the token-sampling mask/suppression sentinel
  // shared by the CPU, CUDA and Vulkan/Triton samplers, and masked-softmax attention bias. Using
  // true infinity there would turn a masked row's "inf - inf" into NaN, and would make a
  // fully-masked float16/bfloat16 greedy-argmax row spuriously pick index 0 instead of reporting
  // "nothing survived masking" the same way the float32/double sentinel already does. Never
  // switch one of these call sites to infinityOrMax: that changes the masking contract, not just
  // the name.
  template <typename T>
  SD_INLINE static SD_HOST_DEVICE T maskSentinelOrMax();

  template <typename T>
  SD_INLINE static SD_HOST_DEVICE T nanOrZero();

  // returns the difference between 1.0 and the next representable value of the given floating-point type
  template <typename T>
  SD_INLINE static SD_HOST_DEVICE T eps();

  SD_INLINE static SD_HOST_DEVICE size_t sizeOf(DataType type);
  SD_INLINE static SD_HOST_DEVICE size_t sizeOf(const LongType *shapeInfo);

  SD_INLINE static SD_HOST_DEVICE bool isR(DataType dataType);

  SD_INLINE static SD_HOST_DEVICE bool isZ(DataType dataType);

  SD_INLINE static SD_HOST_DEVICE bool isB(DataType dataType);

  SD_INLINE static SD_HOST_DEVICE bool isU(DataType dataType);

  SD_INLINE static SD_HOST_DEVICE bool isS(DataType dataType);

  // Precise integer check (INT8/16/32/64, UINT8/16/32/64 only): unlike isZ (true for
  // anything that is not float/bool/string, including exotic storage kinds such as
  // QINT8/16, HALF2 or UNKNOWN), this is exactly the "integer" kind resultType()'s join
  // ranks between BOOL and float (ADR-0166).
  SD_INLINE static SD_HOST_DEVICE bool isIntegerType(DataType dataType);

  // IEEE-754-style float layout, used only to rank two float types against each other in
  // resultType()'s join (ADR-0166); 0 for a non-float type.
  static constexpr SD_HOST_DEVICE int exponentBits(DataType dataType);
  static constexpr SD_HOST_DEVICE int mantissaBits(DataType dataType);

  // Storage bit width of one element (DataTypeUtils::sizeOf * 8) and the three-valued element
  // class, both unguarded type facts (ADR-0166 migration item 1): kernelspec's ElementTypeTable
  // reads them for every type, so they must not depend on which dtypes a selective build
  // compiles -- the same reason exponentBits/mantissaBits above are unguarded.
  static constexpr SD_HOST_DEVICE int storageBits(DataType dataType);
  static constexpr SD_HOST_DEVICE bool isFloatType(DataType dataType);
  static constexpr SD_HOST_DEVICE bool isUnsignedIntType(DataType dataType);

  // The type-promotion join (ADR-0166): never narrower than either operand.
  // pickPairwiseResultType delegates to this.
  static DataType resultType(DataType typeX, DataType typeY);

  // Per-type accumulator policy (ADR-0166): matches simdOps::AggregateType<T>::type
  // (ops/op_types.h) and FloatAccumulatorPolicy::NATIVE_AGGREGATE
  // (graph/kernelspec/MatmulContract.h) for every type they specialize.
  static DataType accumulatorType(DataType dataType);

  static DataType pickPairwiseResultType(DataType typeX, DataType typeY);

  static DataType pickPairwiseResultType(const LongType *shapeInfo1, const LongType *shapeInfo2);

  static DataType pickFloatingType(DataType typeX);

  template <typename T1, typename T2>
  SD_INLINE static std::vector<T2> convertVector(const std::vector<T1> &vector);

  template <typename T>
  SD_INLINE static bool castShapeInfo(const LongType *originalShapeInfo, T *newShapeInfo);

  template <typename T>
  struct scalarTypesForNDarray {
    static bool const value =
        false
#ifdef HAS_DOUBLE
        || std::is_same<double, T>::value
#endif
#ifdef HAS_FLOAT32
        || std::is_same<float, T>::value
#endif
#ifdef HAS_INT32
        || std::is_same<int, T>::value
#endif
#ifdef HAS_UINT32
        || std::is_same<unsigned int, T>::value
#endif
#ifdef HAS_LONG
        || std::is_same<long long, T>::value
#endif
#ifdef HAS_UNSIGNEDLONG
        || std::is_same<unsigned long long, T>::value
        || std::is_same<long unsigned int, T>::value
#endif
#ifdef HAS_LONG
        || std::is_same<long int, T>::value
#endif
#ifdef HAS_INT8
        || std::is_same<int8_t, T>::value
        || std::is_same<signed char, T>::value
        || (std::is_signed<char>::value && std::is_same<char, T>::value)
#endif
#ifdef HAS_UINT8
        || std::is_same<uint8_t, T>::value
        || std::is_same<unsigned char, T>::value
        || (!std::is_signed<char>::value && std::is_same<char, T>::value)
#endif
#ifdef HAS_INT16
        || std::is_same<int16_t, T>::value
        || std::is_same<short int, T>::value
#endif
#ifdef HAS_UINT16
        || std::is_same<uint16_t, T>::value
#endif
#ifdef HAS_BOOL
        || std::is_same<bool, T>::value
#endif
#ifdef HAS_BFLOAT16
        || std::is_same<bfloat16, T>::value
#endif
#ifdef HAS_FLOAT16
        || std::is_same<float16, T>::value
#endif
#ifdef HAS_FLOAT8
        || std::is_same<float8, T>::value
        || std::is_same<float8_e5m2, T>::value
#endif
        ;
  };

  template <typename T>
  struct stringTypesForNDarray {
    static bool const value =
        false
#ifdef HAS_UTF8
        || std::is_same<std::string, T>::value
#endif
#ifdef HAS_UTF16
        || std::is_same<std::u16string, T>::value
#endif
#ifdef HAS_UTF32
        || std::is_same<std::u32string, T>::value
#endif
        ;
  };

  template <typename T>
  struct scalarTypesForExecution {
    static bool const value = 
        false
#ifdef HAS_DOUBLE
        || std::is_same<double, T>::value
#endif
#ifdef HAS_FLOAT32
        || std::is_same<float, T>::value
#endif
#ifdef HAS_LONG
        || std::is_same<LongType, T>::value
#endif
#ifdef HAS_INT32
        || std::is_same<int, T>::value
#endif
#ifdef HAS_BOOL
        || std::is_same<bool, T>::value
#endif
        ;
  };
  static bool validDataType(DataType dataType);
};

//////////////////////////////////////////////////////////////////////////
///// IMLEMENTATION OF INLINE METHODS /////
//////////////////////////////////////////////////////////////////////////

SD_INLINE SD_HOST_DEVICE bool DataTypeUtils::isR(DataType dataType) {
  return false
#ifdef HAS_FLOAT32
         || dataType == FLOAT32
#endif
#ifdef HAS_BFLOAT16
         || dataType == BFLOAT16
#endif
#ifdef HAS_FLOAT16
         || dataType == HALF
#endif
#ifdef HAS_DOUBLE
         || dataType == DOUBLE
#endif
#ifdef HAS_FLOAT8
         || dataType == FLOAT8
         || dataType == FLOAT8_E5M2
#endif
         ;
}

SD_INLINE SD_HOST_DEVICE bool DataTypeUtils::isB(DataType dataType) { 
#ifdef HAS_BOOL
  return dataType == BOOL;
#else
  return false;
#endif
}

SD_INLINE SD_HOST_DEVICE bool DataTypeUtils::isS(DataType dataType) {
  return false
#ifdef HAS_UTF8
         || dataType == UTF8
#endif
#ifdef HAS_UTF16
         || dataType == UTF16
#endif
#ifdef HAS_UTF32
         || dataType == UTF32
#endif
         ;
}

SD_INLINE SD_HOST_DEVICE bool DataTypeUtils::isZ(DataType dataType) { 
  return !isR(dataType) && !isB(dataType) && !isS(dataType); 
}

SD_INLINE SD_HOST_DEVICE bool DataTypeUtils::isU(DataType dataType) {
  return false
#ifdef HAS_UINT8
         || dataType == UINT8
#endif
#ifdef HAS_UINT16
         || dataType == UINT16
#endif
#ifdef HAS_UINT32
         || dataType == UINT32
#endif
#ifdef HAS_UNSIGNEDLONG
         || dataType == UINT64
#endif
         ;
}

SD_INLINE SD_HOST_DEVICE bool DataTypeUtils::isIntegerType(DataType dataType) {
  return false
#ifdef HAS_INT8
         || dataType == INT8
#endif
#ifdef HAS_INT16
         || dataType == INT16
#endif
#ifdef HAS_INT32
         || dataType == INT32
#endif
#ifdef HAS_LONG
         || dataType == INT64
#endif
#ifdef HAS_UINT8
         || dataType == UINT8
#endif
#ifdef HAS_UINT16
         || dataType == UINT16
#endif
#ifdef HAS_UINT32
         || dataType == UINT32
#endif
#ifdef HAS_UNSIGNEDLONG
         || dataType == UINT64
#endif
         ;
}

// A type's bit layout is a fact about the type, not about which kernels a selective build
// compiles, so these are unguarded: kernelspec's ElementTypeTable reads them for every type.
constexpr int DataTypeUtils::exponentBits(DataType dataType) {
  switch (dataType) {
    case FLOAT8: return 4;
    case FLOAT8_E5M2: return 5;
    case HALF: return 5;
    case BFLOAT16: return 8;
    case FLOAT32: return 8;
    case DOUBLE: return 11;
    default: return 0;
  }
}

constexpr int DataTypeUtils::mantissaBits(DataType dataType) {
  switch (dataType) {
    case FLOAT8: return 3;
    case FLOAT8_E5M2: return 2;
    case HALF: return 10;
    case BFLOAT16: return 7;
    case FLOAT32: return 23;
    case DOUBLE: return 52;
    default: return 0;
  }
}

// Same unguarded, type-fact-only contract as exponentBits/mantissaBits above: a type's storage
// width and its element class do not depend on HAS_* selective rendering, and ElementTypeTable's
// kRows reads them for all 15 element kinds. storageBits is the storage width of one element in
// the NDArray buffer (BOOL is 8, its stored byte -- not the 1-bit truth value ElementTypeTable's
// own valueBits records for it). isFloatType/isUnsignedIntType are narrower than isR/isU: isR is
// HAS_FLOAT32-guarded and false when a build renders no float kernels, and isU is true for the
// UTF* string types, which are not unsigned integers.
constexpr int DataTypeUtils::storageBits(DataType dataType) {
  switch (dataType) {
    case BOOL:
    case FLOAT8:
    case FLOAT8_E5M2:
    case INT8:
    case UINT8: return 8;
    case HALF:
    case BFLOAT16:
    case INT16:
    case UINT16: return 16;
    case FLOAT32:
    case INT32:
    case UINT32: return 32;
    case DOUBLE:
    case INT64:
    case UINT64: return 64;
    default: return 0;
  }
}

constexpr bool DataTypeUtils::isFloatType(DataType dataType) {
  switch (dataType) {
    case FLOAT8:
    case FLOAT8_E5M2:
    case HALF:
    case BFLOAT16:
    case FLOAT32:
    case DOUBLE: return true;
    default: return false;
  }
}

constexpr bool DataTypeUtils::isUnsignedIntType(DataType dataType) {
  switch (dataType) {
    case UINT8:
    case UINT16:
    case UINT32:
    case UINT64: return true;
    default: return false;
  }
}

///////////////////////////////////////////////////////////////////
SD_INLINE SD_HOST_DEVICE size_t DataTypeUtils::sizeOf(DataType type) { return sizeOfElement(type); }

// DataTypeUtils::sizeOf(const LongType *shapeInfo) is defined in array/ArrayOptions.hXX, beside the
// ArrayOptions::dataType it reads: this header sees only ArrayOptions.h's declaration of dataType and cannot
// include the .hXX (the .hXX includes this header).

// returns the smallest finite value of the given type
#ifdef HAS_INT32
template <>
SD_INLINE SD_HOST_DEVICE int DataTypeUtils::min<int>() {
  return INT_MIN;
}

template <>
SD_INLINE SD_HOST_DEVICE int DataTypeUtils::min_positive<int>() {
  return 0;
}
#endif

#ifdef HAS_UINT8
template <>
SD_INLINE SD_HOST_DEVICE uint8_t DataTypeUtils::min<uint8_t>() {
  return (uint8_t)0;
}

template <>
SD_INLINE SD_HOST_DEVICE uint8_t DataTypeUtils::min_positive<uint8_t>() {
  return (uint8_t)0;
}
#endif

template <>
SD_INLINE SD_HOST_DEVICE char DataTypeUtils::min<char>() {
  return CHAR_MIN;
}

template <>
SD_INLINE SD_HOST_DEVICE char DataTypeUtils::min_positive<char>() {
  return 0;
}

#ifdef HAS_UINT16
template <>
SD_INLINE SD_HOST_DEVICE uint16_t DataTypeUtils::min<uint16_t>() {
  return (uint16_t)0;
}

template <>
SD_INLINE SD_HOST_DEVICE uint16_t DataTypeUtils::min_positive<uint16_t>() {
  return (uint16_t)0;
}
#endif

#ifdef HAS_UINT32
template <>
SD_INLINE SD_HOST_DEVICE uint32_t DataTypeUtils::min_positive<uint32_t>() {
  return (uint32_t)0;
}
#endif

#ifdef HAS_BOOL
template <>
SD_INLINE SD_HOST_DEVICE bool DataTypeUtils::min<bool>() {
  return false;
}

template <>
SD_INLINE SD_HOST_DEVICE bool DataTypeUtils::min_positive<bool>() {
  return false;
}
#endif

#ifdef HAS_LONG
template <>
SD_INLINE SD_HOST_DEVICE LongType DataTypeUtils::min<LongType>() {
  return static_cast<LongType>(-9223372036854775807LL - 1);
}

template <>
SD_INLINE SD_HOST_DEVICE LongType DataTypeUtils::min_positive<LongType>() {
  return (LongType)0;
}
#endif

#ifdef HAS_INT8
template <>
SD_INLINE SD_HOST_DEVICE int8_t DataTypeUtils::min<int8_t>() {
  return (int8_t)-128;
}

template <>
SD_INLINE SD_HOST_DEVICE int8_t DataTypeUtils::min_positive<int8_t>() {
  return (int8_t)0;
}
#endif

#ifdef HAS_UNSIGNEDLONG
template <>
SD_INLINE SD_HOST_DEVICE uint64_t DataTypeUtils::min<uint64_t>() {
  return (uint64_t)0L;
}

template <>
SD_INLINE SD_HOST_DEVICE uint64_t DataTypeUtils::min_positive<uint64_t>() {
  return (uint64_t)0L;
}
#endif

#ifdef HAS_UINT32
template <>
SD_INLINE SD_HOST_DEVICE uint32_t DataTypeUtils::min<uint32_t>() {
  return 0;
}
#endif

#ifdef HAS_INT16
template <>
SD_INLINE SD_HOST_DEVICE int16_t DataTypeUtils::min<int16_t>() {
  return (int16_t)-32768;
}

template <>
SD_INLINE SD_HOST_DEVICE int16_t DataTypeUtils::min_positive<int16_t>() {
  return (int16_t)0;
}
#endif

#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float DataTypeUtils::min<float>() {
  return FLT_MIN;
}

// The smallest positive normal value, as for every other float type. It returned 0, which made every
// "below the smallest positive value" guard (SVD deflation, Householder and Jacobi rotations, LU
// pivots, the incomplete beta's continued fraction) unreachable for FLOAT.
template <>
SD_INLINE SD_HOST_DEVICE float DataTypeUtils::min_positive<float>() {
  return FLT_MIN;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 DataTypeUtils::min<float16>() {
  return (float16)6.1035e-05;
}

template <>
SD_INLINE SD_HOST_DEVICE float16 DataTypeUtils::min_positive<float16>() {
  return (float16)6.1035e-05;
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 DataTypeUtils::min<bfloat16>() {
  return bfloat16::min();
}

template <>
SD_INLINE SD_HOST_DEVICE bfloat16 DataTypeUtils::min_positive<bfloat16>() {
  return bfloat16::min_positive();
}
#endif

#ifdef HAS_FLOAT8
template <>
SD_INLINE SD_HOST_DEVICE float8 DataTypeUtils::min<float8>() {
  return float8::min();
}

template <>
SD_INLINE SD_HOST_DEVICE float8 DataTypeUtils::min_positive<float8>() {
  return float8::min_positive();
}

template <>
SD_INLINE SD_HOST_DEVICE float8_e5m2 DataTypeUtils::min<float8_e5m2>() {
  return float8_e5m2::min();
}

template <>
SD_INLINE SD_HOST_DEVICE float8_e5m2 DataTypeUtils::min_positive<float8_e5m2>() {
  return float8_e5m2::min_positive();
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double DataTypeUtils::min<double>() {
  return (double)2.2250738585072014e-308;
}

template <>
SD_INLINE SD_HOST_DEVICE double DataTypeUtils::min_positive<double>() {
  return (double)2.2250738585072014e-308;
}
#endif

///////////////////////////////////////////////////////////////////
// returns the largest finite value of the given type
template <typename T>
SD_INLINE SD_HOST_DEVICE T DataTypeUtils::max() {
  return std::numeric_limits<T>::max();
}

#ifdef HAS_INT32
template <>
SD_INLINE SD_HOST_DEVICE int DataTypeUtils::max<int>() {
  return (int)2147483647;
}
#endif

#ifdef HAS_BOOL
template <>
SD_INLINE SD_HOST_DEVICE bool DataTypeUtils::max<bool>() {
  return true;
}
#endif

#ifdef HAS_INT8
template <>
SD_INLINE SD_HOST_DEVICE int8_t DataTypeUtils::max<int8_t>() {
  return 127;
}
#endif

#ifdef HAS_UINT8
template <>
SD_INLINE SD_HOST_DEVICE uint8_t DataTypeUtils::max<uint8_t>() {
  return (uint8_t)255;
}
#endif

#ifdef HAS_INT16
template <>
SD_INLINE SD_HOST_DEVICE int16_t DataTypeUtils::max<int16_t>() {
  return 32767;
}
#endif

#ifdef HAS_UINT16
template <>
SD_INLINE SD_HOST_DEVICE uint16_t DataTypeUtils::max<uint16_t>() {
  return 65535;
}
#endif

#ifdef HAS_LONG
template <>
SD_INLINE SD_HOST_DEVICE LongType DataTypeUtils::max<LongType>() {
  return 9223372036854775807LL;
}
#endif

#ifdef HAS_UINT32
template <>
SD_INLINE SD_HOST_DEVICE uint32_t DataTypeUtils::max<uint32_t>() {
  return 4294967295;
}
#endif

#ifdef HAS_UNSIGNEDLONG
template <>
SD_INLINE SD_HOST_DEVICE UnsignedLong DataTypeUtils::max<UnsignedLong>() {
  return 18446744073709551615LLU;
}
#endif

#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float DataTypeUtils::max<float>() {
  // FLT_MAX exactly (0x7F7FFFFF). The former 3.402823e+38 literal rounded to a float two
  // ulps below it, so -max<float>() was not the lowest finite float: a running max seeded
  // with it never took a -FLT_MAX element, and a value saturated to it was not the largest
  // finite float.
  return FLT_MAX;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double DataTypeUtils::max<double>() {
  return 1.7976931348623157E308;
}
#endif

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 DataTypeUtils::max<float16>() {
  return static_cast<float16>(65504.f);
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 DataTypeUtils::max<bfloat16>() {
  return bfloat16::max();
}
#endif

#ifdef HAS_FLOAT8
template <>
SD_INLINE SD_HOST_DEVICE float8 DataTypeUtils::max<float8>() {
  return float8::max();
}

template <>
SD_INLINE SD_HOST_DEVICE float8_e5m2 DataTypeUtils::max<float8_e5m2>() {
  return float8_e5m2::max();
}
#endif

#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float DataTypeUtils::infOrMax<float>() {
  return HUGE_VALF;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double DataTypeUtils::infOrMax<double>() {
  return HUGE_VAL;
}
#endif

#ifdef HAS_FLOAT8
template <>
SD_INLINE SD_HOST_DEVICE float8_e5m2 DataTypeUtils::infOrMax<float8_e5m2>() {
  return float8_e5m2::infinity();
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T DataTypeUtils::infOrMax() {
  return DataTypeUtils::max<T>();
}

#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 DataTypeUtils::infinityOrMax<float16>() {
  return float16::infinity();
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 DataTypeUtils::infinityOrMax<bfloat16>() {
  return bfloat16::infinity();
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T DataTypeUtils::infinityOrMax() {
  return DataTypeUtils::infOrMax<T>();
}

// Pure forwarding alias: same specializations as infOrMax, same finite float16/bfloat16 value,
// just named for the masking-sentinel contract it is actually used for (see the declaration
// above). infOrMax itself is intentionally left in place, unrenamed: it has callers outside this
// change's scope (other lanes/backends), and this alias lets every call site this change touches
// migrate to an intention-revealing name without requiring every other caller in the codebase to
// move in lockstep.
template <typename T>
SD_INLINE SD_HOST_DEVICE T DataTypeUtils::maskSentinelOrMax() {
  return DataTypeUtils::infOrMax<T>();
}

#ifdef HAS_FLOAT32
template <>
SD_INLINE SD_HOST_DEVICE float DataTypeUtils::nanOrZero<float>() {
  // NAN is the positive quiet NaN, 0x7FC00000: the bits of std::numeric_limits<float>::quiet_NaN().
  return NAN;
}
#endif

#ifdef HAS_DOUBLE
template <>
SD_INLINE SD_HOST_DEVICE double DataTypeUtils::nanOrZero<double>() {
  // float quiet NaN widens to the double quiet NaN 0x7FF8000000000000, the bits of
  // std::numeric_limits<double>::quiet_NaN().
  return static_cast<double>(NAN);
}
#endif

// HALF, BFLOAT16 and the FP8 types have a NaN, so nanOrZero is that NaN, in the canonical bits every native
// narrowing stores (kernelspec/ElementTypeTable.h canonicalNanBits, ADR-0154): HALF 0x7FFF (what
// cvt.rn.f16.f32 / cpu_float2ihalf_rn store for any NaN; float16::quiet_NaN() is 0x7E00), BFLOAT16 0x7FC0,
// FP8 0x7F. Only the types without a NaN (integers, bool) get zero.
#ifdef HAS_FLOAT16
template <>
SD_INLINE SD_HOST_DEVICE float16 DataTypeUtils::nanOrZero<float16>() {
  return float16::fromBits(static_cast<uint16_t>(0x7FFF));
}
#endif

#ifdef HAS_BFLOAT16
template <>
SD_INLINE SD_HOST_DEVICE bfloat16 DataTypeUtils::nanOrZero<bfloat16>() {
  return bfloat16::fromBits(static_cast<uint16_t>(0x7FC0));
}
#endif

#ifdef HAS_FLOAT8
template <>
SD_INLINE SD_HOST_DEVICE float8 DataTypeUtils::nanOrZero<float8>() {
  return float8::quiet_NaN();
}

template <>
SD_INLINE SD_HOST_DEVICE float8_e5m2 DataTypeUtils::nanOrZero<float8_e5m2>() {
  return float8_e5m2::quiet_NaN();
}
#endif

template <typename T>
SD_INLINE SD_HOST_DEVICE T DataTypeUtils::nanOrZero() {
  return static_cast<T>(0);
}


SD_INLINE  bool DataTypeUtils::validDataType(DataType dataType) {
  switch (dataType) {
#ifdef HAS_INT8
    case INT8:
#endif
#ifdef HAS_INT16
    case INT16:
#endif
#ifdef HAS_INT32
    case INT32:
#endif
#ifdef HAS_LONG
    case INT64:
#endif
#ifdef HAS_BFLOAT16
    case BFLOAT16:
#endif
#ifdef HAS_FLOAT32
    case FLOAT32:
#endif
#ifdef HAS_DOUBLE
    case DOUBLE:
#endif
#ifdef HAS_FLOAT16
    case HALF:
#endif
#ifdef HAS_BOOL
    case BOOL:
#endif
#ifdef HAS_UINT8
    case UINT8:
#endif
#ifdef HAS_UINT16
    case UINT16:
#endif
#ifdef HAS_UINT32
    case UINT32:
#endif
#ifdef HAS_UNSIGNEDLONG
    case UINT64:
#endif
#ifdef HAS_UTF8
    case UTF8:
#endif
#ifdef HAS_UTF16
    case UTF16:
#endif
#ifdef HAS_UTF32
    case UTF32:
#endif
#ifdef HAS_FLOAT8
    case FLOAT8:
    case FLOAT8_E5M2:
#endif
      return true;
    case UNKNOWN:
    default:
      return false;
  }
}

SD_INLINE std::string DataTypeUtils::asString(DataType dataType) {
  switch (dataType) {
#ifdef HAS_INT8
    case INT8:
      return std::string("INT8");
#endif
#ifdef HAS_INT16
    case INT16:
      return std::string("INT16");
#endif
#ifdef HAS_INT32
    case INT32:
      return std::string("INT32");
#endif
#ifdef HAS_LONG
    case INT64:
      return std::string("INT64");
#endif
#ifdef HAS_BFLOAT16
    case BFLOAT16:
      return std::string("BFLOAT16");
#endif
#ifdef HAS_FLOAT32
    case FLOAT32:
      return std::string("FLOAT");
#endif
#ifdef HAS_DOUBLE
    case DOUBLE:
      return std::string("DOUBLE");
#endif
#ifdef HAS_FLOAT16
    case HALF:
      return std::string("HALF");
#endif
#ifdef HAS_BOOL
    case BOOL:
      return std::string("BOOL");
#endif
#ifdef HAS_FLOAT8
    case FLOAT8:
      return std::string("FLOAT8");
    case FLOAT8_E5M2:
      return std::string("FLOAT8_E5M2");
#endif
#ifdef HAS_UINT8
    case UINT8:
      return std::string("UINT8");
#endif
#ifdef HAS_UINT16
    case UINT16:
      return std::string("UINT16");
#endif
#ifdef HAS_UINT32
    case UINT32:
      return std::string("UINT32");
#endif
#ifdef HAS_UNSIGNEDLONG
    case UINT64:
      return std::string("UINT64");
#endif
#ifdef HAS_UTF8
    case UTF8:
      return std::string("UTF8");
#endif
#ifdef HAS_UTF16
    case UTF16:
      return std::string("UTF16");
#endif
#ifdef HAS_UTF32
    case UTF32:
      return std::string("UTF32");
#endif
    case UNKNOWN:
    default:
      return std::string("UNKNOWN");
  }
}

template <typename T>
SD_INLINE bool DataTypeUtils::castShapeInfo(const LongType *originalShapeInfo, T *newShapeInfo) {
  auto shapeInfoLength = *originalShapeInfo * 2 + 4;
  for (auto e = 0; e < shapeInfoLength; e++) {
    if (originalShapeInfo[e] < static_cast<LongType>(DataTypeUtils::max<T>())) {
      newShapeInfo[e] = static_cast<T>(originalShapeInfo[e]);
    } else
      return false;
  }

  return true;
}



///////////////////////////////////////////////////////////////////
// returns the difference between 1.0 and the next representable value of the given floating-point type
template <typename T>
SD_INLINE SD_HOST_DEVICE T DataTypeUtils::eps() {
#ifdef HAS_DOUBLE
  if constexpr (std::is_same_v<T, double>) {
    return DBL_EPSILON;
  } else
#endif
#ifdef HAS_FLOAT32
  if constexpr (std::is_same_v<T, float>) {
    return FLT_EPSILON;
  } else
#endif
#ifdef HAS_FLOAT16
  if constexpr (std::is_same_v<T, float16>) {
    return float16(0.00097656);
  } else
#endif
#ifdef HAS_BFLOAT16
  if constexpr (std::is_same_v<T, bfloat16>) {
    return bfloat16(0.0078125);  // Approximate bfloat16 epsilon
  } else
#endif
#ifdef HAS_FLOAT8
  if constexpr (std::is_same_v<T, float8>) {
    return float8::epsilon();
  } else if constexpr (std::is_same_v<T, float8_e5m2>) {
    return float8_e5m2::epsilon();
  } else
#endif
  {
    return T(0);
  }
}

template <typename T1, typename T2>
SD_INLINE std::vector<T2> DataTypeUtils::convertVector(const std::vector<T1> &vector) {
  std::vector<T2> result(vector.size());
  LongType vecSize = vector.size();
  for (LongType e = 0; e < vecSize; e++) result[e] = static_cast<T2>(vector[e]);

  return result;
}

// An element's width is a property of the dtype, not of which ops a selective build compiled: every
// storage dtype answers in every build (no HAS_* gate; each arm is a literal and every case label is an
// unconditional DataType enumerator). The meta-values have no element width and raise; the raise is
// [[noreturn]] in both passes, so no path falls off the end.
SD_INLINE SD_HOST_DEVICE size_t DataTypeUtils::sizeOfElement(DataType type) {
  switch (type) {
    case UINT8:
    case INT8:
    case FLOAT8:
    case FLOAT8_E5M2:
    case QINT8:
    case BOOL:
      return (size_t)1;

    case BFLOAT16:
    case HALF:
    case INT16:
    case QINT16:
    case UINT16:
      return (size_t)2;

    case UTF8:
    case UTF16:
    case UTF32:
    case INT32:
    case UINT32:
    case HALF2:
    case FLOAT32:
      return (size_t)4;

    case UINT64:
    case INT64:
    case DOUBLE:
      return (size_t)8;

    case INHERIT:
    case ANY:
    case AUTO:
    case UNKNOWN:
    default: {
#ifndef __CUDA_ARCH__
      std::string errorMessage;
      errorMessage += "DataTypeUtils::sizeOfElement: no element width for data type ";
      errorMessage += asString(type);
      THROW_EXCEPTION(errorMessage.c_str());
#else
      THROW_EXCEPTION_FORMATTED("DataTypeUtils::sizeOfElement: no element width for data type [%i]", asInt(type));
#endif
    }
  }
}

template <typename T>
SD_INLINE SD_HOST_DEVICE DataType DataTypeUtils::fromT() {
#ifdef HAS_BOOL
  if (std::is_same<T, bool>::value) {
    return BOOL;
  } else
#endif
#ifdef HAS_UTF8
  if (std::is_same<T, std::string>::value) {
    return UTF8;
  } else
#endif
#ifdef HAS_UTF16
  if (std::is_same<T, std::u16string>::value) {
    return UTF16;
  } else
#endif
#ifdef HAS_UTF32
  if (std::is_same<T, std::u32string>::value) {
    return UTF32;
  } else
#endif
#ifdef HAS_FLOAT32
  if (std::is_same<T, float>::value) {
    return FLOAT32;
  } else
#endif
#ifdef HAS_FLOAT16
  if (std::is_same<T, float16>::value) {
    return HALF;
  } else
#endif
#ifdef HAS_BFLOAT16
  if (std::is_same<T, bfloat16>::value) {
    return BFLOAT16;
  } else
#endif
#ifdef HAS_FLOAT8
  if (std::is_same<T, float8>::value) {
    return FLOAT8;
  } else
  if (std::is_same<T, float8_e5m2>::value) {
    return FLOAT8_E5M2;
  } else
#endif
#ifdef HAS_DOUBLE
  if (std::is_same<T, double>::value) {
    return DOUBLE;
  } else
#endif
#ifdef HAS_INT8
  if (std::is_same<T, int8_t>::value) {
    return INT8;
  } else
#endif
#ifdef HAS_INT16
  if (std::is_same<T, int16_t>::value) {
    return INT16;
  } else
  if (std::is_same<T, short int>::value) {
    return INT16;
  } else
#endif
#ifdef HAS_INT32
  if (std::is_same<T, int>::value) {
    return INT32;
  } else
#endif
#ifdef HAS_LONG
  if (std::is_same<T, LongType>::value) {
    return INT64;
  } else
#endif
#ifdef HAS_UINT8
  if (std::is_same<T, uint8_t>::value) {
    return UINT8;
  } else
#endif
#ifdef HAS_UINT16
  if (std::is_same<T, uint16_t>::value) {
    return UINT16;
  } else
#endif
#ifdef HAS_UINT32
  if (std::is_same<T, uint32_t>::value) {
    return UINT32;
  } else
#endif
#ifdef HAS_UNSIGNEDLONG
  if (std::is_same<T, UnsignedLong>::value) {
    return UINT64;
  } else
#endif
  {
    return INHERIT;
  }
}
}  // namespace sd

#endif  // DATATYPEUTILS_H