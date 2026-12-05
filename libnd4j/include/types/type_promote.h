//
// Created by agibsonccc on 11/22/24.
//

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


#ifndef LIBND4J_TYPE_PROMOTE_H
#define LIBND4J_TYPE_PROMOTE_H

// Deliberately NOT #include <types/types.h>: float16.h/bfloat16.h need to include this
// header for their own mixed-operand operators, and types.h includes float16.h and
// bfloat16.h -- going through types.h here would make this a self-referential cycle
// through float16.h's/bfloat16.h's own include guards, landing at an unpredictable point
// in their expansion. type_boilerplate.h gives the HAS_* selective-rendering macros
// (and, transitively, <cstdint>/<type_traits>) without that cycle; the two forward
// declarations are all the type_rank<float16>/type_rank<bfloat16> specializations below
// need (they specialize on the type name, they don't need it complete).
//
// array/DataType.h is safe to include here (unlike array/DataTypeUtils.h or types/types.h):
// it is the bare DataType enum with no #includes of its own, so pulling it in cannot re-enter
// the float16.h/bfloat16.h cycle above. array/DataTypeJoin.h adds only the enum's join
// (ADR-0166) on top of that same dependency-free enum -- see its own top-of-file comment for
// why the join's decision procedure had to move there instead of staying on DataTypeUtils.
#include <system/type_boilerplate.h>
#include <array/DataType.h>
#include <array/DataTypeJoin.h>
#include <string>

// Global-scope forward declarations of the real ::float16/::bfloat16. This header owns
// its namespace (sd::math, where every promote_type caller and the macros below refer
// to it) and must be included at global scope: included inside a namespace block,
// these declarations would name a distinct, incomplete float16 in that namespace.
struct float16;
struct bfloat16;

namespace sd {
namespace math {

/*
 * Enhanced Type Ranking System with ML Awareness:
type_rank template and its specializations assign an integer rank to each supported type.
This ranking helps in determining the "promoted" type when combining different types.

Type Promotion Traits:
promote_type and promote_type3 templates determine the promoted type between two or three types based on their ranks.

Type Name System:
type_name template and its specializations provide a string representation for each supported type.

Helper Functions and Macros:
promote function template converts a value to the promoted type.
Macros like INSTANTIATE_PROMOTE and CALLBACK_INSTANTIATE_PROMOTE help in instantiating the promote function for different type combinations.
PROMOTE_ARGS macro handles function arguments correctly.

ML-Aware Extensions:
- String type rankings (-10 for UTF types)
- Quantization pattern detection
- Semantic validation functions
 */

// Type ranking system with fallback and ML-aware rankings
template<typename T>
struct type_rank {
  // Default fallback - gives a very low rank to unknown types
  static constexpr int value = -1;
};

#if defined(HAS_BOOL)
template<> struct type_rank<bool>        : std::integral_constant<int, 1> {};
#endif

#if defined(HAS_INT8)
template<> struct type_rank<int8_t>      : std::integral_constant<int, 2> {};
#endif

#if defined(HAS_UINT8)
template<> struct type_rank<uint8_t>     : std::integral_constant<int, 2> {};
#endif

#if defined(HAS_INT16)
template<> struct type_rank<int16_t>     : std::integral_constant<int, 3> {};
#endif

#if defined(HAS_UINT16)
template<> struct type_rank<uint16_t>    : std::integral_constant<int, 3> {};
#endif

#if defined(HAS_INT32)
template<> struct type_rank<int32_t>     : std::integral_constant<int, 4> {};
#endif

#if defined(HAS_UINT32)
template<> struct type_rank<uint32_t>    : std::integral_constant<int, 4> {};
#endif

template<> struct type_rank<int64_t>     : std::integral_constant<int, 5> {};
#if !defined(__APPLE__) && !defined(_WIN32)
template<> struct type_rank<long long int> : std::integral_constant<int, 5> {};
#endif
template<> struct type_rank<uint64_t>    : std::integral_constant<int, 5> {};

// Add unsigned long for macOS which is causing the compile error
#if defined(__APPLE__)
template<> struct type_rank<unsigned long> : std::integral_constant<int, 5> {};
#endif

// FIXED: Only specialize for float16/bfloat16 if they are actually enabled
#if defined(HAS_FLOAT16)
template<> struct type_rank<float16>     : std::integral_constant<int, 6> {};
#endif

#if defined(HAS_BFLOAT16)
template<> struct type_rank<bfloat16>    : std::integral_constant<int, 6> {};
#endif

#if defined(HAS_FLOAT32)
template<> struct type_rank<float>       : std::integral_constant<int, 7> {};
#endif

#if defined(HAS_DOUBLE)
template<> struct type_rank<double>      : std::integral_constant<int, 8> {};
#endif

// String type rankings (negative values for special handling)
#if defined(SD_ENABLE_STRING_OPERATIONS) || defined(HAS_UTF8)
template<> struct type_rank<std::string> : std::integral_constant<int, -10> {};
#endif

#if defined(SD_ENABLE_STRING_OPERATIONS) || defined(HAS_UTF16)
template<> struct type_rank<std::u16string> : std::integral_constant<int, -10> {};
#endif

#if defined(SD_ENABLE_STRING_OPERATIONS) || defined(HAS_UTF32)
template<> struct type_rank<std::u32string> : std::integral_constant<int, -10> {};
#endif

// SFINAE helper to check if a type has a valid type_rank
template<typename T, typename = void>
struct has_type_rank : std::false_type {};

template<typename T>
struct has_type_rank<T, typename std::enable_if<(type_rank<T>::value >= -10)>::type> : std::true_type {};

// Compile-time T -> DataType mapping (ADR-0166): the forward half of promote_type's join below.
// Mirrors type_rank's own HAS_*-guarded specialization set exactly -- same types, same guards --
// so a type with a type_rank specialization always has a type_to_datatype one too, and vice
// versa. The unspecialized primary maps to DataType::UNKNOWN, a sentinel no real arithmetic pair
// ever joins to; it exists so promote_type below can detect "T has no join mapping" (e.g. the
// FP8 structs, which have no type_rank specialization either -- see templatemath.h's
// math_eval_t, which handles that same absence explicitly) and fall back to the historical rank
// comparison for that type instead of a hard compile error.
template<typename T>
struct type_to_datatype {
  static constexpr DataType value = UNKNOWN;
};

#if defined(HAS_BOOL)
template<> struct type_to_datatype<bool> { static constexpr DataType value = BOOL; };
#endif

#if defined(HAS_INT8)
template<> struct type_to_datatype<int8_t> { static constexpr DataType value = INT8; };
#endif

#if defined(HAS_UINT8)
template<> struct type_to_datatype<uint8_t> { static constexpr DataType value = UINT8; };
#endif

#if defined(HAS_INT16)
template<> struct type_to_datatype<int16_t> { static constexpr DataType value = INT16; };
#endif

#if defined(HAS_UINT16)
template<> struct type_to_datatype<uint16_t> { static constexpr DataType value = UINT16; };
#endif

#if defined(HAS_INT32)
template<> struct type_to_datatype<int32_t> { static constexpr DataType value = INT32; };
#endif

#if defined(HAS_UINT32)
template<> struct type_to_datatype<uint32_t> { static constexpr DataType value = UINT32; };
#endif

template<> struct type_to_datatype<int64_t> { static constexpr DataType value = INT64; };
#if !defined(__APPLE__) && !defined(_WIN32)
template<> struct type_to_datatype<long long int> { static constexpr DataType value = INT64; };
#endif
template<> struct type_to_datatype<uint64_t> { static constexpr DataType value = UINT64; };

#if defined(__APPLE__)
template<> struct type_to_datatype<unsigned long> { static constexpr DataType value = UINT64; };
#endif

#if defined(HAS_FLOAT16)
template<> struct type_to_datatype<float16> { static constexpr DataType value = HALF; };
#endif

#if defined(HAS_BFLOAT16)
template<> struct type_to_datatype<bfloat16> { static constexpr DataType value = BFLOAT16; };
#endif

#if defined(HAS_FLOAT32)
template<> struct type_to_datatype<float> { static constexpr DataType value = FLOAT32; };
#endif

#if defined(HAS_DOUBLE)
template<> struct type_to_datatype<double> { static constexpr DataType value = DOUBLE; };
#endif

// Compile-time DataType -> T mapping (ADR-0166): the reverse half, used to materialize
// promote_type's answer as a concrete C++ type after joining via DataType. The unspecialized
// primary maps to void -- a harmless placeholder for a DataType the join is asked about from a
// not-both-mapped pair (never actually selected as promote_type's ::type in that case; see
// promote_type's own kBothMapped guard below -- the eager std::conditional branch that computes
// this still has to be well-formed even when it is not the one chosen).
template<DataType DT>
struct datatype_to_type {
  using type = void;
};

#if defined(HAS_BOOL)
template<> struct datatype_to_type<BOOL> { using type = bool; };
#endif

#if defined(HAS_INT8)
template<> struct datatype_to_type<INT8> { using type = int8_t; };
#endif

#if defined(HAS_UINT8)
template<> struct datatype_to_type<UINT8> { using type = uint8_t; };
#endif

#if defined(HAS_INT16)
template<> struct datatype_to_type<INT16> { using type = int16_t; };
#endif

#if defined(HAS_UINT16)
template<> struct datatype_to_type<UINT16> { using type = uint16_t; };
#endif

#if defined(HAS_INT32)
template<> struct datatype_to_type<INT32> { using type = int32_t; };
#endif

#if defined(HAS_UINT32)
template<> struct datatype_to_type<UINT32> { using type = uint32_t; };
#endif

template<> struct datatype_to_type<INT64> { using type = int64_t; };
template<> struct datatype_to_type<UINT64> { using type = uint64_t; };

#if defined(HAS_FLOAT16)
template<> struct datatype_to_type<HALF> { using type = float16; };
#endif

#if defined(HAS_BFLOAT16)
template<> struct datatype_to_type<BFLOAT16> { using type = bfloat16; };
#endif

#if defined(HAS_FLOAT32)
template<> struct datatype_to_type<FLOAT32> { using type = float; };
#endif

#if defined(HAS_DOUBLE)
template<> struct datatype_to_type<DOUBLE> { using type = double; };
#endif

// Helper to check if a type is a string type
template<typename T>
struct is_string_type : std::false_type {};

#if defined(SD_ENABLE_STRING_OPERATIONS)
template<> struct is_string_type<std::string> : std::true_type {};
template<> struct is_string_type<std::u16string> : std::true_type {};
template<> struct is_string_type<std::u32string> : std::true_type {};
#endif

// Helper to check if a type is a quantization type (int8/uint8)
template<typename T>
struct is_quantization_type : std::false_type {};

#if defined(HAS_INT8)
template<> struct is_quantization_type<int8_t> : std::true_type {};
#endif

#if defined(HAS_UINT8)
template<> struct is_quantization_type<uint8_t> : std::true_type {};
#endif

// Helper to check if a type is a floating point type
template<typename T>
struct is_floating_point_type : std::false_type {};

#if defined(HAS_FLOAT16)
template<> struct is_floating_point_type<float16> : std::true_type {};
#endif

#if defined(HAS_BFLOAT16)
template<> struct is_floating_point_type<bfloat16> : std::true_type {};
#endif

#if defined(HAS_FLOAT32)
template<> struct is_floating_point_type<float> : std::true_type {};
#endif

#if defined(HAS_DOUBLE)
template<> struct is_floating_point_type<double> : std::true_type {};
#endif

// Quantization pattern detection templates
template<typename T1, typename T2, typename T3>
struct is_quantization_pattern {
    // Forward quantization: (float, float, int8/uint8)
    static constexpr bool value = 
        is_floating_point_type<T1>::value && 
        is_floating_point_type<T2>::value && 
        is_quantization_type<T3>::value;
};

template<typename T1, typename T2, typename T3>
struct is_dequantization_pattern {
    // Dequantization: (int8/uint8, float, float)
    static constexpr bool value = 
        is_quantization_type<T1>::value && 
        is_floating_point_type<T2>::value && 
        is_floating_point_type<T3>::value;
};

template<typename T1, typename T2, typename T3>
struct is_mixed_quantization_pattern {
    // Mixed patterns: (int8/uint8, float, int8/uint8) or similar
    static constexpr bool value = 
        (is_quantization_type<T1>::value && is_floating_point_type<T2>::value) ||
        (is_floating_point_type<T1>::value && is_quantization_type<T2>::value);
};

// String + numeric pattern detection for NLP operations
template<typename T1, typename T2>
struct is_string_numeric_pattern {
    static constexpr bool value = 
        (is_string_type<T1>::value && !is_string_type<T2>::value) ||
        (!is_string_type<T1>::value && is_string_type<T2>::value);
};

// Triple string pattern detection (should be avoided)
template<typename T1, typename T2, typename T3>
struct is_triple_string_pattern {
    static constexpr bool value = 
        is_string_type<T1>::value && 
        is_string_type<T2>::value && 
        is_string_type<T3>::value;
};

// ML operation semantic validation
template<typename T1, typename T2, typename T3>
struct is_semantically_valid_ml_combination {
    static constexpr bool value = 
        // Allow quantization patterns
        is_quantization_pattern<T1, T2, T3>::value ||
        is_dequantization_pattern<T1, T2, T3>::value ||
        is_mixed_quantization_pattern<T1, T2, T3>::value ||
        // Reject triple string operations
        !is_triple_string_pattern<T1, T2, T3>::value;
};

// Safe promote_type trait that only works with enabled types
template<typename T1, typename T2, typename Enable = void>
struct promote_type {
  // Fallback - if either type doesn't have a rank, default to T1
  using type = T1;
};

// ADR-0166: promote_type is the compile-time image of DataTypeUtils::resultType. Both sides
// delegate to the identical sd::dtypejoin::resultTypeJoin (array/DataTypeJoin.h), so this
// trait and the runtime join cannot drift apart again the way the old rank-max comparison did
// (type_rank ranked float16/bfloat16 at an equal rank and broke the tie by argument position --
// promote_type<float16,bfloat16> was float16 but promote_type<bfloat16,float16> was bfloat16 --
// and ranked int8/uint16-shaped mixed-signedness pairs by rank alone, which can narrow below
// the wider operand; resultTypeJoin fixes both: both orders now give float (FLOAT32), and mixed
// signedness widens to a strictly-covering type, never narrows). See type_promote.h's own
// static_asserts below for the exhaustive 13x13 proof.
//
// kBothMapped guards a fallback, not a workaround: has_type_rank<T>::value is true for *any* T
// without its own type_rank specialization too (the unspecialized primary's rank of -1 passes
// has_type_rank's `>= -10` test), so this specialization is reached for types that were never
// really ranked, such as the FP8 structs. type_to_datatype<T> has no specialization for such a
// T either (by the same design, mirroring type_rank's own guards), so kBothMapped is false for
// them and this trait falls back to the pre-existing rank comparison verbatim -- behavior for
// every type outside the 13-type join's domain is completely unchanged.
template<typename T1, typename T2>
struct promote_type<T1, T2, typename std::enable_if<
                                has_type_rank<T1>::value && has_type_rank<T2>::value
                                >::type> {
 private:
  static constexpr bool kBothMapped =
      type_to_datatype<T1>::value != UNKNOWN && type_to_datatype<T2>::value != UNKNOWN;

  using JoinedType = typename datatype_to_type<
      dtypejoin::resultTypeJoin(type_to_datatype<T1>::value, type_to_datatype<T2>::value)>::type;

  using LegacyRankedType =
      typename std::conditional<(type_rank<T1>::value >= type_rank<T2>::value), T1, T2>::type;

 public:
  using type = typename std::conditional<kBothMapped, JoinedType, LegacyRankedType>::type;
};

// Special case for string types - don't promote across string boundaries
template<typename T1, typename T2>
struct promote_type<T1, T2, typename std::enable_if<
                                is_string_type<T1>::value && !is_string_type<T2>::value
                                >::type> {
  using type = T1; // Keep string type when mixed with numeric
};

template<typename T1, typename T2>
struct promote_type<T1, T2, typename std::enable_if<
                                !is_string_type<T1>::value && is_string_type<T2>::value
                                >::type> {
  using type = T2; // Keep string type when mixed with numeric
};

// promote function template with SFINAE guard
template <typename Type1, typename Type2, typename ValueType>
typename std::enable_if<
    has_type_rank<Type1>::value && has_type_rank<Type2>::value,
    typename promote_type<Type1, Type2>::type
    >::type promote(ValueType value) {
  return static_cast<typename promote_type<Type1, Type2>::type>(value);
}

// Fallback promote function for disabled types
template <typename Type1, typename Type2, typename ValueType>
typename std::enable_if<
    !has_type_rank<Type1>::value || !has_type_rank<Type2>::value,
    Type1
    >::type promote(ValueType value) {
  return static_cast<Type1>(value);
}

// promote_type3 trait for three types with safety checks and ML awareness
template<typename T1, typename T2, typename T3, typename Enable = void>
struct promote_type3 {
  using type = T1; // Fallback
};

template<typename T1, typename T2, typename T3>
struct promote_type3<T1, T2, T3, typename std::enable_if<
                                     has_type_rank<T1>::value && 
                                     has_type_rank<T2>::value && 
                                     has_type_rank<T3>::value &&
                                     is_semantically_valid_ml_combination<T1, T2, T3>::value
                                     >::type> {
  using type = typename promote_type<typename promote_type<T1, T2>::type, T3>::type;
};

// Extension for 3-type operations with quantization awareness
template<typename T1, typename T2, typename T3>
struct promote_type3_quantization_aware {
    using type = typename std::conditional<
        is_quantization_pattern<T1, T2, T3>::value,
        T3, // For quantization, use the output type (typically int8/uint8)
        typename std::conditional<
            is_dequantization_pattern<T1, T2, T3>::value,
            T3, // For dequantization, use the output type (typically float)
            typename promote_type3<T1, T2, T3>::type
        >::type
    >::type;
};

// Primary template for type_name - undefined to trigger a compile-time error for unsupported types
template<typename T>
struct type_name;

#if defined(HAS_BOOL)
template<> struct type_name<bool>        { static const char* get() { return "bool"; } };
#endif

#if defined(HAS_INT8)
template<> struct type_name<int8_t>      { static const char* get() { return "int8_t"; } };
#endif

#if defined(HAS_UINT8)
template<> struct type_name<uint8_t>     { static const char* get() { return "uint8_t"; } };
#endif

#if defined(HAS_INT16)
template<> struct type_name<int16_t>     { static const char* get() { return "int16_t"; } };
#endif

#if defined(HAS_UINT16)
template<> struct type_name<uint16_t>    { static const char* get() { return "uint16_t"; } };
#endif

#if defined(HAS_INT32)
template<> struct type_name<int32_t>     { static const char* get() { return "int32_t"; } };
#endif

#if defined(HAS_UINT32)
template<> struct type_name<uint32_t>    { static const char* get() { return "uint32_t"; } };
#endif

#if defined(HAS_INT64)
template<> struct type_name<int64_t>     { static const char* get() { return "int64_t"; } };
#if !defined(__APPLE__) && !defined(_WIN32)
template<> struct type_name<long long int> { static const char* get() { return "long long int"; } };
#endif
#endif

#if defined(HAS_UINT64)
template<> struct type_name<uint64_t>    { static const char* get() { return "uint64_t"; } };
#endif

// Add unsigned long for macOS which is causing the compile error
#if defined(__APPLE__)
template<> struct type_name<unsigned long> { static const char* get() { return "unsigned long"; } };
#endif

// FIXED: Only specialize type_name for enabled types
#if defined(HAS_FLOAT16)
template<> struct type_name<float16>     { static const char* get() { return "float16"; } };
#endif

#if defined(HAS_BFLOAT16)
template<> struct type_name<bfloat16>    { static const char* get() { return "bfloat16"; } };
#endif

#if defined(HAS_FLOAT32)
template<> struct type_name<float>       { static const char* get() { return "float"; } };
#endif

#if defined(HAS_DOUBLE)
template<> struct type_name<double>      { static const char* get() { return "double"; } };
#endif

// String type names
#if defined(SD_ENABLE_STRING_OPERATIONS) || defined(HAS_UTF8)
template<> struct type_name<std::string> { static const char* get() { return "std::string"; } };
#endif

#if defined(SD_ENABLE_STRING_OPERATIONS) || defined(HAS_UTF16)
template<> struct type_name<std::u16string> { static const char* get() { return "std::u16string"; } };
#endif

#if defined(SD_ENABLE_STRING_OPERATIONS) || defined(HAS_UTF32)
template<> struct type_name<std::u32string> { static const char* get() { return "std::u32string"; } };
#endif

// Helper function to get type name with fallback
template<typename T>
const char* get_type_name() {
  return type_name<T>::get();
}

// ML-aware helper functions for runtime type checking
template<typename T1, typename T2, typename T3>
constexpr bool is_valid_quantization_combination() {
    return is_quantization_pattern<T1, T2, T3>::value || 
           is_dequantization_pattern<T1, T2, T3>::value ||
           is_mixed_quantization_pattern<T1, T2, T3>::value;
}

template<typename T1, typename T2, typename T3>
constexpr bool is_valid_ml_combination() {
    return is_semantically_valid_ml_combination<T1, T2, T3>::value;
}

template<typename T1, typename T2>
constexpr bool is_valid_string_numeric_combination() {
    return is_string_numeric_pattern<T1, T2>::value;
}

// Quantization-aware promotion helpers
template<typename T1, typename T2, typename T3>
using quantization_aware_promote_t = typename promote_type3_quantization_aware<T1, T2, T3>::type;

// Runtime validation functions (for debugging and validation)
template<typename T1, typename T2, typename T3>
bool validate_type_combination_semantics() {
    // Check for problematic patterns
    if (is_triple_string_pattern<T1, T2, T3>::value) {
        return false; // Triple string operations are semantically invalid
    }
    
    // Check type availability
    if (!has_type_rank<T1>::value || !has_type_rank<T2>::value || !has_type_rank<T3>::value) {
        return false; // Unknown types
    }
    
    // All other combinations are valid
    return true;
}

// ADR-0166 compile-time proof: promote_type agrees with the join (sd::dtypejoin::resultTypeJoin
// -- the same function DataTypeUtils::resultType delegates to, so agreement here *is* agreement
// with resultType) and is symmetric, for every pair of the 13 arithmetic C++ types the join's
// lattice covers (BOOL kind, the 8 integer types, and the 3 "float kind" widths HALF/BFLOAT16
// share plus FLOAT32/DOUBLE). Guarded on every type actually being compiled: a selective build
// missing one of these 13 never reaches promote_type's new join branch for it in the first
// place (type_to_datatype<T> has no specialization either, so kBothMapped is false and
// promote_type falls back to the untouched legacy rank comparison -- see promote_type's own
// comment above), so there is nothing for a narrower build to prove here, and asserting against
// a type whose own type_to_datatype specialization does not exist would not compile.
#if defined(HAS_BOOL) && defined(HAS_INT8) && defined(HAS_UINT8) && defined(HAS_INT16) && \
    defined(HAS_UINT16) && defined(HAS_INT32) && defined(HAS_UINT32) && defined(HAS_FLOAT16) && \
    defined(HAS_BFLOAT16) && defined(HAS_FLOAT32) && defined(HAS_DOUBLE)

#define SD_ADR0166_PROMOTE_AGREES(T1, T2)                                                        \
  static_assert(                                                                                 \
      std::is_same<typename promote_type<T1, T2>::type,                                          \
                   typename datatype_to_type<dtypejoin::resultTypeJoin(                          \
                       type_to_datatype<T1>::value, type_to_datatype<T2>::value)>::type>::value,  \
      "promote_type<" #T1 "," #T2 "> must equal sd::dtypejoin::resultTypeJoin's answer (ADR-0166)");

// 13x13 = 169 ordered pairs. resultTypeJoin is manifestly symmetric (DataTypeJoin.h's own
// comment), so proving agreement for both (A,B) and (B,A) against it -- which this full grid
// does for every pair below -- transitively proves promote_type<A,B>::type ==
// promote_type<B,A>::type too; the explicit SD_ADR0166_PROMOTE_SYMMETRIC checks further below
// restate that directly (without going through resultTypeJoin at all) for the specific pairs
// ADR-0166's own defect report named.
SD_ADR0166_PROMOTE_AGREES(bool, bool)
SD_ADR0166_PROMOTE_AGREES(bool, int8_t)
SD_ADR0166_PROMOTE_AGREES(bool, uint8_t)
SD_ADR0166_PROMOTE_AGREES(bool, int16_t)
SD_ADR0166_PROMOTE_AGREES(bool, uint16_t)
SD_ADR0166_PROMOTE_AGREES(bool, int32_t)
SD_ADR0166_PROMOTE_AGREES(bool, uint32_t)
SD_ADR0166_PROMOTE_AGREES(bool, int64_t)
SD_ADR0166_PROMOTE_AGREES(bool, uint64_t)
SD_ADR0166_PROMOTE_AGREES(bool, float16)
SD_ADR0166_PROMOTE_AGREES(bool, bfloat16)
SD_ADR0166_PROMOTE_AGREES(bool, float)
SD_ADR0166_PROMOTE_AGREES(bool, double)

SD_ADR0166_PROMOTE_AGREES(int8_t, bool)
SD_ADR0166_PROMOTE_AGREES(int8_t, int8_t)
SD_ADR0166_PROMOTE_AGREES(int8_t, uint8_t)
SD_ADR0166_PROMOTE_AGREES(int8_t, int16_t)
SD_ADR0166_PROMOTE_AGREES(int8_t, uint16_t)
SD_ADR0166_PROMOTE_AGREES(int8_t, int32_t)
SD_ADR0166_PROMOTE_AGREES(int8_t, uint32_t)
SD_ADR0166_PROMOTE_AGREES(int8_t, int64_t)
SD_ADR0166_PROMOTE_AGREES(int8_t, uint64_t)
SD_ADR0166_PROMOTE_AGREES(int8_t, float16)
SD_ADR0166_PROMOTE_AGREES(int8_t, bfloat16)
SD_ADR0166_PROMOTE_AGREES(int8_t, float)
SD_ADR0166_PROMOTE_AGREES(int8_t, double)

SD_ADR0166_PROMOTE_AGREES(uint8_t, bool)
SD_ADR0166_PROMOTE_AGREES(uint8_t, int8_t)
SD_ADR0166_PROMOTE_AGREES(uint8_t, uint8_t)
SD_ADR0166_PROMOTE_AGREES(uint8_t, int16_t)
SD_ADR0166_PROMOTE_AGREES(uint8_t, uint16_t)
SD_ADR0166_PROMOTE_AGREES(uint8_t, int32_t)
SD_ADR0166_PROMOTE_AGREES(uint8_t, uint32_t)
SD_ADR0166_PROMOTE_AGREES(uint8_t, int64_t)
SD_ADR0166_PROMOTE_AGREES(uint8_t, uint64_t)
SD_ADR0166_PROMOTE_AGREES(uint8_t, float16)
SD_ADR0166_PROMOTE_AGREES(uint8_t, bfloat16)
SD_ADR0166_PROMOTE_AGREES(uint8_t, float)
SD_ADR0166_PROMOTE_AGREES(uint8_t, double)

SD_ADR0166_PROMOTE_AGREES(int16_t, bool)
SD_ADR0166_PROMOTE_AGREES(int16_t, int8_t)
SD_ADR0166_PROMOTE_AGREES(int16_t, uint8_t)
SD_ADR0166_PROMOTE_AGREES(int16_t, int16_t)
SD_ADR0166_PROMOTE_AGREES(int16_t, uint16_t)
SD_ADR0166_PROMOTE_AGREES(int16_t, int32_t)
SD_ADR0166_PROMOTE_AGREES(int16_t, uint32_t)
SD_ADR0166_PROMOTE_AGREES(int16_t, int64_t)
SD_ADR0166_PROMOTE_AGREES(int16_t, uint64_t)
SD_ADR0166_PROMOTE_AGREES(int16_t, float16)
SD_ADR0166_PROMOTE_AGREES(int16_t, bfloat16)
SD_ADR0166_PROMOTE_AGREES(int16_t, float)
SD_ADR0166_PROMOTE_AGREES(int16_t, double)

SD_ADR0166_PROMOTE_AGREES(uint16_t, bool)
SD_ADR0166_PROMOTE_AGREES(uint16_t, int8_t)
SD_ADR0166_PROMOTE_AGREES(uint16_t, uint8_t)
SD_ADR0166_PROMOTE_AGREES(uint16_t, int16_t)
SD_ADR0166_PROMOTE_AGREES(uint16_t, uint16_t)
SD_ADR0166_PROMOTE_AGREES(uint16_t, int32_t)
SD_ADR0166_PROMOTE_AGREES(uint16_t, uint32_t)
SD_ADR0166_PROMOTE_AGREES(uint16_t, int64_t)
SD_ADR0166_PROMOTE_AGREES(uint16_t, uint64_t)
SD_ADR0166_PROMOTE_AGREES(uint16_t, float16)
SD_ADR0166_PROMOTE_AGREES(uint16_t, bfloat16)
SD_ADR0166_PROMOTE_AGREES(uint16_t, float)
SD_ADR0166_PROMOTE_AGREES(uint16_t, double)

SD_ADR0166_PROMOTE_AGREES(int32_t, bool)
SD_ADR0166_PROMOTE_AGREES(int32_t, int8_t)
SD_ADR0166_PROMOTE_AGREES(int32_t, uint8_t)
SD_ADR0166_PROMOTE_AGREES(int32_t, int16_t)
SD_ADR0166_PROMOTE_AGREES(int32_t, uint16_t)
SD_ADR0166_PROMOTE_AGREES(int32_t, int32_t)
SD_ADR0166_PROMOTE_AGREES(int32_t, uint32_t)
SD_ADR0166_PROMOTE_AGREES(int32_t, int64_t)
SD_ADR0166_PROMOTE_AGREES(int32_t, uint64_t)
SD_ADR0166_PROMOTE_AGREES(int32_t, float16)
SD_ADR0166_PROMOTE_AGREES(int32_t, bfloat16)
SD_ADR0166_PROMOTE_AGREES(int32_t, float)
SD_ADR0166_PROMOTE_AGREES(int32_t, double)

SD_ADR0166_PROMOTE_AGREES(uint32_t, bool)
SD_ADR0166_PROMOTE_AGREES(uint32_t, int8_t)
SD_ADR0166_PROMOTE_AGREES(uint32_t, uint8_t)
SD_ADR0166_PROMOTE_AGREES(uint32_t, int16_t)
SD_ADR0166_PROMOTE_AGREES(uint32_t, uint16_t)
SD_ADR0166_PROMOTE_AGREES(uint32_t, int32_t)
SD_ADR0166_PROMOTE_AGREES(uint32_t, uint32_t)
SD_ADR0166_PROMOTE_AGREES(uint32_t, int64_t)
SD_ADR0166_PROMOTE_AGREES(uint32_t, uint64_t)
SD_ADR0166_PROMOTE_AGREES(uint32_t, float16)
SD_ADR0166_PROMOTE_AGREES(uint32_t, bfloat16)
SD_ADR0166_PROMOTE_AGREES(uint32_t, float)
SD_ADR0166_PROMOTE_AGREES(uint32_t, double)

SD_ADR0166_PROMOTE_AGREES(int64_t, bool)
SD_ADR0166_PROMOTE_AGREES(int64_t, int8_t)
SD_ADR0166_PROMOTE_AGREES(int64_t, uint8_t)
SD_ADR0166_PROMOTE_AGREES(int64_t, int16_t)
SD_ADR0166_PROMOTE_AGREES(int64_t, uint16_t)
SD_ADR0166_PROMOTE_AGREES(int64_t, int32_t)
SD_ADR0166_PROMOTE_AGREES(int64_t, uint32_t)
SD_ADR0166_PROMOTE_AGREES(int64_t, int64_t)
SD_ADR0166_PROMOTE_AGREES(int64_t, uint64_t)
SD_ADR0166_PROMOTE_AGREES(int64_t, float16)
SD_ADR0166_PROMOTE_AGREES(int64_t, bfloat16)
SD_ADR0166_PROMOTE_AGREES(int64_t, float)
SD_ADR0166_PROMOTE_AGREES(int64_t, double)

SD_ADR0166_PROMOTE_AGREES(uint64_t, bool)
SD_ADR0166_PROMOTE_AGREES(uint64_t, int8_t)
SD_ADR0166_PROMOTE_AGREES(uint64_t, uint8_t)
SD_ADR0166_PROMOTE_AGREES(uint64_t, int16_t)
SD_ADR0166_PROMOTE_AGREES(uint64_t, uint16_t)
SD_ADR0166_PROMOTE_AGREES(uint64_t, int32_t)
SD_ADR0166_PROMOTE_AGREES(uint64_t, uint32_t)
SD_ADR0166_PROMOTE_AGREES(uint64_t, int64_t)
SD_ADR0166_PROMOTE_AGREES(uint64_t, uint64_t)
SD_ADR0166_PROMOTE_AGREES(uint64_t, float16)
SD_ADR0166_PROMOTE_AGREES(uint64_t, bfloat16)
SD_ADR0166_PROMOTE_AGREES(uint64_t, float)
SD_ADR0166_PROMOTE_AGREES(uint64_t, double)

SD_ADR0166_PROMOTE_AGREES(float16, bool)
SD_ADR0166_PROMOTE_AGREES(float16, int8_t)
SD_ADR0166_PROMOTE_AGREES(float16, uint8_t)
SD_ADR0166_PROMOTE_AGREES(float16, int16_t)
SD_ADR0166_PROMOTE_AGREES(float16, uint16_t)
SD_ADR0166_PROMOTE_AGREES(float16, int32_t)
SD_ADR0166_PROMOTE_AGREES(float16, uint32_t)
SD_ADR0166_PROMOTE_AGREES(float16, int64_t)
SD_ADR0166_PROMOTE_AGREES(float16, uint64_t)
SD_ADR0166_PROMOTE_AGREES(float16, float16)
SD_ADR0166_PROMOTE_AGREES(float16, bfloat16)
SD_ADR0166_PROMOTE_AGREES(float16, float)
SD_ADR0166_PROMOTE_AGREES(float16, double)

SD_ADR0166_PROMOTE_AGREES(bfloat16, bool)
SD_ADR0166_PROMOTE_AGREES(bfloat16, int8_t)
SD_ADR0166_PROMOTE_AGREES(bfloat16, uint8_t)
SD_ADR0166_PROMOTE_AGREES(bfloat16, int16_t)
SD_ADR0166_PROMOTE_AGREES(bfloat16, uint16_t)
SD_ADR0166_PROMOTE_AGREES(bfloat16, int32_t)
SD_ADR0166_PROMOTE_AGREES(bfloat16, uint32_t)
SD_ADR0166_PROMOTE_AGREES(bfloat16, int64_t)
SD_ADR0166_PROMOTE_AGREES(bfloat16, uint64_t)
SD_ADR0166_PROMOTE_AGREES(bfloat16, float16)
SD_ADR0166_PROMOTE_AGREES(bfloat16, bfloat16)
SD_ADR0166_PROMOTE_AGREES(bfloat16, float)
SD_ADR0166_PROMOTE_AGREES(bfloat16, double)

SD_ADR0166_PROMOTE_AGREES(float, bool)
SD_ADR0166_PROMOTE_AGREES(float, int8_t)
SD_ADR0166_PROMOTE_AGREES(float, uint8_t)
SD_ADR0166_PROMOTE_AGREES(float, int16_t)
SD_ADR0166_PROMOTE_AGREES(float, uint16_t)
SD_ADR0166_PROMOTE_AGREES(float, int32_t)
SD_ADR0166_PROMOTE_AGREES(float, uint32_t)
SD_ADR0166_PROMOTE_AGREES(float, int64_t)
SD_ADR0166_PROMOTE_AGREES(float, uint64_t)
SD_ADR0166_PROMOTE_AGREES(float, float16)
SD_ADR0166_PROMOTE_AGREES(float, bfloat16)
SD_ADR0166_PROMOTE_AGREES(float, float)
SD_ADR0166_PROMOTE_AGREES(float, double)

SD_ADR0166_PROMOTE_AGREES(double, bool)
SD_ADR0166_PROMOTE_AGREES(double, int8_t)
SD_ADR0166_PROMOTE_AGREES(double, uint8_t)
SD_ADR0166_PROMOTE_AGREES(double, int16_t)
SD_ADR0166_PROMOTE_AGREES(double, uint16_t)
SD_ADR0166_PROMOTE_AGREES(double, int32_t)
SD_ADR0166_PROMOTE_AGREES(double, uint32_t)
SD_ADR0166_PROMOTE_AGREES(double, int64_t)
SD_ADR0166_PROMOTE_AGREES(double, uint64_t)
SD_ADR0166_PROMOTE_AGREES(double, float16)
SD_ADR0166_PROMOTE_AGREES(double, bfloat16)
SD_ADR0166_PROMOTE_AGREES(double, float)
SD_ADR0166_PROMOTE_AGREES(double, double)

#undef SD_ADR0166_PROMOTE_AGREES

// Direct symmetry restatement (promote_type<A,B> vs promote_type<B,A>, without going through
// resultTypeJoin at all) for the exact pairs ADR-0166's defect report named: the float16 v
// bfloat16 equal-rank tie (order-dependent before this change: float16 one way, bfloat16 the
// other; both now float/FLOAT32) and the mixed-signedness integer pairs that used to narrow
// toward whichever operand came first.
#define SD_ADR0166_PROMOTE_SYMMETRIC(T1, T2)                                                \
  static_assert(                                                                            \
      std::is_same<typename promote_type<T1, T2>::type, typename promote_type<T2, T1>::type>::value, \
      "promote_type<" #T1 "," #T2 "> must be symmetric regardless of argument order (ADR-0166)");

SD_ADR0166_PROMOTE_SYMMETRIC(float16, bfloat16)
SD_ADR0166_PROMOTE_SYMMETRIC(int8_t, uint8_t)
SD_ADR0166_PROMOTE_SYMMETRIC(int8_t, uint16_t)
SD_ADR0166_PROMOTE_SYMMETRIC(uint32_t, int8_t)
SD_ADR0166_PROMOTE_SYMMETRIC(int64_t, uint64_t)

#undef SD_ADR0166_PROMOTE_SYMMETRIC

// And the specific worked answers ADR-0166 and its defect report both call out by name, so a
// future change that keeps the grid above "symmetric but wrong" (e.g. both orders agreeing on
// the old, narrower answer) cannot pass silently.
static_assert(std::is_same<promote_type<float16, bfloat16>::type, float>::value,
              "HALF x BFLOAT16 must join to FLOAT32 (neither dominates the other; ADR-0166)");
static_assert(std::is_same<promote_type<bfloat16, float16>::type, float>::value,
              "BFLOAT16 x HALF must join to FLOAT32 (neither dominates the other; ADR-0166)");
static_assert(std::is_same<promote_type<int8_t, uint16_t>::type, int32_t>::value,
              "INT8 x UINT16 must widen to INT32 (smallest signed type strictly wider than "
              "UINT16, not UINT16 itself; ADR-0166)");
static_assert(std::is_same<promote_type<int64_t, uint64_t>::type, double>::value,
              "INT64 x UINT64 must escalate to DOUBLE (no signed type wider than 64 bits; "
              "ADR-0166, matching NumPy)");

#endif  // all 13 ADR-0166 join types compiled

}  // namespace math
}  // namespace sd

// Macro to instantiate the promote function
#define INSTANTIATE_PROMOTE(a1, b1, FUNC_NAME, ARGS) \
    template sd::math::promote_type<GET_SECOND(a1), GET_SECOND(b1)>::type \
    sd::math::promote<GET_SECOND(a1), GET_SECOND(b1), GET_SECOND(a1)>(GET_SECOND(a1));

// Callback macro
#define CALLBACK_INSTANTIATE_PROMOTE(a1, b1, FUNC_NAME, ARGS) \
    INSTANTIATE_PROMOTE(a1, b1, FUNC_NAME, ARGS)

// ML-aware instantiation macros
#define INSTANTIATE_PROMOTE_ML_AWARE(a1, b1, c1, FUNC_NAME, ARGS) \
    template<> \
    typename std::enable_if< \
        sd::is_semantically_valid_ml_combination<GET_SECOND(a1), GET_SECOND(b1), GET_SECOND(c1)>::value, \
        sd::quantization_aware_promote_t<GET_SECOND(a1), GET_SECOND(b1), GET_SECOND(c1)> \
    >::type \
    sd::math::promote_ml_aware<GET_SECOND(a1), GET_SECOND(b1), GET_SECOND(c1)>(GET_SECOND(a1));

// Quantization-specific instantiation macro
#define INSTANTIATE_QUANTIZATION_PROMOTE(a1, b1, c1, FUNC_NAME, ARGS) \
    template<> \
    typename std::enable_if< \
        sd::is_valid_quantization_combination<GET_SECOND(a1), GET_SECOND(b1), GET_SECOND(c1)>(), \
        sd::quantization_aware_promote_t<GET_SECOND(a1), GET_SECOND(b1), GET_SECOND(c1)> \
    >::type \
    sd::math::promote_quantization<GET_SECOND(a1), GET_SECOND(b1), GET_SECOND(c1)>(GET_SECOND(a1));

#endif  // LIBND4J_TYPE_PROMOTE_H
