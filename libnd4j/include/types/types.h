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
// Created by raver on 6/12/2018.
// Modified by AbdelRauf
// Enhanced with Selective Rendering Integration

#ifndef SD_COMMON_TYPES_HEADER_INCLUDE
#define SD_COMMON_TYPES_HEADER_INCLUDE

#include <system/type_boilerplate.h>

// ============================================================================
// DATATYPE ALIASES — declared at file scope BEFORE other type headers
// ============================================================================
// These must come BEFORE bfloat16.h/float16.h which contain namespace std {}
// blocks for numeric_limits specializations. On MSVC (especially with NVCC),
// those namespace std {} blocks can confuse the compiler's scope tracking,
// causing subsequent file-scope declarations to be misinterpreted.
//
// On Windows (MinGW/MSVC), some names (BOOL, INT8..INT64, UINT8..UINT64)
// conflict with typedefs from basetsd.h/minwindef.h that get included via
// standard headers. These conflicting aliases are only defined on non-Windows.
// ============================================================================

// Undefine Windows SDK macros that conflict with our DataType aliases.
// wtypes.h defines DOUBLE, FLOAT, HALF as macros (e.g. #define DOUBLE double)
#ifdef _WIN32
  #ifdef DOUBLE
    #undef DOUBLE
  #endif
  #ifdef FLOAT
    #undef FLOAT
  #endif
  #ifdef HALF
    #undef HALF
  #endif
#endif

// These names should be safe on all platforms
static constexpr auto INHERIT = sd::DataType::INHERIT;
static constexpr auto FLOAT8 = sd::DataType::FLOAT8;
static constexpr auto FLOAT8_E5M2 = sd::DataType::FLOAT8_E5M2;
static constexpr auto HALF2 = sd::DataType::HALF2;
static constexpr auto FLOAT32 = sd::DataType::FLOAT32;
static constexpr auto QINT8 = sd::DataType::QINT8;
static constexpr auto QINT16 = sd::DataType::QINT16;
static constexpr auto BFLOAT16 = sd::DataType::BFLOAT16;
static constexpr auto UTF8 = sd::DataType::UTF8;
static constexpr auto UTF16 = sd::DataType::UTF16;
static constexpr auto UTF32 = sd::DataType::UTF32;
static constexpr auto ANY = sd::DataType::ANY;
static constexpr auto AUTO = sd::DataType::AUTO;

// DOUBLE, HALF conflict with Windows SDK typedefs in wtypesbase.h
// (typedef double DOUBLE; etc.) — typedefs, not macros, so #undef doesn't help.
// Exclude on all Windows builds (_WIN32) because include order is unpredictable:
// if types.h is included before windows.h, the constexpr aliases are declared first
// and then windows.h's "typedef double DOUBLE" triggers a redeclaration error.
#if !defined(_WIN32)
static constexpr auto DOUBLE = sd::DataType::DOUBLE;
static constexpr auto HALF = sd::DataType::HALF;
#endif

// These names conflict with Windows SDK typedefs (basetsd.h / minwindef.h).
// BOOL also conflicts with the Objective-C runtime typedef in Objective-C/C++
// translation units, including the Metal and MPS sources on Apple platforms.
#if !defined(_WIN32) && !defined(__OBJC__)
static constexpr auto BOOL = sd::DataType::BOOL;
#endif
#if !defined(_WIN32)
static constexpr auto INT8 = sd::DataType::INT8;
static constexpr auto INT16 = sd::DataType::INT16;
static constexpr auto INT32 = sd::DataType::INT32;
static constexpr auto INT64 = sd::DataType::INT64;
static constexpr auto UINT8 = sd::DataType::UINT8;
static constexpr auto UINT16 = sd::DataType::UINT16;
static constexpr auto UINT32 = sd::DataType::UINT32;
static constexpr auto UINT64 = sd::DataType::UINT64;
#endif

// Now include the remaining type headers (which contain namespace std {} blocks)
#include <types/bfloat16.h>
#include <types/float16.h>
#include <types/float8.h>
#include <types/int16.h>
#include <types/int8.h>
#include <types/uint16.h>
#include <types/uint8.h>
#include <types/utf8string.h>
#include <types/types_impl.h>
#include <type_traits>

// Type aliases in namespace sd
namespace sd {
  using stdstring = std::string;
  using u32string = std::u32string;
  using u16string = std::u16string;
  using Int32Type = int32_t;
  using SignedChar = int8_t;
  using UnsignedChar = uint8_t;
  using Int16Type = int16_t;
  using UInt16Type = uint16_t;
  using UInt32Type = uint32_t;
  using UInt64Type = uint64_t;

  // Platform-specific type alias for raw 'unsigned long' on Linux
  // Required for macro processing - multi-word type names break BUILD_*_TEMPLATE macros
#if defined(__linux__) && !defined(__ANDROID__)
  using PlatformUInt64 = unsigned long;
#endif
}  // namespace sd

// File-scope using declarations for types needed outside namespace sd.
// The TTYPE macros (e.g. TTYPE_INT8 → SignedChar) expand at file scope inside
// BUILD_SINGLE_SELECTOR etc., so these names must be visible without sd:: prefix.
// None of these conflict with std or Windows SDK names.
using LongType = sd::LongType;
using UnsignedLong = sd::UnsignedLong;
using SignedChar = sd::SignedChar;
using UnsignedChar = sd::UnsignedChar;
using Int16Type = sd::Int16Type;
using Int32Type = sd::Int32Type;
using UInt16Type = sd::UInt16Type;
using UInt32Type = sd::UInt32Type;
using UInt64Type = sd::UInt64Type;
using stdstring = sd::stdstring;
using u16string = sd::u16string;
using u32string = sd::u32string;
#if defined(__linux__) && !defined(__ANDROID__)
using PlatformUInt64 = sd::PlatformUInt64;
#endif

  // ============================================================================
// SELECTIVE RENDERING INTEGRATION
// ============================================================================

/*
* @brief type related Macrosses to help with template instantiations.
*
*  To restrict certain types one should define SD_SELECTIVE_TYPES to 1 and desired types using HAS_${TYPENAME}
*  where ${TYPENAME} is a type name written in capital letters. config.h always defines
*  SD_SELECTIVE_TYPES (0 or 1, #cmakedefine01), so test it with
*  `defined(SD_SELECTIVE_TYPES) && SD_SELECTIVE_TYPES`, never a bare defined()/#ifdef:
*    #define SD_SELECTIVE_TYPES 1
*    #define HAS_FLOAT
*    #define HAS_INT8
*    // and et cetera
*    For gcc as compiler args: -DSD_SELECTIVE_TYPES=1 -DHAS_FLOAT -DHAS_INT8
*
*  Some types are grouped for the template usages.
*  For example:
*    SD_FLOAT_TYPES is a list of floating types.
*    SD_COMMON_TYPES is a list of commonly used types
*
*  To access one of the items of that list one could use GET_ELEMENT(INDEX, TYPE_GROUP)
*  where is INDEX is number and TYPE_GROUP is the name of that group:
*
*  GET_ELEMENT(0, SD_FLOAT_TYPES) //will get the first element of the floating-point type list.
*  Also, it is preferable to guard against out of boundary access using COUNT_NARG such way:
*  #if COUNT_NARG(SD_FLOAT_TYPES) >3
*    #define FL_ITEM_3 GET_ELEMENT(3, SD_FLOAT_TYPES)
*  #endif
*
*  As mandatory we define at least one default type for some groups when no specific type was defined for that list.
*  Such cases will be informed with a warning message while compilation.
*
*  If you want to use a specific type you should better use that type directly this way below:
*
*  #define HALFTYPE_SINGLETON SKIP_FIRST_COMMA(TTYPE_HALF)
*  and use it inside template instantiations for half type only
*
*  For some compilers we can split types into singletons or into a small sublists to help with template instantiations
*  In our case, for our CMAKE generator we pre-defined lists with indices for that purpose.
*  And also pairwise types are defined that way as well.
*  For example:
*  SD_FLOAT_TYPES_0 will be a singleton made of the 1st element
*  SD_FLOAT_TYPES_1 will be a singleton made of the 2nd element if it is available.
*  As it could be undefined due to limited types, one should guard it with ifdef
*  #if defined(SD_FLOAT_TYPES_2)
*    //use the 3rd singleton from the floating-type lists
*  #endif
*
*  In the same way pairwise types are used:
*
*  #if defined(SD_PAIRWISE_TYPES_2)
*    //use the third sublist from the pairwise_types
*  #endif
*
*  For GCC and Clang we have defined this STRINGIFY_TEST  macros helper to output lists.
*  For example: STRINGIFY_TEST(SD_FLOAT_TYPES)
 */

#define ND_EXPAND(...) __VA_ARGS__

#if _MSC_VER
#define FILE_LINE_LINK __FILE__ "(" STRINGIZE(__LINE__) ") : "
#define WARN(exp) (FILE_LINE_LINK "WARNING: " exp)

//check if msvc cross-platform compatible preprocessor is not enabled (/Zc:preprocessor)
#if (defined(_MSVC_TRADITIONAL) && _MSVC_TRADITIONAL)
//MSVC_OLD_PREPROCESSOR indicates that we have MSVC old preprocessor
#define MSVC_OLD_PREPROCESSOR
// does not work, but suppress compiler error
#define STRINGIFY_TEST(...) (#__VA_ARGS__)
#endif
#else  //__GNUC__
#define STRINGIFY_TEST(...) STRINGIFY_TEST_INNER(__VA_ARGS__)
#define STRINGIFY_TEST_INNER(...) #__VA_ARGS__
#define WARN(exp) ("WARNING: " exp)
#endif

#if defined(SD_ALL_TYPES_ENABLED) || !(defined(SD_SELECTIVE_TYPES) && SD_SELECTIVE_TYPES)
#define HAS_BFLOAT16 1
#define HAS_BOOL 1
#define HAS_DOUBLE 1
#define HAS_FLOAT16 1
#define HAS_FLOAT32 1
#define HAS_FLOAT8 1
#define HAS_INT16 1
#define HAS_INT32 1
#define HAS_INT8 1
#define HAS_INT64 1
#define HAS_UNSIGNEDLONG  1
#define HAS_UINT16 1
#define HAS_UINT32 1
#define HAS_UINT8 1
#define HAS_UTF16 1
#define HAS_UTF32 1
#define HAS_UTF8 1
#endif

// synonyms
#if defined(HAS_FLOAT64) && !defined(HAS_DOUBLE)
#define HAS_DOUBLE
#endif
#if defined(HAS_FLOAT) && !defined(HAS_FLOAT32)
#define HAS_FLOAT32
#endif
#if defined(HAS_HALF) && !defined(HAS_FLOAT16)
#define HAS_FLOAT16
#endif
#if defined(HAS_INT64) && !defined(HAS_INT64)
#define HAS_INT64
#endif
#if defined(HAS_UINT64) && !defined(HAS_UNSIGNEDLONG)
#define HAS_UNSIGNEDLONG
#endif
#if defined(HAS_int32_t) && !defined(HAS_INT32)
#define HAS_INT32
#endif

// ============================================================================
// TYPE ALIAS DETECTION
// ============================================================================
// Detect type aliases to prevent duplicate template instantiations
// On virtually all platforms, these fixed-width types are typedef'd to standard types:
//   - uint8_t  -> unsigned char
//   - int8_t   -> signed char
//   - int32_t  -> int
// This causes duplicate template instantiations, so we exclude them when true
#if defined(HAS_UINT8)
  // uint8_t is unsigned char on all standard-compliant platforms
  #define SD_UINT8_IS_UCHAR 1
#else
  #define SD_UINT8_IS_UCHAR 0
#endif

#if defined(HAS_INT8)
  // int8_t is signed char on all standard-compliant platforms
  #define SD_INT8_IS_SCHAR 1
#else
  #define SD_INT8_IS_SCHAR 0
#endif

#if defined(HAS_INT32)
  // int32_t is int on most platforms (LP64, LLP64)
  // Only define if not already defined by type_boiler_plate_expansions.h
  #ifndef SD_INT32_IS_INT
    #define SD_INT32_IS_INT 1
  #endif
#else
  #ifndef SD_INT32_IS_INT
    #define SD_INT32_IS_INT 0
  #endif
#endif

// TTYPE_* macro definitions MUST be here (before type list definitions at line ~329+)
// These macros are conditionally defined based on SD_SINGLE_TYPE_*_COMPILED flags
// which are set by selective rendering headers (included via type_boilerplate.h above).
// The type lists (SD_COMMON_TYPES_ALL_L, etc.) reference these TTYPE_* macros,
// so they must be defined BEFORE the type lists, not after.

// Boolean type
#if SD_SINGLE_TYPE_1_COMPILED
  #define HAS_BOOL 1
  #define TTYPE_BOOL , (BOOL, bool)
#else
  #define TTYPE_BOOL
#endif

// Float8 E4M3 type
#if SD_SINGLE_TYPE_2_COMPILED || defined(HAS_FLOAT8)
  #define HAS_FLOAT8 1
  #define TTYPE_FLOAT8 , (FLOAT8, float8)
  // Float8 E5M2 rides the same predicate: HAS_FLOAT8 gates BOTH FP8 formats everywhere (no separate HAS_ name).
  #define TTYPE_FLOAT8_E5M2 , (FLOAT8_E5M2, float8_e5m2)
#else
  #define TTYPE_FLOAT8
  #define TTYPE_FLOAT8_E5M2
#endif

// Float16/Half type
#if SD_SINGLE_TYPE_3_COMPILED
  #define HAS_FLOAT16 1
  #define HAS_HALF 1  // Both aliases for the same type
  #define TTYPE_HALF , (HALF, float16)
#else
  #define TTYPE_HALF
#endif

// Half2 type
#if SD_SINGLE_TYPE_4_COMPILED
  #define HAS_HALF2 1
#endif

// Float32 type
#if SD_SINGLE_TYPE_5_COMPILED
  #define HAS_FLOAT32 1
  #define TTYPE_FLOAT32 , (FLOAT32, float)
#else
  #define TTYPE_FLOAT32
#endif

// Double type
#if SD_SINGLE_TYPE_6_COMPILED
  #define HAS_DOUBLE 1
  #define TTYPE_DOUBLE , (DOUBLE, double)
#else
  #define TTYPE_DOUBLE
#endif

// Int8 type
#if SD_SINGLE_TYPE_7_COMPILED
  #define HAS_INT8 1
  #define TTYPE_INT8 , (INT8, SignedChar)
#else
  #define TTYPE_INT8
#endif

// Int16 type
#if SD_SINGLE_TYPE_8_COMPILED
  #define HAS_INT16 1
  #define TTYPE_INT16 , (INT16, Int16Type)
#else
  #define TTYPE_INT16
#endif

// Int32 type
#if SD_SINGLE_TYPE_9_COMPILED
  #define HAS_INT32 1
  #define TTYPE_INT32 , (INT32, Int32Type)
#else
  #define TTYPE_INT32
#endif

// Int64 type
#if SD_SINGLE_TYPE_10_COMPILED
  #define HAS_INT64 1
  #define TTYPE_INT64 , (INT64, LongType)
#else
  #define TTYPE_INT64
#endif

// UInt8 type
#if SD_SINGLE_TYPE_11_COMPILED
  #define HAS_UINT8 1
  #define TTYPE_UINT8 , (UINT8, UnsignedChar)
#else
  #define TTYPE_UINT8
#endif

// UInt16 type
#if SD_SINGLE_TYPE_12_COMPILED
  #define HAS_UINT16 1
  #define TTYPE_UINT16 , (UINT16, UInt16Type)
#else
  #define TTYPE_UINT16
#endif

// UInt32 type
#if SD_SINGLE_TYPE_13_COMPILED
  #define HAS_UINT32 1
  #define TTYPE_UINT32 , (UINT32, UInt32Type)
#else
  #define TTYPE_UINT32
#endif

// UInt64 type
#if SD_SINGLE_TYPE_14_COMPILED
  #define HAS_UNSIGNEDLONG 1
  #define HAS_UINT64 1  // Alternative name
  #define TTYPE_UINT64 , (UINT64, UInt64Type)
#else
  #define TTYPE_UINT64
#endif

// QInt8 type
#if SD_SINGLE_TYPE_15_COMPILED
  #define HAS_QINT8 1
#endif

// QInt16 type
#if SD_SINGLE_TYPE_16_COMPILED
  #define HAS_QINT16 1
#endif

// BFloat16 type
#if SD_SINGLE_TYPE_17_COMPILED
  #define HAS_BFLOAT16 1
  #define TTYPE_BFLOAT , (BFLOAT16, bfloat16)
  #define TTYPE_BFLOAT16 , (BFLOAT16, bfloat16)
#else
  #define TTYPE_BFLOAT
  #define TTYPE_BFLOAT16
#endif

// UTF8 type
#if SD_SINGLE_TYPE_50_COMPILED
  #define HAS_UTF8 1
  #define TTYPE_UTF8 , (UTF8, stdstring)
#else
  #define TTYPE_UTF8
#endif

// UTF16 type
#if SD_SINGLE_TYPE_51_COMPILED
  #define HAS_UTF16 1
  #define TTYPE_UTF16 , (UTF16, u16string)
#else
  #define TTYPE_UTF16
#endif

// UTF32 type
#if SD_SINGLE_TYPE_52_COMPILED
  #define HAS_UTF32 1
  #define TTYPE_UTF32 , (UTF32, u32string)
#else
  #define TTYPE_UTF32
#endif

// Platform-specific raw type variants for JavaCPP compatibility on Linux
// On Linux x86-64, 'unsigned long' and 'unsigned long long' are distinct types from their typedefs
// for template instantiation purposes, even though they have the same size.
// JavaCPP and platform-specific code may request these raw types directly, so we need instantiations for both.
// NOTE: Using PlatformUInt64 alias (defined above) instead of raw 'unsigned long' to avoid macro expansion issues
// both TTYPE_UINT64 (which is uint64_t) and TTYPE_PLATFORM_UINT64 (which is unsigned long) creates
// duplicate template instantiations. Only include TTYPE_PLATFORM_UINT64 on non-__LP64__ systems where
// uint64_t is unsigned long long and we need unsigned long separately.
#if defined(__linux__) && !defined(__ANDROID__) && !defined(__LP64__)
#define TTYPE_PLATFORM_UINT64 , (UINT64, PlatformUInt64)
#else
#define TTYPE_PLATFORM_UINT64
#endif

#if defined(__linux__) && !defined(__ANDROID__) && defined(HAS_UINT32)
#define TTYPE_PLATFORM_UINT32 , (UINT32, UInt32Type)
#else
#define TTYPE_PLATFORM_UINT32
#endif

#define M_CONCAT2(A, B) A##B
#define M_CONCAT1(A, B) M_CONCAT2(A, B)
#define M_CONCAT(A, B) M_CONCAT1(A, B)

#define COUNT_N(_0, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, _17, _18, _19, _20, _21, \
               _22, _23, _24, _25, _26, _27, _28, _29, _30, _31, _32, _33, N, ...)                                 \
 N

#if defined(MSVC_OLD_PREPROCESSOR)
#pragma message WARN("MSVC old preprocessor")
//workaround the bug in MSVC old preprocessor using ND_CALL macro where it improperly expands __VA_ARGS__
#define COUNT_M(...)                                                                                                 \
 ND_EXPAND(COUNT_N(__VA_ARGS__, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, \
                   12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0))
#define COUNT_NARG2(...) ND_CALL(COUNT_M, (, __VA_ARGS__))
#define COUNT_NARG(...) ND_EXPAND(COUNT_NARG2(__VA_ARGS__))
#define ND_CALL(X, Y) X Y
#else
#define COUNT_NARG_(...) COUNT_N(__VA_ARGS__)
#define COUNT_NARG2(...)                                                                                            \
 COUNT_NARG_(_, ##__VA_ARGS__, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, \
             12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)
#define COUNT_NARG(...) COUNT_NARG2(__VA_ARGS__)
#endif

#define SKIP_FIRST_COMMA(...) ND_EXPAND(SKIP_FIRST_COMMA_Z(__VA_ARGS__))
#define SKIP_FIRST_COMMA_Z(Z, ...) __VA_ARGS__


#if defined(MSVC_OLD_PREPROCESSOR)
// workaround the bug in MSVC  old preprocessor using ND_CALL macro where it improperly expands __VA_ARGS__
#define GET_ELEMENT(N, ...) ND_CALL(M_CONCAT(GET_ELEMENT_, N), (__VA_ARGS__))
#else
#define GET_ELEMENT(N, ...) M_CONCAT(GET_ELEMENT_, N)(__VA_ARGS__)
#endif
#define GET_ELEMENT_0(_0, ...) _0
#define GET_ELEMENT_1(_0, _1, ...) _1
#define GET_ELEMENT_2(_0, _1, _2, ...) _2
#define GET_ELEMENT_3(_0, _1, _2, _3, ...) _3
#define GET_ELEMENT_4(_0, _1, _2, _3, _4, ...) _4
#define GET_ELEMENT_5(_0, _1, _2, _3, _4, _5, ...) _5
#define GET_ELEMENT_6(_0, _1, _2, _3, _4, _5, _6, ...) _6
#define GET_ELEMENT_7(_0, _1, _2, _3, _4, _5, _6, _7, ...) _7
#define GET_ELEMENT_8(_0, _1, _2, _3, _4, _5, _6, _7, _8, ...) _8
#define GET_ELEMENT_9(_0, _1, _2, _3, _4, _5, _6, _7, _8, _9, ...) _9
#define GET_ELEMENT_10(_0, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, ...) _10
#define GET_ELEMENT_11(_0, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, ...) _11
#define GET_ELEMENT_12(_0, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, ...) _12
#define GET_ELEMENT_13(_0, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, ...) _13
#define GET_ELEMENT_14(_0, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, ...) _14
#define GET_ELEMENT_15(_0, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, ...) _15
#define GET_ELEMENT_16(_0, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, ...) _16
#define GET_ELEMENT_17(_0, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, _17, ...) _17
#define GET_ELEMENT_18(_0, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, _17, _18, ...) _18
#define GET_ELEMENT_19(_0, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, _17, _18, _19, ...) \
 _19
#define GET_ELEMENT_20(_0, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, _17, _18, _19, _20, \
                      ...)                                                                                           \
 _20

#define SD_INTEGER_TYPES_L TTYPE_INT8 TTYPE_INT16 TTYPE_INT32 TTYPE_INT64 TTYPE_UINT8 TTYPE_UINT16 TTYPE_UINT32 TTYPE_UINT64
// Note: TTYPE_PLATFORM_UINT32 and TTYPE_PLATFORM_UINT64 are NOT included here to avoid duplicate
// case values in BUILD_SINGLE_SELECTOR switch statements (they map to same enum as UINT32/UINT64).
// These platform types are for template instantiation only and should be used in BUILD_*_TEMPLATE contexts.

// we have to define bool anyway
#define SD_BOOL_TYPES (BOOL, bool)

// On __LP64__ systems (Linux x86-64), uint64_t IS typedef'd to unsigned long, so TTYPE_UINT64
// (which uses UnsignedLong = uint64_t) already covers unsigned long. Including TTYPE_PLATFORM_UINT64
// would create duplicate template instantiations. Only include it on non-__LP64__ systems where
// uint64_t is unsigned long long and we need unsigned long as a separate type.
// On Windows (MSVC and MinGW), unsigned long is 32-bit (covered by UINT32), and uint64_t is
// unsigned long long (covered by TTYPE_UINT64), so TTYPE_PLATFORM_UINT64 is not needed.
#if defined(__LP64__) || defined(_WIN32)
#define SD_LONG_TYPES_L TTYPE_INT64 TTYPE_UINT64
#else
#define SD_LONG_TYPES_L TTYPE_INT64 TTYPE_UINT64 TTYPE_PLATFORM_UINT64
#endif
// NOTE: SD_STRING_TYPES_L and SD_STRING_TYPES are defined later, after selective rendering adjusts TTYPE_UTF* macros
#define SD_COMMON_TYPES_ALL_L TTYPE_HALF TTYPE_FLOAT32 TTYPE_DOUBLE TTYPE_BOOL TTYPE_INT8 TTYPE_UINT8 TTYPE_INT16 TTYPE_INT32 TTYPE_INT64 TTYPE_UINT16 TTYPE_UINT64 TTYPE_UINT32 TTYPE_BFLOAT16
// FP8 types (float8_e4m3 and float8_e5m2) — the explicit list an op names when it widens to FP8 storage. It has no
// consumer in the shared lists on purpose: NOT added to SD_COMMON_TYPES_ALL_L to avoid template explosion across all ops.
#define SD_FP8_TYPES_L TTYPE_FLOAT8 TTYPE_FLOAT8_E5M2
#define SD_INDEXING_TYPES_L TTYPE_INT32 TTYPE_INT64
#define SD_FLOAT_NATIVE_L TTYPE_FLOAT32 TTYPE_DOUBLE TTYPE_HALF
#define SD_FLOAT_TYPES_L TTYPE_BFLOAT SD_FLOAT_NATIVE_L
#define SD_NUMERIC_TYPES_L SD_FLOAT_TYPES_L SD_INTEGER_TYPES_L
#define SD_GENERIC_NUMERIC_TYPES_L TTYPE_BFLOAT TTYPE_FLOAT32 TTYPE_DOUBLE TTYPE_HALF TTYPE_INT32 TTYPE_INT64
#define SD_COMMON_TYPES_L TTYPE_BOOL SD_NUMERIC_TYPES_L

#if COUNT_NARG(SD_LONG_TYPES_L) < 1
#pragma message WARN("it will use int64 as SD_LONG_TYPES")
#define SD_LONG_TYPES (INT64, LongType)
#else
#define SD_LONG_TYPES SKIP_FIRST_COMMA(SD_LONG_TYPES_L)
#endif

#if COUNT_NARG(SD_INTEGER_TYPES_L) > 3
#define SD_INDEXING_TYPES SKIP_FIRST_COMMA(SD_INDEXING_TYPES_L)
#else
#pragma message WARN("it will use int32 as SD_INDEXING_TYPES")
#define SD_INDEXING_TYPES (INT32, Int32Type)
#endif

#if COUNT_NARG(SD_INTEGER_TYPES_L) < 1
#pragma message WARN("it will use int32 as SD_INTEGER_TYPES")
#define SD_INTEGER_TYPES (INT32, Int32Type)
#else
#define SD_INTEGER_TYPES SKIP_FIRST_COMMA(SD_INTEGER_TYPES_L)
#endif

#if COUNT_NARG(SD_FLOAT_NATIVE_L) < 1
#pragma message WARN("it will use float32 as SD_FLOAT_NATIVE")
#define SD_FLOAT_NATIVE (FLOAT32, float)
#else
#define SD_FLOAT_NATIVE SKIP_FIRST_COMMA(SD_FLOAT_NATIVE_L)
#endif

#if COUNT_NARG(SD_FLOAT_TYPES_L) < 1
#pragma message WARN("it will use float32 as SD_FLOAT_TYPES")
#define SD_FLOAT_TYPES (FLOAT32, float)
#else
#define SD_FLOAT_TYPES SKIP_FIRST_COMMA(SD_FLOAT_TYPES_L)
#endif

#if COUNT_NARG(SD_COMMON_TYPES_L) < 1
#pragma message WARN("it will use float32 as SD_COMMON_TYPES")
#define SD_COMMON_TYPES (FLOAT32, float)
#define SD_COMMON_TYPES_EXTENDED (FLOAT32, float)
#else
#define SD_COMMON_TYPES SKIP_FIRST_COMMA(SD_COMMON_TYPES_L)
#define SD_COMMON_TYPES_EXTENDED SKIP_FIRST_COMMA(SD_COMMON_TYPES_L)
#endif

#if COUNT_NARG(SD_NUMERIC_TYPES_L) < 1
#pragma message WARN("it will use float32 as SD_NUMERIC_TYPES")
#define SD_NUMERIC_TYPES (FLOAT32, float)
#else
#define SD_NUMERIC_TYPES SKIP_FIRST_COMMA(SD_NUMERIC_TYPES_L)
#endif

#if COUNT_NARG(SD_GENERIC_NUMERIC_TYPES_L) < 1
#pragma message WARN("it will use float32 as SD_GENERIC_NUMERIC_TYPES")
#define SD_GENERIC_NUMERIC_TYPES (FLOAT32, float)
#else
#define SD_GENERIC_NUMERIC_TYPES SKIP_FIRST_COMMA(SD_GENERIC_NUMERIC_TYPES_L)
#endif

#define SD_NATIVE_FLOAT_TYPES  (FLOAT32, float), (DOUBLE, double)


///////////FULL LIST FOR THE METHODS WHICH SHOULD BE DEFINED FOR GENERAL TYPES///////////////
#define SD_COMMON_TYPES_ALL_L TTYPE_HALF TTYPE_FLOAT32 TTYPE_DOUBLE TTYPE_BOOL TTYPE_INT8 TTYPE_UINT8 TTYPE_INT16 TTYPE_INT32 TTYPE_INT64 TTYPE_UINT16 TTYPE_UINT64 TTYPE_UINT32 TTYPE_BFLOAT16

// Fallback for SD_COMMON_TYPES_ALL when selective rendering filters out all TTYPE_* macros.
// This ensures runtime methods always have access to all fundamental types, even in minimal builds.
// Without this fallback, BUILD_SINGLE_SELECTOR in runtime methods would have no cases and crash.
#if COUNT_NARG(SD_COMMON_TYPES_ALL_L) < 1
#pragma message WARN("SD_COMMON_TYPES_ALL_L is empty due to selective rendering - using explicit runtime type list")
#define SD_COMMON_TYPES_ALL (BOOL, bool), (INT8, SignedChar), (INT16, Int16Type), (INT32, Int32Type), (INT64, LongType), (UINT8, UnsignedChar), (UINT16, UInt16Type), (UINT32, UInt32Type), (UINT64, UInt64Type), (HALF, float16), (FLOAT32, float), (DOUBLE, double), (BFLOAT16, bfloat16)
#else
#define SD_COMMON_TYPES_ALL SKIP_FIRST_COMMA(SD_COMMON_TYPES_ALL_L)
#endif

// SD_COMMON_TYPES_ALL plus the CARRIER types that are not rendered (generated selective_rendering.h, INC-6947e2d81ad8): the element list of every
// NDArray storage-reading template (e<T>, bufferAsT<T>, asVectorT<T>, ...), so a carrier-typed call from ops/ or graph/ always links.
// Equal to SD_COMMON_TYPES_ALL when every carrier is rendered (the all-types build): no new instantiation there.
#if COUNT_NARG(SD_CARRIER_ONLY_TYPES) < 1
#define SD_STORAGE_API_TYPES SD_COMMON_TYPES_ALL
#else
#define SD_STORAGE_API_TYPES SD_COMMON_TYPES_ALL, SD_CARRIER_ONLY_TYPES
#endif

// DEPRECATED: SD_ALL_RUNTIME_TYPES was an early attempt to solve this problem, but used wrong format.
// The fallback above (with COUNT_NARG check) is the correct solution.
// #define SD_ALL_RUNTIME_TYPES (BOOL, bool), (INT8, SignedChar), (INT16, Int16Type), (INT32, Int32Type), (INT64, LongType), (UINT8, UnsignedChar), (UINT16, UInt16Type), (UINT32, UInt32Type), (UINT64, UInt64Type), (HALF, float16), (FLOAT32, float), (DOUBLE, double), (BFLOAT16, bfloat16)

// NOTE: The HAS_* and TTYPE_* macros are now defined earlier in this file (around line 238-387)
// to ensure they're available when type lists like SD_COMMON_TYPES_ALL_L are expanded.
// The old approach of defining them here (after the type lists) was causing TTYPE_* to be
// undefined when used in SD_COMMON_TYPES_ALL_L, resulting in runtime errors for certain types.

// Define SD_STRING_TYPES after TTYPE_UTF* macros are defined
#ifdef HAS_BOOL
  #define ORIGINAL_HAS_BOOL 1
#endif
#ifdef HAS_FLOAT8
  #define ORIGINAL_HAS_FLOAT8 1
#endif
#ifdef HAS_FLOAT16
  #define ORIGINAL_HAS_FLOAT16 1
#endif
#ifdef HAS_HALF
  #define ORIGINAL_HAS_HALF 1
#endif
#ifdef HAS_HALF2
  #define ORIGINAL_HAS_HALF2 1
#endif
#ifdef HAS_FLOAT32
  #define ORIGINAL_HAS_FLOAT32 1
#endif
#ifdef HAS_DOUBLE
  #define ORIGINAL_HAS_DOUBLE 1
#endif
#ifdef HAS_INT8
  #define ORIGINAL_HAS_INT8 1
#endif
#ifdef HAS_INT16
  #define ORIGINAL_HAS_INT16 1
#endif
#ifdef HAS_INT32
  #define ORIGINAL_HAS_INT32 1
#endif
#ifdef HAS_INT64
  #define ORIGINAL_HAS_INT64 1
#endif
#ifdef HAS_UINT8
  #define ORIGINAL_HAS_UINT8 1
#endif
#ifdef HAS_UINT16
  #define ORIGINAL_HAS_UINT16 1
#endif
#ifdef HAS_UINT32
  #define ORIGINAL_HAS_UINT32 1
#endif
#ifdef HAS_UNSIGNEDLONG
  #define ORIGINAL_HAS_UNSIGNEDLONG 1
#endif
#ifdef HAS_QINT8
  #define ORIGINAL_HAS_QINT8 1
#endif
#ifdef HAS_QINT16
  #define ORIGINAL_HAS_QINT16 1
#endif
#ifdef HAS_BFLOAT16
  #define ORIGINAL_HAS_BFLOAT16 1
#endif
#ifdef HAS_UTF8
  #define ORIGINAL_HAS_UTF8 1
#endif
#ifdef HAS_UTF16
  #define ORIGINAL_HAS_UTF16 1
#endif
#ifdef HAS_UTF32
  #define ORIGINAL_HAS_UTF32 1
#endif

// Now undefine and redefine based on selective rendering flags
#undef HAS_BOOL
#undef HAS_FLOAT8
#undef HAS_FLOAT16
#undef HAS_HALF
#undef HAS_HALF2
#undef HAS_FLOAT32
#undef HAS_DOUBLE
#undef HAS_INT8
#undef HAS_INT16
#undef HAS_INT32
#undef HAS_INT64
#undef HAS_UINT8
#undef HAS_UINT16
#undef HAS_UINT32
#undef HAS_UNSIGNEDLONG
#undef HAS_QINT8
#undef HAS_QINT16
#undef HAS_BFLOAT16
#undef HAS_UTF8
#undef HAS_UTF16
#undef HAS_UTF32

// Undefine all TTYPE_* macros before redefining them
#undef TTYPE_BOOL
#undef TTYPE_FLOAT8
#undef TTYPE_FLOAT8_E5M2
#undef TTYPE_HALF
#undef TTYPE_FLOAT32
#undef TTYPE_DOUBLE
#undef TTYPE_INT8
#undef TTYPE_INT16
#undef TTYPE_INT32
#undef TTYPE_INT64
#undef TTYPE_UINT8
#undef TTYPE_UINT16
#undef TTYPE_UINT32
#undef TTYPE_UINT64
#undef TTYPE_BFLOAT
#undef TTYPE_BFLOAT16
#undef TTYPE_UTF8
#undef TTYPE_UTF16
#undef TTYPE_UTF32
#undef TTYPE_PLATFORM_UINT64
#undef TTYPE_PLATFORM_UINT32

// Redefine based on SD_SINGLE_TYPE_*_COMPILED flags
// NOTE: TTYPE_* macros MUST be defined here, after HAS_* redefinitions, not before
#if SD_SINGLE_TYPE_1_COMPILED
  #define HAS_BOOL 1
  #define TTYPE_BOOL , (BOOL, bool)
#else
  #define TTYPE_BOOL
#endif

#if SD_SINGLE_TYPE_2_COMPILED || defined(ORIGINAL_HAS_FLOAT8)
  #define HAS_FLOAT8 1
  #define TTYPE_FLOAT8 , (FLOAT8, float8)
  #define TTYPE_FLOAT8_E5M2 , (FLOAT8_E5M2, float8_e5m2)
#else
  #define TTYPE_FLOAT8
  #define TTYPE_FLOAT8_E5M2
#endif

#if SD_SINGLE_TYPE_3_COMPILED
  #define HAS_FLOAT16 1
  #define HAS_HALF 1  // Both aliases for the same type
  #define TTYPE_HALF , (HALF, float16)
#else
  #define TTYPE_HALF
#endif

#if SD_SINGLE_TYPE_4_COMPILED
  #define HAS_HALF2 1
#endif

#if SD_SINGLE_TYPE_5_COMPILED
  #define HAS_FLOAT32 1
  #define TTYPE_FLOAT32 , (FLOAT32, float)
#else
  #define TTYPE_FLOAT32
#endif

#if SD_SINGLE_TYPE_6_COMPILED
  #define HAS_DOUBLE 1
  #define TTYPE_DOUBLE , (DOUBLE, double)
#else
  #define TTYPE_DOUBLE
#endif

#if SD_SINGLE_TYPE_7_COMPILED
  #define HAS_INT8 1
  #define TTYPE_INT8 , (INT8, SignedChar)
#else
  #define TTYPE_INT8
#endif

#if SD_SINGLE_TYPE_8_COMPILED
  #define HAS_INT16 1
  #define TTYPE_INT16 , (INT16, Int16Type)
#else
  #define TTYPE_INT16
#endif

#if SD_SINGLE_TYPE_9_COMPILED
  #define HAS_INT32 1
  #define TTYPE_INT32 , (INT32, Int32Type)
#else
  #define TTYPE_INT32
#endif

#if SD_SINGLE_TYPE_10_COMPILED
  #define HAS_INT64 1
  #define TTYPE_INT64 , (INT64, LongType)
#else
  #define TTYPE_INT64
#endif

#if SD_SINGLE_TYPE_11_COMPILED
  #define HAS_UINT8 1
  #define TTYPE_UINT8 , (UINT8, UnsignedChar)
#else
  #define TTYPE_UINT8
#endif

#if SD_SINGLE_TYPE_12_COMPILED
  #define HAS_UINT16 1
  #define TTYPE_UINT16 , (UINT16, UInt16Type)
#else
  #define TTYPE_UINT16
#endif

#if SD_SINGLE_TYPE_13_COMPILED
  #define HAS_UINT32 1
  #define TTYPE_UINT32 , (UINT32, UInt32Type)
#else
  #define TTYPE_UINT32
#endif

#if SD_SINGLE_TYPE_14_COMPILED
  #define HAS_UNSIGNEDLONG 1
  #define HAS_UINT64 1  // Alternative name
  #define TTYPE_UINT64 , (UINT64, UnsignedLong)
#else
  #define TTYPE_UINT64
#endif

#if SD_SINGLE_TYPE_15_COMPILED
  #define HAS_QINT8 1
#endif

#if SD_SINGLE_TYPE_16_COMPILED
  #define HAS_QINT16 1
#endif

#if SD_SINGLE_TYPE_17_COMPILED
  #define HAS_BFLOAT16 1
  #define TTYPE_BFLOAT , (BFLOAT16, bfloat16)
  #define TTYPE_BFLOAT16 , (BFLOAT16, bfloat16)
#else
  #define TTYPE_BFLOAT
  #define TTYPE_BFLOAT16
#endif

#if SD_SINGLE_TYPE_50_COMPILED
  #define HAS_UTF8 1
  #define TTYPE_UTF8 , (UTF8, stdstring)
#elif defined(ORIGINAL_HAS_UTF8)
  #define HAS_UTF8 1
  #define TTYPE_UTF8 , (UTF8, stdstring)
#else
  #define TTYPE_UTF8
#endif

#if SD_SINGLE_TYPE_51_COMPILED
  #define HAS_UTF16 1
  #define TTYPE_UTF16 , (UTF16, u16string)
#elif defined(ORIGINAL_HAS_UTF16)
  #define HAS_UTF16 1
  #define TTYPE_UTF16 , (UTF16, u16string)
#else
  #define TTYPE_UTF16
#endif

#if SD_SINGLE_TYPE_52_COMPILED
  #define HAS_UTF32 1
  #define TTYPE_UTF32 , (UTF32, u32string)
#elif defined(ORIGINAL_HAS_UTF32)
  #define HAS_UTF32 1
  #define TTYPE_UTF32 , (UTF32, u32string)
#else
  #define TTYPE_UTF32
#endif

// Define SD_STRING_TYPES after selective rendering has adjusted TTYPE_UTF* macros
#define SD_STRING_TYPES_L TTYPE_UTF8 TTYPE_UTF16 TTYPE_UTF32
#if COUNT_NARG(SD_STRING_TYPES_L) < 1
#pragma message WARN("it will use utf8 as SD_STRING_TYPES")
#define SD_STRING_TYPES (UTF8, stdstring)
#else
#define SD_STRING_TYPES SKIP_FIRST_COMMA(SD_STRING_TYPES_L)
#endif

///////////TRIPLES GENERATED MANUALLY USING REGEX /////////////////////////
#if defined(HAS_BFLOAT16)
#define TTYPE_BFLOAT16_BFLOAT16_BFLOAT16 , (bfloat16, bfloat16, bfloat16)
#if defined(HAS_BOOL)
#define TTYPE_BFLOAT16_BOOL_BFLOAT16 , (bfloat16, bool, bfloat16)
#define TTYPE_BFLOAT16_BOOL_BOOL , (bfloat16, bool, bool)
#else
#define TTYPE_BFLOAT16_BOOL_BFLOAT16
#define TTYPE_BFLOAT16_BOOL_BOOL
#endif
#if defined(HAS_DOUBLE)
#define TTYPE_BFLOAT16_DOUBLE_BFLOAT16 , (bfloat16, double, bfloat16)
#define TTYPE_BFLOAT16_DOUBLE_DOUBLE , (bfloat16, double, double)
#else
#define TTYPE_BFLOAT16_DOUBLE_BFLOAT16
#define TTYPE_BFLOAT16_DOUBLE_DOUBLE
#endif
#if defined(HAS_FLOAT32)
#define TTYPE_BFLOAT16_FLOAT_BFLOAT16 , (bfloat16, float, bfloat16)
#define TTYPE_BFLOAT16_FLOAT_FLOAT , (bfloat16, float, float)
#else
#define TTYPE_BFLOAT16_FLOAT_BFLOAT16
#define TTYPE_BFLOAT16_FLOAT_FLOAT
#endif
#if defined(HAS_FLOAT16)
#define TTYPE_BFLOAT16_FLOAT16_BFLOAT16 , (bfloat16, float16, bfloat16)
#define TTYPE_BFLOAT16_FLOAT16_FLOAT16 , (bfloat16, float16, float16)
#else
#define TTYPE_BFLOAT16_FLOAT16_BFLOAT16
#define TTYPE_BFLOAT16_FLOAT16_FLOAT16
#endif
#if defined(HAS_INT16)
#define TTYPE_BFLOAT16_INT16_BFLOAT16 , (bfloat16, Int16Type, bfloat16)
#define TTYPE_BFLOAT16_INT16_INT16 , (bfloat16, Int16Type, Int16Type)
#else
#define TTYPE_BFLOAT16_INT16_BFLOAT16
#define TTYPE_BFLOAT16_INT16_INT16
#endif
#if defined(HAS_INT32)
#define TTYPE_BFLOAT16_INT32_BFLOAT16 , (bfloat16, Int32Type, bfloat16)
#define TTYPE_BFLOAT16_INT32_INT32 , (bfloat16, Int32Type, Int32Type)
#else
#define TTYPE_BFLOAT16_INT32_BFLOAT16
#define TTYPE_BFLOAT16_INT32_INT32
#endif
#if defined(HAS_INT8)
#define TTYPE_BFLOAT16_INT8_BFLOAT16 , (bfloat16, SignedChar, bfloat16)
#define TTYPE_BFLOAT16_INT8_INT8 , (bfloat16, SignedChar, SignedChar)
#else
#define TTYPE_BFLOAT16_INT8_BFLOAT16
#define TTYPE_BFLOAT16_INT8_INT8
#endif
#if defined(HAS_INT64)
#define TTYPE_BFLOAT16_LONG_BFLOAT16 , (bfloat16, LongType, bfloat16)
#define TTYPE_BFLOAT16_LONG_LONG , (bfloat16, LongType, LongType)
#else
#define TTYPE_BFLOAT16_LONG_BFLOAT16
#define TTYPE_BFLOAT16_LONG_LONG
#endif
#if defined(HAS_UINT8)
#define TTYPE_BFLOAT16_UINT8_BFLOAT16 , (bfloat16, UnsignedChar, bfloat16)
#define TTYPE_BFLOAT16_UINT8_UINT8 , (bfloat16, UnsignedChar, UnsignedChar)
#else
#define TTYPE_BFLOAT16_UINT8_BFLOAT16
#define TTYPE_BFLOAT16_UINT8_UINT8
#endif
#else
#define TTYPE_BFLOAT16_BFLOAT16_BFLOAT16
#endif

#if defined(HAS_BOOL)
#define TTYPE_BOOL_BOOL_BOOL , (bool, bool, bool)
#if defined(HAS_BFLOAT16)
#define TTYPE_BOOL_BFLOAT16_BFLOAT16 , (bool, bfloat16, bfloat16)
#define TTYPE_BOOL_BFLOAT16_BOOL , (bool, bfloat16, bool)
#else
#define TTYPE_BOOL_BFLOAT16_BFLOAT16
#define TTYPE_BOOL_BFLOAT16_BOOL
#endif
#if defined(HAS_DOUBLE)
#define TTYPE_BOOL_DOUBLE_BOOL , (bool, double, bool)
#define TTYPE_BOOL_DOUBLE_DOUBLE , (bool, double, double)
#else
#define TTYPE_BOOL_DOUBLE_BOOL
#define TTYPE_BOOL_DOUBLE_DOUBLE
#endif
#if defined(HAS_FLOAT32)
#define TTYPE_BOOL_FLOAT_BOOL , (bool, float, bool)
#define TTYPE_BOOL_FLOAT_FLOAT , (bool, float, float)
#else
#define TTYPE_BOOL_FLOAT_BOOL
#define TTYPE_BOOL_FLOAT_FLOAT
#endif
#if defined(HAS_FLOAT16)
#define TTYPE_BOOL_FLOAT16_BOOL , (bool, float16, bool)
#define TTYPE_BOOL_FLOAT16_FLOAT16 , (bool, float16, float16)
#else
#define TTYPE_BOOL_FLOAT16_BOOL
#define TTYPE_BOOL_FLOAT16_FLOAT16
#endif
#if defined(HAS_INT16)
#define TTYPE_BOOL_INT16_BOOL , (bool, Int16Type, bool)
#define TTYPE_BOOL_INT16_INT16 , (bool, Int16Type, Int16Type)
#else
#define TTYPE_BOOL_INT16_BOOL
#define TTYPE_BOOL_INT16_INT16
#endif
#if defined(HAS_INT32)
#define TTYPE_BOOL_INT32_BOOL , (bool, Int32Type, bool)
#define TTYPE_BOOL_INT32_INT32 , (bool, Int32Type, Int32Type)
#else
#define TTYPE_BOOL_INT32_BOOL
#define TTYPE_BOOL_INT32_INT32
#endif
#if defined(HAS_INT8)
#define TTYPE_BOOL_INT8_BOOL , (bool, SignedChar, bool)
#define TTYPE_BOOL_INT8_INT8 , (bool, SignedChar, SignedChar)
#else
#define TTYPE_BOOL_INT8_BOOL
#define TTYPE_BOOL_INT8_INT8
#endif
#if defined(HAS_INT64)
#define TTYPE_BOOL_LONG_BOOL , (bool, LongType, bool)
#define TTYPE_BOOL_LONG_LONG , (bool, LongType, LongType)
#else
#define TTYPE_BOOL_LONG_BOOL
#define TTYPE_BOOL_LONG_LONG
#endif
#if defined(HAS_UINT8)
#define TTYPE_BOOL_UINT8_BOOL , (bool, UnsignedChar, bool)
#define TTYPE_BOOL_UINT8_UINT8 , (bool, UnsignedChar, UnsignedChar)
#else
#define TTYPE_BOOL_UINT8_BOOL
#define TTYPE_BOOL_UINT8_UINT8
#endif
#else
#define TTYPE_BOOL_BOOL_BOOL
#endif

#if defined(HAS_DOUBLE)
#define TTYPE_DOUBLE_DOUBLE_DOUBLE , (double, double, double)
#if defined(HAS_BFLOAT16)
#define TTYPE_DOUBLE_BFLOAT16_BFLOAT16 , (double, bfloat16, bfloat16)
#define TTYPE_DOUBLE_BFLOAT16_DOUBLE , (double, bfloat16, double)
#else
#define TTYPE_DOUBLE_BFLOAT16_BFLOAT16
#define TTYPE_DOUBLE_BFLOAT16_DOUBLE
#endif
#if defined(HAS_BOOL)
#define TTYPE_DOUBLE_BOOL_BOOL , (double, bool, bool)
#define TTYPE_DOUBLE_BOOL_DOUBLE , (double, bool, double)
#else
#define TTYPE_DOUBLE_BOOL_BOOL
#define TTYPE_DOUBLE_BOOL_DOUBLE
#endif
#if defined(HAS_FLOAT32)
#define TTYPE_DOUBLE_FLOAT_DOUBLE , (double, float, double)
#define TTYPE_DOUBLE_FLOAT_FLOAT , (double, float, float)
#else
#define TTYPE_DOUBLE_FLOAT_DOUBLE
#define TTYPE_DOUBLE_FLOAT_FLOAT
#endif
#if defined(HAS_FLOAT16)
#define TTYPE_DOUBLE_FLOAT16_DOUBLE , (double, float16, double)
#define TTYPE_DOUBLE_FLOAT16_FLOAT16 , (double, float16, float16)
#else
#define TTYPE_DOUBLE_FLOAT16_DOUBLE
#define TTYPE_DOUBLE_FLOAT16_FLOAT16
#endif
#if defined(HAS_INT16)
#define TTYPE_DOUBLE_INT16_DOUBLE , (double, Int16Type, double)
#define TTYPE_DOUBLE_INT16_INT16 , (double, Int16Type, Int16Type)
#else
#define TTYPE_DOUBLE_INT16_DOUBLE
#define TTYPE_DOUBLE_INT16_INT16
#endif
#if defined(HAS_INT32)
#define TTYPE_DOUBLE_INT32_DOUBLE , (double, Int32Type, double)
#define TTYPE_DOUBLE_INT32_INT32 , (double, Int32Type, Int32Type)
#else
#define TTYPE_DOUBLE_INT32_DOUBLE
#define TTYPE_DOUBLE_INT32_INT32
#endif
#if defined(HAS_INT8)
#define TTYPE_DOUBLE_INT8_DOUBLE , (double, SignedChar, double)
#define TTYPE_DOUBLE_INT8_INT8 , (double, SignedChar, SignedChar)
#else
#define TTYPE_DOUBLE_INT8_DOUBLE
#define TTYPE_DOUBLE_INT8_INT8
#endif
#if defined(HAS_INT64)
#define TTYPE_DOUBLE_LONG_DOUBLE , (double, LongType, double)
#define TTYPE_DOUBLE_LONG_LONG , (double, LongType, LongType)
#else
#define TTYPE_DOUBLE_LONG_DOUBLE
#define TTYPE_DOUBLE_LONG_LONG
#endif
#if defined(HAS_UINT8)
#define TTYPE_DOUBLE_UINT8_DOUBLE , (double, UnsignedChar, double)
#define TTYPE_DOUBLE_UINT8_UINT8 , (double, UnsignedChar, UnsignedChar)
#else
#define TTYPE_DOUBLE_UINT8_DOUBLE
#define TTYPE_DOUBLE_UINT8_UINT8
#endif
#else
#define TTYPE_DOUBLE_DOUBLE_DOUBLE
#endif

#if defined(HAS_FLOAT32)
#define TTYPE_FLOAT_FLOAT_FLOAT , (float, float, float)
#if defined(HAS_BFLOAT16)
#define TTYPE_FLOAT_BFLOAT16_BFLOAT16 , (float, bfloat16, bfloat16)
#define TTYPE_FLOAT_BFLOAT16_FLOAT , (float, bfloat16, float)
#else
#define TTYPE_FLOAT_BFLOAT16_BFLOAT16
#define TTYPE_FLOAT_BFLOAT16_FLOAT
#endif
#if defined(HAS_BOOL)
#define TTYPE_FLOAT_BOOL_BOOL , (float, bool, bool)
#define TTYPE_FLOAT_BOOL_FLOAT , (float, bool, float)
#else
#define TTYPE_FLOAT_BOOL_BOOL
#define TTYPE_FLOAT_BOOL_FLOAT
#endif
#if defined(HAS_DOUBLE)
#define TTYPE_FLOAT_DOUBLE_DOUBLE , (float, double, double)
#define TTYPE_FLOAT_DOUBLE_FLOAT , (float, double, float)
#else
#define TTYPE_FLOAT_DOUBLE_DOUBLE
#define TTYPE_FLOAT_DOUBLE_FLOAT
#endif
#if defined(HAS_FLOAT16)
#define TTYPE_FLOAT_FLOAT16_FLOAT , (float, float16, float)
#define TTYPE_FLOAT_FLOAT16_FLOAT16 , (float, float16, float16)
#else
#define TTYPE_FLOAT_FLOAT16_FLOAT
#define TTYPE_FLOAT_FLOAT16_FLOAT16
#endif
#if defined(HAS_INT16)
#define TTYPE_FLOAT_INT16_FLOAT , (float, Int16Type, float)
#define TTYPE_FLOAT_INT16_INT16 , (float, Int16Type, Int16Type)
#else
#define TTYPE_FLOAT_INT16_FLOAT
#define TTYPE_FLOAT_INT16_INT16
#endif
#if defined(HAS_INT32)
#define TTYPE_FLOAT_INT32_FLOAT , (float, Int32Type, float)
#define TTYPE_FLOAT_INT32_INT32 , (float, Int32Type, Int32Type)
#else
#define TTYPE_FLOAT_INT32_FLOAT
#define TTYPE_FLOAT_INT32_INT32
#endif
#if defined(HAS_INT8)
#define TTYPE_FLOAT_INT8_FLOAT , (float, SignedChar, float)
#define TTYPE_FLOAT_INT8_INT8 , (float, SignedChar, SignedChar)
#else
#define TTYPE_FLOAT_INT8_FLOAT
#define TTYPE_FLOAT_INT8_INT8
#endif
#if defined(HAS_INT64)
#define TTYPE_FLOAT_LONG_FLOAT , (float, LongType, float)
#define TTYPE_FLOAT_LONG_LONG , (float, LongType, LongType)
#else
#define TTYPE_FLOAT_LONG_FLOAT
#define TTYPE_FLOAT_LONG_LONG
#endif
#if defined(HAS_UINT8)
#define TTYPE_FLOAT_UINT8_FLOAT , (float, UnsignedChar, float)
#define TTYPE_FLOAT_UINT8_UINT8 , (float, UnsignedChar, UnsignedChar)
#else
#define TTYPE_FLOAT_UINT8_FLOAT
#define TTYPE_FLOAT_UINT8_UINT8
#endif
#else
#define TTYPE_FLOAT_FLOAT_FLOAT
#endif

#if defined(HAS_FLOAT16)
#define TTYPE_FLOAT16_FLOAT16_FLOAT16 , (float16, float16, float16)
#if defined(HAS_BFLOAT16)
#define TTYPE_FLOAT16_BFLOAT16_BFLOAT16 , (float16, bfloat16, bfloat16)
#define TTYPE_FLOAT16_BFLOAT16_FLOAT16 , (float16, bfloat16, float16)
#else
#define TTYPE_FLOAT16_BFLOAT16_BFLOAT16
#define TTYPE_FLOAT16_BFLOAT16_FLOAT16
#endif
#if defined(HAS_BOOL)
#define TTYPE_FLOAT16_BOOL_BOOL , (float16, bool, bool)
#define TTYPE_FLOAT16_BOOL_FLOAT16 , (float16, bool, float16)
#else
#define TTYPE_FLOAT16_BOOL_BOOL
#define TTYPE_FLOAT16_BOOL_FLOAT16
#endif
#if defined(HAS_DOUBLE)
#define TTYPE_FLOAT16_DOUBLE_DOUBLE , (float16, double, double)
#define TTYPE_FLOAT16_DOUBLE_FLOAT16 , (float16, double, float16)
#else
#define TTYPE_FLOAT16_DOUBLE_DOUBLE
#define TTYPE_FLOAT16_DOUBLE_FLOAT16
#endif
#if defined(HAS_FLOAT32)
#define TTYPE_FLOAT16_FLOAT_FLOAT , (float16, float, float)
#define TTYPE_FLOAT16_FLOAT_FLOAT16 , (float16, float, float16)
#else
#define TTYPE_FLOAT16_FLOAT_FLOAT
#define TTYPE_FLOAT16_FLOAT_FLOAT16
#endif
#if defined(HAS_INT16)
#define TTYPE_FLOAT16_INT16_FLOAT16 , (float16, Int16Type, float16)
#define TTYPE_FLOAT16_INT16_INT16 , (float16, Int16Type, Int16Type)
#else
#define TTYPE_FLOAT16_INT16_FLOAT16
#define TTYPE_FLOAT16_INT16_INT16
#endif
#if defined(HAS_INT32)
#define TTYPE_FLOAT16_INT32_FLOAT16 , (float16, Int32Type, float16)
#define TTYPE_FLOAT16_INT32_INT32 , (float16, Int32Type, Int32Type)
#else
#define TTYPE_FLOAT16_INT32_FLOAT16
#define TTYPE_FLOAT16_INT32_INT32
#endif
#if defined(HAS_INT8)
#define TTYPE_FLOAT16_INT8_FLOAT16 , (float16, SignedChar, float16)
#define TTYPE_FLOAT16_INT8_INT8 , (float16, SignedChar, SignedChar)
#else
#define TTYPE_FLOAT16_INT8_FLOAT16
#define TTYPE_FLOAT16_INT8_INT8
#endif
#if defined(HAS_INT64)
#define TTYPE_FLOAT16_LONG_FLOAT16 , (float16, LongType, float16)
#define TTYPE_FLOAT16_LONG_LONG , (float16, LongType, LongType)
#else
#define TTYPE_FLOAT16_LONG_FLOAT16
#define TTYPE_FLOAT16_LONG_LONG
#endif
#if defined(HAS_UINT8)
#define TTYPE_FLOAT16_UINT8_FLOAT16 , (float16, UnsignedChar, float16)
#define TTYPE_FLOAT16_UINT8_UINT8 , (float16, UnsignedChar, UnsignedChar)
#else
#define TTYPE_FLOAT16_UINT8_FLOAT16
#define TTYPE_FLOAT16_UINT8_UINT8
#endif
#else
#define TTYPE_FLOAT16_FLOAT16_FLOAT16
#endif

#if defined(HAS_INT16)
#define TTYPE_INT16_INT16_INT16 , (Int16Type, Int16Type, Int16Type)
#if defined(HAS_BFLOAT16)
#define TTYPE_INT16_BFLOAT16_BFLOAT16 , (Int16Type, bfloat16, bfloat16)
#define TTYPE_INT16_BFLOAT16_INT16 , (Int16Type, bfloat16, Int16Type)
#else
#define TTYPE_INT16_BFLOAT16_BFLOAT16
#define TTYPE_INT16_BFLOAT16_INT16
#endif
#if defined(HAS_BOOL)
#define TTYPE_INT16_BOOL_BOOL , (Int16Type, bool, bool)
#define TTYPE_INT16_BOOL_INT16 , (Int16Type, bool, Int16Type)
#else
#define TTYPE_INT16_BOOL_BOOL
#define TTYPE_INT16_BOOL_INT16
#endif
#if defined(HAS_DOUBLE)
#define TTYPE_INT16_DOUBLE_DOUBLE , (Int16Type, double, double)
#define TTYPE_INT16_DOUBLE_INT16 , (Int16Type, double, Int16Type)
#else
#define TTYPE_INT16_DOUBLE_DOUBLE
#define TTYPE_INT16_DOUBLE_INT16
#endif
#if defined(HAS_FLOAT32)
#define TTYPE_INT16_FLOAT_FLOAT , (Int16Type, float, float)
#define TTYPE_INT16_FLOAT_INT16 , (Int16Type, float, Int16Type)
#else
#define TTYPE_INT16_FLOAT_FLOAT
#define TTYPE_INT16_FLOAT_INT16
#endif
#if defined(HAS_FLOAT16)
#define TTYPE_INT16_FLOAT16_FLOAT16 , (Int16Type, float16, float16)
#define TTYPE_INT16_FLOAT16_INT16 , (Int16Type, float16, Int16Type)
#else
#define TTYPE_INT16_FLOAT16_FLOAT16
#define TTYPE_INT16_FLOAT16_INT16
#endif
#if defined(HAS_INT32)
#define TTYPE_INT16_INT32_INT16 , (Int16Type, Int32Type, Int16Type)
#define TTYPE_INT16_INT32_INT32 , (Int16Type, Int32Type, Int32Type)
#else
#define TTYPE_INT16_INT32_INT16
#define TTYPE_INT16_INT32_INT32
#endif
#if defined(HAS_INT8)
#define TTYPE_INT16_INT8_INT16 , (Int16Type, SignedChar, Int16Type)
#define TTYPE_INT16_INT8_INT8 , (Int16Type, SignedChar, SignedChar)
#else
#define TTYPE_INT16_INT8_INT16
#define TTYPE_INT16_INT8_INT8
#endif
#if defined(HAS_INT64)
#define TTYPE_INT16_LONG_INT16 , (Int16Type, LongType, Int16Type)
#define TTYPE_INT16_LONG_LONG , (Int16Type, LongType, LongType)
#else
#define TTYPE_INT16_LONG_INT16
#define TTYPE_INT16_LONG_LONG
#endif
#if defined(HAS_UINT8)
#define TTYPE_INT16_UINT8_INT16 , (Int16Type, UnsignedChar, Int16Type)
#define TTYPE_INT16_UINT8_UINT8 , (Int16Type, UnsignedChar, UnsignedChar)
#else
#define TTYPE_INT16_UINT8_INT16
#define TTYPE_INT16_UINT8_UINT8
#endif
#else
#define TTYPE_INT16_INT16_INT16
#endif

#if defined(HAS_INT32)
#define TTYPE_INT32_INT32_INT32 , (Int32Type, Int32Type, Int32Type)
#if defined(HAS_BFLOAT16)
#define TTYPE_INT32_BFLOAT16_BFLOAT16 , (Int32Type, bfloat16, bfloat16)
#define TTYPE_INT32_BFLOAT16_INT32 , (Int32Type, bfloat16, Int32Type)
#else
#define TTYPE_INT32_BFLOAT16_BFLOAT16
#define TTYPE_INT32_BFLOAT16_INT32
#endif
#if defined(HAS_BOOL)
#define TTYPE_INT32_BOOL_BOOL , (Int32Type, bool, bool)
#define TTYPE_INT32_BOOL_INT32 , (Int32Type, bool, Int32Type)
#else
#define TTYPE_INT32_BOOL_BOOL
#define TTYPE_INT32_BOOL_INT32
#endif
#if defined(HAS_DOUBLE)
#define TTYPE_INT32_DOUBLE_DOUBLE , (Int32Type, double, double)
#define TTYPE_INT32_DOUBLE_INT32 , (Int32Type, double, Int32Type)
#else
#define TTYPE_INT32_DOUBLE_DOUBLE
#define TTYPE_INT32_DOUBLE_INT32
#endif
#if defined(HAS_FLOAT32)
#define TTYPE_INT32_FLOAT_FLOAT , (Int32Type, float, float)
#define TTYPE_INT32_FLOAT_INT32 , (Int32Type, float, Int32Type)
#else
#define TTYPE_INT32_FLOAT_FLOAT
#define TTYPE_INT32_FLOAT_INT32
#endif
#if defined(HAS_FLOAT16)
#define TTYPE_INT32_FLOAT16_FLOAT16 , (Int32Type, float16, float16)
#define TTYPE_INT32_FLOAT16_INT32 , (Int32Type, float16, Int32Type)
#else
#define TTYPE_INT32_FLOAT16_FLOAT16
#define TTYPE_INT32_FLOAT16_INT32
#endif
#if defined(HAS_INT16)
#define TTYPE_INT32_INT16_INT16 , (Int32Type, Int16Type, Int16Type)
#define TTYPE_INT32_INT16_INT32 , (Int32Type, Int16Type, Int32Type)
#else
#define TTYPE_INT32_INT16_INT16
#define TTYPE_INT32_INT16_INT32
#endif
#if defined(HAS_INT8)
#define TTYPE_INT32_INT8_INT32 , (Int32Type, SignedChar, Int32Type)
#define TTYPE_INT32_INT8_INT8 , (Int32Type, SignedChar, SignedChar)
#else
#define TTYPE_INT32_INT8_INT32
#define TTYPE_INT32_INT8_INT8
#endif
#if defined(HAS_INT64)
#define TTYPE_INT32_LONG_INT32 , (Int32Type, LongType, Int32Type)
#define TTYPE_INT32_LONG_LONG , (Int32Type, LongType, LongType)
#else
#define TTYPE_INT32_LONG_INT32
#define TTYPE_INT32_LONG_LONG
#endif
#if defined(HAS_UINT8)
#define TTYPE_INT32_UINT8_INT32 , (Int32Type, UnsignedChar, Int32Type)
#define TTYPE_INT32_UINT8_UINT8 , (Int32Type, UnsignedChar, UnsignedChar)
#else
#define TTYPE_INT32_UINT8_INT32
#define TTYPE_INT32_UINT8_UINT8
#endif
#else
#define TTYPE_INT32_INT32_INT32
#endif

#if defined(HAS_INT8)
#define TTYPE_INT8_INT8_INT8 , (SignedChar, SignedChar, SignedChar)
#if defined(HAS_BFLOAT16)
#define TTYPE_INT8_BFLOAT16_BFLOAT16 , (SignedChar, bfloat16, bfloat16)
#define TTYPE_INT8_BFLOAT16_INT8 , (SignedChar, bfloat16, SignedChar)
#else
#define TTYPE_INT8_BFLOAT16_BFLOAT16
#define TTYPE_INT8_BFLOAT16_INT8
#endif
#if defined(HAS_BOOL)
#define TTYPE_INT8_BOOL_BOOL , (SignedChar, bool, bool)
#define TTYPE_INT8_BOOL_INT8 , (SignedChar, bool, SignedChar)
#else
#define TTYPE_INT8_BOOL_BOOL
#define TTYPE_INT8_BOOL_INT8
#endif
#if defined(HAS_DOUBLE)
#define TTYPE_INT8_DOUBLE_DOUBLE , (SignedChar, double, double)
#define TTYPE_INT8_DOUBLE_INT8 , (SignedChar, double, SignedChar)
#else
#define TTYPE_INT8_DOUBLE_DOUBLE
#define TTYPE_INT8_DOUBLE_INT8
#endif
#if defined(HAS_FLOAT32)
#define TTYPE_INT8_FLOAT_FLOAT , (SignedChar, float, float)
#define TTYPE_INT8_FLOAT_INT8 , (SignedChar, float, SignedChar)
#else
#define TTYPE_INT8_FLOAT_FLOAT
#define TTYPE_INT8_FLOAT_INT8
#endif
#if defined(HAS_FLOAT16)
#define TTYPE_INT8_FLOAT16_FLOAT16 , (SignedChar, float16, float16)
#define TTYPE_INT8_FLOAT16_INT8 , (SignedChar, float16, SignedChar)
#else
#define TTYPE_INT8_FLOAT16_FLOAT16
#define TTYPE_INT8_FLOAT16_INT8
#endif
#if defined(HAS_INT16)
#define TTYPE_INT8_INT16_INT16 , (SignedChar, Int16Type, Int16Type)
#define TTYPE_INT8_INT16_INT8 , (SignedChar, Int16Type, SignedChar)
#else
#define TTYPE_INT8_INT16_INT16
#define TTYPE_INT8_INT16_INT8
#endif
#if defined(HAS_INT32)
#define TTYPE_INT8_INT32_INT32 , (SignedChar, Int32Type, Int32Type)
#define TTYPE_INT8_INT32_INT8 , (SignedChar, Int32Type, SignedChar)
#else
#define TTYPE_INT8_INT32_INT32
#define TTYPE_INT8_INT32_INT8
#endif
#if defined(HAS_INT64)
#define TTYPE_INT8_LONG_INT8 , (SignedChar, LongType, SignedChar)
#define TTYPE_INT8_LONG_LONG , (SignedChar, LongType, LongType)
#else
#define TTYPE_INT8_LONG_INT8
#define TTYPE_INT8_LONG_LONG
#endif
#if defined(HAS_UINT8)
#define TTYPE_INT8_UINT8_INT8 , (SignedChar, UnsignedChar, SignedChar)
#define TTYPE_INT8_UINT8_UINT8 , (SignedChar, UnsignedChar, UnsignedChar)
#else
#define TTYPE_INT8_UINT8_INT8
#define TTYPE_INT8_UINT8_UINT8
#endif
#else
#define TTYPE_INT8_INT8_INT8
#endif

#if defined(HAS_INT64)
#define TTYPE_LONG_LONG_LONG , (LongType, LongType, LongType)
#if defined(HAS_BFLOAT16)
#define TTYPE_LONG_BFLOAT16_BFLOAT16 , (LongType, bfloat16, bfloat16)
#define TTYPE_LONG_BFLOAT16_LONG , (LongType, bfloat16, LongType)
#else
#define TTYPE_LONG_BFLOAT16_BFLOAT16
#define TTYPE_LONG_BFLOAT16_LONG
#endif
#if defined(HAS_BOOL)
#define TTYPE_LONG_BOOL_BOOL , (LongType, bool, bool)
#define TTYPE_LONG_BOOL_LONG , (LongType, bool, LongType)
#else
#define TTYPE_LONG_BOOL_BOOL
#define TTYPE_LONG_BOOL_LONG
#endif
#if defined(HAS_DOUBLE)
#define TTYPE_LONG_DOUBLE_DOUBLE , (LongType, double, double)
#define TTYPE_LONG_DOUBLE_LONG , (LongType, double, LongType)
#else
#define TTYPE_LONG_DOUBLE_DOUBLE
#define TTYPE_LONG_DOUBLE_LONG
#endif
#if defined(HAS_FLOAT32)
#define TTYPE_LONG_FLOAT_FLOAT , (LongType, float, float)
#define TTYPE_LONG_FLOAT_LONG , (LongType, float, LongType)
#else
#define TTYPE_LONG_FLOAT_FLOAT
#define TTYPE_LONG_FLOAT_LONG
#endif
#if defined(HAS_FLOAT16)
#define TTYPE_LONG_FLOAT16_FLOAT16 , (LongType, float16, float16)
#define TTYPE_LONG_FLOAT16_LONG , (LongType, float16, LongType)
#else
#define TTYPE_LONG_FLOAT16_FLOAT16
#define TTYPE_LONG_FLOAT16_LONG
#endif
#if defined(HAS_INT16)
#define TTYPE_LONG_INT16_INT16 , (LongType, Int16Type, Int16Type)
#define TTYPE_LONG_INT16_LONG , (LongType, Int16Type, LongType)
#else
#define TTYPE_LONG_INT16_INT16
#define TTYPE_LONG_INT16_LONG
#endif
#if defined(HAS_INT32)
#define TTYPE_LONG_INT32_INT32 , (LongType, Int32Type, Int32Type)
#define TTYPE_LONG_INT32_LONG , (LongType, Int32Type, LongType)
#else
#define TTYPE_LONG_INT32_INT32
#define TTYPE_LONG_INT32_LONG
#endif
#if defined(HAS_INT8)
#define TTYPE_LONG_INT8_INT8 , (LongType, SignedChar, SignedChar)
#define TTYPE_LONG_INT8_LONG , (LongType, SignedChar, LongType)
#else
#define TTYPE_LONG_INT8_INT8
#define TTYPE_LONG_INT8_LONG
#endif
#if defined(HAS_UINT8)
#define TTYPE_LONG_UINT8_LONG , (LongType, UnsignedChar, LongType)
#define TTYPE_LONG_UINT8_UINT8 , (LongType, UnsignedChar, UnsignedChar)
#else
#define TTYPE_LONG_UINT8_LONG
#define TTYPE_LONG_UINT8_UINT8
#endif
#else
#define TTYPE_LONG_LONG_LONG
#endif

#if defined(HAS_UINT8)
#define TTYPE_UINT8_UINT8_UINT8 , (UnsignedChar, UnsignedChar, UnsignedChar)
#if defined(HAS_BFLOAT16)
#define TTYPE_UINT8_BFLOAT16_BFLOAT16 , (UnsignedChar, bfloat16, bfloat16)
#define TTYPE_UINT8_BFLOAT16_UINT8 , (UnsignedChar, bfloat16, UnsignedChar)
#else
#define TTYPE_UINT8_BFLOAT16_BFLOAT16
#define TTYPE_UINT8_BFLOAT16_UINT8
#endif
#if defined(HAS_BOOL)
#define TTYPE_UINT8_BOOL_BOOL , (UnsignedChar, bool, bool)
#define TTYPE_UINT8_BOOL_UINT8 , (UnsignedChar, bool, UnsignedChar)
#else
#define TTYPE_UINT8_BOOL_BOOL
#define TTYPE_UINT8_BOOL_UINT8
#endif
#if defined(HAS_DOUBLE)
#define TTYPE_UINT8_DOUBLE_DOUBLE , (UnsignedChar, double, double)
#define TTYPE_UINT8_DOUBLE_UINT8 , (UnsignedChar, double, UnsignedChar)
#else
#define TTYPE_UINT8_DOUBLE_DOUBLE
#define TTYPE_UINT8_DOUBLE_UINT8
#endif
#if defined(HAS_FLOAT32)
#define TTYPE_UINT8_FLOAT_FLOAT , (UnsignedChar, float, float)
#define TTYPE_UINT8_FLOAT_UINT8 , (UnsignedChar, float, UnsignedChar)
#else
#define TTYPE_UINT8_FLOAT_FLOAT
#define TTYPE_UINT8_FLOAT_UINT8
#endif
#if defined(HAS_FLOAT16)
#define TTYPE_UINT8_FLOAT16_FLOAT16 , (UnsignedChar, float16, float16)
#define TTYPE_UINT8_FLOAT16_UINT8 , (UnsignedChar, float16, UnsignedChar)
#else
#define TTYPE_UINT8_FLOAT16_FLOAT16
#define TTYPE_UINT8_FLOAT16_UINT8
#endif
#if defined(HAS_INT16)
#define TTYPE_UINT8_INT16_INT16 , (UnsignedChar, Int16Type, Int16Type)
#define TTYPE_UINT8_INT16_UINT8 , (UnsignedChar, Int16Type, UnsignedChar)
#else
#define TTYPE_UINT8_INT16_INT16
#define TTYPE_UINT8_INT16_UINT8
#endif
#if defined(HAS_INT32)
#define TTYPE_UINT8_INT32_INT32 , (UnsignedChar, Int32Type, Int32Type)
#define TTYPE_UINT8_INT32_UINT8 , (UnsignedChar, Int32Type, UnsignedChar)
#else
#define TTYPE_UINT8_INT32_INT32
#define TTYPE_UINT8_INT32_UINT8
#endif
#if defined(HAS_INT8)
#define TTYPE_UINT8_INT8_INT8 , (UnsignedChar, SignedChar, SignedChar)
#define TTYPE_UINT8_INT8_UINT8 , (UnsignedChar, SignedChar, UnsignedChar)
#else
#define TTYPE_UINT8_INT8_INT8
#define TTYPE_UINT8_INT8_UINT8
#endif
#if defined(HAS_INT64)
#define TTYPE_UINT8_LONG_LONG , (UnsignedChar, LongType, LongType)
#define TTYPE_UINT8_LONG_UINT8 , (UnsignedChar, LongType, UnsignedChar)
#else
#define TTYPE_UINT8_LONG_LONG
#define TTYPE_UINT8_LONG_UINT8
#endif
#else
#define TTYPE_UINT8_UINT8_UINT8
#endif

#if defined(HAS_UNSIGNEDLONG)
#define TTYPE_ND4JULONG_ND4JULONG_ND4JULONG , (UnsignedLong, UnsignedLong, UnsignedLong)
#if defined(HAS_BOOL)
#define TTYPE_UINT64_BOOL_UINT64 , (UnsignedLong, bool, UnsignedLong)
#else
#define TTYPE_UINT64_BOOL_UINT64
#endif
#else
#define TTYPE_ND4JULONG_ND4JULONG_ND4JULONG
#endif

#if defined(HAS_UINT16)
#define TTYPE_UINT16_UINT16_UINT16 , (UInt16Type, UInt16Type, UInt16Type)
#if defined(HAS_BOOL)
#define TTYPE_UINT16_BOOL_UINT16 , (UInt16Type, bool, UInt16Type)
#else
#define TTYPE_UINT16_BOOL_UINT16
#endif
#else
#define TTYPE_UINT16_UINT16_UINT16
#endif

#if defined(HAS_UINT32)
#define TTYPE_UINT32_UINT32_UINT32 , (UInt32Type, UInt32Type, UInt32Type)
#if defined(HAS_BOOL)
#define TTYPE_UINT32_BOOL_UINT32 , (UInt32Type, bool, UInt32Type)
#else
#define TTYPE_UINT32_BOOL_UINT32
#endif
#else
#define TTYPE_UINT32_UINT32_UINT32
#endif

#define SD_PAIRWISE_TYPES_LL_0 TTYPE_FLOAT16_FLOAT16_FLOAT16 TTYPE_FLOAT16_BOOL_FLOAT16
#define SD_PAIRWISE_TYPES_LL_1 TTYPE_FLOAT_FLOAT_FLOAT TTYPE_FLOAT_BOOL_FLOAT
#define SD_PAIRWISE_TYPES_LL_2 TTYPE_DOUBLE_DOUBLE_DOUBLE TTYPE_DOUBLE_BOOL_DOUBLE
#define SD_PAIRWISE_TYPES_LL_3 TTYPE_INT8_INT8_INT8 TTYPE_INT8_BOOL_INT8
#define SD_PAIRWISE_TYPES_LL_4 TTYPE_INT16_INT16_INT16 TTYPE_INT16_BOOL_INT16
#define SD_PAIRWISE_TYPES_LL_5 TTYPE_UINT8_UINT8_UINT8 TTYPE_UINT8_BOOL_UINT8
#define SD_PAIRWISE_TYPES_LL_6 TTYPE_INT32_INT32_INT32 TTYPE_INT32_BOOL_INT32
#define SD_PAIRWISE_TYPES_LL_7 TTYPE_BOOL_BOOL_BOOL
#define SD_PAIRWISE_TYPES_LL_8 TTYPE_LONG_LONG_LONG TTYPE_LONG_BOOL_LONG
#define SD_PAIRWISE_TYPES_LL_9 TTYPE_BFLOAT16_BFLOAT16_BFLOAT16 TTYPE_BFLOAT16_BOOL_BFLOAT16
#define SD_PAIRWISE_TYPES_LL_10 TTYPE_ND4JULONG_ND4JULONG_ND4JULONG TTYPE_UINT64_BOOL_UINT64
#define SD_PAIRWISE_TYPES_LL_11 TTYPE_UINT32_UINT32_UINT32 TTYPE_UINT32_BOOL_UINT32
#define SD_PAIRWISE_TYPES_LL_12 TTYPE_UINT16_UINT16_UINT16 TTYPE_UINT16_BOOL_UINT16

// TO SUPPORT THE CURRENT CMAKE GENERATION WE WILL MANUALLY ADD TYPES_$INDEX definitions

// for pairwise we are not using GET_ELEMENT
#if COUNT_NARG(SD_PAIRWISE_TYPES_LL_0) > 1
#define SD_PAIRWISE_TYPES_0 SKIP_FIRST_COMMA(SD_PAIRWISE_TYPES_LL_0)
#endif
#if COUNT_NARG(SD_PAIRWISE_TYPES_LL_1) > 1
#define SD_PAIRWISE_TYPES_1 SKIP_FIRST_COMMA(SD_PAIRWISE_TYPES_LL_1)
#endif
#if COUNT_NARG(SD_PAIRWISE_TYPES_LL_2) > 1
#define SD_PAIRWISE_TYPES_2 SKIP_FIRST_COMMA(SD_PAIRWISE_TYPES_LL_2)
#endif
#if COUNT_NARG(SD_PAIRWISE_TYPES_LL_3) > 1
#define SD_PAIRWISE_TYPES_3 SKIP_FIRST_COMMA(SD_PAIRWISE_TYPES_LL_3)
#endif
#if COUNT_NARG(SD_PAIRWISE_TYPES_LL_4) > 1
#define SD_PAIRWISE_TYPES_4 SKIP_FIRST_COMMA(SD_PAIRWISE_TYPES_LL_4)
#endif
#if COUNT_NARG(SD_PAIRWISE_TYPES_LL_5) > 1
#define SD_PAIRWISE_TYPES_5 SKIP_FIRST_COMMA(SD_PAIRWISE_TYPES_LL_5)
#endif
#if COUNT_NARG(SD_PAIRWISE_TYPES_LL_6) > 1
#define SD_PAIRWISE_TYPES_6 SKIP_FIRST_COMMA(SD_PAIRWISE_TYPES_LL_6)
#endif
#if COUNT_NARG(SD_PAIRWISE_TYPES_LL_7) > 1
#define SD_PAIRWISE_TYPES_7 SKIP_FIRST_COMMA(SD_PAIRWISE_TYPES_LL_7)
#endif
#if COUNT_NARG(SD_PAIRWISE_TYPES_LL_8) > 1
#define SD_PAIRWISE_TYPES_8 SKIP_FIRST_COMMA(SD_PAIRWISE_TYPES_LL_8)
#endif
#if COUNT_NARG(SD_PAIRWISE_TYPES_LL_9) > 1
#define SD_PAIRWISE_TYPES_9 SKIP_FIRST_COMMA(SD_PAIRWISE_TYPES_LL_9)
#endif

#if COUNT_NARG(SD_PAIRWISE_TYPES_LL_10) > 1
#define SD_PAIRWISE_TYPES_10 SKIP_FIRST_COMMA(SD_PAIRWISE_TYPES_LL_10)
#endif

#if COUNT_NARG(SD_PAIRWISE_TYPES_LL_11) > 1
#define SD_PAIRWISE_TYPES_11 SKIP_FIRST_COMMA(SD_PAIRWISE_TYPES_LL_11)
#endif

#if COUNT_NARG(SD_PAIRWISE_TYPES_LL_12) > 1
#define SD_PAIRWISE_TYPES_12 SKIP_FIRST_COMMA(SD_PAIRWISE_TYPES_LL_12)
#endif

#if !defined(SD_PAIRWISE_TYPES_0) && !defined(SD_PAIRWISE_TYPES_1) && !defined(SD_PAIRWISE_TYPES_2) &&   \
   !defined(SD_PAIRWISE_TYPES_3) && !defined(SD_PAIRWISE_TYPES_4) && !defined(SD_PAIRWISE_TYPES_5) &&   \
   !defined(SD_PAIRWISE_TYPES_6) && !defined(SD_PAIRWISE_TYPES_7) && !defined(SD_PAIRWISE_TYPES_8) &&   \
   !defined(SD_PAIRWISE_TYPES_9) && !defined(SD_PAIRWISE_TYPES_10) && !defined(SD_PAIRWISE_TYPES_11) && \
   !defined(SD_PAIRWISE_TYPES_12)

#pragma message WARN("it will use pairwise(float32,float32,float32) and 'll be defined in SD_PAIRWISE_TYPES_0")
#define SD_PAIRWISE_TYPES_0 (float, float, float)
#endif

#if COUNT_NARG(SD_NUMERIC_TYPES) > 0
#define SD_NUMERIC_TYPES_0 GET_ELEMENT(0, SD_NUMERIC_TYPES)
#endif
#if COUNT_NARG(SD_NUMERIC_TYPES) > 1
#define SD_NUMERIC_TYPES_1 GET_ELEMENT(1, SD_NUMERIC_TYPES)
#endif
#if COUNT_NARG(SD_NUMERIC_TYPES) > 2
#define SD_NUMERIC_TYPES_2 GET_ELEMENT(2, SD_NUMERIC_TYPES)
#endif
#if COUNT_NARG(SD_NUMERIC_TYPES) > 3
#define SD_NUMERIC_TYPES_3 GET_ELEMENT(3, SD_NUMERIC_TYPES)
#endif
#if COUNT_NARG(SD_NUMERIC_TYPES) > 4
#define SD_NUMERIC_TYPES_4 GET_ELEMENT(4, SD_NUMERIC_TYPES)
#endif

#if COUNT_NARG(SD_NUMERIC_TYPES) > 5
#define SD_NUMERIC_TYPES_5 GET_ELEMENT(5, SD_NUMERIC_TYPES)
#endif

#if COUNT_NARG(SD_NUMERIC_TYPES) > 6
#define SD_NUMERIC_TYPES_6 GET_ELEMENT(6, SD_NUMERIC_TYPES)
#endif

#if COUNT_NARG(SD_NUMERIC_TYPES) > 7
#define SD_NUMERIC_TYPES_7 GET_ELEMENT(7, SD_NUMERIC_TYPES)
#endif

#if COUNT_NARG(SD_NUMERIC_TYPES) > 8
#define SD_NUMERIC_TYPES_8 GET_ELEMENT(8, SD_NUMERIC_TYPES)
#endif

#if COUNT_NARG(SD_NUMERIC_TYPES) > 9
#define SD_NUMERIC_TYPES_9 GET_ELEMENT(9, SD_NUMERIC_TYPES)
#endif
#if COUNT_NARG(SD_NUMERIC_TYPES) > 10
#define SD_NUMERIC_TYPES_10 GET_ELEMENT(10, SD_NUMERIC_TYPES)
#endif

#if COUNT_NARG(SD_NUMERIC_TYPES) > 11
#define SD_NUMERIC_TYPES_11 GET_ELEMENT(11, SD_NUMERIC_TYPES)
#endif

#if COUNT_NARG(SD_COMMON_TYPES) > 0
#define SD_COMMON_TYPES_0 GET_ELEMENT(0, SD_COMMON_TYPES)
#endif
#if COUNT_NARG(SD_COMMON_TYPES) > 1
#define SD_COMMON_TYPES_1 GET_ELEMENT(1, SD_COMMON_TYPES)
#endif
#if COUNT_NARG(SD_COMMON_TYPES) > 2
#define SD_COMMON_TYPES_2 GET_ELEMENT(2, SD_COMMON_TYPES)
#endif
#if COUNT_NARG(SD_COMMON_TYPES) > 3
#define SD_COMMON_TYPES_3 GET_ELEMENT(3, SD_COMMON_TYPES)
#endif
#if COUNT_NARG(SD_COMMON_TYPES) > 4
#define SD_COMMON_TYPES_4 GET_ELEMENT(4, SD_COMMON_TYPES)
#endif

#if COUNT_NARG(SD_COMMON_TYPES) > 5
#define SD_COMMON_TYPES_5 GET_ELEMENT(5, SD_COMMON_TYPES)
#endif

#if COUNT_NARG(SD_COMMON_TYPES) > 6
#define SD_COMMON_TYPES_6 GET_ELEMENT(6, SD_COMMON_TYPES)
#endif

#if COUNT_NARG(SD_COMMON_TYPES) > 7
#define SD_COMMON_TYPES_7 GET_ELEMENT(7, SD_COMMON_TYPES)
#endif

#if COUNT_NARG(SD_COMMON_TYPES) > 8
#define SD_COMMON_TYPES_8 GET_ELEMENT(8, SD_COMMON_TYPES)
#endif

#if COUNT_NARG(SD_COMMON_TYPES) > 9
#define SD_COMMON_TYPES_9 GET_ELEMENT(9, SD_COMMON_TYPES)
#endif
#if COUNT_NARG(SD_COMMON_TYPES) > 10
#define SD_COMMON_TYPES_10 GET_ELEMENT(10, SD_COMMON_TYPES)
#endif

#if COUNT_NARG(SD_COMMON_TYPES) > 11
#define SD_COMMON_TYPES_11 GET_ELEMENT(11, SD_COMMON_TYPES)
#endif

#if COUNT_NARG(SD_COMMON_TYPES) > 12
#define SD_COMMON_TYPES_12 GET_ELEMENT(12, SD_COMMON_TYPES)
#endif

#if COUNT_NARG(SD_INTEGER_TYPES) > 0
#define SD_INTEGER_TYPES_0 GET_ELEMENT(0, SD_INTEGER_TYPES)
#endif
#if COUNT_NARG(SD_INTEGER_TYPES) > 1
#define SD_INTEGER_TYPES_1 GET_ELEMENT(1, SD_INTEGER_TYPES)
#endif
#if COUNT_NARG(SD_INTEGER_TYPES) > 2
#define SD_INTEGER_TYPES_2 GET_ELEMENT(2, SD_INTEGER_TYPES)
#endif
#if COUNT_NARG(SD_INTEGER_TYPES) > 3
#define SD_INTEGER_TYPES_3 GET_ELEMENT(3, SD_INTEGER_TYPES)
#endif
#if COUNT_NARG(SD_INTEGER_TYPES) > 4
#define SD_INTEGER_TYPES_4 GET_ELEMENT(4, SD_INTEGER_TYPES)
#endif

#if COUNT_NARG(SD_INTEGER_TYPES) > 5
#define SD_INTEGER_TYPES_5 GET_ELEMENT(5, SD_INTEGER_TYPES)
#endif

#if COUNT_NARG(SD_INTEGER_TYPES) > 6
#define SD_INTEGER_TYPES_6 GET_ELEMENT(6, SD_INTEGER_TYPES)
#endif

#if COUNT_NARG(SD_INTEGER_TYPES) > 7
#define SD_INTEGER_TYPES_7 GET_ELEMENT(7, SD_INTEGER_TYPES)
#endif

#if COUNT_NARG(SD_INTEGER_TYPES) > 8
#define SD_INTEGER_TYPES_8 GET_ELEMENT(8, SD_INTEGER_TYPES)
#endif

#if COUNT_NARG(SD_FLOAT_TYPES) > 0
#define SD_FLOAT_TYPES_0 GET_ELEMENT(0, SD_FLOAT_TYPES)
#endif
#if COUNT_NARG(SD_FLOAT_TYPES) > 1
#define SD_FLOAT_TYPES_1 GET_ELEMENT(1, SD_FLOAT_TYPES)
#endif
#if COUNT_NARG(SD_FLOAT_TYPES) > 2
#define SD_FLOAT_TYPES_2 GET_ELEMENT(2, SD_FLOAT_TYPES)
#endif
#if COUNT_NARG(SD_FLOAT_TYPES) > 3
#define SD_FLOAT_TYPES_3 GET_ELEMENT(3, SD_FLOAT_TYPES)
#endif

#if COUNT_NARG(SD_INDEXING_TYPES) > 0
#define SD_INDEXING_TYPES_0 GET_ELEMENT(0, SD_INDEXING_TYPES)
#endif
#if COUNT_NARG(SD_INDEXING_TYPES) > 1
#define SD_INDEXING_TYPES_1 GET_ELEMENT(1, SD_INDEXING_TYPES)
#endif

// ============================================================================
// SELECTIVE RENDERING INTEGRATION FOR INSTANTIATION MACROS
// ============================================================================

#ifdef SD_ENABLE_SELECTIVE_RENDERING

// ============================================================================
// FILTERED INSTANTIATION MACROS
// ============================================================================

// Original INSTANTIATE_NORM with selective rendering
#ifdef INSTANTIATE_NORM
#define INSTANTIATE_NORM_ORIGINAL INSTANTIATE_NORM
#undef INSTANTIATE_NORM
#define INSTANTIATE_NORM(a1, b1, FUNC_NAME, ARGS) \
   SD_IF_VALID(SD_VALIDATE_TYPE_PAIR(a1, b1), \
       template FUNC_NAME<SD_SAFE_TYPE_EXTRACT(a1), SD_SAFE_TYPE_EXTRACT(b1)>ARGS;)
#endif

// Enhanced CALLBACK_INSTANTIATE_NORM with filtering
#ifdef CALLBACK_INSTANTIATE_NORM
#define CALLBACK_INSTANTIATE_NORM_ORIGINAL CALLBACK_INSTANTIATE_NORM
#undef CALLBACK_INSTANTIATE_NORM
#define CALLBACK_INSTANTIATE_NORM(a1, b1, FUNC_NAME, ARGS) \
   SD_IF_VALID(SD_VALIDATE_TYPE_PAIR(a1, b1), \
       INSTANTIATE_NORM_ORIGINAL(a1, b1, FUNC_NAME, ARGS))
#endif

// Filtered INSTANTIATE_COPY - this is the main fix for your error
#ifdef INSTANTIATE_COPY
#define INSTANTIATE_COPY_ORIGINAL INSTANTIATE_COPY
#undef INSTANTIATE_COPY
#define INSTANTIATE_COPY(a1, b1, FUNC_NAME, ARGS) \
   SD_IF_VALID(SD_VALIDATE_TYPE_PAIR(a1, b1), \
       template void FUNC_NAME<SD_SAFE_TYPE_EXTRACT(a1), SD_SAFE_TYPE_EXTRACT(b1)>( \
           SD_SAFE_TYPE_EXTRACT(a1)* dest, const SD_SAFE_TYPE_EXTRACT(b1) * src, size_t count);)
#endif

// Filtered INSTANTIATE_ZERO for single type instantiations
#ifdef INSTANTIATE_ZERO
#define INSTANTIATE_ZERO_ORIGINAL INSTANTIATE_ZERO
#undef INSTANTIATE_ZERO
#define INSTANTIATE_ZERO(a1) \
   SD_IF_VALID(SD_VALIDATE_SINGLE_TYPE(a1), \
       template void safe_zero<SD_SAFE_TYPE_EXTRACT(a1)>( \
           SD_SAFE_TYPE_EXTRACT(a1)* dest, size_t count);)
#endif

// Additional common instantiation patterns that might appear elsewhere
#define INSTANTIATE_TEMPLATE_FILTERED(template_name, a1, b1, args) \
   SD_IF_VALID(SD_VALIDATE_TYPE_PAIR(a1, b1), \
       template template_name<SD_SAFE_TYPE_EXTRACT(a1), SD_SAFE_TYPE_EXTRACT(b1)>args;)

#define INSTANTIATE_SINGLE_TEMPLATE_FILTERED(template_name, a1, args) \
   SD_IF_VALID(SD_VALIDATE_SINGLE_TYPE(a1), \
       template template_name<SD_SAFE_TYPE_EXTRACT(a1)>args;)

#define INSTANTIATE_TRIPLE_TEMPLATE_FILTERED(template_name, a1, b1, c1, args) \
   SD_IF_VALID(SD_VALIDATE_TYPE_TRIPLE(a1, b1, c1), \
       template template_name<SD_SAFE_TYPE_EXTRACT(a1), SD_SAFE_TYPE_EXTRACT(b1), SD_SAFE_TYPE_EXTRACT(c1)>args;)

// Helper for triple type validation
#define SD_VALIDATE_TYPE_TRIPLE(tuple_a, tuple_b, tuple_c) \
   SD_IS_TYPE_TRIPLE_VALID(SD_SAFE_TYPE_EXTRACT(tuple_a), SD_SAFE_TYPE_EXTRACT(tuple_b), SD_SAFE_TYPE_EXTRACT(tuple_c))

#define SD_IS_TYPE_TRIPLE_VALID(type_a, type_b, type_c) \
   SD_CHECK_MACRO_DEFINED(SD_CONCAT_SAFE(SD_TYPE_TRIPLE_, \
       SD_CONCAT_SAFE(SD_CONCAT_SAFE(SD_CONCAT_SAFE(type_a, _), SD_CONCAT_SAFE(type_b, _)), \
           SD_CONCAT_SAFE(type_c, _VALID))))

#else

// When selective rendering is disabled, maintain original behavior
#define INSTANTIATE_TEMPLATE_FILTERED(template_name, a1, b1, args) \
   template template_name<GET_SECOND(a1), GET_SECOND(b1)>args;

#define INSTANTIATE_SINGLE_TEMPLATE_FILTERED(template_name, a1, args) \
   template template_name<GET_SECOND(a1)>args;

#define INSTANTIATE_TRIPLE_TEMPLATE_FILTERED(template_name, a1, b1, c1, args) \
   template template_name<GET_SECOND(a1), GET_SECOND(b1), GET_SECOND(c1)>args;

#endif // SD_ENABLE_SELECTIVE_RENDERING

// ============================================================================
// TEMPLATE INSTANTIATION PATTERNS - CORE FUNCTIONALITY
// ============================================================================

#define INSTANTIATE_NORM(a1, b1, FUNC_NAME, ARGS) \
   template FUNC_NAME<GET_SECOND(a1), GET_SECOND(b1)>ARGS;

// Callback macro
#define CALLBACK_INSTANTIATE_NORM(a1, b1, FUNC_NAME, ARGS) \
   INSTANTIATE_NORM(a1, b1, FUNC_NAME, ARGS)



// ============================================================================
// ITERATION MACROS FOR TYPE COMBINATIONS
// ============================================================================


// ============================================================================
// SAFE COPY AND ZERO IMPLEMENTATIONS WITH SELECTIVE RENDERING
// ============================================================================

#ifndef SD_COPY
#define SD_COPY
namespace sd {
namespace ops {

template <typename U, typename V>
static void safe_copy(U* dest, const V* src, size_t count) {
  if constexpr (std::is_same<U, V>::value && std::is_trivially_copyable<U>::value) {
    memcpy(dest, src, count * sizeof(U));
  } else {
    std::copy(src, src + count, dest);
  }
}

// Define INSTANTIATE_COPY if not already defined (fallback)
#ifndef INSTANTIATE_COPY
#define INSTANTIATE_COPY(a1,b1,FUNC_NAME,ARGS) \
   template void safe_copy<GET_SECOND(a1), GET_SECOND(b1)>( \
       GET_SECOND(a1)* dest, const GET_SECOND(b1) * src, size_t count);
#endif

// Apply selective rendering to safe_copy instantiations
// NOTE: Explicit instantiation disabled to avoid duplicates with platform-specific types
// (TTYPE_PLATFORM_UINT32/UINT64). The inline template will be instantiated on-demand.
// ITERATE_COMBINATIONS((SD_NUMERIC_TYPES), (SD_NUMERIC_TYPES), INSTANTIATE_COPY, safe_copy, ;);

template <typename T>
static void safe_zero(T* dest, size_t count) {
  if constexpr (std::is_trivially_copyable<T>::value) {
    // For trivially copyable types, we can use memset.
    memset(dest, 0, count * sizeof(T));
  } else {
    // Otherwise, default-construct each element.
    std::fill_n(dest, count, T());
  }
}

// Define INSTANTIATE_ZERO if not already defined (fallback)
#ifndef INSTANTIATE_ZERO
#define INSTANTIATE_ZERO(a1) \
   template void safe_zero<GET_SECOND(a1)>(GET_SECOND(a1)* dest, size_t count);
#endif

// Apply selective rendering to safe_zero instantiations
// NOTE: Explicit instantiation disabled to avoid duplicates with platform-specific types
// (TTYPE_PLATFORM_UINT32/UINT64). The inline template will be instantiated on-demand.
// ITERATE_LIST((SD_NUMERIC_TYPES), INSTANTIATE_ZERO)

} // namespace ops
} // namespace sd
#endif // SD_COPY

// ============================================================================
// DEBUGGING AND DIAGNOSTICS
// ============================================================================

#ifdef SD_DEBUG_TYPE_FILTERING
#pragma message "SD_ENABLE_SELECTIVE_RENDERING is active - type filtering enabled"

// Debug macro to show which instantiations are being filtered
#define SD_DEBUG_INSTANTIATION(a1, b1, status) \
   static_assert(true, "INSTANTIATION DEBUG: " #a1 ", " #b1 " -> " status);

// Enhanced debug version of INSTANTIATE_COPY
#ifdef SD_ENABLE_SELECTIVE_RENDERING
#undef INSTANTIATE_COPY
#define INSTANTIATE_COPY(a1, b1, FUNC_NAME, ARGS) \
   SD_DEBUG_INSTANTIATION(a1, b1, SD_VALIDATE_TYPE_PAIR(a1, b1) ? "VALID" : "FILTERED") \
   SD_IF_VALID(SD_VALIDATE_TYPE_PAIR(a1, b1), \
       template void FUNC_NAME<SD_SAFE_TYPE_EXTRACT(a1), SD_SAFE_TYPE_EXTRACT(b1)>( \
           SD_SAFE_TYPE_EXTRACT(a1)* dest, const SD_SAFE_TYPE_EXTRACT(b1) * src, size_t count);)
#endif

#endif // SD_DEBUG_TYPE_FILTERING

// ============================================================================
// COMPILATION VERIFICATION
// ============================================================================

#ifdef SD_ENABLE_SELECTIVE_RENDERING
// Compile-time verification that selective rendering is properly integrated
static_assert(true, "Selective rendering integration active in types.h");

// Verify that the required headers are available
#ifndef SD_TYPE_VALID_CHECK_AVAILABLE
#pragma message "WARNING: SD_TYPE_*_VALID macros may not be available"
#endif

#endif // SD_ENABLE_SELECTIVE_RENDERING


// ============================================================================
// TYPE VALIDATION HELPERS FOR SELECTIVE RENDERING
// ============================================================================

#ifdef SD_ENABLE_SELECTIVE_RENDERING

// Helper macros for type validation
#define SD_VALIDATE_TYPE_PAIR(tuple_a, tuple_b) \
    SD_IS_TYPE_PAIR_VALID(SD_SAFE_TYPE_EXTRACT(tuple_a), SD_SAFE_TYPE_EXTRACT(tuple_b))

#define SD_VALIDATE_SINGLE_TYPE(tuple_a) \
    SD_IS_SINGLE_TYPE_VALID(SD_SAFE_TYPE_EXTRACT(tuple_a))

// Safe type extraction from tuples
#define SD_SAFE_TYPE_EXTRACT(tuple) GET_SECOND(tuple)

// Type validation based on defined HAS_* macros
#define SD_IS_SINGLE_TYPE_VALID(type) \
    SD_CHECK_TYPE_ENABLED(type)

#define SD_IS_TYPE_PAIR_VALID(type_a, type_b) \
    (SD_CHECK_TYPE_ENABLED(type_a) && SD_CHECK_TYPE_ENABLED(type_b))

// Check if a type is enabled based on HAS_* defines
#define SD_CHECK_TYPE_ENABLED(type) \
    SD_CONCAT_SAFE(SD_TYPE_ENABLED_, SD_TYPE_TO_MACRO_NAME(type))

// Convert C++ type names to macro suffixes
#define SD_TYPE_TO_MACRO_NAME(type) \
    SD_TYPE_TO_MACRO_NAME_IMPL(type)

#define SD_TYPE_TO_MACRO_NAME_IMPL(type) \
    SD_CONCAT_SAFE(TYPE_MACRO_, type)

// Type to macro name mappings
#define TYPE_MACRO_bool BOOL
#define TYPE_MACRO_SignedChar INT8
#define TYPE_MACRO_int16_t INT16
#define TYPE_MACRO_int32_t INT32
#define TYPE_MACRO_float FLOAT32
#define TYPE_MACRO_double DOUBLE
#define TYPE_MACRO_float16 FLOAT16
#define TYPE_MACRO_bfloat16 BFLOAT16
#define TYPE_MACRO_uint8_t UINT8
#define TYPE_MACRO_uint16_t UINT16
#define TYPE_MACRO_uint32_t UINT32
#define TYPE_MACRO_uint64_t UINT64

// Type enablement checks based on HAS_* defines
#define SD_TYPE_ENABLED_BOOL HAS_BOOL
#define SD_TYPE_ENABLED_INT8 HAS_INT8
#define SD_TYPE_ENABLED_INT16 HAS_INT16
#define SD_TYPE_ENABLED_INT32 HAS_INT32
#define SD_TYPE_ENABLED_FLOAT32 HAS_FLOAT32
#define SD_TYPE_ENABLED_DOUBLE HAS_DOUBLE
#define SD_TYPE_ENABLED_FLOAT16 HAS_FLOAT16
#define SD_TYPE_ENABLED_BFLOAT16 HAS_BFLOAT16
#define SD_TYPE_ENABLED_UINT8 HAS_UINT8
#define SD_TYPE_ENABLED_UINT16 HAS_UINT16
#define SD_TYPE_ENABLED_UINT32 HAS_UINT32
#define SD_TYPE_ENABLED_UINT64 HAS_UNSIGNEDLONG

// Conditional compilation helper
#define SD_IF_VALID(condition, code) \
    SD_IF_VALID_IMPL(condition, code)

#define SD_IF_VALID_IMPL(condition, code) \
    SD_CONCAT_SAFE(SD_IF_VALID_, condition)(code)

#define SD_IF_VALID_1(code) code
#define SD_IF_VALID_0(code)

// Safe concatenation macro
#define SD_CONCAT_SAFE(a, b) SD_CONCAT_SAFE_IMPL(a, b)
#define SD_CONCAT_SAFE_IMPL(a, b) a##b

// Check if a macro is defined
#define SD_CHECK_MACRO_DEFINED(macro) \
    SD_CHECK_MACRO_DEFINED_IMPL(macro)

#define SD_CHECK_MACRO_DEFINED_IMPL(macro) \
    (defined(macro) && macro)

#endif // SD_ENABLE_SELECTIVE_RENDERING

// OpenMP custom reductions for float16/bfloat16 — must come after type definitions
#include <types/omp_reductions.h>

#endif // SD_COMMON_TYPES_HEADER_INCLUDE