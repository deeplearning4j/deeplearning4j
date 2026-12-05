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

#ifndef SD_SYSTEM_COMMON_H
#define SD_SYSTEM_COMMON_H

// ============================================================================
// Backend Namespace Configuration
// ============================================================================
// Include backend namespace configuration for type identification and utilities.
// NOTE: Full namespace isolation (redefining 'sd' as a macro) is NOT enabled
// by default because it interferes with complex macro expansion in the codebase.
//
// The namespace remains 'sd' for all builds. Symbol isolation between CPU and
// CUDA backends relies on:
// 1. Different shared library names (libnd4jcpu.so vs libnd4jcuda.so)
// 2. JNI symbol uniqueness (different Java package names)
// 3. dlopen with RTLD_LOCAL to prevent symbol interposition
//
// If full namespace isolation is needed in the future, each source file would
// need to be modified to use SD_NS macro instead of hardcoded 'sd'.
// ============================================================================
#include <system/BackendNamespace.h>

#include <cstdint>

#define STRINGIZE2(x) #x
#define STRINGIZE(x) STRINGIZE2(x)
#define COMMA ,

#if defined(_MSC_VER)

#pragma warning(disable : 4244)
#pragma warning(disable : 4267)
#pragma warning(disable : 4251)
#pragma warning(disable : 4101)
#pragma warning(disable : 4305)
#pragma warning(disable : 4309)
#pragma warning(disable : 4333)
#pragma warning(disable : 4146)
#pragma warning(disable : 4018)
// we're ignoring warning about non-exportable parent class, since std::runtime_error is a part of Standard C++ Library
#pragma warning(disable : 4275)
#pragma warning(disable : 4297)

#endif



#if defined _WIN32 || defined __CYGWIN__
#ifdef __GNUC__
#define SD_LIB_EXPORT __attribute__((dllexport))
// Older MinGW uses __emutls for thread_local and requires its wrapper symbols
// to be exported across DLL boundaries. GCC 16 rejects dllexport directly on a
// thread_local declaration, so let the owning DLL resolve those symbols internally.
#if __GNUC__ >= 16
#define SD_TLS_EXPORT
#else
#define SD_TLS_EXPORT __attribute__((dllexport))
#endif
#else
#define SD_LIB_EXPORT __declspec(dllexport)
#define SD_TLS_EXPORT
#endif
#define SD_LIB_HIDDEN
#else
#if __GNUC__ >= 4
#define SD_LIB_EXPORT __attribute__((visibility("default")))
#define SD_LIB_HIDDEN __attribute__((visibility("hidden")))
#else
#define SD_LIB_EXPORT
#define SD_LIB_HIDDEN
#endif
#define SD_TLS_EXPORT
#endif

// Cross-platform compiler attributes
#if defined(__GNUC__)
#define SD_NO_INSTRUMENT __attribute__((no_instrument_function))
#elif defined(_MSC_VER)
#define SD_NO_INSTRUMENT __declspec(noinline)
#else
#define SD_NO_INSTRUMENT
#endif

#ifdef __clang__
#include <unordered_map>
#define SD_MAP_IMPL std::unordered_map
#define SD_LOOPS_INLINED
#define SD_INLINE inline
#elif _MSC_VER
#include <map>
#define SD_MAP_IMPL std::map
#define SD_INLINE __forceinline
#elif __GNUC__
#include <unordered_map>
#define SD_MAP_IMPL std::unordered_map
#define SD_LOOPS_INLINED
#define SD_INLINE  inline
#elif __CUDACC__
#include <unordered_map>
#define SD_MAP_IMPL std::unordered_map
#define SD_INLINE __forceinline__ inline
#else
#include <unordered_map>
#define SD_MAP_IMPL std::unordered_map
#define SD_INLINE inline
#endif

#ifdef __CUDACC__

#define SD_HOST __host__
#define SD_DEVICE __device__
#define SD_KERNEL __global__
#define SD_HOST_DEVICE __host__ __device__

#else

#define SD_HOST
#define SD_DEVICE
#define SD_KERNEL
#define SD_HOST_DEVICE

#endif  // CUDACC

#if defined(_ISOC11_SOURCE) && defined(__AVX2__)
#define SD_DESIRED_ALIGNMENT 32
#define SD_ALIGNED_ALLOC 1
#endif

#if defined(__GNUC__)
#define SD_ALIGN32 __attribute__((aligned(32)))
#elif defined(_MSC_VER)
#define SD_ALIGN32 __declspec(align(32))
#else
#define SD_ALIGN32
#endif

#ifdef __CUDACC__
// 610 is for tests only
// 600 is Tesla P100
// 530 is Tegra
#if __CUDA_ARCH__ == 600 || __CUDA_ARCH__ == 530 || __CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 720 || __CUDA_ARCH__ == 750
#define NATIVE_HALFS
#endif

// sm_89+ converts FP32 to and from both FP8 formats in hardware (cvt.*.e4m3x2/e5m2x2).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define SD_NATIVE_FP8
#endif

#endif

// Include openmp_pragmas.h AFTER SD_INLINE is defined
#include <system/openmp_pragmas.h>

#ifdef __CUDACC__

#define SD_META_DEF SD_INLINE SD_HOST
#define SD_OP_DEF SD_INLINE SD_HOST_DEVICE

#elif __JAVACPP_HACK__

#define SD_META_DEF
#define SD_OP_DEF

#else

// Proper fix: Use SIMD but handle the float16/bfloat16 issue with template specializations
#define SD_META_DEF PRAGMA_OMP_DECLARE_SIMD SD_INLINE
#define SD_OP_DEF PRAGMA_OMP_DECLARE_SIMD SD_INLINE

// Alternative macro for problematic template instantiations
#define SD_OP_DEF_NO_SIMD SD_INLINE

#endif

#define SD_MIN_V 1e-12
#define SD_MAX_FLOAT 1e37
#define SD_MIN_FLOAT 1e-37
#define SD_MAX_INT 2147483647
#define SD_MIN_CUTFOFF -3.79297773665f
#define SD_MAX_CUTFOFF 3.79297773665f
#define SD_FLOAT_MIN_NORMAL 1.17549435e-38
#define SD_EPSILON 1e-5
#define SD_DOUBLE_PI_T T(2.0 * 3.14159265358979323846)
#define SD_DOUBLE_PI_X X(2.0 * 3.14159265358979323846)

#include <cstdarg>
#include <cstdio>
#include <string>

namespace sd {

using Pointer = void*;
using LongType = int64_t;
using UnsignedLong = uint64_t;
using Unsigned = uint32_t;



enum class Status : int {
  OK = 0,
  BAD_INPUT = 1,
  BAD_SHAPE = 2,
  BAD_RANK = 3,
  BAD_PARAMS = 4,
  BAD_OUTPUT = 5,
  BAD_RNG = 6,
  BAD_EPSILON = 7,
  BAD_GRADIENTS = 8,
  BAD_BIAS = 9,
  VALIDATION = 20,
  BAD_GRAPH = 30,
  BAD_LENGTH = 31,
  BAD_DIMENSIONS = 32,
  BAD_ORDER = 33,
  BAD_ARGUMENTS = 34,
  DOUBLE_WRITE = 40,
  DOUBLE_READ = 45,
  KERNEL_FAILURE = 50,
  // A device cannot hold what the call places on it; checked before anything is allocated.
  OUT_OF_MEMORY = 60,
  EQ_TRUE = 100,
  EQ_FALSE = 101,
  MAYBE = 200
};

SD_INLINE const char* statusName(Status status) {
  switch (status) {
    case Status::OK: return "OK";
    case Status::BAD_INPUT: return "BAD_INPUT";
    case Status::BAD_SHAPE: return "BAD_SHAPE";
    case Status::BAD_RANK: return "BAD_RANK";
    case Status::BAD_PARAMS: return "BAD_PARAMS";
    case Status::BAD_OUTPUT: return "BAD_OUTPUT";
    case Status::BAD_RNG: return "BAD_RNG";
    case Status::BAD_EPSILON: return "BAD_EPSILON";
    case Status::BAD_GRADIENTS: return "BAD_GRADIENTS";
    case Status::BAD_BIAS: return "BAD_BIAS";
    case Status::VALIDATION: return "VALIDATION";
    case Status::BAD_GRAPH: return "BAD_GRAPH";
    case Status::BAD_LENGTH: return "BAD_LENGTH";
    case Status::BAD_DIMENSIONS: return "BAD_DIMENSIONS";
    case Status::BAD_ORDER: return "BAD_ORDER";
    case Status::BAD_ARGUMENTS: return "BAD_ARGUMENTS";
    case Status::DOUBLE_WRITE: return "DOUBLE_WRITE";
    case Status::DOUBLE_READ: return "DOUBLE_READ";
    case Status::KERNEL_FAILURE: return "KERNEL_FAILURE";
    case Status::OUT_OF_MEMORY: return "OUT_OF_MEMORY";
    case Status::EQ_TRUE: return "EQ_TRUE";
    case Status::EQ_FALSE: return "EQ_FALSE";
    case Status::MAYBE: return "MAYBE";
    default: return "UNKNOWN_STATUS";
  }
}

struct ErrorResult {
  sd::Status status;
  std::string message;
};

}  // namespace sd

#define SD_MAX_DIMENSION 0x7fffffff
#define SD_MAX_NUM_THREADS 1024
#define SD_MAX_RANK 32
#define SD_MAX_SHAPEINFOLENGTH 2 * SD_MAX_RANK + 4
// Shape info buffer layout: [rank, shape*rank, strides*rank, extra, ews, order]
// Total length = rank*2 + 4 (1 rank element + rank shapes + rank strides + 3 metadata)
// SD_SHAPE_INFO_LENGTH(rank) gives the number of LongType elements for a given rank.
#define SD_SHAPE_INFO_LENGTH(rank) ((rank) * 2 + 4)
// Index of the extra/flags/type field within a shape info buffer for a given rank.
// Layout: [0]=rank, [1..rank]=shape, [rank+1..2*rank]=strides, [2*rank+1]=extra, [2*rank+2]=ews, [2*rank+3]=order
#define SD_SHAPE_INFO_EXTRA_IDX(rank) ((rank) * 2 + 1)
// Extra padding (in LongType elements) for shape buffer heap allocations.
// It holds the 8 SHAPE_BUFFER_CANARY words the shape buffer creators write
// and ConstantShapeHelper verifies (both index exactly 8 slots), so it must
// stay >= 8. An overrun past the canaries is a bug to fix, not to absorb.
#define SD_SHAPE_ALLOC_PADDING 8
// Extra byte padding for every libnd4j heap allocation (global operator new,
// ALLOCATE, workspace spills). Sized in bytes. It is paid by EVERY small
// object, so it must stay small: 4096 cost about one resident page per object
// and grew a KernelSpec census JVM to ~24 GB. 64 bytes covers glibc's inline
// chunk header; workspace canaries use Workspace::CANARY_SIZE, not this.
#define SD_ALLOC_PADDING 64
#define SD_MAX_COORD 3
#define SD_PREALLOC_SIZE 33554432

#ifdef __CUDACC__
#include <cuda.h>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#endif

#define SD_CUDA_BLOCK_SIZE 256

#if !defined(_OPENMP)
#define omp_get_thread_num() 0
#define omp_get_num_threads() 1
#define omp_get_max_threads() 1
#define omp_set_num_threads(threads)
#else
#include <omp.h>
#endif


#ifndef __JAVACPP_HACK__

#if defined(SD_GCC_FUNCTRACE)
#include <exceptions/backward.hpp>
using namespace backward;
#endif

// Exception handling functions (exported for JavaCPP visibility)
// throwException never returns: every definition (exceptions/impl/throw_exception.cpp) throws.
[[noreturn]] SD_LIB_EXPORT void throwException(const char* exceptionMessage);
SD_LIB_EXPORT void safeSetErrorContext(int errorCode, const char* errorMessage);

// THROW_EXCEPTION is used inside SD_HOST_DEVICE functions (shape.h, ArrayOptions) as well as host code.
// throwException is a host function, so the raise goes through this host/device wrapper: the host pass
// throws as before; a device pass (__CUDA_ARCH__) prints the message and traps the kernel, which surfaces
// as a launch failure on the host. The branch lives inside the function, not in the macro, so a host-only
// function that nvcc's device pass parses never names the device-only trap.
[[noreturn]] SD_INLINE SD_HOST_DEVICE void throwExceptionHostDevice(const char* exceptionMessage) {
#if defined(__CUDA_ARCH__)
  printf("%s\n", exceptionMessage);
  __trap();
  __builtin_unreachable();
#else
  throwException(exceptionMessage);
#endif
}

#define THROW_EXCEPTION(exceptionMessage) throwExceptionHostDevice(exceptionMessage);

// A formatted raise for SD_HOST_DEVICE functions, where std::string/std::to_string (host-only) cannot
// build the message: the host pass formats into a bounded buffer and throws; a device pass prints the
// same format and traps. Use it only inside functions compiled for the device (SD_HOST_DEVICE/SD_DEVICE):
// in a host-only function keep THROW_EXCEPTION with whatever message it builds.
#if defined(__CUDA_ARCH__)
#define THROW_EXCEPTION_FORMATTED(...) \
  {                                    \
    printf(__VA_ARGS__);               \
    printf("\n");                      \
    __trap();                          \
    __builtin_unreachable();           \
  }
#else
#define THROW_EXCEPTION_FORMATTED(...)                                 \
  {                                                                    \
    char sdFormattedExceptionMessage[1024];                            \
    snprintf(sdFormattedExceptionMessage, sizeof(sdFormattedExceptionMessage), __VA_ARGS__); \
    throwException(sdFormattedExceptionMessage);                       \
  }
#endif
#endif

#define CONCAT2(A, B) A##B
#define CONCAT3_IMPL(a, b, c) a##b##c
#define CONCAT3(a, b, c) CONCAT3_IMPL(a, b, c)


#define MIX2(A, B) A##_##B
#define MIX3(A, B, C) A##_##B##_##C
#define MIX4(A, B, C, D) A##_##B##_##C##_##D

#define EMPTY()
#define DEFER(id) id EMPTY()

#define CONCAT_IMPL(a, b) a##b
#define CONCAT(a, b) CONCAT_IMPL(a, b)
#define CONCAT4(a, b, c, d) a##b##c##d
#define CONCAT5_IMPL(a, b, c, d, e) a##b##c##d##e
#define CONCAT5(a, b, c, d, e) CONCAT5_IMPL(a, b, c, d, e)
#define CONCAT6_IMPL(a, b, c, d, e, f) a##b##c##d##e##f
#define CONCAT6(a, b, c, d, e, f) CONCAT6_IMPL(a, b, c, d, e, f)
#define CONCAT7_IMPL(a, b, c, d, e, f, g) a##b##c##d##e##f##g
#define CONCAT7(a, b, c, d, e, f, g) CONCAT7_IMPL(a, b, c, d, e, f, g)
#define CONCAT8_IMPL(a, b, c, d, e, f, g, h) a##b##c##d##e##f##g##h

#define UNDERSCORE _
#define COMMA_MATH ,
#define TUPLE_TO_ARGS(x) TUPLE_TO_ARGS_IMPL x
#define TUPLE_TO_ARGS_IMPL(first, second) first, second
#define EXPAND(...) __VA_ARGS__
#define EXPAND2(...) __VA_ARGS__
#define EXPAND3(...) __VA_ARGS__
#define EXTRACT(...) EXTRACT __VA_ARGS__
#define NOTHING_EXTRACT
#define PASTE(x, ...) x##__VA_ARGS__
#define PASTE2(x, ...) x##__VA_ARGS__
#define PASTE3(x, ...) x##__VA_ARGS__
#define EVALUATING_PASTE(x, ...) PASTE(x, __VA_ARGS__)
#define EVALUATING_PASTE2(x, ...) PASTE2(x, __VA_ARGS__)
#define EVALUATING_PASTE3(x, ...) PASTE3(x, __VA_ARGS__)
#define UNPAREN(x) EVALUATING_PASTE(NOTHING_, EXTRACT x)
#define UNPAREN2(x) EVALUATING_PASTE2(NOTHING_, EXTRACT x)
#define UNPAREN3(x) EVALUATING_PASTE3(NOTHING_, EXTRACT x)
#define EVAL(...) EVAL0(__VA_ARGS__)
#define EVALX(x) x
#define EVAL0(...) EVAL1(EVAL1(EVAL1(__VA_ARGS__)))
#define EVAL1(...) EVAL2(EVAL2(EVAL2(__VA_ARGS__)))
#define EVAL2(...) EVAL3(EVAL3(EVAL3(__VA_ARGS__)))
#define EVAL3(...) EVAL4(EVAL4(EVAL4(__VA_ARGS__)))
#define EVAL4(...) EVAL5(EVAL5(EVAL5(__VA_ARGS__)))
#define EVAL5(...) __VA_ARGS__

#define EXPAND(...) __VA_ARGS__
#define CAT(a, b) CAT_IMPL(a, b)
#define CAT_IMPL(a, b) a##b

#define PP_NARGS(...) PP_NARGS_IMPL(__VA_ARGS__, PP_RSEQ_N())
#define PP_NARGS_IMPL(...) PP_ARG_N(__VA_ARGS__)
#define PP_ARG_N(_1,_2,_3,_4,_5,_6,_7,_8,_9,_10,_11,_12,_13,_14,_15,_16,_17,_18,_19,_20,_21,_22,_23,_24,_25,_26,_27,_28,N,...) N
#define PP_RSEQ_N() 28,27,26,25,24,23,22,21,20,19,18,17,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0


#define GET(n, list) CAT(GET_, n) list

#define GET_0(t1, ...) t1
#define GET_1(t1, t2, ...) t2
#define GET_2(t1, t2, t3, ...) t3
#define GET_3(t1, t2, t3, t4, ...) t4
#define GET_4(t1, t2, t3, t4, t5, ...) t5
#define GET_5(t1, t2, t3, t4, t5, t6, ...) t6
#define GET_6(t1, t2, t3, t4, t5, t6, t7, ...) t7
#define GET_7(t1, t2, t3, t4, t5, t6, t7, t8, ...) t8
#define GET_8(t1, t2, t3, t4, t5, t6, t7, t8, t9, ...) t9
#define GET_9(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, ...) t10
#define GET_10(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, ...) t11
#define GET_11(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, ...) t12
#define GET_12(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, ...) t13
#define GET_13(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, ...) t14
#define GET_14(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, ...) t15
#define GET_15(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, ...) t16
#define GET_16(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, ...) t17
#define GET_17(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, t18, ...) t18
#define GET_18(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, t18, t19, ...) t19
#define GET_19(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, t18, t19, t20, ...) t20
#define GET_20(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, ...) t21
#define GET_21(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, ...) t22
#define GET_22(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23, ...) t23 
#define GET_23(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23, t24, ...) t24
#define GET_24(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23, t24, t25, ...) t25
#define GET_25(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23, t24, t25, t26, ...) t26
#define GET_26(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23, t24, t25, t26, t27, ...) t27 
#define GET_27(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23, t24, t25, t26, t27, t28, ...) t28
#define GET_28(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23, t24, t25, t26, t27, t28, t29, ...) t29


#define GET_FIRST_IMPL(a, b) a
#define GET_FIRST(tuple) GET_FIRST_IMPL tuple


#define GET_SECOND_IMPL(a, b) b
#define GET_SECOND(tuple) GET_SECOND_IMPL tuple


template <class T>
inline constexpr bool is_my_string_v =
    std::is_same_v<std::decay_t<T>, std::string>          ||
    std::is_same_v<std::decay_t<T>, std::u16string>       ||
    std::is_same_v<std::decay_t<T>, std::u32string>;

template <class... Ts>
inline constexpr bool any_my_string_v = (... || is_my_string_v<Ts>);



#endif