/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j Contributors
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifndef LIBND4J_MATH_MATERIALIZEDARITHMETIC_H
#define LIBND4J_MATH_MATERIALIZEDARITHMETIC_H

#include <math/WrappingArithmetic.h>
#include <system/common.h>
#include <type_traits>

namespace sd {
namespace math {

// Integer +, -, * and unary - that wrap modulo 2^w, as two's complement does, in the type the C++ expression itself
// computes in (decltype(a + b): int for operands narrower than int, the wider operand's type otherwise). A signed
// overflow there is undefined behaviour (the tree builds without -fwrapv), and an unsigned 16-bit product is computed
// in signed int, where 65535 * 65535 overflows. Each primitive runs the operation in that type's unsigned twin
// (WrappingArithmeticOf, math/WrappingArithmetic.h: libnd4j's one wrapping rule) and returns it in the expression's
// own type, so every result C++ defines is unchanged bit for bit and an overflowing one is the two's-complement
// residue every compiled lane already produces (their integer add/sub/mul carry no nsw/nuw: CpuKernelExprLane.cpp,
// TritonKernelExprLane.cpp, SpirvExprLane.h, NvrtcKernelExprLane.h's nvWrapBinaryOp, PtxKernelExprLane.h,
// MlxKernelRegion.cpp). A floating or class-type (float16, bfloat16) operand pair is the plain expression, unchanged.
template <typename A, typename B>
SD_HOST_DEVICE SD_INLINE auto sd_wrapping_add(A a, B b) {
  using Result = decltype(a + b);
  if constexpr (std::is_integral<Result>::value) {
    using Wrapping = sd::WrappingArithmeticOf<Result>;
    return static_cast<Result>(static_cast<Wrapping>(static_cast<Wrapping>(static_cast<Result>(a)) +
                                                     static_cast<Wrapping>(static_cast<Result>(b))));
  } else {
    return a + b;
  }
}

template <typename A, typename B>
SD_HOST_DEVICE SD_INLINE auto sd_wrapping_sub(A a, B b) {
  using Result = decltype(a - b);
  if constexpr (std::is_integral<Result>::value) {
    using Wrapping = sd::WrappingArithmeticOf<Result>;
    return static_cast<Result>(static_cast<Wrapping>(static_cast<Wrapping>(static_cast<Result>(a)) -
                                                     static_cast<Wrapping>(static_cast<Result>(b))));
  } else {
    return a - b;
  }
}

template <typename A, typename B>
SD_HOST_DEVICE SD_INLINE auto sd_wrapping_mul(A a, B b) {
  using Result = decltype(a * b);
  if constexpr (std::is_integral<Result>::value) {
    using Wrapping = sd::WrappingArithmeticOf<Result>;
    return static_cast<Result>(static_cast<Wrapping>(static_cast<Wrapping>(static_cast<Result>(a)) *
                                                     static_cast<Wrapping>(static_cast<Result>(b))));
  } else {
    return a * b;
  }
}

// -a; a signed integer's MIN negates to MIN.
template <typename A>
SD_HOST_DEVICE SD_INLINE auto sd_wrapping_neg(A a) {
  using Result = decltype(-a);
  if constexpr (std::is_integral<Result>::value) {
    using Wrapping = sd::WrappingArithmeticOf<Result>;
    return static_cast<Result>(
        static_cast<Wrapping>(static_cast<Wrapping>(0) - static_cast<Wrapping>(static_cast<Result>(a))));
  } else {
    return -a;
  }
}

// An arithmetic primitive, not a compiler contraction hint. Evaluate both
// arguments before adding them, with one rounding at each primitive. Native
// functors use this where two products meet and no unique fused product exists
// in their source contract. KernelSpec's materializedSum authors the identical
// boundary. Other sums remain eligible for the artifact's normal FMA policy.
SD_HOST_DEVICE SD_INLINE float sd_add_materialized(float left, float right) {
#if defined(__CUDA_ARCH__)
  return __fadd_rn(left, right);
#elif defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__) && __GNUC__ >= 12
  // GCC's arithmetic boundary retains vectorization/register allocation; it
  // explicitly forbids contracting either producer with this consumer.
  return __builtin_assoc_barrier(left) + __builtin_assoc_barrier(right);
#else
  // Volatile operands are actual materializations on host compilers, including
  // FMA-capable targets; a named non-volatile local alone is not such a barrier.
  volatile float a = left;
  volatile float b = right;
  return a + b;
#endif
}

SD_HOST_DEVICE SD_INLINE double sd_add_materialized(double left, double right) {
#if defined(__CUDA_ARCH__)
  return __dadd_rn(left, right);
#elif defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__) && __GNUC__ >= 12
  return __builtin_assoc_barrier(left) + __builtin_assoc_barrier(right);
#else
  volatile double a = left;
  volatile double b = right;
  return a + b;
#endif
}

// Low-precision wrappers materialize in their overloaded arithmetic operators;
// retain their native result/promotion type rather than widening to an FMA.
// An integer sum wraps (sd_wrapping_add): there is no contraction to prevent,
// only a signed overflow to define.
template <typename A, typename B>
SD_HOST_DEVICE SD_INLINE auto sd_add_materialized(A left, B right) -> decltype(left + right) {
  using R = decltype(left + right);
  if constexpr (std::is_same<R, float>::value || std::is_same<R, double>::value)
    return sd_add_materialized(static_cast<R>(left), static_cast<R>(right));
  else
    return sd_wrapping_add(left, right);
}

}  // namespace math
}  // namespace sd

#endif  // LIBND4J_MATH_MATERIALIZEDARITHMETIC_H
