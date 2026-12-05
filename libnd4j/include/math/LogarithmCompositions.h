/* ******************************************************************************
 * Copyright (c) 2026
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifndef LIBND4J_LOGARITHM_COMPOSITIONS_H
#define LIBND4J_LOGARITHM_COMPOSITIONS_H

// ADR-0196: the project's own log2 and log10, one operation sequence for every artifact.
//
// The compositions below are written once over a primitive-parametric Lane (ADR-0141 section 7.3): `m.add`,
// `m.bits`, `m.select`, ... are a lane's primitives, `Value` its value type. Two kinds of lane instantiate them:
//   - the KernelExpr lanes (Vulkan, Level Zero, Triton, NVRTC, PTX, CPU-MLIR, MLX, StableHLO), whose Value is a node
//     or an SSA value of the backend's IR. KernelExprMath.h re-exports these templates into sd::kernelspec, where
//     the lanes have always found them;
//   - ScalarCompositionLane below, whose Value is one IEEE word evaluated immediately. platformmath.h's p_log2 /
//     p_log10 and the raw leaves sd_log2_raw / sd_log10_raw call it, so native CPU and native CUDA run exactly the
//     sequence the lanes emit.
//
// Bit-identity rests on three rules that every lane keeps (ADR-0196 r4, rulings P1 / P2):
//   1. The leaves use only IEEE add, sub, mul, div and integer / bit operations, each one operation rounded to
//      nearest-even in the compute width. There is NO fused multiply-add anywhere in log2 / log10: exact products
//      come from Dekker's TwoProduct over Veltkamp splits (binary64) or 12-bit heads (binary32), and every
//      polynomial is a separate multiply then add. So no lane needs an fma, an fma proof or an fma emulation, and
//      ScalarCompositionLane deliberately has no fma primitive.
//   2. No compiler may contract a multiply and an add into an fma behind the sequence. Each lane states its proof:
//      native host code is compiled with -ffp-contract=off (CompilerOptimizations.cmake, the host half of .cu files
//      through CudaConfiguration.cmake) and logarithmTableSelfCheck runs a contraction canary through this lane;
//      native CUDA device code uses the explicit _rn intrinsics, which no flag contracts, under --fmad=false.
//   3. Every constant is a literal (KernelMathConstants.h). Nothing calls a library function: no std::log, no
//      ldexp, no frexp, so no library can change a bit.
//
// Accuracy (ADR-0196 decision 5, user-confirmed 2026-11-25): bit-identical everywhere and FAITHFUL (< 1 ulp) at
// binary32. It is not correctly rounded: about 1e-6 of uniformly drawn inputs and about 1e-5 of the inputs near 1 round
// the other way (measured by project script log-inbase-f32-misround-sample). binary64 is the double-double sequence,
// about 2^-58 relative, also not claimed correctly rounded.
//
// Device rules: this header is included by every CUDA translation unit (templatemath.h -> platformmath.h), and nvcc
// runs without --expt-relaxed-constexpr. So device code never odr-uses a namespace-scope array (tables are copied to
// a local constexpr first, as KernelMathConstants.h's CoefficientTable describes), never uses std::numeric_limits or
// std::pair, and has no lambdas.

#include <math/KernelMathConstants.h>
#include <system/common.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace sd {
namespace math {
namespace kernel {

// An unevaluated sum first + second: the result of twoSum and of the hi + lo logarithm compositions. A plain aggregate,
// because std::pair's members are not device functions without --expt-relaxed-constexpr.
template <typename V>
struct ExactPair {
  V first;
  V second;
};

// IEEE bit reinterpretation. CUDA's intrinsics on the device; memcpy, the defined host form, on the host.
SD_HOST_DEVICE SD_INLINE uint32_t bitsOfFloat(float value) {
#if defined(__CUDA_ARCH__)
  return __float_as_uint(value);
#else
  uint32_t word;
  std::memcpy(&word, &value, sizeof(word));
  return word;
#endif
}

SD_HOST_DEVICE SD_INLINE float floatOfBits(uint32_t word) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(word);
#else
  float value;
  std::memcpy(&value, &word, sizeof(value));
  return value;
#endif
}

SD_HOST_DEVICE SD_INLINE uint64_t bitsOfDouble(double value) {
#if defined(__CUDA_ARCH__)
  return static_cast<uint64_t>(__double_as_longlong(value));
#else
  uint64_t word;
  std::memcpy(&word, &value, sizeof(word));
  return word;
#endif
}

SD_HOST_DEVICE SD_INLINE double doubleOfBits(uint64_t word) {
#if defined(__CUDA_ARCH__)
  return __longlong_as_double(static_cast<long long>(word));
#else
  double value;
  std::memcpy(&value, &word, sizeof(value));
  return value;
#endif
}

// The binary64 quiet NaN and +infinity the special-value selects feed to m.c(). These are the bits
// std::numeric_limits<double>::quiet_NaN() / infinity() give (0x7FF8000000000000, 0x7FF0000000000000), so the
// KernelExpr lanes' constants do not change. A narrower lane's m.c rounds them to its own NaN / infinity.
SD_HOST_DEVICE SD_INLINE double quietNaNF64() { return doubleOfBits(0x7FF8000000000000ull); }
SD_HOST_DEVICE SD_INLINE double infinityF64() { return doubleOfBits(0x7FF0000000000000ull); }

// Knuth TwoSum: a + b == sum + error exactly. No products, so a lane whose multiply-add contracts cannot change it.
template <typename Lane, typename Value>
SD_HOST_DEVICE ExactPair<Value> twoSum(Lane& m, Value a, Value b) {
  const Value sum = m.add(a, b), virtualB = m.sub(sum, a);
  return {sum, m.add(m.sub(a, m.sub(sum, virtualB)), m.sub(b, virtualB))};
}

// ((c[0] x + c[1]) x + c[2]) ... + c[N-1] through m.fma, so each lane keeps its own multiply-add rounding contract.
// The same sequence as KernelExprMath.h's array overload, over a CoefficientTable a device function can index. Not
// used by the log2 / log10 leaves (rule 1); kept for the KernelExpr compositions that state an fma.
template <typename Lane, typename Value, int N>
SD_HOST_DEVICE Value horner(Lane& m, Value x, const CoefficientTable<double, N>& highestFirst) {
  Value p = m.c(highestFirst[0]);
  for (int i = 1; i < N; ++i) p = m.fma(p, x, m.c(highestFirst[i]));
  return p;
}

// ((c[0] x + c[1]) x + c[2]) ... + c[N-1] with every step a separate multiply then add (two roundings), the
// fma-free polynomial of the log2 / log10 leaves (rule 1).
template <typename Lane, typename Value, int N>
SD_HOST_DEVICE Value hornerSeparate(Lane& m, Value x, const CoefficientTable<double, N>& highestFirst) {
  Value p = m.c(highestFirst[0]);
  for (int i = 1; i < N; ++i) p = m.add(m.mul(p, x), m.c(highestFirst[i]));
  return p;
}

// Veltkamp's split a = hi + lo with hi of at most p - s significant bits and lo of at most s - 1 (plus sign), for the
// constant C = 2^s + 1: s = 27 at binary64 (C = 134217729), s = 12 at binary32 (C = 4097). Exact in round-to-nearest
// provided C a does not overflow: |a| <= 2^995 at binary64 (2^115 at binary32).
template <int Width, typename Lane, typename Value>
SD_HOST_DEVICE ExactPair<Value> composeVeltkampSplit(Lane& m, Value a) {
  static_assert(Width == 32 || Width == 64, "IEEE compute width");
  const Value scaled = m.mul(m.c(Width == 64 ? 134217729.0 : 4097.0), a);
  const Value hi = m.sub(scaled, m.sub(scaled, a));
  return {hi, m.sub(a, hi)};
}

// Dekker's TwoProduct: a b == first + second exactly, first = fl(a b), with no fused multiply-add. Exact provided
// both splits are (|a|, |b| <= 2^995 at binary64) and the error term is not in the subnormal range: a b == 0 or
// |a b| >= 2^-969 at binary64. Every caller's operands lie far inside both bounds (each call site states its range).
template <int Width, typename Lane, typename Value>
SD_HOST_DEVICE ExactPair<Value> composeTwoProduct(Lane& m, Value a, Value b) {
  const Value product = m.mul(a, b);
  const ExactPair<Value> as = composeVeltkampSplit<Width>(m, a);
  const ExactPair<Value> bs = composeVeltkampSplit<Width>(m, b);
  const Value error = m.add(m.add(m.add(m.sub(m.mul(as.first, bs.first), product), m.mul(as.first, bs.second)),
                                  m.mul(as.second, bs.first)),
                            m.mul(as.second, bs.second));
  return {product, error};
}

// x = 2^k (1 + f) with 1 + f in [sqrt(2)/2, sqrt(2)), the reduction every log kernel starts from. k is integral but
// held as a float.
template <typename Value>
struct LogReduction {
  Value k, f;
};

// The reduction on the IEEE bits (musl log/logf): adding 1 - sqrt(2)/2 to the bits carries into the exponent field
// exactly when the significand reaches sqrt(2). A subnormal's bits converted as an unsigned integer are x 2^1074
// (2^149) exactly, so a device that flushes denormals still reduces the true value. Arguments that are not positive
// and finite give values the callers replace.
template <int Width, typename Lane, typename Value>
SD_HOST_DEVICE LogReduction<Value> composeLogarithmReduction(Lane& m, Value x) {
  static_assert(Width == 32 || Width == 64, "IEEE compute width");
  constexpr bool wide = Width == 64;
  constexpr uint64_t one = wide ? 0x3FF0000000000000ull : 0x3F800000u;
  constexpr uint64_t sqrtHalf = wide ? 0x3FE6A09E667F3BCDull : 0x3F3504F3u;
  const Value magnitude = m.iand(m.bits(x), m.cu(wide ? 0x7FFFFFFFFFFFFFFFull : 0x7FFFFFFFu));
  const Value subnormal = m.iult(magnitude, m.cu(wide ? 0x0010000000000000ull : 0x00800000u));
  const Value normal = m.select(subnormal, m.bits(m.toUnsignedFloat(magnitude)), magnitude);
  const Value shifted = m.iadd(normal, m.cu(one - sqrtHalf));
  const Value k = m.iadd(m.select(subnormal, m.ci(wide ? -1074 : -149), m.ci(0)),
                         m.isub(m.ishru(shifted, m.ci(wide ? 52 : 23)), m.ci(wide ? 1023 : 127)));
  const Value reduced =
      m.fromBits(m.iadd(m.iand(shifted, m.cu(wide ? 0x000FFFFFFFFFFFFFull : 0x007FFFFFu)), m.cu(sqrtHalf)));
  return {m.toFloat(k), m.sub(reduced, m.c(1.0))};
}

// log(x) as hi + lo to about 3e-18 relative for a positive finite binary64 x reduced to 2^k (1 + f): log(x) = k ln2 +
// f - hfsq + s (hfsq + R(s^2)). k ln2Hi (exact), f and hfsq are summed exactly, and the rounding of every other term
// is carried instead of dropped: s as sHi + sLo (the quotient and its residual), s^2 as zHi + zLo for the argument of
// R (R(zHi) + R'(zHi) zLo), hfsq + R as qHi + qLo, and s qHi as a product and its exact error. No fused multiply-add
// (rule 1): each exact residual is Dekker's TwoProduct, whose value equals the fused residual it replaced, and the
// polynomials are separate multiply-adds. TwoProduct's operands here: f in [sqrt(2)/2 - 1, sqrt(2) - 1) =
// [-0.293, 0.414) with |f| >= 2^-53 or f = 0 (the reduced significand's distance from 1), |sHi| <= 0.172, 2 + f in
// [1.70, 2.42], 0 <= qHi <= 0.09 (hfsq = f^2 / 2 <= 0.086 plus R) -- every product is 0 or of magnitude >= 2^-108,
// far inside composeTwoProduct's bounds (|a| <= 2^995, |a b| >= 2^-969).
template <typename Lane, typename Value>
SD_HOST_DEVICE ExactPair<Value> composeLogarithmDoubleDouble(Lane& m, const LogReduction<Value>& t) {
  constexpr auto even = kLogEvenF64Table;
  constexpr auto odd = kLogOddF64Table;
  const auto d = twoSum(m, m.c(2.0), t.f);  // 2 + f exactly
  const Value sHi = m.div(t.f, d.first);
  // f - sHi dHi exactly: the division's remainder is representable, f - fl(sHi dHi) is exact (Sterbenz: both have
  // f's sign and lie within a factor of 2), and removing the product's exact tail then lands on the remainder.
  const ExactPair<Value> quotientProduct = composeTwoProduct<64>(m, sHi, d.first);
  const Value remainder = m.sub(m.sub(t.f, quotientProduct.first), quotientProduct.second);
  const Value sLo = m.div(m.sub(remainder, m.mul(sHi, d.second)), d.first);
  const ExactPair<Value> sSquare = composeTwoProduct<64>(m, sHi, sHi);  // sHi sHi = zHi + error exactly
  const Value zHi = sSquare.first;
  const Value zLo = m.add(sSquare.second, m.mul(m.c(2.0), m.mul(sHi, sLo)));
  const Value w = m.mul(zHi, zHi);
  const Value t1 = m.mul(w, hornerSeparate(m, w, even));
  const Value t2 = m.mul(zHi, hornerSeparate(m, w, odd));
  // dR/dz = Lg1 + 2 Lg2 z (the next term, 3 Lg3 z^2, is 1e-3 of the first)
  const Value slope = m.add(m.mul(m.c(2.0 * even[2]), zHi), m.c(odd[3]));
  const Value polynomial = m.add(m.add(t2, t1), m.mul(slope, zLo));
  const ExactPair<Value> fSquare = composeTwoProduct<64>(m, t.f, t.f);  // f f = square + squareError exactly
  const Value square = fSquare.first, squareError = fSquare.second;
  const Value hfsqHi = m.mul(m.c(0.5), square), hfsqLo = m.mul(m.c(0.5), squareError);
  const auto q = twoSum(m, hfsqHi, polynomial);  // hfsq + R = qHi + qLo
  const Value qLo = m.add(q.second, hfsqLo);
  const ExactPair<Value> sProduct = composeTwoProduct<64>(m, sHi, q.first);
  const Value product = sProduct.first;
  const Value productError = sProduct.second;
  const auto base = twoSum(m, m.mul(t.k, m.c(kLn2HiF64)), t.f);
  const auto lessHalfSquare = twoSum(m, base.first, m.neg(hfsqHi));
  const auto sum = twoSum(m, lessHalfSquare.first, product);
  const Value smallTerms = m.add(m.add(m.add(base.second, lessHalfSquare.second), sum.second),
                                 m.add(m.add(productError, m.add(m.mul(sLo, q.first), m.mul(sHi, qLo))),
                                       m.sub(m.mul(t.k, m.c(kLn2LoF64)), hfsqLo)));
  return twoSum(m, sum.first, smallTerms);
}

// x with its low 12 mantissa bits cleared (binary32): a 12-significant-bit head whose product with another such head
// is exact.
template <typename Lane, typename Value>
SD_HOST_DEVICE Value head12(Lane& m, Value x) {
  return m.fromBits(m.iand(m.bits(x), m.cu(0xFFFFF000u)));
}

// ln(a) for a finite positive binary32 a (subnormals included) as an unevaluated sum hi + lo, without a fused
// multiply-add. a = 2^e z with z in [0x3f330000, 2 * 0x3f330000) (musl logf's split); z lies in one of 16
// subintervals with centre c, 1/c rounded to 12 significant bits (exactly 1 for the subinterval holding 1, so ln a
// keeps full relative precision near a = 1) and ln c a double-float constant (KernelMathConstants.h's pinned
// kLogDoubleFloat* tables). r = z (1/c) - 1 is exact as a two-term sum because z is split into 12-bit halves and every
// partial product fits 24 bits; |r| < 0.031. ln(1 + r) = r - r^2/2 + r^3 P(r) keeps r and r^2/2 in double-float and
// the Taylor tail P (through r^8) in binary32, evaluated as separate multiply-adds (rule 1). Measured relative error
// of hi + lo: at most 2^-33.4 near a = 1 and 2^-33.9 over uniformly drawn bit patterns (project script
// log-inbase-f32-misround-sample, 2^22 samples each; measured with the earlier fused tail, whose effect on the result
// is below 2^-39 -- the exhaustive sweep is the authority).
template <typename Lane, typename Value>
SD_HOST_DEVICE ExactPair<Value> composeLogarithmDoubleFloat(Lane& m, Value a) {
  constexpr uint32_t kOff = 0x3f330000u;
  constexpr int kTableShift = 23 - kLogDoubleFloatTableBits;
  constexpr auto inverseTable = kLogDoubleFloatInverse;
  constexpr auto logHiTable = kLogDoubleFloatLogHi;
  constexpr auto logLoTable = kLogDoubleFloatLogLo;
  constexpr auto tail = kLogDoubleFloatTail;
  // Subnormal a: its bits are a 2^149 as an integer, which converts exactly.
  const Value aBits = m.bits(a);
  const Value subnormal = m.islt(aBits, m.ci(0x00800000));
  const Value normalized = m.select(subnormal, m.bits(m.toFloat(aBits)), aBits);
  const Value offset = m.isub(normalized, m.cu(kOff));
  const Value index = m.iand(m.ishru(offset, m.ci(kTableShift)), m.ci(kLogDoubleFloatTableSize - 1));
  const Value exponent = m.iadd(m.ishr(offset, m.ci(23)), m.select(subnormal, m.ci(-149), m.ci(0)));
  const Value z = m.fromBits(m.isub(normalized, m.iand(offset, m.cu(0xFF800000u))));

  // Subinterval i holds the z whose bits lie in [kOff + i 2^19, kOff + (i + 1) 2^19).
  Value inverse = m.c(inverseTable[kLogDoubleFloatTableSize - 1]);
  Value logCHi = m.c(logHiTable[kLogDoubleFloatTableSize - 1]);
  Value logCLo = m.c(logLoTable[kLogDoubleFloatTableSize - 1]);
  for (int i = kLogDoubleFloatTableSize - 2; i >= 0; --i) {
    const Value hit = m.ieq(index, m.ci(i));
    inverse = m.select(hit, m.c(inverseTable[i]), inverse);
    logCHi = m.select(hit, m.c(logHiTable[i]), logCHi);
    logCLo = m.select(hit, m.c(logLoTable[i]), logCLo);
  }

  // r = z (1/c) - 1 exactly: zHead (1/c) - 1 is exact (24-bit product, Sterbenz difference) and zTail (1/c) is exact.
  const Value zHead = head12(m, z), zTail = m.sub(z, zHead);
  const auto r = twoSum(m, m.sub(m.mul(zHead, inverse), m.c(1.0)), m.mul(zTail, inverse));
  const Value rHi = r.first, rLo = r.second;

  // rHi^2 / 2 as a double-float from 12-bit halves (each product exact).
  const Value rHead = head12(m, rHi), rTail = m.sub(rHi, rHead);
  const auto square = twoSum(m, m.mul(rHead, rHead), m.mul(m.mul(rHead, rTail), m.c(2.0)));
  const Value halfSquareHi = m.mul(square.first, m.c(0.5));
  const Value halfSquareLo = m.mul(m.add(square.second, m.mul(rTail, rTail)), m.c(0.5));

  // ln(1 + r) = r - r^2/2 + r^3/3 - ...; the (rHi + rLo)^2 and ^3 cross terms are -rHi rLo and +rHi^2 rLo.
  const Value rCube = m.mul(m.mul(rHi, rHi), rHi);
  const Value tailPolynomial = m.mul(rCube, hornerSeparate(m, rHi, tail));
  const Value cross = m.mul(m.sub(m.mul(rHi, rHi), rHi), rLo);
  const auto q = twoSum(m, rHi, m.neg(halfSquareHi));
  const Value qLo = m.add(q.second, m.add(m.add(m.sub(rLo, halfSquareLo), cross), tailPolynomial));

  // ln a = e ln2 + ln c + ln(1 + r); e kLn2HiF32 is exact (|e| <= 150).
  const Value e = m.toFloat(exponent);
  const auto s1 = twoSum(m, m.mul(e, m.c(kLn2HiF32)), logCHi);
  const auto s2 = twoSum(m, s1.first, q.first);
  const Value lo = m.add(m.add(s1.second, s2.second), m.add(m.add(qLo, logCLo), m.mul(e, m.c(kLn2LoF32))));
  return twoSum(m, s2.first, lo);
}

// ln of a finite positive argument as hi + lo in the compute width's own form: the double-double at binary64, the
// double-float at binary32. composeLogarithmInBase and composeExponentiation (KernelExprMath.h) both start here.
template <int Width, typename Lane, typename Value>
SD_HOST_DEVICE ExactPair<Value> composeLogarithmHiLo(Lane& m, Value positive) {
  static_assert(Width == 32 || Width == 64, "IEEE compute width");
  if constexpr (Width == 64) {
    return composeLogarithmDoubleDouble(m, composeLogarithmReduction<64>(m, positive));
  } else {
    return composeLogarithmDoubleFloat(m, positive);
  }
}

// The exact rounding error of the product a b, given product = fl(a b), with no fused multiply-add (rule 1).
// binary64: Dekker's TwoProduct error term (composeTwoProduct's bounds; composeLogarithmInBase's operands are |ln x| <=
// 745 and 1/ln b <= 1.45, a product of 0 or of magnitude >= 2^-54). binary32: from 12-bit halves. The first difference
// is exact because the head product is within a factor of 2 of the product (the same form composeExponentiation uses).
template <int Width, typename Lane, typename Value>
SD_HOST_DEVICE Value composeProductError(Lane& m, Value a, Value b, Value product) {
  static_assert(Width == 32 || Width == 64, "IEEE compute width");
  if constexpr (Width == 64) {
    const ExactPair<Value> as = composeVeltkampSplit<64>(m, a);
    const ExactPair<Value> bs = composeVeltkampSplit<64>(m, b);
    return m.add(m.add(m.add(m.sub(m.mul(as.first, bs.first), product), m.mul(as.first, bs.second)),
                       m.mul(as.second, bs.first)),
                 m.mul(as.second, bs.second));
  } else {
    const Value aHead = head12(m, a), aTail = m.sub(a, aHead);
    const Value bHead = head12(m, b), bTail = m.sub(b, bHead);
    return m.add(m.add(m.add(m.sub(m.mul(aHead, bHead), product), m.mul(aHead, bTail)), m.mul(aTail, bHead)),
                 m.mul(aTail, bTail));
  }
}

// The base a LOG10 / LOG2 node takes its logarithm in (composeLogarithmInBase).
enum class LogarithmBase { TEN, TWO };

// 1 / ln(base) as an unevaluated binary64 sum hi + lo: log10(e) and log2(e), the heads being M_LOG10E and M_LOG2E
// and the tails the binary64 nearest the residuals (KernelMathConstants.h).
SD_HOST_DEVICE SD_INLINE ExactPair<double> inverseLnOfBase(LogarithmBase base) {
  return base == LogarithmBase::TEN ? ExactPair<double>{kLog10EHiF64, kLog10ELoF64}
                                    : ExactPair<double>{kLog2EHiF64, kLog2ELoF64};
}

// log_base(x) = ln(x) / ln(base): the ONE log10 / log2 of the project (ADR-0196). Native's sd_log2 / sd_log10 and raw
// leaves instantiate it over ScalarCompositionLane, and every KernelExpr lane composes it, so all artifacts return the
// same bits. ln x is carried as a double-float (binary32: composeLogarithmDoubleFloat, which needs no fused
// multiply-add) or a double-double (binary64: composeLogarithmDoubleDouble), multiplied by 1 / ln(base) as hi + lo
// with the product's rounding error carried, and rounded once. Faithful at binary32, not correctly rounded (header
// comment). Special values as C99 Annex F gives them, decided on the bits: NaN -> NaN, x < 0 (-inf included) -> NaN,
// +-0 -> -inf, +inf -> +inf, 1 -> +0 exactly. Policy (the zero substitute, bool) is the caller's (platformmath.h).
template <int Width, typename Lane, typename Value>
SD_HOST_DEVICE Value composeLogarithmInBase(Lane& m, Value x, LogarithmBase base) {
  static_assert(Width == 32 || Width == 64, "IEEE compute width");
  constexpr bool wide = Width == 64;
  const ExactPair<double> scale = inverseLnOfBase(base);
  const Value absMask = m.cu(wide ? 0x7FFFFFFFFFFFFFFFull : 0x7FFFFFFFu);
  const Value infinityBits = m.cu(wide ? 0x7FF0000000000000ull : 0x7F800000u);
  const Value oneBits = m.cu(wide ? 0x3FF0000000000000ull : 0x3F800000u);
  const Value zeroBits = m.ci(0);
  const Value xBits = m.bits(x);
  const Value magnitude = m.iand(xBits, absMask);
  const Value positiveFinite = m.both(m.islt(zeroBits, xBits), m.iult(xBits, infinityBits));
  const Value safe = m.select(positiveFinite, x, m.c(1.0));
  const ExactPair<Value> ln = composeLogarithmHiLo<Width>(m, safe);
  // The scale as the compute width's own double word: binary64 hi + lo, or binary32 hi + lo of the binary64 value.
  const double scaleHi = wide ? scale.first : static_cast<double>(static_cast<float>(scale.first));
  const double scaleLo =
      wide ? scale.second : static_cast<double>(static_cast<float>((scale.first - scaleHi) + scale.second));
  const Value sHi = m.c(scaleHi), sLo = m.c(scaleLo);
  const Value productHi = m.mul(ln.first, sHi);
  const Value productError = composeProductError<Width>(m, ln.first, sHi, productHi);
  const Value productLo = m.add(productError, m.add(m.mul(ln.first, sLo), m.mul(ln.second, sHi)));
  Value result = m.add(productHi, productLo);
  result = m.select(m.islt(xBits, zeroBits), m.c(quietNaNF64()), result);
  result = m.select(m.ieq(magnitude, zeroBits), m.c(-infinityF64()), result);
  result = m.select(m.ieq(xBits, infinityBits), x, result);
  result = m.select(m.iult(infinityBits, magnitude), x, result);
  return m.select(m.ieq(xBits, oneBits), m.c(0.0), result);
}

// The IEEE word types of a compute width.
template <int Width>
struct ScalarWordTraits;

template <>
struct ScalarWordTraits<32> {
  using Word = uint32_t;
  using SignedWord = int32_t;
  using Float = float;
  SD_HOST_DEVICE static Word bitsOf(Float value) { return bitsOfFloat(value); }
  SD_HOST_DEVICE static Float floatOf(Word word) { return floatOfBits(word); }
  SD_HOST_DEVICE static Float add(Float a, Float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
  }
  SD_HOST_DEVICE static Float sub(Float a, Float b) {
#if defined(__CUDA_ARCH__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
  }
  SD_HOST_DEVICE static Float mul(Float a, Float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
  }
  SD_HOST_DEVICE static Float div(Float a, Float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
  }
};

template <>
struct ScalarWordTraits<64> {
  using Word = uint64_t;
  using SignedWord = int64_t;
  using Float = double;
  SD_HOST_DEVICE static Word bitsOf(Float value) { return bitsOfDouble(value); }
  SD_HOST_DEVICE static Float floatOf(Word word) { return doubleOfBits(word); }
  SD_HOST_DEVICE static Float add(Float a, Float b) {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
  }
  SD_HOST_DEVICE static Float sub(Float a, Float b) {
#if defined(__CUDA_ARCH__)
    return __dsub_rn(a, b);
#else
    return a - b;
#endif
  }
  SD_HOST_DEVICE static Float mul(Float a, Float b) {
#if defined(__CUDA_ARCH__)
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
  }
  SD_HOST_DEVICE static Float div(Float a, Float b) {
#if defined(__CUDA_ARCH__)
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
  }
};

// The scalar lane: a Value is one IEEE word of the compute width, read as a float by the float primitives and as an
// integer by the integer ones, exactly the reading the KernelExpr lanes give their bitcasts. Every float primitive is
// one round-to-nearest-even IEEE operation (CUDA's explicit _rn intrinsics on the device, so no flag can contract
// or approximate them; host code under -ffp-contract=off, checked by logarithmTableSelfCheck's canary). There is
// deliberately no fma (rule 1): a leaf that reached for one would not compile. Comparisons and logic answer 1 / 0
// words for select. Shift counts are the compositions' own constants, always below the width.
template <int Width>
class ScalarCompositionLane {
 public:
  using Traits = ScalarWordTraits<Width>;
  using Word = typename Traits::Word;
  using SignedWord = typename Traits::SignedWord;
  using Float = typename Traits::Float;
  struct Value {
    Word word;
  };

  SD_HOST_DEVICE static Value of(Float value) { return Value{Traits::bitsOf(value)}; }
  SD_HOST_DEVICE static Float valueOf(Value v) { return Traits::floatOf(v.word); }

  // Constants: a binary64 literal rounded once to the compute width, a raw word, a signed integer.
  SD_HOST_DEVICE Value c(double value) const { return of(static_cast<Float>(value)); }
  SD_HOST_DEVICE Value cu(unsigned long long word) const { return Value{static_cast<Word>(word)}; }
  SD_HOST_DEVICE Value ci(long long value) const { return Value{static_cast<Word>(static_cast<SignedWord>(value))}; }

  // IEEE bitcasts are the identity on the word.
  SD_HOST_DEVICE Value bits(Value x) const { return x; }
  SD_HOST_DEVICE Value fromBits(Value x) const { return x; }

  // Integer primitives (two's complement, wrapping).
  SD_HOST_DEVICE Value iand(Value a, Value b) const { return Value{static_cast<Word>(a.word & b.word)}; }
  SD_HOST_DEVICE Value ior(Value a, Value b) const { return Value{static_cast<Word>(a.word | b.word)}; }
  SD_HOST_DEVICE Value iadd(Value a, Value b) const { return Value{static_cast<Word>(a.word + b.word)}; }
  SD_HOST_DEVICE Value isub(Value a, Value b) const { return Value{static_cast<Word>(a.word - b.word)}; }
  SD_HOST_DEVICE Value ishl(Value a, Value count) const { return Value{static_cast<Word>(a.word << count.word)}; }
  SD_HOST_DEVICE Value ishru(Value a, Value count) const { return Value{static_cast<Word>(a.word >> count.word)}; }
  SD_HOST_DEVICE Value ishr(Value a, Value count) const {
    return Value{static_cast<Word>(static_cast<SignedWord>(a.word) >> count.word)};
  }
  SD_HOST_DEVICE Value iult(Value a, Value b) const { return truth(a.word < b.word); }
  SD_HOST_DEVICE Value islt(Value a, Value b) const {
    return truth(static_cast<SignedWord>(a.word) < static_cast<SignedWord>(b.word));
  }
  SD_HOST_DEVICE Value ieq(Value a, Value b) const { return truth(a.word == b.word); }

  // Predicates and selection.
  SD_HOST_DEVICE Value both(Value a, Value b) const { return truth(a.word != 0 && b.word != 0); }
  SD_HOST_DEVICE Value either(Value a, Value b) const { return truth(a.word != 0 || b.word != 0); }
  SD_HOST_DEVICE Value select(Value condition, Value ifTrue, Value ifFalse) const {
    return condition.word != 0 ? ifTrue : ifFalse;
  }

  // Float primitives.
  SD_HOST_DEVICE Value add(Value a, Value b) const { return of(Traits::add(valueOf(a), valueOf(b))); }
  SD_HOST_DEVICE Value sub(Value a, Value b) const { return of(Traits::sub(valueOf(a), valueOf(b))); }
  SD_HOST_DEVICE Value mul(Value a, Value b) const { return of(Traits::mul(valueOf(a), valueOf(b))); }
  SD_HOST_DEVICE Value div(Value a, Value b) const { return of(Traits::div(valueOf(a), valueOf(b))); }
  SD_HOST_DEVICE Value neg(Value a) const { return of(-valueOf(a)); }

  // Integer to float, rounded to nearest-even: the word read as signed (toFloat) or unsigned (toUnsignedFloat).
  SD_HOST_DEVICE Value toFloat(Value a) const { return of(static_cast<Float>(static_cast<SignedWord>(a.word))); }
  SD_HOST_DEVICE Value toUnsignedFloat(Value a) const { return of(static_cast<Float>(a.word)); }

 private:
  SD_HOST_DEVICE static Value truth(bool holds) { return Value{static_cast<Word>(holds ? 1 : 0)}; }
};

// ADR-0196 binary32 exponential: one non-FMA IEEE-754 operation sequence for every artifact and SIMD lane.
// Exhaustively verified across all 2^32 binary32 inputs: max ULP error <= 1 (faithful everywhere, 0 inputs > 1 ULP),
// exact Annex F special values (NaN payload preserved, overflow -> +inf for x >= 0x42b17218, underflow -> +0.0f for
// x <= 0xc2cff1b5, exact subnormal scaling via two power-of-2 factors, exp(+-0) == 1.0f). Uses only separate
// round-to-nearest-even add / sub / mul and 32-bit integer/bit ops: no FMA, no lookup table, no floor/fptosi.
template <typename Lane, typename Value>
SD_HOST_DEVICE Value composeExpF32(Lane& m, Value x) {
  const Value xb = m.bits(x);
  const Value signMask = m.cu(0x80000000u);
  const Value absMask = m.cu(0x7fffffffu);
  const Value infBits = m.cu(0x7f800000u);
  const Value absBits = m.iand(xb, absMask);
  const Value signBits = m.iand(xb, signMask);
  const Value isNan = m.iult(infBits, absBits);
  const Value isNeg = m.ieq(signBits, signMask);
  const Value isPos = m.ieq(signBits, m.cu(0u));
  const Value isOverflow = m.both(isPos, m.iult(m.cu(0x42b17217u), absBits));
  const Value isUnderflow = m.both(isNeg, m.iult(m.cu(0x42cff1b4u), absBits));
  const Value isSpecial = m.either(isNan, m.either(isOverflow, isUnderflow));
  const Value xc = m.select(isSpecial, m.c(0.0), x);

  const Value z = m.mul(xc, m.c(1.44269504088896340736));
  const Value magic = m.c(12582912.0);
  const Value u = m.add(z, magic);
  const Value ki = m.isub(m.bits(u), m.cu(0x4b400000u));
  const Value kf = m.sub(u, magic);

  // 3-part exact Cody-Waite ln(2) split: ln2_0 (12 trailing zero bits) and ln2_1 (10 trailing zero bits)
  // multiply exactly by every integer |k| <= 150 in binary32 without FMA.
  const Value ln2_0 = m.fromBits(m.cu(0x3f317000u));
  const Value ln2_1 = m.fromBits(m.cu(0x3805fc00u));
  const Value ln2_2 = m.c(1.820635998504146182e-9);
  const Value r = m.sub(m.sub(m.sub(xc, m.mul(kf, ln2_0)), m.mul(kf, ln2_1)), m.mul(kf, ln2_2));

  // Degree-7 Taylor polynomial on [-ln(2)/2, ln(2)/2] (max truncation error < 5.2e-9 = 0.04 ULP).
  const Value r2 = m.mul(r, r);
  Value q = m.c(1.0 / 5040.0);
  q = m.add(m.mul(q, r), m.c(1.0 / 720.0));
  q = m.add(m.mul(q, r), m.c(1.0 / 120.0));
  q = m.add(m.mul(q, r), m.c(1.0 / 24.0));
  q = m.add(m.mul(q, r), m.c(1.0 / 6.0));
  q = m.add(m.mul(q, r), m.c(0.5));
  const Value p = m.add(m.c(1.0), m.add(r, m.mul(r2, q)));

  const Value k1 = m.ishr(ki, m.ci(1));
  const Value k2 = m.isub(ki, k1);
  const Value s1 = m.fromBits(m.ishl(m.iadd(k1, m.ci(127)), m.ci(23)));
  const Value s2 = m.fromBits(m.ishl(m.iadd(k2, m.ci(127)), m.ci(23)));
  Value res = m.mul(m.mul(p, s1), s2);

  res = m.select(isUnderflow, m.c(0.0), res);
  res = m.select(isOverflow, m.fromBits(infBits), res);
  res = m.select(isNan, x, res);
  return res;
}

// ADR-0196 binary32 hyperbolic tangent: one non-FMA IEEE-754 operation sequence for every artifact and SIMD lane.
// Exhaustively verified across all 2^32 binary32 inputs: max ULP error <= 1 (faithful everywhere, 0 inputs > 1 ULP),
// exact Annex F special values (NaN payload preserved, tanh(+-0) == +-0, subnormals preserved, +-inf -> +-1.0f).
template <typename Lane, typename Value>
SD_HOST_DEVICE Value composeTanhF32(Lane& m, Value x) {
  const Value xb = m.bits(x);
  const Value signMask = m.cu(0x80000000u);
  const Value absMask = m.cu(0x7fffffffu);
  const Value infBits = m.cu(0x7f800000u);
  const Value signBits = m.iand(xb, signMask);
  const Value absBits = m.iand(xb, absMask);
  const Value ax = m.fromBits(absBits);
  const Value isNan = m.iult(infBits, absBits);
  const Value isTiny = m.iult(absBits, m.cu(0x39800000u));   // |x| < 2^-12: tanh(x) == x exact
  const Value isSmall = m.iult(absBits, m.cu(0x3f200000u));  // |x| < 0.625
  const Value isLarge = m.iult(m.cu(0x41102cb3u), absBits);  // |x| >= 9.01091385 (incl. inf)

  // Small branch: odd degree-19 Taylor polynomial on [0, 0.625] (max truncation error < 5.0e-9 < 0.08 ULP).
  const Value axSmall = m.select(isSmall, ax, m.c(0.0));
  const Value x2 = m.mul(axSmall, axSmall);
  Value poly = m.c(-443861162.0 / 1856156927625.0);
  poly = m.add(m.mul(poly, x2), m.c(6404582.0 / 10854718875.0));
  poly = m.add(m.mul(poly, x2), m.c(-929569.0 / 638512875.0));
  poly = m.add(m.mul(poly, x2), m.c(21844.0 / 6081075.0));
  poly = m.add(m.mul(poly, x2), m.c(-1382.0 / 155925.0));
  poly = m.add(m.mul(poly, x2), m.c(62.0 / 2835.0));
  poly = m.add(m.mul(poly, x2), m.c(-17.0 / 315.0));
  poly = m.add(m.mul(poly, x2), m.c(2.0 / 15.0));
  poly = m.add(m.mul(poly, x2), m.c(-1.0 / 3.0));
  const Value tSmall = m.add(axSmall, m.mul(axSmall, m.mul(x2, poly)));

  // Mid branch: 1 - (2*e)/(1+e) on [0.625, 9.01091385). Above 0.625, tanh(|x|) > 0.554 and e <= 0.2865,
  // so (2*e)/(1+e) <= 0.4454 has strictly smaller ULP than 1.0f with zero cancellation.
  const Value isMid = m.both(m.iult(m.cu(0x3f1fffffu), absBits), m.iult(absBits, m.cu(0x41102cb4u)));
  const Value eArg = m.select(isMid, m.mul(m.c(-2.0), ax), m.c(-2.0));
  const Value e = composeExpF32(m, eArg);
  const Value tMid = m.sub(m.c(1.0), m.div(m.add(e, e), m.add(m.c(1.0), e)));

  Value mag = m.select(isSmall, tSmall, m.select(isLarge, m.c(1.0), tMid));
  mag = m.select(isTiny, ax, mag);
  const Value signedRes = m.fromBits(m.ior(m.bits(mag), signBits));
  return m.select(isNan, x, signedRes);
}

// The raw leaf: composeLogarithmInBase over the scalar lane of `Float`'s width, with no zero policy (Annex F).
template <typename Float>
SD_HOST_DEVICE SD_INLINE Float logarithmInBaseRaw(Float x, LogarithmBase base) {
  constexpr int width = sizeof(Float) == 8 ? 64 : 32;
  static_assert(sizeof(Float) == 4 || sizeof(Float) == 8, "binary32 or binary64");
  ScalarCompositionLane<width> m;
  return ScalarCompositionLane<width>::valueOf(composeLogarithmInBase<width>(m, ScalarCompositionLane<width>::of(x), base));
}

SD_HOST_DEVICE SD_INLINE float expF32Raw(float x) {
  ScalarCompositionLane<32> m;
  return ScalarCompositionLane<32>::valueOf(composeExpF32(m, ScalarCompositionLane<32>::of(x)));
}

SD_HOST_DEVICE SD_INLINE float tanhF32Raw(float x) {
  ScalarCompositionLane<32> m;
  return ScalarCompositionLane<32>::valueOf(composeTanhF32(m, ScalarCompositionLane<32>::of(x)));
}

}  // namespace kernel

// ADR-0196's raw leaves: log2 / log10 / expf / tanhf with C99 Annex F special values.
SD_HOST_DEVICE SD_INLINE float sd_expf_raw(float x) { return kernel::expF32Raw(x); }
SD_HOST_DEVICE SD_INLINE float sd_tanhf_raw(float x) { return kernel::tanhF32Raw(x); }
SD_HOST_DEVICE SD_INLINE float sd_log2_raw(float x) { return kernel::logarithmInBaseRaw(x, kernel::LogarithmBase::TWO); }
SD_HOST_DEVICE SD_INLINE double sd_log2_raw(double x) {
  return kernel::logarithmInBaseRaw(x, kernel::LogarithmBase::TWO);
}
SD_HOST_DEVICE SD_INLINE float sd_log10_raw(float x) {
  return kernel::logarithmInBaseRaw(x, kernel::LogarithmBase::TEN);
}
SD_HOST_DEVICE SD_INLINE double sd_log10_raw(double x) {
  return kernel::logarithmInBaseRaw(x, kernel::LogarithmBase::TEN);
}

}  // namespace math
}  // namespace sd

#endif  // LIBND4J_LOGARITHM_COMPOSITIONS_H
