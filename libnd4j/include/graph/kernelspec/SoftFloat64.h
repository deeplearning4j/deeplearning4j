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

#ifndef LIBND4J_KERNELSPEC_SOFTFLOAT64_H
#define LIBND4J_KERNELSPEC_SOFTFLOAT64_H

// Exact IEEE-754 binary64 on integer words: the ONE definition (ADR-0184, ADR-0160 amendment).
//
// A device with no f64 execution unit (a Level Zero tier below Xe-HPC, a Vulkan device without shaderFloat64, a TPU,
// Apple's Metal) still has to compute every DOUBLE value a program carries, and it computes it EXACTLY: never narrowed
// to FLOAT32 (a narrowed DOUBLE differs from native by a whole binary32 rounding per operation, which is the one thing
// bit-exact parity cannot allow), and never as a double-float pair (two f32 are not binary64: a 48-bit significand,
// FLOAT32's exponent range, no binary64 rounding). A DOUBLE value is its IEEE bit pattern, one 64-bit word, and every
// operation on it is integer arithmetic that returns the bits the hardware instruction would, round to nearest even,
// for every operand including subnormals, signed zeros, infinities and NaNs. No float instruction executes for a
// DOUBLE value, so the device's float controls (subnormal flushing, NaN folding, contraction) cannot change a result.
//
// This header holds the algorithms and nothing else. A lane supplies the PRIMITIVES it computes 64-bit words with
// (Prims below) -- the MLIR lanes bind them to arith ops (graph/vulkan/VulkanSoftFloat64.cpp, shared with the Level
// Zero chip), the StableHLO lane to stablehlo ops on ui64 tensors, the MLX lane to mlx operations on uint64 arrays,
// and the catalog self-check (DeviceTypeLegalization.cpp) to plain uint64_t -- so every lane lowers through the same
// algorithm and no lane keeps a transcription of it.
//
// Prims requirements (every operation is total: no shift amount or operand may be undefined for the values the
// algorithms below pass):
//   Value                    one type for 64-bit words AND booleans (a lane that types them apart tracks it inside
//                            Value); default-constructible and copyable
//   c(uint64_t)              a 64-bit word constant;  bConst(bool)  a boolean constant
//   Add Sub Mul And Or Xor   wrapping 64-bit word arithmetic and bit operations
//   Shl Shru Shrs            shift a word by an amount in [0, 63]: left, logical right, arithmetic right
//   Eq Ne Ult Ugt Uge       unsigned comparisons (word, word) -> boolean;  Slt Sle Sgt Sge  signed ones
//   Sel(cond, t, f)          select between two words (or two booleans) by a boolean
//   bAnd bOr bNot            boolean logic
//   loop(trips, inits, body) a counted loop of `trips` rounds carrying words: `body` maps the carried words to the
//                            next ones (an scf.for, a stablehlo.while, or `unrolledLoop`)
//
// Algorithms (W = a 64-bit word, "jam" = OR the shifted-out bits into bit 0, the sticky bit):
//   unpack        sign, biased exponent and a 53-bit significand with bit 52 set; a subnormal is normalized by a
//                 binary-search leading-zero count, so the exponent is an ordinary signed integer that may go below 1.
//   round/pack    the one rounding step. The value is sig / 2^62 * 2^(e - bias) with 2^62 <= sig < 2^63, the 10 bits
//                 below the 53 kept ones being guard, round and sticky. A result below the normal range is first
//                 right-shifted with jam by 1 - e (a shift of 64 or more leaves only the sticky bit), round to nearest
//                 even is one compare, and the packed pattern is (e - 1) * 2^52 + significand, so a carry out of the
//                 significand increments the exponent and an overflow to the all-ones exponent is an infinity with no
//                 special case. The same routine, parameterized by the fraction width, rounds to binary32/16/bf16.
//   add, sub      operands ordered by magnitude, the smaller shifted right with jam by the exponent difference, then
//                 a 64-bit add (carry: shift right 1 with jam) or subtract (cancellation: normalize by the
//                 leading-zero count). Exact zero from cancellation is +0 (round to nearest).
//   mul           the exact 106-bit product from four 32x32 -> 64 partial products, its top 64 bits with the rest
//                 jammed, one normalizing shift.
//   div           restoring long division of the two significands, one quotient bit per round for 63 rounds, the
//                 final remainder being the sticky bit: correctly rounded.
//   sqrt          the digit-by-digit square root over 56 result bits, the final remainder being the sticky bit:
//                 correctly rounded. rsqrt is 1 / sqrt in the two roundings C's 1.0 / sqrt(x) has.
//   fma           the exact product as a 128-bit (hi, lo) pair with its leading bit at bit 126, the addend aligned
//                 into the same 128-bit window (right shift with jam), a 128-bit add or subtract, one rounding.
//   compare       every predicate from the sign-magnitude bit patterns (ordered/unordered, NaN, +0 == -0).
//   maxMin        maximum/minimum (NaN propagating) and maxnum/minnum (NaN skipping), -0 < +0.
//   roundIntegral floor / ceil / round (half away from zero) / roundeven / trunc: integer masks over the fraction bits.
//   extend, narrow   f16 / bf16 / f32 -> f64 (exact; a subnormal source is normalized, a NaN is quieted) and
//                 f64 -> f32 / f16 / bf16 (the round/pack routine at the narrow format).
//   fromInteger, toInteger   sitofp / uitofp (round to nearest even above 2^53) and fptosi / fptoui (truncation toward
//                 zero; NaN is 0; an out-of-range value saturates).
//
// NaN results. An operation producing a NaN from non-NaN operands (inf - inf, 0 * inf, 0 / 0, sqrt of a negative) gives
// the positive quiet NaN 0x7FF8000000000000; a NaN operand is returned quieted (payload kept), the first NaN operand
// first, as x86 and the GPU hardware do. IEEE leaves the payload and sign unspecified; every consumer in the lanes
// tests isNaN, never a payload.

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <vector>

namespace sd {
namespace kernelspec {

// The word of a binary format: its fraction width and exponent field width.
struct SoftFloatFormat {
  int fraction;
  int exponent;
  int bias() const { return (1 << (exponent - 1)) - 1; }
  uint64_t maxExponent() const { return (1ULL << exponent) - 1ULL; }
  int width() const { return 1 + exponent + fraction; }
  uint64_t signBit() const { return 1ULL << (fraction + exponent); }
  uint64_t magnitude() const { return signBit() - 1ULL; }
  uint64_t infBits() const { return maxExponent() << fraction; }
  uint64_t quietBit() const { return 1ULL << (fraction - 1); }
  uint64_t quietNaN() const { return infBits() | quietBit(); }
  uint64_t oneBits() const { return static_cast<uint64_t>(bias()) << fraction; }
  bool isBinary64() const { return fraction == 52 && exponent == 11; }
};

inline constexpr SoftFloatFormat kSoftF64{52, 11};
inline constexpr SoftFloatFormat kSoftF32{23, 8};
inline constexpr SoftFloatFormat kSoftF16{10, 5};
inline constexpr SoftFloatFormat kSoftBF16{7, 8};

// How roundIntegral rounds: toward zero, down, up, half away from zero, half to even.
enum class SoftFloatRounding { TRUNC, FLOOR, CEIL, ROUND_AWAY, ROUND_EVEN };

// The 16 floating-point comparison predicates (arith.cmpf's), on bit patterns.
enum class SoftFloatPredicate {
  AlwaysFalse,
  OEQ,
  OGT,
  OGE,
  OLT,
  OLE,
  ONE,
  ORD,
  UEQ,
  UGT,
  UGE,
  ULT,
  ULE,
  UNE,
  UNO,
  AlwaysTrue
};

// A counted loop realized by repeating its body `trips` times: the `loop` primitive of a lane with no loop
// construct of its own (the catalog self-check, the MLX lane).
template <typename V>
std::vector<V> unrolledLoop(int64_t trips, const std::vector<V>& inits,
                            const std::function<std::vector<V>(const std::vector<V>&)>& body) {
  std::vector<V> carried = inits;
  for (int64_t round = 0; round < trips; ++round) carried = body(carried);
  return carried;
}

// All binary64 arithmetic at one insertion point. Every value it takes and returns is a word (a 64-bit bit pattern,
// or a narrower format's zero-extended into one) or a boolean.
template <typename Prims>
class SoftFloat64 : public Prims {
 public:
  using V = typename Prims::Value;
  using Format = SoftFloatFormat;
  using Predicate = SoftFloatPredicate;
  using Rounding = SoftFloatRounding;

  struct Wide {
    V hi;
    V lo;
  };

  struct Unpacked {
    V bits, signBit, exp, sig, isNaN, isInf, isZero;
  };

  using Prims::Prims;
  using Prims::c;
  using Prims::bConst;
  using Prims::Add;
  using Prims::Sub;
  using Prims::Mul;
  using Prims::And;
  using Prims::Or;
  using Prims::Xor;
  using Prims::Shl;
  using Prims::Shru;
  using Prims::Shrs;
  using Prims::Eq;
  using Prims::Ne;
  using Prims::Ult;
  using Prims::Ugt;
  using Prims::Uge;
  using Prims::Slt;
  using Prims::Sle;
  using Prims::Sgt;
  using Prims::Sge;
  using Prims::Sel;
  using Prims::bAnd;
  using Prims::bOr;
  using Prims::bNot;
  using Prims::loop;

  // IEEE binary64 field layout
  static constexpr uint64_t kSignBit = 0x8000000000000000ULL;
  static constexpr uint64_t kMagnitude = 0x7FFFFFFFFFFFFFFFULL;
  static constexpr uint64_t kInfBits = 0x7FF0000000000000ULL;
  static constexpr uint64_t kFracMask = 0x000FFFFFFFFFFFFFULL;
  static constexpr uint64_t kHiddenBit = 0x0010000000000000ULL;
  static constexpr uint64_t kQuietBit = 0x0008000000000000ULL;
  static constexpr uint64_t kQuietNaN = 0x7FF8000000000000ULL;
  static constexpr uint64_t kOneBits = 0x3FF0000000000000ULL;

  // a boolean as the word 0 / 1
  V Bit(V cond) { return Sel(cond, c(1), c(0)); }
  V quiet(V nanBits) { return Or(nanBits, c(kQuietBit)); }

  // ── word helpers ──────────────────────────────────────────────────────────────────────────────────────────────

  // Number of leading zero bits of a 64-bit word (64 for zero): a binary search, the one count every width of
  // normalization below uses.
  V clz64(V x) {
    V n = c(0);
    V v = x;
    for (int s : {32, 16, 8, 4, 2, 1}) {
      V topMask = c(~0ULL << (64 - s));
      V zeroTop = Eq(And(v, topMask), c(0));
      n = Sel(zeroTop, Add(n, c(static_cast<uint64_t>(s))), n);
      v = Sel(zeroTop, Shl(v, c(static_cast<uint64_t>(s))), v);
    }
    return Sel(Eq(x, c(0)), c(64), n);
  }

  // x >> s with every shifted-out bit OR-ed into bit 0 (the sticky bit); s is any unsigned amount, 64 and more leave
  // only the sticky bit.
  V shrJam(V x, V s) {
    V isZero = Eq(s, c(0));
    V isBig = Ugt(s, c(63));
    V safe = Sel(isBig, c(1), Sel(isZero, c(1), s));
    V shifted = Shru(x, safe);
    V lost = Ne(Shl(x, Sub(c(64), safe)), c(0));
    V normal = Or(shifted, Bit(lost));
    V onlySticky = Bit(Ne(x, c(0)));
    return Sel(isZero, x, Sel(isBig, onlySticky, normal));
  }

  // The exact product of two 64-bit unsigned words as (hi, lo), from four 32x32 partial products.
  Wide mulWide(V x, V y) {
    V low32 = c(0xFFFFFFFFULL);
    V x0 = And(x, low32), x1 = Shru(x, c(32));
    V y0 = And(y, low32), y1 = Shru(y, c(32));
    V p00 = Mul(x0, y0), p01 = Mul(x0, y1), p10 = Mul(x1, y0), p11 = Mul(x1, y1);
    V mid = Add(Add(Shru(p00, c(32)), And(p01, low32)), And(p10, low32));
    V lo = Or(And(p00, low32), Shl(mid, c(32)));
    V hi = Add(Add(Add(p11, Shru(p01, c(32))), Shru(p10, c(32))), Shru(mid, c(32)));
    return {hi, lo};
  }

  // (hi, lo) << s for 0 <= s < 128
  Wide shl128(V hi, V lo, V s) {
    V atLeast64 = Uge(s, c(64));
    V part = Sel(atLeast64, Sub(s, c(64)), s);  // 0..63
    V partIsZero = Eq(part, c(0));
    V inverse = Sel(partIsZero, c(1), Sub(c(64), part));  // 1..63
    V crossing = Sel(partIsZero, c(0), Shru(lo, inverse));
    V hiBelow64 = Or(Shl(hi, part), crossing);
    V shiftedLo = Shl(lo, part);
    return {Sel(atLeast64, shiftedLo, hiBelow64), Sel(atLeast64, c(0), shiftedLo)};
  }

  // (hi, lo) >> s for any s >= 0, every shifted-out bit OR-ed into bit 0 of the result
  Wide shr128Jam(V hi, V lo, V s) {
    V isZero = Eq(s, c(0));
    V isLow = bAnd(bNot(isZero), Ult(s, c(64)));  // 0 < s < 64
    V isMid = bAnd(Uge(s, c(64)), Ult(s, c(128)));
    // 0 < s < 64
    V sLow = Sel(isLow, s, c(1));
    V invLow = Sub(c(64), sLow);
    V loLow = Or(Shru(lo, sLow), Shl(hi, invLow));
    V hiLow = Shru(hi, sLow);
    V stickyLow = Ne(Shl(lo, invLow), c(0));
    // 64 <= s < 128
    V t = Sel(isMid, Sub(s, c(64)), c(0));
    V tIsZero = Eq(t, c(0));
    V tSafe = Sel(tIsZero, c(1), t);
    V loMid = Shru(hi, t);
    V stickyMid = bOr(Ne(lo, c(0)), bAnd(bNot(tIsZero), Ne(Shl(hi, Sub(c(64), tSafe)), c(0))));
    // s >= 128
    V stickyHigh = Ne(Or(hi, lo), c(0));
    V outLo = Sel(isZero, lo, Sel(isLow, loLow, Sel(isMid, loMid, c(0))));
    V outHi = Sel(isZero, hi, Sel(isLow, hiLow, c(0)));
    V sticky = Sel(isZero, bConst(false), Sel(isLow, stickyLow, Sel(isMid, stickyMid, stickyHigh)));
    return {outHi, Or(outLo, Bit(sticky))};
  }

  V clz128(V hi, V lo) { return Sel(Eq(hi, c(0)), Add(c(64), clz64(lo)), clz64(hi)); }

  // ── unpack and round/pack ─────────────────────────────────────────────────────────────────────────────────────

  // sign bit (0 or 2^63), biased exponent of the leading significand bit (below 1 for a subnormal), and the
  // significand with bit 52 set. Zero, infinity and NaN carry meaningless exp/sig the caller masks.
  Unpacked unpack(V x) {
    Unpacked u;
    u.bits = x;
    u.signBit = And(x, c(kSignBit));
    V magnitude = And(x, c(kMagnitude));
    V expField = And(Shru(x, c(52)), c(0x7FF));
    V frac = And(x, c(kFracMask));
    V expMax = Eq(expField, c(0x7FF));
    V fracZero = Eq(frac, c(0));
    u.isNaN = bAnd(expMax, bNot(fracZero));
    u.isInf = bAnd(expMax, fracZero);
    u.isZero = Eq(magnitude, c(0));
    V noExponent = Eq(expField, c(0));
    V raw = Sel(noExponent, frac, Or(frac, c(kHiddenBit)));
    V rawExp = Sel(noExponent, c(1), expField);
    V lz = clz64(raw);
    V shift = Sel(Ugt(lz, c(11)), Sub(lz, c(11)), c(0));
    u.sig = Shl(raw, shift);
    u.exp = Sub(rawExp, shift);
    return u;
  }

  // Round to nearest even the value sig / 2^62 * 2^(eb - bias) (2^62 <= sig < 2^63, bit 0 holding the sticky bit)
  // into `fmt`, returning the format's bit pattern in the low bits of a word. sign01 is 0 or 1.
  V roundPack(V sign01, V eb, V sig, Format fmt) {
    const int drop = 62 - fmt.fraction;
    V under = Sle(eb, c(0));
    V depth = Sel(under, Sub(c(1), eb), c(0));
    V aligned = shrJam(sig, depth);
    V kept = Shru(aligned, c(static_cast<uint64_t>(drop)));
    V rest = And(aligned, c((1ULL << drop) - 1ULL));
    V half = c(1ULL << (drop - 1));
    V increment = bOr(Ugt(rest, half), bAnd(Eq(rest, half), Ne(And(kept, c(1)), c(0))));
    V rounded = Add(kept, Bit(increment));
    V base = Sel(under, c(0), Shl(Sub(eb, c(1)), c(static_cast<uint64_t>(fmt.fraction))));
    V overflow = Sge(eb, c(fmt.maxExponent()));
    V magnitude = Sel(overflow, c(fmt.maxExponent() << fmt.fraction), Add(base, rounded));
    return Or(magnitude, Shl(sign01, c(static_cast<uint64_t>(fmt.fraction + fmt.exponent))));
  }

  // ── arithmetic ────────────────────────────────────────────────────────────────────────────────────────────────

  // binary64 operands, one rounding into binary64: the arithmetic's only result format. binary32 / binary16 /
  // bfloat16 arithmetic is SoftFloat32.h's, on 32-bit words, so each format has one definition (ADR-0177).
  V add(V x, V y) { return addImpl(x, y, false); }
  V sub(V x, V y) { return addImpl(x, y, true); }

  V negf(V x) { return Xor(x, c(kSignBit)); }
  V absf(V x) { return And(x, c(kMagnitude)); }
  V copysign(V x, V y) { return Or(And(x, c(kMagnitude)), And(y, c(kSignBit))); }

  V mul(V x, V y) {
    Unpacked a = unpack(x), q = unpack(y);
    V sign = Xor(a.signBit, q.signBit);
    Wide p = mulWide(a.sig, q.sig);
    V top = Uge(p.hi, c(1ULL << 41));  // product >= 2^105
    V top64 = Or(Shl(p.hi, c(22)), Shru(p.lo, c(42)));
    V low = Bit(Ne(And(p.lo, c((1ULL << 42) - 1ULL)), c(0)));
    V folded = Sel(top, Or(Shru(top64, c(1)), And(top64, c(1))), top64);
    V sig = Or(folded, low);
    V eb = Add(Sub(Add(a.exp, q.exp), c(1023)), Bit(top));
    V bits = roundPack(Shru(sign, c(63)), eb, sig, kSoftF64);
    V anyNaN = bOr(a.isNaN, q.isNaN);
    V invalid = bOr(bAnd(a.isInf, q.isZero), bAnd(a.isZero, q.isInf));
    V res = bits;
    res = Sel(bOr(a.isZero, q.isZero), sign, res);
    res = Sel(bOr(a.isInf, q.isInf), Or(c(kInfBits), sign), res);
    res = Sel(invalid, c(kQuietNaN), res);
    res = Sel(anyNaN, Sel(a.isNaN, quiet(x), quiet(y)), res);
    return res;
  }

  V div(V x, V y) {
    Unpacked a = unpack(x), q = unpack(y);
    V sign = Xor(a.signBit, q.signBit);
    V aboveDivisor = Uge(a.sig, q.sig);
    V dividend = Sel(aboveDivisor, a.sig, Shl(a.sig, c(1)));  // in [divisor, 2 * divisor)
    V eb0 = Add(Sub(a.exp, q.exp), c(1023));
    V eb = Sel(aboveDivisor, eb0, Sub(eb0, c(1)));
    V divisor = q.sig;
    std::vector<V> done = loop(63, {dividend, c(0)}, [&](const std::vector<V>& carried) {
      V rem = carried[0], quotient = carried[1];
      V bit = Uge(rem, divisor);
      V remainder = Sel(bit, Sub(rem, divisor), rem);
      V next = Or(Shl(quotient, c(1)), Bit(bit));
      return std::vector<V>{Shl(remainder, c(1)), next};
    });
    V sig = Or(done[1], Bit(Ne(done[0], c(0))));
    V bits = roundPack(Shru(sign, c(63)), eb, sig, kSoftF64);
    V anyNaN = bOr(a.isNaN, q.isNaN);
    V invalid = bOr(bAnd(a.isZero, q.isZero), bAnd(a.isInf, q.isInf));
    V infinite = Or(c(kInfBits), sign);
    V zero = sign;
    V res = bits;
    res = Sel(a.isZero, zero, res);
    res = Sel(q.isInf, zero, res);
    res = Sel(q.isZero, infinite, res);
    res = Sel(a.isInf, infinite, res);
    res = Sel(invalid, c(kQuietNaN), res);
    res = Sel(anyNaN, Sel(a.isNaN, quiet(x), quiet(y)), res);
    return res;
  }

  V sqrt(V x) {
    Unpacked a = unpack(x);
    V even = Eq(And(a.exp, c(1)), c(0));
    V m = Sel(even, Shl(a.sig, c(1)), a.sig);  // [2^52, 2^54)
    V packed = Shl(m, c(10));                  // 32 two-bit digits, the top pair in bits 63:62
    V u = Sub(Sub(a.exp, c(1075)), Bit(even));
    V eb = Add(c(1049), Shrs(u, c(1)));
    std::vector<V> done = loop(56, {packed, c(0), c(0)}, [&](const std::vector<V>& carried) {
      V digits = carried[0], rem = carried[1], root = carried[2];
      V pair = Shru(digits, c(62));
      V remWithPair = Or(Shl(rem, c(2)), pair);
      V trial = Or(Shl(root, c(2)), c(1));
      V fits = Uge(remWithPair, trial);
      V remainder = Sel(fits, Sub(remWithPair, trial), remWithPair);
      V nextRoot = Or(Shl(root, c(1)), Bit(fits));
      return std::vector<V>{Shl(digits, c(2)), remainder, nextRoot};
    });
    V sig = Or(Shl(done[2], c(7)), Bit(Ne(done[1], c(0))));
    V bits = roundPack(c(0), eb, sig, kSoftF64);
    V negative = bAnd(Ne(a.signBit, c(0)), bNot(a.isZero));
    V res = bits;
    res = Sel(a.isZero, a.signBit, res);
    res = Sel(a.isInf, Or(c(kInfBits), a.signBit), res);
    res = Sel(negative, c(kQuietNaN), res);
    res = Sel(a.isNaN, quiet(x), res);
    return res;
  }

  // 1 / sqrt(x) in the two roundings of C's 1.0 / sqrt(x)
  V rsqrt(V x) { return div(c(kOneBits), sqrt(x)); }

  // x * y + z with one rounding
  V fma(V x, V y, V z) {
    Unpacked a = unpack(x), q = unpack(y), w = unpack(z);
    V pSign = Xor(a.signBit, q.signBit);
    Wide p = mulWide(a.sig, q.sig);
    V top = Uge(p.hi, c(1ULL << 41));
    V lead = Sel(top, c(21), c(22));  // moves the product's leading bit (104 or 105) to bit 126
    V ph = Or(Shl(p.hi, lead), Shru(p.lo, Sub(c(64), lead)));
    V pl = Shl(p.lo, lead);
    V ebP = Add(Sub(Add(a.exp, q.exp), c(1023)), Bit(top));
    V ch = Shl(w.sig, c(10));  // the addend's leading bit at bit 126 of (ch, 0)
    V cl = c(0);
    V ebC = w.exp;
    V cBigger = bAnd(bNot(w.isZero), bOr(Sgt(ebC, ebP), bAnd(Eq(ebC, ebP), Ugt(ch, ph))));
    V xh = Sel(cBigger, ch, ph), xl = Sel(cBigger, cl, pl);
    V yh = Sel(cBigger, ph, ch), yl = Sel(cBigger, pl, cl);
    V ebX = Sel(cBigger, ebC, ebP), ebY = Sel(cBigger, ebP, ebC);
    V signX = Sel(cBigger, w.signBit, pSign), signY = Sel(cBigger, pSign, w.signBit);
    Wide ys = shr128Jam(yh, yl, Sub(ebX, ebY));
    V same = Eq(signX, signY);
    // same sign: add, a carry out of bit 126 moves the leading bit to 127
    V addLo = Add(xl, ys.lo);
    V addHi = Add(Add(xh, ys.hi), Bit(Ult(addLo, xl)));
    V carry = Ne(And(addHi, c(kSignBit)), c(0));
    Wide carried = shr128Jam(addHi, addLo, c(1));
    V aHi = Sel(carry, carried.hi, addHi), aLo = Sel(carry, carried.lo, addLo);
    V aEb = Add(ebX, Bit(carry));
    // opposite signs: subtract (|X| >= |Y|), normalize the cancellation. An exact cancellation (diff 0) leaves lz
    // outside the Prims contract's [0, 63]: the Sel clamps the shift there, the exactZero Sel below discards the arm.
    V subLo = Sub(xl, ys.lo);
    V subHi = Sub(Sub(xh, ys.hi), Bit(Ult(xl, ys.lo)));
    V lz = clz128(subHi, subLo);
    V shift = Sel(Ult(lz, c(1)), c(0), Sub(lz, c(1)));
    Wide normalized = shl128(subHi, subLo, shift);
    V sEb = Sub(ebX, shift);
    V rHi = Sel(same, aHi, normalized.hi), rLo = Sel(same, aLo, normalized.lo);
    V rEb = Sel(same, aEb, sEb);
    V sig = Or(rHi, Bit(Ne(rLo, c(0))));
    V exactZero = bAnd(bNot(same), bAnd(Eq(subHi, c(0)), Eq(subLo, c(0))));
    V bits = Sel(exactZero, c(0), roundPack(Shru(signX, c(63)), rEb, sig, kSoftF64));

    V anyNaN = bOr(bOr(a.isNaN, q.isNaN), w.isNaN);
    V productInf = bOr(a.isInf, q.isInf);
    V productZero = bOr(a.isZero, q.isZero);
    V invalidProduct = bOr(bAnd(a.isInf, q.isZero), bAnd(a.isZero, q.isInf));
    V infConflict = bAnd(bAnd(productInf, w.isInf), Ne(pSign, w.signBit));
    V res = bits;
    res = Sel(productZero, Sel(w.isZero, And(pSign, w.signBit), z), res);
    res = Sel(w.isInf, Or(c(kInfBits), w.signBit), res);
    res = Sel(productInf, Or(c(kInfBits), pSign), res);
    res = Sel(bOr(invalidProduct, infConflict), c(kQuietNaN), res);
    res = Sel(anyNaN, Sel(a.isNaN, quiet(x), Sel(q.isNaN, quiet(y), quiet(z))), res);
    return res;
  }

  // ── comparisons ───────────────────────────────────────────────────────────────────────────────────────────────

  // Every predicate on the bit patterns of two values of `fmt` (zero-extended into the words)
  V compare(Predicate p, V x, V y, Format fmt = kSoftF64) {
    using P = Predicate;
    if (p == P::AlwaysFalse) return bConst(false);
    if (p == P::AlwaysTrue) return bConst(true);
    V mx = And(x, c(fmt.magnitude())), my = And(y, c(fmt.magnitude()));
    V unordered = bOr(Ugt(mx, c(fmt.infBits())), Ugt(my, c(fmt.infBits())));
    V ordered = bNot(unordered);
    V sx = Ne(And(x, c(fmt.signBit())), c(0)), sy = Ne(And(y, c(fmt.signBit())), c(0));
    V positiveX = bNot(sx), positiveY = bNot(sy);
    V bothZero = Eq(Or(mx, my), c(0));
    V equal = bOr(Eq(x, y), bothZero);
    V magLess = Ult(mx, my), magGreater = Ugt(mx, my);
    V less = bAnd(bNot(bothZero),
                  bOr(bAnd(sx, positiveY),
                      bOr(bAnd(bAnd(positiveX, positiveY), magLess), bAnd(bAnd(sx, sy), magGreater))));
    V greater = bAnd(bNot(bothZero),
                     bOr(bAnd(positiveX, sy),
                         bOr(bAnd(bAnd(positiveX, positiveY), magGreater), bAnd(bAnd(sx, sy), magLess))));
    switch (p) {
      case P::OEQ: return bAnd(ordered, equal);
      case P::OGT: return bAnd(ordered, greater);
      case P::OGE: return bAnd(ordered, bOr(greater, equal));
      case P::OLT: return bAnd(ordered, less);
      case P::OLE: return bAnd(ordered, bOr(less, equal));
      case P::ONE: return bAnd(ordered, bNot(equal));
      case P::ORD: return ordered;
      case P::UEQ: return bOr(unordered, equal);
      case P::UGT: return bOr(unordered, greater);
      case P::UGE: return bOr(unordered, bOr(greater, equal));
      case P::ULT: return bOr(unordered, less);
      case P::ULE: return bOr(unordered, bOr(less, equal));
      case P::UNE: return bOr(unordered, bNot(equal));
      case P::UNO: return unordered;
      default: break;
    }
    return bConst(false);
  }

  V isNaN(V x, Format fmt = kSoftF64) { return Ugt(And(x, c(fmt.magnitude())), c(fmt.infBits())); }
  V isInf(V x) { return Eq(And(x, c(kMagnitude)), c(kInfBits)); }
  V isFinite(V x) { return Ult(And(x, c(kMagnitude)), c(kInfBits)); }

  // x < y ordered, with -0 below +0 (the order maximum/minimum use)
  V lessSignedZero(V x, V y, Format fmt = kSoftF64) {
    V strict = compare(Predicate::OLT, x, y, fmt);
    return bOr(strict, bAnd(Eq(x, c(fmt.signBit())), Eq(y, c(0))));
  }

  // maximumf (propagateNaN) and maxnumf; the minimum forms when `maximum` is false
  V maxMin(V x, V y, bool maximum, bool propagateNaN, Format fmt = kSoftF64) {
    V nanX = isNaN(x, fmt), nanY = isNaN(y, fmt);
    V quietX = Or(x, c(fmt.quietBit())), quietY = Or(y, c(fmt.quietBit()));
    V res = maximum ? Sel(lessSignedZero(x, y, fmt), y, x) : Sel(lessSignedZero(x, y, fmt), x, y);
    if (propagateNaN) return Sel(nanX, quietX, Sel(nanY, quietY, res));
    return Sel(nanX, Sel(nanY, quietX, y), Sel(nanY, x, res));
  }

  // ── rounding to an integral value ─────────────────────────────────────────────────────────────────────────────

  V roundIntegral(V x, Rounding mode) {
    V expField = And(Shru(x, c(52)), c(0x7FF));
    V negative = Ne(And(x, c(kSignBit)), c(0));
    V alreadyIntegral = Uge(expField, c(1075));  // integral already, an infinity or a NaN
    V belowOne = Ult(expField, c(1023));
    V isZero = Eq(And(x, c(kMagnitude)), c(0));
    V k = Sel(bOr(alreadyIntegral, belowOne), c(1), Sub(c(1075), expField));  // fraction bits, 1..52
    V mask = Sub(Shl(c(1), k), c(1));
    V frac = And(x, mask);
    V truncated = And(x, Xor(mask, c(~0ULL)));
    V unit = Shl(c(1), k);
    V incremented = Add(truncated, unit);
    V halfBit = Shl(c(1), Sub(k, c(1)));
    V inRange;
    switch (mode) {
      case Rounding::TRUNC: inRange = truncated; break;
      case Rounding::FLOOR: inRange = Sel(negative, incremented, truncated); break;
      case Rounding::CEIL: inRange = Sel(negative, truncated, incremented); break;
      case Rounding::ROUND_AWAY: inRange = Sel(Uge(frac, halfBit), incremented, truncated); break;
      case Rounding::ROUND_EVEN: {
        V odd = Ne(And(x, unit), c(0));
        V up = bOr(Ugt(frac, halfBit), bAnd(Eq(frac, halfBit), odd));
        inRange = Sel(up, incremented, truncated);
        break;
      }
    }
    inRange = Sel(Ne(frac, c(0)), inRange, x);
    V signBit = And(x, c(kSignBit));
    V signedOne = Or(c(kOneBits), signBit);
    V magnitudeBelowOne;
    switch (mode) {
      case Rounding::TRUNC: magnitudeBelowOne = signBit; break;
      case Rounding::FLOOR: magnitudeBelowOne = Sel(negative, signedOne, c(0)); break;
      case Rounding::CEIL: magnitudeBelowOne = Sel(negative, signBit, c(kOneBits)); break;
      case Rounding::ROUND_AWAY: magnitudeBelowOne = Sel(Eq(expField, c(1022)), signedOne, signBit); break;
      case Rounding::ROUND_EVEN:
        magnitudeBelowOne =
            Sel(bAnd(Eq(expField, c(1022)), Ne(And(x, c(kFracMask)), c(0))), signedOne, signBit);
        break;
    }
    return Sel(alreadyIntegral, x, Sel(belowOne, Sel(isZero, x, magnitudeBelowOne), inRange));
  }

  // ── conversions ───────────────────────────────────────────────────────────────────────────────────────────────

  // The binary64 bits of a value of `fmt` given as its zero-extended bit pattern.
  V extend(V pattern, Format fmt) {
    const int shiftToF64 = 52 - fmt.fraction;
    V sign = Shl(And(Shru(pattern, c(static_cast<uint64_t>(fmt.fraction + fmt.exponent))), c(1)), c(63));
    V expField = And(Shru(pattern, c(static_cast<uint64_t>(fmt.fraction))), c(fmt.maxExponent()));
    V frac = And(pattern, c((1ULL << fmt.fraction) - 1ULL));
    V fracWide = Shl(frac, c(static_cast<uint64_t>(shiftToF64)));
    V normal = Or(Or(sign, Shl(Add(expField, c(static_cast<uint64_t>(1023 - fmt.bias()))), c(52))), fracWide);
    V special = Or(Or(sign, c(kInfBits)), Or(fracWide, Sel(Ne(frac, c(0)), c(kQuietBit), c(0))));
    // a subnormal source: frac * 2^(1 - bias - fraction), normalized
    V lz = clz64(frac);
    V subExp = Sub(c(static_cast<uint64_t>(1087 - fmt.bias() - fmt.fraction)), lz);
    V subSig = And(Shl(frac, Sub(lz, c(11))), c(kFracMask));
    V subnormal = Or(Or(sign, Shl(subExp, c(52))), subSig);
    V isMax = Eq(expField, c(fmt.maxExponent()));
    V isZeroExp = Eq(expField, c(0));
    V res = normal;
    res = Sel(bAnd(isZeroExp, Ne(frac, c(0))), subnormal, res);
    res = Sel(bAnd(isZeroExp, Eq(frac, c(0))), sign, res);
    res = Sel(isMax, special, res);
    return res;
  }

  // The bit pattern of `fmt` (in the low bits of a word) nearest a binary64 value, round to nearest even.
  V narrow(V x, Format fmt) {
    Unpacked a = unpack(x);
    V sign01 = Shru(a.signBit, c(63));
    V signed_ = Shl(sign01, c(static_cast<uint64_t>(fmt.fraction + fmt.exponent)));
    V eb = Add(Sub(a.exp, c(1023)), c(static_cast<uint64_t>(fmt.bias())));
    V packed = roundPack(sign01, eb, Shl(a.sig, c(10)), fmt);
    V infinity = Or(signed_, c(fmt.maxExponent() << fmt.fraction));
    V payload = And(Shru(And(x, c(kFracMask)), c(static_cast<uint64_t>(52 - fmt.fraction))),
                    c((1ULL << fmt.fraction) - 1ULL));
    V nan = Or(Or(infinity, c(1ULL << (fmt.fraction - 1))), payload);
    V res = packed;
    res = Sel(a.isZero, signed_, res);
    res = Sel(a.isInf, infinity, res);
    res = Sel(a.isNaN, nan, res);
    return res;
  }

  // sitofp / uitofp from a 64-bit signed or unsigned integer word
  V fromInteger(V word, bool isSigned) {
    V negative = isSigned ? Slt(word, c(0)) : bConst(false);
    V magnitude = isSigned ? Sel(negative, Sub(c(0), word), word) : word;
    V lz = clz64(magnitude);
    V wide = Eq(lz, c(0));
    V up = Shl(magnitude, Sub(Sel(wide, c(1), lz), c(1)));
    V down = Or(Shru(magnitude, c(1)), And(magnitude, c(1)));
    V sig = Sel(wide, down, up);
    V eb = Sub(c(1086), lz);
    V bits = roundPack(Bit(negative), eb, sig, kSoftF64);
    return Sel(Eq(magnitude, c(0)), c(0), bits);
  }

  // fptosi / fptoui to an integer of `width` bits, as the low bits of a word (the caller truncates). Truncation
  // toward zero; NaN is 0; an out-of-range value saturates.
  V toInteger(V x, int width, bool isSigned) {
    V expField = And(Shru(x, c(52)), c(0x7FF));
    V negative = Ne(And(x, c(kSignBit)), c(0));
    V nan = isNaN(x);
    V sig53 = Or(And(x, c(kFracMask)), c(kHiddenBit));
    V belowOne = Ult(expField, c(1023));
    V overflow = Uge(expField, c(1087));
    V left = Uge(expField, c(1075));
    // both shift amounts stay below 64 whatever the exponent: the unused arm of the select below is never undefined
    V leftAmount = Sel(bAnd(left, bNot(overflow)), Sub(expField, c(1075)), c(0));
    V rightAmount = Sel(bOr(left, belowOne), c(0), Sub(c(1075), expField));
    V magnitude = Sel(left, Shl(sig53, leftAmount), Shru(sig53, rightAmount));
    magnitude = Sel(belowOne, c(0), Sel(overflow, c(~0ULL), magnitude));
    V result;
    if (isSigned) {
      const uint64_t positiveMax = (1ULL << (width - 1)) - 1ULL;
      const uint64_t negativeMax = 1ULL << (width - 1);
      V positive = Sel(Ugt(magnitude, c(positiveMax)), c(positiveMax), magnitude);
      V negativeMagnitude = Sel(Ugt(magnitude, c(negativeMax)), c(negativeMax), magnitude);
      result = Sel(negative, Sub(c(0), negativeMagnitude), positive);
    } else {
      const uint64_t unsignedMax = width == 64 ? ~0ULL : (1ULL << width) - 1ULL;
      result = Sel(negative, c(0), Sel(Ugt(magnitude, c(unsignedMax)), c(unsignedMax), magnitude));
    }
    return Sel(nan, c(0), result);
  }

 private:
  V addImpl(V x, V y, bool negateY) {
    V yEffective = negateY ? Xor(y, c(kSignBit)) : y;
    Unpacked a = unpack(x), q = unpack(yEffective);
    V qGreater = bOr(Sgt(q.exp, a.exp), bAnd(Eq(q.exp, a.exp), Ugt(q.sig, a.sig)));
    V sigX = Sel(qGreater, q.sig, a.sig), sigY = Sel(qGreater, a.sig, q.sig);
    V expX = Sel(qGreater, q.exp, a.exp), expY = Sel(qGreater, a.exp, q.exp);
    V signX = Sel(qGreater, q.signBit, a.signBit), signY = Sel(qGreater, a.signBit, q.signBit);
    V upperPart = Shl(sigX, c(10));
    V lowerPart = shrJam(Shl(sigY, c(10)), Sub(expX, expY));
    V same = Eq(signX, signY);
    // same sign: add; bit 63 set means the leading bit moved to 63
    V sum = Add(upperPart, lowerPart);
    V carry = Ne(And(sum, c(kSignBit)), c(0));
    V addSig = Sel(carry, shrJam(sum, c(1)), sum);
    V addExp = Add(expX, Bit(carry));
    // opposite signs: subtract (|X| >= |Y|) and normalize the cancellation; the leading bit goes back to 62. The Sel
    // clamps the shift into the Prims contract ([0, 63]) for the exact-cancellation arm the Sel below discards.
    V diff = Sub(upperPart, lowerPart);
    V lz = clz64(diff);
    V shift = Sel(Ult(lz, c(1)), c(0), Sub(lz, c(1)));
    V subSig = Shl(diff, shift);
    V subExp = Sub(expX, shift);
    V sig = Sel(same, addSig, subSig);
    V eb = Sel(same, addExp, subExp);
    V exactZero = bAnd(bNot(same), Eq(diff, c(0)));
    V bits = Sel(exactZero, c(0), roundPack(Shru(signX, c(63)), eb, sig, kSoftF64));

    V anyNaN = bOr(a.isNaN, q.isNaN);
    V bothInf = bAnd(a.isInf, q.isInf);
    V infConflict = bAnd(bothInf, Ne(a.signBit, q.signBit));
    V res = bits;
    res = Sel(a.isZero, yEffective, res);
    res = Sel(q.isZero, x, res);
    res = Sel(bAnd(a.isZero, q.isZero), And(a.signBit, q.signBit), res);
    res = Sel(bOr(a.isInf, q.isInf),
              Sel(infConflict, c(kQuietNaN), Or(c(kInfBits), Sel(a.isInf, a.signBit, q.signBit))), res);
    res = Sel(anyNaN, Sel(a.isNaN, quiet(x), quiet(y)), res);
    return res;
  }
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SOFTFLOAT64_H
