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

#ifndef LIBND4J_KERNELSPEC_SOFTFLOAT32_H
#define LIBND4J_KERNELSPEC_SOFTFLOAT32_H

// Exact IEEE-754 binary32 / binary16 / bfloat16 arithmetic on 32-bit integer words: the ONE definition for the formats
// that fit one 32-bit word (SoftFloat64.h is the one definition for binary64).
//
// Who needs it: the Vulkan subnormal arithmetic pass (VulkanSoftFloat64.cpp, VulkanSubnormalArithmeticPass) returns
// native's IEEE result, gradual underflow included, for every +, -, *, /, fma, sqrt and rsqrt of a float width whose
// subnormals the device flushes. Its soft arm for such an operation used to extend the operands to binary64 and run
// SoftFloat64 on 64-bit words; on a device with Int64 those words met NVIDIA 570.144's kernel-context i64 defect
// (INC-5aa1d237ab5e), and on word pairs the arm grew to about 1,200 instructions that the driver inlines at every call
// (pnormpool2d_bp FLOAT: 1,553 calls, a 255 s pipeline compile). A format that fits 32 bits needs no 64-bit integer:
// its 24-bit significand product is one 32 x 32 -> 64 multiply (Prims::MulHiLo, SPIR-V OpUMulExtended), and every
// other step fits one word. So no 64-bit integer appears anywhere in this header, and one arithmetic serves every
// device with no device key.
//
// The values are the formats' IEEE bit patterns, zero-extended into a 32-bit word. Every operation returns the bits the
// hardware instruction returns with subnormals preserved: round to nearest even, one rounding, for every operand
// including subnormals, signed zeros, infinities and NaNs. The NaN rules are SoftFloat64.h's (a NaN operand is returned
// quieted with its payload, the first NaN operand first; an invalid operation gives the format's positive quiet NaN).
//
// Prims requirements (every operation is total: no shift amount or operand may be undefined for the values the
// algorithms below pass):
//   Value                    one type for 32-bit words AND booleans; default-constructible and copyable
//   c(uint32_t)              a 32-bit word constant;  bConst(bool)  a boolean constant
//   Add Sub And Or Xor       wrapping 32-bit word arithmetic and bit operations
//   MulHiLo(x, y, hi, lo)    the exact unsigned 64-bit product of two words as its high and low words
//   Shl Shru Shrs            shift a word by an amount in [0, 31]: left, logical right, arithmetic right
//   Eq Ne Ult Ugt Uge        unsigned comparisons (word, word) -> boolean;  Slt Sle Sgt Sge  signed ones
//   Sel(cond, t, f)          select between two words (or two booleans) by a boolean
//   bAnd bOr bNot            boolean logic
//   loop(trips, inits, body) a counted loop of `trips` rounds carrying words (SoftFloat64.h's contract)
//
// Representation ("jam" = OR the shifted-out bits into bit 0, the sticky bit): an unpacked finite nonzero operand is
// sig / 2^30 * 2^(exp - bias) with 2^30 <= sig < 2^31 and exp the format's biased exponent, below 1 for a normalized
// subnormal. The 30 - fraction bits below the kept significand are guard, round and sticky (7 for binary32).
//   round/pack    the one rounding (SoftFloat64.h's routine at 32 bits): a result below the normal range is first
//                 right-shifted with jam by 1 - exp; the packed pattern is (exp - 1) * 2^fraction + significand, so a
//                 carry out of the significand increments the exponent and an overflow is an infinity.
//   add, sub      the smaller operand shifted right with jam by the exponent difference, a 32-bit add (carry: shift
//                 right 1 with jam) or subtract (cancellation: normalize by the leading-zero count). Exact zero from
//                 cancellation is +0.
//   mul           the exact 62-bit product (MulHiLo), its top 32 bits with the rest jammed.
//   div           restoring long division of the two significands, 31 quotient bits, the remainder the sticky bit.
//   sqrt          the digit-by-digit square root to 26 result bits (two below binary32's 24), the remainder the sticky
//                 bit. rsqrt is 1 / sqrt in the two roundings C's 1.0f / sqrtf(x) has.
//   fma           the exact product as a 64-bit (hi, lo) word pair with its leading bit at bit 62, the addend aligned
//                 into the same window (right shift with jam), a 64-bit add or subtract on the pair, one rounding.
// Exactness of the windows: add keeps 30 - fraction >= 7 bits below the significand, so a jam is always below the
// rounding position and a cancellation after a shift of 2 or more moves at most one bit; fma keeps 62 bits below the
// leading bit for a 48-bit product, the same argument at 64 bits.

#include <graph/kernelspec/SoftFloat64.h>

#include <cstdint>
#include <vector>

namespace sd {
namespace kernelspec {

// The binary32 / binary16 / bfloat16 arithmetic at one insertion point. Every value it takes and returns is a word
// (a format's bit pattern zero-extended into 32 bits) or a boolean.
template <typename Prims>
class SoftFloat32 : public Prims {
 public:
  using V = typename Prims::Value;
  using Format = SoftFloatFormat;

  struct Pair {
    V hi;
    V lo;
  };

  struct Unpacked {
    V signBit, exp, sig, isNaN, isInf, isZero;
  };

  using Prims::Prims;
  using Prims::c;
  using Prims::bConst;
  using Prims::Add;
  using Prims::Sub;
  using Prims::And;
  using Prims::Or;
  using Prims::Xor;
  using Prims::MulHiLo;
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

  // True for a format this header computes: one that fits a 32-bit word with room for the 7 guard bits.
  static constexpr bool fits(const Format& fmt) { return fmt.width() <= 32 && fmt.fraction <= 23 && fmt.exponent <= 8; }

  static constexpr uint32_t u32(uint64_t v) { return static_cast<uint32_t>(v); }

  // a boolean as the word 0 / 1
  V Bit(V cond) { return Sel(cond, c(1), c(0)); }
  V quiet(V nanBits, const Format& fmt) { return Or(nanBits, c(u32(fmt.quietBit()))); }
  // the format's sign bit as 0 / 1
  V sign01(V signBit, const Format& fmt) { return Shru(signBit, c(static_cast<uint32_t>(fmt.fraction + fmt.exponent))); }

  // ── word helpers ──────────────────────────────────────────────────────────────────────────────────────────────

  // Number of leading zero bits of a 32-bit word (32 for zero), by binary search.
  V clz32(V x) {
    V n = c(0);
    V v = x;
    for (int s : {16, 8, 4, 2, 1}) {
      V topMask = c(~0u << (32 - s));
      V zeroTop = Eq(And(v, topMask), c(0));
      n = Sel(zeroTop, Add(n, c(static_cast<uint32_t>(s))), n);
      v = Sel(zeroTop, Shl(v, c(static_cast<uint32_t>(s))), v);
    }
    return Sel(Eq(x, c(0)), c(32), n);
  }

  // x >> s with every shifted-out bit OR-ed into bit 0; s is any unsigned amount, 32 and more leave only the sticky bit.
  V shrJam(V x, V s) {
    V isZero = Eq(s, c(0));
    V isBig = Ugt(s, c(31));
    V safe = Sel(isBig, c(1), Sel(isZero, c(1), s));  // 1..31
    V shifted = Shru(x, safe);
    V lost = Ne(Shl(x, Sub(c(32), safe)), c(0));
    V normal = Or(shifted, Bit(lost));
    V onlySticky = Bit(Ne(x, c(0)));
    return Sel(isZero, x, Sel(isBig, onlySticky, normal));
  }

  // (hi, lo) << s for 0 <= s < 64
  Pair shl64(V hi, V lo, V s) {
    V atLeast32 = Uge(s, c(32));
    V part = Sel(atLeast32, Sub(s, c(32)), s);  // 0..31
    V partIsZero = Eq(part, c(0));
    V inverse = Sel(partIsZero, c(1), Sub(c(32), part));  // 1..31
    V crossing = Sel(partIsZero, c(0), Shru(lo, inverse));
    V hiBelow32 = Or(Shl(hi, part), crossing);
    V shiftedLo = Shl(lo, part);
    return {Sel(atLeast32, shiftedLo, hiBelow32), Sel(atLeast32, c(0), shiftedLo)};
  }

  // (hi, lo) >> s for any unsigned s, every shifted-out bit OR-ed into bit 0 of the result
  Pair shr64Jam(V hi, V lo, V s) {
    V isZero = Eq(s, c(0));
    V isLow = bAnd(bNot(isZero), Ult(s, c(32)));  // 0 < s < 32
    V isMid = bAnd(Uge(s, c(32)), Ult(s, c(64)));
    // 0 < s < 32
    V sLow = Sel(isLow, s, c(1));
    V invLow = Sub(c(32), sLow);  // 1..31
    V loLow = Or(Shru(lo, sLow), Shl(hi, invLow));
    V hiLow = Shru(hi, sLow);
    V stickyLow = Ne(Shl(lo, invLow), c(0));
    // 32 <= s < 64
    V t = Sel(isMid, Sub(s, c(32)), c(0));  // 0..31
    V tIsZero = Eq(t, c(0));
    V tSafe = Sel(tIsZero, c(1), t);
    V loMid = Shru(hi, t);
    V stickyMid = bOr(Ne(lo, c(0)), bAnd(bNot(tIsZero), Ne(Shl(hi, Sub(c(32), tSafe)), c(0))));
    // s >= 64
    V stickyHigh = Ne(Or(hi, lo), c(0));
    V outLo = Sel(isZero, lo, Sel(isLow, loLow, Sel(isMid, loMid, c(0))));
    V outHi = Sel(isZero, hi, Sel(isLow, hiLow, c(0)));
    V sticky = Sel(isZero, bConst(false), Sel(isLow, stickyLow, Sel(isMid, stickyMid, stickyHigh)));
    return {outHi, Or(outLo, Bit(sticky))};
  }

  V clz64(V hi, V lo) { return Sel(Eq(hi, c(0)), Add(c(32), clz32(lo)), clz32(hi)); }

  // ── unpack and round/pack ─────────────────────────────────────────────────────────────────────────────────────

  // sign bit (0 or the format's sign bit), biased exponent of the leading significand bit (below 1 for a subnormal),
  // and the significand with bit 30 set. Zero, infinity and NaN carry meaningless exp/sig the caller masks.
  Unpacked unpack(V x, const Format& fmt) {
    Unpacked u;
    const uint32_t fraction = static_cast<uint32_t>(fmt.fraction);
    u.signBit = And(x, c(u32(fmt.signBit())));
    V magnitude = And(x, c(u32(fmt.magnitude())));
    V expField = And(Shru(x, c(fraction)), c(u32(fmt.maxExponent())));
    V frac = And(x, c((1u << fraction) - 1u));
    V expMax = Eq(expField, c(u32(fmt.maxExponent())));
    V fracZero = Eq(frac, c(0));
    u.isNaN = bAnd(expMax, bNot(fracZero));
    u.isInf = bAnd(expMax, fracZero);
    u.isZero = Eq(magnitude, c(0));
    V noExponent = Eq(expField, c(0));
    V raw = Sel(noExponent, frac, Or(frac, c(1u << fraction)));
    V rawExp = Sel(noExponent, c(1), expField);
    // raw < 2^24, so lz >= 8 for a nonzero raw and the shift is in [7, 30]; zero gives 31, inside the contract
    V lz = clz32(raw);
    V shift = Sub(lz, c(1));
    u.sig = Shl(raw, shift);
    // a normal raw has its leading bit at `fraction` (lz = 31 - fraction): the exponent is unchanged
    u.exp = Sub(rawExp, Sub(lz, c(31u - fraction)));
    return u;
  }

  // Round to nearest even the value sig / 2^30 * 2^(eb - bias) (2^30 <= sig < 2^31, bit 0 holding the sticky bit) into
  // `fmt`. sign is 0 or 1. eb is a signed word.
  V roundPack(V sign, V eb, V sig, const Format& fmt) {
    const uint32_t drop = static_cast<uint32_t>(30 - fmt.fraction);
    V under = Sle(eb, c(0));
    V depth = Sel(under, Sub(c(1), eb), c(0));
    V aligned = shrJam(sig, depth);
    V kept = Shru(aligned, c(drop));
    V rest = And(aligned, c((1u << drop) - 1u));
    V half = c(1u << (drop - 1u));
    V increment = bOr(Ugt(rest, half), bAnd(Eq(rest, half), Ne(And(kept, c(1)), c(0))));
    V rounded = Add(kept, Bit(increment));
    V base = Sel(under, c(0), Shl(Sub(eb, c(1)), c(static_cast<uint32_t>(fmt.fraction))));
    V overflow = Sge(eb, c(u32(fmt.maxExponent())));
    V magnitude = Sel(overflow, c(u32(fmt.infBits())), Add(base, rounded));
    return Or(magnitude, Shl(sign, c(static_cast<uint32_t>(fmt.fraction + fmt.exponent))));
  }

  // ── arithmetic ────────────────────────────────────────────────────────────────────────────────────────────────

  V add(V x, V y, const Format& fmt) { return addImpl(x, y, false, fmt); }
  V sub(V x, V y, const Format& fmt) { return addImpl(x, y, true, fmt); }

  V mul(V x, V y, const Format& fmt) {
    Unpacked a = unpack(x, fmt), q = unpack(y, fmt);
    V sign = Xor(a.signBit, q.signBit);
    V hi, lo;
    MulHiLo(a.sig, q.sig, hi, lo);  // [2^60, 2^62)
    V top = Uge(hi, c(1u << 29));   // product >= 2^61
    V top32 = Or(Shl(hi, c(2)), Shru(lo, c(30)));
    V low = Bit(Ne(And(lo, c((1u << 30) - 1u)), c(0)));
    V folded = Sel(top, Or(Shru(top32, c(1)), And(top32, c(1))), top32);
    V sig = Or(folded, low);
    V eb = Add(Sub(Add(a.exp, q.exp), c(u32(fmt.bias()))), Bit(top));
    V bits = roundPack(sign01(sign, fmt), eb, sig, fmt);
    V anyNaN = bOr(a.isNaN, q.isNaN);
    V invalid = bOr(bAnd(a.isInf, q.isZero), bAnd(a.isZero, q.isInf));
    V res = bits;
    res = Sel(bOr(a.isZero, q.isZero), sign, res);
    res = Sel(bOr(a.isInf, q.isInf), Or(c(u32(fmt.infBits())), sign), res);
    res = Sel(invalid, c(u32(fmt.quietNaN())), res);
    res = Sel(anyNaN, Sel(a.isNaN, quiet(x, fmt), quiet(y, fmt)), res);
    return res;
  }

  V div(V x, V y, const Format& fmt) {
    Unpacked a = unpack(x, fmt), q = unpack(y, fmt);
    V sign = Xor(a.signBit, q.signBit);
    V aboveDivisor = Uge(a.sig, q.sig);
    V dividend = Sel(aboveDivisor, a.sig, Shl(a.sig, c(1)));  // in [divisor, 2 * divisor), below 2^32
    V eb0 = Add(Sub(a.exp, q.exp), c(u32(fmt.bias())));
    V eb = Sel(aboveDivisor, eb0, Sub(eb0, c(1)));
    V divisor = q.sig;
    // 31 quotient bits: the first is always 1, so the quotient's leading bit lands on bit 30. The remainder stays below
    // the divisor (< 2^31), so its doubling never wraps.
    std::vector<V> done = loop(31, {dividend, c(0)}, [&](const std::vector<V>& carried) {
      V rem = carried[0], quotient = carried[1];
      V bit = Uge(rem, divisor);
      V remainder = Sel(bit, Sub(rem, divisor), rem);
      V next = Or(Shl(quotient, c(1)), Bit(bit));
      return std::vector<V>{Shl(remainder, c(1)), next};
    });
    V sig = Or(done[1], Bit(Ne(done[0], c(0))));
    V bits = roundPack(sign01(sign, fmt), eb, sig, fmt);
    V anyNaN = bOr(a.isNaN, q.isNaN);
    V invalid = bOr(bAnd(a.isZero, q.isZero), bAnd(a.isInf, q.isInf));
    V infinite = Or(c(u32(fmt.infBits())), sign);
    V res = bits;
    res = Sel(a.isZero, sign, res);
    res = Sel(q.isInf, sign, res);
    res = Sel(q.isZero, infinite, res);
    res = Sel(a.isInf, infinite, res);
    res = Sel(invalid, c(u32(fmt.quietNaN())), res);
    res = Sel(anyNaN, Sel(a.isNaN, quiet(x, fmt), quiet(y, fmt)), res);
    return res;
  }

  V sqrt(V x, const Format& fmt) {
    Unpacked a = unpack(x, fmt);
    // value = sig * 2^t with t = exp - bias - 30; an odd t takes sig * 2 and t - 1, so m * 2^t' with t' even and
    // 2^30 <= m < 2^32: the top digit pair of m sits in bits 31:30.
    V odd = Ne(And(Sub(a.exp, c(u32(fmt.bias()))), c(1)), c(0));
    V m = Sel(odd, Shl(a.sig, c(1)), a.sig);
    V tPrime = Sub(Sub(Sub(a.exp, c(u32(fmt.bias()))), c(30)), Bit(odd));
    // 26 rounds: 16 take m's digit pairs, 10 take zero pairs, so root = floor(sqrt(m * 2^20)) in [2^25, 2^26). The
    // remainder stays at most 2 * root < 2^27, so (rem << 2) never wraps.
    std::vector<V> done = loop(26, {m, c(0), c(0)}, [&](const std::vector<V>& carried) {
      V digits = carried[0], rem = carried[1], root = carried[2];
      V pair = Shru(digits, c(30));
      V remWithPair = Or(Shl(rem, c(2)), pair);
      V trial = Or(Shl(root, c(2)), c(1));
      V fits = Uge(remWithPair, trial);
      V remainder = Sel(fits, Sub(remWithPair, trial), remWithPair);
      V nextRoot = Or(Shl(root, c(1)), Bit(fits));
      return std::vector<V>{Shl(digits, c(2)), remainder, nextRoot};
    });
    // sqrt(value) = root * 2^((t' - 20) / 2) = (sig' / 2^30) * 2^(25 + (t' - 20) / 2) with sig' = root << 5
    V sig = Or(Shl(done[2], c(5)), Bit(Ne(done[1], c(0))));
    V eb = Add(c(u32(fmt.bias() + 15)), Shrs(tPrime, c(1)));
    V bits = roundPack(c(0), eb, sig, fmt);
    V negative = bAnd(Ne(a.signBit, c(0)), bNot(a.isZero));
    V res = bits;
    res = Sel(a.isZero, a.signBit, res);
    res = Sel(a.isInf, Or(c(u32(fmt.infBits())), a.signBit), res);
    res = Sel(negative, c(u32(fmt.quietNaN())), res);
    res = Sel(a.isNaN, quiet(x, fmt), res);
    return res;
  }

  // 1 / sqrt(x) in the two roundings of C's 1.0f / sqrtf(x), each in `fmt`
  V rsqrt(V x, const Format& fmt) { return div(c(u32(fmt.oneBits())), sqrt(x, fmt), fmt); }

  // x * y + z with one rounding
  V fma(V x, V y, V z, const Format& fmt) {
    Unpacked a = unpack(x, fmt), q = unpack(y, fmt), w = unpack(z, fmt);
    V pSign = Xor(a.signBit, q.signBit);
    V hi, lo;
    MulHiLo(a.sig, q.sig, hi, lo);  // [2^60, 2^62)
    V top = Uge(hi, c(1u << 29));
    V lead = Sel(top, c(1), c(2));  // moves the product's leading bit (61 or 60) to bit 62
    V ph = Or(Shl(hi, lead), Shru(lo, Sub(c(32), lead)));
    V pl = Shl(lo, lead);
    V ebP = Add(Sub(Add(a.exp, q.exp), c(u32(fmt.bias()))), Bit(top));
    V ch = w.sig;  // the addend's leading bit at bit 62 of (ch, 0)
    V cl = c(0);
    V ebC = w.exp;
    V cBigger = bAnd(bNot(w.isZero), bOr(Sgt(ebC, ebP), bAnd(Eq(ebC, ebP), Ugt(ch, ph))));
    V xh = Sel(cBigger, ch, ph), xl = Sel(cBigger, cl, pl);
    V yh = Sel(cBigger, ph, ch), yl = Sel(cBigger, pl, cl);
    V ebX = Sel(cBigger, ebC, ebP), ebY = Sel(cBigger, ebP, ebC);
    V signX = Sel(cBigger, w.signBit, pSign), signY = Sel(cBigger, pSign, w.signBit);
    // a zero addend's exponent is meaningless: its difference may wrap to a huge unsigned amount, which shifts the
    // zero significand to zero
    Pair ys = shr64Jam(yh, yl, Sub(ebX, ebY));
    V same = Eq(signX, signY);
    // same sign: add, a carry out of bit 62 moves the leading bit to 63
    V addLo = Add(xl, ys.lo);
    V addHi = Add(Add(xh, ys.hi), Bit(Ult(addLo, xl)));
    V carry = Ne(And(addHi, c(0x80000000u)), c(0));
    Pair carried = shr64Jam(addHi, addLo, c(1));
    V aHi = Sel(carry, carried.hi, addHi), aLo = Sel(carry, carried.lo, addLo);
    V aEb = Add(ebX, Bit(carry));
    // opposite signs: subtract (|X| >= |Y| for nonzero operands, so the difference is below 2^63 and lz >= 1), normalize
    // the cancellation. An exact cancellation (difference 0, lz 64) gives a shift of 63, inside shl64's contract, and
    // exactZero discards it. A zero product carries a meaningless exponent that can order it below a nonzero addend: the
    // difference then wraps (lz 0), the Sel keeps that discarded arm's shift in the contract, and productZero replaces
    // the result below.
    V subLo = Sub(xl, ys.lo);
    V subHi = Sub(Sub(xh, ys.hi), Bit(Ult(xl, ys.lo)));
    V lz = clz64(subHi, subLo);
    V shift = Sel(Ult(lz, c(1)), c(0), Sub(lz, c(1)));
    Pair normalized = shl64(subHi, subLo, shift);
    V sEb = Sub(ebX, shift);
    V rHi = Sel(same, aHi, normalized.hi), rLo = Sel(same, aLo, normalized.lo);
    V rEb = Sel(same, aEb, sEb);
    V sig = Or(rHi, Bit(Ne(rLo, c(0))));
    V exactZero = bAnd(bNot(same), bAnd(Eq(subHi, c(0)), Eq(subLo, c(0))));
    V bits = Sel(exactZero, c(0), roundPack(sign01(signX, fmt), rEb, sig, fmt));

    V anyNaN = bOr(bOr(a.isNaN, q.isNaN), w.isNaN);
    V productInf = bOr(a.isInf, q.isInf);
    V productZero = bOr(a.isZero, q.isZero);
    V invalidProduct = bOr(bAnd(a.isInf, q.isZero), bAnd(a.isZero, q.isInf));
    V infConflict = bAnd(bAnd(productInf, w.isInf), Ne(pSign, w.signBit));
    V res = bits;
    res = Sel(productZero, Sel(w.isZero, And(pSign, w.signBit), z), res);
    res = Sel(w.isInf, Or(c(u32(fmt.infBits())), w.signBit), res);
    res = Sel(productInf, Or(c(u32(fmt.infBits())), pSign), res);
    res = Sel(bOr(invalidProduct, infConflict), c(u32(fmt.quietNaN())), res);
    res = Sel(anyNaN, Sel(a.isNaN, quiet(x, fmt), Sel(q.isNaN, quiet(y, fmt), quiet(z, fmt))), res);
    return res;
  }

 private:
  V addImpl(V x, V y, bool negateY, const Format& fmt) {
    V yEffective = negateY ? Xor(y, c(u32(fmt.signBit()))) : y;
    Unpacked a = unpack(x, fmt), q = unpack(yEffective, fmt);
    V qGreater = bOr(Sgt(q.exp, a.exp), bAnd(Eq(q.exp, a.exp), Ugt(q.sig, a.sig)));
    V sigX = Sel(qGreater, q.sig, a.sig), sigY = Sel(qGreater, a.sig, q.sig);
    V expX = Sel(qGreater, q.exp, a.exp), expY = Sel(qGreater, a.exp, q.exp);
    V signX = Sel(qGreater, q.signBit, a.signBit), signY = Sel(qGreater, a.signBit, q.signBit);
    // |X| >= |Y|: the aligned Y never exceeds X, so the difference below is in [0, 2^31)
    V lowerPart = shrJam(sigY, Sub(expX, expY));
    V same = Eq(signX, signY);
    // same sign: add; bit 31 set means the leading bit moved to 31
    V sum = Add(sigX, lowerPart);
    V carry = Ne(And(sum, c(0x80000000u)), c(0));
    V addSig = Sel(carry, shrJam(sum, c(1)), sum);
    V addExp = Add(expX, Bit(carry));
    // opposite signs: subtract and normalize the cancellation back to bit 30. lz >= 1 since the difference is below
    // 2^31; an exact cancellation (lz 32) shifts by 31, inside the contract, and exactZero discards it. The Sel keeps the
    // shift in the contract whatever a zero operand's meaningless exponent ordered (its result is replaced below).
    V diff = Sub(sigX, lowerPart);
    V lz = clz32(diff);
    V shift = Sel(Ult(lz, c(1)), c(0), Sub(lz, c(1)));
    V subSig = Shl(diff, shift);
    V subExp = Sub(expX, shift);
    V sig = Sel(same, addSig, subSig);
    V eb = Sel(same, addExp, subExp);
    V exactZero = bAnd(bNot(same), Eq(diff, c(0)));
    V bits = Sel(exactZero, c(0), roundPack(sign01(signX, fmt), eb, sig, fmt));

    V anyNaN = bOr(a.isNaN, q.isNaN);
    V bothInf = bAnd(a.isInf, q.isInf);
    V infConflict = bAnd(bothInf, Ne(a.signBit, q.signBit));
    V res = bits;
    res = Sel(a.isZero, yEffective, res);
    res = Sel(q.isZero, x, res);
    res = Sel(bAnd(a.isZero, q.isZero), And(a.signBit, q.signBit), res);
    res = Sel(bOr(a.isInf, q.isInf),
              Sel(infConflict, c(u32(fmt.quietNaN())), Or(c(u32(fmt.infBits())), Sel(a.isInf, a.signBit, q.signBit))),
              res);
    res = Sel(anyNaN, Sel(a.isNaN, quiet(x, fmt), quiet(y, fmt)), res);
    return res;
  }
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SOFTFLOAT32_H
