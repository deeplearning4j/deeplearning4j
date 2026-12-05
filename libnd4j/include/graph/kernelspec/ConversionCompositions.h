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

#ifndef LIBND4J_KERNELSPEC_CONVERSIONCOMPOSITIONS_H
#define LIBND4J_KERNELSPEC_CONVERSIONCOMPOSITIONS_H

#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/KernelExpr.h>

#include <cmath>
#include <cstdint>
#include <string>

// The framework's conversion and integer-arithmetic rules, composed once
// (ADR-0154). Every compiled lane used to re-derive them: the saturating
// float -> integer rule (types/saturating_cast.h) had eight local copies, the
// storage narrowing (round to odd through FLOAT32, canonical NaN) five more
// outside MlirNarrowing.h -- and StableHLO did neither -- and integer DIV /
// SHL / SHR / ABS were spelled per lane, StableHLO's DIV disagreeing with
// native at x / 0.
//
// What lives here:
//  1. conversionRuleOf(from, to): which native rule a conversion follows.
//  2. Plans with every constant a rule needs (saturatingConversionPlan,
//     storageNarrowingOf), derived from the one source of truth
//     (SaturatingIntBounds, ElementTypeTable's canonical NaN bits).
//  3. Primitive-parametric compositions over a ConversionLane (below): the
//     whole algorithm, written once; a lane supplies only its nine plain
//     primitives. They work for scalar lanes (one value per invocation) and
//     whole-tensor lanes (StableHLO, MLX) alike: a Value is whatever the lane
//     computes with.
//  4. conversionRejection: the admission answer for a lane that lacks a
//     primitive a composition needs (BITCAST above all) -- a lane declines
//     the conversion with that reason; it never substitutes a plain convert.
//
// ExprGraph-level compositions (ROUND half away from zero, ATAN) are
// registered in KernelExprMath.cpp's exprComposition, next to the others.
//
// ── ConversionLane ───────────────────────────────────────────────────────────
// A lane `m` passed to the compositions provides, for its own Value:
//   Value constant(double value, DataType type)
//       A constant of `type`. Float types round `value` to the type; integer
//       types receive integral values the type holds exactly.
//   Value bitsConstant(uint64_t bits, DataType type)
//       The bit pattern `bits` (low valueBits) as a constant of `type`. For a
//       float `type` the constant carries exactly those bits (a NaN keeps its
//       payload and sign); it is never a value conversion of `bits`.
//   Value convert(const Value& x, DataType from, DataType to)
//       The backend's plain conversion, only ever called where it is
//       well-defined and single-rounding: float widening (exact), FLOAT32 /
//       DOUBLE -> narrower float (round to nearest even), integer -> float
//       (round to nearest even), float -> integer of an integral value the
//       destination holds (exact), integer -> integer (two's-complement wrap /
//       sign- or zero-extension by `from`'s signedness).
//   Value bitcast(const Value& x, DataType from, DataType to)
//       Same-width reinterpretation (float <-> integer, signed <-> unsigned).
//   Value unary(ExprOp op, const Value& x, DataType type)
//       NEG (integers wrap), ABS, FLOOR (floats).
//   Value binary(ExprOp op, const Value& a, const Value& b, DataType type)
//       ADD, SUB, MUL (integers wrap), DIV (float IEEE; integer truncating
//       quotient -- only ever called with a divisor that is neither 0 nor, for
//       a signed type, -1), BIT_AND, BIT_OR, SHL / SHR (count < bits(type);
//       SHR arithmetic for a signed type, logical for an unsigned one).
//   Value compare(ExprOp op, const Value& a, const Value& b, DataType type)
//       CMP_LT / LE / GT / GE / EQ ordered (false on NaN), CMP_NE unordered
//       (true on NaN), integers by `type`'s signedness. Yields a truth value.
//   Value select(const Value& p, const Value& a, const Value& b, DataType type)
//       p ? a : b; `type` is the branches' type, DataType::BOOL for truth
//       values.
//   Value logical(ExprOp op, const Value& a, const Value& b)
//       AND / OR of two truth values.

namespace sd {
namespace kernelspec {

// ── 1. which rule ─────────────────────────────────────────────────────────────

enum class ConversionRule : uint8_t {
  // Same element kind: no operation.
  IDENTITY = 0,
  // Any numeric -> BOOL: x != 0 (a float NaN is true).
  TO_BOOL,
  // BOOL -> any numeric: false -> 0, true -> 1.
  FROM_BOOL,
  // Integer -> integer: two's-complement wrap on narrowing, sign- or
  // zero-extension by the source's signedness on widening.
  INTEGER_WRAP,
  // Integer -> float: round to nearest even, once. An integer of 32 or more
  // bits into BFLOAT16 first rounds to odd in FLOAT32 (types/round_to_odd.h
  // floatForNarrowing), so the value rounds once (composeRoundToOddIntegerToFloat).
  INTEGER_TO_FLOAT,
  // Float -> wider float: exact.
  FLOAT_WIDEN,
  // FLOAT32 / DOUBLE -> narrower float (HALF, BFLOAT16, FLOAT32): round to
  // nearest even, once -- a DOUBLE into a 16-bit float first rounds to odd in
  // FLOAT32 -- and every NaN stored as the target's canonical NaN bits
  // (composeNarrowFloat).
  FLOAT_NARROW,
  // Any float / integer -> FP8: types/float8.h's own conversion (round to
  // nearest even; E4M3FN saturates finite overflow at 448 and maps infinities
  // to NaN, E5M2 overflows to infinity from 61440). Composed bit-exactly by
  // composeToFp8Bits over a lane that holds FP8 as its byte
  // (ConversionPrimitiveSupport::fp8); every other lane rejects it.
  FP8_NARROW,
  // HALF / BFLOAT16 / FLOAT32 / DOUBLE -> integer: types/saturating_cast.h.
  // NaN -> 0; otherwise truncate toward zero and clamp to the destination's
  // range; +-inf saturate (composeSaturatingFloatToInt).
  SATURATING_FLOAT_TO_INT,
  // No portable framework semantics: FP8 -> integer is a raw static_cast
  // (undefined out of range in C++), and a type with no element kind has no
  // values. Every lane rejects it.
  UNDEFINED
};

const char* conversionRuleName(ConversionRule rule);
ConversionRule conversionRuleOf(DataType from, DataType to);

// ── 2. plans ──────────────────────────────────────────────────────────────────

// Every constant composeSaturatingFloatToInt needs for (from, to), in the
// float type the rule computes in (HALF / BFLOAT16 widen to FLOAT32 first,
// exactly). `valid` is false outside SATURATING_FLOAT_TO_INT.
struct SaturatingConversionPlan {
  bool valid = false;
  DataType source = DataType::UNKNOWN;       // the float type converted from
  DataType floatType = DataType::UNKNOWN;    // FLOAT32 or DOUBLE: the compare/clamp type
  DataType destination = DataType::UNKNOWN;  // the integer type converted to
  double lower = 0.0;                        // min(Z), exact in floatType
  // The clamp ceiling, exact in floatType: max(Z) itself for an 8/16-bit Z;
  // for a 32/64-bit Z the largest floatType value below upperExclusive
  // (max(Z) is not representable there).
  double clampHigh = 0.0;
  double upperExclusive = 0.0;  // 2^bits(Z) (unsigned) or 2^(bits(Z)-1) (signed)
  // True for a 32/64-bit Z: x >= upperExclusive selects the exact max(Z)
  // after the conversion of the clamped value.
  bool patchMax = false;
  uint64_t maxBits = 0;  // max(Z)'s bit pattern in Z
};

SaturatingConversionPlan saturatingConversionPlan(DataType from, DataType to);

// FLOAT_NARROW / INTEGER_TO_FLOAT into a float: how the value rounds once.
struct StorageNarrowing {
  bool valid = false;
  // DOUBLE -> HALF / BFLOAT16, or an integer of 32+ bits -> BFLOAT16: round
  // to odd in FLOAT32 first.
  bool throughOddFloat = false;
  // The target's canonical NaN (ElementTypeInfo::canonicalNanBits), 0 when
  // the target pins none.
  uint16_t nanBits = 0;
};

StorageNarrowing storageNarrowingOf(DataType from, DataType to);

// ── 3. compositions ───────────────────────────────────────────────────────────

namespace conversion_detail {
inline DataType unsignedOfWidth(int bits) {
  switch (bits) {
    case 8: return DataType::UINT8;
    case 16: return DataType::UINT16;
    case 32: return DataType::UINT32;
    default: return DataType::UINT64;
  }
}
// Throws (THROW_EXCEPTION); kept out of line so this header needs no
// system/common.h.
void throwConversion(const char* what);
}  // namespace conversion_detail

// types/saturating_cast.h's saturatingFloatToInt, step for step: NaN -> 0,
// clamp to [lower, clampHigh] in the float domain (so the conversion itself
// never sees NaN or an out-of-range value), convert, then for a 32/64-bit
// destination select max(Z) where the original value reached upperExclusive.
template <typename Lane, typename Value>
Value composeSaturatingFloatToInt(Lane& m, const Value& x, DataType from, DataType to) {
  // An FP8 value is its UINT8 code: it decodes to FLOAT32 first (composeFromFp8Bits), never through a plain convert.
  if (from == DataType::FLOAT8 || from == DataType::FLOAT8_E5M2)
    conversion_detail::throwConversion("composeSaturatingFloatToInt: an FP8 code decodes first (composeFromFp8Bits)");
  const SaturatingConversionPlan plan = saturatingConversionPlan(from, to);
  if (!plan.valid) conversion_detail::throwConversion("composeSaturatingFloatToInt: not a saturating conversion");
  const DataType f = plan.floatType;
  const Value v = from == f ? x : m.convert(x, from, f);
  const Value isNan = m.compare(ExprOp::CMP_NE, v, v, f);
  const Value safe = m.select(isNan, m.constant(0.0, f), v, f);
  const Value lower = m.constant(plan.lower, f);
  const Value high = m.constant(plan.clampHigh, f);
  Value clamped = m.select(m.compare(ExprOp::CMP_LT, safe, lower, f), lower, safe, f);
  clamped = m.select(m.compare(ExprOp::CMP_GT, clamped, high, f), high, clamped, f);
  Value result = m.convert(clamped, f, to);
  if (plan.patchMax) {
    const Value saturates = m.compare(ExprOp::CMP_GE, v, m.constant(plan.upperExclusive, f), f);
    result = m.select(saturates, m.bitsConstant(plan.maxBits, to), result, to);
  }
  return result;
}

// types/round_to_odd.h's floatRoundedToOdd(double), with only round-to-nearest
// conversions: the nearest float, stepped back toward zero when it went past
// the value, with the lowest bit set when inexact. Exact values and NaN keep
// the nearest float; a finite value beyond float's range becomes +-FLT_MAX.
template <typename Lane, typename Value>
Value composeRoundToOddDoubleToFloat(Lane& m, const Value& x) {
  const DataType d = DataType::DOUBLE, f = DataType::FLOAT32, u = DataType::UINT32;
  const Value nearest = m.convert(x, d, f);
  const Value back = m.convert(nearest, f, d);
  const Value keep = m.logical(ExprOp::OR, m.compare(ExprOp::CMP_EQ, back, x, d), m.compare(ExprOp::CMP_NE, x, x, d));
  const Value positive = m.compare(ExprOp::CMP_GT, x, m.constant(0.0, d), d);
  const Value overshot = m.select(positive, m.compare(ExprOp::CMP_GT, back, x, d),
                                  m.compare(ExprOp::CMP_LT, back, x, d), DataType::BOOL);
  const Value bits = m.bitcast(nearest, f, u);
  const Value one = m.constant(1.0, u);
  const Value stepped = m.select(overshot, m.binary(ExprOp::SUB, bits, one, u), bits, u);
  const Value odd = m.bitcast(m.binary(ExprOp::BIT_OR, stepped, one, u), u, f);
  return m.select(keep, nearest, odd, f);
}

// types/round_to_odd.h's floatRoundedToOdd(long long / unsigned long long)
// for a 32- or 64-bit integer, without any DOUBLE arithmetic (the same
// construction as MlirNarrowing.h's kspecIntegerToF32RoundedToOdd): keep the
// magnitude's leading 24 bits with every dropped bit folded into the lowest
// kept one, convert that exactly, scale back by 2^shift. The leading-bit
// position comes from the plain conversion's exponent, which can round up into
// the next binade; the kept part then has 23 bits, still rounded to odd at far
// more than the 2 * 8 + 2 bits that make the following BFLOAT16 rounding the
// value's own (Boldo and Melquiond). Use it only as the first step of an
// integer -> BFLOAT16 narrowing (StorageNarrowing::throughOddFloat), never as
// a FLOAT32 result.
template <typename Lane, typename Value>
Value composeRoundToOddIntegerToFloat(Lane& m, const Value& x, DataType from) {
  const ElementTypeInfo& info = elementTypeInfo(from);
  if (!info.isInteger() || info.valueBits < 32)
    conversion_detail::throwConversion("composeRoundToOddIntegerToFloat: needs a 32- or 64-bit integer");
  const DataType u = conversion_detail::unsignedOfWidth(info.valueBits);
  const DataType f = DataType::FLOAT32, i32 = DataType::INT32;
  // The magnitude (unsigned, of the source's width) rounded to odd in FLOAT32.
  const auto oddFloatOf = [&](const Value& magnitude) -> Value {
    const Value approximate = m.convert(magnitude, u, f);
    // approximate >= 0, so the arithmetic shift of its bits is the exponent field.
    const Value exponent = m.binary(ExprOp::SUB,
                                    m.binary(ExprOp::SHR, m.bitcast(approximate, f, i32), m.constant(23.0, i32), i32),
                                    m.constant(127.0, i32), i32);
    const Value excess = m.binary(ExprOp::SUB, exponent, m.constant(23.0, i32), i32);
    const Value shift32 =
        m.select(m.compare(ExprOp::CMP_GT, excess, m.constant(0.0, i32), i32), excess, m.constant(0.0, i32), i32);
    const Value shift = u == DataType::UINT32 ? m.bitcast(shift32, i32, u) : m.convert(shift32, i32, u);
    const Value kept = m.binary(ExprOp::SHR, magnitude, shift, u);
    const Value one = m.constant(1.0, u);
    const Value dropped = m.binary(ExprOp::SUB, m.binary(ExprOp::SHL, one, shift, u), one, u);
    const Value inexact =
        m.compare(ExprOp::CMP_NE, m.binary(ExprOp::BIT_AND, magnitude, dropped, u), m.constant(0.0, u), u);
    const Value keptOdd = m.select(inexact, m.binary(ExprOp::BIT_OR, kept, one, u), kept, u);
    // keptOdd < 2^24 converts exactly; 2^shift is built from its exponent field.
    const Value keptFloat = m.convert(keptOdd, u, f);
    const Value scale = m.bitcast(
        m.binary(ExprOp::SHL, m.binary(ExprOp::ADD, shift32, m.constant(127.0, i32), i32), m.constant(23.0, i32), i32),
        i32, f);
    return m.binary(ExprOp::MUL, keptFloat, scale, f);
  };
  if (info.isUnsignedInteger()) return oddFloatOf(x);
  const Value negative = m.compare(ExprOp::CMP_LT, x, m.constant(0.0, from), from);
  const Value bits = m.bitcast(x, from, u);
  // Wrapping negation: MIN's magnitude is its own bits read unsigned.
  const Value rounded =
      oddFloatOf(m.select(negative, m.binary(ExprOp::SUB, m.constant(0.0, u), bits, u), bits, u));
  return m.select(negative, m.unary(ExprOp::NEG, rounded, f), rounded, f);
}

// bfloat16::operator=(float)'s bits: round to nearest even on the FLOAT32
// bits, every NaN BFLOAT16's canonical NaN (ElementTypeInfo::canonicalNanBits).
// Returns the UINT16 bit pattern; a lane without a correctly rounding
// FLOAT32 -> BFLOAT16 conversion stores or bitcasts it. Overflow rounds to
// infinity, as the bit arithmetic does.
template <typename Lane, typename Value>
Value composeFloatToBfloat16Bits(Lane& m, const Value& x) {
  const DataType f = DataType::FLOAT32, u = DataType::UINT32, h = DataType::UINT16;
  const Value bits = m.bitcast(x, f, u);
  const Value sixteen = m.constant(16.0, u);
  const Value lsb = m.binary(ExprOp::BIT_AND, m.binary(ExprOp::SHR, bits, sixteen, u), m.constant(1.0, u), u);
  const Value biased = m.binary(ExprOp::ADD, bits, m.binary(ExprOp::ADD, lsb, m.constant(32767.0, u), u), u);
  const Value rounded = m.convert(m.binary(ExprOp::SHR, biased, sixteen, u), u, h);
  return m.select(m.compare(ExprOp::CMP_NE, x, x, f),
                  m.bitsConstant(elementTypeInfo(DataType::BFLOAT16).canonicalNanBits, h), rounded, h);
}

// `narrowed` (already rounded into `to`) with every NaN of the source `x`
// (of type `from`) replaced by `to`'s canonical NaN bits. The identity for a
// target that pins none.
template <typename Lane, typename Value>
Value composePinCanonicalNan(Lane& m, const Value& x, DataType from, const Value& narrowed, DataType to) {
  const ElementTypeInfo& target = elementTypeInfo(to);
  if (target.canonicalNanBits == 0) return narrowed;
  const DataType bitsType = conversion_detail::unsignedOfWidth(target.storageBits);
  const Value nan = m.bitcast(m.bitsConstant(target.canonicalNanBits, bitsType), bitsType, to);
  return m.select(m.compare(ExprOp::CMP_NE, x, x, from), nan, narrowed, to);
}

// The bits every HALF NaN widens to in the float `to` (ADR-0154):
// CUDA's cvt.f32.f16 discards the sign and payload and yields 0x7FFFFFFF
// (cuda_fp16.hpp __internal_half2float); into DOUBLE that float's exact
// widening, 0x7FFFFFFFE0000000. Native float16 (types/float16.h
// cpu_ihalf2float) yields the same bits on every build.
inline uint64_t halfWidenedNanBits(DataType to) {
  if (to == DataType::FLOAT32) return 0x7FFFFFFFull;
  if (to == DataType::DOUBLE) return 0x7FFFFFFFE0000000ull;
  conversion_detail::throwConversion("halfWidenedNanBits: HALF widens only into FLOAT32 or DOUBLE");
  return 0;
}

// FLOAT_WIDEN: `x` of `from` into the wider float `to`, exact. A HALF NaN is
// pinned to halfWidenedNanBits(to): a lane's plain widening keeps the payload
// (x86 F16C, SPIR-V OpFConvert, LLVM fpext) where CUDA canonicalizes, so the
// plain conversion alone is not one rule. BFLOAT16 and FLOAT32 sources keep
// the plain conversion, whose payload-keeping shift CUDA's __bfloat162float
// and every lane share. The NaN test reads the widened value: no lane computes
// in a narrow float, and widening keeps NaN a NaN.
// A BFLOAT16 source wider than FLOAT32 widens through FLOAT32 (both legs
// exact): a software BF16 lowering expands only to f32, so no lane keeps that
// step of its own. The pinned NaN is the lane's exact float bits constant
// (bitsConstant over a float type), so the composition needs no bitcast.
template <typename Lane, typename Value>
Value composeFloatWiden(Lane& m, const Value& x, DataType from, DataType to) {
  if (conversionRuleOf(from, to) != ConversionRule::FLOAT_WIDEN || from == DataType::FLOAT8 ||
      from == DataType::FLOAT8_E5M2)
    conversion_detail::throwConversion("composeFloatWiden: not a FLOAT_WIDEN conversion from HALF/BFLOAT16/FLOAT32");
  const Value widened = from == DataType::BFLOAT16 && to != DataType::FLOAT32
                            ? m.convert(m.convert(x, from, DataType::FLOAT32), DataType::FLOAT32, to)
                            : m.convert(x, from, to);
  if (from != DataType::HALF) return widened;
  const Value nan = m.bitsConstant(halfWidenedNanBits(to), to);
  return m.select(m.compare(ExprOp::CMP_NE, widened, widened, to), nan, widened, to);
}

// FLOAT_NARROW: `x` of DOUBLE / FLOAT32 / HALF / BFLOAT16 into a narrower (or
// same-width other) float among FLOAT32 / HALF / BFLOAT16, rounded once, NaN
// canonical. A DOUBLE into a 16-bit float rounds to odd in FLOAT32 first; a
// 16-bit source widens to FLOAT32 exactly; the final step is the lane's
// round-to-nearest conversion from FLOAT32.
template <typename Lane, typename Value>
Value composeNarrowFloat(Lane& m, const Value& x, DataType from, DataType to) {
  if (conversionRuleOf(from, to) != ConversionRule::FLOAT_NARROW)
    conversion_detail::throwConversion("composeNarrowFloat: not a FLOAT_NARROW conversion");
  const StorageNarrowing plan = storageNarrowingOf(from, to);
  const Value viaFloat = from == DataType::FLOAT32 ? x
                         : plan.throughOddFloat    ? composeRoundToOddDoubleToFloat(m, x)
                                                   : m.convert(x, from, DataType::FLOAT32);
  if (to == DataType::FLOAT32) return viaFloat;
  return composePinCanonicalNan(m, x, from, m.convert(viaFloat, DataType::FLOAT32, to), to);
}

// The one float -> float dispatch (ADR-0154): IDENTITY returns `x`,
// FLOAT_WIDEN is composeFloatWiden, FLOAT_NARROW is composeNarrowFloat. Every
// lane's float -> float conversion calls this rather than re-spelling the
// switch, so the widening and narrowing policy lives here alone.
template <typename Lane, typename Value>
Value composeFloatConversion(Lane& m, const Value& x, DataType from, DataType to) {
  switch (conversionRuleOf(from, to)) {
    case ConversionRule::IDENTITY: return x;
    case ConversionRule::FLOAT_WIDEN: return composeFloatWiden(m, x, from, to);
    case ConversionRule::FLOAT_NARROW: return composeNarrowFloat(m, x, from, to);
    default:
      conversion_detail::throwConversion("composeFloatConversion: not a float -> float conversion");
      return x;
  }
}

// ExprOp::STORAGE_ROUND: `x`, held in the float `compute` type, converted
// into `storage` and held in `compute` again -- the value native stores into
// a T intermediate and reads back. For a float `storage` the identity when it
// is no narrower than `compute`; the narrowing is composeNarrowFloat (DOUBLE
// compute into a 16-bit storage rounds to odd in FLOAT32 first, so the value
// rounds once) and the widening back is exact. An integer or BOOL `storage`
// takes the framework conversion both ways.
// Defined after composeTruth and the FP8 compositions below, which it uses.
template <typename Lane, typename Value>
Value composeStorageRound(Lane& m, const Value& x, DataType compute, DataType storage);

// INTEGER_TO_FLOAT: round to nearest even once. Only an integer of 32 or more
// bits into BFLOAT16 needs more than the plain conversion (a FLOAT32 first
// rounding could land on a BFLOAT16 midpoint); every other pair is the plain
// conversion (an integer beyond FLOAT32's exact range overflows HALF anyway).
template <typename Lane, typename Value>
Value composeIntegerToFloat(Lane& m, const Value& x, DataType from, DataType to) {
  if (conversionRuleOf(from, to) != ConversionRule::INTEGER_TO_FLOAT)
    conversion_detail::throwConversion("composeIntegerToFloat: not an INTEGER_TO_FLOAT conversion");
  if (!storageNarrowingOf(from, to).throughOddFloat) return m.convert(x, from, to);
  return m.convert(composeRoundToOddIntegerToFloat(m, x, from), DataType::FLOAT32, to);
}

// ── FP8 (types/float8.h), held as its byte ───────────────────────────────────
// No backend has an FP8 element type whose conversions match types/float8.h
// on every target, so every lane holds FLOAT8 / FLOAT8_E5M2 storage as its
// UINT8 code (ElementTypeInfo::storageBits == 8) and converts it only through
// these bit-exact integer compositions. CPU native (cpu_float2e4m3_rn /
// cpu_float2e5m2_rn) and CUDA native (float8_*::assign under SD_NATIVE_FP8,
// whose inf / overflow fixups around the SATFINITE hardware conversion exist
// exactly to agree with the CPU rule) produce the same bits:
//   E4M3FN: round to nearest even; a finite value beyond 448 saturates to
//           +-448 (0x7E); +-inf becomes the NaN of the same sign (0x7F/0xFF);
//           every NaN becomes the positive canonical NaN 0x7F.
//   E5M2:   round to nearest even; |x| >= 61440 (the midpoint above 57344)
//           and +-inf become +-inf (0x7C/0xFC); every NaN becomes 0x7F.
//   decode: exact (every FP8 value is a FLOAT32), every NaN encoding becomes
//           the FLOAT32 NaN 0x7FFFFFFF (cpu_fp8_nan_2float), +-inf stays +-inf.
// Primitives used: BITCAST FLOAT32 <-> UINT32, UINT32 / INT32 integer
// arithmetic, compares, selects, and the UINT8 <-> UINT32 integer conversions.

namespace conversion_detail {
struct Fp8Format {
  bool e4m3 = true;  // FLOAT8 (E4M3FN); otherwise FLOAT8_E5M2
  int mantissaBits = 3;
  int bias = 7;
};
inline Fp8Format fp8FormatOf(DataType type) {
  if (type == DataType::FLOAT8) return Fp8Format{true, 3, 7};
  if (type == DataType::FLOAT8_E5M2) return Fp8Format{false, 2, 15};
  throwConversion("FP8 composition: not an FP8 type");
  return Fp8Format{};
}
inline bool isFp8(DataType type) { return type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2; }

// A small IEEE-style float held as its integer code, and the constants the ONE decode and the ONE encode body below
// take (composeSmallFloatBitsToFloat / composeFloatToSmallFloatBits). The FP8 formats and HALF are the same
// algorithm -- sign, exponent field, mantissa field, rebias, round to nearest even, subnormal shift -- with different
// constants, so the algorithm is written once (ADR-0154) and a format is only data: FLOAT8_E5M2 is binary16's
// exponent range with 2 mantissa bits in a byte, HALF is the same range with 10 in a 16-bit word.
struct SmallFloatFormat {
  bool e4m3 = false;                // E4M3FN: no infinity, a finite overflow saturates at 448, only exponent 15 / mantissa 7 is NaN
  DataType code = DataType::UINT8;  // the integer type holding the code
  int signBit = 7;                  // the sign's bit in the code
  int exponentMask = 0x1F;          // the exponent field, right-aligned
  int mantissaBits = 2;
  int bias = 15;
  uint64_t overflowMagnitude = 0;   // the FLOAT32 magnitude bits from which a format with an infinity returns it
  uint64_t infinityCode = 0;        // the magnitude code of infinity (sign clear)
  uint64_t nanCode = 0;             // the code every NaN is stored as
};

// FLOAT8 (E4M3FN) / FLOAT8_E5M2 as the byte types/float8.h stores. Throws for any other type.
inline SmallFloatFormat smallFloatFormatOfFp8(DataType type) {
  const Fp8Format fp8 = fp8FormatOf(type);
  SmallFloatFormat fmt;
  fmt.e4m3 = fp8.e4m3;
  fmt.code = DataType::UINT8;
  fmt.signBit = 7;
  fmt.exponentMask = fp8.e4m3 ? 0xF : 0x1F;
  fmt.mantissaBits = fp8.mantissaBits;
  fmt.bias = fp8.bias;
  fmt.overflowMagnitude = 0x47700000ull;  // E5M2: 61440, the midpoint above 57344 (E4M3FN saturates instead)
  fmt.infinityCode = 0x7C;
  fmt.nanCode = 0x7F;
  return fmt;
}

// HALF as the 16-bit word types/float16.h stores (binary16: 1 sign, 5 exponent, 10 mantissa bits, bias 15).
inline SmallFloatFormat smallFloatFormatOfHalf() {
  SmallFloatFormat fmt;
  fmt.e4m3 = false;
  fmt.code = DataType::UINT16;
  fmt.signBit = 15;
  fmt.exponentMask = 0x1F;
  fmt.mantissaBits = 10;
  fmt.bias = 15;
  fmt.overflowMagnitude = 0x477FF000ull;  // 65520, the midpoint above the largest finite 65504
  fmt.infinityCode = 0x7C00;
  fmt.nanCode = elementTypeInfo(DataType::HALF).canonicalNanBits;  // 0x7FFF: float16 through cvt.rn.f16.f32
  return fmt;
}
}  // namespace conversion_detail

// The FLOAT32 value of the small-float code `code` (a `fmt.code` value): the one decode the FP8 formats and HALF share.
// A normal rebases the exponent and left-aligns the mantissa; a subnormal (or zero) is mantissa * 2^(1 - bias -
// mantissaBits), exact in FLOAT32 and itself a NORMAL FLOAT32 (so no float-controls flush can touch it), then the
// sign; a format with an infinity decodes its top exponent to sign | 0x7F800000, and every NaN encoding becomes the
// FLOAT32 NaN 0x7FFFFFFF (types/float8.h cpu_fp8_nan_2float, types/float16.h cpu_ihalf2float).
template <typename Lane, typename Value>
Value composeSmallFloatBitsToFloat(Lane& m, const Value& code, const conversion_detail::SmallFloatFormat& fmt) {
  const DataType f = DataType::FLOAT32, u = DataType::UINT32;
  const int exponentMask = fmt.exponentMask;
  const int mantissaMask = (1 << fmt.mantissaBits) - 1;
  const Value c = m.convert(code, fmt.code, u);
  const auto k = [&](double value) { return m.constant(value, u); };
  const Value sign = m.binary(ExprOp::SHL, m.binary(ExprOp::SHR, c, k(fmt.signBit), u), k(31.0), u);
  const Value exponent =
      m.binary(ExprOp::BIT_AND, m.binary(ExprOp::SHR, c, k(fmt.mantissaBits), u), k(exponentMask), u);
  const Value mantissa = m.binary(ExprOp::BIT_AND, c, k(mantissaMask), u);
  // A normal: rebias the exponent, left-align the mantissa.
  const Value normalBits = m.binary(
      ExprOp::BIT_OR, sign,
      m.binary(ExprOp::BIT_OR,
               m.binary(ExprOp::SHL, m.binary(ExprOp::ADD, exponent, k(127 - fmt.bias), u), k(23.0), u),
               m.binary(ExprOp::SHL, mantissa, k(23 - fmt.mantissaBits), u), u),
      u);
  // A subnormal (or zero): mantissa * 2^(1 - bias - mantissaBits), exact, then the sign.
  const Value magnitude = m.binary(ExprOp::MUL, m.convert(mantissa, u, f),
                                   m.constant(std::ldexp(1.0, 1 - fmt.bias - fmt.mantissaBits), f), f);
  const Value subnormal = m.bitcast(m.binary(ExprOp::BIT_OR, m.bitcast(magnitude, f, u), sign, u), u, f);
  Value value = m.select(m.compare(ExprOp::CMP_EQ, exponent, k(0.0), u), subnormal, m.bitcast(normalBits, u, f), f);
  const Value canonicalNan = m.bitcast(m.bitsConstant(0x7FFFFFFFull, u), u, f);
  const Value topExponent = m.compare(ExprOp::CMP_EQ, exponent, k(exponentMask), u);
  if (fmt.e4m3) {
    // E4M3FN has no infinity: only exponent 15 with mantissa 7 is NaN.
    const Value isNan = m.logical(ExprOp::AND, topExponent, m.compare(ExprOp::CMP_EQ, mantissa, k(mantissaMask), u));
    return m.select(isNan, canonicalNan, value, f);
  }
  const Value isNan = m.logical(ExprOp::AND, topExponent, m.compare(ExprOp::CMP_NE, mantissa, k(0.0), u));
  const Value infinity = m.bitcast(m.binary(ExprOp::BIT_OR, sign, m.bitsConstant(0x7F800000ull, u), u), u, f);
  value = m.select(topExponent, infinity, value, f);
  return m.select(isNan, canonicalNan, value, f);
}

// The FLOAT32 value of an FP8 code (`code` a UINT8 value): types/float8.h's
// cpu_e4m3_2float / cpu_e5m2_2float, bit for bit.
template <typename Lane, typename Value>
Value composeFp8BitsToFloat(Lane& m, const Value& code, DataType from) {
  return composeSmallFloatBitsToFloat(m, code, conversion_detail::smallFloatFormatOfFp8(from));
}

// The FLOAT32 value of a HALF code (`code` a UINT16 value): types/float16.h's cpu_ihalf2float, bit for bit, for all 65536
// codes -- a subnormal is mantissa * 2^-24, an infinity keeps its sign, and every NaN is the canonical FLOAT32 NaN
// 0x7FFFFFFF (halfWidenedNanBits, ADR-0154). All integer arithmetic but one exact float product, so a lane with no f16 type
// (a Vulkan device without shaderFloat16 / storageBuffer16BitAccess, TypeLegalization::FP16_WIDEN_NARROW) widens HALF
// through this alone.
template <typename Lane, typename Value>
Value composeHalfBitsToFloat(Lane& m, const Value& code) {
  return composeSmallFloatBitsToFloat(m, code, conversion_detail::smallFloatFormatOfHalf());
}

// The UINT8 / UINT16 code of a FLOAT32 `x` in the small-float format `fmt`: float8_e4m3::assign(float) /
// float8_e5m2::assign(float) / types/float16.h's cpu_float2ihalf_rn, bit for bit (see the rule above): the one encode the FP8
// formats and HALF share.
template <typename Lane, typename Value>
Value composeFloatToSmallFloatBits(Lane& m, const Value& x, const conversion_detail::SmallFloatFormat& fmt) {
  const DataType f = DataType::FLOAT32, u = DataType::UINT32, i = DataType::INT32;
  const auto k = [&](double value) { return m.constant(value, u); };
  const auto bits = [&](uint64_t pattern) { return m.bitsConstant(pattern, u); };
  const int drop = 23 - fmt.mantissaBits;  // FLOAT32 mantissa bits below the format's mantissa
  const Value all = m.bitcast(x, f, u);
  const Value sign = m.binary(ExprOp::SHL, m.binary(ExprOp::SHR, all, k(31.0), u), k(fmt.signBit), u);
  const Value magnitude = m.binary(ExprOp::BIT_AND, all, bits(0x7FFFFFFFull), u);
  // Normal result: round the rebiased bits to nearest even at `drop`.
  const Value rebased = m.binary(ExprOp::SUB, magnitude, bits(static_cast<uint64_t>(127 - fmt.bias) << 23), u);
  const Value lsb = m.binary(ExprOp::BIT_AND, m.binary(ExprOp::SHR, rebased, k(drop), u), k(1.0), u);
  const Value normalCode = m.binary(
      ExprOp::SHR,
      m.binary(ExprOp::ADD, rebased,
               m.binary(ExprOp::ADD, bits((uint64_t{1} << (drop - 1)) - 1), lsb, u), u),
      k(drop), u);
  // Subnormal result: (implicit 1 | mantissa) >> s, rounded to nearest even,
  // s = 151 - bias - mantissaBits - exponent, clamped to 31 (a larger shift
  // already leaves 0 with a remainder below half). A carry out of the
  // subnormal range lands on the smallest normal's code by itself.
  const Value exponent = m.binary(ExprOp::SHR, magnitude, k(23.0), u);
  const Value shiftSigned = m.binary(ExprOp::SUB, m.constant(151.0 - fmt.bias - fmt.mantissaBits, i),
                                     m.bitcast(exponent, u, i), i);
  // Also clamped below to 1, so no lane ever forms an out-of-range shift for a
  // normal / infinite / NaN input, whose subnormal code is discarded anyway.
  Value shiftClamped =
      m.select(m.compare(ExprOp::CMP_GT, shiftSigned, m.constant(31.0, i), i), m.constant(31.0, i), shiftSigned, i);
  shiftClamped =
      m.select(m.compare(ExprOp::CMP_LT, shiftClamped, m.constant(1.0, i), i), m.constant(1.0, i), shiftClamped, i);
  const Value shift = m.bitcast(shiftClamped, i, u);
  const Value significand =
      m.binary(ExprOp::BIT_OR, m.binary(ExprOp::BIT_AND, magnitude, bits(0x7FFFFFull), u), bits(0x800000ull), u);
  const Value kept = m.binary(ExprOp::SHR, significand, shift, u);
  const Value remainder =
      m.binary(ExprOp::BIT_AND, significand, m.binary(ExprOp::SUB, m.binary(ExprOp::SHL, k(1.0), shift, u), k(1.0), u), u);
  const Value half = m.binary(ExprOp::SHL, k(1.0), m.binary(ExprOp::SUB, shift, k(1.0), u), u);
  const Value tieOdd = m.logical(ExprOp::AND, m.compare(ExprOp::CMP_EQ, remainder, half, u),
                                 m.compare(ExprOp::CMP_NE, m.binary(ExprOp::BIT_AND, kept, k(1.0), u), k(0.0), u));
  const Value roundsUp = m.logical(ExprOp::OR, m.compare(ExprOp::CMP_GT, remainder, half, u), tieOdd);
  const Value subnormalCode = m.select(roundsUp, m.binary(ExprOp::ADD, kept, k(1.0), u), kept, u);
  const uint64_t minNormal = static_cast<uint64_t>(128 - fmt.bias) << 23;  // 2^(1 - bias)
  const Value code = m.select(m.compare(ExprOp::CMP_GE, magnitude, bits(minNormal), u), normalCode, subnormalCode, u);
  Value result = m.binary(ExprOp::BIT_OR, sign, code, u);
  const Value isNan = m.compare(ExprOp::CMP_GT, magnitude, bits(0x7F800000ull), u);
  if (fmt.e4m3) {
    // Beyond 448 (0x43E00000) saturates; +-inf is the NaN of its sign.
    const Value saturated = m.binary(ExprOp::BIT_OR, sign, k(0x7E), u);
    result = m.select(m.compare(ExprOp::CMP_GT, magnitude, bits(0x43E00000ull), u), saturated, result, u);
    const Value signedNan = m.binary(ExprOp::BIT_OR, sign, k(0x7F), u);
    result = m.select(m.compare(ExprOp::CMP_EQ, magnitude, bits(0x7F800000ull), u), signedNan, result, u);
  } else {
    // From the overflow magnitude up (E5M2: 61440 = 0x47700000; HALF: 65520 = 0x477FF000), infinities included, is +-inf.
    const Value infinity = m.binary(ExprOp::BIT_OR, sign, k(static_cast<double>(fmt.infinityCode)), u);
    result = m.select(m.compare(ExprOp::CMP_GE, magnitude, bits(fmt.overflowMagnitude), u), infinity, result, u);
  }
  result = m.select(isNan, k(static_cast<double>(fmt.nanCode)), result, u);
  return m.convert(result, u, fmt.code);
}

// The UINT8 FP8 code of a FLOAT32 `x`: float8_e4m3::assign(float) /
// float8_e5m2::assign(float), bit for bit (see the rule above).
template <typename Lane, typename Value>
Value composeFloatToFp8Bits(Lane& m, const Value& x, DataType to) {
  return composeFloatToSmallFloatBits(m, x, conversion_detail::smallFloatFormatOfFp8(to));
}

// The UINT16 HALF code of a FLOAT32 `x`: types/float16.h's cpu_float2ihalf_rn, bit for bit. Round to nearest even once;
// a magnitude from 65520 up (and +-inf) is +-inf; a magnitude at or below 2^-25 is a signed zero; the subnormal range
// rounds on the shifted significand with its carry into the smallest normal; and every NaN is stored as the canonical
// 0x7FFF (ElementTypeInfo::canonicalNanBits, sign and payload dropped). The counterpart of composeHalfBitsToFloat.
template <typename Lane, typename Value>
Value composeFloatToHalfBits(Lane& m, const Value& x) {
  return composeFloatToSmallFloatBits(m, x, conversion_detail::smallFloatFormatOfHalf());
}

// FP8_NARROW: any non-BOOL numeric `x` of `from` into the UINT8 code of the FP8
// type `to`, as native's float8_* constructors do: a DOUBLE rounds to odd in
// FLOAT32 first (floatRoundedToOdd), HALF / BFLOAT16 widen exactly, an integer
// converts to FLOAT32 (static_cast<float>, round to nearest even), and an FP8
// source decodes to its FLOAT32 value.
template <typename Lane, typename Value>
Value composeToFp8Bits(Lane& m, const Value& x, DataType from, DataType to) {
  if (conversionRuleOf(from, to) != ConversionRule::FP8_NARROW && !conversion_detail::isFp8(from))
    conversion_detail::throwConversion("composeToFp8Bits: not a conversion into FP8");
  // A single initializer: a lane's Value need not be default-constructible
  // (mlx::core::array is not).
  const Value viaFloat = from == DataType::FLOAT32               ? x
                         : from == DataType::DOUBLE              ? composeRoundToOddDoubleToFloat(m, x)
                         : conversion_detail::isFp8(from)        ? composeFp8BitsToFloat(m, x, from)
                                                                 : m.convert(x, from, DataType::FLOAT32);
  return composeFloatToFp8Bits(m, viaFloat, to);
}

// An FP8 code into any float `to` (FLOAT_WIDEN from FP8): every FP8 value is
// exact in HALF, BFLOAT16, FLOAT32 and DOUBLE, so the decoded FLOAT32 converts
// exactly, with NaN pinned to the 16-bit target's canonical bits. Into an
// integer `to` (SATURATING_FLOAT_TO_INT from FP8): the exact FLOAT32 value under
// the float rule (types/saturating_cast.h's sd_cast): NaN -> 0, truncate, and
// +-inf or a magnitude past `to` saturates.
template <typename Lane, typename Value>
Value composeFromFp8Bits(Lane& m, const Value& code, DataType from, DataType to) {
  const Value value = composeFp8BitsToFloat(m, code, from);
  if (to == DataType::FLOAT32) return value;
  if (conversion_detail::isFp8(to)) return composeFloatToFp8Bits(m, value, to);
  if (elementTypeInfo(to).isInteger()) return composeSaturatingFloatToInt(m, value, DataType::FLOAT32, to);
  if (!elementTypeInfo(to).isFloat()) conversion_detail::throwConversion("composeFromFp8Bits: not a float target");
  return composePinCanonicalNan(m, value, DataType::FLOAT32, m.convert(value, DataType::FLOAT32, to), to);
}

// TO_BOOL of an FP8 code: x != 0, so both zeros are false and NaN is true.
template <typename Lane, typename Value>
Value composeFp8Truth(Lane& m, const Value& code) {
  const DataType b = DataType::UINT8;
  return m.compare(ExprOp::CMP_NE, m.binary(ExprOp::BIT_AND, code, m.constant(127.0, b), b), m.constant(0.0, b), b);
}

// FROM_BOOL into an FP8 type: the UINT8 code of 1 or +0.
template <typename Lane, typename Value>
Value composeBoolToFp8Bits(Lane& m, const Value& truth, DataType to) {
  const conversion_detail::Fp8Format fmt = conversion_detail::fp8FormatOf(to);
  const DataType b = DataType::UINT8;
  const double one = static_cast<double>(fmt.bias << fmt.mantissaBits);  // exponent = bias, mantissa 0
  return m.select(truth, m.constant(one, b), m.constant(0.0, b), b);
}

// An FP8 STORAGE_ROUND: the value float8_*'s constructor stores, read back
// exactly (composeToFp8Bits, then the decode), held in `compute` again.
template <typename Lane, typename Value>
Value composeFp8StorageRound(Lane& m, const Value& x, DataType compute, DataType storage) {
  const Value value = composeFp8BitsToFloat(m, composeToFp8Bits(m, x, compute, storage), storage);
  return compute == DataType::FLOAT32 ? value : m.convert(value, DataType::FLOAT32, compute);
}

// The INTEGRAL contract's DIV (KernelExpr.h; templatemath.h sd_quotient): C's
// truncating quotient with x / 0 = 0 and, for a signed type, MIN / -1 = MIN
// (the wrapped negation). Both undefined points divide by 1 instead, so the
// real division never traps.
template <typename Lane, typename Value>
Value composeIntegerQuotient(Lane& m, const Value& a, const Value& b, DataType type) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  if (!info.isInteger()) conversion_detail::throwConversion("composeIntegerQuotient: needs an integer type");
  const Value zero = m.constant(0.0, type), one = m.constant(1.0, type);
  const Value byZero = m.compare(ExprOp::CMP_EQ, b, zero, type);
  if (info.isUnsignedInteger()) {
    const Value quotient = m.binary(ExprOp::DIV, a, m.select(byZero, one, b, type), type);
    return m.select(byZero, zero, quotient, type);
  }
  const Value byMinusOne = m.compare(ExprOp::CMP_EQ, b, m.constant(-1.0, type), type);
  const Value undefined = m.logical(ExprOp::OR, byZero, byMinusOne);
  const Value quotient = m.binary(ExprOp::DIV, a, m.select(undefined, one, b, type), type);
  const Value wrapped = m.select(byMinusOne, m.binary(ExprOp::SUB, zero, a, type), quotient, type);
  return m.select(byZero, zero, wrapped, type);
}

// The INTEGRAL contract's ABS: the identity for an unsigned type; for a
// signed one the wrapped negation of a negative value (ABS(MIN) = MIN, as
// native's abs / llabs / `v < 0 ? -v : v` on the narrow types store).
// A BOOL value (0 / 1) is its own magnitude, as native's abs over bool.
template <typename Lane, typename Value>
Value composeIntegerAbs(Lane& m, const Value& x, DataType type) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  if (!info.isInteger() && !info.isBool()) conversion_detail::throwConversion("composeIntegerAbs: needs an integer type");
  if (info.isUnsignedInteger() || info.isBool()) return x;
  const Value zero = m.constant(0.0, type);
  return m.select(m.compare(ExprOp::CMP_LT, x, zero, type), m.binary(ExprOp::SUB, zero, x, type), x, type);
}

// The truncating quotient a / b of a nonzero divisor, exact over the whole of
// `type`, from the wrapping integer primitives alone: SHL, BIT_OR, SUB, the
// type's own unsigned order, a signed sign test, select and bitcast. For a
// lane whose own Divide is not exact at `type`'s width (a vendor Divide that
// converts its operands to f32 holds only 2^24), composeIntegerQuotient's DIV
// is this. Restoring long division over the magnitudes, one quotient bit per
// step from the top: the partial remainder r < |b| shifts in the next
// dividend bit, and subtracts |b| when r >= |b| -- or when the shift carried
// r's top bit out, since then the true r is 2^bits more and its wrapped
// difference is the exact remainder. A signed quotient negates the unsigned
// one once per negative operand, wrapping: MIN / -1 = MIN, as sd_quotient.
// The b = 0 and MIN / -1 points composeIntegerQuotient selects around give
// whatever this computes for its substituted divisor 1.
template <typename Lane, typename Value>
Value composeIntegerLongQuotient(Lane& m, const Value& a, const Value& b, DataType type) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  if (!info.isInteger()) conversion_detail::throwConversion("composeIntegerLongQuotient: needs an integer type");
  const int bits = info.valueBits;
  const DataType u = conversion_detail::unsignedOfWidth(bits);
  const DataType s = integerDataType(bits, true);
  const Value zero = m.constant(0.0, u), one = m.constant(1.0, u);
  const Value signedZero = m.constant(0.0, s);
  const auto topBit = [&](const Value& x) { return m.compare(ExprOp::CMP_LT, m.bitcast(x, u, s), signedZero, s); };
  const Value ua = m.bitcast(composeIntegerAbs(m, a, type), type, u);
  const Value ub = m.bitcast(composeIntegerAbs(m, b, type), type, u);
  Value r = zero, q = zero, n = ua;
  for (int step = 0; step < bits; ++step) {
    const Value carry = topBit(r);
    const Value next = m.select(topBit(n), one, zero, u);
    r = m.binary(ExprOp::BIT_OR, m.binary(ExprOp::SHL, r, one, u), next, u);
    n = m.binary(ExprOp::SHL, n, one, u);
    const Value below = m.compare(ExprOp::CMP_LT, r, ub, u);
    const Value reduced = m.binary(ExprOp::SUB, r, ub, u);
    r = m.select(carry, reduced, m.select(below, r, reduced, u), u);
    const Value bit = m.select(carry, one, m.select(below, zero, one, u), u);
    q = m.binary(ExprOp::BIT_OR, m.binary(ExprOp::SHL, q, one, u), bit, u);
  }
  if (info.isUnsignedInteger()) return q;
  const Value typeZero = m.constant(0.0, type);
  const Value magnitude = m.bitcast(q, u, type);
  const Value byA = m.select(m.compare(ExprOp::CMP_LT, a, typeZero, type),
                             m.binary(ExprOp::SUB, typeZero, magnitude, type), magnitude, type);
  return m.select(m.compare(ExprOp::CMP_LT, b, typeZero, type), m.binary(ExprOp::SUB, typeZero, byA, type), byA,
                  type);
}

// ops.h sdShiftLeft / sdShiftRight: the count read as an unsigned value of
// the operand's width, so a negative count is a count of bits(T) or more; such
// a count gives 0 (SHL, unsigned SHR) or the sign fill (signed SHR). The real
// shift only ever sees a count below bits(T).
template <typename Lane, typename Value>
Value composeIntegerShift(Lane& m, const Value& a, const Value& n, DataType type, bool left) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  if (!info.isInteger()) conversion_detail::throwConversion("composeIntegerShift: needs an integer type");
  const int bits = info.valueBits;
  const DataType u = conversion_detail::unsignedOfWidth(bits);
  const Value count = info.isUnsignedInteger() ? n : m.bitcast(n, type, u);
  const Value inRange = m.compare(ExprOp::CMP_LT, count, m.constant(static_cast<double>(bits), u), u);
  const Value clamped = m.select(inRange, n, m.constant(static_cast<double>(bits - 1), type), type);
  const Value shifted = m.binary(left ? ExprOp::SHL : ExprOp::SHR, a, clamped, type);
  // A signed SHR by bits(T) - 1 already is the sign fill.
  if (!left && !info.isUnsignedInteger()) return shifted;
  return m.select(inRange, shifted, m.constant(0.0, type), type);
}

// INTEGER_WRAP inside a wider register: `x`, held in the integer `carrier`
// (PTX keeps 8-bit values in 16-bit registers, ptxIntegerContainerBits; a
// vendor graph may compute a narrow type in a wider one), becomes the carrier
// value of `type`'s two's-complement wrap -- the low bits(type) bits,
// sign-extended for a signed `type`, zero-extended for an unsigned one -- the
// value native's narrow C++ type stores after the same arithmetic. The
// identity when the carrier is no wider than `type`. Signed: the low bits
// shifted to the top of the signed carrier and arithmetically back; unsigned:
// masked.
template <typename Lane, typename Value>
Value composeIntegerWrap(Lane& m, const Value& x, DataType type, DataType carrier) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  const ElementTypeInfo& held = elementTypeInfo(carrier);
  if (!info.isInteger() || !held.isInteger())
    conversion_detail::throwConversion("composeIntegerWrap: needs an integer type in an integer carrier");
  if (held.valueBits <= info.valueBits) return x;
  if (info.isUnsignedInteger()) {
    const double mask = static_cast<double>((uint64_t{1} << info.valueBits) - 1);
    return m.binary(ExprOp::BIT_AND, x, m.constant(mask, carrier), carrier);
  }
  const DataType signedCarrier = integerDataType(held.valueBits, true);
  const Value shift = m.constant(static_cast<double>(held.valueBits - info.valueBits), signedCarrier);
  const Value s = carrier == signedCarrier ? x : m.bitcast(x, carrier, signedCarrier);
  const Value wrapped =
      m.binary(ExprOp::SHR, m.binary(ExprOp::SHL, s, shift, signedCarrier), shift, signedCarrier);
  return carrier == signedCarrier ? wrapped : m.bitcast(wrapped, signedCarrier, carrier);
}

// ConversionRule::TO_BOOL (ExprOp::TRUTH) of `x`, held in `type`, decided
// on the representation so no comparison can flush it: a float is true unless
// its bits without the sign bit are all zero (NaN and every subnormal true,
// +-0 false -- the C++ conversion to bool, which no FTZ mode reaches); an
// integer is true when nonzero; a BOOL truth value is itself. A lane whose
// float comparisons honour subnormals may instead compose TRUTH as the plain
// CMP_NE against 0 (KernelExprMath.cpp's composeTruthCompare); a lane whose
// comparisons flush (DeviceProfile::floatEnvironment) must use this one.
// A raw predicate held in its storage byte passes that byte's integer type,
// never BOOL.
template <typename Lane, typename Value>
Value composeTruth(Lane& m, const Value& x, DataType type) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  if (info.isBool()) return x;
  if (info.isInteger()) return m.compare(ExprOp::CMP_NE, x, m.constant(0.0, type), type);
  if (!info.isFloat()) conversion_detail::throwConversion("composeTruth: needs a float, integer or BOOL value");
  const DataType u = conversion_detail::unsignedOfWidth(info.storageBits);
  const uint64_t magnitudeMask =
      info.storageBits >= 64 ? ~(uint64_t{1} << 63) : ((uint64_t{1} << (info.storageBits - 1)) - 1);
  const Value magnitude = m.binary(ExprOp::BIT_AND, m.bitcast(x, type, u), m.bitsConstant(magnitudeMask, u), u);
  return m.compare(ExprOp::CMP_NE, magnitude, m.constant(0.0, u), u);
}

// STORAGE_ROUND (declared above): the reference lane's round trip
// (ReferenceKernelLane.cpp exprStorageRound) -- `x` converted into `storage`
// by the framework rule (conversionRuleOf) and read back into `compute`. An
// integer storage saturates (SATURATING_FLOAT_TO_INT) and reads back exactly
// or rounds once (INTEGER_TO_FLOAT); a BOOL storage is x's truth (TO_BOOL: NaN
// true, +-0 false) read back as 1 or +0 (FROM_BOOL). A float storage no
// narrower than `compute` is the identity; a narrower one rounds once.
template <typename Lane, typename Value>
Value composeStorageRound(Lane& m, const Value& x, DataType compute, DataType storage) {
  if (conversion_detail::isFp8(storage)) return composeFp8StorageRound(m, x, compute, storage);
  const ElementTypeInfo& info = elementTypeInfo(storage);
  if (info.isBool())
    return m.select(composeTruth(m, x, compute), m.constant(1.0, compute), m.constant(0.0, compute), compute);
  if (info.isInteger())
    return composeIntegerToFloat(m, composeSaturatingFloatToInt(m, x, compute, storage), storage, compute);
  if (storage == compute || info.storageBits >= elementTypeInfo(compute).storageBits) return x;
  return m.convert(composeNarrowFloat(m, x, compute, storage), storage, compute);
}

// ExprOp::STORAGE_ROUND as the typed plan holds it (ADR-0161; KernelExpr.h: round to the op's storage dtype, then
// return to compute dtype), the one statement every lane lowers: `x`, held in `held` -- the type the node's
// operand holds when its statement reads it (ExprStatementArgs::operandTypeOf) -- rounded into `storage` and held
// in `compute`, the node's own type (its computeType scope, else the walk's compute type). An operand wider than
// `compute`, a 64-bit scope's value leaving through the barrier, rounds once from its own type (a DOUBLE into a
// 16-bit storage through odd in FLOAT32, composeNarrowFloat) and comes back in `compute`; one narrower, a gathered
// value still in its storage type, widens. The rounded value is a storage value, which `compute` holds exactly (a
// float storage is no wider than the float compute type; an integer storage reads back exactly or rounds once
// into it), so the return into `compute` is the lane's plain float conversion. An operand that is no float
// converts into `compute` first and rounds there. A `held` that is UNKNOWN or `compute` itself is
// composeStorageRound.
template <typename Lane, typename Value>
Value composeStorageRoundFrom(Lane& m, const Value& x, DataType held, DataType storage, DataType compute) {
  if (held == DataType::UNKNOWN || held == compute) return composeStorageRound(m, x, compute, storage);
  if (!elementTypeInfo(held).isFloat()) return composeStorageRound(m, m.convert(x, held, compute), compute, storage);
  return m.convert(composeStorageRound(m, x, held, storage), held, compute);
}

// The IEEE comparison `op` (CMP_LT / LE / GT / GE / EQ ordered -- false when
// either operand is NaN -- and CMP_NE unordered -- true then; -0 == +0) of `a`
// and `b`, both held in the float `type`, decided on their bit patterns so no
// comparison can flush a subnormal operand (FloatEnvironment::
// comparisonsPreserveSubnormals). Each operand's same-width signed integer
// pattern s gives its magnitude |s| = s & ~signBit and its order key
// (s < 0 ? -|s| : |s|): IEEE magnitudes order like their unsigned patterns,
// both zeros key to 0, and every subnormal keys to a distinct nonzero value.
// An operand is NaN exactly when |s| exceeds the infinity pattern. The keys and
// magnitudes are compared as integers, which no float environment reaches.
// The central walk (KernelExprEmitter.h's emitNode) emits every float CMP_*
// through this on a device whose comparisons flush; a lane needs only the
// ConversionLane primitives bitcast, bitsConstant, constant, binary(BIT_AND,
// SUB), compare (signed integers), select and logical(AND, OR).
template <typename Lane, typename Value>
Value composeIeeeCompareBits(Lane& m, ExprOp op, const Value& a, const Value& b, DataType type) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  if (!info.isFloat() || !info.hasInfinity || info.storageBits < 16)
    conversion_detail::throwConversion("composeIeeeCompareBits: needs an IEEE float type with infinities");
  const DataType s = integerDataType(info.storageBits, true);
  const uint64_t magnitudeMask =
      info.storageBits >= 64 ? ~(uint64_t{1} << 63) : ((uint64_t{1} << (info.storageBits - 1)) - 1);
  const uint64_t infinityBits = ((uint64_t{1} << info.exponentBits) - 1) << info.mantissaBits;
  const Value mask = m.bitsConstant(magnitudeMask, s);
  const Value infinity = m.bitsConstant(infinityBits, s);
  const Value zero = m.constant(0.0, s);
  const auto key = [&](const Value& bits, const Value& magnitude) {
    return m.select(m.compare(ExprOp::CMP_LT, bits, zero, s), m.binary(ExprOp::SUB, zero, magnitude, s), magnitude, s);
  };
  const Value bitsA = m.bitcast(a, type, s);
  const Value bitsB = m.bitcast(b, type, s);
  const Value magnitudeA = m.binary(ExprOp::BIT_AND, bitsA, mask, s);
  const Value magnitudeB = m.binary(ExprOp::BIT_AND, bitsB, mask, s);
  const Value keyA = key(bitsA, magnitudeA);
  const Value keyB = key(bitsB, magnitudeB);
  if (op == ExprOp::CMP_NE) {
    const Value unordered = m.logical(ExprOp::OR, m.compare(ExprOp::CMP_GT, magnitudeA, infinity, s),
                                      m.compare(ExprOp::CMP_GT, magnitudeB, infinity, s));
    return m.logical(ExprOp::OR, unordered, m.compare(ExprOp::CMP_NE, keyA, keyB, s));
  }
  switch (op) {
    case ExprOp::CMP_LT:
    case ExprOp::CMP_LE:
    case ExprOp::CMP_GT:
    case ExprOp::CMP_GE:
    case ExprOp::CMP_EQ: break;
    default: conversion_detail::throwConversion("composeIeeeCompareBits: not a comparison");
  }
  const Value ordered = m.logical(ExprOp::AND, m.compare(ExprOp::CMP_LE, magnitudeA, infinity, s),
                                  m.compare(ExprOp::CMP_LE, magnitudeB, infinity, s));
  return m.logical(ExprOp::AND, ordered, m.compare(op, keyA, keyB, s));
}

// ── 4. admission ──────────────────────────────────────────────────────────────

// What a lane's ConversionLane primitives can express, declared once per lane.
struct ConversionPrimitiveSupport {
  bool bitcast = false;    // same-width float <-> integer / signed <-> unsigned reinterpretation
  bool float64 = false;    // DOUBLE values
  bool integer64 = false;  // 64-bit integer values
  bool unsigned32 = false; // UINT32 values (bit patterns, shifts, converts)
  bool unsigned16 = false; // UINT16 values (BFLOAT16 / HALF bit patterns)
  // The lane holds FLOAT8 / FLOAT8_E5M2 storage as its UINT8 code and routes
  // every conversion from or to it through the FP8 compositions above
  // (composeToFp8Bits, composeFromFp8Bits, composeFp8Truth,
  // composeBoolToFp8Bits). Without it every FP8 conversion is rejected,
  // widening included: no backend's own FP8 element type is admitted.
  bool fp8 = false;
};

// Empty when a lane with `support` reproduces native's (from, to) conversion
// with its plain convert plus this header's compositions; otherwise why not,
// naming the lane. Covers every ConversionRule: UNDEFINED is always rejected;
// any conversion from or to FP8 needs ConversionPrimitiveSupport::fp8 plus
// BITCAST and UINT32; a rule whose composition needs BITCAST (round to odd,
// canonical NaN, the integer round-to-odd) is rejected without it.
std::string conversionRejection(DataType from, DataType to, const ConversionPrimitiveSupport& support,
                                const char* laneName);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CONVERSIONCOMPOSITIONS_H
