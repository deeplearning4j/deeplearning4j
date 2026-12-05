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

#ifndef LIBND4J_GRAPH_REFERENCE_REFERENCEARITHMETIC_H
#define LIBND4J_GRAPH_REFERENCE_REFERENCEARITHMETIC_H

// Elementwise arithmetic over RefValue (ADR-0141 reference lane).
// Every ExprOp statement RefWholeLane / RefStreamedLane maps reduces to one
// call here: decode each operand's elements through ReferenceValue.h's
// native bit<->C++ conversion, apply the op in native double (float path) or
// int64_t (integral path) arithmetic, re-encode. This is deliberately the
// most literal possible C++ restatement of each op -- the whole point of the
// reference lane is to disagree with a backend's fused/approximated/
// reordered implementation when the two are not actually equivalent.
//
// Conversions (WIDEN / NARROW / STORAGE_ROUND and every cast the harness
// drives) go through conversionRuleOf (ConversionCompositions.h) and the
// framework's own narrowing/widening constructors (types/float16.h,
// types/bfloat16.h) and saturating_cast.h -- never a bare static_cast --
// matching every compiled lane's own conversion policy (ADR-0154) instead of
// inventing a second one here.

#include <graph/kernelspec/ConversionCompositions.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/reference/ReferenceLibmAuthority.h>
#include <graph/reference/ReferenceValue.h>
#include <math/platformmath.h>
#include <system/common.h>
#include <types/bfloat16.h>
#include <types/float16.h>
#include <types/saturating_cast.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {
namespace reference {

// A literal the walk or template already resolved (ExprLiteral:
// KernelExprEmitter.h's ExprStatementArgs::resolvedLiteral, KernelTemplates.h's
// TensorTokenArgs::resolvedLiteral), for SCALAR_PARAM / CONST_F / FILL's
// `constant` alike: an integer is already `literal.bits`, the exact stored
// bit pattern at `literal.type` (the central resolveExprLiteral's one
// integralConstantBits call -- ReduceContract.h -- replaces what used to be
// this lane's own per-statement call, so a reduction's -inf/+inf sentinel is
// resolved exactly once instead of per lane); a float re-encodes
// `literal.value` through refEncodeFloat at that same type. No lane-local
// integralConstantBits / static_cast<int64_t> conversion remains here.
inline uint64_t literalBits(const ExprLiteral& literal) {
  return literal.integral ? literal.bits : refEncodeFloat(literal.value, literal.type);
}

// ── conversion execution ────────────────────────────────────────────────────

// `value` (already a double decode of some source element) saturating-cast
// to `to`'s integer range, returned as the int64_t refEncodeInt expects.
inline int64_t refSaturatingFloatToInt(double value, DataType to) {
  switch (to) {
    case DataType::INT8: return static_cast<int64_t>(sd::sd_cast<double, int8_t>(value));
    case DataType::UINT8: return static_cast<int64_t>(sd::sd_cast<double, uint8_t>(value));
    case DataType::INT16: return static_cast<int64_t>(sd::sd_cast<double, int16_t>(value));
    case DataType::UINT16: return static_cast<int64_t>(sd::sd_cast<double, uint16_t>(value));
    case DataType::INT32: return static_cast<int64_t>(sd::sd_cast<double, int32_t>(value));
    case DataType::UINT32: return static_cast<int64_t>(sd::sd_cast<double, uint32_t>(value));
    case DataType::INT64: return static_cast<int64_t>(sd::sd_cast<double, int64_t>(value));
    case DataType::UINT64: return static_cast<int64_t>(static_cast<uint64_t>(sd::sd_cast<double, uint64_t>(value)));
    default:
      THROW_EXCEPTION("refSaturatingFloatToInt: not an integer destination");
      return 0;
  }
}

// Native's integer -> floating conversion, applied to the integer itself.
// FLOAT32 and DOUBLE are the C conversion. HALF converts through FLOAT32
// (float16(long long)). BFLOAT16 rounds to odd from the integer
// (bfloat16(long long), round_to_odd.h). Converting through double first
// would round twice above 2^53.
template <typename I>
inline uint64_t refIntegerToFloat(I value, DataType to) {
  switch (to) {
    case DataType::FLOAT32: return refEncodeFloat(static_cast<double>(static_cast<float>(value)), to);
    case DataType::DOUBLE: return refEncodeFloat(static_cast<double>(value), to);
    case DataType::HALF: return static_cast<uint64_t>(float16(value).data.getX());
    case DataType::BFLOAT16: return static_cast<uint64_t>(bfloat16(value)._data);
    default: return refEncodeFloat(static_cast<double>(value), to);
  }
}

// One element of `x` (type `from`) converted to `to`, through conversionRuleOf
// and the native rule it names. Returns the encoded bits of the result in
// `to`'s storage.
inline uint64_t refConvertElement(uint64_t raw, DataType from, DataType to) {
  if (from == to) return raw;
  const ConversionRule rule = conversionRuleOf(from, to);
  switch (rule) {
    case ConversionRule::IDENTITY:
      return raw;
    case ConversionRule::TO_BOOL: {
      const bool nonZero = refIsIntegralType(from) ? refDecodeInt(raw, from) != 0 : refDecodeFloat(raw, from) != 0.0;
      return refEncodeInt(nonZero ? 1 : 0, DataType::BOOL);
    }
    case ConversionRule::FROM_BOOL: {
      const int64_t b = refDecodeInt(raw, DataType::BOOL);
      return refIsIntegralType(to) ? refEncodeInt(b, to) : refEncodeFloat(static_cast<double>(b), to);
    }
    case ConversionRule::INTEGER_WRAP:
      return refEncodeInt(refDecodeInt(raw, from), to);
    case ConversionRule::INTEGER_TO_FLOAT:
      // UINT64 values >= 2^63 do not fit refDecodeInt's int64_t; read the
      // unsigned magnitude for every unsigned source.
      if (refIsUnsignedType(from))
        return refIntegerToFloat(static_cast<unsigned long long>(static_cast<uint64_t>(refDecodeInt(raw, from))), to);
      return refIntegerToFloat(static_cast<long long>(refDecodeInt(raw, from)), to);
    case ConversionRule::FLOAT_WIDEN:
    case ConversionRule::FLOAT_NARROW:
      // Both rules delegate the actual rounding to `to`'s own converting
      // constructor (float16(double) / bfloat16(double) already round to
      // nearest even, rounding to odd through FLOAT32 first where the native
      // rule requires it); refEncodeFloat is that constructor call.
      return refEncodeFloat(refDecodeFloat(raw, from), to);
    case ConversionRule::SATURATING_FLOAT_TO_INT:
      return refEncodeInt(refSaturatingFloatToInt(refDecodeFloat(raw, from), to), to);
    case ConversionRule::FP8_NARROW: {
      // Native's float8_e4m3 / float8_e5m2 converting constructor (types/float8.h): a DOUBLE converts through the
      // float rounded to odd, every other source through static_cast<float>. refEncodeFloat is that constructor's
      // DOUBLE form. A FLOAT32 / HALF / BFLOAT16 / FP8 source decodes exactly to double, so its round-to-odd step is
      // the identity. An integer is exact in double up to 2^53, and one float would round (past 2^24) lies beyond
      // both FP8 ranges (float8.h's own note), so either rounding saturates (E4M3FN) or overflows (E5M2) alike. An
      // unsigned source is read as its unsigned magnitude, as INTEGER_TO_FLOAT reads it.
      if (refIsIntegralType(from)) {
        const int64_t integer = refDecodeInt(raw, from);
        const double value = refIsUnsignedType(from) ? static_cast<double>(static_cast<uint64_t>(integer))
                                                     : static_cast<double>(integer);
        return refEncodeFloat(value, to);
      }
      return refEncodeFloat(refDecodeFloat(raw, from), to);
    }
    case ConversionRule::UNDEFINED:
    default:
      THROW_EXCEPTION("reference lane: conversionRuleOf returned UNDEFINED for this (from, to) pair");
      return 0;
  }
}

// `x` converted elementwise to `to`, keeping its shape/invocations and
// relabeling its role (NARROW/WIDEN never change which positions a value
// holds, only the storage each element is held in).
inline RefValue refConvert(const RefValue& x, DataType to, RefRole role) {
  RefValue out = x;
  out.type = to;
  out.role = role;
  for (uint64_t& raw : out.bits) raw = refConvertElement(raw, x.type, to);
  return out;
}

// A reference lane token/role or operand contract the emitted program broke.
// The harness reports it per cell as CONTRACT_VIOLATION (ReferenceLaneHarness.cpp).
struct RefContractViolation : std::runtime_error {
  explicit RefContractViolation(const std::string& what) : std::runtime_error(what) {}
};

// The operands of one elementwise statement hold the same positions, or one of
// them is a single element broadcast to the other's. Any other pairing means
// the composition wired values of different extents into one statement.
inline void refRequireMatchingExtents(size_t lhs, size_t rhs, const char* statement) {
  if (lhs == rhs || lhs <= 1 || rhs <= 1) return;
  throw RefContractViolation(std::string("reference lane contract violation: ") + statement + " operands hold " +
                             std::to_string(lhs) + " and " + std::to_string(rhs) + " elements");
}

// Design item 4's binary ExprOp operand-type equality: ReferenceKernelLane.cpp's
// exprAdd/exprSub/exprMul/exprDiv/exprCompare/exprLogical/exprShr/exprLibmBinary
// (the ExprLaneTable<Lane> ADD/SUB/MUL/DIV/CMP_*/AND/OR/SHR/libm-binary rows)
// each call this before calling refApplyBinary, since KernelExprMath.cpp's own
// composition only ever pairs operands the central type system already
// aligned to the same storage type -- a mismatch here means an upstream
// composition skipped that alignment, not a legitimate heterogeneous pairing.
// Deliberately NOT inside refApplyBinary itself: that helper is also
// RefLaneCore's own native position-arithmetic primitive (add/subtract/
// multiply/divide/remainder/less/lessEqual/logicalAnd/logicalOr, always
// DataType::INT64/BOOL output regardless of input storage), a different,
// Index-typed algebra lossBroadcastFlatOffset and friends drive directly --
// not an ExprOp, and not this check's concern.
inline void refRequireOperandTypesEqual(DataType lhs, DataType rhs, const char* statement) {
  if (lhs == rhs) return;
  throw RefContractViolation(std::string("reference lane contract violation: ") + statement + " operands hold types " +
                             DataTypeUtils::asString(lhs) + " and " + DataTypeUtils::asString(rhs));
}

// ── mechanical token contract ───────────────────────────────────────────────
//
// Design item 4's token/role checks: refRequireToken below, wired into
// ReferenceKernelLane.cpp's WIDEN / NARROW / SELECT / storeTensor paths (the
// two-argument "expected"/"actual" strings vary per call site: SELECT's
// predicate checks role-and-type together, WIDEN/NARROW/storeTensor check
// the operand's `.type` against the declared type the statement's own args
// name, since each of those three statements' own operand `.role` varies
// legitimately by provenance -- see the call sites themselves);
// refRequireOperandTypesEqual above, wired into every binary ExprOp through
// refApplyBinary; refRequireAmbientCompute below, wired into every ExprOp
// statement that passes `lane.compute` as refApplyUnary/refApplyBinary's own
// computeType; refRequireStoreSpan below, wired into storeTensor; and the
// last two -- refRequirePositionSpan (OFFSET/IOTA) and
// refRequireCarriedTypesPreserved (LOOP/WHEN). RefContractViolation itself is
// declared above, with the operand extent check the elementwise statements
// share.
inline void refRequireToken(bool ok, const std::string& row, const char* token, const std::string& expected,
                            const std::string& actual) {
  if (ok) return;
  throw RefContractViolation("reference lane contract violation in row '" + row + "', token " + token +
                             ": expected " + expected + ", got " + actual);
}

// Design item 4's operand-vs-ambient-compute check: most ExprOp statement
// wrappers (ReferenceKernelLane.cpp's exprNeg/exprAbs/exprSqrt/exprBitNot/
// exprAdd/exprSub/exprMul/exprDiv/exprBitwise/exprShl/exprShr/exprLibmUnary/
// exprLibmBinary) pass `lane.compute` -- the row's own ambient compute type,
// never re-derived from the operand -- as refApplyUnary/refApplyBinary's
// computeType parameter. refRequireOperandTypesEqual only ever checks two
// operands against each other; nothing checked either one against the
// ambient type those statements are about to compute in, so a composed
// program that fed two operands which agree with each other but have both
// silently drifted from the row's own declared compute type reached no check
// at all. Exempt by construction, not by accident: a POSITION- or TRUTH-role
// operand (RefRole::POSITION / RefRole::TRUTH) is never expected to share
// the row's float/compute storage width (an index or a boolean is not an
// ambient-typed value), and an INT64-typed operand is always exempt too --
// the position-carrier CONST_F literal (ReferenceKernelLane.cpp's exprConstF,
// through literalBits/`literal.type` -- the walk's own resolveExprLiteral
// already renders a position carrier's ExprLiteral at INT64) deliberately
// renders at the position carrier's own INT64 width regardless of
// `lane.compute` (ADR-0154), and plain index/count arithmetic is INT64 by the
// same convention
// (RefLaneCore's own Index algebra). Anything else disagreeing with
// `ambientCompute` is exactly the generic shape of the historical
// indexreduce PTX defect this check closes: two operands that happened to
// agree with each other while both silently inheriting the wrong ambient
// type at a composed sub-graph boundary.
inline void refRequireAmbientCompute(DataType operandType, RefRole operandRole, DataType ambientCompute,
                                     const char* statement) {
  if (operandRole == RefRole::POSITION || operandRole == RefRole::TRUTH) return;
  if (operandType == DataType::INT64) return;
  if (operandType == ambientCompute) return;
  throw RefContractViolation(std::string("reference lane contract violation: ") + statement +
                             " operand holds type " + DataTypeUtils::asString(operandType) +
                             " but the row's ambient compute type is " + DataTypeUtils::asString(ambientCompute));
}

// Design item 4's storeTensor value-span check: the stored value must be
// either a single-element broadcast (every destination reads the same one
// element, the convention refApplyBinary/refSelect's own `size() == 1 ? 0 :
// i` ternary already uses) or hold exactly one element per destination
// `span` names. Anything else -- strictly between 1 and `span`, or past it --
// means an upstream composition wired a value of the wrong width into a
// store: today that silently read `value.bits[i]` past its own end for a
// too-narrow value (undefined behavior, not caught by value.bits.empty()'s
// own separate zero-fill convention, which this still honors since an empty
// value's elementCount is 0, never between 1 and span exclusive) or silently
// dropped every element past the first for a too-wide one -- exactly the
// open "stored value spans other lanes than its address" conv defect class.
inline void refRequireStoreSpan(size_t valueElements, size_t span, const char* statement) {
  if (valueElements == 0 || valueElements == 1 || valueElements == span) return;
  throw RefContractViolation(std::string("reference lane contract violation: ") + statement + " stores a value of " +
                             std::to_string(valueElements) + " element(s) into " + std::to_string(span) +
                             " destination(s)");
}

// OFFSET/IOTA span rejection: the same central rule a compiled lane's
// Emitter::iota/Emitter::offset enforce at emission (KernelTemplates.h's
// positionSpanRejection, requirePositionSpan) over the spans
// offsetComputedSpans computes. RefWholeLane's tokenIota and
// RefStreamedLane's tokenOffset build positions directly instead of going
// through Emitter, so they call this themselves. THROWs rather than letting
// a position a type cannot hold exactly wrap or truncate silently.
inline void refRequirePositionSpan(const char* token, DataType type, const std::vector<PositionSpan>& spans) {
  for (const PositionSpan& span : spans) {
    const std::string why = positionSpanRejection(type, span.first, span.second);
    if (!why.empty())
      throw RefContractViolation(std::string("reference lane contract violation, token ") + token + ": " + why);
  }
}

// LOOP/WHEN carried-type preservation: a loop- or branch-carried slot's
// dtype is fixed for the whole statement, the same invariant a compiled
// lane's loop-carried SSA register enforces structurally. `before` is the
// carried vector the round/branch read; `after` is what its body returned.
// THROWs on a count or per-slot type change instead of silently carrying
// the new type forward.
inline void refRequireCarriedTypesPreserved(const char* token, const std::vector<RefValue>& before,
                                            const std::vector<RefValue>& after) {
  if (before.size() != after.size())
    throw RefContractViolation(std::string("reference lane contract violation, token ") + token +
                               ": carried value count changed from " + std::to_string(before.size()) + " to " +
                               std::to_string(after.size()));
  for (size_t i = 0; i < before.size(); ++i) {
    if (before[i].type != after[i].type)
      throw RefContractViolation(std::string("reference lane contract violation, token ") + token + ": carried value " +
                                 std::to_string(i) + " changed type from " + DataTypeUtils::asString(before[i].type) +
                                 " to " + DataTypeUtils::asString(after[i].type));
  }
}

// ── elementwise unary / binary application ──────────────────────────────────
//
// `computeType` decides the path: integral (refIsIntegralType) decodes/
// recomputes through int64_t, otherwise through double. Every statement in
// ReferenceKernelLane.cpp that implements a plain ExprOp is one call to one
// of these with the op's own lambda.

template <typename FloatFn, typename IntFn>
inline RefValue refApplyUnary(const RefValue& x, DataType computeType, RefRole role, FloatFn floatOp, IntFn intOp) {
  RefValue out;
  out.type = computeType;
  out.role = role;
  out.invocations = x.invocations;
  out.tile = x.tile;
  out.bits.resize(x.bits.size());
  const bool integral = refIsIntegralType(computeType);
  for (size_t i = 0; i < x.bits.size(); ++i) {
    if (integral) {
      out.bits[i] = refEncodeInt(intOp(refDecodeInt(x.bits[i], x.type)), computeType);
    } else {
      out.bits[i] = refEncodeFloat(floatOp(refDecodeFloat(x.bits[i], x.type)), computeType);
    }
  }
  return out;
}

template <typename FloatFn, typename IntFn>
inline RefValue refApplyBinary(const RefValue& a, const RefValue& b, DataType computeType, RefRole role,
                               FloatFn floatOp, IntFn intOp) {
  RefValue out;
  out.type = computeType;
  out.role = role;
  out.invocations = a.invocations;
  out.tile = a.tile.empty() ? b.tile : a.tile;
  refRequireMatchingExtents(a.bits.size(), b.bits.size(), "binary");
  const size_t n = std::max(a.bits.size(), b.bits.size());
  out.bits.resize(n);
  const bool integral = refIsIntegralType(computeType);
  for (size_t i = 0; i < n; ++i) {
    const uint64_t rawA = a.bits.empty() ? 0 : a.bits[a.bits.size() == 1 ? 0 : i];
    const uint64_t rawB = b.bits.empty() ? 0 : b.bits[b.bits.size() == 1 ? 0 : i];
    if (integral) {
      out.bits[i] = refEncodeInt(intOp(refDecodeInt(rawA, a.type), refDecodeInt(rawB, b.type)), computeType);
    } else {
      out.bits[i] = refEncodeFloat(floatOp(refDecodeFloat(rawA, a.type), refDecodeFloat(rawB, b.type)), computeType);
    }
  }
  return out;
}

// A CMP_* comparison's own binary application. refApplyBinary's integral/
// float dispatch is driven by its `computeType` parameter, which it then
// also uses to both decode AND encode -- correct for ADD/SUB/MUL/... and for
// RefLaneCore's own Index algebra (RefLaneCore::less/lessEqual/logicalAnd/
// logicalOr), where the operand storage and the result storage are the same
// kind by construction (ambient compute, or always-INT64 positions). A
// comparison breaks that assumption on purpose: its operands can be float OR
// integer storage, but its result is always BOOL (an integral kind). Calling
// refApplyBinary with computeType = BOOL therefore always picked the integral
// decode path regardless of the operands' actual kind, so refDecodeInt was
// reached on a float-typed operand and threw "not an integral storage type"
// for every float comparison (e.g. sdLog1p's `eq(x, -1.0)`, sdMax/sdMin's
// `a > b` / `a < b` idioms, clipbyvalue's bounds checks) instead of ever
// reaching floatOp. This helper decodes by the OPERANDS' own kind
// (refIsIntegralType(a.type), matching refRequireOperandTypesEqual's prior
// check that a.type == b.type) and always encodes the 0/1 result into BOOL
// via refEncodeInt, independent of that decode kind.
template <typename FloatFn, typename IntFn>
inline RefValue refApplyCompare(const RefValue& a, const RefValue& b, RefRole role, FloatFn floatOp, IntFn intOp) {
  RefValue out;
  out.type = DataType::BOOL;
  out.role = role;
  out.invocations = a.invocations;
  out.tile = a.tile.empty() ? b.tile : a.tile;
  refRequireMatchingExtents(a.bits.size(), b.bits.size(), "compare");
  const size_t n = std::max(a.bits.size(), b.bits.size());
  out.bits.resize(n);
  const bool integral = refIsIntegralType(a.type);
  for (size_t i = 0; i < n; ++i) {
    const uint64_t rawA = a.bits.empty() ? 0 : a.bits[a.bits.size() == 1 ? 0 : i];
    const uint64_t rawB = b.bits.empty() ? 0 : b.bits[b.bits.size() == 1 ? 0 : i];
    const int64_t result = integral ? intOp(refDecodeInt(rawA, a.type), refDecodeInt(rawB, b.type))
                                     : static_cast<int64_t>(floatOp(refDecodeFloat(rawA, a.type), refDecodeFloat(rawB, b.type)));
    out.bits[i] = refEncodeInt(result, DataType::BOOL);
  }
  return out;
}

// p ? a : b, elementwise; `p` is a TRUTH value (decoded through the integral
// path regardless of a/b's own type). `row` is only ever used for
// refRequireToken's own error-message context (RefLaneCore::rowName, the
// bound dispatch's own DispatchKernel::name) -- never read by the arithmetic
// itself.
inline RefValue refSelect(const std::string& row, const RefValue& p, const RefValue& a, const RefValue& b) {
  // refRequireToken (design item 4, wired here): SELECT's own predicate must
  // be the TRUTH/BOOL kind every CMP_*/AND/OR/NOT/TRUTH statement produces,
  // never decoded unconditionally regardless of what `p` actually holds.
  // Every TRUTH-producing statement in this file (exprCompare/exprLogical/
  // exprNot/exprTruth/tokenBelow/tokenPrecedes) pairs RefRole::TRUTH with
  // DataType::BOOL together, always -- the historical "BOOL output beside a
  // float scalar arg" class is exactly a predicate that fails this pairing.
  refRequireToken(p.role == RefRole::TRUTH && p.type == DataType::BOOL, row, "SELECT_PREDICATE",
                  "TRUTH role, BOOL type",
                  std::string(refRoleName(p.role)) + " role, " + DataTypeUtils::asString(p.type) + " type");
  // Every other binary ExprOp statement (refRequireOperandTypesEqual's own doc
  // comment, above) requires its two operands to already share one storage
  // type before this point; SELECT had silently skipped that check and
  // labeled its result `a.type` regardless of what `b` actually held. A
  // mismatch here means an upstream composition skipped alignment, exactly
  // the same contract violation ADD/SUB/MUL/DIV/CMP/AND/OR/SHL/SHR already
  // fail closed on -- never a legitimate heterogeneous pairing this lane
  // should silently mislabel.
  refRequireOperandTypesEqual(a.type, b.type, "select");
  RefValue out;
  out.type = a.type;
  out.role = a.role;
  out.invocations = a.invocations;
  out.tile = a.tile;
  refRequireMatchingExtents(a.bits.size(), b.bits.size(), "select");
  refRequireMatchingExtents(p.bits.size(), std::max(a.bits.size(), b.bits.size()), "select predicate");
  const size_t n = std::max(p.bits.size(), std::max(a.bits.size(), b.bits.size()));
  out.bits.resize(n);
  for (size_t i = 0; i < n; ++i) {
    const uint64_t rawP = p.bits.empty() ? 0 : p.bits[p.bits.size() == 1 ? 0 : i];
    const bool cond = refDecodeInt(rawP, DataType::BOOL) != 0;
    const uint64_t rawA = a.bits.empty() ? 0 : a.bits[a.bits.size() == 1 ? 0 : i];
    const uint64_t rawB = b.bits.empty() ? 0 : b.bits[b.bits.size() == 1 ? 0 : i];
    out.bits[i] = cond ? rawA : rawB;
  }
  return out;
}

// One scalar fused multiply-add in `computeType`'s float path (CONTRACT's
// ascending-K chain, both the whole lane's own fold and the streamed lane's
// SERIAL_FMA expansion read this): double-precision std::fma when
// `computeType` is DOUBLE, single-precision std::fma (the accumulator stays a
// double register, rounded once per FMA the way a real FMA instruction
// would) otherwise.
inline double refFma(double a, double b, double c, DataType computeType) {
  if (computeType == DataType::DOUBLE) return std::fma(a, b, c);
  return static_cast<double>(std::fma(static_cast<float>(a), static_cast<float>(b), static_cast<float>(c)));
}

// ExprOp::FMA's own RefValue application: the ternary analog of
// refApplyBinary above, always through refFma's float path (FMA has no
// integral meaning -- KernelExpr.h -- so there is no intOp branch to
// dispatch on, unlike refApplyBinary/refApplyUnary). `computeType` both
// decodes and encodes, matching every other COMPUTE-role statement in this
// file (ADD/SUB/MUL/DIV via refApplyBinary); the caller already proved via
// refRequireAmbientCompute that a/b/c all share the lane's ambient compute
// type before this runs.
inline RefValue refApplyFma(const RefValue& a, const RefValue& b, const RefValue& c, DataType computeType) {
  RefValue out;
  out.type = computeType;
  out.role = RefRole::COMPUTE;
  out.invocations = a.invocations;
  out.tile = !a.tile.empty() ? a.tile : (!b.tile.empty() ? b.tile : c.tile);
  refRequireMatchingExtents(a.bits.size(), b.bits.size(), "fma");
  refRequireMatchingExtents(a.bits.size() != 0 ? a.bits.size() : b.bits.size(), c.bits.size(), "fma");
  const size_t n = std::max(a.bits.size(), std::max(b.bits.size(), c.bits.size()));
  out.bits.resize(n);
  for (size_t i = 0; i < n; ++i) {
    const uint64_t rawA = a.bits.empty() ? 0 : a.bits[a.bits.size() == 1 ? 0 : i];
    const uint64_t rawB = b.bits.empty() ? 0 : b.bits[b.bits.size() == 1 ? 0 : i];
    const uint64_t rawC = c.bits.empty() ? 0 : c.bits[c.bits.size() == 1 ? 0 : i];
    const double result =
        refFma(refDecodeFloat(rawA, a.type), refDecodeFloat(rawB, b.type), refDecodeFloat(rawC, c.type), computeType);
    out.bits[i] = refEncodeFloat(result, computeType);
  }
  return out;
}

// Integer DIV / FMOD's truncating-quotient edge cases (KernelExpr.h's
// INTEGRAL contract): x / 0 = 0, MIN / -1 = MIN, x mod 0 = x, MIN mod -1 = 0.
inline int64_t refIntDiv(int64_t a, int64_t b) {
  if (b == 0) return 0;
  if (b == -1 && a == std::numeric_limits<int64_t>::min()) return a;
  return a / b;
}
inline int64_t refIntRem(int64_t a, int64_t b) {
  if (b == 0) return a;
  if (b == -1 && a == std::numeric_limits<int64_t>::min()) return 0;
  return a % b;
}

// Unsigned counterpart of refIntDiv, for exprDiv's UINT64 compute path
// (ReferenceKernelLane.cpp): the operands have already been recovered to
// their TRUE unsigned magnitude (static_cast<uint64_t> of the int64_t
// refDecodeInt gave, the same bit-pattern recovery exprCompare/exprShr
// below already use), so the only INTEGRAL-contract edge case left is x / 0
// = 0 -- unsigned has no representable -1, so MIN / -1 never arises.
inline uint64_t refUIntDiv(uint64_t a, uint64_t b) {
  if (b == 0) return 0;
  return a / b;
}

// ── libm dispatch ────────────────────────────────────────────────────────────
//
// Every libm-backed unary/binary ExprOp (KernelExprMath.h exprMathFunction's
// arity != 0 set, SQRT excepted: SQRT is an exact IEEE primitive, mapped
// directly in ReferenceKernelLane.cpp) is evaluated through the reference
// lane's libm authority (ReferenceLibmAuthority.h/.cpp/.cu, ADR-0141
// W-next): refApplyLibmUnary/refApplyLibmBinary below decode a whole
// RefValue's elements once, hand them to
// refLibmAuthorityEvaluateUnary/Binary as a dense double batch, and
// re-encode once -- the per-compile-time-backend authority (CPU host loop /
// CUDA kernel / Vulkan native-op replay) decides which exact function
// computes each element, matching whichever one native itself calls for
// that leaf. The compute type is always FLOAT32 or DOUBLE for a
// libm-reachable node (never INTEGRAL: exprOpHasIntegralMeaning excludes
// every transcendental) -- refRequireLibmCompute below still enforces this
// before any batch call.
inline void refRequireLibmCompute(DataType compute, const char* what) {
  if (compute != DataType::FLOAT32 && compute != DataType::DOUBLE)
    THROW_EXCEPTION((std::string(what) + ": a libm node computes in FLOAT32 or DOUBLE, got " +
                     DataTypeUtils::asString(compute))
                        .c_str());
}

// EXP_SCALED(x, scale) = exp(x) * 2^scale (ExprOp::EXP_SCALED's own doc
// comment, KernelExpr.h). This oracle computes it independently of
// composeExpScaled/expCore (KernelExprMath.cpp) AND of the libm authority
// above: a plain double exp times an exact double power of two, never the
// Cody-Waite expansion under test and never routed through a native
// comparison, so a bug in either composition cannot hide behind a circular
// reference. Always double precision regardless of lane.compute, matching
// its behavior before this refactor.
inline double refLibmExpScaled(double x, double scale) { return sd::math::p_exp<double>(x) * std::exp2(scale); }

// `x` decoded once, handed to the authority as one batch call, re-encoded
// once -- mirroring refApplyUnary's shape minus the per-element callback
// (every other ExprOp statement in this file still goes through
// refApplyUnary/refApplyBinary directly; only the libm leaves need a batch
// authority call instead of an inline lambda).
inline RefValue refApplyLibmUnary(const RefValue& x, ExprOp op, DataType computeType) {
  refRequireLibmCompute(computeType, "refApplyLibmUnary");
  RefValue out;
  out.type = computeType;
  out.role = RefRole::COMPUTE;
  out.invocations = x.invocations;
  out.tile = x.tile;
  const size_t n = x.bits.size();
  out.bits.resize(n);
  std::vector<double> in(n), result(n);
  for (size_t i = 0; i < n; ++i) in[i] = refDecodeFloat(x.bits[i], x.type);
  refLibmAuthorityEvaluateUnary(op, computeType, in.data(), result.data(), n);
  for (size_t i = 0; i < n; ++i) out.bits[i] = refEncodeFloat(result[i], computeType);
  return out;
}

// Binary analog: decodes a/b through refApplyBinary's own broadcast
// convention (bits.size() == 1 ? 0 : i) before building the two dense
// arrays the batch call needs.
inline RefValue refApplyLibmBinary(const RefValue& a, const RefValue& b, ExprOp op, DataType computeType) {
  refRequireLibmCompute(computeType, "refApplyLibmBinary");
  RefValue out;
  out.type = computeType;
  out.role = RefRole::COMPUTE;
  out.invocations = a.invocations;
  out.tile = a.tile.empty() ? b.tile : a.tile;
  refRequireMatchingExtents(a.bits.size(), b.bits.size(), "libm-binary");
  const size_t n = std::max(a.bits.size(), b.bits.size());
  out.bits.resize(n);
  std::vector<double> inA(n), inB(n), result(n);
  for (size_t i = 0; i < n; ++i) {
    const uint64_t rawA = a.bits.empty() ? 0 : a.bits[a.bits.size() == 1 ? 0 : i];
    const uint64_t rawB = b.bits.empty() ? 0 : b.bits[b.bits.size() == 1 ? 0 : i];
    inA[i] = refDecodeFloat(rawA, a.type);
    inB[i] = refDecodeFloat(rawB, b.type);
  }
  refLibmAuthorityEvaluateBinary(op, computeType, inA.data(), inB.data(), result.data(), n);
  for (size_t i = 0; i < n; ++i) out.bits[i] = refEncodeFloat(result[i], computeType);
  return out;
}

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_REFERENCE_REFERENCEARITHMETIC_H
