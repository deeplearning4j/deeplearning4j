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

#ifndef LIBND4J_TRITON_IR_BUILDER_INTERNAL_H
#define LIBND4J_TRITON_IR_BUILDER_INTERNAL_H

#include <config.h>

#if HAVE_TRITON

#include <array/NDArray.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/ElementTypeMlir.h>
#include <graph/kernelspec/IndexWidth.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/kernelspec/KernelExprMlirEmitter.h>
#include <system/common.h>
#include <types/saturating_cast.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// MLIR core
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinTypes.h>

// Triton MLIR dialect
#include <triton/Dialect/Triton/IR/Dialect.h>
#include <triton/Dialect/Triton/IR/Types.h>

// Standard MLIR dialects
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <graph/kernelspec/MlirNarrowing.h>
#include <graph/gpu/TritonTargetDispatch.h>
#include <graph/gpu/TritonTargetTraits.h>

namespace sd {
namespace graph {
namespace ir_builder_internal {

// ─── Power-of-two helpers ───────────────────────────────────────────────────

inline int nextPow2AtLeastOne(int value) {
  if (value <= 1) return 1;
  int p = 1;
  while (p < value && p < (1 << 30)) p <<= 1;
  return p;
}

inline int clampPow2(int value, int minPow2, int maxPow2) {
  int v = std::max(minPow2, std::min(value, maxPow2));
  if (v & (v - 1)) {
    int p = 1;
    while (p < v && p < (1 << 30)) p <<= 1;
    v = p;
  }
  if (v > maxPow2) v = maxPow2;
  if (v < minPow2) v = minPow2;
  return v;
}

// ─── Type classification helpers ────────────────────────────────────────────

inline mlir::Type getElementType(mlir::Value val) {
  if (auto tensorTy = mlir::dyn_cast<mlir::RankedTensorType>(val.getType()))
    return tensorTy.getElementType();
  return val.getType();
}

inline bool isFloatType(mlir::Type type) {
  if (auto tensorTy = mlir::dyn_cast<mlir::RankedTensorType>(type))
    type = tensorTy.getElementType();
  return mlir::isa<mlir::FloatType>(type);
}

inline bool isIntegerType(mlir::Type type) {
  if (auto tensorTy = mlir::dyn_cast<mlir::RankedTensorType>(type))
    type = tensorTy.getElementType();
  return type.isSignlessInteger();
}

inline bool isBoolType(mlir::Type type) {
  if (auto tensorTy = mlir::dyn_cast<mlir::RankedTensorType>(type))
    type = tensorTy.getElementType();
  return type.isInteger(1);
}

inline int getFloatBitWidth(mlir::Type type) {
  if (auto ft = mlir::dyn_cast<mlir::FloatType>(type)) return ft.getWidth();
  return 0;
}

// The narrowing helpers' bitcast (kernelspec::KspecBitcast): Triton
// reinterprets bits through tt.bitcast.
inline mlir::Value tritonBitcast(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value value, mlir::Type type) {
  return builder.create<mlir::triton::BitcastOp>(loc, type, value);
}

// The C math function the shared KernelSpec table names for `op`
// (kernelspec::exprMathFunction), called through an opaque external symbol:
// `target`'s extern-math prefix (TritonTargetTraits::externMathPrefix) plus
// the libm name. On NVIDIA this is the libdevice entry point nvcc links for
// native's own call (__nv_ + name); on CPU the prefix is empty and the bare
// libm name resolves through the CPU Triton JIT's shared host runtime
// symbol table (TritonTargetTraits.h's externMathPrefix doc). `type` is the
// result, f32 or f64 or a tensor of either, and picks the width.
inline mlir::Value emitLibdeviceMath(mlir::OpBuilder& builder, mlir::Location loc, kernelspec::ExprOp op,
                                     mlir::Type type, mlir::ValueRange operands, TritonGpuTarget target) {
  const kernelspec::ExprMathFunction& fn = kernelspec::exprMathFunction(op);
  if (!fn) THROW_EXCEPTION("emitLibdeviceMath: the ExprOp has no C math function");
  mlir::Type element = type;
  if (auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(type)) element = tensor.getElementType();
  if (!element.isF32() && !element.isF64()) THROW_EXCEPTION("emitLibdeviceMath: libdevice math is f32 or f64 only");
  // ADR-0196: LOG10 / LOG2 (and binary32 EXP / TANH) name the project's own leaves (sd_log10f / sd_log2f /
  // sd_expf / sd_tanhf), which only the CPU target's host runtime symbol table binds. No GPU library defines
  // them: a GPU target composes them in TTIR (TritonKernelExprLane.cpp) and must never reach here with them.
  if (target != TritonGpuTarget::CPU &&
      (op == kernelspec::ExprOp::LOG10 || op == kernelspec::ExprOp::LOG2 ||
       (element.isF32() && (op == kernelspec::ExprOp::EXP || op == kernelspec::ExprOp::TANH))))
    THROW_EXCEPTION("emitLibdeviceMath: project leaf (LOG10/LOG2 or f32 EXP/TANH); a GPU target composes it, "
                    "it has no library symbol for it (ADR-0196)");
  if (static_cast<int>(operands.size()) != fn.arity)
    THROW_EXCEPTION("emitLibdeviceMath: operand count differs from the math function's arity");
  const std::string symbol =
      std::string(TritonTargetTraits::externMathPrefix(target)) + (element.isF64() ? fn.f64 : fn.f32);
  return builder
      .create<mlir::triton::ExternElementwiseOp>(loc, type, operands, /*libname=*/"", /*libpath=*/"", symbol,
                                                 /*pure=*/true)
      .getResult();
}

// ─── Saturating float -> integer narrowing ───────────────────────────────
// ConversionCompositions.h's composeSaturatingFloatToInt is the one definition
// of sd::saturatingFloatToInt (types/saturating_cast.h) every lane now calls
// (ADR-0154); this instantiates it over MlirConversionLane with Triton's
// tt.bitcast-capable bitcast instead of re-deriving the NaN/clamp/patch-max
// sequence locally. `type` is the mlir element kind composeSaturatingFloatToInt
// cannot recover by itself (f16 and bf16 share bit width 16).
inline DataType tritonFloatElementDataType(mlir::FloatType type) {
  // Routed through the one float mlir::Type -> DataType mapping
  // (kernelspec::kspecFloatDataType, ElementTypeMlir.h) instead of a second,
  // hand-rolled copy that silently stopped at HALF/BFLOAT16/FLOAT32/DOUBLE:
  // that map already answers the two FP8 formats (Float8E4M3FNType /
  // Float8E5M2Type) a lane meets only as storage it bitcasts, which this
  // function used to throw on instead of recognizing.
  const DataType result = kernelspec::kspecFloatDataType(type);
  if (result == DataType::UNKNOWN) THROW_EXCEPTION("tritonFloatElementDataType: unsupported float width");
  return result;
}

// `dstType` is the already-shaped target (scalar IntegerType or a
// RankedTensorType of one) that the caller passes straight through to
// castTo's own target; `val`'s element type is the float source (f16/bf16/
// f32/f64, tensor or scalar -- composeSaturatingFloatToInt handles both forms
// identically through MlirConversionLane's shapeLike).
inline mlir::Value tritonSaturatingFloatToInt(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value val,
                                               mlir::Type dstType, bool unsignedDestination) {
  mlir::Type dstElem = dstType;
  if (auto t = mlir::dyn_cast<mlir::RankedTensorType>(dstElem)) dstElem = t.getElementType();
  const int dstBits = dstElem.getIntOrFloatBitWidth();
  mlir::FloatType srcFloat = mlir::cast<mlir::FloatType>(getElementType(val));
  const DataType from = tritonFloatElementDataType(srcFloat);
  const DataType to = kernelspec::integerDataType(dstBits, !unsignedDestination);
  if (to == DataType::UNKNOWN) {
    THROW_EXCEPTION("tritonSaturatingFloatToInt: destination bit width is not 8/16/32/64");
    return val;
  }
  kernelspec::MlirConversionLane lane{builder, loc, val.getType(), tritonBitcast};
  return kernelspec::composeSaturatingFloatToInt<kernelspec::MlirConversionLane, mlir::Value>(lane, val, from, to);
}

// ─── Signedness of both ends of a cast ──────────────────────────────────────
//
// Triton's integer MLIR types are signless (TritonIRBuilder_types.cpp maps
// UINT8/16/32/64 to the same i8/i16/i32/i64 as INT8/16/32/64; BOOL maps to
// i1), so neither a Value's MLIR type nor the destination mlir::Type can ever
// answer "is this logically unsigned?" -- only the real sd::DataType at each
// end of the cast knows that. castTo takes this explicitly instead of
// guessing. `of()` reads the central element table's ElementTypeInfo::
// isUnsignedInteger (ElementTypeTable.h, ADR-0154) -- true for exactly
// UINT8/16/32/64, the same domain DataTypeUtils::isU named locally -- so
// there is one definition of "unsigned," not two. `none()` is for casts
// that are provably float <-> float, where neither field is ever read;
// name every such call site with it explicitly rather than leaving the
// default unstated.
struct TritonCastSignedness {
  bool sourceUnsigned = false;
  bool destinationUnsigned = false;

  static constexpr TritonCastSignedness none() { return {}; }
  static TritonCastSignedness of(DataType sourceDtype, DataType destinationDtype) {
    return {kernelspec::elementTypeInfo(sourceDtype).isUnsignedInteger(),
            kernelspec::elementTypeInfo(destinationDtype).isUnsignedInteger()};
  }
};

// ─── Shared element-kind classification for castTo ──────────────────────────
//
// One decision function for "what kind of thing is this MLIR element type,"
// used by both the scalar and the tensor dispatch of castTo below (and by
// castToElemwise, which both call into). Before this fix the two paths
// independently re-derived float/bool/int classification and drifted: the
// tensor path special-cased bool (zero-extend to int, `!= 0` to bool,
// UIToFPOp to float) and the scalar path did not, so a scalar BOOL silently
// fell into the ordinary integer branches (SIToFPOp read `true` as -1.0, not
// 1.0; ExtSIOp sign-extended it to -1, not 1; a float source into a scalar
// i1 destination went into the saturating integer narrowing instead of a
// `!= 0.0` compare). Routing both paths through this one function and
// through castToElemwise makes that drift impossible to reintroduce.
struct TritonElemKind {
  bool isFloatKind = false;
  bool isBoolKind = false;
  bool isIntKind = false;  // integer, excluding bool

  static TritonElemKind of(mlir::Type t) {
    TritonElemKind k;
    k.isFloatKind = mlir::isa<mlir::FloatType>(t);
    if (!k.isFloatKind) {
      k.isBoolKind = t.isInteger(1);
      k.isIntKind = t.isIntOrIndex() && !k.isBoolKind;
    }
    return k;
  }
};

// Shared elementwise cast core for castTo's scalar and tensor dispatch below.
// `resultType` is the shape-correct destination for every op this emits (a
// bare mlir::Type for the scalar path, the already-built RankedTensorType
// for the tensor path); `broadcast(scalar)` turns a bare scalar Value into
// whatever shape `resultType` needs (identity for the scalar path, a
// splatted tensor for the tensor path). This is the one place the
// float/bool/int decision happens for a cast; both castTo entry points below
// call into it instead of repeating the decision per path.
template <typename BroadcastFn>
inline mlir::Value castToElemwise(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value val,
                                   mlir::Type srcElemType, mlir::Type dstElemType, mlir::Type resultType,
                                   TritonCastSignedness signedness, BroadcastFn broadcast) {
  const TritonElemKind src = TritonElemKind::of(srcElemType);
  const TritonElemKind dst = TritonElemKind::of(dstElemType);

  if (src.isFloatKind && dst.isFloatKind) {
    // float → float: the central rule (ConversionCompositions.h). A widening
    // is exact; a narrowing (including f16 <-> bf16, through f32) is
    // composeNarrowFloat -- rounded once (a DOUBLE into a 16-bit float rounds
    // to odd in FLOAT32 first), every NaN the target's canonical bits.
    const DataType from = kernelspec::kspecFloatDataType(srcElemType);
    const DataType to = kernelspec::kspecFloatDataType(dstElemType);
    kernelspec::MlirConversionLane conv{builder, loc, val.getType(), tritonBitcast};
    switch (kernelspec::conversionRuleOf(from, to)) {
      // The central float -> float dispatch (composeFloatConversion, ADR-0154). A HALF NaN
      // widens to its one canonical NaN: Triton's CPU/AMD/Intel targets lower extf to a
      // payload-keeping conversion.
      case kernelspec::ConversionRule::IDENTITY:
      case kernelspec::ConversionRule::FLOAT_WIDEN:
      case kernelspec::ConversionRule::FLOAT_NARROW: return kernelspec::composeFloatConversion(conv, val, from, to);
      default:
        THROW_EXCEPTION(("Triton castTo: no float conversion rule " +
                         std::string(kernelspec::conversionRuleName(kernelspec::conversionRuleOf(from, to)))).c_str());
        return val;
    }
  }
  if (src.isFloatKind && !dst.isFloatKind) {
    if (dst.isBoolKind) {
      // float → bool: the C++ conversion to bool, decided on the bits
      // (composeTruth), so a device whose comparisons flush never reads a
      // subnormal as false.
      const DataType from = kernelspec::kspecFloatDataType(srcElemType);
      if (from == DataType::UNKNOWN) THROW_EXCEPTION("Triton castTo: float -> bool from an unmapped float type");
      kernelspec::MlirConversionLane conv{builder, loc, val.getType(), tritonBitcast};
      return kernelspec::composeTruth<kernelspec::MlirConversionLane, mlir::Value>(conv, val, from);
    }
    // Saturating float → integer narrowing (NaN -> 0, clamp to the
    // destination range by its real signedness, +-inf saturates).
    return tritonSaturatingFloatToInt(builder, loc, val, resultType, signedness.destinationUnsigned);
  }
  if (!src.isFloatKind && dst.isFloatKind) {
    if (src.isBoolKind || signedness.sourceUnsigned)
      return builder.create<mlir::arith::UIToFPOp>(loc, resultType, val);
    // One rounding, as static_cast<float>(int64_t): an i64 -> f64 -> f32
    // detour rounds twice above 2^53.
    return builder.create<mlir::arith::SIToFPOp>(loc, resultType, val);
  }
  // integer/bool → integer/bool
  if (src.isBoolKind && !dst.isBoolKind) {
    // bool → int: zero-extend (true == 1 at every width, never -1 -- the
    // bug an ordinary ExtSIOp or SIToFPOp would reintroduce here).
    return builder.create<mlir::arith::ExtUIOp>(loc, resultType, val);
  }
  if (!src.isBoolKind && dst.isBoolKind) {
    // int → bool: != 0
    auto zeroScalar = builder.create<mlir::arith::ConstantOp>(loc, srcElemType, builder.getIntegerAttr(srcElemType, 0));
    mlir::Value zero = broadcast(zeroScalar);
    return builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, val, zero);
  }
  if (src.isBoolKind && dst.isBoolKind) return val;  // same type; callers already short-circuit this
  int srcBits = srcElemType.getIntOrFloatBitWidth();
  int dstBits = dstElemType.getIntOrFloatBitWidth();
  if (srcBits == dstBits) return val;  // no-op for same-width integer cast
  if (dstBits > srcBits) {
    // Sign- or zero-extend by the SOURCE's real signedness -- Triton's
    // integer types are signless, so this is the only place that knows.
    // An unconditional ExtSIOp here turned UINT8 255 into INT32 -1 instead
    // of 255.
    return signedness.sourceUnsigned ? builder.create<mlir::arith::ExtUIOp>(loc, resultType, val).getResult()
                                      : builder.create<mlir::arith::ExtSIOp>(loc, resultType, val).getResult();
  }
  return builder.create<mlir::arith::TruncIOp>(loc, resultType, val);
}

// ─── Universal type cast: cast any value to target element type ─────────────
//
// `signedness` carries the logical signedness of both ends (see
// TritonCastSignedness above): Triton's integer MLIR types are signless, so
// `targetElemType` and val's own MLIR type can never say whether an integer
// side is UINT or INT, or BOOL vs. a plain 1-bit int. Every call site derives
// this from the real sd::DataType in play; TritonCastSignedness::none() is
// only for casts that are provably float <-> float.
inline mlir::Value castTo(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value val, mlir::Type targetElemType,
                           TritonCastSignedness signedness) {
  // A 16-bit float is reached from an integer through f32, as
  // types/float16.h and types/bfloat16.h construct it. An integer of 32 or
  // more bits bound for bfloat16 narrows to the float rounded to odd
  // (types/round_to_odd.h), so the value rounds once; any other integer is
  // exact in f32 or past float16's range. A float source needs nothing here:
  // castToElemwise's float -> float branch is composeNarrowFloat, which rounds
  // an f64 through the odd f32 itself.
  {
    auto sourceElemType = getElementType(val);
    auto targetFloat = mlir::dyn_cast<mlir::FloatType>(targetElemType);
    const bool sourceInteger = sourceElemType.isIntOrIndex() && !sourceElemType.isInteger(1);
    if (sourceInteger && kernelspec::kspecNarrowsThroughOddFloat(sourceElemType, targetFloat)) {
      // The integer source's real signedness must flow through here: this
      // used to hardcode sourceUnsigned=false, so a UINT32/UINT64 source
      // narrowing to bf16/f16 rounded as if it were signed.
      mlir::Value viaF32 =
          kernelspec::kspecIntegerToF32RoundedToOdd(builder, loc, val, signedness.sourceUnsigned, tritonBitcast);
      // viaF32 is f32 and targetElemType is float (kspecNarrowsThroughOddFloat
      // only matches when targetFloat is non-null) -- provably float <-> float.
      return castTo(builder, loc, viaF32, targetElemType, TritonCastSignedness::none());
    }
    if (targetFloat && targetFloat.getWidth() < 32 && sourceInteger) {
      // The inner cast is int -> f32 and must carry the real source
      // signedness through (the same SIToFPOp/UIToFPOp choice as below); the
      // outer cast is f32 -> f32-or-narrower and never reaches an integer
      // branch, so it is provably float <-> float.
      mlir::Value viaF32 = castTo(builder, loc, val, builder.getF32Type(), signedness);
      return castTo(builder, loc, viaF32, targetElemType, TritonCastSignedness::none());
    }
  }
  auto tensorTy = mlir::dyn_cast<mlir::RankedTensorType>(val.getType());
  if (!tensorTy) {
    // Scalar (non-tensor) cast path — e.g. scalar i64 loaded from a !tt.ptr<i64>
    // must be cast to f32 before use in arith.addf / arith.mulf etc.
    auto srcType = val.getType();
    if (srcType == targetElemType) return val;
    auto broadcast = [](mlir::Value scalarVal) -> mlir::Value { return scalarVal; };
    return castToElemwise(builder, loc, val, srcType, targetElemType, targetElemType, signedness, broadcast);
  }
  auto srcElemType = tensorTy.getElementType();
  if (srcElemType == targetElemType) return val;

  auto targetTensorType = mlir::RankedTensorType::get(tensorTy.getShape(), targetElemType);
  auto broadcast = [&](mlir::Value scalarVal) -> mlir::Value {
    auto splatTy = mlir::RankedTensorType::get(tensorTy.getShape(), srcElemType);
    return builder.create<mlir::triton::SplatOp>(loc, splatTy, scalarVal);
  };
  return castToElemwise(builder, loc, val, srcElemType, targetElemType, targetTensorType, signedness, broadcast);
}

// Promote a value to at least f32 for math ops. Leaves f64 as-is.
// `signedness` is the real sd::DataType-derived signedness of `val`'s source
// (see TritonCastSignedness above); it only matters for the integer/bool
// branch below, but there is no default -- every caller must state it, even
// if `val` happens to be float at that call site, so adding a new integer
// caller later cannot silently fall back to "signed."
inline mlir::Value promoteToFloat(mlir::OpBuilder& builder, mlir::Location loc,
                                   mlir::Value val, TritonCastSignedness signedness) {
  auto elemType = getElementType(val);
  if (mlir::isa<mlir::FloatType>(elemType)) {
    // Already float — widen f16/bf16 to f32 for precision. Provably float <-> float.
    if (getFloatBitWidth(elemType) < 32) {
      return castTo(builder, loc, val, builder.getF32Type(), TritonCastSignedness::none());
    }
    return val;
  }
  // Integer/bool → f32: signedness.sourceUnsigned picks UIToFPOp vs. SIToFPOp.
  return castTo(builder, loc, val, builder.getF32Type(), signedness);
}

// Find the common float type for binary ops (promote both to the wider float)
inline mlir::Type commonFloatType(mlir::OpBuilder& builder, mlir::Value lhs, mlir::Value rhs) {
  auto lhsElem = getElementType(lhs);
  auto rhsElem = getElementType(rhs);
  bool lhsF = mlir::isa<mlir::FloatType>(lhsElem);
  bool rhsF = mlir::isa<mlir::FloatType>(rhsElem);

  if (lhsF && rhsF) {
    int lhsBits = getFloatBitWidth(lhsElem);
    int rhsBits = getFloatBitWidth(rhsElem);
    int maxBits = lhsBits >= rhsBits ? lhsBits : rhsBits;
    // Match native precision: nd4j's float16/bfloat16 operators always promote
    // to float32 for computation (SD_NATIVE_HALFS is not defined). Promote to
    // at least f32 so Triton binary ops match native per-op precision.
    if (maxBits < 32) return builder.getF32Type();
    return lhsBits >= rhsBits ? lhsElem : rhsElem;
  } else if (lhsF) {
    return getFloatBitWidth(lhsElem) >= 32 ? lhsElem : builder.getF32Type();
  } else if (rhsF) {
    return getFloatBitWidth(rhsElem) >= 32 ? rhsElem : builder.getF32Type();
  }
  return builder.getF32Type();
}

// Find the common integer type for binary int ops
inline mlir::Type commonIntType(mlir::Value lhs, mlir::Value rhs) {
  auto lhsElem = getElementType(lhs);
  auto rhsElem = getElementType(rhs);
  int lhsBits = lhsElem.getIntOrFloatBitWidth();
  int rhsBits = rhsElem.getIntOrFloatBitWidth();
  return lhsBits >= rhsBits ? lhsElem : rhsElem;
}

// ─── Index width selection (module/section prologues) ──────────────────────
// Whether a fused module/section prologue (pid, tl.arange, the n_elements
// mask compare, and every downstream domain offset derived from it) must use
// i64 arithmetic instead of the default i32. This is the kernelspec
// index-width rule's count clause (kernelspec/IndexWidth.h,
// indexCountNeeds64Bit), the same rule TritonExprLane::beginKernel reads
// through dispatchKernelNeeds64BitIndex, so a domain the KernelExpr lane
// widens for is the domain the prologue widens for. Callers use this helper
// rather than re-deriving the comparison locally.
inline bool tritonNeedsWideIndex(LongType elements) { return kernelspec::indexCountNeeds64Bit(elements); }

// Splat a possibly-64-bit constant into `tensorType`, deriving the scalar
// width from the tensor's OWN element type instead of a hardcoded 32 (the
// pattern splatConstantI32 forces on every caller, including ones that have
// already widened their tensor type to i64). A caller that pre-clamps a
// LongType value to `int` before calling splatConstantI32 silently saturates
// it; calling this instead with the unclamped LongType never does, since the
// scalar is materialized at `tensorType`'s real width.
inline mlir::Value splatConstantIndexWide(mlir::OpBuilder& builder, mlir::Location loc,
                                          mlir::RankedTensorType tensorType, LongType val) {
  const unsigned width = tensorType.getElementType().getIntOrFloatBitWidth();
  if (width < 64 && (val > static_cast<LongType>(std::numeric_limits<int32_t>::max()) ||
                     val < static_cast<LongType>(std::numeric_limits<int32_t>::min()))) {
    std::string msg = "TritonIRBuilder: index constant " + std::to_string(val) + " does not fit an i" +
                      std::to_string(width) + " index domain";
    THROW_EXCEPTION(msg.c_str());
  }
  auto scalar = builder.create<mlir::arith::ConstantIntOp>(loc, static_cast<int64_t>(val), width);
  return builder.create<mlir::triton::SplatOp>(loc, tensorType, scalar);
}

// ─── Shared i32/i64 index-domain prologue ──────────────────────────────────
// The flat per-lane (pid, tl.arange, offsets, n_elements mask) prologue every
// flat-domain section/module body starts from, widened to i64 once `nElements`
// exceeds INT32_MAX (per tritonNeedsWideIndex) or the caller's `wideOperands`
// says an operand addressed from these offsets does, and otherwise
// byte-identical to the existing i32 IR. One shared implementation for every call site that
// needs this exact shape, instead of a one-off copy per site (buildModule's
// own prologue predates this helper and is left as-is since it already
// implements the same contract and is in active use; new sites route through
// here).
struct TritonWideIndexDomain {
  bool wide = false;
  unsigned bits = 32;
  mlir::Type idxType;
  mlir::RankedTensorType idxTensorType;
  mlir::Value pid;      // program id, widened to idxType when wide
  mlir::Value offsets;  // {blockSize} tensor of per-lane flat indices, idxType
  mlir::Value mask;     // {blockSize} i1 tensor: offsets < nElements
  mlir::Value zero;     // {blockSize} tensor of 0, idxType
};

inline TritonWideIndexDomain emitIndexDomainPrologue(mlir::OpBuilder& builder, mlir::Location loc,
                                                     mlir::Value pid32, int blockSize,
                                                     LongType nElements, bool wideOperands = false) {
  TritonWideIndexDomain dom;
  dom.wide = wideOperands || tritonNeedsWideIndex(nElements);
  dom.bits = dom.wide ? 64u : 32u;
  dom.idxType = builder.getIntegerType(dom.bits);
  dom.idxTensorType = mlir::RankedTensorType::get({blockSize}, dom.idxType);
  dom.pid = dom.wide ? builder.create<mlir::arith::ExtUIOp>(loc, dom.idxType, pid32).getResult() : pid32;
  auto blockSizeConst = builder.create<mlir::arith::ConstantIntOp>(loc, blockSize, dom.bits);
  auto offsetBase = builder.create<mlir::arith::MulIOp>(loc, dom.pid, blockSizeConst);
  auto i32RangeType = mlir::RankedTensorType::get({blockSize}, builder.getI32Type());
  auto range = builder.create<mlir::triton::MakeRangeOp>(loc, i32RangeType, 0, blockSize);
  mlir::Value rangeIdx = dom.wide
      ? builder.create<mlir::arith::ExtUIOp>(loc, dom.idxTensorType, range).getResult()
      : range.getResult();
  auto splatBase = builder.create<mlir::triton::SplatOp>(loc, dom.idxTensorType, offsetBase);
  dom.offsets = builder.create<mlir::arith::AddIOp>(loc, splatBase, rangeIdx);
  auto nElemConst = builder.create<mlir::arith::ConstantIntOp>(loc, static_cast<int64_t>(nElements), dom.bits);
  auto splatN = builder.create<mlir::triton::SplatOp>(loc, dom.idxTensorType, nElemConst);
  dom.mask = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, dom.offsets, splatN);
  dom.zero = splatConstantIndexWide(builder, loc, dom.idxTensorType, 0);
  return dom;
}

}  // namespace ir_builder_internal
}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
#endif  // LIBND4J_TRITON_IR_BUILDER_INTERNAL_H
