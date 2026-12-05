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

#ifndef LIBND4J_KERNELSPEC_CONVERSIONCOMPOSITIONSMLIR_H
#define LIBND4J_KERNELSPEC_CONVERSIONCOMPOSITIONSMLIR_H

// The ConversionLane (ConversionCompositions.h) of every arith-dialect lane
// (CPU-MLIR, Triton, Vulkan): the nine primitives as arith operations over a
// scalar or a statically shaped value, so those lanes run the central
// compositions instead of their own copies (ADR-0154). The only per-lane
// choice is the bitcast instruction (MlirNarrowing.h's KspecBitcast: Triton
// reinterprets tensors through tt.bitcast).
//
// Requires MLIR headers on the include path: include it only from translation
// units already compiled against MLIR.

#include <graph/kernelspec/ConversionCompositions.h>
#include <graph/kernelspec/ElementTypeMlir.h>
#include <graph/kernelspec/MlirNarrowing.h>

#include <cstdint>

namespace sd {
namespace kernelspec {

struct MlirConversionLane {
  mlir::OpBuilder& builder;
  mlir::Location loc;
  // Any type of the values' shape (a scalar type for scalar values): every
  // value the compositions build takes this shape with its own element type.
  mlir::Type shapeLike;
  KspecBitcast bitcastFn = kspecArithBitcast;

  mlir::Type typeOf(DataType type) const {
    mlir::Type element = kspecElementType(builder, type);
    if (!element) conversion_detail::throwConversion("MlirConversionLane: no MLIR element type");
    return kspecWithElementType(shapeLike, element);
  }

  mlir::Value constant(double value, DataType type) const {
    const mlir::Type full = typeOf(type);
    const mlir::Type element = mlir::getElementTypeOrSelf(full);
    if (auto floatType = mlir::dyn_cast<mlir::FloatType>(element))
      return kspecConstantOf(builder, loc, full, builder.getFloatAttr(floatType, value));
    // Integral values the type holds (small: 0, +-1, shift counts, biases),
    // the same int64 attribute kspecIntegerConstant builds.
    auto integer = mlir::cast<mlir::IntegerType>(element);
    return kspecConstantOf(builder, loc, full, builder.getIntegerAttr(integer, static_cast<int64_t>(value)));
  }

  mlir::Value bitsConstant(uint64_t bits, DataType type) const {
    const mlir::Type full = typeOf(type);
    const mlir::Type element = mlir::getElementTypeOrSelf(full);
    const unsigned width = element.getIntOrFloatBitWidth();
    const uint64_t masked = width >= 64 ? bits : (bits & ((uint64_t{1} << width) - 1));
    const llvm::APInt raw(width, masked);
    if (auto floatType = mlir::dyn_cast<mlir::FloatType>(element))
      return kspecConstantOf(builder, loc, full,
                             builder.getFloatAttr(floatType, llvm::APFloat(floatType.getFloatSemantics(), raw)));
    auto integer = mlir::cast<mlir::IntegerType>(element);
    return kspecConstantOf(builder, loc, full, builder.getIntegerAttr(integer, raw));
  }

  mlir::Value convert(mlir::Value x, DataType from, DataType to) const {
    const ElementTypeInfo& source = elementTypeInfo(from);
    const ElementTypeInfo& target = elementTypeInfo(to);
    const mlir::Type full = typeOf(to);
    if (source.isBool()) {
      // FROM_BOOL (ConversionCompositions.h): false -> 0, true -> 1,
      // zero-extended from the truth value's i1 regardless of `to`'s own
      // signedness -- BOOL itself has none, and isUnsignedInteger() is false
      // for it, so falling through to the generic valueBits branch below
      // would pick arith.extsi and sign-extend an i1 true to all-ones
      // instead of 1. `source.valueBits` is BOOL's canonical 1, matching an
      // already-true mlir::Value i1 (the composeTruth-produced operand this
      // is ever called on); a still-raw i8 predicate is never a `from` this
      // function receives (kspecRawTruthDataType routes that to UINT8).
      if (target.isFloat()) return builder.create<mlir::arith::UIToFPOp>(loc, full, x).getResult();
      if (source.valueBits == target.valueBits) return x;
      return builder.create<mlir::arith::ExtUIOp>(loc, full, x).getResult();
    }
    if (source.isFloat() && target.isFloat()) {
      if (source.kind == target.kind) return x;
      if (source.storageBits < target.storageBits) return builder.create<mlir::arith::ExtFOp>(loc, full, x);
      if (source.storageBits == target.storageBits)
        conversion_detail::throwConversion("MlirConversionLane: HALF <-> BFLOAT16 converts through FLOAT32");
      return builder.create<mlir::arith::TruncFOp>(loc, full, x);
    }
    if (source.isFloat())
      return target.isUnsignedInteger() ? builder.create<mlir::arith::FPToUIOp>(loc, full, x).getResult()
                                        : builder.create<mlir::arith::FPToSIOp>(loc, full, x).getResult();
    if (target.isFloat())
      return source.isUnsignedInteger() ? builder.create<mlir::arith::UIToFPOp>(loc, full, x).getResult()
                                        : builder.create<mlir::arith::SIToFPOp>(loc, full, x).getResult();
    if (source.valueBits == target.valueBits) return x;
    if (source.valueBits > target.valueBits) return builder.create<mlir::arith::TruncIOp>(loc, full, x);
    return source.isUnsignedInteger() ? builder.create<mlir::arith::ExtUIOp>(loc, full, x).getResult()
                                      : builder.create<mlir::arith::ExtSIOp>(loc, full, x).getResult();
  }

  mlir::Value bitcast(mlir::Value x, DataType, DataType to) const {
    const mlir::Type full = typeOf(to);
    // Signed <-> unsigned share one signless type: nothing to reinterpret.
    if (x.getType() == full) return x;
    return bitcastFn(builder, loc, x, full);
  }

  mlir::Value unary(ExprOp op, mlir::Value x, DataType type) const {
    if (op != ExprOp::NEG) conversion_detail::throwConversion("MlirConversionLane: unary supports NEG only");
    if (elementTypeInfo(type).isFloat()) return builder.create<mlir::arith::NegFOp>(loc, x);
    return builder.create<mlir::arith::SubIOp>(loc, constant(0.0, type), x);
  }

  mlir::Value binary(ExprOp op, mlir::Value a, mlir::Value b, DataType type) const {
    const ElementTypeInfo& info = elementTypeInfo(type);
    if (info.isFloat()) {
      switch (op) {
        case ExprOp::ADD: return builder.create<mlir::arith::AddFOp>(loc, a, b);
        case ExprOp::SUB: return builder.create<mlir::arith::SubFOp>(loc, a, b);
        case ExprOp::MUL: return builder.create<mlir::arith::MulFOp>(loc, a, b);
        case ExprOp::DIV: return builder.create<mlir::arith::DivFOp>(loc, a, b);
        default: break;
      }
    } else {
      switch (op) {
        case ExprOp::ADD: return builder.create<mlir::arith::AddIOp>(loc, a, b);
        case ExprOp::SUB: return builder.create<mlir::arith::SubIOp>(loc, a, b);
        case ExprOp::MUL: return builder.create<mlir::arith::MulIOp>(loc, a, b);
        case ExprOp::DIV:
          return info.isUnsignedInteger() ? builder.create<mlir::arith::DivUIOp>(loc, a, b).getResult()
                                          : builder.create<mlir::arith::DivSIOp>(loc, a, b).getResult();
        case ExprOp::BIT_AND: return builder.create<mlir::arith::AndIOp>(loc, a, b);
        case ExprOp::BIT_OR: return builder.create<mlir::arith::OrIOp>(loc, a, b);
        case ExprOp::SHL: return builder.create<mlir::arith::ShLIOp>(loc, a, b);
        case ExprOp::SHR:
          return info.isUnsignedInteger() ? builder.create<mlir::arith::ShRUIOp>(loc, a, b).getResult()
                                          : builder.create<mlir::arith::ShRSIOp>(loc, a, b).getResult();
        default: break;
      }
    }
    conversion_detail::throwConversion("MlirConversionLane: unsupported binary primitive");
    return {};
  }

  mlir::Value compare(ExprOp op, mlir::Value a, mlir::Value b, DataType type) const {
    const ElementTypeInfo& info = elementTypeInfo(type);
    if (info.isFloat()) {
      using P = mlir::arith::CmpFPredicate;
      P predicate = P::OEQ;
      switch (op) {
        case ExprOp::CMP_LT: predicate = P::OLT; break;
        case ExprOp::CMP_LE: predicate = P::OLE; break;
        case ExprOp::CMP_GT: predicate = P::OGT; break;
        case ExprOp::CMP_GE: predicate = P::OGE; break;
        case ExprOp::CMP_EQ: predicate = P::OEQ; break;
        case ExprOp::CMP_NE: predicate = P::UNE; break;
        default: conversion_detail::throwConversion("MlirConversionLane: not a comparison"); return {};
      }
      return builder.create<mlir::arith::CmpFOp>(loc, predicate, a, b);
    }
    using P = mlir::arith::CmpIPredicate;
    const bool isUnsigned = info.comparesUnsigned();
    P predicate = P::eq;
    switch (op) {
      case ExprOp::CMP_LT: predicate = isUnsigned ? P::ult : P::slt; break;
      case ExprOp::CMP_LE: predicate = isUnsigned ? P::ule : P::sle; break;
      case ExprOp::CMP_GT: predicate = isUnsigned ? P::ugt : P::sgt; break;
      case ExprOp::CMP_GE: predicate = isUnsigned ? P::uge : P::sge; break;
      case ExprOp::CMP_EQ: predicate = P::eq; break;
      case ExprOp::CMP_NE: predicate = P::ne; break;
      default: conversion_detail::throwConversion("MlirConversionLane: not a comparison"); return {};
    }
    return builder.create<mlir::arith::CmpIOp>(loc, predicate, a, b);
  }

  mlir::Value select(mlir::Value p, mlir::Value a, mlir::Value b, DataType) const {
    return builder.create<mlir::arith::SelectOp>(loc, p, a, b);
  }

  mlir::Value logical(ExprOp op, mlir::Value a, mlir::Value b) const {
    if (op == ExprOp::AND) return builder.create<mlir::arith::AndIOp>(loc, a, b);
    if (op == ExprOp::OR) return builder.create<mlir::arith::OrIOp>(loc, a, b);
    conversion_detail::throwConversion("MlirConversionLane: logical supports AND / OR only");
    return {};
  }
};

// The float an f64 narrows through, rounded to odd like sd::floatRoundedToOdd
// (types/round_to_odd.h), so a value destined for a 16-bit float rounds once
// instead of landing on a midpoint in FLOAT32 first and tying to even there.
// Thin wrapper over composeRoundToOddDoubleToFloat (ConversionCompositions.h)
// through MlirConversionLane (ADR-0154): one algorithm for Triton, Vulkan and
// KernelExprIeeeMlir.h instead of three independently-written copies. `value`
// is a DOUBLE scalar or a statically shaped tensor keeping its encoding;
// `bitcast` is the per-lane bit-reinterpretation instruction (Triton
// reinterprets tensors through tt.bitcast; the arith-dialect default is
// kspecArithBitcast).
inline mlir::Value kspecF64ToF32RoundedToOdd(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value value,
                                             KspecBitcast bitcast) {
  MlirConversionLane lane{builder, loc, value.getType(), bitcast};
  return composeRoundToOddDoubleToFloat<MlirConversionLane, mlir::Value>(lane, value);
}

// The float an integer of 32 or more bits narrows through on its way to
// bfloat16, rounded to odd like the native integer constructors
// (sd::floatForNarrowing, types/round_to_odd.h). Thin wrapper over
// composeRoundToOddIntegerToFloat (ConversionCompositions.h) through
// MlirConversionLane (ADR-0154), the same algorithm kspecF64ToF32RoundedToOdd
// above shares its lane with. `sourceUnsigned` reads `value`'s bits as
// unsigned; `bitcast` is the per-lane bit-reinterpretation instruction.
inline mlir::Value kspecIntegerToF32RoundedToOdd(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value value,
                                                 bool sourceUnsigned, KspecBitcast bitcast) {
  auto integer = mlir::cast<mlir::IntegerType>(mlir::getElementTypeOrSelf(value.getType()));
  const DataType from = integerDataType(integer.getWidth(), /*isSigned*/ !sourceUnsigned);
  MlirConversionLane lane{builder, loc, value.getType(), bitcast};
  return composeRoundToOddIntegerToFloat<MlirConversionLane, mlir::Value>(lane, value, from);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CONVERSIONCOMPOSITIONSMLIR_H
