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

#ifndef LIBND4J_KERNELSPEC_MLIRNARROWING_H
#define LIBND4J_KERNELSPEC_MLIRNARROWING_H

// Narrowing primitives (bits-as-type helpers, the per-lane bitcast indirection,
// the canonical-NaN truncf, and the through-odd-float decision predicate)
// shared by every MLIR backend that stores a float narrower than f32. The
// round-to-odd narrowing itself (types/round_to_odd.h: a double, or a wide
// integer bound for bfloat16, narrows through the float rounded to odd so the
// value rounds once) lives in ConversionCompositionsMlir.h's
// kspecF64ToF32RoundedToOdd / kspecIntegerToF32RoundedToOdd -- thin wrappers
// over ConversionCompositions.h's composeRoundToOddDoubleToFloat /
// composeRoundToOddIntegerToFloat through MlirConversionLane (ADR-0154), so
// Triton, Vulkan and KernelExprIeeeMlir.h run the one algorithm instead of
// three independently-written copies.
//
// Requires MLIR headers on the include path: include it only from translation
// units already compiled against MLIR.

#include <graph/kernelspec/ElementTypeMlir.h>

#include <cstdint>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"

namespace sd {
namespace kernelspec {

// `type` with its element type replaced; a shaped type keeps its shape.
inline mlir::Type kspecWithElementType(mlir::Type type, mlir::Type element) {
  if (auto shaped = mlir::dyn_cast<mlir::ShapedType>(type)) return shaped.clone(element);
  return element;
}

// `element` as a constant of `type`: itself for a scalar, its splat for a shaped type.
inline mlir::Value kspecConstantOf(mlir::OpBuilder& builder, mlir::Location loc, mlir::Type type,
                                   mlir::TypedAttr element) {
  if (auto shaped = mlir::dyn_cast<mlir::ShapedType>(type))
    return builder.create<mlir::arith::ConstantOp>(
        loc, mlir::DenseElementsAttr::get(shaped, llvm::ArrayRef<mlir::Attribute>{element}));
  return builder.create<mlir::arith::ConstantOp>(loc, element);
}

// `value`'s bits read as `type`, of the same shape and element width: the one
// statement the narrowing takes from its backend. arith.bitcast for a dialect
// that legalizes it; Triton reinterprets tensors through tt.bitcast, and its
// TTIR -> TTGIR conversion rejects arith.bitcast.
using KspecBitcast = mlir::Value (*)(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value value,
                                     mlir::Type type);

inline mlir::Value kspecArithBitcast(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value value,
                                     mlir::Type type) {
  return builder.create<mlir::arith::BitcastOp>(loc, type, value);
}

// ExprOp::BITCAST's result element (KernelExpr.h): the same-width value in
// the opposite representation -- a float's integer bit pattern, or an
// integer's IEEE float (64 -> f64, 32 -> f32, 16 -> f16) -- or a null type
// when that width has no IEEE counterpart. The one rule every MLIR lowering
// lane (Triton, Vulkan, CPU-MLIR) applies; a lane chooses only its own
// bitcast instruction (KspecBitcast) and its admission of operand widths.
inline mlir::Type kspecBitcastElement(mlir::Builder& builder, mlir::Type element) {
  if (mlir::isa<mlir::FloatType>(element)) return builder.getIntegerType(element.getIntOrFloatBitWidth());
  if (!mlir::isa<mlir::IntegerType>(element)) return {};
  if (!kspecBitcastWidthOk(element.getIntOrFloatBitWidth())) return {};
  switch (element.getIntOrFloatBitWidth()) {
    case 64: return builder.getF64Type();
    case 32: return builder.getF32Type();
    default: return builder.getF16Type();
  }
}

// The bits the framework's device conversions store for every NaN in a 16-bit
// float: ElementTypeTable.h's canonicalNanBits (float16 through
// __float2half_rn, 0x7FFF; bfloat16 through bfloat16.h's operator=(float),
// 0x7FC0). Neither keeps the sign or the payload. A plain truncf reproduces
// neither: MLIR folds a constant NaN with APFloat, which keeps the quieted
// payload (0x7E00 for float16), and cvt.rn.bf16.f32 writes 0x7FFF. Zero for
// any other type: f32 / f64 pin nothing, and FP8 is never a truncf (its own
// FP8_NARROW rule).
inline uint16_t kspecDeviceNanBits(mlir::Type element) {
  const ElementTypeInfo& info = elementTypeInfo(kspecFloatDataType(element));
  return info.storageBits == 16 ? info.canonicalNanBits : 0;
}

// `value` narrowed by truncf into `type`, a float of fewer bits (scalar or
// shaped like `value`), with every NaN stored as the device conversions store
// it (kspecDeviceNanBits). Every other value keeps truncf's own rounding.
inline mlir::Value kspecTruncFDeviceNan(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value value,
                                        mlir::Type type) {
  mlir::Value narrowed = builder.create<mlir::arith::TruncFOp>(loc, type, value);
  auto element = mlir::cast<mlir::FloatType>(mlir::getElementTypeOrSelf(type));
  const uint16_t bits = kspecDeviceNanBits(element);
  if (bits == 0) return narrowed;
  mlir::Value isNan = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::UNO, value, value);
  mlir::Value nan = kspecConstantOf(
      builder, loc, type,
      builder.getFloatAttr(element, llvm::APFloat(element.getFloatSemantics(), llvm::APInt(16, bits))));
  return builder.create<mlir::arith::SelectOp>(loc, isNan, nan, narrowed);
}

// Whether `source` elements narrow into `target` through the float rounded to
// odd (sd::floatForNarrowing): a double into any float narrower than f32, and
// an integer of 32 or more bits into bfloat16, whose range reaches the
// integers a float rounds. float16's range is exact in a float.
inline bool kspecNarrowsThroughOddFloat(mlir::Type source, mlir::FloatType target) {
  if (!target || target.getWidth() >= 32) return false;
  if (auto sourceFloat = mlir::dyn_cast<mlir::FloatType>(source)) return sourceFloat.getWidth() > 32;
  auto sourceInteger = mlir::dyn_cast<mlir::IntegerType>(source);
  return sourceInteger && sourceInteger.getWidth() >= 32 && mlir::isa<mlir::BFloat16Type>(target);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_MLIRNARROWING_H
