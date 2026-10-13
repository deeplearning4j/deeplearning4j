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

//
// TritonIRBuilder — Scalar op emission:
//   emitBinaryElementwise, emitUnaryElementwise, emitComparisonOp,
//   emitLogicalOp, emitTernaryOp, emitNormalizationOp
//

#include <config.h>

#if HAVE_TRITON

#include <graph/gpu/TritonIRBuilder.h>
#include <graph/gpu/TritonIRBuilder_internal.h>
#include <graph/DspDiagnostics.h>
#include <graph/LegacyOpTypeCodes.h>
#include <execution/cuda/LaunchDims.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

// MLIR core
#include <llvm/ADT/APFloat.h>
#include <llvm/ADT/APInt.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinTypes.h>

// Triton MLIR dialect
#include <triton/Dialect/Triton/IR/Dialect.h>
#include <triton/Dialect/Triton/IR/Types.h>

// Standard MLIR dialects
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Math/IR/Math.h>

namespace sd {
namespace graph {

using namespace ir_builder_internal;

namespace {

// Native HALF/BFLOAT16 transcendentals (platformmath.h p_exp, p_log, p_pow,
// p_sin, p_cos; SD_NATIVE_HALFS is not defined) call the float libm entry
// point on the widened value and round once. The emitters below do the same
// for these storage types instead of lowering a 16-bit math op.
bool isNarrowFloat(mlir::Type elementType) {
  const int width = getFloatBitWidth(elementType);
  return width > 0 && width < 32;
}

}  // namespace

mlir::Value TritonIRBuilder::emitNativeCudaExp(mlir::OpBuilder& builder,
                                                mlir::Location loc,
                                                mlir::Value input) {
  auto tensorType = mlir::cast<mlir::RankedTensorType>(input.getType());
  auto elementType = tensorType.getElementType();
  if (isNarrowFloat(elementType)) {
    // sd_exp<float16> also clamps the float result to the float16 maximum
    // before narrowing; bfloat16 shares float's exponent range and does not.
    mlir::Value result = emitNativeCudaExp(builder, loc, castTo(builder, loc, input, builder.getF32Type()));
    if (elementType.isF16()) {
      auto halfMax = builder.create<mlir::arith::ConstantOp>(loc, builder.getF32FloatAttr(65504.0f));
      auto halfMaxSplat = builder.create<mlir::triton::SplatOp>(loc, result.getType(), halfMax);
      result = builder.create<mlir::arith::MinimumFOp>(loc, result, halfMaxSplat);
    }
    return castTo(builder, loc, result, elementType);
  }
  if (!elementType.isF32() && !elementType.isF64()) {
    return builder.create<mlir::math::ExpOp>(loc, input);
  }

  // sd::math::sd_exp clamps to [-88, 88] and then calls CUDA expf/exp.
  // Triton's generic math.exp uses the approximate ex2 instruction, which can
  // differ by one ULP and perturb recurrent state. Call the same libdevice
  // entry points as native CUDA so slot-by-slot and replay are raw-bit equal.
  auto scalar = [&](double value) -> mlir::Value {
    auto constant = builder.create<mlir::arith::ConstantOp>(
        loc, elementType, builder.getFloatAttr(elementType, value));
    return builder.create<mlir::triton::SplatOp>(loc, tensorType, constant);
  };
  auto clampedLow = builder.create<mlir::arith::MaximumFOp>(loc, input, scalar(-88.0));
  auto clamped = builder.create<mlir::arith::MinimumFOp>(loc, clampedLow, scalar(88.0));
  const char* symbol = elementType.isF32() ? "__nv_expf" : "__nv_exp";
  return builder.create<mlir::triton::ExternElementwiseOp>(
      loc, tensorType, mlir::ValueRange{clamped.getResult()},
      /*libname=*/"", /*libpath=*/"", symbol, /*pure=*/true).getResult();
}

mlir::Value TritonIRBuilder::emitNativeCudaLog(mlir::OpBuilder& builder,
                                                mlir::Location loc,
                                                mlir::Value input) {
  auto tensorType = mlir::cast<mlir::RankedTensorType>(input.getType());
  auto elementType = tensorType.getElementType();
  if (!isNarrowFloat(elementType) && !elementType.isF32() && !elementType.isF64()) {
    return builder.create<mlir::math::LogOp>(loc, input);
  }

  // sd::math::sd_log substitutes SD_EPSILON for zero, then calls CUDA
  // logf/log. Triton's generic math.log uses an approximation that differs
  // by several ULP in softplus and perturbs recurrent state at the first
  // compiled execution.
  auto scalar = [&](double value) -> mlir::Value {
    auto constant = builder.create<mlir::arith::ConstantOp>(
        loc, elementType, builder.getFloatAttr(elementType, value));
    return builder.create<mlir::triton::SplatOp>(loc, tensorType, constant);
  };
  auto isZero = builder.create<mlir::arith::CmpFOp>(
      loc, mlir::arith::CmpFPredicate::OEQ, input, scalar(0.0));
  auto guarded = builder.create<mlir::arith::SelectOp>(
      loc, isZero, scalar(1.0e-5), input);
  if (isNarrowFloat(elementType)) {
    // p_log<float16/bfloat16> substitutes SD_EPSILON rounded to the storage
    // type, then calls logf on the widened value and rounds once.
    return castTo(builder, loc,
                  emitNativeCudaLog(builder, loc, castTo(builder, loc, guarded, builder.getF32Type())),
                  elementType);
  }
  const char* symbol = elementType.isF32() ? "__nv_logf" : "__nv_log";
  return builder.create<mlir::triton::ExternElementwiseOp>(
      loc, tensorType, mlir::ValueRange{guarded.getResult()},
      /*libname=*/"", /*libpath=*/"", symbol, /*pure=*/true).getResult();
}

mlir::Value TritonIRBuilder::emitNativeCudaPow(mlir::OpBuilder& builder,
                                                mlir::Location loc,
                                                mlir::Value base,
                                                mlir::Value exponent) {
  auto tensorType = mlir::cast<mlir::RankedTensorType>(base.getType());
  auto elementType = tensorType.getElementType();
  if (isNarrowFloat(elementType)) {
    auto f32Type = builder.getF32Type();
    auto result = emitNativeCudaPow(builder, loc, castTo(builder, loc, base, f32Type),
                                    castTo(builder, loc, exponent, f32Type));
    return castTo(builder, loc, result, elementType);
  }
  if (!elementType.isF32() && !elementType.isF64()) {
    return builder.create<mlir::math::PowFOp>(loc, base, exponent);
  }

  // Match native CUDA powf/pow instead of reconstructing power through
  // approximate exp/log operations.
  const char* symbol = elementType.isF32() ? "__nv_powf" : "__nv_pow";
  return builder.create<mlir::triton::ExternElementwiseOp>(
      loc, tensorType, mlir::ValueRange{base, exponent},
      /*libname=*/"", /*libpath=*/"", symbol, /*pure=*/true).getResult();
}

mlir::Value TritonIRBuilder::emitNativeCudaCos(mlir::OpBuilder& builder,
                                                mlir::Location loc,
                                                mlir::Value input) {
  auto tensorType = mlir::cast<mlir::RankedTensorType>(input.getType());
  auto elementType = tensorType.getElementType();
  if (isNarrowFloat(elementType)) {
    auto result = emitNativeCudaCos(builder, loc, castTo(builder, loc, input, builder.getF32Type()));
    return castTo(builder, loc, result, elementType);
  }
  if (!elementType.isF32() && !elementType.isF64()) {
    return builder.create<mlir::math::CosOp>(loc, input);
  }

  const char* symbol = elementType.isF32() ? "__nv_cosf" : "__nv_cos";
  return builder.create<mlir::triton::ExternElementwiseOp>(
      loc, tensorType, mlir::ValueRange{input},
      /*libname=*/"", /*libpath=*/"", symbol, /*pure=*/true).getResult();
}

mlir::Value TritonIRBuilder::emitNativeCudaSin(mlir::OpBuilder& builder,
                                                mlir::Location loc,
                                                mlir::Value input) {
  auto tensorType = mlir::cast<mlir::RankedTensorType>(input.getType());
  auto elementType = tensorType.getElementType();
  if (isNarrowFloat(elementType)) {
    auto result = emitNativeCudaSin(builder, loc, castTo(builder, loc, input, builder.getF32Type()));
    return castTo(builder, loc, result, elementType);
  }
  if (!elementType.isF32() && !elementType.isF64()) {
    return builder.create<mlir::math::SinOp>(loc, input);
  }

  const char* symbol = elementType.isF32() ? "__nv_sinf" : "__nv_sin";
  return builder.create<mlir::triton::ExternElementwiseOp>(
      loc, tensorType, mlir::ValueRange{input},
      /*libname=*/"", /*libpath=*/"", symbol, /*pure=*/true).getResult();
}

mlir::Value TritonIRBuilder::emitNativeCudaMulRn(mlir::OpBuilder& builder,
                                                  mlir::Location loc,
                                                  mlir::Value lhs,
                                                  mlir::Value rhs) {
  auto tensorType = mlir::cast<mlir::RankedTensorType>(lhs.getType());
  auto elementType = tensorType.getElementType();
  if (!elementType.isF32() && !elementType.isF64()) {
    return builder.create<mlir::arith::MulFOp>(loc, lhs, rhs);
  }

  const char* symbol = elementType.isF32() ? "__nv_fmul_rn" : "__nv_dmul_rn";
  return builder.create<mlir::triton::ExternElementwiseOp>(
      loc, tensorType, mlir::ValueRange{lhs, rhs},
      /*libname=*/"", /*libpath=*/"", symbol, /*pure=*/true).getResult();
}

mlir::Value TritonIRBuilder::emitNativeCudaFmaRn(mlir::OpBuilder& builder,
                                                  mlir::Location loc,
                                                  mlir::Value lhs,
                                                  mlir::Value rhs,
                                                  mlir::Value addend) {
  auto tensorType = mlir::cast<mlir::RankedTensorType>(lhs.getType());
  auto elementType = tensorType.getElementType();
  if (!elementType.isF32() && !elementType.isF64()) {
    auto product = builder.create<mlir::arith::MulFOp>(loc, lhs, rhs);
    return builder.create<mlir::arith::AddFOp>(loc, product, addend);
  }

  const char* symbol = elementType.isF32() ? "__nv_fmaf_rn" : "__nv_fma_rn";
  return builder.create<mlir::triton::ExternElementwiseOp>(
      loc, tensorType, mlir::ValueRange{lhs, rhs, addend},
      /*libname=*/"", /*libpath=*/"", symbol, /*pure=*/true).getResult();
}

mlir::Value TritonIRBuilder::emitNativeCudaDiv(mlir::OpBuilder& builder,
                                                mlir::Location loc,
                                                mlir::Value lhs,
                                                mlir::Value rhs) {
  // precise_divf is FP32-only. FP64 arith.divf already retains IEEE division.
  if (getElementType(lhs).isF32()) {
    return builder.create<mlir::triton::PreciseDivFOp>(loc, lhs, rhs);
  }
  return builder.create<mlir::arith::DivFOp>(loc, lhs, rhs);
}

mlir::Value TritonIRBuilder::emitBinaryElementwise(mlir::OpBuilder& builder, mlir::Location loc,
                                                    const TritonOpMapping& mapping,
                                                    const NativeSlot& slot,
                                                    mlir::Value lhs, mlir::Value rhs,
                                                    DataType lhsStorageType) {
  auto opIr = mapping.tritonIrOp;
  bool lhsIsFloat = isFloatType(lhs.getType());
  bool rhsIsFloat = isFloatType(rhs.getType());
  bool bothInt = !lhsIsFloat && !rhsIsFloat;
  bool lhsIsBool = isBoolType(lhs.getType());
  bool rhsIsBool = isBoolType(rhs.getType());

  // Exact native p_fmod<T>: fmodf for f32, fmod for f64, and for every other
  // type (half, bfloat16, integers) fmodf on the values cast to float, cast
  // back to T. Uses libdevice __nv_fmodf/__nv_fmod; arith.remf lowers through
  // an approximate division sequence on NVPTX.
  auto nativeFmod = [&](mlir::Value num, mlir::Value den) -> mlir::Value {
    auto elementType = getElementType(num);
    auto externFmod = [&](mlir::Value a, mlir::Value b, const char* symbol) -> mlir::Value {
      return builder.create<mlir::triton::ExternElementwiseOp>(
          loc, a.getType(), mlir::ValueRange{a, b},
          /*libname=*/"", /*libpath=*/"", symbol, /*pure=*/true).getResult();
    };
    if (elementType.isF32()) return externFmod(num, den, "__nv_fmodf");
    if (elementType.isF64()) return externFmod(num, den, "__nv_fmod");
    auto f32Type = builder.getF32Type();
    auto num32 = castTo(builder, loc, num, f32Type);
    auto den32 = castTo(builder, loc, den, f32Type);
    return castTo(builder, loc, externFmod(num32, den32, "__nv_fmodf"), elementType);
  };
  auto zeroLike = [&](mlir::Value like) -> mlir::Value {
    auto elementType = getElementType(like);
    mlir::TypedAttr zeroAttr = mlir::isa<mlir::FloatType>(elementType)
        ? mlir::TypedAttr(builder.getFloatAttr(elementType, 0.0))
        : mlir::TypedAttr(builder.getIntegerAttr(elementType, 0));
    auto zero = builder.create<mlir::arith::ConstantOp>(loc, elementType, zeroAttr);
    return builder.create<mlir::triton::SplatOp>(loc, like.getType(), zero);
  };
  // Native FloorMod: m = sd_fmod(d1, d2); (d1 < 0) == (d2 < 0) ? m : sd_fmod(m + d2, d2).
  auto nativeFloorMod = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
    bool isFloat = isFloatType(a.getType());
    auto zero = zeroLike(a);
    auto m = nativeFmod(a, b);
    mlir::Value aNeg, bNeg, shifted;
    if (isFloat) {
      aNeg = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, a, zero);
      bNeg = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, b, zero);
      shifted = builder.create<mlir::arith::AddFOp>(loc, m, b);
    } else {
      aNeg = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, a, zero);
      bNeg = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, b, zero);
      shifted = builder.create<mlir::arith::AddIOp>(loc, m, b);
    }
    auto sameSign = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, aNeg, bNeg);
    auto adjusted = nativeFmod(shifted, b);
    return builder.create<mlir::arith::SelectOp>(loc, sameSign, m, adjusted);
  };
  // Native Pow: sd_pow -> p_pow<T>: powf for f32, pow for f64, and powf on the
  // values cast to float (cast back to T) for every other type.
  auto nativePow = [&](mlir::Value base, mlir::Value exponent) -> mlir::Value {
    auto elementType = getElementType(base);
    if (elementType.isF32() || elementType.isF64()) {
      return emitNativeCudaPow(builder, loc, base, exponent);
    }
    auto f32Type = builder.getF32Type();
    auto base32 = castTo(builder, loc, base, f32Type);
    auto exponent32 = castTo(builder, loc, exponent, f32Type);
    return castTo(builder, loc, emitNativeCudaPow(builder, loc, base32, exponent32), elementType);
  };
  // Native FloorDiv: floor((double)d1 / (double)d2), cast to the operand type.
  auto nativeFloorDiv = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
    auto resultType = getElementType(a);
    auto f64Type = builder.getF64Type();
    auto a64 = castTo(builder, loc, a, f64Type);
    auto b64 = castTo(builder, loc, b, f64Type);
    auto div = builder.create<mlir::arith::DivFOp>(loc, a64, b64);
    mlir::Value floored = builder.create<mlir::math::FloorOp>(loc, div);
    return castTo(builder, loc, floored, resultType);
  };

  // Integer/bool path: stay in integer domain when both operands are integer
  if (bothInt) {
    // Coerce to same integer width (widen narrower operand)
    if (!lhsIsBool && !rhsIsBool) {
      auto intTy = commonIntType(lhs, rhs);
      lhs = castTo(builder, loc, lhs, intTy);
      rhs = castTo(builder, loc, rhs, intTy);
    } else if (lhsIsBool && rhsIsBool) {
      // Both bool — use logical ops
      if (opIr == "arith.mulf") return builder.create<mlir::arith::AndIOp>(loc, lhs, rhs);
      if (opIr == "arith.addf") return builder.create<mlir::arith::OrIOp>(loc, lhs, rhs);
      if (opIr == "arith.maximumf") return builder.create<mlir::arith::OrIOp>(loc, lhs, rhs);
      if (opIr == "arith.minimumf") return builder.create<mlir::arith::AndIOp>(loc, lhs, rhs);
      // For sub/div on bools, promote to i32
      lhs = castTo(builder, loc, lhs, builder.getI32Type());
      rhs = castTo(builder, loc, rhs, builder.getI32Type());
    } else {
      // Mixed bool + int: promote bool to the int type
      auto intTy = lhsIsBool ? getElementType(rhs) : getElementType(lhs);
      lhs = castTo(builder, loc, lhs, intTy);
      rhs = castTo(builder, loc, rhs, intTy);
    }

    // Integer arithmetic (skip if we already returned for bool ops above)
    if (opIr == "arith.addf") return builder.create<mlir::arith::AddIOp>(loc, lhs, rhs);
    if (opIr == "arith.subf") return builder.create<mlir::arith::SubIOp>(loc, lhs, rhs);
    if (opIr == "arith.mulf") return builder.create<mlir::arith::MulIOp>(loc, lhs, rhs);
    if (opIr == "arith.divf") return builder.create<mlir::arith::DivSIOp>(loc, lhs, rhs);
    if (opIr == "arith.maximumf") {
      auto cmp = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sgt, lhs, rhs);
      return builder.create<mlir::arith::SelectOp>(loc, cmp, lhs, rhs);
    }
    if (opIr == "arith.minimumf") {
      auto cmp = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, lhs, rhs);
      return builder.create<mlir::arith::SelectOp>(loc, cmp, lhs, rhs);
    }
    // Native Mod on integers: d1 - (d1 / d2) * d2 with truncating division,
    // i.e. the C remainder.
    if (opIr == "custom.mod") return builder.create<mlir::arith::RemSIOp>(loc, lhs, rhs);
    if (opIr == "custom.floormod") return nativeFloorMod(lhs, rhs);
    if (opIr == "custom.floordiv") return nativeFloorDiv(lhs, rhs);
    if (opIr == "custom.reversediv") return builder.create<mlir::arith::DivSIOp>(loc, rhs, lhs);
    if (opIr == "custom.reversesub") return builder.create<mlir::arith::SubIOp>(loc, rhs, lhs);
    if (opIr == "custom.squaredsub") {
      auto diff = builder.create<mlir::arith::SubIOp>(loc, lhs, rhs);
      return builder.create<mlir::arith::MulIOp>(loc, diff, diff);
    }
    if (opIr == "custom.pow") return nativePow(lhs, rhs);
    // Every remaining binary lowering is float-only; computing an integer op
    // in float would differ from the native integer result.
    std::string msg = "TritonIRBuilder::emitBinaryElementwise: " + slot.ident.opName +
                      " has no integer lowering; the segment runs natively";
    THROW_EXCEPTION(msg.c_str());
  }

  // Float path: promote both operands to a common float type
  auto floatTy = commonFloatType(builder, lhs, rhs);
  lhs = castTo(builder, loc, lhs, floatTy);
  rhs = castTo(builder, loc, rhs, floatTy);

  if (opIr == "arith.addf") return builder.create<mlir::arith::AddFOp>(loc, lhs, rhs);
  if (opIr == "arith.subf") return builder.create<mlir::arith::SubFOp>(loc, lhs, rhs);
  // mul.rn: eager rounds every product before the next op reads it; a plain
  // fmul would be contracted into a consumer's add under Triton's default FP
  // fusion and round once instead.
  if (opIr == "arith.mulf") return emitNativeCudaMulRn(builder, loc, lhs, rhs);
  if (opIr == "arith.divf") return emitNativeCudaDiv(builder, loc, lhs, rhs);
  // Native MaxPairwise/MinPairwise use sd_max/sd_min: a > b ? a : b and
  // a < b ? a : b. A NaN lhs or a signed-zero tie yields rhs, which
  // arith.maximumf/minimumf (NaN-propagating, zero-ordering) do not reproduce.
  if (opIr == "arith.maximumf") {
    auto cmp = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, lhs, rhs);
    return builder.create<mlir::arith::SelectOp>(loc, cmp, lhs, rhs);
  }
  if (opIr == "arith.minimumf") {
    auto cmp = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, lhs, rhs);
    return builder.create<mlir::arith::SelectOp>(loc, cmp, lhs, rhs);
  }
  if (opIr == "math.atan2") return builder.create<mlir::math::Atan2Op>(loc, lhs, rhs);

  if (opIr == "custom.mod") {
    // Native Mod: f = floor(d1 / d2); return d1 - f * d2 (nvcc contracts the
    // multiply-subtract into one fma).
    auto quotient = emitNativeCudaDiv(builder, loc, lhs, rhs);
    auto floored = builder.create<mlir::math::FloorOp>(loc, quotient);
    auto negFloored = builder.create<mlir::arith::NegFOp>(loc, floored);
    return emitNativeCudaFmaRn(builder, loc, negFloored, rhs, lhs);
  }
  if (opIr == "custom.floormod") return nativeFloorMod(lhs, rhs);

  // Custom compound binary ops
  if (opIr == "custom.floordiv") return nativeFloorDiv(lhs, rhs);
  if (opIr == "custom.reversediv") {
    // reversedivide(a, b) = b / a (swapped operands), IEEE division as native.
    return emitNativeCudaDiv(builder, loc, rhs, lhs);
  }
  if (opIr == "custom.reversesub") {
    // reversesubtract(a, b) = b - a (swapped operands)
    return builder.create<mlir::arith::SubFOp>(loc, rhs, lhs);
  }
  if (opIr == "custom.squaredsub") {
    // squaredsubtract(a, b) = (a - b)^2
    auto diff = builder.create<mlir::arith::SubFOp>(loc, lhs, rhs);
    return emitNativeCudaMulRn(builder, loc, diff, diff);
  }
  if (opIr == "custom.swish_mul") {
    // The SiLU output is stored in x's dtype before multiplication by y,
    // even when the whole expression remains in registers in a fused section.
    const auto storageType = getMLIRType(builder, lhsStorageType);
    const auto computeType = (storageType.isF16() || storageType.isBF16())
                                 ? builder.getF32Type() : storageType;
    lhs = castTo(builder, loc, lhs, computeType);
    auto negX = builder.create<mlir::arith::NegFOp>(loc, lhs);
    auto expNegX = emitNativeCudaExp(builder, loc, negX);
    auto tensorTy = mlir::cast<mlir::RankedTensorType>(lhs.getType());
    auto one = splatConstantF32(builder, loc, tensorTy, 1.0f);
    auto onePlusExp = builder.create<mlir::arith::AddFOp>(loc, one, expNegX);
    auto sigmoid = emitNativeCudaDiv(builder, loc, one, onePlusExp);
    mlir::Value silu = emitNativeCudaMulRn(builder, loc, lhs, sigmoid);
    silu = castTo(builder, loc, silu, storageType);
    silu = castTo(builder, loc, silu, floatTy);
    mlir::Value product = emitNativeCudaMulRn(builder, loc, silu, rhs);
    // swish_mul's native output dtype is x's dtype. Retain this boundary for
    // section/epilogue consumers as well as the eventual global-memory store.
    product = castTo(builder, loc, product, storageType);
    return castTo(builder, loc, product, floatTy);
  }
  if (opIr == "custom.pow") return nativePow(lhs, rhs);

  // ─── Activation backward ops ──────────────────────────────────────────────
  // The op table carries no *_bp rows (see buildOpTable): the select/clamped
  // lowerings below do not reproduce native derivative(x) * eps (NaN/Inf eps
  // propagation, relu6_bp at x == 6, sd_exp/sd_tanh math). A mapping that
  // reaches here anyway must fail the module build, never compute them.
  if (opIr.size() > 3 && opIr.compare(opIr.size() - 3, 3, "_bp") == 0) {
    std::string msg = "TritonIRBuilder::emitBinaryElementwise: " + slot.ident.opName +
                      " (" + opIr + ") has no eager-parity lowering; the segment runs natively";
    THROW_EXCEPTION(msg.c_str());
  }

  std::string msg = "TritonIRBuilder::emitBinaryElementwise: unknown op '" + opIr +
                    "' — categorized as BINARY_ELEMENTWISE but has no emitter. "
                    "Either add an emitter or recategorize this op.";
  THROW_EXCEPTION(msg.c_str());
  return lhs;  // unreachable
}

mlir::Value TritonIRBuilder::emitUnaryElementwise(mlir::OpBuilder& builder, mlir::Location loc,
                                                   const TritonOpMapping& mapping,
                                                   const NativeSlot& slot, mlir::Value input,
                                                   int blockSize) {
  auto tensorType = mlir::cast<mlir::RankedTensorType>(input.getType());
  auto opName = mapping.opName;
  // Element type before promotion: ops whose native result depends on the
  // storage type (clip compares in T against (T)bound) must not be computed on
  // the promoted value.
  const auto unpromotedElementType = getElementType(input);

  // Math ops require float inputs — promote integer/bool/f16/bf16 to at least f32
  input = promoteToFloat(builder, loc, input);
  tensorType = mlir::cast<mlir::RankedTensorType>(input.getType());

  // Exact op-name match through the shared alias table (declared spelling ->
  // canonical key); no case folding, so no unrelated spelling can collide.
  const std::string opKey = tritonOpKey(opName);

  // ── Eager-parity contract ──────────────────────────────────────────────────
  // Every lowering below reproduces the native CUDA kernel (ops/ops.h,
  // math/templatemath.h, math/platformmath.h) bit for bit, or throws so the
  // module build fails and the segment runs natively. Nothing is approximated:
  //   * transcendental calls go to the same libdevice entry points native CUDA
  //     uses (expf/logf/expm1f/log1pf/powf/erff/sinf/...), with sd_exp's (and
  //     sd_expm1's) [-88, 88] clamp and sd_log's zero -> SD_EPSILON substitution
  //     (sd_log1p's pole x == -1 is sd_log(0));
  //   * division and sqrt are IEEE round-to-nearest (precise_divf / sqrt.rn);
  //   * comparisons are the native ternaries (sd_max(a, b) = a > b ? a : b),
  //     never maximumf/minimumf, so NaN and signed-zero results match;
  //   * multiplications are mul.rn so the default Triton FP fusion cannot
  //     contract them into a consumer's add when eager rounds the product;
  //     where nvcc contracts inside one eager expression (hard_sigmoid)
  //     the fma is emitted explicitly;
  //   * constants are static_cast<T>(literal) exactly as the native op writes them.
  // Storage dtypes: native computes most transforms in the storage type T, so
  // only float32/float64 storage is accepted unless the op is (a) value
  // preserving (the result is the input or a constant representable in T) or
  // (b) native evaluates it in float and narrows once — those also accept
  // float16, rounding the result to float16 so fused consumers see the stored
  // value. Integer/bool storage is declined: promoting to float32 is inexact
  // beyond 2^24 and does not reproduce native integer semantics.
  const bool storageIsF32OrF64 = unpromotedElementType.isF32() || unpromotedElementType.isF64();
  const bool storageIsF16 = unpromotedElementType.isF16();
  const bool storageIsBF16 = unpromotedElementType.isBF16();
  auto computeElementType = tensorType.getElementType();
  const bool computeIsF64 = computeElementType.isF64();

  auto decline = [&](const std::string& why) {
    std::string msg = "TritonIRBuilder::emitUnaryElementwise: '" + opName + "' " + why +
                      "; failing the module build so the segment runs natively";
    THROW_EXCEPTION(msg.c_str());
  };
  // valuePreserving: result is the input or a constant representable in T.
  // floatOnce: native computes in float and narrows to T once.
  auto requireStorage = [&](bool valuePreserving, bool floatOnce) {
    if (storageIsF32OrF64) return;
    if (storageIsF16 && (valuePreserving || floatOnce)) return;
    if (storageIsBF16 && valuePreserving) return;
    decline(storageIsF16 || storageIsBF16
                ? "is evaluated by native in the 16-bit storage type, which the promoted float lowering "
                  "cannot reproduce"
                : "has no exact lowering for integer/bool storage");
  };
  // Round a float-once result to the 16-bit storage type and widen it back, so
  // fused consumers read exactly the value native stores.
  auto narrowToStorage = [&](mlir::Value value) -> mlir::Value {
    if (storageIsF32OrF64) return value;
    auto stored = castTo(builder, loc, value, unpromotedElementType);
    return castTo(builder, loc, stored, computeElementType);
  };
  // static_cast<ComputeT>(value) splatted over the tile.
  auto computeConst = [&](double value) -> mlir::Value {
    auto constant = builder.create<mlir::arith::ConstantOp>(
        loc, computeElementType, builder.getFloatAttr(computeElementType, value));
    return builder.create<mlir::triton::SplatOp>(loc, tensorType, constant);
  };
  // static_cast<T>(value) for the storage type T, widened exactly to the
  // compute type (scalar operands and native constants are T values).
  auto storageConst = [&](double value) -> mlir::Value {
    if (storageIsF32OrF64 || !mlir::isa<mlir::FloatType>(unpromotedElementType)) {
      return computeConst(value);
    }
    // libnd4j's float16(double) and bfloat16(double) narrow through float first
    // and then round float -> 16 bits (two roundings), and both produce one
    // canonical NaN pattern (float16 0x7FFF, bfloat16 0x7FC0). A direct
    // double -> 16-bit attribute would round once and keep the NaN payload.
    mlir::FloatAttr storageAttr;
    const bool storageIsHalf = unpromotedElementType.isF16();
    const bool storageIsBFloat = unpromotedElementType.isBF16();
    if ((storageIsHalf || storageIsBFloat) && std::isnan(value)) {
      llvm::APFloat canonicalNaN(storageIsBFloat ? llvm::APFloat::BFloat() : llvm::APFloat::IEEEhalf(),
                                 llvm::APInt(16, storageIsBFloat ? 0x7FC0u : 0x7FFFu));
      storageAttr = builder.getFloatAttr(unpromotedElementType, canonicalNaN);
    } else if (storageIsHalf || storageIsBFloat) {
      storageAttr = builder.getFloatAttr(unpromotedElementType, static_cast<double>(static_cast<float>(value)));
    } else {
      storageAttr = builder.getFloatAttr(unpromotedElementType, value);
    }
    auto constant = builder.create<mlir::arith::ConstantOp>(loc, unpromotedElementType, storageAttr);
    mlir::Value widened =
        builder.create<mlir::arith::ExtFOp>(loc, computeElementType, constant.getResult(), nullptr);
    return builder.create<mlir::triton::SplatOp>(loc, tensorType, widened);
  };
  auto cmp = [&](mlir::arith::CmpFPredicate predicate, mlir::Value a, mlir::Value b) -> mlir::Value {
    return builder.create<mlir::arith::CmpFOp>(loc, predicate, a, b);
  };
  auto select = [&](mlir::Value condition, mlir::Value a, mlir::Value b) -> mlir::Value {
    return builder.create<mlir::arith::SelectOp>(loc, condition, a, b);
  };
  auto add = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
    return builder.create<mlir::arith::AddFOp>(loc, a, b);
  };
  auto sub = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
    return builder.create<mlir::arith::SubFOp>(loc, a, b);
  };
  auto neg = [&](mlir::Value a) -> mlir::Value {
    return builder.create<mlir::arith::NegFOp>(loc, a);
  };
  auto mul = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
    return emitNativeCudaMulRn(builder, loc, a, b);
  };
  auto div = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
    return emitNativeCudaDiv(builder, loc, a, b);
  };
  auto libdevice = [&](const char* f32Symbol, const char* f64Symbol, mlir::Value x) -> mlir::Value {
    return builder.create<mlir::triton::ExternElementwiseOp>(
        loc, x.getType(), mlir::ValueRange{x},
        /*libname=*/"", /*libpath=*/"", computeIsF64 ? f64Symbol : f32Symbol, /*pure=*/true).getResult();
  };
  // sd_abs: fabs (clears the sign bit, NaN stays NaN).
  auto nativeAbs = [&](mlir::Value x) -> mlir::Value {
    return builder.create<mlir::math::AbsFOp>(loc, x);
  };
  // sd_sqrt: IEEE sqrt.rn (precise_sqrt is FP32-only; FP64 sqrt is already .rn).
  auto nativeSqrt = [&](mlir::Value x) -> mlir::Value {
    if (!computeIsF64) return builder.create<mlir::triton::PreciseSqrtOp>(loc, x);
    return builder.create<mlir::math::SqrtOp>(loc, x);
  };
  // sd_sigmoid<T, T>: 1 / (1 + sd_exp(-x)) in ComputeT (float for 16-bit T).
  auto nativeSigmoid = [&](mlir::Value x) -> mlir::Value {
    auto one = computeConst(1.0);
    return div(one, add(one, emitNativeCudaExp(builder, loc, neg(x))));
  };
  // sd_expm1<T, T>: sd_exp's [-88, 88] argument clamp (the native ternaries; NaN
  // passes), then p_expm1 = libdevice expm1f / expm1, accurate near 0 where
  // exp(x) - 1 cancels.
  auto nativeExpm1 = [&](mlir::Value x) -> mlir::Value {
    auto hi = computeConst(88.0);
    auto lo = computeConst(-88.0);
    auto upper = select(cmp(mlir::arith::CmpFPredicate::OGT, x, hi), hi, x);
    auto clamped = select(cmp(mlir::arith::CmpFPredicate::OLT, upper, lo), lo, upper);
    return libdevice("__nv_expm1f", "__nv_expm1", clamped);
  };
  // sd_log1p<T, T>: the pole x == -1 is sd_log(0) (logf / log of SD_EPSILON);
  // otherwise p_log1p = libdevice log1pf / log1p (x < -1 NaN, +inf +inf).
  auto nativeLog1p = [&](mlir::Value x) -> mlir::Value {
    auto pole = emitNativeCudaLog(builder, loc, computeConst(0.0));
    return select(cmp(mlir::arith::CmpFPredicate::OEQ, x, computeConst(-1.0)), pole,
                  libdevice("__nv_log1pf", "__nv_log1p", x));
  };
  // sd_softplus<T, T>: (x > 0 ? x : 0) + sd_log1p(sd_exp(-(x < 0 ? -x : x))).
  auto nativeSoftplus = [&](mlir::Value x) -> mlir::Value {
    auto zero = computeConst(0.0);
    auto absX = select(cmp(mlir::arith::CmpFPredicate::OLT, x, zero), neg(x), x);
    auto maxVal = select(cmp(mlir::arith::CmpFPredicate::OGT, x, zero), x, zero);
    auto expPart = emitNativeCudaExp(builder, loc, neg(absX));
    return add(maxVal, nativeLog1p(expPart));
  };
  // sd_tanh. float: sign = copysignf(1, x); p = powf((float)M_E, -(sign * x) * 2);
  // sign * ((1 - p) / (1 + p)). double: x <= 0 ? (p - 1) / (p + 1) with
  // p = pow(e, 2x) : (1 - p) / (1 + p) with p = pow(e, -2x).
  auto nativeTanh = [&](mlir::Value x) -> mlir::Value {
    auto one = computeConst(1.0);
    auto e = computeConst(2.71828182845904523536028747135266250);
    if (!computeIsF64) {
      auto i32TensorType = mlir::RankedTensorType::get(tensorType.getShape(), builder.getI32Type(),
                                                       tensorType.getEncoding());
      auto bits = builder.create<mlir::triton::BitcastOp>(loc, i32TensorType, x);
      auto zeroI = builder.create<mlir::arith::ConstantOp>(loc, builder.getI32Type(),
                                                           builder.getI32IntegerAttr(0));
      auto zeroBits = builder.create<mlir::triton::SplatOp>(loc, i32TensorType, zeroI);
      auto signBitSet = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, bits, zeroBits);
      auto sign = select(signBitSet, computeConst(-1.0), one);
      auto av = mul(sign, x);
      auto p = emitNativeCudaPow(builder, loc, e, mul(neg(av), computeConst(2.0)));
      return mul(sign, div(sub(one, p), add(one, p)));
    }
    auto pNeg = emitNativeCudaPow(builder, loc, e, mul(x, computeConst(2.0)));
    auto negBranch = div(sub(pNeg, one), add(pNeg, one));
    auto pPos = emitNativeCudaPow(builder, loc, e, mul(x, computeConst(-2.0)));
    auto posBranch = div(sub(one, pPos), add(one, pPos));
    return select(cmp(mlir::arith::CmpFPredicate::OLE, x, computeConst(0.0)), negBranch, posBranch);
  };
  // The scalar operand of a scalar-family op. LegacyScalarOp reads tArg 0 (or
  // input 1) and has no default; the declarable activation ops (relu, elu,
  // lrelu) default a missing tArg. Input 1 is not bound by a unary slot, so a
  // second input always declines.
  const bool isDeclarableOp = slot.legacy.legacyOpType == LEGACY_NOT_SET;
  auto scalarOperand = [&](bool declarableHasDefault, double declarableDefault) -> double {
    if (slot.wiring.numInputs >= 2) decline("takes its scalar operand from input 1, which a unary slot does not bind");
    if (slot.args.numTArgs > 0 && slot.args.tArgs) return slot.args.tArgs[0];
    if (isDeclarableOp && declarableHasDefault) return declarableDefault;
    decline("has no scalar operand in tArg 0");
    return 0.0;  // unreachable
  };
  // The clip rows of the op table: the declared custom op clipbyvalue (on a declarable
  // slot, its exact registered name or its one DECLARE_SYN "ClipByValue", the name the
  // Java op sends) and the legacy TRANSFORM_SAME ClipByValue (op 19), which
  // has a different contract (extraParams bounds, no lo < hi check) and is lowered only
  // by the module builders' emitClipByValueSlot.
  const bool isClipOp = mapping.tritonIrOp == "custom.clamp";
  if (isClipOp) {
    if (slot.legacy.legacyOpType == LEGACY_TRANSFORM_SAME && slot.legacy.legacyOpNum == 19) {
      decline("is the legacy ClipByValue transform; only the module builders' clip lowering "
              "implements its extraParams contract");
    }
    if (!isDeclarableOp || (slot.ident.opName != "clipbyvalue" && slot.ident.opName != "ClipByValue")) {
      decline("is neither the clipbyvalue custom op nor the legacy ClipByValue transform");
    }
  }
  if (!isClipOp && slot.wiring.numInputs >= 2) {
    decline("has a second input, which a unary lowering would ignore");
  }

  if (opKey == "relu") {
    // scalar::RELU(x, cutoff): x < cutoff ? cutoff : x, cutoff = tArg 0 (relu.cpp
    // default 0.0) stored as T. NaN passes through; -0 is kept.
    requireStorage(/*valuePreserving=*/true, /*floatOnce=*/false);
    auto cutoff = storageConst(scalarOperand(true, 0.0));
    return select(cmp(mlir::arith::CmpFPredicate::OLT, input, cutoff), cutoff, input);
  }

  if (opKey == "sigmoid") {
    requireStorage(/*valuePreserving=*/false, /*floatOnce=*/true);
    return narrowToStorage(nativeSigmoid(input));
  }

  if (opKey == "tanh") {
    requireStorage(false, false);
    return nativeTanh(input);
  }

  if (opKey == "gelu") {
    // transform::GELU: x * sd_sigmoid<T, T>(static_cast<T>(1.702f) * x).
    requireStorage(false, false);
    auto scaled = mul(computeConst(static_cast<double>(1.702f)), input);
    return mul(input, nativeSigmoid(scaled));
  }

  if (opKey == "exp") {
    requireStorage(false, false);
    return emitNativeCudaExp(builder, loc, input);
  }

  if (opKey == "log") {
    requireStorage(false, false);
    return emitNativeCudaLog(builder, loc, input);
  }

  if (opKey == "abs") {
    requireStorage(true, false);
    return nativeAbs(input);
  }

  if (opKey == "sqrt") {
    // Native sqrtf is round-to-nearest; Triton's generic FP32 math.sqrt lowers
    // to the approximate instruction, so precise_sqrt is used for FP32.
    requireStorage(false, false);
    return nativeSqrt(input);
  }

  if (opKey == "square") {
    requireStorage(false, false);
    return mul(input, input);
  }

  if (opKey == "pow") {
    // scalar::Pow(x, s) = sd_pow<T, T, T>(x, s) -> powf/pow, s = tArg 0 stored
    // as T. The two-input broadcastable Pow is a BINARY op; a unary slot that
    // carries a second input or no exponent cannot be expressed here.
    requireStorage(false, false);
    return emitNativeCudaPow(builder, loc, input, storageConst(scalarOperand(false, 0.0)));
  }

  if (isClipOp) {
    // Every module builder lowers clip_by_value through emitClipByValueSlot
    // (TritonIRBuilder_module.cpp), which knows the storage dtype and the bound buffers.
    // This tArg-only form remains for callers without that context. Native semantics
    // (generic/transforms/clip_by_value.cpp, helpers/{cpu,cuda}/clip):
    //   z = x > hi ? (T)hi : (x < lo ? (T)lo : x)
    // With three or more inputs native ignores the tArgs and clips against ELEMENT 0 of
    // inputs 1 and 2, which this emitter cannot read, so that form is rejected here (the
    // compile fails and the segment runs natively). Eager rejects lo >= hi, so does this.
    // Select semantics, not maximumf/minimumf, keep native NaN-bound and signed-zero results.
    if (slot.wiring.numInputs >= 3) {
      std::string msg = "TritonIRBuilder::emitUnaryElementwise: '" + opName +
                        "' with bound inputs must be lowered by a module builder (element-0 bound loads)";
      THROW_EXCEPTION(msg.c_str());
    }
    if (slot.args.numTArgs < 2 || slot.args.tArgs == nullptr) {
      std::string msg = "TritonIRBuilder::emitUnaryElementwise: '" + opName +
                        "' needs its bounds as two tArgs or as inputs 1 and 2 resolved by the section builder";
      THROW_EXCEPTION(msg.c_str());
    }
    if (!(slot.args.tArgs[0] < slot.args.tArgs[1])) {
      std::string msg = "TritonIRBuilder::emitUnaryElementwise: '" + opName +
                        "' left bound must be less than right bound (eager clip_by_value rejects this call)";
      THROW_EXCEPTION(msg.c_str());
    }
    // Native compares x in its own type T against (T)bound. That is reproduced
    // exactly only when T is f32/f64 (no promotion happened); integer and
    // half/bfloat16 inputs were widened to f32 above, so decline them here
    // rather than compare against differently rounded bounds. The module
    // builders' emitClipByValueSlot handles those dtypes exactly.
    if (!unpromotedElementType.isF32() && !unpromotedElementType.isF64()) {
      std::string msg = "TritonIRBuilder::emitUnaryElementwise: '" + opName +
                        "' on a non-f32/f64 input needs storage-type bounds; only the module "
                        "builders' clip lowering provides them";
      THROW_EXCEPTION(msg.c_str());
    }
    auto boundSplat = [&](double bound) -> mlir::Value {
      auto elementType = tensorType.getElementType();
      auto constant = builder.create<mlir::arith::ConstantOp>(
          loc, elementType, builder.getFloatAttr(elementType, bound));
      return builder.create<mlir::triton::SplatOp>(loc, tensorType, constant);
    };
    auto minSplat = boundSplat(slot.args.tArgs[0]);
    auto maxSplat = boundSplat(slot.args.tArgs[1]);
    auto aboveHi = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, input, maxSplat);
    auto belowLo = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, input, minSplat);
    auto lowerClipped = builder.create<mlir::arith::SelectOp>(loc, belowLo, minSplat, input);
    return builder.create<mlir::arith::SelectOp>(loc, aboveHi, maxSplat, lowerClipped);
  }

  if (opKey == "neg") {
    requireStorage(true, false);
    return neg(input);
  }

  if (opKey == "Reciprocal") {
    // transform::Reciprocal: static_cast<T>(1) / x, IEEE division.
    requireStorage(false, false);
    return div(computeConst(1.0), input);
  }

  if (opKey == "rsqrt") {
    // transform::RSqrt: static_cast<Z>(1.0) / sd_sqrt(x), both IEEE-rounded.
    requireStorage(false, false);
    return div(computeConst(1.0), nativeSqrt(input));
  }

  if (opKey == "sign") {
    // transform::Sign: (x > 0) - (x < 0) as T; NaN and +-0 give +0.
    requireStorage(true, false);
    auto zero = computeConst(0.0);
    auto negPart = select(cmp(mlir::arith::CmpFPredicate::OLT, input, zero), computeConst(-1.0), zero);
    return select(cmp(mlir::arith::CmpFPredicate::OGT, input, zero), computeConst(1.0), negPart);
  }

  if (opKey == "erf") {
    // p_erf: erff / erf; 16-bit T is (T)erff((float)x).
    requireStorage(false, true);
    return narrowToStorage(libdevice("__nv_erff", "__nv_erf", input));
  }

  if (opKey == "erfc") {
    // p_erfc: erfcf / erfc (not 1 - erf, which cancels for large x).
    requireStorage(false, true);
    return narrowToStorage(libdevice("__nv_erfcf", "__nv_erfc", input));
  }

  if (opKey == "Log1p") {
    // transform::Log1p: sd_log1p<T, T>(x) — log1pf / log1p, sd_log(0) at x == -1.
    requireStorage(false, false);
    return nativeLog1p(input);
  }
  if (opKey == "expm1") {
    requireStorage(false, false);
    return nativeExpm1(input);
  }
  if (opKey == "logsigmoid") {
    // ops.h uses AggregateType<T> (float for HALF), then one storage rounding.
    requireStorage(false, true);
    return narrowToStorage(neg(nativeLog1p(emitNativeCudaExp(builder, loc, neg(input)))));
  }

  if (opKey == "ceil") {
    // p_ceil: ceilf / ceil; 16-bit T rounds an integral value, which T holds exactly.
    requireStorage(true, false);
    return builder.create<mlir::math::CeilOp>(loc, input);
  }

  if (opKey == "Floor") {
    requireStorage(true, false);
    return builder.create<mlir::math::FloorOp>(loc, input);
  }

  if (opKey == "round") {
    // p_round: roundf / round (half away from zero), NOT round-half-even.
    requireStorage(true, false);
    return libdevice("__nv_roundf", "__nv_round", input);
  }

  if (opKey == "sin") {
    requireStorage(false, true);
    return narrowToStorage(emitNativeCudaSin(builder, loc, input));
  }

  if (opKey == "cos") {
    requireStorage(false, true);
    return narrowToStorage(emitNativeCudaCos(builder, loc, input));
  }

  if (opKey == "leakyrelu") {
    // scalar::LeakyRELU(x, alpha): x < 0 ? alpha * x : x, alpha stored as T.
    // The declarable lrelu narrows its tArg to float (default 0.01f) first;
    // LegacyScalarOp uses tArg 0 as given.
    requireStorage(false, false);
    double alpha = scalarOperand(true, static_cast<double>(0.01f));
    if (isDeclarableOp) alpha = static_cast<double>(static_cast<float>(alpha));
    auto product = mul(storageConst(alpha), input);
    return select(cmp(mlir::arith::CmpFPredicate::OLT, input, computeConst(0.0)), product, input);
  }

  if (opKey == "silu" || opKey == "swish") {
    // transform::Swish: AccT x; x * sd_sigmoid<AccT, AccT>(x), narrowed once
    // (AccT = float for 16-bit T). The reciprocal and the multiply are separate
    // roundings, never folded into x / denominator.
    requireStorage(false, true);
    return narrowToStorage(mul(input, nativeSigmoid(input)));
  }

  if (opKey == "mish") {
    // transform::Mish: x * sd_tanh<T, T>(sd_softplus<T, T>(x)).
    requireStorage(false, false);
    return mul(input, nativeTanh(nativeSoftplus(input)));
  }

  if (opKey == "elu") {
    // scalar::ELU -> sd_elu(x, (T)alpha): x >= 0 ? x : alpha * sd_expm1(x),
    // alpha = tArg 0 (elu.cpp default 1).
    requireStorage(false, false);
    auto alpha = storageConst(scalarOperand(true, 1.0));
    auto negPart = mul(alpha, nativeExpm1(input));
    return select(cmp(mlir::arith::CmpFPredicate::OGE, input, computeConst(0.0)), input, negPart);
  }

  if (opKey == "selu") {
    // transform::SELU: x > 0 ? LAMBDA * x : LAMBDA * (ALPHA * sd_expm1(x)); two
    // separately rounded products (nothing for nvcc to contract).
    requireStorage(false, false);
    auto lambda = computeConst(1.0507009873554804934193349852946);
    auto alpha = computeConst(1.6732632423543772848170429916717);
    auto inner = mul(alpha, nativeExpm1(input));
    return select(cmp(mlir::arith::CmpFPredicate::OGT, input, computeConst(0.0)),
                  mul(lambda, input), mul(lambda, inner));
  }

  if (opKey == "softplus") {
    requireStorage(false, false);
    return nativeSoftplus(input);
  }

  if (opKey == "softsign") {
    // sd_softsign: x / (1 + sd_abs(x)).
    requireStorage(false, false);
    return div(input, add(computeConst(1.0), nativeAbs(input)));
  }

  if (opKey == "hard_sigmoid" || opKey == "hardsigmoid") {
    // transform::HardSigmoid: sd_min(1, sd_max(0, 0.2f * x + 0.5f)); nvcc
    // contracts the affine part into one fma. sd_max(0, v) = 0 > v ? 0 : v and
    // sd_min(1, m) = 1 < m ? 1 : m, so NaN propagates.
    requireStorage(false, false);
    auto zero = computeConst(0.0);
    auto one = computeConst(1.0);
    auto affine = emitNativeCudaFmaRn(builder, loc, computeConst(static_cast<double>(0.2f)), input,
                                      computeConst(static_cast<double>(0.5f)));
    auto lower = select(cmp(mlir::arith::CmpFPredicate::OGT, zero, affine), zero, affine);
    return select(cmp(mlir::arith::CmpFPredicate::OLT, one, lower), one, lower);
  }

  if (opKey == "hardtanh") {
    // transform::HardTanh: x < -1 ? -1 : (x > 1 ? 1 : x); NaN passes through.
    requireStorage(true, false);
    auto negOne = computeConst(-1.0);
    auto one = computeConst(1.0);
    auto upper = select(cmp(mlir::arith::CmpFPredicate::OGT, input, one), one, input);
    return select(cmp(mlir::arith::CmpFPredicate::OLT, input, negOne), negOne, upper);
  }

  if (opKey == "relu6") {
    // scalar::RELU6(x, cutoff): r = x < cutoff ? cutoff : x; r < 6 ? r : 6.
    // relu6.cpp requires the cutoff tArg.
    requireStorage(true, false);
    auto cutoff = storageConst(scalarOperand(false, 0.0));
    auto six = computeConst(6.0);
    auto relu = select(cmp(mlir::arith::CmpFPredicate::OLT, input, cutoff), cutoff, input);
    return select(cmp(mlir::arith::CmpFPredicate::OLT, relu, six), relu, six);
  }

  // Scalar binary ops: the second operand is tArg 0 stored as T. A missing
  // scalar is not defaulted — the slot cannot be expressed.
  const bool isScalarOp = opKey == "add_scalar" || opKey == "sub_scalar" ||
                          opKey == "mul_scalar" || opKey == "div_scalar" ||
                          opKey == "rsub_scalar" || opKey == "rdiv_scalar";
  if (isScalarOp) {
    requireStorage(false, false);
    auto scalar = storageConst(scalarOperand(false, 0.0));
    if (opKey == "add_scalar") return add(input, scalar);
    if (opKey == "sub_scalar") return sub(input, scalar);
    if (opKey == "mul_scalar") return mul(input, scalar);
    if (opKey == "div_scalar") return div(input, scalar);
    if (opKey == "rsub_scalar") return sub(scalar, input);
    return div(scalar, input);  // rdiv_scalar
  }

  std::string msg = "TritonIRBuilder::emitUnaryElementwise: unknown op '" + opName +
                    "' — categorized as UNARY_ELEMENTWISE but has no emitter. "
                    "Either add an emitter or recategorize this op.";
  THROW_EXCEPTION(msg.c_str());
  return input;  // unreachable
}

// ─── Comparison op emission ─────────────────────────────────────────────────

mlir::Value TritonIRBuilder::emitComparisonOp(mlir::OpBuilder& builder, mlir::Location loc,
                                               const std::string& opName,
                                               mlir::Value lhs, mlir::Value rhs, int blockSize) {
  // Exact declared names (tritonOpKey maps the "equal" synonym to "equals").
  // "Equals"/"NotEquals" are the BOOLEAN_OPs eq_scalar/neq_scalar, not
  // per-element comparisons, and never reach this emitter.
  const std::string opKey = tritonOpKey(opName);

  bool lhsIsFloat = isFloatType(lhs.getType());
  bool rhsIsFloat = isFloatType(rhs.getType());

  // If either operand is float, promote both to a common float type
  if (lhsIsFloat || rhsIsFloat) {
    auto floatTy = commonFloatType(builder, lhs, rhs);
    lhs = castTo(builder, loc, lhs, floatTy);
    rhs = castTo(builder, loc, rhs, floatTy);

    mlir::arith::CmpFPredicate pred;
    if (opKey == "greater" || opKey == "greaterthan_scalar") pred = mlir::arith::CmpFPredicate::OGT;
    else if (opKey == "greater_equal" || opKey == "greaterthanorequal_scalar") pred = mlir::arith::CmpFPredicate::OGE;
    else if (opKey == "less" || opKey == "lessthan_scalar") pred = mlir::arith::CmpFPredicate::OLT;
    else if (opKey == "less_equal" || opKey == "lessthanorequal_scalar") pred = mlir::arith::CmpFPredicate::OLE;
    else if (opKey == "equals" || opKey == "equals_scalar") pred = mlir::arith::CmpFPredicate::OEQ;
    // Native NotEqualTo is d1 != d2, which is true when either side is NaN
    // (unordered), unlike the ordered ONE predicate.
    else if (opKey == "not_equals" || opKey == "notequals_scalar") pred = mlir::arith::CmpFPredicate::UNE;
    else {
      std::string msg = "TritonIRBuilder::emitComparisonOp: unknown float comparison '" + opName +
                        "' — categorized as COMPARISON but has no emitter.";
      THROW_EXCEPTION(msg.c_str());
      pred = mlir::arith::CmpFPredicate::OEQ;  // unreachable
    }
    return builder.create<mlir::arith::CmpFOp>(loc, pred, lhs, rhs);
  } else {
    // Both integer — coerce to same width
    auto intTy = commonIntType(lhs, rhs);
    lhs = castTo(builder, loc, lhs, intTy);
    rhs = castTo(builder, loc, rhs, intTy);

    mlir::arith::CmpIPredicate pred;
    if (opKey == "greater" || opKey == "greaterthan_scalar") pred = mlir::arith::CmpIPredicate::sgt;
    else if (opKey == "greater_equal" || opKey == "greaterthanorequal_scalar") pred = mlir::arith::CmpIPredicate::sge;
    else if (opKey == "less" || opKey == "lessthan_scalar") pred = mlir::arith::CmpIPredicate::slt;
    else if (opKey == "less_equal" || opKey == "lessthanorequal_scalar") pred = mlir::arith::CmpIPredicate::sle;
    else if (opKey == "equals" || opKey == "equals_scalar") pred = mlir::arith::CmpIPredicate::eq;
    else if (opKey == "not_equals" || opKey == "notequals_scalar") pred = mlir::arith::CmpIPredicate::ne;
    else {
      std::string msg = "TritonIRBuilder::emitComparisonOp: unknown int comparison '" + opName +
                        "' — categorized as COMPARISON but has no emitter.";
      THROW_EXCEPTION(msg.c_str());
      pred = mlir::arith::CmpIPredicate::eq;  // unreachable
    }
    return builder.create<mlir::arith::CmpIOp>(loc, pred, lhs, rhs);
  }
}

// ─── Logical op emission ────────────────────────────────────────────────────

mlir::Value TritonIRBuilder::emitLogicalOp(mlir::OpBuilder& builder, mlir::Location loc,
                                            const std::string& opName,
                                            mlir::Value lhs, mlir::Value rhs, int blockSize) {
  const std::string opKey = tritonOpKey(opName);

  // Coerce both inputs to i1 (bool)
  lhs = castTo(builder, loc, lhs, builder.getI1Type());

  // Unary boolean_not — single input XOR with all-ones
  if (opKey == "boolean_not") {
    auto tensorTy = mlir::cast<mlir::RankedTensorType>(lhs.getType());
    auto trueAttr = builder.getIntegerAttr(builder.getI1Type(), 1);
    auto trueScalar = builder.create<mlir::arith::ConstantOp>(loc, builder.getI1Type(), trueAttr);
    auto allOnes = builder.create<mlir::triton::SplatOp>(loc, tensorTy, trueScalar);
    return builder.create<mlir::arith::XOrIOp>(loc, lhs, allOnes);
  }

  // Binary logical ops
  rhs = castTo(builder, loc, rhs, builder.getI1Type());

  if (opKey == "boolean_and") {
    return builder.create<mlir::arith::AndIOp>(loc, lhs, rhs);
  }
  if (opKey == "boolean_or") {
    return builder.create<mlir::arith::OrIOp>(loc, lhs, rhs);
  }
  if (opKey == "boolean_xor") {
    return builder.create<mlir::arith::XOrIOp>(loc, lhs, rhs);
  }

  std::string msg = "TritonIRBuilder::emitLogicalOp: unknown logical op '" + opName +
                    "' — categorized as LOGICAL but has no emitter. "
                    "Either add an emitter or recategorize this op.";
  THROW_EXCEPTION(msg.c_str());
  return lhs;  // unreachable
}

// ─── Ternary select/where emission ──────────────────────────────────────────

mlir::Value TritonIRBuilder::emitTernaryOp(mlir::OpBuilder& builder, mlir::Location loc,
                                            mlir::Value condition, mlir::Value trueVal,
                                            mlir::Value falseVal, int blockSize) {
  // Condition must be i1 (bool)
  condition = castTo(builder, loc, condition, builder.getI1Type());

  // trueVal and falseVal must have same type — promote to common type
  auto trueElem = getElementType(trueVal);
  auto falseElem = getElementType(falseVal);

  if (trueElem != falseElem) {
    bool trueIsFloat = mlir::isa<mlir::FloatType>(trueElem);
    bool falseIsFloat = mlir::isa<mlir::FloatType>(falseElem);
    if (trueIsFloat || falseIsFloat) {
      auto floatTy = commonFloatType(builder, trueVal, falseVal);
      trueVal = castTo(builder, loc, trueVal, floatTy);
      falseVal = castTo(builder, loc, falseVal, floatTy);
    } else {
      auto intTy = commonIntType(trueVal, falseVal);
      trueVal = castTo(builder, loc, trueVal, intTy);
      falseVal = castTo(builder, loc, falseVal, intTy);
    }
  }

  return builder.create<mlir::arith::SelectOp>(loc, condition, trueVal, falseVal);
}

// ─── Normalization op emission ───────────────────────────────────────────────

mlir::Value TritonIRBuilder::emitNormalizationOp(mlir::OpBuilder& builder, mlir::Location loc,
                                                 const std::string& opName,
                                                 mlir::Value input, int axis,
                                                 mlir::RankedTensorType outputType,
                                                 mlir::Value scaleInput,
                                                 mlir::Value biasInput,
                                                 mlir::Value meanInput,
                                                 mlir::Value varianceInput,
                                                 float epsilon,
                                                 int64_t logicalReductionSize) {
  const std::string opKey = tritonOpKey(opName);

  // Promote primary input to float for math-heavy normalization arithmetic.
  input = promoteToFloat(builder, loc, input);
  // rms_norm.cu accumulates in AggregateType<promote_type3<T, G, T>>: double
  // whenever gamma is double, even for a float input.
  const bool isRmsKey = opKey == "rms_norm" || opKey == "skip_rms_norm";
  if (isRmsKey && scaleInput && getElementType(scaleInput).isF64() && !getElementType(input).isF64()) {
    input = castTo(builder, loc, input, builder.getF64Type());
  }
  auto tensorTy = mlir::cast<mlir::RankedTensorType>(input.getType());
  auto elemType = tensorTy.getElementType();

  // Optional affine/statistics tensors are consumed in float domain as well.
  if (scaleInput) scaleInput = promoteToFloat(builder, loc, scaleInput);
  if (biasInput) biasInput = promoteToFloat(builder, loc, biasInput);
  if (meanInput) meanInput = promoteToFloat(builder, loc, meanInput);
  if (varianceInput) varianceInput = promoteToFloat(builder, loc, varianceInput);

  int64_t normRank = tensorTy.getRank();
  if (axis < 0) axis += static_cast<int>(normRank);
  if (axis < 0 || axis >= static_cast<int>(normRank)) axis = 0;
  // Use logical reduction size (may differ from tensor shape if padded)
  int64_t reductionSize = logicalReductionSize > 0 ? logicalReductionSize : tensorTy.getShape()[axis];
  if (reductionSize <= 0) reductionSize = 1;

  auto makeReduce = [&](mlir::Value src, int reduceAxis, auto combinerFn) -> mlir::Value {
    auto op = builder.create<mlir::triton::ReduceOp>(loc, mlir::ValueRange{src}, reduceAxis);
    {
      auto& region = op.getCombineOp();
      auto* block = builder.createBlock(&region, {}, {elemType, elemType}, {loc, loc});
      builder.setInsertionPointToEnd(block);
      auto result = combinerFn(builder, loc, block->getArgument(0), block->getArgument(1));
      builder.create<mlir::triton::ReduceReturnOp>(loc, mlir::ValueRange{result});
    }
    builder.setInsertionPointAfter(op);
    return op->getResult(0);
  };

  auto addCombiner = [](mlir::OpBuilder& b, mlir::Location l, mlir::Value a, mlir::Value e) {
    return b.create<mlir::arith::AddFOp>(l, a, e).getResult();
  };
  auto maxCombiner = [](mlir::OpBuilder& b, mlir::Location l, mlir::Value a, mlir::Value e) {
    return b.create<mlir::arith::MaximumFOp>(l, a, e).getResult();
  };
  // A row tensor is padded to a power of two. Lanes past the logical row hold
  // the row load's 0.0 pad, or whatever an in-kernel producer computed there
  // (exp(0 - max), x - mean, a fused upstream op's value). Native's row loop
  // never visits those lanes, so every reduction below first replaces them with
  // its identity: -inf for the max, +0 for the sums (nativeBlockSum needs +0).
  mlir::Value rowLaneMask;
  if (normRank == 1 && reductionSize < tensorTy.getShape()[0]) {
    auto laneIdxType = mlir::RankedTensorType::get(tensorTy.getShape(), builder.getI32Type());
    auto lanes = builder.create<mlir::triton::MakeRangeOp>(loc, laneIdxType, 0, tensorTy.getShape()[0]);
    auto rowLen = builder.create<mlir::arith::ConstantIntOp>(loc, reductionSize, 32);
    auto rowLenSplat = builder.create<mlir::triton::SplatOp>(loc, laneIdxType, rowLen);
    rowLaneMask = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, lanes, rowLenSplat);
  }
  auto excludePadLanes = [&](mlir::Value value, double identity) -> mlir::Value {
    if (!rowLaneMask) return value;
    auto identityConst = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(elemType, identity));
    auto identitySplat = builder.create<mlir::triton::SplatOp>(loc, tensorTy, identityConst);
    return builder.create<mlir::arith::SelectOp>(loc, rowLaneMask, value, identitySplat);
  };
  const double maxIdentity = -std::numeric_limits<double>::infinity();

  // Native normalization kernels reduce a row with B threads through
  // device_primitives.cuh (blockReduceSum and blockAllReduceSum share the
  // tree): thread t left-folds elements t, t+B, t+2B, ... in index order from
  // +0, warpReduceSum adds lane + 16/8/4/2/1 within each warp, and warp 0 runs
  // the same shuffle tree over the warp totals. Generic tt.reduce reassociates
  // freely and differs by an ULP (reproduced: prefill rms_norm width 1024), so
  // the row is folded in the native association instead. reshape/trans/split
  // with allowReorder=false pin the lane mapping in values, so Triton's own
  // launch layout cannot change the arithmetic, and the libdevice _rn entry
  // points cannot be contracted. `row` must hold +0 in its pad lanes: a native
  // thread past the row adds nothing, and p + +0 == p for every partial (a fold
  // seeded from +0 never produces -0). A tree over min(paddedRow, B) lanes then
  // matches B threads bit for bit: the lanes and warps it drops hold zeros.
  enum class BlockFold { Sum, SumOfSquares };
  auto nativeBlockSum = [&](mlir::Value row, int64_t blockThreads, BlockFold fold) -> mlir::Value {
    auto isPowerOfTwo = [](int64_t v) { return v > 0 && (v & (v - 1)) == 0; };
    const int64_t rowLen = normRank == 1 ? tensorTy.getShape()[0] : 0;
    if (normRank != 1 || !isPowerOfTwo(rowLen) || reductionSize > rowLen) {
      std::string msg = "TritonIRBuilder::emitNormalizationOp: '" + opName +
                        "' needs a power-of-two rank-1 row to replay the native block reduction";
      THROW_EXCEPTION(msg.c_str());
    }
    if (!isPowerOfTwo(blockThreads) || blockThreads % 32 != 0) {
      std::string msg = "TritonIRBuilder::emitNormalizationOp: '" + opName + "' native block of " +
                        std::to_string(blockThreads) +
                        " threads is not a power-of-two number of warps; its reduction cannot be replayed";
      THROW_EXCEPTION(msg.c_str());
    }
    if (!elemType.isF32() && !elemType.isF64()) {
      THROW_EXCEPTION("TritonIRBuilder::emitNormalizationOp: native block reduction replays f32/f64 only");
    }
    const char* addSymbol = elemType.isF64() ? "__nv_dadd_rn" : "__nv_fadd_rn";
    auto addRn = [&](mlir::Value lhs, mlir::Value rhs) -> mlir::Value {
      return builder.create<mlir::triton::ExternElementwiseOp>(
          loc, lhs.getType(), mlir::ValueRange{lhs, rhs},
          /*libname=*/"", /*libpath=*/"", addSymbol, /*pure=*/true).getResult();
    };

    // Stage 1: thread-local left fold. [k][t] = row[t + k*lanes]; the leading
    // axis is peeled by repeated halving (SplitOp splits the last dimension,
    // so the 2 is moved there first).
    const int64_t lanes = std::min<int64_t>(rowLen, blockThreads);
    const int64_t iters = rowLen / lanes;
    std::vector<mlir::Value> frontier;
    frontier.push_back(builder.create<mlir::triton::ReshapeOp>(
        loc, mlir::RankedTensorType::get({iters, lanes}, elemType), row, /*allowReorder=*/false));
    for (int64_t span = iters; span > 1; span /= 2) {
      std::vector<mlir::Value> next;
      const int64_t half = span / 2;
      for (const auto& block : frontier) {
        auto shaped = builder.create<mlir::triton::ReshapeOp>(
            loc, mlir::RankedTensorType::get({2, half, lanes}, elemType), block, /*allowReorder=*/false);
        auto transposed = builder.create<mlir::triton::TransOp>(loc, shaped, builder.getDenseI32ArrayAttr({1, 2, 0}));
        auto split = builder.create<mlir::triton::SplitOp>(loc, transposed);
        next.push_back(split.getResult(0));  // lower rows
        next.push_back(split.getResult(1));  // upper rows
      }
      frontier = std::move(next);
    }
    mlir::Value partials;
    if (fold == BlockFold::SumOfSquares) {
      // nvcc contracts `s += v * v` to fma(v, v, s); the first step from +0 is v*v.
      partials = emitNativeCudaMulRn(builder, loc, frontier[0], frontier[0]);
      for (int64_t k = 1; k < iters; ++k) {
        partials = emitNativeCudaFmaRn(builder, loc, frontier[k], frontier[k], partials);
      }
    } else {
      auto zero = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(elemType, 0.0));
      auto zeroSplat = builder.create<mlir::triton::SplatOp>(loc, frontier[0].getType(), zero);
      partials = addRn(zeroSplat, frontier[0]);
      for (int64_t k = 1; k < iters; ++k) partials = addRn(partials, frontier[k]);
    }

    // Stage 2: shuffle-down tree within each warp. A row narrower than a warp
    // only drops shuffle stages that add zeros.
    const int64_t warpWidth = std::min<int64_t>(lanes, 32);
    const int64_t numWarps = lanes / warpWidth;
    partials = builder.create<mlir::triton::ReshapeOp>(
        loc, mlir::RankedTensorType::get({numWarps, warpWidth}, elemType), partials, /*allowReorder=*/false);
    for (int64_t width = warpWidth; width > 1; width /= 2) {
      auto paired = builder.create<mlir::triton::ReshapeOp>(
          loc, mlir::RankedTensorType::get({numWarps, 2, width / 2}, elemType), partials, /*allowReorder=*/false);
      auto transposed = builder.create<mlir::triton::TransOp>(loc, paired, builder.getDenseI32ArrayAttr({0, 2, 1}));
      auto split = builder.create<mlir::triton::SplitOp>(loc, transposed);
      partials = addRn(split.getResult(0), split.getResult(1));
    }
    partials = builder.create<mlir::triton::ReshapeOp>(
        loc, mlir::RankedTensorType::get({numWarps}, elemType), partials, /*allowReorder=*/false);

    // Stage 3: warp 0's shuffle tree over the warp totals; its lanes past
    // numWarps hold zeros.
    for (int64_t width = numWarps; width > 1; width /= 2) {
      auto paired = builder.create<mlir::triton::ReshapeOp>(
          loc, mlir::RankedTensorType::get({2, width / 2}, elemType), partials, /*allowReorder=*/false);
      auto transposed = builder.create<mlir::triton::TransOp>(loc, paired, builder.getDenseI32ArrayAttr({1, 0}));
      auto split = builder.create<mlir::triton::SplitOp>(loc, transposed);
      partials = addRn(split.getResult(0), split.getResult(1));
    }
    // One element left; the reduce only extracts it as a scalar.
    return makeReduce(partials, 0, addCombiner);
  };

  auto scalarConst = [&](double value) -> mlir::Value {
    return builder.create<mlir::arith::ConstantOp>(loc, elemType, builder.getFloatAttr(elemType, value));
  };
  // sd_sqrt is IEEE sqrt and the reciprocal is a separate IEEE division;
  // math.rsqrt (or approximate sqrt/div lowering) changes raw bits.
  auto nativeInverseSqrt = [&](mlir::Value value) -> mlir::Value {
    mlir::Value root;
    if (elemType.isF32()) {
      root = builder.create<mlir::triton::PreciseSqrtOp>(loc, value);
    } else {
      root = builder.create<mlir::math::SqrtOp>(loc, value);
    }
    return emitNativeCudaDiv(builder, loc, scalarConst(1.0), root);
  };

  mlir::Value result;
  if (opKey == "softmax" || opKey == "log_softmax") {
    // activations.cu softMaxCuda: max, then the exp sum with getSoftmaxDims'
    // block (it depends only on the row length), then exp / sum or
    // (x - max) - log(sum). The max starts at the lowest finite AccT, not -inf:
    // an all -inf (fully masked) row keeps max = lowest, so x - max = -inf, the
    // exp clamp gives exp(-88) on every lane, and the row normalizes to 1/rowLen
    // (log: -inf) instead of -inf - -inf = NaN.
    auto lowest = builder.create<mlir::arith::ConstantOp>(
        loc, builder.getFloatAttr(elemType, llvm::APFloat::getLargest(
                                                mlir::cast<mlir::FloatType>(elemType).getFloatSemantics(),
                                                /*Negative=*/true)));
    auto maxResult = builder.create<mlir::arith::MaximumFOp>(
        loc, makeReduce(excludePadLanes(input, maxIdentity), axis, maxCombiner), lowest);
    auto maxSplat = builder.create<mlir::triton::SplatOp>(loc, tensorTy, maxResult);
    auto shifted = builder.create<mlir::arith::SubFOp>(loc, input, maxSplat);
    auto expShifted = emitNativeCudaExp(builder, loc, shifted);
    const int64_t softmaxBlock = static_cast<int64_t>(getSoftmaxDims(1, reductionSize).y);
    auto sumResult = nativeBlockSum(excludePadLanes(expShifted, 0.0), softmaxBlock, BlockFold::Sum);
    auto sumSplat = builder.create<mlir::triton::SplatOp>(loc, tensorTy, sumResult);
    if (opKey == "softmax") {
      // Native sums the AccT exps but stores each exp to the output type before
      // dividing, so a narrow output divides the rounded exp (a subnormal exp is
      // 0 in HALF, so a fully masked HALF row is 0, not 1/rowLen).
      mlir::Value numerator = expShifted;
      if (outputType && isNarrowFloat(outputType.getElementType())) {
        numerator = castTo(builder, loc, castTo(builder, loc, expShifted, outputType.getElementType()), elemType);
      }
      // Native normalizes with IEEE division (libnd4j builds without fast-math);
      // arith.divf on f32 lowers to the approximate div.full.
      result = emitNativeCudaDiv(builder, loc, numerator, sumSplat);
    } else {
      // The libdevice log is emitted on a tensor; every lane holds the sum.
      auto logSumSplat = emitNativeCudaLog(builder, loc, sumSplat);
      result = builder.create<mlir::arith::SubFOp>(loc, shifted, logSumSplat);
    }

  } else if (opKey == "rms_norm" || opKey == "skip_rms_norm") {
    // rms_norm.cu rmsNormKernel with rmsLaunchDims' block. skip_rms_norm: the
    // module adds skip and bias into `input` first, as the kernel does, so
    // `input` is the hidden row and no bias reaches here.
    const int64_t rmsBlock = static_cast<int64_t>(getLaunchDims("rms_norm_linear").y);
    auto sumSquared = nativeBlockSum(excludePadLanes(input, 0.0), rmsBlock, BlockFold::SumOfSquares);
    auto meanSquared = emitNativeCudaDiv(builder, loc, sumSquared, scalarConst(static_cast<double>(reductionSize)));
    auto meanPlusEps = builder.create<mlir::arith::AddFOp>(loc, meanSquared, scalarConst(static_cast<double>(epsilon)));
    auto invSplat = builder.create<mlir::triton::SplatOp>(loc, tensorTy, nativeInverseSqrt(meanPlusEps));
    // v * inv * scale, each product rounded (no contraction into a later add).
    result = emitNativeCudaMulRn(builder, loc, input, invSplat);
    if (scaleInput) result = emitNativeCudaMulRn(builder, loc, result, castTo(builder, loc, scaleInput, elemType));
    if (biasInput) {
      THROW_EXCEPTION("TritonIRBuilder::emitNormalizationOp: rms_norm takes no bias after normalization");
    }

  } else if (opKey == "layer_norm") {
    // layer_norm.cu layerNormKernel: two-pass mean / centered variance over
    // min(ceil32(rowLen), 1024) threads, which reduce exactly like 1024 threads
    // over the zero-padded row (see nativeBlockSum). layer_norm declares no
    // tArgs and layer_norm.cpp passes the kernel 1e-5f unconditionally, so the
    // slot's epsilon argument does not apply.
    constexpr int64_t kLayerNormMaxBlock = 1024;
    constexpr float kLayerNormEpsilon = 1e-5f;
    auto countVal = scalarConst(static_cast<double>(reductionSize));
    auto sumResult = nativeBlockSum(excludePadLanes(input, 0.0), kLayerNormMaxBlock, BlockFold::Sum);
    auto meanSplat = builder.create<mlir::triton::SplatOp>(loc, tensorTy, emitNativeCudaDiv(builder, loc, sumResult, countVal));
    mlir::Value centered = builder.create<mlir::arith::SubFOp>(loc, input, meanSplat);
    auto varSum = nativeBlockSum(excludePadLanes(centered, 0.0), kLayerNormMaxBlock, BlockFold::SumOfSquares);
    auto varPlusEps = builder.create<mlir::arith::AddFOp>(
        loc, emitNativeCudaDiv(builder, loc, varSum, countVal), scalarConst(static_cast<double>(kLayerNormEpsilon)));
    auto invStdSplat = builder.create<mlir::triton::SplatOp>(loc, tensorTy, nativeInverseSqrt(varPlusEps));
    mlir::Value normalized = emitNativeCudaMulRn(builder, loc, centered, invStdSplat);
    // fma(normalized, gain, bias) with a bias, normalized * gain without.
    mlir::Value gain = scaleInput ? castTo(builder, loc, scaleInput, elemType) : mlir::Value();
    if (biasInput) {
      if (!gain) THROW_EXCEPTION("TritonIRBuilder::emitNormalizationOp: layer_norm bias without gain");
      result = emitNativeCudaFmaRn(builder, loc, normalized, gain, castTo(builder, loc, biasInput, elemType));
    } else if (gain) {
      result = emitNativeCudaMulRn(builder, loc, normalized, gain);
    } else {
      result = normalized;
    }

  } else {
    // batchnorm, normalize_moments and the *_norm_bp ops have no op-table row
    // (no emitter), so they never reach here; any other name is a
    // table/emitter mismatch.
    std::string msg = "TritonIRBuilder::emitNormalizationOp: unsupported normalization '" + opName + "'";
    THROW_EXCEPTION(msg.c_str());
    return input;
  }

  if (!result) return input;
  if (outputType) {
    result = castTo(builder, loc, result, outputType.getElementType());
  }
  return result;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
