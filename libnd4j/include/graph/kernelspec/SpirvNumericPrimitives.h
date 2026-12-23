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
 *  SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_KERNELSPEC_SPIRVNUMERICPRIMITIVES_H
#define LIBND4J_KERNELSPEC_SPIRVNUMERICPRIMITIVES_H

// The MLIR arith/math-dialect numeric vocabulary every SPIR-V SIMT lane's
// scalar statements are built from: float<->float and float<->integer
// conversion, IEEE-exact fmod/divide/select/storage-rounding, and the
// accurate transcendental expansions (atan, sin/cos, tan, log, log1p, pow,
// erf/erfc) composed over KernelExprMath.h's shared width-parametric
// templates. Moved out of graph/vulkan/VulkanOpLowerings.cpp (ADR-0141/0154
// lane-sharing cleanup): every one of these is written in MLIR arith/math
// ops with no Vulkan API or SPIR-V-target-specific op anywhere in it, so
// they are flavor-neutral as code -- Level Zero's Kernel-flavor SPIR-V
// producer needs exactly the same expansions (a device-side atan is a
// device-side atan regardless of execution model), and promoting them here
// IS the sharing: Vulkan staying green after this move is what proves it.
//
// Every top-level entity below is `inline` in namespace kernelspec (never
// wrapped in its own anonymous namespace): a header-level anonymous
// namespace would give every including translation unit its own private
// copy, which is harmless while only VulkanOpLowerings.cpp includes this
// file but becomes a correctness trap the moment a second includer (Level
// Zero's own SPIR-V producer TU) appears -- two independently-defined,
// internally-linked copies of the same logic is exactly the "hand-copied
// sibling" ADR-0141 exists to rule out. `inline` keeps this ODR-clean from
// the first additional includer onward.
//
// Include only from translation units already compiled against MLIR
// (HAVE_MLIR), same contract as KernelExprMlirEmitter.h and
// graph/kernelspec/SpirvSimtPrimitives.h.
//
// vulkanSeparatelyRoundedLoc is the one renamed entry point
// (spirvSeparatelyRoundedLoc below): everything else keeps its original
// name, just moved into namespace kernelspec. isVulkanSeparatelyRoundedLoc
// stays Vulkan-named in VulkanOpLowerings.cpp -- it is declared in
// VulkanOpLowerings.h and called from VulkanPipelineCache.cpp, so it remains
// Vulkan's own public entry point, now implemented by reading
// kernelspec::kSeparatelyRoundedLocName below instead of a file-local
// duplicate. VulkanF64Math.cpp (shared with the Level Zero chip) calls the
// shared kernelspec::emitErfF32 directly.

#include <array/DataType.h>
#include <graph/kernelspec/ConversionCompositions.h>
#include <graph/kernelspec/ElementTypeMlir.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelExprIeeeMlir.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/kernelspec/KernelExprMlirEmitter.h>
#include <graph/kernelspec/MlirNarrowing.h>

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/Vector/IR/VectorOps.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Location.h>
#include <mlir/IR/Value.h>
#include <mlir/IR/ValueRange.h>

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/Support/Casting.h>

#include <cstdint>
#include <limits>
#include <utility>

namespace sd {
namespace kernelspec {

inline mlir::Type spirvGetElementType(mlir::Type type) {
  auto memref = llvm::dyn_cast<mlir::MemRefType>(type);
  return memref ? memref.getElementType() : mlir::Type{};
}

// The float an f64, or an integer of 32 or more bits bound for bfloat16,
// narrows through, rounded to odd (kernelspec/MlirNarrowing.h).
inline mlir::Value emitF64ToF32RoundedToOdd(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value value) {
  return kspecF64ToF32RoundedToOdd(builder, loc, value, kspecArithBitcast);
}

inline mlir::Value emitIntegerToF32RoundedToOdd(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value value,
                                                bool sourceUnsigned) {
  return kspecIntegerToF32RoundedToOdd(builder, loc, value, sourceUnsigned, kspecArithBitcast);
}

// The float DataTypes come from the central kspecFloatDataType, so the pair
// routes through conversionRuleOf / composeNarrowFloat (ConversionCompositions.h,
// ADR-0154) like every arith-dialect lane (CPU-MLIR, Triton, Vulkan).
inline mlir::Value convertFloat(mlir::OpBuilder& builder, mlir::Location loc,
                                mlir::Value value, mlir::FloatType destination) {
  auto source = llvm::dyn_cast<mlir::FloatType>(value.getType());
  if (!source || source == destination) return value;
  const sd::DataType from = kspecFloatDataType(source);
  const sd::DataType to = kspecFloatDataType(destination);
  MlirConversionLane lane{builder, loc, value.getType()};
  // The central float -> float dispatch (composeFloatConversion, ADR-0154):
  // a widening is exact with a HALF NaN pinned to its canonical widening
  // (OpFConvert keeps the payload) and BF16 -> DOUBLE through FLOAT32 (the
  // shared BF16 software lowering expands only to f32); a narrowing rounds
  // once with every NaN the target's canonical bits.
  return composeFloatConversion(lane, value, from, to);
}

inline mlir::Value convertScalar(mlir::OpBuilder& builder, mlir::Location loc,
                                 mlir::Value value, mlir::Type destination,
                                 bool sourceUnsigned,
                                 bool destinationUnsigned) {
  if (value.getType() == destination) return value;
  auto sourceFloat = llvm::dyn_cast<mlir::FloatType>(value.getType());
  auto destinationFloat = llvm::dyn_cast<mlir::FloatType>(destination);
  auto sourceInteger = llvm::dyn_cast<mlir::IntegerType>(value.getType());
  auto destinationInteger = llvm::dyn_cast<mlir::IntegerType>(destination);
  // Comparison results are logical i1 values, not signed one-bit integers.
  // Preserve true as 1 when converting to BOOL storage or numeric values.
  const bool sourceIsUnsigned = sourceUnsigned || (sourceInteger && sourceInteger.getWidth() == 1);
  if (sourceFloat && destinationFloat) {
    return convertFloat(builder, loc, value, destinationFloat);
  }
  if (sourceInteger && destinationFloat) {
    // bfloat16 is emulated through f32, and an integer of 32 or more bits can
    // round twice on the way; float16's range is exact in f32.
    if (llvm::isa<mlir::BFloat16Type>(destinationFloat) &&
        sourceInteger.getWidth() >= 32) {
      return convertFloat(
          builder, loc,
          emitIntegerToF32RoundedToOdd(builder, loc, value, sourceIsUnsigned),
          destinationFloat);
    }
    // An i1 is a predicate (true == 1), never a signed one-bit value (-1).
    return sourceIsUnsigned
               ? mlir::Value(builder.create<mlir::arith::UIToFPOp>(
                     loc, destinationFloat, value))
               : mlir::Value(builder.create<mlir::arith::SIToFPOp>(
                     loc, destinationFloat, value));
  }
  if (sourceFloat && destinationInteger) {
    return destinationUnsigned
               ? mlir::Value(builder.create<mlir::arith::FPToUIOp>(
                     loc, destinationInteger, value))
               : mlir::Value(builder.create<mlir::arith::FPToSIOp>(
                     loc, destinationInteger, value));
  }
  if (sourceInteger && destinationInteger) {
    const unsigned sourceWidth = sourceInteger.getWidth();
    const unsigned destinationWidth = destinationInteger.getWidth();
    if (sourceWidth == destinationWidth) return value;
    if (sourceWidth < destinationWidth) {
      // Widening preserves the source value (C conversion rules): UINT8 255
      // into an i32 compute value is 255, INT8 -5 into UINT16 is 65531. An
      // i1 is a predicate (true == 1), never a signed one-bit value, which
      // is exactly what sourceIsUnsigned already captures above.
      return sourceIsUnsigned
                 ? mlir::Value(builder.create<mlir::arith::ExtUIOp>(
                       loc, destinationInteger, value))
                 : mlir::Value(builder.create<mlir::arith::ExtSIOp>(
                       loc, destinationInteger, value));
    }
    return builder.create<mlir::arith::TruncIOp>(
        loc, destinationInteger, value);
  }
  return {};
}

inline mlir::Value floatConst(mlir::OpBuilder& b, mlir::Location l,
                              mlir::FloatType t, double v) {
  return b.create<mlir::arith::ConstantOp>(l, t, b.getFloatAttr(t, v));
}

inline mlir::Value loadAsScalar(mlir::OpBuilder& builder, mlir::Location loc,
                                mlir::Value memref,
                                mlir::ValueRange indices,
                                mlir::Type computeType,
                                bool sourceUnsigned,
                                bool computeUnsigned) {
  mlir::Value value = builder.create<mlir::memref::LoadOp>(
      loc, memref, indices);
  return convertScalar(builder, loc, value, computeType,
                       sourceUnsigned, computeUnsigned);
}

inline bool storeScalar(mlir::OpBuilder& builder, mlir::Location loc,
                        mlir::Value value, mlir::Value memref,
                        mlir::ValueRange indices, bool valueUnsigned,
                        bool destinationUnsigned) {
  mlir::Type storage = spirvGetElementType(memref.getType());
  mlir::Value converted = convertScalar(
      builder, loc, value, storage, valueUnsigned, destinationUnsigned);
  if (!converted) return false;
  builder.create<mlir::memref::StoreOp>(loc, converted, memref, indices);
  return true;
}

// exp(x + lo) * 2^extra for f32: bridges KernelExprMath.cpp's shared
// composeExpWithTailAndScale instead of
// hand-porting Cody-Waite reduction + Taylor kernel + power-of-two rescale a
// second time in this file -- that body (and its NaN handling, `lo`/`extra`
// meanings) now lives once, at KernelExprMath.cpp's expCore/
// composeExpWithTailAndScale; see composeExpWithTailAndScale's own doc
// comment in KernelExprMath.h for what `lo`/`extra` do.
inline mlir::Value emitExpF32Core(mlir::OpBuilder& b, mlir::Location l,
                                  mlir::Value v, mlir::Value lo,
                                  int32_t extra) {
  ExprGraph graph;
  const Expr xNode = graph.input(0);
  const Expr loNode = lo ? graph.input(1) : Expr();
  graph.setRoot(composeExpWithTailAndScale(graph, xNode, loNode, 32, extra));

  MlirEmitPolicy policy;
  policy.splatFn = &kspecSplatConstant;
  policy.floorFn = [](mlir::OpBuilder& bb, mlir::Location ll, mlir::Value x) {
    return bb.create<mlir::math::FloorOp>(ll, x);
  };
  policy.rintFn = [](mlir::OpBuilder& bb, mlir::Location ll, mlir::Value x) {
    return bb.create<mlir::math::RoundEvenOp>(ll, x);
  };
  policy.divFn = [](mlir::OpBuilder& bb, mlir::Location ll, mlir::Value x, mlir::Value y) {
    return bb.create<mlir::arith::DivFOp>(ll, x, y);
  };

  llvm::SmallVector<mlir::Value, 2> inputs{v};
  if (lo) inputs.push_back(lo);
  return emitKernelExpr(b, l, graph, inputs, {}, v, policy);
}

/// Fast, bit-exact exp(v + lo) for f32 on SPIR-V devices with native hardware
/// Float64 + Int64 (where f64 FMA/basic/round preserve subnormals in hardware).
/// Uses Cody-Waite range reduction in f64 (exact ln2 split, |r| <= ln2/2) +
/// degree-12 Horner polynomial in f64 (truncation error < 2^-52, giving < 0.500001
/// ULP of exact exp(x) across the entire binary32 domain including subnormals) +
/// exact 2-factor power-of-2 scaling via i32 exponent construction (no i64 ops,
/// no pow2FromExponent loops, no 96-entry select tree, no SoftFloat32 FMA arms).
inline mlir::Value emitExpF32FastF64(mlir::OpBuilder& b, mlir::Location l,
                                    mlir::Value v, mlir::Value lo = {}) {
  const mlir::FloatType f32 = b.getF32Type();
  const mlir::FloatType f64 = b.getF64Type();
  const mlir::IntegerType i32 = b.getI32Type();
  auto c32 = [&](double val) -> mlir::Value { return floatConst(b, l, f32, val); };
  auto c64 = [&](double val) -> mlir::Value { return floatConst(b, l, f64, val); };
  auto ci32 = [&](int32_t val) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(l, i32, b.getI32IntegerAttr(val));
  };

  const mlir::Value lower32 = c32(-104.0);
  const mlir::Value upper32 = c32(90.0);
  const mlir::Value zero32 = c32(0.0);
  const mlir::Value inf32 = c32(std::numeric_limits<double>::infinity());

  mlir::Value isNan = b.create<mlir::arith::CmpFOp>(l, mlir::arith::CmpFPredicate::UNO, v, v);
  if (lo) {
    mlir::Value loNan = b.create<mlir::arith::CmpFOp>(l, mlir::arith::CmpFPredicate::UNO, lo, lo);
    isNan = b.create<mlir::arith::OrIOp>(l, isNan, loNan);
  }
  const mlir::Value below = b.create<mlir::arith::CmpFOp>(l, mlir::arith::CmpFPredicate::OLT, v, lower32);
  const mlir::Value above = b.create<mlir::arith::CmpFOp>(l, mlir::arith::CmpFPredicate::OGT, v, upper32);
  const mlir::Value clamped = b.create<mlir::arith::SelectOp>(
      l, below, lower32, b.create<mlir::arith::SelectOp>(l, above, upper32, v));

  mlir::Value xd = b.create<mlir::arith::ExtFOp>(l, f64, clamped);
  if (lo) {
    // Only add finite tail when v is in range (if v was clamped/inf, bounded overrides res32).
    const mlir::Value loSafe = b.create<mlir::arith::SelectOp>(l, isNan, zero32, lo);
    xd = b.create<mlir::arith::AddFOp>(l, xd, b.create<mlir::arith::ExtFOp>(l, f64, loSafe));
  }

  // Exact Cody-Waite reduction in hardware f64: k = roundeven(xd / ln2), r = xd - k * (ln2_hi + ln2_lo).
  const mlir::Value k = b.create<mlir::math::RoundEvenOp>(
      l, b.create<mlir::arith::MulFOp>(l, xd, c64(0x1.71547652b82fep+0)));
  const mlir::Value negK = b.create<mlir::arith::NegFOp>(l, k);
  mlir::Value r = b.create<mlir::math::FmaOp>(l, negK, c64(0x1.62e42fefa39efp-1), xd);
  r = b.create<mlir::math::FmaOp>(l, negK, c64(0x1.abc9e3b39803fp-56), r);

  // Degree-12 Taylor polynomial in f64: |r| <= ln2/2 => error < 1.6e-16 < 2^-52.
  static constexpr double kInvFact[11] = {
      1.0 / 479001600.0,  // 1/12!
      1.0 / 39916800.0,   // 1/11!
      1.0 / 3628800.0,    // 1/10!
      1.0 / 362880.0,     // 1/9!
      1.0 / 40320.0,      // 1/8!
      1.0 / 5040.0,       // 1/7!
      1.0 / 720.0,        // 1/6!
      1.0 / 120.0,        // 1/5!
      1.0 / 24.0,         // 1/4!
      1.0 / 6.0,          // 1/3!
      1.0 / 2.0,          // 1/2!
  };
  mlir::Value p = c64(kInvFact[0]);
  for (int i = 1; i < 11; ++i) {
    p = b.create<mlir::math::FmaOp>(l, p, r, c64(kInvFact[i]));
  }
  const mlir::Value one64 = c64(1.0);
  p = b.create<mlir::math::FmaOp>(l, p, r, one64);
  p = b.create<mlir::math::FmaOp>(l, p, r, one64);

  // Exact power-of-2 scaling p * 2^k directly in f64 via vector<2xi32> -> f64
  // bitcast (k in [-150, 130] => biased f64 exponent k + 1023 in [873, 1153],
  // strictly normal power of two; zero i64 ops and zero f32->f64 ExtFOps).
  const mlir::Value ki = b.create<mlir::arith::FPToSIOp>(l, i32, k);
  const mlir::Value hiWord = b.create<mlir::arith::ShLIOp>(
      l, b.create<mlir::arith::AddIOp>(l, ki, ci32(1023)), ci32(20));
  const mlir::Value pair = b.create<mlir::vector::FromElementsOp>(
      l, mlir::VectorType::get({2}, i32), mlir::ValueRange{ci32(0), hiWord});
  const mlir::Value scaleVec = b.create<mlir::vector::BitCastOp>(l, mlir::VectorType::get({1}, f64), pair);
  const mlir::Value scale = b.create<mlir::vector::ExtractOp>(l, scaleVec, llvm::ArrayRef<int64_t>{0});
  const mlir::Value res64 = b.create<mlir::arith::MulFOp>(l, p, scale);
  const mlir::Value res32 = b.create<mlir::arith::TruncFOp>(l, f32, res64);

  const mlir::Value bounded = b.create<mlir::arith::SelectOp>(
      l, above, inf32, b.create<mlir::arith::SelectOp>(l, below, zero32, res32));
  const mlir::Value nanVal = lo ? mlir::Value(b.create<mlir::arith::AddFOp>(l, v, lo)) : v;
  return b.create<mlir::arith::SelectOp>(l, isNan, nanVal, bounded);
}

inline mlir::Value emitExpF32Project(mlir::OpBuilder& b, mlir::Location l, mlir::Value x);

inline mlir::Value emitExpAccurate(mlir::OpBuilder& b, mlir::Location l,
                                   mlir::Value v, bool /*fastF64*/) {
  auto ft = llvm::cast<mlir::FloatType>(v.getType());
  if (ft.isF64()) return b.create<mlir::math::ExpOp>(l, v);
  if (ft.isF32()) return emitExpF32Project(b, l, v);
  const mlir::FloatType f32 = b.getF32Type();
  const mlir::Value wide = convertFloat(b, l, v, f32);
  return convertFloat(b, l, emitExpF32Project(b, l, wide), ft);
}

/// Small f32 arithmetic vocabulary for the binary32 expansions below.
struct F32Ops {
  mlir::OpBuilder& b;
  mlir::Location l;
  bool fastF64 = false;
  mlir::FloatType f32() const { return b.getF32Type(); }
  mlir::Type i32() const { return b.getI32Type(); }
  mlir::Value c(double value) const {
    return floatConst(b, l, llvm::cast<mlir::FloatType>(f32()), value);
  }
  mlir::Value ci(int32_t value) const {
    return b.create<mlir::arith::ConstantOp>(l, i32(),
                                             b.getI32IntegerAttr(value));
  }
  mlir::Value add(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::AddFOp>(l, x, y);
  }
  mlir::Value sub(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::SubFOp>(l, x, y);
  }
  mlir::Value mul(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::MulFOp>(l, x, y);
  }
  mlir::Value div(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::DivFOp>(l, x, y);
  }
  mlir::Value neg(mlir::Value x) const {
    return b.create<mlir::arith::NegFOp>(l, x);
  }
  mlir::Value abs(mlir::Value x) const {
    return b.create<mlir::math::AbsFOp>(l, x);
  }
  mlir::Value sel(mlir::Value condition, mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::SelectOp>(l, condition, x, y);
  }
  mlir::Value lt(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::CmpFOp>(l, mlir::arith::CmpFPredicate::OLT,
                                         x, y);
  }
  mlir::Value bits(mlir::Value x) const {
    return b.create<mlir::arith::BitcastOp>(l, i32(), x);
  }
  mlir::Value fromBits(mlir::Value x) const {
    return b.create<mlir::arith::BitcastOp>(l, f32(), x);
  }
  mlir::Value andi(mlir::Value x, int32_t mask) const {
    return b.create<mlir::arith::AndIOp>(l, x, ci(mask));
  }
  mlir::Value cmpi(mlir::arith::CmpIPredicate predicate, mlir::Value x,
                   mlir::Value y) const {
    return b.create<mlir::arith::CmpIOp>(l, predicate, x, y);
  }
  // NaN decided on the bit pattern: without SignedZeroInfNanPreserve a
  // driver may fold an unordered float compare away.
  mlir::Value isNan(mlir::Value x) const {
    return cmpi(mlir::arith::CmpIPredicate::sgt, andi(bits(x), 0x7fffffff),
                ci(0x7f800000));
  }
  // Primitive map for shared width-parametric transcendental templates.
  mlir::Value select(mlir::Value p, mlir::Value x, mlir::Value y) const { return sel(p, x, y); }
  mlir::Value eq(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::CmpFOp>(l, mlir::arith::CmpFPredicate::OEQ, x, y);
  }
  mlir::Value fma(mlir::Value x, mlir::Value y, mlir::Value z) const { return add(mul(x, y), z); }
  mlir::Value cu(uint64_t x) const { return ci(static_cast<int32_t>(x)); }
  mlir::Value iadd(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::AddIOp>(l, x, y); }
  mlir::Value isub(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::SubIOp>(l, x, y); }
  mlir::Value imul(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::MulIOp>(l, x, y); }
  mlir::Value iand(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::AndIOp>(l, x, y); }
  mlir::Value ior(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::OrIOp>(l, x, y); }
  mlir::Value ixor(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::XOrIOp>(l, x, y); }
  mlir::Value ishl(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::ShLIOp>(l, x, y); }
  mlir::Value ishr(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::ShRSIOp>(l, x, y); }
  mlir::Value ishru(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::ShRUIOp>(l, x, y); }
  mlir::Value ieq(mlir::Value x, mlir::Value y) const { return cmpi(mlir::arith::CmpIPredicate::eq, x, y); }
  mlir::Value iult(mlir::Value x, mlir::Value y) const { return cmpi(mlir::arith::CmpIPredicate::ult, x, y); }
  mlir::Value islt(mlir::Value x, mlir::Value y) const { return cmpi(mlir::arith::CmpIPredicate::slt, x, y); }
  mlir::Value toUnsignedFloat(mlir::Value x) const { return b.create<mlir::arith::UIToFPOp>(l, f32(), x); }
  mlir::Value toFloat(mlir::Value x) const { return b.create<mlir::arith::SIToFPOp>(l, f32(), x); }
  mlir::Value toInt(mlir::Value x) const { return b.create<mlir::arith::FPToSIOp>(l, i32(), x); }
  mlir::Value roundEven(mlir::Value x) const { return b.create<mlir::math::RoundEvenOp>(l, x); }
  mlir::Value both(mlir::Value p, mlir::Value q) const { return b.create<mlir::arith::AndIOp>(l, p, q); }
  mlir::Value either(mlir::Value p, mlir::Value q) const { return b.create<mlir::arith::OrIOp>(l, p, q); }
  // exp(hi + lo) through the one shared exp algorithm.
  mlir::Value expWithTail(mlir::Value hi, mlir::Value lo) const {
    return fastF64 ? emitExpF32FastF64(b, l, hi, lo) : emitExpF32Core(b, l, hi, lo, 0);
  }
  // Branch-free control flow: both sides are emitted, then selected.
  template <typename Near, typename Far>
  TrigReduction<mlir::Value> branch(mlir::Value p, Near whenTrue, Far whenFalse) const {
    const auto t = whenTrue();
    const auto f = whenFalse();
    return {sel(p, t.hi, f.hi), sel(p, t.lo, f.lo), sel(p, t.n, f.n)};
  }
};

// erf / erfc in binary32: bridges KernelExprMath.cpp's shared
// composeErfFdlibm/composeErfcFdlibm through
// exprComposition(ExprOp::ERF/ERFC) instead of hand-porting fdlibm's
// s_erff.c rationals a second time in this file -- the float sibling of
// VulkanF64Math.cpp's binary64 erf (that file, shared with the Level Zero chip,
// routes every remaining f16/f32 math.erf through this).
inline mlir::Value emitErfF32(mlir::OpBuilder& b, mlir::Location l,
                              mlir::Value x, bool complement) {
  const ExprGraph graph = errorFunctionGraph(complement, 32);

  MlirEmitPolicy policy;
  policy.splatFn = &kspecSplatConstant;
  policy.floorFn = [](mlir::OpBuilder& bb, mlir::Location ll, mlir::Value v2) {
    return bb.create<mlir::math::FloorOp>(ll, v2);
  };
  policy.rintFn = [](mlir::OpBuilder& bb, mlir::Location ll, mlir::Value v2) {
    return bb.create<mlir::math::RoundEvenOp>(ll, v2);
  };
  policy.divFn = [](mlir::OpBuilder& bb, mlir::Location ll, mlir::Value a, mlir::Value c) {
    return bb.create<mlir::arith::DivFOp>(ll, a, c);
  };
  policy.absFn = [](mlir::OpBuilder& bb, mlir::Location ll, mlir::Value v2) {
    return bb.create<mlir::math::AbsFOp>(ll, v2);
  };

  // policy wires no expFn: errorFunctionGraph's erfTail reaches EXP as a
  // bare token (KernelExprMath.cpp, ADR-0141's single-source fix), which
  // this interpreter has no hook for and would otherwise throw on
  // (KernelExprMlirEmitter.h's requireHook). preExpandForMlirPolicy expands
  // it through the same shared composeExpCodyWaite every other EXP-
  // composing lane instantiates before the walk, exactly mirroring
  // VulkanF64Math.cpp's binary64 erfComposed/emitComposedGraph.
  const ExprGraph expanded = preExpandForMlirPolicy(graph, policy, 32);
  return emitKernelExpr(b, l, expanded, {x}, {}, x, policy);
}

inline mlir::Location spirvSeparatelyRoundedLoc(mlir::Location loc);

/// Piecewise-branched pure hardware-f32 exact erf(x) (fdlibm s_erff.c, < 1 ULP,
/// zero FP64 ops, zero SoftFloat32 on all normal inputs |x| >= 2^-14).
/// - |x| < 2^-14: untagged (8x + x*(8*pp0)) * 0.125 so VulkanSubnormalArithmeticPass
///   preserves every subnormal and signed -0.0f bit-for-bit.
/// - 2^-14 <= |x| < 0.84375: P(x^2)/Q(x^2), x + x*r (13 HW f32 ops + 1 HW div).
/// - 0.84375 <= |x| < 1.25: copysign(erx + P(|x|-1)/Q(|x|-1), x) (16 HW f32 ops + 1 HW div).
/// - 1.25 <= |x| < 4.0: copysign(1 - exp(-z^2 - 0.5625)*exp((z-|x|)(z+|x|) + R/S)/|x|, x)
///   with exact 11-bit masked z (mag & 0xFFFFF000) and binary32 Cody-Waite HW exp.
/// - |x| >= 4.0 or +/-Inf: copysign(1.0f, x) (exact in binary32 since erfc(4) < 2^-25);
///   NaN returns x unchanged.
inline mlir::Value emitErfF32Fast(mlir::OpBuilder& b, mlir::Location l, mlir::Value x) {
  const mlir::FloatType f32 = b.getF32Type();
  const mlir::IntegerType i32 = b.getI32Type();
  const mlir::Location exact = spirvSeparatelyRoundedLoc(l);
  auto c32 = [&](double val) -> mlir::Value { return floatConst(b, l, f32, val); };
  auto ci32 = [&](int32_t val) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(l, i32, b.getI32IntegerAttr(val));
  };
  auto hw = [&](mlir::Value v) -> mlir::Value {
    if (auto* def = v.getDefiningOp()) {
      def->setAttr("nd4j.subnormal_free", b.getUnitAttr());
    }
    return v;
  };
  auto hwMul = [&](mlir::Value a, mlir::Value c) -> mlir::Value {
    return hw(b.create<mlir::arith::MulFOp>(exact, a, c));
  };
  auto hwAdd = [&](mlir::Value a, mlir::Value c) -> mlir::Value {
    return hw(b.create<mlir::arith::AddFOp>(exact, a, c));
  };
  auto hwSub = [&](mlir::Value a, mlir::Value c) -> mlir::Value {
    return hw(b.create<mlir::arith::SubFOp>(exact, a, c));
  };
  auto hwDiv = [&](mlir::Value a, mlir::Value c) -> mlir::Value {
    return hw(b.create<mlir::arith::DivFOp>(exact, a, c));
  };
  auto hornerHw = [&](mlir::Value z, const double* c, int n) -> mlir::Value {
    mlir::Value acc = c32(c[n - 1]);
    for (int i = n - 2; i >= 0; --i) {
      acc = hwAdd(hwMul(acc, z), c32(c[i]));
    }
    return acc;
  };
  // Exact hardware-f32 exp(u) for bounded tail exponents u in [-17.0f, 1.0f]:
  // |k| <= 25, (k+127) in [102, 129], and |r| < 2^-24 is flushed to 0 so every
  // polynomial product is provably normal or exact zero (100% subnormal-free).
  auto expHwBounded = [&](mlir::Value u) -> mlir::Value {
    constexpr double kLn2 = 0.693147180559945309417232121458176568;
    constexpr double kLn2Hi = 0.693145751953125;  // 0x1.62e4p-1, exact 16-bit mantissa
    constexpr double kLn2Lo = kLn2 - kLn2Hi;
    const mlir::Value k = hw(b.create<mlir::math::RoundEvenOp>(l, hwMul(u, c32(0x1.71547652b82fep+0))));
    const mlir::Value negK = b.create<mlir::arith::NegFOp>(l, k);
    mlir::Value r = hw(b.create<mlir::math::FmaOp>(l, negK, c32(kLn2Hi), u));
    r = hw(b.create<mlir::math::FmaOp>(l, negK, c32(kLn2Lo), r));
    const mlir::Value rMag = b.create<mlir::arith::AndIOp>(
        l, b.create<mlir::arith::BitcastOp>(l, i32, r), ci32(0x7FFFFFFF));
    const mlir::Value rTiny = b.create<mlir::arith::CmpIOp>(
        l, mlir::arith::CmpIPredicate::ult, rMag, ci32(0x33800000));  // 2^-24
    r = b.create<mlir::arith::SelectOp>(l, rTiny, c32(0.0), r);
    mlir::Value p = c32(1.0 / 720.0);
    p = hw(b.create<mlir::math::FmaOp>(l, p, r, c32(1.0 / 120.0)));
    p = hw(b.create<mlir::math::FmaOp>(l, p, r, c32(1.0 / 24.0)));
    p = hw(b.create<mlir::math::FmaOp>(l, p, r, c32(1.0 / 6.0)));
    p = hw(b.create<mlir::math::FmaOp>(l, p, r, c32(0.5)));
    p = hw(b.create<mlir::math::FmaOp>(l, p, r, c32(1.0)));
    p = hw(b.create<mlir::math::FmaOp>(l, p, r, c32(1.0)));
    const mlir::Value kI32 = b.create<mlir::arith::FPToSIOp>(l, i32, k);
    const mlir::Value scaleBits = b.create<mlir::arith::ShLIOp>(
        l, b.create<mlir::arith::AddIOp>(l, kI32, ci32(127)), ci32(23));
    const mlir::Value scale = b.create<mlir::arith::BitcastOp>(l, f32, scaleBits);
    return hwMul(p, scale);
  };

  static constexpr double kPp[5] = {
      1.28379167095512558561e-01, -3.25042107247001499370e-01, -2.84817495755985104766e-02,
      -5.77027029648944159157e-03, -2.37630166566501626084e-05};
  static constexpr double kQq[6] = {
      1.0, 3.97917223959155352819e-01, 6.50222499887672944485e-02, 5.08130628187576562776e-03,
      1.32494738004321644526e-04, -3.96022827877536812320e-06};
  static constexpr double kPa[7] = {
      -2.36211856075265944077e-03, 4.14856118683748331666e-01, -3.72207876035701323847e-01,
      3.18346619901161753674e-01, -1.10894694282396677476e-01, 3.54783043256182359371e-02,
      -2.16637559486879084300e-03};
  static constexpr double kQa[7] = {
      1.0, 1.06420880400844228286e-01, 5.40397917702171048937e-01, 7.18286544141962662868e-02,
      1.26171219808761642112e-01, 1.36370839120290507362e-02, 1.19844998467991074170e-02};
  static constexpr double kRa[8] = {
      -9.86494403484714822705e-03, -6.93858572707181764372e-01, -1.05586262253232909814e+01,
      -6.23753324503260060396e+01, -1.62396669462573470355e+02, -1.84605092906711035994e+02,
      -8.12874355063065934246e+01, -9.81432934416914548592e+00};
  static constexpr double kSa[9] = {
      1.0, 1.96512716674392571292e+01, 1.37657754143519042600e+02, 4.34565877475229228821e+02,
      6.45387271733267880336e+02, 4.29008140027567833386e+02, 1.08635005541779435134e+02,
      6.57024977031928170135e+00, -6.04244152148580987438e-02};
  static constexpr double kRb[8] = {
      -9.86494292470009928597e-03, -7.99283237680523006574e-01, -1.77579549177547519889e+01,
      -1.60636384855821916062e+02, -6.37566443368389627722e+02, -1.02509513161107724954e+03,
      -4.83519191608651397019e+02, 0.0};
  static constexpr double kSb[9] = {
      1.0, 3.03380607434824582924e+01, 3.25792512996573918826e+02, 1.53672958608443695994e+03,
      3.19985821950859553908e+03, 2.55305040643316442583e+03, 4.74528541206955367215e+02,
      -2.24409524465858183362e+01, 0.0};
  static constexpr double kErx = 8.45062911510467529297e-01;

  const mlir::Value xBits = b.create<mlir::arith::BitcastOp>(l, i32, x);
  const mlir::Value signBit = b.create<mlir::arith::AndIOp>(l, xBits, ci32(static_cast<int32_t>(0x80000000u)));
  const mlir::Value mag = b.create<mlir::arith::AndIOp>(l, xBits, ci32(0x7FFFFFFF));
  const mlir::Value isSmall = b.create<mlir::arith::CmpIOp>(
      l, mlir::arith::CmpIPredicate::ult, mag, ci32(0x3F580000));  // |x| < 0.84375f

  auto smallIf = b.create<mlir::scf::IfOp>(l, mlir::TypeRange{f32}, isSmall, /*withElseRegion=*/true);
  {
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(smallIf.thenBlock());
    const mlir::Value isTiny = b.create<mlir::arith::CmpIOp>(
        l, mlir::arith::CmpIPredicate::ult, mag, ci32(0x38800000));  // |x| < 2^-14
    auto tinyIf = b.create<mlir::scf::IfOp>(l, mlir::TypeRange{f32}, isTiny, /*withElseRegion=*/true);
    {
      mlir::OpBuilder::InsertionGuard g2(b);
      b.setInsertionPointToStart(tinyIf.thenBlock());
      // Untagged: VulkanSubnormalArithmeticPass preserves subnormals & -0.0f bit-for-bit.
      const mlir::Value x8 = b.create<mlir::arith::MulFOp>(exact, c32(8.0), x);
      const mlir::Value xEfx8 = b.create<mlir::arith::MulFOp>(exact, x, c32(8.0 * kPp[0]));
      const mlir::Value sum8 = b.create<mlir::arith::AddFOp>(exact, x8, xEfx8);
      const mlir::Value resTiny = b.create<mlir::arith::MulFOp>(exact, c32(0.125), sum8);
      b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{resTiny});

      b.setInsertionPointToStart(tinyIf.elseBlock());
      const mlir::Value z = hwMul(x, x);
      const mlir::Value r = hwDiv(hornerHw(z, kPp, 5), hornerHw(z, kQq, 6));
      const mlir::Value resSmall = hwAdd(x, hwMul(x, r));
      b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{resSmall});
    }
    b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{tinyIf.getResult(0)});

    b.setInsertionPointToStart(smallIf.elseBlock());
    const mlir::Value ax = b.create<mlir::arith::BitcastOp>(l, f32, mag);
    const mlir::Value isMid = b.create<mlir::arith::CmpIOp>(
        l, mlir::arith::CmpIPredicate::ult, mag, ci32(0x3FA00000));  // |x| < 1.25f
    auto midIf = b.create<mlir::scf::IfOp>(l, mlir::TypeRange{f32}, isMid, /*withElseRegion=*/true);
    {
      mlir::OpBuilder::InsertionGuard g2(b);
      b.setInsertionPointToStart(midIf.thenBlock());
      const mlir::Value s = hwSub(ax, c32(1.0));
      const mlir::Value y = hwAdd(c32(kErx), hwDiv(hornerHw(s, kPa, 7), hornerHw(s, kQa, 7)));
      const mlir::Value ySigned = b.create<mlir::arith::BitcastOp>(
          l, f32, b.create<mlir::arith::OrIOp>(l, signBit, b.create<mlir::arith::BitcastOp>(l, i32, y)));
      b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{ySigned});

      b.setInsertionPointToStart(midIf.elseBlock());
      const mlir::Value isTail = b.create<mlir::arith::CmpIOp>(
          l, mlir::arith::CmpIPredicate::ult, mag, ci32(0x40800000));  // |x| < 4.0f
      auto tailIf = b.create<mlir::scf::IfOp>(l, mlir::TypeRange{f32}, isTail, /*withElseRegion=*/true);
      {
        mlir::OpBuilder::InsertionGuard g3(b);
        b.setInsertionPointToStart(tailIf.thenBlock());
        const mlir::Value s = hwDiv(c32(1.0), hwMul(ax, ax));
        const mlir::Value useA = b.create<mlir::arith::CmpFOp>(
            l, mlir::arith::CmpFPredicate::OLT, ax, c32(2.857142925262451));
        mlir::Value num = b.create<mlir::arith::SelectOp>(l, useA, c32(kRa[7]), c32(kRb[7]));
        for (int i = 6; i >= 0; --i) {
          const mlir::Value ci = b.create<mlir::arith::SelectOp>(l, useA, c32(kRa[i]), c32(kRb[i]));
          num = hwAdd(hwMul(num, s), ci);
        }
        mlir::Value den = b.create<mlir::arith::SelectOp>(l, useA, c32(kSa[8]), c32(kSb[8]));
        for (int i = 7; i >= 0; --i) {
          const mlir::Value ci = b.create<mlir::arith::SelectOp>(l, useA, c32(kSa[i]), c32(kSb[i]));
          den = hwAdd(hwMul(den, s), ci);
        }
        const mlir::Value z = b.create<mlir::arith::BitcastOp>(
            l, f32, b.create<mlir::arith::AndIOp>(l, mag, ci32(static_cast<int32_t>(0xFFFFF000u))));
        const mlir::Value hi = hwSub(b.create<mlir::arith::NegFOp>(l, hwMul(z, z)), c32(0.5625));
        const mlir::Value lo = hwAdd(hwMul(hwSub(z, ax), hwAdd(z, ax)), hwDiv(num, den));
        const mlir::Value tail = hwDiv(hwMul(expHwBounded(hi), expHwBounded(lo)), ax);
        const mlir::Value y = hwSub(c32(1.0), tail);
        const mlir::Value ySigned = b.create<mlir::arith::BitcastOp>(
            l, f32, b.create<mlir::arith::OrIOp>(l, signBit, b.create<mlir::arith::BitcastOp>(l, i32, y)));
        b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{ySigned});

        b.setInsertionPointToStart(tailIf.elseBlock());
        const mlir::Value isNan = b.create<mlir::arith::CmpIOp>(
            l, mlir::arith::CmpIPredicate::ugt, mag, ci32(0x7F800000));
        const mlir::Value oneSigned = b.create<mlir::arith::BitcastOp>(
            l, f32, b.create<mlir::arith::OrIOp>(l, signBit, ci32(0x3F800000)));
        const mlir::Value resBig = b.create<mlir::arith::SelectOp>(l, isNan, x, oneSigned);
        b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{resBig});
      }
      b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{tailIf.getResult(0)});
    }
    b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{midIf.getResult(0)});
  }
  return smallIf.getResult(0);
}

/// erf at libm accuracy on every float width: f64 through math.erf (expanded by
/// VulkanF64MathExpansionPass on SHADER or OpenCL erf on KERNEL), f32 through
/// emitErfF32Fast (piecewise HW-FP32 s_erff.c), f16/bf16 evaluated in f32 and rounded once.
inline mlir::Value emitErf(mlir::OpBuilder& b, mlir::Location l, mlir::Value v) {
  auto ft = llvm::cast<mlir::FloatType>(v.getType());
  if (ft.isF64()) return b.create<mlir::math::ErfOp>(l, v);
  if (ft.isF32()) return emitErfF32Fast(b, l, v);
  mlir::Value wide = convertFloat(b, l, v, b.getF32Type());
  return convertFloat(b, l, emitErfF32Fast(b, l, wide), ft);
}

/// atan in binary32 to < 1 ulp (fdlibm / FreeBSD-msun s_atanf.c) in pure
/// hardware FP32 (`nd4j.subnormal_free`, 0 SoftFloat32 ops, 0 FP64 ops):
/// - |x| < 2^-12 (0x39800000, incl. +-0 and all subnormals): returns x bit-for-bit.
/// - |x| >= 2^27 (0x4D000000, incl. +-Inf): returns copysign(pi/2, x) (0x3FC90FDB).
/// - NaN: returns x unchanged.
/// - 2^-12 <= |x| < 2^27: exact 5-interval reduction (num/den with 1 FMA residual
///   refinement -> < 0.501 ULP, every intermediate 0 or >= 2^-98 >> 2^-126) +
///   degree-11 even/odd polynomial (every intermediate 0 or >= 2^-112 >> 2^-126).
inline mlir::Value emitAtanF32(mlir::OpBuilder& b, mlir::Location l,
                               mlir::Value x) {
  const mlir::FloatType f32 = b.getF32Type();
  const mlir::IntegerType i32 = b.getI32Type();
  const mlir::Location exact = spirvSeparatelyRoundedLoc(l);
  auto c32 = [&](double val) -> mlir::Value {
    return floatConst(b, l, f32, static_cast<double>(static_cast<float>(val)));
  };
  auto ci32 = [&](int32_t val) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(l, i32, b.getI32IntegerAttr(val));
  };
  auto hw = [&](mlir::Value v) -> mlir::Value {
    if (auto* def = v.getDefiningOp()) {
      def->setAttr("nd4j.subnormal_free", b.getUnitAttr());
    }
    return v;
  };
  auto hwAdd = [&](mlir::Value u, mlir::Value v) -> mlir::Value {
    return hw(b.create<mlir::arith::AddFOp>(exact, u, v));
  };
  auto hwSub = [&](mlir::Value u, mlir::Value v) -> mlir::Value {
    return hw(b.create<mlir::arith::SubFOp>(exact, u, v));
  };
  auto hwMul = [&](mlir::Value u, mlir::Value v) -> mlir::Value {
    return hw(b.create<mlir::arith::MulFOp>(exact, u, v));
  };
  auto hwDiv = [&](mlir::Value u, mlir::Value v) -> mlir::Value {
    const mlir::Value q = hw(b.create<mlir::arith::DivFOp>(exact, u, v));
    const mlir::Value negQ = b.create<mlir::arith::NegFOp>(exact, q);
    const mlir::Value rem = hw(b.create<mlir::math::FmaOp>(exact, negQ, v, u));
    const mlir::Value corr = hw(b.create<mlir::arith::DivFOp>(exact, rem, v));
    return hwAdd(q, corr);
  };
  auto hwLt = [&](mlir::Value u, mlir::Value v) -> mlir::Value {
    return hw(b.create<mlir::arith::CmpFOp>(l, mlir::arith::CmpFPredicate::OLT, u, v));
  };

  const mlir::Value xBits = b.create<mlir::arith::BitcastOp>(l, i32, x);
  const mlir::Value signBit = b.create<mlir::arith::AndIOp>(l, xBits, ci32(static_cast<int32_t>(0x80000000u)));
  const mlir::Value mag = b.create<mlir::arith::AndIOp>(l, xBits, ci32(0x7FFFFFFF));
  const mlir::Value geMin = b.create<mlir::arith::CmpIOp>(
      l, mlir::arith::CmpIPredicate::uge, mag, ci32(0x39800000));  // 2^-12
  const mlir::Value ltMax = b.create<mlir::arith::CmpIOp>(
      l, mlir::arith::CmpIPredicate::ult, mag, ci32(0x4D000000));  // 2^27
  const mlir::Value inCore = b.create<mlir::arith::AndIOp>(l, geMin, ltMax);

  auto branch = b.create<mlir::scf::IfOp>(l, mlir::TypeRange{f32}, inCore, /*withElseRegion=*/true);
  {
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(branch.thenBlock());
    const mlir::Value ax = b.create<mlir::arith::BitcastOp>(l, f32, mag);
    const mlir::Value one = c32(1.0);
    const mlir::Value two = c32(2.0);
    const mlir::Value oneHalf = c32(1.5);
    const mlir::Value c0 = hwLt(ax, c32(0.4375));
    const mlir::Value c1 = hwLt(ax, c32(0.6875));
    const mlir::Value c2 = hwLt(ax, c32(1.1875));
    const mlir::Value c3 = hwLt(ax, c32(2.4375));
    auto pick = [&](const double* v) -> mlir::Value {
      mlir::Value s = b.create<mlir::arith::SelectOp>(l, c3, c32(v[2]), c32(v[3]));
      s = b.create<mlir::arith::SelectOp>(l, c2, c32(v[1]), s);
      s = b.create<mlir::arith::SelectOp>(l, c1, c32(v[0]), s);
      return b.create<mlir::arith::SelectOp>(l, c0, c32(0.0), s);
    };
    mlir::Value num = b.create<mlir::arith::SelectOp>(l, c3, hwSub(ax, oneHalf), c32(-1.0));
    num = b.create<mlir::arith::SelectOp>(l, c2, hwSub(ax, one), num);
    num = b.create<mlir::arith::SelectOp>(l, c1, hwSub(hwMul(two, ax), one), num);
    num = b.create<mlir::arith::SelectOp>(l, c0, ax, num);

    mlir::Value den = b.create<mlir::arith::SelectOp>(l, c3, hwAdd(one, hwMul(oneHalf, ax)), ax);
    den = b.create<mlir::arith::SelectOp>(l, c2, hwAdd(ax, one), den);
    den = b.create<mlir::arith::SelectOp>(l, c1, hwAdd(two, ax), den);
    den = b.create<mlir::arith::SelectOp>(l, c0, one, den);

    const mlir::Value t = hwDiv(num, den);
    const mlir::Value z = hwMul(t, t);
    const mlir::Value w = hwMul(z, z);

    const mlir::Value hi = pick(math::kernel::kAtanHiF32);
    const mlir::Value lo = pick(math::kernel::kAtanLoF32);
    mlir::Value pEven = c32(math::kernel::kAtanEvenF32[0]);
    pEven = hwAdd(hwMul(pEven, w), c32(math::kernel::kAtanEvenF32[1]));
    pEven = hwAdd(hwMul(pEven, w), c32(math::kernel::kAtanEvenF32[2]));
    const mlir::Value s1 = hwMul(z, pEven);
    mlir::Value pOdd = c32(math::kernel::kAtanOddF32[0]);
    pOdd = hwAdd(hwMul(pOdd, w), c32(math::kernel::kAtanOddF32[1]));
    const mlir::Value s2 = hwMul(w, pOdd);
    const mlir::Value correction = hwMul(t, hwAdd(s1, s2));
    const mlir::Value res0 = hwSub(t, correction);
    const mlir::Value resHi = hwSub(hi, hwSub(hwSub(correction, lo), t));
    const mlir::Value magRes = b.create<mlir::arith::SelectOp>(l, c0, res0, resHi);
    const mlir::Value resBits = b.create<mlir::arith::BitcastOp>(l, i32, magRes);
    const mlir::Value signedRes = b.create<mlir::arith::BitcastOp>(
        l, f32, b.create<mlir::arith::OrIOp>(l, resBits, signBit));
    b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{signedRes});
  }
  {
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(branch.elseBlock());
    const mlir::Value geMax = b.create<mlir::arith::CmpIOp>(
        l, mlir::arith::CmpIPredicate::uge, mag, ci32(0x4D000000));
    const mlir::Value leInf = b.create<mlir::arith::CmpIOp>(
        l, mlir::arith::CmpIPredicate::ule, mag, ci32(0x7F800000));
    const mlir::Value isLargeOrInf = b.create<mlir::arith::AndIOp>(l, geMax, leInf);
    const mlir::Value halfPiBits = b.create<mlir::arith::OrIOp>(l, signBit, ci32(0x3FC90FDB));
    const mlir::Value signedHalfPi = b.create<mlir::arith::BitcastOp>(l, f32, halfPiBits);
    const mlir::Value out = b.create<mlir::arith::SelectOp>(l, isLargeOrInf, signedHalfPi, x);
    b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{out});
  }
  return branch.getResult(0);
}

/// atan at libm accuracy on every float width: f64 through math.atan (the f64
/// expansion pass's fdlibm atan), f32 through emitAtanF32, f16/bf16 evaluated
/// in f32 and rounded once.
inline mlir::Value emitAtan(mlir::OpBuilder& b, mlir::Location l,
                            mlir::Value v) {
  auto ft = llvm::cast<mlir::FloatType>(v.getType());
  if (ft.isF64()) return b.create<mlir::math::AtanOp>(l, v);
  if (ft.isF32()) return emitAtanF32(b, l, v);
  mlir::Value wide = convertFloat(b, l, v, b.getF32Type());
  return convertFloat(b, l, emitAtanF32(b, l, wide), ft);
}

/// sin and cos of one binary32 argument to ~1 ulp over the whole float range:
/// KernelExprMath.h's composeSinCos<32> over F32Ops. GLSL.std.450 Sin/Cos only
/// promise 2^-11 absolute error on Vulkan (and none outside [-pi, pi]).
inline std::pair<mlir::Value, mlir::Value> emitSinCosF32(mlir::OpBuilder& b,
                                                         mlir::Location l,
                                                         mlir::Value x) {
  F32Ops m{b, l};
  return composeSinCos<32>(m, x);
}

/// Pure hardware-f32 exact sin/cos for binary32: for |x| <= 2048 (covers 100%
/// of Snake1D, STFT, and standard RoPE angles on both desktop GPUs with 1/64
/// FP64 throughput and narrow GPUs like Broadcom V3D with no FP64), runs 3-term
/// exact binary32 Cody-Waite mod pi/2 (13-bit C1/C2 exact for |k| <= 2048, plus
/// 24-bit C3 -> 50-bit pi/2) + degree-9/10 Horner in pure hardware FP32 FMA
/// tagged `nd4j.subnormal_free` (< 0.6 ULP, zero FP64 ops, zero SoftFloat32
/// guards). For |x| <= 2^-12 returns (x, 1.0f) bit-for-bit (preserving -0.0f
/// and every subnormal); outside |x| <= 2048 or for NaN/Inf delegates to
/// emitSinCosF32 (exact Payne-Hanek).
inline std::pair<mlir::Value, mlir::Value> emitSinCosF32Fast(mlir::OpBuilder& b,
                                                             mlir::Location l,
                                                             mlir::Value x) {
  const mlir::FloatType f32 = b.getF32Type();
  const mlir::IntegerType i32 = b.getI32Type();
  auto c32 = [&](float val) -> mlir::Value { return floatConst(b, l, f32, static_cast<double>(val)); };
  auto ci32 = [&](int32_t val) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(l, i32, b.getI32IntegerAttr(val));
  };
  auto hw = [&](mlir::Value v) -> mlir::Value {
    if (auto* def = v.getDefiningOp()) {
      def->setAttr("nd4j.subnormal_free", b.getUnitAttr());
    }
    return v;
  };

  // Bit-level |x| <= 2048.0f (0x45000000): false for NaN, +/-Inf, and |x| > 2048.
  const mlir::Value xBits = b.create<mlir::arith::BitcastOp>(l, i32, x);
  const mlir::Value mag = b.create<mlir::arith::AndIOp>(l, xBits, ci32(0x7FFFFFFF));
  const mlir::Value inFastRange = b.create<mlir::arith::CmpIOp>(
      l, mlir::arith::CmpIPredicate::ule, mag, ci32(0x45000000));

  auto branch = b.create<mlir::scf::IfOp>(l, mlir::TypeRange{f32, f32}, inFastRange, /*withElseRegion=*/true);
  {
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(branch.thenBlock());
    // 3-term binary32 Cody-Waite split of pi/2: C1 and C2 each have 13 significant
    // bits (11 trailing zeros), so k*C1 and k*C2 are exact in binary32 for all
    // |k| <= 2048 (|x| <= 3215). Combined with 24-bit C3 this yields 50 bits of pi/2.
    constexpr double kHalfPi = 1.57079632679489661923132169163975144;
    constexpr float kHalfPi1 = static_cast<float>(0x1.922p+0);
    constexpr float kHalfPi2 = static_cast<float>(-0x1.2afp-18);
    constexpr float kHalfPi3 =
        static_cast<float>((kHalfPi - static_cast<double>(kHalfPi1)) - static_cast<double>(kHalfPi2));

    const mlir::Value scaled = hw(b.create<mlir::arith::MulFOp>(l, x, c32(0x1.45f306p-1f)));  // 2/pi
    const mlir::Value k = hw(b.create<mlir::math::RoundEvenOp>(l, scaled));
    const mlir::Value negK = b.create<mlir::arith::NegFOp>(l, k);
    mlir::Value r = hw(b.create<mlir::math::FmaOp>(l, negK, c32(kHalfPi1), x));
    r = hw(b.create<mlir::math::FmaOp>(l, negK, c32(kHalfPi2), r));
    r = hw(b.create<mlir::math::FmaOp>(l, negK, c32(kHalfPi3), r));
    const mlir::Value r2 = hw(b.create<mlir::arith::MulFOp>(l, r, r));

    // sin(r) = r + r * r2 * (-1/3! + r2/5! - r4/7! + r6/9!), |err| < 0.03 ULP on [-pi/4, pi/4].
    mlir::Value ps = c32(static_cast<float>(1.0 / 362880.0));
    ps = hw(b.create<mlir::math::FmaOp>(l, ps, r2, c32(static_cast<float>(-1.0 / 5040.0))));
    ps = hw(b.create<mlir::math::FmaOp>(l, ps, r2, c32(static_cast<float>(1.0 / 120.0))));
    ps = hw(b.create<mlir::math::FmaOp>(l, ps, r2, c32(static_cast<float>(-1.0 / 6.0))));
    const mlir::Value r3 = hw(b.create<mlir::arith::MulFOp>(l, r2, r));
    const mlir::Value sinR = hw(b.create<mlir::math::FmaOp>(l, ps, r3, r));

    // cos(r) = 1 + r2 * (-1/2! + r2/4! - r4/6! + r6/8! - r8/10!), |err| < 0.01 ULP on [-pi/4, pi/4].
    mlir::Value pc = c32(static_cast<float>(-1.0 / 3628800.0));
    pc = hw(b.create<mlir::math::FmaOp>(l, pc, r2, c32(static_cast<float>(1.0 / 40320.0))));
    pc = hw(b.create<mlir::math::FmaOp>(l, pc, r2, c32(static_cast<float>(-1.0 / 720.0))));
    pc = hw(b.create<mlir::math::FmaOp>(l, pc, r2, c32(static_cast<float>(1.0 / 24.0))));
    pc = hw(b.create<mlir::math::FmaOp>(l, pc, r2, c32(-0.5f)));
    const mlir::Value cosR = hw(b.create<mlir::math::FmaOp>(l, pc, r2, c32(1.0f)));

    const mlir::Value q = b.create<mlir::arith::FPToSIOp>(l, i32, k);
    const mlir::Value zeroI = ci32(0);
    const mlir::Value swap = b.create<mlir::arith::CmpIOp>(
        l, mlir::arith::CmpIPredicate::ne, b.create<mlir::arith::AndIOp>(l, q, ci32(1)), zeroI);
    const mlir::Value negSin = b.create<mlir::arith::CmpIOp>(
        l, mlir::arith::CmpIPredicate::ne, b.create<mlir::arith::AndIOp>(l, q, ci32(2)), zeroI);
    const mlir::Value qPlus1 = b.create<mlir::arith::AddIOp>(l, q, ci32(1));
    const mlir::Value negCos = b.create<mlir::arith::CmpIOp>(
        l, mlir::arith::CmpIPredicate::ne, b.create<mlir::arith::AndIOp>(l, qPlus1, ci32(2)), zeroI);

    const mlir::Value sBase = b.create<mlir::arith::SelectOp>(l, swap, cosR, sinR);
    const mlir::Value cBase = b.create<mlir::arith::SelectOp>(l, swap, sinR, cosR);
    const mlir::Value s32 = b.create<mlir::arith::SelectOp>(l, negSin, b.create<mlir::arith::NegFOp>(l, sBase), sBase);
    const mlir::Value c32v = b.create<mlir::arith::SelectOp>(l, negCos, b.create<mlir::arith::NegFOp>(l, cBase), cBase);

    // Preserve signed zero (-0.0f) and every subnormal bit-for-bit: for |x| <= 2^-12
    // (0x39800000), |x^3/6| < |x| * 2^-26 and x^2/2 < 2^-25, so sin(x) == x and
    // cos(x) == 1.0f bit-for-bit in IEEE binary32.
    const mlir::Value isTiny = b.create<mlir::arith::CmpIOp>(
        l, mlir::arith::CmpIPredicate::ule, mag, ci32(0x39800000));
    const mlir::Value sinOut = b.create<mlir::arith::SelectOp>(l, isTiny, x, s32);
    const mlir::Value cosOut = b.create<mlir::arith::SelectOp>(l, isTiny, c32(1.0f), c32v);
    b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{sinOut, cosOut});
  }
  {
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(branch.elseBlock());
    const auto fallback = emitSinCosF32(b, l, x);
    b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{fallback.first, fallback.second});
  }
  return {branch.getResult(0), branch.getResult(1)};
}

/// Hardware-f64 exact sin/cos for binary32: for |x| <= 65536 (covers every
/// real RoPE position up to >65k context without Payne-Hanek), runs 2-term
/// Cody-Waite mod pi/2 + degree-15/14 Horner in hardware f64 (< 0.500001 ULP,
/// zero i64 ops, zero f32 subnormal guards); outside |x| <= 65536 or for
/// NaN/Inf, delegates cleanly to emitSinCosF32 inside an scf.if fallback.
inline std::pair<mlir::Value, mlir::Value> emitSinCosF32FastF64(mlir::OpBuilder& b,
                                                                mlir::Location l,
                                                                mlir::Value x) {
  const mlir::FloatType f32 = b.getF32Type();
  const mlir::FloatType f64 = b.getF64Type();
  const mlir::IntegerType i32 = b.getI32Type();
  auto c64 = [&](double val) -> mlir::Value { return floatConst(b, l, f64, val); };
  auto ci32 = [&](int32_t val) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(l, i32, b.getI32IntegerAttr(val));
  };

  // Bit-level |x| <= 65536.0f (0x47800000): false for NaN, +/-Inf, and |x| > 65536.
  const mlir::Value xBits = b.create<mlir::arith::BitcastOp>(l, i32, x);
  const mlir::Value mag = b.create<mlir::arith::AndIOp>(l, xBits, ci32(0x7FFFFFFF));
  const mlir::Value inFastRange = b.create<mlir::arith::CmpIOp>(
      l, mlir::arith::CmpIPredicate::ule, mag, ci32(0x47800000));

  auto branch = b.create<mlir::scf::IfOp>(l, mlir::TypeRange{f32, f32}, inFastRange, /*withElseRegion=*/true);
  {
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(branch.thenBlock());
    const mlir::Value xd = b.create<mlir::arith::ExtFOp>(l, f64, x);
    const mlir::Value k = b.create<mlir::math::RoundEvenOp>(
        l, b.create<mlir::arith::MulFOp>(l, xd, c64(0x1.45f306dc9c883p-1)));  // 2/pi
    const mlir::Value negK = b.create<mlir::arith::NegFOp>(l, k);
    mlir::Value r = b.create<mlir::math::FmaOp>(l, negK, c64(0x1.921fb54442d18p+0), xd);
    r = b.create<mlir::math::FmaOp>(l, negK, c64(0x1.1a62633145c07p-54), r);
    const mlir::Value r2 = b.create<mlir::arith::MulFOp>(l, r, r);

    // sin(r) = r * (1 - r^2/3! + r^4/5! - ... - r^14/15!), err < 5e-17.
    static constexpr double kSinC[7] = {
        -1.0 / 1307674368000.0,  // -1/15!
        1.0 / 6227020800.0,      // +1/13!
        -1.0 / 39916800.0,       // -1/11!
        1.0 / 362880.0,          // +1/9!
        -1.0 / 5040.0,           // -1/7!
        1.0 / 120.0,             // +1/5!
        -1.0 / 6.0,              // -1/3!
    };
    mlir::Value ps = c64(kSinC[0]);
    for (int i = 1; i < 7; ++i) ps = b.create<mlir::math::FmaOp>(l, ps, r2, c64(kSinC[i]));
    const mlir::Value sinR = b.create<mlir::math::FmaOp>(l, b.create<mlir::arith::MulFOp>(l, ps, r2), r, r);

    // cos(r) = 1 - r^2/2! + r^4/4! - ... - r^14/14!, err < 1e-15.
    static constexpr double kCosC[7] = {
        -1.0 / 87178291200.0,    // -1/14!
        1.0 / 479001600.0,       // +1/12!
        -1.0 / 3628800.0,        // -1/10!
        1.0 / 40320.0,           // +1/8!
        -1.0 / 720.0,            // -1/6!
        1.0 / 24.0,              // +1/4!
        -0.5,                    // -1/2!
    };
    mlir::Value pc = c64(kCosC[0]);
    for (int i = 1; i < 7; ++i) pc = b.create<mlir::math::FmaOp>(l, pc, r2, c64(kCosC[i]));
    const mlir::Value cosR = b.create<mlir::math::FmaOp>(l, pc, r2, c64(1.0));

    const mlir::Value q = b.create<mlir::arith::FPToSIOp>(l, i32, k);
    const mlir::Value zeroI = ci32(0);
    const mlir::Value swap = b.create<mlir::arith::CmpIOp>(
        l, mlir::arith::CmpIPredicate::ne, b.create<mlir::arith::AndIOp>(l, q, ci32(1)), zeroI);
    const mlir::Value negSin = b.create<mlir::arith::CmpIOp>(
        l, mlir::arith::CmpIPredicate::ne, b.create<mlir::arith::AndIOp>(l, q, ci32(2)), zeroI);
    const mlir::Value qPlus1 = b.create<mlir::arith::AddIOp>(l, q, ci32(1));
    const mlir::Value negCos = b.create<mlir::arith::CmpIOp>(
        l, mlir::arith::CmpIPredicate::ne, b.create<mlir::arith::AndIOp>(l, qPlus1, ci32(2)), zeroI);

    const mlir::Value sBase = b.create<mlir::arith::SelectOp>(l, swap, cosR, sinR);
    const mlir::Value cBase = b.create<mlir::arith::SelectOp>(l, swap, sinR, cosR);
    const mlir::Value s64 = b.create<mlir::arith::SelectOp>(l, negSin, b.create<mlir::arith::NegFOp>(l, sBase), sBase);
    const mlir::Value c64v = b.create<mlir::arith::SelectOp>(l, negCos, b.create<mlir::arith::NegFOp>(l, cBase), cBase);
    const mlir::Value s32 = b.create<mlir::arith::TruncFOp>(l, f32, s64);
    const mlir::Value c32 = b.create<mlir::arith::TruncFOp>(l, f32, c64v);
    // Preserve signed zero (-0.0f) and every subnormal exactly: for |x| <= 2^-12
    // (0x39800000), |x^3/6| < |x| * 2^-26 and x^2/2 < 2^-25, so sin(x) == x and
    // cos(x) == 1.0f bit-for-bit in IEEE binary32.
    const mlir::Value isTiny = b.create<mlir::arith::CmpIOp>(
        l, mlir::arith::CmpIPredicate::ule, mag, ci32(0x39800000));
    const mlir::Value sinOut = b.create<mlir::arith::SelectOp>(l, isTiny, x, s32);
    const mlir::Value cosOut = b.create<mlir::arith::SelectOp>(
        l, isTiny, floatConst(b, l, f32, 1.0), c32);
    b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{sinOut, cosOut});
  }
  {
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(branch.elseBlock());
    const auto fallback = emitSinCosF32(b, l, x);
    b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{fallback.first, fallback.second});
  }
  return {branch.getResult(0), branch.getResult(1)};
}

/// sin/cos at libm accuracy on every float width: f64 through math.sin/cos
/// (VulkanF64MathExpansionPass's composeSinCos<64>), f32 through
/// emitSinCosF32FastF64 when hardware fp64+int64 are available else
/// emitSinCosF32, f16/bf16 evaluated in f32 and rounded once (CPU/CUDA's
/// half paths call sinf/cosf on the widened value too).
inline std::pair<mlir::Value, mlir::Value> emitSinCos(mlir::OpBuilder& b,
                                                      mlir::Location l,
                                                      mlir::Value v,
                                                      bool fastF64 = false) {
  auto ft = llvm::cast<mlir::FloatType>(v.getType());
  if (ft.isF64()) {
    return {mlir::Value(b.create<mlir::math::SinOp>(l, v)),
            mlir::Value(b.create<mlir::math::CosOp>(l, v))};
  }
  if (ft.isF32()) return emitSinCosF32Fast(b, l, v);
  const mlir::Value wideIn = convertFloat(b, l, v, b.getF32Type());
  std::pair<mlir::Value, mlir::Value> wide = emitSinCosF32Fast(b, l, wideIn);
  (void)fastF64;
  return {convertFloat(b, l, wide.first, ft),
          convertFloat(b, l, wide.second, ft)};
}
/// Outlines a rare IEEE-754 fallback body into a private `func.func` on the enclosing
/// `mlir::ModuleOp` with the `__sd_subnormal_` prefix so `KernelCalleeToSpirvPass` marks
/// it `spirv::FunctionControl::DontInline`, preventing GPU compilers from duplicating
/// 150-350 instruction cold paths into hot kernel register allocation.
template <typename BodyBuilder>
inline mlir::Value callOutlinedSpirvColdHelper(mlir::OpBuilder& b,
                                               mlir::Location loc,
                                               llvm::StringRef symbolName,
                                               mlir::ValueRange operands,
                                               mlir::Type resultType,
                                               BodyBuilder&& buildBody) {
  mlir::Operation* parentOp = b.getInsertionBlock() ? b.getInsertionBlock()->getParentOp() : nullptr;
  mlir::ModuleOp mod = parentOp ? parentOp->getParentOfType<mlir::ModuleOp>() : mlir::ModuleOp();
  if (!mod) {
    return buildBody(b, operands);
  }
  mlir::func::FuncOp fn = mod.lookupSymbol<mlir::func::FuncOp>(symbolName);
  if (!fn) {
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToEnd(mod.getBody());
    llvm::SmallVector<mlir::Type, 4> argTypes;
    argTypes.reserve(operands.size());
    for (mlir::Value v : operands) argTypes.push_back(v.getType());
    const auto fnType = b.getFunctionType(argTypes, mlir::TypeRange{resultType});
    fn = b.create<mlir::func::FuncOp>(mod.getLoc(), symbolName, fnType);
    fn.setPrivate();
    mlir::Block* entry = fn.addEntryBlock();
    b.setInsertionPointToStart(entry);
    const mlir::Value res = buildBody(b, entry->getArguments());
    b.create<mlir::func::ReturnOp>(mod.getLoc(), res);
  }
  return b.create<mlir::func::CallOp>(loc, fn, operands).getResult(0);
}

inline mlir::Value emitSinOrCosF32Fast(mlir::OpBuilder& b,
                                       mlir::Location l,
                                       mlir::Value x,
                                       bool wantCos) {
  const mlir::FloatType f32 = b.getF32Type();
  const mlir::IntegerType i32 = b.getI32Type();
  auto c32 = [&](float val) -> mlir::Value { return floatConst(b, l, f32, static_cast<double>(val)); };
  auto ci32 = [&](int32_t val) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(l, i32, b.getI32IntegerAttr(val));
  };
  auto hw = [&](mlir::Value v) -> mlir::Value {
    if (auto* def = v.getDefiningOp()) {
      def->setAttr("nd4j.subnormal_free", b.getUnitAttr());
    }
    return v;
  };

  const mlir::Value xBits = b.create<mlir::arith::BitcastOp>(l, i32, x);
  const mlir::Value mag = b.create<mlir::arith::AndIOp>(l, xBits, ci32(0x7FFFFFFF));
  const mlir::Value inFastRange = b.create<mlir::arith::CmpIOp>(
      l, mlir::arith::CmpIPredicate::ule, mag, ci32(0x45000000));

  auto branch = b.create<mlir::scf::IfOp>(l, mlir::TypeRange{f32}, inFastRange, /*withElseRegion=*/true);
  {
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(branch.thenBlock());
    constexpr double kHalfPi = 1.57079632679489661923132169163975144;
    constexpr float kHalfPi1 = static_cast<float>(0x1.922p+0);
    constexpr float kHalfPi2 = static_cast<float>(-0x1.2afp-18);
    constexpr float kHalfPi3 =
        static_cast<float>((kHalfPi - static_cast<double>(kHalfPi1)) - static_cast<double>(kHalfPi2));

    const mlir::Value scaled = hw(b.create<mlir::arith::MulFOp>(l, x, c32(0x1.45f306p-1f)));
    const mlir::Value k = hw(b.create<mlir::math::RoundEvenOp>(l, scaled));
    const mlir::Value negK = b.create<mlir::arith::NegFOp>(l, k);
    mlir::Value r = hw(b.create<mlir::math::FmaOp>(l, negK, c32(kHalfPi1), x));
    r = hw(b.create<mlir::math::FmaOp>(l, negK, c32(kHalfPi2), r));
    r = hw(b.create<mlir::math::FmaOp>(l, negK, c32(kHalfPi3), r));
    const mlir::Value r2 = hw(b.create<mlir::arith::MulFOp>(l, r, r));

    mlir::Value ps = c32(static_cast<float>(1.0 / 362880.0));
    ps = hw(b.create<mlir::math::FmaOp>(l, ps, r2, c32(static_cast<float>(-1.0 / 5040.0))));
    ps = hw(b.create<mlir::math::FmaOp>(l, ps, r2, c32(static_cast<float>(1.0 / 120.0))));
    ps = hw(b.create<mlir::math::FmaOp>(l, ps, r2, c32(static_cast<float>(-1.0 / 6.0))));
    const mlir::Value r3 = hw(b.create<mlir::arith::MulFOp>(l, r2, r));
    const mlir::Value sinR = hw(b.create<mlir::math::FmaOp>(l, ps, r3, r));

    mlir::Value pc = c32(static_cast<float>(-1.0 / 3628800.0));
    pc = hw(b.create<mlir::math::FmaOp>(l, pc, r2, c32(static_cast<float>(1.0 / 40320.0))));
    pc = hw(b.create<mlir::math::FmaOp>(l, pc, r2, c32(static_cast<float>(-1.0 / 720.0))));
    pc = hw(b.create<mlir::math::FmaOp>(l, pc, r2, c32(static_cast<float>(1.0 / 24.0))));
    pc = hw(b.create<mlir::math::FmaOp>(l, pc, r2, c32(-0.5f)));
    const mlir::Value cosR = hw(b.create<mlir::math::FmaOp>(l, pc, r2, c32(1.0f)));

    const mlir::Value q = b.create<mlir::arith::FPToSIOp>(l, i32, k);
    const mlir::Value zeroI = ci32(0);
    const mlir::Value swap = b.create<mlir::arith::CmpIOp>(
        l, mlir::arith::CmpIPredicate::ne, b.create<mlir::arith::AndIOp>(l, q, ci32(1)), zeroI);
    const mlir::Value qSign = wantCos ? mlir::Value(b.create<mlir::arith::AddIOp>(l, q, ci32(1))) : q;
    const mlir::Value negOut = b.create<mlir::arith::CmpIOp>(
        l, mlir::arith::CmpIPredicate::ne, b.create<mlir::arith::AndIOp>(l, qSign, ci32(2)), zeroI);

    const mlir::Value base = b.create<mlir::arith::SelectOp>(l, swap, wantCos ? sinR : cosR, wantCos ? cosR : sinR);
    const mlir::Value signedVal = b.create<mlir::arith::SelectOp>(
        l, negOut, b.create<mlir::arith::NegFOp>(l, base), base);
    const mlir::Value isTiny = b.create<mlir::arith::CmpIOp>(
        l, mlir::arith::CmpIPredicate::ule, mag, ci32(0x39800000));
    const mlir::Value outVal = b.create<mlir::arith::SelectOp>(l, isTiny, wantCos ? c32(1.0f) : x, signedVal);
    b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{outVal});
  }
  {
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(branch.elseBlock());
    const llvm::StringRef helperName = wantCos ? "__sd_subnormal_cold_cos_f32" : "__sd_subnormal_cold_sin_f32";
    const mlir::Value coldVal = callOutlinedSpirvColdHelper(
        b, l, helperName, mlir::ValueRange{x}, f32,
        [&](mlir::OpBuilder& fb, mlir::ValueRange args) -> mlir::Value {
          const auto fallback = emitSinCosF32(fb, l, args[0]);
          return wantCos ? fallback.second : fallback.first;
        });
    b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{coldVal});
  }
  return branch.getResult(0);
}

inline mlir::Value emitSin(mlir::OpBuilder& b, mlir::Location l,
                           mlir::Value v, bool fastF64 = false) {
  auto ft = llvm::cast<mlir::FloatType>(v.getType());
  if (ft.isF64()) {
    return b.create<mlir::math::SinOp>(l, v);
  }
  (void)fastF64;
  if (ft.isF32()) return emitSinOrCosF32Fast(b, l, v, /*wantCos=*/false);
  const mlir::Value wideIn = convertFloat(b, l, v, b.getF32Type());
  return convertFloat(b, l, emitSinOrCosF32Fast(b, l, wideIn, /*wantCos=*/false), ft);
}
inline mlir::Value emitCos(mlir::OpBuilder& b, mlir::Location l,
                           mlir::Value v, bool fastF64 = false) {
  auto ft = llvm::cast<mlir::FloatType>(v.getType());
  if (ft.isF64()) {
    return b.create<mlir::math::CosOp>(l, v);
  }
  (void)fastF64;
  if (ft.isF32()) return emitSinOrCosF32Fast(b, l, v, /*wantCos=*/true);
  const mlir::Value wideIn = convertFloat(b, l, v, b.getF32Type());
  return convertFloat(b, l, emitSinOrCosF32Fast(b, l, wideIn, /*wantCos=*/true), ft);
}

/// Pure hardware-f32 (`nd4j.subnormal_free`, NoContraction) counterpart to F32Ops
/// for transcendental compositions whose intermediates are mathematically proven
/// subnormal-free (0 or >= 2^-112 >> 2^-126). Uses 1-FMA residual-refined HW-FP32
/// division (< 0.501 ULP even when Vulkan OpFDiv allows 2.5 ULP) so outputs match
/// ADR-0196 native compositions bit-for-bit with zero SoftFloat32 and zero FP64 ops.
struct HwF32Ops {
  mlir::OpBuilder& b;
  mlir::Location l;
  mlir::Location exact;
  mlir::FloatType f32() const { return b.getF32Type(); }
  mlir::Type i32() const { return b.getI32Type(); }
  mlir::Value tag(mlir::Value v) const {
    if (auto* def = v.getDefiningOp()) {
      def->setAttr("nd4j.subnormal_free", b.getUnitAttr());
    }
    return v;
  }
  mlir::Value c(double value) const {
    return floatConst(b, l, llvm::cast<mlir::FloatType>(f32()), value);
  }
  mlir::Value ci(int32_t value) const {
    return b.create<mlir::arith::ConstantOp>(l, i32(), b.getI32IntegerAttr(value));
  }
  mlir::Value add(mlir::Value x, mlir::Value y) const {
    return tag(b.create<mlir::arith::AddFOp>(exact, x, y));
  }
  mlir::Value sub(mlir::Value x, mlir::Value y) const {
    return tag(b.create<mlir::arith::SubFOp>(exact, x, y));
  }
  mlir::Value mul(mlir::Value x, mlir::Value y) const {
    return tag(b.create<mlir::arith::MulFOp>(exact, x, y));
  }
  mlir::Value div(mlir::Value x, mlir::Value y) const {
    const mlir::Value q = tag(b.create<mlir::arith::DivFOp>(exact, x, y));
    const mlir::Value negQ = b.create<mlir::arith::NegFOp>(exact, q);
    const mlir::Value rem = tag(b.create<mlir::math::FmaOp>(exact, negQ, y, x));
    const mlir::Value corr = tag(b.create<mlir::arith::DivFOp>(exact, rem, y));
    return add(q, corr);
  }
  mlir::Value neg(mlir::Value x) const { return b.create<mlir::arith::NegFOp>(l, x); }
  mlir::Value abs(mlir::Value x) const { return b.create<mlir::math::AbsFOp>(l, x); }
  mlir::Value sel(mlir::Value condition, mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::SelectOp>(l, condition, x, y);
  }
  mlir::Value select(mlir::Value p, mlir::Value x, mlir::Value y) const { return sel(p, x, y); }
  mlir::Value lt(mlir::Value x, mlir::Value y) const {
    return tag(b.create<mlir::arith::CmpFOp>(l, mlir::arith::CmpFPredicate::OLT, x, y));
  }
  mlir::Value eq(mlir::Value x, mlir::Value y) const {
    return tag(b.create<mlir::arith::CmpFOp>(l, mlir::arith::CmpFPredicate::OEQ, x, y));
  }
  mlir::Value bits(mlir::Value x) const { return b.create<mlir::arith::BitcastOp>(l, i32(), x); }
  mlir::Value fromBits(mlir::Value x) const { return b.create<mlir::arith::BitcastOp>(l, f32(), x); }
  mlir::Value andi(mlir::Value x, int32_t mask) const {
    return b.create<mlir::arith::AndIOp>(l, x, ci(mask));
  }
  mlir::Value cmpi(mlir::arith::CmpIPredicate predicate, mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::CmpIOp>(l, predicate, x, y);
  }
  mlir::Value isNan(mlir::Value x) const {
    return cmpi(mlir::arith::CmpIPredicate::sgt, andi(bits(x), 0x7fffffff), ci(0x7f800000));
  }
  mlir::Value fma(mlir::Value x, mlir::Value y, mlir::Value z) const { return add(mul(x, y), z); }
  mlir::Value cu(uint64_t x) const { return ci(static_cast<int32_t>(x)); }
  mlir::Value iadd(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::AddIOp>(l, x, y); }
  mlir::Value isub(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::SubIOp>(l, x, y); }
  mlir::Value imul(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::MulIOp>(l, x, y); }
  mlir::Value iand(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::AndIOp>(l, x, y); }
  mlir::Value ior(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::OrIOp>(l, x, y); }
  mlir::Value ixor(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::XOrIOp>(l, x, y); }
  mlir::Value ishl(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::ShLIOp>(l, x, y); }
  mlir::Value ishr(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::ShRSIOp>(l, x, y); }
  mlir::Value ishru(mlir::Value x, mlir::Value y) const { return b.create<mlir::arith::ShRUIOp>(l, x, y); }
  mlir::Value ieq(mlir::Value x, mlir::Value y) const { return cmpi(mlir::arith::CmpIPredicate::eq, x, y); }
  mlir::Value iult(mlir::Value x, mlir::Value y) const { return cmpi(mlir::arith::CmpIPredicate::ult, x, y); }
  mlir::Value islt(mlir::Value x, mlir::Value y) const { return cmpi(mlir::arith::CmpIPredicate::slt, x, y); }
  mlir::Value toUnsignedFloat(mlir::Value x) const { return b.create<mlir::arith::UIToFPOp>(l, f32(), x); }
  mlir::Value toFloat(mlir::Value x) const { return b.create<mlir::arith::SIToFPOp>(l, f32(), x); }
  mlir::Value toInt(mlir::Value x) const { return b.create<mlir::arith::FPToSIOp>(l, i32(), x); }
  mlir::Value roundEven(mlir::Value x) const { return b.create<mlir::math::RoundEvenOp>(l, x); }
  mlir::Value both(mlir::Value p, mlir::Value q) const { return b.create<mlir::arith::AndIOp>(l, p, q); }
  mlir::Value either(mlir::Value p, mlir::Value q) const { return b.create<mlir::arith::OrIOp>(l, p, q); }
};

/// log for f32 to < 1 ulp: KernelExprMath.h's composeLogarithm<32> over
/// HwF32Ops (FreeBSD/musl e_logf.c, classified on the bits). Unconditionally
/// subnormal-free across all 2^32 binary32 inputs (subnormal inputs are reduced
/// via integer uitofp to [1, 2^23); f is 0 or >= 2^-24, so all kernel intermediates
/// are 0 or >= 2^-107 >> 2^-126). Zero SoftFloat32 ops, zero FP64 ops.
inline mlir::Value emitLogF32(mlir::OpBuilder& b, mlir::Location l,
                              mlir::Value x) {
  HwF32Ops m{b, l, spirvSeparatelyRoundedLoc(l)};
  return composeLogarithm<32>(m, x);
}

/// log at libm accuracy on every float width (no SD_EPSILON substitution):
/// f64 through math.log (the f64 expansion pass's composeLogarithm<64>), f32
/// through emitLogF32, f16/bf16 evaluated in f32 and rounded once.
inline mlir::Value emitLogAccurate(mlir::OpBuilder& b, mlir::Location l,
                                   mlir::Value v) {
  auto ft = llvm::cast<mlir::FloatType>(v.getType());
  if (ft.isF64()) return b.create<mlir::math::LogOp>(l, v);
  if (ft.isF32()) return emitLogF32(b, l, v);
  return convertFloat(
      b, l, emitLogF32(b, l, convertFloat(b, l, v, b.getF32Type())), ft);
}

/// log10 / log2 for f32, native's bits (ADR-0196): math/LogarithmCompositions.h's
/// composeLogarithmInBase<32> over F32Ops (a double-float ln times 1 / ln b,
/// rounded once; add / mul and bit operations only, every float op decorated
/// NoContraction). GLSL.std.450 Log2 only promises 3 ulp.
inline mlir::Value emitLogBaseF32(mlir::OpBuilder& b, mlir::Location l,
                                  mlir::Value x, LogarithmBase base) {
  F32Ops m{b, l};
  return composeLogarithmInBase<32>(m, x, base);
}

/// ADR-0196 binary32 exp in pure HW-FP32 (nd4j.subnormal_free, 0 SoftFloat32, 0 FP64):
/// Outside the subnormal-output sliver x in (-103.97208f, -86.5f), masking |x| < 2^-25
/// (where exp(x) == 1.0f bit-for-bit) to 0.0f guarantees every intermediate and output
/// of composeExpF32 is 0 or >= 2^-107 (output >= 2^-125). The tiny subnormal-output
/// sliver delegates to an outlined cold SoftFloat32 helper.
inline mlir::Value emitExpF32Project(mlir::OpBuilder& b, mlir::Location l, mlir::Value x) {
  const mlir::FloatType f32 = b.getF32Type();
  const mlir::IntegerType i32 = b.getI32Type();
  auto ci32 = [&](uint32_t v) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(l, i32, b.getI32IntegerAttr(static_cast<int32_t>(v)));
  };
  const mlir::Value xb = b.create<mlir::arith::BitcastOp>(l, i32, x);
  const mlir::Value absBits = b.create<mlir::arith::AndIOp>(l, xb, ci32(0x7fffffffu));
  const mlir::Value signBits = b.create<mlir::arith::AndIOp>(l, xb, ci32(0x80000000u));
  const mlir::Value isNeg = b.create<mlir::arith::CmpIOp>(l, mlir::arith::CmpIPredicate::eq, signBits, ci32(0x80000000u));
  const mlir::Value gtLo = b.create<mlir::arith::CmpIOp>(l, mlir::arith::CmpIPredicate::ugt, absBits, ci32(0x42ad0000u));  // |x| > 86.5f
  const mlir::Value leHi = b.create<mlir::arith::CmpIOp>(l, mlir::arith::CmpIPredicate::ule, absBits, ci32(0x42cff1b4u));  // |x| <= 103.972f
  const mlir::Value isSubnormalOut = b.create<mlir::arith::AndIOp>(
      l, isNeg, b.create<mlir::arith::AndIOp>(l, gtLo, leHi));
  const mlir::Value trueI1 = b.create<mlir::arith::ConstantIntOp>(l, 1, 1);
  const mlir::Value isFast = b.create<mlir::arith::XOrIOp>(l, isSubnormalOut, trueI1);

  auto branch = b.create<mlir::scf::IfOp>(l, mlir::TypeRange{f32}, isFast, /*withElseRegion=*/true);
  {
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(branch.thenBlock());
    const mlir::Value isTiny = b.create<mlir::arith::CmpIOp>(
        l, mlir::arith::CmpIPredicate::ult, absBits, ci32(0x33000000u));  // |x| < 2^-25
    const mlir::Value xSafe = b.create<mlir::arith::SelectOp>(l, isTiny, floatConst(b, l, f32, 0.0), x);
    HwF32Ops m{b, l, spirvSeparatelyRoundedLoc(l)};
    const mlir::Value res = sd::math::kernel::composeExpF32(m, xSafe);
    b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{res});
  }
  {
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(branch.elseBlock());
    const mlir::Value coldVal = callOutlinedSpirvColdHelper(
        b, l, "__sd_subnormal_cold_exp_f32", mlir::ValueRange{x}, f32,
        [&](mlir::OpBuilder& fb, mlir::ValueRange args) -> mlir::Value {
          F32Ops fm{fb, l};
          return sd::math::kernel::composeExpF32(fm, args[0]);
        });
    b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{coldVal});
  }
  return branch.getResult(0);
}

/// ADR-0196 binary32 tanh in pure HW-FP32 (nd4j.subnormal_free, 0 SoftFloat32, 0 FP64):
/// Unconditionally subnormal-free across all 2^32 binary32 inputs — masking |x| < 2^-12
/// (where tanh(x) == x bit-for-bit, preserving -0.0f and every subnormal) to 0.0f ensures
/// every small-branch intermediate is 0 or >= 2^-40 and mid-branch eArg lies in [-18.022, -1.25].
inline mlir::Value emitTanhF32Project(mlir::OpBuilder& b, mlir::Location l, mlir::Value x) {
  const mlir::FloatType f32 = b.getF32Type();
  const mlir::IntegerType i32 = b.getI32Type();
  auto ci32 = [&](uint32_t v) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(l, i32, b.getI32IntegerAttr(static_cast<int32_t>(v)));
  };
  const mlir::Value xb = b.create<mlir::arith::BitcastOp>(l, i32, x);
  const mlir::Value absBits = b.create<mlir::arith::AndIOp>(l, xb, ci32(0x7fffffffu));
  const mlir::Value isTiny = b.create<mlir::arith::CmpIOp>(
      l, mlir::arith::CmpIPredicate::ult, absBits, ci32(0x39800000u));  // |x| < 2^-12
  const mlir::Value xSafe = b.create<mlir::arith::SelectOp>(l, isTiny, floatConst(b, l, f32, 0.0), x);
  HwF32Ops m{b, l, spirvSeparatelyRoundedLoc(l)};
  const mlir::Value res = sd::math::kernel::composeTanhF32(m, xSafe);
  return b.create<mlir::arith::SelectOp>(l, isTiny, x, res);
}

/// TANH, native's bits on every float width (ADR-0196): f64 through math.tanh
/// (expanded by VulkanF64Math.cpp), f32 through composeTanhF32, f16/bf16 widened to f32.
inline mlir::Value emitTanhAccurate(mlir::OpBuilder& b, mlir::Location l, mlir::Value v) {
  auto ft = llvm::cast<mlir::FloatType>(v.getType());
  if (ft.isF64()) return b.create<mlir::math::TanhOp>(l, v);
  if (ft.isF32()) return emitTanhF32Project(b, l, v);
  const mlir::FloatType f32 = b.getF32Type();
  return convertFloat(b, l, emitTanhF32Project(b, l, convertFloat(b, l, v, f32)), ft);
}

/// LOG10 / LOG2, native's bits on every float width (ADR-0196): f64 through
/// math.log10 / math.log2 (the f64 expansion pass's composeLogarithmInBase<64>),
/// f32 through emitLogBaseF32, f16/bf16 evaluated in f32 and rounded once as
/// native's float16 / bfloat16 overloads compute them.
inline mlir::Value emitLogBaseAccurate(mlir::OpBuilder& b, mlir::Location l,
                                       mlir::Value v, LogarithmBase base) {
  auto ft = llvm::cast<mlir::FloatType>(v.getType());
  if (ft.isF64()) {
    if (base == LogarithmBase::TEN) return b.create<mlir::math::Log10Op>(l, v);
    return b.create<mlir::math::Log2Op>(l, v);
  }
  if (ft.isF32()) return emitLogBaseF32(b, l, v, base);
  return convertFloat(
      b, l, emitLogBaseF32(b, l, convertFloat(b, l, v, b.getF32Type()), base), ft);
}

// Select storage bits, not floating values. Without float-controls execution
// modes a driver can flush a subnormal float select or canonicalize -0. These
// identity branches must survive unchanged all the way to the final store.
// Shared as kernelspec::composeSelectIeeeBits (KernelExprIeeeMlir.h, beside
// composeFmodExact) so Triton/CPU-MLIR get the identical NaN/-0-preserving
// select instead of re-deriving it; this is now a thin forwarder.
inline mlir::Value selectIeeeBits(mlir::OpBuilder& b, mlir::Location l,
                                   mlir::Value condition, mlir::Value x,
                                   mlir::Value y) {
  return composeSelectIeeeBits(b, l, condition, x, y);
}

/// Float and integer vocabulary over one IEEE binary width -- binary32 with
/// i32 bits, or binary64 with i64 bits (a Float64 Vulkan device has Int64;
/// VulkanF64Math.cpp's f64 math expansion uses it too) -- for the exact
/// fmod and the expression lane's bit-pattern ops below, written once for
/// both widths. Every shift amount stays below the integer width.
struct IeeeOps {
  mlir::OpBuilder& b;
  mlir::Location l;
  bool f64;
  mlir::FloatType ft() const {
    if (f64) return llvm::cast<mlir::FloatType>(b.getF64Type());
    return llvm::cast<mlir::FloatType>(b.getF32Type());
  }
  mlir::Type it() const { return f64 ? b.getI64Type() : b.getI32Type(); }
  mlir::Value c(double value) const { return floatConst(b, l, ft(), value); }
  mlir::Value ci(int64_t value) const {
    return b.create<mlir::arith::ConstantOp>(l, it(),
                                             b.getIntegerAttr(it(), value));
  }
  mlir::Value add(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::AddFOp>(l, x, y);
  }
  mlir::Value sub(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::SubFOp>(l, x, y);
  }
  mlir::Value mul(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::MulFOp>(l, x, y);
  }
  mlir::Value div(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::DivFOp>(l, x, y);
  }
  mlir::Value sel(mlir::Value condition, mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::SelectOp>(l, condition, x, y);
  }
  mlir::Value lt(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::CmpFOp>(l, mlir::arith::CmpFPredicate::OLT,
                                         x, y);
  }
  mlir::Value eq(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::CmpFOp>(l, mlir::arith::CmpFPredicate::OEQ,
                                         x, y);
  }
  mlir::Value bits(mlir::Value x) const {
    return b.create<mlir::arith::BitcastOp>(l, it(), x);
  }
  mlir::Value fromBits(mlir::Value x) const {
    return b.create<mlir::arith::BitcastOp>(l, ft(), x);
  }
  mlir::Value andi(mlir::Value x, int64_t mask) const {
    return b.create<mlir::arith::AndIOp>(l, x, ci(mask));
  }
  mlir::Value ori(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::OrIOp>(l, x, y);
  }
  mlir::Value addi(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::AddIOp>(l, x, y);
  }
  mlir::Value subi(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::SubIOp>(l, x, y);
  }
  mlir::Value shl(mlir::Value x, int64_t amount) const {
    return b.create<mlir::arith::ShLIOp>(l, x, ci(amount));
  }
  mlir::Value shru(mlir::Value x, int64_t amount) const {
    return b.create<mlir::arith::ShRUIOp>(l, x, ci(amount));
  }
  mlir::Value cmpi(mlir::arith::CmpIPredicate predicate, mlir::Value x,
                   mlir::Value y) const {
    return b.create<mlir::arith::CmpIOp>(l, predicate, x, y);
  }
  mlir::Value both(mlir::Value p, mlir::Value q) const {
    return b.create<mlir::arith::AndIOp>(l, p, q);
  }
  mlir::Value either(mlir::Value p, mlir::Value q) const {
    return b.create<mlir::arith::OrIOp>(l, p, q);
  }
  mlir::Value toFloat(mlir::Value i) const {
    return b.create<mlir::arith::SIToFPOp>(l, ft(), i);
  }
  // NaN decided on the bit pattern (a driver without
  // SignedZeroInfNanPreserve may fold an unordered float compare away).
  mlir::Value isNan(mlir::Value x) const {
    if (f64) {
      return cmpi(mlir::arith::CmpIPredicate::sgt,
                  andi(bits(x), std::numeric_limits<int64_t>::max()),
                  ci(0x7ff0000000000000LL));
    }
    return cmpi(mlir::arith::CmpIPredicate::sgt, andi(bits(x), 0x7fffffff),
                ci(0x7f800000));
  }
};

// ---------------------------------------------------------------------------
// Exact FMOD. arith.RemFOp (x - y*trunc(x/y)) loses precision
// once the quotient exceeds the mantissa's integer-exact range (e.g.
// fmodf(1e30f, 3.0f)), because trunc(x/y) is itself a rounded float
// division. Native sd_fmod (platformmath.h p_fmod) is bit-exact: it casts
// both operands to the op's output storage type, then calls fmodf/fmod --
// HALF/BFLOAT16 already compute in float32 here (this lane's usual
// promote-to-compute-type rule), same as native, and the STORAGE_ROUND node
// every result already passes through narrows back the same way native's
// cast-to-T does, so there is nothing extra to do for those two formats.
//
// Algorithm: decompose x = sigX * 2^expX, y = sigY * 2^expY, where sigX/
// sigY are the IEEE integer significands (mantissa field, with the implicit
// leading bit restored for normals; subnormals keep the raw field and the
// format's minimum exponent) read directly off the bit pattern
// (IeeeOps::bits(), an exact bitcast -- not log2()/pow(), which would risk
// rounding error exactly at a power-of-two boundary, a case this op's own
// test covers via subnormals). |x| mod |y| is then
//     ((sigX * (2^(expX - expY) mod sigY)) mod sigY) * 2^expY
// which is valid because expX >= expY whenever |x| >= |y| (provable from
// the operands' own bit-pattern ordering: IEEE-754 guarantees non-negative
// floats compare the same way their bit patterns do, so a normal can never
// be smaller than a subnormal and two same-class operands order the same
// way their (sig, exp) pairs do). (sigX * 2^d) mod sigY is reduced the way
// libm's fmod does it: r = sigX mod sigY, then while d > 0 shift r left by
// s = min(d, K) bits and take one exact unsigned 64-bit remainder. r < sigY
// keeps every shifted value inside 64 bits: K = 40 for binary32 (sigY <=
// 24 bits), K = 11 for binary64 (sigY <= 53 bits). The trip count follows
// the operands' exponent gap, as native's does -- at most 7 iterations for
// binary32 and 191 for binary64, and one or two for operands of similar
// magnitude. Special cases (NaN, infinities, zero, |x| < |y|) are selects
// over the core result.

// The one exact FMOD: the expression table's FMOD statement (doc block
// above). `x`/`y` are the lane's own compute-width float values.
inline mlir::Value emitFmodExact(mlir::OpBuilder& b, mlir::Location l, mlir::Value x,
                          mlir::Value y) {
  return composeFmodExact(b, l, x, y);
}

/// Round an f32 or f64 value to the precision and range of a narrower storage
/// format and keep it in the wide type: what a native operator evaluated in T
/// leaves behind (float16 arithmetic computes in float and rounds every result
/// to T). Shared as kernelspec::composeRoundToStoragePrecisionBits
/// (KernelExprIeeeMlir.h, beside composeFmodExact) so Triton/CPU-MLIR can
/// reuse the identical bit-exact algorithm; see that function's own doc
/// comment for the full rationale (the RTX 4090 FConvert-fold observation,
/// the bf16/DOUBLE-source special cases included). This is now a thin
/// forwarder kept at the original call sites' signature.
inline mlir::Value roundToStoragePrecision(mlir::OpBuilder& b, mlir::Location l,
                                           mlir::Value value,
                                           mlir::FloatType storage) {
  return composeRoundToStoragePrecisionBits(b, l, value, storage);
}

/// log(1 + x) to < 1 ulp on binary32 or binary64: KernelExprMath.h's
/// composeLog1p (FreeBSD fdlibm s_log1pf.c / s_log1p.c). f32 expands here
/// over F32Ops; f64 is math.log1p, which VulkanF64MathExpansionPass expands
/// through composeLog1p<64> (composeLog1pWithoutIntegers on a Float64 device
/// without Int64). x == -1 is -inf; sd_log1p's pole value is the row
/// equation's (KernelExpr.h sdLog1p).
inline mlir::Value emitLog1pIeee(mlir::OpBuilder& b, mlir::Location l,
                                 mlir::Value x) {
  if (x.getType().isF64()) return b.create<mlir::math::Log1pOp>(l, x);
  F32Ops m{b, l};
  return composeLog1p<32>(m, x);
}

/// powf to ~1 ulp: KernelExprMath.h's composeExponentiation<32> over F32Ops
/// (t = y ln|x| as a double-float, its low part folded into the shared exp
/// through F32Ops::expWithTail; C99 Annex F special cases decided on the
/// bits). CUDA's powf is within 4 ulp; GLSL Pow only inherits
/// exp2(y * log2 x), whose error grows with |y log2 x| (hundreds of ulp near
/// the overflow threshold).
inline mlir::Value emitPowF32(mlir::OpBuilder& b, mlir::Location l,
                              mlir::Value x, mlir::Value y, bool fastF64 = false) {
  F32Ops m{b, l, fastF64};
  return composeExponentiation<32>(m, x, y);
}

/// sd::math::sd_pow: f64 through math.powf (the binary64 expansion pass's
/// composeExponentiation<64>), f32 through emitPowF32, f16/bf16 evaluated in f32 and
/// rounded once like
/// p_pow<float16/bfloat16> (powf on the widened operands).
inline mlir::Value emitPow(mlir::OpBuilder& b, mlir::Location l,
                           mlir::Value x, mlir::Value y, bool fastF64 = false) {
  auto ft = llvm::cast<mlir::FloatType>(x.getType());
  if (ft.isF64()) return b.create<mlir::math::PowFOp>(l, x, y);
  if (ft.isF32()) return emitPowF32(b, l, x, y, fastF64);
  mlir::FloatType f32 = b.getF32Type();
  return convertFloat(b, l,
                      emitPowF32(b, l, convertFloat(b, l, x, f32),
                                 convertFloat(b, l, y, f32), fastF64),
                      ft);
}

// A NameLoc survives the arith/math -> SPIR-V conversion: each converted op is
// created at the location of the op it replaces. `inline constexpr` (not a
// function-local/anonymous-namespace static): every including translation
// unit must bind the identical string, and a header-level anonymous
// namespace would instead give each TU its own private copy.
inline constexpr llvm::StringLiteral kSeparatelyRoundedLocName =
    "nd4j.separately_rounded";

// Renamed from Vulkan's own vulkanSeparatelyRoundedLoc: nothing in it reads
// a Vulkan API, so Level Zero's producer tags the identical NoContraction
// marker on its own arith/math ops. VulkanOpLowerings.cpp's
// isVulkanSeparatelyRoundedLoc (Vulkan's own NoContraction-decoration walk,
// VulkanPipelineCache.cpp) keeps its Vulkan name and now reads
// kSeparatelyRoundedLocName directly, so both sides keep tagging/detecting
// the same marker.
inline mlir::Location spirvSeparatelyRoundedLoc(mlir::Location loc) {
  return mlir::NameLoc::get(
      mlir::StringAttr::get(loc->getContext(), kSeparatelyRoundedLocName),
      loc);
}

/// a / c rounded to nearest, as the host divides. A shader division may miss the correctly rounded quotient by an
/// ulp or two (Vulkan allows 2.5 ulp for f32, and a device may divide f64 through a reciprocal), which an exact
/// reference sees. Shared as kernelspec::composeRoundedDivideIeee (KernelExprIeeeMlir.h, beside composeFmodExact)
/// so Triton/CPU-MLIR can reuse the identical correctly-rounded-divide algorithm on hardware whose plain divide
/// is not already exactly rounded; this is now a thin forwarder that keeps supplying the producer's own
/// NoContraction location (spirvSeparatelyRoundedLoc) for the inner chain -- a driver free to contract or
/// reassociate it returns the plain approximate quotient (observed: 1 / -3.5 one ulp off).
inline mlir::Value emitRoundedDivide(mlir::OpBuilder& b, mlir::Location loc,
                                     mlir::Value a, mlir::Value c) {
  const mlir::Location exactLoc = spirvSeparatelyRoundedLoc(loc);
  auto ft = llvm::dyn_cast<mlir::FloatType>(a.getType());
  if (!ft || !ft.isF32()) {
    return composeRoundedDivideIeee(b, loc, exactLoc, a, c);
  }
  // Wave 53: S_safe HW-FP32 (nd4j.subnormal_free) fast path for binary32 division.
  // When (a == +-0 or 2^-45 <= |a| <= 2^45) and (2^-45 <= |c| <= 2^45), the divisor
  // is strictly in Vulkan's [2^-126, 2^126] FDiv domain (no scaling multiplies needed),
  // |q| in [2^-90, 2^90] (or +-0), |residual| >= 2^-69 (or 0), |correction| >= 2^-114
  // (or 0), |step| >= 2^-115 (or 0), and exp(q) + exp(c) >= 208 >> 176 (FMA spacingFloor).
  // Every op in the hot arm is provably subnormal-free, eliminating 14 SubnormalRewrite32
  // scf.if+func.call wrappers, 4 scaling multiplies, and 8 software CmpFOps per division.
  const mlir::IntegerType i32 = b.getI32Type();
  auto ci32 = [&](int32_t v) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(loc, i32, b.getI32IntegerAttr(v));
  };
  auto hw = [&](mlir::Value v) -> mlir::Value {
    if (auto* def = v.getDefiningOp()) {
      def->setAttr("nd4j.subnormal_free", b.getUnitAttr());
    }
    return v;
  };
  const mlir::Value aBits = b.create<mlir::arith::BitcastOp>(loc, i32, a);
  const mlir::Value cBits = b.create<mlir::arith::BitcastOp>(loc, i32, c);
  const mlir::Value aMag = b.create<mlir::arith::AndIOp>(loc, aBits, ci32(0x7FFFFFFF));
  const mlir::Value cMag = b.create<mlir::arith::AndIOp>(loc, cBits, ci32(0x7FFFFFFF));
  const mlir::Value loBits = ci32(0x29000000);  // 2^-45 (biased exp 82)
  const mlir::Value hiBits = ci32(0x56000000);  // 2^45  (biased exp 172)
  const mlir::Value aIsZero = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, aMag, ci32(0));
  const mlir::Value aInRange = b.create<mlir::arith::AndIOp>(
      loc,
      b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::uge, aMag, loBits),
      b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ule, aMag, hiBits));
  const mlir::Value cInRange = b.create<mlir::arith::AndIOp>(
      loc,
      b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::uge, cMag, loBits),
      b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ule, cMag, hiBits));
  const mlir::Value fastDiv = b.create<mlir::arith::AndIOp>(
      loc, b.create<mlir::arith::OrIOp>(loc, aIsZero, aInRange), cInRange);

  auto branch = b.create<mlir::scf::IfOp>(loc, mlir::TypeRange{ft}, fastDiv, /*withElseRegion=*/true);
  {
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(branch.thenBlock());
    const mlir::Value quotient = hw(b.create<mlir::arith::DivFOp>(exactLoc, a, c));
    const mlir::Value negated = b.create<mlir::arith::NegFOp>(exactLoc, quotient);
    const mlir::Value residual = hw(b.create<mlir::math::FmaOp>(exactLoc, negated, c, a));
    const mlir::Value correction = hw(b.create<mlir::arith::DivFOp>(exactLoc, residual, c));
    const mlir::Value nearby = hw(b.create<mlir::arith::AddFOp>(exactLoc, quotient, correction));
    constexpr double phi = (1.0 / 16777216.0) * (1.0 + (1.0 / 8388608.0));  // 2^-24 * (1 + 2^-23)
    const mlir::Value phiConst = b.create<mlir::arith::ConstantOp>(loc, b.getFloatAttr(ft, phi));
    const mlir::Value step = hw(b.create<mlir::arith::MulFOp>(
        exactLoc, b.create<mlir::math::AbsFOp>(loc, nearby), phiConst));
    const mlir::Value up = hw(b.create<mlir::arith::AddFOp>(exactLoc, nearby, step));
    const mlir::Value down = hw(b.create<mlir::arith::SubFOp>(exactLoc, nearby, step));
    auto resMag = [&](mlir::Value cand) -> mlir::Value {
      const mlir::Value negCand = b.create<mlir::arith::NegFOp>(exactLoc, cand);
      return b.create<mlir::math::AbsFOp>(loc, hw(b.create<mlir::math::FmaOp>(exactLoc, negCand, c, a)));
    };
    const mlir::Value nearbyRes = resMag(nearby);
    const mlir::Value upCloser = hw(b.create<mlir::arith::CmpFOp>(
        loc, mlir::arith::CmpFPredicate::OLT, resMag(up), nearbyRes));
    const mlir::Value downCloser = hw(b.create<mlir::arith::CmpFOp>(
        loc, mlir::arith::CmpFPredicate::OLT, resMag(down), nearbyRes));
    const mlir::Value corrected = b.create<mlir::arith::SelectOp>(
        loc, upCloser, up, b.create<mlir::arith::SelectOp>(loc, downCloser, down, nearby));
    // Preserve signed zero (-0.0f / (+c) == -0.0f) bit-for-bit.
    const mlir::Value result = b.create<mlir::arith::SelectOp>(loc, aIsZero, quotient, corrected);
    b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{result});
  }
  {
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(branch.elseBlock());
    const mlir::Value coldDiv = callOutlinedSpirvColdHelper(
        b, loc, "__sd_subnormal_cold_div_f32", mlir::ValueRange{a, c}, ft,
        [&](mlir::OpBuilder& fb, mlir::ValueRange args) -> mlir::Value {
          return composeRoundedDivideIeee(fb, loc, exactLoc, args[0], args[1]);
        });
    b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{coldDiv});
  }
  return branch.getResult(0);
}

/// The two primitives composeTangent reaches: emitSinCos's libm-accurate pair
/// at every width and emitRoundedDivide, the division KernelExpr DIV maps to.
struct TangentOps {
  mlir::OpBuilder& b;
  mlir::Location l;
  std::pair<mlir::Value, mlir::Value> sinCos(mlir::Value x) const { return emitSinCos(b, l, x); }
  mlir::Value div(mlir::Value x, mlir::Value y) const { return emitRoundedDivide(b, l, x, y); }
};

/// tan: KernelExprMath.h's composeTangent over TangentOps. GLSL.std.450 Tan
/// (raw mlir::math::TanOp) has no libm accuracy promise at any width.
inline mlir::Value emitTan(mlir::OpBuilder& b, mlir::Location l,
                           mlir::Value v) {
  TangentOps m{b, l};
  return composeTangent(m, v);
}

// ─────────────────────────────────────────────────────────────────────────────
//  DataType -> MLIR type / NARROW: the one storage conversion
// ─────────────────────────────────────────────────────────────────────────────
//
// Moved out of VulkanOpLowerings.cpp the same way as the rest of this header
// (ADR-0141/0154): kernelExprUnsigned/vulkanSaturatingFloatToInt/
// VulkanNarrowConversionLane keep their original names (not renamed, same as
// RowKernelContext in SpirvSimtPrimitives.h). The MemRef element of each
// storage type is ElementTypeMlir.h's kspecElementType(b, type,
// /*asStorage=*/true) directly (FLOAT8/FLOAT8_E5M2 and BOOL as their byte).

// elementTypeInfo(type).comparesUnsigned() (ElementTypeTable.h, ADR-0154):
// BOOL compares and orders like an unsigned 1-bit integer, exactly Vulkan's
// own BOOL-as-unsigned-i8 holding -- the one central table every lane reads
// instead of re-deriving which DataTypes are unsigned.
inline bool kernelExprUnsigned(sd::DataType type) { return elementTypeInfo(type).comparesUnsigned(); }

// SATURATING_FLOAT_TO_INT (types/saturating_cast.h; ConversionCompositions.h's
// ConversionRule), via the central composeSaturatingFloatToInt over
// MlirConversionLane instead of a lane-local copy of the bounds table. The
// former local copy computed the plain FPToSIOp/FPToUIOp on the UNCLAMPED
// float operand first and only masked the result afterward with a select --
// poison on an out-of-range magnitude, per MLIR arith's semantics, even
// though the poisoned value was never read. composeSaturatingFloatToInt
// clamps the float operand into a safe range before the conversion itself
// runs, so the conversion is always well-defined.
inline mlir::Value vulkanSaturatingFloatToInt(mlir::OpBuilder& b, mlir::Location l, mlir::Value value, mlir::Type target,
                                       sd::DataType destType) {
  (void)target;
  MlirConversionLane lane{b, l, value.getType()};
  return composeSaturatingFloatToInt(lane, value, kspecFloatDataType(value.getType()), destType);
}

// A kernelspec::ConversionLane (ConversionCompositionsMlir.h's contract) for
// NARROW's float-storage dispatch (composeNarrowFloat / composeIntegerToFloat
// / composeRoundToOddDoubleToFloat's and composeRoundToOddIntegerToFloat's own
// internal bit-stepping, via `inner`). Every primitive but convert() is the
// plain arith-dialect one (delegated to MlirConversionLane) -- convert() is
// the one extension point those compositions call at their edges, and is
// where this NARROW's own, already-proven precision contract is kept exactly:
// FLOAT32 -> HALF and an integer -> HALF never trust a plain arith.truncf /
// SPIR-V OpFConvert (roundToStoragePrecision's bit-exact round-to-nearest,
// subnormal- and overflow-aware, instead), everything else is the trusted
// convertFloat/convertScalar this lane already ran. Used by NARROW
// (vulkanNarrowScalar) and STORAGE_ROUND (kexprStorageRound); DOUBLE ->
// FLOAT32 rounds on the bits too, so a driver folding the narrow/widen
// FConvert pair of a STORAGE_ROUND cannot drop the rounding.
struct VulkanNarrowConversionLane {
  mlir::OpBuilder& b;
  mlir::Location l;
  mlir::FloatType compute;
  MlirConversionLane inner;

  VulkanNarrowConversionLane(mlir::OpBuilder& builder, mlir::Location loc, mlir::FloatType computeType,
                             mlir::Type shapeLike)
      : b(builder), l(loc), compute(computeType), inner{builder, loc, shapeLike} {}

  mlir::Value constant(double v, sd::DataType t) const { return inner.constant(v, t); }
  mlir::Value bitsConstant(uint64_t bits, sd::DataType t) const { return inner.bitsConstant(bits, t); }
  mlir::Value bitcast(mlir::Value x, sd::DataType from, sd::DataType to) const { return inner.bitcast(x, from, to); }
  mlir::Value unary(ExprOp op, mlir::Value x, sd::DataType t) const { return inner.unary(op, x, t); }
  mlir::Value binary(ExprOp op, mlir::Value a, mlir::Value c, sd::DataType t) const {
    return inner.binary(op, a, c, t);
  }
  mlir::Value compare(ExprOp op, mlir::Value a, mlir::Value c, sd::DataType t) const {
    return inner.compare(op, a, c, t);
  }
  mlir::Value select(mlir::Value p, mlir::Value a, mlir::Value c, sd::DataType t) const {
    return inner.select(p, a, c, t);
  }
  mlir::Value logical(ExprOp op, mlir::Value a, mlir::Value c) const { return inner.logical(op, a, c); }

  mlir::Value convert(mlir::Value x, sd::DataType from, sd::DataType to) const {
    const ElementTypeInfo& sourceInfo = elementTypeInfo(from);
    const ElementTypeInfo& targetInfo = elementTypeInfo(to);
    // FLOAT32 -> HALF: roundToStoragePrecision's bit-exact round-to-nearest
    // (see the function doc above) stands in for a plain arith.truncf.
    if ((from == sd::DataType::FLOAT32 && to == sd::DataType::HALF) ||
        (from == sd::DataType::DOUBLE && to == sd::DataType::FLOAT32)) {
      auto targetFloat = llvm::cast<mlir::FloatType>(kspecElementType(b, to, /*asStorage=*/true));
      return convertFloat(b, l, roundToStoragePrecision(b, l, x, targetFloat), targetFloat);
    }
    // Any other float -> float pair (FLOAT32 -> BFLOAT16 narrowing in
    // particular) falls to the plain inner.convert at the bottom of this
    // function, NOT the recursive convertFloat() helper: this convert() is
    // itself composeNarrowFloat's own "final step" (ConversionCompositions.h's
    // composeNarrowFloat calls `m.convert(viaFloat, from, to)` before
    // composePinCanonicalNan wraps the result), and convertFloat() re-invokes
    // composeNarrowFloat for any non-FLOAT_WIDEN pair. Routing back into
    // convertFloat() from inside this same convert() call applied
    // composeNarrowFloat/composePinCanonicalNan TWICE for one narrow -- two
    // nested canonical-NaN select/bitcast layers where the Vulkan bf16
    // storage legalization (BFloat16Storage.h) expects exactly one, leaving a
    // stray bf16-typed arith.bitcast behind ("still carries bf16 after
    // Vulkan bf16 storage legalization"). Falling through to inner.convert
    // keeps this a single-step ExtF/TruncF, matching every other arith-dialect
    // lane's composeNarrowFloat call (CPU-MLIR's own convertFloat() builds a
    // fresh plain MlirConversionLane for its internal composeNarrowFloat call
    // for exactly this reason -- never the lane's own overridden convert()).
    //
    // Integer source bound for HALF storage: vulkanNarrowScalar's own
    // compute-relative widen-then-round (HALF always took this path
    // regardless of the integer's width; any magnitude too large for HALF's
    // mantissa already overflows it either way).
    if (sourceInfo.isInteger() && to == sd::DataType::HALF && compute) {
      auto targetFloat = llvm::cast<mlir::FloatType>(kspecElementType(b, to, /*asStorage=*/true));
      const bool sourceUnsigned = !sourceInfo.isSigned();
      const mlir::Value widened = convertScalar(b, l, x, compute, sourceUnsigned, false);
      return convertFloat(b, l, roundToStoragePrecision(b, l, widened, targetFloat), targetFloat);
    }
    if (sourceInfo.isInteger() && targetInfo.isFloat())
      return convertScalar(b, l, x, kspecElementType(b, to, /*asStorage=*/true), !sourceInfo.isSigned(), false);
    return inner.convert(x, from, to);
  }
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SPIRVNUMERICPRIMITIVES_H
