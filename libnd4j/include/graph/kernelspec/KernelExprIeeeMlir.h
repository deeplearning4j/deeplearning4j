/* ******************************************************************************
 * Copyright (c) 2026
 * Licensed under the Apache License, Version 2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifndef LIBND4J_KERNELSPEC_KERNEL_EXPR_IEEE_MLIR_H
#define LIBND4J_KERNELSPEC_KERNEL_EXPR_IEEE_MLIR_H

#include <system/common.h>
#include <graph/kernelspec/ConversionCompositionsMlir.h>
#include <graph/DspDiagnosticsCore.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinTypes.h>
#include <llvm/ADT/APFloat.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/Support/raw_ostream.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace sd {
namespace kernelspec {

// The shared select-arms audit helpers the per-lane kexprSelect emitters call
// through DSP diagnostics (COMPILE): MLIR's own decode declines an
// arith.select whose two arms disagree on element type with a context-free
// "same type" line, and the census cannot tell which row or which select
// emitted it. One shared reader prints both arms' element type (a vector's
// element type included): a reusable diagnostic over the emission, never a
// change to the emission itself. The mismatch test reads only the arms: a
// probe site may pass its condition as null when it audits arms it dressed
// itself (a broadcast before the op), and the diagnosis still fires.
inline bool selectArmAuditTypesDiffer(const mlir::Value* truth, const mlir::Value* choiceOne,
                                      const mlir::Value* choiceOther) {
  return choiceOne != nullptr && choiceOther != nullptr &&
         choiceOne->getType() != choiceOther->getType();
}

// Element-type text of one arm: the full mlir type is unambiguous even for
// vector arms (a shaped vector type prints with its element type inline).
inline std::string selectArmTypeAudit(mlir::Value arm) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  arm.getType().print(stream);
  stream.flush();
  return text;
}

inline std::string selectArmAuditTypeName(const mlir::Value* arm) {
  return arm ? selectArmTypeAudit(*arm) : std::string("null");
}

inline void diagnoseSelectArmAudit(const mlir::Value* condition, mlir::Value trueArm, mlir::Value falseArm) {
  DSP_DIAG(COMPILE, "select-arm audit: arith.select arms disagree true=%s false=%s cond=%s",
           selectArmTypeAudit(trueArm).c_str(), selectArmTypeAudit(falseArm).c_str(),
           selectArmAuditTypeName(condition).c_str());
}

// Select on bits, not floating values: `condition ? x : y`, reconstructed
// through an integer select so the chosen branch's exact bit pattern survives
// unchanged (sign, NaN payload, -0 included). Without float-controls
// execution modes (DenormPreserve / SignedZeroInfNanPreserve) a driver is
// free to flush a subnormal float select or canonicalize -0 through a plain
// arith.select on the float type itself; selecting on the bitcast integer
// avoids giving it the chance. Shared beside composeIeeeCompareBits
// (ConversionCompositions.h), which decides `condition` the same
// bit-pattern-safe way for a float comparison; the two compose the one
// NaN-preserving reconstruction every MLIR lane (Vulkan today; Triton, CPU-
// MLIR tomorrow) needs for a float select it cannot trust to the plain op.
inline mlir::Value composeSelectIeeeBits(mlir::OpBuilder& b, mlir::Location l, mlir::Value condition, mlir::Value x,
                                         mlir::Value y) {
  if (x.getType() != y.getType())
    diagnoseSelectArmAudit(&condition, x, y);
  auto type = llvm::cast<mlir::FloatType>(x.getType());
  auto bitsType = b.getIntegerType(type.getWidth());
  auto xBits = b.create<mlir::arith::BitcastOp>(l, bitsType, x);
  auto yBits = b.create<mlir::arith::BitcastOp>(l, bitsType, y);
  auto selected = b.create<mlir::arith::SelectOp>(l, condition, xBits, yBits);
  return b.create<mlir::arith::BitcastOp>(l, type, selected);
}

// Round an f32 or f64 value to the precision and range of a narrower storage
// format and keep it in the wide type: what a native operator evaluated in T
// leaves behind (float16 arithmetic computes in float and rounds every result
// to T). A convertFloat round trip expresses that, but a driver may fold an
// f32 -> f16 -> f32 pair into the identity (observed on an RTX 4090 driver),
// so f16, and f32 under an f64 value, round on the bit pattern: nearest-even
// at the storage quantum, gradual underflow to the storage subnormals,
// overflow to infinity, infinity and NaN unchanged. bf16 keeps the
// convertFloat pair (a lane's own BFloat16 storage pass expands that into
// integer operations). An f64 value bound for a 16-bit format narrows to the
// float rounded to odd first (composeRoundToOddDoubleToFloat,
// ConversionCompositions.h, or a lane-local equivalent), as convertFloat and
// the native float16/bfloat16(double) constructors do, so it rounds to 16
// bits once; a nearest-even f32 step would round a value just off a 16-bit
// midpoint onto the midpoint and then tie it to even. Shared for every MLIR
// lane that narrows a float on the bits instead of trusting a plain
// arith.truncf / SPIR-V OpFConvert (Vulkan's own NARROW/STORAGE_ROUND
// dispatch, VulkanOpLowerings.cpp's VulkanNarrowConversionLane::convert,
// calls this for exactly the FLOAT32->HALF and DOUBLE->FLOAT32 legs it does
// not trust to the plain conversion).
inline mlir::Value composeRoundToStoragePrecisionBits(mlir::OpBuilder& b, mlir::Location l, mlir::Value value,
                                                       mlir::FloatType storage) {
  auto source = llvm::cast<mlir::FloatType>(value.getType());
  if (source.getWidth() <= storage.getWidth()) return value;
  if (llvm::isa<mlir::BFloat16Type>(storage)) {
    // bf16 keeps the exact rounding + canonical-NaN pinning every other
    // FLOAT_NARROW conversion gets (composeNarrowFloat), narrowed then
    // widened back exactly -- not a plain arith.truncf/extf pair, which
    // would neither round-to-odd a DOUBLE source first nor pin NaN bits.
    MlirConversionLane lane{b, l, value.getType()};
    const DataType from = kspecFloatDataType(source);
    const DataType to = kspecFloatDataType(storage);
    const mlir::Value narrowed = composeNarrowFloat(lane, value, from, to);
    return lane.convert(narrowed, to, from);
  }
  if (source.getWidth() > 32 && storage.getWidth() < 32) {
    // A DOUBLE value bound for a 16-bit non-bf16 format (HALF) rounds to odd
    // in FLOAT32 first (kspecF64ToF32RoundedToOdd, MlirNarrowing.h -- the
    // same round-to-odd step composeNarrowFloat's own DOUBLE leg takes), then
    // this function runs once more on that FLOAT32 result -- one 16-bit
    // rounding overall, never a nearest-even F32 step that could land on a
    // HALF midpoint and tie it to even.
    const mlir::Value narrowedToFloat = kspecF64ToF32RoundedToOdd(b, l, value, kspecArithBitcast);
    return composeRoundToStoragePrecisionBits(b, l, narrowedToFloat, storage);
  }
  const bool wide = source.getWidth() > 32;
  const mlir::IntegerType bitsType = wide ? b.getI64Type() : b.getI32Type();
  auto ci = [&](int64_t v) -> mlir::Value { return b.create<mlir::arith::ConstantOp>(l, b.getIntegerAttr(bitsType, v)); };
  auto bits = [&](mlir::Value v) -> mlir::Value { return b.create<mlir::arith::BitcastOp>(l, bitsType, v); };
  auto fromBits = [&](mlir::Value v) -> mlir::Value { return b.create<mlir::arith::BitcastOp>(l, source, v); };
  auto sel = [&](mlir::Value p, mlir::Value x, mlir::Value y) -> mlir::Value {
    return b.create<mlir::arith::SelectOp>(l, p, x, y);
  };
  auto cmpi = [&](mlir::arith::CmpIPredicate p, mlir::Value x, mlir::Value y) -> mlir::Value {
    return b.create<mlir::arith::CmpIOp>(l, p, x, y);
  };
  const auto& sourceSemantics = source.getFloatSemantics();
  const auto& storageSemantics = storage.getFloatSemantics();
  const int64_t sourceMantissa = llvm::APFloat::semanticsPrecision(sourceSemantics) - 1;
  const int64_t sourceBias = llvm::APFloat::semanticsMaxExponent(sourceSemantics);
  const int64_t storagePrecision = llvm::APFloat::semanticsPrecision(storageSemantics);
  const int64_t storageMinExponent = llvm::APFloat::semanticsMinExponent(storageSemantics);
  const int64_t storageMaxExponent = llvm::APFloat::semanticsMaxExponent(storageSemantics);
  auto wideBits = [&](double x) -> int64_t {
    llvm::APFloat wideValue = wide ? llvm::APFloat(x) : llvm::APFloat(static_cast<float>(x));
    return static_cast<int64_t>(wideValue.bitcastToAPInt().getZExtValue());
  };
  const double minSubnormal = std::ldexp(1.0, static_cast<int>(storageMinExponent - storagePrecision + 1));
  const double overflow =
      std::ldexp(2.0 - std::ldexp(1.0, static_cast<int>(-storagePrecision)), static_cast<int>(storageMaxExponent));
  const int64_t magnitudeMask = wide ? std::numeric_limits<int64_t>::max() : int64_t(0x7fffffff);
  const int64_t signMask = wide ? std::numeric_limits<int64_t>::min() : int64_t(std::numeric_limits<int32_t>::min());
  const int64_t infinityBits = wideBits(std::numeric_limits<double>::infinity());

  mlir::Value valueBits = bits(value);
  mlir::Value magnitude = b.create<mlir::arith::AndIOp>(l, valueBits, ci(magnitudeMask));
  // Drop s low bits of |x|: the storage quantum over the wide ulp, 2^s. For a
  // value at or above the smallest storage subnormal s <= sourceMantissa, so
  // the rounding stays inside the mantissa field and a carry steps the
  // exponent.
  mlir::Value exponent = b.create<mlir::arith::ShRUIOp>(l, magnitude, ci(sourceMantissa));
  mlir::Value belowNormal = b.create<mlir::arith::MaxSIOp>(
      l, b.create<mlir::arith::SubIOp>(l, ci(storageMinExponent + sourceBias), exponent), ci(0));
  mlir::Value shift = b.create<mlir::arith::MinSIOp>(
      l, b.create<mlir::arith::AddIOp>(l, ci(sourceMantissa - storagePrecision + 1), belowNormal),
      ci(sourceMantissa));
  mlir::Value one = ci(1);
  mlir::Value unit = b.create<mlir::arith::ShLIOp>(l, one, shift);
  mlir::Value halfUnit = b.create<mlir::arith::ShRUIOp>(l, unit, ci(1));
  // The tie's parity is the lowest kept bit of the significand -- the mantissa
  // field with the implicit bit restored for a normal value -- never of the
  // raw magnitude: at shift == sourceMantissa (the binade whose storage
  // quantum count is the implicit 1 alone, 2^-149 for f64 -> f32) bit `shift`
  // of the magnitude is the exponent field's lowest bit, whose parity is the
  // exponent's, not the quantum count's. f64 -> f32 1.5 * 2^-149 (biased
  // exponent 874, even) tied down to 2^-149 instead of to the even 2^-148;
  // f32 -> f16 1.5 * 2^-24 (biased exponent 103) was right only because 103
  // is odd.
  const int64_t hiddenBit = int64_t{1} << sourceMantissa;
  mlir::Value implicitBit = sel(cmpi(mlir::arith::CmpIPredicate::ne, exponent, ci(0)), ci(hiddenBit), ci(0));
  mlir::Value significand =
      b.create<mlir::arith::OrIOp>(l, b.create<mlir::arith::AndIOp>(l, magnitude, ci(hiddenBit - 1)), implicitBit);
  mlir::Value lowestKept =
      b.create<mlir::arith::AndIOp>(l, b.create<mlir::arith::ShRUIOp>(l, significand, shift), one);
  mlir::Value keptMask = b.create<mlir::arith::XOrIOp>(l, b.create<mlir::arith::SubIOp>(l, unit, one), ci(-1));
  mlir::Value rounded = b.create<mlir::arith::AndIOp>(
      l,
      b.create<mlir::arith::AddIOp>(
          l, b.create<mlir::arith::AddIOp>(l, magnitude, b.create<mlir::arith::SubIOp>(l, halfUnit, one)),
          lowestKept),
      keptMask);
  auto at = [&](mlir::arith::CmpIPredicate predicate, double threshold) {
    return cmpi(predicate, magnitude, ci(wideBits(threshold)));
  };
  using Pred = mlir::arith::CmpIPredicate;
  // Half the smallest subnormal ties to even (zero); anything above it and
  // below the smallest subnormal rounds up to it.
  mlir::Value result = sel(at(Pred::slt, minSubnormal), ci(wideBits(minSubnormal)), rounded);
  result = sel(at(Pred::sle, minSubnormal / 2.0), ci(0), result);
  result = sel(at(Pred::sge, overflow), ci(infinityBits), result);
  result = sel(cmpi(Pred::sge, magnitude, ci(infinityBits)), magnitude, result);
  return fromBits(b.create<mlir::arith::OrIOp>(l, result, b.create<mlir::arith::AndIOp>(l, valueBits, ci(signMask))));
}

// a / c correctly rounded to nearest, as the host divides. A shader division
// may miss the correctly rounded quotient by an ulp or two (Vulkan allows 2.5
// ulp for f32, and a device may divide f64 through a reciprocal), which an
// exact reference sees. One residual step brings the quotient within an ulp:
// the residual of the first quotient is taken exactly with a fused
// multiply-add, and its own quotient, a small correction, rounds into the
// first. That step alone is NOT correctly rounded: the correction rounds before
// it is added, so near a midpoint it can lose the bit that decides the tie
// (observed on Vulkan: 1 / (1 - 2^-24) is 1 + 2^-24 + 2^-48, which rounds up to
// 1 + 2^-23; a first quotient of 1.0 gives the residual 2^-24, its correction
// rounds to exactly 2^-24, and 1 + 2^-24 ties to even, 1.0). So the result is
// the nearest of the corrected quotient and its two neighbours, decided by
// their exact residuals |a - c * q|. A binary quotient a / c is never a
// midpoint, so the nearest is unique and is the correctly rounded quotient. The
// neighbours are q +- RN(phi * |q|) with phi = 2^-p (1 + 2^(1-p)) (Rump,
// Zimmermann, Boldo and Melquiond), p the type's precision. Where the first
// quotient is zero or not finite (division by zero, an infinity, NaN,
// underflow) it stands: the step would turn it into NaN.
// `exactLoc` must be a location the caller's own lowering cannot fold or
// reassociate away (Vulkan's vulkanSeparatelyRoundedLoc marks every op built
// at it NoContraction at every width: a driver otherwise free to contract or
// reassociate the chain returns the plain approximate quotient -- observed:
// 1 / -3.5 one ulp off). A lane whose backend cannot silently contract this
// chain may pass `loc` for both locations.
//
// The device quotient is only trusted for a divisor inside [2^-126, 2^126]:
// Vulkan bounds OpFDiv's error only there, and a device that divides as
// a * rcp(c) loses the quotient outside it -- rcp of |c| > 2^126 is an f32
// subnormal a flushing device reads as 0, so the "first quotient" is +-0
// (x / 1.65e38) or NaN (inf * 0), which the step above then keeps. A device
// that seeds its f64 division with that f32 reciprocal loses the f64 quotient
// the same way (observed on Vulkan: fused_gelu_bp's y / (2 + e^y + e^-y)
// with sd_exp's e^88 cap as the divisor returned 0 at FLOAT and in the
// DOUBLE-widened cone alike). So a finite nonzero divisor outside that range
// divides as c's significand: c = c' * 2^e with c' = c * 2^-e, both scalings
// powers of two applied as two in-range factors (exact), q = (a / c') * 2^-e.
// A divisor inside the range, zero, infinite or NaN takes the unscaled path
// unchanged. Exact whenever the quotient is normal in the compute width; a
// quotient that is subnormal in it rounds once in a / c' and once more in
// the 2^-e scaling (flushing devices flush it either way).
inline mlir::Value composeRoundedDivideInRangeIeee(mlir::OpBuilder& b, mlir::Location loc, mlir::Location exactLoc,
                                                   mlir::Value a, mlir::Value c) {
  auto type = llvm::cast<mlir::FloatType>(a.getType());
  mlir::Value quotient = b.create<mlir::arith::DivFOp>(exactLoc, a, c);
  mlir::Value negated = b.create<mlir::arith::NegFOp>(exactLoc, quotient);
  mlir::Value residual = b.create<mlir::math::FmaOp>(exactLoc, negated, c, a);
  mlir::Value correction = b.create<mlir::arith::DivFOp>(exactLoc, residual, c);
  mlir::Value nearby = b.create<mlir::arith::AddFOp>(exactLoc, quotient, correction);
  const int precision = type.getFPMantissaWidth();
  const double phi = std::ldexp(1.0, -precision) * (1.0 + std::ldexp(1.0, 1 - precision));
  mlir::Value step = b.create<mlir::arith::MulFOp>(
      exactLoc, b.create<mlir::math::AbsFOp>(loc, nearby),
      b.create<mlir::arith::ConstantOp>(loc, b.getFloatAttr(type, phi)));
  mlir::Value up = b.create<mlir::arith::AddFOp>(exactLoc, nearby, step);
  mlir::Value down = b.create<mlir::arith::SubFOp>(exactLoc, nearby, step);
  auto residualMagnitude = [&](mlir::Value candidate) -> mlir::Value {
    mlir::Value negatedCandidate = b.create<mlir::arith::NegFOp>(exactLoc, candidate);
    return b.create<mlir::math::AbsFOp>(loc, b.create<mlir::math::FmaOp>(exactLoc, negatedCandidate, c, a));
  };
  mlir::Value nearbyResidual = residualMagnitude(nearby);
  mlir::Value upCloser = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT,
                                                       residualMagnitude(up), nearbyResidual);
  mlir::Value downCloser = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT,
                                                         residualMagnitude(down), nearbyResidual);
  mlir::Value corrected = b.create<mlir::arith::SelectOp>(
      loc, upCloser, up, b.create<mlir::arith::SelectOp>(loc, downCloser, down, nearby));
  mlir::Value magnitude = b.create<mlir::math::AbsFOp>(loc, quotient);
  mlir::Value finite = b.create<mlir::arith::CmpFOp>(
      loc, mlir::arith::CmpFPredicate::OLT, magnitude,
      b.create<mlir::arith::ConstantOp>(loc, b.getFloatAttr(type, std::numeric_limits<double>::infinity())));
  mlir::Value nonZero = b.create<mlir::arith::CmpFOp>(
      loc, mlir::arith::CmpFPredicate::ONE, quotient,
      b.create<mlir::arith::ConstantOp>(loc, b.getFloatAttr(type, 0.0)));
  mlir::Value applies = b.create<mlir::arith::AndIOp>(loc, finite, nonZero);
  return b.create<mlir::arith::SelectOp>(loc, applies, corrected, quotient);
}

inline mlir::Value composeRoundedDivideIeee(mlir::OpBuilder& b, mlir::Location loc, mlir::Location exactLoc,
                                            mlir::Value a, mlir::Value c) {
  auto type = llvm::cast<mlir::FloatType>(a.getType());
  if (!type.isF32() && !type.isF64()) return composeRoundedDivideInRangeIeee(b, loc, exactLoc, a, c);
  const bool wide = type.isF64();
  const int64_t mantissa = wide ? 52 : 23;
  const int64_t bias = wide ? 1023 : 127;
  const int64_t exponentMask = wide ? 0x7ff : 0xff;
  mlir::IntegerType integerType = wide ? b.getI64Type() : b.getI32Type();
  auto ci = [&](int64_t value) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(loc, b.getIntegerAttr(integerType, value));
  };
  auto cf = [&](double value) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(loc, b.getFloatAttr(type, value));
  };
  // e = c's unbiased exponent; a subnormal divisor takes the smallest normal
  // exponent, so c' = c * 2^-e lands in [2^-mantissa, 1), inside the range.
  mlir::Value bits = b.create<mlir::arith::BitcastOp>(loc, integerType, c);
  mlir::Value field = b.create<mlir::arith::AndIOp>(
      loc, b.create<mlir::arith::ShRUIOp>(loc, bits, ci(mantissa)), ci(exponentMask));
  field = b.create<mlir::arith::MaxSIOp>(loc, field, ci(1));
  mlir::Value e = b.create<mlir::arith::SubIOp>(loc, field, ci(bias));
  // 2^-e as two factors 2^-h1 * 2^-h2 (h1 = floor(e / 2), h2 = e - h1), each a
  // normal power of two in both widths for every e an exponent field yields.
  mlir::Value h1 = b.create<mlir::arith::ShRSIOp>(loc, e, ci(1));
  mlir::Value h2 = b.create<mlir::arith::SubIOp>(loc, e, h1);
  auto powerOfTwo = [&](mlir::Value negativeExponent) -> mlir::Value {
    mlir::Value biased = b.create<mlir::arith::SubIOp>(loc, ci(bias), negativeExponent);
    return b.create<mlir::arith::BitcastOp>(loc, type, b.create<mlir::arith::ShLIOp>(loc, biased, ci(mantissa)));
  };
  mlir::Value down1 = powerOfTwo(h1);
  mlir::Value down2 = powerOfTwo(h2);
  // Every scaling multiply sits at exactLoc: a driver folding the two factors
  // into one would form 2^-e itself, which is subnormal or out of range.
  auto mul = [&](mlir::Value x, mlir::Value y) -> mlir::Value {
    return b.create<mlir::arith::MulFOp>(exactLoc, x, y);
  };
  // The scaled path applies to a finite nonzero divisor outside [2^-126, 2^126].
  mlir::Value magnitude = b.create<mlir::math::AbsFOp>(loc, c);
  using Pred = mlir::arith::CmpFPredicate;
  mlir::Value above = b.create<mlir::arith::CmpFOp>(loc, Pred::OGT, magnitude, cf(std::ldexp(1.0, 126)));
  mlir::Value finite = b.create<mlir::arith::CmpFOp>(loc, Pred::OLT, magnitude,
                                                     cf(std::numeric_limits<double>::infinity()));
  mlir::Value below = b.create<mlir::arith::CmpFOp>(loc, Pred::OLT, magnitude, cf(std::ldexp(1.0, -126)));
  mlir::Value nonZero = b.create<mlir::arith::CmpFOp>(loc, Pred::ONE, magnitude, cf(0.0));
  mlir::Value outside = b.create<mlir::arith::OrIOp>(
      loc, b.create<mlir::arith::AndIOp>(loc, above, finite), b.create<mlir::arith::AndIOp>(loc, below, nonZero));
  // One division: the divisor (and afterwards the quotient) is scaled only
  // where the divisor is outside the range.
  mlir::Value divisor = b.create<mlir::arith::SelectOp>(loc, outside, mul(mul(c, down1), down2), c);
  mlir::Value quotient = composeRoundedDivideInRangeIeee(b, loc, exactLoc, a, divisor);
  return b.create<mlir::arith::SelectOp>(loc, outside, mul(mul(quotient, down1), down2), quotient);
}

// Exact binary32/binary64 FMOD primitive for MLIR lanes without a native libm
// call. Reduce integer IEEE significands, then PACK the result bits. A float
// scaling multiply would flush subnormal remainders on GPU targets; no float
// arithmetic or float select appears here, including for +-0 and identity arms.
// Both widths use the same algorithm and every variable shift is bounded even
// in branches discarded by a later select (no speculative poison).
inline mlir::Value composeFmodExact(mlir::OpBuilder& b, mlir::Location loc,
                                   mlir::Value x, mlir::Value y) {
  auto ft = llvm::dyn_cast<mlir::FloatType>(x.getType());
  if (!ft || (!ft.isF32() && !ft.isF64()) || y.getType() != ft)
    THROW_EXCEPTION("exact FMOD requires matching binary32 or binary64 operands");
  const bool wide = ft.isF64();
  const int fraction = wide ? 52 : 23;
  const int bias = wide ? 1023 : 127;
  const int64_t signMask = wide ? std::numeric_limits<int64_t>::min() : int64_t(0x80000000);
  const int64_t magnitudeMask = wide ? std::numeric_limits<int64_t>::max() : int64_t(0x7fffffff);
  const int64_t fractionMask = (int64_t(1) << fraction) - 1;
  const int64_t infinityBits = wide ? int64_t(0x7ff0000000000000) : int64_t(0x7f800000);
  const int64_t nanBits = wide ? int64_t(0x7ff8000000000000) : int64_t(0x7fc00000);
  const mlir::IntegerType integerType = wide ? b.getI64Type() : b.getI32Type();
  auto c = [&](int64_t value) -> mlir::Value {
    return b.create<mlir::arith::ConstantOp>(loc, b.getIntegerAttr(integerType, value));
  };
  auto cmp = [&](mlir::arith::CmpIPredicate p, mlir::Value a, mlir::Value d) -> mlir::Value {
    return b.create<mlir::arith::CmpIOp>(loc, p, a, d);
  };
  auto sel = [&](mlir::Value p, mlir::Value a, mlir::Value d) -> mlir::Value {
    return b.create<mlir::arith::SelectOp>(loc, p, a, d);
  };
  auto bits = [&](mlir::Value value) -> mlir::Value {
    return b.create<mlir::arith::BitcastOp>(loc, integerType, value);
  };
  using P = mlir::arith::CmpIPredicate;
  const mlir::Value bx = bits(x), by = bits(y);
  const mlir::Value ax = b.create<mlir::arith::AndIOp>(loc, bx, c(magnitudeMask));
  const mlir::Value ay = b.create<mlir::arith::AndIOp>(loc, by, c(magnitudeMask));
  auto unpack = [&](mlir::Value magnitude, mlir::Value& significand, mlir::Value& exponent) {
    const mlir::Value raw = b.create<mlir::arith::ShRUIOp>(loc, magnitude, c(fraction));
    const mlir::Value field = b.create<mlir::arith::AndIOp>(loc, magnitude, c(fractionMask));
    const mlir::Value subnormal = cmp(P::eq, raw, c(0));
    significand = sel(subnormal, field,
        b.create<mlir::arith::OrIOp>(loc, field, c(int64_t(1) << fraction)));
    exponent = sel(subnormal, c(1 - bias - fraction),
        b.create<mlir::arith::SubIOp>(loc, raw, c(bias + fraction)));
  };
  mlir::Value sx, sy, ex, ey;
  unpack(ax, sx, ex);
  unpack(ay, sy, ey);
  const mlir::Value modulus = sel(cmp(P::eq, ay, c(0)), c(1), sy);
  const mlir::Value initial = b.create<mlir::arith::RemUIOp>(loc, sx, modulus);
  const mlir::Value gap = b.create<mlir::arith::SubIOp>(loc, ex, ey);
  // Use the operand's integer width: F32 must not require shaderInt64.
  const int64_t chunk = wide ? 11 : 8;
  const mlir::Value zeroWord = c(0), chunkWord = c(chunk);
  auto loop = b.create<mlir::scf::WhileOp>(loc, mlir::TypeRange{integerType, integerType},
      mlir::ValueRange{initial, gap},
      [&](mlir::OpBuilder& before, mlir::Location l, mlir::ValueRange args) {
        const mlir::Value more = before.create<mlir::arith::CmpIOp>(l, P::sgt, args[1], zeroWord);
        before.create<mlir::scf::ConditionOp>(l, more, args);
      },
      [&](mlir::OpBuilder& after, mlir::Location l, mlir::ValueRange args) {
        const mlir::Value step = after.create<mlir::arith::MinSIOp>(l, args[1], chunkWord);
        const mlir::Value shifted = after.create<mlir::arith::ShLIOp>(l, args[0], step);
        const mlir::Value remainder = after.create<mlir::arith::RemUIOp>(l, shifted, modulus);
        const mlir::Value left = after.create<mlir::arith::SubIOp>(l, args[1], step);
        after.create<mlir::scf::YieldOp>(l, mlir::ValueRange{remainder, left});
      });
  const mlir::Value remainder = loop.getResult(0);
  mlir::Value normalized = remainder, highest = c(0);
  for (int shift : {32, 16, 8, 4, 2, 1}) {
    if (!wide && shift == 32) continue;
    const mlir::Value large = cmp(P::uge, normalized, c(int64_t(1) << shift));
    normalized = sel(large, b.create<mlir::arith::ShRUIOp>(loc, normalized, c(shift)), normalized);
    highest = sel(large, b.create<mlir::arith::AddIOp>(loc, highest, c(shift)), highest);
  }
  const mlir::Value exponent = b.create<mlir::arith::AddIOp>(loc, ey, highest);
  const mlir::Value biased = b.create<mlir::arith::AddIOp>(loc, exponent, c(bias));
  const mlir::Value left = b.create<mlir::arith::SubIOp>(loc, c(fraction), highest);
  const mlir::Value mantissa = b.create<mlir::arith::AndIOp>(loc,
      b.create<mlir::arith::ShLIOp>(loc, remainder, left), c(fractionMask));
  const mlir::Value normalBits = b.create<mlir::arith::OrIOp>(loc, mantissa,
      b.create<mlir::arith::ShLIOp>(loc, biased, c(fraction)));
  const mlir::Value subnormalShift = b.create<mlir::arith::MinUIOp>(loc, c(fraction),
      b.create<mlir::arith::SubIOp>(loc, ey, c(1 - bias - fraction)));
  const mlir::Value subnormalBits = b.create<mlir::arith::ShLIOp>(loc, remainder, subnormalShift);
  mlir::Value magnitude = sel(cmp(P::slt, exponent, c(1 - bias)), subnormalBits, normalBits);
  magnitude = sel(cmp(P::eq, remainder, c(0)), c(0), magnitude);
  const mlir::Value sign = b.create<mlir::arith::AndIOp>(loc, bx, c(signMask));
  mlir::Value result = b.create<mlir::arith::OrIOp>(loc, magnitude, sign);
  result = sel(cmp(P::ult, ax, ay), bx, result);
  result = sel(cmp(P::eq, ax, c(0)), bx, result);
  result = sel(cmp(P::eq, ay, c(infinityBits)), bx, result);
  const mlir::Value invalidX = cmp(P::uge, ax, c(infinityBits));
  const mlir::Value invalidY = b.create<mlir::arith::OrIOp>(loc,
      cmp(P::ugt, ay, c(infinityBits)), cmp(P::eq, ay, c(0)));
  result = sel(b.create<mlir::arith::OrIOp>(loc, invalidX, invalidY), c(nanBits), result);
  return b.create<mlir::arith::BitcastOp>(loc, ft, result);
}

// Bool-and-plain-integer scalar cast, shared by every MLIR lane that computes
// integer signedness separately from a signless mlir::Type (ADR-0154's
// ElementTypeMlir.h convention: "integers are signless; the lane's operations
// carry signedness"). Previously each lane (CpuIRBuilder.cpp's
// cpuCastIntToInt/convertCpuCastValue, TritonIRBuilder_internal.h's
// castToElemwise) hand-rolled this same bool/int decision tree; a signless
// mlir::Type carries no DataType to drive the DataType-keyed compositions in
// ConversionCompositionsMlir.h (MlirConversionLane::convert/composeTruth), so
// this one lives on raw mlir::Type + explicitly-supplied bools instead, the
// same shape every call site already had the inputs for.
//
// Neither side may be BOOL->BOOL (callers already short-circuit that as an
// identity before reaching here, same as every other cast path in this file).
//   bool -> non-bool:     zero-extend. `true` is 1 at every width; an ExtSIOp
//                         on an i1-typed true would read it as all-ones (-1).
//   non-bool -> bool:     `x != 0`. A plain TruncIOp would read only bit 0,
//                         misclassifying e.g. INT32 value 2 as false.
//   non-bool <-> non-bool: TruncIOp to narrow (signedness-independent modular
//                         truncation); ExtSIOp/ExtUIOp to widen, by the
//                         SOURCE operand's own signedness (`sourceUnsigned`),
//                         matching native's integer widening conversions.
inline mlir::Value composeIntegralCast(mlir::OpBuilder& b, mlir::Location loc, mlir::Value value,
                                       mlir::Type srcType, mlir::Type dstType,
                                       bool srcIsBool, bool dstIsBool, bool sourceUnsigned) {
  if (srcIsBool && !dstIsBool) {
    if (dstType == value.getType()) return value;
    return b.create<mlir::arith::ExtUIOp>(loc, dstType, value);
  }
  if (!srcIsBool && dstIsBool) {
    mlir::Value zero = b.create<mlir::arith::ConstantOp>(loc, srcType, b.getIntegerAttr(srcType, 0));
    return b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, value, zero);
  }
  if (dstType == value.getType()) return value;
  const unsigned srcBits = srcType.getIntOrFloatBitWidth();
  const unsigned dstBits = dstType.getIntOrFloatBitWidth();
  if (dstBits < srcBits) return b.create<mlir::arith::TruncIOp>(loc, dstType, value);
  return sourceUnsigned ? b.create<mlir::arith::ExtUIOp>(loc, dstType, value).getResult()
                        : b.create<mlir::arith::ExtSIOp>(loc, dstType, value).getResult();
}

}  // namespace kernelspec
}  // namespace sd
#endif  // LIBND4J_KERNELSPEC_KERNEL_EXPR_IEEE_MLIR_H
