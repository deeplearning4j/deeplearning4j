/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership. Unless required by applicable
 *  law or agreed to in writing, software distributed under the License is
 *  distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 *  KIND, either express or implied. See the License for the specific language
 *  governing permissions and limitations under the License.
 *
 *  SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// Shared FLOAT32 -> FLOAT64 subnormal widening legalization (the f32 -> f64
// FConvert root): on a device whose float controls do not preserve binary32
// subnormals, SPIR-V's OpFConvert may flush a subnormal f32 operand to +0
// before the widen, which loses the exact value native's plain
// static_cast<double> keeps. This file owns the shared MLIR legalization --
// one pattern, no per-op or per-backend formula -- that rewrites the
// SUBNORMAL f32 -> f64 ExtF cases into an exact bits-based f64 computation:
//
//   raw32     = bitcast  f32 -> i32          (the operand's exact bits)
//   fraction  = raw32 & 0x7fffff             (the 23 mantissa bits)
//   magnitude = UIToFP(fraction, f64) * 0x1p-149
//               -- fraction is an integer in [0, 2^23 - 1], exactly
//                  representable in binary64; multiplying by the exact
//                  power of two 2^-149 scales it to the subnormal value
//                  mantissa * 2^-149. Zero stays zero, and every nonzero
//                  half subnormal of f32 becomes a NORMAL binary64 (the
//                  smallest nonzero subnormal 2^-149 is 2^75 times the
//                  smallest normal 2^-126), so this leg never needs a
//                  binary64 denorm rule.
//   sign      = zext(raw32 & 0x80000000) << 32  (the sign bit's f64 position)
//   soft      = bitcast(bitcast(magnitude, i64) | sign, f64)
//               -- OR-ing the sign bit into a non-NaN, non-Inf magnitude's
//                  bit pattern flips exactly the sign; -0 is preserved
//                  (magnitude 0 | sign bit = -0), never produced as +0.
//
// Every other operand -- NORMAL f32 values (whose OpFConvert is exact under
// IEEE), infinities and NaNs -- keeps the ORIGINAL ExtF result unchanged:
// this pattern selects between the original and the computed subnormal, it
// never re-canonicalizes a NaN or rewrites the normal path. The selection is
// on the raw exponent field, (raw32 & 0x7f800000) == 0, which is exactly
// "zero or subnormal" -- so signed zero also routes here and its sign is
// preserved by the sign OR above.
//
// The pass is selected by the RAW device float-controls capability (bit 0 of
// the queried denormPreserveMask: shaderDenormPreserveFloat32), never by a
// profile flag: where the device does preserve binary32 subnormals, the
// original OpFConvert is exact and the pass is a no-op by construction. The
// pipeline inserts it AFTER the Stage-1 lowerings / BF16 software lowering
// and cleanup and BEFORE GPU outlining / GPUToSPIRV (VulkanPipelineCache's
// mlirToSpirv pipeline), so the rewrite happens on the same arith-dialect IR
// every other conversion legalization runs on, before the SPIR-V target
// ever sees an f32 -> f64 FConvert whose operand could be subnormal.
//
// The pattern is written through kernelspec::MlirConversionLane
// (ConversionCompositionsMlir.h) -- typeOf/bitcast/constant and the scalar or
// statically-shaped tensor handling the lane already centralizes (ADR-0154)
// -- so Triton, Vulkan and any future arith-dialect lane share this one
// legalization instead of per-backend copies. No dtype support is narrowed:
// only the (F32 -> F64) pair is rewritten, and only its subnormal/zero case.
//
// The same pass legalizes the opposite leg, f64 -> f32 (TruncF), whose
// result a binary32-flushing device rounds to zero when it lands in f32's
// subnormal range: SubnormalResultNarrowPattern (MlirSubnormalNarrow.h, also
// defined here) computes that result as integer round-to-nearest-even on the
// operand bits. It is the one narrowing legalization for every float pair --
// MlirHalfWiden.cpp registers it for f32 -> f16 -- so both legs of the
// FLOAT32 <-> DOUBLE conversion fact (VulkanDeviceContext.cpp) are exact
// wherever this pass runs.

#include <config.h>

#if defined(HAVE_MLIR) && HAVE_MLIR

// MLIR-dependent includes live inside the guard: backends that compile no
// MLIR (tpu, zluda-miopen databases) have no mlir/ headers on their include
// path, and the kernelspec headers below pull them transitively.
#include <graph/kernelspec/ConversionCompositionsMlir.h>
#include <graph/kernelspec/ElementTypeMlir.h>
#include <graph/kernelspec/MlirSubnormalNarrow.h>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Pass/Pass.h"

#include <cstdint>

namespace sd {
namespace kernelspec {
namespace {

// The whole-module pattern application.
struct FloatWidenF32SubnormalPattern final : public mlir::OpRewritePattern<mlir::arith::ExtFOp> {
  using mlir::OpRewritePattern<mlir::arith::ExtFOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::arith::ExtFOp op, mlir::PatternRewriter& rewriter) const override {
    // Only the f32 -> f64 widen; every other float pair keeps its lowering.
    auto source = op.getOperand().getType();
    auto result = op.getType();
    if (!mlir::isa<mlir::FloatType>(source) || !mlir::isa<mlir::FloatType>(result)) return mlir::failure();
    if (!source.isF32() || !result.isF64()) return mlir::failure();

    // An ExtF this pattern already legalized carries the marker. The check precedes every op the pattern creates:
    // a pattern must modify the IR if and only if it returns success (RewritePattern::matchAndRewrite,
    // mlir/IR/PatternMatch.h). A failure that had already built the bit computation would leave dead ops for the
    // greedy driver to erase on every iteration, and the rewrite would never reach a fixed point.
    constexpr llvm::StringLiteral kWidenHandled = "nd4j.f32_f64_widen_handled";
    if (op->hasAttr(kWidenHandled)) return mlir::failure();

    mlir::Location loc = op.getLoc();
    kernelspec::MlirConversionLane lane{rewriter, loc, result};

    // raw32: the operand's exact bit pattern, as an i32 in the result's shape.
    const mlir::Value raw32 = lane.bitcast(op.getOperand(), DataType::FLOAT32, DataType::INT32);
    const mlir::Value exponentMask = lane.constant(static_cast<double>(0x7f800000u), DataType::INT32);
    const mlir::Value exponentField = rewriter.create<mlir::arith::AndIOp>(loc, raw32, exponentMask);
    const mlir::Value zeroI32 = lane.constant(0.0, DataType::INT32);
    // (raw32 & 0x7f800000) == 0 selects zero and subnormal exactly -- never
    // a normal, infinity or NaN, whose original ExtF result is kept verbatim.
    const mlir::Value isSubnormalOrZero =
        rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, exponentField, zeroI32);

    // magnitude = fraction * 2^-149 in f64: the 23 fraction bits are an
    // integer exact in binary64, and the product with the exact power of two
    // 2^-149 is exactly the f32 subnormal's value. Zero stays zero; every
    // nonzero subnormal lands in f64's NORMAL range, so no f64 denorm rule
    // is ever involved in this leg.
    const mlir::Value mantissaMask = lane.constant(static_cast<double>(0x7fffffu), DataType::INT32);
    const mlir::Value fraction32 = rewriter.create<mlir::arith::AndIOp>(loc, raw32, mantissaMask);
    // The fraction's sign bit was masked off, so a signed i32 SIToFP stays in
    // [0, 2^23 - 1] and is exact; the same conversion every integer -> float
    // composition already uses.
    const mlir::Value fraction64 =
        rewriter.create<mlir::arith::SIToFPOp>(loc, lane.typeOf(DataType::DOUBLE), fraction32);
    const mlir::Value scale = lane.constant(0x1p-149, DataType::DOUBLE);
    const mlir::Value magnitude = rewriter.create<mlir::arith::MulFOp>(loc, fraction64, scale);

    // sign: the operand's top bit moved to the f64 sign position (bit 63).
    const mlir::Value signBit =
        rewriter.create<mlir::arith::AndIOp>(loc, raw32, lane.constant(static_cast<double>(0x80000000u), DataType::INT32));
    const mlir::Value sign32to64 =
        rewriter.create<mlir::arith::ExtUIOp>(loc, lane.typeOf(DataType::INT64), signBit);
    const mlir::Value thirtyTwo = lane.constant(32.0, DataType::INT64);
    const mlir::Value sign64 = rewriter.create<mlir::arith::ShLIOp>(loc, sign32to64, thirtyTwo);

    // soft = f64 whose bits are magnitude's OR the sign bit. The magnitude is
    // zero or a positive normal (never NaN/Inf), so the OR flips exactly the
    // sign; a set sign over a zero magnitude yields -0 (signed zero kept).
    const mlir::Value magnitudeBits = lane.bitcast(magnitude, DataType::DOUBLE, DataType::INT64);
    const mlir::Value softBits = rewriter.create<mlir::arith::OrIOp>(loc, magnitudeBits, sign64);
    const mlir::Value soft = lane.bitcast(softBits, DataType::INT64, DataType::DOUBLE);

    // Select the computed bits only for the zero/subnormal class; the
    // original ExtF result stands for every normal, infinity and NaN.
    //
    // matchAndRewrite positions the rewriter BEFORE the matched op, but the
    // select reads op.getResult(), which is defined AT the ExtF: creating the
    // select at the default point puts the use before the def
    // (proc-12010: "%190 = arith.select(%180, %189, %191) ... operand #2 does
    // not dominate this use", emitted from the lgamma gate probe). The
    // intermediates above depend only on op's INPUT, so they are valid before
    // the ExtF; only the select must be inserted after it. The original ExtF
    // stays alive as the select's false operand, so replaceOpWithNewOp is
    // also wrong here (proc-12009 self-use cycle): rewire every other use
    // explicitly and mark the ExtF handled so the greedy driver cannot
    // re-match it.
    mlir::OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointAfter(op);
    auto select = rewriter.create<mlir::arith::SelectOp>(loc, isSubnormalOrZero, soft, op.getResult());

    // NaN class: OpFConvert preserves the value class but not the payload, and
    // this driver's payload mangling turns native's canonical quiet NaN into
    // 0x7FFFFFFFFFFFE000 (proc-12012/12014, BF16->DOUBLE element 9). Native's
    // static_cast produces the canonical quiet f64 NaN with the operand's
    // sign, so the legalization computes it on the bits too: exponent all
    // ones AND mantissa nonzero -> sign | 0x7FF8_0000_0000_0000.
    const mlir::Value allOnesExp = lane.constant(static_cast<double>(0x7f800000u), DataType::INT32);
    const mlir::Value isInfOrNan =
        rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, exponentField, allOnesExp);
    const mlir::Value mantissaNonzero = rewriter.create<mlir::arith::CmpIOp>(
        loc, mlir::arith::CmpIPredicate::ne, fraction32, zeroI32);
    const mlir::Value isNaN =
        rewriter.create<mlir::arith::AndIOp>(loc, isInfOrNan, mantissaNonzero);
    // Canonical quiet f64 NaN: 0x7FF8_0000_0000_0000, OR the operand's sign,
    // then bitcast the i64 bits to f64 (the select arms must be f64).
    auto canonicalNanBits = rewriter.create<mlir::arith::ConstantOp>(
        loc, lane.typeOf(DataType::INT64),
        rewriter.getIntegerAttr(lane.typeOf(DataType::INT64), 0x7FF8000000000000LL));
    const mlir::Value canonicalNanBitsSigned =
        rewriter.create<mlir::arith::OrIOp>(loc, canonicalNanBits, sign64);
    const mlir::Value canonicalNan =
        lane.bitcast(canonicalNanBitsSigned, DataType::INT64, DataType::DOUBLE);
    auto nanSelect = rewriter.create<mlir::arith::SelectOp>(loc, isNaN, canonicalNan, select.getResult());

    mlir::Value widened = nanSelect.getResult();
    // Both mutations go through the rewriter (PatternRewriter: "should be used to perform all necessary IR
    // mutations within a rewrite pattern", mlir/IR/PatternMatch.h), so the greedy driver is told which operations
    // changed. The selects keep reading the original result.
    rewriter.modifyOpInPlace(op, [&] { op->setAttr(kWidenHandled, rewriter.getUnitAttr()); });
    rewriter.replaceUsesWithIf(op.getResult(), widened, [&](mlir::OpOperand& use) {
      return use.getOwner() != select.getOperation() && use.getOwner() != nanSelect.getOperation();
    });
    return mlir::success();
  }
};

// ── Subnormal-result narrow (TruncF), one pattern for every float pair ───────
// (MlirSubnormalNarrow.h.) A binary interchange layout: the integer type the
// bits are reinterpreted through, the width, the explicit mantissa bits, the
// exponent bias and the positive canonical quiet NaN.
struct NarrowFloatLayout {
  DataType floatType = DataType::FLOAT32;
  DataType bitsType = DataType::UINT32;
  unsigned width = 32;
  unsigned mantissaBits = 23;
  unsigned bias = 127;
  uint64_t canonicalQuietNan = 0x7fc00000ull;
};

NarrowFloatLayout narrowFloatLayoutOf(DataType type) {
  if (type == DataType::HALF) return NarrowFloatLayout{DataType::HALF, DataType::UINT16, 16, 10, 15, 0x7e00ull};
  if (type == DataType::FLOAT32)
    return NarrowFloatLayout{DataType::FLOAT32, DataType::UINT32, 32, 23, 127, 0x7fc00000ull};
  if (type == DataType::DOUBLE)
    return NarrowFloatLayout{DataType::DOUBLE, DataType::UINT64, 64, 52, 1023, 0x7ff8000000000000ull};
  conversion_detail::throwConversion("addSubnormalResultNarrowPattern: not a HALF / FLOAT32 / DOUBLE format");
  return NarrowFloatLayout{};
}

bool isScalarFloatOf(mlir::Type type, const NarrowFloatLayout& layout) {
  if (!mlir::isa<mlir::FloatType>(type)) return false;
  if (layout.floatType == DataType::HALF) return type.isF16();
  if (layout.floatType == DataType::FLOAT32) return type.isF32();
  return type.isF64();
}

// For a TruncF from layout S to the narrower layout D, every operand whose
// magnitude is below D's smallest normal 2^(1 - biasD) -- source exponent
// field below (biasS + 1 - biasD), decided on the raw bits, never a float
// compare -- has an exact D result that is zero or subnormal: q * 2^(1 - biasD
// - mD) for an integer q in [0, 2^mD]. The operand is significand * 2^(Eeff -
// biasS - mS), with significand = mantissa | the implicit bit (absent for a
// source subnormal, whose Eeff is 1), so
//   q = round_nearest_even(significand >> shift),  shift = K - Eeff,
//   K = (biasS + mS) - (biasD + mD) + 1.
// Inside the class shift >= mS - mD + 1 >= 1, so q < 2^mD before rounding; a
// round-up carry to 2^mD is exactly D's smallest normal's bit pattern, so
// sign | q needs no special case. shift is clamped to mS + 2 (the significand
// is then below half of D's smallest subnormal: q = 0, guard = 0) and to at
// least 1; outside the class (where K - Eeff may wrap) the computed bits are
// well defined and discarded by the select. f32 -> f16: K = 126, x = 2^-15
// (Eeff 112) gives shift 14, q = 2^23 >> 14 = 0x200. f64 -> f32: K = 926,
// x = 2^-149 (Eeff 874) gives shift 52, q = 1; the tie 2^-150 gives q = 0.
struct SubnormalResultNarrowPattern final : public mlir::OpRewritePattern<mlir::arith::TruncFOp> {
  SubnormalResultNarrowPattern(mlir::MLIRContext* context, NarrowFloatLayout from, NarrowFloatLayout to,
                               bool canonicalizeNan)
      : mlir::OpRewritePattern<mlir::arith::TruncFOp>(context),
        from_(from),
        to_(to),
        canonicalizeNan_(canonicalizeNan) {}

  mlir::LogicalResult matchAndRewrite(mlir::arith::TruncFOp op, mlir::PatternRewriter& rewriter) const override {
    if (!isScalarFloatOf(op.getOperand().getType(), from_) || !isScalarFloatOf(op.getType(), to_))
      return mlir::failure();
    // Checked before any op is created (see FloatWidenF32SubnormalPattern).
    constexpr llvm::StringLiteral kNarrowHandled = "nd4j.subnormal_result_narrow_handled";
    if (op->hasAttr(kNarrowHandled)) return mlir::failure();

    const mlir::Location loc = op.getLoc();
    kernelspec::MlirConversionLane lane{rewriter, loc, op.getType()};
    const DataType bitsType = from_.bitsType;
    const auto k = [&](uint64_t value) { return lane.bitsConstant(value, bitsType); };
    const auto cmp = [&](mlir::arith::CmpIPredicate predicate, mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::CmpIOp>(loc, predicate, a, b);
    };
    const auto select = [&](mlir::Value condition, mlir::Value a, mlir::Value b) -> mlir::Value {
      return rewriter.create<mlir::arith::SelectOp>(loc, condition, a, b);
    };
    const unsigned mS = from_.mantissaBits;
    const uint64_t signMask = uint64_t{1} << (from_.width - 1);
    const uint64_t hidden = uint64_t{1} << mS;
    const uint64_t exponentMask = (signMask - 1) ^ (hidden - 1);

    // Field extraction on the operand's exact bits (built before op: they
    // read only its operand).
    const mlir::Value raw = lane.bitcast(op.getOperand(), from_.floatType, bitsType);
    const mlir::Value magnitude = rewriter.create<mlir::arith::AndIOp>(loc, raw, k(signMask - 1));
    const mlir::Value sign = rewriter.create<mlir::arith::AndIOp>(loc, raw, k(signMask));
    const mlir::Value exponent = rewriter.create<mlir::arith::ShRUIOp>(loc, magnitude, k(mS));
    const mlir::Value mantissa = rewriter.create<mlir::arith::AndIOp>(loc, raw, k(hidden - 1));
    const mlir::Value narrowSign = rewriter.create<mlir::arith::ShRUIOp>(loc, sign, k(from_.width - to_.width));

    const uint64_t narrowMinNormalField = static_cast<uint64_t>(from_.bias) + 1 - to_.bias;
    const mlir::Value belowNarrowNormal =
        cmp(mlir::arith::CmpIPredicate::ult, magnitude, k(narrowMinNormalField << mS));

    const mlir::Value sourceSubnormal = cmp(mlir::arith::CmpIPredicate::eq, exponent, k(0));
    const mlir::Value significand =
        rewriter.create<mlir::arith::OrIOp>(loc, mantissa, select(sourceSubnormal, k(0), k(hidden)));
    const mlir::Value effectiveExponent = select(sourceSubnormal, k(1), exponent);
    const uint64_t shiftBase = static_cast<uint64_t>(from_.bias) + mS + 1 - to_.bias - to_.mantissaBits;
    const mlir::Value unclamped = rewriter.create<mlir::arith::SubIOp>(loc, k(shiftBase), effectiveExponent);
    const mlir::Value shiftHigh = rewriter.create<mlir::arith::MinUIOp>(loc, unclamped, k(mS + 2));
    const mlir::Value shift = rewriter.create<mlir::arith::MaxUIOp>(loc, shiftHigh, k(1));
    const mlir::Value shiftBelow = rewriter.create<mlir::arith::SubIOp>(loc, shift, k(1));

    // Round to nearest even on integer bits; every factor of the decision is i1.
    const mlir::Value kept = rewriter.create<mlir::arith::ShRUIOp>(loc, significand, shift);
    const mlir::Value guardBit = rewriter.create<mlir::arith::AndIOp>(
        loc, rewriter.create<mlir::arith::ShRUIOp>(loc, significand, shiftBelow), k(1));
    const mlir::Value stickyMask =
        rewriter.create<mlir::arith::SubIOp>(loc, rewriter.create<mlir::arith::ShLIOp>(loc, k(1), shiftBelow), k(1));
    const mlir::Value sticky = cmp(mlir::arith::CmpIPredicate::ne,
                                   rewriter.create<mlir::arith::AndIOp>(loc, significand, stickyMask), k(0));
    const mlir::Value keptOdd =
        cmp(mlir::arith::CmpIPredicate::ne, rewriter.create<mlir::arith::AndIOp>(loc, kept, k(1)), k(0));
    const mlir::Value guard = cmp(mlir::arith::CmpIPredicate::ne, guardBit, k(0));
    const mlir::Value roundUp =
        rewriter.create<mlir::arith::AndIOp>(loc, guard, rewriter.create<mlir::arith::OrIOp>(loc, sticky, keptOdd));
    const mlir::Value rounded = rewriter.create<mlir::arith::AddIOp>(
        loc, kept, rewriter.create<mlir::arith::ExtUIOp>(loc, lane.typeOf(bitsType), roundUp));

    // Assemble in the source width, truncate to the narrow width, reinterpret.
    const auto narrowBits = [&](mlir::Value wide) {
      const mlir::Value truncated = rewriter.create<mlir::arith::TruncIOp>(loc, lane.typeOf(to_.bitsType), wide);
      return lane.bitcast(truncated, to_.bitsType, to_.floatType);
    };
    const mlir::Value subnormal = narrowBits(rewriter.create<mlir::arith::OrIOp>(loc, narrowSign, rounded));
    mlir::Value isNan;
    mlir::Value canonicalNan;
    if (canonicalizeNan_) {
      isNan = cmp(mlir::arith::CmpIPredicate::ugt, magnitude, k(exponentMask));
      canonicalNan = narrowBits(rewriter.create<mlir::arith::OrIOp>(loc, narrowSign, k(to_.canonicalQuietNan)));
    }

    // The selects read op.getResult(), so they go after op (proc-12010); op
    // stays alive as the fall-through arm and is marked handled (proc-12009).
    mlir::OpBuilder::InsertionGuard insertion(rewriter);
    rewriter.setInsertionPointAfter(op);
    auto subnormalSelect = rewriter.create<mlir::arith::SelectOp>(loc, belowNarrowNormal, subnormal, op.getResult());
    mlir::Value narrowed = subnormalSelect.getResult();
    // A NaN magnitude is above the exponent mask, never below the narrow
    // normal threshold, so the two classes are disjoint.
    if (canonicalizeNan_) narrowed = select(isNan, canonicalNan, narrowed);

    rewriter.modifyOpInPlace(op, [&] { op->setAttr(kNarrowHandled, rewriter.getUnitAttr()); });
    rewriter.replaceUsesWithIf(op.getResult(), narrowed,
                               [&](mlir::OpOperand& use) { return use.getOwner() != subnormalSelect.getOperation(); });
    return mlir::success();
  }

 private:
  NarrowFloatLayout from_;
  NarrowFloatLayout to_;
  bool canonicalizeNan_;
};

// Bounds of the pass's greedy rewrite (mlir::GreedyRewriteConfig). The library default is 10 iterations and an
// unlimited rewrite count per iteration, so a rewrite that never terminates would spin inside one iteration. This
// pass reaches its fixed point in two iterations (rewrite, then confirm nothing is left); the iteration limit leaves a
// wide margin over that, and runOnOperation derives the rewrite budget from the module it runs on.
constexpr int64_t kGreedyMaxIterations = 16;
constexpr int64_t kGreedyRewriteBudgetSlack = 64;

struct FloatWidenF32SubnormalPass
    : public mlir::PassWrapper<FloatWidenF32SubnormalPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FloatWidenF32SubnormalPass)

  llvm::StringRef getArgument() const override { return "f32-f64-subnormal-widen"; }
  llvm::StringRef getDescription() const override {
    return "Legalize f32 <-> f64 conversion on devices whose float controls do not preserve binary32 subnormals: "
           "rewrite the zero/subnormal ExtF class into an exact bits-based f64 computation (fraction * 2^-149, "
           "sign OR) and the zero/subnormal-result TruncF class into integer round-to-nearest-even on the operand "
           "bits, keeping the original conversion for every other operand";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::MLIRContext* context = &getContext();
    mlir::RewritePatternSet patterns(context);
    patterns.add<FloatWidenF32SubnormalPattern>(context);
    // The f64 -> f32 leg's NaN keeps the original TruncF result (no canonicalization was ever applied to it).
    addSubnormalResultNarrowPattern(patterns, DataType::DOUBLE, DataType::FLOAT32, false);

    // Each pattern consumes one ExtF / TruncF that carries no marker and creates none, so a run that terminates
    // applies at most one rewrite per operation of the module in an iteration. The budget doubles that (plus a constant for a tiny
    // module): only a rewrite that does not terminate can exhaust it.
    int64_t operations = 0;
    module.walk([&](mlir::Operation*) { ++operations; });
    mlir::GreedyRewriteConfig config;
    config.setMaxIterations(kGreedyMaxIterations);
    config.setMaxNumRewrites(2 * operations + kGreedyRewriteBudgetSlack);
    if (mlir::failed(mlir::applyPatternsGreedily(module.getOperation(), std::move(patterns), config))) {
      module.emitError() << getArgument() << ": the greedy rewrite did not reach a fixed point within "
                         << config.getMaxIterations() << " iterations of at most " << config.getMaxNumRewrites()
                         << " rewrites";
      signalPassFailure();
    }
  }
};

}  // namespace

void addSubnormalResultNarrowPattern(mlir::RewritePatternSet& patterns, DataType from, DataType to,
                                     bool canonicalizeNan) {
  const NarrowFloatLayout source = narrowFloatLayoutOf(from);
  const NarrowFloatLayout target = narrowFloatLayoutOf(to);
  if (target.width >= source.width)
    conversion_detail::throwConversion("addSubnormalResultNarrowPattern: the pair does not narrow");
  patterns.add<SubnormalResultNarrowPattern>(patterns.getContext(), source, target, canonicalizeNan);
}

std::unique_ptr<mlir::Pass> createF32F64SubnormalWidenPass() {
  return std::make_unique<FloatWidenF32SubnormalPass>();
}

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_MLIR
