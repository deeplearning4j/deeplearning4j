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
// Shared HALF <-> FLOAT32 subnormal / NaN legalization (the FConvert pair the
// Vulkan admission decline names): on a device whose float controls do not
// preserve binary16 subnormals, SPIR-V's OpFConvert for the f16 <-> f32 legs
// may flush a subnormal operand or result, which loses the exact value
// native's plain static_cast keeps. This file owns the shared MLIR
// legalization -- two patterns over the same arith IR, no per-op or
// per-backend formula -- that rewrites exactly the lossy classes:
//
// f16 -> f32 (ExtFOp), three classes:
//   raw16      = bitcast f16 -> i16, zero-extended to i32
//   exponent16 = raw32 & 0x7c00
//   (1) exponent16 == 0 (zero / subnormal): the 10 mantissa bits are an
//       integer exact in binary32; UIToFP(mantissa, f32) * 2^-24 is the
//       subnormal's exact value (smallest nonzero half subnormal 2^-24 is
//       2^103 times the smallest normal 2^-126, so the result is always a
//       NORMAL f32 and this leg never touches an f32 denorm rule). Zero stays
//       zero; the sign OR on the computed bits keeps -0 as -0.
//   (2) exponent16 == 0x7c00 AND mantissa != 0 (NaN): the one canonical f32
//       NaN 0x7fffffff, sign and payload discarded (halfWidenedNanBits,
//       ADR-0154), as CUDA's cvt.f32.f16 and native's cpu_ihalf2float give;
//       the hardware ExtF result is kept for the payload-free Inf class.
//   (3) everything else (normal, infinity): the original ExtF result stands.
//
// f32 -> f16 (TruncFOp), three classes:
//   raw32 = bitcast f32 -> i32
//   (1) exponent32 == 0xff AND mantissa != 0 (NaN): bitcast the canonical
//       quiet f16 NaN 0x7e00 OR the operand's sign. Native's static_cast into
//       f16 produces a quiet f16 NaN; TruncF's result is kept for Inf.
//   (2) |x| below f16's smallest normal 2^-14 (f32 exponent field < 113):
//       the result is zero or subnormal, and its exact f16 bits are computed
//       on the integer bits -- the significand (implicit bit included) shifted
//       right by the exponent-derived amount, rounded to nearest even, and
//       assembled as sign16 | mantissa10. This is the shared
//       SubnormalResultNarrowPattern (MlirSubnormalNarrow.h), the same one
//       the f64 -> f32 leg uses.
//   (3) everything else (normal result, infinity): the original TruncF
//       result stands.
//
// Every class boundary is decided on the OPERAND's raw exponent field, never
// a float compare: the arithmetic on subnormal inputs would itself flush.
//
// The pass is selected by the RAW device float-controls capability (bit 0 of
// the queried denormPreserveMask: shaderDenormPreserveFloat16), never by a
// profile flag: where the device does preserve binary16 subnormals the
// original OpFConvert legs are exact and the pass is a no-op by construction.
// The pipeline inserts it alongside the f32 -> f64 legalization (after the
// Stage-1 lowerings / BF16 software lowering and cleanup, BEFORE GPU
// outlining / GPUToSPIRV), so the rewrite happens on the same arith-dialect
// IR every other conversion legalization runs on, before the SPIR-V target
// ever sees an f16 <-> f32 FConvert whose operand or result could be
// subnormal.
//
// The patterns are written through kernelspec::MlirConversionLane
// (ConversionCompositionsMlir.h) -- typeOf/bitcast/constant/bitsConstant and
// the scalar or statically-shaped tensor handling the lane already
// centralizes (ADR-0154) -- so Triton, Vulkan and any future arith-dialect
// lane share this one legalization instead of per-backend copies. No dtype
// support is narrowed: only the (F16 <-> F32) pair is rewritten, and only its
// lossy classes.

#include <config.h>

#if defined(HAVE_MLIR) && HAVE_MLIR

// MLIR-dependent includes live inside the guard: backends that compile no
// MLIR (tpu, zluda-miopen databases) have no mlir/ headers on their include
// path, and the kernelspec headers below pull them transitively.
#include <graph/kernelspec/ConversionCompositionsMlir.h>
#include <graph/kernelspec/ElementTypeMlir.h>
#include <graph/kernelspec/MlirHalfWiden.h>
#include <graph/kernelspec/MlirSubnormalNarrow.h>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Pass/Pass.h"

#include <cstdint>

namespace sd {
namespace kernelspec {
namespace {

constexpr llvm::StringLiteral kHalfWidenHandled = "nd4j.f16_f32_widen_handled";

// ── f16 -> f32 widen ──────────────────────────────────────────────────────────

struct HalfWidenF16SubnormalPattern final : public mlir::OpRewritePattern<mlir::arith::ExtFOp> {
  using mlir::OpRewritePattern<mlir::arith::ExtFOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::arith::ExtFOp op, mlir::PatternRewriter& rewriter) const override {
    // Only the f16 -> f32 widen; every other float pair keeps its lowering.
    auto source = op.getOperand().getType();
    auto result = op.getType();
    if (!mlir::isa<mlir::FloatType>(source) || !mlir::isa<mlir::FloatType>(result)) return mlir::failure();
    if (!source.isF16() || !result.isF32()) return mlir::failure();
    if (op->hasAttr(kHalfWidenHandled)) return mlir::failure();

    mlir::Location loc = op.getLoc();
    kernelspec::MlirConversionLane lane{rewriter, loc, result};

    // raw32: the operand's exact 16 bits, zero-extended into an i32. The
    // bitcast yields i16 (the operand shape); the zero extension moves it to
    // the i32 working shape without sign extension.
    const mlir::Value raw16 = lane.bitcast(op.getOperand(), DataType::HALF, DataType::UINT16);
    const mlir::Value raw32 = rewriter.create<mlir::arith::ExtUIOp>(loc, lane.typeOf(DataType::UINT32), raw16);

    // Class fields on the raw bits.
    const mlir::Value exponentMask = lane.constant(static_cast<double>(0x7c00u), DataType::UINT32);
    const mlir::Value mantissaMask = lane.constant(static_cast<double>(0x03ffu), DataType::UINT32);
    const mlir::Value signMask = lane.constant(static_cast<double>(0x8000u), DataType::UINT32);
    const mlir::Value exponentField = rewriter.create<mlir::arith::AndIOp>(loc, raw32, exponentMask);
    const mlir::Value mantissaField = rewriter.create<mlir::arith::AndIOp>(loc, raw32, mantissaMask);
    const mlir::Value signField = rewriter.create<mlir::arith::AndIOp>(loc, raw32, signMask);
    const mlir::Value zeroU32 = lane.constant(0.0, DataType::UINT32);

    // (1) zero / subnormal: exponent16 == 0.
    const mlir::Value isSubnormalOrZero =
        rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, exponentField, zeroU32);

    // magnitude = mantissa * 2^-24 in f32: the 10 mantissa bits are an
    // integer exact in binary32, and the product with the exact power of two
    // 2^-24 is exactly the half subnormal's value. Zero stays zero; every
    // nonzero subnormal lands in f32's NORMAL range (the smallest, 2^-24, is
    // 2^103 times the smallest normal 2^-126), so no f32 denorm rule is ever
    // involved in this leg.
    const mlir::Value mantissa32 =
        rewriter.create<mlir::arith::SIToFPOp>(loc, lane.typeOf(DataType::FLOAT32), mantissaField);
    const mlir::Value scale = lane.constant(0x1p-24, DataType::FLOAT32);
    const mlir::Value magnitude = rewriter.create<mlir::arith::MulFOp>(loc, mantissa32, scale);
    // sign: the operand's top bit moved to the f32 sign position (bit 31).
    // The sign field is 0x8000; shifting it 16 places puts it at 0x8000_0000.
    const mlir::Value sixteen = lane.constant(16.0, DataType::UINT32);
    const mlir::Value signBits32 = rewriter.create<mlir::arith::ShLIOp>(loc, signField, sixteen);
    // soft = f32 whose bits are magnitude's OR the sign bit. The magnitude is
    // zero or a positive normal (never NaN/Inf), so the OR flips exactly the
    // sign; a set sign over a zero magnitude yields -0 (signed zero kept).
    const mlir::Value magnitudeBits = lane.bitcast(magnitude, DataType::FLOAT32, DataType::UINT32);
    const mlir::Value softBits = rewriter.create<mlir::arith::OrIOp>(loc, magnitudeBits, signBits32);
    const mlir::Value soft = lane.bitcast(softBits, DataType::UINT32, DataType::FLOAT32);

    // matchAndRewrite positions the rewriter BEFORE the matched op, but the
    // selects read op.getResult(), which is defined AT the ExtF: creating a
    // select at the default point puts the use before the def (the same
    // dominance constraint MlirFloatWiden's pattern documents for proc-12010).
    // The intermediates above depend only on op's INPUT, so they are valid
    // before the ExtF; only the selects must be inserted after it. The
    // original ExtF stays alive as a select arm, so every other use is
    // rewired explicitly below and the marker attr keeps the greedy driver
    // from re-matching (proc-12009 self-use cycle).
    mlir::OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointAfter(op);
    auto select = rewriter.create<mlir::arith::SelectOp>(loc, isSubnormalOrZero, soft, op.getResult());

    // (2) NaN: exponent all ones AND mantissa nonzero. Every half NaN widens
    // to the one canonical f32 NaN, sign and payload discarded
    // (kernelspec::halfWidenedNanBits, ADR-0154): the bits CUDA's
    // cvt.f32.f16 and native's cpu_ihalf2float produce.
    const mlir::Value allOnesExp = lane.constant(static_cast<double>(0x7c00u), DataType::UINT32);
    const mlir::Value isInfOrNan =
        rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, exponentField, allOnesExp);
    const mlir::Value mantissaNonzero =
        rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, mantissaField, zeroU32);
    const mlir::Value isNaN = rewriter.create<mlir::arith::AndIOp>(loc, isInfOrNan, mantissaNonzero);
    const mlir::Value canonicalNan = lane.bitcast(
        lane.bitsConstant(halfWidenedNanBits(DataType::FLOAT32), DataType::UINT32), DataType::UINT32, DataType::FLOAT32);
    auto nanSelect = rewriter.create<mlir::arith::SelectOp>(loc, isNaN, canonicalNan, select.getResult());

    mlir::Value widened = nanSelect.getResult();
    // Both mutations go through the rewriter (PatternRewriter: "should be used to perform all necessary IR
    // mutations within a rewrite pattern", mlir/IR/PatternMatch.h), so the greedy driver is told which operations
    // changed. The selects keep reading the original result.
    rewriter.modifyOpInPlace(op, [&] { op->setAttr(kHalfWidenHandled, rewriter.getUnitAttr()); });
    rewriter.replaceUsesWithIf(op.getResult(), widened, [&](mlir::OpOperand& use) {
      return use.getOwner() != select.getOperation() && use.getOwner() != nanSelect.getOperation();
    });
    return mlir::success();
  }
};

// ── f32 -> f16 narrow ─────────────────────────────────────────────────────────
// The shared subnormal-result narrow (MlirSubnormalNarrow.h, registered in
// runOnOperation with NaN canonicalization). The pattern this file carried
// before selected the class with 0x7b00000 where 2^-14's f32 exponent field is
// 113 << 23 = 0x38800000 -- so it rewrote |x| < 2^-112 (whose f16 result is
// +-0) into mantissa >> 13 -- and shifted the mantissa without its implicit
// bit (2^-15 became 0, not 0x200).

// Bounds of the pass's greedy rewrite (mlir::GreedyRewriteConfig). The library default is 10 iterations and an
// unlimited rewrite count per iteration, so a rewrite that never terminates would spin inside one iteration. This
// pass reaches its fixed point in two iterations (rewrite, then confirm nothing is left); the iteration limit leaves a
// wide margin over that, and runOnOperation derives the rewrite budget from the module it runs on.
constexpr int64_t kGreedyMaxIterations = 16;
constexpr int64_t kGreedyRewriteBudgetSlack = 64;

struct HalfF32SubnormalWidenPass
    : public mlir::PassWrapper<HalfF32SubnormalWidenPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(HalfF32SubnormalWidenPass)

  llvm::StringRef getArgument() const override { return "f16-f32-subnormal-widen"; }
  llvm::StringRef getDescription() const override {
    return "Legalize HALF <-> FLOAT32 conversion on devices whose float controls do not preserve binary16 subnormals: "
           "rewrite the subnormal ExtF class into an exact bits-based f32 computation (mantissa * 2^-24, sign OR), "
           "the NaN classes into canonical quiet NaNs, and the subnormal-result TruncF class into integer "
           "round-to-nearest-even on the operand bits, keeping the original conversion for every other operand";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::MLIRContext* context = &getContext();
    mlir::RewritePatternSet patterns(context);
    patterns.add<HalfWidenF16SubnormalPattern>(context);
    addSubnormalResultNarrowPattern(patterns, DataType::FLOAT32, DataType::HALF, true);

    // Each pattern consumes one f16 <-> f32 conversion that carries no marker and creates none (it builds integer
    // arithmetic, comparisons, selects, bit casts and an integer-to-float conversion), so a run that terminates
    // applies at most one rewrite per operation of the module in an iteration. The budget doubles that (plus a
    // constant for a tiny module): only a rewrite that does not terminate can exhaust it.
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

// ── HALF as its UINT16 code (TypeLegalization::FP16_WIDEN_NARROW) ─────────────────────────────────────────────
// A module the f16 storage pass (mlir/passes/BFloat16Storage.h, NarrowFloat::F16) has run on holds every f16 value as its
// raw 16 bits, because the target has no f16 type or f16 storage (a Vulkan device without shaderFloat16 /
// storageBuffer16BitAccess). There is then no hardware conversion to lean on, and none to legalize: every f16 -> f32
// widening and f32 -> f16 narrowing that remains is the CENTRAL conversion of ConversionCompositions.h
// (composeHalfBitsToFloat / composeFloatToHalfBits) over this lane's MlirConversionLane -- types/float16.h's
// cpu_ihalf2float and cpu_float2ihalf_rn bit for bit, subnormals, infinities and the canonical NaN included, whatever the
// device's float controls. The two patterns below do nothing else.

struct HalfBitsWidenPattern final : public mlir::OpRewritePattern<mlir::arith::ExtFOp> {
  using mlir::OpRewritePattern<mlir::arith::ExtFOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::arith::ExtFOp op, mlir::PatternRewriter& rewriter) const override {
    // Only the f16 -> f32 widening; a wider target goes through f32 first (the storage pass splits it).
    if (!mlir::getElementTypeOrSelf(op.getIn().getType()).isF16() ||
        !mlir::getElementTypeOrSelf(op.getType()).isF32())
      return mlir::failure();
    kernelspec::MlirConversionLane lane{rewriter, op.getLoc(), op.getType()};
    const mlir::Value code = lane.bitcast(op.getIn(), DataType::HALF, DataType::UINT16);
    rewriter.replaceOp(op, composeHalfBitsToFloat(lane, code));
    return mlir::success();
  }
};

struct HalfBitsNarrowPattern final : public mlir::OpRewritePattern<mlir::arith::TruncFOp> {
  using mlir::OpRewritePattern<mlir::arith::TruncFOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::arith::TruncFOp op, mlir::PatternRewriter& rewriter) const override {
    // Only the f32 -> f16 narrowing, in the one rounding the composition is: to nearest even (the op's default).
    if (!mlir::getElementTypeOrSelf(op.getIn().getType()).isF32() ||
        !mlir::getElementTypeOrSelf(op.getType()).isF16())
      return mlir::failure();
    if (op.getRoundingmode().has_value() && *op.getRoundingmode() != mlir::arith::RoundingMode::to_nearest_even)
      return mlir::failure();
    kernelspec::MlirConversionLane lane{rewriter, op.getLoc(), op.getIn().getType()};
    const mlir::Value code = composeFloatToHalfBits(lane, op.getIn());
    rewriter.replaceOpWithNewOp<mlir::arith::BitcastOp>(op, op.getType(), code);
    return mlir::success();
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createF16F32SubnormalWidenPass() {
  return std::make_unique<HalfF32SubnormalWidenPass>();
}

void populateHalfBitsConversionPatterns(mlir::RewritePatternSet& patterns) {
  patterns.add<HalfBitsWidenPattern>(patterns.getContext());
  patterns.add<HalfBitsNarrowPattern>(patterns.getContext());
}

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_MLIR
