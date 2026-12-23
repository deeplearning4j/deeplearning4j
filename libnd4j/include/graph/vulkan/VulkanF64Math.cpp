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
// Math operations that MLIR's MathToSPIRV conversion cannot lower for a Vulkan (Shader) target.
//
// GLSL.std.450, the extended instruction set MathToSPIRV targets for Vulkan, defines Exp, Log, Pow, Sin, Cos, Tanh,
// Cosh and Atan for 16- and 32-bit floats only, while the emitter catalogue admits DOUBLE wherever the device has
// shaderFloat64: such a kernel failed SPIR-V verification. MathToSPIRV registers no GLSL pattern for math.erf (its
// only one, CLErf, needs the OpenCL Kernel capability and is rejected for a Shader target), none for math.erfc, and
// none for math.trunc, so those fail GPUToSPIRV's full conversion for every float type. The pass below rewrites them
// into arithmetic that SPIR-V does define (add, multiply, divide, fused multiply-add, comparisons, selects,
// floor/ceil/round and, for the powers of two, integer bit manipulation), before MathToSPIRV runs:
//
//   f64 exp, log, log1p, powf, sin, cos, tanh, cosh,  fdlibm algorithms (e_exp.c, e_log.c, s_log1p.c, s_sin.c,
//   atan                                              s_cos.c, k_sin.c, k_cos.c, s_atan.c, s_expm1.c, s_tanh.c,
//                                                     e_cosh.c) as KernelExprMath's shared compositions and
//                                                     templates, the ones every other lane instantiates
//   f64 erf, erfc                                     fdlibm s_erf.c
//   f32 erf, erfc (f16 computes in f32)               fdlibm s_erff.c through kernelspec::emitErfF32
//                                                     (both widths: KernelExprMath's errorFunctionGraph)
//   f16/f32/f64 trunc                                 select(x < 0, ceil(x), floor(x))
//
// Every other math operation on f64 that GLSL.std.450 has no 64-bit form for is reported by name here, instead of
// failing inside the SPIR-V verifier after outlining.
//
// Accuracy, measured against 113-bit references over the whole range of each function: exp, log, atan, erf within
// 1 ulp; erfc, expm1 within 2; tanh, cosh within 3; powf within 1.5 ulp for |y| <= 100 and within about |y| / 100
// ulp beyond (10 ulp at |y| = 1000), because the logarithm, its product with y and the exponential all carry two
// parts (a plain exp(y log|x|) is |y log|x|| 2^-53 off) and the logarithm is good to 1.4e-18 absolute (the f32 erf
// and erfc are documented with emitErfF32 in SpirvNumericPrimitives.h). sin and cos on a device with Int64 are fdlibm's over
// every finite argument: the reduced argument is carried as a double word, from a Cody-Waite reduction below 2^20
// pi/2 and from a Payne-Hanek reduction against 1152 bits of 2/pi beyond, and the k_sin.c / k_cos.c kernels take
// both parts (VulkanF64MathExpansionTest holds them to 2 ulp of StrictMath at every binary64 exponent). Without Int64
// they are within 2.6 ulp up to 2^46 (up to three rounded steps in a four-part pi/2 reduction) and NaN beyond.
//
// Contracts that follow from the instruction set:
//  * Fma is GLSL.std.450 Fma, whose precision Vulkan states as "inherited from FMul followed by FAdd", so it is not
//    required to be fused. Every f64-capable GPU executes a fused one, and three things rely on it: the four-part
//    pi/2 reduction of sin and cos without Int64 (within 2.6 ulp for |x| up to 2^46 with a fused Fma, only up to
//    about 2^22 with an unfused one, where the products n pi/2 are no longer exact), the error term of the final
//    product by pi/2 in the Payne-Hanek reduction (unfused, about one more ulp beyond 2^20 pi/2), and the exact error
//    terms of the double-double products in powf (unfused, powf is back to the plain |y log|x|| 2^-53 accuracy). The
//    Cody-Waite reduction with Int64 is exact without it, and the other functions are insensitive to the difference.
//  * The exponent of log and the special-value classification of log, log1p and powf are read from the IEEE bit
//    pattern, which needs Int64 for f64. A device with Float64 but without Int64 instantiates the templates'
//    ...WithoutIntegers forms, which compute the same quantities with exact f64 arithmetic (a ladder over the binary
//    digits of the exponent) and float compares, sin and cos excepted (above); the module's spirv.target_env says
//    which applies. exp builds its powers of two without bitcasts on every device.
//  * Infinities and NaNs follow the device's float behavior (Vulkan only guarantees them with
//    SignedZeroInfNanPreserve); the expansions produce the C99 values for every special argument.
//
#include <config.h>
#include <graph/vulkan/VulkanOpLowerings.h>

// The Level Zero chip (ADR-0160, ADR-0184) compiles this translation unit too: a tier without hardware binary64 expands
// the same f64 math into arithmetic before the one soft binary64 pass computes it exactly, in the same order Vulkan does.
#if ((defined(HAVE_VULKAN) && HAVE_VULKAN) || (defined(HAVE_LEVELZERO) && HAVE_LEVELZERO)) && defined(HAVE_MLIR) && \
    HAVE_MLIR

#include <graph/kernelspec/MlirNarrowing.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/kernelspec/SpirvNumericPrimitives.h>
#include <math/KernelMathConstants.h>
#include <graph/kernelspec/KernelExprMlirEmitter.h>

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/SPIRV/IR/TargetAndABI.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/Pass/Pass.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace sd {
namespace graph {

namespace {

// Scalar arithmetic of one float type (f16, f32 or f64) at one insertion point. int64Available tells whether the device
// has Int64, which the f64 bit manipulation needs; f32 bit manipulation uses i32, which every device has.
class MathEmitter {
 public:
  MathEmitter(mlir::OpBuilder& builder, mlir::Location location, mlir::FloatType floatType, bool hasInt64)
      : b(builder), loc(location), type(floatType), int64Available(hasInt64) {}

  // FloatType::getWidth() is not const in this MLIR; Type::isF64() is.
  bool isDouble() const { return type.isF64(); }
  bool hasBits() const { return !isDouble() || int64Available; }

  mlir::Value c(double v) { return b.create<mlir::arith::ConstantOp>(loc, type, b.getFloatAttr(type, v)); }
  mlir::Value add(mlir::Value x, mlir::Value y) { return b.create<mlir::arith::AddFOp>(loc, x, y); }
  mlir::Value sub(mlir::Value x, mlir::Value y) { return b.create<mlir::arith::SubFOp>(loc, x, y); }
  mlir::Value mul(mlir::Value x, mlir::Value y) { return b.create<mlir::arith::MulFOp>(loc, x, y); }
  mlir::Value div(mlir::Value x, mlir::Value y) { return b.create<mlir::arith::DivFOp>(loc, x, y); }
  mlir::Value neg(mlir::Value x) { return b.create<mlir::arith::NegFOp>(loc, x); }
  mlir::Value fma(mlir::Value x, mlir::Value y, mlir::Value z) { return b.create<mlir::math::FmaOp>(loc, x, y, z); }
  mlir::Value abs(mlir::Value x) { return b.create<mlir::math::AbsFOp>(loc, x); }
  mlir::Value floor(mlir::Value x) { return b.create<mlir::math::FloorOp>(loc, x); }
  mlir::Value ceil(mlir::Value x) { return b.create<mlir::math::CeilOp>(loc, x); }
  mlir::Value roundEven(mlir::Value x) { return b.create<mlir::math::RoundEvenOp>(loc, x); }

  mlir::Value cmp(mlir::arith::CmpFPredicate predicate, mlir::Value x, mlir::Value y) {
    return b.create<mlir::arith::CmpFOp>(loc, predicate, x, y);
  }
  mlir::Value lt(mlir::Value x, mlir::Value y) { return cmp(mlir::arith::CmpFPredicate::OLT, x, y); }
  mlir::Value gt(mlir::Value x, mlir::Value y) { return cmp(mlir::arith::CmpFPredicate::OGT, x, y); }
  mlir::Value ge(mlir::Value x, mlir::Value y) { return cmp(mlir::arith::CmpFPredicate::OGE, x, y); }
  mlir::Value eq(mlir::Value x, mlir::Value y) { return cmp(mlir::arith::CmpFPredicate::OEQ, x, y); }
  mlir::Value ne(mlir::Value x, mlir::Value y) { return cmp(mlir::arith::CmpFPredicate::UNE, x, y); }
  mlir::Value isNan(mlir::Value x) { return cmp(mlir::arith::CmpFPredicate::UNO, x, x); }
  mlir::Value both(mlir::Value p, mlir::Value q) { return b.create<mlir::arith::AndIOp>(loc, p, q); }
  mlir::Value either(mlir::Value p, mlir::Value q) { return b.create<mlir::arith::OrIOp>(loc, p, q); }
  mlir::Value select(mlir::Value condition, mlir::Value t, mlir::Value f) {
    return b.create<mlir::arith::SelectOp>(loc, condition, t, f);
  }

  // Integers as wide as the float: the IEEE bit pattern. Only called when hasBits().
  mlir::Type bitsType() { return b.getIntegerType(type.getWidth()); }
  mlir::Value ci(int64_t v) { return b.create<mlir::arith::ConstantOp>(loc, bitsType(), b.getIntegerAttr(bitsType(), v)); }
  mlir::Value bits(mlir::Value x) { return b.create<mlir::arith::BitcastOp>(loc, bitsType(), x); }
  mlir::Value fromBits(mlir::Value i) { return b.create<mlir::arith::BitcastOp>(loc, type, i); }
  mlir::Value toInt(mlir::Value x) { return b.create<mlir::arith::FPToSIOp>(loc, bitsType(), x); }
  mlir::Value toFloat(mlir::Value i) { return b.create<mlir::arith::SIToFPOp>(loc, type, i); }
  mlir::Value iadd(mlir::Value x, mlir::Value y) { return b.create<mlir::arith::AddIOp>(loc, x, y); }
  mlir::Value isub(mlir::Value x, mlir::Value y) { return b.create<mlir::arith::SubIOp>(loc, x, y); }
  mlir::Value iand(mlir::Value x, mlir::Value y) { return b.create<mlir::arith::AndIOp>(loc, x, y); }
  mlir::Value ior(mlir::Value x, mlir::Value y) { return b.create<mlir::arith::OrIOp>(loc, x, y); }
  mlir::Value ishl(mlir::Value x, mlir::Value y) { return b.create<mlir::arith::ShLIOp>(loc, x, y); }
  mlir::Value ishr(mlir::Value x, mlir::Value y) { return b.create<mlir::arith::ShRSIOp>(loc, x, y); }
  mlir::Value ishru(mlir::Value x, mlir::Value y) { return b.create<mlir::arith::ShRUIOp>(loc, x, y); }
  mlir::Value imul(mlir::Value x, mlir::Value y) { return b.create<mlir::arith::MulIOp>(loc, x, y); }
  mlir::Value ixor(mlir::Value x, mlir::Value y) { return b.create<mlir::arith::XOrIOp>(loc, x, y); }
  mlir::Value icmp(mlir::arith::CmpIPredicate predicate, mlir::Value x, mlir::Value y) {
    return b.create<mlir::arith::CmpIOp>(loc, predicate, x, y);
  }
  // an unsigned bit pattern, as the signed integer with the same bits
  mlir::Value cu(uint64_t v) { return ci(static_cast<int64_t>(v)); }
  mlir::Value ieq(mlir::Value x, mlir::Value y) { return icmp(mlir::arith::CmpIPredicate::eq, x, y); }
  mlir::Value iult(mlir::Value x, mlir::Value y) { return icmp(mlir::arith::CmpIPredicate::ult, x, y); }
  mlir::Value islt(mlir::Value x, mlir::Value y) { return icmp(mlir::arith::CmpIPredicate::slt, x, y); }
  mlir::Value toUnsignedFloat(mlir::Value x) { return b.create<mlir::arith::UIToFPOp>(loc, type, x); }

  // Control flow for shared templates: an scf.if, so only the taken side executes (ordinary sin/cos arguments
  // never run the Payne-Hanek table reduction).
  template <typename Near, typename Far>
  kernelspec::TrigReduction<mlir::Value> branch(mlir::Value p, Near whenTrue, Far whenFalse) {
    auto choice = b.create<mlir::scf::IfOp>(loc, mlir::TypeRange{type, type, bitsType()}, p, /*withElseRegion=*/true);
    mlir::OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(choice.thenBlock());
    const auto t = whenTrue();
    b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{t.hi, t.lo, t.n});
    b.setInsertionPointToStart(choice.elseBlock());
    const auto f = whenFalse();
    b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{f.hi, f.lo, f.n});
    return {choice.getResult(0), choice.getResult(1), choice.getResult(2)};
  }

  // The hooks KernelExprMlirEmitter.h's interpreter needs for a shared ExprGraph composition (constants, abs,
  // floor, rint, div), each forwarded to this emitter's op.
  sd::kernelspec::MlirEmitPolicy exprPolicy() {
    sd::kernelspec::MlirEmitPolicy policy;
    policy.splatFn = [this](mlir::OpBuilder&, mlir::Location, mlir::Value, double value) { return c(value); };
    policy.absFn = [this](mlir::OpBuilder&, mlir::Location, mlir::Value v) { return abs(v); };
    policy.floorFn = [this](mlir::OpBuilder&, mlir::Location, mlir::Value v) { return floor(v); };
    policy.rintFn = [this](mlir::OpBuilder&, mlir::Location, mlir::Value v) { return roundEven(v); };
    policy.divFn = [this](mlir::OpBuilder&, mlir::Location, mlir::Value x, mlir::Value y) { return div(x, y); };
    return policy;
  }

  // exp(hi + lo) for the shared pow templates: KernelExprMath.cpp's composeExpWithTailAndScale, the one exp
  // algorithm. It builds its powers of two without bitcasts, so a device without Int64 runs it unchanged.
  mlir::Value expWithTail(mlir::Value hi, mlir::Value lo) {
    kernelspec::ExprGraph graph;
    const kernelspec::Expr hiNode = graph.input(0);
    const kernelspec::Expr loNode = graph.input(1);
    graph.setRoot(kernelspec::composeExpWithTailAndScale(graph, hiNode, loNode, isDouble() ? 64 : 32, 0));
    return kernelspec::emitKernelExpr(b, loc, graph, {hi, lo}, {}, hi, exprPolicy());
  }

  mlir::OpBuilder& b;
  mlir::Location loc;
  mlir::FloatType type;
  bool int64Available;
};

// ---------------------------------------------------------------------------------------------------------------
// exp, tanh, cosh
// ---------------------------------------------------------------------------------------------------------------

// exprPolicy() wires exactly five hooks (splat/abs/floor/rint/div) and
// leaves expFn/expm1Fn null; every other node KernelExprMlirEmitter.h's
// interpreter can reach -- ADD/SUB/MUL/NEG/CMP_*/SELECT -- it emits
// directly, with no hook at all. A composition that reaches EXP, EXPM1 or
// MIN as a bare token (erfTail's EXP, reached through errorFunctionGraph
// below; composeTanhScalar's MIN/EXPM1 and composeCoshScalar's wide-width
// EXP, both reached through transcendentalFunctionGraph below --
// KernelExprMath.cpp, ADR-0141's single-source fix) therefore needs
// KernelExprMlirEmitter.h's shared preExpandForMlirPolicy() -- never a
// Vulkan-only hook that duplicates that math -- before emitKernelExpr ever
// walks the graph. composedScalar and erfComposed below each call
// preExpandForMlirPolicy()+emitKernelExpr() directly rather than through a
// local one-line forwarder, so each stays, by its own body text, an
// unambiguous direct consumer of the shared composition.

// The central ExprOp composition of a unary transcendental (KernelExprMath.cpp's transcendentalFunctionGraph),
// interpreted at width 64.
mlir::Value composedScalar(MathEmitter& m, mlir::Value x, kernelspec::ExprOp op) {
  const auto graph = kernelspec::transcendentalFunctionGraph(op, 64);
  const kernelspec::ExprGraph expanded = kernelspec::preExpandForMlirPolicy(graph, m.exprPolicy(), 64);
  return sd::kernelspec::emitKernelExpr(m.b, m.loc, expanded, {x}, {}, x, m.exprPolicy());
}

mlir::Value expF64(MathEmitter& m, mlir::Value x) {
  return composedScalar(m, x, kernelspec::ExprOp::EXP);
}

// ---------------------------------------------------------------------------------------------------------------
// log
// ---------------------------------------------------------------------------------------------------------------

// KernelExprMath.h's composeLogarithm<64> (the reduction on the IEEE bits and fdlibm e_log.c's kernel), or on a
// device without Int64 its integer-free composeLogarithmWithoutIntegers. The binary32 lowering instantiates the
// same template.
mlir::Value logF64(MathEmitter& m, mlir::Value x) {
  return m.hasBits() ? kernelspec::composeLogarithm<64>(m, x) : kernelspec::composeLogarithmWithoutIntegers(m, x);
}

// fdlibm s_log1p.c: KernelExprMath.h's composeLog1p<64> or composeLog1pWithoutIntegers.
mlir::Value log1pF64(MathEmitter& m, mlir::Value x) {
  return m.hasBits() ? kernelspec::composeLog1p<64>(m, x) : kernelspec::composeLog1pWithoutIntegers(m, x);
}

// log10 / log2: KernelExprMath.h's composeLogarithmInBase<64> (a double-double ln times 1 / ln b, rounded once), or
// composeLogarithmInBaseWithoutIntegers without Int64. The binary32 lowering instantiates the same template.
mlir::Value logBaseF64(MathEmitter& m, mlir::Value x, kernelspec::LogarithmBase base) {
  return m.hasBits() ? kernelspec::composeLogarithmInBase<64>(m, x, base)
                     : kernelspec::composeLogarithmInBaseWithoutIntegers(m, x, base);
}

// ---------------------------------------------------------------------------------------------------------------
// pow
// ---------------------------------------------------------------------------------------------------------------

// KernelExprMath.h's composeExponentiation<64>: y log|x| carried as a double-double into the one exp algorithm
// (MathEmitter::expWithTail), C99 special values decided on the bits; composeExponentiationWithoutIntegers
// without Int64.
mlir::Value powF64(MathEmitter& m, mlir::Value x, mlir::Value y) {
  return m.hasBits() ? kernelspec::composeExponentiation<64>(m, x, y)
                     : kernelspec::composeExponentiationWithoutIntegers(m, x, y);
}

// ---------------------------------------------------------------------------------------------------------------
// sin, cos
// ---------------------------------------------------------------------------------------------------------------

// KernelExprMath.h's composeSinCos<64> (Cody-Waite below 2^20 pi/2, Payne-Hanek above it under
// MathEmitter::branch's scf.if), or on a device without Int64 its integer-free composeSinCosWithoutIntegers.
mlir::Value sinCosF64(MathEmitter& m, mlir::Value x, bool cosine) {
  const auto both = m.hasBits() ? kernelspec::composeSinCos<64>(m, x) : kernelspec::composeSinCosWithoutIntegers(m, x);
  return cosine ? both.second : both.first;
}

// ---------------------------------------------------------------------------------------------------------------
// atan
// ---------------------------------------------------------------------------------------------------------------

// fdlibm s_atan.c: |x| reduced to t on one of five intervals, atan(|x|) = atanhi[id] + atan(t) (with atanlo[id]
// carrying the rest of the constant), the sign restored at the end; atan(+-0) = +-0.
mlir::Value atanF64(MathEmitter& m, mlir::Value x) {
  return kernelspec::composeAtan(m, x, 64);
}

// ---------------------------------------------------------------------------------------------------------------
// erf, erfc on f64 (fdlibm s_erf.c); f16/f32 use kernelspec::emitErfF32
// ---------------------------------------------------------------------------------------------------------------

// erf / erfc: fdlibm's rational approximation (s_erf.c / s_erff.c) is KernelExprMath.cpp's
// composeErfFdlibm/composeErfcFdlibm, built from the ExprOp DSL's ADD/SUB/MUL/DIV/ABS/FLOOR/RINT/SELECT/CMP
// primitives, plus one EXP token (erfTail's own composeExpCodyWaite call, ADR-0141's single-source fix) --
// no bitcast, no FMA. This bridges
// that composition into this file's bare mlir::Value MathEmitter world through KernelExprMlirEmitter.h's
// generic interpreter (ADR-0116): the composed graph at width 64 reaches
// CONST_F/SCALAR_PARAM (-> splatFn), ABS, FLOOR, RINT and DIV among the hook-gated ops -- every ADD/SUB/MUL/
// NEG/CMP_*/SELECT node is emitted directly by the interpreter -- plus the one EXP token, which
// preExpandForMlirPolicy's pre-pass expands into that same ABS/FLOOR/RINT/DIV/ADD/SUB/MUL/SELECT set (composeExpCodyWaite)
// before the interpreter ever sees it, so MathEmitter::exprPolicy's five hooks still suffice for what the
// interpreter actually walks.
//
// Trade-off, documented rather than silently absorbed: the DSL has no FMA primitive (by design, so it stays
// portable to backends that expose no FMA graph-level op) and always pre-sums the Cody-Waite reduction's hi/lo
// parts into one value before the Taylor kernel runs, where this file's previous hand port kept them separate
// through a final fma-based exp step for a little extra precision. The composed result is still full fdlibm
// accuracy (independently verified bit-identical coefficients against the deleted kErf64 table); the gap this
// can introduce is bounded to a few ULP at the widest tails and does not change pass/fail behavior against the
// fdlibm reference.
// The matched MLIR op supplies only whether the result is complementary;
// the complete graph (including width selection) is authored centrally.
mlir::Value erfComposed(MathEmitter& m, mlir::Value x, bool complementary) {
  const auto graph = sd::kernelspec::errorFunctionGraph(complementary, 64);
  const kernelspec::ExprGraph expanded = kernelspec::preExpandForMlirPolicy(graph, m.exprPolicy(), 64);
  return sd::kernelspec::emitKernelExpr(m.b, m.loc, expanded, {x}, {}, x, m.exprPolicy());
}

// ---------------------------------------------------------------------------------------------------------------
// trunc
// ---------------------------------------------------------------------------------------------------------------

// the integer part toward zero: floor for x >= 0 (and -0, NaN, +-inf pass through), ceil below
mlir::Value truncValue(MathEmitter& m, mlir::Value x) { return m.select(m.lt(x, m.c(0.0)), m.ceil(x), m.floor(x)); }

// ---------------------------------------------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------------------------------------------

// Whether the pass owns the operation: its result type is one MathToSPIRV cannot lower the operation for.
bool isTarget(mlir::Operation* op) {
  if (op->getNumResults() != 1) return false;
  auto type = llvm::dyn_cast<mlir::FloatType>(op->getResult(0).getType());
  if (!type) return false;
  const unsigned width = type.getWidth();
  const bool standard = type.isF16() || type.isF32() || type.isF64();
  if (!standard) return false;
  if (llvm::isa<mlir::math::TruncOp, mlir::math::ErfOp, mlir::math::ErfcOp>(op)) return true;
  if (width != 64) return false;
  return llvm::isa<mlir::math::ExpOp, mlir::math::LogOp, mlir::math::Log10Op, mlir::math::Log2Op,
                   mlir::math::Log1pOp, mlir::math::PowFOp, mlir::math::SinOp, mlir::math::CosOp,
                   mlir::math::TanhOp, mlir::math::CoshOp, mlir::math::AtanOp>(op);
}

// The math operations GLSL.std.450 defines on 64-bit floats, which MathToSPIRV lowers for f64 directly
bool hasGlslF64Form(mlir::Operation* op) {
  return llvm::isa<mlir::math::SqrtOp, mlir::math::RsqrtOp, mlir::math::AbsFOp, mlir::math::FloorOp,
                   mlir::math::CeilOp, mlir::math::RoundOp, mlir::math::RoundEvenOp, mlir::math::FmaOp,
                   mlir::math::CopySignOp>(op);
}

struct VulkanF64MathExpansionPass
    : public mlir::PassWrapper<VulkanF64MathExpansionPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanF64MathExpansionPass)

  llvm::StringRef getArgument() const override { return "vulkan-f64-math-expansion"; }
  llvm::StringRef getDescription() const override {
    return "Rewrite the f64 math operations GLSL.std.450 cannot express for a Vulkan target (exp/log/log1p/pow/sin/"
           "cos/tanh/cosh/atan, the Gauss error function and its complement, and trunc) into arithmetic SPIR-V "
           "defines, and reject any other f64 math operation outside this pass's ExprOp coverage";
  }

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    registry.insert<mlir::arith::ArithDialect, mlir::math::MathDialect, mlir::scf::SCFDialect>();
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::spirv::TargetEnv targetEnv(mlir::spirv::lookupTargetEnvOrDefault(module.getOperation()));
    const bool hasInt64 = targetEnv.allows(mlir::spirv::Capability::Int64);

    std::vector<mlir::Operation*> targets;
    bool valid = true;
    module.walk([&](mlir::Operation* op) {
      if (isTarget(op)) {
        targets.push_back(op);
        return;
      }
      // An f64 math operation neither expanded here nor native to GLSL.std.450 would otherwise fail later in
      // MathToSPIRV with a generic legalization error that does not name it.
      if (llvm::isa_and_nonnull<mlir::math::MathDialect>(op->getDialect()) && op->getNumResults() == 1 &&
          op->getResult(0).getType().isF64() && !hasGlslF64Form(op)) {
        op->emitOpError("on f64 has no Vulkan lowering: GLSL.std.450 defines it for 16/32-bit floats only and no "
                        "binary64 expansion exists for it");
        valid = false;
      }
    });
    if (!valid) {
      signalPassFailure();
      return;
    }

    for (mlir::Operation* op : targets) {
      auto type = llvm::cast<mlir::FloatType>(op->getResult(0).getType());
      mlir::OpBuilder builder(op);
      mlir::Value x = op->getOperand(0);
      mlir::Value replacement;
      if (llvm::isa<mlir::math::TruncOp>(op)) {
        MathEmitter m(builder, op->getLoc(), type, hasInt64);
        replacement = truncValue(m, x);
      } else if (llvm::isa<mlir::math::ErfOp, mlir::math::ErfcOp>(op)) {
        const bool complementary = llvm::isa<mlir::math::ErfcOp>(op);
        if (type.isF64()) {
          MathEmitter m(builder, op->getLoc(), type, hasInt64);
          replacement = erfComposed(m, x, complementary);
        } else {
          // f32 directly, f16 through f32: the shared width-32 errorFunctionGraph (SpirvNumericPrimitives.h)
          mlir::FloatType wide = builder.getF32Type();
          mlir::Value widened = type.isF32() ? x : mlir::Value(builder.create<mlir::arith::ExtFOp>(op->getLoc(), wide, x));
          mlir::Value value = complementary
              ? sd::kernelspec::emitErfF32(builder, op->getLoc(), widened, true)
              : sd::kernelspec::emitErfF32Fast(builder, op->getLoc(), widened);
          // erf/erfc(NaN) is NaN (C99); narrow it back to the device bits
          // (sd::kernelspec::kspecTruncFDeviceNan) rather than a plain truncf's MLIR-canonicalized
          // payload, matching the TruncFOp sites the pass's binary32 port shares with
          // VulkanOpLowerings.cpp. A no-op when type is F32 already (the branch above).
          replacement = type.isF32() ? value : sd::kernelspec::kspecTruncFDeviceNan(builder, op->getLoc(), value, type);
        }
      } else {
        MathEmitter m(builder, op->getLoc(), type, hasInt64);
        if (llvm::isa<mlir::math::ExpOp>(op)) replacement = expF64(m, x);
        else if (llvm::isa<mlir::math::LogOp>(op)) replacement = logF64(m, x);
        else if (llvm::isa<mlir::math::Log10Op>(op)) replacement = logBaseF64(m, x, kernelspec::LogarithmBase::TEN);
        else if (llvm::isa<mlir::math::Log2Op>(op)) replacement = logBaseF64(m, x, kernelspec::LogarithmBase::TWO);
        else if (llvm::isa<mlir::math::Log1pOp>(op)) replacement = log1pF64(m, x);
        else if (llvm::isa<mlir::math::PowFOp>(op)) replacement = powF64(m, x, op->getOperand(1));
        else if (llvm::isa<mlir::math::SinOp, mlir::math::CosOp>(op)) {
          const bool cosine = llvm::isa<mlir::math::CosOp>(op);
          replacement = sinCosF64(m, x, cosine);
        }
        else if (llvm::isa<mlir::math::TanhOp>(op)) replacement = composedScalar(m, x, kernelspec::ExprOp::TANH);
        else if (llvm::isa<mlir::math::CoshOp>(op)) replacement = composedScalar(m, x, kernelspec::ExprOp::COSH);
        else replacement = atanF64(m, x);
      }
      op->getResult(0).replaceAllUsesWith(replacement);
      op->erase();
    }
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createVulkanF64MathExpansionPass() {
  return std::make_unique<VulkanF64MathExpansionPass>();
}

}  // namespace graph
}  // namespace sd

#endif  // (HAVE_VULKAN || HAVE_LEVELZERO) && HAVE_MLIR
