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

#include <graph/LegacyOpTypeCodes.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/ExprNodeCopy.h>
#include <graph/kernelspec/IntegralFloatBodySignature.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/KernelSpecFusedMembers.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/WidenedScalarSignature.h>
#include <graph/kernelspec/impl/KernelSpecBuiltinRegistration.h>
#include <ops/declarable/OpDescriptor.h>
#include <ops/declarable/helpers/fusedElementwiseChain.h>
#include <ops/op_types.h>
#include <system/common.h>
#include <system/op_boilerplate.h>
#include <system/op_enums.h>
#include <types/float16.h>
#include <types/bfloat16.h>

#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

// The specs that state the math of every fused_elementwise_chain member
// (ADR-0135 I3) and the binding of each FusedElemOp code to its spec.
//
// A member whose step is a declarable op, or runs the functor a declarable's
// kernel is (the pairwise functors of the broadcastable ops), binds that op's
// canonical spec. A member that runs any other legacy transform/scalar functor
// binds a LEGACY spec for that exact (family, opNum) tuple, named
// "<family>/<functor>". The
// one step that is neither (MUL_NO_NAN) is a NATIVE_FUSED spec named by its
// native source. Each body is the functor's equation under the KernelExpr
// NATIVE_FLOAT contract: STORAGE_ROUND marks every rounding to the storage
// type T that native performs before the final store.

namespace sd {
namespace kernelspec {

namespace {

using ops::OP_TRAIT_ACTIVATION;
using ops::OP_TRAIT_BINARY_ELEMENTWISE;
using ops::OP_TRAIT_FULLY_WRITING;
using ops::OP_TRAIT_NONE;
using ops::OP_TRAIT_UNARY_ELEMENTWISE;

void requireFusedMemberSpec(KernelSpecBuilder& builder) {
  std::string err;
  if (!builder.registerSpec(&err)) {
    const std::string message = "kernelspec builtin registration failed: " + err;
    THROW_EXCEPTION(message.c_str());
  }
}

KernelSpecBuilder fusedMemberLegacySpec(const char* family, int familyCode, const char* functor, int opNum,
                                        KernelCategory category, uint64_t traits) {
  KernelSpecBuilder builder(std::string(family) + "/" + functor);
  builder.legacy(familyCode, opNum).category(category).traits(traits).dtypes(KDT_FLOAT_TYPES);
  return builder;
}

// TRANSFORM_STRICT: SD_FLOAT_TYPES in, z == x (LegacyTransformStrictOp).
KernelSpecBuilder fusedMemberStrictSpec(const char* functor, int opNum, bool activation) {
  auto builder = fusedMemberLegacySpec(
      "transform_strict", graph::LEGACY_TRANSFORM_STRICT, functor, opNum, KernelCategory::UNARY_ELEMENTWISE,
      OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | (activation ? OP_TRAIT_ACTIVATION : OP_TRAIT_NONE));
  builder.signature(builtinNativeFloatSignature(1));
  return builder;
}

// TRANSFORM_SAME: SD_COMMON_TYPES in, z == x (LegacyTransformSameOp); the
// integer and bool instantiations run the same functor in integer arithmetic.
KernelSpecBuilder fusedMemberSameSpec(const char* functor, int opNum, std::string integralNote) {
  auto builder = fusedMemberLegacySpec("transform_same", graph::LEGACY_TRANSFORM_SAME, functor, opNum,
                                       KernelCategory::UNARY_ELEMENTWISE,
                                       OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  builder.signature(builtinNativeFloatSignature(1))
      .signature(builtinIntegralSignature(1, std::move(integralNote)));
  return builder;
}

// A TRANSFORM_SAME spec whose body also states the integer instantiation
// (INTEGRAL over one shared integer type); bool storage stays undescribed.
KernelSpecBuilder fusedMemberSameIntegerSpec(const char* functor, int opNum, std::string boolNote) {
  auto builder = fusedMemberLegacySpec("transform_same", graph::LEGACY_TRANSFORM_SAME, functor, opNum,
                                       KernelCategory::UNARY_ELEMENTWISE,
                                       OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  builder.dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
      .signature(builtinNativeFloatSignature(1))
      .signature(builtinIntegerSignature(1))
      .signature(builtinBoolSignature(1, std::move(boolNote)));
  return builder;
}

// TRANSFORM_FLOAT: SD_COMMON_TYPES in, independent SD_FLOAT_TYPES out; the
// functor converts x to Z first (sd_sqrt<X, Z>: p_sqrt<Z>(static_cast<Z>(x))).
KernelSpecBuilder fusedMemberFloatSpec(const char* functor, int opNum) {
  auto builder = fusedMemberLegacySpec("transform_float", graph::LEGACY_TRANSFORM_FLOAT, functor, opNum,
                                       KernelCategory::UNARY_ELEMENTWISE,
                                       OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  KernelTypeSignature signature;
  signature.inputs = {KDT_COMMON_TYPES};
  signature.output = KDT_FLOAT_TYPES;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.compute = KernelComputeType::OUTPUT;
  signature.bodyDescribes = true;
  builder.signature(std::move(signature));
  return builder;
}

// SCALAR: x, the scalar and z share x's type over SD_COMMON_TYPES (the THRICE
// selector on x's type). Input 1 is the scalar operand. The body states the
// float and integer instantiations; bool storage stays undescribed. A bool or
// integer x against a scalar tArg it does not hold widens to DOUBLE (ADR-0140),
// the tuple builtinWidenedScalarSignature states, as every legacyScalarRow.
KernelSpecBuilder fusedMemberScalarSpec(const char* functor, int opNum) {
  auto builder = fusedMemberLegacySpec(
      "scalar", graph::LEGACY_SCALAR, functor, opNum, KernelCategory::BINARY_ELEMENTWISE,
      OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION);
  builder.dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
      .signature(builtinNativeFloatSignature(2))
      .signature(builtinIntegerSignature(2))
      .signature(builtinBoolSignature(2, kBuiltinBoolFunctor))
      .signature(builtinWidenedScalarSignature());
  return builder;
}

// A broadcastable declarable whose kernel is a PAIRWISE_TRANSFORM functor
// (applyTrueBroadcast of that functor): its canonical spec. The caller adds
// the float and the non-float signatures, which differ per functor.
KernelSpecBuilder fusedMemberBroadcastableSpec(const char* op) {
  KernelSpecBuilder builder(op);
  builder.category(KernelCategory::BINARY_ELEMENTWISE)
      .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
      .dtypes(KDT_FLOAT_TYPES);
  return builder;
}

// A legacy pairwise slot (x == y == z over SD_COMMON_TYPES) runs the same
// functor as the broadcastable declarable, so its plan-owned wrapper's
// legacyOpIdentityHash resolves to that declarable's spec.
void requirePairwiseAlias(int opNum, const char* spec) {
  std::string err;
  if (!addLegacyDescriptorAlias(graph::LEGACY_PAIRWISE_TRANSFORM, opNum, spec, &err)) {
    const std::string message = "kernelspec builtin registration failed: " + err;
    THROW_EXCEPTION(message.c_str());
  }
}

void registerFusedMemberSpecs() {
  // ── canonical: the silu declarable (llm_ops.cpp) ──
#if NOT_EXCLUDED(OP_silu)
  // In place: Multiply(x, sigmoid(x)); out of place: sigmoid into z, then
  // Multiply(z, x). Either way the T-rounded sigmoid times x, rounded once more.
  requireFusedMemberSpec(KernelSpecBuilder("silu")
                             .category(KernelCategory::UNARY_ELEMENTWISE)
                             .traits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION)
                             .dtypes(KDT_FLOAT_TYPES)
                             .signature(builtinNativeFloatSignature(1))
                             .body([](ExprGraph& g) { return siluEquation(g.input(0)); }));
#endif

  // ── TRANSFORM_STRICT (ops.h functors) ──
  // GELU: d1 * sd_sigmoid<X, X>((X)1.702f * d1), the sigmoid approximation (the
  // tanh form is PreciseGELU). 1.702f is a float literal rounded to X.
  // A legacy row's alias is the Java opName of the op the slot wraps, so a
  // name-keyed caller resolves the row the slot's identity hash resolves. A
  // functor whose Java name is a declarable or one of its DECLARE_SYNs (Log1p,
  // Floor, Square, SELU, SoftPlus, SoftSign, HardTanh, RELU6) has no alias: the
  // name already resolves to that declarable.
  requireFusedMemberSpec(fusedMemberStrictSpec("GELU", transform::GELU, true)
                             .alias("gelu")
                             .operandEdges(-1, transcendentalCompositionEdges(),
                                           {DataType::FLOAT32, DataType::DOUBLE})
                             .body([](ExprGraph& g) { return fastGeluEquation(g.input(0)); }));
  // Exp: sd_exp<T, T>, the equation every exp-reading derivative shares.
  requireFusedMemberSpec(fusedMemberStrictSpec("Exp", transform::Exp, false)
                             .alias("exp")
                             .body([](ExprGraph& g) { return expEquation(g.input(0)); })
                             .notes("HALF results are capped at 65504 (sd_exp<float16> specialization)"));
  // Log: sd_log -> p_log<T>, which substitutes SD_EPSILON (as a T) for a zero.
  // INC-b676396d13bd: at x == 0 a HALF/BF16 log is round_T(log(round_T(1e-5))), which a wider run rounded down
  // does not reproduce, so the row declares it (KernelSpec::ladderDivergences).
  requireFusedMemberSpec(fusedMemberStrictSpec("Log", transform::Log, false)
                             .alias("log")
                             .ladderDivergence(0, 0.0, KDT_F16 | KDT_BF16, "INC-b676396d13bd")
                             .body([](ExprGraph& g) {
    return logEquation(g.input(0));
  }));
  // Swish computes x * sd_sigmoid(beta * x) in AggregateType (float for HALF and BFLOAT16) and
  // rounds once. beta is a genuine runtime tArg (default 1.0, so every existing zero-tArg caller
  // -- ops.h's params == nullptr path -- keeps today's x * sd_sigmoid(x) exactly), the same
  // optional-scalar convention ELU's alpha already uses. EpilogueActivation::SWISH carries beta in
  // activationAlpha (EpilogueDescriptor.h); the central classifier (EpilogueDescriptor.cpp's
  // MUL/logisticArgument match) recognises a genuine SCALAR_PARAM beta structurally, distinct from
  // silu(x)'s own unscaled shape.
  requireFusedMemberSpec(fusedMemberStrictSpec("Swish", transform::Swish, true)
                             .alias("swish")
                             .scalar("beta", 0, 1.0)
                             .body([](ExprGraph& g) { return swish(g.input(0), g.scalarParam(0)); }));
  requireFusedMemberSpec(
      fusedMemberStrictSpec("Mish", transform::Mish, true).alias("mish").body([](ExprGraph& g) {
        return mish(g.input(0));
      }));
  requireFusedMemberSpec(
      fusedMemberStrictSpec("Erf", transform::Erf, false).alias("erf").body([](ExprGraph& g) {
        return erf(g.input(0));
      }));
  requireFusedMemberSpec(fusedMemberStrictSpec("Erfc", transform::Erfc, false).alias("erfc").body([](ExprGraph& g) {
    return g.unary(ExprOp::ERFC, g.input(0));
  }));
  requireFusedMemberSpec(
      fusedMemberStrictSpec("Log1p", transform::Log1p, false).body([](ExprGraph& g) { return sdLog1p(g.input(0)); }));
  requireFusedMemberSpec(
      fusedMemberStrictSpec("Sin", transform::Sin, false).alias("sin").body([](ExprGraph& g) {
        return sin(g.input(0));
      }));
  requireFusedMemberSpec(
      fusedMemberStrictSpec("Cosine", transform::Cosine, false).alias("cos").body([](ExprGraph& g) {
        return cos(g.input(0));
      }));
  requireFusedMemberSpec(fusedMemberStrictSpec("SELU", transform::SELU, true).body([](ExprGraph& g) {
    return seluEquation(g.input(0));
  }));
  requireFusedMemberSpec(fusedMemberStrictSpec("SoftPlus", transform::SoftPlus, true).body([](ExprGraph& g) {
    return softplus(g.input(0));
  }));
  requireFusedMemberSpec(fusedMemberStrictSpec("SoftSign", transform::SoftSign, true).body([](ExprGraph& g) {
    return softSignEquation(g.input(0));
  }));
  requireFusedMemberSpec(fusedMemberStrictSpec("HardTanh", transform::HardTanh, true).body([](ExprGraph& g) {
    return hardTanhEquation(g.input(0));
  }));

  // ── TRANSFORM_SAME ──
  // Abs, Neg and Square hold in integer arithmetic (negation and the product
  // wrap modulo 2^bits); Ceiling, Floor and Round are the identity there, and
  // Reciprocal's (X)1 / x is C's truncating /. Sign's -1 is not an unsigned
  // value, so Sign leaves integer storage undescribed.
  requireFusedMemberSpec(fusedMemberSameIntegerSpec("Abs", transform::Abs, kBuiltinBoolFunctor)
                             .alias("abs")
                             .body([](ExprGraph& g) { return abs(g.input(0)); }));
  // HALF / BFLOAT16 neg is VALUE_COMPUTE (ADR-0154 2026-11-28 Rule 1): widened to FLOAT32, negated, narrowed on
  // store. Its finite values and infinities are native's exactly; a NaN result is any quiet NaN.
  requireFusedMemberSpec(fusedMemberSameIntegerSpec("Neg", transform::Neg, kBuiltinBoolFunctor)
                             .alias("neg")
                             .body([](ExprGraph& g) { return -g.input(0); }));
  requireFusedMemberSpec(fusedMemberSameIntegerSpec("Square", transform::Square, kBuiltinBoolFunctor).body([](ExprGraph& g) {
    auto x = g.input(0);
    return x * x;
  }));
  requireFusedMemberSpec(fusedMemberSameIntegerSpec("Reciprocal", transform::Reciprocal, kBuiltinBoolFunctor)
                             .alias("Reciprocal")
                             .body([](ExprGraph& g) { return 1.0 / g.input(0); }));
  // sd_sgn<T,T> / transform::Sign: x<0 ? -1 : (x>0 ? 1 : 0) (sgnEquation).
  requireFusedMemberSpec(fusedMemberLegacySpec("transform_same", graph::LEGACY_TRANSFORM_SAME, "Sign",
                                               transform::Sign, KernelCategory::UNARY_ELEMENTWISE,
                                               OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
                             .signature(builtinNativeFloatSignature(1))
                             .signature(builtinIntegralSignature(1, kBuiltinIntegralFunctor))
                             .alias("sign")
                             .body([](ExprGraph& g) { return sgnEquation(g.input(0)); }));
  requireFusedMemberSpec(fusedMemberSameIntegerSpec("Ceiling", transform::Ceiling, "identity on bool storage")
                             .alias("ceil")
                             .body([](ExprGraph& g) { return ceil(g.input(0)); }));
  requireFusedMemberSpec(fusedMemberSameIntegerSpec("Floor", transform::Floor, "identity on bool storage")
                             .body([](ExprGraph& g) { return floor(g.input(0)); }));
  // Round: p_round (roundf / round), ties away from zero.
  requireFusedMemberSpec(fusedMemberSameIntegerSpec("Round", transform::Round, "identity on bool storage")
                             .alias("round")
                             .body([](ExprGraph& g) { return round(g.input(0)); }));

  // ── TRANSFORM_FLOAT ──
  requireFusedMemberSpec(
      fusedMemberFloatSpec("Sqrt", transform::Sqrt).alias("sqrt").body([](ExprGraph& g) { return sqrt(g.input(0)); }));
  // RSqrt: (Z)1 / (Z)sd_sqrt<X, Z>(x), so the root rounds to Z first.
  requireFusedMemberSpec(fusedMemberFloatSpec("RSqrt", transform::RSqrt).alias("rsqrt").body([](ExprGraph& g) {
    return 1.0 / storageRound(sqrt(g.input(0)));
  }));

  // ── SCALAR ──
  // The scalar operand is input 1: alpha for LeakyRELU, the threshold for RELU6.
  requireFusedMemberSpec(fusedMemberScalarSpec("LeakyRELU", scalar::LeakyRELU)
                             .alias("leakyrelu")
                             .body([](ExprGraph& g) { return leakyReluEquation(g.input(0), g.input(1)); }));
  requireFusedMemberSpec(fusedMemberScalarSpec("RELU6", scalar::RELU6).body([](ExprGraph& g) {
    return relu6Equation(g.input(0), g.input(1));
  }));

  // ── PAIRWISE_TRANSFORM functors, through their broadcastable declarables ──
#if NOT_EXCLUDED(OP_mod)
  // pairwise::Mod: f = trunc(x / y); x - f * y, each step a T. Unlike fmod,
  // this uses a rounded quotient. Native CUDA (--fmad=false) rounds the FLOAT32 / DOUBLE
  // product before the subtract, as does a 16-bit T. Over an integer T the
  // quotient truncates and TRUNC is the identity: C's %.
  requireFusedMemberSpec(fusedMemberBroadcastableSpec("mod")
                             .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
                             .signature(builtinNativeFloatSignature(2))
                             .signature(builtinIntegerSignature(2))
                             .signature(builtinBoolSignature(2, "x - trunc(x / y) * y in bool storage"))
                             .body([](ExprGraph& g) { return modEquation(g.input(0), g.input(1)); }));
  requirePairwiseAlias(pairwise::Mod, "mod");
#endif
#if NOT_EXCLUDED(OP_tf_atan2)
  // pairwise::Atan2: sd_atan2<X, Z>(x, y) = atan2(x, y). tf_atan2 passes its
  // input 0 as the functor's first operand, so input 0 is atan2's ordinate, as
  // is a chain value in a fused step. Over integer or bool storage the functor
  // is platformmath.h's generic p_atan2<T>: atan2f of the operands converted to
  // float, converted back to T (saturating; bool is f != 0). That is ATAN2's own
  // composed INTEGRAL meaning (KernelExprMath.cpp), so the signature is INTEGRAL
  // and the registry computes where the body describes it, as for scalar/Atan2.
  requireFusedMemberSpec(fusedMemberBroadcastableSpec("tf_atan2")
                             .signature(builtinNativeFloatSignature(2))
                             .signature(builtinIntegralSignature(2, kBuiltinIntegralFunctor))
                             .body([](ExprGraph& g) { return g.binary(ExprOp::ATAN2, g.input(0), g.input(1)); }));
  requirePairwiseAlias(pairwise::Atan2, "tf_atan2");
#endif
#if NOT_EXCLUDED(OP_floordiv)
  // pairwise::FloorDiv: (Z)floor((double)x / (double)y) for every storage
  // type. The declarable's own check that a scalar y is nonzero is validation,
  // not part of the elementwise body. y == 0 is defined for both signatures:
  // over float storage, x / y is the IEEE quotient (+-inf, or NaN when x == 0
  // too) and floor() of that is the same +-inf/NaN, narrowed losslessly into
  // the float storage type (FLOAT_NARROW preserves +-inf/NaN). Over non-float
  // storage, the DOUBLE-compute floored quotient narrows to the integer
  // storage type through the row dispatcher's generic NARROW step
  // (RowDispatchTemplates.h's compute != storage check), which resolves
  // DOUBLE -> integer as ConversionRule::SATURATING_FLOAT_TO_INT -- the same
  // rule native's sd::sd_cast<double, Z> now applies (op_macros_special.h's
  // DECLARE_FLOOR_DIVISION_OP): NaN (x == 0) -> 0, +inf (x > 0) -> the
  // storage type's max, -inf (x < 0) -> its min; any other out-of-range
  // double quotient (e.g. INT_MIN / -1 widened through double) saturates the
  // same way. No hand-written clamp in this row's body -- the central rule
  // already owns the narrow. sd_divide<X, Y, double> promotes both operands to
  // double, so over non-float storage this is the same body at DOUBLE compute
  // (IntegralFloatBodySignature.h).
  auto floorDivFloat = builtinNativeFloatSignature(2);
  floorDivFloat.compute = KernelComputeType::DOUBLE;
  requireFusedMemberSpec(fusedMemberBroadcastableSpec("floordiv")
                             .dtypes(KDT_FLOAT_TYPES | kBuiltinNonFloatTypes)
                             // The DOUBLE floored quotient stores through sd_cast<double, Z>: it saturates.
                             .integerOverflow(IntegerOverflow::SATURATE)
                             .signature(std::move(floorDivFloat))
                             .signature(integralFloatBodySignature(kBuiltinNonFloatTypes, 2, KernelComputeType::DOUBLE))
                             .body([](ExprGraph& g) { return floor(g.input(0) / g.input(1)); }));
  requirePairwiseAlias(pairwise::FloorDiv, "floordiv");
#endif
#if NOT_EXCLUDED(OP_reversedivide)
  // pairwise::ReverseDivide: sd_divide(y, x), C's truncating / over an integer T.
  requireFusedMemberSpec(fusedMemberBroadcastableSpec("reversedivide")
                             .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
                             .signature(builtinNativeFloatSignature(2))
                             .signature(builtinIntegerSignature(2))
                             .signature(builtinBoolSignature(2, "y / x in bool storage"))
                             .body([](ExprGraph& g) { return g.input(1) / g.input(0); }));
  requirePairwiseAlias(pairwise::ReverseDivide, "reversedivide");
#endif
#if NOT_EXCLUDED(OP_reversesubtract)
  requireFusedMemberSpec(fusedMemberBroadcastableSpec("reversesubtract")
                             .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
                             // sd_subtract(y, x) is sd_wrapping_sub: an integer difference wraps modulo 2^bits.
                             .integerOverflow(IntegerOverflow::MODULAR)
                             .signature(builtinNativeFloatSignature(2))
                             .signature(builtinIntegerSignature(2))
                             .signature(builtinBoolSignature(2, "y - x in bool storage"))
                             .body([](ExprGraph& g) { return g.input(1) - g.input(0); }));
  requirePairwiseAlias(pairwise::ReverseSubtract, "reversesubtract");
#endif
#if NOT_EXCLUDED(OP_squaredsubtract)
  // pairwise::SquaredSubtract: d = x - y as a T, then d * d.
  requireFusedMemberSpec(fusedMemberBroadcastableSpec("squaredsubtract")
                             .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
                             // A wrapping difference, then a wrapping square (op_macros_special.h): modulo 2^bits.
                             .integerOverflow(IntegerOverflow::MODULAR)
                             .signature(builtinNativeFloatSignature(2))
                             .signature(builtinIntegerSignature(2))
                             .signature(builtinBoolSignature(2, "(x - y) * (x - y) in bool storage"))
                             .body([](ExprGraph& g) { return squaredDifferenceEquation(g.input(0), g.input(1)); }));
  requirePairwiseAlias(pairwise::SquaredSubtract, "squaredsubtract");
#endif

  // ── NATIVE_FUSED: the one member step with no declarable op or legacy tuple ──
#if NOT_EXCLUDED(OP_fused_elementwise_chain)
  requireFusedMemberSpec(KernelSpecBuilder("fused_elementwise_chain/MUL_NO_NAN")
                             .nativeFused("fusedElementwiseChainMath.h fusedChainStep FUSED_MUL_NO_NAN")
                             .category(KernelCategory::BINARY_ELEMENTWISE)
                             .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
                             .dtypes(KDT_FLOAT_TYPES)
                             .signature(builtinNativeFloatSignature(2))
                             // y == 0 ? +0 : x * y; NaN or inf times a zero y is +0.
                             // Parity-verified against native: fusedElementwiseChainMath.h:84-85
                             // `fusedChainStep<T>(FUSED_MUL_NO_NAN, v, s, ...)` computes
                             // `s == T(0) ? T(0) : Multiply(v, s)` where v is the chain value
                             // (x here) and s is the member's other operand (y here) -- see the
                             // "chain value is always the functor's first operand" contract at
                             // fusedElementwiseChainMath.h:24. The branch below is the exact same
                             // predicate (y == 0 gates to 0 regardless of x being NaN/Inf; a
                             // nonzero y always falls through to a plain multiply, so 0 * inf
                             // still yields NaN on both sides, never special-cased to 0). No
                             // dtype in KDT_FLOAT_TYPES diverges: `x * y` lowers to the same
                             // plain multiply simdOps::Multiply<T,T,T>::op uses.
                             .body([](ExprGraph& g) {
                               auto x = g.input(0);
                               auto y = g.input(1);
                               return select(eq(y, g.c(0.0)), g.c(0.0), x * y);
                             }));
#endif
}

#if NOT_EXCLUDED(OP_fused_elementwise_chain)

// KDT bits of the storage types this build compiles the fused kernels for.
uint32_t fusedMemberStorageMask() {
  uint32_t mask = 0;
  if (ops::helpers::isFusedChainStorageType(DataType::HALF)) mask |= KDT_F16;
  if (ops::helpers::isFusedChainStorageType(DataType::BFLOAT16)) mask |= KDT_BF16;
  if (ops::helpers::isFusedChainStorageType(DataType::FLOAT32)) mask |= KDT_F32;
  if (ops::helpers::isFusedChainStorageType(DataType::DOUBLE)) mask |= KDT_F64;
  return mask;
}

const FusedOperandBinding kFusedChain{FusedOperandRole::CHAIN_VALUE, 0.0};
const FusedOperandBinding kFusedSecondary{FusedOperandRole::SECONDARY, 0.0};

FusedOperandBinding fusedFixed(double value) { return FusedOperandBinding{FusedOperandRole::FIXED, value}; }

// fusedChainStep always passes the chain value as the functor's first operand.
// extraTargets names other specs whose body is the same math as target's (e.g.
// a modern declarable row alongside the legacy wrapper row a FUSED code was
// first bound under) -- see FusedBindingProfile::extraTargets.
void bindFusedMember(int code, const char* member, const char* target, std::vector<FusedOperandBinding> inputs,
                     std::vector<FusedOperandBinding> scalars = {},
                     std::vector<std::string> extraTargets = {}) {
  FusedBindingProfile profile;
  profile.code = code;
  profile.member = member;
  profile.target = target;
  profile.extraTargets = std::move(extraTargets);
  profile.inputs = std::move(inputs);
  profile.scalars = std::move(scalars);
  profile.storage = fusedMemberStorageMask();
  profile.authority = std::string("fusedElementwiseChainMath.h fusedChainStep ") + member;
  std::string err;
  if (!KernelSpecRegistry::getInstance().bindFusedCode(profile, &err)) {
    const std::string message = "kernelspec FUSED binding failed: " + err;
    THROW_EXCEPTION(message.c_str());
  }
}

#define SD_FUSED_MEMBER(code) ops::helpers::code, #code

void bindFusedMembers() {
  const std::vector<FusedOperandBinding> unary = {kFusedChain};
  const std::vector<FusedOperandBinding> binary = {kFusedChain, kFusedSecondary};

#if NOT_EXCLUDED(OP_add)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_ADD), "add", binary);
#endif
#if NOT_EXCLUDED(OP_subtract)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_SUB), "subtract", binary);
#endif
#if NOT_EXCLUDED(OP_multiply)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_MUL), "multiply", binary);
#endif
#if NOT_EXCLUDED(OP_divide)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_DIV), "divide", binary);
#endif
  // RELU and ELU fix the scalar the declarable reads from tArgs: threshold +0
  // (RELU<T>::op(v, 0)) and alpha 1 (ELU<T>::op(v, 1)).
#if NOT_EXCLUDED(OP_relu)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_RELU), "relu", unary, {fusedFixed(0.0)});
#endif
#if NOT_EXCLUDED(OP_sigmoid)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_SIGMOID), "sigmoid", unary);
#endif
#if NOT_EXCLUDED(OP_tanh)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_TANH), "tanh", unary);
#endif
  bindFusedMember(SD_FUSED_MEMBER(FUSED_GELU), "transform_strict/GELU", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_EXP), "transform_strict/Exp", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_LOG), "transform_strict/Log", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_ABS), "transform_same/Abs", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_NEG), "transform_same/Neg", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_SQUARE), "transform_same/Square", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_SQRT), "transform_float/Sqrt", unary);
  // fusedElementwiseChainMath.h applies Swish with params == nullptr, i.e. beta = 1.
  bindFusedMember(SD_FUSED_MEMBER(FUSED_SWISH), "transform_strict/Swish", unary, {fusedFixed(1.0)});
#if NOT_EXCLUDED(OP_silu)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_SILU), "silu", unary);
#endif
  bindFusedMember(SD_FUSED_MEMBER(FUSED_MISH), "transform_strict/Mish", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_RSQRT), "transform_float/RSqrt", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_RECIPROCAL), "transform_same/Reciprocal", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_SIGN), "transform_same/Sign", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_ERF), "transform_strict/Erf", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_ERFC), "transform_strict/Erfc", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_LOG1P), "transform_strict/Log1p", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_CEIL), "transform_same/Ceiling", unary);
#if NOT_EXCLUDED(OP_clipbyvalue)
  // The row reads its bounds as inputs 1 and 2; the chain's clip bounds arrive
  // already rounded to the chain dtype.
  bindFusedMember(SD_FUSED_MEMBER(FUSED_CLIP), "clipbyvalue",
                  {kFusedChain, FusedOperandBinding{FusedOperandRole::CLIP_MIN, 0.0},
                   FusedOperandBinding{FusedOperandRole::CLIP_MAX, 0.0}});
#endif
  // LEAKY_RELU's alpha is the member's secondary input.
  bindFusedMember(SD_FUSED_MEMBER(FUSED_LEAKY_RELU), "scalar/LeakyRELU", binary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_FLOOR), "transform_same/Floor", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_ROUND), "transform_same/Round", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_SIN), "transform_strict/Sin", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_COS), "transform_strict/Cosine", unary);
#if NOT_EXCLUDED(OP_elu)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_ELU), "elu", unary, {fusedFixed(1.0)});
#endif
  bindFusedMember(SD_FUSED_MEMBER(FUSED_SELU), "transform_strict/SELU", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_SOFTPLUS), "transform_strict/SoftPlus", unary);
  bindFusedMember(SD_FUSED_MEMBER(FUSED_SOFTSIGN), "transform_strict/SoftSign", unary);
#if NOT_EXCLUDED(OP_hardsigmoid)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_HARD_SIGMOID), "hardsigmoid", unary,
                  {fusedFixed(static_cast<double>(0.2f)), fusedFixed(0.5)});
#endif
  bindFusedMember(SD_FUSED_MEMBER(FUSED_HARDTANH), "transform_strict/HardTanh", unary);
  // RELU6's threshold binds the same SECONDARY role (fusedChainStep's `s`
  // parameter) LEAKY_RELU's alpha binds above -- the row states what the
  // member binds; FusionPass must not special-case the code to bind it some
  // other way. Both of RELU6's admission paths -- the legacy "scalar/RELU6"
  // target (legacyScalarUnaryCode) and the modern "relu6" extraTarget bound
  // below -- read the threshold from a tArg with no second wired array
  // (numInputs==1 in both cases), so resolveFusedMember (FusionPass.cpp)
  // carries it as a per-member constant (FusedChainSecondaryPolicy::
  // FUSED_SECONDARY_CONSTANT) rather than resolving a wired secondary the way
  // LEAKY_RELU's alpha is resolved; fusedChainStep reads either source
  // through the same `s` parameter.
  bindFusedMember(SD_FUSED_MEMBER(FUSED_RELU6), "scalar/RELU6", binary);
#if NOT_EXCLUDED(OP_minimum)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_MIN), "minimum", binary);
#endif
#if NOT_EXCLUDED(OP_maximum)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_MAX), "maximum", binary);
#endif
#if NOT_EXCLUDED(OP_mod)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_MOD), "mod", binary);
#endif
#if NOT_EXCLUDED(OP_tf_atan2)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_ATAN2), "tf_atan2", binary);
#endif
#if NOT_EXCLUDED(OP_floordiv)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_FLOORDIV), "floordiv", binary);
#endif
#if NOT_EXCLUDED(OP_reversedivide)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_REVERSE_DIV), "reversedivide", binary);
#endif
#if NOT_EXCLUDED(OP_reversesubtract)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_REVERSE_SUB), "reversesubtract", binary);
#endif
#if NOT_EXCLUDED(OP_squaredsubtract)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_SQUARED_SUB), "squaredsubtract", binary);
#endif
  bindFusedMember(SD_FUSED_MEMBER(FUSED_MUL_NO_NAN), "fused_elementwise_chain/MUL_NO_NAN", binary);
#if NOT_EXCLUDED(OP_Pow)
  bindFusedMember(SD_FUSED_MEMBER(FUSED_POW), "Pow", binary);
#endif
}

#undef SD_FUSED_MEMBER

#endif  // NOT_EXCLUDED(OP_fused_elementwise_chain)

// One operand read of a FUSED member body in canonical form (fusedExtraTargetBodyMismatch): the operand position it
// reads -- the row's inputs, then its scalars, the order a FusedBindingProfile binds -- and whether it reads that
// operand as a T value of the call.
struct FusedBodyOperand {
  int position = -1;
  bool storage = false;
};

// Whether node `k` of `row`'s body is an operand read, and which:
//  - INPUT k of the wired arity is operand k, a T (a chain holds every operand in its one storage type);
//  - INPUT numInputs + j is bound j's compare word (KernelSpec::scalarBoundCompareInputs), which compares as the bound
//    it pairs with: a chain's clip bounds arrive already rounded to T (FUSED_CLIP's binding), compare = value, the
//    tensor form planKernelExprMap states;
//  - an unscoped STORAGE_ROUND of an operand read is that operand as a T (static_cast<T>, roundToStorage);
//  - a bare SCALAR_PARAM j is operand numInputs + j unrounded, which no T operand equals.
bool fusedBodyOperand(const KernelSpec& row, int32_t k, FusedBodyOperand& operand) {
  const auto& nodes = row.body.nodes();
  if (k < 0 || static_cast<size_t>(k) >= nodes.size()) return false;
  const ExprNode& node = nodes[static_cast<size_t>(k)];
  if (node.op == ExprOp::INPUT) {
    if (node.index >= 0 && node.index < row.numInputs) {
      operand = FusedBodyOperand{node.index, true};
      return true;
    }
    for (size_t j = 0; j < row.scalarBoundCompareInputs.size() && j < row.scalarBoundInputs.size(); ++j) {
      if (row.scalarBoundCompareInputs[j] != node.index) continue;
      operand = FusedBodyOperand{row.scalarBoundInputs[j], true};
      return true;
    }
    return false;
  }
  if (node.op == ExprOp::SCALAR_PARAM) {
    if (node.index < 0) return false;
    operand = FusedBodyOperand{row.numInputs + node.index, false};
    return true;
  }
  if (node.op == ExprOp::STORAGE_ROUND && node.computeType == DataType::UNKNOWN && !node.noContraction) {
    FusedBodyOperand inner;
    if (!fusedBodyOperand(row, node.a, inner)) return false;
    operand = FusedBodyOperand{inner.position, true};
    return true;
  }
  return false;
}

// Leaves whose meaning is an index into the row's own operand list or call arguments other than INPUT /
// SCALAR_PARAM, or into an auxiliary table: two rows' bookkeeping for them is not compared, so the proof refuses them.
bool fusedBodyLeafUnproven(ExprOp op) {
  switch (op) {
    case ExprOp::INPUT:
    case ExprOp::SCALAR_PARAM:
    case ExprOp::INPUT_SHIFTED:
    case ExprOp::INPUT_GATHER:
    case ExprOp::INPUT_LAST_AXIS_AT:
    case ExprOp::INPUT_EXTENT:
    case ExprOp::ARG_PARAM:
    case ExprOp::SCALAR_INTEGRAL:
    case ExprOp::BOUNDED_LOOP:
      return true;
    default:
      return false;
  }
}

class FusedBodyComparison {
 public:
  FusedBodyComparison(const KernelSpec& target, const KernelSpec& extra) : target_(target), extra_(extra) {}

  // "" when node t of the target's body and node e of the extraTarget's state the same value, else the first difference.
  std::string compare(int32_t t, int32_t e) {
    if (t < 0 || e < 0) return t == e ? "" : "a child is present on one side only";
    if (!compared_.insert({t, e}).second) return "";
    FusedBodyOperand a, b;
    const bool aOperand = fusedBodyOperand(target_, t, a);
    const bool bOperand = fusedBodyOperand(extra_, e, b);
    if (aOperand || bOperand) {
      if (aOperand != bOperand) return at(t, e, "an operand read against a computed value");
      if (a.position != b.position)
        return at(t, e, "operand " + std::to_string(a.position) + " against operand " + std::to_string(b.position));
      if (a.storage != b.storage)
        return at(t, e, "operand " + std::to_string(a.position) + " is rounded to T on one side only");
      return "";
    }
    const ExprNode& x = target_.body.nodes()[static_cast<size_t>(t)];
    const ExprNode& y = extra_.body.nodes()[static_cast<size_t>(e)];
    if (fusedBodyLeafUnproven(x.op) || fusedBodyLeafUnproven(y.op))
      return at(t, e, "reads an operand or table the proof does not map");
    uint64_t xf = 0, yf = 0;
    std::memcpy(&xf, &x.f, sizeof(xf));
    std::memcpy(&yf, &y.f, sizeof(yf));
    if (x.op != y.op || x.index != y.index || xf != yf || x.computeType != y.computeType ||
        x.noContraction != y.noContraction || x.positionCarrierConst != y.positionCarrierConst ||
        x.computeCastConst != y.computeCastConst)
      return at(t, e, "the nodes differ");
    for (const auto& child : {std::make_pair(x.a, y.a), std::make_pair(x.b, y.b), std::make_pair(x.c, y.c)}) {
      std::string why = compare(child.first, child.second);
      if (!why.empty()) return why;
    }
    return "";
  }

 private:
  std::string at(int32_t t, int32_t e, const std::string& what) const {
    return "target node " + std::to_string(t) + " (op " +
           std::to_string(static_cast<int>(target_.body.nodes()[static_cast<size_t>(t)].op)) + ") against node " +
           std::to_string(e) + " (op " +
           std::to_string(static_cast<int>(extra_.body.nodes()[static_cast<size_t>(e)].op)) + "): " + what;
  }

  const KernelSpec& target_;
  const KernelSpec& extra_;
  std::set<std::pair<int32_t, int32_t>> compared_;
};

// The proof's own controls, at every catalog init before any extraTarget binds: a row that differs from a binary
// target only in its operand bookkeeping (a storage-rounded scalar for a T input) must pass, and each kind of
// difference the proof states must be refused -- an unrounded scalar, swapped operands, another operation, a constant
// for an operand. A proof that accepted any of these could bind a row whose math differs.
void requireFusedBodyProofControls() {
  const auto row = [](int inputs, const std::function<Expr(ExprGraph&)>& body) {
    KernelSpec spec;
    spec.name = "fused-body-proof-control";
    spec.numInputs = inputs;
    spec.body.setRoot(body(spec.body));
    spec.hasBody = true;
    return spec;
  };
  const KernelSpec binary = row(2, [](ExprGraph& g) { return sdMax(g.input(0), g.input(1)); });
  const KernelSpec rounded = row(1, [](ExprGraph& g) { return sdMax(g.input(0), storageRound(g.scalarParam(0))); });
  const KernelSpec unrounded = row(1, [](ExprGraph& g) { return sdMax(g.input(0), g.scalarParam(0)); });
  const KernelSpec swapped = row(2, [](ExprGraph& g) { return sdMax(g.input(1), g.input(0)); });
  const KernelSpec other = row(2, [](ExprGraph& g) { return sdMin(g.input(0), g.input(1)); });
  const KernelSpec constant = row(2, [](ExprGraph& g) { return sdMax(g.input(0), g.c(0.0)); });
  const auto require = [](bool holds, const char* what) {
    if (holds) return;
    const std::string message = std::string("kernelspec FUSED extraTarget body proof control failed: ") + what;
    THROW_EXCEPTION(message.c_str());
  };
  require(fusedExtraTargetBodyMismatch(binary, rounded).empty(), "a storage-rounded scalar must equal a T input");
  require(!fusedExtraTargetBodyMismatch(binary, unrounded).empty(), "an unrounded scalar must differ from a T input");
  require(!fusedExtraTargetBodyMismatch(binary, swapped).empty(), "swapped operands must differ");
  require(!fusedExtraTargetBodyMismatch(binary, other).empty(), "another operation must differ");
  require(!fusedExtraTargetBodyMismatch(binary, constant).empty(), "a constant must differ from an operand");
}

}  // namespace

std::string fusedExtraTargetBodyMismatch(const KernelSpec& target, const KernelSpec& extra) {
  const std::string where = extra.name + " against FUSED target " + target.name;
  if (!target.hasBody || !extra.hasBody) return where + ": a side has no body";
  if (target.body.outputCount() != 1 || extra.body.outputCount() != 1) return where + ": a body has several outputs";
  FusedBodyComparison comparison(target, extra);
  const std::string why = comparison.compare(target.body.rootIndex(), extra.body.rootIndex());
  return why.empty() ? "" : where + ": " + why;
}

void registerFusedMemberKernelSpecs() {
  registerFusedMemberSpecs();
#if NOT_EXCLUDED(OP_fused_elementwise_chain)
  bindFusedMembers();
#endif
}

void registerFusedExtraTargetKernelSpecs() {
  requireFusedBodyProofControls();
#if NOT_EXCLUDED(OP_fused_elementwise_chain)
  using namespace sd::ops::helpers;
  auto bind = [](int code, const char* extraName) {
    std::string err;
    if (!KernelSpecRegistry::getInstance().bindFusedExtraTarget(code, extraName, &err)) {
      const std::string message = "kernelspec FUSED extraTarget binding failed: " + err;
      THROW_EXCEPTION(message.c_str());
    }
  };
  // Each row below states the same equation, over the same operands, as the
  // row already bound to this code: bindFusedExtraTarget proves it node for
  // node (fusedExtraTargetBodyMismatch) and fails catalog init on any
  // difference. A scalar op's operand input and a declarable's
  // storage-rounded tArg are the one operand they both read.
  // RELU6's legacy body and the modern row both read the op's own threshold
  // tArg, whatever value it admits (ADR-0141 Sec.1 Item 3: resolveFusedMember
  // in FusionPass.cpp carries that tArg as the member's
  // FUSED_SECONDARY_CONSTANT value, consumed through fusedChainStep's `s`
  // parameter -- the same role this file binds for both admission paths
  // above), so the two rows read the same value for every threshold, not
  // just +0.
#if NOT_EXCLUDED(OP_selu)
  bind(FUSED_SELU, "selu");
#endif
#if NOT_EXCLUDED(OP_softplus)
  bind(FUSED_SOFTPLUS, "softplus");
#endif
#if NOT_EXCLUDED(OP_softsign)
  bind(FUSED_SOFTSIGN, "softsign");
#endif
#if NOT_EXCLUDED(OP_hardtanh)
  bind(FUSED_HARDTANH, "hardtanh");
#endif
#if NOT_EXCLUDED(OP_relu6)
  bind(FUSED_RELU6, "relu6");
#endif
  // The legacy SCALAR / TRANSFORM_SAME rows that run a bound member's functor (legacy_ops.h SCALAR_OPS 39 RELU, 6
  // MaxPairwise, 13 MinPairwise; TRANSFORM_SAME ClipByValue) and the lrelu declarable (applyScalar(LeakyRELU, alpha)).
  // A call resolves its legacy row by (family, opNum), never by name, so these rows are members of their FUSED code
  // only through these binds, each proven to state the code's equation.
#if NOT_EXCLUDED(OP_relu)
  bind(FUSED_RELU, "scalar/RELU");
#endif
#if NOT_EXCLUDED(OP_maximum)
  bind(FUSED_MAX, "scalar/MaxPairwise");
#endif
#if NOT_EXCLUDED(OP_minimum)
  bind(FUSED_MIN, "scalar/MinPairwise");
#endif
#if NOT_EXCLUDED(OP_lrelu)
  bind(FUSED_LEAKY_RELU, "lrelu");
#endif
#if NOT_EXCLUDED(OP_clipbyvalue)
  bind(FUSED_CLIP, "transform_same/ClipByValue");
#endif
  // legacy_ops.h SCALAR_OPS 7 ELU: eluEquation(x, y), y the scalar operand, the elu declarable's equation over its
  // storage-rounded alpha tArg. Legacy TRANSFORM_STRICT Sigmoid / Tanh / HardSigmoid need no bind: their tuples
  // resolve to the sigmoid / tanh / hardsigmoid rows (legacyAlias), which are their codes' targets.
#if NOT_EXCLUDED(OP_elu)
  bind(FUSED_ELU, "scalar/ELU");
#endif
  // The binary members' other rows. legacy_ops.h SCALAR_OPS 0 Add, 1 Subtract, 2 Multiply, 3 Divide, 4 ReverseDivide,
  // 5 ReverseSubtract, 15 Mod, 20 FloorDiv, 22 SquaredSubtract, 26 Atan2 and 31 Pow are rows of their own (input 1 is
  // LegacyScalarOp's y, the member's secondary, read as one element); PAIRWISE_TRANSFORM 4 Pow has no declarable to
  // alias its tuple onto; realdiv is divide's functor (realdiv.cpp). Each states its code target's equation over the
  // same operands. The other pairwise tuples resolve to their codes' targets (legacyAlias, requirePairwiseAlias), as
  // scalar 6 / 13 resolve to the binds above and 35 is FUSED_LEAKY_RELU's target.
#if NOT_EXCLUDED(OP_add)
  bind(FUSED_ADD, "scalar/Add");
#endif
#if NOT_EXCLUDED(OP_subtract)
  bind(FUSED_SUB, "scalar/Subtract");
#endif
#if NOT_EXCLUDED(OP_multiply)
  bind(FUSED_MUL, "scalar/Multiply");
#endif
#if NOT_EXCLUDED(OP_divide)
  bind(FUSED_DIV, "scalar/Divide");
#endif
#if NOT_EXCLUDED(OP_divide) && NOT_EXCLUDED(OP_realdiv)
  bind(FUSED_DIV, "realdiv");
#endif
#if NOT_EXCLUDED(OP_reversedivide)
  bind(FUSED_REVERSE_DIV, "scalar/ReverseDivide");
#endif
#if NOT_EXCLUDED(OP_reversesubtract)
  bind(FUSED_REVERSE_SUB, "scalar/ReverseSubtract");
#endif
#if NOT_EXCLUDED(OP_mod)
  bind(FUSED_MOD, "scalar/Mod");
#endif
#if NOT_EXCLUDED(OP_floordiv)
  bind(FUSED_FLOORDIV, "scalar/FloorDiv");
#endif
#if NOT_EXCLUDED(OP_squaredsubtract)
  bind(FUSED_SQUARED_SUB, "scalar/SquaredSubtract");
#endif
#if NOT_EXCLUDED(OP_tf_atan2)
  bind(FUSED_ATAN2, "scalar/Atan2");
#endif
#if NOT_EXCLUDED(OP_Pow)
  bind(FUSED_POW, "scalar/Pow");
  bind(FUSED_POW, "pairwise/Pow");
#endif
#endif  // NOT_EXCLUDED(OP_fused_elementwise_chain)
}

bool isFusedElementwiseChainRow(const KernelSpec* row) {
  return row != nullptr && row == KernelSpecRegistry::getInstance().find("fused_elementwise_chain");
}

bool hasKernelExprMapProgram(const KernelSpec* row) {
  // usesOffsetRead rows (e.g. cross: a length-3 stencil read via
  // ExprGraph::inputShifted(), never the output's own flat position) are
  // truthfully per-element bodies for category/admission purposes, but they
  // are NOT a same-position MAP program: treating one as a fusable chain
  // member here would let a shifted-read op merge into fused_elementwise_
  // chain's same-position composite representation. Veto defensively,
  // mirroring FusionPass.cpp's isElementwiseSlot() OP_TRAIT_OFFSET_READ veto
  // for consumers that hold a KernelSpec* instead of a NativeSlot.
  if (row != nullptr && row->usesOffsetRead) return false;
  return isKexprCoveredRow(row) || (row != nullptr && row->hasBody && row->indexSpaceInput >= 0) ||
         isFusedElementwiseChainRow(row);
}

bool isIndexSpaceMap(const KernelSpec* row) {
  return row != nullptr && row->hasBody && row->indexSpaceInput >= 0 && !row->usesOffsetRead;
}

FusedElementwiseChainProgram describeFusedElementwiseChain(
    const KernelSpec* row, const LongType* codes, int numCodes,
    const double* tArgs, int numTArgs, int tensorInputs, DataType storage,
    const bool* secondaryIsConstant, const double* secondaryConstants) {
  FusedElementwiseChainProgram result;
  auto reject = [&](std::string reason) {
    result.reason = std::move(reason);
    return result;
  };
  if (!isFusedElementwiseChainRow(row)) return reject("not a fused-chain row");
  if (codes == nullptr || numCodes < 1 || numCodes > ops::helpers::FUSED_CHAIN_MAX_OPS)
    return reject("fused-chain member count is outside its native contract");
  if (!ops::helpers::isFusedChainStorageType(storage)) return reject("unsupported fused-chain storage type");
  const auto& registry = KernelSpecRegistry::getInstance();
  const auto profiles = registry.fusedBindings();
  result.spec = *row;
  result.spec.category = KernelCategory::UNARY_ELEMENTWISE;
  if (tensorInputs < 1) return reject("fused-chain input 0 is required");
  result.spec.numInputs = tensorInputs;
  result.spec.alignments.assign(static_cast<size_t>(tensorInputs), KernelOperandAlignment::TRAILING);
  result.spec.alignments[0] = KernelOperandAlignment::SAME_SHAPE;
  result.spec.dtypes = kernelDTypeBit(storage);
  result.spec.scalars.clear();
  result.spec.signatures = {builtinNativeFloatSignature(tensorInputs)};
  result.spec.body = ExprGraph();
  result.spec.hasBody = true;
  auto& graph = result.spec.body;
  Expr chain = graph.input(0);
  int nextInput = 1;
  auto scalar = [&](double value) {
    // Bind the original double directly through native T's constructor.
    // HALF/BFLOAT16 use floatRoundedToOdd for this conversion: prematurely
    // creating an f32 scalar can double-round either side of a low-type tie.
    // roundToStorage leaves a DOUBLE scalar at its original value.
    value = roundToStorage(value, storage);
    const int ordinal = static_cast<int>(result.scalars.size());
    result.scalars.push_back(value);
    result.spec.scalars.push_back(ScalarParamSpec{"member_" + std::to_string(ordinal), ordinal, value, true});
    // Native binds constant secondaries, clip bounds and fixed parameters as T
    // before the member computes (including FloorDiv's double computation).
    // Keep this storage boundary outside the member's compute-width scope.
    const Expr parameter = graph.scalarParam(ordinal);
    const Expr rounded = storageRound(parameter);
    // The NATIVE_FLOAT contract's held-as type (ElementTypeTable.h): FLOAT32
    // for every narrower float, DOUBLE for DOUBLE.
    const DataType storageComputeType = elementTypeInfo(storage).heldAs;
    graph.setNodePolicy(parameter, storageComputeType, false);
    graph.setNodePolicy(rounded, storageComputeType, true);
    return rounded;
  };
  for (int m = 0; m < numCodes; ++m) {
    const FusedBindingProfile* profile = nullptr;
    for (const auto& candidate : profiles)
      if (codes[m] == candidate.code) { profile = &candidate; break; }
    if (profile == nullptr || (profile->storage & kernelDTypeBit(storage)) == 0)
      return reject("unbound fused member " + std::to_string(codes[m]));
    const KernelSpec* member = registry.findFused(profile->code);
    if (!member || !member->hasBody) return reject("fused member has no KernelSpec body");
    bool consumesSecondary = false;
    auto needsSecondary = [&](const std::vector<FusedOperandBinding>& bindings) {
      for (const auto& binding : bindings)
        if (binding.role == FusedOperandRole::SECONDARY) consumesSecondary = true;
    };
    needsSecondary(profile->inputs);
    needsSecondary(profile->scalars);
    // The helper, rather than a second backend list of member codes, owns
    // which native members require the secondary ABI.
    consumesSecondary = consumesSecondary || ops::helpers::isBinaryFusedOp(
        static_cast<ops::helpers::FusedElemOp>(profile->code));
    const bool constantSecondary = consumesSecondary && secondaryIsConstant && secondaryIsConstant[m];
    if (constantSecondary && !secondaryConstants) return reject("missing fused member secondary constant");
    const int secondary = consumesSecondary && !constantSecondary ? nextInput++ : -1;
    const Expr secondaryValue = constantSecondary ? scalar(secondaryConstants[m]) :
                                secondary >= 0 ? graph.input(secondary) : Expr();
    auto bind = [&](const FusedOperandBinding& binding) -> Expr {
      switch (binding.role) {
        case FusedOperandRole::CHAIN_VALUE: return chain;
        case FusedOperandRole::SECONDARY: return secondaryValue;
        case FusedOperandRole::CLIP_MIN: return scalar(tArgs[0]);
        case FusedOperandRole::CLIP_MAX: return scalar(tArgs[1]);
        case FusedOperandRole::FIXED: return scalar(binding.value);
      }
      return {};
    };
    bool needsClip = false;
    for (const auto* bindings : {&profile->inputs, &profile->scalars})
      for (const auto& binding : *bindings)
        needsClip = needsClip || binding.role == FusedOperandRole::CLIP_MIN ||
                    binding.role == FusedOperandRole::CLIP_MAX;
    if (needsClip && (tArgs == nullptr || numTArgs < 2 || !(tArgs[0] < tArgs[1])))
      return reject("fused clip needs ascending native bounds");
    std::vector<Expr> inputs, scalars;
    for (const auto& binding : profile->inputs) inputs.push_back(bind(binding));
    for (const auto& binding : profile->scalars) scalars.push_back(bind(binding));
    // A compare row's compare words (KernelSpec::scalarBoundCompareInputs, ADR-0194 BOUND_WORDS) are body inputs
    // numInputs + k past the wired arity (KernelSpec::validate pins that ordinal), paired with scalarBoundInputs[k].
    // The chain's bounds are already T (fusedChainStep compares v against T clipMin/clipMax), so each compare word is
    // its bound's own value: the tensor form's alias (planKernelExprMap, compare = value). Without this the member
    // body's INPUT(numInputs + k) read past the bound list (vector::_M_range_check in the registration cross-check).
    for (size_t k = 0; k < member->scalarBoundCompareInputs.size(); ++k) {
      if (k >= member->scalarBoundInputs.size() ||
          member->scalarBoundCompareInputs[k] != static_cast<int>(inputs.size()))
        return reject(member->name + " compare word " + std::to_string(k) + " is not body input numInputs + k");
      const int boundOrdinal = member->scalarBoundInputs[k];
      if (boundOrdinal < 0 || static_cast<size_t>(boundOrdinal) >= profile->inputs.size())
        return reject(member->name + " compares a scalar bound the fused member does not bind");
      inputs.push_back(inputs[static_cast<size_t>(boundOrdinal)]);
    }
    const KernelTypeSignature* signature = nullptr;
    for (const auto& candidate : member->signatures)
      if (!candidate.inputs.empty() && (candidate.inputs[0] & kernelDTypeBit(storage)) != 0 &&
          candidate.bodyDescribes) { signature = &candidate; break; }
    if (!signature) return reject("fused member has no described native dtype signature");
    // Held-as type (ElementTypeTable.h) unless the signature's own described
    // compute type is DOUBLE.
    const DataType memberType = signature->compute == KernelComputeType::DOUBLE
                                    ? DataType::DOUBLE
                                    : elementTypeInfo(storage).heldAs;
    // Clone tokens only. Every equation, including intermediate storage
    // rounding and exceptional-value behavior, remains owned by its member row.
    std::vector<Expr> nodes;
    for (const ExprNode& node : member->body.nodes()) {
      const size_t firstNode = graph.nodes().size();
      Expr value;
      if (node.op == ExprOp::INPUT) value = inputs.at(static_cast<size_t>(node.index));
      else if (node.op == ExprOp::SCALAR_PARAM) value = scalars.at(static_cast<size_t>(node.index));
      // INPUT_GATHER (ADR-0134/0141): unlike plain INPUT just above, there is no sound remapping for its
      // gather.inputOrdinal here. FusedOperandRole (KernelSpec.h) is exhaustively CHAIN_VALUE / SECONDARY /
      // CLIP_MIN / CLIP_MAX / FIXED -- a fused_elementwise_chain member reads only the running chain
      // scalar plus a handful of constants, never a second addressable tensor operand, so `inputs` above
      // never holds anything INPUT_GATHER could legitimately read through: inputGather() needs a real
      // dispatch-kernel tensor ordinal, and every `inputs` entry here is an already-resolved Expr (a chain
      // value or a constant), not one. A fused member whose body needs a runtime-indexed tensor read is
      // not expressible as a fused_elementwise_chain member at all, so this declines explicitly rather
      // than fall into the generic arity path below and report a misleading "invalid arity".
      else if (node.op == ExprOp::INPUT_GATHER)
        return reject("fused member body uses INPUT_GATHER, which needs a real tensor operand that "
                       "FusedOperandRole has no binding for");
      // INPUT_SHIFTED reads a shifted coordinate of a tensor operand, which
      // the same role table has no binding for either.
      else if (node.op == ExprOp::INPUT_SHIFTED)
        return reject("fused member body uses INPUT_SHIFTED, which needs a real tensor operand that "
                       "FusedOperandRole has no binding for");
      // A loop body is its own graph, so its operand leaves cannot name the
      // resolved chain Exprs this inlining substitutes for INPUT/SCALAR_PARAM.
      else if (node.op == ExprOp::BOUNDED_LOOP &&
               exprGraphReadsOperands(member->body.loopBody(static_cast<int32_t>(nodes.size())).body))
        return reject("fused member loop body reads an operand the inlined chain has no binding for");
      // Every other node, payload included, is the shared structural copy.
      else
        value = copyExprNode(graph, member->body, static_cast<int32_t>(nodes.size()),
                             [&nodes](int32_t k) { return nodes.at(static_cast<size_t>(k)); }, copyLoopBodyVerbatim);
      for (size_t i = firstNode; i < graph.nodes().size(); ++i)
        graph.setNodePolicy(Expr(&graph, static_cast<int32_t>(i)),
                            node.computeType != DataType::UNKNOWN ? node.computeType : memberType,
                            node.noContraction);
      nodes.push_back(value);
    }
    chain = storageRound(nodes.at(static_cast<size_t>(member->body.rootIndex())));
    graph.setNodePolicy(chain, memberType, true);
  }
  if (nextInput != tensorInputs) return reject("fused-chain secondary count differs from native ABI");
  graph.setRoot(chain);
  const std::string invalid = graph.validate();
  if (!invalid.empty()) return reject(invalid);
  return result;
}

}  // namespace kernelspec
}  // namespace sd
