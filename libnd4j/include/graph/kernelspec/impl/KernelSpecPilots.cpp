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
#include <graph/kernelspec/ActivationMulSignature.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/KernelSpecSideLoader.h>
#include <graph/kernelspec/PromotedValueOutputSignature.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <graph/kernelspec/impl/KernelSpecBuiltinRegistration.h>
#include <graph/kernelspec/impl/KernelSpecUpdaterScatterRows.h>
#include <ops/declarable/OpDescriptor.h>
#include <system/op_boilerplate.h>
#include <system/op_enums.h>

#include <exception>
#include <limits>
#include <mutex>

// Shared production expression specs (ADR-0116). Runtime emitters resolve them
// by canonical OpDescriptor hash; names and aliases are authoring/diagnostic
// metadata only. Registration is explicit and idempotent.
//
// Each spec carries the same NOT_EXCLUDED(OP_name) guard as its op's generic
// implementation, so a selective build compiles out exactly the specs whose ops
// it omits. Every spec that is compiled in must register: a missing canonical op
// or a trait/validation mismatch is a catalog defect, never a skip.

namespace sd {
namespace kernelspec {

namespace {

// A REDUCTION row's arg convention and expansion (KernelSpec.h ReduceArgSpec).
ReduceArgSpec reduceArgSpec(ReduceAxesArg axes, ReduceKeepDimsArg keepDims, bool emptyAxesIsIdentity = false,
                            bool biasCorrectedArg = false, ReduceExpansion expansion = ReduceExpansion::NONE,
                            ExprGraph indexMap = {}) {
  ReduceArgSpec spec;
  spec.axes = axes;
  spec.keepDims = keepDims;
  spec.emptyAxesIsIdentity = emptyAxesIsIdentity;
  spec.biasCorrectedArg = biasCorrectedArg;
  spec.expansion = expansion;
  spec.indexMap = std::move(indexMap);
  return spec;
}

// reduce_variance / reduce_stdev over float storage: both wrap the same
// SummaryStatsData (n/mean/M2) accumulator as the legacy STATS rows'
// summaryStatsSignature. reduceVariance.cpp/reduceStDev.cpp's shape fn picks
// DataTypeUtils::pickFloatingType(X); for a real/floating X, pickFloatingType
// returns X unchanged (isR(X) is true), so Z == X -- SAME_AS_INPUT0, the
// builder default, mirroring summaryStatsSignature() exactly.
KernelTypeSignature reduceMomentsFloatSignature() {
  KernelTypeSignature signature;
  signature.inputs = {KDT_FLOAT_TYPES};
  signature.output = KDT_FLOAT_TYPES;
  signature.compute = KernelComputeType::DOUBLE;
  signature.bodyDescribes = true;
  return signature;
}

// reduce_variance / reduce_stdev over an integer/bool input: both wrap the
// same SummaryStatsData (n/mean/M2) accumulator as the legacy STATS rows
// (KernelSpecOpTable.cpp's summaryStatsMixedInputSignature), which already
// runs in double for any X (reduceVariance.cpp/reduceStDev.cpp DECLARE_TYPES:
// input ANY, output ALL_FLOATS). An integer/bool X converts to double exactly
// the way native's own static_cast<double> does. For a non-real X,
// pickFloatingType(X) returns Environment::defaultFloatDataType() -- a single
// fixed float dtype chosen by native, not a value the caller selects -- but
// that resolved dtype is always a member of KDT_FLOAT_TYPES, so ANY_IN_MASK
// describes it accurately (same pattern as summaryStatsMixedInputSignature).
KernelTypeSignature reduceMomentsMixedInputSignature() {
  KernelTypeSignature signature;
  signature.inputs = {KDT_INTEGER_TYPES | KDT_BOOL};
  signature.output = KDT_FLOAT_TYPES;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.compute = KernelComputeType::DOUBLE;
  signature.bodyDescribes = true;
  return signature;
}

// The note a same-mode REDUCTION row
// (reduce_sum/max/min/prod) attaches to its bool variant. setSameMode(true)
// makes Z == X for bool X too (ops.h DECLARE_REDUCE_OP comments: "every
// float, integer and BOOL X"), and native's bool accumulation runs through
// AggregateType<bool>::type's own C++ promote-then-truncate rule (bool+bool
// promotes to int, then truncates back to bool on store, at EVERY
// accumulation step since the accumulator variable itself is declared bool,
// not just on the final result) -- which is bit-for-bit identical to a
// running OR for SUM and a running AND for PROD, not a 1-bit wraparound.
// reduceProgramOf's contract overload (ReduceContract.cpp) resolves exactly
// that: a BOOL accumulator turns SUM->MAX and PROD->MIN, rewriting the
// pass's start to the new monoid's identity. A lane whose compute machinery
// folds that resolved monoid on its own integer/i1 storage (CPU-MLIR's
// cpuReduceContractTypeReason) is folding real behavior, through the same
// shared KernelTemplates.h admitReduce/emitReduce call sites every lane
// already uses -- never a per-lane one-off bool kernel. The signature is
// therefore body-described (builtinDescribedBoolSignature) and the dtype
// mask includes KDT_BOOL.
constexpr const char* kReduceSameModeBoolNote =
    "the same reduction functor in bool storage, following AggregateType<bool>'s own "
    "promote-then-truncate accumulation -- expressed by reduceProgramOf's contract overload, "
    "which resolves the accumulator's SUM/PROD monoid to the equivalent MAX/MIN (bool OR/AND) "
    "(ADR-0141)";

// reduce_mean / reduce_norm1 / reduce_norm2 / reduce_norm_max /
// reduce_sqnorm over float storage. reduceMean.cpp and its siblings pick
// DataTypeUtils::pickFloatingType(X); for a real/floating X that returns X
// unchanged, so Z == X -- SAME_AS_INPUT0, builtinNativeFloatSignature's shape
// exactly. These fold through reduce_float.hpp's own InterType (FLOAT32 for
// HALF/BFLOAT16/FLOAT32, DOUBLE for DOUBLE storage) -- NATIVE_FLOAT, not the
// always-DOUBLE SummaryStatsData accumulator reduceMomentsFloatSignature
// states for the Welford (moments/variance/stdev) rows above. No new helper
// is needed for this case: builtinNativeFloatSignature(1) already states it.

// argmax / argmin over a bool input. The declarable ops reject bool
// (argmax.cpp DECLARE_TYPES: {ALL_FLOATS, ALL_INTS}); only the aliased legacy
// IndexReduce instantiates a bool X (SD_COMMON_TYPES), ranking 0/1 values in
// bool. The index-reduction claim compares in a float or integer X only (and
// CPU-MLIR's cpuReduceContractTypeReason folds "positions over floating or
// integer values only"), so this variant stays undescribed and the rows' swept
// dtype masks stop at the float and integer types.
KernelTypeSignature reduceIndexBoolSignature() {
  return undescribedReduceIndexSignature(
      KDT_BOOL,
      "legacy IndexReduce over bool X (the declarable argmax/argmin reject bool) -- not a float or integer "
      "comparison the index-reduction claim states");
}

// argamax / argamin order elements by |x|. The index fold reads this key (ReduceArgSpec::indexMap): a
// strictly DECREASING function of the magnitude that never leaves the compute type, so argamax folds it as
// ARGMIN and argamin as ARGMAX, and the first-extreme tie-break picks the same position native does.
// abs(x) cannot be the key: under INTEGRAL compute ABS is sd_abs<T, T> (KernelExpr.h), whose result for a
// signed minimum is that minimum, so |MIN| -- the largest magnitude the type holds -- would rank below every
// other element. Native IndexAbsoluteMax / IndexAbsoluteMin order through sd_magnitude instead (ops.h).
//   - float and signed integer compute: -|x| (x itself when negative, -x otherwise). A non-negative x
//     negates without overflow, so the key spans [MIN, 0] exactly. NaN stays NaN, which no comparison
//     selects (native's candidate > held), and +-0 tie.
//   - unsigned compute (UINT32 / UINT64 at their own width): MAX - x, with MAX = 0 - 1 wrapped; -x would
//     wrap every nonzero x above zero.
// The graph carries no dtype, so the branch is chosen by (0 - 1) < 0 in the compute type's own arithmetic:
// true exactly for a signed or float compute type. INT8 / INT16 / UINT8 / UINT16 compute at INT32
// (integral promotion), where the signed branch is exact for every stored value.
ExprGraph magnitudeDescendingKey() {
  return exprGraphOf([](ExprGraph& g) {
    const Expr x = g.input(0);
    const Expr zero = g.c(0.0);
    const Expr allOnes = zero - g.c(1.0);
    const Expr signedCompute = allOnes < zero;
    return select(x < zero, x, select(signedCompute, -x, allOnes - x));
  });
}


// add / subtract / multiply / divide over operands of different dtypes
// (generic/broadcastable/{add,subtract,multiply,divide}.cpp: DECLARE_TYPES ANY in, ANY / INHERIT out). Each input whose
// dtype differs from z's is cast to z first (`x->cast(z->dataType())`: Assign, sd_cast), then the single-type kernel
// runs in z: the OUTPUT compute contract (convertInputsToOutput) -- NATIVE_FLOAT at a float z, INTEGRAL at an integer or
// bool z. One signature pair per input-0 dtype t, input 1 any OTHER common dtype, so no (t, t) tuple is stated twice --
// the same-type signatures keep those -- no two pairs share an input-0 dtype, and a pair's two outputs are disjoint.
KernelSpecBuilder& withMixedOperandSignatures(KernelSpecBuilder& builder) {
  for (uint32_t bit = 1u; bit <= static_cast<uint32_t>(KDT_U64); bit <<= 1) {
    if ((static_cast<uint32_t>(KDT_COMMON_TYPES) & bit) == 0) continue;
    KernelTypeSignature signature;
    signature.inputs = {bit, static_cast<uint32_t>(KDT_COMMON_TYPES) & ~bit};
    signature.sameInputTypes = false;
    signature.output = KDT_FLOAT_TYPES;
    signature.outputRule = KernelOutputRule::ANY_IN_MASK;
    signature.compute = KernelComputeType::OUTPUT;
    signature.bodyDescribes = true;
    signature.note = "operands of different dtypes: each is cast to the float output type, then the body runs in that "
                     "type's NATIVE_FLOAT contract (broadcastable op's x->cast(z->dataType()))";
    builder.signature(signature);
    signature.output = KDT_INTEGER_TYPES | KDT_BOOL;
    signature.note = "operands of different dtypes: each is cast (sd_cast) to the integer or bool output type, then the "
                     "body runs in that type's INTEGRAL contract (broadcastable op's x->cast(z->dataType()))";
    builder.signature(signature);
  }
  return builder;
}

void registerAll() {
  using ops::OP_TRAIT_ACTIVATION;
  using ops::OP_TRAIT_BACKWARD;
  using ops::OP_TRAIT_BINARY_ELEMENTWISE;
  using ops::OP_TRAIT_FULLY_WRITING;
  using ops::OP_TRAIT_NORMALIZATION;
  using ops::OP_TRAIT_REDUCTION;
  using ops::OP_TRAIT_TERNARY_ELEMENTWISE;
  using ops::OP_TRAIT_UNARY_ELEMENTWISE;

  std::string err;
  auto require = [&err](bool ok) {
    if (!ok) {
      const std::string message = "kernelspec builtin registration failed: " + err;
      THROW_EXCEPTION(message.c_str());
    }
  };
  // DSP resolves a Java legacy op to a plan-owned Legacy*Op wrapper whose slot
  // opHash is legacyOpIdentityHash(family, opNum). Alias it only to the spec
  // whose declarable op runs that same legacy kernel with the same traits.
  auto legacyAlias = [&err](int family, int opNum, const char* specName) {
    return addLegacyDescriptorAlias(family, opNum, specName, &err);
  };

  constexpr uint32_t kFloatTypes = KDT_F32 | KDT_F16 | KDT_BF16 | KDT_F64;
  // add / subtract / multiply wrap modulo 2^bits in integer storage; maximum,
  // minimum and relu's compare-and-select are exact there. Each also states
  // that integer instantiation (builtinIntegerSignature).

#if NOT_EXCLUDED(OP_add)
  require(withMixedOperandSignatures(KernelSpecBuilder("add")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES)
              .signature(builtinNativeFloatSignature(2))
              .signature(builtinIntegerSignature(2)))
              // sd_add is sd_wrapping_add (templatemath.h): an integer sum wraps modulo 2^bits.
              .integerOverflow(IntegerOverflow::MODULAR)
              .body([](ExprGraph& g) { return g.input(0) + g.input(1); })
              .registerSpec(&err));
  // The legacy pairwise slot runs this same functor (pairwise::Add).
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::Add, "add"));
#endif
#if NOT_EXCLUDED(OP_add_inplace)
  // add_inplace (llm_compat_ops.cpp): accumulator->applyPairwiseTransform(
  // pairwise::Add, input, output, nullptr) after an empty-input early-out --
  // the exact same pairwise::Add functor as "add" above, just float-only
  // (DECLARE_TYPES(add_inplace): ALL_FLOATS in/out) and always writing in
  // place. Reuses "add"'s body rather than a second copy of the equation.
  require(KernelSpecBuilder("add_inplace")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes)
              .signature(builtinNativeFloatSignature(2))
              .body([](ExprGraph& g) { return g.input(0) + g.input(1); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_subtract)
  require(withMixedOperandSignatures(KernelSpecBuilder("subtract")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES)
              .signature(builtinNativeFloatSignature(2))
              .signature(builtinIntegerSignature(2)))
              // sd_subtract is sd_wrapping_sub (templatemath.h): an integer difference wraps modulo 2^bits.
              .integerOverflow(IntegerOverflow::MODULAR)
              .body([](ExprGraph& g) { return g.input(0) - g.input(1); })
              .registerSpec(&err));
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::Subtract, "subtract"));
#endif
#if NOT_EXCLUDED(OP_multiply)
  require(withMixedOperandSignatures(KernelSpecBuilder("multiply")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(builtinNativeFloatSignature(2))
              .signature(builtinIntegerSignature(2))
              .signature(builtinDescribedBoolSignature(
                  2, "bool * bool == a && b via exprBoolComputeComposition")))
              // sd_multiply is sd_wrapping_mul (templatemath.h): an integer product wraps modulo 2^bits.
              .integerOverflow(IntegerOverflow::MODULAR)
              .body([](ExprGraph& g) { return g.input(0) * g.input(1); })
              .registerSpec(&err));
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::Multiply, "multiply"));
#endif
#if NOT_EXCLUDED(OP_divide)
  require(withMixedOperandSignatures(KernelSpecBuilder("divide")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES)
              .signature(builtinNativeFloatSignature(2))
              // pairwise::Divide over an integer T is C's truncating /.
              .signature(builtinIntegerSignature(2)))
              .body([](ExprGraph& g) { return g.input(0) / g.input(1); })
              .registerSpec(&err));
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::Divide, "divide"));
#endif
#if NOT_EXCLUDED(OP_maximum)
  // "max_pairwise" is the Java opName of the legacy pairwise MaxPairwise slot,
  // which runs this same functor.
  require(KernelSpecBuilder("maximum")
              .alias("max_pairwise")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES)
              .signature(builtinNativeFloatSignature(2))
              .signature(builtinIntegerSignature(2))
              // pairwise::MaxPairwise: sd_max(d1, d2), not the NaN-propagating MAX node.
              .body([](ExprGraph& g) { return sdMax(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::MaxPairwise, "maximum"));
#endif
#if NOT_EXCLUDED(OP_minimum)
  require(KernelSpecBuilder("minimum")
              .alias("min_pairwise")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES)
              .signature(builtinNativeFloatSignature(2))
              .signature(builtinIntegerSignature(2))
              .body([](ExprGraph& g) { return sdMin(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::MinPairwise, "minimum"));
#endif
#if NOT_EXCLUDED(OP_Pow)
  // pow.cpp DECLARE_TYPES admits {ALL_FLOATS, ALL_INTS} on both operands and the output; an integer base and
  // exponent run simdOps::Pow's p_pow<T>, the same functor scalar::Pow's row states through the same integral
  // signature (resolved against the body at registration), whose declared contract saturates to [min(T), max(T)].
  // Mixed-dtype operands with a floating output (e.g. FastGelu's Pow(F32, F64) -> F64) cast both operands to the
  // output float type and evaluate pow in that type's NATIVE_FLOAT contract, matching add/subtract/multiply/divide.
  {
    auto powSpec = KernelSpecBuilder("Pow")
                       .category(KernelCategory::BINARY_ELEMENTWISE)
                       .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
                       .dtypes(kFloatTypes)
                       .signature(builtinPromotedValueOutputSignature(2))
                       .signature(builtinIntegralSignature(2, kBuiltinIntegralFunctor))
                       .integerOverflow(IntegerOverflow::SATURATE)
                       .body([](ExprGraph& g) { return pow(g.input(0), g.input(1)); });
    constexpr uint32_t kPowOperandTypes = KDT_FLOAT_TYPES | KDT_INTEGER_TYPES;
    for (uint32_t bit = 1u; bit <= static_cast<uint32_t>(KDT_U64); bit <<= 1) {
      if ((kPowOperandTypes & bit) == 0) continue;
      const uint32_t otherMask =
          (bit & KDT_FLOAT_TYPES) != 0 ? KDT_INTEGER_TYPES : (kPowOperandTypes & ~bit);
      if (otherMask == 0) continue;
      KernelTypeSignature mixed;
      mixed.inputs = {bit, otherMask};
      mixed.sameInputTypes = false;
      mixed.output = KDT_FLOAT_TYPES;
      mixed.outputRule = KernelOutputRule::ANY_IN_MASK;
      mixed.compute = KernelComputeType::OUTPUT;
      mixed.bodyDescribes = true;
      mixed.note = "operands with at least one integer dtype: each is cast to the float output type, then pow runs in "
                   "that type's NATIVE_FLOAT contract (broadcastable op's x->cast(z->dataType()))";
      powSpec.signature(mixed);
    }
    require(powSpec.registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_tanh)
  require(KernelSpecBuilder("tanh")
              .category(KernelCategory::UNARY_ELEMENTWISE)
              .traits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING |
                      OP_TRAIT_ACTIVATION)
              .dtypes(kFloatTypes)
              .signature(builtinNativeFloatSignature(1))
              // ops.h Tanh: sd_tanh<X, X>(d1), the compute type's tanh rounded to X.
              .body([](ExprGraph& g) { return sdTanh(g.input(0)); })
              .registerSpec(&err));
  require(legacyAlias(graph::LEGACY_TRANSFORM_STRICT, transform::Tanh, "tanh"));
#endif
#if NOT_EXCLUDED(OP_sigmoid)
  require(KernelSpecBuilder("sigmoid")
              .category(KernelCategory::UNARY_ELEMENTWISE)
              .traits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING |
                      OP_TRAIT_ACTIVATION)
              .dtypes(kFloatTypes)
              .signature(builtinNativeFloatSignature(1))
              .body([](ExprGraph& g) { return sigmoidEquation(g.input(0)); })
              .registerSpec(&err));
  require(legacyAlias(graph::LEGACY_TRANSFORM_STRICT, transform::Sigmoid, "sigmoid"));
#endif
#if NOT_EXCLUDED(OP_relu)
  require(KernelSpecBuilder("relu")
              .category(KernelCategory::UNARY_ELEMENTWISE)
              .traits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING |
                      OP_TRAIT_ACTIVATION)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES)
              .signature(builtinNativeFloatSignature(1))
              .signature(builtinIntegerSignature(1))
              // relu's cutoff tArg is optional (descriptor tArgs 0): a call
              // without it uses the op body's 0.0 default.
              .scalar("threshold", 0, 0.0, false)
              .body([](ExprGraph& g) {
                // relu applies scalar::RELU with the tArg as a T scalar.
                return reluEquation(g.input(0), storageRound(g.scalarParam(0)));
              })
              .registerSpec(&err));
#endif

  // SwiGLU gate: must match TritonIRBuilder_emitters.cpp "custom.swish_mul".
  // Traits mirror the op-local addTraits (llm_ops.cpp DECLARE_TYPES(swish_mul)),
  // which does not declare OP_TRAIT_ACTIVATION.
#if NOT_EXCLUDED(OP_swish_mul)
  require(KernelSpecBuilder("swish_mul")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes)
              .signature(activationMulSignature())
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto y = g.input(1);
                return storageRound(silu(x)) * y;
              })
              .registerSpec(&err));
#endif

  // silu_and_mul(gate, up) = silu(gate) * up (activation_mul_ops.cpp's own
  // doc comment: "output = silu(gate) * up = (gate * sigmoid(gate)) * up"),
  // the same SwiGLU gate swish_mul computes above under a different op name
  // for the LLaMA/Qwen/Gemma/Mistral import path -- same body, its own row
  // because a KernelSpec row is keyed by op identity, not by expression
  // shape. DECLARE_TYPES(silu_and_mul) allows ALL_FLOATS (kFloatTypes),
  // wider than swish_mul's F32/F16/BF16-only contract. Gate X, up Y and the
  // output Z keep their own floating types (helpers/activation_mul.h): the
  // activation runs in AggregateType<X> and rounds to X, the product runs in
  // AggregateType<promote_type3<X, Y, Z>> and rounds once at the store.
  // ActivationMulSignature.h states that as the one PROMOTED value-output
  // signature (PromotedValueOutputSignature.h): every one of the 4 x 4 x 4
  // (gate, up, output) tuples native admits, none left to the native route.
  // dtypes() is the float mask that signature describes.
#if NOT_EXCLUDED(OP_silu_and_mul)
  require(KernelSpecBuilder("silu_and_mul")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes)
              .signature(activationMulSignature())
              .body([](ExprGraph& g) {
                auto gate = g.input(0);
                auto up = g.input(1);
                return storageRound(silu(gate)) * up;
              })
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_elu)
  require(KernelSpecBuilder("elu")
              .category(KernelCategory::UNARY_ELEMENTWISE)
              .traits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION)
              .dtypes(kFloatTypes)
              .signature(builtinNativeFloatSignature(1))
              .scalar("alpha", 0, 1.0)
              .body([](ExprGraph& g) {
                // alpha is a T before the product (identity rounds for F32).
                return eluEquation(g.input(0), storageRound(g.scalarParam(0)));
              })
              .registerSpec(&err));
#endif

  // This row covers the declarable clipbyvalue's dynamic-bounds calling convention
  // (clip_by_value.cpp's else branch: 3 real inputs x/min/max, the ONNX convention) and,
  // via bindKernelExprTArgInputs's scalarBoundInputs branch, its 1-input + 2-tArg form too
  // (the `block.width() < 3 && tArgs.size() > 0` branch) -- both read as plain
  // INPUT(0..2), both bounds synthesized from tArgs in the tArg form (every lane's
  // admission does this uniformly). That branch requires left < right, which
  // tArgBoundsAscending states, and with two tensors it ignores tensor 1, a form no
  // lane admits (kernelExprTArgInputRejection). The SEPARATE legacy TRANSFORM_SAME
  // ClipByValue op (opNum kLegacyTransformSameClipByValue) has its own row,
  // legacySameRow("ClipByValue", transform::ClipByValue, ...) in KernelSpecOpTable.cpp --
  // a different op, resolved via its own (legacyFamily, legacyOpNum) tuple, never by name.
  // Deliberately NO `.alias("ClipByValue")` here even though that string is this op's
  // DECLARE_SYN (generic/transforms/clip_by_value.cpp): resolveKernelSpec never looks up by
  // alias string (legacy slots resolve via findLegacy(family, opNum), declarable slots via
  // the descriptor hash, which DECLARE_SYN already shares with "clipbyvalue"), so the alias
  // has no runtime effect -- it would only collide with the legacy row's name "ClipByValue"
  // in the registry's shared name/alias namespace (KernelSpec.cpp's add(), the same
  // convention KernelSpecFusedMembers.cpp:173-177 documents for GELU/Log1p/etc: a
  // declarable-or-its-DECLARE_SYN name never gets a KernelSpec-level alias).
  // Both forms are generated only from this row and the legacy row: no lane has a
  // clip-specific lowering, recipe or op-table row.
#if NOT_EXCLUDED(OP_clipbyvalue)
  // Float instantiation: bounds may hold any float dtype (e.g. HALF x with FLOAT bound tensors);
  // OUTPUT converts differing bound tensors to x's float type (matching native's e<T>(0) read)
  // while same-type bounds and tArg BOUND_WORDS pass through unchanged.
  KernelTypeSignature clipFloatSignature = builtinNativeFloatSignature(3);
  clipFloatSignature.sameInputTypes = false;
  clipFloatSignature.outputRule = KernelOutputRule::ANY_IN_MASK;
  clipFloatSignature.compute = KernelComputeType::OUTPUT;
  clipFloatSignature.note = "float x with float bound tensors converted to x's float type";
  // Integer instantiation (native clips every SD_COMMON_TYPES T): bounds may share x's integer type
  // or carry floating bound tensors (e.g. INT64 x with DOUBLE bound tensors); OUTPUT converts
  // differing bound tensors into x's integer type before exact integer comparison.
  KernelTypeSignature clipIntegerSignature = builtinIntegerSignature(3);
  clipIntegerSignature.inputs = {KDT_INTEGER_TYPES, KDT_INTEGER_TYPES | KDT_FLOAT_TYPES,
                                 KDT_INTEGER_TYPES | KDT_FLOAT_TYPES};
  clipIntegerSignature.sameInputTypes = false;
  clipIntegerSignature.outputRule = KernelOutputRule::ANY_IN_MASK;
  clipIntegerSignature.compute = KernelComputeType::OUTPUT;
  clipIntegerSignature.note = "integer x with integer or float bound tensors converted to x's integer type";
  require(KernelSpecBuilder("clipbyvalue")
              .category(KernelCategory::UNARY_ELEMENTWISE)
              // category(UNARY_ELEMENTWISE) defaults numInputs to 1 (defaultInputsFor,
              // KernelSpec.cpp); this row's real arity is 3 (x, min, max), so .inputs(3) must
              // come after .category(...) to override that default -- validateSignature rejects
              // a signature/numInputs mismatch otherwise (every lane's builtin registration fails
              // at process start, not just this row's admission).
              .inputs(3)
              .traits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES)
              .signature(clipFloatSignature)
              .signature(clipIntegerSignature)
              // Input ordinals 1 and 2 (min, max) are read as a single
              // element-0 scalar rather than a per-lane broadcast operand
              // when the native op wires them as real tensors instead of
              // tArgs (clipValueMin/clipValueMax never reach this row as
              // ScalarParamSpec: bindKernelExprTArgInputs materializes them
              // as ordinary INPUT values, cast to input 0's storage type,
              // exactly like static_cast<T>(tArg) in the native tArg branch).
              .scalarBoundInput(1)
              .scalarBoundInput(2)
              .tArgBoundsAscending()
              // Inputs 3 and 4 are the bounds' compare words (clip_bound_words.h): x > c_hi ? v_hi : x < c_lo ?
              // v_lo : x, high first, NaN and ties keep x. The tensor form compares against the bound itself
              // (planKernelExprMap aliases it, c = v); the tArg form reads v_lo, v_hi, c_lo, c_hi from its
              // BOUND_WORDS runtime operands, so no bound enters a compiled program's text. storageRound is
              // native's e<T>(0) read of a bound tensor of another float type (the identity on T words).
              .scalarBoundCompare(3)
              .scalarBoundCompare(4)
              .body([](ExprGraph& g) {
                const Expr x = g.input(0);
                return select(x > storageRound(g.input(4)), storageRound(g.input(2)),
                              select(x < storageRound(g.input(3)), storageRound(g.input(1)), x));
              })
              .registerSpec(&err));
#endif

  // generic/blas/axpy.cpp: z = a * in1 + in0 in Z (pairwise::Axpy, params[0] * d1 + d2 with the
  // ExtraArguments a cast to Z). a comes from the scalar input 2 when wired (element 0), else
  // tArg 0, else 1.0 -- the same scalar-bound convention as clipbyvalue's bounds, plus a default
  // (KernelSpec::scalarBoundInputDefaults), cast to input 0's storage like argumentsAsT<Z>. x and
  // y must be the same shape (REQUIRE_TRUE isSameShape), never broadcast. Plain MUL + ADD: each
  // lane contracts per its NativeFmaPolicy, matching native per backend (ADR-0159 Section 3o).
#if NOT_EXCLUDED(OP_axpy)
  require(KernelSpecBuilder("axpy")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              // category(BINARY_ELEMENTWISE) defaults numInputs to 2; the real arity is 3
              // (x, y, a), so .inputs(3) follows .category(...), as clipbyvalue's does.
              .inputs(3)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes)
              .signature(builtinNativeFloatSignature(3))
              .alignments({KernelOperandAlignment::SAME_SHAPE, KernelOperandAlignment::SAME_SHAPE,
                           KernelOperandAlignment::TRAILING})
              .scalarBoundInput(2, 1.0)
              .body([](ExprGraph& g) { return g.input(2) * g.input(1) + g.input(0); })
              .registerSpec(&err));
#endif

  // generic/nn/apply_sgd.cpp, the 3-operand form: output = x - lr * y, with lr = operand 2 read as a double from
  // element 0 (apply_sgd.cpp:42-44), the helpers/cpu/gradient.cpp arithmetic. The lr-as-tArg form (2 operands,
  // apply_sgd.cpp:45-46) matches no 3-input arity and runs native: a scalar bound would round lr to input 0's
  // storage (KernelExprEmitter.cpp:1947), a narrowing the op never performs. Plain MUL + SUB per lane.
#if NOT_EXCLUDED(OP_apply_sgd)
  {
    // helpers/cpu/gradient.cpp's LAMBDA_TT (`_x - (_y * weight)`, weight a double) and helpers/cuda/gradient.cu's
    // kernel evaluate in DOUBLE whatever the storage: the operands widen, and the result narrows once to T.
    KernelTypeSignature applySgdSignature = builtinNativeFloatSignature(3);
    applySgdSignature.compute = KernelComputeType::DOUBLE;
    applySgdSignature.bodyDescribes = true;
    require(KernelSpecBuilder("apply_sgd")
                .category(KernelCategory::BINARY_ELEMENTWISE)
                // category(BINARY_ELEMENTWISE) defaults numInputs to 2; the real arity is 3 (x, y, lr).
                .inputs(3)
                .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
                .dtypes(kFloatTypes)
                .signature(applySgdSignature)
                // lr is one value: apply_sgd.cpp:44 reads tarr->e<double>(0) whatever lr's shape, so it is
                // FIRST_ELEMENT, never TRAILING -- a TRAILING lr of the parameters' shape was read per position
                // (lane x[i] - lr[i] * y[i] where native computes x[i] - lr[0] * y[i]).
                .alignments({KernelOperandAlignment::SAME_SHAPE, KernelOperandAlignment::SAME_SHAPE,
                             KernelOperandAlignment::FIRST_ELEMENT})
                .body([](ExprGraph& g) { return g.input(0) - g.input(2) * g.input(1); })
                .registerSpec(&err));
  }
#endif

#if NOT_EXCLUDED(OP_hardsigmoid)
  require(KernelSpecBuilder("hardsigmoid")
              .alias("hard_sigmoid")
              .category(KernelCategory::UNARY_ELEMENTWISE)
              .traits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION)
              .dtypes(kFloatTypes)
              .signature(builtinNativeFloatSignature(1))
              .scalar("alpha", 0, static_cast<double>(0.2f), false)
              .scalar("beta", 1, 0.5, false)
              .body([](ExprGraph& g) {
                auto scaled = storageRound(storageRound(g.scalarParam(0)) * g.input(0));
                auto y = storageRound(scaled + g.scalarParam(1));
                return sdMin(g.c(1.0), sdMax(g.c(0.0), y));
              })
              .registerSpec(&err));
  require(legacyAlias(graph::LEGACY_TRANSFORM_STRICT, transform::HardSigmoid, "hardsigmoid"));
#endif

  // Legacy scalar RELU/ELU slots are not aliased to relu/elu: LegacyScalarOp is
  // op-locally BINARY_ELEMENTWISE, so the unary specs' trait check rejects them.
  // Functors with no declarable op (Mish, GELU, ...) get explicit LEGACY specs in
  // KernelSpecFusedMembers.cpp, registered after these pilots.

  // Reductions (the REDUCE token, ADR-0141 §3): an (init, combine, finalize)
  // triple over INPUT(0) = accumulator and INPUT(1) = element, accumulated in
  // the functor's InterType, or a shared expansion (kernelspec::reduceProgramOf)
  // where the value takes two passes or is a position. Each row states its
  // declarable's arg convention; a legacy wrapper aliased to the row reads its
  // axes and flags the way the wrapper does (kernelspec/ReduceContract.h).
#if NOT_EXCLUDED(OP_reduce_sum)
  // Sum: opOutput + old from 0. setSameMode(true) makes Z == X for
  // every float, integer and BOOL X (ops.h DECLARE_REDUCE_OP). The integer
  // variant's wraparound accumulation is the same functor evaluated in
  // INTEGRAL compute, bit-exact with AggregateType<X>::type for non-half X.
  // The bool variant is now a body-described signature --
  // reduceProgramOf's contract overload resolves the BOOL accumulator to the
  // equivalent MAX monoid (bool OR) -- so the swept dtype mask includes
  // KDT_BOOL alongside the described float and integer types.
  require(KernelSpecBuilder("reduce_sum")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES | KDT_BOOL)
              // reduce::Sum folds in WrappingArithmeticOf<AggregateType<X>> and narrows once (op_macros_reduce.h).
              .integerOverflow(IntegerOverflow::MODULAR)
              .signature(builtinNativeFloatSignature(1))
              .signature(builtinIntegerSignature(1))
              .signature(builtinDescribedBoolSignature(1, kReduceSameModeBoolNote))
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) { return g.input(0) + g.input(1); },
                         [](ExprGraph& g) { return g.input(0); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_reduce_mean)
  // Mean: old + opOutput from 0, then reduction / n. A wired axes input with no
  // values returns the input (noop_with_empty_axes). reduceMean.cpp's
  // DECLARE_TYPES admits DataType::ANY on input (ALL_FLOATS on output) --
  // pickFloatingType(X) for a non-real X promotes to a single floating type
  // decoupled from X (ANY_IN_MASK); see reduceFloatFamilyMixedInputSignature
  // for the integer/bool case (OUTPUT_AGGREGATE).
  require(KernelSpecBuilder("reduce_mean")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(builtinNativeFloatSignature(1))
              .signature(reduceFloatFamilyMixedInputSignature())
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) { return g.input(0) + g.input(1); },
                         [](ExprGraph& g) { return g.input(0) / g.input(1); })
              .reduceArgs(reduceArgSpec(ReduceAxesArg::INPUT_THEN_IARGS, ReduceKeepDimsArg::BARG_THEN_TARG, true))
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_reduce_max)
  // Max (ops.h): the update is sd_max<X>(opOutput, old), opOutput > old ?
  // opOutput : old, so a NaN element never replaces the accumulator.
  // setSameMode(true) -> Z == X for float/integer/bool; the integer identity
  // is DataTypeUtils::min<X>() (ops.h DECLARE_REDUCE_OP), expressed exactly
  // by the DSL's own c(-inf) once evaluated in X's INTEGRAL compute.
  require(KernelSpecBuilder("reduce_max")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(builtinNativeFloatSignature(1))
              .signature(builtinIntegerSignature(1))
              .signature(builtinDescribedBoolSignature(1, kReduceSameModeBoolNote))
              .reduction([](ExprGraph& g) { return g.c(-std::numeric_limits<double>::infinity()); },
                         [](ExprGraph& g) { return sdMax(g.input(1), g.input(0)); },
                         [](ExprGraph& g) { return g.input(0); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_reduce_min)
  // Min: the update is sd_min<X>(opOutput, old) from +inf, skipping NaN.
  // Same setSameMode(true) contract as reduce_max; the integer
  // identity is DataTypeUtils::max<X>().
  require(KernelSpecBuilder("reduce_min")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(builtinNativeFloatSignature(1))
              .signature(builtinIntegerSignature(1))
              .signature(builtinDescribedBoolSignature(1, kReduceSameModeBoolNote))
              .reduction([](ExprGraph& g) { return g.c(std::numeric_limits<double>::infinity()); },
                         [](ExprGraph& g) { return sdMin(g.input(1), g.input(0)); },
                         [](ExprGraph& g) { return g.input(0); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_reduce_prod)
  // Prod: opOutput * old from 1. setSameMode(true) -> Z == X for
  // float/integer/bool; integer accumulation wraps modulo 2^bits in X
  // itself, exactly what INTEGRAL compute evaluates.
  require(KernelSpecBuilder("reduce_prod")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(builtinNativeFloatSignature(1))
              .signature(builtinIntegerSignature(1))
              .signature(builtinDescribedBoolSignature(1, kReduceSameModeBoolNote))
              .reduction([](ExprGraph& g) { return g.c(1.0); },
                         [](ExprGraph& g) { return g.input(0) * g.input(1); },
                         [](ExprGraph& g) { return g.input(0); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_reduce_norm1)
  // Norm1: |x| summed from 0. reduceNorm1.cpp's DECLARE_TYPES admits
  // DataType::ANY on input, ALL_FLOATS (pickFloatingType(X)) on output --
  // see reduceFloatFamilyMixedInputSignature for the integer/bool case
  // (OUTPUT_AGGREGATE).
  // A float X is reduced into every float Z (reduceFloatFamilyFloatInputSignature): the declarable runs
  // reduceAlongDimension into the caller's ALL_FLOATS output, and execReduceFloat instantiates every float pair.
  require(KernelSpecBuilder("reduce_norm1")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(reduceFloatFamilyFloatInputSignature())
              .signature(reduceFloatFamilyMixedInputSignature())
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) { return g.input(0) + abs(g.input(1)); },
                         [](ExprGraph& g) { return g.input(0); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_reduce_norm2)
  // Norm2: x * x summed in InterType from 0, then sd_sqrt<InterType, Z>.
  // Same ANY input / ALL_FLOATS output contract as reduce_norm1.
  require(KernelSpecBuilder("reduce_norm2")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(reduceFloatFamilyFloatInputSignature())
              .signature(reduceFloatFamilyMixedInputSignature())
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) { return g.input(0) + g.input(1) * g.input(1); },
                         [](ExprGraph& g) { return sqrt(g.input(0)); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_reduce_sqnorm)
  // SquaredNorm: x * x summed in InterType from 0. Same ANY input /
  // ALL_FLOATS output contract as reduce_norm1/reduce_norm2.
  require(KernelSpecBuilder("reduce_sqnorm")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(builtinNativeFloatSignature(1))
              .signature(reduceFloatFamilyMixedInputSignature())
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) { return g.input(0) + g.input(1) * g.input(1); },
                         [](ExprGraph& g) { return g.input(0); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_l2_loss)
  // generic/loss/l2_loss.cpp: input->reduceNumber(reduce::SquaredNorm, output), then output / 2 -- reduce_sqnorm's
  // fold over the whole array with the halving as its post step. DECLARE_TYPES: ANY in, ALL_FLOATS out (the shape
  // function's pickOutputDataType), so the same two signatures as reduce_sqnorm. Halving is exact in binary floating
  // point, so halving the accumulator before the output store equals native's halving of the stored scalar outside
  // the output type's subnormal range.
  require(KernelSpecBuilder("l2_loss")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(builtinNativeFloatSignature(1))
              .signature(reduceFloatFamilyMixedInputSignature())
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) { return g.input(0) + g.input(1) * g.input(1); },
                         [](ExprGraph& g) { return g.input(0) / g.c(2.0); })
              // A loss over every element: no axes operand or argument, a scalar output.
              .reduceArgs(reduceArgSpec(ReduceAxesArg::ALL_AXES, ReduceKeepDimsArg::BARG))
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_zero_fraction)
  {
    // generic/parity_ops/zero_fraction.cpp: reduceNumber(reduce::CountZero) (a LongType count), then
    // count / double(length), stored into the FLOAT32 scalar the shape function pins. Evaluated in DOUBLE: the count
    // is exact (to 2^53), the quotient is one double division, and the result narrows once to FLOAT32. An empty
    // input folds to 0 / 0 = NaN, native's explicit quiet NaN.
    KernelTypeSignature zeroFractionSignature;
    zeroFractionSignature.inputs = {kFloatTypes | KDT_INTEGER_TYPES | KDT_BOOL};
    zeroFractionSignature.output = KDT_F32;
    zeroFractionSignature.outputRule = KernelOutputRule::ANY_IN_MASK;
    zeroFractionSignature.compute = KernelComputeType::DOUBLE;
    zeroFractionSignature.bodyDescribes = true;
    require(KernelSpecBuilder("zero_fraction")
                .category(KernelCategory::REDUCTION)
                .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
                .dtypes(kFloatTypes | KDT_INTEGER_TYPES | KDT_BOOL)
                .signature(zeroFractionSignature)
                .reduction([](ExprGraph& g) { return g.c(0.0); },
                           [](ExprGraph& g) {
                             return g.input(0) + select(eq(g.input(1), g.c(0.0)), g.c(1.0), g.c(0.0));
                           },
                           [](ExprGraph& g) { return g.input(0) / g.input(1); })
                .reduceArgs(reduceArgSpec(ReduceAxesArg::ALL_AXES, ReduceKeepDimsArg::BARG))
                .reduceBlock(reduceKernelBlock())
                .registerSpec(&err));
  }
#endif

#if NOT_EXCLUDED(OP_reduce_norm_max)
  // NormMax: sd_max(|opOutput|, |old|) from 0. The accumulator starts at 0 and
  // only ever takes an |x|, so |old| is old; a NaN element is skipped.
  // Same ANY input / ALL_FLOATS output contract as reduce_norm1.
  // NormMax (ops.h) keeps each element converted to Z and orders |x| there. A HALF/BFLOAT16/FLOAT32 X, or a DOUBLE
  // X into a FLOAT32/DOUBLE Z, reaches AggregateType<Z> exactly or through Z's own single rounding, and max and the
  // NaN test commute with that monotone narrowing, so the fold in AggregateType<Z> stores native's value. A DOUBLE X
  // into a HALF/BFLOAT16 Z narrows each element straight to Z (float16 / bfloat16 from double round to odd through
  // FLOAT32 first, one correct rounding). Rounding to Z is monotone, so round_Z(max |x|) == max(round_Z(|x|)) (NaN
  // skipped either way, |x| has no -0, overflow reaches inf either way): that pair folds |x| in DOUBLE and rounds
  // once at the store, native's value without narrowing the DOUBLE input to FLOAT32 compute.
  KernelTypeSignature doubleIntoHalfNormMax;
  doubleIntoHalfNormMax.inputs = {KDT_F64};
  doubleIntoHalfNormMax.output = KDT_F16 | KDT_BF16;
  doubleIntoHalfNormMax.outputRule = KernelOutputRule::ANY_IN_MASK;
  doubleIntoHalfNormMax.compute = KernelComputeType::DOUBLE;
  doubleIntoHalfNormMax.bodyDescribes = true;
  doubleIntoHalfNormMax.note =
      "DOUBLE X into a HALF/BFLOAT16 Z: max |x| folded in DOUBLE, one rounding into Z at the store; equal to native's "
      "per-element static_cast<Z>(x) because that rounding is monotone";
  require(KernelSpecBuilder("reduce_norm_max")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(reduceFloatFamilyFloatInputSignature(KDT_F16 | KDT_BF16 | KDT_F32))
              .signature(reduceFloatFamilyFloatInputSignature(KDT_F64, KDT_F32 | KDT_F64))
              .signature(doubleIntoHalfNormMax)
              .signature(reduceFloatFamilyMixedInputSignature())
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) { return sdMax(abs(g.input(1)), g.input(0)); },
                         [](ExprGraph& g) { return g.input(0); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_mean_square)
  // mean_square: (x * x) as a T (a pairwise multiply), then Mean over the last
  // axis; keepDims is iArg 0 != 0, true without iArgs.
  require(KernelSpecBuilder("mean_square")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) { return g.input(0) + storageRound(g.input(1) * g.input(1)); },
                         [](ExprGraph& g) { return g.input(0) / g.input(1); })
              .reduceArgs(reduceArgSpec(ReduceAxesArg::LAST_AXIS, ReduceKeepDimsArg::IARG_DEFAULT_TRUE))
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_weighted_cross_entropy_with_logits)
  // helpers/{cpu/legacy_helper.cpp,cuda/legacy_helper.cu} weightedCrossEntropyWithLogitsFunctor_: per element, in
  // T, out = (1 - z) * x + (1 + (q - 1) * z) * (log1p(exp(-|x|)) + max(-x, 0)), z = targets (input 0),
  // x = logits (input 1), q = the positive-class weight (input 2: a scalar or one value per last-axis position, the
  // TRAILING alignment). Every T operator rounds once, the sd_* calls are their central equations, and the outer
  // two-product sum is the helpers' sd_add_materialized boundary.
  // The weights are a scalar or one value per last-axis position (weighted_cross_entropy_with_logits.cpp:42); the
  // default probe geometry builds a TRAILING operand at the full index space, which native rejects, so the row
  // states its operand shapes: the per-position q vector the TRAILING read exercises.
  require(KernelSpecBuilder("weighted_cross_entropy_with_logits")
              .category(KernelCategory::TERNARY_ELEMENTWISE)
              .traits(OP_TRAIT_TERNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .inputs(3)
              .sampleInputShapes({{4, 64}, {4, 64}, {64}})
              .dtypes(kFloatTypes)
              .signature(builtinNativeFloatSignature(3))
              .alignments({KernelOperandAlignment::SAME_SHAPE, KernelOperandAlignment::SAME_SHAPE,
                           KernelOperandAlignment::TRAILING})
              .body([](ExprGraph& g) {
                const Expr z = g.input(0);
                const Expr x = g.input(1);
                const Expr q = g.input(2);
                const Expr one = g.c(1.0);
                const Expr targetWeight = storageRound(one + storageRound(storageRound(q - one) * z));
                const Expr linear = storageRound(storageRound(one - z) * x);
                const Expr softplusTail = storageRound(sdLog1p(storageRound(sdExp(-storageRound(abs(x))))));
                const Expr hinge = sdMax(-x, g.c(0.0));
                const Expr weighted = storageRound(targetWeight * storageRound(softplusTail + hinge));
                return materializedSum(linear, weighted);
              })
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_reduce_logsumexp)
  // m = max(x) (0 when not finite), then log(sum(exp(x - m))) + m in T.
  // keepDims is tArg 0; a wired axes input with no values returns the input.
  require(KernelSpecBuilder("reduce_logsumexp")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .reduceArgs(reduceArgSpec(ReduceAxesArg::INPUT_THEN_IARGS, ReduceKeepDimsArg::TARG, true, false,
                                        ReduceExpansion::LOG_SUM_EXP))
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_reduce_variance)
  // Welford's SummaryStatsData variance; biasCorrected is bArg 1 or tArg 1.
  require(KernelSpecBuilder("reduce_variance")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              // reduceVariance.cpp's DECLARE_TYPES admits DataType::ANY on input
              // (ALL_FLOATS-only on output); SummaryStatsData accumulates n/mean/M2
              // in double regardless of the input storage type X, so integer and
              // bool inputs are exact, not lossy, once promoted. The dtype mask
              // covers two signatures: the row's uniform float storage set
              // (reduceMomentsFloatSignature, Z == X) and native's integer/bool
              // input admission (reduceMomentsMixedInputSignature, X integer/bool,
              // Z the independently resolved float output).
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(reduceMomentsFloatSignature())
              .signature(reduceMomentsMixedInputSignature())
              .reduceArgs(reduceArgSpec(ReduceAxesArg::INPUT_THEN_IARGS, ReduceKeepDimsArg::BARG_THEN_TARG, false, true,
                                        ReduceExpansion::VARIANCE))
              .reduceBlock(summaryStatsKernelBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_moments)
  // A REDUCTION category row with no body/triple/expansion of its own
  // (reduceOutputRows, ADR-0141's multi-output reduction design). This
  // row's OWN reduceArgs decodes axes/keepDims identically for both
  // outputs -- matching moments.cpp's DECLARE_SHAPE_FN/addArgs, which read
  // axis from input 1 or the iArgs and keepDims from a single bArg with no
  // bias-correction argument at all. Each output's value/program/
  // accumulator/dtype comes from its own member row instead: reduce_mean's
  // plain sum/n program for output 0 (matching moments.cpp's
  // input->reduceAlongDimension(reduce::Mean, ...) call), reduce_variance's
  // Welford (non-bias-corrected) program for output 1 (matching moments.cpp's
  // varianceOp.execute(..., {keepDims}, ...) call, which passes only one
  // bArg so reduce_variance's own biasCorrectedArg decode leaves it false).
  // The two programs are intentionally not fused into one pass: Welford's
  // running mean is not bit-identical to plain sum/n, so native parity for
  // output 0 requires the exact program reduce_mean already uses.
  require(KernelSpecBuilder("moments")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              // moments.cpp's DECLARE_TYPES admits DataType::ANY on input
              // (ALL_FLOATS on output) -- same float + mixed-input admission
              // as reduce_variance above.
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(reduceMomentsFloatSignature())
              .signature(reduceMomentsMixedInputSignature())
              .reduceArgs(reduceArgSpec(ReduceAxesArg::INPUT_THEN_IARGS, ReduceKeepDimsArg::BARG, false))
              .reduceOutputs({"reduce_mean", "reduce_variance"})
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_normalize_moments)
  // normalize_moments (normalize_moments.cpp): a pure elementwise finish over
  // pre-reduced sufficient statistics (counts, mean_ss, variance_ss) -- unlike
  // "moments" above, it has no axis-reduction pass of its own, so this is a
  // TERNARY_ELEMENTWISE row (3 real inputs), not a REDUCTION/NORMALIZATION
  // expansion: NormExpansion (KernelSpec.h) only models reduce-then-epilogue
  // shapes, which this op does not have, and categorizing it NORMALIZATION
  // would retrip the Triton NORM-section hazard TritonIRBuilder.cpp's op
  // table just fixed ("normalize_moments intentionally absent: it produces
  // two outputs ... the previous entries here shadowed the op table's
  // (kernelspec::metaCategory) UNSUPPORTED and routed it into normalization
  // sections whose emitter throws"). The op itself states the category
  // (normalize_moments.cpp adds OP_TRAIT_TERNARY_ELEMENTWISE beside
  // OP_TRAIT_NORMALIZATION, ADR-0141 §1); multi-output per-element ops are
  // already a trait-level case (add_bp/subtract_bp carry
  // BINARY_ELEMENTWISE), and FusionPass keeps them out of chains by arity.
  // shift is optional: native's body reads it only when given (size() > 0)
  // and holds 0 otherwise, and CUSTOM_OP_IMPL declares the tArg optional (-2)
  // so validateArguments lets the defaulted call reach that body.
  //
  // Native order (normalize_moments.cpp#45-56), preserved exactly: squareMeans
  // and resVariance are always computed from the PRE-shift mean; shift is
  // added to resMean LAST and only when shift != 0 (native's conditional add
  // -- skipped, not a no-op add of +0.0 -- matters for -0.0 inputs).
  require(KernelSpecBuilder("normalize_moments")
              .category(KernelCategory::TERNARY_ELEMENTWISE)
              .traits(OP_TRAIT_NORMALIZATION | OP_TRAIT_TERNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .inputs(3)
              .dtypes(kFloatTypes)
              .signature(builtinNativeFloatSignature(3))
              .scalar("shift", 0, 0.0, /*required=*/false)
              .bodyOutputs(
                  [](ExprGraph& g) {
                    // input(0)=counts, input(1)=means, input(2)=variances.
                    Expr rawMean = storageRound(g.input(1) / g.input(0));
                    Expr squareMean = storageRound(rawMean * rawMean);
                    Expr rawVariance = storageRound(g.input(2) / g.input(0));
                    Expr resVariance = storageRound(rawVariance - squareMean);
                    Expr shift = g.scalarParam(0);
                    Expr resMean = select(ne(shift, g.c(0.0)), storageRound(rawMean + shift), rawMean);
                    return std::vector<Expr>{resMean, resVariance};
                  },
                  // Output 0 is the slot's output type, which the all-T signature
                  // ties to counts (input 0); output 1 takes means' type, as the
                  // native shape fn copies means' shape info for both outputs.
                  {{0, false}, {1, false}})
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_reduce_stdev)
  require(KernelSpecBuilder("reduce_stdev")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              // Same float + mixed-input admission as reduce_variance above --
              // see the comment there (reduceStDev.cpp:112 mirrors
              // reduceVariance.cpp:106).
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(reduceMomentsFloatSignature())
              .signature(reduceMomentsMixedInputSignature())
              .reduceArgs(reduceArgSpec(ReduceAxesArg::INPUT_THEN_IARGS, ReduceKeepDimsArg::BARG_THEN_TARG, false, true,
                                        ReduceExpansion::STANDARD_DEVIATION))
              .reduceBlock(summaryStatsKernelBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_argmax)
  // IndexMax: the first maximal non-NaN element's position. The iArgs are the
  // axes, input 1 only without them; keepDims is bArg 0.
  // DECLARE_TYPES admits {ALL_FLOATS, ALL_INTS} on input, INT64 on output
  // by default (dArg may override) -- see reduceIndexFloatSignature /
  // reduceIndexIntegerSignature / reduceIndexBoolSignature.
  require(KernelSpecBuilder("argmax")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES)
              .signature(reduceIndexFloatSignature())
              .signature(reduceIndexIntegerSignature())
              .signature(reduceIndexBoolSignature())
              .reduceArgs(reduceArgSpec(ReduceAxesArg::IARGS_THEN_INPUT, ReduceKeepDimsArg::BARG, false, false,
                                        ReduceExpansion::ARGMAX))
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  require(legacyAlias(graph::LEGACY_INDEX_REDUCE, indexreduce::IndexMax, "argmax"));
#endif

#if NOT_EXCLUDED(OP_argmin)
  // Same ANY input / INT64 output contract as argmax.
  require(KernelSpecBuilder("argmin")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES)
              .signature(reduceIndexFloatSignature())
              .signature(reduceIndexIntegerSignature())
              .signature(reduceIndexBoolSignature())
              .reduceArgs(reduceArgSpec(ReduceAxesArg::IARGS_THEN_INPUT, ReduceKeepDimsArg::BARG, false, false,
                                        ReduceExpansion::ARGMIN))
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  require(legacyAlias(graph::LEGACY_INDEX_REDUCE, indexreduce::IndexMin, "argmin"));
#endif

#if NOT_EXCLUDED(OP_argamax)
  // IndexAbsoluteMax: the first element of largest |element| (argamax.cpp
  // calls helpers::argAbsMax): the first MINIMUM of magnitudeDescendingKey,
  // the row's index map, which reduceProgramOf's indexProgram() folds. Same ANY input /
  // INT64-default output contract as argmax (argamax.cpp's DECLARE_TYPES:
  // {ALL_FLOATS, ALL_INTS} in, {ALL_INTS} out, dArg overrides).
  require(KernelSpecBuilder("argamax")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES)
              .signature(reduceIndexFloatSignature())
              .signature(reduceIndexIntegerSignature())
              .signature(reduceIndexBoolSignature())
              .reduceArgs(reduceArgSpec(ReduceAxesArg::IARGS_THEN_INPUT, ReduceKeepDimsArg::BARG, false, false,
                                        ReduceExpansion::ARGMIN, magnitudeDescendingKey()))
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  require(legacyAlias(graph::LEGACY_INDEX_REDUCE, indexreduce::IndexAbsoluteMax, "argamax"));
#endif

#if NOT_EXCLUDED(OP_argamin)
  // IndexAbsoluteMin: the first element of smallest |element| -- the first
  // MAXIMUM of the same magnitudeDescendingKey.
  require(KernelSpecBuilder("argamin")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes | KDT_INTEGER_TYPES)
              .signature(reduceIndexFloatSignature())
              .signature(reduceIndexIntegerSignature())
              .signature(reduceIndexBoolSignature())
              .reduceArgs(reduceArgSpec(ReduceAxesArg::IARGS_THEN_INPUT, ReduceKeepDimsArg::BARG, false, false,
                                        ReduceExpansion::ARGMAX, magnitudeDescendingKey()))
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  require(legacyAlias(graph::LEGACY_INDEX_REDUCE, indexreduce::IndexAbsoluteMin, "argamin"));
#endif

  // Normalizations: REDUCE passes over the normalized axes, then an epilogue
  // (NormContract.h states each expansion's program and how its op reads axes,
  // parameters and epsilon).
#if NOT_EXCLUDED(OP_softmax)
  require(KernelSpecBuilder("softmax")
              .category(KernelCategory::NORMALIZATION)
              .traits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING)
              .normExpansion(NormExpansion::SOFTMAX)
              .normArgConvention(NormArgConvention::SOFTMAX_AXIS)
              .reduceBlock(softmaxRowBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_log_softmax)
  require(KernelSpecBuilder("log_softmax")
              .category(KernelCategory::NORMALIZATION)
              .traits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING)
              .normExpansion(NormExpansion::LOG_SOFTMAX)
              .normArgConvention(NormArgConvention::SOFTMAX_AXIS)
              .reduceBlock(softmaxRowBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_layer_norm)
  // layer_norm.cpp: [x, gain, bias?], iArgs the normalized axes, gain along
  // the channel axis (dimC = 1, isNCHW defaulting true). The registration
  // sample carries both: NormArgConvention::LAYER_NORM_AXES rejects a call
  // with no axis iArg and the contract a call without its gain, so a bare
  // sample reached no NORM/1 program and the row never registered
  // (DELEGATION_ROW_SAMPLE_UNRESOLVED on ACL, which serves LAYER_NORM_STORED).
  require(KernelSpecBuilder("layer_norm")
              .category(KernelCategory::NORMALIZATION)
              .traits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING)
              .inputs(2)
              .sampleInputShapes({{4, 8}, {8}})
              // ADR-0194 6e: the call with its bias, input 2, rank 1 of the channel extent (layer_norm.cpp:57-60).
              .alternativeSampleInputShapes({{4, 8}, {8}, {8}})
              .iArgDefault("axis", 0, 1)
              .normExpansion(NormExpansion::LAYER_NORM)
              .normArgConvention(NormArgConvention::LAYER_NORM_AXES)
              .reduceBlock(layerNormRowBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_fused_layer_norm)
  // fused_llm_ops.cpp:153,128-144: 1 input min -- x rank>=1, optional gain rank1 of
  // length x's last dim, optional bias of same shape.
  require(KernelSpecBuilder("fused_layer_norm")
              .category(KernelCategory::NORMALIZATION)
              .traits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING)
              .inputs(1)
              .sampleInputShapes({{4, 8}})
              .alternativeSampleInputShapes({{4, 8}, {8}})
              .normExpansion(NormExpansion::FUSED_LAYER_NORM)
              .reduceBlock(layerNormRowBlock())
              .registerSpec(&err));
#endif

  // The backward rows: their forward's decode plus gradOut, and the
  // parameter gradients.
#if NOT_EXCLUDED(OP_layer_norm)
  // layer_norm.cpp:123-143: 3 inputs min (width==3) -- input, gain [input's
  // channel-dim length, dimC=1 when isNCHW defaults true], eps (same shape
  // as input/output; no bias). The op never calls helpers::layerNormBackward:
  // it composes NDArray steps, and its means (reduceAlongDimension(reduce::Mean))
  // fold in the generic reduce engine's tree, as l2_normalize's and
  // adjust_contrast's do -- not in the forward row kernels' block.
  require(KernelSpecBuilder("layer_norm_bp")
              .category(KernelCategory::NORMALIZATION)
              .traits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD)
              .inputs(3)
              .sampleInputShapes({{4, 8}, {8}, {4, 8}})
              // ADR-0194 6e: the call with its bias -- width 4 puts bias at input 2 and eps at input 3
              // (layer_norm.cpp:126-127).
              .alternativeSampleInputShapes({{4, 8}, {8}, {8}, {4, 8}})
              .iArgDefault("axis", 0, 1)  // LAYER_NORM_AXES needs the normalized axis, as forward above
              .normExpansion(NormExpansion::LAYER_NORM_BP)
              .normArgConvention(NormArgConvention::LAYER_NORM_AXES)
              .variadicArityRule(VariadicArityRule::LAYER_NORM_BP)
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_fused_layer_norm)
  // fused_llm_ops.cpp:185-189: 3 inputs min -- x, gain [x's last dim], gradOut
  // (same shape as x; optional bias omitted). helpers::layerNormBackward's stats
  // and input-gradient kernels fold each row in the forward's block.
  require(KernelSpecBuilder("fused_layer_norm_bp")
              .category(KernelCategory::NORMALIZATION)
              .traits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD)
              .inputs(3)
              .sampleInputShapes({{4, 8}, {8}, {4, 8}})
              .normExpansion(NormExpansion::FUSED_LAYER_NORM_BP)
              .reduceBlock(layerNormRowBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_rms_norm)
  // The sample is NORMALIZATION's generic operand-0 shape, stated so the gamma call can stand beside it (ADR-0194 6e):
  // gamma is input 1 when width > 1, rank 1 of the last dim (llm_ops.cpp:91-95).
  require(KernelSpecBuilder("rms_norm")
              .category(KernelCategory::NORMALIZATION)
              .traits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING)
              .sampleInputShapes({{4, 64}})
              .alternativeSampleInputShapes({{4, 64}, {64}})
              .normExpansion(NormExpansion::RMS_NORM)
              .reduceBlock(rmsNormRowBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_skip_rms_norm)
  // llm_ops.cpp:170-185: 3 inputs min -- input, skip (same shape as input),
  // gamma (rank1, length = input's last dim); optional bias omitted.
  require(KernelSpecBuilder("skip_rms_norm")
              .category(KernelCategory::NORMALIZATION)
              .traits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING)
              .inputs(3)
              .sampleInputShapes({{4, 8}, {4, 8}, {8}})
              .normExpansion(NormExpansion::SKIP_RMS_NORM)
              .reduceBlock(rmsNormRowBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_l2_normalize)
  // llm_norm_moe_ops.cpp:110-134 (CUSTOM_OP_IMPL(l2_normalize, 1, 1, false, 0, 0)):
  // x only, the last axis, tArg 0 the epsilon (default 1e-12). No gamma, no
  // bias, no count-divide -- NormArgConvention::L2_NORMALIZE (NormContract.cpp)
  // hardcodes the axis to rank - 1 and decodes the epsilon the same way.
  // Native sums the squares with reduceAlongDimension(reduce::Sum), the generic
  // reduce engine, so this row folds in reduceKernelBlock() as adjust_contrast does.
  require(KernelSpecBuilder("l2_normalize")
              .category(KernelCategory::NORMALIZATION)
              .traits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING)
              .normExpansion(NormExpansion::L2_NORMALIZE)
              .normArgConvention(NormArgConvention::L2_NORMALIZE)
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_adjust_contrast)
  // adjust_contrast.cpp:33-76 (CONFIGURABLE_OP_IMPL(adjust_contrast, 1, 1, true, 0, 0)):
  // x [, factor] -> one SUM-then-mean pass over every axis but the last
  // (channel) axis (NormArgConvention::ADJUST_CONTRAST_AXES, rank >= 3 only),
  // then (x - mean) * factor + mean (NormContract.cpp's adjustContrastProgram,
  // shared with adjust_contrast_v2 below). factor is read from T argument 0
  // when there is no second input; the generic sample below has no second
  // input, so it must carry one via sampleTArgs. Native's generic
  // reduceAlongDimension path (no specialized fused kernel), so this row
  // reuses reduceKernelBlock() rather than layerNormRowBlock()/rmsNormRowBlock().
  require(KernelSpecBuilder("adjust_contrast")
              .category(KernelCategory::NORMALIZATION)
              .traits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING)
              .sampleInputShapes({{2, 4, 3}})
              .sampleTArgs({1.5})
              .normExpansion(NormExpansion::ADJUST_CONTRAST)
              .normArgConvention(NormArgConvention::ADJUST_CONTRAST_AXES)
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  // adjust_contrast.cpp:84-149 (CONFIGURABLE_OP_IMPL(adjust_contrast_v2, 1, 1,
  // true, 0, 0)): the same program over axes {rank - 3, rank - 2} instead
  // (NormArgConvention::ADJUST_CONTRAST_V2_AXES; identical to
  // ADJUST_CONTRAST_AXES at rank 3, the sample shape used here), and the
  // mean unconditionally accumulated in DOUBLE
  // (describeNormContractCore's accumulatorType override) to match TF's
  // higher-precision mean (adjust_contrast.cpp:118-121). DECLARE_TYPES(
  // adjust_contrast_v2) narrows both input and output to ALL_FLOATS, unlike
  // adjust_contrast's ANY input / ALL_FLOATS output -- kFloatTypes covers
  // both correctly since this row's dtype is the shared storage dtype of
  // input and output.
  require(KernelSpecBuilder("adjust_contrast_v2")
              .category(KernelCategory::NORMALIZATION)
              .traits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING)
              .sampleInputShapes({{2, 4, 3}})
              .sampleTArgs({1.5})
              .normExpansion(NormExpansion::ADJUST_CONTRAST_V2)
              .normArgConvention(NormArgConvention::ADJUST_CONTRAST_V2_AXES)
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_lrn)
  // lrn.cpp (CONFIGURABLE_OP_IMPL(lrn, 1, 1, true, 3, 1)): x only, rank 4,
  // normalizes the LAST axis over a sliding window of 2*depth_radius+1
  // channels (edge-clamped, NOT the full channel extent) -- ADR-0159
  // (LRN-as-NORM-extension, central-core lead decision). The row's central
  // program is the WINDOWED normalization lrnProgram() (NormContract.cpp,
  // NormProgram::windowed): the one pass sums x*x over each position's own
  // clipped window in ascending order, the epilogue is native's
  // x / pow(bias + alpha * sum, beta), and the streamed lanes run it as two
  // window stages (normStagesOf, admitNormWindowStage). Its fold order is
  // the serial order on every lane (nativeNormOrder, nativeCpuNormOrder
  // return before reading any row block for a windowed contract), because
  // lrnKernel folds each output position's small window sequentially, one
  // thread, never across threads. A whole-space lane declines it with the
  // exact missing primitive (admitNorm).
  // NormRegion.cpp's projectLocalResponseRegion (the Vulkan/graph-emitter
  // region projection) branches before projectNormRegion's kind-independent
  // resolveReduceBlock tail, so that path never reads this row's reduceBlock
  // either -- the window geometry is NormContract::args
  // (NormArgConvention::LRN_WINDOW), never ReduceBlockSpec. lrnRowBlock()
  // (ReduceBlock.cpp) states native's real association (one thread per
  // window, so the block's only real property is its width --
  // min(tadLength, 1024), lrnDims' own cap) for the consumers of a row's
  // declared block (the row-block census), not for the window fold.
  // Rank pinned to 4 via sampleInputShapes: the op's own DECLARE_TYPES/shape
  // fn rejects any other rank, and every other NORMALIZATION row here relies
  // on the coverage probe's default (lower-rank) sample shape, which lrn
  // cannot.
  // The row's sample (describeRowSample) also carries the op's construction
  // arguments: NormArgConvention::LRN_WINDOW rejects a call without its
  // depth IArg and its {bias, alpha, beta} TArgs, so without them the sample
  // dispatches to no program, registerDerivedDelegationHelpers never
  // registers the derived NORM/1 row on any vendor, and lrn silently runs
  // native (cpuB2: "lrn" absent from the eager census).
  require(KernelSpecBuilder("lrn")
              .category(KernelCategory::NORMALIZATION)
              .traits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING)
              .sampleInputShapes({{2, 3, 4, 5}})
              .iArgDefault("depth", 0, 2)
              .sampleTArgs({1.0, 1e-4, 0.75})
              .normExpansion(NormExpansion::LRN)
              .normArgConvention(NormArgConvention::LRN_WINDOW)
              .reduceBlock(lrnRowBlock())
              .registerSpec(&err));
  // lrn.cpp (CONFIGURABLE_OP_IMPL(lrn_bp, 2, 1, true, 3, 1)): x, then gradO of
  // x's shape -> gradI, the same rank-4 window arguments as lrn above
  // (NormArgConvention::LRN_WINDOW). Its central program is lrnBpProgram()
  // (NormContract.cpp): the own-window pass, the staged term
  // t = g * (x * f^(-beta - 1)) folded over the MIRRORED window by the staged
  // pass, and native's epilogue -- two window stages in the serial order, as
  // lrn's.
  // NormRegionKind::LOCAL_RESPONSE_BP binds both operands through
  // projectLocalResponseRegion, which never reads reduceBlock either, for
  // lrn's own reason above; lrnRowBlock() states the same real association
  // for lrn_bp: lrnBPKernel's own per-position windows (forward and
  // mirrored) are each folded sequentially by one thread too.
  require(KernelSpecBuilder("lrn_bp")
              .category(KernelCategory::NORMALIZATION)
              .traits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD)
              .inputs(2)
              .sampleInputShapes({{2, 3, 4, 5}, {2, 3, 4, 5}})
              .iArgDefault("depth", 0, 2)
              .sampleTArgs({1.0, 1e-4, 0.75})
              .normExpansion(NormExpansion::LRN_BP)
              .normArgConvention(NormArgConvention::LRN_WINDOW)
              .reduceBlock(lrnRowBlock())
              .registerSpec(&err));
#endif

  // The fused_elementwise_chain member specs bind codes to the pilots above.
  registerFusedMemberKernelSpecs();
  // The op table's category rows cover every other admitted op; they skip any
  // op an expression spec above already states.
  registerOpTableKernelSpecs();
  registerUpdaterScatterKernelSpecs();
  // A few of those op table rows (selu, softplus, softsign, hardtanh, relu6)
  // state the same math as a legacy-wrapper row registerFusedMemberKernelSpecs
  // already bound a FUSED code to; declare them as extraTargets of that same
  // code now that they exist (ADR-0141 Sec.1).
  registerFusedExtraTargetKernelSpecs();
}

}  // namespace

void registerBuiltinKernelSpecs() {
  // call_once re-runs a callable that threw, and a re-run of registerAll would
  // trip "name already registered" on the specs the failed pass did add, masking
  // the real defect. Run it exactly once and make its failure sticky.
  static std::once_flag once;
  static std::string failure;
  std::call_once(once, [] {
    try {
      // Every native-definition answer initialisation reads goes on the catalog tape, even when the first registry
      // read happens inside one artifact's lowering (RuntimeOracles.h).
      EmissionOracleScope catalogTape(&catalogEmissionOracleTape());
      registerAll();
    } catch (const std::exception& e) {
      failure = e.what();
    }
  });
  if (!failure.empty()) {
    THROW_EXCEPTION(failure.c_str());
  }
  autoLoadSideLoadedKernelSpecsFromEnv();
}

void registerPilotKernelSpecs() { registerBuiltinKernelSpecs(); }

}  // namespace kernelspec
}  // namespace sd
