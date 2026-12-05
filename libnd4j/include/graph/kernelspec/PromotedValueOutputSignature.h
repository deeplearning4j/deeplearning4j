/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_PROMOTED_VALUE_OUTPUT_SIGNATURE_H
#define LIBND4J_KERNELSPEC_PROMOTED_VALUE_OUTPUT_SIGNATURE_H

// The one statement of the PROMOTED value-output contract: a float kernel whose operands keep their own storage types,
// whose body has one VALUE operand (input 0) that its STORAGE_ROUND rounds to, and whose output type Z is the caller's.
//
// The native shape is activation_mul (helpers/activation_mul.h: silu_and_mul, gelu_and_mul), two stages:
//
//   act = static_cast<X>(f(gate)):            f evaluates in AccX = AggregateType<X> and rounds to X;
//   z   = static_cast<Z>(AccP(act) * AccP(up)):   AccP = AggregateType<promote_type3<X, Y, Z>>, one rounding: the store.
//
// X, Y and Z are independent floating types, and the two stages accumulate in different types when X is narrower than a
// DOUBLE Y or Z (AccX = FLOAT32, AccP = DOUBLE). No new operation, signature field or compute type states that: every
// piece is one the framework already has, and this contract only admits them together.
//
//   operands     WIDEN (MapTemplates.h step 1) carries each input from its OWN storage type to the compute type and the
//                one NARROW (step 4) carries the result to Z's, so the operand tuple (X, Y, Z) needs no statement beyond
//                the signature's masks: float inputs of independent types, a float output, outputRule ANY_IN_MASK with
//                independentOutputType (admitKernelExpr already puts the body's value type on input 0, X, for it).
//   compute      PROMOTED over every operand, the inputs AND the output (promotedCompute, KernelExprEmitter.cpp): DOUBLE
//                when any of X, Y, Z is DOUBLE, FLOAT32 otherwise -- AccP. A SAME_AS_INPUT0 PROMOTED signature (prelu,
//                swish_mul_bp, crop_and_resize) has Z = X by signatureCovers, so folding the output in changes nothing
//                for it.
//   the round    the body's STORAGE_ROUND is native's static_cast<X>, a round to the VALUE operand's storage, never to Z.
//                describeMap composes it as CONVERT(CONVERT(f, X), compute) -- the pair stagedFloatOutputGraph already
//                composes for a staged output -- and, unlike a staged output, does not stage the root through X: the
//                product rounds once, at the store (promotedValueRoundGraph).
//   the second   f evaluates in AccX. Where AccX is narrower than the walk's compute type (X narrower than a DOUBLE Y or
//   accumulator  Z) the nodes under the STORAGE_ROUND carry the node-level scope ExprNode::computeType = AccX, the one
//                mechanism every lane's node policy implements (NodePolicyTemplates.h and each lane's own registration),
//                and a composition inherits that scope and picks its coefficients at its width (composeExprGraphWith).
//
// Per operand tuple (X, Y, Z), which the single signature states in full (4 x 4 x 4 = 64 tuples):
//
//   X = DOUBLE                       compute DOUBLE = AccX = AccP; the round is the identity (elided); the product narrows
//                                    to any Z at the store.
//   X narrower, no DOUBLE in Y or Z  compute FLOAT32 = AccX = AccP; the round to X is a CONVERT pair (the identity for
//                                    FLOAT), the product narrows to any Z at the store.
//   X narrower, Y or Z DOUBLE        compute DOUBLE = AccP; f is scoped to FLOAT32 = AccX, rounded to X, converted up;
//                                    the product runs in DOUBLE and narrows to Z.
//
// Header-only and free of KernelSpec.h and KernelExprMath.h edits on purpose: both are included by every kernelspec
// translation unit (KernelExprMath.h by every lane). The one rewrite is declared here and defined beside
// stagedFloatOutputGraph in KernelExprMath.cpp.

#include <array/DataType.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/KernelSpec.h>

#include <cstdint>

namespace sd {
namespace kernelspec {

constexpr const char* kPromotedValueOutputNote =
    "operands of independent float types: the value operand (input 0) rounds to its own type after evaluating in its own "
    "accumulation type, the rest of the body evaluates in the promoted accumulation type of every operand and the "
    "output, and the result rounds once to the output type";

// `numInputs` float operands, input 0 the value operand, to an independent float output.
inline KernelTypeSignature builtinPromotedValueOutputSignature(int numInputs) {
  KernelTypeSignature signature;
  signature.inputs.assign(static_cast<size_t>(numInputs), KDT_FLOAT_TYPES);
  signature.sameInputTypes = false;
  signature.output = KDT_FLOAT_TYPES;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.independentOutputType = true;
  signature.compute = KernelComputeType::PROMOTED;
  signature.bodyDescribes = true;
  signature.note = kPromotedValueOutputNote;
  return signature;
}

// True for exactly the signatures builtinPromotedValueOutputSignature produces, over any float masks: PROMOTED compute, an
// independent output, float operands and a float output. No predicate (BOOL output), index operand or integer tuple
// matches, and a SAME_AS_INPUT0 PROMOTED signature is never this contract.
inline bool isPromotedValueOutputSignature(const KernelTypeSignature& signature) {
  if (signature.compute != KernelComputeType::PROMOTED || signature.outputRule != KernelOutputRule::ANY_IN_MASK ||
      !signature.independentOutputType || signature.predicateInputs != 0 || signature.indexInputs != 0 ||
      signature.inputs.empty())
    return false;
  if (signature.output == 0 || (signature.output & ~KDT_FLOAT_TYPES) != 0) return false;
  for (uint32_t mask : signature.inputs)
    if (mask == 0 || (mask & ~KDT_FLOAT_TYPES) != 0) return false;
  return true;
}

// Whether an invocation of this contract needs describeMap's rewrite: the body's STORAGE_ROUND rounds to the invocation's
// storage (the output's type Z), which is native's static_cast<X> only where Z is the value operand's type X, and every
// node evaluates in the walk's compute type, which is native's AggregateType<X> only where that is the compute type. An
// invocation where both hold (Z = X, and no DOUBLE operand beside a narrower X: every tuple the SAME_AS_INPUT0 form
// stated) keeps the STORAGE_ROUND every lane already maps.
inline bool promotedValueOutputNeedsRound(DataType valueStorage, DataType storage, DataType compute) {
  return valueStorage != storage || doubleOrFloat32Accumulator(valueStorage) != compute;
}

// The body describeMap hands every lane for an invocation of this contract: `value` is the value operand's storage type
// (the invocation's valueStorage) and `compute` its compute type. Every STORAGE_ROUND becomes the round to `value` and
// the return to `compute` (a CONVERT pair, each conversion that would be the identity left out); the nodes under it
// evaluate in `value`'s own accumulation type, scoped to it (ExprNode::computeType) where that type is narrower than
// `compute`; the root is not staged through `value`. A body with a BOUNDED_LOOP or INPUT_GATHER is outside the contract
// (validate() rejects it).
ExprGraph promotedValueRoundGraph(const ExprGraph& graph, DataType value, DataType compute);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_PROMOTED_VALUE_OUTPUT_SIGNATURE_H
