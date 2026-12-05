/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_ACTIVATION_MUL_SIGNATURE_H
#define LIBND4J_KERNELSPEC_ACTIVATION_MUL_SIGNATURE_H

// The one statement of the operand tuples of the activation-and-multiply rows (silu_and_mul, gelu_and_mul).
//
// Both natives follow the contract of ops/declarable/helpers/activation_mul.h: the gate X, the up operand Y and the
// output Z are independent floating types (DECLARE_TYPES: ALL_FLOATS for both inputs and the output), and
//
//   act = static_cast<X>(activation(gate)):  the activation evaluates in AggregateType<X>, rounded to X;
//   z   = static_cast<Z>(AccP(act) * AccP(up)):  AccP = AggregateType<promote_type3<X, Y, Z>>,
//         and the one rounding of the product is the store.
//
// That is PromotedValueOutputSignature.h's contract for two operands, so both rows state it with the one signature
// builtinPromotedValueOutputSignature(2) and describe EVERY tuple native admits: the 4 x 4 x 4 = 64 (gate, up, out)
// tuples over {HALF, BFLOAT16, FLOAT, DOUBLE}. The compute type is AccP (FLOAT32, or DOUBLE when any of X, Y, Z is
// DOUBLE); the body's one STORAGE_ROUND is the round to X, and where X's own accumulation type (FLOAT32 for a HALF,
// BFLOAT16 or FLOAT gate) is narrower than AccP -- a DOUBLE up operand or output beside such a gate -- the activation
// evaluates scoped to it, rounded to X, and only then enters the DOUBLE product (describeMap's promotedValueRoundGraph).
// ADR-0131's "Activation-and-multiply states every (gate, up, out) tuple" section records the contract and its tuple
// classes.
//
// Header-only and free of KernelSpec.h edits on purpose: KernelSpec.h is included by every kernelspec translation unit.

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/PromotedValueOutputSignature.h>

namespace sd {
namespace kernelspec {

constexpr const char* kActivationMulNote =
    "gate, up and output of independent floating types: the activation evaluates in the gate's accumulation type and "
    "rounds to the gate's type, the product with up evaluates in the accumulation type of the promoted gate, up and "
    "output types and rounds once to the output";

// (gate X, up Y) -> out Z for every X, Y, Z in {HALF, BFLOAT16, FLOAT, DOUBLE}.
inline KernelTypeSignature activationMulSignature() {
  KernelTypeSignature signature = builtinPromotedValueOutputSignature(2);
  signature.note = kActivationMulNote;
  return signature;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ACTIVATION_MUL_SIGNATURE_H
