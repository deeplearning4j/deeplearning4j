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

#ifndef LIBND4J_KERNELSPEC_METAOPTABLE_H
#define LIBND4J_KERNELSPEC_METAOPTABLE_H

#include <graph/kernelspec/IArgVariants.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/KernelSpecFusedMembers.h>
#include <graph/kernelspec/RandomGenerationContract.h>
#include <system/common.h>

// The op table's lookup surface (ADR-0141 §1-§2). Every emitter backend asks
// these functions, and only these, which row an op has and what category that
// row places it in. A row is found by op identity: the legacy (family, opNum)
// tuple when the slot carries one, otherwise the canonical descriptor hash (or
// a descriptor alias registered for it). Op names never key a lookup.

namespace sd {
namespace kernelspec {

// The row for an op identity, or null when the op has none.
const KernelSpec* metaOpRow(LongType opHash, int legacyFamily, int legacyOpNum);

// The category of an op invocation: its row's category, UNSUPPORTED without a
// row. A legacy SCALAR row is BINARY_ELEMENTWISE; an invocation that binds its
// scalar operand from tArg 0 instead of a second tensor reads one tensor and is
// UNARY_ELEMENTWISE.
KernelCategory metaCategory(LongType opHash, int legacyFamily, int legacyOpNum, int tensorInputs,
                            int numTArgs);

// Tensor inputs a per-element invocation reads: its row's input count less the
// inputs it binds from tArgs (a legacy SCALAR or SCALAR_BOOL op given one
// tensor reads its scalar from tArg 0). -1 for an op without a row or of a
// structural category, whose recipe reads its inputs itself.
int metaReadCount(LongType opHash, int legacyFamily, int legacyOpNum, int tensorInputs, int numTArgs);

// The input an IDENTITY or CAST row's output takes its value from: the INPUT
// ordinal its body returns (assign forwards input 1), or input 0 for a
// body-less row. -1 when the row is missing, of another category, or its body
// computes a value instead of forwarding one.
int metaForwardedInput(const KernelSpec* row);

// A MATMUL row's composite expansion (rms_norm_linear, fused_gemm_swiglu), or
// MatmulExpansion::NONE for a row without one, of another category, or
// missing. Op names never key this; the row does.
MatmulExpansion metaMatmulExpansion(const KernelSpec* row);

// A SHAPE_MANIPULATION or DATA_MOVEMENT row's coordinate-remap expansion
// (permute, transpose, reshape, slice, concat, pad, ...), or
// LayoutExpansion::NONE the same way (ADR-0141 M5).
LayoutExpansion metaLayoutExpansion(const KernelSpec* row);

// A CONSTANT_GENERATION row's value-generation family (fill, iota, rng), or
// ConstantGenExpansion::NONE for a row without one, of another category, or
// missing. Op names never key this; the row does (ADR-0141 M5).
ConstantGenExpansion metaConstantGenExpansion(const KernelSpec* row);

// A CONSTANT_GENERATION IOTA row's affine/metadata family (range's
// arithmetic sequence, shape_of's shape-as-data, min_max_datatype's dtype
// limit, rank/size/size_at's own RANK_OF/SIZE_OF/SIZE_AT_OF, onehot/eye/
// lin_space/sequence_mask's own ONE_HOT/EYE/LINSPACE_LERP/SEQUENCE_MASK).
// ConstantGenIotaKind::UNRESOLVED for a row that is not IOTA, of another
// category, or missing, or for any future IOTA row added before it names an
// explicit family -- callers must check metaConstantGenExpansion() == IOTA
// first, and must decline-to-native on UNRESOLVED exactly as for any other
// unrecognized kind. This never defaults to meaning "is a range."
ConstantGenIotaKind metaConstantGenIotaKind(const KernelSpec* row);

// True for the RANK_OF/SIZE_OF/SIZE_AT_OF/SHAPE_OF corner of the IOTA family:
// a pure shape-metadata query whose value is the source tensor's own already-
// known static rank/length/extent/shape, carried as a literal (a single
// scalar for the first three, a short per-dimension vector for SHAPE_OF) --
// never a per-destination-coordinate affine map or comparison the way every
// other IOTA kind (ARITHMETIC_SEQUENCE/range, DTYPE_LIMIT/min_max_datatype's
// splat aside) is. This is a pure function of the kind value alone (ADR-0141
// M5: op names never key any of this), so every lane shares one answer
// instead of each re-deriving which kinds are "shape metadata." The lowered
// value of these four kinds is a Constant upload, never computed. Operand
// storage is still the lane's declaration (TensorLaneTable::holdsOutputs,
// ADR-0141): OpenVINO holds no 64-bit output, so an INT64 shape
// metadata output runs natively there. A lane's Range-primitive-specific
// overflow gate (e.g. OpenVINO's isOvIotaUnsafeOutputType, scoped to
// v4::Range's internal i32 accumulator) does not apply, since none of these
// four kinds ever lowers through Range. False for UNRESOLVED or any other
// kind.
bool isConstantGenIotaShapeMetadata(ConstantGenIotaKind kind);

// A CONSTANT_GENERATION RNG row's distribution kind (UNIFORM, GAUSSIAN,
// BERNOULLI, EXPONENTIAL, LOG_NORMAL, BINOMIAL, TRUNCATED_NORMAL, POISSON,
// GAMMA, ALPHA_DROPOUT, DROPOUT -- ConstantGenRngKind, KernelSpec.h), keyed
// against sd::kernelspec::RandomGenerationContract's own builder family.
// ConstantGenRngKind::UNIFORM for a row that is not RNG, of another
// category, or missing -- callers must check metaConstantGenExpansion() ==
// RNG first; this never defaults to meaning "is a uniform draw." Op names
// never key this; the row does (ADR-0141). A lane's RNG dispatch reads this
// field, not an opNumber or op-name switch.
ConstantGenRngKind metaConstantGenRngKind(const KernelSpec* row);

// A CONSTANT_GENERATION FILL row's own fixed splat value (fillAsRow's
// CONST_F body literal: ones_as = 1, zeros_as and its DECLARE_SYNs
// zeros_like/zeroslike = 0), written to *value with true returned. False,
// *value untouched, for a body-less FILL row (create: the declarable op
// reads its optional fill from tArg 0 at invocation time instead of a fixed
// row constant -- callers fall back to that tArg-0 convention themselves)
// or any non-FILL/missing row. Op names never key this; the row's own body
// shape does (ADR-0141 Sec.1).
bool metaConstantGenFillValue(const KernelSpec* row, double* value);

// True for a CONSTANT_GENERATION FILL row with no body (create) whose
// declarable op resolves its fill value from its own bArg(0) ("init")
// convention at invocation time -- never a tArg; see
// kernelspec::describeFillContract (ConstantGenerationContract.h) for the
// one shared derivation every lane reads. False for a row with a body
// (ones_as, zeros_as: metaConstantGenFillValue covers those), a body-less
// FILL row with no such convention (fill_as), or any non-FILL/missing row.
// Op names never key this; the row does.
bool metaConstantGenReadsInitBArg0(const KernelSpec* row);

// True when the row declares inputOrdinal as a scalar-bound input (read as a
// single element-0 scalar, never a per-lane broadcast operand) and the row is
// present. Does not check whether the invocation actually wires that many
// inputs; callers compare against their own wiring count.
bool metaIsScalarBoundInput(const KernelSpec* row, int inputOrdinal);

// True when a per-element row (has a body, per-element category) computes
// exactly INPUT(0) + INPUT(1) at its body's root -- the row property "this op
// is additive" (add, add_scalar, biasadd today), never gated on whether the
// op is named add/add_scalar/biasadd/bias_add (ADR-0141 Sec.1). False for a
// missing row, a body-less row, a non-per-element row, or a per-element row
// whose root computes something else.
bool metaIsAdditiveBody(const KernelSpec* row);

// Same contract as metaIsAdditiveBody, for INPUT(0) - INPUT(1) at the root
// (subtract today) -- the row property "this op is subtractive," never
// gated on the op being named subtract/sub (ADR-0141 Sec.1).
bool metaIsSubtractiveBody(const KernelSpec* row);

// Same contract as metaIsAdditiveBody, for INPUT(0) / INPUT(1) at the root
// (divide, realdiv today) -- the row property "this op is divisive," never
// gated on the op being named divide/realdiv (ADR-0141 Sec.1). A row whose
// body instead computes a reciprocal-multiply or any other DIV-free
// formulation of division does not match; the predicate reads the root op,
// not the op's mathematical effect.
bool metaIsDivisiveBody(const KernelSpec* row);

// Same contract as metaIsAdditiveBody, generalized to any single-child
// ExprOp at the root (EXP today, for the decomposed-softmax pattern's "exp"
// step) -- the row property "this op's body is exactly op(INPUT(0))," never
// gated on the op's name (ADR-0141 Sec.1). Gating on isPerElementCategory
// (via metaIsAdditiveBody's same contract) is what keeps this safe for
// composite rows: a REDUCTION row's internal ReducePass map/finalize
// ExprGraph (which may itself apply EXP, e.g. log-sum-exp) is never the
// row's own top-level `body` and never a per-element category, so it can
// never match here regardless of what its interior computes.
bool metaIsUnaryBody(const KernelSpec* row, ExprOp op);

template <typename Slot>
const KernelSpec* metaOpRow(const Slot& slot) {
  return metaOpRow(slot.ident.opHash, slot.legacy.legacyOpType, slot.legacy.legacyOpNum);
}

// A row the caller may lower through `category`'s contract (REDUCE/NORM/
// MATMUL dispatch), or null with `reason` set otherwise. Every compiled
// graph-backend lane (MLX, OpenVINO, oneDNN Graph, ACL, NNAPI) gated this
// identically against its own lane-local copy; this is the one shared
// lookup they all forward to now instead of five lane-local duplicates of
// the same category comparison.
template <typename Slot>
const KernelSpec* metaTemplateRow(const Slot& slot, KernelCategory category, const char* categoryName,
                                   std::string& reason) {
  const KernelSpec* row = metaOpRow(slot);
  if (row == nullptr || row->category != category) {
    reason = std::string("the op has no ") + categoryName + " row";
    return nullptr;
  }
  return row;
}

// True when a row is one the generic per-element KernelExpr body walker can
// execute: it has a body AND its category is a per-element one (UNARY/
// BINARY/TERNARY_ELEMENTWISE, COMPARISON, LOGICAL, IDENTITY, CAST). False for
// a missing row, and false for a body-less row even when its category is
// nominally per-element (a CAST or IDENTITY row that only forwards an input,
// MATMUL, REDUCTION, and every other structural-category row) -- those rows
// belong to their own dedicated lowering tail, not the generic walker.
// Admission (does this slot's row let the walker run?) and lowering (does
// this pattern own the op, or must it decline to the op's own tail?) must
// both ask this one predicate so the two sides can never disagree about
// which rows the walker owns.
bool isKexprCoveredRow(const KernelSpec* row);
// Stable dtype-independent view, only after the invocation's argument policy
// admitted argumentBody. The registry row itself never advertises an unconditional MAP.
const KernelSpec* metaArgumentBodyRow(const KernelSpec* row);

// The structural half of kernel-expr-lane admission, shared by every compiled
// graph-backend lane (MLX, OpenVINO, oneDNN Graph, ACL, NNAPI): spec lookup,
// body-coverage, output-count, input-count, tArg binding and arity all read
// the same way regardless of lane. Only the final legality walk over the
// body's nodes is lane-specific, so it is left to `checkBody`.
//
// Coverage comes from the row's expression and the lane's primitive table,
// never a caller-selected category restriction. Reduction triples are not
// per-output bodies; index-space expressions are admitted by checkBody.
//
// The ONE row the central MAP program (planKernelExprMap, RowDispatch.h) binds for a slot, or null
// when the slot does not bind through that walker at all. Admission and binding both read it, so
// they can never disagree about which row they mean (ADR-0141).
//
// Covers hasKernelExprMapProgram's existing three cases unchanged (isKexprCoveredRow, the
// explicit-domain index-space body, fused_elementwise_chain) by returning the row itself, plus one
// addition: a stochasticBiasSum row (fused_bias_dropout_residual) swaps to its plain argumentBody
// MAP (metaArgumentBodyRow) for exactly the call describeStochasticBiasSumProgram resolves without
// the stochastic stage. That is the SAME function the central dispatcher's RANDOM_GENERATION
// selection (RowDispatch::stochasticBiasSum) calls to decide the OPPOSITE case (applyDropout), so
// the two decisions can never disagree -- never a second raw tArgs/bArgs decode here. A training-and-p>0 call returns null unconditionally: it belongs to the RNG/carrier
// path on every lane, never this one, so it can never double-admit.
//
// A row that declares body variants selected by its integer arguments (IArgVariants.h: a quantized block format, an
// FP8 format) answers first: the variant the call's own arguments name is that call's MAP row, whatever the registered
// row's category (a block decode is a DATA_MOVEMENT row with no body of its own), and a call whose arguments name no
// variant resolves exactly as before.
//
// The decision reads only the row, the call's wiring counts and its arguments;
// the slot form forwards a plan slot's, and a slot descriptor's caller passes
// its own.
inline const KernelSpec* kernelExprMapRowOf(const KernelSpec* row, int numInputs, int numOutputs,
                                            const LongType* iArgs, int numIArgs, const double* tArgs,
                                            int numTArgs, const bool* bArgs, int numBArgs) {
  if (const KernelSpec* variant = iArgVariantRow(row, iArgs, numIArgs)) return variant;
  if (hasKernelExprMapProgram(row)) return row;
  if (row == nullptr || !row->stochasticBiasSum) return nullptr;
  const auto program =
      describeStochasticBiasSumProgram(row, numInputs, numOutputs, tArgs, numTArgs, bArgs, numBArgs);
  if (!program.ok() || program.applyDropout) return nullptr;
  return metaArgumentBodyRow(row);
}
template <typename Slot>
const KernelSpec* kernelExprMapRowOf(const Slot& slot) {
  return kernelExprMapRowOf(metaOpRow(slot), slot.wiring.numInputs, slot.wiring.numOutputs, slot.args.iArgs,
                            slot.args.numIArgs, slot.args.tArgs, slot.args.numTArgs, slot.args.bArgs,
                            slot.args.numBArgs);
}

template <typename Slot>
KernelCategory metaCategory(const Slot& slot) {
  return metaCategory(slot.ident.opHash, slot.legacy.legacyOpType, slot.legacy.legacyOpNum,
                      slot.wiring.numInputs, slot.args.numTArgs);
}

template <typename Slot>
int metaReadCount(const Slot& slot) {
  return metaReadCount(slot.ident.opHash, slot.legacy.legacyOpType, slot.legacy.legacyOpNum,
                       slot.wiring.numInputs, slot.args.numTArgs);
}

template <typename Slot>
int metaForwardedInput(const Slot& slot) {
  return metaForwardedInput(metaOpRow(slot));
}

template <typename Slot>
bool metaIsAdditiveBody(const Slot& slot) {
  return metaIsAdditiveBody(metaOpRow(slot));
}

template <typename Slot>
bool metaIsSubtractiveBody(const Slot& slot) {
  return metaIsSubtractiveBody(metaOpRow(slot));
}

template <typename Slot>
bool metaIsDivisiveBody(const Slot& slot) {
  return metaIsDivisiveBody(metaOpRow(slot));
}

template <typename Slot>
bool metaIsUnaryBody(const Slot& slot, ExprOp op) {
  return metaIsUnaryBody(metaOpRow(slot), op);
}

template <typename Slot>
MatmulExpansion metaMatmulExpansion(const Slot& slot) {
  return metaMatmulExpansion(metaOpRow(slot));
}

template <typename Slot>
LayoutExpansion metaLayoutExpansion(const Slot& slot) {
  return metaLayoutExpansion(metaOpRow(slot));
}

template <typename Slot>
ConstantGenExpansion metaConstantGenExpansion(const Slot& slot) {
  return metaConstantGenExpansion(metaOpRow(slot));
}

template <typename Slot>
ConstantGenIotaKind metaConstantGenIotaKind(const Slot& slot) {
  return metaConstantGenIotaKind(metaOpRow(slot));
}

template <typename Slot>
ConstantGenRngKind metaConstantGenRngKind(const Slot& slot) {
  return metaConstantGenRngKind(metaOpRow(slot));
}

template <typename Slot>
bool metaConstantGenFillValue(const Slot& slot, double* value) {
  return metaConstantGenFillValue(metaOpRow(slot), value);
}

template <typename Slot>
bool metaConstantGenReadsInitBArg0(const Slot& slot) {
  return metaConstantGenReadsInitBArg0(metaOpRow(slot));
}

// True when the row declares inputOrdinal as a scalar-bound input AND the
// invocation actually wires that many inputs (the dynamic-bounds calling
// convention; a row can declare the ordinal while an invocation still uses
// the tArg-bound convention instead).
template <typename Slot>
bool metaIsScalarBoundInput(const Slot& slot, int inputOrdinal) {
  return metaIsScalarBoundInput(metaOpRow(slot), inputOrdinal) &&
      slot.wiring.numInputs > inputOrdinal;
}

// The value a call of `row` with these tArgs binds at fused binding profile
// position `position` (FusedBindingProfile::inputs, then ::scalars), read
// through the row's own binding, so a fused member's FIXED, SECONDARY and
// CLIP_MIN / CLIP_MAX operands resolve exactly as the row's own call does.
// Position p is the row's operand p (its inputs, then its scalars): the
// primary target's profile matches it slot for slot and an extraTarget's
// total operand count is the same (validateFusedProfile).
//  - A row input that is scalar bound k (KernelSpec::scalarBoundInputs) reads
//    tArg k (bindKernelExprTArgInputs; clipbyvalue's min / max are inputs 1, 2
//    from tArgs 0, 1), else its scalarBoundInputDefaults entry unless NaN.
//  - A legacy SCALAR row's operand 1 (LegacyScalarOp's y), in a call that
//    wires one tensor, reads tArg 0, with no default.
//  - Which row inputs a call binds from tArgs is kernelExprTArgInputCount's
//    answer for `tensorInputs` wired tensors, the rule bindKernelExprTArgInputs
//    binds by; a wired tensor's position is never a bound value.
//  - A row scalar that reads a tArg (scalarReadsTArg) reads its tArgIndex,
//    else its defaultValue unless it is required.
// False, with *value untouched, for a position that is a tensor the row never
// binds from a tArg, or a call without a required tArg: such an operand has no
// value a one-input fused member could capture. FusionPass reads every
// non-chain role through this one rule (ADR-0141 Sec.1): no role assumes a
// tArg position or which list the profile states it in.
bool metaFusedOperandTArgValue(const KernelSpec* row, size_t position, int tensorInputs, const double* tArgs,
                               int numTArgs, double* value);

// Categories the 1D element-wise Triton kernel fuses: the per-element
// categories plus REDUCTION and NORMALIZATION (their own emitters inside the
// kernel), SHAPE_MANIPULATION (SSA forwarding) and CONSTANT_GENERATION
// (splat). MATMUL, FUSED_ATTENTION, DATA_MOVEMENT, CONVOLUTION, ROPE and
// FUSED_LLM need their own kernel structure.
bool isElementwiseCompatible(KernelCategory c);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_METAOPTABLE_H
