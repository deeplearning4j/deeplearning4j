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

#ifndef LIBND4J_KERNELSPEC_ELEMENTWISEBINARYREGION_H
#define LIBND4J_KERNELSPEC_ELEMENTWISEBINARYREGION_H

#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/FusionHazards.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/RowDispatch.h>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

// ELEMENTWISE_BINARY/1 (ADR-0155 "Derived registration for delegation
// backends"): the central two-tensor-stream per-element region a vendor
// binary primitive (oneDNN's binary post-op family, cuDNN's OpTensor, ACL's
// arithmetic ops, ...) delegates to. This is the two-stream sibling of
// ELEMENTWISE/1 (RowDispatch.h's elementwiseRegionMapping / the
// RowProgramKind::MAP case in dispatchProgramMetadata): where ELEMENTWISE/1
// is keyed on the central activation classifier for a MAP with exactly one
// tensor stream, ELEMENTWISE_BINARY/1 is keyed on classifyBinaryElementwiseBody
// below for a MAP with exactly two. Both live on the SAME RowProgramKind::MAP
// case, split purely on tensor-stream count -- never on op name.
//
// This header declares the region vocabulary, the two body classifiers, the
// projection into DispatchProgramMetadata, the two dense mapping builders and
// the two call decoders. BINARY_OP (step 1, ADR-0155) is a plain binary
// ExprOp over two tensor streams; ACTIVATION_GRADIENT (step 2, ADR-0159
// Section 5 item G2) is "gradI = gradO (op) f'(x)" for a recognised
// activation f -- classified structurally by EpilogueDescriptor.cpp's
// classifyActivationGradientBody (central activation machinery, the same
// file that owns classifyActivationBody/classifyActivationDispatch for the
// forward direction), never from an op name. Every MAP this header cannot
// prove is a recognised BINARY_OP or ACTIVATION_GRADIENT body declines rather
// than guessing.

namespace sd {
namespace kernelspec {

// ELEMENTWISE_BINARY/1's own policy literals (dispatchProgramMetadata), the
// central region vocabulary every lane mapping pins against -- see
// RowDispatch.h's own kWindowPoolAssociationPolicy / kReduceSequentialFoldPolicy
// doc comment for why these are named constants rather than inline literals: a
// policy revision ("/2") re-keys every mapping in this one place instead of
// silently unmatching a lane's stale copy.
//   kElementwiseFloatPolicy: ADD/SUB/MUL/DIV/POW/MIN/MAX under a floating (or
//     DOUBLE) compute type -- native's own arithmetic, one IEEE rounding at
//     the primitive itself, then STORAGE_ROUND narrows the result once.
//   kElementwiseIntegerWrapPolicy: ADD/SUB/MUL under an integral compute type
//     -- native's two's-complement wraparound, no overflow trap.
//   kElementwiseIntegerQuotientPolicy: DIV under an integral compute type --
//     native's truncate-toward-zero quotient, a zero divisor gives zero, and
//     MIN/(-1) wraps (templatemath.h's integer_div).
//   kElementwiseComparePolicy: every CMP_* -- IEEE ordered compare, a NaN
//     operand makes every ordered compare false and CMP_NE true.
//   kElementwiseTruthPolicy: AND/OR -- native truthiness of each operand
//     (ConversionCompositions.h's TO_BOOL: nonzero, any NaN true, any
//     subnormal true), then the boolean AND/OR.
inline constexpr const char* kElementwiseFloatPolicy = "compute_type_ieee_one_rounding_then_storage_narrow/1";
inline constexpr const char* kElementwiseIntegerWrapPolicy = "two_complement_wrap/1";
inline constexpr const char* kElementwiseIntegerQuotientPolicy =
    "truncate_zero_divisor_gives_zero_min_over_minus_one_wraps/1";
inline constexpr const char* kElementwiseComparePolicy = "ieee_ordered_compare_nan_false_ne_true/1";
inline constexpr const char* kElementwiseTruthPolicy = "truth_nonzero_nan_true_subnormal_true/1";

// What ELEMENTWISE_BINARY/1's body computes. BINARY_OP (step 1) is a plain
// binary ExprOp (or the MIN/MAX SELECT idiom, or AND/OR over raw truthiness)
// over two distinct INPUT leaves; classifyBinaryElementwiseBody proves it.
// ACTIVATION_GRADIENT (step 2, ADR-0159 Section 5 item G2) is
// "gradI = gradO (op) f'(x)" for a recognised activation f -- relu_bp's
// select(x > 0, gradO, 0), sigmoid_bp's gradO * sigmoidDerivativeEquation(x)
// and their kin; EpilogueDescriptor.cpp's classifyActivationGradientBody
// proves it. Exactly one of the two classifiers can ever recognise a given
// two-stream body (classifyBinaryElementwiseBody never recognises an
// activation-gradient shape, and classifyActivationGradientBody never
// recognises a plain binary-op shape), so this attribute unambiguously tells
// a BINARY_OP-shaped region apart from an ACTIVATION_GRADIENT-shaped one for
// every mapping lane. projectElementwiseBinaryRegion declines a body neither
// classifier can prove, instead of guessing which one it is.
// IDIOM (ADR-0159 G18 part 2): a two-stream body that is one fixed
// composition rather than one ExprOp -- squared difference, prelu, axpy --
// proved structurally by classifyBinaryIdiomBody, never from an op name.
enum class ElementwiseBody : uint8_t { BINARY_OP = 0, ACTIVATION_GRADIENT = 1, IDIOM = 2 };

// The IDIOM bodies classifyBinaryIdiomBody recognises (exact ExprGraph shapes):
//   SQUARED_DIFFERENCE: MUL(n, n) over ONE node n = STORAGE_ROUND(SUB(INPUT a,
//     INPUT b)), a != b (squaredDifferenceEquation): (a - b) rounds to storage,
//     then squares. Operands (a, b) in the body's own SUB order.
//   PRELU: SELECT(CMP_LT(INPUT x, CONST_F 0), MUL(INPUT alpha, INPUT x),
//     INPUT x), the same x leaf all three times (leakyReluEquation with alpha a
//     STREAM -- lrelu's tArg alpha is ELEMENTWISE/1, never this). Operands
//     (x, alpha). NaN x and -0 take the else arm (x itself).
//   AXPY: ADD(MUL(INPUT s, INPUT y), INPUT x), s, x, y distinct
//     (generic/blas/axpy.cpp's params[0] * y + x). Operands (x, y); s is the
//     scalar: a bound tArg/default value (projected as `idiom_scalar`) or a
//     third SINGLE_ELEMENT tensor operand (`idiom_scalar_operand` = 1).
enum class BinaryIdiom : uint8_t { NONE = 0, SQUARED_DIFFERENCE = 1, PRELU = 2, AXPY = 3 };

// Every IDIOM body computes in the row's own native contract (each node
// rounding exactly as the body states); a vendor entry restates it by name.
inline constexpr const char* kElementwiseIdiomPolicy = "native_composition_storage_rounded_per_body/1";

// classifyBinaryIdiomBody's result: `a`/`b` are the two operand INPUT
// ordinals in the idiom's own operand order (above); `scalar` is AXPY's scale
// INPUT ordinal (-1 otherwise).
struct BinaryIdiomDescriptor {
  std::string reason;
  BinaryIdiom idiom = BinaryIdiom::NONE;
  int32_t a = -1;
  int32_t b = -1;
  int32_t scalar = -1;
  bool ok() const { return reason.empty(); }
};
BinaryIdiomDescriptor classifyBinaryIdiomBody(const ExprGraph& graph);

// How one operand of the region is read over the index space `plan.space`
// (KernelExprEmitter.h's KernelExprRead, the same read ELEMENTWISE/1's single
// stream pins to kernelExprReadIsIndex):
//   FULL:           read at the C-order index itself, identically shaped to
//                   the output (kernelExprReadIsIndex).
//   BROADCAST:      the read is a pure unit-dimension broadcast of the
//                   operand's own shape (insert/drop size-1 axes only, never a
//                   regrouping reshape) -- some axes read with a nonzero
//                   scale, others (the broadcast axes) read at scale 0.
//   SINGLE_ELEMENT: every axis reads at scale 0 -- the same one element
//                   everywhere in the output.
enum class ElementwisePlacement : uint8_t { FULL = 0, BROADCAST = 1, SINGLE_ELEMENT = 2 };

// The two operands' placements, in the classifier's a/b order (see
// BinaryElementwiseDescriptor below) -- NOT slot input order.
struct ElementwisePlacements {
  ElementwisePlacement a = ElementwisePlacement::FULL;
  ElementwisePlacement b = ElementwisePlacement::FULL;
};

// classifyBinaryElementwiseBody's result. `a` / `b` are the body's two
// operands' INPUT ordinals (KernelExprMapPlan::inputs indices), in the
// EXACT order the ExprGraph's own root node holds them -- never reordered to
// match native slot numbering. This is what makes rsub (SUB with its tensor
// operands swapped relative to "x - y") fall out correctly for free: rsub's
// body is still plain SUB(a, b), so `a`/`b` already name "whichever operand
// the body subtracts from which", and a lane that binds result.inputs in
// THIS order (projectElementwiseBinaryRegion does) reproduces native's
// subtraction order without ever reading an op name.
//
// `pick` is non-ordered() (FusionHazards.h) for every op except MIN/MAX (the
// direct ExprOp or the SELECT compare idiom): the NaN/tie winner a vendor
// fusion binding this op to its own primitive slots must reproduce
// (orderedPickBindingRejection).
struct BinaryElementwiseDescriptor {
  std::string reason;
  ExprOp op = ExprOp::ADD;
  int32_t a = -1;
  int32_t b = -1;
  OrderedPick pick;
  bool ok() const { return reason.empty(); }
};

// Structural classifier, op-code/operand-identity only (ADR-0141: "Lanes
// must never branch on ... op name; they see only the KernelSpec ExprGraph"):
// the body's root must be
//   - a direct binary ExprOp (ADD, SUB, MUL, DIV, POW, MIN, MAX, CMP_LT,
//     CMP_LE, CMP_GT, CMP_GE, CMP_EQ, CMP_NE) over two distinct top-level
//     INPUT leaves, or
//   - AND / OR over two distinct top-level INPUT leaves OR TRUTH(INPUT)
//     leaves (native's own raw-truthiness read of each boolean operand), or
//   - a SELECT node classifySelectCompareIdiom (KernelExpr.h) recognises as
//     the MAX or MIN compare idiom (never MAX_SWAPPED: that idiom's shape is
//     reluEquation's threshold-select, not a symmetric two-tensor binary op).
// Every other root (a composed body, a ternary SELECT outside the MIN/MAX
// idiom, a unary wrapper, a precision-scoped or non-contraction-boundary
// node) declines with a reason. Never recognizes ACTIVATION_GRADIENT bodies
// (see the enum's own doc comment).
BinaryElementwiseDescriptor classifyBinaryElementwiseBody(const ExprGraph& graph);

// Projects `d` (a RowProgramKind::MAP dispatch with exactly two unbound,
// non-viaOutput tensor stream inputs) into `result` as ELEMENTWISE_BINARY/1:
// semantic, member-local inputs (in the classifier's a/b order) and outputs,
// and every region-specific attribute (elementwise_body, binary_op,
// binary_policy, operand_reading, pick, broadcast, input_aligned_shape_<i>,
// input_aligned_strides_<i>). The shared compute_type/storage_type/
// input_*/output_* attributes every dispatchProgramMetadata case gets are
// appended by dispatchProgramMetadata's own common tail AFTER this call
// returns -- this function never duplicates them.
//
// A body classifyBinaryElementwiseBody cannot prove is BINARY_OP falls
// through to EpilogueDescriptor.cpp's classifyActivationGradientBody: the
// SAME two tensor streams, read at their FIXED (x, gradO) roles -- INPUT
// ordinal 0 is x, ordinal 1 is gradO, the convention every activation
// backprop row in KernelSpecOpTable.cpp follows and activationGradientMapping's
// own operand order (0 = x, 1 = gradO) states -- proved as "gradI = gradO
// (op) f'(x)" for a recognised activation f, never guessed from either
// classifier's absence of a match on the other's shape.
//
// Returns true and leaves `result` complete on success. Returns false and
// sets `result.reason` (leaving `result.semantic` empty) on every decline:
// the plan not admitted, an index read, a non-single or summed/zero-length
// output, a tensor-stream count other than two, a classified operand that is
// bound/viaOutput/out of range, an operand placement
// (classifyElementwisePlacement, impl-local) that is none of
// FULL/BROADCAST/SINGLE_ELEMENT (BINARY_OP) or not identically shaped over
// the full output space (ACTIVATION_GRADIENT, which never broadcasts x
// against gradO), or a body neither classifyBinaryElementwiseBody nor
// classifyActivationGradientBody can prove (SELU/SOFTSIGN/HARDSIGMOID/
// rational-tanh/cube backprop rows and the like: native serves them).
bool projectElementwiseBinaryRegion(const RowDispatch& d, DispatchProgramMetadata& result);

// The dense ELEMENTWISE_BINARY/1 mapping a vendor single-primitive binary op
// implements (ADR-0155), mirroring elementwiseRegionMapping /
// reduceRegionMapping's own shape: `op` + `placements` is the ONE pattern
// match (admission stack step 3) -- the central classifier already proved
// the row's body IS exactly `op` over two operands read as `placements`
// states, so a vendor entry only pins which op, which placement combination
// and which storage/compute/result types its own primitive implements.
// `storage` is both operands' shared storage type (a mixed-storage overload,
// pinning each operand's storage independently, is intentionally not
// declared yet -- see the comment just below this function).
ProgramApiMapping binaryElementwiseMapping(const char* api, const char* entry, int revision, ExprOp op,
                                           DataType storage, DataType compute, DataType result,
                                           ElementwisePlacements placements, bool approximateTranscendental = false);

// Not yet declared (ADR-0155 step 2): a vendor whose two operands are read in
// DIFFERENT storage types (e.g. a FLOAT32 x FLOAT16 add) would need
//   ProgramApiMapping binaryElementwiseMapping(const char* api, const char* entry, int revision,
//       ExprOp op, DataType storageA, DataType storageB, DataType compute, DataType result,
//       ElementwisePlacements placements, bool approximateTranscendental = false);
// pinning input_storage_0 / input_storage_1 to storageA / storageB
// independently instead of the single `storage` the overload above shares
// between both operands.

// The dense ELEMENTWISE_BINARY/1 mapping a vendor single-primitive
// activation-BACKWARD op implements (ADR-0159 Section 5 item G2), mirroring
// elementwiseRegionMapping's own (storage, activation) shape -- the SAME
// pattern binaryElementwiseMapping mirrors for reduceRegionMapping, now one
// level removed: ELEMENTWISE/1's forward activation builder pins (storage,
// activation) for a ONE-stream body; this is its exact two-stream backward
// counterpart. The central classifier (classifyActivationGradientBody,
// reached from projectElementwiseBinaryRegion above) already proved the
// row's body IS exactly "gradI = gradO (op) f'(activation)(x)", so a vendor
// entry only pins which activation and which storage type its own primitive
// implements. API inputs: 0 = x (the forward input), 1 = gradO; API result
// 0 = gradI. `storage` is shared by x, gradO and gradI (a mixed-storage
// overload is intentionally not declared yet, mirroring
// binaryElementwiseMapping's own comment just above).
ProgramApiMapping activationGradientMapping(const char* api, const char* entry, int revision, DataType storage,
                                            EpilogueActivation activation, bool approximateTranscendental);

// A resolved ELEMENTWISE_BINARY/1 call's attributes, decoded once for every
// translating/delegating lane, mirroring decodeWindowRegion. `reason` is
// non-empty when the call is not a complete region (a lane throws it as a
// defect: resolution already matched the mapping). Shared by both body
// shapes (`body` tells them apart); the BINARY_OP-only fields (op/pick/
// placements/aligned shapes) are decodeElementwiseBinaryRegion's own, the
// ACTIVATION_GRADIENT-only fields (activation/activationScale/
// activationAlpha/clampLow/clampHigh/clampNan/activationNumerics) are
// decodeActivationGradientRegion's own -- a lane calls whichever decoder
// matches the body shape its OWN mapping entries registered for, since a
// resolved call only ever carries the attributes its own mapping's
// constraints+pass-through list named (ElementwiseBinaryRegion.cpp's
// binaryElementwiseMapping / activationGradientMapping).
struct ElementwiseBinaryRegion {
  std::string reason;
  ElementwiseBody body = ElementwiseBody::BINARY_OP;
  ExprOp op = ExprOp::ADD;
  OrderedPick pick;
  ElementwisePlacements placements;
  // Operand 0 / operand 1's shape as read over the region's index space
  // (space-rank long, unit-dim broadcast/SINGLE_ELEMENT axes read as extent
  // 1) and the matching per-space-axis read scale (KernelExprRead::scales --
  // 0 on every broadcast/unit axis, never a native element stride by
  // itself).
  std::vector<LongType> alignedShape0, alignedStrides0;
  std::vector<LongType> alignedShape1, alignedStrides1;
  // ACTIVATION_GRADIENT only: the forward activation this row's
  // gradI = gradO * f'(x) body computes the derivative of, and the SAME
  // classifier-derived parameters/numerics ELEMENTWISE/1's own
  // activation_parameters/clamp_nan/activation_numerics attributes carry
  // (RowDispatch.h's elementwiseRegionMapping).
  EpilogueActivation activation = EpilogueActivation::NONE;
  double activationScale = 0.0;
  double activationAlpha = 0.0;
  double clampLow = 0.0, clampHigh = 0.0;
  // EpilogueDescriptor::clampLowCompare / clampHighCompare: NaN = the bound's own value.
  double clampLowCompare = std::numeric_limits<double>::quiet_NaN();
  double clampHighCompare = std::numeric_limits<double>::quiet_NaN();
  EpilogueClampNaN clampNan = EpilogueClampNaN::UNSPECIFIED;
  uint32_t activationNumerics = 0;
  // IDIOM only (decodeBinaryIdiomRegion): which idiom, and AXPY's scale --
  // the bound value, or (idiomScalarOperand) API operand 2's element 0.
  BinaryIdiom idiom = BinaryIdiom::NONE;
  double idiomScalar = 0.0;
  bool idiomScalarOperand = false;
  bool ok() const { return reason.empty(); }
};
ElementwiseBinaryRegion decodeElementwiseBinaryRegion(const ResolvedProgramCall& call);

// The ELEMENTWISE_BINARY/1 IDIOM mapping a vendor primitive implementing one
// whole idiom declares: pins elementwise_body = IDIOM, binary_idiom,
// binary_policy (kElementwiseIdiomPolicy), the (a, b) placement pair and the
// storage. API operands 0/1 are the idiom's (a, b); `scalarOperand` (AXPY
// only) adds API operand 2, the scale read as one element.
ProgramApiMapping binaryIdiomMapping(const char* api, const char* entry, int revision, BinaryIdiom idiom,
                                     DataType storage, ElementwisePlacements placements, bool scalarOperand = false);

// A resolved IDIOM call, decoded once for every lane: placements, aligned
// shapes/strides, idiom, and AXPY's scale. `body` is always IDIOM.
ElementwiseBinaryRegion decodeBinaryIdiomRegion(const ResolvedProgramCall& call);

// The ACTIVATION_GRADIENT sibling of decodeElementwiseBinaryRegion: decodes
// only `activation`/`activation_parameters`/`clamp_nan`/`activation_numerics`
// (never binary_op/pick/broadcast/aligned shapes, which an
// ACTIVATION_GRADIENT call's own mapping never projects -- see
// activationGradientMapping's pass-through list). A lane that maps
// activationGradientMapping entries calls this instead of
// decodeElementwiseBinaryRegion; `result.body` is always ACTIVATION_GRADIENT.
ElementwiseBinaryRegion decodeActivationGradientRegion(const ResolvedProgramCall& call);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ELEMENTWISEBINARYREGION_H
