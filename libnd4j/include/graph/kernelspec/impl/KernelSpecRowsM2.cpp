/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch M2: predicates, activations, scalar/elementwise maps,
// comparisons and bit ops -- pure ExprGraph bodies built from the existing
// ExprOps and shared compositions (composeZeta, composeIgamma, sgnEquation).
// See KernelSpecBatchRows.h for the contract.
//
// The three activation ops this file was assigned without a row (prelu_bp, crelu,
// crelu_bp) register NO row, on purpose. Each was read against its native body and
// CPU/CUDA helpers (paths below are under libnd4j/include/ops/declarable/) and
// against the rows an activation can copy: the prelu forward row and the
// maximum_bp / biasadd_bp / swish_mul_bp gradient MAPs (KernelSpecOpTable.cpp), and
// the swiglu / geglu / reglu last-axis-halves rows. A row whose lanes compute a
// different equation than native -- or one the catalog gate rejects -- is worse
// than no row: KernelSpecLaneRowParityTest builds its native baseline from the
// row's own samples, and crossCheckKernelSpecCatalogRegistration() is a hard gate
// (KernelSpecConsistency.cpp:1458). Class A (a row) is therefore empty for these
// three; there is no class C or D (all are kernels, and each misses a named piece,
// never an op-shaped kind: ADR-0184 decision 3). The route of each op is recorded
// here so each row is one builder chain the day what it misses lands. crelu and
// crelu_bp no longer miss the axis-extent leaf: ExprOp::OUTPUT_EXTENT (KernelExpr.h)
// has landed, and what they still miss is recorded under each.
//
// Class B -- named fields, leaves, categories or building blocks are missing:
//   prelu_bp (generic/nn/activations/prelu.cpp:77-159; helpers/cpu/activations.cpp:
//   179-229; helpers/cuda/activations.cu:123-207)
//     Native. x, alpha, dLdO -> dLdI (x's shape and type) and dLdA (alpha's shape and
//     type) (CONFIGURABLE_OP_IMPL(prelu_bp, 3, 2, true, 0, 0), :77); the iArgs are
//     the shared axes (preluAlphaShape, :93-95; helpers/impl/prelu.cpp:26-63). dLdO
//     and dLdI must have x's type (:97-100), dLdA alpha's (:101-103); dLdO has x's
//     shape or one element, a scalar being broadcast by assign (:104-116). Per
//     element, in AccT = AggregateType<promote_type<X, Y>>: x < 0 gives
//     dLdI = X(dLdO * alpha) and dLdA[slot] += dLdO * x; otherwise dLdI = dLdO and
//     nothing accumulates (a NaN x takes this branch); dLdA = Y(sum)
//     (cpu/activations.cpp:212-228). The fold order of dLdA differs by backend: the
//     CPU sums sequentially in logical C order (cpu/activations.cpp:196-221), CUDA
//     adds atomically into an AccT array (cuda/activations.cu:162-166, :174-206), so
//     no single association exists to state.
//     The row is expressible with today's pieces: the gradient MAP of maximum_bp and
//     biasadd_bp (REDUCTION, indexSpaceInput = input 0, outputs {0, no sum} and
//     {1 = alpha, sumsBroadcastAxes}) over a PROMOTED 3-input signature (the prelu
//     forward row's compute, KernelSpecOpTable.cpp:5392-5404), alignments
//     {TRAILING, SHARED_AXES, SCALAR_OR_SAME_SHAPE}, body
//     {select(x < 0, dLdO * alpha, dLdO), select(x < 0, dLdO * x, 0)}.
//     Why it is not registered.
//       1. CATEGORY_TRAIT_MISSING. A gradient MAP is a REDUCTION row, and the catalog
//          gate requires the op-local descriptor to state the row's category trait
//          (KernelSpecConsistency.cpp:1480-1484). DECLARE_TYPES(prelu_bp) states
//          FULLY_WRITING | ACTIVATION | BACKWARD (:151-152) although its own comment
//          calls dAlpha "a reduction over the input dimensions" (:149-150);
//          maximum_bp (maximum.cpp:79-80) and biasadd_bp (bias_add.cpp:110-111) state
//          OP_TRAIT_REDUCTION. A BINARY / TERNARY elementwise row fails the same
//          gate. The only category that names no trait and may still carry a body,
//          IDENTITY, states a value forwarded unchanged (KernelSpec.cpp:125-127,
//          :2010-2011), which dLdI is not; choosing a category to dodge the trait
//          predicate is what KernelSpec.h:107-115 (LINEAR_SOLVE) rules out. The fix is
//          one trait on the op: OP_TRAIT_REDUCTION at prelu.cpp:151.
//       2. ADR-0169 decision 3: a new _bp row is derived from its forward row by the
//          ADR-0156 P2 adjoint table (R1), not hand-written, and the batches that
//          wait on it say so (KernelSpecRowsM1.cpp:2-5 binary _bp,
//          KernelSpecRowsRB.cpp:2-4, KernelSpecRowsLB.cpp:2-4). prelu is a BINARY
//          forward row with a broadcast operand, so its _bp is of the kind M1's
//          header assigns to the table; a hand-written row would be one the table
//          later has to replace.
//     dtypes: ALL_FLOATS on all five slots (:153-158) -> KDT_FLOAT_TYPES, with
//     native's REQUIREs on top (dLdO / dLdI = x's type, dLdA = alpha's). Output 1 is
//     alpha-typed, so the row needs output specs {likeInput 0} and {likeInput 1}.
//     Samples: x [2, 3, 4], alpha [3, 4], dLdO [2, 3, 4] (no iArgs); a shared-axis
//     case x [2, 3, 4], alpha [1, 4], dLdO [2, 3, 4] with iArgs {1}.
//
//   crelu (generic/nn/activations/crelu.cpp, CUSTOM_OP_IMPL(crelu))
//     Native. x of rank >= 1, numeric or boolean (a string is rejected) ->
//     relu(concat({x, -x}, last axis)) of shape [..., 2 * C] (DECLARE_SHAPE_FN(crelu)):
//     out[..., j] = relu(x[..., j]) for j < C and relu(-x[..., j - C])
//     otherwise, relu being scalar::RELU with threshold 0, stored in x's type; a BOOL
//     or unsigned x is never negative, so its second half is zero and no relu runs.
//     Traits FULLY_WRITING | ACTIVATION (DECLARE_TYPES(crelu)), no UNARY_ELEMENTWISE:
//     the output doubles the last extent, so it is not a same-position map of its
//     input (the comment there; blocker 1 below).
//     Input 0 is ANY with setSameMode(true) (DECLARE_TYPES(crelu)).
//     What landed. The axis-extent leaf this note named as the one missing piece now
//     exists: ExprOp::OUTPUT_EXTENT (KernelExpr.h) is the element count of output
//     axis `index` of output 0, in OUTPUT_COORD's axis encoding (a negative index
//     counts from the end, the encoding the pre_emphasis row in KernelSpecRowsAU.cpp
//     uses with OUTPUT_COORD(-1)), resolved by the same exprOutputCoordAxis against
//     the shape each lane already resolves OUTPUT_COORD against. Every lowering lane
//     maps it, or declines it as it declines OUTPUT_COORD (oneDNN Graph). Here it is
//     the output's own last extent 2C, so C is OUTPUT_EXTENT(-1) / 2. No registered
//     row reads it yet; each lane's value is checked against the reference lane by
//     the leaf's transient probe row (TransientElementwiseRow.cpp) and by
//     KernelPrimitiveTransientLaneProbeTest#outputExtentLeafIsProbedOnEveryLane.
//     Why there is still no row. Two pieces are missing, and neither is the extent.
//       1. No category carries the body. A row states a body only in a per-element
//          category, CONSTANT_GENERATION, or a gradient map (KernelSpec.cpp:2048-2052;
//          the structural categories are body-less, KernelSpec.h:57-65), and the
//          catalog gate requires the op-local descriptor to state the row's category
//          trait (KernelSpecConsistency.cpp:1502-1507; kernelCategoryTrait,
//          KernelSpec.cpp:104-146). DECLARE_TYPES(crelu) states FULLY_WRITING |
//          ACTIVATION and says why it is not UNARY_ELEMENTWISE (crelu.cpp:67-70):
//          FusionPass's isElementwiseSlot, NativePlanCompiler's in-place alias and the
//          chain consumers read that trait as a same-position map into an output of
//          the input's shape, and crelu doubles the last extent. Stating it would hand
//          the op to those consumers as a same-shape map. IDENTITY is the one
//          body-capable category that names no trait (KernelSpec.cpp:126-129), and it
//          states a value forwarded unchanged, which relu(+-x) is not; choosing a
//          category to satisfy the predicate is what the LINEAR_SOLVE comment in
//          KernelSpec.h (:108-116) rules out.
//       2. No read states this geometry at every rank. The body reads x at
//          (..., j mod C), and INPUT_GATHER takes one coordinate expression per axis of
//          its input (KernelExpr.h:416-418), so a static body is pinned to one rank,
//          the pinning OUTPUT_COORD's negative axis exists to avoid; one body cannot
//          serve ranks 1, 2 and 3. The reads that follow the dispatched rank are built
//          per dispatch from the dispatched shapes, and none states this one.
//          INPUT_SHIFTED (shiftedMapReadGraph, RowDispatchTemplates.h:2644-2661)
//          shifts by a registration-time constant, normalized modulo the source's
//          extent, so it wraps once and wraps nothing for a shift that is 0 modulo the
//          extent, and the extra operand it adds has the SOURCE's shape
//          (RowDispatchSelect.cpp:600-614): it cannot read positions [C, 2C) of an
//          output wider than its source. describeLastAxisHalves
//          (RowDispatchSelect.cpp:882-936) goes the other way: it halves the last
//          extent of ONE tensor, is FUSED_LLM only and has graph arity exactly 2
//          (swiglu / geglu / reglu in KernelSpecOpTable.cpp). It is an op-shaped
//          program that migrates onto primitives (ADR-0184 decision 3), so it is not
//          extended.
//     Route (ADR-0184 decision 3). With those two pieces the body is j =
//     OUTPUT_COORD(-1), C = OUTPUT_EXTENT(-1) / 2, upper = j >= C, and out =
//     select(upper, relu(-v), relu(v)) where v is x read at the output's own
//     coordinates with the last axis replaced by select(upper, j - C, j); relu is
//     scalar::RELU with threshold 0 (NaN and -0 as native has them), and a BOOL or
//     unsigned x makes the second half zero. The read is a leaf beside INPUT_SHIFTED
//     that takes a computed last-axis coordinate child and that the dispatcher
//     resolves per dispatch the way it resolves INPUT_SHIFTED
//     (RowDispatchSelect.cpp:295-333), so no lane maps it. The category is a decision
//     for the owner of the op -- a trait the op can state truthfully, or a
//     per-element category whose output shape may differ from its input's -- and
//     never a borrowed one. No mirror of lastAxisHalves: no new last-axis program
//     declared in KernelSpec.h, validated in KernelSpec.cpp and described / emitted
//     beside describeLastAxisHalves.
//     dtypes: input 0 ANY, same-mode output (DECLARE_TYPES(crelu)). The row's
//     effective mask follows the descriptor (kernelCoverageNativeDtypeMask); the body
//     rejects only a string.
//     Samples: x [3, 5] -> [3, 10]; a rank-3 case [2, 3, 4] -> [2, 3, 8].
//
//   crelu_bp (generic/nn/activations/crelu.cpp, CUSTOM_OP_IMPL(crelu_bp))
//     Native. x and gradO [..., 2C] -> gradX of x's shape (CUSTOM_OP_IMPL(crelu_bp,
//     2, 1, false, 0, 0); DECLARE_SHAPE_FN(crelu_bp) types it as x for a floating x
//     and as gradO otherwise). It rebuilds actv = crelu(x), with x first converted to
//     gradO's type, applies helpers::reluDerivative(actv, gradO) IN PLACE on actv --
//     actv > 0 ? gradO : 0 (helpers/cpu/legacy_helper.cpp, helpers/cuda/legacy/
//     relu.cu) -- splits the result along the last axis with concat_bp and returns
//     first half - second half:
//     gradX[..., j] = (x[..., j] > 0 ? gradO[..., j] : 0)
//                   - (x[..., j] < 0 ? gradO[..., j + C] : 0).
//     Traits FULLY_WRITING | ACTIVATION | BACKWARD (DECLARE_TYPES(crelu_bp)), no
//     UNARY_ELEMENTWISE (two required inputs, and the gradient reads two halves of a
//     doubled extent); types input 0 ANY, input 1 ALL_FLOATS, output 0 ALL_FLOATS.
//     What landed. OUTPUT_EXTENT (see crelu) is, for this op, the output's own last
//     extent C -- gradX has x's shape -- so the second-half read is j + OUTPUT_EXTENT(-1).
//     Why there is still no row. The same two pieces as crelu, here over two tensors.
//       1. Category. DECLARE_TYPES(crelu_bp) states FULLY_WRITING | ACTIVATION |
//          BACKWARD and says why it is not UNARY_ELEMENTWISE (crelu.cpp:159-160): two
//          required inputs, and each gradient element subtracts the gradient's two
//          halves, which sit half a doubled extent apart. Nor is it a gradient MAP,
//          which is a REDUCTION row with an index-space input (isGradientMap,
//          KernelSpec.cpp:551-553) and needs the descriptor to state
//          OP_TRAIT_REDUCTION; gradX reduces nothing, so that statement would be false.
//       2. Read. gradX reads gradO at j and at j + C and x at j. x aligns with the
//          output (the same shape). gradO does not: INPUT_SHIFTED(1, 0) is the first
//          half, but INPUT_SHIFTED(1, C) needs a constant C that only the dispatched
//          shape knows (the offset is a node payload, KernelExpr.h:297-325);
//          describeLastAxisHalves reads exactly one tensor input
//          (RowDispatchSelect.cpp:884), and an INPUT_GATHER over gradO is pinned to
//          its rank (KernelExpr.h:416-418).
//     Route (ADR-0184 decision 3). The same two pieces: gradX[..., j] =
//     select(x[..., j] > 0, gradO[..., j], 0) - select(x[..., j] < 0,
//     gradO[..., j + C], 0), with j = OUTPUT_COORD(-1), C = OUTPUT_EXTENT(-1), and the
//     two gradO reads the computed last-axis read at j and at j + C. No
//     lastAxisHalves generalized by a second operand read, and no new validate /
//     describe / emit chain.
//     dtypes: input 0 ANY, input 1 and output 0 ALL_FLOATS (DECLARE_TYPES(crelu_bp)).
//     Samples: x [3, 5], gradO [3, 10] -> [3, 5]; a rank-3 case [2, 3, 4] and
//     [2, 3, 8].
//
// Native descriptor, checked against the current bodies: DECLARE_TYPES(crelu) and
// DECLARE_TYPES(crelu_bp) state input 0 as ANY, and both bodies reject only a string
// input, so the descriptor no longer over-admits a type native refuses. A row's
// effective dtype mask follows the descriptor (kernelCoverageNativeDtypeMask).

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/OperandExtent.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <graph/kernelspec/impl/KernelSpecBuiltinRegistration.h>
#include <ops/declarable/OpDescriptor.h>
#include <system/op_boilerplate.h>

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// Bit `bit` (< 32) of v as a count indicator: (v >> bit) & 1 tested in the row's INTEGRAL compute, contributing the
// INT64 position carrier's 1 / 0 (KernelSpecOpTable.cpp's countIndicator), so the count sums exactly in INT64.
Expr hammingBitIndicator(ExprGraph& g, const Expr& v, int bit, const Expr& one, const Expr& zero) {
  const Expr lowBit = bitAnd(shiftRight(v, g.c(static_cast<double>(bit))), g.c(1.0));
  return select(ne(lowBit, g.c(0.0)), one, zero);
}

// popcount of d widened to 64 bits the way native widens it (static_cast<unsigned long long>: a signed element
// sign-extends, an unsigned one zero-extends). The low 32 bits of d, then of h = (d >> 16) >> 16: under a 32-bit
// compute type h is the sign fill (all ones or 0), exactly bits 32..63 of the widened value; under a 64-bit one it is
// d's high word. Every shift stays below 32, inside every compute type's width.
Expr hammingPopcount64(ExprGraph& g, const Expr& d) {
  const Expr one = g.c(1.0);
  const Expr zero = g.c(0.0);
  g.markPositionCarrierConst(one);
  g.markPositionCarrierConst(zero);
  const Expr high = shiftRight(shiftRight(d, g.c(16.0)), g.c(16.0));
  Expr count = hammingBitIndicator(g, d, 0, one, zero);
  for (int bit = 1; bit < 32; ++bit) count = count + hammingBitIndicator(g, d, bit, one, zero);
  for (int bit = 0; bit < 32; ++bit) count = count + hammingBitIndicator(g, high, bit, one, zero);
  return count;
}

// The one-dimension-at-a-time relation both crelu rows state: an operand read through INPUT_LAST_AXIS_AT must have the
// output's rank and the output's extent on every axis before the last (the resolver's own contract, KernelExpr.h), and
// the extent of its last axis is what the row names. "" when it does; the reason otherwise, so the call is declined and
// native runs it (and raises its own error where it rejects the call).
std::string creluLeadingExtents(const char* op, const char* operand, const std::vector<LongType>& shape,
                                const std::vector<LongType>& output) {
  if (shape.size() != output.size())
    return std::string(op) + ": " + operand + " has rank " + std::to_string(shape.size()) + ", the output's is " +
           std::to_string(output.size());
  for (size_t axis = 0; axis + 1 < output.size(); ++axis)
    if (shape[axis] != output[axis])
      return std::string(op) + ": " + operand + " dimension " + std::to_string(axis) + " is " +
             std::to_string(shape[axis]) + ", the output's is " + std::to_string(output[axis]);
  return "";
}

// crelu (crelu.cpp): x of rank >= 1 becomes relu(x) and relu(-x) side by side along the last axis, so the output's last
// extent is exactly twice x's (DECLARE_SHAPE_FN(crelu)) and every other extent is x's. The body reads x at j mod C, which
// stays inside x only when C >= 1; an x with no last-axis element has an empty output and is left to native.
std::string creluExtent(const OperandExtentCall& call) {
  if (call.inputShapes.empty()) return "crelu: the input is not wired";
  const std::vector<LongType>& x = call.inputShapes[0];
  const std::vector<LongType>& output = call.outputShape;
  if (output.empty()) return "crelu: the output must have rank >= 1";
  const std::string leading = creluLeadingExtents("crelu", "the input", x, output);
  if (!leading.empty()) return leading;
  if (x.back() < 1) return "crelu: the input's last axis holds no element to rectify";
  if (output.back() != 2 * x.back())
    return "crelu: the output's last extent " + std::to_string(output.back()) + " is not twice the input's " +
           std::to_string(x.back());
  return "";
}

// crelu_bp (crelu.cpp): x of rank >= 1 and the gradient of the doubled output; the gradient of x has x's shape, so the
// row's output is x-shaped, and gradO's last extent is twice x's (concat_bp splits it into two halves of x's width).
std::string creluBpExtent(const OperandExtentCall& call) {
  if (call.inputShapes.size() < 2) return "crelu_bp: the input (input 0) and the gradient (input 1) are not both wired";
  const std::vector<LongType>& x = call.inputShapes[0];
  const std::vector<LongType>& gradient = call.inputShapes[1];
  const std::vector<LongType>& output = call.outputShape;
  if (output.empty()) return "crelu_bp: the output must have rank >= 1";
  if (x != output) return "crelu_bp: the input's shape differs from the gradient of the input's";
  const std::string leading = creluLeadingExtents("crelu_bp", "the gradient", gradient, output);
  if (!leading.empty()) return leading;
  if (x.back() < 1) return "crelu_bp: the input's last axis holds no element to differentiate";
  if (gradient.back() != 2 * x.back())
    return "crelu_bp: the gradient's last extent " + std::to_string(gradient.back()) + " is not twice the input's " +
           std::to_string(x.back());
  return "";
}

// A value of the INT64 scope every coordinate of INPUT_LAST_AXIS_AT is held in (KernelExpr.h): a coordinate is never
// rounded through the row's float compute.
Expr creluIndex(ExprGraph& g, Expr node) {
  g.setNodePolicy(node, DataType::INT64, false);
  return node;
}

// compare_and_bitpack (parity_ops/compare_and_bitpack.cpp): x of rank >= 1 packs every eight consecutive elements of
// its last axis into one UINT8, so the output's last extent is x's / 8 (DECLARE_SHAPE_FN(compare_and_bitpack)) and
// every other extent is x's; the threshold is element 0 of input 1 (thresholdScalar.e<X>(0)). The body reads x at
// 8 * j + b for b < 8, inside x exactly when x's last extent is eight times the output's.
std::string compareAndBitpackExtent(const OperandExtentCall& call) {
  if (call.inputShapes.size() < 2) return "compare_and_bitpack: the input and the threshold are not both wired";
  const std::vector<LongType>& x = call.inputShapes[0];
  const std::vector<LongType>& threshold = call.inputShapes[1];
  const std::vector<LongType>& output = call.outputShape;
  if (output.empty()) return "compare_and_bitpack: the output must have rank >= 1";
  const std::string leading = creluLeadingExtents("compare_and_bitpack", "the input", x, output);
  if (!leading.empty()) return leading;
  if (output.back() < 1) return "compare_and_bitpack: the output's last axis holds no packed byte";
  if (x.back() != 8 * output.back())
    return "compare_and_bitpack: the input's last extent " + std::to_string(x.back()) + " is not eight times the output's " +
           std::to_string(output.back());
  LongType thresholdLength = 1;
  for (LongType extent : threshold) thresholdLength *= extent;
  if (thresholdLength < 1) return "compare_and_bitpack: the threshold holds no element";
  return "";
}

}  // namespace

bool registerM2Rows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;
#if NOT_EXCLUDED(OP_crelu)
  {
    // Every storage type native admits (DECLARE_TYPES(crelu): input ANY but a string). Native (crelu.cpp:32-64):
    // BOOL and the unsigned types are never negative, so their first half is x and their second half zero; every other
    // type stores -x in T (transform::Neg, so a signed minimum wraps to itself) and rectifies both halves
    // (scalar::RELU, threshold 0: NaN and -0 pass through). The body's second half is
    // select(x > 0, 0, relu(storageRound(-x))), native's in each class:
    //  - float: -x is exact in T (a sign flip; HALF / BFLOAT16 compute in FLOAT32, which holds it), so the
    //    STORAGE_ROUND is the identity, and for x > 0 relu(-x) is the +0 threshold the select returns: bit for bit
    //    relu(-x), NaN and both zeros included;
    //  - signed integers: x > 0 gives 0 = relu(-x). Otherwise storageRound(-x) is -x in T, which wraps the minimum to
    //    itself as native's Neg does: INT8 -128 and INT16 -32768 negate at the promoted INT32 to 128 and 32768 and
    //    narrow back to -128 and -32768 (KernelExpr.h: STORAGE_ROUND narrows to storage under INTEGRAL), INT32 and
    //    INT64 negate at their own width; relu then gives native's 0;
    //  - unsigned and BOOL: x > 0 gives native's 0, and the only other value, 0, gives relu(0) = 0 (BOOL's NEG is the
    //    identity, KernelExprMath.h), so the second half is zero everywhere. relu(x) = x for the first half.
    // The guard is what makes the never-negative types exact: relu(storageRound(-x)) alone would keep UINT8 200 as
    // 56, UINT32 x as 2^32 - x and BOOL true as true.
    KernelTypeSignature floating;
    floating.inputs.assign(1, KDT_FLOAT_TYPES);
    floating.output = KDT_FLOAT_TYPES;
    floating.bodyDescribes = true;
    KernelTypeSignature integral;
    integral.inputs.assign(1, KDT_INTEGER_TYPES | KDT_BOOL);
    integral.output = KDT_INTEGER_TYPES | KDT_BOOL;
    integral.compute = KernelComputeType::INTEGRAL;
    integral.bodyDescribes = true;
    require(KernelSpecBuilder("crelu")
                .category(KernelCategory::SHAPE_MAPPED_ELEMENTWISE)
                // DECLARE_TYPES(crelu)'s own addTraits(): no UNARY_ELEMENTWISE (the output doubles the last extent).
                .traits(ops::OP_TRAIT_FULLY_WRITING | ops::OP_TRAIT_ACTIVATION)
                .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL)
                .inputs(1)
                // x is read only through INPUT_LAST_AXIS_AT, at the output's own coordinates but for the last axis.
                .alignments({KernelOperandAlignment::GATHERED})
                .operandExtent(&creluExtent)
                .signature(floating)
                .signature(integral)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{3, 5}})
                // relu(-x) negates in T (transform::Neg): -min(T) wraps to min(T), then rectifies to 0.
                .integerOverflow(IntegerOverflow::WRAP)
                .notes("crelu: relu(x) and relu(-x) concatenated along the last axis, whose extent doubles")
                .body([](ExprGraph& g) {
                  // j: the output's own last-axis coordinate; C: x's last extent, half the output's.
                  const Expr j = creluIndex(g, g.outputCoord(-1));
                  const Expr extent = creluIndex(g, g.outputExtent(-1));
                  const Expr half = creluIndex(g, g.binary(ExprOp::DIV, extent, creluIndex(g, g.c(2.0))));
                  const Expr upper = creluIndex(g, g.binary(ExprOp::CMP_GE, j, half));
                  // x is read at j in the first half and at j - C in the second.
                  const Expr source = creluIndex(g, g.binary(ExprOp::SUB, j, half));
                  const Expr at = creluIndex(g, select(upper, source, j));
                  const Expr v = g.inputLastAxisAt(0, at);
                  // relu is scalar::RELU with threshold 0 (NaN and -0 pass through); the second half rectifies -x
                  // stored in T, and is 0 wherever x > 0 (the proof above).
                  const Expr zero = g.c(0.0);
                  const Expr negated = reluEquation(storageRound(-v), zero);
                  return select(upper, select(v > zero, zero, negated), reluEquation(v, zero));
                })
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_compare_and_bitpack)
  {
    // Native (parity_ops/compare_and_bitpack.cpp; helpers/cpu/compare_and_bitpack.cpp pack<X>, one contract on every
    // backend): X threshold = thresholdScalar.e<X>(0); out[..., j] = OR over b < 8 of (x[..., 8 * j + b] > threshold)
    // << (7 - b), stored as UINT8 -- the first element of each group is the most significant bit. The bits are
    // disjoint, so the OR is the sum of the selected weights 128 >> b, held in the INT64 index scope (an exact value in
    // 0..255 the UINT8 store keeps). The comparison runs in X (NATIVE_FLOAT over float storage, INTEGRAL over integer
    // storage: an unsigned X compares unsigned), so a NaN element sets no bit, as native's `>` does.
    // Typing: x and the threshold share one storage type (sameInputTypes), the case where e<X>(0) is the threshold's own
    // value; a threshold of another type converts to X first, which no body over a fixed storage states, so those cells
    // are not claimed and native runs them. BOOL storage packs x itself and ignores the threshold (pack<bool>), a
    // different equation, so BOOL is not claimed either. Admission stays native's DECLARE_TYPES (ANY in, UINT8 out).
    KernelTypeSignature floating;
    floating.inputs.assign(2, KDT_FLOAT_TYPES);
    floating.sameInputTypes = true;
    floating.output = KDT_U8;
    floating.outputRule = KernelOutputRule::ANY_IN_MASK;
    floating.compute = KernelComputeType::NATIVE_FLOAT;
    floating.independentOutputType = true;
    floating.bodyDescribes = true;
    KernelTypeSignature integral = floating;
    integral.inputs.assign(2, KDT_INTEGER_TYPES);
    integral.compute = KernelComputeType::INTEGRAL;
    require(KernelSpecBuilder("compare_and_bitpack")
                .category(KernelCategory::SHAPE_MAPPED_ELEMENTWISE)
                // DECLARE_TYPES(compare_and_bitpack)'s own addTraits(): no BINARY_ELEMENTWISE (the last extent shrinks 8:1).
                .traits(ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
                .inputs(2)
                // x is read only through INPUT_LAST_AXIS_AT, at the output's own coordinates but for the last axis; the
                // threshold only through one INPUT_GATHER of its logical element 0, whatever its rank.
                .alignments({KernelOperandAlignment::GATHERED, KernelOperandAlignment::GATHERED_FLAT})
                .operandExtent(&compareAndBitpackExtent)
                .signature(floating)
                .signature(integral)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{3, 16}, {1}})
                .notes("compare_and_bitpack: eight consecutive last-axis elements compared against element 0 of the "
                       "threshold, packed most significant bit first into one UINT8")
                .body([](ExprGraph& g) {
                  // j: the output's own last-axis coordinate; group j starts at x's last-axis coordinate 8 * j.
                  const Expr j = creluIndex(g, g.outputCoord(-1));
                  const Expr base = creluIndex(g, g.binary(ExprOp::MUL, j, creluIndex(g, g.c(8.0))));
                  const Expr threshold = g.inputGather(1, {creluIndex(g, g.c(0.0))});
                  // Accumulated in the lane's ambient compute type (every float and promoted integral compute type
                  // represents 0..255 exactly) so the root stays in the compute type NARROW narrows from.
                  Expr packed = g.c(0.0);
                  for (int bit = 0; bit < 8; ++bit) {
                    const Expr at =
                        creluIndex(g, g.binary(ExprOp::ADD, base, creluIndex(g, g.c(static_cast<double>(bit)))));
                    const Expr v = g.inputLastAxisAt(0, at);
                    const Expr weight = g.c(static_cast<double>(128 >> bit));
                    const Expr selected = select(v > threshold, weight, g.c(0.0));
                    packed = g.binary(ExprOp::ADD, packed, selected);
                  }
                  return packed;
                })
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_crelu_bp)
  {
    // Floating input and gradient of ONE type: native converts an input of another type to the gradient's before it
    // rebuilds the activation, a conversion whose comparison against zero this row does not restate, so a mixed pair
    // is declined (sameInputTypes) and native runs it.
    KernelTypeSignature floating;
    floating.inputs.assign(2, KDT_FLOAT_TYPES);
    floating.output = KDT_FLOAT_TYPES;
    floating.bodyDescribes = true;
    // An integer or bool x beside a floating gradient of type G (crelu.cpp:111-118): native converts x to G before it
    // rebuilds the activation, so the call is the all-G call on x's converted values, and its gradient has G's type
    // (DECLARE_SHAPE_FN(crelu_bp)). OUTPUT converts x to G the same way, and an integer or bool value keeps its sign
    // and its zero in every float type, so each comparison against zero is the native one. The output mask is G
    // alone: an output of another float type receives native's difference through a temporary (crelu.cpp:144-153),
    // which native runs.
    auto integralInput = [](uint32_t gradientType) {
      KernelTypeSignature signature;
      signature.inputs = {KDT_INTEGER_TYPES | KDT_BOOL, gradientType};
      signature.sameInputTypes = false;
      signature.output = gradientType;
      signature.outputRule = KernelOutputRule::ANY_IN_MASK;
      signature.compute = KernelComputeType::OUTPUT;
      signature.bodyDescribes = true;
      return signature;
    };
    require(KernelSpecBuilder("crelu_bp")
                .category(KernelCategory::SHAPE_MAPPED_ELEMENTWISE)
                // DECLARE_TYPES(crelu_bp)'s own addTraits().
                .traits(ops::OP_TRAIT_FULLY_WRITING | ops::OP_TRAIT_ACTIVATION | ops::OP_TRAIT_BACKWARD)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(2)
                // x has the output's shape and is read at the element's own position; the gradient is read only
                // through INPUT_LAST_AXIS_AT, at j and at j + C.
                .alignments({KernelOperandAlignment::SAME_SHAPE, KernelOperandAlignment::GATHERED})
                .operandExtent(&creluBpExtent)
                .signature(floating)
                .signature(integralInput(KDT_F16))
                .signature(integralInput(KDT_BF16))
                .signature(integralInput(KDT_F32))
                .signature(integralInput(KDT_F64))
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{3, 5}, {3, 10}})
                .notes("crelu_bp: (x > 0 ? gradO[j] : 0) - (x < 0 ? gradO[j + C] : 0), the gradient of the doubled "
                       "output split into two halves of x's width")
                .body([](ExprGraph& g) {
                  const Expr x = g.input(0);
                  const Expr j = creluIndex(g, g.outputCoord(-1));
                  // The output is x-shaped, so its own last extent is C, the width of each half of the gradient.
                  const Expr width = creluIndex(g, g.outputExtent(-1));
                  const Expr shifted = creluIndex(g, g.binary(ExprOp::ADD, j, width));
                  const Expr first = g.inputLastAxisAt(1, j);
                  const Expr second = g.inputLastAxisAt(1, shifted);
                  const Expr zero = g.c(0.0);
                  // reluDerivative(actv, gradO) is actv > 0 ? gradO : 0 over actv = crelu(x): relu(x) > 0 exactly where
                  // x > 0 and relu(-x) > 0 exactly where x < 0 (a NaN is neither). pos - neg is rounded to T once.
                  const Expr pos = select(x > 0.0, first, zero);
                  const Expr neg = select(x < 0.0, second, zero);
                  return storageRound(pos - neg);
                })
                .registerSpec(&rowErr));
  }
#endif

  // ── Body-less identity rows (ADR-0169 decision 2, the shape KernelSpecOpTable.cpp's categoryRow() builds) ──
  // Each states the op's name, the category its own DECLARE_TYPES names (CATEGORY_TRAIT_MISSING), a trait subset
  // of that descriptor (TRAIT_DRIFT), its arity, its dtypes and the call arguments a sample needs so native's
  // shape function accepts it. No body: no lane lowers the row, and none approximates the native arithmetic.
#if NOT_EXCLUDED(OP_bits_hamming_distance)
  // bitwise/bits_hamming_distance.cpp: CUSTOM_OP_IMPL(bits_hamming_distance, 2, 1, true, 0, 0). The popcount of
  // x ^ y summed over every element into a scalar INT64 (helpers::hamming); both operands ALL_INTS of one length
  // and one type, never converted (OP_TRAIT_BITWISE_EXACT); DECLARE_TYPES states REDUCTION | FULLY_WRITING.
  // Unlike the identity rows around it, this row carries native's exact program: a two-stream count over every
  // element (no axes operand; input 1 is y), each element's popcount of the 64-bit widened x ^ y (hammingPopcount64)
  // folded in the INT64 position region, native's sd::LongType. A y of another shape (native needs equal length
  // only) declines in the reduce contract and native runs it.
  {
    KernelTypeSignature hamming;
    hamming.inputs.assign(2, KDT_INTEGER_TYPES);
    hamming.sameInputTypes = true;
    hamming.output = KDT_I64;
    hamming.outputRule = KernelOutputRule::ANY_IN_MASK;
    hamming.independentOutputType = true;
    hamming.compute = KernelComputeType::INTEGRAL;
    hamming.bodyDescribes = true;
    require(KernelSpecBuilder("bits_hamming_distance")
                .category(KernelCategory::REDUCTION)
                .traits(ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_INTEGER_TYPES)
                .inputs(2)
                .signature(hamming)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{4, 6}, {4, 6}})
                .reduceArgs({ReduceAxesArg::ALL_AXES, ReduceKeepDimsArg::BARG})
                .reduction3([](ExprGraph& g) { return g.c(0.0); },
                            [](ExprGraph& g) {
                              return g.input(0) + hammingPopcount64(g, bitXor(g.input(1), g.input(2)));
                            },
                            [](ExprGraph& g) { return g.input(0); })
                .reduceBlock(reduceKernelBlock())
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_hashcode)
  // transforms/hashcode.cpp: CUSTOM_OP_IMPL(hashcode, 1, 1, false, 0, 0). A sequential 31-multiplier hash folded over
  // the whole input into a scalar INT64 (helpers::hashCode); DECLARE_TYPES: ANY in, INT64 out, REDUCTION |
  // FULLY_WRITING | DATA_DEPENDENT.
  require(KernelSpecBuilder("hashcode")
              .category(KernelCategory::REDUCTION)
              .traits(ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(1)
              .sampleInputShapes(std::vector<std::vector<int64_t>>{{4, 6}})
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_choose)
  // boolean/choose.cpp: CUSTOM_OP_IMPL(choose, -1, 2, false, -2, -1). A compaction: the elements of input 0 that
  // satisfy MatchCondition mode iArg 0 against tArg 0 (one input) or against input 1 (two inputs), plus their INT64
  // count; the shape function runs the selection to size output 0. DECLARE_TYPES: ALL_FLOATS in and out 0, ALL_INTS
  // out 1, DATA_MOVEMENT | FULLY_WRITING | DATA_DEPENDENT | DYNAMIC_OUTPUT_SIZE. The sample is the one-input scalar
  // form, which needs iArg 0 and tArg 0 (mode 0 is MatchCondition's epsilon-equality test).
  require(KernelSpecBuilder("choose")
              .category(KernelCategory::DATA_MOVEMENT)
              .traits(ops::OP_TRAIT_DATA_MOVEMENT | ops::OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(1)
              .iArgDefault("mode", 0, 0)
              .sampleTArgs({0.0})
              .sampleInputShapes(std::vector<std::vector<int64_t>>{{4, 6}})
              .registerSpec(&rowErr));
#endif
  // is_non_decreasing / is_strictly_increasing / is_numeric_tensor (boolean/*.cpp, BOOLEAN_OP_IMPL(.., 1, true)):
  // one input of ANY type answered by one scalar BOOL (BooleanOp writes 1 for EQ_TRUE, else 0). The first two fold
  // every adjacent pair in order (helpers::compare_elem; an empty input is true); is_numeric_tensor answers from the
  // input's dtype alone (isR() || isZ()), a value no body can state. DECLARE_TYPES: REDUCTION | FULLY_WRITING |
  // COMPARISON [| DATA_DEPENDENT].
#if NOT_EXCLUDED(OP_is_non_decreasing)
  {
    extern const RowGraph kIsNonDecreasingGraph;
    extern const RowGraph kIsNonDecreasingSingletonGraph;
    require(KernelSpecBuilder("is_non_decreasing")
                .category(KernelCategory::REDUCTION)
                .traits(ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_COMMON_TYPES)
                .inputs(1)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{4, 6}})
                .composite(&kIsNonDecreasingGraph)
                .compositeAlternatives({&kIsNonDecreasingSingletonGraph})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_is_strictly_increasing)
  {
    extern const RowGraph kIsStrictlyIncreasingGraph;
    extern const RowGraph kIsStrictlyIncreasingSingletonGraph;
    require(KernelSpecBuilder("is_strictly_increasing")
                .category(KernelCategory::REDUCTION)
                .traits(ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_COMMON_TYPES)
                .inputs(1)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{4, 6}})
                .composite(&kIsStrictlyIncreasingGraph)
                .compositeAlternatives({&kIsStrictlyIncreasingSingletonGraph})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_is_numeric_tensor)
  {
    extern const RowGraph kIsNumericTensorGraph;
    require(KernelSpecBuilder("is_numeric_tensor")
                .category(KernelCategory::REDUCTION)
                .traits(ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_COMMON_TYPES)
                .inputs(1)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{4, 6}})
                .composite(&kIsNumericTensorGraph)
                .registerSpec(&rowErr));
  }
#endif
  return ok;
}

}  // namespace kernelspec
}  // namespace sd
