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

#ifndef LIBND4J_KERNELSPEC_KERNELEXPR_H
#define LIBND4J_KERNELSPEC_KERNELEXPR_H

#include <array/DataType.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// Kernel expression DSL (ADR-0116). A tiny, dependency-free scalar expression
// AST used to author an op's elementwise math (or a reduction's
// init/combine/finalize triple) exactly once. Backend emitters interpret the
// AST into their own IR (Triton TTIR, CPU MLIR, Vulkan linalg bodies, MLX).
//
// StableHLO consumes this AST in production; the shared MLIR interpreter is
// available to other emitters. CUDA Triton currently uses its category emitters.
//
// Semantics contract for interpreters:
// - All INPUT values are assumed pre-promoted to one common float compute type
//   by the caller (mirrors the existing category emitters' promoteToFloat /
//   commonFloatType behavior).
// - STORAGE_ROUND narrows to the declared op storage dtype and re-promotes;
//   emitters must receive that dtype separately from the compute values.
// - Comparison / logical nodes produce boolean values; they may only feed
//   AND / OR / NOT / SELECT-condition positions.
// - SCALAR_PARAM(i) is the op's i-th declared scalar (tArgs-backed); v1
//   interpreters bake the resolved value as a constant, matching today's
//   Triton and Vulkan behavior. Baking is the v1 state, not the contract: a
//   value of the call belongs in the kernel interface, outside artifact and
//   cache identity (ruling 9d592b03), and SCALAR_INTEGRAL below is bound only
//   as a runtime kernel argument.
// - Under INTEGRAL compute, `compute` is native C++'s own integral promotion
//   of the shared integer storage type (KernelExprEmitter.cpp's
//   integralPromotedCompute): INT32/UINT32/INT64/UINT64 are their own
//   storage type unchanged (C++ does not promote them), but INT8/UINT8/
//   INT16/UINT16/BOOL -- every storage type a raw C++ operator promotes to
//   signed `int` -- compute at INT32. A node's own meaning then follows
//   native's own narrowing contract exactly (RowDispatchSelect.cpp's
//   describeMap rewrites the body for it, composeIntegralPromotionGraph):
//     - A raw-operator node (ADD / SUB / MUL / NEG / CMP_* / SELECT / AND /
//       OR / NOT / BIT_AND / BIT_OR / BIT_XOR / BIT_NOT / SHL / SHR) computes
//       unnarrowed at `compute`, exactly as the matching C++ operator would:
//       native itself leaves it un-narrowed until the op's own return, which
//       the row's output NARROW (MapTemplates.h) already performs once, at
//       the root, for every row regardless of this contract.
//     - A function-boundary node (ABS, MIN, MAX, DIV, FMOD, REMAINDER,
//       STORAGE_ROUND) mirrors a native call whose own parameters are
//       `storage`-typed (sd_abs<T,T> / sd_min<T,T,T> / sd_max<T,T,T> /
//       sd_quotient<T> / the integral FMOD / REMAINDER compositions): its
//       operands narrow to `storage` first (the implicit argument
//       conversion at that call boundary), and its own result narrows again
//       (the call's return) before any further raw operator reads it. DIV is
//       C's truncating quotient with x / 0 = 0 and MIN / -1 = MIN (points
//       where C's / is undefined) at `storage`'s own width -- the MIN / -1
//       wraparound is only representable once the quotient narrows back down
//       to `storage` (e.g. INT32's 128 wraps to INT8's -128 exactly the way
//       the two's-complement call return would). FMOD is x - (x / y) * y
//       over that DIV (x mod 0 = x, MIN mod -1 = 0; the walk expands it, see
//       exprIntegralComposition).
//     - A width-defined node (ROTL, ROTR, MUL_HI) is never left to run at
//       `compute`'s promoted width -- its meaning depends on the exact bit
//       width, not a numerically narrow-equivalent result -- so it is fully
//       expanded at `storage`'s own bit width before any lane sees it,
//       operands narrowed through the unsigned-only mask these primitives
//       are specified over regardless of `storage`'s own signedness.
//     - FLOOR / CEIL / ROUND / RINT / TRUNC are the identity (unaffected by
//       promotion: rounding an already-integral value is the identity at any
//       width).
//   Constants are integers the type holds. Ops outside
//   exprOpHasIntegralMeaning() are rejected there; exprOpIsIntegralOnly()
//   ops are rejected everywhere else.

namespace sd {
namespace kernelspec {

enum class ExprOp : uint8_t {
  // leaves
  INPUT = 0,
  SCALAR_PARAM,
  CONST_F,
  // unary
  NEG,
  ABS,
  EXP,
  LOG,
  SQRT,
  TANH,
  SIN,
  COS,
  ERF,
  FLOOR,
  CEIL,
  ROUND,
  NOT,
  // binary
  ADD,
  SUB,
  MUL,
  DIV,
  POW,
  MIN,
  MAX,
  CMP_LT,
  CMP_LE,
  CMP_GT,
  CMP_GE,
  CMP_EQ,
  CMP_NE,
  AND,
  OR,
  // ternary
  SELECT,
  // Round to the op's declared storage dtype, then return to compute dtype.
  // This is a semantic conversion barrier, not round-to-integer arithmetic.
  STORAGE_ROUND,
  // unary, appended after STORAGE_ROUND so existing ordinals stay stable.
  // True e^x - 1 / log(1 + x) (no cancellation near 0); interpreters must
  // lower them to an accurate primitive, never exp(x) - 1 / log(1 + x).
  EXPM1,
  LOG1P,
  // ADR-0135 I2 primitives. Append only: the published 0..34 ordinals are stable.
  ERFC,
  ATAN2,
  FMOD,  // Dividend-sign floating remainder, not floor modulus.
  RINT,  // Round to nearest, ties to even; distinct from ROUND.
  ASIN,
  ACOS,
  ATAN,
  SINH,
  COSH,
  ASINH,
  ACOSH,
  ATANH,
  TRUNC,  // Truncate toward zero; distinct from STORAGE_ROUND.
  // ADR-0141 M1 primitives, appended after TRUNC.
  TAN,
  // Integral-only primitives (KernelComputeType::INTEGRAL). Two's-complement
  // bitwise ops on the shared integer storage type.
  BIT_AND,
  BIT_OR,
  BIT_XOR,
  BIT_NOT,
  // a << n: the low bits(T) bits of a * 2^n, 0 once n >= bits(T).
  SHL,
  // a >> n: arithmetic for signed T, logical for unsigned T. Once
  // n >= bits(T) the result is the sign fill (signed) or 0 (unsigned).
  // A negative n is undefined, as in the native ops.
  SHR,
  // High half of the full 2*bits(T)-bit product of a * b, computed as if
  // both operands were zero-extended (unsigned widening multiply) to
  // 2*bits(T) bits first. Two's-complement, unsigned semantics regardless
  // of T's own signedness -- callers needing a signed widening multiply
  // compose it from this plus sign-correction terms, matching
  // RandomGenerator::philoxBlock's 32x32->64 step (ADR-0141 RNG contract).
  MUL_HI,
  // A leaf: the destination element's own flat linear output index, in
  // whatever form the lane already computes for that element (CPU-MLIR's
  // loop induction variable, Vulkan's grid-stride index, NVRTC/PTX's simt
  // position, Triton's program_id*BLOCK+arange, ...). ExprNode.index selects
  // which 32-bit half: 0 = low bits, 1 = high bits. Always zero arity,
  // always INTEGRAL-only (like MUL_HI) -- it has no meaning as a float.
  // Like INPUT / SCALAR_PARAM this is lane-bound: every lane states its own
  // binding (.map()); a lane with no per-element index primitive that hosts
  // native regions supplies it, so the slot runs as one native region. It
  // never falls back to a backend recipe for just this leaf. Added for the Philox4x32-10 RNG row (ADR-0126, ADR-0141 RNG
  // contract): the mixing network's counter words are built from this leaf
  // plus the row's own seed/offset SCALAR_PARAMs, so seed/offset stay
  // runtime inputs and never get baked into the graph or the plan-cache key.
  POSITION_WORD,
  // IEEE-754 remainder(x, y): the nearest multiple-of-y-subtracted-from-x
  // result, ties resolved to the EVEN quotient. Distinct from FMOD (which
  // truncates toward zero): the two differ by exactly one y step whenever
  // the truncated and round-to-nearest quotients disagree. Has both a float
  // meaning (native call or composition over FMOD) and an integral meaning
  // (DIV-based, ties away from zero) -- see exprOpHasIntegralMeaning.
  REMAINDER,
  // Cyclic bit rotation, bit-exact with platformmath.h's sdRotateBits<T>:
  // integral-only (ROTL/ROTR have no float meaning), the count read mod
  // bits(T) as an unsigned value of T's width (a count of 0 is the
  // identity). Every lane gets these through the unconditional INTEGRAL
  // composition (KernelExprMath.cpp's composeRotl/composeRotr), built from
  // SHL/SHR/BIT_AND/BIT_OR/BIT_NOT/SUB, which every integral lane already
  // maps -- no lane needs its own ROTL/ROTR statement.
  ROTL,
  ROTR,
  // Special-function primitives (specialMathExpr campaign, centralMiscMath).
  // Every admitting lane must reproduce the exact native
  // algorithm (same branches, same constants, same intermediate dtype), but
  // *how* a lane admits one of these five differs by op, decided per-op by
  // whether native's own iteration/recursion bound is a fixed, operand-
  // independent constant or genuinely data-dependent:
  //
  //  - LGAMMA/DIGAMMA/POLYGAMMA: native's recursion/iteration depth is
  //    PROVABLY bounded by a small fixed constant for every valid operand
  //    (<=2 mutual gamma/lgamma recursion, <=5-level digamma recurrence,
  //    <=9+12-term zeta Euler-Maclaurin sum), so each has exactly one
  //    shared ExprGraph composition (KernelExprMath.cpp's composeLgamma/
  //    composeDigamma/composePolygamma -- see their doc comments for the
  //    bound proofs) built once from the primitives above (SELECT,
  //    comparisons, ADD/MUL/DIV, LOG/LOG1P, TAN, FLOOR, POW, RINT, SIN,
  //    COS) and reused by every composing lane via ExprLaneTable::compose,
  //    the same mechanism ASINH/ACOSH/ATANH/REMAINDER/MUL_HI use. This is
  //    not "expand into a fixed-depth tree and hope it's close enough": the
  //    fixed depth IS the native algorithm's own proven worst case, so the
  //    composition is bit-exact-by-construction, not an approximation.
  //  - IGAMMA/IGAMMAC: native's series/continued-fraction loop
  //    (igamma_detail::series/continuedFraction, templatemath.h) is capped
  //    at 2000 iterations and genuinely data-dependent -- inputs near the
  //    x ~ a diagonal can need hundreds of terms, so no small fixed unroll
  //    reproduces native for every input. composeIgamma/composeIgammac
  //    (KernelExprMath.cpp) reproduce the cap and the break exactly with the
  //    shared BOUNDED_LOOP construct below: a masked loop where every element
  //    keeps iterating until its own convergence test fires, after which its
  //    carried values freeze (SELECT, identical bits to native's break), and
  //    the real hardware/IR loop a lane opens exits once every element's
  //    "still open" flag is false or the cap is reached. A lane composes
  //    IGAMMA/IGAMMAC exactly when it maps (or rejects, honestly) BOUNDED_LOOP;
  //    a lane that rejects BOUNDED_LOOP carries IGAMMA/IGAMMAC's decline there
  //    by construction (seal()'s per-op composed-reach probe would otherwise
  //    throw). PTX maps BOUNDED_LOOP too (PtxKernelExprLane.h's ptxBoundedLoop):
  //    its flat, register-allocated text model does have a
  //    label/branch primitive (setp + @p bra / @!p bra), and its virtual
  //    registers are mutable, not real SSA, so a loop-carried value needs no
  //    phi -- unlike TensorOp::LOOP (a different, tensor-level MAP-program
  //    construct this lane's TensorLaneTable still rejects on its own terms).
  //
  // LGAMMA(x): log |Gamma(x)| -- templatemath.h sd_lgamma (reflection below
  // 0, Cody's rational Gamma approximation below 12, Stirling's series
  // above).
  LGAMMA,
  // DIGAMMA(x): psi(x) -- gammaMathFunc.h diGammaScalar (reflection below 0,
  // closed forms at non-negative integers/half-integers up to 20, recurrence
  // below 5, truncated asymptotic expansion above 5).
  DIGAMMA,
  // POLYGAMMA(n, x): psi^(n)(x) = (-1)^(n+1) n! zeta(n+1, x) -- polyGamma.cpp
  // polyGammaScalar, built on zeta.h zetaScalar's Euler-Maclaurin summation.
  // n is the order operand (the first operand, matching the legacy
  // broadcast IGamma-style (a, x) argument order); composePolygamma ports
  // only the n >= 1 integer-order zeta formula -- the order-0 (-> DIGAMMA)
  // and fractional-order (-> NaN) special cases live in the array-level op
  // (polyGamma.cpp's polyGamma_), not in polyGammaScalar itself, and are
  // unchanged by this intrinsic.
  POLYGAMMA,
  // IGAMMA(a, x): regularized lower incomplete gamma P(a, x) -- templatemath.h
  // sd_igamma / igamma_detail::lower (power series where x <= 1 or x <= a,
  // one minus Legendre's continued fraction otherwise).
  IGAMMA,
  // IGAMMAC(a, x): regularized upper incomplete gamma Q(a, x) = 1 - P(a, x)
  // -- templatemath.h sd_igammac / igamma_detail::upper.
  IGAMMAC,
  // BOUNDED_LOOP: the shared fixed-iteration-cap, per-element masked loop
  // construct (composeIgamma/composeIgammac compose into it; any future
  // data-dependent-convergence intrinsic may reuse it). Leaf-like: no
  // ordinary a/b/c children. `index` is this node's ordinal into the owning
  // ExprGraph's loop table (ExprGraph::loopBody/loops_). A lane maps this op
  // with a Statement that opens one real bounded loop in its target IR (e.g.
  // mlir::scf::WhileOp for the MLIR lanes, a text while-loop for NVRTC),
  // evaluating the ExprLoopBody once per real iteration via
  // ExprStatementArgs<Value>::loopStep (PtxExprLane's ptxBoundedLoop opens
  // it as a real label/branch loop over mutable PTX registers, StableHLO as a
  // stablehlo.while). A host lane whose graph has no control-flow primitive
  // supplies it: a slot reaching it runs as one native region, and the
  // compositions reaching it derive SUPPLY. No per-lane math: the loop body's formula is built once, in
  // composeIgamma/composeIgammac; a lane only supplies the loop-opening
  // glue.
  BOUNDED_LOOP,
  // LOOP_RESULT: reads result slot `index` (0-based) of the BOUNDED_LOOP
  // node referenced by child `a` -- one of that loop's final (frozen)
  // carried values. Never reaches a lane's Statement/Admission: emitExpr
  // (KernelExprEmitter.h) resolves it directly from the loop's cached final
  // values, the same way it resolves LOOP_CARRIED, so no lane registers
  // either op and ExprLaneTable::seal() exempts both from its per-op
  // assignment requirement.
  LOOP_RESULT,
  // LOOP_CARRIED: leaf valid only inside a BOUNDED_LOOP body sub-graph.
  // Reads carried slot `index` (0-based): the loop's initial value on
  // iteration 0, the previous iteration's corresponding step output
  // afterward. See LOOP_RESULT.
  LOOP_CARRIED,
  // INPUT_SHIFTED: a leaf, appended after LOOP_CARRIED so every ordinal
  // published above stays stable (KernelExpr.h's "append only" rule). Reads
  // input `index` (same ordinal convention as INPUT) at the output's own
  // coordinate, except the LAST axis index is replaced by
  // (ownLastAxisIndex + offset) mod extent, where `offset` is this node's
  // `f` payload (truncated to int32_t; always a small integer of either sign,
  // never a real floating value -- the field is reused the same way
  // POSITION_WORD reuses `index` for a selector rather than an ordinal) and
  // `extent` is that axis's real runtime size (not baked into the node): for
  // a validly-shaped call this already equals the modulus the op requires
  // (e.g. cross's mod-3 wrap over its length-3 last axis), so deriving it
  // from the real shape is equivalent to a hard-coded constant and more
  // general. v1 restriction: always the LAST axis (no axis parameter) --
  // every op that currently needs an axis-offset read (cross; see
  // KernelSpecOpTable.cpp) already hardcodes the last axis natively, so this
  // is not a narrowing; a future op needing a non-last axis would add that
  // as a new leaf rather than overload this one. Same semantics meaning
  // under float and integral compute (reads the stored value unchanged,
  // like INPUT) -- exprOpHasIntegralMeaning(INPUT_SHIFTED) is true. A row
  // whose body uses this leaf must set KernelSpec::usesOffsetRead so
  // FusionPass/NativePlanCompiler/KernelSpecFusedMembers never treat it as a
  // same-position chain/in-place-alias member (see that field's doc comment).
  // The offset may be negative: the modulus is the mathematical one, so
  // offset -1 at index 0 reads index extent - 1 (pre_emphasis's previous
  // sample) the way a positive offset past the end wraps to the start.
  // RowDispatchTemplates.h's shiftedMapReadGraph and LayoutIndexTemplates.h's
  // shiftedAxisCoordinate sign-normalize the remainder, so no lane ever
  // addresses a negative index.
  INPUT_SHIFTED,
  // BITCAST: unary. Reinterprets child `a`'s bits as the same-width value in
  // the opposite representation (float -> same-width integer bit pattern,
  // or integer -> same-width float), with no numeric conversion -- the exact
  // bit_cast<T> a composer reaches for when it needs the real IEEE-754
  // layout (sign/exponent/mantissa bits) rather than a value. Appended after
  // INPUT_SHIFTED so every ordinal published above stays stable (KernelExpr.h's
  // "append only" rule).
  //
  // Most of the bit-level tricks f32 ports historically used (building 2^k
  // by shifting an integer exponent into place; snapping a value onto a
  // sparse grid so x*x rounds exactly) have exact, no-bitcast equivalents
  // already in KernelExprMath.cpp: pow2FromExponent's pure float floor/mod
  // digit-peeling construction (used by expCore/composeExpCodyWaite and
  // composeFastExpReproducible, provably bit-exact into the subnormal range
  // -- see its own doc comment) and composeErfFdlibm/composeErfcFdlibm's
  // arithmetic floor-to-a-grid snap (erfTail's z/ax*gridScale rounding,
  // replacing the f32 ports' AND-mask trick). Composers should prefer those
  // over BITCAST; this op exists for the genuine remainder -- e.g. an exact
  // IEEE sign-bit test that must also distinguish -0.0 from +0.0, which a
  // floating compare (`x < 0.0`) cannot do.
  //
  // Same semantics meaning under float and integral compute
  // (exprOpHasIntegralMeaning(BITCAST) is true: the op's own job is to cross
  // between them). Every lane implements it: a bit relabel in its own IR, or,
  // on a host lane with no bitcast op, a supply that runs the slot as a native
  // region.
  BITCAST,
  // TRUTH: unary, boolean-producing. Native truthiness of child `a`, read in
  // the value's own type (ConversionCompositions.h's ConversionRule::TO_BOOL):
  // `x != 0` with a float NaN true, +-0 false and every subnormal true (the
  // C++ conversion to bool never flushes), an integer nonzero, a BOOL itself.
  // Appended after BITCAST so every ordinal above stays stable. truthy()
  // (KernelSpecOpTable.cpp) emits it, so a lane receives one node -- with the
  // operand's raw storage type available through rawTruthinessOf(node.a) when
  // the operand is an unwidened predicate -- instead of a CMP_NE against a
  // re-typed zero it had to special-case. Every lane assigns it: .compose()
  // reaches the shared composition (exprComposition: CMP_NE against 0, exact
  // on a lane whose comparisons honour subnormals and NaN); a lane whose float
  // comparisons flush subnormals maps it to ConversionCompositions.h's
  // composeTruth over BITCAST instead (DeviceProfile::floatEnvironment).
  // exprOpHasIntegralMeaning(TRUTH) is true: an integer's truth is x != 0.
  TRUTH,
  // EXP_SCALED(x, scale): exp(x) * 2^scale, computed as one fused Cody-Waite
  // exp whose integer exponent is shifted by `scale` BEFORE the final
  // power-of-two reconstruction splits it (KernelExprMath.cpp's expCore:
  // `kShifted = k + scale`), not as a separate exp() followed by a multiply
  // -- the two differ whenever the unscaled exp(x) would itself overflow or
  // underflow but exp(x) * 2^scale does not (sinh/cosh's narrow-width
  // branches rely on exactly this: 2^-709..709 exp(|x|) stays finite for
  // |x| where plain exp would already be +-inf/0). `scale` must be an
  // exact integer-valued float constant (fractional/non-constant scales are
  // not a reachable use today and are not specified). Appended after TRUTH
  // so every ordinal published above stays stable (KernelExpr.h's "append
  // only" rule). This is the primitive promotion ADR-0141 calls for: the
  // narrow-width sinh/cosh compositions (KernelExprMath.cpp's
  // composeSinhScalar/composeCoshScalar) used to call expCore directly with
  // a non-default extraScale, which no ExprOp token reached -- every lane
  // now gets this the same way ASINH/ACOSH/ATANH/REMAINDER/MUL_HI are
  // reached, via ExprLaneTable::compose (exprComposition(EXP_SCALED) ->
  // composeExpScaled -> expCore(g, x, width, Expr(), scale)), so no lane
  // needs its own statement for it. exprOpHasIntegralMeaning(EXP_SCALED) is
  // false: like EXP, this has no integer meaning.
  EXP_SCALED,
  // OUTPUT_COORD: a leaf, appended after EXP_SCALED so every ordinal published above stays stable. The
  // destination element's own coordinate along output axis `index` (0-based, in the output's own rank; a
  // negative `index` counts from the end, see the last paragraph) --
  // (flatIndex / stride[axis]) % extent[axis] under the row's own output shape, the same per-axis term
  // KernelExprEmitter.cpp's kernelExprPosition already derives for a READ (divisor/extent come from
  // `space` alone there), taken unscaled for exactly one axis instead of summed/scaled across every axis.
  // Added for affine_grid (ADR-0134): every output element's normalized grid coordinate is a pure function
  // of its own position along one or more output axes, with no data dependency on any input's VALUE.
  // Unlike POSITION_WORD/MUL_HI (integral-only, no float meaning at all), a coordinate is a genuine
  // non-negative count with an exact float value, so this leaf has BOTH meanings
  // (exprOpHasIntegralMeaning(OUTPUT_COORD) is true): the integer value unchanged under an integral row,
  // the same value converted to the compute float type under a float row (never a bit-reinterpretation --
  // an int-to-float conversion, unlike every other dual-meaning op above). Like INPUT/SCALAR_PARAM/
  // POSITION_WORD this is lane-bound, never native-slot .supply()'d: every lane states its own binding
  // (.map()) or declines the whole row (.reject()).
  //
  // An axis counted from the end: a negative `index` names output axis `rank + index` (-1 the last axis, -2 the
  // one before it -- numpy's convention, the one KernelSpec::offsetReadAxis already states), so a body whose
  // axis is "the last one" (pre_emphasis's sample axis) is authored once for every output rank rather than
  // pinned to one by KernelSpec::requiredOutputRank. exprOutputCoordAxis (below) is the one place the encoding
  // is resolved; every lane calls it against the same shape it resolves an absolute axis against. A node that
  // resolves to no axis (-1 under a rank-0 output, an index at or past the rank) is declined centrally by
  // alignKernelExprOperands before any lane runs and throws in a lane that is asked anyway, never a clamp.
  OUTPUT_COORD,
  // INPUT_GATHER: a leaf, appended after OUTPUT_COORD so every ordinal published above stays stable.
  // Reads input `index`'s own ExprGather entry (ExprGraph::gatherInfo; the node's own `index` field is an
  // ordinal into ExprGraph's gather table, not the input ordinal itself -- the same "index selects an
  // aux-table entry" idiom BOUNDED_LOOP already uses for its loop table) -- one coordinate child EXPRESSION
  // per axis of that input, in that input's own real axis order, full arity (not capped at a/b/c, which is
  // why the real payload lives in the aux table rather than on the node): the general runtime-indexed read
  // both affine_grid (theta read at (batchAxis, outputLastAxisCoord, a per-term constant)) and grid_sample
  // (the image read at (batchAxis, channelAxis, data-dependent sampled coordinates)) need. Each axis
  // coordinate is an ordinary numeric child of the SAME graph (built and evaluated like any other node --
  // OUTPUT_COORD for a pass-through axis, CONST_F for a compile-time-constant axis, or an arbitrary
  // data-dependent subtree for a true gather axis; never itself boolean-producing) and is emitted before
  // this leaf by construction, exactly like BOUNDED_LOOP's initialValues. Same semantics meaning under
  // float and integral compute (exprOpHasIntegralMeaning(INPUT_GATHER) is true: reads the stored value
  // unchanged, like INPUT/INPUT_SHIFTED/OUTPUT_COORD). Out-of-range behaviour is NEVER a silent clamp
  // inside this leaf: a coordinate this leaf receives must already be the row's own padding-mode-resolved,
  // address-safe value (border clamp, reflection, or a safe in-bounds clamp paired with an explicit
  // zero-mask SELECT for "zeros" padding -- mirroring SpatialSamplingPrimitives.h's sdResolvePaddedIndex,
  // which never calls its own Gather callback on an unresolved index). A lane may clamp defensively for its
  // own memory safety, but the VALUE produced for a coordinate the body did not itself resolve is
  // unspecified -- the body, never the leaf, owns padding-mode correctness. Like INPUT/SCALAR_PARAM/
  // POSITION_WORD/OUTPUT_COORD this is lane-bound: every lane states its own binding (.map()), or, on a
  // host lane whose graph has no runtime-indexed load, supplies it so the slot runs as one native region
  // (ADR-0141).
  INPUT_GATHER,
  // REDUCE_POSITION: a leaf, appended after INPUT_GATHER so every ordinal published above stays stable.
  // Inside a REDUCE pass's own map (ReduceContract.h's `map: INPUT(s) = stream s`), the folded element's
  // own position among just the row's reduced axes, flattened in their given (ascending) order, 0-based,
  // in the C order of those axes alone -- never a position among the FULL pre-reduction shape, and never
  // the OUTPUT's own flat index OUTPUT_COORD/POSITION_WORD read. Added for FirstIndex/LastIndex's central
  // expansion (ReduceContract.h's ReduceMonoid::FIRST_MATCH/LAST_MATCH doc comment): FIRST_MATCH is MIN
  // over select(cond, REDUCE_POSITION, c(+inf)) finalized to -1 when no element matched; LAST_MATCH is MAX
  // over select(cond, REDUCE_POSITION, c(-1)) with no finalize remap needed, since -1 both seeds and
  // answers an empty/no-match fold. Reformulating the two match monoids as plain MIN/MAX over a mapped
  // position retires their dependence on the (value, position) index-pair fold machinery (indexKeep,
  // KernelTemplates.h) and its first-extreme-only native-primitive requirement, so a lane that presents a
  // reduction whole and emits a native MIN/MAX primitive (which every REDUCE lane already has, unlike a
  // native first/last-match primitive) can admit them too, once it maps this one leaf. A non-negative
  // count has an exact float value, so this leaf has BOTH meanings like OUTPUT_COORD
  // (exprOpHasIntegralMeaning(REDUCE_POSITION) is true), converted the same way (int-to-float under a
  // float row, unchanged under an integral one). Like INPUT/SCALAR_PARAM/POSITION_WORD/OUTPUT_COORD/
  // INPUT_GATHER this is lane-bound: every lane states its own binding (.map(), an EXPAND lane's own
  // per-chunk loop position, or a whole-space lane's own arange-over-the-reduced-axes primitive, e.g.
  // mx::arange, ov::op::v4::Range), or, on a host lane with no such primitive, supplies it so the slot
  // runs as one native region. Reached only from inside a REDUCE pass's map/step graph
  // (KernelTemplates.h's foldStep / emittedPass's mapAndReduce bind it before calling .map()); reaching it
  // from any other statement is a framework defect, not a lane one.
  REDUCE_POSITION,
  // FAST_EXP: unary, appended after REDUCE_POSITION so every ordinal published
  // above stays stable. Native CUDA's softmax exponential, FlashAttentionHelper.cu's
  // flashExp<AccT>: at a 64-bit compute width the plain sd::math::sd_exp
  // (clamp(x,-88,88) then the exact exp -- sdExp), below it sd_fast_exp = __expf
  // (FAST_EXP_APPROX). A shared composition (KernelExprMath.cpp's composeFastExp)
  // owns that width split; lanes never map FAST_EXP itself. Authored only where
  // softmaxUsesFastExp() (OnlineSoftmaxTemplates.h) says the native build uses
  // flashExp, i.e. a CUDA build. No integer meaning, like EXP.
  FAST_EXP,
  // FAST_EXP_APPROX: unary. CUDA's __expf, nvcc's lowering of which is
  // `mul.f32 t, x, log2(e); ex2.approx.f32 r, t;` (libdevice's __nv_fast_expf;
  // the native build passes no -ftz, so no .ftz). No clamp. This is the
  // low-level primitive each lane with a hardware fast exponential maps (NVRTC
  // __expf, PTX ex2.approx.f32, Triton __nv_fast_expf, SPIR-V GLSL.std.450 Exp2
  // -- the last NOT bit-exact with ex2.approx). Every other lane reaches it
  // through its shared composition, the exact exp. Reached at 32-bit compute
  // only through FAST_EXP; at 64-bit it is the lane's exact EXP.
  FAST_EXP_APPROX,
  // FMA: ternary, a*b+c with exactly ONE rounding (IEEE-754 fused multiply-add),
  // appended after FAST_EXP_APPROX so every ordinal published above stays
  // stable. Native reference: libnd4j/include/ops/declarable/helpers/matmul.h's
  // matmulFma (std::fma host / __fma_rn, __fmaf_ieee_rn device) as used by
  // matmulSerialElement's ascending-K recurrence. Float-only by construction --
  // the entire point is single-rounding arithmetic, so this has deliberately
  // NO integral meaning (exprOpHasIntegralMeaning/exprOpIsIntegralOnly both
  // leave it unset/false; an integral "fma" would just be exact ADD(MUL)).
  // exprComposition(FMA)/KernelExprMath.cpp's composeFmaTernary: NOT the
  // naive ADD(MUL) decomposition (that really would be the two-rounding bug
  // this primitive exists to avoid). It is S. Graillat & J.-M. Muller's
  // published, exact single-rounding emulation ("Emulation of the FMA and
  // the correctly-rounded sum of three numbers in rounding-to-nearest
  // floating-point arithmetic", Numerische Mathematik 157, 2025) --
  // Veltkamp/Dekker TwoProduct (their Algorithm 4) to split a*b into an
  // exact (hi, lo) pair, then their Algorithm 6 (CR-DWPlusFP, Theorem 3.2)
  // to fold in c with exactly one final rounding, built entirely from plain
  // round-to-nearest ADD/SUB/MUL/compare/SELECT -- no round-to-odd, no
  // integer/bitcast op, matching the paper's own design goal and this
  // node's own float-only, single-rounding contract. A lane still maps this
  // directly to its own fused instruction when it has one (ExprLaneTable::
  // seal() prefers an explicit map over deriving the composition, same as
  // every other composed op); a lane with no native fma, and no other
  // reason to reject, derives it from composeFmaTernary instead of needing
  // its own statement. Never gated by the lane's NativeFmaPolicy/fmaPolicy,
  // which governs the separate ADD(MUL)-pattern contraction mechanism in
  // FmaSumContraction.h.
  FMA,
  // CONVERT: unary, appended after FMA so every ordinal published above stays
  // stable (ADR-0165 step 2). Converts its one child from the child's own
  // type (the type the walk already computes -- ExprWalkPlan::nodeType, or
  // the lane's bound ambient compute for an untyped node) to a fixed target
  // `DataType` carried on the node itself. Unlike every other ExprOp,
  // CONVERT genuinely needs an arbitrary payload dtype rather than a fixed
  // meaning, so it reuses ExprNode::index as a non-ordinal selector -- the
  // same idiom POSITION_WORD's word, OUTPUT_COORD's axis, and INPUT_GATHER's
  // aux-table ordinal already use for a unary/leaf op's own payload -- to
  // store `static_cast<int32_t>(to)`. Build with ExprGraph::convert(a, to);
  // read the target back with exprConvertTarget(node). A lane implements
  // CONVERT only by dispatching conversionRuleOf(childType, to) to the
  // ConversionCompositions.h composition it already instantiates for
  // explicit casts -- a lane owns no other conversion code. This is the one
  // node every implicit dtype transition at a computeType scope boundary and
  // at a function-boundary integer return must now go through; see
  // KernelSpecConsistency's walk check for the ones that still don't.
  CONVERT,
  // SQRT_SEED: unary, appended after CONVERT so every ordinal published above
  // stays stable (ordinals reach spell/intern keys and the ADR-0115 SPIR-V and
  // pipeline disk caches). The lane's own square root with NO rounding
  // promise: the seed exprComposition(SQRT) (KernelExprMath.cpp's
  // composeRoundedSqrt) refines and then decides to the correctly rounded
  // root, for a lane whose native square root is not correctly rounded (SPIR-V:
  // Vulkan's precision table inherits Sqrt from 1 / InverseSqrt, observed one
  // ulp low for sqrt(5.0f)). A lane with such a square root maps SQRT_SEED to
  // it and composes SQRT; every other lane reaches SQRT_SEED through its own
  // shared composition, the lane's SQRT, so no lane states anything for it.
  // Authored only by that composition, never by a row body. Float-only: no
  // integral meaning, like SQRT.
  SQRT_SEED,
  // OUTPUT_EXTENT: a leaf, appended after SQRT_SEED so every ordinal published above stays stable (ordinals reach
  // spell/intern keys and the ADR-0115 SPIR-V and pipeline disk caches). The extent -- the element count -- of
  // output axis `index` of the call's output 0, the same value for every element of that output: a constant of
  // the call, never data. `index` is OUTPUT_COORD's axis encoding and nothing else: 0-based when non-negative,
  // counted from the end when negative (-1 the last axis, numpy's convention), resolved by the one function that
  // resolves OUTPUT_COORD's (exprOutputCoordAxis), against the same shape every lane already resolves
  // OUTPUT_COORD against, so one lane's extent is its OUTPUT_COORD's own shape[axis]. A node that resolves to no
  // axis (-1 under a rank-0 output, an index at or past the rank) is declined centrally by
  // alignKernelExprOperands before any lane runs, together with the OUTPUT_COORD nodes that cannot resolve, and
  // throws in a lane that is asked anyway, never a clamp.
  // Added for crelu / crelu_bp (ADR-0184 "Building blocks"): their output concatenates, or reads, two halves a
  // last-axis extent apart, so a body needs that extent as a value beside OUTPUT_COORD(-1) -- the half test
  // j >= extent / 2 and the second half's position j + extent. A coordinate is not an extent, and no other leaf
  // names the shape.
  // Like OUTPUT_COORD this leaf has BOTH meanings (exprOpHasIntegralMeaning(OUTPUT_EXTENT) is true): a
  // non-negative count with an exact float value is the integer unchanged under an integral row and the same
  // value converted to the compute float type under a float row (an int-to-float conversion, never a
  // bit-reinterpretation), exact for as long as the extent is representable in the compute type -- the bound
  // OUTPUT_COORD's coordinate already has. Lane-bound like INPUT/SCALAR_PARAM/POSITION_WORD/OUTPUT_COORD,
  // never native-slot .supply()'d: every lane states its own binding (.map(), a constant of the lane's own IR,
  // folded from the shape the lane already holds, wherever shapes are frozen) or declines the whole row
  // (.reject()). A lane that holds no output shape for a statement reached before the shape was bound throws,
  // as OUTPUT_COORD does.
  OUTPUT_EXTENT,
  // LOG10: unary, appended after OUTPUT_EXTENT so every ordinal published above stays stable (ordinals reach spell/intern
  // keys and the ADR-0115 SPIR-V and pipeline disk caches). The base-10 logarithm of the compute width, the project's
  // own (ADR-0196): math/LogarithmCompositions.h's composeLogarithmInBase, which native's sd_log10_raw / p_log10 and
  // helpers/{cpu,cuda}/audio's calls evaluate and every lane composes or calls, so each returns the same bits (faithful
  // at binary32, ADR-0196 decision 5). NO zero guard: log10(0) is -inf and a negative argument is NaN; the sd_log /
  // p_log epsilon substitute for a zero argument is a row body's own composite, as it is for LOG. exprMathFunction
  // names the project leaf ("sd_log10f" / "sd_log10"), which only host runtime symbol tables and generated device
  // definitions bind, never a vendor libm. A lane that can neither compose it without contraction nor call that leaf
  // declines the row with the reason. Float-only: no integral meaning, like LOG.
  // The node evaluates at its row's compute type: FLOAT is the binary32 leaf, DOUBLE the binary64 leaf, and the
  // storage round narrows once after it. Native's live 16-bit / FP8 logarithm is at FLOAT (ShannonEntropy's
  // sd_log2<X, AggregateType<Z>>, AggregateType of every 16-bit and FP8 type being float), so a FLOAT-compute row
  // matches it on every code (gate: platform-tests ShannonEntropyExhaustiveCodeLaneParityTest). It is NOT the binary64
  // leaf rounded once: exhaustively (project script log-inbase-16bit-gate), every BF16, FP8 and HALF log2 code agrees,
  // but five HALF log10 codes -- 0.2362060546875, 0.2490234375, 126.0625, 2976 and 11496 -- have a binary32 logarithm
  // that is exactly a HALF midpoint, so rounding it again is a true double rounding (a correctly rounded binary32
  // leaf would hit the same five). A 16-bit row that must equal the binary64 value narrowed once (as sd_cast<double,
  // T> narrows) declares DOUBLE compute, as a_weighting does.
  LOG10,
  // LOG2: unary, appended after LOG10 for the same reason. The base-2 logarithm, the same ADR-0196 composition in base 2
  // ("sd_log2f" / "sd_log2"; helpers/cpu/audio.cpp's chromaFeatures_ and helpers/cuda/audio.cu's chromaFeaturesKernel
  // call it), with NO zero guard (log2(0) is -inf, a negative argument NaN). Float-only: no integral meaning, like LOG.
  LOG2,
  // INPUT_LAST_AXIS_AT: a node that READS an input, appended after LOG2 so every ordinal published above stays stable.
  // Reads input `index` (INPUT's ordinal convention) at the output element's own coordinate on every axis but the LAST
  // and at coordinate f on the last: out[c0, .., c(r-2), j] reads in[c0, .., c(r-2), f], f the INT64 value of child
  // `a`, an ordinary subgraph of this graph over OUTPUT_COORD(-1) (the destination's last coordinate j),
  // OUTPUT_EXTENT(-1) (its last extent), constants and INT64 arithmetic -- the extents of a call a registration-time
  // body cannot know. Added for crelu / crelu_bp (ADR-0184 "Building blocks"): crelu reads x at j mod C and crelu_bp
  // reads gradO at j and at j + C, C a last-axis extent only the dispatched call states. INPUT_SHIFTED shifts by a
  // registration-time constant modulo the SOURCE extent and describeLastAxisHalves halves one operand; neither states
  // a computed index, and INPUT_GATHER takes one coordinate per axis of the operand, so a static body using it is
  // pinned to one rank.
  //
  // Resolved per dispatch, never by a lane (like INPUT_SHIFTED, LOOP_RESULT and LOOP_CARRIED, hence exempt from
  // ExprLaneTable::seal()'s per-op assignment): RowDispatchSelect.cpp's resolveLastAxisReads, the first step of
  // describeMap, rewrites every such node into an INPUT_GATHER over the operand's own axes -- OUTPUT_COORD(axis) for
  // each axis before the last, `a` for the last -- so a lane reaches the operand through its real shape and strides
  // (a view of any layout) with the gather it already implements, and a lane whose graph has no runtime-indexed load
  // declines the row exactly as it declines INPUT_GATHER. The row states the operand GATHERED
  // (KernelOperandAlignment::GATHERED): it is read only through this node, so it holds as many elements as the
  // coordinates reach. Every output rank >= 1 is one body. The operand's rank p is at least 1 and at most the output's
  // r: at p == r it is read at the output's own coordinate on every axis but the last (crelu); at p < r its leading
  // p - 1 axes are the output's leading p - 1 axes and the output axes p - 1 .. r - 2 index nothing of it, so
  // out[c0, .., c(r-1)] reads in[c0, .., c(p-2), f] (matrix_set_diag's diagonal [..., K] under its [..., M, N]
  // output). Its extents must equal the output's on those leading axes; a call that does not, or whose operand has
  // rank 0 or a rank above the output's, is declined at planning, never read at a coordinate it does not have. The last-axis coordinate is never clamped here (INPUT_GATHER's rule: a
  // coordinate this node receives is the row's own address-safe value): the row's own operandExtent states the
  // relation between the extents that keeps f inside [0, the operand's last extent) and declines a call outside it, so
  // native raises its own error.
  //
  // `a` is an INT64 value -- its root carries computeType INT64 or is a CONVERT to INT64, the rule GATHERED_FLAT's
  // position node follows -- so a coordinate is never rounded through the row's float compute. Same semantics
  // meaning under float and integral compute (reads the stored value unchanged, like INPUT_GATHER):
  // exprOpHasIntegralMeaning(INPUT_LAST_AXIS_AT) is true. It does not set KernelSpec::usesOffsetRead, which is a
  // per-element row's same-shape statement; a row that reads this node says in its category that its output is not
  // input 0's shape and never a same-position chain or in-place-alias member.
  INPUT_LAST_AXIS_AT,
  // INPUT_EXTENT: a leaf, appended after INPUT_LAST_AXIS_AT so every ordinal published above stays stable. A shape fact of
  // tensor input `index` (INPUT's ordinal convention), the same for every element of the call: the extent of one of its
  // axes, its element count or its rank, chosen by ExprNode::f (exprInputExtentSelector): an axis in OUTPUT_COORD's
  // encoding (0-based when non-negative, counted from the end when negative, resolved by exprOutputCoordAxis against
  // that INPUT's own rank), kExprInputExtentNumel or kExprInputExtentRank. Added for the ADR-0184 rows whose body needs
  // an operand's extent rather than the output's (matrix_diag_part, diag_part, trace, upsampling_bp): OUTPUT_EXTENT
  // names only output 0's shape.
  // ARG_PARAM: a leaf, appended after INPUT_EXTENT. The integer argument `index` of the call -- iArg k when ExprNode::f
  // is ExprArgSource::IARG, bArg k (0 or 1) when it is ExprArgSource::BARG (exprArgSource) -- the value native reads as
  // INT_ARG(k) / B_ARG(k). A call that omits an iArg binds the row's own declared native default (KernelSpec::
  // iArgDefaults, the IArgParamSpec whose iArgIndex is k); no row declares a bArg default, so a call that omits a
  // bArg declines. Added for the diagonal offset, the upsampling factors and tri's k (ADR-0184 P2). The
  // SLICE_WINDOW_* sources read x axis `index` of a slice-gradient row's resolved window (KernelSpec::
  // sliceWindowScatter), never an argument directly.
  // Only the window restatement (RowDispatchSelect.cpp restateSliceWindow) authors them.
  // Both are values of the CALL, not of any element, and both are restated centrally, never walked by a lane (like
  // INPUT_SHIFTED and INPUT_LAST_AXIS_AT, hence exempt from ExprLaneTable::seal()'s per-op assignment):
  // RowDispatchSelect.cpp's resolveCallScalars, a describeMap pre-pass, rewrites each into SCALAR_INTEGRAL(j) and binds
  // the call's exact INT64 value to slot j. A call that cannot supply the value (an input the call does not bind as a
  // tensor, an axis outside the input's rank, an omitted argument with no declared default) declines at planning, and
  // so does a bounded loop body that holds either, which the restatement does not rewrite; every other
  // planKernelExprMap caller declines a body that still holds one. Typed as SCALAR_INTEGRAL below: the exact INT64
  // under every walk, converted by each consumer.
  INPUT_EXTENT,
  ARG_PARAM,
  // SCALAR_INTEGRAL: a leaf, appended after ARG_PARAM. Runtime integral scalar `index` of the invocation
  // (KernelExprInvocation::integralScalars): an exact INT64 value of the call, carried beside the double SCALAR_PARAM
  // values and NEVER rounded into the row's storage type -- admitKernelExpr's SCALAR_PARAM rounding and its INTEGRAL
  // out-of-storage rejection do not apply (a 2049 extent in a HALF row stays 2049, a 300 extent in an INT8 row is 300)
  // -- and with no 2^53 bound. The typed plan holds it as that exact INT64 under every walk (KernelExprTyping.cpp,
  // exprOpIsIntegralCallValue): an INT64 position under an INTEGRAL walk (propagateExprPositions); under a float walk
  // no position, so it promotes nothing beside it, and each unscoped consumer reads it in that consumer's own type --
  // the int-to-float conversion native applies where it uses an extent or an iArg -- through the shared typed-plan
  // operand conversion (ExprStatementArgs::operandTypeOf), never a rounding of the lane's own at the leaf. A SELECT
  // arm or a comparison operand beside a declared type is reconciled the same way, and a float body whose root it
  // is narrows to storage from INT64 (exprOutputValueType). Authored only by the resolveCallScalars restatement,
  // never by a row body; a plan
  // that binds no such slot declines. Lane-bound: a lane binds it as a RUNTIME kernel argument, never a constant of its
  // IR -- the restated program names slots only, so one artifact serves every extent and argument value (extents are
  // kernel-interface values outside artifact and cache identity: ruling 9d592b03, INC-f0fdb2a808ad). A lane that has not
  // bound it yet leaves it unassigned and declines every row reaching it with a typed reason
  // (ExprLaneTable::awaitsLaneBinding, legality()); it never folds the value into its IR.
  SCALAR_INTEGRAL,
  // WORDS_TO_64: binary, appended after SCALAR_INTEGRAL so every ordinal published above stays stable. The 64-bit
  // integer whose low word is a's low 32 bits and whose high word is b's low 32 bits, in the walk's own integer type:
  // (b mod 2^32) * 2^32 + (a mod 2^32), taken modulo 2^width (a itself at a width of 32 bits or fewer).
  // INTEGRAL-only. With HIGH_WORD_64 it is how a program that computes a 64-bit integer exactly on UINT32 words
  // (RandomGenerationContract.h's wideIntegerRandomUniformProgram) enters from and leaves for 64-bit storage; a
  // 64-bit value's low word is its wrapping CONVERT to UINT32, which every lane already has. One central composition
  // (KernelExprMath.cpp's composeWordsTo64: (b << 32) | (a & 0xFFFFFFFF) at 64 bits) serves every lane that runs
  // 64-bit SHL / BIT_OR / BIT_AND, derived by seal(); a lane that runs no 8-byte integer arithmetic maps the op itself
  // (OpenVINO: StorageWordsOp's join of the two low words, data movement only).
  WORDS_TO_64,
  // HIGH_WORD_64: unary, appended after WORDS_TO_64. Bits 32..63 of x as a value of x's own type below 2^32:
  // (x >> 32) & 0xFFFFFFFF, and 0 at a width of 32 bits or fewer. INTEGRAL-only; composed (composeHighWord64) or
  // mapped exactly as WORDS_TO_64 is.
  HIGH_WORD_64
};

int exprOpArity(ExprOp op);
const char* exprOpName(ExprOp op);

// The primitives the kernel being emitted on this thread reached, recorded at
// the two central lane dispatch points (ExprLaneTable::emitNode / composedBody
// and TensorLaneTable::apply) and published on the member's proof line
// (RowDispatchTemplates.h's logGenerated). `expanded`: reached through a
// shared composition / token expansion rather than the lane's own statement.
// Cleared when each stage of a dispatch begins and filed into that stage's
// slot when it ends (EmissionEvidence.h's rememberEmittedStage).
void noteEmittedExprOp(ExprOp op, bool expanded);
void noteEmittedTensorOp(const char* name, bool expanded);
void clearEmittedPrimitives();
std::string emittedPrimitivesText();
// The same record's application counts, "expr=[name:n,...] tensor=[NAME:n,...]" (ExprOps in ExprOp order,
// TensorOps in first-reached order): how many times each ExprOp and each TensorOp was reached (INC-831c17766a23's node-count witness), published on its own EMITTED_COUNTS line beside
// the proof line. Observation only: never read by emission, never part of an artifact or cache identity.
std::string emittedCountsText();
// A nested emission on the same thread (EmissionProbe.h's probeRowEmission dry-run, which an admission at any stage of
// a real emission may re-run on a probe-cache miss) suspends the record of the emission it interrupts and resumes it
// after, so each dispatch's record holds its own emission only and a nested first stage clears nothing outside it.
void suspendEmittedPrimitives();
void resumeEmittedPrimitives();

// Open for the time one primitive's lane statement runs, at the two central
// dispatch points (ExprLaneTable::emitNode, kernel_templates::Emitter::apply).
// When an exception leaves it, the innermost scope open at the throw is
// recorded on this thread as the primitive, and the compute binding, the
// emission failed in. A lane defect is a property of that (primitive, binding)
// pair, not of the row whose program happened to reach it: the coverage
// sweeps report the pair (takeEmissionFailurePrimitive) so every row that
// reaches one defect lists as one class.
class EmittingPrimitiveScope {
 public:
  // `family`: "EXPR" or "TENSOR"; `name`: exprOpName / tensorOpName, a string
  // with static storage. `integerWidth`: the lane's integerWidth(), 0 for a
  // float compute type.
  EmittingPrimitiveScope(const char* family, const char* name, DataType compute, int integerWidth) noexcept;
  ~EmittingPrimitiveScope();
  EmittingPrimitiveScope(const EmittingPrimitiveScope&) = delete;
  EmittingPrimitiveScope& operator=(const EmittingPrimitiveScope&) = delete;

 private:
  const char* family_;
  const char* name_;
  DataType compute_;
  int integerWidth_;
  int uncaught_;
};
// "TENSOR LOOP compute=FLOAT32" / "EXPR storage_round compute=INT32 integral":
// the pair the last exception on this thread left, cleared by the call. Empty
// when no primitive was open at the throw.
std::string takeEmissionFailurePrimitive();

// The primitive bindings the admission probes reached. While an
// EmittingEngineScope is open on a thread (probeRowEmission, EmissionProbe.h,
// around a lane's dry-run emission), every EmittingPrimitiveScope opened on it
// counts one emission of (engine, primitive, compute type), under the operand
// census when an OperandCensusPhaseScope is open too and under every other
// probe otherwise. A real compile, which opens no engine scope, counts nothing.
// The rows are how a lane's primitives get exercised, so this is the set of
// bindings the sweeps have actually proved for each lane -- and a binding
// counted under the operand census alone is one the row sweep never reaches.
class EmittingEngineScope {
 public:
  explicit EmittingEngineScope(const char* engine) noexcept;
  ~EmittingEngineScope();
  EmittingEngineScope(const EmittingEngineScope&) = delete;
  EmittingEngineScope& operator=(const EmittingEngineScope&) = delete;

 private:
  const char* previous_;
};
class OperandCensusPhaseScope {
 public:
  OperandCensusPhaseScope() noexcept;
  ~OperandCensusPhaseScope();
  OperandCensusPhaseScope(const OperandCensusPhaseScope&) = delete;
  OperandCensusPhaseScope& operator=(const OperandCensusPhaseScope&) = delete;

 private:
  bool previous_;
};
// Report lines (never catalog issues), cumulative for this process:
//   PRIMITIVE_BINDING <engine> <EXPR|TENSOR> <primitive> compute=<DTYPE> operandCensus=<n> elsewhere=<m>
//     emissions of that primitive under that compute type, by which probes
//     reached it. elsewhere=0: only a call with one operand retyped reaches it.
//   PRIMITIVE_BINDING_TOTAL bindings=<b> operandCensusOnly=<c> operandCensusEmissions=<x> elsewhereEmissions=<y>
//     elsewhereEmissions=0 means no other probe (the row sweep) ran in this
//     process, so operandCensusOnly then says nothing about the row sweep.
std::string formatPrimitiveBindingReport();
// True for ops whose result is boolean (comparisons and logical ops).
bool exprOpIsBooleanProducing(ExprOp op);
// True for ops that only exist under INTEGRAL compute (bitwise and shifts).
bool exprOpIsIntegralOnly(ExprOp op);
// True for ops whose meaning is defined under INTEGRAL compute (see the
// integral contract above).
bool exprOpHasIntegralMeaning(ExprOp op);

// The target DataType an ExprOp::CONVERT node (`node.op == ExprOp::CONVERT`)
// carries in ExprNode::index. Caller's responsibility to check `node.op`
// first; this does not itself validate it.
inline DataType exprConvertTarget(const struct ExprNode& node);

class ExprGraph;

// Every (input ordinal, offset) pair an ExprOp::INPUT_SHIFTED leaf in `body`
// uses, deduplicated, first-seen order. A lane that maps INPUT_SHIFTED (cross's
// length-3 stencil; see ExprGraph::inputShifted's doc comment below) has no
// access to an input's shape/scales/memref from inside the ExprOp statement
// walk itself -- those are only in scope in the lane's own MAP driver, before
// it calls kernelspec::emitKernelExprMap. The driver calls this once, computes
// one shifted value per returned pair with its own addressing primitives
// (mirroring how it already addresses the plain per-position READ), and
// stashes the results somewhere the INPUT_SHIFTED statement can look up by
// (ExprNode::index, ExprNode::f). See KernelExprMlirEmitter.h's
// kspecReadShiftedPosition for the MLIR-based lanes (CPU, Triton, Vulkan).
std::vector<std::pair<int32_t, int64_t>> collectInputShiftedUses(const ExprGraph& body);

struct ExprNode {
  ExprOp op;
  int32_t a = -1;      // first child index
  int32_t b = -1;      // second child index
  int32_t c = -1;      // third child index
  double f = 0.0;      // CONST_F payload
  int32_t index = -1;  // INPUT / SCALAR_PARAM ordinal
  // Optional primitive-evaluation scope used when shared programs compose
  // bodies with different native computation types. UNKNOWN inherits the walk;
  // any other element type (elementTypeInfo(computeType).known()) requires that
  // compute type, including numeric input converts. Its width, signedness and
  // float / integer class are the element table's: elementTypeInfo(computeType).
  DataType computeType = DataType::UNKNOWN;
  // A separately materialized primitive/boundary: it may not be contracted
  // with neighbouring nodes. A consumer may not look through this boundary.
  bool noContraction = false;
  // True for a CONST_F literal that a needsReducePosition pass's map or finalize
  // graph pairs directly with ExprOp::REDUCE_POSITION's own always-INT64
  // accumulator (ADR-0154): the map's sentinel beside REDUCE_POSITION, or the
  // finalize's threshold the folded accumulator compares against. Set once, at
  // graph-construction time, by ExprGraph::markPositionCarrierConst
  // (matchPositionProgram, ReduceContract.cpp) -- never re-derived afterward by
  // a lane inspecting a sibling node. ReduceContract.h's
  // positionCarrierConstantBits reads this directly; every lane's own CONST_F
  // statement (the one place each lane materializes a literal) honors it, so no
  // SELECT/CMP_* statement needs to detect or re-derive this pairing itself.
  bool positionCarrierConst = false;
  // True for a CONST_F literal native writes as static_cast<ComputeT>(value):
  // a constant held in the walk's compute type, such as p_log<T>'s SD_EPSILON
  // substitute (logEquation(LogEvaluation::COMPUTE)). At a floating compute it
  // is the plain literal every lane already materializes in that type. At an
  // integral compute it is the cast (truncation, or the value's truth for
  // BOOL), never the raw fraction. KernelSpec admission checks the cast
  // (storageCastConstants), and foldComputeCastConstants (KernelExprMath.h)
  // substitutes it before any lane walks the body, so no lane reads this tag.
  // Set by ExprGraph::markComputeCastConst.
  bool computeCastConst = false;
};

inline DataType exprConvertTarget(const ExprNode& node) { return static_cast<DataType>(node.index); }

// The 0-based output axis an ExprOp::OUTPUT_COORD or ExprOp::OUTPUT_EXTENT node with ExprNode::index `index` reads
// under an output of `rank` axes, or -1 when that is no axis of it. A non-negative `index` is the axis itself; a
// negative one counts from the end (-1 the last axis). Every consumer of either leaf resolves its axis here,
// against the rank of the shape it already resolves an absolute axis against, so the encoding means the same
// thing on every lane and for both leaves.
inline int32_t exprOutputCoordAxis(int32_t index, size_t rank) {
  const int64_t axis = index < 0 ? static_cast<int64_t>(rank) + index : static_cast<int64_t>(index);
  return axis >= 0 && axis < static_cast<int64_t>(rank) ? static_cast<int32_t>(axis) : -1;
}

// ExprOp::INPUT_EXTENT's selectors beyond an axis (ExprNode::f): the input's element count, or its rank. Far outside
// every axis encoding, so no axis is ever read as either.
inline constexpr int32_t kExprInputExtentNumel = INT32_MIN;
inline constexpr int32_t kExprInputExtentRank = INT32_MIN + 1;
inline int32_t exprInputExtentSelector(const ExprNode& node) { return static_cast<int32_t>(node.f); }

// ExprOp::ARG_PARAM's argument list (ExprNode::f): the call's iArgs or its bArgs, or one value of the window a
// slice-gradient row places its data input into (KernelSpec::sliceWindowScatter): x axis k's first index, signed step
// or element count, which resolveSliceWindowCall (RowDispatchRuntimeState.cpp) reads through the native resolution.
enum class ExprArgSource : int32_t {
  IARG = 0,
  BARG = 1,
  SLICE_WINDOW_BEGIN = 2,
  SLICE_WINDOW_STRIDE = 3,
  SLICE_WINDOW_COUNT = 4
};
inline bool exprArgSourceIsSliceWindow(int32_t source) {
  return source == static_cast<int32_t>(ExprArgSource::SLICE_WINDOW_BEGIN) ||
         source == static_cast<int32_t>(ExprArgSource::SLICE_WINDOW_STRIDE) ||
         source == static_cast<int32_t>(ExprArgSource::SLICE_WINDOW_COUNT);
}
inline ExprArgSource exprArgSource(const ExprNode& node) {
  return static_cast<ExprArgSource>(static_cast<int32_t>(node.f));
}

// The leaves that hold a runtime integral value of the call: SCALAR_INTEGRAL, and the INPUT_EXTENT / ARG_PARAM leaves
// the central restatement turns into one. The typed plan holds each as the exact INT64 under every walk, and its
// consumer converts it where it reads it (KernelExprTyping.cpp).
inline bool exprOpIsIntegralCallValue(ExprOp op) {
  return op == ExprOp::SCALAR_INTEGRAL || op == ExprOp::INPUT_EXTENT || op == ExprOp::ARG_PARAM;
}

class ExprGraph;
class ExprLoopBody;

// One ExprOp::INPUT_GATHER node's aux-table entry (KernelExpr.h's "append
// only" idiom: the node's own ExprNode::index is an ordinal into
// ExprGraph::gathers_, not the input ordinal itself, exactly like
// ExprNode::index pointing into ExprGraph::loops_ for BOUNDED_LOOP). Unlike
// ExprLoopBody, this holds no ExprGraph of its own, so it needs no shared_ptr
// indirection to stay a complete type before ExprGraph is defined -- it is
// declared here, above ExprGraph, instead of after it.
struct ExprGather {
  int32_t inputOrdinal = -1;
  // One entry per axis of that input's own real rank, in that axis's own
  // order; each is another node index of the SAME graph (always < this
  // INPUT_GATHER node's own index -- see ExprGraph::validate()).
  std::vector<int32_t> axisValues;
};

// Lightweight authoring handle. Valid only while its ExprGraph is alive and
// has not been moved; handles are never stored in a KernelSpec.
class Expr {
 public:
  Expr() = default;
  Expr(ExprGraph* g, int32_t idx) : graph_(g), idx_(idx) {}
  int32_t index() const { return idx_; }
  ExprGraph* graph() const { return graph_; }
  bool valid() const { return graph_ != nullptr && idx_ >= 0; }

 private:
  ExprGraph* graph_ = nullptr;
  int32_t idx_ = -1;
};

// Arena of expression nodes. Nodes are appended in construction order, so
// every child index is strictly smaller than its parent's index (the graph is
// topologically ordered by construction).
class ExprGraph {
 public:
  Expr input(int32_t i);
  // ExprOp::INPUT_SHIFTED leaf: reads input `i` at the output's own position
  // except the last axis, which reads (ownLastAxisIndex + offset) mod
  // extent (extent = that axis's real runtime size). See the enum doc
  // comment on ExprOp::INPUT_SHIFTED for the full contract. `offset` must be
  // representable exactly as a double (small integers of either sign).
  Expr inputShifted(int32_t i, int32_t offset);
  Expr scalarParam(int32_t i);
  Expr c(double value);
  // ExprOp::POSITION_WORD leaf. `word` is 0 for the low 32 bits of the
  // destination element's flat linear index, 1 for the high 32 bits.
  Expr positionWord(int32_t word);
  // ExprOp::OUTPUT_COORD leaf. `axis` is the output axis whose own coordinate this node reads: 0-based when
  // non-negative, counted from the end when negative (outputCoord(-1) is the last axis whatever the rank).
  Expr outputCoord(int32_t axis);
  // ExprOp::OUTPUT_EXTENT leaf. `axis` names an output axis exactly as outputCoord's does (0-based when
  // non-negative, counted from the end when negative); the node's value is that axis's extent, the same for
  // every element (outputExtent(-1) is the last axis's size whatever the rank).
  Expr outputExtent(int32_t axis);
  // ExprOp::INPUT_LAST_AXIS_AT node: reads input `i` at the output's own coordinate on every axis but the last and at
  // `lastCoordinate` on the last. `lastCoordinate` must already be a node of this graph and an INT64 value (its root
  // carries computeType INT64 or is a CONVERT to INT64); see the enum doc comment for the full contract, including
  // the per-dispatch resolution into INPUT_GATHER and why an out-of-range coordinate is the row's responsibility.
  Expr inputLastAxisAt(int32_t i, Expr lastCoordinate);
  // ExprOp::INPUT_EXTENT leaf: the extent of axis `axis` of tensor input `i` (OUTPUT_COORD's axis encoding);
  // inputNumel / inputRank select its element count / its rank. See the enum doc comment for the central
  // restatement into SCALAR_INTEGRAL.
  Expr inputExtent(int32_t i, int32_t axis);
  Expr inputNumel(int32_t i) { return inputExtent(i, kExprInputExtentNumel); }
  Expr inputRank(int32_t i) { return inputExtent(i, kExprInputExtentRank); }
  // ExprOp::ARG_PARAM leaf: the call's iArg / bArg `k`.
  Expr argParam(ExprArgSource source, int32_t k);
  // ExprOp::SCALAR_INTEGRAL leaf: runtime integral scalar `j`. Built only by the central restatement.
  Expr scalarIntegral(int32_t j);
  // ExprOp::INPUT_GATHER leaf: reads input `inputOrdinal` at the coordinates `axisCoords` gives, one per
  // axis of that input's own real rank, in that axis's own order. Every entry of `axisCoords` must already
  // be a node of this same graph (built before this call); see the enum doc comment for the full contract,
  // including why out-of-range coordinates are the caller's responsibility, never this leaf's.
  Expr inputGather(int32_t inputOrdinal, const std::vector<Expr>& axisCoords);
  // ExprOp::REDUCE_POSITION leaf: the folded element's own position among a REDUCE pass's reduced axes.
  // Zero arity, no stored index -- there is exactly one such position per pass, never a per-axis one.
  Expr reducePosition();
  // ExprOp::CONVERT node (ADR-0165 step 2): converts `a` from its own type (the
  // type the walk already computes for it) to `to`, stored in the node's
  // index field (see exprConvertTarget). A lane implements this only by
  // dispatching conversionRuleOf(childType, to) to its existing
  // ConversionCompositions.h composition -- see ExprOp::CONVERT's own doc
  // comment for the full contract.
  Expr convert(Expr a, DataType to);

  Expr unary(ExprOp op, Expr a);
  Expr binary(ExprOp op, Expr a, Expr b);
  Expr ternary(ExprOp op, Expr a, Expr b, Expr c);

  // Appends one BOUNDED_LOOP node capped at `cap` iterations. `initial` are
  // this (outer) graph's starting values for each carried slot, evaluated
  // once before the loop opens. `body` is a standalone ExprGraph, built with
  // loopCarried(0..K-1) leaves (one per entry of `initial`, same order) and
  // K+1 outputs: the next value of every carried slot, then last a boolean
  // "still open" (the same "last output is the continue condition"
  // convention RandomGenerationScheduleLane<V>::repeat uses). Read a result
  // with loopResult().
  Expr boundedLoop(int64_t cap, const std::vector<Expr>& initial, ExprGraph&& body);
  // Result slot `slot` (0-based, one of body's K non-boolean outputs) of the
  // BOUNDED_LOOP node `loop` (the Expr boundedLoop() returned).
  Expr loopResult(Expr loop, int32_t slot);
  // LOOP_CARRIED leaf for slot `slot`. Only valid while building a
  // standalone body ExprGraph later moved into boundedLoop(). `isBoolean`
  // records this slot's type on the body graph itself (planExprWalk's
  // booleanValue pass reads it back via loopCarriedIsBoolean(): a body
  // graph is validated standalone, with no back-reference to the outer
  // graph or the owning BOUNDED_LOOP node, so it cannot otherwise learn
  // that e.g. a "still open" carried slot is a boolean rather than a
  // numeric leaf). Pass true for any slot fed by a comparison/AND/OR/NOT
  // expression (e.g. composeIgammaSeries/composeIgammaContinuedFraction's
  // stillOpen slot); every other carried slot is numeric (the default).
  Expr loopCarried(int32_t slot, bool isBoolean = false);
  // Whether loopCarried(slot, ...) was declared boolean on this graph.
  bool loopCarriedIsBoolean(int32_t slot) const {
    return slot >= 0 && static_cast<size_t>(slot) < loopCarriedBoolean_.size() &&
           loopCarriedBoolean_[static_cast<size_t>(slot)] != 0;
  }
  // The ExprLoopBody a BOUNDED_LOOP node (identified by its node index)
  // refers to.
  const ExprLoopBody& loopBody(int32_t boundedLoopNodeIndex) const;
  // The ExprGather an INPUT_GATHER node (identified by its node index) refers to.
  const ExprGather& gatherInfo(int32_t inputGatherNodeIndex) const;

  void setRoot(Expr root);
  // `computeType` is the node's compute scope (UNKNOWN inherits the walk);
  // `noContraction` marks it a separately materialized boundary.
  void setNodePolicy(Expr node, DataType computeType, bool noContraction = false);
  // Tags `node` (this graph's own CONST_F node) with ExprNode::positionCarrierConst.
  // matchPositionProgram (ReduceContract.cpp) is the only caller: it marks exactly
  // the map's sentinel and the finalize's threshold literal, once, when it builds
  // those graphs -- the single place this pairing's type is ever decided.
  void markPositionCarrierConst(Expr node);
  // Tags `node` (this graph's own CONST_F node) with ExprNode::computeCastConst.
  void markComputeCastConst(Expr node);
  int32_t rootIndex() const { return root_; }
  // A further output after the root, which is output 0. Outputs share nodes.
  void addOutput(Expr output);
  int32_t outputCount() const { return root_ < 0 ? 0 : 1 + static_cast<int32_t>(extraOutputs_.size()); }
  // Node index of output k (0 is the root).
  int32_t outputIndex(int32_t k) const { return k == 0 ? root_ : extraOutputs_[static_cast<size_t>(k - 1)]; }
  const std::vector<ExprNode>& nodes() const { return nodes_; }
  bool empty() const { return nodes_.empty(); }

  // Highest referenced INPUT / SCALAR_PARAM ordinal + 1 (0 when none).
  int32_t inputArity() const;
  int32_t scalarArity() const;

  // Empty string when structurally valid, otherwise a description of the
  // first problem found (bad arity, forward reference, non-boolean operand in
  // a boolean position, NaN constant, unset root, ...).
  std::string validate() const;
  std::string toString() const;

 private:
  Expr push(ExprNode node);

  std::vector<ExprNode> nodes_;
  int32_t root_ = -1;
  std::vector<int32_t> extraOutputs_;
  // BOUNDED_LOOP node bodies, indexed by ExprNode::index. shared_ptr (not
  // unique_ptr) keeps ExprGraph copyable/movable without ExprLoopBody being a
  // complete type at this point (it holds an ExprGraph itself; defined after
  // this class closes).
  std::vector<std::shared_ptr<ExprLoopBody>> loops_;
  // Per-slot booleanness for this graph's own LOOP_CARRIED leaves, set by
  // loopCarried(slot, isBoolean). Only meaningful on a graph used as a
  // BOUNDED_LOOP body; empty (every slot numeric) otherwise.
  std::vector<uint8_t> loopCarriedBoolean_;
  // INPUT_GATHER nodes' aux-table entries, indexed by ExprNode::index. A plain
  // vector (unlike loops_'s shared_ptr<ExprLoopBody>): ExprGather holds no
  // ExprGraph of its own, so it is a complete type here and needs no
  // indirection to keep ExprGraph copyable/movable.
  std::vector<ExprGather> gathers_;
};

// A BOUNDED_LOOP node's body: a standalone ExprGraph whose LOOP_CARRIED(k)
// leaves bind to the previous iteration's step outputs (the loop's
// `initialValues`, evaluated in the outer graph, on iteration 0), evaluated
// at most `cap` times and stopping early once its last output (the boolean
// "still open") is false for every active element -- see KernelExprEmitter.h
// (emitExpr) for how a lane walks this once per real hardware/IR iteration.
struct ExprLoopBody {
  int64_t cap = 0;
  std::vector<int32_t> initialValues;  // outer-graph node indices
  ExprGraph body;
};

// ── arithmetic sugar ────────────────────────────────────────────────────────
Expr operator+(Expr a, Expr b);
Expr operator-(Expr a, Expr b);
Expr operator*(Expr a, Expr b);
Expr operator/(Expr a, Expr b);
Expr operator-(Expr a);

Expr operator+(Expr a, double b);
Expr operator+(double a, Expr b);
Expr operator-(Expr a, double b);
Expr operator-(double a, Expr b);
Expr operator*(Expr a, double b);
Expr operator*(double a, Expr b);
Expr operator/(Expr a, double b);
Expr operator/(double a, Expr b);

// ── comparisons (produce boolean values) ────────────────────────────────────
Expr operator<(Expr a, Expr b);
Expr operator<=(Expr a, Expr b);
Expr operator>(Expr a, Expr b);
Expr operator>=(Expr a, Expr b);
Expr eq(Expr a, Expr b);
Expr ne(Expr a, Expr b);

Expr operator<(Expr a, double b);
Expr operator<=(Expr a, double b);
Expr operator>(Expr a, double b);
Expr operator>=(Expr a, double b);

// ── named math helpers ──────────────────────────────────────────────────────
Expr exp(Expr x);
// Native softmax hot-path exponential (see ExprOp::FAST_EXP's doc comment):
// __expf-equivalent at a 32-bit compute width, the exact sdExp at 64-bit.
Expr fastExp(Expr x);
// CUDA's __expf primitive (ExprOp::FAST_EXP_APPROX); authors use fastExp.
Expr fastExpApprox(Expr x);
// exp(x) * 2^scale, one fused Cody-Waite exp (see ExprOp::EXP_SCALED's doc
// comment). `scale` must be an exact integer-valued constant.
Expr expScaled(Expr x, Expr scale);
Expr log(Expr x);
Expr expm1(Expr x);               // raw e^x - 1 primitive (see sdExpm1)
Expr log1p(Expr x);               // raw log(1 + x) primitive (see sdLog1p)
Expr sqrt(Expr x);
// The lane's square root with no rounding promise (ExprOp::SQRT_SEED); only
// exprComposition(SQRT) builds it. Authors use sqrt.
Expr sqrtSeed(Expr x);
Expr tanh(Expr x);
Expr sin(Expr x);
Expr cos(Expr x);
Expr erf(Expr x);
Expr abs(Expr x);
Expr floor(Expr x);
Expr ceil(Expr x);
Expr round(Expr x);
Expr storageRound(Expr x);
Expr pow(Expr base, Expr e);
Expr pow(Expr base, double e);
Expr min(Expr a, Expr b);
Expr max(Expr a, Expr b);
Expr min(Expr a, double b);
Expr max(Expr a, double b);

// ── logical / selection ─────────────────────────────────────────────────────
Expr logicalAnd(Expr a, Expr b);
Expr logicalOr(Expr a, Expr b);
Expr logicalNot(Expr a);
Expr select(Expr cond, Expr onTrue, Expr onFalse);
// Single-rounding fused multiply-add: a*b+c (ExprOp::FMA). Never decomposed
// into ADD(MUL) -- see ExprOp::FMA's doc comment.
Expr fma(Expr a, Expr b, Expr c);
// Native truthiness (static_cast<bool>(x)): one ExprOp::TRUTH node. The ONE
// spelling of a bool conversion in every program; a numeric comparison
// against zero stays ne(x, 0).
Expr truthy(Expr x);

// ── integral-only (INTEGRAL compute) ────────────────────────────────────────
Expr bitAnd(Expr a, Expr b);
Expr bitOr(Expr a, Expr b);
Expr bitXor(Expr a, Expr b);
Expr bitNot(Expr a);
Expr shiftLeft(Expr a, Expr n);
Expr shiftRight(Expr a, Expr n);
// High half of the unsigned widening product of a * b (see ExprOp::MUL_HI).
Expr mulHi(Expr a, Expr b);
// The 64-bit integer whose words are low's and high's low 32 bits (see ExprOp::WORDS_TO_64).
Expr wordsTo64(Expr low, Expr high);
// Bits 32..63 of a 64-bit integer, below 2^32 (see ExprOp::HIGH_WORD_64).
Expr highWord64(Expr x);
// Reinterprets a's bits in the opposite representation, no numeric
// conversion (see ExprOp::BITCAST).
Expr bitcast(Expr a);

// ── composite helpers (expand into primitive nodes) ─────────────────────────
// Native sd::math contracts (math/templatemath.h):
//   sdExp   = exp(clamp(x, -88, 88))                       (sd_exp)
//   sdExpm1 = expm1(clamp(x, -88, 88))                     (sd_expm1)
//   sdLog1p = x == -1 ? log(SD_EPSILON) : log1p(x)         (sd_log1p; the pole
//             is sd_log(0), which substitutes SD_EPSILON for the zero)
//   sdMax   = a > b ? a : b                                (sd_max)
//   sdMin   = a < b ? a : b                                (sd_min)
// MIN / MAX nodes are these same ternaries: every lane composes them
// (composeMinTernary / composeMaxTernary, KernelExprMath.cpp), so a NaN in
// either compare yields b and +-0 ties keep b, exactly as sd_min / sd_max.
Expr sdExp(Expr x);
Expr sdExpm1(Expr x);
Expr sdLog1p(Expr x);
Expr sdMax(Expr a, Expr b);
Expr sdMin(Expr a, Expr b);

// Structural recognizer for the sdMax/sdMin shape above: a SELECT node
// whose condition is CMP_GT (MAX) or CMP_LT (MIN) over exactly the same two
// operand indices as the SELECT's own onTrue/onFalse children, in the same
// order (select(a>b,a,b) / select(a<b,a,b)).
//
// MAX_SWAPPED is the third, deliberately separate shape: CMP_LT with the
// SELECT's onTrue/onFalse children in the REVERSED pairing relative to MIN
// -- select(a<b,b,a) rather than select(a<b,a,b). Ignoring NaN/signed-zero,
// "if a<b return b else a" picks the same ordered value canonical
// MAX = select(a>b,a,b) does, which is why it is named MAX_SWAPPED and not
// e.g. MIN_SWAPPED -- but its exact IEEE-754 edge behavior (which operand a
// NaN or a tie resolves to) is governed by the CMP_LT/reversed-pairing
// formula, not by MAX's own CMP_GT/direct-pairing formula, so the two are
// NOT interchangeable. This is the shape ADR-0141 Task A's reluEquation
// reaches (reluEquation(x, threshold) = select(x < threshold, threshold, x),
// KernelSpecBuiltinRegistration.h): threshold is cond.b/sel.b, x is
// cond.a/sel.c. A lane may map MAX_SWAPPED to a native op (e.g. oneDNN's
// Maximum with the threshold operand first, OneDnnGraphKernelExprLane.cpp)
// ONLY behind its own exactness proof for that native op and that operand
// order -- classifySelectCompareIdiom recognizing the shape proves nothing
// about any particular backend's primitive. In particular, MAX_SWAPPED must
// never be assumed bit-exact to the MAX idiom's own native mapping just
// because both are "a kind of max": prior analysis already established this build's
// native Maximum is not IEEE maximum, and a backend's MAX_SWAPPED mapping
// needs a probe as specific to MAX_SWAPPED's own operand order as MAX's own
// mapping needed for its.
//
// select(a>b,b,a) (MAX's own reversed pairing) has no registered idiom
// kind: nothing in this codebase reaches that shape today, and adding one
// speculatively would be exactly the kind of op-name-free-but-still-
// unproven generality this recognizer is designed to avoid. Add it, with
// its own comment and its own per-backend proof obligation, only when a
// real KernelSpec body reaches it.
//
// Matches purely by node op-code and operand-index identity, never by op
// name or KernelSpec identity, so any lane may use it to recognize a body
// that is bit-exact to a native primitive without depending on which named
// op produced that body (ADR-0141: "Lanes must never branch on ... op
// name; they see only the KernelSpec ExprGraph"). `graph` is the body to
// search; `selectIndex` is the candidate SELECT node's index (typically the
// body's root). Returns NONE, leaving xIndex/yIndex at -1, when
// `selectIndex` is out of range, is not SELECT, or its condition does not
// match any of these three exact shapes. Callers that also need the two
// operands to be plain top-level INPUT leaves (not a further composition)
// must check that themselves against `graph.nodes()[xIndex]` / `[yIndex]`.
//
// `walkComputeType` is the compute type of the lane walk that will emit the
// fold, UNKNOWN for a caller that only reads the structure (an epilogue or a
// fusion-hazard classification, which may look through the operands). A
// SELECT, its comparison or an operand scoped to another type
// (ExprNode::computeType) is a boundary the fold would skip, so it never
// matches. Scoped to the walk's own type it is no boundary: the comparison
// orders the same values either way and a pick rounds nothing. In that walk
// an operand's noContraction is kept by the operand's own statement, which
// still runs: the fold reads the operand's value and does not look through
// it. This is the shape describeFusedElementwiseChain builds
// (KernelSpecFusedMembers.cpp): every cloned member node is scoped to the
// member's compute type and each member's result is a noContraction
// STORAGE_ROUND, so relu inside a FLOAT32 chain is select(x<t,t,x) over
// FLOAT32-scoped nodes on a FLOAT32 walk.
enum class SelectCompareIdiom { NONE, MAX, MIN, MAX_SWAPPED };
SelectCompareIdiom classifySelectCompareIdiom(const ExprGraph& graph, int32_t selectIndex, int32_t& xIndex,
                                               int32_t& yIndex, DataType walkComputeType = DataType::UNKNOWN);

// sigmoid's own KernelSpec body (sigmoid(), just below: g->c(1.0) /
// (g->c(1.0) + sdExp(-x))) composes to a four-node tree with no single
// ExprOp primitive of its own -- ExprOp has no SIGMOID/LOGISTIC value.
// ACL, OpenVINO, oneDNN and MLX (and NNAPI) each have a native logistic op
// and need to recognize that exact composed shape -- DIV(CONST_F 1,
// ADD(CONST_F 1, EXP(NEG(x)))) -- to map onto it: the same kind of
// op-code/operand-identity structural match classifySelectCompareIdiom
// above makes for MIN/MAX, never by op name or KernelSpec row identity
// (ADR-0141: "Lanes must never branch on ... op name; they see only the
// KernelSpec ExprGraph"). `graph` is the body to search; `rootIndex` is the
// candidate DIV node's index (typically the body's root for a plain
// sigmoid MAP row). Returns NONE, leaving xIndex at -1, when `rootIndex`
// is out of range, is not this exact shape, or any composing node (the
// DIV, either CONST_F 1, the ADD, the EXP or the NEG) carries a
// precision/contraction annotation (computeType != UNKNOWN or noContraction)
// that would make a native logistic non-exact at that node. A caller that
// also needs x itself to be a plain top-level INPUT leaf (not a further
// composition) must check that separately against `graph.nodes()[xIndex]`.
enum class LogisticIdiom { NONE, SIGMOID };
LogisticIdiom classifyLogisticIdiom(const ExprGraph& graph, int32_t rootIndex, int32_t& xIndex);

Expr sigmoid(Expr x);              // 1 / (1 + sdExp(-x))
// x * sigmoid(beta * x). silu(x) is this at the fixed constant beta=1, kept as its own node shape
// (no multiply-by-beta) below since every existing caller (silu_and_mul, swish_mul, the "silu"
// declarable's own row) already classifies against that exact shape.
Expr swish(Expr x, Expr beta);
Expr silu(Expr x);                 // x * sigmoid(x)
Expr relu(Expr x);                 // x < 0 ? 0 : x (scalar::RELU, threshold 0)
// sd_softplus<T, T>: max(x, 0) + sdLog1p(sdExp(-|x|)), with the native
// storage-type rounding of each T-typed intermediate (identity for F32/F64).
Expr softplus(Expr x);
// sd_tanh<T, T>: the TANH node in the compute type, rounded to T.
Expr sdTanh(Expr x);
// Mish: x * sdTanh(softplus(x)).
Expr mish(Expr x);
Expr clamp(Expr x, Expr lo, Expr hi);
Expr clamp(Expr x, double lo, double hi);
// HardSigmoid (ops.h): sd_min(1, sd_max(0, 0.2 * x + 0.5)), each T-typed
// product/sum rounded to storage (identity for F32/F64).
Expr hardSigmoid(Expr x);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_KERNELEXPR_H
