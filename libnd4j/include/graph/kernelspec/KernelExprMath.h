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

#ifndef LIBND4J_KERNELSPEC_KERNELEXPRMATH_H
#define LIBND4J_KERNELSPEC_KERNELEXPRMATH_H

#include <array/DataType.h>
#include <graph/kernelspec/KernelExpr.h>
#include <math/KernelMathConstants.h>
#include <math/LogarithmCompositions.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

// The primitive suppliers of the KernelExpr meta emitter (ADR-0141 §7.3).
//
// A lane's ExprLaneTable gives every ExprOp one of three suppliers:
//   (a) the backend's own exact primitive (ExprLaneTable::map);
//   (b) a shared composition over other ExprOps, defined once below for every
//       lane that lacks the primitive (ExprLaneTable::compose);
//   (c) the native kernel (ExprLaneTable::supply): a slot whose body reaches
//       the op becomes a native slot region (graph/NativeSlotRegion.h) -- one
//       node of the backend's graph that runs the slot's own native op on the
//       graph's buffers, so the segment stays one backend graph.
//
// The math functions are named once, here: for each libm-backed ExprOp, the C
// math function native's platformmath p_* wrapper calls. The CPU MLIR lane
// declares and calls these names, NVRTC spells them in CUDA C, and Triton
// calls libdevice's __nv_ form of the same name (the function native CUDA
// kernels call). ExprOp::LOG is the raw logf: p_log's zero-to-SD_EPSILON
// guard belongs to the spec body's sd_log composite, not to the primitive.

namespace sd {
namespace kernelspec {

struct ExprMathFunction {
  const char* f32 = nullptr;  // C math function, float
  const char* f64 = nullptr;  // C math function, double
  int arity = 0;              // 0 when the op is not libm-backed
  explicit operator bool() const { return arity != 0; }
};

// The C math function behind `op`; arity 0 for an op that is not libm-backed
// (leaves, IEEE arithmetic and SQRT, comparisons, logic, bit ops).
const ExprMathFunction& exprMathFunction(ExprOp op);

// The shared composition of `op` over other ExprOps (b is unused for a unary
// op), or null when there is none. A composition may itself reach another
// op's own registered composition (e.g. erfTail's plain EXP node, or
// POLYGAMMA's DIGAMMA node): composeExprGraphToFixpoint, not a single
// composeExprGraph pass, is what a lane's walk actually expands a body
// through, and ExprLaneTable::seal() (via checkComposedExprCycles) proves
// that reach graph is cycle-free before the lane is ever used, so the
// fixpoint always terminates. `width` is the
// element bit width (8/16/32/64) of the invocation's compute type. MUL_HI
// splits its operands on the width's half-word boundary (composeMulHi);
// EXP, EXPM1, ERF, ERFC, TANH, SINH and COSH select their float or double
// polynomial from it. The remaining compositions (TRUNC, MIN, MAX -- native's
// position-asymmetric sd_min/sd_max ternaries -- ASINH, ACOSH, ATANH, ASIN,
// ACOS, ATAN2, REMAINDER and the gamma family) ignore it.
using ExprComposition = Expr (*)(ExprGraph& graph, Expr a, Expr b, int width);
ExprComposition exprComposition(ExprOp op);

// The ADR-0141 "Bounded-numerics admission" policy tolerance for
// exprComposition(op)'s own declared composition, in ULP against native's
// single-call result: 0.0 (bit-exact by construction) for every op whose
// composition is not one of the ADR-0141-designated policy-approximate set,
// nonzero only for those few. A tolerance a parity test applies, never an
// admission input: every composition runs. See
// exprCompositionApproximateUlpBound's own definition (KernelExprMath.cpp)
// for the declared values and their justification.
double exprCompositionApproximateUlpBound(ExprOp op);

// ADR-0196 Finding A: re-derives math/KernelMathConstants.h's pinned composeLogarithmDoubleFloat tables on this host
// and returns one line per defect (empty when they hold). It also runs the contraction canary (ADR-0196 P1 / P2): a
// multiply feeding an add through the leaf's own ScalarCompositionLane, at binary32 and binary64, on operands whose
// fused and unfused results differ; anything but the unfused result means this build contracts the fma-free leaf. kLogDoubleFloatInverse must equal the exact derivation (the
// subinterval centre's reciprocal rounded to 12 significant bits, exactly 1 for the subinterval holding 1);
// kLogDoubleFloatLogHi / LogLo must be binary32 values whose sum is -ln(1/c) to 2^-45 relative, with hi the binary32
// rounding of that sum (and -0.0 / +0.0 for the subinterval holding 1). The derivation uses only exact operations and
// the host log, whose error is far below that bound, so a different libm cannot raise a false defect.
// KernelSpecConsistency.cpp counts each line as a blocking catalog issue (KERNEL_MATH_CONSTANTS).
std::vector<std::string> logarithmTableSelfCheck();

// Complete fdlibm error-function graph for a native math-dialect consumer.
// Both complementary variants share the same central width-specific algorithm;
// lanes only interpret its primitive nodes with their arithmetic policy.
ExprGraph errorFunctionGraph(bool complementary, int width);
// Complete registered scalar composition; binary functions use INPUT0/INPUT1.
// Throws when there is no shared composition rather than emitting a lane recipe.
ExprGraph transcendentalFunctionGraph(ExprOp op, int width);

// The meaning `op` has under INTEGRAL compute, composed of ops with an integer
// meaning, or null when it has none or needs none. Not a lane's choice, unlike
// exprComposition: every integral walk expands it, so a lane's own statement
// for `op` only ever sees floats. FMOD is x - (x / y) * y over DIV's
// x / 0 = 0 and MIN / -1 = MIN, the native integer sd_fmod: x mod 0 = x and
// MIN mod -1 = 0.
ExprComposition exprIntegralComposition(ExprOp op);

// exprIntegralComposition, refined for a live lane's bound compute type
// `storage`: at INT32 / UINT32 / INT64 / UINT64 the float32-promoted function
// boundary clamps to `storage`; at BOOL (a STORAGE-compute row, never
// promoted) ADD / SUB / MUL / DIV / MIN / MAX / NEG / ABS take native's
// per-op bool narrowing (OR / != / AND / AND / AND / OR / identity /
// identity). Any other storage, including DataType::UNKNOWN, is
// exprIntegralComposition itself.
ExprComposition exprIntegralCompositionFor(ExprOp op, DataType storage);

// `graph`, rewritten for the promoted INT32 compute an INTEGRAL invocation at
// `storage` now runs under (KernelExprEmitter.cpp's integralPromotedCompute):
// INT8 / UINT8 / INT16 / UINT16 / BOOL -- the five storage types C++ integral
// promotion widens to signed `int` the moment a raw operator touches them.
// Mirrors native's own narrowing contract exactly:
//   - A raw-operator node (ADD / SUB / MUL / NEG / CMP_* / SELECT / AND / OR /
//     NOT / BIT_AND / BIT_OR / BIT_XOR / BIT_NOT / SHL / SHR) is untouched:
//     native itself leaves these un-narrowed until the op's own return, which
//     the row's existing output NARROW (MapTemplates.h) already performs --
//     exactly what computing it at the promoted INT32 width reproduces.
//   - A function-boundary node (ABS / MIN / MAX / DIV / FMOD / REMAINDER,
//     EXP / LOG / LOG1P / EXPM1 / SIN / COS / TAN / SQRT / TANH / SINH / COSH /
//     ASIN / ACOS / ATAN / ACOSH / ATANH / ERF / ERFC / POW / ATAN2, and
//     STORAGE_ROUND) mirrors a native call whose own parameters are
//     `storage`-typed (sd_abs<T,T> / sd_min<T,T,T> / sd_max<T,T,T> /
//     sd_quotient<T> / the integral FMOD / REMAINDER compositions /
//     platformmath.h's generic p_exp<T>, p_pow<T>, ... whose bodies compute
//     static_cast<T>(f(static_cast<float>(x))) -- exprIntegralComposition then
//     gives that inner node its float32 primitive): its
//     operands narrow to `storage` first (the implicit argument conversion
//     at that call), and its own result narrows again (the call's return),
//     reproducing e.g. sd_re<T>(templatemath.h)'s `sd_abs<T,T>(val1 - val2)`
//     narrowing the un-narrowed difference before ABS runs, and DIV's
//     MIN / -1 = MIN wraparound (only representable once the quotient is
//     narrowed back down to `storage`).
//   - A width-defined node (ROTL / ROTR / MUL_HI) is never left to run at the
//     promoted width -- its meaning depends on the exact bit width, not a
//     numerically narrow-equivalent result -- so it is fully expanded here at
//     `storage`'s own bit width (composeRotl / composeRotr / composeMulHi on
//     operands narrowed through the unsigned-only mask these primitives are
//     specified over, regardless of `storage`'s own signedness).
//   - FLOOR / CEIL / ROUND / RINT / TRUNC (the INTEGRAL identity) are
//     untouched: their exprIntegralComposition identity is width-invariant.
// Subsumes the old BOOL-only exprBoolComposition / composeBoolExprGraph (ADD
// then != 0 is BIT_OR, SUB then != 0 is BIT_XOR, MUL / MIN then != 0 is
// BIT_AND, NEG / ABS then != 0 is the identity -- exactly what that table
// hand-wrote) by narrowing to BOOL through SELECT(CMP_NE(x, 0), 1, 0)
// (composeTruth's own != 0 rule, never a low-bit truncation) instead of a
// two's-complement mask. `storage` outside the five promoted types returns
// `graph` unchanged.
ExprGraph composeIntegralPromotionGraph(const ExprGraph& graph, DataType storage);

// composeIntegralPromotionGraph's own rewrite, except every function-boundary
// op (EXP/LOG/POW/ATAN2/...) narrows its float32-scoped result straight to
// the row's promoted compute width (integralPromotedComputeType(storage))
// instead of through `storage` first. For a row whose native formula is
// ops.h's BinaryComputeType<X,Y,Z> = AggregateType<promote_type3<X,Y,Z>>::type
// (Axpy, LogPoissonLoss, LogPoissonLossFull -- KernelComputeType::INTEGRAL_AGGREGATE),
// the function-boundary call's own native template argument already is that
// wide type, never Z, so clamping through Z first (as INTEGRAL's own rewrite
// does, correct for a row like a POW-based one whose native primitive really
// does saturate through storage) would narrow and discard range the row's
// own body only narrows back once, at its own trailing storageRound().
// Every other op composes identically to composeIntegralPromotionGraph
// (reuses exprIntegralPromotionCompositionAt<Storage> for everything outside
// the function-boundary family); `storage` outside the five promoted types
// returns `graph` unchanged, same as composeIntegralPromotionGraph.
ExprGraph composeIntegralAggregatePromotionGraph(const ExprGraph& graph, DataType storage);

// Whether integer-only `op` has a meaning under a float compute type: BIT_AND /
// BIT_OR / BIT_XOR, the ops native runs on float storage only through the
// legacy LogicalAnd / LogicalOr / LogicalXor functors (ops.h bitwiseOperand).
bool exprOpHasFloatBitwiseMeaning(ExprOp op);

// `graph`, rewritten for an invocation over float `storage` (HALF / BFLOAT16 /
// FLOAT32 / DOUBLE) computing in its NATIVE_FLOAT type (DOUBLE for DOUBLE,
// FLOAT32 otherwise): every BIT_AND / BIT_OR / BIT_XOR becomes native's
// static_cast<Z>(bitwiseOperand(x) OP bitwiseOperand(y)) -- each operand
// leaves the float walk through CONVERT(INT32) (SATURATING_FLOAT_TO_INT, which
// is ops.h saturatedInt: NaN -> 0, truncated, saturated to int's range), the op
// runs in an INT32-scoped node, and the int result returns through
// CONVERT(storage) (float16's / bfloat16's own conversion from int) and, for a
// 16-bit storage, CONVERT(compute). Any other storage returns `graph` unchanged.
ExprGraph composeFloatBitwiseOperandGraph(const ExprGraph& graph, DataType storage);

// A storage-typed constant: STORAGE_ROUND(CONST_F c), the body's form of
// native's static_cast<T>(c) (platformmath.h p_log's static_cast<T>(SD_EPSILON),
// ops.h's static_cast<X>(0.5f)). At integer/bool `storage` it is that cast's
// value -- c truncated toward zero, or c's truth for BOOL -- never the raw c,
// which no integer type need hold. hasStorageCastConstant says whether `graph`
// has one at `storage` (always false at float storage, where STORAGE_ROUND
// stays the lane's own rounding); foldStorageCastConstants returns `graph`
// with each replaced by the CONST_F of its cast value (`graph` itself when
// there is none). KernelSpec::validate() admits a fold only where the
// truncation is representable in the storage type.
bool hasStorageCastConstant(const ExprGraph& graph, DataType storage);
ExprGraph foldStorageCastConstants(const ExprGraph& graph, DataType storage);

// `graph` run with its functor's storage type T equal to the walk's compute
// type: a legacy scalar op's widened (bool/integer x, DOUBLE scalar) tuple
// (WidenedScalarSignature.h, ADR-0140), which native executes as the functor
// at T = DOUBLE over x converted to DOUBLE, assigning the result to z once
// (LegacyScalarOp.cpp execScalarInType). Rounding to T is the identity there,
// so every STORAGE_ROUND(a) becomes a; `graph` itself when it has none.
ExprGraph elideStorageRounds(const ExprGraph& graph);

// `graph` for a staged float output (StagedFloatOutputSignature.h): native
// computes in `compute`, stores the value type T = `value` into a dense
// staging buffer and assigns that buffer into the caller's output of another
// float type. Every STORAGE_ROUND(a) -- native's static_cast<T> -- becomes
// CONVERT(CONVERT(a, value), its scope's type) instead of rounding to the
// walk's output storage, and every stored output x becomes
// CONVERT(CONVERT(x, value), compute), the T stage the store then converts
// from. A BOUNDED_LOOP body's outputs (carried values, the continue flag) are
// not stored, so only its STORAGE_ROUNDs are rewritten.
ExprGraph stagedFloatOutputGraph(const ExprGraph& graph, DataType value, DataType compute);
// Rebind only the authored storage rounds; a MAP applies each FP8-carried
// output's own staging dtype at its store, after any output reduction.
ExprGraph bindStorageRounds(const ExprGraph& graph, DataType value, DataType compute);

// Determinate-underflow widening (ADR 0177), for a device whose arithmetic
// flushes FLOAT32 subnormals (FloatEnvironment::arithmeticPreservesSubnormals
// false) yet converts FLOAT32 <-> DOUBLE exactly (conversionsPreserveSubnormals)
// and has DOUBLE arithmetic. A FLOAT32-scoped node whose value range EXCLUDES
// zero but reaches below FLOAT32's smallest normal -- sdExp's clamped
// e^[-88, 88], the sigmoid 1 / (1 + sdExp(-k x)) -- is a subnormal native
// keeps and such a device turns into a zero native never produces, which any
// later multiply (x * sigmoid) or an infinite operand (-inf * 0 = NaN)
// carries into the output. Those nodes and every node downstream of them
// evaluate in DOUBLE, where the same values are normal, each rounded back
// into its own scope type after evaluation (native's per-node rounding; the
// f64 -> f32 conversion keeps every subnormal), so the result is native's.
// Ranges come from a closed-interval walk over the body: inputs and
// parameters span every value, constants are points, and a SELECT over an
// ordered compare against a known point restricts that operand on each arm
// (the clamp). A node whose range includes zero (a product of two unbounded
// inputs) is not a determinate underflow and stays FLOAT32. A body holding a
// BOUNDED_LOOP or INPUT_GATHER, a cone reaching an op with no DOUBLE form
// here, or a walk past its step budget keeps `graph` unchanged.
ExprGraph widenDeterminateUnderflowGraph(const ExprGraph& graph, DataType compute, DataType valueStorage);

// Whether `graph` (or a loop body it holds) has a compute-typed constant
// (ExprNode::computeCastConst): native's static_cast<ComputeT>(c).
bool hasComputeCastConstant(const ExprGraph& graph);

// `graph` with each compute-typed constant replaced by its value in the integral
// or bool compute type `compute`: truncation, or the value's truth for BOOL. A
// floating `compute` holds the literal as is, so `graph` itself is returned.
ExprGraph foldComputeCastConstants(const ExprGraph& graph, DataType compute);

// Native MatchCondition / MatchConditionBool predicate, shared by map and
// index/count folds. `mode` is the already-normalized integer condition code.
Expr matchConditionEquation(Expr x, Expr compare, Expr eps, Expr mode);

// `graph` with every node whose op is set in `composed` (indexed by ExprOp
// ordinal) replaced by its composition, and, when `integral`, every node with
// an exprIntegralComposition replaced by that; outputs map to the same values.
// A node's explicit computeType selects its composition width; `width` is
// the default for nodes without that precision policy. Callers that have no
// live Lane (ExprLaneTable::suppliedReach) pass
// a fixed canonical width because every current composition's reached op
// set is width-invariant (ExprLaneTable::seal's per-width probe proves this).
// `storage` is the live lane's own bound compute type when `integral` is true
// and one is known (KernelExprEmitter.h's ExprLaneTable::composedBody): at a
// storage width C++ itself does not promote (INT32/UINT32/INT64/UINT64), it
// selects the storage-aware integral meaning table that clamps the
// float32-promoted function-boundary family (EXP/LOG/POW/...) to `storage`
// instead of leaving that family's scope-exit an unclamped raw conversion.
// DataType::UNKNOWN (the default) keeps the prior storage-agnostic table,
// correct for every narrow-storage body (already rewritten by
// composeIntegralPromotionGraph before any lane walks it) and every
// structural probe with no live Lane.
//
// `composedAtNode`/`composedAtContext` (both defaulted; every existing caller
// keeps its exact prior behavior): a per-NODE composition decision consulted
// IN ADDITION to the flat `composed` mask, with the node's own declared
// compute type (`node.computeType`, UNKNOWN when the author left it unset --
// the invocation `width` then stands in, mapped 64->DOUBLE / 32->FLOAT32 /
// 16->HALF / else no compose) and the invocation width. This is the
// dtype-keyed compose route (ExprLaneTable::composeAtCompute, U4 unit 2): an
// op the lane maps to its own vendor statement at narrow compute must still
// expand through the shared composition at binary64, per node -- "a wide
// reflection embedded in a narrow row must compose as binary64" holds for
// either mask. The whole-slot top-level-output exemption the flat path
// applies through wholeSlotMask() is the CALLER's job here (the context owns
// it); a null pointer (the default everywhere) is the flat-mask behavior.
using ComposedAtNode = bool (*)(void* composedAtContext, ExprOp op, DataType nodeCompute, int width);

ExprGraph composeExprGraph(const ExprGraph& graph, const std::vector<uint8_t>& composed, int width, bool integral,
                           DataType storage = DataType::UNKNOWN, ComposedAtNode composedAtNode = nullptr,
                           void* composedAtContext = nullptr);

// composeExprGraph, repeated to a fixpoint: a composition may itself emit a
// token this SAME composed-set also composes (e.g. ERF's erfTail emitting a
// plain EXP node on a lane that composes both ERF and EXP), so one pass is
// not always enough -- composeExprGraph only expands nodes present in its
// INPUT graph; it never re-walks a node a composition call just appended to
// its output. Repeats composeExprGraph on its own output until no remaining
// node's op is still set in `composed` (or, under `integral`, still has an
// exprIntegralComposition), capped at a small fixed number of passes.
// ExprLaneTable::seal()'s own cycle check (checkComposedExprCycles below)
// proves a sealed lane's compose graph is a DAG, so this always reaches a
// fixpoint well inside the cap; the cap is a defensive backstop, never
// expected to bind in practice. `storage`: composeExprGraph's own doc comment
// above.
ExprGraph composeExprGraphToFixpoint(const ExprGraph& graph, const std::vector<uint8_t>& composed, int width,
                                      bool integral, DataType storage = DataType::UNKNOWN,
                                      ComposedAtNode composedAtNode = nullptr, void* composedAtContext = nullptr);

// ExprLaneTable::seal()'s exhaustiveness/cycle check, factored out as a free
// function (no live Lane needed -- it only reasons about ExprOp ordinals and
// the lane's own composed/unsafe-leaf declarations) so the template-heavy
// seal() in KernelExprEmitter.h stays a thin caller. `composed` is 1 at every
// ExprOp ordinal the lane composes (ExprLaneTable::composition_). `unsafeLeaf`
// is 1 at every ordinal the lane either rejects outright or supplies WITHOUT
// also composing it -- a leaf that is legal only as a whole-slot native
// region, never as a node reached mid-graph. Probes every composed op's own
// one-level exprComposition reach at every width (seal()'s existing per-width
// probe, unchanged) and:
//   (a) fails immediately, naming the edge, when a composed op reaches an
//       unsafe leaf -- the one case composeExprGraphToFixpoint can never
//       repair, because there is nothing further to expand it into;
//   (b) otherwise DFS-detects a real cycle among composed ops (A reaches B,
//       B reaches A, or a longer cycle), naming the cycle -- the one case
//       composeExprGraphToFixpoint cannot terminate on.
// An op that is BOTH composed and supplied (e.g. a lane whose only native
// primitive for `op` is a whole-slot kernel, declaring `.supply(op)` for that
// and `.compose(op)` so a NESTED occurrence -- introduced by expanding some
// other composed op -- still has somewhere to go) is a safe, ordinary node of
// the compose graph here, not a leaf: composeExprGraphToFixpoint always
// expands it, so it is never reached unexpanded by the walk.
// `reach` is the lane's own one-level reach of each op (by ordinal), from
// ExprLaneTable::laneReachOf: every op in the op's composition, minus the
// compare nodes the lane's mapped idioms fold away.
// Returns "" when the lane's compose graph is a safe, cycle-free DAG whose
// every leaf is mapped, supplied-without-nesting, or composed.
std::string checkComposedExprCycles(const std::vector<uint8_t>& composed, const std::vector<uint8_t>& unsafeLeaf,
                                     const std::vector<std::vector<ExprOp>>& reach, const char* laneName);

// reproducible_math.h's fastExp<AccT> (helpers/reproducible_math.h): a
// deliberately DIFFERENT exp from exprComposition(ExprOp::EXP)'s
// composeExpCodyWaite, kept as its own standalone composition (not reachable
// through exprComposition -- that slot is already Cody-Waite) because two
// independent backends computing fastExp must produce bit-identical
// results (the reproducibility contract gated_delta_rule's native kernels
// need fastExp for), not merely "close". A lane that needs fastExp calls
// this directly: build a tiny one-input ExprGraph, setRoot() it the same
// way VulkanF64Math.cpp's expF64 bridges composeExpCodyWaite, then
// interpret with the generic MLIR bridge (KernelExprMlirEmitter.h) -- this
// only needs SELECT/comparisons (no hook), TRUNC, FLOOR and DIV (policy
// hooks every such lane already wires for composeExpCodyWaite/erf). `b` is
// unused (unary); `width` 64 selects the double-precision (degree 18)
// polynomial, anything below 64 selects float (degree 9) -- fastExp's own
// clamp ([-88, 88]) and exponent range (|k| <= 127) are the same at both
// widths, unlike composeExpCodyWaite's width-specific bounds.
Expr composeFastExpReproducible(ExprGraph& graph, Expr a, Expr b, int width);

// exp(x + lo) * 2^extraScale, single-precision-or-wider Cody-Waite exp with
// the two features exprComposition(ExprOp::EXP)'s plain composeExpCodyWaite
// deliberately does not take: `lo` is a tail far below ulp(x) added to the
// reduced argument before the Taylor kernel runs, so a caller holding its
// argument as an unevaluated double-float sum (pow, the (float)M_E base
// SwishDerivative raises) keeps its bits; `extraScale` (0 or -1 in every
// known caller) shifts the integer exponent by one extra power of two
// before the final k1/k2 split, halving the result before it can overflow
// (sinh/cosh, which stay finite up to ln(2 * FLT_MAX)). Not reachable
// through exprComposition -- a lane bridges this directly the same way
// VulkanF64Math.cpp's expF64 bridges composeExpCodyWaite: build a tiny
// ExprGraph, setRoot() it, interpret with the generic MLIR bridge
// (KernelExprMlirEmitter.h; only SELECT/comparisons, TRUNC/RINT, FLOOR and
// DIV policy hooks are needed, the same ones composeExpCodyWaite/erf
// already wire). `lo` may be a default-constructed/invalid Expr() for "no
// tail" -- see Expr::valid()'s doc comment in KernelExpr.h for why that
// handle state is safe to pass around unused.
Expr composeExpWithTailAndScale(ExprGraph& g, Expr x, Expr lo, int width, int extraScale);

// The ln2 hi/lo splits (width 64: fdlibm e_exp.c / e_log.c; width 32: musl
// logf's 12-bit head) live once in math/KernelMathConstants.h, where the
// native log2/log10 leaf (math/LogarithmCompositions.h, ADR-0196) reads them
// too. Every binary64 / binary32 Cody-Waite-style reduction here and in
// KernelExprMath.cpp (expCore, the EXPM1 composition, composeLogarithmKernel)
// names these. kLog2EF64 is 1/ln2, used to round an exponent's reduction
// k = rint(x * kLog2EF64).
using math::kernel::kLn2HiF32;
using math::kernel::kLn2HiF64;
using math::kernel::kLn2LoF32;
using math::kernel::kLn2LoF64;
constexpr double kLog2EF64 = static_cast<double>(math::kernel::kLog2E);

// Full-precision (unsplit) ln2, the correctly-rounded double nearest
// ln(2): used where a single additive ln2 term is enough precision (the
// large-|x| asinh/acosh branches' "+ ln2" offset), as opposed to the
// Cody-Waite-reduction contexts above that need the hi/lo split so k *
// kLn2HiF64 stays exact. Declared once here so the shared asinh/acosh
// compositions reference the same named value instead of retyping its digits.
constexpr double kLn2F64 = static_cast<double>(math::kernel::kLn2);

// e_exp.c's degree-13 binary64 Taylor tail, ascending (1/2!, 1/3!, ...,
// 1/13!), read by expCore's wide branch (KernelExprMath.cpp), the one exp
// algorithm: pow's double-double argument reaches it through
// composeExpWithTailAndScale's tail.
constexpr double kTaylor13[12] = {0.5,
                                  1.0 / 6.0,
                                  1.0 / 24.0,
                                  1.0 / 120.0,
                                  1.0 / 720.0,
                                  1.0 / 5040.0,
                                  1.0 / 40320.0,
                                  1.0 / 362880.0,
                                  1.0 / 3628800.0,
                                  1.0 / 39916800.0,
                                  1.0 / 479001600.0,
                                  1.0 / 6227020800.0};

// fdlibm k_sin.c S1 .. S6 and k_cos.c C1 .. C6 (the binary64 minimax
// polynomials for sin/cos on |r| <= pi/4), read only by
// composeSinCosKernels below, the one sin/cos kernel pair
// every lane's composeSinCos expands at its own width. kSinPolynomial
// and kCosPolynomial are highest-degree-first, matching fdlibm's own S6..S2
// / C6..C1 ordering; kSinS1 is sin's lowest-degree term, kept separate
// because fdlibm folds it into the Horner seed rather than the array.
constexpr double kSinS1 = -1.66666666666666324348e-01;
constexpr double kSinPolynomial[5] = {1.58969099521155010221e-10, -2.50507602534068634195e-08,
                                       2.75573137070700676789e-06, -1.98412698298579493134e-04,
                                       8.33333333332248946124e-03};
constexpr double kCosPolynomial[6] = {-1.13596475577881948265e-11, 2.08757232129817482790e-09,
                                       -2.75573143513906633035e-07, 2.48015872894767294178e-05,
                                       -1.38888888888741095749e-03, 4.16666666666666019037e-02};

// pi, the double nearest it (M_PI); kPiF64 * 0.25 is exactly the double
// nearest pi/4.
constexpr double kPiF64 = math::kernel::kPi;

// The fraction bits of 2/pi, 1152 of them as 36 big-endian 32-bit words:
// 2/pi = sum_k kTwoOverPiFraction32[k] 2^(-32(k + 1)). That is enough bits
// for a Payne-Hanek reduction of every binary64 exponent. Every lane's
// sin/cos reduction reads its word layout through twoOverPiBits.
constexpr uint32_t kTwoOverPiFraction32[36] = {
    0xA2F9836Eu, 0x4E441529u, 0xFC2757D1u, 0xF534DDC0u, 0xDB629599u, 0x3C439041u, 0xFE5163ABu, 0xDEBBC561u, 0xB7246E3Au,
    0x424DD2E0u, 0x06492EEAu, 0x09D1921Cu, 0xFE1DEB1Cu, 0xB129A73Eu, 0xE88235F5u, 0x2EBB4484u, 0xE99C7026u, 0xB45F7E41u,
    0x3991D639u, 0x835339F4u, 0x9C845F8Bu, 0xBDF9283Bu, 0x1FF897FFu, 0xDE05980Fu, 0xEF2F118Bu, 0x5A0A6D1Fu, 0x6D367ECFu,
    0x27CB09B7u, 0x4F463F66u, 0x9E5FEA2Du, 0x7527BAC7u, 0xEBE5F17Bu, 0x3D0739F7u, 0x8A5292EAu, 0x6BFB5FB1u, 0x1F8D5D08u};
constexpr int kTwoOverPiFractionBits = 32 * 36;

// Fraction bits [position, position + width) of 2/pi as an integer, most
// significant first, for 0 < width <= 64. Positions before the binary point
// (negative) read zero, because 2/pi < 1. Positions past the table also
// read zero.
constexpr uint64_t twoOverPiBits(int position, int width) {
  uint64_t bits = 0;
  for (int bit = 0; bit < width; ++bit) {
    const int at = position + bit;
    const uint64_t value =
        (at < 0 || at >= kTwoOverPiFractionBits) ? 0u : (kTwoOverPiFraction32[at / 32] >> (31 - at % 32)) & 1u;
    bits = (bits << 1) | value;
  }
  return bits;
}

// Knuth TwoSum (a + b == sum + error exactly, returned as an ExactPair) and
// the CoefficientTable overload of horner are defined once in
// math/LogarithmCompositions.h, which the native log2/log10 leaf shares
// (ADR-0196).
using math::kernel::ExactPair;
using math::kernel::horner;
using math::kernel::twoSum;

// ((c[0] x + c[1]) x + c[2]) ... + c[N-1] through m.fma, so each lane keeps
// its own multiply-add rounding contract.
template <typename Lane, typename Value, size_t N>
Value horner(Lane& m, Value x, const double (&highestFirst)[N]) {
  Value p = m.c(highestFirst[0]);
  for (size_t i = 1; i < N; ++i) p = m.fma(p, x, m.c(highestFirst[i]));
  return p;
}

// Integer limbs and floating expansions cannot currently coexist in an ExprGraph
// (BIT_* are integral-only). Keep that part of transcendental composition here,
// as a primitive-parametric template, rather than embedding an algorithm in a
// lane. Lane maps only IEEE bitcasts, integer/float arithmetic and predicates.
// width is the IEEE compute width (32 or 64), not the storage width.
template <typename Value>
struct TrigReduction {
  Value hi, lo, n;
};

// Payne-Hanek over one four-limb window of the SAME 1152-bit 2/pi table.
// t is finite, positive, >= pi/4; callers sanitize inactive lanes before this
// function so no speculative shift or conversion sees NaN/Inf. The product is
// exact modulo four quadrants, with two fraction limbs carried through rounding.
// F32's final integer multiply rounds the reduced argument once (no f64 needed);
// F64 keeps two 53-bit slices and the fused product residual for fdlibm kernels.
// i{eq,ult,slt} compare unsigned/signed bit patterns; all shifts are < width.
template <typename Lane, typename Value>
TrigReduction<Value> composePayneHanek(Lane& m, Value t, int width) {
  // Private limb primitive, not another public semantic composition. Its
  // half-word products cannot overflow and work on an i32-only GPU too.
  auto multiplyWide = [&](Value x, Value y) -> std::pair<Value, Value> {
    const int half = width / 2;
    const Value shift = m.ci(half), mask = m.cu((uint64_t{1} << half) - 1);
    const Value x0 = m.iand(x, mask), x1 = m.ishru(x, shift);
    const Value y0 = m.iand(y, mask), y1 = m.ishru(y, shift);
    const Value p00 = m.imul(x0, y0), p01 = m.imul(x0, y1);
    const Value p10 = m.imul(x1, y0), p11 = m.imul(x1, y1);
    const Value middle = m.iadd(m.iadd(m.ishru(p00, shift), m.iand(p01, mask)), m.iand(p10, mask));
    const Value lo = m.ior(m.ishl(middle, shift), m.iand(p00, mask));
    const Value hi = m.iadd(m.iadd(p11, m.ishru(p01, shift)),
                           m.iadd(m.ishru(p10, shift), m.ishru(middle, shift)));
    return {hi, lo};
  };
  const int mantissaBits = width == 64 ? 52 : 23;
  const int bias = width == 64 ? 1023 : 127;
  const int logWidth = width == 64 ? 6 : 5;
  const Value zero = m.ci(0), one = m.ci(1), bits = m.bits(t);
  const Value e = m.isub(m.iand(m.ishru(bits, m.ci(mantissaBits)), m.ci(2 * bias + 1)), m.ci(bias + 1));
  const Value significand = m.ior(m.ishl(bits, m.ci(width - 1 - mantissaBits)), m.cu(uint64_t{1} << (width - 1)));
  const Value j = m.ishr(e, m.ci(logWidth)), s = m.iand(e, m.ci(width - 1));
  auto word = [&](Value k) {
    Value v = zero;
    // No word after index 6 can affect a binary32 result. F64 uses all 18.
    const int words = width == 64 ? kTwoOverPiFractionBits / width : 7;
    for (int index = 0; index < words; ++index)
      v = m.select(m.ieq(k, m.ci(index)), m.cu(twoOverPiBits(width * index, width)), v);
    return v;
  };
  Value res[5] = {zero, zero, zero, zero, zero};
  Value carry = zero;
  for (int window = 3; window >= 0; --window) {
    const auto product = multiplyWide(significand, word(m.iadd(j, m.ci(window - 1))));
    const Value sum = m.iadd(product.second, carry);
    res[window + 1] = sum;
    carry = m.iadd(product.first, m.select(m.iult(sum, product.second), one, zero));
  }
  res[0] = carry;
  const Value sZero = m.ieq(s, zero), back = m.iand(m.isub(m.ci(width), s), m.ci(width - 1));
  const Value hi = m.select(sZero, res[1], m.ior(m.ishl(res[1], s), m.ishru(res[2], back)));
  const Value lo = m.select(sZero, res[2], m.ior(m.ishl(res[2], s), m.ishru(res[3], back)));
  Value n = m.ishru(hi, m.ci(width - 2));
  Value fh = m.ior(m.ishl(hi, m.ci(2)), m.ishru(lo, m.ci(width - 2)));
  Value fl = m.ishl(lo, m.ci(2));
  const Value roundUp = m.islt(fh, zero);
  n = m.iadd(n, m.select(roundUp, one, zero));
  const Value negLo = m.isub(zero, fl);
  const Value negHi = m.iadd(m.ixor(fh, m.ci(-1)), m.select(m.ieq(fl, zero), one, zero));
  fh = m.select(roundUp, negHi, fh);
  fl = m.select(roundUp, negLo, fl);
  const Value hiZero = m.ieq(fh, zero);
  fh = m.select(hiZero, fl, fh);
  fl = m.select(hiZero, zero, fl);
  Value scale = m.select(hiZero, m.ci(width), zero);
  if (width == 32) {
    // Exactly the former binary32 leading-bit extraction: a rounded UIToFP
    // can overestimate by one, so correct against the original integer.
    Value lead = m.isub(m.ishru(m.bits(m.toUnsignedFloat(fh)), m.ci(23)), m.ci(127));
    lead = m.select(m.islt(m.ci(31), lead), m.ci(31), lead);
    lead = m.select(m.islt(lead, zero), zero, lead);
    lead = m.select(m.ieq(m.ishru(fh, lead), zero), m.isub(lead, one), lead);
    lead = m.select(m.islt(lead, zero), zero, lead);
    const Value shift = m.isub(m.ci(31), lead);
    const Value normalized = m.ior(m.ishl(fh, shift),
        m.select(m.ieq(shift, zero), zero, m.ishru(fl, m.iand(m.isub(m.ci(32), shift), m.ci(31)))));
    const Value product = multiplyWide(normalized, m.cu(0xC90FDAA2u)).first;
    const Value power = m.fromBits(m.ishl(m.isub(m.isub(m.ci(96), shift), scale), m.ci(23)));
    const Value magnitude = m.mul(m.toUnsignedFloat(product), power);
    return {m.select(roundUp, m.neg(magnitude), magnitude), m.c(0.0), n};
  }
  for (int step = width / 2; step != 0; step /= 2) {
    const Value clear = m.ieq(m.ishru(fh, m.ci(width - step)), zero);
    fh = m.select(clear, m.ior(m.ishl(fh, m.ci(step)), m.ishru(fl, m.ci(width - step))), fh);
    fl = m.select(clear, m.ishl(fl, m.ci(step)), fl);
    scale = m.select(clear, m.iadd(scale, m.ci(step)), scale);
  }
  auto power = [&](Value exponent) {
    return m.fromBits(m.ishl(m.iadd(exponent, m.ci(1023)), m.ci(52)));
  };
  const Value fa = m.mul(m.toUnsignedFloat(m.ishru(fh, m.ci(11))), power(m.isub(m.ci(-53), scale)));
  const Value fb = m.mul(m.toUnsignedFloat(m.ior(m.ishl(m.iand(fh, m.ci(0x7ff)), m.ci(42)), m.ishru(fl, m.ci(22)))),
                         power(m.isub(m.ci(-106), scale)));
  const Value ph = m.mul(fa, m.c(0x1.921fb54442d18p0));
  const Value pe = m.fma(fa, m.c(0x1.921fb54442d18p0), m.neg(ph));
  const Value pl = m.add(pe, m.add(m.mul(fa, m.c(0x1.1a62633145c07p-54)), m.mul(fb, m.c(0x1.921fb54442d18p0))));
  const Value yh = m.add(ph, pl), yl = m.sub(pl, m.sub(yh, ph));
  return {m.select(roundUp, m.neg(yh), yh), m.select(roundUp, m.neg(yl), yl), n};
}

// fdlibm's kernels on |x + y| <= pi/4, as {sin, cos}. `y` is the reduction's
// tail; a reduction that rounds once (binary32 Payne-Hanek, the integer-free
// Cody-Waite) has none. sin is __kernel_sin(x, y, iy), taking the iy = 0 form
// without a tail. cos is FreeBSD k_cos.c: w = 1 - z/2, and (1 - w) - z/2
// recovers w's rounding error exactly, so no integer high-word split (the
// older fdlibm qx form) is needed and every width shares one kernel. Horner
// runs through m.fma, so each lane keeps its own multiply-add rounding
// contract.
template <typename Lane, typename Value>
std::pair<Value, Value> composeSinCosKernels(Lane& m, Value x, const Value* y) {
  const Value z = m.mul(x, x), v = m.mul(z, x);
  Value rs = m.c(kSinPolynomial[0]);
  for (int i = 1; i < 5; ++i) rs = m.fma(rs, z, m.c(kSinPolynomial[i]));
  const Value sine =
      y ? m.sub(x, m.sub(m.sub(m.mul(z, m.sub(m.mul(m.c(0.5), *y), m.mul(v, rs))), *y), m.mul(v, m.c(kSinS1))))
        : m.add(x, m.mul(v, m.add(m.c(kSinS1), m.mul(z, rs))));
  Value rc = m.c(kCosPolynomial[0]);
  for (int i = 1; i < 6; ++i) rc = m.fma(rc, z, m.c(kCosPolynomial[i]));
  Value tail = m.mul(z, m.mul(z, rc));
  if (y) tail = m.sub(tail, m.mul(x, *y));
  const Value hz = m.mul(m.c(0.5), z), w = m.sub(m.c(1.0), hz);
  return {sine, m.add(w, m.add(m.sub(m.sub(m.c(1.0), w), hz), tail))};
}

// fdlibm e_rem_pio2.c's medium path for binary64 t = |x| < 2^20 pi/2: n
// rounded, then pi/2's 33-bit parts (n pio2_k is exact for n < 2^20) with the
// rounding of each subtraction carried, about 2^-132 absolute -- enough for
// the closest approach of any such t to a multiple of pi/2. No fused FMA.
template <typename Lane, typename Value>
TrigReduction<Value> composeCodyWaiteMedium(Lane& m, Value t) {
  const double* parts = math::kernel::kPiOverTwoParts;
  const Value fn = m.floor(m.add(m.mul(t, m.c(math::kernel::kTwoOverPi)), m.c(0.5)));
  // exact: fn pio2_1 has at most 53 bits and lies within a factor 2 of t
  const Value r = m.sub(t, m.mul(fn, m.c(parts[0])));
  const auto first = twoSum(m, r, m.neg(m.mul(fn, m.c(parts[1]))));
  const auto second = twoSum(m, first.first, m.neg(m.mul(fn, m.c(parts[2]))));
  const Value tail = m.sub(m.add(first.second, second.second), m.mul(fn, m.c(parts[3])));
  const Value hi = m.add(second.first, tail);
  return {hi, m.add(m.sub(second.first, hi), tail), m.toInt(fn)};
}

// sin(x) and cos(x) of every binary32/binary64 argument, ~1 ulp, from one
// reduction of |x|. Below the near bound the reduction needs no table
// (binary32: |x| < pi/4 is its own argument; binary64: composeCodyWaiteMedium
// below 2^20 pi/2); the rest goes through composePayneHanek on a sanitized
// argument. m.branch(p, near, far) is the lane's control-flow primitive:
// selects over both sides, or a real branch so ordinary arguments never run
// the table reduction. Quadrant n mod 4 picks the kernel and its sign; sin is
// odd, so it takes x's sign bit (restoring -0), and keeps the bits of
// |x| < 2^-27 (fdlibm's tiny branch: subnormals exact on a flushing device).
// +-inf and NaN give NaN.
template <int Width, typename Lane, typename Value>
std::pair<Value, Value> composeSinCos(Lane& m, Value x) {
  static_assert(Width == 32 || Width == 64, "IEEE compute width");
  constexpr bool wide = Width == 64;
  const Value zero = m.ci(0), one = m.ci(1), two = m.ci(2);
  const Value magnitude = m.iand(m.bits(x), m.cu(wide ? 0x7FFFFFFFFFFFFFFFull : 0x7FFFFFFFu));
  const Value t = m.fromBits(magnitude);
  const Value finite = m.iult(magnitude, m.cu(wide ? 0x7FF0000000000000ull : 0x7F800000u));
  // Not named `near`: the Windows SDK defines `near` and `far` as empty macros (minwindef.h).
  const Value isNear = m.iult(magnitude, m.cu(wide ? 0x413921FC00000000ull : 0x3F490FDBu));
  const Value farArgument = m.select(isNear, m.c(1.0), m.select(finite, t, m.c(1.0)));
  const TrigReduction<Value> reduced = m.branch(
      isNear,
      [&]() -> TrigReduction<Value> {
        if constexpr (wide) return composeCodyWaiteMedium(m, t);
        else return {t, m.c(0.0), zero};
      },
      [&]() -> TrigReduction<Value> { return composePayneHanek(m, farArgument, Width); });
  const Value* tail = wide ? &reduced.lo : nullptr;
  const auto kernels = composeSinCosKernels(m, reduced.hi, tail);
  const Value s = kernels.first, c = kernels.second;
  const Value n = reduced.n;
  // sin: s, c, -s, -c by quadrant; cos: c, -s, -c, s.
  const Value even = m.ieq(m.iand(n, one), zero);
  const Value sinBase = m.select(even, s, c), cosBase = m.select(even, c, s);
  Value sine = m.select(m.ieq(m.iand(n, two), zero), sinBase, m.neg(sinBase));
  Value cosine = m.select(m.ieq(m.iand(m.iadd(n, one), two), zero), cosBase, m.neg(cosBase));
  sine = m.select(m.islt(m.bits(x), zero), m.neg(sine), sine);
  const Value nan = m.c(std::numeric_limits<double>::quiet_NaN());
  sine = m.select(finite, sine, nan);
  cosine = m.select(finite, cosine, nan);
  const Value tiny = m.iult(magnitude, m.cu(wide ? 0x3E40000000000000ull : 0x32000000u));
  sine = m.fromBits(m.select(tiny, m.bits(x), m.bits(sine)));
  return {sine, cosine};
}

// sin(x) and cos(x) in binary64 for a device with no 64-bit integers (no
// bitcast, no Payne-Hanek): n = rint(x 2/pi), pi/2 in its four Cody-Waite
// parts each subtracted with one rounding (fused FMA), and the quadrant n mod 4
// computed in floating point (exact for |n| < 2^53). Past |x| = 2^46 the
// quotient is lost and both results are NaN; sin(+-0) = +-0.
template <typename Lane, typename Value>
std::pair<Value, Value> composeSinCosWithoutIntegers(Lane& m, Value x) {
  const Value n = m.roundEven(m.mul(x, m.c(math::kernel::kTwoOverPi)));
  const Value negN = m.neg(n);
  Value r = x;
  for (double part : math::kernel::kPiOverTwoParts) r = m.fma(negN, m.c(part), r);
  const Value q = m.sub(n, m.mul(m.c(4.0), m.floor(m.mul(n, m.c(0.25)))));
  const auto kernels = composeSinCosKernels(m, r, static_cast<const Value*>(nullptr));
  const Value s = kernels.first, c = kernels.second;
  const Value q0 = m.eq(q, m.c(0.0)), q1 = m.eq(q, m.c(1.0)), q2 = m.eq(q, m.c(2.0));
  Value sine = m.select(q0, s, m.select(q1, c, m.select(q2, m.neg(s), m.neg(c))));
  const Value cosine = m.select(q0, c, m.select(q1, m.neg(s), m.select(q2, m.neg(c), s)));
  sine = m.select(m.eq(x, m.c(0.0)), x, sine);
  const Value lost = m.gt(m.abs(x), m.c(0x1p46));
  const Value nan = m.c(std::numeric_limits<double>::quiet_NaN());
  return {m.select(lost, nan, sine), m.select(lost, nan, cosine)};
}

// tan(x) for a lane with no libm-accurate tan primitive: the quotient of one
// sin/cos pair (m.sinCos, the lane's composeSinCos or
// composeSinCosWithoutIntegers, so the range reduction runs once) under the
// lane's IEEE division m.div, correctly rounded as its DIV is. Near a pole cos
// is the reduced argument's sine, accurate relative to itself, so the quotient
// keeps a few-ulp error. tan(+-0) = +-0; +-inf and NaN give NaN.
template <typename Lane, typename Value>
Value composeTangent(Lane& m, Value x) {
  const std::pair<Value, Value> sinCos = m.sinCos(x);
  return m.div(sinCos.first, sinCos.second);
}

// One fdlibm atan algorithm, with the format's own coefficient and high/low
// tables. F32 maps multiply-add to separate primitives as its native port did;
// F64 maps it to fused FMA, retaining the original rounding contract.
template <typename Lane, typename Value>
Value composeAtan(Lane& m, Value x, int width) {
  const Value ax = m.abs(x), one = m.c(1.0);
  const Value c0 = m.lt(ax, m.c(0.4375)), c1 = m.lt(ax, m.c(0.6875));
  const Value c2 = m.lt(ax, m.c(1.1875)), c3 = m.lt(ax, m.c(2.4375));
  auto pick = [&](const double* v) {
    return m.select(c0, m.c(0.0), m.select(c1, m.c(v[0]), m.select(c2, m.c(v[1]), m.select(c3, m.c(v[2]), m.c(v[3])))));
  };
  const Value numerator = m.select(c0, ax, m.select(c1, m.sub(m.mul(m.c(2.0), ax), one),
      m.select(c2, m.sub(ax, one), m.select(c3, m.sub(ax, m.c(1.5)), m.c(-1.0)))));
  const Value denominator = m.select(c0, one, m.select(c1, m.add(m.c(2.0), ax),
      m.select(c2, m.add(ax, one), m.select(c3, m.add(one, m.mul(m.c(1.5), ax)), ax))));
  const Value t = m.div(numerator, denominator), z = m.mul(t, t), w = m.mul(z, z);
  auto polynomial = [&](const double* v, int count) {
    Value p = m.c(v[0]);
    for (int i = 1; i < count; ++i) p = m.fma(p, w, m.c(v[i]));
    return p;
  };
  const bool wide = width == 64;
  const Value hi = pick(wide ? math::kernel::kAtanHiF64 : math::kernel::kAtanHiF32);
  const Value lo = pick(wide ? math::kernel::kAtanLoF64 : math::kernel::kAtanLoF32);
  const Value s1 = m.mul(z, polynomial(wide ? math::kernel::kAtanEvenF64 : math::kernel::kAtanEvenF32, wide ? 6 : 3));
  const Value s2 = m.mul(w, polynomial(wide ? math::kernel::kAtanOddF64 : math::kernel::kAtanOddF32, wide ? 5 : 2));
  const Value correction = m.mul(t, m.add(s1, s2));
  Value result = m.select(c0, m.sub(t, correction), m.sub(hi, m.sub(m.sub(correction, lo), t)));
  result = m.select(m.lt(ax, m.c(wide ? 0x1p-29 : 0x1p-12)), ax, result);
  result = m.select(m.lt(x, m.c(0.0)), m.neg(result), result);
  result = m.select(m.eq(x, m.c(0.0)), x, result);
  return m.select(m.isNan(x), x, result);
}

// x = 2^k (1 + f) with 1 + f in [sqrt(2)/2, sqrt(2)) (LogReduction) and its
// bit-level reduction (composeLogarithmReduction<Width>) are defined once in
// math/LogarithmCompositions.h, shared with the native log2/log10 leaf
// (ADR-0196). The integer-free reduction below stays here: no native leaf
// needs it.
using math::kernel::composeLogarithmReduction;
using math::kernel::LogReduction;

// The same reduction in binary64 for a device without 64-bit integers: the
// exponent by binary lifting over float compares (scale down by 2^(2^j) while
// v >= 2^(2^j), then up while v 2^(2^j) < 2), subnormals scaled by 2^54 first.
template <typename Lane, typename Value>
LogReduction<Value> composeLogarithmReductionWithoutIntegers(Lane& m, Value x) {
  const Value subnormal = m.lt(x, m.c(std::numeric_limits<double>::min()));
  Value v = m.select(subnormal, m.mul(x, m.c(0x1p54)), x);
  Value k = m.select(subnormal, m.c(-54.0), m.c(0.0));
  for (int j = 9; j >= 0; --j) {
    const double step = std::ldexp(1.0, 1 << j);
    const Value small = m.lt(v, m.c(step));
    v = m.select(small, v, m.mul(v, m.c(1.0 / step)));
    k = m.add(k, m.select(small, m.c(0.0), m.c(static_cast<double>(1 << j))));
  }
  for (int j = 9; j >= 0; --j) {
    const Value lifted = m.mul(v, m.c(std::ldexp(1.0, 1 << j)));
    const Value small = m.lt(lifted, m.c(2.0));
    v = m.select(small, lifted, v);
    k = m.sub(k, m.select(small, m.c(static_cast<double>(1 << j)), m.c(0.0)));
  }
  const Value large = m.lt(m.c(math::kernel::kSqrtTwo), v);
  return {m.add(k, m.select(large, m.c(1.0), m.c(0.0))), m.sub(m.select(large, m.mul(v, m.c(0.5)), v), m.c(1.0))};
}

// fdlibm e_log.c / e_logf.c's kernel: log(2^k (1 + f)) = k ln2 + f - hfsq +
// s (hfsq + R(s^2)) with s = f / (2 + f) and hfsq = f^2 / 2, summed so the
// rounding of k ln2Lo - hfsq lands below f's ulp. `correction` is log1p's
// rounding error of 1 + x, folded in with k ln2Lo. One rounding sequence for
// every width, with the format's own R and ln2 split.
template <int Width, typename Lane, typename Value>
Value composeLogarithmKernel(Lane& m, Value k, Value f, const Value* correction) {
  static_assert(Width == 32 || Width == 64, "IEEE compute width");
  constexpr bool wide = Width == 64;
  const Value s = m.div(f, m.add(m.c(2.0), f)), z = m.mul(s, s), w = m.mul(z, z);
  const Value even =
      wide ? horner(m, w, math::kernel::kLogEvenF64) : horner(m, w, math::kernel::kLogEvenF32);
  const Value odd =
      wide ? horner(m, w, math::kernel::kLogOddF64) : horner(m, w, math::kernel::kLogOddF32);
  const Value polynomial = m.add(m.mul(z, odd), m.mul(w, even));
  const Value hfsq = m.mul(m.mul(m.c(0.5), f), f);
  Value low = m.mul(k, m.c(wide ? kLn2LoF64 : math::kernel::kLogLn2LoF32));
  if (correction) low = m.add(low, *correction);
  return m.add(m.add(m.sub(m.add(m.mul(s, m.add(hfsq, polynomial)), low), hfsq), f),
               m.mul(k, m.c(wide ? kLn2HiF64 : math::kernel::kLogLn2HiF32)));
}

// log(x) to < 1 ulp, classified on the bits so a driver that folds unordered
// compares or flushes denormals cannot change it: +-0 -> -inf, x < 0 (-inf
// and -NaN included) -> NaN, +inf and +NaN -> x, 1 -> +0.
template <int Width, typename Lane, typename Value>
Value composeLogarithm(Lane& m, Value x) {
  constexpr bool wide = Width == 64;
  const Value bitsX = m.bits(x);
  const Value magnitude = m.iand(bitsX, m.cu(wide ? 0x7FFFFFFFFFFFFFFFull : 0x7FFFFFFFu));
  const LogReduction<Value> reduced = composeLogarithmReduction<Width>(m, x);
  Value result = composeLogarithmKernel<Width>(m, reduced.k, reduced.f, static_cast<const Value*>(nullptr));
  result = m.select(m.iult(m.cu(wide ? 0x7FEFFFFFFFFFFFFFull : 0x7F7FFFFFu), magnitude), x, result);
  result = m.select(m.islt(bitsX, m.ci(0)), m.c(std::numeric_limits<double>::quiet_NaN()), result);
  return m.select(m.ieq(magnitude, m.ci(0)), m.c(-std::numeric_limits<double>::infinity()), result);
}

// composeLogarithm<64> for a device without 64-bit integers, classified by float
// compares.
template <typename Lane, typename Value>
Value composeLogarithmWithoutIntegers(Lane& m, Value x) {
  const LogReduction<Value> reduced = composeLogarithmReductionWithoutIntegers(m, x);
  Value result = composeLogarithmKernel<64>(m, reduced.k, reduced.f, static_cast<const Value*>(nullptr));
  result = m.select(m.eq(x, m.c(0.0)), m.c(-std::numeric_limits<double>::infinity()), result);
  result = m.select(m.lt(x, m.c(0.0)), m.c(std::numeric_limits<double>::quiet_NaN()), result);
  result = m.select(m.eq(x, m.c(std::numeric_limits<double>::infinity())), x, result);
  return m.select(m.isNan(x), x, result);
}

// log(1 + x) to < 1 ulp: FreeBSD fdlibm s_log1p.c / s_log1pf.c as musl ships
// them, decided on fdlibm's high word hx (all of |x| in binary32). For
// sqrt(2)/2 - 1 <= x < sqrt(2) - 1 the log kernel runs on f = x itself;
// otherwise u = 1 + x is reduced to 2^k [sqrt(2)/2, sqrt(2)) on its high word
// and the rounding error of 1 + x comes back as the correction c / u. Every
// branch is evaluated and selected. |x| < 2^-24 (2^-53) and NaN return x's
// bits; x < -1 and -inf are NaN, x == -1 is -inf, +inf is +inf.
template <int Width, typename Lane, typename Value>
Value composeLog1p(Lane& m, Value x) {
  static_assert(Width == 32 || Width == 64, "IEEE compute width");
  constexpr bool wide = Width == 64;
  constexpr int32_t positiveDirectHx = wide ? 0x3fda827a : 0x3ed413d0;
  constexpr int32_t negativeDirectHx = wide ? 0x3fd2bec4 : 0x3e95f619;
  constexpr int32_t tinyHx = wide ? 0x3ca00000 : 0x33800000;  // 2^-53 / 2^-24
  constexpr int32_t oneHx = wide ? 0x3ff00000 : 0x3f800000;
  constexpr int32_t infHx = wide ? 0x7ff00000 : 0x7f800000;
  constexpr int32_t sqrtHalfHx = wide ? 0x3fe6a09e : 0x3f3504f3;
  constexpr int32_t exponentShift = wide ? 20 : 23;  // within the high word
  constexpr int32_t mantissaMask = wide ? 0x000fffff : 0x007fffff;
  constexpr int32_t exponentBias = wide ? 0x3ff : 0x7f;
  // At and above this k the correction c / u is below the result's ulp.
  constexpr int32_t correctionLimit = wide ? 54 : 25;
  auto highWord = [&](Value word) { return wide ? m.ishru(word, m.ci(32)) : word; };
  const Value bitsX = m.bits(x);
  const Value hx = m.iand(highWord(bitsX), m.ci(0x7fffffff));
  const Value negative = m.islt(bitsX, m.ci(0));
  const Value direct =
      m.select(negative, m.islt(hx, m.ci(negativeDirectHx + 1)), m.islt(hx, m.ci(positiveDirectHx)));
  const Value u = m.add(m.c(1.0), x);
  const Value uBits = m.bits(u);
  const Value hu = m.iadd(highWord(uBits), m.ci(oneHx - sqrtHalfHx));
  const Value k = m.isub(m.ishru(hu, m.ci(exponentShift)), m.ci(exponentBias));
  Value correction =
      m.div(m.select(m.islt(k, m.ci(2)), m.sub(x, m.sub(u, m.c(1.0))), m.sub(m.c(1.0), m.sub(u, x))), u);
  correction = m.select(m.islt(k, m.ci(correctionLimit)), correction, m.c(0.0));
  const Value reducedHigh = m.iadd(m.iand(hu, m.ci(mantissaMask)), m.ci(sqrtHalfHx));
  const Value reducedBits =
      wide ? m.ior(m.ishl(reducedHigh, m.ci(32)), m.iand(uBits, m.cu(0xFFFFFFFFu))) : reducedHigh;
  const Value f = m.select(direct, x, m.sub(m.fromBits(reducedBits), m.c(1.0)));
  const Value c = m.select(direct, m.c(0.0), correction);
  Value result = composeLogarithmKernel<Width>(m, m.toFloat(m.select(direct, m.ci(0), k)), f, &c);
  const Value pole = m.select(m.eq(x, m.c(-1.0)), m.c(-std::numeric_limits<double>::infinity()),
                              m.c(std::numeric_limits<double>::quiet_NaN()));
  result = m.select(negative, m.select(m.islt(hx, m.ci(oneHx)), result, pole),
                    m.select(m.islt(hx, m.ci(infHx)), result, x));
  const Value nanX = m.iult(m.cu(wide ? 0x7FF0000000000000ull : 0x7F800000u),
                            m.iand(bitsX, m.cu(wide ? 0x7FFFFFFFFFFFFFFFull : 0x7FFFFFFFu)));
  return m.fromBits(m.select(nanX, bitsX, m.select(m.islt(hx, m.ci(tinyHx)), bitsX, m.bits(result))));
}

// composeLog1p<64> for a device without 64-bit integers: the direct interval
// is fdlibm's high-word bounds as doubles, u = 1 + x goes through
// composeLogarithmReductionWithoutIntegers, the special cases are float compares.
template <typename Lane, typename Value>
Value composeLog1pWithoutIntegers(Lane& m, Value x) {
  const Value direct = m.select(m.lt(x, m.c(0.0)), m.lt(m.abs(x), m.c(0x1.2bec5p-2)), m.lt(x, m.c(0x1.a827ap-2)));
  const Value u = m.add(m.c(1.0), x);
  const LogReduction<Value> reduced = composeLogarithmReductionWithoutIntegers(m, u);
  Value correction = m.div(
      m.select(m.lt(reduced.k, m.c(2.0)), m.sub(x, m.sub(u, m.c(1.0))), m.sub(m.c(1.0), m.sub(u, x))), u);
  correction = m.select(m.lt(reduced.k, m.c(54.0)), correction, m.c(0.0));
  const Value f = m.select(direct, x, reduced.f);
  const Value c = m.select(direct, m.c(0.0), correction);
  Value result = composeLogarithmKernel<64>(m, m.select(direct, m.c(0.0), reduced.k), f, &c);
  result = m.select(m.lt(m.abs(x), m.c(0x1p-53)), x, result);
  result = m.select(m.eq(x, m.c(-1.0)), m.c(-std::numeric_limits<double>::infinity()), result);
  result = m.select(m.lt(x, m.c(-1.0)), m.c(std::numeric_limits<double>::quiet_NaN()), result);
  result = m.select(m.eq(x, m.c(std::numeric_limits<double>::infinity())), x, result);
  return m.select(m.isNan(x), x, result);
}

// The hi + lo logarithms (composeLogarithmDoubleDouble: binary64, ~3e-18
// relative; composeLogarithmDoubleFloat: binary32, measured 2^-33.4 .. 2^-33.9
// relative, over KernelMathConstants.h's pinned subinterval tables -- neither
// uses an fma: Dekker TwoProduct and separate multiply-adds, ADR-0196 P1 / P2),
// head12, composeLogarithmHiLo (the width's own form), composeProductError,
// composeTwoProduct / composeVeltkampSplit and hornerSeparate are defined once
// in math/LogarithmCompositions.h, shared with the native log2/log10 leaf.
using math::kernel::composeTwoProduct;
using math::kernel::composeVeltkampSplit;
using math::kernel::hornerSeparate;
using math::kernel::composeLogarithmDoubleDouble;
using math::kernel::composeLogarithmDoubleFloat;
using math::kernel::composeLogarithmHiLo;
using math::kernel::composeProductError;
using math::kernel::head12;

// pow(x, y) to ~1 ulp: |x|^y = exp(t) with t = y ln|x| carried as a
// double-double (binary64: composeLogarithmDoubleDouble and the fused product error)
// or double-float (binary32: composeLogarithmDoubleFloat and the product error from
// 12-bit halves), the low part folded into the one exp algorithm's reduced
// argument through m.expWithTail (composeExpWithTailAndScale). The special
// cases follow C99 Annex F as libm returns them, decided on bit patterns so a
// driver that folds NaN or denormal compares cannot change them:
//   pow(x, +-0) = 1 and pow(+1, y) = 1 (even for NaN), other NaN -> NaN;
//   y = +-inf: 1 for |x| == 1, +inf when (|x| < 1) == (y < 0), else +0;
//   x = +-0: +inf for y < 0, +0 for y > 0; x = +-inf: +0 for y < 0, +inf
//   for y > 0; a negative x with an odd integer y negates the result;
//   finite negative x with finite non-integer y -> NaN.
template <int Width, typename Lane, typename Value>
Value composeExponentiation(Lane& m, Value x, Value y) {
  static_assert(Width == 32 || Width == 64, "IEEE compute width");
  constexpr bool wide = Width == 64;
  const Value absMask = m.cu(wide ? 0x7FFFFFFFFFFFFFFFull : 0x7FFFFFFFu);
  const Value infinityBits = m.cu(wide ? 0x7FF0000000000000ull : 0x7F800000u);
  const Value oneBits = m.cu(wide ? 0x3FF0000000000000ull : 0x3F800000u);
  const Value zeroBits = m.ci(0);
  const Value xBits = m.bits(x), yBits = m.bits(y);
  const Value xMagnitude = m.iand(xBits, absMask), yMagnitude = m.iand(yBits, absMask);
  const Value xNan = m.iult(infinityBits, xMagnitude), yNan = m.iult(infinityBits, yMagnitude);
  const Value xInf = m.ieq(xMagnitude, infinityBits), yInf = m.ieq(yMagnitude, infinityBits);
  const Value yFinite = m.iult(yMagnitude, infinityBits);
  const Value xZero = m.ieq(xMagnitude, zeroBits), yZero = m.ieq(yMagnitude, zeroBits);
  const Value xOne = m.ieq(xBits, oneBits);
  const Value magnitudeOne = m.ieq(xMagnitude, oneBits);
  const Value magnitudeBelowOne = m.iult(xMagnitude, oneBits);
  const Value xNegative = m.islt(xBits, zeroBits), yNegative = m.islt(yBits, zeroBits);

  // y is an integer when it is 0, or finite, |y| >= 1 and rounds to itself
  // (a nonzero |y| < 1 never is; deciding that on bits keeps a flushed
  // subnormal y from passing as 0). |y| >= 2^24 (2^53) is always even.
  const Value yAtLeastOne = m.iult(m.cu(wide ? 0x3FEFFFFFFFFFFFFFull : 0x3F7FFFFFu), yMagnitude);
  const Value yInteger = m.either(yZero, m.both(m.both(yFinite, yAtLeastOne), m.eq(m.roundEven(y), y)));
  const Value ySmall = m.iult(yMagnitude, m.cu(wide ? 0x4340000000000000ull : 0x4B800000u));
  const Value yWhole = m.toInt(m.select(ySmall, y, m.c(0.0)));
  const Value yOdd = m.both(m.both(yInteger, ySmall), m.ieq(m.iand(yWhole, m.ci(1)), m.ci(1)));

  // |x|^y for finite nonzero |x| and finite y (other lanes feed 1 and 0).
  const Value finiteNonzeroX = m.both(m.iult(zeroBits, xMagnitude), m.iult(xMagnitude, infinityBits));
  const Value safeMagnitude = m.select(finiteNonzeroX, m.fromBits(xMagnitude), m.c(1.0));
  const ExactPair<Value> ln = composeLogarithmHiLo<Width>(m, safeMagnitude);
  const Value safeY = m.select(yFinite, y, m.c(0.0));
  const Value tHi = m.mul(safeY, ln.first);
  const Value productError = [&]() -> Value {
    if constexpr (wide) {
      return m.fma(safeY, ln.first, m.neg(tHi));
    } else {
      // Exact error of safeY ln.first from 12-bit halves; the first
      // difference is exact (the head product is within a factor of 2 of tHi).
      const Value yHead = head12(m, safeY), yTail = m.sub(safeY, yHead);
      const Value lnHead = head12(m, ln.first), lnTail = m.sub(ln.first, lnHead);
      return m.add(m.add(m.add(m.sub(m.mul(yHead, lnHead), tHi), m.mul(yHead, lnTail)), m.mul(yTail, lnHead)),
                   m.mul(yTail, lnTail));
    }
  }();
  const Value tLo = m.add(productError, m.mul(safeY, ln.second));
  // Past |t| = 128 a binary32 result has already over/underflowed and tHi
  // may be infinite, so the tail is dropped there; binary64 drops it only
  // for an infinite tHi.
  const Value tInRange = m.lt(m.abs(tHi), m.c(wide ? std::numeric_limits<double>::infinity() : 128.0));
  const Value magnitude = m.expWithTail(tHi, m.select(tInRange, tLo, m.c(0.0)));

  const Value inf = m.c(std::numeric_limits<double>::infinity()), zero = m.c(0.0), one = m.c(1.0);
  const Value nan = m.c(std::numeric_limits<double>::quiet_NaN());
  const Value zeroX = m.select(yNegative, inf, zero);
  const Value infiniteX = m.select(yNegative, zero, inf);
  const Value infiniteY = m.select(magnitudeOne, one, m.select(magnitudeBelowOne, zeroX, infiniteX));
  const Value unsignedResult =
      m.select(yInf, infiniteY, m.select(xZero, zeroX, m.select(xInf, infiniteX, magnitude)));
  Value result = m.select(m.both(xNegative, yOdd), m.neg(unsignedResult), unsignedResult);
  result = m.select(m.both(m.both(xNegative, finiteNonzeroX), yFinite), m.select(yInteger, result, nan), result);
  result = m.select(m.either(xNan, yNan), nan, result);
  return m.select(m.either(yZero, xOne), one, result);
}

// composeExponentiation<64> for a device without 64-bit integers: log|x| through
// composeLogarithmReductionWithoutIntegers and composeLogarithmDoubleDouble, the same
// m.expWithTail, and the C99 special cases decided by float compares
// (negative zero by the sign of 1 / x).
template <typename Lane, typename Value>
Value composeExponentiationWithoutIntegers(Lane& m, Value x, Value y) {
  const Value inf = m.c(std::numeric_limits<double>::infinity()), zero = m.c(0.0), one = m.c(1.0);
  const Value ax = m.abs(x);
  const ExactPair<Value> ln = composeLogarithmDoubleDouble(m, composeLogarithmReductionWithoutIntegers(m, ax));
  Value logHi = m.select(m.eq(ax, zero), m.c(-std::numeric_limits<double>::infinity()), ln.first);
  logHi = m.select(m.eq(ax, inf), inf, logHi);
  logHi = m.select(m.isNan(x), x, logHi);
  const Value productHi = m.mul(y, logHi);
  Value productLo = m.add(m.fma(y, logHi, m.neg(productHi)), m.mul(y, ln.second));
  productLo = m.select(m.lt(m.abs(productHi), inf), productLo, zero);
  const Value magnitude = m.expWithTail(productHi, productLo);

  const Value integral = m.eq(m.floor(y), y);
  const Value half = m.mul(y, m.c(0.5));
  const Value negativeZero = m.both(m.eq(x, zero), m.lt(m.div(one, x), zero));
  const Value negativeBase = m.either(m.lt(x, zero), negativeZero);
  Value result = m.select(m.both(negativeBase, integral),
                          m.select(m.eq(m.floor(half), half), magnitude, m.neg(magnitude)), magnitude);
  result = m.select(m.both(m.lt(x, zero), m.lt(ax, inf)),
                    m.select(integral, result, m.c(std::numeric_limits<double>::quiet_NaN())), result);
  result = m.select(m.eq(y, zero), one, result);
  result = m.select(m.eq(x, one), one, result);
  return m.select(m.both(m.eq(x, m.c(-1.0)), m.eq(m.abs(y), inf)), one, result);
}

// LOG10 / LOG2 (ADR-0196): LogarithmBase, inverseLnOfBase and
// composeLogarithmInBase<Width> -- the ONE log10 / log2 of the project, which
// native's sd_log2 / sd_log10 instantiate over a scalar lane and every lane
// composes -- are defined once in math/LogarithmCompositions.h. The
// integer-free binary64 form below stays here.
using math::kernel::composeLogarithmInBase;
using math::kernel::inverseLnOfBase;
using math::kernel::LogarithmBase;

// composeLogarithmInBase<64> for a device without 64-bit integers: ln x through
// composeLogarithmReductionWithoutIntegers and composeLogarithmDoubleDouble, the special cases decided by float
// compares (== 0 holds for both zeros).
template <typename Lane, typename Value>
Value composeLogarithmInBaseWithoutIntegers(Lane& m, Value x, LogarithmBase base) {
  const ExactPair<double> scale = inverseLnOfBase(base);
  const Value zero = m.c(0.0), one = m.c(1.0), inf = m.c(std::numeric_limits<double>::infinity());
  const Value positiveFinite = m.both(m.lt(zero, x), m.lt(x, inf));
  const ExactPair<Value> ln =
      composeLogarithmDoubleDouble(m, composeLogarithmReductionWithoutIntegers(m, m.select(positiveFinite, x, one)));
  const Value sHi = m.c(scale.first), sLo = m.c(scale.second);
  const Value productHi = m.mul(ln.first, sHi);
  const Value productLo = m.add(composeProductError<64>(m, ln.first, sHi, productHi),
                                m.add(m.mul(ln.first, sLo), m.mul(ln.second, sHi)));
  Value result = m.add(productHi, productLo);
  result = m.select(m.lt(x, zero), m.c(std::numeric_limits<double>::quiet_NaN()), result);
  result = m.select(m.eq(x, zero), m.c(-std::numeric_limits<double>::infinity()), result);
  result = m.select(m.eq(x, inf), inf, result);
  result = m.select(m.isNan(x), x, result);
  return m.select(m.eq(x, one), zero, result);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_KERNELEXPRMATH_H
