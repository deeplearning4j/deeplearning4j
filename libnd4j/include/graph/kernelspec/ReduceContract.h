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

#ifndef LIBND4J_KERNELSPEC_REDUCECONTRACT_H
#define LIBND4J_KERNELSPEC_REDUCECONTRACT_H

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <functional>
#include <string>
#include <vector>

// The REDUCE token (ADR-0141 §3), decoded once for every lane:
//  - ReduceContract: what a reduction slot reduces (its data operand, axes,
//    keepDims, element count and arguments), decoded from the op's inputs and
//    args the way the native op reads them;
//  - ReduceProgram: the value it computes, as passes over the data operand.
//    A pass is a monoid over a mapped element, then a finalize. A single-pass
//    program is the monoid form of the row's (init, combine, finalize) triple;
//    a multi-pass one is the shared expansion of a two-pass reduction (the
//    max of logsumexp, the mean of variance).
// A graph lane emits each pass to its reduction primitive and the map and
// finalize through its KernelExpr statements; a kernel lane runs the REDUCE
// template. A non-empty reason or error puts the slot outside the token, and it
// runs natively.

namespace sd {
namespace kernelspec {

// Stable names of a REDUCTION row's ReduceArgSpec conventions (defined in
// impl/KernelSpec.cpp beside reduceExpansionName). The contract export
// (kernelSpecContractReport) renders a row's reduceArgs through these, so a
// delegation backend reads the axes/keepDims convention from the same enum the
// decode switches on, never from a second table of spellings.
const char* reduceAxesArgName(ReduceAxesArg a);
const char* reduceKeepDimsArgName(ReduceKeepDimsArg k);

// The combine of a pass: acc (+) map(element).
//  - SUM and PROD propagate NaN.
//  - MAX and MIN are NaN-first (ADR-0182): over the elements in the C order of
//    the reduced axes the first NaN element wins and keeps its exact bits;
//    otherwise the strictly greater (smaller) element wins and a tie keeps the
//    earlier element. An empty slice keeps the start value.
//  - ARGMAX and ARGMIN accumulate the position of the first NaN mapped element
//    when any is NaN, else of the first maximal / minimal mapped element, in
//    the C order of the reduced axes (ties to the lowest position), so their
//    value is an index. Every element NaN: position 0 (the first NaN).
//  - MOMENTS is the Chan/Welford parallel-variance monoid folded by
//    loops/summarystatsreduce.h's SummaryStatsReduce::update() (CUDA:
//    loops/cuda/summarystatsreduce.cu; CPU: loops/cpu/summarystatsreduce.cpp,
//    same header). Its accumulator is SummaryStatsData's own (n, mean, M2),
//    all f64 regardless of the input type; its combine reads both operands'
//    n, mean *and* M2, so it cannot be expressed as this file's acc (+)
//    map(element) grammar at all -- that is exactly why VARIANCE and
//    STANDARD_DEVIATION were, until now, expanded as a *different* two-pass
//    association (the mean, then the sum of squared deviations from it) that
//    rounds differently from native's online moments; that expansion is
//    retired. A MOMENTS pass is a 3-slot FoldState -- slot 0 is n (folded as
//    an ordinary SUM-of-1s ReducePass), slots 1 and 2 are mean and M2 (its
//    extras) -- so every tree position's n is itself folded data, read back
//    out of slot 0 by the mean/M2 step and merge graphs, never a host double
//    baked at code-generation time: an EXPAND geometry's padded tail folds a
//    different real element count per lane (PassGeometry::padded), so n is
//    only known once the fold actually runs. update()'s x.n == 0 / y.n == 0
//    short circuits are therefore runtime selects in momentsUpdateMean/
//    momentsUpdateM2 below, not host `if` statements.
//  - FIRST_MATCH and LAST_MATCH accumulate the position of the first / last
//    mapped element that is positive in the C order of the reduced axes; the
//    map is a condition's 1 / 0 (FirstIndex / LastIndex). No such element, an
//    empty slice included: position -1.
//  - ONLINE_SOFTMAX is the running-max/rescaled-mass monoid shared by
//    softmax, log_softmax, logsumexp and the ATTENTION composite's row
//    program (ADR-0141; see OnlineSoftmaxTemplates.h, whose
//    softmaxRowMax/softmaxMaskedScore/onlineSoftmaxFrame/onlineSoftmaxBlend
//    are the SAME functions native CUDA's fusedGQADecodeKernel calls, not
//    restated here). Like MOMENTS, its accumulator is a coupled pair, not a
//    single acc (+) map(element): slot 0 is the running max (folded as an
//    ordinary MAX-of-scores pass, start = softmaxMaskedScore() = -inf),
//    slot 1 (its one extra) is the running mass Σ exp(score - max), coupled
//    to slot 0 through KernelTemplates.h's onlineSoftmaxPassGraphs(). The
//    ATTENTION row program adds further extras (one per head dimension) for
//    the P@V accumulator, each rescaled by the SAME factor the mass slot's
//    own merge computes and weighted by softmaxWeight(score, newMax) -- see
//    onlineSoftmaxPassGraphs()'s doc comment for the extras' exact graphs.
//    ONLINE_SOFTMAX's MERGE (reduceMergeOf's tree-fold, two already-complete
//    partials covering disjoint elements) generalizes onlineSoftmaxFrame/
//    onlineSoftmaxBlend -- written for ONE running accumulator folding ONE
//    new tile sequentially -- to a commutative, associative pairwise merge:
//    both sides rescale toward the merged max (onlineSoftmaxMergeMax/
//    onlineSoftmaxMergeMass below), not just the "running" side, which is
//    exactly what a REDUCE tree (CPU chunked merge, CUDA/Triton warp-shuffle,
//    Vulkan subgroup reduce) needs to fold the two slots in parallel instead
//    of strictly sequentially. The STEP (one element folded into an
//    accumulator) stays exactly the sequential onlineSoftmaxFrame/
//    onlineSoftmaxBlend chain, so a lane that EXPANDs (one element per LOOP
//    round, as native CPU/CUDA do) reaches bit-identical native rounding;
//    only a lane whose own REDUCE token folds many elements per hardware
//    step (a genuine parallel tree) ever evaluates the MERGE path, same as
//    MOMENTS.
enum class ReduceMonoid : uint8_t { SUM = 0, PROD, MAX, MIN, ARGMAX, ARGMIN, MOMENTS, FIRST_MATCH, LAST_MATCH,
                                    ONLINE_SOFTMAX };

const char* reduceMonoidName(ReduceMonoid m);
bool reduceMonoidIsIndex(ReduceMonoid m);
// The monoid's identity: 0, 1, -inf and +inf for SUM, PROD, MAX and MIN. An
// index monoid has none (an empty reduction has no position).
double reduceMonoidIdentity(ReduceMonoid m);

// The native max-pool/max-reduction SEED for `type`: a running max fold's
// finite starting value, chosen so any real value `type` can hold replaces
// it on the first comparison -- NOT reduceMonoidIdentity(MAX) above (-inf,
// the pure mathematical identity). Native code seeds a bounded accumulator
// with this type-bounded finite value instead (WindowProgram.h's max-pool,
// TokenPrograms.h's token-row max and AttentionBpTemplates.h's masked-score
// sentinel each independently derived this exact value before this helper
// existed, two of them less precisely -- ADR-0141 "the native max seed -max
// <T> is derived 3 ways"). Every floating case is -DataTypeUtils::max(type)
// (the lowest finite value of a float type); every integer case is
// DataTypeUtils::min(type) -- the type's own lowest value, 0 for the four
// unsigned types and the true negative extreme for a signed one (NOT
// -DataTypeUtils::max(type): an unsigned "negative max" has no mathematical
// equivalent, and a signed type's -max is one more than its true lowest
// value). hasNativeMaxSeed is false for a type with no such seed (e.g.
// BOOL, STRING); nativeMaxSeed throws for those.
bool hasNativeMaxSeed(DataType type);
double nativeMaxSeed(DataType type);

// The type native folds a MOMENTS pass (reduce_variance / reduce_stdev / moments) in, whatever the
// input storage: DOUBLE (ReduceMonoid::MOMENTS' doc, "all f64 regardless of the input type"). The
// central REDUCE/1 region reports it as the contract's accumulatorType, and a vendor mapping that
// does not fold in it must state its own accumulator instead.
DataType momentsFoldAccumulator();

// The same identity as the bit pattern `type` (the accumulator a lane folds
// in) holds for it (ADR-0154), so no lane converts a double sentinel itself
// (static_cast<int64_t>(-inf) is undefined behavior). Native's own starting
// values (ops.h DECLARE_REDUCE_OP): floats hold 0, 1, -inf, +inf in their own
// format; an integer holds 0, 1, min(T) for MAX (DataTypeUtils::min: 0 for an
// unsigned T) and max(T) for MIN; BOOL holds false, true, false, true.
// Throws for an index monoid, MOMENTS, and a type that is no accumulator
// (the FP8 formats, a DataType with no element kind).
uint64_t reduceMonoidIdentityBits(ReduceMonoid m, DataType type);

// A constant `value` as the bit pattern of the integer (or BOOL) type `type`:
// -inf and +inf, the floating sentinels a reduction start or fold start
// (reduceMonoidIdentity, indexFoldStart) carries, are min(T) and max(T); a
// finite value converts as native's static_cast does (through uint64 at or
// above 2^63), wrapping to T's width. NaN throws. The one rule every integral
// lane materializes a double constant with.
uint64_t integralConstantBits(double value, DataType type);

// The position carrier's own exact INT64 bit pattern for `value` (integralConstantBits, pinned
// to the position carrier type), reached directly from the literal double a needsReducePosition
// pass's map/finalize graph carries -- never from an intermediate already narrowed to the row's
// own compute width.
uint64_t reducePositionCarrierBits(double value);

// True when `node` is the ADR-0154 position carrier's own pairing: a CONST_F literal
// matchPositionProgram (ReduceContract.cpp) tagged with ExprNode::positionCarrierConst (KernelExpr.h)
// when it built the map's sentinel beside ExprOp::REDUCE_POSITION, or the finalize's threshold the
// folded INT64 accumulator compares against. `bits` is then the literal's own position-carrier INT64
// bit pattern (reducePositionCarrierBits). This is the single place that pairing's type is read: the
// type itself is a fact of the program, decided once, where the program is built (matchPositionProgram
// sets the tag; ExprGraph::markPositionCarrierConst stores it) -- never re-derived afterward by a lane
// inspecting a sibling node. Every lane's own CONST_F statement (the one place each lane materializes a
// literal) calls this before falling back to its ambient-width materialization, so a SELECT/CMP_*
// statement never receives a width mismatch and needs no lane-local inference of its own.
inline bool positionCarrierConstantBits(const ExprNode& node, uint64_t& bits) {
  if (!node.positionCarrierConst) return false;
  bits = reducePositionCarrierBits(node.f);
  return true;
}

// How a delegation library's own reduction primitive (oneDNN, OpenVINO, ACL,
// NNAPI, MLX) behaves where native's monoids are particular, declared once per
// lane per monoid from the library's documentation or a parity receipt;
// UNPROVEN everywhere else.
enum class LibraryNanRule : uint8_t {
  UNPROVEN = 0,
  // A NaN element wins (IEEE maximum / minimum) but not necessarily the FIRST one with its own
  // bits (MAX / MIN) or position (ARGMAX / ARGMIN): not native (ADR-0182).
  PROPAGATES,
  // A NaN element never wins, and a slice of only NaN yields the identity
  // (-inf / +inf for MAX / MIN, position 0 for ARGMAX / ARGMIN): the rule native
  // had before ADR-0182 (sd_max(element, acc) / IndexMax); no longer native.
  SKIPS_TO_IDENTITY,
  // ADR-0182, native: the first NaN element in C order wins, keeps its exact bits (MAX / MIN) or
  // its position (ARGMAX / ARGMIN) and is never displaced; otherwise the strictly greater
  // (smaller) element wins and a tie keeps the earlier element.
  FIRST_NAN_EXACT
};
enum class LibraryTieRule : uint8_t {
  UNPROVEN = 0,
  FIRST,  // equal values keep the lowest position: native IndexMax / IndexMin
  LAST
};
struct LibraryReduceSemantics {
  LibraryNanRule nan = LibraryNanRule::UNPROVEN;
  LibraryTieRule tie = LibraryTieRule::UNPROVEN;
  // A floating SUM / PROD folds in native's own order (it otherwise rounds
  // differently: reduceMonoidAssociationSensitive).
  bool nativeFoldOrder = false;
  // An integer SUM / PROD wraps modulo 2^bits(T), as native's does.
  bool integerWraps = true;
};

// Empty when a library primitive with `semantics` reproduces native `m` over
// `accumulatorType` bit for bit; otherwise why not. The per-type legality a
// delegation lane decides at admission (before any graph is built): NaN rules
// matter only for a floating accumulator, fold order only for a floating
// SUM / PROD, ties for ARGMAX / ARGMIN at every type. Since ADR-0182 native's
// max / min / argmax / argmin keep the FIRST NaN (its index, or its value with
// exact bits); SKIPS_TO_IDENTITY is a library behaviour and is never legal for a
// floating accumulator of a nanFirst MAX / MIN pass or of ARGMAX / ARGMIN.
// `nanFirst` (see ReducePass::nanFirst) is read for MAX / MIN only: a pass that
// does not mirror a NaN-first native op (softmax / attention row maxes) keeps
// folding with the skip update, so it requires SKIPS_TO_IDENTITY, and the
// default false leaves every existing caller's verdict as it was. ARGMAX /
// ARGMIN ignore it. `mapDropsNaN` (reduceMapDropsNaN of the pass's map) marks a
// skip pass that folds no NaN at all: a FIRST_NAN_EXACT library is then the skip
// update exactly, so it is legal beside SKIPS_TO_IDENTITY. MOMENTS and the match
// monoids (FIRST_MATCH, LAST_MATCH) have no single-primitive form.
std::string reduceMonoidLegality(ReduceMonoid m, DataType accumulatorType, const LibraryReduceSemantics& semantics,
                                 bool nanFirst = false, bool mapDropsNaN = false);

// True when `map`'s value is provably never NaN because its root replaces a NaN
// operand: SELECT(CMP_NE(v, v), c, v) or SELECT(CMP_EQ(v, v), v, c), with c a
// non-NaN constant (softmax / attention row maxes, RowSoftmaxTemplates.h's
// rowSoftmaxMaxCandidate). A MAX / MIN fold over such a map meets no NaN, so a
// library's NaN rule never acts on it.
bool reduceMapDropsNaN(const ExprGraph& map);

// How an index monoid keeps one (value, position) pair of two. Every lane that
// folds positions itself composes this one rule from SELECT, PRECEDES and the
// graphs below (KernelTemplates.h's foldStep / foldMerge); a lane that EMITs
// REDUCE takes ARGMAX / ARGMIN with its own primitive and nothing else.
//  - greater: a candidate beats the kept pair when its value is greater (else
//    smaller). ADR-0182 NaN-first: a NaN kept value is never beaten (the first
//    NaN wins and stays), a NaN candidate beats any non-NaN kept value, and two
//    NaN values tie (decided by position like any other tie). The NaN arms are
//    ne(v, v) inside indexBeatsOf / indexTiesOf, once, for every lane; an
//    integral or BOOL value has no NaN, so there they are today's strict compare.
//  - laterOnTie: equal values keep the later position (else the earlier). A NaN
//    pair is such a tie, so the lowest position keeps the first NaN.
//  - noneUnlessPositive: the result is -1 unless the kept value is positive.
struct IndexPick {
  bool greater = true;
  bool laterOnTie = false;
  bool noneUnlessPositive = false;
};
IndexPick indexPickOf(ReduceMonoid m);
// True for an index monoid an emitted REDUCE's own first-extreme argmax /
// argmin primitive takes (ARGMAX / ARGMIN): no later-on-tie keep, no none
// result. Every other index monoid folds only through the expanded template.
bool indexPickIsFirstExtreme(ReduceMonoid m);
// The value every partial starts from, which any element the map gives beats
// or ties: -inf / +inf for ARGMAX / ARGMIN, a non-match's 0 for a match (its
// 1 beats it; a partial still holding 0 finishes as none found).
double indexFoldStart(ReduceMonoid m);
// INPUT(0) the kept value, INPUT(1) the candidate's: true when the candidate
// beats it (indexBeatsOf) or equals it (indexTiesOf).
ExprGraph indexBeatsOf(ReduceMonoid m);
ExprGraph indexTiesOf();
// INPUT(0) a kept value: true when its position is the result
// (noneUnlessPositive: the value is positive).
ExprGraph indexHoldsOf();

// One pass of a reduction program, over S = contract.dataSrcs.size() streams
// (S == 1 for every row today; S > 1 is reduce3's shape -- cosine similarity's
// x.y, Jaccard's min(x,y), dot, euclidean, manhattan, hamming and
// equals-with-eps all reduce two streams in one pass, ADR-0141 extension).
// Pass p reduces map over the contract's axes with its monoid, starting from
// `start`, then finalize gives its value r_p, which each following pass reads
// broadcast over the reduced axes. `extras` are additional accumulators folded
// in the same sweep as map, each with its own monoid/start/map but reading the
// same per-element stream inputs; only that pass's own finalize reads them
// (cosine similarity's extras are x.x and y.y beside the primary x.y; Jaccard's
// is max(x,y) beside the primary min(x,y)). Empty for every row today.
//   map:           INPUT(s) = stream s, s < S; INPUT(S + q) = r_q for q < p
//   extra e's map: same convention as map (S streams, then S + q = r_q)
//   finalize:      INPUT(0) = accumulator, INPUT(1) = element count,
//                  INPUT(2 + e) = extras[e]'s accumulator, e < extras.size(),
//                  INPUT(2 + extras.size() + q) = r_q for q < p
// Scalar params are the contract's (variance's bias correction). A start other
// than the identity (NormMax starts at 0) is combined once with the reduced
// value, so it is the value of an empty or all-NaN MAX pass.
struct ReduceExtra {
  ReduceMonoid monoid = ReduceMonoid::SUM;
  double start = 0.0;
  ExprGraph map;
};

struct ReducePass {
  ReduceMonoid monoid = ReduceMonoid::SUM;
  double start = 0.0;
  ExprGraph map;
  ExprGraph finalize;
  // Extra accumulators folded alongside map in the same sweep; see the INPUT
  // convention above. Empty for every row today.
  std::vector<ReduceExtra> extras;
  // True when native's own reference computes the pass's `map` as a
  // SEPARATE kernel launch -- an elementwise op that materializes the full
  // array into its own buffer -- BEFORE a SEPARATE reduce kernel consumes
  // that buffer (e.g. LossReductionContract.cpp's sum(E * weightsElem)
  // passes: native's own meanSqErr.cpp/absoluteDifference.cpp etc. compute
  // `E.applyTrueBroadcast(Multiply, weightsBroad, &EWeighted, false)` as one
  // op, then `EWeighted.reduceNumber(Sum, ...)` as a wholly separate one --
  // never a single fused multiply-accumulate expression). Default false:
  // every other ReducePass caller (REDUCE3/Dot's x*y, whose native kernel
  // computes the product and accumulates it inline in one single-pass
  // expression, and may rely on the platform's own default FMA contraction
  // to match that) keeps today's plain `acc + map(element)` step,
  // byte-identical. When true, reduceStepOf's SUM step routes `map`'s value
  // into the accumulator through kernelspec::materializedSum (
  // FmaSumContraction.h) instead of plain operator+, which tags the
  // resulting node noContraction = true -- a real rounding boundary every
  // lane's own fma-walk (walkFmaSumProduct/admitFmaSum/decideFmaPairing)
  // honors unconditionally, ahead of and regardless of its own
  // NativeFmaPolicy, including a CONTRACT_ONE_PRODUCT lane at F32/F64 (
  // storageRoundTransparent alone would not forbid contraction there --
  // admitFmaSum/decideFmaPairing check node.noContraction first, before any
  // lane policy at all).
  bool mapMaterialized = false;
  // True when `map` (or `finalize`) reaches ExprOp::REDUCE_POSITION: the caller (KernelTemplates.h's
  // foldStep / emittedPass's mapAndReduce) must bind the lane's own reduceFoldPosition before calling
  // e.map() for this pass, and clear it after. Set by matchPositionProgram (FIRST_MATCH/LAST_MATCH's
  // central expansion); false (the default) for every other pass, which never computes a position tensor
  // it does not need.
  bool needsReducePosition = false;
  // The type this pass maps, folds and finalizes in when it is not the
  // program's own compute type: a MOMENTS pass inside a normalization folds
  // SummaryStatsData's DOUBLE (n, mean, M2) whatever the row's type, as
  // layer_norm_bp's native varianceAlongDimension does. The pass runs in an
  // accumulator region (KernelTemplates.h's AccumulatorRegion): its operands
  // cross in from the program's compute type and its value crosses back.
  // UNKNOWN (the default): the program's own binding -- a REDUCE program binds
  // its whole dispatch to its contract's accumulatorType, DOUBLE for MOMENTS
  // (reduceProgramOf), so its passes need no region.
  DataType accumulator = DataType::UNKNOWN;
  // True when this pass mirrors a native reduce op that follows ADR-0182's NaN-first rule (reduce_max / reduce_min /
  // reduce_amax / reduce_amin / reduce_norm_max, and reduce_logsumexp's row max, whose native op calls reduce::Max): the
  // value MAX/MIN update keeps the FIRST NaN it meets, with its exact bits, instead of skipping it. False (the default)
  // keeps the skip update every other MAX/MIN pass folds with -- softmax / log_softmax / attention row maxes mirror native
  // folds of their own, and softmax's NaN -> -inf stabilizer (RowSoftmaxTemplates.h rowSoftmaxMaxCandidate) stays decoupled.
  // Read by reduceStepOf(pass) / passGraphsPerSlotOf; meaningless for any other monoid.
  bool nanFirst = false;
};

ReducePass reducePass(ReduceMonoid monoid, double start, ExprGraph map, ExprGraph finalize,
                       bool mapMaterialized = false);

// The one MOMENTS pass layout (ReduceMonoid::MOMENTS): slot 0 n as a SUM of
// 1s, extras mean and M2 over stream 0, every slot starting at
// SummaryStatsData::initialize()'s 0. `finalize` reads INPUT(1) the count,
// INPUT(2) mean, INPUT(3) M2 (momentsVariance). Shared by the variance /
// standard deviation REDUCE rows and layer_norm_bp's variance pass.
ReducePass momentsPass(ExprGraph finalize);

// The native fold of a value accumulator (the pass's own, or one of its
// extras'), for a lane that accumulates element by element in the native
// kernels' order. Every lane's partial starts at its own start; the kernels
// update the partials with the monoid's update and merge them, in their tree,
// with that same update.
//  - step: the update of an accumulator with one element, the map inlined so a
//    lane sees the product a sum contracts with (norm2's acc + x * x). The
//    accumulator shifts the map's own inputs by 1: INPUT(0) = accumulator,
//    INPUT(1 + s) = stream s, INPUT(1 + S + q) = r_q.
//  - merge: the update of the lower partial, INPUT(0), with the upper one,
//    INPUT(1).
// SUM and PROD update as acc + m and acc * m, MAX and MIN as sdMax(m, acc) and
// sdMin(m, acc); a nanFirst MAX/MIN pass updates as nanFirstExtreme(acc, m)
// (the first NaN wins, ADR-0182). An index monoid folds positions, not values:
// neither exists.
// The (monoid, map) overload lets a ReducePass's extras build their own step
// without a throwaway ReducePass; reduceStepOf(pass) delegates to it.
ExprGraph reduceStepOf(const ReducePass& pass);
ExprGraph reduceStepOf(ReduceMonoid monoid, const ExprGraph& map);
ExprGraph reduceMergeOf(ReduceMonoid monoid);

// The same two, generalized to a FoldState of `totalSlots` coupled values
// (MOMENTS's (n, mean, M2), see below): every slot's step reads INPUT(0 ..
// totalSlots - 1) = the state tuple before this element (this slot's own
// prior value is INPUT(mySlot)), INPUT(totalSlots + i) = map's own i-th
// input (a stream or an earlier pass's value); every slot's merge reads
// INPUT(0 .. totalSlots - 1) = the lower partial's tuple, INPUT(totalSlots +
// 0 .. 2 * totalSlots - 1) = the upper partial's (this slot's own values are
// INPUT(mySlot) and INPUT(totalSlots + mySlot)). totalSlots == 1 (every
// non-MOMENTS monoid today) reduces exactly to the two calls above -- they
// delegate to these with mySlot = 0, totalSlots = 1, so an uncoupled slot's
// graph is unchanged whether or not it is folded beside other slots; it
// simply never reads a position past its own. A coupled slot reads whichever
// of the other slots' positions its own update needs and leaves the rest
// unread, same as any ExprGraph a caller binds by position, not by which
// inputs happen to be referenced (KernelExprMlirEmitter's admission only
// requires at least as many inputs as the graph's own inputArity()).
// mapMaterialized: see ReducePass::mapMaterialized above -- defaults false
// (today's acc + map(element) step) for every caller that does not pass a
// ReducePass whose own field is set, so no existing call site's step graph
// changes.
// nanFirst: see ReducePass::nanFirst; defaults false, so no existing call site's
// graph changes (KernelTemplates.h's online-softmax slot 0 keeps the skip update).
ExprGraph reduceStepOf(ReduceMonoid monoid, const ExprGraph& map, int mySlot, int totalSlots,
                       bool mapMaterialized = false, bool nanFirst = false);
ExprGraph reduceMergeOf(ReduceMonoid monoid, int mySlot, int totalSlots, bool nanFirst = false);

// The subtree of `src` at node `root`, rebuilt in `out` with each INPUT(i)
// leaf renumbered to INPUT(inputMap[i]); the copy's root. The primitive
// reduceStepOf's (monoid, map, mySlot, totalSlots) overload above uses
// internally to shift a map's own inputs past the state tuple -- exposed
// here (impl/ReduceContract.cpp defines it with external linkage, not
// anonymous-namespace-local like most of that file's helpers) because
// KernelTemplates.h's onlineSoftmaxPassGraphs() needs the same shift for its
// mass slot, whose update reads the WHOLE (max, mass) tuple
// (onlineSoftmaxMergeMass above), not just its own slot -- reduceStepOf's
// own reduceUpdate(monoid, acc, m) call has no way to express that (it
// throws for ReduceMonoid::ONLINE_SOFTMAX, same as it does for MOMENTS).
Expr copySubtreeInto(ExprGraph& out, const ExprGraph& src, int32_t root, const std::vector<int32_t>& inputMap);

// The MOMENTS monoid (see ReduceMonoid::MOMENTS above): a direct,
// expression-for-expression port of native's
// SummaryStatsReduce::update() (summarystatsreduce.h:200-223), restricted to
// the lines that feed mean and M2 (n, delta, mean, M2 -- never
// delta3/delta4/M3/M4, which feed only skewness and kurtosis and never flow
// back into mean or M2, so omitting them changes no bit of this path).
// update()'s own form, (long) casts included (n is a double that only ever
// holds a whole number of folded elements):
//
//   if (long)x.n == 0 && (long)y.n > 0: return y
//   if (long)x.n > 0 && (long)y.n == 0: return x
//   n     = x.n + y.n
//   delta = y.mean - x.mean
//   mean  = x.mean + delta * y.n / n
//   M2    = (x.M2 + y.M2); M2 += delta * delta * x.n * y.n / n
//
// x.n == 0 && y.n == 0 matches neither short circuit and falls through to
// the general formula, exactly as update() does: delta / 0 and 0 * inf / 0
// make mean and M2 both 0.0 / 0.0 (NaN) -- getValue's own n == 0 check is
// what makes that NaN unobservable downstream (momentsFinalize below), not a
// guard here, so it is reproduced bit for bit, not special-cased away.
//
// nx (x.n) and ny (y.n) are themselves FoldState -- a lane that pads an
// EXPAND geometry's ragged tail folds a different real element count per
// lane (admitGeometry's PassGeometry::padded), so the short circuits above
// are runtime selects over folded data, never a host `if` on a compile-time
// double. Every accumulator this monoid ever merges belongs to a reduction
// whose axes are static for the admitted contract, but *how many real
// elements* a given lane actually folded under that geometry is not.
//
// momentsUpdateMean/momentsUpdateM2 take every operand already extracted as
// an Expr (the caller reads them off whichever FoldState slot positions its
// own graph's INPUT convention uses -- see reduceStepOf/reduceMergeOf's
// (mySlot, totalSlots) overloads and KernelTemplates.h's momentsPassGraphs())
// and return the merged value select()ed exactly as update() dispatches:
// select(x.n > 0 && y.n == 0, x, select(x.n == 0 && y.n > 0, y, general)).
// A step is this same merge with y = SummaryStatsData::initWithValue(element)
// (y.n == 1, y.mean == element, y.M2 == 0) substituted in literally -- y.n's
// *1 and y.M2's +0 are exact IEEE-754 no-ops for every finite, infinite or
// NaN operand, so inlining the literal leaf changes no bit versus calling
// update() with a real y; callers pass g.c(1.0) / the element / g.c(0.0) for
// ny / yMean / yM2 rather than a hand-simplified formula.
Expr momentsUpdateMean(Expr nx, Expr xMean, Expr ny, Expr yMean);
Expr momentsUpdateM2(Expr nx, Expr xMean, Expr xM2, Expr ny, Expr yMean, Expr yM2);

// ONLINE_SOFTMAX's merge (see ReduceMonoid::ONLINE_SOFTMAX above): the
// commutative, associative tree-merge of two independent, already-complete
// partial (max, mass) states covering disjoint elements -- the generalization
// of OnlineSoftmaxTemplates.h's onlineSoftmaxFrame/onlineSoftmaxBlend (one
// running accumulator, one new tile, strictly sequential) that a parallel
// REDUCE tree needs. newMax is softmaxRowMax(xMax, yMax); each side's mass
// rescales toward it by exp(side - newMax), exactly 1.0 (never
// exp(-inf - -inf) = NaN) when that side's own max already equals newMax --
// which also covers the side being softmaxMaskedScore() (-inf) when newMax is
// too (both partials empty/fully masked): softmaxMaskedScore is a lane's own
// -inf, so -inf == -inf is true there, same IEEE guard onlineSoftmaxFrame's
// own "unchanged" check relies on.
Expr onlineSoftmaxMergeMax(Expr xMax, Expr yMax);
Expr onlineSoftmaxMergeMass(Expr xMax, Expr xMass, Expr yMax, Expr yMass);

// The headDim-wide P@V accumulator slot ATTENTION's row program couples to
// the (max, mass) pair above: merging two partials' accumulator slot e is
// the same rescale-both-sides shape as the mass merge, each side scaled by
// onlineSoftmaxMergeMass's own per-side rescale factor (not a fresh re-weigh
// by softmaxWeight -- that only ever applies to a freshly folded ELEMENT's
// step, never to a MERGE of two already-weighted partial accumulators).
// xRescale/yRescale are exp(xMax - newMax) / exp(yMax - newMax) with the same
// NaN guard as onlineSoftmaxMergeMass, exposed separately so a caller folding
// several accumulator slots beside one (max, mass) pair computes each
// rescale once and reuses it, rather than re-deriving it per slot.
Expr onlineSoftmaxRescaleToward(Expr side, Expr newMax);

// A direct port of SummaryStatsVariance::getValue / SummaryStatsStandardDeviation
// ::getValue (ops/ops.h:2343-2376), through SummaryStatsData::variance() /
// varianceBiasCorrected() (loops/summarystatsreduce.h:95-113). INPUT convention
// matches finalizePass's generic one (ReducePass's own accumulator, then the
// geometry count, then each extra in order): INPUT(0) = the MOMENTS pass's own
// slot 0 (n again, unused here -- finalize reads the geometry's INPUT(1) count
// instead, which holds the same value once every real element has been
// folded), INPUT(1) = element count, INPUT(2) = mean (extras[0]), INPUT(3) = M2
// (extras[1]); scalarParam(0) = bias correction (0 or 1, the row's scalar
// param, read as biasCorrected, never as an INPUT position).
//
// variance()/varianceBiasCorrected() each check, in this order: n == 0 (NaN,
// checked before n <= 1 so it wins even though n == 0 also satisfies n <= 1);
// mean not finite, i.e. an Inf/NaN element was folded (NaN, wins over n <= 1
// regardless of n); n <= 1, i.e. exactly one folded element (the literal 0.0,
// not a computed M2 / n -- M2 is exactly 0.0 there unless the non-finite-mean
// branch already caught it, so the two are bit-identical anyway); else M2 /
// n for variance(), M2 / (n - 1) for varianceBiasCorrected(). Both NaNs are
// built by an actual 0.0 / 0.0, never a literal CONST_F NaN -- KernelExpr.cpp's
// validate() rejects a NaN constant outright.
//
// getValue: ret = storageRound(varianceBiasCorrected()) (the Z cast
// getValue's own static_cast<Z> performs before comparing); ret < 0.0 falls
// back to variance(); else ret stands. Not bias-corrected: variance()
// directly, no fallback. standardDeviation additionally takes
// sd_sqrt<double, Z> of that value, and sd_sqrt<X, Z> (math/templatemath.h)
// evaluates in math_eval_t<double, Z> = double, rounding the root to Z once:
// the graph is sqrt(value), where only the bias-corrected ret was already
// rounded to Z (getValue's own cast) and variance() reaches the root unrounded.
ExprGraph momentsFinalize(bool standardDeviation);

// The value momentsFinalize(false) roots: SummaryStatsVariance::getValue over
// a MOMENTS pass's (n, mean, M2), bias-corrected when `biasCorrected` > 0.5.
// The one variance every program reading native's Welford statistics shares
// (the STATS / reduce_variance rows, and layer_norm_bp's
// varianceAlongDimension).
Expr momentsVariance(ExprGraph& g, const Expr& n, const Expr& mean, const Expr& m2, const Expr& biasCorrected);

// The graph whose root is body(g), for authoring a program's maps and finalizes.
template <typename Body>
ExprGraph exprGraphOf(Body&& body) {
  ExprGraph g;
  g.setRoot(body(g));
  return g;
}

struct ReduceContract {
  std::string reason;
  const KernelSpec* row = nullptr;
  // Source of each data operand, one per stream, for an ordinary (non-member)
  // reduction: input i is source i (dispatch-local; output k is source
  // slot.inputs.size() + k). dataSrcs.size() == 1
  // for every row except the 8 LEGACY_REDUCE3 identities (ManhattanDistance,
  // EuclideanDistance, CosineSimilarity, Dot, EqualsWithEps, CosineDistance,
  // JaccardDistance, SimpleHammingDistance), whose two coequal streams (x, y)
  // both bind here (reduce3Pair, ADR-0141 extension).
  // A staged MATMUL row's REDUCE-kind member part (RowDispatch::matmulParts,
  // dora_matmul_bp's rowsum(G (*) dir) -- lokr_matmul_bp's dLdBa/dLdC turned
  // out to be plain GEMM contractions instead (dLdBa = C_as_[1,F] @
  // dLdKron_as_[F,D], dLdC = dLdKron_as_[F,D] @ ba_as_[D,1]), so they never
  // reach this struct -- instead encodes a stream as a PRIOR part/combine's
  // scratch result, using the
  // identical EXTENDED-INDEX convention MatmulAddressing::leftInput/
  // rightInputs/paramInputs already use (RowDispatch.h's
  // matmulOperandIsScratch/matmulScratchOrdinal/matmulScratchEncode, the ONE
  // predicate both read): index >= the parent row's real slot.inputs.size()
  // is scratch ordinal index - realCount; every ordinary index (< realCount)
  // keeps its existing meaning.
  std::vector<int> dataSrcs;
  int outSlot = 0;
  // -1 (default): this pass writes the real plan output at outSlot, exactly
  // as every non-member reduction always has. >= 0 is a scratch ordinal
  // (the SAME matmulOperandIsScratch/matmulScratchOrdinal/matmulScratchEncode
  // convention and the SAME scratch pool a staged MATMUL part/combine reads
  // and writes, RowDispatch.h:401-403) this pass writes into instead of a
  // real output -- dora_matmul_bp's G (*) dir product this rowsum reduces is
  // itself scratch the producing combine wrote, never a real output.
  int outputScratch = -1;
  // The axes come from input 1's values rather than the args; a kernel lane
  // that bakes its axes must see that source hold the same values every run.
  bool axesFromInput = false;
  int axesSrc = 0;
  // Each data operand's shape, aligned with dataSrcs (same size).
  std::vector<std::vector<LongType>> inputShapes;
  // Reduced axes, ascending and distinct. Every axis when the op reduces all.
  std::vector<int> axes;
  bool keepDims = false;
  // The op's value shape: the input shape less the reduced axes, or with them
  // kept as size 1.
  std::vector<LongType> outputShape;
  // Elements reduced into each output element (0 when a reduced axis is empty).
  LongType count = 0;
  // A wired axes input with no values: the op returns its input unchanged
  // (TF/ONNX noop_with_empty_axes), not a reduction.
  bool identity = false;
  DataType inputType = DataType::UNKNOWN, outputType = DataType::UNKNOWN;
  // The native kernel's InterType, which every value pass maps, folds, merges and
  // finalizes in; only the final store narrows to outputType. HALF and BFLOAT16
  // widen to FLOAT32 (ops/op_types.h AggregateType): reduce_same folds in its
  // input's, reduce_float in its output's, an index reduction compares in its
  // input's, and SummaryStatsReduce (variance, standard deviation) in DOUBLE.
  // A value reduction to an integer or bool output folds in that output type.
  DataType accumulatorType = DataType::UNKNOWN;
  // The data operand converts to the output's type before the program reads it: the row's signature covering
  // (inputType) -> outputType computes in the OUTPUT type over an input of another type (NormMax's
  // sd_abs<Z, Z>(static_cast<Z>(x)), ops.h positionalNormMaxValue: a DOUBLE x rounds once into a HALF/BFLOAT16 Z).
  // Each element is NARROWed to outputType and WIDENed from it (KernelTemplates.h's reduceElementValue), as
  // NormContract::inputViaOutput reads a normalization's data operand.
  bool inputViaOutput = false;
  // Values of the programs' scalar params (variance: bias correction 0 or 1).
  std::vector<double> scalars;
  bool supported() const { return reason.empty(); }
};

struct ReduceProgram {
  std::string error;
  std::vector<ReducePass> passes;
  bool ok() const { return error.empty(); }
};

// The contract of the reduction op `slot` describes, identified by its op-table
// row. Axes given as input 1 are read from that operand's values, which must be
// held by the descriptor (SlotOperand::holdsValues) and stable across runs: a
// constant or a keyed shape control. Any other axes source puts the slot outside
// the token.
ReduceContract describeReduceContract(const SlotDescriptor& slot);

// Number of outputs a REDUCTION row produces: row.reduceOutputRows.size() for
// a multi-output row (moments-style), 1 for every ordinary reduction row.
int reduceOutputCount(const KernelSpec& row);

// A multi-output row is admitted per member by the central dispatcher alone:
// dispatchSlot describes one ReduceContract per output (RowDispatch::reduceOutputs,
// describeReduceOutputContract) and admitDispatch runs each through the lane's tables.
// No lane runs its own per-member probe.

// describeReduceContract's counterpart for a multi-output REDUCTION row
// (moments-style: row.reduceOutputRows is non-empty). Axes/keepDims/bias
// decode is identical to describeReduceContract and always reads row's OWN
// reduceArgs; output is the member row named by row.reduceOutputRows[output]
// (resolved through the registry), which supplies the reduce program and
// accumulator/value/output dtype for that one output. outSlot is
// slot.inputs.size() + output. Calling this with output == 0 on an ordinary
// (single-output) row is equivalent to describeReduceContract.
ReduceContract describeReduceOutputContract(const SlotDescriptor& slot, int output);

// The slot-free core of describeReduceContract: axis normalization, output
// shape/count derivation and the scalar params, given the data operand's
// resolved type and shape, the reduction's already-resolved raw axes (from
// iArgs, or already read from a held operand's values -- never re-read here),
// the op's keepDims/biasCorrected/index/legacyStats/lastAxis flags and the
// output's resolved type/shape/length. describeReduceContract resolves those
// values from the slot descriptor and calls this for everything after; a lane
// that already holds the identical resolved values with no slot in scope -- a
// Vulkan MLIR pass reading its own stamped attributes, the way
// planKernelExprMap's callers do -- builds the identical contract through this
// function alone. Wiring-only bookkeeping (dataSrcs, outSlot, axesFromInput,
// axesSrc, inputShapes) is left at its default; a caller with slot wiring
// overlays it afterward, the way describeReduceContract does.
ReduceContract describeReduceContractCore(const KernelSpec* row, DataType inputType,
                                          const std::vector<LongType>& inputShape,
                                          const std::vector<LongType>& rawAxes, bool emptyIsIdentity,
                                          bool keepDims, bool biasCorrected, bool indexReduction,
                                          bool legacyStats, bool lastAxis, DataType declaredIndexOutputType,
                                          DataType outputType, const std::vector<LongType>& outputShape,
                                          LongType outputLength);

// Empty when the reduction's axes are the same at every execution, decided from
// the slot descriptor alone: the axes come from iArgs, or input 1 holds its
// values (SlotOperand::holdsValues). describeReduceContract applies the same
// rule; backend admission asks it before any array is bound.
std::string reduceAxesAdmissionReason(const SlotDescriptor& slot);

// The passes of a reduction row: the monoid form of its triple, or its
// ReduceArgSpec expansion. An error when the row has neither.
ReduceProgram reduceProgramOf(const KernelSpec& row);

// The ambient compute type the dispatcher must bind the whole lane to for
// `contract`'s reduction: ordinarily the contract's own accumulatorType (the
// fold's carrier doubles as the map's compute, as every non-predicate
// reduction does). The one exception is a predicate fold (reduce_bool family:
// Any/All/IsFinite/IsInfOrNan/IsNan/IsInf/IsPositive/IsNegative) over a
// non-BOOL input: its accumulatorType is BOOL (the {0,1} indicator the fold
// carries, describeReduceContractCore's comment above), but the predicate
// itself must still evaluate against the ORIGINAL numeric value, so the
// ambient here is the input's own numeric compute type instead (INT32 for a
// narrower integer, the WIDEN_HALF_BF16 float policy otherwise). Binding the
// whole lane to accumulatorType in that one case is exactly what collapsed
// every element to a truth value before the predicate ever ran (see
// RowDispatchSelect.cpp's describeReduceFamily, the only caller that binds
// the dispatcher to this).
//
// This is deliberately NOT wired through ReducePass::accumulator /
// AccumulatorRegion: that mechanism's crossing primitives
// (intoAccumulatorRegion/outOfAccumulatorRegion, KernelTemplates.h) WIDEN an
// operand from the program's ambient compute into the region's compute
// *before* the pass's own map runs, which is only sound when the region is a
// safe upcast of the ambient (MOMENTS's FLOAT32 ambient -> DOUBLE region, an
// exact widen). Routing this predicate-fold case through that same crossing
// would WIDEN the input's real numeric ambient *down* into a BOOL region
// before the predicate's own map ever saw it -- reintroducing the exact
// truth-collapse this function exists to avoid, just one call frame later.
// Binding the whole dispatch to this ambient instead keeps the predicate's
// map, its MAX/MIN fold over the resulting {0.0, 1.0} indicator, and the
// final truthy() finalize all in the same numeric type throughout, which is
// bit-for-bit equivalent to folding the indicator in BOOL (it only ever holds
// exactly 0 or 1) without ever needing a second region.
DataType reduceAmbientCompute(const ReduceContract& contract);

// reduceProgramOf(*contract.row), with every pass's and extra's monoid
// resolved for contract.accumulatorType: a BOOL accumulator turns SUM
// into MAX and PROD into MIN, since native AggregateType<bool> is bool
// itself (op_types.h) and a wrapping bool += would re-truncate on every
// step, while MAX/MIN over {false, true} are exactly OR/AND (false <= true
// makes max == OR, min == AND). A resolved pass's/extra's `start` is
// rewritten to the new monoid's identity when it already held the old
// monoid's identity (reduceMonoidIdentity); a non-identity start under a
// resolved SUM/PROD is a program error instead of a silently wrong answer --
// no such row exists today, so the error is truthful, never reachable. Every
// non-BOOL accumulator (the overwhelming majority of callers) gets back the
// exact same program as the row-only overload: this is the one place a
// contract-aware lane caller should call instead of reduceProgramOf(row),
// everywhere a ReduceContract is already in scope (KernelTemplates.h's
// admitReduce/emitReduce/admitStreamedReduce/emitStreamedReduce and every
// lane's own per-dtype admission/emission). A registration/coverage caller
// with no contract (KernelSpec.cpp, KernelLaneCoverage.cpp/.h,
// KernelTemplates.h's rowSuppliedOp) stays on the row-only overload above.
ReduceProgram reduceProgramOf(const ReduceContract& contract);

// Whether `monoid`, accumulating in `accumulatorType`, has more than one
// possible exact value depending on fold order -- the ADR-0141 raw-bit
// contract: a backend lowering to its own primitive, in whatever
// order its own kernel folds, cannot promise native's bit pattern unless the
// fold is associative under rounding. SUM and PROD are associative only in
// exact (ring) arithmetic; floating addition/multiplication is not
// associative under rounding, so a floating accumulator makes them
// association-sensitive. An integer or bool accumulator's SUM/PROD is exact
// native modular arithmetic -- associative regardless of fold order or of
// whether the value overflows the declared width (wraps the same way no
// matter which two partials combine first) -- so it is never association-
// sensitive by this predicate; a backend that cannot reproduce that wrap
// exactly (saturating instead of wrapping, or computing in a narrower exact
// range than the declared width) has a *different* bug (classes B/C:
// wrap-not-saturate, exact-unsigned-conversion), not an association one.
// MAX/MIN are idempotent selections -- one answer regardless of order --
// and ARGMAX/ARGMIN select a position, not a value: neither is ever
// association-sensitive. MOMENTS is deliberately not classified here: its
// online (n, mean, M2) FoldState is already routed to native supply by its
// own unconditional check (every lane's openVino/Acl/Nnapi/MlxReduction
// NeedsNativeSupply), so it never reaches this predicate as a plain
// SUM/PROD pass.
bool reduceMonoidAssociationSensitive(ReduceMonoid monoid, DataType accumulatorType);

// Whether any of `passes` (a ReduceProgram's own, or a NormProgram's -- both
// are std::vector<ReducePass>) is association-sensitive under
// `accumulatorType` (reduceMonoidAssociationSensitive, above), including
// each pass's own extras. The ONE shared predicate every lane's REDUCE/
// NORMALIZATION admission and emission calls -- never reimplemented per lane
// (ADR-0141). NormProgram's accumulator is always floating
// (FLOAT32 or DOUBLE, NormContract.h), so a caller describing a
// NORMALIZATION program's sensitivity may pass DataType::FLOAT32 as a
// representative floating accumulatorType rather than a per-call resolved
// one -- the predicate only inspects whether accumulatorType is floating,
// never its exact width.
bool reduceAssociationSensitive(const std::vector<ReducePass>& passes, DataType accumulatorType);

// The monoid form of one (init, combine, finalize) triple: combine must be
// acc + m, acc * m, sdMax(m, acc) or sdMin(m, acc) with m not reading the
// accumulator, and init a constant. sdMax(acc, m) is not a monoid (a NaN
// element replaces the accumulator until the next element), nor is the
// NaN-propagating MAX node a native reduction.
ReduceProgram reduceProgramOfTriple(const ReductionTripleSpec& triple);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_REDUCECONTRACT_H
