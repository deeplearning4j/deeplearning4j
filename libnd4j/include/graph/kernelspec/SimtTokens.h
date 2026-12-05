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

#ifndef LIBND4J_KERNELSPEC_SIMTTOKENS_H
#define LIBND4J_KERNELSPEC_SIMTTOKENS_H

// Backend-neutral SIMT realization of the ADR-0141 tensor tokens
// (KernelTemplates.h: HALVES, CHUNK, LOOP, BELOW, SELECT, PRECEDES, POSITIONS,
// BROADCAST) for backends whose compute model is "a workgroup of invocations,
// each holding its own registers, cooperating through workgroup/shared memory
// and barriers" (Vulkan compute shaders today; CUDA/PTX's block+shared-memory
// model is the same shape, so nvrtc-ptx-lane reuses this header instead of
// re-deriving the same reduction-tree race analysis).
//
// Why this exists: KernelTemplates.h's generic fold machinery (foldTrees,
// streamedFold, gridPass) is written against a Lane whose Value can itself
// carry arbitrarily many logical elements (MLX/Triton: a real tensor/vector
// SSA value). A SIMT backend has no such value — "a tensor of width N" is
// N invocations each holding one scalar. This header is the one place that
// association-preserving cross-invocation exchange is implemented, so every
// SIMT lane reproduces the exact same halving-tree pairing CUDA's native
// kernels use (ReduceOrder in KernelTemplates.h), rather than each backend
// hand-rolling its own (and risking a different, non-bit-exact association).
//
// A SIMT value is a width (how many invocations jointly hold the logical
// tensor this value represents) plus one backend-native register value per
// invocation (SimtTokens never looks inside it; only the Primitives below
// touch it). RESHAPE/BROADCAST-of-a-uniform-value are pure width bookkeeping
// and are not given helpers here — a lane implements them directly.
//
// `Primitives` is the concept a concrete backend supplies. Every member is a
// single mechanical statement; none of them decides ordering, launch
// geometry, or admission — those come from KernelTemplates.h / ReduceOrder.
// Required members (Reg = the backend's native per-invocation value type,
// Idx = the backend's native index/offset value type):
//
//   using Reg = ...;              // one invocation's scalar register value
//   using Idx = ...;               // one invocation's index/offset value
//
//   Idx laneId();                  // this invocation's linear id within the
//                                  // workgroup/block, 0 .. order.lanes - 1
//   Idx constantIdx(int64_t v);    // a compile-time index constant
//   Idx addIdx(Idx a, Idx b);
//   Idx modIdx(Idx a, int64_t m);  // a mod m, m a compile-time constant
//   Idx divIdx(Idx a, int64_t d);  // a div d, d a compile-time constant
//   Reg below(Idx lane, int64_t bound);
//                                  // boolean-as-Reg: lane < bound (used to
//                                  // guard the exchange so inactive
//                                  // invocations never touch the slot a
//                                  // still-active invocation is reading —
//                                  // see "Race safety" below)
//   Reg belowDynamic(Idx a, Idx bound);
//                                  // boolean-as-Reg: a < bound, both operands
//                                  // runtime Idx values (below()'s bound is
//                                  // always a compile-time int64_t, which a
//                                  // LOOP round's own carried value can never
//                                  // be). Only BELOW tokens whose point is
//                                  // itself LOOP-carried need this leaf —
//                                  // e.g. KernelTemplates.h's gridPass, which
//                                  // folds order.blocks partial results into
//                                  // a padded row and on each unrolled round
//                                  // masks by "is this slot's lane index <
//                                  // the current round's block index" to
//                                  // decide which slots already hold an
//                                  // earlier block's result versus which
//                                  // still take this round's. See simtBelow.
//
//   void barrier();                // workgroup-wide execution + memory
//                                  // barrier (e.g. gpu.barrier / __syncthreads)
//
//   // Workgroup/shared scratch, one slot per invocation, sized for `width`
//   // elements of `hint`'s type. `width` is the CURRENT fold level's width
//   // (it shrinks every call: W, W/2, W/4, ... down to 1) and is only a
//   // sizing *hint* — every call within one reduction's fold is addressed by
//   // the same raw, unchanging per-invocation lane id (see exchangeHalf
//   // below), so a lane with a statically-known, fixed workgroup/segment
//   // size (e.g. Vulkan's one-block-per-row schedule) MUST size its buffer
//   // once for that fixed size (the first/widest call) and return the same
//   // buffer unchanged on every later, smaller-width call — sizing down to
//   // the shrinking `width` would make later rounds index out of bounds
//   // against an undersized buffer, since the lane id handed to
//   // scratchStoreGuarded/scratchLoadSelect is never renumbered down to
//   // [0, width). A lane may return the same buffer for repeated calls with
//   // the same (fixed size, hint) — HALVES only ever needs one such buffer
//   // alive at a time per reduction.
//   Scratch scratchFor(int64_t width, const Reg& hint);
//   void scratchStoreGuarded(Scratch s, Idx at, Reg v, Reg guard);
//                                  // store only where `guard` is true;
//                                  // REQUIRED to be a real conditional
//                                  // store (not a predicated-but-always-
//                                  // issued store), see race analysis.
//   Reg scratchLoadSelect(Scratch s, Idx at, Reg guard, Reg otherwise);
//                                  // guard ? load(s[at]) : otherwise, as a
//                                  // single value (an if-expression, or a
//                                  // select over an unconditional in-bounds
//                                  // load — a lane choosing the latter must
//                                  // clamp `at` itself so it never reads out
//                                  // of the scratch buffer's bounds).
//
// `Primitives` additionally supplies whatever the data source needs (reading
// CHUNK's W contiguous elements starting at a given global offset) and the
// scalar merge (ReduceMonoid -> Reg,Reg->Reg); those are backend/op specific
// and are supplied by the concrete TensorLaneTable, not by this header —
// SimtTokens only realizes the cross-invocation exchange.
//
// ───────────────────────────── Race safety ─────────────────────────────────
// exchangeHalf() reproduces CUDA's shared-memory halving tree exactly, but the
// store and the load are guarded by two DIFFERENT conditions, not the same
// one — this is the part a first reading gets wrong, so it is spelled out in
// full below. (This section describes one tile in isolation; see "Segmented
// phases" below for how multiple tiles fold side by side in one workgroup —
// the case every row with a warp-vs-block split, which is most of them,
// actually hits.)
//   stride P = currentWidth / 2
//   participant = lane < currentWidth    // every invocation live THIS level
//   active      = lane < P               // the half that survives into the
//                                         // next level (what the caller's
//                                         // merge keeps as its new value)
//   if (participant) scratch[lane] = value        // participant-guarded store
//   barrier()
//   upper = active ? scratch[lane + P] : value     // active-guarded load
//   barrier()
//   return {lower = value, upper}   // caller merges these; only `active`
//                                    // lanes' merged result feeds the next
//                                    // level (foldTrees halves again)
// The store must be guarded by `participant` (every invocation present at
// this level), NOT by `active` (only the surviving half). Guarding the store
// by `active` was an earlier, incorrect draft of this function: with
// currentWidth = 8 and P = 4, `active` (lane < 4) excludes lanes 4-7 entirely,
// so they would never store — and invocation 0's subsequent load of
// scratch[0 + 4] would then read never-written memory. `emitSegmentedTreeReduce`
// in VulkanOpLowerings.cpp (the existing, proven, non-token-decomposed
// CUDA-style tree this header generalizes) avoids this failure mode with a
// separate, unconditional seed store of every lane's value into scratch
// BEFORE its per-round loop begins, so every round's store inside that loop
// only ever needs to refresh the surviving half. exchangeHalf() has no
// separate seed step — each call already knows its own level's full width via
// `value.width` — so it reproduces the same effect by storing under
// `participant` on every call, not just the first.
// `active` is the correct guard for the LOAD (and for what the caller
// keeps): only the surviving half ever reads a partner's value or carries a
// result into the next level; the eliminated half's "upper" return value is
// never used by foldTrees.
//
// Two barriers per exchangeHalf() call, one fold level per call — the caller
// (a TensorLaneTable's HALVES statement) runs this once per level; the
// log2(width) outer loop over levels is KernelTemplates.h's foldTrees, not
// this header's concern.
//
// ────────────────────────── Segmented phases ────────────────────────────────
// ReduceOrder{lanes, group, blocks} names TWO tiers whenever group < lanes
// (the common case: ReduceBlock.cpp's softmax/layer_norm/rms_norm rows all
// set group = 32, the warp width, with lanes = 256/512/1024 — groups =
// lanes/group = 8/16/32, never 1). The native kernel folds each 32-wide warp
// independently first (warp shuffle), THEN folds the `groups` per-warp
// partials together (one more tree, read through shared memory). This is
// exactly what KernelTemplates.h's foldTrees does: it reshapes the value to
// [groups, group], halves the trailing "group" axis to 1 (one call per
// level — the within-warp phase), reshapes away that now-trivial axis to
// [groups], then halves the new trailing "groups" axis to 1 (the
// across-warp phase). Only when groups == 1 (ReduceBlock's group == 0 rows,
// e.g. the plain reduce/index-reduce kernels) does foldTrees skip the
// second phase entirely and this degenerates to the single flat tree the
// "Race safety" section above describes in isolation.
//
// A SimtValue tracks which tier it is mid-fold through three fields, not
// one (see SimtValue below): `width` (this level's remaining span, halves
// every exchangeHalf() call), `phaseWidth` (the tier's STARTING span —
// group for the within-warp phase, groups for the across-warp phase — fixed
// for every call within one phase) and `unit` (the raw invocation-id
// spacing between two logically-adjacent elements of this phase — 1 for the
// within-warp phase, since warp lanes are physically contiguous; group for
// the across-warp phase, since only each warp's lane-0 — spaced `group`
// apart — holds a valid post-phase-1 partial).
//
// Why `phaseWidth`, not just `width`, gates the modulo: after the
// within-warp phase's first round (group = 32, stride = 16), the survivors
// are warp-local positions [0, 16) — a sub-range of the warp's ORIGINAL 32
// positions, not a fresh set of 16-wide tiles. Computing a round's local
// index as `lane mod width` (16, the already-halved span) would alias lane
// 16 onto lane 0's tile (16 mod 16 == 0 mod 16) and incorrectly revive a
// dead lane. Computing it as `(lane / unit) mod phaseWidth` (mod 32, fixed
// for the whole phase) keeps every round's survivors correctly confined to
// their original 32-wide warp.
//
// A lane's RESHAPE statement sets the new phase's (width, phaseWidth, unit)
// from the target shape and the row's fixed `orderLanes` (ReduceOrder::lanes
// / the normalization's own order) via `simtReshape` below — the register
// itself never moves; only which axis is now "active" changes.
//
// gridPass's multi-block merge (ReduceOrder::blocks > 1, very long all-axes
// reductions) folds yet another, outer tier — the per-block partials — which
// this header does not yet cover; a lane reaching it needs a third phase on
// top of the above, documented separately when that row is wired.

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <graph/kernelspec/KernelExprEmitter.h>
#include <system/common.h>

namespace sd {
namespace kernelspec {

// Defined by ReduceContract.h.
enum class ReduceMonoid : uint8_t;

// A SIMT-distributed value, one scalar per invocation in `reg`. See
// "Segmented phases" above for why this is three fields, not one:
//   width      — this fold level's remaining span; halves every
//                exchangeHalf() call (W, W/2, W/4, ... down to 1).
//   phaseWidth — the CURRENT phase's starting span, fixed across every
//                exchangeHalf() call within that phase (group for the
//                within-warp phase, groups for the across-warp phase).
//                Equals width before the phase's first fold.
//   unit       — the raw invocation-id spacing between two logically
//                adjacent elements of this phase (1 within a warp; group
//                once folding moves to the across-warp phase).
// width == 1 means the phase's leader holds its reduced scalar. Eliminated
// invocations need not hold that value: HALVES keeps their registers only to
// avoid out-of-bounds partner reads. A BROADCAST from a fully folded scalar
// must publish the canonical invocation-0 value (broadcastFolded below);
// RESHAPE alone is only phase bookkeeping, never a cross-invocation copy.
//   uniform    — every invocation provably holds the same register: a
//                constant, a published value, a LOOP round, a width-1 read
//                of one position, or a statement over only such values. A
//                uniform width-1 value broadcasts without publishing.
template <typename Reg>
struct SimtValue {
  Reg reg{};
  int64_t width = 1;
  int64_t phaseWidth = 1;
  int64_t unit = 1;
  bool uniform = false;
};

// RESHAPE for a SIMT value, shared by every lane built on this header (no
// data movement — the register is carried through unchanged; only which
// axis the next exchangeHalf() treats as active changes). `shape` is the
// token's target shape (Emitter::reshape's `args.shape`); `orderLanes` is
// the row's fixed ReduceOrder/NormOrder lanes count (the workgroup width
// the whole fold runs in, constant for every call of one pass).
//
// newWidth = newPhaseWidth = the trailing axis's size (1 for an empty
// shape — a fully-reduced scalar). newUnit = orderLanes / (newWidth times
// the product of every other axis) — derivable from the shape alone
// because every shape foldTrees/streamedFold ever builds is a group/groups
// (or lead/width) factorization of orderLanes, so that product always
// divides orderLanes exactly. Two worked examples (group = 32, lanes =
// 256, groups = 8):
//   reshape [256] -> [8, 32]: newWidth = 32, outer = 8,
//                              newUnit = 256 / (32*8) = 1  (within-warp)
//   reshape [8, 1] -> [8]:    newWidth = 8,  outer = 1,
//                              newUnit = 256 / (8*1)  = 32 (across-warp)
template <typename Reg>
SimtValue<Reg> simtReshape(const Reg& reg, const std::vector<int64_t>& shape, int64_t orderLanes,
                           bool uniform = false) {
  int64_t newWidth = shape.empty() ? 1 : shape.back();
  if (newWidth < 1) newWidth = 1;
  int64_t outer = 1;
  for (size_t i = 0; i + 1 < shape.size(); ++i) {
    const int64_t dim = shape[i] < 1 ? 1 : shape[i];
    outer *= dim;
  }
  int64_t newUnit = orderLanes / (newWidth * outer);
  if (newUnit < 1) newUnit = 1;
  return SimtValue<Reg>{reg, newWidth, newWidth, newUnit, uniform};
}

// One halving-tree level: splits `value` (width W) into the lower [0, W/2)
// and upper [W/2, W) halves, returning each as a SimtValue of width W/2 whose
// `reg` is this invocation's element of that half (lower: unchanged; upper:
// the partner invocation's register, fetched through scratch memory). The
// caller merges lower and upper itself (ReduceMonoid's scalar op) — this
// function only performs the cross-invocation exchange, never the combine,
// so it has no dependency on which monoid is folding.
template <typename Primitives, typename Reg>
SimtValue<Reg> exchangeHalf(Primitives& p, const SimtValue<Reg>& value) {
  using Idx = typename Primitives::Idx;
  if (value.width < 2) {
    // A width-1 value has no partner left; every invocation already holds
    // the final scalar. Only a caller that mis-tracks width reaches here.
    return SimtValue<Reg>{value.reg, value.width, value.phaseWidth, value.unit};
  }
  const int64_t stride = value.width / 2;
  Idx lane = p.laneId();
  // This invocation's position within its own phase-tile (0 .. phaseWidth
  // - 1). Must use `phaseWidth` (fixed for the whole phase), not the
  // already-halved `width` — see "Segmented phases" above for why using
  // the shrinking width here would alias a subsequent round's dead lanes back
  // onto a live tile.
  Idx localIndex = p.modIdx(p.divIdx(lane, value.unit), value.phaseWidth);
  // `participant`: every invocation that is one of this phase's tile
  // representatives (every invocation when unit == 1; every unit'th
  // invocation otherwise — guards the store, see "Race safety" above).
  Reg participant = p.below(p.modIdx(lane, value.unit), 1);
  // `active`: the half that survives into the next level (guards the load
  // and is what the caller carries forward).
  Reg active = p.below(localIndex, stride);
  auto scratch = p.scratchFor(value.width, value.reg);
  p.scratchStoreGuarded(scratch, lane, value.reg, participant);
  p.barrier();
  Idx other = p.addIdx(lane, p.constantIdx(stride * value.unit));
  Reg upper = p.scratchLoadSelect(scratch, other, active, value.reg);
  p.barrier();
  return SimtValue<Reg>{upper, stride, value.phaseWidth, value.unit};
}

// exchangeHalf at the level a HALVING_LOOP round names: `value` keeps its
// phase's width on every level (a loop carries one shape), and the level's
// stride is the runtime index `stride` -- (width / 2) >> round -- with
// `strideLanes` = stride · unit. The store, the load and their guards are
// exchangeHalf's: every phase representative stores, the invocations below
// the stride read their partner `stride` positions up, every other one keeps
// its own register, two barriers bracket the exchange. Round r therefore
// pairs exactly the positions the unrolled level of span (width >> r) pairs,
// and the eliminated positions hold what that level leaves them, so the
// caller's merge folds in the same association, bit for bit.
template <typename Primitives, typename Reg>
SimtValue<Reg> exchangeAtStride(Primitives& p, const SimtValue<Reg>& value, typename Primitives::Idx stride,
                                typename Primitives::Idx strideLanes) {
  using Idx = typename Primitives::Idx;
  Idx lane = p.laneId();
  Idx localIndex = p.modIdx(p.divIdx(lane, value.unit), value.phaseWidth);
  Reg participant = p.below(p.modIdx(lane, value.unit), 1);
  Reg active = p.belowDynamic(localIndex, stride);
  auto scratch = p.scratchFor(value.width, value.reg);
  p.scratchStoreGuarded(scratch, lane, value.reg, participant);
  p.barrier();
  Reg upper = p.scratchLoadSelect(scratch, p.addIdx(lane, strideLanes), active, value.reg);
  p.barrier();
  return SimtValue<Reg>{upper, value.width, value.phaseWidth, value.unit};
}

// Convenience: one full halving-tree fold of `value` down to width 1, calling
// `combine(lowerReg, upperReg) -> mergedReg` once per level. Equivalent to
// repeated HALVES + the lane's scalar merge, inlined here only because every
// SIMT reduction needs exactly this loop and there is no other sensible place
// for a *generic-over-Reg* version of it to live (the per-level decomposition
// above is what a TensorLaneTable's HALVES statement calls directly so that
// KernelTemplates.h's own foldTrees can interleave other tokens — BELOW,
// SELECT, PRECEDES — between levels for index folds and padded rows; this
// helper is for a lane's non-token convenience paths only, e.g. a fixed
// all-SUM/MAX reduction that tracks no position).
//
// This runs a SINGLE phase (no RESHAPE between levels), so it only folds the
// value's own `phaseWidth` worth of elements correctly — the groups == 1
// rows (ReduceBlock's group == 0: the plain reduce/index-reduce kernels).
// A row with a warp-vs-block split (group < lanes, e.g. softmax/
// layer_norm/rms_norm) needs the explicit two-phase sequence (exchangeHalf
// to group == 1, simtReshape, exchangeHalf again to groups == 1) that a
// TensorLaneTable's HALVES/RESHAPE statements run directly; it does not go
// through this convenience helper.
template <typename Primitives, typename Reg, typename Combine>
SimtValue<Reg> foldToScalar(Primitives& p, SimtValue<Reg> value, Combine&& combine) {
  while (value.width > 1) {
    SimtValue<Reg> upper = exchangeHalf(p, value);
    Reg merged = combine(value.reg, upper.reg);
    value = SimtValue<Reg>{merged, upper.width, upper.phaseWidth, upper.unit};
  }
  return value;
}

// Publish the canonical full-row scalar to every invocation that will use
// it. Only invocation 0 survives the complete halving tree; treating the
// other invocations' leftover registers as uniform silently corrupts the
// next pass (e.g. LOGSUMEXP subtracting the preceding MAX). Two barriers
// protect both publication and the subsequent reuse of the same scratch.
template <typename Primitives, typename Reg>
SimtValue<Reg> broadcastFolded(Primitives& p, const SimtValue<Reg>& folded, int64_t originalWidth) {
  auto scratch = p.scratchFor(originalWidth, folded.reg);
  p.scratchStoreGuarded(scratch, p.laneId(), folded.reg, p.below(p.laneId(), 1));
  p.barrier();
  Reg value = p.scratchLoadSelect(scratch, p.constantIdx(0), p.below(p.laneId(), originalWidth), folded.reg);
  p.barrier();
  return SimtValue<Reg>{value, originalWidth, originalWidth, 1, true};
}

// BROADCAST: a width-1 value the invocations do not already share is
// published first; anything else is RESHAPE's bookkeeping. Publishing holds a
// barrier, so it runs only where every invocation of the row runs.
//
// A broadcast onto the value's own trailing extent moves no element, so the
// value keeps its fold phase. Emitter::map broadcasts every merge of a
// halving tree to that level's shape (foldTrees: [groups, span / 2]); such a
// shape is not a factorization of the row's lanes, and re-deriving the phase
// from it would move the next level's partners (a 32-lane tree merged lane l
// with l + 16 on every level).
template <typename Primitives, typename Reg>
SimtValue<Reg> simtBroadcast(Primitives& p, const SimtValue<Reg>& value,
                           const std::vector<int64_t>& shape, int64_t orderLanes) {
  const auto target = simtReshape(value.reg, shape, orderLanes, value.uniform);
  if (value.width == 1 && target.width > 1 && !value.uniform) {
    const auto uniform = broadcastFolded(p, value, orderLanes);
    return simtReshape(uniform.reg, shape, orderLanes, true);
  }
  if (target.width == value.width) return value;
  return target;
}

// WHEN's condition on a SIMT lane (KernelTemplates.h's lowerWhen).
//
// ROW_UNIFORM: one condition every invocation of the row branches on. A value
// the invocations do not already share is published from the row's canonical
// invocation first, so a barrier inside the body is reached by every
// invocation of the row.
template <typename Primitives, typename Reg>
SimtValue<Reg> simtRowUniformCondition(Primitives& p, const SimtValue<Reg>& condition, int64_t orderLanes) {
  if (condition.uniform || orderLanes <= 1) return condition;
  return broadcastFolded(p, condition, orderLanes);
}

// PER_LANE: each invocation branches on its own register. A fully distributed
// value (unit 1, not mid-fold: every invocation holds its own element) is the
// per-lane condition as is -- never invocation 0's value nor "any invocation
// holds". The row's single element (width 1 over a phase spanning the whole
// row: a completed fold, or a scalar-shaped value) is every lane's condition
// and is published exactly as BROADCAST publishes it. A value caught mid-fold
// or spread over fewer elements than invocations has no per-invocation
// condition and is rejected rather than guessed.
template <typename Primitives, typename Reg>
SimtValue<Reg> simtPerLaneCondition(Primitives& p, const SimtValue<Reg>& condition, int64_t orderLanes) {
  if (condition.uniform || orderLanes <= 1) return condition;
  if (condition.unit == 1 && condition.width == condition.phaseWidth) return condition;
  if (condition.width == 1 && condition.unit * condition.phaseWidth == orderLanes)
    return broadcastFolded(p, condition, orderLanes);
  THROW_EXCEPTION("SIMT PER_LANE WHEN: the condition is neither one value per invocation nor the row's single value");
  return condition;
}

// ---------------------------------------------------------------------------
// Generic ExprLaneTable value lift: ExprLaneTable<Inner> (Value = V) ->
// ExprLaneTable<SimtLane<Inner>> (Value = SimtValue<V>).
//
// KernelTemplates.h's KernelLane<Lane> bundles tables.exprs : ExprLaneTable
// <Lane> and tables.tensors : TensorLaneTable<Lane> against the *same*
// Lane, because Emitter<Lane>::map() runs emitExpr(lane, tables.exprs, ...)
// on the identical `lane` instance the tensor-token statements (HALVES,
// CHUNK, ...) run against. A SIMT lane's tensor side necessarily speaks
// SimtValue<Reg> (REDUCE/NORM's per-element scalar programs -- ReduceMonoid
// combine steps, NormProgram prologue/epilogue -- are expression graphs
// walked through the scalar table), so its scalar ExprLaneTable must also
// return SimtValue<Reg>, not the bare Reg an existing non-SIMT scalar table
// (e.g. VulkanOpLowerings.cpp's vulkanExprTable(), Value = mlir::Value)
// returns.
//
// Rather than duplicate such an existing table's statements by hand against
// a new Value type, this lift wraps it: every lifted statement unwraps
// SimtValue<V>::reg from each present operand, forwards to the *inner*
// table's statement for that same ExprOp, and rewraps the result with the
// operands' width. The inner table is reused as-is, unmodified. nvrtc-ptx-
// lane lifts its own existing scalar table the same way once this compiles.
//
// Width here is bookkeeping only, never value broadcasting: a leaf like
// SCALAR_PARAM/CONST_F naturally has width 1 (every invocation already
// holds its own copy of the constant in its own register), and an
// elementwise op combining a width-1 operand with a width-W operand is
// valid without replicating anything -- each invocation just uses whichever
// Reg it was given. The one invariant enforced below is that two operands
// whose width is both > 1 must agree; disagreement is a real association
// bug upstream (in the caller's fold-tree bookkeeping), not something a
// broadcast rule can paper over, so it throws rather than silently picking
// one side.
//
// Requirements on `Lane` (the lifted lane, typically SimtLane<Inner> just
// below, but any type with this shape works):
//   using Value = SimtValue<typename Inner::Value>;
//   int inputCount() const;
//   int scalarCount() const;
//   int integerWidth() const;   // forwards to Inner::integerWidth()
//   SimtShape simtLeafShape(const ExprNode&) const;
//   bool simtLeafUniform(const ExprNode&) const;
//                                // a leaf's shape and uniformity
//   Inner& simtInner() const;   // mutable access even through const Lane&
//                                // (ExprLaneTable::Admission takes
//                                // `const Lane&`); see SimtLane below for
//                                // why this is legal despite Inner often
//                                // holding non-const reference members.
// ---------------------------------------------------------------------------

// (width, phaseWidth, unit) resolved together, not just width: the
// fold-phase bookkeeping a HALVES round needs on its NEXT call (see
// "Segmented phases" above) must keep traveling through every scalar
// e.map() in between (foldStep/foldMerge's combine), or a subsequent round
// would silently fall back to phaseWidth/unit's aggregate-init defaults
// (1, 1) and alias dead lanes back onto a live tile -- exactly the bug
// the width-only version of this resolution had. Declared at namespace
// scope (not inside detail below) because SimtLane::simtLeafShape, outside
// detail, returns it too.
struct SimtShape {
  int64_t width = 1;
  int64_t phaseWidth = 1;
  int64_t unit = 1;
};

namespace detail {

template <typename V>
SimtShape simtResolveShape(const SimtValue<V>* a, const SimtValue<V>* b, const SimtValue<V>* c) {
  SimtShape resolved;
  const SimtValue<V>* operands[3] = {a, b, c};
  for (const SimtValue<V>* operand : operands) {
    if (!operand || operand->width <= 1) continue;
    if (resolved.width > 1 && operand->width != resolved.width) {
      THROW_EXCEPTION(
          "SimtTokens: lifted ExprLaneTable statement saw operands with "
          "disagreeing non-broadcast widths (one of them is not 1 and they "
          "do not match) -- this is an association bug in the caller's "
          "fold-tree bookkeeping, not something this lift can resolve.");
      return resolved;
    }
    resolved = SimtShape{operand->width, operand->phaseWidth, operand->unit};
  }
  return resolved;
}

// Whether every present operand is uniform (SimtValue::uniform).
template <typename V>
bool simtAllUniform(const SimtValue<V>* a, const SimtValue<V>* b, const SimtValue<V>* c) {
  for (const SimtValue<V>* operand : {a, b, c})
    if (operand && !operand->uniform) return false;
  return true;
}

// The statement every op the inner table maps lifts to: emitNode dispatches
// on args.node.op itself. `TableFn` is the inner table's existing static
// accessor (e.g. &vulkanExprTable), supplied as a non-type template
// parameter so this trampoline can reach the inner statement without a
// captured closure -- ExprLaneTable::Statement is a raw function pointer,
// same as every other lane's statements.
template <typename Lane, typename Inner, const ExprLaneTable<Inner>& (*TableFn)()>
SimtValue<typename Inner::Value> simtLiftedStatement(
    Lane& lane, const ExprStatementArgs<SimtValue<typename Inner::Value>>& args) {
  using V = typename Inner::Value;
  // A leaf node (INPUT, SCALAR_PARAM, CONST_F -- node.a/b/c all -1, so
  // emitExpr passes null for all three) has no operands to read a shape
  // from here. SCALAR_PARAM/CONST_F are true per-kernel constants (shape
  // (1,1,1) always); INPUT's shape is whatever the lane bound it with --
  // Lane must answer that itself (SimtLane<Inner>::simtLeafShape below),
  // since by the time this trampoline runs the only trace of it left is in
  // the lane's own bind() bookkeeping, not in `args`.
  const bool leaf = args.a == nullptr && args.b == nullptr && args.c == nullptr;
  const SimtShape shape = leaf ? lane.simtLeafShape(args.node) : simtResolveShape<V>(args.a, args.b, args.c);
  const bool uniform = leaf ? lane.simtLeafUniform(args.node) : simtAllUniform<V>(args.a, args.b, args.c);
  V aReg{}, bReg{}, cReg{};
  if (args.a) aReg = args.a->reg;
  if (args.b) bReg = args.b->reg;
  if (args.c) cReg = args.c->reg;
  // Preserve the indexed ancestor prefix: contraction/policy adapters may
  // read grandchildren, not just a/b/c. ExprGraph is topological, so every
  // ancestor precedes the largest direct-child index. Do NOT size from the
  // graph originally bound to the lane: composedBody may expand or prune it.
  const size_t ancestorCount = static_cast<size_t>(std::max({args.node.a, args.node.b, args.node.c}) + 1);
  std::vector<V> rawValues;
  if (args.values) {
    rawValues.reserve(ancestorCount);
    for (size_t i = 0; i < ancestorCount; ++i) rawValues.push_back(args.values[i].reg);
  }
  // INPUT_GATHER (ADR-0134/0141): axis coordinates arrive SimtValue<V>-wrapped on the outer
  // side (emitExpr built them from the outer lane's own `values`); unwrap each to raw V (.reg)
  // exactly like rawValues above, so the inner table's gather primitive (loadTensor) sees them
  // bound instead of reading a null gatherCoords.
  std::vector<V> gatherCoords;
  if (args.gatherCoords) {
    gatherCoords.reserve(args.gatherCoords->size());
    for (const auto& coord : *args.gatherCoords) gatherCoords.push_back(coord.reg);
  }
  ExprStatementArgs<V> innerArgs{args.node,
                                  args.a ? &aReg : nullptr,
                                  args.b ? &bReg : nullptr,
                                  args.c ? &cReg : nullptr,
                                  args.booleanResult,
                                  args.values ? rawValues.data() : nullptr};
  // Raw truthiness, positions, the resolved literal / compare domain: the
  // inner statement reads the same per-node facts the walk computed.
  innerArgs.adoptWalkFacts(args);
  innerArgs.gatherCoords = args.gatherCoords ? &gatherCoords : nullptr;
  Inner& inner = lane.simtInner();
  V result = TableFn().emitNode(inner, innerArgs);
  return SimtValue<V>{result, shape.width, shape.phaseWidth, shape.unit, uniform};
}

// One admission trampoline shared by every mapped op: ExprLaneTable's own
// legality() already dispatches on node.op internally (it indexes its own
// entries_ by node.op), so unlike the statement trampoline this does not
// need to be instantiated per-Op.
template <typename Lane, typename Inner, const ExprLaneTable<Inner>& (*TableFn)()>
RouteVerdict simtLiftedAdmission(const Lane& lane, const ExprNode& node) {
  return TableFn().legality(lane.simtInner(), node);
}

// The outer policy only forwards. The shape-preserving statement trampoline
// unwraps SimtValue registers and lets the inner table apply its precision and
// contraction adapter exactly once. Missing inner support still fails closed.
template <typename Lane, typename Inner, const ExprLaneTable<Inner>& (*TableFn)()>
typename Lane::Value simtLiftedNodeStatement(Lane& lane,
    const ExprStatementArgs<typename Lane::Value>& args, typename ExprLaneTable<Lane>::Statement original) {
  return original(lane, args);
}

template <typename Lane, typename Inner, const ExprLaneTable<Inner>& (*TableFn)()>
RouteVerdict simtLiftedNodeAdmission(const Lane& lane, const ExprNode& node,
                                     typename ExprLaneTable<Lane>::Admission) {
  return TableFn().legality(lane.simtInner(), node);
}

// BOUNDED_LOOP: ExprStatementArgs's loop-closure fields (loopCap/
// loopInitial/loopStep/loopOutputs) are typed in terms of Lane::Value
// (SimtValue<V> up here), not the inner table's bare V -- simtLiftedStatement
// only unwraps a/b/c/values and has no generic way to adapt a
// std::function<std::vector<SimtValue<V>>(std::vector<SimtValue<V>>)> down to
// the inner table's std::vector<V> signature, so routing BOUNDED_LOOP through
// it would silently default-construct over those fields -- the same
// "args-stripping" bug class KernelExprEmitter.h's emitNode bypass and every
// hand-written node-policy wrapper (NVRTC/Vulkan) had to be fixed for.
// simtLiftedBoundedLoop below is the dedicated adapter: it unwraps the
// carried SimtValue<V>s to raw V before calling the inner table's own
// BOUNDED_LOOP statement (through TableFn().emitNode, exactly as a concrete
// lane's hand-written loop statement would), then rewraps the result with
// the initial operands' width/phaseWidth/unit/uniform -- a loop round never
// changes a carried value's SIMT shape, only its register. This is the same
// unwrap-call-rewrap JitSimtLane::expression() hand-writes for its own
// concrete Reg/Value pair and SpirvSimtLane's vulkanBoundedLoop() hand-writes
// for mlir::Value; this is that adapter made generic over Inner::Value so the
// lift needs it written exactly once. IGAMMA/IGAMMAC compose only through
// BOUNDED_LOOP, so once BOUNDED_LOOP is mapped here seal() derives them as
// composed too, the same way it does for every other lane that maps BOUNDED_LOOP.
template <typename Lane, typename Inner, const ExprLaneTable<Inner>& (*TableFn)()>
SimtValue<typename Inner::Value> simtLiftedBoundedLoop(
    Lane& lane, const ExprStatementArgs<SimtValue<typename Inner::Value>>& args) {
  using V = typename Inner::Value;
  using LiftedValue = SimtValue<V>;
  if (args.loopInitial == nullptr || args.loopOutputs == nullptr || !args.loopStep)
    THROW_EXCEPTION("SimtTokens: lifted BOUNDED_LOOP is missing its loop-closure fields");
  const std::vector<LiftedValue>& initial = *args.loopInitial;
  auto regsOf = [](const std::vector<LiftedValue>& values) {
    std::vector<V> raw;
    raw.reserve(values.size());
    for (const auto& v : values) raw.push_back(v.reg);
    return raw;
  };
  auto shapedLike = [](const std::vector<V>& raw, const std::vector<LiftedValue>& like) {
    if (raw.size() != like.size())
      THROW_EXCEPTION("SimtTokens: lifted BOUNDED_LOOP carried arity changed");
    std::vector<LiftedValue> result;
    result.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i)
      result.push_back(LiftedValue{raw[i], like[i].width, like[i].phaseWidth, like[i].unit, like[i].uniform});
    return result;
  };
  std::vector<V> rawInitial = regsOf(initial);
  std::vector<V> rawOutputs;
  std::vector<LiftedValue> outputShapes = initial;
  ExprStatementArgs<V> raw{args.node, nullptr, nullptr, nullptr, args.booleanResult, nullptr};
  raw.loopCap = args.loopCap;
  raw.loopInitial = &rawInitial;
  raw.loopOutputs = &rawOutputs;
  raw.loopStep = [&](const std::vector<V>& carried) {
    const std::vector<LiftedValue> next = args.loopStep(shapedLike(carried, initial));
    if (next.size() != initial.size() + 1)
      THROW_EXCEPTION("SimtTokens: lifted BOUNDED_LOOP body changed carried arity");
    outputShapes.assign(next.begin(), next.end() - 1);
    return regsOf(next);
  };
  Inner& inner = lane.simtInner();
  TableFn().emitNode(inner, raw);
  *args.loopOutputs = shapedLike(rawOutputs, outputShapes);
  return LiftedValue{};
}

// liftExprLaneTable's lane-level rejection hook: no ExprOp currently needs
// it (BOUNDED_LOOP is mapped through simtLiftedBoundedLoop above like every
// other op), but the hook stays general for a future primitive whose
// closure fields a lift genuinely cannot adapt.
inline const char* simtLaneRejection(ExprOp) { return nullptr; }

}  // namespace detail

// A member of `cls` to read its declared cell through ExprLaneTable::dtypeDomainOf, which answers by the
// class of the type it is given: a class holds one cell per op, so any member names it. UNKNOWN for the
// COUNT sentinel, which no cell belongs to.
inline DataType dtypeClassMember(DtypeClass cls) {
  switch (cls) {
    case DtypeClass::BOOL: return DataType::BOOL;
    case DtypeClass::INTEGER: return DataType::INT32;
    case DtypeClass::FLOAT: return DataType::FLOAT32;
    case DtypeClass::NARROW_FLOAT: return DataType::HALF;
    case DtypeClass::FP8: return DataType::FLOAT8;
    case DtypeClass::QUANTIZED: return DataType::QINT8;
    default: return DataType::UNKNOWN;
  }
}

// `inner`'s declared dtype domain of `op`, cell for cell, declared on `table` (before its seal(), like any
// declaration): the cells an inner lane stated, never one it left UNDECLARED.
template <typename Lane, typename Inner>
void liftedDtypeDomain(ExprLaneTable<Lane>& table, const ExprLaneTable<Inner>& inner, ExprOp op) {
  for (int c = 0; c < kDtypeClassCount; ++c) {
    const DtypeClass cls = static_cast<DtypeClass>(c);
    const DtypeDomainEntry domain = inner.dtypeDomainOf(op, dtypeClassMember(cls));
    if (domain.mode != DtypeDomainMode::UNDECLARED) table.dtypeDomain(op, cls, domain);
  }
}

// The one lift of a sealed ExprLaneTable<Inner> onto a lane that wraps Inner
// (SimtLane<Inner> below; Vulkan's block CONTRACT lane). Every op takes
// Inner's own decision, so a lifted table never expands or walks an op
// differently from the table it lifts:
//   - composite op (exprComposition(op) != nullptr) that Inner does not map,
//     or that laneRejection declines: left unassigned, so the lifted table's
//     own seal() derives compose or reject from the lifted entries of the ops
//     it reaches (ADR-0141) -- the same outcome Inner derived, minus any
//     native region the lifted lane cannot host;
//   - laneRejection(op) non-null: the wrapping lane cannot carry `op` even
//     where Inner maps it; throws with that reason (asked first);
//   - mapped in Inner: mapped through statementFor(op) with `admission`;
//   - composed in Inner: composed -- the same shared composition, expanded
//     before the walk over the lifted statements;
//   - supplied in Inner: throws with `suppliedReason` -- a lifted program
//     statement has no native slot region;
//   - removed from a closure-ablation probe Inner: removed with its reason;
//     rejected in any other Inner: throws with Inner's reason;
//   - unassigned in Inner (an integral-only op its INTEGRAL composition
//     expands before any walk, ROTL/ROTR): left unassigned, which seal()
//     admits for exactly those ops.
// Whatever the outcome, Inner's declared dtype domain of the op carries over cell for cell
// (liftedDtypeDomain above): the central typed admission reads the lifted table's own cells, so a domain
// the inner lane declared and the lift dropped would be one the lane's registered table never enforces.
template <typename Lane, typename Inner, typename StatementFor, typename LaneRejection>
void liftExprLaneEntries(ExprLaneTable<Lane>& table, const ExprLaneTable<Inner>& inner, StatementFor statementFor,
                         typename ExprLaneTable<Lane>::Admission admission, LaneRejection laneRejection,
                         const char* suppliedReason) {
  for (int i = 0; i < kExprOpCount; ++i) {
    const auto op = static_cast<ExprOp>(i);
    liftedDtypeDomain(table, inner, op);
    if (exprComposition(op) != nullptr) {
      if (laneRejection(op) == nullptr && inner.statement(op) != nullptr)
        table.map(op, statementFor(op), admission);
      continue;
    }
    // Every lane implements every ExprOp, so a lift that cannot carry one is
    // an incomplete lane, never a rejection.
    const auto unimplemented = [&](const char* why) {
      const std::string message = std::string("lifted lane cannot carry ") + exprOpName(op) + ": " + why;
      THROW_EXCEPTION(message.c_str());
    };
    if (const char* why = laneRejection(op)) {
      unimplemented(why);
    } else if (inner.statement(op) != nullptr) {
      table.map(op, statementFor(op), admission);
    } else if (inner.composed(op)) {
      table.compose(op);
    } else if (inner.supplied(op)) {
      unimplemented(suppliedReason);
    } else if (const char* why = inner.rejectionReason(op)) {
      // A closure-ablation probe's removed op stays removed under the lift;
      // in any other table a rejection is an incomplete inner lane.
      if (inner.ablated())
        table.ablate(op, why);
      else
        unimplemented(why);
    }
  }
}

// Builds (once, as a function-local static -- the same lazily-initialized
// singleton idiom a backend's own sealed table accessor already uses, e.g.
// vulkanExprTable()) and returns the lifted, sealed table. `Lane` is the
// lifted lane (SimtLane<Inner> below, or an equivalent); `Inner` is the
// wrapped scalar lane (e.g. VulkanExprLane); `TableFn` is Inner's existing
// sealed table accessor. `laneName` is what this table reports for
// diagnostics (e.g. "vulkan-simt-expr").
template <typename Lane, typename Inner, const ExprLaneTable<Inner>& (*TableFn)()>
const ExprLaneTable<Lane>& liftExprLaneTable(const char* laneName) {
  static const ExprLaneTable<Lane> table = [laneName] {
    ExprLaneTable<Lane> built;
    // Forward every node, including unannotated parents of scoped children.
    // The inner table alone decides whether its adapter is annotation-only or
    // everyNode; the lifted trampoline applies it exactly once to registers.
    built.nodePolicy(&detail::simtLiftedNodeStatement<Lane, Inner, TableFn>,
                     &detail::simtLiftedNodeAdmission<Lane, Inner, TableFn>, true);
    liftExprLaneEntries(
        built, TableFn(),
        [](ExprOp op) {
          return op == ExprOp::BOUNDED_LOOP ? &detail::simtLiftedBoundedLoop<Lane, Inner, TableFn>
                                             : &detail::simtLiftedStatement<Lane, Inner, TableFn>;
        },
        &detail::simtLiftedAdmission<Lane, Inner, TableFn>, &detail::simtLaneRejection,
        "the inner lane supplies the op from the native kernel as a slot region, which a SIMT program statement "
        "has no form of");
    built.seal(laneName);
    return built;
  }();
  return table;
}

// The generic Lane a SIMT backend's lifted scalar ExprLaneTable is built
// over (ExprLaneTable<SimtLane<Inner>>, Value = SimtValue<typename
// Inner::Value>). Deliberately minimal and backend-agnostic: it only wraps
// the existing scalar lane (`Inner`, e.g. VulkanExprLane) so the lifted
// statements above have something to forward to.
//
// A concrete backend's *tensor*-token lane (TensorLaneTable<Lane>'s Lane --
// Vulkan's own combined lane, nvrtc-ptx-lane's equivalent) additionally
// needs a Primitives implementation (laneId/barrier/scratch/... -- see this
// header's top doc comment) to run exchangeHalf for HALVES. That is
// backend-specific (MLIR gpu/memref ops for Vulkan, NVRTC/PTX intrinsics
// for CUDA) and does not belong in this header; a backend extends
// SimtLane<Inner> (inheritance or composition) to add it rather than this
// header growing a Primitives parameter it has no neutral implementation
// for.
namespace detail {
// Prefer the graph-aware binding used by CUDA/Vulkan scalar lanes. Simple
// instrumented lanes may still supply only bind(values); they have no graph
// policy to preserve. This overload selection is compile-time, not a backend
// execution fallback.
template <typename Inner>
auto simtBindInner(Inner& inner, const ExprGraph& graph, std::vector<typename Inner::Value> values, int)
    -> decltype(inner.bind(graph, std::move(values)), void()) {
  inner.bind(graph, std::move(values));
}
template <typename Inner>
void simtBindInner(Inner& inner, const ExprGraph&, std::vector<typename Inner::Value> values, long) {
  inner.bind(std::move(values));
}
}  // namespace detail

// Requirements on `Inner`, beyond the plain ExprLaneTable<Inner> lane shape
// (Value, inputCount(), scalarCount()):
//   void bind(const ExprGraph&, std::vector<typename Inner::Value> values);
// or bind(values) for a lane with no graph-dependent scalar policies.
// installs `values` as the INPUT values the next walk over Inner's own
// table will read (the same thing KernelTemplates.h's Emitter<Lane>::map()
// already requires of any Lane it drives directly -- SimtLane<Inner> just
// forwards to it after unwrapping each SimtValue's register, since Inner
// has no notion of width to preserve). Existing non-SIMT lanes typically
// expose this as a plain settable `inputs` field today (e.g. VulkanExprLane
// used directly by KernelExprElementwiseToSpirv); add the one-line method
// rather than reaching into those fields here, so this header stays opaque
// to any particular Inner's layout.
template <typename Inner>
struct SimtLane {
  using Value = SimtValue<typename Inner::Value>;

  explicit SimtLane(Inner inner) : inner_(std::move(inner)) {}

  int inputCount() const { return inner_.inputCount(); }
  int scalarCount() const { return inner_.scalarCount(); }
  // Forwards to Inner: the lift carries no width of its own (SimtValue's
  // register/phase/unit triple is about per-invocation lane occupancy, not
  // the backend's integer compute width).
  int integerWidth() const { return inner_.integerWidth(); }
  DataType boundCompute() const { return inner_.boundCompute(); }
  double scalarValue(int ordinal) const { return inner_.scalarValue(ordinal); }

  // Mutable even through a const SimtLane& (ExprLaneTable::Admission takes
  // `const Lane&`): `inner_` is marked mutable so this stays legal
  // regardless of whether Inner's own methods are const-qualified --
  // Inner (e.g. VulkanExprLane) typically holds reference members (an
  // mlir::OpBuilder&) that are not made const by wrapping, so there is
  // nothing for a real `const` to protect here anyway.
  Inner& simtInner() const { return inner_; }

  // ExprGraphScope (KernelExprEmitter.h) rescopes the walked graph through
  // this hook. Lifted admission and statements run Inner's own node policies
  // (FMA pairing, per-node precision), which index sibling nodes through
  // Inner's bound graph, so Inner must see the graph being walked -- a
  // multi-pass program's subsequent pass, or a BOUNDED_LOOP body.
  const ExprGraph* bindExprGraph(const ExprGraph* graph) const {
    return detail::bindExprGraph(inner_, graph, 0);
  }

  // Emitter<Lane>::map() (KernelTemplates.h) calls this before every walk.
  // Splits each bound SimtValue into its raw register (forwarded into
  // Inner's own bind(), so a lifted INPUT statement reads the same value it
  // always would) and its full (width, phaseWidth, unit) shape (kept here,
  // in inputShapes_, because nothing else survives to tell simtLeafShape
  // what it was once the walk reaches an INPUT node -- see
  // simtLiftedStatement above). All three fields matter, not just width:
  // foldStep/foldMerge bind a HALVES result (lower/upper, mid-phase) as an
  // e.map() input, and that map's own result feeds the NEXT HALVES call --
  // dropping phaseWidth/unit here would silently reset them to the
  // aggregate-init defaults (1, 1) every round.
  void bind(const ExprGraph& graph, std::vector<Value> inputs) const {
    std::vector<typename Inner::Value> raw;
    raw.reserve(inputs.size());
    inputShapes_.clear();
    inputShapes_.reserve(inputs.size());
    inputUniform_.clear();
    inputUniform_.reserve(inputs.size());
    for (const Value& v : inputs) {
      raw.push_back(v.reg);
      inputShapes_.push_back(SimtShape{v.width, v.phaseWidth, v.unit});
      inputUniform_.push_back(v.uniform);
    }
    detail::simtBindInner(inner_, graph, std::move(raw), 0);
  }

  // The shape of a leaf ExprNode's value: an INPUT's is whatever it was
  // bound with above; SCALAR_PARAM and CONST_F are true per-kernel
  // constants, identical in every invocation, so always (1, 1, 1).
  SimtShape simtLeafShape(const ExprNode& node) const {
    if (node.op != ExprOp::INPUT) return SimtShape{};
    const size_t idx = node.index >= 0 ? static_cast<size_t>(node.index) : inputShapes_.size();
    return idx < inputShapes_.size() ? inputShapes_[idx] : SimtShape{};
  }

  // Whether a leaf's value is the same in every invocation: a SCALAR_PARAM
  // or CONST_F always, an INPUT as it was bound, any other leaf never.
  bool simtLeafUniform(const ExprNode& node) const {
    if (node.op == ExprOp::SCALAR_PARAM || node.op == ExprOp::CONST_F) return true;
    if (node.op != ExprOp::INPUT || node.index < 0) return false;
    const size_t idx = static_cast<size_t>(node.index);
    return idx < inputUniform_.size() && inputUniform_[idx];
  }

 private:
  mutable Inner inner_;
  mutable std::vector<SimtShape> inputShapes_;
  mutable std::vector<bool> inputUniform_;
};

// ──────────────────── Tensor-token leaves beyond HALVES/RESHAPE ────────────
// HALVES (exchangeHalf/foldToScalar) and RESHAPE (simtReshape) above realize
// their TensorOp purely from the required Primitives members documented at
// the top of this file. The remaining per-invocation TensorOp leaves a SIMT
// TensorLaneTable's statements EMIT (BELOW, SELECT, POSITIONS, CHUNK, FILL,
// WIDEN, NARROW, LOOP, PRECEDES) are ALSO pure mechanical index/width bookkeeping
// once a lane additionally supplies (Reg/Idx as in the required list above):
//
//   Idx mulIdx(Idx a, int64_t m);     // a * m, m a compile-time constant --
//                                      // CHUNK/POSITIONS/BELOW's Affine
//                                      // (Σ scales[i]·rounds[i] + offset)
//                                      // needs a runtime Idx times a
//                                      // compile-time LongType scale; not in
//                                      // the required list because
//                                      // HALVES/RESHAPE never need it.
//   Reg idxToReg(Idx idx);            // an index value, cast into the
//                                      // lane's register type (POSITIONS'
//                                      // result and LOOP's per-round value
//                                      // are both Reg, not Idx).
//   Reg loadChunk(Idx position, int stream = 0);  // the data operand's
//                                      // storage element at absolute index
//                                      // `position`. WHICH buffer: lane
//                                      // state, bound by the caller before
//                                      // the template runs -- exactly as
//                                      // ExprLaneTable::bind() supplies
//                                      // MAP's INPUT values, this header
//                                      // never sees the buffer itself.
//                                      // `stream` (TensorTokenArgs::stream,
//                                      // ADR-0141 M4) selects WHICH bound
//                                      // source when more than one is live
//                                      // at once -- 0 is CONTRACT's left
//                                      // operand (or REDUCE/NORM's only
//                                      // operand, which never sets
//                                      // args.stream and so is always 0),
//                                      // 1+j is right/weight operand j.
//   Reg selectReg(Reg mask, Reg a, Reg b);   // mask ? a : b, one invocation.
//   Reg widenReg(Reg value, DataType from);  // a value held in storage
//                                      // `from` (WIDEN's args.type) ->
//                                      // compute, one invocation.
//   Reg narrowReg(Reg value, DataType to, DataType from);
//                                      // compute -> storage `to`, rounded
//                                      // once (NARROW's contract), one
//                                      // invocation.
//   Reg fillConst(const ExprLiteral&); // the resolved constant (its
//                                      // integral bits, or its float value
//                                      // at compute precision) as a
//                                      // register, identical in every
//                                      // invocation.
//   Reg precedesReg(Reg a, Reg b);    // boolean-as-Reg: position a < b,
//                                      // signed in the position register
//                                      // type -- PRECEDES's only backend
//                                      // leaf, no cross-invocation exchange.
//
// These eight, plus the required Primitives members, are enough to realize
// BELOW, SELECT, POSITIONS, CHUNK, FILL, WIDEN, NARROW and PRECEDES
// generically below.
// BROADCAST reuses broadcastFolded (already above). LOOP and WHEN are the
// lane's own structured loop and branch: every invocation runs the same
// rounds (a LOOP round is an Idx, uniform), and a ROW_UNIFORM WHEN branches on
// a condition the lane publishes first unless it is uniform, so a barrier
// inside either body is reached by every invocation of the row. A PER_LANE
// WHEN branches each invocation on its own condition (simtPerLaneCondition)
// and its body may hold no barrier (KernelTemplates.h's PredicateRegions). PRECEDES needs only
// precedesReg -- no barrier()/scratchFor, since it never exchanges across
// invocations.

// Σ scales[i] · rounds[i] + offset, in the lane's own Idx type. Shared by
// BELOW, CHUNK and POSITIONS (Affine<Value>'s three fields, resolved once --
// `rounds` are LOOP's per-round values, uniform across every invocation of
// one round, so this is safe to compute once and reuse per lane).
template <typename Primitives>
typename Primitives::Idx simtAffineIndex(Primitives& p, const std::vector<typename Primitives::Idx>& rounds,
                                          const std::vector<int64_t>& scales, int64_t offset) {
  typename Primitives::Idx at = p.constantIdx(offset);
  for (size_t i = 0; i < rounds.size(); ++i) {
    const int64_t scale = i < scales.size() ? scales[i] : 1;
    const typename Primitives::Idx term = scale == 1 ? rounds[i] : p.mulIdx(rounds[i], scale);
    at = p.addIdx(at, term);
  }
  return at;
}

// BELOW: every invocation's own position within the current `extent`-wide
// tile (laneId, the same local position HALVES/exchangeHalf's `active` uses)
// compared against the Affine's resolved point. shape.back() is `extent`;
// a rank > 1 shape's leading axes are this phase's `outer` (already folded
// into `extent` by the caller choosing which axis is active, exactly as
// RESHAPE/simtReshape does -- this function only ever compares one axis).
template <typename Primitives>
typename Primitives::Reg simtBelow(Primitives& p, const std::vector<typename Primitives::Idx>& rounds,
                                    const std::vector<int64_t>& scales, int64_t offset, int64_t extent) {
  const typename Primitives::Idx at = simtAffineIndex(p, rounds, scales, offset);
  const typename Primitives::Idx local = p.modIdx(p.laneId(), extent);
  // below(local, extent) alone would be "is this a live lane"; the token's
  // actual bound is `at`, not `extent` -- compare local position against at
  // by folding `at` into the same below() leaf: local < at  <=>
  // (local - at) below 0 is not expressible with below()'s unsigned
  // compile-time bound, so a lane's below() leaf is always called with a
  // dynamic `at` reinterpreted through modIdx/addIdx below instead of a
  // literal constant when BELOW's point is itself dynamic (LOOP-carried).
  // Static (round-free) BELOW callers (bound a compile-time constant, no
  // rounds) hit the fast, exact path: below(local, bound). A LOOP-carried
  // point (gridPass's per-block write mask) routes through belowDynamic
  // instead, comparing local against the resolved runtime `at` directly.
  if (rounds.empty()) return p.below(local, offset);
  return p.belowDynamic(local, at);
}

// The position a `width`-wide run starting at the Affine's point holds in
// this invocation: the point + laneId, or (width 1: one position, the same in
// every invocation) the point itself.
template <typename Primitives>
typename Primitives::Idx simtRunIndex(Primitives& p, const std::vector<typename Primitives::Idx>& rounds,
                                      const std::vector<int64_t>& scales, int64_t offset, int64_t width) {
  const typename Primitives::Idx at = simtAffineIndex(p, rounds, scales, offset);
  return width == 1 ? at : p.addIdx(at, p.laneId());
}

// POSITIONS: the invocation's own absolute index (simtRunIndex), in the
// lane's register type, for every invocation up to `width`.
template <typename Primitives>
typename Primitives::Reg simtPositions(Primitives& p, const std::vector<typename Primitives::Idx>& rounds,
                                        const std::vector<int64_t>& scales, int64_t offset, int64_t width) {
  return p.idxToReg(simtRunIndex(p, rounds, scales, offset, width));
}

// CHUNK: this invocation's own element of the W = order.lanes contiguous
// run starting at the Affine's point (one element per invocation, in
// storage precision -- WIDEN to compute precision is the caller's own next
// statement, not this one, matching NARROW/WIDEN's separate TensorOp).
// `stream` (TensorTokenArgs::stream, ADR-0141 M4 CONTRACT) passes straight
// through to loadChunk so a lane can resolve which bound source this
// particular CHUNK invocation reads from; REDUCE/NORM callers never set it
// and so always get the default (stream 0, the lane's only bound operand).
template <typename Primitives>
typename Primitives::Reg simtChunk(Primitives& p, const std::vector<typename Primitives::Idx>& rounds,
                                    const std::vector<int64_t>& scales, int64_t offset, int64_t width,
                                    int stream = 0) {
  return p.loadChunk(simtRunIndex(p, rounds, scales, offset, width), stream);
}

// CHUNK of a MAP input (KernelTemplates.h's ChunkRead `read`): this
// invocation's run position p in the lane's slice r is the element READ over
// read.space takes at the C-order index r · read.slice + p. The lane supplies
//   Idx sliceIdx();                                // r, the slice it folds
//   Reg readAt(int stream, Idx index, const std::vector<int64_t>& space,
//              const std::vector<int64_t>& scales, char order);
//                                                  // READ's storage element
//                                                  // at a C-order index
// An index past the space reads in bounds (kernelExprPosition wraps every
// coordinate), so a run position past the slice holds any value.
template <typename Primitives, typename Read>
typename Primitives::Reg simtReadChunk(Primitives& p, const std::vector<typename Primitives::Idx>& rounds,
                                        const std::vector<int64_t>& scales, int64_t offset, int64_t width,
                                        int stream, const Read& read) {
  const typename Primitives::Idx position = simtRunIndex(p, rounds, scales, offset, width);
  const typename Primitives::Idx index = p.addIdx(p.mulIdx(p.sliceIdx(), read.slice), position);
  return p.readAt(stream, index, read.space, read.scales, read.order);
}

// FILL: a compute-precision constant, identical in every invocation, shaped
// (width, phaseWidth, unit) for `shape` exactly as simtReshape derives it --
// a FILL result feeds the same fold/reshape machinery any other value does.
template <typename Primitives>
SimtValue<typename Primitives::Reg> simtFill(Primitives& p, const ExprLiteral& literal,
                                              const std::vector<int64_t>& shape, int64_t orderLanes) {
  return simtReshape(p.fillConst(literal), shape, orderLanes, true);
}

// WIDEN / NARROW: a per-invocation precision cast. Width/phaseWidth/unit
// pass through unchanged -- these never change which invocations hold which
// logical element, only the bit-width of what they hold.
template <typename Primitives>
SimtValue<typename Primitives::Reg> simtWiden(Primitives& p, const SimtValue<typename Primitives::Reg>& value,
                                              DataType from) {
  return SimtValue<typename Primitives::Reg>{p.widenReg(value.reg, from), value.width, value.phaseWidth, value.unit,
                                             value.uniform};
}
template <typename Primitives>
SimtValue<typename Primitives::Reg> simtNarrow(Primitives& p, const SimtValue<typename Primitives::Reg>& value,
                                               DataType to, DataType from) {
  return SimtValue<typename Primitives::Reg>{p.narrowReg(value.reg, to, from), value.width, value.phaseWidth,
                                             value.unit, value.uniform};
}

// SELECT: mask ? a : b, one invocation at a time. Width/phaseWidth/unit
// resolve from whichever operand(s) are not a width-1 broadcast, the same
// rule simtLiftedStatement's simtResolveShape above uses for MAP.
template <typename Primitives>
SimtValue<typename Primitives::Reg> simtSelect(Primitives& p, const SimtValue<typename Primitives::Reg>& mask,
                                                const SimtValue<typename Primitives::Reg>& a,
                                                const SimtValue<typename Primitives::Reg>& b) {
  const SimtShape shape = detail::simtResolveShape<typename Primitives::Reg>(&mask, &a, &b);
  return SimtValue<typename Primitives::Reg>{p.selectReg(mask.reg, a.reg, b.reg), shape.width, shape.phaseWidth,
                                              shape.unit, mask.uniform && a.uniform && b.uniform};
}

// PRECEDES: position < other, one invocation at a time, shaped as SELECT
// resolves its operands. Which (value, position) pair an index fold keeps is
// KernelTemplates.h's composition over this mask, not the lane's.
template <typename Primitives>
SimtValue<typename Primitives::Reg> simtPrecedes(Primitives& p, const SimtValue<typename Primitives::Reg>& position,
                                                  const SimtValue<typename Primitives::Reg>& other) {
  const SimtShape shape = detail::simtResolveShape<typename Primitives::Reg>(&position, &other, nullptr);
  return SimtValue<typename Primitives::Reg>{p.precedesReg(position.reg, other.reg), shape.width, shape.phaseWidth,
                                              shape.unit, position.uniform && other.uniform};
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SIMTTOKENS_H
