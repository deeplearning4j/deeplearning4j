/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_PERMUTATIONTEMPLATES_H
#define LIBND4J_KERNELSPEC_PERMUTATIONTEMPLATES_H

#include <graph/RandomGenerator.h>
#include <cstdint>
#include <limits>
#include <string>

namespace sd {
namespace kernelspec {

// ADR-0126: one schedule for every backend and every rank. Chunk c starts
// at floor(n*c/2^power). Pass `level` has units(level) independent units:
// level 0 unit u Fisher-Yates shuffles chunk u, drawing
// [offset(u), offset(u+1)-1); level l >= 1 unit u merges chunks
// [u*2^l, (u+1)*2^l), consuming exactly unitLength+1 words from unitDraw.
// Each merge owns one extra word for its terminating coin, so every unit of
// every level draws from a disjoint counter range.
//
// units/unitOffset/unitLength/unitFirst/unitDraw/offset are declared here but
// DEFINED after permutationOffset/permutationUnits/... below (this file's one
// Lane-templated expression of this math -- ADR-0126 single source): every
// backend, this scalar struct included, computes these six quantities by
// walking the SAME five template functions with a different Lane, never a
// second formula. `length`/`power` never vary mid-plan, so every lane treats
// them as its own constants (lane.constant(...)); `level`/`unit` are the only
// inputs a lane may need to treat as genuinely runtime (the native helpers'
// per-unit worker loops).
struct PermutationPlan {
  LongType length;
  int power = 0;
  // The rounds one invocation of a compiled stage runs before the next stage
  // continues the same loop: a loop of up to `length` sequential rounds is a
  // run of stages, so no single dispatch outlives a device's submission
  // watchdog. The carried state between stages is the lane's own stored state.
  static constexpr LongType kSliceRounds = LongType(1) << 19;
  // The rows a permutation may have. Below it, permutationOffset's two-word
  // product keeps every partial product under 2^63 (power <= 18, so the low
  // word is under 2^50), which a lane computing in signed INT64 needs for its
  // shifts. Every backend draws the same permutation, so native and every
  // compiled lane refuse the same sizes.
  static constexpr LongType kRowLimit = LongType(1) << 40;
  explicit PermutationPlan(LongType n) : length(n) {
    if (n >= kRowLimit) {
      const std::string message = "random permutation of " + std::to_string(n) + " rows: at most " +
                                  std::to_string(kRowLimit - 1) +
                                  " rows are supported (the INT64 offset arithmetic of ADR-0126's schedule)";
      THROW_EXCEPTION(message.c_str());
    }
    while ((n >> power) > (LongType(1) << 22)) ++power;
    if (n < 0 || (power && n > std::numeric_limits<LongType>::max() / (power + 1) - (LongType(1) << power)))
      THROW_EXCEPTION("random permutation counter range overflow");
  }
  SD_HOST_DEVICE LongType chunks() const { return LongType(1) << power; }
  SD_HOST_DEVICE LongType units(int level) const;
  SD_HOST_DEVICE LongType unitOffset(int level, LongType unit) const;
  SD_HOST_DEVICE LongType unitLength(int level, LongType unit) const;
  // Length of the already-shuffled left run a merge unit starts from.
  SD_HOST_DEVICE LongType unitFirst(int level, LongType unit) const;
  SD_HOST_DEVICE LongType unitDraw(int level, LongType unit) const;
  SD_HOST_DEVICE LongType offset(LongType chunk) const;
  // The longest unit of `level`: unit lengths are floor or ceil of length / units(level).
  SD_HOST_DEVICE LongType maxUnitLength(int level) const;
  LongType steps() const {
    return length < 2 ? 0 : power == 0 ? length - 1 : (length + chunks()) * (power + 1);
  }
};

template <typename V>
struct PermutationMergeState { V begin, middle, draw, active; };

// The fields of a merge unit's state, as a compiled lane stores them between
// the stages that continue its loop (unit * kPermutationMergeFields + field).
enum PermutationMergeField : int {
  kPermutationMergeBegin = 0,
  kPermutationMergeMiddle = 1,
  kPermutationMergeDraw = 2,
  kPermutationMergeActive = 3,
  kPermutationMergeFields = 4
};

// The loop a stage runs: a level-0 chunk's Fisher-Yates rounds, a merge unit's
// coin-flip rounds, or the Fisher-Yates rounds that follow a merge's last coin.
enum class PermutationPhase : uint8_t { CHUNK = 0, MERGE, TAIL };

// Arithmetic-only scalar lane for PermutationPlan's own SD_HOST_DEVICE accessors
// below (Value = LongType, operated on as an unsigned 64-bit pattern throughout to
// match the original formula's own uint64_t working type bit for bit).
struct PermutationScalarLane {
  using Value = LongType;
  SD_HOST_DEVICE Value constant(LongType n) const { return n; }
  SD_HOST_DEVICE Value add(Value a, Value b) const {
    return static_cast<Value>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
  }
  SD_HOST_DEVICE Value sub(Value a, Value b) const {
    return static_cast<Value>(static_cast<uint64_t>(a) - static_cast<uint64_t>(b));
  }
  SD_HOST_DEVICE Value mul(Value a, Value b) const {
    return static_cast<Value>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
  }
  SD_HOST_DEVICE Value bitAnd(Value a, Value b) const {
    return static_cast<Value>(static_cast<uint64_t>(a) & static_cast<uint64_t>(b));
  }
  SD_HOST_DEVICE Value bitOr(Value a, Value b) const {
    return static_cast<Value>(static_cast<uint64_t>(a) | static_cast<uint64_t>(b));
  }
  SD_HOST_DEVICE Value shiftLeft(Value a, Value b) const {
    return static_cast<Value>(static_cast<uint64_t>(a) << static_cast<uint64_t>(b));
  }
  SD_HOST_DEVICE Value shiftRight(Value a, Value b) const {
    return static_cast<Value>(static_cast<uint64_t>(a) >> static_cast<uint64_t>(b));
  }
  SD_HOST_DEVICE Value eq(Value a, Value b) const { return a == b; }
  SD_HOST_DEVICE Value lt(Value a, Value b) const { return a < b; }
  SD_HOST_DEVICE Value select(Value condition, Value a, Value b) const { return condition ? a : b; }
};

// ─────────────────────── ADR-0126 single-source plan math ───────────────────────
// Every backend's offset/units/unitOffset/unitLength/unitFirst/unitDraw walks
// EXACTLY these five functions with a different Lane: PermutationScalarLane for
// PermutationPlan's own accessors below (and, through them, for
// NativePermutationLane's callers, which already have a concrete level/unit by
// the time they call emitPermutationUnit below and lift it with lane.constant);
// the compiled-lane adapter (RandomStageHooks.h's PermutationWalkLane), which
// lifts each plan constant into the stage's own INT64 values and takes `unit`
// from the stage's position. No lane re-derives the two-word product, the
// level==0 short circuit, or the counter-layout coefficients.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value permutationOffset(Lane& lane, const PermutationPlan& plan,
                                                       typename Lane::Value chunk) {
  using V = typename Lane::Value;
  if (plan.power == 0) return lane.mul(lane.constant(plan.length), chunk);
  // floor(length*chunk/2^power), using a two-word unsigned product rather than
  // overflowing LongType (or relying on CUDA-unsupported __int128). length's own
  // halves are this plan's own constants; chunk's halves are the only runtime
  // split, so every multiply below has both operands under 2^32 and never
  // overflows 64 bits.
  const uint64_t len = static_cast<uint64_t>(plan.length);
  const V thirtyTwo = lane.constant(32);
  const V mask32 = lane.constant(static_cast<LongType>(0xffffffffULL));
  V aLow = lane.constant(static_cast<LongType>(len & 0xffffffffULL));
  V aHigh = lane.constant(static_cast<LongType>(len >> 32));
  V cLow = lane.bitAnd(chunk, mask32);
  V cHigh = lane.shiftRight(chunk, thirtyTwo);
  V low = lane.mul(aLow, cLow);
  V middle = lane.add(lane.add(lane.mul(aHigh, cLow), lane.mul(cHigh, aLow)), lane.shiftRight(low, thirtyTwo));
  V high = lane.add(lane.mul(aHigh, cHigh), lane.shiftRight(middle, thirtyTwo));
  V combined = lane.bitOr(lane.shiftLeft(middle, thirtyTwo), lane.bitAnd(low, mask32));
  V highPart = lane.shiftLeft(high, lane.constant(64 - plan.power));
  V lowPart = lane.shiftRight(combined, lane.constant(plan.power));
  return lane.bitOr(highPart, lowPart);
}

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value permutationUnits(Lane& lane, const PermutationPlan& plan,
                                                      typename Lane::Value level) {
  return lane.shiftRight(lane.constant(plan.chunks()), level);
}

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value permutationUnitOffset(Lane& lane, const PermutationPlan& plan,
    typename Lane::Value level, typename Lane::Value unit) {
  return permutationOffset(lane, plan, lane.shiftLeft(unit, level));
}

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value permutationUnitLength(Lane& lane, const PermutationPlan& plan,
    typename Lane::Value level, typename Lane::Value unit) {
  using V = typename Lane::Value;
  V one = lane.constant(1);
  V next = lane.shiftLeft(lane.add(unit, one), level);
  V cur = lane.shiftLeft(unit, level);
  return lane.sub(permutationOffset(lane, plan, next), permutationOffset(lane, plan, cur));
}

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value permutationUnitFirst(Lane& lane, const PermutationPlan& plan,
    typename Lane::Value level, typename Lane::Value unit) {
  using V = typename Lane::Value;
  V zero = lane.constant(0), one = lane.constant(1);
  V isZero = lane.eq(level, zero);
  // Clamped: this branch's value is discarded by the final select whenever
  // isZero holds, exactly like native's level==0 short circuit -- never an
  // out-of-range shift amount reaching an actual shift(x, -1).
  V levelMinus1 = lane.select(isZero, zero, lane.sub(level, one));
  V chunkAtLevel = lane.shiftLeft(unit, level);
  V merged = lane.add(chunkAtLevel, lane.shiftLeft(one, levelMinus1));
  V nonZero = lane.sub(permutationOffset(lane, plan, merged), permutationOffset(lane, plan, chunkAtLevel));
  return lane.select(isZero, zero, nonZero);
}

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value permutationUnitDraw(Lane& lane, const PermutationPlan& plan,
    typename Lane::Value level, typename Lane::Value unit) {
  using V = typename Lane::Value;
  V zero = lane.constant(0);
  V isZero = lane.eq(level, zero);
  V baseZero = permutationOffset(lane, plan, unit);
  V lengthConst = lane.constant(plan.length);
  V chunksConst = lane.constant(plan.chunks());
  V chunkAtLevel = lane.shiftLeft(unit, level);
  V nonZero = lane.add(lane.add(lane.mul(lane.add(lengthConst, chunksConst), level),
      permutationOffset(lane, plan, chunkAtLevel)), unit);
  return lane.select(isZero, baseZero, nonZero);
}

SD_INLINE SD_HOST_DEVICE LongType PermutationPlan::offset(LongType chunk) const {
  PermutationScalarLane lane;
  return permutationOffset(lane, *this, lane.constant(chunk));
}
SD_INLINE SD_HOST_DEVICE LongType PermutationPlan::units(int level) const {
  PermutationScalarLane lane;
  return permutationUnits(lane, *this, lane.constant(level));
}
SD_INLINE SD_HOST_DEVICE LongType PermutationPlan::unitOffset(int level, LongType unit) const {
  PermutationScalarLane lane;
  return permutationUnitOffset(lane, *this, lane.constant(level), unit);
}
SD_INLINE SD_HOST_DEVICE LongType PermutationPlan::unitLength(int level, LongType unit) const {
  PermutationScalarLane lane;
  return permutationUnitLength(lane, *this, lane.constant(level), unit);
}
SD_INLINE SD_HOST_DEVICE LongType PermutationPlan::unitFirst(int level, LongType unit) const {
  PermutationScalarLane lane;
  return permutationUnitFirst(lane, *this, lane.constant(level), unit);
}
SD_INLINE SD_HOST_DEVICE LongType PermutationPlan::unitDraw(int level, LongType unit) const {
  PermutationScalarLane lane;
  return permutationUnitDraw(lane, *this, lane.constant(level), unit);
}
SD_INLINE SD_HOST_DEVICE LongType PermutationPlan::maxUnitLength(int level) const {
  const LongType count = units(level);
  return (length + count - 1) / count;
}

// ─────────────────────────── the unit programs ───────────────────────────
// A lane implements integer arithmetic, structured loops/conditionals,
// relativeLong(counter), and index-buffer swaps ONLY. No backend owns
// Fisher-Yates, merge equations, coefficients, or counter layout.
//
// A lane's predicates (lt, eq, both) are 0 / 1 Values of its own integer type;
// select/when/loop take one as the condition. `bound` on loop/whileLoop is a
// plan-time upper bound on the rounds every invocation of the loop runs (the
// longest unit of the level, or the part of that a stage covers): a lane that
// emits a fixed number of rounds emits `bound` of them and runs only the first
// `count` (loop) or until the condition fails (whileLoop). A lane that loops to
// the actual count (NativePermutationLane) ignores it.

// The rounds of a loop of `count` rounds that remain after the first `first`
// ran in earlier stages (zero once they covered all of it).
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value permutationRemaining(Lane& lane, typename Lane::Value count, LongType first) {
  if (first == 0) return count;
  const auto start = lane.constant(first);
  return lane.select(lane.lt(start, count), lane.sub(count, start), lane.constant(0));
}

// One Fisher-Yates round: position `i` of the unit swaps with the position
// among [0, i] the draw at `counter` selects.
template <typename Lane>
SD_HOST_DEVICE void emitPermutationShuffle(Lane& lane, typename Lane::Value offset, typename Lane::Value i,
                                           typename Lane::Value counter) {
  const auto j = lane.remUI(lane.draw(counter), lane.add(i, lane.constant(1)));
  lane.swap(lane.add(offset, i), lane.add(offset, j));
}

// Rounds [first, first + bound) of a level-0 chunk's Fisher-Yates.
template <typename Lane>
SD_HOST_DEVICE void emitPermutationChunk(Lane& lane, typename Lane::Value offset, typename Lane::Value length,
                                         LongType first, LongType bound) {
  using V = typename Lane::Value;
  const V last = lane.sub(length, lane.constant(1));
  lane.loop(permutationRemaining(lane, last, first), bound, [&](V round) {
    const V iteration = first == 0 ? round : lane.add(round, lane.constant(first));
    emitPermutationShuffle(lane, offset, lane.sub(last, iteration), lane.add(offset, iteration));
  });
}

// A merge unit's state before its first coin.
template <typename Lane>
SD_HOST_DEVICE PermutationMergeState<typename Lane::Value> permutationMergeStart(
    Lane& lane, typename Lane::Value firstLength, typename Lane::Value drawStart) {
  const auto zero = lane.constant(0), one = lane.constant(1);
  return PermutationMergeState<typename Lane::Value>{zero, firstLength, drawStart, lane.lt(zero, one)};
}

// One coin of a merge. `state.active` is the loop's condition; a round run on a
// state whose merge already ended changes nothing and swaps nothing, so a lane
// that runs a fixed number of rounds and one that runs until the condition
// fails reach the same state and the same swaps.
template <typename Lane>
SD_HOST_DEVICE PermutationMergeState<typename Lane::Value> permutationMergeRound(
    Lane& lane, typename Lane::Value offset, typename Lane::Value length,
    PermutationMergeState<typename Lane::Value> s) {
  const auto zero = lane.constant(0), one = lane.constant(1);
  const auto coin = lane.remUI(lane.draw(s.draw), lane.constant(2));
  const auto right = lane.lt(zero, coin);
  const auto active = lane.both(s.active, lane.select(right, lane.lt(s.middle, length), lane.lt(s.begin, s.middle)));
  const auto swapped = lane.both(right, active);
  lane.when(swapped, [&]() { lane.swap(lane.add(offset, s.begin), lane.add(offset, s.middle)); });
  return PermutationMergeState<typename Lane::Value>{lane.add(s.begin, lane.select(active, one, zero)),
                                                     lane.add(s.middle, lane.select(swapped, one, zero)),
                                                     lane.add(s.draw, lane.select(s.active, one, zero)), active};
}

// Rounds [first, first + bound) of the Fisher-Yates range a merge ends with:
// it starts at `begin` and consumes exactly the draws after the terminating
// merge coin (`draw`), including when that coin exhausted the right side.
template <typename Lane>
SD_HOST_DEVICE void emitPermutationTail(Lane& lane, typename Lane::Value offset, typename Lane::Value length,
                                        typename Lane::Value begin, typename Lane::Value draw, LongType first,
                                        LongType bound) {
  using V = typename Lane::Value;
  lane.loop(permutationRemaining(lane, lane.sub(length, begin), first), bound, [&](V round) {
    const V iteration = first == 0 ? round : lane.add(round, lane.constant(first));
    emitPermutationShuffle(lane, offset, lane.add(begin, iteration), lane.add(draw, iteration));
  });
}

// A whole merge unit in one invocation: the coin flips, then the tail. `bound`
// is the longest unit's length.
template <typename Lane>
SD_HOST_DEVICE void emitPermutationMerge(Lane& lane, typename Lane::Value offset,
    typename Lane::Value firstLength, typename Lane::Value length, typename Lane::Value drawStart, LongType bound) {
  using V = typename Lane::Value;
  using State = PermutationMergeState<V>;
  State state = lane.whileLoop(permutationMergeStart(lane, firstLength, drawStart), bound + 1,
                               [&](State s) { return s.active; },
                               [&](State s) { return permutationMergeRound(lane, offset, length, s); });
  emitPermutationTail(lane, offset, length, state.begin, state.draw, 0, bound);
}

// One unit of one pass. Units of a level touch disjoint index ranges and counter
// ranges, so lanes run them in any order or in parallel; levels run in ascending
// order. level/unit are Lane::Value (not host int/LongType): THIS TEMPLATE, not
// the caller, owns the "level 0 -> chunk, else merge" dispatch, so a lane whose
// level is only known at its own runtime drives this one function exactly like
// a lane whose level already is a concrete value by the time it calls in
// (NativePermutationLane: lift it with lane.constant at the call site, same as
// PermutationPlan's own accessors above).
template <typename Lane>
SD_HOST_DEVICE void emitPermutationUnit(Lane& lane, const PermutationPlan& plan,
    typename Lane::Value level, typename Lane::Value unit) {
  using V = typename Lane::Value;
  const V zero = lane.constant(0);
  const V offset = permutationUnitOffset(lane, plan, level, unit);
  const V length = permutationUnitLength(lane, plan, level, unit);
  const V isZero = lane.eq(level, zero);
  const V isNonZero = lane.lt(zero, level);
  lane.when(isZero, [&]() { emitPermutationChunk(lane, offset, length, 0, plan.length); });
  lane.when(isNonZero, [&]() {
    const V firstLength = permutationUnitFirst(lane, plan, level, unit);
    const V drawStart = permutationUnitDraw(lane, plan, level, unit);
    emitPermutationMerge(lane, offset, firstLength, length, drawStart, plan.length);
  });
}

// One unit's share of one compiled stage: `phase` of pass `level`, rounds
// [first, first + bound) of that phase's loop. The merge's state between its
// stages (and into the tail's stages) round-trips through the lane's
// loadState/storeState (kPermutationMergeFields values per unit). A level's
// stages run in order -- CHUNK for level 0; MERGE slices then TAIL slices for a
// higher level -- and together run exactly emitPermutationUnit's rounds. A
// streamed lane runs one slice per kernel stage and keeps the state in scratch;
// a whole-space lane runs the slices of its trace extent in one kernel stage and
// holds the state as the tensors the slice before left (RandomStageHooks.h).
template <typename Lane>
SD_HOST_DEVICE void emitPermutationSlice(Lane& lane, const PermutationPlan& plan, PermutationPhase phase, int level,
                                         typename Lane::Value unit, LongType first, LongType bound) {
  using V = typename Lane::Value;
  using State = PermutationMergeState<V>;
  const V levelValue = lane.constant(level);
  const V offset = permutationUnitOffset(lane, plan, levelValue, unit);
  const V length = permutationUnitLength(lane, plan, levelValue, unit);
  switch (phase) {
    case PermutationPhase::CHUNK:
      emitPermutationChunk(lane, offset, length, first, bound);
      return;
    case PermutationPhase::MERGE: {
      State state = first == 0
          ? permutationMergeStart(lane, permutationUnitFirst(lane, plan, levelValue, unit),
                                  permutationUnitDraw(lane, plan, levelValue, unit))
          : State{lane.loadState(unit, kPermutationMergeBegin), lane.loadState(unit, kPermutationMergeMiddle),
                  lane.loadState(unit, kPermutationMergeDraw), lane.loadState(unit, kPermutationMergeActive)};
      state = lane.whileLoop(state, bound, [&](State s) { return s.active; },
                             [&](State s) { return permutationMergeRound(lane, offset, length, s); });
      lane.storeState(unit, kPermutationMergeBegin, state.begin);
      lane.storeState(unit, kPermutationMergeMiddle, state.middle);
      lane.storeState(unit, kPermutationMergeDraw, state.draw);
      lane.storeState(unit, kPermutationMergeActive, state.active);
      return;
    }
    case PermutationPhase::TAIL:
      emitPermutationTail(lane, offset, length, lane.loadState(unit, kPermutationMergeBegin),
                          lane.loadState(unit, kPermutationMergeDraw), first, bound);
      return;
  }
}

// The compiled lanes' iota: scratch[row] = row, one invocation per row. This
// is the one place that formula lives; a lane supplies only its scratch write
// (storeScratchIndex). Native's own iota (indices[i]=i) stays in
// randomShuffle.cpp/.cu: it parallelizes per element across the thread pool or
// the CUDA grid, a granularity this per-invocation program does not have.
template <typename Lane>
SD_HOST_DEVICE void emitPermutationIota(Lane& lane, typename Lane::Value row) {
  lane.storeScratchIndex(row, row);
}

// The compiled lanes' final gather, output[row,:] = input[scratch[row],:], as
// the flat source position of one output position (rows * trailing positions in
// all): the row/column arithmetic -- the actual "what a permutation gather is"
// contract -- lives here once; the caller reads the source element at the
// returned position and stores it at `position`. Only the scratch read
// (loadScratchIndex) is the lane's. Native keeps its own `ops::helpers::gather()`
// call, independently used by many other ops.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value permutationGatherSource(Lane& lane, typename Lane::Value position,
                                                            typename Lane::Value trailing) {
  const auto row = lane.divUI(position, trailing);
  const auto column = lane.remUI(position, trailing);
  return lane.add(lane.mul(lane.loadScratchIndex(row), trailing), column);
}

// Scalar host/device interpreter; CPU threads and CUDA grid-stride kernels
// parallelize the independent units of a level outside this interpreter. Its own
// iota (indices[i]=i) and final gather (output[row,:]=input[perm[row],:]) stay
// hand-written in randomShuffle.cpp/.cu rather than routed through the shared
// templates above: both already parallelize at a DIFFERENT granularity than this
// lane's own per-unit loop() (iota/gather are per-ELEMENT grid-stride/thread-pool
// work; emitPermutationChunk/Merge's loop() calls are deliberately sequential
// WITHIN one already-dispatched unit) -- collapsing them onto this lane's loop()
// would either serialize the whole iota/gather on one thread (CUDA) or redo the
// full range on every worker thread (CPU's Threads::parallel_for), a
// correctness-preserving but severe performance regression this lane does not
// introduce. Native's own `ops::helpers::gather()` call for the final step is
// also independently used by many other ops and is left untouched.
struct NativePermutationLane {
  using Value = LongType;
  graph::RandomGenerator& generator;
  LongType* indices;
  SD_HOST_DEVICE Value constant(LongType n) { return n; }
  SD_HOST_DEVICE Value add(Value a, Value b) { return a + b; }
  SD_HOST_DEVICE Value sub(Value a, Value b) { return a - b; }
  SD_HOST_DEVICE Value mul(Value a, Value b) {
    return static_cast<Value>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
  }
  SD_HOST_DEVICE Value bitAnd(Value a, Value b) {
    return static_cast<Value>(static_cast<uint64_t>(a) & static_cast<uint64_t>(b));
  }
  SD_HOST_DEVICE Value bitOr(Value a, Value b) {
    return static_cast<Value>(static_cast<uint64_t>(a) | static_cast<uint64_t>(b));
  }
  SD_HOST_DEVICE Value shiftLeft(Value a, Value b) {
    return static_cast<Value>(static_cast<uint64_t>(a) << static_cast<uint64_t>(b));
  }
  SD_HOST_DEVICE Value shiftRight(Value a, Value b) {
    return static_cast<Value>(static_cast<uint64_t>(a) >> static_cast<uint64_t>(b));
  }
  SD_HOST_DEVICE Value eq(Value a, Value b) { return a == b; }
  SD_HOST_DEVICE Value remUI(Value a, Value b) { return a % b; }
  SD_HOST_DEVICE Value lt(Value a, Value b) { return a < b; }
  SD_HOST_DEVICE Value both(Value a, Value b) { return a && b; }
  SD_HOST_DEVICE Value select(Value condition, Value a, Value b) { return condition ? a : b; }
  SD_HOST_DEVICE Value draw(Value counter) { return generator.relativeLong(counter); }
  SD_HOST_DEVICE void swap(Value a, Value b) {
    const auto saved = indices[a]; indices[a] = indices[b]; indices[b] = saved;
  }
  // Native runs the actual `count` rounds and the loop until its condition fails: the plan-time bound is
  // a compiled lane's fixed trip count and means nothing here.
  template <typename Body> SD_HOST_DEVICE void loop(Value count, LongType, Body body) {
    for (Value i = 0; i < count; ++i) body(i);
  }
  template <typename Body> SD_HOST_DEVICE void when(Value condition, Body body) { if (condition) body(); }
  template <typename State, typename Condition, typename Body>
  SD_HOST_DEVICE State whileLoop(State state, LongType, Condition condition, Body body) {
    while (condition(state)) state = body(state);
    return state;
  }
};

}  // namespace kernelspec
}  // namespace sd
#endif
