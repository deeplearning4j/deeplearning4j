# ADR 0153: If/else control flow as native DSP branch regions

## Status

Accepted (2026-10-25). Java-side gating relaxed; no native (C++) change
required — see **Decision** for why.

## Context

`DynamicShapePlanCompiler.compile()`'s "Step 6c: Detect loop regions and wire
control flow" block used to `return null` (fall back to the standard
interpreted path) for *any* `CF_MERGE` slot not fed by a `CF_NEXT_ITERATION`,
with the comment:

> the native executor has no branch-skip semantics for IF frames (Merge
> without NextIteration): it executes every slot, so the inactive branch runs
> on garbage/empty inputs (broadcast/shape failures, or silently wrong
> values).

That comment does not match the native executor as it exists today. Tracing
every consumer of control-flow slot state in
`libnd4j/include/graph/impl/NativeDynamicShapePlan_segments.cpp` and
`libnd4j/include/graph/impl/DspLoopStructure.cpp` shows the dead-value
propagation and Switch/Merge dispatch are generic across loop and non-loop
control flow — they key off each slot's own `controlFlowType`, never off
`loopRegions_`/`isLoopMerge`. Specifically:

- `NativeDynamicShapePlan_segments.cpp`'s per-slot `switch
  (slot.cf.controlFlowType)` dispatch (~2653-2717): `CF_SWITCH` reads its
  predicate NDArray at execution time and marks whichever output slot the
  predicate did *not* select dead (`slotIsDead_[deadIdx] = true`); `CF_MERGE`
  selects "the first non-dead, non-null input". Neither case consults
  `loopRegionIndex` or anything loop-specific — a plain if/else Switch/Merge
  pair (the exact shape `SameDiff.ifCond()`/`ControlFlow.ifCond()` builds: one
  `switchOp()` per captured variable, then `sd.merge(trueOut, falseOut)`, no
  `Enter`/`Exit` at all) is handled by the identical code path as a while
  loop's Switch/Merge.
- The same file's "Dead propagation for regular ops in CF graphs" (~2771-2781)
  skips — never calls the real op executor for — any slot whose input reads a
  dead value, for every op in the plan, loop body or if-branch alike. This is
  exactly the "branch-skip semantics" the old comment said did not exist.
- Segmentation (`NativeDynamicShapePlan.cpp`'s `buildSegments()`) never fuses
  a control-flow slot into a capturable/compiled range: the single source of
  truth, `NativeSlot::isCapturable()`, defers to `isFunctionalReplayable()`
  (`NativeDynamicShapePlan.h:795-806`), which returns `false` for *any* slot
  with `controlFlowType != CF_NONE` — unconditionally, not gated on whether
  that slot belongs to a loop region. A Switch/Merge is therefore always its
  own non-capturable, slot-by-slot segment boundary, loop or not — "with
  segment boundaries at Switch/Merge for CUDA-graph capture" was already the
  existing behavior, not new work.
- `DspLoopStructure.cpp`'s `dspBuildLoopRegions` (the only place that *builds*
  loop-region metadata) explicitly skips any `CF_MERGE` not fed by a
  `CF_NEXT_ITERATION` (`isLoopMerge` returns `false`) when assembling
  `loopsByPredicate`, and does not fail the whole compilation for a Merge that
  is not a loop Merge — it simply never claims it into a `LoopRegion`, leaving
  `loopRegionIndex = -1` (the function's own default, set for every slot
  before any loop is detected). A plan containing only a plain if/else, no
  loop at all, produces zero `LoopRegion`s and compiles successfully — nothing
  downstream requires `numLoopRegions_ > 0`, or every `CF_MERGE` to belong to
  one.
- `hasControlFlow_` (the flag that gates whether `slotIsDead_` propagation
  runs at all) is set generically in both the fresh-build path
  (`NativePlanCompiler.cpp:1146-1155`) and the disk-deserialize path
  (`NativeDynamicShapePlan.cpp:3061-3082`) by scanning for *any* slot with
  `controlFlowType != CF_NONE` — the same scan the Java compiler's own
  `hasControlFlow` flag already performs (`opNameLower.equals("switch") ||
  ... .equals("merge") || ...`), independent of loop-vs-if.

In short: every mechanism the if/else case needs — runtime predicate
evaluation, dead-branch skip (never executing the untaken branch's ops),
non-capturable segment boundaries at the Switch/Merge — already exists,
generically, and was built once (apparently for while loops) in a form that
never actually depended on loop-specific structure. The only thing standing
between a plain if/else graph and DSP was this one Java-side compile-time
gate, written (or left) more conservatively than the native code it was
guarding against.

## Decision

Relax the gating check in `DynamicShapePlanCompiler.compile()`
(`nd4j/.../execution/DynamicShapePlanCompiler.java`, "Step 6c") so a
`CF_MERGE` is accepted when it is fed by *either* a `CF_NEXT_ITERATION` (the
existing while-loop case, unchanged — loop regions are still built exactly as
before, immediately below this check) *or* a `CF_SWITCH` (the if/else case,
newly accepted). A Merge fed by neither still returns `null`: that is an
unrecognized control-flow shape, not something `SameDiff`'s own graph
builders (`ControlFlow.ifCond`, `ControlFlow.whileLoop`) produce, and the
conservative decline stays in place for it.

No `LoopRegion`-equivalent "IfRegion" metadata is introduced, and no native
(C++) file was touched. Both are deliberate: the native side has no use for
one. A `LoopRegion` exists to drive the loop *restart* (`dspPrepareLoopRestart`
rewinds execution to `mergeSlot` while the predicate holds); an if/else never
restarts anything — it executes forward through the Switch, the
live/dead-flagged branch, and the Merge exactly once per call, the same as
every other slot in the plan. The per-slot `controlFlowType` field the
compiler already sets is the only metadata the native side consults.

This means items phrased as "implement native branch execution" and "segment
boundaries at Switch/Merge" in the original task description were already
done — by the loop-control-flow work this ADR's investigation traced through,
not by this change. This ADR exists to record that the implementation already
covers the if/else case, with the file:line evidence above, so the next
reader does not have to re-derive it from scratch, and to document the one
actual code change (the gate) and its test coverage.

### What was not changed, and why it is safe not to

- **No new `LoopRegion`-like struct.** See above — nothing downstream reads
  one for a non-restarting Switch/Merge pair.
- **No change to `dspBuildLoopRegions`.** It already tolerates (does not
  error on, does not need to claim) a non-loop Merge; verified by reading, not
  inferred.
- **No change to segmentation/capturability.** `isFunctionalReplayable()`
  already excludes every control-flow slot type uniformly.
- **No change to `CF_SWITCH`/`CF_MERGE` execution.** Already generic.

### Scope note: nested loops inside an if-branch, or an if inside a loop body

This change does not alter how `dspBuildLoopRegions`/the Java loop-region
builder (`DynamicShapePlanCompiler.java`'s "Step 6c" loop-region block,
immediately below the relaxed gate) detect loops: a loop nested inside an
if/else branch, or a plain if/else nested inside a while loop's body, still
goes through the identical `isLoopMerge`/`mergesByPredicate` machinery,
unaffected by whether some *other* Merge in the same plan is if/else-shaped.
The gate in this ADR runs once per `CF_MERGE` slot, independently; it does
not care what else is in the plan.

## Consequences

- DSP no longer declines (falls back to the standard interpreted path for) a
  plan built with `SameDiff.ifCond`/`ControlFlow.ifCond`, provided the rest of
  the plan would otherwise be DSP-eligible.
- A single compiled plan correctly replays *either* branch across repeated
  calls, re-evaluating the predicate and the dead-flag state fresh each
  execution — not a decision baked in once at compile or first-call time. This
  is the behavior `DspIfElseControlFlowTest` (new,
  `platform-tests/.../DspIfElseControlFlowTest.java`) exercises directly: the
  same `SameDiff`/plan is called with inputs that flip the predicate across
  calls, including flipping back, to rule out the dead-flag state sticking to
  whichever branch ran first.
- A genuinely unrecognized Merge shape (fed by neither a Switch nor a
  NextIteration) still declines to the standard path, unchanged.

## Cross-references

- ADR-0061 (DynamicShapePlan Execution) — the base slot/segment architecture;
  already documented control-flow slots as excluded from capture (consistent
  with, not contradicted by, this ADR).
- ADR-0152 (List-valued DSP slots for TensorArray and list ops) — the sibling
  precedent for this exact pattern: a Java-side compile-time bail removed
  once tracing the native side showed the real blocker was narrower (or, as
  here, nonexistent) once existing generic mechanisms were accounted for.
