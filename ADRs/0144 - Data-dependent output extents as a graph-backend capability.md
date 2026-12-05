# ADR 0144: Data-dependent output extents as a graph-backend capability

## Status

Proposed. Implementation complete in the files listed below. This agent does
not build or run tests — see **Tests** for the exact commands the
coordinating build/test agent must run before this ADR can move to Accepted.

ADR-0152 (list-valued DSP slots) is the second consumer of the live-host,
non-capturable admission gate this ADR establishes: a list op's output shape
depends on the list's current contents the same way `where_np`/`choose`'s
depends on input values, so list slots flow through the same
`isCapturable`/`isFunctionalReplayable` predicate set this ADR describes,
rather than a second, parallel exclusion path.

## Context

Some native ops have an output shape that depends on the *values* of an
input, not merely its shape — `hasOpTrait(OP_TRAIT_DYNAMIC_OUTPUT_SIZE)`
(`hasDynamicOutputSize()`), set by the op's own `addTraits()`. `where_np`
(`libnd4j/include/ops/declarable/generic/boolean/where_np.cpp`) is the
canonical example: its single-input coordinate form returns
`condition->rankOf()` separate 1-D INT64 outputs, one per axis, each of
length `numOfTrue(condition)` — a count the op's own
`DECLARE_SHAPE_FN` only knows after reducing the condition's values
(`reduceNumber(reduce::CountNonZero, ...)`), via
`ConstantShapeHelper::getInstance().vectorShapeInfo(numOfTrue, INT64)`
per output when `numOfTrue > 0`, or a single `emptyShapeInfo(INT64)` entry
when `numOfTrue == 0`. `choose`
(`libnd4j/include/ops/declarable/generic/boolean/choose.cpp`) carries the
same trait.

Before this change, the only predicate anywhere in DSP that reacted to this
trait was `NativeSlot::isCapturable()`, which (correctly) excludes such ops
from CUDA-graph capture/replay — a captured graph replays fixed pointers and
fixed shapes, and a data-dependent extent is neither. The problem: segment
admission for *every* compiler lane (OpenVINO, Triton, CPU-MLIR, oneDNN
Graph, ACL, NNAPI, MLX, …) used `isCapturable()`-adjacent eligibility as its
only signal, conflating "cannot be captured into a CUDA graph" with "cannot
be compiled by any graph backend at all." These are different concerns. A
compiler lane that compiles one program per input *shape* key (not per
output *extent*) — as OpenVINO already does for `where_np`'s existing,
unmodified `ov::op::v3::NonZero` + `ov::op::v8::Gather` lowering — can
perfectly well compile such an op once and read back its actual extent from
its own output tensor at every execution, without ever touching capture or
replay. The missing piece was a safe way for a backend to install that
runtime-sized result back into the plan's output slot.

`Where` (capitalized; `libnd4j/include/ops/declarable/generic/boolean/where.cpp`)
is a different, unrelated op with the same trait: its single-input form
returns one 2-D `[numOfTrue, conditionRank]` coordinate-matrix output, not
`where_np`'s per-axis 1-D vectors. Both are covered by the same capability
flag below; only `where_np`'s OpenVINO path is implemented and tested here.

## Decision

### Capability flag

`GraphBackendPlanningPolicy::supportsDataDependentExtents`
(`libnd4j/include/graph/GraphBackend.h`) — a new backend-declared capability,
independent of capturability. OR-aggregated across the resolver chain by
`GraphBackendResolver::aggregatePlanningPolicy`
(`libnd4j/include/graph/GraphBackendResolver.h`), the same pattern already
used for every other boolean policy field.

### Central, backend-neutral admission gate

`GraphBackendResolver::resolveSegment` / `segmentRejection`
(`GraphBackendResolver.h`) take an added
`bool rangeHasDataDependentExtent = false` parameter. Inside the shared
`admit` lambda:

```cpp
(rangeHasDataDependentExtent &&
 !backend->planningPolicy(request).supportsDataDependentExtents) ||
```

A backend is admitted into a segment range carrying a data-dependent-extent
op only if it has opted in; every other admission condition (`isAvailable`,
`isResolvable`, `canResolveSegment`) is unchanged and still applies on top.
`segmentRejection` reports a truthful, specific reason
("does not support data-dependent output extents (where_np/NonZero-style)
in this range") when this is what blocked a candidate, instead of falling
through to that backend's own generic rejection message.

`graphBackendAdmitsSegment`
(`libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp`) computes
`rangeHasDataDependentExtent(slots, start, end)` by scanning the range for
any slot whose op is `hasDynamicOutputSize()`, and threads the result through
every call site that reaches `resolveSegment`/`segmentRejection`:
`compileAndSealSegments()`, `setSegmentBackendOverride()`,
`placeSegmentBackend()`.

**`NativeSlot::isCapturable()` and `isCompilerBackendEligible()` are
untouched.** The widening happens only at the `isSlotBackendEligible` call
site inside `buildSegments()`, and only for the specific candidate backend
whose `planningPolicy()` advertises the capability. A data-dependent-extent
range therefore remains permanently ineligible for CUDA-graph capture/replay
(via `isCapturable()`), while becoming admissible to an opted-in,
non-capturing compiler lane.

### AUTO placement

On CPU, OpenVINO leads AUTO's competitive placement (ADR-0142), and AUTO keeps
capture topology. Its slot eligibility is `isCapturable()`, which every
data-dependent extent fails, so a widening limited to compiler-topology modes
(`requiresCompilation`, Vulkan replay) never reached the mode OpenVINO actually
runs in. A where_np slot stayed in its own non-capturable segment, was never
offered to a graph backend, and ran natively.

Under a compiler-placement mode that keeps capture topology
(`needsJitBackend && !useCompilerTopologyEligibility`), `buildSegments()`
widens such a slot more narrowly than in a compiler-topology mode:

- **Per operation.** The slot is eligible only when a candidate that declares
  `supportsDataDependentExtents` is available and resolvable and admits the
  operation itself (`canResolveSlot`).
- **Per range.** The build loop places a boundary wherever extending a
  capturable range that holds such a slot (or extending into one) yields a
  range no supporting backend admits (`resolveSegment(...,
  rangeHasDataDependentExtent=true)`). The small-transparent merge pass
  applies the same rule. A widened slot therefore never pulls a neighbor off a
  lane that would otherwise own it. Without this rule, an op OpenVINO cannot
  map would make the merged range fall to emulated replay, and every other
  backend would refuse it.

CUDA AUTO is unchanged: none of its candidates declares the capability.

### Allocation ownership: `DynamicOutputResizer`

A backend must never `new`/`delete` an `outputSlots[]` entry directly. The
new abstract interface `DynamicOutputResizer`
(`GraphBackend.h`) is the only backend-safe path to resize/reallocate a
dynamic-output NDArray slot:

```cpp
class DynamicOutputResizer {
 public:
  virtual NDArray* resizeDynamicOutputSlot(int slotIdx,
                                            const LongType* newShapeInfo) = 0;
  virtual ~DynamicOutputResizer() = default;
};
```

Concrete implementation: `resizeDynamicOutputSlotForBackend(int slotIdx,
const LongType* newShapeInfo)` on `NativeDynamicShapePlan`
(declared in `NativeDynamicShapePlan.h`, implemented in
`impl/NativeDynamicShapePlan.cpp` ~lines 1700-1764). It mirrors the existing
native slot-by-slot `DYNAMIC_OUTPUT_REWIDEN` reuse pattern exactly:

- zero-copy reuse — `cached->setShapeInfo(newShapeInfo)` — when the existing
  slot has a live `DataBuffer` with a matching dtype and
  `requiredBytes <= cachedDb->getLenInBytes()`;
- otherwise `clearOutputSlot(slotIdx, tag, /*deferDelete=*/true)` followed by
  a fresh `new NDArray(newShapeInfo)` and `writeOutputSlot(slotIdx, ...)`.

Both `writeOutputSlot`/`clearOutputSlot` are the plan's own pre-existing
public building blocks (already used by every other output-slot mutation
path), not new raw-pointer surgery. The function always returns a non-null
`NDArray*`, throwing via `DSP_THROW` on error — no silent fallback.

`PlanDynamicOutputResizer`
(`impl/NativeDynamicShapePlan_segments.cpp`) is the concrete adapter:

```cpp
class PlanDynamicOutputResizer : public DynamicOutputResizer {
 public:
  explicit PlanDynamicOutputResizer(NativeDynamicShapePlan* plan) : plan_(plan) {}
  NDArray* resizeDynamicOutputSlot(int slotIdx, const LongType* newShapeInfo) override {
    return plan_->resizeDynamicOutputSlotForBackend(slotIdx, newShapeInfo);
  }
 private:
  NativeDynamicShapePlan* plan_;
};
```

It is constructed only when the resolved segment's
`resolvedGraphBackendPolicy.supportsDataDependentExtents` is true, and passed
as the new 9th argument of a `GraphBackend::executeSegment` overload
(`GraphBackend.h`, additive — the existing 7/8-arg signatures are untouched,
so backends that never opted in need no changes at all). It is threaded via
`static thread_local DynamicOutputResizer* dynamicOutputResizer_` on
`OpenVinoGraphBackend`, set/cleared around the call — mirroring the
pre-existing `static thread_local NativeSlotExecutor nativeExecutor_`
pattern already used for the native-slot callback.

### OpenVINO opts in

`OpenVinoGraphBackend::planningPolicy()` sets
`policy.supportsDataDependentExtents = true;`. In
`OpenVinoGraphBackend.cpp`'s island executor (`runIsland`):

1. A one-time-per-island `std::vector<bool> isDynamicExtentOutput(...)`
   precomputation scans `slots[island.startSlot..island.endSlot]`'s
   `wiring.outputSlotIndices`/`numOutputs` to find each OV output's producer
   `NativeSlot` and check `hasDynamicOutputSize()`. (`OvIsland` has no
   per-output producer-slot map of its own, so this is a local scan, not a
   new stored field.)
2. **Pre-infer** ("set output tensors" loop): any output flagged by step 1 is
   skipped — there is no fixed-extent host tensor to bind in advance.
3. **Post-infer** (validation loop, right after
   `NDArray* arr = outputSlots[outIdx];`): for a flagged output, read OV's
   own post-inference tensor shape (`actualElements`), build the exact native
   shape via `ConstantShapeHelper::getInstance().emptyShapeInfo(outDt)` (zero
   elements) or `.vectorShapeInfo(actualElements, outDt)` (non-empty) — the
   same two calls `where_np`'s own `DECLARE_SHAPE_FN` uses, so the OV path is
   bit-exact with the native shape-inference contract, not merely
   shape-compatible. It then fails closed (`fail(...)`) if
   `dynamicOutputResizer_` is unexpectedly null, otherwise calls
   `dynamicOutputResizer_->resizeDynamicOutputSlot(outIdx, newShapeInfo)`,
   updates `outputSlots[outIdx]` to the (possibly reallocated) result, and
   `memcpy`s OV's own tensor data into it when non-empty.
4. The subsequent "copy each staged output" loop skips these outputs (step 3
   already fully handled the copy). The "mark output arrays as
   host-authoritative" loop needs no change — it already reads
   `outputSlots[outIdx]`, which step 3 already repointed.

`#include <helpers/ConstantShapeHelper.h>` was added to
`OpenVinoGraphBackend.cpp` for step 3's shape construction.

### Shape-key behavior: unaffected, pre-existing

OpenVINO's artifact kind is `GraphBackendArtifactKind::DIRECT_COMPILED`,
which already makes `directBackendNeedsLiveLayoutKey = true`
(`computeSegmentShapeKey`) — OV already recomputes its own shape key live on
every call, independent of this change. This capability does not alter
*when* OV recompiles; it only changes what happens to the *output NDArray*
after a compiled program executes with a different data-dependent extent
than a previous call with the same input shape. The compiled OV program
itself — and the plan's segment structure/backend assignment — is keyed on
the condition's *placeholder shape*, not on the runtime true-count, so the
same compiled program and the same segment assignment are reused across
every call with that shape, regardless of how many elements are true.

### Freeze/replay interaction

A data-dependent-extent range is, by the untouched `isCapturable()` gate,
never eligible for CUDA-graph capture/replay and never promoted through
`argTableGeneration`'s fast-replay path — it is compiler-topology-eligible
only. No change was made to `needsArgRefresh()`/`bumpArgGeneration()`,
`tl_dspExecutionStream`, or any freeze/replay bookkeeping; this capability
is purely additive to the *non-replayed*, compiled-segment execution path.

## Why this is safe

- **No relaxation of capturability.** `isCapturable()`/
  `isCompilerBackendEligible()` are untouched; the only widened call site is
  `isSlotBackendEligible` in `buildSegments()`, gated per-backend on its own
  advertised `supportsDataDependentExtents`.
- **No effect on backends that don't opt in.** `rangeHasDataDependentExtent`
  defaults to `false`; every backend except OpenVINO is unaffected by this
  change because the new resolver parameter only matters when true.
- **No raw output-slot pointer surgery.** All mutation goes through the
  plan's own `writeOutputSlot`/`clearOutputSlot`, the same building blocks
  every other output-slot path already uses.
- **No sync CUDA APIs introduced.** `resizeDynamicOutputSlotForBackend` and
  the OV post-infer handler only touch host-side NDArray/DataBuffer
  bookkeeping plus one `memcpy` from OV's already-synchronized output
  tensor; nothing here adds a device synchronization.
- **No fallback.** If a data-dependent-extent op cannot be admitted into any
  opted-in compiler lane, segment admission simply does not place it there —
  exactly as before this change, it falls to the pre-existing native
  slot-by-slot path. Compiler-lane support is additive and opt-in, never
  required for correctness.
- **Fails closed.** If OpenVINO's post-infer handler ever reaches a
  data-dependent-extent output with `dynamicOutputResizer_ == nullptr`, it
  calls `fail(...)` rather than silently emitting a wrong-sized output.

## GPU lane plan (Vulkan, Triton/CUDA): historical status as of 2026-10-24

Per scope at that point in the campaign, this section recorded a plan rather
than a shipped implementation; see the 2026-10-30/31 update (g1-dynout) at
the end of this ADR for the implementation that landed.

**CUDA graph capture is fundamentally incompatible with this capability on
any lane**, by construction: `isCapturable()` already excludes
data-dependent-extent ranges from capture/replay, and that gate is correct
and untouched. A future CUDA/Triton opt-in would only ever apply to a
*non-captured* compiled-island execution (e.g. a Triton-compiled segment
running outside graph replay, or a gap/native region straddling a captured
boundary) — never inside a replayed graph.

For such a non-replayed CUDA/Triton path, the mechanical shape is the same
as OpenVINO's: compile a program keyed on the input *shape*, run a
stream-compaction kernel (a `NonZero`-style parallel prefix-sum + scatter,
which Triton/CUDA have no existing emitter for today — this would be new
kernel work, not a lowering of an existing primitive), read back the
compacted count, and call the same `DynamicOutputResizer` abstraction to
install the right-sized result. Reading the compacted count back from device
to host is an inherent synchronization point for *any* stream-compaction
approach to this problem — it is not a new regression introduced by adding
compiler-lane support: `where_np`'s own existing native CPU/CUDA
implementation already performs a blocking `reduceNumber(CountNonZero, ...)`
before it can size its own output, for exactly the same reason. A CUDA/Triton
`GraphBackend` opting into `supportsDataDependentExtents` would need to
perform that read on a dedicated stream outside the graph-capture path (the
same pattern `tl_dspExecutionStream`/`tl_dspGapStream` already use to keep
H2D and gap ops off the replayed stream), not inside any capturable region.

For Vulkan: `VulkanKernelEmitterCatalog`/`VulkanOpLowerings` has no
`NonZero`/compaction recipe today. Adding one would need a new emitter
recipe (parallel prefix-sum + scatter, descriptor-hash cached like every
other Vulkan recipe) plus the same `DynamicOutputResizer` hookup;
`VulkanGraphBackend` would only set `supportsDataDependentExtents = true`
once that recipe exists and is tested. Not attempted here — this effort had
no local Vulkan SDK/compiler target to build or run against (consistent with
ADR-0143's Vulkan note on the same machine).

## Files changed

Header edits (widely- or narrowly-included; listed per project convention —
expect a longer rebuild for the first three):

- `libnd4j/include/graph/GraphBackend.h` — `supportsDataDependentExtents`
  flag, `DynamicOutputResizer` interface, additive 9-arg `executeSegment`
  overload.
- `libnd4j/include/graph/GraphBackendResolver.h` — `resolveSegment` /
  `segmentRejection` gain `rangeHasDataDependentExtent`;
  `aggregatePlanningPolicy` ORs `supportsDataDependentExtents`.
- `libnd4j/include/graph/NativeDynamicShapePlan.h` — declares
  `resizeDynamicOutputSlotForBackend`. Most widely-included DSP header in
  this set.
- `libnd4j/include/graph/cpu/OpenVinoGraphBackend.h` — narrowly included
  (only by its own `.cpp` / backend registration); adds
  `policy.supportsDataDependentExtents = true;`, the two `executeSegment`
  override declarations, `static thread_local DynamicOutputResizer*
  dynamicOutputResizer_;`.

Non-header implementation:

- `libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp` —
  `resizeDynamicOutputSlotForBackend`.
- `libnd4j/include/graph/impl/NativeDynamicShapePlan_segments.cpp` —
  `PlanDynamicOutputResizer`, `rangeHasDataDependentExtent` computation,
  conditional 9-arg `executeSegment` call site.
- `libnd4j/include/graph/cpu/OpenVinoGraphBackend.cpp` — the
  `isDynamicExtentOutput` precomputation, pre-infer skip, post-infer
  resize/copy, staged-copy-loop skip; `#include
  <helpers/ConstantShapeHelper.h>` added.

Test:

- `platform-tests/src/test/java/org/nd4j/autodiff/samediff/dsp/DspOpenVinoWhereNpCoordinatesTest.java`
  (new).

## Tests

```
cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
  /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-native \
  -Dtest=DspOpenVinoWhereNpCoordinatesTest \
  2>&1 | tee /tmp/dsp-openvino-where-np-coordinates.log
```

Must be run after rebuilding the CPU native backend (OpenVINO is a CPU-lane
backend) via the CPU build command in `AGENTS.md`'s Build Commands section,
since the change touches `libnd4j`. The test runs on CPU/native only
(`assumeTrue` guards it); it is not applicable to the CUDA backend.

Given the existing DSP regression gate's emphasis on cross-test isolation,
also run the broader OpenVINO matmul-arguments test in the same JVM to catch
any cross-test state leakage from the new thread-local
`dynamicOutputResizer_`:

```
cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
  /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-native \
  -Dtest=DspOpenVinoWhereNpCoordinatesTest,DspOpenVinoMatmulArgumentsTest \
  2>&1 | tee /tmp/dsp-openvino-where-np-and-matmul.log
```

## 2026-10-24 update: GPU lane status at that point in the campaign

Picking up the "GPU lane plan" section above. No build or test was run by
this worker (syntax-check only); findings below are from static reading of
`TritonGraphBackend`/`GraphBackend`/`NativeDynamicShapePlan*` plus the exact
CUDA batch log at
`.kompile/process-output/c6a7a362-0479-4ce0-95e2-994b32e9b03c/proc-5809.log`.

**One root-cause fix landed** (not part of the GPU-lane capability itself,
but blocking two of `CompactionKernelStagesParityTest`'s ten forms from ever
reaching the capability question): `where_np`'s `DECLARE_TYPES`
(`libnd4j/include/ops/declarable/generic/boolean/where_np.cpp`) added
`OP_TRAIT_DYNAMIC_OUTPUT_SIZE` unconditionally, so its 3-input elementwise/
row-select form (`block.width()==3`, shape fixed at `denseOutputShapeInfo
(inputShape->at(1))` — a function of input *shape*, never input *values*)
was incorrectly treated as data-dependent, the same as its genuinely
data-dependent 1-input coordinate form. `where.cpp`'s `Where` op and
`select.cpp` already avoid this exact trap by also declaring
`OP_TRAIT_TERNARY_ELEMENTWISE`, which is the generic (never op-name-keyed)
signal `NativePlanCompiler.cpp:604-607` and `NativeDynamicShapePlan.cpp:
2660-2663`'s shared "`hasOpTrait(OP_TRAIT_TERNARY_ELEMENTWISE) && numInputs
== 3`" rule uses to clear `OP_TRAIT_DATA_DEPENDENT`/
`OP_TRAIT_DYNAMIC_OUTPUT_SIZE` for that one instantiation. Added the same
trait to `where_np`. Fixes the `replace`/`rows` forms (3-input `WhereNumpy`)
in `CompactionKernelStagesParityTest` — confirmed from `proc-5809.log`: the
32 failing cases of that 40-case test are exactly indices 1-32 (forms
`where`, `where_np`, `replace`, `rows`, `unique`, `counts`, `nanCounts`,
`listdiff`), not the 8 the dispatch brief for this assignment described (it
named `in_top_k`/`invalidTargets` as failing and `replace`/`rows` as
passing — the reverse of what the log actually shows; `in_top_k`/
`invalidTargets`, indices 33-40, already pass because `in_top_k`'s output
extent is fixed by its `k` attribute, never data-dependent). Syntax PASS on
cpu/cuda/tpu/vulkan (exact TU, nonprovisional).

**The remaining 6 forms (`where`, `where_np`'s 1-input coordinate form,
`unique`, `counts`, `nanCounts`, `listdiff`) genuinely need the capability
this ADR defines, on the Triton/CUDA lane, and that capability is not wired
up.** Two concrete, static findings on why not, so the next worker does not
have to rediscover them by trial and error against a capture-safety-critical
code path with no DSP_DIAG/build loop to verify against:

1. `TritonGraphBackend::planningPolicy()` (`gpu/TritonGraphBackend.cpp:133-
   141`) unconditionally sets `policy.requiresPlatformReplayHandle = true;`
   and `policy.artifactKind = GraphBackendArtifactKind::
   PLATFORM_REPLAY_REQUIRED;` — the same declaration `NvrtcGraphBackend.h`/
   `PtxGraphBackend.h` make. `GraphBackendArtifactKind` has no
   `PLATFORM_REPLAY_REQUIRED` branch anywhere in
   `NativeDynamicShapePlan_segments.cpp`'s shape-key/lifecycle bookkeeping
   (only `DIRECT_COMPILED` and `BACKEND_REPLAY_HANDLE` are ever compared
   against); `requiresPlatformReplayHandle` itself is consulted in exactly
   one place (`NativeDynamicShapePlan.cpp:9175-9186`, the OOM-deferred-retry
   branch) to keep using the compiled artifact instead of falling back to
   slot-by-slot while capture is deferred. Simply flipping
   `supportsDataDependentExtents = true` on this policy, by itself, widens
   *admission* (`isSlotBackendEligible`/`graphBackendAdmitsSegment`) without
   touching *execution*: nothing here establishes that a `[start,end]` range
   containing a `hasDynamicOutputSize()` slot — permanently
   `isCapturable() == false` by this ADR's own untouched invariant — has a
   defined, non-replayed execution path through whatever
   `platformExecuteSegmentWithBackends` / the Triton kernel-launch machinery
   actually does with `requiresPlatformReplayHandle == true`. Unlike
   OpenVINO (`artifactKind == DIRECT_COMPILED`, which already recomputes its
   shape key live on every call with no capture involved at all), Triton's
   declared artifact kind implies the opposite default. The one piece of
   positive evidence that single-op *standalone* Triton kernel sections
   (`isStandaloneSlotProgram`/`TritonStandaloneSlotProgram.cpp` —
   `hasCompactionProgram()` covers `where`/`where_np`/`unique`/
   `unique_with_counts`/`listdiff`/`in_top_k` uniformly, no per-op
   distinction) might already execute outside full segment capture is that
   `in_top_k`/`invalidTargets` — fixed-extent, `isCapturable()==true`,
   same `hasCompactionProgram()` dispatch, same standalone-slot build/admit
   functions — already pass today. That does not prove a *non-capturable*
   standalone section behaves the same way; it was never exercised, because
   admission rejects it first. **Next step, not done here**: a CUDA build
   with `-Dnd4j.dsp.diagnostics=ALL -Dnd4j.dsp.diagnostics.level=full`
   (categories `COMPILE,GRAPH_REPLAY,EXECUTE`) run against a minimal
   single-op `unique` graph, after temporarily flipping
   `supportsDataDependentExtents = true` on `TritonGraphBackend`, to observe
   whether a non-capturable standalone section already takes a "launch once
   per call, no graph node" path or whether it is routed into
   `platformExecuteSegmentWithBackends`'s replay-handle machinery
   regardless. Only that observation can tell whether the remaining work is
   "wire a `DynamicOutputResizer` after an existing non-captured execution"
   (small, like OpenVINO) or "build a new non-replayed Triton execution mode
   first" (the large, genuinely new infrastructure the original "GPU lane
   plan" section above anticipated).

2. Vulkan has **no `GraphBackend` subclass at all** today —
   `grep -r ": public GraphBackend" libnd4j` lists Hexagon, oneDNN, MLIR-CPU,
   NVRTC, PTX, Triton, TPU, NNAPI, ACL, MLX, OpenVINO, never Vulkan. Vulkan's
   own `SelectedBackend::VULKAN_REPLAY` (`NativeDynamicShapePlan.h:147`,
   literally commented `"Legacy Vulkan replay path pending GraphBackend
   migration"`) is a parallel, pre-`GraphBackendResolver` admission/
   execution path (`graph/vulkan/NativeDynamicShapePlan.cpp`,
   `VulkanSegmentRecorder`/`VulkanReplayHandle` — itself a record-once/
   replay-fence-complete model structurally analogous to CUDA graph capture,
   gated on `segment.def.isCapturable`). `supportsDataDependentExtents` is a
   `GraphBackendPlanningPolicy` field; there is no Vulkan `planningPolicy()`
   override to set it on, and `isCapturable()` already permanently excludes
   `hasDynamicOutputSize()` ranges from `VULKAN_REPLAY` for exactly the same
   capture-safety reason it excludes them from CUDA graphs. Opting Vulkan
   into this ADR's capability is therefore not a one-line change at all: it
   is blocked on the pre-existing, independently-tracked "legacy Vulkan
   replay path pending GraphBackend migration," which is its own,
   much larger migration, out of scope for a single compaction-family
   worker to improvise.

**Not done, deliberately, rather than guessed**: flipping
`supportsDataDependentExtents` for Triton or adding it for Vulkan, and any
`DynamicOutputResizer`-calling execution code for either lane. AGENTS.md's
explicit position on this class of code ("no sync CUDA APIs in any capture/
replay path," "never add a fallback path," graph-replay regressions as a
"recurring AI-generated regression" category) and this worker's hard "no
build, no test" constraint make guessing here the wrong trade — a wrong
guess in capture/replay code fails silently or corrupts memory, not loudly.

## 2026-10-25 update: Triton admission + non-replayed dispatch wired; kernel-level upper-bound sizing still open

Implementation-only worker, no build/test run (syntax-check only, see Files
changed below). Picks up exactly the two findings from the 2026-10-24
update above.

### What changed

1. **`TritonGraphBackend::planningPolicy()`** (`gpu/TritonGraphBackend.cpp`)
   now sets `policy.supportsDataDependentExtents = true;`. This alone only
   widens *admission* (`isSlotBackendEligible`/`graphBackendAdmitsSegment`),
   exactly as the 2026-10-24 update's finding #1 predicted — the remaining four changes
   below are what makes *execution* defined and capture-safe.

2. **New persisted fact, `GraphSegmentDef::rangeHasDataDependentExtent`**
   (`NativeDynamicShapePlan.h`, next to `isCapturable`/`hasValueDepOps`/
   `hasDynamicBoundaryInputs`). Set in `buildSegments()`
   (`impl/NativeDynamicShapePlan.cpp`) at both segment-close sites, via the
   existing backend-neutral `rangeHasDataDependentExtent(slots, start, end)`
   scan (the same one `graphBackendAdmitsSegment` already used) — **not**
   the AUTO-placement-only `currentHasDataDependentExtent` local the original
   dispatch brief for this work pointed at: that local is gated on
   `autoPlacementDataDependentExtents = !useCompilerTopologyEligibility && ...`,
   which is false for `GEM_TRITON` (`ModeContract::forMode` sets
   `requiresCompilation = true` for case 5, so `useCompilerTopologyEligibility`
   is true there), so it stays false for every Triton segment regardless of
   content. The persisted field had to be backend/mode-neutral to be useful
   to the CUDA-only call sites below, which run under `GEM_TRITON`, not
   `GEM_AUTO`.

3. **`platformShouldUseGraph`** (`impl/NativeDynamicShapePlan_cuda.cu`) now
   returns `false` when `segment.def.rangeHasDataDependentExtent`, checked
   right after the existing `!segment.def.isCapturable` check. This is the
   fix for the 2026-10-24 update's core finding: `GraphSegmentDef::isCapturable` is
   overloaded (CUDA-capturable vs. compiler-admission-eligible), and once
   admission widens it to `true` for a compiler-topology mode, the *capture*
   decision must independently stay narrow. Without this line,
   `platformShouldUseGraph` would return `true` and
   `platformExecuteSegmentWithBackends`'s `GRAPH_BACKEND` case
   (`impl/NativeDynamicShapePlan_cuda.cu`) unconditionally calls
   `executeSegmentWithGpuGraph` — real CUDA-graph capture — for a segment
   whose output extent is only known after this call's own execution. That
   would have been the silent-corruption failure mode AGENTS.md warns about.

4. **Shared dispatcher** (`dispatchSegment`,
   `impl/NativeDynamicShapePlan.cpp`, right after the existing
   `if (platformShouldUseGraph(seg))` block): when
   `seg.def.selectedBackend == GRAPH_BACKEND &&
   seg.def.rangeHasDataDependentExtent`, calls `executeSegmentWithGraphBackend`
   directly — the same compiled-but-not-replayed lane the CPU stub
   (`cpu/NativeDynamicShapePlan_cuda_stubs.cpp`) already uses unconditionally
   for every `GRAPH_BACKEND` segment. This answers the 2026-10-24 update's open
   question #1 directly, from reading `executeSegmentWithGpuGraph` vs.
   `executeSegmentWithGraphBackend`/`executeSegmentWithSpecificBackend`
   rather than from a diagnostic build: `executeSegmentWithGpuGraph` is the
   *only* function in the codebase that calls `beginCapture`
   (`impl/NativeDynamicShapePlan_gpubackend.cu`, confirmed by grepping every
   `beginCapture` call site back to its enclosing function —
   `segDispatchCaptureOrDirect`/`segDispatchReplay`/the merged-capture path
   are all nested calls reached only from inside it); `executeSegmentWithSpecificBackend`'s
   actual `backend->executeSegment(...)` call is an ordinary stream-ordered
   kernel launch with no capture assumption (`TritonGraphBackend::executeSegment`,
   `gpu/TritonGraphBackend_execute.cu`, checks `cudaStreamIsCapturing` itself
   and handles both cases). So the "non-replayed Triton execution mode" the
   original GPU-lane plan anticipated as new infrastructure **already
   exists** — it is this exact compiled-lane function, previously reachable
   on CUDA only through `platformShouldUseGraph` returning `true` and thus
   never used for anything other than feeding `executeSegmentWithGpuGraph`.
   `GraphBackendResolver::resolveSegment`'s call inside
   `executeSegmentWithGraphBackend` (`impl/NativeDynamicShapePlan_segments.cpp`)
   now also threads `seg.def.rangeHasDataDependentExtent` through as the
   `rangeHasDataDependentExtent` parameter (previously defaulted `false`
   there), so a candidate that has not opted in is excluded at this gate
   too, not only at `graphBackendAdmitsSegment`.

5. **Defense in depth**: `executeSegmentWithGpuGraph`
   (`impl/NativeDynamicShapePlan_gpubackend.cu`) now throws
   (`DSP_THROW_SEG`) immediately if `seg.def.rangeHasDataDependentExtent`,
   before any other work (including the `allFrozenConstants` check). This
   makes "never capture a data-dependent-extent range" a hard invariant at
   the single real entry point rather than relying on every caller
   remembering `platformShouldUseGraph`'s result.

6. **`TritonGraphBackend`'s new 9-arg `executeSegment` override**
   (declared `gpu/TritonGraphBackend.h`, implemented
   `gpu/TritonGraphBackend_execute.cu`, right after the existing plain
   7-arg `executeSegment`). `GraphBackendPlanningPolicy::supportsDataDependentExtents`
   is a request-level (backend-wide) flag, not a per-segment one, so once it
   is `true`, `executeSegmentWithSpecificBackend`
   (`impl/NativeDynamicShapePlan_segments.cpp`) routes **every** segment
   this backend resolves through the resizer-carrying overload, ordinary
   segments included; only `seg.def.rangeHasDataDependentExtent`
   distinguishes the two cases inside it. An ordinary segment forwards
   unchanged to the plain `executeSegment()` — zero behavior difference
   from before this change. A data-dependent-extent segment now runs a full
   grow/launch/shrink pipeline on **every** call (not just the first), so
   admission really does mean "correct on every call" — see the next
   section for the mechanics that replaced the original log-and-forward
   placeholder.

### How the kernel leg works (supersedes the earlier open question about the resizer)

The prior update above correctly identified three facts (kept for the
record, since they are still exactly why the design below looks the way it
does): the compiled kernel's addressing is baked at IR-build time; the
kernel's own `exclusiveScan` already computes the true count but only as
intra-kernel scratch; and `executeSegment` is reached only on calls after
the native warmup, i.e. exactly when a true-count change could occur
undetected by the shape key. Those facts motivate — and are now resolved
by — three central/shared pieces plus a per-call pipeline in Triton's own
`executeSegment`:

**1. Central upper-bound widening, shared with Vulkan's future lane.**
`kernelspec::widenCompactionContractToUpperBound(CoordinateCompactionContract&)`
(declared `kernelspec/CoordinateCompactionContract.h`, implemented
`kernelspec/impl/CoordinateCompactionContract.cpp`) widens an already-`ok()`
contract's data-dependent outputs to the static upper bound derivable from
the INPUT shapes alone, and records which outputs are data-dependent in a
new `std::vector<bool> outputIsDataDependentLength` field on the contract.
Per-kind upper bounds (all derived from `conditionLength`/`inputLengths[0]`,
never from any previously-observed output length):
  - `WHERE_COORDINATES` (1-input coordinate form): `[conditionLength, rank]`.
  - `WHERE_NP` (1-input coordinate form): `[conditionLength]` per axis output.
  - `UNIQUE`: values `[inputLengths[0]]`; inverse indices are **not**
    widened — `describeCompactionContract` already fixes them at
    `inputLengths[0]` regardless of the true unique count.
  - `UNIQUE_COUNTS`: values and counts both `[inputLengths[0]]`; indices
    fixed, as above.
  - `LIST_DIFF`: values and indices both `[inputLengths[0]]` (the length of
    `x`, which is `conditionLength` for this kind too).
  - `countOnly` rows (the scalar count output), `IN_TOP_K`, and the 3-input
    `Where`/`where_np` replacement/row-selection/broadcast-selection forms:
    left untouched — their output shape is already fixed by broadcasting or
    is a length-1 scalar, never data-dependent in length.
  Called from `TritonCompactionProgram.inc`'s `buildTritonCompactionModule`
  right after `bindTritonCompaction` resolves the contract (not from
  `bindTritonCompaction` itself, which admission (`tritonCompactionAdmission`)
  also calls and must keep validating the concrete compile-time shape, not
  a bound) — so the compiled kernel's own addressing/strides/write bounds
  (`compactionStagesOf`'s scratch sizing and `emitCompactionStage`'s
  `output()` coordinate math, both driven by `contract.outputShapes`) are
  baked to the upper bound and therefore never depend on the true count.

**2. Count export needed no new mechanism.** `compactionStagesOf`
(`kernelspec/CompactionTemplates.h`) already lays out scratch stream 0 as
FLAGS (`max(1, conditionLength)` INT64) and stream 1 as the EXCLUSIVE_SCAN
prefix (`conditionLength + 1` INT64), and `emitCompactionStage`'s
`EXCLUSIVE_SCAN` case already writes the running total to stream 1's last
element (`writeScratch(dest=stream1, index(conditionLength), total)`) for
every kind that is not `IN_TOP_K`/row-selection/broadcast-selection. That
scratch already lives in the existing plan/kernel-owned, device-resident,
cross-call-persistent buffer (`CompiledKernel::cachedGenericScratchDevice`/
`cachedGenericScratchBytes`, `gpu/TritonGraphBackend_compile.cu`) — so the
true count was already being computed and already lived in a buffer the
backend already owns; it only needed a reader. The byte offset is always
`(max(1,conditionLength) + conditionLength) * sizeof(LongType)` into that
sub-kernel's scratch buffer, recomputed at execute time rather than
persisted (it is a pure function of `conditionLength`, identical to the
compile-time computation).

**3. The per-call pipeline in `TritonGraphBackend::executeSegment`
(9-arg override, `gpu/TritonGraphBackend_execute.cu`).** Runs three phases
around the unmodified kernel launch:
  - **Grow**: for every data-dependent output of every data-dependent slot
    in the segment, resolve the live contract
    (`resolveCompactionContractForSlot`, a new file-local helper that
    mirrors `bindTritonCompaction` but reads already-produced live shapes
    via `kernelspec::planSourceShapeInfo` instead of building an MLIR
    module) and call `dynamicOutputResizer->resizeDynamicOutputSlot` with
    the upper-bound shape (`buildCompactionOutputShapeInfo`, a new file-local
    helper matching each native op's own `DECLARE_SHAPE_FN` exactly: `where.cpp`,
    `generic/boolean/where_np.cpp`, `unique.cpp`, `listdiff.cpp`). This is
    zero-copy once a slot's cached buffer already reaches the upper bound
    (the `DynamicOutputResizer` contract, `GraphBackend.h`), so a segment
    that is compiled once and called many times with the same shape pays
    this cost once.
  - **Launch**: calls the unmodified plain `executeSegment()` — the kernel
    now writes into the already upper-bound-sized live outputs, using the
    same addressing it would have used anyway (widened identically at
    compile time by step 1 above).
  - **Shrink**: reads back the true count via one stream-ordered
    `cudaMemcpyAsync` into a thread-local pinned host word plus one
    `cudaEventSynchronize` on a thread-local event (`readBackCompactionCount`;
    never `cudaDeviceSynchronize`; the override independently asserts
    `!DebugHelper::streamIsBeingCaptured` on the segment stream and fails closed before this point even
    though `platformShouldUseGraph` should already have kept the segment
    off the capture lane), then calls `resizeDynamicOutputSlot` again with
    each output's true shape to shrink it down.

  **Deviation from the originally-sketched design** (a separate
  upper-bound staging buffer the kernel writes into, plus a device-to-device
  copy of the true-sized prefix into the live output): instead, the live
  output itself is grown to the upper bound before launch and the kernel
  writes directly into it, then it is shrunk after readback. This avoids
  touching this backend's ~2300-line, capture-and-replay-shared indirect-
  argument-pointer resolution code (`useIndirectArgs`/`useMultiPhaseLaunch`,
  which already re-reads `outputSlots[argMap.slotIndex]` fresh on every
  call specifically to decouple the compiled kernel's identity from live
  buffer addresses) in favor of the already-documented, already-used
  `DynamicOutputResizer` zero-copy-reuse contract. The safety guarantee is
  identical — the kernel never writes beyond allocated capacity — with no
  extra allocation and no extra copy. If the indirect-argument path turns
  out not to re-resolve live pointers the way its own design documentation
  states, the fix is to correct resolution at that call site, not to
  introduce a native/slot-by-slot fallback for the segment.

  Fails closed (`DSP_DIAG_SEG` + `KERNEL_FAILURE`, matching the plain
  `executeSegment()`'s own `failSegment` convention) when: the resizer is
  null, a contract cannot be resolved, the cached scratch buffer or its
  computed offset is missing/out of range, the readback itself fails, or
  the readback count exceeds the upper bound. There is no path left where
  the segment silently falls back to native/slot-by-slot execution or
  where the kernel writes directly into a count-sized live output.

**Practical effect**: `CompactionKernelStagesParityTest`'s six remaining
forms (`where`, `where_np`'s 1-input coordinate form, `unique`, `counts`,
`nanCounts`, `listdiff`) get past `setSegmentBackendOverride`'s admission
check (previously "the segment is not capturable") and execute through
Triton's real compiled compaction kernel correctly on every call, including
across a true-count change between calls against an already-compiled
segment of the same input shape — the gap the previous update flagged as
open is closed by the grow/launch/shrink pipeline above, not merely
narrowed. Not yet verified by a build/test loop (syntax-check only, see
Files changed below); the coordinator's build + DSP-diagnostics loop is the
next verification step.

### Further fixes from the same coordinator review

Two issues found in review of the round above, both fixed, both syntax-
checked:

1. **The count's byte offset is now derived once, not re-derived in the
   execute path.** A new central helper, `kernelspec::compactionTotalScratch`
   (`kernelspec/CompactionTemplates.h`, right after `compactionStagesOf`),
   answers "which scratch stream and element holds the published total"
   (buffer 1, element `conditionLength`, invalid for `IN_TOP_K`/
   `rowSelection`/`broadcastSelection`) from the contract alone — the same
   answer every lane, Vulkan's later port included, must use.
   `TritonCompactionProgram.inc`'s `buildTritonCompactionBinding` combines
   that answer with its own stream-to-byte packing (`offsets`, already
   computed there) into one byte offset at module-build time, recorded on
   two new fields: `TritonIRModule::compactionTotalScratchValid`/
   `compactionTotalScratchByteOffset` (`TritonIRBuilder_types.h`), copied to
   `CompiledKernel::compactionTotalScratchValid`/`compactionTotalScratchByteOffset`
   (`TritonGraphBackend.h`, next to `cachedGenericScratchBytes`) in
   `TritonGraphBackend_binary.cpp`'s existing field-copy block. The execute
   path's `lookupCompiledSegmentGenericScratch` (`TritonGraphBackend_execute.cu`)
   now returns these two fields as additional out-parameters; the 9-arg
   `executeSegment`'s SHRINK phase reads them and fails closed
   (`compactionTotalScratchValid` false, or the recorded offset exceeding
   the cached scratch buffer) instead of recomputing the layout. The long
   comment describing the scratch layout formula was deleted from the
   execute path and replaced with a pointer to the central helper.
2. **The readback event is now per-device.** The original thread_local
   `cudaEvent_t` was created on whichever device happened to be current the
   first time any thread called `readBackCompactionCount`, then reused
   forever — `cudaEventRecord` fails with an invalid-resource-handle error
   once that event is reused against a stream on a different device, a real
   bug on a multi-GPU host (this machine: RTX 4090 + RTX 3070 Ti) with
   segment device routing. Replaced with a thread_local
   `std::vector<cudaEvent_t>` indexed by device ordinal, lazily created
   per device, mirroring the existing per-device event vector in
   `NativeDynamicShapePlan_cuda.cu`'s cross-device signal path. The index is
   `cudaGetDevice()` read at the point of use; verified (by reading
   `impl/NativeDynamicShapePlan_cuda.cu`'s segment-device-binding step, and
   by grepping `TritonGraphBackend_execute.cu` for `cudaSetDevice`, which it
   never calls on the executeSegment path) that the caller always binds the
   current device to the segment's target device before any backend
   `executeSegment()` runs, so the device `cudaGetDevice()` reports here is
   always the device that owns `actualStream`. The pinned host word stays
   single per thread: pinned host memory is valid under CUDA's Unified
   Virtual Addressing as a `cudaMemcpyAsync` destination from any device's
   stream, so it needs no per-device duplication.

### Vulkan: still blocked, same reason as the 2026-10-24 update

Re-confirmed, not re-attempted: `grep -r ": public GraphBackend" libnd4j`
still never lists Vulkan. `VulkanGraphBackend` does not exist; Vulkan's
`SelectedBackend::VULKAN_REPLAY` is the pre-`GraphBackendResolver`,
record-once/replay path, structurally the same capture-safety concern as
CUDA graphs. Concrete file:line plan for a future Vulkan worker, building
on the SAME `kernelspec::hasCompactionProgram`/`CompactionTemplates`
machinery Triton's compiled lane uses (`VulkanSegmentRecorder.cpp` already
calls `kernelspec::hasCompactionProgram(slot)` at lines ~3711 and ~18465,
confirmed present today):

1. `libnd4j/include/graph/vulkan/VulkanCompactionLowering.inc` /
   `VulkanCompactionRecorder.inc`: `emitCompactionStageModule` bakes
   `outputLengths` at *record* time (the Vulkan analog of
   `buildTritonCompactionBinding` baking `TritonKernelArg::shape` at
   compile time) — same upper-bound-sizing gap as Triton, needs the same
   fix, ideally in the SHARED `kernelspec::CompactionTemplates`/
   `describeCompactionContract` layer so both backends get it from one
   change instead of two independently-drifting ones.
2. `libnd4j/include/graph/vulkan/VulkanSegmentRecorder.cpp`: add
   `supportsDataDependentExtents`-equivalent admission, but there is no
   `GraphBackendPlanningPolicy`/`planningPolicy()` override to set it on
   until Vulkan gets a real `GraphBackend` subclass — this is blocked on
   the independently-tracked "legacy Vulkan replay path pending
   GraphBackend migration" (`NativeDynamicShapePlan.h:147`'s comment),
   not a one-file fix.
3. Once (2) lands: the Vulkan equivalent of this update's items 3-5 above
   (a capture/record-eligibility guard analogous to `platformShouldUseGraph`,
   a dispatcher branch for the non-recorded compiled lane, a defense-in-depth
   guard at Vulkan's record-begin entry point) plus a `DynamicOutputResizer`
   hookup once (1)'s count-export exists.
4. Out of scope for a single worker without a local Vulkan SDK/compiler
   target to build or run against — same constraint ADR-0143 and the
   2026-10-24 update both already noted for this machine.

## 2026-10-25 update: the real blocker was never reached by the previous update — `requiresCaptureSafeNativeRanges` aggregation vetoed admission before the grow/launch/shrink pipeline ever ran

Implementation-only worker, no build/test run (syntax-check only, see Files
changed below; a CUDA `platform-tests` batch was running concurrently and
this worker was explicitly forbidden from building/testing). Root-caused why
`CompactionKernelStagesParityTest#centralPrograms*` failed **identically** in
CUDA batches w9 and w10 with
`setSegmentBackendOverride(0, "Triton GPU") failed: ... the segment is not
capturable` even after the previous update wired
`TritonGraphBackend::planningPolicy().supportsDataDependentExtents = true`
and the full grow/launch/shrink execute pipeline: that work was never wrong,
it was simply never reached, because segmentation itself still computed
`GraphSegmentDef::isCapturable = false` for every one of the six
data-dependent-extent forms (`where`, `where_np`, `unique`, `counts`,
`nanCounts`, `listdiff`) — and `setSegmentBackendOverride` /
`graphBackendAdmitsSegment` (`impl/NativeDynamicShapePlan.cpp`) reject on
`!def.isCapturable` *before* ever calling `GraphBackendResolver::resolveSegment`,
so the backend's own admission (`TritonIRBuilder::slotLoweringRejection` ->
`tritonCompactionAdmission`, which does correctly admit all six forms — single-
slot compaction admission was never the bug) was never even consulted.

### Root cause: a second, undocumented use of `NativeSlot::isCapturable()` inside `isSlotBackendEligible()`'s own final gate

`buildSegments()`'s `isSlotBackendEligible` lambda
(`impl/NativeDynamicShapePlan.cpp`, ~11834-11889 before this fix) already had
the ADR-0144 widening this ADR describes: for `GEM_AUTO` on CUDA (this test
sets no explicit `GraphExecutionMode`, so it runs under AUTO, not
`GEM_TRITON`), a dynamic-output-size slot's eligibility is decided by
`autoPlacementDataDependentExtents -> dataDependentExtentLaneAdmitsSlot(slotIndex)`,
which correctly calls `TritonGraphBackend::canResolveSlot` ->
`canResolveSegment(request, slots, i, i)` -> `segmentRejection` ->
`TritonIRBuilder::slotLoweringRejection` -> `tritonCompactionAdmission` for
each of the six forms, and that chain correctly returns admitted=true (same
exact predicate the real build/execute path uses later — see "admission ==
build" below). The widened `genericEligible` was then still being combined
with a second, independent gate the comment immediately above it never
mentioned:

```cpp
return genericEligible &&
       (!segmentBackendPolicy.requiresCaptureSafeNativeRanges || slot.isCapturable()) &&
       (!capabilityPartitioning || !candidates.empty());
```

`segmentBackendPolicy` is `getResolvedGraphBackendPlanningPolicy()` —
`GraphBackendResolver::aggregatePlanningPolicy`'s OR-combination of
`GraphBackendPlanningPolicy` across **every** resolved `GEM_AUTO` candidate,
not just Triton. `NvrtcGraphBackend::planningPolicy()`
(`gpu/NvrtcGraphBackend.h`) and `PtxGraphBackend::planningPolicy()`
(`gpu/PtxGraphBackend.h`) both set `requiresCaptureSafeNativeRanges = true`
unconditionally (documented purpose: protect a backend whose compiled
artifact is one monolithic captured/replayed unit with no internal
live-host-gap ordering — NVRTC/PTX — from a non-capturable slot inside its
own topology). Both backends are legitimate `GEM_AUTO` candidates
(`isResolvable` returns true for `GEM_NVRTC_JIT`/`GEM_PTX_JIT` **or**
`GEM_AUTO`), so the aggregated `segmentBackendPolicy.requiresCaptureSafeNativeRanges`
is `true` for this test's plan regardless of what Triton itself needs. Since
`slot.isCapturable()` is (correctly, permanently) `false` for every
data-dependent-extent slot, the second term
`(!requiresCaptureSafeNativeRanges || slot.isCapturable())` evaluated to
`false`, vetoing `isSlotBackendEligible`'s result back to `false` — overriding
the widening that had just run one line above, for a reason that has nothing
to do with Triton. This is exactly the "naming trap" this ADR and the
dispatch brief for this fix both call out: `isCapturable()`/the policies that
read it get reused for two different questions ("is this literally
CUDA-graph-capturable" vs. "is this backend-eligible at all"), and this
particular reuse was never visible from `GEM_TRITON` (where NVRTC/PTX are not
resolvable, so the aggregated flag is simply never set) — only from
`GEM_AUTO`, which is this test's actual mode and the mode the brief's "AUTO
path" requirement also covers.

### Fix

`impl/NativeDynamicShapePlan.cpp`, same `isSlotBackendEligible` lambda: a new
local `bool dataDependentExtentWidened`, set `true` only in the
`autoPlacementDataDependentExtents` branch when
`dataDependentExtentLaneAdmitsSlot(slotIndex)` itself returns `true` (i.e.
some concrete candidate already proved, through the backend's own
`canResolveSlot`, that it can build this exact slot and that its
`planningPolicy().supportsDataDependentExtents` is set). The final gate
becomes:

```cpp
return genericEligible &&
       (!segmentBackendPolicy.requiresCaptureSafeNativeRanges || slot.isCapturable() ||
        dataDependentExtentWidened) &&
       (!capabilityPartitioning || !candidates.empty());
```

The `useCompilerTopologyEligibility` branch (`GEM_TRITON`/other
`requiresCompilation` modes) is deliberately left setting `genericEligible =
true` unconditionally exactly as before — `dataDependentExtentWidened` stays
`false` there, so that branch's interaction with `requiresCaptureSafeNativeRanges`
is byte-for-byte unchanged (it was already a non-issue there since NVRTC/PTX
never resolve under `GEM_TRITON`).

**Why this cannot make any data-dependent range CUDA-graph capturable.**
`NativeSlot::isCapturable()` itself is not touched anywhere by this fix — it
is only read, never written, and stays `false` for every data-dependent-
extent slot exactly as before. `GraphSegmentDef::isCapturable` (the
segment-level field this fix changes the computed value of) is the
overloaded "graph-backend eligible" flag this ADR's 2026-10-24 and
2026-10-25 updates already identified and already separated from real
capture eligibility: `platformShouldUseGraph` (`impl/NativeDynamicShapePlan_cuda.cu`)
independently returns `false` whenever `segment.def.rangeHasDataDependentExtent`
is set (item 3 of the 2026-10-25 update above), and `executeSegmentWithGpuGraph`
(`impl/NativeDynamicShapePlan_gpubackend.cu`) independently throws if that
same flag is set before doing any capture work (item 5). Neither of those
two guards reads `isSlotBackendEligible`'s result or `dataDependentExtentWidened`
at all, so this fix cannot reach or weaken either one. The only thing this
fix changes is whether the slot is allowed to be a member of a
*compiler-lane-eligible, never-captured* segment in the first place — the
same distinction `isCompilerBackendEligible()` already draws for the
`useCompilerTopologyEligibility` branch, now drawn correctly for the
`GEM_AUTO` branch too.

**Why this cannot loosen eligibility for a backend that does not declare
`supportsDataDependentExtents`.** `dataDependentExtentWidened` is derived
*only* from `dataDependentExtentLaneAdmitsSlot`'s return value, which itself
requires, per candidate, `backend->planningPolicy(segmentBackendRequest)
.supportsDataDependentExtents == true` **and** `backend->canResolveSlot(...)`
to admit this exact slot (`impl/NativeDynamicShapePlan.cpp`'s existing
`dataDependentExtentLaneAdmitsSlot` closure, unmodified by this fix). NVRTC
and PTX declare no such capability and have no compaction lowering, so they
never contribute to this flag turning `true`; the fix is additive exactly on
top of the backend(s) that already opted in (today: Triton; OpenVINO already
has its own, separate, `useCompilerTopologyEligibility` path on CPU).

**Admission == build.** `dataDependentExtentLaneAdmitsSlot` calls
`TritonGraphBackend::canResolveSlot` -> (base-class default)
`canResolveSegment(request, slots, slotIndex, slotIndex)` ->
`TritonGraphBackend::segmentRejection` -> `TritonIRBuilder::slotLoweringRejection`
-> `isStandaloneSlotProgram`/`standaloneSlotProgramAdmission` ->
`tritonCompactionAdmission` -> `bindTritonCompaction` ->
`kernelspec::describeCompactionContract` — the exact same call chain
`buildStandaloneSlotModule`/`buildTritonCompactionModule` uses to actually
build the kernel, and the exact same per-slot admission
`setSegmentBackendOverride` (via `graphBackendAdmitsSegment` ->
`GraphBackendResolver::resolveSegment` -> `TritonGraphBackend::canResolveSegment`)
re-runs once `def.isCapturable` is no longer unconditionally `false`. One
decision procedure, asked twice, can never disagree with itself — admission
and the later build/execute path are the same predicate.

**`AUTO`-path confirmation (brief's second requirement).** With this fix,
`buildSegments()`'s unconditioned call site, `placeSegmentBackend(seg,
segmentBackendRequest, segmentBackendCandidates)` (`impl/NativeDynamicShapePlan.cpp`,
inside `buildSegments()`, no override involved), now also sees
`graphBackendAdmitsSegment` succeed for these segments (`def.isCapturable`
true, `GraphBackendResolver::resolveSegment(..., rangeHasDataDependentExtent=true)`
filters the full `{Triton, NVRTC, PTX}` candidate chain down to `{Triton}`,
since only Triton's `planningPolicy().supportsDataDependentExtents` is
`true`), so `seg.def.selectedBackend` resolves to `GRAPH_BACKEND` and the
later per-segment dispatch (same `rangeHasDataDependentExtent`-filtered
resolution, scoped through `segmentGraphBackendCandidates`) picks Triton
without any explicit `setBackendPriority`/`setSegmentBackendOverride` call —
i.e. plain `AUTO` placement, with no override at all, now also routes these
six compaction forms to Triton when Triton is available, exactly as the
dispatch brief for this fix required.

### Files changed

- `libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp`:
  `isSlotBackendEligible` lambda inside `buildSegments()` — added the local
  `dataDependentExtentWidened` bool and the one-line `||
  dataDependentExtentWidened` addition to the final `requiresCaptureSafeNativeRanges`
  gate, plus an explanatory comment block. No other file touched; no header
  touched (the comment above explicitly calls out that `NativeSlot::isCapturable()`,
  declared in `NativeDynamicShapePlan.h`, is read but not written by this
  change).

### Tests (coordinator build/test loop — not run by this worker)

```bash
cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
  /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-cuda-12.9 \
  -Dtest=CompactionKernelStagesParityTest#centralPrograms*,NativeCompactionViewSemanticsTest \
  -Dnd4j.dsp.diagnostics=ALL -Dnd4j.dsp.diagnostics.level=full \
  -Dnd4j.dsp.diagnostics.file=/tmp/dsp-compaction-eligibility.json \
  2>&1 | tee /tmp/dsp-compaction-eligibility.log
```

Followed by the mandatory DSP core batch from AGENTS.md's Regression Gate
section (`DspHandleDataModelTest,DspBufferAliasAccuracyTest,DspHandleTest,
DspLifecycleExhaustiveTest,DspLifecycleValidationTest,DspFrozenConstantInvariantTest,
DspExtInputStalenessTest,DspSlotLifecycleAuditTest,DspConcurrentPlanSharingTest,
DspCompositeReplayTest,TestDspShapePrePass`) to confirm this segmentation-level
eligibility change does not regress ordinary (non-data-dependent-extent)
segment admission anywhere else `requiresCaptureSafeNativeRanges` is relied
on — it is OR-aggregated plan-wide, so any `GEM_AUTO` plan mixing NVRTC/PTX-
only ranges with Triton-only compaction ranges exercises the untouched branch
of the same gate.

Syntax-checked only (no build/test run — a CUDA `platform-tests` batch was
running concurrently and this worker was not permitted to build or test):
`python3 tools/agent-workflow/check_syntax.py --timeout 900
libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp` ->
`VERDICT backend=cpu ... status=PASS`, `VERDICT backend=cuda ... status=PASS`,
`VERDICT backend=tpu ... status=PASS`, `VERDICT backend=vulkan ...
status=PASS` (all `translationUnits=1 provisional=False`).

## 2026-10-30/31 update (g1-dynout): shared DynamicOutputExtents module; two output models; read-back exception extended to NVRTC/PTX/Vulkan

### The shared module

`libnd4j/include/graph/kernelspec/DynamicOutputExtents.{h,cpp}` promotes the
lane-neutral GROW/SHRINK orchestration this ADR originally wrote once inline
inside `TritonGraphBackend_execute.cu`'s `executeSegment(..., DynamicOutputResizer*)`
overload, and separately inside `OpenVinoGraphBackend.cpp`'s `runIsland`
pre/post-infer steps, into one place:

- `resolveCompactionContractForSlot` / `buildCompactionOutputShapeInfo`: pure
  shape/contract logic, no device API.
- `growDataDependentOutputs`: for every `hasDynamicOutputSize()` slot in a
  range, widen each data-dependent output to its upper bound.
- `shrinkDataDependentOutputs`: read back the true count through a lane's own
  `DynamicExtentCountReader` and resize down to the true shape. Fails closed
  before ever calling the reader when `provenNonCaptured` is false or
  `reader.available()` is false.

### Two output models, one shared shape step

The grow/launch/shrink orchestration above serves one model —
**compiler-owned outputs**: a compiled lane (Triton, NVRTC, PTX, Vulkan)
reserves the upper bound, runs the kernel, reads back the true count itself,
then shrinks. OpenVINO is architecturally different —
**vendor-allocated outputs**: the backend never pre-binds a host buffer for a
data-dependent output (`OpenVinoGraphBackend.cpp`'s `runIsland`, the
`isDynamicExtentOutput[i]` `continue` before `set_output_tensor`); OpenVINO's
own inference call allocates and sizes the tensor, and the backend only reads
the already-produced `ov::Tensor::get_shape()` back after `infer()` returns.
There is no grow phase and no upper-bound reservation on this path at all.

Only the shape-construction step is shared between the two models:
`runIsland`'s post-infer loop now calls `kernelspec::resolveCompactionContractForSlot`
(to recover the dispatcher's own compaction `kind`/`rank` for the slot that
produced this output) and `kernelspec::buildCompactionOutputShapeInfo` (keyed
by that `kind`, with `length` = OpenVINO's own `actualElements`) instead of a
parallel, OpenVINO-only reimplementation of `where_np`'s `DECLARE_SHAPE_FN`
convention. OpenVINO keeps everything else about its model: no
`DynamicOutputResizer`-driven grow, no upper-bound sizing, no lane-supplied
`DynamicExtentCountReader`.

### Latent bug fixed: `buildCompactionOutputShapeInfo` dropped the requested dtype for `WHERE_NP`

Before this update, the `WHERE_NP` branch of `buildCompactionOutputShapeInfo`
ignored its `dtype` parameter entirely and always built an `INT64` shape,
regardless of what the caller asked for. In practice this never produced a
wrong answer, because the upstream contract validation
(`CoordinateCompactionContract.cpp`'s coordinate-form check) already rejects
any `WHERE_NP` contract whose `outputTypes[o]` is not `INT64` before this
function is ever reached — but the function itself asserted nothing and
would have silently mis-labeled a different dtype as `INT64` had that
upstream invariant ever been loosened. Fixed: the function now takes a
`std::string& reason` out-parameter, honours the caller's `dtype`, and fails
closed (`nullptr` + `reason` set) when `dtype != INT64` for `WHERE_NP` —
derived from `where_np`'s own native `DECLARE_SHAPE_FN`
(`generic/boolean/where_np.cpp`: `vectorShapeInfo(numOfTrue, INT64)` /
`emptyShapeInfo(INT64)`, unconditional), not a guess. Both callers
(`growDataDependentOutputs`, `shrinkDataDependentOutputs`) now check the
`nullptr` return and propagate the reason as `failReason`.

### The read-back exception's exact scope, and who it now covers

The ONE approved exception to "no synchronous device-wait APIs" (user
decision, 2026-10-30, recorded in the common worker brief and AGENTS.md's
SYNC RULE — not a looser reading of this ADR's or AGENTS.md's general ban):

> For ops whose output size depends on the data, a compiled lane (Triton,
> NVRTC, PTX, Vulkan) may do ONE blocking wait + read-back of the result
> count, only for segments never graph-captured or replayed, checked before
> waiting, through the shared `DynamicOutputExtents` path.

Originally this exception was wired for Triton only (`TritonGraphBackend_execute.cu`'s
`cudaEventRecord`/`cudaEventSynchronize` on a pinned host word, confined to a
region `DebugHelper::streamIsBeingCaptured` has already proven is not a capture).
NVRTC, PTX and Vulkan each had the grow/launch/shrink scaffolding already
written against the shared module, but their own `DynamicExtentCountReader`
subclasses declined (`available() == false`) and their lane tables kept
`dataDependentExtents` false, so `admitDispatch` (`RowDispatchTemplates.h`)
and each backend's own `planningPolicy().supportsDataDependentExtents`
declined these ops **at admission**, never at run time. This update extends
the exception and makes those readers real:

- **NVRTC/PTX** (`JitGraphBackendCommon.h/.cu`, shared by both since they are
  one CRTP lane family, `JitSimtLane<Text>`): `jitRecordCompactionTotalScratch`
  records, at compile time, the `scratch[]` index and byte offset of a
  single-member compaction dispatch's true-count element
  (`kernelspec::compactionTotalScratch`) onto the new
  `JitCompiledKernel::compactionTotalScratch`/`compactionTotalByteOffset`
  fields (mirroring `TritonGraphBackend.h`'s identically-named fields, kept
  as a separate copy because the two cache structures are separate, not
  merged). `jitLookupCompactionTotalScratch` resolves that recorded index
  back to a live device pointer at execute time. `jitReadBackCompactionCount`
  is the shared CUDA primitive — one `cudaMemcpyAsync` of the count to a
  thread-local pinned host word, one `cudaEventRecord`, one
  `cudaEventSynchronize`, never `cudaDeviceSynchronize` — used identically by
  `NvrtcCompactionCountReader` and `PtxCompactionCountReader`; neither lane
  carries its own copy of this primitive. `JitSimtLane.h`'s one shared
  `tables()` now calls `.sizingDataDependentExtents()`, admitting both lanes
  at once. Each backend's `planningPolicy().supportsDataDependentExtents` is
  now `true`.
- **Vulkan** (`graph/vulkan/VulkanSegmentRecorder.{h,cpp}`,
  `graph/vulkan/NativeDynamicShapePlan.cpp`, `VulkanLaneMetadata.h`):
  `recordOp` records a compaction dispatch's true-count scratch binding
  (`compactionTotalScratchBySlot_`, keyed by plan slot index) the same way
  it already allocates every other stage's scratch
  (`allocateScratchBuffer`/`scratchIndices[]`) — no new allocation path.
  `VulkanCompactionCountReader` performs the lane's own primitive: ONE new
  call to the existing `VulkanReplayHandle::waitForReplayIdle()` (previously
  only called from teardown/workspace-reuse paths, never from segment
  execution — this is the first call site on the execute path, not a new
  wait mechanism), then one `VulkanMemoryPool::copyDeviceToHost` — the same
  checked synchronous transfer primitive `NativeOps`/`DataBuffer` already use
  for any other device-to-host copy, not a new Vulkan transfer mechanism.
  `vulkanLaneTableTraits()` now passes `dataDependentExtents=true` to
  `kernelspec::spirvLaneTableTraits`.

Result: the same set of data-dependent ops (`where_np`, `unique`,
`unique_with_counts`, `listdiff`, `where`'s coordinate form) is now admitted
identically on Triton, NVRTC, PTX and Vulkan — no backend-only ops in this
family.

### Capture/replay exclusion: unchanged, re-stated

Nothing above touches `NativeSlot::isCapturable()`. A data-dependent-extent
slot (`hasOpTrait(OP_TRAIT_DYNAMIC_OUTPUT_SIZE)`) was excluded from capture
candidacy before this update and still is: `isCapturable()` rejects it
structurally, so such a segment is never a CUDA-graph-capture or
Vulkan-command-buffer-replay candidate — compiled-lane-eligible only. Every
`DynamicExtentCountReader::readBackCount` implementation added by this update
is reached only from a fresh-record, just-launched-once segment:

- Triton/NVRTC/PTX: `executeSegment(..., DynamicOutputResizer*)` independently
  re-checks `DebugHelper::streamIsBeingCaptured` before ever constructing its
  reader or calling `shrinkDataDependentOutputs`, and passes
  `provenNonCaptured=true` unconditionally — reaching that call during an
  actual capture would be a dispatch-admission bug, not a recoverable
  runtime state, since admission (not this function) is the only gate.
- Vulkan: passes `provenNonCaptured=!segment.def.isCapturable` — this
  segment's own `isCapturable` flag, read directly rather than asserted,
  since Vulkan's capture-vs-fresh-record branch is decided earlier in the
  same function (`platformExecuteSegmentWithBackends`'s cached-replay check
  above the GROW/SHRINK blocks).

`shrinkDataDependentOutputs` itself still fails closed (without calling
`reader.available()` or `reader.readBackCount()`) whenever
`provenNonCaptured` is false — admission == build (ADR-0141): a lane declines
a data-dependent-extent range it cannot admit at `admitDispatch` time; it
never falls back to native/slot-by-slot mid-replay, and it never reaches a
host-blocking wait from inside a captured or replayed region.

### Files changed

- `libnd4j/include/graph/kernelspec/DynamicOutputExtents.h/.cpp`:
  `buildCompactionOutputShapeInfo`'s dtype fix (new `reason` out-param);
  no other orchestration change.
- `libnd4j/include/graph/cpu/OpenVinoGraphBackend.cpp`: post-infer
  data-dependent-output shape construction now goes through
  `kernelspec::resolveCompactionContractForSlot` +
  `kernelspec::buildCompactionOutputShapeInfo`; tracks each island output's
  producer slot and within-producer output index.
- `libnd4j/include/graph/gpu/JitGraphBackendCommon.h/.cu`: new
  `JitCompiledKernel::compactionTotalScratch`/`compactionTotalByteOffset`
  fields; new `jitRecordCompactionTotalScratch`,
  `jitLookupCompactionTotalScratch`, `jitReadBackCompactionCount`.
- `libnd4j/include/graph/gpu/NvrtcGraphBackend.h/.cu`,
  `libnd4j/include/graph/gpu/PtxGraphBackend.h/.cu`: real
  `NvrtcCompactionCountReader`/`PtxCompactionCountReader`;
  `planningPolicy().supportsDataDependentExtents = true`; compile path calls
  `jitRecordCompactionTotalScratch`.
- `libnd4j/include/graph/gpu/JitSimtLane.h`: shared `tables()` now sets
  `.sizingDataDependentExtents()`.
- `libnd4j/include/graph/vulkan/VulkanSegmentRecorder.h/.cpp`: new
  `compactionTotalScratchBySlot_` map, `compactionTotalScratchForSlot`,
  `scratchBindingAt` accessors; `recordOp` records the compaction-total
  scratch binding.
- `libnd4j/include/graph/vulkan/NativeDynamicShapePlan.cpp`: real
  `VulkanCompactionCountReader` (`waitForReplayIdle` +
  `VulkanMemoryPool::copyDeviceToHost`).
- `libnd4j/include/graph/vulkan/VulkanLaneMetadata.h`:
  `vulkanLaneTableTraits()` now passes `dataDependentExtents=true`.

### Tests (coordinator build/test loop — not run by this worker)

`CompactionKernelStagesParityTest` now also parameterizes every form (`where`,
`where_np`, `where_np_empty`, `where_np_full`, `unique`, `unique_with_counts`,
`listdiff`) across lane (Triton, NVRTC, PTX, Vulkan, OpenVINO) x dtype, with
`laneApplicable()` skipping combinations the artifact/backend can't reach and
an explicit INT64-dtype assertion on every `where_np*` output. A new method,
`dataDependentExtentSegmentDeclinesCaptureAtAdmission()`, builds a graph with
an independent (capturable) matmul/tanh chain alongside a `where_np` segment
under `GraphExecutionMode.CUDA_GRAPHS` and asserts via
`DspDebugger.attach(sd).analyzePlan()` that the `where_np` segment reports
`capturable == false` while the independent chain still reports
`capturable == true` — proving the admission-time decline (ADR-0141) is
scoped to the data-dependent-extent segment, not a blanket fallback.

```bash
cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
  /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-cuda-12.9 \
  -Dtest=CompactionKernelStagesParityTest,DspConcurrentPlanSharingTest \
  -Dnd4j.dsp.diagnostics=ALL -Dnd4j.dsp.diagnostics.level=full \
  -Dnd4j.dsp.diagnostics.file=/tmp/dsp-dynamic-output-extents.json \
  2>&1 | tee /tmp/dsp-dynamic-output-extents.log
```

Followed by the mandatory DSP core batch from AGENTS.md's Regression Gate
section, since this touches admission for every compiled lane simultaneously.

## 2026-11-07 update: CPU-MLIR admits the same family

CPU-MLIR (`MlirCpuGraphBackend`, `kernelspec::kEngineCpuMlir`) now admits the
same data-dependent ops as Triton, NVRTC, PTX and Vulkan (`where_np`, `unique`,
`unique_with_counts`, `listdiff`, `where`'s coordinate form), through the same
shared `DynamicOutputExtents` grow/launch/shrink path. The compaction program,
its stages, the scratch layout and the true-count location all come from the
central `kernelspec::dispatchCompactionProgram` / `compactionStagesOf` /
`compactionTotalScratch` -- CPU-MLIR adds no compaction logic of its own. The
only lane-local parts are the backend primitives every lane supplies:

- **Scratch binding.** `CpuIRBuilder::buildModule` adds one `memref<?xT>`
  argument per compaction scratch buffer (after the outputs, before
  `n_elements`) for a single-member compaction dispatch, and
  `CpuKernelExprLane`'s `beginKernel` binds those host pointers
  (`CpuDispatchEmission::hostScratchPointers`) instead of a per-kernel
  `memref.alloc`. `FusedKernelAbi::pack` and `CompiledKernel::execute` take the
  scratch arrays as a third argument group.
- **Count read-back.** `executeCompiledSegment` allocates the scratch per
  invocation from the recorded `scratchDescriptors`, runs the kernel, then
  reads the INT64 count at `compactionTotalScratchBuffer` /
  `compactionTotalScratchElement` straight out of those host bytes. The kernel
  runs synchronously on the calling thread, so this is a plain copy: no wait,
  no event, and the read-back exception above is not needed.
  `CpuMlirCompactionCountReader` only carries that already-read value into
  `shrinkDataDependentOutputs`.
- **Capture.** CPU-MLIR has no capture or replay, so the resizer overload of
  `executeSegment` passes `provenNonCaptured=true`. The plain 7-argument
  overload fails closed on `rangeHasDataDependentExtent`, so an admitted range
  can never run without the resizer.
- **Admission.** `CpuKernelExprMetadata.h`'s `traits()` sets
  `sizingDataDependentExtents()` and `planningPolicy().supportsDataDependentExtents`
  is `true`.

Hexagon re-registers CPU-MLIR's lane tables (`reRegisterLaneTablesAs`) but
has no vendor-runtime caller that supplies the scratch arguments, so
`HexagonLaneTables.cpp` overrides just `dataDependentExtents = false` and keeps
every other CPU-MLIR trait. Hexagon declines this family at admission.

### Tests

`CompactionKernelStagesParityTest`'s lane list now includes `"MLIR CPU JIT"`,
which applies on the CPU artifact:

```bash
cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
  /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-native \
  -Dtest=CompactionKernelStagesParityTest \
  2>&1 | tee /tmp/dsp-dynamic-output-extents-cpu.log
```

## 2026-11-12 update: Triton CPU admits the same family

Triton CPU (`TritonCpuGraphBackend`, `kernelspec::kEngineTriton` on a CPU
artifact: the CPU analog of `TritonGraphBackend`, compiled through
`TritonCpuTarget` and launched by `CpuKernelLauncher`) admits the same
data-dependent ops as the other lanes (`where_np`, `unique`,
`unique_with_counts`, `listdiff`, `where`'s coordinate form) through the shared
`DynamicOutputExtents` grow/launch/shrink path. The Triton lane tables already
declared data-dependent output sizing (`sizingDataDependentExtents()` in
`TritonKernelExprLane.cpp`), so central admission took a compaction dispatch
onto the engine; the backend now declares the capability and carries the
resizer overload, so the two agree. Without them the resolver dropped the
backend for every `rangeHasDataDependentExtent` range and the plan stopped with
status 50 ("graph backend cascade: no backend admitted segment ... does not
support data-dependent output extents"). The compaction program, its stages,
the scratch layout and the true-count location come from the central
`kernelspec::dispatchCompactionProgram` / `compactionStagesOf` /
`compactionTotalScratch`; Triton CPU adds no compaction logic of its own. The
lane-local parts:

- **Admission.** `TritonCpuGraphBackend::planningPolicy()` sets
  `supportsDataDependentExtents = true` (artifact kind `DIRECT_COMPILED`,
  `requiresCapabilityPartitioning` as before). `GraphBackendResolver` keeps the
  backend for a `rangeHasDataDependentExtent` range, and the plan copies the
  policy into the segment (`seg.resolvedGraphBackendPolicy`), so every segment
  of this backend runs through the resizer overload of `executeSegment`.
  Resolution priority is 1000 under `GEM_TRITON` and 650 under `GEM_AUTO`,
  above OpenVINO (600) and CPU-MLIR (100) in AUTO.
- **Grow.** The resizer overload
  `executeSegment(request, seg, slots, externalInputs, numExternalInputs,
  outputSlots, totalOutputSlots, stream, resizer)` forwards to the plain
  overload for a segment without a data-dependent range and fails closed on a
  null resizer. Otherwise it first grows every data-dependent output of the
  segment to the upper bound the compiled kernel addresses
  (`growDataDependentOutputs`), before the program lookup: the compaction
  program is emitted only for outputs described at their upper bound, so the
  emission identity the segment hashes must be the grown one. It then runs the
  compiled steps in schedule order through `executeCompiledSegment`.
- **Count read-back.** `obtainProgram` records, for each single-member
  compaction step, the segment-wide scratch buffer index and the byte offset of
  the INT64 kept count (`kernelspec::compactionTotalScratch`). After the step's
  last stage, `executeCompiledSegment` reads that INT64 out of the
  per-invocation host scratch, in the same synchronous invocation that wrote
  it: `CpuKernelLauncher::launch` returns only after every program id has
  finished and the scratch lives until the invocation returns, so the read is a
  plain copy with no wait, event or device query. The scratch is allocated per
  invocation, so plans that share the singleton backend never share a count.
  `TritonCpuCompactionCountReader` only carries the already-read value to the
  shrink protocol; a data-dependent slot with no recorded count fails the
  readback and the shrink fails closed.
- **Shrink, never captured.** Each compiled step narrows its own data-dependent
  outputs through `shrinkDataDependentOutputs(kEngineTriton, ...,
  /*provenNonCaptured=*/true, ...)` before the next step runs, so a later native
  or compiled step observes the true shape; a compiled consumer emitted for the
  upper bound fails closed with the extents named instead of reading unwritten
  elements. `provenNonCaptured` is true because the artifact kind is
  `DIRECT_COMPILED`: there is no replay handle, `executionPolicy()` leaves
  `allowPlatformGraphReplay` false, and every stage is invoked directly and
  synchronously, so no step of this backend runs in a captured or replayed
  region and the read-back exception of the GPU lanes is not needed.
- **Plain overload.** The `executeSegment` overload without a resizer fails
  closed on a `rangeHasDataDependentExtent` segment (status `KERNEL_FAILURE`;
  the message names the backend and the segment range), so an admitted range
  can never launch at a stale extent or stay at its upper bound.
- **Plan dispatch.** `dispatchSegment`'s data-dependent GRAPH_BACKEND branch
  (`graph/impl/NativeDynamicShapePlan.cpp`, the comment block beginning
  "ADR-0144: a GRAPH_BACKEND segment carrying a data-dependent output") applies
  only to a segment a backend admitted:
  `selectedBackend == GRAPH_BACKEND && seg.def.isCapturable &&
  seg.def.rangeHasDataDependentExtent`. `buildSegments` sets `isCapturable`
  from `isSlotBackendEligible`, which makes a data-dependent slot capturable
  only when some candidate backend admits it. A live gap that no candidate
  admits, such as `non_max_suppression` (no KernelSpec row on any lane), is
  uncapturable by construction and runs as native like every other
  uncapturable segment, instead of being sent to a resolver that can only
  decline it. The compaction segments of Triton CPU and OpenVINO are admitted
  slots and still take the branch.
- **Segmentation.** A compaction dispatch is a single-member range
  (`planDispatchRange` chains only a MAP, REDUCE or MATMUL producer with MAP
  members), and Triton CPU declares `requiresCapabilityPartitioning`, so the
  plan closes a segment before and after the compaction slot. The per-step
  narrowing stays as the second line of defence for a schedule that holds later
  steps.

### Tests

The Triton lane is forced with `GraphExecutionMode.TRITON`; on a CPU artifact
its backend is `"Triton CPU"` (`LaneUnderTest.TRITON`):

- `KernelSpecLaneRowParityTest` sweeps every (row, dtype) cell the coverage
  census reports for the TRITON lane, which includes the compaction rows
  `where_np`, `unique`, `unique_with_counts` and `listdiff`. Each cell compares
  with native and checks that the lane compiled and executed the segment.
- `MiscRowsStrictLaneParityTest` runs `listdiff` on the TRITON lane with strict
  admission.
- `DspDynamicOutputSizeTest` runs the `non_max_suppression` family under
  `GraphExecutionMode.TRITON`; its segment is a live gap and executes as
  native (Plan dispatch above).

```bash
cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
  /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-native \
  -Dtest=KernelSpecLaneRowParityTest#laneRowParity* \
  "-Dtest.cases.match=^TRITON/(where_np|unique|unique_with_counts|listdiff)/" \
  2>&1 | tee /tmp/dsp-dynamic-output-extents-triton-cpu.log

cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
  /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-native \
  -Dtest=MiscRowsStrictLaneParityTest,DspDynamicOutputSizeTest \
  2>&1 | tee /tmp/dsp-dynamic-output-extents-triton-cpu-rows.log
```

## 2026-11-12 update: oneDNN Graph admits the same family; the required pre-pass accounts for launch-resolved extents

oneDNN Graph (`OneDnnGraphBackend`, forced with `GraphExecutionMode.ONEDNN`, the
`ONEDNN_GRAPH` lane of `KernelSpecLaneRowParityTest`) admits the same
data-dependent ops as the other lanes (`where_np`, `unique`,
`unique_with_counts`, `listdiff`). Before this update every such cell
(`where_np` for 13 dtypes, `listdiff`, `unique` and `unique_with_counts` for 7
dtypes each) stopped with status 50, "required shape prepass did not resolve
every live slot output at slot 0 (<op>): dynamic output size requires
functional execution": `GEM_ONEDNN` requires a successful shape pre-pass, and a
data-dependent slot cannot be shaped by one.

**Why `GEM_ONEDNN` requires a successful pre-pass.** `ModeContract::forMode`
(case 20) sets `requiresSuccessfulShapePrePass`, and
`OneDnnGraphBackend::planningPolicy()` sets it, together with
`requiresCompleteLowering`, when the request mode is `GEM_ONEDNN`. The artifact
kind is `DIRECT_COMPILED`: a oneDNN graph binds logical tensors with concrete
extents when its partitions are built, so the strict mode wants every extent
resolved before compilation. That requirement is satisfiable for a
data-dependent slot: the extent is resolved when its segment launches, by a
backend that sizes it. It does not need an exemption for any backend; it needs
the pre-pass to know which slots a launch resolves.

- **Pre-pass accounting.** When the pre-pass is required (mode contract or the
  plan's resolved backend policy) and the plan's resolved
  `GraphBackendPlanningPolicy::supportsDataDependentExtents` is set,
  `phaseShapeInferenceOnly` accounts a slot with `hasDynamicOutputSize()`, and
  each slot whose unresolved internal inputs are all outputs of such slots, as
  resolved at launch; they no longer leave the pass incomplete. Any other slot
  the pass cannot shape still leaves it incomplete with its own reason, and
  `execute()`, `phaseWarmup()` and `precompilePlan()` fail as before. The rule
  reads the policy only: it names no backend and no op.
- **Admission.** `OneDnnGraphBackend::planningPolicy()` sets
  `supportsDataDependentExtents = true` and `oneDnnKernelLane()` declares
  `sizingDataDependentExtents()`; the two agree. Both are independent of the
  execution mode. The backend carries the resizer overload of `executeSegment`;
  the plain overload fails closed (`KERNEL_FAILURE`, naming the segment) on a
  `rangeHasDataDependentExtent` segment, so an admitted range can never run
  against an extent sized for stale inputs.
- **Execution: exact extents, then the native op.** A oneDNN partition binds
  fixed extents, so `buildGraph` runs every data-dependent slot, and every slot
  of the range computed from one of their outputs, as a `NativeSlotRegion`
  (`NativeRange::sizesOutputsFromValues`). Before such a region launches,
  `executeCompiledSegment` asks it for the extents the native op's own shape
  function reports over the live inputs (`NativeSlotRegion::computeOutputShapeInfos`,
  the extents slot-by-slot execution gives the same op) and fits each output to
  them: an output already holding that dtype and extent stays; any other goes
  through `DynamicOutputResizer::resizeDynamicOutputSlot`, and its `outputSlots`
  entry is rebound to the array the resizer returns. There is no
  grow-to-upper-bound / launch / shrink step here: the native op needs outputs of
  exactly the final extent and writes them in place. An empty extent (an
  all-false `where_np` mask) is an ARRAY_EMPTY output, which the region stages as
  a null-data operand.
- **Admission order.** Central admission describes a range from recorded output
  extents, and a data-dependent output has none until an execution has produced
  it. For a never-executed range whose only gap is a missing output array, when
  some backend of the chain sizes data-dependent extents,
  `executeSegmentWithGraphBackend` decides admission again after the first-call
  warmup has recorded the extents. A range no candidate could take either way is
  still declined before any warmup runs.

### Files changed

All under `libnd4j/include/graph`:

- `cpu/OneDnnGraphBackend.h`, `cpu/OneDnnGraphBackend.cpp` -- the policy, the
  resizer overload, the fail-closed plain overload, `sizesOutputsFromValues`
  and the per-region output fitting.
- `cpu/OneDnnGraphKernelExprLane.cpp` -- `sizingDataDependentExtents()`.
- `NativeSlotRegion.h`, `impl/NativeSlotRegion.cpp` --
  `NativeSlotRegion::computeOutputShapeInfos`.
- `impl/NativeDynamicShapePlan.cpp` -- the pre-pass accounting.
- `impl/NativeDynamicShapePlan_segments.cpp` -- admission after the first-call
  warmup.

### Tests

The oneDNN lane is forced with `GraphExecutionMode.ONEDNN`. Run after a
canonical CPU build (coordinator build/test loop):

```bash
cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
  /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-native \
  -Dtest=KernelSpecLaneRowParityTest \
  "-Dtest.cases.match=^ONEDNN_GRAPH/(where_np|listdiff|unique|unique_with_counts)/" \
  2>&1 | tee /tmp/dsp-dynamic-output-extents-onednn.log

cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
  /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-native \
  -Dtest=DspDynamicOutputSizeTest \
  2>&1 | tee /tmp/dsp-dynamic-output-extents-onednn-size.log
```

## 2026-11-14 update: Vulkan is a catalog GraphBackend; the VULKAN_REPLAY migration is done

The "legacy Vulkan replay path pending GraphBackend migration" this ADR named as
Vulkan's blocker (2026-10-24 and 2026-10-25 updates) is retired.
`graph/vulkan/VulkanGraphBackend.{h,cpp}` registers the `kEngineVulkan`
lowering lane in `graphBackendCatalogEntries()` under the name `"Vulkan"`.

- **Artifact.** The backend records into the existing
  `VulkanSegmentRecorder`/`VulkanReplayHandle`. Its artifact kind is
  `BACKEND_REPLAY_HANDLE`, the TPU/Hexagon contract: `compileSegment`
  records and `executeSegment` replays with the call's live arrays.
- **Shared lifecycle.** Warmup, shape-drift recompile, audit validation,
  ADR-0145 guards and sealing all run through the generic
  `executeSegmentWithSpecificBackend`.
- **Plan dispatch.** A capturable Vulkan segment now resolves to
  `GRAPH_BACKEND` in `GEM_VULKAN`, `GEM_AUTO`, `GEM_TRITON` and
  `GEM_PORTABLE_REPLAY`. Before this, an AUTO plan on Vulkan never ran the
  lane: with an empty catalog every segment was placed on
  `EMULATED_REPLAY`.
- **Data-dependent extents.** The backend sets
  `supportsDataDependentExtents`. Its `executeSegment` grows each extent,
  records, replays and shrinks through the shared `DynamicOutputExtents`
  module on every call. Compilation of such a range is admission only.
  `markBackendReplayHandleSealed` now also accepts a segment that a
  warmup-deferred compile has already moved to `CAPTURE_PENDING`.
- **Topology.** The plan used to test `resolveBackendForSegment(true) ==
  VULKAN_REPLAY` to give Vulkan compiler topology. It now reads a new
  backend property, `GraphBackendPlanningPolicy::lowersEverySlotOnDevice`.
- **Segment naming.** Segments report `compiledBy = "Vulkan"` instead of
  `"vulkan-native"`.
- **Retirement.** `SelectedBackend::VULKAN_REPLAY` (value 5) is deleted
  together with its switch cases. The pointer-stability verdict now reaches
  Vulkan through the `GRAPH_BACKEND` case. The backend re-resolves every
  binding on each replay and then calls `seg.exec.markArgsCurrent()`, as
  `TritonGraphBackend` does after binding its live arrays.

Verified with syntax-only replays (Vulkan, CPU and CUDA compile databases).
No Vulkan build or platform-tests have run yet.

## 2026-11-16 update: the compiled-but-not-replayed lane publishes its lifecycle

NVRTC, PTX and Triton declare `PLATFORM_REPLAY_REQUIRED`. A data-dependent range
is never platform-captured, so `dispatchSegment` routes it to
`executeSegmentWithGraphBackend` on every call. These ranges ran on the lane
every call, yet their audit could not attest it:

- **Root.** After `AUTO_SEAL` resegments, every segment returns to
  `BUILDING:WARMUP`. The outer precompile (`platformPrecompileSegments`) lowers
  the segment and records the resolved backend, but it never advances the
  lifecycle. `executeSegmentWithSpecificBackend` then executed the artifact
  with `needsCompile` false. Its success branch publishes a lifecycle only for
  `DIRECT_COMPILED` and `BACKEND_REPLAY_HANDLE`. The segment therefore stayed
  in WARMUP with an empty `compiledByBackend`. The audit's
  `backendExecutedThisInvocation` (`executedByBackend == compiledByBackend`)
  was false on every call. Row parity proved 0/4 receipts, and
  `assertAllSegmentsCompiledWith` saw `seg[0]=""`.
- **Fix.** On a successful execution of a `PLATFORM_REPLAY_REQUIRED` or
  `UNSPECIFIED` artifact whose phase is still WARMUP/COMPILING, the success
  branch applies `markWarmupDone` + `markCompiled`. This is the transition the
  warmup-committed branch already publishes. CAPTURING is the compiled steady
  state of an artifact that never seals (`segmentIsCompiledSteadyState`).
- **Replay mode.** `getSegmentReplayMode` claims dispatchSegment's precedence
  but lacked this ADR's branch. It reported `REPLAY_MODE_NONE` for such a
  range, which `assertNoSlotBySlotFallback` counts as a fallback. It now reports
  `REPLAY_MODE_DIRECT_COMPILED` for a `GRAPH_BACKEND`, capturable,
  data-dependent range that its lane has compiled (identity published, phase
  CAPTURING or SEALED).

## 2026-11-17 update: host-shaped extents are part of the segment key; the shape pre-pass records them

Incidents INC-fde93c20ec7b (key) and INC-6ca1b5cf4e0e (pre-pass). Status: the source changes below are in the
tree and have been syntax-checked only. Nothing has been built or executed yet. `DspHostShapedExtentKeyTest` is the
proof, and it lands possibly red: a remaining red on the OpenVINO/NVRTC/PTX K-growth cases is the open INC-fde93, not a
regression.

### The defect: the key omitted a host-shaped extent that the program bakes

The "Shape-key behavior: unaffected, pre-existing" section holds only for a **device-counted** extent (`where_np`,
`unique`, `listdiff`). That program is built at the upper bound and the count is read back, so one program serves every
count. It does not hold for a **host-shaped** extent. That is `hostShapesDataDependentExtent`, a sorted segment op whose
ids are a frozen constant or an external input (`kernelspec/impl/DynamicOutputExtents.cpp`). Its extent is one past the
last id, and the central SCATTER_INDEX template bakes it: `p.shape = o.outputShape`, `segments = outputShape[0]`,
`sliceLen = outputs / segments` (`kernelspec/ScatterIndexTemplates.h:438-457`). The grow step sizes the live output to
the current extent before launch. The program does not follow.

`computeSegmentShapeKey` mixed input array signatures and the values of declared shape controls only. External values
enter the key only when the op declares shape-value inputs (`DspAnalysisUtils.h` `isExternalShapeControlInput`), and
`segment_sum` declares none. So two calls with the same ids length and a different last id had one key, and the backend
ran the program built for the other extent.

What each lane did with that (code-read, not executed):
- **OpenVINO:** silently wrong values when the extent grows. A baked-shape tensor is bound over the larger buffer, so
  rows past the old extent are never computed. A shrink fails loudly at `set_output_tensor`.
- **NVRTC / PTX:** loud. The binding fingerprint recomputed after the grow differs, and the call fails before launch.
- **Triton CPU, CPU-MLIR, Triton CUDA:** re-key on the live output extent after the grow (`segmentEmissionIdentity`,
  `matchesLiveBinding`).
- **Vulkan:** not affected. It grows, records against the grown arrays, replays and shrinks on every execution.
- **oneDNN Graph:** not affected. The slot runs as a `NativeSlotRegion` sized by the native shape function.

### Decision 1: the key folds the host-shaped extent (implemented)

`computeSegmentShapeKey` (`graph/impl/NativeDynamicShapePlan_segments.cpp`, the `mixHostShapedExtents` lambda) folds
every slot that `hostShapesDataDependentExtent` covers:
- **What is mixed.** The shape that `kernelspec::hostShapedOutputShapeInfo` reports for each output over this call's
  live inputs. This is the one routine the grow step uses.
- **Where.** Both key schemes: the symbolic range key, before `mixRequestedOutputSet`, and the standard key, after the
  declared controls. A segment without such a slot keeps its previous key exactly.
- **Which segments.** Only a capturable segment, as with the declared controls.
- **Fail closed.** The fold throws with a typed SHAPE diagnostic in two cases: the index or count operand's host copy is
  not current (`hostCurrentValues`), or the routine returns no shape. It never syncs and never keys on a partial fold.
  These segments are never graph-captured (`platformShouldUseGraph` rejects data-dependent ranges), so the host read adds
  no capture-time work.

Cost: the fold is plan-wide. An extent change also recompiles extent-agnostic partitions, such as the other partitions of
a oneDNN segment, and forces a Vulkan key change that Vulkan does not need.

**Next save (design (b), user decision 2026-11-17):** the fold moves onto the existing declared-shape-control keying.
- An op declares that an input's key contribution is the **derived extent** reported by `hostShapedOutputShapeInfo`,
  not the raw values.
- `segment_*` and every op that `hostShapesDataDependentExtent` covers declare their ids that way, op-locally.
- This gives one keying mechanism, keyed on the extent the compiled program is built at, with no recompile when only the
  id content changes at the same extent.
- Before that lands, a read-only trace must confirm what declaring an input shape-controlling turns on
  (`findIntraSegmentShapeControlProducer` splitting, value-keyed SameDiff shape caches, producer drains). The new
  declaration kind must turn on only what keying on the extent needs.

### Decision 2: the shape pre-pass records the host-shaped extent (implemented; replaces the per-slot deferral draft)

The pre-pass (`graph/impl/NativeDynamicShapePlan.cpp`) used to mark a host-shaped dd slot "resolved at launch" and record
no shape. So `describeSlot` declined it (`RowDispatchDescribe.cpp`, a host-shaped output with neither a live array nor a
recorded shape). Under GEM_ONEDNN that showed as `no_backend_admitted_segment` (INC-6ca1b5cf4e0e).
- **Change.** The pre-pass now evaluates the same `hostShapedOutputShapeInfo` over the guard-held ids and records each
  output's shape. An unresolved output is recorded as an incomplete reason; the pre-pass doesn't guess.
- **Same routine elsewhere.** The host index-movement check for sorted segments (`kernelspec/impl/IndexMovement.cpp`)
  sizes its stand-in output with that routine too.
- **Typed causes.** `rejectUnadmitted` now appends each declining lane's typed verdict (`routeCauseName`, or
  `UNTYPED_PROSE` with the lane's own text) to the rejection reason.

The per-slot topology deferral drafted on 2026-11-16 was not implemented. With the extent recorded, admission has a shape
to describe, so no deferral or double execution is needed.

### Host reads of the guard-held ids under capture or replay

`hostShapedOutputShapeInfo` runs the op's shape function, which reads the ids on the host (`segment_sum.cpp:65`,
`e<LongType>()` → `syncToPrimary`). Rule (a): during capture or replay such a read is a defect. Rule (b): outside capture,
the read is recorded.

The routine now emits `DSP_DIAG(GRAPH_REPLAY, "STALE_HOST_READ site=hostShapedOutputShapeInfo ...")` when the
skipped-D2H counter moved during the shape call. This is diagnostic only; the routine's result is unchanged.

| Backend | Can a host read during capture/replay return without a D2H? | Witness |
|---|---|---|
| CUDA | Yes, by design. `syncToPrimary` skips the D2H while the read stream is being captured (`DebugHelper::streamIsBeingCaptured`, ground truth on that stream) or under `tl_dspReplayActive` (`array/cuda/DataBuffer.cu`) and counts `tl_staleHostReadSkips`. | `STALE_HOST_READ` at `DeclarableOp::execute` and at `site=hostShapedOutputShapeInfo`. `DspHostShapedExtentKeyTest` `DEVICE_WRITTEN/*` asserts none. |
| Vulkan | No. The only stale-return branch, `if (tl_graphExecutionActive && !forceSync) return;` (`array/vulkan/DataBuffer.cpp:571`), is unreachable: that flag is set only from `.cu` translation units, and SD_VULKAN compiles none. | `rule(a)=N/A`; the shape and value assertions gate. Next save: `:571` counts `tl_staleHostReadSkips` like CUDA, with a test that every stale-return branch counts. |
| CPU | No. `syncToPrimary` is empty (`array/cpu/DataBuffer.cpp:352`). | `rule(a)=N/A` |

### Known open point: one routine, two answers

Two callers treat a missing shape from `hostShapedOutputShapeInfo` as "use something else" rather than as a failure.
- **The callers.** `describeSlot` falls back to a recorded shape, and the NVRTC/PTX fingerprint folds the slot index.
- **This save.** The key fold's host-currency gate is the one known place where callers can disagree. It errs closed.
- **Next save.** The routine returns a typed cause, and a single predicate `mayUseRecordedShape(cause)`, true only for
  "no live array", governs all six callers. The key fold's own gate then goes away. A source-pin test discovers the
  callers, so a new caller cannot bypass the predicate.

### Follow-up: runtime-extent segment programs per lane

The fold buys correctness at the price of one program per extent. The better design passes the extent as a runtime
argument; the host already knows it at launch, since the grow step sizes the output from the shape function. Per lane,
read-only:
- **Runtime argument is feasible:** NVRTC (loop-bound literal → kernel param), PTX (immediate → `.param` load), Triton
  CUDA (mask on the already-passed `n_elements`), Triton CPU, CPU-MLIR (index argument for `stop`), and Vulkan
  (push-constant word, group count at record time).
- **Feasible at a cost:** OpenVINO, which needs a dynamic output dimension.
- **Unaffected:** oneDNN Graph, by delegation.

Shared prerequisites:
- `dispatchScatterIndexProgram` must stop depending on the extent.
- The `kScatterIndexOwnerWork` bound must move to the grow step and fail closed there.
- A lane trait such as "extent is a runtime argument" is needed to make the fold conditional on the resolved backend.

Until then, nothing bounds Vulkan's in-memory retained SPIR-V tier (`evictedPipelines_`, `verifiedBundleArtifacts_`),
and nothing bounds CPU-MLIR's `variants` or the JIT lane caches. Vulkan's bound is next save, on a shared byte-budgeted
LRU (user ruling 2026-11-17: no backend-local LRU).

### Tests

`DspHostShapedExtentKeyTest` (`platform-tests`, package `org.eclipse.deeplearning4j.nd4j.autodiff.samediff`):
- **One plan, four calls.** Ids `[0,0,1,1,2,2]` → `[0,0,1,1,2,4]` → `[0,0,1,1,2,2]` → `[0,1,2,3,4,5]`.
- **Checked against.** An analytic oracle and a `SLOT_BY_SLOT` reference.
- **Coverage.** Per lane with a per-call lane receipt, under plain AUTO, and `DEVICE_WRITTEN/*` for ids whose only
  current copy is on the device.

Commands:

    cd platform-tests && /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-native \
      -Dtest='DspHostShapedExtentKeyTest*' 2>&1 | tee /tmp/dsp-host-shaped-extent-key-cpu.log
    cd platform-tests && /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-cuda-12.9 \
      -Dtest='DspHostShapedExtentKeyTest*' 2>&1 | tee /tmp/dsp-host-shaped-extent-key-cuda.log
