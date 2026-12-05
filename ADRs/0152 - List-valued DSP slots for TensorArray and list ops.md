# ADR 0152: List-valued DSP slots for TensorArray and list ops

## Status

Accepted (2026-10-25). Native list-op semantics fixes, plan-introspection
plumbing (list-slot vs. capturable-segment membership), the native list-slot
kind on `NativeDynamicShapePlan` (`isListOp()`, `listSlots_`, `executeListSlot()`),
and the `DynamicShapePlanCompiler` classification that removes the
`BaseTensorOp` bail are all in source — see the **Header work** section below
for the final, applied diff (file:line references).

## Context

`DynamicShapePlanCompiler.compile()` (`DynamicShapePlanCompiler.java:184-191`)
returns `null` — falling all the way back to the standard interpreted path
(`InferenceSession.executeOperations`) — for any graph containing a
`BaseTensorOp` (`org.nd4j.linalg.api.ops.impl.shape.tensorops`): `TensorArray`,
`TensorArrayRead`, `TensorArrayWrite`, `TensorArrayScatter`,
`TensorArrayGather`, `TensorArrayConcat`, `TensorArraySplit`,
`TensorArraySize`, `TensorArrayRemove`, `UnstackList`, `CloneList`,
`PickList`. That includes every TF-imported `while` + `TensorArray` graph and
every backward graph the list-op `doDiff()` implementations build.

Today those 12 ops only run through a Java-side re-implementation in
`InferenceSession.getOutputsHelperTensorArrayOps` (~6044+), which holds each
list as a plain `List<INDArray>` inside an `SDValue`, keyed per
frame/iteration the same way every other mutable loop-carried value is keyed.
A *second*, independent implementation already exists natively:
`libnd4j/include/ops/declarable/generic/list/*.cpp` (12 `LIST_OP_IMPL` ops
backed by `array/NDArrayList.h`, a sparse `index -> NDArray*` map), reached
through `DeclarableListOp::execute()`. It has never been reachable from DSP.

A line-by-line comparison of the two implementations (full semantics table in
the implementing change's report) found the native side was not a drop-in
replacement for the Java contract:

- `NDArrayList::remove(int idx)` read a chunk pointer *after* `delete`-ing it
  (use-after-free) and never erased the map key, so a second `remove()` at the
  same index (which `delete_list.cpp` issued unconditionally) was a double
  free. Fixed to dup-before-delete, erase the key, and shift every later
  key down by one — matching `java.util.List#remove(int)`'s shift semantics,
  which `TensorArrayRemove`'s gradient (`TensorArrayRemove.java`'s Javadoc)
  already assumes.
- `gather_list.cpp` had no equivalent of the Java emulation's `indices==[-1]`
  ("every element, in list order") or `[-1, axis]` (stack along a non-zero
  axis) shorthand that `TensorArray#stack()`/`#gather()` and
  `UnstackList#doDiff()` construct and depend on; it hard-failed the normal
  "one index per element" length check instead.
- `scatter_list.cpp` had no equivalent of the `indices==[-1]` ("unstack",
  sequential fill") shorthand `TensorArray#unstack()` and
  `TensorArrayScatter#doDiff()` construct, for the same reason; its "no
  pre-existing list" branch also read inputs at the wrong block indices
  (an out-of-bounds read for that argument count).
- `split_list.cpp` had no way to honor the gradient pairing
  `TensorArrayConcat#doDiff()`/`TensorArraySplit#doDiff()` build, where the
  "sizes" argument is itself a list reference (each piece's size is the
  referenced list's own per-element row count), not a sizes vector.
- `write_list.cpp` had no equivalent of the Java emulation's negative-index
  "write at/after the end" resolution.
- `TensorArrayWrite.opName()` returned `"tensorarraywritev3"` — a
  `DECLARE_SYN` alias of `write_list`, not `write_list` itself — which still
  dispatches correctly today via synonym resolution, but is not the name a
  trait/descriptor lookup keyed on an op's *canonical* registration should
  depend on.

All of the above are fixed in `.cpp` bodies only (`libnd4j/include/array/impl/NDArrayList.cpp`,
`.../generic/list/{delete,gather,scatter,split,write}_list.cpp`,
`TensorArrayWrite.java`) — no header in this codebase needed to change to fix
them, and they are correctness fixes independent of whether DSP ever calls
these ops: today they fix the *direct* (non-DSP) `DeclarableListOp::execute()`
path too (see `TestVulkanOps.java`'s existing `testTensorArrayCoreOpsRoundTrip`
family, which already calls these ops directly on every backend).

What DSP itself still needs — and what is blocked on the header-edit window —
is a place to put a list's `NDArrayList*` across steps of a plan, since
`DeclarableListOp::calculateOutputShape()` throws by design (list ops have no
static output shape to report) and DSP must never call it.

## Decision

### 1. Native op semantics (landed, no header change)

Fixed in place, matching the Java contract exactly (see the report's semantics
table for the full 13-row comparison): `NDArrayList::remove()`,
`delete_list.cpp`, `gather_list.cpp`, `scatter_list.cpp`, `split_list.cpp`,
`write_list.cpp`, `TensorArrayWrite.opName()`.

### 2. Plan introspection: segment slot ranges (landed, no header change)

`getPlanSegmentStatisticsJson` (one native body per backend —
`legacy/cpu/NativeOps_dsp.cpp`, `legacy/cuda/NativeOps_dsp.cu`,
`legacy/vulkan/NativeOps_dsp_plan.cpp`, all three already building this exact
JSON blob from `seg.def.startSlot`/`seg.def.endSlot`) now also reports
`startSlot`/`endSlot`. `DspDebugger.SegmentReport` parses them
(`DspDebugger.java`'s `extractJsonInt`) and exposes
`PlanReport#getSegmentForSlot(int)`. `DspPlanAssertions#assertNoListSlotCaptured`
uses that to assert no list-op slot (by canonical native op name) ever falls
inside a `capturable` segment — the gate the new tests
(`DspTensorArrayListOpsTest`, `DspTensorArrayWhileLoopTest`) require. This
needed no new native export: the function signature was unchanged, only the
JSON payload it already returns grew two fields.

### 3. Header work (applied)

This section previously proposed a new `OpDescriptor.h` trait bit and a new
`OpTraits.java` constant; both were rejected on review (a new enum bit
recompiles every op translation unit on all four backends for a family of
12 ops that already has an unambiguous op-local marker) and are replaced
below by existing mechanisms, now landed:

- **Op-local trait — landed, not header work.** The three bits list ops
  need (`OP_TRAIT_NATIVE_HOST_LOOP`, `OP_TRAIT_DYNAMIC_OUTPUT_SIZE`,
  `OP_TRAIT_STATEFUL`) already exist. `LIST_OP_IMPL`/`DECLARE_LIST_OP`
  (`system/op_boilerplate.h:2487-2510`) generate each op's constructor body
  empty, with no `registerTypes()` hook — so declaring the traits once in
  the shared `DeclarableListOp` base constructor
  (`ops/declarable/impl/DeclarableListOp.cpp:36-64`) applies them to all 12
  ops family-wide, consistent with "trait authority stays op-local"
  (`DeclarableListOp` IS the op family's own code, not a centralized table
  like `OpTraitTable.cpp`). Every consumer of these three bits across
  `libnd4j` was read and checked against list-op semantics (60 files
  reference either bit; most only *declare* one on an unrelated op). All
  but one consumer behave correctly already: `StableHloGraphLowering.cpp`
  rejects `OP_TRAIT_STATEFUL`/dynamic-output-size slots from TPU lowering;
  `NativeDynamicShapePlan.cpp`'s `canMaterializeControl` excludes both from
  control-constant folding; `NativeDynamicShapePlan_slotexec.cpp`'s
  `dependsOnExternal` propagation pass (~1689-1699) marks every output of an
  `OP_TRAIT_STATEFUL` slot externally dependent, which is the actual
  mechanism keeping list-op outputs live/non-freezable across replays; every
  capture/compile/replay build site independently re-checks
  `requiresLiveHostExecution()` (`OP_TRAIT_NATIVE_HOST_LOOP`'s consumer) as
  its own gate (`TritonGraphBackend_compile.cu`,
  `NativeDynamicShapePlan_slotexec_cuda.cu`, `IslandCapturePolicy.cpp`,
  `NativeDynamicShapePlan_cudagraph.cu`, `NativeDynamicShapePlan_gpubackend.cu`).
  The one exception — `calculateOutputShape()` dispatch
  (`NativeDynamicShapePlan_slotexec.cpp:5141-5150`) does not itself check
  `OP_TRAIT_DYNAMIC_OUTPUT_SIZE`; it only skips the call when a static shape
  is already cached, so it will still call
  `DeclarableListOp::calculateOutputShape()` (which always throws by design)
  for a list slot's first shape resolution — was the one real consumer bug,
  fixed below.

  A second candidate consumer looked dangerous on first read and turned out
  to be safe once traced to its actual caller:
  `NativeDynamicShapePlan.h`'s `requireBoundRandomGeneratorForSlot()`/
  `requireRandomBindingForExecution()` (~2570-2603) `THROW_EXCEPTION`s if
  `randomPublishTarget_` is still null when a `OP_TRAIT_STATEFUL` slot is
  about to execute — meaning a plan containing ANY list op (now always
  `OP_TRAIT_STATEFUL`) would require a bound random generator at every
  `execute()`, even though list ops never touch RNG state. Traced to
  `DynamicShapePlanExecutor.java` (~5946-5956): `setPlanRandomGenerator` is
  called unconditionally before every `executeDynamicShapePlan`/
  `executeSteadyStatePlan`, whenever `Nd4j.getRandom().getStatePointer()` is
  non-null — true for the standard native-backed `Nd4j.getRandom()` in any
  normal setup. So `randomPublishTarget_` is already bound by the time any
  slot (list op or not) executes; the throw path is unreachable for list
  ops in practice. The documented exception (a plan with random slots under
  a pure-Java `Random` override) predates this ADR and is unrelated to it.
- **List-slot classification — native.** `NativeSlot::isListOp()`
  (`NativeDynamicShapePlan.h`, next to `hasDynamicOutputSize()`) =
  `getOpDescriptor()->inputType() == InputType_NUMERIC_SET`.
  `impl/DeclarableListOp.cpp:34` is the only call site in the codebase that
  sets `InputType_NUMERIC_SET` (grepped), so this is an unambiguous,
  pre-existing, family-wide marker — no name table. Inserted as a branch
  *before* the `calculateOutputShape()` fallback at
  `NativeDynamicShapePlan_slotexec.cpp` (the fix the previous bullet
  identified): for a list op, push one placeholder scalar shape per declared
  output instead of calling the throwing function — `executeListSlot()`
  (below) installs the op's own, correctly-shaped result directly into
  `outputSlots_` after execution, so the placeholder's value is never
  observed downstream.
- **Per-input/output value kind — runtime, structural, no new state.**
  Considered and rejected a `SlotWiring` per-position `DENSE`/`LIST` tag
  cache: it turned out to be unnecessary. By DSP's own topological execution
  order, any slot an input references has already run earlier in the same
  `execute()` call, so `listSlots_[srcIdx] != nullptr` (checked at the moment
  of use, in `executeListSlot()`) is already a sufficient, purely structural
  signal for "this input position is a list" — no cached tag, no name table,
  no new `SlotWiring` fields. Symmetrically, after calling the op,
  `Variable::hasNDArrayList()` on the resulting output `Variable` (queried
  once, immediately) distinguishes a list-valued output from a dense one.
  This is simpler than the runtime-`Variable::hasNDArrayList()`-with-caching
  design this ADR originally proposed, and needed no `SlotWiring` change at
  all.
- **List-slot storage.** `NativeDynamicShapePlan.h` gained a `listSlots_`
  side-table parallel to `outputSlots_` (next to its declaration), holding
  the live `NDArrayList*` for every list-producing/-mutating slot.
  Allocated (all-null) alongside `outputSlots_` in
  `NativeDynamicShapePlan.cpp`'s plan-build step, freed entry-by-entry plus
  the array itself in `~NativeDynamicShapePlan()`. There turned out to be no
  need for a separate "reset at start of execute()" pass: `create_list`
  (`create_list.cpp`) already allocates a brand-new `NDArrayList` on every
  call unconditionally, so `executeListSlot()` simply frees the slot's
  previous entry before installing the new one (skipping the free when the
  op returned the SAME list it was given, e.g. `write_list` mutating
  in-place) — reset falls out of the op's own semantics plus ordinary
  replace-and-free bookkeeping, nothing plan-lifecycle-wide needed.
- **Segment admission.** `isCapturable`/`isFunctionalReplayable`/
  `isCompilerBackendEligible`/`requiresLiveHostExecution` already exclude
  list slots correctly (confirmed by the consumer audit above) through the
  existing `OP_TRAIT_NATIVE_HOST_LOOP`/`OP_TRAIT_STATEFUL`/
  `OP_TRAIT_DYNAMIC_OUTPUT_SIZE` bits — this ADR's list-slot gating is the
  **second consumer** of that same central gate, alongside ADR-0144's
  data-dependent-output-extent gating, not a new parallel special case. No
  further header change was needed here.
- **Execution.** `Status executeListSlot(NativeSlot&, Context&)` is a
  `NativeDynamicShapePlan` member declared in `NativeDynamicShapePlan.h`
  (next to `executeSlotGapFast`), body in the *existing*
  `graph/impl/NativeDynamicShapePlan.cpp` — no new header, no new `.cpp`.
  Confirmed via `cmake/MainBuildFlow.cmake:188`
  (`file(GLOB_RECURSE GRAPH_SOURCES ./include/graph/*.cpp)`, run
  unconditionally before any backend branch, and no subsequent
  backend-specific removal touches `impl/`) that this file already compiles
  into the CPU, CUDA, and Vulkan artifacts unconditionally — zero CMake
  risk. `DeclarableListOp`'s execution API (`INPUT_LIST`/`setupResult`/
  `setupResultList`) requires a real `VariableSpace`, which DSP's pooled
  per-slot `Context` (`contextPool_`, built with `variableSpace=nullptr`)
  never has — every ordinary op instead reads/writes through
  `context.fastpath_in()`/`fastpath_out()`, bypassing `VariableSpace`
  entirely. `executeListSlot()` builds the same minimal `VariableSpace`+
  `Context` harness `DeclarableListOp::execute(NDArrayList*,
  vector<NDArray*>&, ...)` (the op's own pre-existing "run outside the
  graph" convenience overload) already uses, reusing
  `context.fastpath_in()` for dense arguments and `listSlots_` for the list
  argument, then harvests a list-valued output into `listSlots_` or
  installs a dense-valued output into `outputSlots_`/`fastpath_out()`
  exactly where the plan's ordinary per-slot output path already expects to
  find it. Each backend's existing `platformExecuteSlot` body
  (`cpu/NativeDynamicShapePlan_cuda_stubs.cpp`,
  `impl/NativeDynamicShapePlan_slotexec_cuda.cu`,
  `vulkan/NativeDynamicShapePlan.cpp`) gained a one-line forwarding guard —
  `if (slot.isListOp()) return executeListSlot(...);` — at its existing
  `op->execute(&context)` call site; the dispatch LOGIC itself lives once,
  only the trivial redirect is per-backend, matching how `platformExecuteSlot`
  was already a 3-times-implemented abstraction by design.
- **Java compiler.** `DynamicShapePlanCompiler.java`'s `BaseTensorOp` bail
  (was line 495-501) is removed, replaced with a comment pointing at this
  ADR; the already-latent `requiresDynamic = true` branch for `BaseTensorOp`
  (line ~1126) is unchanged and still applies, classifying list slots purely
  through the existing `getOpTraits()` JNI result — no new Java trait
  constant to keep in sync by hand. A requested output that is list-valued
  still returns exactly the `SDValue` list `InferenceSession` returns today
  for that output — DSP changes how the graph compiles and executes, not
  what a list-typed output looks like to a caller.

### 4. Gradients

The backward graphs the tensorops' `doDiff()` implementations build
(`TensorArrayWrite`<->`TensorArrayRead`, `TensorArrayScatter`<->`TensorArrayGather`,
`TensorArrayConcat`<->`TensorArraySplit`, `UnstackList`<->`TensorArrayGather([-1,axis])`,
`TensorArrayRemove`'s shift-inverse built from `size_list`/`gather_list`/`scatter_list`)
are ordinary list-op graphs once admitted — no new gradient machinery, no
op-specific backward-pass case in DSP. `TestTensorOpsValidation`'s gradient
tests (owned by a concurrent agent on this task's branch; not modified here)
are the reference set.

### 5. Java-side emulation is not deleted

`InferenceSession.getOutputsHelperTensorArrayOps` stays: it remains the
standard-path fallback for any list graph DSP declines for an unrelated
reason (e.g. an `invoke`/`ExternalErrorsFunction` sibling op in the same
graph, which already forces the standard path independently of list ops),
and is the non-DSP comparison path `DspTensorArrayListOpsTest#
testNonContiguousWritesSizeAndGather` (§6 below) runs directly via
`setDspAutoCompileEnabled(false)`.

### 6. Dense length vs. sparse written-chunk count

`NDArrayList::height()`/`elements()` both return `_chunks.size()` — the
number of chunks actually written, which under-counts for a non-contiguous
list (writes at indices 0, 2, 5 give `height() == 3`, not `6`). Java's
`ArrayList<INDArray>` has no such distinction: `TensorArrayWrite`'s emulation
null-pads up to the written index (`while l.size() <= idx: l.add(null)`), so
`l.size()` is always the *dense* length (`6` for the same writes) — which is
also what `size_list`/`TensorArraySizeV3` must report to match TF's
`TensorArraySizeV3` contract. `NDArrayList::denseLength()`
(`array/NDArrayList.h`, `impl/NDArrayList.cpp`) adds this: one past the
highest written key, `0` if empty. Every native call site that means "dense
length" rather than "sparse written-chunk count" now uses it:
`size_list.cpp` (the reported size itself), `write_list.cpp` (negative-index
resolution, matching `InferenceSession.java`'s `idx += l.size() + 1`),
`pick_list.cpp` (upper bound on valid indices), `gather_list.cpp` (the
`-1`/"all" shorthand's iteration range, now skipping unwritten gaps via
`isWritten()` instead of stopping at the sparse count, with shape inference
keyed off the first actually-gathered element rather than a hardcoded index
`0`), `split_list.cpp` (auto-size-from-list range). Call sites that are
legitimately sparse-count checks (non-emptiness guards, the explicit-indices
length check in `gather_list.cpp`) were left on `height()`.
`InferenceSession.java`'s `TensorArrayRead` handling had the matching Java
gap: `list.size() > i` only proves `i` is within the dense/null-padded
range, not that it was written, so `list.get(i)` could silently return
`null`. A `Preconditions.checkState(out != null, ...)` now rejects that case
explicitly, matching `read_list.cpp`'s `REQUIRE_TRUE(list->isWritten(index),
...)` — an NPE on a null list element is not a substitute for this check.

## Testing

`platform-tests/.../samediff/DspTensorArrayListOpsTest.java` (one method per
native list op, expected values from independent `INDArray` math, plus
`testNonContiguousWritesSizeAndGather` — writes at indices 0, 2, 5; asserts
the dense size `6`; asserts `gather`/`stack` skip the gaps; compares DSP vs.
non-DSP execution numerically, see §6 above) and
`DspTensorArrayWhileLoopTest.java` (one list write per loop iteration into the
same list, dense neighbour in the same loop body) assert the plan compiled
through DSP, that no list slot is ever inside a capturable segment
(`DspPlanAssertions#assertNoListSlotCaptured`), and that the dense neighbour
still reaches `REPLAYING` (`DspPlanAssertions#assertFullyReplaying`).

## Related ADRs

- ADR-0061 (DynamicShapePlan Execution): list slots are a new slot kind under
  the same compiler/executor architecture that ADR describes.
- ADR-0144 (Data-dependent output extents as a graph-backend capability):
  list-slot gating is the second consumer of its live-host/non-capturable
  admission gate.
- ADR-0139 (Unified Plan Lifecycle and Array Management Across Lowering
  Backends): list-slot storage (`listSlots_`) follows that ADR's ownership
  and reset/teardown model.
