# DSP developer reference: graph capabilities: data-dependent extents, operand guards, list slots, branches

This file is detail for [ADR 0061](../../ADRs/0061%20-%20DSP%20execution%20engine.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0144 | Data-dependent output extents as a graph-backend capability | Proposed. |
| ADR-0145 | Runtime operand guards for data-dependent argument checks | Proposed. |
| ADR-0152 | List-valued DSP slots for TensorArray and list ops | Accepted (2026-10-25). |
| ADR-0153 | If/else control flow as native DSP branch regions | Accepted (2026-10-25). |

## Data-dependent output extents as a graph-backend capability (ADR-0144)

**Former status:** Proposed. Implemented in the listed files but not built or tested. The ADR requires
the listed tests before Accepted. ADR-0152 (list-valued DSP slots; DSP is the dynamic shape plan) reuses
this admission gate.

Some native ops set `OP_TRAIT_DYNAMIC_OUTPUT_SIZE` because their output extent depends on input values
(`where_np` 1-input form, `choose`, `Where`). Compiler-lane admission used capturability as its only signal,
which conflated "not capturable into a CUDA graph" with "not compilable by any graph backend". The decision
adds a backend-declared capability, independent of capturability. Such ranges stay non-capturable. An
opted-in compiler lane may run them as compiled, non-replayed segments.

### Capability flag and admission gate

- `GraphBackendPlanningPolicy::supportsDataDependentExtents` (`GraphBackend.h`) is ORed by
  `aggregatePlanningPolicy`.
- `resolveSegment` and `segmentRejection` take `bool rangeHasDataDependentExtent = false`. A backend that
  has not opted in is rejected for such a range.
- `NativeSlot::isCapturable()` and `isCompilerBackendEligible()` are untouched.

### AUTO placement

- Under capture-topology compiler modes, `buildSegments()` widens a slot only if an opted-in candidate
  admits it, and places boundaries so no range is left that no supporting backend admits. CUDA AUTO is
  unchanged.

### Allocation ownership: DynamicOutputResizer

- Backends never `new` or `delete` an `outputSlots[]` entry. `DynamicOutputResizer::resizeDynamicOutputSlot`
  is the only backend-safe path.
- `NativeDynamicShapePlan::resizeDynamicOutputSlotForBackend` reuses the buffer via `setShapeInfo` when the
  dtype matches and `requiredBytes <= getLenInBytes()`. Otherwise it clears the slot and writes a fresh
  `NDArray`. It throws `DSP_THROW` on error and never returns null.
- The resizer is the 9th argument of an additive `executeSegment` overload, passed only to opted-in backends.

### OpenVINO opts in

- `planningPolicy()` sets the flag. Flagged outputs are skipped before inference. After inference the
  actual element count is read and the shape built with `emptyShapeInfo` or `vectorShapeInfo`, as
  `where_np`'s `DECLARE_SHAPE_FN` does. The slot is then resized and filled. The path calls `fail(...)` if
  the resizer is null.

### Safety

- Capturability is never relaxed, and freeze and replay bookkeeping is unchanged.
- No raw output-slot pointer surgery: mutation goes through `writeOutputSlot` and `clearOutputSlot`. No
  synchronous CUDA API is introduced.
- No fallback: an op that no opted-in lane admits stays on the native slot-by-slot path.

### GPU lanes

- CUDA graph capture is incompatible with this capability on every lane. A CUDA or Triton opt-in applies
  only to non-captured execution.
- The true count needs a device-to-host read, inherent to stream compaction, on a stream outside capture.
- Vulkan has no compaction recipe and no `GraphBackend` subclass. It waits on the legacy
  `SelectedBackend::VULKAN_REPLAY` migration.
- The 3-input form of `where_np` is not data-dependent. `OP_TRAIT_TERNARY_ELEMENTWISE` clears the trait when
  `numInputs == 3`.

### 2026-10-25 update: Triton admission and dispatch

Flag-only admission left execution undefined (2026-10-24).

- `TritonGraphBackend` sets the flag. `GraphSegmentDef::rangeHasDataDependentExtent` is persisted at segment
  close, backend- and mode-neutral. `platformShouldUseGraph` returns false for such ranges, and
  `executeSegmentWithGpuGraph`, the only `beginCapture` caller, throws `DSP_THROW_SEG` on them.
- The 9-argument `executeSegment` runs Grow (resize outputs to their upper bound), Launch (plain
  `executeSegment`) and Shrink (read the true count with one stream-ordered `cudaMemcpyAsync` and a per-device
  `cudaEvent_t`, then resize). It never calls `cudaDeviceSynchronize` and fails closed on any error.
- `kernelspec::widenCompactionContractToUpperBound` derives bounds from input lengths only, never from
  observed lengths. Inverse indices of the unique forms stay fixed.
- The count is read at `kernelspec::compactionTotalScratch`. The kernel writes into the live output grown
  before launch. If the indirect-argument code does not re-resolve pointers, the fix goes at that call
  site, not in a fallback.
- The readback event is a `thread_local` vector indexed by `cudaGetDevice()`.

**Implementation state:** Implemented for OpenVINO and Triton. The source records only syntax checks, so no
build or test has verified either lane. Vulkan is not implemented.

**Open work:**
- After the CPU native build, run `DspOpenVinoWhereNpCoordinatesTest`, then run it with
  `DspOpenVinoMatmulArgumentsTest` in one JVM to check the thread-local resizer for state leakage.
- Build the CUDA Triton lane and run the six capability-dependent `CompactionKernelStagesParityTest` forms
  (`where`, `where_np` coordinate form, `unique`, `counts`, `nanCounts`, `listdiff`) with
  `-Dnd4j.dsp.diagnostics=ALL`. The source expects them to pass; this is unverified.

**Rejected alternatives:**
- Widening only in compiler-topology modes: OpenVINO runs in a capture-topology mode and would never be reached.
- Setting the flag where no non-replayed execution path exists: admission widens while execution stays undefined.
- A staging buffer plus device-to-device copy: not used, to keep the capture-shared indirect-argument code unchanged.

### Vulkan blocked on the legacy replay path (superseded)

Vulkan had no `GraphBackend` subclass, so no `planningPolicy()` could set `supportsDataDependentExtents`. The blocker was the legacy `SelectedBackend::VULKAN_REPLAY` record-once/replay path. Supersedes: "Vulkan waits for that path's migration"; the migration is done (see the Vulkan catalog backend below).

### Capture-gate fix under GEM_AUTO (eligibility, not capture)

- In `isSlotBackendEligible` (`buildSegments()`, `impl/NativeDynamicShapePlan.cpp`), `dataDependentExtentWidened` is set only when `dataDependentExtentLaneAdmitsSlot(slotIndex)` holds: a candidate's `canResolveSlot` admits the slot and its `planningPolicy().supportsDataDependentExtents` is set.
- Gate: `(!requiresCaptureSafeNativeRanges || slot.isCapturable() || dataDependentExtentWidened)`. Supersedes: the gate without the widened term. NVRTC and PTX set `requiresCaptureSafeNativeRanges` unconditionally, so under GEM_AUTO every data-dependent slot was vetoed even when Triton admitted it.
- `GraphSegmentDef::isCapturable` is an overloaded "backend-eligible" flag. Capture stays guarded by `platformShouldUseGraph` (`impl/NativeDynamicShapePlan_cuda.cu`) and `executeSegmentWithGpuGraph` (`impl/NativeDynamicShapePlan_gpubackend.cu`), which refuse `rangeHasDataDependentExtent`.
- `NativeSlot::isCapturable()` is read, never written, and stays false for data-dependent slots.

### Shared DynamicOutputExtents module

`libnd4j/include/graph/kernelspec/DynamicOutputExtents.{h,cpp}` holds the lane-neutral grow/launch/shrink logic. `growDataDependentOutputs` widens each data-dependent output to its upper bound. `shrinkDataDependentOutputs` reads the true count through the lane's `DynamicExtentCountReader` and resizes down; it fails closed, before calling the reader, when `provenNonCaptured` is false or `reader.available()` is false. `buildCompactionOutputShapeInfo` takes `std::string& reason`; for `WHERE_NP` it honours `dtype` and returns nullptr when `dtype != INT64`. Supersedes: it always built INT64.

Two output models share only the shape step. Compiler-owned outputs (Triton, NVRTC, PTX, Vulkan) reserve the upper bound, launch, read back and shrink. Vendor-allocated outputs (OpenVINO) are sized by the vendor call; the backend reads `ov::Tensor::get_shape()` after `infer()`, with no grow phase.

### Read-back exception (one blocking wait)

AGENTS.md SYNC RULE: for ops whose output size depends on the data, a compiled lane (Triton, NVRTC, PTX, Vulkan) may do ONE blocking wait and read-back of the result count, only for segments never graph-captured or replayed, checked before waiting, through the shared `DynamicOutputExtents` path. Supersedes: the exception covered Triton only.

- NVRTC and PTX share `jitReadBackCompactionCount` (`JitGraphBackendCommon.h/.cu`): one `cudaMemcpyAsync` to a pinned host word, `cudaEventRecord`, `cudaEventSynchronize`. Never `cudaDeviceSynchronize`.
- Vulkan's `VulkanCompactionCountReader` calls `VulkanReplayHandle::waitForReplayIdle()` once, then `VulkanMemoryPool::copyDeviceToHost`.
- Readers run only on a freshly recorded, once-launched segment; Triton, NVRTC and PTX re-check `DebugHelper::streamIsBeingCaptured`.
- CPU-MLIR and Triton CPU need no wait: their kernels run synchronously and the count is a host copy.

### Lanes admitting the family

The family is `where_np`, `unique`, `unique_with_counts`, `listdiff` and `where`'s coordinate form. It is admitted on Triton, NVRTC, PTX, Vulkan, OpenVINO, CPU-MLIR, Triton CPU and oneDNN Graph. Hexagon declines it at admission.

- CPU-MLIR (`MlirCpuGraphBackend`): one scratch argument per compaction buffer; its resizer overload passes `provenNonCaptured=true`.
- Triton CPU (`TritonCpuGraphBackend`): `supportsDataDependentExtents = true`; priority 1000 under `GEM_TRITON`, 650 under `GEM_AUTO`. Before this, the resolver dropped it and the plan stopped with status 50.
- oneDNN Graph (`OneDnnGraphBackend`, `GEM_ONEDNN`): `GEM_ONEDNN` requires a shape pre-pass. `phaseShapeInferenceOnly` counts data-dependent slots, and slots fed only by them, as resolved at launch when the policy sets `supportsDataDependentExtents`. The rule names no backend or op. Outputs are fitted to the native op's shape through `NativeSlotRegion` and `DynamicOutputResizer::resizeDynamicOutputSlot`; there is no grow step.
- The plain `executeSegment` overloads fail closed (`KERNEL_FAILURE`) on a `rangeHasDataDependentExtent` segment.
- The GRAPH_BACKEND data-dependent branch runs only when `seg.def.isCapturable && seg.def.rangeHasDataDependentExtent`. A live gap no candidate admits, `non_max_suppression` (no KernelSpec row on any lane), runs native.

### Vulkan catalog GraphBackend

- `graph/vulkan/VulkanGraphBackend.{h,cpp}` registers `kEngineVulkan` as `"Vulkan"` with artifact kind `BACKEND_REPLAY_HANDLE` (the TPU/Hexagon contract).
- Capturable Vulkan segments resolve to `GRAPH_BACKEND` under `GEM_VULKAN`, `GEM_AUTO`, `GEM_TRITON` and `GEM_PORTABLE_REPLAY`. Before this, an AUTO plan placed every segment on `EMULATED_REPLAY`.
- `SelectedBackend::VULKAN_REPLAY` (value 5) is deleted; topology reads `GraphBackendPlanningPolicy::lowersEverySlotOnDevice`.

**Rejected alternatives:**
- Making `isCapturable()` true for data-dependent slots: it rejects them structurally, and the fix leaves it unchanged.
- Exempting `GEM_ONEDNN` from the pre-pass per backend: not needed.
- Grow-to-upper-bound sizing for OpenVINO: its outputs are vendor-allocated.
- Mid-replay fallback to native or slot-by-slot execution, or a wait inside a captured or replayed region: never.

**Implementation state:** Implemented on Triton (CUDA), NVRTC, PTX, Vulkan, CPU-MLIR, Triton CPU, oneDNN Graph and the OpenVINO shape step; Hexagon declines the family. The gate fix was syntax-checked only (cpu, cuda, tpu, vulkan PASS). The source records no build or test run for these changes.

**Open work:** No Vulkan build or platform-tests have run yet. The source lists these runs without recording results: `CompactionKernelStagesParityTest`, `NativeCompactionViewSemanticsTest`, `DspConcurrentPlanSharingTest`, `KernelSpecLaneRowParityTest` (TRITON and ONEDNN_GRAPH compaction rows), `MiscRowsStrictLaneParityTest`, `DspDynamicOutputSizeTest`, and the DSP core regression batch. The `non_max_suppression` live gap is unresolved.

### Compiled-but-not-replayed lane lifecycle (ADR-0144 2026-11-16 update)

NVRTC (NVIDIA runtime compilation), PTX (parallel thread execution) and Triton declare
`PLATFORM_REPLAY_REQUIRED`, so a data-dependent range is never platform-captured. A successful
execution of a `PLATFORM_REPLAY_REQUIRED` or `UNSPECIFIED` artifact in phase WARMUP or COMPILING must
apply `markWarmupDone` and `markCompiled`. `getSegmentReplayMode` must report
`REPLAY_MODE_DIRECT_COMPILED` for such a compiled range, because `REPLAY_MODE_NONE` is counted as a
slot-by-slot fallback.

### Host-shaped extents belong to the segment key (ADR-0144 2026-11-17 update)

A host-shaped extent (`hostShapesDataDependentExtent`, such as a sorted segment op) is baked into the
program, so the segment key must include it. A device-counted extent (`where_np`, `unique`,
`listdiff`) needs no key change. The key previously ignored a host-shaped extent unless the op
declared shape-value inputs, so calls with different extents shared one program. OpenVINO returned
silently wrong values on grow. NVRTC and PTX fail before launch. Triton CPU, CPU-MLIR and Triton CUDA
re-key on the live extent. Vulkan and oneDNN Graph are unaffected.

#### Decision 1: the key folds the host-shaped extent (implemented)

`mixHostShapedExtents` in `computeSegmentShapeKey` folds the shape reported by
`kernelspec::hostShapedOutputShapeInfo` for capturable segments. It fails closed with a typed SHAPE
diagnostic when the operand's host copy is not current (`hostCurrentValues`) or no shape is returned.
It never syncs. The fold is plan-wide and causes extra recompiles.

#### Decision 2: the pre-pass records the extent (implemented)

Supersedes: the per-slot topology deferral drafted on 2026-11-16, which was never implemented.
`NativeDynamicShapePlan.cpp` records each output's shape. An unresolved output is recorded as an
incomplete reason, never guessed.

#### Host reads under capture or replay

A host read of guard-held ids during capture or replay is a defect (rule a). Outside capture the read
is recorded as a diagnostic (rule b). Only CUDA returns such a read without a device-to-host (D2H)
copy, by design. Vulkan and CPU do not.

#### Open point and follow-up (design only)

`describeSlot` and the NVRTC/PTX fingerprint treat a missing shape as "use something else". Planned: a
typed cause and one predicate, `mayUseRecordedShape(cause)`, governing all six callers. Planned
follow-up: pass the extent as a runtime argument. The source calls this feasible for NVRTC, PTX,
Triton, CPU-MLIR and Vulkan, and costly for OpenVINO.

#### Tests

`DspHostShapedExtentKeyTest` (`platform-tests`) runs one plan through ids `[0,0,1,1,2,2]`,
`[0,0,1,1,2,4]`, `[0,0,1,1,2,2]` and `[0,1,2,3,4,5]`. It is checked against an analytic oracle and a
`SLOT_BY_SLOT` reference, on `nd4j-native` and `nd4j-cuda-12.9`.

**Implementation state:** Decisions 1 and 2 are in the tree and were syntax-checked only; nothing was
built or run. A red OpenVINO, NVRTC or PTX K-growth result is a known open issue, not a regression.
**Open work:** the `mayUseRecordedShape` predicate; runtime-extent programs; Vulkan stale-return
counting; bounds on Vulkan's retained SPIR-V tier and on CPU-MLIR's caches, on one shared
byte-budgeted LRU (no backend-local LRU).

## Runtime operand guards for data-dependent argument checks (ADR-0145)

**Former status:** Proposed. Implementation complete in the listed files; the author did not build or
run tests. Amended 2026-10-24.

`matrix_band_part` has a static form (bounds as iArgs, checked at graph construction) and a
tensor-bound form whose bounds are runtime values. No backend-neutral description existed for such a
value check, so each lane would re-derive native's `REQUIRE_TRUE` text. The decision adds
`LayoutRuntimeGuard` to `LayoutContract`. Each lane surfaces it at an explicit point and fails closed
before any output write.

### 2026-10-24 amendment: reduction gradients retired

`buildReduceBp` and `buildReduceNorm1Bp` no longer exist, so `lowerGeneralReduceBpCheck`,
`lowerGeneralReduceBp` and stages 22, 30 and 31 are retired. A tensor-valued axes operand declines on
every compiled lane until the shared contract can read an operand from loaded data. Native runs it.

### Decision: `LayoutRuntimeGuard`

The struct (`LayoutContract.h`) holds `dataInput`, `limit`, `messagePrefix` and `messageSuffix`. The
operand `dataSrcs[dataInput]` must satisfy `value < 0 || value < limit`. The message is
`messagePrefix + value + messageSuffix`, byte-identical to native. Only the tensor-bound decode branch
fills `LayoutContract::runtimeGuards`. A guard fires only after its operand is read. A lane that cannot
read the operand safely must decline the invocation, because skipping the guard would admit an
unvalidated bound. Bounds are read through `integerScalarAsLong`, which refuses a UINT64 above the
signed range.

### Admission and lane surfacing

`hasSingleSourceLayoutProgram` admits `matrix_band_part` with one or three inputs but cannot see
source types. Each lane therefore splits the tensor-bound form by `slot.wiring.inputSourceTypes`.

- **CPU-MLIR:** `checkLayoutRuntimeGuardsOnHost` runs before the kernel in
  `MlirCpuGraphBackend::executeSegment`. A violation fails with `Status::BAD_PARAMS`.
- **Triton:** by `NativeSourceType`. (i) `SOURCE_CONSTANT` is checked once in `compileSegment` before
  capture. (ii) `SOURCE_PLACEHOLDER` and `SOURCE_VARIABLE` are re-checked in every
  `refreshArgTablesForReplay`, never on the fast-replay path. (iii) `SOURCE_OP_OUTPUT` or an unresolved
  type is declined at admission, so native runs that op. Case (iii) is a permanent gap.
- **Vulkan:** the same split. (i) is checked at record time. (ii) is re-checked by
  `refreshExternalInputBindings` (now returns `bool`) on every call. (iii) is declined by `fail(...)`
  during dry-run admission.

**Supersedes:** the device status-word design (`plan.statusChecks`). Its replay readback did a D2H copy
and a blocking `stream->synchronize()`, so the earlier "no sync" claim was false. Task #252 removed the
mechanism. Scatter `checkIndices` declines the compiled path when requested. reduce_bp and polygamma
use device stages, with host fast-fails for constant operands only.

### Safety properties

Every check is a host read at compile time or at arg-table refresh, so capturability is not relaxed
and no synchronizing CUDA API is added. The kernel runs only after every guard passes. There is no
fallback to a default bound or to native. Host guard rejections are `Status::BAD_PARAMS` carrying
native's text. `NativeDynamicShapePlan::execute()` passivates the plan after a failed call. A
REPLAY-phase `BAD_PARAMS` is exempt, because it rejects operand values before the artifact runs and
the segment stays compiled.

**Implementation state:** Proposed. Implementation is described as complete in the listed files.
**Open work:** the source is inconsistent. The Vulkan text still describes `buildReduceBp` and
`lowerGeneralReduceBp`, which the amendment says are retired. Non-constant out-of-domain reduce_bp and
polygamma inputs leave outputs unwritten, an accepted residual.
**Rejected alternatives:** a device status word for Triton (abandoned); a device status word for Vulkan
(not sync-free); skipping a guard when its operand cannot be read (admits an unvalidated bound).

### Vulkan tensor-bound form: source-type-gated host checks (ADR-0145 part 2)

- The tensor-bound `matrix_band_part` form no longer feeds `layout.runtimeGuards` into a device
  status-word check. Supersedes: the earlier `buildMatrixBandPart()` design.
- Host checks run from `VulkanGeneralPlan::hostRuntimeGuards`, copied to `bandBoundGuardContracts_`.
  `refreshExternalInputBindings` returns `bool`, re-checks every cached contract and sets
  `lastHostGuardFailure_` on violation.
- `buildScatterNd` declines the compiled path when `checkIndices` (`B_ARG(1)`) is requested. The key is the
  flag, because native's blocking readback cannot be captured into a replay. Scatter runs on Vulkan's eager lane.
- `buildReduceBp` admits every source type, with a `SOURCE_CONSTANT` host fast-fail. Polygamma's
  `kGeneralStagePolygammaCheck` (ID 32) is restored, with the same kind of fast-fail.
- Removed: the replay status-check machinery and scatter's status word (ID 20).

### Triton tensor-bound form: case (iii) decline (ADR-0145 part 2)

- `isTritonMappable` declines `matrix_band_part` with `wiredInputs == 3` when either bound's source is
  `SOURCE_OP_OUTPUT` or unresolved, before `hasSingleSourceLayoutProgram` runs.
- `compileSegment` checks constant-sourced guards once. External-input guards are cached in
  `CompiledSegment::bandBoundGuardContracts` and re-checked on every `refreshArgTablesForReplay`. A violation
  fails with `Status::BAD_PARAMS`.
- `NativeDynamicShapePlan::execute()` skips passivation for a REPLAY-phase `BAD_PARAMS`, so a guard rejection
  keeps segments compiled. Other failures are still reclaimed.

### CPU-MLIR and shared rules (ADR-0145 part 2)

- `executeSegment` in `MlirCpuGraphBackend.cpp` calls `checkLayoutRuntimeGuardsOnHost` for every `BAND_MASK`
  row before the compiled kernel runs.
- Guards check the lower bound first. Failures raise native's text, such as `lower diagonal count`.

**Implementation state:** The static and tensor-bound forms and the Triton gap are in source. The Vulkan files
pass `-fsyntax-only` only; native builds and test runs are pending.
**Open work:** Build, then run `MatrixBandPartDtypeViewTest`, `CpuMlirLayoutContractTest`,
`TritonLayoutRowParityTest` (CUDA with Triton) and `VulkanMatrixBandPartRuntimeGuardTest` and
`VulkanKernelEmitterStrictReplayTest` under `-Ptest-vulkan`. `-Dbackend.artifactId=nd4j-cuda-12.9` runs
Vulkan classes on CUDA and is not valid for them.
**Rejected alternatives:** a device status-word check for the tensor-bound form (superseded).

## List-valued DSP slots for TensorArray and list ops (ADR-0152)

**Former status:** Accepted (2026-10-25). The list-op fixes, list-slot plumbing and compiler classification are
in source.

`DynamicShapePlanCompiler.compile()` returns `null` for any graph containing a `BaseTensorOp`, so those graphs
run on the interpreted `InferenceSession` path. The native `LIST_OP_IMPL` ops were unreachable from DSP and did
not match the Java contract. The decision: fix native list-op semantics, add a native list-slot kind to
`NativeDynamicShapePlan`, and remove the compiler bail.

### Native op semantics (ADR-0152 Decision 1)

- `NDArrayList::remove()` copies before deleting, erases the key and shifts later keys down, as
  `java.util.List#remove(int)` does.
- `gather_list` and `scatter_list` accept the `[-1]` shorthands; `split_list` accepts a list reference as sizes;
  `write_list` resolves negative indices at or after the end. These are `.cpp`-only fixes.

### Plan introspection (ADR-0152 Decision 2)

Backend `getPlanSegmentStatisticsJson` reports `startSlot`/`endSlot`. `DspPlanAssertions#assertNoListSlotCaptured`
checks that no list-op slot falls in a `capturable` segment.

### Header work and trait authority (ADR-0152 Decision 3)

- Rejected: a new `OpDescriptor.h` trait bit and `OpTraits.java` constant, because a new enum bit recompiles
  every op translation unit on all four backends.
- The existing `OP_TRAIT_NATIVE_HOST_LOOP`, `OP_TRAIT_DYNAMIC_OUTPUT_SIZE` and `OP_TRAIT_STATEFUL` bits are
  declared once in the `DeclarableListOp` base constructor. Trait authority stays op-local.
- `NativeSlot::isListOp()` is `inputType() == InputType_NUMERIC_SET`. A list op skips `calculateOutputShape()`,
  which always throws for lists; this fixed a real consumer bug.
- `executeListSlot(NativeSlot&, Context&)` runs the op, and each backend's `platformExecuteSlot` forwards list
  ops to it. A list input is `listSlots_[srcIdx] != nullptr`. The previous entry is freed before replacement
  unless the op returned the same list.
- `DynamicShapePlanCompiler.java` no longer bails on `BaseTensorOp`. A list-valued output still reaches callers
  as the same `SDValue` list.

### Gradients (ADR-0152 Decision 4)

Backward graphs built by `doDiff()` are ordinary list-op graphs once admitted. DSP has no op-specific backward case.

### Java emulation kept (ADR-0152 Decision 5)

`InferenceSession.getOutputsHelperTensorArrayOps` stays as the fallback for list graphs DSP declines and as the
non-DSP comparison path.

### Dense length (ADR-0152 Decision 6)

`NDArrayList::denseLength()` is one past the highest written key, or 0 when empty. `size_list`, negative-index
`write_list`, `pick_list`, the `gather_list` `-1` range and `split_list` auto-size use it. Non-emptiness and
explicit-length checks stay on `height()`. `TensorArrayRead` checks `out != null`, because an NPE is not a
substitute.

**Implementation state:** Decisions 1 to 6 are in source. The source records no test result for them in this
chunk. `DspTensorArrayListOpsTest` and `DspTensorArrayWhileLoopTest` cover list admission and replay.
**Open work:** The source does not state open work for this ADR.
**Rejected alternatives:** a `SlotWiring` DENSE/LIST tag cache (not needed); deleting the Java emulation.

## If/else control flow as native DSP branch regions (ADR-0153)

**Former status:** Accepted (2026-10-25). Java-side gating relaxed; no native (C++) change required.

The compiler declined (returned `null`, so the plan ran on the interpreted path) any `CF_MERGE` not fed by a
`CF_NEXT_ITERATION`, on the claim that the native executor has no branch-skip semantics for if/else. The source
shows the claim is wrong: dead-value propagation and Switch/Merge dispatch are generic, so only the Java gate changes.

### Compile-time gate (ADR-0153 Decision)
- `DynamicShapePlanCompiler.compile()` ("Step 6c") accepts a `CF_MERGE` fed by `CF_NEXT_ITERATION` (while loop,
  unchanged) or by `CF_SWITCH` (if/else, new).
- A `CF_MERGE` fed by neither still returns `null`. It is an unrecognized shape.
- No `LoopRegion`-like metadata is added and no C++ file changes. The native side reads only the per-slot
  `controlFlowType`.

### Generic native mechanisms (ADR-0153 evidence)
- `CF_SWITCH` marks the unselected output dead. `CF_MERGE` selects the first non-dead, non-null input. Neither reads
  `loopRegionIndex` (`NativeDynamicShapePlan_segments.cpp`).
- Ops that read a dead value are skipped in loop and if bodies alike.
- Switch and Merge are always non-capturable segment boundaries, because `isFunctionalReplayable()`
  (`NativeDynamicShapePlan.h:795-806`) is false for every `controlFlowType != CF_NONE`.
- `dspBuildLoopRegions` skips a non-loop Merge without error. A loop-free plan has zero `LoopRegion`s.

### Replay behavior (ADR-0153 Consequences)
- `SameDiff.ifCond` and `ControlFlow.ifCond` plans are no longer declined when the rest of the plan is DSP-eligible.
- One compiled plan replays either branch. The predicate and dead flags are re-evaluated on every call, not fixed at
  compile or first call.
- `DspIfElseControlFlowTest` (`platform-tests/.../DspIfElseControlFlowTest.java`) flips the predicate across calls,
  including back, to rule out a sticky dead flag.
- Loops nested in if branches, and ifs in loop bodies, use the unchanged `isLoopMerge` path.

**Implementation state:** Implemented. The Java gate is relaxed and `DspIfElseControlFlowTest` covers it.

**Open work:** The source records none.

**Rejected alternatives:** A native "IfRegion" struct like `LoopRegion`, since an if/else never restarts. Changing
`dspBuildLoopRegions` or segmentation, since neither needs one.
