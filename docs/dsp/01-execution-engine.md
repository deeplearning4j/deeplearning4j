# DSP developer reference: the execution engine, plan structure and execution state

This file is detail for [ADR 0061](../../ADRs/0061%20-%20DSP%20execution%20engine.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0061 | DynamicShapePlan (DSP) Execution | Implemented |
| ADR-0079 | NativeDynamicShapePlan Structural Refactoring | Accepted |
| ADR-0084 | DSP Execution State Simplification | Accepted |
| ADR-0066 | InferenceSession Autoregressive Optimization | Implemented |

## DynamicShapePlan (DSP) Execution (ADR-0061)

**Former status:** Implemented. Extended by ADR-0152 (list-valued slots) and ADR-0153 (if/else Switch/Merge).

DSP means DynamicShapePlan, not digital signal processing. It serves SameDiff graphs whose topology is stable
but whose shapes change between calls. DSP is the sole optimized SameDiff execution architecture. Wiring is
compiled once into slot-indexed metadata and run by a Java or native C++ executor, with deterministic fallback
to standard execution when DSP is inapplicable or fails. The static `ExecutionPlan` and the legacy graph
execution classes are deleted.

### Slots (ADR-0061 slots)

- Each op is one slot. An input value `>= 0` reads output slot n; a value `< 0` reads external input
  `-(index + 1)`.
- Output slots are numbered sequentially in one flat `INDArray[]`. `releaseAtStep` nulls each output after its
  last consumer; requested outputs are kept.

### Conditional input writes (ADR-0061 input writes)

- Ops declare input mutations with `addInputWrites` on their `OpDescriptor`. They are never inferred from names.
  A write group names writable inputs, required nonempty inputs with minimum ranks, and an optional dtype guard.
  Missing optional destinations are not writes.
- Cache-form DPA-v2 writes K/V inputs 5 and 6 (rank at least 2; position input 7 nonempty). Scale inputs 9 and
  10 are writable only for an INT8 cache.
- CUDA-graph replay publishes these writes after replay, excluding operations the capture audit shows did not run.

### Segments and capture (ADR-0061 segments)

- A segment is a contiguous run of slots with the same device and capturability.
- A slot is capturable only if `controlFlowType == CF_NONE`, `isDataDependent == false` and
  `outputShapeDependsOnInputValues == false`. `where()`, `unique()`, `reshape(dynamicShape)`,
  `gather(dynamicIndices)`, KV-cache concat and all control flow always run slot-by-slot.
- A capturable segment warms up slot-by-slot on call one, captures (or compiles Triton, NVRTC or PTX) on call
  two, and replays from call three. A non-capturable segment runs slot-by-slot on every call.

#### One application per invocation (ADR-0061 invariant)

- A segment's effects (RNG draws, in-place writes, scatter/accumulate) apply exactly once per plan-execution
  call: never zero, never twice.
- A graph backend compile that completes in a call whose warm-up already applied that call's effects is
  published to lifecycle state but executes in the next invocation. This generalizes
  `invocationSatisfiedByWarmup`.

Supersedes: CPU graph backends that executed in the same call as their first compile, applying effects twice.

- A caller that must observe a segment's own output calls again and checks that the segment was compiled on
  entry. `DspHandle.segmentExecCount(int)` rises by one per call, so `execCount >= baseline + 2` after a cache
  invalidation proves actual execution.

### Shape keys and buffers

- The shape key is an FNV-1a hash of segment bounds plus external and pre-segment input shapes and dtypes. A
  change recompiles or re-captures; a match reuses the cached artifact.
- Adaptive segment splitting is removed. `VALUE_DEPENDENT_SHAPE_OPS` keeps value-dependent ops out of capturable
  segments.
- `DspBufferColorMap` (ADR 0094) shares memory between slots with non-overlapping lifetimes, cutting
  intermediate buffers 10-20x on large plans. `DspBufferPool` reuses buffers across plans. Passivation is the
  first eviction tier.
- A device change starts a new segment; cross-segment transfers happen at segment boundaries.

### Triton: sections, sub-kernels and gaps (ADR-0061 Triton)

- A segment splits into sections (`TritonIRBuilder.identifySections()`). Compiled sections merge into
  sub-kernels (`TritonGraphBackend_compile.cu`). Other slots run as gaps through native ops.
- A section breaks on an op-category change, at a shape-manipulation op (always isolated), or on an
  element-count change between elementwise ops.
- By default (`tritonCompileAll=false`) only `compiledByDefault=true` types compile; `alwaysFallback` types
  always fall back. With `tritonCompileAll=true`, `fusionVerified=true` sections may merge and
  `needsGlobalBarrier=true` sections compile standalone.
- Phases: each phase is one launch with a `phase_id` argument, unless the kernel is cooperative. A new phase
  starts when a section or its producer has `needsGlobalBarrier`; when it consumes an intermediate of a
  different element count; or when it touches memory that another section of the phase reaches through a
  different tensor with at least one write. The last rule exists because buffer coloring reuses memory between
  tensors with non-overlapping op-level lifetimes. That is correct op by op but not within one launch; it made
  Qwen3.5 gated attention scheduling-dependent. The split logs `ALIAS_BARRIER` under `COMPILE`.
- Program ranges: sections linked by memory with a write, or by producer-consumer flow, share one range.
  Independent components get disjoint ranges and run concurrently. Cooperative kernels and phases with fused
  attention keep shared ranges. Regression test: `DspTritonSectionRangesTest`.
- Gap capture: `planMergedCaptureGaps` decides before capture which gaps run live: a gap is live if it is not
  capture-safe, no capture is open at it, or it touches memory a live unit writes (`mergedCaptureGapIsAliasSafe`).
  The live set only grows, so the planner iterates to a fixpoint. A planned merge reached without an open
  capture fails the capture rather than running live.
- A whole-segment merged capture records one consolidated argument-table copy
  (`bakeConsolidatedArgTableIntoCapture`) at its start.
- Headline: Qwen3.6-27B decode replays all 514 gaps as one graph; host time per step falls from about 60 ms to
  about 19 ms.

**Implementation state:** Implemented per the status line. The Triton section-range, gap-capture and
consolidated-copy behaviour is stated as current.

**Open work:** None stated in this part.

**Rejected alternatives:**
- Adaptive segment splitting on shape change (removed; shape keys recompile instead).
- Separate program ranges for an aligned producer and consumer (races; MTP, multi-token prediction, draft
  acceptance fell from 18/21 to 8/58).

### Argument binding and launch (Stage 7)

Up to 8 kernel arguments are passed directly to `cuLaunchKernel`; more go through an `int64` argument table
in pinned host memory. Under CUDA graph capture that table must be persistent, not stack-allocated:
`cudaGraphLaunch` re-reads it, and stack memory caused a SIGSEGV.

### Triton disk cache

Compiled PTX and metadata are cached under `~/.nd4j/triton_cache/`. The key is an FNV-1a hash of the slot range,
`shapeKey`, the TTIR text, `numWarps`, `numStages`, `numCTAs` and the target. A hit skips Phases 1-6; only
`cuModuleLoadDataEx` runs.

### Precision matching

Where a fused op's native output is narrower than FP32, the IR builder emits `arith.truncf` followed by
`arith.extf`, so fused intermediates round as native per-op execution does. The `VERIFY` diagnostic category
checks this.

### CPU graph backends

Default-admitted CPU backends, in AUTO candidate order: MLX, OpenVINO, oneDNN, ACL, NNAPI. ARM Hybrid and MLIR CPU
JIT are opt-in only, admitted only when `backendPriority_` names them (ADR-0142 correction, 2026-10-19). `GEM_MLX`,
`GEM_NNAPI` and `GEM_ARM_HYBRID` bypass the candidates. All CPU backends share one lifecycle (`GraphBackend.h`):
`canFuseSegment`, `compileSegment`, `executeSegment`, `invalidateCache`, cached by
`SegmentCacheKey{startSlot, endSlot, shapeKey}`. A segment is accepted when more than 50% of its ops map to the
backend; unmapped ops run slot by slot. A compile inside the warm-up call publishes its artifact, which executes
only on the next call.

### Mode dispatch is non-cascading

Each `GraphExecutionMode` is a complete path with no silent fallback. A backend failure after warm-up is a hard
error (`KERNEL_FAILURE`). The first execution (`executionCount == 0`) runs slot by slot to populate shapes.
`AUTO` resolves one backend once, at plan creation, and then behaves as that mode.
Supersedes: the per-call AUTO cascade described in the mode table and the CPU backend section.
The only exception: `TRITON` degrades to `AUTO` when Triton is unavailable and `fallbackToAutoIfTritonUnavailable=true`;
otherwise it stays strict.
Native codes: AUTO 0, SLOT_BY_SLOT 1, CUDA_GRAPHS 2, NVRTC_JIT 3, PTX_JIT 4, TRITON 5, MLX 6, ARM_HYBRID 7, NNAPI 8.

### Plan structure

`DynamicShapePlanCompiler` (Java) and `NativePlanCompiler` (native) build the plan. Input wiring is index-based:
an index of 0 or more is a prior slot's output, and `-(index+1)` is an external input. View-capable ops (`reshape`,
`expand_dims`, `squeeze`, `permute`) share their input buffer. Data-dependent ops (`where`, `unique`,
`non_max_suppression`) are always zeroed. Fully-writing ops skip zeroing.

### Control flow and loops

`Switch`, `Merge`, `Enter`, `Exit`, `NextIteration` and `LoopCond` run inline in the slot path. `dspBuildLoopRegions`
(`DspLoopStructure.h`) derives loops from the wiring; overlapping loops fail plan construction. A loop Merge keeps a
`SLOT_OWNED` copy of its start value, so captured graphs read the same pointers in every pass. No op runs in place
over a control-flow output. `dspSegmentLiveness` finds dead ops: fully dead segments are skipped, partly dead ones
run slot by slot, and neither counts as an execution. Plans with loops never take the frozen whole-plan fast path.

### Slot fast paths and shape keys

`executeSlot()` copies identity ops, skips frozen constants after warm-up (`VALUE_INDEPENDENT_OPS`: `shape_of`,
`zeros_like`, `ones_like`, `create`), skips fused-chain tails and reuses the cached `OpContext` when shapes are
frozen. Shape keys are FNV-1a over op hash, input shapes, dtypes and ranks, with small integer and bool literals mixed in.

### Execution phases

`ExecutionPhase` is tracked per segment: `WARMUP`, `COMPILING`, `COMPILED`, `REPLAYING`, `SLOT_BY_SLOT`. Capturable
segments go `WARMUP → COMPILING → COMPILED → REPLAYING`; non-capturable segments stay `SLOT_BY_SLOT`. The plan phase
is the minimum across its segments. The phase records what a segment does, not the requested `GraphExecutionMode`.

### Eligibility, defaults and failure

The DSP fast path in `InferenceSession.output(...)` requires `org.nd4j.inference.dynamicShapePlan=true`, no `SDValue`
placeholders and no listeners. A runtime DSP failure closes the executor state and runs standard execution.
`SameDiff.dspAutoCompileEnabled` and `dspNativeAutoCompileEnabled` default to `false`; precompile with
`compileDynamicShapePlan` or `compileNativeDynamicShapePlan`.

### Memory, shapes and devices

Each slot has one persistent output array (`ExecutionState.slotArrays[]`); `ExecutionState.ownership[]` drives all
cleanup. The plan never frees weight buffers. A plan that fits one device stays on it unless
`SameDiff.setForceMultiGpuSharding(true)`. Non-P2P devices remain placement candidates. Explicit placement through
`DevicePlacementPlanner` is authoritative; the `MEMORY_FIT` and `PIPELINE_PARALLEL` strategies were removed. Parallel
worker scheduling is opt-in (`nd4j.dsp.forceParallel=true`) because of known stability caveats. Capture uses no
explicit cuBLAS workspace by default; `ND4J_CUBLAS_CAPTURE_WORKSPACE=1` can change FP rounding.

### Training

Training runs as one fused plan. `UpdaterOpsAppender.appendUpdaterOps` adds updater and weight-subtract ops to the grad
graph at build time. `TrainingSession.executeDspTrainingStep()` runs the plan, `applyFusedWeightUpdates` copies results
back, and `manageShapeFreezing` freezes shapes after the first iteration. Ten updaters are supported (SGD, Nesterovs,
AdaGrad, RmsProp, Adam, AdaMax, Nadam, AdaBelief, AdaDelta, AMSGrad), each returning its output count from
`calculateOutputDataTypes()`. The training plan cache key is `(outputSetHash, placeholderShapeInfoPtrs)`. A shape
change unfreezes, re-dispatches and re-freezes. Exact numerical parity with non-DSP training is not guaranteed; both converge.

### AUTO_SEAL and idempotent freezing

The plan may auto-advance from `SLOT_BY_SLOT` to `SHAPES_FROZEN`. `NativeDynamicShapePlan::setShapesFrozen(true)` must
return early when the plan is already frozen; otherwise `DSP_REQUIRE_PLAN_PHASE_AT_MOST(SLOT_BY_SLOT)` aborts with SIGABRT.

**Implementation state:** the source presents the native executor, CPU backends, the training path and
`DspTrainingE2ETest` as present. ARM Hybrid and MLIR CPU JIT are opt-in only; parallel scheduling is opt-in.
**Open work:** the Adam iteration counter is frozen at 0 at compile time; the source says it could become a placeholder input.

### Introspection and verification

`PlanIntrospection` is a stateless query utility. `DspVerifyUtils` holds GPU debugging helpers. Each
helper is guarded by `tl_graphExecutionActive`, so no D2H copy runs during graph capture.

### Operational controls

Named controls include `org.nd4j.inference.dynamicShapePlan` and `nd4j.dsp.graphExecutionMode`.
`DspCompilationMode` (`REDUCE_OVERHEAD`, `SPLIT_STITCH`, `MAX_AUTOTUNE`) maps to an execution mode and
Triton tuning presets.

### Diagnostics reporting (`DspDiagnostics`)

One C++ singleton, `sd::graph::DspDiagnostics`, replaces the scattered `sd_printf` and SLF4J
diagnostics. It records into a fixed 64K-entry ring buffer across 12 categories: COMPILE, JIT,
EXECUTE, TIMING, MEMORY, BACKEND, SHAPE, SEGMENT, FUSION, VERIFY, KV_CACHE, FALLBACK. Code uses the
`DSP_DIAG` macro family, which compiles to nothing under `__CUDA_ARCH__`. Only fatal errors that must
always print keep plain `sd_printf`. Levels are `summary` (default), `detailed` and `full`, set with
`-Dnd4j.dsp.diagnostics.level`; categories are set with `-Dnd4j.dsp.diagnostics`.

### Removed legacy infrastructure

`GraphExecutioner`, `GraphHolder`, `ResultWrapper`, `FlowPath`, the twelve `Logic*` classes,
`GraphProfilingHelper` and Java `NativeGraphExecutioner` are deleted. Control flow is dispatched inline
in `executeSegmentSlotBySlot()`.

### Consolidated arg table (`ND4J_TRITON_CONSOLIDATED_ARG_TABLE`)

Graph replay bypassed `TritonGraphBackend::executeSegment`, so each sub-kernel made its own H2D
arg-table copy. `copyConsolidatedArgTableToDevice()` packs all tables into one buffer and copies it once
after `refreshArgTablesForReplay()`, cutting copies from about 79,000 to about 50 per step. Current rule:
`argTableGeneration` replaces the `argTableStable` boolean.
Supersedes: the `argTableStable` fast-replay check.

### Symbolic shape ranges (`ND4J_DSP_SYMBOLIC_SHAPES`)

Shapes are observed for `ND4J_DSP_SYMBOLIC_SHAPE_WARMUP` steps (default 2), then ranges are established
and symbolic keys stay stable within them. Shapes freeze after recompilation, not before.

### Shape freezing for the Triton disk cache

Shapes freeze immediately after DSP plan recompilation. Freezing after a plan cache clear left
`shapesFrozen_=false`, giving different shape keys per process run and a disk cache miss.

### Optimization passes and cuBLAS

- Batch-zero zeroes all registered buffers in one launch (`ND4J_DSP_BATCH_ZERO`, false).
- Batched GEMM groups consecutive same-shape matmuls into `cublasGemmBatchedEx` (`ND4J_DSP_BATCHED_GEMM`, false).
- TF32 follows `ND4J_CUBLAS_TF32_ENABLED` (auto-detected from SM capability).
- The capture pool routes capture allocations through `CudaMemoryPool` (`ND4J_DSP_CAPTURE_POOL_ENABLED`, true).

### Shape-keyed plan cache and deferred dispatch

One plan per `SameDiff` broke under shape drift, because rewriting slot outputs tripped `LIFECYCLE_ERROR`
guards. The rule is one plan per shape signature.

- Key: `(outputSetHash, std::vector<sd::LongType*> phShapeInfoPtrs)`, with interned shape-info pointers.
- `NativePlanCache` owns the plans. `freeNativePlanHandle()` does not free them; `freeNativePlanCache(handle)`
  frees the cache when the `SameDiff` closes.
- LRU eviction, bounded by `planCacheBudgetFraction` (`ND4J_DSP_PLAN_CACHE_BUDGET_FRACTION`, 0.05) and
  `planCacheMaxPlans` (`ND4J_DSP_PLAN_CACHE_MAX_PLANS`, 64).
- `compileNativePlan(...)` does not dispatch, because placeholders bind at execute time;
  `redispatchForCurrentShapes(...)` runs on every `executeNative(...)`.
- Slot immutability: `NativeDynamicShapePlan_slotexec.cpp` throws `sd::exceptions::GraphExecutionException`
  at four re-bind sites; shape drift switches plans instead.
- JavaCPP: `sd::LongType` maps to `long`, and pointer arrays are `Pointer`. A mismatched default in
  `NativeOps.java` wins over the native override; check with `javap -p`.

### Disk plan persistence

Serialized plans are deterministic per graph, yet every JVM start recompiled them. The disk cache stores
one file per graph structure.

- Key: FNV-1a 64-bit from `DynamicShapePlan.computeStructureHash(byte[])`; files `dsp_<16-hex>.bin` and
  `.meta`, plus `dsp_model_<16-hex>.idx`.
- Writes are atomic (temp file, then `Files.move()`); an IOException logs WARN and continues.
- A `dspVersion` mismatch with `DSP_VERSION` (5) marks the entry stale. `-Dnd4j.dsp.planCache.forceRecompile=true`
  bypasses reads but still writes.
- The override directory `~/.kompile/cache/dsp/dsp_plan_override/` is read first and never written by DSP.

### Tradeoffs

Multiple modes and flags add complexity. Parallel multi-device execution is intentionally gated for
stability risk. Section fusion needs per-type verification (`fusionVerified`) first.

**Implementation state:** The source describes the arg-table, shape-freezing, plan-cache and disk-cache
mechanisms in the present tense. Batch-zero, batched GEMM and the consolidated arg table default to off.

## NativeDynamicShapePlan Structural Refactoring (ADR-0079)

**Former status:** Accepted.

The `NativeDynamicShapePlan` class had grown to a 1,662-line header and a 5.7K-line `gpubackend.cpp`.
`NativeSlot` had 150+ fields, and `GraphSegment` mixed immutable with mutable state. Macro indirection hid
call sites from grep, `slotArrayCache_` could diverge from `outputSlots_`, and an inline 130-line
`setShapesFrozen()` forced multi-hour ccache rebuilds. The decision is a sequence of behavior-preserving
structural changes, each reviewable on its own.

### Struct decomposition (ADR-0079 steps 2-3)

- `NativeSlot` is composed of eight sub-structs: `SlotIdent`, `SlotWiring`, `SlotArgs`, `SlotFlags`,
  `FusedChain`, `ControlFlowInfo`, `LegacyOpInfo` and `ShapeCache`.
- `GraphSegment` composes `GraphSegmentDef` (immutable after plan compile) and `GraphSegmentExec`
  (mutable during warmup and replay). Access is `seg.def.*` and `seg.exec.*`.
- A field rename was accepted only when grep found zero old-style references.

### Macros and aliases removed (ADR-0079 steps 4-6)

- `DSP_SLOT_WRITE` and `DSP_NEW_ARRAY` are removed. Call sites use `writeOutputSlot(...)` and `new NDArray(...)`.
- `slotArrayCache_` is no longer a member. A `#define` to `outputSlots_` remains as a compatibility bridge.
- `setShapesFrozen()` is declared in the header and implemented in `.cpp`. Further inline methods move to `.cpp`.

### Slot immutability and shape-keyed plan cache (ADR-0079 step 9)

- A slot's `NDArray*` is never rewritten on a shape mismatch. Four sites in `NativeDynamicShapePlan_slotexec.cpp`
  throw through `THROW_EXCEPTION`.
- A C++ LRU `NativePlanCache` holds plans keyed on `(outputSetHash, std::vector<sd::LongType*>)`. The JNI entry
  point `dispatchNativePlan` installs or looks up a plan by the current shape signature.
- `DspConfig` properties `planCacheBudgetFraction` and `planCacheMaxPlans` bound the cache.
- The `dispatchNativePlan` stub in `NativeOps.java` must match the JavaCPP descriptor exactly. A mismatch
  resolves to the throwing default.

### Disk plan persistence and stabilization (ADR-0079 steps 7, 10)

- Serialized plans persist under `~/.kompile/cache/dsp/dsp_plan_cache/`, keyed by an FNV-1a hash of
  `DynamicShapePlan.serialize()`, so restarts do not recompile. Writes are atomic (temp file and rename).
  Implemented in `DspPlanDiskCache.java`.
- `phaseWarmup` sets `segment.exec.executionCount = 1` so that capture can proceed.
- Recompile paths read `configuredGraphExecutionMode` from the plan and must not hardcode a mode.
  `InferenceSession` must not force-close constant `DataBuffer`s.

**Implementation state:** Steps 1-7 and steps 9-10 are implemented. Step 8 (Phase 2, about 2.9K lines removed
from `gpubackend.cpp`) is in progress and uncommitted.
**Open work:** Phase 2 is to be tracked as a separate ADR once stabilized.
**Rejected alternatives:** The source does not state any.

## DSP Execution State Simplification (ADR-0084)

**Former status:** Accepted. The source places it after ADR-0079 and ADR-0082.

The pipeline had five problems: a second `ExecutionPhase` enum parallel to `SegmentLifecycleState`; dead
`SlotState` values; file-scope `static thread_local` state that hid per-execute data; no structured execution
history; and unchecked lifecycle transitions. The decision keeps one phase state, scopes per-execute state
to a context object, records a ring-buffer trace, and asserts transition preconditions.

### One phase state with derived views (ADR-0084 decision 1)

- The `ExecutionPhase` enum is deleted. `SegmentLifecycleState` is the only per-segment phase state.
- `GraphSegmentExec::displayPhaseName() const` returns legacy names for log parsers, and
  `getExecutionPhaseCode()` returns the integer for JNI callers.
- `DSP_SET_SEG_PHASE` is diagnostic-only. State changes go through `SegmentLifecycle::mark*()`.
- `getPlanSegmentReplayMode()` must classify the dispatch artifact and must not return the phase code. Its
  stable codes are 0=NONE, 1=MONOLITHIC, 2=COMPOSITE, 3=SLOT_BY_SLOT, 4=FROZEN_CONSTANT, 5=DIRECT_COMPILED.
  Functional slot re-execution is not hardware graph replay. Strict assertions reject NONE, SLOT_BY_SLOT and
  unknown modes.
- Registered operation descriptors are the sole trait authority for plan compilation. `fill_as` and its
  aliases must not advertise `VALUE_DEPENDENT_SHAPE`.

### Four-value SlotState (ADR-0084 decision 2)

- `SlotState` has four values: `WARMUP`=0, `SHAPE_CACHED`=1, `FROZEN`=2, `FROZEN_CONSTANT`=3.
- `UNINITIALIZED` and `COMPILED` are removed because no code used them. `SlotState.java` matches.

### Per-execute context instead of TLS (ADR-0084 decision 3)

- `tl_crossStreamEvent` and `tl_prevVariableFingerprints` are removed. Their fields live in
  `PlanExecutionContext`, allocated by `platformBeginExecution()` and freed by `platformEndExecution()`, so
  their lifetime is exactly one `execute()`.
- `syncCrossStream` takes the `cudaEvent_t` as an explicit parameter.
- `NativeDynamicShapePlan.h` does not include `PlanExecutionContext.h`, to avoid ccache invalidation.

### Structured execution trace (ADR-0084 decision 4)

- `DspExecutionTrace.h` is a lock-free, header-only ring buffer of 512 events of 48 bytes each, with no
  allocation at record time. It is best-effort: a recent event may be partially overwritten under concurrent
  writes.
- Twelve event kinds, among them `SEGMENT_DISPATCH`, `GRAPH_CAPTURED`, `GRAPH_REPLAYED`, `CAPTURE_ABORTED`
  and `ERROR_OCCURRED`. Read with `getTrace()` and `dumpTrace()`.

### Asserted lifecycle transitions (ADR-0084 decision 5)

- Each `SegmentLifecycle::mark*()` asserts its source state with `SLS_ASSERT_FROM`. In debug builds an
  illegal transition throws. Under `NDEBUG` the check is a no-op.
- Valid transitions: `NEEDS_WARMUP` to `NEEDS_COMPILE` (`markWarmupDone`); `NEEDS_COMPILE` to
  `CAPTURE_PENDING` (`markCompiled`); `CAPTURE_PENDING` to `CAPTURED` (`markCaptured`); `CAPTURED` to
  `REPLAYING` (`markReplaying`); `CAPTURE_PENDING` to `OOM_DEFERRED` (`markOomDeferred`); any to `FAILED`
  (`markFailed`, terminal); `FAILED` or `REPLAYING` to `NEEDS_WARMUP` (`invalidateForRebuild`).
- The shape-change recompile path must call `markWarmupDone()` before `markCompiled()`.
- `markReplaying` fires only from `CAPTURED`.

**Implementation state:** Decisions 1-5 are recorded as implemented.
**Open work:** The source states none.
**Rejected alternatives:** The source does not state any.

## InferenceSession Autoregressive Optimization (ADR-0066)

**Former status:** Implemented.

Autoregressive generation runs one graph thousands of times with changing inputs. The batch-oriented session paid per step
for redundant shape JNI calls, fresh allocations, INT/LONG GPU syncs, reshape copies and pool trims. Dynamic-shape graphs
without control flow use `DynamicShapePlanCompiler`, on by default (`org.nd4j.inference.dynamicShapePlan=true`).

### Shape, array and sync caching (ADR-0066 shape caching)
Thread-local caches (`outputShapeCacheTl`, `outputArrayCacheTl`) skip `calculateOutputShape` JNI calls and reuse
same-shaped intermediate arrays. INT/LONG inputs sync to host only on a shape cache miss for a value-dependent op.
Shape cache entries are never explicitly invalidated, which is safe only for inference-only use. A reshape returns a
view when the source is contiguous.

### Conditional pool trimming (ADR-0066 trim interval)
The periodic trim runs every `org.nd4j.inference.trimInterval` steps (default 10). Current rule: it runs only on
device-memory backends (`!Nd4j.getEnvironment().isCPU()`). Supersedes: periodic trimming on every backend. On host
builds it was a `malloc_trim(0)` heap purge that cost 21% of an eager 768-element CPU add. Steps 0 and 1 always trim;
the source does not state whether that is device-gated.

**Implementation state:** Implemented. SmolDocling on RTX 4090: per-step time fell from about 3400 ms to about 1284 ms (62%).
