# ADR-0139: Unified Plan Lifecycle and Array Management Across Lowering Backends

## Status

Proposed. Design-only — no source, test, or build changes accompany this ADR. Raw
material was gathered read-only from the current tree (including ~100 uncommitted
files under active edit by parallel work on ADR-0137/0138) via direct file reads and
five parallel read-only research agents; every citation below was independently
verified against the file it names. No file other than this one was created or
modified while producing this document.

Written in parallel with:
- ADR-0137 revision (lowering/emitter interfaces that *consume* the model in this
  document — the DSL translation, build-time legalization table, Metal/MLX Phase-1
  wiring).
- ADR-0138 (Phase 2-7 migration increment plan that *sequences* the hooks proposed
  in §10 of this document).

This document owns **the model**: types, states, ownership rules, and invariants. It
does not sequence migration work (ADR-0138's job) and does not design lowering
interfaces (ADR-0137's job). Where this document's conclusions bear on either, §11
proposes specific edits rather than restating their content.

ADR-0152 (list-valued DSP slots) applies this document's ownership and
reset/teardown model to a new kind of plan-managed state: the `NDArrayList*`
behind a `TensorArray`/list-op slot. The plan owns that storage (not the
slot, not the op), resets it at the start of each top-level execution (so a
`create_list` slot starts fresh every run, the same way other plan-managed
arrays are not carried stale across unrelated runs), and tears it down with
the plan itself — never mid-run, the same invariant this document already
states for every other plan-managed array.

## Context

ADR-0135 introduced the staged lowering pipeline (S0-S4, R1-R2) and, in its §7 "who
owns each object" table, first wrote down a conceptual answer to "who owns this
buffer and when can it be freed." ADR-0136 documented, empirically, that the Triton
lane's arg-table-refresh mechanism and its gap-never-captured-without-refresh
invariant (§C.5) are the load-bearing correctness properties that seven months of
regressions kept rediscovering. ADR-0137 formalized the compiler-side types
(`SegmentSnapshot`, LIR, `RecipeSpec`, `TargetInfo`/`LegalizationTable`) and, in its
§1.9, correctly declared the native `PlanLifecycle`/`SegmentPhase` structs
authoritative over the older flat `PlanPhase` enum — but explicitly left "unify plan
lifecycle and array management across backends" as an open item assigned to this
ADR (§7, decision 5, 2026-10-11).

The research for this ADR found something the earlier three ADRs did not fully
surface: **the native C++ layer has already done much of this unification once, for
three of its four lifecycle dimensions.** `libnd4j/include/graph/DspGraphTypes.h`
is a 789-line header whose own doc comment states the thesis of this ADR almost
verbatim:

> "The DSP system has 4 independent lifecycle dimensions (plan, segment, slot,
> replay handle) that all follow the same fundamental pattern: BUILDING → SEALED →
> (terminal: FAILED)."

Plan, segment, and slot already share one base enum (`GraphNodePhase`) and three
structs built on top of it (`PlanLifecycle`, `SegmentPhase`, `SlotPhase`). What is
**not** unified is: (a) the fourth dimension — per-backend capture/replay — which is
expressed as nine independently-invented mechanisms rather than declared
capabilities of the shared machine; (b) the array/buffer ownership model, which is
solid for the CUDA pointer-stability case (`SlotBufferOwnership.h`,
`BufferPointerSnapshot`) but has no declared contract for backends that cannot be
pointer-stable at all (MLX, PJRT, NNAPI, Hexagon); and (c) a single named,
admission-time-enforced statement of "nothing captured inside a replay range
without a registered per-replay refresh mechanism" — today this exists as five
separately-invented staleness detectors, one per backend, agreeing by convention
rather than by a shared contract.

This ADR's job is to name the single model these dimensions already mostly share,
extend it to cover the fourth dimension and the non-pointer-stable backends, and
propose where (not how, not in what order) each closing piece lands.

## 0. Scope and non-goals

In scope: the plan/segment/slot/replay-handle lifecycle state machine; the
array/buffer ownership and coherence model; thread-safety rules for plan sharing and
thread exit; mapping of existing types onto the model (what's canonical, what's
deleted, what's out of scope); invariants and their tests; migration-hook
placement (phase/increment proposals only).

Out of scope (explicitly deferred to the named ADR): the LIR/emitter DSL and
build-time legalization table (ADR-0137); the actual Phase 2-7 increment sequencing
(ADR-0138); `GraphOptimizer` fusion passes (ADR-0116); the HIP backend (pruned —
`GEM_HIP_GRAPHS` already fails closed per `ModeContract`, §1 below, because no
backend registers for it; ZLUDA is the working AMD path and needs no new design
here); `GEM_TVM` (deprecated, falls into `ModeContract`'s generic default case).

## 1. Inventory A — lifecycle state machines, by level and by backend

### 1.1 The three already-unified native levels

All three structs below live in `libnd4j/include/graph/DspGraphTypes.h` and share
one base enum:

```cpp
enum class GraphNodePhase : uint8_t { BUILDING = 0, SEALED = 1, FAILED = 2 };  // :77-81
enum class BuildSubPhase  : uint8_t { WARMUP = 0, COMPILING = 1, CAPTURING = 2 };  // :111-115
```

**Plan level — `PlanLifecycle`** (`DspGraphTypes.h:586-737`):

```cpp
struct PlanLifecycle {
  GraphNodePhase phase = GraphNodePhase::BUILDING;
  enum class BuildStage : uint8_t {
    SLOT_BY_SLOT = 0, SHAPES_FROZEN = 1, REPLAY_BLOCKED = 2,
  };
  BuildStage buildStage = BuildStage::SLOT_BY_SLOT;
  int pointersStableCount = 0;
  int postFreezeExecCount = 0;
  bool compilationDone = false;
  std::string compilationInvalidReason;
  // ...
};
```

Transitions (all in the same file): `freezeShapes()` SLOT_BY_SLOT→SHAPES_FROZEN
(:630-637); `seal()` SHAPES_FROZEN→REPLAYING, asserts `pointersStableCount>=2`
(:639-647); `blockReplay(reason)` SHAPES_FROZEN→REPLAY_BLOCKED, "zero GRAPH_REPLAY
segments — will never enter REPLAYING" (:649-655); `unfreeze()` any→SLOT_BY_SLOT on
shape change (:657-664); `unseal()` REPLAYING→SHAPES_FROZEN on pointer drift
(:666-672); `fail()` any→FAILED (:674-678). `isInFrozenOrReplayState()` (:619-624)
is explicitly documented as the *correct* check for "should we use frozen/replay
code paths" — its doc comment names a historical bug class where code used
`isShapesFrozen()` alone and broke CUDA_GRAPHS replay once the plan reached
REPLAYING (SEALED), since `isShapesFrozen()` is false in that state by
construction.

**Segment level — `SegmentPhase`** (`DspGraphTypes.h:137-257`): `GraphNodePhase` +
`BuildSubPhase` + `oomRetryPending/Count/AfterExec`. Transition functions live in a
*separate* header, `libnd4j/include/graph/DspSegmentLifecycle.h` (678 lines,
namespace `SegmentLifecycle::`), not as struct methods — this split exists because
the transition functions also need to touch `GraphSegmentExec` fields
(`outcome`, `compiledByBackend`, `handleTracker`, legacy `lifecycleState` mirror)
that don't belong on the phase struct itself. Full transition catalog, with
trigger and effective owner:

| Function | Transition | Trigger | Owner |
|---|---|---|---|
| `initSegmentPhase` | (init) → BUILDING:WARMUP | segment construction / full reset | dispatch loop |
| `markWarmupDone` | WARMUP → COMPILING | warmup passes complete | dispatch loop |
| `skipToCapturing` | WARMUP → CAPTURING | backend has no separate compile step (CUDA_GRAPHS, EMULATED_REPLAY) | backend, via dispatch |
| `markCompiled` | COMPILING → CAPTURING | backend compilation succeeded | backend |
| `markCaptured` | CAPTURING → SEALED | one capture, many replays — backend's capture succeeded | backend |
| `markDirectGraphBackendCompiled` | COMPILING → SEALED(DIRECT_COMPILED) | backend publishes a compiled artifact dispatched directly every call (no capture) | backend |
| `markBackendReplayHandleSealed` | COMPILING → SEALED(GRAPH_REPLAY) | backend owns a ready replay handle it compiled itself (PJRT/TPU) | backend |
| `markFunctionalReplaySealed` | CAPTURING → SEALED(GRAPH_REPLAY) | functional (non-driver-capture) replay program ready | functional recorder |
| `markZeroKernel` | CAPTURING → SEALED(ZERO_KERNEL_SBS) | capture completed but produced 0 GPU nodes (view/identity/shape ops only) — **terminal** | dispatch loop |
| `markNotFusible` | any BUILDING → SEALED(NOT_FUSIBLE) | no backend can fuse this segment — **terminal**, expected | dispatch loop |
| `markEmulatedSealed` | CAPTURING → SEALED(ZERO_KERNEL_SBS) | data-dependent/control-flow segment cannot publish a static program by design | dispatch loop |
| `markOomDeferred` | CAPTURING → CAPTURING(oomRetryPending) | capture instantiate failed with OOM | backend/dispatch |
| `markOomRetryFiring` | (oomRetryPending) → CAPTURING | retry threshold reached | dispatch loop |
| `markCaptureBailout` | CAPTURING → CAPTURING (self-loop) | another thread holds the capture lock | dispatch loop (concurrency) |
| `markFailed` | any → FAILED | terminal failure, no fallback allowed for this mode | dispatch loop |
| `evictSegmentCapture` | SEALED/REPLAYING → WARMUP | OOM recovery evicts a smaller segment's graph to free GPU memory for a larger one | dispatch loop |
| `invalidateSegmentCaptures` | any → WARMUP | captures stale but plan shapes unchanged (preserves `executeCount_`) | dispatch loop |
| `invalidateForRebuild` | any → WARMUP | full invalidation (shape change) — also resets plan `executeCount_` and frozen-constant detection | dispatch loop |
| `markFunctionalCaptureFailure` | CAPTURING → WARMUP | CPU-stub functional capture `endCapture`/`finalize` failed — retry, not terminal failure | functional recorder |
| `markCaptureErrorRetry` | any → WARMUP (via `invalidateSegmentCaptures`) | CUDA capture failed but context still valid | dispatch loop |

`DspSegmentLifecycle.h:578-581` states the enforced convention explicitly: *"These
exist so that NO call site outside this header writes `compilationFailed`,
`outcome`, or `captureProducedNoKernels` directly."* Every mutation of segment
terminal state is required to go through one of the functions above — this is
already the fail-closed discipline this ADR's model needs; it simply is not yet
extended to cover a backend-declared replay class (§4) or a shared capture
admission check (§6).

A **legacy 6-state mirror**, `GraphSegmentExec::SegmentLifecycleState` (`SLS`:
`NEEDS_WARMUP`/`NEEDS_COMPILE`/`CAPTURE_PENDING`/`OOM_DEFERRED`/`REPLAYING`/`FAILED`),
is written alongside `segPhase` by every function above (tagged `// Legacy sync` at
each call site, e.g. `DspSegmentLifecycle.h:116,130,138,148,170...`). It is pure
redundant state — see §9's delete list.

**Slot level — `SlotPhase`** (`DspGraphTypes.h:482-570`): `GraphNodePhase` +
`isConstant`/`isViewProducer`/`shapeCacheValid`. `seal(constant, viewProducer)`
(:516-526) has a documented asymmetry that is intentional, not a bug: it only ever
*sets* `isViewProducer`, never clears it, because "permute/reshape always produce
views" is a structural property of the op, not an execution-phase property — a
prior regression (cited in the comment) cleared it on `seal(false)` and caused
`refreshStaleViewWrappersInSegment` to skip view slots, leaving dangling pointers
into freed `DataBuffer`s.

**Outcome — `SegmentExecOutcome`** (`DspGraphTypes.h:271-279`), the backend-neutral
"why" that complements `SegmentPhase`'s "where":

```cpp
enum class SegmentExecOutcome : uint8_t {
  PENDING = 0, GRAPH_REPLAY = 1, ZERO_KERNEL_SBS = 2, NOT_FUSIBLE = 3,
  COMPILE_FAILED = 4, OOM_DEFERRED = 5, DIRECT_COMPILED = 6,
};
```

This is confirmed (Inventory A §1.2 below) to already be the landing target for
every backend's replay-class result — no backend produces an outcome outside this
set. `isTerminalOutcome()` (:296-300) marks `ZERO_KERNEL_SBS`/`NOT_FUSIBLE`/
`COMPILE_FAILED` as permanent slot-by-slot.

**Plan-level dispatch arbitration** — `getSegmentReplayMode()`
(`NativeDynamicShapePlan_gpubackend.cpp:209-234`) is the single authoritative
precedence function deciding, per segment, whether to run composite replay,
monolithic replay, direct-compiled dispatch, or slot-by-slot. Precedence (highest
first): frozen-constant skip → `replayForbidden` → composite handles ready (gated on
`hasCompositeHandles()`, :150-186) → monolithic replay handle ready → direct-compiled
backend artifact (e.g. OneDNN/OpenVINO on CPU) → slot-by-slot. This function is
**already** backend-neutral dispatch logic sitting on top of the shared
`SegmentPhase`/`SegmentExecOutcome` pair — it is the closest existing realization of
"one dispatcher reading declared backend capabilities," and §4 proposes extending
its inputs rather than replacing its structure.

### 1.2 The fourth dimension: nine independently-invented replay mechanisms

This is the one dimension `DspGraphTypes.h`'s unification does not cover. Per the
per-backend research (verified first-party, file:line):

| Backend | Replay class (shorthand; §4 maps it to `ReplayClass` + `DriftRecovery`) | Capture/replay object | Staleness detector | Host sync? | Production-wired? |
|---|---|---|---|---|---|
| Triton (CUDA) | `ARG_REFRESH` | indirect arg table + `CudaGraphReplayHandle` | `argTableGeneration`/`capturedArgGeneration` counter (`NativeDynamicShapePlan.h:1356-1376`) | No (event-gated async) | Yes — reference impl |
| CUDA monolithic (NVRTC/PTX/cuBLAS) | `REBUILD` | `CudaGraphReplayHandle` (whole segment) | same generation fields; `NativeDynamicShapePlan_cudagraph.cu:4056-4097` returns MAYBE because "cuBLAS (and other native op)" arguments are immutable after capture, which routes to `rebuildSegmentAfterPreLaunchReplayDrift` (:764-770) rather than a patch | No | Yes |
| CUDA composite (islands+gaps+merged) | `ARG_REFRESH` (islands) / `REBUILD` (merged groups) | per-island + per-merged-group handle, `ReplayScheduleUnit`/`ReplaySchedule` (`NativeDynamicShapePlan.h:1064-1104`) | generation fields + `computeSegmentInputAddrKey`/`dspObservedSlotAddrHash` (`graph/DspVerifyUtils.h`) with a 3-step skip / 64-step periodic recheck (`NativeDynamicShapePlan_gpubackend.cu:2201-2299`) | No | Yes |
| Vulkan | `BYTE_COPY` | recorded `VkCommandBuffer` via `VulkanReplayHandle`/`VulkanSegmentRecorder` | `structureKey` + `uploadedGeneration`/`uploadedWords` (`VulkanSegmentRecorder.cpp:22046-22063`) | No | Yes — `recorderAvailable=true` |
| MLX | `DIRECT` | none — graph rebuilt from lazy MLX arrays every call | n/a (always current by construction) | implicit via MLX eval | Yes — is the real Metal-backed execution path |
| `MetalReplayHandle` | — | ICB-based handle, fully implemented (`MetalReplayHandle.h`, 185 lines) | n/a | n/a | **No — zero production callers** |
| TPU/PJRT | `BACKEND_HANDLE` | `TpuReplayHandle` owning compiled executable | none — input/output buffers created and destroyed every `replay()` call (`TpuReplayHandle.cpp:84-143`) | implicit via PJRT execute | Yes |
| NNAPI | `DIRECT` | none — `ANeuralNetworksExecution` created every call | none | Yes — blocking `ANeuralNetworksEvent_wait` | Yes |
| OpenVINO | `DIRECT` | none — `ov::InferRequest` per island, mutex-serialized | `computeIslandTopologyHash()` | implicit (synchronous infer) | Yes |
| Hexagon (real path) | `DIRECT`/`BACKEND_HANDLE` hybrid | AOT/JIT kernel handle via `HexagonRuntimeManager`, no replay object | `SegmentCacheKey{..., runtimeCompilationAllowed, runtimeArtifactDirectory}` | Yes — blocking `waitForCompletion` | Yes, but bypasses... |
| `HexagonReplayHandle` | — | NPU command-list handle (DMA TCM↔DDR staging), fully implemented | n/a | n/a | **...No — zero production callers** |
| CPU-MLIR | `DIRECT` | none — flat `memref<?xf32>` kernel rebound every call | `matchesLiveBinding()`: `FusedKernelBinding` equality, i.e. layouts plus storage relations (`graph/FusedKernelAbi.h`) | n/a (CPU, synchronous) | Yes |

Two findings stand out for §9/§10:

1. **`MetalReplayHandle` and `HexagonReplayHandle` are dead code.** Both are
   complete, correct-looking implementations of a capture/replay abstraction, and
   both have exactly zero callers from their respective backends' actual execution
   paths (confirmed via tree-wide reference search by two independent agents). MLX
   is the real Metal-backed path; `HexagonRuntimeManager` dispatch is the real
   Hexagon path. Neither uses the replay-handle class built for it.
2. **Six independently-invented staleness detectors solve the same problem**:
   `argTableGeneration` plus the address hash (Triton/CUDA composite),
   `structureKey`/`uploadedGeneration` (Vulkan), `BufferPointerSnapshot`'s
   12-invariant check (CUDA monolithic/composite), `matchesLiveBinding()`
   (CPU-MLIR), `computeIslandTopologyHash()` (OpenVINO) and the Hexagon
   `SegmentCacheKey` all answer "has my binding gone stale since I last validated
   it?" None share a common interface. §4 and §10 Hook A propose collapsing these
   into one.

### 1.3 Fail-closed rules already enforced at the plan/segment boundary

- **`BAD_GRAPH` two-phase contract**: `GraphBackend.h:358-360` — *"`BAD_GRAPH` is
  reserved for rejection before any backend work starts. Once execution begins,
  failures must use another status so the resolver cannot retry a different
  backend after partial execution."* `DspExecutionResult::preExecutionRejection()`
  (`NativeDynamicShapePlan.h:200-204`) = `status==BAD_GRAPH && !executionStarted` is
  the single predicate gating retry-with-a-different-backend.
- **No silent fallback**: `NativeDynamicShapePlan_segments.cpp:1246-1273`.
  - Fallback to `EMULATED_REPLAY` (:1246-1259) is gated strictly on
    `ModeContract.allowsFallback`.
  - When fallback is not allowed (:1261-1273), the path is
    `SegmentLifecycle::markFailed(...)` and a `KERNEL_FAILURE` return, which
    fails closed without throwing.
  - A separate check at :1528-1534 covers compilation-audit coverage gaps. It
    is not gated on `allowsFallback`, and throws via `DSP_THROW_SEG`: *"silent
    fallback is not permitted"* (:1533).
- **No silent slot-by-slot stall**: `advancePlanPhase()`
  (`NativeDynamicShapePlan.cpp:5334-5494`) throws via `REQUIRE_TRUE`
  (:5393-5407) once `postFreezeExecCount >= 10` without reaching REPLAYING. The
  check is gated on `!ModeContract.allowsPhaseStall`, not on `allowsFallback`.
  Its message (:5400): *"Silent slot-by-slot fallback is banned."*
  `demotePlanPhase()` (`:5496-5502`) **unconditionally throws** — plan-phase
  demotion is treated as a bug, never a quiet recovery path.
- **Mode-local correctness contract**: `ModeContract::forMode(int)`
  (`ModeContract.h:64-212`) is a 14-field, per-`GraphExecutionMode` struct read at
  every decision point that would otherwise need backend-name branching. Only
  `SLOT_BY_SLOT`, `AUTO`, `ARM_HYBRID`, `EMULATED_REPLAY`, `PORTABLE_REPLAY`,
  `SHAPE_INFERENCE_ONLY`, and the deprecated-`TVM` default case set
  `allowsFallback=true`; every graph-capturing mode (`CUDA_GRAPHS`, `TRITON`,
  `NVRTC_JIT`/`PTX_JIT`, `VULKAN`, `LEVELZERO`/`METAL`) leaves it `false` by
  omission — the struct structurally enforces "no fallback for capturing modes"
  without any `if (mode == ...)` branch anywhere else in the codebase needing to
  know this rule.

## 2. Inventory B — array/buffer/memory ownership concepts

### 2.1 Coherence — prepare/register is the only sanctioned path

`NDArray::prepareSpecialUse`/`registerSpecialUse` (`array/NDArray.h:424-427`;
the `Primary` pair is at :429-432) are implemented for CUDA at
`array/cuda/NDArray_core.cu:130-153`. They are the project's only sanctioned path
for op-code coherence: helpers do not call raw `syncToDevice()`/`syncToHost()`/
`tick*()`. That rule is a project convention, not a code comment. An earlier
draft of this ADR quoted it as a comment, but no such comment exists in
`libnd4j/include` (verified 2026-10-11). A tree grep of
`helpers/cuda/` on 2026-10-11 (excluding comments and the diagnostic string at
`autoregressive_decode.cu:3789`) finds **24 raw coherence calls in 10 files**,
all inside helper bodies:

| File | Lines | Calls |
|---|---|---|
| `diag.cu` | 154, 182 | `syncToDevice` ×2 |
| `axis.cu` | 42, 43 | `tickReadDevice`, `syncToHost` |
| `compare_elem.cu` | 137, 146 | `tickWriteDevice`, `syncToDevice` |
| `image_resize_v2.cu` | 87, 89, 138-141 | `syncToHost` ×2, `tickWriteHost` ×2, `syncToDevice` ×2 |
| `matrix_diag_part.cu` | 93, 95 | `syncToDevice` ×2 |
| `ismax.cu` | 47 | `syncToDevice` |
| `confusion.cu` | 97 | `syncToDevice` |
| `nth_element.cu` | 116 | `tickWriteDevice` |
| `hashcode.cu` | 77 | `syncToDevice` |
| `checkpoint_offload.cu` | 71, 108-109, 131, 157-158 | `syncToDevice`, `syncToHost`, `tick{Write,Read}{Host,Device}` ×4 |

Two subsets need different handling:

- `checkpoint_offload.cu`'s six calls belong to an op whose purpose *is* moving
  data between host and device. It issues its own async copy and then records
  actuality with `tick*`. Whether that bookkeeping should move into a DataBuffer
  async-copy primitive is a Hook H design choice, not a straight
  prepare/register substitution.
- `matrix_diag_part.cu:93` is a latent bug as well as a violation: it tests
  `output->isActualOnDeviceSide()` but syncs `input`, and line 95 repeats the
  `input` sync. The output is fully written by the kernel, so neither line is
  needed once the helper uses prepare/register.

A fix already exists as a template for the rest: `BarnesHutTsne.cu:164`'s comment
records that a prior author replaced a raw `syncToHost()` with register-based
tracking (and `reverse.cu:250` notes the same for a stream-scoped D2H). The same
move is pending for the remaining sites (§10 Hook H).

#### 2.1.1 An eager custom op's output write side is the op's own registration (2026-11-14)

**Problem.** CUDA eager execution set every output's device side as written after
the op ran, whatever the op had recorded. This happened twice:
`execCustomOp2` (`legacy/cuda/NativeOps_customOp.cu`) called `tickWriteDevice()` on
each output, and `CudaExecutioner` repeated it on the Java side. That overwrote the
registration of an op whose output is written on the host:
- `legacy_shuffle` writes through `registerPrimaryUse`;
- `checkpoint_offload_d2h` records its async D2H copy with `tickWriteHost`.

After the late device tick, the next reader saw a device side "newer" than the host
bytes the op had produced, and read stale device memory. A Java-side
`CustomOp.outputsWrittenOnHost()` hook exempted `CheckpointOffloadD2H` by name. That
was a per-op list of exceptions to a rule that was wrong for every host-writing op.

**Decision.** Whether an output was written, and on which side, is recorded by the op
itself through prepare/register (§2.1). A write registration sets
`DataBuffer::_write{Primary,Special}` to the buffer's next counter value, so it always
changes `lastWriteTick()`. `execCustomOp2` reads `lastWriteTick()` for each output
buffer before `op->execute`:
- If the tick changed, the op registered its own write, and that registration stands.
- If the tick did not change, the op wrote without registering (the legacy kernels
  that write through `specialBuffer()` directly). Only those outputs get the device
  write tick.
- An output buffer first bound during execution keeps a host-only write as host-side.

The Java executioner no longer ticks: it only re-actualizes each output's pointer and
indexer. `CustomOp.outputsWrittenOnHost()` and its `DynamicCustomOp` override are
removed. The inputs' `tickReadDevice` is unchanged.

**Tests.** `MiscRowsStrictLaneParityTest` (`legacy_shuffle` scenarios),
`CheckpointOffloadHostReadTest` and `TestCheckpointOffload` on CUDA. These are queued
with the 2026-11-14 CUDA build and are not yet a passing record.

### 2.2 Ownership enum and pointer-stability contract (the CUDA reference case)

`BufferOwnership` (`graph/SlotBufferOwnership.h:39-46`):

```cpp
enum class BufferOwnership : uint8_t {
  UNSET = 0, SLOT_OWNED, VIEW_OF_SLOT, VIEW_OF_WEIGHT, WEIGHT, WORKSPACE,
};
```

`SlotBufferInfo` (:53-126) carries `ownership`, `parentSlotIdx`, `deviceId`, a weak
`dataBuffer` ref, and `viewRefCount`; `canFree()` requires `SLOT_OWNED`,
`canFreeNow()` additionally requires `viewRefCount==0`, `isProtected()` is true for
`WEIGHT`/`VIEW_OF_WEIGHT`.

`BufferPointerSnapshot` (:228-340), captured once at `SHAPES_FROZEN` and checked on
every `REPLAYING` execute, enforces 12 named invariants (pointer identity,
`DataBuffer` identity, host address, device-side shape-info pointer, NDArray
wrapper identity, offset, length, actuality-flag bits, "not closed," "not newly
null," device ID, memory ordering) — `validate()` throws on any violation, by
design, with no slot-by-slot recovery path. `validateLifecycleForPhase()`
(:349-361) escalates strictness by phase exactly as needed for a unified model:
`SLOT_BY_SLOT` checks ownership consistency only; `SHAPES_FROZEN` adds "no closed
`DataBuffer`s in live slots"; `REPLAYING` adds the full pointer-match/replay-handle/
capture-buffer-drift check.

`SlotLivenessData`/`DspBufferColorMap` (`graph/DspBufferColorMap.h`) implement
register-allocation-style buffer sharing on top of the ownership model: `compute()`
excludes views, view parents, requested outputs, and non-`SLOT_OWNED` slots from
coloring by construction (views, view parents and requested outputs at :83-87; the
non-`SLOT_OWNED` exclusion is documented at :105-106 and enforced at
`impl/DspBufferColorMap.cpp:369`); live ranges are extended to cover every
`VIEW_OF_SLOT` child before any overlap check runs.

### 2.3 Structural divergence — backends that cannot be pointer-stable

Four backends have buffer lifetimes fundamentally incompatible with
`BufferPointerSnapshot`'s pointer-identity contract:

- **MLX** (`graph/cpu/MlxGraphBackend.cpp:272-277`, exact comment): *"an MLX array
  copies its source buffer when constructed, so a graph built at compile time
  would replay compile-time data"* — there is no persistent device-buffer aliasing
  across executions at all; the graph is rebuilt from current inputs every call.
- **PJRT/TPU** (`graph/tpu/TpuReplayHandle.h:36-42`): *"NDArray bindings are
  borrowed only for the duration of segment execution; every replay uploads exact
  boundary inputs, executes PJRT, downloads exact boundary outputs, and destroys
  transient PJRT buffers and completion events."*
- **NNAPI** (`graph/cpu/NnapiGraphBackend.cpp:1988-1995`): non-contiguous inputs are
  `dup('c')`'d into owned temporaries before binding by raw host pointer; no device
  buffer handle survives a call.
- **Hexagon** (`graph/hexagon/HexagonReplayHandle.h:46-48`, doc comment, describing
  the *unwired* handle's intended model — the real path bypasses it entirely):
  explicit DMA-staged transfers between host-visible DDR allocations and NPU-local
  TCM staging buffers; ownership is split and bridged by explicit copy, not
  aliasing.

None of these four is a bug — each is the correct ownership model for its backend.
The gap is that today nothing *declares* this; `BufferPointerSnapshot`'s 12-invariant
check is simply never reached for these backends' code paths, by omission rather
than by an explicit, queryable capability. §4 proposes making this declared.

### 2.4 Device failover — confirmed correct, no violation

`CudaMemoryPool.cu:1311-1468`'s `collectFailoverCandidates`/`sortFailoverCandidates`
collect **all** devices (peer and non-peer) into one candidate list, sorted
peer-first-then-free-memory-descending (:1358-1359), using
`cudaMallocAsync`/`cudaMalloc` for peer devices and `cudaMallocManaged` with
explicit `cudaMemAdviseSetPreferredLocation`/`cudaMemAdviseSetAccessedBy` plus a
consumer-stream (not default-stream) `cudaMemPrefetchAsync` for non-peer devices
(:1431-1445). This is the reference-correct implementation of the AGENTS.md rule
banning non-peer exclusion — cited here because the unified ownership model (§4)
must preserve this exact failover shape rather than re-deriving it.

### 2.5 Capture arenas, leases, and thread-exit discipline

- **Capture-constant arena: retired 2026-11-17** (was `CudaMemoryPool.h:624-654`). It had no
  allocator (`allocateFromCaptureArena` had no callers), so it only held 64MB of idle device
  memory per device. Constants replicated during capture come from the capture workspace
  (`CudaMemoryPool::allocate` bump allocation); persistent buffers come from `allocateDirect`
  on a dedicated non-capturing stream. See ADR-0089 section 9.
- **`CaptureBufferRegistry`** (`graph/gpu/CaptureBufferRegistry.h:40-77`): thin
  per-segment scratch tracker; all actual allocation routes through
  `CudaMemoryPool` — this registry owns bookkeeping only, not memory.
- **Workspace leases** (D8, ADR-0135 §21; impl `memory/cuda/BackingLeases.h/.cu`):
  generation-counted leases (`BackingKind{DEVICE, PINNED_HOST}`), ordered purely via
  CUDA events per generation — *"No host sync; reuse is ordered purely via CUDA
  events."*
- **Thread-exit discipline** — `helpers/cuda/ThreadCudaHandleRetirement.h:20-48`
  documents a confirmed-via-gdb hang: a `thread_local` destructor calling a CUDA
  API during TLS teardown can deadlock against libcuda's own later pthread-key
  destructor. The fix is structural: `retireEvent`/`retireStream`/
  `retirePinnedHostPointer` are plain-mutex-plus-vector operations with zero CUDA
  calls, safe during thread exit; actual `cudaEventDestroy`/`cudaStreamDestroy`
  happens later via `drainRetiredThreadCudaHandles()`, called only from a
  short, explicit allow-list of guaranteed-live call sites
  (`DataBuffer::tryOrderOn()`, `NativeDynamicShapePlan` cross-device relay,
  `PinnedUploadRing::stage()`) and explicitly forbidden from
  `CudaMemoryPool::orderStreamAfter()`/`free()` (self-deadlock risk on
  `directAllocMutex_`). Capture-safety is gated on the two capture predicates in
  `DebugHelper`: `streamIsBeingCaptured` (ground truth on one stream) for sync, query and D2H legality, and
  `inCaptureRegion` for capture-workspace ownership and deferred frees.

### 2.6 Java-side poisoning — a confirmed asymmetry

`INDArray.setCloseable(false)` poisons the **shape-info** `DataBuffer` via
`shapeBuffer.setConstant(true)` (`BaseNDArray.java:6762-6778`). `setCloseable(true)`
does **not** symmetrically call `setConstant(false)` on that same shape buffer —
unpoisoning is left to callers (`ArrayCacheMemoryMgr.java:270-276`'s
"marked constant is a poisoned intermediate. Force-close it." pattern, and
`ModelOptQwenImporter.java:316-318`'s explicit three-step
`setConstant(false); setCloseable(true); close();`). This is flagged, not fixed,
in §12 Open Question 1 — the evidence shows two independent call sites already
depending on manual unpoisoning, and it is not derivable from the code alone
whether symmetry is desired.

### 2.7 Thread safety of the plan cache

`NativePlanCache::Key` (`NativePlanCache.h:79` for `threadId`, full struct
`outputSetHash`/`phCount`/`graphExecutionMode`/`threadId`/`planContentHash`) is
simultaneously **content-addressed and per-thread-keyed** — two plans with
identical structure on different threads are different cache entries by
construction. Pin/unpin (`retainPlan`/`unpinPlan`) and
`evictIfOverBudgetLocked` skip pinned plans. `DspConcurrentPlanSharingTest`
(`#testOutputBufferIsolation`, line 995) is the exact method named in AGENTS.md's
mandatory regression gate.

## 3. Inventory C — sharing matrix

"Shared" = one canonical type/function used directly. "Reimplemented" = a
backend-local equivalent exists but does not reuse the canonical type. "Missing" =
no equivalent exists for that backend at all (by design, per §2.3, or by omission).

| Concept | CPU-MLIR | CUDA mono | CUDA composite (Triton) | Vulkan | MLX | PJRT | NNAPI | OpenVINO | Hexagon |
|---|---|---|---|---|---|---|---|---|---|
| `GraphNodePhase`/`SegmentPhase`/`PlanLifecycle` | Shared | Shared | Shared | Shared | Shared | Shared | Shared | Shared | Shared |
| `SegmentExecOutcome` | Shared | Shared | Shared | Shared | Shared | Shared | Shared | Shared | Shared |
| `GraphBackendPlanningPolicy`/`ModeContract` | Shared | Shared | Shared | Shared | Shared | Shared | Shared | Shared | Shared |
| Capture/island boundary pass (`IslandCapturePolicy`, stage 1 per §4) | Missing | Reimplemented (boundaries from compile success, `buildCompositeReplaySchedule`, `_gpubackend.cu:1801-1908`; stage-2 merging at :5352-~5910 is a separate, CUDA-only concern) | Reimplemented (same file) | Missing | Missing (profile defined, unwired) | n/a (no islands) | n/a | n/a | n/a |
| Staleness/binding-refresh detector | Shared with Hexagon (`FusedKernelBinding`) | Reimplemented (generation+addr-hash) | Reimplemented (generation+addr-hash) | Reimplemented (`structureKey`) | n/a (always rebuilt) | n/a (always transient) | Missing (no detector — rebuild always) | Reimplemented (`computeIslandTopologyHash`) | Shared with CPU-MLIR (`FusedKernelBinding` per `SegmentCacheKey` domain) |
| `BufferOwnership`/`SlotBufferInfo` | Shared | Shared | Shared | Shared | N/A (§2.3) | N/A (§2.3) | N/A (§2.3) | Shared (host-tensor zero-copy still slot-indexed) | N/A (§2.3) |
| `BufferPointerSnapshot` 12-invariant check | Shared | Shared | Shared | Shared | N/A | N/A | N/A | Partially (no persistent device graph) | N/A |
| Replay-handle abstraction | n/a (none needed) | Shared (`CudaGraphReplayHandle`) | Shared | Shared (`VulkanReplayHandle`) | **Dead** (`MetalReplayHandle`, zero callers) | Shared (`TpuReplayHandle`) | Missing | Missing (`ov::InferRequest` substitutes) | **Dead** (`HexagonReplayHandle`, zero callers) |
| Thread-exit retirement discipline | n/a | Shared | Shared | Not yet audited (open question §12.5) | n/a | n/a | n/a | n/a | n/a |
| Capture-contention bailout (`markCaptureBailout`) | n/a | Shared | Shared | Not confirmed (open question §12.5) | n/a | n/a | n/a | n/a | n/a |
| Non-peer-inclusive device failover | n/a | Shared | Shared | Shared (`DeviceFailoverPolicy`, per ADR-0111) | n/a | n/a | n/a | n/a | n/a |

The matrix's "Reimplemented" column for staleness detection is the clearest
quantified case for unification: six cells and five distinct mechanisms (the two
CUDA cells share one). Adding `BufferPointerSnapshot`, which runs alongside the
CUDA generation check, gives the six detectors of §1.2, all solving one problem.

## 4. The model, part 1 — one plan lifecycle state machine

**Decision**: `GraphNodePhase` + the three existing structs
(`PlanLifecycle`/`SegmentPhase`/`SlotPhase`) **are** the one shared machine; this
ADR does not propose replacing them. What this ADR adds is the missing fourth
dimension — a backend's capture/replay behavior must be expressed as *declared
capabilities read by the existing machine*, never as a parallel state machine.

Concretely, extend the existing backend-declaration surface
(`GraphBackendPlanningPolicy`, `GraphBackend.h:107-145`) with declared defaults
for three axes.

**One `ReplayClass` definition (reconciled with ADR-0137, 2026-10-11).**
ADR-0137 §1.5/§1.7 already defines `ReplayClass` in
`graph/lowering/TargetInfo.h` as `{DIRECT_COMPILED, GRAPH_REPLAY,
BACKEND_REPLAY_HANDLE, NATIVE_GAP}`, carried per `Unit`. It also names
`ARG_REFRESH` → `BYTE_COPY` → `REBUILD` as a drift-recovery sub-protocol
*within* `GRAPH_REPLAY`. An earlier draft of this section defined a second,
five-value `ReplayClass` that merged the two axes. That would have put two
enums with the same name in the tree, so this ADR now uses ADR-0137's
`ReplayClass` as-is and gives the sub-protocol its own enum, declared in the
same header:

```cpp
// graph/lowering/TargetInfo.h — next to ADR-0137's ReplayClass
enum class DriftRecovery : uint8_t {
  NONE = 0,         // ReplayClass != GRAPH_REPLAY: the next call already sees current state
  ARG_REFRESH = 1,  // persistent artifact; refresh via indirect pointer table
  BYTE_COPY = 2,    // persistent artifact; refresh via re-upload of changed bytes
  REBUILD = 3,      // persistent artifact; staleness forces full recapture
};

enum class BufferResidencyClass : uint8_t {
  POINTER_STABLE = 0,       // subject to the full BufferPointerSnapshot contract
  TRANSIENT_PER_REPLAY = 1, // buffers created/destroyed every replay (PJRT)
  COPY_ON_CONSTRUCT = 2,    // backend's array type copies on construction (MLX)
  HOST_STAGED = 3,          // explicit host<->device/NPU staging (NNAPI, Hexagon)
};

struct GraphBackendPlanningPolicy {
  // ... existing fields unchanged ...
  ReplayClass defaultReplayClass = ReplayClass::DIRECT_COMPILED;
  DriftRecovery defaultDriftRecovery = DriftRecovery::NONE;
  BufferResidencyClass residencyClass = BufferResidencyClass::POINTER_STABLE;
};
```

The shorthand in §1.2's "Replay class" column maps as follows:

| §1.2 shorthand | `ReplayClass` | `DriftRecovery` |
|---|---|---|
| `DIRECT` | `DIRECT_COMPILED` | `NONE` |
| `ARG_REFRESH` | `GRAPH_REPLAY` | `ARG_REFRESH` |
| `BYTE_COPY` | `GRAPH_REPLAY` | `BYTE_COPY` |
| `REBUILD` | `GRAPH_REPLAY` | `REBUILD` |
| `BACKEND_HANDLE` | `BACKEND_REPLAY_HANDLE` | `NONE` |

Two rules keep this to one definition:

- **The policy fields are defaults; the `Unit` carries the resolved value.**
  CUDA composite already mixes rungs inside one plan: islands are
  `ARG_REFRESH`, merged groups are `REBUILD` (§1.2). A single per-backend field
  could not express that. ADR-0137's `Unit` therefore gains a `DriftRecovery`
  field next to its `ReplayClass`, initialized from the backend default and
  overridden per unit by the partitioner.
- **One declaration site per backend.** ADR-0137's build-time `TargetInfo`
  and the runtime `GraphBackendPlanningPolicy` both read the same per-backend
  constant. ADR-0137 I14's generated-vs-live diff leg asserts they agree.
  `BufferResidencyClass` is runtime-only, because no legalization decision
  depends on it.

With these declared, two things that are currently either implicit or re-derived
per backend become mechanical:

1. `BufferPointerSnapshot::validate()` is invoked by the shared dispatch loop
   **only** when the segment's resolved backend declares
   `residencyClass == POINTER_STABLE`. Backends declaring
   `TRANSIENT_PER_REPLAY`/`COPY_ON_CONSTRUCT`/`HOST_STAGED` are explicitly exempt —
   not by omission (today's state) but by a queryable, auditable capability.
2. The "nothing captured without a registered refresh" invariant (see §6) can be
   enforced once, generically, inside `SegmentPhase::seal()`/`sealNonCapture()`,
   parameterized by the unit's `DriftRecovery`, instead of separate per-backend
   checks.

**Island partitioning is two stages, and only the first is shared (corrected
2026-10-11).** An earlier draft said `IslandCapturePolicy::partition()` could
replace CUDA composite's merge-group logic. That is wrong. `partition()`
(class at `graph/IslandCapturePolicy.h:197`, impl at
`graph/impl/IslandCapturePolicy.cpp:72-137`) only draws island boundaries, and
does no merging. CUDA composite does two different things today:

1. **Boundaries** — `buildCompositeReplaySchedule`
   (`NativeDynamicShapePlan_gpubackend.cu:1801-1908`) takes island boundaries
   from `TritonGraphBackend::getGapSlots`, i.e. from which slots compiled.
   `partition()` instead uses `isCapturable`, its profile's exclusions
   (attention, host-callback, dynamic-index) and `maxIslandNodes`.
2. **Merging** — during capture (`:5352-~5910`, `mergedGroupId` assigned at
   5665, 5783-5790 and 5850), CUDA merges adjacent islands *through* gaps that
   pass `isGapRangeCaptureSafe` (`:1693`) plus alias-safety and cast-cache
   checks.

The model therefore makes `partition()` the shared **stage-1 boundary pass**
for every `usesGraphCapture` backend. It is backend-neutral: it inspects only
`opTraits_` and `ident.opName`, with no CUDA/HIP headers. Its profiles
(`forCuda()`/`forRocm()`/`forMetal()`) are the per-backend declared-capability
shape this model wants. Stage 2 stays backend-owned and must satisfy the §6
invariant; CUDA's gap-merging is the only implementation today.

For CUDA, wiring stage 1 means intersecting the two boundary sources: a unit is
capturable only if it compiled *and* `partition()` says capture. That can change
which slots get captured, so it is a decode hot-path change and needs the full
250-token benchmark gate. For Vulkan and Metal, which have no partitioner wired
today (zero production callers, §1.2, §3), stage 1 is new capability.

One prerequisite: `IslandCapturePolicyTests.cpp` (`tests_cpu/layers_tests`,
about 14 calls at :317-556) copies the implementation inline at :132-188
instead of linking `impl/IslandCapturePolicy.cpp`. Its tests therefore do not
exercise production code. Hook B must first switch the test to the real
implementation.

**Fail-closed rules carried forward unchanged** (§1.3): the `BAD_GRAPH`
pre-execution-only retry gate, `ModeContract.allowsFallback`-gated (never ad hoc)
fallback, the banned silent multi-execution stall in `advancePlanPhase()`, and
`demotePlanPhase()`'s unconditional throw. This model adds no new fallback path and
removes none of these.

## 5. The model, part 2 — one array/buffer ownership and coherence model

**Decision**: `BufferOwnership`/`SlotBufferInfo` (§2.2) remains the canonical
ownership enum for all backends whose `BufferResidencyClass` is `POINTER_STABLE`.
For the other three residency classes, ownership is simpler by construction (no
aliasing survives a call boundary), so the model does not need new ownership
*states* for them — only the one new residency-class declaration from §4, which
tells the shared dispatch loop which invariants apply.

**Aliasing/view rule, stated once, centrally**: `VIEW_OF_SLOT` and `VIEW_OF_WEIGHT`
buffers are never colored, never independently freed, and their parent's live
range is always extended to cover every view child's live range. This rule
currently exists correctly in `SlotBufferOwnership.h`/`DspBufferColorMap.h`, and
*also* recurs independently, re-derived, in ADR-0051 (NDArray-view-never-frees),
ADR-0065/0060 (failover ownership regimes), and ADR-0094 (liveness coloring). This
ADR states it once, here, as the single authoritative version; the other ADRs'
restatements should be read as consequences of this rule, not independent sources
of truth (see §11).

**Object lifetime and address freezing are distinct obligations.** Releasing a
plan's frozen-address pin permits storage migration after its replay handles are
retired; it does not permit deleting a `DataBuffer` still used by teardown.

- A teardown consumer acquires object-lifetime retention while its existing
  tracked pin still proves the object alive, and retains it through migration
  and all subsequent dereferences, including exceptional exits.
- Owner release and the final frozen/lifetime reference drain share the existing
  buffer mutex. Storage release and object destruction happen outside that
  mutex, after both reference classes drain. A pre-drain owner-release snapshot
  alone cannot protect a concurrent close.
- Deferred owner notification retains object lifetime until registry publication
  completes, preventing a delayed address-only notification from marking an
  allocator-reused successor as released.
- Lifetime retention does not freeze addresses, change array ownership classes,
  or add replay-time synchronization. Another live plan's frozen-address pins
  continue to prohibit migration.
- The Phase 0 fixture is `DspSlotLifecycleAuditTest`'s owner-release cases after
  one warmup and frozen replay, plus owner close racing completed-generation
  cache/session teardown. The implementation and this expanded race fixture
  require current CPU/CUDA validation; earlier deterministic-only passes are
  not race qualification.

**Coherence is prepare/register, exclusively.** The 24 raw calls in 10 helper
files (§2.1)
are not corrected by this ADR (that is implementation work, §10 Hook H), but the
rule itself — "no helper calls `syncToDevice`/`syncToHost`/`tickReadDevice`/
`tickWriteDevice` directly; everything routes through
`NDArray::prepareSpecialUse`/`registerSpecialUse`" — is adopted here as the one
coherence contract for every backend, including the three non-pointer-stable ones:
even a `COPY_ON_CONSTRUCT` backend's copy-in/copy-out boundary should be expressed
as a `prepareSpecialUse`/`registerSpecialUse` pair around the copy, not a bespoke
sync call, so that diagnostics and the DeallocatorService see one coherence
vocabulary regardless of backend.

**The `BindingTable` concept.** The task that produced this ADR explicitly calls
for a single runtime binding surface. The model proposes it as the generalization
of the six staleness detectors found in §1.2/§3: every backend, instead of
inventing its own "has this binding gone stale" check, supplies one cheap
structural-identity fingerprint (shape + stride + dtype + address-class) through a
single interface. The `BindingTable` is the one place — per plan, per
segment — that holds the last-validated fingerprint for every slot and external
input, and the one place that decides "refresh" vs. "rebuild" vs. "no action."
It reads the unit's `DriftRecovery` (§4) to know which action a staleness
detection implies: `ARG_REFRESH` → rewrite the indirect table; `BYTE_COPY` →
re-upload changed words; `REBUILD` → full recapture; `NONE` (`ReplayClass`
`DIRECT_COMPILED`/`BACKEND_REPLAY_HANDLE`) → no action, because the next call
already reflects current state. Concretely, `argTableGeneration`/
`capturedArgGeneration` (Triton), `structureKey`/`uploadedGeneration` (Vulkan), and
`BufferPointerSnapshot`'s pointer-identity fields (CUDA monolithic/composite)
become three instances of the *same* fingerprint-and-compare primitive. The
remaining backends either declare `DriftRecovery::NONE` or keep their cheaper
structural check (`matchesLiveBinding()`, `computeIslandTopologyHash()`) as a
`BindingTable`-registered fingerprint function rather than a bespoke call site.

**`BindingTable` shape (fixed here so ADR-0138 P5.1 can schedule).** It is one
type, not per-backend specializations. Backends differ only in the fingerprint
function they register, plus the `DriftRecovery` they declare. Exact method
signatures belong to the implementing increment (ADR-0138 P5.1, Hook A), within
these rules:

- **Two consult points.** The `BindingTable` is consulted at the
  `CAPTURING → SEALED` transition (the §6 precondition) and before every replay
  step. It is never consulted during capture itself.
- **Fold the existing Triton check, don't wrap it.** The per-replay query
  answers "refresh, rebuild or nothing" in one call. Triton's
  `needsArgRefresh()` becomes the `ARG_REFRESH` instance of that answer.
- **Phase 0 D8 workspace leases are a fingerprint input, not a second query.**
  D8 is implemented as `BufferOwnership::WORKSPACE` plus a generation-counted
  backing lease (`memory/cuda/BackingLeases.h:61`, `BackingKind{DEVICE,
  PINNED_HOST}`). There is no `WORKSPACE_BORROWED` enum value in the tree, and
  this ADR does not add one. A slot whose backing lease is outstanding reports
  "not current" through the same fingerprint compare. Callers cannot forget a
  lease check, because no separate lease query exists.

**Semantic input roles and callee effects are separate binding contracts.** The
op definition declares whether a caller input may be mutated. A backend recipe
also declares which ABI operands its library or kernel clobbers. Layout, dtype
and address compatibility alone never authorize borrowing a read-only input as
mutable callee storage.

- S2 must plan owned scratch when the callee writes a semantically read-only
  input; R1 initializes it before each invocation. A stable source generation is
  not permission to reuse scratch contents that the preceding call destroyed.
- Scratch belongs to the plan instance, not the shared definition or artifact.
  Existing stream-ordered allocation, leases and capture lifetime rules apply;
  this introduces no allocator or host synchronization mechanism.
- Output publication follows formal output identity, including backend
  transposition/permutation, rather than local temporary positions or a layout
  flag associated with a different output.
- The Phase 0 cuSolver SVD input-alias defect is the concrete fixture: the library
  destroys A even when singular vectors are not requested. The helper now uses
  owned input copies; the added `NdArrayMmulSvdTest#testSvdPreservesInput` and
  `#testSvdMixedOutputOrders` are required binding-contract gates. The CUDA full
  class passed 180/0/0/0 in proc-957, including 64 individually named input-ownership
  cases (milestone `ef6b31d4`); this verifies the Phase 0 fixture, not implementation
  of the proposed shared binder. A caller-side `dup()` is not the fix and must not
  be required to satisfy the op's read-only contract.

**Frozen constants and external inputs** continue to be expressed exactly as today:
`SlotPhase.isConstant` (FROZEN_CONSTANT) plus `ModeContract.skipFrozenConstsDuringCapture`
for the capturing modes that need to exclude them from the captured graph. No
change proposed.

## 6. The named invariant: nothing captured without a registered refresh

Stated as a property of the model (not a new mechanism): **a segment may transition
`BuildSubPhase::CAPTURING → GraphNodePhase::SEALED` only if every address baked into
the resulting artifact is either (a) declared immutable for the plan's lifetime
(`BufferOwnership::WEIGHT` or `SlotPhase.isConstant`), or (b) registered in the
`BindingTable` with `DriftRecovery != NONE`, meaning a refresh mechanism exists and
will run before every future replay. A `WORKSPACE` slot whose D8 backing lease
is outstanding satisfies neither condition and is rejected at admission.**

This generalizes ADR-0136 §C.5 ("gap-never-captured-without-refresh") from "gap ops
specifically" to "any baked address, in any backend's captured artifact." It is
already enforced, correctly but separately, by: Triton's `SINGLE_RESOLUTION_VIOLATION`
throw when more than one cache entry shares a segment+shapeKey
(`TritonGraphBackend_kernel.cu:~1621-1646`); Vulkan's structureKey-mismatch-forces-
recapture path; and CUDA composite's `mergedAddressValidationRequired`, which forces
the full (non-skippable) address check whenever any merged graph exists specifically
because *"merged CUDA graphs would crash on drift anyway (baked-in addresses)"*
(`_gpubackend.cu` comment, §1.2 inventory). The model's contribution is to state this
once, as a precondition checked inside `SegmentPhase::seal()`/`sealNonCapture()`
themselves (§10 Hook E) rather than as three independently-discovered,
independently-enforced special cases that happen to agree.

## 7. The model, part 3 — thread-safety and concurrency

**Plan sharing across threads**: `NativePlanCache::Key` is thread-keyed as well as
content-addressed (§2.7) — two threads never share one compiled plan instance, by
construction, even for structurally identical graphs. This is the existing,
correct answer to "can plan compilation race across threads"; the model adopts it
unchanged.

**Per-segment capture contention**: `markCaptureBailout` (§1.1 table) is the
existing, correct answer to "what happens when two threads try to capture the same
segment" for CUDA graph capture: the losing thread self-loops `CAPTURE_PENDING →
CAPTURE_PENDING`, releases its tentative replay handle, and decrements
`executionCount` so the next call re-attempts. The model adopts this as the
canonical pattern every `usesGraphCapture` backend's capture path must implement.
Whether Vulkan and Triton already have an equivalent (via a different mutex/lock
discipline) or have a latent race that routing them through one shared capture
admission point (§4, §6) would newly expose is **not resolved by this research** —
see §12 Open Question 5.

**Thread-exit discipline**: `ThreadCudaHandleRetirement`'s rule (§2.5) — never call
a backend API from a `thread_local` destructor; retire into a plain-mutex list,
drain only from guaranteed-live call sites — is adopted as the canonical pattern
for *any* backend whose native handles are thread-affine. Today only CUDA needs it;
if Vulkan command pools, NNAPI compilations, or any future backend ever acquire a
thread-affine native handle with a non-trivial destructor, this is the template to
reuse rather than reinvent.

The template is canonical, but its coverage within CUDA is not yet complete.
`ThreadCudaHandleRetirement` covers events, streams and pinned-host pointers.
`ContextBuffers::release()` (`execution/cuda/ContextBuffers.cu:104-187`; hazard
comment at `LaunchContext.cu:46-59`) still makes CUDA calls on its release path:
`cudaGetDevice`, `cudaSetDevice`, `CudaMemoryPool::free` and `cudaFreeHost`.

On 2026-10-11, Phase 0 recorded a thread-exit hang in
`CudaDataBufferCopyTest#asyncCopyFromViewSurvivesSourceOwnerClose`:
- the exited thread was blocked in libcuda's pthread-key destructor;
- a libcuda worker, a sibling `cudaSetDevice` and VM-exit teardown all
  contended on the same libcuda lock.

That is the hang class §2.5 describes. Its root cause is still under
investigation, and this ADR does not pre-judge it. Whatever the fix, it
lands as part of this discipline, not as a separate mechanism.

## 8. The model, part 4 — mapping existing types onto the model

**Canonical — promote to cross-backend authority, no further duplication:**

- `GraphNodePhase`, `BuildSubPhase`, `SegmentPhase`, `SlotPhase`, `PlanLifecycle`
  (`DspGraphTypes.h`) — the lifecycle model (§4).
- `SegmentExecOutcome` — the backend-neutral outcome enum (§4).
- `GraphBackend`, `GraphBackendPlanningPolicy`, `GraphBackendExecutionPolicy`,
  `GraphBackendCompilationReadiness`, `ModeContract` (`GraphBackend.h`,
  `ModeContract.h`) — the backend-declaration surface, extended per §4 with
  default `ReplayClass` (ADR-0137's enum), `DriftRecovery`, and
  `BufferResidencyClass`.
- `BufferOwnership`, `SlotBufferInfo`, `BufferPointerSnapshot`,
  `validateLifecycleForPhase()` (`SlotBufferOwnership.h`) — the ownership and
  pointer-stability model (§5), now explicitly scoped to `POINTER_STABLE` backends.
- `SlotLivenessData`, `DspBufferColorMap` (`DspBufferColorMap.h`) — the
  buffer-coloring/sharing model (§5).
- `NativePlanCache::Key` (with `threadId`) — the plan-cache identity model (§7).
- `ThreadCudaHandleRetirement` — the thread-exit discipline template (§7).
- `IslandCapturePolicy`/`IslandCaptureProfile` — promoted from "designed, zero
  callers" to the shared stage-1 island-boundary pass (§4), wired into every
  `usesGraphCapture` backend's `CAPTURING` sub-phase handling. Stage-2 merging
  stays backend-owned.
- `getSegmentReplayMode()` — the existing backend-neutral dispatch-arbitration
  function; extended (not replaced) to also read `ReplayClass`/`DriftRecovery`/
  `BufferResidencyClass`.

**Delete after migration — superseded, currently kept only for compatibility:**

- `GraphSegmentExec::SegmentLifecycleState` (the 6-state `SLS` enum) and every
  `// Legacy sync` mirror write in `DspSegmentLifecycle.h` — delete once a sweep
  confirms no native or Java call site reads `lifecycleState` instead of
  `segPhase`/`outcome` (§10 Hook F).
- Call sites that test `isShapesFrozen()` alone instead of
  `isInFrozenOrReplayState()` — the struct's own doc comment already flags this as
  a historical bug source; a grep sweep for the narrower check is a prerequisite
  to deleting the narrower accessor's unsafe uses (not the accessor itself, which
  has legitimate SLOT_BY_SLOT-vs-SHAPES_FROZEN uses).
- `MetalReplayHandle` and `HexagonReplayHandle` — dead code, zero production
  callers, confirmed independently by two agents (§1.2, §3). Either wire or delete
  (§12 Open Question 2) — no code elsewhere in the tree depends on their continued
  existence as dead code, so deletion carries no migration risk beyond the decision
  itself.

**Out of scope, unchanged by this ADR:**

- `GraphOptimizer` fusion/section-fusion passes (ADR-0116).
- The LIR/emitter DSL, `RecipeSpec`, `TargetInfo`/`LegalizationTable` (ADR-0137).
- Phase 2-7 increment sequencing (ADR-0138).
- `GEM_HIP_GRAPHS` — already fails closed via `ModeContract` (no backend
  registers); nothing to design.
- `GEM_TVM` — deprecated, falls into `ModeContract`'s generic default case.

## 9. The model, part 5 — invariants and tests

All 13 test classes named below were confirmed present in the current tree by
direct file-path verification (not assumed):

| Test class | Invariant it covers |
|---|---|
| `DspHandleDataModelTest` | Replay-handle field/ownership shape |
| `DspBufferAliasAccuracyTest` | View/alias correctness under `BufferOwnership` |
| `DspHandleTest` | Replay-handle lifecycle (CREATE/CAPTURE/INSTANTIATE/REPLAY/DESTROY via `ReplayHandleTracker` semantics) |
| `DspLifecycleExhaustiveTest` | Exhaustive plan/segment phase transition coverage |
| `DspLifecycleValidationTest` | Phase progression validation — the 2-consecutive-stable rule, the >10-exec stall throw |
| `DspFrozenConstantInvariantTest` | `SlotPhase.isConstant`/FROZEN_CONSTANT/`skipFrozenConstsDuringCapture` |
| `DspExtInputStalenessTest` | External-input staleness vs. the `BindingTable`/generation-counter model (§5) |
| `DspSlotLifecycleAuditTest` | `SlotPhase` transitions, view-producer preservation across seal/unseal |
| `DspConcurrentPlanSharingTest` | Thread-safety (§7); `#testOutputBufferIsolation` is the mandatory AGENTS.md gate method |
| `DspCompositeReplayTest` | Composite schedule — islands, gaps, merged groups (§1.2) |
| `TestDspShapePrePass` | `requiresShapePrePass`/`requiresSuccessfulShapePrePass` (Vulkan, OneDNN) |
| `TestDspConfigurationMatrix` | 8-config sweep against SLOT_BY_SLOT baseline (added specifically to close a gap ADR-0137 flagged) |
| `DspPlanAssertions` | Shared assertion helper library (POINTERS_STABLE, REPLAYING, ~25+ methods) |

**New tests proposed only where the research found a genuine, currently-unverified
gap:**

1. **Two-phase-failure contract test.** No test class enumerates the `BAD_GRAPH`
   pre-execution-only retry contract (§1.3) directly as its own property (today it
   is exercised only incidentally by whatever tests happen to trigger a backend
   rejection). Propose adding a case to `DspLifecycleExhaustiveTest`, or a new
   `DspBackendFailoverContractTest`, asserting that a backend returning `BAD_GRAPH`
   after `executionStarted=true` is never retried against a different backend.
2. **Cross-backend capture-contention test.** `markCaptureBailout` is confirmed
   only for CUDA graph capture (§7). Propose extending
   `DspConcurrentPlanSharingTest` with Vulkan/Triton-parameterized variants, after
   first confirming (per §12 Open Question 5) whether they need one.
3. **Residency-declaration conformance test.** Today, each backend's
   `BufferResidencyClass` (§4) is empirically reverse-engineered by reading source,
   not asserted anywhere. Propose a test that, for each registered backend, runs
   two replays and asserts the backend's actual buffer-reuse behavior matches its
   declared residency class — this is the test that would have caught §2.3's
   divergence being undocumented in the first place.
4. Dead-code detection for `MetalReplayHandle`/`HexagonReplayHandle` (§8) is better
   handled as a migration-tracking item than a test — flagged here, not proposed as
   a new test class.

### Phase-0 findings carried into lowering (2026-10-13)

These constrain the shared model; they are not another lifecycle or compiler phase:

- **Semantic constancy survives backend preparation.** `SlotPhase::isConstant` is
  established by dependency analysis over retained outputs. Backend warmup invalidates
  live execution/context caches, not a validated constant merely because a neighboring
  compiled unit needs warmup. Genuine shape, dtype or storage invalidation explicitly
  unseals and reclassifies it. Reporting `FROZEN_GRAPH` instead is not equivalent.
- **Metadata role is not value independence.** Shape-valued outputs can read live
  integer controls at fixed tensor shapes. Op-local readback/dependency traits distinguish
  them from shape-only inspection. Freeze and capture coverage consume the same
  value-independence predicate. A false shape-value key is not a fix for a value bug;
  constant-only control subgraphs remain eligible for freezing.
- **Coverage belongs to the handle and actual output write-set.** A native fused head
  writes its final member, not its private intermediate. Step indexes and output-slot
  indexes are distinct. Zero-node aliases require maintained binding evidence;
  unobserved fused intermediates require proven absence of outside/requested consumers.
  Validate new handles before publication/first launch. Public queries examine actual
  monolithic/merged/island handles, not a stale plan-global diagnostic snapshot. Repeated
  full validation scans, allocation or synchronization do not belong on the replay hot path.
- **Target declarations constrain native-unit formation.** A single captured artifact
  cannot replay a host decision between its kernels. Backends without an ordered mixed
  lifecycle declare `requiresCaptureSafeNativeRanges`; the plan forms explicit host/native
  units and capture-safe GPU ranges accordingly. Preserve Triton's working ordered islands,
  gaps and merged schedule. NVRTC/PTX remain separate lightweight codegen families, not
  ZLUDA equivalents or a reason to force another execution mode.

Acceptance includes fixed-shape changing-control tests in `DspFrozenConstantInvariantTest`,
timing-on/off and secondary-output binding cases in `DspViewOpFrozenReplayTest`, and
changing-input compiled/native/compiled checks in `DspNativeOnlyCaptureTest`. The integrated
CUDA packet passed 294 cases on the 2026-10-13 dirty tree (milestone `108b71ec`); that is not
qualification of other backends, subsequent changes, or the remaining model/performance gate.

## 10. Migration hooks (placement only — sequencing is ADR-0138's job)

- **Hook A**: Add the `BindingTable` abstraction (§5) and the shared
  fingerprint-and-compare primitive, replacing the six independently-invented
  staleness detectors. This is raw material for whichever ADR-0138 increment
  performs R1 binding/coherence consolidation (ADR-0137 §1.7/§1.9 already names
  that stage) — it is not a new stage.
- **Hook B**: Wire `IslandCapturePolicy::partition()` as the shared stage-1
  island-boundary pass (§4). The steps, in order:
  1. Switch `IslandCapturePolicyTests.cpp` from its inline copy to the real
     `impl/IslandCapturePolicy.cpp`.
  2. Wire it for Vulkan and Metal, which gain a partitioner they lack today.
  3. Last, intersect it with CUDA's compile-success boundaries, with CUDA's
     stage-2 merging left as-is.

  Steps 1-2 are low-risk. Step 3 changes which slots get captured on the decode
  hot path and needs the 250-token benchmark gate.
- **Hook C**: Add `defaultReplayClass` (ADR-0137's enum) and
  `defaultDriftRecovery` to `GraphBackendPlanningPolicy`, and a `DriftRecovery`
  field to ADR-0137's `Unit` (§4). Should land with Hook A (same struct, same
  admission point).
- **Hook D**: Add the `BufferResidencyClass` field (§4) and gate
  `BufferPointerSnapshot::validate()` on `POINTER_STABLE`. Lands with Hooks A/C —
  all three are additions to the same backend-capability structs.
- **Hook E**: Centralize the §6 named invariant inside
  `SegmentPhase::seal()`/`sealNonCapture()`, parameterized by the unit's
  `DriftRecovery`.
  Depends on Hook C existing first — a later increment.
- **Hook F**: Delete the legacy `SegmentLifecycleState` (SLS) enum and its
  "Legacy sync" mirror writes, once a sweep confirms no remaining reader. Last —
  pure cleanup, must follow full adoption of §4/§8.
- **Hook G**: Resolve `MetalReplayHandle`/`HexagonReplayHandle` dead code — wire or
  delete, per §12 Open Question 2. Independent; can land any time.
- **Hook H**: Remediate the raw coherence calls in §2.1 (24 calls, 10 files) to
  route through `prepareSpecialUse`/`registerSpecialUse`. Independent and
  mechanical, except for two items. `checkpoint_offload.cu` needs a DataBuffer
  async-copy primitive rather than a plain substitution. `matrix_diag_part.cu:93`
  is a real output/input mismatch and gets its own test.
- **Hook I**: Decide the `setCloseable`/`setConstant` symmetry question (§2.6,
  §12 Open Question 1) before any Java-side ownership refactor touches it.

## 11. Proposed edits to ADR-0135 / ADR-0137

- **ADR-0135 §7** ("who owns each object"): update to point at
  `BufferOwnership`/`SlotBufferInfo` as the actual implementation, rather than
  maintaining a parallel conceptual table — two sources of truth for the same
  question is itself a duplication this ADR's model is meant to remove.
- **ADR-0135 §10** ("R2 replay-classes table"): replace or annotate with the
  empirical per-backend mapping in this ADR's §1.2/§3 — several backends (TPU,
  Hexagon's real path, OpenVINO, CPU-MLIR) do not cleanly fit the original 5-way
  taxonomy without the hybrid notes captured here.
- **ADR-0137 §1.9**: this ADR confirms the decision to declare
  `PlanLifecycle`/`SegmentPhase` authoritative over the flat `PlanPhase` enum was
  correct, and extends it: `SlotPhase` and `SegmentExecOutcome` should be declared
  authoritative at their respective levels too, closing the gap ADR-0137 left open
  at the slot level.
- **ADR-0137 §7, decision 5**: mark resolved, pointing to this document.
- **ADR-0137** generally: recommend its emitter-interface work plug into the
  existing `GraphBackendPlanningPolicy`/`ModeContract`/`IslandCapturePolicy`
  capability-declaration surface (extended per §4 above) rather than inventing a
  second capability-declaration mechanism alongside it.

## 12. Open questions for the user

1. **`setCloseable`/`setConstant` symmetry** (§2.6): should unpoisoning become
   automatic and symmetric, or does existing Java code intentionally rely on the
   current one-way poison (shape-buffer vs. data-buffer constancy tracked
   independently)? Two call sites already implement manual unpoisoning; the code
   alone does not say whether that is incidental or load-bearing.
2. **`MetalReplayHandle`/`HexagonReplayHandle`** (§8, §10 Hook G): wire to
   production, or delete? Both are complete, zero-caller implementations. The
   answer depends on Metal/Hexagon roadmap priority relative to the
   already-working MLX and Hexagon-AOT/JIT paths — a product decision, not one
   this ADR's model can resolve from code alone.
   **Resolved for Metal (2026-11-07, ADR-0141's lane-retirement entry):
   delete.** `MetalReplayHandle.{h,mm}` and the `kEngineMetal` KernelSpec lane
   that fed it (`MetalPipelineLowering.{cpp,h}`) are removed;
   `GraphExecutionMode::GEM_METAL`/`ReplayBackend::METAL` now route to the
   already-working MLX path (`MlxGraphBackend`, `kEngineMlx`) instead of a
   hand-recorded ICB with no producer. Hexagon's half of this question is
   still open.
3. **`IslandCapturePolicy` wiring order** (§10 Hook B). *Proposed answer after
   anchor verification (2026-10-11): Vulkan/Metal first, CUDA last.*
   `partition()` turned out to be a boundary pass, not a replacement for CUDA's
   merge logic (§4). Wiring it for CUDA removes no bespoke code, and it risks
   changing which slots are captured on the decode hot path. Vulkan and Metal
   gain a capability they lack. Kept open for the user to confirm. **Metal's
   share of this is now moot (2026-11-07): `MlxGraphBackend` has no
   persistent capture object for `forMetal()` to partition in the first
   place (§1/§4's `DIRECT_COMPILED` row); only Vulkan-vs-CUDA ordering
   remains open.**
4. **Granularity of `BufferResidencyClass`** (§4): should
   `TRANSIENT_PER_REPLAY` (PJRT) and `HOST_STAGED` (NNAPI/Hexagon) merge into one
   catch-all "not pointer-stable" class, or stay distinct? Distinct classes cost
   more switch-surface area now but preserve the option of giving PJRT a
   persistent-buffer fast path later without touching NNAPI/Hexagon's contract.
   This is a future-proofing-vs-complexity judgment call.
5. **Capture-contention coverage for Vulkan/Triton** (§7, §9 new test 2):
   `markCaptureBailout` is confirmed only for CUDA graph capture. Do Vulkan and
   Triton already serialize capture through some other mechanism, or would
   routing them through one shared capture-admission point (§4, §6) newly expose
   a latent race? This needs the proposed test to run before it has an answer —
   flagged as open rather than assumed either way.

## Consequences

Adopting this model does not require any immediate source change — §4's two new
enum fields are additive to existing structs, and every other section names
existing types as canonical rather than proposing replacements. The cost is
entirely in the migration hooks (§10), which ADR-0138 will sequence. The benefit,
quantified by this research: six independently-invented staleness detectors
collapse toward one shared primitive (§1.2, §3), a designed-but-unwired island
boundary pass becomes shared stage 1 for every capturing backend (new capability
for Vulkan and Metal; CUDA keeps its stage-2 merging), two complete-but-dead
replay-handle implementations get a disposition
decision instead of silently rotting, and 24 raw coherence calls get a
named remediation list instead of remaining an unquantified "there might be some
somewhere."

## Relationship to other ADRs

- **ADR-0135** (Staged Lowering Pipeline): this ADR's §1/§2 inventories are the
  empirical correction to ADR-0135 §7/§10's conceptual tables (§11).
- **ADR-0136** (Triton Lane Preservation): §6's named invariant is the direct
  generalization of ADR-0136 §C.5.
- **ADR-0137** (Lowering Plan Compiler and Emitter Interfaces): this ADR resolves
  ADR-0137 §7 decision 5; §11 proposes the specific follow-on edits.
- **ADR-0138** (migration increments, written in parallel): consumes §10's hooks
  as raw material for its phase sequencing; this ADR does not sequence them.
- **ADR-0051** (DataBuffer lifecycle), **ADR-0065/0060** (device failover),
  **ADR-0094** (liveness coloring), **ADR-0111** (Vulkan device management),
  **ADR-0115** (Vulkan disk caches): each independently restates the
  view-ownership rule this ADR centralizes in §5; those ADRs' restatements should
  now be read as consequences of this document rather than independent sources of
  truth.
