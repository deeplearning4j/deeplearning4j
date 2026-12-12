# KernelSpec developer reference: The staged lowering pipeline and the plan lifecycle

This file is detail for [ADR 0141](../../ADRs/0141%20-%20KernelSpec%20IR%20and%20lowering.md). The ADR states
the model and the main decisions. This file holds the rules, contracts, named types, per-case decisions,
implementation state and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code
cites those ADRs by number and anchor (`ADR-0184 decision 5`); a heading here carries the anchor text
literally, and the [index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git
history: `git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0135 | Staged Lowering Pipeline and DSP Plan Integration | Proposed — plan for review, no implementation (2026-10-10). |
| ADR-0137 | Lowering Plan Compiler and Emitter Interfaces | Proposed — plan for review, no implementation (2026-10-11) |
| ADR-0138 | Lowering Phases 2-7 Increment Plan | Proposed. |
| ADR-0139 | Unified Plan Lifecycle and Array Management Across Lowering Backends | Proposed. |

## Staged Lowering Pipeline and DSP Plan Integration (ADR-0135)

**Former status:** Proposed; plan for review, no implementation (2026-10-10). Supersedes ADR-0116 Layer 2 `emitKernelExpr()` and `MlirEmitPolicy` as the general model (decision 3).

Each backend re-implements admission, op keys, binding, coherence, compile timing, caches and replay around shared op math. ADR-0116 fixes what an op computes, not how a lowered kernel fits DSP. Decision: DSP is a tiered JIT and lowering is a retargetable compiler. Shared stages own semantics, legalization, binding and artifacts; each target supplies data and its own translator.

### DSP constraints any lowering must respect

1. Phases run `SLOT_BY_SLOT` → `SHAPES_FROZEN` → `REPLAYING` (`graph/DspGraphTypes.h`). Compiling in `REPLAYING` without shape drift is a COMPILE_VIOLATION.
2. `phaseFreeze` resegments (`resegmentForFreeze`, `mergeSegments`) and calls `invalidateCompilation`; earlier compiles may name vanished segments.
3. `BufferPointerSnapshot` checks 12 invariants per frozen execution; a frozen slot-pointer swap throws "LIFECYCLE VIOLATION".
4. Coloring (`graph/DspBufferColorMap.h`) excludes views, view parents and requested outputs.
5. The thread id is part of the `NativePlanCache` key; `PlanDefinition` is immutable and shared.
6. `BAD_GRAPH` is allowed only before work starts (`graph/GraphBackend.h`); later failure, or failure of a committed artifact, is final.
7. Ops a backend does not lower run in `NativeSlotExecutor` and must be audited as `isNativeHandled`.
8. `CAPACITY_SHIFT` can move a slot to another device during warmup.
9. `computeSegmentShapeKey` omits element offset, layouts, device, arch and toolchain, and mixes in `startSlot`/`endSlot`.

### 0. The model: DSP is a tiered JIT; lowering is a retargetable compiler

`SLOT_BY_SLOT` is the interpreter and semantic oracle; warmup is the profiling tier; freeze, resegmentation and `compileAndSealSegments` are the optimizing tier. Two parts are missing and cause the duplication: an IR between plan and targets (LIR), and one legalization table that admission and compile both read. Stages: FRONTEND segment→LIR (S0); MIDDLE-END canonicalize, decompose, layout/view folding, escape analysis, alias legality (S1); TARGET legalize, group, schedule (S2); EMISSION (S3); CODEGEN (S4); LINK/LOAD via `ArtifactStore` leases; RUNTIME bind (R1), coherence, launch/replay (R2). Each pass is verified. `-Dnd4j.dsp.diagnostics=COMPILE` at `full` dumps each pass.

#### 0.1 LIR and middle-end passes

LIR is a plain C++ structure under `graph/lowering/` with no MLIR dependency; NVRTC/PTX, MLX, OpenVINO and NNAPI builds must not pull MLIR in. A unit is one function. Its arguments carry `BindingDescriptor`s, its results are escaping values, and each value records its plan slot. Op kinds: `EXPR` (`ExprGraph` plus resolved scalars), `REDUCE` ({init, combine, finalize}, `AccT`, axes), `STRUCTURAL` (recipe id, attrs, optional prologue/epilogue `EXPR`s), `VIEW` (affine index map) and `OPAQUE` (key only; it can only become a gap). `fused_elementwise_chain` expands back into `EXPR`, so backends never see `FUSED_*`. A missing required scalar rejects the op. `FusionPass` and `GraphOptimizer` stay source-level; a fused op they create needs a spec or recipe, or it is `OPAQUE`.

Passes are LIR→LIR: canonicalize (legacy keys to spec ops, scalar defaults, commutative order); decompose (composites to `EXPR`/`REDUCE` when the spec defines them); layout and view folding; escape analysis (DSP still allocates every slot, and storing a non-escaping value is a schedule decision; check against Triton before Phase 3); alias legality (replaces the `NativePlanCompiler.cpp:933` post-pass).

#### 0.2 Targets, legalization and declarations

A target is a `TargetInfo` (dtype support, layout capability, memory spaces, precision primitives, launch and scratch model, compile timing, replay class, artifact format, baked-or-runtime per binding, guard policy), a `LegalizationTable`, an IR family and a toolchain hook. Legalization of (op key, dtype signature, layout class) returns `LEGAL`, `PROMOTE(dtype)`, `EXPAND`, `CUSTOM(recipe)`, `GAP(reason)` (runtime interpreter call) or `REJECT(reason)` (Vulkan fails closed, ADR-0110). Expression tables are generated from spec × `TargetInfo` at build time (ADR-0137 §1.5), with no process-init stand-in. Admission and compile read the same table, so admitted means compiles. `buildSegments` asks each candidate to legalize a range; DSP keeps segmentation.

Expression ops are declared once in `KernelSpec` and the op descriptor. Structural recipes are declared once in `RecipeSpec`, keyed by recipe id; a target supplies a `RecipeImpl` (recipe id, accepted dtype signatures and layout classes, emitter, scratch and launch needs).
- Admission reads a `RecipeImpl`'s signatures and never runs its emitter. An unregistered recipe legalizes to `GAP` or `REJECT`, never to a backend default.
- A `RecipeImpl` may not narrow the spec silently; each rejection carries a reason, checked by the catalog gate.
- Epilogues come from S1. `KernelSpecRegistry` and `RecipeSpecRegistry` are the only places op semantics live; the Triton `buildOpTable`, Vulkan catalog, NVRTC/PTX name chains and the other name lists become generated views.
- Eager `PLATFORM_CHECK` (oneDNN, ACL, cuDNN, MIOpen) queries the same records.

#### 0.3 Guards, linking and replay classes

Each unit declares a guard set of the facts it baked. Triton bakes strides, rank and dtype, not offset (it receives offset-shifted pointers). Vulkan also bakes offset, in its memref. NVRTC/PTX bake dtype and rank only; layout arrives in `JitDims`. The artifact key hashes canonical LIR restricted to guarded facts, plus target, toolchain and caps. DSP checks the union of guards for the units it replays; a failed guard is drift and drift deopts. "Deopt" is this ADR's informal name for `PlanLifecycle::unseal()` / `SegmentLifecycle::invalidateForRebuild()`, not an enum value. Whether Vulkan's `SOURCE_VARIABLE` raw addresses join the guard set is unverified.

Linking is DSP's job, through `buildCompositeReplaySchedule`. Partitioning has two stages; only stage 1 is shared (ADR-0139 §4). Stage 1 is `IslandCapturePolicy::partition()`, to become the one boundary pass; it has no production callers today. Stage 2, merging across capture-safe gaps (`isGapRangeCaptureSafe`), is CUDA-only and stays backend-owned. CUDA moves to stage 1 last, once its boundaries match Triton's island/gap split and the 250-token benchmark gate passes.

Replay classes (`ReplayClass` plus `DriftRecovery`, both in `graph/lowering/TargetInfo.h`) are declared at codegen and never inferred at runtime:

| Shorthand | `ReplayClass` / `DriftRecovery` | Relocation model |
|---|---|---|
| `DIRECT` | `DIRECT_COMPILED` / `NONE` | addresses passed on every call |
| `ARG_REFRESH` | `GRAPH_REPLAY` / `ARG_REFRESH` | patch arg-table rows in place |
| `BYTE_COPY` | `GRAPH_REPLAY` / `BYTE_COPY` | fixed addresses; data copied in |
| `REBUILD` | `GRAPH_REPLAY` / `REBUILD` | relink |
| `BACKEND_HANDLE` | `BACKEND_REPLAY_HANDLE` / `NONE` | opaque loader |
| `NATIVE_GAP` | `NATIVE_GAP` / `NONE` | interpreter runs it per step |

Defaults come from `GraphBackendPlanningPolicy` (`defaultReplayClass`, `defaultDriftRecovery`); the compiled `Unit` carries the resolved pair. I14's diff leg asserts that `TargetInfo` and the policy agree.

#### 0.4 Ownership per backend and testing

Shared: `KernelSpec`/`ExprGraph` math, the generated table, grouping and alias legality, the `ExprGraph` DSL, `ArtifactStore`, `BindingTable` with prepare/register, and the replay address hash, staging, write-back and generations. Per target: structural recipes, `CUSTOM` entries, cost model, translator and precision primitives, artifact format, memory-space mapping and relocation class. There is no shared interpreter class. Emission is N backend-owned translators from one `ExprGraph` DSL, each with a total-or-reject contract (ADR-0137 §1.6). `StableHloKernelExprEmitter` is the reference shape.

Per-backend moves: Triton (reference lane, ADR-0136) keeps `identifySections` as its cost model and emits byte-identical TTIR (Phase 3); its arg tables become the shared `ARG_REFRESH` code (ADR-0138 P5.2). Vulkan's callback lambdas become one linalg+arith walk, with hand arms deleted after parity (ADR-0138 P3.1). NVRTC/PTX's `jitCanFuseSegment` and `jitValidateFloatTensorBindings` become the table. CPU-MLIR's `CpuIRBuilder` becomes its own arith/math/scf/memref translator. MLX, TPU, NNAPI, OpenVINO and Hexagon get tables and translators (Phase 7). Metal emits no kernel math; it is a `Schedule`/`ReplayClass` participant only (ADR-0137 §1.7, I15).

Testing: a verifier after every pass (a hard error naming the pass); golden LIR dumps for qwen, gemma and lfm2-extract (Phase 2 gate); differential testing against the interpreter, the oracle for every target including Triton (Phase 1). Each table is checked against `KernelSpecCatalogConsistencyTest`, and each `CUSTOM` entry needs a parity case.

### 1. Seven stages: one input contract, four compile stages, two runtime stages

S0 snapshot, S1 semantics, S2 schedule, S3 emission and S4 target compile are compile stages. R1 bind and R2 capture/replay are runtime stages. DSP hands lowering descriptions, never pointers. Element offset stays out of shared keys, because offset-shifted pointers would make Triton, NVRTC and PTX drift.
- S0 Snapshot: `LoweringSegment` plus a `BindingDescriptor` per binding. DSP-owned.
- S1 Semantics: per slot `EXPRESSION(spec)`, `REDUCTION(spec)`, `STRUCTURAL(recipe)` or `NATIVE_GAP(reason)`, scalars resolved. No shapes.
- S2 Schedule: `ScheduledSegment` (grouping, baked/runtime, precision, launch geometry, scratch, replay class, artifact key). Schema shared, values per backend.
- S3 Emission: deterministic module text or graph recipe, from S2 only.
- S4 Target compile: artifact plus loaded handle per device, behind one `ArtifactStore`.
- R1 Bind: `BindingTable` plus coherence, on every call. R2 Capture/Replay: replay handle.

### 2. S0: the segment snapshot (the contract between DSP and lowering)

Per slot: descriptor hash and legacy (family, opNum) where one applies; i/t/b/d/s args; input and output dtypes; resolved `opTraits_`, including `NativePlanCompiler` adjustments (for example, clearing `OP_TRAIT_DATA_DEPENDENT` on 3-input `where`). Per `BindingDescriptor`: role; ownership (`SLOT_OWNED`, `VIEW_OF_SLOT`, `VIEW_OF_WEIGHT`, `WEIGHT`); layout (dtype, shape, strides, element offset, order, empty); aliasing; whether an external input is written in place (`computeExternalInputsWrittenInPlace`, needing write-back after replay); escape; device.
- S0 runs after freeze-time resegmentation. Pre-freeze compiles (`precompilePlan`, CPU calibration) use the pre-freeze range. After freeze, artifacts are reused only through the store (§8), never by slot range.
- Keys are per target. The shared part covers slot op refs and args, binding dtypes and ranks, and requested outputs; each target adds only the facts it bakes. This replaces both paths of `computeSegmentShapeKey` and drops `startSlot`/`endSlot`.
- Element offset is not added to a shared key; it would make Triton, NVRTC and PTX recompile for no reason.
- In v1 lowering never changes which slots DSP materializes. Eliding fused internal slots is a later decision, because drift re-warmup runs them natively again.

### 3. S1: resolving semantics (ADR-0135 S1)

- Keys: the primary key is the descriptor hash. (family, opNum) covers legacy transform, scalar and pairwise ops (`mish`, `gelu`, legacy scalar relu, scalar pow #31, ClipByValue #19). This closes ADR-0116's legacy-keying item.
- Scalars: each `ScalarParamSpec` resolves from tArgs or the spec default. The spec is the only place defaults live; a missing required scalar rejects the op at admission.
- Empty inputs: the spec declares what an op writes. The kernel is skipped only when every output is empty. `size`, `rank`, `shape_of` and `size_at` still write shape facts; full reductions write their identity (sum 0, prod 1, max −inf, min +inf); an empty axis list is a full reduction. Native skipped these before, leaving reused buffers' contents.
- Shape variance: a slot is runtime-varying if it has a data-dependent output size (`requiresLiveHostExecution()` / `OP_TRAIT_DYNAMIC_OUTPUT_SIZE`, e.g. NMS) or reads a runtime-varying input. It is computed once per compilation in topological order. It drives frozen-constant detection and S2 capture formation, and is the plan-time half of #19's `DYNAMIC_EXTENT`.
- Sharing: S1 depends only on op identity and args. It is computed once per `PlanDefinition` and shared by all threads.
- Structural kernels (matmul, attention, conv, norms, RoPE, sort/scan, sampler, optimizers, losses) resolve to a recipe id and stay hand-written (ADR-0116, out of scope).

### 4. S2: the schedule and the per-backend `LoweringPolicy`

Each backend supplies one `LoweringPolicy`: admission (accept, or reject per op with a reason); grouping; layout and scalar binding (BAKED or RUNTIME); precision; launch geometry; scratch; compile timing (`AT_SEAL`, `AT_PRECOMPILE`, `NEEDS_FUNCTIONAL_WARMUP`); replay class (§10 of the ADR, outside this part).
- Invariant: whatever admission accepts, compile must accept. A decline is a policy bug, reported through DSP_DIAG, and fails the segment. Today `jitCanFuseSegment` ignores binding dtypes, while `jitValidateFloatTensorBindings` rejects all but FLOAT32.
- `GraphBackendPlanningPolicy` splits. Formation constraints (segment-size bounds, matmul isolation, capability partitioning) stay aggregated in `buildSegments`. Everything else moves into the chosen backend's policy, so `aggregatePlanningPolicy` shrinks.

### 5. S3: one backend-owned translator per lane, one shared DSL

Decision 3 (2026-10-11): one `ExprGraph` definition per op, translated by each backend's own translator. No translator is a hook on a shared class. A family groups lanes that share a dialect; it implies no shared code.
- MLIR values: Triton (TTIR, libdevice or ocml); Vulkan (linalg + arith, f64/bf16 emulation); CPU-MLIR and eager `MLIREngine` (arith/math/scf/memref, libm with `1/sqrt`); Hexagon (own MLIR path, Phase 7).
- C source: NVRTC and PTX, CUDA C in the `JitGraphBackendCommon` grid-stride loop. PTX declines transcendentals.
- StableHLO: TPU (`StableHloKernelExprEmitter`).
- Library graph: MLX, OpenVINO, NNAPI. A vendor primitive is used only on exact spec match; otherwise the op is composed from smaller primitives.
- Structural: a hand-written `RecipeImpl` per backend, using S1 for epilogues.

S3 output is byte-deterministic for a given S2 schedule, so it is a valid content key (ADR-0115).

### 6. When each stage runs in the DSP lifecycle

- Plan build (`buildSegments`): admission queries and S1 only. Pure: no compile, no allocation.
- `SLOT_BY_SLOT` warmup: no compile for compiled segments, except `NEEDS_FUNCTIONAL_WARMUP` backends and explicit precompile. Native outputs are the reference.
- Freeze (`phaseFreeze`): resegment, then S0. `invalidateCompilation` drops only slot-range-keyed state.
- First frozen execution (`compileAndSealSegments`): S2, S3, S4, R1 and R2 capture. The single lowering point; compile and seal stay atomic.
- `precompilePlan` or AOT load: S0 through S4 into `ArtifactStore`; per-key locks replace the process-wide static mutex.
- `REPLAYING`: R1 and R2 only. Any S2–S4 work is a COMPILE_VIOLATION unless the shape key drifted.
- Drift (unseal): S2–S4 for affected segments, reusing S1. Teardown: R2, then R1, then artifact leases.

### 7. Who owns each object, and for how long

- `PlanDefinition` owns S0 and S1, shared by all threads. `GraphSegment` owns S2, until drift or invalidation.
- `ArtifactStore` (process-wide) owns S3 text, S4 artifacts and the loaded handle per device, as a reference-counted lease.
- `GraphSegmentExec` owns `BindingTable`, Triton arg tables, alias arena, scratch and replay handles.
- Teardown releases replay handles, then bindings and scratch, then leases. The store never frees a handle with a live lease; `invalidateAllForDeviceTeardown` waits for leases.
- Scratch comes from the plan's per-device arena, sized from S2 requests, not from backend-global caches keyed by `&seg`. The `CudaMemoryPool` capture-constant arena is retired (ADR-0089 §9).
- `invalidateCache` becomes eviction under memory pressure only; correctness never depends on it, because keys are content-addressed.
- Arrays are owned by ADR-0139: `BufferOwnership` / `SlotBufferInfo` (§11), the lifecycle mapping and `BindingTable` shape (§5), capture admission (§6). No new ownership type is introduced.

### 8. The `ArtifactStore`

- Key: a hash of the S3 output, the backend's lowering-ABI literal, the toolchain fingerprint, and target caps/arch. No slot range or plan identity.
- Lookup tiers: per-device loaded-handle LRU; process memory; disk at `~/.kompile/cache/lowering/<backend>/`; bundles (SDZ `META-INF/sdx-cache/`, APK pre-seed, Triton's `ttir_<hash>.ptx`/`.meta`; there is no `.tkcache` format, ADR-0136 §A.6).
- Existing caches move in, not rewritten: Triton `ttir_*`, Vulkan Tier 1 `spv_*`, NNAPI driver cache, Hexagon AOT, OpenVINO cache. Vulkan Tier 2 `vkpc_*` stays a driver cache. NVRTC gains a cubin tier; CPU-MLIR and MLX stay memory-only.
- Per-key locks: N threads compiling one segment compile it once. LLVM toolchain-global locks stay (Triton's at `gpu/TritonTargetDispatch.cpp:742`).
- AOT: an SDZ manifest maps (plan hash, segment index, canonical segment key) to an artifact key. A strict-AOT load whose manifest mismatches the frozen segmentation fails closed with a reason.

### 9. R1: binding and coherence

- Each `BindingTable` is built on every call: base address in the binding's memory space (CUDA special buffer, `VkBuffer` plus offset, or host), element offset, and runtime layout and scalars where S2 chose RUNTIME.
- A baked-layout mismatch is a key mismatch and takes the drift path; it is never bound silently. Offset and shapeInfo-pointer changes still throw in the frozen phase.
- Coherence is one stage keyed by memory space, using prepare/register. Backends stop calling sync or tick themselves, which gives CPU-MLIR, MLX and Hexagon the coherence they lack on mixed builds.
- Binding is by descriptor index. Positional compaction is not allowed; Hexagon's null-skip does it today.

**Implementation state:** Design only; nothing in the Decision section is built.

**Open work:** Fix the Phase 0 defects first. `IslandCapturePolicyTests.cpp` copies `partition()` inline (`:132-188`) instead of linking it, so it tests no production code. Also open: the Vulkan raw-address guard question, CUDA stage-1 wiring, and the escape-analysis check.

**Rejected alternatives:** A shared element-offset term in the artifact key. Unifying only the math (ADR-0116 alone), which leaves the plumbing duplicated. A process-init stand-in for table generation.

### Replay classes (ADR-0135 §0.6, R2)

Classes are `ReplayClass` + `DriftRecovery` pairs formalizing `SegmentExecOutcome` and `SegmentPhase`. CUDA composite replay uses two classes: islands `GRAPH_REPLAY`+`ARG_REFRESH`, merged groups `GRAPH_REPLAY`+`REBUILD`.

| Class | Backends | On address drift | On shape or layout drift |
|---|---|---|---|
| `DIRECT` | CPU-MLIR, MLX, NNAPI, OpenVINO, oneDNN, ACL | Rebind | Recompile |
| `ARG_REFRESH` | Triton | Rewrite arg-table rows | Recapture |
| `BYTE_COPY` | Vulkan, CUDA staging | Copy drifted inputs | Recapture |
| `REBUILD` | CUDA graphs (NVRTC/PTX/cuBLAS) | `Status::MAYBE`, rebuild | Rebuild |
| `BACKEND_HANDLE` | TPU, Hexagon | Rebind every call | New executable |

Triton skips its rewrite when `argTableGeneration == capturedArgGeneration`; this counter replaced `argTableStable`.
CUDA and Vulkan share the slot-address hash, input-address key, `performPreReplaySync` and generation counters.

### Phase 0 gates and defect state (ADR-0135 Phase 0)

A phase lands after its gate is green; execution-touching phases also run the DSP regression gate and the
250-token sweep. Each fix needs a platform-tests regression test. The reference is native *as compiled*.

- **Fixed:** #1 MLX segment-owned artifact; #2 admission via `kernelLaneEngine()`; #4 Triton ordered reductions;
  #5 `emitSdRound` (ROUND is `copysign(floor(abs(x) + 0.5), x)`); #6-#9; #11 HIP sources removed; #12b no PTX fallback;
  #13 dead pipelines deleted. #12 partly fixed: the segment key now includes wiring indices; Hexagon AOT bundles must be regenerated.
- **Open:** #10 Triton emits `__nv_*` on every target but links libdevice only for NVIDIA; #26 reduced zero-length
  axes must get extent 1 and the identity; #27 eager batchnorm with `applyOffset=false` SIGSEGVs; #28 verification pending.
- **Contracts:** #19 `DYNAMIC_EXTENT(count binding)` publishes data-dependent counts; #20 stateful ops get a `STATE`
  binding with a spec-declared advance rule; #21 `WORKSPACE_BORROWED(generation)`: reads and captures lease the backing
  generation and `scopeOut` honours live leases (closed); #25 `dsp::computeDynamicOutputSizeTaintedSlots` keeps such slots unfrozen.
- **Closed, build check pending:** #22 except zero-length reductions; #23; #24 (empty input runs native unless every output is empty).
- **Rulings:** `FUSED_GELU` is `x·σ(1.702x)`; RoPE type 0 pairs `i, i+half`; `xw_plus_b` follows `pickPairwiseResultType`.

### Phase 1: Contracts, observe-only

No behaviour change; LIR passes run beside existing paths; no backend consumes LIR yet.
Gate: DSP regression gate unchanged; catalog gate green on CPU and CUDA.

**Implementation state:** Phase 0 fixes are applied; several await CPU, Vulkan, OpenVINO, MLX or Hexagon builds.
Phase 1 and later are not recorded as started.
**Open work:** #10; #19 on CPU; #20 (no status); #26; #27; TPU legacy RELU/ELU and Mish; the GGUF rope-type mapping (needs llama.cpp reference logits).
**Rejected alternatives:** forcing Vulkan into `GraphBackend`; hand-written per-op Vulkan legalizations; PTX fallback in NVRTC; `Math.round` as ROUND oracle.

### Phase 1 integration rules
- The observe-only LIR hook (`NativeDynamicShapePlan.cpp:6292` to `:6299`) is gated on
  `DSP_DIAG_ENABLED(COMPILE)` and never throws. LIR is rebuilt after each invalidation.
- Hooks never compute a shape key; the plan header is unchanged.
- Lookup order: legacy (family, opNum), descriptor hash, then (FUSED, code); otherwise `OPAQUE(reason)`.
- Descriptor aliases stay resolvable, counted apart from the 17 canonical pilots.

### Increment I1: KernelSpec contract fields (ADR-0135 I1)
Adds `ScalarParamSpec::required`, `KernelAccType` on `ReductionTripleSpec`, and `legacyFamily` and
`legacyOpNum`. The registry gains `findLegacy`, `findFused`, `bindFusedCode` and `hashIndexedSize`.
Implemented 2026-10-14.

### Increment I2: primitive extension (ADR-0135 I2)
Appends `ERFC`, `ATAN2`, `FMOD`, `RINT`, `ASIN`, `ACOS`, `ATAN`, `SINH`, `COSH`, `ASINH`, `ACOSH`,
`ATANH` and `TRUNC` after `LOG1P`. Ordinals 0-34 are unchanged and `TAN` is not added. The TPU emitter
rejects each one.

### Increment I3: FUSED binding specs (ADR-0135 I3)
The 47 native FUSED codes (`0-3`, `10-42`, `50-59`) bind to 14 canonical, 32 legacy and 1 native-fused
spec. `silu` is a new canonical spec. `fused_elementwise_chain/MUL_NO_NAN` (`y == 0 ? +0 : x * y`) has no
hash or legacy row. Gate: hash=18, legacy=32, fused=47, nativeFused=1, 51 specs, no `FUSED_CODE_UNBOUND`.
Implemented 2026-10-15, observe-only.

### Increments I4 to I15
- I4 leg runner; I5 Triton, NVRTC and PTX legs; I6 Vulkan leg; I7 recipe registry.
- I8 LIR core with observe and SEAL hooks only; output bit-identical with COMPILE off and on.
- I9 middle-end passes; I10 guard-set keys; I11 remaining entry-point hooks.
- I12 `SpecOpParityTest`; unadmitted ops count as coverage, not a pass.
- I13 build-time `LegalizationTable`; I14 artifact versus test-only regeneration, no startup
  regeneration; I15 Metal `forMetal()` profile.

### Phases 2 to 7
- Phase 2: admission from spec and `LoweringPolicy` records; admitted means it compiles.
- Phase 3: Triton is the reference lane; hand cases are deleted only after parity.
- Phase 5: no capture in a replay range without a registered refresh (`isGapRangeCaptureSafe`).
- Phases 4, 6 and 7: reduction `AccT`, `ArtifactStore` and `KernelExpr` translators.

### Decisions and AMD lanes
- One IR op definition per op. NVRTC and PTX are not ZLUDA lanes. The HIP scaffold is pruned.
- `LegalizationTable` is build-time generated; process-init generation was rejected for startup cost.
- ZLUDA-AMD is `SD_CUDA=ON` with `SD_ZLUDA=ON`; its CUDA graph recorder is compiled out, so replay class
  comes from `TargetInfo`.

**Implementation state:** I1 and I2 implemented 2026-10-14; I3 implemented 2026-10-15. I4 to I15 and
Phases 2 to 7: none recorded.
**Open work:** I4 to I15; Phases 2 to 7; amend ADR-0102.
**Rejected alternatives:** process-init `LegalizationTable` generation; `allowsFallback -> EMULATED_REPLAY`
(failures use `markFailed`).

*Backend-specific parts of this former ADR are in ADR 0110 (Vulkan).*

## Lowering Plan Compiler and Emitter Interfaces (ADR-0137)

**Former status:** Proposed, a plan for review with no implementation (2026-10-11). Amended by ADR-0141, which supersedes sections 1.6, 3 and 7 (decision 3) where they differ.

The staged lowering pipeline (S0 frontend snapshot through S4 codegen, then R1 bind and R2 capture/replay) needs named compiler and emitter interfaces, so that backends stop re-deriving op semantics. Vulkan alone maps 301 catalog entries onto about 90 unary, 45 binary and 10-15 reduction hand-written MLIR emission arms (roughly 2,500 lines), which largely duplicate `sd::ops::helpers` math. The decision is an eight-part design that names and extends compiler pieces already in the tree. Sections 1-6 are the design and section 7 lists decisions for the user. This part holds section 1 only. Line citations are snapshots: re-grep a function name before acting on its line number.

### 1.1 S0 frontend input: `SegmentSnapshot`

`SegmentSnapshot` is a non-owning view over the parameters of `GraphBackendResolver::lowerSegment` (`GraphBackendResolver.h:145-151`), plus the capture flag of `IslandCapturePolicy::IslandRange`. It is half-open `[start, end)`. The native `GraphSegmentDef` end is inclusive, so its adapter passes `endSlot + 1`, bounds-checked against `totalSlots`; conversion happens only there. Single-slot and final-slot fixtures must pin this. Output identity comes from wiring, never from step indexes. The snapshot is stack-lifetime, built per compile attempt, never stored, and never deletes what it points to.

### 1.2 LIR, the shared mid-level IR

`enum class LirOpKind : uint8_t { EXPR, REDUCE, STRUCTURAL, VIEW, OPAQUE }` maps to these payloads:

- `EXPR` to `kernelspec::ExprGraph` (exists, `KernelExpr.h:130-160`).
- `REDUCE` to `kernelspec::ReductionTripleSpec` `{init, combine, finalize}` (exists, `KernelSpec.h:84-89`).
- `STRUCTURAL` to `kernelspec::RecipeSpec` (new, section 1.3).
- `VIEW` to `graph::ViewRecipe` (exists; moves out of `graph/gpu/`).
- `OPAQUE` to no payload; it always lowers through the native or native-ordered-range path.

The types are `DimSymbol`, `LirValue`, `LirOp` (one borrowed body pointer, selected by kind) and `LirModule`. LIR borrows payloads and never copies an ExprGraph, RecipeSpec or ViewRecipe. A `LirModule` is arena-owned per compile attempt, discarded on success or rejection, and never persisted or shared across threads. Bodies borrow from `KernelSpecRegistry`, `RecipeSpecRegistry` or the plan's `ViewRecipeChain`. `ViewRecipe.h` moves to `graph/lowering/` or beside `RecipeSpec.h`. This is a header move, not a redesign, because its only real consumer is the generic native-ordered-range replay path.

### 1.3 `RecipeSpec` and `RecipeImpl`, the structural analog of `KernelSpec`

`KernelSpec` excludes matmul, attention, normalization and data movement (`KernelSpec.h:43-46`). `RecipeSpec` fills that gap, classified by `enum class RecipeFamily : uint8_t { MATMUL, ATTENTION, NORMALIZATION, CONVOLUTION, DATA_MOVEMENT }`. It carries `OperandRole` entries, an `epilogueDescriptorHash` (zero means none), `handWrittenOverride` (override beats emitter, as in KernelSpec), and `validate()`. The epilogue reuses `SlotFlags::ltEpilogueType` and `ltEpilogueBiasSourceIdx` (`NativeDynamicShapePlan.h:403-411`) instead of a second formula.

`RecipeSpecRegistry` mirrors `KernelSpecRegistry`: a magic-static `getInstance()` over a mutex-guarded `Impl`, with no `call_once`. The earlier draft's claim that `-fno-threadsafe-statics` makes plain statics unsafe is wrong. The flag is forbidden (`libnd4j/cmake/CompilerFlags.cmake:27-33`, `:301-308`) because it breaks MLIR's `hasTrait<IsIsolatedFromAbove>()` comparison and causes 100% Triton compile failure. C++11 magic-static initialization is already thread-safe.

### 1.4 Middle-end pass manager

`LirPass::run(LirModule&, const TargetInfo&)` returns true when the module changed. `LirPassManager` takes non-owning passes registered at process init and runs `runToFixpoint(module, target, maxIters = 8)`. The passes are:

- **canonicalize:** dead-value elimination (new).
- **decompose:** inline `sdExpm1`, `mish`, `softplus` and `hardSigmoid` (`KernelExpr.h:219-253`) when the target cannot fuse them.
- **view-fold:** merge consecutive VIEW ops into one `ViewRecipeChain` entry (`ViewRecipe.h:128-134`).
- **escape analysis:** classify LirValues that cross a Unit boundary and must bind to an output slot, reusing `DspBufferColorMap` and `SlotLivenessData` liveness.
- **alias-legality:** reject STRUCTURAL or VIEW outputs that alias `VIEW_OF_SLOT` parents, `FROZEN_CONSTANT` slots or requested outputs (`SlotBufferOwnership.h:39`, `DspBufferColorMap.h:83-88`). It checks existing invariants and adds no aliasing model.

### 1.5 `TargetInfo`, build-time `LegalizationTable`, and registry synchronization

`ModeContract` and `GraphBackendPlanningPolicy` already encode mode and admission policy. `TargetInfo` adds only IR-family, dtype and recipe-family capability, including `supportsStridedOperands`, `supportsReduction`, `supportsRecipeFamily[5]` and a `ReplayClass replayClass` whose taxonomy is defined in section 1.7 (not in this part). `LegalizeAction` is `{ LEGAL, PROMOTE, EXPAND, CUSTOM, GAP, REJECT }`.

**Decision 2 (section 7, not in this part): `LegalizationTable` is generated at build time, not at process init.**

- `generateLegalizationTable(kernelSpecs, recipeSpecs, admittedTargets)` is pure generation over snapshots. The build driver acquires snapshots and does artifact I/O.
- `LegalizationTable::getInstance()` and `actionFor(descriptorHash, backendName)` are backed only by immutable `LegalizationTable_generated.cpp` from I13 onward. This is an explicit exception to the observe-only phase.
- Admission uses the existing `HAVE_*` and `SD_*` facts that `libnd4j/cmake/PostBuild.cmake:90-175` writes to `config.h`. op-codegen cannot be the admission site, because its DSL has no backend fields.
- I14 extends `KernelSpecCatalogIssue` (`KernelSpecConsistency.h:34-39`). It regenerates expected rows inside the validation test only and must catch stale or missing rows, alias loss and backend disagreement. Production never runs this traversal.

Registry verdicts: keep `KernelSpecRegistry`, whose mutex guards real `add()` calls. `LegalizationTable` becomes build-time constant data. Keep `call_once` for `OpCategoryTable` and Triton `getOpTable()` for now, with build-time candidacy in a later phase. Keep `VulkanKernelEmitterCatalog`, whose magic-static init is already safe. Keep the Triton LLVM/MLIR mutexes and the singletons over live runtime state. The `call_once` comments at `OpCategoryTable.h:75-76` and `TritonIRBuilder.cpp:327-328` are stale.

### 1.6 Emitter declaration: one DSL, N independent backend translators (ADR-0137 §1.6)

`KernelSpec`, `RecipeSpec` and `TargetInfo` remain the declaration abstraction. The shared definition is the ADR-0116 kernel-expression DSL (`ExprGraph`/`ExprOp`, `ReductionTripleSpec`, `RecipeSpec`). Each backend owns exactly one standalone translator from it into its own dialect. There is no shared imperative interpreter with per-backend hooks. This replaces `emitKernelExpr()` and `MlirEmitPolicy` (`KernelExprMlirEmitter.h`, ADR-0116 Layer 2) as the general model. The reference is `StableHloKernelExprEmitter` (`graph/tpu/StableHloKernelExprEmitter.{h,cpp}`), which rejects unmappable nodes such as `ERF`.

Lanes: Triton emits TTIR via `mlir::OpBuilder` (reference lane, not reshaped). Vulkan emits linalg and arith; its `unaryCallbackFor`, `binaryCallbackFor` and `reductionCallbacksFor` (`VulkanOpLowerings.cpp:3904,5162,6096-6103`) become one ExprGraph walk in Phase 2+. CPU-MLIR emits arith, math, scf and memref. StableHLO emits raw HLO text. NVRTC/PTX emits CUDA C source text. MLX builds a lazy `mlx::core::array` graph with no text form. Metal is a Schedule and ReplayClass participant, not an emitter lane.

Translation contract, uniform across translators:

1. Total-or-reject per graph. The first unmappable node rejects the whole graph. Per-node fallback is banned.
2. Dtype promotion happens once, before translation (`KernelExpr.h:34-37`). The storage dtype is passed separately for `STORAGE_ROUND`.
3. Views are resolved by `ViewRecipe`/`ViewRecipeChain` before EXPR or REDUCE reaches a translator, unless `TargetInfo::supportsStridedOperands` is set.
4. Reductions emit `init`, `combine` and `finalize` as three separate calls.
5. The source defines no empty-input rule at the ExprGraph level. A new rule needs an explicit, reviewed `KernelExpr.h` change.

Parity is per lane: Triton TTIR, MLIR text, StableHLO HLO text and NVRTC C source are compared byte-for-byte. MLX uses numerical differential testing (`Compare{EXACT_LONG, EXACT_FLOAT, TOLERANCE}`). A hand-written op is deleted only after its lane's parity gate passes for that op, never in bulk.

**Implementation state:** Design only. `ExprGraph`, `ReductionTripleSpec`, `ViewRecipe`, `SegmentExecOutcome` and `GraphBackendResolver::lowerSegment` exist. `IslandCapturePolicy::partition()` exists but has no production callers for any backend. `SegmentSnapshot`, LIR, `RecipeSpec`, `TargetInfo`, the pass manager and `LegalizationTable` are new and unbuilt.

**Open work:** Decisions 2 and 3 and the section 8 edits to ADR-0135 are outside this part. The LegalizationTable generator and gates I13 and I14 are Phase 1 work. The empty-input rule and the `ViewRecipe` header move are pending.

**Rejected alternatives:** process-init `LegalizationTable`; op-codegen as the admission site; `call_once` or `-fno-threadsafe-statics` for `RecipeSpecRegistry`; a shared imperative interpreter with per-backend hooks; per-node silent fallback; bulk deletion of hand-written ops; a text-diff gate for MLX.

### Unit, Schedule and ReplayClass (ADR-0137 §1.7)

A `Unit` is the compiled and replayed element, a 1:1 rename of `GraphSegment`. A `Schedule` holds
`units` covering `[0, totalSlots)` with no gaps or overlaps. `ReplayClass` renames the existing
`SegmentExecOutcome` taxonomy and the `DspSegmentLifecycle.h` sub-kinds: `DIRECT_COMPILED`
(`markDirectGraphBackendCompiled`; MLIR-CPU, MLX, NNAPI, OpenVINO), `GRAPH_REPLAY` (`markCaptured`;
Triton, Vulkan, CUDA Graphs, NVRTC/PTX), `BACKEND_REPLAY_HANDLE` (`markBackendReplayHandleSealed`; TPU,
Hexagon), and `NATIVE_GAP` (not a `Unit`; `IslandRange{capture=false}`). `markFunctionalReplaySealed`,
`markZeroKernel`, `markNotFusible` and `markEmulatedSealed` are terminal outcomes decided once at
admission or first capture, not runtime bypasses.

**Metal is superseded.** The Phase 1 plan that wired `Schedule` to Metal (I15) must not be implemented.
`MetalReplayHandle` and the `kEngineMetal` lane are deleted (ADR-0141). `GEM_METAL` shares `GEM_MLX`'s
`ModeContract` and resolves to `MlxGraphBackend`.

### Drift recovery inside GRAPH_REPLAY (ADR-0137 §1.7)

The `DriftRecovery` enum is declared in `TargetInfo.h`. A backend tries these in order and falls through
only when address identity cannot be kept:

1. `ARG_REFRESH`: patch pinned pointer-table rows in place (Triton `refreshArgTablesForReplay`).
2. `BYTE_COPY`: copy fresh bytes into the captured buffer (Vulkan `tryRebindDriftedInput`).
3. `REBUILD`: full recapture (CUDA `replayMonolithicGraph`).

The ladder never crosses backends. `ModeContract::allowsFallback` stays `false` for every capturing mode,
and this must not be weakened.

### Lifecycle and drift routing

The authoritative state machine is `PlanLifecycle` (`DspGraphTypes.h`), not the flat `PlanPhase`.
`seal()` requires `pointersStableCount>=2`; replay is `phase==SEALED`. Segment-only drift (address drift
without a shape change) uses `invalidateSegmentCaptures` and keeps sibling `Unit`s sealed. A shape-key
mismatch uses plan-wide `unseal()` with `invalidateForRebuild`. `BindingTable` (R1) defaults to the
segment-only path and escalates only on a shape-key mismatch, never on address drift alone.

### Threads and emitters

Tier 0 artifacts are per plan; Tier 1/2 `ArtifactStore` entries are the only cross-thread caches. Each
backend keeps its own `ExprGraph` translator; no emitter code is shared.

**Implementation state:** `Schedule`, `Lir` and `RecipeSpec` are new headers that the source does not
state exist. `IslandCapturePolicy::partition()` has no production caller.
**Open work:** move `ViewRecipe.h` out of `graph/gpu/` (I12); put `KernelSpecPilots.cpp` under op-codegen.
**Rejected alternatives:** Metal as a fifth `ReplayClass`; keeping the `kEngineMetal` lane.

### 5. Compiler-style test design

- Golden LIR dumps: C++ gtest `LirGoldenDumpTest` with literal expected arrays, and no golden-file
  mechanism. One gtest per `LirPass`.
- New tests link the real implementation. `IslandCapturePolicyTests.cpp` tests an inline copy, not
  production code.
- `KernelSpecCatalogConsistencyTest` gains Triton, Vulkan, `RecipeSpecRegistry` and `CpuIRBuilder`/MLX
  legs, reusing the `KernelSpecCatalogIssue` shape.
- Lowering tests use `@EnumSource(GraphExecutionMode.class, ...)`. New `ReplayClass` tolerances are
  documented.
- Triton TTIR text diffs run only on ops certified KernelSpec-covered.
- New tests join the mandatory DSP core batch and are never run standalone.

### 6. Phase 1 increments

ADR-0135's table is the numbering authority. KernelSpec track: I1–I7 and I12. LIR track: I8–I11.
All are observe-only.

- I1: `ScalarParamSpec::required`, `KernelAccType`, legacy alias. `KernelSpec.h` is the one sanctioned
  header edit.
- I7: `RecipeSpecRegistry` mirrors `KernelSpecRegistry`. No `call_once`.
- I8–I10: `LirModule`, `LirPassManager`. `ViewRecipe.h` moves to `graph/lowering/`. Guard keys exclude
  plan-lifetime terms.
- I13–I14: build-time `LegalizationTable` artifact, diffed against the live contract. No runtime
  generation.
- I15: `Schedule` gains a `forMetal()` case. `metal.recorderAvailable` stays `false`.
- The one-op StableHLO `LirModule` moves to ADR-0135 Phase 3.

### 7. Open decisions, decided 2026-10-11 (ADR-0137 §7)

Decisions 2–4 supersede earlier text.

- Decision 2: `LegalizationTable` is built at build time, not at process init, because process-init cost
  scales with ops times backends.
- Decision 3: the ADR-0116 kernel-expression DSL is the single op definition. Each backend owns its
  translator.
- Decision 4: Metal/MLX `Schedule` wiring is in Phase 1, validated on macOS CI.
- Decision 5: ADR-0139 owns plan lifecycle and buffer ownership.

**Consequences:** No shared interpreter class, policy struct or hook table is added. Supersedes ADR-0061's
`ExecutionPhase` prose where it conflicts with `PlanLifecycle`/`SegmentPhase`.

**Implementation state:** Phase 0 restored `TestDspConfigurationMatrix`. The source does not state
completion of I1–I15.

**Open work:** The CUDA run of the matrix (8/8, 0 skipped) is a Phase 0 gate. I15 needs macOS CI.
`IslandCapturePolicy` tests must target production code.

**Rejected alternatives:** process-init `LegalizationTable`; one shared C++ interpreter class; deferring
Metal/MLX; a `call_once` fix for `KernelSpecRegistry`.

### The one row dispatcher (ADR-0137 Decision addendum)

Cited by the header comment of `graph/kernelspec/RowDispatch.h`, together with ADR-0141. ADR-0137's text
has no heading of this name; the statement below is that header's, read on 2026-12-11. There is one
table, the KernelSpec registry (`KernelSpecOpTable.cpp` rows), and one dispatcher, `RowDispatch.h`. The
dispatcher is the only code that reads a row's category or expansion fields to pick the row's program,
and the only code that selects a `KernelTemplates.h`, `MapTemplates.h` or `NormStageTemplates.h`
template for it. Backends lower: each registers its `KernelLane` tables (the `ExprOp` and `TensorOp`
translations) once and implements the minimal lane interface. The governing text is ADR-0141 (now ADR
0141), which supersedes ADR-0137 §1.6, §3 and §7 decision 3.

## Lowering Phases 2-7 Increment Plan (ADR-0138)

**Former status:** Proposed; design only. Extends the ADR-0135 Phase 2-7 outlines using the ADR-0137 types and
the ADR-0136 Triton contract. The plan lifecycle model is owned by ADR-0139.

The plan numbers increments `P2.n` to `P7.n` and never renumbers `I1`-`I12`. Each increment has an exit criterion,
a test and a benchmark gate. Rollback is `git revert` of the increment's merge commit; a flag-gated dual path is
never a rollback. Throughput gates use 250-token sweeps.

### Phase 2 - Admission (P2.1-P2.5)

- **P2.1 build-time table:** `LegalizationTable` is generated at build time by `codegen/op-codegen` as immutable,
  lock-free data, not computed at process init. TPU is pinned to `false`. A backend that silently defaults to
  `true` after a thrown admission call fails the build.
- **P2.2 resolver cascade:** `GraphBackendResolver::lowerSegment` reads the capability record before each
  `canResolveSegment`. A "false" short-circuits; a "true" still calls the live check.
- **P2.3 admitted means compiles:** `AdmissionCompilesInvariantTest` requires `compileSegment` to return an artifact
  or fail closed, never fall back silently. Gaps are fixed by making capability `false` at the admission source.
- **P2.4 fingerprint:** `dumpSegmentationFingerprint()` emits one `DSP_DIAG(SEGMENT)` line per unit and an
  FNV-1a-64 hash of the ordered units.
- **P2.5 gate:** qwen, gemma and lfm2-extract fingerprint diffs must be empty or explained.
- **Decided (ADR-0137 §7):** epilogues are referenced by `descriptorHash`; one `KernelExpr` DSL, six per-backend
  translators, no shared interpreter.

### Phase 3 - Elementwise skeletons (P3.0-P3.6)

Order: StableHLO, Vulkan, CPU-MLIR, NVRTC/PTX, Triton last. Each hand case is shadowed by the generated case behind
a per-op flag. Deletion needs N=3 green runs (recommended) and an unchanged or explained P2.4 fingerprint (P3.5).
Translators must pass `SpecOpParityTest` (I12). Triton needs byte-identical TTIR, or numeric parity plus a clean
sweep (ADR-0136 §D.5).

### Phase 4 - Reductions (P4.1-P4.4)

- **P4.1:** one accumulator policy per lane, read from `KernelAccType` on `ReductionTripleSpec`.
- **P4.2:** the bit-exact `rms_norm` tree is a fixture: `DspMixedPrecisionReplayTest` stays 43/43 and
  `TestLLMOpCorrectness` 26/26. A pass-count drop is a failure.
- **P4.3:** variance, arg-reductions and log-sum-exp use their ordered formula on every lane or report `false`. A
  plain sum is never substituted.
- **P4.4:** empty input: skip only when all outputs are empty; sum→0, product→1; `var`, `std` and mean of empty are
  NaN. Vulkan either enables `SignedZeroInfNanPreserve` or uses an explicit NaN path, recorded per spec.

**Implementation state:** Design only. The source records no landed increment in this part.
**Open work:** check UNVERIFIED anchors before their increment; Vulkan NaN choice per spec; ADR-0139
reconciliation for Phase 5.
**Rejected alternatives:** process-init table generation; one shared interpreter class; runtime native fallback on
admission gaps; flag-gated dual path as rollback.

### P4.5 Reduction test matrix (ADR-0138 P4.5)

`ReductionCrossLaneMatrixTest` wraps the P4.1-P4.4 lane tests as the Phase 4 exit gate. It covers storage-precision
loss, FLOAT32 cancellation, integer overflow, odd thread counts, mixed dtypes and scratch reuse.

### Phase 5 boundary (ADR-0138 Phase 5)

Phase 5 owns migration increments only; the lifecycle and `BindingTable` model belongs to ADR-0139. Increments that
need an open ADR-0139 choice say so. `BindingTable` is consulted at `CAPTURING → SEALED` and before each replay step,
never during capture.

### P5.1 and P5.2 Coherence and ARG_REFRESH reference (ADR-0138 P5.1, P5.2)

`BindingTable` replaces the Triton and Vulkan staleness checks with no behavior change; `BindingTableCoherenceParityTest`
must pass first. `refreshArgTablesForReplay`, `prepareAliasBindings` and `publishArgumentPointers` stay unmodified. The
coherence check calls `needsArgRefresh()`.

### P5.3 and P5.4 Scratch layers and Vulkan seal compile (ADR-0138 P5.3, P5.4)

`DspBufferColorMap` and Triton's alias arena stay independent fail-closed layers; merging them is rejected. Vulkan
compilation moves to the seal boundary with identical SPIR-V and `VkPipelineCache` output. The drift ladder
`DriftRecovery{NONE, ARG_REFRESH, BYTE_COPY, REBUILD}` never crosses backends.

### P5.5 Capture-admission invariant (ADR-0138 P5.5)

Nothing is captured in a replay range without a registered per-replay refresh. `isGapRangeCaptureSafe`
(`NativeDynamicShapePlan_gpubackend.cu:1693`) and each backend gate enforce it. It is not a 13th
`BufferPointerSnapshot` check, which detects drift only after the fact. The binding surface may consume this answer but
must never override it. The B.3, B.5c and B.6c gap-capture patterns must be rejected at admission.

### P5.6 to P5.8 Tests, counters, lane order (ADR-0138 P5.6-P5.8)

Each §C.1-C.6 item has a named test. Two `GRAPH_REPLAY` counters report fast-path hits and the `gapExec` share. Lanes
migrate Triton, Vulkan, CUDA Graphs, NVRTC/PTX, each as a revertable commit; no flag may keep both paths live.

### P5.9 and P5.10 Leases and fix-revert gate (ADR-0138 P5.9, P5.10)

A live D8 lease blocks capture admission and folds into the `BindingTable` fingerprint. `WORKSPACE_BORROWED` is not an
enum value. Reverting any of `1199fded8ec84032e37028328790521012e2d9eb`,
`c414f353103d90e4741ac58c66c4fb5db72142a2`, `6c182b3c22c4593d08bcb8322a66cd07641b4ccf` or
`374a69cd8d952f1ce206ea96e3ad4122a00858b5` must fail a Phase 5 test.

### Phase 6 ArtifactStore (ADR-0138 Phase 6)

One `get`/`put` façade covers the three caches, each keeping its own key. The plan-hash key never replaces Triton's
key. ABI bumps invalidate all tiers together; device-keyed Vulkan Tier 2 is never bundled into a portable SDZ artifact.

### Phase 7 KernelExpr translators (ADR-0138 Phase 7)

Each backend translates one `KernelExpr` definition; a shared interpreter class is rejected. Each translator is proven
against `SpecOpParityTest`. Open numerical contracts and HVX relu6 NaN handling stay unverified. The ADR-0136 §D.5
byte-identical rule does not apply to the Triton TTIR change.

**Implementation state:** The source records no increment as implemented; P5.1 is now schedulable.
**Open work:** Reconcile the "Depends on ADR-0139" lines once ADR-0139 lands; record the `CUDA_GRAPHS` baseline in
Phase 0; re-measure ADR-0136 §B.17.
**Rejected alternatives:** a separate lease query; one physical cache for the three tiers.

## Unified Plan Lifecycle and Array Management Across Lowering Backends (ADR-0139)

**Former status:** Proposed; design only.

`GraphNodePhase` (BUILDING, SEALED, FAILED) already underlies the plan, segment and slot lifecycles.
Three gaps remain: per-backend replay mechanisms, undeclared buffer ownership for backends that cannot
keep pointers stable, and six staleness detectors that agree only by convention. The decision keeps
this machine and makes backend capture and replay declared capabilities that it reads.

### Existing machine and fail-closed rules (ADR-0139 §1)

- `PlanLifecycle` stages are SLOT_BY_SLOT, SHAPES_FROZEN and REPLAY_BLOCKED. Frozen and replay paths
  must test `isInFrozenOrReplayState()`, not `isShapesFrozen()` alone.
- No call site outside `DspSegmentLifecycle.h` may write `compilationFailed`, `outcome` or
  `captureProducedNoKernels`.
- Fallback to `EMULATED_REPLAY` requires `ModeContract.allowsFallback`, which capturing modes leave
  false. Otherwise the segment calls `markFailed`; silent fallback is not permitted.
- Only `preExecutionRejection()` gates a retry on another backend. `BAD_GRAPH` is reserved for
  pre-execution rejection.
- `advancePlanPhase()` throws after `postFreezeExecCount >= 10` without REPLAYING. `demotePlanPhase()`
  always throws.

### Replay classes and drift recovery (ADR-0139 §1.2, §4)

ADR-0137's `ReplayClass` stays in `graph/lowering/TargetInfo.h`. `DriftRecovery` (NONE, ARG_REFRESH,
BYTE_COPY, REBUILD) is added as the sub-protocol of GRAPH_REPLAY. Each `Unit` carries a resolved
`DriftRecovery`, overridden per unit by the partitioner (CUDA mixes ARG_REFRESH and REBUILD). Each
backend has one declaration site, which ADR-0137 check I14 compares with the runtime copy.

### Buffer residency and ownership (ADR-0139 §2, §4)

`NDArray::prepareSpecialUse` and `registerSpecialUse` are the only sanctioned coherence path. Helpers
must not call raw `syncToDevice`, `syncToHost` or `tick*`. The proposed `BufferResidencyClass` has
POINTER_STABLE, TRANSIENT_PER_REPLAY, COPY_ON_CONSTRUCT and HOST_STAGED. Only POINTER_STABLE runs the
12-invariant `BufferPointerSnapshot` check, whose `validate()` throws with no slot-by-slot recovery.
PJRT, MLX, NNAPI and Hexagon are to be exempt by declaration.

### Plan cache and thread exit (ADR-0139 §2.5, §2.7)

`NativePlanCache::Key` is content-addressed and per thread; pinned plans are never evicted. CUDA
`thread_local` destructors make no CUDA calls. `drainRetiredThreadCudaHandles()` runs only from an
allow-list of live call sites, never from `CudaMemoryPool::orderStreamAfter()` or `free()`.

**Rejected alternatives:** a second five-value `ReplayClass` (duplicates ADR-0137's name); `partition()`
as CUDA's merge logic (it draws boundaries only).

**Implementation state:** `GraphNodePhase`, `PlanLifecycle`, `SegmentPhase`, `SlotPhase`, `ModeContract`
and `BufferPointerSnapshot` are implemented. `DriftRecovery`, `BufferResidencyClass` and the policy
defaults are design only. `partition()` is not wired for CUDA, Vulkan or Metal.

**Open work:** wire `partition()` into CUDA after `IslandCapturePolicyTests` tests the real code (needs
the 250-token gate); wire it for Vulkan and Metal; merge the six detectors (Hook A); move the 24 raw
coherence calls to prepare/register (Hook H) and fix `matrix_diag_part.cu`; audit Vulkan and Metal
thread exit (§12.5); decide `setCloseable(true)` constant-flag symmetry (§12 Q1).

### Ownership, aliasing and coherence (ADR-0139 §5)
`BufferOwnership`/`SlotBufferInfo` stay canonical for `POINTER_STABLE` backends. `VIEW_OF_SLOT` and `VIEW_OF_WEIGHT` buffers are never colored or freed independently; the parent's live range covers every view child. Releasing a frozen-address pin permits migration, never deletion of a `DataBuffer` still in use. Helpers must not call `syncToDevice`, `syncToHost`, `tickReadDevice` or `tickWriteDevice` directly; they use `NDArray::prepareSpecialUse`/`registerSpecialUse`. `BindingTable` is one type: each backend registers a fingerprint (shape, stride, dtype, address class) and declares a `DriftRecovery` (`ARG_REFRESH`, `BYTE_COPY`, `REBUILD`, `NONE`). It is consulted at `CAPTURING → SEALED` and before each replay step, never during capture. Read-only inputs are never borrowed as mutable scratch; scratch belongs to the plan instance.

### Named invariant (ADR-0139 §6)
A segment may move `CAPTURING → SEALED` only if every baked address is immutable for the plan (`BufferOwnership::WEIGHT` or `SlotPhase.isConstant`) or registered in the `BindingTable` with `DriftRecovery != NONE`. A `WORKSPACE` slot with an outstanding D8 lease satisfies neither and is rejected at admission.

### Thread safety (ADR-0139 §7)
`NativePlanCache::Key` is thread-keyed; two threads never share a compiled plan. `markCaptureBailout` is the capture-contention pattern every `usesGraphCapture` backend must implement. Thread-affine handles retire through `ThreadCudaHandleRetirement`; no backend API may run in a `thread_local` destructor. CUDA coverage is incomplete: `ContextBuffers::release()` still makes CUDA calls.

### Mapping existing types onto the model (ADR-0139 §8)
Canonical: `GraphNodePhase`, `BuildSubPhase`, `SegmentPhase`, `SlotPhase`, `PlanLifecycle`, `SegmentExecOutcome`, `GraphBackend`, `ModeContract`, `BufferOwnership`, `SlotBufferInfo`, `DspBufferColorMap`, `NativePlanCache::Key`, `IslandCapturePolicy` (stage-1 boundary pass; stage-2 merging stays backend-owned) and `getSegmentReplayMode()` (extended, not replaced). Delete after migration: `GraphSegmentExec::SegmentLifecycleState` (SLS) and its `// Legacy sync` writes; `isShapesFrozen()`-only checks (the accessor stays). `MetalReplayHandle` was deleted on 2026-11-07 under ADR-0141; `HexagonReplayHandle` is dead code.

### Invariants and tests (ADR-0139 §9)
`DspConcurrentPlanSharingTest#testOutputBufferIsolation` is the mandatory gate method. Proposed: a `BAD_GRAPH` returned after `executionStarted=true` is never retried on another backend, and each backend's buffer reuse matches its declared `BufferResidencyClass`. `SlotPhase::isConstant` survives backend warmup and unseals only on a genuine shape, dtype or storage change. Freeze and capture share one value-independence predicate. Backends without an ordered mixed lifecycle declare `requiresCaptureSafeNativeRanges`.

### Migration hooks (ADR-0139 §10)
Placement only; ADR-0138 sequences them. A: `BindingTable` replaces six staleness detectors. B: `IslandCapturePolicy::partition()` for Vulkan and Metal, CUDA last. C: `defaultReplayClass`, `defaultDriftRecovery`. D: `BufferResidencyClass`, gating `BufferPointerSnapshot::validate()`. E: the §6 invariant in `SegmentPhase::seal()`, after C. F: delete SLS last. G: wire or delete the dead replay handles. H: route the 24 raw coherence calls in 10 files through prepare/register. I: decide `setCloseable`/`setConstant` symmetry first.

**Implementation state:** Design only; adopting the model needs no immediate source change. Phase 0 CUDA SVD input-ownership fixtures pass, which verifies the fixtures, not the shared binder.
**Open work:** Hooks A–I and the proposed tests. Open: whether `setCloseable`/`setConstant` unpoisoning becomes automatic; wire or delete `HexagonReplayHandle`; Vulkan-before-CUDA order for Hook B; whether `TRANSIENT_PER_REPLAY` and `HOST_STAGED` stay distinct; whether Vulkan and Triton already serialize capture.
**Rejected alternatives:** a `WORKSPACE_BORROWED` enum value; a caller-side `dup()` as the read-only fix; a second capability-declaration mechanism beside `GraphBackendPlanningPolicy`/`ModeContract`/`IslandCapturePolicy`.
