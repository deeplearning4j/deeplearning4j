# ADR: Staged Lowering Pipeline and DSP Plan Integration

## Status

**Proposed — plan for review, no implementation (2026-10-10).** This ADR plans
the multi-stage lowering abstraction whose stage names ADR-0116 introduced
("Staged lowering pipeline": S1 semantics, S2 schedule, S3 emission, S4 target
passes) but did not define. Nothing in the Decision section is built. Phase 0
lists the defects that must be fixed first so that every later phase starts from
a consistent baseline.

## Date

2026-10-10

## Context

### What ADR-0116 covers, and what it leaves out

ADR-0116 gives each op one authored definition (`KernelSpec` + `KernelExpr`).
That settles *what an op computes*. It does not say how a lowered kernel fits
into DSP:

- when it may be compiled;
- what it binds to;
- who owns the compiled artifact;
- how replay refreshes it;
- how it is cached and shipped.

That plumbing is where most backend code lives, and every backend re-implements
it:

| Concern | Separate implementations today |
|---|---|
| Op math | At least six copies of the native `sd_*` helpers: Vulkan, `CpuIRBuilder`, `MLIREngine`, `MlxIRBuilder`, OpenVINO `ovSd*`, and `KernelExpr`. NVRTC, PTX and Triton restate the same constants (SELU, 1.702, 0.2/0.5). |
| Admission | About ten sources: op traits, `OpCategoryTable`, Triton `buildOpTable`, the Vulkan and oneDNN hash catalogs, the OpenVINO / NNAPI / Hexagon name lists, and TPU `canLowerSlot`. |
| Op key | Op name (Triton, NVRTC, PTX, CPU-MLIR, MLX, OpenVINO, NNAPI); descriptor hash (Vulkan, oneDNN, TPU, KernelSpec); legacy family + opNum (Vulkan, and NVRTC/PTX special cases). |
| Binding ABI | Six shapes, one per bullet below the table. |
| Coherence | Triton, NVRTC and PTX run prepare/register on every call. Vulkan syncs at record time. TPU and NNAPI do host sync/tick. CPU-MLIR, MLX and Hexagon do nothing. |
| Compile timing | Triton, NVRTC, PTX: at seal. CPU: calibration before the first execution. Vulkan: while the command buffer is recorded. Hexagon: precompile or AOT load. |
| Artifact caches | About seven disk layouts under `~/.kompile/cache`, plus process-lifetime singleton maps. Keys variously include or omit device, arch, toolchain and slot range. |
| Replay | Four behaviours (arg refresh, byte-copy refresh, rebuild on drift, backend handle), each coded inside its backend. |

The six binding-ABI shapes:

- runtime layout parameters (NVRTC/PTX `JitDims`);
- baked strides plus device arg tables (Triton);
- the whole `VkBuffer` with a baked offset and strides (Vulkan);
- a flat rank-1 memref (CPU-MLIR);
- a copy taken at compile time (MLX);
- positional `void*` with no layout at all (Hexagon).

The Vulkan rewrites that keep recurring come from both halves:

- **Math half.** Each new elementwise op needs a recipe, a C++ callback in
  `unaryCallbackFor` / `binaryCallbackFor`, and sometimes a new pattern.
- **Plumbing half.** Vulkan sits outside `GraphBackend`, compiles during
  recording, and has its own admission, binding, staging and replay code.

Unifying only the math (ADR-0116 alone) would leave the plumbing duplicated.

### DSP constraints any lowering must respect

1. **Lifecycle.** The phases run `SLOT_BY_SLOT` → `SHAPES_FROZEN` →
   `REPLAYING` (`graph/DspGraphTypes.h:583-684`). Compiling in `REPLAYING`
   without shape drift is a COMPILE_VIOLATION
   (`impl/NativeDynamicShapePlan_gpubackend.cpp:572-586`,
   `impl/NativeDynamicShapePlan_segments.cpp:1386-1397`).
2. **Freeze resegments.** With `freezeMergeSegments` (the default),
   `phaseFreeze` calls `resegmentForFreeze` / `mergeSegments`
   (`impl/NativeDynamicShapePlan.cpp:5620`, `9911-9915`), then
   `invalidateCompilation` (`:5668`). Anything compiled before freeze may belong
   to a segment that no longer exists.
3. **Pointer stability.** `BufferPointerSnapshot` checks 12 invariants on every
   frozen execution (`graph/SlotBufferOwnership.h:228-340`). `writeOutputSlot`
   throws "LIFECYCLE VIOLATION" when a slot pointer is replaced in the frozen
   phase (`impl/NativeDynamicShapePlan.cpp:1148-1289`).
4. **Buffers.**
   - Warmup allocates every slot (`impl/NativeDynamicShapePlan_slotexec.cpp:6134-6167`).
   - Coloring runs after freeze and excludes views, view parents and requested
     outputs (`graph/DspBufferColorMap.h`).
   - A protection pass disables unsafe in-place fusion (`_slotexec.cpp:2022-2092`).
   - External inputs written in place are copied back after replay
     (`impl/NativeDynamicShapePlan_cudagraph.cu`, around 3900-3989).
5. **Per-thread plans.** The thread id is part of the `NativePlanCache` key
   (`graph/NativePlanCache.h:74-79`). `PlanDefinition`, which includes slot
   liveness, is immutable and shared across threads.
6. **Two-phase failure.**
   - A backend may return `BAD_GRAPH` only before work starts
     (`graph/GraphBackend.h:358-360`).
   - Failure after work has started, or of a committed artifact, is final
     (`_segments.cpp:1178-1218`).
7. **Mixed segments.** Ops that a backend does not lower run through the
   `NativeSlotExecutor` and must be audited as `isNativeHandled`
   (`_segments.cpp:1468-1531`).
8. **Device moves.** `CAPACITY_SHIFT` can move a slot to another device during
   warmup (`_slotexec.cpp:6168-6224`).
9. **Segment key.** `computeSegmentShapeKey` (`_segments.cpp:643-905`) has two
   paths.
   - What it hashes: op hash, every i/t/b/d/s argument, the requested-output
     set, and input shape, strides, order and dtype.
   - What it leaves out: element offset, output layouts, device, arch and
     toolchain.
   - It also mixes in `startSlot` / `endSlot`. That ties the key to one plan's
     numbering, so equal segments in different plans never share artifacts.

### Op identity and eager execution today

Verified 2026-10-10:

- **Four op keyings.**
  1. The name string: `OpCategoryTable`, Triton `buildOpTable`, the OpenVINO / NNAPI / Hexagon sets, Java `opName()` and the Kotlin codegen DSL.
  2. The descriptor hash, which is `HashHelper::getLongHash(name)` (`OpDescriptor.cpp:38`): `OpRegistrator::_helpersLH`, the Vulkan catalog, `KernelSpecRegistry`.
  3. Legacy (family, opNum): `PlatformHelperLegacyEntry`, used for raw transform and reduce3 kernels that are not `DeclarableOp`s.
  4. The op-local trait bitmask (`addTraits`).

  `KernelSpec` is consumed only by TPU (`StableHloGraphLowering.cpp:197`) and the consistency test.
- **A second op-math encoding.** The native `FusionPass` (`graph/impl/FusionPass.cpp`) runs at plan build and again at freeze (`NativeDynamicShapePlan.cpp:2866`, `:5487`). It rewrites slot chains into `fused_elementwise_chain` with `FUSED_*` opcodes (`helpers/fusedElementwiseChain.h`). Each of these interprets those opcodes separately:
  - the CPU helper and the CUDA helper;
  - Vulkan (`VulkanOpLowerings.cpp`);
  - MLX and NNAPI;
  - the megakernel interpreter.

  `TritonIRBuilder_analysis.cpp:362` re-detects FusionPass's softmax pattern on its own. The Vulkan `FUSED_ROUND` defect is one result: it is a different copy of the math from Vulkan's `round` op.
- **Eager dispatch.**
  - The chain: `DeclarableOp::execute` (`DeclarableOp.cpp:1031`) → `KernelDispatchHelper::dispatchWithAutoTune` (`:1153`). The engine order is fixed: CPU, oneDNN, ARM, Accelerate, MLIR, MPS (`KernelSelectionEnvironment.cpp:240-253`). Each candidate runs its `PLATFORM_CHECK`; if none accepts, the op runs `validateAndExecute`.
  - **DSP gap ops go through the same dispatch.** `platformExecuteSlot` calls `op->execute()` (`cpu/NativeDynamicShapePlan_cuda_stubs.cpp:720-725`).
  - **Eager helpers and graph backends never share admission or math.**
    - oneDNN matmul admits int8 eagerly but the graph catalog accepts F32 only.
    - ACL eager checks dtype, but `AclGraphBackend` matches on op name.
    - `rsqrt` is `math.rsqrt` in eager `MLIREngine` and `1/sqrt` in `CpuIRBuilder`.

## Decision

### 0. The model: DSP is a tiered JIT; lowering is a retargetable compiler

The pieces already exist, under backend-specific names. Calling them by their
compiler names makes it clear which parts are shared and which belong to a
target.

| Compiler concept | DSP today | Owner |
|---|---|---|
| Interpreter, and the semantic oracle | `SLOT_BY_SLOT`: `NativeSlotExecutor` → `DeclarableOp::execute` with eager platform helpers | DSP |
| Profiling tier | Warmup records shapes, pointer stability and capacity shifts | DSP |
| Optimizing tier | Freeze → resegment → `compileAndSealSegments` | DSP drives; the compiler compiles |
| Speculation guards | Shape key plus `BufferPointerSnapshot` | DSP checks; the compiler declares |
| Deoptimization | Drift → unseal → native re-warmup → recompile. Compiling without a failed guard is COMPILE_VIOLATION. | DSP |
| Runtime call from compiled code | A native gap: `isNativeHandled` audit, or a `REPLAY_UNIT_GAP` | Compiler emits; DSP executes |
| Offload partitioning (TVM BYOC, XLA) | `buildSegments` choosing a backend by priority | DSP forms; the compiler answers legality and cost |
| Compilation unit | A segment after freeze-time resegmentation | — |
| IR | **None today.** Every backend walks `NativeSlot[]` directly. | New: LIR (§0.2) |
| Legalization (LLVM `setOperationAction`, MLIR `ConversionTarget`) | About ten admission sources plus compile-time rejects | New: one table per target |
| Instruction selection | Triton category emitters, Vulkan callbacks, NVRTC strings, `CpuIRBuilder`, `MlxIRBuilder`, `HloIRBuilder` | One emitter per IR family |
| Code generation | Triton passes → cubin/HSACO/SPIR-V; nvrtc; MLIR→SPIR-V; MLIR→LLVM; PJRT; NNAPI; OpenVINO | Per target toolchain |
| Object cache | `ttir_*`, Vulkan Tier 1/2, Hexagon AOT, driver caches | `ArtifactStore` (§8) |
| Calling convention | Six binding ABIs (Context) | `BindingDescriptor` → `BindingTable` (§2, §9) |
| Relocation model | Replay classes (§10) | Shared runtime |
| Linker | Composite replay schedule: islands, gaps, merged captures | DSP replay engine |
| Loader | Loaded handle per device (CUmodule, VkPipeline, PJRT executable) | `ArtifactStore` lease |

Two things are missing, and they are the root of the duplication:

- **an IR between the plan and the targets;**
- **a legalization table that both admission and compile read.**

Everything else is reorganization.

Precedents:

- IREE: flow dispatch regions → stream scheduling → HAL executables plus command buffers. Its HAL is the "recorder" model Vulkan uses.
- TVM BYOC: annotate → merge → partition → external codegen.
- LLVM's legalize → select → schedule → emit split.

#### 0.1 Pipeline

```
DRIVER (DSP)            plan build ─ warmup ─ freeze/resegment ─ seal ─ replay ─ drift
                                                    │                       ▲
                                                    ▼                       │ guards
FRONTEND   [shared]     segment ──► LIR  (ops resolved through the op registry)
MIDDLE-END [shared]     canonicalize ► decompose ► verify ► layout/view folding
                        ► escape analysis ► verify
TARGET     [shared algorithm, per-target data]
                        legalize(T) ► group/fuse(T cost) ► schedule(T) ► verify
EMISSION   [per IR family]   MLIR values │ C source │ StableHLO │ library graph
CODEGEN    [per target]      toolchain ► artifact + guard set + ABI
LINK/LOAD  [driver + store]  ArtifactStore lease ► replay schedule (units + gaps)
RUNTIME    [shared]          bind (ABI) ► coherence ► launch / replay (relocation model)
```

This is §1's stage table regrouped:

| Here | §1 |
|---|---|
| Frontend | S0 |
| Middle-end | S1 |
| Target | S2 |
| Emission | S3 |
| Codegen | S4 |
| Runtime | R1, R2 |

#### 0.2 LIR: the shared IR

LIR is a plain C++ data structure under `graph/lowering/`. **It does not depend
on MLIR**, because NVRTC/PTX, MLX, OpenVINO and NNAPI builds must not pull in
MLIR (NVRTC and PTX exist as light-dependency lanes; decision 4). MLIR is one
emission family, not the IR.

- **One function per compilation unit.**
  - Arguments are the segment's input bindings. Each carries its `BindingDescriptor` (§2) as argument attributes.
  - Results are the escaping values.
  - Every value records the plan slot that produced it, for diagnostics and gap execution.
- **Op kinds:**

| Kind | Payload | Today's equivalent |
|---|---|---|
| `EXPR` | `KernelSpec` body (`ExprGraph`) plus resolved scalars | Per-backend elementwise emitters |
| `REDUCE` | Spec triple {init, combine, finalize} plus `AccT` and axes | Triton reduce emitters, Vulkan `reductionCallbacksFor` |
| `STRUCTURAL` | Recipe id plus attrs, with optional prologue/epilogue `EXPR`s | matmul, attention, conv, norms, RoPE, sort, sampler |
| `VIEW` | An affine index map on its operand: reshape, permute, slice, expand | `VIEW_OF_SLOT` ownership and per-backend stride handling |
| `OPAQUE` | Op key only | Anything without a definition; can only become a gap |

- **Values** carry three dtypes, kept separate (storage, compute, accumulator), plus a layout: shape, strides, offset, order.
- **Frontend rules:**
  - Ops are looked up by descriptor hash, then by legacy (family, opNum) (decision 6).
  - Missing scalars take the spec default. A missing required scalar rejects the op; no backend applies its own default.
  - **`fused_elementwise_chain` expands back into `EXPR` ops.** Backends never see `FUSED_*` opcodes, and the middle-end's grouping re-fuses them. This retires one whole math encoding from the compiled lanes. The CPU/CUDA helpers stay, because the interpreter still runs the fused op.
  - `FusionPass` and `GraphOptimizer` stay as source-level rewrites before the compiler. Any fused op they create needs a spec or a recipe, or it is `OPAQUE` in every compiled lane.

#### 0.3 Middle-end passes: written once, run for every target

Each pass is LIR → LIR. The verifier runs after every pass, and with `-Dnd4j.dsp.diagnostics=COMPILE` at `full` level each pass dumps its result under a stage tag.

| Pass | What it does | Replaces |
|---|---|---|
| Canonicalize | Turn legacy keys into spec ops; resolve scalar defaults; normalize commutative operand order | Recorder, NVRTC/PTX and MLX defaults (Phase 0 #3) |
| Decompose | Expand composites into `EXPR`/`REDUCE` — softmax into max/sub/exp/sum/div, logsumexp, variance — when the spec defines a decomposition | Triton's own softmax re-detection; per-backend composite emitters |
| Layout and view folding | Compose `VIEW` chains into one index map per access | Vulkan patterns that ignore indexing maps; per-backend stride code |
| Escape analysis | Mark which values leave the unit (used outside the segment or requested). DSP still allocates every slot; whether a non-escaping value is stored is a schedule decision. | Ad hoc per-backend store decisions |
| Alias legality | Apply the in-place protection and color-group rules from the descriptors | `NativePlanCompiler.cpp:933` post-pass, re-checked per backend |

The escape-analysis rule must be checked against today's Triton sections (whether they store non-escaping intermediates) before Phase 3 relies on it.

#### 0.4 Targets are data plus a small interface

A target is a `TargetInfo`, a `LegalizationTable`, an IR family, and a toolchain hook.

`TargetInfo` lists:

- dtype support by op class;
- layout capability: strided, offset, maximum rank, contiguous only;
- memory spaces;
- precision primitives: libdevice, ocml, GLSL/SPIR-V, libm;
- launch model and scratch model;
- compile timing (§6);
- replay class (§10);
- artifact format;
- baked-or-runtime choice per binding kind;
- **guard policy**: which binding facts its code specializes on.

**Legalization** looks up (op key, dtype signature, layout class) and returns one action, in the style of LLVM's `LegalizeAction`:

| Action | Meaning | Example |
|---|---|---|
| `LEGAL` | Emit directly | `add` f32 on every target |
| `PROMOTE(dtype)` | Compute in a wider type, store in the declared one | bf16 on Vulkan; f16 compute where the spec allows it |
| `EXPAND` | Use the spec's decomposition, then legalize again | softmax on targets with no native softmax |
| `CUSTOM(recipe)` | Use a structural recipe | matmul → cuBLAS/WMMA/MPS recipe |
| `GAP(reason)` | Runtime call into the interpreter | PTX transcendentals; ops with no spec |
| `REJECT(reason)` | This target cannot form the unit | A gap on a target that has no mixed units (Vulkan fails closed; ADR-0110) |

For expression and reduction ops the table is **generated** from the spec plus `TargetInfo`. Hand entries exist only for `CUSTOM` recipes.

**Generation is build-time from I13 onward** (ADR-0137 §1.5). The generator consumes immutable authored-contract snapshots and this build's admitted backend facts, then emits constructor-free immutable rows through canonical build dependencies. Existing `HAVE_*`/`SD_*` facts supply backend admission metadata. There is no process-init stand-in, even in observe-only mode. I14 compares the actual generated artifact with test-only regeneration; Phase 2 activates admission consumers rather than moving generation out of startup.

**Admission and compile read the same table, so "admitted means it compiles" holds by construction.** That closes Phase 0 #2 structurally, not by patching NVRTC/PTX.

The partitioner (`buildSegments`) asks each candidate target to legalize a range. Formation constraints and priority (later the ADR-0103 auction) pick among them. DSP keeps ownership of segmentation.

Eager platform helpers are the interpreter's per-op fast paths, not compiler targets. They read the same op definition and the same capability data:

- `PLATFORM_CHECK` becomes a query of that engine's table;
- eager `MLIREngine` and DSP CPU-MLIR become one target, used per op and per segment;
- this removes the eager/graph splits listed under "Op identity and eager execution today".

#### 0.4.1 Emitter declarations

No backend declares which ops it supports. Each declaration is made once, and
targets supply only data and emitters:

| Declaration | Declared once, by | Contents | A target supplies |
|---|---|---|---|
| Expression / reduction op | `KernelSpec` (ADR-0116) and the op descriptor | Operands, dtype mask, scalar specs with defaults, `ExprGraph` or {init, combine, finalize}, `AccT` rule, decomposition | Nothing per op. The table entry is generated from spec × `TargetInfo`. |
| Structural recipe | `RecipeSpec`, keyed by recipe id | Operand roles with dtype masks and layout requirements, attribute schema with defaults, accumulation contract, prologue/epilogue hook points, the descriptor hashes that map to the recipe | A `RecipeImpl` record: recipe id, the dtype signatures and layout classes it accepts, an emitter function, scratch and launch requirements |
| Target | `TargetInfo` | §0.4 facts | — |

Rules:

- **A `RecipeImpl` is data plus one function.** Admission reads its accepted
  signatures; it never runs the emitter to discover support. A recipe a target
  does not register legalizes to `GAP` or `REJECT`, never to a backend default.
- **A `RecipeImpl` may not narrow the spec silently.** Any dtype, layout or
  attribute it does not accept is a declared rejection with a reason, reported
  by the catalog gate.
- **Epilogues come from S1.** A recipe that accepts an epilogue takes an `EXPR`
  from the spec; it does not re-implement activations.
- **One registry per kind.** `KernelSpecRegistry` (ADR-0116) and a
  `RecipeSpecRegistry` are the only places op semantics live. Today's Triton
  `buildOpTable`, the Vulkan emitter catalog, the NVRTC/PTX name chains, the
  CpuIRBuilder/MLX chains, the OpenVINO/NNAPI/Hexagon name lists and TPU
  `canLowerSlot` become generated views over these registries plus
  `RecipeImpl` records.
- **Eager helpers use the same records.** `PLATFORM_CHECK` for oneDNN, ACL,
  cuDNN and MIOpen queries the engine's `RecipeImpl` or generated entry, not a
  hand-written condition list.

The Phase 1 catalog gate compares every existing source against these
registries before anything is replaced.

#### 0.5 Guards: what a compiled unit specializes on

Each compiled unit declares a **guard set**: the binding facts it baked.

| Target | Guard set |
|---|---|
| Triton | Strides, rank, dtype. Not the offset: it receives offset-shifted pointers through arg tables. |
| Vulkan | Offset as well, because the offset is baked into the memref. |
| NVRTC/PTX | dtype and rank only; layout arrives at runtime in `JitDims`. |

- **The artifact key** is a hash of the canonical LIR restricted to the guarded facts, plus target, toolchain and caps. It replaces §2's single shared key.
- **Effect on offsets.** Pointer-passing lanes never drift on an offset change. Baking lanes always do. This settles Phase 0 #12 without adding offset to a key that every lane shares.
- **Checking.** DSP checks the union of the guards of the units it is about to replay (cheap; it is today's snapshot check, scoped). A failed guard is drift → deopt. ("Deopt" is this ADR's informal name for `PlanLifecycle::unseal()` / `SegmentLifecycle::invalidateForRebuild()`. It is not an enum value in ADR-0061 or in the code.)
- **Vulkan raw addresses.** If the Vulkan `SOURCE_VARIABLE` path really exposes raw addresses, they join the Vulkan guard set. That is still unverified.

#### 0.6 Linking and relocation

- **Linking is DSP's job.** Compiled units and gaps are stitched into the replay schedule: islands, gaps, merged captures (`buildCompositeReplaySchedule`).
- **Partitioning has two stages, and only the first is shared** (ADR-0139 §4).
  - *Stage 1, island boundaries.* `IslandCapturePolicy::partition()` (`IslandCapturePolicy.h:197`, `impl/IslandCapturePolicy.cpp:72-137`) is backend-neutral. It has CUDA, ROCm and Metal profiles (`forMetal()` is undocumented). It becomes the one stage-1 boundary pass every replay engine uses.
  - *Stage 2, merging.* Merging captures across capture-safe gaps is CUDA-only and stays backend-owned. That is `gpubackend.cu:5352-~5910`, gated by `isGapRangeCaptureSafe` at `:1693`, with `mergedGroupId` assigned at `:5665`, `:5783-5790` and `:5850`.
  - *Current state.* `partition()` has no production callers. The HIP scaffold that once called it was removed under Phase 0 #11. CUDA's boundaries come from `TritonGraphBackend::getGapSlots` via `buildCompositeReplaySchedule` (`gpubackend.cu:1801-1908`). `tests_cpu/layers_tests/IslandCapturePolicyTests.cpp` copies the implementation inline (`:132-188`) instead of linking it, so it does not test production code; fixing that is the first step.
  - *Wiring order.* Vulkan/Metal come first and CUDA last. CUDA moves only after its stage-1 boundaries match today's Triton island/gap split exactly and the 250-token benchmark gate passes. Triton's split is the reference behaviour.
- **Replay classes are relocation models.** ADR-0137's `ReplayClass` plus ADR-0139 §4's `DriftRecovery` is the one definition, and both live in `graph/lowering/TargetInfo.h`. The shorthand below names their combinations:

| Shorthand | `ReplayClass` | `DriftRecovery` | Relocation model |
|---|---|---|---|
| `DIRECT` | `DIRECT_COMPILED` | `NONE` | Position-independent: addresses are passed on every call |
| `ARG_REFRESH` | `GRAPH_REPLAY` | `ARG_REFRESH` | Patch the relocations in place (arg-table rows) |
| `BYTE_COPY` | `GRAPH_REPLAY` | `BYTE_COPY` | Fixed addresses; data is copied in |
| `REBUILD` | `GRAPH_REPLAY` | `REBUILD` | Relink |
| `BACKEND_HANDLE` | `BACKEND_REPLAY_HANDLE` | `NONE` | An opaque loader |
| — | `NATIVE_GAP` | `NONE` | Not relocated; the interpreter runs it per step |

The class is a property of the target plus the schedule, declared at codegen, never inferred at runtime. Each backend declares a default once, through `GraphBackendPlanningPolicy`'s `defaultReplayClass` and `defaultDriftRecovery`. The compiled `Unit` carries the resolved pair. For example, CUDA composite islands resolve to `ARG_REFRESH` while merged groups resolve to `REBUILD`. I14's diff leg asserts that `TargetInfo` and the policy agree.

#### 0.7 What each backend keeps, and what it gives up

| Component | Shared (written once) | Per target (kept) |
|---|---|---|
| Op math | `KernelSpec` / `ExprGraph` | Nothing for expression ops; structural recipes |
| Admission | Generated legalization table | `TargetInfo` facts, `CUSTOM` entries |
| Fusion and grouping | Grouping algorithm, alias legality | Cost model and limits (Triton sections, Vulkan one dispatch per op) |
| Emission | The `ExprGraph` DSL itself, one definition per op, and the translation contract (total-or-reject, ADR-0137 §1.6) | Its own translator from the DSL into its emitter dialect, plus precision primitives |
| Codegen | — | Toolchain |
| Cache | `ArtifactStore` tiers and locks | Artifact format |
| ABI and coherence | `BindingTable`, prepare/register | Memory-space mapping |
| Replay | Address hash, staging, write-back, generations | Relocation class |

There is no shared interpreter class. Emission is **N independent, backend-owned translators from one shared `ExprGraph` DSL** (ADR-0137 §1.6). Duplication is removed by sharing the definition, not the translation code. `StableHloKernelExprEmitter` is the reference shape: its own class, its own target syntax, and an explicit rejection of any node it cannot map.

Per backend, today's code moves as follows:

- **Triton** (reference lane; its shape is preserved, ADR-0136):
  - `buildOpTable` / `OpCategoryTable` → its legalization table;
  - `identifySections` → its cost model;
  - category emitters → Triton's own `ExprGraph`→TTIR translator, one op at a time, with byte-identical TTIR (Phase 3);
  - `TritonTargetDispatch` → codegen;
  - arg tables → the shared `ARG_REFRESH` implementation, extracted from Triton without rewriting it (ADR-0138 P5.2).
- **Vulkan:**
  - the catalog → its table plus `CUSTOM` recipes;
  - the per-op lambda bodies in `unaryCallbackFor` / `binaryCallbackFor` / `reductionCallbacksFor` → one Vulkan-owned `ExprGraph`→linalg+arith walk, with the hand-written arms deleted after parity (ADR-0138 P3.1);
  - `VulkanPipelineCache` → codegen plus Tier 1/2;
  - the recorder → linker plus `BYTE_COPY`.
- **NVRTC/PTX:**
  - `jitCanFuseSegment` plus `jitValidateFloatTensorBindings` → the table;
  - the `NvrtcEagerMath.h` strings → the NVRTC/PTX-owned `ExprGraph`→CUDA C source translator.
- **CPU-MLIR:** its name sets → the table; `CpuIRBuilder` → its own `ExprGraph`→arith/math/scf/memref translator. It shares dialects with Vulkan but is independently owned.
- **MLX, TPU, NNAPI, OpenVINO, Hexagon:** their name sets and `canLowerSlot` → tables; each IR builder → that backend's own translator (Phase 7). TPU's `StableHloKernelExprEmitter` already is one.
- **Metal:** emits no kernel math. It is a `Schedule`/`ReplayClass` participant only (ADR-0137 §1.7, I15).

#### 0.8 Testing it like a compiler

- **Verifier:** structural checks after every pass. Failure is a hard error with the pass name.
- **Golden LIR dumps:** canonical LIR and the legalization outcome per unit, for the model segmentations (qwen, gemma, lfm2-extract). This is the Phase 2 gate.
- **Differential testing against the interpreter:** this is the parity harness (Phase 1). The interpreter (native as compiled) is the oracle for every target, Triton included.
- **Table tests:**
  - each generated legalization table is checked against `KernelSpecCatalogConsistencyTest`;
  - each `CUSTOM` entry needs a parity case.

### 1. Seven stages: one input contract, four compile stages, two runtime stages

```
DSP plan ─► S0 Snapshot ─► S1 Semantics ─► S2 Schedule ─► S3 Emission ─► S4 Target compile
                                                                                  │
            R2 Capture/Replay ◄─ R1 Bind (every call) ◄─ loaded artifact ◄────────┘
```

| Stage | Input | Output | Depends on | Shared or per backend |
|---|---|---|---|---|
| **S0 Snapshot** | A frozen segment range | `LoweringSegment`: per-slot op refs and args, plus a `BindingDescriptor` per binding | Plan bytes, freeze segmentation, layouts | Shared; DSP owns it |
| **S1 Semantics** | `LoweringSegment` | Per slot, one of `EXPRESSION(spec)`, `REDUCTION(spec)`, `STRUCTURAL(recipe)` or `NATIVE_GAP(reason)`, with scalars resolved | Op identity and args only; no shapes | Shared |
| **S2 Schedule** | S1 result, layouts, backend policy | `ScheduledSegment`: grouping, baked/runtime choices, precision, launch geometry, scratch requests, replay class, artifact key | Shapes, layouts, device caps | Schema shared; values per backend |
| **S3 Emission** | `ScheduledSegment` | Deterministic module text or graph recipe | S2 only | Skeleton shared per IR family; policy per backend |
| **S4 Target compile** | S3 output | Target artifact plus a loaded handle per device | Toolchain, arch | Per backend, behind one `ArtifactStore` |
| **R1 Bind** | Loaded handle plus live slot arrays | `BindingTable` (addresses, runtime layouts and scalars), plus coherence | The current call | Shared; driven by memory space |
| **R2 Capture/Replay** | `BindingTable` | Replay handle | Replay class | Shared invalidation; refresh per class |

S0, R1 and R2 are new relative to ADR-0116. They are where the plan lifecycle
meets lowering, and most of this ADR specifies them.

### 2. S0: the segment snapshot (the contract between DSP and lowering)

DSP hands lowering a description, never pointers.

**Per slot:**
- descriptor hash, plus legacy (family, opNum) where one applies;
- i/t/b/d/s args;
- input and output dtypes;
- the resolved `opTraits_`, including the dynamic adjustments
  `NativePlanCompiler` makes (for example, clearing `OP_TRAIT_DATA_DEPENDENT` on
  3-input `where`).

**Per binding, a `BindingDescriptor`:**

| Field | Where it comes from today |
|---|---|
| Role: placeholder input, variable input, frozen constant, weight, segment-internal, segment output, requested output | `markExternalInputPlaceholder` / `markExternalInputVariable`, `detectFrozenConstants`, the requested-output set |
| Ownership: `SLOT_OWNED`, `VIEW_OF_SLOT`, `VIEW_OF_WEIGHT`, `WEIGHT` | `SlotBufferOwnership.h:39-46` |
| Layout: dtype, shape, strides, element offset, order, empty | shapeInfo |
| Aliasing: in place of input k, view of slot s, color group | In-place pass, view tags, `DspBufferColorMap` |
| External input written in place (needs write-back after replay) | `computeExternalInputsWrittenInPlace` (`_slotexec.cpp:1524`) |
| Escapes the segment (used outside it, or requested) | Slot wiring |
| Device | Slot device |

**Rules:**

- **S0 runs after freeze-time resegmentation.** Compiles that happen before
  freeze (`precompilePlan`, CPU calibration) build S0 from the pre-freeze range.
  After freeze their artifacts are reused only through the content-addressed
  store (§8), never by slot range.
- **Keys are per target, built from S0 and the target's guard set (§0.5).**
  - The shared part covers slot op refs and args, binding dtypes and ranks, and
    the requested outputs.
  - Each target adds only the facts its code bakes: strides, offset, output
    layouts.
  - This replaces the two paths in `computeSegmentShapeKey`.
  - It drops `startSlot` / `endSlot`, so the same segment in two plans gets the
    same key.
  - Element offset is **not** added to a shared key. Triton, NVRTC and PTX
    receive offset-shifted pointers; a shared offset term would make them drift
    and recompile for no reason.
- **In v1, lowering never changes which slots DSP materializes.** Fused internal
  slots keep their buffers. Eliding them is a separate later decision, because a
  drift re-warmup runs those slots natively again.

### 3. S1: resolving semantics

- **Keys.** The primary key is the descriptor hash. A second key, (family,
  opNum), covers legacy transform, scalar and pairwise ops: `mish`, `gelu`,
  legacy scalar relu, scalar pow #31, ClipByValue #19. This closes ADR-0116's
  open legacy-keying item and matches how the Vulkan catalog already keys legacy
  ops.
- **Scalars.** Each `ScalarParamSpec` is resolved from the slot's tArgs or from
  the spec default. The spec is the only place defaults live. A missing required
  scalar rejects the op at admission; no backend applies its own default. This
  removes the default drift in NVRTC/PTX, the Vulkan recorder and MLX.
- **Empty inputs.** The spec declares what an op writes when an input is empty;
  no backend decides for itself. The kernel is skipped only when *every* output
  is empty too. Ops with a non-empty output on empty input must run:
  `size`, `rank`, `shape_of` and `size_at` write the input's shape facts, and
  full reductions write their identity (sum 0, prod 1, max −inf, min +inf). An
  empty reduction-axis list means a full reduction, not a no-op. (Phase 0 found
  native itself skipping these and leaving whatever a reused output buffer held.)
- **Shape variance.** A slot's output shape is *runtime-varying* if the slot has a
  data-dependent output size (`requiresLiveHostExecution()` /
  `OP_TRAIT_DYNAMIC_OUTPUT_SIZE`, e.g. NMS), or if any input comes from a
  runtime-varying slot. The flag propagates in topological order and is computed
  once per compilation. Two consumers read it: frozen-constant detection (a
  shape-only op such as `size` reading a varying input is not a constant) and S2
  capture formation (a varying slot cannot sit inside a range that replays with
  baked shapes). This is the plan-time half of #19's `DYNAMIC_EXTENT`.
- **Sharing.** S1 depends only on op identity and args. It is computed once per
  `PlanDefinition` and shared by every thread's plan, using lazy initialization
  that runs once per definition.
- **Structural kernels.** These resolve to a recipe id: matmul, attention, conv,
  norms, RoPE, data movement, sort/scan, sampler, optimizers and losses. They
  stay hand-written (ADR-0116, out of scope). Their prologue and epilogue hooks
  may take S1 expressions.

### 4. S2: the schedule and the per-backend `LoweringPolicy`

Each backend supplies one `LoweringPolicy`:

| Decision | Values | Today |
|---|---|---|
| Admission (capability) | Accept, or reject with a reason, per op. Derived from the spec dtype mask, the backend's dtype support, and layout and rank limits. | About ten sources (Context) |
| Grouping | One kernel per segment, sections, or one dispatch per op | Triton `identifySections`; Vulkan one dispatch per op; NVRTC one kernel |
| Layout binding | BAKED or RUNTIME, per binding | NVRTC/PTX runtime. Triton, Vulkan, CPU-MLIR, TPU, NNAPI baked. |
| Scalar binding | BAKED or RUNTIME | Baked everywhere except Vulkan OptimizerUpdater, TokenSampler and Sort |
| Precision | Accumulator dtype; precise or approximate div/sqrt/exp; ordered-tree reductions | Per emitter, and inconsistent (Phase 0) |
| Launch geometry | Grid, block, warps, stages, vector width | Triton tile config plus ADR-0104 PGO; Vulkan hard-codes grid = N, block = 1 |
| Scratch | Bytes, alignment, lifetime (per launch or per segment) | Backend-global caches |
| Compile timing | `AT_SEAL`, `AT_PRECOMPILE`, `NEEDS_FUNCTIONAL_WARMUP` | Three different behaviours (Context) |
| Replay class | See §10 | Per backend |

**S2's invariant: whatever admission accepts, compile must accept**, for
everything that is known at plan time. If compile declines an op that admission
accepted, the policy has a bug. That is reported through DSP_DIAG and fails the
segment. Today NVRTC/PTX admission (`jitCanFuseSegment`) ignores binding
dtypes, and compile (`jitValidateFloatTensorBindings`,
`gpu/JitGraphBackendCommon.cu:340-384`) then rejects anything that is not
FLOAT32.

`GraphBackendPlanningPolicy` splits in two:

- **Formation constraints** must hold before a backend is chosen: segment-size
  bounds, matmul isolation, capability partitioning. These stay aggregated in
  `buildSegments`.
- **Everything else** moves into the chosen backend's policy. The OR-across-all-
  candidates aggregation in `aggregatePlanningPolicy` then shrinks to the
  formation constraints.

### 5. S3: one backend-owned translator per lane, one shared DSL

Decision 3 (2026-10-11): one `ExprGraph` definition per op, translated by each
backend's own translator into that backend's emitter dialect. No translator is a
hook on a shared class. This supersedes ADR-0116 Layer 2's shared
`emitKernelExpr()` + `MlirEmitPolicy` as the general model (ADR-0137 §1.6). The
family column only groups lanes that happen to share a dialect or skeleton
shape; it does not imply shared code.

| Family | Lane: its own translator | Target DSL | What the lane supplies |
|---|---|---|---|
| MLIR values | Triton (NVIDIA, AMD, Intel) | TTIR (`tt.*`) | Precision primitives (libdevice or ocml, chosen by Triton target). Reference lane; not reshaped (ADR-0136). |
| MLIR values | Vulkan | linalg + arith | f64/bf16 emulation; SPIR-V primitives |
| MLIR values | CPU-MLIR and eager `MLIREngine` (one lane) | arith/math/scf/memref | libm with `1/sqrt` |
| MLIR values | Hexagon | its own MLIR path | Phase 7 |
| C source | NVRTC (CUDA C), PTX | CUDA C text in the `JitGraphBackendCommon` grid-stride loop | Expression text and ISA prelude. PTX declines transcendentals. |
| StableHLO | TPU | StableHLO text (`StableHloKernelExprEmitter`, already exists; the reference shape) | Add a reduction recipe |
| Library graph | MLX, OpenVINO, NNAPI | Each vendor's graph API | Accepts a vendor primitive only when it matches the spec exactly; otherwise composes from smaller primitives (Phase 7) |
| Structural | All | Hand-written `RecipeImpl` per backend | Uses S1 for epilogues |

S3 output must be byte-deterministic for a given S2 schedule. That makes it a
valid content key, which Vulkan Tier 1 already relies on (ADR-0115).

### 6. When each stage runs in the DSP lifecycle

| DSP point | Stages allowed | Rule |
|---|---|---|
| Plan build (`buildSegments`) | Admission queries; S1 | Pure: no compile, no allocation |
| `SLOT_BY_SLOT` warmup | None for compiled segments, except `NEEDS_FUNCTIONAL_WARMUP` backends and an explicit precompile | The native outputs are the reference |
| Freeze (`phaseFreeze`) | Resegmentation, then S0 for the final segments | `invalidateCompilation` drops only state keyed by slot range |
| First frozen execution (`compileAndSealSegments`, `impl/NativeDynamicShapePlan.cpp:6291-6435`) | S2, S3 and S4 for every segment; R1; R2 capture | The single lowering point. Compile and seal stay atomic. |
| `precompilePlan` or AOT load | S0 through S4, into the `ArtifactStore` | Per-key locks replace the process-wide static mutex (`impl/NativeDynamicShapePlan_cuda.cu:1352`) |
| `REPLAYING` | R1 and R2 only | Any S2–S4 work is a COMPILE_VIOLATION unless the shape key drifted |
| Drift (unseal) | S2–S4 for the affected segments, reusing S1 | The bounded rebuild path stays |
| Teardown | Release R2, then R1, then artifact leases | See §7 |

Vulkan moves from compiling pipelines while it records to compiling at the
lowering point. Recording then only binds pipelines that are already loaded.
This is the largest behavioural change for Vulkan; it is Phase 5.

### 7. Who owns each object, and for how long

| Object | Owner | Lifetime | Shared across |
|---|---|---|---|
| S0 snapshot, S1 result | `PlanDefinition` | The plan definition | All threads' plans |
| S2 schedule | `GraphSegment` | Until drift or invalidation | None (cheap to recompute) |
| S3 text, S4 artifact | `ArtifactStore` (process-wide) | LRU in memory, plus disk | All plans and threads |
| Loaded handle (CUmodule, VkPipeline, ExecutionEngine function, PJRT executable, NNAPI compilation) | `ArtifactStore`, per device | Reference-counted lease | All plans on that device |
| `BindingTable`, Triton arg tables, alias arena, scratch | `GraphSegmentExec` | The plan, or until rebind | None |
| Replay handle | `GraphSegmentExec` | Until invalidation | None |

- **Teardown order.** Release replay handles first, then binding tables and
  scratch, then artifact leases.
  - The store never frees a handle that has a live lease.
  - Device teardown (`invalidateAllForDeviceTeardown` on Vulkan) waits until
    those leases are released.
- **Scratch.** It comes from the plan's per-device arena (on CUDA, the plan's
  per-device capture workspace, `captureWorkspacesByDevice_` /
  `sharedCaptureWorkspace_` in `NativeDynamicShapePlan.h:5503-5506`, sized by
  `platformEstimateSegmentCaptureBytes` at `:5059`), sized from S2's scratch
  requests. It no longer comes from backend-global caches keyed by `&seg`. The
  former `CudaMemoryPool` capture-constant arena is retired: it had no allocator
  and only held idle memory (INC-30effbd0a500; ADR-0089 section 9).
- **`invalidateCache`** becomes eviction under memory pressure only. Correctness
  never depends on it, because keys are content-addressed and include the
  toolchain fingerprint. Today plan teardown never calls it; only one JNI path
  does (`legacy/cuda/NativeOps_dsp.cu:1886`).
- **Arrays.** This table covers lowering objects only. ADR-0139 owns the arrays
  those objects bind to:
  - The ownership authority is the existing `BufferOwnership` / `SlotBufferInfo`
    (ADR-0139 §11). No new ownership type is introduced.
  - ADR-0139 §5 owns the plan/segment lifecycle mapping and the unified
    `BindingTable` shape.
  - ADR-0139 §6 owns the capture-admission invariant.

### 8. The `ArtifactStore`

- **Key.** A hash of the S3 output, the backend's lowering-ABI literal, the
  toolchain fingerprint, and the target caps/arch. It contains no slot range and
  no plan identity. This is ADR-0115's pattern, generalized.
- **Tiers, in lookup order:**
  1. per-device loaded-handle LRU;
  2. process memory;
  3. content-addressed disk (`~/.kompile/cache/lowering/<backend>/`);
  4. bundles: SDZ `META-INF/sdx-cache/`, the APK pre-seed, and an import of
     Triton's existing `ttir_<hash>.ptx`/`.meta` disk cache (there is no
     `.tkcache` format; ADR-0136 §A.6).
- **Existing caches move in; they are not rewritten.** That covers Triton
  `ttir_*`, Vulkan Tier 1 `spv_*`, the NNAPI driver cache, the Hexagon AOT
  directory and the OpenVINO cache. Vulkan Tier 2 `vkpc_*` stays a driver cache.
  NVRTC gains a cubin tier. CPU-MLIR and MLX stay memory-only until measurements
  justify a disk tier.
- **Compile dedupe.** Per-key locks mean N threads compiling the same segment
  compile it once. Toolchain-global locks that protect LLVM state stay; Triton's
  (`gpu/TritonTargetDispatch.cpp:742`) is one.
- **AOT.** An SDZ manifest maps (plan hash, segment index, canonical segment
  key) to an artifact key. If a strict-AOT load finds that the manifest does not
  match the frozen segmentation, it fails closed with a reason instead of
  silently missing.

### 9. R1: binding and coherence

- **Building the table.** A `BindingTable` is built on every call from the
  descriptors. It holds:
  - the base address in the binding's memory space (CUDA special buffer,
    `VkBuffer` plus offset, or host);
  - the element offset;
  - runtime layout and scalar values where S2 chose RUNTIME.
- **Drift.** If a baked layout no longer matches, that is a key mismatch and
  goes down the drift path; it is never bound silently. Changes the snapshot
  already detects (offset, shapeInfo pointer) still throw in the frozen phase.
- **Coherence is one stage, keyed by memory space.** It uses the existing
  prepare/register contract. Backends no longer call sync or tick themselves.
  - This gives CPU-MLIR, MLX and Hexagon the coherence they lack today.
  - That matters on mixed builds, for example a host-compiled segment reading a
    buffer whose latest write happened on Vulkan.
- **Bind by descriptor index.** Positional compaction is not allowed; Hexagon's
  null-skip does it today.

### 10. R2: replay classes

The class names below are §0.6's shorthand for `ReplayClass` + `DriftRecovery`
pairs. ADR-0139 §1.2 maps every backend's current replay behaviour from the
code, and its §3 matrix records where the six staleness detectors live today.
That empirical mapping refines this table in two ways:

- **CUDA composite replay is two classes in one plan.** Islands are
  `GRAPH_REPLAY`+`ARG_REFRESH` and merged groups are `GRAPH_REPLAY`+`REBUILD`.
  The `Unit` carries the resolved pair.
- **Vulkan's declared default is `GRAPH_REPLAY`+`BYTE_COPY`** (ADR-0138 P5.4).

| Class | Backends | On address drift | On shape or layout drift |
|---|---|---|---|
| `DIRECT` | CPU-MLIR, MLX, NNAPI, OpenVINO, oneDNN, ACL | Rebind on the next call | Recompile (drift path) |
| `ARG_REFRESH` | Triton | Rewrite the pinned arg-table rows (`refreshArgTablesForReplay`). Skip the rewrite and the external-input sync when the generation counter shows no change (`argTableGeneration == capturedArgGeneration`, `NativeDynamicShapePlan.h:1356-1376`). That counter replaced the `argTableStable` boolean (`NativeDynamicShapePlan.h:1521-1522`). In Phase 5 each backend declares its own invalidation points; Triton's reset topology is not assumed to apply elsewhere (ADR-0136 §C.1). | Recapture |
| `BYTE_COPY` | Vulkan; CUDA staging buffers | Copy drifted inputs into the captured buffers. Recapture if the segment writes that binding or its size changed. | Recapture |
| `REBUILD` | CUDA graphs containing NVRTC/PTX/cuBLAS nodes | `Status::MAYBE`, then rebuild (`replayMonolithicGraph`) | Rebuild |
| `BACKEND_HANDLE` | TPU, Hexagon | Rebind on every call | New executable |

**Shared code.** These pieces move into one component that both the CUDA and the
Vulkan plan paths call:

- the slot-address hash;
- the input-address key;
- external-input staging (`performPreReplaySync`);
- write-back for external inputs written in place;
- arg-generation counters.

The replay class also decides which `BufferPointerSnapshot` invariants are
mandatory for the segment.

### 11. How each backend uses the DSP plan

| Backend | Plan entry | Admission | IR family | Layout / scalars | Lowering point | R1 coherence | Replay | Artifact tiers |
|---|---|---|---|---|---|---|---|---|
| Triton (NVIDIA/AMD/Intel) | `GraphBackend`, AUTO priority 700 | Spec plus structural recipes; mixed segments with native ranges | MLIR (TTIR) | Baked / baked | Seal | Device prepare/register | `ARG_REFRESH` | Memory LRU; disk `ttir_<hash>.ptx`/`.meta`, keyed by FNV1a-64 over the ABI tag, `buildInfo`, launch options, TTIR text and target arch. The key deliberately excludes `startSlot`/`endSlot`/`segmentShapeKey` (`TritonGraphBackend_cache.cpp:112-173`) |
| NVRTC | `GraphBackend`, priority 600 | Spec; F32 only; at least 2 ops | C source | Runtime / baked | Seal | Device | `REBUILD` | Memory, plus a new cubin disk tier |
| PTX | `GraphBackend`, priority 500 | Spec; F32 only; no transcendentals | C source (PTX) | Runtime / baked | Seal | Device | `REBUILD` | Memory |
| Vulkan | Recorder outside `GraphBackend`; fails closed on the whole segment | Catalog, then spec-generated capability | MLIR (linalg → SPIR-V) | Baked / baked plus a runtime-params buffer (exists today) | Record time today; seal from Phase 5 | Vulkan pool | `BYTE_COPY` | LRU, Tier 1, Tier 2, bundle |
| CPU-MLIR | `GraphBackend`, priority 100; only when listed explicitly | Spec; F32 | MLIR (LLVM) | Baked / baked | Functional warmup, then seal | Host | `DIRECT` | Memory |
| Eager `MLIREngine` | PlatformHelper, not DSP | Spec | MLIR | Baked | Per op | Host | n/a | Op cache |
| MLX | `GraphBackend`, priority 700 | Spec; at least 2 ops | Library graph | Baked / baked | Seal | Host | `DIRECT` | Memory |
| TPU | `GraphBackend`, priority 400; partitioned | Spec (the only consumer today) | StableHLO | Baked / baked | Seal | Host staging | `BACKEND_HANDLE` | PJRT |
| Hexagon | `GraphBackend`, priority 300 | Whitelist today; spec later | MLIR (SDK) | None today; baked later | Precompile or AOT | Host | `BACKEND_HANDLE` | AOT directory |
| NNAPI | `GraphBackend`, priority 300 | Opcode table, then spec-matched | Library graph | Baked; tArgs rejected | Seal | Host | `DIRECT` | Driver cache |
| OpenVINO | `GraphBackend`, priority 600 | Name sets, then spec-matched | Library graph | Baked | Seal | Host | `DIRECT` | OpenVINO cache |
| oneDNN Graph, ACL | `GraphBackend` | Hash catalog / own contract | Vendor library | Baked | Seal | Host | `DIRECT` | Owned by the segment |
| HIP | **Removed** (Phase 0 #11). Mode 9 stays reserved and fails closed. | — | — | — | — | — | — | — |
| CUDA graphs | Replay path, not a lowering | n/a | n/a | n/a | Capture | Device | `REBUILD` | n/a |

### 12. Vulkan

- **Stays a recorder.** Do not force it into `GraphBackend`'s compile/execute
  shape. Add a "recorder" execution kind to the same admission and lowering
  model: S0–S4 shared, R2 = `BYTE_COPY`.
- **Admission.** `opIsRecordable` reads capability records generated from the
  spec plus the catalog (ADR-0116 P2).
  - Failing closed stays: ADR-0110 allows no hidden fallback.
  - What changes is that rejection reasons come from the same query every
    backend uses.
- **Elementwise.** After parity passes, one spec-driven pattern replaces all of
  the following (together more than 2,500 lines):
  - `ElementwiseUnaryToSpirv`, `ElementwiseBinaryToSpirv`,
    `ElementwiseTernaryToSpirv`;
  - `unaryCallbackFor` and `binaryCallbackFor`;
  - the parameterized unary and binary tables.

  The `linalg.generic` carrier then carries structure only (maps, dtypes, hash).
  The skeleton reads its indexing maps; today the patterns ignore them.
- **Reductions.** `reductionCallbacksFor` already has the `{init, combine,
  finalize}` shape of the spec triple, so it maps 1:1.
- **Scalars.** Both mechanisms already exist: frozen push constants
  (`VulkanReplayHandle.cpp:640-644`) and a runtime-params storage buffer for
  genuinely dynamic scalars (`VulkanSegmentRecorder.cpp:22009-22034`). Phase 7
  formalizes them as `BindingTable` scalar bindings rather than adding them.
  Whether that needs an ADR-0115 ABI-literal bump depends on whether the binding
  layout changes; check it then.

## Phases and gates

Each phase lands only after its gate is green. Every phase that touches
execution also runs:

- the AGENTS.md DSP regression gate (CUDA milestone 2026-10-12: 1358 tests, 0 failures, 0 errors, plus the five staging-fault runs; the older 1590 predates the Sep 2026 test consolidation);
- `VulkanKernelEmitterStrictReplayTest` for Vulkan;
- the 250-token benchmark sweep (SLOT_BY_SLOT, OPTIMAL, TRITON, CUDA_GRAPHS).

### Phase 0: Baseline (fix before any stage lands)

Already done in P0 (ADR-0116):
- the catalog defects;
- the native-contract re-authoring of `maximum`, `minimum`, `relu`,
  `reduce_max`, `clamp` and `hardsigmoid`;
- Triton GatedMLP SiLU;
- MLX GELU;
- removal of the eager layer_norm and rms_norm lowerings.

`KernelSpecCatalogConsistencyTest` is green on CPU.

Remaining, in fix order:

| # | Defect | Evidence | Where it can be tested |
|---|---|---|---|
| 1 | MLX binds inputs only at compile time. `executeSegment` never reads `externalInputs`; it copies back the output arrays built from the compile-time inputs, so every later call returns the first call's results. The cache key is `(startSlot, endSlot, shapeKey)` in a backend-wide map, so another plan with an identical segment also gets those results. | `graph/cpu/MlxGraphBackend.cpp:114-249` (key at 125/215, execute at 236-241), verified | MLX build (macOS arm64) only |
| 2 | NVRTC/PTX admission (`jitCanFuseSegment`) never checks binding dtypes; compile (`jitValidateFloatTensorBindings`) then rejects any non-FLOAT32 input or output | Admission at `NvrtcGraphBackend.cu:189`, `PtxGraphBackend.cu:566`; compile check at `NvrtcGraphBackend.cu:320`, `PtxGraphBackend.cu:757` (`JitGraphBackendCommon.cu:340-384`), verified | CUDA |
| 3 | Backend-local defaults for missing scalars: NVRTC/PTX relu 0, leaky 0.01, elu 1; Vulkan recorder defaults; MLX clip 0/6 and hardsigmoid alpha/beta | `NvrtcEagerMath.h:269/346/400`; PTX 250/372; `MlxIRBuilder.cpp:572-585` | CUDA, MLX; Vulkan (coordinate) |
| 4 | Triton precision (**conditional**): softmax, logsumexp, variance, stdev and norm2 use approximate exp/div/sqrt; ordered `reduce_max`/`reduce_min` propagate NaN. This counts as a defect only if native CUDA *as compiled* (check the nvcc fast-math flags) differs. If native is also approximate, the item is closed with no Triton change. | `TritonIRBuilder_emitters.cpp:1484-1501`; `TritonIRBuilder_module.cpp:486-488, 968-1046` | CUDA, plus benchmark |
| 5 | Vulkan ROUND is half-even (`math::RoundEvenOp`); native `sd_round` is `roundf`, which rounds half away from zero. **Two reachable sites:** `unaryCallbackFor(ROUND)` and the fused-chain `FUSED_ROUND` case, which FusionPass never gates. Fix: `copysign(floor(abs(x) + 0.5), x)`. `CopySignOp` has no other Vulkan caller yet, so it must be proven through SPIR-V lowering. Test oracle: `signum(v) * floor(abs(v) + 0.5)`, **not** `Math.round`. RINT is correct. RELU, LEAKY_RELU and ELU on the live path were **refuted**: thresholds and defaults match native. Two items to retire later: `emitRelu`'s hard-coded 0 and `binaryCallbackFor(RELU/RELU6)`, which has no caller. | `VulkanOpLowerings.cpp` around 3798 and 5444; native `platformmath.h:1006-1037`; verified | Vulkan; add `round` and `fused_round` cases, plus a non-zero relu threshold case, to `VulkanKernelEmitterStrictReplayTest` |
| 6 | MLX `max`/`min`/`tanh` and relu threshold differ from native | `MlxIRBuilder.cpp:374-375, 518, 525` | MLX build |
| 7 | `rsqrt`: eager `MLIREngine` uses `math.rsqrt`, the DSP CPU path uses `1/sqrt` | `MLIREngine.cpp:1776` vs `CpuIRBuilder.cpp:1394-1397` | CPU (MLIR helper) |
| 8 | OpenVINO `gelu` mode and `round` mode | `OpenVinoGraphBackend.cpp:1412, 1430-1433`; the gelu mode is unverified | OpenVINO build |
| 9 | Hexagon drops tArgs, and its null-input skip shifts argument positions | `HexagonGraphBackend.cpp:381-421` | No SDK here; fix binding by index |
| 10 | Triton emits `__nv_*` on every target, but links libdevice only for NVIDIA | about 20 emitter sites; `TritonTargetDispatch.cpp:1354`; the AMD/Intel breakage is unverified | ZLUDA-AMD / Intel |
| 11 | The HIP scaffold audits skipped gap ops as compiled. Prune `HipGraphBackend` and the `SD_HIP` branch in `GraphReplayFactory`. **Keep `IslandCapturePolicy`**: it becomes the shared capture partitioner (§0.6). | `hip/HipGraphBackend.cpp:250-259, 344-361`. Dead today, since `SD_HIP` is never defined | Build only (decision 4) |
| 12 | Segment key: baking lanes must key on what they bake. Resolution: per-target guard sets (§0.5), not a shared offset term. In Phase 0, verify the Vulkan `SOURCE_VARIABLE` raw-address exposure and CPU-MLIR's baked offset. | `_segments.cpp:813-895` | CPU, Vulkan |
| 12b | NVRTC `isAvailable()` returns true on every CUDA build. NVRTC is hard-linked, so library presence proves nothing; the real question is whether the driver loads the lane's sm_XX CUBIN, which ZLUDA (PTX-only) cannot. `compileSegment` also fell back to PTX when no CUBIN was produced. PTX is not affected: it uses the driver's PTX JIT, which ZLUDA provides. | `NvrtcGraphBackend.cu:59-62` | ZLUDA-AMD CI |
| 13 | Dead code. Only code with zero callers is deleted in Phase 0; live duplicates such as the Triton category dispatch wait for the Phase 3 parity gate. Candidates: Triton `emitReductionOp`, the unreachable `_bp` branches, the `hardsigmoid` alias, four copies of the category dispatch in `TritonIRBuilder_module.cpp`, and `MLIREngine::buildVulkanPipeline` / `compileToSPIRV` | Investigation reports | Build only |

Every fix lands with a platform-tests regression test for its backend.

#### Phase 0 status (2026-10-10)

The reference everywhere is native *as compiled*. Fixes change the lowering to
match native, never the other way round.

| # | Status | What changed / what remains |
|---|---|---|
| 1 | Fixed; awaiting macOS CI | MLX compiles a segment-owned artifact (`setCompiledGraphBackendArtifact`, `DIRECT_COMPILED`), like OpenVINO. The graph is rebuilt from the current `externalInputs` at execute time; the output contract is checked at compile time. The backend-wide map is gone, so plans no longer share results. |
| 2 | Closed (verified 2026-11-24) | `jitCanFuseSegment` and `jitValidateFloatTensorBindings` no longer exist. NVRTC and PTX admit through central lane admission (`kernelLaneEngine()` → `kEngineNvrtc` / `kEnginePtx`, `kernelLaneSegmentRejection`), which reads binding dtypes from the same sealed lane tables the compile uses, so admission and compile read one table. |
| 3 | Values agree with native; duplication remains | NVRTC/PTX defaults (relu 0, leaky 0.01, elu 1), the Vulkan recorder defaults and the MLX default table all match the native ops. The restated defaults are retired by S1 canonicalization (§0.3), not patched per backend. |
| 4 | Fixed | Native as compiled is precise, so Triton changed: MaxNum/MinNum NaN semantics for ordered `reduce_max`/`reduce_min`, PreciseSqrt/DivF in variance/stdev/norm2, native exp/log in logsumexp. `TritonOrderedReductionCorrectnessTest` + `TritonCompactReductionTest`: 17 tests, 0 failures (CUDA). The ordered test now also covers norm2, biased and corrected variance and stdev, logsumexp, and NaN rows for max/min/norm_max; it is rerun with the Phase 0 CUDA batch. |
| 5 | Fixed | `emitSdRound` (exact tie test plus `copysign`; also correct for 0.49999997f) serves both `ROUND` and `FUSED_ROUND`. RINT stays `roundeven`. Needs the Vulkan tie tests (0.5, 1.5, -2.5, 0.49999997f) run on a Vulkan build. |
| 6 | Fixed; awaiting macOS CI | MLX max/min, tanh and the relu cutoff now follow the `ops.h` forms. |
| 7 | Fixed | `CpuIRBuilder` and `MLIREngine` both use `1 / sqrt(x)`. Needs `MlirCpuElementwiseExactnessTest` rsqrt cases on CPU. |
| 8 | Fixed (gelu, round, conv kernel-size-from-weights); #22 narrowed, not closed | OpenVINO `gelu`/`fused_gelu` use the native sigmoid form; `round` uses `HALF_AWAY_FROM_ZERO`. **F1 (2026-10-11):** conv2d/conv3d/depthwise_conv2d/deconv2d/deconv3d derive kH/kW/kD from the weight tensor when the corresponding iArg is <=0, matching native's `ConvolutionUtils::sizeOfKh`/`sizeOfKw` fallback (conv2d, wFormat-aware) and the raw `weights->sizeAt(...)` fallback (conv3d/depthwise_conv2d/deconv2d/deconv3d, wFormat-oblivious in native, so not wFormat-aware here either) -- previously the island was silently dropped instead of declined. **F2:** `DspOpenVinoAccuracyTest` now asserts actual OpenVINO compilation (`segmentCompiledBackend(0).contains("OpenVINO")`) on 38 previously-vacuous tests, adds 2 `assertFalse` checks for the lone native-deferred `dot_product_attention_v2` case, and adds 3 new kH/kW/kD<=0 regression tests (conv2d, conv3d, depthwise_conv2d). deconv2d/deconv3d zero-kernel tests were deliberately not added: the existing weight-tensor layout convention doesn't resolve cleanly against native's documented wFormat=0 shape, and a guessed test was rejected rather than risk a false pass/crash -- tracked as a follow-up under #22. **F3:** `isOvSingleOpWorthCompiling` is now wired into `canFuseSegment`'s single-op path (previously dead) and its whitelist was extended to the full reduce family and the 4 remaining conv-family ops; without the extension, wiring it in would have silently defeated F1/F2's own single-op test coverage and broken `testReduceVarianceBArgsPrecedenceOverStaleTArgs`/`testReduceStdevBiasCorrectedViaTArgsFallback`. *(2026-11-16: F3 is superseded. `isOvSingleOpWorthCompiling` and the `canFuseSegment` single-op whitelist no longer exist. Single-op admission is now `kernelspec::dispatchProfitabilityRejection` (`RowDispatchStages.cpp`). Its ADR-0142 member-count floor applies only to HOST_CHUNKS lanes, so OpenVINO has no single-op floor and rejects only a range whose every member is a native region.)* None of F1/F2/F3 is build-verified yet -- the OpenVINO CPU build was lock-blocked for the whole Phase 0 session; still needs `DspOpenVinoAccuracyTest` run on CPU. |
| 9 | Fixed; awaiting remote Hexagon CI | Kernel buffers resolve by wiring index (`resolveKernelBuffers`), so a null input no longer shifts positions. The runtime IR carries no tArgs, so admission (`hasRuntimeIrContract`) accepts relu and relu6 only at native's zero cutoff, with no input-1 operand. The runtime IR is FLOAT32 only. |
| 10 | Open | Confirmed present in the current tree, not just theoretical. `TritonIRBuilder_emitters.cpp` emits `__nv_*` names unconditionally (lines 77-1263, ADR-0136 §F.2 lists them), with no target-conditional branch. `TritonTargetDispatch.cpp:1351-1405` links libdevice only for `TritonGpuTarget::NVIDIA`, and there is no ocml/ockl or SPIR-V builtin link step. An AMD/Intel kernel that reaches a transcendental will fail at link. ZLUDA-AMD / Intel CI is needed to reproduce the failure and verify the fix. |
| 11 | Done | The six `graph/hip` sources and every `SD_HIP` branch were removed. `GraphExecutionMode.HIP_GRAPHS`, the C ABI's `SDX_BACKEND_HIP_GRAPHS = 9` and `ReplayBackend::HIP` stay as reserved values that fail closed. Triton's AMD target (`TritonHipDispatch`, under `ZLUDA_TARGET_AMD`/`HAVE_MIOPEN`) stays. The empty `graph/hip/` directory is left for manual removal. The removal was checked against ADR-0117's addendum, which describes these files gated on `ZLUDA_TARGET_AMD`/`HAVE_MIOPEN`. That gate was real from `2824552d95` (2026-07-18) until `09350f3175` (2026-08-04) narrowed it back to `SD_HIP`. At HEAD the files and the catalog registration are `SD_HIP`-only, so nothing live was removed (ADR-0136 §F.1). |
| 12 | Partly fixed | Finding: `computeSegmentShapeKey` ignored wiring. Two segments with the same shapes but different input wiring collided in the content-free, process-wide caches (NVRTC, PTX, CPU-MLIR, ARM hybrid, Hexagon). The key now includes the wiring indices. **Consequence:** Hexagon AOT bundles (`hexagon_<start>_<end>_<shapeKey>.bin`) must be regenerated. Both baking checks are done, and neither lane needs a key change. **CPU-MLIR:** offsets are not baked. The kernel takes a `memref<?xf32>` (`CpuIRBuilder.cpp:2065`), and execute binds each array's addressed span, view offset included (`MlirCpuGraphBackend.cpp:307-313`). Strides and storage relations *are* baked (a view-only shape op emits no copy), but every cache hit and every execute compares the live `FusedKernelBinding` (each argument's shapeInfo plus how the arguments overlap, `graph/FusedKernelAbi.h`) with the variant's. **Vulkan:** the recorder bakes `VkDeviceAddress` tables at record time (`VulkanSegmentRecorder.cpp:20795-20818`). Every replay first validates each binding's `DataBuffer::special()` against its captured token (`prepareReplayInputs`/`bindingStillValid`). It then rebinds, or invalidates and re-records (`vulkan/NativeDynamicShapePlan.cpp:1048-1086`). Variable inputs are copied into plan-owned staging first (`:658-740`). Both lanes guard what they bake by checking live identity or layout at execute, the per-target guard set of §0.5, so the shared shape key needs no offset or address term. |
| 12b | Done | `isAvailable()` compiles, loads and resolves a probe kernel once per device and caches the answer. It declines inside graph capture and never unloads the probe module, because `cuModuleUnload` synchronizes. `compileSegment` no longer falls back to PTX: a failed compile, an empty CUBIN or a driver rejection declines the segment. |
| 13 | Done | `compileToSPIRV` is already gone: there are zero occurrences anywhere in `libnd4j` (checked 2026-10-11). Update, 2026-11-24: `MLIREngine::buildVulkanPipeline` and `buildGPUPipeline` had no live callers by then (both SPIR-V chips lower through `SpirvPassPipeline`). ADR-0191 phase 7 deleted them. |

**Deferred header edits.** The comments below still describe HIP as a working
lane. Editing them now would invalidate ccache for every includer, so they wait
for the next header change that cannot be avoided:

- `ModeContract.h` (case 9 and `modeName`);
- `NativeDynamicShapePlan.h` (`GEM_HIP_GRAPHS = 9`);
- `GraphReplayHandle.h` (`ReplayBackend::HIP`, capability slot);
- `dsp_runtime_c.h` (`SDX_BACKEND_HIP_GRAPHS`);
- `NativeOpsDsp.h` (mode documentation).

(`MLIREngine::compileToSPIRV` was listed here too. It has already been removed, so it is not part of this batch.)

**Citation corrections (from ADR-0137's review, 2026-10-11).** `buildSegments()` is defined at
`NativeDynamicShapePlan.cpp:9980` and `detectFrozenConstants()` at
`NativeDynamicShapePlan_slotexec.cpp:1606`. There is no `platform/pjrt/` directory: PJRT lives in
`graph/tpu/PjrtClientManager.{h,cpp}` and `external/pjrt/pjrt_c_api.h`. NNAPI is
`graph/cpu/NnapiGraphBackend.{h,cpp}`. ADR-0137 §8 item 12 lists the drifted line numbers for
MLIREngine rsqrt, the NVRTC admission/dtype check, the OpenVINO topology hash and gelu/round,
Hexagon `resolveKernelBuffers`, Vulkan `ROUND` and Vulkan `VkDeviceAddress` baking. Use those over
the numbers in this document. The replay classes in §0.6 rename and formalize the existing
`SegmentExecOutcome` enum and the `SegmentPhase` sealed sub-kinds (`DspSegmentLifecycle.h`); they
are not a second taxonomy. `ARG_REFRESH` (Triton) and `BYTE_COPY` (Vulkan) both sit on one shared,
backend-agnostic generation-counter gate (`needsArgRefresh` / `markArgsStale` / `markArgsCurrent`,
`NativeDynamicShapePlan.h:1352-1376`). Two separate mechanisms carry validation failures: the
segment-audit hard failure (`NativeDynamicShapePlan_segments.cpp:1531`, tag `"VALIDATION FAILURE"`)
and the non-throwing `recordMidExecutionCompile()` counter (`NativeDynamicShapePlan.cpp:6462-6465`,
tag `"COMPILE_VIOLATION"`). The AGENTS.md 8-config matrix class `TestDspConfigurationMatrix` had
never existed in git, so `run-dsp-matrix.sh` could not run. Phase 0 restored it
(`platform-tests/.../autodiff/samediff/TestDspConfigurationMatrix.java`); its first CPU run
(milestone b83130d7) ran all 8 configs, with the 4 GPU-only configs skipped by design.

**Other findings.**

- `GraphExecutionMode.fromNativeCode` maps unknown codes to AUTO. A plan that
  reports an unexpected mode therefore looks like AUTO in Java.
- The native CPU `fused_gelu` indexes rank > 1 non-contiguous inputs wrongly.
  This is open.
- **The Accelerate helper had never compiled.** It included a header that
  doesn't exist (`system/Requirements.h`) and called `Requirements::ok()`, which
  doesn't exist either; there were 59 call sites. Both are fixed mechanically
  (`RequirementsHelper.h`, then `logTheSuccess(); return reqs;`). The rest of the
  tree is unverified until a macOS build with `HELPERS_accelerate=ON`.
- **Vendor relu took a +inf cutoff as FLT_MAX.** oneDNN `relu` runs
  `eltwise_clip(cutoff, FLT_MAX)`, so a +inf cutoff produced FLT_MAX where native
  produces +inf. The CHECK now also requires `cutoff <= FLT_MAX`. ARM `relu` and
  `relu6` previously used the vendor's RELU, which ignores the cutoff, and got
  -0, NaN and subnormal inputs wrong as well. Both now run `LU_BOUNDED_RELU`
  with the same edge fix-up oneDNN uses, under the same CHECK.
  `ReluCutoffSemanticsTest` covers this on CPU. ARM needs ARM CI.
- **Accelerate, ARM and MIOpen audit edits** (relu cutoffs, lrelu α > 1,
  hardsigmoid 0.2/0.5 form and its gradient, float-exact clip bounds) cannot be
  compiled here. They wait for macOS, ARM and ROCm CI. ARM transcendental
  activations have no edge fix-up or domain analysis, and
  `armcompute/thresholded_relu.cpp` holds a dead mask tensor.
- Numerical contracts still to confirm on MLX and Hexagon CI:
  - `mx::fast::rms_norm` and `mx::fast::layer_norm` half-precision rounding;
  - the MLX softmax precise flag;
  - FLOAT32 hardsigmoid fp-contraction;
  - `mx::power` vs `powf` inside tanh;
  - HVX relu6 NaN handling.

#### Phase 0 inputs from the batch53 handoff (`/tmp/batch53`, 2026-10-10)

**State of the tree.**

- **Applied to the working tree, not yet compiled or tested:**
  - shared native: RNG no-input guards; raw-bit constant keys; CUDA ThresholdedReLU; CPU unary/reverse view indexing; capture residency leases; `xw_plus_b` transpose-C;
  - Vulkan: the device patch, the suite patch, and the missing-paths subset (`reduce_sum_bp`, `reduce_mean_bp`, custom RNG, `polygamma`);
  - Java naming and GRUBp;
  - ONNX hooks.
- **Staged and deliberately not applied:** `cuda-copy-ownership.patch`.
- **Last measured baseline** (before batch53, proc662). Each suite also had native crashes.

| Suite | Tests | F | E | S |
|---|---|---|---|---|
| CUDA | 871 | 9 | 41 | 8 |
| Vulkan | 1077 | 50 | 246 | 23 |
| CPU | 1242 | 49 | 46 | 118 |
| Vulkan-only | 580 | 13 | 1 | 2 |

Phase 0's gate is these suites re-run on the batch53 tree, with every failure fixed or assigned below.

The batch53 items map onto the compiler layers as follows.

**Op definition: one ruling each. The ruling goes in the spec; no backend picks its own.**

| # | Conflict | Native as compiled | Ruling |
|---|---|---|---|
| 14 | Fused opcode 13 GELU: sigmoid form vs a tanh-form oracle | `FUSED_GELU` → `simdOps::GELU` = `x·σ(1.702x)` (`ops.h:1069-1071`), on CPU/CUDA (`fusedElementwiseChainMath.h:88`), Vulkan (`FAST_GELU`), the megakernel, Triton, MLX and OpenVINO alike. FusionPass maps only legacy transform 53 to it (`FusionPass.cpp:856`); `PreciseGELU` (55) is never fused. | **Resolved: the oracle was wrong.** `VulkanKernelEmitterStrictReplayTest` opcode 13 now uses `x·σ(1.702x)`; geglu keeps the tanh form (it composes `PreciseGELU`). Also fixed: `TestLlamacppComposedOps` geglu oracle nested the cubic coefficient (`(0.044715x)^3`), and `GELU.java` silently ignored `precise=true`; it now rejects it and points at `PreciseGELU`. |
| 15 | RoPE `STANDARD`: split-half vs adjacent-pair | Type 0 (`STANDARD`) pairs `i, i+half` (HF `rotate_half`, llama.cpp NEOX); type 1 (`NEOX`) pairs `2i, 2i+1` (llama.cpp NORM) on CPU (`fused_llm_ops.cpp:336-361`), CUDA and Vulkan. The nd4j names are the reverse of llama.cpp's. | **Resolved: the oracle was wrong.** `VulkanReplayEquivalenceTest.testRopeF16EagerEquivalence` now rotates split halves. **Open:** whether the GGUF family → rope-type mapping (`GGMLMetadata.inferRopeType`, the Granite/Llama4/MiniCPM-V hardcodes) matches llama.cpp, which permutes LLaMA-family Q/K for NORM pairing. Under investigation; any change needs llama.cpp reference logits for one LLaMA and one Qwen GGUF first. |
| 16 | Transpose: F-order flatten vs a C-coordinate oracle | `permute` and native `cast` keep the view's `'f'` order char; `toFloatVector` flattens in the array's own order. | **Resolved: the oracle was wrong.** The test flattens with `dup('c')`. |
| 17 | `xw_plus_b` with mixed X/W: native output dtype ≠ Java output dtype | `xw_plus_b.cpp:52-66, 183-184`: X and W cast to `pickPairwiseResultType(X, W)`, the bias to the result; floating beats integer, two floats take the larger *native enum id* (so BFLOAT16 beats DOUBLE). | **Resolved: Java was wrong.** `XwPlusB.calculateOutputDataTypes` mirrors native's rule (Java ordinals are not native ids, so `Shape.pickPairwiseDataType` can't be reused). `LinearExportHook` takes the promoted dtype from the op and casts X, W and the bias to it; `OnnxScopedExportTest.linearMixedDtypesExportNativePromotion` replaces the rejection. The BFLOAT16-beats-DOUBLE promotion is native's enum-order quirk and is recorded, not changed here. |
| 18 | ONNX importer defaults: Affine 1/0 and ThresholdedRelu α=1 (ONNX spec) vs ORT 1.24.1's 0; ScaledTanh has none | Import concern, not lowering | Keep the ONNX-spec values. The importer, not the op spec, owns importer defaults. Record the ORT discrepancy; don't paper over it. |

**Missing Vulkan legalizations: about 246 errors, sorted by IR kind (§0.2).**

- **Expression-shaped:** `divide_no_nan`, `lgamma`, `betainc`, `bitcast`, the `fake_quant` variants, `ismax`. Author one `KernelSpec` each. **Recommendation:** pull the Vulkan generic elementwise pattern (Phase 3 step 1) forward so these are generated, not hand-written. That is the cleanup's purpose; hand-writing them now is the churn this ADR exists to stop.
- **Structural:** `cholesky`, `qr`, `lu`, `logdet`, `lstsq`, `fused_batch_norm`, `confusion_matrix`, `knn_mindistance`, `invert_permutation`, image conversions. These become Vulkan `CUSTOM` recipes that follow the CUDA/generic contracts.
- **Blocked on contracts below:** NMS (#19), integer and seeded `randomuniform` (#20).

**DSP/runtime contracts the compiler model needs defined.**

| # | Gap | Evidence | Where it goes |
|---|---|---|---|
| 19 | **Data-dependent output shape.** NMS's selected count is computed on device. There is no contract for publishing it into the logical output shape. Vulkan status words mean only "error"; CUDA counts privately with a host readback. | `generic/parity_ops/non_max_suppression.cpp:83-117`; `helpers/cuda/image_suppression.cu:273-329`; Vulkan replay at `NativeDynamicShapePlan.cpp` around 1102-1115 and 1240-1247 | A new LIR result attribute, `DYNAMIC_EXTENT(count binding)`. The unit writes a device count; DSP publishes the logical shape after completion. Units with one cannot be captured past that op without the count staying device-resident. D7 approved. Phase 0 status: CUDA 430/0/0/0 (NonMaxSuppressionRuntimeCountTest 124, CustomOpsTests NMS 2, OpTraitTableComprehensiveTest 304); CPU pending. |
| 20 | **RNG state as a binding.** Floating uniform advances the generator; native integer uniform does not (`helpers/cuda/random.cu:403-418`). A seed IArg resets the state to `(seed, seed ^ 0xdeadbeef)`. Vulkan's recorder keeps a host generator and an advancement count. | Missing-paths manifest, items 2-3 | Stateful ops (`OP_TRAIT_STATEFUL`) get an explicit `STATE` binding with a declared advance rule (advances by N, no advance, or reset from seed). That rule lives in the spec, not in each backend. |
| 21 | **Lifetime of borrowed memory under asynchronous reads.** `Workspace::scopeOut` resets the bump offsets with no retirement (`memory/cuda/Workspace.cu:326-340`). Pool frees wait only for allocation readiness (`CudaMemoryPool.cu:244-269`). Captured borrowed pointers have no owner for the life of the replay. | `cuda-copy-ownership.manifest.md` | R1 needs a physical-owner model. `BindingDescriptor` ownership gains `WORKSPACE_BORROWED(generation)`. Every asynchronous read or capture takes a lease on the backing generation, and `scopeOut` must honour live leases. D8 approved and the packet is applied. **Closed (2026-10-11).** Phase 0 status on CUDA against BuildStamp 2026-10-11T14:55:28Z: CudaWorkspaceLedgerTest 16/0/0/0 (milestone `96bff973`); CudaDataBufferCopyTest 132/0/0/0 (milestone `3e5a9c45`), up from the 124-test run -- the previously-recorded 22-error state (primary-pending event forcing a captured `cudaEventSynchronize` host-wait on `syncToSpecial`/`expand`, error 900; and raw `create` views with no backend owner at `close()`) no longer reproduces. |
| 22 | OpenVINO lowering: convolution, pooling, reduction and batchnorm defects; AvgPooling2D divisor encoding; copying for empty reductions. **Verified (2026-10-11).** Convolution kernel-size-from-weights: fixed under #8/F1. AvgPooling2D divisor: `excludePad = (extraParam0 == 0)` (`OpenVinoGraphBackend.cpp:3345`) matches native's contract -- `extraParam0==0` divides by the valid (unpadded, dilation-adjusted) overlap count, `==1` divides by the fixed `kProd` (`convolutions_pooling2d.cpp:155-160`); dilation is independently declined pre-compile (OpenVINO's `AvgPool` v1 has none), so the two divisor modes agree for every case this lowering admits. Batchnorm: eps-inside-`sqrt`, gamma/beta genuinely optional (not defaulted to 1/0), and a per-axis (not numpy right-aligned) broadcast reshape all match native's documented contract (`OpenVinoGraphBackend.cpp:1997-2076`). Reduction family: axes-from-iArgs with all-axes-when-empty and the keepDims bArgs/tArgs precedence (reduce_logsumexp excepted, handled separately) match each op's native shape-fn (`OpenVinoGraphBackend.cpp:2079-2093`). **Still open:** empty-input (zero-length reduced axis) reduction. No pre-compile decline and no special case exists for a reduce op whose input has a zero-sized dimension; whether OpenVINO's `ReduceSum`/`ReduceMax`/etc. node semantics for a zero-length axis match native's (sum/prod have defined identities; max/min/mean are the degenerate cases) was not checked, because it needs a running OpenVINO CPU build to observe empirically, not static reading -- the build was lock-blocked for this entire Phase 0 session. | batch53 handoff, item 5 | Extends #8. Closed except for the empty-reduction case above. Once CPU+OpenVINO is buildable: either confirm OV's reduce-node identity values match native's zero-length semantics empirically, or add an explicit pre-compile decline in `ovOpContractNativeReason` for a statically-known zero-sized reduced axis so the segment honestly falls back to native instead of silently risking a mismatch. |
| 23 | Vulkan matrix-band invalid controls don't raise the native error; linspace's wide payloads are incomplete | Handoff, item 3. **Re-verified (2026-10-11) against the current tree -- the problem statement and line citations immediately below (preserved for the record) are stale: the `VulkanOpLowerings.cpp:18688-18727` citation now lands inside unrelated `STACK`/`MERGE_MAX`/`TRIU` lowering code, and the fix described as needed is already present.** Original finding (stale): native raises when a non-negative bound is ≥ N (lower) or ≥ M (upper) (`generic/linalg/matrix_band_part.cpp:57-60`); claimed the Vulkan recipe loaded tensor bounds per replay and kept every band instead, and that lin_space computed in f32 unless an input is DOUBLE, rounding twice versus native's single double rounding. **Current state: both are already fixed.** `matrix_band_part`: `VulkanSegmentRecorder.cpp:17357-17427` (`buildMatrixBandPart`) statically declines an out-of-range constant bound pre-compile (17376-17382) and, for tensor-valued bounds, registers a lower-then-upper device status check via `plan.statusChecks` (17407-17423, matching native's check order and text), gated on `shaderInt64` for 64-bit bounds (17408-17409); `VulkanOpLowerings.cpp:27472` (`lowerGeneralMatrixBandPart`) stores `z` only when both bounds pass, leaving a rejected call's output untouched like native (comment at 27470-27471). `lin_space`: both the tensor-control form (`VulkanSegmentRecorder.cpp:11535-11587`) and the static/argument-generated form (`:11610-11642`) compute in f64 and `return ""` (decline pre-compile) when `!caps.fp64` (11551, 11626), matching native's double-precision `start + step*e` (`generic/tensor/lin_space.cpp:42-56`). **Tests already exist and are comprehensive**: `VulkanGeneralOpCoverageTest.matrixBandTensorBoundsRaiseTheOpErrorAndLeaveTheOutput` covers 8 bound integer types (including unsigned/wide with `shaderInt64` probing), static-iArg and tensor-bound out-of-range cases, lower-checked-first ordering, the output-left-untouched contract, and valid-bounds correctness; `linspaceReadsChangedDeviceEndpointsCountAndEndSpecified` covers device-endpoint re-read and skips devices lacking `shaderFloat64` (`fp64SkippedDevices`). No code or test change was needed for #23 -- it was already resolved (presumably by prior batch53 work), and this row's finding was never re-checked against the tree before being recorded as open. | Handoff, item 3 | **Closed (2026-10-11), pending build confirmation.** No further code or test change identified. Run `VulkanGeneralOpCoverageTest` on a Vulkan build to confirm empirically -- not yet run this session; the Vulkan chip build was lock-blocked for the whole Phase 0 session. |

**Found while running the Phase 0 suites (2026-10-11).**

| # | Defect | Fix | Status |
|---|---|---|---|
| 24 | Native skipped any op with an empty input (`DeclarableOp` default `EMPTY_SKIP`), including ops whose output is non-empty. `size`/`rank`/`shape_of`/`size_at` and full reductions left a reused output buffer's old contents; an empty axis list was read as "reduce nothing". | `DeclarableOp::execute` skips only when all outputs are empty; `LegacyReduce{Same,Float,Bool,Long}Op` and `reduce_sum`/`reduce_mean` (+`_bp`) run on empty input; `ShapeUtils::evalReduceShapeInfoEmpty` treats an empty axis list as a full reduction. `EmptyInputNonEmptyOutputContractTest` pre-fills outputs with a sentinel so a skipped kernel cannot pass. | CPU: 10/10, including new rows for `Min`, `Prod`, and `Max` partial reductions with and without keepDims. CUDA: 20/0/0/0, including the new rows. The CPU-only defect was a Java short-circuit in `NativeOpExecutioner.exec(ReduceOp)`: it never called native for empty input and wrote 0 for every reduction, which is wrong for `Max`/`Min`/`Prod`. Native already writes `OpType::startingValue`, so empty input now goes to native, as in `CudaExecutioner`. Rule recorded in S1 (§3). |
| 25 | `detectFrozenConstants` froze shape-only ops (`size` etc.) even when their input's shape is data-dependent (downstream of NMS), so CUDA graph replay returned the first step's count on every step. | One shared closure, `dsp::computeDynamicOutputSizeTaintedSlots` (`DspAnalysisUtils.h`). It marks every slot that is a data-dependent-output-size producer (`hasDynamicOutputSize()`) or that reads one, directly or transitively. It is computed from the op wiring alone and is separate from `flags.isDynamicShape`, which warmup drift also sets (KV-cache slices). `detectFrozenConstants` uses it to decide which slots may freeze. `buildSegments` uses it to keep tainted slots that are not frozen out of capturable ranges, for every replaying backend. The never-freeze rule stays `STATEFUL`-only. Host-readback ops have static shapes and do not mark slots, so constant-weight `ggml_dequantize` still freezes. The same closure also seeds `flags.isDynamicShape` once the slots are wired. This is one-way: drift never seeds the closure. Before this, only producers were seeded at compile time, and consumers were marked only by phaseWarmup's transitive pass or by observed drift. | Freeze half fixed: the wrong values are gone. Capture half fixed: `buildSegments` exclusion; the 6 CUDA_GRAPHS capture errors are gone. `DspDynamicOutputSizeTest` CUDA went from 18/24 to 22/24. Regression exposed: AUTO V3 OUTPUT/OUTPUT_DIRECT fails at step 2. The consumer segment `{multiply, abs(sel), size(sel)}` is no longer capturable, so it seals to emulated `FUNCTIONAL_REPLAY` with frozen contexts. On the AUTO path phaseWarmup never runs. V3's warmup steps keep the same selected count, so nothing marks `abs(sel)` dynamic, and it replays the stale [5] shape when the count drops to 0. V2 passes only because its count drifts during warmup. Fixed by seeding `isDynamicShape` from the closure in both plan-construction paths: `NativePlanCompiler.cpp` after the per-slot wiring loop, and `NativeDynamicShapePlan::fromSerializedPlan` after the wiring checks. The seed emits `DSP_DIAG(SHAPE) DYN_OUTPUT_SIZE_CLOSURE`. No header changed. Result: CPU 24/0/0/12 (the skips are CUDA-only rows); CUDA 24/0/0/0. |
| 26 | Reducing a zero-length axis with keepDims kept the axis at extent 0 (`[2,0,3]` over axis 1 gave `[2,0,3]`, not `[2,1,3]`). The output was empty, so no identity was ever written. OpenVINO computes `[2,1,3]` and fails on the native-sized buffer ("Could set new shape: [2,1,3]"). This first looked like an OpenVINO empty-output bug. | Root is in the native shape functions: `ShapeUtils::evalReduceShapeInfoEmpty` (`helpers/impl/ShapeUtils.cpp:196-197`) and `ShapeUtils::evalReduceShapeInfo` (~333) both say `extent == 0 ? 0 : 1`. 7781517b44 added that rule ("Fix TF Graph Import test failures"), along with `dimensions.empty() → input shape` early returns in the `reduce_{sum,max,min,prod}` shape functions, which treat TF `axis=[]` as a no-op. Both conflict with `EmptyTests#testEmptyReduction_1` (`[2,1,3]` zeros), NumPy/ONNX/TF, and row #24's contract (an empty axis list means a full reduction). TF `axis=[]` no-op semantics belong in import mapping. | Fix in progress (CPU agent): reduced axes get extent 1, and each reduce op writes its identity into the now non-empty output. The TF-import empty-reduction tests from 7781517b44 must stay green. Also under review: the same commit made `evalBroadcastShapeInfo` broadcast 0 against N>1 to N, which NumPy rejects. |
| 27 | Eager batchnorm with `applyOffset=false` crashes with SIGSEGV in `NDArray::shapeInfo()+0x9` (`DspOpenVinoAccuracyTest#testBatchNormApplyOffsetFalse`, through `runEager` → `InferenceSession.executeCustomOp` → `execCustomOp2`). It does not depend on OpenVINO. | `hs_err_pid2526886.log` (CPU). Most likely the absent optional beta input is being dereferenced. | Valgrind single-method run queued (CPU agent). The crash makes the whole fork invalid, so `DspOpenVinoAccuracyTest` has no valid CPU result until this is fixed. |
| 28 | Under DSP, legacy `Sum` with a wired, empty runtime axes input reduced everything to a scalar; eager returns the input (`OnnxScopedExportTest#emptyRuntimeReductionAxesAreANoop`, `LegacyReduceEmptyAxesContractTest` sum rows). The identity branch in `LegacyReduceSameOp` never ran: `NativeDynamicShapePlan::fromSerializedPlan` resolved ops by name first, so the legacy slot named `reduce_sum` got the declarable `reduce_sum`, whose D7 contract reduces all. The synonym-clash check only caught names remapped by `DECLARE_SYN`. `NativePlanCompiler` already built the legacy wrapper for every legacy slot, so the two plan builders disagreed. The same substitution hit legacy `Max`/`Min`/`Prod`/`Norm1`/`Norm2`; `Mean` passed only because declarable `reduce_mean` kept the identity. | `fromSerializedPlan` builds the legacy wrapper for every slot Java classifies as legacy (family + opNum), as `NativePlanCompiler` does. Name lookup is for non-legacy slots only; the synonym-clash special case is subsumed. `LEGACY_TRANSFORM_ANY` joins the wrapper switch, so every Java wire code is covered. Triton, Vulkan, MLX, CpuIR and Hexagon key on `opName` or (family, opNum) and are unaffected. Three keys were not: every legacy wrapper shares the `"LegacyOp"` descriptor with hash -1, so (a) the process-wide segment cache keys (`NativeDynamicShapePlan_segments.cpp` range and standard keys) and the OpenVINO island key mixed `opHash` and could not tell legacy ops apart, (b) legacy activations lost the `ACTIVATION` trait that FusionPass bias-activation passes match, and (c) the oneDNN Graph catalog and the TPU KernelSpec lookup, both keyed on `opHash`, found nothing. Both plan builders now stamp `legacyOpIdentityHash(family, opNum)` (`LegacyOpTypeCodes.h`) onto the plan-owned wrapper's descriptor. `LegacyTransformStrictOp` and `LegacyScalarOp` add `ACTIVATION` op-locally by opNum. oneDNN aliases legacy scalar RELU and transform-same Square. KernelSpec aliases legacy strict Tanh, Sigmoid and HardSigmoid (`KernelSpecRegistry::addDescriptorAlias`). | Fix applied; CPU and CUDA verification pending (DSP core batch, contract rows, D7 control rows, oneDNN Graph tests). Open: TPU legacy scalar RELU/ELU (`LegacyScalarOp` is op-locally `BINARY_ELEMENTWISE`, so the unary specs reject it) and legacy Mish (no declarable op to register a spec against). |

The raw-bit constant keys (already applied) set the rule for §0.5: every
scalar and constant that enters an artifact key is hashed by raw bits, so NaN
payloads and ±0 key distinctly.

### Phase 1: Contracts, observe-only (no behaviour change)

- Build the LIR frontend and the middle-end passes with the verifier (§0.2,
  §0.3) next to the existing paths, and dump golden LIR for the model
  segmentations. No backend consumes LIR yet.
- Compute each target's guard-set key next to the existing key. A DSP_DIAG
  COMPILE event reports both, and a counter tracks disagreements.
- Add the legacy (family, opNum) spec key, and add specs for the legacy unary
  family.
- Add the remaining consistency-gate legs: Triton `buildOpTable`, the Vulkan
  catalog (hash, recipe, dtype masks, scalar defaults), the NVRTC/PTX name
  chains, and the CpuIRBuilder/MLX chains.
- Add `RecipeSpecRegistry` with a `RecipeSpec` for each structural recipe in
  use, and describe each backend's existing recipe support as `RecipeImpl`
  records (§0.4.1). The gate reports every place a backend accepts something
  its records do not declare.
- Add a parity harness in platform-tests: spec op × backend × dtype × layout
  (C, F, offset view, stepped view) × in-place, plus special inputs (NaN, ±0,
  rounding ties). It compares against native eager, with named `@MethodSource`
  cases.
- **Gate:** the DSP regression gate is unchanged, and the catalog gate is green
  on CPU and CUDA.

#### Phase 1 integration facts (verified against the tree, 2026-10-11)

These correct assumptions made earlier in this ADR.

- **There is no single lowering point.** `compileAndSealSegments`
  (`NativeDynamicShapePlan.cpp:6291-6435`) is one of several, and it has its own
  seal-time `lowerSegment` (`:6342-6348`). The others are the platform precompile
  hooks: CPU (`graph/cpu/NativeDynamicShapePlan_cuda_stubs.cpp:204-339`, key at
  `:273-275`, `lowerSegment` at `:277-281`), CUDA
  (`NativeDynamicShapePlan_cuda.cu:1286-1400`, key at `:1324`, `lowerSegment` at
  `:1371-1375`) and Vulkan at record time. There are also mid-execution compiles
  (`NativeDynamicShapePlan_segments.cpp:1439`, behind the phase guard at
  `:1396-1408`; `NativeDynamicShapePlan_gpubackend.cpp:643`). The observe-only LIR
  build must cover all of them, or report which entry point it saw.
- **The observe-only hook goes between `:6292` and `:6299`,** gated on
  `DSP_DIAG_ENABLED(COMPILE)`. It reports and never throws, because a throw
  there reaches `invalidateCompilation` (`:6286`) and so changes behaviour.
- **LIR lifetime follows compilation, not the plan.** `phaseFreeze` (`:5479`)
  runs `resegmentForFreeze` (`:5620`) and then `invalidateCompilation` (`:5668`).
  The next execute redoes `detectFrozenConstants` (`:4547`) and `phaseCompile`
  (`:4588`). So the LIR is rebuilt after every invalidation and is never cached
  across one.
- **FusionPass does not rewrite chains.** `commitFusedRun`
  (`FusionPass.cpp:1057-1076`) only attaches `FusedChain` metadata. Member slots
  keep their identity, legacy key and arguments. The LIR frontend therefore
  reads fused runs from that metadata, not from `fused_elementwise_chain` slots.
- **FUSED_\* coverage.** 47 opcodes (`fusedElementwiseChain.h:46-105`); 13 have
  `KernelSpec`s. The other 34 need specs before any lane can drop its
  hand-written case: GELU, EXP, LOG, ABS, NEG, SQUARE, SQRT, SWISH, SILU, MISH,
  RSQRT, RECIPROCAL, SIGN, ERF, ERFC, LOG1P, CEIL, LEAKY_RELU, FLOOR, ROUND,
  SIN, COS, SELU, SOFTPLUS, SOFTSIGN, HARDTANH, RELU6, MOD, ATAN2, FLOORDIV,
  REVERSE_DIV, REVERSE_SUB, SQUARED_SUB, MUL_NO_NAN.
- **Before I1, `KernelSpec` lacked** a required flag on `ScalarParamSpec`
  (`KernelSpec.h:73-77`), an `AccT` on `ReductionTripleSpec` (`:84-89`), and a
  legacy (family, opNum) key (`:91-110`). There are 17 pilot specs. Specs are
  stored by name; a side index maps the descriptor hash from
  `OpDescriptor::getHash()` (`KernelSpec.cpp:129`) to that name. The only runtime consumer is the
  TPU `StableHloGraphLowering` (`canLowerSlot` `:204`, which rejects reductions
  at `:228`).
- **Admission keys differ by backend.** TPU, oneDNN and Vulkan use the
  descriptor hash; Vulkan also uses `findVulkanLegacyKernelEmitter(family,
  opNum)`. The others are name-keyed. NVRTC and PTX hard-code legacy numbers
  (`kJitLegacyScalarPow = 31`, `kJitLegacyTransformSameClipByValue = 19`).
- **`BindingDescriptor` sources.** Slot identity, wiring, args and flags come
  from `SlotIdent`, `SlotWiring`, `SlotArgs` and `SlotFlags`. Output shapes come
  from `outputSlots_`/`ShapeCache`. External-input role and in-place writes come
  from `externalInputIsVariable_`/`IsPlaceholder_` and
  `externalInputWrittenInPlace_`. Constants come from `frozenConstantSlot()`.
  Ownership is `slotOwnership_`, whose `BufferOwnership` has six values: UNSET,
  SLOT_OWNED, VIEW_OF_SLOT, VIEW_OF_WEIGHT, WEIGHT, WORKSPACE.
  `WORKSPACE_BORROWED(generation)` (#21) is a seventh. Liveness, the colour map
  (computed in `phaseWarmup`) and the requested-output set are already per-plan
  tables.
- **The segment shape key is tied to plan numbering.**
  `computeSegmentShapeKey` (`NativeDynamicShapePlan_segments.cpp:640-919`)
  hashes the start and end slots, absolute wiring indices and the plan-wide
  requested set. Two identical segments in different plans therefore key
  differently. It does not hash element offset, internal dtypes, device, arch or
  toolchain. The guard-set key renumbers segment-relatively, as OpenVINO's
  `computeIslandTopologyHash` (`OpenVinoGraphBackend.cpp:1093-1160`, declared at
  `.h:186`, called at `:3764`) already does.
- **DSP_DIAG limits.** Messages are capped at 512 bytes, the ring holds 65 536
  events, and there is no counter primitive. The LIR dump is one event per row,
  and key disagreements are counted in the compile report, not in DSP_DIAG.
- **Stale citations.** NVRTC `:189` is now `:286` and `:320` is now `:417`. The
  comment at `KernelSpecConsistency.h:25-29` no longer matches the code.
- **`-fno-threadsafe-statics` is not in effect.** `cmake/CompilerFlags.cmake:27-33`
  and `:307` forbid it (MLIR TypeID ODR, `IsolatedFromAbove`). Function-local
  statics are thread-safe C++11 magic statics, so `KernelSpecRegistry::impl()`
  (`KernelSpec.cpp:116-119`) is not a race. New singletons follow the
  neighbouring file. The comments that claim the flag is set are stale. Fix the
  `.cpp`/`.cu` ones when those TUs are touched anyway, and the header ones
  (`OpCategoryTable.h:75`, `TritonIRBuilder_internal.h:100`) only in a header
  batch.
- **There is no `GraphExecutionMode` for MLIR CPU JIT.** The CPU AUTO order is
  Triton, MLX, oneDNN, OpenVINO, ACL, NNAPI, ARM_HYBRID, MLIR CPU JIT, then
  slot-by-slot (`GraphExecutionMode.java:33-34`). On a oneDNN-enabled CPU build a
  test cannot force MLIR CPU. `segmentCompiledBackend` returns the backend
  `name()`, for example `"MLIR CPU JIT"` (`MlirCpuGraphBackend.h:60`). Replay
  handles report `"CUDA"`, `"Vulkan Compute"`, `"Functional"` and so on.
- **Legacy semantics the specs must encode.**
  - `simdOps::Mod` is `d1 - floor(d1/d2)*d2` computed in X. It is floored for
    floating X and truncated for integer X, so the spec splits by dtype class.
  - `FloorMod` uses `sd_fmod` plus a sign adjustment, so it needs `FMOD`.
  - `Round` rounds ties away from zero (the existing `ROUND`). `Rint` rounds
    ties to even, so it needs a new `RINT`.
  - Legacy `GELU` is `x * sigmoid(1.702x)`. `PreciseGELU` is the tanh form with
    0.044715. Neither is erf GELU, so each spec names its variant.
  - The Vulkan legacy catalog is enumerable through
    `getVulkanLegacyKernelEmitterCatalog()`. Legacy equations come from their
    KernelSpec rows; `vulkanLegacySemanticRecipe` was deleted (ADR-0141,
    2026-10-23).

#### Phase 1 increments

The design rules every increment follows:

- **No unrelated CMake/admission changes.** New `.cpp` files go under
  `graph/lowering/{,impl/}` and `graph/kernelspec/impl/`; existing graph-source
  discovery admits them on CPU, CUDA and Vulkan. Backend legs stay in their
  already-filtered TUs. I13's explicit generation dependency and per-build fact
  hand-off are the necessary exception: immutable build-generated tables cannot
  be delivered by an observe-only runtime sweep.
- **No change to `NativeDynamicShapePlan.h`.** Each hook is a statement block
  inside an existing member function that copies the private tables it needs
  into a POD `LirPlanView`.
- **No new native exports, no Environment option, no JavaCPP regeneration.**
  Lowering stats reach Java as a `"lowering"` object in the existing
  `dspDiagGetJsonReport`. Leg results reach Java through the existing
  `kernelSpecCatalogReport`, whose first line stays byte-compatible with
  `KernelSpecCatalogConsistencyTest`.
- **Existing descriptor resolution is protected.** New legacy-family and FUSED
  specs use separate indexes rather than introducing new canonical descriptor rows.
  `hashIndexedSize` counts canonical spec descriptors (17 full-build pilots), not
  the raw hash-map size: the three existing legacy descriptor aliases also occupy
  that map and must remain resolvable by `StableHloGraphLowering`. Report alias
  counts separately; never remove working aliases to satisfy the canonical count.
- **Hooks never compute a shape key.** `computeSegmentShapeKey` hashes the values
  of small inputs, which needs a device-to-host read. Hooks reuse the key the
  surrounding code already computed. Guard keys read host shapeInfo only.
- **Hooks never throw.** Each hook body sits in `try { … } catch (...)`, counts
  observer errors, and runs only under `DSP_DIAG_ENABLED(COMPILE)`.
- **Frontend lookup order.** The legacy (family, opNum) key comes first, because
  a legacy wrapper's descriptor is family-level. The descriptor hash is next. An
  explicit `fused_elementwise_chain` expands into one op per member, keyed by
  (FUSED, code). Anything else is `OPAQUE(reason)`.

Each increment is a full mvn build of libnd4j plus bindings on CPU and CUDA,
and on Vulkan where marked. Tests run from `platform-tests/`.

| # | Increment | Gate |
|---|---|---|
| I1 | `KernelSpec` contract fields: `ScalarParamSpec::required`, `KernelAccType` on `ReductionTripleSpec`, and `legacyFamily`/`legacyOpNum`. Registry gains `findLegacy`, `findFused`, `bindFusedCode` and `hashIndexedSize`. The report gains an index line and one `spec` line per spec. | `kernelSpecsMatchOpCategoryTable` stays green. New `registryIndexes` passes with hash=17, legacy=0, fused=0. CPU, CUDA and Vulkan build. |
| I2 | Append exactly `ERFC`, `ATAN2`, `FMOD`, `RINT`, `ASIN`, `ACOS`, `ATAN`, `SINH`, `COSH`, `ASINH`, `ACOSH`, `ATANH`, `TRUNC`, in that order after `LOG1P`. Update arity, name, boolean classification and the dormant MLIR compatibility interpreter. Keep published ordinals 0–34 and existing behavior unchanged; no `TAN` or inferred extra primitive. The TPU StableHLO emitter rejects each addition explicitly before emitting body text, with an implementation reason. | Catalog gate is green; query-only `exprOp` report rows verify ordinals/name/arity/boolean metadata through the existing ABI. No runtime consumer is wired. TPU behavior for existing expressions is unchanged; TPU build/hardware and new-op numerical coverage are not inferred from metadata tests. |
| I3 | Specs for the legacy functors the 47 FUSED codes run, plus the `silu` canonical spec and the native-fused MUL_NO_NAN spec (amended below). Bind all 47 FUSED codes with operand roles: 14 to canonical specs, 32 to legacy specs, 1 to the native-fused spec. Each legacy spec's category must match its legacy family. | `registryIndexes` passes with hash=18, legacy=32, fused=47, nativeFused=1, 51 specs and no `FUSED_CODE_UNBOUND`. The 17 prior descriptors and 3 aliases are unchanged. |
| I4 | Leg runner plus the CPU-MLIR and MLX legs. | `backendLegsRan` on CPU with 0 issues. |
| I5 | Triton `buildOpTable`, NVRTC and PTX name-chain legs. They probe with synthetic slots that carry spec-default scalars. | `backendLegsRan` on CUDA with 0 issues. `NvrtcEagerMathParityTest` stays green. |
| I6 | Vulkan leg, plus extraction of the scalar defaults into `VulkanRecipeScalarDefaults.h` with every literal kept unchanged. This is the only Phase 1 edit on an execution path. | `backendLegsRan` on Vulkan. `VulkanKernelEmitterStrictReplayTest` is unchanged. |
| I7 | `RecipeSpecRegistry`, `RecipeImpl` records for Triton structural rows, the Vulkan recipe enum and the CpuIRBuilder sets, plus the recipe leg. | `recipeLegGreen` on CPU and CUDA. Any `UNDECLARED_RECIPE_ACCEPTANCE` is a real mismatch and gets a root-cause fix. |
| I8 | LIR core: types, frontend, verifier, golden dump, observe hook and stats, the `"lowering"` report object, and the SEAL hook only. | `LirObserveTest`: outputs are bit-identical with COMPILE off and on; segment count, compiled backend and seal state are equal; build, verifier and observer failures are 0. `LirGoldenTest` on synthetic graphs, keyed by chip. |
| I9 | Middle-end passes (`canonicalize` with no operand reordering, `decompose`, `foldViews`, `escapeAnalysis`, report-only `aliasLegality`), with the verifier after each pass. | Per-pass rows appear and verifier failures are 0. Goldens are regenerated and reviewed. |
| I10 | Per-target guard-set keys and the four disagreement counters (informational in Phase 1). | Identical subgraphs at different positions share a guard key. A dtype change moves both keys. `0.0` and `-0.0` differ. A stride change moves the Triton key but not NVRTC/PTX. An offset view moves the Vulkan key but not Triton. |
| I11 | The remaining entry-point hooks: CPU_PRECOMPILE, CUDA_PRECOMPILE, both MID_EXEC sites, VULKAN_RECORD and CUDA_GRAPH_CAPTURE. | Per-chip entry coverage. A placeholder shape-change graph shows a MID_EXEC entry. The DSP regression gate is unchanged. |
| I12 | `SpecOpParityTest`: spec op × mode × dtype × layout (C, F, offset view, stepped view) × in-place, special inputs, raw-bit comparison against native eager. It can start after I3. | Every spec has a SameDiff builder or a listed reason it has none. A backend that does not admit an op counts as coverage, not as a pass. Mismatches are bugs to fix. MLIR CPU parity needs an explicit execution mode; that is a separate feature decision. |

| I13 | Build-time `LegalizationTable` artifact: pure snapshot-based generation over authored contracts and per-build admitted backend facts (`TargetInfo`, `LegalizeAction`, POD `LegalizationEntry`, `ReplayClass`, `DriftRecovery`; ADR-0137 §1.5, ADR-0139 §4). Wire generation into canonical Maven/CMake dependencies and compile immutable rows. No process-init stand-in; runtime admission consumers remain disabled until Phase 2. Build-generation wiring is the explicit exception to Phase 1's otherwise unchanged CMake admission. | `platform-tests` verifies deterministic regeneration, admitted-target coverage, actual artifact freshness and no runtime generation. CPU/CUDA and relevant backend CI builds validate the generation dependency. |
| I14 | Compare the actual I13 build-generated artifact with test-only regeneration from live contract snapshots and admitted-build facts in `KernelSpecCatalogConsistencyTest`. Check `TargetInfo`/`GraphBackendPlanningPolicy` agreement on `defaultReplayClass`/`defaultDriftRecovery` (§0.6). | Missing/stale rows, lost aliases, backend-fact and replay-policy disagreements fail from Phase 1. Two calls to the same generator prove determinism only, never artifact freshness. No production startup regeneration. |
| I15 | Metal: `Schedule`'s construction path gains a `forMetal()`-profile case (ADR-0137 §1.7). `metal.recorderAvailable` stays `false`, so admission does not change. | Compiles everywhere (a no-op off Apple). An `#ifdef SD_METAL`-gated gtest construction test passes on macOS CI (`test-metal` profile). It follows `IslandCapturePolicyTests.cpp`'s synthetic-slot pattern but links the real `impl/IslandCapturePolicy.cpp` rather than an inline copy. Zero behaviour change on Linux/CUDA. |

Goldens and milestones for Vulkan are keyed by chip/classifier only, never by
device or vendor.

**I1 implementation checkpoint (2026-10-14).** The contract fields, separate
legacy/FUSED indexes and deterministic catalog report are implemented. Full native,
preset and bindings installs succeeded on CPU, CUDA and Vulkan; both catalog tests
passed on each backend (milestone `248b3362`). The report retains 17 canonical
specs, zero legacy/FUSED entries, all three working descriptor aliases and 20 raw
hash entries, with no lookup failures. Existing scalar defaults, expression bodies
and the report's first line are unchanged. Registration rolls back only its incoming
keys under the existing mutex if index allocation throws; allocation fault-injection
coverage is not claimed. No runtime lowering hooks or startup generation were added.
A Vulkan polygamma builder-API compile blocker was also repaired through the existing
typed conditional helper and verified by its unchanged eager/view and strict replay
checks (`619e036f`). These receipts close I1, not I2–I15 or TPU hardware qualification.

**I2 implementation checkpoint (2026-10-14).** The bounded 13-op extension above
is implemented without renumbering any of the 35 prior primitives. All four central
switch sites agree, and the existing catalog-report ABI now exposes 48 helper-derived
ordinal/name/arity/boolean rows without registration mutation or startup generation.
Full CPU, CUDA and Vulkan native/preset/bindings installs and all three catalog tests
passed on each backend (nine methods; milestone `befaa953`). Independent source review
found no blockers. The MLIR compatibility interpreter remains unwired; its compile
anchor checks API availability, not numerical execution. TPU rejection of the new
nodes is source-reviewed only, not a TPU build, runtime or hardware receipt. No
existing TPU mapping, pilot expression body or execution admission was changed.

#### I3 prerequisite amendment — approved 2026-10-15

Approved as written below, under the 2026-10-14 delegation of open review calls
(`docs/REMOTE_CONFLICT_REVIEW_RESULTS.md`, "Decisions"). The implementation and its
receipts are in the I3 checkpoint that follows the amendment.

The native-source audit found that “13 pilots + 34 legacy specs” is not a complete
identity or type contract. The 47 implemented FUSED codes are the noncontiguous sets
`0–3`, `10–42`, `50–59`. Two members have no real legacy tuple: SILU materializes
its sigmoid before multiplication (unlike legacy Swish), and MUL_NO_NAN is the
native fused RHS-zero rule, not Multiply, SafeDivide or DivideNoNan. Inventing
legacy keys or inserting extra canonical descriptors is not an acceptable fix.

The proposed prerequisite remains authoring/observe-only, with these decisions:

1. **Inventory:** start with the closed 47-code native FUSED inventory and the
   real legacy invocation forms it needs. Do not equate this with all 83 tuples
   in the five unary macro families. Broader family coverage, including native
   Tan, is a separately enumerated increment; no `sin/cos` substitute or silent
   extension of I2 is authorized.
2. **Genuine identities:** support native-FUSED authored identities tied to the
   actual implemented helper code and its source authority, alongside canonical
   and real legacy identities. SILU and MUL_NO_NAN must not acquire fabricated
   legacy numbers. These identities occupy no canonical descriptor/hash rows;
   preserve the 17 existing canonical descriptors and all three descriptor aliases.
3. **Typed contracts:** describe input, output, storage and computation types
   independently, using framework dtype/promotion rules and one shared authored
   definition with dtype-signature variants. Integer Mod must remain integer
   arithmetic, not `TRUNC(float division)`. FloorDiv must retain its native double
   quotient, and FLOAT-family input-to-output conversion must remain explicit.
   No FLOAT-only mask or precision probe may stand in for an unrepresented native
   contract. Existing pilots, masks and consumers retain their current behavior.
4. **FUSED binding profiles:** record operand roles, actual required clip bounds
   and fixed scalar specializations separately from a legacy invocation. RELU6's
   scalar wrapper remains binary-category and requires its real scalar source;
   its FUSED member fixes threshold to positive zero. Preserve SWISH/SILU storage
   boundaries, RHS roles, NaN/signed-zero rules and native dtype coverage rather
   than filling the map with similarly named operations.

Before registration, the amended contract needs independent definition/signature/
operand-binding tests through the existing catalog/report surface. The 47-code
binding fixture must assert exact codes and provenance, not only a count. Report
legacy and total-spec counts from the chosen real inventory; do not force 34 or 51.
Keep all published I1/I2 ordinals, the canonical/alias indexes and report prefix
stable. No new runtime wiring, backend admission change, Environment option, native
export, startup generator or backend-local copy of an op equation belongs here.

**I3 implementation checkpoint (2026-10-15).** The amended inventory is registered
in `KernelSpecFusedMembers.cpp`. The catalog report reads
`indexes hash=18 legacy=32 fused=47 descriptorAliases=3 hashEntries=21
lookupFailures=0 nativeFused=1`, and the cross-check finds 0 issues over 51 specs.

- **Canonical, 18.** The 17 prior pilots are unchanged. `silu` is new: it has its
  own declarable op (`llm_ops.cpp`), descriptor and `OpCategoryTable` row, so it
  takes one more hash row (20 to 21 raw entries). It is not a FUSED-only
  identity. Its body is `storageRound(sigmoid(x)) * x`, because the op stores
  the sigmoid before multiplying. Legacy Swish rounds once (`silu(x)` in
  AggregateType).
- **Legacy, 32,** each named `<family>/<functor>` with its real (family, opNum):
  14 TRANSFORM_STRICT, 8 TRANSFORM_SAME, 2 TRANSFORM_FLOAT, 2 SCALAR (LeakyRELU,
  RELU6) and 6 PAIRWISE_TRANSFORM.
  - The non-float instantiations are separate signatures with their own notes:
    integer Mod is C `%`, FloorDiv converts a floored double quotient, and Atan2
    is `atan2f` truncated to the storage type.
  - FloorDiv's float signature computes in DOUBLE. The TRANSFORM_FLOAT
    signatures keep x's type independent of z's float type (`ANY_IN_MASK`,
    computed in the output type).
- **Native-fused, 1.** `fused_elementwise_chain/MUL_NO_NAN` is named by its
  native source (`fusedChainStep FUSED_MUL_NO_NAN`). It has no hash or legacy
  row: `y == 0 ? +0 : x * y`.
- **Bindings.** The 47 codes bind 14 canonical, 32 legacy and 1 native-fused
  target. Each records operand roles (chain value first), fixed scalars (RELU6's
  threshold is +0) and the storage mask the build compiles the fused kernels for.
  `everyFusedChainCodeIsBound` asserts every code, member name and target.
- **Native rounding stays in the bodies.**
  - Constants and scalar parameters rounded to T before use: GELU's 1.702f, the
    SELU constants, the Log epsilon substitution, and the `relu` and `elu`
    pilots' `storageRound(scalarParam(0))`. The legacy SCALAR specs take their
    scalar as input 1, which is already of the storage type.
  - The HALF cap of `sd_exp<float16>` at 65504, expressed as a storage-rounding
    probe and stated in the spec notes.
  - `sd_max`/`sd_min` as selects rather than MIN/MAX nodes, keeping their NaN
    and signed-zero results: RELU6(NaN) is 6, Sign(NaN) is 0, and HardTanh
    passes NaN and -0 through.
- **Not claimed.**
  - Bodies are authoring and observe-only: no emitter consumes them.
  - ERFC and ATAN2 are I2 primitives with no runtime interpreter. The TPU
    emitter rejects them.
  - Bit equality with native under compiler FMA contraction is I12's job
    (`SpecOpParityTest`), not this checkpoint's.

Receipts:

- CPU: full native, preset and bindings install. `KernelSpecCatalogConsistencyTest`
  passes 5/0; `ScalarOpDtypeContractTest` (14) and `LegacyOpContextValidationTest`
  (13) pass in the same run.
- CUDA: full native (Triton on), preset and bindings install. The same three
  classes pass 59/0: the catalog 5, `ScalarOpDtypeContractTest` 28 and
  `LegacyOpContextValidationTest` 26. The CUDA artifact runs in multi-backend
  mode, so the two parameterized classes run once for CUDA and once for the
  secondary CPU backend.

### Phase 2: Admission

- Generate capability records from each spec plus each `LoweringPolicy`, and
  read structural support from `RecipeImpl` records.
- The following consume them: `canResolveSegment` for Triton expression ops,
  NVRTC, PTX, CPU-MLIR and MLX, plus Vulkan `opIsRecordable`.
- Assert the "admitted means it compiles" invariant.
- **Gate:** model segmentation dumps (qwen, gemma, lfm2-extract) are identical
  before and after, or every difference is explained.

### Phase 3: Elementwise skeletons

**Triton is the reference lane.** It works in production. This cleanup was
triggered by Vulkan's per-op rewriting, not by Triton. So the order is:

0. **StableHLO builds and interprets a 1-op `LirModule`** (ADR-0137 §6). This
   is LIR's first real consumer. Phase 1 is observe-only, so it was moved
   here from Phase 1. TPU is the one backend that already lowers from a
   single op definition, so it proves the LIR → emitter handoff with the least
   rewriting.
   - **Exit:** HLO is byte-identical to today's `HloIRBuilder` output. That
     comparison is host-side and needs no TPU. The TPU/PJRT suite is
     unchanged wherever hardware is available.
1. **Vulkan generic pattern.** This is where the rewrites recur and where
   retiring hand cases pays off most.
2. **CPU-MLIR and the eager `MLIREngine`,** sharing one policy.
3. **NVRTC/PTX C-source policy.**
4. **Triton last, one op at a time.** A Triton hand case is replaced only when
   the generated TTIR is byte-identical, or when exact parity plus the 250-token
   sweep shows no change. Triton's sections, arg tables and runtime are not
   reshaped to fit the new stages; they are the model those stages copy.

Hand-written cases keep shadowing the generated ones until parity is proven.
After that they are deleted (decision 1).

**Gate:** parity is exact, and benchmarks are within noise.

### Phase 4: Reductions

- Apply the spec triple to:
  - Triton, as an ordered-tree schedule with an explicit `AccT`;
  - Vulkan `reductionCallbacksFor`;
  - CPU-MLIR;
  - a new StableHLO reduction recipe for TPU.

### Phase 5: R1/R2 consolidation

ADR-0138 P5.1–P5.10 is the increment plan. ADR-0139 owns the array and plan
lifecycle side of this phase:

- the single `BindingTable` shape and its consult points (§5);
- `DriftRecovery` (§4);
- the capture-admission invariant (§6), including the rejection of WORKSPACE
  slots that hold an outstanding D8 lease;
- the prepare/register remediation of the 24 raw sync calls in 10 helper files
  (Hook H).

The bullets below are the outline; where they differ, those two ADRs govern.

- One `BindingTable` and one coherence stage.
- Shared replay-class code. Triton's existing arg-table refresh and
  prepare/register path is the reference implementation of `ARG_REFRESH` and
  device coherence. It is extracted into the shared component, not rewritten.
  Other lanes adopt it.
- Scratch moves into the plan arena.
- Vulkan pipelines compile at seal instead of during recording.
- **Named invariant, enforced before merge: nothing is captured inside a
  replay range unless it has a registered per-replay refresh mechanism.**
  This has been broken three times, by three different code paths, and was
  reverted each time (ADR-0136 §B.3, §B.5c, §B.6c; two of those were
  -57% to -74% throughput losses). It is enforced at capture admission
  (`isGapRangeCaptureSafe`, `NativeDynamicShapePlan_gpubackend.cu:1693`, and
  each backend's equivalent) and fails closed. A standing, named regression
  test covers it. It does not belong in `BufferPointerSnapshot`, which checks
  pointer drift after the fact.
- Before merge, each ADR-0136 §C preservation item (C.1–C.6) has its own
  named regression test. The arg-table fast-path hit rate and `gapExec`'s
  share of step time are reported as GRAPH_REPLAY counters, so that
  consolidation cannot quietly drop a fast path (ADR-0136 §D.1).
- This is the riskiest phase, because it touches capture and replay. It comes
  after the math is unified and covered by parity tests.

### Phase 6: `ArtifactStore` and AOT

- Unified tiers, per-key compile locks, and the SDZ `sdx-cache` manifest keyed
  by plan hash plus segment index.

### Phase 7: Runtime scalars and per-backend `KernelExpr` translators

- Vulkan push constants and Triton kernel args, with the ADR-0115 ABI bump.
- Backend-owned `KernelExpr` translators for MLX, OpenVINO, NNAPI and Hexagon
  (ADR-0138 P7.2–P7.5), each into its own target API, with total-or-reject
  legality.

## Decisions

Recorded 2026-10-10:

| # | Outcome |
|---|---|
| 1 | **Accepted.** The goal is one IR op definition per op. Once the parity gate passes, expression-shaped hand cases are deleted. |
| 2 | **Accepted.** |
| 3 | **Accepted.** |
| 4 | **Accepted: prune the HIP graph-backend scaffold.** It can never be built (no `SD_HIP` option exists). The AMD backend is **ZLUDA**: the CUDA ABI on AMD, with ROCm libraries filling the gaps (MIOpen and similar). The user runs it on AMD hardware. **NVRTC and PTX are not ZLUDA lanes.** They are light-dependency CUDA JIT lanes that give a speedup without Triton's dependency weight, and stay first-class. See "AMD lanes" below. |
| 5 | **Accepted.** Vulkan stays a recorder. |
| 6 | **Accepted.** |
| 7 | **Accepted** (2026-10-10, "try it but test it well"). Data-dependent output extents (Phase 0 #19): the shape function allocates the capacity, the op writes the selected count on the device and narrows its output, and DSP publishes the narrowed shape. The rejected alternative was keeping NMS-class ops as declared native gaps on every compiled lane. |
| 8 | **Accepted.** Physical-owner leases for borrowed workspace memory (Phase 0 #21): `scopeOut` honours live read and capture leases. The scope covers the workspace lifecycle files (`Workspace.cu`, `MultiBackendWorkspace.cu`), which batch53 kept out of scope. `cuda-copy-ownership.patch` stays unapplied until the lease model lands. |

Validation venues: MLX fixes are validated on macOS CI, and Hexagon on the
remote CI builds.

Recorded 2026-10-11 (lowering design questions, ADR-0137 §7):

| # | Outcome |
|---|---|
| D1 | **(a)** `RecipeSpec` epilogues cross-reference their `EXPR` by `descriptorHash`. |
| D2 | **(B) Build-time `LegalizationTable` generation.** Process-init generation (A) was rejected because its cost scales with startup. Backend admission uses build metadata (the existing `HAVE_*`/`SD_*` macros). The generated table is immutable with lock-free reads. There is no process-init stand-in, including in observe-only Phase 1 (§0.4, I13); registry mutation retains its existing synchronization discipline. |
| D3 | **One emitter DSL, one definition, N backend-owned translators** into each backend's emitter dialect (TTIR, linalg+arith, CUDA C, StableHLO text, vendor graph APIs). There is no shared interpreter class (§0.7, §5). |
| D4 | **Metal is in Phase 1** as a `Schedule`/`ReplayClass` participant (I15). It emits no kernel math. |
| D5 | **Unify plan lifecycle and array management across lowering backends:** ADR-0139. `ReplayClass` + `DriftRecovery` is the single replay definition (§0.6). |
| — | **`CUDA_GRAPHS` baseline and ADR-0136 §B.17** are Phase 0 items, fixed before Phase 1 (ADR-0138 open questions 1-2). |

### AMD lanes (verified 2026-10-10)

A ZLUDA-AMD build is `SD_CUDA=ON` plus `SD_ZLUDA=ON`
(`cmake/Options.cmake:144-151`). It is a CUDA *target variant*, not a separate
backend, so in §0.4 terms it is a `TargetInfo` that differs from native CUDA in
these facts:

| Fact | ZLUDA-AMD | Evidence |
|---|---|---|
| CUDA graph recorder | **Not available.** The replay handle exists; the recorder is compiled out. The HIP-native graph path that ADR-0117's addendum describes was `SD_HIP`-only from 2026-08-04 and was removed under Phase 0 #11. Consequence: Triton on ZLUDA-AMD can compile and direct-launch (subject to #10), but the capture half of `ARG_REFRESH` has never run there (ADR-0136 §A.5). | `GraphReplayFactory.cpp:159-165`; ADR-0102 |
| DNN eager helpers | MIOpen, 15 ops under `ENGINE_ZLUDA_AMD` | `platform/miopen/*.cpp` |
| BLAS | ZLUDA's cuBLAS shim. rocBLAS is a transitive dependency that is staged, never called directly. | `StageSharedRuntime.cmake:1055-1140` |
| Solver | **None.** `supportsCusolver()` returns false, with no ROCm substitute. | `ZludaRuntime.h:53-59` |
| Triton | AMD codegen through the HIP bypass (`hipModuleLoadData`, `amd_comgr`). The `__nv_*` / libdevice gap applies (Phase 0 #10). | `TritonTargetDispatch.cpp:79-139, 1628-1642` |
| NVRTC / PTX | Plain CUDA APIs that ZLUDA intercepts. They contain no ZLUDA code. NVRTC emits an sm_XX CUBIN, which ZLUDA cannot load; its `isAvailable()` now probes that per device (Phase 0 #12b). PTX needs only the driver JIT. | `NvrtcGraphBackend.cu` `isAvailable`; `run-zluda-smoke-tests.yml:184-201` |
| DSP memory | The HIP memory bridge changes budget accounting and pool trimming | `NativeDynamicShapePlan_multidevice.cpp:844-846`; `DspCudaDispatch.cu:147-172` |

Consequences for the plan:

- **Replay class.** Under ZLUDA the CUDA-graph-based classes (`REBUILD` with a
  recorder) are unavailable. Units on ZLUDA declare a replay class without
  capture, from `TargetInfo` instead of `#if HAVE_ZLUDA` scattered through the
  replay code.
- **NVRTC availability.** It reports whether the driver accepts the lane's
  CUBIN on the current device, not just whether this is a CUDA build (Phase 0
  #12b, done).
- **ROCm-PJRT is dormant.** Its workflow has had three commits since 2026-07-02,
  two of them generic. It carries only HLO-lowerable ops, so it is not an AMD
  backend for the kernel library.
- **ADR-0102 is out of date.** It still recommends ROCm-PJRT as the AMD path; it
  should be amended to match what was built.

The original options follow.

1. **Retirement versus ADR-0113's "no emitter or kernel is removed, ever".**
   - Recommendation: once the parity gate passes, allow deletion of
     *expression-shaped* hand cases.
   - Structural kernels and explicit hand overrides stay.
   - Without this, Phase 3 adds a generic path but removes none of the
     duplication.
2. **Fallback wording.**
   - Several texts still say "fall back": ADR-0061, 0085, 0088, 0103 and 0117.
   - The code still has `allowsFallback → EMULATED_REPLAY`
     (`_segments.cpp:1235-1248`).
   - Proposed rule: inside a compiled mode, the only non-lowered execution is a
     declared native gap that is audited as `isNativeHandled`. Anything else
     fails with `markFailed`.
   - The ADR texts would be amended to match.
3. **Runtime scalars.**
   - Accept an ADR-0115 ABI-literal bump in Phase 7. It invalidates Vulkan Tier 1
     once.
4. **HIP scaffold and the eager MLIR lane.**
   - Options: delete the HIP scaffold, with AMD code generation staying on
     Triton's `hip:` target, or keep it and have it report "not capable".
   - Separately: route the eager `MLIREngine` lane through the CPU policy, or
     retire it.
5. **Vulkan's position in the model.**
   - Recommendation: keep it a recorder that shares admission and lowering.
   - The alternative is to make it a `GraphBackend`.
6. **Legacy keying.**
   - Accept (family, opNum) as the second spec key.

## Non-goals

- No change to the plan-cache key, per-thread plans, `GraphExecutionMode` codes,
  `OP_TRAIT_*` bits, or which slots DSP materializes.
- Structural kernels are not generated.
- No new fallback paths.
- Shapes stay baked for baked-layout backends. Shape-polymorphic kernels are out
  of scope.
- No new DSP_DIAG categories. Stage events carry a stage tag inside COMPILE,
  JIT, SEGMENT and GRAPH_REPLAY, so the diagnostics header does not change.

## Consequences

- An expression-shaped op is authored once.
  - Its admission, defaults and math cannot drift across backends, because each
    backend's capability record is generated from the spec, and the consistency
    gate and parity harness both check it.
- Artifacts become shareable across plans and threads, and shippable in SDZ,
  because their keys no longer contain slot ranges.
- Vulkan's lifecycle matches the other backends: compile at seal, shared
  admission, shared replay invalidation.
- **Cost:** Phases 1–6 touch DSP core files (`NativeDynamicShapePlan*.cpp`,
  `_segments.cpp`, `_cudagraph.cu`). Each phase needs the full DSP gate and the
  benchmark sweep. Phase 5 is the highest-risk change.
- Header changes are confined to new headers under `graph/lowering/`. Existing
  widely-included headers are not edited, which avoids rebuild cascades.

## Relationship to other ADRs

- **ADR-0116:** this ADR defines the stage boundaries, DSP timing and ownership
  that 0116's S1–S4 table assumes. 0116's wiring phases P1–P4 map onto Phases
  3, 4 and 7 here.
- **ADR-0113 / ADR-0114:** this ADR is the emitter-lane slice. It needs a ruling
  on 0113's no-removal clause (decision 1). 0114's resolver precedence
  (`HAND_OVERRIDE > TRAIT_EMITTER`) is kept.
- **ADR-0115:** three tiers (Tier 0 serialized plan, Tier 1 `spv_*`, Tier 2
  `vkpc_*` driver cache). The `ArtifactStore` key generalizes the Tier 1
  key. Phase 7 bumps its ABI literal only if formalizing Vulkan's existing
  push-constant and runtime-params scalars changes the binding layout (§12).
- **ADR-0136 (Triton Lane Preservation and Performance Contract):** the
  evidence ledger, regression history and preservation/performance
  invariants that Phase 3 ("Triton is the reference lane") and Phase 5
  ("extracted, not rewritten") must satisfy. Read Phase 5's exit criteria
  together with its §C and §D. Its §D.4 sets the benchmark thresholds: the
  OPTIMAL/TRITON band is 64.14-65.39 tok/s and the SLOT_BY_SLOT reference
  about 39.25, both with clocks pinned.
- **ADR-0137 (Lowering Plan Compiler and Emitter Interfaces):** the concrete
  types and Phase 1 increments (I1–I12) behind §0–§12. It reuses existing
  types (ExprGraph, ReductionTripleSpec, ViewRecipe, SegmentExecOutcome,
  IslandCapturePolicy) wherever they already exist.
- **ADR-0117:** its HIP graph-replay addendum is stale as of `09350f3175`
  (2026-08-04); see Phase 0 #11. Its AMD/ZLUDA lowering fixes (wavefront
  width, `amd_comgr` HSACO linking, shared-memory opt-in) stand.
- **ADR-0061, 0084, 0089, 0082:** the lifecycle, segment state, capture and
  pointer-stability rules are inputs to §6 and §10. None of them changes.
- **ADR-0093, 0073, 0109:** the plan bytes stay backend-neutral. Lowered
  artifacts ship through SDZ `sdx-cache` (0073), not the GraalVM AOT (0109).
- **ADR-0094:** coloring and pool rules are respected through
  `BindingDescriptor` aliasing.
- **ADR-0110, 0111:** Vulkan stays fail-closed and device-keyed.
- **ADR-0103, 0104:** launch-geometry hints in S2 join the auction and PGO
  work.
