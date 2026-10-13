# ADR: Kernel Expression DSL for the Emitter Lane

## Status

**Accepted — P0 in progress (2026-10-10).** The
`libnd4j/include/graph/kernelspec/` module compiles in every chip build. The
TPU StableHLO lowering (`graph/tpu/StableHloGraphLowering.cpp`) resolves
expression slots through `KernelSpecRegistry` by canonical op hash, which makes
it the first consumer. The OpCategoryTable consistency gate is exported through
`kernelSpecCatalogIssueCount` / `kernelSpecCatalogReport`
(`dsp/NativeOpsDsp.h`) and asserted by platform-tests
`KernelSpecCatalogConsistencyTest`. Triton, Vulkan, CPU-MLIR, and MLX do not
consult the registry yet. Their wiring is gated on the parity tests described in
the wiring plan.

History: proposed 2026-07-16 with the foundation landed unwired.

## Date

2026-07-16 (proposed), 2026-10-10 (scope, semantics contract, staged pipeline)

## Context

A Jul-16 audit of the Triton and Vulkan compilation/emitter infrastructure
found four independent emitter codebases that each re-derive per-op semantics,
plus five hand-synced per-op capability catalogs:

1. **Triton** (`graph/gpu/TritonIRBuilder*`): in-process MLIR C++ builders →
   TTIR → TTGIR → LLVM → PTX/AMDGCN. Per-op math lives in hardcoded if-else
   chains keyed on a `tritonIrOp` string inside the category emitters
   (`TritonIRBuilder_emitters.cpp`). Two tables must stay in sync by hand —
   `buildOpTable()` (emission) and `getOpCategoryTable()` (routing); an op in
   the second but not the first routes to Triton and dies with
   `KERNEL_FAILURE` (documented at `TritonIRBuilder.cpp:462-467`).
2. **Vulkan** (`graph/vulkan/VulkanSegmentRecorder` + `VulkanOpLowerings` +
   `VulkanKernelEmitterCatalog`): textual MLIR (linalg) per-op policies →
   4-stage pass pipeline → SPIR-V → `VkPipeline`. The catalog is data-driven
   (recipe, dtype mask, layout mask, rank bounds, traits, argument schema) but
   keyed by descriptor hash, disjoint from the name-keyed Triton tables.
   The Vulkan recorder rejects descriptor, dtype, layout, rank, or argument
   combinations that its catalog cannot implement. Catalog acceptance alone does
   not prove that lowering, SPIR-V creation, dispatch, and replay succeeded.
   tArgs are baked into the MLIR text (`pushConstantBytes == 0` everywhere).
3. **CPU MLIR** (`graph/cpu/CpuIRBuilder`): copy-paste-parallel `emit*` API
   (no shared base class with Triton) over arith/math/scf/memref, lowered via
   the shared `MLIREngine::buildCPUPipeline()`.
4. **MLX** (`graph/cpu/MlxIRBuilder`): same category decomposition, but emits
   MLX lazy arrays rather than MLIR.

An Oct-10 follow-up audit added six more emitters that re-derive the same
per-op math:

5. **NVRTC** (`graph/gpu/NvrtcGraphBackend.cu`) and **PTX**
   (`graph/gpu/PtxGraphBackend.cu`): CUDA C / PTX source text per slot over
   the shared `JitGraphBackendCommon.cu` contract (FLOAT32 storage only).
6. **TPU** (`graph/tpu/StableHloKernelExprEmitter.cpp`): StableHLO, emitted
   from `KernelExpr`. This is the only emitter that already reads the spec.
7. **Hexagon** (`graph/hexagon/`): skeleton, with no per-op math yet.
8. **Eager MLIR** (`mlir/runtime/MLIREngine.cpp`): per-op lowerings outside
   segment compilation that repeat the CPU-MLIR builder's arithmetic.

The Vulkan rewrites that recur in review come from this duplication. Vulkan
lowers a textual `linalg.generic` carrier through about 31 `OpRewritePattern`s
into `gpu.launch` and then SPIR-V. Each pattern re-states math that Triton,
CPU-MLIR, and MLX also state. When one copy changes, the others drift, and the
fix lands as another rewrite. The same audit found these divergences from native
semantics:

- Triton GatedMLP SiLU used raw `exp`, not the clamped `sd_exp`. The GEMM
  epilogue and the elementwise `silu` were already correct.
- MLX GELU was not the native `x * sigmoid(1.702 x)`.
- The pilot specs authored `maximum`, `minimum`, the `reduce_max` combine,
  `relu`, and `clamp` with the NaN-propagating MIN/MAX nodes. Native uses
  ordered selects instead.
- `hardsigmoid` skipped the per-op T rounding.
- The eager `MLIREngine` layer_norm / rms_norm lowerings dropped gain and
  bias, ignored the eps tArg, and normalized the whole tensor. No platform
  helper admitted them, so they were removed. Normalization stays a structural
  recipe.

All of these were fixed in P0.

The related metadata surfaces are the operations' own `addTraits`
implementations, `OpCategoryTable.h`, Triton `buildOpTable()`,
`VulkanKernelEmitterCatalog`, and the Java
`DynamicShapePlanCompiler` trait-mirror constants. Op-local `addTraits`
remains the framework trait authority; a generated emitter specification must
validate against or generate those op-local declarations, never replace them
with a centralized traits table. Adding one expression-shaped op end-to-end
still requires several emitter and routing surfaces to agree.

ADR-0113 (Appendix A) already frames the emitters as the "compiler-IR fast
lane" and recommends hybrid authoring; ADR-0114 specifies the full op-spec +
resolver + AOT model and is deferred as the north star. This ADR is the
tractable slice of that north star scoped **to the emitter lane only**: it
needs none of the resolver/AOT grid.

## Decision

Introduce a three-layer kernel-authoring DSL, additive at every step:

**Layer 1 — single-source `KernelSpec` registry.** One authored record per op
carrying name + aliases, category, `OP_TRAIT_*` mask, dtype capability mask,
scalar parameters (tArgs-backed, with defaults), and the op's math. The
registry can generate backend emitter catalogs and consistency checks. Framework
traits remain declared by each operation's `addTraits`; any future code
generation must update that op-local declaration rather than introduce a
central trait registry.

**Layer 2 — `KernelExpr`, a portable expression AST for op bodies.** ~30 node
kinds (arith, math, comparisons, select, logic, scalar params, constants) plus
composite helpers (`sigmoid`, `silu`, `mish`, `clamp`, ...). Reductions are
authored as an `(init, combine, finalize)` triple — the same decomposition
Vulkan's `reductionCallbacksFor` `{initValue, combineOp, finalizeOp}` and
Triton's `tt.reduce` combiner regions already use, so the triple maps 1:1 onto
every backend. One shared MLIR interpreter (`emitKernelExpr`) serves all
MLIR-value backends, with a small `MlirEmitPolicy` supplying the
precision-sensitive primitives per backend (Triton substitutes its
`emitNativeCuda*` libdevice emitters; CPU uses the stock math dialect; Vulkan
supplies linalg-body constants). MLX gets its own small interpreter later.

**Layer 3 — control surface.** The spec carries per-backend enablement,
hand-written-override pins (`handWritten(engine)` — standard
override-beats-emitter precedence, unchanged), and later per-op tile/fusion
hints unified with the existing `ND4J_TRITON_*` knobs and the ADR-0104 PGO
work.

**Deliberately out of scope:** structural kernels — matmul tiling, flash
attention, convolution, sorts/scans, scatter, normalization multi-pass
patterns. These stay hand-written recipes the spec references by name,
matching ADR-0113's "the IR fills gaps, the hand kernel wins" conclusion.

### Spec semantics contract

Interpreters must not reinterpret op semantics. Each emitter maps the
`KernelExpr` primitives onto its target in the obvious way. The spec is the
single place where native behavior is reproduced:

- **Primitives are raw.** `MIN` / `MAX` nodes propagate NaN and order
  -0 < +0, the same as `arith.minimumf` / `stablehlo.minimum`. `EXP` / `LOG`
  are the target's own functions.
- **Native contracts are composite helpers built from primitives.**
  - `sdMax(a, b)` is `select(a > b, a, b)` and `sdMin(a, b)` is
    `select(a < b, a, b)`. These match `sd_max` / `sd_min`, which return `b`
    whenever either compare sees a NaN and keep operand order on ±0 ties.
  - `clamp(x, lo, hi)` is `x > hi ? hi : x < lo ? lo : x`, the same as
    `ClipByValue` and `sd_exp`'s argument clamp.
  - `relu` is `x < t ? t : x`, the same as `scalar::RELU`.
  - `sdExp`, `sdExpm1`, `sdLog1p`, `sdTanh`, and `softplus` reproduce the
    clamped and per-dtype native functions.

  Native pairwise, scalar-threshold, clip, and `reduce_max` ops are authored
  with these composites, never with `MIN` / `MAX`.
- **`STORAGE_ROUND`** marks every point where native code rounds a
  T-typed intermediate. Native float16 and bfloat16 round after every
  arithmetic op. The node is the identity for F32 and F64.
- **Reduction combine** reads `INPUT(0)` as the accumulator and `INPUT(1)`
  as the element, matching native `update(old, opOutput)`.

### Staged lowering pipeline

Every emitter is restructured as the same four stages. Only the last two stay
backend-specific:

| Stage | Owns | Shared across backends |
|---|---|---|
| **S1 Semantics** | `KernelSpec` + `KernelExpr` (math, dtypes, scalars, reduction triple) | yes, authored once |
| **S2 Schedule** | Per-backend layout, tiling, vector width, accumulator dtype, fusion boundaries | the schema is shared and the values are per backend (Layer 3) |
| **S3 Emission** | One skeleton emitter per category (elementwise, reduction, matmul epilogue) that interprets S1 through a small `MlirEmitPolicy` / text policy | the skeleton is shared per IR family (MLIR, C-source, StableHLO, MLX) |
| **S4 Target passes** | Triton TTIR→PTX, Vulkan linalg→`gpu.launch`→SPIR-V, CPU LLVM, NVRTC/PTX JIT | no, these are the backend toolchains |

The Vulkan rewrite patterns, Triton category emitters, CPU-MLIR `emit*` API,
MLX builders, and NVRTC/PTX source writers all collapse their expression-shaped
cases into S3 skeletons. Structural recipes stay hand-written S3 kernels. The
spec references them by name, and they keep their precedence.

## What landed in this change (all unwired)

- `graph/kernelspec/KernelExpr.h` + `impl/KernelExpr.cpp` — dependency-free
  AST, authoring sugar, structural validation, printer.
- `graph/kernelspec/KernelSpec.h` + `impl/KernelSpec.cpp` — spec struct,
  validation (arity vs category, reduction-triple conventions, scalar-param
  bounds), thread-safe registry, fluent builder.
- `impl/KernelSpecPilots.cpp` — 8 pilot specs mirroring ops that already
  exist in the hand-written emitters (`swish_mul`, `elu`, `clipbyvalue`,
  `hardsigmoid`, `mish`, `reduce_sum`, `reduce_mean`, `reduce_max`), behind an
  explicit idempotent `registerPilotKernelSpecs()` — no static initializer.
- `KernelSpecConsistency.h` + `impl/KernelSpecConsistency.cpp` — drift check
  of registered specs against the shared `getOpCategoryTable()` (phase 0 of
  the consistency gate; the Triton `buildOpTable` and Vulkan-catalog legs land
  when those tables expose enumeration).
- `KernelExprMlirEmitter.h` + `impl/KernelExprMlirEmitterCheck.cpp` — the
  shared header-only MLIR interpreter + a `#if HAVE_MLIR` compile-verification
  anchor TU (same gate `CpuIRBuilder.cpp` uses; empty TU on non-MLIR builds).

Sources are picked up automatically by the `GRAPH_SOURCES` recursive glob
(`MainBuildFlow.cmake:188`); no build-system or existing-file edits were made.

### Since the foundation (through 2026-10-10)

- `registerPilotKernelSpecs()` became `registerBuiltinKernelSpecs()`; the old
  name forwards to it. There are now 17 builtin specs: `add`, `subtract`,
  `multiply`, `divide`, `maximum`, `minimum`, `Pow`, `tanh`, `sigmoid`,
  `relu`, `swish_mul`, `elu`, `clipbyvalue` (alias `ClipByValue`),
  `hardsigmoid`, `reduce_sum`, `reduce_mean`, and `reduce_max`.
  Each resolves by canonical `OpDescriptor` hash. Each spec carries the same
  `NOT_EXCLUDED(OP_name)` guard as its op, so selective-op builds compile out
  exactly the specs whose ops they omit. Every compiled-in spec must register.
  A failed registration is sticky: every later call rethrows the first error
  (`std::call_once` alone re-runs a throwing callable, and the re-run masked
  the real defect as "name already registered").
- The first gate run found two catalog defects. `swish_mul` claimed
  `OP_TRAIT_ACTIVATION`, which its op-local `addTraits` does not declare; the
  spec now mirrors the op. `mish` was dead in every build: it exists only as
  legacy `TRANSFORM_STRICT` 57, so there is no declarable op or canonical
  descriptor hash to key on. The spec was removed. Keying legacy-transform
  ops (`mish`, `gelu`, and the rest of the legacy unary family) is an open
  S1 item.
- The TPU StableHLO lowering consumes the registry for expression slots. It
  rejects a slot when the spec family disagrees with the op-local traits, or
  when the spec is a reduction (no StableHLO reduction recipe exists yet).
- P0 semantics fixes: the `sdMax` / `sdMin` composites were added; `maximum`,
  `minimum`, `relu`, the `reduce_max` combine, `clamp`, and `hardSigmoid` were
  re-authored to the native contract described above; and the divergences
  listed in Context were fixed.
- The consistency gate is exported as `kernelSpecCatalogIssueCount()` /
  `kernelSpecCatalogReport()` (`dsp/NativeOpsDsp.h`,
  `legacy/impl/NativeOps_dsp_shared.cpp`, `NativeOps.java`). It is asserted
  by `KernelSpecCatalogConsistencyTest`, which requires zero issues across a
  non-empty spec set.

## Wiring plan (future phases, each gated)

1. **P0 consistency gate**: the OpCategoryTable leg is landed and tested.
   Still to come: the `buildOpTable` leg, which needs a small enumeration
   accessor on `TritonIRBuilder`, and the Vulkan catalog leg, keyed by
   descriptor hash.
2. **P1 Triton**: one new generic case in
   `emitUnaryElementwise`/`emitBinaryElementwise` that resolves the slot's op
   in the `KernelSpecRegistry` and calls `emitKernelExpr` with a
   Triton-flavored `MlirEmitPolicy` (libdevice hooks). Parity test: DSL
   emission vs existing hand-written emission, token/numeric-exact, before any
   hand-written case is retired.
3. **P2 CPU + Vulkan**: same interpreter with the default policy inside
   `CpuIRBuilder`; Vulkan gains a generic elementwise policy whose linalg body
   is generated from the AST, plus catalog registration generated from the
   spec (including `opIsRecordable` guards derived from the spec's
   dtype/rank/layout declarations — required because Vulkan hard-fails on
   gaps).
4. **P3 authoring host**: extend `codegen/op-codegen`'s Kotlin `Op` schema
   (traits/category/kernel fields are absent today) so specs are authored
   next to the existing Java-generation source and the C++ registration is
   generated — per the standing codegen-first mandate and ADR-0114's
   build-time-generation decision.
5. **P4 extensions**: matmul epilogues (Triton's `emitMatmulKernel` already
   takes `epilogueOps`), Vulkan push constants for scalar params (removes the
   baked-tArgs pipeline explosion), MLX interpreter, integer/bool dtype paths,
   a C-source policy shared by NVRTC and PTX, and a StableHLO reduction recipe
   for TPU.

Each phase moves expression-shaped cases into the S3 skeleton of the staged
pipeline only after a parity test shows that the skeleton matches the
hand-written case it replaces.

## Constraints the design respects

- **`OP_TRAIT_*` 32-bit space is full** (bit 31 used): the spec reuses the
  existing mask verbatim and adds its own orthogonal category enum; it never
  needs new trait bits.
- **Traits are not purely static** (`NativePlanCompiler` clears
  `OP_TRAIT_DATA_DEPENDENT` for 3-input `where`): such ops stay outside the
  DSL or get an explicit escape hatch later.
- **Name keying (Triton) vs descriptor-hash keying (Vulkan)**: the spec is
  name+alias keyed; the Vulkan leg derives the descriptor hash from the op
  class at generation time.
- **Scalars are baked in v1** on both backends (matches current behavior);
  per-step-varying scalars stay unsupported until Vulkan push constants land.
- **Shapes stay baked / shape-keyed caches stay** — the DSL neither fixes nor
  worsens recompilation-per-shape.
- **No emitter or kernel is removed, ever** (ADR-0113 non-goals). Hand
  kernels shadow DSL emission through the existing precedence.

## Consequences

- Once wired, a new expression-shaped op is a 5-10 line spec that lights up on
  Triton, CPU-MLIR, and Vulkan simultaneously, fuses into segments
  automatically, and cannot desync across the catalogs it generates.
- Outside TPU, the module does not change behavior until P1/P2. Spec semantics
  fixes reach TPU immediately. The consistency gate fails platform-tests when
  the DSL's view and `OpCategoryTable` drift apart.
- The MLIR interpreter is compile-verified only on `HAVE_MLIR` builds (mlir
  helper, vulkan chip) and by direct syntax checks; the default CPU/CUDA
  builds compile it out — acceptable while unwired, revisit at P1.

## Relationship to other ADRs

- **ADR-0113**: this is Appendix A.2/A.3's emitter lane given a single
  authoring surface; the template-library floor and `KernelDispatchHelper`
  precedence are untouched.
- **ADR-0114**: deferred north star; this ADR implements only its
  `TRAIT_EMITTER` lane's authoring, observe-only-first philosophy included
  (the consistency checker predicts the tables before anything generates
  them).
- **ADR-0104** (Triton tile PGO): Layer-3 per-op tile hints are the natural
  join point.
- **ADR-0115** (Vulkan disk caches): DSL-emitted Vulkan kernels flow through
  the same `mlirToSpirv` + tiered cache path unchanged.
