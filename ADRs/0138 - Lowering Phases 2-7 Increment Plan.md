# 0138 - Lowering Phases 2-7 Increment Plan

## Status

Proposed. This ADR is design only. It extends the Phase 2-7 outlines in
[ADR-0135](0135%20-%20Staged%20Lowering%20Pipeline%20and%20DSP%20Plan%20Integration.md)
§"Phase 2" through §"Phase 7" into numbered increments at the depth of
ADR-0135's Phase 1 (`I1`-`I12`) table, using the concrete types from
[ADR-0137](0137%20-%20Lowering%20Plan%20Compiler%20and%20Emitter%20Interfaces.md)
and the Triton evidence/preservation contract from
[ADR-0136](0136%20-%20Triton%20Lane%20Preservation%20and%20Performance%20Contract.md).
No source file other than this one was created or edited to produce this plan.

## How to read this document

- Increment IDs are `P2.n` … `P7.n`; they never renumber `I1`-`I12`, which stay
  the Phase 1 identifiers owned by ADR-0135/ADR-0137.
- Every file:line anchor is one of: **(a) verified here** — read directly
  during this session via the kompile grep/glob tools, with the exact line
  shown; **(b) per ADR-012x §y** — taken from a same-day (2026-10-11)
  verification pass in ADR-0135/0136/0137 that I did not re-grep myself,
  because two other agents are concurrently editing large parts of
  `libnd4j/include/graph/` and re-deriving every one of ~80 anchors this
  session would mostly re-confirm work already done hours earlier at the
  same commit depth; or **(c) UNVERIFIED** — a claim I could not ground in
  code this session. Anchors tagged UNVERIFIED must be checked before the
  increment they appear in starts.
- "DSP nodes touched" uses the ADR-0135/§DSP-Architecture vocabulary: Gaps
  (`IslandRange{capture=false}`), Islands (`IslandRange{capture=true}`), and
  Joined/merged segments (`resegmentForFreeze(true)`'s capture-budget
  consolidation).
- **Correction applied in this ADR:** `TestDspConfigurationMatrix` exists.
  Phase 0 restored it at
  `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/autodiff/samediff/TestDspConfigurationMatrix.java`.
  Its CPU run is 8 configs run / 4 pass / 4 GPU-only skipped by design; the
  CUDA run (8/8, 0 skipped) is a Phase 0 gate that had not yet been executed
  as of this writing. `run-dsp-matrix.sh` is usable again. Every increment
  below that references the 8-config matrix cites this class as existing,
  not aspirational — superseding any contrary text a reader may still have
  open from ADR-0135/0137's earlier drafts.
- **Sibling ADR split (2026-10-11).** A separate, concurrently-written
  [ADR-0139 "Unified Plan Lifecycle and Array Management Across Lowering
  Backends"](0139%20-%20Unified%20Plan%20Lifecycle%20and%20Array%20Management%20Across%20Lowering%20Backends.md)
  owns the *model* that Phase 5 below migrates onto: lifecycle states, the
  ownership enum (including the Phase 0 D8 `WORKSPACE_BORROWED` lease), the
  coherence rules, and `BindingTable` as the single binding surface. Phase 5
  in this ADR owns only the *migration* increments — it references ADR-0139
  by name wherever a model definition is needed and never redefines a
  lifecycle state or ownership type itself. Every Phase 5 increment that
  would change shape depending on an ADR-0139 choice still unmade is flagged
  with an explicit "Depends on ADR-0139" line, so the two documents can be
  reconciled once ADR-0139 lands.
- Every increment's benchmark gate follows AGENTS.md's DSP Performance
  Benchmarking section: 250-token `run-benchmark.sh` sweeps across
  `SLOT_BY_SLOT`/`OPTIMAL`/`TRITON`/`CUDA_GRAPHS`, clocks pinned, compared
  against the dated bands in ADR-0136 §D.4 (`SLOT_BY_SLOT` ≈39.25 tok/s,
  commit `6c182b3c22`, 2026-07-05; `OPTIMAL`/`TRITON` clean band
  64.14-65.39 tok/s; `CUDA_GRAPHS` has **no** clean dated baseline — treat
  establishing one as part of Phase 5, not as an assumed-equal-to-`OPTIMAL`
  number). Fewer tokens are debugging-only evidence, never a throughput claim.
- Rollback for every increment in every phase is `git revert` of that
  increment's merge commit. No flag-gated dual-path "temporary" fallback is
  ever an acceptable rollback mechanism (ADR-0136's rollback rule, repeated
  because Phase 5 is exactly the place an AI-generated "keep the old path
  behind a flag just in case" regression has recurred three times historically
  — see P5.9).

---

## Phase 2 — Admission

### P2.1 — Build the capability record generator over `KernelSpec` × `RecipeSpec` × `LoweringPolicy`

**Decided (2026-10-11), per ADR-0137 §7.** The `LegalizationTable` is
generated at **build time** by `codegen/op-codegen`, combined with per-build
backend metadata (the exact backends and targets CMake admitted for that
build), not computed at process init. The generated table is immutable
constant data with lock-free lookup; this retires whatever ad hoc registry
synchronization existed around repeated runtime capability queries. Phase 2's
admission/capability records are therefore **generated build artifacts that
consume this table**, not something this increment computes itself at
runtime.

**What changes.** A new `codegen/op-codegen` generator target walks the
`KernelSpecRegistry` and the new `RecipeSpecRegistry` (ADR-0137 §1.3) and, for
every `(spec, LoweringPolicy)` pair, encodes which backends the *current
build's* CMake configuration admits and, for each admitted backend, whether
that backend's existing admission primitive accepts that spec's shape at
generation time. The generator emits a `.cpp`/`.h` pair (file location:
`graph/lowering/generated/`, following the project's existing generated-code
convention of never hand-editing generator output — skill
`op-authoring-and-runtime-integration.md` §13) containing the `TargetInfo`/
`LegalizationTable` constant data. This reads existing registries plus
existing admission entry points — it does not replace any of them:

- `GraphBackend::canFuseSegment` (pure virtual) and the default
  `canResolveSegment` delegation to it — **verified here**,
  `libnd4j/include/graph/GraphBackend.h:282-303`.
- Triton: `TritonIRBuilder::isTritonMappable`, gated on `buildOpTable()` /
  `OpCategoryTable.h` (per ADR-0137 §2 / skill `backend-coverage.md`
  "Triton kernel emitters").
- Vulkan: `opIsRecordable` plus the descriptor-hash catalog lookup —
  **verified here**, the symbol exists in
  `libnd4j/include/graph/vulkan/VulkanSegmentRecorder.h`,
  `VulkanSegmentRecorder.cpp`, `VulkanEagerExecutor.cpp`,
  `VulkanKernelEmitterCatalog.cpp`.
- NVRTC/PTX: the admission/dtype check, corrected citation
  `:285`/`:417` (per ADR-0137 §8 item 12, replacing ADR-0135's original
  `:189`/`:320`).
- CPU-MLIR / `MLIREngine`: corrected `rsqrt` citation `:1709-1713` (per
  ADR-0137 §8 item 12, replacing ADR-0135's original `:1776`).
- MLX, OpenVINO, NNAPI, Hexagon, TPU: each backend's own
  `canResolveSegment`/`canFuseSegment` override — **verified here** that the
  symbol exists in `cpu/AclGraphBackend.{h,cpp}`, `cpu/ArmHybridGraphBackend.{h,cpp}`,
  `cpu/NnapiGraphBackend.{h,cpp}`, `hexagon/HexagonGraphBackend.{h,cpp}`,
  `gpu/OpCategoryTable.h`, `gpu/TritonGraphBackend.cpp`,
  `gpu/TritonGraphBackend_binary.cpp`, `gpu/TritonIRBuilder.{h,cpp}`. TPU/PJRT
  capability must follow the actual admitted build, supported lowering contract
  and runtime/CI qualification; neither a whitelist nor an unconditional false
  row proves executable support. The earlier stub rationale is stale: current
  `PjrtClientManager.cpp` validates the plugin API and invokes `PJRT_Client_Create`,
  and `TpuGraphBackend.cpp` binds boundary arrays before replay. This source
  evidence is not hardware qualification. Keep unqualified contracts fail-closed
  without permanently disabling the backend, and do not confuse this lane with
  the working ZLUDA/ROCm-assisted AMD CUDA-compatible execution lane.

The generator's output is a `TargetInfo`/`LegalizationTable` record per
ADR-0137 §1.5, which **composes with, does not replace**,
`ModeContract` (`ModeContract.h:35-55`) and `GraphBackendPlanningPolicy`
(`GraphBackend.h:107-145`).

**DSP nodes touched.** None at runtime — the table is build-time constant
data; admission calls only perform lock-free lookups against it. No process-
init pass exists or is needed.

**Backends.** All backends that have `canResolveSegment`/`canFuseSegment` or
an equivalent mappability check: CPU-MLIR, MLX, OpenVINO (ACL/ArmHybrid/NNAPI
share the `cpu/` directory in the current tree), Triton, NVRTC, PTX, Vulkan,
Hexagon. TPU is included in the sweep but pinned to `false`.

**Exit criterion.** The generator produces exactly one record per
`(spec, backend)` pair with no duplicate keys and no backend silently
defaulting to `true` because its admission call threw instead of returning.
Every record whose spec has `addTraits()`-declared `OP_TRAIT_*` metadata that
contradicts the backend's own capability answer (e.g., a spec typed as a
reduction but accepted by a backend's elementwise admission path) is a hard
build-time failure, not a warning — this is the concrete form of "op-local
`addTraits()` remains the framework semantic authority; backend emitter
catalogs describe executable combinations; they do not replace traits"
(skill `backend-coverage.md` / AGENTS.md "Trait authority").

**Tests.** New `CapabilityRecordGenerationTest`, run as part of
`./generate.sh all`'s own verification step (parallel to the existing
`KernelSpecCatalogConsistencyTest.java:27` pattern per ADR-0137 §5): asserts
record count, no duplicate keys, and the trait-contradiction check above.
Reuses `kernelSpecsMatchOpCategoryTable` from I1 as a precondition — I1 must
be green before this test can mean anything, because I1 is what guarantees
the registry itself is internally consistent before the generator reads it.
A second check, `GeneratedTableFreshnessTest`, fails the build if the
checked-in generated `.cpp`/`.h` pair does not match a fresh regeneration —
the standing "new ops must use op-codegen" rule, enforced mechanically rather
than by convention.

**Benchmark gate.** None — no execution path changes; admission lookups
against immutable constant data are expected to be faster than whatever
runtime computation or locking they replace, but that is a side effect, not
this increment's goal.

**Dependencies.**
- Depends on **I1** (registry gains `findLegacy`/`findFused`/`bindFusedCode`/
  `hashIndexedSize`; `KernelAccType` on `ReductionTripleSpec`) — the generator
  reads exactly this registry shape.
- Depends on **I7** (`RecipeSpecRegistry`, `RecipeImpl` records) for the
  structural (non-EXPR/REDUCE) half of the sweep.
- Depends on **I10** (per-target guard-set keys) only loosely in Phase 1 —
  I10 keeps the keys informational; P2.1's capability record is a *coarser*
  admission answer ("can this backend even attempt this spec") that sits
  above I10's guard-set key ("is this specific instantiation's guard set
  identical to another's"). They do not merge in Phase 2.
- This increment's design question (process-init vs. build-time generation,
  previously ADR-0137 §7 open decision 2) is **decided**: build-time via
  `codegen/op-codegen`, per-build backend metadata, immutable constant data,
  lock-free lookup. No further branch to design here.

### P2.2 — Wire the resolver cascade to consult capability records before each backend's ad hoc check

**What changes.** `GraphBackendResolver::lowerSegment` and
`aggregatePlanningPolicy` (ADR-0135's "single generic admission/lowering
cascade every backend goes through") gain one extra read: before calling a
backend's `canResolveSegment`, the resolver looks up P2.1's record. This is
strictly additive — a capability-record "false" short-circuits to the next
backend in priority order exactly as a `canResolveSegment() == false` does
today; a capability-record "true" does **not** skip the backend's own
`canResolveSegment` call, it only lets the resolver log *why* a backend was or
was not attempted (`DSP_DIAG(SEGMENT, ...)`), closing part of the audit gap
that P2.3's invariant test needs.

**DSP nodes touched.** Every Gap and Island admission decision in
`GraphBackendResolver::lowerSegment`'s per-segment loop. No change to Joined/
merged-segment behavior — resegmentation runs after admission, unaffected.

**Backends.** All backends in the resolver catalog: MLX, OpenVINO, oneDNN
Graph, ACL, NNAPI, ARM hybrid/MLIR CPU, Triton, NVRTC, PTX, TPU, Hexagon (skill
`backend-coverage.md` "Layer 3: compiled graph backends" — this is the exact
catalog list the skill names).

**Exit criterion.** `GraphBackendResolverTests.cpp` (existing, per the grep
above — **verified here**, file present at
`libnd4j/tests_cpu/layers_tests/GraphBackendResolverTests.cpp`) passes
unchanged, plus a new case asserting that a capability-record "false" and a
live `canResolveSegment() == false` produce the identical resolver decision
(no behavior drift from adding the read).

**Tests.** Extend `GraphBackendResolverTests.cpp`. No new Java test needed for
this increment alone — P2.3 covers the cross-backend invariant.

**Benchmark gate.** A 250-token `SLOT_BY_SLOT` vs `OPTIMAL` sweep to confirm
the extra read adds no measurable per-segment admission overhead (this runs
once per plan compile, not per replay step, so the expected cost is noise;
the sweep exists to prove that, not to discover a new number).

**Dependencies.** Depends on P2.1. Depends on **I11** (remaining entry-point
hooks: `CPU_PRECOMPILE`, `CUDA_PRECOMPILE`, both `MID_EXEC` sites,
`VULKAN_RECORD`, `CUDA_GRAPH_CAPTURE`) because the resolver cascade is called
from more than one of those entry points and P2.2 must thread the new read
through all of them, not just the cold-compile path — I11's "per-chip entry
coverage" gate is the right place to add this increment's coverage rows.

### P2.3 — The "admitted means it compiles" invariant test

**What changes.** No production code. A new test class has two halves, per
the decided build-time-generation model (P2.1):

1. **Generated-table-vs-live-backend diff.** For every `(spec, backend)`
   record the P2.1 generator marked admitted at the build that produced the
   table under test, re-query that backend's live `canResolveSegment`/
   `canFuseSegment` right now and assert agreement. A disagreement means
   either the generated table is stale (fails `GeneratedTableFreshnessTest`
   first) or a backend's admission logic changed without regenerating —
   both are build-breaking, not warnings.
2. **Compiles-or-fails-closed.** For every record agreed admitted, assert
   that `compileSegment` (the step immediately after `canResolveSegment` in
   `GraphBackend.h`'s documented lifecycle: "isResolvable() … canResolveSegment()
   … compileSegment() … executeSegment()") returns a non-null compiled
   artifact or throws a diagnosable, fail-closed error — never a silent
   native fallback.

This directly operationalizes skill `backend-coverage.md`'s "Registration
without a conversion must fail rather than silently emit identity math" rule
(written there for Vulkan specifically, generalized here to every backend)
and `OpCategoryTable`'s own documented warning that "entries without matching
emitters create false-positive mappability and compilation failure."

**DSP nodes touched.** Islands only — this test exercises `compileSegment`,
which only runs for segments admitted as Islands (capture-eligible) or
`DIRECT_COMPILED` units; Gaps never reach `compileSegment`.

**Backends.** Every backend swept in P2.1, same exclusion for TPU.

**Exit criterion.** Zero `(spec, backend)` pairs where capability is `true`
but `compileSegment` silently returns a result equivalent to uncompiled
native execution. Any discovered gap (expected: at minimum the already-logged
`conv2d_bp`/`deconv2d(+bp)` case from ADR-0136 §F.4, "table-listed with no
emitter, silently falling back to native") is fixed at the admission source
(capability must become `false` there) — not patched by adding a runtime
fallback, which AGENTS.md's no-workarounds rule forbids outright.

**Tests.** New `AdmissionCompilesInvariantTest` (`platform-tests/`,
`BaseNd4jTestWithBackends`-parameterized per skill `testing-and-review.md`).

**Benchmark gate.** None — this is a compile-time/audit-time correctness
test, not a throughput test.

**Dependencies.** Depends on P2.1, P2.2. Directly closes part of
**ADR-0136 §F.4** (the un-audited rest of the ~105-op emitter table).

### P2.4 — Design and build the segmentation-dump facility

**What changes.** Confirmed by direct search this session: there is **no**
existing segmentation-dump facility. A grep across
`libnd4j/include/graph` for `dumpToFile`, `segmentationHash`,
`dumpSegmentation`, `dumpSegments` returned zero matches; `DspDiagnostics.h`
has no such method. What *does* exist, **verified here** in
`libnd4j/include/graph/DspDiagnostics.h:73-99`:

```cpp
DSP_DIAG_SEGMENT        = (1u << 7),   // Segment building, boundaries, capturable analysis
...
DSP_DIAG_SEGMENT_BUCKETS = (1u << 17), // Invalid segment bucket classification and gap analysis
```

Neither category currently has a stable, structured, file-dumpable output —
today they only feed the ring buffer / `--diag-json` event stream, which is
per-event, not a single coherent "here is the segmentation of this plan"
artifact. **New minimal facility**, built entirely on existing infrastructure
(no new diagnostic category — AGENTS.md: "No new categories allowed"):

1. A new method on the plan object, `dumpSegmentationFingerprint()`, called
   once after `buildSegments()` (`NativeDynamicShapePlan.cpp:9980`, per
   ADR-0135's 2026-10-11 citation correction) completes. It walks the final
   `schedule.units` list and emits one `DSP_DIAG(SEGMENT, ...)` line per unit
   containing: unit kind (Gap/Island/Joined), `startSlot`/`endSlot`, the
   ordered op-name sequence, and which backend's capability record (P2.1)
   admitted it.
2. A content hash over that ordered tuple sequence, reusing the same
   FNV-1a-64 approach Triton's own disk cache already uses for its key
   (`TritonGraphBackend_cache.cpp:112-159`, per ADR-0136 §A.6 — reusing the
   *algorithm*, not the cache key itself, since this hash answers a different
   question: "is the segmentation identical," not "is the compiled artifact
   reusable").
3. When `--diag-json` is set (the existing flag `run-benchmark.sh` and
   `run-llm-benchmarks.sh` already wire through to
   `nd4j.dsp.diagnostics.file`), the fingerprint and the per-unit dump are
   included as one top-level JSON object, reusing the existing JSON sink
   rather than inventing a second file format.

**DSP nodes touched.** All of them, by design — the entire purpose is a
complete dump of Gaps, Islands, and Joined/merged segments for one plan.

**Backends.** Backend-neutral; the dump records which backend admitted each
unit but does not change any backend's behavior.

**Exit criterion.** Running the same model/config twice produces a
byte-identical fingerprint; changing one op in the graph changes the
fingerprint and the dump shows exactly which unit's op-name sequence differs.

**Tests.** New `DspSegmentationFingerprintTest`: build the same SameDiff graph
twice, assert identical fingerprints; mutate one op, assert the fingerprint
changes and the diff localizes to one unit.

**Benchmark gate.** None — diagnostics-only, gated behind the existing
`nd4j.dsp.diagnostics` property exactly like every other DSP_DIAG category
(AGENTS.md: "Gate diagnostics behind isVerbose/isDebug").

**Dependencies.** Depends on P2.1 (to report *which* capability record
admitted each unit). Feeds directly into P2.5.

### P2.5 — The qwen/gemma/lfm2-extract identical-segmentation gate

**What changes.** No new script. `run-llm-benchmarks.sh --test matrix
--models qwen,gemma,lfm2-extract` (AGENTS.md's existing documented invocation)
gains one more diagnostic flag wired to P2.4's fingerprint dump, and a new
small comparison test reads two fingerprint JSON files (before/after a Phase
2 change) and asserts equality, or — when intentionally different — that the
difference is on the explained list this ADR's own increments produce (e.g.,
P2.3 legitimately moves `conv2d_bp` from "admitted" to "rejected" for one
backend; that is an *expected* segmentation diff, not a regression).

**DSP nodes touched.** All — this is the plan-level fingerprint comparison
ADR-0135's Phase 2 outline names explicitly: "model segmentation dumps
(qwen, gemma, lfm2-extract) are identical before and after, or every
difference is explained."

**Backends.** All backends reachable by these three models' decode graphs.

**Exit criterion.** Exactly ADR-0135's stated Phase 2 gate text, operationalized:
fingerprint diff is empty, or every non-empty diff line has a matching entry
in a short changelog this phase's increments append to as they land.

**Tests.** `DspSegmentationRegressionTest` (new), consuming
`run-llm-benchmarks.sh`'s fingerprint output; not a unit test but a
CI-shaped script-driven comparison, following the project convention of
reusing `run-dsp-matrix.sh`/`run-llm-benchmarks.sh` rather than inventing a
parallel harness (task's explicit instruction: "Do not invent processes,
scripts or tools when an existing one fits").

**Benchmark gate.** `run-llm-benchmarks.sh --test matrix --models
qwen,gemma,lfm2-extract --tokens 20` for the functional fingerprint check,
plus the standard 250-token `run-benchmark.sh` sweep (P2.0 preamble above)
once Phase 2 as a whole is believed complete, to confirm admission-cascade
changes introduced no throughput regression.

**Dependencies.** Depends on P2.1-P2.4. This is Phase 2's overall exit gate,
matching ADR-0135's own text verbatim.

### P2.6 — Phase 2 dependency reconciliation and ADR-0137 §7 interaction summary

All four ADR-0137 §7 decisions were resolved by the user on 2026-10-11 and
are incorporated directly into the increments above rather than left as
branches:

- **#1 RecipeSpec epilogue ownership** — decided: cross-reference by
  `descriptorHash` into `ExprGraph`, not an owned copy. P2.1's generator
  stores the hash reference, not a duplicated epilogue body; Phase 4's
  reduction epilogues (normalization, matmul) read through that hash.
- **#2 LegalizationTable generation timing** — decided: build-time via
  `codegen/op-codegen` (P2.1, as designed above).
- **#3 Emitter model** — decided: one `KernelExpr` DSL (ADR-0116), translated
  by each backend into its own representation (Triton TTIR builder, Vulkan
  SPIR-V, StableHLO, CPU-MLIR, NVRTC/PTX source, Metal), not a shared
  interpreter class. This is a Phase 3/4/7 concern — see those phases'
  per-backend-translator framing below.
- **#4 Metal/MLX Schedule timing** — decided: moved into Phase 1 (macOS CI
  validates there). Phase 7's MLX increment (P7.2) therefore assumes Schedule
  wiring already landed in Phase 1 and covers only the MLX translator built
  on top of it.

Nothing in Phase 2 needs further branching on these decisions; P2.1-P2.5
above already reflect #1 and #2 directly.

---

## Phase 3 — Elementwise skeletons (steps 0-4)

Phase 3 implements ADR-0135's exact five-step order: StableHLO (moved here
from Phase 1), Vulkan, CPU-MLIR, NVRTC/PTX, Triton last. Each step keeps the
existing hand-written case alive and shadows it with the generated case until
parity is proven; only then is the hand case deleted (Decision #1, accepted).

**Emitter model (decided, ADR-0137 §7 #3).** There is one `KernelExpr` DSL
definition (ADR-0116) per op. Each backend owns its **own translator** from
that single DSL into its own representation — Triton's TTIR builder, Vulkan's
SPIR-V/MLIR emission, StableHLO, CPU-MLIR, NVRTC/PTX C-source, and (Phase 7)
Metal. This is explicitly **not** a shared interpreter class dispatched to by
every backend; every "interpreter" reference in an earlier draft of this
section is a per-backend translator below. The risk this ADR flags
(six independent translators can drift from each other and silently
reintroduce the per-op rewriting problem this cleanup exists to end) is
addressed by one shared requirement across all five steps: **every
translator is proven against the same `SpecOpParityTest` (I12) raw-bit
comparison against native eager**, so drift between translators shows up as
a parity failure against one common reference, not as six self-consistent
but mutually divergent implementations.

### P3.0 — StableHLO translator builds/interprets a 1-op `LirModule`

**What changes.** StableHLO is one of the six per-backend translators named
in the emitter-model decision above. A new, minimal StableHLO translator that
takes a single-op
`LirModule` (ADR-0137 §1.2, `EXPR`/`REDUCE` kind, `kernelspec::ExprGraph`
payload) and emits HLO text, then interprets it host-side and compares against
today's `HloIRBuilder` output for the same op. This step was moved from Phase 1
in ADR-0135's own outline specifically because it needs nothing beyond
host-side text/byte comparison — **no TPU hardware is required**, since
`TpuGraphBackend`/PJRT execution remains stubbed per skill
`backend-coverage.md` "TPU/PJRT and HLO" and ADR-0136 is explicit that no TPU
claim should be made while that stub exists.

**DSP nodes touched.** None at runtime — this is a standalone host-side
builder/interpreter pair, not wired into any live plan's Gap/Island
classification yet. Wiring into `TpuGraphBackend::canResolveSegment` is
explicitly **out of scope** for P3.0 and stays `false` per P2.1's TPU
exclusion.

**Backends.** TPU/StableHLO path only, in isolation.

**Exit criterion.** HLO text is byte-identical to today's `HloIRBuilder`
output for every op in the Phase 1 `ExprOp` catalog (I1-I3), compared
host-side with no device.

**Tests.** New `StableHloBuilderParityTest` (host-only, no `SD_TPU` build
flag required — this is the point of doing it host-side first).

**Benchmark gate.** None.

**Dependencies.** Depends on I1 (`KernelSpec` fields), I2 (`ExprOp` catalog
additions, each with its StableHLO emitter explicitly rejecting or accepting),
I3 (legacy spec bindings). Independent of P3.1-P3.4; can run in parallel with
them.

### P3.1 — Vulkan generic pattern retires the hand-written unary/binary/reduction switch arms

**What changes.** Per ADR-0137 §2's verified Vulkan inventory, the catalog
holds **301 total entries** (247 descriptor-hash + 54 legacy
family/opNum, `VulkanKernelEmitterCatalog.cpp`), feeding roughly **90 unary +
45 binary + 10-15 reduction** hand-written MLIR-emission switch arms in
`VulkanOpLowerings.cpp` (`unaryCallbackFor` at `:3904`, `binaryCallbackFor` at
`:5162`, `reductionCallbacksFor` at `:6096-6103` — "on the order of 2,500
lines"). This is the exact per-op rewriting pattern that, per the task's own
framing, triggered the whole cleanup. P3.1 replaces each arm with one call
into Vulkan's own translator for the single `KernelExpr` DSL (decided
emitter model, ADR-0137 §7 #3 — a Vulkan-specific translator, not a shared
interpreter class) driven by the op's `kernelspec::ExprGraph`, selecting an
explicit MLIR accumulator type per skill `accumulation-and-reductions.md`
("Vulkan: `VulkanSegmentRecorder` selects an explicit MLIR accumulator type
… for `VulkanOpLowerings`").

**Shadowing mechanism.** For each op being migrated: the hand-written switch
arm stays; the generated case runs alongside it behind a per-op allow-list
flag (reusing the Layer-3 control-surface mechanism ADR-0116 §Layer-3
already defines: "per-backend enablement, hand-written-override pins"). Every
`VulkanKernelEmitterStrictReplayTest`/`VulkanReplayEquivalenceTest` run
executes *both* paths and diffs the emitted MLIR text and the replayed
output. **Deletion criterion**: an op's hand-written arm is deleted only after
(a) N consecutive green runs of the full strict-replay + equivalence suite
with the generated path selected by default, and (b) the segmentation
fingerprint (P2.4) for all three benchmark models shows no change attributable
to that op. This is Decision #1's "deleted once parity is proven," made
concrete.

**DSP nodes touched.** Islands (Vulkan-recordable segments) only; Gaps are
unaffected since Vulkan's non-recordable ops fall through to the existing
native path regardless of this change.

**Backends.** Vulkan only for this increment.

**Exit criterion.** Parity exact (bit-identical MLIR text for the deterministic
cases, or numerically identical replayed output within the existing test
tolerances for the ones with floating accumulation), plus a 250-token
benchmark sweep within noise of the pre-change baseline.

**Tests.** Existing `VulkanKernelEmitterStrictReplayTest.java:91`,
`VulkanReplayEquivalenceTest` (per ADR-0137 §5), extended with the dual-path
diff described above. New `VulkanGenericLoweringParityTest` sweeping all 90+45
unary/binary ops explicitly.

**Benchmark gate.** Full 250-token sweep (SLOT_BY_SLOT/OPTIMAL/TRITON/
CUDA_GRAPHS) is not meaningful for a Vulkan-only change on a CUDA-benchmarked
model matrix; the applicable gate is Vulkan's own replay test suite plus
`run-dsp-matrix.sh --cpu` (CPU+Vulkan configs) referencing the restored
`TestDspConfigurationMatrix`.

**Dependencies.** Depends on I6 (Vulkan leg + `VulkanRecipeScalarDefaults.h`
extraction — I6 is explicitly flagged as "the only Phase 1 edit on an
execution path," meaning P3.1 is the first increment that gets to build on a
*tested* Vulkan execution-path change rather than a registry-only one). The
emitter model itself (ADR-0137 §7 #3) is already decided — one `KernelExpr`
DSL, six independent per-backend translators — so P3.1 has no open-decision
dependency here; P3.6 below tracks that decided model's standing
cross-translator-drift risk, not a reject-path branch.

### P3.2 — CPU-MLIR + eager `MLIREngine`, one policy

**What changes.** One `LoweringPolicy` implementation serves both the
compiled CPU-MLIR graph backend and the eager `MLIREngine` path, replacing
whatever per-call-site duplication exists today (corrected anchor: `rsqrt` at
`MLIREngine.cpp:1709-1713`, per ADR-0137 §8 item 12 — not ADR-0135's original
`:1776`).

**DSP nodes touched.** Islands admitted to the CPU-MLIR/`ArmHybridGraphBackend`
path.

**Backends.** CPU-MLIR, ARM hybrid.

**Exit criterion.** Parity exact between the compiled-graph and eager
invocations of the same op (previously two independent code paths, now one).

**Tests.** New `CpuMlirEagerPolicyParityTest`.

**Benchmark gate.** CPU-only `run-dsp-matrix.sh --cpu` using the restored
`TestDspConfigurationMatrix`'s CPU-applicable configs.

**Dependencies.** Depends on I4 (leg runner + CPU-MLIR/MLX legs).

### P3.3 — NVRTC/PTX C-source policy

**What changes.** A shared C-source emission policy for NVRTC and PTX,
replacing per-op hand C generation, using the corrected admission/dtype-check
anchor `:285`/`:417` (ADR-0137 §8 item 12, replacing ADR-0135's `:189`/`:320`).

**DSP nodes touched.** Islands admitted to NVRTC/PTX.

**Backends.** NVRTC, PTX.

**Exit criterion.** Parity exact; `NvrtcEagerMathParityTest` (named in I5's
gate) stays green at the same pass count.

**Tests.** `NvrtcEagerMathParityTest` (existing, I5), extended to cover the
policy-driven path.

**Benchmark gate.** 250-token sweep on `TRITON`/`OPTIMAL` configs that route
some ops through NVRTC/PTX rather than Triton (the configs where NVRTC/PTX is
actually on the hot path, not merely compiled and unused).

**Dependencies.** Depends on I5 (Triton `buildOpTable`, NVRTC, PTX name-chain
legs).

### P3.4 — Triton last, one op at a time

**What changes.** Per ADR-0135's explicit ordering ("Triton last, one op at a
time"), each op migrates from `TritonIRBuilder_emitters.cpp`'s hand-written
emission to Triton's own translator for the single `KernelExpr` DSL
(decided emitter model — Triton's translator still emits via
`TritonIRBuilder`'s own builder calls; it is not a shared interpreter class
reused by other backends), gated by **ADR-0136 §D.5**'s
byte-identical-or-parity-plus-sweep bar: TTIR text must be byte-identical to
the pre-migration TTIR (not some notional "original" TTIR — ADR-0136's own
correction), or, where legitimate target-specific differences exist, numeric
parity plus a clean 250-token sweep. Target-neutral math is mandatory per
skill `backend-coverage.md` "Triton kernel emitters": no unconditional
`__nv_*` extern calls for ops advertised on AMD/Intel, closing exactly the gap
ADR-0136 §A.10/§F.2 documents as confirmed-absent libdevice linking.

**Shadowing mechanism.** Same per-op allow-list flag pattern as P3.1, but the
comparison artifact is TTIR text (not MLIR), diffed via ADR-0136 §D.5's
protocol; `TritonGraphBackend_cache.cpp`'s FNV-1a-64 cache key (which
deliberately excludes `startSlot`/`endSlot`/`segmentShapeKey`, ADR-0136 §A.6)
must not change shape as a side effect of this migration — the cache key
inputs are a frozen contract for this phase, not something P3.4 is free to
redesign.

**DSP nodes touched.** Islands admitted to Triton. One op's migration never
touches another op's Gap/Island classification — that is what "one at a
time" buys.

**Backends.** Triton (NVIDIA PTX, AMD AMDGCN/HSACO via HIP bypass, Intel
SPIR-V via Level Zero — all three target families per skill
`backend-coverage.md`).

**Exit criterion.** Byte-identical TTIR, or numeric parity + clean sweep, per
op, before that op's hand case is deleted.

**Tests.** Existing `TritonOrderedReductionCorrectnessTest`,
`TritonCompactReductionTest` must stay green at the **same pass count**
(ADR-0136 §E Phase 3 exit criterion, verbatim: "both existing reduction test
suites must stay green at the SAME pass count" — this belongs to P4, not P3,
for reduction ops specifically; P3.4 covers the elementwise/EXPR subset).
New `TritonGenericEmitterParityTest`, one parameterized case per migrated op.

**Benchmark gate.** Full 250-token sweep per AGENTS.md's Required DSP
Performance Benchmarking section, run after each batch of migrated ops, not
only at the end of P3.4 — this catches a regression close to its cause rather
than after dozens of ops have moved.

**Dependencies.** Depends on I2/I3 (`ExprOp` catalog, FUSED code bindings),
I5 (Triton leg), I8/I9 (LIR core + passes — the interpreter P3.4 calls is
built on the `LirModule` I8 defines), I12 (`SpecOpParityTest`, which can start
after I3 and should be green for an op before that op enters P3.4).

### P3.5 — Hand-case deletion gate (Decision #1 execution)

**What changes.** No production code of its own. A standing check, run as
part of every P3.1/P3.2/P3.3/P3.4 op migration's merge: deletion of a
hand-written case requires (a) N (recommend N=3, matching the "repeated
execution to expose stale state" testing convention) consecutive green runs
of that backend's full strict/parity suite with the generated path default,
and (b) an unchanged or explained P2.4 segmentation fingerprint for all three
benchmark models. This is the literal operationalization of ADR-0135
Decision #1 ("Expression-shaped hand cases are deleted once parity is
proven") and of ADR-0116's "No emitter or kernel is removed, ever" **being
overridden specifically for this category** — the override is scoped to
expression-shaped hand cases proven redundant by this gate, not a general
license to delete emitters.

**Exit criterion.** Every deleted hand case has a paper trail: the N green
runs, the fingerprint diff (or non-diff), and the commit that deletes it
referencing both.

**Dependencies.** Depends on all of P3.0-P3.4 having landed their shadowing
mechanism first.

### P3.6 — Cross-translator conformance, the decided-model's standing risk

**Decided (ADR-0137 §7 #3):** one `KernelExpr` DSL, six independent
per-backend translators (Triton, Vulkan, StableHLO, CPU-MLIR, NVRTC/PTX,
Metal). This is not an open branch any more, but it carries a risk the task
brief itself raised in the context of Vulkan's old per-op rewriting: six
independent translators reading the same DSL can still drift from each other
op by op, silently reintroducing a scaled-up version of exactly the problem
this cleanup exists to end — just spread across backends instead of across
ops within one backend.

**What changes.** No new production code beyond what P3.0-P3.4 already
build. The standing mitigation is procedural, not architectural: every
translator's output for every op is proven against the **same**
`SpecOpParityTest` (I12) raw-bit comparison against native eager, so a
translator that silently diverges from the DSL's declared semantics fails
against the one shared reference (native eager) rather than merely being
internally self-consistent. `SpecOpParityTest`'s existing per-backend-admits-
counts-as-coverage rule (I12: "A backend that does not admit an op counts as
coverage, not as a pass") already gives this the right shape — a translator
that silently mis-implements an op fails the parity check; a translator that
correctly declines an op is covered, not failed.

**Exit criterion.** Every op present in two or more backends' admitted sets
has matching `SpecOpParityTest` results across those backends, for every
dtype/layout/mode combination I12 already sweeps.

**Dependencies.** Depends on I12. This increment is a standing conformance
requirement across all of P3.0-P3.4, not a one-time gate.

---

## Phase 4 — Reductions

### P4.1 — AccT/InterType policy table, one per lane

**What changes.** A single table, enforced by a consistency test, stating the
accumulator representation for every lane:

| Lane | AccT source | Anchor |
|---|---|---|
| Native CPU/CUDA | `OpType::InterType` via `DECLARE_REDUCE_OP`/`DECLARE_REDUCE_FLOAT_OP` | `ops/op_macros_reduce.h`, `loops/cpu/reduce/reduce_same.hpp`, `loops/cuda/reduce/reduce_same.cu` (skill `accumulation-and-reductions.md`) |
| Triton | explicit TTIR/MLIR reduction element type, ordered-tree schedule | `TritonIRBuilder_emitters.cpp` 3-stage tree (ADR-0136 A.11) |
| Vulkan | explicit MLIR accumulator type recorded by `VulkanSegmentRecorder` | `reductionCallbacksFor` (`VulkanOpLowerings.cpp:6096-6103`, ADR-0137 §2) |
| CPU-MLIR | CPU-MLIR's own translator (decided emitter model, ADR-0137 §7 #3), explicit convert where native widens | new, this phase |
| StableHLO/TPU | explicit converts to a wider reduction computation when native semantics require it, one final convert to output storage | skill `accumulation-and-reductions.md` "TPU/PJRT" |

This directly operationalizes `KernelAccType` on `ReductionTripleSpec`, which
**I1 already added to the registry** — Phase 4 is where that field starts
being *read* by every lane's lowering, not merely stored.

**DSP nodes touched.** Islands admitted as reductions on any backend.

**Backends.** All of the above.

**Exit criterion.** Every lane's reduction emission reads `KernelAccType`
rather than inferring accumulator type from storage dtype; a consistency test
fails loudly if a lane's emitted type disagrees with the spec's declared
`KernelAccType`.

**Tests.** New `ReductionAccTypeConsistencyTest`, parameterized over every
registered reduction spec × lane.

**Benchmark gate.** None by itself; folded into P4.3's sweep.

**Dependencies.** Depends on I1 (`KernelAccType` field), I7 (`RecipeImpl`
structural-kernel analog, for the lanes whose reduction is structural rather
than expression-shaped).

### P4.2 — Preserve the bit-exact `rms_norm` tree as a standing fixture through unification

**What changes.** No production code changes `rms_norm`'s Triton emission
itself in this increment — the point is to make ADR-0136 §A.11's fix
(commit `1199fded8e`, confirmed **2026-09-23** via `git log`, "fix(dsp):
replicate native rmsnorm reduction bit-exactly in Triton emitter") a
permanent regression fixture that every later Phase 4 increment must not
disturb: the 3-stage reduction tree in `TritonIRBuilder_emitters.cpp`, the
`BUF_FP_STAGING_BASE=48`/`BUF_FP_ALIAS_TRACK_BASE=80` buffer-slot constants,
and the exact pass counts this fix produced
(`DspMixedPrecisionReplayTest` 43/43, `TestLLMOpCorrectness` 26/26, DSP core
batch 1357/0/0, MTP draft acceptance 17.6%→20.7%).

**DSP nodes touched.** The Island(s) containing `rms_norm` in every model
that uses it (qwen, gemma, lfm2-extract all do).

**Backends.** Triton (the fix's origin); the same bit-exactness requirement
now extends to Vulkan's and CPU-MLIR's reduction emission via P4.1's shared
`AccT` policy, since "preserve the bit-exact rms_norm tree" only has teeth if
every lane that can execute `rms_norm` honors the same ordered-tree structure,
not just Triton.

**Exit criterion.** `DspMixedPrecisionReplayTest` stays at exactly 43/43,
`TestLLMOpCorrectness` at exactly 26/26, after every Phase 4 increment —
a pass-count *regression* (fewer tests, even if 0 failures) is treated the
same as a failure, because it can mean a test silently stopped covering what
it used to.

**Tests.** `DspMixedPrecisionReplayTest`, `TestLLMOpCorrectness` (existing).

**Benchmark gate.** MTP draft acceptance rate must not regress below 17.6%
(the pre-fix number) — use `run-benchmark-mtp.sh --backend cuda --tokens 250`.

**Dependencies.** Depends on P4.1. This increment is a fixture/gate, not new
code — every subsequent P4.x increment depends on it staying green.

### P4.3 — Ordered-reduction correctness carried into every lane

**What changes.** ADR-0136 §A.8's `classifyOrderedReduction`/
`emitOrderedReductionValue` logic (fixing `reduce_logsumexp`/
`reduce_variance`/`stdev` wrong-math, where a plain sum had been substituted
for a genuinely multi-pass algorithm) is generalized from "a Triton-only fix"
to "a lane-agnostic rule enforced by P4.1's policy table": any reduction whose
`KernelSpec` declares a composite/ordered algorithm (variance, arg-reductions,
log-sum-exp) must use its dedicated ordered/staged formula on every lane, or
that lane's capability must be `false` for that spec — never a silent plain
sum. Skill `backend-coverage.md`: "Multi-pass operations such as variance,
arg reductions, and log-sum-exp must use their dedicated ordered algorithm or
remain unmappable; never substitute a plain sum."

**DSP nodes touched.** Islands admitted as `reduce_logsumexp`/
`reduce_variance`/`stdev`/arg-reduction ops on any backend.

**Backends.** All reduction-capable lanes.

**Exit criterion.** `TritonOrderedReductionCorrectnessTest` +
`TritonCompactReductionTest` stay at the **same pass count**, 17/0 on CUDA
(ADR-0136 §E Phase 3/4 exit criterion, verbatim), extended with equivalent
Vulkan/CPU-MLIR cases proving the same ordered formula, not merely the same
final answer by coincidence on today's test inputs.

**Tests.** `TritonOrderedReductionCorrectnessTest`,
`TritonCompactReductionTest` (existing, 17/0 gate); new
`VulkanOrderedReductionParityTest`, `CpuMlirOrderedReductionParityTest`.

**Benchmark gate.** 250-token sweep; this touches the decode-time hot path
for any model using `rms_norm`/softmax-adjacent ops, so the full
SLOT_BY_SLOT/OPTIMAL/TRITON/CUDA_GRAPHS sweep applies, not a narrower one.

**Dependencies.** Depends on P4.1, P4.2 (must not regress the fixture while
generalizing the ordered-reduction rule to other lanes).

### P4.4 — Empty-input identities and NaN rules, per lane

**What changes.** The recently fixed empty-input contract (ADR-0135 Phase 0
#24/#26, status "Fixed"/"Done" as of 2026-10-11) is encoded as part of every
lane's reduction `LoweringPolicy`, not left as a CPU/CUDA-only fix:

- Skip a kernel only when **all** outputs are empty.
- Reductions write identities (sum→0, product→1, max/min→valid extremal or
  first-element policy per skill `accumulation-and-reductions.md`).
- A zero-length axis with `keepDims` gives extent 1.
- `var`/`std` of empty input is NaN (both full and partial reductions).
- Mean of empty is NaN.
- Empty axes mean reduce-all.
- `ConstantTadHelper`'s empty-TAD throw stays — this increment does not touch
  it.
- **Vulkan-specific caveat**: 0/0 → NaN is not spec-guaranteed on Vulkan
  without `SignedZeroInfNanPreserve`; P4.4 must either enable that Vulkan
  float-control explicitly for reduction pipelines, or encode an explicit
  NaN-producing path that does not rely on IEEE 0/0 division falling out of
  unconditional float math — the policy table (P4.1) records which of the two
  each Vulkan reduction spec uses, since the two have different pipeline
  compile-time costs.

**DSP nodes touched.** Islands whose reduction spec has an empty-input input
tensor at any decode step — this is primarily a decode-time concern for
masked/variable-length sequence models (qwen, gemma, lfm2-extract all hit
this at padding boundaries).

**Backends.** All reduction-capable lanes; Vulkan gets the extra float-control
step above.

**Exit criterion.** Every lane produces the identical empty-input result
(including NaN placement) for the same spec; the Vulkan float-control decision
is recorded per-spec, not left implicit.

**Tests.** Per skill `accumulation-and-reductions.md`'s "Required tests" list
(reused directly, not reinvented): empty, singleton, odd, warp-sized,
block-sized, multi-block lengths; scalar and dimensional/TAD reductions;
C-order, F-order, offset views, stepped views; CPU/CUDA agreement for
identity, NaN/Inf policy, post-processing. New
`EmptyReductionCrossLaneParityTest` covering the Vulkan float-control branch
explicitly.

**Benchmark gate.** The Vulkan `SignedZeroInfNanPreserve` float-control, if
enabled broadly, has a documented pipeline-compile-time cost on some drivers;
measure it against the existing Vulkan disk-cache (ADR-0115 Tier 1/2) warm
and cold paths, not just raw decode throughput.

**Dependencies.** Depends on P4.1. Depends on ADR-0135 Phase 0 #24/#26 staying
"Fixed"/"Done" — if either regresses, P4.4 cannot proceed until it is
re-fixed, since this increment's job is to generalize an existing fix, not to
re-derive it.

### P4.5 — Shared reduction test design

**What changes.** No production code. Reuses skill
`accumulation-and-reductions.md`'s full "Required tests" list as the
canonical cross-lane reduction test matrix for Phase 4 as a whole: HALF and
BFLOAT16 lengths long enough to expose storage-precision accumulation loss;
FLOAT32 cancellation/dynamic-range cases vs. DOUBLE reference; integer
overflow in a too-narrow accumulator; non-power-of-two active thread counts;
mixed input/output dtype tuples with asserted output dtype; repeated
execution to expose stale/undersized scratch buffers.

**Exit criterion.** One parameterized test suite, not four independent ad hoc
ones per lane — directly countering the "Vulkan ops being rewritten per op"
problem this cleanup exists to fix, applied this time to *tests* rather than
to lowering code.

**Tests.** `ReductionCrossLaneMatrixTest` (new, umbrella class wrapping the
per-lane assertions from P4.1-P4.4).

**Dependencies.** Depends on P4.1-P4.4 all landing; this is Phase 4's overall
exit gate.

---

## Phase 5 — R1/R2 consolidation (riskiest)

Phase 5 touches bind (R1) and capture/replay (R2) — the stage where three
independent historical reverts (ADR-0136 §B.3, §B.5c, §B.6c) happened for the
exact same underlying mistake: baking a live gap op into a captured CUDA graph
with no refresh mechanism. Every increment below either cites one of those
reverts directly or exists because of the pattern they established.

**Model ownership (decided, 2026-10-11).** Phase 5 in this ADR owns
**migration increments only**. The model it migrates onto — lifecycle states,
the ownership enum (including the Phase 0 D8 `WORKSPACE_BORROWED` lease),
coherence rules, and `BindingTable` as the single binding surface — is owned
by the sibling [ADR-0139 "Unified Plan Lifecycle and Array Management Across
Lowering Backends"](0139%20-%20Unified%20Plan%20Lifecycle%20and%20Array%20Management%20Across%20Lowering%20Backends.md),
written concurrently with this one. Every increment below references
ADR-0139 by name for model definitions; none of them redefines a lifecycle
state, an ownership type, or the shape of `BindingTable` itself. Where an
increment's own shape would change depending on a specific choice ADR-0139
has not yet made, that is called out under an explicit **"Depends on
ADR-0139"** line so the two documents can be reconciled once ADR-0139 lands.

### P5.1 — Wire the existing R1 bind cascade onto ADR-0139's `BindingTable`

**What changes.** ADR-0139 defines `BindingTable` — the single place that
answers "is this segment's binding still coherent with the current buffer
addresses" — and how it composes with `ModeContract` (`ModeContract.h:35-55`)
and `GraphBackendPlanningPolicy` (`GraphBackend.h:107-145`). P5.1's job is
narrower than defining that type: it is the increment that replaces the
informal, per-backend version of the coherence question that Triton,
Vulkan, and CUDA-graph replay each currently answer independently with calls
into ADR-0139's `BindingTable`, at the R1 bind stage, without changing any
backend's observable behavior.

**DSP nodes touched.** Islands and Joined/merged segments at bind time
(R1), before any capture/replay (R2) begins.

**Backends.** All capture-capable backends: Triton, Vulkan, CUDA Graphs,
NVRTC/PTX.

**Exit criterion.** `BindingTable`'s coherence answer for a given segment
matches what that segment's backend-specific mechanism (Triton's generation
counter, Vulkan's `bindingStaleReason`) already computes, proven by a
side-by-side comparison test before any backend is migrated to *call*
`BindingTable` instead of its own mechanism.

**Tests.** New `BindingTableCoherenceParityTest`.

**Benchmark gate.** None yet — P5.1 is additive and unused by the hot path
until P5.2 wires Triton's mechanism through it.

**Dependencies.** Depends on I8 (LIR core, SEAL hook), I9 (middle-end passes,
specifically `escapeAnalysis`/`aliasLegality`), I10 (guard-set keys — Phase 1
keeps them informational; Phase 5 is where the coherence check starts using
the guard-set key as a load-bearing input), I11 (entry-point hooks becoming
real call sites rather than placeholders). **Depends on ADR-0139** for: the
exact `BindingTable` interface shape (method signatures this increment calls
into); whether `BindingTable` is one type or has per-backend specializations;
and how the coherence stage is sequenced relative to ADR-0139's lifecycle
states. P5.1 cannot be scheduled until those are fixed.

*Reconciled 2026-10-11 against ADR-0139 §5 ("`BindingTable` shape"):*
- **One type or specializations:** one type. Backends differ only by a
  registered fingerprint function and a declared `DriftRecovery`.
- **Sequencing:** it is consulted at the `CAPTURING → SEALED` transition and
  before every replay step, never during capture.
- **Method signatures:** ADR-0139 deliberately leaves these to this increment
  (its Hook A). P5.1 therefore defines them within ADR-0139 §5's rules and is
  now schedulable.

### P5.2 — Extract Triton's `ARG_REFRESH` as the shared reference, without rewriting

**What changes.** Per the task's explicit instruction ("extract Triton's
arg-table refresh and prepare/register path as the shared ARG_REFRESH
reference, without rewriting"): `refreshArgTablesForReplay`
(`gpu/TritonGraphBackend_kernel.cu:1520-1850`), `prepareAliasBindings`, and
`publishArgumentPointers` (`:1223-1248`) are **not modified**. A new thin
interface — defined by ADR-0139, not by this increment — calls into them
exactly as today's callers do. The generation-counter pair this all rests on
is **verified here**,
`NativeDynamicShapePlan.h:1353-1376`:

```cpp
uint64_t argTableGeneration = 1;      // starts at 1 so initial state requires refresh
uint64_t capturedArgGeneration = 0;   // recorded when arg table was last synced
bool needsArgRefresh() const { return argTableGeneration != capturedArgGeneration; }
void markArgsCurrent() { capturedArgGeneration = argTableGeneration; }
void markArgsStale() { bumpArgGeneration(); ... }
```

Per-segment introspection accessors already exist at
`NativeDynamicShapePlan.h:3230-3243` (`getArgTableGeneration`-style getters
returning `segments_[segIdx].exec.argTableGeneration`/`capturedArgGeneration`/
`needsArgRefresh()` — **verified here**) — these are the exact hooks P5.7's
`GRAPH_REPLAY` counters read from, so this increment's only new work is
wiring the ADR-0139 coherence check to call `needsArgRefresh()` instead of
each backend re-deriving staleness independently.

**DSP nodes touched.** Islands under the `GRAPH_REPLAY` replay class (the
replay-class taxonomy itself — whether this is exactly ADR-0137 §1.7's
renaming of `SegmentExecOutcome`/`SegmentPhase` or a revised taxonomy — is
owned by ADR-0139; this increment's extraction is correct under either
naming, since it only calls the existing Triton functions by name).

**Backends.** Triton (reference implementation), then Vulkan (P5.4) and CUDA
Graphs via the same interface.

**Exit criterion.** Zero behavior change for Triton (it is the reference, not
a target of rewriting); `BindingTable`'s coherence check and Triton's own
`needsArgRefresh()` agree on every replay step across a 250-token decode.

**Tests.** `DspArgTableGenerationStabilityTest` (new), asserting agreement
across a full decode run. Must not regress any of ADR-0136 §C.1-C.6 (see
P5.6).

**Benchmark gate.** Full 250-token sweep — this sits directly on the decode
hot path.

**Dependencies.** Depends on P5.1. This is the central increment of Phase 5;
most later Phase 5 increments build on this extraction. **Depends on
ADR-0139** for the exact call signature the coherence check exposes for
"ask whether this segment needs an arg refresh" — P5.2 assumes that
signature can wrap `needsArgRefresh()` directly; if ADR-0139's coherence
rule is richer (e.g., it also folds in a lease-liveness check, see P5.9),
this extraction's thin wrapper gains that extra check too, without touching
`refreshArgTablesForReplay` itself.

*Reconciled 2026-10-11 against ADR-0139 §4-§5:*
- **Signature:** the per-replay query returns "refresh, rebuild or nothing" in
  one call. `needsArgRefresh()` becomes the `DriftRecovery::ARG_REFRESH`
  instance of that answer.
- **Lease liveness:** the richer case applies. D8 lease liveness is folded into
  the same fingerprint compare, so the wrapper picks it up without a second
  query.
- **Replay class naming:** "the `GRAPH_REPLAY` replay class" above is ADR-0137's
  `ReplayClass::GRAPH_REPLAY` with `DriftRecovery::ARG_REFRESH`; there is one
  enum of each.

### P5.3 — Scratch into the plan arena: preserve the two-layer model, do not merge it

**What changes.** `DspBufferColorMap.h` (plan-level buffer coloring, runs in
`phaseWarmup` strictly before `compileAndSealSegments`) and Triton's own
intra-kernel alias/scratch arena (`reserveAliasArena`/`prepareAliasBindings`,
`TritonGraphBackend_kernel.cu:1150-1221`) are **two independent fail-closed
layers today** (ADR-0136 §A.4). Scratch allocation reached through
ADR-0139's binding surface must *route through* the plan-level
`DspBufferColorMap` for plan-level buffers and leave Triton's intra-kernel
arena exactly as is — a "unify into one scratch model" temptation here is
explicitly rejected, because collapsing two independent fail-closed checks
into one removes a defense-in-depth property that exists on purpose. This
constraint binds regardless of which specific `BindingTable`/coherence
design ADR-0139 lands on; it is a boundary condition this ADR imposes on
that design, not a consumer of one of its choices.

**DSP nodes touched.** Islands, at compile time (`phaseWarmup` /
`compileAndSealSegments` boundary).

**Backends.** Triton (reference), Vulkan, CUDA Graphs.

**Exit criterion.** Both layers remain independently exercisable in tests;
the ADR-0139 binding surface has zero code path that could satisfy a
`DspBufferColorMap` check by relying on Triton's arena state or vice versa.

**Tests.** Existing coverage for both layers stays green with no shared
mutable state introduced between them; new
`BufferColorMapTritonArenaIndependenceTest` asserting a fault injected into
one layer is caught without needing the other.

**Benchmark gate.** None beyond the standard sweep — this is a structural
constraint, not a performance change.

**Dependencies.** Depends on P5.1, P5.2.

### P5.4 — Vulkan pipelines compile at seal, using `BYTE_COPY` as the drift-recovery reference

**What changes.** ADR-0139 owns the drift-recovery ladder's taxonomy
(`ARG_REFRESH` → `BYTE_COPY` → `REBUILD`, never crossing backends — as
drafted in ADR-0137 §1.7, now folded into ADR-0139's lifecycle/coherence
model). Vulkan's `BYTE_COPY` reference implementation is the concrete,
already-existing code this increment migrates onto that ladder:
`VulkanSegmentRecorder::bindingStaleReason`/`tryRebindDriftedInput`
(`VulkanSegmentRecorder.cpp:21675-21718`/`:21759+`). Vulkan pipeline
compilation moves to the seal boundary (not during recording), matching
ADR-0135's Decision #5 ("Vulkan stays a recorder") and giving the ADR-0139
binding surface one clean point to ask "is this pipeline compiled yet"
instead of a recording-time race.

**DSP nodes touched.** Islands under Vulkan's `GRAPH_REPLAY` replay class.

**Backends.** Vulkan.

**Exit criterion.** Pipeline compilation at seal produces identical SPIR-V/
`VkPipelineCache` content to today's recording-time compilation (this is a
*timing* move, not a *content* change); `VulkanKernelEmitterStrictReplayTest`
stays green.

**Tests.** `VulkanKernelEmitterStrictReplayTest` (existing); new
`VulkanSealTimeCompileTest`.

**Benchmark gate.** Vulkan cold/warm cache cost via the ADR-0115 disk-cache
test (`VulkanDiskCacheTest`'s three methods) before/after the seal-time move.

**Dependencies.** Depends on P5.1, P5.2. Depends on ADR-0115's Tier 1/Tier 2
disk cache being in place (already is, per ADR-0115's own phasing).
**Depends on ADR-0139** for the final `ReplayClass` ladder naming/shape —
P5.4 assumes `BYTE_COPY` remains a distinct rung between `ARG_REFRESH` and
`REBUILD`; if ADR-0139 collapses or renames the ladder, this increment's
mapping of Vulkan's existing functions onto it is re-labeled, not re-written.

*Reconciled 2026-10-11 against ADR-0139 §4:* the ladder is kept as
`DriftRecovery{NONE, ARG_REFRESH, BYTE_COPY, REBUILD}`, a sub-axis of ADR-0137's
`ReplayClass::GRAPH_REPLAY`. `BYTE_COPY` remains a distinct rung, so P5.4's
assumption holds unchanged. Vulkan declares `defaultDriftRecovery = BYTE_COPY`.

### P5.5 — The named invariant, enforced at capture admission

**What changes.** The invariant "nothing captured inside a replay range
without a registered per-replay refresh" is enforced **at capture admission**
— `isGapRangeCaptureSafe`, **verified here** at
`libnd4j/include/graph/impl/NativeDynamicShapePlan_gpubackend.cu:1693`
(exact match to ADR-0135/0136's citation; this anchor has not drifted despite
the concurrent editing elsewhere in the tree) — and at each backend's
equivalent gate (Vulkan's `canFuseSegment` override, NVRTC/PTX's admission
check). This is **not** a 13th `BufferPointerSnapshot` check
(`SlotBufferOwnership.h:228-340`, 12 invariants, validated via
`validateLifecycleForPhase` at `impl/NativeDynamicShapePlan.cpp:3600-3697`) —
ADR-0136 §G.4's correction is deliberate: the snapshot validates drift *after*
the fact and cannot stop an unsafe capture from being admitted in the first
place. ADR-0139's binding surface calls `isGapRangeCaptureSafe` (or its
per-backend equivalent) as a hard precondition before ever handing a range to
`compileAndSealSegments`'s capture path.

Verified here, `isGapRangeCaptureSafe`'s current unsafe-return conditions
(`:1693-1793`) already check: gap size vs. `maxCapturableGapSlots`; any slot
requiring live host execution (`DYNAMIC_OUTPUT_SIZE`/`HOST_READBACK`/
`NATIVE_HOST_LOOP`); `isCapturable(mergeViews)`; `OP_TRAIT_ATTENTION` (treated
as `effective=live_gap`); `OP_TRAIT_EXTERNAL_WORKSPACE` under
`blockExtWorkspace`; `isFullyWriting() == false`; and external-workspace
isolation. Whatever ADR-0139 names its binding surface, it must not weaken
any of these — this increment's constraint is that the surface is a
*consumer* of this function's answer, never a second opinion that could
override it, and that constraint does not depend on any open ADR-0139
choice.

**DSP nodes touched.** Gaps, specifically at the Gap/Island capture-admission
boundary — this is exactly where the three historical reverts happened.

**Backends.** All capture-capable backends.

**Exit criterion.** A synthetic reproduction of each of ADR-0136 §B.3, §B.5c,
§B.6c's historical failure patterns (a live gap op baked into a captured
graph with no refresh) is rejected at admission time, not merely detected
after corrupting a replay.

**Tests.** New `DspGapCaptureExclusionContractTest` extensions — the class
already exists per ADR-0137 §5 citation
(`DspGapCaptureExclusionContractTest.java:224-225`, using
`assertNoCaptureFailures`); add one parameterized case per historical B.3/
B.5c/B.6c pattern, reproducing the exact conditions those reverts fixed so a
future regression of the *same* mistake fails this test immediately instead
of needing a third multi-day investigation.

**Benchmark gate.** Full 250-token sweep; B.5c and B.6c were specifically
dated as -57% to -74% throughput losses, so this gate must show the sweep
staying in the 64.14-65.39 tok/s band, not just "no crash."

**Dependencies.** Depends on P5.1, P5.2, P5.4. This is Phase 5's single most
important increment.

### P5.6 — ADR-0136 §C.1-C.6, each as a named standing regression test

| Contract item | Guarantee | Test |
|---|---|---|
| C.1 | Generation-counter stability — every address source calls `markArgsStale()` | `DspArgTableGenerationStabilityTest` (P5.2) |
| C.2 | Consolidated arg-table copy (`copyConsolidatedArgTableToDevice`) | New `ConsolidatedArgTableCopyTest` |
| C.3 | Persistent pinned host arg-table mailbox (`cachedArgTableHostPinned`, `TritonGraphBackend.h:383-385`) | New `ArgTableHostPinnedMailboxTest` |
| C.4 | Dtype-aware cache keying (root cause was upstream S1 dtype-declaration mismatch, not the cache key itself) | Extend existing dtype-mismatch regression coverage; do not "fix" by widening the cache key |
| C.5 | Gap-never-captured-without-refresh | `DspGapCaptureExclusionContractTest` (P5.5) |
| C.6 | `AttentionContract` pattern generalizes to any op family | New `AttentionContractGeneralizationTest`, proving a second op family (e.g. normalization epilogues) can reuse the same one-struct-for-planner-and-emitters pattern |

**Exit criterion.** All six have a named, independently runnable test, each
passing before Phase 5 is considered complete — ADR-0136 §E's Phase 5 exit
criterion stated this requirement without naming the tests; this table is
that naming.

**Dependencies.** Depends on P5.1-P5.5.

### P5.7 — `GRAPH_REPLAY` counters: arg-table fast-path hit rate and `gapExec` share

**What changes.** Two new counters reported through the existing
`DSP_DIAG_GRAPH_REPLAY` category (bit 16, `DspDiagnostics.h`): arg-table
fast-path hit rate, computed directly from the per-segment accessors
**verified here** at `NativeDynamicShapePlan.h:3230-3243`
(`needsArgRefresh()==false` on a replay step is a fast-path hit); and
`gapExec` share of total composite-replay time, following up on ADR-0136
§B.9's finding that `gapExec` was 95-99% of composite-replay time at the time
of that measurement — Phase 5 needs a live number, not a historical one, to
know whether `BindingTable`'s consolidation moved that share.

**DSP nodes touched.** All Gap/Island executions during replay.

**Backends.** All `GRAPH_REPLAY`-class backends.

**Exit criterion.** Both counters are emitted on every `--diag-replay` run
and included in `--diag-json` output; a documented baseline number is
recorded for qwen/gemma/lfm2-extract before and after Phase 5 lands.

**Tests.** New `GraphReplayCounterReportingTest`.

**Benchmark gate.** `run-benchmark.sh --diag-replay --diag-json` runs,
250 tokens, for the three benchmark models, before and after Phase 5.

**Dependencies.** Depends on P5.2 (the generation-counter accessors this
counter reads).

### P5.8 — Per-lane migration order and rollback by revert

**What changes.** No production code. Migration order: Triton (reference,
extracted not rewritten, P5.2) → Vulkan (`BYTE_COPY`, P5.4) → CUDA Graphs
(`REBUILD`, via `replayMonolithicGraph`,
`NativeDynamicShapePlan_cudagraph.cu:4012/757/764/780` per ADR-0137 §1.7) →
NVRTC/PTX. Each lane's migration is its own revertable commit; rollback is
`git revert` of that commit, never a flag that leaves both the old and new
path live "for now" — this is the AGENTS.md/ADR-0136 rollback rule applied
concretely to the one phase where it has been violated three times
historically (B.3, B.5c, B.6c were all, in effect, a half-migrated state left
live).

**Exit criterion.** Each lane's migration commit, reverted in isolation,
restores that lane's pre-Phase-5 behavior with no effect on the other three
lanes' already-migrated state.

**Dependencies.** Sequencing constraint over P5.2, P5.4, and the (unlisted,
analogous) CUDA Graphs and NVRTC/PTX increments.

### P5.9 — Interaction with the D8 workspace-lease model and `ThreadCudaHandleRetirement`

**What changes.** Phase 0's D8 decision (accepted: "physical-owner leases for
borrowed workspace memory") requires a lease concept — `scopeOut` must honor
live leases before a borrowed workspace buffer is reclaimed. The *ownership
enum* that expresses this lease (whatever ADR-0139 calls its
`WORKSPACE_BORROWED`-equivalent state, and whatever generation/versioning
field it carries) is owned by ADR-0139, not by this increment. P5.9's job is
the migration/enforcement half only: the coherence check (P5.1) must treat a
live lease exactly like a live arg-table generation — a borrowed-workspace
buffer cannot be admitted into capture (P5.5's invariant) while its lease is
outstanding — and D8's lease requirement must be expressed as one more input
to that single coherence check, not as a second, parallel mechanism running
alongside it.

Separately, thread-exit CUDA handle retirement — **verified here**, both
`ThreadCudaHandleRetirement.h` and `.cu` exist at
`libnd4j/include/helpers/cuda/` — must not retire a handle a captured replay
still references. The capture-admission check (P5.5) must consult whether
any handle a segment's capture would reference is scheduled for thread-exit
retirement, and reject admission if so, rather than racing retirement
against replay.

**DSP nodes touched.** Islands with a borrowed-workspace lease or
thread-affine CUDA handles.

**Backends.** CUDA-stream-owning backends (Triton, CUDA Graphs, NVRTC/PTX);
Vulkan has its own device/queue ownership model (ADR-0111) and is not
affected by `ThreadCudaHandleRetirement`.

**Exit criterion.** A synthetic test that retires a thread's CUDA handles
mid-decode (simulating the thread-exit path) while a lease is outstanding
must fail closed (reject the capture/retirement race), not corrupt a replay.

**Tests.** New `WorkspaceLeaseCaptureAdmissionTest`,
`ThreadHandleRetirementReplayRaceTest`.

**Benchmark gate.** None beyond standard sweep — this is a correctness-under-
concurrency increment.

**Dependencies.** Depends on Phase 0 D8 (accepted). Depends on P5.5.
**Depends on ADR-0139** for: the exact ownership-enum value and generation/
versioning field a lease uses (P5.9 assumes *some* generation-like field
exists to compare against the coherence check's own generation, per P5.2);
and for whether lease liveness is folded into the same coherence check P5.2
wraps or exposed as a separate query `BindingTable`-equivalent callers must
remember to make — the latter is a weaker design this increment would flag
back to ADR-0139 as a risk, since a separate query is exactly the kind of
"two independent mechanisms that can drift" pattern P5.3 refuses to accept
for the scratch-arena case.

*Reconciled 2026-10-11 against ADR-0139 §5-§6:*
- **No new enum value.** D8 shipped as `BufferOwnership::WORKSPACE` plus a
  generation-counted backing lease (`memory/cuda/BackingLeases.h:61`), and
  ADR-0139 adds no `WORKSPACE_BORROWED` value. The "Model ownership" paragraph's
  `WORKSPACE_BORROWED` name above refers to this pairing, not to a separate
  enum value.
- **Generation field:** the lease generation P5.9 compares against is the
  BackingLeases per-backing generation.
- **Folded, not separate:** lease liveness is folded into the single
  `BindingTable` fingerprint compare. The weaker separate-query design is
  rejected, so the risk this increment flagged does not arise.
- **Admission:** §6's admission invariant explicitly rejects a `WORKSPACE`
  slot with an outstanding lease.

### P5.10 — git-log-grounded gate for the historical regression commits

**What changes.** No production code. A documented list, grounded by direct
`git log` lookup this session (not merely cited from ADR-0136's prose), of
the exact commits Phase 5's gates must be able to catch a repeat of:

| Commit | Date | Subject |
|---|---|---|
| `1199fded8ec84032e37028328790521012e2d9eb` | 2026-09-23 | fix(dsp): replicate native rmsnorm reduction bit-exactly in Triton emitter (ADR-0136 A.11/B.15a) |
| `c414f353103d90e4741ac58c66c4fb5db72142a2` | 2026-07-05 | fix(dsp): skip view-alias slots in post-replay fixup re-execution (ADR-0136 B.10/B.11, restored 65.39 tok/s) |
| `6c182b3c22c4593d08bcb8322a66cd07641b4ccf` | 2026-07-05 | perf(dsp): WS-N4 steady-state trims + explicit cuBLAS TF32 opt-in (SLOT_BY_SLOT ≈39.25 tok/s baseline, ADR-0136 D.4) |
| `374a69cd8d952f1ce206ea96e3ad4122a00858b5` | 2026-07-04 | fix(dsp): audit-driven merged-replay actuality + JIT-mode PEDANTIC cuBLAS (#53 both roots; ADR-0136 B.15, INT8-V2 KV placeholder dtype) |

P5.5's `DspGapCaptureExclusionContractTest` extensions (the B.3/B.5c/B.6c
synthetic reproductions) and P5.2's `DspArgTableGenerationStabilityTest`
together are designed to catch the *class* of bug each of these four commits
fixed, not merely re-run the fixed code: a live gap baked into a graph with no
refresh (B.3/B.5c/B.6c pattern, caught by P5.5); a view-alias slot re-executed
incorrectly post-replay (caught by extending P5.6's C.1 coverage to include a
view-alias case); a reduction losing bit-exactness under a refactor (caught
by P4.2's fixture); a dtype-declaration mismatch surfacing as a KV-cache
correctness bug rather than a cache-key problem (caught by P5.6's C.4 note
that the fix belongs upstream at S1, not in the cache key).

**Exit criterion.** Each of the four commits' fix, if reverted in a scratch
branch, is caught by at least one Phase 5 test within this plan — this is the
concrete form of the task's instruction to "design the gates so those exact
breaks would be caught."

**Dependencies.** Depends on P4.2, P5.2, P5.5, P5.6.

---

## Phase 6 — `ArtifactStore` + AOT

### P6.1 — Unify the three existing cache tiers behind one `ArtifactStore` abstraction

**What changes.** Three independently built caching systems are given one
common `ArtifactStore` interface, each kept as its own tier adapter rather
than merged into one physical cache (merging would break each system's
carefully chosen exclusions, see P6.3):

- **Triton** (`TritonGraphBackend_cache.cpp:112-173,249-264`): FNV-1a-64 key
  over ABI tag, `buildInfo`, `numWarps`/`numStages`/`numCTAs`/`maxNreg`/
  `fpFusion`/`disableLineInfo`, full TTIR text, target arch — **deliberately
  excludes** `startSlot`/`endSlot`/`segmentShapeKey`. Files
  `ttir_<hash>.ptx`/`.meta` (not `.tkcache` — ADR-0136 §G.3's correction).
- **Vulkan** (ADR-0115): Tier 0 = DSP plan bytes (inherited,
  `DspPlanDiskCache`), Tier 1 = `VulkanSpirvDiskCache`
  (`spv_<16hex>.spv`/`.meta`), Tier 2 = driver `VkPipelineCache` blob
  (`vkpc_<16hex>.bin`, keyed by vendorID+deviceID+driverVersion+
  pipelineCacheUUID, **never shared across devices**).
- **SDX AOT** (ADR-0109): the `sdx-cache` SDZ manifest, keyed by plan hash +
  segment index, for GraalVM native-image export.

**DSP nodes touched.** None at runtime — this is compile/cache-layer
plumbing, same as the existing three systems.

**Backends.** Triton, Vulkan, SDX AOT export path.

**Exit criterion.** `ArtifactStore` exposes one `get(key)`/`put(key, artifact)`
interface; each of the three existing systems' own key derivation and file
layout is unchanged (this is a façade, not a re-keying).

**Tests.** `VulkanDiskCacheTest` (existing, three methods per ADR-0115) stays
green unchanged; new `ArtifactStoreFacadeTest` proving each tier adapter
round-trips through the common interface without altering its underlying key.

**Benchmark gate.** Cold-cache cost for each tier, before/after the facade,
must be within noise — ADR-0136 §E Phase 6 exit criterion: "must not regress
the measured ~2 tok/s cold-cache cost."

**Dependencies.** Depends on I10 (guard-set keys — Phase 6 is where a
guard-set key disagreement would first show up as a cache *miss* rather than
merely an informational counter).

### P6.2 — Per-key compile locks, generalized from Triton's pattern

**What changes.** Triton's existing compile mutex
(`TritonTargetDispatch.cpp:742-743`) is the reference pattern; `ArtifactStore`
gains a per-key lock (not a single global lock) so Vulkan pipeline compiles
and SDX AOT manifest writes can proceed concurrently with a Triton compile
for a different key, while two threads racing to compile the *same* key block
on each other rather than double-compiling.

**DSP nodes touched.** None at runtime; compile-time concurrency only.

**Backends.** Triton, Vulkan, SDX AOT.

**Exit criterion.** A concurrent-compile stress test (N threads requesting
the same new key) produces exactly one compile and N-1 cache hits, for each
of the three tiers independently and when mixed.

**Tests.** New `ArtifactStoreConcurrentCompileTest`.

**Benchmark gate.** None beyond the existing concurrent-plan-sharing gate
(`DspConcurrentPlanSharingTest`, already part of AGENTS.md's required DSP
regression gate) — this increment must not regress that gate's pass count.

**Dependencies.** Depends on P6.1.

### P6.3 — Keying by plan hash + segment index, with Triton's exclusions preserved

**What changes.** The unifying key scheme is plan hash + segment index, per
the task's instruction — but **Triton's own cache key stays exactly as it is**
(excluding `startSlot`/`endSlot`/`segmentShapeKey` on purpose, so a Triton
kernel compiled for one shape range is reused across others with the same
TTIR). `ArtifactStore`'s plan-hash-plus-segment-index key is a **second,
coarser key used only by SDX AOT's manifest and the cross-tier facade's own
bookkeeping** — it is never substituted for Triton's finer-grained key, and
P6.1's facade must expose both without collapsing them into one.

**Exit criterion.** A test proving a plan-hash+segment-index change does
**not** invalidate a Triton cache entry whose TTIR is unchanged, and vice
versa — a TTIR change invalidates the Triton entry without necessarily
changing the plan hash (e.g., a cache-key-irrelevant recompilation flag flip).

**Tests.** New `ArtifactStoreKeyIndependenceTest`.

**Dependencies.** Depends on P6.1.

### P6.4 — Staleness rules and the ADR-0115 ABI bump

**What changes.** Vulkan's ABI literal bump (ADR-0115) and any future Triton
ABI-affecting change must invalidate `ArtifactStore` entries keyed to the old
ABI, across all three tiers simultaneously — today an ABI bump only has to be
handled by whichever single tier changed; after P6.1, a staleness rule in the
facade must broadcast the bump to every tier's key derivation so a stale
Vulkan SPIR-V blob and a stale Triton PTX blob are not treated as independent
problems requiring independent fixes.

**Exit criterion.** Bumping the ABI literal invalidates all three tiers'
relevant entries in one test run, with the ~2 tok/s cold-cache cost (P6.1's
gate) paid exactly once per ABI generation, not once per tier per generation.

**Tests.** New `ArtifactStoreAbiStalenessTest`.

**Dependencies.** Depends on P6.1, P6.3.

### P6.5 — SDZ manifest unification, respecting device-keyed Tier 2

**What changes.** SDX AOT's manifest (ADR-0109) is extended to record which
`ArtifactStore` tier each bundled artifact came from, but Vulkan's Tier 2
(`VkPipelineCache` blob) stays **device-keyed and is never bundled into a
portable SDZ artifact** — a native-image export built on one GPU's Tier 2
blob is not portable to a different GPU, and the manifest must say so
explicitly rather than silently bundling a blob that will fail validation on
a different device.

**Exit criterion.** An SDZ export built with Vulkan Tier 2 populated on
device A, loaded on device B, falls back to Tier 1 (SPIR-V, portable) and
recompiles Tier 2 locally — this is a documented, tested fallback *within the
cache system*, which AGENTS.md's no-fallback rule does not prohibit (that
rule is about execution-path fallbacks masking bugs, not about a cache tier
correctly recomputing a device-specific artifact it was never supposed to
share).

**Tests.** New `SdxManifestVulkanTierPortabilityTest`.

**Dependencies.** Depends on P6.1, ADR-0109, ADR-0115.

---

## Phase 7 — Runtime scalars + per-backend `KernelExpr` translators

Per the user's 2026-10-11 decision (ADR-0137 §7, now DECIDED), the emitter
model is one `KernelExpr` DSL definition translated by each backend into its
own target representation — never a shared interpreter class. P7.2-P7.5
below are each a **translator**, following the exact pattern Phase 3
(P3.0-P3.4) and Phase 4 (P4.1) already establish for StableHLO/Vulkan/
CPU-MLIR/NVRTC-PTX/Triton: each backend owns its own translation from
`KernelExpr` to its target form, proven correct against the one shared
reference (`SpecOpParityTest`, I12), not against each other.

### P7.1 — Vulkan push constants + Triton kernel args, unified under the ADR-0115 ABI bump

**What changes.** Vulkan push-constant layout and Triton kernel argument
layout are both runtime-scalar-passing mechanisms with the same job (get a
small number of per-replay scalars to a compiled kernel without a full
arg-table refresh); P7.1 gives them a shared scalar-descriptor type so a
`KernelSpec`'s declared scalar parameters (`ScalarParamSpec::required`, from
I1) map to push constants on Vulkan and kernel args on Triton through one
descriptor, under the ADR-0115 ABI bump versioning scheme.

**DSP nodes touched.** Islands with runtime scalar arguments (most ops with
`IArgs`/`TArgs`).

**Backends.** Vulkan, Triton.

**Exit criterion.** A scalar-parameter change (e.g., adding a new `IArgs`
default) produces the correct push-constant layout on Vulkan and the correct
kernel-arg layout on Triton from the same `ScalarParamSpec`, with no
per-backend hand-written mapping.

**Tests.** New `ScalarDescriptorCrossBackendTest`.

**Benchmark gate.** 250-token sweep — push constants/kernel args are on the
hot path for every decode step.

**Dependencies.** Depends on I1 (`ScalarParamSpec::required`), ADR-0115 (ABI
bump mechanism).

### P7.2 — MLX translator for the `KernelExpr` DSL

**What changes.** A `KernelExpr` → MLX translator (not an interpreter — see
the Phase 7 preamble), validated on macOS CI per the task's explicit
constraint ("MLX is validated on macOS CI"). This increment's scope is the
translator only; the open numerical contracts the Phase 0 batch53 handoff
flagged (`mx::fast::rms_norm`/`layer_norm` half-precision rounding, the MLX
softmax precise flag, `mx::power` vs `powf` inside tanh) are **not** resolved
by this increment — they block *validation* of the translator's output on
those specific ops, not the translator's existence.

**DSP nodes touched.** Islands admitted to MLX.

**Backends.** MLX.

**Exit criterion.** Translator compiles and runs on macOS CI; every op whose
numerical contract is still open (per the batch53 list) is explicitly marked
unverified in the test report, not silently passed.

**Tests.** New `MlxKernelExprTranslatorTest` (macOS CI only).

**Benchmark gate.** Not applicable to this ADR's CUDA-centric benchmark
scripts; MLX throughput validation is out of scope for `run-benchmark.sh`.

**Dependencies.** Depends on I4 (MLX leg). Metal/MLX Schedule wiring is
**not** a dependency of this increment — per the user's 2026-10-11 decision
(ADR-0137 §7, now DECIDED), Schedule integration moved into Phase 1, where
macOS CI already validates it. P7.2 only requires that Phase 1 wiring to have
landed; it does not re-decide or wait on Schedule-integration timing itself.

### P7.3 — OpenVINO translator for the `KernelExpr` DSL

**What changes.** A `KernelExpr` → OpenVINO translator, using the corrected
`computeIslandTopologyHash` citation (`:1131`/`:3820`, ADR-0137 §8 item 12,
replacing ADR-0135's `:1093-1160`/`:3764`) and corrected gelu/round citations
(`:1661-1662`/`:1679-1683`, replacing ADR-0135's `:1412`/`:1430-1433`).

**DSP nodes touched.** Islands admitted to OpenVINO.

**Backends.** OpenVINO, oneDNN Graph.

**Exit criterion.** Parity with existing OpenVINO eager helpers for every op
the translator claims, per skill `testing-and-review.md`'s "oneDNN, ACL,
Accelerate, cuDNN, MIOpen, MLX, NNAPI, and other in-scope backends match
native dtype, accumulation, empty, NaN/Inf, alias, and shape behavior."

**Tests.** `DspOpenVinoAccuracyTest.java:76` (existing, per ADR-0137 §5),
extended to cover translator-driven ops.

**Dependencies.** Depends on I4, I9.

### P7.4 — NNAPI translator for the `KernelExpr` DSL

**What changes.** A `KernelExpr` → NNAPI translator, at the confirmed real
path `graph/cpu/NnapiGraphBackend.{h,cpp}` — **verified here** via direct
file search this session (not merely cited from ADR-0137 §8 item 14,
independently confirmed present in this session's `canResolveSegment` grep
results above).

**DSP nodes touched.** Islands admitted to NNAPI.

**Backends.** NNAPI (Android).

**Exit criterion.** Translator-driven ops match existing NNAPI eager
coverage; device/API-gate validation (per skill `backend-coverage.md`:
"NNAPI is a separate Android graph backend with API/device/op-contract
gates") stays intact.

**Tests.** New `NnapiKernelExprTranslatorTest`.

**Dependencies.** Depends on I4.

### P7.5 — Hexagon translator for the `KernelExpr` DSL

**What changes.** A `KernelExpr` → Hexagon translator, validated on remote CI
per the task's explicit constraint. Uses the corrected `resolveKernelBuffers`
citation (`:97-142`, ADR-0137 §8 item 12, replacing ADR-0135's `:381-421`).

**DSP nodes touched.** Islands admitted to Hexagon.

**Backends.** Hexagon.

**Exit criterion.** Translator compiles and runs on remote CI; HVX relu6
NaN handling (an open item from the batch53 handoff) is explicitly marked
unverified pending that CI run, not assumed correct.

**Tests.** New `HexagonKernelExprTranslatorTest` (remote CI only).

**Dependencies.** Depends on I4.

### P7.6 — ADR-0136 §D.5 exception: Triton TTIR legitimately changes shape in Phase 7

**What changes.** No production code of its own. A documented exception:
ADR-0136 §E's Phase 7 exit criterion states D.5's byte-identical rule does
**not** apply here, because Phase 7's ABI-bump work (P7.1) legitimately
changes Triton's kernel-argument TTIR shape. The fallback bar is parity +
sweep, and — because this phase touches argument plumbing that both the
INT8-V2 KV-cache fix (ADR-0136 B.15, commit `374a69cd8d`) and the
`AttentionContract` fixes (ADR-0136 B.16/A.7) depend on — both full test
suites must be re-run in full, not sampled:
`DspSectionedAttentionTileCoverageTest` (6/6) and whatever INT8-V2 regression
suite covers B.15's fix.

**Exit criterion.** Both suites at their existing pass counts, plus a clean
250-token sweep, before P7.1 is considered complete.

**Dependencies.** Depends on P7.1. Gates P7.1's completion, not a separate
code change.

---

## Proposed edits to ADR-0135

Following the style of ADR-0136 §G and ADR-0137 §8:

1. **Point the Phase 2-7 outline bullets at this ADR.** ADR-0135's existing
   one-paragraph-per-phase outline (the text this ADR expands) should gain a
   single line under each phase: "See ADR-0138 for the numbered increment
   plan." No other text in those paragraphs needs to change — they remain
   correct as a summary.
2. **No further citation drift found in this pass.** The anchors re-verified
   directly in this session — `isGapRangeCaptureSafe`
   (`NativeDynamicShapePlan_gpubackend.cu:1693`), the generation-counter pair
   (`NativeDynamicShapePlan.h:1353-1376` and its per-segment accessors at
   `:3230-3243`), `canResolveSegment`/`canFuseSegment`
   (`GraphBackend.h:282-303`), `ThreadCudaHandleRetirement.{h,cu}`
   (`helpers/cuda/`), and `graph/cpu/NnapiGraphBackend.{h,cpp}` — all matched
   ADR-0135/0136/0137's already-corrected citations exactly. Given the
   concurrent editing elsewhere in `libnd4j/include/graph/`, this is worth
   recording explicitly: the DSP core (`NativeDynamicShapePlan*`,
   `GraphBackend.h`, `DspDiagnostics.h`) held stable through this session's
   verification pass even while other files in the same directory tree were
   under active edit by other agents.
3. **New finding: no segmentation-dump facility exists.** ADR-0135's Phase 2
   outline already states the qwen/gemma/lfm2-extract identical-segmentation
   gate as a requirement; it does not say whether the dump mechanism that
   gate needs already exists. This session confirmed it does not
   (`dumpToFile`/`segmentationHash`/`dumpSegmentation`/`dumpSegments`: zero
   matches in `libnd4j/include/graph`). ADR-0135 should note this as a
   prerequisite build item, which this ADR's P2.4 now designs.
4. **`DspDiagnostics.h` has grown past AGENTS.md's documented 16 categories.**
   The live header defines 20 bits (`DSP_DIAG_SEGMENT_BUCKETS`,
   `DSP_DIAG_TRANSFER`, `DSP_DIAG_EMULATED_REPLAY`, `DSP_DIAG_LIFECYCLE`,
   `DSP_DIAG_COLORING`, plus the existing 16 and the non-ring
   `DSP_DIAG_TENSOR_SNAPSHOT` artifact bit). This is not a contradiction
   requiring a fix — AGENTS.md's list is descriptive, not a hard cap, and "no
   new categories allowed" in this ADR's own P2.4 design was honored by
   reusing `DSP_DIAG_SEGMENT`/`DSP_DIAG_SEGMENT_BUCKETS` rather than adding a
   21st. Still, AGENTS.md's DSP Development Rules category list should be
   refreshed to match the live header so a future reader does not assume
   `DSP_DIAG_SEGMENT_BUCKETS`/`LIFECYCLE`/`COLORING` do not exist.
5. **Confirm the `TestDspConfigurationMatrix` correction stands.** This ADR's
   "How to read this document" section restates the coordinator's correction
   (CPU: 8 run/4 pass/4 GPU-only skipped by design; CUDA 8/8 pending as a
   Phase 0 gate) so every reader of ADR-0138 alone, without the ADR-0135/0137
   edit history, gets the current state. No further ADR-0135 edit is needed
   beyond what the coordinator already applied around line 779.
6. **Note the ADR-0139 split in ADR-0135's Phase 5 outline paragraph.**
   ADR-0135's existing Phase 5 (R1/R2 consolidation) prose should gain a
   pointer to the sibling [ADR-0139 "Unified Plan Lifecycle and Array
   Management Across Lowering
   Backends"](0139%20-%20Unified%20Plan%20Lifecycle%20and%20Array%20Management%20Across%20Lowering%20Backends.md)
   as the owner of the lifecycle/ownership/`BindingTable` model, with this
   ADR's Phase 5 (P5.1-P5.10) as the owner of the migration increments onto
   that model — mirroring the split this ADR's own Phase 5 preamble
   describes, so a reader starting from ADR-0135 is routed to both documents
   rather than finding the model only in whichever one they happen to open
   first.

## Open questions for the user

ADR-0137 §7 decisions 2, 3, and 4 (LegalizationTable generation timing,
emitter model, Metal/MLX Schedule timing) were resolved by the user on
2026-10-11 and are no longer open; this ADR has been revised throughout to
match (build-time `LegalizationTable` generation in P2.1; per-backend
`KernelExpr` translators in Phase 3/4/7; Metal/MLX Schedule wiring moved into
Phase 1). ADR-0137 §7 decision 1 (RecipeSpec epilogue cross-reference by
`descriptorHash`) was also resolved as recommended and is reflected in P2.1's
closing summary. The first two items the draft raised were resolved by the coordinator on
2026-10-11, from standing user directives ("finish the bug fixes so we have a
consistent baseline"; "fix ALL errors — no exceptions"). The user may override
either one.

1. **`CUDA_GRAPHS` baseline — RESOLVED: establish it in Phase 0, not Phase 5.**
   A baseline has to exist before any change it is meant to judge. It is
   recorded as part of the Phase 0 exit benchmark sweep, using the AGENTS.md
   minimum CUDA sweep (`SLOT_BY_SLOT`/`OPTIMAL`/`TRITON`/`CUDA_GRAPHS`, 250
   tokens, clocks pinned, `--op-timing`). P5.5/P5.7/P5.10 then gate against
   that dated number.
2. **ADR-0136 §B.17 — RESOLVED: treat it as a Phase 0 item.** B.17 is the
   SmolDocling `OPTIMAL` result of 42-44 tok/s against the 64-65 band. The
   first step is the ADR-0136 §D.6 step-0 re-measure, with clocks pinned.
   - If the re-measure confirms the regression, it is root-caused and fixed
     before Phase 1 lands. Otherwise every later benchmark gate inherits an
     unexplained baseline, and Phase 3/4 changes could be blamed for it.
   - If the re-measure lands inside the band, B.17 is closed as a measurement
     artifact, and the dated result is recorded in ADR-0136 §B.
3. **ADR-0139 reconciliation (coordinator action, not a user question).** Phase 5 above is written against "the
   ADR-0139 model" by name, with every point of specific dependency flagged
   under an explicit "Depends on ADR-0139" line (P5.1, P5.2, P5.4, P5.9, and
   the structural constraint in P5.3 that binds regardless of ADR-0139's
   choices). Once ADR-0139 lands, those flagged lines need a reconciliation
   pass against its actual lifecycle-state names, ownership-enum values, and
   `BindingTable` interface shape — this ADR does not attempt to predict
   ADR-0139's answers.

---

File written: `/home/agibsonccc/Documents/GitHub/deeplearning4j/ADRs/0138 - Lowering Phases 2-7 Increment Plan.md`
