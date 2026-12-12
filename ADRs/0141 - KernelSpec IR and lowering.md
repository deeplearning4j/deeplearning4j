# ADR 0141: KernelSpec: the op IR, lowering and admission

## Status

Mixed; each area below states its own. The model is in force: ADR-0184 (rows compose primitives, delegation is an
op list) was accepted by user ruling on 2026-11-18, and the elementwise slice of the meta emitter is built. The
staged lowering pipeline is still a design.

This ADR states the model, how it is implemented and the main decision of each area. It deliberately holds no
rule-by-rule detail. The detail is in the developer reference,
[`docs/kernelspec/`](../docs/kernelspec/README.md). Consolidated 2026-12-11 from 34 former ADRs; the originals are
in git history (`git show "aafc8b26e8:ADRs/<original file name>"`).

## Context

Each compiled backend owned its own op table, its own per-op emitter and its own plan logic. Elementwise math was
implemented about nine times and `canFuseSegment` twelve times, so a fix in one backend drifted from the others.
Delegation lanes admitted ops member by member and ran native regions inside their segments. Rows were dispatched
through 47 op-shaped describers, and the coverage census counted native execution as admitted.

## Decision: the model

KernelSpec is the one description of what every op computes. A lowering backend turns that description into code
for one target.

1. **One op table.** Every op is a KernelSpec row. No backend file holds a table or a switch keyed by op name,
   descriptor hash or legacy tuple (ADR-0141 §1).
2. **A row is a composition over primitives.** The primitives are scalar `ExprOp` tokens, tensor tokens (`MAP`,
   `REDUCE`, `CONTRACT`, `LAYOUT`, data movement, `FILL`/`IOTA`/`RNG`) and RowGraph nodes. A row carries no op
   identity a lane can branch on. A missing capability is added as a primitive, never as an op-shaped special
   case (ADR-0141 §3, ADR-0184 decision 3).
3. **One dispatcher, and lanes only lower.** One dispatcher picks a row's program and its template (ADR-0137
   Decision addendum). A lowering lane supplies its token tables, its capabilities and limits, and its runtime
   mechanics, and it implements every primitive (ADR-0141 §1 and §4, ADR-0184 decision 4). Lowering owns backend
   detail (vendor fusion, dispatch variants, devices, placement, streams) and adds no op semantics (ADR-0184
   decision 2).
4. **Device limits are legalized in lowering.** A device or vendor limit is never declined at admission, and a
   narrowed type is a defect (user ruling 2026-11-19).
5. **Admission equals build.** Admission is derived from the definitions and is binary. Admission and emission
   read the same lane tables, so a refusal after admission is an admission defect, never a fallback (ADR-0141,
   ADR-0201).
6. **A delegation backend is the vendor's op list** plus automatic translation. It does not compose rows, supply
   native regions or expand primitives (ADR-0184 decision 1).
7. **Native is the oracle.** Each lane matches the native op bit for bit, fold order included. A small ULP
   tolerance applies only to named cases declared centrally, such as a transcendental leaf with no correctly
   rounded implementation. A vendor's distance from native is held to a declared bound and is never a decline
   (ADR-0184 decisions 1 and 5; ADR 0179).

Everything specific to one backend is in that backend's ADR: 0071 Triton, 0175 NVRTC and PTX, 0110 Vulkan,
0160 Level Zero, 0185 MLX, 0085 CPU MLIR, 0072 TPU, 0098 OpenVINO, 0088 Hexagon, 0159 delegation backends.

## How it is implemented

Paths are relative to `libnd4j/include/graph/`, except the ledger script and the tests in the last two rows.

| Piece | What it is | Where |
|---|---|---|
| Op table | One row per op: identity keys, dtype contract, emission program | `kernelspec/KernelSpec.h`, `kernelspec/impl/KernelSpecOpTable.cpp` and the per-batch registration files |
| Scalar tier | `ExprGraph` over `ExprOp`; one walk (`kernelspec::emitExpr`) and one admission (`admitKernelExpr`) | `kernelspec/KernelExpr.h`, `kernelspec/KernelExprEmitter.h` |
| Tensor tier | One template per tensor token, written against kernel tokens; no backend writes its own | `kernelspec/KernelTemplates.h`, `MapTemplates.h`, `NormStageTemplates.h` |
| Composition | RowGraph: nodes call other rows in native's own step order, with loops and multi-result nodes | `kernelspec/RowGraph.h` |
| Dispatcher | The only code that reads a row's category to pick its program and template | `kernelspec/RowDispatch.h`, `kernelspec/impl/RowDispatchSelect.cpp` |
| Lane tables | Per lane, every token is EMIT, EXPAND or REJECT; sealing fails while a token is unassigned | Each backend's lane files (see the backend ADRs) |
| Device limits | What a device lacks and which exact conversion the lowering applies | `kernelspec/DeviceProfile.h`, `DeviceTypeLegalization.h`, `SoftFloat64.h` |
| Typed outcomes | `RouteVerdict`: outcome, cause and primitive as data, never parsed prose | `kernelspec/RouteVerdict.h` |
| Numeric bounds | The declared tolerances, per function, contraction and fold | `kernelspec/TranscendentalUlpBounds.h`, `ContractionUlpBounds.h`, `FoldUlpBounds.h` |
| Artifacts | One disk store and one generic backend interface for every compiled engine | `KernelArtifactStore.h`, `GraphBackend.h` |
| Coverage | The only source of admission verdicts, plus a diffable ledger | `dispatch/impl/KernelLaneCoverage.cpp`, `tools/agent-workflow/coverage_ledger.py` |
| Gates | Catalog consistency (including the source scan for op-keyed tables in backends) and row parity against native | `KernelSpecCatalogConsistencyTest`, `KernelSpecLaneRowParityTest` in `platform-tests` |

## The areas

### 1. Op table, tokens and the meta emitter

Former ADRs: 0141, 0113, 0116. Detail: [01-meta-emitter.md](../docs/kernelspec/01-meta-emitter.md).

Three things exist exactly once: the op table, the meta emitter (the only interpreter of op programs) and the plan
layer. Tokens come in three tiers. Scalar tokens are the expression DSL of ADR-0116. Tensor tokens are the op
program nodes, which a graph-API backend consumes directly. Kernel tokens (iteration space, view-safe offsets,
masked load and store, loops, block reductions) are what kernel-generating backends consume; each tensor token has
exactly one template written against them. A lane's value type decides how a template materialises: a block tile
(Triton), a per-invocation scalar (Vulkan, NVRTC, PTX, CPU MLIR) or a whole tensor node (graph lanes).

Legality of an op on a lane is its program, expanded to the level the lane declares, checked against the lane
table and the lane's dtype and capability predicates. "Can compile" is legality; "should compile" is a separate
per-lane scope policy. Accumulation order is part of a reduction's definition, so ordered-reduction correctness
holds on every lane that emits the token. Migration ran by token family, M0 to M6: one op table, the scalar tier,
`MAP`, `REDUCE` and normalization, `CONTRACT`, data movement and constants, then composites and attention.

ADR-0113 (single-source op definition: author an op once and generate the cross-product) is the wider proposal
this grew from. It changes only the authoring surface and removes no backend or hand-optimized kernel.

State: the elementwise slice is built on one walk and one admission with a sealed table per backend. Triton was
bit-exact with native CUDA on 176 of 176 cases on 2026-10-15; StableHLO and Vulkan run lanes on the same walk.
Central vendor routing is in source but not qualified. ADR-0113 is proposed and records no implemented layer.

### 2. Rows, RowGraph and the primitive set

Former ADRs: 0184, 0200, 0205, 0204, 0150, 0169, 0170, 0161, 0162, 0156, 0187, 0148, 0143, 0146.
Detail: [02-rows-and-primitives.md](../docs/kernelspec/02-rows-and-primitives.md).

ADR-0184 is the ruling behind points 2 to 7 of the model. Its six decisions: delegation is an op list; lowering
owns backend detail; rows compose primitives; every lowering lane implements every primitive, so a lane that
rejects one is an open gap and not a steady state; parity is bit-exact; coverage counts only what a lane executes.

RowGraph (ADR-0156) is the composition layer. A composite row is a graph whose nodes call other rows by name in
native's own step order, so each lane gets the composite from one generic materializer and nobody transcribes it
by hand. Backward rows are derived from per-primitive adjoints. ADR-0200 proposes finishing this: RowGraph as the
universal composition IR, the 49 row program kinds reduced to core primitives, one author each for types,
admission and lane tests, and no software emulation inside delegation lanes.

Four families still run stage hooks as interim exceptions (`RECURRENT_SCAN`, `DENSE_RECURRENCE`, `LINALG`, `CTC`).
None may be added; each is deleted when its building blocks land (a loop node, a store at a computed index, a
keyed fold, a data-dependent trip count).

The other former ADRs in this area each state one family or one piece of shared machinery: typed row signatures
and value-typed template IR (0161), one stage-geometry computation parameterized by each lane's limits (0162),
dense linear algebra as central carried programs (0187), one recurrence contract for `gru`, `lstmLayer` and `sru`
(0148), rows for every declarable op with derived backprop rows (0169), slice stores inside loops (0205), keyed
folds (0204), and the `REMAINDER`, `ROTL` and `ROTR` scalar tokens (0143).

State: ADR-0184 is accepted. Recorded as landed: the lowering-only seal, removal of the pre-call vendor domain
scans, stage-loop lowering, the ORDER loop program, multi-result nodes, and whole-tensor attention composition on
MLX, StableHLO and the reference lane. ADR-0200 and ADR-0205 are design only. ADR-0169 has phase R0 landed with
row batches in progress. ADR-0161 and ADR-0156 are partially implemented.

### 3. The lowering pipeline and the plan lifecycle

Former ADRs: 0135, 0137, 0138, 0139. Detail: [03-lowering-pipeline.md](../docs/kernelspec/03-lowering-pipeline.md).

DSP is a tiered JIT and lowering is a retargetable compiler. Slot-by-slot execution is the interpreter and the
semantic oracle, warmup is the profiling tier, and freeze, resegmentation and segment sealing are the optimizing
tier. Lowering has seven stages: S0 segment snapshot, S1 semantics, S2 schedule, S3 emission and S4 target
compile, then at run time R1 bind and R2 capture and replay. DSP hands lowering descriptions, never pointers.
Shared stages own semantics, legalization, binding and artifacts; a target supplies data and its translator.

The plan lifecycle keeps the existing phase machine (`GraphNodePhase`: BUILDING, SEALED, FAILED). Capture and
replay become capabilities a backend declares (a replay class and a drift-recovery class) and the machine reads,
instead of a mechanism each backend re-implements. A backend may report a bad graph only before work starts; a
later failure is final.

ADR-0141 supersedes the parts of ADR-0137 and ADR-0138 that had each backend own a translator.

State: design only. The snapshot, the mid-level IR, the pass manager and the build-time legalization table are
unbuilt. The lifecycle types (`GraphNodePhase`, `PlanLifecycle`, `SegmentPhase`, `SlotPhase`) are implemented;
the drift-recovery and buffer-residency classes are not.

### 4. Admission

Former ADR: 0201. Detail: [04-admission.md](../docs/kernelspec/04-admission.md).

Admission has two outcomes, `ADMIT` and `NOT_ADMITTED`. A compiler lane admits a row when native `DECLARE_TYPES`
accepts the dtypes, the lane supports the row's primitives at the row's types, and the hard runtime invariants
hold. A delegation backend admits when `DECLARE_TYPES` accepts the dtypes and its canonical matcher matches the
call. Anything else is `NOT_ADMITTED`, and the resolver routes the call to the next backend or runs native; that
routing is resolution, never a silent fallback after a crash. Every admitted cell must reach native parity within
the declared bounds, and a wrong result is fixed in lowering, never with a decline gate. The supply verdicts and
the emission probe as a runtime gate are retired.

State: proposed (2026-11-27). The source records one sub-decision and several probe deletions as done, and does
not state the status of the rest.

### 5. Kernel selection, routing and dispatch

Former ADRs: 0168, 0167, 0163, 0189, 0142, 0058, 0055, 0059.
Detail: [05-kernel-selection.md](../docs/kernelspec/05-kernel-selection.md).

An op can run as the native kernel, as a lane's translated primitive program, through a mapped vendor API or
through a delegated vendor ABI. Three levels choose among these: eager helper dispatch, the DSP graph lane per
segment, and in-lane realization. ADR-0168 puts them on one centrally owned dispatch graph whose nodes are
dispatch cells and whose edges are routes carrying a typed verdict, so no consumer parses a message to learn why
a route was refused.

Around it: a per-op routing policy registry (0167), a runtime switch per helper engine so one vendor can be
turned off without a rebuild (0163), a process-wide device-profile override that only removes capabilities so a
capable host can exercise the legalization paths (0189), and the CPU profitability floor with a ranking hook
(0142). ADR-0055, 0058 and 0059 are the older kernel-selection, kernel-manager and multi-backend designs.

State: ADR-0168 is accepted with Phase 0 landed and Phase 1 in progress. ADR-0163 is implemented for the eager
path. ADR-0167 is in source and not yet built or run. ADR-0142 stage 1 is implemented and behaviour-identical;
stage 2 is not authorized. ADR-0189 is proposed.

### 6. Compiled artifacts and runtime shape tables

Former ADRs: 0191, 0194. Detail: [06-artifacts-and-shape-tables.md](../docs/kernelspec/06-artifacts-and-shape-tables.md).

No emitter framework keeps its own caching machinery. An engine implements compile, load, unload and launch,
optionally replay recording, its identity function and its on-disk layout. Everything else exists once: the disk
store, the residency LRU, the compile pool, the segment key, the compiled-segment cache and the compile audit.
Compilation is only ever cached, and a test evicts only the kernel under test.

ADR-0194 removes sizes from emitted code. No extent, stride, offset, row count or element count, nor a value
derived from one, is a constant of emitted text; compiled kernels read them at run time from one shared shape
table. Structural values (rank, axes, permutations, dtypes) stay constants. One kernel then serves every size,
and a baked threshold can no longer disagree with the live extent.

State: ADR-0191 is accepted and in progress (phase 1, the NVRTC/PTX and Level Zero disk tiers and the bundles are
implemented). ADR-0194 is proposed; the source does not state which phases have landed.

### 7. Coverage reporting

Former ADRs: 0151, 0202. Detail: [07-coverage.md](../docs/kernelspec/07-coverage.md).

Coverage answers three separate questions: whether a lane admits a cell, whether it executed it, and whether a
test exercised it. `KernelLaneCoverage.cpp` stays the only source of admission verdicts, and reported coverage is
never an admission verdict. ADR-0151 adds a catalog report, a diffable ledger, an execution ledger and a gate
workflow. ADR-0202 addresses cost: a whole-catalog run takes 10 to 60 minutes or more per backend, so the
emission probe is retired lane by lane, callers get scoped entry points, and one read-only catalog report is
shared per test batch.

State: ADR-0151 is accepted; the report, the ledger and the workflow are in source, and the execution ledger
awaits runtime validation. ADR-0202 is proposed with only the shared batch report implemented.

## Rejected alternatives

- One shared interpreter class that every backend calls. Emission stays one definition with a lane table per
  backend.
- Unifying only the op math (ADR-0116 alone). It leaves admission, binding, caching and replay duplicated.
- A runtime native fallback when admission and build disagree. The disagreement is a defect to fix.
- A flag-gated dual path as a rollback mechanism. Rollback is reverting the increment.

## Code citations

Source code cites the former ADRs by number and anchor, for example `ADR-0184 decision 5` or `ADR-0141 M3`. The
headings that carry those anchors are in the developer reference, and
[its index](../docs/kernelspec/README.md#legacy-anchor-index) lists every cited anchor with its file and heading.
