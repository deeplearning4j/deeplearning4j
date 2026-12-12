# KernelSpec developer reference: Coverage reporting

This file is detail for [ADR 0141](../../ADRs/0141%20-%20KernelSpec%20IR%20and%20lowering.md). The ADR states
the model and the main decisions. This file holds the rules, contracts, named types, per-case decisions,
implementation state and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code
cites those ADRs by number and anchor (`ADR-0184 decision 5`); a heading here carries the anchor text
literally, and the [index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git
history: `git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0151 | Op and backend coverage reporting | Accepted. |
| ADR-0202 | Fast Scoped Kernel Emitter Coverage and Catalog Telemetry | Proposed (2026-11-27). |

## Op and backend coverage reporting (ADR-0151)

**Former status:** Accepted. Sections 1, 2 and 4 are in source and run on every KernelSpec gate run and test stage. Section 3 is a native execution ledger. Extends ADR-0141 (One Meta Emitter).

Whether an op ran on a lane, in which dtype, and whether a test exercised it was answered by grepping logs. The registry (`KernelLaneCoverage.cpp`) gives the per-artifact verdict, but there are no side-by-side censuses, no split of admitted from executed (the export always says `executed:false`), and no queryable or gateable form. The decision adds a catalog report, a diffable ledger, an execution ledger, a gate workflow and a declared join. `KernelLaneCoverage.cpp` stays the only source of admission verdicts. Reported coverage is not an admission verdict.

### 1. The catalog report, written before any assertion

- `KernelSpecCatalogConsistencyTest` writes the report to `-Dnd4j.kernelspec.reportFile` (`ND4JSystemProperties.KERNELSPEC_REPORT_FILE`) before asserting, so a failing artifact still leaves a complete report.
- `kernelSpecsMatchOpTable` gates on the cross-check issue count. `laneCoverageTablesBuild` gates on `COVERAGE_ERROR`/`REFERENCE_ERROR` alone, so the issue count never masks them.
- No coverage fact is recomputed in Java or Python.

### 2. coverage_ledger.py: a diffable ledger

- `tools/agent-workflow/coverage_ledger.py` (stdlib only) appends one JSON line per report to `.kompile/coverage/ledger.jsonl` and rewrites `latest-<backend>.md` with deltas. `COVERAGE_ERROR`/`REFERENCE_ERROR` is recorded as an error state, never as zero.
- Commands: `record`, `grad`, `tests`, `show`, `diff`. It is a history and delta tool only. It does not join CUDA and Vulkan into one parity check or assign severities.

### Execution ledger (ADR-0151 section 3)

- When `ND4J_COVERAGE_DIR` is set, the native runtime records each lane execution keyed as the census keys cells: engine, identity key, dtype name, mode `EMIT`/`SUPPLY`/`NATIVE`, executed and failed counts, failure reason. Native op execution is lane `native`. Recording is off by default and costs nothing when off.
- A ledger write failure while recording is enabled fails the test. It is never swallowed.
- `DeclarableOp::execute()` records a thrown exception as failed and rethrows it. `OpCoveragePrepGuard` records failures in pre-execute shape inference on every exit path, including `REQUIRE_OK` returns.
- Legacy ops reached through the NativeOps `exec*` entry points are recorded by `OpCoverageLedgerBridge` (`nd4j-api`) from `lastErrorCode()`/`lastErrorMessage()`. Each executioner's `Op.Type` switch dispatches to one native entry point or throws `IllegalStateException`, so no cell is invented and no op falls through silently.
- Compiled segments are recorded by `recordSegmentLedgerCells()`/`resolveLedgerLane()` in `NativeDynamicShapePlan.cpp`. `SLOT_BY_SLOT` segments are skipped to avoid double counting. Mode comes from `CompilationAuditEntry::isNativeHandled`, never from `nativeSlotRegionRejection()`, which mislabeled genuine Triton, NVRTC, PTX, Vulkan and CPU-MLIR emits as `SUPPLY`.

### 4. Workflow

- `tools/agent-workflow/kernelspec_gate.sh` runs `KernelSpecCatalogConsistencyTest#kernelSpecsMatchOpTable+laneCoverageTablesBuild`, then `coverage_ledger.py record`, on success and failure alike, preserving the gate's exit status. A recorder failure never changes it.
- `run_test_batch.sh` runs `coverage_ledger.py tests` on each correctness and benchmark stage after the gate.

### 4. Typed admission and production observations (2026-10-26)

- The static walk reports `CENTRAL_TYPED_ADMISSION`, never `EMIT`. `typedProbeVerified` is an admission walk, not compiler evidence. An unresolved sample stays `DEVICE_BUILD_UNVERIFIED`.
- Phases are independent: `GENERATED`, `COMPILED`, `EXECUTED`, `CACHE_REUSED`. `COMPILED` and `EXECUTED` need a nonempty artifact identity and are recorded only after success. `logGenerated` records GENERATED only.
- A row-wide observation never attests to all its aliases or dtypes. The native denominator does not shrink, and native SUPPLY never adds an emitted identity.
- Source generation is not linking, compilation, execution, parity or performance.

### Shared family producing schedules and live scalar identity

- `compilationSlotDescriptor` canonicalizes only centrally decoded live seed and offset IArgs. Immutable stop policy stays part of compilation identity. Only generator content dereferences a real generator.
- LOSS_REDUCTION, TOKEN_FILTER, TOKEN_SAMPLER and ATTENTION_BP have producing family hooks. A scalar-value/address-index lane supplies only exact representation bridges, never family equations.

### 5. Primitives view (2026-11-09 addendum)

- Coverage keyed by primitive, one level below op identity, shows whether a primitive such as `LGAMMA` is realized on a lane and exercised by a test. It changes no measure above.
- `kernelSpecPrimitiveDeclarationReport()` marks each of 79 `ExprOp` and 21 `TensorOp` primitives per lane as `TRANSLATED`, `COMPOSED` or `NOT_TRANSLATED`. `KernelPrimitiveConformanceTest` gives the only lane execution evidence, on CPU-MLIR, MLX, OpenVino, oneDNN-Graph and Triton.
- States: `LANE_VERIFIED`, `LANE_DEFECT`, `DECLARED_UNEXECUTED` (the default), `REJECTED`, `NOT_RUN`, `UNAVAILABLE`. Declaration is never execution, and missing evidence is neither a pass nor a fail.

### 6. Checked-in row coverage matrix (2026-11-13 addendum)

- `tools/agent-workflow/coverage_matrix.py` renders `libnd4j/KERNELSPEC_COVERAGE.md`. `check` exits non-zero on drift. The gate regenerates the file rather than failing, because sessions share one working tree.
- Lanes this host cannot build publish SDK-free `COVERAGE_CHECKABLE_*` lines, not `COVERAGE` lines, so cell readers never execute them. The file is evidence of admission, not of execution.

#### Admitted set (2026-11-19 addendum)

- `ADMIT = {CENTRAL_TYPED_ADMISSION, EMIT}`, defined once in `tools/agent-workflow/coverage_tables.py`. A test fails on a second assignment. Supply is never admission, on any lane.
- Never admitted: `SUPPLY`, `NATIVE_DEFERRED`, `DEVICE_BUILD_UNVERIFIED`, `DECLINE`. `NATIVE_SUPPLY` is a route class, never a verdict.
- `rowparity_delta.py` selects `SERVED = ADMIT | {SUPPLY}`. Headline effect (2026-11-19 recompute): nd4j-native `onednn_graph` `rows_any` falls from 643 to 116.

### 7. Coverage is the declared join (ADR-0151 §7)

Coverage is computed from source declarations, with no artifact loaded. A backend covers a row when an implementation exists there, or a delegation mapping translates it, for a dtype the native descriptor lists (ADR-0168 section 8).

- **Row side:** the `ProgramPrimitives.h` entry for the row's `RowProgramKind`, its expression ops and its folded reduce kinds.
- **Lane side:** a primitive counts only when `PRIMITIVE_DECL` is TRANSLATED or COMPOSED. A lane that hands a monoid back to native does not implement it.
- **Delegation side:** a `ProgramApiMapping` covers a row when it names the row's region key and the row's types fall within `computeTypes`/`storageTypes`. Reading it never needs the vendor library.
- **Data types:** the native descriptor is the only row dtype list. Vendor lists are never refusals.
- Run-time facts are named conditions, never per-row exceptions: device profile, routing policy (ADR-0167), approximate-transcendental permission, host ISA, FMA contraction, OpenVINO's element-count folds.
- The census is the cross-check. The gate fails on any disagreement outside a closed set of named conditions and declaration gaps.

**Status (2026-11-14):** The lane half agreed with `PRIMITIVE_DECL` on 551 of 606 cells for CPU build b69. The program-primitive table declares 18 of 47 program kinds, TensorOp columns only, and no admission template reads it. Delegation reads 1474 mappings across 13 backends, none unresolved, but only 18 kinds have a central region projection. No `KERNELSPEC_ROW_FACTS.<chip>.txt` exists yet.

**Implementation state:** Sections 1, 2 and 4 are in source. The execution ledger is in source, with runtime validation pending. The declared join is partially implemented: the row half and the facts files are not.

**Open work:** Declare the expression-op and monoid columns and the undeclared program kinds. Make admission templates read the table. Create facts files for cpu, cuda, tpu and vulkan. Report reduce kinds in lane reporting.

**Rejected alternatives:** A cross-artifact CUDA/Vulkan parity engine in the ledger. Failing the matrix gate instead of regenerating it. Using `nativeSlotRegionRejection()` as the mode source. Counting native `SUPPLY` as admitted.

### Coverage and correctness vocabulary (ADR-0151 section 8)

Coverage is counted from source declarations only: C1 the op has a row; C2 every primitive of the
row's closure is TRANSLATED or COMPOSED on lane B; C3 a `ProgramApiMapping` of vendor V names the
row's region key. Correctness: K1 native op correctness; K2 row equivalence to its native op; K3
primitive correctness on B; K4 row correctness on B, derived and never run; K5 cross-backend
agreement, a spot check of K4. Coverage and correctness are never one number; a K5 disagreement is
a hole in K1, K2 or K3.

Data types are not a coverage dimension: a lane lacking a dtype widens or casts; that is never a
decline.

Supersedes: the section 7 qualifier "for at least one descriptor dtype combination" on IMPLEMENTED.

**Open work:** C2 still reads `KERNELSPEC_ROW_FACTS.<chip>.txt`, which a native run generates; it
becomes source-only once the program-primitive table declares every program kind.

### Decode-critical op set (ADR-0151 section 9)

`DecodeCriticalOps.{h,cpp}` is one compiled-in table, in C++ because the native library cannot read
repository files at run time. Evidence is `MEASURED` (in a decode op-timing export), `DERIVED` (in
every decoder-only builder's default decode graph) or `CONDITIONAL` (narrower; the condition is the
first words of its evidence text). Members: 31 MEASURED, 5 DERIVED, 26 CONDITIONAL, 62 in all. Each
member resolves to `ROW`, `NO_ROW` or `ALIAS`; `ALIAS` is a table defect that fails the
platform-tests entry point. `NO_ROW` is an open gap, never a design choice (`reason=NO_KERNELSPEC_ROW`),
and no op trait turns it into a classification.

Statements read "X of Y decode-critical rows are IMPLEMENTED on lane B". `admitted` is
`CENTRAL_TYPED_ADMISSION` alone; `supplied` is never added to it. `KernelSpecRowRegistryTest#printDecodeCriticalCoverage`
fails on an unsound table, never on coverage.

**Open work:** `autoregressive_decode` stays deferred until the building blocks it needs (RowGraph
`LOOP`, a data-dependent trip count, a store at a computed index, a nested-plan call) exist.

**Rejected alternatives:** `OP_TRAIT_NATIVE_HOST_LOOP` as a loop discriminator or an exemption.

## Fast Scoped Kernel Emitter Coverage and Catalog Telemetry (ADR-0202)

**Former status:** Proposed. Companion to ADR-0200 and ADR-0201; follows ADR-0195.

Whole-catalog KernelSpec coverage runs take 10 to 60+ minutes per backend, past the 3600 s Surefire kill timeout.
Six causes compound: a live `EmissionProbe` inside `admitSlot`, a serial sweep in `KernelLaneCoverage.cpp`, undersized
probe caches, a monolithic `kernelSpecCatalogReport()` with 11 serial sections, a fresh JVM per test stage, and no
timing telemetry. The decision is to retire `probeEmission` lane by lane, add scoped entry points, time each section
without changing report bytes, and share one read-only catalog report per test batch.

### Decision 1: Retire `probeEmission` lane by lane

- A lane's `probeEmission` is deleted once that lane reaches `EMISSION_DEFECT == 0`, not after all lanes do.
- `crossCheckProbeCoverage()` (`KernelSpecConsistency.cpp:2348`) accepts retired lanes instead of `PROBE_COVERAGE_GAP`.
- Order by measured payoff: OpenVINO (`OpenVinoKernelExprLane.cpp:10378`), Triton, CPU-MLIR and Hexagon, Vulkan and
  Level Zero SPIR-V, then the rest.
- After all lanes retire, ADR-0201 `DHW-1` deletes `EmissionProbe.h` and `probeRowEmission`.

### Decision 2: Scoped entry points replace the monolith (ADR-0202 Decision 2)

`kernelSpecCatalogReport()` must remain for the full gate (`kernelspec_gate.sh`, `KernelSpecCatalogConsistencyTest`)
and coverage ledger recording. Callers that need only coverage, runtime agreement, or one lane or row must not trigger
unrelated sections, especially `formatKernelReferenceLaneReport()`. Seven scoped entry points already exist, for example
`kernelSpecRowCoverageCensusReport(rows)`.

Two native entry points are missing, in `libnd4j/include/dsp/NativeOpsDsp.h` and
`libnd4j/include/legacy/impl/NativeOps_dsp_shared.cpp`:

- `kernelSpecLaneCoverageCensusReport(const char* enginesCsv, const char* rowsCsv)` returns the JSON census, filtered by
  engines and rows (empty means all). It runs no reference lane, checkable lanes, identity sweeps or semantics probes.
- `kernelSpecRuntimeAgreementReport(const char* enginesCsv)` runs only the coverage sweep for the named engines and emits
  `COVERAGE_LANE_TOTALS`, `COVERAGE_RUNTIME_AGREEMENT` and `COVERAGE_RUNTIME_DISAGREEMENT`.

`KernelSpecContract.java` gains `laneCoverageCells(String engine)` and `laneRowCoverageCells(String engine, String... rows)`.
`allCoverageCells()` is deprecated for non-catalog tests. `laneCoverageCells("openvino")` must never trigger Triton,
CPU-MLIR, Hexagon, MLX or oneDNN sweeps.

### Decision 3: Migrate the 47 whole-catalog callers to scoped queries

The 47 `platform-tests` files that call `kernelSpecCatalogReport()`, `kernelSpecCoverageCensusReport()` or
`allCoverageCells()` move by bucket:

| Bucket | Migration |
|---|---|
| A. Few-op checks | `kernelSpecRowCoverageCensusReport(rows)` or `laneRowCoverageCells` |
| B. Single-lane checks | `laneCoverageCells(engine)` or `laneRowCoverageCells(engine, rows)` |
| C. Runtime agreement or one section | `kernelSpecRuntimeAgreementReport(...)` or `kernelSpecCatalogSectionReport(section)` |
| D. True whole-catalog gates | Stay whole-catalog; share one cached report per JVM (Decision 6) |

### Decision 4: Section timing that keeps reports deterministic (ADR-0202 Decision 4)

- The convention is `REPORT_SECTION_MS <report> <section> <ms>`, from
  `libnd4j/include/graph/reference/KernelPrimitiveConformance.cpp:139-149`, using `steady_clock` only and no device sync.
- The text returned by `kernelSpecCatalogReport()` must contain no millisecond values;
  `KernelSpecCatalogConsistencyTest` and `DeviceTypeLegalizationTest` compare it byte for byte.
- Timing goes through `DSP_DIAG(COMPILE, ...)`, and through `fprintf(stderr, ...)` when
  `Environment::getInstance().isVerbose()` is true, flushed before any timeout.
- Marks cover the 11 sections of `runKernelSpecCatalogCheck()` (`NativeOps_dsp_shared.cpp:486-604`), and each lane and
  phase in the coverage collectors.

### Decision 5: Non-probe waste in key discovery and reference replay

#### Key discovery (ADR-0202 CWU-1.2)

`coverageKeysOf()` (`KernelLaneCoverage.cpp:2001-2229`) emitted 40,000+ `Error at cast.cpp:127` lines in one run, from
cast pairs that native `DECLARE_TYPES` already rejects. Valid output types are cached per `(row, base)` once per process,
and expected-refusal stderr is suppressed inside `ErrorContextProbeGuard`. Refusal semantics and the admitted key set
must not change.

#### Vulkan eager reference replay (CWU-1.3)

`VulkanEagerExecutor::recordAndExecuteSlot` rebuilds and tears down replay state on every eager call, costing about 56 min
in `formatKernelReferenceLaneReport()` on `nd4j-vulkan`. A bounded recorded-segment cache keyed by
`(resolved row, operand shapes/dtypes, buffer identities)` is added. Target: below 10 min.

### Decision 6: Batch-level read-only catalog report sharing (ADR-0202 Decision 6)

- `platform-tests/pom.xml` keeps `surefire.reuseForks=false`, which isolates native crashes between classes.
- Read-only consumers read a batch file named by `-Dnd4j.kernelspec.sharedReportFile`
  (`ND4JSystemProperties.KERNELSPEC_SHARED_REPORT_FILE`), not the gate's output property `nd4j.kernelspec.reportFile`.
  A test that mutates routing, device profiles or `DispatchEpoch` queries native directly.
- Implemented (CWU-5.1): `run_test_batch.sh` writes the file once per batch, through `SharedCatalogReportWriterTest`,
  when two or more consumer classes run. The batch owns both properties; `--define` of either is refused.
- The file is section-addressed (`full`, `consistency`, `coverage`, `census`, `inventory`, `export`, `reference`,
  `runtime_agreement`). A failed section throws on its `<NAME>_ERROR` line.
- The header fingerprints jars and their native libraries by SHA-256; JavaCPP's cache is never used. Reason: an empty
  `org.bytedeco.javacpp.pathsFirst` loaded system OpenBLAS and libgomp, and the cache then linked to them (k13i). The pom
  defaults `pathsFirst` to `false`, and no wrapper passes it.
- The `#dispatch` block carries `kernelSpecCoverageFingerprint()`. Readers compare it on every call and throw on a
  mismatch; they never re-render. The native function is due in the next header window (ADR-0195).
- Per-JVM runtime evidence (`COVERAGE_OBSERVED`, `COVERAGE_EVIDENCE`) is never shared.
- Classes on `SHARED_FORK_CLASSES` that change no process state may share one JVM per stage. Fresh-JVM tests may not be
  listed; `SharedCatalogReportBypassGuardTest#everySharedForkClassLeavesProcessStateAlone` enforces this.
- Headline cost: a cold whole census takes about 941 s on `nd4j-native`, the rest of the report about 741 s more.

**Implementation state:** Only CWU-5.1 (Decision 6) is recorded as implemented. The other decisions are proposals.

**Open work:** CWU-1.1 (`REPORT_SECTION_MS` timing), CWU-1.2, CWU-1.3; header window `CHW-1` (native scoped entry points
and `kernelSpecCoverageFingerprint()`); Java accessors (CWU-2.2); migration of the 47 callers; retirement of each
`probeEmission` lane.

**Rejected alternatives:** Parallel sweeps or persistent cross-process caches for `EmissionProbe`, which is slated for
deletion. Narrowing `DECLARE_TYPES`, dtype masks or rows in full-catalog audits. Raising the 3600 s timeout. Disabling DSP,
forcing `GraphExecutionMode.SLOT_BY_SLOT`, or clearing the DSP plan cache mid-inference.

### Phase C4: retiring `probeEmission` per lane (ADR-0202 CWU-4.2)

A lane's `probeEmission` is retired only when it returns no typed verdict and a current census reads
`EMISSION_DEFECT == 0`. A `rejection` (an `EMISSION_DEFECT`) throws in production; a typed `verdict` is a
decline. Order: `OpenVinoExprLane`, `TritonExprLane`, `CpuExprLane` with `CpuMetadataLane`,
`SpirvSimtLane<Flavor>`, `MlxExprLane`, `JitSimtLane`, `StableHloLane`, `AclExprLane`, `NnapiExprLane`.
ACL and NNAPI keep their probes until an ARM or Android census exists. Each lane must show
`REPORT_SECTION_MS coverage lane=<engine>` drop at least 10x.

#### `OneDnnExprLane` keeps its probe (ADR-0202 CWU-4.2)

The typed decline `LIBRARY_LIMIT:onednn_graph_narrow_float_copy` keeps it; partition and schedule
rejections do not. The nd4j-native census reads 0 such declines only for this build's measured facts.
Without `avx512_core_bf16`, `avx512_core_fp16` or `avx2_vnni_2` they would become production throws.

### Admitting retired lanes in the cross-check (ADR-0202 CWU-4.1)

`crossCheckProbeCoverage()` must accept a lane with zero verified `EMISSION_DEFECT` that has moved to
compositional admission, and omit its `probeEmission` without `PROBE_COVERAGE_GAP`.

### Migrating platform-tests callers (Phase C3)

Targeted tests replace whole-catalog `kernelSpecCatalogReport()` with `KernelSpecContract.rowCensus(...)`,
`laneCoverageCells("<engine>")` or `kernelSpecCatalogSectionReport(...)`.

### `coverageKeysOf` storm fix (ADR-0202 CWU-1.2)

`coverageKeysOf` must stop the `cast.cpp:127` stderr storm. Target: 0 such lines per census, from 40,000+.

### Sequencing and optional batch reuse

C1 (`REPORT_SECTION_MS` telemetry, `VulkanEagerExecutor` segment reuse) needs no header window. C2
(`CHW-1`, touching `NativeOpsDsp.h` and `NativeOps.java`) needs a scheduled header window and bindings
rebuild. Optional C5 shares a verified read-only report within one batch via
`-Dnd4j.kernelspec.reportFile=<path>`, never across tests that mutate routing or dispatch state.

**Implementation state:** Only the oneDNN retention ruling (2026-11-28) is recorded.
**Open work:** Retire the remaining probes in order; census ACL and NNAPI on ARM or Android; give
OpenVINO's `COMPILE_SCOPE` decline an admission-time home before its probe retires; schedule the C2
header window.
**Rejected alternatives:** Retiring the oneDNN probe on `EMISSION_DEFECT == 0` alone.
