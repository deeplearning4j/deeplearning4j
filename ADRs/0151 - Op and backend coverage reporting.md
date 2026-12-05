# ADR 0151: Op and backend coverage reporting

## Status

Accepted. Sections 1, 2 and 4 (the catalog-report recorder, the ledger tool, and the gate/batch wiring) are in source and run automatically on every KernelSpec gate run and test stage. Section 3 describes a separate, lower-level native execution ledger that records individual op calls rather than gate-to-gate history.

Extends ADR-0141 (One Meta Emitter): its native coverage registry (`KernelLaneCoverage.cpp`) stays the only source of admission verdicts. Reported coverage is not an admission verdict: from 2026-11-14 it is the declared join of section 7, read from source, and the registry's census is that join's cross-check.

## Context

Which ops run on which backend lane, in which dtypes, and whether a test actually exercised that cell, has been answered by grepping logs, reading `COVERAGE` lines from one artifact at a time, and memory. The registry already computes the truthful per-artifact answer: one `lane x identity x dtype` verdict per cell using each lane's real admission, typed probes and production admission. But nothing:

- keeps one artifact's census next to another's. One JVM loads one artifact, so the "CUDA-like means CUDA *and* Vulkan" rule needs a CUDA and a Vulkan census side by side;
- separates "admitted" from "executed". The export always says `executed:false, executionEvidence:NOT_OBSERVED`;
- reports in a form that can be queried, diffed against a baseline, or used as a gate.

## Decision

### 1. The catalog report, written before any assertion

`platform-tests`' `KernelSpecCatalogConsistencyTest` calls `nativeOps.kernelSpecCatalogReport()` on the loaded artifact. Two of its `@Test` methods write that report's full text to the file named by `-Dnd4j.kernelspec.reportFile` (`ND4JSystemProperties.KERNELSPEC_REPORT_FILE`) before asserting anything, so a failing artifact -- nonzero catalog issues, or a `COVERAGE_ERROR`/`REFERENCE_ERROR` line -- still leaves a complete report on disk:

- `kernelSpecsMatchOpTable` gates on the cross-check issue count and the spec-checked sanity floor;
- `laneCoverageTablesBuild` gates on `COVERAGE_ERROR`/`REFERENCE_ERROR` alone, so that signal is never masked behind the issue count.

No coverage fact is recomputed in Java or Python; the report text is the registry's own `formatKernelSpecCatalogReport`/`formatKernelLaneCoverageReport` output (`KernelSpecConsistency.cpp`, `KernelLaneCoverage.cpp`), verbatim.

### 2. coverage_ledger.py: a permanent, diffable ledger

`tools/agent-workflow/coverage_ledger.py` (stdlib only) turns one report (or surefire log) into one JSON line appended to `<repo>/.kompile/coverage/ledger.jsonl`, plus a rewritten Markdown table:

- `record --backend B --report FILE [--gate-log FILE] [--tag T]` parses the catalog report: the cross-check issue count and its `[kind] specName: detail` issue lines, `COVERAGE_ERROR`/`REFERENCE_ERROR` (recorded as an error state, never silently zero), and the lane `COVERAGE` lines -- per lane, how many rows admit on at least one dtype (`rows_any`, with names), how many admit on none (`rows_none`), total admitted, supplied, native-deferred, unverified and declined cells (admitted means a verdict in the admitted set of section 6), and a decline-cause histogram. It also records the git HEAD sha and dirty-file count, and the resolved backend jar's path/mtime/sha256 under `~/.m2`. Writes `latest-<backend>.md`: the lane table plus a delta section against the previous entry for that backend -- rows gained/lost by name per lane, no-lane rows added/removed, issues fixed/new, and COVERAGE_ERROR/REFERENCE_ERROR appearing or clearing.
- `grad` runs a static census of `nd4j-api` op classes: which `DifferentialFunction`-derived ops have no `doDiff` override (inheriting `DynamicCustomOp`'s throwing default) or override it only to throw. Writes `latest-grad.md` with the class lists and a delta against the previous census.
- `tests --log FILE --backend B` parses a surefire tee log's per-class `Tests run: ...` summaries and failing test ids into `latest-tests-<backend>.md`, with newly-failing/newly-passing deltas.
- `show [--backend B] [--last N]` and `diff --backend B --from N --to M` read the ledger back without re-deriving anything from a log.

This is a history and delta tool, not a cross-artifact rule engine: it does not join a CUDA and a Vulkan census into one GPU-parity check, render HTML, or classify findings into severities.

### 3. Execution ledger

When `ND4J_COVERAGE_DIR` is set, the native runtime records each lane execution keyed exactly as the census keys cells: engine name, identity key, dtype name, and mode `EMIT`/`SUPPLY`/`NATIVE`, with executed/failed counts and the failure reason. Native op execution is recorded under lane `native`. A JUnit extension drains the record per test and appends `ledger-<artifact>-*.jsonl` (`dl4j.op-coverage.ledger` v1) with the test's status. Recording is off by default and adds no work when off. A ledger write failure while recording is enabled fails the test. It is never swallowed.

**Implementation (in source; runtime validation pending).** The table lives in `graph/kernelspec/OpCoverageLedger.{h,cpp}`, guarded by one mutex (tests spawn threads), gated by one relaxed-atomic `ledgerEnabled()` check so a disabled ledger costs nothing beyond that load. Native entry points follow `kernelSpecCatalogReport`'s own pattern exactly: `opCoverageLedgerSetEnabled`/`opCoverageLedgerIsEnabled`/`opCoverageLedgerDrainJson` in `dsp/NativeOpsDsp.h`, implemented in the shared `legacy/impl/NativeOps_dsp_shared.cpp` so every backend links the same body, mirrored as `NativeOps.java` abstract methods. Identity/dtype key construction is factored once in `KernelLaneCoverage.h/.cpp` (`nativeCoverageDeclarableKey`, `nativeCoverageDtypeName`, `nativeCoverageLegacyKeyIndex`, `nativeCoverageLaneNameForBackend`) and reused by both the census (`nativeCoverageIdentities`) and the ledger, so the two cannot name a cell differently.

Three recording sites, plus the lane-name and mode fidelity fixes a coordinator review required:
- **Native op execution** is recorded from `DeclarableOp::execute()` (covers every `LegacyOp` family too, since all of them execute through that same function): on a non-throwing return it is "executed"; a thrown exception is "failed" with `what()`, then rethrown -- never swallowed. A `LegacyOp` instance's family is resolved by concrete C++ type (`dynamic_cast`), since the DSP wire protocol's `LegacyOpTypeCode` has no runtime member on the base `LegacyOp` beyond `opNum()`; the `Broadcast`/`BroadcastInt`, `PairwiseTransform`/`PairwiseInt` and `Scalar`/`ScalarInt` pairs share one C++ class, disambiguated by which `(family, opNum)` pair `nativeCoverageLegacyKeyIndex()` -- itself built from `nativeCoverageIdentities()` -- actually enumerates. A throw -- or a plain `REQUIRE_OK`-triggered early return, which is not a throw -- out of shape inference/validation (`prepareOutputs()` and friends, called before `execute()`'s own try/catch) is *not* out of scope: `OpCoveragePrepGuard` (an RAII guard spanning that whole pre-try block, so it fires on every exit path in both the `__cpp_exceptions`-defined and -undefined builds alike) records it failed, peeking the thread's error context (`THROW_EXCEPTION`/`resultHelper` already set it as a side effect, without consuming it) for a precise message, then lets the normal control flow (return or continued unwinding) proceed unaltered.
- **Legacy ops reached directly through the NativeOps exec\* JNI entry points** (Java's `Nd4j.exec`/`Nd4j.getExecutioner().exec` on a legacy `Op`/`ScalarOp`/`BroadcastOp`/`ReduceOp`/`IndexAccumulation`/`Variance`/`RandomOp`, never through `DeclarableOp::execute()`) are recorded by `OpCoverageLedgerBridge` (`nd4j-api`, shared by every backend's executioner) right after the native call returns, using the backend's own `lastErrorCode()`/`lastErrorMessage()` -- legacy exec\* entry points report failure that way, not by throwing. The bridge resolves `Op.Type` to the native `LegacyOpTypeCode` family and the dtype to its native ordinal (`DataType#toInt()`, the same convention every other JNI dtype crossing already uses) once, so `NativeOpExecutioner`/`CudaExecutioner`/`VulkanExecutioner` cannot drift from each other or from the `DeclarableOp` path's own key construction (`recordLegacyOpExecution` shares `legacyIdentityFor` with `recordOpExecution`). Wired at every call site that actually dispatches to native code in all three executioners (including the scalar/pairwise "along-dimension" TAD variants); guarded only by the executioners' own dispatch-or-throw switches: each `Op.Type` switch across `NativeOpExecutioner`/`CudaExecutioner`/`VulkanExecutioner` either calls the one native entry point its op's own type maps to or throws `IllegalStateException` naming the op and its unexpected type, so a cell is never invented for an op that did not run and a mistyped op can never fall through and return its output untouched without error. (A coordinator review found exactly one surviving empty-case switch -- `NativeOpExecutioner#exec(BroadcastOp, OpContext)` `break`ed silently on roughly twenty `Op.Type` values a `BroadcastOp` can never actually carry by construction; it now dispatches `BROADCAST`/`BROADCAST_BOOL` and throws on everything else. All other `exec*` switches in all three executioners were read in full and already followed this dispatch-or-throw shape.) TPU's `TpuExecutioner` overrides every legacy `exec*` method to throw `unsupportedLegacy` -- that path is unreachable there by design, not a gap. The bridge itself also avoids a JNI round trip when recording is off: `OpCoverageLedgerBridge` keeps its own `volatile boolean enabled` in lockstep with the native flag (both set together, only by `setEnabled()`), and `record()` checks that Java-side flag before anything else, so a disabled ledger costs zero JNI calls on the legacy-exec hot path, not just zero recording.
- **Lane (compiled-segment) execution** is recorded by the shared `recordSegmentLedgerCells()`/`resolveLedgerLane()` pair (`NativeDynamicShapePlan.cpp`), called from three sites: the per-segment `dispatchSegment()` loop in `phaseReplay()` (covers first execution and every CUDA-graph replay alike, since replay re-runs no host op code), and the frozen/monolithic fast-path early returns in `execute()` and `executeSteadyState()` -- both of which bypass `dispatchSegment()` (and its own ledger hook) entirely once one captured graph covers the whole plan, which silently dropped every op the fast path ran before the shared implementation added the same crediting call at both sites. All three skip `SelectedBackend::SLOT_BY_SLOT` segments (those run every op through `DeclarableOp::execute()` directly, which already records it as `native`, so recording it again here would double-count). The segment's backend is known only by its display name (`GraphBackend::name()`, e.g. `"Triton GPU"`); `resolveLedgerLane` tries `nativeCoverageLaneNameForBackend` first and falls back to the raw display name when that returns empty, so an unresolved backend still gets a cell (for the reporter's `UNKNOWN_LANE`/`UNLISTED_EXECUTION` rule to flag) instead of the execution vanishing. Mode is derived per slot from the compiled segment's own audit trail, `GraphSegment::compilationAudit` (a `std::vector<CompilationAuditEntry>`, populated by `GraphBackendResolver::lowerSegment()` from `backend->getLastCompilationAudit()` and carried as a sibling of `GraphSegment::def`/`exec`) -- never from `nativeSlotRegionRejection()`. That predicate only answers "could a native region back this slot", not "did this lane supply it"; using it as the mode source mislabeled genuine Triton/NVRTC/PTX/Vulkan/CPU-MLIR emits as `SUPPLY`, since those lanes emit every admitted slot and a region could always back most of them in principle. `recordSegmentLedgerCells()` now takes `compilationAudit` as a parameter and reads `CompilationAuditEntry::isNativeHandled` per slot instead. Each supplier-capable lane sets that flag at its own per-slot decision point: OpenVino at `OpenVinoGraphBackend.cpp:5338-5340`, ACL at `AclGraphBackend.cpp:610-612`, MLX at `MlxGraphBackend.cpp:327-330`, oneDNN Graph at `OneDnnGraphBackend.cpp:1436-1441` and `:1519-1523`. NVRTC/PTX explicitly leave it clear (`NvrtcGraphBackend.cu:646`, `PtxGraphBackend.cu:845`); Triton, CPU-MLIR and Vulkan never set it at all. A slot absent from the audit's native-handled set records `EMIT`, which is the correct default for every lane with no supply mechanism. `nativeCoverageLaneNameForBackendAuditFailures()` (exposed as `opCoverageLedgerLaneAudit()`) round-trips every registered backend's own name through the resolver and is asserted empty by `OpCoverageLedgerTest#everyRegisteredBackendsDisplayNameResolvesToItsOwnLane`; its `kGraphBackendLanes[]` table was missing the `acl`/`nnapi` raw-string lanes that `coverageProductionBackend()` itself resolves (every other lane has a named `kEngineXxx` constant, these two do not), which would have left ACL's and NNAPI's own display names ("ARM ACL", "Android NNAPI") permanently unresolved to a lane identity; both are now listed.

Execution entry points checked and found already covered through the chokepoints above, with no separate hook needed: Vulkan's own `graph/vulkan/NativeDynamicShapePlan.cpp::platformExecuteSegmentWithBackends` (called from inside `dispatchSegment()`); the ADR-0144 data-dependent-extent lane (`executeSegmentWithGraphBackend`/`executeSegmentWithSpecificBackend`, also called from inside `dispatchSegment()`, and from each backend's `platformTryFrozenFastPath` -- the latter now covered by the `execute()`/`executeSteadyState()` fast-path sites above); CPU's OpenVino/ACL/MLX/oneDNN lanes and TPU/StableHLO (all reached through the same `dispatchSegment()` -> `platformExecuteSegmentWithBackends` chain); NVRTC/PTX standalone slots (Triton's own segment execution, same chain).

### 4. Workflow

`tools/agent-workflow/kernelspec_gate.sh [backend] [tag] [expected-count]` is the serialized lane's first stage for every batch. It runs `KernelSpecCatalogConsistencyTest#kernelSpecsMatchOpTable+laneCoverageTablesBuild` with `-Dnd4j.kernelspec.reportFile` pointed at its own log directory, then calls `coverage_ledger.py record` with that report, the gate's own tee log, the backend and the tag -- on success AND failure, preserving the gate's exit status; a recorder failure prints to stderr but never changes it. `tools/agent-workflow/run_test_batch.sh` calls `coverage_ledger.py tests` on every correctness/benchmark stage's own tee log the same way, after the gate.

### 4. Typed admission and production observations (2026-10-26)

The static registry walk reports `CENTRAL_TYPED_ADMISSION`, never `EMIT`. It uses the same registered lane tables and complete central program as production admission; there are no per-backend op build-probe callbacks. `typedProbeVerified` is the compatibility field for a successful typed **admission walk**, not compiler evidence. An unresolved synthetic sample remains `DEVICE_BUILD_UNVERIFIED` and cannot attest to a typed program.

`recordCentralLaneEvidence` stores production observations keyed by engine, native identity, actual input/output storage signature, compute type, central row and artifact identity. Declarable aliases resolve through the native registrator's primary name; legacy identities resolve through the same family/op-number enumeration as the native denominator. A row-wide observation never attests to all its aliases or dtypes.

Phases are independent: `GENERATED` is source/IR generation; `COMPILED` is a successful device-compiler result; `EXECUTED` is a successful execution; `CACHE_REUSED` is reuse, not a compiler-success assertion. Compiler/execution success requires a nonempty artifact identity and may only be recorded **after** success, excluding native-supplied members. The central `logGenerated` runs before device compilation and therefore records GENERATED only. Cache diagnostics publish CACHE_REUSED separately. Generic compiler/executor publication must carry the central dispatch descriptors rather than reconstructing op policy in a backend.

The native denominator and complete identity x dtype matrix do not shrink. `COVERAGE_SUMMARY`/`centralImplementations` count distinct native identities with observed generated/compiled/executed evidence; `COVERAGE_ADMISSION_SUMMARY`/`centralTypedAdmissions` count typed admission separately. `COVERAGE_NATIVE_OBSERVED` and JSON per-cell flags are projections of `COVERAGE_OBSERVED`/`observations`, which retain actual signatures. `COVERAGE_LANE_TOTALS` retains its separate central-row witness, SUPPLY-cell and DECLINE-cell columns. Native SUPPLY and individual primitive support never add an emitted native identity.

Runtime qualification remains required: source generation is not linking, successful compilation, execution, numerical parity or performance. Static census/JSON tests verify the distinctions, and actual-emission tests run a production graph and require lane compilation/execution plus a typed source witness. A source-only worker does not claim the compiler/executor publication sites or runtime acceptance have been validated.

### Shared family producing schedules and live scalar identity

`compilationSlotDescriptor` canonicalizes only centrally decoded live seed/offset IArgs. Positive seeds share one fixed-seed source class; nonpositive seeds retain the distinct context-generator class; ordinary generated offsets are INT32 scalars, not generators. Immutable stop policy and all other descriptor fields remain part of compilation identity. `runtimeStateBytes` accepts a nullable generator pointer for scalar operands and validates index, content, dtype, shape, source class and immutable argument policy. Only generator content dereferences a real generator. Value refresh and compiler/executor publication remain separate runtime responsibilities and evidence phases.

LOSS_REDUCTION, TOKEN_FILTER, TOKEN_SAMPLER and ATTENTION_BP have producing family hooks, not an admission-only category flag. They bind the existing central math, define explicit intermediate storage and stage work, and preserve native storage conversions and fold order. Reusable expression emitters re-enter their typed domain after nested mixed-domain bodies. A split scalar-value/address-index lane supplies only exact representation bridges, never family equations or operand ordinal guesses.

SCAN derivatives schedule the forward product, stored weighted upstream gradient, opposite-direction sum, native division and optional axis-gradient zero output. Device scans publish per-segment prefixes, one Kogge-Stone totals round per stage, and increasing-tile carry/store with native geometry; global workspace provides stage-boundary synchronization. This is an association-preserving producing schedule, not a native shared-memory throughput claim. Composite contractions with BLOCK side folds declare that ordered lane group instead of a positions-only stage. These source adapters do not alter the native denominator or imply generated, compiled, executed, numerical or performance qualification for any identity.

### 5. Primitives view (2026-11-09 addendum)

Every measure above is keyed by native **op identity** (one KernelSpec row). It cannot answer "is
the `LGAMMA` building block realized on the Triton lane, and did a real test ever exercise it" --
that primitive may be composed into dozens of op rows, each with its own op-identity cell, none
of which isolate the primitive itself. `op_coverage.py`'s `primitives` view adds that second,
finer-grained axis without changing anything described above.

**Inputs**, both already emitted by the same native build this ADR's census already consumes:

- `kernelSpecPrimitiveDeclarationReport()` (`KernelPrimitiveConformance.cpp`): `PRIMITIVE_DECL_UNIVERSE`/`PRIMITIVE_DECL` declare, per lane, every one of the 79 `ExprOp` + 21 `TensorOp` primitives (`KernelExpr.h`/`KernelTemplates.h`) as `TRANSLATED`/`COMPOSED`/`NOT_TRANSLATED`, plus per-`(op, dtype)` domain cells and two lane-independent tiers -- `PRIMITIVE_ROW` (the single isolating KernelSpec row for a primitive, if one exists) and `PRIMITIVE_WITNESS` (the smallest row whose body merely *uses* it, per dtype class; a primitive named only by an empty witness list has no probe row anywhere in the catalog).
- `kernelSpecPrimitiveConformanceReport()` (same file): `PRIMITIVE_CELL`/`CONVERSION_CELL` run a curated set of probes bit-exact against the backend-free reference lane and the row's own native execution -- native-vs-reference, not lane-vs-reference. `PRIMITIVE_PROBE_TARGET` maps each probe to the single primitive it targets.
- `KernelPrimitiveConformanceTest` (`platform-tests`): `namedLanePrimitiveConformance` and `witnessPrimitiveConformance` run the SAME probe rows through the real production path (a forced single-op SameDiff plan, lane forced, admission audited, diffed against the reference oracle) on each of CPU-MLIR/MLX/OpenVino/oneDNN-Graph/Triton -- this is the only LANE execution evidence in the whole view. `TestResultRecorderExtension` already records every case's outcome (pass and fail) to `~/.dl4j/test-results/*.jsonl` for every platform-tests run; nothing new had to be added to record it.

**Attribution** joins (b) and (c) through the JUnit display name alone, since that is the only
thing a recorded test-result line carries: `witnessPrimitiveConformance` cases already spell out
`{lane}/{EXPR|TENSOR}/{primitive}/{dtype}/{row}` (no lookup needed); `namedLanePrimitiveConformance`
cases are `{lane}/{row}/{dtype}[/{verdict}]` and are resolved to a primitive by replaying the same
`PRIMITIVE_PROBE_TARGET` lookup the native report already did for that probe's row. A display name
that does not fit either shape is counted in `unattributedCases`, never dropped silently and never
guessed at.

**States.** Per `(artifact, lane, family, primitive)`: `LANE_VERIFIED` (declared realized, >=1 real
case passed, none failed), `LANE_DEFECT` (>=1 case failed, regardless of declaration),
`DECLARED_UNEXECUTED` (declared realized, no case evidence yet -- the default with no
`--test-results` input at all), `REJECTED` (the lane declares `NOT_TRANSLATED`), `NOT_RUN` (lane
has no hook for the whole family), or `UNAVAILABLE` (case evidence names a tuple this build's own
declaration report never declared). Declaration is never treated as execution, and missing
evidence is never counted as a pass or a fail -- the same discipline Decision 3's execution ledger
already applies to op identities, now applied one level deeper.

`check --baseline`/`diff` extend with `PRIMITIVE_LANE_REGRESSED` and `PRIMITIVE_LANE_DEFECT_NEW`,
mirroring `ADMISSION_LOST`/`CELL_REMOVED`.

### 6. Checked-in row coverage matrix (2026-11-13 addendum)

Everything above is written under `.kompile/coverage/`, which is git-ignored, and every number in
it is produced by a census that loads a native artifact. Nobody could see per-backend coverage
without running a gate. The ledger's headline columns (`rows_any`, `cells_admit`) also counted a
native `SUPPLY` as admitted until recorder version 4; the admitted set at the end of this section
ends that. They still count dtype cells, which is not the coverage contract of ADR-0168 section 8.

`tools/agent-workflow/coverage_matrix.py` renders one tracked file, `libnd4j/KERNELSPEC_COVERAGE.md`,
from the latest catalog entry of every backend artifact in the ledger:

- **State rule.** One row state per (lane, row), by the rule `KernelLaneCoverage.cpp` uses for its
  `COVERAGE_ROW` lines: IMPLEMENTED, NATIVE_REGION, DEVICE_UNVERIFIED, NATIVE_DEFERRED or NATIVE.
  When a census carries `COVERAGE_ROW` records they are the answer; the state derived from the dtype
  cells is compared against them and every difference is listed in the file. A census recorded
  before those lines existed is derived from its cells and says so.
- **Contents.** Census provenance per artifact with a STALE marker, row counts per (artifact, lane),
  lanes declared in source that no census contains, eager vendor delegation per vendor, platform
  directories that declare mappings in source but are built into no recorded artifact (NOT_BUILT),
  the ops with no KernelSpec row, and one line per native identity with a one-letter state per lane
  and per eager vendor.
- **Regeneration.** The file renders two ledger kinds: the newest `catalog` per backend and the
  newest `delegation-src` census, whose tag and time head the NOT_BUILT list. Both writers rewrite
  it after appending, under the ledger lock they already hold: `coverage_ledger.py record` after
  every catalog and `coverage_ledger.py delegation-src` after every source census. So the file
  changes exactly when recorded coverage changes, and the change shows up in `git diff`. A
  scratch `--ledger-dir` writes `coverage-matrix.md` inside that directory and never the tracked file.
  `coverage_matrix.py check` exits non-zero when the tracked file differs from what the ledger
  renders; it is the CI form of the same comparison. The gate regenerates rather than fails because
  several sessions share one working tree and record different backends. The file now also carries
  the "Declared coverage (join)" section of section 7 above the census sections; every write
  recomputes it from the row-facts files, the lane sources and the delegation sources, and `check`
  compares the whole file, join section included.
- **Ledger view.** `latest-<backend>.md` gains a "Row coverage" section above the per-dtype lane
  table. The per-dtype table and every existing entry key are unchanged.
- **Lanes this host cannot build.** A vendor lane whose SDK is absent registers no planner-visible
  tables, so no census on that host swept it. ACL and NNAPI also publish an SDK-free projection of
  their token tables and API mappings (`RowDispatch.h` section 6b, `checkableLaneTables()`), which
  every artifact compiles. `formatKernelLaneCoverageReport` walks those projections with the same cell walk and
  writes `COVERAGE_CHECKABLE_LANE <engine> <kind> profiles=<n>`, then one
  `COVERAGE_CHECKABLE_CELL <engine> <row> <dtype> <verdict> [<cause> [<detail>]]` line per swept dtype
  cell, spelled and gated as a registered lane's `COVERAGE` cell by the one writer both use
  (`appendCoverageCellRecord`), so a projection's verdicts carry their causes and decline reasons; then
  `COVERAGE_ROW` and `COVERAGE_ROW_TOTAL` for that engine, whose counts are the tallies of those cells
  (`KernelLaneCoverageTest.checkableLaneCellsCarryTheirCausesAndAreTheirRowLinesTallies`). When the
  walk throws it writes only `COVERAGE_CHECKABLE_LANE_ERROR <engine> <what>`. It writes no `COVERAGE` cell
  line and no `COVERAGE_LANES`, `COVERAGE_LANE_KIND` or `COVERAGE_LANE_ROUTES` entry for them,
  because readers of those lines select and execute the lanes they name; a `COVERAGE_CHECKABLE_CELL`
  line does not start with `COVERAGE `, so no cell-line reader takes it for one. An engine whose real tables
  are registered is skipped. The matrix shows these as `projection:<engine>` columns. A projection
  registers the real lane's API mappings from the one builder both registrations call
  (`nnapiApiMappings()` in `NnapiLaneMetadata.cpp`, `aclPrimitiveMappings()` in
  `AclLaneMetadata.cpp`), and its lane type declares the same generic mapped-call hook
  (`HasMappedProgramCall`), so admission on the projection resolves the real lane's mapping regions
  on any device profile that enumerates their APIs. The canonical ACL samples list
  `acl.neon.negemm` revision 2504, the answer of `aclDeviceApis` for the v25.04 release the lane
  targets (`kAclTargetRuntime`, `kernelspec/VendorDeviceApis.h`; the registered ACL device calls
  the same function with the runtime it links), so the NEGEMM mapping passes the API gate on a
  sample without the SDK; they do not list `acl.neon.negemmlowp`. The canonical NNAPI samples state no
  feature level and list no API (`nnapiDeviceApis` answers only for a level the registered device
  enumerates), so the NNAPI mappings do not resolve on a host without the SDK and that projection
  admits through its token tables.

The file is evidence of admission, not of execution: a letter says the lane's tables admit the row,
exactly as the census verdict does. Execution evidence stays in the views described above.

**Admitted set (2026-11-19 addendum).** One set decides which cell verdicts count as a lane admitting a
cell: `ADMIT = {CENTRAL_TYPED_ADMISSION, EMIT}`, defined once in `tools/agent-workflow/coverage_tables.py`.
`coverage_summary.py`, `coverage_matrix.py` (`derive_state`), `coverage_ledger.py` and `rowparity_delta.py`
all read that one set. A test fails when a second `ADMIT` assignment appears in a tool module. The set matches
the census: `KernelLaneCoverage.cpp` counts a cell as admitted only for `CENTRAL_TYPED_ADMISSION`
(`KernelLaneCoverage.h`: "Supply is never admission, on any lane"), and ADR-0184 decision 6 says the same of
coverage.

- **Spelling.** `EMIT` is the original name of that outcome (ADR-0141: EMIT, SUPPLY, DECLINE). The census no
  longer writes it. It stays in the set so a report recorded under that name still reads as admitted.
- **Never admitted.** `SUPPLY` (the lane runs the row's native op as a native region), `NATIVE_DEFERRED` (a plan
  mechanism or an opaque-native op runs the row), `DEVICE_BUILD_UNVERIFIED` and `DECLINE`. Each has its own
  column or state. `NATIVE_SUPPLY` is a route class, not a verdict, and never appears in a cell.
- **Recorder version 4.** `catalog_lane_stats` puts every cell in exactly one bucket: `cells_admit`,
  `cells_supply`, `cells_native_deferred`, `cells_unverified` or `cells_decline`, so no cell leaves the
  denominator. Only an admitted cell makes a row count in `rows_any` on its lane. A row with no admitted cell on a
  lane counts in `rows_none` for that lane, and in the rows admitted on no lane when no other lane admits it. A
  row whose cells are all `SUPPLY` is one of them. `decline_causes` tallies declined and unverified cells and
  never a native handoff.
  `coverage_summary.py` keeps its admit, emit, supply, natdef, unverified and decline columns, which sum to the
  total, and its JSON `admitted` counts the cells in `ADMIT`.
- **Older entries.** Nothing in `ledger.jsonl` is rewritten. `catalog_lane_view` derives a catalog entry's lane
  tallies and its no-lane rows from the cells the entry stored. A version 3 entry, which counted `SUPPLY` and
  `NATIVE_DEFERRED` as admitted, therefore reads like a version 4 one in the lane table, the rows view,
  `describe` and the catalog delta. An entry that stored no cell table shows what it stored, and `n/a` for a
  tally it never had.
- **`ops` states.** `ops` tallies each (row, lane) pair into seven states. A pair is CONFIRMED,
  ADMITTED_UNTESTED or DEFECT only when the lane admits a dtype of the row. A pair with no admitted dtype and a
  `SUPPLY` cell is NATIVE_REGION. A pair with no admitted dtype whose every cell is `NATIVE_DEFERRED` is
  NATIVE_DEFERRED. `coverage_matrix.derive_state`, the one row-state rule, decides both, and neither is
  DECLINED. A failing case on such a pair stays in its pass and fail counts and is named in `latest-ops.md`. It
  is never a DEFECT. The `ops` delta says when the previous entry predates version 4, because a pair that moves
  to NATIVE_REGION or NATIVE_DEFERRED then reflects the admitted set, not the catalogs.
- **Row-parity delta.** `rowparity_delta.py` selects `SERVED = ADMIT | {SUPPLY}`. Apart from the `EMIT`
  spelling, that is the set Java `CoverageCell.served()` runs a case for, and a test parses the Java to hold
  the two equal. The counts report admitted pairs and supplied pairs apart: admitted + supplied = skipped + run.

**Measured effect (2026-11-19).** The numbers below come from a read-only recompute over the four catalog
entries that `latest-ops.md` was built from. Recomputing them under the old set reproduces every stored number
(4 of 4 catalogs, 18 of 18 `ops` lanes). The one set changes these:

| Catalog entry | Lane | `rows_any` | `rows_none` | `cells_admit` | `cells_supply` |
|---|---|---|---|---|---|
| nd4j-native `e79ec2cc` | mlx | 566 -> 563 | 86 -> 89 | 6094 -> 6036 | 58 |
| nd4j-native `e79ec2cc` | onednn_graph | 643 -> 116 | 9 -> 536 | 6372 -> 153 | 6219 |
| nd4j-native `e79ec2cc` | openvino | 599 -> 482 | 53 -> 170 | 6139 -> 4046 | 2093 |
| nd4j-tpu `241103ed` | mlx | 469 -> 432 | 154 -> 191 | 3682 -> 3317 | 365 |
| nd4j-tpu `241103ed` | onednn_graph | 598 -> 105 | 25 -> 518 | 2988 -> 117 | 2871 |
| nd4j-tpu `241103ed` | openvino | 457 -> 389 | 166 -> 234 | 2257 -> 1982 | 275 |

- Rows admitted on no lane: nd4j-native 8 -> 29, nd4j-tpu 20 -> 76.
- Every other lane of those entries is unchanged, and so are the nd4j-cuda-12.9 and nd4j-vulkan entries. They
  hold no `SUPPLY` or `NATIVE_DEFERRED` cell. `cells_native_deferred` is 0 in all four censuses.
- The `ops` tally of entry `fbb4dc6c` moves 1245 of its 11480 pairs from ADMITTED_UNTESTED to NATIVE_REGION:
  mlx 3 (nd4j-native) and 37 (nd4j-tpu), onednn_graph 527 and 493, openvino 117 and 68. ADMITTED_UNTESTED goes
  from 9183 to 7938 and NATIVE_REGION from 0 to 1245. CONFIRMED, DEFECT, DECLINED and NOT_RUNNABLE do not move.
- The row-parity delta keeps selecting the same 3481 served pairs on the nd4j-native baseline. They now split
  into 2844 admitted and 637 supplied: MLX 546 = 543 + 3, ONEDNN_GRAPH 619 = 116 + 503, OPENVINO 574 = 443 +
  131. CPU_MLIR (582), TRITON (582) and hexagon (578) stay all admitted.
- `libnd4j/KERNELSPEC_COVERAGE.md` does not change. Its "Op coverage by backend" counts already left a `SUPPLY`
  or `NATIVE_DEFERRED` cell uncovered.

### 7. Coverage is the declared join (2026-11-14 addendum)

Sections 1-6 answer "what did admission do on this artifact". Answering it needs a native build and a
census per backend, it cannot see a backend this host does not build (cuDNN, MIOpen, ACL,
Accelerate, MPS, NNAPI), and it has been the only way to read coverage at all. The coverage rule
itself (ADR-0168 section 8) is a statement about declarations: a backend covers a row when an
implementation of the row exists there, or a delegation mapping translates it, for a data type
combination the native descriptor lists. Reported coverage is therefore computed from what the source
declares, with no artifact loaded:

- **Row side.** A row needs the primitives of its program: the entry for its `RowProgramKind` and
  presentation in the program-primitive table (`kernelspec/ProgramPrimitives.h`) with the named
  conditions that hold for the row, plus the expression ops of the row's own expression graph and
  the reduce kinds (monoid and accumulator type) its program folds.
- **Lane side.** A lane implements a primitive when its registered table declares it TRANSLATED or
  COMPOSED (`PRIMITIVE_DECL`); SUPPLIED and NOT_TRANSLATED do not count. Reduce kinds are part of
  the declaration: a lane that hands a monoid back to native does not implement that monoid.
- **Delegation side.** A delegation backend covers a row when one of its `ProgramApiMapping` entries
  (`KernelTemplates.h`) names the row's central region key and the row's types fall inside the
  mapping's `computeTypes` / `storageTypes`. The mapping is the declaration "this API is this vendor
  function"; reading it must never need the vendor library, only running it does.
- **Data types.** The native descriptor is the only row dtype list (ADR-0168 section 8). A
  delegation mapping's type lists state what the vendor API takes; they are the vendor's half of the
  join, never a list of refusals, and they are widened where the vendor takes more.

A row is IMPLEMENTED on a lane when every primitive it needs is implemented there for at least one
descriptor dtype combination, DELEGATED on a backend when a mapping translates it, and NATIVE
otherwise.

**What cannot be data** is a named condition of the join, never a per-row exception: the device
profile (including MLX CPU versus GPU, and Level Zero, which registers no profile), the routing
policy (ADR-0167), the approximate-transcendental permission, the host ISA (oneDNN), FMA
contraction (it depends on the graph's shape), and OpenVINO's element-count-dependent integer folds.

**The census is the cross-check.** The registry keeps deciding admission at run time and keeps
writing the census of sections 1-6. The KernelSpec gate compares join and census per (lane, row) on
the canonical call. Every disagreement must fall in a closed set of classes: a program kind the
table does not declare yet, a named condition above, or a composite whose reach the lane derives
when its table is sealed. Any other disagreement is a defect in a declaration or in admission, and
fails the gate. Once the admission templates read the program-primitive table instead of their own
inline token checks, join and admission are one function and the cross-check only guards the named
conditions.

**Status (2026-11-14).**

- Lane half: `tools/agent-workflow/coverage_source.py` reads the token tables of the 13 engines in
  `KernelExprEmitter.h` from text. Against the library's own `PRIMITIVE_DECL` for the six engines of
  CPU build b69 it agreed on 551 of 606 (engine, primitive) cells; 53 are composites derived at
  table seal and 2 are MLX device-conditional (`igamma`, `igammac`). Reduce kinds are declared in the
  lanes' sources but not reported, and the ACL / NNAPI projections of section 6 emit row states but
  no primitive verdicts.
- Row half: the program-primitive table declares 18 of the 47 program kinds, TensorOp columns only.
  MATMUL, ATTENTION, ATTENTION_BP, CONVOLUTION, WINDOW, SCAN, RECURRENT_SCAN, EINSUM, the KV kinds,
  OPTIMIZER_UPDATER, RANDOM_GENERATION and others are undeclared, the expression-op and monoid
  columns are undeclared for every kind, and no admission template reads the table.
- Measured on CPU b69 with probe-derived row lists, before the table existed: on cpu_mlir, triton
  and hexagon the join never claimed a row that admission declined, and 67-72 rows per lane were
  under-claimed because the probe derived no list for 118 rows. On OpenVINO (82 rows) and oneDNN
  Graph (69 rows) the join over-claimed only through facts the declarations did not carry: a dtype
  the lane supplies to native, a reduce kind declared without its monoid, and widen / narrow or
  expression ops missing from the probe's single-dtype row list.
- Delegation half: `tools/agent-workflow/coverage_delegation.py` reads the `ProgramApiMapping`
  entries (`KernelTemplates.h`) of the delegation backends from C++ source text, with no compiler,
  vendor library or artifact. It indexes the functions, constants, enums and structs under
  `graph/kernelspec`, `graph/cpu`, `graph/tpu` and `ops/declarable/platform` (plus `DataType.h`,
  `DataTypeUtils.h`, `DataTypeUtils.cpp` and `helpers/matmul.h`) and evaluates the registration entry
  points with a small C++-subset evaluator, following the shared builders. Its result,
  `read_inventory().result()`, is the `coverage-delegation/1` structure `coverage_join.py` takes:
  per backend its family (`eager` or `graph`), engine, SDK guard and mappings (semantic, route, API,
  entry, `computeTypes`, `storageTypes`, `typeConditions`, source location), and an `unresolved` list
  of what it could not evaluate. It reports 13 backends and 1474 mappings with none unresolved. Limits:
  a value that depends on a run-time fact (`HOST_ISA:`, `DEVICE_CAPABILITY:`, `DEVICE_PROFILE:`,
  `BUILD:`, `NOT:`) becomes a named condition on the mapping, and when the condition decides the types
  `computeTypes` / `storageTypes` are null; the SDK guard is recorded, not evaluated; it reads only the
  tree it lives in; it states what the source declares, not what a built vendor library does.
  `VendorPrimitive::capability()` and operand adapter `admit()` still decline at run time without a
  declaration (ADR-0164 is the path to declaring them). Only 18 of the 47 program kinds have a
  central region projection (`dispatchProgramMetadata`, `RowDispatch.cpp`); a row of the other 29 can
  never match a mapping.
- Join tool: `tools/agent-workflow/coverage_join.py` computes the join per chip from
  `libnd4j/KERNELSPEC_ROW_FACTS.<chip>.txt` (`ROWFACTS_FORMAT 1`, one file per native artifact chip: cpu,
  cuda, tpu, hexagon, vulkan, levelzero), the lane facts of `coverage_source.py` and the
  `coverage-delegation/1` structure. Per (row, lane) and (row, backend) the verdict is IMPLEMENTED,
  DELEGATED, CONDITIONAL (the named conditions of `NAMED_CONDITIONS` decide, listed as
  `CONDITIONAL:<name>`), COLUMNS_UNDECLARED (the tokens fit but an expression, monoid or template
  column is undeclared), KIND_NOT_DECLARED (the answer is `UNDECLARED:*`), FACTS_MISSING or NATIVE.
  `crosscheck --census` gives every disagreement with a census exactly one class of a closed list:
  AGREE, AGREE_UNDER_CONDITION, COLUMNS_UNDECLARED, KIND_NOT_DECLARED, NO_PROGRAM,
  NAMED_CONDITION:<names>, PROBE_EMISSION, SEAL_COMPOSITE, LANE_SOURCE_DRIFT, REGION_UNKNOWN; anything
  else is a DEFECT and the command exits 1. `inputs` prints every repo-relative file `join`,
  `crosscheck` and `render` read (the facts files, the three tool files, the lane and delegation
  sources), sorted and unique, so a gate that hashes its inputs can name exactly those.
- `libnd4j/KERNELSPEC_COVERAGE.md` (section 6) is rendered with the join: its "Declared coverage
  (join)" section calls `coverage_join.py`'s own `facts_specs`, `load_facts`, `load_lane_data`,
  `read_engine_map`, `models_for_chip`, `run_join` and `render_matrix` on every write, with the
  delegation half from `coverage_delegation.read_inventory().result()`, and the census sections
  follow unchanged as the admission evidence. No `KERNELSPEC_ROW_FACTS.<chip>.txt` exists yet, so the
  section states the searched pattern, that the join has no rows yet, and which chips have a census
  and no facts file (cpu, cuda, tpu, vulkan).

### 8. Coverage and correctness vocabulary (2026-11-16 addendum; governs every report)

"Coverage" has meant at least five different things in reports: an admission verdict mix, a
per-dtype cell count, a parity tally, a reference-oracle outcome and a compiled-row count. From this
section on, every coverage or correctness statement uses exactly one of the terms below. It is
stated as "X of Y" in the term's unit, and it names the term. Coverage and correctness are never
reported in the same number.

**Units.** An *op* is a registered native op; a legacy family member is family plus opNum (for
example `pairwise/Add`). A *row* is a KernelSpec row, the declared kernel spec of one op. A
*backend* is a compiled lane (Triton, Vulkan, MLX, ...) or a delegation vendor (oneDNN, ACL, ...).
A *primitive* is one ExprOp or TensorOp, or a reduce kind (monoid plus accumulator).

**Coverage: what is implemented.** Counts only, from source declarations only. A coverage term says
nothing about correctness.

| Term | Statement | Rule |
|---|---|---|
| C1 spec coverage | "X of Y native ops have a row" | the op has a declared row |
| C2 row coverage on lane B | "X of Y rows are implemented on B" | every primitive of the row's declared closure (section 7, row side) is declared TRANSLATED or COMPOSED in B's table (section 7, lane side) |
| C3 delegation coverage on vendor V | "X of Y rows map to V" | a `ProgramApiMapping` of V names the row's region key (section 7, delegation side) |

"Op coverage" in a request means C2 and C3. A row that a source reader cannot decide is a
declaration defect, listed by file and line. It is never resolved by running a gate or a census.

**Correctness: what is proven.** Each term is stated as "X of Y ... are correct" in its unit and
names its level.

| Term | Statement | Established by |
|---|---|---|
| K1 native op correctness | "X of Y native ops are correct" on an artifact | op-level tests over the op's descriptor dtypes |
| K2 row equivalence | "X of Y rows are equivalent to their native op" | the reference interpretation of the row equals the native op. This is backend-independent and established once, against the reference artifact |
| K3 primitive correctness on B | "X of Y primitives are correct on B" | per-lane primitive conformance tests (section 5) |
| K4 row correctness on B | "X of Y rows are correct on B" | derived, not run: C2 for the row on B, K1 for its op, K2 for the row, and K3 on B for every primitive of its closure |
| K5 cross-backend agreement | "X of Y rows agree across B1..Bn" | row-parity tests. This is a spot check of K4. A K5 disagreement on a row that K4 calls correct means K1, K2 or K3 has a hole, and the hole is fixed there |

**Data types are not a coverage dimension.** A row admits every dtype its native op's descriptor
admits (ADR-0168 section 8). A lane that lacks a dtype for a primitive realizes it by widening or
casting in its lowering: compute in a wider type, store in the declared type. That is
implementation, never a decline and never a reduction of C2. A precision difference is a K2 or K3
finding with its tolerance, never an admission outcome. Section 7's "for at least one descriptor
dtype combination" qualifier on IMPLEMENTED is superseded: a row is IMPLEMENTED on a lane when its
primitives are.

**What is not coverage.** The following are diagnostics. They are not reported as coverage or
correctness:
- cell verdicts and decline causes (`CENTRAL_TYPED_ADMISSION` is the only admission; `SUPPLY` is a
  native supply reported beside it, never an admission, ADR-0184);
- per-(row, dtype) cell counts;
- the census of sections 1-6.

The census remains the cross-check of section 7.

**Where the current tools sit.**
- The matrix's `I` (section 6) approximates C2, but it is read from a census and counts a row as
  soon as any dtype cell was admitted.
- The `REFERENCE_CELL` oracle is K2, but it runs on every backend against that backend's own
  native op, which folds K1 for that backend into it. The 21549 Vulkan `NATIVE_THREW` cells of
  vkgb8 were a K1 fact about the Vulkan legacy-op path, not a K2 fact.
- The `primitives` tally is K3; the `ops` tally is K5.
- K1 is not tallied.
- C2's row side is still read from `KERNELSPEC_ROW_FACTS.<chip>.txt`, which a native run generates.
  It becomes source-only when the program-primitive table declares every program kind: 18 of 47
  per section 7's status, with the expression-op and monoid columns undeclared. The backlog of
  computed admission decisions that keep C2 from being a source read is tracked by file and line.

### 9. The decode-critical op set (2026-11-19 addendum)

Sections 1-8 answer "which rows does lane B take" for every row. The question a transformer or VLM
decode run asks is narrower: which of the ops its decode step executes are implemented on each
backend, and which have no row at all. That list is defined once, in one place both reports read, with
the evidence that put each op in it.

**The set.** `libnd4j/include/graph/kernelspec/DecodeCriticalOps.{h,cpp}` holds one compiled-in
table: the KernelSpec row's own name, the evidence kind, the decode paths and the evidence text. The
native library cannot read a repository file at run time, so the table is C++, and the census
(`KernelLaneCoverage.cpp`) and the row registry report (`graph/reference/KernelSpecRowRegistry.cpp`)
both include it. Neither lists an op of its own.
- Evidence, one rule for the whole table: `MEASURED` (the op appears in an
  `platform-tests/op-timing/*.csv` export of a decode run), `DERIVED` (the op is in the
  default-configuration decode graph of every decoder-only builder of the closure, the `nd4j-ggml`
  LLaMA / Qwen, Mistral, Phi, Gemma and LFM2 builders, built by the builder or added by a stage every
  decode runs, such as the decomposed RMSNorm the fusion pass rewrites) and `CONDITIONAL` (anything
  narrower: an op only some builders emit, a model variant such as the Qwen3.5 gated-delta layers or
  Phi-2, or a stated configuration such as the quantized KV strategy, ModelOpt or runtime-quantized
   weights, a sampling filter, MoE routing or an MTP predictor; the condition is the first words of
   the op's evidence text). The table holds 31 `MEASURED`, 5 `DERIVED` and 26 `CONDITIONAL` ops, 62 in
   all; the reports print the counts as `measured=`, `derived=` and `conditional=` of
   `COVERAGE_DECODE_CRITICAL_SET`. An op that no decode graph of any builder runs is not a member at
   all: `argmax` was once a `DERIVED` member and is deleted (2026-11-21) — no builder's decode graph
   emits it; production greedy sampling is `token_sample`, and the verify loop's argmax is the private
   helper inside the `autoregressive_decode` op (`speculativeArgmaxCpu` on CPU,
   `argmaxMultiRowKernel` on CUDA), whose lane coverage the `autoregressive_decode` member's own row
   states.
- Paths: every member is a `DECODE` op. `MTP` marks the ops the NextN predictor and the
  multi-position verify window also run, `SPECULATIVE` the ops the verify and commit loop and the
  accepted-prefix state restore depend on.
- Sources: the transformer / VLM op closure (the GGUF builders in `nd4j-ggml`, the ONNX importer,
  the GraphOptimizer fusion passes, the op-timing exports) and the MTP scope audit. Ops the closure
  lists that no decode graph runs (the vision tower and BGE-only ops, `ggml_dequantize`, which runs
  at import) are not members.

**Resolution.** The set is resolved against the registered rows when a report is written, so a row
that registers later appears without a table edit. A member is `ROW` (a registered row of that own
name), `NO_ROW` (none), or `ALIAS` (the name resolves to a row of a different own name, a defect of
the table that the reports count in `problems=` and the platform-tests entry point fails). A `NO_ROW`
member is an open gap, never a design choice (ADR-0184 decisions 3 and 4: a missing capability is a
primitive every lowering lane implements): its line states `reason=NO_KERNELSPEC_ROW` and whether a
declarable op answers to the name (`declarable=`), and no op trait turns the gap into a classification.
`OP_TRAIT_NATIVE_HOST_LOOP` in particular is a generic escape hatch of the op descriptor, not a loop
discriminator: `set_seed`, `get_seed`, `random_crop` and every list op carry it too, so a verdict read
from it would let any op declare itself exempt with one trait bit. The decode loop
`autoregressive_decode` has a row: the CONTROL row of ADR-0169 (`KernelSpecRowsE.cpp`). It is a `ROW`
member whose lane cells are all `NATIVE_DEFERRED`, counted under `deferred`, because a lane covers the
ops of the loop's body, each with a row of its own, and not the loop. The loop itself stays deferred,
not by design, until the building blocks it needs (ADR-0184: RowGraph `LOOP`, a data-dependent trip
count, a store at a computed index and a nested-plan call) exist.

**Selection.** The row selection of the census row sweep and of the registry report accepts the
token `@decode-critical`, expanded inside the native call to the member rows that exist, so the
`NativeOps` and JNI signatures do not change. Any other `@` token throws.

**Report lines.** One grammar, documented in `DecodeCriticalOps.h`:
- a marker per member row: `COVERAGE_DECODE_CRITICAL <row> evidence= paths= because=` in the
  census, `KSROW_DECODE_CRITICAL <row> ...` under the row's `KSROW` in the registry report;
- the summary block `COVERAGE_DECODE_CRITICAL_SET` ... `_END`: the members with no row
  (`_NO_ROW`, always `reason=NO_KERNELSPEC_ROW`, with `declarable=`), one `_LANE <lane> <dtype>` line
  per registered lane and dtype (`cells=` is the number of cells the member rows have for that dtype,
  split into `admitted`, `supplied`, `native`, `deferred` and `unverified`; the `members=` of the
  `_SET`, `_LANE_TOTAL` and `_END` lines counts member rows, never cells), and one `_LANE_TOTAL <lane>`
  line with the member rows by their `COVERAGE_ROW` state. `admitted` is `CENTRAL_TYPED_ADMISSION`
  alone; `supplied` is stated apart and never added to it; `native` is the lane declining and the
  native op running.
- the full census writes the markers and the block on every run and adds a `decodeCritical` object
  to the JSON export; `kernelSpecCoverageCensusReport` marks each cell of a member row
  `decodeCritical:true`. The registry report writes the block only for a selection that names the
  whole set, since a block over part of a set would read as the set's coverage.

The lane-total states use the one row-state rule that `COVERAGE_ROW` uses (`rowCoverageState` in
`KernelLaneCoverage.cpp`), so the two lines can not state a row differently.

**Vocabulary (section 8).** The per-(lane, dtype) counts are cell verdicts and are diagnostics, as
section 8 lists them. The lane totals are the census row states, the matrix's `I` / `R` / `N`, not
C2. A statement about the set is "X of Y decode-critical rows are IMPLEMENTED on lane B" with
those words, and the members with no row are the set's C1 gap, stated beside it and never folded into
it. No line of the block is a correctness statement.

**Per backend artifact.** `KernelSpecRowRegistryTest#printDecodeCriticalCoverage` prints, for the
artifact it runs on, every member op with its row status (`ROW` with its form, `NO_ROW` with the
reason, or `ALIAS`), its evidence and paths, its per-lane admission, and then the summary block. It
writes the same text to `nd4j.kernelspec.registry.file` when that is set. The test fails when the
set's table is unsound or when the block disagrees with the per-row lane lines recounted from the
same report; it never fails on coverage. `nd4j.kernelspec.registry.set` (`ND4JSystemProperties.KERNELSPEC_REGISTRY_SET`)
chooses the set; `decode-critical` is the one set the native library names.

One command per artifact (the artifact is the `-Dbackend.artifactId` of the build under test):

```
cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
  /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=<artifact> \
  -Dtest=KernelSpecRowRegistryTest#printDecodeCriticalCoverage \
  -Dnd4j.kernelspec.registry.file=/tmp/decode-critical-<artifact>.txt \
  2>&1 | tee /tmp/decode-critical-<artifact>.log
```

| Artifact | `<artifact>` |
|---|---|
| CPU | `nd4j-native` |
| CUDA | `nd4j-cuda-12.9` |
| Vulkan | `nd4j-vulkan` |
| TPU | `nd4j-tpu` |
| Level Zero | `nd4j-levelzero` |

The member rows with their primitives and vendor lines come from `printRowRegistry` with
`-Dnd4j.kernelspec.registry.rows=@decode-critical`. `tools/agent-workflow/coverage_tables.py` parses
the new `COVERAGE_DECODE_CRITICAL*` kinds into catalog records, so a census log that carries the
block stays readable by the ledger tools.

## Consequences

- "Is op X supported on lane Y in dtype Z, and did anything run it?" is one `query` against a model, not an investigation.
- The CUDA/Vulkan rule from AGENTS.md is a checked error, not a review comment. Collecting only one GPU family is reported as an unevaluated rule rather than a silent pass.
- Coverage regressions can gate a change by diffing against a stored baseline model.
- The reporter's lane-family map must change when a lane is added. `UNKNOWN_LANE` makes that explicit.
- "Which of the 79 ExprOp / 21 TensorOp building blocks does lane Y actually realize, and did a real test prove it" is a `primitives` query against the same model, not a separate investigation keyed by op identity.
- "Which decode-critical ops are implemented on this backend, and which have no row" is one test run per artifact (section 9), printed from the native sources of that build, with the evidence for every member.
