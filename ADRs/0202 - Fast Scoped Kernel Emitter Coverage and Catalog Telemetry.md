# ADR 0202: Fast Scoped Kernel Emitter Coverage and Catalog Telemetry

## Status

Proposed (2026-11-27).

Companion to **ADR 0200** (*KernelSpec primitive consolidation, RowGraph composition, and delegation boundary*) and **ADR 0201** (*Compositional admission and retirement of the decline infrastructure*). Follows **ADR 0195** (*scheduled header windows and per-backend pipelines: `cpu` → `cuda` → `vulkan` → `levelzero`*).

**Relationship to ADR 0201:** ADR 0201 retires `EmissionProbe` as a production runtime decline gate (Phases D1 → D2), which eliminates the per-cell IR/compile cost inside `admitSlot`. However, code audit across all backends demonstrates that `EmissionProbe` is only **one of six compounding causes** of 10–60+ minute coverage runs. Even after ADR 0201 D2 completes, calling `kernelSpecCatalogReport()` still executes 11 serial sections—including real native + reference-oracle execution (`formatKernelReferenceLaneReport()`, ~56 min on `nd4j-vulkan`)—and 47 test files still request whole-catalog sweeps inside fresh per-stage JVM forks (`reuseForks=false`). This ADR addresses all five remaining structural multipliers and sequences lane-by-lane `probeEmission` retirement by measured wall-time impact.

---

## Context

### Observed Failure Mode (Live Evidence)

During `k13e` witness batch `proc-572` on `nd4j-native` (2026-11-27), running five targeted verification stages took **38+ minutes**:

- **Stage 1 (`KernelSpecLaneRowParityTest`)** ran `openVinoPositionBesideUint32DataIsNotAdmitted()` (`KernelSpecLaneRowParityTest.java:1562-1568`), which called `KernelSpecContract.allCoverageCells()` → `Nd4j.getNativeOps().kernelSpecCoverageCensusReport()`. That single assertion triggered a whole-catalog sweep across every registered lane × every row × every dtype (**~9.5 min CPU**, ~2.5 GB RSS).
- **Between stages**, `platform-tests/pom.xml:124` enforces `<surefire.reuseForks>false</surefire.reuseForks>` and `run_test_batch.sh` launches a separate JVM per stage, discarding all in-process caches (`CoverageCellCache`, `EmissionProbe` LRU, OpenVINO `ProbeCompileVerdicts`).
- **Stage 5 (`KernelLaneCoverageRuntimeInvariantTest`)** then ran the full census **again—twice inside one test class**:
  1. `mlxSuppliesStatefulRandomRowsAsNativeRegions()` (`KernelLaneCoverageRuntimeInvariantTest.java:174-179`) called `KernelSpecContract.allCoverageCells()` across all lanes just to check MLX `random_poisson` and unbound-generator declines.
  2. `censusVerdictsAgreeWithRuntimeMemberAdmissionOnEveryEngine()` (`KernelLaneCoverageRuntimeInvariantTest.java:214-216`) needed only `COVERAGE_RUNTIME_AGREEMENT` lines, yet called `Nd4j.getNativeOps().kernelSpecCatalogReport()`, which synchronously ran **all 11 sections** of `runKernelSpecCatalogCheck()`—including `formatKernelReferenceLaneReport()` (real reference + native execution on `NDArray`s), checkable-lane sweeps, identity sweeps, and library semantics probes—going silent for >12 min at 143% CPU / 3 GB RSS and emitting 40,000+ `Error at cast.cpp:127` lines during `coverageKeysOf()` key discovery.

On device backends, the problem hits Surefire's hard 3600 s kill timeout (`platform-tests/pom.xml:113`):
- **`nd4j-native` (CPU):** 10–60+ min depending on OpenVINO cache warmth; previously exceeded 3600 s when OpenVINO's probe ran cold compiles.
- **`nd4j-vulkan`:** ~56 min (near the 3600 s fork timeout), dominated by `formatKernelReferenceLaneReport()` invoking `VulkanEagerExecutor` with per-call command-buffer record/teardown.
- **`nd4j-cuda-12.9` / `nd4j-levelzero`:** multiplied across 10–15+ GPU device profiles plus Triton MLIR verification and reference oracle execution.

### Cross-Backend Audit of Every Emitter Lane

Every admission call (`admitSlot` in `libnd4j/include/graph/kernelspec/RowDispatchTemplates.h:3548`) invokes `probeRowEmission()` (`libnd4j/include/graph/kernelspec/EmissionProbe.h:554-601`), which runs the lane's real IR builder, verifier, or compiler across every canonical and live `DeviceProfile` (`libnd4j/include/graph/kernelspec/impl/DeviceProfile.cpp:754-970`):

| Backend / Lane | Artifact(s) | Coverage Profiles | `probeEmission()` Work per Cache Miss | Primary Bottleneck / Serialization |
|---|---|---|---|---|
| **OpenVINO** | `nd4j-native` | 3 canonical (`CPU`, `GPU`, `NPU`) + live = **4** | `OpenVinoKernelExprLane.cpp:10378-10524`: emits `ov::Model`, serializes identity (`forEachModelIdentityPart`), calls **`backend.compileIslandModel()`** (`Core::compile_model` / `import_model`) for each precision in `islandPrecisionsOf` (`f32`, plus `bf16` on native bf16 hosts), then immediately destroys `ov::CompiledModel` | **#1 CPU bottleneck.** Cold cache after any `patch_openvino.cmake` hash bump forces ~3k+ real CPU-plugin compiles. Even disk-cache hits deserialize & destroy `ov::CompiledModel`. `EmissionProbe`'s `ProbeKey` includes `device.profileKey()`, forcing 4× model emission + XML/identity serialization per cell before hitting `ProbeCompileVerdicts` (16,384 LRU). |
| **Triton** | `nd4j-native`, `nd4j-cuda-12.9`, `nd4j-levelzero` | 5 canonical (`sm_75/86/89`, `gfx90a`, `gfx1100`) + live = **5–6** | `TritonKernelExprLane.cpp:4244-4308`: builds a fresh MLIR `ModuleOp` per stage + runs **`mlir::verify()`** | Global `tritonProbeMutex`; destroys and reloads 7 MLIR dialects every `kTritonProbeRecycleInterval = 256` probes (`line 4231`). DWARF profiling attributed 92.7% of its phase to `admitDispatch<TritonExprLane>` (`mlir::verify` + allocator churn). |
| **CPU-MLIR** | `nd4j-native` | 4 canonical (`x86-64-avx2/512`, `aarch64-neon/sve`) + live = **5** | `CpuKernelExprLane.cpp:3141-3242`: builds MLIR `func::FuncOp` + runs **`mlir::verify()`** | Global `cpuProbeMutex`; recycles `MLIRContext` every `256` probes (`line 3128`). |
| **Hexagon** | `nd4j-native` (AOT export) | 5 canonical (`v68/69/73/75/79`) | `HexagonLaneTables.cpp:57-61`: re-registers **CPU-MLIR's tables & `CpuExprLane::probeEmission`** | Re-runs CPU-MLIR's entire MLIR build + `mlir::verify` sweep a second time across 5 HVX profiles under `cpuProbeMutex`. |
| **oneDNN Graph** | `nd4j-native` | 1 canonical + live = **1–2** | `OneDnnGraphKernelExprLane.cpp:6644-6783`: constructs `dg::graph`, calls `g.finalize()`, `g.get_partitions()`, checks `is_supported()`, runs `scheduleUnits()` | Pattern-matcher partitioning on every cell × call form (skips `partition.compile()`). |
| **MLX** | `nd4j-native` | 3 canonical (`apple-m`, `cuda`, `cpu`) + live = **3–4** | `MlxKernelExprLane.cpp:3894-3952`: builds lazy `mx::array` graph via `emitDispatch()` + tears down | Lazy graph node allocation and `~ArrayDesc` / `CommonAllocator::free` teardown churn across 3–4 profiles. |
| **Vulkan SPIR-V** | `nd4j-vulkan` | 4 canonical (`desktop`, `mali`, `adreno`, `moltenvk`) + live = **4–5** | `SpirvSimtLane.h:1199-1315`: per-stage MLIR module + **`mlir::verify()`** (plus full op walk on failure) | Global `vulkanProbeMutex`; recycles 7-dialect `MLIRContext` every `256` probes. Compounded by `formatKernelReferenceLaneReport()` taking ~56 min via `VulkanEagerExecutor` per-call record/teardown. |
| **Level Zero SPIR-V** | `nd4j-levelzero` | 6 canonical (3 GPU tiers × 2 float tiers) + live = **6–7** | Same `SpirvSimtLane<Flavor>::probeEmission` + Triton GPU lane | 6–7 SPIR-V profiles + 5–6 Triton profiles under global MLIR mutexes. |
| **NVRTC & PTX** | `nd4j-cuda-12.9` | 5 canonical (`sm_75/80/86/89/90`) + live **each** = **10–12** | `JitSimtLane.h:640-683`: full CUDA/PTX text generation + `plannedStageCount` + `probeLaunchOrder` (no `nvrtcCompileProgram`) | Lighter per probe than MLIR/OpenVINO, but multiplied across 10–12 profiles plus Triton and GPU reference execution. |
| **TPU StableHLO** | `nd4j-tpu` | 2 canonical (`v4`, `v5e`) + live = **2–3** | `StableHloKernelExprEmitter.cpp:3816-3869`: textual `stablehlo.*` emission into `std::ostringstream` (no PJRT compile) | Lighter probe, still multiplied by full sweep + host lanes compiled into `nd4j-tpu`. |
| **ACL & NNAPI** | `nd4j-native` (checkable), ARM/Android (registered) | 2 canonical each = **4** | `AclKernelExprLane.cpp:2253-2305` (`IFunction::configure`), `NnapiKernelExprLane.cpp:2316-2398` (`ANeuralNetworksModel_finish`) | On non-ARM hosts, `appendCheckableLaneRowCoverage()` (`KernelLaneCoverage.cpp:3439-3501`) still walks all ~697 rows × dtypes × alternatives for both projections. |

### The Six Compounding Root Causes

1. **Live `EmissionProbe` inside `admitSlot`** (`RowDispatchTemplates.h:3548` → `EmissionProbe.h:554`): coverage dry-runs real IR construction, MLIR verification, or vendor compilation per cell.
2. **6-level serial Cartesian explosion in `KernelLaneCoverage.cpp`**:
   - Single-threaded walk over `lanes × ~697 rows × 15–18 dtypes (or N×M keyed output pairs) × up to 6 DeviceProfiles × callFormsOf × wholeOneValueOperands second full pass (lines 2678–2735) × multi-RowGraph conjunction (lines 2749–2803) × alternative extent sets (forEachSweptCell, lines 3017–3046) + checkable lanes + legacy identities`.
   - `coverageKeysOf()` (`KernelLaneCoverage.cpp:2144-2229`) and `memoizedOutputDArgKeyed()` (`lines 2027-2062`) probe native shape/validation across candidate `(base, target)` pairs, triggering tens of thousands of expected-rejection exceptions (e.g., `cast.cpp:127`).
3. **Undersized, profile-fragmented, in-process-only probe caches**:
   - `kMaxProbeCacheEntries = 8192` (`EmissionProbe.h:369`) is smaller than one sequential sweep, causing 100% LRU eviction before reuse.
   - `makeProbeKey()` (`EmissionProbe.h:446-447`) includes `device.profileKey()`, forcing identical IR emissions to repeat once per device profile.
4. **Monolithic `kernelSpecCatalogReport()` bundles 11 serial sections** (`NativeOps_dsp_shared.cpp:486-604`):
   - Every caller pays for `crossCheckKernelSpecCatalog()`, `formatKernelLaneCoverageReport()` (registered + checkable + extent sets + delegation + build + identity), **`formatKernelReferenceLaneReport()`** (real op execution), `formatLibrarySemanticsProbeReport()`, `formatCheckableLaneExprOutcomeReport()`, `formatDelegationProjectionGapsReport()`, `formatProgramSelectorOverlapReport()`, `formatDtypeSweepGapReport()`, `formatDelegationMappingVocabularyReport()`, `formatRouteVerdictTextFallbackReport()`, and `formatDeviceTypeLegalizationReport()`.
   - **47 test files** in `platform-tests` call `kernelSpecCatalogReport()`, `kernelSpecCoverageCensusReport()`, or `KernelSpecContract.allCoverageCells()` even when checking a single op, a single lane, or one report section—despite `kernelSpecRowCoverageCensusReport(rows)` (`NativeOps_dsp_shared.cpp:1132`) and static source join (`tools/agent-workflow/coverage_join.py`) already existing.
5. **Fresh JVM per stage/class discards all caches**: `surefire.reuseForks=false` (`platform-tests/pom.xml:124`) + per-stage Maven invocations cause multi-stage witness batches to recompute the same coverage sweep repeatedly from cold memory.
6. **Zero timing instrumentation on the coverage census**: `REPORT_SECTION_MS` exists only in `KernelPrimitiveConformance.cpp:139-149`, not in `runKernelSpecCatalogCheck()` or `formatKernelLaneCoverageReport()`. Slowdown regressions are invisible until a fork times out at 3600 s.

---

## Non-Goals and Prohibited Workarounds

- **Do NOT optimize `EmissionProbe` with parallel sweeps or persistent cross-process probe caches.** Per ADR 0201 and the 2026-11-27 ruling (`.kompile/memory/census_slowness_is_the_probe_adr0201_removes.md`), investing in speeding up `probeEmission` optimizes code slated for deletion. Delete `probeEmission` lane-by-lane as `EMISSION_DEFECT` reaches 0.
- **Do NOT narrow `DECLARE_TYPES`, dtype masks, or drop rows/dtypes from full-catalog audits.** Scoping means asking only for the lane/row/section a specific test inspects—never weakening what the full catalog gate verifies.
- **Do NOT disable DSP, force `GraphExecutionMode.SLOT_BY_SLOT`, or clear the DSP plan cache mid-inference.**
- **Do NOT bump Surefire's 3600 s timeout as a substitute for fixing runtime.**

---

## Decisions

### Decision 1: Incremental lane-by-lane retirement of `probeEmission`, ordered by measured wall-time impact

Instead of waiting for every lane in the repository to hit `EMISSION_DEFECT == 0` simultaneously before deleting `probeEmission` in ADR 0201 `DWU-2.1`, **retire `probeEmission` immediately on each lane the moment that lane reaches `EMISSION_DEFECT == 0`**.

- Update `crossCheckProbeCoverage()` (`KernelSpecConsistency.cpp:2348`) to allow lanes explicitly marked retired (compositional admission complete per ADR 0201) rather than flagging them as `PROBE_COVERAGE_GAP`.
- **Execution priority order** (highest wall-time payoff first):
  1. **OpenVINO** (`OpenVinoKernelExprLane.cpp:10378`, plus `ProbeCompileVerdicts` cache at `:10621`) — removes the ~3k+ `compile_model` / `import_model` calls and 4× `ov::Model` identity serializations.
  2. **Triton** (`TritonKernelExprLane.cpp:4244`, plus `tritonProbeContext` / `tritonProbeMutex`) — removes per-stage MLIR builds, `mlir::verify`, and 256-probe 7-dialect context recycles across CPU, CUDA, and Level Zero.
  3. **CPU-MLIR & Hexagon** (`CpuKernelExprLane.cpp:3141`, `HexagonLaneTables.cpp:57`) — removes 9–10 profiles' worth of `cpuProbeMutex`-serialized MLIR builds and `mlir::verify` calls in one shot (since Hexagon re-registers CPU-MLIR's `probeEmission`).
  4. **Vulkan & Level Zero SPIR-V** (`SpirvSimtLane.h:1199`) — removes 4–7 profiles of `vulkanProbeMutex`-serialized MLIR builds/verifications.
  5. **Remaining lanes** (`OneDnnExprLane`, `MlxExprLane`, `JitSimtLane` [NVRTC/PTX], `StableHloLane`, `AclExprLane`, `NnapiExprLane`).
- Once all lanes are retired, ADR 0201 `DHW-1` deletes `EmissionProbe.h` and removes `probeRowEmission` from `RowDispatchTemplates.h`.

### Decision 2: Complete the decomposition of monolithic `kernelSpecCatalogReport()` (two missing entry points)

Several scoped section entry points **already exist** in `NativeOps.java` (`:3195-3266`, `:3544`) and `NativeOps_dsp_shared.cpp` (`:755-886`, `:1132`):
- `kernelSpecCatalogRegistrationReport()` (registration checks only; zero lane probes)
- `kernelSpecDeviceTypeLegalizationReport()` (device-type legalization section alone)
- `kernelSpecCatalogInventoryReport()` (registry inventory + lane tables; zero lane probes)
- `kernelSpecRowSweepReport(String rows)` (inventory + `COVERAGE` lines for named rows + build coverage)
- `kernelSpecDelegationCensusReport()` (eager delegation census alone; zero lane sweeps)
- `kernelSpecReferenceLaneRowsReport(String rows)` (reference oracle for named rows alone)
- `kernelSpecRowCoverageCensusReport(String rows)` (JSON census for named rows + alternatives)

`kernelSpecCatalogReport()` MUST remain available for the full catalog gate (`kernelspec_gate.sh` / `KernelSpecCatalogConsistencyTest`) and coverage ledger recording, **but callers that only need coverage, runtime agreement, or a single lane/row MUST NOT trigger unrelated sections—especially `formatKernelReferenceLaneReport()`**.

Only **two** genuinely missing native entry points need to be added in `libnd4j/include/dsp/NativeOpsDsp.h` and `libnd4j/include/legacy/impl/NativeOps_dsp_shared.cpp` (wired through `NativeOps.java` and backend bindings, piggybacking on the next scheduled header window per ADR 0195):

1. **`kernelSpecLaneCoverageCensusReport(const char* enginesCsv, const char* rowsCsv)`**
   - JSON census (same schema as `kernelSpecCoverageCensusReport()`), filtered by optional comma-separated `enginesCsv` (empty = all registered lanes) and optional comma-separated `rowsCsv` (empty = all rows).
   - Never runs `formatKernelReferenceLaneReport()`, checkable-lane projections, identity sweeps, or library semantics probes.
   - Reuses `CoverageCellCache` so subsequent calls within the same JVM remain O(1) cache hits.
2. **`kernelSpecRuntimeAgreementReport(const char* enginesCsv)`**
   - Runs **only** the coverage sweep for the requested engine(s) (empty = all registered engines) and emits `COVERAGE_LANE_TOTALS`, `COVERAGE_RUNTIME_AGREEMENT`, and `COVERAGE_RUNTIME_DISAGREEMENT`.
   - Eliminates `formatKernelReferenceLaneReport()`, `formatLibrarySemanticsProbeReport()`, `appendCheckableLaneRowCoverage()`, delegation census, build coverage, and the remaining 7 sections from `KernelLaneCoverageRuntimeInvariantTest`.
3. **Java API (`KernelSpecContract.java`)**:
   - Add `laneCoverageCells(String engine)` and `laneRowCoverageCells(String engine, String... rows)` backed by `kernelSpecLaneCoverageCensusReport(...)`.
   - Deprecate `allCoverageCells()` for non-catalog tests; restrict its use to whole-catalog invariant tests.

### Decision 3: Migrate the 47 whole-catalog test callers in `platform-tests` to scoped queries

Audit all 47 Java test/harness files currently calling `kernelSpecCatalogReport()`, `kernelSpecCoverageCensusReport()`, or `allCoverageCells()`, and classify each into one of four buckets:

| Bucket | Example Files | Migration |
|---|---|---|
| **A. Single-op / few-op checks** | `ImageResizeGradientOpValidationTest`, `PointwiseConv2dLaneParityTest`, `GatherCentralLaneParityTest`, `EinsumTrsmLaneParityTest`, `AttentionValueDimLaneParityTest`, `ConvGemmLaneParityTest`, `PeftMatmulLaneParityTest`, `FusedLlmKernelSpecLaneParityTest`, `ImageColorKernelSpecLaneParityTest`, `VendorCausalConvolutionContractTest`, `VendorConvolutionDtypeContractTest`, `ValueBakedReplayGateTest`, `GpuRuntimeScalarReplayParityTest`, `IndexReduceExpressionContractRegressionTest` | Switch to `KernelSpecContract.rowCensus(...)` / `kernelSpecRowCoverageCensusReport(rows)` (or `laneRowCoverageCells`). |
| **B. Single-lane checks** | `KernelSpecLaneRowParityTest#openVinoPositionBesideUint32DataIsNotAdmitted`, `KernelLaneCoverageRuntimeInvariantTest#mlxSuppliesStatefulRandomRowsAsNativeRegions`, `TpuLaneCoverageListedTest`, `VulkanProductionEvidenceTest`, `AclArtifactEvidenceParityTest`, `AclEagerParityTest`, `NnapiArtifactEvidenceTest`, `CudnnDerivedDelegationParityTest` | Switch to `laneCoverageCells(engine)` / `laneRowCoverageCells(engine, rows)`. |
| **C. Runtime-agreement / single-section checks** | `KernelLaneCoverageRuntimeInvariantTest#censusVerdictsAgreeWithRuntimeMemberAdmissionOnEveryEngine`, `DeviceTypeLegalizationTest`, `DelegationDeclineAttributionTest`, `DelegationCatalogParityTest`, `KernelSpecControlRowTest`, `KernelSpecLaneTableCoherenceTest` | Switch to `kernelSpecRuntimeAgreementReport(...)` or `kernelSpecCatalogSectionReport(section)`. |
| **D. True whole-catalog / gate tests** | `KernelSpecCatalogConsistencyTest`, `KernelLaneCoverageTest`, `KernelSpecLegacyIdentityParityTest`, `KernelSpecContractTest` | Stay whole-catalog, share one cached report per JVM, and optionally consume a batch-level `--reportFile` snapshot (Decision 6). |

### Decision 4: Mandatory `REPORT_SECTION_MS` and per-lane wall-time telemetry (determinism-safe)

Adopt the `REPORT_SECTION_MS <report> <section> <ms>` convention from `libnd4j/include/graph/reference/KernelPrimitiveConformance.cpp:139-149` (`steady_clock`-only, zero device sync), **without breaking report byte-for-byte determinism**:
- `KernelSpecCatalogConsistencyTest.java:283` asserts `assertEquals(report, nativeOps.kernelSpecCatalogReport())`, and `DeviceTypeLegalizationTest.java:375` asserts `fullReport.endsWith(scopedLegalizationReport)`. Therefore `kernelSpecCatalogReport()`'s returned text MUST NOT contain non-deterministic millisecond values!
- Instead, emit `REPORT_SECTION_MS <report> <section> <ms>` via **`DSP_DIAG(COMPILE, ...)`** (and `fprintf(stderr, ...)` when `Environment::getInstance().isVerbose()` is true) so timing is always captured in diagnostic/verbose logs and immediately flushed before any timeout, while keeping the returned report text 100% deterministic:
  1. In **`runKernelSpecCatalogCheck()`** (`NativeOps_dsp_shared.cpp:486-604`), log `REPORT_SECTION_MS catalog <section> <ms>` after each of the 11 sections (`consistency`, `coverage`, `reference`, `library_semantics`, `checkable_expr`, `delegation_projection`, `selector_overlap`, `dtype_sweep_gap`, `delegation_vocab`, `route_verdict_fallback`, `device_type_legalization`).
  2. In **`formatKernelLaneCoverageReport()`** (`KernelLaneCoverage.cpp:4105`), **`collectCoverageCells()`** (`KernelLaneCoverage.cpp:3665`), and **`appendCheckableLaneRowCoverage()`** (`KernelLaneCoverage.cpp:3439`), log `REPORT_SECTION_MS coverage lane=<engine> <ms>` for each registered/checkable lane and `REPORT_SECTION_MS coverage phase=<delegation|build|identity> <ms>` for post-row phases.

### Decision 5: Eliminate avoidable non-probe waste in key discovery & device reference replay

Two hotspots remain expensive even after `probeEmission` is deleted:

1. **Key discovery exception storm (`coverageKeysOf` / `nativeRowSampleOutputType`)** (`KernelLaneCoverage.cpp:2001-2229`):
   - During `proc-572`, `coverageKeysOf()` emitted 40,000+ `Error at cast.cpp:127` lines by repeatedly constructing and throwing on numeric↔string cast pairs that native's `DECLARE_TYPES` / `cast` contract already rejects.
   - Cache per-`(row, base)` valid output types once per process without repeated stderr logging inside `ErrorContextProbeGuard` (suppress diagnostic stderr spam inside census key discovery while preserving exact exception-based refusal semantics), and avoid re-probing identical `iArgDefaults` pairs across sweeps.
2. **Vulkan eager reference replay cost (~56 min in `formatKernelReferenceLaneReport()`)**:
   - Per `.kompile/memory/vulkan_gate_time_is_reference_oracle_eager_replay.md`, `VulkanEagerExecutor::recordAndExecuteSlot` records and tears down a `RowDispatch`, recorder, and `VulkanReplayHandle` on every eager call.
   - Add a bounded eager recorded-segment cache in `VulkanEagerExecutor` keyed by `(resolved row, operand shapes/dtypes, buffer identities)` (or reuse the existing pipeline/command-buffer pool) so `formatKernelReferenceLaneReport()` on `nd4j-vulkan` drops from ~56 min to minutes, well below the 3600 s fork timeout.

### Decision 6: Batch-level read-only catalog report sharing (`run_test_batch.sh`)

Preserve `<surefire.reuseForks>false</surefire.reuseForks>` in `platform-tests/pom.xml` (required for native-crash isolation across test classes). For multi-stage batches that include more than one whole-catalog read-only test (Bucket D):

- Allow `run_test_batch.sh` to generate or reuse one catalog report file per `(classpath + native-lib fingerprint)` (extending the exact content-verification pattern already proven in `tools/agent-workflow/kernelspec_gate.sh:46-71`) and pass it via `-Dnd4j.kernelspec.reportFile=<path>` to read-only catalog consumers that do not mutate routing/dispatch state.
- Any test that mutates routing policy, device profiles, or `DispatchEpoch` ignores `reportFile` and queries native directly (using Decision 2's scoped entry points).
- **Implemented (CWU-5.1, 2026-11-27):**
  - The property is `nd4j.kernelspec.sharedReportFile` (`ND4JSystemProperties.KERNELSPEC_SHARED_REPORT_FILE`), not `nd4j.kernelspec.reportFile`: the latter is the gate's OUTPUT path (`KernelSpecCatalogConsistencyTest` writes it; `kernelspec_gate.sh` owns it).
  - `run_test_batch.sh` writes the file once per batch in a fresh JVM (`SharedCatalogReportWriterTest`, stage `shared-report`) when two or more consumer classes run, counted across all stages (and within a class list): Surefire forks one JVM per test class (`reuseForks=false`, kept above), so every (stage, consumer class) pair would otherwise re-run the coverage sweep (proc-599, nd4j-native: `CoverageKeyBaselineTest` 930.3 s, `KernelCatalogDtypeCodeTest` about 15 min more). It passes the file property to those stages only. Its consumer table (`SHARED_REPORT_CONSUMERS`) is `<class>:<sections>`, and the writer receives the union of the named classes' sections (`nd4j.kernelspec.sharedReportSections`, `ND4JSystemProperties.KERNELSPEC_SHARED_REPORT_SECTIONS`). A `--delta` stage narrowed to rows reads row sweeps, not the shared sections, and is not counted. The batch owns both properties; `--define` of either is refused.
  - The file is headed by the writer JVM's fingerprint, by content (file format 3): every test-classpath jar (project jars by SHA-256, others by size and modification time, as `kernelspec_gate.sh` records them) and, read from each project jar in the same pass, every native library entry it carries (SHA-256 and size). Never the files JavaCPP's cache resolves: a library a preset preloads from a system path is a symbolic link in the shared cache that any JVM may rewrite, so the k13i AFTER batch's writer and consumer JVMs resolved different OpenBLAS, libgfortran, libquadmath, libgcc_s and libtbbmalloc files and the consumer refused a valid report. What the catalog reads of the host BLAS (`NATIVE_CONTRACTION_ORDER` through `hostBlasGemm`: `enableBlas`, `SD_BLAS_FALLBACK`, and whether the process resolves `cblas_sgemm` / `cblas_dgemm`) is a `hostBlas` line of the `#dispatch` block, compared on every read because `enableBlas` can change at run time; no section executes a BLAS routine (native runs under `BlasHelper::ThreadDelegationOff` in the reference harness and the conformance comparator). The switch behind the k13i mismatch: `platform-tests/pom.xml` forwarded an undefined `org.bytedeco.javacpp.pathsFirst`, which reaches the fork as an empty value, and JavaCPP reads an empty value as true (`Loader`'s static initializer), so every fork searched `/lib64` / `/usr/lib64` (`Nd4jCpuPresets`' preloadpath) and `java.library.path` before the jars and loaded the system OpenBLAS 0.3.19 (twice), libgomp, libgfortran, libquadmath and libtbbmalloc (beside the jar's libtbb), while JavaCPP's link loop replaced extracted jar libraries in the shared cache with links to those system files. The pom now defaults it to `false`, so tests load the artifact we ship. Consequences: (a) the next default-mode load repairs the cache, since JavaCPP re-extracts any cached library whose size or modification time differs from its jar entry, a link to a system file included; (b) an opt-in `-Dorg.bytedeco.javacpp.pathsFirst=true` run stays verifiable: the fingerprint carries `javacpp pathsFirst=<0|1>` and a `loaded <sha256> <size> <real path>` line for every library JavaCPP loaded from outside a classpath jar's extraction, so two opt-in JVMs that sideload the same files agree, a sideload of another build is refused, and a reader in the other mode is refused (witness `SharedCatalogReportDispatchGuardTest#theArtifactFingerprintIsJarContentNeverAJavaCppCachePath`, which also refuses an empty forwarded value); (c) no wrapper passes the switch: no `.sh`, `.py`, `.yml`, `.properties` or `.cmake` file in the repository names `pathsFirst` (`run_test_batch.sh`, `pt_test_compile.sh` and `workflow_common.sh` included), so the pom's `<properties>` default is the only value a batch fork sees unless a caller passes `-D` explicitly. `SharedCatalogReport.catalogSectionReport(name)` reads it once per JVM after recomputing that fingerprint, and refuses a mismatch with the differing lines. While the property is set no section is ever rendered locally; unset (a single consumer class) each section renders in its own JVM as before.
  - The file is section-addressed. A caller names the one section it reads, `full`, `consistency`, `coverage`, `census` or `inventory`, and the writer renders only the sections named to it, in that order, each through its own entry point: `full` through `kernelSpecCatalogReport()`, only for a caller that scans every section (it must open with the cross-check header, and any `<NAME>_ERROR` section-failure line throws, so a reader that scans every line can never pass because a section failed); `consistency` and `coverage` through `KernelSpecContract.catalogSectionReport` (`kernelSpecCatalogSectionReport`, which throws on `KERNELSPEC_CATALOG_SECTION_ERROR`; a coverage text that is its own `COVERAGE_ERROR` line also throws); `census` through `kernelSpecLaneCoverageCensusReport("", "")` (the JSON `error` field throws); `inventory` through `kernelSpecCatalogInventoryReport()` (`CATALOG_INVENTORY_ERROR` throws). The census and the coverage section read one fingerprinted native cell cache (`KernelLaneCoverage.cpp`'s `coverageCellCache` / `syncCoverageCellCache`), so carrying both costs one sweep; the census on its own is a full sweep, which is why it is a section. The writer runs the whole `kernelSpecCatalogReport()` only when a consumer names `full`. The file's `#sections` line names what it carries and each section is length-framed; a caller naming a section the file does not carry fails.
  - Every section is a function of the artifact and of the dispatch state the sweep keys its cells on (`coverageSweepFingerprint`: the device profiles and ADR-0168's dispatch epoch, which includes the routing rules, numerics permissions, helper switches such as `allowHelpers`, and Triton's compile scope). The writer renders under the batch's defaults, so only call sites that read static lines under those defaults read the file: `KernelSpecContractTest` (inventory, coverage, census), `KernelSpecLegacyIdentityParityTest` (coverage), `CoverageKeyBaselineTest` (coverage, census), `DelegationCatalogParityTest` (census, installed first in `@BeforeAll`: its case source reads the scoped delegation census and one row sweep, its census checks the whole census), `KernelSpecLaneRowParityTest` (the unfiltered case factories' inventory and coverage) `KernelSpecLaneTableCoherenceTest` (inventory, consistency, coverage) and `KernelExprTypePlanTest` (full: it scans every section for the typed plan's rejection wording, which any lane admission or probe can carry). `KernelLaneCoverageTest` reads per-JVM `COVERAGE_NATIVE_OBSERVED` / `COVERAGE_SUMMARY` and runtime observations, so it renders locally. `KernelSpecContract`'s whole census (`allCoverageCells`, `coverage`, `admits`; `kernelSpecCoverageCensusReport()`, the same document as the `census` section) is a sweep of its own in every JVM, so a class that reads it lists `census` and installs the shared one first (`SharedCatalogReport.useSharedCoverageCensus()` → `KernelSpecContract.installCoverageCensus`, which never replaces a census already loaded); sharing only its coverage section would save that class nothing. `DeviceTypeLegalizationTest` reads the coverage section after `allowHelpers(false)`, a dispatch-epoch input, so it renders locally. `ScopedCoverageReportWitnessTest` compares the sections with its own JVM's whole report, so it renders locally too. Readers that read a section only inside an assertion message stay as they are.
  - **Closed: the reader verifies the writer's dispatch state.** The file's jar/lib fingerprint covers the artifact; the `#dispatch` block (file format 2; format 3 appends the `hostBlas` line) carries the writer's `kernelSpecCoverageFingerprint()`, read before and after its renders (a render that moves it throws). `SharedCatalogReport.catalogSectionReport` and `useSharedCoverageCensus` compare this JVM's current text with it on every call and throw on a difference, naming the differing inputs; witness `SharedCatalogReportDispatchGuardTest`. The routing levels are inputs of that text since `RoutingPolicy` reports them to `DispatchEpoch` (ADR-0168 §3). `SHARED_REPORT_CONSUMERS` stays the single place consumers are listed. How it was closed: the native `kernelSpecCoverageFingerprint()` (`NativeOpsDsp.h`; text of `coverageSweepFingerprint` after the coverage section's preparation, plus `DispatchEpoch::describe()`'s per-input value hashes, deterministic across processes) lands in the next header window (ADR 0195), with its witness `KernelSpecCoverageFingerprintTest`. The writer then records that text in the file, and `SharedCatalogReport.catalogSectionReport` compares this JVM's current text on every call, since state can change between reads. A mismatch throws, naming the differing lines; it never re-renders. The report also carries per-JVM runtime evidence (COVERAGE_OBSERVED, COVERAGE_EVIDENCE; `KernelLaneCoverage.cpp` re-reads it on every report), which never comes from a shared file. `KernelLaneCoverageTest` asserts that evidence, so its JVM builds the report natively regardless; `KernelSpecCatalogConsistencyTest` is the producer (export path, determinism check, `reportFile`).

  - **The export section and the one fresh witness (2026-11-28, df999cda).** A cold whole census costs about 941 s on nd4j-native and the rest of the whole report about 741 s more (k13i AFTER: `ScopedCoverageReportWitnessTest` 941.3 s at its first `allCoverageCells`, 740.8 s at its first `kernelSpecCatalogReport()`; `KernelLaneCoverageTest` 1678.8 s at its first `kernelSpecCatalogReport(exportPath)`); a warm repeat in the same JVM costs 2-22 s. Both classes paid that in their own fork. A seventh section, `export`, is the document `kernelSpecCatalogReport(exportPath)` writes (`formatKernelLaneCoverageReport`: identities, cells, rowCells, summaries, decodeCritical, observations, centralProgramEvidence), which is not the census document; the writer renders it after `full`, warm. Both classes are now consumers (`KernelLaneCoverageTest`: full, export, coverage, its per-JVM runtime evidence still local; `ScopedCoverageReportWitnessTest`: full, export, coverage, census), which supersedes the bullet above for them. The writer is the batch's one fresh==shared witness: `SharedCatalogReport.write` returns its renders and `SharedCatalogReportWriterTest` reads every section back through the consumer path and requires byte equality, at no render cost. The scoped-versus-whole equalities become scoped (fresh, this JVM) versus shared (the writer's JVM), a cross-JVM witness. The two `ScopedCoverageReportWitnessTest` witnesses that need the whole report rendered in their own process, the catalog sections as its slices (every section alone first performs what the whole report performed before it, so it costs a whole report) with a second render's determinism, and the process's observed evidence as its `COVERAGE_OBSERVED` lines, run in the writer's JVM whenever it writes `full` (the sections rendered before the whole report, so they compute their own cells), and in the class itself only when no shared file is set. The writer's checks are one path, `SharedCatalogReport.writeWitnessed` (write, read back through the readers' verification with every section byte-identical, then the two same-process witnesses when `full` is written), used by whichever JVM writes the batch's file. In a `--gate` batch with one consumer class or more and no user `--define`, that JVM is the gate's (`KernelSpecCatalogConsistencyTest`: its `@BeforeAll` renders the catalog sections first, its `@AfterAll` writes, a failed write fails the gate) and the writer stage is skipped: the gate renders the whole report anyway, so a gate batch pays the cold sweep once. The gate still runs first and fail-closed, with the same verdict and outputs; the file's location and sections are outputs and stay out of its reuse key; a reused gate pass, a user define or no `--gate` means the writer stage runs. The JVM that writes renders every section itself and reads none. A ninth section, `reference` (the reference lane, every row sample executed), and `full` are what `KernelSpecCatalogConsistencyTest` reads as an ordinary stage; its second-render determinism check runs only without a shared file, since the write path's slice witness already renders the whole report twice. An eighth section, `runtime_agreement`, is `kernelSpecRuntimeAgreementReport("")`: every lane's `COVERAGE_LANE_TOTALS` / `COVERAGE_RUNTIME_AGREEMENT` / `COVERAGE_RUNTIME_DISAGREEMENT` lines, byte-identical to the coverage section's and rendered after it, warm. `KernelLaneCoverageRuntimeInvariantTest`'s whole-engine agreement check (445.5 s in k13g-r2, 540.4 s in k13e, 700+ s in k13i AFTER) reads it; it reads census facts only, never the TOTALS line's per-process witnessed column.
  - **Shared fork for mutation-free classes (2026-11-28).** `reuseForks=false` stays the pom default. It contains crashes, and it isolates every class from the process state the many state-changing and `@Isolated` classes leave behind. A stage whose selector names two or more classes, all on `run_test_batch.sh`'s `SHARED_FORK_CLASSES`, runs them in one JVM (`-Dsurefire.reuseForks=true`, with `test.fork.timeout.seconds` = per-class budget × classes), so the in-process caches the classes share are built once per stage: the primitive declaration report, which six of the listed classes read; the installed shared census; and the emission-probe verdicts. A pattern selector is never shared, and the batch owns `surefire.reuseForks` (`--define` refused). Fail-closed guard: `SharedCatalogReportBypassGuardTest#everySharedForkClassLeavesProcessStateAlone` requires each listed class to have one source, extend nothing, carry no `@Isolated`, and match no state-changing call. That rules out `Environment`, `System.set/clearProperty`, native setters, `applyEnvironment`, `installCoverageCensus`, `setGraphExecutionMode`, `allowHelpers`, device-profile overrides and lane pins. A listed class may also never be a fresh-JVM test (`KernelSpecContractCoverageStateTest`, `SharedCatalogReportDispatchGuardTest`). A crashed shared fork's unstarted classes are recorded `NOT_RUN` (`coverage_ledger.py tests --shared-fork-classes`).

---

## Implementation Plan (Agent Work-Unit Ledger)

Follows **ADR 0195** (*scheduled header windows + disjoint-file working rounds*). Header Window `CHW-1` can be merged into ADR 0201's `DHW-1` (or ADR 0200's `HW-2`) to avoid an extra full native rebuild.

**Mandatory rules for every agent executing any unit below:**
- Never narrow `DECLARE_TYPES` or dtype masks; never drop rows/dtypes from full-catalog gates.
- Never force `GraphExecutionMode.SLOT_BY_SLOT`, disable DSP, or clear DSP plan cache mid-inference.
- Never run `ccache -C`, `git checkout <file>`, `git reset --hard`, `git stash`, or `make`.
- Never use fully qualified Java class names; always use `import`.
- Syntax-check every backend that compiles a touched C++ file via `lsp action=check` (`cpu`, `cuda`, `vulkan`, `levelzero`, `tpu`, `cuda-cudnn`, `zluda-miopen`, `cpu-selective` per `.kompile/lsp-check.json`).
- Worker agents draft only: no builds, no test runs, no sub-agents. Coordinator batches applies and runs `native_build.sh` → `pt_test_compile.sh` → `run_test_batch.sh` (`-Dbackend.artifactId=...`, delta tests only) in `cpu` → `cuda` → `vulkan` → `levelzero` order.

---

### Phase C1: Telemetry & Zero-Header-Cost Quick Wins (No Header Window)

**Goal:** Measure every lane and section immediately and silence the `coverageKeysOf` exception storm.

- **Unit `CWU-1.1`: Add `REPORT_SECTION_MS` timing to catalog & coverage sweeps**
  - **Files:** `libnd4j/include/legacy/impl/NativeOps_dsp_shared.cpp`, `libnd4j/include/graph/dispatch/impl/KernelLaneCoverage.cpp`
  - **Scope:**
    - Add `ReportSectionClock` (matching `KernelPrimitiveConformance.cpp:143`) to `runKernelSpecCatalogCheck()` (all 11 sections) and `formatKernelLaneCoverageReport()` / `collectCoverageCells()` / `appendCheckableLaneRowCoverage()` (per-lane and per-phase marks).
    - Emit live progress under `DSP_DIAG(MEMORY)` or verbose env so silent runs always show the active lane.
    - Verify no existing parser breaks (`REPORT_SECTION_MS` prefix is ignored by catalog/coverage line parsers, same as conformance reports).
  - **Witness / Tests:** `KernelSpecCatalogConsistencyTest`, `KernelLaneCoverageTest`.

- **Unit `CWU-1.2`: Suppress `coverageKeysOf` probe stderr spam & audit `cast.cpp:127` churn**
  - **Files:** `libnd4j/include/graph/dispatch/impl/KernelLaneCoverage.cpp`
  - **Scope:**
    - Investigate why `proc-572` printed 40,000+ `Error at cast.cpp:127` lines during `coverageKeysOf()` / `describeRowSampleWithOperandType`.
    - Ensure `coverageKeysOf` memoizes cleanly across sweeps and silences expected-refusal `nd4j_printf` / `THROW_EXCEPTION` stderr spam inside `ErrorContextProbeGuard` without altering which `(base, target)` keys are admitted.
  - **Witness / Tests:** `KernelCatalogDtypeCodeTest`, `KernelLaneCoverageTest`.

- **Unit `CWU-1.3`: Vulkan eager recorded-segment reuse (`VulkanEagerExecutor`)**
  - **Files:** `libnd4j/include/graph/vulkan/VulkanEagerExecutor.h`, `libnd4j/include/graph/vulkan/VulkanEagerExecutor.cpp`
  - **Scope:**
    - Cache recorded eager command buffers / replay handles keyed by `(resolved row, operand shapes/dtypes, buffer identities)` with bounded LRU eviction and proper buffer-lifecycle invalidation.
    - Target: cut `nd4j-vulkan` `formatKernelReferenceLaneReport()` from ~56 min to <10 min.
  - **Witness / Tests:** `nd4j-vulkan` `KernelSpecCatalogConsistencyTest#referenceLaneAgreesWithNative` + Vulkan eager parity tests.

---

### Phase C2: Scoped Coverage & Section Entry Points (Header Window `CHW-1`)

**Goal:** Decouple coverage, runtime agreement, and reference execution at the native/JNI boundary so no test pays for sections or lanes it doesn't inspect.

#### Header Window `CHW-1` (Can piggyback on ADR 0201 `DHW-1` / ADR 0200 `HW-2`; 1 agent)
- **Files:**
  - `libnd4j/include/graph/dispatch/KernelLaneCoverage.h`
  - `libnd4j/include/dsp/NativeOpsDsp.h`
  - `nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/src/main/java/org/nd4j/nativeblas/NativeOps.java`
  - Backend binding files (`Nd4jCpu.java`, `Nd4jCuda.java`, `Nd4jVulkan.java`, `Nd4jLevelZero.java`, `Nd4jTpu.java`, `Nd4jHexagon.java`, `Nd4jMetal.java`, `Nd4jMinimal.java`)
- **Changes:**
  1. Add `collectKernelLaneCoverageCells(const std::set<std::string>& engines, const std::set<std::string>& rows)` and `formatRuntimeAgreementReport(const std::set<std::string>& engines)` declarations in `KernelLaneCoverage.h`.
  2. Expose `kernelSpecLaneCoverageCensusReport(const char* enginesCsv, const char* rowsCsv)`, `kernelSpecRuntimeAgreementReport(const char* enginesCsv)`, and `kernelSpecCatalogSectionReport(const char* sectionName)` in `NativeOpsDsp.h` and `NativeOps.java`.

#### Working Round C2 (Parallelizable — 2 agents, disjoint files)
- **Unit `CWU-2.1`: Implement scoped native entry points**
  - **Files:** `libnd4j/include/graph/dispatch/impl/KernelLaneCoverage.cpp`, `libnd4j/include/legacy/impl/NativeOps_dsp_shared.cpp`
  - **Scope:**
    - Filter the outer `for (const auto& entry : registry)` loop by `engines` (validating that every requested engine is known or returning an explicit empty/unavailable marker) and the inner row loop by `rows`.
    - Ensure `formatRuntimeAgreementReport` runs **only** the coverage walk needed for `COVERAGE_LANE_TOTALS` + `COVERAGE_RUNTIME_AGREEMENT` + `COVERAGE_RUNTIME_DISAGREEMENT` (zero `formatKernelReferenceLaneReport()`, zero checkable lanes, zero library semantics probes).
    - Implement `kernelSpecCatalogSectionReport(sectionName)` cleanly dispatching each of the 11 sections independently.
  - **Witness / Tests:** `KernelLaneCoverageRuntimeInvariantTest`, `KernelSpecCatalogConsistencyTest`.

- **Unit `CWU-2.2`: Wire scoped accessors into `KernelSpecContract.java` (`nd4j-api`)**
  - **Files:** `nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/src/main/java/org/nd4j/linalg/api/ops/contract/KernelSpecContract.java`
  - **Scope:**
    - Add `laneCoverageCells(String engine)` and `laneRowCoverageCells(String engine, String... rows)` with per-key caching in `KernelSpecContract`.
    - Keep `allCoverageCells()` functional for whole-catalog tests, but ensure calling `laneCoverageCells("openvino")` never triggers Triton, CPU-MLIR, Hexagon, MLX, or oneDNN sweeps.
  - **Witness / Tests:** `KernelSpecContractTest`.

---

### Phase C3: Migrate the 47 `platform-tests` Callers (Java-only — No Native Rebuild)

**Goal:** Eliminate unnecessary whole-catalog sweeps from every targeted unit/parity test.

- **Unit `CWU-3.1`: Migrate Buckets B & C (runtime invariant + single-lane + single-section tests)**
  - **Files:** `KernelLaneCoverageRuntimeInvariantTest.java`, `KernelSpecLaneRowParityTest.java`, `DeviceTypeLegalizationTest.java`, `DelegationDeclineAttributionTest.java`, `DelegationCatalogParityTest.java`, `TpuLaneCoverageListedTest.java`, `VulkanProductionEvidenceTest.java`, `AclArtifactEvidenceParityTest.java`, `AclEagerParityTest.java`, `NnapiArtifactEvidenceTest.java`, `CudnnDerivedDelegationParityTest.java`, `KernelSpecControlRowTest.java`, `KernelSpecLaneTableCoherenceTest.java`
  - **Scope:**
    - `KernelLaneCoverageRuntimeInvariantTest#censusVerdictsAgreeWithRuntimeMemberAdmissionOnEveryEngine` → `kernelSpecRuntimeAgreementReport("")`.
    - `KernelLaneCoverageRuntimeInvariantTest#mlxSuppliesStatefulRandomRowsAsNativeRegions` → `laneCoverageCells("mlx")`.
    - `KernelSpecLaneRowParityTest#openVinoPositionBesideUint32DataIsNotAdmitted` → `laneCoverageCells("openvino")`.
    - Single-section tests (`DeviceTypeLegalizationTest`, etc.) → `kernelSpecCatalogSectionReport(...)`.
  - **Witness / Tests:** Run each modified class directly on its target backend (`nd4j-native`, `nd4j-cuda-12.9`, `nd4j-vulkan`).

- **Unit `CWU-3.2`: Migrate Bucket A (single-op / few-op parity and contract tests)**
  - **Files:** Remaining ~25 Bucket A files in `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/...` (`ImageResizeGradientOpValidationTest.java`, `PointwiseConv2dLaneParityTest.java`, `GatherCentralLaneParityTest.java`, `EinsumTrsmLaneParityTest.java`, `AttentionValueDimLaneParityTest.java`, `ConvGemmLaneParityTest.java`, `PeftMatmulLaneParityTest.java`, `FusedLlmKernelSpecLaneParityTest.java`, `ImageColorKernelSpecLaneParityTest.java`, `VendorCausalConvolutionContractTest.java`, `VendorConvolutionDtypeContractTest.java`, `ValueBakedReplayGateTest.java`, `GpuRuntimeScalarReplayParityTest.java`, `IndexReduceExpressionContractRegressionTest.java`, `MiscMathLaneParityTest.java`, `StructuralMiscLaneParityTest.java`, `MiscRowsStrictLaneParityTest.java`, `KernelExprLaneDtypeParityTest.java`, etc.)
  - **Scope:** Replace `Nd4j.getNativeOps().kernelSpecCatalogReport()` with `KernelSpecContract.rowCensus(...)` or `kernelSpecRowCoverageCensusReport(...)` wherever only specific rows are inspected.
  - **Witness / Tests:** Targeted Maven Surefire run of modified classes.

---

### Phase C4: Incremental Per-Lane `probeEmission` Retirement (Tracks ADR 0201 D1 → D2)

**Goal:** Capture wall-time wins immediately as each lane reaches `EMISSION_DEFECT == 0` instead of waiting for all 11 lanes simultaneously.

- **Unit `CWU-4.1`: Allow retired lanes in `crossCheckProbeCoverage()`**
  - **Files:** `libnd4j/include/graph/dispatch/impl/KernelSpecConsistency.cpp`
  - **Scope:** Permit lanes explicitly transitioned to compositional admission (zero `EMISSION_DEFECT` verified) to omit `probeEmission` without triggering `PROBE_COVERAGE_GAP`.
- **Unit `CWU-4.2`: Retire `probeEmission` in strict wall-time priority order**
  - **Order:**
    1. `OpenVinoExprLane::probeEmission` + `ProbeCompileVerdicts` (`OpenVinoKernelExprLane.cpp`)
    2. `TritonExprLane::probeEmission` + `tritonProbeContext` / `tritonProbeMutex` (`TritonKernelExprLane.cpp`)
    3. `CpuExprLane::probeEmission` + `CpuMetadataLane::probeEmission` + `cpuProbeContext` (`CpuKernelExprLane.cpp`, automatically retiring Hexagon's duplicate sweep)
    4. `SpirvSimtLane<Flavor>::probeEmission` + `vulkanProbeContext` (`SpirvSimtLane.h`)
    5. `MlxExprLane`, `JitSimtLane`, `StableHloLane`, `AclExprLane`, `NnapiExprLane`
  - **Retirement criterion.** A probe answers in two ways (`probeRowEmission`, `EmissionProbe.h`):
    - a `rejection` is an `EMISSION_DEFECT`, which THROWs in production (`productionEmissionVerdict`). Retiring the
      probe only moves such a throw from admission to the build and takes it out of the census.
    - a typed `verdict` is a decline: the slot runs on another lane or as its native op.
    A lane's probe is retired only when (a) it returns no typed verdict and (b) a current census of that lane reads
    `EMISSION_DEFECT == 0`. A lane that has never been censused (ACL and NNAPI need an ARM / Android census) stays
    held. Their probes also build vendor objects (arm_compute `configure` / `NE*::validate`,
    `ANeuralNetworksModel_finish`), but every failure there is a `rejection`.
  - **Retained: `OneDnnExprLane::probeEmission` (ruling 2026-11-28).** oneDNN Graph is a vendor partition-query
    delegation lane, not a lowering lane whose probe only walks its own emission. Its partition `!is_supported()`
    (including the ISA-dependent `dtype_check_pass`), host-pass schedule (`scheduleUnits`) and ordered-pick
    (`orderedPickAdmission`) answers are rejections, so they are not what keeps the probe. What keeps it is the
    typed decline `LIBRARY_LIMIT:onednn_graph_narrow_float_copy`. Two sources produce it:
    - `OneDnnNarrowFloatCopyLimit`, thrown where the emission needs a copy or move form that this build measured as not
      bit-exact: `oneDnnCopyFacts`, `oneDnnLayoutMoveFacts` / `oneDnnLayoutCarrierFor`, `oneDnnQuantizedCopyExact`,
      the exact-narrow limit, and the rank > 6 Concat collapse. The emission reaches such a site only for the forms it
      actually uses, so admission cannot answer it without emitting.
    - `forwardedOutputCopyRejection`.
    The 2026-11-28 nd4j-native census reads 0 of these declines once the narrowed-value copy
    (`exactNarrowSources`) landed. They are 0 only for this build's measured facts, though. On a CPU without
    `avx512_core_bf16` / `avx512_core_fp16` / `avx2_vnni_2`, the bf16/f16 facts change, and retiring the probe would
    turn those declines into production throws. The lane therefore keeps `probeEmission` and the typed verdict.
    `EMISSION_DEFECT == 0` alone does not retire it.
  - **OpenVINO** (item 1) has a typed decline of the same kind: the bundle-only `COMPILE_SCOPE` decline when no
    precompiled model serves the slot (`OpenVinoKernelExprLane.cpp`, `probeEmission`). Before its probe retires, that
    answer needs an admission-time home.
  - **Verification per lane:** Confirm `REPORT_SECTION_MS coverage lane=<engine>` drops by ≥10× and `KernelLaneCoverageRuntimeInvariantTest` remains 0 disagreements / 0 throws.

---

### Phase C5: Optional Batch-Level Report Reuse (`run_test_batch.sh`)

- **Unit `CWU-5.1`: Share verified read-only catalog report file across Bucket D stages in one batch**
  - **Files:** `tools/agent-workflow/run_test_batch.sh`, `platform-tests/.../KernelLaneCoverageTest.java`, `KernelSpecCatalogConsistencyTest.java`
  - **Scope:** When a batch runs multiple read-only whole-catalog stages against unchanged jars, generate the report once (or reuse the gate's verified report) and pass `-Dnd4j.kernelspec.reportFile=<path>` so Bucket D stages don't pay twice in the same batch. Never share across tests that mutate routing/dispatch state.

---

## Dependency Graph

```
Phase C1 (no header window — immediate)
  ├── CWU-1.1 (REPORT_SECTION_MS telemetry)
  ├── CWU-1.2 (coverageKeysOf stderr/cast.cpp:127 storm fix)
  └── CWU-1.3 (VulkanEagerExecutor recorded-segment reuse)
        │
        ▼
Phase C2 (CHW-1, piggybacks on ADR 0201 DHW-1 / ADR 0200 HW-2)
  ├── CWU-2.1 (scoped native entry points: lane/row/runtime-agreement/section)
  └── CWU-2.2 (KernelSpecContract scoped Java accessors)
        │
        ▼
Phase C3 (Java-only, parallel)
  ├── CWU-3.1 (migrate Buckets B & C tests: RuntimeInvariant, LaneRowParity OV/MLX, etc.)
  └── CWU-3.2 (migrate Bucket A single-op tests)
        │
        ▼
Phase C4 (runs continuously alongside ADR 0201 D1→D2)
  ├── CWU-4.1 (crossCheckProbeCoverage retirement support)
  └── CWU-4.2 (delete probeEmission: OV → Triton → CPU-MLIR/Hexagon → SPIR-V → rest; oneDNN Graph retained)
        │
        ▼
Phase C5 (optional batch-level report sharing for Bucket D)
```

---

## Acceptance Metrics (Definition of Done)

| Metric | Current (2026-11-27) | After C1–C3 (Pre-D2) | After C4 / ADR 0201 D2 |
|---|---|---|---|
| `KernelSpecLaneRowParityTest` targeted slice (e.g. `proc-572` Stage 1) | ~9.5 min (full CPU census) | **< 2 min** (OV-only) | **< 15 s** |
| `KernelLaneCoverageRuntimeInvariantTest` (`proc-572` Stage 5) | > 15 min (full census + 11 sections + ref execution) | **< 5 min** (no ref execution / checkable / identity) | **< 10 s** |
| Single-op tests in Bucket A (e.g. `PointwiseConv2dLaneParityTest`) | ~10 min first call | **< 5 s** (row-scoped) | **< 2 s** |
| Full `nd4j-native` coverage census (`formatKernelLaneCoverageReport`) | 10–60+ min (cold OV) | Measured per lane via `REPORT_SECTION_MS` | **< 15 s** |
| `nd4j-vulkan` full gate (`KernelSpecCatalogConsistencyTest`) | ~56 min (near 3600 s kill) | **< 15 min** (after `CWU-1.3`) | **< 5 min** |
| Whole-catalog callers outside Bucket D (`platform-tests`) | 43 of 47 files | **0** | **0** |
| `Error at cast.cpp:127` lines emitted per census | 40,000+ | **0** | **0** |
| Per-lane / per-section timing visibility (`REPORT_SECTION_MS`) | None | **100% of sections & lanes** | **100% of sections & lanes** |

---

## Consequences

- **Positive:** Immediate 5–100× speedup on targeted parity and runtime-invariant tests even while ADR 0201 D1 is still burning down `EMISSION_DEFECT`; every lane's `probeEmission` deletion delivers immediate, measured wall-time savings; `nd4j-vulkan` stops flirting with Surefire's 3600 s kill timeout; silent hangs become diagnosable to the exact lane and section via `REPORT_SECTION_MS`.
- **Negative / Risks:** Adding scoped native entry points (`CHW-1`) touches `NativeOpsDsp.h` and `NativeOps.java` (requiring a scheduled header window + bindings rebuild per ADR 0195). Mitigated by piggybacking `CHW-1` on ADR 0201's `DHW-1` / ADR 0200's `HW-2`, while `C1` (telemetry, `cast.cpp:127` fix, Vulkan eager cache) requires **no header window** and can land immediately.
