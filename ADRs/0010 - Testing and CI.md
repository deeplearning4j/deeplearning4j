# ADR 0010: Testing and CI

## Status

Consolidated 2026-12-11 from the ADRs listed below. Each section states the former status of the ADR
it came from. The pre-consolidation originals are in git history at commit aafc8b26e8
(`git show "aafc8b26e8:ADRs/<original file name>"`).

## Consolidated ADRs

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0010 | Testing | Proposed |
| ADR-0006 | Junit 5 tag usage | Proposed |
| ADR-0056 | libnd4j Native Test Integration with Java Platform Tests | Accepted |
| ADR-0102 | Accelerator and CPU-Architecture CI Test Tiers | Proposed |
| ADR-0095 | sccache CI Build Caching | Implemented |
| ADR-0195 | Per-backend pipelines and scheduled header windows | Accepted (2026-11-25). |

## Reading guide

All tests live in and run from the platform-tests module. Former ADR-0095 (sccache) applies to CI only;
developer machines use ccache and never clear it. KernelSpec coverage gates are in ADR-0151.

## 1. Testing (ADR-0010)

**Former status:** Proposed.

End-to-end tests that need platform-specific behavior are slow to run per classifier. The ADR
proposes a separate tagged module whose tests run from the command line.

### End-to-end platform tests (ADR-0010)

- Platform-specific end-to-end tests live in their own module, tagged per ADR-0006. Its `pom.xml`
  downloads snapshots so tests run per classifier.
- Parameters: classifiers, test groups, and version (default: latest snapshots).
- A regression test is written before the fix and fails first. It passes after the fix with no
  change to its definition.

**Implementation state:** Proposed. The source does not record whether the module exists.
**Open work:** performance tests.

## 2. JUnit 5 tag usage (ADR-0006)

**Former status:** Proposed.

A common tag set lets integration tests run on a schedule while a subset gives fast feedback.

### Tag kinds (ADR-0006)

- `long-time`, `short-time`; `has-download`; `spark`, `multi-threaded`; `cpu`, `gpu`; `rng`;
  `samediff`; training; functional cross-cutting (not time-based).
- `jvm-crash`: native tests that can crash the JVM, switched off when debugging.
- Tags filter tests from the Maven command line and group them in profiles.

**Implementation state:** Proposed. The source does not record one.

## 3. libnd4j Native Test Integration with Java Platform Tests (ADR-0056)

**Former status:** Accepted.

Separate GTest and JUnit runs split CI into two jobs and made JNI-boundary failures hard to correlate.
The decision runs the native tests from `platform-tests` as JUnit 5 `DynamicTest`s.

### Execution flow (ADR-0056)

- `LibNd4jNativeTestRunner`'s `@TestFactory` calls `Libnd4jTestHelper.discoverTestSuites()`
  (`runtests --gtest_list_tests`) and creates one dynamic test per suite.
- `GTestResultParser` maps GTest XML to JUnit assertions. A missing executable skips the tests, a
  timeout kills the process, and a segfault is a failure. The executable must be prebuilt unless
  `org.nd4j.libnd4j.autobuild` is `true` (default `false`).

### Configuration (ADR-0056)

Properties: `org.nd4j.libnd4j.home`, `org.nd4j.libnd4j.chip` (`cpu`), `org.nd4j.libnd4j.test.filter`
(`*`), `org.nd4j.libnd4j.test.timeout` (30 minutes), `org.nd4j.libnd4j.test.enabled` (`true`).
Profiles: `native-tests`, `native-tests-cuda`, `all-tests`, `skip-native-tests`.

**Implementation state:** Accepted. The source records no further state.
**Open work:** parallel native execution, cached discovery, gcov or llvm-cov coverage, ASan/MSan through
Maven properties.

## 4. Accelerator and CPU-Architecture CI Test Tiers (ADR-0102)

**Former status:** Proposed.

An audit found `platform-tests` and CI unreconciled. `test-zluda` and `test-tpu` selected tags no test
carried, so they ran zero tests. `test-zluda` did not add `ZLUDA_PATH` to the forked `LD_LIBRARY_PATH`.
`-DexcludedGroups` was ignored (surefire binds `excludedGroups` to `${excludedTests}`).
The decision adds tiers that skip, not fail, without their hardware.

### Tag layer (ADR-0102)

- `TagNames` constants: `ZLUDA`, `ROCM`, `AMD_GPU`, `TPU`, `HEXAGON`, `MULTI_BACKEND`, `MULTI_DEVICE`,
  `BACKEND_DISCOVERY`.
- Accelerator tags mark environment requirements; `smoke` and `full-ci` mark cost tiers. Accelerator
  tests self-gate with JUnit assumptions on `ZLUDA_PATH` or `PJRT_PATH` / `TPU_LIBRARY_PATH`.

### Accelerator tiers (ADR-0102)

- ZLUDA: `ZludaSmokeTest` (tags `zluda,rocm,amd-gpu`) covers init, elementwise ops, cuBLAS GEMM and
  reductions. cuDNN and CUDA graph capture are out of scope. DSP `CUDA_GRAPHS` mode must not be routed
  through ZLUDA, because ZLUDA does not reliably support stream capture. CI runs on a self-hosted RDNA
  runner.
- TPU: `JTpuBackend.canRun()` returns `false` until PJRT bindings land. `TpuBackendSmokeTest` (tag `tpu`)
  is designed to fail once they do.
- Hexagon: `HexagonExecutioner` throws until hexagon-mlir bindings land. `HexagonBackendSmokeTest` locks
  `canRun()==false`.
- AMD runs through the ROCm PJRT plugin `xla_rocm_plugin.so`, loaded by the same `PjrtClientManager` as
  TPU. XLA owns graph scheduling, which avoids the CUDA-Graphs-on-AMD problem. The path carries only
  XLA-lowerable ops; the custom `.cu` kernels need SCALE or a HIP port.

### CPU-architecture tiers (ADR-0102)

- arm64 runs natively on hosted `ubuntu-*-arm` runners.
- AVX-512 artifacts run under Intel SDE (`sde64 -skx --`) on hosts without AVX-512. SDE is 5–20x slower
  and proves correctness only.
- ppc64le, s390x and riscv64 are follow-ups, not implemented.

### Mixed-runtime replay (ADR-0102)

`IslandCapturePolicy` splits slot ranges into capturable islands and eager gaps. `forRocm()` caps islands
at 128 nodes; `forCuda()` is the permissive existing behavior. `forMetal()` is unused and must not be
wired to `GEM_METAL` as-is.

### ARM Compute and oneDNN 16-bit classes (ADR-0102)

- ACL: `ARRAY_HAS_PADDED_BUFFER` has its own bit (39), so views are imported zero-copy. No runner
  executes ACL.
- oneDNN: the helpers and the oneDNN Graph and OpenVINO lanes admit BFLOAT16 and HALF compute as the
  vendor does. The new classes are UNTESTED: avx512_core without AVX512_BF16 (BFLOAT16, SDE `-skx`),
  avx512_core_fp16 without AMX-FP16 (HALF, SDE `-spr`), and avx2_vnni_2 (BFLOAT16 and HALF, DATA_TYPE
  checks only, SDE `-srf`). `OneDnnIsaAdmissionMirrorTest` asserts that plain-AVX2 hosts admit no 16-bit
  compute. Numerics are argued, not measured; no figure may cite them until a tier runs them.
- A row binding compute == storage == HALF/BFLOAT16 must add constant-bearing cells, red first, on the
  SDE tier that runs the class. A raw float constant slot read as bf16 is wrong (1.0f becomes 0x0000).

### Build and workflow changes (ADR-0102)

`buildnativeoperations.sh --zluda` sets `-DSD_ZLUDA=ON`. ZLUDA validation is CI-only, because a global
`SD_ZLUDA` define would invalidate the CUDA ccache. `-Dlibnd4j.chip=tpu` produces `libnd4jtpu.so`.
`-DexcludedGroups` is replaced by `-DexcludedTests`, and `-Domp.num.threads=1` is set in all four test
workflows. `run-cpu-tests-sanity-checks.yml` gains a `testTier` input.

**Implementation state:** Largely implemented: tag constants, ZLUDA and TPU wiring, Hexagon scaffolding,
ROCm plugin path, workflow fixes. Not implemented: ppc64le, s390x and riscv64 tiers, the native Hexagon
build, and live HIP replay and ROCm load (these need AMD hardware).
**Open work:** an arm64 or riscv64 OpenVINO runner (ADR-0196); a tier for each oneDNN 16-bit class; the
native Hexagon build.
**Rejected alternatives:** a ZLUDA or HIP bridge for AMD (sinks on CUDA Graphs); the AMD CDNA cloud as a
ZLUDA target; a local `SD_ZLUDA` build; `jax-metal` PJRT for Apple (unmaintained, not dlopen-able).

## 5. sccache CI Build Caching (ADR-0095)

**Former status:** Implemented.

CI's ccache used one bulk archive, so single entries could not be evicted and matrix variants did not
share hits. The decision replaces ccache with Mozilla sccache
v0.10.0 in all 10 CI build workflows, using the GitHub Actions Cache API as storage.

### Configuration (ADR-0095)

- `SCCACHE_GHA_ENABLED=true` with `ACTIONS_RESULTS_URL` and `ACTIONS_RUNTIME_TOKEN`.
  `SCCACHE_GHA_VERSION` comes from the `cache-suffix` input, which prevents cross-platform contamination.
- The C, C++ and CUDA compiler launchers are `sccache`. `SD_USE_SCCACHE=1` skips ccache setup, and
  `SD_DISABLE_PCH=1` is always set.
- Developer machines still use ccache. The `~/.libnd4j/dep-cache` CMake cache (`-DSD_DEP_CACHE=ON`)
  stores dependency builds, not object files.

**Implementation state:** Implemented; all 10 build workflows are migrated.
**Rejected alternatives:** the bulk ccache archive; the `nvcc_filter.py` wrapper and the SmartCcache module.

Consequence: vendor lock-in to the GitHub Actions Cache API.

## 6. Per-backend pipelines and scheduled header windows (ADR-0195)

**Former status:** Accepted (2026-11-25); the round coordinator adopted the pipeline order the same day.

Seven agent sessions share one working tree, one `blasbuild/<chip>` per chip and one `~/.m2`. One exclusive `high` lane serialized unrelated jobs, and rounds built backends one after another. Conflicts arise only when a job reads an artifact another job is writing.

### Decisions (ADR-0195 Decisions 1-5)
1. Per-backend pipelines: build order cpu, cuda, vulkan, levelzero. Each backend's batches start when its build installs.
2. Widely included headers (`system/common.h`, `op_boilerplate.h`) change only in one announced full-rebuild window, never in a working round.
3. Admission: `run_test_batch.sh cpu` (without `--gate`/`--delta`) and `pt_test_compile.sh` are `low` in `.kompile/resource-policy.json`; native builds, gated/delta and non-cpu batches, `java_install.sh` and `mvn` stay `high`. Named lanes with capacity weights replace the single lane.
4. Guard: `workflow_guard.sh` refuses (exit 75, nothing runs) `pt_test_compile.sh` while a test run or compile is live, `native_build.sh <chip>` while a test run of a backend it replaces is live, and `run_test_batch.sh` while a test compile or its own backend's jar build is live.
5. One tree, one build per chip, one repository: builds and tests run from the live working tree into the shared `blasbuild/<chip>` and `~/.m2`; no private mirrors, Maven heads or JavaCPP caches.
Work is handed out as ledgers (`tools/agent-workflow/templates/dispatch_prompt_header.txt`); a queued build, test compile or round is never a stopping point.

**Implementation state:** Named lanes are the target (`weighted-resource-admission.md`). Until they exist, the guard checks once at start and two low jobs can still race.
**Open work:** The `platform-tests` stamp hashes path, size and mtime (`workflow_common.sh:137-157`), so touching a test source marks classes stale; a content-hashed stamp is needed and is not covered here.
**Rejected alternatives:** build mirrors or source snapshots; per-agent private builds, Maven repositories or JavaCPP caches (rejected by the user 2026-11-25); one exclusive lane for all heavy work; marking everything `low` and relying on the RAM watchdog.

## Legacy anchor index

Source code cites the ADRs consolidated here by number only; no anchored citations exist.
