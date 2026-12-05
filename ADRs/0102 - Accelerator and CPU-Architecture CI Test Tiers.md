# ADR 0102: Accelerator and CPU-Architecture CI Test Tiers

## Status

Proposed

Proposed by: Adam Gibson (2 Jul 2026)

## Context

`platform-tests` already has tag-based test tiering (`smoke`, `full-ci` via `-Psmoke`/`-Pfull-ci`)
and backend/helper profiles (`test-zluda`, `test-tpu`, `test-onednn`, `test-armcompute`, `test-mps`,
`multi-backend-*`). The GitHub Actions side has build-deploy workflows per platform classifier and
snapshot-consuming test workflows (`run-tests.yml`, `run-cpu-tests-sanity-checks.yml`, etc.).

An audit (see `PLATFORM_TESTS_CI_AUDIT.md`) found the two sides were not reconciled:

1. The `test-zluda` and `test-tpu` profiles selected JUnit tag groups (`zluda,rocm,amd-gpu` / `tpu`)
   that **no test carried** — running them executed zero tests.
2. The `test-zluda` profile never injected `ZLUDA_PATH` into the forked test JVM's
   `LD_LIBRARY_PATH` (the base surefire config hardcodes CUDA toolkit paths), so ZLUDA's
   `libcuda.so` could never intercept the driver.
3. Tags used by profiles/tests (`zluda`, `rocm`, `amd-gpu`, `tpu`, `multi-backend`, `multi-device`,
   `backend-discovery`) had no `TagNames` constants.
4. `linux-x86_64-avx512` artifacts are built in CI but never executed: GitHub-hosted x64 runners are
   a hardware lottery (AMD EPYC 7763 has no AVX-512).
5. Test workflows passed `-DexcludedGroups=...`, which is silently ignored because the pom binds
   surefire `excludedGroups` to `${excludedTests}`; likewise `export OMP_NUM_THREADS=1` before
   `mvn test` is overridden by the pom's `environmentVariables` (`${omp.num.threads}`, default 32).

## Decision

### Tag layer

- Add `TagNames` constants: `ZLUDA`, `ROCM`, `AMD_GPU`, `TPU`, `HEXAGON`, `MULTI_BACKEND`,
  `MULTI_DEVICE`, `BACKEND_DISCOVERY`. Tag semantics: *accelerator tags mark environment
  requirements*; the existing `smoke`/`full-ci` tags mark *cost tiers*. A test may carry both.
- Accelerator-tagged tests must self-gate with JUnit assumptions on their environment variables
  (`ZLUDA_PATH`, `PJRT_PATH`/`TPU_LIBRARY_PATH`) so unfiltered runs skip rather than fail.

### ZLUDA tier

- `ZludaSmokeTest` (tags `zluda,rocm,amd-gpu`) exercises what ZLUDA v6 supports: backend init,
  elementwise ops, cuBLAS GEMM vs a pure-Java reference, reductions/transforms. cuDNN and CUDA
  graph capture/replay are out of scope — ZLUDA does not reliably support stream capture, so DSP
  `CUDA_GRAPHS` mode must not be routed through ZLUDA.
- `test-zluda` profile now forwards `ZLUDA_PATH`/`ZLUDA_TARGET` and prepends
  `$ZLUDA_PATH[:$ZLUDA_PATH/lib]` to the forked JVM's `LD_LIBRARY_PATH`, and enables JavaCPP
  `pathsFirst` + a ZLUDA-first `java.library.path` so ZLUDA's cublas/nvrtc drop-ins can intercept
  the JavaCPP-extracted NVIDIA libraries. Groups are overridable via `-Dzluda.test.groups`.
- CI: `run-zluda-smoke-tests.yml` on a self-hosted RDNA GPU runner (labels
  `[self-hosted, linux, amd-gpu]`); downloads a pinned ZLUDA release and normalizes the layout to
  the `ZLUDA_PATH/lib/libcuda.so` convention `JZludaBackend` expects. There are no hosted AMD GPU
  runners, and AMD's CDNA cloud (MI300X) is not a ZLUDA target — consumer RDNA hardware is required.

### TPU tier

- `JTpuBackend.canRun()` is a stub (`false`) until PJRT bindings land, so the tier validates the
  layers that exist: classpath + SPI registration, in-process `dlopen` of a PJRT/libtpu library,
  and the `Nd4jTpuHelper` availability contract (`TpuBackendSmokeTest`, tag `tpu`).
- Zero-hardware smoke: `pip install libtpu` provides the same `libtpu.so` used on Cloud TPU VMs
  (TPU VMs are x86_64 hosts), which loads on any hosted runner. `run-tpu-smoke-tests.yml` runs this
  on `ubuntu-24.04` on every dispatch, plus an optional self-hosted Cloud TPU VM job (spot
  v5litepod-1 ≈ $0.5/hr; only one process may hold the TPU — surefire stays at `forkCount=1`).

### Hexagon tier

- Same treatment as TPU: `nd4j-hexagon` had the identical `org.nd4j` groupId bit-rot and
  old-interface scaffolding; repaired to current APIs (`HexagonExecutioner` skeleton throwing
  until hexagon-mlir bindings land, `HexagonEnvironment`/`HexagonOpContext` placeholders,
  `canRun()==false` locked by `HexagonBackendSmokeTest`). New `-Phexagon` reactor profile
  (nd4j-hexagon + nd4j-hexagon-preset), `-Ptest-hexagon` platform-tests profile (group `hexagon`,
  `HEXAGON_MLIR_PATH` wiring), published from the cross-platform linux leg. hexagon-mlir is BSD-3
  open source (Qualcomm, Dec 2025), so the native `libnd4jhexagon.so` build (committed
  `SD_HEXAGON` CMake routing + `graph/hexagon/*` sources) is a from-source-buildable follow-up.

### CPU-architecture tiers

- arm64: native, free GitHub-hosted `ubuntu-*-arm` runners (already used by existing workflows).
- AVX-512: `run-avx512-sde-tests.yml` runs the `smoke`/`full-ci` tiers against the
  `linux-x86_64-avx512` snapshot artifacts under Intel SDE (`sde64 -skx --`) when the host lacks
  AVX-512, injected via the existing `-Dtest.prefix`/`bin/java` wrapper mechanism (the wrapper
  passes unknown prefixes through verbatim). SDE is 5–20x slower: correctness only, never for
  performance claims.
- ppc64le/s390x (IBM hosted-runner OSS program) and riscv64 (RISE runners,
  `ubuntu-24.04-riscv`) are documented as follow-ups, not implemented.
- Untested: the OpenVINO lane's 64-bit-integer Convert-only admission (ADR-0196; an INT64/UINT64 kernel
  admits a CONVERT to FLOAT32, HALF, BOOL or an 8/16/32-bit integer, `admitOpenVinoNodePolicy`) is witnessed
  on x86_64 only (`DspOpenVinoIntegerPrecisionTest#testInt64ConvertOnlyCastsPast2pow31`). On arm64 and riscv64
  it rests on the vendored OpenVINO 2026.0 source alone: no ISA folds an i64/u64 Convert into an Eltwise load
  (`Eltwise::canFuseParent`, `nodes/eltwise.cpp:1148-1168`; the ARM64 branch's
  `EltwiseJitExecutor::supports` accepts only f16/f32/i32/i8/u8 inputs,
  `nodes/executors/jit/eltwise.cpp:415-419, 498-516`). The lane delegates to the plugin there and the tier
  stays untested until an arm64/riscv64 OpenVINO runner exists.

### oneDNN 16-bit ISA classes (UNTESTED on our hosts)

The oneDNN helpers, the oneDNN Graph lane and the OpenVINO lane admit BFLOAT16 / HALF compute
exactly where the vendor itself does (`graph/kernelspec/OneDnnElements.h`): `oneDnnIsaComputesAt`
mirrors oneDNN 3.8.1 `src/cpu/platform.cpp:109-170` (`has_data_type_support`, and
`has_training_support` for the checks a training or non-inference op runs), and
`openVinoCpuIsaComputesAt` mirrors OpenVINO 2026.0.0
`src/plugins/intel_cpu/src/utils/precision_support.cpp:16-45` (`hasHardwareSupport`). The former gate
(BFLOAT16 only from AVX512_BF16, HALF only from AMX-FP16) was narrower than both vendors.

No host of this project runs the classes that change. They are admitted by the delegate-and-document
ruling for vendor paths we cannot exercise, and listed here as UNTESTED until a tier runs them:

| Class | Newly admitted | Note | Covering tier (not implemented) |
|---|---|---|---|
| avx512_core without AVX512_BF16 (Skylake-SP/X, Cascade Lake, Ice Lake) | BFLOAT16 compute, forward and training | oneDNN EMULATES bf16 arithmetic on this class | SDE `-skx` / `-icx` (the existing `run-avx512-sde-tests.yml` wrapper) |
| avx512_core_bf16 (Cooper Lake, Zen 4 / Zen 5) | none (already admitted) | native bf16 | SDE `-cpx` |
| avx512_core_fp16 without AMX-FP16 (Sapphire / Emerald Rapids) | HALF compute, forward and training | native f16 | SDE `-spr` |
| avx2_vnni_2 (Sierra Forest, Arrow Lake / Lunar Lake class) | BFLOAT16 and HALF compute, DATA_TYPE checks only (not TRAINING) | bf16 / f16 through AVX-NE-CONVERT | SDE `-srf` / `-arl` |

The plain-AVX2 hosts we run (AMD Zen 3) admit no 16-bit compute before or after the change;
`OneDnnIsaAdmissionMirrorTest` asserts that, and holds both mirrors to tables transcribed from the
vendored sources at every named `dnnl_cpu_isa_t` level, so the admission RULE is tested even where
the vendor arithmetic is not.

Numerics on the untested classes are argued, not measured: every native fix-up band in the oneDNN
helpers (`onednnPrimitives.cpp`) is keyed on input values and native's own semantics, never on the
ISA, and the declared HALF / BFLOAT16 policy figures (`TranscendentalUlpBounds.h`) are f32 compute
plus one storage round, the composition the emulated avx512_core bf16 path also performs. A tier
that runs a class above turns this reasoning into a measurement; until then no figure may cite it.

#### oneDNN Graph lane constants at 16-bit compute (latent, UNTESTED)

The oneDNN Graph lane types every scalar constant at the lane's compute type (`requestConstant`), and
`OneDnnGraphBackend` binds the constant's float slot at that logical tensor's dtype. Under BFLOAT16 /
HALF compute the slot therefore holds the value rounded once to that type (`kernelspec::roundToStorage`,
native's `static_cast<T>(double)`) and encoded as its 2-byte word (`oneDnnConstantSlot`); a raw float
slot read as bf16 turns 1.0f into 0x0000.

No row reaches that path today. `bindTypes`' 16-bit branch needs compute == storage == BFLOAT16 / HALF
and `oneDnnIsaComputes`, and every stage binding of the current catalog widens or declines 16-bit
storage: MAP NATIVE_FLOAT computes in FLOAT32, the STORAGE-compute predicates bind BOOL storage, WINDOW
holds HALF / BFLOAT16 as FLOAT32, SEQUENCE_MASK is storage-only, casts widen (WIDEN_HALF_BF16), updaters
compute in DOUBLE_OR_FLOAT32, and scatter and the loss / scan / reduce accumulators widen. The plain-AVX2
hosts we run (`ONEDNN_ISA_EFFECTIVE` avx2) admit no 16-bit compute at all, and `DNNL_MAX_CPU_ISA` only
caps the ISA, so it cannot be raised here either.

A witness cell that cannot go red on any host is not a witness, so none exists. The precondition that
makes the bug reachable is **a row binding compute == storage == HALF/BF16 on an AVX512-FP16/BF16 host**
(avx2_vnni_2 also admits the DATA_TYPE checks, table above). Whoever adds such a row adds, in the same
change, BFLOAT16 and HALF cells for a constant-bearing expression through ONEDNN_GRAPH, red first against
the raw-slot binding, on the SDE `-cpx` / `-spr` / `-srf` tier that runs the class.

### Native build integration (TPU, ZLUDA, Hexagon)

- **TPU native**: `pjrt_c_api.h` vendored in-tree (`include/external/pjrt/`, pinned openxla
  commit); `BuildTPU.cmake`/`TpuConfiguration.cmake` restructured to the MainBuildFlow
  `target_sources` pattern; `-Dlibnd4j.chip=tpu` → `libnd4jtpu.so` (~192MB), libtpu dlopen'd at
  runtime (no link-time proprietary dep, verified via `ldd`), no python. `build-deploy-linux-tpu.yml`.
- **ZLUDA native**: `--zluda <ON|AMD|INTEL|AUTO>` in `buildnativeoperations.sh` →
  `-DSD_ZLUDA=ON [+ -DSD_ZLUDA_TARGET]` → existing `ZludaConfiguration.cmake`; `-Dlibnd4j.zluda`
  pom passthrough. Rides the **cuda** chip build (binary drop-in, no separate lib). CI-only
  validation (`build-deploy-linux-zluda.yml`, `install` not `deploy`) — a local build is avoided
  because a global `SD_ZLUDA` define would invalidate the CUDA ccache; a published ZLUDA-flavored
  artifact would need its own classifier, not the stock CUDA coordinates.
- **Hexagon native**: `-Phexagon` reactor + `libnd4j.chip=hexagon` → `libnd4jhexagon.so`,
  `BuildHexagon.cmake` modernized like BuildTPU, hexagon-mlir runtime dlopen'd (BSD-3, no SDK at
  build time). `build-deploy-linux-hexagon.yml`.
- **AMD via ROCm PJRT (the recommended AMD path, not a CUDA-compat bridge)**: AMD is NOT a separate
  backend. The ROCm PJRT plugin `xla_rocm_plugin.so` (from the `jax-rocm7-pjrt` wheel) is loaded by
  the SAME native `PjrtClientManager` as TPU — the uniform `GetPjrtApi()` C ABI. `PjrtClientManager`
  was generalized (`.cpp`-only, TPU target) to resolve any plugin via `PJRT_PLUGIN_LIBRARY_PATH` /
  `ROCM_PJRT_PATH` (direct `.so` or a dir), falling back to the libtpu defaults. This sidesteps the
  CUDA-Graphs-on-AMD problem that sinks ZLUDA/HIP because XLA owns graph scheduling, and covers
  **both CDNA (MI300X) and RDNA**. Plugin obtained **python-free** via
  `libnd4j/scripts/fetch-pjrt-plugin.sh rocm` (curl+jq+unzip of the wheel). `RocmPjrtSmokeTest`
  (`-Ptest-rocm`, tags `rocm,amd-gpu`) validates existence + `GetPjrtApi` export (pure-Java ELF
  dynsym reader — no toolchain) anywhere; real in-process load needs a ROCm 7 host (deps:
  `libamdhip64.so.7`/`librocblas.so.5`/`libMIOpen.so.1`). `run-rocm-pjrt-smoke-tests.yml` is
  two-tier (hosted static-validate + optional self-hosted AMD). Limit: carries only XLA/HLO-lowerable
  ops (the SameDiff/decode subgraph), NOT the custom `.cu` kernel library — that gap needs SCALE or a
  HIP port (see the compile-time-bridge research).
- CPU/CUDA regression builds pass after the shared-tree-free native changes (only chip-specific
  sources + cmake touched).

### Mixed-runtime replay (islands + gaps) across backends

- `IslandCapturePolicy` (`libnd4j/include/graph/IslandCapturePolicy.{h,cpp}`) — backend-neutral
  partitioner that splits a slot range into capturable islands + eager gaps from op-traits + node
  counts, with per-backend profiles: `forCuda()` (permissive — today's behavior), `forRocm()`
  (≤128-node islands, attention/host-callback/dynamic-index → gaps, matching vLLM PIECEWISE +
  ROCm/hip #3887's stale-pointer threshold). `forMetal()` also exists (≤64-node islands for an
  MTLIndirectCommandBuffer command cap) but is stale/unused (zero production callers, same as
  `forCuda()`/`forRocm()`); it modeled an ICB-replay producer that was retired (see the Apple/Metal
  bullet below) and must not be wired to `GEM_METAL` as-is. Proven by a standalone gtest: 25/25
  (no GPU needed). This generalizes the CUDA backend's implicit `perIslandSafetyBytes` bail-out
  into an explicit policy and is what lets hipGraph replay survive ROCm's platform bugs by sizing
  islands under the safe threshold.
- `HipGraphBackend`/`HipRuntimeManager` (`libnd4j/include/graph/hip/`, `#ifdef SD_HIP`) — the ROCm
  GraphBackend on the same seam, dlopen-opaque `libamdhip64` (no ROCm headers, compiles on Linux),
  per-island `hipGraphLaunch` replay + eager gaps, consuming `IslandCapturePolicy::forRocm()`.
  Syntax-verified here; live replay + the slot-executor capture-stream injection validate on AMD.
- Apple/Metal: `MlxGraphBackend` (kEngineMlx; rebuilds its graph from live MLX arrays on every
  call, no persistent capture/replay object) + MPS per-op helpers (gaps) realize Apple GPU
  execution natively. **Correction (2026-11-07):** this bullet previously also claimed a
  `MetalReplayHandle` (`MTLIndirectCommandBuffer` replay) already realized "the same mixed
  runtime natively — no bit-rot." That scaffold had zero production callers (ADR-0139 §8/§12 Open
  Question 2) and consumed a `kEngineMetal` KernelSpec lane that could only ever decline — no MSL
  producer existed or ever would behind it. Both are deleted; resolved in ADR-0141's
  lane-retirement entry. Gap: the JavaCPP MLX preset must be generated on macOS. jax-metal PJRT is
  NOT viable (unmaintained, not dlopen-able) — Apple is native MLX, not PJRT-reuse.
  `nd4j-metal`/`-preset` Java stubs + `-Ptest-metal` + `MetalBackendSmokeTest` +
  `run-mlx-smoke-tests.yml` (macos-14) built here.

### ARM Compute untested tier

The ARM Compute (ACL) helpers delegate to the vendor library. No runner in this tier executes them,
so the changes below are documented rather than tested.

- **Views import zero-copy since ARRAY_HAS_PADDED_BUFFER got its own bit (39).** It used to be
  ARRAY_IS_VIEW's bit 25, so `NDArray::hasPaddedBuffer()` was true for every flagged view and every
  ACL site handled a view as a padded buffer. A view now takes the plain-array path. Truly padded
  buffers are unchanged. The sites:
  - `armcomputeUtils.cpp` `armImportOf`: base `buffer()` (already view-shifted), first-element offset
    0, total bytes = the view's extent. It used to take `primary()` with offset `NDArray::offset()`
    and the whole DataBuffer length. Both address the same bytes; the new form is the one unflagged
    views already took.
  - `armcomputeUtils.cpp` `armImportBase`: `buffer()` for a view. It pairs with `armImportOf`;
    `getArmTensorInfo` and `getArmTensor` read the same flag at the same time.
  - `armcomputeUtils.h` `ArmFunction` / `ArmFunctionWeighted`: a view takes `getArmTensorInfo`, then
    a staged copy if the info has padding, else an import of `buffer()`. It used to take
    `getArmTensor` (an import at the allocation base).
  - Zero-copy import when the tensor info has no padding: `aclPrimitives.cpp`
    `armPrepareCachedTensor` and its four call sites (the gather table and output, two
    `NEFill`-family operands), `aclResamplePrimitives.cpp` (input and output) and
    `aclLayoutPrimitives.cpp` (both import checks). These sites used to stage every view through a
    copy.
  - `AclGraphBackend.cpp` segment binding: a dense-C view is imported, not staged.
- **The cached-artifact argument.** `DelegationArtifactCache` keys on the call fingerprint
  (`RowDispatch.cpp` descriptor key: dtype, quant format, order, shape, strides). The key carries
  neither the view offset nor any shape flag, so flagged and unflagged operands with equal strides
  share one entry. This was true before the split and stays safe after it:
  - `armRebindCachedTensor` re-imports `array->buffer()` on every call, so an imported decision does
    not depend on the offset.
  - A staged decision copies through the tensor's own info.

### Workflow fixes

- `-DexcludedGroups=...` → `-DexcludedTests=...` and `-Domp.num.threads=1` in all four test
  workflows; `run-cpu-tests-sanity-checks.yml` gains a `testTier` input (`classes|smoke|full-ci`)
  wiring the tag tiers into CI.

## Consequences

### Advantages

- `-Ptest-zluda` / `-Ptest-tpu` now select real tests with correct environment wiring; ZLUDA and
  TPU readiness can be exercised from GitHub Actions today (TPU without hardware).
- AVX-512 artifacts get deterministic execution coverage for the first time.
- Group exclusions in CI actually take effect (previously the full suite minus nothing was eligible).

### Disadvantages / risks

- ZLUDA interception of JavaCPP-extracted `libcublas`/`libnvrtc` (absolute-path `System.load`)
  is best-effort via `pathsFirst`; may require OS-level library replacement on the runner. The
  smoke test reports what was actually loaded to make iteration cheap.
- The TPU tier locks the current stub contract (`canRun()==false`); when PJRT bindings land the
  smoke test fails intentionally, forcing an upgrade to real device-enumeration checks.
- SDE emulation cannot validate performance, only correctness.
