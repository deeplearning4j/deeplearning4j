# ADR: TPU Backend

## Status

Accepted

Proposed by: Adam Gibson (January 2025)

Updated: March 2026 — Added C++ graph replay architecture (PJRT compilation caching, HLO IR builder, TpuGraphBackend)

Updated: November 2026 — Added the PJRT CPU oracle execution target of the StableHLO lane and module verification by the real PJRT compile (see "PJRT CPU oracle execution target" and "Acquiring a PJRT CPU plugin")

Discussed with: Development Team

## Context

Google Cloud TPUs (Tensor Processing Units) are custom-designed ASICs optimized for large-scale machine learning workloads. TPU v4 and v5 generations offer significant advantages for training and inference:

- **High memory bandwidth**: TPU v5p provides 96GB HBM per chip (vs. 24GB on RTX 4090)
- **Native bfloat16**: TPUs are architected around bfloat16 precision, achieving higher throughput than FP32 without significant accuracy loss
- **Multi-chip scaling**: TPU pods connect hundreds of chips via high-bandwidth inter-chip interconnect (ICI), enabling efficient data and model parallelism
- **HLO compilation**: XLA's High-Level Operations compiler performs whole-graph optimization, including operator fusion, layout assignment, and memory planning

ND4J currently supports CUDA (NVIDIA GPUs) and native CPU backends. Adding TPU support enables:

1. Running existing SameDiff models on Google Cloud TPU infrastructure
2. Leveraging TPU pods for large-scale training that exceeds single-GPU memory
3. Using bfloat16 natively for efficient inference
4. Accessing TPU-specific optimizations (MXU utilization, ICI communication)

The integration uses Google's PJRT (Portable Runtime) API — a hardware-agnostic runtime that provides a uniform interface for compiling and executing HLO computations on TPUs, GPUs, and CPUs.

## Decision

We implement a TPU backend for ND4J using the PJRT API, following the established backend pattern (Nd4jBackend, Environment, NDArrayFactory, OpExecutioner).

### Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                    ND4J API Layer                                    │
│  Nd4j.create(), INDArray.add(), SameDiff.output()                   │
└──────────────────────────────┬─────────────────────────────────────┘
                               │
                               ▼
┌────────────────────────────────────────────────────────────────────┐
│                    JTpuBackend                                      │
│  extends Nd4jBackend                                                │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ TpuEnvironment                                                │  │
│  │  - Delegates the complete Environment contract to native C++  │  │
│  │  - Device count/name/memory comes from the PJRT client         │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ TpuExecutioner                                                │  │
│  │  extends NativeOpExecutioner                                  │  │
│  │                                                               │  │
│  │  Custom eager ops + DSP share trait/KernelSpec lowering        │  │
│  │  KernelExpr → StableHLO → PJRT replay                         │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ Host-native NDArray / CpuNDArrayFactory                        │  │
│  │  - One Java buffer/deallocation/serialization contract         │  │
│  │  - PJRT buffers are transient native replay resources          │  │
│  └──────────────────────────────────────────────────────────────┘  │
└──────────────────────────────┬─────────────────────────────────────┘
                               │
                               ▼
┌────────────────────────────────────────────────────────────────────┐
│                    PJRT (Portable Runtime)                           │
│                                                                     │
│  ┌──────────────────┐  ┌──────────────┐  ┌─────────────────────┐  │
│  │ PJRT Client      │  │ PJRT Device  │  │ PJRT Loaded         │  │
│  │ - Device enum    │  │ - TPU chip   │  │   Executable        │  │
│  │ - Plugin load    │  │ - HBM alloc  │  │ - Compiled HLO      │  │
│  │ - Compile        │  │ - Execute    │  │ - Cached per shape   │  │
│  └──────────────────┘  └──────────────┘  └─────────────────────┘  │
└──────────────────────────────┬─────────────────────────────────────┘
                               │
                               ▼
┌────────────────────────────────────────────────────────────────────┐
│                    TPU Hardware                                      │
│                                                                     │
│  TPU v4: 275 TFLOPS BF16, 32GB HBM, 8 cores/chip                  │
│  TPU v5e: 197 TFLOPS BF16, 16GB HBM, 8 cores/chip (cost-opt)     │
│  TPU v5p: 459 TFLOPS BF16, 96GB HBM, 8 cores/chip (perf-opt)     │
└────────────────────────────────────────────────────────────────────┘
```

### Module Structure

```
nd4j/nd4j-backends/nd4j-backend-impls/
├── nd4j-tpu/
│   └── src/main/java/org/nd4j/linalg/jtpu/
│       ├── JTpuBackend.java          # Backend discovery via SPI
│       ├── TpuEnvironment.java       # Native Environment facade
│       ├── TpuStatisticsProvider.java
│       └── ops/
│           ├── TpuExecutioner.java   # Host-native + DSP TPU identity
│           └── TpuOpContext.java     # Shared opaque native context
│
├── nd4j-tpu-preset/
│   └── src/main/java/org/nd4j/
│       ├── Nd4jTpuPresets.java       # JavaCPP NativeOps binding
│       └── Nd4jTpuHelper.java        # NativeOps base class
```

### Backend Discovery

`JTpuBackend` is discovered via Java SPI (`ServiceLoader<Nd4jBackend>`):

```java
public class JTpuBackend extends Nd4jBackend {
    @Override
    public int getPriority() {
        return midpoint(BACKEND_PRIORITY_CPU, BACKEND_PRIORITY_GPU);
    }

    @Override
    public boolean canRun() {
        // 1. Check PJRT library is loadable
        // 2. Check TPU devices are accessible
        // 3. Check sufficient permissions
        return pjrtClientAvailable && tpuDeviceCount > 0;
    }

    @Override
    public Environment getEnvironment() {
        return TpuEnvironment.getInstance();
    }
}
```

Priority is set higher than CPU (0) but lower than native CUDA (100), ensuring TPU is preferred over CPU when available but doesn't interfere with CUDA on hybrid systems.

### PJRT Execution Model

SameDiff DSP segments are lowered to StableHLO MLIR and executed through PJRT:

```java
public class TpuExecutioner extends NativeOpExecutioner {
    // Canonical CustomOps enter the same native StableHLO/PJRT lowerer as DSP.
    // Legacy numbered ops fail until given canonical KernelSpecs.
}
```

**Compilation Caching**: StableHLO compilation is expensive (100ms-10s
depending on graph complexity). The DSP plan cache is keyed by graph boundary
shapes and each TPU replay handle owns the loaded executable for that shape.
Shape drift replaces the handle rather than mutating a READY executable.

**Shape Calculation**: Shape inference runs on the host CPU, not on TPU. This avoids device round-trips for shape computation and reuses existing C++ shape functions.

### TPU Environment

`TpuEnvironment` delegates the complete public Environment contract to the
generated native `sd::Environment` binding. Java-only tracking flags remain in
the facade, while device identity and memory telemetry come from NativeOps/PJRT:

```java
Environment env = TpuEnvironment.getInstance();
int devices = Nd4j.getNativeOps().getAvailableDevices();
long hbm = Nd4j.getNativeOps().getDeviceTotalMemory(deviceId);
```

No capacity or core count is guessed from environment-variable TPU version
strings; the active PJRT client is the device authority.

### Native Binding Strategy

JavaCPP presets (`Nd4jTpuPresets`) expose the same backend-neutral `NativeOps`
ABI used by the native and CUDA backends:

```java
@Properties(target = "org.nd4j.linalg.jtpu.bindings.Nd4jTpu",
            link = "nd4jtpu")
public class Nd4jTpuPresets implements InfoMapper {
    // Maps NativeOps/NativeOpsDsp. Raw PJRT objects remain native-owned.
}
```

`PjrtClientManager` uses the typed PJRT C API for ABI stability, but resolves
`GetPjrtApi` from the selected plugin at runtime. `libnd4jtpu` never links or
preloads `libtpu.so`; the manager validates the API version, initializes the
plugin, creates the client, verifies that the platform is the selected target's
(TPU by default, `cpu` for the PJRT CPU oracle below), and enumerates
addressable devices.

### Data Transfer Model

Java NDArrays remain host-native and continue to use the mature ND4J buffer,
workspace, serialization, and deallocation contracts; this does not authorize
host numerical fallback. A compiled DSP or eager descriptor
segment records deterministic boundary input/output indices. At replay time,
`TpuReplayHandle` creates typed `PJRT_Buffer` inputs (dtype, dimensions and byte
strides), executes the loaded StableHLO program, waits for completion, copies
the exact boundary outputs into dense C-order NDArrays, and destroys all
transient events and buffers. Raw PJRT handles never cross the JNI boundary.

Persistent device-resident boundary buffers may be added later behind the same
native replay-handle ownership contract; they must be keyed by ND4J buffer
generation and device identity rather than represented by a second Java array
class.

### PJRT CPU oracle execution target

**Problem.** Everything the StableHLO emitter writes is type-checked by exactly one component: the compiler of the
PJRT plugin that runs it. The check that sat in front of that compile could not stand in for it.
`StableHloGraphLowering` parsed its own output with an MLIR context in which no StableHLO dialect is registered and
unregistered dialects are allowed; an unregistered dialect parses generic-form operations only, so that check neither
parsed the custom assembly the lowering writes nor type-checked one StableHLO operation. An emitter defect that writes
an invalid module (audit finding U1: whether `stablehlo.abs`, `negate` and `power` are valid over the unsigned element
types the emitter feeds them was never established) therefore surfaced, if at all, on TPU hardware, and
`TpuGraphBackend::isAvailable()` refused every platform that was not a TPU, so a machine without one could not compile
or execute the lane's output at all.

**Decision: one lane, two execution targets.** The targets differ only in which PJRT plugin is loaded:

| | TPU target (default) | PJRT CPU oracle target |
|---|---|---|
| Selected by | nothing configured | `-Dnd4j.environment.pjrtCpuPlugin=<plugin>` or `ND4J_PJRT_CPU_PLUGIN=<plugin>` |
| Plugin | discovered: `PJRT_PLUGIN_LIBRARY_PATH`, `ROCM_PJRT_PATH`, `PJRT_PATH`, `TPU_LIBRARY_PATH`, then `libtpu.so` | exactly the configured plugin; nothing else is probed and nothing falls back to libtpu |
| Client platform | must contain `tpu` (unchanged) | must be `cpu`; any other platform is refused |
| Admission rule | the TPU capability profile (`kernelspec::applyStableHloCapabilities`) | the same profile, unchanged |
| Lane, graph mode, executioner | `TpuGraphBackend`, `GraphExecutionMode.TPU` (native code 13), the TPU executioner | the same |

The oracle is **not** a lane, an engine, a graph mode or a KernelSpec profile of its own. The device profile registered
for every CPU-client device is the TPU profile (no hardware fp64 or fp8, the same storage and compute types, with
DOUBLE and FP8 legalized by the lowering exactly as for a TPU), so the oracle is offered the rows a TPU is offered and
no others. Only identity differs: the profile's device id carries `[pjrt-cpu-oracle]` and its accelerator name ends
`[PJRT CPU oracle, TPU capability profile]`, so no audit, cache key or coverage census can mistake the oracle for TPU
hardware. Every lane-enumerating test sees the one `TPU` lane, and with the option unset nothing about a TPU's
discovery, admission or execution changes.

**Option and resolution.**

- `nd4j.environment.pjrtCpuPlugin` (`ND4JSystemProperties.ENV_PJRT_CPU_PLUGIN`) wins over `ND4J_PJRT_CPU_PLUGIN`
  (`ND4JEnvironmentVars.ND4J_PJRT_CPU_PLUGIN`), as for every `nd4j.environment.*` option. The value is a plugin file, a
  directory holding one of `pjrt_c_api_cpu_plugin.so`, `libpjrt_c_api_cpu_dynamic.so`, `libpjrt_c_api_cpu_plugin.so`
  (looked up in that order), or a bare shared-object name left to the dynamic loader. Surrounding whitespace is dropped.
- Native: `sd::config::PjrtConfig` (`Environment::getInstance().pjrt()`: `cpuPlugin()`, `setCpuPlugin()`,
  `targetStatus()`), listed in all eight presets, with `initFromEnvironment()` reading the variable. Java:
  `PjrtEnvironmentConfig` (`pjrtCpuPlugin()`, `setPjrtCpuPlugin(String)`, `pjrtTargetStatus()`), composed into
  `Environment` and routed by `TpuEnvironment` to `pjrt()`; on a backend without a PJRT client the setter is inert, like
  the other backend-specific options. `JTpuBackend` applies the property to the native config before every
  `initializeDevicesAndFunctions()` and reads the value back; a property that did not take (a generated `Nd4jTpu`
  binding that predates `PjrtConfig.h` leaves the setter on its inert default) is an error that names the rebuild, never
  a silent fall-through to a TPU plugin.
- One PJRT client exists per process and is created on first use, so the option must be set at JVM start (`-D...`);
  changing it afterwards does not replace a client that exists. `platform-tests/pom.xml` forwards
  `-Dnd4j.environment.pjrtCpuPlugin` (default empty) to the forked JVM as the system property and as
  `ND4J_PJRT_CPU_PLUGIN`.

**Honest availability.** `PjrtClientManager::isExecutionTarget()` (the oracle's CPU client, or a TPU platform) is the one
predicate behind `getAvailableDevices()`, the device name and memory queries and `TpuGraphBackend::isAvailable()`, so
`JTpuBackend.canRun()` is true exactly when the selected target is up. A client of any other platform, with no oracle
option, stays refused: a CPU plugin named only by `PJRT_PLUGIN_LIBRARY_PATH` does not select the backend
(`TpuBackendSmokeTest.nonTpuPjrtPluginCannotSelectBackend`). A plugin that is configured but cannot be brought up
(missing path, directory without a known plugin name, `dlopen` failure, no `GetPjrtApi`, an ABI mismatch, no client, a
platform other than `cpu`) leaves the backend unavailable and the cause readable from `Environment.pjrtTargetStatus()`,
for example `PJRT CPU oracle unavailable (plugin '/x/y.so'): failed to load the configured plugin '/x/y.so'
(nd4j.environment.pjrtCpuPlugin / ND4J_PJRT_CPU_PLUGIN): <dlerror>`; `JTpuBackend.canRun()` logs it at WARN. A target
that is up reads `PJRT CPU oracle (plugin '...', platform 'cpu', <n> device(s), TPU capability profile)`. The oracle
never retargets to a TPU plugin, and a TPU never answers for an oracle that was asked for. In the test tree only an
unconfigured oracle (no option) skips the oracle tests, through a JUnit assumption that carries the reason. A plugin
that WAS configured is never skipped: a path that names nothing loadable (a missing file, a directory holding no known
plugin name) fails with that reason, and a plugin that is present but cannot be brought up (no `GetPjrtApi`, an API
major this build does not speak, a platform other than `cpu`, no client) fails with the native verdict. That holds in
the lane-enumerating harnesses too (`PjrtCpuOracle.tpuLaneAvailable()` and `assumeNd4jCanInitialize()`), so a green
StableHLO-lane run never means a configured oracle silently did not run.

**Module verification is the PJRT compile.** `StableHloGraphLowering::lower` no longer gates a module on a local MLIR
verification; `PJRT_Client_Compile` (`TpuReplayHandle::finalize`, reached from `TpuGraphBackend::compileInternal` and
`TpuEagerExecutor`) type-checks every StableHLO operation against the plugin's own dialect, on a TPU and on the oracle
alike. A module the compiler rejects fails loudly, with the module and the plugin's diagnostic in one message
(`PjrtClientManager::describeRejectedProgram`):

```
PJRT StableHLO compilation failed: <plugin diagnostic>
--- rejected mlir module (<n> bytes) ---
<the module text>
--- end of rejected module ---
```

Forced `GraphExecutionMode.TPU` throws it, the segment audit's first slot carries it as its reason, `DSP_DIAG(COMPILE)`
records `TpuGraphBackend: admitted segment [a-b] failed: <diagnostic>`, and the eager path throws `TPU eager PJRT
compilation failed: ...`. Nothing is retried on another lane and nothing runs on the host. The lane-parity harness takes
that segment line as the lane's own failure cause (the failure pattern of `LaneUnderTest.TPU`), so a failing row names
the PJRT diagnostic.

**Tests** (`platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/`):

| Test | What it holds |
|---|---|
| `backends/PjrtCpuOracleTest` | option resolution (property over environment, placeholders unset); absence reasons judged on the file system; skip-with-reason; a plugin that cannot be loaded is reported and never falls back; the option reaches the native config; the target status; the device authority; the lane compiles, executes and replays through the TPU executioner |
| `backends/PjrtCpuOracle` | the shared helper: `configuredPlugin()`, `absenceReason()`, `assumePluginPresent()`, `requireOracleBackend()` (skips when absent, fails when present but down), `tpuLaneAvailable()` |
| `autodiff/samediff/LaneUnderTest` (`TPU`) | the one lane of the harness, available when nd4j-tpu has a PJRT target and the TPU executioner is primary; its skip message names what the oracle lacks |
| `autodiff/samediff/KernelPrimitiveValueTest` | the value rows against native, within the declared ULP of `TranscendentalUlp` (`KernelCatalogComparison.assertWithinDeclaredLaneBound`), plus the U1 and U3 rows below |
| `autodiff/samediff/KernelSpecLaneRowParityTest` | the catalog-driven `(lane, row, dtype)` harness; class-level skip when Nd4j cannot initialize |
| `backends/TpuBackendSmokeTest` | unchanged contracts; the non-TPU-plugin check steps aside only for an explicit oracle option |

- **U1** (abs and negate over UINT8 through UINT64; power over every integer storage is the `pow` rows of
  `integralPromotionRows`): closed forms, so on the oracle they are the executable answer to whether the emitter's
  unsigned modules compile.
- **U3** (passes that accumulate in DOUBLE): a DOUBLE `reduce_sum` and `reduce_mean` whose partial sums are right only at
  53 bits, and native-defined `reduce_variance` / `reduce_stdev` rows over FLOAT, DOUBLE, HALF and BFLOAT16, whose
  accumulator is double for every storage. A lane that declines such a row skips it through its own census cause; one
  that admits it is held to the exact answer.
- **Native reference.** The TPU artifact has no libnd4j CPU kernels (its eager and DSP paths are the descriptor path
  through StableHLO/PJRT), so "native" is not an independent reference in that JVM. Rows whose expectation is native's
  own output are read from a receipt an nd4j-native JVM wrote (`NativeReferenceReceipt`): digest-checked, refused when
  it came from any producer but libnd4j's CPU executioner, and a row it does not hold FAILS (the receipt is stale: it
  was produced from a different case table). Only a run with no receipt configured skips, with the way to produce one.
  `KernelPrimitiveValueTest#writeNativeReferenceReceipt` writes it; `-Dkernel.primitive.nativeReceipt=<file>` names it:

```
# 1. under nd4j-native (default profile): write the receipt
cd platform-tests && /home/agibsonccc/dev-apps/mvn/bin/mvn test \
  -Dtest=KernelPrimitiveValueTest#writeNativeReferenceReceipt \
  -Dkernel.primitive.nativeReceipt=/tmp/native-reference.receipt 2>&1 | tee /tmp/native-receipt.log

# 2. under nd4j-tpu on the PJRT CPU oracle: hold the StableHLO lane to it
cd platform-tests && /home/agibsonccc/dev-apps/mvn/bin/mvn test -Ptest-tpu -Dtpu.test.groups=fast \
  -Dnd4j.environment.pjrtCpuPlugin=/opt/pjrt/pjrt_c_api_cpu_plugin.so \
  -Dkernel.primitive.nativeReceipt=/tmp/native-reference.receipt \
  -Dtest=KernelPrimitiveValueTest 2>&1 | tee /tmp/kpv-pjrt-cpu.log
```

  `PjrtCpuOracleTest` needs only `-Ptest-tpu` and the option. `KernelSpecLaneRowParityTest` carries no JUnit tag, so
  the profile's default `tpu` group filter selects none of it: pass `-Dtpu.test.groups=` (empty), as
  `tools/agent-workflow/workflow_common.sh` does for nd4j-tpu. In a TPU-artifact JVM its oracle has two tiers
  (`KernelSpecLaneRowParityTest.oracleFor`). The backend-free reference lane answers first (it is compiled into the
  artifact, runs no PJRT code, and is the oracle outright whenever it answers): a bit-exact statement about the lane
  against the central program. Only a row the reference lane declines falls back to the artifact's own eager path
  (one StableHLO module per op), a consistency check that is weaker than "equals native" and is labelled
  `artifact-eager (not native)` in failure text (`ExpectedSide.ARTIFACT_EAGER`); the native verdict on the StableHLO
  lane is `KernelPrimitiveValueTest`'s.

#### Acquiring a PJRT CPU plugin

The plugin is a shared object that exports `GetPjrtApi`. It is not a Maven artifact and no test downloads one. Two
routes:

1. **`libnd4j/scripts/fetch-pjrt-plugin.sh cpu [dest-dir]`**, the repository's python-free fetcher (needs curl, jq and
   unzip). It reads the PyPI metadata of `jaxlib`, downloads a wheel, unpacks it, and prints on stdout the absolute path
   of the first file it finds named `libpjrt_c_api_cpu_dynamic.so`, else matching `*pjrt_c_api_cpu*.so`, else any `.so`
   that exports `GetPjrtApi`. It exits 4 when no wheel is found and 5 when the wheel holds no PJRT plugin. **Whether a
   given jaxlib release ships a standalone PJRT C-API CPU plugin is not guaranteed and is not asserted here**; the script
   reports what the wheel holds, and exit 5 means the second route applies.
2. **Build the OpenXLA CPU PJRT plugin.** In an OpenXLA checkout: `bazel build //xla/pjrt/c:pjrt_c_api_cpu_plugin.so`.
   The target is an `xla_cc_binary` with `linkshared = True` that exports `GetPjrtApi` through a version script
   (`xla/pjrt/c/BUILD`; its presence was checked against the OpenXLA tree when this section was written), and its output,
   `bazel-bin/xla/pjrt/c/pjrt_c_api_cpu_plugin.so`, is the first file name the resolver accepts. Use a revision whose PJRT C
   API has major version 0 (the loader refuses another major) and an API table at least as large as the vendored
   `libnd4j/include/external/pjrt/pjrt_c_api.h` requires (minor 113 when this was written); an older plugin is reported as
   `PJRT plugin API is too old or omits required functions`.

Pass the file, or the directory that holds it, to the option. The `PjrtCpuOracle` and `PjrtCpuOracleTest` javadoc carry
the same instructions.

#### Verification status

The implementation of this section was written and checked without building or running anything: the C++ files were
syntax-checked through the repository's clangd compile databases, the Java files were compiled with javac against the
module sources, and the OpenXLA target above was confirmed to exist in the OpenXLA tree. No PJRT CPU plugin has been
loaded by it. The first execution against a real plugin (`PjrtCpuOracleTest`, then `KernelPrimitiveValueTest` with a
receipt) is its acceptance test, and whatever that run finds in the emitter, `stablehlo.abs` / `negate` over unsigned
element types first among it (U1), is fixed in the emitter, not worked around in the oracle.

## Implementation Status

The implementation includes both Java backend infrastructure and C++ graph replay architecture:

**Implemented**:
- Runtime backend discovery backed by the generated `Nd4jTpu implements NativeOps`
- Native Environment facade and host-native NDArray/factory/workspace control plane
- Maven JavaCPP generation, JNI/native classifier packaging, SPI and JPMS registration
- Typed PJRT lifecycle: API negotiation, plugin/client/device ownership, events,
  buffers, compilation, execution, output download, diagnostics and teardown
- Strict TPU platform identity: with no oracle option, CPU/ROCm/CUDA PJRT plugins cannot select JTpuBackend; the
  explicit PJRT CPU oracle option is the only way a CPU client carries the lane
- PJRT CPU oracle execution target: `nd4j.environment.pjrtCpuPlugin` / `ND4J_PJRT_CPU_PLUGIN` (native `PjrtConfig`,
  Java `PjrtEnvironmentConfig`), one `isExecutionTarget()` availability predicate, `Environment.pjrtTargetStatus()`,
  the TPU capability profile as the admission parameter, and the oracle tests (see "PJRT CPU oracle execution target")
- Module verification by `PJRT_Client_Compile` on every target, with the rejected module and the plugin's diagnostic in
  the failure
- C++ graph replay: one owned loaded executable per shape-keyed DSP segment
- C++ graph backend: inclusive range admission, deterministic boundary binding,
  device selection, complete-lowering audit and fail-closed forced TPU mode
- Op-local 64-bit `NativeSlot` traits as family/safety authority
- Canonical descriptor-hash resolution into shared `KernelSpec`/`KernelExpr`
- StableHLO target sink for shared expression semantics, broadcasting, rank-2
  matmul, reshape, multiple segment results, and eager CustomOps
- GraphExecutionMode.TPU (native code 13) enum integration
- GraphReplayFactory dispatch for SD_TPU builds
- Runtime-only PJRT CMake configuration with one runtime; the duplicate per-op
  PJRT implementation and backend-local HLO op whitelist were removed

**Pending**:
- Broader shared KernelSpec and exact structural recipe coverage
- Legacy numbered eager op migration to canonical KernelSpecs (currently fails,
  never falls back to CPU numerics)
- Multi-chip/SPMD compile options and execution (current execution targets one
  addressable device per segment)
- Performance benchmarking vs CPU baseline
- First execution against a real PJRT CPU plugin, and the emitter findings it produces (U1: unsigned
  `abs`/`negate`/`power`; U3: DOUBLE-accumulating passes)
- The `stablehlo` lane's contraction order is read off its registration (`ENGINE_CONTRACTION_ORDER`), and a non-`FRAMEWORK`
  order is held to the worst-case envelope (ADR-0184 section 5)

## Consequences

### Advantages

**TPU Access**: Enables ND4J/SameDiff workloads on Google Cloud TPU infrastructure — the only ASIC designed specifically for machine learning.

**Pod Scaling**: PJRT supports multi-chip TPU pods, enabling model parallelism across hundreds of chips for large language models.

**Native bfloat16**: TPUs execute bfloat16 natively. FLOAT remains the public
default so loading this backend does not silently change application numerics;
models can request or optimize weights to bfloat16 explicitly.

**Standard Backend Pattern**: Follows the established Nd4jBackend/Environment/Executioner pattern, ensuring full API compatibility with existing ND4J code.

**HLO Optimization**: XLA's compiler performs whole-graph optimization (fusion, layout, memory planning) that can outperform hand-tuned kernels for certain workloads.

### Disadvantages

**Cloud Dependency**: TPUs are only available on Google Cloud (and limited Colab access). No on-premise option exists.

**PJRT Maturity**: The PJRT C API is relatively new and may have stability issues. Error handling and debugging are less mature than CUDA.

**Compilation Overhead**: HLO compilation for large graphs can take seconds. This is amortized for training loops but impacts interactive/latency-sensitive applications.

**Limited Hardware Availability**: TPU access requires Google Cloud account setup, quotas, and potentially waitlists for newer generations.

**Conservative Lowering**: Forced TPU execution rejects unsupported operation
forms instead of silently running them on the host. This makes missing coverage
visible but requires expanding the StableHLO catalog for larger models.

## References

- nd4j/nd4j-backends/nd4j-backend-impls/nd4j-tpu/ (backend module)
- nd4j/nd4j-backends/nd4j-backend-impls/nd4j-tpu-preset/ (JavaCPP bindings)
- Google PJRT API: https://github.com/openxla/xla/tree/main/xla/pjrt/c
- OpenXLA CPU PJRT plugin target: `//xla/pjrt/c:pjrt_c_api_cpu_plugin.so` (https://github.com/openxla/xla/blob/main/xla/pjrt/c/BUILD)
- libnd4j/include/graph/tpu/PjrtClientManager.{h,cpp} (targets, availability, plugin resolution, rejected-module report)
- libnd4j/include/system/config/PjrtConfig.h (the option and the target status)
- libnd4j/scripts/fetch-pjrt-plugin.sh (plugin fetcher)
- platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/backends/PjrtCpuOracle.java, PjrtCpuOracleTest.java
- Google Cloud TPU: https://cloud.google.com/tpu
- ADR 0058 - Multi-Backend Kernel Selection and Management
- ADR 0059 - Multi-Backend Op Execution System
- ADR 0102 - Accelerator and CPU-Architecture CI Test Tiers (the TPU smoke tier; the oracle adds hardware-free execution)
- ADR 0141 - One Meta Emitter (the lane-parity harness contract)
