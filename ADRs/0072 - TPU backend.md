# ADR 0072: Lowering backend: TPU (StableHLO over PJRT)

## Status

Consolidated 2026-12-11 from the ADRs listed below, then regrouped so that the KernelSpec model is one ADR
and every lowering backend has its own. Each section states the former status of the ADR it came from. The
pre-consolidation originals are in git history at commit aafc8b26e8
(`git show "aafc8b26e8:ADRs/<original file name>"`).

## Consolidated ADRs

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0072 | TPU Backend | Accepted |

## Reading guide

Everything specific to this backend. The model every backend follows is in ADR 0141 ("Decision: the model"): the
backend lowers KernelSpec primitives and owns no op definitions. The first sections are the former ADRs that were
about this backend. The sections titled "parts specific to this backend" hold sub-sections that were filed inside a
general ADR under a heading that names this backend; they are moved verbatim and keep their anchors.

## 1. TPU Backend (ADR-0072)

**Former status:** Accepted. Updated March 2026 (C++ graph replay) and November 2026 (PJRT CPU oracle).

TPUs need a backend beyond CUDA and CPU. The decision is a TPU backend on the Portable Runtime (PJRT) API,
following the Nd4jBackend, Environment, NDArrayFactory and OpExecutioner pattern. DSP segments lower to StableHLO
MLIR and run through PJRT.

### Backend, executioner and replay (ADR-0072)
- `JTpuBackend` is discovered through Service Provider Interface (SPI), ranks above CPU (0) and below native CUDA
  (100), and `canRun()` needs a loadable PJRT library and `tpuDeviceCount > 0`.
- `TpuExecutioner` extends `NativeOpExecutioner`. Legacy numbered ops fail until they have canonical KernelSpecs;
  they never fall back to CPU numerics.
- Java NDArrays stay host-native and authorize no host numerical fallback. Raw PJRT handles never cross the Java
  Native Interface (JNI). `libnd4jtpu` never links or preloads `libtpu.so`.
- The DSP plan cache is keyed by boundary shapes. Each `TpuReplayHandle` owns one shape's executable; shape drift
  replaces the handle and never mutates a READY executable.

### PJRT CPU oracle execution target (ADR-0072)
**Problem.** Only the plugin's compiler type-checked emitted StableHLO, so a machine without a TPU could not run
the lane. Audit finding U1 (are `stablehlo.abs`, `negate` and `power` valid over unsigned types) was never
established.

**Decision.** One lane, two targets that differ only in the loaded plugin. The TPU target is the default. The
oracle is selected by `nd4j.environment.pjrtCpuPlugin` (`ND4JSystemProperties.ENV_PJRT_CPU_PLUGIN`) or
`ND4J_PJRT_CPU_PLUGIN`, must report platform `cpu`, and loads only that plugin.

- The oracle is not a lane, graph mode or KernelSpec profile. It uses the TPU capability profile
  (`kernelspec::applyStableHloCapabilities`) under device id `[pjrt-cpu-oracle]`.
- The property wins over the environment variable and must be set at JVM start; one PJRT client exists per process.
- The oracle never retargets to a TPU plugin, and a TPU never answers for it. A configured plugin that cannot start
  leaves the backend unavailable, with the cause in `Environment.pjrtTargetStatus()`. Tests never skip it.

**Module verification.** `PJRT_Client_Compile` type-checks every StableHLO operation on TPU and oracle alike. A
rejected module fails with the plugin diagnostic and module text. Nothing is retried on another lane or run on the host.

**Native reference.** Rows expecting native output read a digest-checked `NativeReferenceReceipt` from an
nd4j-native JVM; a missing row fails as stale.

**Verification status.** Checked without building or running. The first real-plugin run is the acceptance test;
emitter defects it finds (U1 first) are fixed in the emitter, not the oracle.

**Implementation state:** Implemented: typed PJRT lifecycle, the oracle target, PJRT compile verification, one owned
executable per shape-keyed DSP segment, `GraphExecutionMode.TPU` (native code 13). Partially implemented: shared
KernelSpec coverage. Design only: persistent device-resident boundary buffers.

**Open work:** broader KernelSpec coverage; legacy numbered-op migration; multi-chip and single-program
multiple-data (SPMD) execution; CPU benchmarking; the first real-plugin run with its U1 and U3 (DOUBLE-accumulating
passes) findings; `ENGINE_CONTRACTION_ORDER` for the `stablehlo` lane, where a non-`FRAMEWORK` order is held to the
ADR-0184 section 5 worst-case envelope.

**Rejected alternatives:** silent host execution of unsupported operation forms; linking or preloading `libtpu.so`;
a second Java array class for device buffers.
