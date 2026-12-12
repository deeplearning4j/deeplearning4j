# ADR 0185: Lowering backend: MLX (Apple Metal, CPU and CUDA)

## Status

Consolidated 2026-12-11 from the ADRs listed below, then regrouped so that the KernelSpec model is one ADR
and every lowering backend has its own. Each section states the former status of the ADR it came from. The
pre-consolidation originals are in git history at commit aafc8b26e8
(`git show "aafc8b26e8:ADRs/<original file name>"`).

## Consolidated ADRs

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0185 | MLX ordered regions give native association on every device class | Accepted (2026-11-18). |

## Reading guide

Everything specific to this backend. The model every backend follows is in ADR 0141 ("Decision: the model"): the
backend lowers KernelSpec primitives and owns no op definitions. The first sections are the former ADRs that were
about this backend. The sections titled "parts specific to this backend" hold sub-sections that were filed inside a
general ADR under a heading that names this backend; they are moved verbatim and keep their anchors.

## 1. MLX ordered regions give native association on every device class (ADR-0185)

**Former status:** Accepted (2026-11-18). Extends ADR-0141, ADR-0180 and ADR-0184. Does not change ADR-0154's reduction identities or ADR-0182's NaN and tie rules.

MLX must reproduce native's element-by-element association for floating SUM, PROD, prefix scans and bounded loops on the device the process runs on. GPU MLX primitives regroup the line, so the lane previously split segments at those operations. Each computation now goes through one region API whose body is the central graph; the realization depends on the stream's device and the extent.

### 1. One region API

- `MlxKernelRegion.h` (`sd::graph::mlxregion`) holds `orderedFold`, `orderedScan`, `orderedAffineScan`, `boundedLoop` and `fusedMultiplyAdd`. A region body is the central graph.
- The lane declares no `supplyAssociationSensitiveFolds` on any device. Floating SUM, PROD and scans are implemented in the lane's own table.

### 2. Strategy is a function of device and extent

| Strategy | When | Realization |
|---|---|---|
| UNROLL | extent or loop cap at most `kUnrollBound` (16), any device | one node per step |
| HOST_SCAN | longer fold or scan on MLX's CPU backend | `mx::cumsum` / `mx::cumprod`; affine recurrence is a custom `mx::Primitive` |
| HOST_STAGED | loop longer than 16 on the CPU backend | stages of 16 rounds, realized by the host |
| DEVICE_KERNEL | longer fold, scan or loop on a GPU stream | `mx::fast::cuda_kernel` / `mx::fast::metal_kernel` |

All strategies are exact, so admission never depends on the strategy.

### 3. Kernel text is the printed central graph

- The printer covers the step and loop-body nodes. Integer (int64) scope adds bitwise operations and shifts; integer division is not printed.
- CUDA: add, subtract, multiply and divide are spelled `__fadd_rn`, `__fsub_rn`, `__fmul_rn` and `__fdiv_rn`, so nvrtc cannot contract them. FMA is `__fmaf_rn`.
- Metal: `#pragma METAL fp contract(off)`, `metal::fma`, and float comparisons on ordered storage bits, because Metal flushes subnormals.

### 4. Bounded loops and admission

- A loop kernel runs one thread per element, with carried values in registers. Each round commits the body and stops when the element's continue flag is false or the cap is reached. The node count does not depend on the cap.
- `MlxComputeScope::admit` calls `loopRegionDecline(body, cap, scope, integral, host)` on every class. A CPU stream admits every loop. A GPU stream admits a loop longer than 16 rounds only for float32, float64 or int64 scope with a printable body. Any other such loop is a PRIMITIVE_ADMISSION decline and is never unrolled.
- Neither class's table supplies BOUNDED_LOOP, IGAMMA or IGAMMAC to a native region.

### Whole-array folds and index picks (amendment)

- `foldOrderedWhole` folds SUM, PROD, MAX and MIN passes in chunk order `{1, 1, 1, chunks}` or lane-tree order `{lanes, group, 1, 0}`. ONLINE_SOFTMAX keeps the central fold. Position carriers in a non-trivial order are declined.
- A program whose passes are all first-extreme ARGMAX or ARGMIN picks folds in the trivial order. `dispatchFoldOrder` decides this through `LaneTableTraits::foldsOrderFreeIndexWhole`, which only MLX declares.

### One device authority, a class per slot (ADR-0185 decision 5a)

- `MlxKernelRegion.cpp` is the one reader of `mx::default_device()`. `processDeviceIsHost()` and `processDeviceOrdinal()` answer from that single read.
- A slot's class is the class of the stream it runs on. `MlxGraphBackend` builds the slot's `DeviceProfile` from that stream, `bindTypes` copies it into `MlxExprLane::hostClass`, and `emitMlxKernelExprSlot` declines a slot whose profile class differs from its stream's class.
- `DeviceProfile::unrestricted()` takes the process class through `profileIsHostClass`.
- Limit: the central registry keeps one lane table per engine, so the libm choice and the transcendental evaluator follow the process class. Mixing CPU-stream and GPU-stream slots would need one table per class; this decision does not make that change.

### 6. Fused multiply-add

`MlxTrigPrimitives::fma` is `fusedMultiplyAdd`: `std::fma` on a CPU stream and the device's fused instruction on a GPU stream. Explicit `ExprOp::FMA` nodes keep their central composition. The former `add(mul(x, y), z)` rounded twice.

### 7. TF32 is off unless the user opts in

- `DspConfig::mlxTf32Enabled()` defaults to false. It is set by env `ND4J_MLX_TF32`, Java `Environment.mlxTf32Enabled()`, or constant `ND4JSystemProperties.MLX_TF32`. It decides no admission.
- MLX reads `MLX_ENABLE_TF32` once per process and defaults it ON. `mlxnumerics::ensureConfigured(stream)` sets it from the option before the first evaluation, with `setenv(..., overwrite = 0)`, so a value already in the environment stands.
- A process that cannot honour the option raises `NumericsError` naming both settings. The first call checks a float32 [128, 128] product of `1 + 2^-12` and `1`: exact float32 gives 128.03125 and TF32 gives 128.0. A TF32 result with the option off means MLX is latched ON.

**Implementation state:** Accepted. The lane's table implements floating reduce_sum, reduce_prod, cumsum and cumprod for FLOAT and DOUBLE on the process's device class. Named parity tests: `MlxOrderedRegionParityTest`, `MlxScanBpAndOrderLaneParityTest`, `MlxTf32OffByDefaultTest`, `MlxDeviceClassSourceContractTest`.

**Open work:** One registry table per device class for mixed CPU and GPU slots. Device strategies run only on MLX-CUDA or Metal hardware. Metal has no float64; DOUBLE-scope legalization there belongs to device lowering (ADR-0184).

**Rejected alternatives:** Declaring `supplyAssociationSensitiveFolds` on GPU classes (splits segments). Unrolling bounded loops into the lazy graph (cap times body nodes). A global change to `nativeCpuReduceOrder` for argmax (moves every lane onto the library argmax, which can decline rows lacking NaN-first).

## 2. One Meta Emitter: parts specific to this backend (ADR-0141)

Filed in former ADR-0141, whose general text is in the KernelSpec developer reference (`docs/kernelspec/`, indexed from ADR 0141).
These parts apply to this backend only.

### MLX DOUBLE computes in float64 end to end (ADR-0141 M1)

MLX DOUBLE compute stays in float64. `DeviceProfile::fp64` is true on CPU and CUDA and false only on Metal.
`kexprStorageRound` narrows to `lane.storage` and widens to `lane.compute`, not `mx::float32`.
`admitMlxNodePolicy` requires a node's `computeBits` to equal `lane.computeWidth()`, with no rescoping. The MATMUL
`whole` stream index advances only for non-direct views (`bindStream` requires gap-free numbering).

## Legacy anchor index

Source code cites the former ADRs by number and often by an anchor. Each anchor cited from code is
listed here with the section of this document that holds its content.

| Legacy anchor | Citations | Section |
|---|---|---|
| ADR-0185 decision 5a | 1 | One device authority, a class per slot (ADR-0185 decision 5a) |
