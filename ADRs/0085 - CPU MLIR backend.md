# ADR 0085: Lowering backend: CPU MLIR JIT

## Status

Consolidated 2026-12-11 from the ADRs listed below, then regrouped so that the KernelSpec model is one ADR
and every lowering backend has its own. Each section states the former status of the ADR it came from. The
pre-consolidation originals are in git history at commit aafc8b26e8
(`git show "aafc8b26e8:ADRs/<original file name>"`).

## Consolidated ADRs

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0085 | MLIR JIT Compilation Backend | Accepted |

## Reading guide

Everything specific to this backend. The model every backend follows is in ADR 0141 ("Decision: the model"): the
backend lowers KernelSpec primitives and owns no op definitions. The first sections are the former ADRs that were
about this backend. The sections titled "parts specific to this backend" hold sub-sections that were filed inside a
general ADR under a heading that names this backend; they are moved verbatim and keep their anchors.

## 1. MLIR JIT Compilation Backend (ADR-0085)

**Former status:** Accepted. Amended by the addendum of 2026-10-27; section 2 (SD dialect) superseded 2026-10-30.

The ADR adds MLIR (LLVM's Multi-Level Intermediate Representation) as an optional JIT backend. It registers as a
PlatformHelper, targets LLVM for CPU and NVVM for NVIDIA GPUs, and uses runtime size thresholds to choose native or
JIT code. `MLIREngine` (`libnd4j/include/mlir/runtime/MLIREngine.h`) JIT-compiles through LLVM ORC and caches kernels
by operation signature. Named drawbacks: LLVM 18+ build complexity, JIT latency and harder debugging.

### 1. Build System Integration

Flags: CMake `HELPERS_mlir`, `MLIR_VERSION` (18), `MLIR_ENABLE_GPU`; script `--mlir`, `--mlir-version`,
`--mlir-gpu`; Maven `libnd4j.mlir`, `libnd4j.mlir.version`, `libnd4j.mlir.gpu`. All default OFF except the version.

- With `HELPERS_mlir=ON`, `buildnativeoperations.sh` bootstraps the pinned, patched LLVM/MLIR producer before
  package discovery, also when `SD_TRITON=OFF`. MLIR-only builds do not enable `HAVE_TRITON`.
- `FindMLIR.cmake` resolves only the package in `SD_TRITON_MANAGED_LLVM_ROOT`; ambient or Homebrew LLVM cannot
  replace it. `setup_mlir()` fails when the package or a lowering target is missing.
- Android classifiers must not link host LLVM. `MLIR::SPIRV` enforces the Vulkan lowering contract.
- The bootstrap supplies compiler infrastructure only. It changes no execution backend and permits no runtime fallback.

### 2. SD Dialect (removed 2026-10-30)

The per-op SD dialect (39 operations) was dead code and is removed. The MLIR CPU lane lowers ops from KernelSpec rows
through `dispatchSlot` and `emitDispatchRange` (ADR-0141), with no per-op MLIR operations.

### 3. Eager helper coverage (addendum 2026-10-27)

- Helper coverage is derived from KernelSpec rows. Supersedes the `SD_MLIR_HELPER` / `SD_MLIR_LEGACY_HELPER`
  allow-list and the per-op helpers under `platform/mlir/`.
- A deferred provider in `libnd4j/include/ops/declarable/platform/mlir/mlirUtils.cpp`, run by `OpRegistrator` before the first helper lookup,
  calls `kernelspec::eagerRowsAdmittedOnLane(kEngineCpuMlir, ...)` for TRANSFORM_SAME, TRANSFORM_FLOAT,
  TRANSFORM_STRICT and REDUCE3.
- Each call is admitted again by `PLATFORM_CHECK`, which builds a `kernelspec::EagerInvocation`. A declined call
  runs the native op; a failure after admission throws.
- Supersedes: "Falls back to native implementation if MLIR compilation fails". The source does not say whether
  `MLIR_MIN_TENSOR_SIZE = 1024` still applies.

**Implementation state:** Not stated beyond "Accepted"; section 3 is the current design.
**Open work:** None recorded.
**Rejected alternatives:** A per-op MLIR dialect with one operation per ND4J op (section 2), which contradicts ADR-0141.
