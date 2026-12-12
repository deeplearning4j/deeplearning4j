# ADR 0175: Lowering backends: the NVRTC and PTX JIT lanes

## Status

Consolidated 2026-12-11 from the ADRs listed below, then regrouped so that the KernelSpec model is one ADR
and every lowering backend has its own. Each section states the former status of the ADR it came from. The
pre-consolidation originals are in git history at commit aafc8b26e8
(`git show "aafc8b26e8:ADRs/<original file name>"`).

## Consolidated ADRs

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0175 | Persistent JIT artifact cache for NVRTC and PTX | Accepted (2026-11-13, working tree, not committed). |

## Reading guide

Everything specific to this backend. The model every backend follows is in ADR 0141 ("Decision: the model"): the
backend lowers KernelSpec primitives and owns no op definitions. The first sections are the former ADRs that were
about this backend. The sections titled "parts specific to this backend" hold sub-sections that were filed inside a
general ADR under a heading that names this backend; they are moved verbatim and keep their anchors.

## 1. Persistent JIT artifact cache for NVRTC and PTX (ADR-0175)

**Former status:** Accepted (2026-11-13, working tree, not committed). Amended 2026-11-24 by ADR-0191 phase 2: now
an engine of `KernelArtifactStore`.

The NVRTC lane had only the in-process `JitKernelCache`, so every JVM recompiled each segment from CUDA C to CUBIN;
`PtxLibmModule` had the same gap. The PTX lane's own kernels need no tier, since the driver's compute cache
persists their SASS.

### 1. Identity and location

`graph/gpu/JitArtifactDiskCache` is the engine. The identity is the SHA-256 of the format word
`nd4j-jit-artifact-cache-v1`, the engine (`nvrtc` to `.cubin`, `nvrtc-ptx-libm` to `.ptx`), compiler version,
`sm_XY` arch, every compile option and the full source; no device identity is included. Entries live under
`<ND4J_REPLAY_CACHE_DIR or ~/.ndarray/replay_cache>/jit/<engine>/`.

### 3. Entry and load gate

A load is served only when the store gates pass, the `.src` matches the request byte for byte, and the payload
SHA-256 equals `artifactSha256`. Any other entry is rejected (`JIT_ARTIFACT_CACHE reject`) and recompiled; a
bit-flipped CUBIN never reaches the driver.

### 4. Atomic stores

Stores use `KernelArtifactStore::atomicWrite`. A failed store is a DSP_DIAG event, and the compiled artifact is
still used.

### 5. Call sites and configuration

`NvrtcGraphBackend` segment compiles (`nvrtc`) and `PtxLibmModule` wrappers (`nvrtc-ptx-libm`) use the cache;
`NvrtcGraphBackend::isAvailable` stays uncached on purpose. Kernel text must be deterministic across processes,
since pointer values or process counters make every process miss.

**Implementation state:** accepted; `NvrtcArtifactDiskCacheTest` passed its cold, warm, corrupt and warm-again
phases on CUDA. The source does not say whether that run predates the 2026-11-24 layout change.

## 2. One Meta Emitter: parts specific to this backend (ADR-0141)

Filed in former ADR-0141, whose general text is in the KernelSpec developer reference (`docs/kernelspec/`, indexed from ADR 0141).
These parts apply to this backend only.

### NVRTC BITCAST keeps the bit pattern

- `nvNodePolicy` handles `ExprOp::BITCAST` on the walk's own lane and converts neither operand nor result.
  The CUDA KernelSpec gate had reported 13 `kv_scatter_dynamic` EMISSION_DEFECTs before this.
- `nvBitcast` uses `__float_as_int` / `__int_as_float` (32-bit) and `__double_as_longlong` /
  `__longlong_as_double` (64-bit).

## 3. DenseRecurrenceContract for GEMM-based recurrent cells: parts specific to this backend (ADR-0148)

Filed in former ADR-0148, whose general text is in the KernelSpec developer reference (`docs/kernelspec/`, indexed from ADR 0141).
These parts apply to this backend only.

### SRU, NVRTC and PTX (Decisions 8, 9)

- `sru` is Triton-only and bounded (`inputSize <= kDenseRecurrenceMaxDim`, rank-3 `x`). It has no sequence buffer to roll, so it has no uncapped variant by design.
- NVRTC and PTX have zero coverage. Neither lane has `KernelCategory`-aware admission.
