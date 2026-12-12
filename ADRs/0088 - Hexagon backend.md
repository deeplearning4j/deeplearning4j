# ADR 0088: Lowering backend: Hexagon NPU

## Status

Consolidated 2026-12-11 from the ADRs listed below, then regrouped so that the KernelSpec model is one ADR
and every lowering backend has its own. Each section states the former status of the ADR it came from. The
pre-consolidation originals are in git history at commit aafc8b26e8
(`git show "aafc8b26e8:ADRs/<original file name>"`).

## Consolidated ADRs

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0088 | Hexagon-MLIR NPU Backend | Accepted |

## Reading guide

Everything specific to this backend. The model every backend follows is in ADR 0141 ("Decision: the model"): the
backend lowers KernelSpec primitives and owns no op definitions. The first sections are the former ADRs that were
about this backend. The sections titled "parts specific to this backend" hold sub-sections that were filed inside a
general ADR under a heading that names this backend; they are moved verbatim and keep their anchors.

## 1. Hexagon-MLIR NPU Backend (ADR-0088)

**Former status:** Accepted. Proposed March 2026.

Hexagon NPUs with HVX (Hexagon Vector eXtension) units suit INT8 and INT16 quantized inference. The decision is a
Hexagon backend built on hexagon-mlir, an MLIR compiler for HVX and the Hexagon Tensor Processor (HTP), following the
DynamicShapePlan (DSP) pattern of the CUDA and Triton backends.

### Architecture and dispatch (ADR-0088)
- `HexagonGraphBackend` implements `canFuseSegment()`, `compileSegment()` and `executeSegment()`, using
  `HexagonIRBuilder`, `HexagonRuntimeManager` and `HexagonReplayHandle`.
- `GraphExecutionMode.HEXAGON` (native code 14): `GEM_HEXAGON` forces compilation; `GEM_AUTO` uses the NPU when
  available. `GraphReplayFactory::create()` dispatches to `HexagonReplayHandle` when `HAVE_HEXAGON_MLIR` is defined.
- The runtime loads through `dlopen("libhexagon_mlir_runtime.so")`. When it is absent, all operations fall back to
  CPU execution.

### Memory and replay (ADR-0088)
- Tightly Coupled Memory (TCM, 256 KB to 1 MB) stages data by direct memory access (DMA) between double data rate
  memory (DDR) and TCM. `canFuseSegment()` rejects segments whose working set exceeds TCM.
- `HexagonReplayHandle` records a command list: `beginCapture()` starts it, `endCapture()` seals it, `finalize()`
  marks it READY, and `replay()` submits it and waits.

**Limits.** HVX is optimized for INT8 and INT16; FP32 operations fall back to scalar execution.
