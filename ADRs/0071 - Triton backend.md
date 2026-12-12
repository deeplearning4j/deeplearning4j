# ADR 0071: Lowering backend: Triton (CUDA, AMD and Intel targets) and ZLUDA

## Status

Mixed; each area below states its own. The Triton graph backend is implemented. Its AMD lowering is implemented
and target-gated but untested on AMD hardware. Tile-config profile-guided optimization (PGO) is proposed, and the
Triton-only KernelSpec rules are partial. ZLUDA is accepted, and the source does not state which of its parts are
built.

This ADR states the idea, how it is implemented and the main decision of each area. The detail is in the developer
reference, [`docs/triton/`](../docs/triton/README.md). Consolidated 2026-12-11 from 5 former ADRs, plus the Triton-only
parts of ADR 0141; the originals are in git history (`git show "aafc8b26e8:ADRs/<original file name>"`).

## Context

NativeDynamicShapePlan, the plan of the DynamicShapePlan (DSP) engine in ADR 0061, launches one kernel per op, and
every intermediate goes through global memory. Tile configs came from static heuristics, and the kernel-autotuning
option, off by default, measured nothing. AMD execution failed because codegen emitted assembly rather than a loadable
code object, and the wavefront width was hardcoded to 32. GPU acceleration was limited to NVIDIA CUDA, and native HIP
(AMD) or SYCL (Intel) ports would need separate codebases. Triton's failures have been performance, not correctness,
regressions, so the working core is preserved.

## Decision: the idea

The model every backend follows is in ADR 0141: the backend lowers KernelSpec primitives and owns no op definitions.

1. **The Triton backend fuses the segments of the native plan into kernels.** Its IR builder shares single static
   assignment (SSA) values inside a fused kernel, so intermediates never reach global memory. (ADR-0071)
2. **Each execution mode is a complete path, and a failure is a hard error.** Gap ops that cannot be fused are captured
   with CUDA graphs inside the Triton path, and no mode falls back to another. (ADR-0071)
3. **Kernels are cached per segment and shape.** A new shape recompiles the segment, and a seen shape is a cache hit.
   Segments are not split on shape instability. (ADR-0071)
4. **Targets are chosen in a fixed order: HIP for AMD, Level Zero for Intel, then CUDA for NVIDIA.** Under ZLUDA,
   Triton loads native binaries through the driver API, because the CUDA module loader expects PTX. (ADR-0071)
5. **Natively compiled ops are the numerical reference.** GraphExecutionMode is never forced, DSP is never disabled, and
   a fallback never replaces a fix. (ADR-0136)
6. **Argument tables are refreshed on every replay, and the path fails closed.** Staleness is tracked by a generation
   counter, and an op is never captured without a per-replay refresh. (ADR-0136)
7. **Tile configs are chosen by measurement and verified against the SLOT_BY_SLOT golden output.** The proposed PGO loop
   times tile variants, and a variant that does not match the golden output is never selected. (ADR-0104)
8. **ZLUDA runs CUDA code on AMD and Intel GPUs without a separate codebase.** CUDA code links the ZLUDA runtime, which
   translates calls to HIP or Level Zero. AMD codegen links its object in process through `amd_comgr`. (ADR-0087, ADR-0117)

## How it is implemented

| Piece | What it is | Where |
|---|---|---|
| Graph backend | `TritonGraphBackend`, a `GraphBackend`. Enabled with `cmake -DHELPERS_triton=ON -Dlibnd4j.chip=cuda`; Triton 3.2.0 or later | `libnd4j/include/graph/gpu/TritonGraphBackend.h`, `libnd4j/include/graph/GraphBackend.h` |
| Plan lowered | `NativeDynamicShapePlan`, whose fusible segments Triton compiles (ADR 0061) | `libnd4j/include/graph/NativeDynamicShapePlan.h` |
| Kernel IR | `TritonIRBuilder`, which emits TTIR (Triton IR) with SSA value sharing | `libnd4j/include/graph/gpu/TritonIRBuilder.h` |
| Target dispatch | Chooses the target and carries the AMD codegen path: `TritonTargetDispatch`, `TritonHipDispatch` | `libnd4j/include/graph/gpu/TritonTargetDispatch.cpp`, `libnd4j/include/graph/gpu/TritonHipDispatch.h` |
| Attention contract | `AttentionContract`, one struct that the planner and the emitter both read | `libnd4j/include/graph/kernelspec/AttentionContract.h` |
| ZLUDA engines and build | `ENGINE_ZLUDA_AMD`, `ENGINE_ZLUDA_INTEL`; options `SD_ZLUDA` and `SD_ZLUDA_TARGET`; `setup_zluda()` | `libnd4j/include/execution/Engine.h`, `libnd4j/cmake/ZludaConfiguration.cmake`, `libnd4j/cmake/Options.cmake` |
| Java backend and flags | `JZludaBackend` (priority 90); `Environment` getters such as `tritonAttentionBlockN()` | `nd4j/nd4j-backends/nd4j-backend-impls/nd4j-zluda/src/main/java/org/nd4j/linalg/jzluda/JZludaBackend.java`, `nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/src/main/java/org/nd4j/linalg/factory/Environment.java` |
| Tests | `TritonOrderedReductionCorrectnessTest`, `TritonCompactReductionTest` | `platform-tests/src/test/java/org/nd4j/autodiff/samediff/dsp/TritonOrderedReductionCorrectnessTest.java`, `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/autodiff/samediff/TritonCompactReductionTest.java` |

## The areas

### 1. The Triton graph backend and its preservation and performance contract

Former ADRs: 0071, 0136. Detail: [01-backend-and-contract.md](../docs/triton/01-backend-and-contract.md).

- ADR 0071 decides the Triton graph backend. It records a compile audit for each op, and it merges adjacent sections
  when a fusion score passes a threshold (default 5.0).
- ADR 0136 is the preservation and performance contract. Its live mechanisms are argument-table refresh on replay,
  twelve buffer invariants checked before each segment dispatch, and a bit-exact `rms_norm` reduction. Its gate is
  settled-window lateSteady of about 100 tokens per second, measured with `run-benchmark.sh --tokens 250` and pinned
  clocks. The source cites no commit for the baseline figure.

State: ADR 0071 is "Implemented", and the source states no amendment or supersession. ADR 0136 is a "Proposed design
document, no implementation (2026-10-11)". Its reference records that the F.6 fixes are in, that B.17 is not closed,
and that the CPU lane is at P0 only.

### 2. Tile-config PGO, AMD lowering, ZLUDA, and the Triton-only KernelSpec rules

Former ADRs: 0104, 0117, 0087, and the Triton-only parts of 0141. Detail:
[02-pgo-amd-zluda.md](../docs/triton/02-pgo-amd-zluda.md).

- ADR 0104 proposes a profile-guided search over tile configs, keyed by kernel class, shape bucket, dtype and device
  class. It runs as a sub-auction inside the DSP execution-mode auction of ADR 0103, behind a flag that defaults off.
- ADR 0117 links AMD codegen in process through `amd_comgr`, sets the wavefront width from the architecture (32 for
  RDNA and NVIDIA, 64 otherwise), and adds HIP graph replay (`GEM_HIP_GRAPHS`) for ZLUDA on AMD.
- ADR 0087 makes ZLUDA a drop-in path. CUDA code compiles unchanged, MIOpen and oneDNN replace cuDNN, and ZLUDA is
  downloaded when no local installation is found.
- The Triton-only parts of ADR 0141 set the compile scope once per slot, keep "can compile" and "should compile" as
  separate decisions, and lower the GEMM-expansion rows through the shared streamed contract templates. Admission and
  build use the same checks.

State: ADR 0104 is "Proposed", and the source does not state any part as implemented. ADR 0117 is accepted (Jul 2026),
implemented and target-gated, and pending burn-in on AMD hardware. ADR 0087 records only "Accepted", and the source
does not state which parts are built. The Triton-only parts of ADR 0141 are "Partial", and builds, tests and runtime
parity are NOT RUN.

## Related ADRs

ADR 0141 is the KernelSpec model, under which the Triton-only rules above are filed. ADR 0061 is the DSP engine whose
segments Triton compiles. ADR 0160 is the Intel Triton lane on the Level Zero chip. ADR 0175 covers the NVRTC and PTX
lanes. ADR 0179 covers numerics.

## Code citations

Source code cites the former ADRs by number and anchor, for example `ADR-0136 §A.11`. The headings that carry those
anchors are in the developer reference, and [its index](../docs/triton/README.md#legacy-anchor-index) lists every cited
anchor with its file and heading.
