# Triton backend developer reference: tile-config PGO, AMD lowering, ZLUDA, and Triton-only KernelSpec rules

This file is detail for [ADR 0071](../../ADRs/0071%20-%20Triton%20backend.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0104 | Triton Tile-Config Profile-Guided Optimization (PGO) | Proposed |
| ADR-0117 | Triton AMD Lowering for ZLUDA/AMD DSP Dispatch | Accepted (Jul 2026). |
| ADR-0087 | ZLUDA Transpiler Support for AMD and Intel GPUs | Accepted |

## Triton Tile-Config Profile-Guided Optimization (PGO) (ADR-0104)

**Former status:** Proposed. Refines ADR 0103 (DSP execution-mode auction) for the intra-kernel tile-config dimension.

Triton kernel tile configs come from static heuristics (`TritonIRBuilder::selectTileConfig`, `chooseFusedAttentionTileConfig`), and `--kernel-autotuning` (default OFF) measures nothing. The decision is a PGO loop that times tile variants of the same kernel as a sub-auction inside `TRITON_ISLAND` mode of ADR 0103.

### Search space and pruning (ADR-0104 section 1)
- GEMM: `blockM` and `blockN` in {32,64,128,256}; `blockK` in {32,64,128}; `numWarps` in {2,4,8}; `numStages` in {2,3,4,5}.
- Normalization `blockSize` (now `min(paddedRowLen, 4096)`).
- Pruned before compile: shared memory over the device limit, register pressure, `blockK` not dividing K.

### Ledger, search and verification (ADR-0104 sections 2-4)
- Key `(kernelClass, shapeBucket, dtype, deviceClass)`; the tile config is the mode. Reuses ADR 0103's ledger, persistence and `kernelVersion` invalidation.
- Warmup search within a per-kernel compile budget, seeded by the current heuristic so the worst case equals today.
- Verify-then-race (ADR 0103 G2): each variant must match the `SLOT_BY_SLOT` golden. A failing config is recorded `FAILED` and never selected; the fastest verified config wins.

### Integration and rollout (ADR-0104 section 5)
`selectTileConfig` (`TritonIRBuilder_analysis.cpp:856`) and `chooseFusedAttentionTileConfig` consult the ledger first. Runtime flag `nd4j.dsp.triton.pgo.enabled`, default off, gated by the 0103 auction flag.

**Implementation state:** Proposed. The source does not state any part as implemented.
**Open work:** search strategy and compile budget; static or trial-compile pruning; one bucketing function shared with ADR 0103; persisted-config portability (bump `kernelVersion` on toolkit change).

## Triton AMD Lowering for ZLUDA/AMD DSP Dispatch (ADR-0117)

**Former status:** Accepted (Jul 2026). Implemented; pending burn-in on AMD hardware.

AMD execution failed because Phase 6 emitted assembly, not a loadable code object; the wavefront width was
hardcoded to 32; and `cuFuncSetAttribute` ran on HIP handles. The fix stays in the dispatch layer of
`TritonTargetDispatch`, with no new execution mode and no Java change.

### AMD codegen links in-process (ADR-0117 decision 1)

- AMD codegen emits a relocatable object linked by `amd_comgr` (`AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE`,
  ISA `amdgcn-amd-amdhsa--<full gcnArchName>`).
- Gated on `TRITON_HAS_HIP && __has_include(<amd_comgr/amd_comgr.h>)`; a clear diagnostic fires when absent.
- Feature suffixes (`gfx90a:xnack-`) are stripped only for the LLVM TargetMachine CPU.

### Wave width from architecture (ADR-0117 decision 2)

- Wave width is 32 for gfx10/11/12 (RDNA) and NVIDIA, and 64 otherwise (CDNA/GCN).

### Shared-memory opt-in (ADR-0117 decision 3)

- The >48KB dynamic-shared opt-in is skipped on non-NVIDIA targets (`TritonTargetDispatch::detectTarget()` guard).
  The shared-memory limit check still applies.

### HIP graph replay (ADR-0117 addendum)

- `GEM_HIP_GRAPHS` selects `HipGraphBackend`; AUTO tries it after TPU and Hexagon when `isAvailable()` holds.
- Gates widened from `SD_HIP` to `SD_HIP || ZLUDA_TARGET_AMD || HAVE_MIOPEN`.
- `ModeContract` case 9 sets `needsJitBackend`; without it the dispatcher returned nullptr.
- Stream capture under ZLUDA+AMD replaces the "no graph replay under ZLUDA" limit. The stream-identity
  assumption is unvalidated.

**Implementation state:** Implemented and target-gated; NVIDIA builds are unaffected. Untested on real AMD
hardware. Unsupported sections fall back to native ordered execution. Grid-sync sections fall back to standard
launch on AMD. CUDA-graph modes remain unavailable under ZLUDA.

**Open work:** Validate the stream-identity assumption and port the CUDA replay invariants review if gaps
surface. First bring-up runs `run-dsp-matrix.sh` and `TritonOrderedReductionCorrectnessTest` on an RDNA card
under ZLUDA.

## ZLUDA Transpiler Support for AMD and Intel GPUs (ADR-0087)

**Former status:** Accepted.

GPU acceleration was limited to NVIDIA CUDA; native HIP or SYCL ports would need separate codebases.
The decision is a drop-in approach: CUDA code compiles unchanged and links against the ZLUDA runtime,
which translates CUDA calls to HIP (AMD) or Level Zero (Intel). MIOpen (AMD) and oneDNN (Intel) replace
cuDNN as the DNN library. ZLUDA is downloaded automatically when it is not found locally.

### 1. Engine types

`ENGINE_ZLUDA_AMD` and `ENGINE_ZLUDA_INTEL` are added to `enum Engine` in
`libnd4j/include/execution/Engine.h`. `getEffectiveCudaEngine()` maps both to `ENGINE_CUDA`.

### 2. CMake configuration and build options

`libnd4j/cmake/ZludaConfiguration.cmake` provides `setup_zluda()` and `detect_zluda_target()`, which
detects the vendor with `rocminfo` and `sycl-ls`. `Options.cmake` defines `SD_ZLUDA` (default OFF) and
`SD_ZLUDA_TARGET` (`AMD`, `INTEL` or `AUTO`). `HELPERS_miopen` enables the MIOpen helper. For Intel,
`setup_onednn_for_zluda()` reuses the main build's `onednn_interface` target and enables `HELPERS_onednn`
only when that target is absent, so no second oneDNN configuration is created.

### 3. Automatic download

`setup_zluda_download()` in `libnd4j/cmake/Dependencies.cmake` fetches ZLUDA release 3 when no local
installation is found.

### 4. MIOpen platform operations

Implementations live in `libnd4j/include/ops/declarable/platform/miopen/`, declared with `PLATFORM_IMPL`
and `PLATFORM_CHECK` for `ENGINE_ZLUDA_AMD`. The example conv2d check requires `HAVE_MIOPEN` and `FLOAT32`
input.

### 5. Java backend selection

`JZludaBackend` requires `ZLUDA_PATH` and a detected GPU: `rocminfo` output containing `gfx` selects AMD,
and `sycl-ls` output containing `intel` selects Intel. Its priority is `BACKEND_PRIORITY_GPU - 10` (90),
below native CUDA (100).

### 6. Windows ZLUDA classifier

The classifier `windows-x86_64-zluda-rocm-10.0.0` must attest the full application-local DLL closure before
publication, including `nvcuda.dll`, `nvcudart_hybrid64.dll`, `zluda_redirect.dll` and
`shared-runtime-manifest.txt`. Linux-only ROCm contracts (package, HSAKMT and kernel-pack) must not apply
to this classifier.

**Implementation state:** the source records only "Accepted"; it does not state which parts are built.

**Open work:** the source lists none. Its stated limits are ZLUDA maturity and MIOpen API differences from
cuDNN.

**Rejected alternatives:** separate HIP/ROCm and SYCL/Level Zero codebases (maintenance and test overhead);
native HIP or SYCL ports (engineering effort).

**Headline numbers:** the source estimates 80-95% of native HIP on AMD and 70-90% of native SYCL on Intel.

## One Meta Emitter: parts specific to this backend (ADR-0141)

Filed in former ADR-0141, whose general text is in the KernelSpec developer reference (`docs/kernelspec/`, indexed from ADR 0141).
These parts apply to this backend only.

### Triton compile scope

`tritonCompileScopeRejection` runs once per slot in `dispatchAndAdmitSlots`, after range admission; "can
compile" and "should compile" stay separate. A DATA_MOVEMENT row outside CONCAT/STACK/SPLIT/UNSTACK/SPLIT_V/TILE/
REPEAT is always native-ordered. MATMUL under capture follows the default scope. The census sets
`cause = "SCOPE_EXCLUDED:<category>"` and never changes a verdict.

**Implementation state:** Partial. Norm/layout and scan/order are bounded partial migrations. Builds, tests and
runtime parity are NOT RUN.

**Open work:** CPU-MLIR still assembles its norm prologue and epilogue in CpuKernelExprLane.cpp. CPU-MLIR, Triton
and NVRTC/PTX still decline cross-row norm parameter gradients. Scan/order carriers are not on the generic
`recordStages` loop. CPU ORDER still calls native helpers.

**Rejected alternatives:** a Vulkan-only layer_norm_bp stage; a lane-local zero guard in cumprod division; a native
fallback or forced execution mode for an unsupported admission; a per-op `tritonExcludeOps` knob.

### Triton GEMM-expansion rows use the shared CONTRACT templates

Triton lowers every GEMM-expansion row (`matmul`, `mmul`, `xw_plus_b`, `tensormmul`,
`fused_attention_projection`, `matmul_bp`) through the shared streamed contract templates.
`emitPerElementMatmul` is deleted.

- The tiled path (`emitTiledMatmulProgram`, tt.dot) runs first for FLOAT32/HALF/BFLOAT16 operands with a
  FLOAT32 accumulator. Other rows use the serial EXPAND path (`emitSerialMatmulProgram`, one K position per
  round), which also admits DOUBLE and uniform-integer dtypes.
- A single flat batch dimension is admitted. A multi-dimensional batch shape is declined.
- `emitStreamedContract` binds epilogue-only parameters (`MatmulProgram::epilogueParams()`) for every
  streamed lane.
- Admission equals build: `TritonIRBuilder::canLowerSlot` checks `tiledGemmRejection`, then
  `serialGemmRejection`, then `twoOperandGemmRejection`, in build order. A row that both resolvers decline
  throws with both reasons.
- EXPAND rounds with `tile == 1` use `contractFmaSumGraph()`, so FMA fusion sees product and sum together.

Supersedes: the earlier text that kept the per-element lane as a fallback beside the tiled path.
