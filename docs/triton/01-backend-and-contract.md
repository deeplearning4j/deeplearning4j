# Triton backend developer reference: the Triton graph backend and its preservation and performance contract

This file is detail for [ADR 0071](../../ADRs/0071%20-%20Triton%20backend.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0071 | Triton Graph Backend | Implemented |
| ADR-0136 | Triton Lane Preservation and Performance Contract | Proposed — design document, no implementation (2026-10-11). |

## Triton Graph Backend (ADR-0071)

**Former status:** Implemented. The source states no amendment or supersession.

NativeDynamicShapePlan launches one kernel per op, and every intermediate goes through global memory. Decision: a Triton backend compiles fusible segments of NativeDynamicShapePlan into fused kernels for NVIDIA, AMD and Intel GPUs.

### Execution modes and phases (ADR-0071 Decision)
- Each `GraphExecutionMode` (`GEM_TRITON`, `GEM_CUDA_GRAPHS`, `GEM_SLOT_BY_SLOT`, `GEM_AUTO`) is a complete, non-cascading path. A failure is a hard error.
- Non-fusible "gap ops" in a Triton plan use CUDA graph capture within the Triton path.
- `ExecutionPhase` is the runtime mode: WARMUP -> COMPILING -> COMPILED -> REPLAYING for capturable segments; SLOT_BY_SLOT for the rest.
- Triton code is guarded by `#if HAVE_TRITON`.

### Backend interface and segment state (ADR-0071 Decision)
- Triton, CUDA Graphs, oneDNN Graph and ACL Dynamic Fusion implement `GraphBackend`.
- `GraphSegment` has an immutable definition (`startSlot`, `endSlot`, `isCapturable`, `shapeKey`, set once in
  `buildSegments()`) and a mutable `ExecState`.
- `CompilationAuditEntry` records per-op compile status; skipped ops produce stale outputs on replay.
- There is no `pendingClose` or `deferredClose`; each slot has one persistent array.

### Segment selection and shape changes (ADR-0071 Decision)
- `canFuseSegment()` requires at least 50% of ops to be Triton-mappable. The source gives two minimums (2 in the
  diagram, `MIN_MAPPABLE_OPS = 1` in the criteria) and does not say which is current.
- Every op in a fusion group must be mappable; a non-mappable op breaks the segment.
- Kernels are cached by `{startSlot, endSlot, shapeKey}`. A shape change resets `ExecState` and recompiles; a seen
  shape is a cache hit. Segments are never binary-split on shape instability.
- Section types with `fusionVerified=false` (SPLIT, CONCAT, CONST_GEN) are excluded from Triton compilation to
  prevent SIGABRT crashes.

### Code generation and targets (ADR-0071 Decision)
- `TritonIRBuilder` emits TTIR with SSA value sharing, so fused intermediates never reach global memory. About 40
  ops are covered.
- Target priority is HIP (AMD), Level Zero (Intel), then CUDA (NVIDIA). Under ZLUDA, Triton loads native binaries
  through the native driver API, since `cuModuleLoadDataEx` expects PTX.
- `chooseFusedAttentionTileConfig()` sets `blockM = seqQ`; the former fixed `blockM=64` wasted 63/64 of compute on
  single-token decode.

### Section fusion and tuning (ADR-0071 March 2026 addendum)
- `FusionScoring.cpp` merges adjacent sections when the net score exceeds `TRITON_FUSION_MIN_SCORE` (default 5.0).
  The score weighs grid, memory, launch, register and attention-adjacency (+50.0) terms.
- Tuned optimum on SmolDocling/RTX 4090: warps=4, stages=1, +24.9% over warps=2, stages=1.

### Flags (ADR-0071 addendum)
- Default on: `ND4J_TRITON_SECTION_FUSION`, `ND4J_TRITON_FUSION_SCORING`, `ND4J_TRITON_FUSE_ATTENTION_NEIGHBORHOODS`,
  `ND4J_TRITON_FUSE_IDENTITY_SHAPES`, `ND4J_TRITON_FUSE_CAST_CHAINS`, `ND4J_TRITON_SPECIALIZE_PERMUTE_SEQ1`.
- Default off: `ND4J_TRITON_FUSED_MATMUL` (high risk; cuBLAS is faster for M=1), `ND4J_TRITON_COMPILE_ALL`.
- Tuning: `ND4J_TRITON_NUM_WARPS`, `ND4J_TRITON_NUM_STAGES`, `Environment.tritonAttentionBlockN()` (0 = auto).

### Build and costs (ADR-0071 Decision)
- Enable with `cmake -DHELPERS_triton=ON -Dlibnd4j.chip=cuda`. Triton 3.2.0 or later is required. The first compile
  of a segment takes 10-100 ms.

**Implementation state:** Implemented per the former status. Compiled PTX for sub-segments is cached on disk across
processes. Triton IR coverage was extended for VLM decode ops.

**Open work:** Op coverage will expand but never reach 100%. Each `fusionVerified=false` section type needs individual
verification before enabling. The source does not state other open items.

**Rejected alternatives:**
- CUDA Graphs alone: removes launch overhead but still runs each kernel separately and keeps N-1 intermediate stores.
- Cascading fallback between modes: failure is a hard error instead.
- Adaptive segment splitting on shape instability: segments stay fixed.

## Triton Lane Preservation and Performance Contract (ADR-0136)

**Former status:** Proposed design document, no implementation (2026-10-11). Companion to ADR-0135;
its Section G edits were applied to ADR-0135 that day.

Triton is a multi-backend fusion lane (CUDA/PTX, ZLUDA/HIP for AMD, Level Zero for Intel) gated only
by `isTritonAvailable()`. Its failures have been performance, not correctness, regressions, so the
working core is preserved. Natively compiled ops are the numerical reference. `GraphExecutionMode` is
never forced, DSP is never disabled, and a fallback never replaces a fix. The decision is in a later
part.

### Live mechanisms (A.1 to A.7)

- `TritonGraphBackend::refreshArgTablesForReplay` rebuilds argument pointers from the current buffers
  and fails closed. Direct-arg kernels cannot be refreshed, so `hasDynamicArgsInSegment()` forces
  indirect treatment. The consolidated arg table measured +70% (18.06 to 30.64 tok/s, SmolDocling,
  RTX 4090).
- `argTableStable` is removed and must not return. Staleness uses the `argTableGeneration` counter.
- `BufferPointerSnapshot::validate()` checks 12 invariants before any segment dispatch.
- Buffer sharing: `DspBufferColorMap` never colors `VIEW_OF_SLOT` views. The Triton alias arena
  redirects overlapping outputs to scratch.
- The cache hash excludes `startSlot`, `endSlot` and `segmentShapeKey`.
- `AttentionContract` sends unsupported shapes to native execution, never to a host fallback.
- `TRITON` downgrades to `AUTO` only with `fallbackToAutoIfTritonUnavailable=true`.
  `DspPlanAssertions.getSegmentCompiledBackend` returns `"Triton GPU"` as proof that Triton ran.

### Bit-exact rms_norm reduction (ADR-0136 §A.11)

Generic `tt.reduce` reassociation diverged by 1 ULP from native `rmsNormKernel`, flipping MTP token
tie-breaks. `TritonIRBuilder_emitters.cpp` now builds a fixed 3-stage tree: a stride-256 left fold, a
32-wide warp shuffle-down, and a cross-warp combine that zero-fills absent warps. The gate derives
`rowLen` from the last dimension. Draft acceptance rose from 17.6% to 20.7%. The fix covers
`rms_norm` only.

### Performance record (B.1 to B.18)

- Last clean band: 65.39 tok/s (B.11). B.17 measured 42.12 to 44.14 lateSteady against a 55.00
  target; both root causes are fixed, and closure awaits the pinned-clock D.6 run.
- Clock pinning is mandatory before any benchmark (B.12).
- Fixed: `-fno-threadsafe-statics` TypeID split (B.13), per-replay view fixups (B.10), INT8 KV
  placeholders (B.15), ignored causal and scale flags (B.16).

**Implementation state:** Live mechanisms are proven in current code. AMD and Intel libdevice
linking is absent, a code gap. AMD capture and replay under ZLUDA is unverified.

**Open work:** Per-op audit of the roughly 105-op table against native. B.4: `cudaMemsetAsync` error 2
in `dot_product_attention_v2`, not investigated. B.8: attention-aware gap chunking and a `bool_not`
trait fix, not implemented. B.14: visibility mechanism not understood; designed `vis=default` fix
absent. AMD/Intel libdevice linking. Changes at the `buildSegments` boundary need the 250-token sweep
(D.4).

**Rejected alternatives:** MATMUL in `tritonIncludeTypes` (B.6b, -9.5%). Matmul args in a captured
CUDA graph without refresh (B.5c, -57% to -74%). Per-gap-unit CUDA graph capture (B.6c, CUDA error 8).
Baking gap ops into CUDA graphs is prohibited.

### C. Preservation contract

C.1-C.5 are proven on NVIDIA only.

- C.1 Generation counters (`argTableGeneration`, `capturedArgGeneration`, `needsArgRefresh()`): every
  address source of a bound argument must call `markArgsStale()` on change.
- C.2 `copyConsolidatedArgTableToDevice` keeps argument order and aliasing.
- C.3 `cachedArgTableHostPinned` outlives the populating stack frame.
- C.4 A placeholder's declared dtype must match every bound buffer, checked before TTIR generation.
- C.5 Gap-never-captured-without-refresh is a standing invariant for `REBUILD` and `ARG_REFRESH`.
- C.6 Planner and emitter read one struct (`AttentionContract`), not re-derived assumptions.
- C.7 Default compile scope (`isPerElementCategory`) is a measured choice: decode MATMUL costs +9.5%.
  "Can compile" and "should compile" stay separate bits; the floor is `tritonCompileScopeRejection`.
  MATMUL follows the default scope with capture on or off.

### D. Performance contract

- Decode MATMUL stays out of Triton scope; scope changes need the 250-token sweep.
- Cache-cold test: an empty `nd4j.environment.tritonCacheDir` must compile ELEMENTWISE and reduction
  segments, reporting `"Triton GPU"` from `DspPlanAssertions.getSegmentCompiledBackend` and writing
  `ttir_<hash>.ptx`.
- Counters `ARG_TABLE_STABLE_HITS`, `ARG_TABLE_REFRESH_COUNT`; `gapExec` is a gate metric.
- No new unconditional `cudaStreamSynchronize` beyond the ~309 inventoried.
- Guard-set key (I10) is a superset of the A.6 FNV1a inputs; the disk tier must not use `startSlot`,
  `endSlot` or `segmentShapeKey`.
- Migration bar: byte-identical TTIR, fixed TTIR as oracle for `reduce_logsumexp`, `reduce_variance`,
  `stdev`.
- Gate: `run-benchmark.sh --tokens 250`, clocks pinned. SLOT_BY_SLOT ~39.25 tok/s. OPTIMAL/TRITON
  64.14-65.39 tok/s is the last root-caused band, superseded by F.10 (~100+ tok/s baseline). 86.91 tok/s is
  no gate until the `nm` check passes.

### E. Migration across ADR-0135 Phases 1-7

- P1: disagreement counter must be 0 on the qwen/gemma/lfm2-extract corpus before P2.
- P2: must not widen the decode op set; segmentation dump plus 250-token sweep.
- P3: one elementwise op at a time: Vulkan, CPU-MLIR, NVRTC/PTX, Triton.
- P4: `TritonOrderedReductionCorrectnessTest` and `TritonCompactReductionTest` (17 tests) keep pass count.
- P5: shared `BindingTable`, no Triton behavior change; add a 13th `BufferPointerSnapshot` invariant (no
  capture without refresh).
- P6: track the ~2 tok/s cold-cache cost before and after.
- P7: runtime-scalar ABI (ADR-0115), the only phase changing Triton behavior; D.5 does not apply.
- Rollback: `git revert` of the phase merge commit; no flag-gated fallback.

### F. Open Triton correctness risks

#### F.1 HIP graph replay under ZLUDA+AMD (ADR-0136 §F.1)

ADR-0117's addendum (`ZLUDA_TARGET_AMD || HAVE_MIOPEN` gates) contradicts ADR-0135 Phase 0 #11, whose removal
argues from `SD_HIP` only; unresolved. Test: search pre-removal history.

- F.2 `__nv_*` symbols are hardcoded in `TritonIRBuilder_emitters.cpp`; libdevice linking runs only on NVIDIA,
  so AMD/Intel fail at link time. Test: CUDA-free cross-compile job.
- F.3 The attention rejection list is manual; `fp8`, `fp8_e5m2`, `int4` KV coverage is unverified. Test:
  sweep every `weightDtype`.
- F.4 The per-op audit (A.8) covered reductions only; `conv2d_bp`, `deconv2d(+bp)` fall back silently. Test:
  extend the ordered-reduction test to `buildOpTable`.
- F.5 TypeID identity failure is total and silent (B.13, B.14). Test: injected compile failure must fail closed
  with a COMPILE/JIT diagnostic.

**Implementation state:** C.7 scope split in tree; completion of C.1-C.6 and Phases 1-7 is not stated.

**Open work:** F.1-F.5 tests; gate restore after B.17 (gate 55.00); standing C.5 test.

**Rejected alternatives:** decode MATMUL in scope (+9.5%); restoring `TRITON_EXCLUDE_OPS`; 70-82 tok/s gate
(F.7); widened cache key for B.15; plan-lifetime disk keys; per-phase flag-gated fallback.

### F.6 Triton shortfall at 42-44 tok/s on batch53 (ADR-0136 F.6)
Two causes were fixed on 2026-10-12. The timings used unpinned clocks, so they are directional until the D.6 run.

1. Triton libdevice calls were never inlined. Fix: AlwaysInliner and GlobalDCE after the libdevice link (20-token step 22.18 to 12.58 ms).
2. `platformMigrateSegmentInputs` walked all ~1390 inputs each step, with device switches per input. Fix: a per-call output-to-producer index; the device switches only when an input migrates.

Untraced 250-token OPTIMAL: 117.43 tok/s after fix 1, 130.37-132.87 after fix 2. CUPTI-traced runs (about 80 tok/s) must not be compared with the gate. Ruled out: B.18, H1, H4.

The uncommitted legacy-op change (`NativeDynamicShapePlan.cpp:2323-2403`) postdates the B.17 runs, so it is not their cause. It may still route decode `matmul` off the `MatMul` declarable (unmeasured). Design only: name-first resolution for exact, non-clashing matches; the legacy wrapper only for the `DECLARE_SYN(dot, matmul)` clash or when no declarable exists.

Open: per-input `cudaPointerGetAttributes`; `AffinityManager::currentDeviceId` always calls `cudaGetDevice`.

### F.7 Gate history (ADR-0136 F.7)
Superseded by F.10. The 70-82 tok/s milestone is unverified: `a10b2244` is an agent ID, and its 71.30 tok/s run failed `FINAL_VALIDATE`. B.8/B.11 (64.14-65.39 tok/s) is the highest root-caused, verified figure.

### F.8 Device-block attention pricing (ADR-0136 F.8, 2026-10-30)
The `emitDeviceBlockRows` fold runs one streamed KV walk per feature tile. Decision: the byte model `GraphBackendCostModel::attentionDeviceBlockBytes` is measurement, not admission. Triton CUDA attention admission is unchanged, except the split past/current KV row (`AttentionContract::dualBuffer`), which uses `clearsAttentionDeviceFloor`. `ATTENTION_DUAL_BUFFER` (which required `HOST_CHUNKS`) is retired. Prices are recorded only.
Open: after the CUDA gate, measure 250-token OPTIMAL and TRITON with `--op-timing`; propose an admission change, with its own sweep, only if Triton attention is slower than native.

### F.9 Settled-window lateSteady (ADR-0136 F.9, 2026-11-12)
A decode step is settled when every plan forward kept the plan phase, left `midExecutionCompileCount` unchanged, and ran no segment as `WARMUP`, `CAPTURED` or `FAILED`. `lateSteady` covers only steps after the last unsettled step (`decode::SettledSteps`), replacing the fixed `LATE_STEADY_START = 60`. There is no fallback: a decode that never settles reports no window and the benchmark fails with "the plan never settled".

### F.10 Baseline is ~100+ tok/s, before KernelSpec (ADR-0136 F.10, 2026-11-12)
User decision: SmolDocling OPTIMAL/TRITON decode ran at about 100+ tok/s before KernelSpec. The gate is settled-window lateSteady >= ~100, plus the FINAL_VALIDATE and D.1 bars. A run well below baseline is a failure, root-caused and never recorded as a baseline. KernelSpec consolidation is the prime suspect; its first found instance was central one-kernel range admission (decoder plan 1 to 696 segments). The source cites no commit for the ~100 figure.

### G. Applied edits to ADR-0135 (ADR-0136 G, 2026-10-11)
- `ARG_REFRESH` skips the rewrite when `argTableGeneration == capturedArgGeneration`; `argTableStable` is removed.
- Triton disk-cache key: FNV1a-64 over a version tag, `buildInfo`, `numWarps`, `numStages`, `numCTAs`, `maxNreg`, `fpFusion`, `disableLineInfo`, the TTIR text and the target arch. It excludes `startSlot`, `endSlot` and `segmentShapeKey`. No `.tkcache` file exists.
- Phase 5 invariant: no op is captured inside a replay range without a per-replay refresh mechanism. It was violated at least three times and needs a standing regression test; it is enforced at `isGapRangeCaptureSafe`.
- Open defect: `TritonIRBuilder_emitters.cpp` hardcodes `__nv_*` symbols, and the libdevice link (`TritonTargetDispatch.cpp:1351-1405`) runs only for `TritonGpuTarget::NVIDIA`. AMD and Intel transcendental kernels fail at compile or link time. Needs AMD/Intel CI.
- HIP: ADR-0117 says the six `graph/hip` files were gated on `SD_HIP || ZLUDA_TARGET_AMD || HAVE_MIOPEN`. The evidence the applied note cites for its resolution is not carried here; it is in the original text. Triton's AMD codegen (`TritonHipDispatch.h:14-15`) stays live.

### H. CPU lane P0 spike (ADR-0136 H, 2026-10-30)
`TritonGpuTarget::CPU` is added with `TritonTargetTraits`, so the shared emitter no longer hardcodes `__nv_` or an unconditional barrier. `TritonCpuTarget` runs the pinned triton-cpu pass pipeline and JITs through `sd::mlir_runtime::createStrictFusionEngine`. `TritonCpuGraphBackend` registers a `"cpu:..."` `DeviceProfile` but is not yet a full `GraphBackend`. `isTritonAvailable()` stays hardcoded `false` until P3 wiring and a correctness test exist.

**Implementation state:** F.6 fixes are in; B.17 is not closed. F.8 pricing is recorded only. The F.9 definition and the G edits are applied. H is P0 only.
**Open work:** the D.6 pinned-clock run (B.17), first on the post-Phase-0 tree; re-anchoring the ~100 tok/s baseline; the ZLUDA-AMD/Intel link fix; H's P3 wiring and correctness test.
**Rejected alternatives:** using the F.8 byte model to move attention out of Triton (changes the default compile-scope op set); the 70-82 tok/s target as a baseline; B.18's `buildSegments` change as the cause of B.17.
