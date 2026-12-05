# ADR 0136: Triton Lane Preservation and Performance Contract

## Status

**Proposed — design document, no implementation (2026-10-11).** This ADR is a
companion to ADR-0135. It does not change code. It collects the evidence for
ADR-0135's own claim that "Triton is the reference lane... It works in
production" (Phase 3) and that Triton's arg-table refresh/prepare-register
path is "the reference implementation" R1/R2 extracts, not rewrites (Phase 5).
It then turns that evidence into a preservation contract, a performance
contract, a phase-by-phase migration plan, an open-risk list, and a set of
proposed edits to ADR-0135. The Section G edits were applied to ADR-0135 on
2026-10-11, with the corrections noted in Section G. Nothing in
this document should be read as a correction of ADR-0135's architecture —
Triton mostly works today; the record below is dominated by performance
regressions and near-misses in the capture/replay and gap-dispatch layers
around a working core, not by the core itself being wrong.

## Date

2026-10-11

## Context

Standing direction from the user: Triton has mainly produced performance
regressions, not correctness regressions — buffer sharing and views are
"mostly working." The job is to design the preservation of what works while
ADR-0135's Phases 1-7 proceed, and to stop re-litigating already-closed
questions. Triton is multi-backend (NVIDIA via CUDA driver/PTX, AMD via
ZLUDA+HIP bypass, Intel via Level Zero), not CUDA-only; `isTritonAvailable()`
is the only gate; ZLUDA is the working AMD vehicle with ROCm libraries filling
gaps; NVRTC/PTX are separate light-dependency CUDA JIT lanes, not ZLUDA lanes.
Natively compiled ops are the numerical reference for every lowering.
`GraphExecutionMode` is never forced as a workaround; DSP is never disabled to
dodge a bug; a fallback is never substituted for a fix.

Sources for this document: ADR-0135 (read in full, current tree, 2026-10-11),
ADR-0116, ADR-0117, ADR-0061; the `libnd4j-math-kernels` skill's
backend-coverage reference; 24 dated project-memory files covering Triton/DSP
performance history back 176 days; a direct, line-cited read of the current
Triton backend source tree (`TritonGraphBackend*`, `TritonTargetDispatch*`,
`TritonIRBuilder*`, `TritonHipDispatch.h`, `DspBufferColorMap.h`,
`SlotBufferOwnership.h`, `NativeDynamicShapePlan.h/.cpp`,
`GraphExecutionMode.java`, `DynamicShapePlanExecutor.java`,
`DspPlanAssertions.java`); and four live benchmark logs from the current,
uncommitted tree (`/tmp/dtm-pt/vlm-b53-optimal`, `vlm-b53a`, `vlm-dsptiming-1`,
`vlm-optiming-1`). Git history was used selectively, not as a scan: the
current tail of this branch is all "Auto-commit: update project state" and
carries no bisection signal. Specific commits were read directly instead,
found either through the hashes the memory files cite (`git show
1199fded8e`, A.11) or through targeted pickaxe searches (`git log -S`, F.1).
Phase 0 and D7/D8 results come from `test_milestone` records, cited by ID.

---

## A. Evidence ledger: what works in Triton today

Each item is tagged **PROVEN** (direct current-code citation plus a named
test, milestone, or measured fix) or **BELIEVED WORKING, UNTESTED** (code
exists and is reachable, but no test or hardware run has ever exercised it).

### A.1 Arg-table refresh on replay — PROVEN

`TritonGraphBackend::refreshArgTablesForReplay`
(`libnd4j/include/graph/gpu/TritonGraphBackend_kernel.cu:1520-1850`) rebuilds
one device-pointer row per sub-kernel argument from each argument's *current*
`specialBuffer()`, redirects aliased outputs to scratch via
`prepareAliasBindings`, and publishes through `publishArgumentPointers`
(`TritonGraphBackend_kernel.cu:1223-1248`). It fails closed, not silently: an
unresolvable cached segment returns `Status::KERNEL_FAILURE` with an
error-reference message (lines 1584-1602); an ambiguous cache resolution
throws (`SINGLE_RESOLUTION_VIOLATION`, 1608-1646); a capture starting while
the previous row is still in flight throws `"Triton argument source still in
use at capture"` rather than racing. Direct-arg kernels (`useIndirectArgs ==
false`) are skipped because their pointers are baked straight into the CUDA
graph node and cannot be refreshed at all — `hasDynamicArgsInSegment()`
(`TritonGraphBackend.h:419-423`) forces indirect treatment for any argument
that is an external input or a segment-owned intermediate, so direct args are
only ever used where that is provably safe. This is the mechanism ADR-0061's
"Consolidated Arg Table for Graph Replay" section measured at +70%
(18.06→30.64 tok/s, SmolDocling, RTX 4090) when it was extended with
`copyConsolidatedArgTableToDevice`.

### A.2 Stability fast path — PROVEN, terminology has changed since ADR-0061

The literal `argTableStable` boolean described in ADR-0061 and the project
memory no longer exists. `NativeDynamicShapePlan.h:1521-1522` carries the
comment: *"argTableStable removed — use needsArgRefresh() / markArgsCurrent()
instead. All callers migrated to the generation counter."* The live mechanism
is a monotonic generation counter on `GraphSegmentExec`
(`NativeDynamicShapePlan.h:1356-1376`): `argTableGeneration` is bumped by
`markArgsStale()` whenever *any* address — external input or slot output —
changes; `needsArgRefresh()` is `argTableGeneration != capturedArgGeneration`;
`markArgsCurrent()` syncs the two after a refresh. The doc comment at
1352-1355 states this replaces "the fragile argTableStable boolean" because
the counter is "correct by construction," closing a historical class of bug
where only internal (slot-output) pointer changes were checked and external
drift slipped through (`refreshArgTablesForReplay`'s own stability decision at
`TritonGraphBackend_kernel.cu:1828-1849` explicitly counts both). **A second,
unwired, address-key-based "argTableStable elimination" design exists in
`SegmentExecutor.h` (lines 69-74) on a separate, dormant `SegmentExecutor`
class** — confirmed via call-site search that nothing outside its own `.cpp`
constructs it, and that `FrozenPlan` bypasses it entirely by delegating to
`NativeDynamicShapePlan::fromSerializedPlan`. It is dead scaffold, not a
second live code path, but Phase 5 work must not assume it is interchangeable
with the live generation-counter mechanism, or accidentally treat it as a
starting point for the shared `BindingTable`.

### A.3 Frozen-pointer invariants — PROVEN, plan-level, backend-agnostic

`BufferPointerSnapshot` (`libnd4j/include/graph/SlotBufferOwnership.h:228-340`)
checks 12 invariants (GPU address, DataBuffer identity, host address,
shape-info pointer, NDArray wrapper identity, buffer offset, `lengthOf`,
actuality flags, DataBuffer-not-closed, no previously-non-null-now-null,
device ID, memory ordering) via `validate()`, called at the top of every
`NativeDynamicShapePlan::execute()` (`impl/NativeDynamicShapePlan.cpp:3600-
3697`) through `validateLifecycleForPhase`, **before** any segment — Triton or
otherwise — is dispatched. `validateLifecycleForPhase` escalates its checks by
phase (`SlotBufferOwnership.h:354-361`): `REPLAYING` is the strictest,
checking buffer addresses against the snapshot and "no capture buffer drift."
This gate is upstream of and independent from Triton's own per-segment arg
tables; it is what makes "frozen pointers" a plan-wide guarantee rather than a
Triton-specific one.

### A.4 Buffer sharing and views — PROVEN, two independent layers

Exactly matching the standing direction that this is "mostly working":

- **Plan-level, cross-slot**: `DspBufferColorMap`
  (`libnd4j/include/graph/DspBufferColorMap.h`, 320 lines). Its own doc
  comment states views (`VIEW_OF_SLOT`) are never colored, their parent's
  buffer is not reused out from under them, and live ranges are extended to
  cover every view child. Coloring runs inside `phaseWarmup`
  (`compute()`/`apply()` at lines 6258/6267 of `NativeDynamicShapePlan.cpp`),
  strictly before `compileAndSealSegments` (6316) hands any segment to
  Triton — buffer-sharing decisions are final before Triton ever compiles
  against those slots.
- **Triton-local, intra-kernel**: a separate alias/scratch arena inside
  `TritonGraphBackend_kernel.cu` (`reserveAliasArena`, 1150-1167;
  `prepareAliasBindings`, 1169-1221) redirects an output argument to scratch
  when its resolved device pointer overlaps an input argument's — a concern
  `DspBufferColorMap` cannot see, since it is intra-segment data flow, not
  cross-slot reuse. It throws, never silently rebuilds, on an unexpected
  post-preflight change (`"Triton alias binding changed after replay
  preflight"`) or a capture-time topology change (`"Triton alias topology
  changed during capture"`).

Both layers are active simultaneously and are not substitutes for each other.
This is the direct evidentiary backing for the "buffer sharing and views
mostly working" standing assessment — it is backed by two independently
fail-closed mechanisms, not one, which is a stronger finding than the
original phrasing implied.

### A.5 Multi-target loading — PROVEN for the single gate, PROVEN with a caveat for capture

`isTritonAvailable()` is confirmed end-to-end as the single gate, exactly as
required: `TritonGraphBackend::isAvailable()` → `TritonTargetDispatch::
isReady()` → `detectTarget() != TritonGpuTarget::UNKNOWN`
(`TritonTargetDispatch.cpp:552-555`), surfaced to Java through
`NativeOps_dsp.cu:1793-1799` (CUDA) and hardcoded `false` on the CPU backend
(`NativeOps_dsp.cpp:1158-1162`, by design — "CPU has no CUDA launch target").
Detection order is HIP/AMD first, Level Zero/Intel second, CUDA/ZLUDA last
(`TritonTargetDispatch.cpp:557-697`); module loading is target-native
(`hipModuleLoadData` for AMD, `zeModuleCreate` for Intel, `cuModuleLoadDataEx`
only when the detected target itself is CUDA/ZLUDA). The AMD compile gate is
`ZLUDA_TARGET_AMD || HAVE_MIOPEN` (`TritonHipDispatch.h:14-15`) — this is live,
reachable code for Triton's own kernel compilation and launch path, and is a
**different file and a different mechanism** from the `graph/hip/
HipGraphBackend` CUDA-graph-*replay* scaffold that ADR-0135 Phase 0 #11
removed (see Section F.1 — the two are easy to conflate and the ADR text
currently does conflate them).

**Caveat (new finding, not previously documented anywhere in the evidence
reviewed):** the AMD lanes table in ADR-0135 states "CUDA graph recorder: Not
available" under ZLUDA (`GraphReplayFactory.cpp:159-165`). Triton's
ARG_REFRESH mechanism (A.1/A.2) exists specifically to patch a *previously
captured* graph's pinned arg-table bytes before replay. If there is no
recorder under ZLUDA-AMD, Triton kernels there can compile and launch
(modulo the libdevice gap, F.2) but the capture/replay half of ARG_REFRESH —
the half every performance number in Section B was measured against — has
never been exercised on that target. AMD/Intel Triton execution should be
read as **BELIEVED WORKING for compile+direct-launch, UNVERIFIED for
capture+replay**, which is weaker than "multi-target loading works" taken at
face value.

### A.6 Compile cache — PROVEN, with one correction to prior documentation

A single global `std::mutex compileMtx` serializes LLVM-based compilation
(`TritonTargetDispatch.cpp:742-743` — this exact line number matches
ADR-0135's own citation, independently confirmed). The disk cache
(`TritonGraphBackend_cache.cpp`) hashes FNV1a-64 over an ABI tag, the native
`buildInfo()` string, `numWarps`/`numStages`/`numCTAs`/`maxNreg`/`fpFusion`/
`disableLineInfo`, the full TTIR text, and the target-arch string
(`computeDiskCacheHash`, lines 112-159) — **and deliberately excludes
`startSlot`/`endSlot`/`segmentShapeKey`** (comment at 122-129: including them
previously caused "100% disk cache misses across plan lifetimes," e.g.
between VLM pages). **Correction to ADR-0135 §11 and to the prior
ADR-0061-derived description used earlier in this investigation:** the cache
file literals are `ttir_<hash>.ptx` and `ttir_<hash>.meta`
(`TritonGraphBackend_cache.cpp:161-173, 249-264`). There is no `.tkcache`
file anywhere in the current tree — see the Section G edit for ADR-0135 §11.
Live evidence that the cache works cleanly today: all four current `/tmp`
benchmark logs show `[TRITON_PRELOAD] device=0 kernels=662 alreadyLoaded=662
reloadedOk=0 reloadedFail=0` repeated across runs — zero reload failures
against the installed disk cache on the current (regressed, see Section B.11)
tree.

### A.7 AttentionContract — PROVEN, newest and most authoritative mechanism

`TritonIRBuilder::describeAttentionContract`
(`TritonIRBuilder_module.cpp` ~800, `AttentionContract` struct in
`TritonIRBuilder_types.h`) is the single struct read by both the section
planner (`identifySections`) and the attention emitters. Unsupported
attention shapes split to native execution, never a host fallback. Verified
by `DspSectionedAttentionTileCoverageTest`, 6 cases, green 2026-09-28 — the
newest dated memory file in the whole evidence set (13 days old at the time
of this document). This directly fixed three real correctness bugs
(Section B.16): a silently-ignored causal flag, a silently-ignored explicit
scale, and a BHSD/BSHD layout confusion between the planner and the emitter.

### A.8 Ordered-reduction correctness — PROVEN

ADR-0135 Phase 0 defect #4 (precision parity with native-as-compiled) is
fixed: `TritonOrderedReductionCorrectnessTest` + `TritonCompactReductionTest`,
17 tests, 0 failures on CUDA (ADR-0135 line 736). A second, independently
discovered wrong-math class (`reduce_logsumexp` computing `log(sum(x))`
instead of `log(sum(exp(x)))`; `reduce_variance`/`stdev` computing a plain sum
with no mean-of-squares) was found and fixed the same day via
`classifyOrderedReduction`/`emitOrderedReductionValue`, verified by a new
`TritonOrderedReductionCorrectnessTest` extension, 14/14 against native. Both
fixes are PROVEN; the method that found the second one (a systematic per-op
audit against native) is not yet applied to the full ~105-op table — see
Section F.4.

### A.9 Java-side mode resolution never silently downgrades by default — PROVEN

`DynamicShapePlanExecutor.resolveEffectiveGraphExecutionMode`
(`DynamicShapePlanExecutor.java:3022-3031`) only downgrades a `TRITON` request
to `AUTO` when the caller explicitly passed
`fallbackToAutoIfTritonUnavailable=true`. The default is to pass `TRITON`
straight through and let the native side fail closed.
`isTritonAvailable(NativeOps)` (3089-3091) propagates a failing native query
rather than swallowing it as "unavailable." Mode is re-resolved and
re-checked on every mode-change redispatch (4126-4152), not cached for the
plan's lifetime. `DspPlanAssertions.getSegmentCompiledBackend(sd,
segmentIndex)` (same package) returns the literal string `"Triton GPU"` when
a segment actually compiled through Triton — a concrete, already-existing
mechanism for asserting Triton really ran, as opposed to inferring it from
token-match rate or throughput (see Section B.13's cautionary history and
Section D.5's recommendation to use this assertion in the benchmark gate).

### A.11 Bit-exact `rms_norm` reduction tree — PROVEN, including why bit-exactness is not optional

Confirmed via direct `git show` of commit `1199fded8ec84032e37028328790521012e2d9eb`
(2026-09-23, 16 files, +1208/-345): Triton's generic `tt.reduce` lowering for
`rms_norm` reassociates freely, which produced a 1-ULP divergence from the
native CUDA `rmsNormKernel`/`device::blockReduceSum` path on specific
shapes (reproducer: prefill `rms_norm` width 1024, element 12289, row 12,
position 1). The fix replaced generic reduction with a hand-built 3-stage
tree in `TritonIRBuilder_emitters.cpp` that replicates the native kernel
exactly: a stride-256 thread-local left fold (built via `ReshapeOp`/
`TransOp`/`SplitOp` with `allowReorder=false`, using `__nv_fmaf_rn`/
`__nv_fmul_rn` externs to force the same FMA-contraction nvcc applies), a
32-wide warp-local pairing shuffle-down, and an up-to-8-warp cross-warp
combine where **absent warps are filled with literal zeros rather than
omitted**, so the tree shape — and thus its rounding behavior — stays
invariant regardless of how many warps are actually active. The gate
condition that decides when this bit-exact path applies was also corrected
(old: required the tensor's first-dimension shape to exactly equal
`reductionSize`, which mis-fires on multi-row batched reductions; new:
derives `rowLen` from the *last* dimension and allows `reductionSize <=
rowLen`). Validated: reproducer bit-exact across warmup/capture/replay;
`DspMixedPrecisionReplayTest` 43/43; `TestLLMOpCorrectness` 26/26; DSP core
batch 1357/0/0; canonical Qwen3.5 MTP losslessness gate green with **draft
acceptance improving 17.6% → 20.7%** — a direct, measured efficiency
consequence of bit-exactness. This is why bit-exactness is listed in this
document's Section A at all rather than deferred to a pure-correctness ADR:
a 1-ULP reduction-order divergence flipped token tie-breaks during
speculative decoding, which is a throughput-relevant failure mode even
though its root cause is purely numerical, not a missing optimization. The
same commit also fixed an unrelated diagnostic-buffer-fingerprint track
collision (staging vs. captured-alias tracks shared overlapping numeric
ranges, `NativeDynamicShapePlan.h`) by introducing disjoint
`BUF_FP_STAGING_BASE=48`/`BUF_FP_ALIAS_TRACK_BASE=80` constants and a
`PendingAliasProbe` struct keyed by `(stream, step)`. **This fix is
documented as covering `rms_norm` specifically, not stated as a generalized
solution for every reduction** — see Section F.4's existing concern about
the rest of the ~105-op table, which this finding sharpens rather than
resolves.

### A.10 Multi-target libdevice linking — CONFIRMED ABSENT for AMD/Intel (not "working")

Listed here for completeness and to close out the ledger honestly: this is
the one item in scope of "what works" that does **not** work, confirmed
against current code, not merely reported. See Section F.2 — included in
this section only to state plainly that it is not a gap in test coverage, it
is a gap in the code.

---

## B. Performance regression timeline

All entries are dated from project memory files (file age stated relative to
2026-10-11) and cross-checked against ADR-0135/0061/0117 where those
documents also describe the event. "Stage" uses ADR-0135's own vocabulary
(S0 snapshot, S1 semantics, S2 schedule, S3 emission, S4 target compile,
codegen-compile-cache, link, R1 bind, R2 capture/replay, host-per-replay-work,
sync/stream-ordering, memory-allocation).

| # | Date (age) | tok/s before → after | Config | Root cause | Status | Code location | Stage |
|---|---|---|---|---|---|---|---|
| B.1 | ~Apr 17-18 (176d) | 20% → 80% match rate | TRITON_SKIP override | `GEM_TRITON` mode's `AUTO_SEAL`/frozen-fast-path machinery kept running even when `tritonSkipKernels()` should have forced slot-by-slot; frozen context reused with changed external inputs | **Fixed** | `NativeDynamicShapePlan.cpp` ~1182, ~1625 | R2 capture/replay |
| B.2 | ~May 5 (159d) | token repeat from step 4 | merged composite capture | `tritonOrderedRangeGuard` skipped gap ops as non-leader units during *merged* capture (correct for per-island capture, wrong for merged) — slot 104's `gather(input_ids)` never ran after warmup | **Fixed** (`tl_mergedCaptureActive` flag) | `NativeDynamicShapePlan_gpubackend.cu` | R2 capture/replay, host-per-replay-work |
| B.3 | ~May (153d) | degenerate repeating-token output | merged composite capture | Inverse failure introduced by B.2's own fix: `isGapRangeCaptureSafe` and the actual `handleGapRange` capture path disagreed, baking a live cuBLAS matmul gap into every island's graph with no refresh mechanism | **Fixed** (`!aliasesInput() && !frozenConstantSlot()` rejection + island-range filter) | `NativeDynamicShapePlan_gpubackend.cu` ~782, ~2246 | R2 capture/replay |
| B.4 | 159d | hard failure, not perf | `TRITON_compileAll_safe` prefill | `cudaMemsetAsync` error 2 inside `dot_product_attention_v2`, slot 377, after full model reload | **Open — "not yet investigated"** per its own memory file; MEMORY.md's bucket placement implies closure the file does not support | `DataBuffer::setToZeroBuffers` | S4 target compile / R1 bind |
| B.5 | 145d | baseline 50-51 tok/s; gapExec 85% of step | monolithic vs composite replay | Structural: 91 unbatched matmuls (`inputRejected=3945` from cross-layer deps) | Baseline snapshot, superseded by later measurements (not a fix) | n/a | host-per-replay-work |
| B.5a | 145d | 50.19 → (+0.9%, shipped) | — | Persistent bgemm scratch (P8) | **Shipped** | batched-GEMM path | memory-allocation |
| B.5b | 145d | 49.76 (+21% over an earlier point, shipped) | — | Batched-GEMM mixed-type cast (P9) | **Shipped** | batched-GEMM path | S2 schedule |
| B.5c | 145d | → 21.40 / 21.99 tok/s (**-57% to -74%**) | N34 / N37 experiments | Allowing matmul args inside a captured CUDA graph with no refresh mechanism | **Reverted — never shipped** | capture path | R2 capture/replay |
| B.6 | 136d | current 66.71 (commit `9af2ddc429`); cited peak 86.91 (commit `52ad5cf5d5`) | — | Peak attributed to "Triton attention blockM=1 decode" | Peak **UNVERIFIED** — see B.13's precedent; never re-confirmed that Triton was actually compiling on that commit | n/a | — |
| B.6a | 136d | → 12.0 tok/s (**catastrophic**) | commit `c6d542432b` | Triton not launching at all; silent cuBLAS fallback | **Regression, later superseded** | mode resolution / S4 | S4 target compile |
| B.6b | 136d | → 60.40 (**-9.5%**) | N108: add MATMUL to `tritonIncludeTypes` | Triton compile + arg-table-refresh overhead beats cuBLAS's win for M=1 decode matmuls | **Rejected, documents a real perf-contract invariant** (see Section D.1) | admission scope | S2 schedule |
| B.6c | 136d | CUDA error 8 ("legacy stream depends on capturing stream") | N110: per-gap-unit CUDA graph capture | Reshape/copy inside a gap unit calls `cudaMemcpyAsync` on the legacy stream via `DataBuffer::syncToPrimary` while another stream is capturing | **Rejected** | sync/stream-ordering | sync/stream-ordering |
| B.7 | 99d | "68-70" baseline **invalid** | SmolDocling | `detectFrozenConstants` illegally froze `gather(cos_cache, position_ids)` — model skipped per-token RoPE position work, 4-token-loop degenerate output mistaken for a good number | **Root-caused; true clean baseline restated as 64.14** | shape-freeze pass | S1 semantics |
| B.8 | 99d | 64.14 tok/s true baseline | SmolDocling, quiet box | Real residual delta ~3-4 tok/s: ~1.6-2.0ms/step correctness-mandated cast-cache D2D refresh + ~2.97ms/step for 33 live cuBLAS matmuls/step, blocked from Triton/batching by `maxCapturableGapSlots=32` default and attention-trait gap fragmentation; `bool_not` missing `OP_TRAIT_FULLY_WRITING` blocks a cheap merge | **Partially open** — recovery path (attention-aware gap chunking, `bool_not` trait fix) identified, not implemented | `isGapRangeCaptureSafe`, `NativeDynamicShapePlan_gpubackend.cu` ~933-965; `DspConfig.h:56` | S2 schedule, host-per-replay-work |
| B.9 | 99d | gapExec = 95-99% of composite-replay time (first-ever direct measurement, commit `11c77db955`) | all configs | Composite/island replay optimizations (`islandLaunch`/`argRefresh`/`islandDirty` ≤33µs) were measured and found to be <1-5% of per-step cost; nearly all cost is live gap execution | **Measured, reframes B.5/B.6/B.8's whole prior optimization direction** | `NativeDynamicShapePlan_gpubackend.cu`, COMPOSITE_REPLAY_TIMING | host-per-replay-work |
| B.10 | 98d | 62-64 → 38.5 tok/s (**halved**) | OPTIMAL | `postReplayFixupRange` Step-2 re-executed audit-flagged 0-node VIEW ops on every replay (reshape ×4344, `expand_dims` ×2197 per 250 tokens, ≈26/token, each wrapped in sync-guard ceremony ≈2.3s/250 tokens) | **Fixed, commit `c414f35310`** | `postReplayFixupRange`, `slotSkipsPostReplayFixup` extended to `isViewCapableOp()` | R2 capture/replay |
| B.11 | 98d | **65.39 tok/s** (post-fix, above the old 62.3-64.1 band) | OPTIMAL | B.10's fix, plus WS-N4 trims (commit `6c182b3c22`) improving SLOT_BY_SLOT 30→39.25 | **Closed, this is the last root-caused clean number for OPTIMAL/TRITON** | — | — |
| B.12 | 97d | 65.39 → 61.0 "regression" → 64.97 (clock-pinned) | OPTIMAL | NOT a code regression: GPU DVFS idle-downclock (decode is launch-bound, ~11% GPU util, 674 tiny launches/step) parked clocks at P5/960MHz | **Closed as measurement noise; clock pinning is now mandatory before any benchmark on this box** | `~/.kompile/pin-clocks.sh` | — (environmental) |
| B.13 | 107d | ">90% match" was never Triton | "green" commit `5f3f34b2a4` (Jun-9) | `-fno-threadsafe-statics` (`CompilerFlags.cmake:27`) caused a TypeID ODR split with MLIR's static locals, breaking `hasTrait<IsIsolatedFromAbove>()` pointer identity → 100% Triton compile failure, silently swallowed, 100% fallback to slot-by-slot, which trivially matches the reference | **Fixed, commit `e7a385cf16`** | `CompilerFlags.cmake` | codegen-compile-cache / link |
| B.14 | 113d | same symptom, different mechanism, 8 days after B.13's fix | `~Jun-20` | `libtriton.a`'s bundled `-fvisibility=hidden` (appended last by Triton's own CMakeLists, overriding our `default` setting) caused GNU ld to demote the merged `STB_GNU_UNIQUE` TypeID symbol to `STB_LOCAL` | **Symptom not present today; mechanism not fully understood.** The designed fix (`patch_triton.cmake` "Part 7", a `vis=default` dep-cache key) is not in the tree: Part 7 is now an unrelated test/bin-subdirectory patch, and `vis=default` appears nowhere. The CUDA library built 2026-10-11 12:56 still shows the TypeID `::id` and its guard as `b` (local, one copy each). Yet Triton compiles fresh kernels: `~/.kompile/cache/triton` gained 321 new `.ptx` files in the 48 hours before 2026-10-11, the newest at 12:20. So a `b` binding alone is not the failure condition; see D.1 and F.5 | `libtriton.a` visibility; link | codegen-compile-cache / link |
| B.15 | 86d | 1% match vs STATIC | INT8-V2 quantized-KV decode | KV placeholder declared **FLOAT** even when the bound buffer held INT8; Triton's `dot_product_attention_v2` flash-attention kernel is f32-only by construction, so it silently read INT8 bytes as float garbage; the Triton segment cache key had no dtype dimension so even a type-aware fix would not have forced a cache miss | **Fixed, commit `374a69cd8d`**: KV placeholders declared INT8 before any plan build | `GenerationPipeline.prefillWarmupAndFreeze`, `TritonIRBuilder_kernels.cpp:1300` | S1 semantics |
| B.15a | 18d | correctness (indirect throughput: MTP draft acceptance 17.6%→20.7%) | `rms_norm`, all Triton configs | Generic `tt.reduce` reassociation produced a 1-ULP divergence from native `rmsNormKernel`, flipping MTP token tie-breaks | **Fixed, commit `1199fded8e`** (2026-09-23), see A.11 | `TritonIRBuilder_emitters.cpp` (bit-exact 3-stage reduction tree) | S3 emission |
| B.16 | 13d (newest) | correctness, not throughput | AttentionContract formalization | Causal flag silently ignored on Triton dpa_v2 (affected GLM/GptOss/Granite/Llama4/Mistral/Nemotron/OLMo/OpenELM/Phi); explicit scale silently ignored (Gemma4); planner misread `[B,S,H,D]` as `[B,H,S,D]`, causing CUDA error 700 on a 192-tile prefill | **Fixed, 2026-09-28**, `DspSectionedAttentionTileCoverageTest` 6/6 | `TritonIRBuilder_module.cpp` ~800 | S1 semantics / S3 emission |
| B.17 | **current, 2026-10-11** | **55.00 target → 42.12-44.14 lateSteady (FAIL)** | SmolDocling OPTIMAL and SMOLDOC_IDEAL, `effective=TRITON` confirmed across 4 live `/tmp` runs | **Root cause not identified by any evidence gathered.** Below the already-lowered 55.00 gate target, and well below the previously-closed 64-65 tok/s band (B.11). Cache preload is clean in all 4 logs (662/662, 0 reload failures), so this is not a cold-cache artifact. All 4 logs are dated 2026-10-07 20:45-21:47, from the batch53 tree; a fifth directory, `vlm-optiming-fix-1` (2026-10-08), is empty. B.18's `buildSegments` change came later (2026-10-10), so it cannot cause B.17 (see F.6). | **ROOT-CAUSED 2026-10-12 (F.6 update).** Two causes. (1) The libdevice calls added by `1199fded8e` were never inlined. (2) A quadratic per-step migration boundary from `bbe4e7bb45`. Both are fixed. Untraced, unpinned 250-token OPTIMAL measured 130.37 and 132.87 lateSteady, with identical tokens. Closes on the pinned-clock D.6 run. | `TestSmolDoclingOptimizedPipeline#testOptimizedDoclingPipeline`, `BenchmarkRunner` | S2 schedule / replay suspected (gapExec), not yet proven |
| B.18 | **current, 2026-10-10/11** | CUDA `DspDynamicOutputSizeTest`: 22/24 (expected 24/24) | AUTO V3 (capture-admission path) | Live, multi-agent session (`c6a7a362`, "Agent A") modified `buildSegments` exclusion/seed logic to fix 6 pre-existing CUDA-graph-capture rejection failures on NMS-downstream dynamic-shape ops (NMS → `sel` → {`size(sel)`, `abs(sel)`, `gather`→`sum`}); the fix correctly narrows `sel` itself but its elementwise consumer `abs(sel)` keeps a stale shape `[5]` once that slot runs outside a capturable segment under AUTO — a regression introduced by the same change that fixed the 6 others. CPU side shows the matching symptom as a `TransformLoops::loopTransform` status-50 error ("input length 0 != output length 5") | **Fixed 2026-10-11.** Milestone `01703499` (03:21Z, proc-171): CUDA 24/0/0/0. A taint closure now drives `detectFrozenConstants`, the `buildSegments` exclusion and a one-way `isDynamicShape` seeding (`NativePlanCompiler.cpp:846`, `fromSerializedPlan:2625`). CPU: milestone `19682a96`, 24/0/0/12. Milestone `b7d9b235` records the regression, not its fix. | `NativePlanCompiler.cpp`, `buildSegments` (`NativeDynamicShapePlan.cpp:9980`), `detectFrozenConstants` (`NativeDynamicShapePlan_slotexec.cpp:1606`) | S2 schedule (capture-admission) |

### Recurring structural causes

Five patterns recur across eras, independent of any single fix:

1. **Gap execution dominates and resists fixing.** B.5, B.6, B.8 and B.9
   independently re-derive, across four different measurement eras, that
   live (uncaptured) gap ops — overwhelmingly unbatchable cuBLAS matmuls for
   M=1 decode — are 79-99% of per-step cost, and that Triton compile scope
   cannot absorb them without a net loss (B.6b: +9.5% cost). This is close to
   an architectural ceiling, not an unfixed bug.
2. **Baking gap ops into captured graphs is a repeatedly rediscovered
   landmine.** B.3, B.5c and B.6c are three structurally different attempts
   to capture live gaps, all reverted, two of them catastrophic
   (-57% to -74%). The standing rule ("never bake gap ops into CUDA graphs")
   exists because of this history, not as a precaution against a
   hypothetical.
3. **The `IsIsolatedFromAbove`/TypeID trait check is a recurring single point
   of total, silent Triton failure.** B.13 and B.14 are two independent
   mechanisms (compiler flag, link visibility) eight days apart producing the
   identical symptom — 100% Triton compile failure swallowed by the
   diagnostic handler, invisible because the slot-by-slot fallback trivially
   matches the reference it is being compared against. This is a structural
   fragility in a cross-TU/cross-library symbol-identity check, not a
   one-off. See Section F.5.
4. **Fragmented op-trait/category/emitter catalogs cause silent
   wrong-dispatch or wrong-math, independent of performance.** B.8's
   `bool_not` trait gap, A.8/B.16's wrong-math reductions, and B.15's
   dtype-blind cache key are three different instances of the same root:
   "5+ parallel per-op catalogs, no consistency check," as the
   `emitter-dsl-feasibility-audit` memory file states explicitly.
5. **Apparent regressions are repeatedly measurement or environment noise,
   not code.** B.12 (DVFS idle-downclock) is the clearest example; the lesson
   ("pin clocks before any benchmark on this box") is written into Section
   D.4's benchmark gate below precisely because the team had to re-learn it.
6. **Numerical non-bit-exactness in Triton's generic lowering surfaces as an
   efficiency regression, not a crash, and only under speculative decoding.**
   B.15a is the clean example: a 1-ULP `rms_norm` divergence from native
   produced no wrong-shape error and no visible correctness-test failure
   mode other than degraded MTP draft-acceptance rate. This is a distinct
   failure shape from cause #4 (wrong-math/missing emitters, which produce
   outright wrong answers) — bit-exactness bugs produce answers that are
   individually "close enough" by normal tolerance but systematically costly
   once downstream token-selection logic is sensitive to tie-breaks. Any
   future reduction-heavy op migrated through Triton (Section E, Phase 4)
   should be checked for this failure mode specifically, not just for gross
   correctness.
7. **The segment-admission/capture-rejection boundary (`buildSegments`, the
   frozen-constant and dynamic-shape taint) is modified often, and every
   change to it can move work between captured and live execution.** B.18
   is the most recent example; it was fixed the same day. Per B.9, the
   captured/live split is the dominant cost driver. So any change at this
   boundary needs the 250-token sweep (D.4) as well as the correctness
   gate, even when the change is a correctness fix.

---

## Decision

### C. Preservation contract

ADR-0135 already states the direction: Phase 3 calls Triton "the reference
lane... It works in production," and Phase 5 states Triton's arg-table
refresh and prepare/register path "is the reference implementation of
ARG_REFRESH and device coherence. It is extracted into the shared component,
not rewritten. Other lanes adopt it." This section makes that concrete:
exactly which mechanisms, exactly which invariant each one depends on, and
exactly which other backends inherit which piece.

| # | Mechanism to adopt as reference | Invariant it depends on | Backends that should inherit it |
|---|---|---|---|
| C.1 | Generation-counter stability tracking (`argTableGeneration`/`capturedArgGeneration`/`needsArgRefresh()`, A.2) | Every address source that feeds a bound argument — external input **and** slot output — must call `markArgsStale()` on change. The historical bug this replaced (B.2/B.3's era) existed because only one of the two was checked. When Phase 5 generalizes this into the shared `BindingTable`, each backend must independently enumerate its own invalidation points — Triton's 8 `replayHandle.reset()` sites do not transfer by assumption to `BYTE_COPY` or `DIRECT` backends, which have different reset topologies. | All R1/R2 backends. This is the single biggest win available to `DIRECT` backends (CPU-MLIR, MLX, NNAPI, OpenVINO, oneDNN, ACL), which ADR-0135 §9 itself says currently lack any equivalent coherence mechanism. |
| C.2 | Consolidated per-segment arg-table copy (`copyConsolidatedArgTableToDevice`, A.1) | Consolidation must preserve per-sub-kernel argument **order** and **aliasing** — the same `DataBuffer` bound to two argument rows must resolve to the same device address after consolidation. This is what turned ~79,000 per-kernel H2D memcpys into ~50 (B.11's predecessor fix). | Vulkan's `BYTE_COPY` class is the closest architectural match ("copy drifted inputs into the captured buffers") and the most likely to benefit from the same batching. |
| C.3 | Persistent pinned host arg-table mailbox (`cachedArgTableHostPinned`, `TritonGraphBackend.h:383-385`) | The buffer must outlive the call-stack frame that populated it — this is what fixed a SIGSEGV-on-replay-reading-freed-stack-memory bug. Ownership moves to the replay handle once a graph captures it as an H2D source (`TritonGraphBackend.h:388-391`). | Any backend whose R1 `BindingTable` construction currently uses a stack-local staging buffer. §9's own wording ("A `BindingTable` is built on every call from the descriptors") does not yet specify persistence — this is a concrete gap to close in Phase 5, see Section G.4. |
| C.4 | Dtype-aware cache/TTIR keying, corrected per A.6 | B.15's root cause was **not** a missing cache-key dimension — the TTIR text is generated from the op's *declared* dtype, and the KV placeholder was declared FLOAT while holding INT8 bytes, so the cache key (which includes TTIR text) was never wrong given that upstream error. The actual invariant is upstream, in S1: a placeholder's declared dtype must match the dtype of every buffer ever bound to it, checked before any TTIR is generated, not papered over by widening the cache key. | NVRTC/PTX (`JitGraphBackendCommon.cu:340-384`) have the *admission*-side version of this same hole already tracked as Phase 0 defect #2 (admission ignores binding dtypes); the S1 fix generalizes to both. |
| C.5 | Gap-never-captured-without-refresh | This is ADR-0135's own `REBUILD`/`ARG_REFRESH` contract, but B.3, B.5c and B.6c show it has been violated three times by three different code paths. It needs to be an enforced, named, standing invariant — not documentation — before Phase 5 lands. See Section G.4 and E's Phase 5 exit criterion. | Every backend whose replay class is `REBUILD` or `ARG_REFRESH` (Triton, NVRTC, PTX, CUDA graphs generally). |
| C.6 | `AttentionContract`'s single-struct-for-planner-and-emitter pattern (A.7) | B.16's root cause in every one of its three bugs was the planner and the emitter each independently re-deriving an assumption (causality, scale, layout) instead of reading one shared contract. | Generalizes beyond attention: any op family where the admission/planning decision and the emission decision can disagree about runtime-shape-dependent layout should be required, by Phase 2's own capability-record generation, to read the same struct the emitter consumes — not two independently-drifting ones. |
| C.7 | Conservative default compile scope (`ELEMENTWISE+IDENTITY` only, widened only by explicit `tritonCompileAll`/`tritonIncludeTypes`) | B.6b (N108) is direct, measured proof that widening this scope to include decode-time matmul costs 9.5%. This is an optimization decision proven correct by experiment, not a capability gap to be "fixed" by a more permissive admission model. | Phase 2's admission-record generalization (ADR-0135 line ~1023) must keep "can compile" and "should compile" as separate bits for every backend it touches, not just Triton. |

**2026-11-10 note on C.7's code location:** the mechanism C.7 describes
(`shouldStayNativeOrdered`/`SECTION_TYPE_CONFIGS`, `graph/gpu/SectionTypeConfig.h`,
called from `TritonGraphBackend_compile.cu`) was dropped — not superseded —
when Triton admission moved to `TritonSegmentPlanner.h`/
`kernelspec::dispatchSlot` during the in-flight ADR-0135/0141 lowering
migration; `KernelSectionType` and `SectionTypeConfig.h` no longer exist
anywhere in the tree. The "should compile" floor is re-expressed, over the
live `kernelspec::KernelCategory` classifier instead of the retired
`KernelSectionType`, as `graph/gpu/TritonCompileScope.{h,cpp}`
(`tritonCompileScopeRejection`), called once per slot from
`TritonSegmentPlanner.cpp`'s `dispatchAndAdmitSlots` — the one call site
shared by both `TritonGraphBackend_compile.cu` and
`TritonCpuGraphBackend.cpp` — strictly after the "can compile" checks
(`tritonRangeRejection`/`kernelspec::admitRangeOnRegisteredLane`), keeping the
two bits separate exactly as C.7's last column requires. Default scope is
still `isPerElementCategory` (ELEMENTWISE-like + IDENTITY + the newer
COMPARISON/LOGICAL/CAST categories that did not exist as distinct
`KernelCategory` values when C.7 was written but were already bucketed with
ELEMENTWISE in the old flat classification), widened only by
`TritonConfig::compileAll()`/`includeTypes()`. The MATMUL-under-CUDA-graph-
capture carve-out (B.6b's twin correctness concern) now applies
unconditionally — not bypassable by `tritonIncludeTypes` the way the retired
file's `shouldStayNativeOrdered` allowed, which was a latent gap, not an
intended escape hatch; nor by ADR-0167's per-op `opBackendPriority` pin
(`tritonSlotLiftedByRoutingPolicy`) — both can lift the rest of
the default-scope floor, never this invariant. The ADR-0141 coverage census
(`KernelLaneCoverage.cpp`) reuses the same `tritonCompileScopeRejection`
family so a row's census cause and its production behavior cannot drift
apart again (see ADR-0141's 2026-10-24 w7-shape entry and its 2026-11-10
follow-up notes).

**2026-11-14 addendum: the MATMUL-under-capture carve-out is retired.** The note above made it
unconditional with no evidence behind it. B.6b measured a throughput cost, not a replay defect.
Every recorded MATMUL-in-graph failure involves cuBLAS or a native gap op, and a Triton MATMUL's
replay refreshes the same arg table (A.2) every Triton stage kernel uses. MATMUL now follows C.7's
default scope with capture on or off. It is not compiled by default and is widened only by
`tritonCompileAll`/`tritonIncludeTypes` or an ADR-0167 rule. See ADR-0141's 2026-11-14 entry.

**2026-11-15 addendum: generator-state programs are in the default scope.** The TritonCompileScope
rewrite classified every `CONSTANT_GENERATION` and `DATA_MOVEMENT` row as always native-ordered. That
included the draw rows (`CONSTANT_GENERATION` with `ConstantGenExpansion::RNG`) and the token
sampler (`DATA_MOVEMENT` with a `TokenSamplerExpansion`). Those programs carry the central generator
state (ADR-0126: the UINT32[4] GENERATOR runtime-state operand, advanced in the plan and published at
`execute()` exit). Before the rewrite Triton compiled them by default. After it, they ran native,
and every forced-Triton RNG and token_sample case failed its "always native-ordered" scope check.
`tritonStatefulProgramRow` (`TritonCompileScope.cpp`) restores them:
- `tritonCompileScopeRejection` keeps such a row in the default scope unless a non-empty
  `tritonIncludeTypes` list leaves its category out.
- `tritonDemoteShapeControlRuns` never demotes it: its small integer operands are generator state
  and seeds, not shape bookkeeping.

Other `CONSTANT_GENERATION` and `DATA_MOVEMENT` rows stay native-ordered. This changes what decode
compiles by default, so D.4's 250-token sweep gates keeping it.

**2026-11-10 follow-up (census, ADR-0167 pin, shape-control, exclusion):**

* *Census.* A Triton cell the lane admits ("can compile") but whose category is outside the
  default scope ("should compile") keeps its `CENTRAL_TYPED_ADMISSION` verdict, `admitted`,
  `productionAdmitted` and `typedProbeVerified` unchanged and gains the cause annotation
  `SCOPE_EXCLUDED:<KernelCategory>` — in the text `COVERAGE` line, `COVERAGE_NATIVE_LANE`, the
  `exportedCells` JSON and `kernelSpecCoverageCensusReport` alike (all render one `row.cause`).
  It is evaluated against `tritonDefaultScopePolicy()` (compileAll off, no include types, no
  capture), not the live environment, so the report is deterministic and the memoized cell
  cache stays valid. `tools/coverage/op_coverage.py` reports it as its own `SCOPE_EXCLUDED`
  status (admitted, not executed by default policy; no finding; execution evidence outranks
  it). Tests that force Triton (`LaneUnderTest.TRITON`, `tritonCompileAll=true`) key on the
  verdict, which is unchanged, so every capability-admitted cell is still executable.
* *ADR-0167 Level 2.* `tritonSlotLiftedByRoutingPolicy` asks
  `graphLaneRoutingPin(slot, representativeOutputDtype(...)).prefers` — the one place the
  `(identity key, dtypeToken, device)` triple is derived. Two rule shapes lift the default-scope
  floor (including `alwaysNativeOrdered`), as an explicit include always did:
  * a **pin** (matched, lists no `native`): native is forbidden, and demoting the slot would
    fail the plan closed (`graphLaneRoutingSegmentFailure`);
  * an **ordered preference** that lists a graph backend ahead of `native` (`triton,native`,
    `onednn,triton,native`): the author's explicit preference outranks the default floor, but
    `native` stays a legitimate later choice, so this is **not** fail-closed — if Triton then
    declines the slot for its own reasons the slot runs native with no error. `native,triton`
    (native first) prefers nothing and the default scope applies, as does a rule listing only
    `native`.
  (Retired 2026-11-14: MATMUL-under-capture was checked first and never lifted by either shape.
  MATMUL now follows the default scope with both shapes; see the addendum above.)
* *Small-integer shape-control heuristic* (HEAD `sectionLooksLikeShapeControl`/
  `slotLooksLikeShapeControl`) is restored as `tritonDemoteShapeControlRuns`, over maximal runs
  of still-admitted, same-`KernelCategory` slots (the re-expression of a HEAD "section"), using
  `dsp::resolveSlotTraits`, `dsp::resolveInputSourceArray` and, for the array predicate, the
  one bounded predicate `sd::ops::isSmallIntegralControlBounded`
  (`ops/declarable/SmallIntegralControl.h`, defined beside and shared with
  `OpDescriptor::isSmallIntegralControl`) called with **HEAD's window: integral/BOOL, length
  0..64 (empty arrays count), rank <= 8** (`kHeadShapeControl*` in `TritonCompileScope.cpp`;
  HEAD `isShapeControlArray`, `git show HEAD:libnd4j/include/graph/gpu/TritonGraphBackend_compile.cu`).
  This corrects an earlier re-expression that used OpDescriptor's `[1, 32]` shape-cache window,
  which silently stopped treating 33..64-element and empty integer tensors as bookkeeping.
  OpDescriptor's own callers keep `[1, 32]` unchanged. A run is demoted only if every slot looks
  like shape control, its category is not explicitly included, and no slot is lifted by routing
  policy or requests non-default matmul arithmetic.
* *Per-op exclusion list.* `TritonConfig::excludeOps()`/`isExcludedOp()` and every surface that
  carried it (`Environment` C++/Java, `ND4JSystemProperties.TRITON_EXCLUDE_OPS`,
  `TritonProperties.EXCLUDE_OPS`, `BenchmarkConfig`/`BenchmarkConfigApplier`, the platform
  tests) were removed from the working tree in one sweep, so it is **not** restored as a knob.
  Its effect has a home in ADR-0167: `nd4j.dsp.opBackendPriority=declarable/<op>=native`
  (optionally `:<dtype>@<device>`, or `vulkan,native` to exclude from Triton only) is enforced
  upstream of `TritonCompileScope` — `applyGraphLaneRoutingPolicy` never offers a Triton backend
  to a slot whose rule omits it. Legacy-family ops (scalar/pairwise/transform/broadcast/reduce)
  are excludable individually too: the rule key is the op's census identity,
  `legacy/<FAMILY>/<opNumber>` (e.g. `legacy/TRANSFORM_SAME/0=native` keeps `Abs` native). The
  retired knob matched on the op name; the identity key is its replacement and is validated
  against the census at set time (an unknown legacy identity is a parse error). The eager level
  (`nd4j.helpers.opPriority`) does not accept legacy keys: legacy eager helpers are collected by
  `OpRegistrator::collectLegacyHelpers`, not `KernelDispatchHelper`, and that path does not consult the
  property, so accepting the rule would let it be silently ignored.

**Caveat carried over from A.5:** items C.1-C.5 above are proven against
Triton-on-NVIDIA (or ZLUDA-with-a-working-recorder). Where Triton itself runs
without a CUDA-graph recorder (AMD lanes, per ADR-0135's own table), the
capture-dependent half of C.1/C.3/C.5 has never been exercised, so "extract
Triton's reference implementation" in Phase 5 should extract the
NVIDIA-proven, capture-based version, and treat AMD/Intel's uncaptured
direct-launch path as a second, explicitly different code shape — not a
variant of the same one.

### D. Performance contract

#### D.1 Per-stage perf invariants

| Stage | Invariant | Anchored to |
|---|---|---|
| S2 schedule / admission | Decode-time MATMUL stays out of Triton compile scope. Any Phase 2 admission-record generalization that would change Triton's default compile-scope op-set membership requires the full 250-token sweep (D.4) before merge, not just a segmentation-dump identity check. | B.6b: +9.5% cost measured when this was tried (N108) |
| codegen-compile-cache / link | **A cache-cold Triton compile must succeed and be attributed.** Point `nd4j.environment.tritonCacheDir` at an empty directory, compile one ELEMENTWISE and one reduction segment, and assert that `DspPlanAssertions.getSegmentCompiledBackend` returns `"Triton GPU"` and that new `ttir_<hash>.ptx` files were written. This is the behavioural check. The symbol check is secondary: `nm -C libnd4jcuda.so` must show exactly **one** definition of `IsIsolatedFromAbove…resolveTypeID()::id`. The earlier rule ("must be `u`, never `b`") is wrong for the current build: the 2026-10-11 library is `b`/`b` with one copy, and Triton still compiles fresh kernels (B.14). A split identity needs two addresses, which a single-copy check catches whatever the binding letter. | B.13, B.14 |
| R2 capture/replay | `argTableGeneration`-vs-`capturedArgGeneration` stability (the fast path formerly called `argTableStable`) hit-rate must not regress silently. Expose it as a DSP_DIAG GRAPH_REPLAY counter (e.g. `ARG_TABLE_STABLE_HITS` / `ARG_TABLE_REFRESH_COUNT` per step) so Phase 5's `BindingTable` consolidation cannot quietly drop the fast path for any backend that currently has it. | A.2 |
| host-per-replay-work | `gapExec` as a fraction of total step time must be tracked as its own first-class regression-gate metric, not inferred from aggregate tok/s. Two runs can show identical tok/s with a different `gapExec`/`mergedLaunch` split, masking a regression in one offset by an improvement in the other — exactly the blind spot B.9's first-ever direct measurement exposed. | B.9 |
| sync/stream-ordering | No new unconditional `cudaStreamSynchronize` call site is added beyond the ~309 already inventoried behind `DebugHelper::checkErrorCode` (capture-skip only). This should be a grep-countable CI check, not a code-review-only rule. | B.6c; `dsp-perf-gap-audit-jul2026` memory file |
| memory-allocation / codegen-compile-cache | The guard-set/cache key (Phase 1's I10) must be a strict superset of the current FNV1a inputs (`numWarps`, `numStages`, `numCTAs`, `maxNreg`, `fpFusion`, `disableLineInfo`, TTIR text, target arch — A.6) and must never again include a plan-lifetime-specific term (`startSlot`/`endSlot`/`segmentShapeKey`) in the *disk* tier, since that was already tried and reverted for causing 100% cross-plan-lifetime misses. | A.6 |

#### D.2 Diagnostics and counters to add

None of the above requires a new DSP_DIAG category (ADR-0135's own Non-goals
already forbid that) — all five fit inside existing COMPILE, JIT, GRAPH_REPLAY
and BACKEND categories as new counters or a stage tag, consistent with how
Phase 1's guard-key disagreement counters are already planned (ADR-0135 I10).

#### D.3 Preventing a repeat of B.13's false-positive gate

B.13's single most expensive lesson was that a benchmark or correctness gate
passing at >90% match proves nothing if Triton silently never compiled.
`DspPlanAssertions.getSegmentCompiledBackend(sd, segmentIndex)`
(A.9) already exists and returns the literal string `"Triton GPU"` when a
segment actually compiled through Triton. **Every benchmark run claimed as
Triton evidence (TRITON or OPTIMAL config) must assert this for at least one
representative segment, in addition to the throughput number.** This is a
one-line addition to existing test infrastructure, not new code.

#### D.4 Benchmark gate per phase

`run-benchmark.sh --tokens 250`, SLOT_BY_SLOT / OPTIMAL / TRITON / CUDA_GRAPHS,
with GPU clocks pinned per B.12's hard-won lesson (persistence mode on,
`nvidia-smi -i <n> -lgc 2100,3105`, performance governor — unpinned numbers
are DVFS noise, not signal, confirmed by a byte-identical A/B repeat once
pinned). Thresholds, anchored to root-caused numbers only:

> **Superseded for OPTIMAL/TRITON by F.10 (2026-11-12):** the baseline is
> ~100+ tok/s, from before the KernelSpec consolidation. The 64-65 band
> below was measured on already-regressed code and is not a target.

- **SLOT_BY_SLOT reference: ≈39.25 tok/s** (post WS-N4 trims, commit
  `6c182b3c22`) — not the stale "historical, different era, ~58" number some
  memory files still cite for a different graph shape.
- **OPTIMAL/TRITON: 64.14-65.39 tok/s is the last root-caused clean band**
  (B.8/B.11). The gate's current assertion of 55.00 tok/s (seen failing in
  all four live logs at 42-44 tok/s, B.17) is already below this band; once
  B.17 is fixed, the gate threshold should be restored to the 64-65 band, not
  left at the lowered value.
- **The 86.91 tok/s "peak" (commit `52ad5cf5d5`) must not be used as a gate
  threshold until the nm/STB_GNU_UNIQUE check (D.1) is run against that
  commit's build artifact**, or an equivalent after-the-fact check, given
  B.13's proof that a >90%-match "green" number can mean Triton never ran.
- **CUDA_GRAPHS has no clean dated baseline anywhere in the evidence
  gathered.** This is a gap in the historical record, not a finding — the
  benchmark gate should establish one rather than assume parity with OPTIMAL.

Each phase in Section E that touches execution runs this sweep plus the
existing AGENTS.md DSP regression gate (CUDA milestone 2026-10-12: 1358 tests, 0 failures, plus the five staging-fault runs) plus
`VulkanKernelEmitterStrictReplayTest`, exactly as ADR-0135's own "Phases and
gates" section already requires — this document adds the clock-pinning
requirement and the threshold corrections, it does not replace the gate.

#### D.5 Byte-identical TTIR/PTX check for migration

ADR-0135's Phase 3 already states the bar: "A Triton hand case is replaced
only when the generated TTIR is byte-identical, or when exact parity plus the
250-token sweep shows no change." Operationalized: the disk-cache pipeline
already produces the diffable artifact (the TTIR text hashed into the cache
key, A.6) — dump it pre/post migration for a fixed op+shape+config corpus and
diff byte-for-byte. **One correction to how this rule could be misapplied:**
for the specific ops already proven to have had wrong-math hand emitters
(`reduce_logsumexp`, `reduce_variance`, `stdev` — A.8/B.16's pattern), the
parity oracle for "byte-identical" must be the *fixed* TTIR, not the
pre-fix one — a generic-skeleton migration that reproduces a known-wrong
hand case byte-for-byte would pass this check while reintroducing a closed
bug.

#### D.6 Regression-isolation protocol given the auto-commit history

**Step 0, always:** re-measure on the current tree with clocks pinned
(`run-benchmark.sh --tokens 250 --config OPTIMAL --op-timing`, tee'd to
`/tmp`). B.17 was measured on a tree three days and several Phase 0 fixes
older than the current one. A regression that does not reproduce on the
current tree is not bisected.

Git bisection over this branch's tail is not useful, because the recent
commits are all "Auto-commit: update project state". The protocol that has
already worked in this codebase
(B.10/B.11's own methodology): diff a fresh `--op-timing` 250-token CSV
against the committed reference OPTIMAL CSV at the last known-good commit,
`git show 1199fded8e:platform-tests/op-timing/OPTIMAL.csv`.
`SMOLDOC_IDEAL.csv` is the wrong reference for an OPTIMAL run. Op-timing only
records *live* (non-captured) executions, so a new-vs-zero op-count delta
directly exposes a newly-decaptured or newly-live-gap op without needing
commit-by-commit bisection at all. This diff was run on 2026-10-11 (see F.6).
It rules out decapture: call counts match the baseline. A diff like this
cannot see time spent inside composite replay. Replay-path regressions need
`--diag-replay --diag-stream --diag-json` on the same run, comparing
segments, captured, replays and gapExec ms per step. Git bisection is the last resort, used only if
the op-timing diff is inconclusive. It starts from the last known-good DSP
milestone commit, not a scan of the auto-commit tail. It runs only in a
separate `git worktree`, never in the main working tree: the main tree
carries large uncommitted work, and AGENTS.md bans `git checkout <file>`,
`git stash`, `git reset --hard` and `git clean` there. A fresh worktree per
bisection step also avoids the contamination a previous bisection hit, where
gitignored generated headers from one commit's build leaked into the next
commit's compile. Each step needs the standard native build plus bindings in
that worktree, and the builds are serialized with every other libnd4j build
on the machine.

Milestone anchors (from `test_milestone`): `6cc6a845` (2026-10-10, the
start of the Phase 0 CUDA D7/D8 work); `ff5f6c43` and `a8ffa1de`
(2026-10-11, the transient 22/24 `DspDynamicOutputSizeTest` result, i.e.
B.18); `b7d9b235` (the matching CPU record of B.18); `01703499` and
`19682a96` (the B.18 fix, CUDA 24/0/0/0 and CPU 24/0/0/12). Every one of
these sits on commit `d505b1d` with an uncommitted tree. They record test
state, not a checkout-able tree, so none of them can serve as a bisection
endpoint. Note for future bisection on this branch: `test_milestone action=list`
only reliably filters on its `module` field (an exact substring) — `tags`,
`test_name`, `notes`, `path`, and `commit` are accepted parameters that have
no filtering effect in the current tool build — and `diff_index` for this
project surfaces only `MEMORY.md`/ADR snapshots, not source-file diffs. Use
`transcript_search` on an exact process ID or milestone ID (e.g. `proc-150`,
`ff5f6c43`) rather than a paraphrased symptom description — paraphrase
queries returned zero matches against transcripts that were confirmed, by ID
search, to contain the exact relevant content.

**Addendum 2026-10-11:** a proposal to raise the D.6/D.4 gate target from the
64-65 band to 70-82 tok/s was checked against primary sources and rejected;
see F.7. The thresholds stated earlier in this section (64.14-65.39 as the
last root-caused *and* correctness-verified band) stand unchanged.

### E. Triton migration plan across ADR-0135 Phases 1-7

| Phase | What changes for Triton | What stays frozen | Exit criteria (adds to ADR-0135's own gates) |
|---|---|---|---|
| 1 (Contracts, observe-only) | A new guard-set key computed *alongside* the existing key (I10), with a disagreement counter. Pure instrumentation. | `TritonIRBuilder` emission, `TritonTargetDispatch` dispatch, the disk cache, the generation-counter stability tracking, `AttentionContract`. No behavior change, matching ADR-0135's own Phase 1 rule. | The new guard-set key's disagreement counter must be exactly 0 across the qwen/gemma/lfm2-extract corpus before Phase 2 starts — any disagreement here means the generalized key already diverges from the proven one, and that risk compounds once the key becomes load-bearing. |
| 2 (Admission) | `canResolveSegment` for Triton expression ops starts consuming generated capability records. | Default compile-scope op-set membership (D.1/C.7) — unification of the capability-record *format* must not, as a side effect, widen which ops Triton is willing to compile for decode. | ADR-0135's own segmentation-dump-identity gate, plus the 250-token sweep (D.4) on TRITON/OPTIMAL — the ADR's current Phase 2 gate checks structure, not throughput. |
| 3 (Elementwise skeletons) | Triton goes last, one op at a time, per ADR-0135's own stated order (Vulkan → CPU-MLIR/MLIREngine → NVRTC/PTX → Triton). | Hand-written cases keep shadowing the generated ones until parity is proven (ADR-0135's own rule). | D.5's byte-identical-or-parity-plus-sweep bar, with the fixed-not-original-TTIR correction from D.5 applied to every op known to have had a wrong-math hand case. |
| 4 (Reductions) | Triton gets an ordered-tree schedule with explicit `AccT`. | The two already-fixed reduction test suites (`TritonOrderedReductionCorrectnessTest` + `TritonCompactReductionTest`, 17 tests; the newer ordered-reduction extension, 14/14) must be subsumed, not duplicated, by the generalized spec-triple migration. | Both suites stay green with the **same pass count** through the migration — "a reduction test suite passes" is not sufficient; it must be these specific suites at their current counts. |
| 5 (R1/R2 consolidation) | A shared `BindingTable` and shared replay-class code, extracted *from* Triton's implementation and adopted by other backends, per ADR-0135's own text. | **No Triton-side behavior change.** ADR-0135 says "extracted into the shared component, not rewritten" — this phase changes other backends, not Triton. | All six Section C preservation-contract invariants (C.1-C.6) must have a named, standing regression test before merge — not the ad hoc `test47`-style repro that originally caught B.3. Concretely: extend `BufferPointerSnapshot`'s 12 invariants (A.3) with a 13th — "no op is captured inside a replay range without a registered per-replay refresh mechanism" — checked on every capture, closing the exact gap that let B.3, B.5c and B.6c each happen independently. This is ADR-0135's own designated "riskiest phase"; this document adds the specific missing test, not a new risk. |
| 6 (`ArtifactStore` and AOT) | Triton's disk cache becomes one of the unified tiers; its key format generalizes into the SDZ `sdx-cache` manifest. | Cache *content*/correctness semantics — the generalized key must be a strict superset of A.6's current dimensions (D.1's last row). | Must not regress the measured ~2 tok/s cold-cache cost documented in the Triton perf-benchmarks memory file ("fresh Triton cache gives ~2 tok/s boost," implying a cold cache costs that much) — track this explicitly as a before/after number in the Phase 6 gate, not just correctness. |
| 7 (Runtime scalars / library-graph interpreters) | Triton kernel args move partially from baked to runtime-scalar, with the ADR-0115 ABI bump — the one phase where Triton's *own* behavior legitimately changes. | n/a — this phase is explicitly where freezing stops applying to Triton. | D.5's byte-identical-TTIR half of the migration bar **does not apply** here by construction (the TTIR legitimately changes shape to carry runtime args) — fall back entirely to "exact parity plus the 250-token sweep," and re-run the INT8-V2 (B.15) and `AttentionContract` (B.16) regression suites in full, since both are dtype/layout-sensitive in ways a runtime-scalar ABI change could disturb that a generic parity sweep might not catch. |

**Rollback rule, every phase:** a `git revert` of the phase's merge commit,
never a fallback path. This is not a new rule — it is ADR-0135's own
Non-goals ("No new fallback paths") and Decision 2 (retiring the word
"fallback" from ADR-0061/0085/0088/0103/0117's text in favor of "declared
native gap, audited as `isNativeHandled`"), restated here specifically for
Triton: if any phase's benchmark gate fails, the only two options are a
same-phase forward fix or a full revert to the prior phase's tree. There is
no third option of merging the phase with its new code path gated behind a
flag that defaults to the old behavior "for now."

---

## F. Open Triton correctness risks

Evidence-backed only; no speculation dressed as fact. Each item states what
is confirmed versus what remains unverified, and a concrete proposed test.

### F.1 ADR-0117 vs. ADR-0135 Phase 0 #11: HIP graph replay under ZLUDA+AMD — RESOLVED from git history

**Resolution (2026-10-11, `git log -S ZLUDA_TARGET_AMD`):** both ADRs were
right at different times. The widened gate ADR-0117's addendum describes was
real; it came in with snapshot commit `2824552d95` (2026-07-18). Commit
`09350f3175` (2026-08-04, "Isolate ROCm headers from ZLUDA CUDA builds")
then narrowed it back to `SD_HIP` alone. At HEAD, before Phase 0 #11, all
six `graph/hip/*` files are wrapped in `#if defined(SD_HIP)`. The catalog
include and `catalog.push_back(&HipGraphBackend::getInstance())`
(`NativeDynamicShapePlan_segments.cpp:90-92, 976-978` at HEAD) are
`SD_HIP`-only too. Nothing defines `SD_HIP`, so the scaffold had been dead
on every ZLUDA build for two months when Phase 0 #11 removed it. The
removal is correct. ADR-0117's addendum is stale from 2026-08-04 and should
carry a status note saying so. The original analysis is kept below for the
record.

**Original analysis:** ADR-0117's addendum (same day, Jul 2026, lines 53-82) states
`ModeContract.h` case 9 and six `graph/hip/*` files were gated on `SD_HIP ||
ZLUDA_TARGET_AMD || HAVE_MIOPEN`, and that `HipGraphBackend`'s per-island
`hipGraph_t` capture via `IslandCapturePolicy::forRocm()` was wired into
`getGpuGraphBackend()` under a new `GEM_HIP_GRAPHS` branch, exploiting the
fact that ZLUDA streams are `hipStream_t` underneath. ADR-0135 Phase 0 #11
(lines 719, 743) states the opposite outcome for the same subsystem: "The six
`graph/hip` sources and every `SD_HIP` branch were removed... Dead today,
since `SD_HIP` is never defined," citing only `hip/HipGraphBackend.cpp:
250-259, 344-361`. **The removal's own justification addresses only the
original `SD_HIP` gate — it does not address, confirm, or deny the widened
`ZLUDA_TARGET_AMD`/`HAVE_MIOPEN` gates ADR-0117 claims to have added to the
same files.** This is a genuine, unresolved contradiction between two ADRs
about the same code, not a stale-vs-current reading of one.

This is distinct from, and must not be confused with, Triton's own AMD
kernel *compilation* path: the current-code ledger independently confirms
`TritonHipDispatch.h:14-15` gates Triton's AMD codegen admission on exactly
`ZLUDA_TARGET_AMD || HAVE_MIOPEN`, in a different file, and that gate is
**live and unaffected** by Phase 0 #11's removal. What is in dispute is only
the `graph/hip/HipGraphBackend` CUDA-graph-*replay* scaffold, a layer above
Triton's own kernel compile/launch.

**Proposed test/action:** before Phase 0 #11's removal is treated as settled,
search the pre-removal tree history for `ZLUDA_TARGET_AMD` and `HAVE_MIOPEN`
inside `ModeContract.h` case 9 and the six `graph/hip/*` files. If either
symbol guarded live code at any point, the "dead since `SD_HIP` is never
defined" justification was incomplete, and the item should be re-opened and
re-evaluated under a real or emulated ZLUDA+AMD build rather than left closed
on a partial justification. See Section G.2 for the exact proposed ADR-0135
edit.

### F.2 Libdevice (`__nv_*`) linking gap for AMD/Intel — confirmed present, not merely reported

**Confirmed, current tree, 2026-10-11:** `TritonIRBuilder_emitters.cpp`
hardcodes `__nv_*` symbol names unconditionally at numerous sites (lines 77,
105, 123, 138, 153, 169, 187, 227-232, 583, 590, 794, 800, 832, 1199, 1229,
1247, 1263 — exp/log/pow/cos/sin/fmul_rn/fmaf_rn/fmod/expm1/log1p/erf/erfc/
round/fadd_rn). A search for `AMD|Intel|ocml|ockl|SPIRV|spirv` in this file
returns zero matches — there is no target-conditional branch anywhere in the
emitter layer. `TritonTargetDispatch.cpp`'s libdevice link step (lines
1351-1405) only runs `if (target == TritonGpuTarget::NVIDIA)`; the comment at
1401-1404 itself warns that skipping it leaves symbols like `__nv_sqrtf`
unresolved. No AMD-side (`ocml`/`ockl`/ROCm device-libs) or Intel-side
(SPIR-V `OpenCL.std` builtins) equivalent linking path exists anywhere in the
Triton backend tree. This is a **compile/link-time failure**, not a
performance gap: any Triton kernel on AMD or Intel that reaches a
transcendental math emitter will fail to link.

**Proposed test:** a CUDA-free, cross-compile-only CI job that builds a
Triton kernel containing one transcendental op (e.g. `exp`) targeting
`TritonGpuTarget::AMD` and asserts the link step either succeeds or declines
the segment with a clear reason — today it does neither; it produces an
unresolved-symbol failure deep inside LLVM.

### F.3 Attention dtype coverage is a closed list, and the next new quantized dtype will repeat B.15 unless added to it

**Confirmed:** `TritonIRBuilder_kernels.cpp:1300`'s flash-attention kernel is
f32-only by construction, with no internal dtype check of its own — it relies
entirely on `AttentionContract`'s explicit rejection list (A.7) to keep
non-f32 data from ever reaching it. That list is enumerated by hand for the
dtypes known about as of 2026-09-28 (INT8 KV/scale caches, per B.15's fix).
AGENTS.md documents `nd4j.optimizer.weightDtype` as already supporting
`fp8`, `fp8_e5m2`, and `int4` in addition to the already-covered `int8`.
**Unverified:** whether `AttentionContract`'s rejection list has been
extended to cover `fp8`/`fp8_e5m2`/`int4` KV caches, or whether a new
quantized-KV dtype silently repeats B.15's exact bug (f32 kernel reads
quantized bytes as float) the next time one is wired into a KV cache.

**Proposed test:** a parametrized test that sweeps every `weightDtype` value
from `Environment`/`ND4JSystemProperties` through a KV-cache attention plan
build and asserts either explicit `AttentionContract` rejection (routing to
native) or explicit, tested Triton support — no silent third option.

### F.4 The systematic per-op audit that found the wrong-math reductions (A.8) has not been applied to the rest of the ~105-op table

**Confirmed:** the `reduce_logsumexp`/`reduce_variance`/`stdev` wrong-math
bugs (A.8) and the `argmax`/`argmin` throwing-despite-table-listed bugs were
all found by one deliberate, dated, per-op audit (B.16's era) comparing
Triton's actual emitter output against native for every table-listed op —
not by the standing test suite, which never exercised them because they are
latent under the default decode compile scope (ELEMENTWISE+IDENTITY only).
The same audit separately found `conv2d_bp`/`deconv2d(+bp)` table-listed with
no emitter, silently falling back to native — a different-shaped but
same-root gap (table says "supported," code says otherwise) that was logged
but not closed, since it is a silent-correct-fallback rather than a
wrong-answer bug. **Unverified:** whether any other table-listed op, outside
reductions and the two conv ops named, has a similar table/emitter mismatch.

**Proposed test:** extend `TritonOrderedReductionCorrectnessTest`'s pattern —
compare actual emitter output against native, not mere table presence — to
every op in `buildOpTable` systematically, not per-category ad hoc, as a
standing regression suite rather than a one-time audit.

### F.5 `IsIsolatedFromAbove`/TypeID is a structurally fragile, currently-unmonitored single point of total failure

**Confirmed:** two independent incidents (B.13, B.14), eight days apart, via
two unrelated mechanisms, with the identical symptom: silent 100% Triton
compile failure, invisible because the fallback trivially matches the
reference. B.14's designed fix never landed: it is not in the current tree
(B.14 row). The current library still has the local (`b`) binding the
June note called broken, yet Triton compiled 321 fresh kernels in the 48
hours before 2026-10-11. So the June diagnosis named a necessary-looking
symptom, not the sufficient condition. The likely sufficient condition is
two live addresses for the TypeID, but that has not been demonstrated. The
mechanism itself, cross-TU/cross-library symbol identity, stays fragile
under any build, link or dependency-version change.

Whether a compile failure is still swallowed silently is **unverified for
the current tree.** ADR-0110 and ADR-0135 forbid silent fallback, but no
test has injected a Triton compile failure since those rules landed.

**Proposed test:** the cache-cold compile smoke test in D.1, run after every
CUDA build. Add an injected-compile-failure test asserting the segment fails
closed with a COMPILE/JIT diagnostic, not a silent native result.

### F.6 The 42-44 tok/s SmolDocling shortfall (B.17) has no identified root cause

**Confirmed:** four OPTIMAL/SMOLDOC_IDEAL runs on the batch53 tree
(2026-10-07) measured 42.12-44.14 lateSteady tok/s with `effective=TRITON`
and a clean cache preload. That is below the 55.00 gate and well below the
64-65 band of B.11.

**Ruled out:** B.18. A first draft of this section proposed B.18's
`buildSegments` change as the likely shared cause. The timestamps exclude
it: the B.17 logs predate that change by three days, and B.18 was fixed on
2026-10-11 (milestone `01703499`).

**Op-timing diff (2026-10-11, read-only investigation):** the batch53
OPTIMAL CSV was diffed against `1199fded8e:platform-tests/op-timing/OPTIMAL.csv`.

| Op | Calls (both) | Baseline µs/call | batch53 µs/call |
|---|---|---|---|
| `matmul` | 6160 | 90.8 | 111.1 (+22%) |
| `onnx_multi_head_attention` | 2031 | 82.7 | 30.6 |

Together these two ops account for about +2.6% of live time, far too
little for a 64→43 tok/s drop. The `autoregressive_decode` TotalMs column
is not a usable comparison.

| Hypothesis | Status | Evidence |
|---|---|---|
| H1: new decapture | Ruled out | Live op call counts are identical to the baseline. |
| H2: regression inside composite replay (gapExec, segment fragmentation) | **Top candidate** | Op-timing instruments only live `DeclarableOp::execute` dispatch, so it cannot see this. Composite replay time is dominated by gapExec. |
| H3: about 120 unfrozen matmul gap slots | Pre-existing (B.8) | `maxCapturableGapSlots = 32` (`DspConfig.h:56`), checked in `isGapRangeCaptureSafe`. It existed at the 64 tok/s baseline, so it cannot cause the drop alone. |
| H4: EMULATED_REPLAY substitution | Ruled out | `DspSegmentLifecycle.h:355-369` |
| H5: committed regression | **Not yet run** | `1199fded8e..HEAD` (`d505b1d997`, 2026-10-01) is 924 commits (`git rev-list --count`) — a bisectable, committed range. Only the post-HEAD delta (HEAD to the batch53 tree, 2026-10-07) is uncommitted and unrecoverable. Bisection over the 924 commits is ~10 steps, one CUDA build each; last resort, after the pinned-clock diag run, and only in a separate worktree per D.6. |

The B.17 logs carry no clock evidence. Unpinned DVFS explains about 4-5
tok/s of the roughly 22 tok/s gap (B.12), so the remainder is real.

**Not yet measured:** whether the shortfall survives on the current Phase 0
tree. Since the batch53 runs, that tree has received the D7 fixes, the
frozen-constant/dynamic-shape taint closure, the DataBuffer primary-pending
work and the empty-reduce fixes. The re-measure runs on the GPU lane after
the Phase 0 CUDA gate. It must pin clocks
(`~/.kompile/pin-clocks.sh set`, then verify with `nvidia-smi
--query-gpu=index,clocks.sm,pstate,persistence_mode`) and use
`--op-timing --diag-replay --diag-stream --diag-json` so H2 is observable.
B.17 stays open until that run exists. If lateSteady is still below 64, the
lead is the gapExec time and segment count per step from `--diag-replay`.

**Update 2026-10-11 (Perf #26 code-diff pass, read-only) — corrected:** the
code-diff pass below is **excluded as a B.17 root cause by the same temporal
argument this section already applies to B.18.** The row-28 legacy-op
resolution change (`NativeDynamicShapePlan.cpp:2323-2403`,
`NativePlanCompiler.cpp:539-556`, `LegacyOpTypeCodes.h:94-99`) is a Phase 0
fix made during the current session — confirmed by file mtime, all three
files at 2026-10-11 20:21, four days after the B.17 batch53 runs
(2026-10-07 20:45-21:47) and after ADR-0135 existed. It cannot have produced
the matmul 90.8→111.1 / `onnx_multi_head_attention` 82.7→30.6 op-timing
delta measured on 2026-10-07. It is kept below only as an **unmeasured,
verify-on-the-pinned-run item**: it may introduce a *new*, separate
regression on the current tree once the GPU lane re-measures, specifically
if any `matmul`/`mmul` slot is now tagged legacy and routed off the
dedicated `MatMul` declarable. It is not evidence about B.17 itself. Two
concrete, currently **uncommitted** changes share one root in the legacy-op
resolution path used by both plan-build entry points:

- `NativeDynamicShapePlan.cpp:2323-2403` (`fromSerializedPlan`, disk-cache-loaded
  plans) and `NativePlanCompiler.cpp:539-556` (fresh-compiled plans) are both
  absent from `HEAD` entirely — confirmed via `git show HEAD:<path>` lacking
  `legacyOpIdentityHash`, and `git diff HEAD` showing the full before/after.
  **Before:** a legacy-classified slot (`legacy.legacyOpType>0 &&
  legacyOpNum>=0`) tried `OpRegistrator::getInstance().getOperation(opName)`
  by name first, falling back to a raw `Legacy*Op` wrapper only on no match or
  a synonym clash (registered name differs from the requested name, e.g.
  `dot`→`matmul` via `DECLARE_SYN`). **After:** every legacy-classified slot
  unconditionally builds the raw `Legacy*Op` wrapper and never attempts name
  resolution, even for an exact, non-clashing match, then stamps a new FNV-1a
  hash (`LegacyOpTypeCodes.h:94-99`, `legacyOpIdentityHash`) onto that
  wrapper's descriptor.
- The comment at `NativeDynamicShapePlan.cpp:2323-2327` names the exact case
  affected: `DECLARE_SYN(dot, matmul)` — `matmul` slots the Java compiler also
  tags with legacy `reduce3`/`dot` family metadata. The new code forces these
  onto a generic `LegacyReduce3Op` wrapper instead of the dedicated `MatMul`
  declarable regardless of whether the name would have resolved cleanly. A
  generic legacy wrapper plausibly carries different (or absent)
  `addTraits()` classification and therefore different capture-admission/
  gap-fragmentation behavior than the dedicated declarable — consistent with
  this section's matmul 90.8→111.1µs/call slowdown, and, via a shifted gap
  boundary around the adjacent attention op, the paired
  `onnx_multi_head_attention` 82.7→30.6µs/call speedup (one op slower, one
  faster, flat combined total: the signature of redistributed boundary cost,
  not two independent kernel regressions).
- Same code region a parallel investigation ("Agent B") is chasing for a
  SLOT_BY_SLOT correctness bug — coordinate any fix with that work rather
  than duplicating it. The whole `libnd4j/include/graph/gpu/` Triton/NVRTC
  tree is also currently uncommitted and dirty (`NvrtcKernelCache.cu`/
  `NvrtcKernelBuilder.cu` deleted; `JitGraphBackendCommon.cu`,
  `NvrtcGraphBackend.cu`, every `TritonGraphBackend_*`/`TritonIRBuilder_*`
  file, and `OpCategoryTable.h` modified) — a second, broader-scope H2
  candidate not yet narrowed to specific lines.
- `isGapRangeCaptureSafe`/`maxCapturableGapSlots` are unchanged in substance
  since baseline (same `gapSize > 32` check; `DspConfig.h:56` still defaults
  to 32; only the accessor changed, to
  `Environment::getInstance().dspMaxCapturableGapSlots()`). This check is a
  bystander whose *inputs* — the trait classification of the slots it
  evaluates — may have shifted via the legacy-resolution change above.
- **Confirming diagnostic:** enable `DSP_DIAG COMPILE` at full level on the
  pinned-clock OPTIMAL run and grep for `"created legacy op type=%d num=%d
  for '%s'"` (the existing `sd_debug` at `NativeDynamicShapePlan.cpp:2400-2401`)
  with `opName=matmul` — a hit confirms the dedicated `MatMul` declarable is
  bypassed for decode-path matmuls. Compare `--diag-json`'s `SEGMENT`
  gap-admission counts against the "120 unfrozen matmul slots" signature
  already in all 4 B.17 logs to see whether this changed the fragmentation
  pattern.
- **Root-fix design (not implemented):** restore name-first resolution for an
  exact, non-clashing match; fall through to the legacy wrapper only for the
  genuine synonym-clash case the comment describes, or when no declarable is
  registered at all. This is one change, not two — the correctness fix Agent
  B needs and this throughput lead are the same lines.
- **Commit attribution:** none of this is in the 924 commits between
  `1199fded8e` and `HEAD` (`d505b1d997`, 2026-10-01) — confirmed via `git
  show HEAD:<path>` lacking the changed symbols. It is working-tree-only;
  there is no commit range to bisect. `git diff HEAD` on the three files
  named above is the complete, exact diff.

**Update 2026-10-12 — root causes identified and fixed (unpinned clocks,
directional until the D.6 pinned run):** the shortfall had two independent
roots. Both are correctness fixes that over-corrected, and both sit outside
what the op-timing diff above can observe.

1. **Triton libdevice calls were never inlined (`1199fded8e`, 2026-09-23).**
   "Replicate native rmsnorm reduction bit-exactly in Triton emitter" changed
   `rms_norm` from `tt.reduce` to a per-element `__nv_fmaf_rn`/`__nv_fmul_rn`
   fold, so it would match the native kernel bit for bit (MTP draft parity).
   `TritonTargetDispatch` links libdevice but never ran an inliner, and no
   commit has ever added one. So every `__nv_*` call stayed a real `.func`
   call: about 1281 calls per thread, 4520 B of stack spill, and roughly
   170 µs per norm instead of about 13 µs. With 61 norms per step that is
   about 10.4 ms per step.
   - **Fix:** run AlwaysInliner + GlobalDCE after the libdevice link. The
     traced 20-token step time went from 22.18 ms to 12.58 ms, and output
     tokens are unchanged.
   - **Why op-timing missed it:** op-timing instruments only
     `DeclarableOp::execute`, so time spent inside a Triton graph group never
     reaches the CSV. That is why H1–H4 found nothing.
2. **Per-step migration boundary in the frozen fast path (`bbe4e7bb45`).**
   That commit added `platformMigrateSegmentInputs` to
   `platformTryFrozenFastPath` on every step, for writable-state replica
   refresh and write-back. The SmolDocling decode plan is a single segment,
   so the boundary visits all ~1390 inputs each step. Each input cost two
   things:
   - a producer walk over every slot, which made the boundary quadratic in
     plan size;
   - 3 `cudaGetDevice` + 2 `cudaSetDevice` calls, even when the input
     already lives on the segment's device.

   **Fix:** a per-call output→producer index, rebuilt after a capacity
   shift. The device switch now happens only when an input actually
   migrates; `platformResidency` is device-independent on both CUDA and
   Vulkan. The non-peer multi-GPU migration path is unchanged.

| Run (250-token OPTIMAL, untraced, clocks unpinned) | lateSteady tok/s | Tokens |
|---|---|---|
| libdevice inlining only (proc-719) | 117.43 | head `[216, 49229, 49204, 49218, …]`, tail `[…, 6877, 286, 1149]` |
| plus migration-boundary fix (proc-722 / proc-724) | 130.37 / 132.87 | identical |

CUPTI-traced runs of the same builds read about 80 tok/s, because tracing
inflates the per-call cost of cheap runtime APIs. Do not compare traced
throughput with the gate.

**Still open:**
- per-input `cudaPointerGetAttributes` in the migration boundary. A
  residency cache keyed on `contentGeneration` has an ABA risk, because
  several special-pointer reassignments do not renew the generation.
- `AffinityManager::currentDeviceId` always calls `cudaGetDevice`; its TLS
  cache has been bypassed since `997e86cb58`.
- the per-argument `specialBuffer()` scan in Triton `preflightAliasBindings`
  (`35eec586d8`).

B.17 closes on the pinned-clock D.6 run.

### F.7 The 70-82 tok/s "milestone" proposed as a gate target is unverified

**Disputed (2026-10-11):** a baseline correction proposed raising the gate
target from the 64-65 band (B.11) to 70-82 tok/s, citing "commit a10b2244"
and a Jun 26 2026 measurement of lateSteady=71.30. Checking primary sources:

- `a10b2244` is not a commit. `git cat-file -t a10b2244` and `git log --all`
  both find nothing; it is a kompile subagent ID from a Jun 26 2026
  investigation session that implemented a Triton flat-modulo broadcast fix
  in `TritonIRBuilder_module.cpp`'s `buildSectionedModule`.
- The 71.30 tok/s figure from that same session is recorded alongside an
  explicit correctness failure: "FINAL_VALIDATE fails (output `User
  Relationships_UserOS... meanwhile ADEAAAA...`)" — a garbage/incoherent
  decode. This is the same invalid-baseline pattern this document already
  identified once, in B.7 (the "68-70" baseline, invalidated by frozen RoPE
  producing a 4-token degenerate loop). A throughput number from a run with
  known-broken output is not a usable target.
- The 69.56-86.91 tok/s band (ADR-0071, "Triton Graph Backend") is a separate,
  older design document's warps/stages tuning table. This document already
  encountered the same peak figure independently (86.91, commit
  `52ad5cf5d5`, B.6) and explicitly marked it **UNVERIFIED pending the D.1
  Triton-actually-compiled check**, per B.13's proven failure mode — a
  >90%-match "green" number can mean Triton silently never compiled at all.
  No record found that this verification was ever completed for
  `52ad5cf5d5` or for ADR-0071's table.
- The oldest commit found with an explicit tok/s figure near this band is
  `298e4ff24b` ("74 tok/s steady-state: document sync overhead and CUDA event
  TODO", 2026-04-05) — six months before this investigation, predating the
  use-after-free fix (`8975a3212d`) and every subsequent perf rewrite in
  `op-timing/OPTIMAL.csv`'s history. Its own message treats 86 as an
  unverified aspirational target ("86% of 86 tok/s target"), not a confirmed
  result.

> **Superseded by F.10 (2026-11-12):** the gate is now the ~100+ tok/s
> pre-KernelSpec baseline. The 2026-10-11 decision below is kept as history.

**Conclusion (user decision, 2026-10-11):** the user has set the gate at
**lateSteady ≥ 70 tok/s (best observed 82)**. That target stands as a
product decision and is not overridden by the evidence above; the evidence
above is kept as a caveat on *how* that number was historically sourced, not
as a veto of the target itself.

- **Gate = lateSteady ≥ 70 tok/s (best 82), per the user.**
- **64.14-65.39 tok/s (B.8/B.11) is the highest figure on record that is
  both root-caused and correctness-verified.** Nothing at or above 70 in
  this codebase's history currently carries that same verification: `a10b2244`
  is an agent ID, not a commit; its 71.30 tok/s run failed
  `FINAL_VALIDATE`; ADR-0071's 69.56-86.91 band and B.6's 86.91 at
  `52ad5cf5d5` are unverified pending the D.1 Triton-compiled check.
- **The pinned-clock D.6 run must clear both bars, not just throughput:**
  lateSteady ≥ 70 *and* `FINAL_VALIDATE`/token-match passing *and* a
  confirmed Triton compile (D.1) for whatever commit produces the number —
  so a new ≥70 reading cannot fall into the B.7 (invalid baseline from
  broken correctness) or B.13 (silent compile failure masked by a
  trivially-matching fallback) trap.

### F.8 Device-block ATTENTION lowering is priced against native fused attention (2026-10-30)

The KernelSpec device-block attention fold (`AttentionStageHooks.h`
`emitDeviceBlockRows`) runs ONE streamed KV walk per feature tile carrying
max, mass and the headDim P@V accumulators together
(`kernel_templates::runStreamedPassSlots` / `foldFinishSlots`), and
normalizes the P@V slots online for every storage type except HALF
(`attentionNormalizeBeforePv`, native's `FlashNormalizeBeforePv`). A masked
key weighs zero in the ONLINE_SOFTMAX step (`onlineSoftmaxPassGraphs`).

- **Feature tiling bound.** `attentionDeviceFeatureTileWidth` divides the
  device's register file (`DeviceProfile::registerFileBytes`, CUDA
  `regsPerBlock * 4` from both the Triton and the NVRTC/PTX profile
  builders) across the fold's lanes; no constant limit. **Open:** Vulkan
  exposes no register-file query, so `registerFileBytes` stays 0 there and
  only the workgroup-memory bound (`sharedMemoryBytes`) can tile D.
- **Split past / current KV buffer.** An ONNX attention row with a past K/V
  cache and a current window (`AttentionContract::dualBuffer`, `pastSeq >= 1`,
  `seqK = pastSeq + curSeq`) runs the same fold over the same `[0, seqK)` key
  positions as a single-buffer row. Native concatenates the two segments into
  one key sequence before its fused kernel, so the block tree's
  thread-strided association belongs to the key position and never to the
  buffer that holds it; `emitDeviceBlockRows` re-addresses each position's K
  and V only (`keyedRead`). The position's segment is
  `attentionKeyFromPastGraph` (`key < pastSeq`, a raw boolean evaluated once
  per position in the INT64 index region, the region and convention of the
  key-exclusion predicate); the element is `attentionCacheWriteSelectGraph`
  over the past cache's element, the current window's element and that
  boolean. Each segment is addressed at an in-range row (the other segment's
  row clamped to its own edge), so the unselected read never leaves its
  buffer. The whole-tensor lane's past gather maps the same segment graph
  (`attention_whole::fromPastGraph` delegates to it), so the predicate has one
  declaration. The admission walk asks the lane for exactly those two graphs
  ("attention past / current key source", "attention past / current pick"):
  Triton, NVRTC, PTX, Vulkan and Level Zero each map `CMP_LT`, `TRUTH` and
  `SELECT` and bind the INT64 position region (the SPIR-V lanes ask the
  device profile's INT64 capability through the central type binding), so
  each serves the row, and a device without 64-bit integers reports that
  capability as the decline. No condition of the program-primitive table
  names the split: `ATTENTION_DUAL_BUFFER`, which required `HOST_CHUNKS`, is
  retired, and the split's coverage facts are the expression facts of those
  two graphs.
- **Pricing.** `GraphBackendCostModel::attentionDeviceBlockBytes` prices
  what is emitted (every key padded to a whole lane chunk, the K row per key
  per walk, the query row per chunk, V once); `attentionNativeDeviceBytes`
  prices native's per-row GQA kernel and its tiled flash kernel (visible
  keys only). The byte model predicts the emitted fold never beats native
  CUDA (it reads every padded key and the query row per chunk). A split key
  sequence is priced as emitted: every K and V element is read from both
  segments (`AttentionTrafficShape::splitKeys` doubles those reads), and
  native's price adds the K and V concatenation it runs ahead of the fused
  kernel.
- **Decision (2026-10-30): the price is measurement, not admission.**
  Triton CUDA attention admission stays exactly as it was for every row
  except the split past / current buffer, which the lane now serves under
  the same device floor, `clearsAttentionDeviceFloor`. The split row's
  lowering is the one the "Split past / current KV buffer" bullet above
  (2026-10-30) states; this decision's date predates it. Using
  the byte model to move attention out of Triton would change Triton's
  default compile-scope op set, which C/S2 forbids without the full
  250-token sweep, and would drop the Triton attention path from default
  configs (lane preservation, configuration optionality). A byte model is a
  prediction, not a measurement. So the price is only recorded
  (`DSP_DIAG(COMPILE) ATTENTION_DEVICE_BLOCK priced:
  emittedBytes nativeBytes`) and `TritonAttentionAuxOutputContractTest`'s
  UNREAD case (attention compiled in Triton) stays as written.
  `attentionDeviceBlockBeatsNative` has no admission caller.
- **Open: measure it.** After the CUDA gate, run the 250-token OPTIMAL and
  TRITON benchmarks with `--op-timing` under the preserved policy. If the
  attention op time in Triton is worse than native, record the numbers here.
  Only then propose an admission change, as its own change with its own
  sweep. The same sweep measures ONNX decode with a growing past: per-token
  compile cost (`pastSeq` is baked into the kernel, in the segment edge, the
  past-row clamp and the `attentionKeyFromPastGraph` constant, so each new
  past length is expected to build a new JIT kernel where this row used to
  run native; `seqK` was already baked for single-buffer rows, so the delta
  is attention compiled per token instead of run native). Unmeasured.

### F.9 `lateSteady` is the settled window, not "steps 60+" (2026-11-12)

The gate in F.7 is a `lateSteady` number, and until this change `lateSteady`
did not exclude warmup reliably. The native decode loop
(`helpers/{cpu,cuda}/autoregressive_decode.*`) averaged a hardcoded
`LATE_STEADY_START = 60` onward, and fell back to the overall rate for a
shorter decode. Compilation and capture happen inside that loop (the plan
auto-seals and compiles during its first `executeSteadyState()`), so any
compile, capture or re-warm at step 60 or later was measured as decode time.
`BenchmarkRunner.effectiveTokPerSec` and `run-benchmark.sh` then fell back to
`steady` (the whole decode loop's wall clock) and to the overall rate.

**Definition now.** A decode step is *settled* when every plan forward it ran
(target, MTP, repair, accepted-prefix rerun, shortened rerun) kept the plan
phase, did not move the compilation seal's `midExecutionCompileCount`, and ran
no segment as `WARMUP`, `CAPTURED` or `FAILED` (the plan's last-execution
segment stats, `PlanExecutionContext::SegmentRun`). Non-capturable
`SLOT_BY_SLOT` and compiled `DIRECT` segments are settled work, so every
execution mode can settle. `lateSteady` is measured only over the steps after
the last unsettled step (`decode::SettledSteps`, `decode_loop.h`). The
`autoregressive_decode` timing output grows to 16 entries: `[10]` first
settled step, `[11]` settled steps, `[12]` unsettled steps, `[13]` unsettled
ms, `[14]` max unsettled step ms, `[15]` settled ms.

**No fallback.** A decode that never settles reports an empty window. The
benchmark config then fails with "the plan never settled", rather than
reporting its wall-clock or overall rate. The SmolDocling stuck-segment state
(30 capturable segments warming up every step) is this case: it produces no
`lateSteady` number at all, instead of a low one. Figures recorded before this
change (B.8/B.11 64.14-65.39, the F.7 band) used the old "steps 60+"
definition. Re-measure them before comparing against the gate.

### F.10 The baseline is ~100+ tok/s, from before KernelSpec (2026-11-12)

**User decision (2026-11-12).** SmolDocling OPTIMAL/TRITON decode ran at
about 100+ tok/s before the KernelSpec work began. At that point Triton had
its own one-off implementation, and Vulkan and the other backends each had
their own, redundant specs. That figure is the baseline. It replaces the
64.14-65.39 band (B.8/B.11, D.4) and the `lateSteady ≥ 70` gate (F.7).

- **Gate = settled-window `lateSteady` (F.9) ≥ ~100 tok/s**, together with
  F.7's other two bars: `FINAL_VALIDATE`/token match passing, and a
  confirmed Triton compile (D.1).
- **A run well below the baseline is a failure, not a measurement.** It is
  not recorded as a result, baseline or comparison point in this ADR,
  memory or milestones. It is root-caused instead. B.5-B.17 and F.6-F.7
  read 39-82 tok/s; all of those were measured on code that had already
  regressed from the baseline, and they stay only as history.
- **The KernelSpec consolidation is the prime regression suspect.** The
  baseline predates it, and the first concrete instance is already found:
  central one-kernel range admission replaced Triton's mixed-range admission
  (admit when at least one op is mappable, run the rest as native ordered
  ranges). With capability partitioning on, that cut a segment before every
  matmul and left attention uncaptured. The decoder plan went from 1
  segment to 696, 30 of them stuck in warmup. Repro, no model:
  `DspBatchedGemmFreezeMergeSegmentTest` and
  `DspDecoderOpStuckSegmentIsolationTest`.
- **Open: anchor the number.** The ~100+ figure comes from the user. No
  commit and no pinned-clock log for it are cited in this ADR yet. Measure
  the last pre-KernelSpec commit with the D.4 sweep (pinned clocks, 250
  tokens, D.1 compile check) and record the commit and number here.

---

## G. Proposed edits to ADR-0135

**Applied to ADR-0135 on 2026-10-11.** Three edits were changed from the
proposals below:

- **G.2** applied as a resolution, not a "Done but unverified" caveat. Git
  history settles the question (§F.1): the ZLUDA gate existed from
  2026-07-18 to 2026-08-04, and the files were `SD_HIP`-only at removal.
- **G.4**'s invariant is enforced at capture admission
  (`isGapRangeCaptureSafe`), not as a 13th `BufferPointerSnapshot` check.
  The snapshot validates pointer drift after capture, so it cannot stop an
  unsafe capture from being admitted.
- **G.3** also fixes the second `.tkcache` mention, in ADR-0135's
  `ArtifactStore` tier list.

The proposals are kept below as the record of what was reviewed.

### G.1 — §10 (R2: replay classes), `ARG_REFRESH` row, line 624

**Current:**
> `ARG_REFRESH` | Triton | Rewrite the pinned arg-table rows
> (`refreshArgTablesForReplay`) | Recapture

**Proposed replacement:**
> `ARG_REFRESH` | Triton | Rewrite the pinned arg-table rows
> (`refreshArgTablesForReplay`); skip the rewrite and the external-input sync
> entirely when the generation counter (`argTableGeneration ==
> capturedArgGeneration`, `NativeDynamicShapePlan.h:1356-1376`) shows nothing
> changed since the last refresh — this replaces the formerly literal
> `argTableStable` boolean, removed per `NativeDynamicShapePlan.h:1521-1522`.
> Phase 5's shared `BindingTable` must enumerate an equivalent,
> backend-declared invalidation-point list per backend rather than assuming
> Triton's own reset topology applies elsewhere. | Recapture

**Why:** the ADR currently cites the mechanism correctly but not the fast
path that makes it cheap, and the fast path's name has changed since
ADR-0061 described it — a reader generalizing this row in Phase 5 without
this note would reasonably look for a boolean that no longer exists.

### G.2 — Phase 0 defect table row #11 (line 719) and status row #11 (line 743); AMD lanes table, "CUDA graph recorder" row (line 1105); Decision 4 (line 1087)

**Current (row 743, status cell):**
> Done | The six `graph/hip` sources and every `SD_HIP` branch were removed.
> `GraphExecutionMode.HIP_GRAPHS`, the C ABI's `SDX_BACKEND_HIP_GRAPHS = 9`
> and `ReplayBackend::HIP` stay as reserved values that fail closed. Triton's
> AMD target (`TritonHipDispatch`, under `ZLUDA_TARGET_AMD`/`HAVE_MIOPEN`)
> stays. The empty `graph/hip/` directory is left for manual removal.

**Proposed replacement:**
> Done, but unverified against ADR-0117's addendum (same-day, Jul 2026),
> which claims `ModeContract.h` case 9 and the same six `graph/hip/*` files
> were gated on `SD_HIP || ZLUDA_TARGET_AMD || HAVE_MIOPEN`, not `SD_HIP`
> alone, and that `HipGraphBackend`'s per-island capture was wired into a new
> `GEM_HIP_GRAPHS` branch of `getGpuGraphBackend()`. This row's dead-code
> justification addresses only the original `SD_HIP` gate
> (`hip/HipGraphBackend.cpp:250-259, 344-361`) and does not confirm or deny
> whether the widened gate ADR-0117 describes was present at removal time.
> Before this removal is treated as settled, confirm from version history
> whether `ZLUDA_TARGET_AMD`/`HAVE_MIOPEN` ever guarded live code in these
> six files; if so, re-open this item and re-evaluate under a ZLUDA+AMD
> build or CI config rather than relying on the NVIDIA-only dead-code
> reading. Triton's own AMD codegen admission (`TritonHipDispatch.h:14-15`,
> gated identically on `ZLUDA_TARGET_AMD || HAVE_MIOPEN`) is a separate,
> live, unaffected mechanism — do not conflate the two when resolving this
> row. See ADR-0136 §F.1.

**Current (AMD lanes table, line 1105, "CUDA graph recorder" row, "ZLUDA-AMD"
cell):**
> **Not available.** The replay handle exists; the recorder is compiled out.

**Proposed replacement:**
> **Not available for the standard CUDA-graph recorder**
> (`GraphReplayFactory.cpp:159-165`; ADR-0102). ADR-0117's addendum (same-day,
> Jul 2026, unverified on AMD hardware) separately claims a HIP-native graph
> path (`HipGraphBackend`, per-island `hipGraph_t` capture via
> `IslandCapturePolicy::forRocm()`) was wired in under `GEM_HIP_GRAPHS`,
> exploiting the fact that ZLUDA streams are `hipStream_t` underneath. Phase
> 0 #11 above prunes that same scaffold as dead. These two claims about the
> same code must be reconciled before either is treated as authoritative —
> see ADR-0136 §F.1.

**Why:** as written, a reader of ADR-0135 alone has no way to know ADR-0117
made a contradictory claim about the exact same files; both ADRs currently
read as settled on opposite outcomes.

### G.3 — §11 backend table (line 645), Triton row, "Artifact tiers" cell

**Current:**
> Memory LRU, `ttir_*`, `.tkcache`

**Proposed replacement:**
> Memory LRU; disk, keyed by FNV1a-64 over a version tag, native `buildInfo`,
> `numWarps`/`numStages`/`numCTAs`/`maxNreg`/`fpFusion`/`disableLineInfo`,
> the full TTIR text, and the target-arch string — deliberately excluding
> `startSlot`/`endSlot`/`segmentShapeKey`, which previously caused 100%
> cross-plan-lifetime cache misses (`TritonGraphBackend_cache.cpp:112-159`).
> File names are `ttir_<hash>.ptx` and `ttir_<hash>.meta`
> (`TritonGraphBackend_cache.cpp:161-173, 249-264`) — there is no `.tkcache`
> file anywhere in the current tree.

**Why:** `.tkcache` does not exist in the codebase; this cell is factually
incorrect as written, independent of any design question.

### G.4 — Phase 5 section (lines 1056-1066)

**Current (final bullet):**
> This is the riskiest phase, because it touches capture and replay. It
> comes after the math is unified and covered by parity tests.

**Proposed addition (new bullet, inserted before the final one):**
> Before this phase merges, the invariant "no op is ever captured inside a
> replay range without a registered per-replay refresh mechanism" — violated
> independently at least three times in production history (two catastrophic
> throughput regressions and one correctness regression; see ADR-0136 §B.3,
> §B.5c, §B.6c) — must have a standing, named regression test, not an ad hoc
> repro written after the fact. Extend `BufferPointerSnapshot`'s invariant
> set (currently 12, `SlotBufferOwnership.h:310-324`) with this as a 13th,
> checked on every capture.

**Why:** the ADR already correctly flags this phase as the riskiest one, but
does not name the specific, already-three-times-violated invariant that
makes it risky, or require a standing test for it before merge.

### G.5 — Phase 0 defect table row #10 (line 718) and status row (line 742)

**Current (status cell, line 742):**
> Open | Needs ZLUDA-AMD / Intel CI.

**Proposed replacement:**
> Open, and confirmed present in the current tree (2026-10-11), not merely
> theoretical: `TritonIRBuilder_emitters.cpp` hardcodes `__nv_*` symbol names
> unconditionally at lines 77, 105, 123, 138, 153, 169, 187, 227-232, 583,
> 590, 794, 800, 832, 1199, 1229, 1247, 1263, with no target-conditional
> branch anywhere in the file (a search for `AMD|Intel|ocml|ockl|SPIRV|spirv`
> returns zero matches); `TritonTargetDispatch.cpp:1351-1405`'s libdevice
> link step runs only for `TritonGpuTarget::NVIDIA`, and no AMD- or
> Intel-side equivalent link step exists anywhere in the Triton backend
> tree. This is a compile/link-time failure for any AMD/Intel Triton kernel
> that reaches a transcendental emitter, not a performance gap. Needs
> ZLUDA-AMD / Intel CI to produce the actual link failure and confirm the
> fix once one is written.

**Why:** the current wording ("the AMD/Intel breakage is unverified")
understates a finding that direct code reading has now confirmed with exact
line numbers; "unverified" should be reserved for the fix, not the defect.

### G.6 — "Relationship to other ADRs" section

**Proposed addition (new bullet):**
> **ADR-0136:** collects the evidence ledger, performance-regression history,
> and preservation/performance invariants that Phase 3 ("Triton is the
> reference lane") and Phase 5 ("extracted into the shared component, not
> rewritten") must satisfy. Phase 5's exit criteria should be read jointly
> with ADR-0136 §C (preservation contract) and §D (performance contract);
> ADR-0136 §F documents open risks, including a contradiction with
> ADR-0117 that this ADR's Phase 0 #11 does not currently address.

---

## Consequences

- Nothing in this document changes code, tests, or benchmark targets by
  itself. Its value is in making ADR-0135's Phases 3 and 5 executable against
  concrete, dated, file:line-cited evidence instead of the general claim
  that Triton "works in production."
- The highest-priority action implied by this document is **not** a Phase
  1-7 step. It is D.6 step 0: re-measure SmolDocling OPTIMAL at 250 tokens
  with clocks pinned on the post-Phase-0 tree. That establishes whether B.17
  still exists before any lowering-pipeline work is judged against the
  benchmark gate. Phase 1 is observe-only (Section E), so it may start in
  parallel, but Phase 2 may not merge against an unexplained baseline.
- The second-highest-priority action is the cache-cold Triton compile smoke
  test (D.1/F.5). Today the only evidence that fresh Triton compilation
  works is indirect: new PTX files appearing in the disk cache.
- The ADR-0117/ADR-0135 HIP contradiction (F.1) is resolved from git history
  and needs no further action beyond the ADR-0117 status note.
- Applying Section G's edits keeps ADR-0135 internally consistent with
  ADR-0117 and with the current tree; none of them change ADR-0135's
  decisions, only its evidence and two factual citations (the `.tkcache`
  literal, G.3; the "unverified" framing of a now-confirmed defect, G.5).

## Relationship to other ADRs

- **ADR-0135:** this document is a companion evidence-and-contract layer for
  ADR-0135's Phases 3 and 5 specifically. It proposes edits (Section G) but
  does not alter ADR-0135's decisions.
- **ADR-0116:** the KernelSpec/KernelExpr DSL's Triton wiring (its own P1) is
  explicitly future work per ADR-0116 itself; this document's Section C/E
  treat Triton's current hand-written emission as the frozen reference that
  DSL wiring must eventually match, not bypass.
- **ADR-0117:** the AMD/ZLUDA lowering gaps it closes (wavefront width,
  `amd_comgr` HSACO linking, non-NVIDIA shared-memory opt-in skip) are
  accepted as correct and are folded into Section A's evidence ledger. Its
  addendum on HIP graph replay is stale from `09350f3175` (2026-08-04);
  Section F.1 has the resolution.
- **ADR-0061:** the primary historical source for Triton's compile pipeline,
  consolidated arg-table fix, and disk-cache mechanics; Section A notes
  where current code has since diverged from its description (the
  `argTableStable` boolean's replacement by a generation counter, A.2; the
  disk-cache key's current exclusion of plan-lifetime terms, A.6).
- **ADR-0110:** "no hidden fallback" is the standing rule this document's
  rollback protocol (Section E) and Decision-2 cross-reference (carried over
  from ADR-0135) both depend on.

## H. CPU lane — P0 spike status (2026-10-30 update)

A.5 above records the CPU side of `isTritonAvailable()` as hardcoded `false`
"by design — CPU has no CUDA launch target." That was accurate for the GPU
driver-dispatch mechanism A.5 describes, but conflated "no CUDA driver" with
"no CPU Triton lane at all": `HAVE_TRITON_CPU` has built the triton-cpu
compiler on CPU all along (`libnd4j/cmake/Dependencies.cmake`,
`TRITON_CPU_COMMIT c4ccb98970bfe0fa17548b5b32def8d0de2bdc53`); what was
missing was a CPU-side consumer of that compiler, a JIT launcher, and a
device profile. `ADRs/0141 - One Meta Emitter.md`'s 2026-10-29 entry names
this gap directly: `graph/gpu/*` is excluded from non-CUDA builds and
`TritonTargetDispatch` has no CPU target.

This update (WS-L, ADR-0103) closes the first slice of that gap, a P0
spike per `DSP_CPU_CODEGEN_DESIGN.md` section 9 — not yet the full backend
chain A.5 describes for GPU:

- `TritonGpuTarget::CPU` added alongside NVIDIA/AMD/INTEL
  (`TritonTargetDispatch.h`), with a new `TritonTargetTraits` layer
  (`externMathPrefix`, `needsGridBarrier`) so the shared KernelSpec emitter
  (`TritonKernelExprLane.cpp`) no longer hardcodes the `__nv_` libdevice
  prefix or an unconditional `gpu.barrier` — both now come from the target,
  CPU included.
- `TritonCpuTarget.{h,cpp}` drives the pinned triton-cpu pass pipeline
  (ttir -> ttcir -> tttcir -> llir, extracted from the pinned commit's own
  `compiler.py`/`triton_cpu.cc` — see `DSP_CPU_CODEGEN_DESIGN.md` section 10
  item 1 for the full pass list and kernel ABI) and JITs the result through
  the newly-exported `sd::mlir_runtime::createStrictFusionEngine`
  (`mlir/runtime/MLIREngine.h`), the same Strict-FP-fusion JIT builder
  `MLIREngine`'s own CPU/ARM pipeline uses — safe to share because
  `HAVE_MANAGED_LLVM_MLIR` pins `HAVE_MLIR` to the same
  `triton_cpu_llvm_install` LLVM/MLIR the Triton CPU compiler vendors (see
  `DSP_CPU_CODEGEN_DESIGN.md` section 10's risk-table update).
- `CpuKernelLauncher` dispatches the JIT'd kernel's 1-D program-id grid via
  `sd::Threads::parallel_for`, replacing the one raw-OpenMP detail in
  triton-cpu's own default host launcher (`third_party/cpu/backend/driver.py`)
  that AGENTS.md's no-raw-OpenMP rule forbids reproducing verbatim, while
  keeping triton-cpu's own per-call kernel ABI unchanged.
- `TritonCpuGraphBackend` registers a `kEngineTriton` `"cpu:..."`
  `DeviceProfile` once `TritonCpuTarget::isReady()`'s dialect-load
  self-check passes — mirroring `TritonGraphBackend::registerTritonDeviceProfiles()`'s
  "cuda:"-prefixed pattern (A.5's `isAvailable()` chain) for CPU, but not yet
  a full `GraphBackend` subclass: no `buildGraph`/`compileSegment`, no
  `NativeDynamicShapePlan_segments.cpp` catalog entry, no
  `isTritonAvailable()` flip. Those are P3 (`DSP_CPU_CODEGEN_DESIGN.md`
  section 9), gated on a standalone correctness test (JIT'd kernel output vs
  a reference loop) this update has not yet written — see that doc's P0
  status note for exactly what remains.

A.5's "hardcoded `false` on the CPU backend... by design" should be read,
after this update, as "true until the P3 backend-chain wiring above lands
and a correctness test proves it" — not as a permanent architectural
ceiling. No code in `NativeOps_dsp.cpp`'s `isTritonAvailable()` has changed
yet; this section records the plan and the P0 pieces now in place, not a
change to A.5's current-state citation.
