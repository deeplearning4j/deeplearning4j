# DSP developer reference: buffer coloring, plan disk persistence and the execution-mode auction

This file is detail for [ADR 0061](../../ADRs/0061%20-%20DSP%20execution%20engine.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0094 | DSP Buffer Coloring, Pooling, and Passivation | Implemented |
| ADR-0093 | DSP Plan Disk Persistence | Implemented |
| ADR-0103 | DSP Execution-Mode Auction and Per-Unit Performance Ledger | Implemented |

## DSP Buffer Coloring, Pooling, and Passivation (ADR-0094)

**Former status:** Implemented.

A 28-layer Qwen plan with about 1000 slots allocated one GPU buffer per slot, though most lifetimes never overlap. The
decision has three tiers: coloring shares buffers within a plan, pooling shares them across plans, and passivation
releases idle plans.

### Tier 1: buffer coloring (ADR-0094 Tier 1)
`DspBufferColorMap::compute()` runs after `SHAPES_FROZEN` and colors `SLOT_OWNED` slots that are not views, view parents
or requested outputs. Slots are grouped by (shape, dtype, device) and greedily colored over `SlotLivenessData` live
ranges; a view extends its parent's range. `eject()` copies data back to dedicated buffers and runs on validation
failure, shape change, OOM during capture, segment invalidation or manual disable.

#### Execution units (ADR-0094 execution units)
Each step is its own unit, except inside a capturable multi-step `GRAPH_BACKEND` segment. Triton and Vulkan
(`partitionsRangesByLiveStorage`) keep unlowered steps separate.

### Tier 2: buffer pool (ADR-0094 Tier 2)
`DspBufferPool` is a per-device, mutex-guarded pool keyed by `(numElements, dtype)`. `trim(targetFreeBytes)` frees
pooled buffers under pressure.

### Tier 3: passivation (ADR-0094 Tier 3)
Over budget, `NativePlanCache::evictIfOverBudgetLocked()` runs: count cap, passivation of LRU unpinned plans (keeps
10-50 MB of metadata), pool trim, full eviction.

#### Passivation only under memory pressure (ADR-0094 shape switch)
A shape switch never passivates. The inactive plan keeps its pinned lease and captures, so returning to an earlier shape
replays at once. Supersedes: a 2026-09-13 test requiring passivation after a switch.

#### Release drops slot-dependent tables (ADR-0094 release rule)
`releaseGpuIntermediates()` returns a plan to cold `SLOT_BY_SLOT`. A plan-level table that dispatches slots without
`executeSlot` must be dropped there and rebuilt after re-warm, as `batchedGemmGroups_` is. Supersedes: only CUDA cleared
that table; on CPU a capacity-ejected plan kept it and threw `VariableSpace is null`.

**Implementation state:** Implemented. Coloring applies at the first frozen execution and is ejected on shape change or
passivation.

## DSP Plan Disk Persistence (ADR-0093)

**Former status:** Implemented.

DSP compilation is deterministic for a graph structure, yet every JVM start recompiled plans. The decision is a Java-side
disk cache for serialized `DSP1` v5 plan bytes, modeled on `TritonGraphBackend_cache.cpp`. It sits below the per-thread,
shape-keyed `NativePlanCache`, which builds its plans from the same bytes through `fromSerializedPlan()`.

### Keys and files (ADR-0093 cache key)
The structure key is the FNV-1a 64-bit hash of `DynamicShapePlan.serialize()`, stored as `dsp_<16-hex>.bin` with a
`.meta` sidecar. A model identity index `dsp_model_<16-hex>.idx` maps the model identity to up to 64 structure hashes.
The identity covers output and input names, a structural fingerprint of every Java slot, the DSP version and the build
fingerprint. Names and slot count alone are not an identity: two different graphs once shared an index and loaded each
other's plans.

### Directories and configuration
Cache `~/.kompile/cache/dsp/dsp_plan_cache/`; read-only override `~/.kompile/cache/dsp/dsp_plan_override/`, checked
first. Properties `nd4j.dsp.planCache.diskEnabled` (default `true`), `diskDir`, `overrideDir` and `forceRecompile`
(default `false`), with `ND4J_DSP_PLAN_CACHE_*` environment equivalents.

### Write and read paths (ADR-0093 write and read)
Writes go to `<file>.tmp.<pid>.<tid>`, then `Files.move()` renames atomically; an IOException logs WARN and continues. An
entry is valid only if `.meta` `dspVersion` equals `DSP_VERSION` (currently 5), `isValidSerializedPlan()` passes, and
`nativeBuildFingerprint` equals the running build. The fingerprint must be one line (`buildInfoFingerprint()`): an
unflattened multi-line value made every read miss.

### Invalidation and purge
- `dspVersion` mismatch: the entry is ignored and overwritten.
- Structure change: old files become orphans; there is no automatic garbage collection.
- `forceRecompile=true`: reads are bypassed, writes continue.
- Keys do not hash `ExprGraph`; a rebuilt native library is fenced by `nativeBuildFingerprint`, with no `DSP_VERSION` bump.
- `DspPlanDiskCache.purge(scope, op)` removes stale entries; the override directory is never purged.

**Implementation state:** Implemented.

## DSP Execution-Mode Auction and Per-Unit Performance Ledger (ADR-0103)

**Former status:** Proposed.

Static `OpTraitTable` Triton-mappability fixes each replay unit's kind (`REPLAY_UNIT_TRITON_ISLAND` or `REPLAY_UNIT_GAP`) once, so regressions are invisible. Decision: measure per-unit device cost (G3), then auction modes (G1) gated by verify-then-race (G2).

### Candidate modes (ADR-0103 section 1)

`ReplayUnitKind` becomes `(kind, mode)`. Modes: `SLOT_BY_SLOT` (golden reference), `TRITON_ISLAND`, `HAND_KERNEL` (cuBLAS or hand-CUDA), `MERGED_CAPTURE`.

### Ledger (ADR-0103 sections 2-3, G3)

Key: `UnitSignature` (plan, segment, `opStructureHash`, bucketed `shapeBucket`) plus mode. Entries hold `CostStats` and `verified` (`UNVERIFIED`, `VERIFIED`, `FAILED`).
Timing is per-unit CUDA-event device time. The ledger persists per plan; a `kernelVersion` change invalidates entries.

### Auction (ADR-0103 section 4, G1)

- Exploit: a `VERIFIED` mode clearly cheapest beyond a noise margin is selected.
- Explore: `UNVERIFIED` modes are tried within a bounded warmup budget; `FAILED` modes are not retried until `kernelVersion` changes.

### Verify-then-race (ADR-0103 section 5, G2)

A mode wins only when `VERIFIED` (output matches the `SLOT_BY_SLOT` golden within tolerance). Failing modes are never selected. A selected mode that fails at replay falls back to `SLOT_BY_SLOT` and is recorded in the ledger.

### Rollout (ADR-0103 section 7)

Behind `nd4j.dsp.auction.enabled` (default off). Phase 1: `TRITON_ISLAND` vs `SLOT_BY_SLOT`. Phase 2: `HAND_KERNEL` (replacing the GEMV guard at `rms_norm.cu:619`) and `MERGED_CAPTURE`. Phase 3: H1 tile sub-auction and split-KV. G3 precedes G1; G2 lands with G1.

**Implementation state:** Design only; no phase is stated as implemented.
**Open work:** shape-bucket granularity; warmup budget versus `>=2 warmups/segment`; persistence format and `kernelVersion` bump rule; pinned plans surviving cache eviction; per-device costs.
