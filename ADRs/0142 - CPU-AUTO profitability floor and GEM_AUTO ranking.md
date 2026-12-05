# ADR 0142: CPU-AUTO profitability floor and GEM_AUTO ranking

## Status

Proposed (2026-10-19). Stage 1 implemented (behavior-identical); stage 2 not yet
authorized.

Amends:

- **ADR-0061** §"`getCpuGraphBackend()` selects the highest-priority available
  backend" and its mode table row for `AUTO`: corrects the claim that ARM Hybrid
  and MLIR CPU JIT are unconditional members of the CPU AUTO cascade. They are not;
  see Context below.

Related:

- **ADR-0141** (One Meta Emitter): capability/coverage (can a lane express this op,
  correctly, for this dtype) is that ADR's concern. This ADR is profitability/ranking
  among lanes that have already, honestly, admitted a segment. Neither ADR re-gates
  the other's decision.
- **ADR-0113** (single-source op definition / `addTraits()`): op traits remain
  authoritative on the operation itself. This ADR's cost model never becomes a second
  trait registry; it only orders backends that have already independently decided,
  via their own `canResolveSegment`, that they can run a segment.

## Context

`DynamicShapePlan`'s `GEM_AUTO` execution mode resolves, once per plan, which
`GraphBackend` implementation compiles and executes each segment. The resolution has
two independent gates that were asymmetric in a way that was never a deliberate
design decision — it was MLIR CPU JIT's integration landing with an explicit opt-in
flag that nothing downstream ever removed:

1. **Catalog membership** — `getGraphBackendCandidates()`
   (`libnd4j/include/graph/impl/NativeDynamicShapePlan_segments.cpp:1011-1118`) builds
   the list of backends AUTO is even allowed to consider. On CUDA, Triton/NVRTC/PTX
   are pushed unconditionally (lines 1060-1062). On CPU, OpenVINO/oneDNN/ACL/NNAPI are
   pushed unconditionally (lines 1029-1040 under their respective `HAVE_*` guards),
   but `ArmHybridGraphBackend` and `MlirCpuGraphBackend` are pushed only when the
   plan's `backendPriority_` explicitly names `"ARM MLIR CPU"` / `"MLIR CPU JIT"`
   (lines 1046-1058, the `explicitlyRequests(...)` lambda). A segment that MLIR could
   compile, and compile correctly, never gets the chance unless some caller already
   knew to ask for MLIR by name — which defeats the purpose of AUTO.

2. **Per-segment profitability floor** — independent of catalog membership,
   `MlirCpuGraphBackend::canFuseSegment` and `::canResolveSegment`
   (`libnd4j/include/graph/cpu/MlirCpuGraphBackend.cpp`, previously lines 101 and 129)
   each separately encoded the same literal: a segment smaller than 2 ops is rejected
   unless it is `issue #118`'s singleton RNG row (`rngSingleton`) or the backend was
   pinned to this exact segment (`explicitSegmentOverride`). Two independent literals
   encoding one decision is exactly the kind of duplication that drifts: a fix to one
   copy (e.g. widening the RNG exemption) is easy to forget in the other.

The user-facing requirement this ADR serves: **CPU should still use performant
primitives, perform op fusion, and use the optimal backend for the chip** — the same
character GPU's AUTO cascade already has (GPU lanes keep picking a real compiler lane;
nothing about this work narrows GPU's cascade). Today's code gives CPU AUTO a smaller
default catalog than it should have, for a reason (sequencing a new compiler lane in
safely) that the code itself no longer states.

### Rejected alternative: a `KernelLaneParity` manifest

An earlier draft of this design proposed a `KernelLaneParity` manifest: a
runtime-checked table recording, per (lane, row, dtype), whether that lane had been
*verified* to match native output, gating AUTO admission on manifest membership rather
than on the backend's own `canResolveSegment`. This is explicitly rejected:

- **AUTO eligibility = the lane's real admission, and admission must be honest.** A
  lane admits only cells it executes with native parity. This is enforced by each
  backend's own `canResolveSegment` (capability) plus the existing
  `KernelSpecLaneRowParityTest` and `MlirCpu*ParityTest` suites (correctness,
  mismatch = a lane bug to fix, never something to gate around with a side table).
  A manifest duplicating what those tests already enforce is redundant at best and a
  second, driftable source of truth at worst.
- **Rollout safety comes from sequencing, not a runtime manifest.** MLIR enters the
  unconditional AUTO catalog only in stage 2, after the CPU MLIR parity suites are
  green. That is an engineering-process gate (a human decision about when stage 2
  ships), not a runtime check the plan re-evaluates on every resolution.
- CUDA needed no analogous seeding (no "`VERIFIED_PARITY`" table for Triton/NVRTC/PTX)
  because the same principle applies there already: those backends' own
  `isResolvable`/`canResolveSegment` are the only admission gate, and GPU behavior
  stays byte-identical throughout this ADR's stage 1.

## Decision

Split the work into two stages. Stage 1 introduces the mechanism with zero behavior
change on both CPU and CUDA. Stage 2 (not yet authorized — gated on CPU MLIR parity
suites going green, see below) flips the CPU catalog gate and turns on real ranking.

### Stage 1 (this change)

1. **`GraphBackendCostModel.h` / `.cpp`** (new files —
   `libnd4j/include/graph/GraphBackendCostModel.h`,
   `libnd4j/include/graph/impl/GraphBackendCostModel.cpp`) centralize the two
   decisions above behind one name each:
   - `clearsProfitabilityFloor(segSize, rngSingleton, explicitSegmentOverride)` —
     `return explicitSegmentOverride || rngSingleton || segSize >= 2;`. This is a
     pure algebraic refactor: De Morgan's laws turn the two original reject
     conditions (`segSize < 2 && !rngSingleton` in `canFuseSegment`;
     `!explicitSegmentOverride && !rngSingleton && segSize < 2` in
     `canResolveSegment`) into this one accept condition, with no new inputs read at
     either call site.
   - `rankForAuto(request, candidates)` — the GEM_AUTO ranking hook. **Stage 1's
     implementation is an intentional no-op**: it returns without touching
     `candidates` at all. See "Why rankForAuto is a no-op in stage 1" below for why a
     real reorder is deferred.
   - Implementations live in the `.cpp`, not inlined in the header, specifically so
     stage 2's real scoring logic is a `.cpp`-only (ccache-cheap) change rather than
     a header change that invalidates every translation unit including this file
     (AGENTS.md header discipline).

2. **`MlirCpuGraphBackend.cpp`**: `canFuseSegment` and `canResolveSegment` now call
   `GraphBackendCostModel::clearsProfitabilityFloor(...)` instead of each carrying
   its own copy of the literal. `explicitSegmentOverride` is passed as the literal
   `false` inside `canFuseSegment` (which has no `GraphBackendRequest` and never
   considered an override before this change either) and as
   `request.explicitSegmentOverride` inside `canResolveSegment` (unchanged from
   before). Both call sites keep computing `rngSingleton` locally exactly as before;
   only the final floor comparison moved.

3. **`NativeDynamicShapePlan_gpubackend.cpp`'s `segDispatchCompile()`**
   (lines ~499-516) wires the ranking hook:

   ```cpp
   const GraphBackendRequest request = makeSegmentGraphBackendRequest(seg);
   auto resolvedCandidates = segmentGraphBackendCandidates(seg);
   if (request.executionMode == GraphExecutionMode::GEM_AUTO) {
     GraphBackendCostModel::rankForAuto(request, resolvedCandidates);
   }
   GraphBackend* backend = seg.resolvedGraphBackend;
   if (backend == nullptr && !resolvedCandidates.empty()) {
     backend = resolvedCandidates.front();
   }
   ```

   This file is platform-agnostic (compiled for both CPU and CUDA backends — see its
   own header comment, "CUDA-specific execution... is in
   `NativeDynamicShapePlan_gpubackend.cu`, compiled only by NVCC") and is the call
   site exercised by the normal warmup-driven compile dispatch on both platforms.
   `resolvedCandidates` changed from `const auto` to `auto` so it can bind to
   `rankForAuto`'s mutable reference; every existing use of the variable
   (`.empty()`, `.front()`, `.size()`, passing it to `GraphBackendResolver::lowerSegment`,
   which takes `const std::vector<GraphBackend*>&`) accepts a non-const lvalue
   unchanged.

   **Not yet wired in stage 1**: `NativeDynamicShapePlan_cuda.cu`'s precompile
   `lowerSegment` call (~line 1441, CUDA-only recompile path) and
   `NativeDynamicShapePlan.cpp`'s seal-time `lowerSegment` call (~line 7246). The
   latter file's `buildSegments` region was under active concurrent edit by another
   worker at the time of this stage and was explicitly out of scope; the former is a
   secondary CUDA-only path. Both call `segmentGraphBackendCandidates`/
   `getGraphBackendCandidates`-derived vectors the same way `segDispatchCompile` does,
   so wiring them is the same one-line pattern — tracked as stage-1 follow-up, not
   a stage-2 dependency.

   `GraphBackendResolver.h` (the header defining `lowerSegment`,
   `resolveSegment`, `resolve`) was **not modified**. It is a pre-existing header and
   this work was done under a header freeze (a concurrent CUDA build was running
   against it). The ranking hook is instead applied to the candidate vector at the
   call site, before it reaches `lowerSegment` — `resolveSegment`'s admission loop
   (`GraphBackendResolver.h:77-93`) iterates `candidates` in the order given and
   preserves it in the admitted list, so reordering at the call site is equivalent to
   reordering inside the resolver for every purpose that matters here. If a future
   change needs the hook to live inside `GraphBackendResolver::lowerSegment` itself
   (e.g. to share it across all three call sites in one place), that is a header
   change to make deliberately, in its own window, not smuggled into this one.

4. **Why `rankForAuto` is a no-op in stage 1.** `getGraphBackendCandidates()`
   (`NativeDynamicShapePlan_segments.cpp:1071`) already sorts the base catalog via
   `GraphBackendResolver::resolve()`, which stable-sorts by
   `backend->resolutionPriority(request)` descending
   (`GraphBackendResolver.h:51-55`). Separately, if the plan has a non-empty
   `backendPriority_` override, `getGraphBackendCandidates()` re-sorts the *already
   resolved* list by each backend's position in `backendPriority_`
   (`NativeDynamicShapePlan_segments.cpp:1090-1103`) — a different key than
   `resolutionPriority()`. By the time `resolvedCandidates` reaches
   `segDispatchCompile()`, it may be in either order depending on whether an override
   is set. A stage-1 `rankForAuto` that re-sorted by `resolutionPriority()`
   unconditionally would silently undo a legitimate `backendPriority_` override —
   a real behavior change, forbidden by this stage's "zero behavior change on CPU and
   CUDA" requirement. Making `rankForAuto` a literal no-op is the simplest change that
   is *provably* identical to not calling it at all, regardless of override state,
   which is a stronger proof than replicating the override-aware sort would be. The
   platform-tests case in this change (`GraphBackendCostModelStage1Test`) asserts this
   no-op property structurally (no vector-mutating call appears in `rankForAuto`'s
   body) rather than empirically, which is an exhaustive guarantee over every segment
   rather than a sampled one.

### Stage 2 (not yet authorized)

Stage 2 is gated on two independent conditions, both of which must hold before the
catalog gate flips:

**(a) Correctness: CPU MLIR parity suites green.** The exact flip is at
`NativeDynamicShapePlan_segments.cpp:1055-1057`:

```cpp
if (explicitlyRequests("MLIR CPU JIT")) {
  catalog.push_back(&MlirCpuGraphBackend::getInstance());
}
```

becomes an unconditional `catalog.push_back(&MlirCpuGraphBackend::getInstance());`
(same treatment available separately for `ArmHybridGraphBackend` at lines 1050-1054
once its own parity suite is green — the two are independent flips, not bundled).
This must not happen before `KernelSpecLaneRowParityTest` and every `MlirCpu*ParityTest`
pass, because unconditional catalog membership means AUTO can now pick MLIR without
anyone asking for it by name, and admission must already be honest at that point.

**(b) Performance: a lane must not win a ranking it loses on speed.** Per-segment
honest admission is a correctness bar, not a performance one — a lane can correctly
admit a segment and still be slower than native op-by-op execution (oneDNN/ACL-backed)
for that segment class. The ranking must not let a correct-but-slower lane win. This
requires `rankForAuto`'s stage-2 body to carry a genuine performance veto, not just a
static-priority reorder:

1. **Measurement.** For each segment class (shape pattern + op composition) and dtype
   a lane admits, measure that lane's compiled execution time against native
   slot-by-slot (oneDNN/ACL helper-backed) execution time for the same segment, same
   shapes, same dtype. Primary tool: native op timing
   (`-Dnd4j.op.timing=true`, AGENTS.md DSP System Properties) combined with
   `run-benchmark.sh --op-timing` / `run-llm-benchmarks.sh --op-timing` CSV export.
   Required sweep:

   ```bash
   cd platform-tests
   # Baseline: today's catalog (MLIR excluded), CPU backend.
   ./run-llm-benchmarks.sh --backend cpu --test matrix \
     --models qwen,gemma,lfm2-extract --tokens 20 --op-timing --debug \
     2>&1 | tee /tmp/cpu-auto-stage2-baseline.log

   # Candidate: MLIR admitted into the AUTO catalog (the stage-2 flip applied
   # locally, not yet merged), same models/tokens/flags.
   ./run-llm-benchmarks.sh --backend cpu --test matrix \
     --models qwen,gemma,lfm2-extract --tokens 20 --op-timing --debug \
     2>&1 | tee /tmp/cpu-auto-stage2-with-mlir.log
   ```

   Aggregate `lateSteady tok/s` / `steady tok/s` deltas are recorded per AGENTS.md's
   DSP performance norms, but they are not the gate by themselves — an aggregate gain
   can hide a per-segment-class loss. The authoritative comparison is per-segment: diff
   the two runs' op-timing CSVs keyed by (segment shape class, op composition, dtype)
   and flag every class where the MLIR-admitted run is slower than the baseline run for
   the same class.

2. **Encoding the veto.** Extend the (currently empty) `GraphBackendSegmentScore` the
   cost model's stage-2 scoring will carry with a per-(segment-class, dtype) measured
   result: a lane that admits a class+dtype but is not at least as fast as native for
   it loses the ranking for that class specifically — it is **not** removed from the
   catalog, and it can still win ranking for other classes where it is faster. This
   keeps admission (Change 1's "honest admission" principle) and ranking (this ADR's
   concern) separate: a lane never loses the right to be *considered* for a class, only
   the right to be *ranked first* when it would lose a race it was correctly admitted
   into.
3. **Where the speed data lives.** Not hardcoded and not a correctness manifest (that
   would repeat the rejected `KernelLaneParity` mistake under a different name) — a
   measured-performance table, regenerated from the sweep above whenever the lane's
   kernels change materially, versioned alongside the lane. This is a performance
   characterization artifact, not an admission or parity gate.
4. **Sign-off.** Stage 2 does not flip (a) until this sweep shows no segment
   class+dtype where MLIR is both admitted and ranked ahead of
   OpenVINO/oneDNN/ACL/native while measurably slower for that exact class. The veto in
   (2) must already be populated and exercised before the flip, not added after it.

The CPU-AUTO benchmark matrix above is in addition to, not a replacement for, the
existing Required DSP Performance Benchmarking sweep (AGENTS.md) and the Required DSP
Regression Gate, both of which still apply to any DSP/CUDA-graph-adjacent change this
work touches.

## Consequences

- CPU AUTO's default catalog membership becomes symmetric with GPU AUTO's in spirit
  (every backend the chip actually has gets a real chance), without changing GPU
  behavior at all and without changing CPU behavior until stage 2 is explicitly
  authorized.
- The profitability floor has exactly one definition instead of two, closing the drift
  risk that motivated this ADR (a fix to one copy silently not reaching the other).
- `GraphBackendCostModel` becomes the one place stage 2's measured-speed-vs-native
  veto is implemented; it does not become a second parity/correctness registry.
  Honest admission remains entirely each backend's own `canResolveSegment` plus the
  existing parity test suites.
- Two `lowerSegment` call sites (`NativeDynamicShapePlan_cuda.cu`,
  `NativeDynamicShapePlan.cpp`) do not yet see the ranking hook. They are
  behaviorally unaffected either way in stage 1 (the hook is a no-op), but stage 2's
  real ranking will need the same one-line wiring applied there before CUDA's
  recompile path and the seal-time path benefit from it.
- No existing header was modified. `GraphBackendCostModel.h` is new. If a future stage
  needs the hook inside `GraphBackendResolver::lowerSegment` itself, that is a
  deliberate header change for its own window, with its own ccache-invalidation cost
  accounted for.
