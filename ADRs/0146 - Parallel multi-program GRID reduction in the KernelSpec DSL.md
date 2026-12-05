# ADR 0146: Parallel multi-program GRID reduction in the KernelSpec DSL

## Status

Partially implemented (2026-10-20). The five-argument shared hook and its
Triton/Vulkan source consumers are implemented. NVRTC/PTX reduction consumers
are **not implemented**; those lanes' MAP generators do not reach `gridPass`.
Syntax checks are not evidence of linked execution, numerical parity, replay
safety, or a throughput improvement. Backend builds and runtime qualification
are still required.

## Context

`kernelspec::nativeReduceOrder` derives a whole-array GPU reduction's
`ReduceLaunch::GRID` order from the row's `ReduceBlockSpec`. The native grid
can contain up to 512 blocks. The old `gridPass` interpreted those blocks as
rounds of one `e.loop`, carrying a padded vector through every round inside
one program. This loses cross-workgroup parallelism and repeats vector-wide
IR inside the block loop.

Issue #269's original coordinator measurements reported pathological Triton
compile/driver-JIT time for long FLOAT/HALF reductions. The structural cost
is dtype-independent. Those historical measurements are motivation, not
measurements of the implementation described here; no speedup has been
measured by the syntax-only continuation.

## Decision

### One arithmetic program, lane-owned dispatch and scratch movement

`KernelTemplates.h` owns `streamedFold`, `foldTrees`, all state-slot merges,
and finalization. A GPU lane must not create a second reduction algorithm.
The optional hook is:

```cpp
Value gridPrograms(LongType blocks, int width,
    const std::function<FoldState<Value>(const Value&)>& foldBlock,
    const GridFinish<Value>& finish,
    const FoldState<Value>& identity);
bool gridProgramsAvailable() const;
```

`LaneHasGridPrograms` detects both members. `gridPass` invokes the hook only
when it is available for this admitted invocation. Other invocations keep
the shared sequential arithmetic; this is not permission to claim a missing
GPU consumer or silently change backends after admission.

- `foldBlock(b)` runs exactly the shared streamed fold and native-order tree
  for block `b`, returning all `width = 1 + extras.size()` AccT members.
- `b` is an integer **index coordinate**, not an AccT value. BOOL/INT8/HALF
  computation must not truncate it. Input element addresses are
  `b*lanes + lane + round*(blocks*lanes)` relative to each already-adjusted
  bound pointer. Never add `NDArray::offset()` a second time.
- Scratch tuple `(b,s)` is at element offset `b*width+s`. Bytes are computed
  with the contract's accumulator storage size, not InputT/OutputT.
- `finish(load)` asks for `lanes` partials beginning at a **block** coordinate,
  not a byte offset or flattened tuple coordinate. Loads must identity-pad
  block positions beyond `blocks` and may not read unpublished scratch.
- Shared `finishGridPartials` merges partials `t,t+lanes,...` in native order
  and verifies tuple widths. The callback then applies the same `foldTrees`
  and `foldFinish` as the sequential path. The finished return value is
  meaningful only in the lane's designated output-owning program/phase.
- The lane suppresses all other real-output stores. Non-output owners may
  return identity values, but must not race producer stores with scratch reads.

### Dispatch protocols

Triton uses a GPU-scope acquire/release arrival ticket for a single pass.
Only the last arrival reads the complete scratch and writes the real output;
it also resets the ticket inside the kernel. Scratch and ticket ownership
are retained by the compiled artifact, allocated before ordinary capture,
and released/invalidation-tracked with that artifact. BOOL computation uses
i1 while persistent partial storage uses i8.

Dependent Triton passes use ordered launches, one producer phase per pass
and a final output phase. Vulkan uses the same ordered-dispatch model with
storage-buffer barriers rather than an inter-workgroup spinning barrier.
Earlier passes are read-only in later phases; current/future passes never
read incomplete partials. The arithmetic and finalizer are shared regardless
of this dispatch choice.

### SIMT values are not implicitly uniform

After a halving tree only its leaders have canonical results. BROADCAST of
a fully folded scalar therefore publishes invocation 0's register through
shared memory, with publication and reuse barriers (`simtBroadcast` /
`broadcastFolded`). RESHAPE remains phase/width bookkeeping only. Treating
BROADCAST as RESHAPE corrupts dependent passes such as shifted LOGSUMEXP.
The scalar-expression lift also preserves graph binding and the indexed
ancestor register array, including grandchildren needed by FMA policies.

## Implemented source and explicit limitations

| Lane / component | Current source contract |
|---|---|
| Shared DSL | Five-argument hook, shared ordered finalizer, tuple-width checks, index/relative-offset contract |
| Triton | Standalone, single-output, one-logical-output-row REDUCTION GRID scratch/ticket ABI; ordered multipass phases; winner-gated output |
| Vulkan | REDUCE staged producer/merge buffers and dispatches in `VulkanSegmentRecorder`; `VulkanSimtLane` hook in `VulkanOpLowerings`; affine i64/index normalization and the scalar-BROADCAST leaf hookup remain in `/tmp/grid286_vulkan_followup.patch` pending the current lowerer owner's lock release |
| NVRTC | Still MAP-only for reductions; a successful TU syntax check does **not** provide a streamed REDUCE consumer |
| PTX | Still MAP-only for reductions; no shared `gridPass` consumer or GRID launch/scratch ABI |
| CPU / MLIR | Uses its own native CPU partition/order (`chunks`), not a fabricated GPU GRID schedule; shared-header consumers must continue compiling |

Triton multi-output rows and normalization-internal GRID invocations do not
use the standalone reduction scratch ABI. Vulkan multi-output integration
is owned by the moments work and must be reviewed against the current
member-output attribute, not the older handoff. No all-lanes completion or
native-bit parity claim is made while requested NVRTC/PTX consumers remain
missing.

## Validation

The shared native catalog now has query-only `gridFinish probes=...`
metadata and executable contract probes for striped merge order, tuple
member offsets, identity padding, full state width, scalar broadcast, graph
binding, and indexed child values. These are DSL/host probes, not GPU runs.

`TritonGridProgramsReduceParityTest` contains strict per-lane emitted-audit
checks and changed-input replay cases. The coordinator-only idempotent
`/tmp/fixgrid286_test.py` adds `KernelSpecGridFinishTest`, offset/stepped-view
four-lane cases, and the `TritonGridProgramsVulkanGridFinishTest` selector.
It must be applied only after platform-tests writers stop. The continuation
never edits platform-tests directly and never runs Maven or tests.

After rebuilding with the exact backend commands in AGENTS.md, coordinator
qualification commands are:

```bash
cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && set -o pipefail && /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-native -Dtest=KernelSpecGridFinishTest* 2>&1 | tee /tmp/cpu-grid-finish.log
cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && set -o pipefail && /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-cuda-12.9 -Dtest=TritonGridPrograms* 2>&1 | tee /tmp/cuda-grid-finish.log
cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && set -o pipefail && /home/agibsonccc/dev-apps/mvn/bin/mvn test -Ptest-vulkan -Dbackend.artifactId=nd4j-vulkan -Dtest=TritonGridProgramsVulkan* 2>&1 | tee /tmp/vulkan-grid-finish.log
```

Complete NVRTC/PTX integration first; do not weaken strict emitted-lane
assertions to make these commands green. Compilation-time/PTX-size and
250-token throughput claims require separate coordinator measurements.
