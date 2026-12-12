# DSP developer reference: cUDA graph capture and replay, pointer stability, replay correctness

This file is detail for [ADR 0061](../../ADRs/0061%20-%20DSP%20execution%20engine.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0089 | CUDA Graph Capture, Replay, and Gap Op Orchestration | Accepted |
| ADR-0082 | CUDA Graph Replay Pointer Stability and Frozen Steady-State | Accepted |
| ADR-0080 | Triton Fusion Replay Correctness and Accuracy Validation | Accepted |
| ADR-0081 | DSP View Shape Correctness and Execution Comparison Diagnostics | Accepted |

## CUDA Graph Capture, Replay, and Gap Op Orchestration (ADR-0089)

**Former status:** Accepted. ADR-0082 resolves the known issues recorded here.

The `NativeDynamicShapePlan` executor runs one graph thousands of times with the same structure and
changing data (LLM decode with a growing KV cache), so per-op launch overhead dominates. The decision is
to capture and replay CUDA graphs for plan segments, following PyTorch's API. A segment interleaves
Triton-compiled sub-kernels with native "gap ops" that Triton cannot compile (matmul/cuBLAS, softmax,
attention, concat, split); gap ops are captured into the same graph. Non-capturable ops (shape-dependent,
host callbacks) split the graph.

### Segment lifecycle (ADR-0089 lifecycle)

Phases are keyed on the segment's `executionCount`:

- **WARMUP** (0): `executeSegmentSlotBySlot()` runs every op natively; batch-zero targets are registered.
- **COMPILE** (1, shapes frozen): Triton builds sub-kernels; uncompilable ops become gap ops in
  `fallbackRanges`.
- **CAPTURE** (`[captureMinExec, captureMinExec+2]`): pre-capture warmup, `cudaStreamBeginCapture()`,
  sub-kernels and gap ops interleaved, `cudaStreamEndCapture()`, `cudaGraphInstantiate()`. The initial
  launch is skipped because warmup results serve that pass.
- **REPLAY** (`replayHandle` present): capture-buffer D2D copies, batch-zero `cudaMemsetAsync`, cuBLAS
  workspace zeroing, `cudaGraphLaunch`, output slot restoration. A segment takes the graph path only when
  `useGraph && isCapturable && !captureFailed`; otherwise it runs slot by slot.

`executionCount` resets to 0 at the end of `execute()` when shapes are not frozen, forcing re-warmup.

### Gap ops (ADR-0089 gap ops)

- `TritonGraphBackend::getGapSlots()` marks slots that no sub-kernel covers. `executeSegment()` runs
  leading gaps, sub-kernels and trailing gaps in order through `fallbackRangeExecutor_`.
- With `tritonAllowFallbackCapture=true` (default), gap ops are recorded into the graph on the capture
  stream and `seg.gapOpsCapturedInGraph` is set. On replay they are skipped when captured; otherwise they
  re-run slot by slot.
- A stateful slot (`OP_TRAIT_STATEFUL`) stays captured and binds the plan-owned `planRandomState_`, so
  each replay draws fresh samples with no host wait. Only ops that read generator state on the host
  (`readsGeneratorStateOnHost()`: get_seed, set_seed, random_crop, non-vector random_shuffle, ADR 0126)
  stay live.

### Shared resources (ADR-0089 shared resources audit)

| Resource | Scope and rule |
|---|---|
| `cublasWorkspaceBuffer_` | Per plan, shared by all segments. Default is cuBLAS's recommended size (32 MB on compute capability 9); overridable by `ND4J_DSP_CUBLAS_WORKSPACE_MB` or `setDspCublasWorkspaceMb`. A failed allocation retries once, then throws: a plan never runs GEMMs without it. |
| Capture workspace | Per segment, 32 MB. `CudaMemoryPool` bump-allocates from it while `tl_graphExecutionActive` is set. |
| `tl_captureHostWorkspace` | Per segment, 32 MB pinned host memory; source for async H2D memcpy nodes. |
| `slotArrayCache_` | Plan-wide stable output store. Cross-segment inputs read it; a freed DataBuffer leaves it dangling. |
| `outputSlots_` | Plan-wide live view, which may differ during replay. After replay `outputSlots_[si] = slotArrayCache_[si]` is required, or downstream segments read stale warmup data. |
| `batchZeroEntries_` | Per segment, `{void* ptr, int bytes}`. Pointers must stay valid until replay. |
| Capture buffers | Fixed-address `CaptureBuffer`s in `GraphReplayHandle`, one per PLACEHOLDER input and per cross-segment slot. Each is D2D-copied before replay unless `directReference` is set. |

### Known issues and rules (ADR-0089 known issues)

**1. cuBLAS workspace mismatch (open).** Warmup leaves residue in the shared workspace and capture does not
zero it. Replay zeros it, and `restoreCublasWorkspaceAfterCapture()` unbinds the workspace without replay
rebinding it. Evidence: seg[1320-1323] hangs on first replay; seg[1316-1317] does not. Current mitigation:
zero the workspace before each segment replay, which the source says may be insufficient.

**2. Batch-zero staleness (risk).** Raw pointers go stale when Java closes arrays between executions.

**3. Capture-buffer addresses.** ext[341] and ext[342] always differ between capture and replay, as
expected; an incomplete D2D copy would leave the graph reading stale data.

**4. Gap-op streams (open).** Gap ops may run on `gapStr` while Triton runs on `tritonStr`; the event sync
must also work on the replay stream.

**5. `argTableStable`.** Never set to true; the `useFastReplay` path is dead code.

**6. Create-op value key.** `computeCreateOpValueKey` hashes an input only when
`OpDescriptor::readsInputValueOnHost` holds (inputs declared with `OpDescriptor::setHostReadInputs`, plus
shape-value inputs); undeclared ops hash all inputs. Declarations: `lin_space` {0, 1}, `randomuniform`
{1, 2}, `onehot` {1, 2, 3}; other ops declare none. Device-read inputs (random_gamma, random_poisson) must
not be hashed, since they changed every call and invalidated every capture. Shape-value inputs alone would
be wrong: `lin_space` reads start and stop on the host.

**7. Staging replicas.** A replica is the source's complete storage (DataBuffer, descriptor, offset,
strides; `stagingStorageMatches`). An input already staged by an earlier pass of the same `execute()` is
not copied again; otherwise staging fails closed. The host side is current exactly when the caller's host
copy is, for any dtype or layout.

**8. Zero-work segments.** `graph/DspSlotWork.h` (`slotLaunchesNoDeviceWork`): an output is empty unless the
slot is a view-capable op with a non-empty primary input. A zero-node capture is rejected only when the
segment has device work; a segment with none takes the zero-kernel path on every engine. A lost launch
still fails closed.

**9. Capture predicates.** The combined `DebugHelper::inGraphCapture` is removed.

- `DebugHelper::streamIsBeingCaptured(cudaStream_t*)` is ground truth on that stream (null returns false),
  used before host syncs, stream queries, D2H copies and launch-error checks.
- `DebugHelper::inCaptureRegion()` is the region flag only, for capture-workspace ownership and deferred frees.
- Required waits (`syncForHostRead`, `PointersManager::synchronize`, `NDArray::synchronize`,
  `streamSynchronize`) throw on a null or capturing stream; they never skip silently.
- Do not reintroduce `inGraphCapture(`, `streamIsCapturing(` or `streamCaptures(`.

**10. Teardown.** `abortCapture` is the single teardown authority: every step runs even if one throws, and
the first exception is rethrown last.

**Retired.** The `CudaMemoryPool` capture-constant arena (`ensureCaptureArena` and related) was removed;
nothing advanced its offset.

**Implementation state:** The source gives no separate status; the mechanisms are described as current code
in the files it cites. Item 8 was validated on CUDA. Item 9 and the arena retirement have a source sweep
only: the native rebuild and capture tests (`DspCaptureAuditTest`, `TestDspValidation#testCaptureCompleteness`,
`DspPhaseCompileProbeTest`, `MmulHelperGapFlagContractTest`) are not yet run.

**Open work:** the cuBLAS workspace fix (item 1), the gap-op stream sync on the replay stream (item 4), and
batch-zero staleness (item 2). Candidate fixes for item 1 are (a) zero before capture too, (b) rebind
workspace and stream before each replay, (c) snapshot after capture and restore before replay; the source
does not choose one.

## CUDA Graph Replay Pointer Stability and Frozen Steady-State (ADR-0082)

**Former status:** Accepted. Patches ADR 0089. Amended twice, below.

Replay re-launches captured kernels with capture-time pointers and needs event ordering across streams. A moved
pointer or a premature frozen state makes replay read or write the wrong memory.

### Pointer stability and frozen state (ADR-0082 decisions 1-4, 9)

- `argTableStable` tracks plan-internal slot pointers only; external inputs are refreshed before every replay.
  The eight `replayHandle.reset()` points in `TritonGraphBackend_kernel.cu` clear it.
- `computeSegmentShapeKey` hashes internal addresses only, so `SHAPES_FROZEN -> POINTERS_STABLE` fires at step 3.
- `detectFrozenConstants` is re-enabled. Slots not produced by a plan op are `external-dependent`, and that
  taint is never frozen.
- In frozen steady state (`executeCount_ >= 2`, `planPhase_ == POINTERS_STABLE`), per-op
  `prepareSpecialUse`/`registerSpecialUse` syncs are skipped.
- Batch-zero and decode input updates run on all three replay paths.

### Cross-stream ordering and buffer identity (ADR-0082 decisions 5, 6)

- The DSP stream waits on a CUDA event recorded on the default `LaunchContext` stream after each write that replay
  reads. `cudaDeviceSynchronize()` is not used.
- Buffers are fresh per decode step. A fixed-address buffer is allowed only when its write is on the launch stream
  and the event is recorded.

### Capture scope and errors (ADR-0082 decisions 7, 8, 10, 11)

- `tl_graphExecutionActive` is set only inside capture (ADR-0080 decision 1).
- Gap ops (identity, nullify, cast) are excluded from capture and run fresh on each step.
- No `goto` remains. Errors throw with the `FALLBACK` category and never fall back to slot-by-slot execution.

### Amendment: one execution, one stream (ADR-0082 amendment 1)

Supersedes: replay ran on the caller's stream argument and ignored the plan-owned stream.

- Each execution runs on the stream its entry point installed: `ownedStream_` under `execute()`, the caller's
  stream under `executeSteadyState()`.
- Output delivery completes the producer stream named by `executionWriterStream`, and throws with no active
  execution context.
- Reason: a view output was gathered on an idle stream during replay, leaving stale or torn MTP KV rows.

### Amendment: deliver what the caller reads (ADR-0082 amendment 2)

- `executeSteadyState()` takes `const std::vector<bool>* deliverOutputs`. Unselected outputs are still computed
  and return nullptr. A size mismatch returns `BAD_ARGUMENTS`.
- The CUDA decode loop requests only the outputs it reads. The sampler gets a history only when
  `tokenSamplePolicyReadsHistory` is true.
- Reason: each step published 16 BF16 `v_heads_N` views (about 33 us of host time each) that nothing read.

**Implementation state:** Implemented. SmolDocling output is correct on all three replay paths; fast replay moved
from about 4.71 to 4.86 tok/s.
**Open work:** An asynchronous delivery copy ordered on the producer stream would remove the per-output host wait.
**Rejected alternatives:** `cudaDeviceSynchronize()` for ordering; reusing fixed-address buffers; silent
slot-by-slot fallback.

## Triton Fusion Replay Correctness and Accuracy Validation (ADR-0080)

**Former status:** Accepted.

Against slot-by-slot execution, the Triton graph backend (ADR 0071) had two accuracy bugs: a segment-wide
`tl_graphExecutionActive` flag, and a zero trait descriptor that sent `stack` to the GATHER emitter (maxDiff 8.87).

### Capture flag and trait resolution (ADR-0080 decisions 1, 2)

- `tl_graphExecutionActive` is set only at `beginCapture()` and cleared at `endCapture()`, so pinned mirrors in
  `DataBuffer::syncToSpecial()` occur only during capture.
- When the descriptor returns 0, `resolveSlotTraits` falls back to `getOpTraitsByName()` and logs under `TRAIT`.
  The fallback is a safety net; descriptor gaps must be fixed in the table.

### Idempotent compilation (ADR-0080 decision 3)

- `compilationDone_` on `GraphSegmentExec` makes compilation run once. Any recompile must invalidate the kernel
  cache and reset the flag explicitly. Silent recompilation is not allowed.

### Emitters and registration (ADR-0080 decisions 4 to 6)

- The Triton `gelu` emitter uses the sigmoid approximation, as the native op does; the exact erf path remains native.
- The `stack` emitter inserts a `dim=1` axis at the stack dimension before concatenating.
- Six scalar comparison ops (`greaterthan_scalar`, `lessthan_scalar`, `greaterthanorequal_scalar`,
  `lessthanorequal_scalar`, `equals_scalar`, `notequals_scalar`) are `SCALAR_COMPARE` in `OpCategoryTable.h`.
  Ops there must also be in `buildOpTable()`.

### Verification (ADR-0080 decisions 7 to 9)

- `TritonFusionReplayAccuracyTest` (83 tests) compares Triton with slot-by-slot execution per op. Reference
  outputs are not `sd.output()`, which returned zeros for some graphs.

**Implementation state:** Implemented; 83/83 new fusion tests and 121/121 kernel tests pass.
**Open work:** The source does not state that the descriptor-table gaps flagged by the log line are closed.
**Rejected alternatives:** `sd.output()` as the fusion-test reference.

## DSP View Shape Correctness and Execution Comparison Diagnostics (ADR-0081)

**Former status:** Accepted.

DSP builds view shape info at plan compile time, and wrong strides corrupt data silently. Three bugs behind
degenerate SmolDocling output are fixed here, and differential diagnostics are added.

### Permutation and contiguity (ADR-0081 decisions 1 to 4)

- With empty `iArgs`, `buildPermutedViewShapeInfo` reads the permutation from `inputs[1]` as `int64`, where ONNX
  `Transpose` stores it. The fallback requires a 1-D second input whose length equals the rank of `inputs[0]`.
- `BroadcastableOp::calculateOutputShape` always stamps C-contiguous strides.
- When `reshapeNoAlloc` fails on a non-contiguous source, reshape uses `dup()` and reshape. Mismatched-stride views
  are never returned.
- `DynamicShapePlanExecutor` calls `dup()` on a stride mismatch, so Java and C++ agree at every slot boundary.

### Infrastructure fixes (ADR-0081 bug 3)

- `MmulHelper` uses a stride-based contiguity check, not `ews()`. `flash_attention.cu` nullifies workspace buffers.
- DSP allocates the full op output count, not only wired outputs; under-allocation wrote out of bounds.
- `savedKvCurrentPos` syncs before plan recompile; the causal mask regenerates each decode step.
- Empty-array reductions (`sumNumber`, `maxNumber`, `minNumber`, `meanNumber`, `prodNumber`) return the neutral
  element and warn under `REDUCE`.

### Diagnostics (ADR-0081 decisions 5, 6)

- `DSP_DIAG` is enabled automatically by `isDebugAndVerbose()`. New categories: `SLOT_IO` (per-slot inputs and
  outputs) and `PLAN_OUTPUT` (shape info of every native output).
- All diagnostics go through `DspDiagnostics` (ADR 0078), not ad-hoc printing.
- `SameDiff.compareExecutionPaths(placeholders, outputs)` returns a `PathComparisonReport` of diverging slots with
  max absolute difference and L2 norm. It is the first step for any DSP regression.

**Implementation state:** Implemented; SmolDocling output on the DSP path matches the standard path.
