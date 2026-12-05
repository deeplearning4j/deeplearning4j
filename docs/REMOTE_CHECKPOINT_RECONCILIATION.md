# Remote changes versus the frozen reference checkpoint

## Fixed comparison points

- **Local reference S:** `7aa4bafea62a3403ec36fcf5bfa4db61b0479ea9`
  (`checkpoint: freeze validated backend references before lowering`).
- **Fetched remote R:** `3c916912a68292eaa8e8eb3213e73f800b82796c`,
  `origin/ag_new_release_updates_2` at the time of analysis.
- **Common ancestor B:** `38a0c9af22f18b44faca51e8e9e0066e1676f2ce`.
- Histories diverge by **15 local commits / 192 remote commits**.

This is read-only inventory and focused semantic analysis, not a numerical
qualification of R or a resolved merge candidate. No merge, rebase, force-push,
build, test, or native/Java implementation edit was performed during this analysis.
The attempted alternative checkpoint-branch push was cancelled before execution;
no such remote branch was created. The original branch push remains rejected
until histories are reconciled.

### Which diff means what

`git diff B R` isolates the actual remote branch delta: **871 files,
78,000 insertions and 25,843 deletions**.

`git diff S R` compares two evolved trees: **2,256 differing files**. It is not
an inventory of 2,256 new remote changes. In particular, a local-only file absent
from R is not necessarily a file the remote deleted. Examples:

- `OwnedOutputShapes.h` exists only in S; R did not delete it from B.
- `math/cuda_fast_math.h` exists unchanged in B and R; its reappearance in an
  S-to-R comparison is not a new remote addition.
- B-to-R changes nothing under `graph/kernelspec` or `include/memory`; preserve
  the snapshot's I1/I2 and newer memory infrastructure rather than replacing
  those directories with R.

## File-level breakdown of the actual remote delta

| Group | Files | What is in the patch |
|---|---:|---|
| Native library (`libnd4j`) | 472 | Runtime/ownership/replay, mathematical kernels, views, thread partitioning, CUDA launches, RNG, attention, quantization, and native build changes |
| Java/model/codegen/resources (`nd4j`, `deeplearning4j`, `codegen`, `resources`) | 182 | SameDiff gradient/cache ownership, deallocation/workspaces, recurrent/speculative decode, import/API changes, Word2Vec and generated binding/API updates |
| `platform-tests` | 176 | Regression coverage and reference formulas, benchmark/validation scripts, test configuration and diagnostics |
| ADRs, CI, release and root POM | 34 | 24 ADR files plus CI/release/backend configuration changes |
| Remaining build/contrib/project metadata | 7 | Build scripts, version updater and local project metadata |
| **Total** | **871** | These counts do not classify every file as an independent behavioral change |

The fetched history is **not just profiling**. Instrumentation is present, but
many of the same files also change execution or mathematical results. The broad
history includes fixes already addressed independently in the snapshot; that
reduces the genuinely new work, but does not make a whole-file replacement safe.

## Semantic packets

### 1. Profiling and diagnostics — relatively separable

- `execution/cuda/CudaGraphHandle.cu`: graph-node/module census (42 added lines in
  B-to-R).
- Native decode/frozen replay: phase/inter-step timing and logits diagnostics.
- Triton IR dump configuration and benchmark/validation reporting.

Review these as isolated hunks. Native decode and replay files containing timing
also contain state, stream, argument-table and ownership changes. A file with a
profiling addition is not necessarily profiling-only.

### 2. Compiler/runtime configuration — behavior and cache effects

- `BenchmarkConfig` and `BenchmarkConfigApplier` stop overriding some warp/stage
  choices and distinguish compilation policy from a preset's tuning knobs.
- `SameDiff` and `GenerationPipeline` gain/use compilation-policy APIs so
  selecting a mode does not reset explicitly applied tuning.
- Remote build/test POMs retarget CUDA **12.9 to 13.1**.
- `CudaConfiguration.cmake` / `buildnativeoperations.sh` introduce **dev/release
  compute profiles**. The interpretation of selectors such as `all` changes;
  release profiles include a wider architecture set.

These are not log-only changes. Keep the validated local backend/compute selection
until a retarget is explicitly chosen. Do not inadvertently invalidate the CUDA
compiler cache by adopting profile defaults during a merge or comparison run.

### 3. Native correctness and performance

Focused review found these substantive families:

- Grid-aligned CPU thread ranges and reduction chunk bounds.
- CUDA block/thread launch argument fixes and sorting rewrites.
- Pivoted linear algebra, BLAS layout, GEMM output initialization and gradients.
- Repeated-index scatter, gather bounds, dynamic partition/stitch.
- Segment identities/accumulation/gradients, reduction races, scans and norms.
- Logical view indexing, independent temporaries and complete output writes.
- RNG/state transitions, dropout masks/backprop, Poisson/Gamma sampling.
- GRU/SRU gradients, layouts and state ownership.
- Activation, clipping and loss-gradient semantics.
- Special functions, including incomplete-gamma domain behavior.
- Images/NMS, quantization/FP4/FP8 and Word2Vec optional inputs/iterations.
- Attention/decode/sampling state and accepted-prefix behavior.

One small, concrete remote correction is in
`loops/cuda/transform/transform_same.cu`: the launch changes from
`<<<launchDims.x, launchDims.x, launchDims.z, ...>>>` to
`<<<launchDims.x, launchDims.y, launchDims.z, ...>>>`. This path is B-identical in
S; it is not merely diagnostic work.

The snapshot already has same-purpose solutions for deterministic scatter,
dropout contracts, empty/product-gradient segments, incomplete gamma and
column-major batched GEMM. Reconcile those implementations and their tests; do
not assume identical intent means identical rounding, view or ownership behavior.
For example, the remote segment policy changes accumulator semantics and remote
incomplete-gamma code changes the small-positive-parameter domain.

### 4. DSP, array ownership and replay — highest-risk overlaps

| Area | Remote delta | Snapshot protection to retain |
|---|---|---|
| Frozen buffers/cache owners | Per-plan pin accounting, collected-owner cache abandonment and released-owner handling | Separate address pins from object lifetime, retain through teardown migration, and retain identity through notification publication |
| Capture auditing | Slot-level `replayStable` evidence | Handle-owned per-output coverage, real alias/address/span proof and actual fused final-write targets |
| Streams/cross-device copies | Frozen replay stream selection and DSP-stream draining for host reads | Publication of **ordinary asynchronous source-read completion**, not only temporary sources |
| Triton capture/cache | Consolidated baked argument tables and cached/generation-keyed alias preflight | Preallocation-ready and consumption retirement before freeing argument tables; capture ownership and argument generation discipline |
| Attention | Fully masked rows, causal alignment and dropout gradients | Typed CPU accumulation, bounded PV normalization, auxiliary-output independence and exceptional-value contracts |

A concrete integration incompatibility needs special care:

- R's `NativeDynamicShapePlan.cpp::releaseFrozenPin` calls `removeFrozenRef()`
  **while holding `g_frozenPinMtx`**.
- S's final ref drain in `DataBuffer.cpp::removePlanRef` can execute `delete this`;
  the destructor then notifies the frozen-pin registry under that same mutex.
- Combining R's lock placement with S's deletion/notification protocol can
  deadlock. This is a source-backed **integration hazard**, not a reproduced
  standalone-R runtime failure. Preserve the local lifetime handoff and release
  outside the registry mutex when reconciling this packet.

Remote absence of a newer snapshot-only lifetime helper is not, by itself,
evidence that the remote introduced a deletion or regression.

### 5. Java/model behavior — not just benchmark wrappers

Actual B-to-R hunks include:

- `SameDiff.java`: invalidate/rebuild the gradient function when loss variables
  change; native cache ownership and collected-graph lifetime handling.
- `BaseDataBuffer` / `DeallocatorService`: preserve cleanup registration and
  service queued releases without sleeping an entire large GC window.
- `GenerationPipeline.java`: ownership of an embedding-table copy, recurrent
  commit flags and speculative/prefix-state handling, in addition to compilation
  configuration and diagnostics.
- ModelOpt/NVFP4 weight-only import/quantization/operators and mixed-storage GEMM.
- API/codegen and Word2Vec argument/optional-input fixes, plus gradient validation.

Check these with the native ABI, owner lifetime and model state packet, not as
independent Java formatting changes. Generated bindings must come from the
matching presets and native build; they are not independently authored fixes.

### 6. Tests, documentation and release tooling

Remote regression tests are useful integration assets, not proof that our resolved
candidate passes them. Some classes are remote-only and must be incorporated with
the changes they test. Preserve local ownership/capture/type assertions instead
of selecting one test version wholesale.

**ADR numbering collision:** R adds different documents numbered 0123–0127
(weight-only GEMM, compute profiles, TRT-LLM parity, random state, mixed-storage
GEMV), while S uses those numbers for the lowering design. The filenames differ,
so Git can carry both without a text conflict, but numbering/cross-references need
reconciliation. Keep both decisions and repair their identifiers/references;
this is not a reason to discard either design history.

## Mechanical merge preview

`git merge-tree --write-tree --name-only S R` computed an unreferenced preview
object only. It did not alter the worktree, index or branch refs. Its expected
conflict exit is not a build/test failure.

It reports **246 conflict paths**:

- 178 native-library paths;
- 38 ND4J paths;
- 21 platform-test paths;
- 9 version-updater/release/project-metadata paths.

This is a mechanical conflict inventory, not 246 independent bugs. The semantic
packets above are the useful work units. A textually clean merge is also not proof
of semantic safety.

## Integration and milestone plan

The snapshot makes reconciliation recoverable; there is no need to discard the
remote history or create a substitute checkpoint branch. Recommended approach:

1. Keep S as the immutable reference and make a normal, non-rewriting merge of
   the two histories only when integration is requested. Never replace the local
   tree with R wholesale or resolve every conflict using one side.
2. Separate diagnostics/docs/test assets from behavior and backend retargeting.
   Preserve both ADR histories while resolving numbering. Do not silently retarget
   CUDA or compute architectures.
3. Reconcile small independent kernel/thread/launch corrections, then overlapping
   math/layout families, Java/model contracts and the DSP/lifetime packet.
   Preserve the snapshot's validated invariants while incorporating remote intent.
4. Build only after a coherent source packet is ready, using the matching full
   native+preset+bindings command. No clean/cache clear or partial make build.
5. Record each candidate's **actual commit and own test receipts**; compare against
   the frozen reference. Existing receipts were recorded on a dirty tree at
   `d505b1d`, and S now freezes that source lineage. They are not automatically
   passing results for a merged tree.
6. After correctness, run the required 250-token mode/model performance checks
   under comparable configuration/clock conditions. Earlier unpinned observations
   do not establish a formal pinned-clock regression gate.

### Regression packets

- **Thread/launch/sort:** launch-invariance/sweep and sorting-length tests.
- **Math/layout:** SVD/input immutability, BLAS/layout/tensor gradients, indexed
  updates, segment semantics, special functions, views and sentinel outputs.
- **RNG/dropout/RNN:** seeded/state tests, dropout/alpha backprop, GRU/SRU and
  relevant attention gradients.
- **Lifetime/capture:** owner-release cases, focused compute-sanitizer retirement
  checks, real non-peer multi-GPU packet, view/native-only capture and metadata
  freezing checks.
- **DSP:** output isolation, full concurrency, core batch and all five explicit
  staging faults; no feature/mode bypasses or new peer restrictions.
- **CPU:** all-dtype softmax/MLIR/oneDNN and attention/loss/reduction checks.
- **Vulkan:** native/preset/bindings install, eager and strict replay parity for
  changed lowerings, plus the three KernelSpec catalog methods.
- **Models:** Qwen/LFM2 configuration and reference-prompt correctness, original
  SmolDocling output/replay, then the four-mode 250-token throughput sweep.

The I1/I2 receipts (`248b3362`, `befaa953`) are catalog/metadata scope, not whole
kernel or TPU numerical qualification. Retain the lifetime/DSP/model receipts
and their stated skips/auth/clock limits when comparing future candidates.

## Evidence and audit limits

Primary captured git evidence under this session's process-output directory:

- `proc-1077.log`: B-to-R inventory, numstat and remote commit list.
- `proc-1078.log`: runtime/ownership patch; `proc-1079.log`: native kernel patch.
- `proc-1080.log`: Java/model patch; `proc-1083.log`: tests/build/ADRs patch.
- `proc-1087.log`: non-applied merge preview and conflict inventory.
- `proc-1084.log`, `proc-1085.log`, `proc-1088.log`: scoped three-way examples.

Two read-only DL4J investigators supplied runtime and kernel analyses. Their
claims were checked against primary diff/source evidence, including pin-drain
locking, local final deletion, thread-grid partitioning and CUDA launch arguments.
Java/build/doc examples were reviewed directly by the parent. This is a complete
path inventory with focused high-risk hunk review, not an exhaustive correctness
review of every changed line or a newly run remote/candidate test suite.
