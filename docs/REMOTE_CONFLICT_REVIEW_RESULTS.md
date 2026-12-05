# Contextual conflict-review results

## Status and scope

All **12 read-only cohorts returned**. The primary path-record counts match the
assignment inventory: **11 + 15 + 9 + 21 + 39 + 25 + 31 + 27 + 9 + 26 + 3 + 30 = 246**.
The parent independently counted the primary table rows with Kompile grep.

This closes the **initial opinion-collection pass**, not hunk-level merge approval
or candidate validation. Reports explicitly identify partially inspected large
patches and transitive dependencies. No implementation changes, applied merge,
builds, tests, benchmarks or push occurred. HEAD remains the frozen reference:

- S: `7aa4bafea62a3403ec36fcf5bfa4db61b0479ea9`
- R: `3c916912a68292eaa8e8eb3213e73f800b82796c`
- B: `38a0c9af22f18b44faca51e8e9e0066e1676f2ce`

See `REMOTE_CONFLICT_REVIEW_ASSIGNMENTS.md` for every path's primary owner and
`REMOTE_CONFLICT_REVIEW_BRIEF.md` for the injected constraints and review contract.

## Decisions (2026-10-14)

The user delegated every open call, with these constraints: no performance or
functionality loss, no dtype narrowing, no leaks, and every fix tested. Each call
below follows the recommendation in the cited section unless it says otherwise.

1. **Gather out-of-range indices: zero-fill (R ADR 0128).** One policy for gather,
   gather_nd, embedding lookup, Triton and Vulkan. gather_bp skips invalid
   contributions. Retire S's clamp tests and `clampGatherIndex` comment contract.
   - Why: zero-fill gather is the exact adjoint of S's own skip-out-of-range
     scatter, so forward and gradient agree. R's Vulkan lowering is already built
     around it. It is a published ADR. Both policies write every output, so neither
     loses functionality.
2. **RNG: the composed packet in the disputed-semantics section.**
   - Take R's Philox block, unsigned `relativeInt`/`relativeLong`, and the 52-bit
     `relativeT<double>`.
   - Keep S's device-state capture advancement, single active-generator `set_seed`
     and root/node gradcheck snapshot. Route R's execution-generator seeding into
     S's one-generator-per-context model.
   - Keep S's bounded `CounterSampling` and feed it Philox.
   - Move every S old-hash copy to Philox: `token_sample_semantics.h`, Vulkan
     `:16706` and `:20343`, and the eight Java mirrors (pointed at
     `PhiloxReference.java`). Re-pick the three seed-picked tests.
   - Retire R's ADR 0126 random-slot capture exclusion and amend ADR 0126. That
     exclusion is the "disable capture to avoid the bug" pattern and it splits
     captured islands, which costs replay performance.
   - Fix the Vulkan seed sign extension. Add the random_shuffle permutation test
     and a retry-reproducibility test for a random op that fails mid-way.
3. **Local CUDA target: option (a).** An empty `libnd4j.compute` keeps S's `auto`
   resolution (sm_86 SASS plus PTX). R's `release` profile is CI-only, and `dev`
   stays available when asked for explicitly. This keeps today's ccache entries
   valid and avoids doubling device-code compile work.
4. **ADR numbering: renumber S's unpublished 0123–0127 to 0135–0139** and repair
   all citations outside `ADRs/`. R's 0123–0134 are published history.
   - Done on S (uncommitted): files renamed with `git mv`, 385 in-cluster
     references and 19 code/test citations rewritten (the 18 counted earlier plus
     `release/aws/test_release.py:2242`, added during the Azure work). In this
     document, S-side "ADR-0123…0127" citations written before this decision mean
     the new 0135…0139.
5. **Replay mode: R's `SegmentReplayMode` enum.**
   - D2: report DIRECT_COMPILED distinctly. Assertions that mean "replaying"
     accept MONOLITHIC, COMPOSITE and DIRECT_COMPILED.
   - D3: return SLOT_BY_SLOT during the slot-by-slot phase instead of falling
     through. Report what actually executes.
6. **Flash attention precision: FP32 scratch on both paths.** With-scores and
   logits-only stay bit-identical and follow accumulate-wide, round-once. Keep S's
   fail-closed shared-memory admission, with R's 48 KB `stageRows` shrink as a
   performance path under it. Check the scratch is capture-safe under replay.
7. **Segments: option (b), widened.** Adopt `segment_semantics.h` as the shared
   CPU+CUDA policy, port R's `segmentIndicesValidate` signature to every caller,
   port the `segment_softmax` validation, and reconcile the two `segment.cpp`
   rewrites by hand. Keep S's wide accumulators.
8. **`fused_rms_norm_swiglu`: S's rank ≥ 2 contract and S's DOUBLE-widening
   backward.** R's `AggregateType` backward would narrow a mixed DOUBLE operand.
   Check the Java wrapper and codegen for rank-3 assumptions first.

Further calls made under the same mandate:

- **Query mask: R/Keras semantics**, ported into S's `FlashAttentionHelper`.
  Multiply the output by `qMask`, mask `eps` in the backward, and drop R's
  `synchronizeExecStream`. Gated by a CPU/CUDA forward and gradient parity test
  with a partially masked query batch.
- **Frozen-executor count: moved onto the native plan cache (implemented).** Neither
  S's leak-upward count nor R's GC decrement survives. The cache that holds a frozen
  plan carries one unit until the cache is destroyed; see "Frozen-executor count" in
  the merge contracts below.
- **KV test helpers:** merge the two into one.
- **PReLU:** take R's two-dtype dispatch and checks, and add an AccT scratch
  accumulator for `dLdA`.
- **JacobiSVD guards and the random_shuffle unsigned fix:** take them.
- **`DL4JResources.java`: untouched.** Only the GitHub Actions storage moved to R2.
  Public model downloads stay where they are.
- **MPS:** no deleted helper is restored. Every one was a host loop, wrong, a stub,
  or (for the five real Metal activations) texture-limited to 16384 elements and
  blocking. The compute-bound MPS kernels stay. Wider Metal coverage goes through
  the multi-lowering framework in todo #36. See "Follow-up audit: MPS helpers
  deleted in 7aa4bafea6".
- **Leftovers:** delete the ignored `release/azure/target` and `__pycache__`
  directories after inspecting them.

## Detailed per-path opinions

Each cohort's complete table, origin commits, recommendations, confidence,
regression requirements and limits are retained in its local transcript artifact.
The prefix is:

`/home/agibsonccc/.kompile/conversations/c6a7a362-0479-4ce0-95e2-994b32e9b03c-background-`

Append the ID below and `/tool-results/0001-task.txt`. These are **local review
artifacts**, not Git-tracked test receipts or evidence that a merge passed.

| Cohort | Primary paths | Artifact ID | Principal recommendation |
|---|---:|---|---|
| A — arrays/lifetime | 11 | `59d3d0a2-8616-4da8-b68d-6a9b11536bf8` | Combine remote logical-copy/content-stamp/external-shell fixes with local object lifetime, source-use ordering and exception-safe ownership. |
| B — DSP lifecycle | 15 | `067d1477-097b-4c88-bc9a-22a65924fcf3` | Keep local per-output capture proof and lifetime protocol; add remote output selection, semantic-layout reuse, footprint publication, workspace failure propagation and handle pooling coherently. |
| C — Triton | 9 | `6b99b25d-100b-42f5-88ae-7c0376e00652` | Preserve pipelining/coalescing/row slicing/component program ranges and cached preflight, while retaining strict native math, storage boundaries, module leases and retirement. |
| D — Vulkan | 21 | `f82e39e3-acae-4156-a7a6-0ad0841307e1` | Reconcile barriers, typed traits/ABI, geometry, RNG and lowered equations inside the broader local recorder/runtime; do not replace large files wholesale. |
| E — numerical contracts | 39 | `26ef2412-f3f7-49e5-bb6f-4c1f267d3785` | Reconcile actual native arithmetic/layout/dtype definitions; retain local bounded typed attention/softmax and ownership while adding missing remote mathematical fixes. |
| F — indexing | 25 | `b8b9d5e9-d8d0-4002-918d-9bfe65237b25` | Gather bounds and scatter arithmetic are genuine semantic disagreements; retain validated-write ordering and views while preserving remote ordered-update performance. |
| G — scans/layout/images | 31 | `624763df-7950-489e-9580-7cceb8f960d6` | Combine remote grid/launch/indexing hardening with local bounded thread teams, wide accumulators and stream-safe scratch; keep device-only scans and fast sort/top-k paths. |
| H — RNG/native decode | 27 | `8b50bd37-a35e-4040-8163-51a80198b8cb` | One coherent RNG/recurrent/sampling contract; preserve remote prefix/history/copy optimizations and local fail-closed commits, masks, layouts and shared orchestration. |
| I — Java graph | 9 | `5b480006-7369-4163-8a51-9b4564175ec1` | Reconcile native release/status and Java owner/lease protocols as one packet; add loss/gradient/control-flow/rename fixes without losing local output and RNG ownership. |
| J — Java array/ABI | 26 | `90e683fb-7727-4ae2-a880-109f0c9e6317` | Preserve native per-op empty identities, owned scalar cleanup and mixed gradient contracts; add remote release claims/rounding/context validation and regenerate bindings. |
| K — models/performance | 3 | `96b7e7cc-f959-458d-a13d-3f23f53288f8` | Keep remote prefix/recurrent/tuning gains; reconcile retryable repair leases, retained recurrent-control inputs, constructor changes, embedding ownership and optimizer cleanup. |
| L — tests/build/release | 30 | `d72bd621-6e1d-432c-8884-3630bac7219b` | Union genuinely stronger tests, reject weaker accuracy gates, preserve multi-version lane identities, and explicitly decide toolchain/targets and ADR numbering. |

These are source-backed recommendations. A row accounted for is not a guarantee
that all surrounding unchanged/local-only hunks were exhaustively audited.

## Remote performance improvements to preserve

Reviewers traced mechanisms and original commits rather than assuming all remote
changes are profiling-only or that the local implementation always wins:

- **SERIAL_FMA loads:** stride-base hoisting, pipelined chunks, selective B
  coalescing and narrower admitted programs, while preserving ascending-K FMA.
- **RMSNorm producer rows:** avoid replicated loads and reconstruct pure producer
  subranges; retain native pair sums and selected computation/storage types.
- **Replay argument tables:** one consolidated captured copy where all islands
  share the capture and no live gap can change bindings; preserve pinned source,
  module, allocation-ready and consumption lifetimes.
- **Replay preflight:** skip alias/wiring walks only under coherent generation,
  address, shape/extent and drift proof. Stable addresses alone are insufficient.
- **Output selection:** avoid materializing/gathering KV or intermediate outputs
  that the actual caller does not read; do not skip the underlying computation.
- **cuBLAS handles/workspaces:** reuse retired handles per device without CUDA
  calls from TLS destruction; maintain calling-thread authority and bounded Java
  wrappers; propagate required workspace allocation failures.
- **Logical view copies/content stamps:** copy the view's own elements rather
  than an unrelated parent allocation; validate immutable quantization scales by
  object/content generation rather than repeatedly scanning them.
- **Model execution:** separate compilation policy from tuning presets, avoid
  automatic listeners requesting all activations, reuse the correct policy-width
  plan, select accepted-prefix checkpoints and perform exactly-once scalar state
  commits when admitted.
- **Device execution:** retain nonblocking device scans/sort steps and remote
  launch-grid/strided-write fixes; retain local wide accumulators and retirement.

Historical remote commit/ADR evidence includes projection-pair and alias-preflight
reductions, avoided recurrent-state copies and the 27B MTP throughput increase.
The reviewers did not rerun those measurements or inspect every raw profiler
trace. GB10/CUDA 13.1 results are not current-host CUDA 12.9 qualification, and a
composite speedup must not be attributed to one file.

## Non-mechanical contracts to resolve

1. **Object lifetime, pins and wrapper reclamation.** R's registry-locked frozen
   decrement is valid in its original lifecycle; S can delete on final drain and
   re-enter that registry. Combine plan-specific ownership with S's strong lifetime
   handoff and release/deletion outside the locks. Java shell/registration cleanup,
   workspace borrowed storage and GPU event ordering remain separate obligations.
2. **Observable native cache release and dispatch/status ABI.** S can disarm an
   owner after a void native free refuses live leases. R reports refusal. Adopt a
   coherent declaration/preset/Java owner outcome; never lose retained ownership.
   Java/native dispatch values also differ: S 3 is frozen-constant, R 3 is
   slot-by-slot and 4 is frozen-constant. All backend adapters/assertions must agree.
3. **Capture/argument ownership.** R's slot-wide replay-stable classifications do
   not replace S's per-output evidence. Preserve actual fused final writes and
   observable auxiliary outputs. Baking argument rows, cached preflight, live gaps,
   module residency and source-read publication must obey the same schedule.
4. **RNG and reseeding.** Philox, execution-context state, device replay state,
   seed-zero behavior and gradient-check snapshots must form one transaction.
   Applying both entry scopes independently risks double advancement or competing
   generators. Do not make capturable random kernels live-only to hide this.
5. **Gather/scatter and numerical precision.** R zero-fills invalid gathers; S
   clamps them. Do not combine contradictory tests blindly. Scatter/reduction
   storage order versus wider accumulation also changes answers. Establish the
   native contract and make CPU/CUDA/Vulkan/import/gradient paths agree.
6. **Attention/normalization.** Preserve S mask roles, mixed operand gradients,
   optional bias outputs and bounded auxiliary-independent computation while
   incorporating R causal/query-mask/dropout and recorded-forward corrections.
7. **Failed MTP lease retirement.** S can null a repair binding in `finally` even
   when close fails. R's retryable transaction is valuable. Integrate all scalar,
   scalar-repair and batched-repair bindings and every cleanup caller together.
8. **Clean-text model hazards.** Constructor ownership additions need the S-only
   testing factory updated too. Materialize the recurrent-control input before
   retained-map identity checks, keep it alive through borrowers, and reset it
   safely after an execution failure. Preserve exact manifests, current-prompt
   refill, no-candidate/stop/text semantics and partial-preparation ownership.
9. **Vulkan traits/cache and barriers.** Trait bits 28/29 mean different things
   in the two lineages. Assign distinct combined meanings and update all consumers
   and cache identities. Preserve both queued TRANSFER→TRANSFER dependencies and
   transfer-to-HOST visibility. The SPIR-V disk-cache literal is B `v2`, S `v4`,
   R `v5` (R jumped `v2`→`v5` in `3c916912a6`; R never used `v3`/`v4`). Neither
   literal describes the combined lowering, so the merge needs a fresh `v6`; see
   the parent cache-ABI finding below.
10. **Toolchain/compute and test acceptance.** Retargeting CUDA or changing the
    resolution of `all` can invalidate compiler-cache entries despite an unchanged
    command line. Get an explicit toolchain/resolved-target decision. Keep strict
    accuracy assertions: the inspected remote TF32 15% policy must not replace
    local 90%, equal-length and nonempty requirements. Legitimately corrected
    oracles are not inherently weaker tests.

## Parent audit findings and corrections

- Confirmed S disk-cache mismatch: `TritonGraphBackend_cache.cpp` hashes v4 but
  writes metadata v2. Task #34 tracks the root correction using one ABI identity,
  to be fixed before candidate validation. This metadata defect is not evidence
  that stale binary acceptance occurred.
- **Three-way cache-ABI check (`git grep` at B/S/R).** Triton: B used `v2` for
  both the key hash and the metadata line. R `0db143187b` moved both to `v3`,
  meaning "libdevice helpers inlined after linking". S moved only the hash, to
  `v4`. S's own comment defines its `v3` as "FP contraction no longer reaches
  linked libdevice bodies" and `v4` as "libdevice bodies inlined". So the literal
  `v3` names two different compiler pipelines, and R-`v3` PTX was not built under
  S's strict-contraction rule. The Triton reader never parses `cacheAbi`; the key
  hash carries the ABI plus `buildInfo()`, so the stale `v2` metadata is provenance
  only. Combined fix: a fresh `triton-disk-cache-v5` in the hash, with the metadata
  written from `TRITON_DISK_CACHE_ABI` instead of a literal (as
  `VulkanSpirvDiskCache.cpp` already does), and a comment recording both
  histories. Vulkan SPIR-V: B `v2`, S `v4`, R `v5`, merged `v6`. The Vulkan reader
  does validate `cacheAbi`, `loweringAbi` and `nativeBuildInfoHash`.
  `VULKAN_PIPELINE_BLOB_ABI` is `v1` on both sides. The `vulkan-spirv-disk-cache-v3`
  literal in `tools/mobile/tests/test_sdx_multitarget_bundle.py` is a packaging
  fixture that SDX tooling does not validate, so it is harmless.
- Confirmed S Java free/disarm sequence and its integration obligation by reading
  `SameDiff.freeNativePlanCacheHandle`; successful/refused native release must be
  distinguished before disarming cleanup.
- Confirmed S dispatch-code 3 and checked pin/deletion/notification source rather
  than relying only on agent summaries.
- **Rejected a provisional numbering suggestion:** cohort L mentioned 0130–0134
  as a possible renumbering range subject to namespace inspection. Fixed-R
  `git ls-tree` proves all five numbers are already occupied. Do not adopt that
  range. Preserve both ADR histories and choose an actually unused range with
  all citations repaired; no renumbering has been performed.

## Follow-up audit: disputed native semantics (contracts 4 and 5)

Report-only Claude Code follow-up, parent-verified against source at the fixed refs.
It reused cohort F/G/H/I/J artifacts `b8b9d5e9`, `624763df`, `8b50bd37`, `5b480006`
and `90e683fb`.

- **Gather out-of-range indices: user policy decision.** S `helpers/cpu/gather.cpp:52-60`
  documents one clamp contract for gather/gather_nd on CPU, CUDA and Vulkan. Every
  output is written, and negatives clamp to 0 because import wraps them first.
  R ADR 0128 lines 108–121 choose zero-fill (TensorFlow GPU semantics) on CPU, CUDA
  and Vulkan. Vulkan ignores `checkIndices` and always zero-fills, since a device
  kernel has no error channel. B was inconsistent (ADR 0128 lines 27–33), so neither
  side preserves a real legacy contract. Both policies are total functions: no
  uninitialized or partial output either way.
  - The merged tree must apply one policy across gather, gather_nd, embedding
    lookup, gather_bp (clamp-endpoint accumulation vs skipping invalid
    contributions), Triton and Vulkan. The losing test family must be retired, not
    kept alongside.
  - Cost note: keeping clamp means reworking R's Vulkan gather lowering, which was
    rebuilt around zero-fill.
  - Context: S's pairing (clamped gather plus scatter that skips out-of-range rows,
    S `scatter.cpp:165-166`) matches JAX's defaults. R's pairing matches TF-GPU.
- **Scatter accumulation: keep S's accumulator, add R's traversal (high confidence).**
  - Both sides fix B's lost-update race with index-ordered application.
  - S `helpers/cpu/scatter.cpp:167-184` folds duplicate rows in
    `AccT = AggregateType<Y>` and rounds once to storage; this is the
    libnd4j-math-kernels accumulation rule.
  - R `helpers/cpu/scatter.cpp:121-123` has each thread walk the indices in turn
    over the storage-typed `z` buffer, so every update rounds through storage. In
    cohort F's HALF example (2048 + 1 + 1) S gives 2050 and storage rounding gives
    2048.
  - Merge: keep S's fold and import R's `O(sliceLen x indices)` grouped traversal
    and raw-buffer execution.
  - Adopt R's ADR 0128 gradient formulas and the two-zero gradcheck rule
    (ADR 0128:144-145, ADR 0129); neither depends on accumulator width.
  - New Vulkan work: ADR 0128's Vulkan scatter recipe combines in storage type, so
    keeping S's policy needs an AccT fold before the single store.
- **R `scatter_nd` clears its output before validating (confirmed).**
  `generic/transforms/scatter_nd.cpp:39` calls `output->nullify()` before the
  rank/shape `REQUIRE_TRUE`s, so a rejected call leaves a zeroed output. S validates
  before seeding and leaves the output untouched on rejection. Keep S's ordering.
- **RNG: compose rather than choose; not the open policy fork the report claimed.**
  - Generator: S's `RandomGenerator.h` has no Philox at all (no `git grep` match at
    S or B). R `e2ae7b1544` adds `philoxBlock` keyed by the (root, node) state and
    keeps `rewindH`. That is a draw-quality fix (ADR 0126 records B's lag-1
    correlation of −0.0475) that S lacks. Adopt it.
    - Verified (2026-10-14): R's `philoxBlock` (R `RandomGenerator.h:338-359`) is
      textbook Philox4x32-10 per Random123: multipliers `0xD2511F53`/`0xCD9E8D57`,
      Weyl key bumps `0x9E3779B9`/`0xBB67AE85`, 10 rounds, with the round output
      words in the right order. `xoroshiro32`/`xoroshiro64` keep their names (the
      bindings expose them) but now return Philox words 0 and 1:0.
    - R also changes `relativeT<double>` from the widened float draw to a 52-bit
      fraction of the 64-bit word (R `:107-113`).
  - **S memory-safety bug that R fixes, needed whatever happens to Philox
    (verified).**
    - S's `relativeInt`/`relativeLong` and the `relativeT<int>`/`relativeT<LongType>`
      specializations cast to the signed type before comparing with the maximum
      (`RandomGenerator.h:139-148`, `:314-315`, `:323-324`). The comparison is always
      true, so roughly half of all draws come back negative.
    - `random_shuffle` uses those draws directly as `% (i + 1)` swap indices
      (`cpu/randomShuffle.cpp:41`, `:66`, `:129`; `cuda/randomShuffle.cu:67`, `:111`,
      `:124`, `:208`). A negative `j` writes before the buffer, or indexes the TAD
      list negatively.
    - B has the same code, and `HAS_UINT64` is defined in every all-types build.
    - R compares unsigned (R `:309-323`), which does not depend on the generator.
      Take it even if Philox were deferred, and add a shuffle test that checks the
      output is a permutation over many seeds.
  - **Old-hash copies S added that R cannot know about (verified).** Taking Philox
    without moving these makes CPU/CUDA, Vulkan and the Java references disagree for
    the same seed:
    - `ops/declarable/helpers/token_sample_semantics.h:111-131`: `tokenSampleUniform`
      is documented as bit-identical to
      `RandomGenerator(rootSeed, kTokenSampleNodeState).relativeT<float>`. CPU and
      CUDA `token_sample`, `sampling_penalties` (the XTC gate) and Vulkan
      `token_sample` all call it. Rewrite it on top of the shared Philox block.
    - Vulkan has three copies of the old hash in S. `VulkanOpLowerings.cpp:7985` is
      B's site, which R rewrites (R `:10104`). `:16706` (RANDOM `uniformAt`) and
      `:20343` (token sample) exist only in S. The comment at `:16688` also assumes
      `relativeT<double>` is the widened float, which R changes.
    - Java mirrors in platform-tests: `TokenSampleReference.java:93-102`,
      `CounterSamplingMirror.java:102`, `TruncatedNormalRedrawTest.java:235`,
      `DropoutFamilyContractTest.java:71`, `TestAttentionDropoutBiasBackward.java:276`,
      `VulkanF64MathExpansionTest.java:1096`, `VulkanGeneralOpCoverageTest.java:541`
      and `VulkanMultiDeviceTest.java:132`. R rewrote its own copy of that last file.
      Point all of them at R's `PhiloxReference.java` instead of keeping eight inline
      copies.
    - Tests whose seeds were chosen for their draw value must be re-picked:
      `TestTypicalPAndXtcSampling.java:666`, `VulkanTokenSamplerParityTest.java:692`
      and `CompositeSamplerNoCandidateTest.java:420`.
  - **Samplers: keep S's bounded `CounterSampling` and feed it Philox (verified).**
    - S caps rejection loops: Knuth 64 draws, PTRS 32 attempts, Marsaglia–Tsang 16
      attempts (`random_ops.h:170-173`). Counters are laid out as `j * n + e`, and
      Vulkan mirrors the same budgets (`VulkanOpLowerings.cpp:17281-17285`).
    - R's `random_samplers.h:79` and `:125` loop `for (;;)` with no bound.
    - Marsaglia–Tsang accepts at least ~95% of proposals, so S's cap biases about one
      element in 10^20, and the Knuth/PTRS caps are comparably remote. The cap is
      what lets CPU, CUDA and Vulkan share a fixed draw layout and fixed-trip loops.
    - Before merging, re-target R's `LegacyPoissonGammaSamplerTest` and
      `LegacyRandomOpsReferenceTest` to S's sampler, or record which distributional
      assertions they make.
  - Capture: S keeps random slots inside CUDA graph capture. Each generator owns
    device-resident copies, and a captured one-thread kernel applies the same
    `rewindH` the host applies eagerly, so every replay draws fresh samples with no
    host wait (`graph/RandomGeneratorDeviceState.h:31-65`,
    `NativeDynamicShapePlan.h:794-818`). Only host-side generator users stay live:
    get_seed, set_seed, random_crop and non-vector random_shuffle.
  - R ADR 0126 (lines 5–6, 64–66, 143) instead makes `isCapturable()` reject every
    slot that draws random state, keeping it as a live gap per replay, with the
    `SlotRandomStateScope` and `drawsRandomStateFor` machinery that exists only at R.
  - Both fix the same B bug (replays repeated the capture's draws). R's exclusion is
    the "disable capture to avoid the bug" pattern AGENTS.md forbids, and it splits
    captured islands.
  - Recommended packet:
    - Philox from R, device-state capture advancement from S.
    - S's single active-generator `set_seed` with `randomStateHostWritten`.
    - S's exact root/node gradcheck snapshot over R's seed rewind.
    - R's execution-generator seeding (`InferenceSession`/`DynamicShapePlanExecutor`),
      routed into S's one-generator-per-context model.
    - Retire R's random-slot capture exclusion and amend R's ADR 0126 (decided:
      decision 2).
    - Fix the 64-bit sign extension of the seed constant on Vulkan
      (ADR 0126:116-118) and feed Vulkan the execution generator (R calls this open
      work).
  - Unresolved by either side: generator state after a random op fails mid-way.
    This needs an explicit retry-reproducibility test.
  - Report correction: it called S's machinery "SlotRandomStateScope-equivalent".
    That class is R-only; S uses `RandomGeneratorDeviceState`.
  - Parent resolution (2026-10-14): R's parallel random-state machinery is retired
    everywhere.
    - Found surviving in the merge:
      - R's `if (drawsRandomState()) return false;` in `isCapturable()`, which would
        fail `DspRandomOpReplayTest` and `DspAttentionDropoutReplayTest` and split
        islands;
      - a `drawsRandomStateFor` override on `dot_product_attention_v2` with no
        definition, which would not link.
    - Removed:
      - `drawsRandomState`, `resolveRandomState`, `randomStateResolved_` and
        `DeclarableOp::drawsRandomStateFor`;
      - the `DspExecutionRandomScope` blocks in the CPU, CUDA and Vulkan JNI plan
        entries;
      - `graph/DspExecutionRandom.h` and `graph/impl/DspExecutionRandom.cpp` (R-only).
    - Kept S's mechanisms: argument gating through
      `OpDescriptor::setRandomStateArgumentGate` and
      `NativeSlot::resolveArgumentGatedRandomState`, and the
      `requireBoundRandomGeneratorForSlot` guard.
    - "R's execution-generator seeding routed into S's model" means binding, not
      copying:
      - `DynamicShapePlanExecutor` restores S's direct
        `setPlanRandomGenerator(Nd4j.getRandom()` native state`)`. R's
        `seedContextRandom`/`takeContextRandom` round trip read the context generator
        back after every execution, and after a replay that is a `pullLocked`
        `cudaStreamSynchronize`.
      - `NativeExecutionBinding.begin/completeNativeUse` no longer seed and take the
        binding context. `autoregressive_decode` draws from its own op context
        (`config->randomGenerator`), so the take would have overwritten the advance
        `Nd4j.exec(op)` made to `Nd4j.getRandom()`.
      - `InferenceSession.execWithThreadRandom` keeps R's fix (session contexts had
        clock-seeded generators) but binds through
        `DefaultOpExecutioner.bindRandomGenerator`/`releaseRandomGenerator` instead of
        `setRngStates`/`getRngStates`.
    - Rewrote ADR 0126 (Status, generator binding, capture, seeds, consequences,
      references) and ADR 0089's "Random slots" section to S's model.
    - The generated `Nd4jVulkan.java` still carries `drawsRandomStateFor` until the
      Vulkan build regenerates it.
- **External-input records (parent resolution, 2026-10-14): one record, both
  recorders.**
  - The cohort B merge took R's `ExternalInputRecord` (shapeInfo, offset,
    bufferBytes, special, buffer) and kept S's `recordLastExternalInputAddresses`,
    which assigned S's fields (lengthInBytes, dataType, order, shape, valid,
    residentDeviceAddress). It did not compile. Made to compile as merged, it would
    still have been wrong in three ways:
    - S's recorder reset every record after R's recorder had run, erasing the
      `buffer`/`special` identities that the next call's
      `rebindExternalInputAliases` compares;
    - the duplicated dirty-bitmap clear and pointer copy in `execute()` and
      `executeSteadyState()` cost an extra O(slots) memset per call;
    - `markExternalInputVariable` checked only the variable/placeholder flags
      (`isDeviceManagedExternalInput(extIdx, nullptr)`). That lost S's match of the
      recorded resident address against registered device-managed state and KV
      scatter buffers, so such an input would get a duplicate staging buffer: a
      whole KV cache.
  - Resolution:
    - R's record gains `residentDeviceAddress`; dataType, order and shape still come
      from `shapeInfo`.
    - `recordExternalInputs` (R) stays the canonical recorder and calls
      `recordLastExternalInputAddresses`, which now refreshes only the address
      fields (`lastExternalInputAddrs_`, `lastExternalInputDeviceAddrs_`, `special`,
      `residentDeviceAddress`).
    - `execute()` calls it again after `homeWritableStateOnConsumerDevices`.
      `DataBuffer::migrate` keeps the object but moves `special`, so records taken
      before homing name freed memory, which `getEffectiveExternalAddress` would
      report and the next rebind would see as a change.
    - `markExternalInputVariable` uses
      `isDeviceManagedExternalAddress(extIdx, record.residentDeviceAddress)`, a
      superset of both checks.
    - S's `createStagingFromRecord` is removed; it had no callers, and R's
      `ensurePlaceholderStagingFromRecord` covers it.
- **Capture audit in the CAPTURE_SLOT diagnostic (parent resolution, 2026-10-14).**
  - `NativeDynamicShapePlan.h` resolved to S's `CaptureAuditEntry`: one
    `CaptureOutputCoverage` per output, read through `hasReplayStableOutputs()`.
    `NativeDynamicShapePlan_cudagraph.cu` kept R's read of the `replayStable` bool,
    which no longer exists, so CUDA did not compile.
  - The diagnostic now calls `hasReplayStableOutputs()`. It is true only when every
    output has a coverage proof, so it never reports more than R's bool did.
    Nothing else in libnd4j, nd4j or platform-tests reads `replayStable`.

## Follow-up audit: cohort L tests, CI and ADRs (contract 10)

Report-only Claude Code gap audit, parent-verified against source at the fixed refs.

- **TF32 acceptance (confirmed): keep S.**
  - S `TestDspValidation.java:1382-1400` asserts nonempty token arrays, a match
    rate of at least 0.9, and equal lengths.
  - R lowers the requirement to 0.15 whenever TF32 is on
    (`requiredMatchRateAgainstFp32`, R:172-174, used at 461, 1001, 1244 and 2060)
    and drops the length and nonempty guards.
- **Staging/D2D introspection: merge both checks.** S's managed-passthrough
  exclusion and R's uncached-variable fast-path check are independent.
- **Memory assertions: adopt R.** Per the report, B/S's `testTrimImpactOnDecodeMemory`
  and `testPerPhaseMemoryTracking` only log. R adds real gates:
  `LIFECYCLE_RETENTION_PER_CYCLE_BYTES` = 32 MiB (R:1540) and
  `STEADY_RETENTION_TOLERANCE_BYTES` = 64 MiB (R:1604).
  - Open: R backs these on `InGraphKvDecoderInputs`, while S has
    `InPlaceKvTestInputs`/`isOnnxMhaInPlaceKvCache`. Whether they are the same KV
    abstraction is unresolved and must be settled before taking R's memory-test
    rewrite.
- **Vulkan/workspace test matrices: no conflict.** R never touched those directories
  apart from the already-conflicted `NativeMultiBackendWorkspaceTest.java`. S's 21
  new test files are clean additions. The 1052-line S hunk was checked only at
  numstat level.
- **Serde test: adopt R wholesale.** It is a lossless JUnit 5 migration plus a
  `@TempDir` leak fix and a new low-precision-constant `dup()` test.
- **CI CUDA lanes: the 12.6/13.1 retarget is shared, not an R-only decision.**
  Correction to contract 10: the parent diff of B→S `release/azure/release-plan.json`
  shows S made the same 12.9→12.6 (base) and 12.9→13.1 (newer) lane renames as R.
  The only R-only CI change is replacing the x86_64 literal `-Dlibnd4j.compute=8.6 9.0`
  with `-Dlibnd4j.compute.profile=release` (ADR 0124 at R, enforced by
  `build-platform.py` `cuda_architecture_contract()`). The arm64 lane keeps the
  literal `12.1`.
  - Per R's `CudaConfiguration.cmake:888-903`, `release` builds sm_80/86/90/100/120
    SASS plus compute_120 PTX on CUDA 12.9/13.1, and sm_80/86/90 plus compute_90 PTX
    on CUDA 12.6.
- **Local default CUDA target changes under R: user decision, AGENTS.md compute rule.**
  The parent traced both CMake resolvers.
  - S: empty `libnd4j.compute` becomes `auto` (S:1311-1313), which resolves to
    `-gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86`
    (S:966-969).
  - R: empty `libnd4j.compute` uses `SD_COMPUTE_PROFILE=dev` (R pom:96,
    cmake:910), which builds SASS for every distinct local GPU and no PTX
    (R:1003-1045). On this host (RTX 3070 Ti 8.6 + RTX 4090 8.9) that is sm_86 +
    sm_89. The "86 + PTX" baseline is used only when no GPU is visible.
  - Taking R's CMake unchanged therefore silently changes the canonical local CUDA
    target. It roughly doubles device-code compile work for every future CUDA
    translation unit, and its nvcc command lines will never match today's ccache
    entries.
  - The first post-merge build is near-full regardless, because R changes widely
    included headers (`RandomGenerator.h`, `DeclarableOp.h`,
    `NativeDynamicShapePlan.h`). The lasting cost is the per-TU architecture count.
  - Options:
    - (a) keep today's resolved local target as the empty-value default, with R's
      `release` profile for CI only;
    - (b) explicitly accept R's `dev` default.
- **ADR inventory (verified).**
  - S 0123–0127 (lowering cluster) collide with R 0123–0127 (weight-only GEMM,
    CUDA compute profiles, TRT-LLM parity ops, random state, mixed-storage GEMV).
  - R also occupies 0128–0134. The lowest range free at both refs is **0135+**.
  - Correction to the report: S's cluster is not self-contained. A parent
    `git grep` finds 18 citations outside `ADRs/` at S:
    - native source: `KernelExpr.h:94` and `KernelExprMlirEmitter.h:80` (headers),
      `TritonGraphBackend_compile.cu:742`, `NativeDynamicShapePlan.cpp:10030`, and
      a runtime error string at `StableHloKernelExprEmitter.cpp:118`;
    - two `platform-tests/pom.xml` comments;
    - eleven test files.
  - R's cluster is cited by R ADRs 0041, 0089, 0122 and 0130 and by 9 non-ADR
    files (including `WeightOnlyGemm.h/.cu`, `CudaConfiguration.cmake`,
    `buildnativeoperations.sh` and `libnd4j/pom.xml`).
  - Recommendation: renumber the unpublished S cluster to 0135–0139 and repair all
    S citations. R's cluster is published history.

## Follow-up audit: cohort G scans, images, sort and NMS

Claims marked (report) come from the gap audit and were not re-read by the parent;
everything else was checked against S source.

- **CUDA image resize uses the wrong base address for offset views (live bug in S).**
  - Bilinear (`image_resize.cu:133,137`), nearest (`:286-287`) and bicubic
    (`:612-613`) take `getDataBuffer()->specialAsT<T>()`. That is the raw device
    allocation (`DataBuffer.h:713-715`) with no view offset.
  - `NDArray::specialBuffer()` adds `offset() * sizeOfT()` and migrates the buffer
    to the current device (`NDArray_core.cu:106-128`).
  - The op wrappers pass `reshape(...)` views (`generic/images/resize_*.cpp`), so a
    slice of a batched tensor reads and writes from the start of the parent
    allocation. The nearest path also takes its pointers before `prepareSpecialUse`
    (`:286-291`).
  - Area (`:710-713`) and crop-and-resize (`:961-965`) already use
    `specialBuffer()`.
  - Bilinear and bicubic also index densely (`pOutput[x * channels + c]`, comment
    "this works only with 'c' direction"), so the offset fix alone does not cover
    strided views. R's rewrite does both.
  - Resolution: take R's buffer handling for all three paths, keep S's
    `PointersManager` temporaries. Area/bicubic weight-table arithmetic was not
    audited line by line.
- **CUDA segment mean/sqrtn force input and output to one type (contract
  inconsistency).**
  - S `segment_ops.cuh:700-748` instantiates forward kernels on (input dtype,
    indices dtype). Every kernel casts input and output to the same `T`
    (`:187-193`, `:326-327`, `:378-382`).
  - `segment_mean` allows integer inputs and float-only outputs
    (`segment_mean.cpp:86-89`), but its shape function copies the input dtype
    (`:78`). Integer input therefore either fails output-type validation or, with a
    caller-supplied float output, writes integer bit patterns into a float buffer.
  - (report) S's CPU path dispatches on output dtype and casts operands, so this is
    a CPU/CUDA parity gap. Not established whether B had it before S's
    consolidation.
  - R reads indices into one int64 sequence (`segmentReadIds`), templates on value
    types only and gives mean/sqrtn an independent output type
    (`SEGMENT_OP_FLOAT_OUT`, new `segment_semantics.h`).
  - The two CUDA designs cannot be spliced hunk by hunk. Choose (a) add an output
    type to S's kernels and fix the shape function, or (b) take R's file and
    header whole. Either way add CUDA tests with integer input and float output for
    mean and sqrtn, sorted and unsorted.
- **CPU sort ABI guards (S lacks R's fixes).**
  - `sortTad` (`NativeOps.cpp:1186-1189`) has no empty check, and `sortTadGeneric`
    divides by the TAD length (`specials_single.hpp:569-570`). A zero-length sort
    dimension divides by zero.
  - S has no equivalent of R's `pairedSortHasWork` (throw on length mismatch,
    return on empty) for `sortByKey`, `sortByValue`, `sortTadByKey` and
    `sortTadByValue`. These JNI entry points bypass op validation.
  - Port both guards. Keep S's broader `SD_COMMON_TYPES` instantiation and its
    extra Mbw workspace functions. (report) S already fixed B's
    `sortTadByKey` → `sortTadByValue` dispatch bug.
- **Correction to the report: `bitonicSortStep.cu` has no live out-of-bounds access
  in S.**
  - The report says the missing `ixj >= length` check reads past the array for
    non-power-of-two lengths.
  - All three callers (`NativeOps_sort.cu:51`, `:112`, `:172`) use
    `bitonicSortStep` only for nonzero power-of-two lengths up to 10M. Other
    lengths go to `bitonicArbitraryStep`. With `i < length` and `j < length`,
    `i ^ j < length`.
  - R's bound is defensive and harmless to take; it is not a correctness fix.
  - The real hazard is in the paired sorts, which index both arrays with `xLength`.
    R's `pairedSortHasWork` covers a shorter `y`.
- (report) `bitonicArbitraryStep.cu`: S keeps B's int-indexed warp-tiered launch.
  R's 64-bit slot indexing only matters past 2^31 elements. Optional.
- **(report) NMS is superseded in S.**
  - R's shape function runs NMS during shape inference to size the output exactly.
    S allocates `min(maxOut, numBoxes)`, runs NMS at execute time, narrows the
    output afterwards and rejects graph capture. Keep S; do not take R's
    shape-function hunk.
  - R fixes a multi-block race and a grid/block swap in
    `nonMaxSuppressionV2_`/`shouldSelectKernel`. Neither function exists in S,
    whose single-block `nmsSelectKernel` replaced them. No action.
- Still open in this cohort: `oesTad.cu` (R widens counters to 64-bit and threads
  `sharedBytes` through), `swapUnsafeKernel.cu`, Vulkan `image_suppression.cpp`, the
  CPU NMS helper and `segment.h` signature drift.

## Follow-up audit: Vulkan primary hunks (`VulkanOpLowerings.cpp`, `VulkanSegmentRecorder.cpp`)

B→R history for both files is two commits: `3c916912a6` (array contracts) and
`e2ae7b1544` (Philox). Claims marked (report) were not re-read by the parent.

- **Trait bits 28/29 (verified): keep S's, move R's.**
  - S: 28 = `UNREAD_BOOLEAN_ARGUMENTS`, 29 = `RUNTIME_PARAMS`
    (`VulkanKernelEmitterCatalog.h:770,789`). `RUNTIME_PARAMS` carries the
    token-sampler and optimizer-updater parameter buffers.
  - R: 28 = `DISPATCH_AXIS_ROWS`, 29 = `ZERO_INITIAL_OUTPUT` (R header `:531,535`),
    referenced at 6 sites (catalog `.cpp` 4, recorder 2).
  - Bits 0, 1, 5, 6, 30 and 31 are unused in S's `uint32_t` enum. Move R's two
    traits to 30 and 31. Every consumer uses the symbolic name, and no trait mask
    appears in the Vulkan cache sources, so this is a rename; the SPIR-V v6 bump
    covers any residual cache concern.
  - **Done (closing pass).** Only `DISPATCH_AXIS_ROWS` survives, at bit 30
    (`VulkanKernelEmitterCatalog.h:826`). `ZERO_INITIAL_OUTPUT` existed only for R's
    ordered slice-update schedule, which the merge retires (next bullet), so bit 31
    stays free.
- **LGAMMA: adopt R's lowering (additive).** S has no standalone Vulkan LGAMMA
  lowering; its `lgamma` hits are inside the IGAMMA prefactor
  (`VulkanOpLowerings.cpp:4987-5060`). R adds reflection, direct and Stirling
  ranges matching `sd_lgamma`. Needs a Vulkan LGAMMA accuracy test (0, negative
  integers, large x).
- (report) **IGAMMA/IGAMMAC: keep S** (series/continued-fraction split with native
  special-value order). If R's Poisson sampler is taken, port its
  `emitLgammaPositive` as a private helper without replacing S's IGAMMA path.
- **Gather follows the native decision.** S's Vulkan clamps at three sites
  (`:13558`, `loadClampedGatherIndex` at `:15712` used at `:15832` and `:18232`).
  R zero-fills via `select(inRange, value, 0)` citing ADR 0128. Change Vulkan
  together with CPU/CUDA once the gather policy is decided, never on its own.
  (report) R's literal-index form (`nd4j.gather_indices`, `nd4j.gather_squeezed`)
  is additive, but the DAG-side producer of those attributes was not found.
- **`convertScalar` i1/unsigned handling: equivalent, keep S.** S already zero-
  extends for unsigned or width-1 sources (`:469`, `:490`).
- **Scatter/slice update: take R's unified pattern, but carry the accumulator.**
  - R's `IndexedSliceUpdateToSpirv` covers `scatter_*`, `scatter_nd_*` and
    `get_rows_bp` with one invocation per slice position, rows applied in order and
    out-of-range rows skipped (R `:8302-8353`). Skipping matches S's CPU contract.
  - Each row loads the current storage value, widens it to `nd4j.accumulator_type`,
    combines and stores back (R `:8366-8380`), so it rounds per update like R's
    native path. That contradicts the AccT-fold contract kept in the
    disputed-semantics section.
  - Because one invocation walks all rows serially, the fix is local: carry the
    accumulator through the row loop in a register and store once. Then retire S's
    narrower `generalScatterCombine` (S `:26119`, call sites `:26509`, `:26757`)
    after checking S's admission gates still cover the same op set.
  - **Superseded (closing pass): S's GENERAL_STAGES scatter is kept and R's
    schedule is retired.** One invocation per slice position serializes every row of
    a slice, while S's GENERAL_STAGES already key-sorts and folds groups in parallel.
    The scatter family, `scatter_nd_*` and `get_rows_bp` all lower through
    GENERAL_STAGES: key sort, an AccT fold of repeated `scatter_add`/`scatter_sub`
    targets from +0 with one rounding, NaN-propagating max/min, and the
    `checkIndices` status word. `get_rows_bp` (and `embedding_lookup_bp`) has its own
    `GENERAL_GET_ROWS_BP` recipe: scatter_nd's zero base, a key sort over dimension 0
    and the AccT fold, as the CPU/CUDA `helpers::scatter` Add does. Removed from the
    worktree: `INDEXED_SLICE_UPDATE`, `IndexedSliceUpdateToSpirv`, its recorder
    policy and operand roles, the leftover `usesIndexedAccumulationSchedule` callers
    and `ZERO_INITIAL_OUTPUT`. The SPIR-V cache ABI moved v6 → v7 → v8 so that no
    shader from the interim ordered-traversal build is served.
- **CUMSUM_BP / BIAS_ADD_BP admission: adopt (additive).** S's `graph/vulkan` has no
  reference to either. (report) Whether R also ships matching emitters was not
  confirmed.
- (report) Softmax arbitrary-axis admission already exists in S. The
  `record.bufferSize` vs `exactLenBytes`/`currentLenBytes` split is untouched by R.
- **RNG consumers follow the RNG decision.** R's Vulkan random sites draw Philox
  blocks. Philox must land in `RandomGenerator` and every backend together, or
  CPU, CUDA and Vulkan draws diverge for the same seed. That includes S's two
  Vulkan-only old-hash sites (`:16706`, `:20343`) and `tokenSampleUniform`. For the
  sampler, keep S's bounded `CounterSampling` over R's unbounded loops. Both points
  are in the disputed-semantics RNG bullet.
- Not re-verified here: the Reduce3 tuple-reducer finalizer claim (cohort D's line
  citations).

## Follow-up audit: DSP lifetime, free status and replay-mode codes (contracts 1–3)

- **Native free ABI: S leaks a refused cache (verified). Take R's status return.**
  - S `freeNativePlanCache` is `void` and returns silently while leases remain
    (`NativeOps_dsp.cu:464-473`).
  - S `SameDiff.freeNativePlanCacheHandle()` (`SameDiff.java:4786-4798`) cannot see
    the refusal. It nulls the handle, disarms the one-shot owner and unregisters,
    so neither an explicit retry nor the GC path can free that cache again. Its own
    doc comment promises "retaining ownership if native teardown fails".
  - R returns 0 (refused) or 1 (freed), keeps the owner in
    `leasedNativePlanCacheOwners` on refusal and makes `Release.free()` retryable.
  - Compose: R's int ABI and retryable owner across every backend's
    `NativeOps_dsp` and `NativeOps.java`/`NativeOpsDsp.h`, plus S's postcondition
    check (`size() == 0 && pinnedCount() == 0` before delete, `:490-496`) inside R's
    `freeAbandonedNativePlanCache`.
  - D1 (answered and implemented, see the lifetime closing pass): R's GC path
    clears pin counts without checking for a live borrower. That is safe because
    every outstanding lease keeps the owner strongly reachable. The merged
    `freeAbandonedNativePlanCache` still checks the postcondition and fails closed.
- **DataBuffer frozen/lifetime refs: S is the base (verified that S has the
  machinery).**
  - S adds deferred owner release: `addFrozenRef`, `addLifetimeRef`,
    `removePlanRef`, `releaseForOwner` and `notifyFrozenPinTrackerOfOwnerRelease`
    (`DataBuffer.cpp:610-676`). An owner's free waits until frozen and lifetime refs
    drain.
  - (report) R keeps B's bare-atomic `removeFrozenRef()` and only scrubs its pin
    registry on destruction. Linking S's plan-side callers against R's `DataBuffer`
    would turn those refs into no-ops and bring back the original use-after-free.
    Layer R's `g_frozenPinCounts`/`releaseFrozenPin`/`holdsFrozenPin` on top of S's
    `DataBuffer`, never the reverse.
  - (report) Correction to cohort A: the lock-order deadlock it predicted between
    `g_frozenPinMtx` and `_deleteMutex` does not occur. Neither side holds
    `_deleteMutex` while touching the pin registry. The risk is the contract
    mismatch above.
- **Replay-mode codes: adopt R's enum.**
  - S returns a bare `3` for frozen-constant segments, gated on
    `!planLifecycle_.isSlotBySlot()`, and folds ready direct artifacts into
    `MONOLITHIC = 1` (`NativeDynamicShapePlan_gpubackend.cpp:209-233`).
  - R defines `SegmentReplayMode { NONE 0, MONOLITHIC 1, COMPOSITE 2, SLOT_BY_SLOT 3,
    FROZEN_CONSTANT 4, DIRECT_COMPILED 5 }`. Its frozen-constant report is
    unconditional and direct-compiled is distinct.
  - (report) Every Java consumer uses the named `REPLAY_MODE_*` constants, so the
    renumber is mechanical. Update `DspPlanAssertions`, and fix the stale three-value
    comments in `DspHandle.java` and `NativeOpsDsp.h`.
  - Open (D2): report direct-compiled distinctly (R) or fold it into MONOLITHIC (S).
    Recommendation: distinct, now that the enum carries it; assertions that mean
    "replaying" should accept both.
  - Open (D3): S hides frozen-constant during the slot-by-slot phase; R reports it
    unconditionally. Recommendation: report what actually executes, so return
    `SLOT_BY_SLOT` during that phase instead of falling through.
- **Frozen-executor counter: R's GC decrement needs a safety check (verified).**
  - S increments and decrements `GLOBAL_FROZEN_EXECUTOR_COUNT` by hand. An executor
    collected without `close()` leaves the count raised.
  - The count is not just diagnostics. `hasFrozenExecutors()` makes
    `InferenceSession` skip `clearTADCache()`, because captured graphs may hold TAD
    device pointers (`DynamicShapePlanExecutor.java:121-135`). A leaked count only
    blocks TAD cache trimming; an under-count would free baked pointers (err700).
  - R wraps the count in `HeldCount`, which also decrements when the executor is
    collected. That is safe only if the executor's captured native plans die with
    it. If its plans can outlive it in the native plan cache, the GC decrement
    reopens err700. Verified: they do outlive it, so the count moved onto the cache
    (see "Frozen-executor count" in the merge contracts below).
- **MTP lease cleanup: take R's pattern (partly verified).**
  - S `releaseMtpRepairBindings()` nulls each binding in a `finally` even when
    `close()` throws (`InGraphKvState.java:269-284`), so a failed close can't be
    retried and the lease stays registered on its executor.
  - Only `GenerationPipeline.java:1760-1761` calls both cleanups. The boundary-failure
    path (`:3240`) and the paths at `:9449` and `:9516` call only
    `closeScalarTarget()`.
  - (report) S's `prepareBundledMtp()` allocates `MtpPreparedState` locally and drops
    a partly captured binding when capture throws. R fills a caller-allocated state.
  - Take R's retry-preserving `closeExecutionLeases()`, its call-site coverage and its
    caller-allocated preparation state.

## Follow-up audit: cohort E numerics, attention and linear algebra

Claims marked (report) were not re-read by the parent.

- **Path hazard.** `ops/declarable/helpers/cpu/svd.cpp` is identical at B, S and R.
  The BDCSVD work is in `helpers/cpu/svd.cpp`, with Jacobi in
  `helpers/impl/jacobiSVD.cpp` and Householder in `helpers/impl/hhSequence.cpp`.
- **SVD fixes S lacks.**
  - `HHcolPivQR` owns raw `_qr`, `_coeffs` and `_permut` pointers with no destructor
    (`hhColPivQR.h:32-40`). Each stack instance in `jacobiSVD.cpp` leaks.
  - `JacobiSVD::evalData` calls `hhSeg.applyTo(&_u)` / `applyTo(&_v)` whenever
    `_fullUV` is set (`jacobiSVD.cpp:343-344`, `:369-370`). When `calcU`/`calcV` is
    off, the constructor made `_u`/`_v` a single column (`:177-193`).
    `SVD::evalData` passes the caller's flags straight through (`svd.cpp:992-994`).
    `applyTo_` keeps the thin array because one dimension matches (the `&&` guard at
    `hhSequence.cpp:96`), then applies a full-size Householder sequence to it, an
    out-of-bounds block view. Port R's `if (_fullUV && _calcU)` /
    `if (_fullUV && _calcV)` guards by hand, since S rewrote the file.
  - Reachability (verified 2026-10-14): latent, not live today. The `svd` op forces
    `fullUV = false` when `calcUV` is false (`generic/linalg/svd.cpp:41`). BDCSVD's
    internal Jacobi call at `helpers/cpu/svd.cpp:727` is intentional and requests U/V
    whenever it requests full U/V. The `&&` guard is unchanged in R (R
    `hhSequence.cpp:110`), so the Jacobi guards are the only protection for any
    future caller.
  - `applyTo_` also writes into a temporary when it does resize, then deletes the
    temporary without copying back (`hhSequence.cpp:96-117`). R fixes this by
    assigning the resized array into `*dest` (R `:107-113`), and fixes `getTail`
    dropping the view offset (R `:86-100`) (verified).
  - (report) R-only numerical fixes: `perturb()`, `secularEq()` overflow,
    `deflation()` sign, `calcSingVecs()` zero-norm guard and the `calcSingVals()`
    iteration bound. R's `calcSingVals` assumes `DataTypeUtils::min_positive<float>()`
    is nonzero, but S still returns 0 and works around it at the call site.
    Coordinate with whoever takes `DataTypeUtils.h`.
- **CUDA Cholesky fails for n ≥ 33 in S (verified).** `adjustResultsKernel` launches
  with `n * n` threads per block (`lup.cu:1127`). Past 32×32 that exceeds 1024
  threads, so the launch fails and `checkErrorCode` throws. Take R's launch-dims
  version. (report) `inverse_` still uses thread-per-row
  `invertKernelLow`/`invertKernelUp` (`:43`, `:208`); R replaces them with a
  cuSOLVER `getrs` solve against the identity.
- **Fused LLM shape functions S missed (verified).** `fused_rope`, `fused_rope_bp`,
  `fused_mrope` and `vision_embedding_merge` still return the input's own shape info,
  strides and flags included (`fused_llm_ops.cpp:270`, `:298`, `:584`, `:625`). For a
  permuted or strided input, the dense-writing helper fills a layout the output
  descriptor does not describe. S fixed this pattern only for layer norm, bias-
  dropout-residual and SwiGLU-bp. Apply R's `denseShapeLike()` to the four.
  Correction to cohort E: `vision_embedding_merge` already exists at B, and R only
  fixes its shape function.
- (report) **Fused LLM helpers.** Both sides rewrote the same helpers. S checks
  layout with `strideDescendingCAscendingF` (C and F order); R's `isDenseRowMajor`
  only accepts C order and copies dense F-order inputs. Reconcile function by
  function with a C/F/permuted/offset/strided × mixed-precision parity matrix.
- **(report) Flash attention precision is a contract decision.** S's with-scores
  kernel rounds intermediates through the public T-typed buffer so with-scores and
  logits-only outputs match bit for bit. R uses FP32 scratch
  (`accumulatorScratch`/`AttentionWorkspace`) to avoid HALF/BF16 loss.
  Recommendation: run both paths through the FP32 scratch. They then stay identical
  and follow the accumulate-wide, round-once rule. Keep S's opt-in shared-memory
  admission (fail-closed `cudaFuncSetAttribute`) and use R's 48 KB `stageRows` shrink
  as a performance path under it.
- **(report) `dot_product_attention_v2` is an architectural fork.** S routes every
  case through `FlashAttentionHelper`; R keeps and fixes `AttentionHelper`. Both fix
  stale dropout seeds, through different RNG-declaration APIs, so the op follows
  whichever RNG contract wins. Keep S's `isAttentionBiasShape` fix (R lacks it).
  Before trusting S's backward, prove two things with tests:
  - the query mask never reaches the `P@V` output (S's backward drops its gradient);
  - `forwardMasked` broadcasts a `[batch, length]` mask across GQA heads for rank 4.
- **Query-mask semantics diverge (verified 2026-10-14; decided: R/Keras semantics,
  ported, see Decisions and the query-mask port section).**
  - S: `FlashAttentionHelper::forwardMasked` uses the query mask only to scale
    scores (`helpers/impl/FlashAttentionHelper.cpp:1060-1093`). It never multiplies
    the output, so a masked query row still gets a full softmax-weighted value
    vector.
  - R: `AttentionHelper` multiplies the output by the query mask, which is the Keras
    `Attention` contract (R `AttentionHelper.cpp:728-740`). The backward masks
    `eps` with it (R `:437`, `queryMaskCast`).
  - Recommendation: take R's semantics and port them into S's helper. In the
    forward, multiply the output by `qMask` and leave the scores unmasked by it. In
    the backward, mask `eps`. Drop R's `synchronizeExecStream` at R `:739` (no-sync
    rule). Add a CPU/CUDA parity test with a partially masked query batch, forward
    and gradient.
- **PReLU: take R's dispatch; the `dLdA` precision gap is on both sides
  (verified).**
  - Correction to the report: S rewrote much of `activations.cu` (79+/589−). The
    PReLU dispatch, though, is still B's single-type
    `BUILD_SINGLE_SELECTOR_TWICE(xType, ...)` (`:110`, `:216`). It reads `alpha` and
    `dLdA` as the input's dtype even though `yType`/`zType` are computed and then
    ignored (`:107`, `:209`).
  - S's descriptor admits that mismatch: input 0 is `ANY`, while `alpha` and the
    outputs are any float type, and `prelu_bp` has no dtype-equality checks
    (`generic/nn/activations/prelu.cpp:76-82`, `:157-167`). HALF input with FLOAT
    alpha reads the wrong values. FLOAT input with HALF alpha reads past the end of
    the alpha buffer. Integer input passes validation and then throws in the
    selector.
  - R dispatches on both dtypes with `BUILD_DOUBLE_SELECTOR(xType, yType, ...)`
    over `SD_FLOAT_TYPES` (R `:113`, `:221`) and computes in
    `promote_type<X, Y>` (R `:47`, `:127`). It restricts input 0 to floats and adds
    the `prelu_bp` dtype checks (R `prelu.cpp:142-148`). Take all of it.
  - Both sides still `sd_atomicAdd<Y>` into the alpha-typed `dLdA` (S `:181`,
    R `:184`, B `:180`). With HALF/BF16 alpha, every shared-axis reduction rounds
    per element. Add an AccT scratch accumulator and cast once.
- **(report) Equivalent on both sides, either version:** flash-attention WAR race and
  masked-row NaN guard, CPU masked-row decode, `thresholdRelu` (S moved it to
  `helpers/cuda/legacy/relu.cu`), the `lup.cu` `inverse()` registration and
  `PointersManager` cleanup, and the cuDNN/oneDNN copy-constructor-as-view fixes
  (S uses `ulike()`).
- **(report) oneDNN `batched_gemm`: keep S's per-entry alpha/beta ABI.** S adds the
  `sum` post-op only when beta is nonzero, so R's blanket `c->nullify()` is moot.
- Not reviewed: `fusedGQADecodeQuantised*`, line-by-line fused helper rewrites,
  `apply_sgd`, `weighted_cross_entropy_with_logits` and the platform `PLATFORM_CHECK`
  text.

## Follow-up audit: lifetime closing pass (D1, frozen count, MTP)

All findings below were checked against source. Each is marked "read" (code read) or "inferred".

- **D1, orphan teardown.** Both S and R rely on a Java invariant: every lease holder
  (pins, `NativeExecutionBinding`, parked frozen leases) is a field of a
  `DynamicShapePlanExecutor`, and that executor holds the `SameDiff` strongly. So a
  collected owner has no live borrower (read). Neither side checks this natively.
  The native wrappers differ (read):
  - R `NativeOps_dsp.cu:454-459`: `abandon(); delete cache;` with no shutdown guard
    and no postcondition.
  - S `NativeOps_dsp.cu:483-500`: shutdown guard; deletes only if
    `size()==0 && pinnedCount()==0`; otherwise logs and keeps the cache.
  - R `NativePlanCache.cpp:199-214`: `abandon()` sets `tl_teardownForCollectedOwner`
    around `clear()`. Its consumer, R `NativeDynamicShapePlan.cpp:9349-9358`, then
    migrates **no** protected weight buffer, because the collected graph's arrays are
    being freed concurrently by other deallocator threads. It also migrates only
    pin-proven buffers on every teardown. S has neither filter.
  - S's `ProtectedBufferLifetime` (`NativeDynamicShapePlan.cpp:246-276`) keeps alive
    only buffers this plan still pins. `releasePlanFrozenRefsForTeardown` (:355-418)
    retires destroyed pinned identities.
  - S's migration loop (`NativeDynamicShapePlan_cuda.cu:4288-4307`) still dereferences
    every remaining `protectedWeightBuffers_` entry, including unpinned ones
    (slot-by-slot plans; GC-orphan teardown). That is a use-after-free window
    (inferred; needs a test).
  - **Merged contract:** S's shutdown guard and delete postcondition; S's
    `ProtectedBufferLifetime`; R's pin-proven migration filter; R's collected-owner
    no-migration flag; one function name for `abandon`/`releaseOrphanedLeasesAndClear`.
  - **Gating test:** drop a frozen `SameDiff` without `close()` while its weights are
    freed (CUDA, compute-sanitizer memcheck), plus the existing owner-release tests.
  - **Implemented.** The plan side was already merged; only the native entry point
    needed work.
    - `ProtectedBufferLifetime` (`NativeDynamicShapePlan.cpp:267`) guards
      `releaseGpuIntermediates` (:9567).
    - Before `platformMigrateWeightsAndClearCaches()` (:9916), the pin-proven filter and
      the collected-owner flag prune `protectedWeightBuffers_` (:9904-9915).
      `tl_teardownForCollectedOwner` is set by `releaseOrphanedLeasesAndClear` through
      `setPlanTeardownForCollectedOwner`. That call is the only route into the CUDA
      migration loop (`NativeDynamicShapePlan_cuda.cu:4326`), so the loop no longer
      reads an unpinned buffer. This closes S's use-after-free window.
    - `NativePlanCache::releaseOrphanedLeasesAndClear` is the one method name; `abandon()`
      is gone.
    - Removed S's `releaseOrphanedNativePlanCache` from the CPU, CUDA and Vulkan
      NativeOps, `NativeOpsDsp.h` and `NativeOps.java`. It had no caller.
    - `freeAbandonedNativePlanCache` now carries S's shutdown guard and postcondition, and
      returns `int`:
      - 1: the cache is gone. It was destroyed, or left to process exit during JVM
        shutdown, or the handle was null.
      - 0: a plan or lease survived the teardown, so a borrower outlived its owner.
        Deleting the cache would leave that borrower dangling, so the cache is kept and
        the error context says why. S kept it silently.
    - On 0, `NativePlanCacheOwner.Release.deallocate()` throws `IllegalStateException`
      with the native message, and the cache stays counted (frozen count included). The
      DeallocatorService logs the failure at error level and retries the release.
    - **Tests:** `NativePlanCacheOwnerReleaseTest` covers the collected-owner path here.
      The explicit `free()` path and its -1 teardown-failure result are covered under
      "A failed plan cache teardown is not a lease" in the CUDA validation-run fixes.
      - `abandonedCacheIsDestroyed`: a real cache, and a null handle, both return 1.
      - `refusedReleaseKeepsTheCacheForRetry`: the native call is refused once through a
        `NativeOps` proxy. The test asserts that the exception carries the native
        message, that the handle and the frozen count are kept, and that the retry
        destroys the cache and returns the count.
      - CPU (2026-10-15, after the CPU native build): this class 2/2, plus
        `DspFrozenPlanTadGuardTest` 2/2. `SameDiffNativePlanCacheLifetimeTest` skipped
        3/3 by its CUDA-only assumption ("device memory is the CUDA backend's").
      - CUDA (2026-10-15, after the CUDA native build regenerated `Nd4jCuda`): this class
        2/2, `DspFrozenPlanTadGuardTest` 2/2 and `SameDiffNativePlanCacheLifetimeTest`
        3/3, all run with none skipped.
- **Frozen-executor count.** R's `HeldCount` (`HeldCount.java:29-98`, read) is its own
  phantom-reference unit that decrements when the executor is collected, uncoupled
  from plan teardown. The plan cache is per-`SameDiff` (R `SameDiff.java:154,4775`),
  not per-executor. So an executor collected without `close()` drops
  `GLOBAL_FROZEN_EXECUTOR_COUNT`, possibly to 0, while its captured plans stay in the
  cache. `InferenceSession.java:1282-1283` (R) then allows `Nd4j.clearTADCache()`,
  which frees TAD device pointers baked into replayable graphs (err700). Native
  `clearTADCache` checks no plan state (read).
  - S's manual `registeredAsFrozen` can only leak upward: safe, but it suppresses
    clearing forever for a leaked executor.
  - Explicit `close()` is safe on R: `freeNativePlanHandle` at :6473 runs before
    `unregisterAsFrozen()` at :6477.
  - **Merged contract:** release the frozen unit only when the plan's cache entry is
    torn down (or make `hasFrozenExecutors()` query live captured-plan residency), not
    on executor GC. Until then keep S's leak-upward semantics.
  - **Implemented: one frozen unit per native plan cache.** Native `unpinPlan` keeps an
    unpinned frozen plan cached with its captured graphs, and the graph's next executor
    replays it, so no executor event (close, reset, plan change, collection) may release
    the unit.
    - R's `NativePlanCacheOwner` keeps the count (`FROZEN_CACHES`). `Release.markFrozen()`
      counts a live cache once. The count drops only when the cache is destroyed: `free()`
      succeeded (`freeNativePlanCache` returned 1, no pins left), or the owner was collected
      and `deallocate()` ran `freeAbandonedNativePlanCache`.
    - `SameDiff.markNativePlanCacheFrozen(Pointer)` finds the owner of the borrowed cache,
      current or leased, by address and throws if the cache is not a live cache of the
      graph. The executor calls it once per borrowed cache (identity-compared
      `frozenRecordedCache`, so a reused address is not mistaken for a recorded cache) at
      both freeze points: `enterJavaFrozenState` and the native frozen/replaying phase
      sync after `executeNative`. The lock order (executor `nativeExecLock`, then the
      `SameDiff` monitor, then the owner's `Release`) is the one
      `getOrCreateNativePlanCache()` already takes.
    - Removed `GLOBAL_FROZEN_EXECUTOR_COUNT`, `registeredAsFrozen`, `registerAsFrozen()`,
      `unregisterAsFrozen()` and the four unregister sites (SESSION_RESET, PLAN_CHANGED,
      PAGE_RESET, `close()`). `hasFrozenExecutors()`/`frozenExecutorCount()` became
      `DynamicShapePlanExecutor.hasFrozenPlans()` (InferenceSession's guard) and
      `NativePlanCacheOwner.frozenCacheCount()`.
    - Deleted the dead classes: R's `HeldCount` and S's package-private
      `org.nd4j.autodiff.samediff.NativePlanCacheOwner` (SameDiff imports R's owner).
    - Cost: a graph that stays open with a frozen plan blocks TAD cache trimming for its
      lifetime. That is correct, because its plan can still be replayed. A closed or
      collected graph gives the unit back, so nothing leaks upward any more.
  - **Gating test:** collect a frozen executor without `close()`, then assert
    `clearTADCache` is still suppressed while the plan is cached.
    `DspFrozenPlanTadGuardTest` (CPU and CUDA) checks two things. First, an executor
    closed or collected without `close()` leaves the count raised, and the graph's next
    executor still computes correctly. Second, closing or collecting the graph returns
    the count. `SameDiffNativePlanCacheLifetimeTest` (CUDA) asserts the cache count in
    place of the executor count.
- **MTP binding leak (S, confirmed, read).**
  - `MtpPreparedState prepared` is local (`GenerationPipeline.java:6310`).
  - `repairBinding` (:6692-6697), `repairBatchBinding` (:6819-6823) and
    `scalarTargetBinding` (:2780-2784) store `failure.getBinding()` and rethrow
    without retrying `close()`, which `BindingCaptureException`'s documented contract
    requires (`DynamicShapePlanExecutor.java:341-397`). The partly captured repair
    bindings are then unreachable.
  - `releaseMtpRepairBindings()` (`InGraphKvState.java:269-275`) has a single caller,
    `GenerationPipeline.java:1761`. The three `closeScalarTarget()`-only sites (:3240,
    :9449, :9516) never release repair bindings from an earlier successful prepare.
  - **Merged contract:** caller-allocated prepared state (R's model); retry
    `failure.getBinding().close()` before rethrowing; release repair bindings at every
    teardown site.
  - **Implemented in the merged tree.** All three parts were checked against the code:
    - `generateFixedBuffer` allocates `MtpPreparedState` and hands it to
      `prepareBundledMtp`. Its `finally` moves both repair bindings onto the retained
      state, so a capture failure, or a later failure at that boundary, leaves the
      leases with an owner that releases them.
    - All three captures (repair, batch repair, scalar target) store the binding from
      `BindingCaptureException`, retry `close()` on it, and record a second failure as
      suppressed. `NativeExecutionBinding.close()` is idempotent, so the later teardown
      may close it again.
    - Teardown releases all three leases through `InGraphKvState.closeExecutionLeases()`
      at every site: the generation boundary, `suspend()`, `close()`, and
      `InGraphKvState.close()`.
    - `close()` releases the scalar-target lease before `decoder.resetSession()`, which
      rejects live bindings. The repair sessions come from the inference factory and
      are not in the decoder's session map, so their leases do not block that reset.
  - **Tests:** `TestInGraphKvStateExecutionLeaseRetry` covers the release retry: a failed
    close keeps every lease, and a retry drains all three. Capture-time retry is not
    tested: `BindingCaptureException` is thrown only when a binding's own cleanup fails
    while a capture is failing, and no fault hook exists for that.

## Follow-up audit: cohort G leftovers (sort, swap, NMS, segment headers)

- **`oesTad.cu`: take R.** S hardcodes `sharedSize = 32768` (:117). The only launch,
  `getSortTadLarge` (`LaunchDims.cu:638`), requests 33768 bytes, so S is safe today
  but tied to a second magic number. `__shared__ int xLength/xTadLength/numTads`
  (:119-121) truncate `LongType` lengths. R widens these and threads `sharedBytes`
  through.
- **`swapUnsafeKernel.cu`: take R.** S launches with
  `<<<launchDims.y, launchDims.x, ...>>>` (:122), but the `"swap_unsafe"` map entry is
  (grid, block, shared) (`LaunchDims.cu:179`). It is harmless at the 256/512 defaults,
  but setting `GRID_SIZE_SWAP_UNSAFE` above 1024 turns it into an invalid block size.
- **Arbitrary-length bitonic sort: take R's guard and the 64-bit rewrite.** S's
  non-power-of-two branch (`NativeOps_sort.cu:60-80`) has no length guard. For
  lengths in (2^29, 2^30], `int max` overflows to 2^31 (UB), the window loop runs zero
  times, and the array comes back **silently unsorted**. R's
  `requireSortableLength()` caps at 2^30 and throws.
- **NMS: keep S; drop R's NMS changes.** The cohort agent called R's Vulkan
  `nonMaxSuppression` dead code. That is wrong: R `image_suppression.h:31` declares
  it, and R's `non_max_suppression.cpp` calls it at :78 (shape function, re-running
  selection to size the output) and at :139. It exists to serve R's value-dependent
  shape function. S's design (value-independent upper bound, then `setShapeInfo`
  narrowing after a device-written count; CPU helper matches) replaces that shape
  function, so R's Vulkan helper and shape-function re-selection go together. R never
  touched the CPU helper.
- **Segment helpers: widens decision 7.**
  - `segment_semantics.h` (R-only) is included by CPU `segment.cpp`,
    `segment_softmax.cpp`, `sequence_mask.cpp`, CUDA `segment.cu`, `segment_ops.cuh`,
    `segment_softmax.cu` and `sequence_mask.cu`, not just the CUDA segment file.
  - R changes `segmentIndicesValidate` to `(..., LongType& previous, LongType& offending)`.
  - R adds segment-ID validation (rank, dtype, sortedness, range) to
    `segment_softmax` and `segment_softmax_bp`; S has none.
  - Both sides rewrote CPU `segment.cpp` (S −934/+467, R −1093/+291) and CUDA
    `segment.cu`.
  - Option (b) therefore means: adopt `segment_semantics.h` as the shared CPU+CUDA
    policy, port R's validation signature to all callers, port the `segment_softmax`
    validation, and reconcile the two `segment.cpp` rewrites by hand. Lean (b), more
    strongly now.

## Follow-up audit: fused LLM helpers, quantised GQA decode and resize weights

- **Fused GQA attention with scores (CUDA): confirms decision 6.** S stores the
  logit as `T` (`FlashAttentionHelper.cu:707`) and reads it back for the softmax
  (:735). It writes probabilities as `T` (:742), renormalizes through `T` (:769-770),
  and reads them back again for P·V (:781-782): three 16-bit round trips for
  HALF/BF16. R keeps logits and probabilities in an FP32 `accumulatorScratch` (from
  `AttentionWorkspace`) and casts only the public outputs. Port R's scratch. Check its
  capture safety under graph replay.
- **Online-softmax rescale race: equivalent fixes.** In `fusedAttention3DKernel` and
  `fusedGQADecodeKernel`, R adds `previousMax` plus a barrier; S makes thread 0 the
  single writer and broadcasts a `tileRescale`. Keep either; S's is simpler to audit.
- **Fully-masked rows: equivalent.** Both sides independently avoid exp(NaN).
- **Fused shape functions: equivalent fixes.** S forces dense C order with per-op
  helpers; R's `denseShapeLike()` keeps the source order. Keep R's
  `OP_vision_embedding_merge` addition to the selective-build guard.
- **New decision 8: `fused_rms_norm_swiglu` rank.** S allows rank ≥ 2 through a
  backend-neutral helper (`helpers/impl/fused_rms_norm_swiglu.cpp:70-72`). R requires
  rank 3, and its CPU kernel hardcodes `sizeAt(0)*sizeAt(1)`/`sizeAt(2)`. Recommend S's
  generic contract after checking the Java wrapper/codegen for rank-3 assumptions.
  Backward precision policy also differs: S widens to DOUBLE if any operand is DOUBLE;
  R uses `AggregateType` of the input.
- **Quantised GQA decode: keep S.** R left `kv_cache_quantize.{h,cpp}` and the
  `fusedGQADecodeQuantised*` path unchanged from B. S adds the backward-compatible
  ADR 0107 row-inline scale format (`scales == nullptr` means rowLen+4 int8 with a
  trailing FP32 scale). The format is produced and consumed only inside the generation
  pipeline (`QuantizedPagedKVCache`), not GGUF import, so there is no format conflict.
  R's coalesced `stageGqaDecodeRows` staging is a perf change to preserve; its comment
  says summation order is unchanged.
- **CPU resize degenerate-weight guard: keep S.** R `image_resize.cpp:733` multiplies
  by `DataTypeUtils::min_positive<float>()`, which is the literal `0`
  (`DataTypeUtils.h:409-411`), so the guard never rejects anything. S :688 uses
  `min<float>()` = 1.175494e-38 (:404-406).
- **CUDA resize view offset: take R (already recorded).** All five CUDA sites must use
  `specialBuffer()`.
- **R's bicubic rewrite (host-built Keys table, 2×1025 floats): accept only after an
  A/B check.** Compare numerically against TF `resize_bicubic` for align-corners and
  half-pixel modes. The `a` coefficient wiring and tap clamping were not verified.

## Follow-up audit: Vulkan producers, test helpers and Azure shards

- **Literal-index gather: no confirmed caller.** R's producer is
  `VulkanSegmentRecorder.cpp` (`gatherLayoutForSlot` R:1272-1343, emitted when
  `numIn==1` with indices in iArgs). The consumer is `GatherToSpirv`. No Java, C++ or
  import path found builds a one-input gather: `Gather.java` and internal `evaluate`
  callers always pass indices (negative search). Take R as-is and note the branch is
  unverified.
- **CUMSUM_BP / BIAS_ADD_BP: R ships a full feature, not admission alone.**
  - Catalog: `registerEmitter<biasadd_bp|cumsum_bp>` (`VulkanKernelEmitterCatalog.cpp:1143,1150`).
  - Lowering: `TensorGradientToSpirv` (`VulkanOpLowerings.cpp:4506+`), registered at
    :13305.
  - S and B have none of this. Clean add from R; corrects the earlier open item.
- **Reduce3 finalizers: real divergence.** S requires identical X/Y shapes
  (`VulkanOpLowerings.cpp:18954`, emitOpError) and walks both with one coordinate.
  R maps X/Y independently through `nd4j.reduce3_{y_axes,x_tads,y_tads,all_pairs}`
  (R :12727-12869), including broadcast and all-pairs. AccT policy is identical. Take
  R's lowering (a superset; S rejects rather than miscomputes) and gate it with
  Vulkan-vs-CPU parity on broadcast and all-pairs cases.
- **`InGraphKvDecoderInputs` (R) vs `InPlaceKvTestInputs` (S): overlapping, not
  duplicates.** Both target the in-place ONNX-MHA KV contract.
  - R routes every step through `DecoderInputBuilder`.
  - S hand-builds decode steps and asserts KV aliasing (`assertSame`).
  - Merge into one helper that keeps R's path for the general case and S's manual
    path plus the aliasing assertion for low-level regressions.
  - Then reconcile `TestDspValidation`, `TestNativeDecodeLoopRegression` and
    `TestVLMDecodeNaNIsolation` by hand; each has diverged in content on both sides.
- **Azure shards: no field differences beyond the excluded ones.** Full zero-context
  diff of `release/azure/release-plan.json`: lane renames plus R's
  `compute.profile=release` only. The plan has no storage keys. **Superseded:** S
  now deletes `release/azure/` entirely (see the storage section), so resolve R's
  edit to this file as a delete. Decision 3 no longer touches it.

## Follow-up audit: release storage (Cloudflare R2)

The user confirmed storage has moved to Cloudflare. Effect on the merge:

- The R2 migration predates the fork. B already has `release/github/R2-CACHE.md`,
  `migrate-cache-to-r2.{py,yml}`, `test_r2_cache.py`, `release-cache-contracts.yml`,
  and `release/aws/cloud-io.py` as the S3 transport for R2.
- All later storage work is on S: `.github/actions/retain-maven-payload/action.yml`
  (new), `_release-worker.yml` (+131), `publish-release-worker-artifacts.yml`,
  `migrate-cache-to-r2.{py,yml}`, `test_r2_cache.py`, `release/central/repository.py`,
  and the tokenizer publication workflow and scripts. R touches none of these
  files, so they merge from S unchanged. The exception is `migrate-cache-to-r2.{py,yml}`,
  which S now deletes because the migration is finished.
- R's CI/release edits contain no storage changes: CUDA lane selection through
  `change-cuda-versions.sh` in `run-tests.yml` and the two ZLUDA workflows,
  `cuda_architecture_contract()` in `release/aws/build-platform.py`, and plan
  diffs limited to the CUDA lane renames plus `-Dlibnd4j.compute=8.6 9.0` →
  `-Dlibnd4j.compute.profile=release`. No `actions/cache`, Azure Blob or plain-S3
  storage is added.
- Neither side changes a storage field in `release/{azure,aws,gcp}/release-plan.json`.
- Conflict that is not about storage: both sides loosened the same base test that
  asserted a single `build-deploy-*` dispatcher, even though B already had the
  compat and arm64-CUDA-13.1 wrappers. S's version in `release/aws/test_release.py`
  checks `uses:`, `runnerOverride` and `secrets: inherit`; R's versions in
  `test_release.py` and `release/github/test_worker.py` check `targetedRetry` and
  "no `steps:`". The merged test should assert the union.
- **Decided and done (2026-10-14, uncommitted on S):** the user confirmed all
  storage is on R2 and the Azure path was never used in CI. Removed:
  - `release/azure/` (the controller, `worker.sh`/`worker.ps1`, `cloud-io.py`,
    `maven-publish.py`, the plan, README and tests);
  - `migrate-cache-to-r2.{py,yml}`;
  - the `cacheMigration`/`cacheNamespace` dispatcher inputs and job.

  Changed:
  - The dependency-cache helper moved to `release/github/dependency-cache.py`, and
    `--client-id` is gone.
  - `build-platform.py` accepts only the `s3` and `gcs` compiler-cache backends;
    `azure` raises an error. Managed dependency snapshots require `s3`.
  - `prepare-worker.py` emits remote cache config only with `--r2-cache`.

  Kept on purpose:
  - `snapshotIdentityBackend: "azure"` (identity only; changing it orphans every
    ccache-L0 snapshot);
  - the `SCCACHE_AZURE_*` env scrub;
  - the sccache `gha,azure,s3` cargo features (compile-time; optional follow-up).

  Release tests pass: 172 OK with 1 skipped (github/gcp/publication-safety), and
  142 OK (aws). **Merge rules:**
  - Resolve every R edit under `release/azure/` as a delete.
  - Drop `"azure"` from any provider loop R's tests add.
  - Point R's helper references at `release/github/dependency-cache.py`.
- Not in scope: `DL4JResources.java:43` serves public model downloads from
  `dl4jdata.blob.core.windows.net`. The user confirmed only the GitHub Actions
  storage moved, so that file stays untouched.

## Follow-up audit: S-side release-test drift (found during the Azure removal)

Three release tests already failed at S itself, not because of the Azure work.
R's copies of the same tests still assert the old sources, so **S's rewritten
versions win for these methods in the merge**.

- `release/aws/test_release.py::test_zluda_cmake_scopes_rocm_to_amd_native_call_sites`
  read the six `graph/hip/*` files. S removed them deliberately in ADR-0123
  Phase 0 #11 (confirmed in ADR-0124 §F.1). The test now asserts that:
  - the six files are absent;
  - `SD_HIP` and `HipGraphBackend` do not appear in the replay factory, gpubackend
    or segment catalog;
  - `case ReplayBackend::HIP: break;` fails closed.
- `release/github/test_worker.py::test_macos_mps_sources_use_supported_metal_and_ndarray_apis`
  read MPS files that S deleted. S trimmed the MPS engine from 260 registrations to 5
  compute-bound ops (matmul, batched_gemm, conv2d, dot_product_attention,
  multi_head_dot_product_attention). The rationale is documented at
  `mpsUtils.h:62-65`: operands are copied through shared Metal buffers, so
  memory-bound helpers cannot beat native. The test now asserts that:
  - DECLARE/IMPL/CHECK agree on that set;
  - the blas/conv work thresholds are present;
  - the single batched `MPSMatrixMultiplication` and packed `rowBytes` are present;
  - every guard that still applies is kept.

  ADR-0113:323-324 keeps "kernels that beat the generic". The deleted MPS helpers
  were host loops, not kernels (see the MPS section below), so the trim satisfies
  that rule and ADR-0113 needs no amendment. R never touched the MPS sources.
- `test_macos_mlx_sources_match_the_pinned_mlx_api` caught a real macOS compile bug
  in S. `mps_conv.mm:73` `mpsConvPackedFloat(const NDArray*)` called the non-const
  `isEmpty()`, `dataType()` and `ordering()` (`NDArray.h:591,1559,1393`). It now
  takes `NDArray*`, following the 14b08a43f8 convention. The file is Apple-only, so
  there is no Linux ccache impact.

## Follow-up audit: MPS helpers deleted in 7aa4bafea6 (decision)

`7aa4bafea6` deleted 15 MPS source files (about 10.9k lines). Its commit message
records no reason. Every registration was checked at `d505b1d997` against the
native op it overrides, in six sub-audits.

Classes used below:

- **R**: real Metal work and correct.
- **H**: a correct host loop, with no Metal work.
- **W**: wrong against native.
- **S**: a stub, or attached to an op that does not exist.

MPS is on by default (`_useMPS{true}`), and the first usable platform helper wins
over native. Each restored helper would therefore replace the native result on
every macOS run.

| family | R | H | W | S |
|---|---|---|---|---|
| math (25) | 0 | 23 | 0 | 2 (`atan2`, `clip_by_value`: real ops are `tf_atan2`, `clipbyvalue`) |
| matrix (14) | 0 | 7 | 7 (gather reads INT64 indices as int32; pad is CONSTANT only; slice `-1`; strided_slice masks; repeat axis; concat dynamic axis; scatter_update has another op's ABI) | 0 |
| transform (10) | 0 | 2 | 8 (split reads num_splits as axis; space/depth channel order; batch/space rank-4 only; flatten drops inputs; permute ignores tensor perm; reshape of F-order input) | 0 |
| normalization + reductions (11) | 0 | 0 | 9 (batchnorm axis/flags; layer_norm axis; all 7 reductions ignore tensor axes and full-reduce) | 2 |
| activations (19) | 5 (relu, sigmoid, tanh, elu, silu) | 3 | 5 (softmax/log_softmax axis; prelu shared axes; relu6 ceiling; thresholdedrelu default) | 6 (name mismatch or legacy-transform dispatch) |
| rnn + sorting (14) | 0 | 1 | 13 (lstmCell reads Wc as bias; gruCell uses `0.1f` for recurrent weights; sort/argmax/argmin axis; unique indices; in_top_k and bincount dtype confusion) | 0 |
| comparison, elementwise, image, loss, embedding (earlier pass) | 0 | some | most (no broadcast, so output unwritten; `where_np` polarity; pooling reads an unuploaded texture or never writes; losses read weights as labels; onehot args swapped; resize NCHW vs NHWC) | conv/pool bp stubs |

The five R activations are not usable either. Each one:

- copies the input into an unused `MTLBuffer`;
- uploads the tensor as a `length x 1` texture;
- commits and blocks on `waitUntilCompleted`;
- returns with the output unwritten when there is no device.

Metal 2D textures are limited to 16384 pixels wide, so any tensor over 16384
elements fails. Below that size, the native loop takes microseconds against two
allocations, two copies, a texture upload and a blocking GPU round trip.
Memory-bound helpers cannot beat native through shared-buffer copies
(`mpsUtils.h:62-65`).

**Decision: none of the 15 files is restored.**

- Restoring W or S helpers would change correct macOS results to wrong ones.
- Restoring H or R helpers would replace the parallel native loops (and Accelerate
  vForce) with slower single-threaded or blocking paths.
- The MPS engine stays. Its compute-bound kernels stay: matmul, batched_gemm,
  conv2d, dot_product_attention and multi_head_dot_product_attention.
- Wider Metal coverage belongs in the multi-lowering framework, as a Metal/MPSGraph
  lowering that fuses whole segments. That is where elementwise and normalization
  work can beat native on Apple GPUs. The hooks already exist: `GEM_METAL`,
  `IslandCapturePolicy::forMetal()`, `MetalReplayHandle`, and ADR-0137 §1.7/I15.
  This work is scheduled with the lowering double-check (todo #36). Its parity
  oracle is the native CPU op, per ADR-0136.
- `release/github/test_worker.py::test_macos_mps_sources_use_supported_metal_and_ndarray_apis`
  already asserts the current five-op set, so it does not change.

## Follow-up audit: helpers deleted in 7aa4bafea6 (non-MPS)

The checkpoint commit `7aa4bafea6` deleted about 90 helper files outside `mps/`.
R touched none of them, so a restore would be conflict-free. Each group was
checked against the op it claims to accelerate. **Nothing is restored.**

- **Relocated with full functional continuity:**
  - `graph/hip/*`: never compiled, since nothing defines `SD_HIP` (ADR-0136 §F.1).
  - cuDNN `simple_rnn.cu`: replaced by `static_dynamic_rnn.cu`.
  - `platform/vlm/**` (14 files): replaced by the portable `generic/nn/vlm_ops.cpp`;
    the 8 VLM declarations are unchanged.
  - Java `OnnxExporter.java`: moved behind the `OnnxExportProvider` SPI to the
    Kotlin exporter in `samediff-import-onnx`.
  - `OnnxExportConfig.kt`: moved to nd4j-api as Java.
- **Wrong results**, each with the defect named in the engine's own header comment:
  - ARM Compute: sin/cos are Taylor approximations; `dequantize` uses the wrong
    algorithm; `linear` reads a missing weight; `top_k` returns the predicate.
  - cuDNN: `layernorm` (batch statistics), `activations_extended` (wrong formula).
  - MLIR: every reduce, conv/pool, normalization, matmul, xw_plus_b, image and
    shape lowering.
  - `cuda_fast_math.h`: removed with the `__expf` precision fix in
    `linear_attention_decode.cu`.
- **Orphaned:** no declarable op exists under the registered name. This covers
  oneDNN deconv1d/global_pooling/hardswish/pooling1d/shuffle/dense/`*_bp` eltwise;
  cuDNN flash_attention (a permanently declining stub), global_pooling and
  instancenorm; Accelerate fft; and MLIR multi_head_attention/self_attention.
- **Correct but no faster than native:** Accelerate `gemv` (a synonym of matmul,
  whose Accelerate override stays), cuDNN dropout and conv1d, MLIR gather and
  embedding_lookup (a single-threaded loop vs the parallel row copy), and the ARM
  memory-bound unary ops. ADR-0113:323-324 keeps only kernels that beat the
  generic, so none of these qualify.
- **NVRTC builder/cache:** no live caller (`GraphSegmentExec::jitKernel` was never
  populated). ADR-0136 B.17 is root-caused elsewhere: libdevice calls never inlined
  (`1199fded8e`) and a quadratic migration boundary (`bbe4e7bb45`), both fixed, at
  130-133 tok/s lateSteady. It does not implicate this deletion.

## Follow-up audit: tests against the decisions (during resolution)

Four read-only sweeps checked existing and R-added tests against the decisions. Each
item below is routed to the agent that owns the file, or the parent fixes it.

- **Gather zero-fill (decision 1).** Two more clamp oracles, besides
  `GatherFamilyOutOfRangeClampTest` and `TritonGatherIndexClampTest`:
  - `VulkanGatherClampReplayTest` (the whole file);
  - the `gather_nd` "native clamp semantics" case in
    `VulkanKernelEmitterStrictReplayTest` (~L3236, oracle ~L6889).

  R's Vulkan gather now zero-fills too (`VulkanOpLowerings.cpp` ~L9093, ADR 0128).
  Both go to the indexing agent, along with the stale "clamp" comment in
  `OnnxGatherNegativeIndexImportTest`. The replay coverage stays.
- **Query mask.** The reference in `TestAttentionDropoutBiasBackward` (~L903-909)
  masks the returned weights instead of the output. Fix: move `rowMask` onto `out`
  and propagate E' = E·qMask. Routed to the RNG agent, which already owns the file.
  R's `TestDotProductAttentionV2MaskGradients` is the gate.
- **Decision 8 (`fused_rms_norm_swiglu`).**
  - The auditor wanted `FusedRmsNormSwigluTest:460-462` widened to DOUBLE. That is
    rejected: both shape functions give each gradient its operand's dtype. S's
    widening is the compute type (`impl/fused_rms_norm_swiglu.cpp:102-105`), so the
    test is right as written.
  - Two real problems went to the math agent:
    - R's `rank == 3` checks auto-merged cleanly into both op bodies
      (`generic/nn/fused_llm_ops.cpp` ~L539-554, ~L617-631).
    - The working tree defines `fusedRmsNormSwiGLU`/`Backward` three times
      (`impl/` from S, plus R's rewritten `cpu/` and `cuda/` copies, which S had
      deleted). That is a duplicate-symbol link error. `impl/` is the authority;
      any R performance work there must be ported, not dropped.
  - Both are closed; see the decision 8 closing section.
- **TF32.**
  - `TestDspValidation` still has live conflict hunks in `tf32Isolation`, the
    bisection check and the fast-path check. The tests/config agent owns them and
    is told to keep S's strict acceptance.
  - The lenient `Math.min(rate, 0.15)` in `testOutputAccuracy` and
    `hasTf32 ? 0.15 : 0.90` date from B. They are inherited policy, not merge
    drift.
- **Samplers.**
  - R's `random_samplers.h` (now bounded in the working tree) feeds the
    `random_gamma`/`random_poisson` custom ops with an element-major
    `e·2^16 + j` stream. S's `CounterSampling` feeds legacy ops 15/16 with a
    draw-major `j·n + e` layout.
  - R's `LegacyPoissonGammaSamplerTest` asserts unbounded Knuth and the
    element-major layout (L261-281). It must be retargeted to whatever each op
    family uses after the RNG agent reports (one shared bounded sampler is
    preferred).
  - The four llm/sampling parity tests that call `TokenSampleReference` move with
    that file.
  - `ZERO_DRAW_SEED` (`TestTypicalPAndXtcSampling`, `VulkanTokenSamplerParityTest`)
    becomes `5528997L`. Under the merged Philox `tokenSampleUniform` the old
    `7631490L` draws u = 0.551. 5528997 is the first positive root whose row-0
    `DRAW_TARGET` word 0 is below 2^9 (0xe5), so u is exactly 0. It was found by
    exhaustive search with a transcription of the native function that matches the
    Random123 Philox4x32-10 known-answer vectors. `CompositeSamplerNoCandidateTest`
    compares draw for draw against the reference for any seed, so it needs no
    re-pick once `TokenSampleReference.uniform` is Philox.
- **SDX Vulkan cache ABI.** `SdxModelCompiler` hardcoded `v4` (R had `v2`, already
  stale against R's native `v5`).
  - Now a single constant, `SdxModelCompiler.VULKAN_SPIRV_CACHE_ABI`
    (`vulkan-spirv-disk-cache-v6`).
  - Every test uses the constant.
  - The new `SdxVulkanCacheAbiContractTest` matches it against the native literal.
  - ADR-0115 and the mobile Python fixture are updated.
- **Verified correct and usable as gates:** `ScatterGradientTest`,
  `ScatterSemanticsTest`, `TestScatterNdUpdate` (bit-exact HALF/BF16 and
  validation-before-seeding), `SegmentSemanticsTest`, `NonMaxSuppressionTest`,
  `NonMaxSuppressionRuntimeCountTest`, `VulkanLegacySortTest`,
  `RandomGeneratorPhiloxTest`, `PhiloxReference`, `LegacyRandomOpsReferenceTest`,
  `TestDotProductAttentionV2MaskGradients` and `CudaTf32AccuracyTest`.

## Parent compile pass: merged Java main sources

`mvn install -pl :nd4j-common,:nd4j-api` against the merged tree found two real
merge errors. Lombok stopped generating code at the first one, so about 90
"cannot find symbol" errors (`log`, getters, `builder()`) were cascade, not drift.

- **`CumProd.configureFromArguments()` defined twice.** S and R each added it to fix
  the same gradient-clone bug, and the auto-merge kept both. The two copies are
  equivalent; S's (null-guarded, documented) stays.
- **`propagateDspExecutionPolicyToFunctions()` called from a static method.** R split
  S's `setDspCompilationMode` into the instance `setDspCompilationPolicy` and the
  static `applyDspCompilationPreset`; S's trailing propagation call landed in the
  static half. It moves to the end of `setDspCompilationPolicy`, the half that
  changes the mode and the Triton fallback flag, so function instances (the gradient
  graph) still receive a compilation mode set on their owner.
- **`BooleanAnd`/`BooleanOr`/`BooleanXor` (modified on S, deleted on R).** Both
  sides fixed the same registry collision with `LogicalAnd`/`Or`/`Xor`: R deleted the
  duplicates, S kept them `@Deprecated` and unregistered (the class holder comment
  says so, and SDBaseOps/NDBase build the Logical classes on both sides). S's
  version stays: same fix, no removed public API.

## Parent compile pass: merged native scatter and Triton

The `-fsyntax-only` replay (host TUs) and a full nvcc compile into `/tmp` (with the
build tree and ccache untouched) found these:

- **`normalizeOpToken` undeclared (`TritonIRBuilder_module.cpp`, two sites).** R's
  scatter_nd slot test called a helper that only exists in R's tree. S identifies a
  slot by its exact op key, so both sites now test
  `tritonOpKey(slot) == "scatter_nd"`. All Triton TUs pass the syntax check.
- **CUDA `scatter`/`scatterND` threw on an updates/output dtype mismatch.** That was
  a functionality loss against both B and R, and against ADR 0128 Types. R had cast
  with `updates.cast()` + `manager.synchronize()` + `delete`, but the host sync
  breaks graph capture. The merged helper converts on the op stream
  (`execTransformAny(Assign)`) into a `PointersManager::allocateDevMem` temporary
  shaped by a constant shape buffer, so the conversion is capture-safe and released
  stream-ordered.
- **CUDA `scatter` dtype coverage.** Output dispatch went from
  `SD_GENERIC_NUMERIC_TYPES` to `SD_NUMERIC_TYPES`, matching what the ops admit
  (`ALL_INTS, ALL_FLOATS`) and CPU's coverage. Indices other than INT32/INT64 are
  widened on-stream through `gatherResolveDeviceIndices`, as gather already did.
- **CUDA scatter Add/Sub rounded per step in storage.** `scatterApplyAt` now folds
  a destination with two or more rows in `AccT` from +0 and rounds once (HALF
  2048 + 1 + 1 = 2050), the decided contract.
- **CPU singleton rule.** CPU's grouped fold now applies a destination named once
  directly, as CUDA does. Without it, a singleton in a call where some other index
  repeats folds from +0 on CPU and applies `z + u` on CUDA. The two agree in value:
  FLOAT has at least 2p+2 bits for HALF and BFLOAT16, so the double rounding is
  harmless. They differ in the sign of a zero: `-0 + -0` gives -0 directly and +0
  through the +0 seed. The rule keeps the backends bit-identical, and keeps a
  singleton's result independent of the other indices.

ADR 0128 (Repeated indices, Types, Consequences) now describes the merged design:
key-sorted groups, the AccT fold, no atomics on the data, and `lock` without
semantics. It replaces R's atomics/bitmap text. The Vulkan scatter path now
applies the same fold, singleton rule included (see the Vulkan primary-hunks audit
and the closing-pass section).

## Parent decisions: G test-writer contract findings

The cohort G test writer found two contract gaps the merge left open.

- **`cumsum_bp` / `cumprod_bp` axis gradient: zero on every backend.**
  - Both sides' native ops `nullify()` the second output, and S's
    `CumulativeScanLowPrecisionRoundingTest` asserts zero.
  - R's `DenseOpOutputTest` asserted `Nd4j.ones` for the axis gradient. That matches
    R's Vulkan lowering (`emitPrefixScan`, `scalarConstant(..., 1.0)`) and its
    strict-replay oracle (`{1}`), but no other backend.
  - The axis is a discrete argument, so its gradient is zero, as for every other
    integer argument in the op set. Without this decision the CPU/CUDA and Vulkan
    results would differ.
  - Changes:
    - `DenseOpOutputTest` now asserts `Nd4j.zeros` at its three sites. The -7
      sentinels around the strided view still prove the write.
    - The Vulkan constant and the strict-replay oracle become 0 (cohort D).
- **`unsorted_segment_sqrt_n` takes integer data.**
  - Its `DECLARE_TYPES` allowed `ALL_FLOATS` only. The CPU and CUDA helpers already
    dispatch `SD_NUMERIC_TYPES`, the shape function already picks a floating output,
    and `AccFloat` already sums integers in DOUBLE. Only the descriptor rejected
    integer data, unlike `unsorted_segment_mean`.
  - Input 0 now allows `ALL_FLOATS, ALL_INTS`. The bp descriptor stays floating,
    as `mean_bp`'s does.
- **Java dtype prediction for integer mean / sqrt_n (latent, fixed).**
  - `SegmentMean`, `UnsortedSegmentMean` and `UnsortedSegmentSqrtN` predicted the
    input type. For an integer SameDiff variable, that is an integer output, which
    the native `isR()` output check rejects.
  - They now predict `Nd4j.defaultFloatingPointType()`, the same rule as the native
    `DataTypeUtils::pickFloatingType` (the Environment default float).
  - Gates in `SegmentMeanIntegerExactnessTest`:
    - `unsortedSegmentSqrtNOfIntegersSumsInDouble`: 16777217+1+1+1 over sqrt(4)
      gives 8388610, where a FLOAT accumulator would give 8388608.
    - `sameDiffPredictsFloatingOutputForIntegerMeanAndSqrtN`.
  - ADR 0132 (Types, Consequences) is updated.
- **Not changed.** There is no sorted `segment_sqrt_n` op (TensorFlow has none either).

## Parent decision: cohort L restored `testChangingInputsMemoryLeak`

The tests agent put S's `TestDspValidation#testChangingInputsMemoryLeak` back,
which R had deleted in `7e1fb38871`. The parent reverses that and takes R's
deletion:

- The method asserts nothing. It logs device free memory and never closes its
  four pipelines.
- Its "non-padded" phase sets `nd4j.dsp.noPadded`, which only the banned
  `StaticKvCacheDecodeLoop` reads. `GenerationPipeline` ignores it, so both phases
  run the same decode.
- R replaced it, together with `testTrimImpactOnDecodeMemory`, with
  `testPipelineLifecycleRetainedMemory`. That test runs on SLOT_BY_SLOT and
  OPTIMAL and asserts that native RSS stays flat once warm.

All of the agent's other `TestDspValidation` resolutions stand.

## Parent decision: gather-family ops that still clamped

Decision 1 (ADR 0128) zero-fills an out-of-range gather index. Commit `7aa4bafea6`
had also made `per_layer_embedding` and `csr_edge_gather` / `csr_edge_gather_bp`
clamp, "to match the cross-backend gather-family contract". Those are S-only ops:
at B they read the id unchecked, R never touched them, and no lowering implements
them. With the contract now zero-fill, they follow it:

- `per_layer_embedding`: an out-of-range token adds no PLE term (`out = hidden`).
- `csr_edge_gather`: an out-of-range node id gives a zero edge row.
- `csr_edge_gather_bp`: an out-of-range id contributes no gradient, which is the
  exact derivative of the zero-filled forward. In-range duplicates still
  accumulate.
- An empty table (no node or vocab rows) is now valid. Clamping had needed at least
  one row to clamp to.

S's `GatherFamilyOutOfRangeClampTest` asserted clamping for these ops and for
gather / gather_nd / embedding_lookup. It is replaced by
`GatherFamilyOutOfRangeZeroFillTest`, which keeps every layout, index-type and view
case with zero-fill oracles.

## Parent decision: IGAMMA / IGAMMAC (supersedes "keep S" in the Vulkan audit)

The Vulkan audit kept S's `emitIncompleteGamma` because it followed S's native
`sd_igamma_regularized`. The merged `templatemath.h` takes R's native igamma instead
(`c7de899972`, `igamma_detail`, after Eigen/Cephes), because it is more correct:

- `a <= 0` and `x < 0` give NaN (TensorFlow's domain). S returned 0 / 1 for
  `a <= 1e-6`, although P tends to 1 as a goes to 0.
- The series is scaled by Gamma(a + 1), which keeps P's low digits for small a.
- The series runs where `x <= 1 || x <= a`. Q comes directly from the continued
  fraction, so neither side is a difference that cancels.

Both versions evaluate in double and agree on `TestMiscOpValidation`'s igamma cases.
R adds `IncompleteGammaTest`. A lowering must match its native op, so Vulkan takes
R's `emitIncompleteGamma` / `emitIgammaSeries` / `emitIgammacFraction`.

### f32 path ported onto R's emitters (todo #37)

R's recorder computes IGAMMA/IGAMMAC in f64 where the device has shaderFloat64. Other
devices, and every f16/bf16 kernel on them, run R's emitters in f32. Those use plain
`math.log` / `math.exp` (GLSL: 3 ulp and 3 + 2|x| ulp) and a Lanczos lgamma that is
subtracted from `a log x - x`. In f32 the Lanczos sum's cancellation costs about
1.6e-5 of the scale, and for large a both terms are near `a log a`. R's f64 path is
unchanged, op for op. The f32 path (`emitIgammaScaleF32`) now builds the scale this
way:

- **a < 0.2.** log Gamma(1 + a) comes from its Taylor series, to zeta(11). A tiny
  shape keeps its digits; the fraction subtracts log a.
- **0.2 <= a < 4.** Stirling's series is taken at s = a + 4, written
  `(s - 1/2)(log s - 1) - 1/2 + log(2 pi)/2 + tail(s)`, less the log of the rising
  product. The roundings of a + 1 ... a + 4 are recovered exactly (Sterbenz) and added
  back through digamma(s) and 1/(a + k). Without that, emulation showed the shift by
  4 losing several ulps.
- **a >= 4.** The log of the scale is one expression:
  `a (log(x/a) - (x - a)/a) + log(a)/2 - log(2 pi)/2 - tail(a)`. That error is about
  eps |x - a|, not eps a log x. log(x/a) is fdlibm log1p((x - a)/a) for x >= a/2, and
  log x - log a below, where (x - a)/a nears -1. The series' division by a happens
  before the scale multiplies, so a subnormal P is rounded once.
- **Helpers.** The logs and the exp are the existing <1 ulp f32 helpers
  (`emitLogF32`, `emitLog1pIeee`, `emitExpF32Accurate`; the exp's subnormals are exact).
- **Clamp.** Each series or fraction result is clamped to <= 1, so the complement
  stays in [0, 1].
- **16-bit callers.** A direct 16-bit caller computes in f32 and rounds once.

Float32 emulation against mpmath at 60 digits covered IncompleteGammaTest's grid and
seven seeded log-uniform grids (a in 1e-7..1600, x in 1e-3..3200). Errors are in units
of eps times the conditioning of log(scale), plus 8 ulp(1) where the result is a
complement.

| Grids | New path, worst units | R's f32 path |
|---|---|---|
| All 8 | 4.8 | – |
| IncompleteGammaTest's grid | – | 16.1 |
| Random grids | – | up to 1777 |

Against R's f32 path:

- Worst-case error is 2–4 times lower for a < 4, wherever the other function is
  complemented.
- For a >= 4, where neither is a complement, it is 152–343 ulps of the result against
  R's up to 1.4M.

Where one function is formed as 1 minus the other, f32 is still limited to a few ulps
of 1. That is inherent.

The f32 ops carry no NoContraction decoration: `VulkanPipelineCache` decorates only
f64 arithmetic, the same exposure the other f32 fdlibm ports have. If a driver folds
an exact residual away, that correction is lost and the result is about as accurate as
it was without it. The closing pass added a per-location mark,
`vulkanSeparatelyRoundedLoc`, that NoContraction-decorates operations at every float
width (random kernels and `emitRoundedDivide` use it). Moving the IGAMMA f32 residuals
to that location is the remedy if a driver is ever seen folding them. The check is
`VulkanIncompleteGammaF32Test` with `-Dnd4j.environment.vulkanDisableShaderFloat64=true`
on the closing-pass build.

**Feature mask so fp64 devices can test the f32 path.** `ND4J_VULKAN_DISABLE_SHADER_FLOAT64`
(the system property `nd4j.environment.vulkanDisableShaderFloat64`, through
`VulkanEnvironment`, `VulkanConfig` and `platform-tests/pom.xml`) clears shaderFloat64 in
`VulkanDeviceContext` before the logical device is created. The recorder,
`vulkanIsFp64Supported` and the capability gates then all see a device without f64.
A DSP_DIAG BACKEND event records the mask.

**Tests.** `VulkanIncompleteGammaF32Test` runs on every device without shaderFloat64:

- FLOAT on IncompleteGammaTest's grid and six seeded random grids, against Commons
  Math. The bound is 10 eps × conditioning + 8 ulp(1) where complemented + Float.MIN_NORMAL.
  It sits about 2× above the emulated worst case, and R's f32 path exceeds it on the
  fixed grid and on most random ones.
- HALF and BFLOAT16, rounded once.
- The domain edges.

IncompleteGammaTest's FLOAT case assumes f64 computation (4e-7 and ulps of 1.0d), so
it skips on Vulkan devices without shaderFloat64 and points to the new test.

## Parent port: multi-device resident source cache

`NativeDynamicShapePlan_multidevice.cpp` takes R's source cache. A `ResidentSource`
(in `NativeDynamicShapePlan.h`) now records the buffer and the device that buffer
lives on, not just the address. Its layout and storage checks and guards decide
whether a cached cross-device copy may be reused. S's lease and failover paths call
it unchanged. CPU and CUDA syntax checks are clean. The multi-device tests in the
gate list cover it.

## Parent finding: replay fixup skipped written inputs

R moved input publication after replay into `dsp::forEachOpWrittenInput`. The merged
`postReplayFixupRange` (cudagraph.cu) dropped it for every audited slot: S's
`hasDeviceWriteSet` branch ended with `continue`, so a captured KV-cache or
recurrent-state write was never ticked device-current and its source slot never
dirtied. Now the audit only decides which outputs are ticked, and written inputs are
published for every slot in the range. R's hunk on the unmerged-island branch of
`compositeReplay` (gpubackend.cu) has no merged target: S fails that branch closed,
and the live merged-group path goes through `postReplayFixupRange`.

## Parent decision: one in-place write contract; input writes are not random state

Each side declared "this op writes an input" its own way, and the merge left each
side's consumers blind to the other's ops:

- S: positional `setInPlaceWrittenInputs` (dpa_v2 `{5,6,9,10}` at width 8,
  kv_scatter, onnx_mha). It feeds seal-time analysis
  (`computeExternalInputsWrittenInPlace`: device-authoritative publication and
  write-back of relocated captures).
- R: guarded `addInputWrites` groups (`gated_delta_rule` and
  `gated_delta_rule_with_prefix` state input 5). They feed per-call visitors
  (`forEachOpWrittenInput` in the Triton prepare, the direct path and the replay
  fixup).

Merged contract:

- `forEachOpWrittenInput` treats guarded groups as authoritative when an op declares
  any. Otherwise it applies the positional declaration, so Triton and replay now
  publish the dpa_v2/kv_scatter/onnx_mha caches too.
- Seal analysis, the frozen-constant pass and shape-prepass control materialization
  use `OpDescriptor::mayWriteInput` / `mayWriteAnyInput`. These cover both forms
  from the wired width and the frozen I-arguments, before arrays exist.
- The frozen-constant pass keeps an in-place writer's outputs live, as it does for a
  random op. It also treats an external that some slot writes in place as variable,
  whatever its source kind; a writer's storage is never immutable.
- `setInputWritesArgumentGate(iArg, value)` is new. `gated_delta_rule` writes only in
  its commit form (iArg 0 == 1), which is exactly what the op body checks. Without
  the gate, seal time could not tell `stateIn + actualLen(INT64)` from
  `stateIn + flag(INT32)`, because dtypes need arrays. Every plain decode-state input
  would then have been marked written in place, adding publication and write-back
  work on every replay.
- R's `addInputWrites` also sets `OP_TRAIT_STATEFUL`, so the op is never constant
  folded (Java `isNonDeterministicOp` depends on it). Under S's canonical random
  model, slot STATEFUL means "consumes the context RNG". The descriptor therefore
  records `_statefulFromInputWritesOnly`, and `consumesRandomState` returns false for
  such ops. A `gated_delta_rule` plan no longer requires a bound generator and is not
  classified random. An op that declares STATEFUL itself (dpa_v2's dropout gate)
  stays random-gated.
- Java: `GatedDeltaRule` and `GatedDeltaRuleWithPrefix` override `writesInputInPlace`
  (commit form, width >= 7 or >= 8). `CudaExecutioner.ensureDeviceCoherency` then
  never replicates the written state.
- dpa_v2 declares R's two guarded groups after `setRandomStateArgumentGate(1, 1)`:
  `{5,6}` and the INT8 `{9,10}` scale pair. Both are guarded on caches 5/6 of
  rank ≥ 2 and a non-empty `cache_position` 7, which are exactly the op body's
  `useInPlaceKv` / `useQuantisedKv` conditions. Prefill and bias-only forms
  therefore publish nothing. The positional `{5,6,9,10}` at width 8 stays for the
  seal-time union.

## Parent decisions: cohort E leftovers

- **`clip.cu`: R's device-side `clipByNormBp_`.** S read the norm on the host (a
  sync), and its multi-dimension backward kernel used `sum(x)` where the gradient
  needs `dot(x, gradO)`. R computes `weighted = input * gradO` on the device and
  fixes the launch-dimension order. R's two `manager.synchronize()` tails are
  dropped. Temporaries and arrays are freed stream-ordered, so the syncs only broke
  the no-sync rule. The error check is guarded by `inGraphCapture(stream)`.
- **`svd.cu`: S.** The auto-spliced R lines allocated `devInfo` through
  `CudaMemoryPool` with an undefined `svdDevId2`. They would have leaked, and they
  shadowed S's `PointersManager` `devInfo`. S's `solverInputCopy` stays.
- **`random_crop`: R's unified `helpers/impl/random_crop.cpp`.** The CPU file and
  the CUDA `.cu` are deleted. The unified helper carries the S random-state
  contract (`randomStateSyncToHost`, `applySeedArgument`, `rewindH`,
  `randomStateHostWritten`).
- **cuDNN `batchnorm_bp`: S (removed).** E had restored R's backward. It is
  removed again for four reasons:
  - Correctness. It passes no saved mean or inverse variance, so cuDNN recomputes
    batch statistics. Native `batchnorm_bp` differentiates with the caller's `m`
    and `v` (`generic/nn/batchnorm.cpp:203-283`). Its `dLdI` keeps a
    `mean(x − m)` term that vanishes only when `m` is the batch mean, so running
    statistics give a different gradient. A `PLATFORM_CHECK` cannot see this
    without reading data. S's header (`cudnnUtils.h:81-84`) records the same
    reason, and it is the same defect class as the cuDNN `layernorm` S deleted.
  - Build break. The header has no `DECLARE_PLATFORM(batchnorm_bp)`, so the
    restored `PLATFORM_IMPL` would have broken every `*-cudnn` release build.
  - Its check was unusable. For one axis it admitted only
    `mean->lengthOf() ∈ {-1, 1}`. It also admitted HALF, which S's forward rejects
    because cuDNN needs FLOAT parameters for HALF x.
  - It used `std::unique_ptr` (banned) and a value-based `needPermut`.

  R's forward fix stays: the `!applyScale` / `!applyOffset` stand-ins were
  `new NDArray(mean)`, which wraps `mean`'s buffer, so `*gamma = 1` overwrote `mean`.
  `cudnnUtils.cu` is S byte-for-byte (the merge only rewrote comments). cuDNN is
  not installed locally, so neither file compiles here. The forward change uses
  the same constructor native `batchnorm.cpp:236` compiles with.
- **`weighted_cross_entropy_with_logits`: S's fused kernels.** R's `516957e791`
  replaced B's host-side loop with an array-op composition
  (`helpers/impl/weighted_cross_entropy_with_logits.cpp`). That is about 8 launches
  and 3 temporaries, and it drops the shape and weight validation. S fixed the
  same base bug with a single-pass, view-safe, in-place-safe kernel on CPU and
  CUDA. ADR-0113 keeps hand-written kernels as overrides; source collapse is not a
  capability or performance cut, so S's kernels stay and R's file is deleted. R's
  only change to the two `legacy_helper` files was that removal, so both are S.
  R's `ClosedFormHelperOpsTest` (scalar and 3-class weights, inputs untouched)
  stays and gates S's kernels. `apply_sgd` takes R (`gradient.cu`), because the
  old CUDA pairwise lambda belongs to the known no-op-stub class.
  `thresholdRelu` keeps S's `legacy/relu.cu` kernel; E already did this.
- **`fp8ScaledGemm`: removed (R `8e46680ed2`).** S declared it in `int8_gemm.h`
  and implemented it on CPU and CUDA, but no op called it. It was also wrong: it
  passed FP32 GEMM output to `dequantizeInt32Kernel` as `int32_t*`, and its FP16
  branch dropped the scales.
- **PReLU `dLdA` accumulates wide (both backends).** The CUDA launcher derives
  `AccT = AggregateType<promote_type<X,Y>>` (float for HALF/BF16). When alpha's
  dtype is narrower, it sums atomically into an `AccT` array shaped like `dLdA`
  and casts into `dLdA` once. FLOAT/FLOAT and DOUBLE accumulate directly, with
  no extra allocation. The grid-stride index is now `LongType` (it was `int`). The
  CPU helper sums into a `std::vector<double>` and stores each position once;
  before, every partial was rounded through `p()` into alpha's type.

## Cohort H results (random state and decode)

Agent H finished and the cohort compiles. Its fixes: `fillUniformKernel` takes a
mutable `graph::RandomGenerator*` (random.cu), and the missing `storedCount` /
`tStopCheck` declarations are restored (autoregressive_decode.cu). The open items it
left are closed:
- `RandomOpFailureAtomicityTest` tests that a rejected or failing random op leaves the
  generator unchanged, so a retry draws the same values (see the ADR 0126 rule below).
- ADR 0126 is decided and amended (Decisions, 2026-10-14).
- `TestAttentionDropoutBiasBackward.java` follows the decided R/Keras query-mask
  semantics (Decisions; see the query-mask port section).

## Parent decision: `random_shuffle` stays per-backend

R unified the helper into `helpers/impl/randomShuffle.cpp`. That file is deleted:
its host-side draws and per-pass host rewinds cannot run under CUDA capture, and S's
CUDA path keeps the generator state device-resident (`randomStateAcquire` /
`randomStateAdvance`). S's `cpu/randomShuffle.cpp` and `cuda/randomShuffle.cu` stay,
with R's fixes ported:

- R's unsigned fix sits in `RandomGenerator::relativeInt` / `relativeLong`, which
  are now non-negative (a hash above the signed maximum wraps into `[0, max)`), so
  `% (i + 1)` can no longer index before the buffer;
- `firstDim`, the index vector and the swap indices are `LongType` (no `int`
  truncation on long first dimensions), and the in-place row swap draws
  `relativeLong(ind++)` like the out-of-place index shuffle;
- CPU: a strided vector view shuffles with the stride of its non-unit axis (it used
  `stridesOf()[0]`); the merge draw base is `(len + 1) * level + offset` (it advanced
  `k` per inner iteration); `dimsToExclude` is freed on both branches (the in-place
  branch leaked it).

Five more CUDA defects found while porting are fixed:

1. `factor` and `iterExp` shifted an `int`, which overflows for deep merge levels.
2. The merge kernel's draw base `iterNum * len + offset` let adjacent levels share
   draws. It is now `(len + 1) * iterNum + offset`, which spans at most
   `totLen + 1` draws per step.
3. The chunk count used `len >> power`, which undercounts the largest chunk by one
   for most lengths, so one chunk could exceed a block's threads and shared memory.
   It now uses `ceil(len / 2^power)`.
4. The merge-pass loop was bounded by the Fisher-Yates grid's `y` dimension instead
   of the chunk count. `randomShuffleMergeDims(j, numChunks)` (`LaunchDims.h`) now
   launches `numChunks / (2j)` blocks per pass.
5. The state advanced by `(len + 1) * power` per pass, and not at all when no merge
   pass ran, so successive shuffles of short vectors repeated one permutation. It now
   advances once, one past the largest index drawn.

R's `RandomShuffleTest` gates both backends.

## Parent port: query mask with Keras semantics (native CPU/CUDA)

This implements the decision above. In `FlashAttentionHelper` the forward multiplies
the output by the query mask after the dropout re-sum:
`output = (Pd @ V) * qMask[..., None]`. The returned weights, logits and keep mask
are not query-masked. The scores mask is built from the value mask and causality
only. Accepted mask shapes are `[batch, seqQ]`, `[seqQ]` or a scalar, with extra unit
dims trimmed from the outside. A batchless rank-2 call lifts a rank-2 mask with a
unit batch axis.

`dot_product_attention_v2_bp` masks `eps` the same way before the unchanged backward,
so a masked query row gets zero dQ and contributes nothing to dK, dV or dBias. The
mask gets no gradient. The cast mask and the masked `eps` live in `AttentionWorkspace`
scope-keyed buffers, so there is no per-call allocation and capture stays safe. R's
`synchronizeExecStream` is not carried over.

- Triton rejects masked attention, so it runs native and is unaffected.
- Vulkan's forward and backward emitters still encode the old contract (weights
  multiplied by the query mask). They go to the Vulkan agent: the recorder admission,
  `queryMaskValue` in the lowering, and the backward's "query mask never read".
- `TestDotProductAttentionV2MaskGradients` gains a rank-4 two-head DOUBLE case, a
  FLOAT rank 3 and rank 4 case, and a dropout case (`p = 0.3`, with the keep mask fed
  back) with partially masked query batches. The SameDiff gradient case uses the same
  closed form.
- Both files compile on CPU (syntax) and CUDA (nvcc). The tests run after the merged
  build.

## Parent fixes: cohort H auditor findings (random state and decode)

The RNG/sampling and decode/RNN auditors reported these defects in the merged cohort.
Each one is fixed here, and the fixes compile on CPU and CUDA (nvcc), plus Vulkan syntax
where a Vulkan translation unit includes them. None of the tests have run yet; they run
after the merged build.

1. **Gamma and Poisson under CUDA capture (`cuda/random.cu`).** R's samplers take the
   generator by value and rewind it on the host. A captured graph therefore baked in
   the capture-time state, and every replay repeated the same draws. The merged kernels
   keep R's samplers (`helpers/random.h`, the counter layout `e * 2^16 + j`), but they
   read the device-resident state through `randomStateAcquire`. Each thread copies the
   state when the kernel runs. The host launches, then `randomStateAdvance` advances the
   state by the output length, then the launch is checked (see the lease-window section
   below for why nothing that can throw sits between them). R's `checkGlobalErrorCode` is replaced by the stream-scoped,
   non-blocking check. The parameter casts (`randomParameter`) were checked too: under
   capture they bump-allocate from the per-graph capture workspace like every other
   captured temporary, so their addresses stay valid on every replay.
2. **`logitsRowHash` (`cuda/autoregressive_decode.cu`)** leaked a raw thread-local
   `cudaMalloc` and did not check its memset. It now uses a `CudaMemoryPool`
   stream-ordered scratch word, a checked async memset, copy and kernel launch, and a
   stream-ordered free on every exit, followed by the file's diagnostic readback
   (`syncForHostRead`). It runs only under VERIFY diagnostics and rejects a capturing
   stream.
3. **CPU `recurrentCommitFlag` (`cpu/autoregressive_decode.cpp`).** The CPU loop now
   enforces the same wiring contract as CUDA: the flag must be an external input of
   the target plan, or the op fails. The CPU loop holds the flag at 0. It runs the
   target through `execute()`, which `steadyStateFastPathReady()` does not cover, so
   nothing guarantees each GDN op applies exactly once per step. The ops therefore
   write `stateOut`, and Step 2b commits by copy. This keeps the CPU path correct
   without new syncs. Before the fix, a miswired flag was silently ignored.
4. **`gpu_top_k_sample` / `gpu_top_p_sample` ignored `setSeed` (finding b).** With
   seed ≤ 0 and no uniforms they seeded a fresh generator from the clock, so
   `Nd4j.getRandom().setSeed` did not reproduce them and a captured replay repeated
   the capture's draws. `tokenSampleDraw` now takes the context generator
   (`block.randomGenerator()`) and the seed:
   - Supplied uniforms win.
   - A positive seed fixes the draw.
   - Otherwise each row draws from the context generator, which advances by the row
     count (on CUDA through the device-resident lease).
   - Greedy selection neither reads nor advances the generator.

   Both ops declare `OP_TRAIT_STATEFUL`. Vulkan has no lowering for either op, so they
   run as host ops there; the Vulkan agent covers that gap with the recorder alignment
   in item 5.
5. **`token_sample` and `xtc_filter` read the clock for seed ≤ 0 (finding c).** These
   ops now follow the same rule. Every backend keeps the shared draw layout
   (`tokenSampleUniform` of a root seed). A seed ≤ 0 takes one root from the context
   generator (`tokenSampleContextRoot`, never 0) and advances it by
   `kTokenSampleContextSteps` (1) only after the draw lands, so a call that throws
   leaves the generator unchanged.
   - On CUDA the kernels read the root from the device-resident state (lease acquired
     just before launch, then launch, advance, check; see the lease-window section
     below), so each replay of a captured sampler draws fresh values.
   - New helper overloads take a `graph::RandomGenerator&`: `tokenSampleMasked` and
     `applyXtcFilter`. The existing overloads keep their seed-only behaviour for
     internal callers.
   - Both ops declare `OP_TRAIT_STATEFUL`. `xtc_filter` is gated on T-argument 0 > 0
     (`setRandomStateArgumentGate(0, -1)`). Per the descriptor contract, a call with
     probability 0 stays constant-foldable and never binds the generator.
   - STATEFUL costs nothing for capture: it blocks constant folding and control
     materialization only. These ops do not read generator state on the host
     (`readsGeneratorStateOnHost`), so they stay inside captured graphs.
   - Host decode sessions (`autoregressive_decode`, `SdxGenerationSession`) keep
     their per-session root.
   - Docs updated: `TokenSample.java`, `XtcFilter.java`, the `NeuralNetwork.kt` seed
     docs, with `SDNN`/`NDNN` regenerated by the codegen CLI (the only other generator
     change is a line wrap on `kvCacheQuantize`), and ADR 0126 (Seeds).
   - Open for the Vulkan agent: `VulkanSegmentRecorder.cpp` still resolves
     `iArgs[0/1]` with `resolveTokenSampleSeed`. For seed ≤ 0 it has to stage the slot
     generator's root per replay, as `VULKAN_EMITTER_TRAIT_RANDOM_STATE` does for the
     legacy random ops.

Tests owed (after the merged build): seed ≤ 0 reproducible under
`Nd4j.getRandom().setSeed` and different across consecutive calls, for all four
samplers; fresh draws on every DSP CUDA replay of a captured sampler and of
Gamma/Poisson; and the CPU commit-flag wiring rejection.

## Parent fixes: random-state follow-ups (atomicity, dropout seed 0, lease windows)

The RNG failure-atomicity and sampler test writers, and a repo-wide audit of every
`randomStateAcquire` → `randomStateAdvance` window, found these. Each is fixed and
staged. Tests run after the merged build.

1. **`NDArray.hXX` did not balance.** The merge left `#if !defined(SD_VULKAN)`
   unterminated in `NDArray::copyDataForAssign`. The else branch now holds one fast
   path (same type, length and order, both contiguous): a CUDA D2D `memcpyAsync`, the
   Vulkan `copyBufferFrom`, otherwise a host `memcpy`, before the general assign
   kernel. The stray guard around `isContiguousLayout` is gone. The preprocessor
   sweep of every changed native file is clean.
2. **`randomuniform` seeded before it validated.** On both sides the seed was applied
   before the output dtype check, so a rejected call left the generator reseeded. The
   T-arg min/max scalars came from `NDArrayFactory::create_` before that check and were
   deleted only on success, so a rejection or a throwing fill leaked them. A call with
   neither bound inputs nor two T-arguments read past the T-argument list. The op now
   checks the dtype and the bound source first, then applies the seed. The bounds are
   frame-owned scalars.
3. **Dropout seed 0 regression.** The merged dropout family passed the seed by value,
   so seed 0 built `RandomGenerator(DROPOUT_ROOT_SEED, 0)`: one mask forever, and
   `setSeed` had no effect. That is the bug ADR 0126 closed. All four ops follow one
   contract again (`helpers/dropout.h`): `dropout`, `alpha_dropout`, attention
   dropout (`FlashAttentionHelper.cpp`) and `fused_bias_dropout_residual`.
   - Seed 0 draws node = the context generator's node state and advances it by the
     element count. A nonzero seed leaves the generator alone.
   - On CUDA the node is read on the device through the lease, so replays draw new
     masks.
   - The keep probability is widened from float to double end to end.
   - `dropOutFunctorFromRng` is removed.
   - `alpha_dropout` declares `OP_TRAIT_STATEFUL`. `fused_bias_dropout_residual` is
     STATEFUL with the gate `(0, 0)`, so inference calls stay foldable and
     capturable. Seeded training calls stay STATEFUL; this is conservative, since
     they still need a fresh mask per call when the seed is 0.
   - The agent's `dropoutFamilyNeverTouchesThePersistentGenerator` encoded the bug. It
     is replaced in `RandomOpFailureAtomicityTest` by tests of the contract:
     `seededDropoutFamilyFixesTheMaskAndLeavesTheGenerator`,
     `unseededDropoutFamilyDrawsFromAndAdvancesTheGenerator`,
     `fusedDropoutWithoutAMaskLeavesTheGenerator`,
     `rejectedDropoutFamilyCallLeavesTheGenerator` and
     `sameDiffUnseededFusedDropoutDrawsANewMaskPerExecution`.
   - Existing fused tests are unaffected: `FusedNormalizationOpsTest:821` uses seed 0
     only inside an `assertThrows`, and the trait tests check the low 32 bits.
4. **CPU sampler ordering.** `tokenSampleDraw_` advanced the context generator before
   it wrote the tokens. It now advances by the row count after the tokens and
   probabilities land, so a throw leaves the generator unchanged.
5. **Lease windows (CUDA).** A scratch lease (no device copy, no capture) is a pool
   allocation that only `randomStateAdvance` frees. A throw between acquire and
   advance leaked it. The throw could come from `checkErrorCode`,
   `checkGlobalErrorCode`, `getLaunchDims`, `prepareSpecialUse` or a throwing
   `BUILD_SINGLE_SELECTOR`. Fixed sites:
   - `token_sample.cu` (both kernels), `sampling_penalties.cu` (XTC), `random.cu`
     (gamma, Poisson, integer uniform, multinomial) and `randomShuffle.cu`: preparation
     and launch dimensions before the acquire, error checks after the advance.
   - The multinomial launcher takes the generator and the step count and owns its
     lease. The caller passes `length * numOfClassX`, as on CPU.
   - `NativeOpExecutioner_random.cu`:
     - The three `execRandom` overloads read launch dimensions and dtype before the
       acquire. A throwing selector releases the lease with zero repeats, which frees a
       scratch copy without advancing, and rethrows.
     - `scratchLease` frees its allocation when the host-to-device copy fails, since no
       lease reaches a caller who could release it.
   - ADR 0126 records the rule ("A rejected call leaves the generator unchanged").
6. **CUDA integer uniform did not advance (merge regression).** S released the lease
   with zero repeats, and R rewound on the host. The merged code did neither, so
   every integer fill repeated the same values. It now advances by the element count,
   as CPU and the floating fill do. Test:
   `RandomGeneratorPhiloxTest#integerUniformAdvancesLikeFloatingUniform` (INT32 and
   INT64; same advance as a FLOAT fill, consecutive fills differ, reseed reproduces).
7. **Gamma/Poisson Java output type.** `RandomGamma`/`RandomPoisson` reported a
   Java-side `outputDataType` field that native never read. SameDiff therefore
   declared a different type than the op produced for non-FLOAT parameters. Both now
   follow the native shape function: the D-argument, else the parameter's type.
   `initFromTensorFlow` passes TF's output type as the D-argument (Gamma's `T`,
   Poisson's `dtype`). The Kotlin importer maps Poisson's `dtype`; Gamma's output already
   has alpha's type. `DspGammaPoissonReplayTest`
   is parameterized over FLOAT, DOUBLE and HALF and asserts the declared and produced
   types on every step.

New tests (agent-written, reviewed): `RandomOpFailureAtomicityTest`,
`TokenSamplerRandomStateTest` (all four samplers: seed ≤ 0 reproduces under
`setSeed` and varies per call, positive seed and greedy leave the generator untouched,
supplied uniforms bypass it, dtype coverage, DSP plan replay under AUTO and
CUDA_GRAPHS), `DspGammaPoissonReplayTest`, and a24's `PReluBackpropAccumulationTest`,
`JacobiSvdFullUvGuardTest` and `FlashAttentionScoresParityTest`. They are staged once
they pass.

## Parent fixes: blocks both sides added (clean auto-merge, no markers)

The first CPU build after the RNG fixes failed with `redefinition of
nativeMbwAllocateBytesOnDevice`. Both sides added the same multi-backend workspace calls
(absent from B) at different places in the file. Git kept both copies without a conflict,
so the marker sweep could not see them. Every file changed on both sides was then swept
for definitions, exported declarations, members and build entries that appear more often
than on either side:

- 269 native files, 33 headers, 105 Java/Kotlin files, and the one pom/workflow file
  changed on both sides.
- The detector skips namespace and `extern "C"` braces, which a self-test confirms.

Found and fixed:

- **`nativeMbw*` (five calls) in `NativeOps.h`, `cpu/NativeOps.cpp`, `cuda/NativeOps.cu`
  and `vulkan/NativeOps_control.cpp`.** The bodies were identical. S's documented block
  is kept, next to its extra calls (`GetCurrentOffsetOnDevice`, `ReleaseOnDevice`,
  ...). R's terse copy after `nativeMbwAllocateBytes` is removed. The header copy
  matters beyond C++: JavaCPP would have emitted each method twice into
  `Nd4jCpu`/`Nd4jCuda`. Every line R added to these files is still present.
- **`CudaEnvironment.dspCublasWorkspaceMb`/`setDspCublasWorkspaceMb`.** R's setter
  rejects `mb <= 0`, and it is kept. Native code multiplies the value straight into a
  byte count, so a negative value wraps, and a zero workspace is the separate
  `cublasCaptureWorkspace` switch. S's unchecked one-liners are removed.
- **`VulkanWorkspace.uniqueId`.** It was declared twice, both the same draw; one is kept.
- **`VulkanExecutioner.executeBroadcast`.** There were two different bodies, plus a dead
  second `BroadcastOp` branch in `exec`. They are merged into one:
  - From S: the x/y null check, allocating a missing `z`, and a switch that rejects an
    unknown broadcast family.
  - From R: `validateDataTypes(opContext, ...)`, which checks the operands this call
    runs on and normalizes the axes, then passes `op.dimensions()`, as the CPU and CUDA
    executioners do. S's `createFromArray(op.getDimension())` passed un-normalized axes
    and ignored the context.
  - The dead branch is removed; R's ordering puts `BroadcastOp` first.

## Vulkan cohort D: final four marker files

D finished `graph/vulkan/NativeDynamicShapePlan.cpp`, `legacy/vulkan/NativeOps_random.cpp`,
`VulkanOpLowerings.cpp` (6 conflicts) and `VulkanSegmentRecorder.cpp` (17). Parent
spot-checks:

- **Descriptor range.** R's word-rounded range (byte-typed arrays on robustBufferAccess
  devices) is kept, indexed by `deviceOperands[i]`, the loop's own list. With
  `bufferAddresses` the operand list collapses behind one address table.
- **Random-state binding.** `steps = roles.randomSteps` (S) is kept, since a
  recipe's draw count is not always the output length (attention-backward dropout).
  R's per-slot `seed` from the emitter's seed argument is kept too.
  `prepareReplayInputs` applies the seed and then stages states sequentially per
  host generator. `markReplayOutputs` applies the seed and advances by `steps`, as
  the native op does.
- **Input binding.** All three categories are kept, in the admission function's
  order: an absent placeholder binds the placeholder, an unbound input binds
  nothing, and any other empty input binds the placeholder.
- **reduce3 eps.** S's `mlirF64AttributeLiteral` is kept; it encodes non-finite
  values.
- **`loweringContract`.** The union of both sides' cases.
- **Left for follow-ups:** the recorder's seed ≤ 0 staging for
  `token_sample`/`xtc_filter` and `gpu_top_k`/`gpu_top_p`. The duplicate
  `MATCH_CONDITION_UNARY` branch was removed and the f32 IGAMMA path ported; see
  "Parent fixes" below and "f32 path ported onto R's emitters".

The 21 Vulkan files are staged after the Vulkan build compiles them.

## Parent fixes: build-time duplicates and semantic duplicates

The CPU and CUDA builds after the marker files turned up five more merge leftovers.
None of them had a conflict marker.

- **`NativeDynamicShapePlan::getSegmentReplayMode`.** Each side defined it, in different
  translation units: S in `NativeDynamicShapePlan.cpp`, R in
  `NativeDynamicShapePlan_gpubackend.cpp`. They are merged into one, in
  `_gpubackend.cpp` next to the other segment-replay queries, in the precedence order of
  decision 5. It returns:
  - `FROZEN_CONSTANT` for a frozen-constant segment past slot-by-slot.
  - `SLOT_BY_SLOT` for a terminal, forbidden or emulated segment.
  - `DIRECT_COMPILED` for a ready direct artifact.
  - `COMPOSITE` only when the schedule has a Triton island. A gap-only schedule reports
    `SLOT_BY_SLOT`.
  - `MONOLITHIC` for a ready replay handle.
- **Cross-translation-unit sweep.** Every native file changed on both sides was checked
  for an external definition of the same signature in more than one translation unit
  of one build. After the fixes, the 12 remaining candidates are all expected:
  - CPU/CUDA helper pairs, which are never linked together.
  - Anonymous-namespace helpers.
  - Pass-class `runOnOperation`/`getDependentDialects`, which are members of different
    classes.
- **CUDA 12.9 restored.** The merge had moved 13 files off the 12.9 default, and they
  are back on it. 12.9 stays the committed default (decision 3), and `nd4j-cuda-12.9`
  is the reactor module in every documented build. The release plans' 12.6, 12.9 and
  13.1 lanes are untouched.
- **`fused_llm_ops.cu`.** It is missing the `graph/RandomGeneratorDeviceState.h`
  include that the merged random-state lease needs. Added.
- **`NativeOpExecutioner_random.cu`.** S declared `launchDims` as `const dim3`, but the
  merged `executeCudaSingle(dim3&, ...)` takes a mutable reference, which is R's and
  S's own signature. The three call sites now declare a plain `dim3`, as both sides do.
- **`MATCH_CONDITION_UNARY`.** The second, dead branch in `VulkanOpLowerings.cpp` is
  removed. The first branch handles every mode.

Two pairs were duplicated by meaning rather than by name: each side implemented the
same math in a different place, and both copies compiled.

- **Vulkan binary64 math: two passes, now one.** S's expansion pass lived inside
  `VulkanPipelineCache.cpp` (about 1,100 lines), and R's in `VulkanF64Math.cpp`. The
  pipeline added both, so S's ran on R's output. The single pass is in
  `VulkanF64Math.cpp` and keeps the stronger part of each:
  - **From R:** the function set, the pass factory and the sin/cos path for devices
    without Int64.
  - **From S, sin/cos with Int64:** full-range reduction. Cody-Waite plus TwoSum
    covers |x| < 2^20·π/2, and Payne-Hanek with the 1,152-bit 2/π table covers
    everything above it. The two are chosen by `scf.if`, so the common case never
    runs the wide path. `VulkanF64MathExpansionTest` holds sin and cos to 2 ulp of
    `StrictMath` at every exponent, which R's reduction alone does not reach.
  - **From S, the atan tiny branch:** below 2^-29, atan returns |x| with x's sign, as
    `s_atan.c` does. This keeps subnormals exact instead of flushing them through the
    polynomial.
  - **From S, the cosh series** for small arguments.
  - **From S, the validator:** an f64 `math` operation with no GLSL.std.450 binary64
    form and no expansion fails the pass by name. Without it, MathToSPIRV emits an
    opcode the device rejects at pipeline creation. The allow-list is Sqrt, Rsqrt,
    AbsF, Floor, Ceil, Round, RoundEven, Fma and CopySign.

  The `NoContraction` walk on f64 ops is unchanged and still protects the TwoSum
  residuals. `VulkanF64Math.cpp` is added to the lowering sources in the SPIR-V ABI
  fingerprint (`MainBuildFlow.cmake`). Without it, the disk cache would serve SPIR-V
  compiled by the old pass.
- **f32 erf/erfc: two fdlibm ports, now one.** R's pass carried a `kErf32` table, and
  S's lowerings had `emitErfF32` (`s_erff.c`). S's version is kept and exported as
  `emitVulkanErfF32` (`VulkanOpLowerings.h`). The f64 pass calls it for f32 and widens
  f16 to f32 first. S's version builds subnormal erfc tails from integer bits, so it
  survives flush-to-zero devices, and `ErfErfcAccuracyTest` exercises it. `kErf32` and
  the f32-only exp constants are removed from the pass. f64 erf stays the pass's
  `s_erf.c` port.

  Known gap, not a regression: a bf16 `math.erf` or `math.trunc` from a producer
  outside the lowerings is widened by `MathExtendToSupportedTypes`, which runs after
  the pass. It is a follow-up with its own test.

## Parent fixes: Vulkan build after the merge

The first Vulkan build of the merged tree turned up four more leftovers, again without
markers. In each, a file resolved to one side kept the other side's call sites.

- **`VulkanExecutionStream::createStaging`.** The merged memory-type scan is cached, so
  its `properties` local is scoped to the uncached branch, but S's once-per-type
  `DSP_DIAG` line read it. The logging branch now queries the memory properties itself.
  That happens once per logged type, never per staging allocation.
- **`freeAbandonedNativePlanCache` (Vulkan).** It called `NativePlanCache::abandon()`,
  which the merged contract folded into `releaseOrphanedLeasesAndClear()`. It now calls
  that function, as CPU and CUDA already do. Two stale comments in
  `NativeDynamicShapePlan.cpp` naming `abandon()` are corrected.
- **`requireNoOpaqueExtraParameters` (Vulkan scalar and reduce executioners).** R's
  descriptor-style (`LegacyTensorArg`) overloads rejected any non-null extraParams. S
  removed that helper because its typed translation (`appendVulkanLegacyFloatingArguments`)
  reads exactly what CPU reads: NormP's p, MatchCondition's operands, and the scalar
  family's dtype-typed slots. Keeping the rejection would have cut those ops on the
  descriptor entry points. The descriptor-style helpers now delegate to
  `graph::executeVulkanLegacyScalar`, `executeVulkanLegacyReduce` and
  `executeVulkanLegacyReduce3`. One path serves both ABIs, so keepDims, biasCorrected,
  allPairs and extraParams cannot drift between them.
- **ADR 0126 sampler overloads on Vulkan: no gap at link time.** The
  `RandomGenerator&` overloads of `tokenSampleMasked` and `applyXtcFilter`, and
  `tokenSampleDraw` (used by `gpu_top_k_sample`/`gpu_top_p_sample`), are called only from
  generic op bodies. Those bodies are uninstantiated on Vulkan
  (`SD_DECLARABLE_OP_EXECUTION_METHODS`), so nothing links against the overloads there.
  Vulkan runs `token_sample` and `xtc_filter` through the catalog's
  `recordTokenSamplerStages`, where the seed is an IArg. The real Vulkan gap is in the
  recorder: seed ≤ 0 should take a context root that is staged per replay and advanced
  after it (follow-up B). Adding helper overloads that nothing calls would not close it.
  `gpu_top_k_sample` and `gpu_top_p_sample` have no Vulkan catalog entry, so they fail
  closed on Vulkan, as they did in R.

## Parent fixes: duplicate Vulkan catalog registrations

The first Vulkan test run of the merged tree failed every test with "duplicate
canonical descriptor hash in Vulkan emitter catalog". Both sides had registered
`cumsum` and `randomuniform`, and the merge kept both copies of each. There was no
marker, because the two registrations sit far apart in `VulkanKernelEmitterCatalog.cpp`.
The catalog allows one emitter per descriptor hash, so `catalogIndex()` threw on first
use. After the fix, no op class is registered twice.

- **`cumsum`: S's `PREFIX_SCAN` contract is kept.**
  - **What it does:**
    - `PrefixScanPolicy` admission with `prefixScanAxisMask`.
    - `PrefixScanToSpirv`: one workgroup per row, Hillis-Steele scan accumulating in AccT.
  - **R's version and why it lost:** R's `INDEXED_TENSOR` registration ran a serial
    scan per row, with one invocation per row. That is slower, and it adds nothing the
    `PREFIX_SCAN` path lacks.
  - **Ported from R:** its in-place rule. An output that shares the input's buffer must
    be the exact same view. A partial overlap is rejected by name, because one row's
    scan could otherwise read elements another row has already written.
  - **Removed:** R's forward branches, which were unreachable once its registration was
    gone:
    - the movement admission case;
    - the dispatch geometry;
    - the linalg maps and scan attributes;
    - the movement lowering.
  - **Unchanged:** `cumsum_bp` (`CUMSUM_BP`, `TENSOR_GRADIENT`) still uses
    `emitPrefixScan` and its own scan attributes.
- **`randomuniform`: S's `CUSTOM_UNIFORM_RANDOM` is kept, with R's seed added.**
  - **What S's version supports:**
    - Bounds from the two TArgs or from the min/max scalar inputs.
    - The shape input bound as a structural i32 operand.
    - f64 `random_argN` attributes.
  - **R's version and why it lost:** R's `UNIFORM_RANDOM` registration accepted only
    the TArg form and ignored the shape input.
  - **Ported from R:** the seed. The emitter now carries `seedIntegerArgument = 1`, and
    admission accepts IArg 1. A non-zero seed fixes the staged generator state through
    `helpers::applySeedArgument` on every execution and replay, as the native op does
    (ADR-0126).
  - **Removed:** R's `randomuniform` sub-branch of the `UNIFORM_RANDOM` admission. The
    legacy `UniformDistribution` keeps `UNIFORM_RANDOM`.
  - **Tests added:**
    - `VulkanGeneralOpCoverageTest#customUniformSeedArgumentFixesTheStream`: seeds 42, -7
      and 2^40 + 1, from two different generator states, in both the TArg form and the
      min/max-input form. It checks the draw and the generator state after the op. Seed 0
      draws from the context generator.
    - `VulkanReplayEquivalenceTest#testSeededUniformRandomReplaysTheSeedStream`: a seeded
      DSP plan that reaches REPLAYING. Every step perturbs the generator first and must
      still draw the seed's stream.
- **The merged sampler lowering read the shape as a distribution operand.**
  - **How the merge combined them:** the lowering is R's single Philox sampler, keyed
    by legacy op number, with R's legacy x/y operand mapping. S's custom recipes enter
    it as legacy ops 6, 13, 7 and 0:
    - `random_normal`
    - `random_exponential`
    - `random_bernoulli`
    - `randomuniform`
  - **What broke:** the legacy mapping took each custom op's input 0, the i32 shape, as
    its x or y.
    - `random_normal` failed to compile (`arith.addf` on an `i32`).
    - `randomuniform` was rejected for having inputs at all.
  - **Fix:** a custom op's shape is never read. `randomuniform` takes its min/max inputs
    as the range only when it has no TArgs, as S's lowering did.
  - **Test:** `VulkanKernelEmitterStrictReplayTest#customRandomReplaysOneDeviceKernelWithTheLiveGenerator`.
- **Ignored-input mask kept.** The `ignoredInputMask` operand contract no longer has a
  user, but it stays as a generic facility. Its comments no longer claim that
  `randomuniform`'s shape is ignored.

## Decision 8 closing: `fused_rms_norm_swiglu`

The op keeps S's contract: x has rank ≥ 2 (the leading dims are rows), gamma is
`[H]`, the weights are `[H, P]` and the output is `[lead..., P]`. The backward
computes in DOUBLE when any operand is DOUBLE and in FLOAT otherwise.
`helpers/impl/fused_rms_norm_swiglu.cpp` is the single CPU+CUDA authority. R's
`cpu/` and `cuda/` copies stay deleted, and their performance work is ported into
`impl/`.

- **Output dtype.** R accepted a caller-provided output of any float type; the
  merged body had narrowed that to x's dtype, which failed
  `callerProvidedOutputsAreFilledInPlace`. The forward now accepts HALF, BFLOAT16,
  FLOAT or DOUBLE (`fusedSwiGLUFloating`). The shape function still allocates in
  x's dtype, matching the Java `calculateOutputDataTypes`.
- **gradOut dtype.** gradOut was admitted by `isR()`, which lets FP8 through even
  though no helper is instantiated for it (FP8 is not in `SD_FLOAT_TYPES`). It now
  takes the forward output's set (HALF/BFLOAT16/FLOAT/DOUBLE), so an FP8 gradOut is
  rejected at validation instead of failing in a selector.
- **Backward port.** Ported from R:
  - **Fused SwiGLU derivative.** `siluAndMulBackward` (`helpers/activation_mul.h`,
    CPU in `cpu/activation_mul.cpp`, CUDA in `cuda/activation_mul.cu`) computes
    both pre-activation gradients in one pass with one shared scalar formula
    (`siluAndMulBackwardElement`). It accumulates in
    `AggregateType<promote_type<X, D>>`. It reads every operand of an element
    before writing, so it runs in place over the gate/up buffers. Neither loop uses
    `__restrict__`, and non-contiguous operands go through their own strides.
  - **Accumulating GEMM.** dn = gate·wgᵀ is written with beta 0, then up·wuᵀ adds
    into it with beta 1. This replaces a second temporary and an add.
  - **No needless operand copies.**
    - x is staged into the compute type only when its dtype differs.
    - The weights are staged only when rows > 1 and their dtype differs. One
      row uses MmulHelper's mixed-dtype GEMV in place.
    - All operands are read before the first gradient write, so gradients may
      alias operands without alias copies (`gradientsMayOverwriteTheirOperands`).
    - The weight gradients nᵀ·gate and nᵀ·up are written directly.
- **Forward stays S's.** It is `rmsNormLinear` twice plus `siluAndMul`. The norm
  costs O(MK) against the GEMMs' O(MKN), and the CUDA M == 1 fused kernel already
  covers decode. R's forward also rounded the normalized rows to T before the
  GEMMs, which is a narrowing under the mandate.
- **Vulkan rank ≥ 2.** `FUSED_RMS_NORM_SWIGLU` was rank 3 only.
  - The catalog now registers it for rank 2 to unbounded.
  - The recorder shares one operand-contract admission with `RMS_NORM_LINEAR`
    and `FUSED_GEMM_SWIGLU`, and one rank-generic set of linalg maps. The output
    text is unchanged for rank 3.
  - `lowerBlockFusedProjection` already flattens leading dims through
    `unravelStaticIndex`.
  - The never-set `VULKAN_EMITTER_TRAIT_DISPATCH_BATCH_SEQUENCE` trait and its
    dead geometry branch are removed.
  - Admission still rejects an output whose dtype differs from x, which is an
    honest Vulkan limit and not a fallback.
- **Java/codegen.** No rank-3 assumption in codegen or `SDNN`/`NDNN`. The
  `FusedRmsNormSwiGLU`/`Bp` javadocs said `[batch, seq_len, hidden_dim]` and now say
  rank ≥ 2.
- **Tests.**
  - `FusedRmsNormSwigluTest` gained one-row mixed-dtype cases, a HALF-gradOut
    case and `gradientsMayOverwriteTheirOperands`. CPU: 21/21. CUDA: 42 run,
    0 failures, 0 errors, 0 skipped.
  - `VulkanMatmulShapesTest#fusedRmsNormSwiglu` gained rank-2 decode/prefill and
    rank-4 shapes. `VulkanMatmulShapesTest`: 13/13.
  - `VulkanKernelEmitterStrictReplayTest#remainingFusedForwardDescriptorsCreateSinglePipelinesAndReplay`
    replays ranks 2, 3 and 4, and passes.

## Closing pass: merged-tree fixes found by the test runs (2026-10-15)

The CPU and Vulkan test runs of the merged tree found the following problems. They were
merge leftovers, or old bugs that the merged tests now reach. None had a conflict marker.

### Legacy executors

- **Descriptor entry points (Vulkan).** The `LegacyTensorArg` entry points for pairwise,
  transform, scalar and broadcast now delegate to the `graph::executeVulkanLegacy*` paths
  that the pointer-ABI entry points use.
  - **Removed:** `appendVulkanLegacyExtraParameters`. It knew only MatchCondition and
    MatchConditionBool and threw for every other op.
  - **Why:** the delegation means every op's extraParams goes through the same per-op
    translation, `appendVulkanLegacyFloatingArguments`.
  - `vulkanLegacyExtraParamAsDouble` now reads an extraParams buffer of any
    `SD_NUMERIC_TYPES` dtype. Before, it read six dtypes and threw for the rest.
  - Transform-same now passes its TAD metadata through, where it used to reject it.
- **`VulkanExecutioner`.**
  - The two `executeBroadcast` copies are merged into one.
  - z is allocated before `validateDataTypes(opContext, ...)`, which reads z.
- **`LegacyReduceFloatOp::calculateOutputShape`.** The output shape now takes
  `DataTypeUtils::pickFloatingType` of the input. An integer input reduces to the default
  float type, as `ReduceFloatOp.calculateOutputDataTypes` and the custom
  `reduce_norm1`/`norm2`/`mean` shape functions already do.
- **Element conversion, `TypeCast::convertElement`.**
  - **Before:** host `convertGeneric` and the CUDA `convertKernelGeneric` widened every
    pair through float, or through double when either side was double. An int64 → int32
    constant above 2^24 therefore lost bits.
  - **Now:** built-in types convert directly. Only the framework's own float classes
    (float16, bfloat16, float8, ...) go through float. Host and CUDA share the one
    element rule.

### DSP

- **`getSegmentReplayMode`.** Covered in the build-time duplicates section above. The
  merged definition is in `NativeDynamicShapePlan_gpubackend.cpp`.
- **`buildSegments` on Vulkan replay.** It now applies compiler topology eligibility when
  the segment resolves to `VULKAN_REPLAY`, not only when the mode requires compilation.
  - **Why:** the Vulkan recorder lowers every slot to its own device kernel, and that
    kernel reads live axes and sizes on the device. A helper's host readback
    (`OP_TRAIT_HOST_READBACK`) never runs there, so it must not split the segment.
  - The recorder's emitter validation still decides support, and it fails closed.

### Vulkan lowering and the SPIR-V cache

- **Scatter and get_rows_bp.** S's GENERAL_STAGES scatter stays, and R's ordered
  slice-update schedule is retired (see the scatter bullet in the decisions section).
  get_rows_bp lowers through the GENERAL_GET_ROWS_BP recipe.
  `ScatterSemanticsTest` gained a narrow-dtype get_rows_bp case.
- **Trait bits.** Only DISPATCH_AXIS_ROWS survives, at bit 30. Bit 31 is free.
- **Cache ABI v6 → v7 → v8.** v7 is the scatter/gather schedule change. v8 covers
  lowering changes that keep the module text but change the SPIR-V. The full list is in
  the comment above `VULKAN_SPIRV_DISK_CACHE_ABI`:
  - every float operation in a random-distribution kernel is decorated NoContraction;
  - float mergemax compares bit patterns, so the first of two equal signed zeros wins;
  - rounding to 16-bit float storage goes through integer round-to-nearest-even
    (`roundToStoragePrecision`), because drivers elide an f32→f16→f32 pair;
  - scatter_div and scatter_rdiv quotients are correctly rounded (`emitRoundedDivide`),
    and every residual chain is marked `vulkanSeparatelyRoundedLoc`;
  - scatter updates of another dtype are converted to the output's dtype;
  - reduce3 reads Y at its own TAD (`nd4j.reduce3_y_axes`).

  `SdxModelCompiler.VULKAN_SPIRV_CACHE_ABI` moved to v8 with it, and
  `SdxVulkanCacheAbiContractTest` checks that the two match. `VulkanF64Math.cpp` was added
  to the lowering-ABI sources in `MainBuildFlow.cmake`.
- **Legacy scalar RELU/LeakyRELU.** `usesBroadcastBinarySchedule` now requires
  `argumentContract.alternativeCount != 0`. The legacy scalar forms therefore stay plain
  scalar binary kernels.
- **Narrow integer outputs.** These stay rejected on Vulkan, an honest limit.

### Random

- **DOUBLE draws.** The Philox tests compare against `PhiloxReference`. A DOUBLE draw is
  the 52-bit fraction.
- **Seeded uniform.**
  - **Tests:** `customUniformSeedArgumentFixesTheStream` and
    `testSeededUniformRandomReplaysTheSeedStream` (see the catalog-registrations section).
  - **Registrations:** the duplicate `UNIFORM_RANDOM` registration of `randomuniform` is
    gone. `CUSTOM_UNIFORM_RANDOM` covers both the TArg form and the input form.
- **Integer randomuniform: what was wrong.**
  - UINT32 and UINT64 scaled the raw hash word instead of a unit draw, so their values
    left [min, max).
  - A signed span past T's maximum overflowed T. Examples: the full INT32 range, and INT64
    from -9e18 to 9e18.
  - INT8 and INT16 converted an out-of-range float once the offset passed T's maximum,
    which happens at half the span.
  - Reversed unsigned bounds wrapped.
- **Integer randomuniform: the fix.** All eight integer forms go through
  `scaleUnitIntoIntegerRange` in `RandomGenerator.h`, shared by host and CUDA:
  - the span |to − from| is taken in the unsigned type of T's width;
  - the span is scaled by the float unit draw (32 bits and narrower) or the double one
    (64 bits);
  - the result truncates toward from;
  - reversed bounds mirror below from, as floating draws do.

  Where to − from fits T, the result is bit-identical to the old `from + T(t(to − from))`.
  The draw stays below to even where the span rounds up in the unit's type. The largest
  draw, 1 − 2^-p, takes at least one unit in the last place off the rounded span. That is
  more than the half unit the rounding added, so no clamp is needed. The Vulkan lowering
  computes the same span, mirror and truncation for INT32/UINT32 and, on devices with
  Int64 and Float64, for INT64/UINT64.
- **Integer randomuniform: tests.** `RandomGeneratorPhiloxTest` covers:
  - `integerUniformScalesTheUnitDrawIntoItsRange`: each type ascending, full span (or
    ±9e18) and reversed, checked bit for bit against the reference oracle;
  - `narrowIntegerUniformCoversItsWholeRange`: INT8/UINT8/INT16/UINT16 both ways on CPU
    and CUDA, and the rejection on Vulkan;
  - `integerUniformAdvancesLikeFloatingUniform`: CUDA's integer branch once released its
    generator without advancing it.

### Strict-replay test oracles

These oracles in `VulkanKernelEmitterStrictReplayTest` were wrong, not the kernels:

- opcode 33, FUSED_ROUND, is `sd_round` (half away from zero), not `Math.rint`;
- opcode 40, HardSigmoid, is 0.2x + 0.5, not x/6 + 0.5;
- cumsum_bp's axis gradient is `{0}`;
- gather, gather_nd and get_rows write zero for an out-of-range index (ADR 0128).

### Other tests

- **`VulkanReplayEquivalenceTest`.** The determinant abort test uses n = 8 (two 2×2
  matrices). `matrix_determinant` is rejected at admission.
- **`IncompleteGammaTest`.** The f64 cases are skipped on a Vulkan device without
  shaderFloat64. `VulkanIncompleteGammaF32Test` covers that device.

### Build leftovers

- The duplicate `nativeMbw*` definitions in `NativeOps_control.cpp` are removed.
- The duplicate `VulkanWorkspace.uniqueId` is removed.
- `NativeOpExecutioner_random.cu` declares `dim3`, not `const dim3` (see the build-time
  duplicates section).

### Validation

- CPU before the integer span fix: `RandomGeneratorPhiloxTest`, `ScatterSemanticsTest` and
  `SdxVulkanCacheAbiContractTest` ran 18 tests with 0 failures, 0 errors and 0 skipped.
- Vulkan before the span fix: the seven-class set ran 224 tests with 224 passing.
- CPU with the span fix: `RandomGeneratorPhiloxTest`, `ScatterSemanticsTest` and
  `SdxVulkanCacheAbiContractTest` ran 19 tests with 0 failures (proc-1342).
- CUDA with the span fix: `RandomGeneratorPhiloxTest` 17/17 and `ScatterSemanticsTest`
  18/18 (proc-1344). In the same run `TokenSamplerRandomStateTest` passed its 10 DSP
  cases (AUTO and CUDA_GRAPHS), including the new chained-samplers case, and failed its
  4 positive-seed cases on a test bug (see the next section).
- Vulkan with the span fix is still to run, together with follow-up B below.

## Token sampler, segment backprop and bicubic pass (2026-10-15)

### Token sampler tests

- **Positive-seed bug (test only).** The 4 positive-seed cases compared the
  generator after the sampler with the state taken before `setSeed(SEED + 999)`.
  A seed > 0 leaves the generator untouched (ADR 0126), so the expected state is
  the one captured after the reseed. The test now captures `reseeded` after
  `setSeed` and asserts the sampler leaves it unchanged.
- **`chainedSamplersDspPlanDrawInExecutionOrder`.** Two seed ≤ 0 samplers in one
  DSP plan must draw from consecutive context roots of the framework generator,
  in execution order, and leave it advanced by two contexts, on AUTO and
  CUDA_GRAPHS alike. It passed on CUDA (proc-1344).

### Vulkan follow-up B: seed ≤ 0 staging in the recorder

The recorder keeps the random consumers (token sampler, xtc_filter and the
random-state ops) in record order. Before each replay `prepareReplayInputs` copies
each bound generator once. Each seed ≤ 0 consumer takes `tokenSampleContextRoot` of
its generator's copy, which is then rewound by `kTokenSampleContextSteps`, so two
consumers of one generator get consecutive roots. After the replay the real
generators advance in the same order. Nothing is read back from the device, and
nothing advances when staging fails, which reports through
`lastPrepareReplayInputsFailureReason_`. This closes the follow-up left in the
recorder section above. It still has to compile and pass on Vulkan
(`TokenSamplerRandomStateTest` with the dsp group).

### Segment mean/sqrt_n backprops of integer data

`segment_mean_bp`, `unsorted_segment_mean_bp` and `unsorted_segment_sqrt_n_bp`
rejected integer data with a floating gradient, though the forward ops return a
floating mean for integer data (ADR 0132). The native shape functions now give the
input gradient the input's shape and the gradient's type, and the descriptors
accept integer data. The Java ops infer the same type. The values never read the
data, so nothing narrows. `SegmentSemanticsTest#meanAndSqrtNBackpropsOfIntegerData`
covers every integer data type with every floating gradient type. ADR 0132 is
updated.

### Bicubic: A/B check against TensorFlow closed, two fixes

The A/B check of R's bicubic table against TensorFlow's `resize_bicubic_op.cc` is
done. Both coefficients (-0.5 Keys for half-pixel, -0.75 otherwise), `exclude_outside`,
the bounds, the renormalization and the y-then-x order match on CPU and CUDA. Two
things did not match:

- **Ties.** `getWeightsAndIndices` picked the table entry with `sd_round`, which
  moves halves away from zero. TensorFlow uses `lrintf`, which rounds halves to even.
  It now uses `sd_rint`. A 3-to-2048 column resize hits exact halves, and
  `bicubicTableHalvesRoundToEven` requires at least 64 columns where the two
  roundings differ, then checks native FLOAT and DOUBLE images against the ties-to-even
  reference.
- **Output type.** The native shape function allocated FLOAT32 for every image type
  (a DOUBLE image lost precision), and the Java op inferred the image's type (HALF or
  BFLOAT16 where native gave FLOAT32). Both now give DOUBLE for a DOUBLE image and
  FLOAT32 otherwise, as for bilinear. The shape function also builds its descriptor
  through `ConstantShapeHelper::createShapeInfo` and no longer leaks the heap copy.
  `bicubicOutputTypeOfEveryImageType` checks the allocated type and the Java inference
  for DOUBLE, FLOAT, HALF, BFLOAT16, INT32, INT64 and UINT8.

ADR 0134 is updated. `helpers/cpu/image_resize.cpp` held the coefficient table and
the five resize kernels of `image_resize` in `std::unique_ptr` (S and R alike; banned in
libnd4j). The table is now a `std::vector`, and the kernels are stack objects passed
by address. Ownership and lifetimes are unchanged.

### Area resize: line-by-line audit closed, one fix

The merge took R's area path. On CPU and CUDA it matches TensorFlow's
`resize_area_op.cc` term for term:
- the float coordinates `y * scale` and `(y + 1) * scale`;
- floor/ceil spans;
- the edge weights (`start_scale`, `end_minus_one_scale`, the row weight with its
  `1.0` branch);
- `Bound`, `needs_bounding` and `1 / (hs * ws)`;
- the float sums, in the same order.

R's CUDA row cache of `ceil(heightScale) + 2` rows is sound. Rounding is monotonic
and integers are exact in float, so `ceil(round((y+1)s)) - floor(round(ys))` is at
most `ceil(s) + 1`.

One defect, in S and R alike: the patch sums wrote `sum += a * b`. nvcc contracts
that into a multiply-add by default, and GCC does too on the builds with `-mfma`
(default `-ffp-contract=fast`). So the CUDA, AVX2 and baseline CPU artifacts could
differ in the last bit, and from TensorFlow. Every product and every sum next to a
product now rounds through `reproducible::multiply`/`add`, as bilinear and bicubic
already do. The middle loop is pure addition and stays as it was.
`areaRoundsEveryProductAndSumOnItsOwn` checks both backends bit for bit against a
separately rounded float reference. It requires at least 32 elements where a
multiply-add model of the loop gives other bits. ADR 0134 is updated.

The output stays FLOAT32 for every image type. This is TensorFlow's contract and
both S's and R's, and the arithmetic is float, so a DOUBLE output would hold no
more information.

### `image_resize` method skips

`TestTransformOpValidation#testImageResize` skipped Lanczos5, Mitchellcubic and Area
with "Methods failed". The skip is removed, and the test runs every method.

### Shape function leak sweep

`CONSTANT`, `createFromExisting` and `bufferForShapeInfo` copy a descriptor into the
constant cache and leave the caller's buffer alone. A shape function that builds a
descriptor and returns only the cached copy leaks the original on every call, and
shape functions run on every eager call and every DSP shape pass. 86 op files
(nn 23, parity 14, loss 10, transforms 9, linalg 8, datatypes 7, images 4, tsne 3,
and the legacy broadcast/pairwise/reduce/scalar/transform ops) now free it with the
call that matches the allocator:

- `ShapeBuilders::copyShapeInfo`, `copyShapeInfoAndType`, `createShapeInfo` and
  `createScalarShapeInfo` use `new[]`, whatever workspace they are passed, so their
  results are freed with `delete[]` after `CONSTANT`.
- `ALLOCATE(…, workspace)` (and `ShapeBuilders::createSubArrShapeInfo`) is freed
  with `RELEASE(…, same workspace)`. With a workspace that is a no-op, as the
  workspace owns the memory; without one it frees.
- `Loops.h` `reduceDefault` built its two TAD descriptors through
  `createSubArrShapeInfo` without the workspace it then released them to. It now
  passes `workspace` to both, so allocation and release agree.

The cases with several returns or shared outputs were each checked by hand. These
include `sconv2d_bp` (four exits), `lu` (both branches), `eig`, `gruCell` (one
descriptor for four outputs), `lstmCell` (ALLOCATE(ws) → `bufferForShapeInfo` →
RELEASE(ws)), `pointwiseConv2d` (`copyShapeInfoAndType` → `CONSTANT` → `delete[]`)
and `conv2d` (`new LongType[]` → `createFromExisting` → `delete[]`, with its
permuted copies). The sweep frees a descriptor only after its cached copy is taken,
never one that is returned. The losses, conv backprops, recurrent ops, `lu`/`eig` and tsne ops run in the CPU
and CUDA validation sets below.

### Vulkan sampler gap

`gpu_top_k_sample` and `gpu_top_p_sample` have no Vulkan emitter in S, in R or in
the merge (see the ADR 0126 sampler overload note above). They fail closed on Vulkan.

### `dot_product_attention_v2` backward invariants

The open invariant was grouped-query attention: one `[batch, length]` query or value
mask must serve every query head of a group, and the key/value gradients must sum
over the group. `TestDotProductAttentionV2MaskGradients#testGqaBackwardWithQueryAndValueMask`
runs rank 4 BSHD with 4 query heads over 2 key/value heads and both masks. It checks
the output, the weights and dQ of every query head, and dK and dV of every key/value
head, against a closed form that adds the per-head gradients of each group. The other
cases of the class already cover rank 3, rank 4 without groups, each mask alone, no
mask, FLOAT, dropout with a query mask and SameDiff's gradients over a masked batch.

The Vulkan query-mask port is present in the merge (the recorder and the
lowering take the query mask with the Keras semantics of the native port). Its
runtime gate is the Vulkan run of this class.

### Conversion codecs and their selective instantiation

The audit of `convertDataEx` and the type-conversion matrix is closed:

- **THRESHOLD/FTHRESHOLD** work on every backend: CPU on the host, CUDA through the
  device staging of `convertToThresholdCuda`/`convertFromThresholdCuda`, and Vulkan on
  the host. The encode also writes the source (the residual).
- **Vulkan residual.** `VulkanNDArrayFactory.convertDataEx` wrote the residual on the
  host without marking the source buffer, so a later device read saw the old values.
  It now marks the source converted on the host for THRESHOLD and FTHRESHOLD. The
  factory's fully qualified names are now imports.
- **R's threshold test** built the encoded buffer as a plain INT32 array, which only
  CPU accepted. `TypeConversionPrecisionTest#thresholdEncodingRoundTrip` now uses a
  `CompressedDataBuffer` on every backend and checks the decode and the residual.
- **Selective builds.** A pair of types that the build leaves out of the conversion
  selectors throws; no pair falls through to a copy. FLOAT8 pairs are covered by
  `ConvertDataExContractTest`.

### Double rounding into the narrow float types

A double, or an integer above 2^24, narrowed to HALF, BFLOAT16 or FLOAT8 through a
float rounded twice. The first rounding can land exactly on a midpoint of the narrow
type, and the second then rounds to even the wrong way: 1 + 2^-11 + 2^-40 became 1.0
in HALF instead of 1 + 2^-10. This is not a merge regression; S's and R's type
constructors did the same, and so did the old `Mid=double` conversion path.

The fix is at the root, in the types:

- `types/round_to_odd.h` (new) rounds a double, or a 32/64-bit integer, to the float
  that is rounded to odd: truncate toward zero, then set the low bit if the result is
  inexact. Rounding that float to nearest into any type with at most 22 significant
  bits gives the single rounding (Boldo and Melquiond). An int64 above 2^53 first
  folds its low 11 bits into a sticky bit, since round-to-odd composes. A finite
  double beyond float's range becomes ±FLT_MAX.
- `float16` and the two `float8` types round a double to odd before narrowing.
  Integers need no such step for them: one that float rounds is above 2^24, beyond
  their range.
- `bfloat16` has float's range, so it rounds a double and every 32/64-bit integer to
  odd first.
- The legacy `int8`, `int16`, `uint8` and `uint16` classes take the same path for a
  double. They truncate, and the float rounded to odd truncates as the double does.
- `TypeCast::convertElement` narrows a double or a wide integer into the framework
  types through the same float. It still goes through a float, never
  `static_cast<T>(S)`, because `float16(unsigned short)`, `bfloat16(uint16_t)` and
  `bfloat16(int16_t)` take raw bits. The CUDA conversion kernel uses
  `convertElement`, so both backends agree.

One visible change: a double beyond float's range now saturates to 448 in
FLOAT8 (E4M3), its contract, instead of NaN. HALF, BFLOAT16 and FLOAT8_E5M2 still
round FLT_MAX to infinity.

`TypeConversionPrecisionTest#narrowFloatTypesRoundOnce` checks exact results for
each type at a midpoint plus 2^-40 (and its negation), a plain midpoint that must
still tie to even, E4M3 saturation, INT64 and INT32 into BFLOAT16 (including values
above 2^53 and `Long.MIN_VALUE`), and the `convertDataEx` DOUBLE to FLOAT16 path.

### Decision 7: the two `segment` rewrites reconciled

The merge took R's `segment.cpp`/`segment.cu` over `segment_semantics.h`, with S's wide
accumulators. A line-by-line check against S found three S behaviours missing:

- **The readback wait.** R's CUDA `segmentIdsCheck` waited for its 24-byte report
  with `cudaStreamSynchronize`. S waited with `DebugHelper::syncForHostRead`, which
  waits on that stream only and is the file's readback convention. Restored.
- **Validation under a CUDA graph capture.** R skipped validation entirely while the
  stream was capturing, so a captured call accepted any ids. S validated ids whose
  host copy is current and threw for ids produced on the device. Restored, with the
  rules written once: `sortedIdViolation`, `rangeIdViolation` and `idBefore` in
  `segment_semantics.h` serve the CPU check, the CUDA check kernels and this host
  check. `host::readIds` is shared by CPU and CUDA.
- **Shape agreement.** S's `segmentShapesAgree` is not needed. The op REQUIREs and
  the `prepareOutputs` shape check reject every case it covered: a caller output of
  the wrong shape, ids that are not one per row, sorted ids that are not a vector, a
  gradient of another rank or trailing dimensions, and a backprop output that is not
  the input's shape. `SegmentSemanticsTest#mismatchedShapesAreRejected` covers each
  one for every op, sorted and unsorted.

The validation decides on the host, so a replayed capture would freeze the decision.
`segment_{sum,mean,max,min,prod}` and `segment_softmax` now declare
`OP_TRAIT_HOST_READBACK`, as the `unsorted_segment_*` ops already did, and DSP runs
them live between captured segments. The cost is one small stream-ordered readback per
call, and it only applies on CUDA. The sorted shape functions already read the last id on the host every
call to size the output. A graph around a segment op now splits into two captured
segments with the op live between them. `segment_sum` also dropped
`OP_TRAIT_BACKWARD`, a forward op mislabelled. `DspHostReadbackGapContractTest` is
now parameterized over `unsorted_segment_sum`, `segment_sum` and `segment_softmax`.
Each runs with device-produced ids between two captured matmul chains, and every
step must match op-by-op execution. ADR 0132 records the contract.

### CUDA NMS parity with the CPU contract

CUDA `non_max_suppression`, `_v3` and `_overlaps` follow `image_suppression.h` as
the CPU helper does:

- the same candidate rule (V2 keeps `score >= threshold`, V3/OVERLAPS keep `>`);
- the same suppression rule (V2 suppresses on `similarity > threshold`, V3/OVERLAPS
  on `>=`);
- the same visiting order (higher score, then lower index);
- `NmsAccType` arithmetic (float, double for double).

`nmsRankKernel` places each box with a grid-strided count and no sort.
`nmsSelectKernel` runs the greedy selection in one block, with each step's overlap
checks spread over its threads and joined by `__syncthreads_or`.

Three cleanups:

- `image_suppress_nonmax_overlap` was a launch-dims entry for kernels that the
  one-block select kernel replaced. It is removed from `LaunchDims.h` and both
  `LaunchDims.cu` maps.
- `image_suppress_select` defaulted to a grid of 256 that the launcher never used.
  It now defaults to 1, and the launcher rejects any other grid, as well as a block
  outside 1..1024, instead of silently ignoring it.
- A stale comment in `NonMaxSuppressionTest` described the deleted kernels.

The boundaries are already tested: `NonMaxSuppressionRuntimeCountTest`
(`scoreEqualToThreshold`, `iouEqualToThreshold`, tied scores, NaN and signed zero,
1500 boxes against the reference, every variant, type and argument form) and
`NonMaxSuppressionCombinedTieThresholdLimitTest`. `DspDynamicOutputSizeTest` runs
NMS live inside CUDA_GRAPHS plans: the ops are `DATA_DEPENDENT` and
`DYNAMIC_OUTPUT_SIZE`, and the helper rejects a capturing stream.

### KV test helpers merged, the three classes reconciled

R's `InGraphKvDecoderInputs` and S's `InPlaceKvTestInputs` are now one helper,
`InGraphKvDecoderInputs`, and `InPlaceKvTestInputs` is deleted:

- **Prefill** (more than one token, from position 0) uses R's path:
  `DecoderInputBuilder` with the causal mask replaced by the pipeline's bias over
  the caches' `maxKvLen` positions.
- **Decode** (one token) uses S's path: the arrays the pipeline's in-place
  ONNX-MHA decode passes (causal and attention masks over `maxKvLen`, `position_ids`
  and `cache_position` at the step).
- **S's checks, kept:**
  - `kvBuffers` asserts the in-place contract (`isOnnxMhaInPlaceKvCache`) and BHSD
    placeholders;
  - `stepInputs` asserts that every decoder input is built;
  - `stepInputs` asserts that each cache is passed through by identity
    (`assertSame`). A copy would take the in-place K/V writes and leave the caller's
    cache stale.

`TestNativeDecodeLoopRegression` moves to the merged helper. `TestVLMDecodeNaNIsolation`
equals R apart from the CUDA version in its javadoc. In `TestDspValidation`:

- **The D2D check was vacuous.** It ran only when the snapshot had D2D entries, so a
  plan that staged nothing passed. It now requires at least one staged variable input
  (`StepSnapshot.stagedInputCount()`) and asserts that every staged copy fired.
  Managed passthrough inputs (in-place K/V, mutable non-feed inputs) are read from the
  caller's buffer, have no D2D copy, and are counted separately
  (`managedPassthroughCount()`).
- **Stale comments fixed.** Comments said the pipeline runs a `dup()` of the decoder;
  the test config turns the pipeline optimizer off, so the pipeline runs the decoder
  itself.
- **S's TF32 strictness kept:**
  - `requiredMatchRateAgainstFp32` is the full required rate;
  - `testTf32ImpactIsolation` asserts nonempty outputs;
  - match rates divide by the longer token sequence.
- **Left as inherited from B, unchanged on both sides:**
  - `testOutputAccuracy` caps the TF32 rate at 0.15;
  - `testOptimalFlagBisection` uses `hasTf32 ? 0.15 : 0.90` over the shorter
    sequence.

  These are bisection and diagnostic gates, not part of this merge.

The helper's decode causal mask matches the pipeline's in-place ONNX-MHA decode: 0
through the step, `MASK_FILL` after it. The one difference: the pipeline always passes
FLOAT, while the helper casts to the placeholder's declared type. This is the same
array for the FLOAT-declared imported decoders the tests drive.

### Java half/bf16 write rounding

The native types now round once (see the double rounding section), but a Java write
still went through JavaCPP's indexers. `HalfIndexer.fromFloat` rounds ties away from
zero and saturates the floats in [65520, 65536) to 65504; `Bfloat16Indexer.fromFloat`
truncates. A value written from Java therefore disagreed with the same value cast
natively.

- **One encoder.** `ArrayTypeConverters.fromFloat` and `toBFloat16(float)` already
  port `cpu_float2ihalf_rn` and `bfloat16::operator=`. `HalfPrecisionRounding`
  (nd4j-api) delegates to them.
- **Rounding indexers.** `RneHalfIndexer` and `RneBfloat16Indexer` extend the raw
  indexers and encode through those ports. Every buffer that built a plain
  half/bf16 indexer now builds them: CPU (`BaseCpuDataBuffer`, four sites), CUDA
  (`BaseCudaDataBuffer`, four), Vulkan (`VulkanDataBuffer`), `Nd4j`'s indexer
  factory, `TensorflowConversion` and `TVMUtils`.
- **No double rounding from Java either.** `ArrayTypeConverters.floatRoundedToOdd`
  ports `sd::floatRoundedToOdd` for a double and for a long (with the 2^53 sticky
  fold). Double writes to HALF and BFLOAT16, and int/long writes to BFLOAT16, go
  through it: scalar `put`, bulk `put`/`setData`, and `toHalf(s)`/`toBFloat16`/
  `longToBFloat16`/`toBfloats`. An integer write to HALF needs no such step: any
  integer a float rounds is beyond half's range.
- **Serialization.** `BaseDataBuffer` wrote HALF and BFLOAT16 elements with the
  JavaCPP encoders. It now writes them with `halfBits`/`bfloat16Bits`.
- **Bit patterns are copied.** CPU `setData(short[])` decoded each half/bf16 bit
  pattern and re-encoded it, which canonicalized NaN payloads. It now copies the bits,
  as CUDA does.
- **CUDA int/long `setData`.**
  - BFLOAT16 narrowed each value to a short and passed it to `setData(short[])`,
    which copies bit patterns, so 3 became the bfloat16 with bits 0x0003.
  - HALF narrowed to a short before encoding, so values outside 16 bits wrapped.

  Both now encode the int or long values directly.

`HalfPrecisionWriteRoundingTest` covers this:

- `floatWritesRoundToNearestEven`: ties, the [65520, 65536) band, subnormals;
- `doubleWritesAvoidDoubleRounding` and `longWritesAvoidDoubleRoundingForBfloat16`:
  midpoint plus 2^-40 and the 2^53 fold;
- `bulkSetDataMatchesNativeCast`: every bulk form, against a native `castTo`;
- `shortSetDataCopiesBitPatterns`: NaN payloads.

### npy and npz reading and writing

S and R carried the same npy code from B. Auditing it for the dtype and leak rules
found defects on both sides of the JNI boundary.

**Native reader (`cnpy.cpp`):**

- **F-order files were read as C-order.** The parser compared five characters,
  `True,`, against the four-character `True`, so `fortran_order` was always false
  and every F-order file was silently transposed. It now compares four characters.
- **Descriptors.** `dataTypeFromHeader` maps `b1` and `i`/`u`/`f` of 1, 2, 4 and 8
  bytes. Anything else (`<f16`, complex types) is UNKNOWN, and
  `shapeBufferForNumpy` rejects UNKNOWN before the shape builders. A big-endian
  descriptor (`>f4`) is rejected; it was read as little-endian.
- **Truncated input.** `loadFile` rejects a short read. The file and pointer header
  parsers check the magic, the version and the closing `'\n'`. A raw native pointer
  has no size, so its bounds are checked on the Java side (below).
- **Leaks.** RAII closers release the file and the partial npz on every throw.
  `loadNpyFromFile`, `npzLoad` and `mapFromNpzFile` (which allocated the map before
  a load that could throw) are fixed.
- **Writer.** `npy_save` checks every write. Append mode validates the existing
  header and throws if the header size would change. `createNpyHeader` rejects a
  type with no descriptor.

**npz map API (`NativeOpsHelpers_DataBuffers_npz.cpp`):**

- `getNpyArrayNameFromMap` returned `""` for every index. It now returns the map's
  name, which stays valid until `deleteNPArrayMap`.
- `getNpyArrayFromMap` allocated a struct before the search, and an index past the
  end leaked it. It now allocates on a match and returns null otherwise.
- `deleteNPArrayMap` deleted the map without its arrays' data. It now calls
  `destruct()` first.

**Java (`BaseNativeNDArrayFactory`, `Nd4j`):**

- **One write path.** `npySource` admits only the types NumPy can describe. BFLOAT16
  and the FLOAT8 types throw `IllegalArgumentException`; they used to write a header
  NumPy cannot read. A view, an F-order or a broadcast array is copied to dense
  C-order, because the writers declare `fortran_order: False` and copy from offset 0.
- `writeAsNumpy` (file and stream), `toNpyByteArray`, `convertToNumpyBuffer` and
  `convertToNumpy` all go through `npySource`/`npyHeader`/`npyBody`/`writeNpy`. They
  produce identical bytes, and the body is staged in bounded chunks.
- **Ownership.**
  - `convertToNumpyBuffer` returns an owned, detached copy. It was a wrapper around
    a native buffer that nothing freed.
  - `convertToNumpy` documents that the caller frees it with `releaseNumpy`, and it
    reports its size.
  - The reader copies the body into an owned buffer instead of wrapping per-type
    JavaCPP pointers that no deallocator freed.
  - `createFromNpyFile` releases the native file buffer.
- **Bounds.** A pointer that knows its size (a Java buffer, a file) is checked to
  hold the preamble, the header and the body before anything is read.
- **Errors.** Native read and parse failures used to leave the error context set,
  which failed the next unrelated op. They are cleared and rethrown as
  `IllegalStateException`. A missing file is an `IllegalArgumentException`. The
  element size must match the dtype.
- **Coherence.** `ensureLocation(HOST)` runs before the body is read, and
  `tagLocation(HOST)` after a host write, so CUDA and Vulkan read and upload current
  data.
- **npz.** `createFromNpzFile` reads through `ZipFile`, so stored, deflated
  (`savez_compressed`) and ZIP64 archives all load. A failed load closes the arrays
  it already read.
- **`Nd4jValidator`.** The message check is null-safe.

**Left as is, with the reason:**

- Shapes are `unsigned int` in cnpy, so a dimension of 2^32 or more truncates.
- Version 2 and 3 headers are rejected rather than read.
- The native npz reader reads stored entries only. Java does not use it; a compressed
  entry throws.
- `getNpyArrayShape` returns `new[]` memory with no release API. Nothing calls it.
- `'<f1'` still reads as FLOAT8 so that existing files load, but the writers reject
  FLOAT8.

`NumpyFormatTests` covers this:

- a round trip of every NumPy-describable type (bytes, file, stream);
- unsigned values above the signed range (`<u8`, `<u4`);
- F-order reading;
- `<f2`, `<f16` and `>f4`;
- truncated buffers and files;
- the BFLOAT16/FLOAT8 rejection on every writer, which must leave no file behind;
- views, transposes and F-order arrays written as dense C-order through every writer;
- scalar and empty shapes;
- stored and deflated npz, plus a malformed archive;
- the native npz map API: names, structs, the past-the-end index, and rejection of a
  deflated entry.

`DataBufferTests` covers the buffer serialization path.

### Validation

To run on CPU, CUDA and Vulkan:

- `SegmentSemanticsTest`, `SegmentMeanIntegerExactnessTest`,
  `TokenSamplerRandomStateTest`, `ImageResizeParityTest`, `ResizeAreaOutputViewTest`,
  `TestTransformOpValidation#testImageResize*`, `RandomGeneratorPhiloxTest`,
  `ScatterSemanticsTest`;
- `TestDotProductAttentionV2MaskGradients`, `TypeConversionPrecisionTest`,
  `ConvertDataExContractTest`, `BatchedGemmLayoutTest`, `NonMaxSuppression*`;
- `HalfPrecisionWriteRoundingTest`, `NumpyFormatTests`, `DataBufferTests`;
- the shape functions of the leak sweep (losses, conv backprops, recurrent ops,
  `lu`/`eig`, tsne);
- on the GPU backends, the KV-helper users `TestDspValidation`,
  `TestNativeDecodeLoopRegression` and `TestVLMDecodeNaNIsolation`;
- on CUDA, `DspHostReadbackGapContractTest` and `DspDynamicOutputSizeTest`.

Then the DSP gate on CUDA.

## CPU validation-run fixes (2026-10-15)

The first CPU run of the validation list above failed in four places. All four
causes are fixed at the root.

### The default floating type reaches native

- **The bug.** `Nd4j.setDefaultDataTypes` set only the Java default. Native shape
  functions that pick a floating type for integer input therefore kept FLOAT:
  integer MEAN/SQRT_N segments, and `range` with floating arguments and no type
  argument. The Java ops predict `Nd4j.defaultFloatingPointType()`, which is DOUBLE
  under `BaseND4JTest`. SameDiff saw one type and execution produced another.
- **The fix.**
  - `setDefaultDataTypes` now sets the native default first through
    `Environment.setDefaultFloatDataType`, on the CPU, CUDA, Vulkan, Metal and
    Hexagon environments. Native rejects a type the build excludes, and then
    neither default changes.
  - `CoreConfig.cpp` accepts any floating type the build includes, not just
    FLOAT, DOUBLE and HALF.
  - `Range` drops its fixed `DEFAULT_DTYPE = FLOAT` (nothing else used it). It
    predicts what the native shape function picks: the input type, INT or LONG for
    integer arguments, or the default floating type.
- **Tests.** `SegmentMeanIntegerExactnessTest` runs under both FLOAT and DOUBLE
  defaults. `SegmentSemanticsTest` predicts the default floating type for integer
  MEAN/SQRT_N.

### Segment HALF/BF16 reference

ADR 0132 accumulates HALF, BF16 and FLOAT in FLOAT and rounds once to the output
type, so a HALF sum past 65504 is Inf.

- `SegmentSemanticsTest`'s reference now rounds to HALF/BF16 the same way
  (`roundTo`, `roundBinary`).
- The accumulators paragraph of ADR 0132 states the rule.

### `equalsWithEps` and infinities

Two same-signed infinities differ by NaN, which is never within eps, so an array
equal to itself compared unequal.

- The scalar branch now matches `val == val2`.
- The array branch ORs `eq` into the within-eps mask.
- NaN still equals nothing.
- `EqualsWithEpsInfinityTest` covers it.

### oneDNN and ARM resize helpers (ADR 0134)

The CPU `ImageResizeParityTest` failures `nearestWritesEveryImageOfALargeBatch` and
`nearestKeepsItsTypes` came from the oneDNN `resize_nearest_neighbor` helper.

**What was wrong with the oneDNN helper:**

- It described the NHWC image as dense NCHW, so it read and wrote the wrong
  elements.
- It was taken in every mode, although oneDNN has one nearest rule,
  `roundf((y + 0.5) * in / out - 0.5)`, and the op has three: floor with half pixel
  centers, round with aligned corners, and floor otherwise.

**What it does now:**

- It gives oneDNN the image's own strides in `{N, C, H, W}` order, so rank 3 and 4
  images and views both work.
- It is admitted per axis only when oneDNN's index equals the op's
  (`helpers::resizeNearestSourceIndex`, a new header) for every output row and
  column. That costs O(H + W) at admission, is exact in every mode, and keeps
  oneDNN in bounds.

**The ARM NEScale nearest helper** had two pre-existing bugs:

- It ignored both boolean arguments.
- It passed `true` as `ScaleKernelInfo`'s `use_padding`, where a comment called it
  `align_corners`.

It now maps half pixel centers to `SamplingPolicy::CENTER`, passes the aligned
corners, and uses the same per-index admission.

**Both helpers** reject `align_corners` with `half_pixel_centers`. The op rejects
that pair, and an admitted helper runs instead of the op body.

**Helpers removed**, because they cannot match ADR 0134:

- oneDNN and ARM `resize_bilinear`: they interpolate in f32, the op in DOUBLE.
- ARM `crop_and_resize`:
  - NECropKernel rounds box corners to whole pixels;
  - and it clamps an out-of-batch box index into a read past the images, where
    the op extrapolates.

The ARM helpers were checked against the ACL sources only; no ARM build runs here.

`ImageResizeParityTest#nearestOfFloatImagesWithAndWithoutTheOneDnnHelper` covers
FLOAT images:

- run with helpers allowed and with helpers disallowed;
- admitted and non-admitted sizes, in all three modes;
- rank 3 views, every input layout, an output view inside NaN, and 1025 images;
- on a oneDNN CPU build, op timing asserts that the helper runs exactly where it is
  admitted.

### Resize helpers that fell off the end

The CPU build warned `control reaches end of non-void function` on the resize
entry points that end in a type selector (`resizeNeighborFunctor`,
`resizeBicubicFunctorA`, `resizeAreaFunctor`). The selector's default case throws
only when exceptions are enabled. Without them, these functions returned an
indeterminate `Status`. `resizeBilinearFunctor` and the antialiased bicubic
returned `OK` for a type the selector had rejected.

All nine entry points now return `Status::VALIDATION` after the selector: five on
CPU (bilinear, nearest, bicubic, area, antialiased bicubic) and four on CUDA
(bilinear, nearest, bicubic, area). That line is reachable only for a rejected
type.

### Stale generated bindings of the Metal, Hexagon, TPU and minimizer backends

R changed `freeNativePlanCache` to return the free status: `int` in
`NativeOpsDsp.h` and in `NativeOps`. R regenerated the CPU, CUDA and Vulkan
bindings, but not the checked-in `Nd4jMetal`, `Nd4jHexagon`, `Nd4jTpu` and
`Nd4jMinimal`. Those still declare `void`, so their modules no longer compiled.
The `~/.m2` Metal preset jar was also stale. Its constructor was private, where
the source has it protected. The four bindings are regenerated by their own
`javacpp-parser` executions from the current headers. They are not hand-edited.

How they were regenerated:

- The four presets were installed first, so the parser read current preset classes.
- Each backend ran `generate-sources` only, against the CPU `blasbuild` headers:
  - Hexagon and TPU need `-Dlibnd4j.parserOutputPath=libnd4j/blasbuild/cpu`, because
    they have no `blasbuild` of their own.
  - The minimizer also needs the `non-functrace` profile. Its javacpp execution lives
    in an `activeByDefault` profile that any explicit `-P` switches off.

What changed in the bindings:

- All four now declare `int freeNativePlanCache`. They were regenerated again once
  `freeAbandonedNativePlanCache` became `int` and the duplicate
  `releaseOrphanedNativePlanCache` was removed (D1).
- Metal, Hexagon and TPU also picked up 105–186 lines of ordinary header drift.
- `Nd4jMinimal` had not been regenerated for much longer: +1172 lines of NativeOps
  growth it had been missing. No op classes were added.
- No hand-written code needed changes.

`-Pmetal,hexagon,tpu,minimial-cpu,non-functrace -Djavacpp.parser.skip=true compile`
of the eight preset and backend modules succeeds.

## CUDA validation-run fixes (2026-10-15)

The first CUDA run of the validation list ran 586 tests: 2 failures and 63 skips.
Both failures are fixed at the root:

- `NumpyFormatTests#testNpyUnsignedValuesAboveTheSignedRange`;
- `DspHostReadbackGapContractTest#testPrefixTensorAxesStayLiveAndStaticAxesCapture`
  in TRITON mode.

A failed native plan cache teardown is also no longer mistaken for a lease.

### Unsigned integer buffers kept only part of their range

The npy test read the `<u4` value 4294967295 back as 4294967296. On CUDA, the
unsigned buffers moved values through narrower types:

- `CudaUInt32DataBuffer` and `CudaUInt64DataBuffer` overrode the double reads
  (`getDouble`, `getDoublesAt`, `asDouble`, `asInt`) to go through `float`, which
  holds 24 bits. Their `setData(float[])` and `setData(int[])` went through `short`.
  All of these overrides are removed, so the base buffer's typed paths serve both
  classes.
- `CudaUInt16DataBuffer`, `CudaShortDataBuffer` and `CudaUByteDataBuffer` rounded
  `setData(double[])` to float first. That rounding can carry a value across an
  integer boundary before the truncation. The overrides are removed.
- In `BaseCudaDataBuffer.setData(double[])` and `setData(float[])`, UINT32 and UINT64
  fell through to the INT and LONG cases. Those cases cast with `(int)` and `(long)`,
  which saturate at 2^31 and 2^63. Both types now store the unsigned bit patterns
  (`ArrayTypeConverters.toUInt32Bits` and `toUInt64Bits`). UINT16 now has its own
  case.
- A double or float `put` into UINT64 (`BaseDataBuffer`) used
  `BigInteger.valueOf((long) element)`, which saturates at 2^63. It now goes through
  `toUInt64Bits`. `ArrayTypeConverters.toBigInteger(float[])` and
  `toBigInteger(double[])` also keep the unsigned magnitude at or above 2^63.

`DataBufferTests#testIntegerBuffersKeepTheirFullRange` checks the fix. Each value it
uses changes if it passes through a float, a short or a saturating signed cast. The
test writes the values with `setData` of double, float and int arrays and with `put`.
It reads them back with `getDouble`, `getLong` (the bit pattern), `asDouble` and
`getDoublesAt`. It also covers UINT16, SHORT and UBYTE values that rounding to float
carries across an integer boundary.

| Backend | Result |
|---|---|
| CUDA | 80 tests, 0 failures, 2 skips (`NativePlanCacheOwnerReleaseTest`, `DataBufferTests`, `HalfPrecisionWriteRoundingTest`, `TypeConversionPrecisionTest`, `NumpyFormatTests`) |
| CPU | 50 tests, 0 failures |

The two skips are `@Disabled` tests that predate the merge: the large-heap npy write
and `testAbsentNumpyFile_2`, which reads a Windows path.

### A failed plan cache teardown is not a lease

`freeNativePlanCache` returned 0 both when a borrower's lease kept the cache and when
the teardown failed. In both cases `NativePlanCacheOwner.free()` reported "kept by a
lease" and waited for a release at collection.

The CPU, CUDA and Vulkan `NativeOps_dsp` now catch around the teardown, record the
error and return -1. The contract (`NativeOpsDsp.h`, `NativeOps.java`):

- 1: the cache was destroyed, or the handle was null.
- 0: a lease kept the cache.
- -1: the teardown failed.

On -1, `free()` throws `IllegalStateException` with the native message. It keeps the
handle and its frozen count, so a retry can destroy the cache. `NativePlanCacheOwnerReleaseTest`
adds `unleasedCacheIsDestroyed`, `failedFreeIsRaisedAndKeepsTheCache` and
`leasedFreeIsRefusedWithoutFailure` to the two tests from the lifetime closing pass.
The failure and the lease are injected through a `NativeOps` proxy. CUDA: 5/5.

### A scan axis produced on the device was replayed stale under TRITON

`DspHostReadbackGapContractTest#testPrefixTensorAxesStayLiveAndStaticAxesCapture`
builds `cumsum(x, axis)` with `axis = abs(a)`. It changes the axis at every step. In
TRITON mode, step 3 used the axis from step 2. There were two independent faults.

**1. The segment became a monolithic graph.**

- Neither `abs` nor `cumsum` has a Triton kernel, so every slot of the segment is a
  gap. `executeSegmentWithGpuGraph` sent every all-gap segment to native-only
  capture. That path records the whole segment into one CUDA graph, so the graph
  baked in `cumsum`'s host decision about the axis.
- Fix: a segment with a slot that `requiresLiveHostExecution()` (host readback,
  dynamic output size or a native host loop) now takes the ordered composite path,
  even when every slot is a gap. That path keeps the slot live and captures the
  capture-safe runs around it. Native-only capture is left to all-gap segments with
  no such slot.
- A composite schedule used to begin a merged capture only at a Triton island.
  `planMergedCaptureGaps` gains `allowGapLeaders`. It is set for schedules without
  islands, and lets a capture-safe gap that launches device work begin a capture.
  A gap made only of views and frozen constants records no node, so it can only
  extend a capture. `segDispatchCaptureOrDirect` begins the capture through one
  `beginMergedCapture` helper, which island leaders and gap leaders share.
- The checks that read the schedule now accept a merged group led by a gap:
  `hasCompositeHandles`, `segmentHasReadyCompositeHandles` and the
  `getSegmentReplayMode` composite report.
- The capture loop, the capture-workspace cleanup and the delivery replay used to key
  on islands (`hasIslandUnits`). They now key on whether any unit was captured
  (`hasCapturedUnits`).
- A schedule whose gaps all stay live executes the gaps itself after the warmup. It
  now first restores the live-in values the warmup may have overwritten, as captured
  schedules already did before their delivery replay.
- Native-only capture now fails closed. If a segment reaches it holding a live-host
  slot, the capture is aborted, the segment is marked failed
  (`native_only_capture_live_host_slot`) and `NATIVE_ONLY_CAPTURE ... must execute on
  the host` is thrown. Before, it baked the decision silently.

With these changes the log shows `MERGED_CAPTURE_PLAN: seg[0-1] gaps=2 merging=1
live=1`. `abs` leads a merged graph and `cumsum` stays live.

**2. The live slot read a stale host copy.**

- `compositeReplay` runs gap units under `DspReplayGuard(true)`. In the CUDA
  `DataBuffer::syncToPrimary`, that flag skips the D2H copy (`tl_staleHostReadSkips`).
  So `cumsum` read its axis from the host copy of the previous invocation. The
  diagnostic was `STALE_HOST_READ op=cumsum node=1 reads=2 replay=1`.
- Fix: `platformExecuteSlot` (`NativeDynamicShapePlan_slotexec_cuda.cu`) already
  lifted the flag for runtime-controlled slice ops. It now also lifts it for any
  slot that `requiresLiveHostExecution()`. That is the same set of slots that dispatch
  keeps out of monolithic graphs.
- With the flag lifted, H2D routing in `DataBuffer` falls to the default launch
  context's stream. `LaunchContext::getCudaStream()` returns the gap stream while one
  is set, so the transfers stay on the stream that ran the producer.
  `syncToPrimary` waits on the DSP streams before it reads.
- Only the CUDA `DataBuffer` reads `tl_dspReplayActive`. The CPU and Vulkan
  `platformExecuteSlot` implementations need no change.

The test now also asserts that, in TRITON mode with a tensor axis, the axis producer
stays captured beside the live scan (`getCapturedGraphSegmentCount >= 1`).

CUDA results (2026-10-15, after the CUDA native build), with no `STALE_HOST_READ` in
the full-level diagnostics:

- The test runs 3/3 (SLOT_BY_SLOT, CUDA_GRAPHS, TRITON).
- `DspHostReadbackGapContractTest` 12/12 and `DspDynamicOutputSizeTest` 24/24 pass in
  one JVM.

### Exact close counts included background cleanups

In the first CUDA core batch, `DspSlotLifecycleAuditTest#testOwnerReleaseConcurrentWithPlanTeardown`
read 8 and 10 buffer deletes (`dbCloseGetDiagnostics` index 7) where it expects 1.
`testOwnerReleaseOfFrozenBufferDefersInsteadOfThrowing` then read 34 where it expects 0.
In that window the only close is the deferred one, so the extra counts came from
somewhere else.

- The close diagnostics are process-wide. `dbClose`, `dbFreeBuffersOnly`,
  `dbFreeBuffersOnStream` and the deferred owner-release drain all count into them.
  The `DeallocatorService` workers run those calls for every collected reference
  (`CudaDeallocator`, `OpaqueDataBufferDeallocator`), so cleanups of unrelated
  garbage land in any measured window.
- The existing block did not stop them. A worker checked `blockDeallocator` only before
  `queue.remove(0)`, which can wait without bound. A reference that arrived while
  the block was set was still deallocated. The profiling hooks in
  `DefaultOpExecutioner` use the same block and had the same gap.
- Fix (`DeallocatorService`): `processReference` re-checks the block before it runs a
  cleanup and parks while the block is set. A static `inFlightDeallocations` counter
  is incremented before the block is read and decremented after the cleanup.
  `pauseDeallocation()` sets the block, then waits until no cleanup is in flight. A
  worker therefore either sees the block or is waited for. `resumeDeallocation()`
  clears the block, and parked cleanups then run. A blocked worker that is interrupted
  puts the reference back on its retry queue without deallocating it. Explicit
  flushes on the caller's thread are not blocked.
- The tests that assert exact close counts now pause around the reset, the measured
  work and the read, and resume in `finally`:
  - `DspSlotLifecycleAuditTest`: both owner-release tests. A failed count now prints
    all nine counters.
  - `ScalarNumberOwnershipTest`: both tests.
  - `CudaExternalDataBufferTest`: the three tests that compare the per-device byte
    counters (`getDeviceCounter`) exactly. Those counters are process-wide too, and a
    background free on either device changes them. Its close-diagnostic test asserts
    a `>=` delta and needs no pause.

  `TestSlotBySlotPrefill` and `TestFixedBufferDecodeReuse` only log the counters, so
  they need no change.

CUDA results (2026-10-15, after the `nd4j-api` install): `DspSlotLifecycleAuditTest`
503/503, `ScalarNumberOwnershipTest` 10/10 and `CudaExternalDataBufferTest` 28/28.

### CUDA Batch B gradient-check failures

The first CUDA run of Batch B failed four gradient checks: squeeze, deconv3d with bias,
`zeros_like`/`ones_like` and `dot_product_attention_v2` with dropout. Each had its own
root cause.

**1. squeeze: the captured graph copied a host snapshot.**

- The captured graph held an H2D copy from a pinned host snapshot where it should have
  read the device input.
- `DataBuffer::copyBufferFrom` took the host copy as the source whenever it was current,
  even when the device copy was current too. A host read under capture is snapshotted,
  so every replay re-copied the capture-time bytes.
- Fix (`array/cuda/DataBuffer.cu`): the device copy is the source whenever it is
  current, as in `DataBuffer::memcpy`. The host copy is the source only when it alone is
  current or there is no device copy.
- The Vulkan `copyBufferFrom` had the same preference: a recorded segment would replay
  the recording-time bytes. It gets the same rule (`array/vulkan/DataBuffer.cpp`).

**2. deconv3d with bias: every replay produced the bias alone.**

- `TestDeconv3dPlanForward` (new) reproduced it. It compares the plan's forward output
  with eager `deconv3d` on the same arrays over warmup, freeze, capture and replay, in 16
  configurations. Executions 0 and 1 were correct; every replay was bias-only or zero.
- Cause: `MmulHelper::tensorDot` decided whether `cPR` was a copy by comparing
  `buffer()`. On CUDA, `buffer()` is null for device-only arrays during graph execution,
  so a copy compared equal and the GEMM product never reached `columns`. Outside capture
  the same call allocates and syncs a host copy. The guard is already in base.
- Fix (`helpers/impl/MmulHelper.cpp`): `tensorDot2`, `tensorDot` and the multi-array
  `tensorDot` tell a copy from a view by `getDataBuffer()` identity. `tensorDot2` writes
  a copied product back through `cP`'s strides, in the F order `cPR` was flattened in.
  `reshape(copyToNewBuff=false)` returns a view or a dense copy and never null, so the
  forced-copy retries are removed.
- Three more ops used the same `buffer()` identity test and get the same fix:
  - `conv1d` and `conv1d_bp` write back only a reshape that copied. `conv1d_bp`'s bias
    branch compared `gradB` with itself and did nothing; `conv2d_bp` writes `gradB`
    directly, so the branch is removed.
  - `legacy_sort`'s `copyUnlessAliased` sorts in place only when the output is the
    input's own view: the same DataBuffer, offset, shape and strides.
  - `silu` detects in-place execution by DataBuffer, special or primary identity. Its
    in-place path multiplies `input` by the sigmoid temporary.

**3. zeros_like/ones_like: capture coverage rejected the segment.**

- The zero-node exclusion in `NativeDynamicShapePlan_gpubackend.cu` kept every
  constant-generation slot out of the graph. Coverage validation
  (`classifyZeroNodeOutputs`) excuses only constant generation with a value-dependent
  shape, so the `zeroslike → std` segment failed the coverage gate.
- Fix: the exclusion also requires `OP_TRAIT_VALUE_DEPENDENT_SHAPE` (`range`, `create`,
  `lin_space`), which matches coverage. Fill ops (`zeros_as`, `ones_as`, `fill_as`) and
  generator draws launch graph-safe kernels and run inside the graph.

**4. dot_product_attention_v2 with dropout: the generator advanced twice.**

- One parameter's numerical gradient was off by about 20.
- A Triton GPU capture first runs the invocation eagerly as the pre-capture warmup
  (`executeSegmentSlotBySlot`), then delivers it. The warmup drew the dropout mask and
  the delivery drew again, so the delivered mask was not the one the generator state
  called for.
- Exactly one of four passes delivers the invocation:
  - the monolithic validation launch;
  - the native re-execution after a capacity deferral (the post-allocation gate);
  - the live gap schedule of a composite with no captured unit;
  - `compositeReplay`.
- Fix:
  - `CaptureLiveRandomState` snapshots the plan's generator state before the warmup when
    the plan has stateful slots.
  - One `restoreLiveInsForDelivery` restores that state and the overwritable live-ins
    (`CaptureLiveInputs`) before each of the four passes. Before, only the composite
    paths restored the live-ins and none restored the generator.
  - Returns that hand back the warmup's output do not restore, because the warmup was
    the delivery: composite deferral, contention deferral, zero-node reject and
    `warmupOnly`.
  - Each restore logs `CAPTURE_LIVE_RESTORE: seg[...] site=...` under `EXECUTE`.
- `DspAttentionDropoutReplayTest`:
  - The lifecycle test is parameterized over CUDA_GRAPHS, TRITON and AUTO on CUDA, and
    AUTO elsewhere.
  - The new `testCapacityDeferredCaptureDrawsOneMask` (TRITON, AUTO) raises
    `dspGraphMetadataSafetyMb` above device memory until the capture defers
    (`oomRetrying=` in the capture stats). It then releases the margin and checks that
    all 20 executions draw the same mask.

**Ownership fixes found on the way.**

- `MmulHelper`, `conv1d` and `conv1d_bp` delete every reshape and permute wrapper. The
  `!isView()` guards leaked view wrappers; a view wrapper never frees the storage it
  shares.
- The `mean`, `stdev`, `norm1`, `norm2`, `prod` and `variance` reduce bp ops delete
  `reshaped` unconditionally. `reshape` always returns a new array; `isView()` reflects
  gradO's flags, not ownership.
- Shape functions free their temporaries after `CONSTANT(...)` copies them: `conv1d`
  releases its `ALLOCATE`d shapeInfo, and `conv1d_bp` and `reduce_norm2_bp` `delete[]`
  their copied shapeInfos.
- `NDArray.hXX`:
  - The scalar and string constructors, the `ShapeDescriptor` constructor and
    `setShapeInfo(ShapeDescriptor*)` delete the temporary shapeInfos they pass to
    `bufferForShapeInfo`.
  - `reduceAlongDimension` deletes its copy of the dimensions, and the
    `initializer_list` overloads no longer allocate a vector on the heap.
  - `quantize` and `applyReduce3` free their `new[]` shapeInfos with `delete[]`.
    `RELEASE` skipped the free when a workspace was attached.
- Reviewed and unchanged: the `delete[]` of the deconv3d and conv3d shape-function
  temporaries, and the `!isView()` deletes in `reduce_prod_bp`. Its `reduceNumber` and
  `reduceAlongDimension` results are always fresh arrays.

CUDA results (2026-10-15, after the CUDA native build): `DspAttentionDropoutReplayTest`
8/8. The diagnostics show the generator restored at `site=validation_launch` and at
`site=deferred_native_reexecution`.

### `set_seed` seeded only the node state

The random-state batch failed R's `SameDiffRandomStateTest#setSeedSeedsTheGenerator`.
Two `set_seed(7)` calls after `Nd4j.getRandom().setSeed(1)` and `setSeed(2)` drew
different exponentials.

- The merge kept S's op body: `rng.setSeed((int) seed)`. That replaced only the node
  state. The Philox key is the root state, so the draws still depended on the earlier
  framework seed.
- The merged ADR 0126 says a seed s sets the states (s, s ^ 0xdeadbeef) everywhere:
  `applySeedArgument` and every backend's `NativeRandom.setSeed`. The node-only
  `set_seed` broke that rule.
- Fix, `generic/random/set_seed.cpp`:
  - The op keeps S's in-place reseed of the active (bound) generator.
  - It seeds through R's `helpers::applySeedArgument` and keeps S's
    `randomStateHostWritten`.
  - Seed 0 leaves the generator alone and publishes nothing. Marking an unchanged host
    value as written would replace a device copy that a captured graph has moved ahead.
  - The full overwrite reads nothing, so it still needs no host catch-up.
  - The seed output is written with R's device-side `assign`, not a host `p()`.
- S's `DspRandomOpReplayTest#testSetSeedInsideGraph` asserted the node-only stream,
  `setStates(SEED, SEED)`.
  - It now expects the `Nd4j.getRandom().setSeed(SEED)` stream.
  - The framework generator is seeded differently (`SEED + 99`) before the warmup, so the
    in-graph seed alone has to determine the compiled plan's draws.
- ADR 0126 and the `RandomOpFailureAtomicityTest` line map are updated.
- `RandomOpFailureAtomicityTest` (untracked, new in this reconciliation) failed 6 of 40
  on CUDA. The cases were multinomial, random_crop and token_sample.
  - Their rejected calls built inputs with `Nd4j.rand`, which advances the generator
    before the op runs.
  - The ops validate before they touch the generator. The gamma and uniform cases build
    their inputs with `Nd4j.create` and passed.
  - The three rejected calls now use `Nd4j.ones`.

CUDA results (2026-10-15, after the CUDA native build):

- The random-state batch:
  - `DspAttentionDropoutReplayTest` 8
  - `AttentionDropoutRandomStateTest` 4
  - `SameDiffRandomStateTest` 22
  - `TestReductionOpValidation#testDotProductAttentionV2*` 10
  - `TokenSamplerRandomStateTest` 40
  - `DspRandomOpReplayTest` 5
  - `DspGammaPoissonReplayTest` 12
- After the input fix: `RandomOpFailureAtomicityTest` 40.
- 0 failures in all of them.
- After the native-only capture fixes below, the eight classes reran together in one
  JVM: 141 tests, 0 failures, with the same per-class counts.

### CUDA Batch B rerun

After the four gradient-check fixes above, Batch B passed on CUDA (2026-10-15): 672
tests, 0 failures, 0 errors, 1 skip.

- Per class: `TestDeconv3dPlanForward` 16, `TestLayerOpValidation` 94,
  `TestMiscOpValidation` 131, `TestRnnOpValidation` 6, `TestShapeOpValidation` 202,
  `TestLossOpValidation` 10, `TestReductionOpValidation` 82,
  `LaunchSweepSemanticsTest` 18, `SegmentSemanticsTest` 46, `LinalgDecompositionTest`
  12, `ValidationUtilTests` 14, `SDLinalgTest` 34, `WordVectorSerializerTest` 7.
- The skip is `TestMiscOpValidation#testGatherGradient`. It is tagged
  `LARGE_RESOURCES`, and `BackendCheckerExtension` skips that tag on GPUs unless
  `sd.test.skip.large=false`. Run with `-Dsd.test.skip.large=false`, it passes: 2/2.

### Native-only capture delivered overwritten live-ins

R's `CaptureLiveInputs` snapshot, which fix 4 above restores before every delivery
pass, was gated on `!ctx.nativeOnlyGraphCapture`. Its comment covers only the first
ordered replay, the composite path. But a native-only segment runs the same
pre-capture warmup (`executeSegmentSlotBySlot`), records its slots into one CUDA graph
and then launches that graph once as the validation launch, which delivers the
invocation. The graph reads its live-ins by address.

- The warmup reuses buffers by graph order (`DspBufferColorMap::reuseWarmup`). A slot
  inside the segment may take the color of a live-in that an earlier segment produced,
  once every reader of that live-in precedes it. The warmup then overwrites the
  live-in, and the validation launch computes from the overwritten value.
- `DspNativeOnlyCaptureTest#test83_NativeOnlyCaptureDeliversLiveInputs` (AUTO, TRITON)
  reproduces it:
  - `act = tanh(input)` is computed in segment 0. A `where` (dynamic output size) ends
    that segment, and `out` is four chained `mmul`s by one shared weight.
  - With `mmul` excluded from Triton, the four products form an all-gap segment that is
    captured native-only.
  - The first product is `act`'s only reader, so the second product's warmup takes
    `act`'s color (`WARMUP_COLOR_REUSE: slot=4 color=0 master=0`).
  - On the build without the fix, the capture step (step 2) delivered a wrong `out` in
    both modes. The diagnostics show `CAPTURE_LIVE_RESTORE: seg[3-6]
    site=validation_launch liveInputs=0`.
- Fix (`NativeDynamicShapePlan_gpubackend.cu`):
  - The snapshot is taken for native-only capture too.
  - The value restore is split out as `restoreLiveInputValues`.
    `restoreLiveInsForDelivery` still restores the values and the generator before each
    of the four delivery passes.
  - The native-only path also restores the values, without the generator, before its
    pre-capture view and value-shape `create` slots. Those run live after the warmup
    and read this invocation's live-ins. The restore logs
    `site=native_only_pre_capture`.
  - The validation launch restores both again before it delivers.
- The early restore is safe on every exit before the launch. Each failing exit returns
  an error status, which the caller turns into `markFailed` and a throw, so no warmup
  output is handed back. The zero-node reject returns success. Every non-constant slot
  it hands back ran again after the restore, as a pre-capture view or `create` slot or
  as a host-only slot that runs during capture. A frozen constant cannot hold a
  live-in's storage: a writer takes that storage only after all of the live-in's
  readers, so it depends on a non-constant value.

CUDA results (2026-10-15, after the CUDA native build): test83 2/2. The diagnostics
show `CAPTURE_LIVE_INPUT: seg[3-6] source=0 bytes=2048 snapshot=1` and `liveInputs=1`
at both `native_only_pre_capture` and `validation_launch`. The full
`DspNativeOnlyCaptureTest` (184) and `DspAttentionDropoutReplayTest` (8) then passed:
192 tests, 0 failures.

### Shape-only outputs shared storage with native-only graph writers

Native-only capture leaves some slots out of the CUDA graph. These are the slots for
which `slotHasOnlyTransparentAliasOutputs` (`NativeDynamicShapePlan_gpubackend.cu`)
holds:

- frozen constants;
- `SHAPE_ONLY_OUTPUT` ops (`rank`, `size`, `size_at`, `shape_of`);
- constant generators whose shape depends on input values (`range`, `create`,
  `lin_space`);
- fused-chain tails;
- view and identity aliases.

Replay runs the non-constant ones live before each launch (steps 1.5 and 1.6 in
`cudagraph.cu`, and the pre-capture pass before the validation launch).

- Warmup coloring (`prepareFirstExecutionColoring`) hands storage from slot to slot in
  program order. So an out-of-graph slot could take the color of a dead product, or a
  captured slot could take the out-of-graph slot's color. Either way the launch
  rewrote the value that was written before it.
- Only bounded integral controls (INT32/INT64/BOOL, length 1 to 32) get a CUDA shape
  pre-pass payload. A float `rank` or `size` has none, so warmup coloring treated it
  as an ordinary writer.
- `DspNativeOnlyCaptureTest#test84_NativeOnlyCaptureShapeOnlyOutputKeepsItsStorage`
  (AUTO, TRITON) reproduces it. It extends test83's graph: three chained `mmul`s by
  one shared weight, then `out = x / rank(x)` with a FLOAT `rank`. On the build without
  the fix, step 2 delivered a wrong `out` in both modes. The diagnostics show
  `WARMUP_COLOR_REUSE: slot=6 color=0 master=0 previous=4` (the `rank` takes a dead
  product's storage) and `NATIVE_ONLY_CAPTURE: skipped 0 frozen constant + 1
  view/identity + 0 value-shape-create slots (of 5 total)`.
- Fix (`NativeDynamicShapePlan.cpp`):
  - `runsOutsideNativeOnlyGraph(slot)` matches the trait half of that classification:
    `SHAPE_ONLY_OUTPUT`, or `CONSTANT_GENERATION` with `VALUE_DEPENDENT_SHAPE`.
  - Such a slot is not a warmup coloring writer. It keeps its own storage, and because
    it is never recorded into a color, no later writer reuses that storage.
  - Its outputs also join `coloringProtectedSlots`, which covers post-warmup coloring
    (CPU, and plans with control flow).
  - The `phaseWarmup` diagnostic now reports `outOfGraphOutputs`.
  - The cost is a few bytes per such output, because these outputs are scalars or
    short shape vectors.
- `rank` is still not frozen as a constant. Its input, the last product, sits in
  recycled storage, and `detectFrozenConstants` marks every consumer of transient
  storage transient, metadata-only readers included
  (`FREEZE_SKIP_TRANSIENT_STORAGE: slot 6 (rank)`). It runs live before each launch
  into its own storage, which is correct. It ran live before the fix too.

Writing the test exposed two dtype contract breaks in these ops:

- The CUDA `sizeAtHelper` selected over `SD_INTEGER_TYPES`. But `size_at` declares
  `ALL_INTS` and `ALL_FLOATS` outputs, so a floating `size_at` hit the selector's
  unknown-type throw. It now selects over `SD_NUMERIC_TYPES`, like the declaration.
  The CPU helper writes through `p()` and already handled every type.
- The Java `Size` and `SizeAt` declared INT64 whatever the D_ARG, while the native
  shape function writes D_ARG(0). So a SameDiff variable's declared dtype disagreed
  with the array it held. Both now honor the D_ARG, as `Rank` already did.
- `TestShapeOpValidation#testShapeOnlyOutputsHonorRequestedDataType` covers `rank`,
  `size` and `size_at` for INT32, INT64, UINT8, HALF, BFLOAT16, FLOAT and DOUBLE.
  It checks direct execution, and SameDiff declared and produced dtypes and values.

CUDA results (2026-10-15):

- On the build without the coloring fix, test84 failed 2/2, as intended.
- After the fix: test84 and test83 passed, 4/4. `WARMUP_COLOR_REUSE` no longer lists
  the `rank` slot.
- After the `size_at` and Java dtype fixes were built:
  - `testShapeOnlyOutputsHonorRequestedDataType` passed 2/2.
  - The full `DspNativeOnlyCaptureTest` (186) and `TestShapeOpValidation` (204)
    passed: 390 tests, 0 failures.

### DSP regression gate (CUDA, 2026-10-15)

The gate ran after the CUDA native build with Triton, with diagnostics at `ALL`/`full`:

| Step | Result |
|---|---|
| `DspConcurrentPlanSharingTest#testOutputBufferIsolation` | 3 tests, 0 failures |
| `DspConcurrentPlanSharingTest` | 51 tests, 0 failures |
| Core batch (11 classes) | 1375 tests, 0 failures, 1 skip |
| `testInjectedStagingFailureFailsClosed`, once per fault (`cuda_get_device`, `allocation`, `cross_stream`, `d2d_copy`, `stream_sync`) | 1/1 each, 0 skips |

The one skip in the core batch is the opt-in fault-injection test, which the five
fault runs close. Per class: `DspHandleDataModelTest` 25, `DspBufferAliasAccuracyTest`
231, `DspHandleTest` 15, `DspLifecycleExhaustiveTest` 84, `DspLifecycleValidationTest`
103, `DspFrozenConstantInvariantTest` 33, `DspExtInputStalenessTest` 133,
`DspSlotLifecycleAuditTest` 503, `DspConcurrentPlanSharingTest` 51,
`DspCompositeReplayTest` 184, `TestDspShapePrePass` 13. The first core batch run had
one failure, the owner-release close count fixed above.

The whole gate reran after the native-only capture fixes (the live-in restore and the
shape-only coloring exclusion) and the `size_at` and `Size`/`SizeAt` dtype fixes were
built. The results were identical: 3, 51, and 1375 with 1 skip, with the same
per-class counts, and 1/1 for each of the five faults.

### CUDA Batch C (2026-10-15)

On the same build, Batch C passed: 60 tests, 0 failures. Per class:
`TestNativeDecodeLoopRegression` 13, `TestDspValidation` 44,
`TestVLMDecodeNaNIsolation` 3.

### CPU DSP core batch (2026-10-15)

The CPU native build (Triton on, oneDNN, OpenVINO) ran `TestShapeOpValidation`,
`DspNativeOnlyCaptureTest`, the 11 core batch classes, `DspFunctionalReplayTest` and
`DspOptimizedSlotBySlotTest`. The first run had 8 failures, all in
`DspNativeOnlyCaptureTest` and all test assumptions that hold only on CUDA:

- `test32_FailedSegmentDoesNotPoisonPlan` (AUTO, TRITON) required
  `getCapturedGraphSegmentCount >= 1`. On CPU, OpenVINO seals the capturable segment
  as `SEALED:DIRECT_COMPILED`: it binds the compiled artifact and invokes it on every
  call, with no replay handle and no ext-input staging. It counts in
  `totalGraphReplays`, but not as a captured graph.
- `test66_AllThreeSealedOutcomes` (AUTO, TRITON) used the captured count as the bound
  of its per-segment loop, so on CPU it inspected no segments and found no active one.
  That was a test bug on every backend: a plan with an uncaptured segment after the
  captured ones was never checked.
- `test83` and `test84` (AUTO, TRITON), added in this pass, asserted that a segment
  took native-only capture (compiled backend `CUDA`). Native-only capture is a CUDA
  graph mechanism; CPU has none.

The captured count keeps its meaning: the number of captured replay programs (a ready
replay handle, or composite handles), as `NativeOps`, `DspHandle` and
`NativeOpsDsp.h` document it. One trial counted direct-compiled artifacts in the CPU
count. It fixed test32, but broke
`DspHandleTest#testD2DStagingContentChangesAcrossReplaySteps` ("1 segment(s) captured
but pos_input has no readable staging buffer"). That test relies on the contract
"captured ⇒ inputs are read from staging". The trial was reverted, and
`NativeDynamicShapePlan_cuda_stubs.cpp` is unchanged. The tests were fixed instead:

- test32 asserts that some segment's replay mode is a compiled dispatch
  (`DspPlanAssertions.isReplayMode`: monolithic, composite or direct-compiled). This
  is backend-agnostic.
- test66 loops over `g.dsp().numSegments()` and logs the captured count separately.
- test83 and test84 check values on every backend. The native-only replay check runs
  under `Nd4j.backends().isCudaAvailable()`.

Result after the fixes: 1370 tests, 0 failures, 48 skips. Per class (skips in
parentheses): `TestShapeOpValidation` 102, `DspNativeOnlyCaptureTest` 186 (1),
`DspHandleDataModelTest` 25, `DspBufferAliasAccuracyTest` 165 (33), `DspHandleTest` 15
(1), `DspLifecycleExhaustiveTest` 84 (10), `DspLifecycleValidationTest` 61 (2),
`DspFrozenConstantInvariantTest` 27, `DspExtInputStalenessTest` 133 (1),
`DspSlotLifecycleAuditTest` 290, `DspConcurrentPlanSharingTest` 51,
`DspCompositeReplayTest` 184, `TestDspShapePrePass` 13, `DspFunctionalReplayTest` 4,
`DspOptimizedSlotBySlotTest` 30. The skips are existing CUDA or CUDA+Triton
assumptions (`isCudaAvailable`, a cuBLAS executioner name), plus the opt-in
fault-injection test. The first run had the same 48 skips. Several classes generate
fewer cases on CPU than on CUDA, because their sources list CUDA-only configurations.

CUDA reran the changed test file on its unchanged build: `DspNativeOnlyCaptureTest`
186, `DspHandleTest` 15 and `TestShapeOpValidation` 204. That is 405 tests, 0 failures,
0 skips. On CUDA the native-only replay checks of test83 and test84 still run.

## Explicit audit work still open

Do not call the reports a complete hunk-level merge certification:

- Vulkan lowering/recorder: the complete binding/replay hunks. The Gamma sampler is
  decided: keep S's bounded `CounterSampling` and feed it Philox. Reduce3, literal-index gather and
  CUMSUM_BP/BIAS_ADD_BP are closed (see the Vulkan producers section).
- Math/type packets: closed. The conversion codecs, their selective instantiation,
  the double rounding into the narrow float types and the `dot_product_attention_v2`
  backward invariants are closed, and so are the bicubic A/B check and the area-resize
  audit (see the 2026-10-15 pass). `gpu_top_k_sample`/`gpu_top_p_sample` have no
  Vulkan emitter. SVD fullUV reachability (latent), PReLU and query-mask semantics are
  verified (cohort E section). Fused LLM helpers and `fusedGQADecodeQuantised*` are
  closed. Decision 8 is closed (see the decision 8 closing section). The query mask is
  ported natively (see the query-mask port section) and on Vulkan; the runtime gates
  are the CPU, CUDA and Vulkan runs.
- Lifetime: D1 and the frozen-count question are answered and implemented (see the
  lifetime closing pass). The frozen-count gate passes on CPU and CUDA. The D1
  compute-sanitizer gate passed on CUDA (2026-10-15). It ran
  `DspFrozenPlanTadGuardTest#collectedExecutorLeavesTheGuardToItsCache` and
  `SameDiffNativePlanCacheLifetimeTest` under `-Dtest.prefix=compute-sanitizer`
  (memcheck): 4 tests, 0 failures, `ERROR SUMMARY: 0 errors` in both forks. Memcheck
  checks device accesses and CUDA API calls. It does not check host heap use.
- Pre-existing, not from the merge: every native build prints `-Wreturn-type` for
  functions whose catch block ends in `THROW_EXCEPTION`, for example `initRandom`
  (`legacy/cpu/NativeOps.cpp:1118`). The cause is that `throwException`
  (`exceptions/impl/throw_exception.cpp`) returns normally when exceptions are
  disabled, so it cannot be declared `[[noreturn]]`. Base `38a0c9af22` has the same
  macro (`system/common.h:325`).
  - Fix: make `throwException` `[[noreturn]]` and abort in the no-exception build.
  - Cost: a `common.h` change, which recompiles every TU of every backend.
- Scans/segments/images: closed. The two CPU/CUDA `segment` rewrites are reconciled
  (decision 7) and CUDA NMS matches the CPU contract (see the 2026-10-15 pass). Sort,
  swap, oesTad and NMS are closed (see the cohort G leftovers section). Runtime gates:
  the CPU, CUDA and Vulkan runs of the 2026-10-15 validation list.
- DSP/Java: full nonconflicting publication/memory statistics, split migration
  callers, matching status/release protocols and every failure path. The RNG
  composition is decided (decision 2; see the disputed-semantics section).
- Tests/release: closed. The two KV test helpers are merged and the three test
  classes reconciled (see the 2026-10-15 pass). Azure shards are closed. TF32, memory gates, serde, workspace tests and
  the ADR inventory are closed (see the cohort L section). The Azure controller is
  removed (see the storage section). The HIP/MPS release-test drift is fixed on S
  (see the S-side release-test drift section). The deleted-helper audits are
  closed: no MPS or non-MPS helper is restored (see the two 7aa4bafea6 sections).

These require narrow follow-up audits and coherent packet decisions before edits.
No fresh candidate tests were run; existing milestone scope/skips/clock/auth limits
remain unchanged. Once reconciled, build matching presets/bindings, run the scoped
and full required correctness gates, then comparable 250-token performance checks.
A passing merged candidate gets its own commit-specific milestone; historical
snapshot receipts do not automatically certify the combined implementation.
