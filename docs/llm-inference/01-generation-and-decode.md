# LLM and VLM inference developer reference: generation pipeline, decode path, session continuation, multi-position decode

This file is detail for [ADR 0096](../../ADRs/0096%20-%20LLM%20and%20VLM%20inference.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0096 | LLM Generation Pipeline | Implemented |
| ADR-0097 | Decode Path Performance Optimizations | Implemented |
| ADR-0105 | Generation Session Continuation (Resume / Incremental Decode) | Proposed |
| ADR-0106 | Consolidated Masked Multi-Position Decode Substrate (Beam, Contrastive, Speculative) | Proposed (Phase 2b amendment applied 17 Sep 2026: single-token speculative commit) |
| ADR-0188 | Sampled speculative verification on the Vulkan chip | Proposed (2026-11-19). |

## LLM Generation Pipeline (ADR-0096)

**Former status:** Implemented.

General LLM generation (prefill, speculation, KV strategies, serving) applies to all autoregressive
models and lives in `samediff-llm`.

### Chunked Prefill (ADR-0096)
`ChunkedPrefillEngine` processes long prompts in fixed windows, accumulating KV entries. Decode starts
after the last chunk. This bounds the O(n²) attention memory cost.

### Speculative Decoding (ADR-0096)
`NgramSpeculator` (no draft model) predicts K tokens, verified in one forward pass.
`TreeAttentionVerifier` accepts the longest matching prefix; `SpeculativeKVCacheManager` rolls back
mispredictions. A probe auto-disables speculation for models that reject multi-token input (for example
SmolDocling). Claimed gain: 2-5x on structured output.

### KV Cache and Serving (ADR-0096)
KV strategies: Paged, Evictable, Quantized, MLA (Multi-head Latent Attention), Radix Prefix. Serving:
continuous batching, beam-search KV fork/merge, tiered offload, attention-sink preservation, chainable
samplers.

## Decode Path Performance Optimizations (ADR-0097)

**Former status:** Implemented. Related: ADR-0067 (fused SDPA) and ADR-0089 (CUDA graph replay).

Decode is bound by kernel-launch overhead and memory bandwidth. Headline: VLM decode rose from about 12
to about 70 tok/s on RTX 4090.

### Fused Transformer Ops (ADR-0097)
`skip_rms_norm` fuses residual add with RMS norm. `rms_norm_linear` (backward `rms_norm_linear_bp`)
never materializes the normalized tensor. Fused decode attention, with warp-shuffle reductions and GQA,
removes 6 graph nodes per layer.

### Batched GEMM Mixed-Type Cast (ADR-0097)
DynamicShapePlan (DSP) detects FLOAT32 x HALF GEMM groups at plan compile time and pre-allocates a
persistent `castScratch` via `cudaMalloc`. `batchedGemmCastFloat2Half` casts in place before cuBLAS,
removing about 240 CUDA memory operations per step: 41 to 49.76 tok/s (+21%).

### Composite Replay (ADR-0097)
`compositeReplay()` interleaves Triton CUDA-graph islands (`REPLAY_UNIT_TRITON_ISLAND`) with native gap
segments (`REPLAY_UNIT_GAP`) for ops that cannot be captured, such as cuBLAS. `platformTryFrozenFastPath`
serves decode steady state in one path.

### Hot-Path Optimizations (ADR-0097)
Skip frozen constant slots; gate `REQUIRE_TRUE` to the first 3 decode steps; cache active gap slots.
The source names `argTableStable` tracking. The project rule says `argTableGeneration` replaced that
boolean and it must not return. The source does not resolve this.

## Generation Session Continuation (ADR-0105)

**Former status:** Proposed. The source states no amendment or supersession.

Extending a truncated `generate()` by re-prefilling the prior context costs O(n²) across turns. The
decision adds session continuation over the populated in-graph KV cache, in Java only (`samediff-llm`).
The native `autoregressive_decode` already resumes.

### Resume Invariant (ADR-0105)
Decode starts at `currentPosition = prefillSeqLen`. A sampled token's K/V is written only when it is fed,
so continuation feeds the last generated token at position `P + G - 1`.

### GenerationSession (ADR-0105)
- The one-shot path is `build -> run(false) -> close`, behaviorally unchanged. `InGraphKvState` keeps
  buffers and frozen plan handles; INDArrays are reused so device pointers stay valid.
- Default `KvContinuationMode.STATIC_CONTEXT_CEILING` sizes the KV buffer to `prefillLen + capacity`;
  when full, continuation returns `MAX_TOKENS`. `GROWABLE` throws `UnsupportedOperationException`.
- Greedy decoding with the default repetition penalty: K calls equal one `generate()` of the summed budget.
  With sampling or penalty not equal to 1.0, continuation is valid but not bit-identical.
- One session per pipeline, thread-confined and fail-fast; no monitor is held across a native decode.
- `continueToCompletion` runs `RepetitionGuard` (default on), yielding `FinishReason.REPETITION`.

**Implementation state:** Proposed. Validated by `TestGenerationSessionContinuation` (CUDA).

**Open work:** `GROWABLE` KV (reallocation, pointer re-establishment, CUDA-graph re-capture), in a
follow-up ADR.

**Rejected alternatives:** result-threaded `continueFrom` as the core primitive (kept as a convenience);
growable KV now (blast radius on the pointer contract).

## Consolidated Masked Multi-Position Decode Substrate (ADR-0106)

**Former status:** Proposed. Amended by the Phase 2b and session-window amendments below.

Only greedy and sampling exist; there is no beam or contrastive search. Three disjoint decode paths
exist: native single-sequence decode, an unwired Java speculative prototype, and `token_sample`. Beam,
contrastive and speculative decoding share one shape: a masked forward over a fixed grid, then a
per-step policy. The decision builds one frozen, masked, multi-position substrate, with each strategy a
thin policy. Parallel beam or contrastive loops are not added.

### Substrate (ADR-0106)
- A frozen `[B_max x W_max]` masked forward extends `autoregressive_decode` on CPU and CUDA, using a
  fixed-width `buildTreeAttentionMask` of shape `[B,1,W,past+W]`. The plan freezes and captures once.
  `W=1, B=1` must stay behaviorally identical.
- Window dimension: one shared past plus masked candidates. Batch dimension: B divergent histories with
  reorder on prune.
- `token_sample` is the only per-position selector. Its CUDA kernel ignores top-k and top-p, a
  pre-existing gap that this work closes.

| Strategy | B | W | Adds over substrate |
|---|---|---|---|
| greedy / sample | 1 | 1 | nothing |
| speculative | 1 | K | tree mask, accept/rollback |
| contrastive | 1 | k+1 | last-hidden output, degeneration score |
| beam | B | 1 | divergent KV, top-B, reorder, length penalty |

Greedy and sampling stay fully native in-loop. Multi-hypothesis policies run bookkeeping once per window.

### Consolidation and Java surface (ADR-0106)
`TreeAttentionVerifier.buildTreeAttentionMask` is replaced by the substrate's builder, and the
`SpeculativeDecodeLoop` prototype path is removed. `StaticKvCacheDecodeLoop` stays retired. One
`DecodeStrategy` enum on `SamplingConfig` (`GREEDY`, `SAMPLE`, `CONTRASTIVE`, `BEAM`, `SPECULATIVE`)
selects the policy through one decode entry in `GenerationPipeline`.

### Phase 1: masked substrate at B=1 x W_max (ADR-0106 Phase 1)
Generalize the native step. Prove W=1 parity with no behavior change on both platforms.

### Phase 2: speculative on the substrate (ADR-0106 Phase 2)
Fold the prototype into the substrate and retire the Java loop. Run the speculative and
lossless-equivalence tests.

### Phase 2b: single-token speculative commit (ADR-0106 Phase 2b)
Amendment. Until the graph-level W-row divergence is fixed, a speculative step commits exactly one
authoritative token: the target's argmax at row 0. Rows 1 and up of the verify pass do not match the
chained scalar continuation; a 250-token run first diverged at emission index 101.
- State commit, carry and emission all use row-0 values. The predictor repair loop and multi-token
  emission remain in `autoregressive_decode.cu` as no-ops until the W-row fix lands.
- Acceptance metrics are unchanged: accepted drafts still count, but one token is emitted.
- Supersedes: emission of `acceptedDrafts + 1` tokens per step.

### Phases 3 and 4 (ADR-0106)
Phase 3 (contrastive) adds the last-hidden-state output and the degeneration-penalty policy. Phase 4
(beam) adds a `B_max` batch dimension with KV reorder. CUDA-graph capture at B>1 is the known risk, so
Phase 4 is gated by a capture-feasibility spike and may be stopped.

### Session window (ADR-0106)
`startSession` reuses retained state only when the frozen window equals the policy window as well as
KV capacity. Reason: a greedy session after a speculative one ran at 9.94 tok/s on the W=K+1 plan,
versus 10.36 tok/s on a width-1 plan (Qwen3.6-27B NVFP4).

**Implementation state:** Proposed. `SpeculativeDecodeLoop` is constructed only in tests, and `create()`
warns "NOT yet implemented". The Phase 2b commit is recorded as in force.

**Open work:** `B_max`/`W_max` defaults (proposed 8 and 4); per-decoder hidden-state audit; the Phase 4
capture spike; whether tree verify and beam top-B move into the native loop.

**Rejected alternatives:** separate beam and contrastive loops; pure-Java per-step loops on
`decoder.output()` (transitional per-window option only); windowed beam on a shared past (fallback
only); re-freezing per call at batch=N; leaving speculative out of scope.

## MTP Reference-Contract Repair Plan (no ADR number)

**Former status:** The source states no status; it is a repair plan written after an audit.

Poor draft accuracy must reduce acceleration, never degrade target output. Losslessness first,
acceptance second, speed third. No K or threshold tuning until the contract bugs are fixed and gated.

### F1 [P1]: handoffs exported before normalization
`target_hidden_states` (exported before the final RMSNorm) and `mtp_hidden_states` (exported before
`shared_head_norm`) must be post-normalization, as in llama.cpp and vLLM. A later RMSNorm cannot undo a
missing norm. Do not add +1 to norm weights. The historical 77% acceptance does not validate the
pre-norm choice.

### F2 [P1]: bootstrap inserts an artificial KV row
`prepareBundledMtp` keeps prompt ids unshifted and commits a zero-conditioned `hidden[0]` row to the
predictor cache. Fix token shift, hidden rows, positions, cache length, mask and warmup boundary as one
change.

### F3 [P1]: stop matching consumes the provisional token
In `autoregressive_decode.cu` the matcher accepts the verify argmax before the rerun may replace it.
Select the authoritative token first, then feed the matcher once.

### F4 [P1]: single-token commit is a workaround
Active-length input does not prove that window execution equals scalar execution. Keep multi-token
commit disabled until gate T3 passes.

### F5 [P1, CPU]: recursively drafted predictor rows are not repaired
Repair fires only past `mtpProcessedThrough`. Repair every row produced by recursive carry; keep the
written and correctly conditioned horizons separate.

### F6 [P2]: metrics and test blind spots
Acceptance can reflect the pre-rerun decision. Lifecycle tests are self-consistency checks, not oracles.
A `SLOT_BY_SLOT` filter can null the golden baseline.

### Repair stages (MTP plan)
- **T1 (F3):** forced verify/rerun disagreement tests first; stop matching after authoritative
  selection. Gate: green on CUDA and CPU.
- **T2 (F1, F2):** export `target_hidden_states` after the final RMSNorm; carry `mtp_hidden_states` from
  after `shared_head_norm`; adopt vLLM alignment. Fixtures from llama.cpp or vLLM must match within a
  declared tolerance; DL4J-fresh-vs-compiled is necessary, not sufficient. Gate: 8-token parity green.
- **T3 (F5, F4):** CPU repairs every carried row. Full-state parity on teacher-forced prefixes compares a
  scalar target run, a window at active length 1, and draft-verify-reject-continue over logits and all
  next-step state. Restore multi-token CUDA emission only after T3 passes.
- **T4 (after T1-T3 only):** p-min chain truncation (`spec-draft-p-min`); an impossible-token guard (a
  never-trained last `lm_head` row signals corruption); separated metrics; then K, p-min and CUDA-graph
  replay tuning.

**Open work:** stages T1 to T4, in order. Lane rule: one 27B GPU run at a time; an 8-token gate precedes
any 250-token run.

## Sampled speculative verification on the Vulkan chip (ADR-0188)

**Former status:** Proposed (2026-11-19). Builds on ADR-0106, ADR-0126 and ADR-0184.

Sampled decode verifies K drafts by speculative sampling. CPU and CUDA run it; Vulkan refuses it.
Decision: one contract on every backend, verified on the device and never on the host.

### Contract shared by CPU and CUDA
- Accept draft d_r iff `u_r < min(1, p_r(d_r) / q_r(d_r))`; the first rejection ends the window. Row K is the bonus row.
- The emitted token is the index-order inverse-CDF draw of `u_K` over `max(0, p_a - q_a)` of the rejected row, or over `p_K` if all drafts are accepted. XTC is rejected.
- Uniforms are Philox draws at rows `kSpeculativeVerifyRowBase + i` and `kSpeculativeDraftRowBase + slot`.

### Why Vulkan rejects it
The chip links no CPU sampler, since a decode step never copies its logits to the host
(`MainBuildFlow.cmake:587-599`). The loop refuses sampled windows at `autoregressive_decode.cpp:1046-1059`.

### Decisions 1 and 2: one contract, device-only verification
1. Vulkan uses the same accept rule, residual, bonus, stage chain, Philox rows and index-order draw.
2. Verification never runs on the host. Linking the CPU sampler or reading probability rows back is rejected.

### Three declarable ops (ADR-0188 decision 3)
KernelSpec rows `token_sample_probabilities`, `speculative_verify` and `probability_row_sample`, composed from
token-program primitives, with traits set by `addTraits()`.

### Decisions 4 and 5: composition
4. One Vulkan TU, `helpers/vulkan/speculative_decoding.cpp`, defines `sampledSpeculationEnsure`,
   `enqueueSampledVerification` and `enqueueSampledDraft`. The loop's `SD_VULKAN` block is deleted.
5. Whole-tensor lanes admit the rows through `TokenTensorPrograms.h` or decline them by name.

**Implementation state:** Design only. CPU and CUDA implement the contract.

**Open work:** Phase 1 is `token_sample_probabilities`; phase 2 is `probability_row_sample` and
`speculative_verify`; phase 3 is the Vulkan TU, the loop edit and the test un-skips. Acceptance is bit-for-bit
lane parity with native.

**Rejected alternatives:**
- Accept iff the sampler's draw equals the draft: changes the stream for a fixed seed.
- Reusing `token_sample` over padded scratch: multiplies the work and has no accept test.

## Constrained Decoding (JSON / Tool-Call) v1 (ADR-0111)

**Former status:** Accepted.

Free-form `GenerationPipeline` output forces callers into retry or repair loops. The decision adds token-level
constraints on the Java sampling layer only: no change to the native `AutoregressiveDecode` op, no DSP-shape
change, no new ops.

### Constraint classes (ADR-0111)

- `TextConstraint` (`canExtend`, `isAccepting`, `reset`, `type`) is implemented by `JsonObjectConstraint` (any
  single JSON object) and `ToolCallConstraint(enumNames)` (`{"tool": "<enum>", "args": <JSON>}`, stateless).
- `ConstraintConfig`, `ConstraintVocabCache` (cap 512) and `ConstraintMasker` complete the package
  `org.eclipse.deeplearning4j.llm.generation.constraint`.

### Wire-in and masking (ADR-0111)

- The 7-argument `GenerationPipeline.sampleToken` masks logits, samples, then calls `masker.tokenEmitted`. The
  5-argument overload passes `masker=null`, keeping unconstrained behaviour unchanged.
- A constrained run uses a Java step loop calling `decoder.output()` per token; unconstrained runs keep the
  native path and the DSP plan is untouched.
- The masker evaluates the top `evalTopK` (default 256) tokens. Strategy B widens to the full vocabulary when none
  is allowed. EOS is allowed only when `isAccepting(emittedText)`.

### Configuration and consequences (ADR-0111)

`SamplingConfig` gains `constraintConfig` and `hasConstraint()`. `options_json` carries
`"constraint": {"type": "json_object" | "tool_call", "tools": [...]}`; `tools` is required for `tool_call`. An
unknown `type` throws `IllegalArgumentException`. The Java loop adds JNI round-trips; the target is under 50% CPU
overhead. `ToolCallConstraint` needs the prefix `{"tool": "` seen in training.

**Implementation state:** The source lists these classes and file changes as made; it states no further status.

**Open work:** JSON-Schema constraint; GBNF/BNF grammar support; a native-path masking hook, blocked until pieces
4-5 (masked multi-position substrate) land; `.kgraph` constraint serialisation.

**Rejected alternatives:** GBNF/Lark masking (heavier, deferred); post-hoc repair (latency grows with failure rate); C++
callback masking (needs DSP-shape changes).
