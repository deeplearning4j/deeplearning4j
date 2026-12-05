# ADR 0188: Sampled speculative verification on the Vulkan chip

## Status

Proposed (2026-11-19; owner vulkan-sampled-spec). It builds on ADR 0106 (the decode substrate a verified window
commits through), ADR 0126 (the sampler's counter-based random stream) and ADR 0184 (every device kernel is a
KernelSpec row that composes primitives). It changes no behavior: it writes down the verification contract the CPU and
CUDA backends already run, states exactly why the Vulkan chip rejects it, and fixes the device design that removes the
rejection.

## Context

### The contract CPU and CUDA run

A SAMPLE-strategy decode (temperature, top-k, top-p) verifies a window of K drafted tokens with the speculative-sampling
rule of `helpers/speculative_decoding.h` (`:30-58`) instead of argmax equality. Row r of the window's K+1 target rows
judges draft `d_r`; row K is the bonus row.

- Accept `d_r` iff `u_r < min(1, p_r(d_r) / q_r(d_r))`. The first rejection ends the window. The n-gram proposer's drafts
  are point masses (q = 1); the bundled MTP predictor and the draft model draw each draft from their own processed
  temperature / top-k / top-p distribution.
- The emitted token is the index-order inverse-CDF draw of `u_K` over the normalized residual `max(0, p_a - q_a)` of the
  rejected row `a`, or over `p_K` when every proposed draft was accepted. The committed sequence is distributed as
  non-speculative sampling for any drafter.
- `p_r` is the distribution `tokenSamplePolicy` samples from at that position: `speculativeRowProbabilities`
  (`cpu/speculative_decoding.cpp:314-359`) runs stop-token suppression, repetition / frequency / presence penalties against
  the row's own history (output ids ++ drafts `[0, r)`), min-p and typical-p, then `tokenSampleProbabilities`
  (`cpu/token_sample.cpp:782-915`, `cuda/token_sample.cu:1345-1463`): temperature, top-k with ties kept, softmax, top-p with
  ties kept; a masked column weighs exactly 0. XTC is rejected (it is not a deterministic transform of the distribution).
- The random stream is the sampler's Philox stream (`tokenSampleUniform(root, row, draw)`,
  `token_sample_semantics.h`), keyed by the step's root `tokenSampleStepSeed(resolvedSeed, step)`. Uniform `i` of a
  verification is row `kSpeculativeVerifyRowBase + i` (`= 1 + i`) for `i` in `[0, K]`, with K the window capacity, so the
  accept uniforms and the single residual or bonus uniform sit at the same rows whatever number of drafts a step proposed.
  Stochastic draft `slot` draws row `kSpeculativeDraftRowBase + slot` (`= 64 + slot`). Row 0 is the scalar sampler's
  (`speculative_decoding.h:163-167`).
- The draw accumulates in index order over strictly positive weights (`indexOrderDrawCpu`,
  `cpu/speculative_decoding.cpp:46-68`; the CUDA block scan `indexOrderDrawBlock`, `cuda/speculative_decoding.cu:54-112`).

`autoregressive_decode` reaches all of it through three helpers declared at `speculative_decoding.h:229`, `:247`, `:258`
(`sampledSpeculationEnsure`, `enqueueSampledVerification`, `enqueueSampledDraft`), defined at
`cpu/speculative_decoding.cpp:361`, `:391`, `:441` and `cuda/speculative_decoding.cu:532`, `:562`, `:612`.

### Why the Vulkan chip rejects it

The Vulkan chip links the shared host loop (`helpers/cpu/autoregressive_decode.cpp`, `_vulkan_host_generation_helpers`,
`libnd4j/cmake/MainBuildFlow.cmake:604-608`) and deliberately does not link `cpu/token_sample.cpp` or
`cpu/speculative_decoding.cpp` (`:587-599`: sampling stays on the device, "a decode step never copies its full logits row
to the host to sample it"). The three helpers above and every primitive they compose (`tokenSampleProbabilities`,
`tokenSampleUniforms`, `probabilityRowSample`, `treeSpeculativeSampling`, `speculativeRowProbabilities`) therefore have no
Vulkan definition, and the loop refuses a sampled window at call setup: `autoregressive_decode.cpp:1046-1059` (the
`REQUIRE_TRUE` at `:1049`, the throwing `sampledDraw_cpu` / `sampledVerify_cpu` at `:1053-1059`). XTC is rejected in
common code (`:1038`).

What the chip already has: the stage helpers `suppressStopTokens`, `applyLogitPenalties`, `applyMinPFilter` and
`applyTypicalPFilter` (`helpers/vulkan/token_sample.cpp:824`, `:749`, `:768`, `:782`), the `token_sample` row with an
in-kernel Philox draw (`TokenPrograms.h` `emitTokenSampleProgram` `:669-805`, `uniformDraw` `:593-599`; the draw's row is the
dispatch row and its root the STEP_SEED operand, `TokenStageHooks.h:277-299`), and the eager dispatch path
(`dispatchEager`, `:399-433`).

What it lacks, and why no existing row can stand in:

1. A row that materializes the processed distribution. `emitTokenSampleProgram` computes the row maximum, the top-k key
   threshold, the nucleus threshold and the kept mass (`:707-779`) and consumes them only in the CDF draw (`:785-804`); it
   stores no probability row. `top_k_renorm` / `top_p_renorm` (probability rows) are recorded as unstatable with today's
   primitives in `KernelSpecRowsSM.cpp:83-112`.
2. A row that runs the accept test and the residual or bonus draw. It reads draft ids and two probability rows at a
   gathered column, which no sampler row does.
3. An index-order draw over caller-supplied probability rows (the stochastic drafts' token draw).

Vulkan lowers exactly one thing, the RowDispatch carrier (`graph/vulkan/VulkanOpLowerings.h:27-32`), so a device kernel
is a KernelSpec row; there is no per-op kernel path to add a one-off kernel to.

Related boundary violation, outside this decision: Vulkan's greedy window verification copies the whole window logits to the
host (`autoregressive_decode.cpp:1487`, argmax `:1498`; the loop's argmax is the private helper inside the
`autoregressive_decode` op — `speculativeArgmaxCpu` — whose lane coverage that member's own row states; the decode-critical
table carries no `argmax` member).

## Decision

1. **The contract above is the one contract.** Vulkan gets the same accept rule, residual, bonus, stage chain, Philox rows
   and index-order draw. A fixed seed yields the same committed stream as CPU and CUDA wherever those two agree with each
   other.
2. **Verification runs on the device, never on the host.** Linking the CPU sampler or verifier into the Vulkan chip, or
   reading logits or probability rows back to the host to verify, is rejected: it breaks the boundary at
   `MainBuildFlow.cmake:587-599` and would be a second implementation of the contract.
3. **Three declarable ops carry the device work, each a KernelSpec row composed from token-program primitives** (ADR 0184,
   decision 3), with their traits on the op (`addTraits()`):
   - `token_sample_probabilities`: logits (rank 1 to 3, last position) and the optional allow-mask to a FLOAT32
     `[rows, vocab]` processed distribution, parameters as `token_sample` (`[topK]`, `[temperature, topP]`, the policy tail).
     Its program shares the `token_sample` phases (row maximum, top-k threshold, nucleus threshold, kept mass), extracted once
     so the draw and the store sweep cannot drift, and ends in a per-column store of `kept * weight / mass` in the accumulator
     type, as `cpu/token_sample.cpp:872`.
   - `speculative_verify`: target probabilities `[1, K+1, V]`, optional draft probabilities `[1, K, V]`, draft ids `[K]`
     (negative ends the proposal), the step root seed and the verification row base, to `[1, K+1]` tokens and the accepted
     count. The accept uniforms are drawn in-kernel at rows `base + r`, the residual or bonus uniform at `base + K`.
   - `probability_row_sample`: probability rows `[rows, V]`, root seed and first row to `[rows]` tokens by the index-order
     draw (0 for a row without positive mass).
   The CPU and CUDA bodies of the three ops call the existing helpers (`tokenSampleProbabilities`; `tokenSampleUniforms` with
   `treeSpeculativeSampling`; `tokenSampleUniforms` with `probabilityRowSample`), so each op has one meaning on every backend
   and the lane parity tests compare a lane with the native result.
4. **One composition TU for Vulkan, `helpers/vulkan/speculative_decoding.cpp`**, defines `sampledSpeculationEnsure`,
   `enqueueSampledVerification` and `enqueueSampledDraft` by dispatching the three ops after the existing stage helpers, in the
   order of `cpu/speculative_decoding.cpp:391-439` and `:441-467`. The host-side orchestration (row copy, history assembly,
   stage order) is identical on every backend and is written once, not copied. The only host reads are the loop's existing
   reads of the committed tokens and the accepted count. The loop's `#if defined(SD_VULKAN)` block
   (`autoregressive_decode.cpp:1046-1100`) is deleted.
5. **Whole-tensor lanes admit the rows through `TokenTensorPrograms.h` or decline them by name**, as they do for the
   existing token rows (ADR 0184, "Token programs, scans and top-k on whole-tensor lanes").

Rejected alternatives:

- A distribution-equivalent device scheme (accept iff the sampler's own draw equals the draft). It gives another token
  stream for a fixed seed, which breaks decision 1.
- Reusing the existing `token_sample` row over a padded `[K+2, V]` scratch to reach Philox row `K+1`. The draw row is the
  dispatch row, so this multiplies the work by the padding, and the row still has no probability output and no accept test.
- Composing the distribution from generic rows (softmax, top_k, sort, cumsum). Ties-kept top-k and top-p are stated on
  streamed lanes by the radix and bisection phases of `emitTokenSampleProgram`; the sort-based statement belongs to
  whole-tensor lanes (ADR 0184).

## Consequences

- Each verification row scans the vocabulary serially in one invocation, as `token_sample` already does per token
  (`TokenPrograms.h:790`); a window dispatches its K+1 rows at once.
- Three ops mean op-codegen definitions, native declarations, KernelSpec rows with samples, and lane coverage cells for every
  lowering lane.
- The reference and its checks are already in the tree: `TokenSampleReference.processedProbabilities` and
  `SampledSpeculationReference` (`platform-tests/.../llm/sampling/`), pinned by `SampledSpeculationReferenceTest`
  (the stream rows, the index-order draw, the accept and residual rule, and the exact distribution preservation by
  integration over the uniforms).

## Acceptance

- Lane parity for each op on the Vulkan lane against native, bit for bit: ties, fully masked rows, every K from 1 to 32,
  early-ended proposals, deterministic and stochastic drafts, FLOAT, HALF and BFLOAT16 logits, positive seeds.
- `SampledSpeculationReference` emits the committed tokens of the CPU backend for the same distributions and uniforms.
- The five `assumeFalse(isVulkanBackend(), ...)` sites in `TestSampledAndDraftSpeculation` are deleted and the class passes
  on the Vulkan chip: the successor-chain exactness, the chi-square bound and per-seed reproducibility.
- The KernelSpec registration gate and the coverage census list the three rows as admitted on Vulkan.

## Phasing

1. `token_sample_probabilities`: `KernelSpec.h` (`TokenSamplerExpansion`), `TokenSamplerContract.{h,cpp}`,
   `TokenPrograms.h` / `TokenPrograms.cpp` (program and admission graph list), `TokenStageHooks.h`, `TokenTensorPrograms.h`,
   `KernelSpecOpTable.cpp` (`token_sample` rows), the op under `generic/nn/`, op-codegen.
2. `probability_row_sample` and `speculative_verify`, with their programs, contracts, rows and ops.
3. The Vulkan composition TU, the loop edit, the test un-skips.
