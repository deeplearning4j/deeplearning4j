/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#ifndef LIBND4J_HELPERS_AUTOREGRESSIVE_DECODE_H
#define LIBND4J_HELPERS_AUTOREGRESSIVE_DECODE_H

#include <system/op_boilerplate.h>
#include <array/NDArray.h>
#include <ops/declarable/helpers/token_sample.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sd {

// Forward declaration — full definition in NativeDynamicShapePlan.h
namespace graph {
class NativeDynamicShapePlan;
class RandomGenerator;
}

namespace ops {
namespace helpers {

/**
 * Host-side token notification emitted by the canonical native decode loop.
 * The callback runs synchronously after a token has been committed to the
 * generated-token output. It must not retain pointers owned by the decoder.
 */
using AutoregressiveTokenCallback = void (*)(LongType tokenId, void* userData);

/**
 * Cooperative cancellation probe. The decoder polls it between complete
 * decode steps, preserving KV/recurrent state at a resumable boundary.
 */
using AutoregressiveCancelCallback = bool (*)(void* userData);

/**
 * P0 native-cycle accounting. This is diagnostic state only; it does not
 * change the timingInfo ABI or introduce synchronization. Backends emit it
 * through the existing DSP_DIAG report path at the end of a decode call.
 */
struct AutoregressiveP0Counters {
    LongType finalizedTokens = 0;
    LongType proposals = 0;
    LongType acceptedDrafts = 0;
    int speculativeSteps = 0;
    int targetVerificationForwards = 0;
    int acceptedPrefixReruns = 0;
    int shortenedRecoveryForwards = 0;
    /** Steps that committed checkpoint[consumed-1] instead of re-running. */
    int checkpointSelectCommits = 0;
    /** Steps where select was requested but ineligible (fallback to rerun). */
    int checkpointSelectFallbacks = 0;
    int predictorProposalForwards = 0;
    int predictorRepairForwards = 0;
    int predictorMaintenanceForwards = 0;
    int predictorRepairLmHeadForwards = 0;
    int planPhaseTransitions = 0;
    int planReplayForwards = 0;
    int planWarmupForwards = 0;
    std::uint64_t snapshotBytes = 0;
    std::uint64_t restoreBytes = 0;
    std::uint64_t stateCommitBytes = 0;
    /** Bytes copied by checkpoint[consumed-1] selection. */
    std::uint64_t checkpointSelectBytes = 0;
    std::uint64_t hostReadbackBytes = 0;
    std::uint64_t hostWaitBoundaries = 0;
};

/**
 * Configuration for the autoregressive decode loop.
 * Passed from the op to the platform-specific helper.
 */
struct AutoregressiveDecodeConfig {
    // Plan execution
    graph::NativeDynamicShapePlan* planHandle;  // compiled decoder plan (nullable for legacy path)
    NDArray** planExternalInputs;               // full ext input array for plan (owned by caller)
    int numPlanExternalInputs;
    NDArray** planOutputs;                      // pre-allocated output pointer array
    int numPlanOutputs;
    void* extInputContext;                      // OpaqueContext* with ext inputs registered (persistent)
    // Random generator every nested plan execution binds (bindRandomGenerator) before it
    // runs, so random slots draw from and advance this stream exactly as the eager graph
    // would. Null: the extInputContext's generator. A plan with live random slots and
    // neither fails with "plan executed without a bound random generator".
    graph::RandomGenerator* randomGenerator = nullptr;

    // Mutable input indices in the plan's external input array
    int embeddingsExtIdx;       // inputs_embeds
    int maskExtIdx;             // attention_mask
    int causalMaskExtIdx;       // _causal_mask (-1 if not used)
    int posIdsExtIdx;           // position_ids
    int inputIdsExtIdx;         // input_ids
    int logitsOutputIdx;        // which plan output is logits
    int attnMaskReformatExtIdx = -1; // attn_mask_reformat ext input (-1 if not used)

    // KV cache indices
    int* kvInputExtIndices;     // ext input indices for past_key_values (2*numKvPairs)
    int* kvOutputIndices;       // plan output indices for present KVs (2*numKvPairs)

    // Code format of the INT8-stored target KV caches behind kvInputExtIndices: a native helpers::KVQuantFormat
    // value (kv_cache_quantize.h), 0 = INT8 (the default, and what every cache that is not quantised reports),
    // 1 = FP8_E4M3, 2 = FP8_E5M2, 3 = INT4. The INT8 dtype only stores the codes, it never says which they are, so
    // the DSP_DIAG KV row readers decode with this value. The attention ops that write and read the caches carry
    // their own format (dot_product_attention_v2 I_ARG(1)); the op stamps this one from optionalMask bits 12-13.
    int kvQuantFormat = 0;

    // In-graph KV cache (GGUF pattern): the attention op writes K/V in-place
    // at cachePosition. These ext input indices point to the scalar position
    // tensors updated per step. -1 means not used (ONNX/non-GGUF path).
    int positionOffsetExtIdx = -1;      // position_offset scalar (RoPE position)
    int cachePositionExtIdx = -1;       // cache_position scalar (KV write position)
    int actualSequenceLengthExtIdx = -1; // actual_sequence_length scalar (live recurrent timesteps)

    // KV scatter ownership: when true, the plan's native KV scatter
    // (configureKvScatter / executeKvScatterPostExec) handles KV cache
    // updates. The decode loop skips its own manual scatter to avoid
    // double-writing with independent position counters.
    bool planOwnsKvScatter = false;

    // GDN (Gated Delta Net) recurrent state feedback.
    // For hybrid architectures (e.g. Qwen3-0.6B with 18 GDN + 6 attention layers),
    // the GDN layers have recurrent state that must be copied from outputs back to
    // inputs between decode steps. Without this, GDN layers see frozen state from
    // the warmup step and the model degenerates.
    int* gdnStateExtIndices = nullptr;     // ext input indices for past_gdn_state.{layer}
    int* gdnStateOutputIndices = nullptr;  // plan output indices for gdn_state_out_{layer}
    int numGdnStatePairs = 0;

    // Conv state feedback (1D conv state in GDN layers).
    int* convStateExtIndices = nullptr;    // ext input indices for past_conv_state.{layer}
    int* convStateOutputIndices = nullptr; // plan output indices for conv_state_out_{layer}
    int numConvStatePairs = 0;

    // In-place GDN state commit flag (optionalMask bit 11 / 2048): the INT32 scalar
    // the target graph's gated_delta_rule ops read at run time (see
    // helpers/gated_delta_rule.h), the same array bound as the plan's external
    // input. When the loop sets it for a single-replay step, each GDN op writes its
    // new state into its state input and the D2D state commit is skipped. Null =
    // the graph has no flag; the loop commits by copy.
    NDArray* recurrentCommitFlag = nullptr;

    // Native Per-Layer Embedding (PLE / Engram) n-gram hasher configuration (optionalMask
    // bit 16 / 65536, e.g. Qwen4-35B-A3B). When pleNgramExtIdx >= 0, the scalar decode
    // loop updates extInputs[pleNgramExtIdx] ([1, 1, totalHeads] INT64) after each sampled
    // token in lockstep with input_ids, matching PleNgramHasher.java bit-for-bit.
    static constexpr int PLE_MAX_NGRAM_SIZE = 16;
    static constexpr int PLE_MAX_TOTAL_HEADS = 256;
    int pleNgramExtIdx = -1;
    int pleNgramSize = 0;
    int pleHeadsPerNgram = 0;
    LongType pleEosTokenId = 0;
    const LongType* pleMultipliers = nullptr;     // [pleNgramSize]
    const LongType* pleHeadVocabSizes = nullptr;  // [totalHeads]
    const LongType* pleHeadOffsets = nullptr;     // [totalHeads]
    const LongType* pleInitialHistory = nullptr;  // [pleNgramSize - 1], oldest-first (-1 when absent)

    // ─── ADR 0106 Phase 1: fixed W_max window substrate ──────────────────────
    //
    // When activeWindow > 1, the per-step forward runs over a fixed [1,1,W_max,past+W_max]
    // masked attention window and a fixed [1,W_max] position grid. Both tensors are
    // pre-allocated at W_max size and never reallocated — device addresses stay stable
    // for CUDA-graph capture (ADR 0105 pointer-stability contract). Positions are
    // activated via mask bits, not by reallocation or reshape.
    //
    // When activeWindow == 1 (the default), windowGridMask and windowPositionGrid are
    // nullptr and the existing single-token path runs unchanged (bit-identical).
    //
    // Layout of windowGridMask: [1, 1, W_max, past + W_max] FLOAT
    //   Row w (query position w): mask[past_len + w] = 0 (attend to self)
    //                             mask[past_len + j] = MASK_FILL for j != w  (causal)
    //                             mask[0..past_len-1] = 0  (attend to all past KV)
    //   Inactive rows (w >= activeWindow): mask[*] = MASK_FILL (all masked)
    //
    // Layout of windowPositionGrid: [1, W_max] INT64
    //   grid[w] = currentPosition + w  for w < activeWindow
    //   grid[w] = currentPosition      for w >= activeWindow (doesn't matter; masked)
    //
    // The decode loop selects the token at position 0 (the first window slot) for
    // the next input — exactly the greedy W=1 behaviour. Phase 2 (speculative) will
    // inspect all W position-logits and apply its accept/rollback policy.

    NDArray* windowGridMask = nullptr;       // [1,1,W_max,past+W_max] FLOAT — null when W=1
    NDArray* windowPositionGrid = nullptr;   // [1,W_max] INT64           — null when W=1
    int windowMax = 1;                       // maximum number of candidate window positions
    int activeWindow = 1;                    // active positions this step (<=windowMax)

    // ─── ADR 0106 Phase 2: n-gram speculative decoding ────────────────────────
    //
    // When speculativeK > 0 and windowMax >= speculativeK+1, the decode loop
    // proposes up to speculativeK draft tokens per step using a bigram (n-gram)
    // proposer. The forward pass runs over activeWindow = 1+proposed positions
    // (filling only those slots in the W_max mask). All accepted tokens are
    // emitted at once — the lossless accept rule guarantees token-by-token
    // greedy equivalence.
    //
    // speculativeK == 0 (default) disables speculation — the W=1 path runs
    // completely unchanged (bit-identical to ADR 0106 Phase 1).
    //
    // speculatorType: 0=none, 1=NGRAM, 2=Qwen3.5 bundled MTP predictor, 3=draft model (a second full
    // decoder, see the draft block below).
    //
    // Verification follows the sampler: a GREEDY policy accepts a draft iff it equals the target's
    // argmax (bit-identical to greedy decode); a SAMPLE policy (temperature > 0) verifies by rejection
    // sampling (speculative_decoding.h treeSpeculativeSampling), which keeps the output distribution
    // equal to non-speculative sampling for every drafter.
    int speculativeK = 0;            // max draft tokens per step (0 = off)
    int speculatorType = 0;          // 0=none, 1=NGRAM, 2=MTP, 3=DRAFT MODEL

    // Multi-row commit policy (ADR 0106 Phase 2b review decision).
    // When true, an accepted prefix longer than one token is committed by
    // re-executing the WINDOW plan at activeWindow=consumedCount, emitting the
    // verification rows directly. That is lossless because every window row is
    // bit-identical to the width-1 computation of its position, and compiled
    // replay is bit-identical to native slot-by-slot execution (the two decode
    // modes reach those lifecycle phases at different steps): see
    // DspDecodeRowInvarianceTest and TestQwenNvfp4Import#windowRowsMatchChainedScalarTarget.
    // The earlier 124/251 emission deltas on the Qwen 27B NVFP4 gate came from
    // Triton attention and RMSNorm replay differing from native; with those
    // exact, the gate measures 0/250 at 14.4 tok/s (vs 9.5 greedy).
    // Default. When false (SD_MTP_MULTI_ROW_COMMIT=0), every speculative step
    // commits exactly one token through the scalar width-1 plan (also 0/250,
    // but ~4 tok/s on that gate).
    bool allowMultiRowCommit = true;

    // ─── Qwen3.5 bundled MTP predictor ─────────────────────────────────────────
    // The predictor is a second plan over the same immutable SameDiff weights. It owns an
    // independent context and KV cache, and always executes scalar [1,1] steps. The target plan
    // remains W-wide and verifies all proposed tokens in one replay.
    graph::NativeDynamicShapePlan* mtpPlanHandle = nullptr;
    void* mtpExtInputContext = nullptr;
    int mtpNumPlanExternalInputs = 0;
    int mtpNumPlanOutputs = 0;
    int mtpInputIdsExtIdx = -1;
    int mtpTargetHiddenExtIdx = -1;
    int mtpCausalMaskExtIdx = -1;
    int mtpPositionOffsetExtIdx = -1;
    int mtpCachePositionExtIdx = -1;
    int mtpKvInputExtIndices[2] = {-1, -1};
    int mtpLogitsOutputIdx = -1;
    int mtpHiddenOutputIdx = -1;
    int targetHiddenOutputIdx = -1;  // pre-final-norm target hidden rows
    // Optional QSA indexer key cache on the bundled MTP predictor (optionalMask bit 17 / 131072,
    // e.g. Qwen4-35B-A3B blk.40). mtpQsaKeyCacheExtIdx locates mtp_past_qsa_k_cache in
    // mtpExtInputContext; the three output indices locate qsa_k_raw_<N> ([1, S, idxDim]) on the
    // draft, scalar-repair, and batched-repair plans so each step scatters newly computed rows
    // into mtp_past_qsa_k_cache at predictorPos.
    int mtpQsaKeyCacheExtIdx = -1;
    int mtpQsaKRawOutputIdx = -1;
    int mtpRepairQsaKRawOutputIdx = -1;
    int mtpRepairBatchQsaKRawOutputIdx = -1;

    // Optional KV-only retained-row repair plan. The plan produces K/V states
    // without the predictor LM head; the decode helper scatters those states
    // through the existing stride-aware BSHD writer.
    graph::NativeDynamicShapePlan* mtpRepairPlanHandle = nullptr;
    void* mtpRepairExtInputContext = nullptr;
    int mtpRepairNumPlanExternalInputs = 0;
    int mtpRepairNumPlanOutputs = 0;
    int mtpRepairInputIdsExtIdx = -1;
    int mtpRepairTargetHiddenExtIdx = -1;
    int mtpRepairCausalMaskExtIdx = -1;
    int mtpRepairPositionOffsetExtIdx = -1;
    int mtpRepairCachePositionExtIdx = -1;
    int mtpRepairKvInputExtIndices[2] = {-1, -1};
    int mtpRepairKeyOutputIdx = -1;
    int mtpRepairValueOutputIdx = -1;

    // Optional fixed-width B=1 repair plan. The five input arrays are stable
    // caller-owned buffers; the native loop fills only their active prefix per
    // transaction and leaves the scalar repair ABI above untouched.
    graph::NativeDynamicShapePlan* mtpRepairBatchPlanHandle = nullptr;
    void* mtpRepairBatchExtInputContext = nullptr;
    int mtpRepairBatchNumPlanExternalInputs = 0;
    int mtpRepairBatchNumPlanOutputs = 0;
    int mtpRepairBatchInputIdsExtIdx = -1;
    int mtpRepairBatchTargetHiddenExtIdx = -1;
    int mtpRepairBatchCausalMaskExtIdx = -1;
    int mtpRepairBatchPositionOffsetExtIdx = -1;
    int mtpRepairBatchCachePositionExtIdx = -1;
    int mtpRepairBatchKvInputExtIndices[2] = {-1, -1};
    int mtpRepairBatchKeyOutputIdx = -1;
    int mtpRepairBatchValueOutputIdx = -1;
    int mtpRepairBatchWidth = 0;

    // ─── Accepted-prefix checkpoint capture (Packets 5/6 wire layout) ────
    // 0 = off (no trailer), 1 = shadow (capture + compare against legacy recovery,
    // never selected), 2 = select (controller commits checkpoint[consumed-1]).
    // Select stays disabled until the integrated build passes repeated
    // exact-length 250-token equality.
    int mtpPrefixSelectMode = 0;
    // Soft streaming chunk boundary (optionalMask bit 15 / 32768): when > 0 and < maxNewTokens,
    // runDecodeLoop exits cleanly once tokensGenerated >= softStopTokens while proposalLimit still
    // uses the hard ceiling maxNewTokens, avoiding tail-clamped speculative steps at chunk flushes.
    int softStopTokens = 0;
    // Layer counts for the verification graph's recurrent companions.
    int mtpPrefixGdnLayerCount = 0;
    int mtpPrefixConvLayerCount = 0;
    // Per-layer binding, GDN-first then conv, layer cap 64. Each layer carries
    // THREE indices: committed-state external-input index, ORDINARY final-state
    // output index (what commitRecurrentState copies on the reference path), and
    // CHECKPOINT prefix-output index (what SELECT reads). The ordinary and
    // checkpoint arrays are DISTINCT meanings and must never be conflated.
    static constexpr int MTP_PREFIX_MAX_LAYERS = 64;
    int mtpPrefixGdnInputIndices[MTP_PREFIX_MAX_LAYERS] = {};
    int mtpPrefixGdnStateOutputIndices[MTP_PREFIX_MAX_LAYERS] = {};
    int mtpPrefixGdnOutputIndices[MTP_PREFIX_MAX_LAYERS] = {};
    int mtpPrefixConvInputIndices[MTP_PREFIX_MAX_LAYERS] = {};
    int mtpPrefixConvStateOutputIndices[MTP_PREFIX_MAX_LAYERS] = {};
    int mtpPrefixConvOutputIndices[MTP_PREFIX_MAX_LAYERS] = {};

    // Stable arrays passed as optional op inputs when the 1024 input-mask bit is set.
    NDArray* mtpRepairBatchInputIds = nullptr;
    NDArray* mtpRepairBatchTargetHidden = nullptr;
    NDArray* mtpRepairBatchCausalMask = nullptr;
    NDArray* mtpRepairBatchPositionOffset = nullptr;
    NDArray* mtpRepairBatchCachePosition = nullptr;

    // Stable-address arrays also passed as op inputs to retain lifetime and make native updates
    // explicit. The same NDArray objects are registered in mtpExtInputContext.
    NDArray* mtpInputIds = nullptr;
    NDArray* mtpTargetHidden = nullptr;
    NDArray* mtpCausalMask = nullptr;
    NDArray* mtpPositionOffset = nullptr;
    NDArray* mtpCachePosition = nullptr;
    NDArray* mtpKvBuffers[2] = {nullptr, nullptr};

    // ─── Draft model (speculatorType 3) ─────────────────────────────────────────
    // A second full SameDiff decoder - its own session, DSP plan, ext-input context and KV caches,
    // prefilled with the same prompt - proposing up to speculativeK tokens per window from the committed
    // tokens alone (no target hidden carry), like the bundled predictor above. The plan runs scalar
    // [1,1] steps over the draft's own arrays (all fetched from draftExtInputContext), embeds the token
    // ids through its own graph, and writes its KV rows in-graph at cache_position. Draft KV row p holds
    // the committed token at target position p, so a rejected window needs no repair: its rows beyond the
    // accepted prefix are rewritten by the next proposals, and the one position a fully accepted window
    // leaves unseen (the last draft) is caught up before the next proposals. Wire: tArgs[27..42] and the
    // DRAFT trailer (AutoregressiveDecode.withDraftPlan); optionalMask bit 16384.
    static constexpr int DRAFT_MAX_KV_INPUTS = 256;
    graph::NativeDynamicShapePlan* draftPlanHandle = nullptr;
    void* draftExtInputContext = nullptr;      // graph::Context* holding the draft plan's external inputs
    int draftNumPlanExternalInputs = 0;
    int draftNumPlanOutputs = 0;
    int draftInputIdsExtIdx = -1;              // [1,1] INT64 token ids (required)
    int draftPosIdsExtIdx = -1;                // position ids, -1 when the graph has none
    int draftCausalMaskExtIdx = -1;            // additive causal mask [1,1,1,L], -1 when none
    int draftPositionOffsetExtIdx = -1;        // RoPE position scalar, -1 when none
    int draftCachePositionExtIdx = -1;         // KV write position scalar, -1 when none
    int draftAttentionMaskExtIdx = -1;         // 1/0 attention mask [1,L], -1 when none
    int draftAttnMaskReformatExtIdx = -1;      // reformatted attention mask, -1 when none
    int draftLogitsOutputIdx = -1;
    int draftNumKvInputs = 0;
    int draftKvInputExtIndices[DRAFT_MAX_KV_INPUTS] = {};

    // ─── Round 181: DFlash2 block-diffusion drafter (speculatorType 4) ────────
    // Fixed-block causal sliding-window draft plan (T = dflashBlockSize, e.g. 8)
    // + fixed-block KV materialization plan (L = dflashBlockSize, writes true
    // target context K/V into dflash_past_key_values.{0..L-1} after verify).
    // Wire: tArgs[27..42] + DFL2 trailer at tArgs[45..], optionalMask bit 18 (262144).
    static constexpr int DFLASH2_MAX_LAYERS = 16;
    graph::NativeDynamicShapePlan* dflashDraftPlanHandle = nullptr;
    void* dflashDraftExtInputContext = nullptr;
    int dflashDraftNumPlanExternalInputs = 0;
    int dflashDraftNumPlanOutputs = 0;
    int dflashDraftInputIdsExtIdx = -1;       // dflash_input_ids [1, B] INT64
    int dflashDraftAnchorIdExtIdx = -1;       // dflash_anchor_id [1] INT64
    int dflashDraftCausalMaskExtIdx = -1;     // dflash_causal_mask [1, 1, B, dflashCap] FLOAT
    int dflashDraftPositionOffsetExtIdx = -1; // dflash_position_offset [] INT64
    int dflashDraftCachePositionExtIdx = -1;  // dflash_cache_position [] INT64
    int dflashMtpLogitsExtIdx = -1;           // optional dflash_mtp_logits [1, 1, V] (MoHP speculatorType=5)
    int dflashDraftIdsOutputIdx = -1;         // dflash_draft_ids [1, B-1] INT64
    int dflashTargetHiddenOutputIdx = -1;     // target_hidden_states output idx on TARGET plan
    int dflashBlockSize = 0;                  // e.g. 8
    LongType dflashMaskTokenId = 0;           // e.g. 248077
    int dflashSlidingWindow = 0;              // e.g. 2048
    graph::NativeDynamicShapePlan* dflashKvPlanHandle = nullptr;
    void* dflashKvExtInputContext = nullptr;
    int dflashKvNumPlanExternalInputs = 0;
    int dflashKvNumPlanOutputs = 0;
    int dflashKvCtxHiddenExtIdx = -1;         // dflash_kv_ctx_hidden [1, B, D]
    int dflashKvPositionOffsetExtIdx = -1;    // dflash_kv_position_offset [] INT64
    int dflashNumLayers = 0;                  // e.g. 5
    int dflashDraftKvInputExtIndices[2 * DFLASH2_MAX_LAYERS] = {}; // k0,v0,k1,v1,... on draft context
    int dflashKvOutputIndices[2 * DFLASH2_MAX_LAYERS] = {};        // k0,v0,k1,v1,... on kv plan outputs

    // Unified token-selection policy. Scalar greedy/sample are supported today; wider policies are
    // parsed and validated by tokenSamplePolicy so they cannot silently run as greedy.
    TokenSampleConfig sampleConfig;

    // Explicit opt-in periodic-tail termination. Disabled when either value is zero.
    int nativeRepetitionLoopMaxPeriod = 0;
    int nativeRepetitionLoopMaxRepeats = 0;
    int nativeFinishReason = 0;  // 0=none, 1=repetition

    // Portable streaming/cancellation hooks used by SDX generation sessions.
    // tokenCallback is notification-only. cancelCallback is polled between
    // complete decode steps so a cancelled session retains coherent KV state.
    AutoregressiveTokenCallback tokenCallback = nullptr;
    AutoregressiveCancelCallback cancelCallback = nullptr;
    void* callbackUserData = nullptr;
};

/** Host-side rolling suffix matcher shared by CPU and CUDA decode controllers. */
class StopSequenceMatcher {
 public:
  StopSequenceMatcher(const std::vector<int>& scalarStops,
                      const std::vector<std::vector<int>>& sequences) {
    for (int stop : scalarStops) _sequences.push_back({stop});
    for (const auto& sequence : sequences) {
      if (!sequence.empty()) _sequences.push_back(sequence);
    }
    for (const auto& sequence : _sequences) {
      _maxLength = std::max(_maxLength, sequence.size());
    }
  }

  bool accept(LongType token) {
    if (_maxLength == 0) return false;
    _suffix.push_back(static_cast<int>(token));
    if (_suffix.size() > _maxLength) _suffix.erase(_suffix.begin());
    for (const auto& sequence : _sequences) {
      if (sequence.size() > _suffix.size()) continue;
      auto start = _suffix.end() - static_cast<std::ptrdiff_t>(sequence.size());
      if (std::equal(sequence.begin(), sequence.end(), start)) return true;
    }
    return false;
  }

  /** Drop the last count provisional accepts so the authoritative token can be
   *  re-accepted after a rerun rewrites the emission (audit F3, CPU mirror). */
  void rollback(size_t count) {
    while (count-- > 0 && !_suffix.empty()) _suffix.pop_back();
  }

  /** Exact pre-step checkpoint of the matcher suffix. Unlike rollback(n), this
   *  restores the complete observable state, including any history that was
   *  evicted from the bounded suffix during provisional accepts. Use for
   *  multi-token transactions where a rerun may invalidate any part of the
   *  provisional sequence, not just the final token. */
  struct Snapshot {
    std::vector<int> suffix;
  };

  Snapshot snapshot() const { return Snapshot{_suffix}; }

  void restore(const Snapshot& snap) { _suffix = snap.suffix; }

  bool prime(const std::vector<int>& history) {
    bool matched = false;
    for (int token : history) matched = accept(token);
    return matched;
  }

 private:
  std::vector<std::vector<int>> _sequences;
  std::vector<int> _suffix;
  size_t _maxLength = 0;
};

/** Opt-in host-side periodic-tail matcher; bounded and shared by CPU/CUDA controllers. */
class RepetitionLoopMatcher {
 public:
  RepetitionLoopMatcher(int maxPeriod, int maxRepeats)
      : _maxPeriod(std::max(0, maxPeriod)), _maxRepeats(std::max(0, maxRepeats)) {
    _maxLength = static_cast<size_t>(_maxPeriod) * static_cast<size_t>(_maxRepeats);
  }

  bool accept(LongType token) {
    if (_maxPeriod <= 0 || _maxRepeats < 2) return false;
    _suffix.push_back(static_cast<int>(token));
    if (_suffix.size() > _maxLength) _suffix.erase(_suffix.begin());
    for (int period = 1; period <= _maxPeriod; period++) {
      size_t required = static_cast<size_t>(period) * static_cast<size_t>(_maxRepeats);
      if (required > _suffix.size()) continue;
      size_t start = _suffix.size() - required;
      bool repeated = true;
      for (size_t i = start + static_cast<size_t>(period); i < _suffix.size(); i++) {
        if (_suffix[i] != _suffix[start + ((i - start) % static_cast<size_t>(period))]) {
          repeated = false;
          break;
        }
      }
      if (repeated) return true;
    }
    return false;
  }

  bool prime(const std::vector<int>& history) {
    bool repeated = false;
    for (int token : history) repeated = accept(token);
    return repeated;
  }

 private:
  int _maxPeriod = 0;
  int _maxRepeats = 0;
  size_t _maxLength = 0;
  std::vector<int> _suffix;
};

inline bool stopTerminationAllowed(const AutoregressiveDecodeConfig* config,
                                   int generatedTokenCount) {
  if (config == nullptr || config->sampleConfig.minNewTokens <= 0) return true;
  return config->sampleConfig.generatedTokenOffset + generatedTokenCount
      >= config->sampleConfig.minNewTokens;
}

/**
 * Autoregressive decode loop (CPU and CUDA — platform selected at link time).
 *
 * When config->planHandle is non-null, executes the full native decode loop:
 *   plan.execute() → token_sample → kv_scatter → embed_lookup → input update → repeat
 *
 * When config is null or planHandle is null, falls back to the legacy path
 * (mask/pos update only — plan execution done by Java caller).
 */
SD_LIB_HIDDEN void autoregressiveDecode(
    NDArray* prefillEmbeddings,    // [1, seqLen, hidden]
    NDArray* embeddingTable,       // [vocabSize, hidden]
    NDArray* inputIds,             // [1, seqLen] INT64
    NDArray* attentionMask,        // [1, 1, seqLen, maxKvLen] (or null → built internally)
    NDArray* positionIds,          // [1, seqLen] INT64 (or null → built internally)
    NDArray** staticKvBuffers,     // 2*numKvPairs buffers (or null)
    int numKvPairs,
    NDArray* generatedTokenIds,    // [maxNewTokens] INT64 output
    NDArray* tokenCount,           // [1] INT64 output
    NDArray* timingInfo,           // [10] FLOAT output; negative [6]=repetition finish
    int maxNewTokens,
    int prefillSeqLen,
    const std::vector<int>& stopTokenIds,
    const std::vector<std::vector<int>>& stopTokenSequences,
    const std::vector<int>& stopTokenHistory,
    double temperature,
    int topK,
    double topP,
    double repPenalty,
    LaunchContext* context,
    AutoregressiveDecodeConfig* config = nullptr);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_AUTOREGRESSIVE_DECODE_H
