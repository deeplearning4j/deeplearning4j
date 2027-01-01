/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_SPECULATIVE_DECODING_H
#define LIBND4J_SPECULATIVE_DECODING_H

#include <array/NDArray.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/token_sample.h>
#include <system/common.h>

#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {

/**
 * Sampled speculative verification (ADR 0106 sampled-speculation amendment).
 *
 * A window of K drafted tokens d_0..d_{K-1} is verified against the target distributions p_0..p_K of its
 * K+1 rows (row r is the target distribution of the token that follows window input r, so row r
 * judges d_r and row K is the bonus row). Each draft was drawn from a draft distribution q_r (or is a
 * deterministic proposal, a point mass). With r_i ~ U[0,1):
 *   accept d_r  iff  u_r < min(1, p_r(d_r) / q_r(d_r))
 * and at the first rejection at row a the emitted token is drawn from the normalized residual
 * max(0, p_a - q_a); if every draft is accepted it is drawn from p_K. The committed sequence
 * d_0..d_{a-1}, e_a is distributed exactly as K+1 non-speculative samples from p, for any q
 * (Leviathan et al. 2023, Chen et al. 2023), which is why every drafter (n-gram, bundled MTP,
 * draft model) shares this one verifier.
 *
 * Draws are inverse-CDF over the INDEX-ORDER cumulative mass (the draw tokenSample makes): the first
 * index whose running mass reaches u * totalMass, over strictly positive weights only.
 *
 * @param context         launch context
 * @param targetProbs     [B, K+1, V] FLOAT processed target distributions (tokenSampleProbabilities rows)
 * @param draftProbs      [B, K, V] processed draft distributions q (same dtype), or nullptr when the
 *                        drafts are deterministic (q = point mass at d_r, as for the n-gram proposer)
 * @param draftTokenIds   [B, K] integer drafts (any rank holding B * K ids, read in logical C order); the first
 *                        negative id ends that element's draft early
 *                        (rows beyond it are not verified and the bonus row is the one at that index)
 * @param randVals        [B, K+1] FLOAT uniforms in [0,1): randVals[b][r] is row r's accept test and
 *                        randVals[b][K] the single draw of the residual / bonus token
 * @param outputTokenIds  [B, K+1] INT64: accepted drafts at [0, numAccepted), the residual / bonus
 *                        token at index numAccepted, -1 after that
 * @param numAccepted     [B] INT64 number of accepted DRAFT tokens (excludes the residual / bonus token)
 */
SD_LIB_HIDDEN void treeSpeculativeSampling(LaunchContext* context,
                                            NDArray* targetProbs,
                                            NDArray* draftProbs,
                                            NDArray* draftTokenIds,
                                            NDArray* randVals,
                                            NDArray* outputTokenIds,
                                            NDArray* numAccepted);

// The draft-id storage types the speculative verification admits: every integer type. The kernels
// and the token program read the ids as INT64 (the first negative id ends the proposal). Every type
// but UINT64 widens exactly; a UINT64 id >= 2^63 saturates to INT64_MAX, an id beyond every vocab,
// so its draft is rejected exactly as any id >= V is -- it never wraps into the negative proposal end.
SD_INLINE bool speculativeDraftIdsTypeAdmitted(DataType type) {
  switch (type) {
    case DataType::INT8:
    case DataType::INT16:
    case DataType::INT32:
    case DataType::INT64:
    case DataType::UINT8:
    case DataType::UINT16:
    case DataType::UINT32:
    case DataType::UINT64:
      return true;
    default:
      return false;
  }
}

// The offset of logical C-order element `linear` of the array `shapeInfo` describes, through that array's OWN
// extents and strides (C or F order, offset, stepped or permuted views alike). It is relative to the array's
// view-shifted buffer: bufferAsT() / specialBuffer() already include offset(), which is never added again.
SD_INLINE SD_HOST_DEVICE LongType speculativeElementOffset(const LongType* shapeInfo, LongType linear) {
  const int rank = static_cast<int>(shape::rank(shapeInfo));
  const LongType* extents = shape::shapeOf(shapeInfo);
  const LongType* strides = shape::stride(shapeInfo);
  LongType coords[SD_MAX_RANK];
  LongType offset = 0;
  INDEX2COORDS(linear, rank, extents, coords);
  COORDS2INDEX(rank, strides, coords, offset);
  return offset;
}

// A draft id of storage type I as the INT64 the accept tests compare (speculativeDraftIdsTypeAdmitted): exact for
// every admitted type below 2^63; a 64-bit unsigned id at or beyond 2^63 saturates at INT64_MAX, an id beyond every
// vocab, so its draft is rejected exactly as any id >= V is and never wraps into the negative proposal end.
template <typename I>
SD_INLINE SD_HOST_DEVICE LongType speculativeDraftIdValue(I raw) {
  if constexpr (std::is_unsigned<I>::value && sizeof(I) == sizeof(LongType)) {
    const I limit = static_cast<I>(0x7FFFFFFFFFFFFFFFULL);
    return raw > limit ? static_cast<LongType>(0x7FFFFFFFFFFFFFFFLL) : static_cast<LongType>(raw);
  } else {
    return static_cast<LongType>(raw);
  }
}

// Checks the operands of treeSpeculativeSampling against its contract (shared by every backend):
// floating [B, K+1, V] target rows, optional same-dtype [B, K, V] draft rows, integer [B, K] drafts
// (speculativeDraftIdsTypeAdmitted), FLOAT32 [B, K+1] uniforms, INT64 [B, K+1] tokens and INT64 [B]
// accepted counts, of ANY layout: every helper addresses each operand through its own shape and
// strides (speculativeElementOffset), so no order or density is required. randVals may be null:
// treeSpeculativeSamplingFromSeed checks the structure before it draws the uniforms itself;
// treeSpeculativeSampling requires them.
SD_INLINE void treeSpeculativeSamplingCheck(NDArray* targetProbs, NDArray* draftProbs, NDArray* draftTokenIds,
                                            NDArray* randVals, NDArray* outputTokenIds, NDArray* numAccepted) {
  auto fail = [](const char* what) {
    const std::string message = std::string("treeSpeculativeSampling: ") + what;
    THROW_EXCEPTION(message.c_str());
  };
  if (targetProbs == nullptr || draftTokenIds == nullptr || outputTokenIds == nullptr || numAccepted == nullptr)
    fail("targetProbs, draftTokenIds, outputTokenIds and numAccepted are required");
  if (!DataTypeUtils::isR(targetProbs->dataType()) || targetProbs->rankOf() != 3 || targetProbs->sizeAt(1) < 1)
    fail("targetProbs must be floating [batch, K+1, vocab]");
  const LongType batch = targetProbs->sizeAt(0);
  const LongType specLen = targetProbs->sizeAt(1) - 1;
  const LongType vocab = targetProbs->sizeAt(2);
  if (draftProbs != nullptr &&
      (draftProbs->dataType() != targetProbs->dataType() || draftProbs->rankOf() != 3 ||
       draftProbs->sizeAt(0) != batch || draftProbs->sizeAt(1) != specLen || draftProbs->sizeAt(2) != vocab))
    fail("draftProbs must be a [batch, K, vocab] array of targetProbs' dtype (or null)");
  if (!speculativeDraftIdsTypeAdmitted(draftTokenIds->dataType()) || draftTokenIds->lengthOf() != batch * specLen)
    fail("draftTokenIds must be an integer [batch, K] array (INT8..INT64, UINT8..UINT64)");
  if (randVals != nullptr &&
      (randVals->dataType() != DataType::FLOAT32 || randVals->lengthOf() != batch * (specLen + 1)))
    fail("randVals must be FLOAT32 [batch, K+1]");
  if (outputTokenIds->dataType() != DataType::INT64 || outputTokenIds->lengthOf() != batch * (specLen + 1))
    fail("outputTokenIds must be INT64 [batch, K+1]");
  if (numAccepted->dataType() != DataType::INT64 || numAccepted->lengthOf() != batch)
    fail("numAccepted must be INT64 [batch]");
}

/**
 * The probability every token has under tokenSample's temperature -> top-k -> softmax -> top-p pipeline
 * (token_sample.h / token_sample_semantics.h: AccT accumulator, k-th largest threshold with ties kept,
 * kept-weight cutoff with ties kept, a mask-sentinel logit weighs exactly 0), normalized over the
 * kept tokens: the sampler draws token v with exactly probabilities[row][v]. All-zero when the row
 * keeps nothing. Greedy parameters (temperature <= 0, topK <= 0, topP <= 0) give the one-hot of the
 * greedy argmax (lowest index wins ties). Rows are the rows tokenSampleRows(logits) addresses
 * (the last position of a rank-3 logits array).
 *
 * @param logits        [vocab], [rows, vocab] or [rows, seqLen, vocab] floating logits (read only)
 * @param probabilities C-ordered FLOAT32 with rows * vocab elements, row r = elements [r * vocab, (r + 1) * vocab)
 *                      (written)
 */
SD_LIB_HIDDEN void tokenSampleProbabilities(NDArray* logits, NDArray* probabilities,
                                            double temperature, int topK, double topP,
                                            LaunchContext* context);

/**
 * Fills uniforms[i] = tokenSampleUniform(rootSeed, firstRow + i, kTokenSampleDrawTarget) for every
 * element: draws from the SAME counter-based Philox stream the decode sampler draws from
 * (token_sample_semantics.h), so a verified speculative step consumes the sampler's RNG stream
 * (rootSeed = tokenSampleStepSeed(resolvedSeed, step) resolved by the decode loop). Rows >= 1 are
 * used by speculation; row 0 belongs to the scalar sampler of the same step.
 *
 * @param uniforms FLOAT32 vector (written; on CUDA enqueued on the context stream, no host wait)
 */
SD_LIB_HIDDEN void tokenSampleUniforms(NDArray* uniforms, LongType rootSeed, LongType firstRow,
                                       LaunchContext* context);

/**
 * Draws one token per probability row by the index-order inverse CDF of treeSpeculativeSampling.
 *
 * @param probabilities C-ordered floating weights, rows * vocab elements of any rank (non-negative; zero is
 *                      never drawn); row r is elements [r * vocab, (r + 1) * vocab)
 * @param uniforms      [rows] FLOAT32 uniforms in [0,1)
 * @param tokens        [rows] INT64 drawn token (0 when a row has no positive weight)
 */
SD_LIB_HIDDEN void probabilityRowSample(NDArray* probabilities, NDArray* uniforms, NDArray* tokens,
                                        LaunchContext* context);

/**
 * probability_row_sample's body, seed-taking: draws the decode sampler's Philox uniforms rows
 * firstRow + i internally (tokenSampleUniforms) and runs the index-order draw over the caller's
 * stored rows. Every backend implements THIS form: CPU / CUDA draw then call probabilityRowSample;
 * Vulkan dispatches the op, whose program draws in-kernel from the same (rootSeed, rows) -- the
 * pre-drawn uniforms of probabilityRowSample could not enter a device program.
 *
 * @param probabilities C-ordered floating weights, rows * vocab elements of any rank
 * @param rootSeed      the positive resolved step root (validated here)
 * @param firstRow      the stream row of the first uniform (>= 0, validated here)
 * @param tokens        [rows] INT64 drawn token (0 when a row has no positive weight)
 */
SD_LIB_HIDDEN void probabilityRowSampleFromSeed(NDArray* probabilities, LongType rootSeed, LongType firstRow,
                                                NDArray* tokens, LaunchContext* context);

/**
 * speculative_verify's body, seed-taking: runs the structural check (before anything allocates),
 * draws the decode sampler's Philox uniforms rows rowBase + r for the accept tests and the single
 * residual / bonus draw (tokenSampleUniforms), and runs treeSpeculativeSampling. Every backend
 * implements THIS form: CPU / CUDA draw then call treeSpeculativeSampling; Vulkan dispatches the
 * op, whose program draws in-kernel from the same (rootSeed, rows).
 *
 * @param targetProbs    [batch, K+1, V] FLOAT32 target distributions
 * @param draftProbs     [batch, K, V] FLOAT32 draft distributions, or nullptr for point-mass drafts
 * @param draftTokenIds  [batch, K] INT64 proposed drafts (-1 after the last)
 * @param rootSeed       the positive resolved step root (validated here)
 * @param rowBase        the verification stream-row base (>= 1; row 0 is the scalar sampler's own)
 * @param outputTokenIds [batch, K+1] INT64 written
 * @param numAccepted    [batch] INT64 written
 */
SD_LIB_HIDDEN void treeSpeculativeSamplingFromSeed(LaunchContext* context, NDArray* targetProbs, NDArray* draftProbs,
                                                   NDArray* draftTokenIds, LongType rootSeed, LongType rowBase,
                                                   NDArray* outputTokenIds, NDArray* numAccepted);

/**
 * The processed distribution of ONE logits row of a speculative window under the decode sampling policy
 * (exactly the stages tokenSamplePolicy runs for a SAMPLE step, in its order: stop-token suppression
 * -> repetition / frequency / presence penalties against `history` -> min-p -> typical-p ->
 * temperature / top-k / softmax / top-p), written into probabilities row `probabilitiesRow`.
 * The logits row is first copied into `scratch`, so the caller's logits (and every other window row)
 * stay untouched. XTC is not a deterministic transform of the distribution and is rejected.
 *
 * @param logits             [1, W, V] or [W, V] window logits; `logitsRow` selects the row
 * @param logitsRow          window row to process
 * @param scratch            [1, 1, V] (rank-3 logits) or [1, V] (rank-2) working copy, same dtype as logits
 *                           (speculativeScratchFor)
 * @param history            INT64 token history the penalties read (nullptr when the config has none)
 * @param probabilities      [rows, V] or [1, rows, V] FLOAT32 destination
 * @param probabilitiesRow   destination row
 * @param config             decode sampler config of this row (generatedTokenOffset = tokens generated
 *                           before the row, so the min-new-tokens stop floor lands per row)
 */
SD_LIB_HIDDEN void speculativeRowProbabilities(NDArray* logits, LongType logitsRow, NDArray* scratch,
                                               NDArray* history, NDArray* probabilities,
                                               LongType probabilitiesRow, const TokenSampleConfig& config,
                                               LaunchContext* context);

// Rows of the decode sampler's Philox stream (tokenSampleUniforms firstRow) a speculative window uses; row 0
// is the scalar sampler's own. Verification draws rows [1, K+1], draft draw `slot` takes row
// kSpeculativeDraftRowBase + slot (K <= 32), so no two draws of a step share a counter.
static constexpr LongType kSpeculativeVerifyRowBase = 1;
static constexpr LongType kSpeculativeDraftRowBase = 64;

/**
 * Per-decode-call state of sampled speculation: the processed-distribution rows of the target window
 * (and of a stochastic drafter), the draft ids, the uniforms and the verifier's results. Created once the
 * first window / draft knows the vocabulary (sampledSpeculationEnsure), reused for every step: no
 * allocation after that, stable addresses for CUDA graph replay of the surrounding plans.
 */
struct SampledSpeculation {
  NDArray* targetScratch = nullptr;   // [1,1,V] target-logits dtype: one window row being processed
  NDArray* draftScratch = nullptr;    // [1,1,V] draft-logits dtype
  NDArray* targetProbs = nullptr;     // [1,K+1,V] FLOAT32 processed target distribution of each window row
  NDArray* draftProbs = nullptr;      // [1,K,V] FLOAT32 draft distributions (stochastic drafters only)
  NDArray* draftIds = nullptr;        // [K] INT64 proposed drafts, -1 after the last one
  NDArray* uniforms = nullptr;        // [K+1] FLOAT32 accept tests + the residual / bonus draw
  NDArray* draftUniform = nullptr;    // [1] FLOAT32 draw of one stochastic draft
  NDArray* outTokens = nullptr;       // [1,K+1] INT64 verified tokens (see treeSpeculativeSampling)
  NDArray* numAccepted = nullptr;     // [1] INT64 accepted drafts
  NDArray* history = nullptr;         // [historyCapacity] INT64 generated prefix ++ drafts (penalty history)
  int capacityK = 0;
  LongType vocab = 0;

  SampledSpeculation() = default;
  SampledSpeculation(const SampledSpeculation&) = delete;
  SampledSpeculation& operator=(const SampledSpeculation&) = delete;
  ~SampledSpeculation() {
    delete targetScratch;
    delete draftScratch;
    delete targetProbs;
    delete draftProbs;
    delete draftIds;
    delete uniforms;
    delete draftUniform;
    delete outTokens;
    delete numAccepted;
    delete history;
  }
};

/**
 * The working copy speculativeRowProbabilities processes one logits row in: (re)created in `slot` when
 * missing or when the logits' dtype / vocabulary changed, with the rank of the logits ([1,1,V] for rank 3,
 * [1,V] for rank 2).
 */
SD_INLINE NDArray* speculativeScratchFor(NDArray*& slot, NDArray* logits, LaunchContext* context) {
  const int rank = logits->rankOf();
  const LongType vocab = logits->sizeAt(rank - 1);
  if (slot == nullptr || slot->dataType() != logits->dataType() || slot->lengthOf() != vocab ||
      slot->rankOf() != rank) {
    delete slot;
    std::vector<LongType> shape = rank == 3 ? std::vector<LongType>{1, 1, vocab} : std::vector<LongType>{1, vocab};
    slot = new NDArray('c', shape, logits->dataType(), context);
  }
  return slot;
}

/**
 * Allocates the arrays of `state` for windows of up to specK drafts over `vocab` tokens (once; a later
 * call with the same geometry is a no-op, a different geometry throws). stochasticDrafts adds the
 * draft-distribution rows a drafter that samples (bundled MTP, draft model) needs; deterministic
 * proposers (n-gram) verify against point-mass drafts. historyCapacity bounds generated prefix + K.
 */
SD_LIB_HIDDEN void sampledSpeculationEnsure(SampledSpeculation& state, LongType vocab, int specK,
                                            bool stochasticDrafts, LongType historyCapacity,
                                            LaunchContext* context);

/**
 * Enqueues the sampled verification of one speculative window on the context's stream (no host wait):
 * processes the K'+1 target rows of `windowLogits` ([1, W, V], W >= K'+1) with the decode sampling
 * policy, draws the Philox uniforms of the step and runs treeSpeculativeSampling. The caller has
 * written the K' proposed drafts into state.draftIds (-1 after them) and, for a stochastic drafter, the
 * draft rows into state.draftProbs (enqueueSampledDraft); the results are state.outTokens (accepted
 * drafts, then the residual / bonus token at index numAccepted) and state.numAccepted.
 *
 * @param proposed         K' drafts verified (1 <= K' <= K)
 * @param generatedTokenIds output ids so far (the penalty history = ids [0, tokensGenerated) ++ drafts)
 * @param fallbackHistory  the history tokenSamplePolicy reads when nothing has been generated (inputIds)
 * @param windowConfig     the step's sampler config; generatedTokenOffset = tokens generated before the window
 * @param stepRootSeed     tokenSampleStepSeed(resolvedSeed, step)
 */
SD_LIB_HIDDEN void enqueueSampledVerification(SampledSpeculation& state, NDArray* windowLogits, int proposed,
                                              NDArray* generatedTokenIds, int tokensGenerated,
                                              NDArray* fallbackHistory, const TokenSampleConfig& windowConfig,
                                              LongType stepRootSeed, LaunchContext* context);

/**
 * Enqueues one stochastic draft: processes `draftLogits` ([1,1,V]) with the temperature / top-k / top-p of
 * the sampler (a draft distribution may be ANY distribution, so no penalty or filter stage runs on it),
 * stores that distribution as draft row `slot` and draws the draft token with the step's Philox stream
 * into `tokenOut` ([1] INT64: a device or host slot, written in stream order).
 */
SD_LIB_HIDDEN void enqueueSampledDraft(SampledSpeculation& state, NDArray* draftLogits, int slot,
                                       const TokenSampleConfig& stepConfig, LongType stepRootSeed,
                                       NDArray* tokenOut, LaunchContext* context);

/**
 * Greedy tree verification for speculative decoding.
 *
 * Verifies draft tokens against target model argmax predictions.
 * Accepts draft tokens as long as they match the greedy target prediction.
 * At the first mismatch, outputs the target model's prediction instead.
 *
 * @param context         launch context
 * @param targetLogits    [batchSize, maxSpecLen, vocabSize] target model logits
 * @param draftTokenIds   [batchSize, maxSpecLen] proposed draft tokens
 * @param outputTokenIds  [batchSize, maxSpecLen+1] verified token sequence
 * @param numAccepted     [batchSize] number of accepted draft tokens per sequence
 */
SD_LIB_HIDDEN void treeVerifyGreedy(LaunchContext* context,
                                     NDArray* targetLogits,
                                     NDArray* draftTokenIds,
                                     NDArray* outputTokenIds,
                                     NDArray* numAccepted);

/**
 * Spare-row 2-branch greedy speculative verification (Basalt PR #5325).
 *
 * Verifies a primary draft chain on rows [0..primaryLen-1] (with bonus row primaryLen) plus an
 * optional 2nd-choice alternate branch at spare row altRowIdx[b] branching off altForkPos[b].
 * If the primary chain mismatches at altForkPos[b] and the target argmax equals altTokenId[b],
 * the verifier switches to the spare row, emits altTokenId[b] plus the bonus argmax(logits[altRow]),
 * sets usedAltBranch[b] = 1, and records the exact accepted flat row indices for KV compaction
 * and accepted-row-only DSA/QSA indexer updates.
 *
 * @param targetLogits       [B, W, V] floating target logits (W >= primaryLen + 1)
 * @param primaryDraftIds    [B, primaryLen] INT32 primary draft token IDs
 * @param altForkPos         [B] INT32 fork step in [0, primaryLen - 1] (negative disables spare row)
 * @param altTokenId         [B] INT32 2nd-choice alternate token ID at altForkPos
 * @param altRowIdx          [B] INT32 spare row index in [primaryLen + 1, W - 1] (negative disables)
 * @param outputTokenIds     [B, primaryLen + 1] INT32 emitted tokens (-1 past numAccepted)
 * @param numAccepted        [B] INT32 count of accepted draft tokens (excludes final bonus/correction)
 * @param usedAltBranch      [B] INT32 1 if spare alternate branch was taken, 0 otherwise
 * @param acceptedRowIndices [B, primaryLen + 1] INT32 flat window row indices committed (-1 unused)
 */
SD_LIB_HIDDEN void treeVerifyTwoBranchGreedy(LaunchContext* context,
                                              NDArray* targetLogits,
                                              NDArray* primaryDraftIds,
                                              NDArray* altForkPos,
                                              NDArray* altTokenId,
                                              NDArray* altRowIdx,
                                              NDArray* outputTokenIds,
                                              NDArray* numAccepted,
                                              NDArray* usedAltBranch,
                                              NDArray* acceptedRowIndices);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_SPECULATIVE_DECODING_H
