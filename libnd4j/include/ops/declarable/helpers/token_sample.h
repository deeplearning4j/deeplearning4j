/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#ifndef LIBND4J_HELPERS_TOKEN_SAMPLE_H
#define LIBND4J_HELPERS_TOKEN_SAMPLE_H

#include <system/op_boilerplate.h>
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <graph/GraphBackend.h>
#include <graph/RandomGenerator.h>
#include <ops/declarable/helpers/reproducible_math.h>

#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

/** Strategy IDs mirrored by SamplingConfig.DecodeStrategy ordinal values. */
enum TokenSampleStrategy {
    TOKEN_SAMPLE_AUTO = 0,
    TOKEN_SAMPLE_GREEDY = 1,
    TOKEN_SAMPLE_SAMPLE = 2,
    TOKEN_SAMPLE_SPECULATIVE = 3,
    TOKEN_SAMPLE_CONTRASTIVE = 4,
    TOKEN_SAMPLE_BEAM = 5
};

/**
 * Unified token-selection policy config used by autoregressive_decode.
 *
 * The existing scalar row samplers remain the primitive; this struct is the shared policy envelope that
 * lets greedy, stochastic sampling, speculative, contrastive, and beam decoding enter one selector path.
 * Today only the scalar B=1,W=1 GREEDY/SAMPLE policies execute; wider policies are validated here and
 * rejected until the ADR 0106 masked multi-position forward lands.
 */
struct TokenSampleConfig {
    int strategy = TOKEN_SAMPLE_AUTO;
    int batchMax = 1;
    int windowMax = 1;
    int activeBatch = 1;
    int activeWindow = 1;

    double temperature = 0.0;
    int topK = 0;
    double topP = 0.0;
    double minP = 0.0;
    double repPenalty = 1.0;
    double freqPenalty = 0.0;
    double presPenalty = 0.0;

    int numBeams = 1;
    double lengthPenalty = 1.0;
    double penaltyAlpha = 0.0;
    int contrastiveTopK = 0;
    int hiddenOutputIdx = -1;

    // Stop-token floor: while generatedTokenOffset < minNewTokens, stop-token logits are masked.
    int minNewTokens = 0;
    int generatedTokenOffset = 0;
    const int* stopTokenIds = nullptr;
    int stopTokenCount = 0;
    LongType seed = 0;

    // Typical-p (entropy-based) filtering — 0 < typicalP < 1 enables; 1.0 = off.
    // Keeps tokens whose |−log p_i − H| deviation from entropy is smallest,
    // accumulating until their cumulative mass >= typicalP.
    // Applied after temperature scaling, before standard truncation samplers.
    double typicalP = 1.0;

    // XTC (Exclude Top Choices) sampling — with probability xtcProbability,
    // among tokens with softmax prob >= xtcThreshold, mask all EXCEPT the
    // lowest-probability surviving one. xtcProbability=0 = off.
    // Applied after typical-p and other truncation stages, before final sample.
    double xtcProbability = 0.0;
    double xtcThreshold = 0.1;
};

struct TokenSampleResult {
    LongType selectedToken = -1;
    int selectedBatch = 0;
    int selectedWindow = 0;
    int acceptedCount = 1;
    int parentBeam = 0;
    double score = 0.0;
};

/**
 * Samples one token per row of logits, drawing tokenSampleUniform(resolveTokenSampleSeed(seed), ...)
 * (token_sample_semantics.h). logits is read only.
 */
SD_LIB_HIDDEN void tokenSample(NDArray* logits, NDArray* output,
                                double temperature, int topK, double topP,
                                LongType seed, LaunchContext* context);

/**
 * Stop-token suppression, pipeline stage 1 (see tokenSampleWithPenalties): while
 * {@code config.generatedTokenOffset < config.minNewTokens} (and minNewTokens > 0 and stop ids are
 * configured) every stop id in [0, vocabSize) of every row (the LAST sequence position of rank-3
 * logits) is overwritten IN PLACE with the dtype mask sentinel -maskSentinelOrMax<T> (-inf for FLOAT/DOUBLE,
 * -max for HALF/BFLOAT16); ids outside [0, vocabSize) are skipped. A no-op when the gate is closed.
 * This is exactly the step tokenSamplePolicy runs before every strategy; the generic sampler ops
 * run it on their OUTPUT (or a working copy), never on their input.
 */
SD_LIB_HIDDEN void suppressStopTokens(NDArray* logits, const TokenSampleConfig& config,
                                      LaunchContext* context);

/**
 * The optional decode-policy IArg tail every sampler op (sampling_penalties, typical_p_filter,
 * xtc_filter, token_sample) accepts after its own {@code baseIArgs} IArgs:
 * {@code [minNewTokens, generatedOffset, stopCount, stopId_0 .. stopId_{stopCount-1}]} - the
 * layout parseTokenSamplePolicyTail (below) decodes and tokenSamplePolicy attaches to the first op
 * of its chain.
 */
/**
 * The tail's word offsets relative to the op's own {@code baseIArgs}: the ONE statement of the
 * layout. parseTokenSamplePolicyTail decodes through it, and every compiled program's runtime
 * ordinal into the tail (TokenSamplerContract / TokenFilterContract generatedOffsetIArg, the
 * GENERATED_OFFSET runtime operand) names its word through it, so the two cannot disagree.
 */
struct TokenSamplePolicyTailLayout {
    static constexpr size_t kMinNewTokens = 0;
    static constexpr size_t kGeneratedOffset = 1;
    static constexpr size_t kStopCount = 2;
    static constexpr size_t kFirstStopId = 3;
};

struct TokenSamplePolicyTail {
    bool present = false;
    int minNewTokens = 0;
    int generatedTokenOffset = 0;
    std::vector<int> stopTokenIds;

    /** The suppression config this tail describes (stopTokenIds must outlive the result). */
    TokenSampleConfig suppressionConfig() const {
        TokenSampleConfig config;
        config.minNewTokens = minNewTokens;
        config.generatedTokenOffset = generatedTokenOffset;
        config.stopTokenIds = stopTokenIds.empty() ? nullptr : stopTokenIds.data();
        config.stopTokenCount = static_cast<int>(stopTokenIds.size());
        return config;
    }

    /** Whether the stage-1 gate is open: stop ids are masked for this step. */
    bool suppresses() const {
        return present && minNewTokens > 0 && generatedTokenOffset < minNewTokens && !stopTokenIds.empty();
    }
};

/**
 * Parses the decode-policy tail from {@code iArgs} after {@code baseIArgs} op IArgs. Returns false
 * (with {@code error} set) when IArgs exist past the base but are not a well-formed tail:
 * fewer than 3 words, a negative minNewTokens / generatedOffset / stopCount, or a stopCount that
 * does not match the trailing word count. Stop ids outside [0, vocabSize) are carried and skipped
 * by suppressStopTokens, like the policy path.
 */
inline bool parseTokenSamplePolicyTail(const std::vector<LongType>& iArgs, size_t baseIArgs,
                                       TokenSamplePolicyTail& tail, const char** error) {
    tail = TokenSamplePolicyTail();
    if (iArgs.size() <= baseIArgs) return true;
    const size_t words = iArgs.size() - baseIArgs;
    if (words < TokenSamplePolicyTailLayout::kFirstStopId) {
        *error = "decode-policy tail needs [minNewTokens, generatedOffset, stopCount, stopIds...]";
        return false;
    }
    const LongType minNewTokens = iArgs[baseIArgs + TokenSamplePolicyTailLayout::kMinNewTokens];
    const LongType generatedOffset = iArgs[baseIArgs + TokenSamplePolicyTailLayout::kGeneratedOffset];
    const LongType stopCount = iArgs[baseIArgs + TokenSamplePolicyTailLayout::kStopCount];
    if (minNewTokens < 0 || generatedOffset < 0 || stopCount < 0
        || minNewTokens > std::numeric_limits<int>::max()
        || generatedOffset > std::numeric_limits<int>::max()) {
        *error = "decode-policy tail minNewTokens / generatedOffset / stopCount must be non-negative ints";
        return false;
    }
    if (static_cast<size_t>(stopCount) != words - TokenSamplePolicyTailLayout::kFirstStopId) {
        *error = "decode-policy tail stopCount must match the number of trailing stop ids";
        return false;
    }
    tail.present = true;
    tail.minNewTokens = static_cast<int>(minNewTokens);
    tail.generatedTokenOffset = static_cast<int>(generatedOffset);
    tail.stopTokenIds.reserve(static_cast<size_t>(stopCount));
    for (size_t i = 0; i < static_cast<size_t>(stopCount); i++) {
        const LongType id = iArgs[baseIArgs + TokenSamplePolicyTailLayout::kFirstStopId + i];
        // An id that does not fit an int can never be in [0, vocabSize): carry -1, which the
        // suppression loop skips exactly like any other out-of-range id.
        tail.stopTokenIds.push_back(id < 0 || id > std::numeric_limits<int>::max() ? -1 : static_cast<int>(id));
    }
    return true;
}

/**
 * The optional token-mask input of the sampler ops (token_sample input 1, sampling_penalties
 * input 2, typical_p_filter input 1, xtc_filter input 1): an INT32 packed allow-bitmask,
 * {@code [ceil(V/32)]} (one mask shared by every row) or {@code [rows, ceil(V/32)]} (one per row;
 * rows = dim 0 of the logits, the batch of rank-3 logits). Bit {@code (w[v >> 5] >> (v & 31)) & 1}
 * set = column v allowed; a clear bit makes column v of the LAST sequence position read as the
 * dtype sentinel -maskSentinelOrMax<T> (token_sample_semantics.h tokenSampleMaskAllows /
 * tokenSampleMaskedRead), the stage-1 rule stop suppression uses. Bits past V are ignored.
 * Any word stride is accepted.
 */
struct TokenSampleMaskLayout {
    const int32_t* words = nullptr;   // filled by the backend (host or device pointer)
    LongType rowStride = 0;           // 0: one mask shared by every row
    LongType wordStride = 1;
};

/** Words per mask row for a vocabulary of {@code vocabSize} columns. */
inline LongType tokenSampleMaskWords(LongType vocabSize) {
    return vocabSize <= 0 ? 0 : (vocabSize + 31) / 32;
}

/**
 * Validates {@code mask} against logits with {@code rows} rows of {@code vocabSize} columns and
 * fills the strides of {@code layout} (not its pointer). Returns false with {@code error} set
 * when the mask is not INT32, has the wrong rank, the wrong word count, or a row count other
 * than 1 or {@code rows}.
 */
inline bool resolveTokenSampleMask(NDArray* mask, LongType rows, LongType vocabSize,
                                   TokenSampleMaskLayout& layout, const char** error) {
    layout = TokenSampleMaskLayout();
    if (mask == nullptr) return true;
    if (mask->dataType() != DataType::INT32) {
        *error = "token mask must be INT32 (packed allow-bits, 32 columns per word)";
        return false;
    }
    const int rank = mask->rankOf();
    const LongType words = tokenSampleMaskWords(vocabSize);
    if (rank == 1) {
        if (mask->sizeAt(0) != words) {
            *error = "token mask [W] must hold exactly ceil(vocabSize / 32) words";
            return false;
        }
        layout.rowStride = 0;
        layout.wordStride = mask->stridesOf()[0];
        return true;
    }
    if (rank == 2) {
        if (mask->sizeAt(1) != words) {
            *error = "token mask [rows, W] must hold exactly ceil(vocabSize / 32) words per row";
            return false;
        }
        if (mask->sizeAt(0) != rows && mask->sizeAt(0) != 1) {
            *error = "token mask [rows, W] must have 1 row or one row per logits row";
            return false;
        }
        layout.rowStride = mask->sizeAt(0) == 1 ? 0 : mask->stridesOf()[0];
        layout.wordStride = mask->stridesOf()[1];
        return true;
    }
    *error = "token mask must be rank 1 [W] or rank 2 [rows, W]";
    return false;
}

/** Rows (dim 0 of rank 2/3, 1 for rank 1) and vocabulary (last dim) of sampler logits. */
inline void tokenSampleRowsAndVocab(NDArray* logits, LongType& rows, LongType& vocabSize) {
    const int rank = logits->rankOf();
    rows = rank <= 1 ? 1 : logits->sizeAt(0);
    vocabSize = rank == 0 ? 1 : logits->sizeAt(rank - 1);
}

/**
 * {@link tokenSample} over logits whose columns with a clear {@code mask} bit read as the dtype
 * sentinel - identical tokens to sampling a copy with the sentinel stored there, without the copy:
 * CPU and CUDA read the bit inside the sampling kernels (no extra launch), Vulkan binds the mask
 * as an operand of the kGreedy / kSampleSelect stage. {@code mask == nullptr} is tokenSample.
 */
SD_LIB_HIDDEN void tokenSampleMasked(NDArray* logits, NDArray* output, NDArray* mask,
                                     double temperature, int topK, double topP,
                                     LongType seed, LaunchContext* context);

/**
 * {@link tokenSampleMasked} of an op call (ADR 0126): a seed <= 0 takes its root from {@code rng}
 * (tokenSampleContextRoot, token_sample_semantics.h) instead of the wall clock, and a call that
 * draws then advances {@code rng} by kTokenSampleContextSteps. A greedy selection neither reads nor
 * advances it. On CUDA the kernel reads the generator's device-resident state, so a captured call
 * draws a fresh root on every replay.
 */
SD_LIB_HIDDEN void tokenSampleMasked(NDArray* logits, NDArray* output, NDArray* mask,
                                     double temperature, int topK, double topP,
                                     LongType seed, graph::RandomGenerator& rng, LaunchContext* context);

/**
 * Stage-1 token mask for the filter ops: writes {@code target} = {@code source} with every column
 * whose {@code mask} bit is clear (last sequence position) set to the dtype sentinel. Fused copy +
 * mask in ONE pass / launch; {@code source == target} masks in place (only cleared columns are
 * written). source and target must have the same shape and dtype.
 */
SD_LIB_HIDDEN void applyTokenSampleMask(NDArray* source, NDArray* target, NDArray* mask,
                                        LaunchContext* context);

/**
 * Selects one token per row of logits and reports the probability of each selected token.
 *
 * Greedy (temperature <= 0, topK <= 0 and topP <= 0): the argmax of the row, lowest index on
 * ties, never NaN and never a masked column (a logit at or below the dtype's mask sentinel: -inf for
 * FLOAT/DOUBLE, -65504 for HALF, -max for BFLOAT16); its probability is 1, the selection being a draw
 * from a point mass. A row with no value above the mask sentinel selects token 0 with probability 0.
 *
 * Otherwise the row becomes softmax weights (tokenSampleWeight) of the logits scaled by
 * 1 / temperature (by 1 when temperature <= 0): the largest weight is 1, and a masked column's is
 * exactly 0 whatever the temperature. Truncation keeps the
 * tokens whose weight reaches a threshold, so equal weights are kept or dropped together:
 *  - top-k (0 < topK < vocab): the topK-th largest positive weight (0 when fewer are positive);
 *  - top-p (0 < topP < 1): the largest threshold, at least the top-k threshold, at which the
 *    kept weights still hold topP of the weight kept by top-k.
 * Row b is drawn at u_b by inverse CDF over the kept tokens of positive weight: the first, in
 * vocabulary order, whose cumulative weight exceeds u_b times the kept total (the last such token
 * when rounding leaves none). u_b is uniforms[b] when uniforms is given, else G.relativeT(b) of
 * the generator G the seed selects (see seed below).
 * A row without positive weight selects token 0 with probability 0. NaN weights are never kept.
 *
 * @param logits        floating [vocab], [batch, vocab] or [batch, seqLen, vocab] (the last
 *                      position is sampled); read only
 * @param output        INT64 token ids, batch elements (one for rank-1 logits)
 * @param probabilities floating, batch elements: the probability of each selected token under the
 *                      kept, renormalized distribution (may be nullptr)
 * @param uniforms      floating, batch values in [0, 1) (may be nullptr)
 * @param rng           the context's generator (ADR 0126). It is G when the seed is not positive,
 *                      and then advances by batch steps after the draws; CUDA reads it through its
 *                      device-resident copy (graph::randomStateAcquire), so a captured draw takes
 *                      fresh values on every replay. Neither read nor advanced otherwise.
 * @param seed          a positive seed fixes G to the states (seed, seed ^ 0xdeadbeef), as
 *                      applySeedArgument seeds the random ops, so the draws depend on it alone
 */
SD_LIB_HIDDEN void tokenSampleDraw(NDArray* logits, NDArray* output, NDArray* probabilities,
                                    NDArray* uniforms, graph::RandomGenerator& rng, LongType seed,
                                    double temperature, int topK, double topP,
                                    LaunchContext* context);

// The fixed generator of tokenSampleDraw's positive seed.
SD_INLINE graph::RandomGenerator tokenSampleSeededGenerator(LongType seed) {
  return graph::RandomGenerator(seed, seed ^ 0xdeadbeef);
}

SD_INLINE bool tokenSampleIsGreedy(double temperature, int topK, double topP) {
  return temperature <= 0.0 && topK <= 0 && topP <= 0.0;
}

// The strategy tokenSamplePolicy runs for a config: AUTO selects GREEDY at temperature <= 0 or when
// nothing past the top token can be kept (topK <= 1 and topP <= 0), SAMPLE otherwise.
SD_INLINE int tokenSampleScalarStrategy(const TokenSampleConfig& config) {
  if (config.strategy != TOKEN_SAMPLE_AUTO) return config.strategy;
  return config.temperature <= 0.0 || (config.topK <= 1 && config.topP <= 0.0) ? TOKEN_SAMPLE_GREEDY
                                                                               : TOKEN_SAMPLE_SAMPLE;
}

// Whether tokenSamplePolicy reads its token history (inputIds): only the repetition, frequency and
// presence penalties of a SAMPLE do. A caller may pass no history when this is false.
SD_INLINE bool tokenSamplePolicyReadsHistory(const TokenSampleConfig& config) {
  return tokenSampleScalarStrategy(config) == TOKEN_SAMPLE_SAMPLE &&
         (config.repPenalty != 1.0 || config.freqPenalty != 0.0 || config.presPenalty != 0.0);
}

// A logit scaled by the inverse temperature. The product and the difference of tokenSampleWeight
// round on their own (never fused), so a weight recomputed in any pass or on any backend compares
// equal to itself.
template <typename AccT>
SD_HOST_DEVICE SD_INLINE AccT tokenSampleScaled(AccT logit, AccT invTemp) {
  return reproducible::multiply<AccT>(logit, invTemp);
}

// Softmax weight of a scaled logit against the row maximum of the scaled logits: 1 at the maximum
// (an infinite one included), exp(scaled - rowMax) below it, NaN for NaN. A logit at the dtype's mask sentinel
// weighs exactly 0, and so does a difference of -inf (a -inf logit, or any logit under a +inf maximum): sd_exp
// clamps its argument to [-88, 88] and would give either exp(-88), a positive weight a draw could pick.
//
// atSentinel is tokenSampleIsSentinel<T, AccT> of the RAW logit (token_sample_semantics.h): at or below
// -maskSentinelOrMax<T>, which is -inf for FLOAT/DOUBLE but the FINITE -65504 for HALF and -max for BFLOAT16, the
// value every sampler filter stage stores into a masked column. It cannot be read off the scaled value: the
// temperature moves a finite sentinel anywhere (-65504 / 1e6 is -0.07, which would weigh 0.94), and the scaled
// -inf rule above never sees it. The decision is the caller's because only the caller knows the storage type T.
template <typename AccT>
SD_HOST_DEVICE SD_INLINE AccT tokenSampleWeight(AccT scaled, AccT rowMax, bool atSentinel) {
  if (atSentinel) return static_cast<AccT>(0);
  if (scaled == rowMax) return static_cast<AccT>(1);
  const AccT difference = reproducible::subtract<AccT>(scaled, rowMax);
  if (difference < static_cast<AccT>(0) && math::sd_isinf<AccT>(difference)) return static_cast<AccT>(0);
  return math::sd_exp<AccT, AccT>(difference);
}

// Distance between consecutive elements of a per-row array: 0 for a single element, the stride of
// the one non-unit axis of a vector (of any rank), -1 when the elements span several axes.
SD_INLINE LongType tokenSampleRowStride(NDArray* perRow) {
  if (perRow->lengthOf() <= 1) return 0;
  LongType axis = -1;
  return perRow->isCommonVector(axis) ? perRow->stridesOf()[axis] : -1;
}

// Row geometry of a logits array [vocab], [batch, vocab] or [batch, seqLen, vocab]: row b starts
// at b * rowStride + rowOffset (the last position for rank 3) and steps elemStride per token.
struct TokenSampleRows {
  LongType batch = 1;
  LongType vocabSize = 0;
  LongType rowStride = 0;
  LongType elemStride = 1;
  LongType rowOffset = 0;
};

SD_INLINE TokenSampleRows tokenSampleRows(NDArray* logits) {
  TokenSampleRows rows;
  const int rank = logits->rankOf();
  const LongType* strides = logits->stridesOf();
  rows.vocabSize = logits->sizeAt(rank - 1);
  rows.elemStride = strides[rank - 1];
  if (rank > 1) {
    rows.batch = logits->sizeAt(0);
    rows.rowStride = strides[0];
  }
  if (rank == 3) rows.rowOffset = (logits->sizeAt(1) - 1) * strides[1];
  return rows;
}

// Checks the operands of tokenSampleDraw against its contract.
SD_INLINE void tokenSampleDrawCheck(NDArray* logits, NDArray* output, NDArray* probabilities, NDArray* uniforms) {
  const int rank = logits->rankOf();
  if (!DataTypeUtils::isR(logits->dataType()) || rank < 1 || rank > 3) {
    const std::string message = "tokenSampleDraw: logits must be floating of rank 1 to 3, got " +
                                DataTypeUtils::asString(logits->dataType()) + " of rank " + std::to_string(rank);
    THROW_EXCEPTION(message.c_str());
  }
  const LongType batch = rank == 1 ? 1 : logits->sizeAt(0);
  if (batch > 0 && (logits->sizeAt(rank - 1) == 0 || (rank == 3 && logits->sizeAt(1) == 0))) {
    THROW_EXCEPTION("tokenSampleDraw: logits hold no token to sample");
  }
  if (output->dataType() != DataTypeUtils::fromT<LongType>() || output->lengthOf() != batch) {
    const std::string message = "tokenSampleDraw: output must hold " + std::to_string(batch) +
                                " INT64 token ids, got " + std::to_string(output->lengthOf()) + " of " +
                                DataTypeUtils::asString(output->dataType());
    THROW_EXCEPTION(message.c_str());
  }
  for (NDArray* perRow : {probabilities, uniforms}) {
    if (perRow != nullptr && (!DataTypeUtils::isR(perRow->dataType()) || perRow->lengthOf() != batch)) {
      const std::string message = std::string("tokenSampleDraw: ") +
                                  (perRow == probabilities ? "probabilities" : "uniforms") + " must hold " +
                                  std::to_string(batch) + " floating values, got " +
                                  std::to_string(perRow->lengthOf()) + " of " +
                                  DataTypeUtils::asString(perRow->dataType());
      THROW_EXCEPTION(message.c_str());
    }
  }
}

/**
 * Extended token sampling with penalty and min-p support.
 *
 * Sampling pipeline order (documented here and enforced in token_sample.cpp / token_sample.cu;
 * the shared selection/RNG rules themselves live in token_sample_semantics.h and are the single
 * source of truth for every backend — CPU, CUDA, and Vulkan):
 *   1. Stop-token suppression (while generatedTokenOffset < minNewTokens)
 *   2. Penalties (repetition / frequency / presence) — see tokenSamplePenalize (saturating) and
 *      tokenSampleStorePenalized (store clamped to T's finite unmasked range)
 *   3. Min-p filter (log-space, exact) — see tokenSampleMinPLogThreshold / tokenSampleMinPKeeps
 *   4. Typical-p (entropy-deviation) filter — keeps ties
 *   5. XTC (exclude top choices) — stochastic, skipped when xtcProbability=0; see
 *      tokenSampleUniform(draw=XTC gate) / tokenSampleXtcFires
 *   6. Temperature scaling — multiply by tokenSampleInverseTemperature, never divide; the
 *      product saturates to the finite AccT range (tokenSampleTemperatureScale)
 *   7. Top-k truncation — exact k-th largest of tv = saturate(logit*invTemp), ties kept
 *   8. Softmax
 *   9. Top-p (nucleus) filter over the top-k survivors — mass cutoff, ties kept
 *   10. Multinomial sample (or greedy argmax under greedyTakeOther when temperature<=0) —
 *       see tokenSampleUniform(draw=multinomial target)
 *
 * Pipeline: stop-suppression → penalties → min-p → typical-p → xtc → temperature → top-k
 *           → softmax → top-p → sample
 *
 * @param logits       [batch, vocabSize] — will be modified in-place by penalties
 * @param output       [batch] INT64 — sampled token IDs
 * @param inputIds     [batch, seqLen] INT64 — prior tokens for penalty computation (nullable)
 * @param temperature  Temperature for logit scaling (<=0 = greedy)
 * @param topK         Top-K filtering (<=0 = off)
 * @param topP         Top-P nucleus filtering (<=0 or >=1 = off)
 * @param minP         Min-P adaptive filtering (<=0 = off)
 * @param repPenalty   Repetition penalty (1.0 = off)
 * @param freqPenalty  Frequency penalty (0.0 = off)
 * @param presPenalty  Presence penalty (0.0 = off)
 * @param typicalP     Typical-p entropy-deviation filter (1.0 = off)
 * @param xtcProbability XTC probability (0.0 = off)
 * @param xtcThreshold   XTC per-token probability threshold (default 0.1)
 * @param seed         RNG seed (0 = random)
 */
SD_LIB_HIDDEN void tokenSampleWithPenalties(NDArray* logits, NDArray* output,
                                             NDArray* inputIds,
                                             double temperature, int topK,
                                             double topP, double minP,
                                             double repPenalty, double freqPenalty,
                                             double presPenalty,
                                             double typicalP,
                                             double xtcProbability, double xtcThreshold,
                                             LongType seed, LaunchContext* context);

/**
 * Central policy selector for autoregressive decode.
 *
 * Output is strategy-dependent but starts with scalar token IDs in {@code output}. The current
 * implementation executes scalar GREEDY/SAMPLE by delegating to {@link tokenSample} /
 * {@link tokenSampleWithPenalties}; non-scalar policies fail fast until autoregressive_decode exposes
 * the fixed B/W substrate and policy result buffers.
 *
 * {@code compilationPolicy} is the artifact policy of the decode plan/session driving this step.
 * Backends that lower sampler kernels (Vulkan) honour it, so a precompiled-only session never
 * lowers MLIR here; CPU and CUDA run source-built kernels and ignore it.
 */
SD_LIB_HIDDEN void tokenSamplePolicy(NDArray* logits, NDArray* output,
                                     NDArray* inputIds,
                                     const TokenSampleConfig& config,
                                     TokenSampleResult* result,
                                     LaunchContext* context,
                                     const graph::GraphCompilationPolicy& compilationPolicy);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
