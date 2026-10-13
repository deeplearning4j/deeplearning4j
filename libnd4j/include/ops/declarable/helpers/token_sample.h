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
#include <array/NDArray.h>
#include <graph/GraphBackend.h>

#include <limits>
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

SD_LIB_HIDDEN void tokenSample(NDArray* logits, NDArray* output,
                                double temperature, int topK, double topP,
                                LongType seed, LaunchContext* context);

/**
 * Stop-token suppression, pipeline stage 1 (see tokenSampleWithPenalties): while
 * {@code config.generatedTokenOffset < config.minNewTokens} (and minNewTokens > 0 and stop ids are
 * configured) every stop id in [0, vocabSize) of every row (the LAST sequence position of rank-3
 * logits) is overwritten IN PLACE with the dtype mask sentinel -infOrMax<T> (-inf for FLOAT/DOUBLE,
 * -max for HALF/BFLOAT16); ids outside [0, vocabSize) are skipped. A no-op when the gate is closed.
 * This is exactly the step tokenSamplePolicy runs before every strategy; the generic sampler ops
 * run it on their OUTPUT (or a working copy), never on their input.
 */
SD_LIB_HIDDEN void suppressStopTokens(NDArray* logits, const TokenSampleConfig& config,
                                      LaunchContext* context);

/**
 * The optional decode-policy IArg tail every sampler op (sampling_penalties, typical_p_filter,
 * xtc_filter, token_sample) accepts after its own {@code baseIArgs} IArgs:
 * {@code [minNewTokens, generatedOffset, stopCount, stopId_0 .. stopId_{stopCount-1}]} - the same
 * layout the Vulkan recorder admits (VulkanSegmentRecorder.cpp vulkanTokenSamplerPolicyTailValid)
 * and tokenSamplePolicy attaches to the first op of its chain.
 */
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
    if (words < 3) {
        *error = "decode-policy tail needs [minNewTokens, generatedOffset, stopCount, stopIds...]";
        return false;
    }
    const LongType minNewTokens = iArgs[baseIArgs];
    const LongType generatedOffset = iArgs[baseIArgs + 1];
    const LongType stopCount = iArgs[baseIArgs + 2];
    if (minNewTokens < 0 || generatedOffset < 0 || stopCount < 0
        || minNewTokens > std::numeric_limits<int>::max()
        || generatedOffset > std::numeric_limits<int>::max()) {
        *error = "decode-policy tail minNewTokens / generatedOffset / stopCount must be non-negative ints";
        return false;
    }
    if (static_cast<size_t>(stopCount) != words - 3) {
        *error = "decode-policy tail stopCount must match the number of trailing stop ids";
        return false;
    }
    tail.present = true;
    tail.minNewTokens = static_cast<int>(minNewTokens);
    tail.generatedTokenOffset = static_cast<int>(generatedOffset);
    tail.stopTokenIds.reserve(static_cast<size_t>(stopCount));
    for (size_t i = 0; i < static_cast<size_t>(stopCount); i++) {
        const LongType id = iArgs[baseIArgs + 3 + i];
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
 * dtype sentinel -infOrMax<T> (token_sample_semantics.h tokenSampleMaskAllows /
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
 * Stage-1 token mask for the filter ops: writes {@code target} = {@code source} with every column
 * whose {@code mask} bit is clear (last sequence position) set to the dtype sentinel. Fused copy +
 * mask in ONE pass / launch; {@code source == target} masks in place (only cleared columns are
 * written). source and target must have the same shape and dtype.
 */
SD_LIB_HIDDEN void applyTokenSampleMask(NDArray* source, NDArray* target, NDArray* mask,
                                        LaunchContext* context);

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
