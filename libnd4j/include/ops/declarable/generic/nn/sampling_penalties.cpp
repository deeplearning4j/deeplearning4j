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

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_sampling_penalties)

#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/sampling_penalties.h>
#include <ops/declarable/helpers/token_sample.h>

namespace sd {
namespace ops {

/**
 * Stage 1 of the sampling pipeline for the filter ops below: parses the optional decode-policy
 * IArg tail after the op's own {@code baseIArgs} (helpers::parseTokenSamplePolicyTail) and, while
 * its gate is open, masks the stop ids of {@code output} (already holding the op input) to the
 * dtype sentinel BEFORE the op's own stage reads them - tokenSamplePolicy's order. The input is
 * never written (unless the op runs in place, output == input).
 */
static void suppressStopTokensFromTail(sd::graph::Context& block, NDArray* output, size_t baseIArgs,
                                       const char* opName) {
    helpers::TokenSamplePolicyTail tail;
    const char* error = "";
    const bool wellFormed = helpers::parseTokenSamplePolicyTail(*block.getIArguments(), baseIArgs, tail, &error);
    REQUIRE_TRUE(wellFormed, 0, "%s: %s", opName, error);
    if (tail.suppresses()) {
        helpers::suppressStopTokens(output, tail.suppressionConfig(), block.launchContext());
    }
}

/**
 * Stage 1 (token mask) plus the input copy of the filter ops: with the optional INT32 token
 * allow-bitmask input (helpers::resolveTokenSampleMask) the output receives the logits with every
 * cleared column of the last sequence position set to the dtype sentinel in ONE fused pass
 * (helpers::applyTokenSampleMask); without it the output is a plain copy. In place
 * (output == logits) only the cleared columns are written.
 */
static void copyLogitsWithTokenMask(NDArray* logits, NDArray* tokenMask, NDArray* output,
                                    sd::graph::Context& block, const char* opName) {
    if (tokenMask == nullptr) {
        if (logits != output) output->assign(logits);
        return;
    }
    sd::LongType rows = 1;
    sd::LongType vocab = 0;
    helpers::tokenSampleRowsAndVocab(logits, rows, vocab);
    helpers::TokenSampleMaskLayout layout;
    const char* error = "";
    const bool wellFormed = helpers::resolveTokenSampleMask(tokenMask, rows, vocab, layout, &error);
    REQUIRE_TRUE(wellFormed, 0, "%s: %s", opName, error);
    helpers::applyTokenSampleMask(logits, output, tokenMask, block.launchContext());
}

/**
 * Apply repetition/frequency/presence penalties and min-P filtering to logits.
 *
 * Inputs:
 *   0: logits   [batch, seqLen, vocabSize], [batch, vocabSize], or [vocabSize] — modified in output
 *   1: inputIds [batch, seqLen], [seqLen], or scalar INT64 — prior tokens for penalty computation
 *   2: tokenMask (optional) INT32 [ceil(V/32)] or [rows, ceil(V/32)] packed allow-bits
 *      (helpers::resolveTokenSampleMask) — cleared columns are set to -maskSentinelOrMax<T> in the output
 *      before every other stage. typical_p_filter and xtc_filter take it as input 1.
 *
 * Output:
 *   0: penalized logits (same shape and type as input 0)
 *
 * Float args:
 *   0: repetitionPenalty (1.0 = off)
 *   1: frequencyPenalty (0.0 = off)
 *   2: presencePenalty (0.0 = off)
 *   3: minP (0.0 = off)
 *
 * Int args (optional): the decode-policy tail [minNewTokens, generatedOffset, stopCount,
 *   stopIds...] (helpers::parseTokenSamplePolicyTail). While generatedOffset < minNewTokens the
 *   stop ids are masked to -maskSentinelOrMax<T> in the output before the penalties - pipeline stage 1.
 *   typical_p_filter takes the same tail after no IArgs, xtc_filter after its seed.
 */
CUSTOM_OP_IMPL(sampling_penalties, 2, 1, false, 0, 0) {
    auto logits = INPUT_VARIABLE(0);
    auto inputIds = INPUT_VARIABLE(1);
    auto tokenMask = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
    auto output = OUTPUT_VARIABLE(0);

    auto logitsRank = logits->rankOf();
    REQUIRE_TRUE(logitsRank >= 1 && logitsRank <= 3, 0,
                 "sampling_penalties: logits must be rank 1, 2, or 3, got %lld",
                 (long long)logitsRank);

    auto idsRank = inputIds->rankOf();
    REQUIRE_TRUE(idsRank == 0 || idsRank == 1 || idsRank == 2, 0,
                 "sampling_penalties: inputIds must be scalar, rank 1, or rank 2, got %lld",
                 (long long)idsRank);
    // A rank-2 history is one row per logits row, or one row every logits row shares.
    const sd::LongType logitsRows = logitsRank == 1 ? 1 : logits->sizeAt(0);
    REQUIRE_TRUE(idsRank != 2 || inputIds->sizeAt(0) == 1 || inputIds->sizeAt(0) == logitsRows, 0,
                 "sampling_penalties: rank-2 inputIds must have 1 or %lld rows, got %lld",
                 (long long)logitsRows, (long long)inputIds->sizeAt(0));

    double repPenalty = block.getTArguments()->size() > 0 ? T_ARG(0) : 1.0;
    double freqPenalty = block.getTArguments()->size() > 1 ? T_ARG(1) : 0.0;
    double presPenalty = block.getTArguments()->size() > 2 ? T_ARG(2) : 0.0;
    double minP = block.getTArguments()->size() > 3 ? T_ARG(3) : 0.0;

    // Copy logits to output (fused with the optional token mask, input 2) unless in place.
    copyLogitsWithTokenMask(logits, tokenMask, output, block, "sampling_penalties");

    // Stop-token suppression (optional IArg tail; this op has no IArgs of its own) runs first,
    // so the penalties skip the masked stop columns and min-p's row max never sees them.
    suppressStopTokensFromTail(block, output, 0, "sampling_penalties");

    // Apply penalties
    if (repPenalty != 1.0 || freqPenalty != 0.0 || presPenalty != 0.0) {
        helpers::applyLogitPenalties(output, inputIds, repPenalty, freqPenalty, presPenalty,
                                     block.launchContext());
    }

    // Apply min-P filtering
    if (minP > 0.0) {
        helpers::applyMinPFilter(output, minP, block.launchContext());
    }

    return sd::Status::OK;
}

DECLARE_TYPES(sampling_penalties) {
  // A row program (history counts, row max), not elementwise: the token-filter
  // KernelSpec row (TokenFilterContract) is DATA_MOVEMENT like token_sample's.
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setShapeValueInputs({});
    getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS});
    getOpDescriptor()->setAllowedInputTypes(1, {INT64, INT32});
    getOpDescriptor()->setAllowedInputTypes(2, {INT32});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(sampling_penalties) {
    auto inShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inShape)->primary());
}

/**
 * typical_p_filter - Typical-p (entropy-deviation) logit filter. Masks tokens whose
 * information content -log(p) deviates most from the distribution entropy, keeping the
 * tokens with smallest deviation until their cumulative mass >= typicalP. Modifies logits
 * in place (masked positions set to -inf). typicalP in (0,1) enables; 1.0 = no-op.
 * Float args: 0: typicalP (1.0 = off)
 */
CUSTOM_OP_IMPL(typical_p_filter, 1, 1, false, 1, 0) {
    auto logits = INPUT_VARIABLE(0);
    auto tokenMask = block.width() > 1 ? INPUT_VARIABLE(1) : nullptr;
    auto output = OUTPUT_VARIABLE(0);

    auto logitsRank = logits->rankOf();
    // Rank 3 [batch, seqLen, vocab] filters the last sequence position (positions 0..S-2 pass
    // through), the same contract as sampling_penalties and every backend helper.
    REQUIRE_TRUE(logitsRank >= 1 && logitsRank <= 3, 0,
                 "typical_p_filter: logits must be rank 1, 2, or 3, got %lld", (long long)logitsRank);

    double typicalP = block.getTArguments()->size() > 0 ? T_ARG(0) : 1.0;

    copyLogitsWithTokenMask(logits, tokenMask, output, block, "typical_p_filter");
    suppressStopTokensFromTail(block, output, 0, "typical_p_filter");

    if (typicalP > 0.0 && typicalP < 1.0) {
        helpers::applyTypicalPFilter(output, typicalP, block.launchContext());
    }
    return sd::Status::OK;
}

DECLARE_TYPES(typical_p_filter) {
    getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setShapeValueInputs({});
    getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS});
    getOpDescriptor()->setAllowedInputTypes(1, {INT32});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(typical_p_filter) {
    auto inShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inShape)->primary());
}

/**
 * xtc_filter - Exclude Top Choices (XTC) logit filter. With probability xtcProbability,
 * among tokens whose softmax probability >= xtcThreshold, mask all EXCEPT the
 * lowest-probability surviving one; otherwise leave logits unchanged. Stochastic (seeded).
 * Float args: 0: xtcProbability (0.0 = off), 1: xtcThreshold (must be < 0.5)
 * Int args:   0: seed
 */
CUSTOM_OP_IMPL(xtc_filter, 1, 1, false, 2, 1) {
    auto logits = INPUT_VARIABLE(0);
    auto tokenMask = block.width() > 1 ? INPUT_VARIABLE(1) : nullptr;
    auto output = OUTPUT_VARIABLE(0);

    auto logitsRank = logits->rankOf();
    // Rank 3 [batch, seqLen, vocab] filters the last sequence position (positions 0..S-2 pass
    // through), the same contract as sampling_penalties and every backend helper.
    REQUIRE_TRUE(logitsRank >= 1 && logitsRank <= 3, 0,
                 "xtc_filter: logits must be rank 1, 2, or 3, got %lld", (long long)logitsRank);

    double xtcProbability = block.getTArguments()->size() > 0 ? T_ARG(0) : 0.0;
    double xtcThreshold   = block.getTArguments()->size() > 1 ? T_ARG(1) : 0.1;
    sd::LongType seed     = block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;

    // No threshold rejection: xtcThreshold >= 0.5 is a graceful no-op (at most one token can
    // have p >= 0.5, so fewer than two qualify and the kernel leaves logits unchanged).

    copyLogitsWithTokenMask(logits, tokenMask, output, block, "xtc_filter");
    suppressStopTokensFromTail(block, output, 1, "xtc_filter");

    if (xtcProbability > 0.0) {
        // A seed <= 0 draws its root from the context's generator and advances it (ADR 0126).
        helpers::applyXtcFilter(output, xtcProbability, xtcThreshold, seed, block.randomGenerator(),
                                block.launchContext());
    }
    return sd::Status::OK;
}

DECLARE_TYPES(xtc_filter) {
    // STATEFUL: an unseeded gate draw consumes the context generator (ADR 0126), only when
    // xtcProbability (T-argument 0) is > 0.
    getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_FULLY_WRITING |
                                 OP_TRAIT_STATEFUL);
    getOpDescriptor()->setShapeValueInputs({});
    getOpDescriptor()->setRandomStateArgumentGate(0, -1);
    getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS});
    getOpDescriptor()->setAllowedInputTypes(1, {INT32});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(xtc_filter) {
    auto inShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inShape)->primary());
}

}  // namespace ops
}  // namespace sd

#endif
