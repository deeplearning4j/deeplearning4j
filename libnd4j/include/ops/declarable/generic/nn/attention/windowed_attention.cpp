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

//
// @author Eclipse Deeplearning4j
//
// Windowed/Local Attention for efficient transformers
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_windowed_attention)

#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/windowed_attention.h>

namespace sd {
namespace ops {

/**
 * windowed_attention - Windowed/Local Attention
 *
 * Implements windowed attention mechanisms used in efficient transformers
 * like Longformer, BigBird, Swin Transformer, and SAM.
 *
 * Inputs:
 *   0: query [batch, seq_len, num_heads, head_dim]
 *   1: key [batch, seq_len, num_heads, head_dim]
 *   2: value [batch, seq_len, num_heads, head_dim]
 *   3: relativePositionBias [num_heads, window_size, window_size] (optional).
 *      Added to the raw (pre-softmax) score for query position q and in-window key
 *      position k via bias[h, q % window_size, k % window_size].
 *   4: attentionMask [batch, seq_len, seq_len] (optional, dense, NOT per-window).
 *      mask[b, q, k] marks key position k as masked out for query position q when
 *      isAttentionMaskMasked() (attention_mask_semantics.h) is true for that value --
 *      i.e. the value is below -1e30, or at/below this dtype's own finite
 *      attentionMaskedScore<T>() sentinel (-65504 for HALF, -3.39e+38 for BFLOAT16,
 *      -3.4028235e+38 for FLOAT/DOUBLE). A fully-masked query row still produces a
 *      finite, uniform softmax row (no NaN) on every supported dtype.
 *
 * Integer args:
 *   0: windowSize - Size of attention window
 *   1: numHeads - Number of attention heads
 *   2: shiftSize - Shift size for shifted window attention (0 for no shift)
 *
 * Float args:
 *   0: scale - Attention scale factor (0 for auto = 1/sqrt(head_dim))
 *
 * Boolean args:
 *   0: returnWeights - Whether to return attention weights
 *
 * Outputs:
 *   0: output [batch, seq_len, num_heads, head_dim]
 *   1: attentionWeights [batch, num_heads, seq_len, seq_len] (if returnWeights).
 *      Fully written: entries outside query q's window are zero, matching
 *      OP_TRAIT_FULLY_WRITING.
 */
CUSTOM_OP_IMPL(windowed_attention, 3, -1, false, 1, 3) {
    auto query = INPUT_VARIABLE(0);
    auto key = INPUT_VARIABLE(1);
    auto value = INPUT_VARIABLE(2);
    auto relativePositionBias = block.width() > 3 ? INPUT_VARIABLE(3) : nullptr;
    auto attentionMask = block.width() > 4 ? INPUT_VARIABLE(4) : nullptr;

    auto output = OUTPUT_VARIABLE(0);
    auto attentionWeights = block.outputWidth() > 1 ? OUTPUT_VARIABLE(1) : nullptr;

    // Get arguments
    auto windowSize = INT_ARG(0);
    auto numHeads = INT_ARG(1);
    auto shiftSize = INT_ARG(2);
    auto scale = T_ARG(0);
    auto returnWeights = block.numB() > 0 ? B_ARG(0) : false;

    REQUIRE_TRUE(query->rankOf() == 4, 0,
                 "windowed_attention: query must be rank 4 [batch, seq, heads, dim], got %i", query->rankOf());
    REQUIRE_TRUE(key->rankOf() == 4, 0,
                 "windowed_attention: key must be rank 4, got %i", key->rankOf());
    REQUIRE_TRUE(value->rankOf() == 4, 0,
                 "windowed_attention: value must be rank 4, got %i", value->rankOf());

    // Validate shapes match
    REQUIRE_TRUE(query->isSameShape(key), 0,
                 "windowed_attention: query and key shapes must match");
    REQUIRE_TRUE(query->isSameShape(value), 0,
                 "windowed_attention: query and value shapes must match");

    // The helpers split the (batch, head) work with numHeads (idx / numHeads, idx % numHeads) and take
    // the window geometry from windowSize (halfWindow, q % windowSize): a head count that is not the
    // query's head extent leaves heads of the FULLY_WRITING output unwritten or reads past the operands,
    // and a non-positive window size divides by zero / sizes the score scratch negatively.
    REQUIRE_TRUE(numHeads > 0 && numHeads == query->sizeAt(2), 0,
                 "windowed_attention: numHeads (%i) must be positive and equal the query head extent (%lld)",
                 static_cast<int>(numHeads), query->sizeAt(2));
    REQUIRE_TRUE(windowSize > 0, 0, "windowed_attention: windowSize must be positive, got %i",
                 static_cast<int>(windowSize));

    // Handle empty optional inputs
    if (relativePositionBias != nullptr && relativePositionBias->isEmpty()) {
        relativePositionBias = nullptr;
    }
    if (attentionMask != nullptr && attentionMask->isEmpty()) {
        attentionMask = nullptr;
    }

    const auto batchSize = query->sizeAt(0);
    const auto seqLen = query->sizeAt(1);

    // The helper reads relativePositionBias as a dense [numHeads, windowSize, windowSize] array
    // and attentionMask as a dense [batchSize, seqLen, seqLen] array (see the doc comment above,
    // the matching doc in headers/nn.h and attention_mask_semantics.h). Validate the shape the
    // helper actually reads.
    if (relativePositionBias != nullptr) {
        REQUIRE_TRUE(relativePositionBias->rankOf() == 3, 0,
                     "windowed_attention: relativePositionBias must be rank 3 "
                     "[numHeads, windowSize, windowSize], got rank %i",
                     relativePositionBias->rankOf());
        REQUIRE_TRUE(relativePositionBias->sizeAt(0) == numHeads &&
                     relativePositionBias->sizeAt(1) == windowSize &&
                     relativePositionBias->sizeAt(2) == windowSize, 0,
                     "windowed_attention: relativePositionBias must have shape "
                     "[numHeads=%i, windowSize=%i, windowSize=%i], got [%lld, %lld, %lld]",
                     numHeads, windowSize, windowSize,
                     relativePositionBias->sizeAt(0), relativePositionBias->sizeAt(1),
                     relativePositionBias->sizeAt(2));
    }
    if (attentionMask != nullptr) {
        REQUIRE_TRUE(attentionMask->rankOf() == 3, 0,
                     "windowed_attention: attentionMask must be rank 3 "
                     "[batch, seq_len, seq_len], got rank %i", attentionMask->rankOf());
        REQUIRE_TRUE(attentionMask->sizeAt(0) == batchSize &&
                     attentionMask->sizeAt(1) == seqLen &&
                     attentionMask->sizeAt(2) == seqLen, 0,
                     "windowed_attention: attentionMask must have shape "
                     "[batch=%lld, seq_len=%lld, seq_len=%lld], got [%lld, %lld, %lld]",
                     batchSize, seqLen, seqLen,
                     attentionMask->sizeAt(0), attentionMask->sizeAt(1), attentionMask->sizeAt(2));
    }

    // Use helper for CPU/GPU implementation
    helpers::windowedAttention(block.launchContext(),
                                query, key, value, relativePositionBias, attentionMask,
                                output, attentionWeights,
                                windowSize, numHeads, shiftSize, scale, returnWeights);

    return sd::Status::OK;
}

DECLARE_TYPES(windowed_attention) {
    getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()
        ->setAllowedInputTypes({ALL_FLOATS})
        ->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(windowed_attention) {
    auto queryShape = inputShape->at(0);
    auto inputType = sd::ArrayOptions::dataType(queryShape);

    auto batchSize = shape::sizeAt(queryShape, static_cast<sd::LongType>(0));
    auto seqLen = shape::sizeAt(queryShape, static_cast<sd::LongType>(1));
    auto numHeads = shape::sizeAt(queryShape, static_cast<sd::LongType>(2));
    auto headDim = shape::sizeAt(queryShape, static_cast<sd::LongType>(3));

    auto returnWeights = block.numB() > 0 ? B_ARG(0) : false;

    // Output: same shape as query [batch, seq, heads, dim]
    std::vector<sd::LongType> outputShape = {batchSize, seqLen, numHeads, headDim};
    auto outputShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(inputType, 'c', outputShape);

    if (returnWeights) {
        // Attention weights: [batch, num_heads, seq_len, seq_len]
        std::vector<sd::LongType> weightsShape = {batchSize, numHeads, seqLen, seqLen};
        auto weightsShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(inputType, 'c', weightsShape);
        return SHAPELIST(outputShapeInfo, weightsShapeInfo);
    }

    return SHAPELIST(outputShapeInfo);
}

}  // namespace ops
}  // namespace sd

#endif
