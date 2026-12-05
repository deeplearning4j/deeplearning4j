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
#if NOT_EXCLUDED(OP_top_k_renorm)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/top_k_renorm.h>

#include <vector>

namespace sd {
namespace ops {

/**
 * Top-K filtering with renormalization.
 *
 * Keeps only the top-K highest-probability tokens, zeros the rest,
 * then renormalizes so the kept probabilities sum to 1. Every token tied with
 * the K-th probability is kept (so more than K can survive), on CPU and CUDA.
 * A -inf logit has probability exactly 0.
 *
 * A row WITHOUT A CANDIDATE - every column at or below the dtype's mask sentinel (-inf for FLOAT/DOUBLE, the finite
 * -65504 for HALF, -max for BFLOAT16) - renormalizes to NaN in every column, for every dtype, on CPU and CUDA
 * (ADR-0182, "Renormalization of an all-masked row"). A NaN logit is no sentinel: it propagates through the softmax,
 * so a row holding one is NaN.
 *
 * Inputs:
 *   0: logits [batch, vocabSize] or [vocabSize] — input logits (pre-softmax)
 *
 * Output:
 *   0: renormalized probabilities (same shape as input)
 *
 * Int args:
 *   0: k — number of top tokens to keep
 */
CUSTOM_OP_IMPL(top_k_renorm, 1, 1, false, 0, 1) {
    auto logits = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    auto logitsRank = logits->rankOf();
    REQUIRE_TRUE(logitsRank == 1 || logitsRank == 2, 0,
                 "top_k_renorm: logits must be rank 1 or 2, got %lld",
                 (long long)logitsRank);

    int k = INT_ARG(0);
    REQUIRE_TRUE(k > 0, 0, "top_k_renorm: k must be positive, got %d", k);
    // The helpers write one probability per logit: an output of another shape would be written out of bounds.
    REQUIRE_TRUE(output->isSameShape(logits), 0, "top_k_renorm: output must have the shape of the logits");

    // The helpers write the output at the logits' floating type; an output of another floating type (the descriptor
    // admits any) receives the result from a temporary of that type.
    NDArray* target = output;
    NDArray* converted = nullptr;
    if (output->dataType() != logits->dataType()) {
        std::vector<sd::LongType> shapeVector(logitsRank);
        for (int d = 0; d < logitsRank; d++) shapeVector[d] = logits->sizeAt(d);
        converted = new NDArray('c', shapeVector, logits->dataType(), block.launchContext());
        target = converted;
    }

    helpers::topKRenorm(block.launchContext(), logits, target, k);

    if (converted != nullptr) {
        output->assign(converted);
        // Read by the assign (and written by the helper) asynchronously on the op's stream: retire it on that stream
        // instead of returning its storage to the pool with a plain delete.
        MmulHelper::deleteTemporary(converted);
    }

    return sd::Status::OK;
}

DECLARE_TYPES(top_k_renorm) {
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(top_k_renorm) {
    auto inShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inShape)->primary());
}

}  // namespace ops
}  // namespace sd

#endif

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_top_p_renorm)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/top_k_renorm.h>

namespace sd {
namespace ops {

/**
 * Top-P (nucleus) filtering with renormalization.
 *
 * Sorts tokens by descending probability, accumulates until cumulative
 * probability >= p, zeros the rest, then renormalizes. Every token tied with
 * the boundary token (the one at which the cumulative probability reaches p)
 * is kept, on CPU and CUDA, whatever order equal probabilities sort in.
 *
 * A row WITHOUT A CANDIDATE - every column at or below the dtype's mask sentinel (-inf for FLOAT/DOUBLE, the finite
 * -65504 for HALF, -max for BFLOAT16) - renormalizes to NaN in every column, for every dtype, on CPU and CUDA
 * (ADR-0182, "Renormalization of an all-masked row"). A NaN logit is no sentinel: it propagates through the softmax,
 * so a row holding one is NaN.
 *
 * Inputs:
 *   0: logits [batch, vocabSize] or [vocabSize] — input logits (pre-softmax)
 *
 * Output:
 *   0: renormalized probabilities (same shape as input)
 *
 * Float args:
 *   0: p — cumulative probability threshold (0.0-1.0)
 */
CUSTOM_OP_IMPL(top_p_renorm, 1, 1, false, 1, 0) {
    auto logits = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    auto logitsRank = logits->rankOf();
    REQUIRE_TRUE(logitsRank == 1 || logitsRank == 2, 0,
                 "top_p_renorm: logits must be rank 1 or 2, got %lld",
                 (long long)logitsRank);

    double p = T_ARG(0);
    REQUIRE_TRUE(p > 0.0 && p <= 1.0, 0,
                 "top_p_renorm: p must be in (0.0, 1.0], got %f", p);
    // The helpers write one probability per logit: an output of another shape would be written out of bounds.
    REQUIRE_TRUE(output->isSameShape(logits), 0, "top_p_renorm: output must have the shape of the logits");

    // The helpers write the output at the logits' floating type; an output of another floating type (the descriptor
    // admits any) receives the result from a temporary of that type.
    NDArray* target = output;
    NDArray* converted = nullptr;
    if (output->dataType() != logits->dataType()) {
        std::vector<sd::LongType> shapeVector(logitsRank);
        for (int d = 0; d < logitsRank; d++) shapeVector[d] = logits->sizeAt(d);
        converted = new NDArray('c', shapeVector, logits->dataType(), block.launchContext());
        target = converted;
    }

    helpers::topPRenorm(block.launchContext(), logits, target, p);

    if (converted != nullptr) {
        output->assign(converted);
        // Read by the assign (and written by the helper) asynchronously on the op's stream: retire it on that stream
        // instead of returning its storage to the pool with a plain delete.
        MmulHelper::deleteTemporary(converted);
    }

    return sd::Status::OK;
}

DECLARE_TYPES(top_p_renorm) {
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(top_p_renorm) {
    auto inShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inShape)->primary());
}

}  // namespace ops
}  // namespace sd

#endif
