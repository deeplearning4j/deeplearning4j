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
// moe_weighted_sum — fused top-K expert accumulation without holding [T,topK,D] downstream.
//
// Two layouts are supported (iArg 0 selects the mode):
//
//  Mode 0 — Dense:   expertOutputs [T, topK, D],  weights [T, topK]
//  Mode 1 — Flat:    expertOutputs [totalRows, D], weights [T, topK],
//                    rowIndex [totalRows, 2] INT32/INT64 = {token_idx, k_idx}
//
// The flat layout composes directly with segment_gemm, whose output is
// [totalTokens, outDim] sorted by expert index (see segment_gemm_ops.cpp).
// To use it: run segment_gemm, build rowIndex mapping each output row back
// to (token, k) slot, then call moe_weighted_sum with mode=1.
//
// A flat-layout row whose {token_idx, k_idx} lies outside [0, T) x [0, topK) (negative padding, or a
// corrupt route table) contributes nothing: it reads no weight and writes no output row. CPU and CUDA
// agree on this (the accumulate-by-index contract of ADR 0128, as in gather_bp / csr_edge_gather_bp).
//
// Output: [T, D] of the expertOutputs element type. Every product and sum is accumulated in the
// accumulation type of that element type (double for DOUBLE, float for FLOAT32/HALF/BFLOAT16) and
// cast to the element type once, at the store. The weights may be stored at any floating type; they
// are read at their own type and widened to the accumulation type.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_moe_weighted_sum)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/moe_weighted_sum.h>

#include <vector>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(moe_weighted_sum, 2, 1, false, 0, 1) {
    REQUIRE_TRUE(block.numI() >= 1, 0,
        "moe_weighted_sum: iArg 0 (layout mode: 0 = dense, 1 = flat) is required");

    // iArg[0]: layout mode — 0 = dense [T,topK,D], 1 = flat [totalRows,D]
    const int mode = INT_ARG(0);
    REQUIRE_TRUE(mode == 0 || mode == 1, 0,
        "moe_weighted_sum: mode (iArg 0) must be 0 (dense) or 1 (flat), got %i", mode);

    auto expertOutputs = INPUT_VARIABLE(0);
    auto weights       = INPUT_VARIABLE(1);
    auto output        = OUTPUT_VARIABLE(0);

    NDArray* rowIndex = nullptr;
    sd::LongType numTokens = 0;   // T
    sd::LongType hiddenDim = 0;   // D

    if (mode == 0) {
        // Dense: expertOutputs [T, topK, D], weights [T, topK]
        REQUIRE_TRUE(expertOutputs->rankOf() == 3, 0,
            "moe_weighted_sum (dense): expertOutputs must be rank 3 [T, topK, D], got %i",
            expertOutputs->rankOf());
        REQUIRE_TRUE(weights->rankOf() == 2, 0,
            "moe_weighted_sum (dense): weights must be rank 2 [T, topK], got %i",
            weights->rankOf());
        REQUIRE_TRUE(expertOutputs->sizeAt(0) == weights->sizeAt(0), 0,
            "moe_weighted_sum (dense): T mismatch: expertOutputs T=%lld, weights T=%lld",
            (long long)expertOutputs->sizeAt(0), (long long)weights->sizeAt(0));
        REQUIRE_TRUE(expertOutputs->sizeAt(1) == weights->sizeAt(1), 0,
            "moe_weighted_sum (dense): topK mismatch: expertOutputs topK=%lld, weights topK=%lld",
            (long long)expertOutputs->sizeAt(1), (long long)weights->sizeAt(1));

        numTokens = expertOutputs->sizeAt(0);
        hiddenDim = expertOutputs->sizeAt(2);
    } else {
        // Flat: expertOutputs [totalRows, D], weights [T, topK], rowIndex [totalRows, 2]
        REQUIRE_TRUE(block.width() >= 3, 0,
            "moe_weighted_sum (flat, mode=1): requires 3 inputs: expertOutputs, weights, rowIndex");

        rowIndex = INPUT_VARIABLE(2);

        REQUIRE_TRUE(expertOutputs->rankOf() == 2, 0,
            "moe_weighted_sum (flat): expertOutputs must be rank 2 [totalRows, D], got %i",
            expertOutputs->rankOf());
        REQUIRE_TRUE(weights->rankOf() == 2, 0,
            "moe_weighted_sum (flat): weights must be rank 2 [T, topK], got %i",
            weights->rankOf());
        REQUIRE_TRUE(rowIndex->rankOf() == 2 && rowIndex->sizeAt(1) == 2, 0,
            "moe_weighted_sum (flat): rowIndex must be rank 2 with shape [totalRows, 2], got rank=%i sizeAt(1)=%lld",
            rowIndex->rankOf(), (long long)rowIndex->sizeAt(1));
        REQUIRE_TRUE(expertOutputs->sizeAt(0) == rowIndex->sizeAt(0), 0,
            "moe_weighted_sum (flat): totalRows mismatch: expertOutputs=%lld, rowIndex=%lld",
            (long long)expertOutputs->sizeAt(0), (long long)rowIndex->sizeAt(0));

        numTokens = weights->sizeAt(0);
        hiddenDim = expertOutputs->sizeAt(1);
    }

    // The helpers address the output as [T, D] at the expertOutputs element type: a caller-supplied output of
    // another shape would be written out of bounds.
    REQUIRE_TRUE(output->rankOf() == 2 && output->sizeAt(0) == numTokens && output->sizeAt(1) == hiddenDim, 0,
        "moe_weighted_sum: output must be [T=%lld, D=%lld], got rank %i",
        (long long)numTokens, (long long)hiddenDim, (int)output->rankOf());

    // An output of another floating type (the descriptor admits any) receives the result from a temporary of the
    // expertOutputs element type, which is the type the helpers write.
    NDArray* target = output;
    NDArray* converted = nullptr;
    if (output->dataType() != expertOutputs->dataType()) {
        std::vector<sd::LongType> shapeVector = {numTokens, hiddenDim};
        converted = new NDArray('c', shapeVector, expertOutputs->dataType(), output->getContext());
        target = converted;
    }

    if (mode == 0) {
        helpers::moeWeightedSumDense(block.launchContext(), expertOutputs, weights, target);
    } else {
        helpers::moeWeightedSumFlat(block.launchContext(), expertOutputs, weights, rowIndex, target);
    }

    if (converted != nullptr) {
        output->assign(converted);
        // The staged result is read by the assign (and was written by the helper) asynchronously on the op's stream:
        // retire it on that stream instead of returning its storage to the pool with a plain delete.
        MmulHelper::deleteTemporary(converted);
    }

    return sd::Status::OK;
}

DECLARE_TYPES(moe_weighted_sum) {
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_FLOATS})
        ->setAllowedInputTypes(2, {INT32, INT64})  // rowIndex (flat mode)
        ->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(moe_weighted_sum) {
    REQUIRE_TRUE(block.numI() >= 1, 0,
        "moe_weighted_sum: iArg 0 (layout mode: 0 = dense, 1 = flat) is required");

    const int mode = INT_ARG(0);
    REQUIRE_TRUE(mode == 0 || mode == 1, 0,
        "moe_weighted_sum: mode (iArg 0) must be 0 (dense) or 1 (flat), got %i", mode);

    auto eoShape  = inputShape->at(0);   // expert outputs
    auto wShape   = inputShape->at(1);   // weights

    // The dimensions read below exist only for the documented ranks; the op body repeats these checks.
    const int eoRank = static_cast<int>(shape::rank(eoShape));
    const int wRank  = static_cast<int>(shape::rank(wShape));
    REQUIRE_TRUE(wRank == 2, 0,
        "moe_weighted_sum: weights must be rank 2 [T, topK], got %i", wRank);

    // Output: [T, D]
    sd::LongType T, D;

    if (mode == 0) {
        // Dense: expertOutputs [T, topK, D]
        REQUIRE_TRUE(eoRank == 3, 0,
            "moe_weighted_sum (dense): expertOutputs must be rank 3 [T, topK, D], got %i", eoRank);
        T = shape::sizeAt(eoShape, static_cast<sd::LongType>(0));
        D = shape::sizeAt(eoShape, static_cast<sd::LongType>(2));
    } else {
        // Flat: expertOutputs [totalRows, D], weights [T, topK]
        REQUIRE_TRUE(eoRank == 2, 0,
            "moe_weighted_sum (flat): expertOutputs must be rank 2 [totalRows, D], got %i", eoRank);
        T = shape::sizeAt(wShape, static_cast<sd::LongType>(0));
        D = shape::sizeAt(eoShape, static_cast<sd::LongType>(1));
    }

    auto outType = sd::ArrayOptions::dataType(eoShape);
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outType, 'c', {T, D}));
}

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_moe_weighted_sum)
