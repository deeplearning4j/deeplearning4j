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
#if NOT_EXCLUDED(OP_segment_gemm)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/segment_gemm.h>

#include <vector>

namespace sd {
namespace ops {

/**
 * Segmented GEMM — variable-length batched matrix multiply for MoE dispatch.
 *
 * Inputs:
 *   0: input          [totalTokens, inDim] — concatenated token embeddings
 *   1: weights        [numExperts, inDim, outDim] — per-expert weight matrices
 *   2: segmentOffsets [numExperts] INT64/INT32 — start index of each expert's tokens
 *   3: segmentSizes   [numExperts] INT64/INT32 — token count for each expert
 *
 * Output:
 *   0: output [totalTokens, outDim]
 *
 * Segment e is the token range [segmentOffsets[e], segmentOffsets[e] + segmentSizes[e]) clipped to
 * [0, totalTokens); its rows are input[range] @ weights[e]. A token belongs to the first expert whose
 * segment holds it, so overlapping segments never write one row twice, and a segment reaching outside
 * the token range touches no row outside it. A token no segment holds gets a zero row: every output
 * element is written. CPU and CUDA agree on this for every segment table.
 *
 * The weights are converted to the input's floating type when they differ (the product is accumulated in
 * double for DOUBLE and in float otherwise, and rounded to the input type once, at the store).
 */
CUSTOM_OP_IMPL(segment_gemm, 4, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto weights = INPUT_VARIABLE(1);
    auto segmentOffsets = INPUT_VARIABLE(2);
    auto segmentSizes = INPUT_VARIABLE(3);
    auto output = OUTPUT_VARIABLE(0);

    REQUIRE_TRUE(input->rankOf() == 2, 0,
                 "segment_gemm: input must be rank 2 [totalTokens, inDim], got %lld",
                 (long long)input->rankOf());
    REQUIRE_TRUE(weights->rankOf() == 3, 0,
                 "segment_gemm: weights must be rank 3 [numExperts, inDim, outDim], got %lld",
                 (long long)weights->rankOf());
    REQUIRE_TRUE(segmentOffsets->rankOf() == 1, 0,
                 "segment_gemm: segmentOffsets must be rank 1, got %lld",
                 (long long)segmentOffsets->rankOf());
    REQUIRE_TRUE(segmentSizes->rankOf() == 1, 0,
                 "segment_gemm: segmentSizes must be rank 1, got %lld",
                 (long long)segmentSizes->rankOf());

    const sd::LongType totalTokens = input->sizeAt(0);
    const sd::LongType inDim = input->sizeAt(1);
    const sd::LongType numExperts = weights->sizeAt(0);
    const sd::LongType outDim = weights->sizeAt(2);

    // The helpers walk inDim of the weights along each input row and one table entry per expert: a mismatch would
    // read past the end of the input row or of a segment table.
    REQUIRE_TRUE(weights->sizeAt(1) == inDim, 0,
                 "segment_gemm: weights inDim (%lld) must equal input inDim (%lld)",
                 (long long)weights->sizeAt(1), (long long)inDim);
    REQUIRE_TRUE(segmentOffsets->lengthOf() == numExperts, 0,
                 "segment_gemm: segmentOffsets must hold numExperts=%lld entries, got %lld",
                 (long long)numExperts, (long long)segmentOffsets->lengthOf());
    REQUIRE_TRUE(segmentSizes->lengthOf() == numExperts, 0,
                 "segment_gemm: segmentSizes must hold numExperts=%lld entries, got %lld",
                 (long long)numExperts, (long long)segmentSizes->lengthOf());
    REQUIRE_TRUE(output->rankOf() == 2 && output->sizeAt(0) == totalTokens && output->sizeAt(1) == outDim, 0,
                 "segment_gemm: output must be [totalTokens=%lld, outDim=%lld], got rank %i",
                 (long long)totalTokens, (long long)outDim, (int)output->rankOf());

    // The helpers address weights and output as raw elements of the input's floating type and the segment tables
    // as INT64: operands of another admitted type are converted first, and an output of another type receives the
    // result from a temporary of the input type.
    const sd::DataType computeType = input->dataType();
    std::vector<NDArray*> owned;
    auto converted = [&](NDArray* arr, sd::DataType type) -> NDArray* {
        if (arr->dataType() == type) return arr;
        NDArray* copy = arr->cast(type);
        owned.push_back(copy);
        return copy;
    };
    NDArray* weightsC = converted(weights, computeType);
    NDArray* offsetsC = converted(segmentOffsets, sd::DataType::INT64);
    NDArray* sizesC = converted(segmentSizes, sd::DataType::INT64);
    NDArray* outputC = output;
    if (output->dataType() != computeType) {
        std::vector<sd::LongType> shapeVector = {totalTokens, outDim};
        outputC = new NDArray('c', shapeVector, computeType, output->getContext());
        owned.push_back(outputC);
    }

    helpers::segmentGemm(block.launchContext(), input, weightsC, offsetsC, sizesC, outputC);

    if (outputC != output) output->assign(outputC);
    // The converted weights / segment tables and the staged output are read by segmentGemm (and the assign above)
    // asynchronously on the op's stream: retire them on it instead of returning their storage to the pool with a
    // plain delete that nothing orders after that work.
    for (auto arr : owned) MmulHelper::deleteTemporary(arr);

    return sd::Status::OK;
}

DECLARE_TYPES(segment_gemm) {
  getOpDescriptor()->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS});
    getOpDescriptor()->setAllowedInputTypes(1, {ALL_FLOATS});
    getOpDescriptor()->setAllowedInputTypes(2, {INT64, INT32});
    getOpDescriptor()->setAllowedInputTypes(3, {INT64, INT32});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(segment_gemm) {
    // Output: [totalTokens, outDim]
    auto inShape = inputShape->at(0);
    auto wShape = inputShape->at(1);

    // The dimensions read below exist only for the documented ranks; the op body repeats these checks.
    REQUIRE_TRUE(shape::rank(inShape) == 2, 0,
                 "segment_gemm: input must be rank 2 [totalTokens, inDim], got %i",
                 (int)shape::rank(inShape));
    REQUIRE_TRUE(shape::rank(wShape) == 3, 0,
                 "segment_gemm: weights must be rank 3 [numExperts, inDim, outDim], got %i",
                 (int)shape::rank(wShape));

    auto totalTokens = shape::sizeAt(inShape, static_cast<LongType>(0));
    auto outDim = shape::sizeAt(wShape, static_cast<LongType>(2));

    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(inShape), 'c', {totalTokens, outDim}));
}

}  // namespace ops
}  // namespace sd

#endif
