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

#include <system/op_boilerplate.h>

#if NOT_EXCLUDED(OP_moe_shared_experts)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/moe_shared_experts.h>

#include <cmath>

namespace sd {
namespace ops {

// The helper's routed-expert bias is addressed densely ([numRoutedExperts, expertHidden] row-major): a dense C-order check.
static bool moeSharedIsDenseC(NDArray* arr) {
    sd::LongType expected = 1;
    for (int d = arr->rankOf() - 1; d >= 0; d--) {
        if (arr->sizeAt(d) != 1 && arr->strideAt(d) != expected) return false;
        expected *= arr->sizeAt(d);
    }
    return true;
}

CUSTOM_OP_IMPL(moe_shared_experts, 6, 3, false, -2, 3) {
    auto input               = INPUT_VARIABLE(0);  // [batch, seq_len, hidden_size]
    auto routerWeights       = INPUT_VARIABLE(1);  // [hidden_size, num_routed_experts]
    auto routedExpertWeights = INPUT_VARIABLE(2);  // [num_routed_experts, hidden_size, expert_hidden]
    auto sharedGateProj      = INPUT_VARIABLE(3);  // [hidden_size, shared_intermediate_size]
    auto sharedUpProj        = INPUT_VARIABLE(4);  // [hidden_size, shared_intermediate_size]
    auto sharedDownProj      = INPUT_VARIABLE(5);  // [shared_intermediate_size, hidden_size]
    auto routedExpertBias    = block.width() > 6 ? INPUT_VARIABLE(6) : nullptr;

    auto output        = OUTPUT_VARIABLE(0);  // [batch, seq_len, hidden_size]
    auto routerProbs   = OUTPUT_VARIABLE(1);  // [batch, seq_len, num_routed_experts]
    auto expertIndices = OUTPUT_VARIABLE(2);  // [batch, seq_len, top_k]

    REQUIRE_TRUE(block.numI() >= 3, 0,
        "moe_shared_experts: requires the integer arguments {numRoutedExperts, topK, normalizeProbs}, got %d",
        static_cast<int>(block.numI()));
    auto numRoutedExperts = INT_ARG(0);
    auto topK             = INT_ARG(1);
    auto normalizeProbs   = INT_ARG(2) != 0;

    // tArg 0, the per-expert capacity factor. Absent, or <= 0, is unlimited capacity (the helpers read <= 0 as
    // unlimited), so a caller that passes nothing keeps every selected assignment. A positive factor bounds each routed
    // expert to ceil(capacityFactor * tokens * topK / numRoutedExperts) tokens, tokens = batch * seq_len: the lowest token
    // indices keep their slots and an assignment past its expert's capacity contributes nothing for that token and expert.
    // The shared expert is never limited.
    double capacityFactor = 0.0;
    if (block.getTArguments()->size() > 0) {
        capacityFactor = T_ARG(0);
        REQUIRE_TRUE(!std::isnan(capacityFactor), 0, "moe_shared_experts: capacity_factor must not be NaN");
    }

    // Validate shapes
    REQUIRE_TRUE(input->rankOf() == 3, 0,
        "moe_shared_experts: input must be rank 3 [batch, seq_len, hidden_size], got rank %i", input->rankOf());
    REQUIRE_TRUE(routerWeights->rankOf() == 2, 0,
        "moe_shared_experts: routerWeights must be rank 2 [hidden_size, num_experts], got rank %i", routerWeights->rankOf());
    REQUIRE_TRUE(routedExpertWeights->rankOf() == 3, 0,
        "moe_shared_experts: routedExpertWeights must be rank 3, got rank %i", routedExpertWeights->rankOf());
    REQUIRE_TRUE(sharedGateProj->rankOf() == 2, 0,
        "moe_shared_experts: sharedGateProj must be rank 2, got rank %i", sharedGateProj->rankOf());
    REQUIRE_TRUE(sharedUpProj->rankOf() == 2, 0,
        "moe_shared_experts: sharedUpProj must be rank 2, got rank %i", sharedUpProj->rankOf());
    REQUIRE_TRUE(sharedDownProj->rankOf() == 2, 0,
        "moe_shared_experts: sharedDownProj must be rank 2, got rank %i", sharedDownProj->rankOf());
    REQUIRE_TRUE(topK > 0 && topK <= numRoutedExperts, 0,
        "moe_shared_experts: topK (%i) must be in [1, numRoutedExperts=%i]", topK, numRoutedExperts);

    if (routedExpertBias != nullptr && routedExpertBias->isEmpty()) {
        routedExpertBias = nullptr;
    }

    const sd::LongType batchSize = input->sizeAt(0);
    const sd::LongType seqLen = input->sizeAt(1);
    const sd::LongType hiddenDim = input->sizeAt(2);
    const sd::LongType expertHidden = routedExpertWeights->sizeAt(2);
    const sd::LongType sharedIntermediate = sharedGateProj->sizeAt(1);

    // The helpers index every operand by these extents without checking them.
    REQUIRE_TRUE(numRoutedExperts > 0, 0, "moe_shared_experts: numRoutedExperts must be positive, got %lld",
        static_cast<long long>(numRoutedExperts));
    REQUIRE_TRUE(routerWeights->sizeAt(0) == hiddenDim && routerWeights->sizeAt(1) == numRoutedExperts, 0,
        "moe_shared_experts: routerWeights must be [hidden_size=%lld, numRoutedExperts=%lld], got [%lld, %lld]",
        static_cast<long long>(hiddenDim), static_cast<long long>(numRoutedExperts),
        static_cast<long long>(routerWeights->sizeAt(0)), static_cast<long long>(routerWeights->sizeAt(1)));
    REQUIRE_TRUE(routedExpertWeights->sizeAt(0) == numRoutedExperts && routedExpertWeights->sizeAt(1) == hiddenDim, 0,
        "moe_shared_experts: routedExpertWeights must be [numRoutedExperts=%lld, hidden_size=%lld, expert_hidden], got "
        "[%lld, %lld, %lld]",
        static_cast<long long>(numRoutedExperts), static_cast<long long>(hiddenDim),
        static_cast<long long>(routedExpertWeights->sizeAt(0)), static_cast<long long>(routedExpertWeights->sizeAt(1)),
        static_cast<long long>(expertHidden));
    // the routed results are added onto the hidden-wide shared expert output element for element
    REQUIRE_TRUE(expertHidden == hiddenDim, 0,
        "moe_shared_experts: expert_hidden (%lld) must equal hidden_size (%lld)",
        static_cast<long long>(expertHidden), static_cast<long long>(hiddenDim));
    REQUIRE_TRUE(sharedGateProj->sizeAt(0) == hiddenDim && sharedUpProj->sizeAt(0) == hiddenDim &&
                 sharedUpProj->sizeAt(1) == sharedIntermediate, 0,
        "moe_shared_experts: sharedGateProj and sharedUpProj must both be [hidden_size=%lld, shared_intermediate=%lld]",
        static_cast<long long>(hiddenDim), static_cast<long long>(sharedIntermediate));
    REQUIRE_TRUE(sharedDownProj->sizeAt(0) == sharedIntermediate && sharedDownProj->sizeAt(1) == hiddenDim, 0,
        "moe_shared_experts: sharedDownProj must be [shared_intermediate=%lld, hidden_size=%lld], got [%lld, %lld]",
        static_cast<long long>(sharedIntermediate), static_cast<long long>(hiddenDim),
        static_cast<long long>(sharedDownProj->sizeAt(0)), static_cast<long long>(sharedDownProj->sizeAt(1)));
    REQUIRE_TRUE(routedExpertBias == nullptr ||
                 (routedExpertBias->rankOf() == 2 && routedExpertBias->sizeAt(0) == numRoutedExperts &&
                  routedExpertBias->sizeAt(1) == expertHidden), 0,
        "moe_shared_experts: routedExpertBias must be [numRoutedExperts=%lld, expert_hidden=%lld]",
        static_cast<long long>(numRoutedExperts), static_cast<long long>(expertHidden));
    REQUIRE_TRUE(output->rankOf() == 3 && output->sizeAt(0) == batchSize && output->sizeAt(1) == seqLen &&
                 output->sizeAt(2) == hiddenDim, 0,
        "moe_shared_experts: output must be [%lld, %lld, %lld]", static_cast<long long>(batchSize),
        static_cast<long long>(seqLen), static_cast<long long>(hiddenDim));
    REQUIRE_TRUE(routerProbs->rankOf() == 3 && routerProbs->sizeAt(0) == batchSize && routerProbs->sizeAt(1) == seqLen &&
                 routerProbs->sizeAt(2) == numRoutedExperts, 0,
        "moe_shared_experts: routerProbs must be [%lld, %lld, %lld]", static_cast<long long>(batchSize),
        static_cast<long long>(seqLen), static_cast<long long>(numRoutedExperts));
    REQUIRE_TRUE(expertIndices->rankOf() == 3 && expertIndices->sizeAt(0) == batchSize && expertIndices->sizeAt(1) == seqLen &&
                 expertIndices->sizeAt(2) == topK, 0,
        "moe_shared_experts: expertIndices must be [%lld, %lld, %lld]", static_cast<long long>(batchSize),
        static_cast<long long>(seqLen), static_cast<long long>(topK));

    // The helpers read every operand as the input's float type (flat buffers addressed by stride, the bias densely) and
    // write expert indices as INT64, so the weights and bias are converted to the input type when they differ (or the
    // bias is not dense), and an output of another type receives the result from a temporary of the helper's own type.
    const sd::DataType computeType = input->dataType();
    // The holder retires every array on ANY exit, the last one made first, so a failed check between the conversions
    // and the end no longer leaks them (the AttentionScratch pattern of multi_head_dot_product_attention.cpp).
    struct OwnedTemporaries {
        std::vector<NDArray*> arrays;
        NDArray* keep(NDArray* array) {
            arrays.push_back(array);
            return array;
        }
        ~OwnedTemporaries() {
            for (auto it = arrays.rbegin(); it != arrays.rend(); ++it) MmulHelper::deleteTemporary(*it);
        }
    } owned;
    auto asComputeType = [&](NDArray* arr, bool needDense) -> NDArray* {
        if (arr == nullptr) return nullptr;
        const bool sameType = arr->dataType() == computeType;
        if (sameType && !(needDense && !moeSharedIsDenseC(arr))) return arr;
        NDArray* converted = sameType ? arr->dup('c') : arr->cast(computeType);
        if (needDense && !moeSharedIsDenseC(converted)) {
            NDArray* repacked = converted->dup('c');
            MmulHelper::deleteTemporary(converted);
            converted = repacked;
        }
        owned.keep(converted);
        return converted;
    };
    auto resultFor = [&](NDArray* target, sd::DataType type) -> NDArray* {
        if (target->dataType() == type) return target;
        std::vector<sd::LongType> shapeVector(target->rankOf());
        for (int d = 0; d < target->rankOf(); d++) shapeVector[d] = target->sizeAt(d);
        NDArray* temp = new NDArray('c', shapeVector, type, target->getContext());
        owned.keep(temp);
        return temp;
    };
    NDArray* routerC = asComputeType(routerWeights, false);
    NDArray* expertC = asComputeType(routedExpertWeights, false);
    NDArray* gateC = asComputeType(sharedGateProj, false);
    NDArray* upC = asComputeType(sharedUpProj, false);
    NDArray* downC = asComputeType(sharedDownProj, false);
    NDArray* biasC = asComputeType(routedExpertBias, true);
    NDArray* outputC = resultFor(output, computeType);
    NDArray* routerProbsC = resultFor(routerProbs, computeType);
    NDArray* expertIndicesC = resultFor(expertIndices, sd::DataType::INT64);

    helpers::moeSharedExperts(block.launchContext(), input, routerC, expertC,
                              gateC, upC, downC, biasC,
                              outputC, routerProbsC, expertIndicesC,
                              numRoutedExperts, topK, normalizeProbs, capacityFactor);

    if (outputC != output) output->assign(outputC);
    if (routerProbsC != routerProbs) routerProbs->assign(routerProbsC);
    if (expertIndicesC != expertIndices) expertIndices->assign(expertIndicesC);
    // The converted operands and the staged outputs are read by moeSharedExperts (and the assigns above)
    // asynchronously on the op's stream: the holder retired them on it with MmulHelper::deleteTemporary instead of
    // returning their storage to the pool with a plain delete that nothing orders after that work.

    return sd::Status::OK;
}

DECLARE_TYPES(moe_shared_experts) {
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()
        ->setAllowedInputTypes({ALL_FLOATS})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->setAllowedOutputTypes(1, {ALL_FLOATS})
        ->setAllowedOutputTypes(2, {ALL_INTS});
}

DECLARE_SHAPE_FN(moe_shared_experts) {
    auto inShape = inputShape->at(0);
    auto inputType = sd::ArrayOptions::dataType(inShape);

    auto batchSize = shape::sizeAt(inShape, static_cast<sd::LongType>(0));
    auto seqLen    = shape::sizeAt(inShape, static_cast<sd::LongType>(1));
    auto hiddenDim = shape::sizeAt(inShape, static_cast<sd::LongType>(2));

    auto numRoutedExperts = INT_ARG(0);
    auto topK             = INT_ARG(1);

    // Output 0: [batch, seq_len, hidden_size]
    std::vector<sd::LongType> outShape = {batchSize, seqLen, hiddenDim};
    auto outputShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(
        inputType, 'c', outShape);

    // Output 1: router_probs [batch, seq_len, num_routed_experts]
    std::vector<sd::LongType> probsShape = {batchSize, seqLen, static_cast<sd::LongType>(numRoutedExperts)};
    auto probsShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(
        inputType, 'c', probsShape);

    // Output 2: expert_indices [batch, seq_len, top_k]
    std::vector<sd::LongType> indicesShape = {batchSize, seqLen, static_cast<sd::LongType>(topK)};
    auto indicesShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(
        sd::DataType::INT64, 'c', indicesShape);

    return SHAPELIST(outputShapeInfo, probsShapeInfo, indicesShapeInfo);
}

}  // namespace ops
}  // namespace sd

#endif
