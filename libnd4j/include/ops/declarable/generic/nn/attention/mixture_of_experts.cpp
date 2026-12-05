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
// Sparse Mixture of Experts for efficient large models
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_mixture_of_experts)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/mixture_of_experts.h>
#include <ops/declarable/helpers/moe_expert_capacity.h>

#include <cmath>

namespace sd {
namespace ops {

// The helper's bias is addressed densely ([numExperts, expertDim] row-major): a dense C-order check by strides.
static bool moeIsDenseC(NDArray* arr) {
    sd::LongType expected = 1;
    for (int d = arr->rankOf() - 1; d >= 0; d--) {
        if (arr->sizeAt(d) != 1 && arr->strideAt(d) != expected) return false;
        expected *= arr->sizeAt(d);
    }
    return true;
}

/**
 * mixture_of_experts - Sparse Mixture of Experts layer
 *
 * Implements sparse MoE used in models like Mixtral, Switch Transformer, etc.
 * Routes each token to top-K experts and combines their outputs.
 *
 * Inputs:
 *   0: input [batch, seq_len, hidden_dim]
 *   1: gatingWeights [hidden_dim, num_experts] - router/gating network weights
 *   2: expertWeights [num_experts, hidden_dim, expert_dim] - expert network weights
 *   3: expertBias [num_experts, expert_dim] (optional)
 *
 * Integer args:
 *   0: numExperts - Total number of experts
 *   1: topK - Number of experts to route to per token
 *   2: normalizeProbs - Renormalize the selected top-K scores to sum to 1 (default 0; the Java MixtureOfExperts
 *      op sends it here)
 *
 * T args:
 *   0: capacityFactor (optional) - the per-expert capacity factor. Absent, or <= 0, is unlimited: every token applies
 *      every expert the router selected for it. A positive factor bounds each expert to
 *      ceil(capacityFactor * tokens * topK / numExperts) tokens, tokens = batch * seq_len (limited to `tokens`, which can
 *      never bind). The tokens are visited in ascending flat order (b * seq_len + s) and an expert keeps the first
 *      `capacity` of them that selected it; every later token loses that expert. A dropped assignment contributes
 *      nothing for that token and expert -- its score is neither redistributed to the token's other experts nor
 *      renormalized -- and routerProbs, expertIndices and routerLogits report the router's choice before any drop. NaN is
 *      rejected. moe_shared_experts takes the same argument with the same meaning (ADR-0186).
 *
 * Boolean args:
 *   0: useSoftmaxGating - the routing always softmaxes the router logits, so only true (the default) is accepted
 *   1: returnRouterLogits - Whether the op also returns the router logits, as a fourth output (default false)
 *
 * expert_dim must equal hidden_dim: each expert's result is added into the [batch, seq_len, hidden_dim] output element
 * for element.
 *
 * Outputs, in the order of the Java MixtureOfExperts op:
 *   0: output [batch, seq_len, hidden_dim]
 *   1: routerProbs [batch, seq_len, num_experts] - the softmax of the router logits over every expert, before the top-K
 *      selection, any renormalization and any capacity drop
 *   2: expertIndices [batch, seq_len, topK], INT64 - the selected experts in descending probability order, the lower
 *      expert index first among equal probabilities; an assignment dropped by the capacity is still listed
 *   3: routerLogits [batch, seq_len, num_experts] = input @ gatingWeights (only if returnRouterLogits)
 *
 * A caller may supply fewer outputs than the shape function lists (a graph that wires only the output): an output that
 * is not there is not computed.
 *
 * Every router logit, the softmax, the top-K scores, each expert dot product and the weighted sum accumulate in the
 * accumulator type (double for DOUBLE, float otherwise) and are rounded to the input's type once, when stored.
 */
// numExperts and topK are required (the REQUIRE below); INT_ARG(2), normalizeProbs, is optional: 2, never 3.
CUSTOM_OP_IMPL(mixture_of_experts, 3, -1, false, 0, 2) {
    auto input = INPUT_VARIABLE(0);
    auto gatingWeights = INPUT_VARIABLE(1);
    auto expertWeights = INPUT_VARIABLE(2);
    auto expertBias = block.width() > 3 ? INPUT_VARIABLE(3) : nullptr;

    REQUIRE_TRUE(block.numI() >= 2, 0,
                 "mixture_of_experts: requires the integer arguments {numExperts, topK[, normalizeProbs]}, got %d",
                 static_cast<int>(block.numI()));
    // Get arguments
    auto numExperts = INT_ARG(0);
    auto topK = INT_ARG(1);
    // INT_ARG(2): normalizeProbs flag (Java MixtureOfExperts sends normalizeProbs ? 1 : 0 here).
    // When normalizeProbs=true the selected top-K softmax scores are renormalized to sum
    // to 1.0, which amplifies gradients by ~numExperts/topK (~30x for large models).
    // Kept as false by default for gradient-correct training.
    auto normalizeProbs = block.numI() > 2 ? (INT_ARG(2) != 0) : false;
    auto useSoftmaxGating = block.numB() > 0 ? B_ARG(0) : true;
    auto returnRouterLogits = block.numB() > 1 ? B_ARG(1) : false;

    // tArg 0, the per-expert capacity factor. Absent, or <= 0, is unlimited capacity, so a caller that passes nothing
    // keeps every selected assignment. A positive factor bounds each expert to
    // ceil(capacityFactor * tokens * topK / numExperts) tokens, tokens = batch * seq_len: the lowest token indices keep
    // their slots and an assignment past its expert's capacity contributes nothing for that token and expert.
    double capacityFactor = 0.0;
    if (block.getTArguments()->size() > 0) {
        capacityFactor = T_ARG(0);
        REQUIRE_TRUE(!std::isnan(capacityFactor), 0, "mixture_of_experts: capacity_factor must not be NaN");
    }

    auto output = OUTPUT_VARIABLE(0);
    auto routerProbs = block.outputWidth() > 1 ? OUTPUT_VARIABLE(1) : nullptr;
    auto expertIndices = block.outputWidth() > 2 ? OUTPUT_VARIABLE(2) : nullptr;
    REQUIRE_TRUE(!returnRouterLogits || block.outputWidth() > 3, 0,
                 "mixture_of_experts: returnRouterLogits is set but the op was given no fourth output");
    auto routerLogits = returnRouterLogits ? OUTPUT_VARIABLE(3) : nullptr;

    REQUIRE_TRUE(input->rankOf() == 3, 0,
                 "mixture_of_experts: input must be rank 3 [batch, seq, hidden], got %i", input->rankOf());
    REQUIRE_TRUE(gatingWeights->rankOf() == 2, 0,
                 "mixture_of_experts: gatingWeights must be rank 2, got %i", gatingWeights->rankOf());
    REQUIRE_TRUE(expertWeights->rankOf() == 3, 0,
                 "mixture_of_experts: expertWeights must be rank 3, got %i", expertWeights->rankOf());

    REQUIRE_TRUE(topK > 0 && topK <= numExperts, 0,
                 "mixture_of_experts: topK must be in range [1, numExperts=%lld], got %lld",
                 static_cast<long long>(numExperts), static_cast<long long>(topK));

    // Handle empty optional inputs
    if (expertBias != nullptr && expertBias->isEmpty()) {
        expertBias = nullptr;
    }

    const sd::LongType batchSize = input->sizeAt(0);
    const sd::LongType seqLen = input->sizeAt(1);
    const sd::LongType hiddenDim = input->sizeAt(2);
    const sd::LongType expertDim = expertWeights->sizeAt(2);

    // The helper indexes every operand by these extents without checking them.
    REQUIRE_TRUE(numExperts > 0, 0, "mixture_of_experts: numExperts must be positive, got %lld",
                 static_cast<long long>(numExperts));
    REQUIRE_TRUE(useSoftmaxGating, 0,
                 "mixture_of_experts: useSoftmaxGating = false is rejected (the routing always softmaxes the router "
                 "logits)");
    REQUIRE_TRUE(gatingWeights->sizeAt(0) == hiddenDim && gatingWeights->sizeAt(1) == numExperts, 0,
                 "mixture_of_experts: gatingWeights must be [hidden_dim=%lld, numExperts=%lld], got [%lld, %lld]",
                 static_cast<long long>(hiddenDim), static_cast<long long>(numExperts),
                 static_cast<long long>(gatingWeights->sizeAt(0)), static_cast<long long>(gatingWeights->sizeAt(1)));
    REQUIRE_TRUE(expertWeights->sizeAt(0) == numExperts && expertWeights->sizeAt(1) == hiddenDim, 0,
                 "mixture_of_experts: expertWeights must be [numExperts=%lld, hidden_dim=%lld, expert_dim], got [%lld, %lld, "
                 "%lld]",
                 static_cast<long long>(numExperts), static_cast<long long>(hiddenDim),
                 static_cast<long long>(expertWeights->sizeAt(0)), static_cast<long long>(expertWeights->sizeAt(1)),
                 static_cast<long long>(expertDim));
    REQUIRE_TRUE(expertDim == hiddenDim, 0,
                 "mixture_of_experts: expert_dim (%lld) must equal hidden_dim (%lld): each expert's result is added into the "
                 "[batch, seq, hidden_dim] output element for element",
                 static_cast<long long>(expertDim), static_cast<long long>(hiddenDim));
    REQUIRE_TRUE(expertBias == nullptr ||
                     (expertBias->rankOf() == 2 && expertBias->sizeAt(0) == numExperts && expertBias->sizeAt(1) == expertDim),
                 0, "mixture_of_experts: expertBias must be [numExperts=%lld, expert_dim=%lld]",
                 static_cast<long long>(numExperts), static_cast<long long>(expertDim));
    REQUIRE_TRUE(output->rankOf() == 3 && output->sizeAt(0) == batchSize && output->sizeAt(1) == seqLen &&
                     output->sizeAt(2) == hiddenDim,
                 0, "mixture_of_experts: output must be [%lld, %lld, %lld]", static_cast<long long>(batchSize),
                 static_cast<long long>(seqLen), static_cast<long long>(hiddenDim));
    REQUIRE_TRUE(routerProbs == nullptr ||
                     (routerProbs->rankOf() == 3 && routerProbs->sizeAt(0) == batchSize &&
                      routerProbs->sizeAt(1) == seqLen && routerProbs->sizeAt(2) == numExperts),
                 0, "mixture_of_experts: routerProbs must be [%lld, %lld, %lld]", static_cast<long long>(batchSize),
                 static_cast<long long>(seqLen), static_cast<long long>(numExperts));
    REQUIRE_TRUE(expertIndices == nullptr ||
                     (expertIndices->rankOf() == 3 && expertIndices->sizeAt(0) == batchSize &&
                      expertIndices->sizeAt(1) == seqLen && expertIndices->sizeAt(2) == topK),
                 0, "mixture_of_experts: expertIndices must be [%lld, %lld, %lld]", static_cast<long long>(batchSize),
                 static_cast<long long>(seqLen), static_cast<long long>(topK));
    REQUIRE_TRUE(routerLogits == nullptr ||
                     (routerLogits->rankOf() == 3 && routerLogits->sizeAt(0) == batchSize &&
                      routerLogits->sizeAt(1) == seqLen && routerLogits->sizeAt(2) == numExperts),
                 0, "mixture_of_experts: routerLogits must be [%lld, %lld, %lld]", static_cast<long long>(batchSize),
                 static_cast<long long>(seqLen), static_cast<long long>(numExperts));

    // The helper reads every operand as the input's float type (flat buffers addressed by stride, the bias densely) and
    // writes the expert indices as INT64, so gating, expert weights and bias are converted to the input type when they
    // differ (or the bias is not dense), and an output of another type receives the result from a temporary of the
    // helper's own type.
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
        if (sameType && !(needDense && !moeIsDenseC(arr))) return arr;
        NDArray* converted = sameType ? arr->dup('c') : arr->cast(computeType);
        if (needDense && !moeIsDenseC(converted)) {
            NDArray* repacked = converted->dup('c');
            MmulHelper::deleteTemporary(converted);
            converted = repacked;
        }
        owned.keep(converted);
        return converted;
    };
    auto resultFor = [&](NDArray* target, sd::DataType type) -> NDArray* {
        if (target == nullptr || target->dataType() == type) return target;
        std::vector<sd::LongType> shapeVector(target->rankOf());
        for (int d = 0; d < target->rankOf(); d++) shapeVector[d] = target->sizeAt(d);
        NDArray* temp = new NDArray('c', shapeVector, type, target->getContext());
        owned.keep(temp);
        return temp;
    };
    NDArray* gatingC = asComputeType(gatingWeights, false);
    NDArray* expertC = asComputeType(expertWeights, false);
    NDArray* biasC = asComputeType(expertBias, true);
    NDArray* outputC = resultFor(output, computeType);
    NDArray* routerProbsC = resultFor(routerProbs, computeType);
    NDArray* expertIndicesC = resultFor(expertIndices, sd::DataType::INT64);
    NDArray* routerLogitsC = resultFor(routerLogits, computeType);

    // The per-expert capacity in assignments, decided across the tokens of the whole call: `tokens` -- which never
    // binds -- when the factor is absent or <= 0 or the capacity cannot bind (ADR-0186).
    const sd::LongType expertCapacity = helpers::moeExpertCapacity(
        "mixture_of_experts", capacityFactor, batchSize * seqLen, static_cast<int>(topK), static_cast<int>(numExperts));

    // Use helper for CPU/GPU implementation.
    // normalizeProbs=false by default to avoid gradient amplification of ~numExperts/topK.
    helpers::mixtureOfExpertsSimple(block.launchContext(),
                                     input, gatingC, expertC, biasC,
                                     outputC, numExperts, topK, normalizeProbs,
                                     routerProbsC, expertIndicesC, routerLogitsC, expertCapacity);
    if (outputC != output) output->assign(outputC);
    if (routerProbsC != routerProbs) routerProbs->assign(routerProbsC);
    if (expertIndicesC != expertIndices) expertIndices->assign(expertIndicesC);
    if (routerLogitsC != routerLogits) routerLogits->assign(routerLogitsC);

    // The converted operands and the staged outputs are read by mixtureOfExpertsSimple (and the assigns above)
    // asynchronously on the op's stream: the holder retired them on it with MmulHelper::deleteTemporary instead of
    // returning their storage to the pool with a plain delete that nothing orders after that work.

    return sd::Status::OK;
}

DECLARE_TYPES(mixture_of_experts) {
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()
        ->setAllowedInputTypes({ALL_FLOATS})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->setAllowedOutputTypes(1, {ALL_FLOATS})
        ->setAllowedOutputTypes(2, {ALL_INTS})
        ->setAllowedOutputTypes(3, {ALL_FLOATS});
}

DECLARE_SHAPE_FN(mixture_of_experts) {
    auto inShape = inputShape->at(0);
    auto inputType = sd::ArrayOptions::dataType(inShape);

    REQUIRE_TRUE(shape::rank(inShape) == 3, 0,
                 "mixture_of_experts: input must be rank 3 [batch, seq, hidden], got %i",
                 static_cast<int>(shape::rank(inShape)));
    REQUIRE_TRUE(block.numI() >= 2, 0,
                 "mixture_of_experts: requires the integer arguments {numExperts, topK[, normalizeProbs]}, got %d",
                 static_cast<int>(block.numI()));

    auto batchSize = shape::sizeAt(inShape, static_cast<sd::LongType>(0));
    auto seqLen = shape::sizeAt(inShape, static_cast<sd::LongType>(1));
    auto hiddenDim = shape::sizeAt(inShape, static_cast<sd::LongType>(2));

    auto numExperts = INT_ARG(0);
    auto topK = INT_ARG(1);
    auto returnRouterLogits = block.numB() > 1 ? B_ARG(1) : false;

    REQUIRE_TRUE(topK > 0 && topK <= numExperts, 0,
                 "mixture_of_experts: topK must be in range [1, numExperts=%lld], got %lld",
                 static_cast<long long>(numExperts), static_cast<long long>(topK));

    // Output 0: same shape as input [batch, seq, hidden]
    std::vector<sd::LongType> outShape = {batchSize, seqLen, hiddenDim};
    auto outputShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(inputType, 'c', outShape);

    // Output 1: router_probs [batch, seq, num_experts]
    std::vector<sd::LongType> probsShape = {batchSize, seqLen, static_cast<sd::LongType>(numExperts)};
    auto probsShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(inputType, 'c', probsShape);

    // Output 2: expert_indices [batch, seq, top_k], INT64
    std::vector<sd::LongType> indicesShape = {batchSize, seqLen, static_cast<sd::LongType>(topK)};
    auto indicesShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(sd::DataType::INT64, 'c', indicesShape);

    if (returnRouterLogits) {
        // Output 3: router logits [batch, seq, num_experts]
        std::vector<sd::LongType> logitsShape = {batchSize, seqLen, static_cast<sd::LongType>(numExperts)};
        auto logitsShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(inputType, 'c', logitsShape);
        return SHAPELIST(outputShapeInfo, probsShapeInfo, indicesShapeInfo, logitsShapeInfo);
    }

    return SHAPELIST(outputShapeInfo, probsShapeInfo, indicesShapeInfo);
}

}  // namespace ops
}  // namespace sd

#endif
