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
// Native adapters for op names formerly provided only by the (removed)
// platform/llamacpp helpers. Pure delegations/compositions — no kernels.
//

#include <system/op_boilerplate.h>

#include <helpers/ConstantShapeHelper.h>
#include <helpers/MmulHelper.h>
#include <ops/BroadcastOpsTuple.h>
#include <ops/declarable/headers/blas.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/ggml_dequantize.h>
#include <ops/declarable/helpers/ggml_qmatmul.h>
#include <ops/declarable/helpers/moe_routing.h>
#include <ops/declarable/helpers/one_hot.h>
#include <ops/declarable/helpers/scatter.h>

namespace sd {
namespace ops {

namespace {
// Check whether `arr` is densely packed in C (row-major) order starting at
// arr->buffer() / arr->specialBuffer() (both of which already add offset()).
// Accepts arena-backed/sub-sliced views whose non-unit strides match packed
// C-order, avoiding multi-megabyte dup('c') allocations during CUDA graph capture.
static inline bool llmCompatIsDenseC(NDArray* arr) {
    if (arr == nullptr) return false;
    const LongType* si = arr->shapeInfo();
    const int rank = shape::rank(si);
    if (rank == 0) return true;
    const LongType* dims = shape::shapeOf(si);
    const LongType* strides = shape::stride(si);
    LongType expected = 1;
    for (int d = rank - 1; d >= 0; --d) {
        if (dims[d] == 0) return true;
        if (dims[d] > 1) {
            if (strides[d] != expected) return false;
            expected *= dims[d];
        }
    }
    return true;
}

static inline NDArray* llmCompatMakeContig(NDArray* arr, bool& owned) {
    if (arr == nullptr) {
        owned = false;
        return nullptr;
    }
    if (llmCompatIsDenseC(arr)) {
        owned = false;
        return arr;
    }
    owned = true;
    return arr->dup('c');
}
}  // namespace

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_scale)
CUSTOM_OP_IMPL(scale, 1, 1, false, -2, 0) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    const double scaleVal = block.getTArguments()->size() > 0 ? T_ARG(0) : 1.0;

    if (input->isEmpty()) return Status::OK;

    input->applyScalar(scalar::Multiply, scaleVal, output);
    return Status::OK;
}

DECLARE_TYPES(scale) {
    getOpDescriptor()
        ->setAllowedInputTypes({ALL_FLOATS})
        ->setAllowedOutputTypes({ALL_FLOATS})
        ->addTraits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(scale) {
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inputShape->at(0))->primary());
}
#endif

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_add_inplace)
CUSTOM_OP_IMPL(add_inplace, 2, 1, true, 0, 0) {
    auto accumulator = INPUT_VARIABLE(0);
    auto input = INPUT_VARIABLE(1);
    auto output = OUTPUT_VARIABLE(0);

    REQUIRE_TRUE(accumulator->isSameShape(input), 0,
                 "add_inplace: accumulator and input must have the same shape");

    if (accumulator->isEmpty()) return Status::OK;

    accumulator->applyPairwiseTransform(pairwise::Add, input, output, nullptr);
    return Status::OK;
}

DECLARE_TYPES(add_inplace) {
    getOpDescriptor()
        ->setAllowedInputTypes({ALL_FLOATS})
        ->setAllowedOutputTypes({ALL_FLOATS})
        ->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_SAME_SHAPE_OPERANDS);
}

DECLARE_SHAPE_FN(add_inplace) {
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inputShape->at(0))->primary());
}
#endif

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_get_rows_bp)
CUSTOM_OP_IMPL(get_rows_bp, 2, 1, false, 0, 1) {
    auto gradOutput = INPUT_VARIABLE(0);  // [N, D]
    auto indices = INPUT_VARIABLE(1);     // [N]
    auto gradWeights = OUTPUT_VARIABLE(0);  // [numRows, D]

    REQUIRE_TRUE(gradOutput->rankOf() == 2, 0,
                 "get_rows_bp: gradOutput must be rank 2 [N, D], got rank %i", gradOutput->rankOf());
    REQUIRE_TRUE(indices->rankOf() == 1, 0,
                 "get_rows_bp: indices must be rank 1 [N], got rank %i", indices->rankOf());
    REQUIRE_TRUE(indices->lengthOf() == gradOutput->sizeAt(0), 0,
                 "get_rows_bp: indices length (%lld) must match gradOutput rows (%lld)",
                 (long long)indices->lengthOf(), (long long)gradOutput->sizeAt(0));

    gradWeights->nullify();
    if (gradOutput->isEmpty() || indices->isEmpty()) return Status::OK;

    // scatter-add rows: gradWeights[indices[i], :] += gradOutput[i, :]
    helpers::scatter(block.launchContext(), pairwise::Add, *indices, *gradOutput, *gradWeights, true);
    return Status::OK;
}

DECLARE_TYPES(get_rows_bp) {
  // The row ids (input 1) are an INDEX input (ADR-0166 "Input roles"), mirrored by the row's IndexMovement.
  getOpDescriptor()->addInputRole(InputRole::INDEX, {1}, 2);
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_INTS})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

DECLARE_SHAPE_FN(get_rows_bp) {
    auto gradOutShape = inputShape->at(0);
    const LongType numRows = INT_ARG(0);
    REQUIRE_TRUE(numRows > 0, 0, "get_rows_bp: I arg 0 (numRows) must be > 0, got %lld", (long long)numRows);

    std::vector<sd::LongType> outShape = {numRows, shape::sizeAt(gradOutShape, static_cast<sd::LongType>(1))};
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        sd::ArrayOptions::dataType(gradOutShape), 'c', outShape));
}
#endif

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_paged_attention)
CUSTOM_OP_IMPL(paged_attention, 5, 1, false, -2, -2) {
    auto query = INPUT_VARIABLE(0);           // [B, 1, H, Dh]
    auto keyBlockPool = INPUT_VARIABLE(1);    // [numBlocks, blockSize, kvH, Dh]
    auto valueBlockPool = INPUT_VARIABLE(2);  // [numBlocks, blockSize, kvH, Dh]
    auto pageTables = INPUT_VARIABLE(3);      // [B, maxBlocksPerSeq] int32
    auto contextLens = INPUT_VARIABLE(4);     // [B] int32
    auto output = OUTPUT_VARIABLE(0);

    REQUIRE_TRUE(query->rankOf() == 4, 0, "paged_attention: query must be rank 4, got %i", query->rankOf());
    REQUIRE_TRUE(keyBlockPool->rankOf() == 4, 0, "paged_attention: keyBlockPool must be rank 4, got %i",
                 keyBlockPool->rankOf());

    // llama.cpp-era callers passed only blockSize; everything else derives from shapes.
    const LongType blockSize =
        block.getIArguments()->size() > 0 ? INT_ARG(0) : keyBlockPool->sizeAt(1);
    const LongType numHeads = query->sizeAt(2);
    const LongType numKvHeads = keyBlockPool->sizeAt(2);
    const LongType headDim = query->sizeAt(3);
    const double scaleVal = block.getTArguments()->size() > 0 ? T_ARG(0) : 0.0;  // 0 = auto

    sd::ops::paged_attention_forward inner;
    auto status = inner.execute({query, keyBlockPool, valueBlockPool, pageTables, contextLens}, {output},
                                {scaleVal}, {blockSize, numHeads, numKvHeads, headDim}, {});
    REQUIRE_TRUE(status == Status::OK, 0, "paged_attention: delegation to paged_attention_forward failed");
    return status;
}

DECLARE_TYPES(paged_attention) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_FLOATS})
        ->setAllowedInputTypes(2, {ALL_FLOATS})
        ->setAllowedInputTypes(3, {INT32})
        ->setAllowedInputTypes(4, {INT32})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(paged_attention) {
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inputShape->at(0))->primary());
}
#endif

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_moe_expert_ffn)
CUSTOM_OP_IMPL(moe_expert_ffn, 4, 1, false, 0, -2) {
    auto input = INPUT_VARIABLE(0);           // [T, H]
    auto expertWeights = INPUT_VARIABLE(1);   // [E, H, D]
    auto routingWeights = INPUT_VARIABLE(2);  // [T, K]
    auto expertIndices = INPUT_VARIABLE(3);   // [T, K] int
    auto output = OUTPUT_VARIABLE(0);         // [T, D]

    REQUIRE_TRUE(input->rankOf() == 2, 0, "moe_expert_ffn: input must be rank 2 [T, H], got %i", input->rankOf());
    REQUIRE_TRUE(expertWeights->rankOf() == 3, 0,
                 "moe_expert_ffn: expertWeights must be rank 3 [E, H, D], got %i", expertWeights->rankOf());
    REQUIRE_TRUE(routingWeights->rankOf() == 2 && expertIndices->isSameShape(routingWeights), 0,
                 "moe_expert_ffn: routingWeights/expertIndices must both be [T, K]");
    REQUIRE_TRUE(expertWeights->sizeAt(1) == input->sizeAt(1), 0,
                 "moe_expert_ffn: expertWeights H dim (%lld) must match input H dim (%lld)",
                 (long long)expertWeights->sizeAt(1), (long long)input->sizeAt(1));

    const LongType numTokens = input->sizeAt(0);
    const LongType hiddenDim = input->sizeAt(1);
    const LongType numExperts =
        block.getIArguments()->size() > 0 ? INT_ARG(0) : expertWeights->sizeAt(0);
    const LongType topK = routingWeights->sizeAt(1);
    REQUIRE_TRUE(numExperts == expertWeights->sizeAt(0), 0,
                 "moe_expert_ffn: numExperts (%lld) must equal expertWeights E dim (%lld)",
                 (long long)numExperts, (long long)expertWeights->sizeAt(0));

    if (input->isEmpty()) {
        output->nullify();
        return Status::OK;
    }

    // Every array below owns its storage (reshape(..., true) copies into a buffer of its own) and the broadcasts, the
    // reduction and the contraction that follow read it asynchronously on the op's stream, so each is retired with
    // MmulHelper::deleteTemporary (freed behind its last consumer on that stream) instead of a plain delete or a stack
    // array's destructor at scope exit, which could recycle the storage under a kernel still reading it.
    //
    // Dense routing matrix gateFull[t, e] = sum_k routingWeights[t, k] * 1[expertIndices[t, k] == e].
    std::vector<sd::LongType> oneHotShape = {numTokens, topK, numExperts};
    NDArray* oneHot = new NDArray('c', oneHotShape, routingWeights->dataType(), block.launchContext());
    helpers::onehot(block.launchContext(), expertIndices, oneHot, 2, numExperts, 1.0, 0.0);

    std::vector<sd::LongType> routing3Shape = {numTokens, topK, 1};
    NDArray* routing3 = routingWeights->reshape('c', routing3Shape, true);
    NDArray* weighted = new NDArray('c', oneHotShape, routingWeights->dataType(), block.launchContext());
    oneHot->applyTrueBroadcast(BroadcastOpsTuple::Multiply(), routing3, weighted, true);

    std::vector<sd::LongType> axis1 = {1};
    NDArray* gateFull = weighted->reduceAlongDimension(reduce::Sum, &axis1, false);  // [T, E]

    // xg[t, e, h] = gateFull[t, e] * input[t, h]
    std::vector<sd::LongType> gate3Shape = {numTokens, numExperts, 1};
    std::vector<sd::LongType> input3Shape = {numTokens, 1, hiddenDim};
    NDArray* gate3 = gateFull->reshape('c', gate3Shape, true);
    NDArray* input3 = input->reshape('c', input3Shape, true);
    std::vector<sd::LongType> xgShape = {numTokens, numExperts, hiddenDim};
    NDArray* xg = new NDArray('c', xgShape, input->dataType(), block.launchContext());
    gate3->applyTrueBroadcast(BroadcastOpsTuple::Multiply(), input3, xg, true);

    // output[t, d] = sum_{e,h} xg[t, e, h] * expertWeights[e, h, d]
    sd::ops::tensormmul contraction;
    auto status = contraction.execute({xg, expertWeights}, {output}, {}, {2, 1, 2, 2, 0, 1}, {});

    MmulHelper::deleteTemporary(routing3);
    MmulHelper::deleteTemporary(gateFull);
    MmulHelper::deleteTemporary(gate3);
    MmulHelper::deleteTemporary(input3);
    MmulHelper::deleteTemporary(xg);
    MmulHelper::deleteTemporary(weighted);
    MmulHelper::deleteTemporary(oneHot);

    REQUIRE_TRUE(status == Status::OK, 0, "moe_expert_ffn: expert contraction failed");
    return status;
}

DECLARE_TYPES(moe_expert_ffn) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_FLOATS})
        ->setAllowedInputTypes(2, {ALL_FLOATS})
        // expertIndices: every dtype helpers::onehot reads (SD_COMMON_TYPES, the shared saturating index cast).
        ->setAllowedInputTypes(3, {ALL_INTS, ALL_FLOATS, BOOL})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(moe_expert_ffn) {
    auto inShape = inputShape->at(0);
    auto expertShape = inputShape->at(1);
    std::vector<sd::LongType> outShape = {shape::sizeAt(inShape, static_cast<sd::LongType>(0)),
                                          shape::sizeAt(expertShape, static_cast<sd::LongType>(2))};
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        sd::ArrayOptions::dataType(inShape), 'c', outShape));
}
#endif

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_moe_topk_sigmoid)
CUSTOM_OP_IMPL(moe_topk_sigmoid, 1, 2, false, -2, -2) {
    REQUIRE_TRUE(block.width() == 1 || block.width() == 2, 0,
                 "moe_topk_sigmoid: expected 1 or 2 inputs (gatingLogits, optional expertBias), got %d",
                 block.width());
    REQUIRE_TRUE(block.numI() >= 1, 0, "moe_topk_sigmoid: iArg 0 (topK) is required");

    auto logitsIn = INPUT_VARIABLE(0);
    NDArray* biasIn = block.width() > 1 ? INPUT_VARIABLE(1) : nullptr;
    auto scoresOut = OUTPUT_VARIABLE(0);
    auto indicesOut = OUTPUT_VARIABLE(1);

    REQUIRE_TRUE(logitsIn->rankOf() >= 2 && logitsIn->isR(), 0,
                 "moe_topk_sigmoid: gatingLogits must be floating rank >= 2, got rank %i", logitsIn->rankOf());
    const LongType numExperts = logitsIn->sizeAt(-1);
    const int topK = INT_ARG(0);
    const bool renormalize = block.numI() > 1 ? (INT_ARG(1) != 0) : true;
    const int biasMode = block.numI() > 2 ? INT_ARG(2) : 0;
    const float routingScale = block.numT() > 0 ? static_cast<float>(T_ARG(0)) : 1.0f;
    const float normEps = block.numT() > 1 ? static_cast<float>(T_ARG(1)) : 0.0f;

    REQUIRE_TRUE(topK >= 1 && topK <= numExperts, 0,
                 "moe_topk_sigmoid: topK (%d) must be in [1, numExperts=%lld]", topK, (long long)numExperts);
    REQUIRE_TRUE(biasMode >= 0 && biasMode <= 2, 0,
                 "moe_topk_sigmoid: biasMode must be 0, 1, or 2, got %d", biasMode);
    if (biasIn != nullptr) {
        REQUIRE_TRUE(biasIn->rankOf() == 1 && biasIn->sizeAt(0) == numExperts && biasIn->isR(), 0,
                     "moe_topk_sigmoid: expertBias must be floating [numExperts=%lld]", (long long)numExperts);
    }

    bool ownLogits = false, ownBias = false;
    NDArray* logits = llmCompatMakeContig(logitsIn, ownLogits);
    NDArray* bias = llmCompatMakeContig(biasIn, ownBias);
    if (bias != nullptr && bias->dataType() != logits->dataType()) {
        NDArray* castBias = bias->cast(logits->dataType());
        if (ownBias) MmulHelper::deleteTemporary(bias);
        bias = castBias;
        ownBias = true;
    }

    helpers::moeTopkSigmoid(block.launchContext(), logits, bias, scoresOut, indicesOut,
                            topK, renormalize, routingScale, biasMode, normEps);

    if (ownBias) MmulHelper::deleteTemporary(bias);
    if (ownLogits) MmulHelper::deleteTemporary(logits);
    return Status::OK;
}

DECLARE_TYPES(moe_topk_sigmoid) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_FLOATS})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->setAllowedOutputTypes(1, {INT32})
        ->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(moe_topk_sigmoid) {
    REQUIRE_TRUE(block.numI() >= 1, 0, "moe_topk_sigmoid: iArg 0 (topK) is required");
    auto inShape = inputShape->at(0);
    const int rank = shape::rank(inShape);
    REQUIRE_TRUE(rank >= 2, 0, "moe_topk_sigmoid: gatingLogits must have rank >= 2, got %d", rank);
    const LongType topK = static_cast<LongType>(INT_ARG(0));
    REQUIRE_TRUE(topK >= 1 && topK <= shape::sizeAt(inShape, rank - 1), 0,
                 "moe_topk_sigmoid: invalid topK %lld", (long long)topK);
    std::vector<LongType> outDims(rank);
    for (int d = 0; d < rank - 1; ++d) outDims[d] = shape::sizeAt(inShape, d);
    outDims[rank - 1] = topK;
    auto scoresShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(inShape), 'c', outDims);
    auto idxShape = ConstantShapeHelper::getInstance().createShapeInfo(
        DataType::INT32, 'c', outDims);
    return SHAPELIST(scoresShape, idxShape);
}
#endif

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_moe_indexed_ffn)
static inline int moeGgmlBlockElems_(int q) {
    if (q == 23) return 32;  // GGML_TYPE_MXFP4
    return (q >= 0 && q <= 22) ? (q <= 5 || q == 16 ? 32 : 256) : -1;
}

static inline int moeGgmlBlockBytes_(int q) {
    switch (q) {
        case 0: return 18; case 1: return 20; case 2: return 22; case 3: return 24;
        case 4: return 34; case 5: return 36; case 6: return 84; case 7: return 110;
        case 8: return 144; case 9: return 176; case 10: return 210; case 11: return 292;
        case 12: return 66; case 13: return 74; case 14: return 98; case 15: return 50;
        case 16: return 18; case 17: return 110; case 18: return 82; case 19: return 136;
        case 20: return 56; case 21: return 54; case 22: return 66; case 23: return 17;
        default: return -1;
    }
}

CUSTOM_OP_IMPL(moe_indexed_ffn, 5, 1, false, -2, -2) {
    REQUIRE_TRUE(block.width() == 5 || block.width() == 6 || block.width() == 7 || block.width() == 9, 0,
                 "moe_indexed_ffn: expected 5 (1-proj/fused), 6 (SwiGLU), 7 (split MXFP4), or 9 (split NVFP4) inputs, got %d",
                 block.width());

    const int actKind = block.numI() > 0 ? INT_ARG(0) : 0;
    const int floatOut = block.numI() > 1 ? INT_ARG(1) : 0;
    const float clampScale = block.numT() > 0 ? static_cast<float>(T_ARG(0)) : 0.0f;

    REQUIRE_TRUE(actKind >= 0 && actKind <= 3, 0, "moe_indexed_ffn: actKind must be 0, 1, 2, or 3 (SwiGLU)");
    REQUIRE_TRUE(floatOut == 0 || floatOut == 1, 0, "moe_indexed_ffn: floatOutput must be 0 or 1");

    const bool isSeparateSwiGlu = (block.width() == 6);
    const bool isSplitMxfp4 = (block.width() == 7);
    const bool isSplitNvfp4 = (block.width() == 9);
    auto xIn = INPUT_VARIABLE(0);
    NDArray* wGateIn = isSeparateSwiGlu ? INPUT_VARIABLE(1) : nullptr;
    auto wUpIn = isSeparateSwiGlu ? INPUT_VARIABLE(2) : INPUT_VARIABLE(1);
    auto wDownIn = isSeparateSwiGlu ? INPUT_VARIABLE(3) : INPUT_VARIABLE(2);
    auto idxIn = isSeparateSwiGlu ? INPUT_VARIABLE(4) : INPUT_VARIABLE(3);
    auto wgtIn = isSeparateSwiGlu ? INPUT_VARIABLE(5) : INPUT_VARIABLE(4);
    NDArray* wUpScaleIn = (isSplitMxfp4 || isSplitNvfp4) ? INPUT_VARIABLE(5) : nullptr;
    NDArray* wDownScaleIn = (isSplitMxfp4 || isSplitNvfp4) ? INPUT_VARIABLE(6) : nullptr;
    NDArray* wUpGlobalIn = isSplitNvfp4 ? INPUT_VARIABLE(7) : nullptr;
    NDArray* wDownGlobalIn = isSplitNvfp4 ? INPUT_VARIABLE(8) : nullptr;
    auto out = OUTPUT_VARIABLE(0);

    REQUIRE_TRUE(xIn->rankOf() >= 2 && xIn->isR(), 0,
                 "moe_indexed_ffn: x must be floating rank >= 2, got rank %i", xIn->rankOf());
    REQUIRE_TRUE(wUpIn->rankOf() == 3 && wDownIn->rankOf() == 3, 0,
                 "moe_indexed_ffn: wUp and wDown must be rank 3");
    if (isSeparateSwiGlu) {
        REQUIRE_TRUE(actKind == 3, 0, "moe_indexed_ffn: 6-input mode requires actKind=3 (SwiGLU)");
        REQUIRE_TRUE(wGateIn->rankOf() == 3, 0, "moe_indexed_ffn: wGate must be rank 3");
    }
    REQUIRE_TRUE(idxIn->rankOf() == xIn->rankOf() && wgtIn->rankOf() == xIn->rankOf(), 0,
                 "moe_indexed_ffn: topkIdx and topkWeights must match x rank (%i)", xIn->rankOf());
    REQUIRE_TRUE(idxIn->dataType() == DataType::INT32 || idxIn->dataType() == DataType::INT64, 0,
                 "moe_indexed_ffn: topkIdx must be INT32 or INT64");
    REQUIRE_TRUE(wgtIn->isR(), 0, "moe_indexed_ffn: topkWeights must be floating");

    const LongType dIn = xIn->sizeAt(-1);
    const LongType numExperts = wUpIn->sizeAt(0);
    const bool isFusedSwiGlu = (!isSeparateSwiGlu && actKind == 3);
    const LongType hExp = isFusedSwiGlu ? (wUpIn->sizeAt(1) / 2) : wUpIn->sizeAt(1);
    const LongType topK = idxIn->sizeAt(-1);
    REQUIRE_TRUE(hExp > 0 && (!isFusedSwiGlu || (wUpIn->sizeAt(1) % 2) == 0), 0,
                 "moe_indexed_ffn: invalid hExp=%lld (wUp dim1=%lld)", (long long)hExp, (long long)wUpIn->sizeAt(1));
    REQUIRE_TRUE(wgtIn->sizeAt(-1) == topK, 0, "moe_indexed_ffn: topkWeights K dim mismatch");
    for (int d = 0; d < xIn->rankOf() - 1; ++d) {
        REQUIRE_TRUE(idxIn->sizeAt(d) == xIn->sizeAt(d) && wgtIn->sizeAt(d) == xIn->sizeAt(d), 0,
                     "moe_indexed_ffn: leading dimensions of topkIdx/topkWeights must match x");
    }
    REQUIRE_TRUE(wDownIn->sizeAt(0) == numExperts && wDownIn->sizeAt(1) == dIn, 0,
                 "moe_indexed_ffn: wDown shape must be [E=%lld, D_in=%lld, ...]",
                 (long long)numExperts, (long long)dIn);
    if (isSeparateSwiGlu) {
        REQUIRE_TRUE(wGateIn->sizeAt(0) == numExperts && wGateIn->sizeAt(1) == hExp, 0,
                     "moe_indexed_ffn: wGate shape must be [E=%lld, H_exp=%lld, ...]",
                     (long long)numExperts, (long long)hExp);
    }

    const bool isGgmlPacked = !isSplitMxfp4 && !isSplitNvfp4 && (wUpIn->dataType() == DataType::UINT8 ||
                                                wDownIn->dataType() == DataType::UINT8 ||
                                                (wGateIn != nullptr && wGateIn->dataType() == DataType::UINT8));
    int gateQuant = -1;
    int upQuant = -1;
    int downQuant = -1;

    if (isSplitNvfp4) {
        const LongType mUp = wUpIn->sizeAt(1);
        const bool upScaleOk = (wUpScaleIn->dataType() == DataType::FLOAT8 || wUpScaleIn->dataType() == DataType::UINT8);
        const bool dnScaleOk = (wDownScaleIn->dataType() == DataType::FLOAT8 || wDownScaleIn->dataType() == DataType::UINT8);
        REQUIRE_TRUE(wUpIn->dataType() == DataType::UINT8 && wDownIn->dataType() == DataType::UINT8 &&
                         upScaleOk && dnScaleOk &&
                         wUpGlobalIn->dataType() == DataType::FLOAT32 &&
                         wDownGlobalIn->dataType() == DataType::FLOAT32,
                     0, "moe_indexed_ffn: split NVFP4 mode requires UINT8 weights, FLOAT8/UINT8 E4M3 scales, and FLOAT32 global scales");
        REQUIRE_TRUE((dIn % 16) == 0 && (hExp % 16) == 0, 0,
                     "moe_indexed_ffn: NVFP4 requires D_in (%lld) and H_exp (%lld) divisible by 16",
                     (long long)dIn, (long long)hExp);
        REQUIRE_TRUE(wUpIn->sizeAt(2) == dIn / 2 && wDownIn->sizeAt(2) == hExp / 2, 0,
                     "moe_indexed_ffn: packed NVFP4 inner dim mismatch");
        REQUIRE_TRUE(wUpScaleIn->rankOf() == 3 && wUpScaleIn->sizeAt(0) == numExperts &&
                         wUpScaleIn->sizeAt(1) == mUp && wUpScaleIn->sizeAt(2) == dIn / 16,
                     0, "moe_indexed_ffn: NVFP4 wUpScale shape mismatch");
        REQUIRE_TRUE(wDownScaleIn->rankOf() == 3 && wDownScaleIn->sizeAt(0) == numExperts &&
                         wDownScaleIn->sizeAt(1) == dIn && wDownScaleIn->sizeAt(2) == hExp / 16,
                     0, "moe_indexed_ffn: NVFP4 wDownScale shape mismatch");
        const bool upGlobalOk = isFusedSwiGlu
                                    ? (wUpGlobalIn->rankOf() == 2 && wUpGlobalIn->sizeAt(0) == numExperts && wUpGlobalIn->sizeAt(1) == 2)
                                    : (wUpGlobalIn->rankOf() == 1 && wUpGlobalIn->sizeAt(0) == numExperts);
        REQUIRE_TRUE(upGlobalOk && wDownGlobalIn->rankOf() == 1 && wDownGlobalIn->sizeAt(0) == numExperts,
                     0, "moe_indexed_ffn: NVFP4 global scale shape mismatch");
    } else if (isSplitMxfp4) {
        REQUIRE_TRUE(actKind <= 2 && wUpIn->dataType() == DataType::UINT8 &&
                         wDownIn->dataType() == DataType::UINT8 &&
                         wUpScaleIn->dataType() == DataType::UINT8 &&
                         wDownScaleIn->dataType() == DataType::UINT8,
                     0, "moe_indexed_ffn: split MXFP4 mode requires 7 inputs with UINT8 packed weights and UE8M0 scales");
        REQUIRE_TRUE((dIn % 32) == 0 && (hExp % 32) == 0, 0,
                     "moe_indexed_ffn: MXFP4 requires D_in (%lld) and H_exp (%lld) divisible by 32",
                     (long long)dIn, (long long)hExp);
        REQUIRE_TRUE(wUpIn->sizeAt(2) == dIn / 2 && wDownIn->sizeAt(2) == hExp / 2, 0,
                     "moe_indexed_ffn: packed MXFP4 inner dim mismatch");
        REQUIRE_TRUE(wUpScaleIn->rankOf() == 3 && wUpScaleIn->sizeAt(0) == numExperts &&
                         wUpScaleIn->sizeAt(1) == hExp && wUpScaleIn->sizeAt(2) == dIn / 32,
                     0, "moe_indexed_ffn: wUpScale shape mismatch");
        REQUIRE_TRUE(wDownScaleIn->rankOf() == 3 && wDownScaleIn->sizeAt(0) == numExperts &&
                         wDownScaleIn->sizeAt(1) == dIn && wDownScaleIn->sizeAt(2) == hExp / 32,
                     0, "moe_indexed_ffn: wDownScale shape mismatch");
    } else if (isGgmlPacked) {
        if (isSeparateSwiGlu) {
            REQUIRE_TRUE(block.numI() >= 5, 0,
                         "moe_indexed_ffn: GGML-packed SwiGLU requires iArgs [actKind, floatOut, gateQ, upQ, downQ]");
            gateQuant = static_cast<int>(INT_ARG(2));
            upQuant = static_cast<int>(INT_ARG(3));
            downQuant = static_cast<int>(INT_ARG(4));
        } else {
            REQUIRE_TRUE(block.numI() >= 4, 0,
                         "moe_indexed_ffn: GGML-packed 1-proj/fused requires iArgs [actKind, floatOut, upQ, downQ]");
            upQuant = static_cast<int>(INT_ARG(2));
            downQuant = static_cast<int>(INT_ARG(3));
            gateQuant = isFusedSwiGlu ? upQuant : -1;
        }
        auto validatePackedOrDense = [&](NDArray* w, int q, LongType logicalK, const char* name) {
            if (q >= 0) {
                const int epb = moeGgmlBlockElems_(q);
                const int bpb = moeGgmlBlockBytes_(q);
                REQUIRE_TRUE(epb > 0 && bpb > 0, 0, "moe_indexed_ffn: unsupported GGML quantType %d for %s", q, name);
                REQUIRE_TRUE(w->dataType() == DataType::UINT8, 0,
                             "moe_indexed_ffn: GGML-packed %s must be UINT8", name);
                REQUIRE_TRUE((logicalK % epb) == 0, 0,
                             "moe_indexed_ffn: %s K=%lld not divisible by block size %d",
                             name, (long long)logicalK, epb);
                const LongType expectedBytes = (logicalK / epb) * bpb;
                REQUIRE_TRUE(w->sizeAt(2) == expectedBytes, 0,
                             "moe_indexed_ffn: %s rowBytes=%lld != expected %lld (q=%d, K=%lld)",
                             name, (long long)w->sizeAt(2), (long long)expectedBytes, q, (long long)logicalK);
            } else {
                REQUIRE_TRUE(w->isR() && w->sizeAt(2) == logicalK, 0,
                             "moe_indexed_ffn: dense %s inner dim mismatch (%lld != %lld)",
                             name, (long long)w->sizeAt(2), (long long)logicalK);
            }
            return Status::OK;
        };
        if (isSeparateSwiGlu) {
            auto st = validatePackedOrDense(wGateIn, gateQuant, dIn, "wGate");
            if (st != Status::OK) return st;
        }
        auto stUp = validatePackedOrDense(wUpIn, upQuant, dIn, "wUp");
        if (stUp != Status::OK) return stUp;
        auto stDn = validatePackedOrDense(wDownIn, downQuant, hExp, "wDown");
        if (stDn != Status::OK) return stDn;
    } else {
        REQUIRE_TRUE(wUpIn->isR() && wDownIn->isR() &&
                         (!isSeparateSwiGlu || wGateIn->isR()),
                     0, "moe_indexed_ffn: dense mode requires floating expert weights");
        REQUIRE_TRUE(wUpIn->sizeAt(2) == dIn && wDownIn->sizeAt(2) == hExp &&
                         (!isSeparateSwiGlu || wGateIn->sizeAt(2) == dIn),
                     0, "moe_indexed_ffn: dense wGate/wUp/wDown inner dim mismatch");
    }

    bool ownX = false, ownWGate = false, ownWUp = false, ownWDown = false, ownIdx = false, ownWgt = false;
    bool ownWUpS = false, ownWDownS = false, ownWUpG = false, ownWDownG = false;
    NDArray* x = llmCompatMakeContig(xIn, ownX);
    NDArray* wGate = llmCompatMakeContig(wGateIn, ownWGate);
    NDArray* wUp = llmCompatMakeContig(wUpIn, ownWUp);
    NDArray* wDown = llmCompatMakeContig(wDownIn, ownWDown);
    NDArray* idx = llmCompatMakeContig(idxIn, ownIdx);
    NDArray* wgt = llmCompatMakeContig(wgtIn, ownWgt);
    NDArray* wUpScale = llmCompatMakeContig(wUpScaleIn, ownWUpS);
    NDArray* wDownScale = llmCompatMakeContig(wDownScaleIn, ownWDownS);
    NDArray* wUpGlobal = llmCompatMakeContig(wUpGlobalIn, ownWUpG);
    NDArray* wDownGlobal = llmCompatMakeContig(wDownGlobalIn, ownWDownG);

    if (isSplitNvfp4) {
        helpers::moeIndexedFfnNvfp4(block.launchContext(), x, wUp, wDown, idx, wgt,
                                    wUpScale, wDownScale, wUpGlobal, wDownGlobal, out, actKind, clampScale);
    } else if (isSplitMxfp4 || (!isGgmlPacked && actKind <= 2 && !isSeparateSwiGlu && wUp->dataType() == wDown->dataType())) {
        helpers::moeIndexedFfn(block.launchContext(), x, wUp, wDown, idx, wgt,
                               wUpScale, wDownScale, out, actKind, clampScale);
    } else {
        helpers::moeIndexedFfnExtended(block.launchContext(), x, wGate, wUp, wDown, idx, wgt,
                                       out, actKind, clampScale, gateQuant, upQuant, downQuant, hExp);
    }

    if (ownWDownG) MmulHelper::deleteTemporary(wDownGlobal);
    if (ownWUpG) MmulHelper::deleteTemporary(wUpGlobal);
    if (ownWDownS) MmulHelper::deleteTemporary(wDownScale);
    if (ownWUpS) MmulHelper::deleteTemporary(wUpScale);
    if (ownWgt) MmulHelper::deleteTemporary(wgt);
    if (ownIdx) MmulHelper::deleteTemporary(idx);
    if (ownWDown) MmulHelper::deleteTemporary(wDown);
    if (ownWUp) MmulHelper::deleteTemporary(wUp);
    if (ownWGate) MmulHelper::deleteTemporary(wGate);
    if (ownX) MmulHelper::deleteTemporary(x);
    return Status::OK;
}

DECLARE_TYPES(moe_indexed_ffn) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_FLOATS, UINT8})
        ->setAllowedInputTypes(2, {ALL_FLOATS, UINT8})
        ->setAllowedInputTypes(3, {ALL_FLOATS, UINT8, INT32, INT64})
        ->setAllowedInputTypes(4, {ALL_FLOATS, INT32, INT64})
        ->setAllowedInputTypes(5, {ALL_FLOATS, UINT8, FLOAT8})
        ->setAllowedInputTypes(6, {ALL_FLOATS, UINT8, FLOAT8})
        ->setAllowedInputTypes(7, {FLOAT32})
        ->setAllowedInputTypes(8, {FLOAT32})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(moe_indexed_ffn) {
    auto xShape = inputShape->at(0);
    const int rank = shape::rank(xShape);
    REQUIRE_TRUE(rank >= 2, 0, "moe_indexed_ffn: x must have rank >= 2");
    const int floatOut = block.numI() > 1 ? INT_ARG(1) : 0;
    const DataType outType = (floatOut == 1) ? DataType::FLOAT32 : ArrayOptions::dataType(xShape);
    std::vector<LongType> outDims(rank);
    for (int d = 0; d < rank; ++d) outDims[d] = shape::sizeAt(xShape, d);
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outType, 'c', outDims));
}
#endif

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_clamped_squared_relu)
CUSTOM_OP_IMPL(clamped_squared_relu, 1, 1, true, -2, 0) {
    auto xIn = INPUT_VARIABLE(0);
    auto out = OUTPUT_VARIABLE(0);
    const float clampScale = block.numT() > 0 ? static_cast<float>(T_ARG(0)) : 16.0f;
    REQUIRE_TRUE(xIn->isR() && out->isR(), 0, "clamped_squared_relu: input and output must be floating");
    bool ownX = false;
    NDArray* x = llmCompatMakeContig(xIn, ownX);
    helpers::clampedSquaredRelu(block.launchContext(), x, out, clampScale);
    if (ownX) MmulHelper::deleteTemporary(x);
    return Status::OK;
}

DECLARE_TYPES(clamped_squared_relu) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(clamped_squared_relu) {
    auto xShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(xShape), 'c', shape::rank(xShape), shape::shapeOf(xShape)));
}
#endif

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_wide_stream_read_rms_norm)
static DataType wideStreamDecodeOutDtype(int code, DataType fallback) {
    if (code == 1) return DataType::FLOAT32;
    if (code == 2) return DataType::HALF;
    if (code == 3) return DataType::BFLOAT16;
    return fallback;
}

CUSTOM_OP_IMPL(wide_stream_read_rms_norm, 3, 1, false, -2, -2) {
    auto sIn = INPUT_VARIABLE(0);
    auto rwIn = INPUT_VARIABLE(1);
    auto nwIn = INPUT_VARIABLE(2);
    auto out = OUTPUT_VARIABLE(0);
    const float eps = block.numT() > 0 ? static_cast<float>(T_ARG(0)) : 1e-5f;

    REQUIRE_TRUE(sIn->rankOf() >= 2 && sIn->isR() && rwIn->isR() && nwIn->isR() && out->isR(), 0,
                 "wide_stream_read_rms_norm: invalid input/output ranks or dtypes");
    REQUIRE_TRUE(rwIn->lengthOf() == sIn->sizeAt(-2) && nwIn->lengthOf() == sIn->sizeAt(-1), 0,
                 "wide_stream_read_rms_norm: readW/normW length mismatch");

    bool ownS = false, ownRw = false, ownNw = false;
    NDArray* s = llmCompatMakeContig(sIn, ownS);
    NDArray* rw = llmCompatMakeContig(rwIn, ownRw);
    NDArray* nw = llmCompatMakeContig(nwIn, ownNw);

    helpers::wideStreamReadRmsNorm(block.launchContext(), s, rw, nw, out, eps);

    if (ownNw) MmulHelper::deleteTemporary(nw);
    if (ownRw) MmulHelper::deleteTemporary(rw);
    if (ownS) MmulHelper::deleteTemporary(s);
    return Status::OK;
}

DECLARE_TYPES(wide_stream_read_rms_norm) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_FLOATS})
        ->setAllowedInputTypes(2, {ALL_FLOATS})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(wide_stream_read_rms_norm) {
    auto sShape = inputShape->at(0);
    const int rank = shape::rank(sShape);
    REQUIRE_TRUE(rank >= 2, 0, "wide_stream_read_rms_norm: streams must have rank >= 2");
    const int dtypeCode = block.numI() > 0 ? INT_ARG(0) : 0;
    const DataType outType = wideStreamDecodeOutDtype(dtypeCode, ArrayOptions::dataType(sShape));
    std::vector<LongType> outDims;
    outDims.reserve(rank - 1);
    for (int d = 0; d < rank - 2; ++d) outDims.push_back(shape::sizeAt(sShape, d));
    outDims.push_back(shape::sizeAt(sShape, rank - 1));
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outType, 'c', outDims));
}
#endif

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_wide_stream_mix_write)
CUSTOM_OP_IMPL(wide_stream_mix_write, 4, 1, false, 0, 0) {
    auto sIn = INPUT_VARIABLE(0);
    auto mIn = INPUT_VARIABLE(1);
    auto wIn = INPUT_VARIABLE(2);
    auto uIn = INPUT_VARIABLE(3);
    auto out = OUTPUT_VARIABLE(0);

    REQUIRE_TRUE(sIn->rankOf() >= 2 && uIn->rankOf() == sIn->rankOf() - 1, 0,
                 "wide_stream_mix_write: rank mismatch");
    const LongType S = sIn->sizeAt(-2);
    const LongType H = sIn->sizeAt(-1);
    REQUIRE_TRUE(mIn->rankOf() == 2 && mIn->sizeAt(0) == S && mIn->sizeAt(1) == S &&
                     wIn->lengthOf() == S && uIn->sizeAt(-1) == H,
                 0, "wide_stream_mix_write: shape mismatch");

    bool ownS = false, ownM = false, ownW = false, ownU = false;
    NDArray* s = llmCompatMakeContig(sIn, ownS);
    NDArray* m = llmCompatMakeContig(mIn, ownM);
    NDArray* w = llmCompatMakeContig(wIn, ownW);
    NDArray* u = llmCompatMakeContig(uIn, ownU);

    helpers::wideStreamMixWrite(block.launchContext(), s, m, w, u, out);

    if (ownU) MmulHelper::deleteTemporary(u);
    if (ownW) MmulHelper::deleteTemporary(w);
    if (ownM) MmulHelper::deleteTemporary(m);
    if (ownS) MmulHelper::deleteTemporary(s);
    return Status::OK;
}

DECLARE_TYPES(wide_stream_mix_write) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_FLOATS})
        ->setAllowedInputTypes(2, {ALL_FLOATS})
        ->setAllowedInputTypes(3, {ALL_FLOATS})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(wide_stream_mix_write) {
    auto sShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(sShape), 'c', shape::rank(sShape), shape::shapeOf(sShape)));
}
#endif

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_dsa_lightning_indexer)
CUSTOM_OP_IMPL(dsa_lightning_indexer, 6, 2, false, -2, -2) {
    auto qIn = INPUT_VARIABLE(0);
    auto kIn = INPUT_VARIABLE(1);
    auto wIn = INPUT_VARIABLE(2);
    auto pastIn = INPUT_VARIABLE(3);
    auto maskIn = INPUT_VARIABLE(4);
    auto posIn = INPUT_VARIABLE(5);
    auto kOut = OUTPUT_VARIABLE(0);
    auto effOut = OUTPUT_VARIABLE(1);

    const int topK = block.numI() > 0 ? INT_ARG(0) : 0;
    const bool inPlaceCache = block.numI() > 1 && INT_ARG(1) == 1;
    const float wScale = block.numT() > 0 ? static_cast<float>(T_ARG(0)) : 1.0f;
    const float maskFill = block.numT() > 1 ? static_cast<float>(T_ARG(1)) : -1.0e9f;

    REQUIRE_TRUE(qIn->rankOf() == 4 && kIn->rankOf() == 3 && wIn->rankOf() == 3 &&
                     pastIn->rankOf() == 3 && maskIn->rankOf() == 4,
                 0, "dsa_lightning_indexer: invalid input ranks");
    const bool packedInt8Cache = (pastIn->dataType() == DataType::INT8 || pastIn->dataType() == DataType::UINT8);
    const LongType expectedPastWidth = packedInt8Cache ? (qIn->sizeAt(3) + 4) : qIn->sizeAt(3);
    REQUIRE_TRUE(pastIn->sizeAt(2) == expectedPastWidth, 0,
                 "dsa_lightning_indexer: pastQsaKCache last dim must equal Didx (float) or Didx+4 (packed INT8/UINT8)");
    REQUIRE_TRUE(posIn->dataType() == DataType::INT32 || posIn->dataType() == DataType::INT64, 0,
                 "dsa_lightning_indexer: cachePosition must be INT32 or INT64");

    bool ownQ = false, ownK = false, ownW = false, ownPast = false, ownMask = false, ownPos = false;
    NDArray* q = llmCompatMakeContig(qIn, ownQ);
    NDArray* k = llmCompatMakeContig(kIn, ownK);
    NDArray* w = llmCompatMakeContig(wIn, ownW);
    NDArray* past = llmCompatMakeContig(pastIn, ownPast);
    REQUIRE_TRUE(!inPlaceCache || !ownPast, 0,
                 "dsa_lightning_indexer: inPlaceCache=1 requires contiguous C-order pastQsaKCache");
    NDArray* mask = llmCompatMakeContig(maskIn, ownMask);
    if (mask->dataType() != DataType::FLOAT32) {
        NDArray* castMask = mask->cast(DataType::FLOAT32);
        if (ownMask) MmulHelper::deleteTemporary(mask);
        mask = castMask;
        ownMask = true;
    }
    NDArray* pos = llmCompatMakeContig(posIn, ownPos);

    helpers::dsaLightningIndexer(block.launchContext(), q, k, w, past, mask, pos,
                                 inPlaceCache ? past : kOut, effOut, topK, wScale, maskFill);

    if (ownPos) MmulHelper::deleteTemporary(pos);
    if (ownMask) MmulHelper::deleteTemporary(mask);
    if (ownPast) MmulHelper::deleteTemporary(past);
    if (ownW) MmulHelper::deleteTemporary(w);
    if (ownK) MmulHelper::deleteTemporary(k);
    if (ownQ) MmulHelper::deleteTemporary(q);
    return Status::OK;
}

DECLARE_TYPES(dsa_lightning_indexer) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_FLOATS})
        ->setAllowedInputTypes(2, {ALL_FLOATS})
        ->setAllowedInputTypes(3, {ALL_FLOATS, INT8, UINT8})
        ->setAllowedInputTypes(4, {ALL_FLOATS})
        ->setAllowedInputTypes(5, {INT32, INT64})
        ->setAllowedOutputTypes(0, {ALL_FLOATS, INT8, UINT8})
        ->setAllowedOutputTypes(1, {FLOAT32})
        ->addTraits(OP_TRAIT_FULLY_WRITING);
    // Round 155B: When iArg(1) == 1 (inPlaceCache), input 3 (past_qsa_k_cache [B, Tk, Didx]) is
    // updated directly in place at [cachePos .. cachePos + Tq) — caller-owned state like KV caches,
    // avoiding 2x full-cache (33.55 MB/layer at 131K) copies per decode token.
    getOpDescriptor()->addInputWrites({3}, {{3, 3}, {5, 0}});
    getOpDescriptor()->setInputWritesArgumentGate(1, 1);
    getOpDescriptor()->addCallerOwnedStateWrite(6, {3});
}

DECLARE_SHAPE_FN(dsa_lightning_indexer) {
    auto qShape = inputShape->at(0);
    auto pastShape = inputShape->at(3);
    const LongType B = shape::sizeAt(qShape, 0);
    const LongType Tq = shape::sizeAt(qShape, 1);
    const LongType Tk = shape::sizeAt(pastShape, 1);
    const LongType Didx = shape::sizeAt(pastShape, 2);
    const bool inPlaceCache = block.numI() > 1 && INT_ARG(1) == 1;
    auto kOutShape = inPlaceCache
        ? ConstantShapeHelper::getInstance().createShapeInfo(
            ArrayOptions::dataType(pastShape), 'c', {1})
        : ConstantShapeHelper::getInstance().createShapeInfo(
            ArrayOptions::dataType(pastShape), 'c', {B, Tk, Didx});
    auto effShape = ConstantShapeHelper::getInstance().createShapeInfo(
        DataType::FLOAT32, 'c', {B, 1, Tq, Tk});
    return SHAPELIST(kOutShape, effShape);
}
#endif

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_qsa_block_indexer)
CUSTOM_OP_IMPL(qsa_block_indexer, 7, 2, false, -2, -2) {
    auto qIn = INPUT_VARIABLE(0);
    auto kRawIn = INPUT_VARIABLE(1);
    auto kNormIn = INPUT_VARIABLE(2);
    auto pastIn = INPUT_VARIABLE(3);
    auto maskIn = INPUT_VARIABLE(4);
    auto cachePosIn = INPUT_VARIABLE(5);
    auto posOffIn = INPUT_VARIABLE(6);
    auto kOut = OUTPUT_VARIABLE(0);
    auto effOut = OUTPUT_VARIABLE(1);

    const int topKBlocks = block.numI() > 0 ? static_cast<int>(INT_ARG(0)) : 0;
    const bool inPlaceCache = block.numI() > 1 && INT_ARG(1) == 1;
    const int compressRatio = block.numI() > 2 && INT_ARG(2) > 0 ? static_cast<int>(INT_ARG(2)) : 1;
    const int ropeType = block.numI() > 3 ? static_cast<int>(INT_ARG(3)) : -1;
    const int rotaryDim = block.numI() > 4 ? static_cast<int>(INT_ARG(4)) : 0;
    const bool hasKNorm = block.numI() > 5 && INT_ARG(5) != 0;
    // Round 185: compactBlocks=1 emits INT32 [B, Tq, max(1, topKBlocks)] ascending block indices
    // (-2 at index 0 = dense causal) instead of a dense FLOAT32 [B, 1, Tq, Tk] mask, and never reads maskIn.
    const bool compactBlocks = block.numI() > 6 && INT_ARG(6) != 0;

    const float scale = block.numT() > 0 ? static_cast<float>(T_ARG(0)) : 1.0f;
    const float maskFill = block.numT() > 1 ? static_cast<float>(T_ARG(1)) : -1.0e9f;
    const float ropeFreqBase = block.numT() > 2 ? static_cast<float>(T_ARG(2)) : 10000.0f;
    const float normEps = block.numT() > 3 ? static_cast<float>(T_ARG(3)) : 1.0e-6f;

    REQUIRE_TRUE(qIn->rankOf() == 4 && kRawIn->rankOf() == 3 &&
                     pastIn->rankOf() == 3 && (compactBlocks || maskIn->rankOf() == 4),
                 0, "qsa_block_indexer: invalid input ranks");
    REQUIRE_TRUE(cachePosIn->dataType() == DataType::INT32 || cachePosIn->dataType() == DataType::INT64, 0,
                 "qsa_block_indexer: cachePosition must be INT32 or INT64");
    REQUIRE_TRUE(posOffIn->dataType() == DataType::INT32 || posOffIn->dataType() == DataType::INT64, 0,
                 "qsa_block_indexer: positionOffset must be INT32 or INT64");

    bool ownQ = false, ownK = false, ownKNorm = false, ownPast = false, ownMask = false, ownCachePos = false, ownPosOff = false;
    NDArray* q = llmCompatMakeContig(qIn, ownQ);
    NDArray* kRaw = llmCompatMakeContig(kRawIn, ownK);
    NDArray* kNorm = llmCompatMakeContig(kNormIn, ownKNorm);
    NDArray* past = llmCompatMakeContig(pastIn, ownPast);
    REQUIRE_TRUE(!inPlaceCache || !ownPast, 0,
                 "qsa_block_indexer: inPlaceCache=1 requires contiguous C-order pastQsaKCache");
    NDArray* mask = compactBlocks ? maskIn : llmCompatMakeContig(maskIn, ownMask);
    if (!compactBlocks && mask->dataType() != DataType::FLOAT32) {
        NDArray* castMask = mask->cast(DataType::FLOAT32);
        if (ownMask) MmulHelper::deleteTemporary(mask);
        mask = castMask;
        ownMask = true;
    }
    NDArray* cachePos = llmCompatMakeContig(cachePosIn, ownCachePos);
    NDArray* posOff = llmCompatMakeContig(posOffIn, ownPosOff);

    helpers::qsaBlockIndexer(block.launchContext(), q, kRaw, kNorm, past, mask, cachePos, posOff,
                             inPlaceCache ? past : kOut, effOut,
                             topKBlocks, compressRatio, ropeType, rotaryDim, hasKNorm,
                             scale, maskFill, ropeFreqBase, normEps);

    if (ownPosOff) MmulHelper::deleteTemporary(posOff);
    if (ownCachePos) MmulHelper::deleteTemporary(cachePos);
    if (ownMask) MmulHelper::deleteTemporary(mask);
    if (ownPast) MmulHelper::deleteTemporary(past);
    if (ownKNorm) MmulHelper::deleteTemporary(kNorm);
    if (ownK) MmulHelper::deleteTemporary(kRaw);
    if (ownQ) MmulHelper::deleteTemporary(q);
    return Status::OK;
}

DECLARE_TYPES(qsa_block_indexer) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_FLOATS})
        ->setAllowedInputTypes(2, {ALL_FLOATS})
        ->setAllowedInputTypes(3, {ALL_FLOATS})
        ->setAllowedInputTypes(4, {ALL_FLOATS})
        ->setAllowedInputTypes(5, {INT32, INT64})
        ->setAllowedInputTypes(6, {INT32, INT64})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->setAllowedOutputTypes(1, {FLOAT32, INT32})
        ->addTraits(OP_TRAIT_FULLY_WRITING);
    // Round 174: When iArg(1) == 1 (inPlaceCache), input 3 (past_qsa_k_cache [B, Tk, Didx]) is
    // updated directly in place at [cachePos .. cachePos + Tq) — caller-owned state like KV caches.
    getOpDescriptor()->addInputWrites({3}, {{3, 3}, {5, 0}});
    getOpDescriptor()->setInputWritesArgumentGate(1, 1);
    getOpDescriptor()->addCallerOwnedStateWrite(7, {3});
}

DECLARE_SHAPE_FN(qsa_block_indexer) {
    auto qShape = inputShape->at(0);
    auto pastShape = inputShape->at(3);
    const LongType B = shape::sizeAt(qShape, 0);
    const LongType Tq = shape::sizeAt(qShape, 1);
    const LongType Tk = shape::sizeAt(pastShape, 1);
    const LongType Didx = shape::sizeAt(pastShape, 2);
    const int topKBlocks = block.numI() > 0 ? static_cast<int>(INT_ARG(0)) : 0;
    const bool inPlaceCache = block.numI() > 1 && INT_ARG(1) == 1;
    const bool compactBlocks = block.numI() > 6 && INT_ARG(6) != 0;
    auto kOutShape = inPlaceCache
        ? ConstantShapeHelper::getInstance().createShapeInfo(
            ArrayOptions::dataType(pastShape), 'c', {1})
        : ConstantShapeHelper::getInstance().createShapeInfo(
            ArrayOptions::dataType(pastShape), 'c', {B, Tk, Didx});
    auto effShape = compactBlocks
        ? ConstantShapeHelper::getInstance().createShapeInfo(
            DataType::INT32, 'c', {B, Tq, static_cast<LongType>(topKBlocks > 0 ? topKBlocks : 1)})
        : ConstantShapeHelper::getInstance().createShapeInfo(
            DataType::FLOAT32, 'c', {B, 1, Tq, Tk});
    return SHAPELIST(kOutShape, effShape);
}
#endif

#if NOT_EXCLUDED(OP_gdp_prepare_inputs)
CUSTOM_OP_IMPL(gdp_prepare_inputs, 5, 5, false, -2, -2) {
    auto convIn = INPUT_VARIABLE(0);
    auto betaIn = INPUT_VARIABLE(1);
    auto alphaIn = INPUT_VARIABLE(2);
    auto dtBiasIn = INPUT_VARIABLE(3);
    auto ssmAIn = INPUT_VARIABLE(4);
    auto qOut = OUTPUT_VARIABLE(0);
    auto kOut = OUTPUT_VARIABLE(1);
    auto vOut = OUTPUT_VARIABLE(2);
    auto betaOut = OUTPUT_VARIABLE(3);
    auto gOut = OUTPUT_VARIABLE(4);

    const int H = block.numI() > 0 ? static_cast<int>(INT_ARG(0)) : static_cast<int>(alphaIn->sizeAt(2));
    const int Dk = block.numI() > 1 ? static_cast<int>(INT_ARG(1)) : 128;
    const int Dv = block.numI() > 2 ? static_cast<int>(INT_ARG(2)) : Dk;
    const int r = block.numI() > 3 ? static_cast<int>(INT_ARG(3)) : 1;
    const float l2Eps = block.numT() > 0 ? static_cast<float>(T_ARG(0)) : 1e-6f;
    const float ssmDecayMin = block.numT() > 1 ? static_cast<float>(T_ARG(1)) : 0.0f;

    REQUIRE_TRUE(convIn->rankOf() == 3, 0, "gdp_prepare_inputs: convOut must be rank-3 [B, L, C]");
    REQUIRE_TRUE(H > 0 && Dk > 0 && Dv > 0 && r > 0, 0, "gdp_prepare_inputs: H, Dk, Dv, r must be > 0");
    const LongType expectedC = static_cast<LongType>(H) * Dk + static_cast<LongType>(r) * H * (Dk + Dv);
    REQUIRE_TRUE(convIn->sizeAt(2) == expectedC, 0,
                 "gdp_prepare_inputs: convOut last dim %lld != expected %lld",
                 static_cast<long long>(convIn->sizeAt(2)), static_cast<long long>(expectedC));

    bool ownConv = false, ownBeta = false, ownAlpha = false, ownDt = false, ownA = false;
    NDArray* conv = llmCompatMakeContig(convIn, ownConv);
    NDArray* beta = llmCompatMakeContig(betaIn, ownBeta);
    NDArray* alpha = llmCompatMakeContig(alphaIn, ownAlpha);
    NDArray* dtBias = llmCompatMakeContig(dtBiasIn, ownDt);
    NDArray* ssmA = llmCompatMakeContig(ssmAIn, ownA);

    helpers::gdpPrepareInputs(block.launchContext(), conv, beta, alpha, dtBias, ssmA,
                              qOut, kOut, vOut, betaOut, gOut, H, Dk, Dv, r, l2Eps, ssmDecayMin);

    if (ownA) MmulHelper::deleteTemporary(ssmA);
    if (ownDt) MmulHelper::deleteTemporary(dtBias);
    if (ownAlpha) MmulHelper::deleteTemporary(alpha);
    if (ownBeta) MmulHelper::deleteTemporary(beta);
    if (ownConv) MmulHelper::deleteTemporary(conv);
    return Status::OK;
}

DECLARE_TYPES(gdp_prepare_inputs) {
    getOpDescriptor()
        ->setAllowedInputTypes({ALL_FLOATS})
        ->setAllowedOutputTypes({FLOAT32})
        ->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(gdp_prepare_inputs) {
    auto convShape = inputShape->at(0);
    auto alphaShape = inputShape->at(2);
    const LongType B = shape::sizeAt(convShape, 0);
    const LongType L = shape::sizeAt(convShape, 1);
    const LongType H = block.numI() > 0 ? INT_ARG(0) : shape::sizeAt(alphaShape, 2);
    const LongType Dk = block.numI() > 1 ? INT_ARG(1) : 128;
    const LongType Dv = block.numI() > 2 ? INT_ARG(2) : Dk;
    const LongType r = block.numI() > 3 ? INT_ARG(3) : 1;
    const LongType LR = L * r;
    auto& csh = ConstantShapeHelper::getInstance();
    return SHAPELIST(
        csh.createShapeInfo(DataType::FLOAT32, 'c', {B, LR, H, Dk}),
        csh.createShapeInfo(DataType::FLOAT32, 'c', {B, LR, H, Dk}),
        csh.createShapeInfo(DataType::FLOAT32, 'c', {B, LR, H, Dv}),
        csh.createShapeInfo(DataType::FLOAT32, 'c', {B, LR, H}),
        csh.createShapeInfo(DataType::FLOAT32, 'c', {B, LR, H}));
}
#endif

#if NOT_EXCLUDED(OP_gdp_gated_rms_norm)
CUSTOM_OP_IMPL(gdp_gated_rms_norm, 3, 1, false, -2, -2) {
    auto gdrIn = INPUT_VARIABLE(0);
    auto gateIn = INPUT_VARIABLE(1);
    auto normIn = INPUT_VARIABLE(2);
    auto out = OUTPUT_VARIABLE(0);

    const int r = block.numI() > 0 ? static_cast<int>(INT_ARG(0)) : 1;
    const float eps = block.numT() > 0 ? static_cast<float>(T_ARG(0)) : 1e-5f;

    REQUIRE_TRUE(gdrIn->rankOf() == 4, 0, "gdp_gated_rms_norm: gdrOut must be rank-4 [B, L*r, H, Dv]");
    REQUIRE_TRUE(gateIn->rankOf() == 3, 0, "gdp_gated_rms_norm: gateLin must be rank-3 [B, L, H*Dv]");
    REQUIRE_TRUE(r > 0, 0, "gdp_gated_rms_norm: r must be > 0");
    REQUIRE_TRUE(gdrIn->sizeAt(0) == gateIn->sizeAt(0) && gdrIn->sizeAt(1) == gateIn->sizeAt(1) * r, 0,
                 "gdp_gated_rms_norm: gdrOut [B, L*r] mismatch with gateLin [B, L] and r=%d", r);
    REQUIRE_TRUE(gdrIn->sizeAt(2) * gdrIn->sizeAt(3) == gateIn->sizeAt(2), 0,
                 "gdp_gated_rms_norm: H*Dv mismatch");

    bool ownGdr = false, ownGate = false, ownNorm = false;
    NDArray* gdr = llmCompatMakeContig(gdrIn, ownGdr);
    NDArray* gate = llmCompatMakeContig(gateIn, ownGate);
    NDArray* norm = llmCompatMakeContig(normIn, ownNorm);

    helpers::gdpGatedRmsNorm(block.launchContext(), gdr, gate, norm, out, r, eps);

    if (ownNorm) MmulHelper::deleteTemporary(norm);
    if (ownGate) MmulHelper::deleteTemporary(gate);
    if (ownGdr) MmulHelper::deleteTemporary(gdr);
    return Status::OK;
}

DECLARE_TYPES(gdp_gated_rms_norm) {
    getOpDescriptor()
        ->setAllowedInputTypes({ALL_FLOATS})
        ->setAllowedOutputTypes({ALL_FLOATS})
        ->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(gdp_gated_rms_norm) {
    auto gateShape = inputShape->at(1);
    const LongType outDtypeCode = block.numI() > 1 ? INT_ARG(1) : 0;
    DataType outDt = ArrayOptions::dataType(gateShape);
    if (outDtypeCode == 1) outDt = DataType::HALF;
    else if (outDtypeCode == 2) outDt = DataType::BFLOAT16;
    else if (outDtypeCode == 3) outDt = DataType::FLOAT32;
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        outDt, 'c', {shape::sizeAt(gateShape, 0), shape::sizeAt(gateShape, 1), shape::sizeAt(gateShape, 2)}));
}
#endif

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_grouped_rms_norm)
CUSTOM_OP_IMPL(grouped_rms_norm, 2, 1, false, -2, -2) {
    auto xIn = INPUT_VARIABLE(0);
    auto wIn = INPUT_VARIABLE(1);
    auto out = OUTPUT_VARIABLE(0);

    REQUIRE_TRUE(block.numI() >= 1, 0, "grouped_rms_norm: iArg 0 (hc) is required");
    const int hc = static_cast<int>(INT_ARG(0));
    const float eps = block.numT() > 0 ? static_cast<float>(T_ARG(0)) : 1e-5f;

    REQUIRE_TRUE(xIn->rankOf() >= 1 && xIn->isR() && wIn->isR() && out->isR(), 0,
                 "grouped_rms_norm: invalid input/output ranks or dtypes");
    const LongType hcD = xIn->sizeAt(-1);
    REQUIRE_TRUE(hc > 0 && hcD > 0 && (hcD % hc) == 0, 0,
                 "grouped_rms_norm: last dim %lld must be divisible by hc=%d", (long long)hcD, hc);
    REQUIRE_TRUE(wIn->lengthOf() == hcD, 0,
                 "grouped_rms_norm: weight length %lld != last dim %lld",
                 (long long)wIn->lengthOf(), (long long)hcD);

    bool ownX = false, ownW = false;
    NDArray* x = llmCompatMakeContig(xIn, ownX);
    NDArray* w = llmCompatMakeContig(wIn, ownW);

    helpers::groupedRmsNorm(block.launchContext(), x, w, out, hc, eps);

    if (ownW) MmulHelper::deleteTemporary(w);
    if (ownX) MmulHelper::deleteTemporary(x);
    return Status::OK;
}

DECLARE_TYPES(grouped_rms_norm) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_FLOATS})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(grouped_rms_norm) {
    auto xShape = inputShape->at(0);
    const int rank = shape::rank(xShape);
    REQUIRE_TRUE(rank >= 1, 0, "grouped_rms_norm: input must have rank >= 1");
    const int dtypeCode = block.numI() > 1 ? static_cast<int>(INT_ARG(1)) : 0;
    const DataType outType = wideStreamDecodeOutDtype(dtypeCode, ArrayOptions::dataType(xShape));
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        outType, 'c', rank, shape::shapeOf(xShape)));
}
#endif

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_hc_gated_mean)
CUSTOM_OP_IMPL(hc_gated_mean, 2, 1, false, 0, -2) {
    auto xnIn = INPUT_VARIABLE(0);
    auto gateIn = INPUT_VARIABLE(1);
    auto out = OUTPUT_VARIABLE(0);

    REQUIRE_TRUE(block.numI() >= 1, 0, "hc_gated_mean: iArg 0 (hc) is required");
    const int hc = static_cast<int>(INT_ARG(0));

    REQUIRE_TRUE(xnIn->rankOf() >= 1 && gateIn->rankOf() == xnIn->rankOf() &&
                     xnIn->isR() && gateIn->isR() && out->isR(),
                 0, "hc_gated_mean: invalid input/output ranks or dtypes");
    const LongType hcD = xnIn->sizeAt(-1);
    REQUIRE_TRUE(hc > 0 && hcD > 0 && (hcD % hc) == 0, 0,
                 "hc_gated_mean: last dim %lld must be divisible by hc=%d", (long long)hcD, hc);
    REQUIRE_TRUE(xnIn->lengthOf() == gateIn->lengthOf() && gateIn->sizeAt(-1) == hcD, 0,
                 "hc_gated_mean: xn and gate shape mismatch");

    bool ownXn = false, ownGate = false;
    NDArray* xn = llmCompatMakeContig(xnIn, ownXn);
    NDArray* gate = llmCompatMakeContig(gateIn, ownGate);

    helpers::hcGatedMean(block.launchContext(), xn, gate, out, hc);

    if (ownGate) MmulHelper::deleteTemporary(gate);
    if (ownXn) MmulHelper::deleteTemporary(xn);
    return Status::OK;
}

DECLARE_TYPES(hc_gated_mean) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_FLOATS})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(hc_gated_mean) {
    auto xnShape = inputShape->at(0);
    const int rank = shape::rank(xnShape);
    REQUIRE_TRUE(rank >= 1, 0, "hc_gated_mean: input must have rank >= 1");
    REQUIRE_TRUE(block.numI() >= 1, 0, "hc_gated_mean: iArg 0 (hc) is required");
    const LongType hc = INT_ARG(0);
    const LongType hcD = shape::sizeAt(xnShape, -1);
    REQUIRE_TRUE(hc > 0 && (hcD % hc) == 0, 0, "hc_gated_mean: last dim must be divisible by hc");
    const int dtypeCode = block.numI() > 1 ? static_cast<int>(INT_ARG(1)) : 0;
    const DataType outType = wideStreamDecodeOutDtype(dtypeCode, ArrayOptions::dataType(xnShape));
    std::vector<LongType> outDims(rank);
    for (int d = 0; d < rank - 1; ++d) outDims[d] = shape::sizeAt(xnShape, d);
    outDims[rank - 1] = hcD / hc;
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outType, 'c', outDims));
}
#endif

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_hc_combine)
CUSTOM_OP_IMPL(hc_combine, 2, 1, false, 0, -2) {
    REQUIRE_TRUE(block.width() == 2 || block.width() == 3, 0,
                 "hc_combine: expected 2 or 3 inputs (residual, blockOut, optional inject), got %d",
                 block.width());
    REQUIRE_TRUE(block.numI() >= 1, 0, "hc_combine: iArg 0 (hc) is required");
    const int hc = static_cast<int>(INT_ARG(0));

    auto resIn = INPUT_VARIABLE(0);
    auto blkIn = INPUT_VARIABLE(1);
    NDArray* injIn = (block.width() >= 3) ? INPUT_VARIABLE(2) : nullptr;
    auto out = OUTPUT_VARIABLE(0);

    REQUIRE_TRUE(resIn->rankOf() >= 1 && blkIn->rankOf() == resIn->rankOf() &&
                     resIn->isR() && blkIn->isR() && out->isR(),
                 0, "hc_combine: invalid input/output ranks or dtypes");
    const LongType hcD = resIn->sizeAt(-1);
    REQUIRE_TRUE(hc > 0 && hcD > 0 && (hcD % hc) == 0, 0,
                 "hc_combine: last dim %lld must be divisible by hc=%d", (long long)hcD, hc);
    const LongType D = hcD / hc;
    const LongType numTokens = resIn->lengthOf() / hcD;
    REQUIRE_TRUE(blkIn->sizeAt(-1) == D && blkIn->lengthOf() == numTokens * D, 0,
                 "hc_combine: blockOut shape mismatch");
    if (injIn != nullptr) {
        REQUIRE_TRUE(injIn->isR() && injIn->sizeAt(-1) == hc && injIn->lengthOf() == numTokens * hc, 0,
                     "hc_combine: inject shape mismatch");
    }

    bool ownRes = false, ownBlk = false, ownInj = false;
    NDArray* res = llmCompatMakeContig(resIn, ownRes);
    NDArray* blk = llmCompatMakeContig(blkIn, ownBlk);
    NDArray* inj = (injIn != nullptr) ? llmCompatMakeContig(injIn, ownInj) : nullptr;

    helpers::hcCombine(block.launchContext(), res, blk, inj, out, hc);

    if (ownInj) MmulHelper::deleteTemporary(inj);
    if (ownBlk) MmulHelper::deleteTemporary(blk);
    if (ownRes) MmulHelper::deleteTemporary(res);
    return Status::OK;
}

DECLARE_TYPES(hc_combine) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_FLOATS})
        ->setAllowedInputTypes(2, {ALL_FLOATS})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(hc_combine) {
    auto resShape = inputShape->at(0);
    const int rank = shape::rank(resShape);
    REQUIRE_TRUE(rank >= 1, 0, "hc_combine: residual must have rank >= 1");
    const int dtypeCode = block.numI() > 1 ? static_cast<int>(INT_ARG(1)) : 0;
    const DataType outType = wideStreamDecodeOutDtype(dtypeCode, ArrayOptions::dataType(resShape));
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        outType, 'c', rank, shape::shapeOf(resShape)));
}
#endif

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_dflash_grouped_conv)
CUSTOM_OP_IMPL(dflash_grouped_conv, 3, 1, false, 0, 3) {
    auto xIn = INPUT_VARIABLE(0);
    auto deltaIn = INPUT_VARIABLE(1);
    auto baseIn = INPUT_VARIABLE(2);
    auto out = OUTPUT_VARIABLE(0);

    REQUIRE_TRUE(block.numI() >= 3, 0, "dflash_grouped_conv: iArgs [blockSize, groupSize, taps] required");
    const int blockSize = static_cast<int>(INT_ARG(0));
    const int groupSize = static_cast<int>(INT_ARG(1));
    const int taps = static_cast<int>(INT_ARG(2));

    REQUIRE_TRUE(xIn->rankOf() == 3 && deltaIn->rankOf() == 4 && baseIn->rankOf() == 2, 0,
                 "dflash_grouped_conv: expected x[B,S,D], delta[B,S,taps,G], base[taps,D]");
    const LongType B = xIn->sizeAt(0);
    const LongType S = xIn->sizeAt(1);
    const LongType D = xIn->sizeAt(2);
    REQUIRE_TRUE(blockSize > 0 && groupSize > 0 && taps > 0 && (D % groupSize) == 0, 0,
                 "dflash_grouped_conv: invalid blockSize=%d groupSize=%d taps=%d for D=%lld",
                 blockSize, groupSize, taps, (long long)D);
    const LongType G = D / groupSize;
    REQUIRE_TRUE(deltaIn->sizeAt(0) == B && deltaIn->sizeAt(1) == S &&
                     deltaIn->sizeAt(2) == taps && deltaIn->sizeAt(3) == G &&
                     baseIn->sizeAt(0) == taps && baseIn->sizeAt(1) == D,
                 0, "dflash_grouped_conv: delta/base shape mismatch");

    bool ownX = false, ownDelta = false, ownBase = false;
    NDArray* x = llmCompatMakeContig(xIn, ownX);
    NDArray* delta = llmCompatMakeContig(deltaIn, ownDelta);
    NDArray* base = llmCompatMakeContig(baseIn, ownBase);

    helpers::dflashGroupedConv(block.launchContext(), x, delta, base, out, blockSize, groupSize, taps);

    if (ownBase) MmulHelper::deleteTemporary(base);
    if (ownDelta) MmulHelper::deleteTemporary(delta);
    if (ownX) MmulHelper::deleteTemporary(x);
    return Status::OK;
}

DECLARE_TYPES(dflash_grouped_conv) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_FLOATS})
        ->setAllowedInputTypes(2, {ALL_FLOATS})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(dflash_grouped_conv) {
    auto xShape = inputShape->at(0);
    REQUIRE_TRUE(shape::rank(xShape) == 3, 0, "dflash_grouped_conv: x must be rank 3 [B, S, D]");
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(xShape), 'c', 3, shape::shapeOf(xShape)));
}
#endif

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_dflash_candidate_select)
CUSTOM_OP_IMPL(dflash_candidate_select, 5, 1, false, -2, 1) {
    auto logitsIn = INPUT_VARIABLE(0);
    auto projIn = INPUT_VARIABLE(1);
    auto predIn = INPUT_VARIABLE(2);
    auto succIn = INPUT_VARIABLE(3);
    auto anchorIn = INPUT_VARIABLE(4);
    auto out = OUTPUT_VARIABLE(0);

    REQUIRE_TRUE(block.numI() >= 1, 0, "dflash_candidate_select: iArg 0 (topK) required");
    const int topK = static_cast<int>(INT_ARG(0));
    const int mtpExtraCandidates = block.numI() >= 2 ? std::max(0, std::min(16, static_cast<int>(INT_ARG(1)))) : 2;
    const float outputMultiplier = block.numT() >= 1 ? static_cast<float>(T_ARG(0)) : 1.0f;
    const float softcap = block.numT() >= 2 ? static_cast<float>(T_ARG(1)) : 0.0f;
    const float mtpWeight = block.numT() >= 3 ? std::max(0.0f, std::min(1.0f, static_cast<float>(T_ARG(2)))) : 0.0f;
    const float mohpSharpness = block.numT() >= 4 ? static_cast<float>(T_ARG(3)) : 1.0f;

    // Optional inputs 5/6: floating-point -> mtpLogits ([B, 1, V_mtp] or [B, V_mtp]),
    // integer (INT64/INT32) -> vocabShortlist ([V_logits]).
    NDArray* mtpLogitsIn = nullptr;
    NDArray* shortlistIn = nullptr;
    for (size_t i = 5; i < block.width(); ++i) {
        auto* opt = INPUT_VARIABLE(i);
        if (opt == nullptr) continue;
        if (DataTypeUtils::isR(opt->dataType())) {
            REQUIRE_TRUE(mtpLogitsIn == nullptr, 0,
                         "dflash_candidate_select: duplicate floating-point mtpLogits optional input");
            mtpLogitsIn = opt;
        } else if (DataTypeUtils::isZ(opt->dataType())) {
            REQUIRE_TRUE(shortlistIn == nullptr, 0,
                         "dflash_candidate_select: duplicate integer vocabShortlist optional input");
            shortlistIn = opt;
        } else {
            REQUIRE_TRUE(false, 0, "dflash_candidate_select: unsupported optional input %zu dtype %s",
                         i, DataTypeUtils::asString(opt->dataType()).c_str());
        }
    }

    REQUIRE_TRUE(logitsIn->rankOf() == 3 && projIn->rankOf() == 3 &&
                     predIn->rankOf() == 2 && succIn->rankOf() == 2 &&
                     anchorIn->rankOf() >= 1,
                 0, "dflash_candidate_select: expected logits[B,E,V], proj[B,E,R], pred[V,R], succ[V,R], anchor[B]");
    const LongType B = logitsIn->sizeAt(0);
    const LongType E = logitsIn->sizeAt(1);
    const LongType VLogits = logitsIn->sizeAt(2);
    const LongType VFull = predIn->sizeAt(0);
    const LongType R = projIn->sizeAt(2);
    const bool vocabMatch = (shortlistIn != nullptr)
        ? (shortlistIn->rankOf() == 1 && shortlistIn->sizeAt(0) == VLogits && VFull >= VLogits)
        : (VFull == VLogits);
    REQUIRE_TRUE(topK > 0 && topK <= 64 && projIn->sizeAt(0) == B && projIn->sizeAt(1) == E &&
                     vocabMatch && predIn->sizeAt(1) == R &&
                     succIn->sizeAt(0) == VFull && succIn->sizeAt(1) == R &&
                     anchorIn->lengthOf() >= B,
                 0, "dflash_candidate_select: dimension mismatch B=%lld E=%lld VLogits=%lld VFull=%lld R=%lld topK=%d",
                 (long long)B, (long long)E, (long long)VLogits, (long long)VFull, (long long)R, topK);
    if (mtpLogitsIn != nullptr) {
        const int mr = mtpLogitsIn->rankOf();
        const bool mtpShapeOk = (mr == 2 && mtpLogitsIn->sizeAt(0) == B && mtpLogitsIn->sizeAt(1) > 0)
            || (mr == 3 && mtpLogitsIn->sizeAt(0) == B && mtpLogitsIn->sizeAt(1) == 1 && mtpLogitsIn->sizeAt(2) > 0);
        REQUIRE_TRUE(mtpShapeOk && mohpSharpness > 0.0f, 0,
                     "dflash_candidate_select: mtpLogits must be [B, V_mtp] or [B, 1, V_mtp] and sharpness > 0");
    }

    bool ownLog = false, ownProj = false, ownPred = false, ownSucc = false, ownAnc = false;
    bool ownMtp = false, ownShort = false;
    NDArray* logits = llmCompatMakeContig(logitsIn, ownLog);
    NDArray* proj = llmCompatMakeContig(projIn, ownProj);
    NDArray* pred = llmCompatMakeContig(predIn, ownPred);
    NDArray* succ = llmCompatMakeContig(succIn, ownSucc);
    NDArray* anc = llmCompatMakeContig(anchorIn, ownAnc);
    NDArray* mtpLogits = mtpLogitsIn != nullptr ? llmCompatMakeContig(mtpLogitsIn, ownMtp) : nullptr;
    NDArray* shortlist = shortlistIn != nullptr ? llmCompatMakeContig(shortlistIn, ownShort) : nullptr;

    helpers::dflashCandidateSelect(block.launchContext(), logits, proj, pred, succ, anc, out,
                                   topK, outputMultiplier, softcap,
                                   mtpLogits, shortlist, mtpWeight, mohpSharpness, mtpExtraCandidates);

    if (ownShort) MmulHelper::deleteTemporary(shortlist);
    if (ownMtp) MmulHelper::deleteTemporary(mtpLogits);
    if (ownAnc) MmulHelper::deleteTemporary(anc);
    if (ownSucc) MmulHelper::deleteTemporary(succ);
    if (ownPred) MmulHelper::deleteTemporary(pred);
    if (ownProj) MmulHelper::deleteTemporary(proj);
    if (ownLog) MmulHelper::deleteTemporary(logits);
    return Status::OK;
}

DECLARE_TYPES(dflash_candidate_select) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_FLOATS})
        ->setAllowedInputTypes(2, {ALL_FLOATS})
        ->setAllowedInputTypes(3, {ALL_FLOATS})
        ->setAllowedInputTypes(4, {DataType::INT64, DataType::INT32})
        ->setAllowedInputTypes(5, {ALL_FLOATS, DataType::INT64, DataType::INT32})
        ->setAllowedInputTypes(6, {ALL_FLOATS, DataType::INT64, DataType::INT32})
        ->setAllowedOutputTypes(0, {DataType::INT64})
        ->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(dflash_candidate_select) {
    auto logitsShape = inputShape->at(0);
    REQUIRE_TRUE(shape::rank(logitsShape) == 3, 0, "dflash_candidate_select: logits must be rank 3 [B, E, V]");
    std::vector<LongType> outDims = {shape::sizeAt(logitsShape, 0), shape::sizeAt(logitsShape, 1)};
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(DataType::INT64, 'c', outDims));
}
#endif

//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_casper_lm_head)
CUSTOM_OP_IMPL(casper_lm_head, 4, 1, false, -2, 5) {
    auto actIn = INPUT_VARIABLE(0);
    auto exactWIn = INPUT_VARIABLE(1);
    auto packed2In = INPUT_VARIABLE(2);
    auto metaIn = INPUT_VARIABLE(3);
    auto boundsIn = (block.width() >= 5) ? INPUT_VARIABLE(4) : nullptr;
    auto out = OUTPUT_VARIABLE(0);

    REQUIRE_TRUE(block.numI() >= 5, 0,
                 "casper_lm_head: requires 5 iArgs (exactQuantType, V, K, groupSize, capacity)");
    const int exactQuantType = static_cast<int>(INT_ARG(0));
    const LongType V = INT_ARG(1);
    const LongType K = INT_ARG(2);
    const int groupSize = static_cast<int>(INT_ARG(3));
    const int capacity = static_cast<int>(INT_ARG(4));
    const int maxScreenRows = (block.numI() >= 7 && INT_ARG(6) > 0) ? static_cast<int>(INT_ARG(6)) : 32;
    const float margin = block.numT() >= 1 ? static_cast<float>(T_ARG(0)) : 0.0f;

    const int actRank = actIn->rankOf();
    REQUIRE_TRUE(actRank == 2 || actRank == 3, 0,
                 "casper_lm_head: activations must be rank 2 [M,K] or rank 3 [B,S,K], got rank %d", actRank);
    REQUIRE_TRUE(V > 0 && K > 0 && (groupSize == 64 || groupSize == 128) && (K % groupSize) == 0, 0,
                 "casper_lm_head: invalid geometry V=%lld K=%lld groupSize=%d",
                 (long long)V, (long long)K, groupSize);
    REQUIRE_TRUE(actIn->sizeAt(actRank - 1) == K, 0,
                 "casper_lm_head: activation inner dim %lld != K=%lld",
                 (long long)actIn->sizeAt(actRank - 1), (long long)K);
    REQUIRE_TRUE(capacity >= 1 && capacity <= 8192, 0,
                 "casper_lm_head: capacity %d must be in [1, 8192]", capacity);

    if (exactQuantType < 0) {
        REQUIRE_TRUE(exactWIn->rankOf() == 2 && exactWIn->sizeAt(0) == V && exactWIn->sizeAt(1) == K
                         && DataTypeUtils::isR(exactWIn->dataType()),
                     0, "casper_lm_head: dense exactWeights must be float [V=%lld, K=%lld]",
                     (long long)V, (long long)K);
    } else {
        const std::string mismatch = helpers::ggmlQMatMulWeightsMismatch(exactQuantType, V, K, exactWIn->lengthOf());
        REQUIRE_TRUE(mismatch.empty(), 0, "casper_lm_head: %s", mismatch.c_str());
    }

    const LongType expectedPackedBytes = V * (K / 4);
    const LongType expectedMetaElems = V * (K / groupSize) * 2;
    REQUIRE_TRUE((packed2In->dataType() == DataType::INT8 || packed2In->dataType() == DataType::UINT8)
                     && packed2In->lengthOf() == expectedPackedBytes,
                 0, "casper_lm_head: packed2Bit must be INT8/UINT8 with %lld bytes, got %lld",
                 (long long)expectedPackedBytes, (long long)packed2In->lengthOf());
    REQUIRE_TRUE(DataTypeUtils::isR(metaIn->dataType()) && metaIn->lengthOf() == expectedMetaElems, 0,
                 "casper_lm_head: groupMeta must be floating-point with %lld elements, got %lld",
                 (long long)expectedMetaElems, (long long)metaIn->lengthOf());
    if (boundsIn != nullptr) {
        REQUIRE_TRUE(DataTypeUtils::isR(boundsIn->dataType()) && boundsIn->lengthOf() == V, 0,
                     "casper_lm_head: rowBounds must be floating-point with %lld elements", (long long)V);
    }

    bool ownAct = false, ownW = false, ownP2 = false, ownMeta = false, ownBounds = false;
    NDArray* act = llmCompatMakeContig(actIn, ownAct);
    NDArray* exactW = llmCompatMakeContig(exactWIn, ownW);
    NDArray* packed2 = llmCompatMakeContig(packed2In, ownP2);
    NDArray* meta = llmCompatMakeContig(metaIn, ownMeta);
    NDArray* bounds = boundsIn != nullptr ? llmCompatMakeContig(boundsIn, ownBounds) : nullptr;

    helpers::casperLmHead(block.launchContext(), act, exactW, packed2, meta, bounds, out,
                          exactQuantType, V, K, groupSize, capacity, maxScreenRows, margin);

    if (ownBounds) MmulHelper::deleteTemporary(bounds);
    if (ownMeta) MmulHelper::deleteTemporary(meta);
    if (ownP2) MmulHelper::deleteTemporary(packed2);
    if (ownW) MmulHelper::deleteTemporary(exactW);
    if (ownAct) MmulHelper::deleteTemporary(act);
    return Status::OK;
}

DECLARE_TYPES(casper_lm_head) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_FLOATS, DataType::INT8, DataType::UINT8})
        ->setAllowedInputTypes(2, {DataType::INT8, DataType::UINT8})
        ->setAllowedInputTypes(3, {ALL_FLOATS})
        ->setAllowedInputTypes(4, {ALL_FLOATS})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(casper_lm_head) {
    auto actShape = inputShape->at(0);
    const int rank = shape::rank(actShape);
    REQUIRE_TRUE(rank == 2 || rank == 3, 0, "casper_lm_head: activations must be rank 2 or 3");
    REQUIRE_TRUE(block.numI() >= 5, 0, "casper_lm_head: requires at least 5 iArgs");
    const LongType V = INT_ARG(1);
    DataType outDtype = ArrayOptions::dataType(actShape);
    if (block.numI() >= 6 && INT_ARG(5) >= 0) {
        const DataType req = helpers::ggmlOutputDataType(INT_ARG(5));
        REQUIRE_TRUE(req != DataType::UNKNOWN, 0, "casper_lm_head: invalid outputDtype %lld", (long long)INT_ARG(5));
        outDtype = req;
    }
    std::vector<LongType> outDims;
    if (rank == 2) {
        outDims = {shape::sizeAt(actShape, 0), V};
    } else {
        outDims = {shape::sizeAt(actShape, 0), shape::sizeAt(actShape, 1), V};
    }
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outDtype, 'c', outDims));
}
#endif

}  // namespace ops
}  // namespace sd
