/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// @author Adam Gibson
//
// Generic (fallback) implementations for VLM operations.
// These are used when platform-specific helpers (GGML/VLM) are not available.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_vlm_vision_encode) || NOT_EXCLUDED(OP_vlm_image_embed) || \
    NOT_EXCLUDED(OP_vlm_patch_embed) || NOT_EXCLUDED(OP_vlm_cross_attention) || \
    NOT_EXCLUDED(OP_vlm_multimodal_fusion) || NOT_EXCLUDED(OP_vlm_vision_projection) || \
    NOT_EXCLUDED(OP_vlm_image_preprocess) || NOT_EXCLUDED(OP_vlm_2d_position_encode)

#include <math/templatemath.h>
#include <ops/declarable/headers/vlm.h>
#include <ops/declarable/helpers/transforms.h>
#include <ops/declarable/helpers/activations.h>
#include <helpers/MmulHelper.h>
#include <cmath>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
// vlm_vision_encode - Generic implementation using layer normalization
//
// The op normalizes the LAST axis of an input of any rank >= 1 and reads no image layout, so it has no data-format
// argument: an [batch, height, width, channels] (NHWC) image is normalized over its channels, an [batch, channels,
// height, width] (NCHW) one over its width, and a [batch, patches, dim] feature tensor over dim. It is the one
// implementation on every backend (the GGML-backed helper was removed with platform/vlm).
#if NOT_EXCLUDED(OP_vlm_vision_encode)
CUSTOM_OP_IMPL(vlm_vision_encode, 1, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    // Get parameters
    double eps = block.getTArguments()->size() > 0 ? T_ARG(0) : 1e-5;

    // The features are normalized over the last axis, which a scalar does not have (rankOf() - 1 would name axis -1),
    // the output keeps the input's layout, and the variance epsilon is a non-negative regulariser (a negative one can
    // make var + eps negative, and the square root of it NaN).
    REQUIRE_TRUE(input->rankOf() >= 1, 0,
                 "vlm_vision_encode: input must have rank >= 1 (it is normalized over its last axis), got rank %i",
                 input->rankOf());
    REQUIRE_TRUE(output->isSameShape(input), 0, "vlm_vision_encode: the output must have the input's shape");
    REQUIRE_TRUE(eps >= 0.0, 0, "vlm_vision_encode: the layer norm epsilon must be non-negative, got %f", eps);

    // Simple layer normalization as fallback
    // Normalize along the last dimension
    std::vector<LongType> axis = {input->rankOf() - 1};

    NDArray* mean = input->reduceAlongDimension(reduce::Mean, &axis, true);
    NDArray* variance = input->varianceAlongDimension(variance::SummaryStatsVariance, false, &axis);

    // Reshape variance to match mean shape for broadcasting
    std::vector<LongType> meanShape;
    for (int i = 0; i < mean->rankOf(); i++) {
        meanShape.push_back(mean->sizeAt(i));
    }
    NDArray* varianceReshaped = variance->reshape(variance->ordering(), meanShape);

    // output = (input - mean) / sqrt(variance + eps)
    NDArray* centered = (*input) - (*mean);
    NDArray* varPlusEps = (*varianceReshaped) + eps;
    NDArray* stddev = varPlusEps->transform(transform::Sqrt);
    NDArray* result = (*centered) / (*stddev);
    output->assign(result);

    // Every array above owns its storage (the reshape of the variance may be a view of it) and the broadcasts,
    // transforms and the assign above read it asynchronously on the op's stream: retire each on that stream
    // (MmulHelper::deleteTemporary: a view's object is released alone) instead of a plain delete that could recycle the
    // storage under a kernel still reading it. The view goes before the array it views.
    MmulHelper::deleteTemporary(result);
    MmulHelper::deleteTemporary(stddev);
    MmulHelper::deleteTemporary(varPlusEps);
    MmulHelper::deleteTemporary(centered);
    MmulHelper::deleteTemporary(varianceReshaped);
    MmulHelper::deleteTemporary(variance);
    MmulHelper::deleteTemporary(mean);

    return Status::OK;
}

DECLARE_SHAPE_FN(vlm_vision_encode) {
    auto inShape = inputShape->at(0);
    REQUIRE_TRUE(shape::rank(inShape) >= 1, 0,
                 "vlm_vision_encode: input must have rank >= 1 (it is normalized over its last axis), got rank %i",
                 (int)shape::rank(inShape));
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inShape)->primary());
}

DECLARE_TYPES(vlm_vision_encode) {
    // layer normalization over the last axis
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_NORMALIZATION);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}
#endif

//////////////////////////////////////////////////////////////////////////
// vlm_image_embed - Reshape and project patches
#if NOT_EXCLUDED(OP_vlm_image_embed)
CUSTOM_OP_IMPL(vlm_image_embed, 1, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    int patchSize = block.getIArguments()->size() > 0 ? INT_ARG(0) : 16;
    int embeddingDim = block.getIArguments()->size() > 1 ? INT_ARG(1) : 768;

    REQUIRE_TRUE(input->rankOf() == 4, 0,
                 "vlm_image_embed: input must be rank 4 [batch, channels, height, width], got %i", input->rankOf());
    REQUIRE_TRUE(patchSize > 0 && input->sizeAt(2) % patchSize == 0 && input->sizeAt(3) % patchSize == 0, 0,
                 "vlm_image_embed: the patch size %i must be positive and divide the image [%lld, %lld]", patchSize,
                 (long long)input->sizeAt(2), (long long)input->sizeAt(3));

    // Input shape: [batch, channels, height, width]
    auto batch = input->sizeAt(0);
    auto channels = input->sizeAt(1);
    auto height = input->sizeAt(2);
    auto width = input->sizeAt(3);

    auto numPatchesH = height / patchSize;
    auto numPatchesW = width / patchSize;
    auto numPatches = numPatchesH * numPatchesW;
    auto patchDim = channels * patchSize * patchSize;

    // For the generic implementation, just reshape
    // Platform helpers will do proper projection
    // 'c' like the output (the shape function's order): reshaping with the input's own order would relabel an
    // F-ordered input's elements differently from the C-order output they are assigned into
    std::vector<LongType> newShape = {batch, numPatches, patchDim};
    NDArray* reshaped = input->reshape('c', newShape);
    output->assign(reshaped);
    // a reshape is a view when the strides allow one and a dense copy with a buffer of its own otherwise (an F-ordered
    // input): deleteTemporary releases a view's object alone and retires a copy's storage on the op's stream, where a
    // plain delete could recycle that storage under the assign still reading it
    MmulHelper::deleteTemporary(reshaped);

    return Status::OK;
}

DECLARE_SHAPE_FN(vlm_image_embed) {
    auto inShape = inputShape->at(0);
    auto dtype = ArrayOptions::dataType(inShape);

    int patchSize = block.getIArguments()->size() > 0 ? INT_ARG(0) : 16;
    int embeddingDim = block.getIArguments()->size() > 1 ? INT_ARG(1) : 768;

    REQUIRE_TRUE(shape::rank(inShape) == 4, 0,
                 "vlm_image_embed: input must be rank 4 [batch, channels, height, width], got %i",
                 (int)shape::rank(inShape));

    auto batch = shape::sizeAt(inShape, static_cast<LongType>(0));
    auto channels = shape::sizeAt(inShape, static_cast<LongType>(1));
    auto height = shape::sizeAt(inShape, static_cast<LongType>(2));
    auto width = shape::sizeAt(inShape, static_cast<LongType>(3));

    REQUIRE_TRUE(patchSize > 0 && height % patchSize == 0 && width % patchSize == 0, 0,
                 "vlm_image_embed: the patch size %i must be positive and divide the image [%lld, %lld]", patchSize,
                 (long long)height, (long long)width);

    auto numPatches = (height / patchSize) * (width / patchSize);
    auto patchDim = channels * patchSize * patchSize;

    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        dtype, 'c', {batch, numPatches, patchDim}));
}

DECLARE_TYPES(vlm_image_embed) {
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}
#endif

//////////////////////////////////////////////////////////////////////////
// vlm_patch_embed - Extract and embed patches
#if NOT_EXCLUDED(OP_vlm_patch_embed)

// The input and the output are read and written through their own strides and their own types: the input is any
// [batch, channels, height, width] layout (an F-ordered array, an NHWC image permuted to NCHW, a stepped or offset
// view) and the output any [batch, patches, patchDim] one of any float type, so a patch is the same logical block of
// pixels whatever the layouts and the output holds the input's values converted to its type.
template <typename X, typename Z>
static void vlm_patch_embed_impl(NDArray* input, NDArray* output,
                                 int patchSize, int stride, bool includeCls) {
    auto batch = input->sizeAt(0);
    auto channels = input->sizeAt(1);
    auto height = input->sizeAt(2);
    auto width = input->sizeAt(3);

    auto numPatchesH = (height - patchSize) / stride + 1;
    auto numPatchesW = (width - patchSize) / stride + 1;
    auto patchDim = channels * patchSize * patchSize;

    const LongType* inStrides = shape::stride(input->shapeInfo());
    const LongType* outStrides = shape::stride(output->shapeInfo());

    // every element of the output is written below, the CLS token included
    NDArray::preparePrimaryUse({output}, {input});

    const X* inputBuf = input->bufferAsT<X>();
    Z* outputBuf = output->bufferAsT<Z>();

    for (LongType b = 0; b < batch; ++b) {
        LongType patchIdx = includeCls ? 1 : 0;

        // Initialize CLS token to zeros if included
        if (includeCls) {
            for (LongType i = 0; i < patchDim; ++i) {
                outputBuf[b * outStrides[0] + i * outStrides[2]] = static_cast<Z>(0);
            }
        }

        for (LongType ph = 0; ph < numPatchesH; ++ph) {
            for (LongType pw = 0; pw < numPatchesW; ++pw) {
                const LongType outBase = b * outStrides[0] + patchIdx * outStrides[1];

                for (LongType c = 0; c < channels; ++c) {
                    for (LongType i = 0; i < patchSize; ++i) {
                        const LongType inH = ph * stride + i;
                        const LongType inBase = b * inStrides[0] + c * inStrides[1] + inH * inStrides[2] +
                                                pw * stride * inStrides[3];
                        const LongType patchBase = (c * patchSize + i) * patchSize;
                        for (LongType j = 0; j < patchSize; ++j) {
                            outputBuf[outBase + (patchBase + j) * outStrides[2]] =
                                static_cast<Z>(inputBuf[inBase + j * inStrides[3]]);
                        }
                    }
                }
                ++patchIdx;
            }
        }
    }

    NDArray::registerPrimaryUse({output}, {input});
}

// vlm_patch_embed_impl<X, Z> is instantiated on use by the BUILD_DOUBLE_SELECTOR below.
// No `extern` explicit instantiation: it is a static template used in this TU, and MSVC
// rejects `extern` on an instantiated specialization (error C2948) — gcc/nvcc tolerate it.

CUSTOM_OP_IMPL(vlm_patch_embed, 1, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    int patchSize = block.getIArguments()->size() > 0 ? INT_ARG(0) : 16;
    int stride = block.getIArguments()->size() > 1 ? INT_ARG(1) : patchSize;
    bool includeCls = block.getIArguments()->size() > 2 ? INT_ARG(2) != 0 : true;

    // the extents below divide by the stride and the patches must fit the image
    REQUIRE_TRUE(input->rankOf() == 4, 0,
                 "vlm_patch_embed: input must be rank 4 [batch, channels, height, width], got %i", input->rankOf());
    REQUIRE_TRUE(patchSize > 0 && stride > 0, 0,
                 "vlm_patch_embed: the patch size and the stride must be positive, got %i and %i", patchSize, stride);
    REQUIRE_TRUE(input->sizeAt(2) >= patchSize && input->sizeAt(3) >= patchSize, 0,
                 "vlm_patch_embed: the patch size %i exceeds the image [%lld, %lld]", patchSize,
                 (long long)input->sizeAt(2), (long long)input->sizeAt(3));

    // the output's type is the caller's to choose (ALL_FLOATS), not necessarily the input's
    BUILD_DOUBLE_SELECTOR(input->dataType(), output->dataType(), vlm_patch_embed_impl,
                          (input, output, patchSize, stride, includeCls), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    return sd::Status::OK;
}

DECLARE_SHAPE_FN(vlm_patch_embed) {
    auto inShape = inputShape->at(0);
    auto dtype = ArrayOptions::dataType(inShape);

    int patchSize = block.getIArguments()->size() > 0 ? INT_ARG(0) : 16;
    int stride = block.getIArguments()->size() > 1 ? INT_ARG(1) : patchSize;
    bool includeCls = block.getIArguments()->size() > 2 ? INT_ARG(2) != 0 : true;

    REQUIRE_TRUE(shape::rank(inShape) == 4, 0,
                 "vlm_patch_embed: input must be rank 4 [batch, channels, height, width], got %i",
                 (int)shape::rank(inShape));
    REQUIRE_TRUE(patchSize > 0 && stride > 0, 0,
                 "vlm_patch_embed: the patch size and the stride must be positive, got %i and %i", patchSize, stride);

    auto batch = shape::sizeAt(inShape, static_cast<LongType>(0));
    auto channels = shape::sizeAt(inShape, static_cast<LongType>(1));
    auto height = shape::sizeAt(inShape, static_cast<LongType>(2));
    auto width = shape::sizeAt(inShape, static_cast<LongType>(3));

    REQUIRE_TRUE(height >= patchSize && width >= patchSize, 0,
                 "vlm_patch_embed: the patch size %i exceeds the image [%lld, %lld]", patchSize, (long long)height,
                 (long long)width);

    auto numPatchesH = (height - patchSize) / stride + 1;
    auto numPatchesW = (width - patchSize) / stride + 1;
    auto numPatches = numPatchesH * numPatchesW + (includeCls ? 1 : 0);
    auto patchDim = channels * patchSize * patchSize;

    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        dtype, 'c', {batch, numPatches, patchDim}));
}

DECLARE_TYPES(vlm_patch_embed) {
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}
#endif

//////////////////////////////////////////////////////////////////////////
// vlm_cross_attention - Cross attention between vision and language
#if NOT_EXCLUDED(OP_vlm_cross_attention)

// Projection-free multi-head scaled dot-product attention: dim splits into numHeads heads of
// dim / numHeads; per head softmax(Q K^T * scale [+ causal mask]) V; heads concatenate back to
// [batch, seq_len, value_dim]. The causal mask (iArg 1) hides key j > query i in every batch and
// head. The default scale is 1 / sqrt(dim / numHeads), the head size.
CUSTOM_OP_IMPL(vlm_cross_attention, 3, 1, false, 0, 0) {
    auto query = INPUT_VARIABLE(0);    // [batch, seq_len, dim]
    auto key = INPUT_VARIABLE(1);      // [batch, kv_len, dim]
    auto value = INPUT_VARIABLE(2);    // [batch, kv_len, value_dim]
    auto output = OUTPUT_VARIABLE(0);  // [batch, seq_len, value_dim]

    int numHeads = block.getIArguments()->size() > 0 ? INT_ARG(0) : 8;
    bool isCausal = block.getIArguments()->size() > 1 ? INT_ARG(1) != 0 : false;

    REQUIRE_TRUE(query->rankOf() == 3 && key->rankOf() == 3 && value->rankOf() == 3, 0,
                 "vlm_cross_attention: query, key and value must be rank 3, got %i, %i and %i", query->rankOf(),
                 key->rankOf(), value->rankOf());
    const LongType batch = query->sizeAt(0);
    const LongType seqLen = query->sizeAt(1);
    const LongType dim = query->sizeAt(2);
    const LongType kvLen = key->sizeAt(1);
    const LongType valueDim = value->sizeAt(2);
    REQUIRE_TRUE(key->sizeAt(0) == batch && value->sizeAt(0) == batch, 0,
                 "vlm_cross_attention: query, key and value batch sizes differ");
    REQUIRE_TRUE(key->sizeAt(2) == dim, 0, "vlm_cross_attention: key dim %i differs from query dim %i",
                 (int)key->sizeAt(2), (int)dim);
    REQUIRE_TRUE(value->sizeAt(1) == kvLen, 0, "vlm_cross_attention: value length %i differs from key length %i",
                 (int)value->sizeAt(1), (int)kvLen);
    REQUIRE_TRUE(numHeads > 0 && dim % numHeads == 0 && valueDim % numHeads == 0, 0,
                 "vlm_cross_attention: numHeads %i must divide dim %i and value dim %i", numHeads, (int)dim,
                 (int)valueDim);
    const LongType headDim = dim / numHeads;
    const LongType valueHeadDim = valueDim / numHeads;
    // Default scale is a shared (non-templated) double: gate the sqrt/divide precision on the
    // actual query dtype so FLOAT32/HALF/BFLOAT16 stay byte-identical (float sqrt, float divide,
    // exact widen to double) and only DOUBLE queries compute the sqrt/divide in double precision.
    double scale = block.getTArguments()->size() > 0 ? T_ARG(0) :
        (query->dataType() == DataType::DOUBLE
             ? 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(query->sizeAt(-1) / numHeads))
             : 1.0f / sd::math::sd_sqrt<float, float>(static_cast<float>(query->sizeAt(-1) / numHeads)));

    // Heads: Q [B, S, H, Dh] -> [B, H, S, Dh]; K [B, kv, H, Dh] -> [B, H, Dh, kv]; V -> [B, H, kv, Dvh].
    std::vector<LongType> qShape = {batch, seqLen, numHeads, headDim};
    std::vector<LongType> kShape = {batch, kvLen, numHeads, headDim};
    std::vector<LongType> vShape = {batch, kvLen, numHeads, valueHeadDim};
    std::vector<LongType> toHeads = {0, 2, 1, 3};
    std::vector<LongType> keyToHeadsT = {0, 2, 3, 1};
    NDArray* q4 = query->reshape('c', qShape, true);
    NDArray* k4 = key->reshape('c', kShape, true);
    NDArray* v4 = value->reshape('c', vShape, true);
    NDArray* qh = q4->permute(toHeads, false, false);
    NDArray* khT = k4->permute(keyToHeadsT, false, false);
    NDArray* vh = v4->permute(toHeads, false, false);

    NDArray* scores = MmulHelper::mmul(qh, khT, nullptr, 1.0, 0.0);  // [B, H, S, kv]
    (*scores) *= scale;

    if (isCausal) {
        // Additive mask broadcast over batch and heads: -1e9 hides key j > query i.
        std::vector<LongType> maskShape = {seqLen, kvLen};
        std::vector<double> maskValues(static_cast<size_t>(seqLen * kvLen), 0.0);
        for (LongType i = 0; i < seqLen; ++i)
            for (LongType j = i + 1; j < kvLen; ++j) maskValues[static_cast<size_t>(i * kvLen + j)] = -1.0e9;
        // heap, not stack: the add below reads it asynchronously on the op's stream, and a stack array's destructor at
        // the end of this block would free its storage under that read
        NDArray* mask = new NDArray('c', maskShape, maskValues, scores->dataType(), block.launchContext());
        (*scores) += (*mask);
        MmulHelper::deleteTemporary(mask);
    }

    // Row softmax over the key axis (max-subtracted, helpers::softmax).
    NDArray* probs = scores->ulike();
    helpers::softmax(block.launchContext(), scores, probs, scores->rankOf() - 1);

    NDArray* outHeads = MmulHelper::mmul(probs, vh, nullptr, 1.0, 0.0);  // [B, H, S, Dvh]
    NDArray* outSeq = outHeads->permute(toHeads, false, false);         // [B, S, H, Dvh]
    std::vector<LongType> outShape = {batch, seqLen, valueDim};
    NDArray* outFlat = outSeq->reshape('c', outShape, true);
    output->assign(outFlat);

    // The matmuls, the softmax and the assign above read these asynchronously on the op's stream. The permutes are
    // views of the arrays before them and a reshape is a view or a dense copy: MmulHelper::deleteTemporary releases a
    // view's object alone and retires an owner's storage on that stream, where a plain delete could recycle it under a
    // kernel still reading it. Views go before the arrays they view.
    MmulHelper::deleteTemporary(outFlat);
    MmulHelper::deleteTemporary(outSeq);
    MmulHelper::deleteTemporary(outHeads);
    MmulHelper::deleteTemporary(probs);
    MmulHelper::deleteTemporary(scores);
    MmulHelper::deleteTemporary(vh);
    MmulHelper::deleteTemporary(khT);
    MmulHelper::deleteTemporary(qh);
    MmulHelper::deleteTemporary(v4);
    MmulHelper::deleteTemporary(k4);
    MmulHelper::deleteTemporary(q4);
    return Status::OK;
}

DECLARE_SHAPE_FN(vlm_cross_attention) {
    auto queryShape = inputShape->at(0);
    auto valueShape = inputShape->at(2);
    // [batch, seq_len, value_dim] in the query's type.
    std::vector<LongType> outShape = {shape::sizeAt(queryShape, static_cast<LongType>(0)),
                                      shape::sizeAt(queryShape, static_cast<LongType>(1)),
                                      shape::sizeAt(valueShape, static_cast<LongType>(-1))};
    return SHAPELIST(
        ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(queryShape), 'c', outShape));
}

DECLARE_TYPES(vlm_cross_attention) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING);
}
#endif

//////////////////////////////////////////////////////////////////////////
// vlm_multimodal_fusion - Fusion of vision and language
#if NOT_EXCLUDED(OP_vlm_multimodal_fusion)

// The fusion type (iArg 0, default 0) selects one of three programs: 0 concatenates the language features after the
// vision features along the sequence axis, 1 adds and 2 multiplies them element-wise, the language features
// broadcasting onto the vision features' shape (which is the output's shape).
//
// The concatenation copies both inputs into the output with their sequence extents added, so it stays inside the
// output only when the two inputs agree on every other extent and the output is exactly [batch, visionLen +
// languageLen, dim]. The body used to concatenate for ANY fusion type other than 1 and 2 while the shape function
// allocated the vision features' shape for every type but 0 (a concatenation written past the end of its output), and
// copied inputs whose batch or feature extents differed (the fast paths copy each input's whole length into slices
// sized from the output). The shape function also read extent 2 of inputs of lower rank. One validation, shared by the
// shape function and the body, rejects each of those.
static void vlmFusionValidate(const LongType* visionShape, const LongType* languageShape, int fusionType) {
    REQUIRE_TRUE(fusionType >= 0 && fusionType <= 2, 0,
                 "vlm_multimodal_fusion: the fusion type must be 0 (concatenate), 1 (add) or 2 (multiply), got %i",
                 fusionType);

    const int visionRank = static_cast<int>(shape::rank(visionShape));
    const int languageRank = static_cast<int>(shape::rank(languageShape));

    if (fusionType == 0) {
        REQUIRE_TRUE(visionRank == 3 && languageRank == 3, 0,
                     "vlm_multimodal_fusion: concatenation needs rank 3 [batch, tokens, dim] vision and language "
                     "features, got ranks %i and %i",
                     visionRank, languageRank);
        REQUIRE_TRUE(shape::sizeAt(visionShape, static_cast<LongType>(0)) ==
                         shape::sizeAt(languageShape, static_cast<LongType>(0)),
                     0, "vlm_multimodal_fusion: the vision and language batch sizes must agree, got %lld and %lld",
                     (long long)shape::sizeAt(visionShape, static_cast<LongType>(0)),
                     (long long)shape::sizeAt(languageShape, static_cast<LongType>(0)));
        REQUIRE_TRUE(shape::sizeAt(visionShape, static_cast<LongType>(2)) ==
                         shape::sizeAt(languageShape, static_cast<LongType>(2)),
                     0, "vlm_multimodal_fusion: the vision and language feature sizes must agree, got %lld and %lld",
                     (long long)shape::sizeAt(visionShape, static_cast<LongType>(2)),
                     (long long)shape::sizeAt(languageShape, static_cast<LongType>(2)));
        return;
    }

    // add / multiply: the language features broadcast onto the vision features, so the result has the vision
    // features' shape (the output's). From the last axis on, each language extent is the vision extent or 1.
    REQUIRE_TRUE(languageRank <= visionRank, 0,
                 "vlm_multimodal_fusion: the language features (rank %i) must broadcast onto the vision features "
                 "(rank %i)",
                 languageRank, visionRank);
    for (int i = 1; i <= languageRank; ++i) {
        const LongType visionExtent = shape::sizeAt(visionShape, static_cast<LongType>(visionRank - i));
        const LongType languageExtent = shape::sizeAt(languageShape, static_cast<LongType>(languageRank - i));
        REQUIRE_TRUE(languageExtent == visionExtent || languageExtent == 1, 0,
                     "vlm_multimodal_fusion: the language features' extent %lld (axis %i from the end) must be the "
                     "vision features' extent %lld or 1",
                     (long long)languageExtent, i, (long long)visionExtent);
    }
}

CUSTOM_OP_IMPL(vlm_multimodal_fusion, 2, 1, false, 0, 0) {
    auto vision = INPUT_VARIABLE(0);
    auto language = INPUT_VARIABLE(1);
    auto output = OUTPUT_VARIABLE(0);

    int fusionType = block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;

    vlmFusionValidate(vision->shapeInfo(), language->shapeInfo(), fusionType);

    // The output is what the fusion writes: its extents, not only the inputs', must be the ones the validation above
    // covers (a caller-provided output, or a preallocated one of a plan, is not the shape function's allocation).
    if (fusionType == 0) {
        REQUIRE_TRUE(output->rankOf() == 3 && output->sizeAt(0) == vision->sizeAt(0) &&
                         output->sizeAt(1) == vision->sizeAt(1) + language->sizeAt(1) &&
                         output->sizeAt(2) == vision->sizeAt(2),
                     0,
                     "vlm_multimodal_fusion: the output of a concatenation must be [%lld, %lld, %lld] "
                     "([batch, vision tokens + language tokens, dim])",
                     (long long)vision->sizeAt(0), (long long)(vision->sizeAt(1) + language->sizeAt(1)),
                     (long long)vision->sizeAt(2));
    } else {
        REQUIRE_TRUE(output->isSameShape(vision), 0,
                     "vlm_multimodal_fusion: the output of an add or multiply must have the vision features' shape");
    }

    switch (fusionType) {
        case 0: {  // Concatenation along sequence dimension
            // helpers::concat copies every input as an element of ONE type: the CPU helper dispatches on the output's
            // type and the CUDA helper on the first input's, then both read every input through it. An input of
            // another floating type is therefore converted to the output's type first (a single rounding of each
            // element, the value the output holds), instead of being read with the wrong element width.
            const DataType outType = output->dataType();
            NDArray* visionConverted = vision->dataType() == outType ? nullptr : vision->cast(outType);
            NDArray* languageConverted = language->dataType() == outType ? nullptr : language->cast(outType);
            helpers::concat(block.launchContext(),
                            {visionConverted != nullptr ? visionConverted : vision,
                             languageConverted != nullptr ? languageConverted : language},
                            *output, 1);
            // the concat reads the converted copies asynchronously on the op's stream: retire them on it
            // (MmulHelper::deleteTemporary ignores the null of an input that needed no conversion)
            MmulHelper::deleteTemporary(visionConverted);
            MmulHelper::deleteTemporary(languageConverted);
            break;
        }
        case 1: {  // Addition (the language features broadcast onto the vision features' shape)
            NDArray* sum = (*vision) + (*language);
            output->assign(sum);
            MmulHelper::deleteTemporary(sum);  // the assign reads it asynchronously: retired on the op's stream
            break;
        }
        case 2: {  // Element-wise multiplication (the language features broadcast onto the vision features' shape)
            NDArray* prod = (*vision) * (*language);
            output->assign(prod);
            MmulHelper::deleteTemporary(prod);  // the assign reads it asynchronously: retired on the op's stream
            break;
        }
    }

    return Status::OK;
}

DECLARE_SHAPE_FN(vlm_multimodal_fusion) {
    auto visionShape = inputShape->at(0);
    auto languageShape = inputShape->at(1);
    auto dtype = ArrayOptions::dataType(visionShape);

    int fusionType = block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;

    vlmFusionValidate(visionShape, languageShape, fusionType);

    if (fusionType == 0) {  // Concatenation
        auto batch = shape::sizeAt(visionShape, static_cast<LongType>(0));
        auto visionLen = shape::sizeAt(visionShape, static_cast<LongType>(1));
        auto languageLen = shape::sizeAt(languageShape, static_cast<LongType>(1));
        auto dim = shape::sizeAt(visionShape, static_cast<LongType>(2));

        return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
            dtype, 'c', {batch, visionLen + languageLen, dim}));
    } else {
        // Same shape as input for add/multiply
        return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(visionShape)->primary());
    }
}

DECLARE_TYPES(vlm_multimodal_fusion) {
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}
#endif

//////////////////////////////////////////////////////////////////////////
// vlm_vision_projection - Project vision features
#if NOT_EXCLUDED(OP_vlm_vision_projection)
CUSTOM_OP_IMPL(vlm_vision_projection, 2, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto weights = INPUT_VARIABLE(1);
    auto output = OUTPUT_VARIABLE(0);

    // Matrix multiplication: output = input @ weights
    MmulHelper::mmul(input, weights, output, 1.0f, 0.0f);

    return Status::OK;
}

DECLARE_SHAPE_FN(vlm_vision_projection) {
    auto inShape = inputShape->at(0);
    auto weightsShape = inputShape->at(1);
    auto dtype = ArrayOptions::dataType(inShape);
    const int inRank = shape::rank(inShape);
    REQUIRE_TRUE(inRank >= 2, 0, "vlm_vision_projection: input must have rank >= 2, but got rank %i", inRank);
    REQUIRE_TRUE(shape::rank(weightsShape) == 2, 0,
                 "vlm_vision_projection: weights must have rank 2, but got rank %i", shape::rank(weightsShape));
    REQUIRE_TRUE(shape::sizeAt(inShape, static_cast<LongType>(inRank - 1)) ==
                     shape::sizeAt(weightsShape, static_cast<LongType>(0)),
                 0, "vlm_vision_projection: input feature size must equal weights rows");

    // input @ weights (MmulHelper::mmul broadcasts the rank-2 weights over every
    // leading input axis): the input's shape with its feature axis replaced by
    // the weights' output size.
    std::vector<LongType> outShape(shape::shapeOf(inShape), shape::shapeOf(inShape) + inRank);
    outShape[inRank - 1] = shape::sizeAt(weightsShape, static_cast<LongType>(1));

    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', outShape));
}

DECLARE_TYPES(vlm_vision_projection) {
    getOpDescriptor()->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}
#endif

//////////////////////////////////////////////////////////////////////////
// vlm_image_preprocess - Image preprocessing
//
// Integer argument 0 names the layout of the image: 0 is NCHW, [batch, channels, height, width] (the default, and the
// layout of the other vlm_* image ops), and 1 is NHWC, [batch, height, width, channels]. The output has the input's
// shape and layout. The layout is an argument and never a guess from the extents: [1, 3, 3, 3] is an image in both
// layouts, and a wrong guess would normalise the wrong axis without any error. The layout moves only the channel axis
// (1 or 3), so one body serves both: the channel count is read from that axis and the per-channel statistics broadcast
// along it. The body is composed of NDArray operators, so this one definition runs on CPU and on CUDA.
#if NOT_EXCLUDED(OP_vlm_image_preprocess)

// The layout of the image, validated for the shape function and the body alike: 0 (NCHW, also when the argument is
// absent) or 1 (NHWC). Any other value would normalise an axis the caller did not mean.
static LongType vlmImageDataFormat(graph::Context& block) {
    const LongType dataFormat = block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;
    REQUIRE_TRUE(dataFormat == 0 || dataFormat == 1, 0,
                 "vlm_image_preprocess: the data format (integer argument 0) must be 0 (NCHW) or 1 (NHWC), got %lld",
                 (long long)dataFormat);
    return dataFormat;
}

CUSTOM_OP_IMPL(vlm_image_preprocess, 1, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    // Default ImageNet normalization
    double meanR = block.getTArguments()->size() > 0 ? T_ARG(0) : 0.485;
    double meanG = block.getTArguments()->size() > 1 ? T_ARG(1) : 0.456;
    double meanB = block.getTArguments()->size() > 2 ? T_ARG(2) : 0.406;
    double stdR = block.getTArguments()->size() > 3 ? T_ARG(3) : 0.229;
    double stdG = block.getTArguments()->size() > 4 ? T_ARG(4) : 0.224;
    double stdB = block.getTArguments()->size() > 5 ? T_ARG(5) : 0.225;

    // The input is a rank 4 image, [batch, channels, height, width] or [batch, height, width, channels] by the data
    // format, so its channel axis is 1 or 3 (sizeAt of an array of another rank is no channel count). The 3-channel
    // branch's per-channel means and deviations have extent 3 on that axis and 1 on the others: they broadcast along
    // the channel axis of a rank 4 array only (and the broadcast would give a result of another rank than the output's).
    const int channelAxis = vlmImageDataFormat(block) == 1 ? 3 : 1;
    REQUIRE_TRUE(input->rankOf() == 4, 0,
                 "vlm_image_preprocess: input must be rank 4, [batch, channels, height, width] (data format 0) or "
                 "[batch, height, width, channels] (data format 1), got %i",
                 input->rankOf());
    REQUIRE_TRUE(output->isSameShape(input), 0, "vlm_image_preprocess: the output must have the input's shape");
    auto channels = input->sizeAt(channelAxis);

    if (channels == 3) {
        // the deviations divide the image
        REQUIRE_TRUE(stdR != 0.0 && stdG != 0.0 && stdB != 0.0, 0,
                     "vlm_image_preprocess: the standard deviations must be non-zero, got %f, %f, %f", stdR, stdG,
                     stdB);
        // Per-channel normalization: [1, 3, 1, 1] statistics for NCHW, [1, 1, 1, 3] for NHWC. They live on the heap and
        // are retired on the op's stream below: the broadcasts read them asynchronously, and a stack array's
        // destructor at the end of this block would free their storage under those reads.
        std::vector<LongType> normShape = {1, 1, 1, 1};
        normShape[channelAxis] = 3;
        NDArray* means = new NDArray('c', normShape, input->dataType(), block.launchContext());
        NDArray* stds = new NDArray('c', normShape, input->dataType(), block.launchContext());
        means->p(0, meanR);
        means->p(1, meanG);
        means->p(2, meanB);
        stds->p(0, stdR);
        stds->p(1, stdG);
        stds->p(2, stdB);
        NDArray* centered = (*input) - (*means);
        NDArray* normalized = (*centered) / (*stds);
        output->assign(normalized);
        // the broadcasts and the assign read these asynchronously on the op's stream: retire them on it
        // (MmulHelper::deleteTemporary) instead of a plain delete that could recycle their storage under those reads
        MmulHelper::deleteTemporary(normalized);
        MmulHelper::deleteTemporary(centered);
        MmulHelper::deleteTemporary(stds);
        MmulHelper::deleteTemporary(means);
    } else {
        // Generic normalization: every channel, whatever the layout, uses the same two averages
        double meanAvg = (meanR + meanG + meanB) / 3.0f;
        double stdAvg = (stdR + stdG + stdB) / 3.0f;
        REQUIRE_TRUE(stdAvg != 0.0, 0,
                     "vlm_image_preprocess: the mean of the standard deviations divides the image and must be "
                     "non-zero, got %f",
                     stdAvg);
        NDArray* centered = (*input) - meanAvg;
        NDArray* normalized = (*centered) / stdAvg;
        output->assign(normalized);
        MmulHelper::deleteTemporary(normalized);
        MmulHelper::deleteTemporary(centered);
    }

    return Status::OK;
}

DECLARE_SHAPE_FN(vlm_image_preprocess) {
    auto inShape = inputShape->at(0);
    REQUIRE_TRUE(shape::rank(inShape) == 4, 0,
                 "vlm_image_preprocess: input must be rank 4, [batch, channels, height, width] (data format 0) or "
                 "[batch, height, width, channels] (data format 1), got %i",
                 (int)shape::rank(inShape));
    // the data format only moves the channel axis: the output has the input's shape in either layout. It is validated
    // here so that a bad one fails when the graph is built, as it does when the op runs.
    vlmImageDataFormat(block);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inShape)->primary());
}

DECLARE_TYPES(vlm_image_preprocess) {
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}
#endif

//////////////////////////////////////////////////////////////////////////
// vlm_2d_position_encode - 2D position encoding
#if NOT_EXCLUDED(OP_vlm_2d_position_encode)

template <typename T>
static sd::Status vlm_2d_position_encode_impl(NDArray* output,
                                               LongType batch, LongType numPatches, LongType dim,
                                               int height, int width, double temperature) {
    // the positions are added to the input values the output already holds, through the output's own strides
    NDArray::preparePrimaryUse({output}, {}, true);
    T* outputBuf = output->bufferAsT<T>();
    const LongType* outStrides = shape::stride(output->shapeInfo());

    int halfDim = dim / 2;
    int quarterDim = halfDim / 2;

    for (LongType b = 0; b < batch; ++b) {
        for (LongType p = 0; p < numPatches && p < height * width; ++p) {
            int py = p / width;
            int px = p % width;

            const LongType outOffset = b * outStrides[0] + p * outStrides[1];

            // Height position encoding
            for (int i = 0; i < quarterDim; ++i) {
                double freq = 1.0 / std::pow(temperature, (2.0 * i) / quarterDim);
                outputBuf[outOffset + i * outStrides[2]] += static_cast<T>(std::sin(py * freq));
                outputBuf[outOffset + (quarterDim + i) * outStrides[2]] += static_cast<T>(std::cos(py * freq));
            }

            // Width position encoding
            for (int i = 0; i < quarterDim; ++i) {
                double freq = 1.0 / std::pow(temperature, (2.0 * i) / quarterDim);
                outputBuf[outOffset + (halfDim + i) * outStrides[2]] += static_cast<T>(std::sin(px * freq));
                outputBuf[outOffset + (halfDim + quarterDim + i) * outStrides[2]] +=
                    static_cast<T>(std::cos(px * freq));
            }
        }
    }

    NDArray::registerPrimaryUse({output}, {});

    return sd::Status::OK;
}

// vlm_2d_position_encode_impl<T> is instantiated on use by the BUILD_SINGLE_SELECTOR below.
// No `extern` explicit instantiation: it is a static template used in this TU, and MSVC
// rejects `extern` on an instantiated specialization (error C2948) — gcc/nvcc tolerate it.

CUSTOM_OP_IMPL(vlm_2d_position_encode, 1, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);   // [batch, num_patches, dim]
    auto output = OUTPUT_VARIABLE(0);

    int height = block.getIArguments()->size() > 0 ? INT_ARG(0) : 14;
    int width = block.getIArguments()->size() > 1 ? INT_ARG(1) : 14;
    double temperature = block.getTArguments()->size() > 0 ? T_ARG(0) : 10000.0;

    REQUIRE_TRUE(input->rankOf() == 3, 0,
                 "vlm_2d_position_encode: input must be rank 3 [batch, num_patches, dim], got %i", input->rankOf());

    // Copy input to output
    output->assign(input);

    auto batch = input->sizeAt(0);
    auto numPatches = input->sizeAt(1);
    auto dim = input->sizeAt(2);

    BUILD_SINGLE_SELECTOR(output->dataType(), return vlm_2d_position_encode_impl,
                          (output, batch, numPatches, dim, height, width, temperature),
                          SD_FLOAT_TYPES);
}

DECLARE_SHAPE_FN(vlm_2d_position_encode) {
    auto inShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inShape)->primary());
}

DECLARE_TYPES(vlm_2d_position_encode) {
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}
#endif

}  // namespace ops
}  // namespace sd

#endif
