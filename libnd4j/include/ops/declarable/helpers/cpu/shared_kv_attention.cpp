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

//
// @author Eclipse Deeplearning4j
//

#include <array/DataTypeUtils.h>
#include <execution/Threads.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/attention_mask_semantics.h>
#include <ops/declarable/helpers/shared_kv_attention.h>

#include <cmath>
#include <algorithm>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

// Accumulator type: double when T=double for precision, float otherwise. Matches the CUDA
// shared_kv_attention.cu convention exactly so CPU and CUDA numerics track each other.
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

template <typename T>
static void sharedKvAttention_(LaunchContext* context,
                                NDArray* query,
                                NDArray* sharedKey,
                                NDArray* sharedValue,
                                NDArray* mask,
                                NDArray* output,
                                int numHeads,
                                int numKvHeads,
                                bool causal,
                                int slidingWindowSize,
                                double scale) {
    using AccT = typename AccType<T>::type;

    // query:       [batch, numHeads,   qSeqLen,  headDim]
    // sharedKey:   [batch, numKvHeads, kvSeqLen, headDim]
    // sharedValue: [batch, numKvHeads, kvSeqLen, headDim]
    // mask:        [batch, 1, qSeqLen, kvSeqLen] or nullptr
    // output:      [batch, numHeads,   qSeqLen,  headDim]

    const auto batchSize = query->sizeAt(0);
    const auto qSeqLen   = query->sizeAt(2);
    const auto headDim   = query->sizeAt(3);
    const auto kvSeqLen  = sharedKey->sizeAt(2);

    const int headsPerGroup = numHeads / numKvHeads;

    const AccT scaleFactor = static_cast<AccT>(scale);
    // Finite "masked" sentinel for this dtype (attention_mask_semantics.h): -65504 for HALF,
    // -3.39e+38 for BFLOAT16, -3.4028235e+38 (== -FLT_MAX) for FLOAT/DOUBLE. Using a hardcoded
    // float32 literal here previously overflowed to -inf on HALF, turning a fully-masked (or
    // fully-causal-masked, e.g. the very first query position) row's softmax into
    // (-inf) - (-inf) == NaN.
    const AccT negInf = static_cast<AccT>(attentionMaskedScore<T>());

    // Get raw buffers and strides
    if (mask != nullptr) {
        NDArray::preparePrimaryUse({output}, {query, sharedKey, sharedValue, mask});
    } else {
        NDArray::preparePrimaryUse({output}, {query, sharedKey, sharedValue});
    }

    const T* qBuf = query->bufferAsT<T>();
    const T* kBuf = sharedKey->bufferAsT<T>();
    const T* vBuf = sharedValue->bufferAsT<T>();
    const T* mBuf = (mask != nullptr) ? mask->bufferAsT<T>() : nullptr;
    T* oBuf       = output->bufferAsT<T>();

    // Query strides: [batch, numHeads, qSeqLen, headDim]
    const auto qBatchStride = query->strideAt(0);
    const auto qHeadStride  = query->strideAt(1);
    const auto qSeqStride   = query->strideAt(2);
    const auto qDimStride   = query->strideAt(3);

    // Key strides: [batch, numKvHeads, kvSeqLen, headDim]
    const auto kBatchStride = sharedKey->strideAt(0);
    const auto kHeadStride  = sharedKey->strideAt(1);
    const auto kSeqStride   = sharedKey->strideAt(2);
    const auto kDimStride   = sharedKey->strideAt(3);

    // Value strides: [batch, numKvHeads, kvSeqLen, headDim]
    const auto vBatchStride = sharedValue->strideAt(0);
    const auto vHeadStride  = sharedValue->strideAt(1);
    const auto vSeqStride   = sharedValue->strideAt(2);
    const auto vDimStride   = sharedValue->strideAt(3);

    // Mask strides: [batch, 1, qSeqLen, kvSeqLen]
    sd::LongType mBatchStride = 0, mSeqStride = 0, mKvStride = 0;
    if (mBuf != nullptr) {
        mBatchStride = mask->strideAt(0);
        // dim 1 is broadcast (size 1), skip
        mSeqStride   = mask->strideAt(2);
        mKvStride    = mask->strideAt(3);
    }

    // Output strides: same layout as query
    const auto oBatchStride = output->strideAt(0);
    const auto oHeadStride  = output->strideAt(1);
    const auto oSeqStride   = output->strideAt(2);
    const auto oDimStride   = output->strideAt(3);

    // Parallel over batch * numHeads
    const sd::LongType totalWork = batchSize * numHeads;

    auto func = [&](uint64_t thread_id, int64_t start, int64_t stop, int64_t increment) {
        // Per-thread scratch for attention scores, accumulated in AccT.
        std::vector<AccT> scores(kvSeqLen);

        for (sd::LongType idx = start; idx < stop; idx += increment) {
            const sd::LongType b = idx / numHeads;
            const sd::LongType h = idx % numHeads;
            const int kvHead = h / headsPerGroup;  // GQA mapping

            const T* queryBase = qBuf + b * qBatchStride + h * qHeadStride;
            const T* keyBase   = kBuf + b * kBatchStride + kvHead * kHeadStride;
            const T* valBase   = vBuf + b * vBatchStride + kvHead * vHeadStride;
            T* outBase         = oBuf + b * oBatchStride + h * oHeadStride;

            for (sd::LongType q = 0; q < qSeqLen; q++) {
                const T* queryVec = queryBase + q * qSeqStride;
                T* outputVec      = outBase + q * oSeqStride;

                // Compute Q @ K^T scores for all kv positions
                AccT maxScore = negInf;
                for (sd::LongType k = 0; k < kvSeqLen; k++) {
                    const T* keyVec = keyBase + k * kSeqStride;

                    // Dot product, accumulated in AccT so HALF/BFLOAT16 don't lose precision
                    // across headDim additions.
                    AccT dot = static_cast<AccT>(0);
                    for (sd::LongType d = 0; d < headDim; d++) {
                        dot += static_cast<AccT>(queryVec[d * qDimStride]) *
                               static_cast<AccT>(keyVec[d * kDimStride]);
                    }
                    dot *= scaleFactor;

                    // Apply causal mask: future positions get the finite masked sentinel
                    // (never -inf -- see attentionMaskedScore<T>() above).
                    if (causal && k > q) {
                        dot = negInf;
                    }

                    // Apply sliding window mask
                    if (slidingWindowSize > 0 && (q - k) > slidingWindowSize) {
                        dot = negInf;
                    }

                    // Apply external additive mask. Ordinary finite bias values (e.g. the common
                    // -1e9 convention) are added as-is. A value isAttentionMaskMasked() calls
                    // "masked" (below -1e30, or at/below this dtype's own attentionMaskedScore<T>()
                    // sentinel) instead REPLACES the score with the finite sentinel rather than
                    // adding it. Without this, a mask built in FLOAT/DOUBLE with a large negative
                    // bias (or literal -inf) and then cast down to HALF/BFLOAT16 for a
                    // lower-precision run would silently become -inf once added to the score,
                    // and a row where every kv position carries that bias would hit
                    // (-inf) - (-inf) == NaN in the softmax below.
                    if (mBuf != nullptr) {
                        T maskRaw = mBuf[b * mBatchStride + q * mSeqStride + k * mKvStride];
                        if (isAttentionMaskMasked<T>(maskRaw)) {
                            dot = negInf;
                        } else {
                            dot += static_cast<AccT>(maskRaw);
                        }
                    }

                    scores[k] = dot;
                    maxScore = std::max(maxScore, dot);
                }

                // Softmax: exp and sum, in AccT.
                AccT sumExp = static_cast<AccT>(0);
                for (sd::LongType k = 0; k < kvSeqLen; k++) {
                    scores[k] = sd::math::sd_exp<AccT, AccT>(scores[k] - maxScore);
                    sumExp += scores[k];
                }
                // Normalize
                AccT invSum = static_cast<AccT>(1) / sumExp;
                for (sd::LongType k = 0; k < kvSeqLen; k++) {
                    scores[k] *= invSum;
                }

                // Weighted sum of values: output = scores @ V, accumulated in AccT.
                for (sd::LongType d = 0; d < headDim; d++) {
                    AccT acc = static_cast<AccT>(0);
                    for (sd::LongType k = 0; k < kvSeqLen; k++) {
                        acc += scores[k] * static_cast<AccT>(valBase[k * vSeqStride + d * vDimStride]);
                    }
                    outputVec[d * oDimStride] = static_cast<T>(acc);
                }
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, totalWork, 1);

    if (mask != nullptr) {
        NDArray::registerPrimaryUse({output}, {query, sharedKey, sharedValue, mask});
    } else {
        NDArray::registerPrimaryUse({output}, {query, sharedKey, sharedValue});
    }
}

void sharedKvAttention(LaunchContext* context,
                        NDArray* query,
                        NDArray* sharedKey,
                        NDArray* sharedValue,
                        NDArray* mask,
                        NDArray* output,
                        int numHeads,
                        int numKvHeads,
                        bool causal,
                        int slidingWindowSize,
                        double scale) {

    BUILD_SINGLE_SELECTOR(query->dataType(), sharedKvAttention_,
                          (context, query, sharedKey, sharedValue, mask, output,
                           numHeads, numKvHeads, causal, slidingWindowSize, scale),
                          SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
