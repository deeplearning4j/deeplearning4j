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

#include <array/DataTypeUtils.h>
#include <execution/Threads.h>
#include <helpers/LoopsCoordsHelper.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/attention_mask_semantics.h>
#include <ops/declarable/helpers/windowed_attention.h>

#include <cmath>
#include <system/selective_rendering.h>

#if NOT_EXCLUDED(OP_windowed_attention)

namespace sd {
namespace ops {
namespace helpers {

// Accumulator type: double when T=double for precision, float otherwise (matches the
// shared_kv_attention / lightning_attention / mla_attention convention elsewhere in this
// directory). HALF/BFLOAT16 dot products, softmax, and the weighted value-sum all accumulate in
// this wider type; only the final per-element store narrows back down to T.
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

template <typename T>
static void windowedAttention_(sd::LaunchContext* context,
                                NDArray* query,
                                NDArray* key,
                                NDArray* value,
                                NDArray* relativePositionBias,
                                NDArray* attentionMask,
                                NDArray* output,
                                NDArray* attentionWeights,
                                int windowSize,
                                int numHeads,
                                int shiftSize,
                                double scale,
                                bool returnWeights) {
    using AccT = typename AccType<T>::type;

    // Input shape: [batch, seq_len, num_heads, head_dim]
    const auto batchSize = query->sizeAt(0);
    const auto seqLen = query->sizeAt(1);
    const auto headDim = query->sizeAt(3);

    // Auto-compute scale if not provided
    AccT scaleFactor = scale > 0.0 ? static_cast<AccT>(scale)
                                   : static_cast<AccT>(1.0) / sd::math::sd_sqrt<AccT, AccT>(static_cast<AccT>(headDim));

    // Half window for local attention
    const int halfWindow = windowSize / 2;
    // Upper bound on the number of in-window positions: windowStart/windowEnd are clipped to
    // [0, seqLen), so the window can contain at most 2*halfWindow+1 positions. For an even
    // windowSize that is windowSize+1, not windowSize -- sizing the scratch buffers to windowSize
    // (the original bug) overruns by one element whenever windowSize is even.
    const int maxWindowSpan = 2 * halfWindow + 1;

    // Get raw buffers
    const T* queryBuffer = query->bufferAsT<T>();
    const T* keyBuffer = key->bufferAsT<T>();
    const T* valueBuffer = value->bufferAsT<T>();
    const T* biasBuffer = relativePositionBias != nullptr ? relativePositionBias->bufferAsT<T>() : nullptr;
    const T* maskBuffer = attentionMask != nullptr ? attentionMask->bufferAsT<T>() : nullptr;
    T* outputBuffer = output->bufferAsT<T>();
    T* weightsBuffer = returnWeights && attentionWeights != nullptr ? attentionWeights->bufferAsT<T>() : nullptr;

    // Every operand is addressed through its own shape/strides -- never ews(), and never another
    // operand's strides, so non-contiguous/permuted views of query/key/value/bias/mask/weights are
    // all handled correctly.
    const auto qBatchStride = query->strideAt(0);
    const auto qSeqStride = query->strideAt(1);
    const auto qHeadStride = query->strideAt(2);
    const auto qDimStride = query->strideAt(3);

    const auto kBatchStride = key->strideAt(0);
    const auto kSeqStride = key->strideAt(1);
    const auto kHeadStride = key->strideAt(2);
    const auto kDimStride = key->strideAt(3);

    const auto vBatchStride = value->strideAt(0);
    const auto vSeqStride = value->strideAt(1);
    const auto vHeadStride = value->strideAt(2);
    const auto vDimStride = value->strideAt(3);

    // Bias shape: [num_heads, window_size, window_size]
    sd::LongType biasHeadStride = 0, biasQStride = 0, biasKStride = 0;
    if (biasBuffer != nullptr) {
        biasHeadStride = relativePositionBias->strideAt(0);
        biasQStride = relativePositionBias->strideAt(1);
        biasKStride = relativePositionBias->strideAt(2);
    }

    // Mask shape: [batch, seq_len, seq_len]
    sd::LongType maskBatchStride = 0, maskQStride = 0, maskKStride = 0;
    if (maskBuffer != nullptr) {
        maskBatchStride = attentionMask->strideAt(0);
        maskQStride = attentionMask->strideAt(1);
        maskKStride = attentionMask->strideAt(2);
    }

    // Weights shape: [batch, num_heads, seq_len, seq_len]
    sd::LongType weightsBatchStride = 0, weightsHeadStride = 0, weightsQStride = 0, weightsKStride = 0;
    if (weightsBuffer != nullptr) {
        weightsBatchStride = attentionWeights->strideAt(0);
        weightsHeadStride = attentionWeights->strideAt(1);
        weightsQStride = attentionWeights->strideAt(2);
        weightsKStride = attentionWeights->strideAt(3);
    }

    // Output strides
    const auto outBatchStride = output->strideAt(0);
    const auto outSeqStride = output->strideAt(1);
    const auto outHeadStride = output->strideAt(2);
    const auto outDimStride = output->strideAt(3);

    // Parallel over batch and heads
    auto func = [&](uint64_t thread_id, int64_t start, int64_t stop, int64_t increment) {
        // Temporary buffers for attention scores, sized to the true worst-case window span.
        std::vector<AccT> scores(maxWindowSpan);
        std::vector<AccT> softmaxScores(maxWindowSpan);

        for (sd::LongType idx = start; idx < stop; idx += increment) {
            const sd::LongType b = idx / numHeads;
            const sd::LongType h = idx % numHeads;

            const T* batchQuery = queryBuffer + b * qBatchStride + h * qHeadStride;
            const T* batchKey = keyBuffer + b * kBatchStride + h * kHeadStride;
            const T* batchValue = valueBuffer + b * vBatchStride + h * vHeadStride;
            T* batchOutput = outputBuffer + b * outBatchStride + h * outHeadStride;

            // For each query position
            for (sd::LongType q = 0; q < seqLen; q++) {
                // Apply shift if specified
                sd::LongType shiftedQ = q;
                if (shiftSize > 0) {
                    shiftedQ = (q + shiftSize) % seqLen;
                }

                const T* queryVec = batchQuery + q * qSeqStride;
                T* outputVec = batchOutput + q * outSeqStride;

                // Determine window bounds
                sd::LongType windowStart = std::max(static_cast<sd::LongType>(0), shiftedQ - halfWindow);
                sd::LongType windowEnd = std::min(seqLen, shiftedQ + halfWindow + 1);
                int actualWindowSize = static_cast<int>(windowEnd - windowStart);

                // Compute attention scores within window
                AccT maxScore = static_cast<AccT>(attentionMaskedScore<T>());
                for (int w = 0; w < actualWindowSize; w++) {
                    sd::LongType k = windowStart + w;
                    const T* keyVec = batchKey + k * kSeqStride;

                    // Dot product, accumulated in AccT so HALF/BFLOAT16 don't lose precision
                    // across headDim additions.
                    AccT score = static_cast<AccT>(0);
                    for (sd::LongType d = 0; d < headDim; d++) {
                        score += static_cast<AccT>(queryVec[d * qDimStride]) *
                                 static_cast<AccT>(keyVec[d * kDimStride]);
                    }
                    score *= scaleFactor;

                    // Add relative position bias if provided
                    if (biasBuffer != nullptr) {
                        // Bias shape: [num_heads, window_size, window_size]
                        // Map positions to bias indices
                        int biasQ = static_cast<int>(q % windowSize);
                        int biasK = static_cast<int>(k % windowSize);
                        score += static_cast<AccT>(
                            biasBuffer[h * biasHeadStride + biasQ * biasQStride + biasK * biasKStride]);
                    }

                    // Apply attention mask if provided. isAttentionMaskMasked/attentionMaskedScore
                    // (attention_mask_semantics.h) are the single shared definition of "masked" for
                    // every dtype/backend: the legacy FLOAT/DOUBLE threshold (-1e30) is preserved,
                    // and HALF/BFLOAT16 correctly treat their own finite sentinel as masked instead
                    // of silently never matching.
                    if (maskBuffer != nullptr) {
                        T maskVal = maskBuffer[b * maskBatchStride + q * maskQStride + k * maskKStride];
                        if (isAttentionMaskMasked<T>(maskVal)) {
                            score = static_cast<AccT>(attentionMaskedScore<T>());
                        }
                    }

                    scores[w] = score;
                    maxScore = std::max(maxScore, score);
                }

                // Softmax (accumulated in AccT)
                AccT sumExp = static_cast<AccT>(0);
                for (int w = 0; w < actualWindowSize; w++) {
                    softmaxScores[w] = sd::math::sd_exp<AccT, AccT>(scores[w] - maxScore);
                    sumExp += softmaxScores[w];
                }
                for (int w = 0; w < actualWindowSize; w++) {
                    softmaxScores[w] /= sumExp;
                }

                // Store attention weights if requested
                if (weightsBuffer != nullptr) {
                    for (int w = 0; w < actualWindowSize; w++) {
                        sd::LongType k = windowStart + w;
                        weightsBuffer[b * weightsBatchStride + h * weightsHeadStride +
                                      q * weightsQStride + k * weightsKStride] = static_cast<T>(softmaxScores[w]);
                    }
                }

                // Weighted sum of values, accumulated in AccT.
                for (sd::LongType d = 0; d < headDim; d++) {
                    AccT sum = static_cast<AccT>(0);
                    for (int w = 0; w < actualWindowSize; w++) {
                        sd::LongType v = windowStart + w;
                        const T* valueVec = batchValue + v * vSeqStride;
                        sum += softmaxScores[w] * static_cast<AccT>(valueVec[d * vDimStride]);
                    }
                    outputVec[d * outDimStride] = static_cast<T>(sum);
                }
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, batchSize * numHeads, 1);
}

void windowedAttention(sd::LaunchContext* context,
                        NDArray* query,
                        NDArray* key,
                        NDArray* value,
                        NDArray* relativePositionBias,
                        NDArray* attentionMask,
                        NDArray* output,
                        NDArray* attentionWeights,
                        int windowSize,
                        int numHeads,
                        int shiftSize,
                        double scale,
                        bool returnWeights) {

    // attentionWeights carries OP_TRAIT_FULLY_WRITING but the kernel below only ever touches
    // in-window entries -- zero the whole buffer up front so out-of-window entries are defined
    // zeros instead of leaking stale/uninitialized memory (mirrors the CUDA-side nullify() in
    // windowed_attention.cu).
    if (returnWeights && attentionWeights != nullptr) {
        attentionWeights->nullify();
    }

    BUILD_SINGLE_SELECTOR(query->dataType(), windowedAttention_,
                          (context, query, key, value, relativePositionBias, attentionMask,
                           output, attentionWeights, windowSize, numHeads, shiftSize, scale, returnWeights),
                          SD_FLOAT_TYPES);
}


}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
